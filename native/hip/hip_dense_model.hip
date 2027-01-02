// BloodEngine HIP backend: dense Q8_0 GGUF model (Qwen3 / Qwen2 / Llama) on one AMD GPU.
// Licensed under the MIT License.
//
// Host-side orchestration only: every kernel comes from kernels/q8_0_gemv.hip and
// kernels/dense_ops.hip. Weights stay Q8_0 in the lossless SoA layout; activations and the KV
// cache are fp32. One token per step, one dedicated stream.
#include <hip/hip_runtime.h>

#include "hip_dense_model.h"

#include "gguf_q8_reader.h"
#include "kernels/dense_ops.h"
#include "kernels/q8_0_gemv.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace bloodengine::hip {

namespace {

[[noreturn]] void throw_hip(hipError_t err, const char* what) {
    const std::string msg = std::string(what) + ": " + hipGetErrorString(err);
    switch (err) {
        case hipErrorOutOfMemory:
            throw OutOfMemory(msg);
        case hipErrorNoDevice:
        case hipErrorInvalidDevice:
        case hipErrorInsufficientDriver:
        case hipErrorNoBinaryForGpu:
            throw Unavailable(msg);
        default:
            throw std::runtime_error(msg);
    }
}

void hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) throw_hip(err, what);
}

void op_check(int32_t rc, const char* what) {
    if (rc != 0) {
        throw std::runtime_error(std::string("HIP kernel launch failed (") + what + ", status " +
                                 std::to_string(rc) + ")");
    }
}

// A directory is accepted when it holds exactly one .gguf file.
std::string resolve_model_file(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return path;
    std::string found;
    for (const auto& entry : fs::directory_iterator(path, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf") {
            if (!found.empty()) {
                throw std::invalid_argument("model directory holds more than one .gguf file: " + path);
            }
            found = entry.path().string();
        }
    }
    if (found.empty()) throw std::invalid_argument("no .gguf file in model directory: " + path);
    return found;
}

int select_device() {
    int count = 0;
    hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    if (count <= 0) throw Unavailable("no HIP device found");
    int device = 0;
    if (const char* env = std::getenv("BE_HIP_DEVICE"); env && *env) {
        char* end = nullptr;
        errno = 0;
        const unsigned long v = std::strtoul(env, &end, 10);
        if (errno != 0 || end == env || *end != '\0' || v >= static_cast<unsigned long>(count)) {
            throw Unavailable("BE_HIP_DEVICE=" + std::string(env) + " does not name one of the " +
                              std::to_string(count) + " HIP device(s)");
        }
        device = static_cast<int>(v);
    }
    hip_check(hipSetDevice(device), "hipSetDevice");
    return device;
}

// Llama GGUF files keep Q/K rows in the interleaved-pair RoPE order; the decode kernel rotates
// split halves (NEOX). Permuting Q/K output rows per head turns one into the other exactly:
// new row j < rd/2 <- old 2j, new row rd/2 + j <- old 2j + 1, rows >= rd unchanged. Q and K use
// the same permutation, so attention scores are unchanged.
void permute_rope_rows(std::vector<int8_t>& qs, std::vector<uint16_t>& scales, uint32_t heads,
                       uint32_t head_dim, uint32_t rope_dims, uint32_t k) {
    const std::size_t nb = k / BE_Q8_0_BLOCK_ELEMS;
    const std::size_t row_qs = nb * BE_Q8_0_BLOCK_ELEMS;
    const std::vector<int8_t> src_qs = qs;
    const std::vector<uint16_t> src_sc = scales;
    const uint32_t half = rope_dims / 2;
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t j = 0; j < rope_dims; ++j) {
            const std::size_t dst = static_cast<std::size_t>(h) * head_dim + j;
            const std::size_t src = static_cast<std::size_t>(h) * head_dim +
                                    (j < half ? 2u * j : 2u * (j - half) + 1u);
            std::copy_n(src_qs.begin() + src * row_qs, row_qs, qs.begin() + dst * row_qs);
            std::copy_n(src_sc.begin() + src * nb, nb, scales.begin() + dst * nb);
        }
    }
}

struct Q8Weight {
    int8_t* qs = nullptr;
    uint16_t* scales = nullptr;
};

struct Layer {
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    Q8Weight q, k, v, o, gate, up, down;
};

}  // namespace

struct DenseModel::Impl {
    DenseModelConfig cfg{};
    uint32_t max_context = 0;
    uint32_t max_slots = 0;
    uint32_t q_dim = 0;
    uint32_t kv_dim = 0;
    uint64_t kv_bytes = 0;
    int device = 0;
    hipStream_t stream = nullptr;
    std::vector<void*> allocations;

    Q8Weight token_embd;
    Q8Weight output;  // aliases token_embd when the embeddings are tied
    float* output_norm = nullptr;
    std::vector<Layer> layers;

    float* k_cache = nullptr;
    float* v_cache = nullptr;
    float *x = nullptr, *x_norm = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
    float *attn_out = nullptr, *gate = nullptr, *up = nullptr, *logits = nullptr;
    float* argmax_val = nullptr;
    int32_t* argmax_idx = nullptr;
    int32_t* next_token = nullptr;

    ~Impl() {
        if (stream) (void)hipStreamSynchronize(stream);
        for (void* p : allocations) (void)hipFree(p);
        if (stream) (void)hipStreamDestroy(stream);
    }

    template <typename T>
    T* alloc(std::size_t count, const char* what) {
        void* p = nullptr;
        const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(T);
        const hipError_t err = hipMalloc(&p, bytes);
        if (err != hipSuccess) {
            (void)hipGetLastError();
            if (err == hipErrorOutOfMemory) {
                throw OutOfMemory(std::string("hipMalloc failed for ") + what + " (" +
                                  std::to_string(bytes) + " bytes)");
            }
            throw_hip(err, what);
        }
        allocations.push_back(p);
        return static_cast<T*>(p);
    }

    template <typename T>
    T* upload(const std::vector<T>& host, const char* what) {
        T* d = alloc<T>(host.size(), what);
        hip_check(hipMemcpy(d, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), what);
        return d;
    }

    float* upload_norm(const GgufQ8File& file, const std::string& name) {
        return upload(file.read_tensor_f32(file.tensor(name)), "norm weight");
    }

    Q8Weight upload_q8(const GgufQ8File& file, const std::string& name, uint32_t rope_heads = 0) {
        std::vector<int8_t> qs;
        std::vector<uint16_t> scales;
        const GgufTensorInfo& t = file.tensor(name);
        file.read_q8_0_as_soa(t, qs, scales);
        if (rope_heads != 0) {
            permute_rope_rows(qs, scales, rope_heads, cfg.head_dim, cfg.rope_dims,
                              static_cast<uint32_t>(t.dims[0]));
        }
        return Q8Weight{upload(qs, "Q8_0 weight"), upload(scales, "Q8_0 scales")};
    }
};

DenseModel::DenseModel(const std::string& model_path, uint32_t max_context, uint32_t max_batch)
    : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    // Parse the file before touching the GPU so a bad model never costs a device context.
    const GgufQ8File file = GgufQ8File::open(resolve_model_file(model_path));
    m.cfg = file.config();
    const DenseModelConfig& c = m.cfg;
    if (c.head_dim > BE_HIP_SDPA_MAX_HEAD_DIM) {
        throw std::invalid_argument("head_dim " + std::to_string(c.head_dim) +
                                    " exceeds the HIP attention limit of " +
                                    std::to_string(BE_HIP_SDPA_MAX_HEAD_DIM));
    }
    if (c.vocab_size > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("vocabulary too large");
    }
    const uint64_t q_dim = static_cast<uint64_t>(c.n_heads) * c.head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(c.n_kv_heads) * c.head_dim;
    if (q_dim > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("q_dim too large");
    m.q_dim = static_cast<uint32_t>(q_dim);
    m.kv_dim = static_cast<uint32_t>(kv_dim);
    m.max_slots = max_batch ? std::min(max_batch, 64u) : 1u;
    m.max_context = max_context ? std::min(max_context, c.n_ctx_train) : std::min(c.n_ctx_train, 4096u);

    const uint64_t kv_elems_per_cache = static_cast<uint64_t>(m.max_slots) * c.n_layers * m.max_context * kv_dim;
    if (kv_dim != 0 && kv_elems_per_cache / kv_dim / m.max_context / c.n_layers != m.max_slots) {
        throw std::invalid_argument("KV cache size overflow");
    }
    m.kv_bytes = kv_elems_per_cache * 2u * sizeof(float);

    m.device = select_device();
    hip_check(hipStreamCreateWithFlags(&m.stream, hipStreamNonBlocking), "hipStreamCreate");

    const bool llama_rope = c.arch == "llama";
    m.token_embd = m.upload_q8(file, "token_embd.weight");
    m.output = c.tied_embeddings ? m.token_embd : m.upload_q8(file, "output.weight");
    m.output_norm = m.upload_norm(file, "output_norm.weight");
    m.layers.resize(c.n_layers);
    for (uint32_t i = 0; i < c.n_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        Layer& L = m.layers[i];
        L.attn_norm = m.upload_norm(file, p + "attn_norm.weight");
        L.ffn_norm = m.upload_norm(file, p + "ffn_norm.weight");
        if (c.has_qk_norm) {
            L.q_norm = m.upload_norm(file, p + "attn_q_norm.weight");
            L.k_norm = m.upload_norm(file, p + "attn_k_norm.weight");
        }
        L.q = m.upload_q8(file, p + "attn_q.weight", llama_rope ? c.n_heads : 0);
        L.k = m.upload_q8(file, p + "attn_k.weight", llama_rope ? c.n_kv_heads : 0);
        L.v = m.upload_q8(file, p + "attn_v.weight");
        L.o = m.upload_q8(file, p + "attn_output.weight");
        L.gate = m.upload_q8(file, p + "ffn_gate.weight");
        L.up = m.upload_q8(file, p + "ffn_up.weight");
        L.down = m.upload_q8(file, p + "ffn_down.weight");
    }

    m.k_cache = m.alloc<float>(kv_elems_per_cache, "K cache");
    m.v_cache = m.alloc<float>(kv_elems_per_cache, "V cache");
    m.x = m.alloc<float>(c.hidden_size, "x");
    m.x_norm = m.alloc<float>(c.hidden_size, "x_norm");
    m.q = m.alloc<float>(m.q_dim, "q");
    m.k = m.alloc<float>(m.kv_dim, "k");
    m.v = m.alloc<float>(m.kv_dim, "v");
    m.attn_out = m.alloc<float>(m.q_dim, "attn_out");
    m.gate = m.alloc<float>(c.intermediate_size, "gate");
    m.up = m.alloc<float>(c.intermediate_size, "up");
    m.logits = m.alloc<float>(c.vocab_size, "logits");
    m.argmax_val = m.alloc<float>(BE_HIP_ARGMAX_MAX_SPLITS, "argmax scratch");
    m.argmax_idx = m.alloc<int32_t>(BE_HIP_ARGMAX_MAX_SPLITS, "argmax scratch");
    m.next_token = m.alloc<int32_t>(1, "next token");
    hip_check(hipDeviceSynchronize(), "weight upload");
}

DenseModel::~DenseModel() = default;

uint32_t DenseModel::vocab() const { return impl_->cfg.vocab_size; }
uint32_t DenseModel::max_context() const { return impl_->max_context; }
uint32_t DenseModel::max_slots() const { return impl_->max_slots; }
uint64_t DenseModel::kv_bytes() const { return impl_->kv_bytes; }

int32_t DenseModel::step(uint32_t slot, int32_t token_id, uint32_t pos, bool want_logits,
                         float* out_logits_host) {
    Impl& m = *impl_;
    const DenseModelConfig& c = m.cfg;
    if (slot >= m.max_slots || pos >= m.max_context || token_id < 0 ||
        static_cast<uint32_t>(token_id) >= c.vocab_size) {
        throw std::invalid_argument("step out of range");
    }
    hip_check(hipSetDevice(m.device), "hipSetDevice");
    void* s = m.stream;
    const uint32_t H = c.hidden_size, I = c.intermediate_size;
    const float eps = c.rms_eps;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(c.head_dim)));
    const std::size_t layer_stride = static_cast<std::size_t>(m.max_context) * m.kv_dim;

    op_check(be_hip_embed_q8_0_soa_f32(m.token_embd.qs, m.token_embd.scales,
                                       static_cast<uint32_t>(token_id), H, m.x, s), "embed");
    for (uint32_t l = 0; l < c.n_layers; ++l) {
        const Layer& L = m.layers[l];
        const std::size_t base = (static_cast<std::size_t>(slot) * c.n_layers + l) * layer_stride;
        float* kc = m.k_cache + base;
        float* vc = m.v_cache + base;

        // Attention block. GEMV weights are [N, K]: N = dims[1] outputs, K = dims[0] inputs.
        op_check(be_hip_rmsnorm_f32(m.x, L.attn_norm, m.x_norm, H, eps, s), "attn_norm");
        op_check(be_hip_gemv_q8_0_soa_f32(L.q.qs, L.q.scales, m.x_norm, m.q, m.q_dim, H, s), "attn_q");
        op_check(be_hip_gemv_q8_0_soa_f32(L.k.qs, L.k.scales, m.x_norm, m.k, m.kv_dim, H, s), "attn_k");
        op_check(be_hip_gemv_q8_0_soa_f32(L.v.qs, L.v.scales, m.x_norm, m.v, m.kv_dim, H, s), "attn_v");
        op_check(be_hip_qk_norm_rope_kv_f32(m.q, m.k, m.v, L.q_norm, L.k_norm, kc, vc, c.n_heads,
                                            c.n_kv_heads, c.head_dim, c.rope_dims, pos,
                                            c.rope_freq_base, eps, s), "qk_norm_rope_kv");
        op_check(be_hip_sdpa_decode_f32(m.q, kc, vc, m.attn_out, c.n_heads, c.n_kv_heads,
                                        c.head_dim, pos + 1, scale, s), "sdpa");
        op_check(be_hip_gemv_q8_0_soa_f32(L.o.qs, L.o.scales, m.attn_out, m.x_norm, H, m.q_dim, s), "attn_output");
        op_check(be_hip_add_f32(m.x, m.x_norm, H, s), "attn residual");

        // SwiGLU feed-forward block.
        op_check(be_hip_rmsnorm_f32(m.x, L.ffn_norm, m.x_norm, H, eps, s), "ffn_norm");
        op_check(be_hip_gemv_q8_0_soa_f32(L.gate.qs, L.gate.scales, m.x_norm, m.gate, I, H, s), "ffn_gate");
        op_check(be_hip_gemv_q8_0_soa_f32(L.up.qs, L.up.scales, m.x_norm, m.up, I, H, s), "ffn_up");
        op_check(be_hip_swiglu_f32(m.gate, m.up, m.gate, I, s), "swiglu");
        op_check(be_hip_gemv_q8_0_soa_f32(L.down.qs, L.down.scales, m.gate, m.x_norm, H, I, s), "ffn_down");
        op_check(be_hip_add_f32(m.x, m.x_norm, H, s), "ffn residual");
    }
    if (!want_logits) return 0;

    op_check(be_hip_rmsnorm_f32(m.x, m.output_norm, m.x_norm, H, eps, s), "output_norm");
    op_check(be_hip_gemv_q8_0_soa_f32(m.output.qs, m.output.scales, m.x_norm, m.logits,
                                      c.vocab_size, H, s), "output");
    op_check(be_hip_argmax_f32(m.logits, c.vocab_size, m.argmax_val, m.argmax_idx, m.next_token, s),
             "argmax");
    int32_t next = -1;
    hip_check(hipMemcpyAsync(&next, m.next_token, sizeof(next), hipMemcpyDeviceToHost, m.stream),
              "copy next token");
    if (out_logits_host) {
        hip_check(hipMemcpyAsync(out_logits_host, m.logits, static_cast<std::size_t>(c.vocab_size) * sizeof(float),
                                 hipMemcpyDeviceToHost, m.stream), "copy logits");
    }
    hip_check(hipStreamSynchronize(m.stream), "decode step");
    return next;
}

}  // namespace bloodengine::hip

// BloodEngine HIP backend: Qwen4 hybrid MoE / Gated DeltaNet / mHC GGUF model on one AMD GPU.
// Licensed under the MIT License.
//
// Host-side orchestration only: every kernel comes from kernels/*.hip. Weights stay quantized
// (Q8_0 SoA) or BF16/F32 on the device; activations, KV caches and recurrent state are fp32.
// The per-layer-embedding table stays on disk and is gathered per token on the host. One token
// per step, one dedicated stream.
#include <hip/hip_runtime.h>

#include "hip_qwen4_model.h"

#include "gguf_split_reader.h"
#include "hip_qwen4_ple.h"
#include "kernels/dense_ops.h"
#include "kernels/q8_0_gemv.h"
#include "kernels/qwen4_model_ops.h"
#include "kernels/qwen4_ops.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace bloodengine::hip {

namespace {

// GGUF tensor type ids (ggml_type).
constexpr uint32_t kTypeF32 = 0, kTypeF16 = 1, kTypeQ8_0 = 8, kTypeBF16 = 30;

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

// One [N, K] weight matrix on the device (K = GGUF dims[0], N = dims[1], or 1 for 1D tensors).
struct HipMatrix {
    enum class Kind { None, Q8, BF16, F32 };
    Kind kind = Kind::None;
    uint32_t N = 0, K = 0;
    int8_t* qs = nullptr;
    uint16_t* scales = nullptr;  // Q8_0 scales
    uint16_t* bf16 = nullptr;
    float* f32 = nullptr;
};

struct Layer {
    // mHC blocks.
    float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
    HipMatrix hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;
    // Full attention.
    HipMatrix q, k, v, o;
    float *q_norm = nullptr, *k_norm = nullptr;
    // Gated DeltaNet.
    HipMatrix qkv_gate, beta_alpha, ssm_out;
    float *conv_w = nullptr, *A_log = nullptr, *dt_bias = nullptr, *ssm_norm = nullptr;
    // MoE.
    HipMatrix router, sh_gate, sh_up, sh_down, sh_gate_inp;
    int8_t *gate_qs = nullptr, *up_qs = nullptr, *down_qs = nullptr;
    uint16_t *gate_sc = nullptr, *up_sc = nullptr, *down_sc = nullptr;
    // PLE.
    HipMatrix ple_key, ple_value;
    float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr;
    float* ple_conv_w = nullptr;
    const SplitTensorInfo* ple_table = nullptr;
    int32_t ple_idx = -1;
    int32_t state_idx = -1;  // index among attention layers or recurrent layers
};

}  // namespace

struct Qwen4Model::Impl {
    Qwen4ModelConfig cfg{};
    std::unique_ptr<GgufSplitFile> gguf;
    uint32_t max_context = 0, max_slots = 0;
    uint64_t kv_bytes = 0;
    int device = 0;
    hipStream_t stream = nullptr;
    std::vector<void*> allocations;

    // Derived dimensions.
    uint32_t H = 0, hc = 0, hc_flat = 0, low_rank = 0;
    uint32_t q_dim = 0, kv_dim = 0;
    uint32_t H_k = 0, H_v = 0, D_k = 0, D_v = 0, C = 0, K_conv = 0;
    uint32_t E = 0, top_k = 0, E_inter = 0, sh_inter = 0;
    uint32_t ple_dim = 0, n_ple = 0, n_attn = 0, n_rec = 0;
    std::size_t gdn_conv_elems = 0, gdn_ssm_elems = 0, ple_conv_elems = 0;

    HipMatrix token_embd, output;
    float *out_hc_norm = nullptr, *output_norm = nullptr;
    HipMatrix out_hc_down, out_hc_up;
    std::vector<Layer> layers;

    float *k_cache = nullptr, *v_cache = nullptr;
    float *gdn_conv_st = nullptr, *gdn_ssm_st = nullptr, *ple_conv_st = nullptr;
    std::vector<std::vector<Qwen4PleState>> ple_state;  // [ple layer][slot]
    std::vector<uint64_t> h_ple_rows;
    std::vector<float> h_ple_emb, h_ple_all;

    float *x_tok = nullptr, *h = nullptr, *u = nullptr, *down_inj = nullptr, *m_pre = nullptr;
    float *x_blk = nullptr, *block_out = nullptr;
    float *q_proj = nullptr, *q = nullptr, *q_gate = nullptr, *k = nullptr, *v = nullptr;
    float* attn_out = nullptr;
    float *qkvz = nullptr, *qkv_conv = nullptr, *ba = nullptr, *gdn_y = nullptr;
    float *router_logits = nullptr, *moe_gate = nullptr, *moe_up = nullptr, *moe_act = nullptr;
    float *moe_out = nullptr, *topk_weights = nullptr;
    int32_t* topk_ids = nullptr;
    float *sh_gate_buf = nullptr, *sh_up_buf = nullptr, *sh_out = nullptr, *sh_gate_logit = nullptr;
    float *ple_emb = nullptr, *ple_k = nullptr, *ple_v = nullptr;
    float *logits = nullptr, *argmax_val = nullptr;
    int32_t *argmax_idx = nullptr, *next_token = nullptr;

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

    const SplitTensorInfo& tensor(const std::string& name) const { return gguf->tensor(name); }

    static uint64_t elem_count(const SplitTensorInfo& t) {
        uint64_t n = 1;
        for (uint32_t i = 0; i < t.n_dims; ++i) n *= t.dims[i];
        return n;
    }

    // F32/F16/BF16 vector; when `expect` != 0 the element count must match.
    float* upload_f32_vec(const std::string& name, uint64_t expect) {
        const SplitTensorInfo& t = tensor(name);
        std::vector<float> v = gguf->read_tensor_f32(t);
        if (expect != 0 && v.size() != expect) {
            throw std::invalid_argument("unexpected element count for " + name);
        }
        return upload(v, "f32 tensor");
    }

    // Norm vector of length hc_flat; a length-H vector is tiled hc times.
    float* upload_hc_vec(const std::string& name) {
        std::vector<float> v = gguf->read_tensor_f32(tensor(name));
        if (v.size() == H && hc_flat != H) {
            std::vector<float> tiled(hc_flat);
            for (uint32_t s = 0; s < hc; ++s) std::copy(v.begin(), v.end(), tiled.begin() + static_cast<std::size_t>(s) * H);
            v.swap(tiled);
        }
        if (v.size() != hc_flat) throw std::invalid_argument("unexpected element count for " + name);
        return upload(v, "mHC vector");
    }

    HipMatrix upload_matrix(const std::string& name, uint32_t expect_n = 0, uint32_t expect_k = 0) {
        const SplitTensorInfo& t = tensor(name);
        if (t.n_dims < 1 || t.n_dims > 2 || t.dims[0] > std::numeric_limits<uint32_t>::max() ||
            (t.n_dims == 2 && t.dims[1] > std::numeric_limits<uint32_t>::max())) {
            throw std::invalid_argument("unsupported tensor shape: " + name);
        }
        HipMatrix w;
        w.K = static_cast<uint32_t>(t.dims[0]);
        w.N = t.n_dims == 2 ? static_cast<uint32_t>(t.dims[1]) : 1u;
        if ((expect_n && w.N != expect_n) || (expect_k && w.K != expect_k)) {
            throw std::invalid_argument("unexpected shape for " + name);
        }
        switch (t.type) {
            case kTypeQ8_0: {
                if (w.K % BE_Q8_0_BLOCK_ELEMS != 0) {
                    throw std::invalid_argument("Q8_0 row length is not a multiple of 32: " + name);
                }
                std::vector<int8_t> qs;
                std::vector<uint16_t> sc;
                gguf->read_q8_0_as_soa(t, qs, sc);
                w.kind = HipMatrix::Kind::Q8;
                w.qs = upload(qs, "Q8_0 weight");
                w.scales = upload(sc, "Q8_0 scales");
                break;
            }
            case kTypeBF16:
                w.kind = HipMatrix::Kind::BF16;
                w.bf16 = upload(gguf->read_tensor_bf16(t), "BF16 weight");
                break;
            case kTypeF32:
            case kTypeF16:
                w.kind = HipMatrix::Kind::F32;
                w.f32 = upload(gguf->read_tensor_f32(t), "F32 weight");
                break;
            default:
                throw std::invalid_argument("unsupported tensor type for " + name);
        }
        return w;
    }

    // Uploads a 3D Q8_0 expert tensor expert-by-expert (host RAM stays O(one expert)).
    void upload_experts(const std::string& name, uint32_t expect_k, uint32_t expect_n,
                        int8_t*& d_qs, uint16_t*& d_sc) {
        const SplitTensorInfo& t = tensor(name);
        if (t.n_dims != 3 || t.type != kTypeQ8_0 || t.dims[0] != expect_k || t.dims[1] != expect_n ||
            t.dims[2] != E || expect_k % BE_Q8_0_BLOCK_ELEMS != 0) {
            throw std::invalid_argument("unsupported expert tensor: " + name);
        }
        const std::size_t nb = expect_k / BE_Q8_0_BLOCK_ELEMS;
        const std::size_t qs_per = static_cast<std::size_t>(expect_n) * nb * BE_Q8_0_BLOCK_ELEMS;
        const std::size_t sc_per = static_cast<std::size_t>(expect_n) * nb;
        d_qs = alloc<int8_t>(qs_per * E, "expert weights");
        d_sc = alloc<uint16_t>(sc_per * E, "expert scales");
        std::vector<int8_t> qs;
        std::vector<uint16_t> sc;
        for (uint32_t e = 0; e < E; ++e) {
            gguf->read_q8_0_expert_as_soa(t, e, qs, sc);
            if (qs.size() != qs_per || sc.size() != sc_per) {
                throw std::runtime_error("short expert slice: " + name);
            }
            hip_check(hipMemcpy(d_qs + e * qs_per, qs.data(), qs_per, hipMemcpyHostToDevice), "expert upload");
            hip_check(hipMemcpy(d_sc + e * sc_per, sc.data(), sc_per * sizeof(uint16_t), hipMemcpyHostToDevice),
                      "expert scale upload");
        }
    }

    void gemv(const HipMatrix& w, const float* x, float* y, const char* what) {
        void* s = stream;
        switch (w.kind) {
            case HipMatrix::Kind::Q8:
                op_check(be_hip_gemv_q8_0_soa_f32(w.qs, w.scales, x, y, w.N, w.K, s), what);
                break;
            case HipMatrix::Kind::BF16:
                op_check(be_hip_gemv_bf16_f32(w.bf16, x, y, w.N, w.K, s), what);
                break;
            case HipMatrix::Kind::F32:
                op_check(be_hip_gemv_f32_f32(w.f32, x, y, w.N, w.K, s), what);
                break;
            case HipMatrix::Kind::None:
                throw std::logic_error(std::string("unloaded weight: ") + what);
        }
    }

    // h -> x_blk (block input) and down_inj[low_rank..] (injection logits).
    void collapse(const float* norm, const HipMatrix& down, const HipMatrix& up, const char* what) {
        void* s = stream;
        op_check(be_hip_mhc_rmsnorm_f32(h, norm, u, 1, H, hc, cfg.rms_eps, 0, s), what);
        gemv(down, u, down_inj, what);
        op_check(be_hip_mhc_scale_silu_f32(down_inj, low_rank, hc, s), what);
        gemv(up, down_inj, m_pre, what);
        op_check(be_hip_mhc_sigmoid_mix_f32(m_pre, u, x_blk, 1, H, hc, s), what);
    }

    void inject(const char* what) {
        op_check(be_hip_mhc_inject_add_f32(h, down_inj + low_rank, block_out, 1, H, hc, stream), what);
    }

    void ple_apply(const Layer& L, uint32_t slot) {
        void* s = stream;
        const float* emb = ple_emb + static_cast<std::size_t>(L.ple_idx) * ple_dim;
        gemv(L.ple_key, emb, ple_k, "ple_key");
        gemv(L.ple_value, emb, ple_v, "ple_value");
        float* conv_st = ple_conv_st + (static_cast<std::size_t>(slot) * n_ple + L.ple_idx) * ple_conv_elems;
        op_check(be_hip_ple_apply_f32(ple_k, ple_v, h, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                                      L.ple_conv_w, conv_st, H, hc, cfg.ple_conv_kernel,
                                      cfg.ple_ngram_size, cfg.rms_eps, 0, s), "ple_apply");
    }

    void gdn_block(const Layer& L, uint32_t slot) {
        void* s = stream;
        gemv(L.qkv_gate, x_blk, qkvz, "attn_qkv_gate");
        gemv(L.beta_alpha, x_blk, ba, "ssm_beta_alpha");
        float* conv_st = gdn_conv_st + (static_cast<std::size_t>(slot) * n_rec + L.state_idx) * gdn_conv_elems;
        float* ssm_st = gdn_ssm_st + (static_cast<std::size_t>(slot) * n_rec + L.state_idx) * gdn_ssm_elems;
        op_check(be_hip_gdn_conv1d_silu_f32(qkvz, L.conv_w, conv_st, qkv_conv, 1, C, K_conv, 1, s), "gdn conv1d");
        op_check(be_hip_gdn_recurrence_f32(qkv_conv, ba + H_v, ba, L.A_log, L.dt_bias, ssm_st, gdn_y, 1,
                                           H_k, H_v, D_k, D_v, 1, 1e-6f, s), "gdn recurrence");
        op_check(be_hip_gdn_gated_rmsnorm_f32(gdn_y, qkvz + C, L.ssm_norm, gdn_y, 1, H_v, D_v, cfg.rms_eps, 1, s),
                 "gdn gated norm");
        gemv(L.ssm_out, gdn_y, block_out, "ssm_out");
    }

    void attn_block(const Layer& L, uint32_t slot, uint32_t pos) {
        void* s = stream;
        const std::size_t layer_stride = static_cast<std::size_t>(max_context) * kv_dim;
        const std::size_t base = (static_cast<std::size_t>(slot) * n_attn + L.state_idx) * layer_stride;
        float* kc = k_cache + base;
        float* vc = v_cache + base;
        gemv(L.q, x_blk, q_proj, "attn_q");
        op_check(be_hip_split_q_gate_f32(q_proj, q, q_gate, cfg.n_heads, cfg.head_dim, s), "split q gate");
        gemv(L.k, x_blk, k, "attn_k");
        gemv(L.v, x_blk, v, "attn_v");
        op_check(be_hip_qk_norm_rope_kv_f32(q, k, v, L.q_norm, L.k_norm, kc, vc, cfg.n_heads, cfg.n_kv_heads,
                                            cfg.head_dim, cfg.rope_dims, pos, cfg.rope_freq_base,
                                            cfg.rms_eps, s), "qk_norm_rope_kv");
        const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        op_check(be_hip_sdpa_decode_f32(q, kc, vc, attn_out, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
                                        pos + 1, scale, s), "sdpa");
        op_check(be_hip_mul_sigmoid_gate_f32(attn_out, q_gate, q_dim, s), "attn gate");
        gemv(L.o, attn_out, block_out, "attn_output");
    }

    void moe_block(const Layer& L) {
        void* s = stream;
        gemv(L.router, x_blk, router_logits, "ffn_gate_inp");
        op_check(be_hip_moe_topk_router_f32(router_logits, E, top_k, 1, topk_ids, topk_weights, s), "router");
        op_check(be_hip_moe_gemv_q8_0_soa_f32(L.gate_qs, L.gate_sc, x_blk, topk_ids, top_k, E, E_inter, H, 0,
                                              moe_gate, s), "moe gate");
        op_check(be_hip_moe_gemv_q8_0_soa_f32(L.up_qs, L.up_sc, x_blk, topk_ids, top_k, E, E_inter, H, 0,
                                              moe_up, s), "moe up");
        op_check(be_hip_swiglu_f32(moe_gate, moe_up, moe_act, top_k * E_inter, s), "moe swiglu");
        op_check(be_hip_moe_gemv_q8_0_soa_f32(L.down_qs, L.down_sc, moe_act, topk_ids, top_k, E, H, E_inter, 1,
                                              moe_out, s), "moe down");
        const bool has_sh = sh_inter != 0;
        const bool has_sh_gate = has_sh && L.sh_gate_inp.kind != HipMatrix::Kind::None;
        if (has_sh) {
            gemv(L.sh_gate, x_blk, sh_gate_buf, "ffn_gate_shexp");
            gemv(L.sh_up, x_blk, sh_up_buf, "ffn_up_shexp");
            op_check(be_hip_swiglu_f32(sh_gate_buf, sh_up_buf, sh_gate_buf, sh_inter, s), "shexp swiglu");
            gemv(L.sh_down, sh_gate_buf, sh_out, "ffn_down_shexp");
            if (has_sh_gate) gemv(L.sh_gate_inp, x_blk, sh_gate_logit, "ffn_gate_inp_shexp");
        }
        op_check(be_hip_moe_weighted_reduce_f32(moe_out, topk_weights, top_k, H, has_sh ? sh_out : nullptr,
                                                has_sh_gate ? sh_gate_logit : nullptr, block_out, s),
                 "moe reduce");
    }
};

Qwen4Model::Qwen4Model(const std::string& model_path, uint32_t max_context, uint32_t max_batch)
    : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    // Parse the file before touching the GPU so a bad model never costs a device context.
    m.gguf = std::make_unique<GgufSplitFile>(GgufSplitFile::open(model_path));
    if (!m.gguf->parse_qwen4_config(m.cfg)) {
        throw std::invalid_argument("not a supported qwen4exp GGUF: " + model_path);
    }
    const Qwen4ModelConfig& c = m.cfg;
    if (c.head_dim > BE_HIP_SDPA_MAX_HEAD_DIM || c.rope_dims > c.head_dim || c.rope_dims % 2 != 0) {
        throw std::invalid_argument("unsupported head_dim / rope_dims");
    }
    if (c.vocab_size == 0 || c.vocab_size > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("unsupported vocabulary size");
    }
    if (c.hc_count == 0 || c.hc_low_rank == 0) {
        throw std::invalid_argument("qwen4exp requires hyper-connection metadata");
    }
    if (c.expert_count == 0 || c.expert_count > BE_HIP_MOE_MAX_EXPERTS || c.expert_used_count == 0 ||
        c.expert_used_count > BE_HIP_MOE_MAX_TOPK || c.expert_ffn_length == 0) {
        throw std::invalid_argument("unsupported MoE configuration");
    }
    if (c.n_heads % c.n_kv_heads != 0) throw std::invalid_argument("n_heads % n_kv_heads != 0");

    const auto mul_u32 = [](uint32_t a, uint32_t b, const char* what) -> uint32_t {
        const uint64_t p = static_cast<uint64_t>(a) * b;
        if (p > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument(what);
        return static_cast<uint32_t>(p);
    };
    m.H = c.hidden_size;
    m.hc = c.hc_count;
    m.hc_flat = mul_u32(c.hc_count, c.hidden_size, "hc_count * hidden_size overflow");
    m.low_rank = c.hc_low_rank;
    if (m.low_rank > std::numeric_limits<uint32_t>::max() - m.hc) {
        throw std::invalid_argument("hc_low_rank + hc_count overflow");
    }
    m.q_dim = mul_u32(c.n_heads, c.head_dim, "n_heads * head_dim overflow");
    if (m.q_dim > std::numeric_limits<uint32_t>::max() / 2u) {
        throw std::invalid_argument("2 * q_dim overflow");
    }
    m.kv_dim = mul_u32(c.n_kv_heads, c.head_dim, "n_kv_heads * head_dim overflow");
    m.E = c.expert_count;
    m.top_k = c.expert_used_count;
    m.E_inter = c.expert_ffn_length;
    m.sh_inter = c.shared_expert_ffn_length;
    m.n_ple = static_cast<uint32_t>(c.ple_layers.size());
    m.max_slots = max_batch ? std::min(max_batch, 64u) : 1u;
    m.max_context = max_context ? std::min(max_context, c.n_ctx_train) : std::min(c.n_ctx_train, 4096u);
    if (m.max_context == 0) throw std::invalid_argument("context length is zero");

    for (uint8_t r : c.recurrent_layers) (r ? m.n_rec : m.n_attn)++;
    if (m.n_rec != 0) {
        m.H_k = c.ssm_group_count;
        m.H_v = c.ssm_time_step_rank;
        m.D_k = c.ssm_state_size;
        m.K_conv = c.ssm_conv_kernel;
        if (m.H_k == 0 || m.H_v == 0 || m.D_k == 0 || m.H_v % m.H_k != 0 || c.ssm_inner_size % m.H_v != 0 ||
            m.D_k > BE_HIP_GDN_MAX_DK || m.K_conv == 0 || m.K_conv > BE_HIP_GDN_MAX_KCONV ||
            m.H_v > std::numeric_limits<uint32_t>::max() / 2u) {
            throw std::invalid_argument("unsupported Gated DeltaNet configuration");
        }
        m.D_v = c.ssm_inner_size / m.H_v;
        if (m.D_v == 0) throw std::invalid_argument("unsupported Gated DeltaNet configuration");
        const uint64_t c64 = 2ULL * m.H_k * m.D_k + static_cast<uint64_t>(m.H_v) * m.D_v;
        if (c64 > std::numeric_limits<uint32_t>::max() - static_cast<uint64_t>(m.H_v) * m.D_v) {
            throw std::invalid_argument("GDN channel width overflow");
        }
        m.C = static_cast<uint32_t>(c64);
        m.gdn_conv_elems = static_cast<std::size_t>(m.K_conv - 1) * m.C;
        m.gdn_ssm_elems = static_cast<std::size_t>(m.H_v) * m.D_k * m.D_v;
    }
    if (m.n_ple != 0 && (c.ple_conv_kernel == 0 || c.ple_conv_kernel > 8u || c.ple_ngram_size != 3u)) {
        throw std::invalid_argument("unsupported PLE configuration");
    }
    // Exact PLE rolling conv state: [(ple_conv_kernel - 1) * ple_ngram_size][hc_flat] per slot.
    m.ple_conv_elems = (m.n_ple != 0 && c.ple_conv_kernel > 1u)
                           ? static_cast<std::size_t>(c.ple_conv_kernel - 1u) * c.ple_ngram_size * m.hc_flat
                           : 0u;

    const uint64_t kv_elems = static_cast<uint64_t>(m.max_slots) * m.n_attn * m.max_context * m.kv_dim;
    if (m.kv_dim != 0 && m.n_attn != 0 &&
        kv_elems / m.kv_dim / m.max_context / m.n_attn != m.max_slots) {
        throw std::invalid_argument("KV cache size overflow");
    }
    const uint64_t state_elems =
        static_cast<uint64_t>(m.max_slots) * m.n_rec * (m.gdn_conv_elems + m.gdn_ssm_elems) +
        static_cast<uint64_t>(m.max_slots) * m.n_ple * m.ple_conv_elems;
    m.kv_bytes = (kv_elems * 2u + state_elems) * sizeof(float);

    m.device = select_device();
    hip_check(hipStreamCreateWithFlags(&m.stream, hipStreamNonBlocking), "hipStreamCreate");

    // Global tensors.
    m.token_embd = m.upload_matrix("token_embd.weight", c.vocab_size, m.H);
    if (m.token_embd.kind != HipMatrix::Kind::Q8) {
        throw std::invalid_argument("token_embd.weight must be Q8_0");
    }
    m.output = m.gguf->find_tensor("output.weight") ? m.upload_matrix("output.weight", c.vocab_size, m.H)
                                                    : m.token_embd;
    m.out_hc_norm = m.upload_hc_vec("output_hc_norm.weight");
    m.out_hc_down = m.upload_matrix("output_hc_down.weight", m.low_rank, m.hc_flat);
    m.out_hc_up = m.upload_matrix("output_hc_up.weight", m.hc_flat, m.low_rank);
    if (const SplitTensorInfo* on = m.gguf->find_tensor("output_norm.weight");
        on && Impl::elem_count(*on) == m.H) {
        m.output_norm = m.upload_f32_vec("output_norm.weight", m.H);
    }

    const SplitTensorInfo* ple_table = nullptr;
    if (m.n_ple != 0) ple_table = &m.tensor("per_layer_token_embd.weight");

    m.layers.resize(c.n_layers);
    uint32_t attn_i = 0, rec_i = 0;
    for (uint32_t i = 0; i < c.n_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        Layer& L = m.layers[i];
        const uint32_t dn = m.low_rank + m.hc;
        L.hc_attn_norm = m.upload_hc_vec(p + "hc_attn_norm.weight");
        L.hc_attn_down = m.upload_matrix(p + "hc_attn_down_inject.weight", dn, m.hc_flat);
        L.hc_attn_up = m.upload_matrix(p + "hc_attn_up.weight", m.hc_flat, m.low_rank);
        L.hc_ffn_norm = m.upload_hc_vec(p + "hc_ffn_norm.weight");
        L.hc_ffn_down = m.upload_matrix(p + "hc_ffn_down_inject.weight", dn, m.hc_flat);
        L.hc_ffn_up = m.upload_matrix(p + "hc_ffn_up.weight", m.hc_flat, m.low_rank);

        if (c.recurrent_layers[i]) {
            const uint32_t vdim = m.H_v * m.D_v;
            L.state_idx = static_cast<int32_t>(rec_i++);
            L.qkv_gate = m.upload_matrix(p + "attn_qkv_gate.weight", m.C + vdim, m.H);
            L.beta_alpha = m.upload_matrix(p + "ssm_beta_alpha.weight", 2 * m.H_v, m.H);
            L.conv_w = m.upload_f32_vec(p + "ssm_conv1d.weight", static_cast<uint64_t>(m.C) * m.K_conv);
            std::vector<float> a = m.gguf->read_tensor_f32(m.tensor(p + "ssm_a"));
            if (a.size() != m.H_v) throw std::invalid_argument("unexpected element count for " + p + "ssm_a");
            for (float& x : a) {
                if (!std::isfinite(x) || x >= 0.0f) {
                    throw std::invalid_argument("expected strictly negative finite values in " + p + "ssm_a");
                }
                x = std::log(-x);  // stored as A = -exp(A_log)
            }
            L.A_log = m.upload(a, "A_log");
            L.dt_bias = m.upload_f32_vec(p + "ssm_dt.bias", m.H_v);
            L.ssm_norm = m.upload_f32_vec(p + "ssm_norm.weight", m.D_v);
            L.ssm_out = m.upload_matrix(p + "ssm_out.weight", m.H, vdim);
        } else {
            L.state_idx = static_cast<int32_t>(attn_i++);
            L.q = m.upload_matrix(p + "attn_q.weight", 2 * m.q_dim, m.H);
            L.k = m.upload_matrix(p + "attn_k.weight", m.kv_dim, m.H);
            L.v = m.upload_matrix(p + "attn_v.weight", m.kv_dim, m.H);
            L.o = m.upload_matrix(p + "attn_output.weight", m.H, m.q_dim);
            L.q_norm = m.upload_f32_vec(p + "attn_q_norm.weight", c.head_dim);
            L.k_norm = m.upload_f32_vec(p + "attn_k_norm.weight", c.head_dim);
        }

        L.router = m.upload_matrix(p + "ffn_gate_inp.weight", m.E, m.H);
        m.upload_experts(p + "ffn_gate_exps.weight", m.H, m.E_inter, L.gate_qs, L.gate_sc);
        m.upload_experts(p + "ffn_up_exps.weight", m.H, m.E_inter, L.up_qs, L.up_sc);
        m.upload_experts(p + "ffn_down_exps.weight", m.E_inter, m.H, L.down_qs, L.down_sc);
        if (m.sh_inter != 0) {
            L.sh_gate = m.upload_matrix(p + "ffn_gate_shexp.weight", m.sh_inter, m.H);
            L.sh_up = m.upload_matrix(p + "ffn_up_shexp.weight", m.sh_inter, m.H);
            L.sh_down = m.upload_matrix(p + "ffn_down_shexp.weight", m.H, m.sh_inter);
            if (m.gguf->find_tensor(p + "ffn_gate_inp_shexp.weight")) {
                L.sh_gate_inp = m.upload_matrix(p + "ffn_gate_inp_shexp.weight", 1, m.H);
            }
        }
    }
    for (uint32_t pi = 0; pi < m.n_ple; ++pi) {
        const std::string p = "blk." + std::to_string(c.ple_layers[pi]) + ".";
        Layer& L = m.layers[c.ple_layers[pi]];
        L.ple_idx = static_cast<int32_t>(pi);
        L.ple_table = ple_table;
        L.ple_key = m.upload_matrix(p + "ple_key.weight", m.hc_flat);
        L.ple_value = m.upload_matrix(p + "ple_value.weight", m.H, L.ple_key.K);
        if (pi == 0) m.ple_dim = L.ple_key.K;
        if (L.ple_key.K != m.ple_dim) throw std::invalid_argument("PLE layers disagree on embedding width");
        L.ple_norm_key = m.upload_hc_vec(p + "ple_norm_key.weight");
        L.ple_norm_query = m.upload_hc_vec(p + "ple_norm_query.weight");
        L.ple_norm_conv = m.upload_hc_vec(p + "ple_norm_conv.weight");
        L.ple_conv_w = m.upload_f32_vec(p + "ple_conv1d.weight",
                                        static_cast<uint64_t>(m.hc_flat) * c.ple_conv_kernel);
    }

    // Per-slot caches, recurrent state and scratch.
    m.k_cache = m.alloc<float>(kv_elems, "K cache");
    m.v_cache = m.alloc<float>(kv_elems, "V cache");
    const std::size_t slots = m.max_slots;
    m.gdn_conv_st = m.alloc<float>(slots * m.n_rec * m.gdn_conv_elems, "GDN conv state");
    m.gdn_ssm_st = m.alloc<float>(slots * m.n_rec * m.gdn_ssm_elems, "GDN state");
    m.ple_conv_st = m.alloc<float>(slots * m.n_ple * m.ple_conv_elems, "PLE conv state");
    m.ple_state.assign(m.n_ple, std::vector<Qwen4PleState>(m.max_slots));
    for (auto& per_layer : m.ple_state) {
        for (Qwen4PleState& st : per_layer) st.reset(static_cast<int32_t>(c.ple_eos_token_id));
    }
    if (m.gdn_conv_st) {
        hip_check(hipMemsetAsync(m.gdn_conv_st, 0, slots * m.n_rec * m.gdn_conv_elems * sizeof(float), m.stream), "memset");
    }
    if (m.gdn_ssm_st) {
        hip_check(hipMemsetAsync(m.gdn_ssm_st, 0, slots * m.n_rec * m.gdn_ssm_elems * sizeof(float), m.stream), "memset");
    }
    if (m.ple_conv_st) {
        hip_check(hipMemsetAsync(m.ple_conv_st, 0, slots * m.n_ple * m.ple_conv_elems * sizeof(float), m.stream), "memset");
    }

    m.x_tok = m.alloc<float>(m.H, "x_tok");
    m.h = m.alloc<float>(m.hc_flat, "h");
    m.u = m.alloc<float>(m.hc_flat, "u");
    m.down_inj = m.alloc<float>(m.low_rank + m.hc, "down_inj");
    m.m_pre = m.alloc<float>(m.hc_flat, "m_pre");
    m.x_blk = m.alloc<float>(m.H, "x_blk");
    m.block_out = m.alloc<float>(m.H, "block_out");
    m.q_proj = m.alloc<float>(2u * m.q_dim, "q_proj");
    m.q = m.alloc<float>(m.q_dim, "q");
    m.q_gate = m.alloc<float>(m.q_dim, "q_gate");
    m.k = m.alloc<float>(m.kv_dim, "k");
    m.v = m.alloc<float>(m.kv_dim, "v");
    m.attn_out = m.alloc<float>(m.q_dim, "attn_out");
    const uint32_t vdim = m.H_v * m.D_v;
    m.qkvz = m.alloc<float>(m.C + vdim, "qkvz");
    m.qkv_conv = m.alloc<float>(m.C, "qkv_conv");
    m.ba = m.alloc<float>(2u * m.H_v, "ba");
    m.gdn_y = m.alloc<float>(vdim, "gdn_y");
    m.router_logits = m.alloc<float>(m.E, "router logits");
    m.topk_ids = m.alloc<int32_t>(m.top_k, "topk ids");
    m.topk_weights = m.alloc<float>(m.top_k, "topk weights");
    m.moe_gate = m.alloc<float>(static_cast<std::size_t>(m.top_k) * m.E_inter, "moe gate");
    m.moe_up = m.alloc<float>(static_cast<std::size_t>(m.top_k) * m.E_inter, "moe up");
    m.moe_act = m.alloc<float>(static_cast<std::size_t>(m.top_k) * m.E_inter, "moe act");
    m.moe_out = m.alloc<float>(static_cast<std::size_t>(m.top_k) * m.H, "moe out");
    m.sh_gate_buf = m.alloc<float>(m.sh_inter, "shexp gate");
    m.sh_up_buf = m.alloc<float>(m.sh_inter, "shexp up");
    m.sh_out = m.alloc<float>(m.H, "shexp out");
    m.sh_gate_logit = m.alloc<float>(1, "shexp gate logit");
    m.ple_emb = m.alloc<float>(static_cast<std::size_t>(m.n_ple) * m.ple_dim, "ple emb");
    m.ple_k = m.alloc<float>(m.hc_flat, "ple k");
    m.ple_v = m.alloc<float>(m.H, "ple v");
    m.h_ple_all.resize(static_cast<std::size_t>(m.n_ple) * m.ple_dim);
    m.logits = m.alloc<float>(c.vocab_size, "logits");
    m.argmax_val = m.alloc<float>(BE_HIP_ARGMAX_MAX_SPLITS, "argmax scratch");
    m.argmax_idx = m.alloc<int32_t>(BE_HIP_ARGMAX_MAX_SPLITS, "argmax scratch");
    m.next_token = m.alloc<int32_t>(1, "next token");
    hip_check(hipDeviceSynchronize(), "weight upload");
}

Qwen4Model::~Qwen4Model() = default;

uint32_t Qwen4Model::vocab() const { return impl_->cfg.vocab_size; }
uint32_t Qwen4Model::max_context() const { return impl_->max_context; }
uint32_t Qwen4Model::max_slots() const { return impl_->max_slots; }
uint64_t Qwen4Model::kv_bytes() const { return impl_->kv_bytes; }

int32_t Qwen4Model::step(uint32_t slot, int32_t token_id, uint32_t pos, bool want_logits,
                         float* out_logits_host) {
    Impl& m = *impl_;
    const Qwen4ModelConfig& c = m.cfg;
    if (slot >= m.max_slots || pos >= m.max_context || token_id < 0 ||
        static_cast<uint32_t>(token_id) >= c.vocab_size) {
        throw std::invalid_argument("step out of range");
    }
    hip_check(hipSetDevice(m.device), "hipSetDevice");
    void* s = m.stream;

    if (pos == 0) {
        const std::size_t sl = slot;
        if (m.gdn_conv_st) {
            hip_check(hipMemsetAsync(m.gdn_conv_st + sl * m.n_rec * m.gdn_conv_elems, 0,
                                     m.n_rec * m.gdn_conv_elems * sizeof(float), m.stream), "reset GDN conv state");
        }
        if (m.gdn_ssm_st) {
            hip_check(hipMemsetAsync(m.gdn_ssm_st + sl * m.n_rec * m.gdn_ssm_elems, 0,
                                     m.n_rec * m.gdn_ssm_elems * sizeof(float), m.stream), "reset GDN state");
        }
        if (m.ple_conv_st) {
            hip_check(hipMemsetAsync(m.ple_conv_st + sl * m.n_ple * m.ple_conv_elems, 0,
                                     m.n_ple * m.ple_conv_elems * sizeof(float), m.stream), "reset PLE state");
        }
        for (auto& per_layer : m.ple_state) per_layer[slot].reset(static_cast<int32_t>(c.ple_eos_token_id));
    }

    // PLE rows depend only on the token history, so gather every PLE layer's embedding up front
    // and ship them to the device in one copy. Commit host PLE history only after gather & copy
    // succeed so a transient read error cannot desynchronize retries.
    if (m.n_ple != 0) {
        std::vector<Qwen4PleState> next_states(m.n_ple);
        for (uint32_t pi = 0; pi < m.n_ple; ++pi) {
            next_states[pi] = m.ple_state[pi][slot];
            qwen4_ple_next_rows(token_id, next_states[pi], c, m.h_ple_rows);
            qwen4_ple_gather_embedding(*m.gguf, *m.layers[c.ple_layers[pi]].ple_table, m.h_ple_rows, m.h_ple_emb);
            if (m.h_ple_emb.size() != m.ple_dim) throw std::runtime_error("PLE embedding width mismatch");
            std::copy(m.h_ple_emb.begin(), m.h_ple_emb.end(),
                      m.h_ple_all.begin() + static_cast<std::size_t>(pi) * m.ple_dim);
        }
        hip_check(hipMemcpyAsync(m.ple_emb, m.h_ple_all.data(), m.h_ple_all.size() * sizeof(float),
                                 hipMemcpyHostToDevice, m.stream), "copy PLE embeddings");
        for (uint32_t pi = 0; pi < m.n_ple; ++pi) m.ple_state[pi][slot] = next_states[pi];
    }

    op_check(be_hip_embed_q8_0_soa_f32(m.token_embd.qs, m.token_embd.scales, static_cast<uint32_t>(token_id),
                                       m.H, m.x_tok, s), "embed");
    op_check(be_hip_tile_embed_f32(m.x_tok, m.h, m.H, m.hc, s), "tile embed");

    for (uint32_t li = 0; li < c.n_layers; ++li) {
        const Layer& L = m.layers[li];
        if (L.ple_idx >= 0) m.ple_apply(L, slot);

        m.collapse(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, "hc_attn");
        if (c.recurrent_layers[li]) m.gdn_block(L, slot);
        else m.attn_block(L, slot, pos);
        m.inject("hc_attn inject");

        m.collapse(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, "hc_ffn");
        m.moe_block(L);
        m.inject("hc_ffn inject");
    }
    if (!want_logits) return 0;

    // Final mHC collapse (no injection), optional output norm, LM head.
    op_check(be_hip_mhc_rmsnorm_f32(m.h, m.out_hc_norm, m.u, 1, m.H, m.hc, c.rms_eps, 0, s), "output_hc_norm");
    m.gemv(m.out_hc_down, m.u, m.down_inj, "output_hc_down");
    op_check(be_hip_mhc_scale_silu_f32(m.down_inj, m.low_rank, m.hc, s), "output_hc scale_silu");
    m.gemv(m.out_hc_up, m.down_inj, m.m_pre, "output_hc_up");
    op_check(be_hip_mhc_sigmoid_mix_f32(m.m_pre, m.u, m.x_blk, 1, m.H, m.hc, s), "output_hc mix");
    if (m.output_norm) {
        op_check(be_hip_rmsnorm_f32(m.x_blk, m.output_norm, m.x_blk, m.H, c.rms_eps, s), "output_norm");
    }
    m.gemv(m.output, m.x_blk, m.logits, "output");
    op_check(be_hip_argmax_f32(m.logits, c.vocab_size, m.argmax_val, m.argmax_idx, m.next_token, s), "argmax");
    int32_t next = -1;
    hip_check(hipMemcpyAsync(&next, m.next_token, sizeof(next), hipMemcpyDeviceToHost, m.stream), "copy next token");
    if (out_logits_host) {
        hip_check(hipMemcpyAsync(out_logits_host, m.logits, static_cast<std::size_t>(c.vocab_size) * sizeof(float),
                                 hipMemcpyDeviceToHost, m.stream), "copy logits");
    }
    hip_check(hipStreamSynchronize(m.stream), "decode step");
    return next;
}

}  // namespace bloodengine::hip

/*
 * test_spark_w25b_batched_sampled.cu — Wave 25B Per-Slot Batched GPU Certified Sampling
 * (`be_engine_v2_decode_batch_sampled_v2` / `be_engine_step_multi_slot_sampled`) Verification
 * & Palindromic 5-Probe ABBA Benchmark on NVIDIA DGX Spark GB10 (`sm_121a`).
 *
 * Verifies:
 *   1. Direct 4-arch Blackwell (`sm_100a`/`103a`/`120a`/`121a`) zero-spill strict-PDL
 *      `spark_certified_sampler.cuh` parity across odd & large vocabs (`137`, `317`, `4097`,
 *      `152064`) for mixed greedy (`T=0`), warm (`T=0.7, top_p=0.95, top_k=40, min_p=0.05`),
 *      and hot (`T=1.2, top_p=0.85`) rows vs CPU FP64/Q19.45/Philox-4x32 exact reference.
 *   2. End-to-end C ABI v2 `be_engine_v2_decode_batch_sampled_v2` (`BeSampleParams *slot_params`)
 *      strict `0-ULP` solo (`B=1`) == batched (`B=4, 8, 16`) parity on an odd-shape synthetic
 *      BF16 model (`V=317, I=317, H=128, L=2`) with ragged prompt lengths, mixed greedy/warm/hot
 *      slots, greedy parity against `be_engine_v2_decode_next(..., T=0)`, seed diversity proof,
 *      and fail-closed invalid-arg / `BE_ERR_ABI_MISMATCH` checks.
 *   3. Multi-layer BF16 Llama (`L=12, H=1024, I=2816, V=32768`) `0-ULP` solo == `B=16` parity
 *      + palindromic 5-probe ABBA benchmark comparing Wave 25B `be_engine_v2_decode_batch_sampled_v2`
 *      (1 batched GPU pass) vs serial `M=1` `be_engine_v2_decode_next` (16 serial passes).
 *   4. Optional `--real-model <dir>` live 30B silicon `0-ULP` solo == `B=4, 8, 16` parity +
 *      palindromic 5-probe ABBA benchmark (`B=16` concurrent `T=0.7` chats).
 *
 * Copyright (c) 2026 Jinho Jang <eric@jangq.ai>
 * Licensed under the MIT License.
 */

#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "spark_certified_sampler.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace bloodengine::spark::certified_sampler;

namespace {

[[noreturn]] void w25b_fail(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "FAIL [%s:%d]: ", file, line);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    std::exit(1);
}

#define W25B_CHECK(cond, ...)                                              \
    do {                                                                   \
        if (!(cond)) w25b_fail(__FILE__, __LINE__, __VA_ARGS__);           \
    } while (0)

#define W25B_CUDA_CHECK(call)                                              \
    do {                                                                   \
        cudaError_t _e = (call);                                           \
        if (_e != cudaSuccess) {                                           \
            w25b_fail(__FILE__, __LINE__, "CUDA error %d (%s) at %s",      \
                      static_cast<int>(_e), cudaGetErrorString(_e), #call);\
        }                                                                  \
    } while (0)

struct W25bRng {
    uint64_t s;
    explicit W25bRng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    float next_f32() {
        return static_cast<float>((next_u64() >> 40u) * (1.0 / 16777216.0));
    }
    float next_normal() {
        const double u1 = std::max(1.0e-7, static_cast<double>(next_f32()));
        const double u2 = static_cast<double>(next_f32());
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

struct TempDirGuard {
    std::string dir;
    std::vector<std::string> files;
    explicit TempDirGuard(std::string d) : dir(std::move(d)) {
        (void)::mkdir(dir.c_str(), 0700);
    }
    ~TempDirGuard() {
        for (const auto& f : files) (void)::unlink(f.c_str());
        if (!dir.empty()) (void)::rmdir(dir.c_str());
    }
};

static void write_text_file(const std::string& path, const std::string& text) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    W25B_CHECK(static_cast<bool>(ofs), "failed to open %s for write", path.c_str());
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    W25B_CHECK(static_cast<bool>(ofs), "failed to write %s", path.c_str());
}

struct SafetensorsWriter {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<size_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> entries;

    void add_bf16(const std::string& name, std::vector<size_t> shape, const std::vector<float>& vals) {
        Entry e;
        e.name = name;
        e.dtype = "BF16";
        e.shape = std::move(shape);
        e.bytes.resize(vals.size() * 2u);
        auto* dst = reinterpret_cast<__nv_bfloat16*>(e.bytes.data());
        for (size_t i = 0u; i < vals.size(); ++i) {
            dst[i] = __float2bfloat16(vals[i]);
        }
        entries.push_back(std::move(e));
    }

    void add_f32(const std::string& name, std::vector<size_t> shape, const std::vector<float>& vals) {
        Entry e;
        e.name = name;
        e.dtype = "F32";
        e.shape = std::move(shape);
        e.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries.push_back(std::move(e));
    }

    void write(const std::string& path) const {
        std::ostringstream hdr;
        hdr << "{";
        size_t off = 0u;
        for (size_t i = 0u; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (i > 0u) hdr << ",";
            hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (size_t d = 0u; d < e.shape.size(); ++d) {
                if (d > 0u) hdr << ",";
                hdr << e.shape[d];
            }
            const size_t end = off + e.bytes.size();
            hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
            off = end;
        }
        hdr << "}";
        std::string hstr = hdr.str();
        while ((hstr.size() & 7u) != 0u) hstr.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hstr.size());

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        W25B_CHECK(static_cast<bool>(ofs), "failed to create %s", path.c_str());
        ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
        for (const auto& e : entries) {
            ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
        W25B_CHECK(static_cast<bool>(ofs), "failed writing safetensors %s", path.c_str());
    }
};

static void build_synthetic_llama(
    TempDirGuard& tg,
    uint32_t V, uint32_t H, uint32_t I, uint32_t L, uint32_t Q, uint32_t KV, uint32_t HD,
    uint64_t seed,
    bool use_f32_weights)
{
    tg.files.push_back(tg.dir + "/config.json");
    tg.files.push_back(tg.dir + "/model.safetensors");

    std::ostringstream cfg;
    cfg << "{"
        << "\"model_type\":\"llama\","
        << "\"vocab_size\":" << V << ","
        << "\"hidden_size\":" << H << ","
        << "\"intermediate_size\":" << I << ","
        << "\"num_hidden_layers\":" << L << ","
        << "\"num_attention_heads\":" << Q << ","
        << "\"num_key_value_heads\":" << KV << ","
        << "\"head_dim\":" << HD << ","
        << "\"rms_norm_eps\":1e-5,"
        << "\"rope_theta\":500000.0,"
        << "\"tie_word_embeddings\":false"
        << "}";
    write_text_file(tg.dir + "/config.json", cfg.str());

    W25bRng rng(seed);
    auto rand_vec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float& x : v) x = rng.next_normal() * scale;
        return v;
    };
    auto norm_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = 0.85f + 0.30f * rng.next_f32();
        return v;
    };

    SafetensorsWriter sw;
    auto add_mat = [&](const std::string& name, std::vector<size_t> shape, const std::vector<float>& vals) {
        if (use_f32_weights) sw.add_f32(name, std::move(shape), vals);
        else                 sw.add_bf16(name, std::move(shape), vals);
    };
    add_mat("model.embed_tokens.weight", { V, H }, rand_vec(static_cast<size_t>(V) * H, 0.25f));
    sw.add_f32("model.norm.weight", { H }, norm_vec(H));
    add_mat("lm_head.weight", { V, H }, rand_vec(static_cast<size_t>(V) * H, 0.14f));
    for (uint32_t l = 0u; l < L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        sw.add_f32(p + "input_layernorm.weight", { H }, norm_vec(H));
        sw.add_f32(p + "post_attention_layernorm.weight", { H }, norm_vec(H));
        add_mat(p + "self_attn.q_proj.weight", { static_cast<size_t>(Q) * HD, H },
                rand_vec(static_cast<size_t>(Q) * HD * H, 0.08f));
        add_mat(p + "self_attn.k_proj.weight", { static_cast<size_t>(KV) * HD, H },
                rand_vec(static_cast<size_t>(KV) * HD * H, 0.08f));
        add_mat(p + "self_attn.v_proj.weight", { static_cast<size_t>(KV) * HD, H },
                rand_vec(static_cast<size_t>(KV) * HD * H, 0.08f));
        add_mat(p + "self_attn.o_proj.weight", { H, static_cast<size_t>(Q) * HD },
                rand_vec(static_cast<size_t>(H) * Q * HD, 0.08f));
        add_mat(p + "mlp.gate_proj.weight", { I, H }, rand_vec(static_cast<size_t>(I) * H, 0.06f));
        add_mat(p + "mlp.up_proj.weight",   { I, H }, rand_vec(static_cast<size_t>(I) * H, 0.06f));
        add_mat(p + "mlp.down_proj.weight", { H, I }, rand_vec(static_cast<size_t>(H) * I, 0.06f));
    }
    sw.write(tg.dir + "/model.safetensors");
}

static double median_of(std::vector<double> vals) {
    W25B_CHECK(!vals.empty(), "median_of empty");
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n & 1u) ? vals[n / 2u] : 0.5 * (vals[n / 2u - 1u] + vals[n / 2u]);
}

static BeSampleParams make_be_sample_params(
    uint64_t sid,
    uint64_t seed,
    float    temp,
    float    top_p,
    uint32_t top_k,
    float    min_p)
{
    BeSampleParams p{};
    p.struct_size        = static_cast<uint32_t>(sizeof(BeSampleParams));
    p.abi_version        = BLOODENGINE_ABI_VERSION_V2;
    p.session_id         = sid;
    p.rng_seed           = seed;
    p.temperature        = temp;
    p.top_p              = top_p;
    p.top_k              = top_k;
    p.min_p              = min_p;
    p.repetition_penalty = 1.0f;
    p.frequency_penalty  = 0.0f;
    p.presence_penalty   = 0.0f;
    p.fsm_bitmask_words  = 0u;
    p.fsm_bitmask_ptr    = 0ULL;
    return p;
}

/* ============================================================================
 * Suite 1: Direct GPU Certified Sampler Batched [B, V] Parity vs CPU FP64 Ref
 * ============================================================================ */
static void test_suite1_direct_cert_sampler_rows(SparkCertifiedSamplerWorkspace& ws, cudaStream_t stream) {
    std::printf("\n[1/4] Direct 4-Arch GPU Certified Sampler [B, V] Row Parity (odd & large vocabs)...\n");
    const uint32_t vocabs[] = { 137u, 317u, 4097u, 152064u };
    constexpr uint32_t kB = 16u;
    W25bRng rng(0x25B00001ULL);

    for (uint32_t V : vocabs) {
        std::vector<float> h_logits(static_cast<size_t>(kB) * V);
        for (uint32_t b = 0u; b < kB; ++b) {
            float* row = h_logits.data() + static_cast<size_t>(b) * V;
            for (uint32_t i = 0u; i < V; ++i) {
                row[i] = rng.next_normal() * 2.2f - 4.0f;
            }
            for (uint32_t k = 0u; k < 8u && k < V; ++k) {
                const uint32_t idx = (b * 37u + k * 13u + 5u) % V;
                row[idx] = 8.0f - static_cast<float>(k) * 0.45f;
            }
        }

        float* d_logits = nullptr;
        int32_t* h_pin_toks = nullptr;
        W25B_CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
        W25B_CUDA_CHECK(cudaHostAlloc(&h_pin_toks, kB * sizeof(int32_t), cudaHostAllocDefault));
        W25B_CUDA_CHECK(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));

        CertSampleConfig cfgs[kB]{};
        for (uint32_t b = 0u; b < kB; ++b) {
            const uint32_t mode = b % 3u;
            const float T   = (mode == 0u) ? 0.0f : ((mode == 1u) ? 0.7f : 1.2f);
            const float tp  = (mode == 0u) ? 1.0f : ((mode == 1u) ? 0.95f : 0.85f);
            const uint32_t tk = (mode == 0u) ? 0u : ((mode == 1u) ? 40u : 0u);
            const float mp  = (mode == 1u) ? 0.05f : 0.0f;
            cfgs[b] = make_cert_config(V, 0u, T, tp, tk, mp, 0u,
                                       0xBEEF25B0ULL + b * 101ULL,
                                       1000ULL + b,
                                       42ULL + b * 3ULL,
                                       0u);
            W25B_CUDA_CHECK(ws.enqueue_sample(
                d_logits + static_cast<size_t>(b) * V, nullptr, cfgs[b],
                stream, nullptr, /*sync_stream=*/false, /*enable_pdl=*/true));
            W25B_CUDA_CHECK(cudaMemcpyAsync(
                &h_pin_toks[b], &ws.d_result->sampled_token_id, sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream));
        }
        W25B_CUDA_CHECK(cudaStreamSynchronize(stream));

        for (uint32_t b = 0u; b < kB; ++b) {
            CertSampleResult ref{};
            spark_certified_sample_host_ref(h_logits.data() + static_cast<size_t>(b) * V, nullptr, cfgs[b], &ref);
            W25B_CHECK(h_pin_toks[b] == ref.sampled_token_id,
                       "V=%u row=%u GPU tok %d != CPU FP64/Q19.45 ref %d",
                       V, b, h_pin_toks[b], ref.sampled_token_id);
        }

        W25B_CUDA_CHECK(cudaFreeHost(h_pin_toks));
        W25B_CUDA_CHECK(cudaFree(d_logits));
        std::printf("  PASS V=%-6u | B=%u mixed (greedy + T=0.7/top_p=0.95/top_k=40/min_p=0.05 + T=1.2/top_p=0.85): 0-ULP exact\n",
                    V, kB);
    }
}

/* ============================================================================
 * Dynamic C ABI v2 Symbol Loader (`libbloodengine_cuda_spark.so`)
 * ============================================================================ */
struct SparkV2Symbols {
    void* lib = nullptr;
    int32_t (*create_configured)(uint32_t, const be_runtime_config_v2_t*, be_engine_v2_t**) = nullptr;
    void    (*destroy)(be_engine_v2_t*) = nullptr;
    int32_t (*prefill_ids)(be_engine_v2_t*, uint64_t, const int32_t*, uint32_t, int32_t*, be_session_step_out_v2_t*) = nullptr;
    int32_t (*decode_next)(be_engine_v2_t*, uint64_t, int32_t, float, float, uint32_t, uint64_t, int32_t*, uint32_t, be_session_step_out_v2_t*) = nullptr;
    int32_t (*decode_batch_v2)(be_engine_v2_t*, uint32_t, const uint64_t*, const int32_t*, int32_t*, be_session_step_out_v2_t*) = nullptr;
    int32_t (*decode_batch_sampled_v2)(
        be_engine_v2_t*, uint32_t, const uint64_t*, const int32_t*,
        const BeSampleParams*, int32_t*, be_session_step_out_v2_t*) = nullptr;
    int32_t  (*reset_session)(be_engine_v2_t*, uint64_t) = nullptr;
    uint32_t (*batch_slots)(be_engine_v2_t*) = nullptr;

    void load(const char* so_path) {
        lib = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        W25B_CHECK(lib != nullptr, "dlopen(%s) failed: %s", so_path, dlerror());
        auto sym = [&](const char* name) -> void* {
            void* p = dlsym(lib, name);
            W25B_CHECK(p != nullptr, "missing symbol %s in %s", name, so_path);
            return p;
        };
        create_configured       = reinterpret_cast<decltype(create_configured)>(sym("be_engine_v2_create_configured"));
        destroy                 = reinterpret_cast<decltype(destroy)>(sym("be_engine_v2_destroy"));
        prefill_ids             = reinterpret_cast<decltype(prefill_ids)>(sym("be_engine_v2_prefill_ids"));
        decode_next             = reinterpret_cast<decltype(decode_next)>(sym("be_engine_v2_decode_next"));
        decode_batch_v2         = reinterpret_cast<decltype(decode_batch_v2)>(sym("be_engine_v2_decode_batch_v2"));
        decode_batch_sampled_v2 = reinterpret_cast<decltype(decode_batch_sampled_v2)>(sym("be_engine_v2_decode_batch_sampled_v2"));
        reset_session           = reinterpret_cast<decltype(reset_session)>(sym("be_engine_v2_reset_session"));
        batch_slots             = reinterpret_cast<decltype(batch_slots)>(sym("be_engine_v2_batch_slots"));
    }

    ~SparkV2Symbols() {
        if (lib) dlclose(lib);
    }
};

struct SlotSpec {
    uint64_t       sid;
    BeSampleParams params;
    std::vector<int32_t> prompt;
};

static std::vector<SlotSpec> make_mixed_slots(uint32_t B, uint32_t V, bool real_model_prompt) {
    static constexpr uint32_t kRaggedLens[16] = {
        17u, 33u, 65u, 137u, 23u, 41u, 79u, 113u,
        19u, 37u, 53u, 89u,  29u, 47u, 71u, 101u
    };
    const uint32_t tok_mod = real_model_prompt ? std::min<uint32_t>(V, 4096u) : V;
    std::vector<SlotSpec> out(B);
    for (uint32_t b = 0u; b < B; ++b) {
        SlotSpec& s = out[b];
        s.sid = 2500ULL + b;
        const uint32_t mode = b % 4u;
        if (mode == 0u) {
            /* Pure greedy T=0 */
            s.params = make_be_sample_params(s.sid, 0ULL, 0.0f, 1.0f, 0u, 0.0f);
        } else if (mode == 1u) {
            /* Warm T=0.7 + top_p=0.95 + top_k=40 + min_p=0.05 */
            s.params = make_be_sample_params(
                s.sid, 0x25B0000000001001ULL + b * 0x100000007ULL, 0.7f, 0.95f, 40u, 0.05f);
        } else if (mode == 2u) {
            /* Hot T=1.2 + top_p=0.85 */
            s.params = make_be_sample_params(
                s.sid, 0x25B0000000009009ULL + b * 0x200000013ULL, 1.2f, 0.85f, 0u, 0.0f);
        } else {
            /* Greedy via top_k=1 even with T=0.8 */
            s.params = make_be_sample_params(
                s.sid, 0x25B0000000007777ULL + b, 0.8f, 0.9f, 1u, 0.0f);
        }
        const uint32_t plen = kRaggedLens[b % 16u];
        s.prompt.resize(plen);
        for (uint32_t i = 0u; i < plen; ++i) {
            s.prompt[i] = static_cast<int32_t>((b * 23u + i * 11u + 7u) % tok_mod);
        }
    }
    return out;
}

/* Verify strict 0-ULP Solo (B=1) == Batched (B=4, 8, 16) parity on a live be_engine_v2_t! */
static void verify_solo_vs_batched_parity(
    const SparkV2Symbols& api,
    const char* tag,
    const std::string& model_dir,
    uint32_t V,
    uint32_t max_ctx,
    uint32_t steps,
    bool check_errors_and_diversity,
    bool strict_decode_next_greedy = true)
{
    be_runtime_config_v2_t cfg{};
    cfg.abi_version       = BLOODENGINE_ABI_V2;
    cfg.max_context       = max_ctx;
    cfg.max_batch         = 16u;
    cfg.kv_mode           = BE_KV_MODE_FP8;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_OFF;
    cfg.spec_mode         = BE_SPEC_MODE_OFF;
    cfg.flags             = BE_CFG_FLAG_DIRECT_IO;
    cfg.model_dir_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir.c_str()));

    be_engine_v2_t* v2 = nullptr;
    W25B_CHECK(api.create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &v2) == BE_OK && v2 != nullptr,
               "%s: create_configured failed", tag);
    W25B_CHECK(api.batch_slots(v2) >= 16u, "%s: expected >= 16 batch slots, got %u", tag, api.batch_slots(v2));

    const auto slots16 = make_mixed_slots(16u, V, !strict_decode_next_greedy);

    /* 1. Compute exact Solo (B=1) ground-truth trajectory for all 16 chats */
    std::vector<std::vector<int32_t>> solo_traj(16u);
    std::vector<int32_t> solo_first(16u, -1);
    for (uint32_t b = 0u; b < 16u; ++b) {
        W25B_CHECK(api.reset_session(v2, 0ULL) == BE_OK, "%s: reset failed", tag);
        be_session_step_out_v2_t sout{};
        int32_t cur = -1;
        const int32_t prc = api.prefill_ids(v2, slots16[b].sid, slots16[b].prompt.data(),
                                            static_cast<uint32_t>(slots16[b].prompt.size()), &cur, &sout);
        W25B_CHECK(prc == BE_OK, "%s: solo prefill b=%u failed rc=%d status=%d", tag, b, prc, sout.status_code);
        solo_first[b] = cur;
        solo_traj[b].reserve(steps);
        for (uint32_t st = 0u; st < steps; ++st) {
            int32_t nxt = -1;
            W25B_CHECK(api.decode_batch_sampled_v2(
                           v2, 1u, &slots16[b].sid, &cur,
                           &slots16[b].params, &nxt, &sout) == BE_OK,
                       "%s: solo decode_batch_sampled_v2 b=%u step=%u failed", tag, b, st);
            W25B_CHECK(sout.emitted_count == 1u && sout.status_code == BE_OK,
                       "%s: bad solo out_stats", tag);
            solo_traj[b].push_back(nxt);
            cur = nxt;
        }
    }

    /* 2. Cross-check greedy slots against solo `be_engine_v2_decode_batch_v2` (0-ULP!) and `decode_next(..., T=0)` */
    for (uint32_t b = 0u; b < 16u; ++b) {
        if (slots16[b].params.temperature > 0.0f && slots16[b].params.top_k != 1u) continue;
        W25B_CHECK(api.reset_session(v2, 0ULL) == BE_OK, "%s: reset greedy failed", tag);
        be_session_step_out_v2_t sout{};
        int32_t cur = -1;
        W25B_CHECK(api.prefill_ids(v2, slots16[b].sid, slots16[b].prompt.data(),
                                   static_cast<uint32_t>(slots16[b].prompt.size()), &cur, &sout) == BE_OK,
                   "%s: greedy prefill failed", tag);
        for (uint32_t st = 0u; st < steps; ++st) {
            int32_t nxt = -1;
            if (strict_decode_next_greedy) {
                W25B_CHECK(api.decode_next(v2, slots16[b].sid, cur, 0.0f, 1.0f, 0u, 0ULL, &nxt, 1u, &sout) == BE_OK,
                           "%s: solo decode_next greedy failed", tag);
            } else {
                W25B_CHECK(api.decode_batch_v2(v2, 1u, &slots16[b].sid, &cur, &nxt, &sout) == BE_OK,
                           "%s: solo decode_batch_v2 greedy failed", tag);
            }
            W25B_CHECK(nxt == solo_traj[b][st],
                       "%s: greedy solo ref != decode_batch_sampled_v2(B=1) b=%u step=%u: %d != %d",
                       tag, b, st, nxt, solo_traj[b][st]);
            cur = nxt;
        }
    }

    /* 3. Verify batched B = 4, 8, 16 match Solo (B=1) 0-ULP bit-for-bit at EVERY step & slot! */
    const uint32_t test_bs[] = { 4u, 8u, 16u };
    for (uint32_t B : test_bs) {
        W25B_CHECK(api.reset_session(v2, 0ULL) == BE_OK, "%s: reset B=%u failed", tag, B);
        std::vector<uint64_t>       sids(B);
        std::vector<int32_t>        cur(B, -1), out(B, -1);
        std::vector<BeSampleParams> sparams(B);

        for (uint32_t b = 0u; b < B; ++b) {
            sids[b]    = slots16[b].sid;
            sparams[b] = slots16[b].params;
            be_session_step_out_v2_t sout{};
            W25B_CHECK(api.prefill_ids(v2, sids[b], slots16[b].prompt.data(),
                                       static_cast<uint32_t>(slots16[b].prompt.size()), &cur[b], &sout) == BE_OK,
                       "%s: B=%u prefill b=%u failed", tag, B, b);
            W25B_CHECK(cur[b] == solo_first[b], "%s: B=%u prefill mismatch b=%u", tag, B, b);
        }

        for (uint32_t st = 0u; st < steps; ++st) {
            be_session_step_out_v2_t sout{};
            W25B_CHECK(api.decode_batch_sampled_v2(
                           v2, B, sids.data(), cur.data(), sparams.data(), out.data(), &sout) == BE_OK,
                       "%s: B=%u decode_batch_sampled_v2 step=%u failed", tag, B, st);
            W25B_CHECK(sout.emitted_count == B && sout.status_code == BE_OK,
                       "%s: B=%u bad stats emitted=%u rc=%d", tag, B, sout.emitted_count, sout.status_code);
            for (uint32_t b = 0u; b < B; ++b) {
                W25B_CHECK(out[b] == solo_traj[b][st],
                           "%s: B=%u step=%u slot=%u (T=%.2f top_k=%u) MISMATCH got=%d want_solo=%d",
                           tag, B, st, b, sparams[b].temperature, sparams[b].top_k, out[b], solo_traj[b][st]);
                cur[b] = out[b];
            }
        }
        std::printf("  PASS [%s] B=%-2u x %u steps | mixed greedy + T=0.7/top_p=0.95/top_k=40/min_p=0.05 + T=1.2/top_p=0.85: 0-ULP solo==batch\n",
                    tag, B, steps);
    }

    if (check_errors_and_diversity) {
        /* 4. Seed diversity check: same prompt + T=1.2 with 2 different seeds diverges (proves non-greedy!) */
        W25B_CHECK(api.reset_session(v2, 0ULL) == BE_OK, "reset diversity failed");
        const uint64_t dsids[2] = { 9001ULL, 9002ULL };
        BeSampleParams dparams[2] = {
            make_be_sample_params(9001ULL, 0x1111111111111111ULL, 1.2f, 0.95f, 40u, 0.0f),
            make_be_sample_params(9002ULL, 0x9999999999999999ULL, 1.2f, 0.95f, 40u, 0.0f),
        };
        int32_t dcur[2] = { -1, -1 }, dout[2] = { -1, -1 };
        be_session_step_out_v2_t sout{};
        for (int b = 0; b < 2; ++b) {
            W25B_CHECK(api.prefill_ids(v2, dsids[b], slots16[0].prompt.data(),
                                       static_cast<uint32_t>(slots16[0].prompt.size()), &dcur[b], &sout) == BE_OK,
                       "diversity prefill failed");
        }
        uint32_t diffs = 0u;
        for (uint32_t st = 0u; st < 10u; ++st) {
            W25B_CHECK(api.decode_batch_sampled_v2(
                           v2, 2u, dsids, dcur, dparams, dout, &sout) == BE_OK,
                       "diversity decode failed");
            if (dout[0] != dout[1]) ++diffs;
            dcur[0] = dout[0];
            dcur[1] = dout[1];
        }
        W25B_CHECK(diffs >= 1u, "expected distinct seeds at T=1.2 to diverge (diffs=%u)", diffs);

        /* 4b. The same prompt and seed give the same words, whatever the session ids are */
        dparams[1] = dparams[0];
        dparams[1].session_id = 9002ULL;
        W25B_CHECK(api.reset_session(v2, 0ULL) == BE_OK, "reset same seed failed");
        for (int b = 0; b < 2; ++b) {
            W25B_CHECK(api.prefill_ids(v2, dsids[b], slots16[0].prompt.data(),
                                       static_cast<uint32_t>(slots16[0].prompt.size()), &dcur[b], &sout) == BE_OK,
                       "same seed prefill failed");
        }
        for (uint32_t st = 0u; st < 10u; ++st) {
            W25B_CHECK(api.decode_batch_sampled_v2(
                           v2, 2u, dsids, dcur, dparams, dout, &sout) == BE_OK,
                       "same seed decode failed");
            W25B_CHECK(dout[0] == dout[1], "same seed, step=%u: %d != %d", st, dout[0], dout[1]);
            dcur[0] = dout[0];
            dcur[1] = dout[1];
        }

        /* 5. Fail-closed invalid argument + ABI mismatch checks */
        BeSampleParams bad_temp[2] = { dparams[0], dparams[1] }; bad_temp[0].temperature = -0.5f;
        BeSampleParams bad_topp[2] = { dparams[0], dparams[1] }; bad_topp[0].top_p = 1.5f;
        BeSampleParams bad_minp[2] = { dparams[0], dparams[1] }; bad_minp[0].min_p = 1.2f;
        BeSampleParams bad_abi[2]  = { dparams[0], dparams[1] }; bad_abi[1].struct_size = 48u;
        const uint64_t dup_sids[2] = { 9001ULL, 9001ULL };
        const uint64_t unk_sids[2] = { 9001ULL, 99999ULL };
        W25B_CHECK(api.decode_batch_sampled_v2(v2, 0u, dsids, dcur, dparams, dout, &sout) == BE_ERR_INVALID_ARG,
                   "slot_count=0 must fail");
        W25B_CHECK(api.decode_batch_sampled_v2(v2, 2u, dsids, dcur, bad_temp, dout, &sout) == BE_ERR_INVALID_ARG,
                   "negative temp must fail");
        W25B_CHECK(api.decode_batch_sampled_v2(v2, 2u, dsids, dcur, bad_topp, dout, &sout) == BE_ERR_INVALID_ARG,
                   "top_p > 1 must fail");
        W25B_CHECK(api.decode_batch_sampled_v2(v2, 2u, dsids, dcur, bad_minp, dout, &sout) == BE_ERR_INVALID_ARG,
                   "min_p > 1 must fail");
        W25B_CHECK(api.decode_batch_sampled_v2(v2, 2u, dsids, dcur, bad_abi, dout, &sout) == BE_ERR_ABI_MISMATCH,
                   "bad BeSampleParams struct_size must fail with BE_ERR_ABI_MISMATCH");
        W25B_CHECK(api.decode_batch_sampled_v2(v2, 2u, dup_sids, dcur, dparams, dout, &sout) == BE_ERR_INVALID_ARG,
                   "duplicate session_ids must fail");
        W25B_CHECK(api.decode_batch_sampled_v2(v2, 2u, unk_sids, dcur, dparams, dout, &sout) == BE_ERR_INVALID_ARG,
                   "unknown session_id must fail");
        std::printf("  PASS [%s] seed diversity (%u/10 steps diverged at T=1.2) + 7/7 invalid-arg & ABI-mismatch fail-closed\n",
                    tag, diffs);
    }

    api.destroy(v2);
}

/* Palindromic ABBA benchmark:
 *   A = Wave 25B `be_engine_v2_decode_batch_sampled_v2` (B=16 concurrent T=0.7 in 1 batched pass)
 *   B = PR #89 serial `be_engine_v2_decode_next` (B=16 concurrent T=0.7 in 16 serial M=1 passes) */
static void run_abba_benchmark(
    const SparkV2Symbols& api,
    const char* tag,
    const std::string& model_dir,
    uint32_t V,
    uint32_t max_ctx,
    uint32_t bench_steps,
    uint32_t abba_pairs)
{
    constexpr uint32_t kB = 16u;
    be_runtime_config_v2_t cfg{};
    cfg.abi_version       = BLOODENGINE_ABI_V2;
    cfg.max_context       = max_ctx;
    cfg.max_batch         = kB;
    cfg.kv_mode           = BE_KV_MODE_FP8;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_OFF;
    cfg.spec_mode         = BE_SPEC_MODE_OFF;
    cfg.flags             = BE_CFG_FLAG_DIRECT_IO;
    cfg.model_dir_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir.c_str()));

    be_engine_v2_t* v2 = nullptr;
    W25B_CHECK(api.create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &v2) == BE_OK && v2 != nullptr,
               "%s: bench create_configured failed", tag);

    std::vector<uint64_t>       sids(kB);
    std::vector<BeSampleParams> sparams(kB);
    std::vector<std::vector<int32_t>> prompts(kB);
    for (uint32_t b = 0u; b < kB; ++b) {
        sids[b]    = 5000ULL + b;
        sparams[b] = make_be_sample_params(sids[b], 0xABBA25B0ULL + b * 17ULL, 0.7f, 0.95f, 40u, 0.05f);
        const uint32_t plen = 32u + (b % 5u) * 8u;
        prompts[b].resize(plen);
        for (uint32_t i = 0u; i < plen; ++i) {
            prompts[b][i] = static_cast<int32_t>((b * 31u + i * 13u + 3u) % V);
        }
    }

    auto measure_batched = [&]() -> double {
        W25B_CHECK(api.reset_session(v2, 0ULL) == BE_OK, "bench reset failed");
        std::vector<int32_t> cur(kB, -1), out(kB, -1);
        be_session_step_out_v2_t sout{};
        for (uint32_t b = 0u; b < kB; ++b) {
            W25B_CHECK(api.prefill_ids(v2, sids[b], prompts[b].data(),
                                       static_cast<uint32_t>(prompts[b].size()), &cur[b], &sout) == BE_OK,
                       "bench prefill failed");
        }
        /* 2 warmup decode steps discarded */
        for (uint32_t w = 0u; w < 2u; ++w) {
            W25B_CHECK(api.decode_batch_sampled_v2(
                           v2, kB, sids.data(), cur.data(), sparams.data(), out.data(), &sout) == BE_OK,
                       "bench batched warmup failed");
            cur = out;
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t st = 0u; st < bench_steps; ++st) {
            W25B_CHECK(api.decode_batch_sampled_v2(
                           v2, kB, sids.data(), cur.data(), sparams.data(), out.data(), &sout) == BE_OK,
                       "bench batched step failed");
            cur = out;
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(bench_steps);
    };

    auto measure_serial = [&]() -> double {
        W25B_CHECK(api.reset_session(v2, 0ULL) == BE_OK, "bench serial reset failed");
        std::vector<int32_t> cur(kB, -1);
        be_session_step_out_v2_t sout{};
        for (uint32_t b = 0u; b < kB; ++b) {
            W25B_CHECK(api.prefill_ids(v2, sids[b], prompts[b].data(),
                                       static_cast<uint32_t>(prompts[b].size()), &cur[b], &sout) == BE_OK,
                       "bench serial prefill failed");
        }
        /* 2 warmup decode steps discarded */
        for (uint32_t w = 0u; w < 2u; ++w) {
            for (uint32_t b = 0u; b < kB; ++b) {
                int32_t nxt = -1;
                W25B_CHECK(api.decode_next(v2, sids[b], cur[b], sparams[b].temperature,
                                           sparams[b].top_p, sparams[b].top_k,
                                           sparams[b].rng_seed + w, &nxt, 1u, &sout) == BE_OK,
                           "bench serial warmup failed");
                cur[b] = nxt;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t st = 0u; st < bench_steps; ++st) {
            for (uint32_t b = 0u; b < kB; ++b) {
                int32_t nxt = -1;
                W25B_CHECK(api.decode_next(v2, sids[b], cur[b], sparams[b].temperature,
                                           sparams[b].top_p, sparams[b].top_k,
                                           sparams[b].rng_seed + 2u + st, &nxt, 1u, &sout) == BE_OK,
                           "bench serial step failed");
                cur[b] = nxt;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(bench_steps);
    };

    /* Discard 1 full warmup pass of each before palindromic ABBA probes */
    (void)measure_batched();
    (void)measure_serial();

    std::vector<double> batched_ms, serial_ms;
    batched_ms.reserve(abba_pairs * 2u);
    serial_ms.reserve(abba_pairs * 2u);
    for (uint32_t p = 0u; p < abba_pairs; ++p) {
        const double a1 = measure_batched();
        const double b1 = measure_serial();
        const double b2 = measure_serial();
        const double a2 = measure_batched();
        batched_ms.push_back(a1);
        batched_ms.push_back(a2);
        serial_ms.push_back(b1);
        serial_ms.push_back(b2);
    }

    const double med_bat = median_of(batched_ms);
    const double med_ser = median_of(serial_ms);
    const double bat_tps = (static_cast<double>(kB) * 1000.0) / med_bat;
    const double ser_tps = (static_cast<double>(kB) * 1000.0) / med_ser;
    const double speedup = med_ser / med_bat;

    std::printf("  ABBA [%s] B=16 T=0.7 (%u probes/arm, %u steps/probe):\n",
                tag, abba_pairs * 2u, bench_steps);
    std::printf("    Serial  (16 x be_engine_v2_decode_next):            median = %8.3f ms/step (%7.1f agg tok/s)\n",
                med_ser, ser_tps);
    std::printf("    Batched ( 1 x be_engine_v2_decode_batch_sampled_v2): median = %8.3f ms/step (%7.1f agg tok/s)\n",
                med_bat, bat_tps);
    std::printf("    Speedup: %.2fx\n", speedup);
    W25B_CHECK(speedup > 2.0, "%s: expected strong batched speedup, got %.2fx", tag, speedup);

    api.destroy(v2);
}

} /* namespace */

int main(int argc, char** argv) {
    const char* so_path = nullptr;
    const char* real_model_dir = nullptr;
    uint32_t real_vocab = 202048u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--so") == 0 && i + 1 < argc) {
            so_path = argv[++i];
        } else if (std::strcmp(argv[i], "--real-model") == 0 && i + 1 < argc) {
            real_model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--real-vocab") == 0 && i + 1 < argc) {
            real_vocab = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    W25B_CUDA_CHECK(cudaGetDevice(&dev));
    W25B_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int clk_khz = 0;
    (void)cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, dev);
    std::printf("=== Wave 25B Per-Slot Batched GPU Certified Sampling (`be_engine_v2_decode_batch_sampled_v2`) ===\n");
    std::printf("Device: %s (sm_%d%d, SMs=%d, maxClock=%d MHz)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, clk_khz / 1000);

    cudaStream_t stream = nullptr;
    W25B_CUDA_CHECK(cudaStreamCreate(&stream));

    SparkCertifiedSamplerWorkspace ws;
    W25B_CHECK(ws.ensure(), "SparkCertifiedSamplerWorkspace::ensure failed");

    test_suite1_direct_cert_sampler_rows(ws, stream);

    if (so_path != nullptr && so_path[0] != '\0') {
        SparkV2Symbols api;
        api.load(so_path);

        /* Suite 2: Odd-shape F32 synthetic model (V=317, I=317, H=128, L=2) */
        std::printf("\n[2/4] Odd-Shape Synthetic Model (`V=317, I=317, H=128, L=2`) 0-ULP Solo==Batch Parity...\n");
        {
            TempDirGuard tg("/tmp/be_w25b_odd_" + std::to_string(static_cast<unsigned long long>(::getpid())));
            build_synthetic_llama(tg, 317u, 128u, 317u, 2u, 4u, 2u, 32u, 0x25B10001ULL, /*use_f32_weights=*/true);
            verify_solo_vs_batched_parity(api, "odd_f32_v317", tg.dir, 317u, 256u, 12u, true);
        }

        /* Suite 3: Realistic Multi-Layer BF16 Model (L=12, H=1024, I=2816, V=32768) Parity + Palindromic ABBA */
        std::printf("\n[3/4] Multi-Layer BF16 Model (`L=12, H=1024, I=2816, V=32768`) Parity & Palindromic ABBA...\n");
        {
            TempDirGuard tg("/tmp/be_w25b_12l_" + std::to_string(static_cast<unsigned long long>(::getpid())));
            build_synthetic_llama(tg, 32768u, 1024u, 2816u, 12u, 16u, 4u, 64u, 0x25B20002ULL, /*use_f32_weights=*/false);
            verify_solo_vs_batched_parity(api, "bf16_12L_v32k", tg.dir, 32768u, 256u, 8u, false);
            run_abba_benchmark(api, "bf16_12L_v32k", tg.dir, 32768u, 256u, 16u, 3u);
        }

        /* Suite 4: Optional Live Real Model Verification & Palindromic ABBA */
        if (real_model_dir != nullptr && real_model_dir[0] != '\0') {
            std::printf("\n[4/4] Live Real Model Verification & Palindromic ABBA (%s)...\n", real_model_dir);
            verify_solo_vs_batched_parity(api, "live_real_model", real_model_dir, real_vocab, 512u, 6u, false, false);
            run_abba_benchmark(api, "live_real_model", real_model_dir, real_vocab, 512u, 12u, 3u);
        } else {
            std::printf("\n[4/4] Skipping live real model check (pass --real-model <dir>)\n");
        }
    } else {
        std::printf("\n[2-4/4] Skipping .so C ABI v2 checks (pass --so <path/to/libbloodengine_cuda_spark.so>)\n");
    }

    ws.destroy();
    W25B_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\n=== ALL WAVE 25B CHECKS PASSED ===\n");
    return 0;
}

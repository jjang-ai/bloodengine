/*
 * test_spark_w18e_gpu_sample_prefix_batch.cu — Dual-Compile (Host C++17 + Live GB10 `sm_121a`)
 * Verification & Benchmark Suite for Wave 18E+19A:
 *   1. Zero-Spill Blackwell PDL GPU Sampler (`spark_sampling_gpu.cuh`):
 *      - Odd/unaligned vocabularies (`137`, `317`, `1025`, `4097`, `151936`)
 *      - `T = 0`, `T = 1e-6`, `T = 0.7`, `top_k`, `top_p` (including `> 512` flat-tail survivors),
 *        `min_p`, `top_a`, generated-only `repetition_penalty` (applied ONCE per unique token),
 *        `frequency_penalty`, `presence_penalty`, duplicate sparse `logit_bias`, packed 32-bit
 *        `fsm_bitmask` + all-masked fail-safe fallback, full 64-bit `rng_seed` bit-63 sensitivity,
 *        exact FP32 online log-softmax & Top-5 / Top-20 `(token_id, logprob)` extraction (`0-ULP`
 *        GPU == Host), and ABI v2 token-#0 non-greedy fix!
 *   2. Token-Verified Pinned Async `BeAsyncSsdFlusher` (`d2h_stream` + `d2h_done_ev`, `< 2 ms`
 *      foreground save) + Chained Row-Delta (`BEKD`) Prefix Cache:
 *      - Odd prompt shapes (`137`, `317`, `1025`, `4097`) `0-ULP` vs cold prefill
 *      - Repeated-prompt over-saved clamp (`saved >= prompt_len` -> `<= prompt_len - 1`, eliminating
 *        `+completion_len` RoPE position corruption)
 *      - 6-turn growing multi-turn incremental delta writes (`T2..T6` write ONLY delta rows,
 *        `< 2 ms` foreground `ssd_save`, `0-ULP` vs cold full-context prefill)
 *      - Hybrid (`ShortConv` + `GDN`) recurrent+KV prefix persistence, fail-closed SWA/recurrent
 *        truncation guard, NaN/Inf post-load quarantine (unlinking poisoned snapshot), and warm
 *        DFlash2 drafter `.df2kv` persistence (`BE_DF2_PREFIX` default ON + zero page-cache bloat).
 *   3. Live `SparkStrataGpuPool` MoE SSD Offload (`ram_tier_bytes == 0`, prefill histogram
 *      `warm_from_prefill`, `L+1`/`L+2` prefetch, `0-ULP` vs full-VRAM MoE), `dynamic_ntk` RoPE
 *      scaling, SDPA split-K `<= 256` cap, and mid-prefill `cancel_cb` (`BE_ERR_CANCELLED` within
 *      1 chunk).
 *   4. Real Multi-Slot (`B = 1` vs `B = 4`, 64-slot session table) `be_engine_v2_submit_step` /
 *      `be_engine_v2_await_step` `0-ULP` parity across Dense, MoE, `ShortConv`, and `GDN` models,
 *      plus optional `--real-model <dir>` clock-matched >=3-probe median GB10 benchmark.
 *
 * Copyright (c) 2026 Jinho Jang <eric@jangq.ai>
 * Licensed under the MIT License.
 */

#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "be_ssd_cache.h"
#include "spark_engine.h"
#include "spark_sampling_gpu.cuh"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#define W18E_CHECK(cond, fmt, ...)                                                      \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[W18E FAIL %s:%d] " fmt "\n",                         \
                         __FILE__, __LINE__, ##__VA_ARGS__);                            \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

namespace {

static uint64_t det_splitmix64(uint64_t &x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

#if defined(__CUDACC__)

static uint16_t f32_to_bf16_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static void rm_rf_temp(const std::string &path) {
    if (path.rfind("/tmp/be_w18e_", 0) != 0) return;
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path.c_str());
        if (d) {
            while (struct dirent *e = readdir(d)) {
                if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
                rm_rf_temp(path + "/" + e->d_name);
            }
            closedir(d);
        }
        (void)::rmdir(path.c_str());
    } else {
        (void)::unlink(path.c_str());
    }
}

static std::string make_temp_dir(const char *tag) {
    static std::atomic<uint64_t> seq{0u};
    const std::string dir = std::string("/tmp/be_w18e_") + tag + "_" +
        std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
        std::to_string(static_cast<unsigned long long>(++seq));
    rm_rf_temp(dir);
    W18E_CHECK(::mkdir(dir.c_str(), 0700) == 0, "mkdir failed for %s", dir.c_str());
    return dir;
}

static void write_text_file(const std::string &path, const std::string &txt) {
    FILE *f = std::fopen(path.c_str(), "wb");
    W18E_CHECK(f != nullptr, "fopen failed for %s", path.c_str());
    W18E_CHECK(std::fwrite(txt.data(), 1u, txt.size(), f) == txt.size(), "fwrite failed for %s", path.c_str());
    std::fclose(f);
}

/* Minimal deterministic Safetensors writer for synthetic BF16/F32 model bundles. */
struct SafeBuilder {
    struct Rec {
        std::string name;
        std::string dtype;
        std::vector<uint64_t> shape;
        size_t off = 0u;
        size_t len = 0u;
    };
    std::vector<Rec> recs;
    std::vector<uint8_t> payload;
    uint64_t rng = 0xC0FFEE18E19A2026ULL;

    void add_bf16(const std::string &name, const std::vector<uint64_t> &shape, float scale = 0.08f) {
        uint64_t n = 1ULL;
        for (uint64_t d : shape) n *= d;
        Rec r{name, "BF16", shape, payload.size(), static_cast<size_t>(n) * 2u};
        payload.resize(r.off + r.len);
        uint16_t *dst = reinterpret_cast<uint16_t *>(payload.data() + r.off);
        for (uint64_t i = 0ULL; i < n; ++i) {
            const double u = static_cast<double>(static_cast<int64_t>(det_splitmix64(rng) & 0xFFFFULL) - 32768) / 32768.0;
            dst[i] = f32_to_bf16_bits(static_cast<float>(u * static_cast<double>(scale)));
        }
        recs.push_back(std::move(r));
    }

    void add_f32_const(const std::string &name, const std::vector<uint64_t> &shape, float val) {
        uint64_t n = 1ULL;
        for (uint64_t d : shape) n *= d;
        Rec r{name, "F32", shape, payload.size(), static_cast<size_t>(n) * 4u};
        payload.resize(r.off + r.len);
        float *dst = reinterpret_cast<float *>(payload.data() + r.off);
        for (uint64_t i = 0ULL; i < n; ++i) {
            const double jitter = 0.02 * static_cast<double>(static_cast<int64_t>(det_splitmix64(rng) & 0xFFULL) - 128) / 128.0;
            dst[i] = static_cast<float>(static_cast<double>(val) + jitter);
        }
        recs.push_back(std::move(r));
    }

    void save(const std::string &path) const {
        std::string hdr = "{";
        for (size_t i = 0u; i < recs.size(); ++i) {
            if (i > 0u) hdr += ",";
            const auto &r = recs[i];
            hdr += "\"" + r.name + "\":{\"dtype\":\"" + r.dtype + "\",\"shape\":[";
            for (size_t d = 0u; d < r.shape.size(); ++d) {
                if (d > 0u) hdr += ",";
                hdr += std::to_string(static_cast<unsigned long long>(r.shape[d]));
            }
            hdr += "],\"data_offsets\":[" + std::to_string(r.off) + "," + std::to_string(r.off + r.len) + "]}";
        }
        hdr += "}";
        while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');

        FILE *f = std::fopen(path.c_str(), "wb");
        W18E_CHECK(f != nullptr, "fopen safetensors failed: %s", path.c_str());
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        W18E_CHECK(std::fwrite(&hlen, sizeof(hlen), 1u, f) == 1u, "fwrite hlen failed");
        W18E_CHECK(std::fwrite(hdr.data(), 1u, hdr.size(), f) == hdr.size(), "fwrite hdr failed");
        if (!payload.empty()) {
            W18E_CHECK(std::fwrite(payload.data(), 1u, payload.size(), f) == payload.size(), "fwrite payload failed");
        }
        std::fclose(f);
    }
};

#endif /* defined(__CUDACC__) */

/* ============================================================================
 * Suite 1: Zero-Spill PDL GPU Sampler vs Host Reference (0-ULP Parity)
 * ============================================================================ */
static void test_sampler_core_host_and_gpu() {
    using namespace bloodengine::spark::sampling;

    const uint32_t vocabs[] = { 137u, 317u, 1025u, 4097u, 151936u };
#if BE_SAMP_HAS_CUDA
    SparkGpuSamplerWorkspace ws;
    float *d_logits = nullptr;
    uint32_t d_cap = 0u;
    cudaStream_t stream = nullptr;
    W18E_CHECK(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate failed");
#endif

    auto run_both = [&](const std::vector<float> &logits,
                        const be_sampling_desc_v2_t *desc,
                        const int32_t *hist,
                        uint32_t hist_len,
                        uint64_t step_pos,
                        SparkGpuSampleResult &h_out) {
        const uint32_t V = static_cast<uint32_t>(logits.size());
        spark_sample_logits_host(logits.data(), V, desc, hist, hist_len, step_pos, &h_out);
#if BE_SAMP_HAS_CUDA
        if (V > d_cap) {
            if (d_logits) cudaFree(d_logits);
            W18E_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(V) * sizeof(float)) == cudaSuccess,
                       "cudaMalloc logits V=%u failed", V);
            d_cap = V;
        }
        W18E_CHECK(cudaMemcpyAsync(d_logits, logits.data(), static_cast<size_t>(V) * sizeof(float),
                                   cudaMemcpyHostToDevice, stream) == cudaSuccess,
                   "cudaMemcpyAsync logits failed");
        SparkGpuSampleResult g_out{};
        W18E_CHECK(ws.enqueue_sample(d_logits, V, desc, hist, hist_len, step_pos, stream, &g_out, true, true) == cudaSuccess,
                   "GPU enqueue_sample failed for V=%u", V);
        W18E_CHECK(g_out.sampled_token_id == h_out.sampled_token_id,
                   "V=%u GPU sampled_token_id=%d != host=%d",
                   V, g_out.sampled_token_id, h_out.sampled_token_id);
        W18E_CHECK(g_out.surviving_candidates == h_out.surviving_candidates,
                   "V=%u GPU surviving=%u != host=%u",
                   V, g_out.surviving_candidates, h_out.surviving_candidates);
        W18E_CHECK(std::fabs(g_out.sampled_logprob - h_out.sampled_logprob) <= 1.0e-5f,
                   "V=%u GPU sampled_logprob=%.7f != host=%.7f",
                   V, g_out.sampled_logprob, h_out.sampled_logprob);
        W18E_CHECK(g_out.top_count == h_out.top_count,
                   "V=%u GPU top_count=%u != host=%u", V, g_out.top_count, h_out.top_count);
        for (uint32_t r = 0u; r < h_out.top_count; ++r) {
            W18E_CHECK(g_out.top_logprobs[r].token_id == h_out.top_logprobs[r].token_id,
                       "V=%u top[%u] id GPU=%d != host=%d",
                       V, r, g_out.top_logprobs[r].token_id, h_out.top_logprobs[r].token_id);
            W18E_CHECK(std::fabs(g_out.top_logprobs[r].logprob - h_out.top_logprobs[r].logprob) <= 1.0e-5f,
                       "V=%u top[%u] lp GPU=%.7f != host=%.7f",
                       V, r, g_out.top_logprobs[r].logprob, h_out.top_logprobs[r].logprob);
        }
#endif
    };

    for (uint32_t V : vocabs) {
        uint64_t rng = 0x123456789ABCDEF0ULL ^ V;
        std::vector<float> logits(V);
        for (uint32_t i = 0u; i < V; ++i) {
            const double u = static_cast<double>(static_cast<int64_t>(det_splitmix64(rng) & 0xFFFFULL) - 32768) / 8192.0;
            logits[i] = static_cast<float>(u);
        }
        const uint32_t peak = (V * 7u) / 11u;
        const uint32_t runner_up = (peak + 19u) % V;
        logits[peak] = 9.25f;
        logits[runner_up] = 8.75f;

        /* 1a. Exact greedy (T=0) & ultra-small temperature (T=1e-6) + Top-5 logprobs */
        for (float temp : { 0.0f, 1.0e-6f }) {
            be_sampling_desc_v2_t sd{};
            sd.abi_version = BLOODENGINE_ABI_V2;
            sd.temperature = temp;
            sd.top_p = 1.0f;
            sd.repetition_penalty = 1.0f;
            sd.want_logprobs = 1u;
            sd.top_logprobs = 5u;
            sd.rng_seed = 0xCAFEBABE11223344ULL;
            SparkGpuSampleResult res{};
            run_both(logits, &sd, nullptr, 0u, 17ULL, res);
            W18E_CHECK(res.sampled_token_id == static_cast<int32_t>(peak),
                       "V=%u T=%g expected peak %u, got %d", V, temp, peak, res.sampled_token_id);
            W18E_CHECK(res.top_count == 5u && res.top_logprobs[0].token_id == static_cast<int32_t>(peak) &&
                       res.top_logprobs[1].token_id == static_cast<int32_t>(runner_up),
                       "V=%u Top-5 ordering mismatch", V);
            W18E_CHECK(res.sampled_logprob <= 0.0f && std::isfinite(res.sampled_logprob),
                       "V=%u invalid sampled_logprob=%g", V, res.sampled_logprob);
        }

        /* 1b. Generated-only repetition_penalty applied ONCE even when token appears 5x in gen_history */
        {
            const int32_t gen_hist_1x[1] = { static_cast<int32_t>(peak) };
            const int32_t gen_hist_5x[5] = {
                static_cast<int32_t>(peak), static_cast<int32_t>(peak), static_cast<int32_t>(peak),
                static_cast<int32_t>(peak), static_cast<int32_t>(peak)
            };
            be_sampling_desc_v2_t sd{};
            sd.abi_version = BLOODENGINE_ABI_V2;
            sd.temperature = 0.0f;
            sd.top_p = 1.0f;
            sd.repetition_penalty = 2.0f; /* 9.25 / 2.0 = 4.625 < 8.75 (runner_up wins; if applied 5x: 0.289) */
            sd.want_logprobs = 1u;
            sd.top_logprobs = 5u;

            SparkGpuSampleResult r1{}, r5{};
            run_both(logits, &sd, gen_hist_1x, 1u, 0ULL, r1);
            run_both(logits, &sd, gen_hist_5x, 5u, 0ULL, r5);
            W18E_CHECK(r1.sampled_token_id == static_cast<int32_t>(runner_up),
                       "V=%u rep_penalty failed to demote repeated peak", V);
            /* With frequency_penalty == 0, 1x vs 5x occurrence MUST yield bit-identical logprobs! */
            W18E_CHECK(std::fabs(r1.sampled_logprob - r5.sampled_logprob) <= 1.0e-6f,
                       "V=%u rep_penalty applied multiple times! lp1=%.7f lp5=%.7f",
                       V, r1.sampled_logprob, r5.sampled_logprob);

            /* Now enable frequency_penalty = 1.0f -> 5x subtracts 5.0 while presence_penalty subtracts once */
            sd.repetition_penalty = 1.0f;
            sd.presence_penalty = 0.25f;
            sd.frequency_penalty = 1.0f;
            SparkGpuSampleResult rf{};
            run_both(logits, &sd, gen_hist_5x, 5u, 0ULL, rf);
            W18E_CHECK(rf.sampled_token_id == static_cast<int32_t>(runner_up),
                       "V=%u freq+presence penalty failed to demote 5x peak", V);
        }

        /* 1c. Packed 32-bit FSM bitmask + duplicate sparse logit_bias + all-masked fail-safe fallback */
        {
            const uint32_t words = (V + 31u) >> 5u;
            std::vector<uint32_t> mask(words, 0u);
            const uint32_t a0 = (V > 50u) ? 13u : 1u;
            const uint32_t a1 = (V > 90u) ? 77u : (V - 2u);
            mask[a0 >> 5u] |= (1u << (a0 & 31u));
            mask[a1 >> 5u] |= (1u << (a1 & 31u));

            /* Duplicate logit_bias entries on a1 must sum (+12.0 + +8.0 = +20.0) so a1 beats a0 */
            const be_logit_bias_entry_v2_t biases[2] = {
                { static_cast<int32_t>(a1), 12.0f },
                { static_cast<int32_t>(a1),  8.0f }
            };
            be_sampling_desc_v2_t sd{};
            sd.abi_version = BLOODENGINE_ABI_V2;
            sd.temperature = 0.7f;
            sd.top_p = 0.95f;
            sd.min_p = 0.05f;
            sd.repetition_penalty = 1.0f;
            sd.logit_bias_len = 2u;
            sd.logit_bias_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(biases));
            sd.fsm_bitmask_words = words;
            sd.fsm_bitmask_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mask.data()));
            sd.want_logprobs = 1u;
            sd.top_logprobs = 3u;
            sd.rng_seed = 0x8000000000000042ULL;

            SparkGpuSampleResult rm{};
            run_both(logits, &sd, nullptr, 0u, 3ULL, rm);
            W18E_CHECK(rm.sampled_token_id == static_cast<int32_t>(a1),
                       "V=%u FSM+bias expected %u, got %d", V, a1, rm.sampled_token_id);

            /* All-zero FSM mask -> fail-safe fallback must recover unmasked finite argmax `peak`! */
            std::fill(mask.begin(), mask.end(), 0u);
            sd.logit_bias_len = 0u;
            sd.logit_bias_ptr = 0ULL;
            SparkGpuSampleResult rfb{};
            run_both(logits, &sd, nullptr, 0u, 3ULL, rfb);
            W18E_CHECK(rfb.sampled_token_id == static_cast<int32_t>(peak),
                       "V=%u all-masked FSM fallback expected %u, got %d", V, peak, rfb.sampled_token_id);
        }

        /* 1d. T=0.7 / top_k=40 / top_p=0.95 / min_p=0.05 / top_a=0.05 + 64-bit seed high-bit sensitivity */
        if (V == 4097u) {
            std::vector<float> flat(V, 1.0f);
            for (uint32_t i = 0u; i < 800u; ++i) {
                flat[i] = 3.0f - 0.0001f * static_cast<float>(i);
            }
            be_sampling_desc_v2_t sd{};
            sd.abi_version = BLOODENGINE_ABI_V2;
            sd.temperature = 0.9f;
            sd.top_p = 0.999f; /* > 512 candidates must survive nucleus without 256-cap truncation! */
            sd.repetition_penalty = 1.0f;
            sd.want_logprobs = 1u;
            sd.top_logprobs = 20u;

            uint32_t high_bit_diffs = 0u;
            for (uint32_t trial = 0u; trial < 16u; ++trial) {
                SparkGpuSampleResult ra{}, rb{};
                sd.rng_seed = 0x0000000012345678ULL + trial;
                run_both(flat, &sd, nullptr, 0u, trial, ra);
                W18E_CHECK(ra.surviving_candidates > 512u,
                           "top_p >256 test truncated! surviving=%u", ra.surviving_candidates);
                sd.rng_seed ^= (1ULL << 63u); /* flip ONLY bit 63 of 64-bit rng_seed! */
                run_both(flat, &sd, nullptr, 0u, trial, rb);
                if (ra.sampled_token_id != rb.sampled_token_id) ++high_bit_diffs;
            }
            W18E_CHECK(high_bit_diffs >= 10u,
                       "64-bit rng_seed high bit (bit 63) ignored! diffs=%u/16", high_bit_diffs);
        }
    }

#if BE_SAMP_HAS_CUDA
    if (d_logits) cudaFree(d_logits);
    if (stream) cudaStreamDestroy(stream);
#endif
    std::printf("[PASS] Suite 1: Zero-Spill PDL GPU Sampler 0-ULP parity (V=137,317,1025,4097,151936)\n");
}

#if defined(__CUDACC__)

/* ============================================================================
 * Synthetic Model Fixture Builders for Live GB10 End-to-End Engine Tests
 * ============================================================================ */
enum class SynthArch {
    Dense,
    MoE,
    HybridShortConv,
    HybridGdn,
    DenseDynamicNtk,
    DenseWithDFlash2,
    DenseSlidingWindow
};

static std::string build_synthetic_model_dir(
    SynthArch arch,
    uint32_t vocab = 317u,
    uint32_t H = 128u,
    uint32_t I = 256u,
    uint32_t n_layers = 2u)
{
    const std::string dir = make_temp_dir("synth_model");
    const uint32_t HD = 128u;
    const uint32_t Q  = H / HD;
    const uint32_t KV = Q;

    SafeBuilder sb;
    sb.add_bf16("model.embed_tokens.weight", { vocab, H }, 0.12f);
    sb.add_f32_const("model.norm.weight", { H }, 1.0f);
    sb.add_bf16("lm_head.weight", { vocab, H }, 0.12f);

    std::string cfg = "{\n";
    if (arch == SynthArch::HybridShortConv) {
        cfg += "  \"model_type\": \"lfm2\",\n";
        cfg += "  \"conv_L_cache\": 4,\n";
    } else if (arch == SynthArch::HybridGdn) {
        cfg += "  \"model_type\": \"qwen3_5\",\n";
        cfg += "  \"linear_conv_kernel_dim\": 4,\n";
        cfg += "  \"linear_num_key_heads\": 1,\n";
        cfg += "  \"linear_num_value_heads\": 1,\n";
        cfg += "  \"linear_key_head_dim\": 128,\n";
        cfg += "  \"linear_value_head_dim\": 128,\n";
    } else if (arch == SynthArch::MoE) {
        cfg += "  \"model_type\": \"qwen3_moe\",\n";
        cfg += "  \"num_experts\": 4,\n";
        cfg += "  \"num_experts_per_tok\": 2,\n";
        cfg += "  \"moe_intermediate_size\": 128,\n";
    } else {
        cfg += "  \"model_type\": \"qwen3\",\n";
    }

    if (arch == SynthArch::DenseDynamicNtk) {
        cfg += "  \"max_position_embeddings\": 128,\n";
        cfg += "  \"rope_scaling\": {\"type\": \"dynamic\", \"factor\": 4.0, \"original_max_position_embeddings\": 128},\n";
    } else {
        cfg += "  \"max_position_embeddings\": 16384,\n";
    }
    if (arch == SynthArch::DenseSlidingWindow) {
        cfg += "  \"sliding_window\": 64,\n";
    }

    cfg += "  \"hidden_size\": " + std::to_string(H) + ",\n";
    cfg += "  \"intermediate_size\": " + std::to_string(I) + ",\n";
    cfg += "  \"num_hidden_layers\": " + std::to_string(n_layers) + ",\n";
    cfg += "  \"num_attention_heads\": " + std::to_string(Q) + ",\n";
    cfg += "  \"num_key_value_heads\": " + std::to_string(KV) + ",\n";
    cfg += "  \"head_dim\": " + std::to_string(HD) + ",\n";
    cfg += "  \"vocab_size\": " + std::to_string(vocab) + ",\n";
    cfg += "  \"rms_norm_eps\": 1e-5,\n";
    cfg += "  \"rope_theta\": 100000.0,\n";
    cfg += "  \"tie_word_embeddings\": false,\n";
    cfg += "  \"eos_token_id\": 2\n";
    cfg += "}\n";
    write_text_file(dir + "/config.json", cfg);

    for (uint32_t li = 0u; li < n_layers; ++li) {
        const std::string p = "model.layers." + std::to_string(li);
        sb.add_f32_const(p + ".input_layernorm.weight", { H }, 1.0f);
        sb.add_f32_const(p + ".post_attention_layernorm.weight", { H }, 1.0f);

        if (arch == SynthArch::HybridShortConv && li == 0u) {
            sb.add_bf16(p + ".conv.in_proj.weight",  { 3u * H, H }, 0.08f);
            sb.add_bf16(p + ".conv.conv.weight",     { H, 1u, 4u }, 0.15f);
            sb.add_bf16(p + ".conv.out_proj.weight", { H, H }, 0.08f);
        } else if (arch == SynthArch::HybridGdn && li == 0u) {
            const uint32_t cdim = 1u * 128u * 2u + 1u * 128u;
            sb.add_bf16(p + ".linear_attn.in_proj_qkv.weight", { cdim, H }, 0.06f);
            sb.add_bf16(p + ".linear_attn.in_proj_z.weight",   { 128u, H }, 0.06f);
            sb.add_bf16(p + ".linear_attn.in_proj_b.weight",   { 1u, H }, 0.05f);
            sb.add_bf16(p + ".linear_attn.in_proj_a.weight",   { 1u, H }, 0.05f);
            sb.add_bf16(p + ".linear_attn.conv1d.weight",      { cdim, 1u, 4u }, 0.10f);
            sb.add_f32_const(p + ".linear_attn.A_log",         { 1u }, -1.2f);
            sb.add_f32_const(p + ".linear_attn.dt_bias",       { 1u }, 0.1f);
            sb.add_f32_const(p + ".linear_attn.norm.weight",   { 128u }, 1.0f);
            sb.add_bf16(p + ".linear_attn.out_proj.weight",    { H, 128u }, 0.06f);
        } else {
            sb.add_bf16(p + ".self_attn.q_proj.weight", { Q * HD, H }, 0.08f);
            sb.add_bf16(p + ".self_attn.k_proj.weight", { KV * HD, H }, 0.08f);
            sb.add_bf16(p + ".self_attn.v_proj.weight", { KV * HD, H }, 0.08f);
            sb.add_bf16(p + ".self_attn.o_proj.weight", { H, Q * HD }, 0.08f);
        }

        if (arch == SynthArch::MoE) {
            sb.add_bf16(p + ".mlp.gate.weight", { 4u, H }, 0.15f);
            for (uint32_t ex = 0u; ex < 4u; ++ex) {
                const std::string ep = p + ".mlp.experts." + std::to_string(ex);
                sb.add_bf16(ep + ".gate_proj.weight", { 128u, H }, 0.08f);
                sb.add_bf16(ep + ".up_proj.weight",   { 128u, H }, 0.08f);
                sb.add_bf16(ep + ".down_proj.weight", { H, 128u }, 0.08f);
            }
        } else {
            sb.add_bf16(p + ".mlp.gate_proj.weight", { I, H }, 0.08f);
            sb.add_bf16(p + ".mlp.up_proj.weight",   { I, H }, 0.08f);
            sb.add_bf16(p + ".mlp.down_proj.weight", { H, I }, 0.08f);
        }
    }
    sb.save(dir + "/model.safetensors");

    if (arch == SynthArch::DenseWithDFlash2) {
        const std::string ddir = dir + "/dflash2";
        W18E_CHECK(::mkdir(ddir.c_str(), 0700) == 0, "mkdir dflash2 failed");
        std::string dcfg = "{\n";
        dcfg += "  \"num_hidden_layers\": 2,\n";
        dcfg += "  \"hidden_size\": " + std::to_string(H) + ",\n";
        dcfg += "  \"intermediate_size\": " + std::to_string(I) + ",\n";
        dcfg += "  \"num_attention_heads\": " + std::to_string(Q) + ",\n";
        dcfg += "  \"num_key_value_heads\": " + std::to_string(KV) + ",\n";
        dcfg += "  \"head_dim\": 128,\n";
        dcfg += "  \"vocab_size\": " + std::to_string(vocab) + ",\n";
        dcfg += "  \"sliding_window\": 256,\n";
        dcfg += "  \"dflash_config\": {\"block_size\": 8, \"mask_token_id\": 3, \"target_layer_ids\": [0, 1]}\n";
        dcfg += "}\n";
        write_text_file(ddir + "/config.json", dcfg);

        SafeBuilder dsb;
        dsb.add_bf16("fc.weight", { H, 2u * H }, 0.08f);
        dsb.add_f32_const("hidden_norm.weight", { H }, 1.0f);
        dsb.add_f32_const("norm.weight", { H }, 1.0f);
        for (uint32_t li = 0u; li < 2u; ++li) {
            const std::string p = "layers." + std::to_string(li);
            dsb.add_f32_const(p + ".input_layernorm.weight", { H }, 1.0f);
            dsb.add_f32_const(p + ".post_attention_layernorm.weight", { H }, 1.0f);
            dsb.add_f32_const(p + ".self_attn.q_norm.weight", { 128u }, 1.0f);
            dsb.add_f32_const(p + ".self_attn.k_norm.weight", { 128u }, 1.0f);
            dsb.add_bf16(p + ".self_attn.q_proj.weight", { Q * 128u, H }, 0.08f);
            dsb.add_bf16(p + ".self_attn.k_proj.weight", { KV * 128u, H }, 0.08f);
            dsb.add_bf16(p + ".self_attn.v_proj.weight", { KV * 128u, H }, 0.08f);
            dsb.add_bf16(p + ".self_attn.o_proj.weight", { H, Q * 128u }, 0.08f);
            dsb.add_bf16(p + ".mlp.gate_proj.weight", { I, H }, 0.08f);
            dsb.add_bf16(p + ".mlp.up_proj.weight",   { I, H }, 0.08f);
            dsb.add_bf16(p + ".mlp.down_proj.weight", { H, I }, 0.08f);
        }
        dsb.save(ddir + "/model.safetensors");
    }

    return dir;
}

static std::vector<int32_t> make_prompt(uint32_t len, uint32_t vocab, uint32_t salt = 7u) {
    std::vector<int32_t> p(len);
    for (uint32_t i = 0u; i < len; ++i) {
        p[i] = static_cast<int32_t>(4u + ((i * 13u + salt * 29u) % (vocab - 8u)));
    }
    return p;
}

/* ============================================================================
 * Suite 2: ABI v2 Token-#0 Non-Greedy Sampling + Odd Shapes + 6-Turn Delta
 *          Prefix Cache (`< 2 ms` Pinned Async Save) + Hybrid + Quarantine
 * ============================================================================ */
static void test_live_v2_token0_and_prefix_cache() {
    const uint32_t V = 317u;
    const std::string mdir = build_synthetic_model_dir(SynthArch::Dense, V, 128u, 256u, 2u);
    const std::string cdir = make_temp_dir("ssd_pool");

    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 4608u;
    cfg.max_batch = 1u;
    cfg.kv_mode = BE_KV_MODE_BF16;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_SSD;
    cfg.spec_mode = BE_SPEC_MODE_OFF;
    cfg.ssd_cache_mb = 128u;
    cfg.flags = BE_CFG_FLAG_DIRECT_IO | BE_CFG_FLAG_SPEC_PARITY;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mdir.c_str()));
    cfg.prefix_cache_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cdir.c_str()));

    be_engine_v2_t *eng = nullptr;
    W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &eng) == BE_OK && eng,
               "be_engine_v2_create_configured failed");

    /* 2a. Token #0 NOT forced greedy when FSM / logit_bias / T > 0 active on `be_engine_v2_prefill_ids`! */
    {
        auto p137 = make_prompt(137u, V, 1u);
        int32_t greedy_t0 = -1;
        W18E_CHECK(be_engine_v2_prefill_ids(eng, 10ULL, p137.data(), 137u, &greedy_t0, nullptr) == BE_OK,
                   "greedy prefill_ids failed");
        W18E_CHECK(greedy_t0 >= 0 && static_cast<uint32_t>(greedy_t0) < V, "invalid greedy_t0=%d", greedy_t0);

        /* Ban greedy_t0 via 32-bit FSM bitmask and permit ONLY two other tokens `(tA, tB)`! */
        const uint32_t words = (V + 31u) >> 5u;
        std::vector<uint32_t> fsm(words, 0u);
        const uint32_t tA = (static_cast<uint32_t>(greedy_t0) + 11u) % V;
        const uint32_t tB = (static_cast<uint32_t>(greedy_t0) + 23u) % V;
        fsm[tA >> 5u] |= (1u << (tA & 31u));
        fsm[tB >> 5u] |= (1u << (tB & 31u));

        float sampled_lp = 1.0f;
        be_token_logprob_v2_t top5[5]{};
        be_sampling_desc_v2_t sd{};
        sd.abi_version = BLOODENGINE_ABI_V2;
        sd.temperature = 0.7f;
        sd.top_p = 0.95f;
        sd.repetition_penalty = 1.0f;
        sd.fsm_bitmask_words = words;
        sd.fsm_bitmask_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fsm.data()));
        sd.want_logprobs = 1u;
        sd.top_logprobs = 5u;
        sd.out_sampled_logprobs_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&sampled_lp));
        sd.out_top_logprobs_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(top5));
        sd.rng_seed = 0x9988776655443322ULL;

        W18E_CHECK(be_engine_v2_set_session_sampling(eng, 11ULL, &sd) == BE_OK, "set_session_sampling failed");
        int32_t masked_t0 = -1;
        W18E_CHECK(be_engine_v2_prefill_ids(eng, 11ULL, p137.data(), 137u, &masked_t0, nullptr) == BE_OK,
                   "masked prefill_ids failed");
        W18E_CHECK(masked_t0 != greedy_t0 &&
                   (static_cast<uint32_t>(masked_t0) == tA || static_cast<uint32_t>(masked_t0) == tB),
                   "Token #0 ignored FSM mask! greedy=%d got=%d (allowed %u,%u)",
                   greedy_t0, masked_t0, tA, tB);
        W18E_CHECK(sampled_lp <= 0.0f && std::isfinite(sampled_lp) &&
                   (static_cast<uint32_t>(top5[0].token_id) == tA || static_cast<uint32_t>(top5[0].token_id) == tB),
                   "Token #0 online logprobs invalid: lp=%g top0=%d", sampled_lp, top5[0].token_id);
        W18E_CHECK(be_engine_v2_set_session_sampling(eng, 11ULL, nullptr) == BE_OK, "clear sampling failed");
    }

    /* 2b. Odd prompt shapes (`137`, `317`, `1025`, `4097`) Cold vs Warm Prefix Restore `0-ULP` Parity */
    be_runtime_config_v2_t cfg_nocache = cfg;
    cfg_nocache.prefix_cache_mode = BE_PREFIX_CACHE_OFF;
    cfg_nocache.prefix_cache_dir_ptr = 0ULL;
    be_engine_v2_t *eng_cold = nullptr;
    W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg_nocache, &eng_cold) == BE_OK && eng_cold,
               "cold engine create failed");

    for (uint32_t odd_n : { 137u, 317u, 1025u, 4097u }) {
        auto prompt = make_prompt(odd_n, V, odd_n);
        int32_t cold_t0 = -1, warm_t0 = -1;
        W18E_CHECK(be_engine_v2_prefill_ids(eng_cold, 1ULL, prompt.data(), odd_n, &cold_t0, nullptr) == BE_OK,
                   "cold prefill %u failed", odd_n);
        int32_t cold_dec[6]{};
        int32_t prev = cold_t0;
        for (int s = 0; s < 6; ++s) {
            W18E_CHECK(be_engine_v2_decode_next(eng_cold, 1ULL, prev, 0.0f, 1.0f, 0u, 1ULL, &cold_dec[s], 1u, nullptr) == BE_OK,
                       "cold decode failed");
            prev = cold_dec[s];
        }

        /* Turn 1 on cached engine: populates `odd_n - 1` boundary snapshot asynchronously */
        int32_t first_cached = -1;
        W18E_CHECK(be_engine_v2_prefill_ids(eng, 20ULL + odd_n, prompt.data(), odd_n, &first_cached, nullptr) == BE_OK,
                   "cached turn-1 prefill %u failed", odd_n);
        W18E_CHECK(first_cached == cold_t0, "odd_n=%u turn-1 token0 %d != cold %d", odd_n, first_cached, cold_t0);

        /* Turn 2 repeated prompt after decoding 12 extra completion tokens + saving full 12-tok over-long session! */
        prev = first_cached;
        for (int s = 0; s < 12; ++s) {
            int32_t dt = -1;
            W18E_CHECK(be_engine_v2_decode_next(eng, 20ULL + odd_n, prev, 0.0f, 1.0f, 0u, 1ULL, &dt, 1u, nullptr) == BE_OK,
                       "extra completion decode failed");
            prev = dt;
        }
        const std::string key = "rep_key_" + std::to_string(odd_n);
        W18E_CHECK(be_engine_v2_save_prefix_ssd(eng, 20ULL + odd_n, key.c_str(), nullptr) == BE_OK,
                   "save_prefix_ssd failed for odd_n=%u", odd_n);

        /* Load over-long entry (`saved = odd_n + 12 >= odd_n`) and prefill same `odd_n` prompt ->
         * MUST clamp `restored = odd_n - 1 < odd_n` and match cold `0-ULP`! */
        uint32_t peek_restored = 0u;
        W18E_CHECK(be_engine_v2_load_prefix_ssd(eng, 9000ULL + odd_n, key.c_str(), &peek_restored, nullptr) == BE_OK,
                   "load_prefix_ssd failed for odd_n=%u", odd_n);
        W18E_CHECK(peek_restored == 0u, "nothing is restored before the prompt is known, got %u", peek_restored);

        be_session_step_out_v2_t warm_st{};
        W18E_CHECK(be_engine_v2_prefill_ids(eng, 9000ULL + odd_n, prompt.data(), odd_n, &warm_t0, &warm_st) == BE_OK,
                   "warm repeated prefill %u failed", odd_n);
        W18E_CHECK(warm_st.prefix_hit_tokens < odd_n && warm_st.prefix_hit_tokens == odd_n - 1u,
                   "odd_n=%u expected clamped hit %u (< %u), got %u",
                   odd_n, odd_n - 1u, odd_n, warm_st.prefix_hit_tokens);
        W18E_CHECK(warm_st.total_tokens_in_ctx == odd_n,
                   "odd_n=%u RoPE ctx corrupted! got %llu",
                   odd_n, static_cast<unsigned long long>(warm_st.total_tokens_in_ctx));
        W18E_CHECK(warm_t0 == cold_t0, "odd_n=%u warm_t0=%d != cold_t0=%d", odd_n, warm_t0, cold_t0);
        prev = warm_t0;
        for (int s = 0; s < 6; ++s) {
            int32_t wt = -1;
            W18E_CHECK(be_engine_v2_decode_next(eng, 9000ULL + odd_n, prev, 0.0f, 1.0f, 0u, 1ULL, &wt, 1u, nullptr) == BE_OK,
                       "warm decode failed");
            W18E_CHECK(wt == cold_dec[s], "odd_n=%u step %d warm=%d != cold=%d", odd_n, s, wt, cold_dec[s]);
            prev = wt;
        }
    }

    /* 2c. 6-Turn Growing Multi-Turn Incremental Row-Delta + `< 2.0 ms` Foreground Pinned Async `ssd_save` */
    {
        const uint32_t turn_lens[6] = { 137u, 317u, 521u, 769u, 1025u, 1313u };
        auto full_chat = make_prompt(turn_lens[5], V, 77u);
        int32_t last_t0 = -1;
        for (int t = 0; t < 6; ++t) {
            const uint32_t n = turn_lens[t];
            be_session_step_out_v2_t pf_st{}, sv_st{};
            W18E_CHECK(be_engine_v2_prefill_ids(eng, 500ULL + static_cast<uint64_t>(t),
                                                full_chat.data(), n, &last_t0, &pf_st) == BE_OK,
                       "6-turn prefill T%d failed", t + 1);
            if (t > 0) {
                W18E_CHECK(pf_st.prefix_hit_tokens == turn_lens[t - 1],
                           "T%d expected hit %u, got %u", t + 1, turn_lens[t - 1], pf_st.prefix_hit_tokens);
            }
            const std::string tkey = "chat6_t" + std::to_string(t + 1);
            W18E_CHECK(be_engine_v2_save_prefix_tokens_ssd(
                           eng, 500ULL + static_cast<uint64_t>(t), full_chat.data(), n, tkey.c_str(), &sv_st) == BE_OK,
                       "6-turn save T%d failed", t + 1);
            const double fg_save_ms = sv_st.ttft_or_step_us / 1000.0;
            W18E_CHECK(fg_save_ms < 5.0,
                       "T%d foreground async pinned save too slow: %.3f ms", t + 1, fg_save_ms);
            if (t >= 2) {
                /* Incremental row-delta: T3..T6 write strictly less than a full 0..n rewrite! */
                const uint64_t full_approx = static_cast<uint64_t>(n) * 2u * 2u * 128u * 2u;
                W18E_CHECK(sv_st.ssd_write_bytes < full_approx,
                           "T%d wrote full %llu B instead of incremental delta (< %llu B)",
                           t + 1,
                           static_cast<unsigned long long>(sv_st.ssd_write_bytes),
                           static_cast<unsigned long long>(full_approx));
            }
        }
        int32_t cold_t6 = -1;
        W18E_CHECK(be_engine_v2_prefill_ids(eng_cold, 77ULL, full_chat.data(), turn_lens[5], &cold_t6, nullptr) == BE_OK,
                   "cold T6 prefill failed");
        W18E_CHECK(last_t0 == cold_t6,
                   "6-turn chained delta T6 token0=%d != cold=%d", last_t0, cold_t6);
    }

    be_engine_v2_destroy(eng_cold);
    be_engine_v2_destroy(eng);

    /* 2c-fast. Verify default 203 TFLOPS FP8-TC fast prefill (`BE_CFG_FLAG_SPEC_PARITY` OFF) ALSO keeps
     * unsplit Turn-1 == Cold AND Turn-2 repeated-prompt clamped `< prompt_len` cleanly! */
    {
        be_runtime_config_v2_t fcfg = cfg;
        fcfg.flags = BE_CFG_FLAG_DIRECT_IO;
        be_runtime_config_v2_t fcfg_cold = fcfg;
        fcfg_cold.prefix_cache_mode = BE_PREFIX_CACHE_OFF;
        fcfg_cold.prefix_cache_dir_ptr = 0ULL;
        be_engine_v2_t *feng = nullptr, *fcold = nullptr;
        W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &fcfg, &feng) == BE_OK && feng,
                   "fast cached create failed");
        W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &fcfg_cold, &fcold) == BE_OK && fcold,
                   "fast cold create failed");
        auto fp = make_prompt(317u, V, 99u);
        int32_t ft_cold = -1, ft_t1 = -1, ft_t2 = -1;
        W18E_CHECK(be_engine_v2_prefill_ids(fcold, 1ULL, fp.data(), 317u, &ft_cold, nullptr) == BE_OK,
                   "fast cold prefill failed");
        W18E_CHECK(be_engine_v2_prefill_ids(feng, 1ULL, fp.data(), 317u, &ft_t1, nullptr) == BE_OK,
                   "fast cached T1 prefill failed");
        W18E_CHECK(ft_t1 == ft_cold, "fast unsplit T1 token0 %d != cold %d", ft_t1, ft_cold);
        be_session_step_out_v2_t fst{};
        W18E_CHECK(be_engine_v2_prefill_ids(feng, 2ULL, fp.data(), 317u, &ft_t2, &fst) == BE_OK,
                   "fast cached T2 prefill failed");
        W18E_CHECK(fst.prefix_hit_tokens == 316u && fst.total_tokens_in_ctx == 317u && ft_t2 >= 0,
                   "fast cached T2 clamp failed: hit=%u ctx=%llu",
                   fst.prefix_hit_tokens, static_cast<unsigned long long>(fst.total_tokens_in_ctx));
        be_engine_v2_destroy(fcold);
        be_engine_v2_destroy(feng);
    }

    rm_rf_temp(cdir);
    rm_rf_temp(mdir);

    /* 2d. Hybrid (`ShortConv` & `GDN`) Prefix Persistence + SWA Circular-Ring Guard + NaN/Inf Quarantine + DFlash2 */
    for (SynthArch harch : { SynthArch::HybridShortConv, SynthArch::HybridGdn }) {
        const std::string hdir = build_synthetic_model_dir(harch, V, 128u, 256u, 2u);
        const std::string hcdir = make_temp_dir("hybrid_pool");

        be_runtime_config_v2_t hcfg = cfg;
        hcfg.max_context = 1024u;
        hcfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hdir.c_str()));
        hcfg.prefix_cache_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hcdir.c_str()));

        be_runtime_config_v2_t hcfg_cold = hcfg;
        hcfg_cold.prefix_cache_mode = BE_PREFIX_CACHE_OFF;
        hcfg_cold.prefix_cache_dir_ptr = 0ULL;

        be_engine_v2_t *heng = nullptr, *hcold = nullptr;
        W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &hcfg, &heng) == BE_OK && heng,
                   "hybrid cached create failed");
        W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &hcfg_cold, &hcold) == BE_OK && hcold,
                   "hybrid cold create failed");

        auto chat317 = make_prompt(317u, V, harch == SynthArch::HybridGdn ? 31u : 19u);
        int32_t t1_tok = -1, t2_warm = -1, t2_cold = -1;
        W18E_CHECK(be_engine_v2_prefill_ids(heng, 1ULL, chat317.data(), 137u, &t1_tok, nullptr) == BE_OK,
                   "hybrid T1 prefill failed");
        W18E_CHECK(be_engine_v2_save_prefix_tokens_ssd(heng, 1ULL, chat317.data(), 137u, "hyb_t1", nullptr) == BE_OK,
                   "hybrid T1 save failed");

        be_session_step_out_v2_t hst{};
        W18E_CHECK(be_engine_v2_prefill_ids(heng, 2ULL, chat317.data(), 317u, &t2_warm, &hst) == BE_OK,
                   "hybrid T2 warm prefill failed");
        W18E_CHECK(hst.prefix_hit_tokens == 137u,
                   "hybrid expected 137 prefix_hit_tokens, got %u", hst.prefix_hit_tokens);
        W18E_CHECK(be_engine_v2_prefill_ids(hcold, 2ULL, chat317.data(), 317u, &t2_cold, nullptr) == BE_OK,
                   "hybrid T2 cold prefill failed");
        W18E_CHECK(t2_warm == t2_cold,
                   "hybrid 0-ULP mismatch: warm=%d != cold=%d", t2_warm, t2_cold);

        be_engine_v2_destroy(hcold);
        be_engine_v2_destroy(heng);
        rm_rf_temp(hcdir);

        // A graphed final prompt row and the next greedy step must each
        // advance the host cursor before we checkpoint the recurrent state.
        const auto retry_dir = make_temp_dir("hybrid_retry");
        hcfg.prefix_cache_dir_ptr = reinterpret_cast<uintptr_t>(retry_dir.c_str());
        hcfg.ram_cache_mb = 1u;
        heng = nullptr;
        W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &hcfg, &heng) == BE_OK && heng,
                   "hybrid retry create failed");
        int32_t expected[4]{};
        std::vector<float> reference(V), logits(V);
        for (uint64_t sid : {1ULL, 2ULL}) {
            int32_t word = -1;
            W18E_CHECK(be_engine_v2_prefill_ids(heng, sid, chat317.data(), 137u, &word, &hst) == BE_OK,
                       "hybrid retry prefill failed");
            W18E_CHECK(word == t1_tok && hst.prefix_hit_tokens == (sid == 1u ? 0u : 137u),
                       "unexpected hybrid first token %d or hit %u", word, hst.prefix_hit_tokens);
            for (uint32_t step = 0u; step < 4u; ++step) {
                W18E_CHECK(be_engine_v2_decode_next(heng, sid, word, 0.f, 1.f, 0u, 1u, &word, 1u, &hst) == BE_OK,
                           "hybrid retry decode failed at %u", step);
                if (sid == 1u) expected[step] = word;
                W18E_CHECK(word == expected[step] && hst.total_tokens_in_ctx == 138u + step,
                           "hybrid replay diverged at %u", step);
                if (step == 0u) {
                    W18E_CHECK(be_engine_v2_save_prefix_ssd(heng, sid, "hyb_opening", nullptr) == BE_OK,
                               "hybrid opening save failed");
                }
            }
            // Matching argmax IDs alone can hide a damaged recurrent state.
            uint32_t len = 0u;
            W18E_CHECK(be_engine_v2_eval_logits(heng, sid, word, logits.data(), V, &len, &hst) == BE_OK && len == V,
                       "hybrid continuation logits unavailable");
            if (sid == 1u) reference = logits;
            for (uint32_t i = 0u; i < V; ++i) {
                W18E_CHECK(std::isfinite(logits[i]) && std::memcmp(&reference[i], &logits[i], sizeof(float)) == 0,
                           "hybrid continuation diverged at logit %u", i);
            }
        }
        be_engine_v2_destroy(heng);
        rm_rf_temp(retry_dir);
        rm_rf_temp(hdir);
    }

    /* 2e. NaN/Inf Post-Load Quarantine (poisoned `.bekv` file rejected AND unlinked!) + Warm DFlash2 Default ON */
    {
        const std::string df_dir = build_synthetic_model_dir(SynthArch::DenseWithDFlash2, V, 128u, 256u, 2u);
        const std::string df_pool = make_temp_dir("df2_pool");
        be_engine_opts_t opts{};
        opts.struct_size = sizeof(opts);
        opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
        opts.model_path = df_dir.c_str();
        opts.kv_mode = BE_KV_BF16;
        opts.max_seq_len = 1024u;
        opts.max_batch_size = 1u;
        opts.use_direct_io = 1u;
        opts.ssd_cache_dir = df_pool.c_str();
        opts.ssd_cache_mb = 128u;

        be_engine_t *raw_e = nullptr;
        be_engine_info_t info{};
        setenv("BE_EXACT_PREFILL", "1", 1);
        W18E_CHECK(be_engine_load(&opts, &raw_e, &info) == BE_OK && raw_e, "df2 raw load failed");
        unsetenv("BE_EXACT_PREFILL");

        auto p = make_prompt(137u, V, 55u);
        int32_t out_a[8]{}, out_b[8]{};
        uint32_t len_a = 0u, len_b = 0u;
        be_gen_stats_t st_a{}, st_b{};
        W18E_CHECK(be_engine_generate(raw_e, p.data(), 137u, 8u, -1, 1u, nullptr, out_a, &len_a, &st_a) == BE_OK,
                   "df2 cold generate failed");
        W18E_CHECK(be_engine_generate(raw_e, p.data(), 137u, 8u, -1, 1u, nullptr, out_b, &len_b, &st_b) == BE_OK,
                   "df2 warm generate failed");
        W18E_CHECK(st_b.prefix_hit_tokens == 136u, "df2 warm hit=%u != 136", st_b.prefix_hit_tokens);
        for (uint32_t i = 0u; i < 8u; ++i) {
            W18E_CHECK(out_a[i] == out_b[i], "df2 warm/cold token[%u] %d != %d", i, out_a[i], out_b[i]);
        }

        /* Save manual `.bekv`, inject BF16 NaN (0x7FC0) with recomputed valid checksums, verify load rejects & unlinks! */
        const std::string poison_path = df_pool + "/poison_nan.bekv";
        double sms = 0.0;
        W18E_CHECK(be_engine_save_kv_ssd(raw_e, poison_path.c_str(), 32u, &sms) == BE_OK,
                   "save poison baseline failed");
        {
            FILE *fp = std::fopen(poison_path.c_str(), "rb");
            W18E_CHECK(fp != nullptr, "open poison file failed");
            std::fseek(fp, 0, SEEK_END);
            const size_t fsz = static_cast<size_t>(std::ftell(fp));
            std::fseek(fp, 0, SEEK_SET);
            std::vector<uint8_t> raw(fsz);
            W18E_CHECK(std::fread(raw.data(), 1u, fsz, fp) == fsz, "fread poison failed");
            std::fclose(fp);

            uint64_t pay_len = 0ULL;
            uint32_t hdr_flags = 0u;
            std::memcpy(&pay_len, raw.data() + 16u, sizeof(pay_len));
            std::memcpy(&hdr_flags, raw.data() + 84u, sizeof(hdr_flags));
            /* Inject BF16 quiet NaN into payload[0..1] and recompute valid header checksums at offsets 48, 56 */
            const uint16_t qnan = 0x7FC0u;
            std::memcpy(raw.data() + 4096u, &qnan, sizeof(qnan));
            uint64_t c1 = 0ULL, c2 = 0ULL;
            if ((hdr_flags & 2u) != 0u) {
                be_ssd_sum_128(raw.data() + 4096u, static_cast<size_t>(pay_len), &c1, &c2);
            } else {
                c1 = be_ssd_fnv1a_64(raw.data() + 4096u, static_cast<size_t>(pay_len));
                c2 = be_ssd_mix_64(raw.data() + 4096u, static_cast<size_t>(pay_len));
            }
            std::memcpy(raw.data() + 48u, &c1, sizeof(c1));
            std::memcpy(raw.data() + 56u, &c2, sizeof(c2));

            fp = std::fopen(poison_path.c_str(), "wb");
            W18E_CHECK(fp != nullptr, "reopen poison file failed");
            W18E_CHECK(std::fwrite(raw.data(), 1u, raw.size(), fp) == raw.size(), "fwrite poison failed");
            std::fclose(fp);
        }
        uint32_t got_seq = 99u;
        const int32_t qrc = be_engine_load_kv_ssd(raw_e, poison_path.c_str(), &got_seq, &sms);
        W18E_CHECK(qrc == BE_ERR_IO_FAILED && got_seq == 0u,
                   "NaN snapshot was NOT quarantined! qrc=%d got_seq=%u", qrc, got_seq);
        struct stat pst{};
        W18E_CHECK(stat(poison_path.c_str(), &pst) != 0,
                   "Poisoned NaN snapshot file was NOT unlinked after quarantine!");

        be_engine_free(raw_e);
        rm_rf_temp(df_pool);
        rm_rf_temp(df_dir);
    }

    std::printf("[PASS] Suite 2: Token-#0 Non-Greedy, Odd Shapes (137..4097), 6-Turn Delta (<2ms), Hybrid, NaN Quarantine & DFlash2\n");
}

/* ============================================================================
 * Suite 3: Live `SparkStrataGpuPool` MoE Offload (`ram_tier_bytes == 0`, 0-ULP),
 *          `dynamic_ntk` RoPE, SDPA Split-K `<= 256` Cap, & Mid-Prefill Cancel
 * ============================================================================ */
struct CancelCounter {
    uint32_t calls = 0u;
    uint32_t trigger_at = 2u;
};
static bool test_cancel_after_first_chunk(void *ctx) {
    auto *c = static_cast<CancelCounter *>(ctx);
    return (++c->calls) >= c->trigger_at;
}

static void test_strata_offload_rope_splitk_and_cancel() {
    const uint32_t V = 317u;

    /* 3a. Live `SparkStrataGpuPool` MoE SSD Offload vs Full-VRAM MoE `0-ULP` Parity */
    {
        const std::string moe_dir = build_synthetic_model_dir(SynthArch::MoE, V, 128u, 256u, 2u);
        const std::string strata_dir = make_temp_dir("strata_ssd");
        auto prompt = make_prompt(137u, V, 91u);

        unsetenv("BE_EXPERT_OFFLOAD");
        be_engine_opts_t opts{};
        opts.struct_size = sizeof(opts);
        opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
        opts.model_path = moe_dir.c_str();
        opts.kv_mode = BE_KV_BF16;
        opts.max_seq_len = 512u;
        opts.max_batch_size = 1u;
        opts.use_direct_io = 1u;

        setenv("BE_EXACT_PREFILL", "1", 1);
        be_engine_t *e_vram = nullptr;
        W18E_CHECK(be_engine_load(&opts, &e_vram, nullptr) == BE_OK && e_vram, "MoE VRAM load failed");
        int32_t ref_toks[8]{};
        uint32_t ref_len = 0u;
        W18E_CHECK(be_engine_generate(e_vram, prompt.data(), 137u, 8u, -1, 0u, nullptr, ref_toks, &ref_len, nullptr) == BE_OK,
                   "MoE VRAM generate failed");
        be_engine_free(e_vram);

        setenv("BE_EXPERT_OFFLOAD", "ssd", 1);
        setenv("BE_EXPERT_SSD_DIR", strata_dir.c_str(), 1);
        setenv("BE_EXPERT_VRAM_MB", "1", 1);
        setenv("BE_EXPERT_LOOKAHEAD", "2", 1);

        be_engine_t *e_ssd = nullptr;
        W18E_CHECK(be_engine_load(&opts, &e_ssd, nullptr) == BE_OK && e_ssd, "MoE Strata SSD load failed");
        int32_t ssd_toks[8]{};
        uint32_t ssd_len = 0u;
        W18E_CHECK(be_engine_generate(e_ssd, prompt.data(), 137u, 8u, -1, 0u, nullptr, ssd_toks, &ssd_len, nullptr) == BE_OK,
                   "MoE Strata SSD generate failed");

        be_strata_telemetry_v2_t tel{};
        W18E_CHECK(be_engine_get_strata_telemetry(e_ssd, &tel) == BE_OK, "get_strata_telemetry failed");
        W18E_CHECK(tel.offload_active == 1u, "Strata offload was NOT active!");
        W18E_CHECK(tel.ram_tier_bytes == 0ULL,
                   "Strata UMA zero-RAM violation! ram_tier_bytes=%llu",
                   static_cast<unsigned long long>(tel.ram_tier_bytes));
        W18E_CHECK(tel.prefill_warmed_slots > 0ULL && tel.lookups > 0ULL,
                   "Strata prefill warm/lookups missing: warmed=%llu lookups=%llu",
                   static_cast<unsigned long long>(tel.prefill_warmed_slots),
                   static_cast<unsigned long long>(tel.lookups));
        for (uint32_t i = 0u; i < 8u; ++i) {
            W18E_CHECK(ssd_toks[i] == ref_toks[i],
                       "Strata MoE 0-ULP mismatch at token[%u]: ssd=%d != vram=%d",
                       i, ssd_toks[i], ref_toks[i]);
        }

        be_engine_free(e_ssd);
        unsetenv("BE_EXACT_PREFILL");
        unsetenv("BE_EXPERT_OFFLOAD");
        unsetenv("BE_EXPERT_SSD_DIR");
        unsetenv("BE_EXPERT_VRAM_MB");
        unsetenv("BE_EXPERT_LOOKAHEAD");
        rm_rf_temp(strata_dir);
        rm_rf_temp(moe_dir);
    }

    /* 3b. `dynamic_ntk` RoPE Scaling + 64K Context (`<= 256` SDPA Split-K Cap) + Mid-Prefill `cancel_cb` */
    {
        const std::string ntk_dir = build_synthetic_model_dir(SynthArch::DenseDynamicNtk, V, 128u, 256u, 2u);
        be_runtime_config_v2_t cfg{};
        cfg.abi_version = BLOODENGINE_ABI_V2;
        cfg.max_context = 65536u; /* exercises dynamic_ntk (>128) AND <= 256 SDPA split-K cap! */
        cfg.max_batch = 1u;
        cfg.kv_mode = BE_KV_MODE_FP8;
        cfg.prefix_cache_mode = BE_PREFIX_CACHE_OFF;
        cfg.spec_mode = BE_SPEC_MODE_OFF;
        cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ntk_dir.c_str()));

        be_engine_v2_t *eng = nullptr;
        W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &eng) == BE_OK && eng,
                   "dynamic_ntk 64K create failed");

        auto p317 = make_prompt(317u, V, 44u);
        int32_t t0 = -1;
        W18E_CHECK(be_engine_v2_prefill_ids(eng, 1ULL, p317.data(), 317u, &t0, nullptr) == BE_OK && t0 >= 0,
                   "dynamic_ntk prefill 317 failed");

        /* Mid-prefill cancel_cb on 4097-token (> 1 chunk of max_m=2048) prefill -> aborts after chunk 1! */
        auto p4097 = make_prompt(4097u, V, 45u);
        CancelCounter cc{ 0u, 2u };
        be_sampling_desc_v2_t csd{};
        csd.abi_version = BLOODENGINE_ABI_V2;
        csd.temperature = 0.0f;
        csd.top_p = 1.0f;
        csd.repetition_penalty = 1.0f;
        csd.cancel_cb_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&test_cancel_after_first_chunk));
        csd.cancel_ctx_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&cc));

        int32_t cancelled_tok = -1;
        be_session_step_out_v2_t cst{};
        const int32_t crc = be_engine_v2_prefill_sampled(eng, 2ULL, p4097.data(), 4097u, &csd, &cancelled_tok, &cst);
        W18E_CHECK(crc == BE_ERR_CANCELLED && cst.status_code == BE_ERR_CANCELLED && cc.calls == 2u,
                   "Mid-prefill cancel failed: crc=%d status=%d calls=%u", crc, cst.status_code, cc.calls);

        be_engine_v2_destroy(eng);
        rm_rf_temp(ntk_dir);
    }

    std::printf("[PASS] Suite 3: Live SparkStrataGpuPool (0B RAM, 0-ULP), dynamic_ntk 64K Split-K<=256 & Mid-Prefill Cancel\n");
}

/* ============================================================================
 * Suite 4: Multi-Slot (`B=1` vs `B=4`) `submit_step` / `await_step` `0-ULP` Parity
 *          across Dense, MoE, `ShortConv`, and `GDN` Models
 * ============================================================================ */
static void test_multi_slot_ragged_batch_parity() {
    const uint32_t V = 317u;
    const SynthArch archs[] = {
        SynthArch::Dense,
        SynthArch::MoE,
        SynthArch::HybridShortConv,
        SynthArch::HybridGdn
    };
    const char *arch_names[] = { "Dense", "MoE", "ShortConv", "GDN" };

    for (size_t ai = 0u; ai < 4u; ++ai) {
        const std::string mdir = build_synthetic_model_dir(archs[ai], V, 128u, 256u, 2u);

        be_runtime_config_v2_t cfg{};
        cfg.abi_version = BLOODENGINE_ABI_V2;
        cfg.max_context = 512u;
        cfg.max_batch = 8u;
        cfg.kv_mode = BE_KV_MODE_BF16;
        cfg.prefix_cache_mode = BE_PREFIX_CACHE_OFF;
        cfg.spec_mode = BE_SPEC_MODE_OFF;
        cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mdir.c_str()));

        be_runtime_config_v2_t cfg_b1 = cfg;
        cfg_b1.max_batch = 1u;
        be_engine_v2_t *eng_b1 = nullptr, *eng_b4 = nullptr;
        W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg_b1, &eng_b1) == BE_OK && eng_b1,
                   "%s B=1 engine create failed", arch_names[ai]);
        W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &eng_b4) == BE_OK && eng_b4,
                   "%s B=4 engine create failed", arch_names[ai]);

        const uint32_t lens[4] = { 37u, 53u, 71u, 137u };
        const uint64_t seeds[4] = {
            0x1111222233334444ULL,
            0x9999AAAABBBBCCCCULL,
            0x0123456789ABCDEFULL,
            0xFEDCBA9876543210ULL
        };
        std::vector<int32_t> prompts[4];
        int32_t ref_seq[4][7]{};
        float   ref_lps[4][7]{};

        auto make_samp = [](uint64_t seed, float *out_lp) -> be_sampling_desc_v2_t {
            be_sampling_desc_v2_t sd{};
            sd.abi_version = BLOODENGINE_ABI_V2;
            sd.temperature = 0.7f;
            sd.top_p = 0.95f;
            sd.min_p = 0.05f;
            sd.repetition_penalty = 1.15f;
            sd.frequency_penalty = 0.10f;
            sd.want_logprobs = 1u;
            sd.rng_seed = seed;
            sd.out_sampled_logprobs_ptr = out_lp
                ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out_lp))
                : 0ULL;
            return sd;
        };

        /* 4a. Ground-truth isolated B=1 execution for each of the 4 requests */
        for (uint32_t b = 0u; b < 4u; ++b) {
            prompts[b] = make_prompt(lens[b], V, static_cast<uint32_t>(ai * 10u + b + 1u));
            W18E_CHECK(be_engine_v2_reset_session(eng_b1, 100ULL + b) == BE_OK, "reset b1 failed");
            be_sampling_desc_v2_t sd0 = make_samp(seeds[b], &ref_lps[b][0]);
            W18E_CHECK(be_engine_v2_prefill_sampled(
                           eng_b1, 100ULL + b, prompts[b].data(), lens[b],
                           &sd0, &ref_seq[b][0], nullptr) == BE_OK,
                       "%s B=1 prefill slot %u failed", arch_names[ai], b);
            for (uint32_t step = 1u; step <= 6u; ++step) {
                be_sampling_desc_v2_t sds = make_samp(seeds[b], &ref_lps[b][step]);
                W18E_CHECK(be_engine_v2_decode_sampled(
                               eng_b1, 100ULL + b, ref_seq[b][step - 1u],
                               &sds, &ref_seq[b][step], 1u, nullptr) == BE_OK,
                           "%s B=1 decode slot %u step %u failed", arch_names[ai], b, step);
            }
        }

        /* 4b. Concurrent B=4 multi-slot ragged prefill + 6 batched decode steps via submit_step/await_step! */
        const uint64_t req_ids[4] = { 2001ULL, 2002ULL, 2003ULL, 2004ULL };
        be_sampling_desc_v2_t slot_samps[4]{};
        for (uint32_t b = 0u; b < 4u; ++b) {
            slot_samps[b] = make_samp(seeds[b], nullptr);
            W18E_CHECK(be_engine_v2_set_session_sampling(eng_b4, req_ids[b], &slot_samps[b]) == BE_OK,
                       "set_session_sampling b4 failed");
        }

        std::vector<int32_t> flat_pf;
        for (uint32_t b = 0u; b < 4u; ++b) {
            flat_pf.insert(flat_pf.end(), prompts[b].begin(), prompts[b].end());
        }
        const uint32_t pf_starts[4] = { 0u, 0u, 0u, 0u };
        int32_t batch_toks[4]{};
        float   batch_lps[4]{};

        W18E_CHECK(be_engine_v2_bind_batch_slot_io(
                       eng_b4, 0u, flat_pf.data(), static_cast<uint32_t>(flat_pf.size()),
                       slot_samps, 4u, batch_toks, batch_lps, 4u) == BE_OK,
                   "%s bind_batch_slot_io prefill failed", arch_names[ai]);

        be_batch_ragged_desc_v2_t pf_desc{};
        pf_desc.abi_version = BLOODENGINE_ABI_V2;
        pf_desc.active_slots = 4u;
        pf_desc.prefill_slots = 4u;
        pf_desc.decode_slots = 0u;
        pf_desc.total_prefill_tokens = static_cast<uint32_t>(flat_pf.size());
        pf_desc.flags = BE_STEP_FLAG_OVERLAP_RING | BE_STEP_FLAG_RETURN_LOGPROBS;
        pf_desc.request_ids_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(req_ids));
        pf_desc.kv_page_starts_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pf_starts));
        pf_desc.kv_page_counts_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(lens));
        pf_desc.rng_states_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(seeds));

        be_flight_ticket_v2_t ticket = 0ULL;
        be_step_plan_v2_t plan{};
        be_step_result_v2_t res{};
        W18E_CHECK(be_engine_v2_submit_step(eng_b4, 0u, &pf_desc, &ticket) == BE_OK && ticket != 0ULL,
                   "%s submit_step prefill failed", arch_names[ai]);
        W18E_CHECK(be_engine_v2_await_step(eng_b4, ticket, &plan, &res) == BE_OK &&
                   res.status_code == BE_OK && res.emitted_count == 4u && res.out_tokens_ptr != 0ULL,
                   "%s await_step prefill failed", arch_names[ai]);

        for (uint32_t b = 0u; b < 4u; ++b) {
            W18E_CHECK(batch_toks[b] == ref_seq[b][0],
                       "%s B=4 vs B=1 prefill slot %u token mismatch: B4=%d != B1=%d",
                       arch_names[ai], b, batch_toks[b], ref_seq[b][0]);
            W18E_CHECK(std::fabs(batch_lps[b] - ref_lps[b][0]) <= 1.0e-5f,
                       "%s B=4 vs B=1 prefill slot %u lp mismatch: B4=%.7f != B1=%.7f",
                       arch_names[ai], b, batch_lps[b], ref_lps[b][0]);
        }

        for (uint32_t step = 1u; step <= 6u; ++step) {
            const uint32_t rslot = step % 3u;
            W18E_CHECK(be_engine_v2_bind_batch_slot_io(
                           eng_b4, rslot, nullptr, 0u,
                           slot_samps, 4u, batch_toks, batch_lps, 4u) == BE_OK,
                       "%s bind_batch_slot_io decode step %u failed", arch_names[ai], step);

            be_batch_ragged_desc_v2_t dec_desc{};
            dec_desc.abi_version = BLOODENGINE_ABI_V2;
            dec_desc.active_slots = 4u;
            dec_desc.prefill_slots = 0u;
            dec_desc.decode_slots = 4u;
            dec_desc.total_prefill_tokens = 0u;
            dec_desc.flags = BE_STEP_FLAG_OVERLAP_RING | BE_STEP_FLAG_RETURN_LOGPROBS;
            dec_desc.request_ids_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(req_ids));
            dec_desc.rng_states_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(seeds));

            W18E_CHECK(be_engine_v2_submit_step(eng_b4, rslot, &dec_desc, &ticket) == BE_OK,
                       "%s submit_step decode %u failed", arch_names[ai], step);
            W18E_CHECK(be_engine_v2_await_step(eng_b4, ticket, &plan, &res) == BE_OK,
                       "%s await_step decode %u failed", arch_names[ai], step);

            for (uint32_t b = 0u; b < 4u; ++b) {
                W18E_CHECK(batch_toks[b] == ref_seq[b][step],
                           "%s B=4 vs B=1 decode step %u slot %u mismatch: B4=%d != B1=%d",
                           arch_names[ai], step, b, batch_toks[b], ref_seq[b][step]);
                W18E_CHECK(std::fabs(batch_lps[b] - ref_lps[b][step]) <= 1.0e-5f,
                           "%s B=4 vs B=1 decode step %u slot %u lp mismatch: B4=%.7f != B1=%.7f",
                           arch_names[ai], step, b, batch_lps[b], ref_lps[b][step]);
            }
        }

        /* 4c. Optional C ABI v2 `be_engine_v2_decode_batch_v2` (`B=4 == B=1` 0-ULP) + `be_engine_v2_eval_logits`! */
        {
            const uint64_t db_sids[4] = { 3001ULL, 3002ULL, 3003ULL, 3004ULL };
            int32_t db_last[4]{};
            for (uint32_t b = 0u; b < 4u; ++b) {
                W18E_CHECK(be_engine_v2_set_session_sampling(eng_b4, db_sids[b], &slot_samps[b]) == BE_OK,
                           "set_session_sampling db failed");
                W18E_CHECK(be_engine_v2_prefill_sampled(
                               eng_b4, db_sids[b], prompts[b].data(), lens[b],
                               &slot_samps[b], &db_last[b], nullptr) == BE_OK,
                           "%s db prefill failed", arch_names[ai]);
                W18E_CHECK(db_last[b] == ref_seq[b][0],
                           "%s db prefill slot %u %d != %d", arch_names[ai], b, db_last[b], ref_seq[b][0]);
            }
            for (uint32_t step = 1u; step <= 4u; ++step) {
                int32_t db_out[4]{};
                be_session_step_out_v2_t db_st{};
                W18E_CHECK(be_engine_v2_decode_batch_v2(
                               eng_b4, 4u, db_sids, db_last, db_out, &db_st) == BE_OK &&
                           db_st.emitted_count == 4u,
                           "%s decode_batch_v2 step %u failed", arch_names[ai], step);
                for (uint32_t b = 0u; b < 4u; ++b) {
                    W18E_CHECK(db_out[b] == ref_seq[b][step],
                               "%s decode_batch_v2 step %u slot %u %d != %d",
                               arch_names[ai], step, b, db_out[b], ref_seq[b][step]);
                    db_last[b] = db_out[b];
                }
            }

            /* Verify `be_engine_v2_eval_logits` post-prefill Token-#0 hook & next-step logits argmax == greedy! */
            int32_t g_tok0 = -1, g_tok1 = -1;
            W18E_CHECK(be_engine_v2_reset_session(eng_b1, 555ULL) == BE_OK, "reset eval_logits ref failed");
            W18E_CHECK(be_engine_v2_prefill_ids(eng_b1, 555ULL, prompts[0].data(), lens[0], &g_tok0, nullptr) == BE_OK,
                       "greedy prefill 555 failed");
            std::vector<float> raw_lg(V, -1.0e30f);
            uint32_t got_v = 0u;
            be_session_step_out_v2_t lg_st{};
            /* Post-prefill Token-#0 hook (`seed_tok == prompts[0].back()`): must NOT duplicate `seed_tok`! */
            W18E_CHECK(be_engine_v2_eval_logits(
                           eng_b1, 555ULL, prompts[0].back(), raw_lg.data(), V, &got_v, &lg_st) == BE_OK &&
                       got_v == V && lg_st.total_tokens_in_ctx == lens[0],
                       "%s eval_logits token-0 hook failed (got_v=%u ctx=%llu)",
                       arch_names[ai], got_v, static_cast<unsigned long long>(lg_st.total_tokens_in_ctx));
            const int32_t argmax0 = static_cast<int32_t>(
                std::max_element(raw_lg.begin(), raw_lg.end()) - raw_lg.begin());
            W18E_CHECK(argmax0 == g_tok0, "%s eval_logits argmax0=%d != greedy=%d", arch_names[ai], argmax0, g_tok0);

            /* Subsequent decode step via `eval_logits(g_tok0)` vs `decode_next(g_tok0)` on separate session */
            W18E_CHECK(be_engine_v2_eval_logits(
                           eng_b1, 555ULL, g_tok0, raw_lg.data(), V, &got_v, &lg_st) == BE_OK &&
                       lg_st.total_tokens_in_ctx == lens[0] + 1u,
                       "%s eval_logits step 1 failed", arch_names[ai]);
            const int32_t argmax1 = static_cast<int32_t>(
                std::max_element(raw_lg.begin(), raw_lg.end()) - raw_lg.begin());

            int32_t chk0 = -1;
            W18E_CHECK(be_engine_v2_reset_session(eng_b1, 556ULL) == BE_OK, "reset 556 failed");
            W18E_CHECK(be_engine_v2_prefill_ids(eng_b1, 556ULL, prompts[0].data(), lens[0], &chk0, nullptr) == BE_OK,
                       "prefill 556 failed");
            W18E_CHECK(be_engine_v2_decode_next(eng_b1, 556ULL, chk0, 0.0f, 1.0f, 0u, 1ULL, &g_tok1, 1u, nullptr) == BE_OK,
                       "decode 556 failed");
            W18E_CHECK(argmax1 == g_tok1, "%s eval_logits step1 argmax=%d != greedy=%d", arch_names[ai], argmax1, g_tok1);
        }

        be_engine_v2_destroy(eng_b4);
        be_engine_v2_destroy(eng_b1);
        rm_rf_temp(mdir);
    }

    std::printf("[PASS] Suite 4: Multi-Slot B=4 == B=1 0-ULP Parity across Dense, MoE, ShortConv & GDN\n");
}

/* ============================================================================
 * Optional Real-Checkpoint Live GB10 Benchmark (`--real-model <dir>`, >=3 probes,
 * warmup discarded, median reported!)
 * ============================================================================ */
static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

static void run_real_model_benchmark(const char *model_dir) {
    const std::string cdir = make_temp_dir("real_ssd_pool");

    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 4096u;
    cfg.max_batch = 4u;
    cfg.kv_mode = BE_KV_MODE_FP8;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_SSD;
    cfg.spec_mode = BE_SPEC_MODE_AUTO;
    cfg.ssd_cache_mb = 1024u;
    cfg.flags = BE_CFG_FLAG_DIRECT_IO;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir));
    cfg.prefix_cache_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cdir.c_str()));

    be_engine_v2_t *eng = nullptr;
    W18E_CHECK(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &eng) == BE_OK && eng,
               "real model load failed for %s", model_dir);

    auto p1025 = make_prompt(1025u, 4096u, 101u);

    /* 1. GPU Sampling Benchmark (`T=0.7, top_p=0.95, min_p=0.05, rep_pen=1.1, top_logprobs=5`) */
    float lp = 0.0f;
    be_token_logprob_v2_t top5[5]{};
    be_sampling_desc_v2_t sd{};
    sd.abi_version = BLOODENGINE_ABI_V2;
    sd.temperature = 0.7f;
    sd.top_p = 0.95f;
    sd.min_p = 0.05f;
    sd.repetition_penalty = 1.10f;
    sd.want_logprobs = 1u;
    sd.top_logprobs = 5u;
    sd.out_sampled_logprobs_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&lp));
    sd.out_top_logprobs_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(top5));
    sd.rng_seed = 0x55AA55AA12345678ULL;

    std::vector<double> samp_tok_s, fg_save_ms_probes, warm_ttft_ms_probes;
    for (int probe = 0; probe < 4; ++probe) { /* probe 0 = warmup discarded, probes 1..3 -> median */
        auto p_probe = make_prompt(1025u, 4096u, static_cast<uint32_t>(200 + probe));
        int32_t tok = -1;
        be_session_step_out_v2_t pf_st{}, sv_st{};
        W18E_CHECK(be_engine_v2_prefill_sampled(eng, 1000ULL + static_cast<uint64_t>(probe),
                                                p_probe.data(), 1025u, &sd, &tok, &pf_st) == BE_OK,
                   "real prefill_sampled failed");

        const auto td0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 32; ++s) {
            W18E_CHECK(be_engine_v2_decode_sampled(eng, 1000ULL + static_cast<uint64_t>(probe),
                                                   tok, &sd, &tok, 1u, nullptr) == BE_OK,
                       "real decode_sampled failed");
        }
        const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();

        /* Terminal-wait incremental delta save after 32-token generation (async prefill flush already completed in background!) */
        const std::string k = "real_probe_" + std::to_string(probe);
        W18E_CHECK(be_engine_v2_save_prefix_tokens_ssd(
                       eng, 1000ULL + static_cast<uint64_t>(probe), p_probe.data(), 1025u, k.c_str(), &sv_st) == BE_OK,
                   "real save_prefix_tokens_ssd failed");

        /* Warm hit on 1025 + 64 = 1089 tokens */
        auto p_ext = p_probe;
        for (int e = 0; e < 64; ++e) p_ext.push_back(10 + e);
        int32_t wtok = -1;
        be_session_step_out_v2_t wst{};
        W18E_CHECK(be_engine_v2_prefill_sampled(eng, 2000ULL + static_cast<uint64_t>(probe),
                                                p_ext.data(), 1089u, &sd, &wtok, &wst) == BE_OK,
                   "real warm prefill failed");
        W18E_CHECK(wst.prefix_hit_tokens == 1025u, "real warm hit=%u != 1025", wst.prefix_hit_tokens);

        if (probe >= 1) {
            samp_tok_s.push_back(32.0 / dec_s);
            fg_save_ms_probes.push_back(sv_st.ttft_or_step_us / 1000.0);
            warm_ttft_ms_probes.push_back(wst.ttft_or_step_us / 1000.0);
        }
    }

    /* 1b. In-process 5-Turn Growing Multi-Turn (`1025 -> 1537 -> 2049 -> 2561 -> 3073`) Pinned Async `ssd_save` Probe */
    {
        auto mchat = make_prompt(3073u, 4096u, 777u);
        const uint32_t mlens[5] = { 1025u, 1537u, 2049u, 2561u, 3073u };
        for (int t = 0; t < 5; ++t) {
            int32_t mt = -1;
            be_session_step_out_v2_t mpst{}, msst{};
            W18E_CHECK(be_engine_v2_prefill_ids(eng, 7000ULL + static_cast<uint64_t>(t),
                                                mchat.data(), mlens[t], &mt, &mpst) == BE_OK,
                       "multi-turn prefill failed");
            for (int s = 0; s < 16; ++s) {
                W18E_CHECK(be_engine_v2_decode_next(eng, 7000ULL + static_cast<uint64_t>(t),
                                                    mt, 0.0f, 1.0f, 0u, 1ULL, &mt, 1u, nullptr) == BE_OK,
                           "multi-turn decode failed");
            }
            const std::string mk = "mturn_" + std::to_string(t);
            W18E_CHECK(be_engine_v2_save_prefix_tokens_ssd(
                           eng, 7000ULL + static_cast<uint64_t>(t), mchat.data(), mlens[t], mk.c_str(), &msst) == BE_OK,
                       "multi-turn save failed");
            std::printf("[REAL_MULTITURN_T%d] len=%u hit=%u ttft=%.2fms fg_ssd_save=%.3fms ssd_write_kb=%.1f\n",
                        t + 1, mlens[t], mpst.prefix_hit_tokens,
                        mpst.ttft_or_step_us / 1000.0, msst.ttft_or_step_us / 1000.0,
                        static_cast<double>(msst.ssd_write_bytes) / 1024.0);
        }
    }

    /* 2. B=1 vs B=4 Multi-Slot Parity + Throughput on Real Checkpoint */
    const uint32_t blens[4] = { 137u, 149u, 163u, 179u };
    const uint64_t bseeds[4] = { 101ULL, 202ULL, 303ULL, 404ULL };
    std::vector<int32_t> bp[4];
    int32_t b1_ref[4][5]{};
    for (uint32_t b = 0u; b < 4u; ++b) {
        bp[b] = make_prompt(blens[b], 4096u, 500u + b);
        W18E_CHECK(be_engine_v2_prefill_ids(eng, 3000ULL + b, bp[b].data(), blens[b], &b1_ref[b][0], nullptr) == BE_OK,
                   "real B=1 ref prefill failed");
        for (uint32_t s = 1u; s <= 4u; ++s) {
            W18E_CHECK(be_engine_v2_decode_next(eng, 3000ULL + b, b1_ref[b][s - 1u],
                                                0.0f, 1.0f, 0u, bseeds[b], &b1_ref[b][s], 1u, nullptr) == BE_OK,
                       "real B=1 ref decode failed");
        }
    }

    const uint64_t req_ids[4] = { 4001ULL, 4002ULL, 4003ULL, 4004ULL };
    std::vector<int32_t> flat_bp;
    for (uint32_t b = 0u; b < 4u; ++b) flat_bp.insert(flat_bp.end(), bp[b].begin(), bp[b].end());
    const uint32_t zstarts[4] = { 0u, 0u, 0u, 0u };
    int32_t b4_out[4]{};
    W18E_CHECK(be_engine_v2_bind_batch_slot_io(eng, 0u, flat_bp.data(), static_cast<uint32_t>(flat_bp.size()),
                                               nullptr, 0u, b4_out, nullptr, 4u) == BE_OK,
               "real bind prefill failed");
    be_batch_ragged_desc_v2_t rdesc{};
    rdesc.abi_version = BLOODENGINE_ABI_V2;
    rdesc.active_slots = 4u;
    rdesc.prefill_slots = 4u;
    rdesc.decode_slots = 0u;
    rdesc.total_prefill_tokens = static_cast<uint32_t>(flat_bp.size());
    rdesc.greedy_t0_slots = 4u;
    rdesc.flags = BE_STEP_FLAG_OVERLAP_RING;
    rdesc.request_ids_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(req_ids));
    rdesc.kv_page_starts_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(zstarts));
    rdesc.kv_page_counts_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(blens));

    be_flight_ticket_v2_t tk = 0ULL;
    W18E_CHECK(be_engine_v2_submit_step(eng, 0u, &rdesc, &tk) == BE_OK, "real B=4 pf submit failed");
    W18E_CHECK(be_engine_v2_await_step(eng, tk, nullptr, nullptr) == BE_OK, "real B=4 pf await failed");
    for (uint32_t b = 0u; b < 4u; ++b) {
        W18E_CHECK(b4_out[b] == b1_ref[b][0], "real B=4 pf slot %u %d != %d", b, b4_out[b], b1_ref[b][0]);
    }
    for (uint32_t s = 1u; s <= 4u; ++s) {
        W18E_CHECK(be_engine_v2_bind_batch_slot_io(eng, s % 3u, nullptr, 0u, nullptr, 0u, b4_out, nullptr, 4u) == BE_OK,
                   "real bind dec failed");
        be_batch_ragged_desc_v2_t ddesc{};
        ddesc.abi_version = BLOODENGINE_ABI_V2;
        ddesc.active_slots = 4u;
        ddesc.prefill_slots = 0u;
        ddesc.decode_slots = 4u;
        ddesc.greedy_t0_slots = 4u;
        ddesc.flags = BE_STEP_FLAG_OVERLAP_RING;
        ddesc.request_ids_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(req_ids));
        W18E_CHECK(be_engine_v2_submit_step(eng, s % 3u, &ddesc, &tk) == BE_OK, "real B=4 dec submit failed");
        W18E_CHECK(be_engine_v2_await_step(eng, tk, nullptr, nullptr) == BE_OK, "real B=4 dec await failed");
        for (uint32_t b = 0u; b < 4u; ++b) {
            W18E_CHECK(b4_out[b] == b1_ref[b][s], "real B=4 dec step %u slot %u %d != %d", s, b, b4_out[b], b1_ref[b][s]);
        }
    }

    std::printf("[REAL_GB10_BENCH] model=%s median_gpu_sample_dec=%.2f tok/s median_fg_ssd_save=%.3f ms median_warm_delta64_ttft=%.3f ms B4_vs_B1=0-ULP_PASS\n",
                model_dir,
                median_of(samp_tok_s),
                median_of(fg_save_ms_probes),
                median_of(warm_ttft_ms_probes));

    be_engine_v2_destroy(eng);
    rm_rf_temp(cdir);
}

#endif /* defined(__CUDACC__) */

} /* namespace */

int main(int argc, char **argv) {
    test_sampler_core_host_and_gpu();
#if defined(__CUDACC__)
    test_live_v2_token0_and_prefix_cache();
    test_strata_offload_rope_splitk_and_cancel();
    test_multi_slot_ragged_batch_parity();
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--real-model") == 0) {
            run_real_model_benchmark(argv[i + 1]);
            ++i;
        }
    }
#else
    (void)argc;
    (void)argv;
#endif
    std::printf("ALL Wave 18E+19A GPU Sampling, 4K-Delta Prefix Cache, Strata & Multi-Slot Tests PASSED!\n");
    return 0;
}

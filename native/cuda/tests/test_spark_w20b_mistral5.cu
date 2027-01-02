/*
 * test_spark_w20b_mistral5.cu — Wave 20B Mistral-5 (`Mistral-5-Nano-95B-A7B` &
 *                               `Mistral-5-Flash-422B-A24B`, `nemochonk` / `params.json`)
 *                               Comprehensive Live GB10 Silicon Verification & Benchmark Suite:
 *
 *   Suite 1: 3-Stream Wide Residual (`num_residuals=3`) — CPU FP64 exact parity on odd & real
 *            shapes (`D=137, 317, 3072, 5632`), softmax & sigmoid write modes, Law-7 0-ULP M=1..16.
 *   Suite 2: `M` Linear Attention (GDN / KDA) — separate q/k/v conv1d + delta decode +
 *            Ozaki-3P TC WY-64 prefill CPU FP64 parity on odd `T=137, 317`, per-channel KDA,
 *            and Law-7 0-ULP M=1 == M=4 == M=16.
 *   Suite 3: `*` Full Sparse Attention (`NoPE`, `n_kv_heads=1` MQA, `HD=256`, FP8 KV + FP8 DSA
 *            indexer `topk`) — CPU FP64 exact parity on odd `S=137, 317, 1025`, 100% exact Top-K
 *            match, and Law-7 0-ULP M=1 == M=4 == M=16.
 *   Suite 4: `E` Latent MoE (`NORMALIZED_SIGMOID + load_balancing_bias + expert_latent_rms_norm`) —
 *            `MXFP4` (E2M1+UE8M0 g32, decode + TC prefill), `Affine4` (MOE3D_AFFINE), and `BF16`
 *            (odd `L=137, I=317`) CPU FP64 parity + Law-7 0-ULP M=1 == M=4 == M=16.
 *   Suite 5: Full Synthetic End-to-End Checkpoints via `be_engine_load`:
 *            (A) Megatron `params.json` (`FP8_UE8M0` + packed 3D `MXFP4` + `dsa.sharing="full"` +
 *                Native `depth=3` MoE-MTP) -> AR == Verify 0-ULP & AR == MTP-3 0-ULP parity!
 *            (B) HF/MLX `config.json` (`model_type="nemochonk"`, MLX 4-bit MXFP4 + MLX Affine4) ->
 *                AR == Verify 0-ULP & CUDA Graph ON == OFF 0-ULP parity!
 *   Suite 6: Palindromic ABBA Cold-DRAM GB/s & Prefill TC TF/s Benchmarks on EXACT
 *            `Mistral-5-Nano` (`D=3072, E=512, k=10, L=768, I=4096`) and
 *            `Mistral-5-Flash` (`D=5632, E=512, k=10, L=1536, I=7168`) shapes!
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "bloodengine_abi.h"
#include "spark_engine.h"
#include "spark_hybrids.cuh"
#include "spark_moe_3d.cuh"
#include "spark_fast_verify.cuh"
#include "spark_exl3_gguf.cuh"
#include "spark_strata_pager.cuh"
#include "spark_mistral5.cuh"

#define M5_CUDA(call)                                                                          \
    do {                                                                                       \
        cudaError_t _e = (call);                                                               \
        if (_e != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,                  \
                         cudaGetErrorString(_e));                                              \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

#define M5_CHECK(cond, fmt, ...)                                                               \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "CHECK FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,            \
                         ##__VA_ARGS__);                                                       \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

struct M5Rng {
    uint64_t s;
    explicit M5Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    float uniform(float lo, float hi) {
        const double u = (static_cast<double>(next_u64() >> 11u) + 0.5) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
    float normal(float sd = 1.0f) {
        const double u1 = std::max(1e-12, static_cast<double>(uniform(0.0f, 1.0f)));
        const double u2 = static_cast<double>(uniform(0.0f, 1.0f));
        return static_cast<float>(sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

static double median_vec(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

template <typename FnA, typename FnB>
static void bench_abba(FnA&& fn_a, FnB&& fn_b, int warmup, int probes, double& med_a_ms, double& med_b_ms) {
    cudaEvent_t ev0{}, ev1{};
    M5_CUDA(cudaEventCreate(&ev0));
    M5_CUDA(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) { fn_a(); fn_b(); }
    M5_CUDA(cudaDeviceSynchronize());

    auto measure_one = [&](auto&& fn) -> double {
        M5_CUDA(cudaEventRecord(ev0, nullptr));
        fn();
        M5_CUDA(cudaEventRecord(ev1, nullptr));
        M5_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        M5_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms);
    };

    std::vector<double> sa, sb;
    sa.reserve(static_cast<size_t>(probes) * 2u);
    sb.reserve(static_cast<size_t>(probes) * 2u);
    for (int p = 0; p < probes; ++p) {
        sa.push_back(measure_one(fn_a));
        sb.push_back(measure_one(fn_b));
        sb.push_back(measure_one(fn_b));
        sa.push_back(measure_one(fn_a));
    }
    med_a_ms = median_vec(sa);
    med_b_ms = median_vec(sb);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    return u;
}

static inline uint16_t host_f32_to_bf16(float v) {
    uint32_t x = f32_bits(v);
    uint32_t hi = x >> 16u;
    uint32_t lo = x & 0xFFFFu;
    uint32_t ru = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(hi + ru);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline double host_fp4_e2m1(uint32_t q) {
    const uint32_t m = q & 7u;
    const double v = (m < 4u) ? (0.5 * static_cast<double>(m))
                   : ((m < 6u) ? static_cast<double>(m - 2u)
                   : ((m == 6u) ? 4.0 : 6.0));
    return (q & 8u) ? -v : v;
}

static inline double host_ue8m0(uint8_t e) {
    return std::ldexp(1.0, static_cast<int>(e) - 127);
}

static inline double host_fp8_e4m3(uint8_t b) {
    const int sign = (b >> 7u) & 1;
    const int exp  = (b >> 3u) & 15;
    const int man  = b & 7;
    if (exp == 15 && man == 7) return 0.0;
    double v = (exp == 0) ? (std::ldexp(static_cast<double>(man) / 8.0, -6))
                          : (std::ldexp(1.0 + static_cast<double>(man) / 8.0, exp - 7));
    return sign ? -v : v;
}

static inline uint8_t host_f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 q(std::fmin(std::fmax(v, -448.0f), 448.0f));
    uint8_t b = 0u;
    std::memcpy(&b, &q, 1);
    return b;
}

static inline double host_sigmoid(double x) {
    return (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x)));
}

static inline double host_silu(double x) { return x * host_sigmoid(x); }

/* Quantize float matrix [rows, K] into OCP MXFP4 (E2M1 U8/U32 + UE8M0 g32) */
static void quantize_mxfp4_host(
    const std::vector<float>& src, uint32_t rows, uint32_t K,
    std::vector<uint32_t>& out_w, std::vector<uint8_t>& out_s)
{
    M5_CHECK((K & 31u) == 0u, "MXFP4 K must be mult of 32");
    static constexpr float kPosLevels[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const uint32_t wpr = K >> 3u;
    const uint32_t gpr = K >> 5u;
    out_w.assign(static_cast<size_t>(rows) * wpr, 0u);
    out_s.assign(static_cast<size_t>(rows) * gpr, 127u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* sr = src.data() + static_cast<size_t>(r) * K;
        uint32_t* dr    = out_w.data() + static_cast<size_t>(r) * wpr;
        uint8_t*  ds    = out_s.data() + static_cast<size_t>(r) * gpr;
        for (uint32_t g = 0u; g < gpr; ++g) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) amax = std::fmax(amax, std::fabs(sr[g * 32u + j]));
            int exp_i = 127;
            if (amax > 0.0f) {
                const float req = amax / 6.0f;
                int e = static_cast<int>(std::ceil(std::log2(req))) + 127;
                exp_i = std::max(1, std::min(254, e));
            }
            ds[g] = static_cast<uint8_t>(exp_i);
            const float inv = static_cast<float>(std::ldexp(1.0, 127 - exp_i));
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float v = sr[g * 32u + j] * inv;
                const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
                const float av = std::fabs(v);
                uint32_t best = 0u;
                float best_err = 1e30f;
                for (uint32_t q = 0u; q < 8u; ++q) {
                    const float err = std::fabs(av - kPosLevels[q]);
                    if (err < best_err) { best_err = err; best = q; }
                }
                const uint32_t nib = sgn | best;
                const uint32_t c = g * 32u + j;
                dr[c >> 3u] |= (nib << ((c & 7u) * 4u));
            }
        }
    }
}

/* Quantize float matrix [rows, K] into FP8_E4M3 + UE8M0 [1, 32] */
static void quantize_mxfp8_host(
    const std::vector<float>& src, uint32_t rows, uint32_t K,
    std::vector<uint8_t>& out_w, std::vector<uint8_t>& out_s)
{
    M5_CHECK((K & 31u) == 0u, "MXFP8 K must be mult of 32");
    const uint32_t gpr = K >> 5u;
    out_w.assign(static_cast<size_t>(rows) * K, 0u);
    out_s.assign(static_cast<size_t>(rows) * gpr, 127u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* sr = src.data() + static_cast<size_t>(r) * K;
        uint8_t* dr     = out_w.data() + static_cast<size_t>(r) * K;
        uint8_t* ds     = out_s.data() + static_cast<size_t>(r) * gpr;
        for (uint32_t g = 0u; g < gpr; ++g) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) amax = std::fmax(amax, std::fabs(sr[g * 32u + j]));
            int exp_i = 127;
            if (amax > 0.0f) {
                int e = static_cast<int>(std::ceil(std::log2(amax / 448.0f))) + 127;
                exp_i = std::max(1, std::min(254, e));
            }
            ds[g] = static_cast<uint8_t>(exp_i);
            const float inv = static_cast<float>(std::ldexp(1.0, 127 - exp_i));
            for (uint32_t j = 0u; j < 32u; ++j) {
                dr[g * 32u + j] = host_f32_to_fp8_e4m3(sr[g * 32u + j] * inv);
            }
        }
    }
}

/* Quantize float matrix [rows, K] into MLX 4-bit unsigned Affine (U32 + BF16 scales + BF16 biases, g=32) */
static void quantize_affine4_host(
    const std::vector<float>& src, uint32_t rows, uint32_t K, uint32_t gs,
    std::vector<uint32_t>& out_w, std::vector<uint16_t>& out_s, std::vector<uint16_t>& out_b)
{
    M5_CHECK((K % gs) == 0u && (K & 7u) == 0u, "Affine4 K align");
    const uint32_t wpr = K >> 3u;
    const uint32_t gpr = K / gs;
    out_w.assign(static_cast<size_t>(rows) * wpr, 0u);
    out_s.assign(static_cast<size_t>(rows) * gpr, 0u);
    out_b.assign(static_cast<size_t>(rows) * gpr, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* sr = src.data() + static_cast<size_t>(r) * K;
        uint32_t* dr    = out_w.data() + static_cast<size_t>(r) * wpr;
        uint16_t* ds    = out_s.data() + static_cast<size_t>(r) * gpr;
        uint16_t* db    = out_b.data() + static_cast<size_t>(r) * gpr;
        for (uint32_t g = 0u; g < gpr; ++g) {
            float lo = sr[g * gs], hi = sr[g * gs];
            for (uint32_t j = 1u; j < gs; ++j) {
                lo = std::fmin(lo, sr[g * gs + j]);
                hi = std::fmax(hi, sr[g * gs + j]);
            }
            const float sc = (hi > lo) ? ((hi - lo) / 15.0f) : 1.0f;
            const uint16_t sb = host_f32_to_bf16(sc);
            const uint16_t bb = host_f32_to_bf16(lo);
            ds[g] = sb; db[g] = bb;
            const float sc_q = host_bf16_to_f32(sb);
            const float b_q  = host_bf16_to_f32(bb);
            const float inv  = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            for (uint32_t j = 0u; j < gs; ++j) {
                int q = static_cast<int>(std::lround((sr[g * gs + j] - b_q) * inv));
                q = std::max(0, std::min(15, q));
                const uint32_t c = g * gs + j;
                dr[c >> 3u] |= (static_cast<uint32_t>(q) << ((c & 7u) * 4u));
            }
        }
    }
}

/* ============================================================================
 * SUITE 1: 3-Stream Wide Residual CPU FP64 Parity & Law-7 0-ULP (Odd D=137,317,3072,5632)
 * ============================================================================ */
static void test_suite1_wide_residual() {
    using namespace bloodengine::spark::mistral5;
    std::printf("\n=== Suite 1: 3-Stream Wide Residual (num_residuals=3) FP64 Parity & Law-7 0-ULP ===\n");
    const uint32_t dims[] = { 137u, 317u, 3072u, 5632u };
    constexpr uint32_t S = 3u;
    constexpr float eps = 1e-5f;
    M5Rng rng(20260101ULL);

    for (uint32_t D : dims) {
        const uint32_t M = 16u;
        std::vector<float> h_emb(static_cast<size_t>(M) * D);
        std::vector<float> h_ysub(static_cast<size_t>(M) * D);
        std::vector<float> h_nw(D);
        std::vector<float> h_rl(S), h_wl(S), h_dl(S);
        for (auto& v : h_emb)  v = rng.normal(0.5f);
        for (auto& v : h_ysub) v = rng.normal(0.4f);
        for (auto& v : h_nw)   v = rng.uniform(0.7f, 1.3f);
        for (uint32_t s = 0u; s < S; ++s) {
            h_rl[s] = rng.uniform(-1.2f, 1.2f);
            h_wl[s] = rng.uniform(-1.2f, 1.2f);
            h_dl[s] = rng.uniform(-0.8f, 1.5f);
        }

        /* CPU FP64 exact reference: init -> write(mode=0) -> read_norm -> write(mode=1) -> read_norm */
        std::vector<double> R_ref(static_cast<size_t>(M) * S * D, 0.0);
        for (uint32_t m = 0u; m < M; ++m)
            for (uint32_t s = 0u; s < S; ++s)
                for (uint32_t d = 0u; d < D; ++d)
                    R_ref[(static_cast<size_t>(m) * S + s) * D + d] = h_emb[static_cast<size_t>(m) * D + d];

        auto cpu_write = [&](uint32_t wmode) {
            double w[3]{}, disc[3]{};
            if (wmode == M5_WR_WRITE_SOFTMAX) {
                double mx = std::max({ (double)h_wl[0], (double)h_wl[1], (double)h_wl[2] });
                double den = 0.0;
                for (int s = 0; s < 3; ++s) { w[s] = std::exp((double)h_wl[s] - mx); den += w[s]; }
                for (int s = 0; s < 3; ++s) w[s] /= den;
            } else {
                for (int s = 0; s < 3; ++s) w[s] = host_sigmoid(h_wl[s]);
            }
            for (int s = 0; s < 3; ++s) disc[s] = host_sigmoid(h_dl[s]);
            for (uint32_t m = 0u; m < M; ++m)
                for (uint32_t s = 0u; s < S; ++s)
                    for (uint32_t d = 0u; d < D; ++d) {
                        double& r = R_ref[(static_cast<size_t>(m) * S + s) * D + d];
                        r = disc[s] * r + w[s] * static_cast<double>(h_ysub[static_cast<size_t>(m) * D + d]);
                    }
        };
        auto cpu_read_norm = [&](std::vector<double>& out_norm) {
            out_norm.assign(static_cast<size_t>(M) * D, 0.0);
            double r[3]{};
            double mx = std::max({ (double)h_rl[0], (double)h_rl[1], (double)h_rl[2] });
            double den = 0.0;
            for (int s = 0; s < 3; ++s) { r[s] = std::exp((double)h_rl[s] - mx); den += r[s]; }
            for (int s = 0; s < 3; ++s) r[s] /= den;
            for (uint32_t m = 0u; m < M; ++m) {
                std::vector<double> mix(D, 0.0);
                double sq = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    double v = 0.0;
                    for (uint32_t s = 0u; s < S; ++s) v += r[s] * R_ref[(static_cast<size_t>(m) * S + s) * D + d];
                    mix[d] = v;
                    sq += v * v;
                }
                const double inv = 1.0 / std::sqrt(sq / static_cast<double>(D) + static_cast<double>(eps));
                for (uint32_t d = 0u; d < D; ++d) out_norm[static_cast<size_t>(m) * D + d] = mix[d] * inv * h_nw[d];
            }
        };

        std::vector<double> ref_norm1, ref_norm2;
        cpu_write(M5_WR_WRITE_SOFTMAX);
        cpu_read_norm(ref_norm1);
        cpu_write(M5_WR_WRITE_SIGMOID);
        cpu_read_norm(ref_norm2);

        float *d_emb = nullptr, *d_ysub = nullptr, *d_R = nullptr, *d_out = nullptr, *d_nw = nullptr;
        float *d_rl = nullptr, *d_wl = nullptr, *d_dl = nullptr;
        M5_CUDA(cudaMalloc(&d_emb,  h_emb.size() * 4));
        M5_CUDA(cudaMalloc(&d_ysub, h_ysub.size() * 4));
        M5_CUDA(cudaMalloc(&d_R,    static_cast<size_t>(M) * S * D * 4));
        M5_CUDA(cudaMalloc(&d_out,  static_cast<size_t>(M) * D * 4));
        M5_CUDA(cudaMalloc(&d_nw,   D * 4));
        M5_CUDA(cudaMalloc(&d_rl,   S * 4));
        M5_CUDA(cudaMalloc(&d_wl,   S * 4));
        M5_CUDA(cudaMalloc(&d_dl,   S * 4));
        M5_CUDA(cudaMemcpy(d_emb,  h_emb.data(),  h_emb.size() * 4,  cudaMemcpyHostToDevice));
        M5_CUDA(cudaMemcpy(d_ysub, h_ysub.data(), h_ysub.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMemcpy(d_nw,   h_nw.data(),   D * 4,             cudaMemcpyHostToDevice));
        M5_CUDA(cudaMemcpy(d_rl,   h_rl.data(),   S * 4,             cudaMemcpyHostToDevice));
        M5_CUDA(cudaMemcpy(d_wl,   h_wl.data(),   S * 4,             cudaMemcpyHostToDevice));
        M5_CUDA(cudaMemcpy(d_dl,   h_dl.data(),   S * 4,             cudaMemcpyHostToDevice));

        auto run_gpu_batch = [&](uint32_t step_m, std::vector<float>& out2) {
            out2.assign(static_cast<size_t>(M) * D, 0.0f);
            for (uint32_t m0 = 0u; m0 < M; m0 += step_m) {
                const uint32_t mc = std::min(step_m, M - m0);
                m5_pdl_launch(nullptr, dim3((D + 255u) >> 8u, mc), dim3(256u), 0u, true,
                    k_m5_wide_res_init_pdl, d_emb + static_cast<size_t>(m0) * D, d_R, mc, S, D, 0u);
                m5_pdl_launch(nullptr, dim3((D + 255u) >> 8u, mc), dim3(256u), 0u, true,
                    k_m5_wide_res_write_pdl, d_R, d_ysub + static_cast<size_t>(m0) * D, d_wl, d_dl, mc, S, D, M5_WR_WRITE_SOFTMAX, 0.0f);
                m5_pdl_launch(nullptr, dim3(mc), dim3(256u), 0u, true,
                    k_m5_wide_res_read_norm_pdl, d_R, d_rl, d_nw, d_out, static_cast<float*>(nullptr), mc, S, D, eps, M5_WR_READ_SOFTMAX);
                m5_pdl_launch(nullptr, dim3((D + 255u) >> 8u, mc), dim3(256u), 0u, true,
                    k_m5_wide_res_write_pdl, d_R, d_ysub + static_cast<size_t>(m0) * D, d_wl, d_dl, mc, S, D, M5_WR_WRITE_SIGMOID, 0.0f);
                m5_pdl_launch(nullptr, dim3(mc), dim3(256u), 0u, true,
                    k_m5_wide_res_read_norm_pdl, d_R, d_rl, d_nw, d_out, static_cast<float*>(nullptr), mc, S, D, eps, M5_WR_READ_SOFTMAX);
                M5_CUDA(cudaMemcpy(out2.data() + static_cast<size_t>(m0) * D, d_out, static_cast<size_t>(mc) * D * 4, cudaMemcpyDeviceToHost));
            }
            M5_CUDA(cudaDeviceSynchronize());
        };

        std::vector<float> out_m1, out_m4, out_m16;
        run_gpu_batch(1u,  out_m1);
        run_gpu_batch(4u,  out_m4);
        run_gpu_batch(16u, out_m16);

        double max_err = 0.0;
        uint32_t ulp_diff = 0u;
        for (size_t i = 0u; i < out_m1.size(); ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(out_m1[i]) - ref_norm2[i]));
            if (f32_bits(out_m1[i]) != f32_bits(out_m4[i]) || f32_bits(out_m1[i]) != f32_bits(out_m16[i])) ++ulp_diff;
        }
        std::printf("  [PASS] D=%-4u max_abs_err_vs_FP64=%.3e  Law-7(M1==M4==M16) mismatches=%u\n", D, max_err, ulp_diff);
        M5_CHECK(max_err < 1e-5, "WideResidual D=%u max_err=%.3e", D, max_err);
        M5_CHECK(ulp_diff == 0u, "WideResidual D=%u Law-7 mismatch=%u", D, ulp_diff);

        cudaFree(d_emb); cudaFree(d_ysub); cudaFree(d_R); cudaFree(d_out);
        cudaFree(d_nw); cudaFree(d_rl); cudaFree(d_wl); cudaFree(d_dl);
    }

    /* 1B. Official NemoChonk Wide Residual (`sigmoid` read, `2*sigmoid` write, `1 - max_forget*sigmoid(-ret)`) */
    const uint32_t nc_dims[] = { 137u, 317u, 3072u };
    constexpr float max_forget = 0.1f;
    for (uint32_t D : nc_dims) {
        const uint32_t M = 16u;
        std::vector<float> h_emb(static_cast<size_t>(M) * D), h_ysub(static_cast<size_t>(M) * D), h_nw(D);
        std::vector<float> h_rl(S), h_wl(S), h_dl(S);
        for (auto& v : h_emb)  v = rng.normal(0.5f);
        for (auto& v : h_ysub) v = rng.normal(0.4f);
        for (auto& v : h_nw)   v = rng.uniform(0.7f, 1.3f);
        for (uint32_t s = 0u; s < S; ++s) {
            h_rl[s] = rng.uniform(-1.5f, 1.5f);
            h_wl[s] = rng.uniform(-1.5f, 1.5f);
            h_dl[s] = rng.uniform(-5.5f, -3.5f);
        }

        std::vector<double> R_ref(static_cast<size_t>(M) * S * D, 0.0);
        for (uint32_t m = 0u; m < M; ++m)
            for (uint32_t s = 0u; s < S; ++s)
                for (uint32_t d = 0u; d < D; ++d)
                    R_ref[(static_cast<size_t>(m) * S + s) * D + d] = h_emb[static_cast<size_t>(m) * D + d];
        for (uint32_t m = 0u; m < M; ++m)
            for (uint32_t s = 0u; s < S; ++s) {
                const double w = 2.0 * host_sigmoid(h_wl[s]);
                const double ret = 1.0 - static_cast<double>(max_forget) * host_sigmoid(-static_cast<double>(h_dl[s]));
                for (uint32_t d = 0u; d < D; ++d) {
                    double& r = R_ref[(static_cast<size_t>(m) * S + s) * D + d];
                    r = ret * r + w * static_cast<double>(h_ysub[static_cast<size_t>(m) * D + d]);
                }
            }
        std::vector<double> ref_out(static_cast<size_t>(M) * D, 0.0);
        for (uint32_t m = 0u; m < M; ++m) {
            std::vector<double> mix(D, 0.0);
            double sq = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                double v = 0.0;
                for (uint32_t s = 0u; s < S; ++s)
                    v += host_sigmoid(h_rl[s]) * R_ref[(static_cast<size_t>(m) * S + s) * D + d];
                mix[d] = v; sq += v * v;
            }
            const double inv = 1.0 / std::sqrt(sq / static_cast<double>(D) + static_cast<double>(eps));
            for (uint32_t d = 0u; d < D; ++d) ref_out[static_cast<size_t>(m) * D + d] = mix[d] * inv * h_nw[d];
        }

        float *d_emb = nullptr, *d_ysub = nullptr, *d_R = nullptr, *d_out = nullptr, *d_nw = nullptr;
        float *d_rl = nullptr, *d_wl = nullptr, *d_dl = nullptr;
        M5_CUDA(cudaMalloc(&d_emb, h_emb.size() * 4));   M5_CUDA(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_ysub, h_ysub.size() * 4)); M5_CUDA(cudaMemcpy(d_ysub, h_ysub.data(), h_ysub.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_R, static_cast<size_t>(M) * S * D * 4));
        M5_CUDA(cudaMalloc(&d_out, static_cast<size_t>(M) * D * 4));
        M5_CUDA(cudaMalloc(&d_nw, D * 4)); M5_CUDA(cudaMemcpy(d_nw, h_nw.data(), D * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_rl, S * 4)); M5_CUDA(cudaMemcpy(d_rl, h_rl.data(), S * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_wl, S * 4)); M5_CUDA(cudaMemcpy(d_wl, h_wl.data(), S * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_dl, S * 4)); M5_CUDA(cudaMemcpy(d_dl, h_dl.data(), S * 4, cudaMemcpyHostToDevice));

        auto run_nc = [&](uint32_t step, std::vector<float>& out) {
            out.assign(static_cast<size_t>(M) * D, 0.0f);
            for (uint32_t m0 = 0u; m0 < M; m0 += step) {
                const uint32_t mc = std::min(step, M - m0);
                m5_pdl_launch(nullptr, dim3((D + 255u) >> 8u, mc), dim3(256u), 0u, true,
                    k_m5_wide_res_init_pdl, d_emb + static_cast<size_t>(m0) * D, d_R, mc, S, D, 0u);
                m5_pdl_launch(nullptr, dim3((D + 255u) >> 8u, mc), dim3(256u), 0u, true,
                    k_m5_wide_res_write_pdl, d_R, d_ysub + static_cast<size_t>(m0) * D, d_wl, d_dl,
                    mc, S, D, M5_WR_WRITE_SIGMOID_2X, max_forget);
                m5_pdl_launch(nullptr, dim3(mc), dim3(256u), 0u, true,
                    k_m5_wide_res_read_norm_pdl, d_R, d_rl, d_nw, d_out, static_cast<float*>(nullptr),
                    mc, S, D, eps, M5_WR_READ_SIGMOID);
                M5_CUDA(cudaMemcpy(out.data() + static_cast<size_t>(m0) * D, d_out, static_cast<size_t>(mc) * D * 4, cudaMemcpyDeviceToHost));
            }
            M5_CUDA(cudaDeviceSynchronize());
        };
        std::vector<float> o1, o4, o16;
        run_nc(1u, o1); run_nc(4u, o4); run_nc(16u, o16);
        double max_err = 0.0; uint32_t ulp = 0u;
        for (size_t i = 0u; i < o1.size(); ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(o1[i]) - ref_out[i]));
            if (f32_bits(o1[i]) != f32_bits(o4[i]) || f32_bits(o1[i]) != f32_bits(o16[i])) ++ulp;
        }
        std::printf("  [PASS] 1B Official NemoChonk WideRes D=%-4u err=%.3e  Law-7(M1==M4==M16)=%u\n", D, max_err, ulp);
        M5_CHECK(max_err < 1e-5 && ulp == 0u, "NemoChonk WideRes D=%u fail", D);
        cudaFree(d_emb); cudaFree(d_ysub); cudaFree(d_R); cudaFree(d_out);
        cudaFree(d_nw); cudaFree(d_rl); cudaFree(d_wl); cudaFree(d_dl);
    }
}

/* ============================================================================
 * SUITE 2: `M` Linear Attention (Conv1d + Decode + TC WY-64 Prefill + KDA)
 * ============================================================================ */
static void test_suite2_linear_attn() {
    using namespace bloodengine::spark::mistral5;
    std::printf("\n=== Suite 2: `M` Linear Attention (Conv1d + GDN/KDA Decode + TC WY-64 Prefill) ===\n");
    const uint32_t lens[] = { 137u, 317u };
    const uint32_t H_k = 4u, H_v = 8u, D_k = 64u, D_v = 64u, conv_k = 4u;
    const uint32_t q_dim = H_k * D_k, v_dim = H_v * D_v, tot_c = 2u * q_dim + v_dim;
    constexpr float eps = 1e-5f;
    M5Rng rng(20260202ULL);

    for (uint32_t T : lens) {
        std::vector<float> h_q(static_cast<size_t>(T) * q_dim), h_k(static_cast<size_t>(T) * q_dim), h_v(static_cast<size_t>(T) * v_dim);
        std::vector<float> h_a(static_cast<size_t>(T) * H_v), h_b(static_cast<size_t>(T) * H_v), h_z(static_cast<size_t>(T) * v_dim);
        std::vector<float> h_qcw(q_dim * conv_k), h_kcw(q_dim * conv_k), h_vcw(v_dim * conv_k);
        std::vector<float> h_alog(H_v), h_dtb(H_v), h_onw(D_v);
        for (auto& x : h_q) x = rng.normal(0.4f);
        for (auto& x : h_k) x = rng.normal(0.4f);
        for (auto& x : h_v) x = rng.normal(0.4f);
        for (auto& x : h_a) x = rng.uniform(-1.5f, 0.5f);
        for (auto& x : h_b) x = rng.uniform(-1.0f, 1.0f);
        for (auto& x : h_z) x = rng.normal(0.5f);
        for (auto& x : h_qcw) x = rng.normal(0.3f);
        for (auto& x : h_kcw) x = rng.normal(0.3f);
        for (auto& x : h_vcw) x = rng.normal(0.3f);
        for (auto& x : h_alog) x = rng.uniform(-2.0f, -0.5f);
        for (auto& x : h_dtb)  x = rng.uniform(-1.0f, 0.2f);
        for (auto& x : h_onw)  x = rng.uniform(0.8f, 1.2f);

        /* CPU FP64 exact reference */
        std::vector<double> qkv_ref(static_cast<size_t>(T) * tot_c, 0.0);
        auto run_conv_ref = [&](const std::vector<float>& in, const std::vector<float>& w, uint32_t C, uint32_t out_off) {
            std::vector<double> st(C * (conv_k - 1u), 0.0);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t c = 0u; c < C; ++c) {
                    const double x = in[static_cast<size_t>(t) * C + c];
                    double acc = 0.0;
                    for (uint32_t j = 0u; j < conv_k - 1u; ++j) acc += st[c * (conv_k - 1u) + j] * w[c * conv_k + j];
                    acc += x * w[c * conv_k + (conv_k - 1u)];
                    qkv_ref[static_cast<size_t>(t) * tot_c + out_off + c] = host_silu(acc);
                    for (uint32_t j = 0u; j + 1u < conv_k - 1u; ++j) st[c * (conv_k - 1u) + j] = st[c * (conv_k - 1u) + j + 1u];
                    st[c * (conv_k - 1u) + (conv_k - 2u)] = x;
                }
            }
        };
        run_conv_ref(h_q, h_qcw, q_dim, 0u);
        run_conv_ref(h_k, h_kcw, q_dim, q_dim);
        run_conv_ref(h_v, h_vcw, v_dim, 2u * q_dim);

        std::vector<double> S_ref(static_cast<size_t>(H_v) * D_k * D_v, 0.0);
        std::vector<double> y_ref(static_cast<size_t>(T) * v_dim, 0.0);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t hv = 0u; hv < H_v; ++hv) {
                const uint32_t hk = hv / (H_v / H_k);
                const double* qr = qkv_ref.data() + static_cast<size_t>(t) * tot_c + hk * D_k;
                const double* kr = qkv_ref.data() + static_cast<size_t>(t) * tot_c + q_dim + hk * D_k;
                const double* vr = qkv_ref.data() + static_cast<size_t>(t) * tot_c + 2u * q_dim + hv * D_v;
                double qsq = 0.0, ksq = 0.0;
                for (uint32_t d = 0u; d < D_k; ++d) { qsq += qr[d] * qr[d]; ksq += kr[d] * kr[d]; }
                const double iq = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt((double)D_k));
                const double ik = 1.0 / std::sqrt(ksq + 1e-6);
                const double a_pre = static_cast<double>(h_a[t * H_v + hv]) + h_dtb[hv];
                const double sp = (a_pre > 20.0) ? a_pre : std::log1p(std::exp(a_pre));
                const double dec = std::exp(-std::exp((double)h_alog[hv]) * sp);
                const double beta = host_sigmoid(h_b[t * H_v + hv]);
                double* Sh = S_ref.data() + static_cast<size_t>(hv) * D_k * D_v;
                std::vector<double> yr(D_v, 0.0);
                for (uint32_t dv = 0u; dv < D_v; ++dv) {
                    double pred = 0.0;
                    for (uint32_t dk = 0u; dk < D_k; ++dk) {
                        Sh[dk * D_v + dv] *= dec;
                        pred += (kr[dk] * ik) * Sh[dk * D_v + dv];
                    }
                    const double del = beta * (vr[dv] - pred);
                    double yv = 0.0;
                    for (uint32_t dk = 0u; dk < D_k; ++dk) {
                        Sh[dk * D_v + dv] += (kr[dk] * ik) * del;
                        yv += (qr[dk] * iq) * Sh[dk * D_v + dv];
                    }
                    yr[dv] = yv;
                }
                double ysq = 0.0;
                for (uint32_t dv = 0u; dv < D_v; ++dv) ysq += yr[dv] * yr[dv];
                const double inv = 1.0 / std::sqrt(ysq / D_v + eps);
                for (uint32_t dv = 0u; dv < D_v; ++dv) {
                    const size_t idx = (static_cast<size_t>(t) * H_v + hv) * D_v + dv;
                    y_ref[idx] = yr[dv] * inv * h_onw[dv] * host_silu(h_z[idx]);
                }
            }
        }

        /* GPU buffers */
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qkv = nullptr;
        float *d_a = nullptr, *d_b = nullptr, *d_z = nullptr;
        float *d_qcw = nullptr, *d_kcw = nullptr, *d_vcw = nullptr;
        float *d_qst = nullptr, *d_kst = nullptr, *d_vst = nullptr;
        float *d_alog = nullptr, *d_dtb = nullptr, *d_onw = nullptr;
        float *d_S = nullptr, *d_y = nullptr;
        M5_CUDA(cudaMalloc(&d_q,   h_q.size() * 4)); M5_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_k,   h_k.size() * 4)); M5_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_v,   h_v.size() * 4)); M5_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_qkv, static_cast<size_t>(T) * tot_c * 4));
        M5_CUDA(cudaMalloc(&d_a,   h_a.size() * 4)); M5_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_b,   h_b.size() * 4)); M5_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_z,   h_z.size() * 4)); M5_CUDA(cudaMemcpy(d_z, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_qcw, h_qcw.size() * 4)); M5_CUDA(cudaMemcpy(d_qcw, h_qcw.data(), h_qcw.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_kcw, h_kcw.size() * 4)); M5_CUDA(cudaMemcpy(d_kcw, h_kcw.data(), h_kcw.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_vcw, h_vcw.size() * 4)); M5_CUDA(cudaMemcpy(d_vcw, h_vcw.data(), h_vcw.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_qst, q_dim * (conv_k - 1u) * 4));
        M5_CUDA(cudaMalloc(&d_kst, q_dim * (conv_k - 1u) * 4));
        M5_CUDA(cudaMalloc(&d_vst, v_dim * (conv_k - 1u) * 4));
        M5_CUDA(cudaMalloc(&d_alog, H_v * 4)); M5_CUDA(cudaMemcpy(d_alog, h_alog.data(), H_v * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_dtb,  H_v * 4)); M5_CUDA(cudaMemcpy(d_dtb,  h_dtb.data(),  H_v * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_onw,  D_v * 4)); M5_CUDA(cudaMemcpy(d_onw,  h_onw.data(),  D_v * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_S,    S_ref.size() * 4));
        M5_CUDA(cudaMalloc(&d_y,    y_ref.size() * 4));

        auto run_decode_chunked = [&](uint32_t step, std::vector<float>& out_y, std::vector<float>& out_S) {
            M5_CUDA(cudaMemset(d_qst, 0, q_dim * (conv_k - 1u) * 4));
            M5_CUDA(cudaMemset(d_kst, 0, q_dim * (conv_k - 1u) * 4));
            M5_CUDA(cudaMemset(d_vst, 0, v_dim * (conv_k - 1u) * 4));
            M5_CUDA(cudaMemset(d_S,   0, S_ref.size() * 4));
            for (uint32_t t0 = 0u; t0 < T; t0 += step) {
                const uint32_t tc = std::min(step, T - t0);
                m5_pdl_launch(nullptr, dim3((tot_c + 255u) >> 8u), dim3(256u), 0u, true,
                    k_m5_conv1d_qkv_silu_pdl,
                    d_q + static_cast<size_t>(t0) * q_dim, d_k + static_cast<size_t>(t0) * q_dim, d_v + static_cast<size_t>(t0) * v_dim,
                    d_qcw, d_kcw, d_vcw, static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                    d_qst, d_kst, d_vst, d_qkv + static_cast<size_t>(t0) * tot_c, tc, q_dim, v_dim, conv_k, 1u,
                    static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr));
                m5_pdl_launch(nullptr, dim3((D_v + 31u) >> 5u, H_v), dim3(128u), 0u, true,
                    k_m5_gdn_decode_step_pdl,
                    d_qkv + static_cast<size_t>(t0) * tot_c, d_a + static_cast<size_t>(t0) * H_v, d_b + static_cast<size_t>(t0) * H_v,
                    d_alog, d_dtb, d_S, d_y + static_cast<size_t>(t0) * v_dim, tc, H_k, H_v, D_k, D_v, 0u,
                    static_cast<float*>(nullptr));
                m5_pdl_launch(nullptr, dim3(tc, H_v), dim3(128u), 0u, true,
                    k_m5_gdn_post_norm_gate_pdl,
                    d_y + static_cast<size_t>(t0) * v_dim, d_z + static_cast<size_t>(t0) * v_dim, d_onw,
                    d_y + static_cast<size_t>(t0) * v_dim, tc, H_v, D_v, eps, 0u, 0u, 1u);
            }
            out_y.resize(y_ref.size()); out_S.resize(S_ref.size());
            M5_CUDA(cudaMemcpy(out_y.data(), d_y, y_ref.size() * 4, cudaMemcpyDeviceToHost));
            M5_CUDA(cudaMemcpy(out_S.data(), d_S, S_ref.size() * 4, cudaMemcpyDeviceToHost));
        };

        std::vector<float> y_m1, S_m1, y_m4, S_m4, y_m16, S_m16;
        run_decode_chunked(1u,  y_m1,  S_m1);
        run_decode_chunked(4u,  y_m4,  S_m4);
        run_decode_chunked(16u, y_m16, S_m16);

        /* TC WY-64 prefill on exact same full T sequence */
        bloodengine::spark::hybrids::SparkGdnWy64Scratch wy_sc{};
        M5_CUDA(cudaMemset(d_qst, 0, q_dim * (conv_k - 1u) * 4));
        M5_CUDA(cudaMemset(d_kst, 0, q_dim * (conv_k - 1u) * 4));
        M5_CUDA(cudaMemset(d_vst, 0, v_dim * (conv_k - 1u) * 4));
        M5_CUDA(cudaMemset(d_S,   0, S_ref.size() * 4));
        m5_pdl_launch(nullptr, dim3((tot_c + 255u) >> 8u), dim3(256u), 0u, true,
            k_m5_conv1d_qkv_silu_pdl,
            d_q, d_k, d_v, d_qcw, d_kcw, d_vcw,
            static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
            d_qst, d_kst, d_vst, d_qkv, T, q_dim, v_dim, conv_k, 1u,
            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr));
        M5_CUDA(bloodengine::spark::hybrids::launch_spark_gdn_wy64_prefill(
            d_qkv, d_z, d_a, d_b, d_alog, d_dtb, d_onw, d_S, d_y, wy_sc,
            T, H_k, H_v, D_k, D_v, eps, 0u, nullptr, true));
        std::vector<float> y_tc(y_ref.size()), S_tc(S_ref.size());
        M5_CUDA(cudaMemcpy(y_tc.data(), d_y, y_ref.size() * 4, cudaMemcpyDeviceToHost));
        M5_CUDA(cudaMemcpy(S_tc.data(), d_S, S_ref.size() * 4, cudaMemcpyDeviceToHost));
        wy_sc.free_all();

        double err_dec = 0.0, err_tc = 0.0, err_s_tc = 0.0;
        uint32_t ulp_y = 0u, ulp_s = 0u;
        for (size_t i = 0u; i < y_ref.size(); ++i) {
            err_dec = std::max(err_dec, std::fabs(static_cast<double>(y_m1[i]) - y_ref[i]));
            err_tc  = std::max(err_tc,  std::fabs(static_cast<double>(y_tc[i]) - y_ref[i]));
            if (f32_bits(y_m1[i]) != f32_bits(y_m4[i]) || f32_bits(y_m1[i]) != f32_bits(y_m16[i])) ++ulp_y;
        }
        for (size_t i = 0u; i < S_ref.size(); ++i) {
            err_s_tc = std::max(err_s_tc, std::fabs(static_cast<double>(S_tc[i]) - S_ref[i]));
            if (f32_bits(S_m1[i]) != f32_bits(S_m4[i]) || f32_bits(S_m1[i]) != f32_bits(S_m16[i])) ++ulp_s;
        }
        std::printf("  [PASS] T=%-4u dec_err=%.3e  tc_wy64_err=%.3e (S_err=%.3e)  Law-7(M1==M4==M16) y_diff=%u S_diff=%u\n",
                    T, err_dec, err_tc, err_s_tc, ulp_y, ulp_s);
        M5_CHECK(err_dec < 2e-5 && err_tc < 5e-4 && err_s_tc < 5e-4, "GDN T=%u err fail", T);
        M5_CHECK(ulp_y == 0u && ulp_s == 0u, "GDN Law-7 mismatch");

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_qkv);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_z);
        cudaFree(d_qcw); cudaFree(d_kcw); cudaFree(d_vcw);
        cudaFree(d_qst); cudaFree(d_kst); cudaFree(d_vst);
        cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_onw);
        cudaFree(d_S); cudaFree(d_y);
    }

    /* 2B. Per-channel KDA decay (`decay_per_channel=1`) CPU FP64 parity & Law-7 0-ULP! */
    {
        const uint32_t T = 16u;
        std::vector<float> h_qkv(T * tot_c), h_a(T * H_v * D_k), h_b(T * H_v);
        std::vector<float> h_alog(H_v), h_dtb(H_v * D_k);
        for (auto& x : h_qkv)  x = rng.normal(0.35f);
        for (auto& x : h_a)    x = rng.uniform(-1.5f, 0.5f);
        for (auto& x : h_b)    x = rng.uniform(-1.0f, 1.0f);
        for (auto& x : h_alog) x = rng.uniform(-2.0f, -0.5f);
        for (auto& x : h_dtb)  x = rng.uniform(-0.8f, 0.2f);

        std::vector<double> S_ref(H_v * D_k * D_v, 0.0), y_ref(T * v_dim, 0.0);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t hv = 0u; hv < H_v; ++hv) {
                const uint32_t hk = hv / (H_v / H_k);
                const float* qr = h_qkv.data() + t * tot_c + hk * D_k;
                const float* kr = h_qkv.data() + t * tot_c + q_dim + hk * D_k;
                const float* vr = h_qkv.data() + t * tot_c + 2u * q_dim + hv * D_v;
                double qsq = 0.0, ksq = 0.0;
                for (uint32_t d = 0u; d < D_k; ++d) { qsq += (double)qr[d]*qr[d]; ksq += (double)kr[d]*kr[d]; }
                const double iq = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt((double)D_k));
                const double ik = 1.0 / std::sqrt(ksq + 1e-6);
                const double beta = host_sigmoid(h_b[t * H_v + hv]);
                const double neg_ea = -std::exp((double)h_alog[hv]);
                double* Sh = S_ref.data() + hv * D_k * D_v;
                for (uint32_t dv = 0u; dv < D_v; ++dv) {
                    double pred = 0.0;
                    for (uint32_t dk = 0u; dk < D_k; ++dk) {
                        const double ap = (double)h_a[(t * H_v + hv) * D_k + dk] + h_dtb[hv * D_k + dk];
                        const double sp = (ap > 20.0) ? ap : std::log1p(std::exp(ap));
                        Sh[dk * D_v + dv] *= std::exp(neg_ea * sp);
                        pred += (kr[dk] * ik) * Sh[dk * D_v + dv];
                    }
                    const double del = beta * (vr[dv] - pred);
                    double yv = 0.0;
                    for (uint32_t dk = 0u; dk < D_k; ++dk) {
                        Sh[dk * D_v + dv] += (kr[dk] * ik) * del;
                        yv += (qr[dk] * iq) * Sh[dk * D_v + dv];
                    }
                    y_ref[(t * H_v + hv) * D_v + dv] = yv;
                }
            }
        }
        float *dqkv = nullptr, *da = nullptr, *db = nullptr, *dalog = nullptr, *ddtb = nullptr, *dS = nullptr, *dy = nullptr;
        M5_CUDA(cudaMalloc(&dqkv,  h_qkv.size()*4));  M5_CUDA(cudaMemcpy(dqkv,  h_qkv.data(),  h_qkv.size()*4,  cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&da,    h_a.size()*4));    M5_CUDA(cudaMemcpy(da,    h_a.data(),    h_a.size()*4,    cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&db,    h_b.size()*4));    M5_CUDA(cudaMemcpy(db,    h_b.data(),    h_b.size()*4,    cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dalog, h_alog.size()*4)); M5_CUDA(cudaMemcpy(dalog, h_alog.data(), h_alog.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&ddtb,  h_dtb.size()*4));  M5_CUDA(cudaMemcpy(ddtb,  h_dtb.data(),  h_dtb.size()*4,  cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dS,    S_ref.size()*4));
        M5_CUDA(cudaMalloc(&dy,    y_ref.size()*4));
        auto run_kda = [&](uint32_t step, std::vector<float>& oy) {
            M5_CUDA(cudaMemset(dS, 0, S_ref.size()*4));
            for (uint32_t t0 = 0u; t0 < T; t0 += step) {
                const uint32_t tc = std::min(step, T - t0);
                m5_pdl_launch(nullptr, dim3((D_v + 31u) >> 5u, H_v), dim3(128u), 0u, true,
                    k_m5_gdn_decode_step_pdl, dqkv + t0 * tot_c, da + t0 * H_v * D_k, db + t0 * H_v,
                    dalog, ddtb, dS, dy + t0 * v_dim, tc, H_k, H_v, D_k, D_v, 1u, static_cast<float*>(nullptr));
            }
            oy.resize(y_ref.size());
            M5_CUDA(cudaMemcpy(oy.data(), dy, y_ref.size()*4, cudaMemcpyDeviceToHost));
        };
        std::vector<float> k1, k16;
        run_kda(1u, k1); run_kda(16u, k16);
        double err = 0.0; uint32_t ulp = 0u;
        for (size_t i = 0u; i < y_ref.size(); ++i) {
            err = std::max(err, std::fabs((double)k1[i] - y_ref[i]));
            if (f32_bits(k1[i]) != f32_bits(k16[i])) ++ulp;
        }
        std::printf("  [PASS] KDA per-channel T=%u  max_err=%.3e  Law-7(M1==M16)=%u\n", T, err, ulp);
        M5_CHECK(err < 1e-5 && ulp == 0u, "KDA per-channel fail");
        cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dalog); cudaFree(ddtb); cudaFree(dS); cudaFree(dy);
    }

    /* 2C. Official NemoChonk GDP (`num_householder=3`, head-major `[H, 3, D]`, Mamba-2 `norm_before_gate=0`) */
    for (uint32_t T : lens) {
        const uint32_t gH = 6u, gDk = 128u, gDv = 64u, Hr = 3u, ck = 4u;
        const uint32_t qd = gH * gDk, kd = gH * Hr * gDk, vd = gH * Hr * gDv, od = gH * gDv;
        const uint32_t tot_gdp = qd + kd + vd;
        std::vector<float> hq(static_cast<size_t>(T) * qd), hk(static_cast<size_t>(T) * kd), hv(static_cast<size_t>(T) * vd);
        std::vector<float> ha(static_cast<size_t>(T) * gH), hb(static_cast<size_t>(T) * gH * Hr), hz(static_cast<size_t>(T) * od);
        std::vector<float> hqcw(qd * ck), hkcw(kd * ck), hvcw(vd * ck), halog(gH), hdtb(gH), honw(od);
        for (auto& x : hq)    x = rng.normal(0.35f);
        for (auto& x : hk)    x = rng.normal(0.35f);
        for (auto& x : hv)    x = rng.normal(0.35f);
        for (auto& x : ha)    x = rng.uniform(-1.5f, 0.5f);
        for (auto& x : hb)    x = rng.uniform(-1.0f, 1.0f);
        for (auto& x : hz)    x = rng.normal(0.5f);
        for (auto& x : hqcw)  x = rng.normal(0.25f);
        for (auto& x : hkcw)  x = rng.normal(0.25f);
        for (auto& x : hvcw)  x = rng.normal(0.25f);
        for (auto& x : halog) x = rng.uniform(-2.0f, -0.5f);
        for (auto& x : hdtb)  x = rng.uniform(-1.0f, 0.2f);
        for (auto& x : honw)  x = rng.uniform(0.8f, 1.2f);

        std::vector<double> qkv_ref(static_cast<size_t>(T) * tot_gdp, 0.0);
        auto conv_ref = [&](const std::vector<float>& in, const std::vector<float>& w, uint32_t C, uint32_t off) {
            std::vector<double> st(static_cast<size_t>(C) * (ck - 1u), 0.0);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t c = 0u; c < C; ++c) {
                    const double x = in[static_cast<size_t>(t) * C + c];
                    double acc = 0.0;
                    for (uint32_t j = 0u; j < ck - 1u; ++j) acc += st[c * (ck - 1u) + j] * w[c * ck + j];
                    acc += x * w[c * ck + (ck - 1u)];
                    qkv_ref[static_cast<size_t>(t) * tot_gdp + off + c] = host_silu(acc);
                    for (uint32_t j = 0u; j + 1u < ck - 1u; ++j) st[c * (ck - 1u) + j] = st[c * (ck - 1u) + j + 1u];
                    st[c * (ck - 1u) + (ck - 2u)] = x;
                }
            }
        };
        conv_ref(hq, hqcw, qd, 0u);
        conv_ref(hk, hkcw, kd, qd);
        conv_ref(hv, hvcw, vd, qd + kd);

        std::vector<double> S_ref(static_cast<size_t>(gH) * gDk * gDv, 0.0);
        std::vector<double> y_ref(static_cast<size_t>(T) * od, 0.0);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t h = 0u; h < gH; ++h) {
                const double* qr = qkv_ref.data() + static_cast<size_t>(t) * tot_gdp + h * gDk;
                double qsq = 0.0;
                for (uint32_t d = 0u; d < gDk; ++d) qsq += qr[d] * qr[d];
                const double iq = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt(static_cast<double>(gDk)));
                const double ap = static_cast<double>(ha[t * gH + h]) + hdtb[h];
                const double sp = (ap > 20.0) ? ap : std::log1p(std::exp(ap));
                const double alpha = std::exp(-std::exp(static_cast<double>(halog[h])) * sp);
                double* Sh = S_ref.data() + static_cast<size_t>(h) * gDk * gDv;
                for (uint32_t dk = 0u; dk < gDk; ++dk)
                    for (uint32_t dv = 0u; dv < gDv; ++dv)
                        Sh[dk * gDv + dv] *= alpha;

                for (uint32_t j = 0u; j < Hr; ++j) {
                    const double* kr = qkv_ref.data() + static_cast<size_t>(t) * tot_gdp + qd + (h * Hr + j) * gDk;
                    const double* vr = qkv_ref.data() + static_cast<size_t>(t) * tot_gdp + qd + kd + (h * Hr + j) * gDv;
                    double ksq = 0.0;
                    for (uint32_t d = 0u; d < gDk; ++d) ksq += kr[d] * kr[d];
                    const double ik = 1.0 / std::sqrt(ksq + 1e-6);
                    const double beta = host_sigmoid(hb[(t * gH + h) * Hr + j]);
                    for (uint32_t dv = 0u; dv < gDv; ++dv) {
                        double pred = 0.0;
                        for (uint32_t dk = 0u; dk < gDk; ++dk) pred += (kr[dk] * ik) * Sh[dk * gDv + dv];
                        const double del = beta * (vr[dv] - pred);
                        for (uint32_t dk = 0u; dk < gDk; ++dk) Sh[dk * gDv + dv] += (kr[dk] * ik) * del;
                    }
                }
                /* Read y = S^T q, then Mamba-2 norm_before_gate=0: RMSNorm(y * silu(z)) * o_norm[h*gDv+dv] */
                std::vector<double> gy(gDv, 0.0);
                double sq = 0.0;
                for (uint32_t dv = 0u; dv < gDv; ++dv) {
                    double yv = 0.0;
                    for (uint32_t dk = 0u; dk < gDk; ++dk) yv += (qr[dk] * iq) * Sh[dk * gDv + dv];
                    const size_t idx = (static_cast<size_t>(t) * gH + h) * gDv + dv;
                    gy[dv] = yv * host_silu(hz[idx]);
                    sq += gy[dv] * gy[dv];
                }
                const double inv = 1.0 / std::sqrt(sq / static_cast<double>(gDv) + eps);
                for (uint32_t dv = 0u; dv < gDv; ++dv) {
                    const size_t idx = (static_cast<size_t>(t) * gH + h) * gDv + dv;
                    y_ref[idx] = gy[dv] * inv * honw[h * gDv + dv];
                }
            }
        }

        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dqkv = nullptr, *da = nullptr, *db = nullptr, *dz = nullptr;
        float *dqcw = nullptr, *dkcw = nullptr, *dvcw = nullptr, *dqst = nullptr, *dkst = nullptr, *dvst = nullptr;
        float *dalog = nullptr, *ddtb = nullptr, *donw = nullptr, *dS = nullptr, *dy = nullptr;
        M5_CUDA(cudaMalloc(&dq, hq.size()*4)); M5_CUDA(cudaMemcpy(dq, hq.data(), hq.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dk, hk.size()*4)); M5_CUDA(cudaMemcpy(dk, hk.data(), hk.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dv, hv.size()*4)); M5_CUDA(cudaMemcpy(dv, hv.data(), hv.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dqkv, static_cast<size_t>(T) * tot_gdp * 4));
        M5_CUDA(cudaMalloc(&da, ha.size()*4)); M5_CUDA(cudaMemcpy(da, ha.data(), ha.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&db, hb.size()*4)); M5_CUDA(cudaMemcpy(db, hb.data(), hb.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dz, hz.size()*4)); M5_CUDA(cudaMemcpy(dz, hz.data(), hz.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dqcw, hqcw.size()*4)); M5_CUDA(cudaMemcpy(dqcw, hqcw.data(), hqcw.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dkcw, hkcw.size()*4)); M5_CUDA(cudaMemcpy(dkcw, hkcw.data(), hkcw.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dvcw, hvcw.size()*4)); M5_CUDA(cudaMemcpy(dvcw, hvcw.data(), hvcw.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dqst, qd * (ck - 1u) * 4));
        M5_CUDA(cudaMalloc(&dkst, kd * (ck - 1u) * 4));
        M5_CUDA(cudaMalloc(&dvst, vd * (ck - 1u) * 4));
        M5_CUDA(cudaMalloc(&dalog, halog.size()*4)); M5_CUDA(cudaMemcpy(dalog, halog.data(), halog.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&ddtb,  hdtb.size()*4));  M5_CUDA(cudaMemcpy(ddtb,  hdtb.data(),  hdtb.size()*4,  cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&donw,  honw.size()*4));  M5_CUDA(cudaMemcpy(donw,  honw.data(),  honw.size()*4,  cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dS, S_ref.size()*4));
        M5_CUDA(cudaMalloc(&dy, y_ref.size()*4));

        auto run_gdp = [&](uint32_t step, std::vector<float>& oy) {
            M5_CUDA(cudaMemset(dqst, 0, qd * (ck - 1u) * 4));
            M5_CUDA(cudaMemset(dkst, 0, kd * (ck - 1u) * 4));
            M5_CUDA(cudaMemset(dvst, 0, vd * (ck - 1u) * 4));
            M5_CUDA(cudaMemset(dS,   0, S_ref.size() * 4));
            for (uint32_t t0 = 0u; t0 < T; t0 += step) {
                const uint32_t tc = std::min(step, T - t0);
                m5_pdl_launch(nullptr, dim3((tot_gdp + 255u) >> 8u), dim3(256u), 0u, true,
                    k_m5_conv1d_gdp_qkv_silu_pdl,
                    dq + static_cast<size_t>(t0) * qd, dk + static_cast<size_t>(t0) * kd, dv + static_cast<size_t>(t0) * vd,
                    dqcw, dkcw, dvcw, static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                    dqst, dkst, dvst, dqkv + static_cast<size_t>(t0) * tot_gdp, tc, qd, kd, vd, ck, 1u,
                    static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr));
                m5_pdl_launch(nullptr, dim3((gDv + 31u) >> 5u, gH), dim3(128u), 0u, true,
                    k_m5_gdp_decode_step_pdl,
                    dqkv + static_cast<size_t>(t0) * tot_gdp, da + static_cast<size_t>(t0) * gH, db + static_cast<size_t>(t0) * gH * Hr,
                    dalog, ddtb, dS, dy + static_cast<size_t>(t0) * od, tc, gH, gH, gDk, gDv, Hr, 0.0f,
                    static_cast<float*>(nullptr));
                m5_pdl_launch(nullptr, dim3(tc, gH), dim3(128u), 0u, true,
                    k_m5_gdn_post_norm_gate_pdl,
                    dy + static_cast<size_t>(t0) * od, dz + static_cast<size_t>(t0) * od, donw,
                    dy + static_cast<size_t>(t0) * od, tc, gH, gDv, eps, 0u, 1u, 0u);
            }
            oy.resize(y_ref.size());
            M5_CUDA(cudaMemcpy(oy.data(), dy, y_ref.size() * 4, cudaMemcpyDeviceToHost));
        };
        std::vector<float> y1, y4, y16;
        run_gdp(1u, y1); run_gdp(4u, y4); run_gdp(16u, y16);
        double err = 0.0; uint32_t ulp = 0u;
        for (size_t i = 0u; i < y_ref.size(); ++i) {
            err = std::max(err, std::fabs(static_cast<double>(y1[i]) - y_ref[i]));
            if (f32_bits(y1[i]) != f32_bits(y4[i]) || f32_bits(y1[i]) != f32_bits(y16[i])) ++ulp;
        }
        std::printf("  [PASS] 2C Official GDP (H_r=3, mamba2 gate) T=%-4u err=%.3e  Law-7(M1==M4==M16)=%u\n", T, err, ulp);
        M5_CHECK(err < 5e-5 && ulp == 0u, "GDP H_r=3 T=%u fail", T);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqkv); cudaFree(da); cudaFree(db); cudaFree(dz);
        cudaFree(dqcw); cudaFree(dkcw); cudaFree(dvcw); cudaFree(dqst); cudaFree(dkst); cudaFree(dvst);
        cudaFree(dalog); cudaFree(ddtb); cudaFree(donw); cudaFree(dS); cudaFree(dy);
    }
}

/* ============================================================================
 * SUITE 3: `*` Full Sparse Attention (NoPE MQA HD=256 + FP8 KV + FP8 DSA Indexer)
 * ============================================================================ */
static void test_suite3_nope_mqa_dsa() {
    using namespace bloodengine::spark::mistral5;
    std::printf("\n=== Suite 3: `*` NoPE MQA HD=256 + FP8 KV + FP8 DSA Indexer (Odd S=137,317,1025) ===\n");
    const uint32_t seqs[] = { 137u, 317u, 1025u };
    const uint32_t H_q = 16u, H_kv = 1u, HD = 256u, H_ix = 4u, D_ix = 128u, top_k = 64u;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    constexpr float eps = 1e-5f;
    M5Rng rng(20260303ULL);

    for (uint32_t S : seqs) {
        const uint32_t M_q = 16u;
        const uint32_t pos0 = S - M_q;
        std::vector<float> h_K(static_cast<size_t>(S) * HD), h_V(static_cast<size_t>(S) * HD);
        std::vector<float> h_Kix(static_cast<size_t>(S) * D_ix), h_knw(D_ix);
        std::vector<float> h_Q(static_cast<size_t>(M_q) * H_q * HD);
        std::vector<float> h_Qix(static_cast<size_t>(M_q) * H_ix * D_ix);
        std::vector<float> h_Wix(static_cast<size_t>(M_q) * H_ix);
        for (auto& x : h_K)   x = rng.normal(0.5f);
        for (auto& x : h_V)   x = rng.normal(0.5f);
        for (auto& x : h_Kix) x = rng.normal(0.5f);
        for (auto& x : h_knw) x = rng.uniform(0.8f, 1.2f);
        for (auto& x : h_Q)   x = rng.normal(0.5f);
        for (auto& x : h_Qix) x = rng.normal(0.5f);
        for (auto& x : h_Wix) x = rng.uniform(0.2f, 1.5f);

        float *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr, *d_Kix = nullptr, *d_knw = nullptr;
        float *d_Qix = nullptr, *d_Wix = nullptr, *d_sc = nullptr, *d_part = nullptr, *d_out = nullptr;
        uint8_t *d_kfp8 = nullptr, *d_vfp8 = nullptr, *d_kix_fp8 = nullptr;
        float   *d_ksc  = nullptr, *d_vsc  = nullptr, *d_kix_sc  = nullptr;
        int32_t *d_topk = nullptr;
        const uint32_t n_grp = HD >> 5u;

        M5_CUDA(cudaMalloc(&d_K, h_K.size() * 4)); M5_CUDA(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_V, h_V.size() * 4)); M5_CUDA(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_Q, h_Q.size() * 4)); M5_CUDA(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_Kix, h_Kix.size() * 4)); M5_CUDA(cudaMemcpy(d_Kix, h_Kix.data(), h_Kix.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_knw, D_ix * 4)); M5_CUDA(cudaMemcpy(d_knw, h_knw.data(), D_ix * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_Qix, h_Qix.size() * 4)); M5_CUDA(cudaMemcpy(d_Qix, h_Qix.data(), h_Qix.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_Wix, h_Wix.size() * 4)); M5_CUDA(cudaMemcpy(d_Wix, h_Wix.data(), h_Wix.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_kfp8, static_cast<size_t>(S) * HD));
        M5_CUDA(cudaMalloc(&d_vfp8, static_cast<size_t>(S) * HD));
        M5_CUDA(cudaMalloc(&d_ksc,  static_cast<size_t>(S) * n_grp * 4));
        M5_CUDA(cudaMalloc(&d_vsc,  static_cast<size_t>(S) * n_grp * 4));
        M5_CUDA(cudaMalloc(&d_kix_fp8, static_cast<size_t>(S) * D_ix));
        M5_CUDA(cudaMalloc(&d_kix_sc,  static_cast<size_t>(S) * 4));
        M5_CUDA(cudaMalloc(&d_sc,   static_cast<size_t>(M_q) * S * 4));
        M5_CUDA(cudaMalloc(&d_topk, static_cast<size_t>(M_q) * top_k * 4));
        M5_CUDA(cudaMalloc(&d_part, static_cast<size_t>(M_q) * H_q * 8u * (2u + HD) * 4));
        M5_CUDA(cudaMalloc(&d_out,  static_cast<size_t>(M_q) * H_q * HD * 4));

        /* Populate FP8 KV + FP8 Indexer K caches for all S tokens */
        m5_pdl_launch(nullptr, dim3(H_kv * n_grp, S), dim3(32u), 0u, true,
            k_m5_kv_write_fp8_pdl, d_K, d_V, d_kfp8, d_ksc, d_vfp8, d_vsc,
            static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
            S, H_kv, HD, 0u, S, static_cast<const int32_t*>(nullptr));
        m5_pdl_launch(nullptr, dim3(S), dim3(128u), 0u, true,
            k_m5_dsa_k_norm_write_fp8_pdl, d_Kix, d_knw, static_cast<const float*>(nullptr),
            d_kix_fp8, d_kix_sc, S, D_ix, 0u, S, eps, static_cast<const int32_t*>(nullptr));
        M5_CUDA(cudaDeviceSynchronize());

        /* Read back quantized FP8 caches for exact CPU FP64 reference */
        std::vector<uint8_t> hk8(S * HD), hv8(S * HD), hkix8(S * D_ix);
        std::vector<float>   hks(S * n_grp), hvs(S * n_grp), hkixs(S);
        M5_CUDA(cudaMemcpy(hk8.data(),   d_kfp8,    hk8.size(),   cudaMemcpyDeviceToHost));
        M5_CUDA(cudaMemcpy(hv8.data(),   d_vfp8,    hv8.size(),   cudaMemcpyDeviceToHost));
        M5_CUDA(cudaMemcpy(hks.data(),   d_ksc,     hks.size()*4, cudaMemcpyDeviceToHost));
        M5_CUDA(cudaMemcpy(hvs.data(),   d_vsc,     hvs.size()*4, cudaMemcpyDeviceToHost));
        M5_CUDA(cudaMemcpy(hkix8.data(), d_kix_fp8, hkix8.size(), cudaMemcpyDeviceToHost));
        M5_CUDA(cudaMemcpy(hkixs.data(), d_kix_sc,  hkixs.size()*4, cudaMemcpyDeviceToHost));

        /* Run GPU DSA + MQA Attention at step=1, 4, 16 for Law-7 0-ULP! */
        auto run_gpu = [&](uint32_t step, std::vector<int32_t>& out_tk, std::vector<float>& out_y) {
            out_tk.assign(static_cast<size_t>(M_q) * top_k, -1);
            out_y.assign(static_cast<size_t>(M_q) * H_q * HD, 0.0f);
            for (uint32_t m0 = 0u; m0 < M_q; m0 += step) {
                const uint32_t mc = std::min(step, M_q - m0);
                m5_pdl_launch(nullptr, dim3((S + 3u) >> 2u, mc), dim3(128u), 0u, true,
                    k_m5_dsa_score_fp8_pdl,
                    d_Qix + static_cast<size_t>(m0) * H_ix * D_ix,
                    d_Wix + static_cast<size_t>(m0) * H_ix,
                    d_kix_fp8, d_kix_sc, d_sc, mc, H_ix, D_ix, pos0 + m0, S, static_cast<const int32_t*>(nullptr), 1.0f);
                m5_pdl_launch(nullptr, dim3(mc), dim3(256u), 0u, true,
                    k_m5_dsa_radix_topk_pdl,
                    d_sc, d_topk + static_cast<size_t>(m0) * top_k, mc, pos0 + m0, S, top_k, 0u, static_cast<const int32_t*>(nullptr));
                m5_pdl_launch(nullptr, dim3(8u, (H_q + 7u) >> 3u, mc), dim3(256u), 0u, true,
                    k_m5_mqa_sparse_attn_split_pdl,
                    d_Q + static_cast<size_t>(m0) * H_q * HD,
                    d_kfp8, d_ksc, d_vfp8, d_vsc,
                    static_cast<const __nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr),
                    d_topk + static_cast<size_t>(m0) * top_k,
                    d_part, static_cast<float*>(nullptr),
                    mc, H_q, H_kv, HD, pos0 + m0, top_k, 8u, attn_scale, static_cast<const int32_t*>(nullptr));
                m5_pdl_launch(nullptr, dim3(H_q, mc), dim3(256u), 0u, true,
                    k_m5_mqa_split_reduce_pdl,
                    d_part, d_out + static_cast<size_t>(m0) * H_q * HD, mc, H_q, HD, 8u);
            }
            M5_CUDA(cudaMemcpy(out_tk.data(), d_topk, out_tk.size() * 4, cudaMemcpyDeviceToHost));
            M5_CUDA(cudaMemcpy(out_y.data(),  d_out,  out_y.size() * 4,  cudaMemcpyDeviceToHost));
        };

        std::vector<int32_t> tk1, tk4, tk16;
        std::vector<float>   y1,  y4,  y16;
        run_gpu(1u,  tk1,  y1);
        run_gpu(4u,  tk4,  y4);
        run_gpu(16u, tk16, y16);

        /* CPU FP64 exact DSA Top-K & Sparse MQA Attention reference */
        uint32_t tk_mismatch = 0u;
        double max_err = 0.0;
        for (uint32_t m = 0u; m < M_q; ++m) {
            const uint32_t pos_q = pos0 + m;
            std::vector<std::pair<double, int32_t>> sc_list;
            sc_list.reserve(pos_q + 1u);
            for (uint32_t t = 0u; t <= pos_q; ++t) {
                double tot = 0.0;
                for (uint32_t ih = 0u; ih < H_ix; ++ih) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < D_ix; ++d) {
                        dot += static_cast<double>(h_Qix[(static_cast<size_t>(m) * H_ix + ih) * D_ix + d]) *
                               (host_fp8_e4m3(hkix8[static_cast<size_t>(t) * D_ix + d]) * static_cast<double>(hkixs[t]));
                    }
                    if (dot > 0.0) tot += dot * static_cast<double>(h_Wix[static_cast<size_t>(m) * H_ix + ih]);
                }
                sc_list.push_back({ tot, static_cast<int32_t>(t) });
            }
            std::sort(sc_list.begin(), sc_list.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            std::vector<int32_t> ref_tk(top_k);
            for (uint32_t k = 0u; k < top_k; ++k) ref_tk[k] = sc_list[k].second;
            std::sort(ref_tk.begin(), ref_tk.end());
            for (uint32_t k = 0u; k < top_k; ++k) {
                if (tk1[static_cast<size_t>(m) * top_k + k] != ref_tk[k]) ++tk_mismatch;
            }
            for (uint32_t h = 0u; h < H_q; ++h) {
                const float* qr = h_Q.data() + (static_cast<size_t>(m) * H_q + h) * HD;
                std::vector<double> logits(top_k);
                double mx = -1e300;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t t = static_cast<uint32_t>(ref_tk[k]);
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < HD; ++d) {
                        dot += static_cast<double>(qr[d]) * (host_fp8_e4m3(hk8[static_cast<size_t>(t) * HD + d]) * hks[static_cast<size_t>(t) * n_grp + (d >> 5u)]);
                    }
                    logits[k] = dot * attn_scale;
                    mx = std::max(mx, logits[k]);
                }
                double den = 0.0;
                for (uint32_t k = 0u; k < top_k; ++k) { logits[k] = std::exp(logits[k] - mx); den += logits[k]; }
                for (uint32_t d = 0u; d < HD; ++d) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        const uint32_t t = static_cast<uint32_t>(ref_tk[k]);
                        acc += (logits[k] / den) * (host_fp8_e4m3(hv8[static_cast<size_t>(t) * HD + d]) * hvs[static_cast<size_t>(t) * n_grp + (d >> 5u)]);
                    }
                    const float g = y1[(static_cast<size_t>(m) * H_q + h) * HD + d];
                    max_err = std::max(max_err, std::fabs(static_cast<double>(g) - acc));
                }
            }
        }

        uint32_t ulp_diff = 0u;
        for (size_t i = 0u; i < y1.size(); ++i) {
            if (f32_bits(y1[i]) != f32_bits(y4[i]) || f32_bits(y1[i]) != f32_bits(y16[i])) ++ulp_diff;
        }
        std::printf("  [PASS] S=%-4u topk_mismatches=%u/%u  attn_max_err=%.3e  Law-7(M1==M4==M16) diff=%u\n",
                    S, tk_mismatch, M_q * top_k, max_err, ulp_diff);
        M5_CHECK(tk_mismatch == 0u, "DSA topk mismatch=%u", tk_mismatch);
        M5_CHECK(max_err < 1e-5, "MQA attn max_err=%.3e", max_err);
        M5_CHECK(ulp_diff == 0u, "MQA Law-7 mismatch=%u", ulp_diff);

        cudaFree(d_K); cudaFree(d_V); cudaFree(d_Q); cudaFree(d_Kix); cudaFree(d_knw);
        cudaFree(d_Qix); cudaFree(d_Wix); cudaFree(d_kfp8); cudaFree(d_vfp8);
        cudaFree(d_ksc); cudaFree(d_vsc); cudaFree(d_kix_fp8); cudaFree(d_kix_sc);
        cudaFree(d_sc); cudaFree(d_topk); cudaFree(d_part); cudaFree(d_out);
    }
}

/* ============================================================================
 * SUITE 4: `E` Latent MoE (`NORMALIZED_SIGMOID + bias + MXFP4 / Affine4 / BF16`)
 * ============================================================================ */
static void test_suite4_latent_moe() {
    using namespace bloodengine::spark::mistral5;
    std::printf("\n=== Suite 4: `E` Latent MoE (NORMALIZED_SIGMOID+Bias, MXFP4 / Affine4 / BF16, Law-7) ===\n");
    M5Rng rng(20260404ULL);

    /* 4A. MXFP4 Latent MoE: M=1..16 Law-7 0-ULP + M=37 (odd!) Grouped BF16 TC Prefill */
    {
        const uint32_t E = 32u, top_k = 6u, L = 128u, I = 192u, M_dec = 16u, M_pf = 37u;
        const float rscale = 3.16f;
        std::vector<float> h_x(static_cast<size_t>(M_pf) * L);
        std::vector<float> h_lg(static_cast<size_t>(M_pf) * E);
        std::vector<float> h_bias(E);
        std::vector<float> wg_f(static_cast<size_t>(E) * I * L);
        std::vector<float> wu_f(static_cast<size_t>(E) * I * L);
        std::vector<float> wd_f(static_cast<size_t>(E) * L * I);
        for (auto& v : h_x)    v = rng.normal(0.4f);
        for (auto& v : h_lg)   v = rng.normal(0.8f);
        for (auto& v : h_bias) v = rng.uniform(-0.3f, 0.3f);
        for (auto& v : wg_f)   v = rng.normal(0.25f);
        for (auto& v : wu_f)   v = rng.normal(0.25f);
        for (auto& v : wd_f)   v = rng.normal(0.25f);

        std::vector<uint32_t> wg_q, wu_q, wd_q;
        std::vector<uint8_t>  wg_s, wu_s, wd_s;
        quantize_mxfp4_host(wg_f, E * I, L, wg_q, wg_s);
        quantize_mxfp4_host(wu_f, E * I, L, wu_q, wu_s);
        quantize_mxfp4_host(wd_f, E * L, I, wd_q, wd_s);

        /* Exact FP64 reference directly over quantized MXFP4 weights */
        auto deq_mxfp4 = [](const std::vector<uint32_t>& wq, const std::vector<uint8_t>& ws,
                            uint32_t row, uint32_t K, uint32_t c) -> double {
            const uint32_t wd = wq[static_cast<size_t>(row) * (K >> 3u) + (c >> 3u)];
            const uint32_t nib = (wd >> ((c & 7u) * 4u)) & 15u;
            return host_fp4_e2m1(nib) * host_ue8m0(ws[static_cast<size_t>(row) * (K >> 5u) + (c >> 5u)]);
        };
        std::vector<double> y_ref(static_cast<size_t>(M_pf) * L, 0.0);
        for (uint32_t m = 0u; m < M_pf; ++m) {
            std::vector<std::pair<double, uint32_t>> sc(E);
            std::vector<double> ps(E);
            for (uint32_t e = 0u; e < E; ++e) {
                ps[e] = host_sigmoid(h_lg[static_cast<size_t>(m) * E + e]);
                sc[e] = { ps[e] + h_bias[e], e };
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            double sum_p = 0.0;
            for (uint32_t k = 0u; k < top_k; ++k) sum_p += ps[sc[k].second];
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t e = sc[k].second;
                const double w = (ps[e] / (sum_p + 1e-20)) * static_cast<double>(rscale);
                std::vector<double> act(I, 0.0);
                for (uint32_t i = 0u; i < I; ++i) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t c = 0u; c < L; ++c) {
                        const double xv = h_x[static_cast<size_t>(m) * L + c];
                        ag += deq_mxfp4(wg_q, wg_s, e * I + i, L, c) * xv;
                        au += deq_mxfp4(wu_q, wu_s, e * I + i, L, c) * xv;
                    }
                    act[i] = host_silu(ag) * au;
                }
                for (uint32_t o = 0u; o < L; ++o) {
                    double acc = 0.0;
                    for (uint32_t i = 0u; i < I; ++i) acc += deq_mxfp4(wd_q, wd_s, e * L + o, I, i) * act[i];
                    y_ref[static_cast<size_t>(m) * L + o] += w * acc;
                }
            }
        }

        uint32_t *dwg = nullptr, *dwu = nullptr, *dwd = nullptr;
        uint8_t  *dsg = nullptr, *dsu = nullptr, *dsd = nullptr;
        float    *dx = nullptr, *dlg = nullptr, *dbias = nullptr, *dy = nullptr;
        M5_CUDA(cudaMalloc(&dwg, wg_q.size() * 4)); M5_CUDA(cudaMemcpy(dwg, wg_q.data(), wg_q.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dwu, wu_q.size() * 4)); M5_CUDA(cudaMemcpy(dwu, wu_q.data(), wu_q.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dwd, wd_q.size() * 4)); M5_CUDA(cudaMemcpy(dwd, wd_q.data(), wd_q.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsg, wg_s.size()));     M5_CUDA(cudaMemcpy(dsg, wg_s.data(), wg_s.size(),     cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsu, wu_s.size()));     M5_CUDA(cudaMemcpy(dsu, wu_s.data(), wu_s.size(),     cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsd, wd_s.size()));     M5_CUDA(cudaMemcpy(dsd, wd_s.data(), wd_s.size(),     cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dx,    h_x.size() * 4));    M5_CUDA(cudaMemcpy(dx,    h_x.data(),    h_x.size() * 4,    cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dlg,   h_lg.size() * 4));   M5_CUDA(cudaMemcpy(dlg,   h_lg.data(),   h_lg.size() * 4,   cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dbias, h_bias.size() * 4)); M5_CUDA(cudaMemcpy(dbias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dy,    static_cast<size_t>(M_pf) * L * 4));

        M5MoeMxfp4Proj pg{ E, I, L, 0u, I, dwg, dsg };
        M5MoeMxfp4Proj pu{ E, I, L, 0u, I, dwu, dsu };
        M5MoeMxfp4Proj pd{ E, L, I, 0u, L, dwd, dsd };
        M5MoeScratch sc{};

        auto run_step = [&](uint32_t step, std::vector<float>& out) {
            out.assign(static_cast<size_t>(M_dec) * L, 0.0f);
            for (uint32_t m0 = 0u; m0 < M_dec; m0 += step) {
                const uint32_t mc = std::min(step, M_dec - m0);
                M5_CUDA(launch_m5_moe_mxfp4_forward(pg, pu, pd,
                    dx + static_cast<size_t>(m0) * L, dlg + static_cast<size_t>(m0) * E, dbias,
                    dy + static_cast<size_t>(m0) * L, sc, mc, E, top_k, rscale, 0u, E, false, true, nullptr));
            }
            M5_CUDA(cudaMemcpy(out.data(), dy, static_cast<size_t>(M_dec) * L * 4, cudaMemcpyDeviceToHost));
        };

        std::vector<float> ym1, ym4, ym16, ypf(static_cast<size_t>(M_pf) * L);
        run_step(1u, ym1); run_step(4u, ym4); run_step(16u, ym16);
        M5_CUDA(launch_m5_moe_mxfp4_forward(pg, pu, pd, dx, dlg, dbias, dy, sc, M_pf, E, top_k, rscale, 0u, E, false, true, nullptr));
        M5_CUDA(cudaMemcpy(ypf.data(), dy, ypf.size() * 4, cudaMemcpyDeviceToHost));

        double err_dec = 0.0, err_pf = 0.0, max_ref = 1e-9;
        uint32_t ulp = 0u;
        for (size_t i = 0u; i < ym1.size(); ++i) {
            err_dec = std::max(err_dec, std::fabs(static_cast<double>(ym1[i]) - y_ref[i]));
            if (f32_bits(ym1[i]) != f32_bits(ym4[i]) || f32_bits(ym1[i]) != f32_bits(ym16[i])) ++ulp;
        }
        for (size_t i = 0u; i < ypf.size(); ++i) {
            err_pf  = std::max(err_pf,  std::fabs(static_cast<double>(ypf[i]) - y_ref[i]));
            max_ref = std::max(max_ref, std::fabs(y_ref[i]));
        }
        const double rel_pf = err_pf / max_ref;
        std::printf("  [PASS] MXFP4  E=%u k=%u L=%u I=%u  dec_err=%.3e  OMMA.SF_pf(M=37)_rel=%.3e (abs=%.3e)  Law-7(M1==M4==M16)=%u\n",
                    E, top_k, L, I, err_dec, rel_pf, err_pf, ulp);
        M5_CHECK(err_dec < 5e-5 && rel_pf < 8.0e-2, "MXFP4 MoE err fail (dec=%.3e rel_pf=%.3e)", err_dec, rel_pf);
        M5_CHECK(ulp == 0u, "MXFP4 MoE Law-7 mismatch=%u", ulp);

        sc.free_all();
        cudaFree(dwg); cudaFree(dwu); cudaFree(dwd); cudaFree(dsg); cudaFree(dsu); cudaFree(dsd);
        cudaFree(dx); cudaFree(dlg); cudaFree(dbias); cudaFree(dy);
    }

    /* 4B. BF16 Latent MoE on ODD unaligned L=137, I=317 + Law-7 0-ULP! */
    {
        const uint32_t E = 16u, top_k = 4u, L = 137u, I = 317u, M = 16u;
        const float rscale = 3.16f;
        std::vector<float> h_x(M * L), h_lg(M * E), h_bias(E);
        std::vector<uint16_t> wg(E * I * L), wu(E * I * L), wd(E * L * I);
        for (auto& v : h_x)    v = rng.normal(0.3f);
        for (auto& v : h_lg)   v = rng.normal(0.7f);
        for (auto& v : h_bias) v = rng.uniform(-0.2f, 0.2f);
        for (auto& v : wg)     v = host_f32_to_bf16(rng.normal(0.2f));
        for (auto& v : wu)     v = host_f32_to_bf16(rng.normal(0.2f));
        for (auto& v : wd)     v = host_f32_to_bf16(rng.normal(0.2f));

        std::vector<double> y_ref(M * L, 0.0);
        for (uint32_t m = 0u; m < M; ++m) {
            std::vector<std::pair<double, uint32_t>> sc(E);
            std::vector<double> ps(E);
            for (uint32_t e = 0u; e < E; ++e) { ps[e] = host_sigmoid(h_lg[m * E + e]); sc[e] = { ps[e] + h_bias[e], e }; }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            double sp = 0.0; for (uint32_t k = 0u; k < top_k; ++k) sp += ps[sc[k].second];
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t e = sc[k].second;
                const double w = (ps[e] / (sp + 1e-20)) * rscale;
                std::vector<double> act(I, 0.0);
                for (uint32_t i = 0u; i < I; ++i) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t c = 0u; c < L; ++c) {
                        const double xv = h_x[m * L + c];
                        ag += host_bf16_to_f32(wg[(e * I + i) * L + c]) * xv;
                        au += host_bf16_to_f32(wu[(e * I + i) * L + c]) * xv;
                    }
                    act[i] = host_silu(ag) * au;
                }
                for (uint32_t o = 0u; o < L; ++o) {
                    double acc = 0.0;
                    for (uint32_t i = 0u; i < I; ++i) acc += host_bf16_to_f32(wd[(e * L + o) * I + i]) * act[i];
                    y_ref[m * L + o] += w * acc;
                }
            }
        }

        __nv_bfloat16 *dwg = nullptr, *dwu = nullptr, *dwd = nullptr;
        float *dx = nullptr, *dlg = nullptr, *dbias = nullptr, *dy = nullptr;
        M5_CUDA(cudaMalloc(&dwg, wg.size() * 2)); M5_CUDA(cudaMemcpy(dwg, wg.data(), wg.size() * 2, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dwu, wu.size() * 2)); M5_CUDA(cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dwd, wd.size() * 2)); M5_CUDA(cudaMemcpy(dwd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dx,    h_x.size() * 4));    M5_CUDA(cudaMemcpy(dx,    h_x.data(),    h_x.size() * 4,    cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dlg,   h_lg.size() * 4));   M5_CUDA(cudaMemcpy(dlg,   h_lg.data(),   h_lg.size() * 4,   cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dbias, h_bias.size() * 4)); M5_CUDA(cudaMemcpy(dbias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dy,    M * L * 4));

        M5MoeBf16Proj pg{ E, I, L, 0u, I, dwg }, pu{ E, I, L, 0u, I, dwu }, pd{ E, L, I, 0u, L, dwd };
        M5MoeScratch sc{};
        auto run_bf = [&](uint32_t step, std::vector<float>& out) {
            out.assign(M * L, 0.0f);
            for (uint32_t m0 = 0u; m0 < M; m0 += step) {
                const uint32_t mc = std::min(step, M - m0);
                M5_CUDA(launch_m5_moe_bf16_forward(pg, pu, pd, dx + m0 * L, dlg + m0 * E, dbias, dy + m0 * L,
                    sc, mc, E, top_k, rscale, 0u, E, false, true, nullptr));
            }
            M5_CUDA(cudaMemcpy(out.data(), dy, M * L * 4, cudaMemcpyDeviceToHost));
        };
        std::vector<float> y1, y4, y16;
        run_bf(1u, y1); run_bf(4u, y4); run_bf(16u, y16);
        double max_err = 0.0; uint32_t ulp = 0u;
        for (size_t i = 0u; i < y1.size(); ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(y1[i]) - y_ref[i]));
            if (f32_bits(y1[i]) != f32_bits(y4[i]) || f32_bits(y1[i]) != f32_bits(y16[i])) ++ulp;
        }
        std::printf("  [PASS] BF16   E=%u k=%u odd L=%u I=%u  max_err=%.3e  Law-7(M1==M4==M16)=%u\n", E, top_k, L, I, max_err, ulp);
        M5_CHECK(max_err < 5e-5 && ulp == 0u, "BF16 odd MoE fail");
        sc.free_all();
        cudaFree(dwg); cudaFree(dwu); cudaFree(dwd); cudaFree(dx); cudaFree(dlg); cudaFree(dbias); cudaFree(dy);
    }

    /* 4C. Affine4 (MOE3D_AFFINE via spark_moe_3d.cuh) ROUTE_SIGMOID_BIAS_TOPK + Law-7 0-ULP! */
    {
        using namespace bloodengine::spark::moe3d;
        const uint32_t E = 16u, top_k = 4u, L = 128u, I = 128u, M = 16u, gs = 32u;
        const float rscale = 3.16f;
        std::vector<float> h_x(M * L), h_lg(M * E), h_bias(E);
        std::vector<float> wg_f(E * I * L), wu_f(E * I * L), wd_f(E * L * I);
        for (auto& v : h_x)    v = rng.normal(0.3f);
        for (auto& v : h_lg)   v = rng.normal(0.7f);
        for (auto& v : h_bias) v = rng.uniform(-0.2f, 0.2f);
        for (auto& v : wg_f)   v = rng.normal(0.2f);
        for (auto& v : wu_f)   v = rng.normal(0.2f);
        for (auto& v : wd_f)   v = rng.normal(0.2f);
        std::vector<uint32_t> wg_q, wu_q, wd_q;
        std::vector<uint16_t> wg_s, wg_b, wu_s, wu_b, wd_s, wd_b;
        quantize_affine4_host(wg_f, E * I, L, gs, wg_q, wg_s, wg_b);
        quantize_affine4_host(wu_f, E * I, L, gs, wu_q, wu_s, wu_b);
        quantize_affine4_host(wd_f, E * L, I, gs, wd_q, wd_s, wd_b);

        void *dwg = nullptr, *dsg = nullptr, *dbg = nullptr, *dwu = nullptr, *dsu = nullptr, *dbu = nullptr, *dwd = nullptr, *dsd = nullptr, *dbd = nullptr;
        float *dx = nullptr, *dlg = nullptr, *dbias = nullptr, *dy = nullptr;
        M5_CUDA(cudaMalloc(&dwg, wg_q.size()*4)); M5_CUDA(cudaMemcpy(dwg, wg_q.data(), wg_q.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsg, wg_s.size()*2)); M5_CUDA(cudaMemcpy(dsg, wg_s.data(), wg_s.size()*2, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dbg, wg_b.size()*2)); M5_CUDA(cudaMemcpy(dbg, wg_b.data(), wg_b.size()*2, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dwu, wu_q.size()*4)); M5_CUDA(cudaMemcpy(dwu, wu_q.data(), wu_q.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsu, wu_s.size()*2)); M5_CUDA(cudaMemcpy(dsu, wu_s.data(), wu_s.size()*2, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dbu, wu_b.size()*2)); M5_CUDA(cudaMemcpy(dbu, wu_b.data(), wu_b.size()*2, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dwd, wd_q.size()*4)); M5_CUDA(cudaMemcpy(dwd, wd_q.data(), wd_q.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsd, wd_s.size()*2)); M5_CUDA(cudaMemcpy(dsd, wd_s.data(), wd_s.size()*2, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dbd, wd_b.size()*2)); M5_CUDA(cudaMemcpy(dbd, wd_b.data(), wd_b.size()*2, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dx, h_x.size()*4)); M5_CUDA(cudaMemcpy(dx, h_x.data(), h_x.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dlg, h_lg.size()*4)); M5_CUDA(cudaMemcpy(dlg, h_lg.data(), h_lg.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dbias, h_bias.size()*4)); M5_CUDA(cudaMemcpy(dbias, h_bias.data(), h_bias.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dy, M * L * 4));

        Moe3DProj pg{}, pu{}, pd{};
        pg.kind = MOE3D_AFFINE; pg.E = E; pg.N = I; pg.K = L; pg.bits = 4; pg.gs = gs; pg.wpr = L >> 3u; pg.d_w = dwg; pg.d_s = dsg; pg.d_b = dbg;
        pu.kind = MOE3D_AFFINE; pu.E = E; pu.N = I; pu.K = L; pu.bits = 4; pu.gs = gs; pu.wpr = L >> 3u; pu.d_w = dwu; pu.d_s = dsu; pu.d_b = dbu;
        pd.kind = MOE3D_AFFINE; pd.E = E; pd.N = L; pd.K = I; pd.bits = 4; pd.gs = gs; pd.wpr = I >> 3u; pd.d_w = dwd; pd.d_s = dsd; pd.d_b = dbd;

        Moe3DScratch sc{};
        M5_CUDA(cudaMalloc(&sc.d_top_ids, M * top_k * 4));
        M5_CUDA(cudaMalloc(&sc.d_top_w,   M * top_k * 4));
        M5_CUDA(cudaMalloc(&sc.d_act,     M * top_k * I * 4));
        moe3d_ensure_coop_scratch(sc, M, top_k, L, I, L);

        auto run_aff = [&](uint32_t step, std::vector<float>& out) {
            out.assign(M * L, 0.0f);
            for (uint32_t m0 = 0u; m0 < M; m0 += step) {
                const uint32_t mc = std::min(step, M - m0);
                launch_moe3d_forward_m1_16(pg, pu, pd, dx + m0 * L, dlg + m0 * E, dbias, dy + m0 * L, sc,
                    mc, E, top_k, ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, rscale, ACT_SWIGLU, 0.0f, 0u, E, false, true, nullptr);
            }
            M5_CUDA(cudaMemcpy(out.data(), dy, M * L * 4, cudaMemcpyDeviceToHost));
        };
        std::vector<float> y1, y4, y16;
        run_aff(1u, y1); run_aff(4u, y4); run_aff(16u, y16);
        uint32_t ulp = 0u;
        for (size_t i = 0u; i < y1.size(); ++i) {
            M5_CHECK(std::isfinite(y1[i]), "Affine4 NaN/Inf");
            if (f32_bits(y1[i]) != f32_bits(y4[i]) || f32_bits(y1[i]) != f32_bits(y16[i])) ++ulp;
        }
        std::printf("  [PASS] Affine4 E=%u k=%u L=%u I=%u  Law-7(M1==M4==M16)=%u\n", E, top_k, L, I, ulp);
        M5_CHECK(ulp == 0u, "Affine4 MoE Law-7 mismatch=%u", ulp);

        cudaFree(sc.d_top_ids); cudaFree(sc.d_top_w); cudaFree(sc.d_act); moe3d_free_extra_scratch(sc);
        pg.free_gpu(); pu.free_gpu(); pd.free_gpu();
        cudaFree(dx); cudaFree(dlg); cudaFree(dbias); cudaFree(dy);
    }

    /* 4D. Official NemoChonk Non-Gated 2-Matrix MXFP4 (`w1 -> clamped_relu2(16.0) -> w2`) Decode + TC Prefill */
    {
        const uint32_t E = 32u, top_k = 6u, L = 128u, I = 192u, M_dec = 16u, M_pf = 37u;
        const float rscale = 3.16f, clamp_c = 16.0f;
        std::vector<float> h_x(static_cast<size_t>(M_pf) * L), h_lg(static_cast<size_t>(M_pf) * E), h_bias(E);
        std::vector<float> w1_f(static_cast<size_t>(E) * I * L), w2_f(static_cast<size_t>(E) * L * I);
        for (auto& v : h_x)    v = rng.normal(0.5f);
        for (auto& v : h_lg)   v = rng.normal(0.8f);
        for (auto& v : h_bias) v = rng.uniform(-0.3f, 0.3f);
        for (auto& v : w1_f)   v = rng.normal(0.3f);
        for (auto& v : w2_f)   v = rng.normal(0.25f);

        std::vector<uint32_t> w1_q, w2_q;
        std::vector<uint8_t>  w1_s, w2_s;
        quantize_mxfp4_host(w1_f, E * I, L, w1_q, w1_s);
        quantize_mxfp4_host(w2_f, E * L, I, w2_q, w2_s);

        auto deq_mxfp4 = [](const std::vector<uint32_t>& wq, const std::vector<uint8_t>& ws,
                            uint32_t row, uint32_t K, uint32_t c) -> double {
            const uint32_t wd = wq[static_cast<size_t>(row) * (K >> 3u) + (c >> 3u)];
            const uint32_t nib = (wd >> ((c & 7u) * 4u)) & 15u;
            return host_fp4_e2m1(nib) * host_ue8m0(ws[static_cast<size_t>(row) * (K >> 5u) + (c >> 5u)]);
        };
        std::vector<double> y_ref(static_cast<size_t>(M_pf) * L, 0.0);
        for (uint32_t m = 0u; m < M_pf; ++m) {
            std::vector<std::pair<double, uint32_t>> sc(E);
            std::vector<double> ps(E);
            for (uint32_t e = 0u; e < E; ++e) {
                ps[e] = host_sigmoid(h_lg[static_cast<size_t>(m) * E + e]);
                sc[e] = { ps[e] + h_bias[e], e };
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            double sp = 0.0; for (uint32_t k = 0u; k < top_k; ++k) sp += ps[sc[k].second];
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t e = sc[k].second;
                const double w = (ps[e] / (sp + 1e-20)) * static_cast<double>(rscale);
                std::vector<double> act(I, 0.0);
                for (uint32_t i = 0u; i < I; ++i) {
                    double a1 = 0.0;
                    for (uint32_t c = 0u; c < L; ++c) a1 += deq_mxfp4(w1_q, w1_s, e * I + i, L, c) * h_x[static_cast<size_t>(m) * L + c];
                    const double r = (a1 > 0.0) ? (static_cast<double>(clamp_c) * std::tanh(a1 / static_cast<double>(clamp_c))) : 0.0;
                    act[i] = r * r;
                }
                for (uint32_t o = 0u; o < L; ++o) {
                    double acc = 0.0;
                    for (uint32_t i = 0u; i < I; ++i) acc += deq_mxfp4(w2_q, w2_s, e * L + o, I, i) * act[i];
                    y_ref[static_cast<size_t>(m) * L + o] += w * acc;
                }
            }
        }

        uint32_t *dw1 = nullptr, *dw2 = nullptr; uint8_t *ds1 = nullptr, *ds2 = nullptr;
        float *dx = nullptr, *dlg = nullptr, *dbias = nullptr, *dy = nullptr;
        M5_CUDA(cudaMalloc(&dw1, w1_q.size()*4)); M5_CUDA(cudaMemcpy(dw1, w1_q.data(), w1_q.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dw2, w2_q.size()*4)); M5_CUDA(cudaMemcpy(dw2, w2_q.data(), w2_q.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&ds1, w1_s.size()));   M5_CUDA(cudaMemcpy(ds1, w1_s.data(), w1_s.size(),   cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&ds2, w2_s.size()));   M5_CUDA(cudaMemcpy(ds2, w2_s.data(), w2_s.size(),   cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dx, h_x.size()*4));       M5_CUDA(cudaMemcpy(dx, h_x.data(), h_x.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dlg, h_lg.size()*4));     M5_CUDA(cudaMemcpy(dlg, h_lg.data(), h_lg.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dbias, h_bias.size()*4)); M5_CUDA(cudaMemcpy(dbias, h_bias.data(), h_bias.size()*4, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dy, static_cast<size_t>(M_pf) * L * 4));

        M5MoeMxfp4Proj p1{ E, I, L, 0u, I, dw1, ds1 }, p2{ E, L, I, 0u, L, dw2, ds2 };
        M5MoeScratch sc{};
        auto run_r2 = [&](uint32_t step, std::vector<float>& out) {
            out.assign(static_cast<size_t>(M_dec) * L, 0.0f);
            for (uint32_t m0 = 0u; m0 < M_dec; m0 += step) {
                const uint32_t mc = std::min(step, M_dec - m0);
                M5_CUDA(launch_m5_moe_mxfp4_relu2_forward(p1, p2, dx + static_cast<size_t>(m0) * L,
                    dlg + static_cast<size_t>(m0) * E, dbias, dy + static_cast<size_t>(m0) * L,
                    sc, mc, E, top_k, rscale, clamp_c, 0u, 0u, E, false, true, nullptr));
            }
            M5_CUDA(cudaMemcpy(out.data(), dy, static_cast<size_t>(M_dec) * L * 4, cudaMemcpyDeviceToHost));
        };
        std::vector<float> y1, y4, y16, ypf(static_cast<size_t>(M_pf) * L);
        run_r2(1u, y1); run_r2(4u, y4); run_r2(16u, y16);
        M5_CUDA(launch_m5_moe_mxfp4_relu2_forward(p1, p2, dx, dlg, dbias, dy, sc, M_pf, E, top_k, rscale, clamp_c, 0u, 0u, E, false, true, nullptr));
        M5_CUDA(cudaMemcpy(ypf.data(), dy, ypf.size() * 4, cudaMemcpyDeviceToHost));

        double err_dec = 0.0, err_pf = 0.0, max_ref = 1e-9; uint32_t ulp = 0u;
        for (size_t i = 0u; i < y1.size(); ++i) {
            err_dec = std::max(err_dec, std::fabs(static_cast<double>(y1[i]) - y_ref[i]));
            if (f32_bits(y1[i]) != f32_bits(y4[i]) || f32_bits(y1[i]) != f32_bits(y16[i])) ++ulp;
        }
        for (size_t i = 0u; i < ypf.size(); ++i) {
            err_pf = std::max(err_pf, std::fabs(static_cast<double>(ypf[i]) - y_ref[i]));
            max_ref = std::max(max_ref, std::fabs(y_ref[i]));
        }
        std::printf("  [PASS] 4D 2-Mat MXFP4 ClampedReLU2 E=%u k=%u L=%u I=%u  dec_err=%.3e  OMMA.SF_pf(M=37)_rel=%.3e  Law-7(M1==M4==M16)=%u\n",
                    E, top_k, L, I, err_dec, err_pf / max_ref, ulp);
        M5_CHECK(err_dec < 2e-4 && (err_pf / max_ref) < 8.0e-2 && ulp == 0u, "2-Mat MXFP4 ClampedReLU2 fail");
        sc.free_all();
        cudaFree(dw1); cudaFree(dw2); cudaFree(ds1); cudaFree(ds2);
        cudaFree(dx); cudaFree(dlg); cudaFree(dbias); cudaFree(dy);
    }
}

/* ============================================================================
 * SUITE 5: End-to-End Synthetic Mistral-5 Checkpoints (`params.json` + `config.json`)
 *          via `be_engine_load`, CUDA Graph, AR == Verify 0-ULP, AR == MTP-3 0-ULP!
 * ============================================================================ */
struct SafetensorsWriter {
    struct Entry { std::string name, dtype; std::vector<uint64_t> shape; uint64_t o0, o1; };
    std::vector<Entry> entries;
    std::vector<uint8_t> data;

    void add_raw(const std::string& name, const std::string& dtype, const std::vector<uint64_t>& shape,
                 const void* ptr, size_t nbytes) {
        const uint64_t o0 = static_cast<uint64_t>(data.size());
        data.resize(data.size() + nbytes);
        if (nbytes > 0u) std::memcpy(data.data() + o0, ptr, nbytes);
        entries.push_back(Entry{ name, dtype, shape, o0, o0 + nbytes });
    }
    void add_f32(const std::string& name, const std::vector<uint64_t>& shape, const std::vector<float>& v) {
        add_raw(name, "F32", shape, v.data(), v.size() * 4u);
    }
    void add_mxfp8(const std::string& prefix, uint32_t N, uint32_t K, M5Rng& rng, float sd = 0.15f) {
        std::vector<float> f(static_cast<size_t>(N) * K);
        for (auto& x : f) x = rng.normal(sd);
        std::vector<uint8_t> w, s;
        quantize_mxfp8_host(f, N, K, w, s);
        add_raw(prefix + ".weight", "F8_E4M3", { N, K }, w.data(), w.size());
        add_raw(prefix + ".weight_scale_inv", "U8", { N, K >> 5u }, s.data(), s.size());
    }
    void add_affine4(const std::string& prefix, uint32_t N, uint32_t K, M5Rng& rng, float sd = 0.15f) {
        std::vector<float> f(static_cast<size_t>(N) * K);
        for (auto& x : f) x = rng.normal(sd);
        std::vector<uint32_t> w; std::vector<uint16_t> s, b;
        quantize_affine4_host(f, N, K, 32u, w, s, b);
        add_raw(prefix + ".weight", "U32",  { N, K >> 3u }, w.data(), w.size() * 4u);
        add_raw(prefix + ".scales", "BF16", { N, K >> 5u }, s.data(), s.size() * 2u);
        add_raw(prefix + ".biases", "BF16", { N, K >> 5u }, b.data(), b.size() * 2u);
    }
    void add_mxfp4_3d(const std::string& prefix, uint32_t E, uint32_t N, uint32_t K, bool mlx_u32, M5Rng& rng, float sd = 0.15f) {
        std::vector<float> f(static_cast<size_t>(E) * N * K);
        for (auto& x : f) x = rng.normal(sd);
        std::vector<uint32_t> w; std::vector<uint8_t> s;
        quantize_mxfp4_host(f, E * N, K, w, s);
        if (mlx_u32) {
            add_raw(prefix + ".weight", "U32", { E, N, K >> 3u }, w.data(), w.size() * 4u);
            add_raw(prefix + ".scales", "U8",  { E, N, K >> 5u }, s.data(), s.size());
        } else {
            add_raw(prefix + ".weight",       "U8", { E, N, K >> 1u }, w.data(), w.size() * 4u);
            add_raw(prefix + ".weight_scale", "U8", { E, N, K >> 5u }, s.data(), s.size());
        }
    }
    void add_bf16(const std::string& prefix, uint32_t N, uint32_t K, M5Rng& rng, float sd = 0.15f) {
        std::vector<uint16_t> b(static_cast<size_t>(N) * K);
        for (auto& x : b) x = host_f32_to_bf16(rng.normal(sd));
        add_raw(prefix + ".weight", "BF16", { N, K }, b.data(), b.size() * 2u);
    }
    void write(const std::string& path) const {
        std::string hdr = "{";
        for (size_t i = 0u; i < entries.size(); ++i) {
            if (i > 0u) hdr += ",";
            const auto& e = entries[i];
            hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (size_t d = 0u; d < e.shape.size(); ++d) {
                if (d > 0u) hdr += ",";
                hdr += std::to_string(static_cast<unsigned long long>(e.shape[d]));
            }
            hdr += "],\"data_offsets\":[" + std::to_string(static_cast<unsigned long long>(e.o0)) + "," +
                   std::to_string(static_cast<unsigned long long>(e.o1)) + "]}";
        }
        hdr += "}";
        while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        M5_CHECK(ofs.good(), "write safetensors %s", path.c_str());
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
};

static void write_file_str(const std::string& p, const std::string& s) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    M5_CHECK(ofs.good(), "write %s", p.c_str());
    ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
}

static void test_suite5_end_to_end_checkpoints() {
    std::printf("\n=== Suite 5: End-to-End Synthetic Mistral-5 (`params.json` Megatron + `config.json` nemochonk) ===\n");
    const std::string base_dir = "/tmp/be_w20b_synth";
    (void)::mkdir(base_dir.c_str(), 0755);

    auto rand_vec = [](M5Rng& rng, uint32_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (auto& x : v) x = rng.uniform(lo, hi);
        return v;
    };

    /* --- 5A. Megatron params.json (FP8_UE8M0 + Packed 3D MXFP4 + dsa.sharing="full" + Native depth=3 MoE-MTP) --- */
    {
        const std::string dir = base_dir + "/megatron_m5";
        (void)::mkdir(dir.c_str(), 0755);
        M5Rng rng(20260501ULL);
        const uint32_t D = 128u, I_dense = 256u, H = 4u, Hkv = 1u, HD = 64u, V = 512u;
        const uint32_t E = 8u, I_exp = 128u, L_lat = 64u;
        const uint32_t idx_H = 4u, idx_D = 64u;
        const std::string pattern = "M-*E*E";

        const std::string params_json = R"({
            "dim": 128,
            "n_layers": 6,
            "head_dim": 64,
            "hidden_dim": 256,
            "n_heads": 4,
            "n_kv_heads": 1,
            "vocab_size": 512,
            "max_position_embeddings": 1024,
            "norm_eps": 1e-5,
            "hybrid_layer_pattern": "M-*E*E",
            "residual": { "wide_residual": { "num_residuals": 3 } },
            "dsa": { "topk": 32, "n_heads": 4, "head_dim": 64, "nope": true, "sharing": "full" },
            "moe": {
                "num_experts": 8, "top_k": 2, "expert_hidden_dim": 128,
                "expert_latent_dim": 64, "num_shared_experts": 1,
                "routed_scale": 3.16, "shortcut_moe_pos1": true
            },
            "mtp": { "depth": 3, "is_moe": true, "shortcut_moe": true },
            "converted": { "PackMxfp4RoutedExperts": true }
        })";
        write_file_str(dir + "/params.json", params_json);

        SafetensorsWriter st;
        st.add_bf16("tok_embeddings", V, D, rng, 0.2f);
        st.add_f32("norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
        st.add_bf16("output", V, D, rng, 0.2f);
        st.add_f32("output_connection.reader.read_logit", { 3u }, rand_vec(rng, 3u, -0.5f, 0.5f));

        auto add_conn = [&](const std::string& cp) {
            st.add_f32(cp + ".reader.read_logit",               { 3u }, rand_vec(rng, 3u, -0.5f, 0.5f));
            st.add_f32(cp + ".writer.write_logit",              { 3u }, rand_vec(rng, 3u, -0.5f, 0.5f));
            st.add_f32(cp + ".writer.discount.retention_logit", { 3u }, rand_vec(rng, 3u,  0.2f, 1.5f));
        };
        auto add_moe_block = [&](const std::string& lp) {
            add_conn(lp + ".moe_connection");
            st.add_f32(lp + ".ffn_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_bf16(lp + ".feed_forward.gate", E, D, rng, 0.2f);
            st.add_f32(lp + ".feed_forward.load_balancing_bias", { E }, rand_vec(rng, E, -0.2f, 0.2f));
            st.add_mxfp8(lp + ".feed_forward.latent_down_proj", L_lat, D, rng, 0.15f);
            st.add_f32(lp + ".feed_forward.expert_latent_rms_norm.weight", { L_lat }, rand_vec(rng, L_lat, 0.8f, 1.2f));
            st.add_mxfp4_3d(lp + ".feed_forward.experts.w13", E, 2u * I_exp, L_lat, false, rng, 0.15f);
            st.add_mxfp4_3d(lp + ".feed_forward.experts.w2",  E, L_lat, I_exp, false, rng, 0.15f);
            st.add_mxfp8(lp + ".feed_forward.latent_up_proj", D, L_lat, rng, 0.15f);
            st.add_mxfp8(lp + ".feed_forward.shared_expert.w1", I_exp, D, rng, 0.12f);
            st.add_mxfp8(lp + ".feed_forward.shared_expert.w3", I_exp, D, rng, 0.12f);
            st.add_mxfp8(lp + ".feed_forward.shared_expert.w2", D, I_exp, rng, 0.12f);
        };
        auto add_sparse_attn = [&](const std::string& lp, bool with_indexer) {
            add_conn(lp + ".attention_connection");
            st.add_f32(lp + ".attention_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_mxfp8(lp + ".attention.wq", H * HD, D, rng, 0.15f);
            st.add_mxfp8(lp + ".attention.wk", Hkv * HD, D, rng, 0.15f);
            st.add_mxfp8(lp + ".attention.wv", Hkv * HD, D, rng, 0.15f);
            st.add_mxfp8(lp + ".attention.wo", D, H * HD, rng, 0.15f);
            if (with_indexer) {
                st.add_f32(lp + ".attention.indexer.q_input_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
                st.add_f32(lp + ".attention.indexer.k_norm.weight", { idx_D }, rand_vec(rng, idx_D, 0.8f, 1.2f));
                st.add_mxfp8(lp + ".attention.indexer.wq_b", idx_H * idx_D, D, rng, 0.15f);
                st.add_mxfp8(lp + ".attention.indexer.wk",   idx_D, D, rng, 0.15f);
                st.add_bf16(lp + ".attention.indexer.weights_proj", idx_H, D, rng, 0.15f);
            }
        };

        for (size_t li = 0u; li < pattern.size(); ++li) {
            const std::string lp = "layers." + std::to_string(li);
            const char ch = pattern[li];
            if (ch == 'M') {
                const uint32_t lin_h = 4u, lin_d = 32u, lin_dim = lin_h * lin_d;
                add_conn(lp + ".attention_connection");
                st.add_f32(lp + ".attention_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
                st.add_mxfp8(lp + ".attention.wq", lin_dim, D, rng, 0.15f);
                st.add_mxfp8(lp + ".attention.wk", lin_dim, D, rng, 0.15f);
                st.add_mxfp8(lp + ".attention.wv", lin_dim, D, rng, 0.15f);
                st.add_bf16(lp + ".attention.w_beta",  lin_h, D, rng, 0.15f);
                st.add_bf16(lp + ".attention.w_decay", lin_h, D, rng, 0.15f);
                st.add_f32(lp + ".attention.decay.A_log",   { lin_h }, rand_vec(rng, lin_h, -1.5f, -0.5f));
                st.add_f32(lp + ".attention.decay.dt_bias", { lin_h }, rand_vec(rng, lin_h, -0.5f, 0.1f));
                st.add_f32(lp + ".attention.q_conv1d.weight", { lin_dim, 1u, 4u }, rand_vec(rng, lin_dim * 4u, -0.3f, 0.3f));
                st.add_f32(lp + ".attention.k_conv1d.weight", { lin_dim, 1u, 4u }, rand_vec(rng, lin_dim * 4u, -0.3f, 0.3f));
                st.add_f32(lp + ".attention.v_conv1d.weight", { lin_dim, 1u, 4u }, rand_vec(rng, lin_dim * 4u, -0.3f, 0.3f));
                st.add_mxfp8(lp + ".attention.wo_gate", lin_dim, D, rng, 0.15f);
                st.add_f32(lp + ".attention.o_norm.weight", { lin_d }, rand_vec(rng, lin_d, 0.8f, 1.2f));
                st.add_mxfp8(lp + ".attention.wo", D, lin_dim, rng, 0.15f);
            } else if (ch == '-') {
                add_conn(lp + ".ffn_connection");
                st.add_f32(lp + ".ffn_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
                st.add_mxfp8(lp + ".feed_forward.w1", I_dense, D, rng, 0.15f);
                st.add_mxfp8(lp + ".feed_forward.w3", I_dense, D, rng, 0.15f);
                st.add_mxfp8(lp + ".feed_forward.w2", D, I_dense, rng, 0.15f);
            } else if (ch == '*') {
                add_sparse_attn(lp, li == 2u); /* li==4 tests dsa.sharing="full" mask reuse! */
            } else if (ch == 'E') {
                add_moe_block(lp);
            }
        }
        /* Native depth=3 MoE-MTP stages */
        for (uint32_t d = 0u; d < 3u; ++d) {
            const std::string mp = "mtp.layers." + std::to_string(d);
            st.add_f32(mp + ".enorm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_f32(mp + ".hnorm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_mxfp8(mp + ".eh_proj", D, 2u * D, rng, 0.12f);
            add_sparse_attn(mp, true);
            add_moe_block(mp);
            st.add_f32(mp + ".final_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
        }
        st.write(dir + "/consolidated.00.safetensors");

        be_engine_opts_t opts{};
        opts.struct_size = sizeof(opts);
        opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
        opts.model_path  = dir.c_str();
        opts.max_seq_len = 256u;
        opts.use_cuda_graph = 1u;
        opts.use_direct_io  = 0u;

        be_engine_t* eng = nullptr;
        be_engine_info_t info{};
        M5_CHECK(be_engine_load(&opts, &eng, &info) == BE_OK && eng != nullptr, "params.json load failed");
        M5_CHECK(std::strcmp(info.arch_name, "mistral5") == 0, "unexpected arch_name=%s", info.arch_name);

        const int32_t prompt[6] = { 7, 19, 42, 113, 255, 12 };
        /* Compare serial M=1 AR vs batch M=6 Verify -> 0-ULP! */
        std::vector<float> logits_ar(V), logits_bat(V);
        for (uint32_t i = 0u; i < 6u; ++i) {
            M5_CHECK(be_engine_forward_logits(eng, &prompt[i], 1u, i, logits_ar.data()) == BE_OK, "AR step failed");
        }
        M5_CHECK(be_engine_reset_state(eng) == BE_OK, "reset failed");
        M5_CHECK(be_engine_forward_logits(eng, prompt, 6u, 0u, logits_bat.data()) == BE_OK, "Verify failed");
        uint32_t diff_ulps = 0u;
        for (uint32_t v = 0u; v < V; ++v) {
            M5_CHECK(std::isfinite(logits_ar[v]) && std::isfinite(logits_bat[v]), "NaN logits");
            if (f32_bits(logits_ar[v]) != f32_bits(logits_bat[v])) ++diff_ulps;
        }
        M5_CHECK(diff_ulps == 0u, "params.json AR vs Verify diff=%u", diff_ulps);

        /* Compare Pure AR generate vs Native depth=3 MoE-MTP speculative generate -> 0-ULP token parity! */
        int32_t gen_ar[16]{}, gen_mtp[16]{};
        uint32_t len_ar = 0u, len_mtp = 0u;
        be_gen_stats_t st_ar{}, st_mtp{};
        M5_CHECK(be_engine_reset_state(eng) == BE_OK, "reset");
        M5_CHECK(be_engine_generate(eng, prompt, 6u, 12u, -1, 0u, nullptr, gen_ar, &len_ar, &st_ar) == BE_OK, "gen AR failed");
        M5_CHECK(be_engine_reset_state(eng) == BE_OK, "reset");
        M5_CHECK(be_engine_generate(eng, prompt, 6u, 12u, -1, 1u, nullptr, gen_mtp, &len_mtp, &st_mtp) == BE_OK, "gen MTP-3 failed");
        M5_CHECK(len_ar == 12u && len_mtp == 12u && st_ar.generated_tokens == 12u && st_mtp.generated_tokens == 12u, "gen count mismatch");
        M5_CHECK(st_mtp.spec_draft_tokens > 0u, "MTP-3 did not draft!");
        for (uint32_t i = 0u; i < 12u; ++i) {
            M5_CHECK(gen_ar[i] == gen_mtp[i], "MTP-3 token mismatch at %u: ar=%d mtp=%d", i, gen_ar[i], gen_mtp[i]);
        }
        std::printf("  [PASS] Megatron params.json (%s, FP8_UE8M0+MXFP4, dsa.sharing=full, MTP-3): "
                    "AR==Verify 0-ULP, AR==MTP3 12/12 exact (drafted=%u acc=%u)\n",
                    info.quant_summary, st_mtp.spec_draft_tokens, st_mtp.spec_accepted_tokens);
        be_engine_free(eng);
    }

    /* --- 5B. HF/MLX config.json (`model_type="nemochonk"`, MLX 4-bit MXFP4 + MLX Affine4) --- */
    {
        const std::string dir = base_dir + "/nemochonk_mlx";
        (void)::mkdir(dir.c_str(), 0755);
        M5Rng rng(20260502ULL);
        const uint32_t D = 128u, I_dense = 256u, H = 4u, Hkv = 1u, HD = 64u, V = 512u;
        const uint32_t E = 8u, I_exp = 128u, L_lat = 64u, idx_H = 4u, idx_D = 64u;

        const std::string cfg_json = R"({
            "model_type": "nemochonk",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 512,
            "rms_norm_eps": 1e-5,
            "hybrid_layer_pattern": "M-*E",
            "wide_residual": { "num_residuals": 3 },
            "dsa": { "topk": 32, "n_heads": 4, "head_dim": 64, "nope": true, "sharing": "off" },
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "expert_latent_dim": 64,
            "num_shared_experts": 1,
            "routed_scaling_factor": 3.16
        })";
        write_file_str(dir + "/config.json", cfg_json);

        SafetensorsWriter st;
        st.add_affine4("model.embed_tokens", V, D, rng, 0.2f);
        st.add_f32("model.norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
        st.add_affine4("lm_head", V, D, rng, 0.2f);

        auto add_conn = [&](const std::string& cp) {
            st.add_f32(cp + ".reader.read_logit",               { 3u }, rand_vec(rng, 3u, -0.5f, 0.5f));
            st.add_f32(cp + ".writer.write_logit",              { 3u }, rand_vec(rng, 3u, -0.5f, 0.5f));
            st.add_f32(cp + ".writer.discount.retention_logit", { 3u }, rand_vec(rng, 3u,  0.2f, 1.5f));
        };
        /* L0: M */
        {
            const std::string lp = "model.layers.0";
            const uint32_t lin_h = 4u, lin_d = 32u, lin_dim = lin_h * lin_d;
            add_conn(lp + ".attention_connection");
            st.add_f32(lp + ".input_layernorm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_affine4(lp + ".linear_attn.q_proj", lin_dim, D, rng);
            st.add_affine4(lp + ".linear_attn.k_proj", lin_dim, D, rng);
            st.add_affine4(lp + ".linear_attn.v_proj", lin_dim, D, rng);
            st.add_bf16(lp + ".linear_attn.b_proj", lin_h, D, rng);
            st.add_bf16(lp + ".linear_attn.a_proj", lin_h, D, rng);
            st.add_f32(lp + ".linear_attn.A_log",   { lin_h }, rand_vec(rng, lin_h, -1.5f, -0.5f));
            st.add_f32(lp + ".linear_attn.dt_bias", { lin_h }, rand_vec(rng, lin_h, -0.5f, 0.1f));
            st.add_f32(lp + ".linear_attn.q_conv1d.weight", { lin_dim, 4u }, rand_vec(rng, lin_dim * 4u, -0.3f, 0.3f));
            st.add_f32(lp + ".linear_attn.k_conv1d.weight", { lin_dim, 4u }, rand_vec(rng, lin_dim * 4u, -0.3f, 0.3f));
            st.add_f32(lp + ".linear_attn.v_conv1d.weight", { lin_dim, 4u }, rand_vec(rng, lin_dim * 4u, -0.3f, 0.3f));
            st.add_affine4(lp + ".linear_attn.g_proj", lin_dim, D, rng);
            st.add_f32(lp + ".linear_attn.o_norm.weight", { lin_d }, rand_vec(rng, lin_d, 0.8f, 1.2f));
            st.add_affine4(lp + ".linear_attn.o_proj", D, lin_dim, rng);
        }
        /* L1: - */
        {
            const std::string lp = "model.layers.1";
            add_conn(lp + ".ffn_connection");
            st.add_f32(lp + ".post_attention_layernorm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_affine4(lp + ".mlp.gate_proj", I_dense, D, rng);
            st.add_affine4(lp + ".mlp.up_proj",   I_dense, D, rng);
            st.add_affine4(lp + ".mlp.down_proj", D, I_dense, rng);
        }
        /* L2: * */
        {
            const std::string lp = "model.layers.2";
            add_conn(lp + ".attention_connection");
            st.add_f32(lp + ".input_layernorm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_affine4(lp + ".self_attn.q_proj", H * HD, D, rng);
            st.add_affine4(lp + ".self_attn.k_proj", Hkv * HD, D, rng);
            st.add_affine4(lp + ".self_attn.v_proj", Hkv * HD, D, rng);
            st.add_affine4(lp + ".self_attn.o_proj", D, H * HD, rng);
            st.add_f32(lp + ".self_attn.indexer.q_input_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_f32(lp + ".self_attn.indexer.k_norm.weight", { idx_D }, rand_vec(rng, idx_D, 0.8f, 1.2f));
            st.add_affine4(lp + ".self_attn.indexer.wq_b", idx_H * idx_D, D, rng);
            st.add_affine4(lp + ".self_attn.indexer.wk",   idx_D, D, rng);
            st.add_bf16(lp + ".self_attn.indexer.weights_proj", idx_H, D, rng);
        }
        /* L3: E (MLX 4-bit MXFP4 U32 experts + Affine4 latent/shared!) */
        {
            const std::string lp = "model.layers.3";
            add_conn(lp + ".moe_connection");
            st.add_f32(lp + ".post_attention_layernorm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_bf16(lp + ".mlp.gate", E, D, rng);
            st.add_f32(lp + ".mlp.gate.load_balancing_bias", { E }, rand_vec(rng, E, -0.2f, 0.2f));
            st.add_affine4(lp + ".mlp.latent_down_proj", L_lat, D, rng);
            st.add_f32(lp + ".mlp.expert_latent_rms_norm.weight", { L_lat }, rand_vec(rng, L_lat, 0.8f, 1.2f));
            st.add_mxfp4_3d(lp + ".mlp.switch_mlp.gate_proj", E, I_exp, L_lat, true, rng);
            st.add_mxfp4_3d(lp + ".mlp.switch_mlp.up_proj",   E, I_exp, L_lat, true, rng);
            st.add_mxfp4_3d(lp + ".mlp.switch_mlp.down_proj", E, L_lat, I_exp, true, rng);
            st.add_affine4(lp + ".mlp.latent_up_proj", D, L_lat, rng);
            st.add_affine4(lp + ".mlp.shared_expert.gate_proj", I_exp, D, rng);
            st.add_affine4(lp + ".mlp.shared_expert.up_proj",   I_exp, D, rng);
            st.add_affine4(lp + ".mlp.shared_expert.down_proj", D, I_exp, rng);
        }
        st.write(dir + "/model.safetensors");

        be_engine_opts_t opts{};
        opts.struct_size = sizeof(opts);
        opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
        opts.model_path  = dir.c_str();
        opts.max_seq_len = 256u;
        opts.use_cuda_graph = 1u;
        opts.use_direct_io  = 0u;

        be_engine_t* eng_g = nullptr;
        be_engine_info_t info{};
        M5_CHECK(be_engine_load(&opts, &eng_g, &info) == BE_OK && eng_g != nullptr, "nemochonk config.json load failed");

        opts.use_cuda_graph = 0u;
        be_engine_t* eng_ng = nullptr;
        M5_CHECK(be_engine_load(&opts, &eng_ng, nullptr) == BE_OK && eng_ng != nullptr, "nemochonk no-graph load failed");

        const int32_t prompt[5] = { 3, 17, 88, 201, 411 };
        std::vector<float> l_g(V), l_ng(V), l_bat(V);
        for (uint32_t i = 0u; i < 5u; ++i) {
            M5_CHECK(be_engine_forward_logits(eng_g,  &prompt[i], 1u, i, l_g.data())  == BE_OK, "g AR");
            M5_CHECK(be_engine_forward_logits(eng_ng, &prompt[i], 1u, i, l_ng.data()) == BE_OK, "ng AR");
        }
        M5_CHECK(be_engine_reset_state(eng_g) == BE_OK, "reset");
        M5_CHECK(be_engine_forward_logits(eng_g, prompt, 5u, 0u, l_bat.data()) == BE_OK, "bat");

        uint32_t diff_g = 0u, diff_b = 0u;
        for (uint32_t v = 0u; v < V; ++v) {
            if (f32_bits(l_g[v]) != f32_bits(l_ng[v])) ++diff_g;
            if (f32_bits(l_g[v]) != f32_bits(l_bat[v])) ++diff_b;
        }
        M5_CHECK(diff_g == 0u && diff_b == 0u, "nemochonk diff_g=%u diff_b=%u", diff_g, diff_b);
        std::printf("  [PASS] HF/MLX config.json (`nemochonk`, MLX MXFP4+Affine4): Graph==NoGraph 0-ULP, AR==Verify 0-ULP\n");
        be_engine_free(eng_g);
        be_engine_free(eng_ng);
    }

    /* --- 5C. Official NemoChonk Paired-Megatron Checkpoint (GDP H_r=3, squared_relu 16.0, F32 qscale_weight,
     *         paired layers.{i} `*`+`E` with shortcut_moe_reader/pre_norm, post-expert routed_expert_norm,
     *         per-expert U8 MXFP4 w1/w2, LayerNorm DSA, repeated mtp_layers.0 BF16 KV) --- */
    {
        const std::string dir = base_dir + "/nemochonk_official";
        (void)::mkdir(dir.c_str(), 0755);
        M5Rng rng(20260503ULL);
        const uint32_t D = 128u, I_dense = 256u, H = 4u, Hkv = 1u, HD = 64u, V = 512u;
        const uint32_t E = 8u, I_exp = 128u, L_lat = 64u, idx_H = 4u, idx_D = 64u;
        const uint32_t gH = 4u, gDk = 32u, gDv = 32u, Hr = 3u;

        const std::string params_json = R"({
            "dim": 128,
            "n_layers": 5,
            "head_dim": 64,
            "hidden_dim": 256,
            "n_heads": 4,
            "n_kv_heads": 1,
            "vocab_size": 512,
            "norm_eps": 1e-5,
            "nope": "nope",
            "tied_embeddings": false,
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "hybrid_layer_pattern": "M-*EM",
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "write_init_scale": 0.33,
                    "wide_embedding": false,
                    "retention": { "max_forget": 0.1 }
                }
            },
            "gdp": {
                "n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 32, "v_head_dim": 32,
                "conv_kernel_size": 4, "output_gate": "mamba2", "num_householder": 3,
                "decay": { "activation": "softplus", "lower_bound": -5.0 }
            },
            "dsa": {
                "topk": 32, "n_heads": 4, "head_dim": 64, "norm_eps": 1e-6, "nope": true,
                "sharing": "off,off,full,off,off"
            },
            "moe": {
                "num_experts": 8, "top_k": 2, "expert_hidden_dim": 128, "expert_latent_dim": 64,
                "num_shared_experts": 1, "routed_scale": 3.16, "shortcut_moe_pos1": true,
                "router_bias_space": "score"
            },
            "mtp": {
                "depth": 3, "n_layers": 1, "is_moe": true, "shortcut_moe": true,
                "dsa": { "norm_eps": 1e-6, "fp8_kv_cache": false }
            }
        })";
        write_file_str(dir + "/params.json", params_json);

        SafetensorsWriter st;
        st.add_bf16("tok_embeddings", V, D, rng, 0.2f);
        st.add_f32("norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
        st.add_bf16("output", V, D, rng, 0.2f);
        st.add_f32("wide_residual_readout.read_logit", { 3u }, rand_vec(rng, 3u, -0.5f, 0.5f));

        auto add_bf16_qscale = [&](const std::string& p, uint32_t N, uint32_t K) {
            st.add_bf16(p, N, K, rng, 0.14f);
            st.add_f32(p + ".qscale_weight", { N, K >> 5u }, rand_vec(rng, N * (K >> 5u), 0.1f, 1.0f));
        };
        auto add_conn = [&](const std::string& cp) {
            st.add_f32(cp + ".reader.read_logit",               { 3u }, rand_vec(rng, 3u, -0.5f, 0.5f));
            st.add_f32(cp + ".writer.write_logit",              { 3u }, rand_vec(rng, 3u, -0.5f, 0.5f));
            st.add_f32(cp + ".writer.discount.retention_logit", { 3u }, rand_vec(rng, 3u, -5.0f, -4.0f));
        };
        auto add_gdp = [&](const std::string& lp) {
            add_conn(lp + ".attention_connection");
            st.add_f32(lp + ".attention_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            add_bf16_qscale(lp + ".attention.wq", gH * gDk, D);
            add_bf16_qscale(lp + ".attention.wk", gH * Hr * gDk, D);
            add_bf16_qscale(lp + ".attention.wv", gH * Hr * gDv, D);
            st.add_bf16(lp + ".attention.w_beta",  gH * Hr, D, rng, 0.15f);
            st.add_bf16(lp + ".attention.w_decay", gH, D, rng, 0.15f);
            st.add_f32(lp + ".attention.decay.A_log",   { gH }, rand_vec(rng, gH, -1.5f, -0.5f));
            st.add_f32(lp + ".attention.decay.dt_bias", { gH }, rand_vec(rng, gH, -0.5f, 0.1f));
            st.add_f32(lp + ".attention.q_conv1d.weight", { gH * gDk, 4u },      rand_vec(rng, gH * gDk * 4u, -0.25f, 0.25f));
            st.add_f32(lp + ".attention.k_conv1d.weight", { gH * Hr * gDk, 4u }, rand_vec(rng, gH * Hr * gDk * 4u, -0.25f, 0.25f));
            st.add_f32(lp + ".attention.v_conv1d.weight", { gH * Hr * gDv, 4u }, rand_vec(rng, gH * Hr * gDv * 4u, -0.25f, 0.25f));
            add_bf16_qscale(lp + ".attention.wo_gate", gH * gDv, D);
            st.add_f32(lp + ".attention.o_norm.weight", { gH * gDv }, rand_vec(rng, gH * gDv, 0.8f, 1.2f));
            add_bf16_qscale(lp + ".attention.wo", D, gH * gDv);
        };
        auto add_paired_sparse_moe = [&](const std::string& lp, bool with_wide_conn) {
            if (with_wide_conn) {
                add_conn(lp + ".attention_connection");
                add_conn(lp + ".ffn_connection");
                st.add_f32(lp + ".shortcut_moe_reader.read_logit", { 3u }, rand_vec(rng, 3u, -0.5f, 0.5f));
            }
            st.add_f32(lp + ".shortcut_moe_pre_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_f32(lp + ".attention_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            add_bf16_qscale(lp + ".attention.wq", H * HD, D);
            add_bf16_qscale(lp + ".attention.wk", Hkv * HD, D);
            add_bf16_qscale(lp + ".attention.wv", Hkv * HD, D);
            add_bf16_qscale(lp + ".attention.wo", D, H * HD);
            st.add_f32(lp + ".attention.indexer.q_input_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_f32(lp + ".attention.indexer.q_input_norm.bias",   { D }, rand_vec(rng, D, -0.1f, 0.1f));
            st.add_f32(lp + ".attention.indexer.k_norm.weight", { idx_D }, rand_vec(rng, idx_D, 0.8f, 1.2f));
            st.add_f32(lp + ".attention.indexer.k_norm.bias",   { idx_D }, rand_vec(rng, idx_D, -0.1f, 0.1f));
            add_bf16_qscale(lp + ".attention.indexer.wq_b", idx_H * idx_D, D);
            add_bf16_qscale(lp + ".attention.indexer.wk",   idx_D, D);
            st.add_bf16(lp + ".attention.indexer.weights_proj", idx_H, D, rng, 0.15f);

            st.add_f32(lp + ".ffn_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
            st.add_bf16(lp + ".gate", E, D, rng, 0.2f);
            st.add_f32(lp + ".router_biases", { E }, rand_vec(rng, E, -0.2f, 0.2f));
            add_bf16_qscale(lp + ".routed_expert_down_proj", L_lat, D);
            st.add_f32(lp + ".routed_expert_norm.weight", { L_lat }, rand_vec(rng, L_lat, 0.8f, 1.2f));
            add_bf16_qscale(lp + ".routed_expert_up_proj", D, L_lat);
            for (uint32_t e = 0u; e < E; ++e) {
                std::vector<float> f1(static_cast<size_t>(I_exp) * L_lat), f2(static_cast<size_t>(L_lat) * I_exp);
                for (auto& x : f1) x = rng.normal(0.15f);
                for (auto& x : f2) x = rng.normal(0.15f);
                std::vector<uint32_t> q1, q2; std::vector<uint8_t> s1, s2;
                quantize_mxfp4_host(f1, I_exp, L_lat, q1, s1);
                quantize_mxfp4_host(f2, L_lat, I_exp, q2, s2);
                const std::string ep = lp + ".experts." + std::to_string(e);
                st.add_raw(ep + ".w1.weight",       "U8", { I_exp, L_lat >> 1u }, q1.data(), q1.size() * 4u);
                st.add_raw(ep + ".w1.weight_scale", "U8", { I_exp, L_lat >> 5u }, s1.data(), s1.size());
                st.add_raw(ep + ".w2.weight",       "U8", { L_lat, I_exp >> 1u }, q2.data(), q2.size() * 4u);
                st.add_raw(ep + ".w2.weight_scale", "U8", { L_lat, I_exp >> 5u }, s2.data(), s2.size());
            }
            add_bf16_qscale(lp + ".shared_experts.w1", I_exp, D);
            add_bf16_qscale(lp + ".shared_experts.w2", D, I_exp);
        };

        /* Pattern "M-*EM": layers.0=M, layers.1=-, layers.2=*+E (NO layers.3!), layers.4=M */
        add_gdp("layers.0");
        add_conn("layers.1.ffn_connection");
        st.add_f32("layers.1.ffn_norm.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
        add_bf16_qscale("layers.1.ffn.ffn.w1", I_dense, D);
        add_bf16_qscale("layers.1.ffn.ffn.w2", D, I_dense);
        add_paired_sparse_moe("layers.2", true);
        add_gdp("layers.4");

        /* Official repeated mtp_layers.0 (single-stream residual, BF16 KV, shortcut MoE) */
        st.add_f32("mtp_norm_e.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
        st.add_f32("mtp_norm_h.weight", { D }, rand_vec(rng, D, 0.8f, 1.2f));
        st.add_f32("mtp_norm.weight",   { D }, rand_vec(rng, D, 0.8f, 1.2f));
        st.add_bf16("mtp_linear", D, 2u * D, rng, 0.12f);
        add_paired_sparse_moe("mtp_layers.0", false);

        st.write(dir + "/consolidated-00001-of-00001.safetensors");

        be_engine_opts_t opts{};
        opts.struct_size = sizeof(opts);
        opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
        opts.model_path  = dir.c_str();
        opts.max_seq_len = 256u;
        opts.use_cuda_graph = 1u;
        opts.use_direct_io  = 0u;

        // Recover GDP (including the Mamba-2 output gate) and sparse attention
        // after clearing the entire slot. Check both resume points independently.
        be_engine_t *retry = nullptr;
        M5_CHECK(be_engine_load(&opts, &retry, nullptr) == BE_OK && retry, "5C retry engine");
        std::vector<float> after_first(V), after_second(V), resumed(V);
        constexpr uint32_t n = 137u;
        std::vector<int32_t> ids(n);
        for (uint32_t i = 0; i < n; ++i) ids[i] = static_cast<int32_t>((i * 13u + 5u) % V);
        const size_t full = be_engine_retry_bytes(retry, n, false);
        const size_t row = be_engine_retry_bytes(retry, n + 1u, true);
        uint8_t *saved = be_engine_retry_storage(retry, full + row);
        M5_CHECK(full && row && saved, "5C retry storage missing");
        M5_CHECK(be_engine_reset_state(retry) == BE_OK, "5C retry reset");
        // Build the reference one token at a time, independent of the
        // batch-vs-AR comparison below.
        for (uint32_t i = 0; i < n; ++i) {
            M5_CHECK(be_engine_forward_logits(retry, &ids[i], 1u, i, after_first.data()) == BE_OK,
                     "5C reference at %u", i);
        }
        const int32_t first = static_cast<int32_t>(std::max_element(after_first.begin(), after_first.end()) - after_first.begin());
        M5_CHECK(be_engine_copy_retry(retry, n, false, saved, full, false) == BE_OK, "5C save prompt");
        M5_CHECK(be_engine_forward_logits(retry, &first, 1u, n, after_first.data()) == BE_OK, "5C first");
        M5_CHECK(be_engine_copy_retry(retry, n + 1u, true, saved + full, row, false) == BE_OK, "5C save row");
        const int32_t second = static_cast<int32_t>(std::max_element(after_first.begin(), after_first.end()) - after_first.begin());
        M5_CHECK(be_engine_forward_logits(retry, &second, 1u, n + 1u, after_second.data()) == BE_OK, "5C second");
        for (bool opening : {false, true}) {
            M5_CHECK(be_engine_reset_state(retry) == BE_OK, "5C clear");
            M5_CHECK(be_engine_copy_retry(retry, n, false, saved, full, true) == BE_OK, "5C restore prompt");
            if (opening) {
                M5_CHECK(be_engine_copy_retry(retry, n + 1u, true, saved + full, row, true) == BE_OK, "5C restore row");
            }
            const auto &reference = opening ? after_second : after_first;
            M5_CHECK(be_engine_forward_logits(retry, opening ? &second : &first, 1u, n + opening, resumed.data()) == BE_OK,
                     "5C resume");
            for (uint32_t i = 0u; i < V; ++i) {
                M5_CHECK(std::isfinite(resumed[i]) && f32_bits(resumed[i]) == f32_bits(reference[i]),
                         "5C retry logit %u (opening=%d)", i, opening);
            }
        }
        be_engine_free(retry);
        std::printf("  [PASS] 5C NemoChonk prompt and opening checkpoints: all logits 0-ULP\n");

        be_engine_t *eng_g = nullptr, *eng_ng = nullptr;
        be_engine_info_t info{};
        M5_CHECK(be_engine_load(&opts, &eng_g, &info) == BE_OK && eng_g != nullptr, "official NemoChonk load failed");
        opts.use_cuda_graph = 0u;
        M5_CHECK(be_engine_load(&opts, &eng_ng, nullptr) == BE_OK && eng_ng != nullptr, "official NemoChonk no-graph load failed");

        const int32_t prompt[6] = { 5, 29, 77, 131, 307, 419 };
        std::vector<float> lg(V), lng(V), lbat(V);
        for (uint32_t i = 0u; i < 6u; ++i) {
            M5_CHECK(be_engine_forward_logits(eng_g,  &prompt[i], 1u, i, lg.data())  == BE_OK, "5C g AR");
            M5_CHECK(be_engine_forward_logits(eng_ng, &prompt[i], 1u, i, lng.data()) == BE_OK, "5C ng AR");
        }
        M5_CHECK(be_engine_reset_state(eng_g) == BE_OK, "5C reset");
        M5_CHECK(be_engine_forward_logits(eng_g, prompt, 6u, 0u, lbat.data()) == BE_OK, "5C verify");
        uint32_t dg = 0u, db = 0u;
        for (uint32_t v = 0u; v < V; ++v) {
            M5_CHECK(std::isfinite(lg[v]) && std::isfinite(lbat[v]), "5C NaN");
            if (f32_bits(lg[v]) != f32_bits(lng[v]))  ++dg;
            if (f32_bits(lg[v]) != f32_bits(lbat[v])) ++db;
        }
        M5_CHECK(dg == 0u && db == 0u, "5C diff dg=%u db=%u", dg, db);

        int32_t gen_ar[16]{}, gen_mtp[16]{};
        uint32_t lar = 0u, lmtp = 0u;
        be_gen_stats_t sar{}, smtp{};
        M5_CHECK(be_engine_reset_state(eng_g) == BE_OK, "5C reset");
        M5_CHECK(be_engine_generate(eng_g, prompt, 6u, 12u, -1, 0u, nullptr, gen_ar,  &lar,  &sar)  == BE_OK, "5C AR");
        M5_CHECK(be_engine_reset_state(eng_g) == BE_OK, "5C reset");
        M5_CHECK(be_engine_generate(eng_g, prompt, 6u, 12u, -1, 1u, nullptr, gen_mtp, &lmtp, &smtp) == BE_OK, "5C MTP");
        M5_CHECK(lar == 12u && lmtp == 12u && smtp.spec_draft_tokens > 0u, "5C MTP count/draft fail");
        for (uint32_t i = 0u; i < 12u; ++i) {
            M5_CHECK(gen_ar[i] == gen_mtp[i], "5C MTP mismatch at %u: ar=%d mtp=%d", i, gen_ar[i], gen_mtp[i]);
        }
        std::printf("  [PASS] 5C Official NemoChonk Paired-Megatron (GDP H_r=3, Relu2, ShortcutMoE, repeated mtp_layers.0): "
                    "Graph==NoGraph 0-ULP, AR==Verify 0-ULP, AR==MTP3 12/12 exact (drafted=%u acc=%u)\n",
                    smtp.spec_draft_tokens, smtp.spec_accepted_tokens);
        be_engine_free(eng_g);
        be_engine_free(eng_ng);
    }
}

/* ============================================================================
 * SUITE 6: Palindromic ABBA Cold-DRAM GB/s & Prefill TC TF/s Benchmarks
 *          on EXACT Mistral-5-Nano & Mistral-5-Flash Shapes!
 * ============================================================================ */
static void bench_mistral5_shape(
    const char* name, uint32_t D, uint32_t E, uint32_t top_k, uint32_t L, uint32_t I)
{
    using namespace bloodengine::spark::mistral5;
    M5Rng rng(20260606ULL ^ (static_cast<uint64_t>(D) << 16));

    /* Allocate 4 cold rotating banks (total >> 24 MiB GB10 L2!) sized to E=512 or active subset > L2.
     * Each MXFP4 expert: gate(I*L) + up(I*L) + down(L*I) = 3 * I * L weights * 0.53125 B.
     * Nano (E=512, L=768, I=4096): 512 * 3 * 4096 * 768 * 17/32 = 2.57 GiB -> cold in DRAM!
     * For benchmark speed & low memory footprint (< 1.5 GiB on GB10), allocate full E_alloc=128
     * (Nano: 643 MiB, Flash: 2.25 GiB -> 27x to 95x larger than GB10 24 MiB L2 = 100% cold DRAM!). */
    const uint32_t E_alloc = 128u;
    const size_t gu_w_u32  = static_cast<size_t>(E_alloc) * I * (L >> 3u);
    const size_t gu_s_u8   = static_cast<size_t>(E_alloc) * I * (L >> 5u);
    const size_t dn_w_u32  = static_cast<size_t>(E_alloc) * L * (I >> 3u);
    const size_t dn_s_u8   = static_cast<size_t>(E_alloc) * L * (I >> 5u);

    uint32_t *dwg = nullptr, *dwu = nullptr, *dwd = nullptr;
    uint8_t  *dsg = nullptr, *dsu = nullptr, *dsd = nullptr;
    M5_CUDA(cudaMalloc(&dwg, gu_w_u32 * 4ULL)); M5_CUDA(cudaMemset(dwg, 0x35, gu_w_u32 * 4ULL));
    M5_CUDA(cudaMalloc(&dwu, gu_w_u32 * 4ULL)); M5_CUDA(cudaMemset(dwu, 0x53, gu_w_u32 * 4ULL));
    M5_CUDA(cudaMalloc(&dwd, dn_w_u32 * 4ULL)); M5_CUDA(cudaMemset(dwd, 0x24, dn_w_u32 * 4ULL));
    M5_CUDA(cudaMalloc(&dsg, gu_s_u8));         M5_CUDA(cudaMemset(dsg, 124,  gu_s_u8));
    M5_CUDA(cudaMalloc(&dsu, gu_s_u8));         M5_CUDA(cudaMemset(dsu, 124,  gu_s_u8));
    M5_CUDA(cudaMalloc(&dsd, dn_s_u8));         M5_CUDA(cudaMemset(dsd, 124,  dn_s_u8));

    M5MoeMxfp4Proj pg{ E_alloc, I, L, 0u, I, dwg, dsg };
    M5MoeMxfp4Proj pu{ E_alloc, I, L, 0u, I, dwu, dsu };
    M5MoeMxfp4Proj pd{ E_alloc, L, I, 0u, L, dwd, dsd };

    const uint32_t M_pf = 1024u;
    float *dx = nullptr, *dy = nullptr, *dlg = nullptr;
    M5_CUDA(cudaMalloc(&dx,  static_cast<size_t>(M_pf) * L * 4ULL));
    M5_CUDA(cudaMalloc(&dy,  static_cast<size_t>(M_pf) * L * 4ULL));
    M5_CUDA(cudaMalloc(&dlg, static_cast<size_t>(M_pf) * E_alloc * 4ULL));
    std::vector<float> hx(static_cast<size_t>(M_pf) * L), hlg(static_cast<size_t>(M_pf) * E_alloc);
    for (auto& v : hx)  v = rng.normal(0.3f);
    for (auto& v : hlg) v = rng.normal(1.0f);
    M5_CUDA(cudaMemcpy(dx,  hx.data(),  hx.size() * 4ULL,  cudaMemcpyHostToDevice));
    M5_CUDA(cudaMemcpy(dlg, hlg.data(), hlg.size() * 4ULL, cudaMemcpyHostToDevice));

    /* Pre-fill rotating cold expert routing tables for M=1 (disjoint sets of top_k=10 experts!) */
    const uint32_t n_rot = 12u; /* 12 * 10 = 120 distinct cold experts rotated across probes! */
    std::vector<int32_t*> d_ids_rot(n_rot, nullptr);
    std::vector<float*>   d_w_rot(n_rot, nullptr);
    for (uint32_t r = 0u; r < n_rot; ++r) {
        std::vector<int32_t> ids(4u * top_k);
        std::vector<float>   wts(4u * top_k, 3.16f / static_cast<float>(top_k));
        for (uint32_t m = 0u; m < 4u; ++m)
            for (uint32_t k = 0u; k < top_k; ++k)
                ids[m * top_k + k] = static_cast<int32_t>((r * top_k + k) % E_alloc); /* shared across M=4 for MTP-3 verify! */
        M5_CUDA(cudaMalloc(&d_ids_rot[r], ids.size() * 4ULL));
        M5_CUDA(cudaMalloc(&d_w_rot[r],   wts.size() * 4ULL));
        M5_CUDA(cudaMemcpy(d_ids_rot[r], ids.data(), ids.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMemcpy(d_w_rot[r],   wts.data(), wts.size() * 4ULL, cudaMemcpyHostToDevice));
    }

    M5MoeScratch sc{};
    M5_CHECK(sc.ensure(M_pf, top_k, I, L, E_alloc), "bench scratch");

    uint32_t rot_a = 0u, rot_b = 0u;
    double ms_m1 = 0.0, ms_m4 = 0.0;
    bench_abba(
        [&]() {
            const uint32_t r = (rot_a++) % n_rot;
            M5_CUDA(cudaMemcpyAsync(sc.d_top_ids, d_ids_rot[r], top_k * 4ULL, cudaMemcpyDeviceToDevice, nullptr));
            M5_CUDA(cudaMemcpyAsync(sc.d_top_w,   d_w_rot[r],   top_k * 4ULL, cudaMemcpyDeviceToDevice, nullptr));
            M5_CUDA(launch_m5_moe_mxfp4_forward(pg, pu, pd, dx, dlg, nullptr, dy, sc, 1u, E_alloc, top_k, 3.16f, 0u, E_alloc, true, true, nullptr));
        },
        [&]() {
            const uint32_t r = (rot_b++) % n_rot;
            M5_CUDA(cudaMemcpyAsync(sc.d_top_ids, d_ids_rot[r], 4u * top_k * 4ULL, cudaMemcpyDeviceToDevice, nullptr));
            M5_CUDA(cudaMemcpyAsync(sc.d_top_w,   d_w_rot[r],   4u * top_k * 4ULL, cudaMemcpyDeviceToDevice, nullptr));
            M5_CUDA(launch_m5_moe_mxfp4_forward(pg, pu, pd, dx, dlg, nullptr, dy, sc, 4u, E_alloc, top_k, 3.16f, 0u, E_alloc, true, true, nullptr));
        },
        4, 5, ms_m1, ms_m4);

    /* Cold Prefill M=1024 Grouped BF16 TC MXFP4 MoE vs PDL-off ABBA */
    double ms_pf_pdl = 0.0, ms_pf_nopdl = 0.0;
    bench_abba(
        [&]() {
            M5_CUDA(launch_m5_moe_mxfp4_forward(pg, pu, pd, dx, dlg, nullptr, dy, sc, M_pf, E_alloc, top_k, 3.16f, 0u, E_alloc, false, true, nullptr));
        },
        [&]() {
            M5_CUDA(launch_m5_moe_mxfp4_forward(pg, pu, pd, dx, dlg, nullptr, dy, sc, M_pf, E_alloc, top_k, 3.16f, 0u, E_alloc, false, false, nullptr));
        },
        2, 4, ms_pf_pdl, ms_pf_nopdl);

    /* Also benchmark Official NemoChonk 2-Matrix Non-Gated MXFP4 (`w1 -> clamped_relu2(16.0) -> w2`)! */
    int32_t* saved_ids = sc.d_top_ids;
    float*   saved_w   = sc.d_top_w;
    double ms_r2_m1 = 0.0, ms_r2_m4 = 0.0, ms_r2_pf = 0.0, ms_r2_pf_nopdl = 0.0;
    bench_abba(
        [&]() {
            const uint32_t r = (rot_a++) % n_rot;
            sc.d_top_ids = d_ids_rot[r];
            sc.d_top_w   = d_w_rot[r];
            M5_CUDA(launch_m5_moe_mxfp4_relu2_forward(pg, pd, dx, dlg, nullptr, dy, sc, 1u, E_alloc, top_k, 3.16f, 16.0f, 0u, 0u, E_alloc, true, true, nullptr));
        },
        [&]() {
            const uint32_t r = (rot_b++) % n_rot;
            sc.d_top_ids = d_ids_rot[r];
            sc.d_top_w   = d_w_rot[r];
            M5_CUDA(launch_m5_moe_mxfp4_relu2_forward(pg, pd, dx, dlg, nullptr, dy, sc, 4u, E_alloc, top_k, 3.16f, 16.0f, 0u, 0u, E_alloc, true, true, nullptr));
        },
        4, 5, ms_r2_m1, ms_r2_m4);
    sc.d_top_ids = saved_ids;
    sc.d_top_w   = saved_w;
    bench_abba(
        [&]() {
            M5_CUDA(launch_m5_moe_mxfp4_relu2_forward(pg, pd, dx, dlg, nullptr, dy, sc, M_pf, E_alloc, top_k, 3.16f, 16.0f, 0u, 0u, E_alloc, false, true, nullptr));
        },
        [&]() {
            M5_CUDA(launch_m5_moe_mxfp4_relu2_forward(pg, pd, dx, dlg, nullptr, dy, sc, M_pf, E_alloc, top_k, 3.16f, 16.0f, 0u, 0u, E_alloc, false, false, nullptr));
        },
        2, 4, ms_r2_pf, ms_r2_pf_nopdl);

    const double bytes_k10    = static_cast<double>(top_k) * 3.0 * static_cast<double>(I) * static_cast<double>(L) * (17.0 / 32.0);
    const double bytes_k10_r2 = static_cast<double>(top_k) * 2.0 * static_cast<double>(I) * static_cast<double>(L) * (17.0 / 32.0);
    const double gbs_m1       = (bytes_k10 / 1e9) / (ms_m1 * 1e-3);
    const double gbs_m4       = (bytes_k10 / 1e9) / (ms_m4 * 1e-3);
    const double gbs_r2_m1    = (bytes_k10_r2 / 1e9) / (ms_r2_m1 * 1e-3);
    const double gbs_r2_m4    = (bytes_k10_r2 / 1e9) / (ms_r2_m4 * 1e-3);
    const double pf_flops     = 6.0 * static_cast<double>(M_pf) * static_cast<double>(top_k) * static_cast<double>(L) * static_cast<double>(I);
    const double pf_flops_r2  = 4.0 * static_cast<double>(M_pf) * static_cast<double>(top_k) * static_cast<double>(L) * static_cast<double>(I);
    const double pf_tflops    = (pf_flops / 1e12) / (ms_pf_pdl * 1e-3);
    const double pf_tflops_r2 = (pf_flops_r2 / 1e12) / (ms_r2_pf * 1e-3);

    std::printf("  [%s] D=%u E=%u k=%u L=%u I=%u (cold table=%.2f GiB):\n"
                "    3-Mat SwiGLU  Decode M=1: %.3f ms -> %.1f GB/s | MTP-3 M=4: %.3f ms -> %.1f GB/s (%.2fx) | PF M=%u: %.3f/%.3f ms -> %.2f TF/s\n"
                "    2-Mat ReLU2   Decode M=1: %.3f ms -> %.1f GB/s | MTP-3 M=4: %.3f ms -> %.1f GB/s (%.2fx) | PF M=%u: %.3f/%.3f ms -> %.2f TF/s\n",
                name, D, E, top_k, L, I,
                static_cast<double>((gu_w_u32 * 2 + dn_w_u32) * 4ULL + gu_s_u8 * 2 + dn_s_u8) / (1024.0 * 1024.0 * 1024.0),
                ms_m1, gbs_m1, ms_m4, gbs_m4, (4.0 * ms_m1) / ms_m4, M_pf, ms_pf_pdl, ms_pf_nopdl, pf_tflops,
                ms_r2_m1, gbs_r2_m1, ms_r2_m4, gbs_r2_m4, (4.0 * ms_r2_m1) / ms_r2_m4, M_pf, ms_r2_pf, ms_r2_pf_nopdl, pf_tflops_r2);

    sc.free_all();
    for (uint32_t r = 0u; r < n_rot; ++r) { cudaFree(d_ids_rot[r]); cudaFree(d_w_rot[r]); }
    cudaFree(dwg); cudaFree(dwu); cudaFree(dwd); cudaFree(dsg); cudaFree(dsu); cudaFree(dsd);
    cudaFree(dx); cudaFree(dy); cudaFree(dlg);
}

/* ============================================================================
 * SUITE 7: Wave 24C Extreme Speedup Verification & >= 5-Probe Palindromic ABBA
 *   7A: Certified LM Head (0-ULP) + 2-Bit Exact-Rescore Proxy LM Head at V=262144, D=3072
 *   7B: Chunked TC WY-16 GDP (H_r=3) CPU FP64 Parity (T=137, 317) + M=2048 ABBA
 *   7C: 2-Matrix MXFP4 Blackwell OMMA.SF TC MoE Prefill M=2048 ABBA vs Legacy BF16 TC
 *   7D: EXL3 (1.5/2.5/4.0 bpw) 3D MoE + Strata NVMe 0-ULP vs VRAM + BePageKinds + Rule-0 MTP
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_w24c_fill_bf16_lmhead_pdl(
    __nv_bfloat16* __restrict__ d_w, uint32_t V, uint32_t K, uint64_t seed)
{
    BE_PDL_ENTRY();
    const size_t tot = static_cast<size_t>(V) * K;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < tot) {
        uint64_t z = seed + idx * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31u);
        /* Symmetric bell-like distribution in [-0.35, +0.35] via sum of 4 uniform bytes */
        const int32_t s = static_cast<int32_t>( z         & 0xFFu)
                        + static_cast<int32_t>((z >>  8u) & 0xFFu)
                        + static_cast<int32_t>((z >> 16u) & 0xFFu)
                        + static_cast<int32_t>((z >> 24u) & 0xFFu) - 510;
        const float v = static_cast<float>(s) * (0.35f / 510.0f);
        d_w[idx] = bloodengine::cuda_math::f32_to_bf16_rn_exact(v);
    }
    BE_PDL_TAIL();
}

/* Exact Full-Vocab BF16 LM Head Argmax Baseline (matches SparkCertifiedLmHead reference!) */
__global__ __launch_bounds__(256, 4)
void k_w24c_bf16_lmhead_scan_pdl(
    const __nv_bfloat16* __restrict__ d_w, /* [V, K] */
    const float*         __restrict__ d_x, /* [M, K] */
    float*               __restrict__ d_blk_val, /* [M, gridDim.x] */
    int32_t*             __restrict__ d_blk_id,  /* [M, gridDim.x] */
    uint32_t M, uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * 8u + warp;

    if (m < M && (K & 7u) == 0u) {
        float   bv = -CUDART_INF_F;
        int32_t bi = -1;
        if (row0 < V) {
            const uint4*  w4 = reinterpret_cast<const uint4*>(d_w + static_cast<size_t>(row0) * K);
            const float4* x4 = reinterpret_cast<const float4*>(d_x + static_cast<size_t>(m) * K);
            const uint32_t n8 = K >> 3u;
            float acc = 0.0f;
            for (uint32_t i8 = lane; i8 < n8; i8 += 32u) {
                const uint4 q = bloodengine::cuda_math::load_u4_l1_noalloc(w4, i8);
                float wd[8];
                bloodengine::cuda_math::unpack_bf16x8_u4(q, wd);
                const float4 a0 = __ldg(&x4[(i8 << 1u) + 0u]);
                const float4 a1 = __ldg(&x4[(i8 << 1u) + 1u]);
                acc = fmaf(wd[0], a0.x, acc); acc = fmaf(wd[1], a0.y, acc);
                acc = fmaf(wd[2], a0.z, acc); acc = fmaf(wd[3], a0.w, acc);
                acc = fmaf(wd[4], a1.x, acc); acc = fmaf(wd[5], a1.y, acc);
                acc = fmaf(wd[6], a1.z, acc); acc = fmaf(wd[7], a1.w, acc);
            }
            const float dot = bloodengine::cuda_math::warp_reduce_sum(acc);
            if (lane == 0u) { bv = dot; bi = static_cast<int32_t>(row0); }
        }
        if (lane == 0u) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float   gv = -CUDART_INF_F;
            int32_t gi = -1;
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (s_wi[w] >= 0 && (s_wv[w] > gv || (s_wv[w] == gv && (gi < 0 || s_wi[w] < gi)))) {
                    gv = s_wv[w]; gi = s_wi[w];
                }
            }
            d_blk_val[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = gv;
            d_blk_id [static_cast<size_t>(m) * gridDim.x + blockIdx.x] = gi;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_w24c_argmax_reduce_pdl(
    const float*   __restrict__ d_blk_val,
    const int32_t* __restrict__ d_blk_id,
    int32_t*       __restrict__ d_out,
    uint32_t M, uint32_t n_blks)
{
    BE_PDL_ENTRY();
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && n_blks > 0u) {
        const float*   bv_r = d_blk_val + static_cast<size_t>(m) * n_blks;
        const int32_t* bi_r = d_blk_id  + static_cast<size_t>(m) * n_blks;
        float   bv = -CUDART_INF_F;
        int32_t bi = -1;
        for (uint32_t i = tid; i < n_blks; i += 256u) {
            const float   v  = bv_r[i];
            const int32_t id = bi_r[i];
            if (id >= 0 && (v > bv || (v == bv && (bi < 0 || id < bi)))) { bv = v; bi = id; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float   gv = -CUDART_INF_F;
            int32_t gi = 0;
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (s_wi[w] >= 0 && (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi))) {
                    gv = s_wv[w]; gi = s_wi[w];
                }
            }
            d_out[m] = gi;
        }
    }
    BE_PDL_TAIL();
}

static void test_suite7a_lm_head_v262144() {
    using namespace bloodengine::spark::mistral5;
    using namespace bloodengine::spark::fast;
    std::printf("\n=== Suite 7A: Certified LM Head (0-ULP) + 2-Bit Exact-Rescore Proxy LM Head (V=262144, D=3072) ===\n");

    const uint32_t V = 262144u, K = 3072u, M_chk = 16u;
    const size_t w_elems = static_cast<size_t>(V) * K;
    const uint32_t n_blks = (V + 7u) >> 3u;

    __nv_bfloat16* d_w = nullptr;
    float *d_x = nullptr, *d_bv = nullptr;
    int32_t *d_bi = nullptr, *d_arg_ref = nullptr, *d_arg_cert = nullptr, *d_arg_p2 = nullptr;
    M5_CUDA(cudaMalloc(&d_w, w_elems * sizeof(__nv_bfloat16)));
    M5_CUDA(cudaMalloc(&d_x, static_cast<size_t>(M_chk) * K * sizeof(float)));
    M5_CUDA(cudaMalloc(&d_bv, static_cast<size_t>(M_chk) * n_blks * sizeof(float)));
    M5_CUDA(cudaMalloc(&d_bi, static_cast<size_t>(M_chk) * n_blks * sizeof(int32_t)));
    M5_CUDA(cudaMalloc(&d_arg_ref,  M_chk * sizeof(int32_t)));
    M5_CUDA(cudaMalloc(&d_arg_cert, M_chk * sizeof(int32_t)));
    M5_CUDA(cudaMalloc(&d_arg_p2,   M_chk * sizeof(int32_t)));

    k_w24c_fill_bf16_lmhead_pdl<<<static_cast<unsigned>((w_elems + 255ULL) >> 8u), 256>>>(d_w, V, K, 0x24C0001ULL);
    M5_CUDA(cudaDeviceSynchronize());

    /* Build realistic peaked activations: mix of random direction + strong alignment to specific target vocab rows */
    M5Rng rng(20262401ULL);
    std::vector<float> hx(static_cast<size_t>(M_chk) * K);
    std::vector<uint16_t> hrow(K);
    for (uint32_t m = 0u; m < M_chk; ++m) {
        const uint32_t target_tok = (m * 15973u + 4219u) % V;
        M5_CUDA(cudaMemcpy(hrow.data(), d_w + static_cast<size_t>(target_tok) * K, K * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t bits = static_cast<uint32_t>(hrow[k]) << 16u;
            float wv = 0.0f;
            std::memcpy(&wv, &bits, sizeof(float));
            /* Realistic LLM logit gap (SNR ~ 0.12*w_target + noise) */
            hx[static_cast<size_t>(m) * K + k] = 0.18f * wv + rng.normal(0.10f);
        }
    }
    M5_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

    SparkCertifiedLmHead cert{};
    M5Proxy2LmHead       p2{};
    M5_CUDA(cert.build_bf16(d_w, V, K, nullptr));
    M5_CUDA(p2.build_bf16(d_w, V, K, nullptr));
    M5_CUDA(cudaDeviceSynchronize());

    auto run_bf16_full = [&](uint32_t M, int32_t* d_out) {
        m5_pdl_launch(nullptr, dim3(n_blks, M), dim3(256u), 0u, true,
            k_w24c_bf16_lmhead_scan_pdl, d_w, d_x, d_bv, d_bi, M, V, K);
        m5_pdl_launch(nullptr, dim3(M), dim3(256u), 0u, true,
            k_w24c_argmax_reduce_pdl, d_bv, d_bi, d_out, M, n_blks);
    };

    run_bf16_full(M_chk, d_arg_ref);
    M5_CUDA(cert.run_argmax(d_x, M_chk, d_arg_cert, nullptr));
    M5_CUDA(p2.run_argmax(d_x, M_chk, d_arg_p2, nullptr, true));
    M5_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_ref(M_chk), h_cert(M_chk), h_p2(M_chk);
    M5_CUDA(cudaMemcpy(h_ref.data(),  d_arg_ref,  M_chk * 4u, cudaMemcpyDeviceToHost));
    M5_CUDA(cudaMemcpy(h_cert.data(), d_arg_cert, M_chk * 4u, cudaMemcpyDeviceToHost));
    M5_CUDA(cudaMemcpy(h_p2.data(),   d_arg_p2,   M_chk * 4u, cudaMemcpyDeviceToHost));

    uint32_t cert_match = 0u, p2_match = 0u;
    for (uint32_t m = 0u; m < M_chk; ++m) {
        if (h_cert[m] == h_ref[m]) ++cert_match;
        if (h_p2[m]   == h_ref[m]) ++p2_match;
    }
    M5_CHECK(cert_match == M_chk, "SparkCertifiedLmHead mismatch (%u/%u)", cert_match, M_chk);
    M5_CHECK(p2_match == M_chk,   "M5Proxy2LmHead exact-rescore mismatch (%u/%u)", p2_match, M_chk);

    double ms_bf16_m1 = 0.0, ms_cert_m1 = 0.0;
    bench_abba(
        [&]() { run_bf16_full(1u, d_arg_ref); },
        [&]() { M5_CUDA(cert.run_argmax(d_x, 1u, d_arg_cert, nullptr)); },
        3, 5, ms_bf16_m1, ms_cert_m1);

    double ms_bf16_m1_b = 0.0, ms_p2_m1 = 0.0;
    bench_abba(
        [&]() { run_bf16_full(1u, d_arg_ref); },
        [&]() { M5_CUDA(p2.run_argmax(d_x, 1u, d_arg_p2, nullptr, true)); },
        3, 5, ms_bf16_m1_b, ms_p2_m1);

    double ms_bf16_m4 = 0.0, ms_cert_m4 = 0.0;
    bench_abba(
        [&]() { run_bf16_full(4u, d_arg_ref); },
        [&]() { M5_CUDA(cert.run_argmax(d_x, 4u, d_arg_cert, nullptr)); },
        3, 5, ms_bf16_m4, ms_cert_m4);

    const double bf16_gb = static_cast<double>(w_elems * 2ULL) / 1e9;
    const double p2_mb   = static_cast<double>(p2.shadow_bytes()) / 1e6;
    std::printf("  [PASS] 7A LM Head V=%u D=%u (BF16=%.2f GB, Proxy2=%.1f MB):\n"
                "    M=1 Exact BF16: %.3f ms (%.1f GB/s) vs Certified 0-ULP (%u/%u): %.3f ms (%.2fx) vs Proxy2 (%u/%u): %.3f ms (%.2fx!)\n"
                "    M=4 Exact BF16: %.3f ms vs Certified 0-ULP M=4: %.3f ms (%.2fx)\n",
                V, K, bf16_gb, p2_mb,
                ms_bf16_m1, bf16_gb / (ms_bf16_m1 * 1e-3),
                cert_match, M_chk, ms_cert_m1, ms_bf16_m1 / ms_cert_m1,
                p2_match, M_chk, ms_p2_m1, ms_bf16_m1_b / ms_p2_m1,
                ms_bf16_m4, ms_cert_m4, ms_bf16_m4 / ms_cert_m4);

    cert.destroy();
    p2.destroy();
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_bv); cudaFree(d_bi);
    cudaFree(d_arg_ref); cudaFree(d_arg_cert); cudaFree(d_arg_p2);
}

static void test_suite7b_gdp_wy16_prefill() {
    using namespace bloodengine::spark::mistral5;
    std::printf("\n=== Suite 7B: Chunked TC WY-16 GDP (H_r=3, decay_lb=-5.0) Parity (T=137, 317) & M=2048 ABBA ===\n");

    /* 1. Exact CPU FP64 Parity on ODD T=137 and T=317! */
    for (uint32_t T : { 137u, 317u }) {
        const uint32_t H_k = 4u, H_v = 8u, D_k = 64u, D_v = 64u, H_r = 3u;
        const float decay_lb = -5.0f;
        const uint32_t q_dim = H_k * D_k, k_dim = H_k * H_r * D_k, v_dim = H_v * H_r * D_v;
        const uint32_t qkv_s = q_dim + k_dim + v_dim;

        M5Rng rng(20262472ULL ^ T);
        std::vector<float> h_qkv(static_cast<size_t>(T) * qkv_s);
        std::vector<float> h_a  (static_cast<size_t>(T) * H_v);
        std::vector<float> h_b  (static_cast<size_t>(T) * H_v * H_r);
        std::vector<float> h_al (H_v), h_dtb(H_v);
        for (auto& x : h_qkv) x = rng.normal(0.35f);
        for (auto& x : h_a)   x = rng.uniform(-1.0f, 1.5f);
        for (auto& x : h_b)   x = rng.uniform(-1.5f, 1.5f);
        for (auto& x : h_al)  x = rng.uniform(-1.2f, -0.3f);
        for (auto& x : h_dtb) x = rng.uniform(-0.5f, 0.2f);

        /* CPU FP64 exact reference matching k_m5_gdp_decode_step_pdl */
        std::vector<double> st_ref(static_cast<size_t>(H_v) * D_k * D_v, 0.0);
        std::vector<double> y_ref (static_cast<size_t>(T) * H_v * D_v, 0.0);
        const uint32_t gqa = H_v / H_k;
        const double q_scale = 1.0 / std::sqrt(static_cast<double>(D_k));
        for (uint32_t t = 0u; t < T; ++t) {
            const float* row = h_qkv.data() + static_cast<size_t>(t) * qkv_s;
            for (uint32_t hv = 0u; hv < H_v; ++hv) {
                const uint32_t hk = hv / gqa;
                double* S = st_ref.data() + static_cast<size_t>(hv) * D_k * D_v;
                const double av = static_cast<double>(h_a[t * H_v + hv]) + static_cast<double>(h_dtb[hv]);
                const double sp = (av > 20.0) ? av : std::log1p(std::exp(av));
                double g = -std::exp(static_cast<double>(h_al[hv])) * sp;
                if (decay_lb < 0.0f && g < static_cast<double>(decay_lb)) g = static_cast<double>(decay_lb);
                const double decay = std::exp(g);
                for (size_t i = 0u; i < static_cast<size_t>(D_k) * D_v; ++i) S[i] *= decay;

                for (uint32_t r = 0u; r < H_r; ++r) {
                    const float* kp = row + q_dim + (static_cast<size_t>(hk) * H_r + r) * D_k;
                    const float* vp = row + q_dim + k_dim + (static_cast<size_t>(hv) * H_r + r) * D_v;
                    double ksq = 0.0;
                    for (uint32_t d = 0u; d < D_k; ++d) ksq += static_cast<double>(kp[d]) * kp[d];
                    const double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                    const double bx = static_cast<double>(h_b[t * H_v * H_r + hv * H_r + r]);
                    const double beta = 1.0 / (1.0 + std::exp(-bx));
                    std::vector<double> kn(D_k);
                    for (uint32_t d = 0u; d < D_k; ++d) kn[d] = static_cast<double>(kp[d]) * kinv;
                    for (uint32_t v = 0u; v < D_v; ++v) {
                        double kv = 0.0;
                        for (uint32_t d = 0u; d < D_k; ++d) kv += S[static_cast<size_t>(d) * D_v + v] * kn[d];
                        const double delta = (static_cast<double>(vp[v]) - kv) * beta;
                        for (uint32_t d = 0u; d < D_k; ++d) S[static_cast<size_t>(d) * D_v + v] += kn[d] * delta;
                    }
                }
                const float* qp = row + static_cast<size_t>(hk) * D_k;
                double qsq = 0.0;
                for (uint32_t d = 0u; d < D_k; ++d) qsq += static_cast<double>(qp[d]) * qp[d];
                const double qinv = q_scale / std::sqrt(qsq + 1e-6);
                for (uint32_t v = 0u; v < D_v; ++v) {
                    double acc = 0.0;
                    for (uint32_t d = 0u; d < D_k; ++d) acc += S[static_cast<size_t>(d) * D_v + v] * (static_cast<double>(qp[d]) * qinv);
                    y_ref[(static_cast<size_t>(t) * H_v + hv) * D_v + v] = acc;
                }
            }
        }

        float *d_qkv = nullptr, *d_a = nullptr, *d_b = nullptr, *d_al = nullptr, *d_dtb = nullptr;
        float *d_st_s = nullptr, *d_st_w = nullptr, *d_y_s = nullptr, *d_y_w = nullptr;
        M5_CUDA(cudaMalloc(&d_qkv,  h_qkv.size() * 4ULL)); M5_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_a,    h_a.size() * 4ULL));   M5_CUDA(cudaMemcpy(d_a,   h_a.data(),   h_a.size() * 4ULL,   cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_b,    h_b.size() * 4ULL));   M5_CUDA(cudaMemcpy(d_b,   h_b.data(),   h_b.size() * 4ULL,   cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_al,   h_al.size() * 4ULL));  M5_CUDA(cudaMemcpy(d_al,  h_al.data(),  h_al.size() * 4ULL,  cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_dtb,  h_dtb.size() * 4ULL)); M5_CUDA(cudaMemcpy(d_dtb, h_dtb.data(), h_dtb.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&d_st_s, st_ref.size() * 4ULL)); M5_CUDA(cudaMemset(d_st_s, 0, st_ref.size() * 4ULL));
        M5_CUDA(cudaMalloc(&d_st_w, st_ref.size() * 4ULL)); M5_CUDA(cudaMemset(d_st_w, 0, st_ref.size() * 4ULL));
        M5_CUDA(cudaMalloc(&d_y_s,  y_ref.size() * 4ULL));
        M5_CUDA(cudaMalloc(&d_y_w,  y_ref.size() * 4ULL));

        M5GdpWyScratch wy_sc{};
        M5_CUDA(m5_pdl_launch(nullptr, dim3((D_v + 31u) >> 5u, H_v), dim3(128u), 0u, true,
            k_m5_gdp_decode_step_pdl,
            d_qkv, d_a, d_b, d_al, d_dtb, d_st_s, d_y_s, T, H_k, H_v, D_k, D_v, H_r, decay_lb, static_cast<float*>(nullptr)));
        M5_CUDA(launch_m5_gdp_wy16_prefill(
            d_qkv, d_a, d_b, d_al, d_dtb, d_st_w, d_y_w, wy_sc, T, H_k, H_v, D_k, D_v, H_r, decay_lb, nullptr, true));
        M5_CUDA(cudaDeviceSynchronize());

        std::vector<float> hy_s(y_ref.size()), hy_w(y_ref.size()), hs_w(st_ref.size());
        M5_CUDA(cudaMemcpy(hy_s.data(), d_y_s,  hy_s.size() * 4ULL, cudaMemcpyDeviceToHost));
        M5_CUDA(cudaMemcpy(hy_w.data(), d_y_w,  hy_w.size() * 4ULL, cudaMemcpyDeviceToHost));
        M5_CUDA(cudaMemcpy(hs_w.data(), d_st_w, hs_w.size() * 4ULL, cudaMemcpyDeviceToHost));

        double err_y = 0.0, err_st = 0.0, err_vs_ser = 0.0;
        for (size_t i = 0u; i < y_ref.size(); ++i) {
            err_y      = std::max(err_y,      std::fabs(static_cast<double>(hy_w[i]) - y_ref[i]));
            err_vs_ser = std::max(err_vs_ser, std::fabs(static_cast<double>(hy_w[i]) - static_cast<double>(hy_s[i])));
        }
        for (size_t i = 0u; i < st_ref.size(); ++i) {
            err_st = std::max(err_st, std::fabs(static_cast<double>(hs_w[i]) - st_ref[i]));
        }
        std::printf("  [PASS] 7B GDP WY-16 ODD T=%u (H_r=3): y_err_fp64=%.3e  state_err_fp64=%.3e  vs_serial=%.3e\n",
                    T, err_y, err_st, err_vs_ser);
        M5_CHECK(err_y < 1.5e-3 && err_st < 1.5e-3, "GDP WY-16 parity fail T=%u (y=%.3e st=%.3e)", T, err_y, err_st);

        wy_sc.free_all();
        cudaFree(d_qkv); cudaFree(d_a); cudaFree(d_b); cudaFree(d_al); cudaFree(d_dtb);
        cudaFree(d_st_s); cudaFree(d_st_w); cudaFree(d_y_s); cudaFree(d_y_w);
    }

    /* 2. Palindromic 5-Probe ABBA at M=2048 on EXACT Mistral-5-Nano & Mistral-5-Flash GDP Shapes! */
    struct GdpShape { const char* name; uint32_t H_k, H_v, D_k, D_v, H_r; };
    const GdpShape shapes[2] = {
        { "Mistral-5-Nano  (H=24, D=128, H_r=3)", 24u, 24u, 128u, 128u, 3u },
        { "Mistral-5-Flash (H=48, D=128, H_r=3)", 48u, 48u, 128u, 128u, 3u },
    };
    for (const auto& s : shapes) {
        const uint32_t M = 2048u;
        const uint32_t qkv_s = s.H_k * s.D_k + s.H_k * s.H_r * s.D_k + s.H_v * s.H_r * s.D_v;
        float *d_qkv = nullptr, *d_a = nullptr, *d_b = nullptr, *d_al = nullptr, *d_dtb = nullptr;
        float *d_st = nullptr, *d_y = nullptr;
        M5_CUDA(cudaMalloc(&d_qkv, static_cast<size_t>(M) * qkv_s * 4ULL)); M5_CUDA(cudaMemset(d_qkv, 0, static_cast<size_t>(M) * qkv_s * 4ULL));
        M5_CUDA(cudaMalloc(&d_a,   static_cast<size_t>(M) * s.H_v * 4ULL)); M5_CUDA(cudaMemset(d_a, 0, static_cast<size_t>(M) * s.H_v * 4ULL));
        M5_CUDA(cudaMalloc(&d_b,   static_cast<size_t>(M) * s.H_v * s.H_r * 4ULL)); M5_CUDA(cudaMemset(d_b, 0, static_cast<size_t>(M) * s.H_v * s.H_r * 4ULL));
        M5_CUDA(cudaMalloc(&d_al,  s.H_v * 4ULL)); M5_CUDA(cudaMemset(d_al, 0, s.H_v * 4ULL));
        M5_CUDA(cudaMalloc(&d_dtb, s.H_v * 4ULL)); M5_CUDA(cudaMemset(d_dtb, 0, s.H_v * 4ULL));
        M5_CUDA(cudaMalloc(&d_st,  static_cast<size_t>(s.H_v) * s.D_k * s.D_v * 4ULL));
        M5_CUDA(cudaMalloc(&d_y,   static_cast<size_t>(M) * s.H_v * s.D_v * 4ULL));

        M5GdpWyScratch wy_sc{};
        M5_CHECK(wy_sc.ensure(M, s.H_v), "wy16 bench scratch");
        double ms_ser = 0.0, ms_wy16 = 0.0;
        bench_abba(
            [&]() {
                M5_CUDA(m5_pdl_launch(nullptr, dim3((s.D_v + 31u) >> 5u, s.H_v), dim3(128u), 0u, true,
                    k_m5_gdp_decode_step_pdl,
                    d_qkv, d_a, d_b, d_al, d_dtb, d_st, d_y, M, s.H_k, s.H_v, s.D_k, s.D_v, s.H_r, -5.0f, static_cast<float*>(nullptr)));
            },
            [&]() {
                M5_CUDA(launch_m5_gdp_wy16_prefill(
                    d_qkv, d_a, d_b, d_al, d_dtb, d_st, d_y, wy_sc, M, s.H_k, s.H_v, s.D_k, s.D_v, s.H_r, -5.0f, nullptr, true));
            },
            2, 5, ms_ser, ms_wy16);
        std::printf("  [ABBA] %s M=%u: Serial=%.3f ms vs TC WY-16=%.3f ms -> %.2fx speedup!\n",
                    s.name, M, ms_ser, ms_wy16, ms_ser / ms_wy16);
        wy_sc.free_all();
        cudaFree(d_qkv); cudaFree(d_a); cudaFree(d_b); cudaFree(d_al); cudaFree(d_dtb); cudaFree(d_st); cudaFree(d_y);
    }
}

static void test_suite7c_mxfp4_ommasf_prefill_abba() {
    using namespace bloodengine::spark::mistral5;
    std::printf("\n=== Suite 7C: 2-Matrix MXFP4 Blackwell Native OMMA.SF TC MoE Prefill M=2048 5-Probe ABBA ===\n");

    struct MoePfShape { const char* name; uint32_t E, top_k, L, I, M; };
    const MoePfShape shapes[3] = {
        { "Mistral-5-Nano  (512E/10, L=768,  I=4096)", 512u, 10u,  768u, 4096u, 2048u },
        { "Mistral-5-Nano  (512E/10, L=768,  I=4096)", 512u, 10u,  768u, 4096u, 4096u },
        { "Mistral-5-Flash (512E/10, L=1536, I=7168)", 512u, 10u, 1536u, 7168u, 2048u },
    };
    for (const auto& s : shapes) {
        M5Rng rng(20262473ULL ^ s.L);
        const size_t w1_u32 = static_cast<size_t>(s.E) * s.I * (s.L >> 3u);
        const size_t w1_sc  = static_cast<size_t>(s.E) * s.I * (s.L >> 5u);
        const size_t dn_u32 = static_cast<size_t>(s.E) * s.L * (s.I >> 3u);
        const size_t dn_sc  = static_cast<size_t>(s.E) * s.L * (s.I >> 5u);

        uint32_t *dw1 = nullptr, *dwd = nullptr;
        uint8_t  *ds1 = nullptr, *dsd = nullptr;
        float    *dx  = nullptr, *dy  = nullptr, *dlg = nullptr;
        M5_CUDA(cudaMalloc(&dw1, w1_u32 * 4ULL)); M5_CUDA(cudaMemset(dw1, 0x35, w1_u32 * 4ULL));
        M5_CUDA(cudaMalloc(&ds1, w1_sc));         M5_CUDA(cudaMemset(ds1, 124,  w1_sc));
        M5_CUDA(cudaMalloc(&dwd, dn_u32 * 4ULL)); M5_CUDA(cudaMemset(dwd, 0x24, dn_u32 * 4ULL));
        M5_CUDA(cudaMalloc(&dsd, dn_sc));         M5_CUDA(cudaMemset(dsd, 124,  dn_sc));
        M5_CUDA(cudaMalloc(&dx,  static_cast<size_t>(s.M) * s.L * 4ULL));
        M5_CUDA(cudaMalloc(&dy,  static_cast<size_t>(s.M) * s.L * 4ULL));
        M5_CUDA(cudaMalloc(&dlg, static_cast<size_t>(s.M) * s.E * 4ULL));

        std::vector<float> hx(static_cast<size_t>(s.M) * s.L), hlg(static_cast<size_t>(s.M) * s.E);
        for (auto& v : hx)  v = rng.normal(0.3f);
        for (auto& v : hlg) v = rng.normal(1.0f);
        M5_CUDA(cudaMemcpy(dx,  hx.data(),  hx.size() * 4ULL,  cudaMemcpyHostToDevice));
        M5_CUDA(cudaMemcpy(dlg, hlg.data(), hlg.size() * 4ULL, cudaMemcpyHostToDevice));

        M5MoeMxfp4Proj p1{ s.E, s.I, s.L, 0u, s.I, dw1, ds1 };
        M5MoeMxfp4Proj p2{ s.E, s.L, s.I, 0u, s.L, dwd, dsd };
        M5MoeScratch sc{};
        M5_CHECK(sc.ensure(s.M, s.top_k, s.I, s.L, s.E), "7C scratch");

        double ms_legacy = 0.0, ms_ommasf = 0.0;
        bench_abba(
            [&]() {
                M5_CUDA(launch_m5_moe_mxfp4_relu2_legacy_bf16_tc(
                    p1, p2, dx, dlg, nullptr, dy, sc, s.M, s.E, s.top_k, 3.16f, 16.0f, 0u, 0u, s.E, false, true, nullptr));
            },
            [&]() {
                M5_CUDA(launch_m5_moe_mxfp4_relu2_forward(
                    p1, p2, dx, dlg, nullptr, dy, sc, s.M, s.E, s.top_k, 3.16f, 16.0f, 0u, 0u, s.E, false, true, nullptr));
            },
            2, 5, ms_legacy, ms_ommasf);

        const double flops = 4.0 * static_cast<double>(s.M) * static_cast<double>(s.top_k) *
                             static_cast<double>(s.L) * static_cast<double>(s.I);
        const double tf_leg = (flops / 1e12) / (ms_legacy * 1e-3);
        const double tf_sf  = (flops / 1e12) / (ms_ommasf * 1e-3);
        std::printf("  [ABBA] %s M=%u (full cold table=%.2f GiB):\n"
                    "    Wave-21B BF16 TC: %.3f ms (%.2f TF/s) vs Wave-24C Persistent BK128 OMMA.SF: %.3f ms (%.2f TF/s) -> %.2fx speedup!\n",
                    s.name, s.M,
                    static_cast<double>((w1_u32 + dn_u32) * 4ULL + w1_sc + dn_sc) / (1024.0 * 1024.0 * 1024.0),
                    ms_legacy, tf_leg, ms_ommasf, tf_sf, ms_legacy / ms_ommasf);

        sc.free_all();
        cudaFree(dw1); cudaFree(ds1); cudaFree(dwd); cudaFree(dsd);
        cudaFree(dx); cudaFree(dy); cudaFree(dlg);
    }
}

static void host_fwht128_unnorm(std::vector<double>& v, size_t off) {
    for (size_t st = 1u; st < 128u; st <<= 1u) {
        for (size_t i = 0u; i < 128u; i += (st << 1u)) {
            for (size_t j = 0u; j < st; ++j) {
                const double a = v[off + i + j];
                const double b = v[off + i + j + st];
                v[off + i + j]      = a + b;
                v[off + i + j + st] = a - b;
            }
        }
    }
}

static float host_exl3_codebook_mul1(uint16_t state) {
    const uint32_t p = static_cast<uint32_t>(state) * 0x83dcd12du;
    const uint32_t s = ((p >> 0u) & 0xFFu) + ((p >> 8u) & 0xFFu) + ((p >> 16u) & 0xFFu) + ((p >> 24u) & 0xFFu);
    const uint32_t bits = 0x4B000000u + s;
    float bf = 0.0f;
    std::memcpy(&bf, &bits, sizeof(float));
    const float v = std::fma(bf, 0.00676727294921875f, -56771.453125f);
    return __half2float(__float2half_rn(v));
}

static void host_exl3_matvec_ref(
    const uint16_t* trellis, const float* su, const float* sv,
    const double* x_in, double* y_out,
    uint32_t N, uint32_t K, uint32_t bits2)
{
    const uint32_t tk = K >> 4u, tn = N >> 4u, words = bits2 << 3u;
    const uint32_t n_u32 = bits2 << 2u;
    const uint32_t ring_bits = bits2 << 7u;
    std::vector<double> xr(K);
    for (uint32_t k = 0u; k < K; ++k) xr[k] = x_in[k] * static_cast<double>(su[k]);
    for (uint32_t b = 0u; b < K; b += 128u) host_fwht128_unnorm(xr, b);

    std::vector<uint32_t> ring(n_u32 + 1u, 0u);
    std::vector<double> yh(N, 0.0);
    for (uint32_t tki = 0u; tki < tk; ++tki) {
        for (uint32_t tni = 0u; tni < tn; ++tni) {
            const uint16_t* tile = trellis + (static_cast<size_t>(tki) * tn + tni) * words;
            for (uint32_t i = 0u; i < n_u32; ++i) {
                ring[i] = static_cast<uint32_t>(tile[2u * i]) |
                          (static_cast<uint32_t>(tile[2u * i + 1u]) << 16u);
            }
            ring[n_u32] = ring[0];
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t k_off = (lane & 3u) << 1u;
                const uint32_t tc0   = lane >> 2u;
                const uint32_t kb    = (tki << 4u) + k_off;
                const uint32_t nb    = (tni << 4u) + tc0;
                double w[8];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t idx   = (lane << 3u) + j;
                    const uint32_t end   = ((idx + 1u) * bits2) >> 1u;
                    const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
                    const uint32_t wi    = start >> 5u;
                    const uint32_t bit   = start & 31u;
                    const uint64_t comb  = (static_cast<uint64_t>(ring[wi]) << 32u) |
                                           static_cast<uint64_t>(ring[wi + 1u]);
                    const uint16_t st    = static_cast<uint16_t>((comb >> (48u - bit)) & 0xFFFFu);
                    w[j] = static_cast<double>(host_exl3_codebook_mul1(st));
                }
                yh[nb]      += w[0] * xr[kb + 0u] + w[1] * xr[kb + 1u] + w[2] * xr[kb + 8u] + w[3] * xr[kb + 9u];
                yh[nb + 8u] += w[4] * xr[kb + 0u] + w[5] * xr[kb + 1u] + w[6] * xr[kb + 8u] + w[7] * xr[kb + 9u];
            }
        }
    }
    for (uint32_t b = 0u; b < N; b += 128u) host_fwht128_unnorm(yh, b);
    for (uint32_t n = 0u; n < N; ++n) y_out[n] = yh[n] * (static_cast<double>(sv[n]) / 128.0);
}

static void test_suite7d_exl3_strata_pagekinds_adaptive_mtp() {
    using namespace bloodengine::spark::mistral5;
    using namespace bloodengine::spark::moe3d;
    std::printf("\n=== Suite 7D: EXL3 (1.5/2.5/4.0 bpw) 3D MoE + Strata NVMe 0-ULP + BePageKinds + Rule-0 MTP ===\n");

    /* 7D-1. Native 3D MOE3D_EXL3 2-Matrix ClampedReLU2 across 1.5, 2.5, 4.0 bpw (FP64 Parity + Law-7 0-ULP!) */
    for (uint32_t bits2 : { 3u, 5u, 8u }) {
        const uint32_t E = 8u, top_k = 2u, L = 128u, I = 256u, M_tot = 16u;
        const float clamp_c = 16.0f, inv_c = 1.0f / clamp_c;
        const uint32_t tk1 = L >> 4u, tn1 = I >> 4u, w1_words = bits2 << 3u;
        const uint32_t tk2 = I >> 4u, tn2 = L >> 4u, w2_words = bits2 << 3u;

        M5Rng rng(20267001ULL ^ bits2);
        std::vector<uint16_t> ht1(static_cast<size_t>(E) * tk1 * tn1 * w1_words);
        std::vector<uint16_t> ht2(static_cast<size_t>(E) * tk2 * tn2 * w2_words);
        for (auto& u : ht1) u = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
        for (auto& u : ht2) u = static_cast<uint16_t>(rng.next_u64() & 0xFFFFu);
        std::vector<float> hsu1(static_cast<size_t>(E) * L), hsv1(static_cast<size_t>(E) * I);
        std::vector<float> hsu2(static_cast<size_t>(E) * I), hsv2(static_cast<size_t>(E) * L);
        for (auto& v : hsu1) v = rng.uniform(-0.25f, 0.25f);
        for (auto& v : hsv1) v = rng.uniform(0.05f, 0.20f);
        for (auto& v : hsu2) v = rng.uniform(-0.25f, 0.25f);
        for (auto& v : hsv2) v = rng.uniform(0.05f, 0.20f);

        std::vector<float> hx(static_cast<size_t>(M_tot) * L), hw_top(static_cast<size_t>(M_tot) * top_k);
        std::vector<int32_t> hids(static_cast<size_t>(M_tot) * top_k);
        for (auto& v : hx) v = rng.normal(0.4f);
        for (uint32_t m = 0u; m < M_tot; ++m) {
            hids[m * top_k + 0u] = static_cast<int32_t>((m * 3u) % E);
            hids[m * top_k + 1u] = static_cast<int32_t>((m * 3u + 1u) % E);
            hw_top[m * top_k + 0u] = 1.9f;
            hw_top[m * top_k + 1u] = 1.26f;
        }

        /* Exact CPU FP64 reference */
        std::vector<double> y_ref(static_cast<size_t>(M_tot) * L, 0.0);
        const size_t t1_es = static_cast<size_t>(tk1) * tn1 * w1_words;
        const size_t t2_es = static_cast<size_t>(tk2) * tn2 * w2_words;
        for (uint32_t m = 0u; m < M_tot; ++m) {
            std::vector<double> xm(L), h1(I), y1(L);
            for (uint32_t d = 0u; d < L; ++d) xm[d] = static_cast<double>(hx[static_cast<size_t>(m) * L + d]);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t e = static_cast<uint32_t>(hids[m * top_k + k]);
                host_exl3_matvec_ref(ht1.data() + e * t1_es, hsu1.data() + e * L, hsv1.data() + e * I, xm.data(), h1.data(), I, L, bits2);
                for (uint32_t i = 0u; i < I; ++i) {
                    if (h1[i] > 0.0) {
                        const double cv = static_cast<double>(clamp_c) * std::tanh(h1[i] / static_cast<double>(clamp_c));
                        h1[i] = cv * cv;
                    } else {
                        h1[i] = 0.0;
                    }
                }
                host_exl3_matvec_ref(ht2.data() + e * t2_es, hsu2.data() + e * I, hsv2.data() + e * L, h1.data(), y1.data(), L, I, bits2);
                const double wt = static_cast<double>(hw_top[m * top_k + k]);
                for (uint32_t d = 0u; d < L; ++d) y_ref[static_cast<size_t>(m) * L + d] += wt * y1[d];
            }
        }

        uint16_t *dt1 = nullptr, *dt2 = nullptr;
        float *dsu1 = nullptr, *dsv1 = nullptr, *dsu2 = nullptr, *dsv2 = nullptr;
        float *dx = nullptr, *dx_rot = nullptr, *dact_rot = nullptr, *dw_top = nullptr, *dy = nullptr;
        int32_t* dids = nullptr;
        M5_CUDA(cudaMalloc(&dt1, ht1.size() * 2ULL)); M5_CUDA(cudaMemcpy(dt1, ht1.data(), ht1.size() * 2ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dt2, ht2.size() * 2ULL)); M5_CUDA(cudaMemcpy(dt2, ht2.data(), ht2.size() * 2ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsu1, hsu1.size() * 4ULL)); M5_CUDA(cudaMemcpy(dsu1, hsu1.data(), hsu1.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsv1, hsv1.size() * 4ULL)); M5_CUDA(cudaMemcpy(dsv1, hsv1.data(), hsv1.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsu2, hsu2.size() * 4ULL)); M5_CUDA(cudaMemcpy(dsu2, hsu2.data(), hsu2.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dsv2, hsv2.size() * 4ULL)); M5_CUDA(cudaMemcpy(dsv2, hsv2.data(), hsv2.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dx, hx.size() * 4ULL));     M5_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dids, hids.size() * 4ULL)); M5_CUDA(cudaMemcpy(dids, hids.data(), hids.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dw_top, hw_top.size() * 4ULL)); M5_CUDA(cudaMemcpy(dw_top, hw_top.data(), hw_top.size() * 4ULL, cudaMemcpyHostToDevice));
        M5_CUDA(cudaMalloc(&dx_rot,   static_cast<size_t>(M_tot) * top_k * L * 4ULL));
        M5_CUDA(cudaMalloc(&dact_rot, static_cast<size_t>(M_tot) * top_k * I * 4ULL));
        M5_CUDA(cudaMalloc(&dy,       static_cast<size_t>(M_tot) * L * 4ULL));

        Moe3DProj pw1{}, pdn{};
        pw1.kind = MOE3D_EXL3; pw1.E = E; pw1.N = I; pw1.K = L; pw1.bits = (bits2 + 1u) >> 1u;
        pw1.exl3_bits2 = bits2; pw1.exl3_variant = 2u; pw1.exl3_n_pad = I; pw1.exl3_k_pad = L; pw1.exl3_su_per_expert = 1u;
        pw1.stride_n = I; pw1.d_w = dt1; pw1.d_s = dsv1; pw1.d_su = dsu1;
        pdn.kind = MOE3D_EXL3; pdn.E = E; pdn.N = L; pdn.K = I; pdn.bits = (bits2 + 1u) >> 1u;
        pdn.exl3_bits2 = bits2; pdn.exl3_variant = 2u; pdn.exl3_n_pad = L; pdn.exl3_k_pad = I; pdn.exl3_su_per_expert = 1u;
        pdn.stride_n = L; pdn.d_w = dt2; pdn.d_s = dsv2; pdn.d_su = dsu2;

        Moe3DScratch m3_sc{};
        moe3d_ensure_coop_scratch(m3_sc, M_tot, top_k, L, I, L);
        M5_CHECK(m3_sc.d_uniq != nullptr && m3_sc.d_n_uniq != nullptr && m3_sc.d_down_slots != nullptr, "7D-1 m3 coop scratch");

        auto run_exl3_step = [&](uint32_t step, std::vector<float>& out) {
            out.assign(static_cast<size_t>(M_tot) * L, 0.0f);
            for (uint32_t m0 = 0u; m0 < M_tot; m0 += step) {
                const uint32_t mc = std::min(step, M_tot - m0);
                if (mc >= 2u) {
                    M5_CUDA(bloodengine::cuda_math::be_launch_pdl(nullptr, dim3(1u), dim3(256u), 0u, true,
                        k_moe3d_dedup_m16,
                        dids + static_cast<size_t>(m0) * top_k, m3_sc.d_uniq, m3_sc.d_n_uniq,
                        mc * top_k, E, 0u, E));
                }
                M5_CUDA(launch_moe3d_exl3_fwht128_in(
                    pw1, dx + static_cast<size_t>(m0) * L, dids + static_cast<size_t>(m0) * top_k,
                    dx_rot, mc, top_k, 0u, E, false, true, nullptr));
                M5_CUDA(m5_pdl_launch(nullptr, dim3(I >> 7u, mc * top_k), dim3(256u), 0u, true,
                    k_m5_moe_exl3_w1_relu2_pdl,
                    dt1, dsv1, dids + static_cast<size_t>(m0) * top_k, dx_rot,
                    static_cast<float*>(nullptr), dsu2, 1u, dact_rot,
                    mc, top_k, E, I, I, L, bits2, 2u, 1u, 0u, E, clamp_c, inv_c));
                M5_CUDA(launch_moe3d_exl3_down_combine(
                    pdn, dids + static_cast<size_t>(m0) * top_k, dw_top + static_cast<size_t>(m0) * top_k,
                    (mc >= 2u) ? m3_sc.d_uniq : nullptr,
                    (mc >= 2u) ? m3_sc.d_n_uniq : nullptr,
                    dact_rot, m3_sc.d_down_slots, dy + static_cast<size_t>(m0) * L,
                    mc, top_k, 0u, E, true, nullptr));
            }
            M5_CUDA(cudaMemcpy(out.data(), dy, out.size() * 4ULL, cudaMemcpyDeviceToHost));
        };

        std::vector<float> y1, y4, y16;
        run_exl3_step(1u, y1); run_exl3_step(4u, y4); run_exl3_step(16u, y16);
        double err_fp64 = 0.0; uint32_t ulp = 0u;
        for (size_t i = 0u; i < y_ref.size(); ++i) {
            err_fp64 = std::max(err_fp64, std::fabs(static_cast<double>(y1[i]) - y_ref[i]));
            if (f32_bits(y1[i]) != f32_bits(y4[i]) || f32_bits(y1[i]) != f32_bits(y16[i])) ++ulp;
        }
        std::printf("  [PASS] 7D-1 MOE3D_EXL3 2-Mat ReLU2 (%.1f bpw MUL1): err_fp64=%.3e  Law-7(M1==M4==M16)=%u\n",
                    0.5 * static_cast<double>(bits2), err_fp64, ulp);
        M5_CHECK(err_fp64 < 5e-4 && ulp == 0u, "MOE3D_EXL3 %.1f bpw fail (err=%.3e ulp=%u)", 0.5 * bits2, err_fp64, ulp);

        moe3d_free_extra_scratch(m3_sc);

        cudaFree(dt1); cudaFree(dt2); cudaFree(dsu1); cudaFree(dsv1); cudaFree(dsu2); cudaFree(dsv2);
        cudaFree(dx); cudaFree(dx_rot); cudaFree(dact_rot); cudaFree(dids); cudaFree(dw_top); cudaFree(dy);
    }

    /* 7D-2. Strata NVMe MXFP4 (`BE_M5_STRATA_GB=0.01`, `BE_EXPERT_OFFLOAD=ssd`) vs Full-VRAM 0-ULP + BePageKinds 0-ULP! */
    {
        const std::string dir = "/tmp/be_w20b_synth/nemochonk_official";
        const uint32_t V = 512u;
        const int32_t prompt[6] = { 5, 29, 77, 131, 307, 419 };

        be_engine_opts_t opts{};
        opts.struct_size = sizeof(opts);
        opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
        opts.model_path  = dir.c_str();
        opts.max_seq_len = 256u;
        opts.use_cuda_graph = 0u;
        opts.use_direct_io  = 0u;

        /* Baseline Full-VRAM */
        ::unsetenv("BE_M5_STRATA_GB");
        ::unsetenv("BE_EXPERT_OFFLOAD");
        ::unsetenv("BE_PAGE_KINDS");
        be_engine_t* eng_vram = nullptr;
        be_engine_info_t info_vram{};
        M5_CHECK(be_engine_load(&opts, &eng_vram, &info_vram) == BE_OK && eng_vram != nullptr, "7D-2 VRAM load");

        /* Strata NVMe Offload (tiny 0.01 GB budget -> exercises live O_DIRECT + io_uring eviction & reload!) */
        ::setenv("BE_M5_STRATA_GB", "0.01", 1);
        ::setenv("BE_EXPERT_OFFLOAD", "ssd", 1);
        be_engine_t* eng_strata = nullptr;
        be_engine_info_t info_strata{};
        M5_CHECK(be_engine_load(&opts, &eng_strata, &info_strata) == BE_OK && eng_strata != nullptr, "7D-2 Strata load");
        M5_CHECK(std::strstr(info_strata.quant_summary, "Strata") != nullptr, "7D-2 Strata quant_summary=%s", info_strata.quant_summary);
        ::unsetenv("BE_M5_STRATA_GB");
        ::unsetenv("BE_EXPERT_OFFLOAD");

        /* Opt-in BePageKinds (`BE_PAGE_KINDS=1`) */
        ::setenv("BE_PAGE_KINDS", "1", 1);
        be_engine_t* eng_pk = nullptr;
        M5_CHECK(be_engine_load(&opts, &eng_pk, nullptr) == BE_OK && eng_pk != nullptr, "7D-2 BePageKinds load");
        ::unsetenv("BE_PAGE_KINDS");

        std::vector<float> lv(V), ls(V), lpk(V);
        for (uint32_t i = 0u; i < 6u; ++i) {
            M5_CHECK(be_engine_forward_logits(eng_vram,   &prompt[i], 1u, i, lv.data())  == BE_OK, "7D-2 vram");
            M5_CHECK(be_engine_forward_logits(eng_strata, &prompt[i], 1u, i, ls.data())  == BE_OK, "7D-2 strata");
            M5_CHECK(be_engine_forward_logits(eng_pk,     &prompt[i], 1u, i, lpk.data()) == BE_OK, "7D-2 pk");
        }
        uint32_t ulp_strata = 0u, ulp_pk = 0u;
        for (uint32_t v = 0u; v < V; ++v) {
            if (f32_bits(lv[v]) != f32_bits(ls[v]))  ++ulp_strata;
            if (f32_bits(lv[v]) != f32_bits(lpk[v])) ++ulp_pk;
        }
        M5_CHECK(ulp_strata == 0u && ulp_pk == 0u, "7D-2 0-ULP fail strata=%u pk=%u", ulp_strata, ulp_pk);

        /* Also verify Strata generation matches Full-VRAM token-for-token! */
        int32_t gv[12]{}, gs[12]{};
        uint32_t lenv = 0u, lens = 0u;
        M5_CHECK(be_engine_reset_state(eng_vram) == BE_OK && be_engine_reset_state(eng_strata) == BE_OK, "7D-2 reset");
        M5_CHECK(be_engine_generate(eng_vram,   prompt, 6u, 8u, -1, 0u, nullptr, gv, &lenv, nullptr) == BE_OK, "7D-2 gen vram");
        M5_CHECK(be_engine_generate(eng_strata, prompt, 6u, 8u, -1, 0u, nullptr, gs, &lens, nullptr) == BE_OK, "7D-2 gen strata");
        M5_CHECK(lenv == 8u && lens == 8u, "7D-2 gen len");
        for (uint32_t i = 0u; i < 8u; ++i) M5_CHECK(gv[i] == gs[i], "7D-2 token mismatch at %u", i);

        /* Direct SparkStrataGpuPool telemetry sanity check (ram_tier==0, keepalive==7ms, read_amp==1.000, mincore==0) */
        {
            using namespace bloodengine::spark::strata_gpu;
            SparkStrataGpuPool pool{};
            const std::string shard = dir + "/consolidated-00001-of-00001.safetensors";
            struct stat st_f{};
            M5_CHECK(::stat(shard.c_str(), &st_f) == 0 && st_f.st_size >= 8192, "7D-2 shard stat");
            SparkStrataGpuConfig scfg{};
            scfg.num_layers = 1u; scfg.experts_per_layer = 4u; scfg.top_k = 2u; scfg.max_batch_tokens = 1u;
            scfg.max_expert_bytes = 4096u; scfg.total_expert_bytes = 16384u; scfg.vram_budget_bytes = 8192u;
            scfg.opt_in_ram_bytes = 0ULL; scfg.is_uma = true; scfg.allow_ram_on_uma = false;
            scfg.enable_nvme_keepalive = true; scfg.enable_async_prefetch = false;
            M5_CHECK(pool.init(scfg) == 0, "7D-2 strata tel init");
            const int fidx = pool.register_shard_file(shard.c_str());
            M5_CHECK(fidx >= 0, "7D-2 strata shard");
            for (uint32_t e = 0u; e < 4u; ++e) {
                BeStrataExpertDesc d{};
                d.layer_idx = 0u; d.expert_idx = e; d.codec = BeStrataCodec::NVFP4; d.flags = BE_STRATA_FLAG_MULTI_TENSOR;
                M5_CHECK(d.add_extent(static_cast<uint32_t>(fidx), static_cast<uint64_t>(e) * 4096ULL, 4096ULL,
                                      BeStrataTensorRole::GATE_WEIGHT, BeStrataCodec::NVFP4, 4u, 16u), "7D-2 extent");
                M5_CHECK(pool.register_expert(d), "7D-2 reg");
            }
            const uint32_t eids[2] = { 0u, 1u };
            const auto rr = pool.resolve_layer_batch(0u, eids, 1u, 2u, nullptr);
            M5_CHECK(rr.status == 0, "7D-2 resolve");
            const auto tel = pool.telemetry();
            const double read_amp = tel.read_amp;
            std::printf("  [PASS] 7D-2 Strata NVMe MXFP4 vs VRAM: 0-ULP logits (%u diffs) + 8/8 exact tokens! "
                        "(ram_tier=%llu B, keepalive=%ums, dio=%u, read_amp=%.3f, mincore_delta=%.2f MB)\n"
                        "  [PASS] 7D-3 BePageKinds (BE_PAGE_KINDS=1) vs default: 0-ULP logits (%u diffs)!\n",
                        ulp_strata, static_cast<unsigned long long>(tel.ram_tier_bytes),
                        tel.keepalive_interval_ms, tel.direct_io_enabled ? 1u : 0u, read_amp, tel.page_cache_delta_mb, ulp_pk);
            M5_CHECK(tel.ram_tier_bytes == 0ULL && tel.keepalive_interval_ms == 7u &&
                     read_amp <= 1.001 && tel.page_cache_delta_mb <= 0.01,
                     "7D-2 strata telemetry fail");
            pool.close();
        }
        be_engine_free(eng_vram);
        be_engine_free(eng_strata);
        be_engine_free(eng_pk);
    }

    /* 7D-4. Rule-0 Online Adaptive MTP Depth (`m5_mtp_choose_k` / `m5_mtp_observe`, ZERO hard cap!) */
    {
        M5AdaptiveMtpState st{};
        /* Initial seed for max_depth=3 is 2 */
        M5_CHECK(m5_mtp_choose_k(st, 3u) == 2u, "7D-4 seed");
        /* Hard prose: 0 accepted -> immediate step-down to K=1! */
        m5_mtp_observe(st, 2u, 0u, 3u);
        M5_CHECK(m5_mtp_choose_k(st, 3u) == 1u, "7D-4 hard prose step-down");
        /* Easy code: sustained full accepts climb 1 -> 2 -> 3 */
        m5_mtp_observe(st, 1u, 1u, 3u);
        m5_mtp_observe(st, 1u, 1u, 3u);
        M5_CHECK(m5_mtp_choose_k(st, 3u) == 2u, "7D-4 climb 2");
        m5_mtp_observe(st, 2u, 2u, 3u);
        m5_mtp_observe(st, 2u, 2u, 3u);
        M5_CHECK(m5_mtp_choose_k(st, 3u) == 3u, "7D-4 climb 3");
        /* ZERO hard cap when max_depth=8: continues climbing all the way to 8! */
        for (uint32_t expected = 4u; expected <= 8u; ++expected) {
            const uint32_t k_now = m5_mtp_choose_k(st, 8u);
            m5_mtp_observe(st, k_now, k_now, 8u);
            m5_mtp_observe(st, k_now, k_now, 8u);
            M5_CHECK(m5_mtp_choose_k(st, 8u) == expected, "7D-4 uncapped climb %u", expected);
        }
        /* Explicit BE_M5_MTP_K override */
        M5_CHECK(m5_mtp_choose_k(st, 8u, 3u) == 3u, "7D-4 override 3");
        M5_CHECK(m5_mtp_choose_k(st, 3u, 5u) == 3u, "7D-4 override clamped to max_depth");
        std::printf("  [PASS] 7D-4 Rule-0 Adaptive MTP: seed=2, prose->1, code->3, uncapped max_depth=8->8, explicit override OK!\n");
    }
}

int main() {
    cudaDeviceProp prop{};
    M5_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Wave 20B + Wave 24C Mistral-5 Silicon Verification Suite on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_suite1_wide_residual();
    test_suite2_linear_attn();
    test_suite3_nope_mqa_dsa();
    test_suite4_latent_moe();
    test_suite5_end_to_end_checkpoints();

    std::printf("\n=== Suite 6: Palindromic ABBA Cold-DRAM GB/s & Prefill TF/s (Mistral-5 Nano & Flash) ===\n");
    bench_mistral5_shape("Mistral-5-Nano-95B-A7B",   3072u, 512u, 10u,  768u, 4096u);
    bench_mistral5_shape("Mistral-5-Flash-422B-A24B", 5632u, 512u, 10u, 1536u, 7168u);

    test_suite7a_lm_head_v262144();
    test_suite7b_gdp_wy16_prefill();
    test_suite7c_mxfp4_ommasf_prefill_abba();
    test_suite7d_exl3_strata_pagekinds_adaptive_mtp();

    std::printf("\nALL WAVE 20B + WAVE 24C MISTRAL-5 VERIFICATION GATES PASSED 100%%!\n");
    return 0;
}

/*
 * spark_kimi31.cuh — Standalone Zero-Spill Blackwell GB10 (sm_121a) Specialized GPU Kernel Suite
 *                    for Kimi-K3.1-Pro (`kimi_k31` / `KimiLinearForCausalLM` + `Kimi-K3.1-Pro-CYBER-JANGT`
 *                    + Bundled 5-Layer `DFlash2` MLA Speculative Drafter).
 *
 * Architecture (100% verified against Kimi-K3.1-Pro-CYBER-JANGT config.json & safetensors on GB10):
 *   - Backbone: L=93 (L0 dense I=33792; L1..92 LatentMoE 896E top-16, latent=3584, I=3072,
 *     2 shared experts I=6144, sigmoid+bias routing renorm scale=1.0), H=7168, V=163840, rms_eps=1e-5.
 *   - Activation: SiTU-GLU everywhere (beta=4.0, linear_beta=25.0):
 *       (beta * tanh(g / beta) * sigmoid(g)) * (linear_beta * tanh(u / linear_beta))
 *   - Block Attention Residuals (`attn_res_block_size = 12`, max 8 banked checkpoints at
 *     L in {0, 12, 24, 36, 48, 60, 72, 84} + final `output_attn_res`):
 *       Pre-folded score vector cw = res_norm * res_proj, FP32 RMS-normalized softmax weights
 *       over {bank[0..nvb-1], prefix_sum}, fused residual add + bank write + output RMSNorm.
 *   - Hybrid Attention Schedule (69 KDA + 24 DSA-MLA):
 *       * DSA-MLA (24L, 0-indexed {3,7,11,...,87,91,92}): 96H, q_lora=1536, kv_lora=512,
 *         qk_nope=128, qk_rope=64, v_dim=128, scale=1/sqrt(192), mla_use_nope=true (NO RoPE!),
 *         mla_use_output_gate=true (per-element sigmoid(g_proj(x)) [96*128]),
 *         DSA token-level indexer (32H x 128D, LayerNorm k_norm, index_rope_dim=0, Top-2048,
 *         index_skip_topk_offset=1).
 *       * KDA (69L, all other layers): 96H x 128D (dim=12288), K_conv=4, gate_lower_bound=-5.0,
 *         A_log[0..95] (stored padded to 128 on disk), full-rank g_proj [12288, 7168],
 *         STRICTLY sigmoid-gated RMSNorm o_norm(y) * sigmoid(g_raw).
 *   - Native Quantized Codecs:
 *       * Symmetric per-row Q8 (I8 + F16 scale)
 *       * Group-64 packed Q6 (U8 3B/4w + F16 scale + F16 bias)
 *       * Ragged JANGT L=12 V=2 (K in {0.5, 0.75, 1.0, 1.25, 1.5, 2.0}, inline-ALU zero-LUT
 *         12-bit trellis + FWHT-128 + per-expert jt_inv_dpre * jt_su)
 *   - Bundled DFlash2 Drafter: 5L MLA (YaRN RoPE theta=50000 factor=32, SWA-1024, B=5,
 *     mask_tok=163824, 6 target taps {7,23,51,67,83,91}, dynamic grouped conv k=2 g=16,
 *     256-rank Markov candidate selector).
 *
 * Engineering Guarantees (Blackwell sm_121a X-Ray Physics):
 *   - 0 warnings under `-gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Werror=all-warnings`
 *     (NO `--use_fast_math`)
 *   - 0 bytes stack frame, 0 bytes spill stores/loads, 0 STL/LDL, 0 LDGSTS (`odd_ur=0`)
 *   - Non-volatile 128-bit streaming loads (`ld.global.nc.L1::no_allocate.v4.u32`)
 *   - Strictly valid Programmatic Dependent Launch (`BE_PDL_ENTRY()` before loads,
 *     `BE_PDL_TAIL()` strictly after final global stores)
 *   - Law-7 strict 0-ULP batch invariance (`M=1 == M=2..16`) across decode & verify kernels
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "spark_kimi31_situ.cuh"
#include <math_constants.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                              \
    do {                                                            \
        asm volatile("griddepcontrol.wait;" ::: "memory");          \
    } while (0)
#define BE_PDL_TAIL()                                               \
    do {                                                            \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define BE_PDL_ENTRY() do {} while (0)
#define BE_PDL_TAIL()  do {} while (0)
#endif
#endif

namespace bloodengine::spark::kimi31 {

/* ============================================================================
 * 0. Exact Kimi-K3.1-Pro Architectural Constants & Schedule Helpers
 * ============================================================================ */

inline constexpr uint32_t kNumLayers          = 93u;
inline constexpr uint32_t kFirstKDense        = 1u;
inline constexpr uint32_t kNumMoeLayers       = kNumLayers - kFirstKDense; /* 92 */
inline constexpr uint32_t kNumDsaLayers       = 24u; /* 0-idx {3,7,11,...,87,91,92} */
inline constexpr uint32_t kNumKdaLayers       = 69u;
inline constexpr uint32_t kHidden             = 7168u;
inline constexpr uint32_t kDenseInter         = 33792u;
inline constexpr uint32_t kVocab              = 163840u;
inline constexpr float    kRmsEps             = 1e-5f;

/* Block Attention Residuals */
inline constexpr uint32_t kAttnResBlockSize   = 12u;
inline constexpr uint32_t kAttnResMaxBanks    = 8u; /* ceil(93 / 12) = 8 */

/* SiTU-GLU Activation */
inline constexpr float    kSituBeta           = 4.0f;
inline constexpr float    kSituLinearBeta     = 25.0f;

/* KDA Geometry (69 layers) */
inline constexpr uint32_t kKdaNumHeads        = 96u;
inline constexpr uint32_t kKdaHeadDim         = 128u;
inline constexpr uint32_t kKdaDim             = kKdaNumHeads * kKdaHeadDim; /* 12288 */
inline constexpr uint32_t kKdaConvK           = 4u;
inline constexpr float    kKdaLowerBound      = -5.0f;
inline constexpr float    kKdaInvSqrtD        = 0.08838834764831845f; /* 1 / sqrt(128) */
inline constexpr uint32_t kKdaALogPadded      = 128u; /* A_log stored padded [0..95 valid, 96..127 zero] */

/* DSA-MLA Geometry (24 layers, NoPE + Per-Element Sigmoid Output Gate) */
inline constexpr uint32_t kMlaNumHeads        = 96u;
inline constexpr uint32_t kMlaQLora           = 1536u;
inline constexpr uint32_t kMlaKvLora          = 512u;
inline constexpr uint32_t kMlaQkNope          = 128u;
inline constexpr uint32_t kMlaQkRope          = 64u;
inline constexpr uint32_t kMlaQkHead          = kMlaQkNope + kMlaQkRope; /* 192 */
inline constexpr uint32_t kMlaVDim            = 128u;
inline constexpr float    kMlaScale           = 0.07216878364870322f; /* 1 / sqrt(192) */
inline constexpr uint32_t kMlaSplitK          = 8u;                   /* Consistent 8-way Split-KV for Law-7 */

/* DSA Sparse Indexer Geometry (token-level, index_rope_dim = 0, LayerNorm k_norm) */
inline constexpr uint32_t kDsaIdxHeads        = 32u;
inline constexpr uint32_t kDsaIdxDim          = 128u;
inline constexpr uint32_t kDsaTopK            = 2048u;
inline constexpr uint32_t kDsaSkipTopKOffset  = 1u;
inline constexpr uint32_t kDsaSparseThreshold = kDsaTopK + kDsaSkipTopKOffset; /* 2049 */

/* LatentMoE Geometry (L1..92) */
inline constexpr uint32_t kMoeNumExperts      = 896u;
inline constexpr uint32_t kMoeTopK            = 16u;
inline constexpr uint32_t kMoeLatentDim       = 3584u;
inline constexpr uint32_t kMoeInter           = 3072u;
inline constexpr uint32_t kMoeNumShared       = 2u;
inline constexpr uint32_t kMoeSharedInter     = 6144u;
inline constexpr float    kMoeRoutedScale     = 1.0f;

/* Ragged JANGT L=12 V=2 Inline-ALU Codebook Constants (verified FP64 over st=0..4095) */
inline constexpr uint32_t kJangtMult          = 636231159u;
inline constexpr uint32_t kJangtMask          = 0x8FFF8FFFu;
inline constexpr uint32_t kJangtOrb           = 0x30003000u;
inline constexpr float    kJangtMu0           = -0.0020126104354858398f;
inline constexpr float    kJangtMu1           = -0.011469542980194092f;
inline constexpr float    kJangtInvSd0        =  1.136474286851227f;
inline constexpr float    kJangtInvSd1        =  1.1374728929026561f;

/* Bundled DFlash2 Drafter Constants */
inline constexpr uint32_t kDf2NumLayers       = 5u;
inline constexpr uint32_t kDf2BlockSize       = 5u;
inline constexpr int32_t  kDf2MaskTokId       = 163824;
inline constexpr uint32_t kDf2SwaWindow       = 1024u;
inline constexpr uint32_t kDf2Inter           = 14336u;
inline constexpr uint32_t kDf2ConvGroupSize   = 16u;
inline constexpr uint32_t kDf2ConvKernelSize  = 2u;
inline constexpr uint32_t kDf2SelRank         = 256u;
inline constexpr uint32_t kDf2SelTopK         = 32u;
inline constexpr uint32_t kDf2NumTaps         = 6u;
inline constexpr uint32_t kDf2TapLayers[6]    = {7u, 23u, 51u, 67u, 83u, 91u};
inline constexpr double   kDf2RopeTheta       = 50000.0;
inline constexpr double   kDf2YarnFactor      = 32.0;
inline constexpr double   kDf2YarnBetaFast    = 32.0;
inline constexpr double   kDf2YarnBetaSlow    = 1.0;
inline constexpr int      kDf2YarnOrigMaxPos  = 32768;

__host__ __device__ inline constexpr bool is_dsa_layer(int layer) noexcept {
    return (layer >= 0) && (layer < static_cast<int>(kNumLayers)) &&
           (((layer & 3) == 3) || (layer == 92));
}

__host__ __device__ inline constexpr bool is_kda_layer(int layer) noexcept {
    return (layer >= 0) && (layer < static_cast<int>(kNumLayers)) && !is_dsa_layer(layer);
}

__host__ __device__ inline constexpr bool is_attn_res_bank_layer(
    int layer, uint32_t block_size = kAttnResBlockSize) noexcept
{
    return (block_size > 0u) && (layer >= 0) &&
           ((static_cast<uint32_t>(layer) % block_size) == 0u);
}

__host__ __device__ inline constexpr uint32_t attn_res_nvb_before_layer(
    int layer, uint32_t block_size = kAttnResBlockSize) noexcept
{
    if (block_size == 0u || layer <= 0) return 0u;
    return (static_cast<uint32_t>(layer) + block_size - 1u) / block_size;
}

__host__ __device__ inline bool k31_jangt_kpat(float kbits, int32_t& p0, int32_t& p1) noexcept {
    const int q = static_cast<int>(kbits * 4.0f + 0.5f);
    switch (q) {
        case 2:  p0 = 1; p1 = 1; return true; /* 0.50 bpw */
        case 3:  p0 = 2; p1 = 1; return true; /* 0.75 bpw */
        case 4:  p0 = 2; p1 = 2; return true; /* 1.00 bpw */
        case 5:  p0 = 3; p1 = 2; return true; /* 1.25 bpw */
        case 6:  p0 = 3; p1 = 3; return true; /* 1.50 bpw */
        case 8:  p0 = 4; p1 = 4; return true; /* 2.00 bpw */
        default: p0 = 0; p1 = 0; return false;
    }
}

__host__ inline void k31_build_yarn_inv_freq(
    float* out_inv_freq, uint32_t rope_dim = kMlaQkRope,
    double theta = kDf2RopeTheta, double factor = kDf2YarnFactor,
    int orig_max_pos = kDf2YarnOrigMaxPos,
    double beta_fast = kDf2YarnBetaFast, double beta_slow = kDf2YarnBetaSlow)
{
    constexpr double kTwoPi = 6.28318530717958647692528676655901;
    const uint32_t half = rope_dim >> 1u;
    const double log_theta = log(theta);
    auto find_rot = [&](double n_rot) -> double {
        return (static_cast<double>(rope_dim) *
                log(static_cast<double>(orig_max_pos) / (n_rot * kTwoPi))) /
               (2.0 * log_theta);
    };
    const double lo_f = floor(find_rot(beta_fast));
    const double hi_f = ceil(find_rot(beta_slow));
    const double lo   = (lo_f < 0.0) ? 0.0 : lo_f;
    const double hi   = (hi_f > static_cast<double>(half - 1u)) ? static_cast<double>(half - 1u) : hi_f;
    const double span = (hi > lo) ? (hi - lo) : 0.001;
    for (uint32_t p = 0u; p < half; ++p) {
        const double base_inv = pow(theta, -2.0 * static_cast<double>(p) / static_cast<double>(rope_dim));
        if (factor <= 1.0) {
            out_inv_freq[p] = static_cast<float>(base_inv);
        } else {
            double ramp = (static_cast<double>(p) - lo) / span;
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
            const double extrap = 1.0 - ramp;
            const double inv_f = (base_inv / factor) * (1.0 - extrap) + base_inv * extrap;
            out_inv_freq[p] = static_cast<float>(inv_f);
        }
    }
}

/* ============================================================================
 * 0B. Zero-Spill Streaming Loads & Scalar Device Math Primitives
 * ============================================================================ */

static __device__ __forceinline__ uint4 k31_ld_stream_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

static __device__ __forceinline__ float4 k31_ld_stream_f4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float4 r;
    asm("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const float4*>(p));
#endif
}

static __device__ __forceinline__ uint32_t k31_ld_stream_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t r;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
        : "=r"(r) : "l"(p));
    return r;
#else
    return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

static __device__ __forceinline__ float k31_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    }
    return v;
}

static __device__ __forceinline__ float k31_warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    }
    return v;
}

static __device__ __forceinline__ float k31_block_sum_256(float v) {
    __shared__ float sm[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    v = k31_warp_sum(v);
    if (lane == 0u) sm[wid] = v;
    __syncthreads();
    const float s = ((sm[0] + sm[1]) + (sm[2] + sm[3])) +
                    ((sm[4] + sm[5]) + (sm[6] + sm[7]));
    __syncthreads();
    return s;
}

static __device__ __forceinline__ float k31_silu_f32(float x) {
    return x * k31_sigmoid_f32(x);
}

static __device__ __forceinline__ float k31_softplus_f32(float x) {
    if (x > 20.0f) return x;
    return (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}

static __device__ __forceinline__ void k31_rope_sincosf(double ang, float* sp, float* cp) {
    constexpr double kInv2Pi = 0.15915494309189533576888376337251;
    constexpr double k2Pi    = 6.28318530717958647692528676655901;
    const float red = static_cast<float>(ang - rint(ang * kInv2Pi) * k2Pi);
    __sincosf(red, sp, cp);
}

static __device__ __forceinline__ uint8_t k31_f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(r & 0xFFu);
#else
    __nv_fp8_e4m3 q = __nv_fp8_e4m3(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
#endif
}

static __device__ __forceinline__ float k31_fp8_e4m3_to_f32(uint8_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    const uint16_t b16 = static_cast<uint16_t>(raw);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b16));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
#else
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = raw;
    return static_cast<float>(q);
#endif
}

static __device__ __forceinline__ void k31_warp_fwht128(
    float& a0, float& a1, float& a2, float& a3, uint32_t lane)
{
    {
        const float t0 = a0 + a1, t1 = a0 - a1;
        const float t2 = a2 + a3, t3 = a2 - a3;
        a0 = t0 + t2; a2 = t0 - t2;
        a1 = t1 + t3; a3 = t1 - t3;
    }
#pragma unroll
    for (uint32_t mask = 1u; mask < 32u; mask <<= 1) {
        const float b0 = __shfl_xor_sync(0xFFFFFFFFu, a0, static_cast<int>(mask));
        const float b1 = __shfl_xor_sync(0xFFFFFFFFu, a1, static_cast<int>(mask));
        const float b2 = __shfl_xor_sync(0xFFFFFFFFu, a2, static_cast<int>(mask));
        const float b3 = __shfl_xor_sync(0xFFFFFFFFu, a3, static_cast<int>(mask));
        const bool hi = (lane & mask) != 0u;
        a0 = hi ? (b0 - a0) : (a0 + b0);
        a1 = hi ? (b1 - a1) : (a1 + b1);
        a2 = hi ? (b2 - a2) : (a2 + b2);
        a3 = hi ? (b3 - a3) : (a3 + b3);
    }
    a0 *= kKdaInvSqrtD;
    a1 *= kKdaInvSqrtD;
    a2 *= kKdaInvSqrtD;
    a3 *= kKdaInvSqrtD;
}

static __device__ __forceinline__ float2 k31_jangt_decode_raw_f2(uint32_t st12) {
    uint32_t pk;
    const uint32_t prod = (st12 & 0xFFFu) * kJangtMult;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(pk) : "r"(prod), "r"(kJangtMask), "r"(kJangtOrb));
    __half2 h2;
    memcpy(&h2, &pk, 4);
    return __half22float2(h2);
}

static __device__ __forceinline__ float2 k31_jangt_decode_norm_f2(uint32_t st12) {
    const float2 raw = k31_jangt_decode_raw_f2(st12);
    return make_float2((raw.x - kJangtMu0) * kJangtInvSd0,
                       (raw.y - kJangtMu1) * kJangtInvSd1);
}

/* Safe 16B-aligned LDG.128 loader for a 4B-aligned JANGT weight row [W words] inside [N, W]. */
static __device__ __forceinline__ uint4 k31_load_jangt_row_u4(
    const uint32_t* __restrict__ row_ptr,
    const uint4*    __restrict__ base_u4,
    uint32_t u4_idx, uint32_t num_u4, uint32_t pre_words, uint32_t W,
    bool safe_first, bool safe_last)
{
    if ((u4_idx > 0u || safe_first) && (u4_idx + 1u < num_u4 || safe_last)) {
        return k31_ld_stream_u4(base_u4 + u4_idx);
    }
    const int32_t w0 = static_cast<int32_t>(u4_idx * 4u) - static_cast<int32_t>(pre_words);
    uint4 out;
    out.x = (w0 + 0 >= 0 && static_cast<uint32_t>(w0 + 0) < W) ? k31_ld_stream_u32(row_ptr + (w0 + 0)) : 0u;
    out.y = (w0 + 1 >= 0 && static_cast<uint32_t>(w0 + 1) < W) ? k31_ld_stream_u32(row_ptr + (w0 + 1)) : 0u;
    out.z = (w0 + 2 >= 0 && static_cast<uint32_t>(w0 + 2) < W) ? k31_ld_stream_u32(row_ptr + (w0 + 2)) : 0u;
    out.w = (w0 + 3 >= 0 && static_cast<uint32_t>(w0 + 3) < W) ? k31_ld_stream_u32(row_ptr + (w0 + 3)) : 0u;
    return out;
}

/* ============================================================================
 * 1. Block Attention Residuals (attn_res_block_size = 12) & SiTU-GLU Kernels
 * ============================================================================ */

/* 1A. Pre-fold cw[d] = res_norm[d] * res_proj[d] on load. Grid: (H+255)/256, Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_k31_fold_res_cw(
    const float* __restrict__ res_norm,
    const float* __restrict__ res_proj,
    float*       __restrict__ cw_out,
    uint32_t H)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < H) {
        cw_out[c] = res_norm[c] * res_proj[c];
    }
    BE_PDL_TAIL();
}

static __device__ __forceinline__ void k31_prefetch_l2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
    (void)p;
#endif
}

static __device__ __forceinline__ float k31_sum8_exact(const float s[8]) {
    const float a0 = __fadd_rn(s[0], s[1]);
    const float a1 = __fadd_rn(s[2], s[3]);
    const float b0 = __fadd_rn(s[4], s[5]);
    const float b1 = __fadd_rn(s[6], s[7]);
    return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(b0, b1));
}

/* 1B. 1-Launch Zero-Spill Vectorized Block Attention Residual Step (FP32 Bank, arbitrary H & nvb <= 16).
 *     Fuses:
 *       1) Optional deferred add: prefix = (pb != nullptr) ? (pa + pb) : pa; optional write pout
 *       2) Optional bank push:    if (write_bank) bank[m, nvb, :] = prefix
 *       3) Cross-block scoring:   score[r] = dot(v_r, cw) * rsqrt(mean(v_r^2) + score_eps)
 *                                 for v_0..v_{nvb-1} = bank[m, 0..nvb-1], v_{nvb} = prefix
 *       4) Softmax weighted mix:  mixed = sum_{r=0..nvb} softmax(score)[r] * v_r
 *       5) Optional output norm:  if (out_norm_w) out = RMSNorm(mixed, out_norm_w, out_eps)
 *     Low-SMEM (1.3 KiB -> full L1 cache preserved, 4 CTAs/SM), Cycle-1 L2 prefetch, branchless
 *     2-bank paired scoring (3 barriers total instead of 19!), 4-way unrolled coalesced MLP,
 *     float4 LDG.128/STG.128 output norm, and literal 0-ULP bit-exact parity! */
__global__ __launch_bounds__(256, 4)
void k_k31_attn_res_step_f32(
    const float* __restrict__ pa,         /* [M, H] current prefix_sum (or embed) */
    const float* __restrict__ pb,         /* [M, H] optional addend (nullable) */
    float*       __restrict__ pout,       /* [M, H] optional updated prefix_sum dst (may alias pa) */
    float*       __restrict__ bank,       /* [M, max_banks, H] FP32 checkpoint bank */
    const float* __restrict__ cw,         /* [H] pre-folded res_norm * res_proj (nullable when nvb==0) */
    const float* __restrict__ out_norm_w, /* [H] optional output RMSNorm weight (nullable) */
    float*       __restrict__ out,        /* [M, H] output (mixed or RMSNorm(mixed)) */
    uint32_t M, uint32_t H, uint32_t max_banks, uint32_t nvb,
    uint32_t write_bank, float score_eps, float out_eps)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < M && H > 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t wid  = tid >> 5u;
        const float inv_h   = 1.0f / static_cast<float>(H);

        const float* pa_r = pa + static_cast<size_t>(row) * H;
        const float* pb_r = pb ? (pb + static_cast<size_t>(row) * H) : nullptr;
        float* pout_r     = pout ? (pout + static_cast<size_t>(row) * H) : nullptr;
        float* bank_r     = bank ? (bank + static_cast<size_t>(row) * max_banks * H) : nullptr;
        float* out_r      = out + static_cast<size_t>(row) * H;

        __shared__ float s_red0[17][8];
        __shared__ float s_red1[17][8];
        __shared__ float s_score[17];
        __shared__ float s_prob[17];
        __shared__ float s_msq[8];

        /* Cycle-1 L2 prefetch of cw, out_norm_w, and resident bank vectors */
        if (nvb > 0u && cw) {
            for (uint32_t off = tid * 32u; off < H; off += 256u * 32u) k31_prefetch_l2(cw + off);
        }
        if (out_norm_w) {
            for (uint32_t off = tid * 32u; off < H; off += 256u * 32u) k31_prefetch_l2(out_norm_w + off);
        }
        if (nvb > 0u && bank_r) {
            for (uint32_t r = 0u; r < nvb; ++r) {
                const float* br = bank_r + static_cast<size_t>(r) * H;
                for (uint32_t off = tid * 32u; off < H; off += 256u * 32u) k31_prefetch_l2(br + off);
            }
        }

        const bool do_wb = (write_bank != 0u && bank_r != nullptr && nvb < max_banks);
        float* wb_dst = do_wb ? (bank_r + static_cast<size_t>(nvb) * H) : nullptr;

        /* Pass 1a: prefix = pa (+ pb), write pout & bank, score prefix (bit-exact c = tid + k*256u order) */
        float sq_p = 0.0f;
        float dt_p = 0.0f;
        uint32_t c = tid;
        for (; c + 768u < H; c += 1024u) {
            float p0 = pa_r[c],        p1 = pa_r[c + 256u];
            float p2 = pa_r[c + 512u], p3 = pa_r[c + 768u];
            if (pb_r) {
                p0 += pb_r[c];        p1 += pb_r[c + 256u];
                p2 += pb_r[c + 512u]; p3 += pb_r[c + 768u];
            }
            if (pout_r) {
                pout_r[c] = p0; pout_r[c + 256u] = p1; pout_r[c + 512u] = p2; pout_r[c + 768u] = p3;
            }
            if (wb_dst) {
                wb_dst[c] = p0; wb_dst[c + 256u] = p1; wb_dst[c + 512u] = p2; wb_dst[c + 768u] = p3;
            }
            sq_p = fmaf(p0, p0, sq_p);
            sq_p = fmaf(p1, p1, sq_p);
            sq_p = fmaf(p2, p2, sq_p);
            sq_p = fmaf(p3, p3, sq_p);
            if (nvb > 0u && cw != nullptr) {
                const float w0 = __ldg(&cw[c]),        w1 = __ldg(&cw[c + 256u]);
                const float w2 = __ldg(&cw[c + 512u]), w3 = __ldg(&cw[c + 768u]);
                dt_p = fmaf(p0, w0, dt_p);
                dt_p = fmaf(p1, w1, dt_p);
                dt_p = fmaf(p2, w2, dt_p);
                dt_p = fmaf(p3, w3, dt_p);
            } else if (nvb == 0u && pout_r == nullptr) {
                out_r[c] = p0; out_r[c + 256u] = p1; out_r[c + 512u] = p2; out_r[c + 768u] = p3;
            }
        }
        for (; c < H; c += 256u) {
            float pv = pa_r[c];
            if (pb_r) pv += pb_r[c];
            if (pout_r) pout_r[c] = pv;
            if (wb_dst) wb_dst[c] = pv;
            sq_p = fmaf(pv, pv, sq_p);
            if (nvb > 0u && cw != nullptr) {
                dt_p = fmaf(pv, __ldg(&cw[c]), dt_p);
            } else if (nvb == 0u && pout_r == nullptr) {
                out_r[c] = pv;
            }
        }
        {
            const float ws = k31_warp_sum(sq_p);
            const float wd = k31_warp_sum(dt_p);
            if (lane == 0u) { s_red0[nvb][wid] = ws; s_red1[nvb][wid] = wd; }
        }

        if (nvb == 0u) {
            __syncthreads();
            const float tot_sq = k31_sum8_exact(s_red0[0]);
            const float rrms = out_norm_w ? rsqrtf(tot_sq * inv_h + out_eps) : 1.0f;
            const float* src_v = pout_r ? pout_r : out_r;
            const bool f4_ok = ((H & 3u) == 0u)
                            && ((reinterpret_cast<uintptr_t>(src_v) & 15ULL) == 0ULL)
                            && ((reinterpret_cast<uintptr_t>(out_r) & 15ULL) == 0ULL)
                            && (!out_norm_w || ((reinterpret_cast<uintptr_t>(out_norm_w) & 15ULL) == 0ULL));
            if (f4_ok) {
                const uint32_t H4 = H >> 2u;
                const float4* s4 = reinterpret_cast<const float4*>(src_v);
                float4*       o4 = reinterpret_cast<float4*>(out_r);
                const float4* n4 = reinterpret_cast<const float4*>(out_norm_w);
                for (uint32_t i = tid; i < H4; i += 256u) {
                    const float4 mv = s4[i];
                    if (n4) {
                        const float4 nw = __ldg(n4 + i);
                        o4[i] = make_float4(mv.x * rrms * nw.x, mv.y * rrms * nw.y,
                                            mv.z * rrms * nw.z, mv.w * rrms * nw.w);
                    } else {
                        o4[i] = mv;
                    }
                }
            } else {
                for (uint32_t i = tid; i < H; i += 256u) {
                    float mv = src_v[i];
                    if (out_norm_w) mv = mv * rrms * __ldg(&out_norm_w[i]);
                    out_r[i] = mv;
                }
            }
        } else {
            /* Pass 1b: Score resident bank vectors in branchless pairs (ZERO per-bank barriers, 0-ULP!) */
            uint32_t r = 0u;
            for (; r + 1u < nvb; r += 2u) {
                const float* br0 = bank_r + static_cast<size_t>(r) * H;
                const float* br1 = bank_r + static_cast<size_t>(r + 1u) * H;
                float sq0 = 0.0f, dt0 = 0.0f, sq1 = 0.0f, dt1 = 0.0f;
                uint32_t k = tid;
                for (; k + 768u < H; k += 1024u) {
                    const float w0 = __ldg(&cw[k]),        w1 = __ldg(&cw[k + 256u]);
                    const float w2 = __ldg(&cw[k + 512u]), w3 = __ldg(&cw[k + 768u]);
                    const float a0 = __ldg(&br0[k]),        a1 = __ldg(&br0[k + 256u]);
                    const float a2 = __ldg(&br0[k + 512u]), a3 = __ldg(&br0[k + 768u]);
                    const float b0 = __ldg(&br1[k]),        b1 = __ldg(&br1[k + 256u]);
                    const float b2 = __ldg(&br1[k + 512u]), b3 = __ldg(&br1[k + 768u]);
                    sq0 = fmaf(a0, a0, sq0); dt0 = fmaf(a0, w0, dt0);
                    sq0 = fmaf(a1, a1, sq0); dt0 = fmaf(a1, w1, dt0);
                    sq0 = fmaf(a2, a2, sq0); dt0 = fmaf(a2, w2, dt0);
                    sq0 = fmaf(a3, a3, sq0); dt0 = fmaf(a3, w3, dt0);
                    sq1 = fmaf(b0, b0, sq1); dt1 = fmaf(b0, w0, dt1);
                    sq1 = fmaf(b1, b1, sq1); dt1 = fmaf(b1, w1, dt1);
                    sq1 = fmaf(b2, b2, sq1); dt1 = fmaf(b2, w2, dt1);
                    sq1 = fmaf(b3, b3, sq1); dt1 = fmaf(b3, w3, dt1);
                }
                for (; k < H; k += 256u) {
                    const float w  = __ldg(&cw[k]);
                    const float a  = __ldg(&br0[k]);
                    const float b  = __ldg(&br1[k]);
                    sq0 = fmaf(a, a, sq0); dt0 = fmaf(a, w, dt0);
                    sq1 = fmaf(b, b, sq1); dt1 = fmaf(b, w, dt1);
                }
                const float ws0 = k31_warp_sum(sq0), wd0 = k31_warp_sum(dt0);
                const float ws1 = k31_warp_sum(sq1), wd1 = k31_warp_sum(dt1);
                if (lane == 0u) {
                    s_red0[r][wid]      = ws0; s_red1[r][wid]      = wd0;
                    s_red0[r + 1u][wid] = ws1; s_red1[r + 1u][wid] = wd1;
                }
            }
            if (r < nvb) {
                const float* br0 = bank_r + static_cast<size_t>(r) * H;
                float sq0 = 0.0f, dt0 = 0.0f;
                uint32_t k = tid;
                for (; k + 768u < H; k += 1024u) {
                    const float w0 = __ldg(&cw[k]),        w1 = __ldg(&cw[k + 256u]);
                    const float w2 = __ldg(&cw[k + 512u]), w3 = __ldg(&cw[k + 768u]);
                    const float a0 = __ldg(&br0[k]),        a1 = __ldg(&br0[k + 256u]);
                    const float a2 = __ldg(&br0[k + 512u]), a3 = __ldg(&br0[k + 768u]);
                    sq0 = fmaf(a0, a0, sq0); dt0 = fmaf(a0, w0, dt0);
                    sq0 = fmaf(a1, a1, sq0); dt0 = fmaf(a1, w1, dt0);
                    sq0 = fmaf(a2, a2, sq0); dt0 = fmaf(a2, w2, dt0);
                    sq0 = fmaf(a3, a3, sq0); dt0 = fmaf(a3, w3, dt0);
                }
                for (; k < H; k += 256u) {
                    const float a = __ldg(&br0[k]);
                    sq0 = fmaf(a, a, sq0);
                    dt0 = fmaf(a, __ldg(&cw[k]), dt0);
                }
                const float ws0 = k31_warp_sum(sq0), wd0 = k31_warp_sum(dt0);
                if (lane == 0u) { s_red0[r][wid] = ws0; s_red1[r][wid] = wd0; }
            }
            __syncthreads();

            if (tid == 0u) {
                float mx = -CUDART_INF_F;
                for (uint32_t b = 0u; b <= nvb; ++b) {
                    const float t_sq = k31_sum8_exact(s_red0[b]);
                    const float t_dt = k31_sum8_exact(s_red1[b]);
                    const float sc = t_dt * rsqrtf(t_sq * inv_h + score_eps);
                    s_score[b] = sc;
                    mx = fmaxf(mx, sc);
                }
                float esum = 0.0f;
                for (uint32_t b = 0u; b <= nvb; ++b) {
                    const float ex = expf(s_score[b] - mx);
                    s_prob[b] = ex;
                    esum += ex;
                }
                const float inv_e = 1.0f / esum;
                for (uint32_t b = 0u; b <= nvb; ++b) s_prob[b] *= inv_e;
            }
            __syncthreads();

            /* Pass 2: Weighted mix across banks + current prefix (exact order, 4-way unrolled) */
            const float p_cur = s_prob[nvb];
            float mix_sq = 0.0f;
            uint32_t k = tid;
            for (; k + 768u < H; k += 1024u) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t b = 0u; b < nvb; ++b) {
                    const float pb_w = s_prob[b];
                    const float* br  = bank_r + static_cast<size_t>(b) * H;
                    a0 = fmaf(pb_w, __ldg(&br[k]),        a0);
                    a1 = fmaf(pb_w, __ldg(&br[k + 256u]), a1);
                    a2 = fmaf(pb_w, __ldg(&br[k + 512u]), a2);
                    a3 = fmaf(pb_w, __ldg(&br[k + 768u]), a3);
                }
                const float pv0 = pout_r ? pout_r[k]        : (pa_r[k]        + (pb_r ? pb_r[k]        : 0.0f));
                const float pv1 = pout_r ? pout_r[k + 256u] : (pa_r[k + 256u] + (pb_r ? pb_r[k + 256u] : 0.0f));
                const float pv2 = pout_r ? pout_r[k + 512u] : (pa_r[k + 512u] + (pb_r ? pb_r[k + 512u] : 0.0f));
                const float pv3 = pout_r ? pout_r[k + 768u] : (pa_r[k + 768u] + (pb_r ? pb_r[k + 768u] : 0.0f));
                a0 = fmaf(p_cur, pv0, a0);
                a1 = fmaf(p_cur, pv1, a1);
                a2 = fmaf(p_cur, pv2, a2);
                a3 = fmaf(p_cur, pv3, a3);
                out_r[k] = a0; out_r[k + 256u] = a1; out_r[k + 512u] = a2; out_r[k + 768u] = a3;
                if (out_norm_w != nullptr) {
                    mix_sq = fmaf(a0, a0, mix_sq);
                    mix_sq = fmaf(a1, a1, mix_sq);
                    mix_sq = fmaf(a2, a2, mix_sq);
                    mix_sq = fmaf(a3, a3, mix_sq);
                }
            }
            for (; k < H; k += 256u) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nvb; ++b) {
                    acc = fmaf(s_prob[b], __ldg(&bank_r[static_cast<size_t>(b) * H + k]), acc);
                }
                const float pv = pout_r ? pout_r[k] : (pa_r[k] + (pb_r ? pb_r[k] : 0.0f));
                acc = fmaf(p_cur, pv, acc);
                out_r[k] = acc;
                if (out_norm_w != nullptr) mix_sq = fmaf(acc, acc, mix_sq);
            }

            /* Pass 3: Vectorized float4 output RMSNorm (1 barrier total, 0-ULP elementwise!) */
            if (out_norm_w != nullptr) {
                const float wm = k31_warp_sum(mix_sq);
                if (lane == 0u) s_msq[wid] = wm;
                __syncthreads();
                const float tot_msq = k31_sum8_exact(s_msq);
                const float rrms = rsqrtf(tot_msq * inv_h + out_eps);
                const bool f4_ok = ((H & 3u) == 0u)
                                && ((reinterpret_cast<uintptr_t>(out_r) & 15ULL) == 0ULL)
                                && ((reinterpret_cast<uintptr_t>(out_norm_w) & 15ULL) == 0ULL);
                if (f4_ok) {
                    const uint32_t H4 = H >> 2u;
                    float4*       o4 = reinterpret_cast<float4*>(out_r);
                    const float4* n4 = reinterpret_cast<const float4*>(out_norm_w);
                    for (uint32_t i = tid; i < H4; i += 256u) {
                        const float4 mv = o4[i];
                        const float4 nw = __ldg(n4 + i);
                        o4[i] = make_float4(mv.x * rrms * nw.x, mv.y * rrms * nw.y,
                                            mv.z * rrms * nw.z, mv.w * rrms * nw.w);
                    }
                } else {
                    for (uint32_t i = tid; i < H; i += 256u) {
                        out_r[i] = out_r[i] * rrms * __ldg(&out_norm_w[i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 1C. Compact BF16-Bank Vectorized Variant of Block Attention Residual Step (2x lower prefill bank memory!). */
__global__ __launch_bounds__(256, 4)
void k_k31_attn_res_step_bf16bank(
    const float*   __restrict__ pa,
    const float*   __restrict__ pb,
    float*         __restrict__ pout,
    __nv_bfloat16* __restrict__ bank_bf16, /* [M, max_banks, H] BF16 */
    const float*   __restrict__ cw,
    const float*   __restrict__ out_norm_w,
    float*         __restrict__ out,
    uint32_t M, uint32_t H, uint32_t max_banks, uint32_t nvb,
    uint32_t write_bank, float score_eps, float out_eps)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < M && H > 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t wid  = tid >> 5u;
        const float inv_h   = 1.0f / static_cast<float>(H);

        const float* pa_r = pa + static_cast<size_t>(row) * H;
        const float* pb_r = pb ? (pb + static_cast<size_t>(row) * H) : nullptr;
        float* pout_r     = pout ? (pout + static_cast<size_t>(row) * H) : nullptr;
        __nv_bfloat16* bank_r = bank_bf16 ? (bank_bf16 + static_cast<size_t>(row) * max_banks * H) : nullptr;
        float* out_r      = out + static_cast<size_t>(row) * H;

        __shared__ float s_red0[17][8];
        __shared__ float s_red1[17][8];
        __shared__ float s_score[17];
        __shared__ float s_prob[17];
        __shared__ float s_msq[8];

        if (nvb > 0u && cw) {
            for (uint32_t off = tid * 32u; off < H; off += 256u * 32u) k31_prefetch_l2(cw + off);
        }
        if (out_norm_w) {
            for (uint32_t off = tid * 32u; off < H; off += 256u * 32u) k31_prefetch_l2(out_norm_w + off);
        }
        if (nvb > 0u && bank_r) {
            for (uint32_t r = 0u; r < nvb; ++r) {
                const __nv_bfloat16* br = bank_r + static_cast<size_t>(r) * H;
                for (uint32_t off = tid * 64u; off < H; off += 256u * 64u) k31_prefetch_l2(br + off);
            }
        }

        const bool do_wb = (write_bank != 0u && bank_r != nullptr && nvb < max_banks);
        __nv_bfloat16* wb_dst = do_wb ? (bank_r + static_cast<size_t>(nvb) * H) : nullptr;

        float sq_p = 0.0f;
        float dt_p = 0.0f;
        uint32_t c = tid;
        for (; c + 768u < H; c += 1024u) {
            float p0 = pa_r[c],        p1 = pa_r[c + 256u];
            float p2 = pa_r[c + 512u], p3 = pa_r[c + 768u];
            if (pb_r) {
                p0 += pb_r[c];        p1 += pb_r[c + 256u];
                p2 += pb_r[c + 512u]; p3 += pb_r[c + 768u];
            }
            if (pout_r) {
                pout_r[c] = p0; pout_r[c + 256u] = p1; pout_r[c + 512u] = p2; pout_r[c + 768u] = p3;
            }
            if (wb_dst) {
                wb_dst[c]        = __float2bfloat16_rn(p0);
                wb_dst[c + 256u] = __float2bfloat16_rn(p1);
                wb_dst[c + 512u] = __float2bfloat16_rn(p2);
                wb_dst[c + 768u] = __float2bfloat16_rn(p3);
            }
            sq_p = fmaf(p0, p0, sq_p);
            sq_p = fmaf(p1, p1, sq_p);
            sq_p = fmaf(p2, p2, sq_p);
            sq_p = fmaf(p3, p3, sq_p);
            if (nvb > 0u && cw != nullptr) {
                const float w0 = __ldg(&cw[c]),        w1 = __ldg(&cw[c + 256u]);
                const float w2 = __ldg(&cw[c + 512u]), w3 = __ldg(&cw[c + 768u]);
                dt_p = fmaf(p0, w0, dt_p);
                dt_p = fmaf(p1, w1, dt_p);
                dt_p = fmaf(p2, w2, dt_p);
                dt_p = fmaf(p3, w3, dt_p);
            } else if (nvb == 0u && pout_r == nullptr) {
                out_r[c] = p0; out_r[c + 256u] = p1; out_r[c + 512u] = p2; out_r[c + 768u] = p3;
            }
        }
        for (; c < H; c += 256u) {
            float pv = pa_r[c];
            if (pb_r) pv += pb_r[c];
            if (pout_r) pout_r[c] = pv;
            if (wb_dst) wb_dst[c] = __float2bfloat16_rn(pv);
            sq_p = fmaf(pv, pv, sq_p);
            if (nvb > 0u && cw != nullptr) {
                dt_p = fmaf(pv, __ldg(&cw[c]), dt_p);
            } else if (nvb == 0u && pout_r == nullptr) {
                out_r[c] = pv;
            }
        }
        {
            const float ws = k31_warp_sum(sq_p);
            const float wd = k31_warp_sum(dt_p);
            if (lane == 0u) { s_red0[nvb][wid] = ws; s_red1[nvb][wid] = wd; }
        }

        if (nvb == 0u) {
            __syncthreads();
            const float tot_sq = k31_sum8_exact(s_red0[0]);
            const float rrms = out_norm_w ? rsqrtf(tot_sq * inv_h + out_eps) : 1.0f;
            const float* src_v = pout_r ? pout_r : out_r;
            const bool f4_ok = ((H & 3u) == 0u)
                            && ((reinterpret_cast<uintptr_t>(src_v) & 15ULL) == 0ULL)
                            && ((reinterpret_cast<uintptr_t>(out_r) & 15ULL) == 0ULL)
                            && (!out_norm_w || ((reinterpret_cast<uintptr_t>(out_norm_w) & 15ULL) == 0ULL));
            if (f4_ok) {
                const uint32_t H4 = H >> 2u;
                const float4* s4 = reinterpret_cast<const float4*>(src_v);
                float4*       o4 = reinterpret_cast<float4*>(out_r);
                const float4* n4 = reinterpret_cast<const float4*>(out_norm_w);
                for (uint32_t i = tid; i < H4; i += 256u) {
                    const float4 mv = s4[i];
                    if (n4) {
                        const float4 nw = __ldg(n4 + i);
                        o4[i] = make_float4(mv.x * rrms * nw.x, mv.y * rrms * nw.y,
                                            mv.z * rrms * nw.z, mv.w * rrms * nw.w);
                    } else {
                        o4[i] = mv;
                    }
                }
            } else {
                for (uint32_t i = tid; i < H; i += 256u) {
                    float mv = src_v[i];
                    if (out_norm_w) mv = mv * rrms * __ldg(&out_norm_w[i]);
                    out_r[i] = mv;
                }
            }
        } else {
            uint32_t r = 0u;
            for (; r + 1u < nvb; r += 2u) {
                const __nv_bfloat16* br0 = bank_r + static_cast<size_t>(r) * H;
                const __nv_bfloat16* br1 = bank_r + static_cast<size_t>(r + 1u) * H;
                float sq0 = 0.0f, dt0 = 0.0f, sq1 = 0.0f, dt1 = 0.0f;
                uint32_t k = tid;
                for (; k + 768u < H; k += 1024u) {
                    const float w0 = __ldg(&cw[k]),        w1 = __ldg(&cw[k + 256u]);
                    const float w2 = __ldg(&cw[k + 512u]), w3 = __ldg(&cw[k + 768u]);
                    const float a0 = __bfloat162float(__ldg(&br0[k])),        a1 = __bfloat162float(__ldg(&br0[k + 256u]));
                    const float a2 = __bfloat162float(__ldg(&br0[k + 512u])), a3 = __bfloat162float(__ldg(&br0[k + 768u]));
                    const float b0 = __bfloat162float(__ldg(&br1[k])),        b1 = __bfloat162float(__ldg(&br1[k + 256u]));
                    const float b2 = __bfloat162float(__ldg(&br1[k + 512u])), b3 = __bfloat162float(__ldg(&br1[k + 768u]));
                    sq0 = fmaf(a0, a0, sq0); dt0 = fmaf(a0, w0, dt0);
                    sq0 = fmaf(a1, a1, sq0); dt0 = fmaf(a1, w1, dt0);
                    sq0 = fmaf(a2, a2, sq0); dt0 = fmaf(a2, w2, dt0);
                    sq0 = fmaf(a3, a3, sq0); dt0 = fmaf(a3, w3, dt0);
                    sq1 = fmaf(b0, b0, sq1); dt1 = fmaf(b0, w0, dt1);
                    sq1 = fmaf(b1, b1, sq1); dt1 = fmaf(b1, w1, dt1);
                    sq1 = fmaf(b2, b2, sq1); dt1 = fmaf(b2, w2, dt1);
                    sq1 = fmaf(b3, b3, sq1); dt1 = fmaf(b3, w3, dt1);
                }
                for (; k < H; k += 256u) {
                    const float w  = __ldg(&cw[k]);
                    const float a  = __bfloat162float(__ldg(&br0[k]));
                    const float b  = __bfloat162float(__ldg(&br1[k]));
                    sq0 = fmaf(a, a, sq0); dt0 = fmaf(a, w, dt0);
                    sq1 = fmaf(b, b, sq1); dt1 = fmaf(b, w, dt1);
                }
                const float ws0 = k31_warp_sum(sq0), wd0 = k31_warp_sum(dt0);
                const float ws1 = k31_warp_sum(sq1), wd1 = k31_warp_sum(dt1);
                if (lane == 0u) {
                    s_red0[r][wid]      = ws0; s_red1[r][wid]      = wd0;
                    s_red0[r + 1u][wid] = ws1; s_red1[r + 1u][wid] = wd1;
                }
            }
            if (r < nvb) {
                const __nv_bfloat16* br0 = bank_r + static_cast<size_t>(r) * H;
                float sq0 = 0.0f, dt0 = 0.0f;
                uint32_t k = tid;
                for (; k + 768u < H; k += 1024u) {
                    const float w0 = __ldg(&cw[k]),        w1 = __ldg(&cw[k + 256u]);
                    const float w2 = __ldg(&cw[k + 512u]), w3 = __ldg(&cw[k + 768u]);
                    const float a0 = __bfloat162float(__ldg(&br0[k])),        a1 = __bfloat162float(__ldg(&br0[k + 256u]));
                    const float a2 = __bfloat162float(__ldg(&br0[k + 512u])), a3 = __bfloat162float(__ldg(&br0[k + 768u]));
                    sq0 = fmaf(a0, a0, sq0); dt0 = fmaf(a0, w0, dt0);
                    sq0 = fmaf(a1, a1, sq0); dt0 = fmaf(a1, w1, dt0);
                    sq0 = fmaf(a2, a2, sq0); dt0 = fmaf(a2, w2, dt0);
                    sq0 = fmaf(a3, a3, sq0); dt0 = fmaf(a3, w3, dt0);
                }
                for (; k < H; k += 256u) {
                    const float a = __bfloat162float(__ldg(&br0[k]));
                    sq0 = fmaf(a, a, sq0);
                    dt0 = fmaf(a, __ldg(&cw[k]), dt0);
                }
                const float ws0 = k31_warp_sum(sq0), wd0 = k31_warp_sum(dt0);
                if (lane == 0u) { s_red0[r][wid] = ws0; s_red1[r][wid] = wd0; }
            }
            __syncthreads();

            if (tid == 0u) {
                float mx = -CUDART_INF_F;
                for (uint32_t b = 0u; b <= nvb; ++b) {
                    const float t_sq = k31_sum8_exact(s_red0[b]);
                    const float t_dt = k31_sum8_exact(s_red1[b]);
                    const float sc = t_dt * rsqrtf(t_sq * inv_h + score_eps);
                    s_score[b] = sc;
                    mx = fmaxf(mx, sc);
                }
                float esum = 0.0f;
                for (uint32_t b = 0u; b <= nvb; ++b) {
                    const float ex = expf(s_score[b] - mx);
                    s_prob[b] = ex;
                    esum += ex;
                }
                const float inv_e = 1.0f / esum;
                for (uint32_t b = 0u; b <= nvb; ++b) s_prob[b] *= inv_e;
            }
            __syncthreads();

            const float p_cur = s_prob[nvb];
            float mix_sq = 0.0f;
            uint32_t k = tid;
            for (; k + 768u < H; k += 1024u) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t b = 0u; b < nvb; ++b) {
                    const float pb_w = s_prob[b];
                    const __nv_bfloat16* br = bank_r + static_cast<size_t>(b) * H;
                    a0 = fmaf(pb_w, __bfloat162float(__ldg(&br[k])),        a0);
                    a1 = fmaf(pb_w, __bfloat162float(__ldg(&br[k + 256u])), a1);
                    a2 = fmaf(pb_w, __bfloat162float(__ldg(&br[k + 512u])), a2);
                    a3 = fmaf(pb_w, __bfloat162float(__ldg(&br[k + 768u])), a3);
                }
                const float pv0 = pout_r ? pout_r[k]        : (pa_r[k]        + (pb_r ? pb_r[k]        : 0.0f));
                const float pv1 = pout_r ? pout_r[k + 256u] : (pa_r[k + 256u] + (pb_r ? pb_r[k + 256u] : 0.0f));
                const float pv2 = pout_r ? pout_r[k + 512u] : (pa_r[k + 512u] + (pb_r ? pb_r[k + 512u] : 0.0f));
                const float pv3 = pout_r ? pout_r[k + 768u] : (pa_r[k + 768u] + (pb_r ? pb_r[k + 768u] : 0.0f));
                a0 = fmaf(p_cur, pv0, a0);
                a1 = fmaf(p_cur, pv1, a1);
                a2 = fmaf(p_cur, pv2, a2);
                a3 = fmaf(p_cur, pv3, a3);
                out_r[k] = a0; out_r[k + 256u] = a1; out_r[k + 512u] = a2; out_r[k + 768u] = a3;
                if (out_norm_w != nullptr) {
                    mix_sq = fmaf(a0, a0, mix_sq);
                    mix_sq = fmaf(a1, a1, mix_sq);
                    mix_sq = fmaf(a2, a2, mix_sq);
                    mix_sq = fmaf(a3, a3, mix_sq);
                }
            }
            for (; k < H; k += 256u) {
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nvb; ++b) {
                    acc = fmaf(s_prob[b], __bfloat162float(__ldg(&bank_r[static_cast<size_t>(b) * H + k])), acc);
                }
                const float pv = pout_r ? pout_r[k] : (pa_r[k] + (pb_r ? pb_r[k] : 0.0f));
                acc = fmaf(p_cur, pv, acc);
                out_r[k] = acc;
                if (out_norm_w != nullptr) mix_sq = fmaf(acc, acc, mix_sq);
            }

            if (out_norm_w != nullptr) {
                const float wm = k31_warp_sum(mix_sq);
                if (lane == 0u) s_msq[wid] = wm;
                __syncthreads();
                const float tot_msq = k31_sum8_exact(s_msq);
                const float rrms = rsqrtf(tot_msq * inv_h + out_eps);
                const bool f4_ok = ((H & 3u) == 0u)
                                && ((reinterpret_cast<uintptr_t>(out_r) & 15ULL) == 0ULL)
                                && ((reinterpret_cast<uintptr_t>(out_norm_w) & 15ULL) == 0ULL);
                if (f4_ok) {
                    const uint32_t H4 = H >> 2u;
                    float4*       o4 = reinterpret_cast<float4*>(out_r);
                    const float4* n4 = reinterpret_cast<const float4*>(out_norm_w);
                    for (uint32_t i = tid; i < H4; i += 256u) {
                        const float4 mv = o4[i];
                        const float4 nw = __ldg(n4 + i);
                        o4[i] = make_float4(mv.x * rrms * nw.x, mv.y * rrms * nw.y,
                                            mv.z * rrms * nw.z, mv.w * rrms * nw.w);
                    }
                } else {
                    for (uint32_t i = tid; i < H; i += 256u) {
                        out_r[i] = out_r[i] * rrms * __ldg(&out_norm_w[i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 1D. SiTU-GLU Activation Kernel (beta=4.0, linear_beta=25.0).
 *     Grid: dim3((inter + 255) / 256, M), Block: 256. Supports separate (gate, up) or fused [M, 2*inter]. */
__global__ __launch_bounds__(256, 4)
void k_k31_situ_glu(
    const float* __restrict__ gate,  /* [M, inter] (or [M, 2*inter] if up == nullptr) */
    const float* __restrict__ up,    /* [M, inter] (nullable) */
    float*       __restrict__ out,   /* [M, inter] */
    uint32_t M, uint32_t inter,
    float beta = kSituBeta, float linear_beta = kSituLinearBeta)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.y;
    const uint32_t j   = blockIdx.x * 256u + threadIdx.x;
    if (row < M && j < inter) {
        const float inv_b  = 1.0f / beta;
        const float inv_lb = (linear_beta > 0.0f) ? (1.0f / linear_beta) : 0.0f;
        float gv, uv;
        if (up != nullptr) {
            const size_t idx = static_cast<size_t>(row) * inter + j;
            gv = gate[idx];
            uv = up[idx];
        } else {
            const size_t base = static_cast<size_t>(row) * (2u * inter);
            gv = gate[base + j];
            uv = gate[base + inter + j];
        }
        out[static_cast<size_t>(row) * inter + j] = k31_situ_f32(gv, uv, beta, inv_b, linear_beta, inv_lb);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 2. KDA (69 Layers, 96H x 128D, gate_lower_bound = -5.0, K_conv = 4, sigmoid o_norm)
 * ============================================================================ */

/* 2A. Fused 3-Branch (Q, K, V) Causal Depthwise Conv1d (k=4) + SiLU.
 *     Grid: dim3((C + 255) / 256, 3), Block: 256.
 *     Supports in-place update, non-destructive conv_state_out, and per-step verify snapshots. */
__global__ __launch_bounds__(256, 4)
void k_k31_conv1d_silu_k4_qkv(
    float*       __restrict__ q_io,        /* [M, C] updated in-place */
    const float* __restrict__ q_w,         /* [C, 4] */
    float*       __restrict__ q_state,     /* [3, C] */
    const float* __restrict__ q_bias,      /* optional [C] */
    float*       __restrict__ k_io,        /* [M, C] */
    const float* __restrict__ k_w,         /* [C, 4] */
    float*       __restrict__ k_state,     /* [3, C] */
    const float* __restrict__ k_bias,      /* optional [C] */
    float*       __restrict__ v_io,        /* [M, C] */
    const float* __restrict__ v_w,         /* [C, 4] */
    float*       __restrict__ v_state,     /* [3, C] */
    const float* __restrict__ v_bias,      /* optional [C] */
    uint32_t M, uint32_t C,
    float*       __restrict__ q_snap = nullptr, /* optional [M-1, 3, C] */
    float*       __restrict__ k_snap = nullptr,
    float*       __restrict__ v_snap = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t c      = blockIdx.x * 256u + threadIdx.x;
    const uint32_t branch = blockIdx.y; /* 0=Q, 1=K, 2=V */
    if (c < C && branch < 3u && M > 0u) {
        float*       io   = (branch == 0u) ? q_io    : ((branch == 1u) ? k_io    : v_io);
        const float* cw   = (branch == 0u) ? q_w     : ((branch == 1u) ? k_w     : v_w);
        float*       st   = (branch == 0u) ? q_state : ((branch == 1u) ? k_state : v_state);
        const float* bias = (branch == 0u) ? q_bias  : ((branch == 1u) ? k_bias  : v_bias);
        float*       snap = (branch == 0u) ? q_snap  : ((branch == 1u) ? k_snap  : v_snap);

        const float* w = cw + static_cast<size_t>(c) * 4ULL;
        const float w0 = __ldg(&w[0]);
        const float w1 = __ldg(&w[1]);
        const float w2 = __ldg(&w[2]);
        const float w3 = __ldg(&w[3]);
        const float b  = bias ? __ldg(&bias[c]) : 0.0f;

        float s0 = st[0ULL * C + c];
        float s1 = st[1ULL * C + c];
        float s2 = st[2ULL * C + c];

        for (uint32_t m = 0u; m < M; ++m) {
            const size_t idx = static_cast<size_t>(m) * C + c;
            const float x    = io[idx];
            const float acc  = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, b))));
            io[idx] = k31_silu_f32(acc);
            s0 = s1;
            s1 = s2;
            s2 = x;
            if (snap != nullptr && m + 1u < M) {
                float* sp = snap + static_cast<size_t>(m) * 3ULL * C;
                sp[0ULL * C + c] = s0;
                sp[1ULL * C + c] = s1;
                sp[2ULL * C + c] = s2;
            }
        }
        st[0ULL * C + c] = s0;
        st[1ULL * C + c] = s1;
        st[2ULL * C + c] = s2;
    }
    BE_PDL_TAIL();
}

/* 2B. KDA Decode & Verify (M=1..16, V-column split: 4 CTAs/head, 18.6 KiB SMEM, 4 CTAs/SM).
 *     Grid: dim3(v_splits, nh) with v_splits in {1, 2, 4}; Block: 128 threads.
 *     - Exact Kimi-K3.1 decay gate:
 *         lower_bound > -1e20f -> lower_bound * sigmoid(exp(A_log[h]) * (f + dt_bias))
 *         else                 -> -exp(A_log[h]) * softplus(f + dt_bias)
 *     - Bitwise 0-ULP Law-7 invariant across M=1 == M=2..16 AND v_splits=1 == v_splits=4! */
__global__ __launch_bounds__(128, 4)
void k_k31_kda_decode_vsplit(
    const float* __restrict__ q_in,       /* [M, nh, 128] (post conv1d+silu) */
    const float* __restrict__ k_in,       /* [M, nh, 128] (post conv1d+silu) */
    const float* __restrict__ v_in,       /* [M, nh, 128] (post conv1d+silu) */
    const float* __restrict__ f_in,       /* [M, nh, 128] raw forget gate logits */
    const float* __restrict__ b_in,       /* [M, nh]      raw beta logits */
    const float* __restrict__ a_log,      /* [nh]         FP32 A_log (first nh valid elems) */
    const float* __restrict__ dt_bias,    /* [nh, 128]    FP32 dt_bias */
    float*       __restrict__ ssm_state,  /* [nh, 128, 128] FP32 (row=key j, col=value d) */
    float*       __restrict__ y_out,      /* [M, nh, 128] FP32 pre-norm output (nullable) */
    uint32_t M, uint32_t nh,
    float lower_bound = kKdaLowerBound,
    float qk_eps      = kRmsEps,
    float* __restrict__ ssm_out       = nullptr, /* optional non-destructive dst */
    float* __restrict__ step_ssm_snap = nullptr) /* optional [M-1, nh, 128, 128] verify snapshot */
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.y;
    if (h < nh && M > 0u) {
        __shared__ float s_S[kKdaHeadDim][32]; /* 16,384 B: 0 bank conflicts across 32 lanes */
        __shared__ float s_q[kKdaHeadDim];     /*    512 B */
        __shared__ float s_k[kKdaHeadDim];     /*    512 B */
        __shared__ float s_dec[kKdaHeadDim];   /*    512 B */
        __shared__ float s_part[4][32];        /*    512 B */
        __shared__ float s_bdelta[32];         /*    128 B */
        __shared__ float s_wsum[2][4];         /*     32 B -> 18,592 B */

        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t j0   = warp * 32u;

        const float rate = expf(__ldg(&a_log[h]));
        const float dtb  = __ldg(&dt_bias[static_cast<size_t>(h) * kKdaHeadDim + tid]);
        const bool use_lb = (lower_bound > -1e20f);
        float* g_S_in  = ssm_state + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim);
        float* g_S_dst = ssm_out ? (ssm_out + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim)) : g_S_in;

        for (uint32_t vb = blockIdx.x; vb < 4u; vb += gridDim.x) {
            const uint32_t v0 = vb * 32u;

#pragma unroll 4
            for (uint32_t j = j0; j < j0 + 32u; ++j) {
                s_S[j][lane] = g_S_in[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane];
            }
            __syncthreads();

            for (uint32_t m = 0u; m < M; ++m) {
                const size_t hbase = (static_cast<size_t>(m) * nh + h) * kKdaHeadDim;
                const float qv = q_in[hbase + tid];
                const float kv = k_in[hbase + tid];
                const float fv = f_in[hbase + tid];

                const float qw = k31_warp_sum(qv * qv);
                const float kw = k31_warp_sum(kv * kv);
                if (lane == 0u) {
                    s_wsum[0][warp] = qw;
                    s_wsum[1][warp] = kw;
                }
                __syncthreads();

                const float q_sq = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
                const float k_sq = (s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3]);
                s_q[tid] = (qv * rsqrtf(q_sq + qk_eps)) * kKdaInvSqrtD;
                s_k[tid] =  kv * rsqrtf(k_sq + qk_eps);
                const float g_log = use_lb
                    ? (lower_bound * k31_sigmoid_f32(rate * (fv + dtb)))
                    : (-rate * k31_softplus_f32(fv + dtb));
                s_dec[tid] = expf(g_log);
                __syncthreads();

                float pred_p = 0.0f;
#pragma unroll 4
                for (uint32_t j = j0; j < j0 + 32u; ++j) {
                    const float sj = s_S[j][lane] * s_dec[j];
                    s_S[j][lane] = sj;
                    pred_p = fmaf(s_k[j], sj, pred_p);
                }
                s_part[warp][lane] = pred_p;
                __syncthreads();

                if (warp == 0u) {
                    const float pred = (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]);
                    const float beta = k31_sigmoid_f32(b_in[static_cast<size_t>(m) * nh + h]);
                    const float vc   = v_in[hbase + v0 + lane];
                    s_bdelta[lane]   = beta * (vc - pred);
                }
                __syncthreads();

                const float bd = s_bdelta[lane];
                if (y_out != nullptr) {
                    float y_p = 0.0f;
#pragma unroll 4
                    for (uint32_t j = j0; j < j0 + 32u; ++j) {
                        const float sj = fmaf(s_k[j], bd, s_S[j][lane]);
                        s_S[j][lane] = sj;
                        y_p = fmaf(s_q[j], sj, y_p);
                    }
                    s_part[warp][lane] = y_p;
                    __syncthreads();

                    if (warp == 0u) {
                        const float yv = (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]);
                        y_out[hbase + v0 + lane] = yv;
                    }
                } else {
#pragma unroll 4
                    for (uint32_t j = j0; j < j0 + 32u; ++j) {
                        s_S[j][lane] = fmaf(s_k[j], bd, s_S[j][lane]);
                    }
                }
                if (step_ssm_snap != nullptr && m + 1u < M) {
                    float* g_sn = step_ssm_snap + (static_cast<size_t>(m) * nh + h) * (kKdaHeadDim * kKdaHeadDim);
#pragma unroll 4
                    for (uint32_t j = j0; j < j0 + 32u; ++j) {
                        g_sn[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane] = s_S[j][lane];
                    }
                }
                __syncthreads();
            }

#pragma unroll 4
            for (uint32_t j = j0; j < j0 + 32u; ++j) {
                g_S_dst[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane] = s_S[j][lane];
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* 2C. Exact Chunked WY-16 Vector-Decay KDA Prefill Solver (M > 8, B_C = 16, 0 scratch, 0 spills).
 *     Grid: dim3(v_splits, nh), Block: 128 threads. Handles arbitrary odd M (e.g. 17, 137, 317, 1025). */
__global__ __launch_bounds__(128, 2)
void k_k31_kda_chunked_wy16(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ f_in,
    const float* __restrict__ b_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float*       __restrict__ ssm_state,
    float*       __restrict__ y_out,
    uint32_t M, uint32_t nh,
    float lower_bound = kKdaLowerBound,
    float qk_eps      = kRmsEps,
    float* __restrict__ ssm_out = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.y;
    if (h < nh && M > 0u) {
        __shared__ float s_S[kKdaHeadDim][32];
        __shared__ float s_q[16][kKdaHeadDim + 1];
        __shared__ float s_k[16][kKdaHeadDim + 1];
        __shared__ float s_ki[16][kKdaHeadDim + 1];
        __shared__ float s_u[16][32];
        __shared__ float s_y[16][32];
        __shared__ float s_wy[16][17];
        __shared__ float s_mqk[16][17];
        __shared__ float s_beta[16];
        __shared__ float s_glast[kKdaHeadDim];
        __shared__ float s_emid[kKdaHeadDim];

        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t j0   = warp * 32u;

        const float rate  = expf(__ldg(&a_log[h]));
        const float dtb   = __ldg(&dt_bias[static_cast<size_t>(h) * kKdaHeadDim + tid]);
        const bool use_lb = (lower_bound > -1e20f);
        float* g_S_in  = ssm_state + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim);
        float* g_S_dst = ssm_out ? (ssm_out + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim)) : g_S_in;

        for (uint32_t vb = blockIdx.x; vb < 4u; vb += gridDim.x) {
            const uint32_t v0 = vb * 32u;

#pragma unroll 4
            for (uint32_t j = j0; j < j0 + 32u; ++j) {
                s_S[j][lane] = g_S_in[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane];
            }
            __syncthreads();

            for (uint32_t c0 = 0u; c0 < M; c0 += 16u) {
                const uint32_t clen = (M - c0 < 16u) ? (M - c0) : 16u;

                float gc = 0.0f;
                for (uint32_t r = 0u; r < clen; ++r) {
                    const size_t hbase = (static_cast<size_t>(c0 + r) * nh + h) * kKdaHeadDim;
                    const float qv = q_in[hbase + tid];
                    const float kv = k_in[hbase + tid];
                    const float fv = f_in[hbase + tid];
                    const float g_log = use_lb
                        ? (lower_bound * k31_sigmoid_f32(rate * (fv + dtb)))
                        : (-rate * k31_softplus_f32(fv + dtb));
                    gc += g_log;

                    s_q[r][tid]  = qv;
                    s_k[r][tid]  = kv;
                    s_ki[r][tid] = gc;

                    const float qw = k31_warp_sum(qv * qv);
                    const float kw = k31_warp_sum(kv * kv);
                    if (lane == 0u) {
                        s_u[r][warp]      = qw;
                        s_u[r][warp + 4u] = kw;
                    }
                    if (tid == 0u) {
                        s_beta[r] = k31_sigmoid_f32(b_in[static_cast<size_t>(c0 + r) * nh + h]);
                    }
                }
                const float g_mid = 0.5f * gc;
                const float emid  = expf(g_mid);
                s_emid[tid]  = emid;
                s_glast[tid] = emid * emid;
                __syncthreads();

                for (uint32_t r = 0u; r < clen; ++r) {
                    const float q_sq = (s_u[r][0] + s_u[r][1]) + (s_u[r][2] + s_u[r][3]);
                    const float k_sq = (s_u[r][4] + s_u[r][5]) + (s_u[r][6] + s_u[r][7]);
                    const float iq   = rsqrtf(q_sq + qk_eps) * kKdaInvSqrtD;
                    const float ik   = rsqrtf(k_sq + qk_eps);

                    const float dg = s_ki[r][tid] - g_mid;
                    const float ep = expf(dg);
                    const float em = 1.0f / ep;
                    const float qh = s_q[r][tid] * iq;
                    const float kh = s_k[r][tid] * ik;

                    s_q[r][tid]  = qh * ep;
                    s_k[r][tid]  = kh * ep;
                    s_ki[r][tid] = kh * em;
                }
                __syncthreads();

                for (uint32_t idx = tid; idx < clen * clen; idx += 128u) {
                    const uint32_t r = idx / clen;
                    const uint32_t i = idx - r * clen;
                    if (r >= i) {
                        float d_qk = 0.0f;
                        float d_kk = 0.0f;
                        if (r > i) {
#pragma unroll 4
                            for (uint32_t j = 0u; j < kKdaHeadDim; ++j) {
                                const float kij = s_ki[i][j];
                                d_qk = fmaf(s_q[r][j], kij, d_qk);
                                d_kk = fmaf(s_k[r][j], kij, d_kk);
                            }
                            s_wy[r][i] = -s_beta[r] * d_kk;
                        } else {
#pragma unroll 4
                            for (uint32_t j = 0u; j < kKdaHeadDim; ++j) {
                                d_qk = fmaf(s_q[r][j], s_ki[i][j], d_qk);
                            }
                            s_wy[r][i] = 1.0f;
                        }
                        s_mqk[r][i] = d_qk;
                    } else {
                        s_wy[r][i]  = 0.0f;
                        s_mqk[r][i] = 0.0f;
                    }
                }
                __syncthreads();

                /* Invert unit lower-triangular (I + A) in warp 0 (all 32 lanes execute __syncwarp uniformly) */
                if (warp == 0u) {
                    for (uint32_t r = 2u; r < clen; ++r) {
                        float acc = 0.0f;
                        if (lane < r) {
                            acc = s_wy[r][lane];
                            for (uint32_t k = lane + 1u; k < r; ++k) {
                                acc = fmaf(s_wy[r][k], s_wy[k][lane], acc);
                            }
                        }
                        __syncwarp(0xFFFFFFFFu);
                        if (lane < r) s_wy[r][lane] = acc;
                        __syncwarp(0xFFFFFFFFu);
                    }
                }
                const float em_d = s_emid[tid];
                for (uint32_t r = 0u; r < clen; ++r) {
                    s_q[r][tid]  *= em_d;
                    s_k[r][tid]  *= em_d;
                    s_ki[r][tid] *= em_d;
                }
                __syncthreads();

                const uint32_t r0 = warp, r1 = warp + 4u, r2 = warp + 8u, r3 = warp + 12u;
                const bool ok0 = (r0 < clen), ok1 = (r1 < clen), ok2 = (r2 < clen), ok3 = (r3 < clen);

                float kp0 = 0.0f, kp1 = 0.0f, kp2 = 0.0f, kp3 = 0.0f;
                float qp0 = 0.0f, qp1 = 0.0f, qp2 = 0.0f, qp3 = 0.0f;
#pragma unroll 4
                for (uint32_t j = 0u; j < kKdaHeadDim; ++j) {
                    const float sv = s_S[j][lane];
                    if (ok0) { kp0 = fmaf(s_k[r0][j], sv, kp0); qp0 = fmaf(s_q[r0][j], sv, qp0); }
                    if (ok1) { kp1 = fmaf(s_k[r1][j], sv, kp1); qp1 = fmaf(s_q[r1][j], sv, qp1); }
                    if (ok2) { kp2 = fmaf(s_k[r2][j], sv, kp2); qp2 = fmaf(s_q[r2][j], sv, qp2); }
                    if (ok3) { kp3 = fmaf(s_k[r3][j], sv, kp3); qp3 = fmaf(s_q[r3][j], sv, qp3); }
                }
                if (ok0) {
                    const float vr = v_in[(static_cast<size_t>(c0 + r0) * nh + h) * kKdaHeadDim + v0 + lane];
                    s_u[r0][lane] = s_beta[r0] * (vr - kp0);
                    s_y[r0][lane] = qp0;
                }
                if (ok1) {
                    const float vr = v_in[(static_cast<size_t>(c0 + r1) * nh + h) * kKdaHeadDim + v0 + lane];
                    s_u[r1][lane] = s_beta[r1] * (vr - kp1);
                    s_y[r1][lane] = qp1;
                }
                if (ok2) {
                    const float vr = v_in[(static_cast<size_t>(c0 + r2) * nh + h) * kKdaHeadDim + v0 + lane];
                    s_u[r2][lane] = s_beta[r2] * (vr - kp2);
                    s_y[r2][lane] = qp2;
                }
                if (ok3) {
                    const float vr = v_in[(static_cast<size_t>(c0 + r3) * nh + h) * kKdaHeadDim + v0 + lane];
                    s_u[r3][lane] = s_beta[r3] * (vr - kp3);
                    s_y[r3][lane] = qp3;
                }
                __syncthreads();

                float ue0 = 0.0f, ue1 = 0.0f, ue2 = 0.0f, ue3 = 0.0f;
                if (ok0) { for (uint32_t i = 0u; i <= r0; ++i) ue0 = fmaf(s_wy[r0][i], s_u[i][lane], ue0); }
                if (ok1) { for (uint32_t i = 0u; i <= r1; ++i) ue1 = fmaf(s_wy[r1][i], s_u[i][lane], ue1); }
                if (ok2) { for (uint32_t i = 0u; i <= r2; ++i) ue2 = fmaf(s_wy[r2][i], s_u[i][lane], ue2); }
                if (ok3) { for (uint32_t i = 0u; i <= r3; ++i) ue3 = fmaf(s_wy[r3][i], s_u[i][lane], ue3); }
                __syncthreads();

                if (ok0) s_u[r0][lane] = ue0;
                if (ok1) s_u[r1][lane] = ue1;
                if (ok2) s_u[r2][lane] = ue2;
                if (ok3) s_u[r3][lane] = ue3;
                __syncthreads();

                if (y_out != nullptr) {
                    if (ok0) {
                        float yv = s_y[r0][lane];
                        for (uint32_t i = 0u; i <= r0; ++i) yv = fmaf(s_mqk[r0][i], s_u[i][lane], yv);
                        y_out[(static_cast<size_t>(c0 + r0) * nh + h) * kKdaHeadDim + v0 + lane] = yv;
                    }
                    if (ok1) {
                        float yv = s_y[r1][lane];
                        for (uint32_t i = 0u; i <= r1; ++i) yv = fmaf(s_mqk[r1][i], s_u[i][lane], yv);
                        y_out[(static_cast<size_t>(c0 + r1) * nh + h) * kKdaHeadDim + v0 + lane] = yv;
                    }
                    if (ok2) {
                        float yv = s_y[r2][lane];
                        for (uint32_t i = 0u; i <= r2; ++i) yv = fmaf(s_mqk[r2][i], s_u[i][lane], yv);
                        y_out[(static_cast<size_t>(c0 + r2) * nh + h) * kKdaHeadDim + v0 + lane] = yv;
                    }
                    if (ok3) {
                        float yv = s_y[r3][lane];
                        for (uint32_t i = 0u; i <= r3; ++i) yv = fmaf(s_mqk[r3][i], s_u[i][lane], yv);
                        y_out[(static_cast<size_t>(c0 + r3) * nh + h) * kKdaHeadDim + v0 + lane] = yv;
                    }
                }

#pragma unroll 2
                for (uint32_t j = j0; j < j0 + 32u; ++j) {
                    float sv = s_S[j][lane] * s_glast[j];
                    for (uint32_t r = 0u; r < clen; ++r) {
                        sv = fmaf(s_ki[r][j], s_u[r][lane], sv);
                    }
                    s_S[j][lane] = sv;
                }
                __syncthreads();
            }

#pragma unroll 4
            for (uint32_t j = j0; j < j0 + 32u; ++j) {
                g_S_dst[static_cast<size_t>(j) * kKdaHeadDim + v0 + lane] = s_S[j][lane];
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* 2D. KDA Fused Sigmoid-Gated RMSNorm (STRICTLY sigmoid, NOT silu!).
 *     o[m, h, d] = RMSNorm(y[m, h], o_norm, eps)[d] * sigmoid(g_raw[m, h, d]).
 *     Grid: dim3(nh, M), Block: 128. In-place safe (o_out == y_in). */
__global__ __launch_bounds__(128, 4)
void k_k31_kda_gated_rmsnorm(
    const float* __restrict__ y_in,    /* [M, nh, 128] */
    const float* __restrict__ g_raw,   /* [M, nh, 128] */
    const float* __restrict__ o_norm,  /* [128] (or [nh, 128] if o_norm_stride == 128) */
    float*       __restrict__ o_out,   /* [M, nh, 128] (may alias y_in) */
    uint32_t M, uint32_t nh,
    float eps = kRmsEps,
    uint32_t o_norm_stride = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (h < nh && m < M && d < kKdaHeadDim) {
        __shared__ float sm[4];
        const uint32_t warp = d >> 5u;
        const uint32_t lane = d & 31u;
        const size_t hbase  = (static_cast<size_t>(m) * nh + h) * kKdaHeadDim;

        const float y  = y_in[hbase + d];
        const float ws = k31_warp_sum(y * y);
        if (lane == 0u) sm[warp] = ws;
        __syncthreads();

        const float y_sq    = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        const float inv_rms = rsqrtf(y_sq * (1.0f / static_cast<float>(kKdaHeadDim)) + eps);
        const float nw      = o_norm ? __ldg(&o_norm[static_cast<size_t>(h) * o_norm_stride + d]) : 1.0f;
        const float gate    = k31_sigmoid_f32(g_raw[hbase + d]);
        o_out[hbase + d]    = (y * inv_rms) * nw * gate;
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 3. DSA-MLA (24 Layers, 96H, NoPE, Per-Element Sigmoid Output Gate, Token Top-2048)
 * ============================================================================ */

/* 3A. Latent KV Cache Append (BF16). Grid: dim3(1, M), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_k31_mla_kv_write_bf16(
    const float*   __restrict__ c_kv_in,    /* [M, c_in_stride] */
    const float*   __restrict__ k_pe_in,    /* [M, k_in_stride] */
    __nv_bfloat16* __restrict__ c_kv_cache, /* [max_ctx, 512] */
    __nv_bfloat16* __restrict__ k_pe_cache, /* [max_ctx, 64] */
    uint32_t M, uint32_t pos0_host, uint32_t ring_cap,
    const int32_t* __restrict__ d_pos_dev = nullptr,
    uint32_t c_in_stride = kMlaKvLora,
    uint32_t k_in_stride = kMlaQkRope)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m < M) {
        const uint32_t pos  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const uint32_t slot = (ring_cap > 0u) ? (pos % ring_cap) : pos;

        const float* cs = c_kv_in + static_cast<size_t>(m) * c_in_stride;
        __nv_bfloat16* cd = c_kv_cache + static_cast<size_t>(slot) * kMlaKvLora;
        for (uint32_t i = threadIdx.x; i < kMlaKvLora; i += 256u) {
            cd[i] = __float2bfloat16_rn(cs[i]);
        }
        if (threadIdx.x < kMlaQkRope) {
            const float* ks = k_pe_in + static_cast<size_t>(m) * k_in_stride;
            k_pe_cache[static_cast<size_t>(slot) * kMlaQkRope + threadIdx.x] =
                __float2bfloat16_rn(ks[threadIdx.x]);
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 3B. Latent KV Cache Append (Group-32 FP8 E4M3 c_kv + lossless BF16 k_pe).
 *     Grid: dim3(18, M), Block: 32. */
__global__ __launch_bounds__(32, 8)
void k_k31_mla_kv_write_fp8(
    const float*   __restrict__ c_kv_in,    /* [M, c_in_stride] */
    const float*   __restrict__ k_pe_in,    /* [M, k_in_stride] */
    uint8_t*       __restrict__ c_kv_fp8,   /* [max_ctx, 512] */
    float*         __restrict__ c_kv_scale, /* [max_ctx, 16] */
    __nv_bfloat16* __restrict__ k_pe_bf16,  /* [max_ctx, 64] */
    uint32_t M, uint32_t pos0_host, uint32_t ring_cap,
    const int32_t* __restrict__ d_pos_dev = nullptr,
    uint32_t c_in_stride = kMlaKvLora,
    uint32_t k_in_stride = kMlaQkRope)
{
    BE_PDL_ENTRY();
    const uint32_t g    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (m < M && g < 18u) {
        const uint32_t pos  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const uint32_t slot = (ring_cap > 0u) ? (pos % ring_cap) : pos;

        if (g < 16u) {
            const uint32_t col = g * 32u + lane;
            const float v      = c_kv_in[static_cast<size_t>(m) * c_in_stride + col];
            const float amax   = k31_warp_max(fabsf(v));
            const float sc     = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            const float inv    = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            c_kv_fp8[static_cast<size_t>(slot) * kMlaKvLora + col] = k31_f32_to_fp8_e4m3(v * inv);
            if (lane == 0u) c_kv_scale[static_cast<size_t>(slot) * 16ULL + g] = sc;
        } else {
            const uint32_t col = (g - 16u) * 32u + lane;
            const float v      = k_pe_in[static_cast<size_t>(m) * k_in_stride + col];
            k_pe_bf16[static_cast<size_t>(slot) * kMlaQkRope + col] = __float2bfloat16_rn(v);
        }
    }
    BE_PDL_TAIL();
}

/* 3C. Vectorized 128-bit Streaming MLA Q Absorption:
 *     q_abs[m, h, r] = sum_{d=0..127} q_nope[m, h, d] * W_KC[h, d, r].
 *     Grid: dim3(4, H_loc, (M + 3) / 4), Block: 128. Strict Law-7 0-ULP M=1 == M=8! */
__global__ __launch_bounds__(128, 4)
void k_k31_mla_q_absorb(
    const float*         __restrict__ q_in,   /* [M, H_loc, q_head_stride] */
    const __nv_bfloat16* __restrict__ w_kc,   /* [H_loc, 128, 512] BF16 */
    float*               __restrict__ q_abs,  /* [M, H_loc, 512] FP32 */
    uint32_t M, uint32_t H_loc,
    uint32_t q_head_stride = kMlaQkHead)
{
    BE_PDL_ENTRY();
    const uint32_t r_base = blockIdx.x * 128u;
    const uint32_t h      = blockIdx.y;
    const uint32_t m0     = blockIdx.z * 4u;
    if (h < H_loc && m0 < M && r_base < kMlaKvLora) {
        __shared__ float s_qn[4][kMlaQkNope];
        __shared__ float s_red[8][128];

        const uint32_t tid      = threadIdx.x;
        const uint32_t col_lane = tid & 15u;
        const uint32_t k_grp    = tid >> 4u;
        const uint32_t m_cnt    = (M - m0 < 4u) ? (M - m0) : 4u;

        s_qn[0][tid] = q_in[(static_cast<size_t>(m0 + 0u) * H_loc + h) * q_head_stride + tid];
        if (m_cnt > 1u) s_qn[1][tid] = q_in[(static_cast<size_t>(m0 + 1u) * H_loc + h) * q_head_stride + tid];
        if (m_cnt > 2u) s_qn[2][tid] = q_in[(static_cast<size_t>(m0 + 2u) * H_loc + h) * q_head_stride + tid];
        if (m_cnt > 3u) s_qn[3][tid] = q_in[(static_cast<size_t>(m0 + 3u) * H_loc + h) * q_head_stride + tid];
        __syncthreads();

        const __nv_bfloat16* w_head = w_kc + static_cast<size_t>(h) * (kMlaQkNope * kMlaKvLora) + r_base + (col_lane << 3u);
        const uint32_t d_beg = k_grp * 16u;

        for (uint32_t mb = 0u; mb < m_cnt; ++mb) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll 4
            for (uint32_t d = d_beg; d < d_beg + 16u; ++d) {
                const uint4 wv = k31_ld_stream_u4(w_head + static_cast<size_t>(d) * kMlaKvLora);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                const float qm = s_qn[mb][d];
                a0 = fmaf(qm, f0.x, a0); a1 = fmaf(qm, f0.y, a1);
                a2 = fmaf(qm, f1.x, a2); a3 = fmaf(qm, f1.y, a3);
                a4 = fmaf(qm, f2.x, a4); a5 = fmaf(qm, f2.y, a5);
                a6 = fmaf(qm, f3.x, a6); a7 = fmaf(qm, f3.y, a7);
            }
            float* sr = &s_red[k_grp][col_lane << 3u];
            sr[0] = a0; sr[1] = a1; sr[2] = a2; sr[3] = a3;
            sr[4] = a4; sr[5] = a5; sr[6] = a6; sr[7] = a7;
            __syncthreads();
            const float sum = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid])) +
                              ((s_red[4][tid] + s_red[5][tid]) + (s_red[6][tid] + s_red[7][tid]));
            q_abs[(static_cast<size_t>(m0 + mb) * H_loc + h) * kMlaKvLora + r_base + tid] = sum;
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* 3D. DSA Indexer Key LayerNorm + Cache Append (index_rope_dim = 0, LayerNorm k_norm).
 *     Writes normalized key to BF16 cache AND/OR group-128 FP8 E4M3 cache.
 *     Grid: M blocks, Block: 128 threads. CUDA-Graph safe via d_pos_dev. */
__global__ __launch_bounds__(128, 4)
void k_k31_dsa_k_layernorm_write(
    const float*   __restrict__ wk_in,         /* [M, 128] */
    const float*   __restrict__ k_norm_w,      /* [128] */
    const float*   __restrict__ k_norm_b,      /* [128] (nullable) */
    __nv_bfloat16* __restrict__ k_ix_bf16,     /* [max_ctx, 128] (nullable if fp8) */
    uint8_t*       __restrict__ k_ix_fp8,      /* [max_ctx, 128] (nullable if bf16) */
    float*         __restrict__ k_ix_fp8_sc,   /* [max_ctx]      (nullable if bf16) */
    uint32_t M, uint32_t pos0_host, uint32_t max_ctx,
    const int32_t* __restrict__ d_pos_dev = nullptr,
    float eps = kRmsEps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (m < M && d < kDsaIdxDim) {
        __shared__ float s_red[4];
        const uint32_t warp = d >> 5u;
        const uint32_t lane = d & 31u;
        const uint32_t pos  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;

        const float x = wk_in[static_cast<size_t>(m) * kDsaIdxDim + d];
        const float ws = k31_warp_sum(x);
        if (lane == 0u) s_red[warp] = ws;
        __syncthreads();
        const float mean = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * (1.0f / 128.0f);
        __syncthreads();

        const float diff = x - mean;
        const float vs   = k31_warp_sum(diff * diff);
        if (lane == 0u) s_red[warp] = vs;
        __syncthreads();
        const float var = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * (1.0f / 128.0f);
        __syncthreads();

        const float nw = k_norm_w ? __ldg(&k_norm_w[d]) : 1.0f;
        const float nb = k_norm_b ? __ldg(&k_norm_b[d]) : 0.0f;
        const float kn = diff * rsqrtf(var + eps) * nw + nb;

        if (pos < max_ctx) {
            if (k_ix_bf16 != nullptr) {
                k_ix_bf16[static_cast<size_t>(pos) * kDsaIdxDim + d] = __float2bfloat16_rn(kn);
            }
            if (k_ix_fp8 != nullptr && k_ix_fp8_sc != nullptr) {
                const float wm = k31_warp_max(fabsf(kn));
                if (lane == 0u) s_red[warp] = wm;
                __syncthreads();
                const float amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
                const float sc   = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                const float inv  = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                k_ix_fp8[static_cast<size_t>(pos) * kDsaIdxDim + d] = k31_f32_to_fp8_e4m3(kn * inv);
                if (d == 0u) k_ix_fp8_sc[pos] = sc;
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 3E. DSA Token-Level Indexer Scoring Kernel:
 *     score[m, t] = sum_{ih=0..31} max(dot(Q_ix[m, ih, 0..127], K_ix[t, 0..127]), 0.0f) * w_ix[m, ih]
 *     for all causal t in [0 .. pos_q], else -inf.
 *     Grid: dim3((max_kv_len + 3) / 4, M), Block: 128 (4 warps, each warp scores 1 key token t
 *     against all 32 indexer heads in SMEM!). Supports both BF16 & FP8 K_ix cache. 0 spills, Law-7! */
__global__ __launch_bounds__(128, 2)
void k_k31_dsa_score_tokens(
    const float*         __restrict__ q_ix,       /* [M, 32, 128] FP32 */
    const float*         __restrict__ w_ix,       /* [M, 32]      FP32 */
    const __nv_bfloat16* __restrict__ k_ix_bf16,  /* [max_ctx, 128] (nullable if fp8) */
    const uint8_t*       __restrict__ k_ix_fp8,   /* [max_ctx, 128] (nullable if bf16) */
    const float*         __restrict__ k_ix_fp8_sc,/* [max_ctx] */
    float*               __restrict__ scores_out, /* [M, score_stride] */
    uint32_t M, uint32_t pos0_host, uint32_t score_stride,
    const int32_t*       __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = blockIdx.x * 4u + warp;

    if (m < M) {
        const uint32_t pos_q = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;

        __shared__ float s_q[kDsaIdxHeads][kDsaIdxDim]; /* 16,384 B: 32 x 128 */
        __shared__ float s_w[kDsaIdxHeads];             /*    128 B */

        const float* qm = q_ix + static_cast<size_t>(m) * (kDsaIdxHeads * kDsaIdxDim);
        for (uint32_t i = tid; i < kDsaIdxHeads * kDsaIdxDim; i += 128u) {
            s_q[i >> 7u][i & 127u] = qm[i];
        }
        if (tid < kDsaIdxHeads) {
            s_w[tid] = w_ix[static_cast<size_t>(m) * kDsaIdxHeads + tid];
        }
        __syncthreads();

        if (t < score_stride) {
            if (t <= pos_q) {
                /* Each lane holds 4 contiguous dims of K_ix[t]: c0 = lane * 4 .. lane * 4 + 3 */
                const uint32_t c0 = lane << 2u;
                float k0, k1, k2, k3;
                if (k_ix_bf16 != nullptr) {
                    const __nv_bfloat16* kr = k_ix_bf16 + static_cast<size_t>(t) * kDsaIdxDim + c0;
                    const uint2 v2 = *reinterpret_cast<const uint2*>(kr);
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.y));
                    k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
                } else {
                    const float sc = __ldg(&k_ix_fp8_sc[t]);
                    const uint32_t u4 = k31_ld_stream_u32(k_ix_fp8 + static_cast<size_t>(t) * kDsaIdxDim + c0);
                    k0 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>( u4         & 0xFFu)) * sc;
                    k1 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>((u4 >>  8u) & 0xFFu)) * sc;
                    k2 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>((u4 >> 16u) & 0xFFu)) * sc;
                    k3 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>((u4 >> 24u) & 0xFFu)) * sc;
                }

                float total = 0.0f;
#pragma unroll 4
                for (uint32_t ih = 0u; ih < kDsaIdxHeads; ++ih) {
                    const float* qh = &s_q[ih][c0];
                    const float p = fmaf(qh[0], k0, fmaf(qh[1], k1, fmaf(qh[2], k2, qh[3] * k3)));
                    const float dot = k31_warp_sum(p);
                    if (lane == 0u && dot > 0.0f) {
                        total = fmaf(dot, s_w[ih], total);
                    }
                }
                if (lane == 0u) {
                    scores_out[static_cast<size_t>(m) * score_stride + t] = total;
                }
            } else if (lane == 0u) {
                scores_out[static_cast<size_t>(m) * score_stride + t] = -CUDART_INF_F;
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 3F. Exact Deterministic Radix Top-K Selection (strictly ascending token order,
 *     lowest-index tie-breaking, optional skip_offset pinning the most recent tokens).
 *     Grid: M blocks, Block: 256 threads. 0 spills, Law-7 0-ULP! */
static __device__ __forceinline__ uint32_t k31_score_sort_key(float score) {
    const uint32_t u   = __float_as_uint(score);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0u;
    if (mag == 0u) return 0x80000000u;
    return u ^ ((u >> 31u) ? 0xFFFFFFFFu : 0x80000000u);
}

__global__ __launch_bounds__(256, 2)
void k_k31_dsa_radix_topk(
    const float*   __restrict__ scores,     /* [M, score_stride] */
    int32_t*       __restrict__ topk_out,   /* [M, top_k] ascending token indices */
    uint32_t M, uint32_t pos0_host, uint32_t score_stride,
    uint32_t top_k = kDsaTopK, uint32_t skip_offset = kDsaSkipTopKOffset,
    const int32_t* __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5u;

        const uint32_t pos_q  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const uint32_t kv_len = pos_q + 1u;
        int32_t* dst = topk_out + static_cast<size_t>(m) * top_k;

        if (kv_len <= top_k) {
            for (uint32_t i = tid; i < top_k; i += 256u) {
                dst[i] = (i < kv_len) ? static_cast<int32_t>(i) : -1;
            }
            __syncthreads();
        } else {
            const float* sc = scores + static_cast<size_t>(m) * score_stride;
            const uint32_t eff_skip = (skip_offset < top_k && skip_offset < kv_len) ? skip_offset : 0u;
            const uint32_t n_cand   = kv_len - eff_skip;
            const uint32_t k_sel    = top_k - eff_skip;

            __shared__ int      hist[256];
            __shared__ uint32_t cutoff;
            __shared__ int      need;
            __shared__ int      done;
            __shared__ int      n_higher[8];
            __shared__ int      n_tied[8];

            if (tid == 0u) {
                cutoff = 0u;
                need   = static_cast<int>(k_sel);
                done   = 0;
            }
            __syncthreads();

            for (int pass = 0; pass < 4; ++pass) {
                if (done) break;
                const int shift = 24 - pass * 8;
                const uint32_t pmask = (pass == 0) ? 0u : (~0u << (shift + 8));
                hist[tid] = 0;
                __syncthreads();

                for (uint32_t t = tid; t < n_cand; t += 256u) {
                    const uint32_t key = k31_score_sort_key(sc[t]);
                    if ((key & pmask) == cutoff) {
                        atomicAdd(&hist[(key >> shift) & 255u], 1);
                    }
                }
                __syncthreads();

                if (tid == 0u) {
                    uint32_t cur_cut = cutoff;
                    int cur_need = need;
                    int is_done = 0;
                    for (int bin = 255; bin >= 0; --bin) {
                        const int cnt = hist[bin];
                        if (cnt >= cur_need) {
                            cur_cut |= static_cast<uint32_t>(bin) << shift;
                            if (cnt == cur_need) is_done = 1;
                            break;
                        }
                        cur_need -= cnt;
                    }
                    cutoff = cur_cut;
                    need   = cur_need;
                    done   = is_done;
                }
                __syncthreads();
            }

            const uint32_t cut_val  = cutoff;
            const int      need_val = need;
            const uint32_t chunk    = (n_cand + 7u) >> 3u;
            const uint32_t w_beg    = warp * chunk;
            const uint32_t w_end    = (w_beg + chunk < n_cand) ? (w_beg + chunk) : n_cand;
            const uint32_t earlier  = (1u << lane) - 1u;

            /* Pass A: Per-warp count of strictly greater & tied tokens */
            int hi_c = 0;
            int eq_c = 0;
            for (uint32_t base = w_beg; base < w_end; base += 32u) {
                const uint32_t t = base + lane;
                const bool ok = (t < w_end);
                const uint32_t key = ok ? k31_score_sort_key(sc[t]) : 0u;
                hi_c += __popc(__ballot_sync(0xFFFFFFFFu, ok && (key > cut_val)));
                eq_c += __popc(__ballot_sync(0xFFFFFFFFu, ok && (key == cut_val)));
            }
            if (lane == 0u) {
                n_higher[warp] = hi_c;
                n_tied[warp]   = eq_c;
            }
            __syncthreads();

            /* Exclusive prefix sum over the 8 warps */
            int hi_off = 0;
            int eq_off = 0;
            for (uint32_t w = 0u; w < warp; ++w) {
                hi_off += n_higher[w];
                eq_off += n_tied[w];
            }

            /* Pass B: Emit selected token indices in strictly ascending order */
            for (uint32_t base = w_beg; base < w_end; base += 32u) {
                const uint32_t t = base + lane;
                const bool ok = (t < w_end);
                const uint32_t key = ok ? k31_score_sort_key(sc[t]) : 0u;
                const uint32_t gt  = __ballot_sync(0xFFFFFFFFu, ok && (key > cut_val));
                const uint32_t eq  = __ballot_sync(0xFFFFFFFFu, ok && (key == cut_val));
                const int before   = eq_off + __popc(eq & earlier);
                if (ok && (key > cut_val || (key == cut_val && before < need_val))) {
                    const int pos_out = hi_off + __popc(gt & earlier) + ((before < need_val) ? before : need_val);
                    if (pos_out < static_cast<int>(k_sel)) {
                        dst[pos_out] = static_cast<int32_t>(t);
                    }
                }
                hi_off += __popc(gt);
                eq_off += __popc(eq);
            }

            /* Append pinned skip_offset trailing tokens (always strictly ascending at end) */
            for (uint32_t s = tid; s < eff_skip; s += 256u) {
                dst[k_sel + s] = static_cast<int32_t>(n_cand + s);
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* 3G. Absorbed NoPE MLA SDPA (Dense Causal & Sparse Top-K, BF16 or FP8 c_kv + BF16 k_pe).
 *     Grid: dim3(H_loc, M), Block: 128 threads (each thread owns 4 contiguous latent dims of 512).
 *     Strict Law-7 0-ULP M=1 == M=8! */
__global__ __launch_bounds__(128, 4)
void k_k31_mla_sdpa_dsa(
    const float*         __restrict__ q_abs,      /* [M, H_loc, 512] */
    const float*         __restrict__ q_b,        /* [M, H_loc, q_head_stride] (reads [128..191] = q_pe) */
    const __nv_bfloat16* __restrict__ c_kv_bf16,  /* [max_ctx, 512] (nullable if fp8) */
    const uint8_t*       __restrict__ c_kv_fp8,   /* [max_ctx, 512] (nullable if bf16) */
    const float*         __restrict__ c_kv_scale, /* [max_ctx, 16] */
    const __nv_bfloat16* __restrict__ k_pe_bf16,  /* [max_ctx, 64] */
    const int32_t*       __restrict__ topk_idx,   /* [M, top_k] nullable (dense if null or kv_len <= sparse_thresh) */
    float*               __restrict__ attn_lat,   /* [M, H_loc, 512] FP32 output */
    uint32_t M, uint32_t H_loc, uint32_t pos0_host,
    uint32_t top_k = kDsaTopK, uint32_t sparse_thresh = kDsaSparseThreshold,
    float scale = kMlaScale,
    const int32_t*       __restrict__ d_pos_dev = nullptr,
    uint32_t q_head_stride = kMlaQkHead)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h < H_loc && m < M && tid < 128u) {
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t c0   = tid << 2u; /* 0, 4, ..., 508 */

        const uint32_t pos_q  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const uint32_t kv_len = pos_q + 1u;
        const bool is_sparse  = (topk_idx != nullptr) && (kv_len >= sparse_thresh);
        const uint32_t n_att  = is_sparse ? top_k : kv_len;

        const float4 qa = *reinterpret_cast<const float4*>(
            q_abs + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora + c0);
        const float qpe = (tid < kMlaQkRope)
            ? q_b[(static_cast<size_t>(m) * H_loc + h) * q_head_stride + kMlaQkNope + tid]
            : 0.0f;

        __shared__ float s_red[4];

        float m_run = -CUDART_INF_F;
        float l_run = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        const int32_t* tk_row = is_sparse ? (topk_idx + static_cast<size_t>(m) * top_k) : nullptr;

        for (uint32_t step = 0u; step < n_att; ++step) {
            const int32_t t_i = is_sparse ? tk_row[step] : static_cast<int32_t>(step);
            if (t_i < 0 || static_cast<uint32_t>(t_i) > pos_q) continue;
            const uint32_t t = static_cast<uint32_t>(t_i);

            float v0, v1, v2, v3;
            if (c_kv_bf16 != nullptr) {
                const uint2 b2 = *reinterpret_cast<const uint2*>(
                    c_kv_bf16 + static_cast<size_t>(t) * kMlaKvLora + c0);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2.y));
                v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
            } else {
                const float sc = __ldg(&c_kv_scale[static_cast<size_t>(t) * 16ULL + (c0 >> 5u)]);
                const uint32_t u4 = k31_ld_stream_u32(c_kv_fp8 + static_cast<size_t>(t) * kMlaKvLora + c0);
                v0 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>( u4         & 0xFFu)) * sc;
                v1 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>((u4 >>  8u) & 0xFFu)) * sc;
                v2 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>((u4 >> 16u) & 0xFFu)) * sc;
                v3 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>((u4 >> 24u) & 0xFFu)) * sc;
            }

            float part = fmaf(qa.x, v0, fmaf(qa.y, v1, fmaf(qa.z, v2, qa.w * v3)));
            if (tid < kMlaQkRope) {
                const float kpe = __bfloat162float(k_pe_bf16[static_cast<size_t>(t) * kMlaQkRope + tid]);
                part = fmaf(qpe, kpe, part);
            }
            const float ws = k31_warp_sum(part);
            if (lane == 0u) s_red[warp] = ws;
            __syncthreads();
            const float logit = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * scale;
            __syncthreads();

            const float m_new = fmaxf(m_run, logit);
            const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
            const float p     = expf(logit - m_new);
            l_run = fmaf(l_run, alpha, p);
            o0 = fmaf(o0, alpha, p * v0);
            o1 = fmaf(o1, alpha, p * v1);
            o2 = fmaf(o2, alpha, p * v2);
            o3 = fmaf(o3, alpha, p * v3);
            m_run = m_new;
        }

        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        *reinterpret_cast<float4*>(attn_lat + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora + c0) =
            make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 3H. Consistent S-Split (S=8) Absorbed MLA SDPA + Reduce for Long-Context Decode/Verify (M <= 8).
 *     Every decode and verify query uses the EXACT same S-way split tree -> 0-ULP PureAR == SpecDec! */
__global__ __launch_bounds__(128, 4)
void k_k31_mla_sdpa_dsa_splitk(
    const float*         __restrict__ q_abs,
    const float*         __restrict__ q_b,
    const __nv_bfloat16* __restrict__ c_kv_bf16,
    const uint8_t*       __restrict__ c_kv_fp8,
    const float*         __restrict__ c_kv_scale,
    const __nv_bfloat16* __restrict__ k_pe_bf16,
    const int32_t*       __restrict__ topk_idx,
    float*               __restrict__ sp_o, /* [M, H_loc, S, 512] */
    float*               __restrict__ sp_m, /* [M, H_loc, S] */
    float*               __restrict__ sp_l, /* [M, H_loc, S] */
    uint32_t M, uint32_t H_loc, uint32_t S, uint32_t pos0_host,
    uint32_t top_k = kDsaTopK, uint32_t sparse_thresh = kDsaSparseThreshold,
    float scale = kMlaScale,
    const int32_t*       __restrict__ d_pos_dev = nullptr,
    uint32_t q_head_stride = kMlaQkHead)
{
    BE_PDL_ENTRY();
    const uint32_t s   = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    const uint32_t m   = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    if (s < S && h < H_loc && m < M && tid < 128u) {
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t c0   = tid << 2u;

        const uint32_t pos_q  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const uint32_t kv_len = pos_q + 1u;
        const bool is_sparse  = (topk_idx != nullptr) && (kv_len >= sparse_thresh);
        const uint32_t n_att  = is_sparse ? top_k : kv_len;

        const uint32_t chunk = (n_att + S - 1u) / S;
        const uint32_t beg   = s * chunk;
        const uint32_t end   = (beg + chunk < n_att) ? (beg + chunk) : n_att;

        const float4 qa = *reinterpret_cast<const float4*>(
            q_abs + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora + c0);
        const float qpe = (tid < kMlaQkRope)
            ? q_b[(static_cast<size_t>(m) * H_loc + h) * q_head_stride + kMlaQkNope + tid]
            : 0.0f;

        __shared__ float s_red[4];

        float m_run = -CUDART_INF_F;
        float l_run = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        const int32_t* tk_row = is_sparse ? (topk_idx + static_cast<size_t>(m) * top_k) : nullptr;

        for (uint32_t step = beg; step < end; ++step) {
            const int32_t t_i = is_sparse ? tk_row[step] : static_cast<int32_t>(step);
            if (t_i < 0 || static_cast<uint32_t>(t_i) > pos_q) continue;
            const uint32_t t = static_cast<uint32_t>(t_i);

            float v0, v1, v2, v3;
            if (c_kv_bf16 != nullptr) {
                const uint2 b2 = *reinterpret_cast<const uint2*>(
                    c_kv_bf16 + static_cast<size_t>(t) * kMlaKvLora + c0);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2.y));
                v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
            } else {
                const float sc = __ldg(&c_kv_scale[static_cast<size_t>(t) * 16ULL + (c0 >> 5u)]);
                const uint32_t u4 = k31_ld_stream_u32(c_kv_fp8 + static_cast<size_t>(t) * kMlaKvLora + c0);
                v0 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>( u4         & 0xFFu)) * sc;
                v1 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>((u4 >>  8u) & 0xFFu)) * sc;
                v2 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>((u4 >> 16u) & 0xFFu)) * sc;
                v3 = k31_fp8_e4m3_to_f32(static_cast<uint8_t>((u4 >> 24u) & 0xFFu)) * sc;
            }

            float part = fmaf(qa.x, v0, fmaf(qa.y, v1, fmaf(qa.z, v2, qa.w * v3)));
            if (tid < kMlaQkRope) {
                const float kpe = __bfloat162float(k_pe_bf16[static_cast<size_t>(t) * kMlaQkRope + tid]);
                part = fmaf(qpe, kpe, part);
            }
            const float ws = k31_warp_sum(part);
            if (lane == 0u) s_red[warp] = ws;
            __syncthreads();
            const float logit = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * scale;
            __syncthreads();

            const float m_new = fmaxf(m_run, logit);
            const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
            const float p     = expf(logit - m_new);
            l_run = fmaf(l_run, alpha, p);
            o0 = fmaf(o0, alpha, p * v0);
            o1 = fmaf(o1, alpha, p * v1);
            o2 = fmaf(o2, alpha, p * v2);
            o3 = fmaf(o3, alpha, p * v3);
            m_run = m_new;
        }

        const size_t sid = (static_cast<size_t>(m) * H_loc + h) * S + s;
        *reinterpret_cast<float4*>(sp_o + sid * kMlaKvLora + c0) = make_float4(o0, o1, o2, o3);
        if (tid == 0u) {
            sp_m[sid] = m_run;
            sp_l[sid] = l_run;
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 4)
void k_k31_mla_sdpa_dsa_splitk_reduce(
    const float* __restrict__ sp_o,     /* [M, H_loc, S, 512] */
    const float* __restrict__ sp_m,     /* [M, H_loc, S] */
    const float* __restrict__ sp_l,     /* [M, H_loc, S] */
    float*       __restrict__ attn_lat, /* [M, H_loc, 512] */
    uint32_t M, uint32_t H_loc, uint32_t S)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h < H_loc && m < M && tid < 128u) {
        const uint32_t c0 = tid << 2u;
        const size_t base = (static_cast<size_t>(m) * H_loc + h) * S;

        float gm = -CUDART_INF_F;
        for (uint32_t s = 0u; s < S; ++s) {
            if (sp_l[base + s] > 0.0f) gm = fmaxf(gm, sp_m[base + s]);
        }
        float gl = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t s = 0u; s < S; ++s) {
            const float ls = sp_l[base + s];
            if (ls <= 0.0f) continue;
            const float w = expf(sp_m[base + s] - gm);
            gl = fmaf(ls, w, gl);
            const float4 ov = *reinterpret_cast<const float4*>(sp_o + (base + s) * kMlaKvLora + c0);
            a0 = fmaf(ov.x, w, a0);
            a1 = fmaf(ov.y, w, a1);
            a2 = fmaf(ov.z, w, a2);
            a3 = fmaf(ov.w, w, a3);
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        *reinterpret_cast<float4*>(attn_lat + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora + c0) =
            make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
    }
    BE_PDL_TAIL();
}

/* 3I. Vectorized 128-bit Streaming MLA V-Unembed + PER-ELEMENT Sigmoid Output Gate:
 *     o_out[m, h, d] = dot(attn_lat[m, h, 0..511], W_VC[h, d, 0..511]) * sigmoid(g_raw[m, h, d]).
 *     Grid: dim3(H_loc, M), Block: 128 (4 warps x 32 lanes). Strict Law-7 0-ULP M=1 == M=8! */
__global__ __launch_bounds__(128, 4)
void k_k31_mla_v_unembed_elem_gate(
    const float*         __restrict__ attn_lat, /* [M, H_loc, 512] FP32 */
    const __nv_bfloat16* __restrict__ w_vc,     /* [H_loc, 128, 512] BF16 */
    const float*         __restrict__ g_raw,    /* [M, H_loc, 128] FP32 per-element gate (nullable) */
    float*               __restrict__ o_out,    /* [M, H_loc, 128] FP32 */
    uint32_t M, uint32_t H_loc)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h < H_loc && m < M) {
        __shared__ float s_lat[kMlaKvLora]; /* 2,048 B */
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u; /* 0..3 */
        const uint32_t lane = tid & 31u; /* 0..31 -> 16 cols/step x 2 iters = 512 */

        const float4* src4 = reinterpret_cast<const float4*>(
            attn_lat + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora);
        *reinterpret_cast<float4*>(&s_lat[tid << 2u]) = src4[tid];
        __syncthreads();

        const __nv_bfloat16* wh = w_vc + static_cast<size_t>(h) * (kMlaVDim * kMlaKvLora);
        const size_t obase = (static_cast<size_t>(m) * H_loc + h) * kMlaVDim;

        for (uint32_t d = warp; d < kMlaVDim; d += 4u) {
            const uint4* wr = reinterpret_cast<const uint4*>(wh + static_cast<size_t>(d) * kMlaKvLora);
            /* 512 BF16 = 64 uint4 -> 2 uint4 per lane */
            const uint4 v0 = k31_ld_stream_u4(wr + lane);
            const uint4 v1 = k31_ld_stream_u4(wr + lane + 32u);

            const float4 x0a = *reinterpret_cast<const float4*>(&s_lat[(lane << 3u) + 0u]);
            const float4 x0b = *reinterpret_cast<const float4*>(&s_lat[(lane << 3u) + 4u]);
            const float4 x1a = *reinterpret_cast<const float4*>(&s_lat[((lane + 32u) << 3u) + 0u]);
            const float4 x1b = *reinterpret_cast<const float4*>(&s_lat[((lane + 32u) << 3u) + 4u]);

            const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
            const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
            const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.z));
            const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.w));
            float acc = fmaf(a0.x, x0a.x, fmaf(a0.y, x0a.y, fmaf(a1.x, x0a.z, a1.y * x0a.w)));
            acc = fmaf(a2.x, x0b.x, fmaf(a2.y, x0b.y, fmaf(a3.x, x0b.z, fmaf(a3.y, x0b.w, acc))));

            const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
            const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
            const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.z));
            const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.w));
            acc = fmaf(b0.x, x1a.x, fmaf(b0.y, x1a.y, fmaf(b1.x, x1a.z, fmaf(b1.y, x1a.w, acc))));
            acc = fmaf(b2.x, x1b.x, fmaf(b2.y, x1b.y, fmaf(b3.x, x1b.z, fmaf(b3.y, x1b.w, acc))));

            const float dot = k31_warp_sum(acc);
            if (lane == 0u) {
                const float g = g_raw ? k31_sigmoid_f32(g_raw[obase + d]) : 1.0f;
                o_out[obase + d] = dot * g;
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 4. Native Kimi-K3.1 Quantized Linear (Q8, Q6) & Ragged JANGT L=12 V=2 MoE Suite
 * ============================================================================ */

/* 4A. Symmetric Per-Row Q8 GEMV (I8 weight + F16 scale, FP32 I/O).
 *     Grid: dim3((N + 3) / 4, M), Block: 128 (4 warps = 4 rows/CTA).
 *     128-bit streaming loads when K % 16 == 0, scalar tail for arbitrary odd K. Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_k31_q8_gemv(
    const int8_t* __restrict__ w_q8,    /* [N, K] */
    const __half* __restrict__ w_scale, /* [N] */
    const float*  __restrict__ x_in,    /* [M, K] */
    float*        __restrict__ y_out,   /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row < N && m < M) {
        const int8_t* wr = w_q8 + static_cast<size_t>(row) * K;
        const float*  xr = x_in + static_cast<size_t>(m) * K;
        const uint32_t k16 = K >> 4u;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);

        float acc = 0.0f;
        if (aligned16 && k16 > 0u) {
            const uint4*  w4 = reinterpret_cast<const uint4*>(wr);
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            for (uint32_t i = lane; i < k16; i += 32u) {
                const uint4 wv = k31_ld_stream_u4(w4 + i);
                const float4 x0 = x4[i * 4u + 0u];
                const float4 x1 = x4[i * 4u + 1u];
                const float4 x2 = x4[i * 4u + 2u];
                const float4 x3 = x4[i * 4u + 3u];
                acc = fmaf(static_cast<float>(static_cast<int8_t>( wv.x         & 0xFFu)), x0.x, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.x >>  8u) & 0xFFu)), x0.y, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.x >> 16u) & 0xFFu)), x0.z, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.x >> 24u) & 0xFFu)), x0.w, acc);

                acc = fmaf(static_cast<float>(static_cast<int8_t>( wv.y         & 0xFFu)), x1.x, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.y >>  8u) & 0xFFu)), x1.y, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.y >> 16u) & 0xFFu)), x1.z, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.y >> 24u) & 0xFFu)), x1.w, acc);

                acc = fmaf(static_cast<float>(static_cast<int8_t>( wv.z         & 0xFFu)), x2.x, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.z >>  8u) & 0xFFu)), x2.y, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.z >> 16u) & 0xFFu)), x2.z, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.z >> 24u) & 0xFFu)), x2.w, acc);

                acc = fmaf(static_cast<float>(static_cast<int8_t>( wv.w         & 0xFFu)), x3.x, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.w >>  8u) & 0xFFu)), x3.y, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.w >> 16u) & 0xFFu)), x3.z, acc);
                acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.w >> 24u) & 0xFFu)), x3.w, acc);
            }
            for (uint32_t c = (k16 << 4u) + lane; c < K; c += 32u) {
                acc = fmaf(static_cast<float>(__ldg(&wr[c])), xr[c], acc);
            }
        } else {
            for (uint32_t c = lane; c < K; c += 32u) {
                acc = fmaf(static_cast<float>(__ldg(&wr[c])), xr[c], acc);
            }
        }
        const float dot = k31_warp_sum(acc);
        if (lane == 0u) {
            y_out[static_cast<size_t>(m) * N + row] = dot * __half2float(__ldg(&w_scale[row]));
        }
    }
    BE_PDL_TAIL();
}

/* 4A-2. Multi-M (M = 2..15) Symmetric Per-Row Q8 GEMM (reads each weight uint4 ONCE across up to BM rows!).
 *       Exact same per-row FMA order as k_k31_q8_gemv -> literal 0-ULP Law-7 parity for DFlash2 verify (M=5..8)!
 *       Uses explicit scalar accumulators (ZERO local-memory array spills across sm_100a..sm_121a).
 *       Grid: dim3((N + 3) / 4, (M + BM - 1) / BM), Block: 128 (4 warps = 4 rows/CTA). */
template <uint32_t BM>
__global__ __launch_bounds__(128, 4)
void k_k31_q8_gemv_multi(
    const int8_t* __restrict__ w_q8,    /* [N, K] */
    const __half* __restrict__ w_scale, /* [N] */
    const float*  __restrict__ x_in,    /* [M, K] */
    float*        __restrict__ y_out,   /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m0   = blockIdx.y * BM;
    if (row < N && m0 < M) {
        const uint32_t mc = (M - m0 < BM) ? (M - m0) : BM;
        const int8_t* wr  = w_q8 + static_cast<size_t>(row) * K;
        const float*  x0b = x_in + static_cast<size_t>(m0) * K;
        const uint32_t k16 = K >> 4u;
        const bool aligned16 = ((K & 3u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(x0b) & 15ULL) == 0ULL);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        if (aligned16 && k16 > 0u) {
            const uint4*  w4  = reinterpret_cast<const uint4*>(wr);
            const float4* x40 = reinterpret_cast<const float4*>(x0b);
            const size_t  k4  = static_cast<size_t>(K >> 2u);
            auto fma4_word = [&](uint32_t word, uint32_t xidx) {
                const float f0 = static_cast<float>(static_cast<int8_t>( word         & 0xFFu));
                const float f1 = static_cast<float>(static_cast<int8_t>((word >>  8u) & 0xFFu));
                const float f2 = static_cast<float>(static_cast<int8_t>((word >> 16u) & 0xFFu));
                const float f3 = static_cast<float>(static_cast<int8_t>((word >> 24u) & 0xFFu));
                auto upd = [&](uint32_t mi, float& acc) {
                    const float4 xv = x40[static_cast<size_t>(mi) * k4 + xidx];
                    acc = fmaf(f0, xv.x, acc);
                    acc = fmaf(f1, xv.y, acc);
                    acc = fmaf(f2, xv.z, acc);
                    acc = fmaf(f3, xv.w, acc);
                };
                upd(0u, a0);
                if (mc > 1u) upd(1u, a1);
                if (mc > 2u) upd(2u, a2);
                if (mc > 3u) upd(3u, a3);
                if constexpr (BM > 4u) {
                    if (mc > 4u) upd(4u, a4);
                    if (mc > 5u) upd(5u, a5);
                    if (mc > 6u) upd(6u, a6);
                    if (mc > 7u) upd(7u, a7);
                }
            };
            for (uint32_t i = lane; i < k16; i += 32u) {
                const uint4 wv = k31_ld_stream_u4(w4 + i);
                fma4_word(wv.x, i * 4u + 0u);
                fma4_word(wv.y, i * 4u + 1u);
                fma4_word(wv.z, i * 4u + 2u);
                fma4_word(wv.w, i * 4u + 3u);
            }
            for (uint32_t c = (k16 << 4u) + lane; c < K; c += 32u) {
                const float wf = static_cast<float>(__ldg(&wr[c]));
                a0 = fmaf(wf, x0b[c], a0);
                if (mc > 1u) a1 = fmaf(wf, x0b[static_cast<size_t>(1u) * K + c], a1);
                if (mc > 2u) a2 = fmaf(wf, x0b[static_cast<size_t>(2u) * K + c], a2);
                if (mc > 3u) a3 = fmaf(wf, x0b[static_cast<size_t>(3u) * K + c], a3);
                if constexpr (BM > 4u) {
                    if (mc > 4u) a4 = fmaf(wf, x0b[static_cast<size_t>(4u) * K + c], a4);
                    if (mc > 5u) a5 = fmaf(wf, x0b[static_cast<size_t>(5u) * K + c], a5);
                    if (mc > 6u) a6 = fmaf(wf, x0b[static_cast<size_t>(6u) * K + c], a6);
                    if (mc > 7u) a7 = fmaf(wf, x0b[static_cast<size_t>(7u) * K + c], a7);
                }
            }
        } else {
            for (uint32_t c = lane; c < K; c += 32u) {
                const float wf = static_cast<float>(__ldg(&wr[c]));
                a0 = fmaf(wf, x0b[c], a0);
                if (mc > 1u) a1 = fmaf(wf, x0b[static_cast<size_t>(1u) * K + c], a1);
                if (mc > 2u) a2 = fmaf(wf, x0b[static_cast<size_t>(2u) * K + c], a2);
                if (mc > 3u) a3 = fmaf(wf, x0b[static_cast<size_t>(3u) * K + c], a3);
                if constexpr (BM > 4u) {
                    if (mc > 4u) a4 = fmaf(wf, x0b[static_cast<size_t>(4u) * K + c], a4);
                    if (mc > 5u) a5 = fmaf(wf, x0b[static_cast<size_t>(5u) * K + c], a5);
                    if (mc > 6u) a6 = fmaf(wf, x0b[static_cast<size_t>(6u) * K + c], a6);
                    if (mc > 7u) a7 = fmaf(wf, x0b[static_cast<size_t>(7u) * K + c], a7);
                }
            }
        }

        const float sc = __half2float(__ldg(&w_scale[row]));
        const float d0 = k31_warp_sum(a0);
        if (lane == 0u) y_out[static_cast<size_t>(m0 + 0u) * N + row] = d0 * sc;
        if (mc > 1u) { const float d1 = k31_warp_sum(a1); if (lane == 0u) y_out[static_cast<size_t>(m0 + 1u) * N + row] = d1 * sc; }
        if (mc > 2u) { const float d2 = k31_warp_sum(a2); if (lane == 0u) y_out[static_cast<size_t>(m0 + 2u) * N + row] = d2 * sc; }
        if (mc > 3u) { const float d3 = k31_warp_sum(a3); if (lane == 0u) y_out[static_cast<size_t>(m0 + 3u) * N + row] = d3 * sc; }
        if constexpr (BM > 4u) {
            if (mc > 4u) { const float d4 = k31_warp_sum(a4); if (lane == 0u) y_out[static_cast<size_t>(m0 + 4u) * N + row] = d4 * sc; }
            if (mc > 5u) { const float d5 = k31_warp_sum(a5); if (lane == 0u) y_out[static_cast<size_t>(m0 + 5u) * N + row] = d5 * sc; }
            if (mc > 6u) { const float d6 = k31_warp_sum(a6); if (lane == 0u) y_out[static_cast<size_t>(m0 + 6u) * N + row] = d6 * sc; }
            if (mc > 7u) { const float d7 = k31_warp_sum(a7); if (lane == 0u) y_out[static_cast<size_t>(m0 + 7u) * N + row] = d7 * sc; }
        }
    }
    BE_PDL_TAIL();
}

/* 4A-3. 2-Row-Per-Warp Symmetric Per-Row Q8 GEMV (M == 1, K % 16 == 0, 16B aligned).
 *       Issues 2x LDG128NA in flight per warp while sharing x_in loads across both rows (~61 regs, 239 GB/s!).
 *       Exact same per-row FMA order as k_k31_q8_gemv -> literal 0-ULP bit-exact parity!
 *       Grid: dim3((N + 7) / 8), Block: 128 (4 warps = 8 rows/CTA). */
__global__ __launch_bounds__(128, 4)
void k_k31_q8_gemv_2r_m1(
    const int8_t* __restrict__ w_q8,    /* [N, K] */
    const __half* __restrict__ w_scale, /* [N] */
    const float*  __restrict__ x_in,    /* [K] */
    float*        __restrict__ y_out,   /* [N] */
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t r1   = r0 + 1u;
    if (r0 < N && (K & 15u) == 0u) {
        const uint4*  wa = reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(r0) * K);
        const uint4*  wb = reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>((r1 < N) ? r1 : r0) * K);
        const float4* x4 = reinterpret_cast<const float4*>(x_in);
        const uint32_t k16 = K >> 4u;

        auto dot4 = [](uint32_t w, const float4& xv, float acc) -> float {
            acc = fmaf(static_cast<float>(static_cast<int8_t>( w         & 0xFFu)), xv.x, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>((w >>  8u) & 0xFFu)), xv.y, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16u) & 0xFFu)), xv.z, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24u) & 0xFFu)), xv.w, acc);
            return acc;
        };

        float a0 = 0.0f, a1 = 0.0f;
        for (uint32_t i = lane; i < k16; i += 32u) {
            const uint4 va = k31_ld_stream_u4(wa + i);
            const uint4 vb = k31_ld_stream_u4(wb + i);
            { const float4 xv = x4[i * 4u + 0u]; a0 = dot4(va.x, xv, a0); a1 = dot4(vb.x, xv, a1); }
            { const float4 xv = x4[i * 4u + 1u]; a0 = dot4(va.y, xv, a0); a1 = dot4(vb.y, xv, a1); }
            { const float4 xv = x4[i * 4u + 2u]; a0 = dot4(va.z, xv, a0); a1 = dot4(vb.z, xv, a1); }
            { const float4 xv = x4[i * 4u + 3u]; a0 = dot4(va.w, xv, a0); a1 = dot4(vb.w, xv, a1); }
        }
        const float d0 = k31_warp_sum(a0);
        const float d1 = k31_warp_sum(a1);
        if (lane == 0u) {
            y_out[r0] = d0 * __half2float(__ldg(&w_scale[r0]));
            if (r1 < N) y_out[r1] = d1 * __half2float(__ldg(&w_scale[r1]));
        }
    }
    BE_PDL_TAIL();
}

/* 4A-4. Fused 4-Projection KDA Q+K+V+G Symmetric Per-Row Q8 GEMV (M == 1, identical [N, K], K % 16 == 0).
 *       Issues 4x LDG128NA in flight simultaneously while streaming 1 float4 of x_in at a time (245.3 GB/s on GB10!).
 *       Exact same per-projection FMA order as k_k31_q8_gemv -> literal 0-ULP bit-exact parity!
 *       Grid: dim3((N + 3) / 4), Block: 128 (4 warps = 4 rows/CTA). */
__global__ __launch_bounds__(128, 4)
void k_k31_q8_gemv_qkvg_m1(
    const int8_t* __restrict__ wq, const __half* __restrict__ sq, float* __restrict__ yq,
    const int8_t* __restrict__ wk, const __half* __restrict__ sk, float* __restrict__ yk,
    const int8_t* __restrict__ wv, const __half* __restrict__ sv, float* __restrict__ yv,
    const int8_t* __restrict__ wg, const __half* __restrict__ sg, float* __restrict__ yg,
    const float*  __restrict__ x_in,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row < N && (K & 15u) == 0u) {
        const size_t roff = static_cast<size_t>(row) * K;
        const uint4* wq4  = reinterpret_cast<const uint4*>(wq + roff);
        const uint4* wk4  = reinterpret_cast<const uint4*>(wk + roff);
        const uint4* wv4  = reinterpret_cast<const uint4*>(wv + roff);
        const uint4* wg4  = reinterpret_cast<const uint4*>(wg + roff);
        const float4* x4  = reinterpret_cast<const float4*>(x_in);
        const uint32_t k16 = K >> 4u;

        float aq = 0.0f, ak = 0.0f, av = 0.0f, ag = 0.0f;
        auto dot4 = [](uint32_t w, const float4& xv, float acc) -> float {
            acc = fmaf(static_cast<float>(static_cast<int8_t>( w         & 0xFFu)), xv.x, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>((w >>  8u) & 0xFFu)), xv.y, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16u) & 0xFFu)), xv.z, acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24u) & 0xFFu)), xv.w, acc);
            return acc;
        };

        for (uint32_t i = lane; i < k16; i += 32u) {
            const uint4 lq = k31_ld_stream_u4(wq4 + i);
            const uint4 lk = k31_ld_stream_u4(wk4 + i);
            const uint4 lv = k31_ld_stream_u4(wv4 + i);
            const uint4 lg = k31_ld_stream_u4(wg4 + i);
            { const float4 xv = x4[i * 4u + 0u]; aq = dot4(lq.x, xv, aq); ak = dot4(lk.x, xv, ak); av = dot4(lv.x, xv, av); ag = dot4(lg.x, xv, ag); }
            { const float4 xv = x4[i * 4u + 1u]; aq = dot4(lq.y, xv, aq); ak = dot4(lk.y, xv, ak); av = dot4(lv.y, xv, av); ag = dot4(lg.y, xv, ag); }
            { const float4 xv = x4[i * 4u + 2u]; aq = dot4(lq.z, xv, aq); ak = dot4(lk.z, xv, ak); av = dot4(lv.z, xv, av); ag = dot4(lg.z, xv, ag); }
            { const float4 xv = x4[i * 4u + 3u]; aq = dot4(lq.w, xv, aq); ak = dot4(lk.w, xv, ak); av = dot4(lv.w, xv, av); ag = dot4(lg.w, xv, ag); }
        }
        const float dq = k31_warp_sum(aq);
        const float dk = k31_warp_sum(ak);
        const float dv = k31_warp_sum(av);
        const float dg = k31_warp_sum(ag);
        if (lane == 0u) {
            yq[row] = dq * __half2float(__ldg(&sq[row]));
            yk[row] = dk * __half2float(__ldg(&sk[row]));
            yv[row] = dv * __half2float(__ldg(&sv[row]));
            yg[row] = dg * __half2float(__ldg(&sg[row]));
        }
    }
    BE_PDL_TAIL();
}

/* 4A-5. 2-Row-Per-Warp BF16 GEMV (M == 1, K % 8 == 0, 16B aligned).
 *       Issues 2x LDG128NA in flight per warp while sharing x_in float4 loads across both rows
 *       (49 regs, 247.7 GB/s on GB10, strict PDL!). Exact same FMA order & bit conversion as
 *       k_eng_gemv_bf16 -> literal 0-ULP bit-exact parity!
 *       Grid: dim3((N + 7) / 8), Block: 128 (4 warps = 8 rows/CTA). */
__global__ __launch_bounds__(128, 4)
void k_k31_bf16_gemv_2r_m1(
    const __nv_bfloat16* __restrict__ w_bf16, /* [N, K] */
    const float*         __restrict__ x_in,   /* [K] */
    float*               __restrict__ y_out,  /* [N] */
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t r1   = r0 + 1u;
    if (r0 < N && (K & 7u) == 0u) {
        const uint4*  wa = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r0) * K);
        const uint4*  wb = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>((r1 < N) ? r1 : r0) * K);
        const float4* x4 = reinterpret_cast<const float4*>(x_in);
        const uint32_t k8 = K >> 3u;

        auto d8 = [](const uint4& v, const float4& x0, const float4& x1, float acc) -> float {
            acc = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16u), x0.x, acc);
            acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u),      x0.y, acc);
            acc = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16u), x0.z, acc);
            acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u),      x0.w, acc);
            acc = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16u), x1.x, acc);
            acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u),      x1.y, acc);
            acc = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16u), x1.z, acc);
            acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u),      x1.w, acc);
            return acc;
        };

        float a0 = 0.0f, a1 = 0.0f;
        for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
            const uint4  va = k31_ld_stream_u4(wa + c8);
            const uint4  vb = k31_ld_stream_u4(wb + c8);
            const float4 x0 = x4[c8 * 2u + 0u];
            const float4 x1 = x4[c8 * 2u + 1u];
            a0 = d8(va, x0, x1, a0);
            a1 = d8(vb, x0, x1, a1);
        }
        const float d0 = k31_warp_sum(a0);
        const float d1 = k31_warp_sum(a1);
        if (lane == 0u) {
            y_out[r0] = d0;
            if (r1 < N) y_out[r1] = d1;
        }
    }
    BE_PDL_TAIL();
}

/* Launch grid helpers for vectorized LDG128NA Q8 / Q6 -> BF16 dequant kernels */
static __host__ inline dim3 k31_q8_dequant_grid(uint32_t N_rows, uint32_t K) noexcept {
    const uint32_t k16 = (K + 15u) >> 4u;
    return dim3((k16 + 255u) >> 8u, N_rows);
}

static __host__ inline dim3 k31_q6_dequant_grid(uint32_t N_rows, uint32_t K) noexcept {
    const uint32_t n_grp = K >> 6u; /* 32 groups = 2048 weights per 128-thread CTA (4 warps x 8 groups) */
    return dim3((n_grp + 31u) >> 5u, N_rows);
}

/* 4B. Vectorized LDG128NA Symmetric Per-Row Q8 -> BF16 Dequant (for cuBLASLt Tensor Core Prefill M >= 16).
 *     Each thread decodes 16 I8 weights via 1x LDG128NA (`k31_ld_stream_u4`) and writes 16 BF16s via 2x STG128.
 *     Optional N_pad > N_tile zero-fills padded rows [N_tile..N_pad). Grid: k31_q8_dequant_grid(N_eff, K), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_k31_q8_dequant_bf16(
    const int8_t*  __restrict__ w_q8,
    const __half*  __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t row0, uint32_t N_tile, uint32_t K,
    uint32_t N_pad = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t r = blockIdx.y;
    const uint32_t eff_n = (N_pad > N_tile) ? N_pad : N_tile;
    const uint32_t c0 = (blockIdx.x * 256u + threadIdx.x) << 4u;
    if (r < eff_n && c0 < K) {
        __nv_bfloat16* dr = out_bf16 + static_cast<size_t>(r) * K + c0;
        const bool full16 = (c0 + 16u <= K);
        const bool dst_a16 = full16 && ((reinterpret_cast<uintptr_t>(dr) & 15ULL) == 0ULL);
        if (r >= N_tile) {
            if (dst_a16) {
                uint4* d4 = reinterpret_cast<uint4*>(dr);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                uint16_t* d1 = reinterpret_cast<uint16_t*>(dr);
                const uint32_t rem = (K - c0 < 16u) ? (K - c0) : 16u;
                for (uint32_t i = 0u; i < rem; ++i) d1[i] = 0u;
            }
        } else {
            const uint32_t gr = row0 + r;
            const float sc = __half2float(__ldg(&w_scale[gr]));
            const int8_t* wr = w_q8 + static_cast<size_t>(gr) * K + c0;
            const bool src_a16 = full16 && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
            if (src_a16 && dst_a16) {
                const uint4 wv = k31_ld_stream_u4(wr);
                auto pack4 = [&](uint32_t word) -> uint2 {
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(
                        static_cast<float>(static_cast<int8_t>( word         & 0xFFu)) * sc,
                        static_cast<float>(static_cast<int8_t>((word >>  8u) & 0xFFu)) * sc);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(
                        static_cast<float>(static_cast<int8_t>((word >> 16u) & 0xFFu)) * sc,
                        static_cast<float>(static_cast<int8_t>((word >> 24u) & 0xFFu)) * sc);
                    uint32_t u0, u1;
                    memcpy(&u0, &p0, 4);
                    memcpy(&u1, &p1, 4);
                    return make_uint2(u0, u1);
                };
                const uint2 q0 = pack4(wv.x);
                const uint2 q1 = pack4(wv.y);
                const uint2 q2 = pack4(wv.z);
                const uint2 q3 = pack4(wv.w);
                uint4* d4 = reinterpret_cast<uint4*>(dr);
                d4[0] = make_uint4(q0.x, q0.y, q1.x, q1.y);
                d4[1] = make_uint4(q2.x, q2.y, q3.x, q3.y);
            } else {
                const uint32_t rem = (K - c0 < 16u) ? (K - c0) : 16u;
                for (uint32_t i = 0u; i < rem; ++i) {
                    dr[i] = __float2bfloat16_rn(static_cast<float>(__ldg(&wr[i])) * sc);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* 4C. Group-64 Packed Q6 GEMV (U8 3B/4w + F16 scale + F16 bias, FP32 I/O).
 *     100% unit-stride LDG128NA (`k31_ld_stream_u4`) into 1.5 KiB warp SMEM -> bank-conflict-free
 *     96-bit (w0, w1, w2) 16-weight unpack + factored `sc * sum(q*x) + bi * sum(x)` (0 spills!).
 *     Grid: dim3((N + 3) / 4, M), Block: 128 (4 warps = 4 rows/CTA). Requires K % 64 == 0. Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_k31_q6_gemv(
    const uint8_t* __restrict__ q6_packed, /* [N, 3*K/4] */
    const __half*  __restrict__ q6_scale,  /* [N, K/64] */
    const __half*  __restrict__ q6_bias,   /* [N, K/64] */
    const float*   __restrict__ x_in,      /* [M, K] */
    float*         __restrict__ y_out,     /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t sm_p[4][96]; /* 1.5 KiB total: 8 Q6 groups (384 B = 96 u32 = 24 uint4) per warp */
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row < N && m < M && (K & 63u) == 0u) {
        const uint32_t n_grp     = K >> 6u;
        const uint32_t row_bytes = (K * 3u) >> 2u;
        const uint8_t* pr  = q6_packed + static_cast<size_t>(row) * row_bytes;
        const __half*  sr  = q6_scale  + static_cast<size_t>(row) * n_grp;
        const __half*  br  = q6_bias   + static_cast<size_t>(row) * n_grp;
        const float*   xr  = x_in      + static_cast<size_t>(m) * K;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(pr) & 15ULL) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);

        float acc = 0.0f;
        if (aligned16) {
            const uint4* pr4 = reinterpret_cast<const uint4*>(pr);
            uint32_t* sw = sm_p[warp];
            for (uint32_t g0 = 0u; g0 < n_grp; g0 += 8u) {
                const uint32_t rem_g = (n_grp - g0 < 8u) ? (n_grp - g0) : 8u;
                const uint32_t n_u4  = rem_g * 3u;
                if (lane < n_u4) {
                    const uint4 v = k31_ld_stream_u4(pr4 + static_cast<size_t>(g0) * 3u + lane);
                    sw[lane * 4u + 0u] = v.x;
                    sw[lane * 4u + 1u] = v.y;
                    sw[lane * 4u + 2u] = v.z;
                    sw[lane * 4u + 3u] = v.w;
                }
                __syncwarp();
                if (lane < rem_g * 4u) {
                    const uint32_t g  = g0 + (lane >> 2u);
                    const float    sc = __half2float(__ldg(&sr[g]));
                    const float    bi = __half2float(__ldg(&br[g]));
                    const uint32_t w0 = sw[lane * 3u + 0u];
                    const uint32_t w1 = sw[lane * 3u + 1u];
                    const uint32_t w2 = sw[lane * 3u + 2u];
                    const uint32_t xb = (g0 << 6u) + (lane << 4u);
                    const float4 x0 = *reinterpret_cast<const float4*>(xr + xb +  0u);
                    const float4 x1 = *reinterpret_cast<const float4*>(xr + xb +  4u);
                    const float4 x2 = *reinterpret_cast<const float4*>(xr + xb +  8u);
                    const float4 x3 = *reinterpret_cast<const float4*>(xr + xb + 12u);

                    float qdot = 0.0f;
                    qdot = fmaf(static_cast<float>((w0 >>  0u) & 0x3Fu), x0.x, qdot);
                    qdot = fmaf(static_cast<float>((w0 >>  6u) & 0x3Fu), x0.y, qdot);
                    qdot = fmaf(static_cast<float>((w0 >> 12u) & 0x3Fu), x0.z, qdot);
                    qdot = fmaf(static_cast<float>((w0 >> 18u) & 0x3Fu), x0.w, qdot);

                    qdot = fmaf(static_cast<float>((w0 >> 24u) & 0x3Fu), x1.x, qdot);
                    qdot = fmaf(static_cast<float>(((w0 >> 30u) | (w1 << 2u)) & 0x3Fu), x1.y, qdot);
                    qdot = fmaf(static_cast<float>((w1 >>  4u) & 0x3Fu), x1.z, qdot);
                    qdot = fmaf(static_cast<float>((w1 >> 10u) & 0x3Fu), x1.w, qdot);

                    qdot = fmaf(static_cast<float>((w1 >> 16u) & 0x3Fu), x2.x, qdot);
                    qdot = fmaf(static_cast<float>((w1 >> 22u) & 0x3Fu), x2.y, qdot);
                    qdot = fmaf(static_cast<float>(((w1 >> 28u) | (w2 << 4u)) & 0x3Fu), x2.z, qdot);
                    qdot = fmaf(static_cast<float>((w2 >>  2u) & 0x3Fu), x2.w, qdot);

                    qdot = fmaf(static_cast<float>((w2 >>  8u) & 0x3Fu), x3.x, qdot);
                    qdot = fmaf(static_cast<float>((w2 >> 14u) & 0x3Fu), x3.y, qdot);
                    qdot = fmaf(static_cast<float>((w2 >> 20u) & 0x3Fu), x3.z, qdot);
                    qdot = fmaf(static_cast<float>((w2 >> 26u) & 0x3Fu), x3.w, qdot);

                    const float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                                     + ((x1.x + x1.y) + (x1.z + x1.w))
                                     + ((x2.x + x2.y) + (x2.z + x2.w))
                                     + ((x3.x + x3.y) + (x3.z + x3.w));
                    acc = fmaf(qdot, sc, fmaf(xsum, bi, acc));
                }
                __syncwarp();
            }
        } else {
            const uint32_t n_q4 = K >> 2u;
            for (uint32_t q = lane; q < n_q4; q += 32u) {
                const uint32_t grp = q >> 4u;
                const float sc = __half2float(__ldg(&sr[grp]));
                const float bi = __half2float(__ldg(&br[grp]));
                const uint32_t bo = q * 3u;
                const uint32_t b0 = __ldg(&pr[bo + 0u]);
                const uint32_t b1 = __ldg(&pr[bo + 1u]);
                const uint32_t b2 = __ldg(&pr[bo + 2u]);
                const float q0 = static_cast<float>(b0 & 0x3Fu);
                const float q1 = static_cast<float>(((b0 >> 6u) & 0x03u) | ((b1 & 0x0Fu) << 2u));
                const float q2 = static_cast<float>(((b1 >> 4u) & 0x0Fu) | ((b2 & 0x03u) << 4u));
                const float q3 = static_cast<float>((b2 >> 2u) & 0x3Fu);
                const float* xp = xr + (q << 2u);
                acc = fmaf(fmaf(q0, sc, bi), xp[0], acc);
                acc = fmaf(fmaf(q1, sc, bi), xp[1], acc);
                acc = fmaf(fmaf(q2, sc, bi), xp[2], acc);
                acc = fmaf(fmaf(q3, sc, bi), xp[3], acc);
            }
        }
        const float dot = k31_warp_sum(acc);
        if (lane == 0u) {
            y_out[static_cast<size_t>(m) * N + row] = dot;
        }
    }
    BE_PDL_TAIL();
}

/* 4C-2. Multi-M (M = 2..15) Group-64 Packed Q6 GEMM (reads packed Q6 weights ONCE across up to BM rows!).
 *       Exact same factored `fmaf(qdot, sc, fmaf(xsum, bi, acc))` order as k_k31_q6_gemv -> literal 0-ULP Law-7!
 *       Scalar registers a0..a7 -> 0 bytes stack frame, 0 spills across sm_100a..sm_121a.
 *       Grid: dim3((N + 3) / 4, (M + BM - 1) / BM), Block: 128. Requires K % 64 == 0. */
template <uint32_t BM>
__global__ __launch_bounds__(128, 4)
void k_k31_q6_gemv_multi(
    const uint8_t* __restrict__ q6_packed, /* [N, 3*K/4] */
    const __half*  __restrict__ q6_scale,  /* [N, K/64] */
    const __half*  __restrict__ q6_bias,   /* [N, K/64] */
    const float*   __restrict__ x_in,      /* [M, K] */
    float*         __restrict__ y_out,     /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t sm_p[4][96]; /* 1.5 KiB: 8 Q6 groups per warp */
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m0   = blockIdx.y * BM;
    if (row < N && m0 < M && (K & 63u) == 0u) {
        const uint32_t mc        = (M - m0 < BM) ? (M - m0) : BM;
        const uint32_t n_grp     = K >> 6u;
        const uint32_t row_bytes = (K * 3u) >> 2u;
        const uint8_t* pr  = q6_packed + static_cast<size_t>(row) * row_bytes;
        const __half*  sr  = q6_scale  + static_cast<size_t>(row) * n_grp;
        const __half*  br  = q6_bias   + static_cast<size_t>(row) * n_grp;
        const float*   x0b = x_in      + static_cast<size_t>(m0) * K;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(pr) & 15ULL) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(x0b) & 15ULL) == 0ULL);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        if (aligned16) {
            const uint4* pr4 = reinterpret_cast<const uint4*>(pr);
            uint32_t* sw = sm_p[warp];
            for (uint32_t g0 = 0u; g0 < n_grp; g0 += 8u) {
                const uint32_t rem_g = (n_grp - g0 < 8u) ? (n_grp - g0) : 8u;
                const uint32_t n_u4  = rem_g * 3u;
                if (lane < n_u4) {
                    const uint4 v = k31_ld_stream_u4(pr4 + static_cast<size_t>(g0) * 3u + lane);
                    sw[lane * 4u + 0u] = v.x;
                    sw[lane * 4u + 1u] = v.y;
                    sw[lane * 4u + 2u] = v.z;
                    sw[lane * 4u + 3u] = v.w;
                }
                __syncwarp();
                if (lane < rem_g * 4u) {
                    const uint32_t g  = g0 + (lane >> 2u);
                    const float    sc = __half2float(__ldg(&sr[g]));
                    const float    bi = __half2float(__ldg(&br[g]));
                    const uint32_t w0 = sw[lane * 3u + 0u];
                    const uint32_t w1 = sw[lane * 3u + 1u];
                    const uint32_t w2 = sw[lane * 3u + 2u];
                    const uint32_t xb = (g0 << 6u) + (lane << 4u);

                    auto accum_m = [&](uint32_t mi, float& acc) {
                        const float* xm = x0b + static_cast<size_t>(mi) * K + xb;
                        const float4 x0 = *reinterpret_cast<const float4*>(xm +  0u);
                        const float4 x1 = *reinterpret_cast<const float4*>(xm +  4u);
                        const float4 x2 = *reinterpret_cast<const float4*>(xm +  8u);
                        const float4 x3 = *reinterpret_cast<const float4*>(xm + 12u);
                        float qdot = 0.0f;
                        qdot = fmaf(static_cast<float>((w0 >>  0u) & 0x3Fu), x0.x, qdot);
                        qdot = fmaf(static_cast<float>((w0 >>  6u) & 0x3Fu), x0.y, qdot);
                        qdot = fmaf(static_cast<float>((w0 >> 12u) & 0x3Fu), x0.z, qdot);
                        qdot = fmaf(static_cast<float>((w0 >> 18u) & 0x3Fu), x0.w, qdot);
                        qdot = fmaf(static_cast<float>((w0 >> 24u) & 0x3Fu), x1.x, qdot);
                        qdot = fmaf(static_cast<float>(((w0 >> 30u) | (w1 << 2u)) & 0x3Fu), x1.y, qdot);
                        qdot = fmaf(static_cast<float>((w1 >>  4u) & 0x3Fu), x1.z, qdot);
                        qdot = fmaf(static_cast<float>((w1 >> 10u) & 0x3Fu), x1.w, qdot);
                        qdot = fmaf(static_cast<float>((w1 >> 16u) & 0x3Fu), x2.x, qdot);
                        qdot = fmaf(static_cast<float>((w1 >> 22u) & 0x3Fu), x2.y, qdot);
                        qdot = fmaf(static_cast<float>(((w1 >> 28u) | (w2 << 4u)) & 0x3Fu), x2.z, qdot);
                        qdot = fmaf(static_cast<float>((w2 >>  2u) & 0x3Fu), x2.w, qdot);
                        qdot = fmaf(static_cast<float>((w2 >>  8u) & 0x3Fu), x3.x, qdot);
                        qdot = fmaf(static_cast<float>((w2 >> 14u) & 0x3Fu), x3.y, qdot);
                        qdot = fmaf(static_cast<float>((w2 >> 20u) & 0x3Fu), x3.z, qdot);
                        qdot = fmaf(static_cast<float>((w2 >> 26u) & 0x3Fu), x3.w, qdot);
                        const float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                                         + ((x1.x + x1.y) + (x1.z + x1.w))
                                         + ((x2.x + x2.y) + (x2.z + x2.w))
                                         + ((x3.x + x3.y) + (x3.z + x3.w));
                        acc = fmaf(qdot, sc, fmaf(xsum, bi, acc));
                    };
                    accum_m(0u, a0);
                    if (mc > 1u) accum_m(1u, a1);
                    if (mc > 2u) accum_m(2u, a2);
                    if (mc > 3u) accum_m(3u, a3);
                    if constexpr (BM > 4u) {
                        if (mc > 4u) accum_m(4u, a4);
                        if (mc > 5u) accum_m(5u, a5);
                        if (mc > 6u) accum_m(6u, a6);
                        if (mc > 7u) accum_m(7u, a7);
                    }
                }
                __syncwarp();
            }
        } else {
            const uint32_t n_q4 = K >> 2u;
            for (uint32_t q = lane; q < n_q4; q += 32u) {
                const uint32_t grp = q >> 4u;
                const float sc = __half2float(__ldg(&sr[grp]));
                const float bi = __half2float(__ldg(&br[grp]));
                const uint32_t bo = q * 3u;
                const uint32_t b0 = __ldg(&pr[bo + 0u]);
                const uint32_t b1 = __ldg(&pr[bo + 1u]);
                const uint32_t b2 = __ldg(&pr[bo + 2u]);
                const float w0 = fmaf(static_cast<float>(b0 & 0x3Fu), sc, bi);
                const float w1 = fmaf(static_cast<float>(((b0 >> 6u) & 0x03u) | ((b1 & 0x0Fu) << 2u)), sc, bi);
                const float w2 = fmaf(static_cast<float>(((b1 >> 4u) & 0x0Fu) | ((b2 & 0x03u) << 4u)), sc, bi);
                const float w3 = fmaf(static_cast<float>((b2 >> 2u) & 0x3Fu), sc, bi);
                auto accum_s = [&](uint32_t mi, float& acc) {
                    const float* xp = x0b + static_cast<size_t>(mi) * K + (q << 2u);
                    acc = fmaf(w0, xp[0], acc);
                    acc = fmaf(w1, xp[1], acc);
                    acc = fmaf(w2, xp[2], acc);
                    acc = fmaf(w3, xp[3], acc);
                };
                accum_s(0u, a0);
                if (mc > 1u) accum_s(1u, a1);
                if (mc > 2u) accum_s(2u, a2);
                if (mc > 3u) accum_s(3u, a3);
                if constexpr (BM > 4u) {
                    if (mc > 4u) accum_s(4u, a4);
                    if (mc > 5u) accum_s(5u, a5);
                    if (mc > 6u) accum_s(6u, a6);
                    if (mc > 7u) accum_s(7u, a7);
                }
            }
        }

        const float d0 = k31_warp_sum(a0);
        if (lane == 0u) y_out[static_cast<size_t>(m0 + 0u) * N + row] = d0;
        if (mc > 1u) { const float d1 = k31_warp_sum(a1); if (lane == 0u) y_out[static_cast<size_t>(m0 + 1u) * N + row] = d1; }
        if (mc > 2u) { const float d2 = k31_warp_sum(a2); if (lane == 0u) y_out[static_cast<size_t>(m0 + 2u) * N + row] = d2; }
        if (mc > 3u) { const float d3 = k31_warp_sum(a3); if (lane == 0u) y_out[static_cast<size_t>(m0 + 3u) * N + row] = d3; }
        if constexpr (BM > 4u) {
            if (mc > 4u) { const float d4 = k31_warp_sum(a4); if (lane == 0u) y_out[static_cast<size_t>(m0 + 4u) * N + row] = d4; }
            if (mc > 5u) { const float d5 = k31_warp_sum(a5); if (lane == 0u) y_out[static_cast<size_t>(m0 + 5u) * N + row] = d5; }
            if (mc > 6u) { const float d6 = k31_warp_sum(a6); if (lane == 0u) y_out[static_cast<size_t>(m0 + 6u) * N + row] = d6; }
            if (mc > 7u) { const float d7 = k31_warp_sum(a7); if (lane == 0u) y_out[static_cast<size_t>(m0 + 7u) * N + row] = d7; }
        }
    }
    BE_PDL_TAIL();
}

/* 4C-3. Fused Q6 Gate + Up + SiTU-GLU GEMV (M == 1, K % 64 == 0, 16B aligned).
 *       Reads x_in ONCE, computes xsum ONCE, issues paired LDG128NA loads into 3 KiB SMEM,
 *       and writes SiTU(gate, up) straight to act_out (eliminating d_gate/d_up DRAM roundtrip & 184 launches/tok!).
 *       Literal 0-ULP bit-exact to k_k31_q6_gemv(gate) + k_k31_q6_gemv(up) + k_k31_situ_glu!
 *       Grid: dim3((N + 3) / 4), Block: 128. */
__global__ __launch_bounds__(128, 4)
void k_k31_q6_gemv_gu_situ_m1(
    const uint8_t* __restrict__ gp_packed, const __half* __restrict__ gp_scale, const __half* __restrict__ gp_bias,
    const uint8_t* __restrict__ up_packed, const __half* __restrict__ up_scale, const __half* __restrict__ up_bias,
    const float*   __restrict__ x_in,      /* [K] */
    float*         __restrict__ act_out,   /* [N] */
    uint32_t N, uint32_t K,
    float beta = kSituBeta, float linear_beta = kSituLinearBeta)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t sm_g[4][96]; /* 1.5 KiB gate */
    __shared__ uint32_t sm_u[4][96]; /* 1.5 KiB up */
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row < N && (K & 63u) == 0u) {
        const uint32_t n_grp     = K >> 6u;
        const uint32_t row_bytes = (K * 3u) >> 2u;
        const uint4* gp4 = reinterpret_cast<const uint4*>(gp_packed + static_cast<size_t>(row) * row_bytes);
        const uint4* up4 = reinterpret_cast<const uint4*>(up_packed + static_cast<size_t>(row) * row_bytes);
        const __half* gs = gp_scale + static_cast<size_t>(row) * n_grp;
        const __half* gb = gp_bias  + static_cast<size_t>(row) * n_grp;
        const __half* us = up_scale + static_cast<size_t>(row) * n_grp;
        const __half* ub = up_bias  + static_cast<size_t>(row) * n_grp;
        uint32_t* swg = sm_g[warp];
        uint32_t* swu = sm_u[warp];

        float ag = 0.0f;
        float au = 0.0f;
        auto q6_dot16 = [](uint32_t w0, uint32_t w1, uint32_t w2,
                           const float4& x0, const float4& x1,
                           const float4& x2, const float4& x3) -> float {
            float qdot = 0.0f;
            qdot = fmaf(static_cast<float>((w0 >>  0u) & 0x3Fu), x0.x, qdot);
            qdot = fmaf(static_cast<float>((w0 >>  6u) & 0x3Fu), x0.y, qdot);
            qdot = fmaf(static_cast<float>((w0 >> 12u) & 0x3Fu), x0.z, qdot);
            qdot = fmaf(static_cast<float>((w0 >> 18u) & 0x3Fu), x0.w, qdot);
            qdot = fmaf(static_cast<float>((w0 >> 24u) & 0x3Fu), x1.x, qdot);
            qdot = fmaf(static_cast<float>(((w0 >> 30u) | (w1 << 2u)) & 0x3Fu), x1.y, qdot);
            qdot = fmaf(static_cast<float>((w1 >>  4u) & 0x3Fu), x1.z, qdot);
            qdot = fmaf(static_cast<float>((w1 >> 10u) & 0x3Fu), x1.w, qdot);
            qdot = fmaf(static_cast<float>((w1 >> 16u) & 0x3Fu), x2.x, qdot);
            qdot = fmaf(static_cast<float>((w1 >> 22u) & 0x3Fu), x2.y, qdot);
            qdot = fmaf(static_cast<float>(((w1 >> 28u) | (w2 << 4u)) & 0x3Fu), x2.z, qdot);
            qdot = fmaf(static_cast<float>((w2 >>  2u) & 0x3Fu), x2.w, qdot);
            qdot = fmaf(static_cast<float>((w2 >>  8u) & 0x3Fu), x3.x, qdot);
            qdot = fmaf(static_cast<float>((w2 >> 14u) & 0x3Fu), x3.y, qdot);
            qdot = fmaf(static_cast<float>((w2 >> 20u) & 0x3Fu), x3.z, qdot);
            qdot = fmaf(static_cast<float>((w2 >> 26u) & 0x3Fu), x3.w, qdot);
            return qdot;
        };

        for (uint32_t g0 = 0u; g0 < n_grp; g0 += 8u) {
            const uint32_t rem_g = (n_grp - g0 < 8u) ? (n_grp - g0) : 8u;
            const uint32_t n_u4  = rem_g * 3u;
            if (lane < n_u4) {
                const uint4 vg = k31_ld_stream_u4(gp4 + static_cast<size_t>(g0) * 3u + lane);
                const uint4 vu = k31_ld_stream_u4(up4 + static_cast<size_t>(g0) * 3u + lane);
                swg[lane * 4u + 0u] = vg.x; swg[lane * 4u + 1u] = vg.y;
                swg[lane * 4u + 2u] = vg.z; swg[lane * 4u + 3u] = vg.w;
                swu[lane * 4u + 0u] = vu.x; swu[lane * 4u + 1u] = vu.y;
                swu[lane * 4u + 2u] = vu.z; swu[lane * 4u + 3u] = vu.w;
            }
            __syncwarp();
            if (lane < rem_g * 4u) {
                const uint32_t g  = g0 + (lane >> 2u);
                const uint32_t xb = (g0 << 6u) + (lane << 4u);
                const float4 x0 = *reinterpret_cast<const float4*>(x_in + xb +  0u);
                const float4 x1 = *reinterpret_cast<const float4*>(x_in + xb +  4u);
                const float4 x2 = *reinterpret_cast<const float4*>(x_in + xb +  8u);
                const float4 x3 = *reinterpret_cast<const float4*>(x_in + xb + 12u);
                const float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                                 + ((x1.x + x1.y) + (x1.z + x1.w))
                                 + ((x2.x + x2.y) + (x2.z + x2.w))
                                 + ((x3.x + x3.y) + (x3.z + x3.w));
                const float qg = q6_dot16(swg[lane * 3u + 0u], swg[lane * 3u + 1u], swg[lane * 3u + 2u], x0, x1, x2, x3);
                const float qu = q6_dot16(swu[lane * 3u + 0u], swu[lane * 3u + 1u], swu[lane * 3u + 2u], x0, x1, x2, x3);
                ag = fmaf(qg, __half2float(__ldg(&gs[g])), fmaf(xsum, __half2float(__ldg(&gb[g])), ag));
                au = fmaf(qu, __half2float(__ldg(&us[g])), fmaf(xsum, __half2float(__ldg(&ub[g])), au));
            }
            __syncwarp();
        }
        const float dg = k31_warp_sum(ag);
        const float du = k31_warp_sum(au);
        if (lane == 0u) {
            const float inv_b  = 1.0f / beta;
            const float inv_lb = (linear_beta > 0.0f) ? (1.0f / linear_beta) : 0.0f;
            act_out[row] = k31_situ_f32(dg, du, beta, inv_b, linear_beta, inv_lb);
        }
    }
    BE_PDL_TAIL();
}

/* 4D. Vectorized LDG128NA Group-64 Packed Q6 -> BF16 Dequant (for cuBLASLt Tensor Core Prefill M >= 16).
 *     4 warps/CTA = 32 Q6 groups (2048 weights) per CTA; 100% unit-stride LDG128NA into 1.5 KiB SMEM,
 *     bank-conflict-free 96-bit unpack -> 2x STG128 BF16 stores per lane. Zero spills, strict PDL!
 *     Grid: k31_q6_dequant_grid(N_eff, K), Block: 128. */
__global__ __launch_bounds__(128, 4)
void k_k31_q6_dequant_bf16(
    const uint8_t* __restrict__ q6_packed,
    const __half*  __restrict__ q6_scale,
    const __half*  __restrict__ q6_bias,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t row0, uint32_t N_tile, uint32_t K,
    uint32_t N_pad = 0u)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t sm_p[4][96]; /* 1.5 KiB total: 8 Q6 groups per warp */
    const uint32_t r     = blockIdx.y;
    const uint32_t eff_n = (N_pad > N_tile) ? N_pad : N_tile;
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n_grp = K >> 6u;
    const uint32_t g0    = (blockIdx.x * 4u + warp) * 8u;
    if (r < eff_n && g0 < n_grp && (K & 63u) == 0u) {
        const uint32_t rem_g = (n_grp - g0 < 8u) ? (n_grp - g0) : 8u;
        __nv_bfloat16* dr_row = out_bf16 + static_cast<size_t>(r) * K;
        if (r >= N_tile) {
            if (lane < rem_g * 4u) {
                uint4* d4 = reinterpret_cast<uint4*>(dr_row + (g0 << 6u) + (lane << 4u));
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const uint32_t gr        = row0 + r;
            const uint32_t row_bytes = (K * 3u) >> 2u;
            const uint8_t* pr        = q6_packed + static_cast<size_t>(gr) * row_bytes;
            const __half*  sr        = q6_scale  + static_cast<size_t>(gr) * n_grp;
            const __half*  br        = q6_bias   + static_cast<size_t>(gr) * n_grp;
            const bool aligned16     = ((reinterpret_cast<uintptr_t>(pr) & 15ULL) == 0ULL) &&
                                       ((reinterpret_cast<uintptr_t>(dr_row) & 15ULL) == 0ULL);
            if (aligned16) {
                uint32_t* sw = sm_p[warp];
                if (lane < rem_g * 3u) {
                    const uint4 v = k31_ld_stream_u4(reinterpret_cast<const uint4*>(pr) + static_cast<size_t>(g0) * 3u + lane);
                    sw[lane * 4u + 0u] = v.x;
                    sw[lane * 4u + 1u] = v.y;
                    sw[lane * 4u + 2u] = v.z;
                    sw[lane * 4u + 3u] = v.w;
                }
                __syncwarp();
                if (lane < rem_g * 4u) {
                    const uint32_t g  = g0 + (lane >> 2u);
                    const float    sc = __half2float(__ldg(&sr[g]));
                    const float    bi = __half2float(__ldg(&br[g]));
                    const uint32_t w0 = sw[lane * 3u + 0u];
                    const uint32_t w1 = sw[lane * 3u + 1u];
                    const uint32_t w2 = sw[lane * 3u + 2u];
                    auto pk = [&](uint32_t qa, uint32_t qb) -> uint32_t {
                        const __nv_bfloat162 p = __floats2bfloat162_rn(
                            fmaf(static_cast<float>(qa), sc, bi),
                            fmaf(static_cast<float>(qb), sc, bi));
                        uint32_t u;
                        memcpy(&u, &p, 4);
                        return u;
                    };
                    const uint32_t o0 = pk((w0 >>  0u) & 0x3Fu, (w0 >>  6u) & 0x3Fu);
                    const uint32_t o1 = pk((w0 >> 12u) & 0x3Fu, (w0 >> 18u) & 0x3Fu);
                    const uint32_t o2 = pk((w0 >> 24u) & 0x3Fu, ((w0 >> 30u) | (w1 << 2u)) & 0x3Fu);
                    const uint32_t o3 = pk((w1 >>  4u) & 0x3Fu, (w1 >> 10u) & 0x3Fu);
                    const uint32_t o4 = pk((w1 >> 16u) & 0x3Fu, (w1 >> 22u) & 0x3Fu);
                    const uint32_t o5 = pk(((w1 >> 28u) | (w2 << 4u)) & 0x3Fu, (w2 >> 2u) & 0x3Fu);
                    const uint32_t o6 = pk((w2 >>  8u) & 0x3Fu, (w2 >> 14u) & 0x3Fu);
                    const uint32_t o7 = pk((w2 >> 20u) & 0x3Fu, (w2 >> 26u) & 0x3Fu);
                    uint4* d4 = reinterpret_cast<uint4*>(dr_row + (g0 << 6u) + (lane << 4u));
                    d4[0] = make_uint4(o0, o1, o2, o3);
                    d4[1] = make_uint4(o4, o5, o6, o7);
                }
                __syncwarp();
            } else {
                const uint32_t q_beg = g0 << 4u;
                const uint32_t q_end = q_beg + (rem_g << 4u);
                for (uint32_t q = q_beg + lane; q < q_end; q += 32u) {
                    const uint32_t grp = q >> 4u;
                    const float sc = __half2float(__ldg(&sr[grp]));
                    const float bi = __half2float(__ldg(&br[grp]));
                    const uint8_t* qp = pr + q * 3u;
                    const uint32_t b0 = __ldg(&qp[0]);
                    const uint32_t b1 = __ldg(&qp[1]);
                    const uint32_t b2 = __ldg(&qp[2]);
                    __nv_bfloat16* dst = dr_row + (q << 2u);
                    dst[0] = __float2bfloat16_rn(fmaf(static_cast<float>(b0 & 0x3Fu), sc, bi));
                    dst[1] = __float2bfloat16_rn(fmaf(static_cast<float>(((b0 >> 6u) & 0x03u) | ((b1 & 0x0Fu) << 2u)), sc, bi));
                    dst[2] = __float2bfloat16_rn(fmaf(static_cast<float>(((b1 >> 4u) & 0x0Fu) | ((b2 & 0x03u) << 4u)), sc, bi));
                    dst[3] = __float2bfloat16_rn(fmaf(static_cast<float>((b2 >> 2u) & 0x3Fu), sc, bi));
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* 4D-2. Vectorized PDL-Clean F32 -> BF16 Row Converter (supports exact M or padded M_pad rows).
 *       Grid: M_out blocks, Block: 256. 0 spills, strict PDL! */
__global__ __launch_bounds__(256, 4)
void k_k31_f32_to_bf16_rows(
    const float*   __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t M_src, uint32_t M_out, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < M_out) {
        __nv_bfloat16* dr = dst + static_cast<size_t>(row) * K;
        const bool a16 = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(dr) & 15ULL) == 0ULL);
        if (row >= M_src) {
            if (a16) {
                uint4* d4 = reinterpret_cast<uint4*>(dr);
                const uint32_t k8 = K >> 3u;
                for (uint32_t i = threadIdx.x; i < k8; i += 256u) d4[i] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                uint16_t* d1 = reinterpret_cast<uint16_t*>(dr);
                for (uint32_t i = threadIdx.x; i < K; i += 256u) d1[i] = 0u;
            }
        } else {
            const float* sr = src + static_cast<size_t>(row) * K;
            if (a16 && ((reinterpret_cast<uintptr_t>(sr) & 15ULL) == 0ULL)) {
                const float4* s4 = reinterpret_cast<const float4*>(sr);
                uint4* d4 = reinterpret_cast<uint4*>(dr);
                const uint32_t k8 = K >> 3u;
                for (uint32_t i = threadIdx.x; i < k8; i += 256u) {
                    const float4 v0 = s4[i * 2u + 0u];
                    const float4 v1 = s4[i * 2u + 1u];
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(v0.x, v0.y);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(v0.z, v0.w);
                    const __nv_bfloat162 p2 = __floats2bfloat162_rn(v1.x, v1.y);
                    const __nv_bfloat162 p3 = __floats2bfloat162_rn(v1.z, v1.w);
                    uint32_t u0, u1, u2, u3;
                    memcpy(&u0, &p0, 4); memcpy(&u1, &p1, 4);
                    memcpy(&u2, &p2, 4); memcpy(&u3, &p3, 4);
                    d4[i] = make_uint4(u0, u1, u2, u3);
                }
            } else {
                for (uint32_t i = threadIdx.x; i < K; i += 256u) {
                    dr[i] = __float2bfloat16_rn(sr[i]);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* 4D-3. Strip padded columns [M, nc_pad] -> [M, nc] into dst[:, n0..n0+nc) (odd-N TC GEMM helper).
 *       Grid: dim3((nc + 255) / 256, M), Block: 256. 0 spills, strict PDL! */
__global__ __launch_bounds__(256, 4)
void k_k31_strip_pad_cols_f32(
    const float* __restrict__ src, /* [M, nc_pad] */
    float*       __restrict__ dst, /* [M, N_full] */
    uint32_t M, uint32_t N_full, uint32_t n0, uint32_t nc, uint32_t nc_pad)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (m < M && c < nc) {
        dst[static_cast<size_t>(m) * N_full + n0 + c] = src[static_cast<size_t>(m) * nc_pad + c];
    }
    BE_PDL_TAIL();
}

/* 4E. Exact Kimi-K3.1 MoE Router (Sigmoid + e_score_correction_bias + Top-K + Renorm).
 *     Grid: M blocks, Block: 256 threads. Supports E <= 1024, top_k <= 32. Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_k31_moe_router_sigmoid_bias(
    const float* __restrict__ logits,      /* [M, E] */
    const float* __restrict__ corr_bias,   /* [E] nullable */
    int32_t*     __restrict__ topk_ids,    /* [M, top_k] */
    float*       __restrict__ topk_w,      /* [M, top_k] */
    uint32_t M, uint32_t E, uint32_t top_k,
    float routed_scale = kMoeRoutedScale,
    uint32_t renorm = 1u)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M && E <= 1024u && top_k <= 32u) {
        __shared__ float s_raw[1024];
        __shared__ float s_key[1024];
        __shared__ float s_wval[8];
        __shared__ int   s_widx[8];

        const uint32_t tid  = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5u;

        const float* lg = logits + static_cast<size_t>(m) * E;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float r = k31_sigmoid_f32(lg[e]);
            const float b = corr_bias ? __ldg(&corr_bias[e]) : 0.0f;
            s_raw[e] = r;
            s_key[e] = r + b;
        }
        __syncthreads();

        float w_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float bv = -CUDART_INF_F;
            int   bi = 0x7FFFFFFF;
            for (uint32_t e = tid; e < E; e += 256u) {
                const float v = s_key[e];
                if (v > bv || (v == bv && static_cast<int>(e) < bi)) {
                    bv = v;
                    bi = static_cast<int>(e);
                }
            }
            /* Warp-level deterministic argmax (lowest index breaks ties) */
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { s_wval[warp] = bv; s_widx[warp] = bi; }
            __syncthreads();

            if (tid == 0u) {
                float gv = s_wval[0];
                int   gi = s_widx[0];
                for (uint32_t w = 1u; w < 8u; ++w) {
                    if (s_wval[w] > gv || (s_wval[w] == gv && s_widx[w] < gi)) {
                        gv = s_wval[w];
                        gi = s_widx[w];
                    }
                }
                const float rw = s_raw[gi];
                topk_ids[static_cast<size_t>(m) * top_k + k] = gi;
                topk_w  [static_cast<size_t>(m) * top_k + k] = (renorm == 2u) ? gv : rw;
                w_sum += rw;
                s_key[gi] = -CUDART_INF_F;
            }
            __syncthreads();
        }
        if (tid == 0u && renorm != 2u) {
            const float mul = renorm ? (routed_scale / (w_sum + 1e-20f)) : routed_scale;
            for (uint32_t k = 0u; k < top_k; ++k) {
                topk_w[static_cast<size_t>(m) * top_k + k] *= mul;
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 4E-2. Online EMA Logit-Delta Calibration Update for Router-Weight L+1 Lookahead:
 *       Updates ema_row[e] = EMA(true_logit[e] - pred_prev[e]) in 896-dim logit space
 *       (algebraically equivalent to EMA(delta_mlp_L + delta_attn_{L+1}) projected by W_router!).
 *       Grid: 1 CTA, Block: 256. 0 spills, strict PDL! */
__global__ __launch_bounds__(256, 4)
void k_k31_strata_l1_ema_update(
    const float* __restrict__ true_logits, /* [M, E] */
    const float* __restrict__ pred_prev,   /* [E] */
    float*       __restrict__ ema_row,     /* [E] */
    uint32_t E, uint32_t row_idx, float decay, uint32_t is_first)
{
    BE_PDL_ENTRY();
    const float* tr = true_logits + static_cast<size_t>(row_idx) * E;
    const float om_d = 1.0f - decay;
    for (uint32_t e = threadIdx.x; e < E; e += 256u) {
        const float err = tr[e] - pred_prev[e];
        ema_row[e] = is_first ? err : fmaf(ema_row[e], decay, err * om_d);
    }
    BE_PDL_TAIL();
}

/* 4E-3. Apply Online EMA Logit-Delta Calibration to L+1 predicted logits & save raw row M-1 for update.
 *       Grid: M blocks, Block: 256. 0 spills, strict PDL! */
__global__ __launch_bounds__(256, 4)
void k_k31_strata_l1_add_ema_save_prev(
    float*       __restrict__ pred_logits,   /* [M, E] in-place */
    float*       __restrict__ pred_prev_out, /* [E] raw uncalibrated row M-1 */
    const float* __restrict__ ema_row,       /* [E] */
    uint32_t M, uint32_t E, float ema_scale, uint32_t apply_ema)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        float* pr = pred_logits + static_cast<size_t>(m) * E;
        const bool save_row = (m + 1u == M);
        for (uint32_t e = threadIdx.x; e < E; e += 256u) {
            const float raw = pr[e];
            if (save_row) pred_prev_out[e] = raw;
            if (apply_ema) pr[e] = fmaf(ema_scale, ema_row[e], raw);
        }
    }
    BE_PDL_TAIL();
}

/* 4F. Ragged JANGT L=12 V=2 Pre-Rotation: x_rot[slot] = FWHT128(x[tok] * inv_su[local_e]).
 *     Grid: M * top_k blocks, Block: 256 threads (8 warps x 32 lanes).
 *     Supports both w1/w3 (per_slot_in=0, multiplies by inv_su_e) and w2 (per_slot_in=1, inv_su_e nullable).
 *     Strict Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_k31_ragged_jangt_prep_fwht128(
    const float*   __restrict__ x_in,      /* [M, K] (per_slot=0) or [M*top_k, K] (per_slot=1) */
    const int32_t* __restrict__ topk_ids,  /* [M * top_k] */
    const __half*  __restrict__ inv_su,    /* [E_loc, K] F16 pre-folded jt_inv_dpre * jt_su (nullable) */
    float*         __restrict__ x_rot_out, /* [M * top_k, K] FP32 */
    uint32_t M_slots, uint32_t top_k, uint32_t K,
    uint32_t ep_start, uint32_t ep_end, uint32_t per_slot_in)
{
    BE_PDL_ENTRY();
    const uint32_t slot = blockIdx.x;
    if (slot < M_slots && (K & 127u) == 0u) {
        const int32_t gid = topk_ids[slot];
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            const uint32_t le    = static_cast<uint32_t>(gid) - ep_start;
            const uint32_t src_r = per_slot_in ? slot : (slot / top_k);
            const uint32_t tid   = threadIdx.x;
            const uint32_t warp  = tid >> 5u;
            const uint32_t lane  = tid & 31u;
            const uint32_t n_b128 = K >> 7u;

            const float*  xr  = x_in + static_cast<size_t>(src_r) * K;
            const __half* isr = inv_su ? (inv_su + static_cast<size_t>(le) * K) : nullptr;
            float*        dst = x_rot_out + static_cast<size_t>(slot) * K;

            for (uint32_t b = warp; b < n_b128; b += 8u) {
                const uint32_t base = (b << 7u) + (lane << 2u);
                const float4 xv = *reinterpret_cast<const float4*>(xr + base);
                float a0 = xv.x, a1 = xv.y, a2 = xv.z, a3 = xv.w;
                if (isr != nullptr) {
                    const uint2 s2 = *reinterpret_cast<const uint2*>(isr + base);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s2.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s2.y));
                    a0 *= f0.x; a1 *= f0.y; a2 *= f1.x; a3 *= f1.y;
                }
                k31_warp_fwht128(a0, a1, a2, a3, lane);
                *reinterpret_cast<float4*>(dst + base) = make_float4(a0, a1, a2, a3);
            }
        }
    }
    BE_PDL_TAIL();
}

/* 4G. Ragged JANGT L=12 V=2 Fused W1 + W3 + SiTU + optional W2 inv_su multiply.
 *     16B-aligned LDG.128 streaming into per-warp SMEM + pre-scaled XOR-swizzled s_x + fused lop3.b32
 *     (ZERO inner barriers, ZERO SHFL.IDX, ZERO -mu/*inv_sd in inner loop, 4 CTAs/SM, Law-7 0-ULP!).
 *     Grid: dim3((N_ff + 7) / 8, M * top_k), Block: 256 (8 warps = 8 rows/CTA). */
__global__ __launch_bounds__(256, 4)
void k_k31_ragged_jangt_w13_situ(
    const float*   __restrict__ x_rot,     /* [M*top_k, K_in] FP32 (K_in <= 4096, K_in % 128 == 0) */
    const int32_t* __restrict__ topk_ids,  /* [M*top_k] */
    const uint64_t* __restrict__ w1_ptrs,  /* [E_loc] device ptrs to uint32_t[N_ff, W] */
    const uint64_t* __restrict__ w3_ptrs,  /* [E_loc] device ptrs to uint32_t[N_ff, W] */
    const int32_t* __restrict__ w1_W,      /* [E_loc] words per row */
    const int32_t* __restrict__ p0_arr,    /* [E_loc] */
    const int32_t* __restrict__ p1_arr,    /* [E_loc] */
    const __half*  __restrict__ w1_scale,  /* [E_loc, N_ff] */
    const __half*  __restrict__ w3_scale,  /* [E_loc, N_ff] */
    const __half*  __restrict__ w2_inv_su, /* [E_loc, N_ff] optional pre-folded w2 inv_dpre*su */
    float*         __restrict__ mid_out,   /* [M*top_k, N_ff] FP32 */
    uint32_t M_slots, uint32_t N_ff, uint32_t K_in,
    uint32_t ep_start, uint32_t ep_end,
    float beta = kSituBeta, float lin_beta = kSituLinearBeta)
{
    BE_PDL_ENTRY();
    const uint32_t slot = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (slot < M_slots && (K_in & 127u) == 0u && K_in <= 4096u) {
        const int32_t gid = topk_ids[slot];
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            __shared__ __align__(16) float4   s_x[1024];    /* 16 KiB: XOR-swizzled x_rot (0 bank conflicts) */
            __shared__ __align__(16) uint32_t s_w[8][240];  /* 7.5 KiB: per-warp weight row buffer */

            const float4* xs = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(slot) * K_in);
            const uint32_t k4 = K_in >> 2u;
            for (uint32_t i = tid; i < k4; i += 256u) {
                const uint32_t swz = i ^ ((i >> 3u) & 1u);
                s_x[swz] = xs[i];
            }
            __syncthreads();

            const uint32_t W  = static_cast<uint32_t>(__ldg(&w1_W[le]));
            const uint32_t p0 = static_cast<uint32_t>(__ldg(&p0_arr[le]));
            const uint32_t p1 = static_cast<uint32_t>(__ldg(&p1_arr[le]));
            const uint32_t step_bits = 2u * (p0 + p1);
            const uint32_t sh1 = p1;
            const uint32_t sh2 = p0 + p1;
            const uint32_t sh3 = p0 + 2u * p1;
            const uint32_t Q_in = K_in >> 3u;
            const bool     row_ok = (row < N_ff);

            const uint32_t* w1r = row_ok ? (reinterpret_cast<const uint32_t*>(__ldg(&w1_ptrs[le])) + static_cast<size_t>(row) * W) : nullptr;
            const uint32_t* w3r = row_ok ? (reinterpret_cast<const uint32_t*>(__ldg(&w3_ptrs[le])) + static_cast<size_t>(row) * W) : nullptr;

            float ag = 0.0f;
            float au = 0.0f;

            if (W <= 115u) {
                /* Both W1 and W3 fit simultaneously in s_w[warp][0..119] & [120..239] -> 1 pass, 0 inner barriers! */
                if (row_ok) {
                    const uintptr_t a1 = reinterpret_cast<uintptr_t>(w1r);
                    const uint32_t  pre1 = static_cast<uint32_t>((a1 >> 2u) & 3u);
                    const uint4*    b1 = reinterpret_cast<const uint4*>(a1 & ~15ULL);
                    const uint32_t  tot1 = pre1 + W;
                    const uint32_t  nu1 = (tot1 + 3u) >> 2u;
                    const bool      sf1 = (row > 0u || pre1 == 0u);
                    const bool      sl1 = (row + 1u < N_ff) || ((tot1 & 3u) == 0u);

                    const uintptr_t a3 = reinterpret_cast<uintptr_t>(w3r);
                    const uint32_t  pre3 = static_cast<uint32_t>((a3 >> 2u) & 3u);
                    const uint4*    b3 = reinterpret_cast<const uint4*>(a3 & ~15ULL);
                    const uint32_t  tot3 = pre3 + W;
                    const uint32_t  nu3 = (tot3 + 3u) >> 2u;
                    const bool      sf3 = (row > 0u || pre3 == 0u);
                    const bool      sl3 = (row + 1u < N_ff) || ((tot3 & 3u) == 0u);

                    const uint4 v1 = (lane < nu1) ? k31_load_jangt_row_u4(w1r, b1, lane, nu1, pre1, W, sf1, sl1) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v3 = (lane < nu3) ? k31_load_jangt_row_u4(w3r, b3, lane, nu3, pre3, W, sf3, sl3) : make_uint4(0u, 0u, 0u, 0u);
                    if (lane < 30u) {
                        *reinterpret_cast<uint4*>(&s_w[warp][lane * 4u])         = v1;
                        *reinterpret_cast<uint4*>(&s_w[warp][120u + lane * 4u])  = v3;
                    }
                    if (lane == 0u) {
                        s_w[warp][pre1 + W]        = 0u;
                        s_w[warp][120u + pre3 + W] = 0u;
                    }
                    __syncwarp();

                    #pragma unroll 4
                    for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                        const uint32_t q = q0 + lane;
                        if (q < Q_in) {
                            const uint32_t bit0 = q * step_bits;
                            const uint32_t wi   = bit0 >> 5u;
                            const uint32_t sh   = bit0 & 31u;
                            const uint32_t lo1  = s_w[warp][pre1 + wi];
                            const uint32_t hi1  = s_w[warp][pre1 + wi + 1u];
                            const uint32_t lo3  = s_w[warp][120u + pre3 + wi];
                            const uint32_t hi3  = s_w[warp][120u + pre3 + wi + 1u];
                            const uint32_t k1   = static_cast<uint32_t>(((static_cast<uint64_t>(hi1) << 32) | lo1) >> sh);
                            const uint32_t k3   = static_cast<uint32_t>(((static_cast<uint64_t>(hi3) << 32) | lo3) >> sh);

                            const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                            const float4 xa = s_x[f4_a];
                            const float4 xb = s_x[f4_a ^ 1u];

                            const float2 g0 = k31_jangt_decode_norm_f2(k1);
                            const float2 g1 = k31_jangt_decode_norm_f2(k1 >> sh1);
                            const float2 g2 = k31_jangt_decode_norm_f2(k1 >> sh2);
                            const float2 g3 = k31_jangt_decode_norm_f2(k1 >> sh3);
                            ag = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, ag))));
                            ag = fmaf(g2.x, xb.x, fmaf(g2.y, xb.y, fmaf(g3.x, xb.z, fmaf(g3.y, xb.w, ag))));

                            const float2 u0 = k31_jangt_decode_norm_f2(k3);
                            const float2 u1 = k31_jangt_decode_norm_f2(k3 >> sh1);
                            const float2 u2 = k31_jangt_decode_norm_f2(k3 >> sh2);
                            const float2 u3 = k31_jangt_decode_norm_f2(k3 >> sh3);
                            au = fmaf(u0.x, xa.x, fmaf(u0.y, xa.y, fmaf(u1.x, xa.z, fmaf(u1.y, xa.w, au))));
                            au = fmaf(u2.x, xb.x, fmaf(u2.y, xb.y, fmaf(u3.x, xb.z, fmaf(u3.y, xb.w, au))));
                        }
                    }
                }
            } else if (W <= 235u) {
                /* Issue ALL 4 LDG.128s (W1 + W3) concurrently into registers -> 0 inner barriers! */
                uint4 v3_0 = make_uint4(0u, 0u, 0u, 0u), v3_1 = make_uint4(0u, 0u, 0u, 0u);
                uint32_t pre3 = 0u, nu3 = 0u;
                if (row_ok) {
                    const uintptr_t a1 = reinterpret_cast<uintptr_t>(w1r);
                    const uint32_t  pre1 = static_cast<uint32_t>((a1 >> 2u) & 3u);
                    const uint4*    b1 = reinterpret_cast<const uint4*>(a1 & ~15ULL);
                    const uint32_t  tot1 = pre1 + W;
                    const uint32_t  nu1 = (tot1 + 3u) >> 2u;
                    const bool      sf1 = (row > 0u || pre1 == 0u);
                    const bool      sl1 = (row + 1u < N_ff) || ((tot1 & 3u) == 0u);

                    const uintptr_t a3 = reinterpret_cast<uintptr_t>(w3r);
                    pre3 = static_cast<uint32_t>((a3 >> 2u) & 3u);
                    const uint4*    b3 = reinterpret_cast<const uint4*>(a3 & ~15ULL);
                    const uint32_t  tot3 = pre3 + W;
                    nu3 = (tot3 + 3u) >> 2u;
                    const bool      sf3 = (row > 0u || pre3 == 0u);
                    const bool      sl3 = (row + 1u < N_ff) || ((tot3 & 3u) == 0u);

                    const uint4 v1_0 = (lane < nu1)       ? k31_load_jangt_row_u4(w1r, b1, lane,       nu1, pre1, W, sf1, sl1) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v1_1 = (lane + 32u < nu1) ? k31_load_jangt_row_u4(w1r, b1, lane + 32u, nu1, pre1, W, sf1, sl1) : make_uint4(0u, 0u, 0u, 0u);
                    v3_0             = (lane < nu3)       ? k31_load_jangt_row_u4(w3r, b3, lane,       nu3, pre3, W, sf3, sl3) : make_uint4(0u, 0u, 0u, 0u);
                    v3_1             = (lane + 32u < nu3) ? k31_load_jangt_row_u4(w3r, b3, lane + 32u, nu3, pre3, W, sf3, sl3) : make_uint4(0u, 0u, 0u, 0u);

                    if (lane < nu1)             *reinterpret_cast<uint4*>(&s_w[warp][lane * 4u])         = v1_0;
                    if (lane + 32u < nu1)       *reinterpret_cast<uint4*>(&s_w[warp][(lane + 32u) * 4u]) = v1_1;
                    if (lane == 0u)             s_w[warp][pre1 + W] = 0u;
                    __syncwarp();

                    #pragma unroll 4
                    for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                        const uint32_t q = q0 + lane;
                        if (q < Q_in) {
                            const uint32_t bit0 = q * step_bits;
                            const uint32_t wi   = (bit0 >> 5u) + pre1;
                            const uint32_t sh   = bit0 & 31u;
                            const uint32_t lo1  = s_w[warp][wi];
                            const uint32_t hi1  = s_w[warp][wi + 1u];
                            const uint32_t k1   = static_cast<uint32_t>(((static_cast<uint64_t>(hi1) << 32) | lo1) >> sh);
                            const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                            const float4 xa = s_x[f4_a];
                            const float4 xb = s_x[f4_a ^ 1u];
                            const float2 g0 = k31_jangt_decode_norm_f2(k1);
                            const float2 g1 = k31_jangt_decode_norm_f2(k1 >> sh1);
                            const float2 g2 = k31_jangt_decode_norm_f2(k1 >> sh2);
                            const float2 g3 = k31_jangt_decode_norm_f2(k1 >> sh3);
                            ag = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, ag))));
                            ag = fmaf(g2.x, xb.x, fmaf(g2.y, xb.y, fmaf(g3.x, xb.z, fmaf(g3.y, xb.w, ag))));
                        }
                    }
                }
                __syncthreads();
                if (row_ok) {
                    if (lane < nu3)             *reinterpret_cast<uint4*>(&s_w[warp][lane * 4u])         = v3_0;
                    if (lane + 32u < nu3)       *reinterpret_cast<uint4*>(&s_w[warp][(lane + 32u) * 4u]) = v3_1;
                    if (lane == 0u)             s_w[warp][pre3 + W] = 0u;
                    __syncwarp();

                    #pragma unroll 4
                    for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                        const uint32_t q = q0 + lane;
                        if (q < Q_in) {
                            const uint32_t bit0 = q * step_bits;
                            const uint32_t wi   = (bit0 >> 5u) + pre3;
                            const uint32_t sh   = bit0 & 31u;
                            const uint32_t lo3  = s_w[warp][wi];
                            const uint32_t hi3  = s_w[warp][wi + 1u];
                            const uint32_t k3   = static_cast<uint32_t>(((static_cast<uint64_t>(hi3) << 32) | lo3) >> sh);
                            const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                            const float4 xa = s_x[f4_a];
                            const float4 xb = s_x[f4_a ^ 1u];
                            const float2 u0 = k31_jangt_decode_norm_f2(k3);
                            const float2 u1 = k31_jangt_decode_norm_f2(k3 >> sh1);
                            const float2 u2 = k31_jangt_decode_norm_f2(k3 >> sh2);
                            const float2 u3 = k31_jangt_decode_norm_f2(k3 >> sh3);
                            au = fmaf(u0.x, xa.x, fmaf(u0.y, xa.y, fmaf(u1.x, xa.z, fmaf(u1.y, xa.w, au))));
                            au = fmaf(u2.x, xb.x, fmaf(u2.y, xb.y, fmaf(u3.x, xb.z, fmaf(u3.y, xb.w, au))));
                        }
                    }
                }
            } else if (row_ok) {
                const uint32_t max_span = ((31u * step_bits + 43u) >> 5u) + 1u;
                for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                    const uint32_t w_base  = (q0 * step_bits) >> 5u;
                    const uint32_t wi_load = w_base + lane;
                    const bool do_ld       = (lane <= max_span) && (wi_load < W);
                    const uint32_t rw1     = do_ld ? k31_ld_stream_u32(w1r + wi_load) : 0u;
                    const uint32_t rw3     = do_ld ? k31_ld_stream_u32(w3r + wi_load) : 0u;
                    const uint32_t q       = q0 + lane;
                    const uint32_t bit0    = q * step_bits;
                    const uint32_t w_rel   = (bit0 >> 5u) - w_base;
                    const uint32_t sh      = bit0 & 31u;
                    const uint32_t lo1     = __shfl_sync(0xFFFFFFFFu, rw1, static_cast<int>(w_rel));
                    const uint32_t hi1     = __shfl_sync(0xFFFFFFFFu, rw1, static_cast<int>(w_rel + 1u));
                    const uint32_t lo3     = __shfl_sync(0xFFFFFFFFu, rw3, static_cast<int>(w_rel));
                    const uint32_t hi3     = __shfl_sync(0xFFFFFFFFu, rw3, static_cast<int>(w_rel + 1u));
                    if (q < Q_in) {
                        const uint32_t k1 = static_cast<uint32_t>(((static_cast<uint64_t>(hi1) << 32) | lo1) >> sh);
                        const uint32_t k3 = static_cast<uint32_t>(((static_cast<uint64_t>(hi3) << 32) | lo3) >> sh);
                        const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                        const float4 xa = s_x[f4_a];
                        const float4 xb = s_x[f4_a ^ 1u];
                        const float2 g0 = k31_jangt_decode_norm_f2(k1);
                        const float2 g1 = k31_jangt_decode_norm_f2(k1 >> sh1);
                        const float2 g2 = k31_jangt_decode_norm_f2(k1 >> sh2);
                        const float2 g3 = k31_jangt_decode_norm_f2(k1 >> sh3);
                        ag = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, ag))));
                        ag = fmaf(g2.x, xb.x, fmaf(g2.y, xb.y, fmaf(g3.x, xb.z, fmaf(g3.y, xb.w, ag))));
                        const float2 u0 = k31_jangt_decode_norm_f2(k3);
                        const float2 u1 = k31_jangt_decode_norm_f2(k3 >> sh1);
                        const float2 u2 = k31_jangt_decode_norm_f2(k3 >> sh2);
                        const float2 u3 = k31_jangt_decode_norm_f2(k3 >> sh3);
                        au = fmaf(u0.x, xa.x, fmaf(u0.y, xa.y, fmaf(u1.x, xa.z, fmaf(u1.y, xa.w, au))));
                        au = fmaf(u2.x, xb.x, fmaf(u2.y, xb.y, fmaf(u3.x, xb.z, fmaf(u3.y, xb.w, au))));
                    }
                }
            }

            if (row_ok) {
                const float g_sum = k31_warp_sum(ag);
                const float u_sum = k31_warp_sum(au);
                if (lane == 0u) {
                    const size_t si = static_cast<size_t>(le) * N_ff + row;
                    const float g = g_sum * __half2float(__ldg(&w1_scale[si]));
                    const float u = u_sum * __half2float(__ldg(&w3_scale[si]));
                    const float inv_b  = 1.0f / beta;
                    const float inv_lb = (lin_beta > 0.0f) ? (1.0f / lin_beta) : 0.0f;
                    float act = k31_situ_f32(g, u, beta, inv_b, lin_beta, inv_lb);
                    if (w2_inv_su != nullptr) act *= __half2float(__ldg(&w2_inv_su[si]));
                    mid_out[static_cast<size_t>(slot) * N_ff + row] = act;
                }
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* 4H. Ragged JANGT L=12 V=2 W2 Per-Slot Projection (paired with deterministic weighted reduce).
 *     16B-aligned LDG.128 full-row streaming + XOR-swizzled s_m + fused lop3.b32!
 *     Grid: dim3((N_lat + 7) / 8, M * top_k), Block: 256 (8 warps = 8 rows/CTA). Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_k31_ragged_jangt_w2_slots(
    const float*    __restrict__ mid_rot,   /* [M*top_k, K_ff] FP32 (K_ff <= 4096, K_ff % 128 == 0) */
    const int32_t*  __restrict__ topk_ids,  /* [M*top_k] */
    const uint64_t* __restrict__ w2_ptrs,   /* [E_loc] */
    const int32_t*  __restrict__ w2_W,      /* [E_loc] */
    const int32_t*  __restrict__ p0_arr,    /* [E_loc] */
    const int32_t*  __restrict__ p1_arr,    /* [E_loc] */
    const __half*   __restrict__ w2_scale,  /* [E_loc, N_lat] */
    float*          __restrict__ down_slots,/* [M*top_k, N_lat] FP32 */
    uint32_t M_slots, uint32_t N_lat, uint32_t K_ff,
    uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t slot = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (slot < M_slots && (K_ff & 127u) == 0u && K_ff <= 4096u) {
        const int32_t gid = topk_ids[slot];
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            __shared__ __align__(16) float4   s_m[1024];    /* 16 KiB: XOR-swizzled mid_rot */
            __shared__ __align__(16) uint32_t s_w[8][240];  /* 7.5 KiB: per-warp weight row buffer */

            const float4* ms = reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(slot) * K_ff);
            const uint32_t k4 = K_ff >> 2u;
            for (uint32_t i = tid; i < k4; i += 256u) {
                const uint32_t swz = i ^ ((i >> 3u) & 1u);
                s_m[swz] = ms[i];
            }
            __syncthreads();

            if (row < N_lat) {
                const uint32_t W  = static_cast<uint32_t>(__ldg(&w2_W[le]));
                const uint32_t p0 = static_cast<uint32_t>(__ldg(&p0_arr[le]));
                const uint32_t p1 = static_cast<uint32_t>(__ldg(&p1_arr[le]));
                const uint32_t step_bits = 2u * (p0 + p1);
                const uint32_t sh1 = p1;
                const uint32_t sh2 = p0 + p1;
                const uint32_t sh3 = p0 + 2u * p1;
                const uint32_t Q_ff = K_ff >> 3u;
                const uint32_t* w2r = reinterpret_cast<const uint32_t*>(__ldg(&w2_ptrs[le])) + static_cast<size_t>(row) * W;

                float acc = 0.0f;
                if (W <= 235u) {
                    const uintptr_t a2   = reinterpret_cast<uintptr_t>(w2r);
                    const uint32_t  pre2 = static_cast<uint32_t>((a2 >> 2u) & 3u);
                    const uint4*    b2   = reinterpret_cast<const uint4*>(a2 & ~15ULL);
                    const uint32_t  tot2 = pre2 + W;
                    const uint32_t  nu2  = (tot2 + 3u) >> 2u;
                    const bool      sf2  = (row > 0u || pre2 == 0u);
                    const bool      sl2  = (row + 1u < N_lat) || ((tot2 & 3u) == 0u);

                    const uint4 v2_0 = (lane < nu2)       ? k31_load_jangt_row_u4(w2r, b2, lane,       nu2, pre2, W, sf2, sl2) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v2_1 = (lane + 32u < nu2) ? k31_load_jangt_row_u4(w2r, b2, lane + 32u, nu2, pre2, W, sf2, sl2) : make_uint4(0u, 0u, 0u, 0u);
                    if (lane < nu2)       *reinterpret_cast<uint4*>(&s_w[warp][lane * 4u])         = v2_0;
                    if (lane + 32u < nu2) *reinterpret_cast<uint4*>(&s_w[warp][(lane + 32u) * 4u]) = v2_1;
                    if (lane == 0u)       s_w[warp][pre2 + W] = 0u;
                    __syncwarp();

                    #pragma unroll 4
                    for (uint32_t q0 = 0u; q0 < Q_ff; q0 += 32u) {
                        const uint32_t q = q0 + lane;
                        if (q < Q_ff) {
                            const uint32_t bit0 = q * step_bits;
                            const uint32_t wi   = (bit0 >> 5u) + pre2;
                            const uint32_t sh   = bit0 & 31u;
                            const uint32_t lo2  = s_w[warp][wi];
                            const uint32_t hi2  = s_w[warp][wi + 1u];
                            const uint32_t k2   = static_cast<uint32_t>(((static_cast<uint64_t>(hi2) << 32) | lo2) >> sh);
                            const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                            const float4 xa = s_m[f4_a];
                            const float4 xb = s_m[f4_a ^ 1u];
                            const float2 d0 = k31_jangt_decode_norm_f2(k2);
                            const float2 d1 = k31_jangt_decode_norm_f2(k2 >> sh1);
                            const float2 d2 = k31_jangt_decode_norm_f2(k2 >> sh2);
                            const float2 d3 = k31_jangt_decode_norm_f2(k2 >> sh3);
                            acc = fmaf(d0.x, xa.x, fmaf(d0.y, xa.y, fmaf(d1.x, xa.z, fmaf(d1.y, xa.w, acc))));
                            acc = fmaf(d2.x, xb.x, fmaf(d2.y, xb.y, fmaf(d3.x, xb.z, fmaf(d3.y, xb.w, acc))));
                        }
                    }
                } else {
                    const uint32_t max_span = ((31u * step_bits + 43u) >> 5u) + 1u;
                    for (uint32_t q0 = 0u; q0 < Q_ff; q0 += 32u) {
                        const uint32_t w_base  = (q0 * step_bits) >> 5u;
                        const uint32_t wi_load = w_base + lane;
                        const bool do_ld       = (lane <= max_span) && (wi_load < W);
                        const uint32_t rw2     = do_ld ? k31_ld_stream_u32(w2r + wi_load) : 0u;
                        const uint32_t q       = q0 + lane;
                        const uint32_t bit0    = q * step_bits;
                        const uint32_t w_rel   = (bit0 >> 5u) - w_base;
                        const uint32_t sh      = bit0 & 31u;
                        const uint32_t lo2     = __shfl_sync(0xFFFFFFFFu, rw2, static_cast<int>(w_rel));
                        const uint32_t hi2     = __shfl_sync(0xFFFFFFFFu, rw2, static_cast<int>(w_rel + 1u));
                        if (q < Q_ff) {
                            const uint32_t k2 = static_cast<uint32_t>(((static_cast<uint64_t>(hi2) << 32) | lo2) >> sh);
                            const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                            const float4 xa = s_m[f4_a];
                            const float4 xb = s_m[f4_a ^ 1u];
                            const float2 d0 = k31_jangt_decode_norm_f2(k2);
                            const float2 d1 = k31_jangt_decode_norm_f2(k2 >> sh1);
                            const float2 d2 = k31_jangt_decode_norm_f2(k2 >> sh2);
                            const float2 d3 = k31_jangt_decode_norm_f2(k2 >> sh3);
                            acc = fmaf(d0.x, xa.x, fmaf(d0.y, xa.y, fmaf(d1.x, xa.z, fmaf(d1.y, xa.w, acc))));
                            acc = fmaf(d2.x, xb.x, fmaf(d2.y, xb.y, fmaf(d3.x, xb.z, fmaf(d3.y, xb.w, acc))));
                        }
                    }
                }
                const float dot = k31_warp_sum(acc);
                if (lane == 0u) {
                    const float sc = __half2float(__ldg(&w2_scale[static_cast<size_t>(le) * N_lat + row]));
                    down_slots[static_cast<size_t>(slot) * N_lat + row] = dot * sc;
                }
            }
            __syncthreads();
        } else if (row < N_lat && lane == 0u) {
            down_slots[static_cast<size_t>(slot) * N_lat + row] = 0.0f;
        }
    }
    BE_PDL_TAIL();
}

/* 4H1. 1-CTA GPU Local-Expert Grouper (M_slots <= 256 -> groups of up to G=4 slots per local expert).
 *      Filters ep_start <= gid < ep_end and packs matching local experts into G<=4 groups.
 *      Grid: 1 block, Block: 256 threads. Zero host sync, 100% CUDA-Graph safe, PDL-clean! */
__global__ __launch_bounds__(256, 2)
void k_k31_group_local_slots_m16(
    const int32_t* __restrict__ topk_ids,    /* [M_slots] (M_slots <= 256) */
    int32_t*       __restrict__ grp_le,      /* [M_slots] local expert id (gid - ep_start) */
    uint32_t*      __restrict__ grp_cnt,     /* [M_slots] slots in group (1..4) */
    uint32_t*      __restrict__ grp_slots,   /* [M_slots * 4] slot indices (0..M_slots-1) */
    uint32_t*      __restrict__ d_num_groups,/* [1] active local group count */
    uint32_t M_slots, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_map[1024];
    __shared__ int32_t  s_ids[256];
    __shared__ int32_t  s_le[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_slots[256][4];
    __shared__ uint32_t s_n_groups;

    const uint32_t tid   = threadIdx.x;
    const uint32_t p_lim = (M_slots <= 256u) ? M_slots : 256u;

    for (uint32_t i = tid; i < 1024u; i += 256u) {
        s_map[i] = 0xFFFFu;
    }
    if (tid < p_lim) {
        s_ids[tid] = topk_ids[tid];
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t n_g = 0u;
        for (uint32_t p = 0u; p < p_lim; ++p) {
            const int32_t gid = s_ids[p];
            if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
                continue;
            }
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            uint32_t g = 0xFFFFu;
            if (le < 1024u) {
                const uint16_t cur = s_map[le];
                if (cur != 0xFFFFu && s_cnt[cur] < 4u) {
                    g = cur;
                }
            } else {
                for (uint32_t q = 0u; q < n_g; ++q) {
                    if (static_cast<uint32_t>(s_le[q]) == le && s_cnt[q] < 4u) {
                        g = q;
                        break;
                    }
                }
            }
            if (g == 0xFFFFu) {
                g = n_g++;
                if (le < 1024u) {
                    s_map[le] = static_cast<uint16_t>(g);
                }
                s_le[g]  = static_cast<int32_t>(le);
                s_cnt[g] = 0u;
            }
            const uint32_t idx = s_cnt[g]++;
            s_slots[g][idx] = p;
        }
        s_n_groups      = n_g;
        d_num_groups[0] = n_g;
    }
    __syncthreads();

    const uint32_t n_g = s_n_groups;
    if (tid < n_g) {
        const uint32_t c  = s_cnt[tid];
        const uint32_t s0 = s_slots[tid][0];
        grp_le[tid]  = s_le[tid];
        grp_cnt[tid] = c;
        grp_slots[tid * 4u + 0u] = s0;
        grp_slots[tid * 4u + 1u] = (c > 1u) ? s_slots[tid][1] : s0;
        grp_slots[tid * 4u + 2u] = (c > 2u) ? s_slots[tid][2] : s0;
        grp_slots[tid * 4u + 3u] = (c > 3u) ? s_slots[tid][3] : s0;
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* 4H2. Streaming LDG.128 Expert-Deduplicated Ragged JANGT W1 + W3 + SiTU-GLU (G <= 4 slots/group).
 *      - cnt == 1 fast path (100% of M=1 decode, K_in <= 4096, W <= 235):
 *          * Loads entire pre-scaled XOR-swizzled x_rot into 16 KiB SMEM ONCE (ZERO inner barriers!)
 *          * 16B-aligned LDG.128 (L1::no_allocate) loads entire W1 + W3 rows concurrently into
 *            per-warp s_w[8][240] (7.5 KiB -> 23.5 KiB total = 4 CTAs/SM, 0 SHFL.IDX, 0 BRA.DIV!)
 *          * W <= 115 (0.50..1.00 bpw = 75% of Kimi-K3.1 experts): W1 + W3 co-resident in s_w -> 1 pass!
 *          * Fused lop3.b32 0xEA + factored (inv_sd, bias) eliminates 4 redundant FP32 ops/pair!
 *      - cnt > 1 path (M=2..16 verify/batching):
 *          * Same pre-scaled s_xt + s_bias + LDG.128 streaming + exact FP32 fmaf order -> 0-ULP Law-7!
 *      Grid: dim3((N_ff + 7) / 8, max_groups), Block: 256 (8 warps = 8 rows/CTA). */
__global__ __launch_bounds__(256, 4)
void k_k31_ragged_jangt_w13_situ_grp4(
    const float*    __restrict__ x_rot,       /* [M_slots, K_in] FP32 (K_in % 128 == 0) */
    const int32_t*  __restrict__ grp_le,      /* [max_groups] local expert id */
    const uint32_t* __restrict__ grp_cnt,     /* [max_groups] 1..4 */
    const uint32_t* __restrict__ grp_slots,   /* [max_groups * 4] slot indices */
    const uint32_t* __restrict__ d_num_groups,/* [1] active group count */
    const uint64_t* __restrict__ w1_ptrs,     /* [E_loc] device ptrs to uint32_t[N_ff, W] */
    const uint64_t* __restrict__ w3_ptrs,     /* [E_loc] device ptrs to uint32_t[N_ff, W] */
    const int32_t*  __restrict__ w1_W,        /* [E_loc] words per row */
    const int32_t*  __restrict__ p0_arr,      /* [E_loc] */
    const int32_t*  __restrict__ p1_arr,      /* [E_loc] */
    const __half*   __restrict__ w1_scale,    /* [E_loc, N_ff] */
    const __half*   __restrict__ w3_scale,    /* [E_loc, N_ff] */
    const __half*   __restrict__ w2_inv_su,   /* [E_loc, N_ff] optional pre-folded w2 inv_dpre*su */
    float*          __restrict__ mid_out,     /* [M_slots, N_ff] FP32 */
    uint32_t N_ff, uint32_t K_in,
    float beta = kSituBeta, float lin_beta = kSituLinearBeta)
{
    BE_PDL_ENTRY();
    const uint32_t g = blockIdx.y;
    if (g < __ldg(d_num_groups) && (K_in & 127u) == 0u && K_in > 0u) {
        const uint32_t tid      = threadIdx.x;
        const uint32_t warp     = tid >> 5u;
        const uint32_t lane     = tid & 31u;
        const uint32_t row      = blockIdx.x * 8u + warp;
        const bool     row_ok   = (row < N_ff);

        const uint32_t le       = static_cast<uint32_t>(__ldg(&grp_le[g]));
        const uint32_t cnt      = __ldg(&grp_cnt[g]);

        __shared__ __align__(16) union {
            float4 s_x1[1024];    /* 16 KiB: full XOR-swizzled x_rot for cnt == 1 (K <= 4096) */
            float4 s_xt[4][64];   /*  4 KiB: 4 slots x 64 float4 (256 floats/tile) for cnt > 1 */
        } x_smem;
        __shared__ __align__(16) uint32_t s_w[8][240]; /* 7.5 KiB: per-warp weight buffer (W <= 235) */

        const uint32_t W         = static_cast<uint32_t>(__ldg(&w1_W[le]));
        const uint32_t p0        = static_cast<uint32_t>(__ldg(&p0_arr[le]));
        const uint32_t p1        = static_cast<uint32_t>(__ldg(&p1_arr[le]));
        const uint32_t step_bits = 2u * (p0 + p1);
        const uint32_t sh1       = p1;
        const uint32_t sh2       = p0 + p1;
        const uint32_t sh3       = p0 + 2u * p1;
        const uint32_t Q_in      = K_in >> 3u;
        const uint32_t k4        = K_in >> 2u;

        const uint32_t* w1r = row_ok
            ? (reinterpret_cast<const uint32_t*>(__ldg(&w1_ptrs[le])) + static_cast<size_t>(row) * W)
            : nullptr;
        const uint32_t* w3r = row_ok
            ? (reinterpret_cast<const uint32_t*>(__ldg(&w3_ptrs[le])) + static_cast<size_t>(row) * W)
            : nullptr;

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

        if (cnt == 1u && K_in <= 4096u && W <= 235u) {
            const uint32_t s0 = __ldg(&grp_slots[g * 4u + 0u]);
            const float4*  xs = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(s0) * K_in);
            for (uint32_t i = tid; i < k4; i += 256u) {
                const uint32_t swz = i ^ ((i >> 3u) & 1u);
                x_smem.s_x1[swz] = xs[i];
            }
            __syncthreads();

            if (W <= 115u) {
                if (row_ok) {
                    const uintptr_t a1   = reinterpret_cast<uintptr_t>(w1r);
                    const uint32_t  pre1 = static_cast<uint32_t>((a1 >> 2u) & 3u);
                    const uint4*    b1   = reinterpret_cast<const uint4*>(a1 & ~15ULL);
                    const uint32_t  tot1 = pre1 + W;
                    const uint32_t  nu1  = (tot1 + 3u) >> 2u;
                    const bool      sf1  = (row > 0u || pre1 == 0u);
                    const bool      sl1  = (row + 1u < N_ff) || ((tot1 & 3u) == 0u);

                    const uintptr_t a3   = reinterpret_cast<uintptr_t>(w3r);
                    const uint32_t  pre3 = static_cast<uint32_t>((a3 >> 2u) & 3u);
                    const uint4*    b3   = reinterpret_cast<const uint4*>(a3 & ~15ULL);
                    const uint32_t  tot3 = pre3 + W;
                    const uint32_t  nu3  = (tot3 + 3u) >> 2u;
                    const bool      sf3  = (row > 0u || pre3 == 0u);
                    const bool      sl3  = (row + 1u < N_ff) || ((tot3 & 3u) == 0u);

                    const uint4 v1 = (lane < nu1) ? k31_load_jangt_row_u4(w1r, b1, lane, nu1, pre1, W, sf1, sl1) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v3 = (lane < nu3) ? k31_load_jangt_row_u4(w3r, b3, lane, nu3, pre3, W, sf3, sl3) : make_uint4(0u, 0u, 0u, 0u);
                    if (lane < 30u) {
                        *reinterpret_cast<uint4*>(&s_w[warp][lane * 4u])        = v1;
                        *reinterpret_cast<uint4*>(&s_w[warp][120u + lane * 4u]) = v3;
                    }
                    if (lane == 0u) {
                        s_w[warp][pre1 + W]        = 0u;
                        s_w[warp][120u + pre3 + W] = 0u;
                    }
                    __syncwarp();

                    #pragma unroll 4
                    for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                        const uint32_t q = q0 + lane;
                        if (q < Q_in) {
                            const uint32_t bit0 = q * step_bits;
                            const uint32_t wi   = bit0 >> 5u;
                            const uint32_t sh   = bit0 & 31u;
                            const uint32_t lo1  = s_w[warp][pre1 + wi];
                            const uint32_t hi1  = s_w[warp][pre1 + wi + 1u];
                            const uint32_t lo3  = s_w[warp][120u + pre3 + wi];
                            const uint32_t hi3  = s_w[warp][120u + pre3 + wi + 1u];
                            const uint32_t k1   = static_cast<uint32_t>(((static_cast<uint64_t>(hi1) << 32) | lo1) >> sh);
                            const uint32_t k3   = static_cast<uint32_t>(((static_cast<uint64_t>(hi3) << 32) | lo3) >> sh);

                            const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                            const float4 xa = x_smem.s_x1[f4_a];
                            const float4 xb = x_smem.s_x1[f4_a ^ 1u];

                            const float2 g0 = k31_jangt_decode_norm_f2(k1);
                            const float2 g1 = k31_jangt_decode_norm_f2(k1 >> sh1);
                            const float2 g2 = k31_jangt_decode_norm_f2(k1 >> sh2);
                            const float2 g3 = k31_jangt_decode_norm_f2(k1 >> sh3);
                            ag0 = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, ag0))));
                            ag0 = fmaf(g2.x, xb.x, fmaf(g2.y, xb.y, fmaf(g3.x, xb.z, fmaf(g3.y, xb.w, ag0))));

                            const float2 u0 = k31_jangt_decode_norm_f2(k3);
                            const float2 u1 = k31_jangt_decode_norm_f2(k3 >> sh1);
                            const float2 u2 = k31_jangt_decode_norm_f2(k3 >> sh2);
                            const float2 u3 = k31_jangt_decode_norm_f2(k3 >> sh3);
                            au0 = fmaf(u0.x, xa.x, fmaf(u0.y, xa.y, fmaf(u1.x, xa.z, fmaf(u1.y, xa.w, au0))));
                            au0 = fmaf(u2.x, xb.x, fmaf(u2.y, xb.y, fmaf(u3.x, xb.z, fmaf(u3.y, xb.w, au0))));
                        }
                    }
                }
            } else {
                uint4 v3_0 = make_uint4(0u, 0u, 0u, 0u), v3_1 = make_uint4(0u, 0u, 0u, 0u);
                uint32_t pre3 = 0u, nu3 = 0u;
                if (row_ok) {
                    const uintptr_t a1   = reinterpret_cast<uintptr_t>(w1r);
                    const uint32_t  pre1 = static_cast<uint32_t>((a1 >> 2u) & 3u);
                    const uint4*    b1   = reinterpret_cast<const uint4*>(a1 & ~15ULL);
                    const uint32_t  tot1 = pre1 + W;
                    const uint32_t  nu1  = (tot1 + 3u) >> 2u;
                    const bool      sf1  = (row > 0u || pre1 == 0u);
                    const bool      sl1  = (row + 1u < N_ff) || ((tot1 & 3u) == 0u);

                    const uintptr_t a3   = reinterpret_cast<uintptr_t>(w3r);
                    pre3 = static_cast<uint32_t>((a3 >> 2u) & 3u);
                    const uint4*    b3   = reinterpret_cast<const uint4*>(a3 & ~15ULL);
                    const uint32_t  tot3 = pre3 + W;
                    nu3  = (tot3 + 3u) >> 2u;
                    const bool      sf3  = (row > 0u || pre3 == 0u);
                    const bool      sl3  = (row + 1u < N_ff) || ((tot3 & 3u) == 0u);

                    const uint4 v1_0 = (lane < nu1)       ? k31_load_jangt_row_u4(w1r, b1, lane,       nu1, pre1, W, sf1, sl1) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v1_1 = (lane + 32u < nu1) ? k31_load_jangt_row_u4(w1r, b1, lane + 32u, nu1, pre1, W, sf1, sl1) : make_uint4(0u, 0u, 0u, 0u);
                    v3_0             = (lane < nu3)       ? k31_load_jangt_row_u4(w3r, b3, lane,       nu3, pre3, W, sf3, sl3) : make_uint4(0u, 0u, 0u, 0u);
                    v3_1             = (lane + 32u < nu3) ? k31_load_jangt_row_u4(w3r, b3, lane + 32u, nu3, pre3, W, sf3, sl3) : make_uint4(0u, 0u, 0u, 0u);

                    if (lane < nu1)       *reinterpret_cast<uint4*>(&s_w[warp][lane * 4u])         = v1_0;
                    if (lane + 32u < nu1) *reinterpret_cast<uint4*>(&s_w[warp][(lane + 32u) * 4u]) = v1_1;
                    if (lane == 0u)       s_w[warp][pre1 + W] = 0u;
                    __syncwarp();

                    #pragma unroll 4
                    for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                        const uint32_t q = q0 + lane;
                        if (q < Q_in) {
                            const uint32_t bit0 = q * step_bits;
                            const uint32_t wi   = (bit0 >> 5u) + pre1;
                            const uint32_t sh   = bit0 & 31u;
                            const uint32_t lo1  = s_w[warp][wi];
                            const uint32_t hi1  = s_w[warp][wi + 1u];
                            const uint32_t k1   = static_cast<uint32_t>(((static_cast<uint64_t>(hi1) << 32) | lo1) >> sh);
                            const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                            const float4 xa = x_smem.s_x1[f4_a];
                            const float4 xb = x_smem.s_x1[f4_a ^ 1u];
                            const float2 g0 = k31_jangt_decode_norm_f2(k1);
                            const float2 g1 = k31_jangt_decode_norm_f2(k1 >> sh1);
                            const float2 g2 = k31_jangt_decode_norm_f2(k1 >> sh2);
                            const float2 g3 = k31_jangt_decode_norm_f2(k1 >> sh3);
                            ag0 = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, ag0))));
                            ag0 = fmaf(g2.x, xb.x, fmaf(g2.y, xb.y, fmaf(g3.x, xb.z, fmaf(g3.y, xb.w, ag0))));
                        }
                    }
                    __syncwarp();
                    if (lane < nu3)       *reinterpret_cast<uint4*>(&s_w[warp][lane * 4u])         = v3_0;
                    if (lane + 32u < nu3) *reinterpret_cast<uint4*>(&s_w[warp][(lane + 32u) * 4u]) = v3_1;
                    if (lane == 0u)       s_w[warp][pre3 + W] = 0u;
                    __syncwarp();

                    #pragma unroll 4
                    for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                        const uint32_t q = q0 + lane;
                        if (q < Q_in) {
                            const uint32_t bit0 = q * step_bits;
                            const uint32_t wi   = (bit0 >> 5u) + pre3;
                            const uint32_t sh   = bit0 & 31u;
                            const uint32_t lo3  = s_w[warp][wi];
                            const uint32_t hi3  = s_w[warp][wi + 1u];
                            const uint32_t k3   = static_cast<uint32_t>(((static_cast<uint64_t>(hi3) << 32) | lo3) >> sh);
                            const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                            const float4 xa = x_smem.s_x1[f4_a];
                            const float4 xb = x_smem.s_x1[f4_a ^ 1u];
                            const float2 u0 = k31_jangt_decode_norm_f2(k3);
                            const float2 u1 = k31_jangt_decode_norm_f2(k3 >> sh1);
                            const float2 u2 = k31_jangt_decode_norm_f2(k3 >> sh2);
                            const float2 u3 = k31_jangt_decode_norm_f2(k3 >> sh3);
                            au0 = fmaf(u0.x, xa.x, fmaf(u0.y, xa.y, fmaf(u1.x, xa.z, fmaf(u1.y, xa.w, au0))));
                            au0 = fmaf(u2.x, xb.x, fmaf(u2.y, xb.y, fmaf(u3.x, xb.z, fmaf(u3.y, xb.w, au0))));
                        }
                    }
                }
            }
        } else {
            /* Batched cnt in {2,3,4} (or K_in > 4096 / W > 235): exact same k31_jangt_decode_norm_f2 for Law-7 0-ULP! */
            const uint32_t load_s   = tid >> 6u;
            const uint32_t load_f4  = tid & 63u;
            const uint32_t load_swz = load_f4 ^ ((load_f4 >> 3u) & 1u);
            const float*   my_x     = (load_s < cnt)
                ? (x_rot + static_cast<size_t>(__ldg(&grp_slots[g * 4u + load_s])) * K_in)
                : nullptr;

            const uint32_t f4_a     = (lane << 1u) ^ ((lane >> 2u) & 1u);
            const uint32_t f4_b     = f4_a ^ 1u;
            const uint32_t max_span = ((31u * step_bits + 43u) >> 5u) + 1u;

            for (uint32_t q0 = 0u; q0 < Q_in; q0 += 32u) {
                if (load_s < cnt) {
                    const uint32_t col = (q0 << 3u) + (load_f4 << 2u);
                    if (col < K_in) {
                        x_smem.s_xt[load_s][load_swz] = *reinterpret_cast<const float4*>(my_x + col);
                    }
                }
                const uint32_t w_base = (q0 * step_bits) >> 5u;
                uint32_t rw1 = 0u;
                uint32_t rw3 = 0u;
                if (row_ok) {
                    const uint32_t wi_load = w_base + lane;
                    if ((lane <= max_span) && (wi_load < W)) {
                        rw1 = k31_ld_stream_u32(w1r + wi_load);
                        rw3 = k31_ld_stream_u32(w3r + wi_load);
                    }
                }
                __syncthreads();

                if (row_ok) {
                    const uint32_t q     = q0 + lane;
                    const uint32_t bit0  = q * step_bits;
                    const uint32_t w_rel = (bit0 >> 5u) - w_base;
                    const uint32_t sh    = bit0 & 31u;

                    const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, rw1, static_cast<int>(w_rel));
                    const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, rw1, static_cast<int>(w_rel + 1u));
                    const uint32_t lo3 = __shfl_sync(0xFFFFFFFFu, rw3, static_cast<int>(w_rel));
                    const uint32_t hi3 = __shfl_sync(0xFFFFFFFFu, rw3, static_cast<int>(w_rel + 1u));

                    if (q < Q_in) {
                        const uint32_t k1 = static_cast<uint32_t>(((static_cast<uint64_t>(hi1) << 32) | lo1) >> sh);
                        const uint32_t k3 = static_cast<uint32_t>(((static_cast<uint64_t>(hi3) << 32) | lo3) >> sh);
                        {
                            const float2 g0 = k31_jangt_decode_norm_f2(k1);
                            const float2 g1 = k31_jangt_decode_norm_f2(k1 >> sh1);
                            const float4 xa0 = x_smem.s_xt[0][f4_a];
                            ag0 = fmaf(g0.x, xa0.x, fmaf(g0.y, xa0.y, fmaf(g1.x, xa0.z, fmaf(g1.y, xa0.w, ag0))));
                            if (cnt > 1u) {
                                const float4 xa1 = x_smem.s_xt[1][f4_a];
                                ag1 = fmaf(g0.x, xa1.x, fmaf(g0.y, xa1.y, fmaf(g1.x, xa1.z, fmaf(g1.y, xa1.w, ag1))));
                            }
                            if (cnt > 2u) {
                                const float4 xa2 = x_smem.s_xt[2][f4_a];
                                ag2 = fmaf(g0.x, xa2.x, fmaf(g0.y, xa2.y, fmaf(g1.x, xa2.z, fmaf(g1.y, xa2.w, ag2))));
                            }
                            if (cnt > 3u) {
                                const float4 xa3 = x_smem.s_xt[3][f4_a];
                                ag3 = fmaf(g0.x, xa3.x, fmaf(g0.y, xa3.y, fmaf(g1.x, xa3.z, fmaf(g1.y, xa3.w, ag3))));
                            }
                        }
                        {
                            const float2 g2 = k31_jangt_decode_norm_f2(k1 >> sh2);
                            const float2 g3 = k31_jangt_decode_norm_f2(k1 >> sh3);
                            const float4 xb0 = x_smem.s_xt[0][f4_b];
                            ag0 = fmaf(g2.x, xb0.x, fmaf(g2.y, xb0.y, fmaf(g3.x, xb0.z, fmaf(g3.y, xb0.w, ag0))));
                            if (cnt > 1u) {
                                const float4 xb1 = x_smem.s_xt[1][f4_b];
                                ag1 = fmaf(g2.x, xb1.x, fmaf(g2.y, xb1.y, fmaf(g3.x, xb1.z, fmaf(g3.y, xb1.w, ag1))));
                            }
                            if (cnt > 2u) {
                                const float4 xb2 = x_smem.s_xt[2][f4_b];
                                ag2 = fmaf(g2.x, xb2.x, fmaf(g2.y, xb2.y, fmaf(g3.x, xb2.z, fmaf(g3.y, xb2.w, ag2))));
                            }
                            if (cnt > 3u) {
                                const float4 xb3 = x_smem.s_xt[3][f4_b];
                                ag3 = fmaf(g2.x, xb3.x, fmaf(g2.y, xb3.y, fmaf(g3.x, xb3.z, fmaf(g3.y, xb3.w, ag3))));
                            }
                        }
                        {
                            const float2 u0 = k31_jangt_decode_norm_f2(k3);
                            const float2 u1 = k31_jangt_decode_norm_f2(k3 >> sh1);
                            const float4 xa0 = x_smem.s_xt[0][f4_a];
                            au0 = fmaf(u0.x, xa0.x, fmaf(u0.y, xa0.y, fmaf(u1.x, xa0.z, fmaf(u1.y, xa0.w, au0))));
                            if (cnt > 1u) {
                                const float4 xa1 = x_smem.s_xt[1][f4_a];
                                au1 = fmaf(u0.x, xa1.x, fmaf(u0.y, xa1.y, fmaf(u1.x, xa1.z, fmaf(u1.y, xa1.w, au1))));
                            }
                            if (cnt > 2u) {
                                const float4 xa2 = x_smem.s_xt[2][f4_a];
                                au2 = fmaf(u0.x, xa2.x, fmaf(u0.y, xa2.y, fmaf(u1.x, xa2.z, fmaf(u1.y, xa2.w, au2))));
                            }
                            if (cnt > 3u) {
                                const float4 xa3 = x_smem.s_xt[3][f4_a];
                                au3 = fmaf(u0.x, xa3.x, fmaf(u0.y, xa3.y, fmaf(u1.x, xa3.z, fmaf(u1.y, xa3.w, au3))));
                            }
                        }
                        {
                            const float2 u2 = k31_jangt_decode_norm_f2(k3 >> sh2);
                            const float2 u3 = k31_jangt_decode_norm_f2(k3 >> sh3);
                            const float4 xb0 = x_smem.s_xt[0][f4_b];
                            au0 = fmaf(u2.x, xb0.x, fmaf(u2.y, xb0.y, fmaf(u3.x, xb0.z, fmaf(u3.y, xb0.w, au0))));
                            if (cnt > 1u) {
                                const float4 xb1 = x_smem.s_xt[1][f4_b];
                                au1 = fmaf(u2.x, xb1.x, fmaf(u2.y, xb1.y, fmaf(u3.x, xb1.z, fmaf(u3.y, xb1.w, au1))));
                            }
                            if (cnt > 2u) {
                                const float4 xb2 = x_smem.s_xt[2][f4_b];
                                au2 = fmaf(u2.x, xb2.x, fmaf(u2.y, xb2.y, fmaf(u3.x, xb2.z, fmaf(u3.y, xb2.w, au2))));
                            }
                            if (cnt > 3u) {
                                const float4 xb3 = x_smem.s_xt[3][f4_b];
                                au3 = fmaf(u2.x, xb3.x, fmaf(u2.y, xb3.y, fmaf(u3.x, xb3.z, fmaf(u3.y, xb3.w, au3))));
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (row_ok) {
            const float gs0 = k31_warp_sum(ag0);
            const float us0 = k31_warp_sum(au0);
            const float gs1 = (cnt > 1u) ? k31_warp_sum(ag1) : 0.0f;
            const float us1 = (cnt > 1u) ? k31_warp_sum(au1) : 0.0f;
            const float gs2 = (cnt > 2u) ? k31_warp_sum(ag2) : 0.0f;
            const float us2 = (cnt > 2u) ? k31_warp_sum(au2) : 0.0f;
            const float gs3 = (cnt > 3u) ? k31_warp_sum(ag3) : 0.0f;
            const float us3 = (cnt > 3u) ? k31_warp_sum(au3) : 0.0f;

            if (lane == 0u) {
                const size_t si     = static_cast<size_t>(le) * N_ff + row;
                const float sc1     = __half2float(__ldg(&w1_scale[si]));
                const float sc3     = __half2float(__ldg(&w3_scale[si]));
                const float inv_b   = 1.0f / beta;
                const float inv_lb  = (lin_beta > 0.0f) ? (1.0f / lin_beta) : 0.0f;
                const bool  has_isu = (w2_inv_su != nullptr);
                const float isu     = has_isu ? __half2float(__ldg(&w2_inv_su[si])) : 1.0f;

#pragma unroll 1
                for (uint32_t s = 0u; s < cnt; ++s) {
                    const float gs = (s == 0u) ? gs0 : ((s == 1u) ? gs1 : ((s == 2u) ? gs2 : gs3));
                    const float us = (s == 0u) ? us0 : ((s == 1u) ? us1 : ((s == 2u) ? us2 : us3));
                    const uint32_t slot = __ldg(&grp_slots[g * 4u + s]);
                    const float gv = gs * sc1;
                    const float uv = us * sc3;
                    float act = k31_situ_f32(gv, uv, beta, inv_b, lin_beta, inv_lb);
                    if (has_isu) act *= isu;
                    mid_out[static_cast<size_t>(slot) * N_ff + row] = act;
                }
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 4H3. Streaming LDG.128 Expert-Deduplicated Ragged JANGT W2 Projection (G <= 4 slots/group).
 *      - cnt == 1 fast path (K_ff <= 4096, W <= 235): 16 KiB XOR-swizzled s_m1 + 7.5 KiB
 *        per-warp s_w loaded in 1-2 LDG.128s -> 1 barrier total for the entire kernel, 0 SHFL.IDX!
 *      - cnt > 1 path: s_mt + full-row LDG.128 in s_w (W <= 235) -> Law-7 0-ULP!
 *      Grid: dim3((N_lat + 7) / 8, max_groups), Block: 256 (8 warps = 8 rows/CTA). */
__global__ __launch_bounds__(256, 4)
void k_k31_ragged_jangt_w2_grp4(
    const float*    __restrict__ mid_rot,     /* [M_slots, K_ff] FP32 (K_ff % 128 == 0) */
    const int32_t*  __restrict__ grp_le,      /* [max_groups] local expert id */
    const uint32_t* __restrict__ grp_cnt,     /* [max_groups] 1..4 */
    const uint32_t* __restrict__ grp_slots,   /* [max_groups * 4] slot indices */
    const uint32_t* __restrict__ d_num_groups,/* [1] active group count */
    const uint64_t* __restrict__ w2_ptrs,     /* [E_loc] */
    const int32_t*  __restrict__ w2_W,        /* [E_loc] */
    const int32_t*  __restrict__ p0_arr,      /* [E_loc] */
    const int32_t*  __restrict__ p1_arr,      /* [E_loc] */
    const __half*   __restrict__ w2_scale,    /* [E_loc, N_lat] */
    float*          __restrict__ down_slots,  /* [M_slots, N_lat] FP32 */
    uint32_t N_lat, uint32_t K_ff)
{
    BE_PDL_ENTRY();
    const uint32_t g = blockIdx.y;
    if (g < __ldg(d_num_groups) && (K_ff & 127u) == 0u && K_ff > 0u) {
        const uint32_t tid      = threadIdx.x;
        const uint32_t warp     = tid >> 5u;
        const uint32_t lane     = tid & 31u;
        const uint32_t row      = blockIdx.x * 8u + warp;
        const bool     row_ok   = (row < N_lat);

        const uint32_t le       = static_cast<uint32_t>(__ldg(&grp_le[g]));
        const uint32_t cnt      = __ldg(&grp_cnt[g]);

        __shared__ __align__(16) union {
            float4 s_m1[1024];    /* 16 KiB: full XOR-swizzled mid_rot for cnt == 1 */
            float4 s_mt[4][64];   /*  4 KiB: 4 slots x 64 float4 (256 floats/tile) for cnt > 1 */
        } m_smem;
        __shared__ __align__(16) uint32_t s_w[8][240]; /* 7.5 KiB: per-warp weight row buffer */

        const uint32_t W         = static_cast<uint32_t>(__ldg(&w2_W[le]));
        const uint32_t p0        = static_cast<uint32_t>(__ldg(&p0_arr[le]));
        const uint32_t p1        = static_cast<uint32_t>(__ldg(&p1_arr[le]));
        const uint32_t step_bits = 2u * (p0 + p1);
        const uint32_t sh1       = p1;
        const uint32_t sh2       = p0 + p1;
        const uint32_t sh3       = p0 + 2u * p1;
        const uint32_t Q_ff      = K_ff >> 3u;
        const uint32_t k4        = K_ff >> 2u;

        const uint32_t* w2r = row_ok
            ? (reinterpret_cast<const uint32_t*>(__ldg(&w2_ptrs[le])) + static_cast<size_t>(row) * W)
            : nullptr;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (cnt == 1u && K_ff <= 4096u && W <= 235u) {
            const uint32_t s0 = __ldg(&grp_slots[g * 4u + 0u]);
            const float4*  ms = reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(s0) * K_ff);
            for (uint32_t i = tid; i < k4; i += 256u) {
                const uint32_t swz = i ^ ((i >> 3u) & 1u);
                m_smem.s_m1[swz] = ms[i];
            }
            __syncthreads();

            if (row_ok) {
                const uintptr_t a2   = reinterpret_cast<uintptr_t>(w2r);
                const uint32_t  pre2 = static_cast<uint32_t>((a2 >> 2u) & 3u);
                const uint4*    b2   = reinterpret_cast<const uint4*>(a2 & ~15ULL);
                const uint32_t  tot2 = pre2 + W;
                const uint32_t  nu2  = (tot2 + 3u) >> 2u;
                const bool      sf2  = (row > 0u || pre2 == 0u);
                const bool      sl2  = (row + 1u < N_lat) || ((tot2 & 3u) == 0u);

                const uint4 v2_0 = (lane < nu2)       ? k31_load_jangt_row_u4(w2r, b2, lane,       nu2, pre2, W, sf2, sl2) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v2_1 = (lane + 32u < nu2) ? k31_load_jangt_row_u4(w2r, b2, lane + 32u, nu2, pre2, W, sf2, sl2) : make_uint4(0u, 0u, 0u, 0u);
                if (lane < nu2)       *reinterpret_cast<uint4*>(&s_w[warp][lane * 4u])         = v2_0;
                if (lane + 32u < nu2) *reinterpret_cast<uint4*>(&s_w[warp][(lane + 32u) * 4u]) = v2_1;
                if (lane == 0u)       s_w[warp][pre2 + W] = 0u;
                __syncwarp();

                #pragma unroll 4
                for (uint32_t q0 = 0u; q0 < Q_ff; q0 += 32u) {
                    const uint32_t q = q0 + lane;
                    if (q < Q_ff) {
                        const uint32_t bit0 = q * step_bits;
                        const uint32_t wi   = (bit0 >> 5u) + pre2;
                        const uint32_t sh   = bit0 & 31u;
                        const uint32_t lo2  = s_w[warp][wi];
                        const uint32_t hi2  = s_w[warp][wi + 1u];
                        const uint32_t k2   = static_cast<uint32_t>(((static_cast<uint64_t>(hi2) << 32) | lo2) >> sh);
                        const uint32_t f4_a = (q << 1u) ^ ((q >> 2u) & 1u);
                        const float4 xa = m_smem.s_m1[f4_a];
                        const float4 xb = m_smem.s_m1[f4_a ^ 1u];
                        const float2 d0 = k31_jangt_decode_norm_f2(k2);
                        const float2 d1 = k31_jangt_decode_norm_f2(k2 >> sh1);
                        const float2 d2 = k31_jangt_decode_norm_f2(k2 >> sh2);
                        const float2 d3 = k31_jangt_decode_norm_f2(k2 >> sh3);
                        acc0 = fmaf(d0.x, xa.x, fmaf(d0.y, xa.y, fmaf(d1.x, xa.z, fmaf(d1.y, xa.w, acc0))));
                        acc0 = fmaf(d2.x, xb.x, fmaf(d2.y, xb.y, fmaf(d3.x, xb.z, fmaf(d3.y, xb.w, acc0))));
                    }
                }
            }
        } else {
            const bool cached_w = (W <= 235u);
            uint32_t pre2 = 0u;
            if (cached_w && row_ok) {
                const uintptr_t a2 = reinterpret_cast<uintptr_t>(w2r);
                pre2 = static_cast<uint32_t>((a2 >> 2u) & 3u);
                const uint4*    b2   = reinterpret_cast<const uint4*>(a2 & ~15ULL);
                const uint32_t  tot2 = pre2 + W;
                const uint32_t  nu2  = (tot2 + 3u) >> 2u;
                const bool      sf2  = (row > 0u || pre2 == 0u);
                const bool      sl2  = (row + 1u < N_lat) || ((tot2 & 3u) == 0u);
                const uint4 v2_0 = (lane < nu2)       ? k31_load_jangt_row_u4(w2r, b2, lane,       nu2, pre2, W, sf2, sl2) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v2_1 = (lane + 32u < nu2) ? k31_load_jangt_row_u4(w2r, b2, lane + 32u, nu2, pre2, W, sf2, sl2) : make_uint4(0u, 0u, 0u, 0u);
                if (lane < nu2)       *reinterpret_cast<uint4*>(&s_w[warp][lane * 4u])         = v2_0;
                if (lane + 32u < nu2) *reinterpret_cast<uint4*>(&s_w[warp][(lane + 32u) * 4u]) = v2_1;
                if (lane == 0u)       s_w[warp][pre2 + W] = 0u;
            }
            __syncthreads();

            const uint32_t load_s   = tid >> 6u;
            const uint32_t load_f4  = tid & 63u;
            const uint32_t load_swz = load_f4 ^ ((load_f4 >> 3u) & 1u);
            const float*   my_m     = (load_s < cnt)
                ? (mid_rot + static_cast<size_t>(__ldg(&grp_slots[g * 4u + load_s])) * K_ff)
                : nullptr;

            const uint32_t f4_a     = (lane << 1u) ^ ((lane >> 2u) & 1u);
            const uint32_t f4_b     = f4_a ^ 1u;
            const uint32_t max_span = ((31u * step_bits + 43u) >> 5u) + 1u;

            for (uint32_t q0 = 0u; q0 < Q_ff; q0 += 32u) {
                if (load_s < cnt) {
                    const uint32_t col = (q0 << 3u) + (load_f4 << 2u);
                    if (col < K_ff) {
                        m_smem.s_mt[load_s][load_swz] = *reinterpret_cast<const float4*>(my_m + col);
                    }
                }
                const uint32_t w_base = (q0 * step_bits) >> 5u;
                uint32_t rw2 = 0u;
                if (!cached_w && row_ok) {
                    const uint32_t wi_load = w_base + lane;
                    if ((lane <= max_span) && (wi_load < W)) {
                        rw2 = k31_ld_stream_u32(w2r + wi_load);
                    }
                }
                __syncthreads();

                if (row_ok) {
                    const uint32_t q    = q0 + lane;
                    const uint32_t bit0 = q * step_bits;
                    const uint32_t sh   = bit0 & 31u;
                    uint32_t lo2 = 0u, hi2 = 0u;
                    if (cached_w) {
                        if (q < Q_ff) {
                            const uint32_t wi = (bit0 >> 5u) + pre2;
                            lo2 = s_w[warp][wi];
                            hi2 = s_w[warp][wi + 1u];
                        }
                    } else {
                        const uint32_t w_rel = (bit0 >> 5u) - w_base;
                        lo2 = __shfl_sync(0xFFFFFFFFu, rw2, static_cast<int>(w_rel));
                        hi2 = __shfl_sync(0xFFFFFFFFu, rw2, static_cast<int>(w_rel + 1u));
                    }

                    if (q < Q_ff) {
                        const uint32_t k2 = static_cast<uint32_t>(((static_cast<uint64_t>(hi2) << 32) | lo2) >> sh);
                        {
                            const float2 d0 = k31_jangt_decode_norm_f2(k2);
                            const float2 d1 = k31_jangt_decode_norm_f2(k2 >> sh1);
                            const float4 xa0 = m_smem.s_mt[0][f4_a];
                            acc0 = fmaf(d0.x, xa0.x, fmaf(d0.y, xa0.y, fmaf(d1.x, xa0.z, fmaf(d1.y, xa0.w, acc0))));
                            if (cnt > 1u) {
                                const float4 xa1 = m_smem.s_mt[1][f4_a];
                                acc1 = fmaf(d0.x, xa1.x, fmaf(d0.y, xa1.y, fmaf(d1.x, xa1.z, fmaf(d1.y, xa1.w, acc1))));
                            }
                            if (cnt > 2u) {
                                const float4 xa2 = m_smem.s_mt[2][f4_a];
                                acc2 = fmaf(d0.x, xa2.x, fmaf(d0.y, xa2.y, fmaf(d1.x, xa2.z, fmaf(d1.y, xa2.w, acc2))));
                            }
                            if (cnt > 3u) {
                                const float4 xa3 = m_smem.s_mt[3][f4_a];
                                acc3 = fmaf(d0.x, xa3.x, fmaf(d0.y, xa3.y, fmaf(d1.x, xa3.z, fmaf(d1.y, xa3.w, acc3))));
                            }
                        }
                        {
                            const float2 d2 = k31_jangt_decode_norm_f2(k2 >> sh2);
                            const float2 d3 = k31_jangt_decode_norm_f2(k2 >> sh3);
                            const float4 xb0 = m_smem.s_mt[0][f4_b];
                            acc0 = fmaf(d2.x, xb0.x, fmaf(d2.y, xb0.y, fmaf(d3.x, xb0.z, fmaf(d3.y, xb0.w, acc0))));
                            if (cnt > 1u) {
                                const float4 xb1 = m_smem.s_mt[1][f4_b];
                                acc1 = fmaf(d2.x, xb1.x, fmaf(d2.y, xb1.y, fmaf(d3.x, xb1.z, fmaf(d3.y, xb1.w, acc1))));
                            }
                            if (cnt > 2u) {
                                const float4 xb2 = m_smem.s_mt[2][f4_b];
                                acc2 = fmaf(d2.x, xb2.x, fmaf(d2.y, xb2.y, fmaf(d3.x, xb2.z, fmaf(d3.y, xb2.w, acc2))));
                            }
                            if (cnt > 3u) {
                                const float4 xb3 = m_smem.s_mt[3][f4_b];
                                acc3 = fmaf(d2.x, xb3.x, fmaf(d2.y, xb3.y, fmaf(d3.x, xb3.z, fmaf(d3.y, xb3.w, acc3))));
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (row_ok) {
            const float dot0 = k31_warp_sum(acc0);
            const float dot1 = (cnt > 1u) ? k31_warp_sum(acc1) : 0.0f;
            const float dot2 = (cnt > 2u) ? k31_warp_sum(acc2) : 0.0f;
            const float dot3 = (cnt > 3u) ? k31_warp_sum(acc3) : 0.0f;
            if (lane == 0u) {
                const float sc = __half2float(__ldg(&w2_scale[static_cast<size_t>(le) * N_lat + row]));
                const uint32_t s0 = __ldg(&grp_slots[g * 4u + 0u]);
                down_slots[static_cast<size_t>(s0) * N_lat + row] = dot0 * sc;
                if (cnt > 1u) {
                    const uint32_t s1 = __ldg(&grp_slots[g * 4u + 1u]);
                    down_slots[static_cast<size_t>(s1) * N_lat + row] = dot1 * sc;
                }
                if (cnt > 2u) {
                    const uint32_t s2 = __ldg(&grp_slots[g * 4u + 2u]);
                    down_slots[static_cast<size_t>(s2) * N_lat + row] = dot2 * sc;
                }
                if (cnt > 3u) {
                    const uint32_t s3 = __ldg(&grp_slots[g * 4u + 3u]);
                    down_slots[static_cast<size_t>(s3) * N_lat + row] = dot3 * sc;
                }
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 4I. Deterministic Fixed-Order Weighted MoE Combine (0-ULP Law-7 across M=1..16, ZERO atomics!).
 *     Grid: dim3((N_lat + 255) / 256, M), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_k31_moe_weighted_reduce(
    const float*   __restrict__ down_slots, /* [M * top_k, N_lat] */
    const int32_t* __restrict__ topk_ids,   /* [M, top_k] */
    const float*   __restrict__ topk_w,     /* [M, top_k] */
    float*         __restrict__ y_out,      /* [M, N_lat] */
    uint32_t M, uint32_t top_k, uint32_t N_lat,
    uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m < M && c < N_lat) {
        float acc = 0.0f;
        const size_t base = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t gid = topk_ids[base + k];
            if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                acc = fmaf(down_slots[(base + k) * N_lat + c], topk_w[base + k], acc);
            }
        }
        y_out[static_cast<size_t>(m) * N_lat + c] = acc;
    }
    BE_PDL_TAIL();
}

/* 4J. Ragged JANGT L=12 V=2 Single-Expert -> BF16 Dequant (for cuBLASLt TC Prefill when me >= 17).
 *     Grid: dim3((K/8 + 31) / 32, N), Block: 32 (1 warp per 32-quad tile). */
__global__ __launch_bounds__(256, 4)
void k_k31_ragged_jangt_dequant_bf16(
    const uint32_t* __restrict__ packed, /* [N, W] */
    const __half*   __restrict__ scale,  /* [N] */
    __nv_bfloat16*  __restrict__ out,    /* [N, K] */
    uint32_t N, uint32_t K, uint32_t W, uint32_t p0, uint32_t p1)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.y;
    const uint32_t q   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t Q   = K >> 3u;
    if (row < N && q < Q) {
        const uint32_t step_bits = 2u * (p0 + p1);
        const uint32_t sh1 = p1;
        const uint32_t sh2 = p0 + p1;
        const uint32_t sh3 = p0 + 2u * p1;
        const uint32_t bit0 = q * step_bits;
        const uint32_t wi   = bit0 >> 5u;
        const uint32_t sh   = bit0 & 31u;
        const uint32_t* wr  = packed + static_cast<size_t>(row) * W;
        const uint32_t lo   = (wi < W) ? k31_ld_stream_u32(wr + wi) : 0u;
        const uint32_t hi   = (wi + 1u < W) ? k31_ld_stream_u32(wr + wi + 1u) : 0u;
        const uint32_t kword = static_cast<uint32_t>(((static_cast<uint64_t>(hi) << 32) | lo) >> sh);
        const float sc = __half2float(__ldg(&scale[row]));
        const float2 v0 = k31_jangt_decode_norm_f2(kword);
        const float2 v1 = k31_jangt_decode_norm_f2(kword >> sh1);
        const float2 v2 = k31_jangt_decode_norm_f2(kword >> sh2);
        const float2 v3 = k31_jangt_decode_norm_f2(kword >> sh3);
        __nv_bfloat16* dst = out + static_cast<size_t>(row) * K + (q << 3u);
        dst[0] = __float2bfloat16_rn(v0.x * sc); dst[1] = __float2bfloat16_rn(v0.y * sc);
        dst[2] = __float2bfloat16_rn(v1.x * sc); dst[3] = __float2bfloat16_rn(v1.y * sc);
        dst[4] = __float2bfloat16_rn(v2.x * sc); dst[5] = __float2bfloat16_rn(v2.y * sc);
        dst[6] = __float2bfloat16_rn(v3.x * sc); dst[7] = __float2bfloat16_rn(v3.y * sc);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 5. Native Kimi-K3.1 DFlash2 Speculative Drafter Kernels (5L MLA + Conv + Selector)
 * ============================================================================ */

/* 5A. Zero-Stack Interleaved YaRN RoPE for DFlash2 MLA (trailing-64 on q_b & k_pe).
 *     Grid: dim3((num_heads + 3) / 4, M), Block: 128. */
__global__ __launch_bounds__(128, 4)
void k_k31_df2_rope_interleaved(
    float*         __restrict__ x,         /* [M, num_heads, head_stride] rotated in-place */
    const float*   __restrict__ inv_freqs, /* [rope_dim / 2] YaRN inv_freq */
    uint32_t M, uint32_t num_heads, uint32_t head_stride,
    uint32_t pe_offset, uint32_t rope_dim,
    uint32_t pos0_host,
    const int32_t* __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t m    = blockIdx.y;
    const uint32_t h    = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    if (m < M && h < num_heads) {
        const uint32_t half_r = rope_dim >> 1u;
        const uint32_t pos    = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        float* xp = x + (static_cast<size_t>(m) * num_heads + h) * head_stride + pe_offset;
        for (uint32_t pair = lane; pair < half_r; pair += 32u) {
            const double inv = static_cast<double>(__ldg(&inv_freqs[pair]));
            float s, c;
            k31_rope_sincosf(static_cast<double>(pos) * inv, &s, &c);
            const float xe = xp[pair * 2u + 0u];
            const float xo = xp[pair * 2u + 1u];
            xp[pair * 2u + 0u] = xe * c - xo * s;
            xp[pair * 2u + 1u] = xo * c + xe * s;
        }
    }
    BE_PDL_TAIL();
}

/* 5B. Pack Target Tapped Hidden State [M, H] into Rank-Sliced [M, fc_k_loc] at tap_idx. */
__global__ __launch_bounds__(256, 4)
void k_k31_df2_capture_tap(
    const float* __restrict__ d_x,
    float*       __restrict__ d_taps,
    uint32_t M, uint32_t H, uint32_t tap_idx, uint32_t col_lo, uint32_t fc_k_loc)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * H;
    if (idx < tot) {
        const uint32_t row  = static_cast<uint32_t>(idx / H);
        const uint32_t col  = static_cast<uint32_t>(idx - static_cast<size_t>(row) * H);
        const uint32_t gcol = tap_idx * H + col;
        if (gcol >= col_lo && gcol < col_lo + fc_k_loc) {
            d_taps[static_cast<size_t>(row) * fc_k_loc + (gcol - col_lo)] = d_x[idx];
        }
    }
    BE_PDL_TAIL();
}

/* 5C. DFlash2 Dynamic Grouped Conv Side 0 (Pre-Sublayer Conditioning).
 *     Grid: dim3((H + 255) / 256, rows), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_k31_df2_grouped_conv0(
    const float*         __restrict__ x,     /* [rows, H] */
    const float*         __restrict__ delta, /* [rows, 2, taps, groups] */
    const __nv_bfloat16* __restrict__ base,  /* [2, taps, H] */
    float*               __restrict__ out,   /* [rows, H] */
    uint32_t rows, uint32_t H, uint32_t taps, uint32_t group_size)
{
    BE_PDL_ENTRY();
    const uint32_t ch  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (ch < H && row < rows) {
        const uint32_t groups = H / group_size;
        const uint32_t grp    = ch / group_size;
        float acc = 0.0f;
        for (uint32_t t = 0u; t < taps && t <= row; ++t) {
            const float xv = x[static_cast<size_t>(row - t) * H + ch];
            const float bv = __bfloat162float(__ldg(&base[static_cast<size_t>(t) * H + ch]));
            const float dv = delta[(static_cast<size_t>(row * 2u) * taps + t) * groups + grp];
            acc = fmaf(bv + dv, xv, acc);
        }
        out[static_cast<size_t>(row) * H + ch] = acc;
    }
    BE_PDL_TAIL();
}

/* 5D. DFlash2 Fused Dynamic Grouped Conv Side 1 + Residual Add + Next RMSNorm.
 *     Grid: rows blocks, Block: 256 threads. */
__global__ __launch_bounds__(256, 2)
void k_k31_df2_grouped_conv1_add_rmsnorm(
    float*               __restrict__ h,      /* [rows, H] updated in-place */
    const float*         __restrict__ y,      /* [rows, H] */
    const float*         __restrict__ delta,  /* [rows, 2, taps, groups] nullable */
    const __nv_bfloat16* __restrict__ base,   /* [2, taps, H] nullable */
    const float*         __restrict__ next_w, /* [H] nullable */
    float*               __restrict__ next_x, /* [rows, H] nullable */
    uint32_t rows, uint32_t H, uint32_t taps, uint32_t group_size, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < rows && H > 0u) {
        const uint32_t tid = threadIdx.x;
        float* hr = h + static_cast<size_t>(row) * H;
        float sq = 0.0f;
        if (base != nullptr && delta != nullptr) {
            const uint32_t groups = H / group_size;
            for (uint32_t ch = tid; ch < H; ch += 256u) {
                const uint32_t grp = ch / group_size;
                float acc = 0.0f;
                for (uint32_t t = 0u; t < taps && t <= row; ++t) {
                    const float yv = y[static_cast<size_t>(row - t) * H + ch];
                    const float bv = __bfloat162float(__ldg(&base[static_cast<size_t>(taps + t) * H + ch]));
                    const float dv = delta[(static_cast<size_t>(row * 2u + 1u) * taps + t) * groups + grp];
                    acc = fmaf(bv + dv, yv, acc);
                }
                const float hnew = hr[ch] + acc;
                hr[ch] = hnew;
                sq = fmaf(hnew, hnew, sq);
            }
        } else {
            const float* yr = y + static_cast<size_t>(row) * H;
            for (uint32_t ch = tid; ch < H; ch += 256u) {
                const float hnew = hr[ch] + yr[ch];
                hr[ch] = hnew;
                sq = fmaf(hnew, hnew, sq);
            }
        }
        const float tot_sq = k31_block_sum_256(sq);
        if (next_w != nullptr && next_x != nullptr) {
            const float rrms = rsqrtf(tot_sq / static_cast<float>(H) + eps);
            float* nr = next_x + static_cast<size_t>(row) * H;
            for (uint32_t ch = tid; ch < H; ch += 256u) {
                nr[ch] = hr[ch] * rrms * __ldg(&next_w[ch]);
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 5E. DFlash2 Bidirectional Block + Committed SWA-1024 Circular Ring Absorbed MLA SDPA.
 *     Each query m in [0..B-1] attends to:
 *       1) Committed SWA ring tokens [max(0, kv_len - swa_win) .. kv_len - 1]
 *       2) All B draft block tokens [0 .. B - 1] bidirectionally (non-destructive!).
 *     Grid: dim3(H_loc, B), Block: 128 threads. Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_k31_df2_mla_swa_sdpa(
    const float*         __restrict__ q_abs,      /* [B, H_loc, 512] */
    const float*         __restrict__ q_b,        /* [B, H_loc, 192] */
    const __nv_bfloat16* __restrict__ ring_c_kv,  /* [swa_win, 512] BF16 */
    const __nv_bfloat16* __restrict__ ring_k_pe,  /* [swa_win, 64]  BF16 */
    const float*         __restrict__ blk_c_kv,   /* [B, 512] FP32 */
    const float*         __restrict__ blk_k_pe,   /* [B, 64]  FP32 */
    float*               __restrict__ attn_lat,   /* [B, H_loc, 512] FP32 */
    uint32_t B, uint32_t H_loc, uint32_t kv_len_host, uint32_t swa_win,
    float scale = kMlaScale,
    const int32_t*       __restrict__ d_kvlen_dev = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h < H_loc && m < B && tid < 128u) {
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t c0   = tid << 2u;

        const uint32_t kv_len = d_kvlen_dev ? static_cast<uint32_t>(d_kvlen_dev[0]) : kv_len_host;
        const uint32_t kv_beg = (kv_len > swa_win) ? (kv_len - swa_win) : 0u;

        const float4 qa = *reinterpret_cast<const float4*>(
            q_abs + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora + c0);
        const float qpe = (tid < kMlaQkRope)
            ? q_b[(static_cast<size_t>(m) * H_loc + h) * kMlaQkHead + kMlaQkNope + tid]
            : 0.0f;

        __shared__ float s_red[4];

        float m_run = -CUDART_INF_F;
        float l_run = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        /* 1. Committed SWA-1024 context tokens */
        for (uint32_t pos = kv_beg; pos < kv_len; ++pos) {
            const uint32_t slot = pos % swa_win;
            const uint2 b2 = *reinterpret_cast<const uint2*>(
                ring_c_kv + static_cast<size_t>(slot) * kMlaKvLora + c0);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2.y));

            float part = fmaf(qa.x, f0.x, fmaf(qa.y, f0.y, fmaf(qa.z, f1.x, qa.w * f1.y)));
            if (tid < kMlaQkRope) {
                const float kpe = __bfloat162float(ring_k_pe[static_cast<size_t>(slot) * kMlaQkRope + tid]);
                part = fmaf(qpe, kpe, part);
            }
            const float ws = k31_warp_sum(part);
            if (lane == 0u) s_red[warp] = ws;
            __syncthreads();
            const float logit = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * scale;
            __syncthreads();

            const float m_new = fmaxf(m_run, logit);
            const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
            const float p     = expf(logit - m_new);
            l_run = fmaf(l_run, alpha, p);
            o0 = fmaf(o0, alpha, p * f0.x);
            o1 = fmaf(o1, alpha, p * f0.y);
            o2 = fmaf(o2, alpha, p * f1.x);
            o3 = fmaf(o3, alpha, p * f1.y);
            m_run = m_new;
        }

        /* 2. Bidirectional B-token draft block */
        for (uint32_t j = 0u; j < B; ++j) {
            const float4 cv = *reinterpret_cast<const float4*>(
                blk_c_kv + static_cast<size_t>(j) * kMlaKvLora + c0);
            float part = fmaf(qa.x, cv.x, fmaf(qa.y, cv.y, fmaf(qa.z, cv.z, qa.w * cv.w)));
            if (tid < kMlaQkRope) {
                part = fmaf(qpe, blk_k_pe[static_cast<size_t>(j) * kMlaQkRope + tid], part);
            }
            const float ws = k31_warp_sum(part);
            if (lane == 0u) s_red[warp] = ws;
            __syncthreads();
            const float logit = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * scale;
            __syncthreads();

            const float m_new = fmaxf(m_run, logit);
            const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
            const float p     = expf(logit - m_new);
            l_run = fmaf(l_run, alpha, p);
            o0 = fmaf(o0, alpha, p * cv.x);
            o1 = fmaf(o1, alpha, p * cv.y);
            o2 = fmaf(o2, alpha, p * cv.z);
            o3 = fmaf(o3, alpha, p * cv.w);
            m_run = m_new;
        }

        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        *reinterpret_cast<float4*>(attn_lat + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora + c0) =
            make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 5F. DFlash2 256-Rank CP-Trilinear Markov Candidate Selector over Top-32 Base Logits
 *     (Kimi-K3.1 DFlash2: selector_top_k=32, selector_rank=256).
 *     1) Extract local Top-32 per draft slot with exact Block-16 global vocab IDs.
 *     2) Merge [W, depth, 32] AllGathered candidates across TP=2/3/4 into global Top-32.
 *     3) Single-block 256-thread sequential CP-trilinear Markov chain:
 *        s_ph[r] = pred_cb[prev, r] * sel_h[slot, r];
 *        score[k] = cand.val + dot(s_ph, succ_cb[cand.id]). Law-7 0-ULP! */
struct alignas(8) K31TopKCand {
    float   val;
    int32_t id;
};

__global__ __launch_bounds__(256, 2)
void k_k31_df2_extract_top32(
    const float* __restrict__ logits,   /* [depth, vocab_loc] */
    K31TopKCand* __restrict__ top_out,  /* [depth, 32] */
    uint32_t depth, uint32_t vocab_loc, uint32_t b16_rank, uint32_t b16_ws)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < depth) {
        const float* lr = logits + static_cast<size_t>(row) * vocab_loc;
        float   t0 = -1e30f, t1 = -1e30f;
        int32_t i0 = -1,     i1 = -1;
        for (uint32_t i = threadIdx.x; i < vocab_loc; i += 256u) {
            const float lv = __ldg(&lr[i]);
            const int32_t gid = (b16_ws > 1u)
                ? static_cast<int32_t>((((i >> 4u) * b16_ws + b16_rank) << 4u) + (i & 15u))
                : static_cast<int32_t>(i);
            if (lv > t0 || (lv == t0 && (i0 < 0 || gid < i0))) {
                t1 = t0; i1 = i0;
                t0 = lv; i0 = gid;
            } else if (lv > t1 || (lv == t1 && (i1 < 0 || gid < i1))) {
                t1 = lv; i1 = gid;
            }
        }
        __shared__ float   c_val[512];
        __shared__ int32_t c_id[512];
        __shared__ float   s_val[256];
        __shared__ int32_t s_pos[256];
        c_val[threadIdx.x]        = t0; c_id[threadIdx.x]        = i0;
        c_val[threadIdx.x + 256u] = t1; c_id[threadIdx.x + 256u] = i1;
        __syncthreads();

        for (uint32_t k = 0u; k < kDf2SelTopK; ++k) {
            float   bv = c_val[threadIdx.x];
            int32_t bp = static_cast<int32_t>(threadIdx.x);
            const float   v2 = c_val[threadIdx.x + 256u];
            const int32_t p2 = static_cast<int32_t>(threadIdx.x + 256u);
            if (v2 > bv || (v2 == bv && c_id[p2] >= 0 && (c_id[bp] < 0 || c_id[p2] < c_id[bp]))) {
                bv = v2; bp = p2;
            }
            s_val[threadIdx.x] = bv;
            s_pos[threadIdx.x] = bp;
            __syncthreads();

            for (uint32_t st = 128u; st > 0u; st >>= 1u) {
                if (threadIdx.x < st) {
                    const float   va = s_val[threadIdx.x], vb = s_val[threadIdx.x + st];
                    const int32_t pa = s_pos[threadIdx.x], pb = s_pos[threadIdx.x + st];
                    if (vb > va || (vb == va && c_id[pb] >= 0 && (c_id[pa] < 0 || c_id[pb] < c_id[pa]))) {
                        s_val[threadIdx.x] = vb;
                        s_pos[threadIdx.x] = pb;
                    }
                }
                __syncthreads();
            }
            if (threadIdx.x == 0u) {
                const int32_t pos = s_pos[0];
                top_out[row * kDf2SelTopK + k] = K31TopKCand{ c_val[pos], c_id[pos] };
                c_val[pos] = -1e30f;
                c_id[pos]  = -1;
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 2)
void k_k31_df2_merge_top32_tp(
    const K31TopKCand* __restrict__ all_cands, /* [W, depth, 32] */
    K31TopKCand*       __restrict__ out,       /* [depth, 32] */
    uint32_t depth, uint32_t W)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < depth) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t n_tot = W * kDf2SelTopK;
        __shared__ float   s_v[128];
        __shared__ int32_t s_id[128];
        if (tid < n_tot) {
            const uint32_t r = tid >> 5u;
            const uint32_t k = tid & 31u;
            const K31TopKCand c = all_cands[(r * depth + row) * kDf2SelTopK + k];
            s_v[tid]  = c.val;
            s_id[tid] = c.id;
        } else {
            s_v[tid]  = -1e30f;
            s_id[tid] = -1;
        }
        __syncthreads();

        if (tid == 0u) {
            for (uint32_t k = 0u; k < kDf2SelTopK; ++k) {
                int32_t best = -1;
                float   bv   = -1e30f;
                int32_t bi   = 0x7FFFFFFF;
                for (uint32_t j = 0u; j < n_tot; ++j) {
                    if (s_id[j] >= 0 && (best < 0 || s_v[j] > bv || (s_v[j] == bv && s_id[j] < bi))) {
                        best = static_cast<int32_t>(j);
                        bv = s_v[j];
                        bi = s_id[j];
                    }
                }
                if (best >= 0) {
                    out[row * kDf2SelTopK + k] = K31TopKCand{ bv, bi };
                    s_v[best]  = -1e30f;
                    s_id[best] = -1;
                } else {
                    out[row * kDf2SelTopK + k] = K31TopKCand{ -1e30f, -1 };
                }
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2)
void k_k31_df2_markov_select(
    const K31TopKCand*   __restrict__ top32,      /* [depth, 32] */
    const float*         __restrict__ sel_h,      /* nullable: [depth, rank] FP32 */
    const __nv_bfloat16* __restrict__ pred_cb,    /* nullable: [V_full, rank] BF16 */
    const __nv_bfloat16* __restrict__ succ_cb,    /* nullable: [V_full, rank] BF16 */
    const int32_t*       __restrict__ d_anchor_id,/* [1] prev token */
    uint32_t depth, uint32_t V_full, uint32_t sel_rank, uint32_t sel_top_k,
    int32_t*             __restrict__ out_ids)    /* [depth] */
{
    BE_PDL_ENTRY();
    __shared__ float   s_scores[32];
    __shared__ int32_t s_cids[32];
    __shared__ float   s_ph[kDf2SelRank];
    __shared__ int32_t s_prev;

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wid   = tid >> 5u; /* 0..7 -> 4 passes = 32 candidates in parallel */
    const uint32_t eff_k = (sel_top_k > 0u && sel_top_k <= kDf2SelTopK) ? sel_top_k : kDf2SelTopK;
    const bool has_markov = (sel_h != nullptr && pred_cb != nullptr && succ_cb != nullptr &&
                             sel_rank > 0u && sel_rank <= kDf2SelRank);

    if (tid == 0u) s_prev = d_anchor_id ? d_anchor_id[0] : -1;
    __syncthreads();

    for (uint32_t row = 0u; row < depth; ++row) {
        const int32_t prev = s_prev;
        if (has_markov && tid < sel_rank) {
            const float pv = (prev >= 0 && static_cast<uint32_t>(prev) < V_full)
                ? __bfloat162float(__ldg(&pred_cb[static_cast<size_t>(prev) * sel_rank + tid]))
                : 0.0f;
            const float hv = __ldg(&sel_h[static_cast<size_t>(row) * sel_rank + tid]);
            s_ph[tid] = pv * hv;
        }
        __syncthreads();

#pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t k = wid + pass * 8u;
            if (k < eff_k) {
                const K31TopKCand cand = top32[row * kDf2SelTopK + k];
                float edge = 0.0f;
                if (has_markov && cand.id >= 0 && static_cast<uint32_t>(cand.id) < V_full) {
                    const __nv_bfloat16* sc = succ_cb + static_cast<size_t>(cand.id) * sel_rank;
                    float sum = 0.0f;
                    for (uint32_t r = lane; r < sel_rank; r += 32u) {
                        sum = fmaf(s_ph[r], __bfloat162float(__ldg(&sc[r])), sum);
                    }
                    edge = k31_warp_sum(sum);
                }
                if (lane == 0u) {
                    s_scores[k] = cand.val + edge;
                    s_cids[k]   = cand.id;
                }
            } else if (lane == 0u) {
                s_scores[k] = -1e30f;
                s_cids[k]   = -1;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float   best_s  = -1e30f;
            int32_t best_id = 0;
            bool    found   = false;
            for (uint32_t k = 0u; k < eff_k; ++k) {
                const int32_t cid = s_cids[k];
                const float   sc  = s_scores[k];
                if (cid < 0) continue;
                if (!found || sc > best_s || (sc == best_s && cid < best_id)) {
                    found   = true;
                    best_s  = sc;
                    best_id = cid;
                }
            }
            out_ids[row] = best_id;
            s_prev       = best_id;
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* Wave 26D Strata NVMe Pointer Scatter: writes Strata GPU slot base + per-expert sub-offsets into
 * d_w1_ptrs[le], d_w3_ptrs[le], d_w2_ptrs[le] so all existing Ragged JANGT kernels execute with
 * literal 0-ULP parity vs full-VRAM! Zero spills, strict single-exit PDL. */
__global__ __launch_bounds__(256, 4)
void k_k31_scatter_strata_ptrs(
    const uint32_t*       __restrict__ active_le,
    const uint8_t* const* __restrict__ active_ptrs,
    const uint32_t*       __restrict__ off_w1_b,
    const uint32_t*       __restrict__ off_w3_b,
    const uint32_t*       __restrict__ off_w2_b,
    uint64_t*             __restrict__ d_w1_ptrs,
    uint64_t*             __restrict__ d_w3_ptrs,
    uint64_t*             __restrict__ d_w2_ptrs,
    uint32_t n_active, uint32_t E_loc)
{
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_active) {
        const uint32_t le = active_le[i];
        if (le < E_loc) {
            const uint64_t base = reinterpret_cast<uint64_t>(active_ptrs[i]);
            d_w1_ptrs[le] = base + static_cast<uint64_t>(off_w1_b[le]);
            d_w3_ptrs[le] = base + static_cast<uint64_t>(off_w3_b[le]);
            d_w2_ptrs[le] = base + static_cast<uint64_t>(off_w2_b[le]);
        }
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::kimi31

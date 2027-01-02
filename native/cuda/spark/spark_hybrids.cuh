/*
 * spark_hybrids.cuh — Self-Contained Blackwell (sm_100a/103a/120a/121a) Frontier Hybrid
 *                     Super-Megakernel Suite for DGX Spark (GB10) & Multi-Node Clusters.
 *
 * Zero stack frame, zero register spills (0 STL/LDL), zero odd-UR LDGSTS, and zero host syncs
 * inside layer loops via Programmatic Dependent Launch (`BE_PDL_ENTRY()`):
 *
 *   1. Ling-3.3 / Kimi-K3.1 Kimi Delta Attention (KDA) + DSpark Platt Gate:
 *      - Ozaki 3-pass `BF16-HiLo` (`mma.m16n8k16.bf16`, ~14-bit mantissa) chunkwise WY/UT
 *        Tensor Core prefill (`BT=64` macro-chunks / `BT=16` `g_mid`-stabilized tiles).
 *      - 1-launch 64 KiB SMEM-resident `[128, 128]` FP32 SSM recurrent decode & multi-token
 *        (`M=1..16`) zero-journal verify mega-fusing `Conv1d(k=4, SiLU) + L2Norm + KDA +
 *        FusedRMSNormGated(sigmoid)` (`0-ULP` `M=1 == M=8`).
 *      - 1-launch mega-fused `DSpark` VanillaMarkov rank-256 residual logit boost + Top-1/Top-2
 *        margin extraction + learned ConfidenceHead + Platt confidence gate `sigmoid(a*margin+b)`.
 *
 *   2. Hy4.1 Super-iHC + DSA + SWA-512 + LatentMoE + DFly2.1 + Engram:
 *      - 1-launch atomic last-CTA `M=1` & 2-kernel ping-pong `Super-iHC` (4-stream hyper-connection
 *        `Post + Pre + Collapse + RMSNorm`, `0-ULP` M-invariant).
 *      - `DSA` (`4:1` softmax-gated IndexPool + intra-group APE + RMSNorm + zero-stack RoPE +
 *        head-weighted ReLU-MQA scorer + Top-K expand) & `SWA-512` absorbed FlashMLA with
 *        learnable attention sinks (`learnable_sink_param`).
 *      - `LatentMoE` (`512E` Top-16, `latent=1536`, ClampedSwiGLU `10.0`): 1-launch multi-CTA
 *        fused `Router GEMV + Sigmoid+Bias Top-16 + SharedGate`, fused `Gate+Up+ClampedSwiGLU`,
 *        and fused `Down + Top-16 Combine + Residual` in both `NVFP4` and `JANGH2` (`H32`).
 *      - `DFly2.1` zero-KV drafter (`CatNorms + MTP fuse012` & `Confidence + Platt gate`).
 *      - `Hy4.1 Engram` Barrett `FastModPrime` 16-head bigram/trigram hasher + 1-launch mega-fused
 *        `Per-Head RMSNorm + Signed-Sqrt Gate + 4-Stream iHC Residual Add`.
 *
 *   3. Peak-Roofline Block-Scaled NVFP4 (`m16n8k64`), JANGT (`H128` 12-bit Trellis `v2_halfbits`),
 *      JANGHT (`H32/H128`), & GLM-5.4 DFlash2:
 *      - Vectorized BF16 -> NVFP4 (`E2M1 + UE4M3 g16`) dynamic quantizer + 8-warp `64x128x64`
 *        Blackwell `mma_nvfp4_m16n8k64_sf` Tensor Core GEMM & streaming `L1::no_allocate` W4A16.
 *      - `JANGT` (`bits_x2 = 2..6` -> `1.0..3.0 bpw`, `H128` FWHT + 12-bit trellis + `su/cs` +
 *        FP16 outliers) streaming decode & on-the-fly `mma_mxfp8_m16n8k32_sf` Tensor Core prefill.
 *      - `GLM-5.4 DFlash2` grouped dynamic conv (`taps=2, g=16`) + fused post-conv + Residual +
 *        RMSNorm + 256-rank Markov predecessor/successor selector + Platt margin gate.
 *
 *   4. 27L Native Vision (`ViT`) + `2x2` Spatial Merger + `3D M-RoPE [12, 10, 10]`:
 *      - Zero-sync 27-layer bidirectional ViT (`hidden=1152, 16H x 72D, inter=4304`) with
 *        mega-fused `LayerNorm`, Tensor Core `QKV + bias (+ optional 2D axial RoPE)`, Tensor Core
 *        FlashAttention (`head_dim=72` padded to `80` for `mma.m16n8k16.bf16`), fused `FC1+GELU`,
 *        fused `FC2+bias+Residual`, `2x2` spatial merger (`4608 -> 3072 + image_newline`), and
 *        exact `3D M-RoPE [12, 10, 10]` (`temporal, height, width` section rotation).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "be_quant_math.cuh"

namespace bloodengine::spark::hybrids {

using namespace bloodengine::cuda_math;

/* =========================================================================================
 * Common Zero-Spill / Zero-LUT / Zero-Stack Primitives
 * ========================================================================================= */

/* Pure bitwise IEEE-754 E2M1 -> FP32 (0 LUT, 0 branches, 0 local memory across host & all GPUs) */
__host__ __device__ __forceinline__ float e2m1_nib_to_f32_exact(uint32_t nib) {
    const uint32_t q   = nib & 0x0Fu;
    const uint32_t sgn = (q & 8u) << 28u;
    const uint32_t mag = q & 7u;
    const uint32_t e   = mag >> 1u;
    const uint32_t m   = mag & 1u;
    uint32_t bits = 0u;
    if (mag == 0u) {
        bits = sgn;
    } else if (e == 0u) {
        bits = sgn | 0x3F000000u; /* +/- 0.5f */
    } else {
        bits = sgn | ((126u + e) << 23u) | (m << 22u);
    }
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

/* Fast hardware UE4M3 (nonnegative E4M3FN, 0..448) encode/decode */
__device__ __forceinline__ uint8_t f32_to_ue4m3_fast(float v) {
    return f32_to_fp8_e4m3(fminf(fmaxf(v, 0.0f), 448.0f));
}

__device__ __forceinline__ float ue4m3_to_f32_fast(uint8_t raw) {
    return fp8_e4m3_to_f32(raw & 0x7Fu);
}

__host__ inline float host_ue4m3_to_f32(uint8_t raw) {
    const uint32_t b   = raw & 0x7Fu;
    const uint32_t exp = (b >> 3u) & 15u;
    const uint32_t man = b & 7u;
    if (exp == 0u) return (static_cast<float>(man) * 0.125f) * 0.015625f;
    if (exp == 15u && man == 7u) return 0.0f;
    return ldexpf(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
}

__device__ __forceinline__ uint32_t atom_acq_rel_gpu_inc(uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                 : "=r"(old) : "l"(ptr) : "memory");
    return old;
#else
    return atomicAdd(ptr, 1u);
#endif
}

__device__ __forceinline__ float sigmoid_fast(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + __expf(-x));
    const float e = __expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float silu_fast(float x) {
    return x * sigmoid_fast(x);
}

/* Hy4.1 Clamped SwiGLU: clamp gate <= limit, up in [-limit, limit], then silu(g) * u */
__device__ __forceinline__ float hy41_clamped_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g * sigmoid_f32(g)) * u;
}

/* Ling-3.3 / BailingMoeV3 Clamped SwiGLU: s = silu(g), then min(s, limit) * clamp(u, -limit, limit) */
__device__ __forceinline__ float ling33_clamped_swiglu(float g, float u, float limit) {
    float s = g * sigmoid_f32(g);
    if (limit > 0.0f) {
        s = fminf(s, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return s * u;
}

__device__ __forceinline__ void warp_argmax_pair(float& val, int32_t& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ void warp_top2_margin(
    float& v1, int32_t& i1, float& v2, int32_t& i2)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        const float   ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        const int32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
            if (v1 > ov2 || (v1 == ov2 && i1 < oi2)) {
                v2 = v1; i2 = i1;
            } else {
                v2 = ov2; i2 = oi2;
            }
            v1 = ov1; i1 = oi1;
        } else if (oi1 != i1 && (ov1 > v2 || (ov1 == v2 && oi1 < i2))) {
            v2 = ov1; i2 = oi1;
        } else if (oi2 != i1 && (ov2 > v2 || (ov2 == v2 && oi2 < i2))) {
            v2 = ov2; i2 = oi2;
        }
    }
}

/* =========================================================================================
 * SUITE 1: Ling-3.3 / Kimi-K3.1 Ozaki 3-Pass BF16-HiLo KDA + DSpark Platt Gate
 * ========================================================================================= */

static constexpr int   kKdaHeadDim    = 128;
static constexpr int   kKdaSubChunkBT = 16;  /* 4x16 = BT=64 macro-chunk; |g - g_mid| <= 40 safe */
static constexpr int   kKdaMacroBT    = 64;
static constexpr float kKdaDecayBound = -5.0f;
static constexpr float kInvSqrt128F   = 0.08838834764831845f;

/* Ozaki BF16 Hi+Lo split: ~14-bit mantissa precision via 3 BF16 Tensor Core MMAs */
__device__ __forceinline__ void ozaki_split_bf16_hilo(float v0, float v1, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat162 h  = __floats2bfloat162_rn(v0, v1);
    const float2         hf = __bfloat1622float2(h);
    const __nv_bfloat162 l  = __floats2bfloat162_rn(v0 - hf.x, v1 - hf.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

__device__ __forceinline__ void ozaki_mma_m16n8k16_bf16_3pass(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t ah0, uint32_t al0, uint32_t ah1, uint32_t al1,
    uint32_t ah2, uint32_t al2, uint32_t ah3, uint32_t al3,
    uint32_t bh0, uint32_t bl0, uint32_t bh1, uint32_t bl1)
{
    mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
    mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
    mma_m16n8k16_bf16(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
}

/* 1-Launch PDL Super-Megakernel for M = 1..16 Decode & Speculative Verify:
 *   Fuses Conv1d(k=4, SiLU) + L2 Q/K Norm + safe_gate decay + 64 KiB SMEM [128,128] FP32
 *   SSM recurrence + FusedRMSNormGated(sigmoid) + optional Zero-Journal state commit! */
__global__ __launch_bounds__(256, 2) void k_hybrid_kda_step_smem_megakernel(
    const __nv_bfloat16* __restrict__ qkvfgb,    /* [M, 5*dim_loc + h_loc] */
    const __nv_bfloat16* __restrict__ q_conv_w,  /* [dim_loc, 4] */
    const __nv_bfloat16* __restrict__ k_conv_w,  /* [dim_loc, 4] */
    const __nv_bfloat16* __restrict__ v_conv_w,  /* [dim_loc, 4] */
    const float*         __restrict__ a_log,     /* [h_loc] */
    const float*         __restrict__ dt_bias,   /* [dim_loc] */
    const __nv_bfloat16* __restrict__ o_norm_w,  /* [128] */
    __nv_bfloat16*       __restrict__ conv_q,    /* [dim_loc, 3] */
    __nv_bfloat16*       __restrict__ conv_k,    /* [dim_loc, 3] */
    __nv_bfloat16*       __restrict__ conv_v,    /* [dim_loc, 3] */
    float*               __restrict__ ssm_state, /* [h_loc, 128, 128] */
    __nv_bfloat16*       __restrict__ j_conv_q,  /* nullable zero-journal verify output */
    __nv_bfloat16*       __restrict__ j_conv_k,
    __nv_bfloat16*       __restrict__ j_conv_v,
    float*               __restrict__ j_ssm,
    __nv_bfloat16*       __restrict__ out_bf16,  /* [M, dim_loc] */
    int M, int h_loc, float rms_eps)
{
    BE_PDL_ENTRY();
    extern __shared__ float s_S[]; /* 128 * 128 FP32 = 64 KiB */
    __shared__ float s_q[kKdaHeadDim];
    __shared__ float s_k[kKdaHeadDim];
    __shared__ float s_v[kKdaHeadDim];
    __shared__ float s_g[kKdaHeadDim];
    __shared__ float s_dec[kKdaHeadDim];
    __shared__ float s_pred_hi[kKdaHeadDim];
    __shared__ float s_y_hi[kKdaHeadDim];
    __shared__ float s_wsum[2][4];
    __shared__ float s_beta;

    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int half = tid >> 7;
    const int d    = tid & 127;
    const int warp = d >> 5;
    const int lane = d & 31;
    if (h >= h_loc) return;

    const int dim_loc = h_loc * kKdaHeadDim;
    const int stride  = 5 * dim_loc + h_loc;
    const int ch      = h * kKdaHeadDim + d;
    const int j0      = half * 64;
    const int j1      = j0 + 64;

    float rate = 0.0f, dtb = 0.0f, onw = 0.0f;
    float qw0 = 0.0f, qw1 = 0.0f, qw2 = 0.0f, qw3 = 0.0f;
    float kw0 = 0.0f, kw1 = 0.0f, kw2 = 0.0f, kw3 = 0.0f;
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float cq0 = 0.0f, cq1 = 0.0f, cq2 = 0.0f;
    float ck0 = 0.0f, ck1 = 0.0f, ck2 = 0.0f;
    float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f;

    if (half == 0) {
        rate = expf(a_log[h]);
        dtb  = dt_bias[ch];
        onw  = bf16_to_f32_exact(o_norm_w[d]);

        const __nv_bfloat16* qw = q_conv_w + static_cast<size_t>(ch) * 4ULL;
        const __nv_bfloat16* kw = k_conv_w + static_cast<size_t>(ch) * 4ULL;
        const __nv_bfloat16* vw = v_conv_w + static_cast<size_t>(ch) * 4ULL;
        qw0 = bf16_to_f32_exact(qw[0]); qw1 = bf16_to_f32_exact(qw[1]);
        qw2 = bf16_to_f32_exact(qw[2]); qw3 = bf16_to_f32_exact(qw[3]);
        kw0 = bf16_to_f32_exact(kw[0]); kw1 = bf16_to_f32_exact(kw[1]);
        kw2 = bf16_to_f32_exact(kw[2]); kw3 = bf16_to_f32_exact(kw[3]);
        vw0 = bf16_to_f32_exact(vw[0]); vw1 = bf16_to_f32_exact(vw[1]);
        vw2 = bf16_to_f32_exact(vw[2]); vw3 = bf16_to_f32_exact(vw[3]);

        cq0 = bf16_to_f32_exact(conv_q[ch * 3 + 0]);
        cq1 = bf16_to_f32_exact(conv_q[ch * 3 + 1]);
        cq2 = bf16_to_f32_exact(conv_q[ch * 3 + 2]);
        ck0 = bf16_to_f32_exact(conv_k[ch * 3 + 0]);
        ck1 = bf16_to_f32_exact(conv_k[ch * 3 + 1]);
        ck2 = bf16_to_f32_exact(conv_k[ch * 3 + 2]);
        cv0 = bf16_to_f32_exact(conv_v[ch * 3 + 0]);
        cv1 = bf16_to_f32_exact(conv_v[ch * 3 + 1]);
        cv2 = bf16_to_f32_exact(conv_v[ch * 3 + 2]);
    }

    float* g_S = ssm_state + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim);
    #pragma unroll 4
    for (int j = j0; j < j1; ++j) {
        s_S[j * kKdaHeadDim + d] = g_S[j * kKdaHeadDim + d];
    }
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        float q_val = 0.0f, k_val = 0.0f, f_raw = 0.0f;
        if (half == 0) {
            const __nv_bfloat16* row = qkvfgb + static_cast<size_t>(m) * stride;
            const float q_raw = bf16_to_f32_exact(row[0 * dim_loc + ch]);
            const float k_raw = bf16_to_f32_exact(row[1 * dim_loc + ch]);
            const float v_raw = bf16_to_f32_exact(row[2 * dim_loc + ch]);
            f_raw             = bf16_to_f32_exact(row[3 * dim_loc + ch]);

            q_val = silu_f32(fmaf(cq0, qw0, fmaf(cq1, qw1, fmaf(cq2, qw2, q_raw * qw3))));
            k_val = silu_f32(fmaf(ck0, kw0, fmaf(ck1, kw1, fmaf(ck2, kw2, k_raw * kw3))));
            const float v_val = silu_f32(fmaf(cv0, vw0, fmaf(cv1, vw1, fmaf(cv2, vw2, v_raw * vw3))));
            cq0 = cq1; cq1 = cq2; cq2 = q_raw;
            ck0 = ck1; ck1 = ck2; ck2 = k_raw;
            cv0 = cv1; cv1 = cv2; cv2 = v_raw;

            s_v[d] = v_val;
            s_g[d] = bf16_to_f32_exact(row[4 * dim_loc + ch]);
            if (d == 0) s_beta = sigmoid_f32(bf16_to_f32_exact(row[5 * dim_loc + h]));

            const float qw_s = warp_reduce_sum(q_val * q_val);
            const float kw_s = warp_reduce_sum(k_val * k_val);
            if (lane == 0) {
                s_wsum[0][warp] = qw_s;
                s_wsum[1][warp] = kw_s;
            }
        }
        __syncthreads();

        if (half == 0) {
            const float q_sq = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
            const float k_sq = (s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3]);
            s_q[d]   = (q_val * rsqrtf(q_sq + 1e-6f)) * kInvSqrt128F;
            s_k[d]   =  k_val * rsqrtf(k_sq + 1e-6f);
            s_dec[d] = expf(kKdaDecayBound * sigmoid_f32(rate * (f_raw + dtb)));
        }
        __syncthreads();

        float pred_p = 0.0f;
        #pragma unroll 4
        for (int j = j0; j < j1; ++j) {
            const float sj = s_S[j * kKdaHeadDim + d] * s_dec[j];
            s_S[j * kKdaHeadDim + d] = sj;
            pred_p = fmaf(s_k[j], sj, pred_p);
        }
        if (half == 1) s_pred_hi[d] = pred_p;
        __syncthreads();
        if (half == 0) {
            s_pred_hi[d] = s_beta * (s_v[d] - (pred_p + s_pred_hi[d]));
        }
        __syncthreads();

        const float b_delta = s_pred_hi[d];
        float y_p = 0.0f;
        #pragma unroll 4
        for (int j = j0; j < j1; ++j) {
            const float sj = fmaf(s_k[j], b_delta, s_S[j * kKdaHeadDim + d]);
            s_S[j * kKdaHeadDim + d] = sj;
            y_p = fmaf(s_q[j], sj, y_p);
        }
        if (half == 1) s_y_hi[d] = y_p;
        __syncthreads();

        float y_tot = 0.0f;
        if (half == 0) {
            y_tot = y_p + s_y_hi[d];
            const float yw = warp_reduce_sum(y_tot * y_tot);
            if (lane == 0) s_wsum[0][warp] = yw;
        }
        __syncthreads();
        if (half == 0 && out_bf16) {
            const float y_sq = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
            const float inv_rms = rsqrtf(y_sq * (1.0f / static_cast<float>(kKdaHeadDim)) + rms_eps);
            const float y_norm  = (y_tot * inv_rms) * onw * sigmoid_f32(s_g[d]);
            out_bf16[static_cast<size_t>(m) * dim_loc + ch] = f32_to_bf16_rn_exact(y_norm);
        }
        __syncthreads();
    }

    if (half == 0) {
        __nv_bfloat16* dst_cq = (j_ssm && j_conv_q) ? j_conv_q : conv_q;
        __nv_bfloat16* dst_ck = (j_ssm && j_conv_k) ? j_conv_k : conv_k;
        __nv_bfloat16* dst_cv = (j_ssm && j_conv_v) ? j_conv_v : conv_v;
        dst_cq[ch * 3 + 0] = f32_to_bf16_rn_exact(cq0);
        dst_cq[ch * 3 + 1] = f32_to_bf16_rn_exact(cq1);
        dst_cq[ch * 3 + 2] = f32_to_bf16_rn_exact(cq2);
        dst_ck[ch * 3 + 0] = f32_to_bf16_rn_exact(ck0);
        dst_ck[ch * 3 + 1] = f32_to_bf16_rn_exact(ck1);
        dst_ck[ch * 3 + 2] = f32_to_bf16_rn_exact(ck2);
        dst_cv[ch * 3 + 0] = f32_to_bf16_rn_exact(cv0);
        dst_cv[ch * 3 + 1] = f32_to_bf16_rn_exact(cv1);
        dst_cv[ch * 3 + 2] = f32_to_bf16_rn_exact(cv2);
    }
    float* dst_S = j_ssm ? (j_ssm + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim)) : g_S;
    #pragma unroll 4
    for (int j = j0; j < j1; ++j) {
        dst_S[j * kKdaHeadDim + d] = s_S[j * kKdaHeadDim + d];
    }
    BE_PDL_TAIL();
}

/* Chunkwise Parallel WY/UT Ozaki 3-Pass BF16-HiLo Tensor Core Prefill Stage 1:
 *   Fuses Conv1d(k=4, SiLU) + Batched 1-Barrier L2Norm + g_mid cumsum +
 *   Ozaki 3-Pass Attn[16,16] & T=(I+A)^{-1} + Ozaki 3-Pass W & U */
__global__ __launch_bounds__(128, 2) void k_hybrid_kda_wy_stage1_megakernel(
    const __nv_bfloat16* __restrict__ qkvfgb,
    const __nv_bfloat16* __restrict__ q_conv_w,
    const __nv_bfloat16* __restrict__ k_conv_w,
    const __nv_bfloat16* __restrict__ v_conv_w,
    const __nv_bfloat16* __restrict__ conv_q,
    const __nv_bfloat16* __restrict__ conv_k,
    const __nv_bfloat16* __restrict__ conv_v,
    const float*         __restrict__ a_log,
    const float*         __restrict__ dt_bias,
    float*               __restrict__ w_out,
    float*               __restrict__ u_out,
    float*               __restrict__ q_dec_out,
    float*               __restrict__ k_end_out,
    float*               __restrict__ g_last_out,
    float*               __restrict__ attn_out,
    int m_start, int m_end, int h_loc, int n_chunks)
{
    BE_PDL_ENTRY();
    const int c  = blockIdx.x;
    const int h  = blockIdx.y;
    const int d  = threadIdx.x;
    const int t0 = m_start + c * kKdaSubChunkBT;
    const int bt = min(kKdaSubChunkBT, m_end - t0);
    if (bt <= 0 || h >= h_loc) return;

    const int dim_loc = h_loc * kKdaHeadDim;
    const int stride  = 5 * dim_loc + h_loc;
    const int ch      = h * kKdaHeadDim + d;
    const int warp    = d >> 5;
    const int lane    = d & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const float rate  = expf(__ldg(&a_log[h]));
    const float dtb   = __ldg(&dt_bias[ch]);

    const __nv_bfloat16* qw = q_conv_w + static_cast<size_t>(ch) * 4ULL;
    const __nv_bfloat16* kw = k_conv_w + static_cast<size_t>(ch) * 4ULL;
    const __nv_bfloat16* vw = v_conv_w + static_cast<size_t>(ch) * 4ULL;
    const float qw0 = bf16_to_f32_exact(__ldg(&qw[0])), qw1 = bf16_to_f32_exact(__ldg(&qw[1]));
    const float qw2 = bf16_to_f32_exact(__ldg(&qw[2])), qw3 = bf16_to_f32_exact(__ldg(&qw[3]));
    const float kw0 = bf16_to_f32_exact(__ldg(&kw[0])), kw1 = bf16_to_f32_exact(__ldg(&kw[1]));
    const float kw2 = bf16_to_f32_exact(__ldg(&kw[2])), kw3 = bf16_to_f32_exact(__ldg(&kw[3]));
    const float vw0 = bf16_to_f32_exact(__ldg(&vw[0])), vw1 = bf16_to_f32_exact(__ldg(&vw[1]));
    const float vw2 = bf16_to_f32_exact(__ldg(&vw[2])), vw3 = bf16_to_f32_exact(__ldg(&vw[3]));

    auto load_hist = [&](int idx, int off_plane, const __nv_bfloat16* prev_buf) -> float {
        if (idx < 0) return bf16_to_f32_exact(__ldg(&prev_buf[ch * 3 + (idx + 3)]));
        return bf16_to_f32_exact(__ldg(&qkvfgb[static_cast<size_t>(idx) * stride + off_plane + ch]));
    };
    float cq0 = load_hist(t0 - 3, 0 * dim_loc, conv_q);
    float cq1 = load_hist(t0 - 2, 0 * dim_loc, conv_q);
    float cq2 = load_hist(t0 - 1, 0 * dim_loc, conv_q);
    float ck0 = load_hist(t0 - 3, 1 * dim_loc, conv_k);
    float ck1 = load_hist(t0 - 2, 1 * dim_loc, conv_k);
    float ck2 = load_hist(t0 - 1, 1 * dim_loc, conv_k);
    float cv0 = load_hist(t0 - 3, 2 * dim_loc, conv_v);
    float cv1 = load_hist(t0 - 2, 2 * dim_loc, conv_v);
    float cv2 = load_hist(t0 - 1, 2 * dim_loc, conv_v);

    __shared__ __align__(16) float s_qs[16][132];
    __shared__ __align__(16) float s_ks[16][132];
    __shared__ __align__(16) float s_ki[16][132];
    __shared__ __align__(16) float s_v [16][132];
    __shared__ __align__(16) float s_T[16 * 16];
    __shared__ __align__(16) float s_Tb[16][18];
    __shared__ float               s_wsum[2][16][4];
    __shared__ float               s_beta[16];

    float rq[16], rk[16], rg[16];
    float gc = 0.0f;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float qv = 0.0f, kv = 0.0f;
        if (i < bt) {
            const __nv_bfloat16* row = qkvfgb + static_cast<size_t>(t0 + i) * stride;
            const float qr = bf16_to_f32_exact(__ldg(&row[0 * dim_loc + ch]));
            const float kr = bf16_to_f32_exact(__ldg(&row[1 * dim_loc + ch]));
            const float vr = bf16_to_f32_exact(__ldg(&row[2 * dim_loc + ch]));
            const float fv = bf16_to_f32_exact(__ldg(&row[3 * dim_loc + ch]));

            qv = silu_f32(fmaf(cq0, qw0, fmaf(cq1, qw1, fmaf(cq2, qw2, qr * qw3))));
            kv = silu_f32(fmaf(ck0, kw0, fmaf(ck1, kw1, fmaf(ck2, kw2, kr * kw3))));
            const float vv = silu_f32(fmaf(cv0, vw0, fmaf(cv1, vw1, fmaf(cv2, vw2, vr * vw3))));
            cq0 = cq1; cq1 = cq2; cq2 = qr;
            ck0 = ck1; ck1 = ck2; ck2 = kr;
            cv0 = cv1; cv1 = cv2; cv2 = vr;

            s_v[i][d] = vv;
            gc += kKdaDecayBound * sigmoid_f32(rate * (fv + dtb));
            if (d == 0) s_beta[i] = sigmoid_f32(bf16_to_f32_exact(__ldg(&row[5 * dim_loc + h])));
        }
        rq[i] = qv;
        rk[i] = kv;
        rg[i] = gc;
        const float q_w = warp_reduce_sum(qv * qv);
        const float k_w = warp_reduce_sum(kv * kv);
        if (lane == 0) {
            s_wsum[0][i][warp] = q_w;
            s_wsum[1][i][warp] = k_w;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float q_sq = (s_wsum[0][i][0] + s_wsum[0][i][1]) + (s_wsum[0][i][2] + s_wsum[0][i][3]);
        const float k_sq = (s_wsum[1][i][0] + s_wsum[1][i][1]) + (s_wsum[1][i][2] + s_wsum[1][i][3]);
        rq[i] = (rq[i] * rsqrtf(q_sq + 1e-6f)) * kInvSqrt128F;
        rk[i] =  rk[i] * rsqrtf(k_sq + 1e-6f);
    }
    const float g_mid = 0.5f * gc;
    const float e_mid = expf(g_mid);
    g_last_out[(static_cast<size_t>(h) * n_chunks + c) * kKdaHeadDim + d] = e_mid * e_mid;

    const size_t base = (static_cast<size_t>(h) * n_chunks + c) * (16ULL * kKdaHeadDim);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const size_t dst = base + static_cast<size_t>(i) * kKdaHeadDim + d;
        if (i < bt) {
            const float dg = rg[i] - g_mid;
            const float ep = expf(dg);
            const float em = 1.0f / ep;
            s_qs[i][d] = rq[i] * ep;
            s_ks[i][d] = rk[i] * ep;
            s_ki[i][d] = rk[i] * em;
            const float eg = ep * e_mid;
            q_dec_out[dst] = rq[i] * eg;
            k_end_out[dst] = rk[i] * (em * e_mid);
            rq[i]          = rk[i] * eg;
        } else {
            s_qs[i][d] = 0.0f; s_ks[i][d] = 0.0f; s_ki[i][d] = 0.0f; s_v[i][d] = 0.0f;
            q_dec_out[dst] = 0.0f; k_end_out[dst] = 0.0f; rq[i] = 0.0f;
        }
    }
    __syncthreads();

    /* Ozaki 3-Pass BF16-HiLo Tensor Core Attn[16,16] and T = I - A */
    {
        const bool is_t  = (warp >= 2);
        const int  n_off = (warp & 1) * 8;
        const float (*matA)[132] = is_t ? s_ks : s_qs;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1;
            ozaki_split_bf16_hilo(matA[grp][k0 + t4 * 2],         matA[grp][k0 + t4 * 2 + 1],         ah0, al0);
            ozaki_split_bf16_hilo(matA[grp + 8][k0 + t4 * 2],     matA[grp + 8][k0 + t4 * 2 + 1],     ah1, al1);
            ozaki_split_bf16_hilo(matA[grp][k0 + t4 * 2 + 8],     matA[grp][k0 + t4 * 2 + 9],         ah2, al2);
            ozaki_split_bf16_hilo(matA[grp + 8][k0 + t4 * 2 + 8], matA[grp + 8][k0 + t4 * 2 + 9],     ah3, al3);
            ozaki_split_bf16_hilo(s_ki[n_off + grp][k0 + t4 * 2],     s_ki[n_off + grp][k0 + t4 * 2 + 1], bh0, bl0);
            ozaki_split_bf16_hilo(s_ki[n_off + grp][k0 + t4 * 2 + 8], s_ki[n_off + grp][k0 + t4 * 2 + 9], bh1, bl1);
            ozaki_mma_m16n8k16_bf16_3pass(d0, d1, d2, d3, ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1);
        }
        const int r0 = grp, r1 = grp + 8;
        const int c0 = n_off + t4 * 2, c1 = c0 + 1;
        if (!is_t) {
            float* attn_dst = attn_out + (static_cast<size_t>(h) * n_chunks + c) * 256ULL;
            attn_dst[r0 * 16 + c0] = (r0 < bt && c0 <= r0) ? d0 : 0.0f;
            attn_dst[r0 * 16 + c1] = (r0 < bt && c1 <= r0) ? d1 : 0.0f;
            attn_dst[r1 * 16 + c0] = (r1 < bt && c0 <= r1) ? d2 : 0.0f;
            attn_dst[r1 * 16 + c1] = (r1 < bt && c1 <= r1) ? d3 : 0.0f;
        } else {
            const float b_r0 = (r0 < bt) ? s_beta[r0] : 0.0f;
            const float b_r1 = (r1 < bt) ? s_beta[r1] : 0.0f;
            s_T[r0 * 16 + c0] = (r0 < bt && c0 < r0) ? (-b_r0 * d0) : ((c0 == r0) ? 1.0f : 0.0f);
            s_T[r0 * 16 + c1] = (r0 < bt && c1 < r0) ? (-b_r0 * d1) : ((c1 == r0) ? 1.0f : 0.0f);
            s_T[r1 * 16 + c0] = (r1 < bt && c0 < r1) ? (-b_r1 * d2) : ((c0 == r1) ? 1.0f : 0.0f);
            s_T[r1 * 16 + c1] = (r1 < bt && c1 < r1) ? (-b_r1 * d3) : ((c1 == r1) ? 1.0f : 0.0f);
        }
    }
    __syncthreads();

    /* Unit lower-triangular 16x16 inverse in Warp 0 */
    if (d < 16) {
        for (int i = 2; i < bt; ++i) {
            float acc = 0.0f;
            if (d < i) {
                acc = s_T[i * 16 + d];
                for (int m = d + 1; m < i; ++m) acc = fmaf(s_T[i * 16 + m], s_T[m * 16 + d], acc);
            }
            __syncwarp(0x0000FFFFu);
            if (d < i) s_T[i * 16 + d] = acc;
            __syncwarp(0x0000FFFFu);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 16; ++i) s_ks[i][d] = rq[i];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = d + k * 128;
        const int r = idx >> 4, col = idx & 15;
        s_Tb[r][col] = (r < bt && col <= r) ? (s_T[idx] * s_beta[col]) : 0.0f;
    }
    __syncthreads();

    uint32_t tah0, tal0, tah1, tal1, tah2, tal2, tah3, tal3;
    ozaki_split_bf16_hilo(s_Tb[grp][t4 * 2],         s_Tb[grp][t4 * 2 + 1],         tah0, tal0);
    ozaki_split_bf16_hilo(s_Tb[grp + 8][t4 * 2],     s_Tb[grp + 8][t4 * 2 + 1],     tah1, tal1);
    ozaki_split_bf16_hilo(s_Tb[grp][t4 * 2 + 8],     s_Tb[grp][t4 * 2 + 9],         tah2, tal2);
    ozaki_split_bf16_hilo(s_Tb[grp + 8][t4 * 2 + 8], s_Tb[grp + 8][t4 * 2 + 9],     tah3, tal3);
    const int kr0 = t4 * 2, kr1 = kr0 + 8;

    #pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int vc = warp * 32 + ti * 8 + grp;
        const int oc = warp * 32 + ti * 8 + t4 * 2;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        uint32_t kbh0, kbl0, kbh1, kbl1;
        ozaki_split_bf16_hilo(s_ks[kr0][vc], s_ks[kr0 + 1][vc], kbh0, kbl0);
        ozaki_split_bf16_hilo(s_ks[kr1][vc], s_ks[kr1 + 1][vc], kbh1, kbl1);
        ozaki_mma_m16n8k16_bf16_3pass(w0, w1, w2, w3, tah0, tal0, tah1, tal1, tah2, tal2, tah3, tal3, kbh0, kbl0, kbh1, kbl1);
        s_qs[grp][oc]         = w0;
        s_qs[grp][oc + 1]     = w1;
        s_qs[grp + 8][oc]     = w2;
        s_qs[grp + 8][oc + 1] = w3;

        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        uint32_t vbh0, vbl0, vbh1, vbl1;
        ozaki_split_bf16_hilo(s_v[kr0][vc], s_v[kr0 + 1][vc], vbh0, vbl0);
        ozaki_split_bf16_hilo(s_v[kr1][vc], s_v[kr1 + 1][vc], vbh1, vbl1);
        ozaki_mma_m16n8k16_bf16_3pass(u0, u1, u2, u3, tah0, tal0, tah1, tal1, tah2, tal2, tah3, tal3, vbh0, vbl0, vbh1, vbl1);
        s_ki[grp][oc]         = u0;
        s_ki[grp][oc + 1]     = u1;
        s_ki[grp + 8][oc]     = u2;
        s_ki[grp + 8][oc + 1] = u3;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        w_out[base + static_cast<size_t>(i) * kKdaHeadDim + d] = s_qs[i][d];
        u_out[base + static_cast<size_t>(i) * kKdaHeadDim + d] = s_ki[i][d];
    }
    BE_PDL_TAIL();
}

/* Ozaki 3-Pass BF16-HiLo Tensor Core Inter-Chunk Recurrence (4x32-col V-tiles, S[128,32] SMEM-resident!) */
__global__ __launch_bounds__(128, 2) void k_hybrid_kda_tc_recurrence(
    const float* __restrict__ w_in,
    float*       __restrict__ u_inout,
    const float* __restrict__ q_dec_in,
    const float* __restrict__ k_end_in,
    const float* __restrict__ g_last_in,
    const float* __restrict__ attn_in,
    float*       __restrict__ ssm_state,
    int n_chunks, int h_loc)
{
    BE_PDL_ENTRY();
    const int vt = blockIdx.x;
    const int h  = blockIdx.y;
    if (h >= h_loc) return;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const int v_col0 = vt * 32;
    const int w_col0 = warp * 8;
    const int lc0    = w_col0 + t4 * 2;
    const int gc0    = v_col0 + lc0;

    __shared__ __align__(16) float s_S[128][33];
    __shared__ __align__(16) float s_W[16][132];
    __shared__ __align__(16) float s_Q[16][132];
    __shared__ __align__(16) float s_vnew[16][33];
    __shared__ __align__(16) float s_attn[16][18];
    __shared__ __align__(16) float s_glast[128];

    float* g_S = ssm_state + static_cast<size_t>(h) * (kKdaHeadDim * kKdaHeadDim);
    for (int idx = tid; idx < 128 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c = idx & 31;
        s_S[r][c] = g_S[r * kKdaHeadDim + v_col0 + c];
    }
    __syncthreads();

    const size_t h_base = static_cast<size_t>(h) * n_chunks * (16ULL * kKdaHeadDim);
    for (int c = 0; c < n_chunks; ++c) {
        const size_t c_off = h_base + static_cast<size_t>(c) * (16ULL * kKdaHeadDim);
        const float4* w4 = reinterpret_cast<const float4*>(w_in + c_off);
        const float4* q4 = reinterpret_cast<const float4*>(q_dec_in + c_off);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i  = tid + k * 128;
            const int r  = i >> 5;
            const int c4 = (i & 31) << 2;
            *reinterpret_cast<float4*>(&s_W[r][c4]) = __ldg(&w4[i]);
            *reinterpret_cast<float4*>(&s_Q[r][c4]) = __ldg(&q4[i]);
        }
        const float2* a2 = reinterpret_cast<const float2*>(attn_in + (static_cast<size_t>(h) * n_chunks + c) * 256ULL);
        *reinterpret_cast<float2*>(&s_attn[tid >> 3][(tid & 7) << 1]) = __ldg(&a2[tid]);
        __syncthreads();

        float wd0 = 0.0f, wd1 = 0.0f, wd2 = 0.0f, wd3 = 0.0f;
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
        #pragma unroll 4
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t bh0, bl0, bh1, bl1;
            ozaki_split_bf16_hilo(s_S[k0 + t4 * 2][w_col0 + grp],     s_S[k0 + t4 * 2 + 1][w_col0 + grp], bh0, bl0);
            ozaki_split_bf16_hilo(s_S[k0 + t4 * 2 + 8][w_col0 + grp], s_S[k0 + t4 * 2 + 9][w_col0 + grp], bh1, bl1);
            {
                uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
                ozaki_split_bf16_hilo(s_W[grp][k0 + t4 * 2],         s_W[grp][k0 + t4 * 2 + 1],         ah0, al0);
                ozaki_split_bf16_hilo(s_W[grp + 8][k0 + t4 * 2],     s_W[grp + 8][k0 + t4 * 2 + 1],     ah1, al1);
                ozaki_split_bf16_hilo(s_W[grp][k0 + t4 * 2 + 8],     s_W[grp][k0 + t4 * 2 + 9],         ah2, al2);
                ozaki_split_bf16_hilo(s_W[grp + 8][k0 + t4 * 2 + 8], s_W[grp + 8][k0 + t4 * 2 + 9],     ah3, al3);
                ozaki_mma_m16n8k16_bf16_3pass(wd0, wd1, wd2, wd3, ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1);
            }
            {
                uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
                ozaki_split_bf16_hilo(s_Q[grp][k0 + t4 * 2],         s_Q[grp][k0 + t4 * 2 + 1],         ah0, al0);
                ozaki_split_bf16_hilo(s_Q[grp + 8][k0 + t4 * 2],     s_Q[grp + 8][k0 + t4 * 2 + 1],     ah1, al1);
                ozaki_split_bf16_hilo(s_Q[grp][k0 + t4 * 2 + 8],     s_Q[grp][k0 + t4 * 2 + 9],         ah2, al2);
                ozaki_split_bf16_hilo(s_Q[grp + 8][k0 + t4 * 2 + 8], s_Q[grp + 8][k0 + t4 * 2 + 9],     ah3, al3);
                ozaki_mma_m16n8k16_bf16_3pass(qd0, qd1, qd2, qd3, ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1);
            }
        }
        const float* u_c = u_inout + c_off;
        s_vnew[grp][lc0]         = __ldg(&u_c[grp * kKdaHeadDim + gc0])           - wd0;
        s_vnew[grp][lc0 + 1]     = __ldg(&u_c[grp * kKdaHeadDim + gc0 + 1])       - wd1;
        s_vnew[grp + 8][lc0]     = __ldg(&u_c[(grp + 8) * kKdaHeadDim + gc0])     - wd2;
        s_vnew[grp + 8][lc0 + 1] = __ldg(&u_c[(grp + 8) * kKdaHeadDim + gc0 + 1]) - wd3;
        __syncthreads();

        const float4* k4 = reinterpret_cast<const float4*>(k_end_in + c_off);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i  = tid + k * 128;
            const int r  = i >> 5;
            const int c4 = (i & 31) << 2;
            *reinterpret_cast<float4*>(&s_W[r][c4]) = __ldg(&k4[i]);
        }
        s_glast[tid] = __ldg(&g_last_in[(static_cast<size_t>(h) * n_chunks + c) * kKdaHeadDim + tid]);
        __syncthreads();

        uint32_t vbh0, vbl0, vbh1, vbl1;
        ozaki_split_bf16_hilo(s_vnew[t4 * 2][w_col0 + grp],     s_vnew[t4 * 2 + 1][w_col0 + grp], vbh0, vbl0);
        ozaki_split_bf16_hilo(s_vnew[t4 * 2 + 8][w_col0 + grp], s_vnew[t4 * 2 + 9][w_col0 + grp], vbh1, vbl1);
        {
            uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
            ozaki_split_bf16_hilo(s_attn[grp][t4 * 2],         s_attn[grp][t4 * 2 + 1],         ah0, al0);
            ozaki_split_bf16_hilo(s_attn[grp + 8][t4 * 2],     s_attn[grp + 8][t4 * 2 + 1],     ah1, al1);
            ozaki_split_bf16_hilo(s_attn[grp][t4 * 2 + 8],     s_attn[grp][t4 * 2 + 9],         ah2, al2);
            ozaki_split_bf16_hilo(s_attn[grp + 8][t4 * 2 + 8], s_attn[grp + 8][t4 * 2 + 9],     ah3, al3);
            ozaki_mma_m16n8k16_bf16_3pass(qd0, qd1, qd2, qd3, ah0, al0, ah1, al1, ah2, al2, ah3, al3, vbh0, vbl0, vbh1, vbl1);
        }
        float* o_c = u_inout + c_off;
        o_c[grp * kKdaHeadDim + gc0]           = qd0;
        o_c[grp * kKdaHeadDim + gc0 + 1]       = qd1;
        o_c[(grp + 8) * kKdaHeadDim + gc0]     = qd2;
        o_c[(grp + 8) * kKdaHeadDim + gc0 + 1] = qd3;

        #pragma unroll 4
        for (int r0 = 0; r0 < 128; r0 += 16) {
            const float gl0 = s_glast[r0 + grp];
            const float gl1 = s_glast[r0 + grp + 8];
            float s0 = s_S[r0 + grp][lc0]         * gl0;
            float s1 = s_S[r0 + grp][lc0 + 1]     * gl0;
            float s2 = s_S[r0 + grp + 8][lc0]     * gl1;
            float s3 = s_S[r0 + grp + 8][lc0 + 1] * gl1;
            uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
            ozaki_split_bf16_hilo(s_W[t4 * 2][r0 + grp],         s_W[t4 * 2 + 1][r0 + grp],         ah0, al0);
            ozaki_split_bf16_hilo(s_W[t4 * 2][r0 + grp + 8],     s_W[t4 * 2 + 1][r0 + grp + 8],     ah1, al1);
            ozaki_split_bf16_hilo(s_W[t4 * 2 + 8][r0 + grp],     s_W[t4 * 2 + 9][r0 + grp],         ah2, al2);
            ozaki_split_bf16_hilo(s_W[t4 * 2 + 8][r0 + grp + 8], s_W[t4 * 2 + 9][r0 + grp + 8],     ah3, al3);
            ozaki_mma_m16n8k16_bf16_3pass(s0, s1, s2, s3, ah0, al0, ah1, al1, ah2, al2, ah3, al3, vbh0, vbl0, vbh1, vbl1);
            s_S[r0 + grp][lc0]         = s0;
            s_S[r0 + grp][lc0 + 1]     = s1;
            s_S[r0 + grp + 8][lc0]     = s2;
            s_S[r0 + grp + 8][lc0 + 1] = s3;
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 128 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c = idx & 31;
        g_S[r * kKdaHeadDim + v_col0 + c] = s_S[r][c];
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 4) void k_hybrid_kda_gated_rmsnorm(
    const float*         __restrict__ o_raw,
    const __nv_bfloat16* __restrict__ qkvfgb,
    const __nv_bfloat16* __restrict__ o_norm_w,
    __nv_bfloat16*       __restrict__ out_bf16,
    int M, int h_loc, int m_pad, float rms_eps)
{
    BE_PDL_ENTRY();
    __shared__ float sm[4];
    const int t    = blockIdx.x;
    const int h    = blockIdx.y;
    const int d    = threadIdx.x;
    const int lane = d & 31;
    const int wid  = d >> 5;
    if (t >= M || h >= h_loc) return;

    const int dim_loc = h_loc * kKdaHeadDim;
    const int stride  = 5 * dim_loc + h_loc;
    const int ch      = h * kKdaHeadDim + d;
    const float y     = __ldg(&o_raw[(static_cast<size_t>(h) * m_pad + t) * kKdaHeadDim + d]);
    float ws = warp_reduce_sum(y * y);
    if (lane == 0) sm[wid] = ws;
    __syncthreads();
    float tot = (lane < 4) ? sm[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    __syncthreads();
    const float inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kKdaHeadDim)) + rms_eps);
    const float onw     = bf16_to_f32_exact(__ldg(&o_norm_w[d]));
    const float g_gate  = bf16_to_f32_exact(__ldg(&qkvfgb[static_cast<size_t>(t) * stride + 4 * dim_loc + ch]));
    out_bf16[static_cast<size_t>(t) * dim_loc + ch] = f32_to_bf16_rn_exact((y * inv_rms) * onw * sigmoid_f32(g_gate));
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_hybrid_kda_conv_save_tail(
    const __nv_bfloat16* __restrict__ qkvfgb,
    __nv_bfloat16*       __restrict__ conv_q,
    __nv_bfloat16*       __restrict__ conv_k,
    __nv_bfloat16*       __restrict__ conv_v,
    int M, int h_loc)
{
    BE_PDL_ENTRY();
    const int dim_loc = h_loc * kKdaHeadDim;
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= dim_loc || M <= 0) return;
    const int stride = 5 * dim_loc + h_loc;
    __nv_bfloat16 rq0 = conv_q[ch * 3 + 0], rq1 = conv_q[ch * 3 + 1], rq2 = conv_q[ch * 3 + 2];
    __nv_bfloat16 rk0 = conv_k[ch * 3 + 0], rk1 = conv_k[ch * 3 + 1], rk2 = conv_k[ch * 3 + 2];
    __nv_bfloat16 rv0 = conv_v[ch * 3 + 0], rv1 = conv_v[ch * 3 + 1], rv2 = conv_v[ch * 3 + 2];
    const int start_t = (M >= 3) ? (M - 3) : 0;
    for (int t = start_t; t < M; ++t) {
        const __nv_bfloat16* row = qkvfgb + static_cast<size_t>(t) * stride;
        rq0 = rq1; rq1 = rq2; rq2 = row[0 * dim_loc + ch];
        rk0 = rk1; rk1 = rk2; rk2 = row[1 * dim_loc + ch];
        rv0 = rv1; rv1 = rv2; rv2 = row[2 * dim_loc + ch];
    }
    conv_q[ch * 3 + 0] = rq0; conv_q[ch * 3 + 1] = rq1; conv_q[ch * 3 + 2] = rq2;
    conv_k[ch * 3 + 0] = rk0; conv_k[ch * 3 + 1] = rk1; conv_k[ch * 3 + 2] = rk2;
    conv_v[ch * 3 + 0] = rv0; conv_v[ch * 3 + 1] = rv1; conv_v[ch * 3 + 2] = rv2;
    BE_PDL_TAIL();
}

struct HybridKdaScratch {
    float* d_w      = nullptr;
    float* d_u      = nullptr;
    float* d_q_dec  = nullptr;
    float* d_k_end  = nullptr;
    float* d_g_last = nullptr;
    float* d_attn   = nullptr;
    int    stripe_m = 0;
    int    h_loc    = 0;

    bool alloc(int max_m, int heads) {
        free_all();
        /* Stripe in multiples of BT=64 (128 or 256) so all intermediates stay inside GB10's 24 MiB L2! */
        const int cap = (heads >= 64) ? 128 : 256;
        stripe_m = ((max_m < cap ? max_m : cap) + kKdaMacroBT - 1) / kKdaMacroBT * kKdaMacroBT;
        if (stripe_m < kKdaMacroBT) stripe_m = kKdaMacroBT;
        h_loc = heads;
        const int n_chunks = stripe_m / kKdaSubChunkBT;
        const size_t n_pad = static_cast<size_t>(h_loc) * stripe_m * kKdaHeadDim;
        if (cudaMalloc(&d_w,      n_pad * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_u,      n_pad * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_q_dec,  n_pad * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_k_end,  n_pad * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_g_last, static_cast<size_t>(h_loc) * n_chunks * kKdaHeadDim * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_attn,   static_cast<size_t>(h_loc) * n_chunks * 256ULL * sizeof(float)) != cudaSuccess) return false;
        return true;
    }

    void free_all() {
        if (d_attn)   { cudaFree(d_attn);   d_attn   = nullptr; }
        if (d_g_last) { cudaFree(d_g_last); d_g_last = nullptr; }
        if (d_k_end)  { cudaFree(d_k_end);  d_k_end  = nullptr; }
        if (d_q_dec)  { cudaFree(d_q_dec);  d_q_dec  = nullptr; }
        if (d_u)      { cudaFree(d_u);      d_u      = nullptr; }
        if (d_w)      { cudaFree(d_w);      d_w      = nullptr; }
    }
};

inline void ensure_hybrid_kda_smem() {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(k_hybrid_kda_step_smem_megakernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        configured = true;
    }
}

inline void launch_hybrid_kda_step(
    const __nv_bfloat16* d_qkvfgb,
    const __nv_bfloat16* d_q_conv_w,
    const __nv_bfloat16* d_k_conv_w,
    const __nv_bfloat16* d_v_conv_w,
    const float*         d_a_log,
    const float*         d_dt_bias,
    const __nv_bfloat16* d_o_norm_w,
    __nv_bfloat16*       d_conv_q,
    __nv_bfloat16*       d_conv_k,
    __nv_bfloat16*       d_conv_v,
    float*               d_ssm_state,
    __nv_bfloat16*       d_out,
    int M, int h_loc, float rms_eps, cudaStream_t stream,
    __nv_bfloat16* d_j_cq = nullptr, __nv_bfloat16* d_j_ck = nullptr,
    __nv_bfloat16* d_j_cv = nullptr, float* d_j_ssm = nullptr)
{
    if (M <= 0 || h_loc <= 0) return;
    ensure_hybrid_kda_smem();
    be_launch_pdl(stream, dim3(h_loc), dim3(256), 65536, true,
        k_hybrid_kda_step_smem_megakernel,
        d_qkvfgb, d_q_conv_w, d_k_conv_w, d_v_conv_w, d_a_log, d_dt_bias, d_o_norm_w,
        d_conv_q, d_conv_k, d_conv_v, d_ssm_state,
        d_j_cq, d_j_ck, d_j_cv, d_j_ssm, d_out, M, h_loc, rms_eps);
}

/* Chunkwise BT=64 macro-striped Ozaki 3-Pass BF16-HiLo KDA Prefill */
inline void launch_hybrid_kda_prefill_bt64(
    const __nv_bfloat16* d_qkvfgb,
    const __nv_bfloat16* d_q_conv_w,
    const __nv_bfloat16* d_k_conv_w,
    const __nv_bfloat16* d_v_conv_w,
    const float*         d_a_log,
    const float*         d_dt_bias,
    const __nv_bfloat16* d_o_norm_w,
    __nv_bfloat16*       d_conv_q,
    __nv_bfloat16*       d_conv_k,
    __nv_bfloat16*       d_conv_v,
    float*               d_ssm_state,
    __nv_bfloat16*       d_out,
    HybridKdaScratch&    sc,
    int M, int h_loc, float rms_eps, cudaStream_t stream)
{
    if (M <= 0 || h_loc <= 0) return;
    if (M <= 16) {
        launch_hybrid_kda_step(
            d_qkvfgb, d_q_conv_w, d_k_conv_w, d_v_conv_w, d_a_log, d_dt_bias, d_o_norm_w,
            d_conv_q, d_conv_k, d_conv_v, d_ssm_state, d_out, M, h_loc, rms_eps, stream);
        return;
    }
    const int dim_loc = h_loc * kKdaHeadDim;
    const int stride  = 5 * dim_loc + h_loc;
    const int m_stripe = (sc.stripe_m >= kKdaMacroBT) ? sc.stripe_m : kKdaMacroBT;
    for (int m0 = 0; m0 < M; m0 += m_stripe) {
        const int cur_m    = (M - m0 < m_stripe) ? (M - m0) : m_stripe;
        const int n_chunks = (cur_m + kKdaSubChunkBT - 1) / kKdaSubChunkBT;
        const int m_pad    = n_chunks * kKdaSubChunkBT;
        be_launch_pdl(stream, dim3(n_chunks, h_loc), dim3(128), 0, true,
            k_hybrid_kda_wy_stage1_megakernel,
            d_qkvfgb, d_q_conv_w, d_k_conv_w, d_v_conv_w, d_conv_q, d_conv_k, d_conv_v,
            d_a_log, d_dt_bias, sc.d_w, sc.d_u, sc.d_q_dec, sc.d_k_end, sc.d_g_last, sc.d_attn,
            m0, m0 + cur_m, h_loc, n_chunks);
        be_launch_pdl(stream, dim3(4, h_loc), dim3(128), 0, true,
            k_hybrid_kda_tc_recurrence,
            sc.d_w, sc.d_u, sc.d_q_dec, sc.d_k_end, sc.d_g_last, sc.d_attn,
            d_ssm_state, n_chunks, h_loc);
        be_launch_pdl(stream, dim3(cur_m, h_loc), dim3(128), 0, true,
            k_hybrid_kda_gated_rmsnorm,
            sc.d_u, d_qkvfgb + static_cast<size_t>(m0) * stride, d_o_norm_w,
            d_out + static_cast<size_t>(m0) * dim_loc, cur_m, h_loc, m_pad, rms_eps);
    }
    be_launch_pdl(stream, dim3((dim_loc + 255) / 256), dim3(256), 0, true,
        k_hybrid_kda_conv_save_tail, d_qkvfgb, d_conv_q, d_conv_k, d_conv_v, M, h_loc);
}

/* DSpark 1-Launch Mega-Fused 3-Tap Concat [M, 3*D] (taps [55, 63, 71]) */
__global__ __launch_bounds__(256, 4) void k_hybrid_dspark_concat3_bf16(
    const __nv_bfloat16* __restrict__ tap0,
    const __nv_bfloat16* __restrict__ tap1,
    const __nv_bfloat16* __restrict__ tap2,
    __nv_bfloat16*       __restrict__ dst_concat,
    int M, int hidden)
{
    BE_PDL_ENTRY();
    const int d8 = hidden >> 3;
    const int row = blockIdx.y;
    const int i   = blockIdx.x * 256 + threadIdx.x;
    if (row >= M || i >= d8) return;
    uint4* dst = reinterpret_cast<uint4*>(dst_concat) + static_cast<size_t>(row) * (3 * d8);
    dst[0 * d8 + i] = reinterpret_cast<const uint4*>(tap0)[static_cast<size_t>(row) * d8 + i];
    dst[1 * d8 + i] = reinterpret_cast<const uint4*>(tap1)[static_cast<size_t>(row) * d8 + i];
    dst[2 * d8 + i] = reinterpret_cast<const uint4*>(tap2)[static_cast<size_t>(row) * d8 + i];
    BE_PDL_TAIL();
}

/* DSpark 1-Launch Multi-CTA Split-Vocab Mega-Fused VanillaMarkov Rank-256 Residual Logit Boost +
 * Top-1/Top-2 Margin + Learned ConfidenceHead (`proj.weight [1, D + 256] + bias`) +
 * Platt Confidence Gate `sigmoid(a * margin + b)`!
 *   - Saturates all SMs via `gridDim.x` CTAs (e.g. 48 CTAs on GB10) with self-resetting atomic last-CTA merge.
 *   - Also supports `gridDim.x == 1` with `d_partial_v == nullptr`. */
__global__ __launch_bounds__(256, 2) void k_hybrid_dspark_markov_platt_megakernel(
    const float*         __restrict__ base_logits,   /* [vocab] nullable (0 if pure Markov test) */
    const __nv_bfloat16* __restrict__ markov_w1,     /* [vocab, 256] predecessor codebook */
    const __nv_bfloat16* __restrict__ markov_w2,     /* [vocab, 256] successor codebook */
    const __nv_bfloat16* __restrict__ norm_h,        /* [hidden] (e.g. 4096) nullable */
    const __nv_bfloat16* __restrict__ conf_proj_w,   /* [hidden + 256] (e.g. 4352) nullable */
    const __nv_bfloat16* __restrict__ conf_proj_b,   /* [1] nullable */
    int32_t prev_tok,
    int32_t vocab_size,
    int32_t hidden_dim,
    float   platt_a,
    float   platt_b,
    int32_t*  __restrict__ out_top1_id,
    float*    __restrict__ out_margin,
    float*    __restrict__ out_platt_prob,
    float*    __restrict__ out_head_prob,
    float*    __restrict__ d_partial_v = nullptr,    /* [gridDim.x * 2] required when gridDim.x > 1 */
    int32_t*  __restrict__ d_partial_i = nullptr,    /* [gridDim.x * 2] required when gridDim.x > 1 */
    uint32_t* __restrict__ d_done_ctr  = nullptr)    /* [1] zero-init, self-resetting when gridDim.x > 1 */
{
    BE_PDL_ENTRY();
    __shared__ float   s_prev[256];
    __shared__ float   s_v1[8], s_v2[8];
    __shared__ int32_t s_i1[8], s_i2[8];
    __shared__ float   s_conf_part[8];
    __shared__ bool    s_is_last;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t ptok = (prev_tok >= 0 && prev_tok < vocab_size) ? prev_tok : 0;
    s_prev[tid] = bf16_to_f32_exact(markov_w1[static_cast<size_t>(ptok) * 256ULL + tid]);
    __syncthreads();

    float best1_v = -FLT_MAX, best2_v = -FLT_MAX;
    int32_t best1_i = INT32_MAX, best2_i = INT32_MAX;

    /* Partition 200K+ vocabulary across all gridDim.x * 8 warps with streaming L1::no_allocate loads! */
    const int32_t v_start = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    const int32_t v_step  = static_cast<int32_t>(gridDim.x) * 8;
    for (int32_t v = v_start; v < vocab_size; v += v_step) {
        const uint4* w2_row = reinterpret_cast<const uint4*>(markov_w2 + static_cast<size_t>(v) * 256ULL);
        const uint4 q = load_u4_l1_noalloc(w2_row, static_cast<size_t>(lane));
        float wf[8];
        unpack_bf16x8_u4(q, wf);
        const int base = lane * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(wf[k], s_prev[base + k], dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            const float logit = (base_logits ? base_logits[v] : 0.0f) + dot;
            if (logit > best1_v || (logit == best1_v && v < best1_i)) {
                best2_v = best1_v; best2_i = best1_i;
                best1_v = logit;   best1_i = v;
            } else if (logit > best2_v || (logit == best2_v && v < best2_i)) {
                best2_v = logit;   best2_i = v;
            }
        }
    }

    if (lane == 0) {
        s_v1[warp] = best1_v; s_i1[warp] = best1_i;
        s_v2[warp] = best2_v; s_i2[warp] = best2_i;
    }
    __syncthreads();

    const bool multi_cta = (gridDim.x > 1u && d_partial_v && d_partial_i && d_done_ctr);
    float cta_v1 = -FLT_MAX, cta_v2 = -FLT_MAX;
    int32_t cta_i1 = INT32_MAX, cta_i2 = INT32_MAX;
    if (warp == 0) {
        cta_v1 = (lane < 8) ? s_v1[lane] : -FLT_MAX;
        cta_i1 = (lane < 8) ? s_i1[lane] : INT32_MAX;
        cta_v2 = (lane < 8) ? s_v2[lane] : -FLT_MAX;
        cta_i2 = (lane < 8) ? s_i2[lane] : INT32_MAX;
        warp_top2_margin(cta_v1, cta_i1, cta_v2, cta_i2);
        if (lane == 0) {
            if (multi_cta) {
                d_partial_v[blockIdx.x * 2u + 0u] = cta_v1;
                d_partial_v[blockIdx.x * 2u + 1u] = cta_v2;
                d_partial_i[blockIdx.x * 2u + 0u] = cta_i1;
                d_partial_i[blockIdx.x * 2u + 1u] = cta_i2;
                __threadfence();
                const uint32_t prev = atom_acq_rel_gpu_inc(d_done_ctr);
                s_is_last = (prev == (gridDim.x - 1u));
                if (s_is_last) { atomicExch(d_done_ctr, 0u); __threadfence(); }
            } else {
                s_is_last = (blockIdx.x == 0u);
            }
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    /* Elected final CTA computes ConfidenceHead dot + merges all gridDim.x Top-2 pairs! */
    float c_acc = 0.0f;
    if (conf_proj_w) {
        if (norm_h) {
            for (int d = tid; d < hidden_dim; d += 256) {
                c_acc = fmaf(bf16_to_f32_exact(norm_h[d]), bf16_to_f32_exact(conf_proj_w[d]), c_acc);
            }
        }
        c_acc = fmaf(s_prev[tid], bf16_to_f32_exact(conf_proj_w[hidden_dim + tid]), c_acc);
    }
    c_acc = warp_reduce_sum(c_acc);
    if (lane == 0) s_conf_part[warp] = c_acc;
    __syncthreads();

    if (warp == 0) {
        float v1 = cta_v1, v2 = cta_v2;
        int32_t i1 = cta_i1, i2 = cta_i2;
        if (multi_cta) {
            v1 = -FLT_MAX; v2 = -FLT_MAX;
            i1 = INT32_MAX; i2 = INT32_MAX;
            const uint32_t total_pairs = gridDim.x * 2u;
            for (uint32_t idx = static_cast<uint32_t>(lane); idx < total_pairs; idx += 32u) {
                const float   cv = __ldcg(&d_partial_v[idx]);
                const int32_t ci = __ldcg(&d_partial_i[idx]);
                if (ci >= 0 && ci < vocab_size && cv > -FLT_MAX) {
                    if (cv > v1 || (cv == v1 && ci < i1)) {
                        if (ci != i1) { v2 = v1; i2 = i1; }
                        v1 = cv; i1 = ci;
                    } else if (ci != i1 && (cv > v2 || (cv == v2 && ci < i2))) {
                        v2 = cv; i2 = ci;
                    }
                }
            }
            warp_top2_margin(v1, i1, v2, i2);
        }
        const float conf_sum = warp_reduce_sum((lane < 8) ? s_conf_part[lane] : 0.0f);
        if (lane == 0) {
            const float margin = v1 - v2;
            const float platt_p = sigmoid_f32(fmaf(platt_a, margin, platt_b));
            if (out_top1_id)    *out_top1_id    = (i1 < vocab_size) ? i1 : 0;
            if (out_margin)     *out_margin     = margin;
            if (out_platt_prob) *out_platt_prob = platt_p;
            if (out_head_prob) {
                const float b = conf_proj_b ? bf16_to_f32_exact(conf_proj_b[0]) : 0.0f;
                *out_head_prob = conf_proj_w ? sigmoid_f32(conf_sum + b) : platt_p;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Standalone Batched Platt Confidence Gate + Cumulative Survival Draft Length Selector */
__global__ __launch_bounds__(32, 4) void k_hybrid_dspark_platt_gate_batch(
    const float* __restrict__ top1_logits,
    const float* __restrict__ top2_logits,
    float*       __restrict__ out_probs,
    int32_t*     __restrict__ out_accept_len,
    int32_t K, float platt_a, float platt_b, float survival_tau)
{
    BE_PDL_ENTRY();
    const int lane = threadIdx.x;
    for (int k = lane; k < K; k += 32) {
        const float margin = top1_logits[k] - top2_logits[k];
        out_probs[k] = sigmoid_f32(fmaf(platt_a, margin, platt_b));
    }
    __threadfence_block();
    __syncwarp();
    if (lane == 0 && out_accept_len) {
        float cum = 1.0f;
        int32_t keep = 0;
        for (int k = 0; k < K; ++k) {
            cum *= out_probs[k];
            if (cum < survival_tau && k > 0) break;
            ++keep;
        }
        *out_accept_len = keep;
    }
    BE_PDL_TAIL();
}


/* =========================================================================================
 * SUITE 2: Hy4.1 Super-iHC + DSA + SWA-512 + LatentMoE + DFly2.1 + Engram
 * ========================================================================================= */

/* Super-iHC Split-K Pass 1 (M >= 1): fuses optional Post update + sq + 8 F32 gate projections */
template <bool DO_POST>
__global__ __launch_bounds__(64, 4) void k_hybrid_ihc_splitk_post_proj(
    const __nv_bfloat16* __restrict__ hc_in,     /* [M, 4 * dim] */
    const __nv_bfloat16* __restrict__ branch,    /* [M, dim] nullable when !DO_POST */
    const float*         __restrict__ old_post,  /* [M, 4] nullable when !DO_POST */
    const float*         __restrict__ hc_fn,     /* [gates, 4 * dim] F32 (gates <= 8) */
    __nv_bfloat16*       __restrict__ hc_out,    /* [M, 4 * dim] */
    float*               __restrict__ partial,   /* [M, 9, proj_blocks] */
    int M, int dim, int gates, int proj_blocks)
{
    BE_PDL_ENTRY();
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (blk >= proj_blocks || row >= M) return;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int width4 = dim; /* (4 * dim) / 4 */
    const int k4     = blk * 64 + tid;
    const bool in    = (k4 < width4);

    float xv0 = 0.0f, xv1 = 0.0f, xv2 = 0.0f, xv3 = 0.0f;
    if (in) {
        const size_t xidx4 = static_cast<size_t>(row) * width4 + k4;
        const uint2 u = reinterpret_cast<const uint2*>(hc_in)[xidx4];
        xv0 = __uint_as_float((u.x & 0xFFFFu) << 16);
        xv1 = __uint_as_float(u.x & 0xFFFF0000u);
        xv2 = __uint_as_float((u.y & 0xFFFFu) << 16);
        xv3 = __uint_as_float(u.y & 0xFFFF0000u);
        if constexpr (DO_POST) {
            const int dim4 = dim >> 2;
            const int c    = k4 / dim4;
            const int d4   = k4 - c * dim4;
            const float pg = old_post[row * 4 + c];
            const uint2 bu = reinterpret_cast<const uint2*>(branch)[static_cast<size_t>(row) * dim4 + d4];
            const float bv0 = __uint_as_float((bu.x & 0xFFFFu) << 16);
            const float bv1 = __uint_as_float(bu.x & 0xFFFF0000u);
            const float bv2 = __uint_as_float((bu.y & 0xFFFFu) << 16);
            const float bv3 = __uint_as_float(bu.y & 0xFFFF0000u);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(fmaf(pg, bv0, xv0), fmaf(pg, bv1, xv1));
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(fmaf(pg, bv2, xv2), fmaf(pg, bv3, xv3));
            const uint2 yo = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                        *reinterpret_cast<const uint32_t*>(&p1));
            reinterpret_cast<uint2*>(hc_out)[xidx4] = yo;
            xv0 = __uint_as_float((yo.x & 0xFFFFu) << 16);
            xv1 = __uint_as_float(yo.x & 0xFFFF0000u);
            xv2 = __uint_as_float((yo.y & 0xFFFFu) << 16);
            xv3 = __uint_as_float(yo.y & 0xFFFF0000u);
        }
    }

    __shared__ float sh[9][2];
    const float sq = warp_reduce_sum(fmaf(xv0, xv0, fmaf(xv1, xv1, fmaf(xv2, xv2, xv3 * xv3))));
    if (lane == 0) sh[8][warp] = sq;

    const float4* fp = reinterpret_cast<const float4*>(hc_fn);
    for (int g = 0; g < gates; ++g) {
        float dp = 0.0f;
        if (in) {
            const float4 f = __ldg(&fp[static_cast<size_t>(g) * width4 + k4]);
            dp = fmaf(xv0, f.x, fmaf(xv1, f.y, fmaf(xv2, f.z, xv3 * f.w)));
        }
        dp = warp_reduce_sum(dp);
        if (lane == 0) sh[g][warp] = dp;
    }
    __syncthreads();
    if (warp == 0 && lane < 9) {
        const float tot = (lane == 8 || lane < gates) ? (sh[lane][0] + sh[lane][1]) : 0.0f;
        partial[(static_cast<size_t>(row) * 9 + lane) * proj_blocks + blk] = tot;
    }
    BE_PDL_TAIL();
}

/* Super-iHC Split-K Pass 2: finalizes 8 gates + collapses 4 streams + exact FP32 RMSNorm */
__global__ __launch_bounds__(256, 3) void k_hybrid_ihc_finish_collapse_rmsnorm(
    const __nv_bfloat16* __restrict__ hc,
    const float*         __restrict__ partial,
    const float*         __restrict__ hc_base,   /* [8] */
    const float*         __restrict__ hc_scale,  /* [2] */
    const __nv_bfloat16* __restrict__ norm_w,    /* [dim] */
    __nv_bfloat16*       __restrict__ normed_out,/* [M, dim] */
    float*               __restrict__ post_out,  /* [M, 4] nullable */
    int M, int dim, int gates, int proj_blocks,
    float rms_eps, float gate_eps, float magnitude, float norm_eps)
{
    BE_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int width = 4 * dim;

    __shared__ float    g_sh[8];
    __shared__ float    sq_sh[8];
    __shared__ __align__(16) uint4 s_u[1024]; /* up to dim = 8192 */

    if (warp == 0) {
        float sq = 0.0f;
        const size_t pb = static_cast<size_t>(row) * 9ULL;
        for (int b = lane; b < proj_blocks; b += 32) sq += partial[(pb + 8ULL) * proj_blocks + b];
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(width) + rms_eps);
        for (int g = 0; g < gates; ++g) {
            float dot = 0.0f;
            for (int b = lane; b < proj_blocks; b += 32) dot += partial[(pb + static_cast<size_t>(g)) * proj_blocks + b];
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                const float v  = sigmoid_f32((dot * inv) * hc_scale[g >> 2] + hc_base[g]);
                const float gv = ((g >= 4) ? magnitude : 1.0f) * v + gate_eps;
                g_sh[g] = gv;
                if (g >= 4 && post_out) post_out[row * 4 + (g - 4)] = gv;
            }
        }
    }
    __syncthreads();

    const float g0 = g_sh[0], g1 = g_sh[1], g2 = g_sh[2], g3 = g_sh[3];
    const int dim8 = dim >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(hc) + static_cast<size_t>(row) * 4ULL * dim8;
    const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
    uint4* op       = reinterpret_cast<uint4*>(normed_out) + static_cast<size_t>(row) * dim8;

    float usq = 0.0f;
    for (int i = tid; i < dim8; i += 256) {
        float x0[8], x1[8], x2[8], x3[8], u[8];
        unpack_bf16x8_u4(xp[0 * dim8 + i], x0);
        unpack_bf16x8_u4(xp[1 * dim8 + i], x1);
        unpack_bf16x8_u4(xp[2 * dim8 + i], x2);
        unpack_bf16x8_u4(xp[3 * dim8 + i], x3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            u[k] = round_bf16_f32(g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k]);
            usq  = fmaf(u[k], u[k], usq);
        }
        if (dim8 <= 1024) s_u[i] = pack_bf16x8_u4(u);
    }
    usq = warp_reduce_sum(usq);
    if (lane == 0) sq_sh[warp] = usq;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_reduce_sum((lane < 8) ? sq_sh[lane] : 0.0f);
        if (lane == 0) sq_sh[0] = rsqrtf(tot / static_cast<float>(dim) + norm_eps);
    }
    __syncthreads();
    const float ninv = sq_sh[0];

    for (int i = tid; i < dim8; i += 256) {
        float uf[8], wv[8], ov[8];
        if (dim8 <= 1024) {
            unpack_bf16x8_u4(s_u[i], uf);
        } else {
            float x0[8], x1[8], x2[8], x3[8];
            unpack_bf16x8_u4(xp[0 * dim8 + i], x0);
            unpack_bf16x8_u4(xp[1 * dim8 + i], x1);
            unpack_bf16x8_u4(xp[2 * dim8 + i], x2);
            unpack_bf16x8_u4(xp[3 * dim8 + i], x3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) uf[k] = round_bf16_f32(g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k]);
        }
        unpack_bf16x8_u4(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = round_bf16_f32(uf[k] * ninv) * wv[k];
        op[i] = pack_bf16x8_u4(ov);
    }
    BE_PDL_TAIL();
}

/* 1-Launch M=1 Super-iHC Megakernel: self-resetting last-CTA atomic gate finalize + collapse + RMSNorm! */
template <bool DO_POST>
__global__ __launch_bounds__(256, 2) void k_hybrid_ihc_m1_super_megakernel(
    const __nv_bfloat16* __restrict__ hc_in,
    const __nv_bfloat16* __restrict__ branch,
    const float*         __restrict__ old_post,
    const float*         __restrict__ hc_fn,
    const float*         __restrict__ hc_base,
    const float*         __restrict__ hc_scale,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16*       __restrict__ hc_out,
    __nv_bfloat16*       __restrict__ normed_out,
    float*               __restrict__ post_out,
    float*               __restrict__ partial,   /* [9, gridDim.x] */
    uint32_t*            __restrict__ d_done_ctr,/* [1] zero-initialized, self-resetting! */
    int dim, int gates, float rms_eps, float gate_eps, float magnitude, float norm_eps)
{
    BE_PDL_ENTRY();
    const int blk   = blockIdx.x;
    const int nblks = gridDim.x;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int width4 = dim;

    __shared__ float sh_red[9][8];
    __shared__ bool  s_is_last;
    __shared__ float g_sh[8];
    __shared__ float sq_sh[8];
    __shared__ __align__(16) uint4 s_u[512]; /* dim <= 4096 fast SMEM cache (Hy4.1 dim = 3072 -> 384 u4) */

    float sq_acc = 0.0f;
    float dp_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float4* fp = reinterpret_cast<const float4*>(hc_fn);

    for (int k4 = blk * 256 + tid; k4 < width4; k4 += nblks * 256) {
        const uint2 u = reinterpret_cast<const uint2*>(hc_in)[k4];
        float xv0 = __uint_as_float((u.x & 0xFFFFu) << 16);
        float xv1 = __uint_as_float(u.x & 0xFFFF0000u);
        float xv2 = __uint_as_float((u.y & 0xFFFFu) << 16);
        float xv3 = __uint_as_float(u.y & 0xFFFF0000u);
        if constexpr (DO_POST) {
            const int dim4 = dim >> 2;
            const int c    = k4 / dim4;
            const int d4   = k4 - c * dim4;
            const float pg = old_post[c];
            const uint2 bu = reinterpret_cast<const uint2*>(branch)[d4];
            const float bv0 = __uint_as_float((bu.x & 0xFFFFu) << 16);
            const float bv1 = __uint_as_float(bu.x & 0xFFFF0000u);
            const float bv2 = __uint_as_float((bu.y & 0xFFFFu) << 16);
            const float bv3 = __uint_as_float(bu.y & 0xFFFF0000u);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(fmaf(pg, bv0, xv0), fmaf(pg, bv1, xv1));
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(fmaf(pg, bv2, xv2), fmaf(pg, bv3, xv3));
            const uint2 yo = make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                                        *reinterpret_cast<const uint32_t*>(&p1));
            reinterpret_cast<uint2*>(hc_out)[k4] = yo;
            xv0 = __uint_as_float((yo.x & 0xFFFFu) << 16);
            xv1 = __uint_as_float(yo.x & 0xFFFF0000u);
            xv2 = __uint_as_float((yo.y & 0xFFFFu) << 16);
            xv3 = __uint_as_float(yo.y & 0xFFFF0000u);
        }
        sq_acc += fmaf(xv0, xv0, fmaf(xv1, xv1, fmaf(xv2, xv2, xv3 * xv3)));
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < gates) {
                const float4 f = __ldg(&fp[static_cast<size_t>(g) * width4 + k4]);
                dp_acc[g] += fmaf(xv0, f.x, fmaf(xv1, f.y, fmaf(xv2, f.z, xv3 * f.w)));
            }
        }
    }

    if constexpr (DO_POST) {
        __threadfence();
    }

    sq_acc = warp_reduce_sum(sq_acc);
    if (lane == 0) sh_red[8][warp] = sq_acc;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const float wv = warp_reduce_sum(dp_acc[g]);
        if (lane == 0) sh_red[g][warp] = wv;
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int ch = 0; ch < 9; ++ch) {
            const float tot = warp_reduce_sum((lane < 8) ? sh_red[ch][lane] : 0.0f);
            if (lane == 0) partial[ch * nblks + blk] = tot;
        }
        if (lane == 0) {
            __threadfence();
            const uint32_t prev = atom_acq_rel_gpu_inc(d_done_ctr);
            s_is_last = (prev == static_cast<uint32_t>(nblks - 1));
            if (s_is_last) { atomicExch(d_done_ctr, 0u); __threadfence(); }
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    /* Last CTA finalizes 8 gates + collapses 4 streams + RMSNorm! */
    const __nv_bfloat16* hc_cur = DO_POST ? hc_out : hc_in;
    if (warp == 0) {
        float sq = 0.0f;
        for (int b = lane; b < nblks; b += 32) sq += __ldcg(&partial[8 * nblks + b]);
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(4 * dim) + rms_eps);
        for (int g = 0; g < gates; ++g) {
            float dot = 0.0f;
            for (int b = lane; b < nblks; b += 32) dot += __ldcg(&partial[g * nblks + b]);
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                const float v  = sigmoid_f32((dot * inv) * hc_scale[g >> 2] + hc_base[g]);
                const float gv = ((g >= 4) ? magnitude : 1.0f) * v + gate_eps;
                g_sh[g] = gv;
                if (g >= 4 && post_out) post_out[g - 4] = gv;
            }
        }
    }
    __syncthreads();

    const float g0 = g_sh[0], g1 = g_sh[1], g2 = g_sh[2], g3 = g_sh[3];
    const int dim8 = dim >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(hc_cur);
    const uint4* wp = reinterpret_cast<const uint4*>(norm_w);
    uint4* op       = reinterpret_cast<uint4*>(normed_out);

    float usq = 0.0f;
    for (int i = tid; i < dim8; i += 256) {
        float x0[8], x1[8], x2[8], x3[8], u[8];
        unpack_bf16x8_u4(__ldcg(&xp[0 * dim8 + i]), x0);
        unpack_bf16x8_u4(__ldcg(&xp[1 * dim8 + i]), x1);
        unpack_bf16x8_u4(__ldcg(&xp[2 * dim8 + i]), x2);
        unpack_bf16x8_u4(__ldcg(&xp[3 * dim8 + i]), x3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            u[k] = round_bf16_f32(g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k]);
            usq  = fmaf(u[k], u[k], usq);
        }
        if (dim8 <= 512) s_u[i] = pack_bf16x8_u4(u);
    }
    usq = warp_reduce_sum(usq);
    if (lane == 0) sq_sh[warp] = usq;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_reduce_sum((lane < 8) ? sq_sh[lane] : 0.0f);
        if (lane == 0) sq_sh[0] = rsqrtf(tot / static_cast<float>(dim) + norm_eps);
    }
    __syncthreads();
    const float ninv = sq_sh[0];

    for (int i = tid; i < dim8; i += 256) {
        float uf[8], wv[8], ov[8];
        if (dim8 <= 512) {
            unpack_bf16x8_u4(s_u[i], uf);
        } else {
            float x0[8], x1[8], x2[8], x3[8];
            unpack_bf16x8_u4(__ldcg(&xp[0 * dim8 + i]), x0);
            unpack_bf16x8_u4(__ldcg(&xp[1 * dim8 + i]), x1);
            unpack_bf16x8_u4(__ldcg(&xp[2 * dim8 + i]), x2);
            unpack_bf16x8_u4(__ldcg(&xp[3 * dim8 + i]), x3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) uf[k] = round_bf16_f32(g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k]);
        }
        unpack_bf16x8_u4(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ov[k] = round_bf16_f32(uf[k] * ninv) * wv[k];
        op[i] = pack_bf16x8_u4(ov);
    }
    BE_PDL_TAIL();
}

/* Hy4.1 DSA 4:1 Softmax-Gated IndexPool + Intra-Group APE + RMSNorm + Zero-Stack RoPE (dim=128, rope=64) */
__global__ __launch_bounds__(128, 4) void k_hybrid_dsa_index_pool_r4(
    const __nv_bfloat16* __restrict__ k_proj,      /* [num_blocks * 4, 128] (kv_proj(ckv_slice)) */
    const __nv_bfloat16* __restrict__ gate_logits, /* [num_blocks * 4, 1] or scalar gate dot per tok */
    const __nv_bfloat16* __restrict__ intra_ape,   /* [4, 128] */
    const __nv_bfloat16* __restrict__ key_norm_w,  /* [128] */
    __nv_bfloat16*       __restrict__ k_pool_out,  /* [num_blocks, 128] */
    int num_blocks, int base_block_pos, float ln_rope_theta, float norm_eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_w[4];
    __shared__ float s_sq[4];
    __shared__ float s_pooled[128];

    const int blk  = blockIdx.x;
    const int d    = threadIdx.x; /* 0..127 */
    const int lane = d & 31;
    const int warp = d >> 5;
    if (blk >= num_blocks) return;

    if (d < 4) {
        s_w[d] = gate_logits ? bf16_to_f32_exact(gate_logits[blk * 4 + d]) : 0.0f;
    }
    __syncthreads();
    if (d == 0) {
        const float mx = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
        const float e0 = expf(s_w[0] - mx), e1 = expf(s_w[1] - mx);
        const float e2 = expf(s_w[2] - mx), e3 = expf(s_w[3] - mx);
        const float inv = 1.0f / (e0 + e1 + e2 + e3);
        s_w[0] = e0 * inv; s_w[1] = e1 * inv; s_w[2] = e2 * inv; s_w[3] = e3 * inv;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float kv  = bf16_to_f32_exact(k_proj[static_cast<size_t>(blk * 4 + t) * 128ULL + d]);
        const float ape = intra_ape ? bf16_to_f32_exact(intra_ape[t * 128 + d]) : 0.0f;
        acc = fmaf(s_w[t], kv + ape, acc);
    }

    float sq = warp_reduce_sum(acc * acc);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    float tot = (lane < 4) ? s_sq[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    __syncthreads();

    const float inv_rms = rsqrtf(tot * (1.0f / 128.0f) + norm_eps);
    const float normed  = acc * inv_rms * bf16_to_f32_exact(key_norm_w[d]);
    s_pooled[d] = normed;
    __syncthreads();

    /* First 64 dims: interleaved RoPE (32 pairs); dims 64..127: unrotated */
    float out_v = normed;
    if (d < 64) {
        const int pair = d >> 1;
        const float inv_freq = expf(-static_cast<float>(2 * pair) * (1.0f / 64.0f) * ln_rope_theta);
        const float theta    = static_cast<float>((base_block_pos + blk) * 4) * inv_freq;
        float s = 0.0f, c = 1.0f;
        be_sincosf_zerostack(theta, &s, &c);
        const float x0 = s_pooled[2 * pair + 0];
        const float x1 = s_pooled[2 * pair + 1];
        out_v = ((d & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    k_pool_out[static_cast<size_t>(blk) * 128ULL + d] = f32_to_bf16_rn_exact(out_v);
    BE_PDL_TAIL();
}

/* Hy4.1 DSA Head-Weighted ReLU-MQA Block Scorer: score[q, b] = sum_h w_h * relu(Q_idx[q, h] . K_pool[b]) */
__global__ __launch_bounds__(128, 4) void k_hybrid_dsa_relu_mqa_scores(
    const __nv_bfloat16* __restrict__ q_idx,       /* [M, H_idx, 128] */
    const __nv_bfloat16* __restrict__ head_weights,/* [M, H_idx] */
    const __nv_bfloat16* __restrict__ k_pool,      /* [num_blocks, 128] */
    float*               __restrict__ out_scores,  /* [M, num_blocks] */
    int M, int h_idx, int num_blocks, int q_base_pos)
{
    BE_PDL_ENTRY();
    const int b    = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int m    = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (m >= M || b >= num_blocks) return;

    const int max_causal_blk = (q_base_pos + m) >> 2;
    if (b > max_causal_blk) {
        if (lane == 0) out_scores[static_cast<size_t>(m) * num_blocks + b] = -FLT_MAX;
        return;
    }

    const uint2* kp2 = reinterpret_cast<const uint2*>(k_pool + static_cast<size_t>(b) * 128ULL);
    const uint2 kv   = __ldg(&kp2[lane]); /* 4 BF16 per lane x 32 lanes = 128 dims! */
    const float k0 = __uint_as_float((kv.x & 0xFFFFu) << 16);
    const float k1 = __uint_as_float(kv.x & 0xFFFF0000u);
    const float k2 = __uint_as_float((kv.y & 0xFFFFu) << 16);
    const float k3 = __uint_as_float(kv.y & 0xFFFF0000u);

    float total = 0.0f;
    for (int h = 0; h < h_idx; ++h) {
        const uint2* qp2 = reinterpret_cast<const uint2*>(
            q_idx + (static_cast<size_t>(m) * h_idx + h) * 128ULL);
        const uint2 qv = __ldg(&qp2[lane]);
        float dot = 0.0f;
        dot = fmaf(__uint_as_float((qv.x & 0xFFFFu) << 16), k0, dot);
        dot = fmaf(__uint_as_float(qv.x & 0xFFFF0000u),     k1, dot);
        dot = fmaf(__uint_as_float((qv.y & 0xFFFFu) << 16), k2, dot);
        dot = fmaf(__uint_as_float(qv.y & 0xFFFF0000u),     k3, dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            const float hw = bf16_to_f32_exact(head_weights[static_cast<size_t>(m) * h_idx + h]);
            total = fmaf(hw, dot, total);
        }
    }
    if (lane == 0) out_scores[static_cast<size_t>(m) * num_blocks + b] = total;
    BE_PDL_TAIL();
}

/* Hy4.1 DSA Top-K Block Selection -> 4x Token Expansion (unbounded context length via monotonic threshold) */
__global__ __launch_bounds__(256, 2) void k_hybrid_dsa_topk_expand_r4(
    const float* __restrict__ scores,         /* [M, num_blocks] */
    int32_t*     __restrict__ out_token_ids,  /* [M, max_out_tokens] */
    int32_t*     __restrict__ out_counts,     /* [M] */
    int M, int num_blocks, int top_blocks, int max_out_tokens, int q_base_pos)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_prev_v;
    __shared__ int32_t s_prev_i;
    __shared__ int32_t s_win_b;
    __shared__ int32_t s_picked_cnt;

    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (m >= M) return;

    const int q_pos     = q_base_pos + m;
    const int tail_blk  = (q_pos >= 0) ? (q_pos >> 2) : 0;
    int avail_blk       = (tail_blk < num_blocks) ? tail_blk : num_blocks; /* blocks strictly before tail_blk */
    if (avail_blk < 0) avail_blk = 0;

    const int max_full_blks = (max_out_tokens > 0) ? (max_out_tokens >> 2) : 0;
    int want = (top_blocks < avail_blk) ? top_blocks : avail_blk;
    if (want > max_full_blks) want = max_full_blks;
    if (want < 0) want = 0;

    if (tid == 0) {
        s_prev_v = INFINITY;
        s_prev_i = -1;
        s_picked_cnt = 0;
    }
    __syncthreads();

    const float* row_sc = scores + static_cast<size_t>(m) * num_blocks;
    int32_t* dst = out_token_ids + static_cast<size_t>(m) * max_out_tokens;

    for (int sel = 0; sel < want; ++sel) {
        const float pv = s_prev_v;
        const int32_t pi = s_prev_i;
        float bv = -FLT_MAX;
        int32_t bi = -1;
        for (int b = tid; b < avail_blk; b += 256) {
            const float v = row_sc[b];
            if (v < pv || (v == pv && b > pi)) {
                if (v > bv || (v == bv && b < bi)) { bv = v; bi = b; }
            }
        }
        warp_argmax_pair(bv, bi);
        if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_idx[lane] : INT32_MAX;
            warp_argmax_pair(wv, wi);
            if (lane == 0) {
                s_win_b = wi;
                if (wi >= 0 && wi < avail_blk) {
                    s_prev_v = wv;
                    s_prev_i = wi;
                    const int base_t = wi * 4;
                    const int out_off = sel * 4;
                    if (out_off + 3 < max_out_tokens) {
                        dst[out_off + 0] = base_t + 0;
                        dst[out_off + 1] = base_t + 1;
                        dst[out_off + 2] = base_t + 2;
                        dst[out_off + 3] = base_t + 3;
                        s_picked_cnt = sel + 1;
                    }
                }
            }
        }
        __syncthreads();
        if (s_win_b < 0) break;
    }

    if (tid == 0) {
        int written = s_picked_cnt * 4;
        const int tail_start = tail_blk * 4;
        for (int t = tail_start; t <= q_pos && written < max_out_tokens; ++t) {
            dst[written++] = t;
        }
        out_counts[m] = written;
    }
    BE_PDL_TAIL();
}

/* Hy4.1 Absorbed FlashMLA (`d_ckv=512, d_kpe=64`) supporting BOTH SWA-512 & Sparse DSA + Learnable Sinks!
 *   Grid: (h_loc, M), Block: 256 threads (8 warps), deterministic warp 0..7 LSE merge -> 0-ULP M=1 == M=8! */
__global__ __launch_bounds__(256, 2) void k_hybrid_absorbed_mla_swa_sinks(
    const __nv_bfloat16* __restrict__ q_nope,     /* [M, h_loc, 512] */
    const __nv_bfloat16* __restrict__ q_pe,       /* [M, h_loc, 64] */
    const __nv_bfloat16* __restrict__ ckv_cache,  /* [kv_cap, 512] */
    const __nv_bfloat16* __restrict__ kpe_cache,  /* [kv_cap, 64] */
    const float*         __restrict__ sink_param, /* [h_loc] nullable learnable_sink_param */
    const int32_t*       __restrict__ sparse_ids, /* [M, max_sparse] nullable (NULL = SWA window) */
    const int32_t*       __restrict__ sparse_cnt, /* [M] nullable */
    __nv_bfloat16*       __restrict__ out_ckv,    /* [M, h_loc, 512] */
    int M, int h_loc, int max_sparse, int q_base_pos, int window_size, float sm_scale)
{
    BE_PDL_ENTRY();
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][64]; /* 8 warps x 64 floats/chunk -> reused across 8 chunks of 64 = 512 dims (2 KiB!) */

    const int h    = blockIdx.x;
    const int m    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   /* 0..7 */
    const int lane = tid & 31;   /* 0..31 -> owns 16 ckv dims (lane*16 .. lane*16+15) & 2 kpe dims (lane*2, lane*2+1)! */
    if (h >= h_loc || m >= M) return;

    const __nv_bfloat16* qn = q_nope + (static_cast<size_t>(m) * h_loc + h) * 512ULL;
    const __nv_bfloat16* qp = q_pe   + (static_cast<size_t>(m) * h_loc + h) * 64ULL;

    /* Load this lane's 16 q_nope dims (2 x uint4) + 2 q_pe dims into scalarized registers ONCE! */
    float qn_lo[8], qn_hi[8];
    unpack_bf16x8_u4(*reinterpret_cast<const uint4*>(qn + lane * 16),     qn_lo);
    unpack_bf16x8_u4(*reinterpret_cast<const uint4*>(qn + lane * 16 + 8), qn_hi);
    const float qp0 = bf16_to_f32_exact(qp[lane * 2 + 0]);
    const float qp1 = bf16_to_f32_exact(qp[lane * 2 + 1]);

    float acc_lo[8], acc_hi[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { acc_lo[i] = 0.0f; acc_hi[i] = 0.0f; }
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    const int q_pos = q_base_pos + m;
    const int n_keys = sparse_ids
        ? sparse_cnt[m]
        : (q_pos + 1 - ((window_size > 0 && q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0));
    const int swa_start = (window_size > 0 && q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;

    for (int ki = warp; ki < n_keys; ki += 8) {
        const int kv_t = sparse_ids ? sparse_ids[static_cast<size_t>(m) * max_sparse + ki] : (swa_start + ki);
        if (kv_t < 0 || kv_t > q_pos) continue;

        const __nv_bfloat16* cn = ckv_cache + static_cast<size_t>(kv_t) * 512ULL;
        const __nv_bfloat16* kp = kpe_cache + static_cast<size_t>(kv_t) * 64ULL;

        float cn_lo[8], cn_hi[8];
        unpack_bf16x8_u4(load_u4_l1_noalloc(reinterpret_cast<const uint4*>(cn), static_cast<size_t>(lane * 2 + 0)), cn_lo);
        unpack_bf16x8_u4(load_u4_l1_noalloc(reinterpret_cast<const uint4*>(cn), static_cast<size_t>(lane * 2 + 1)), cn_hi);

        float dot = fmaf(qp0, bf16_to_f32_exact(kp[lane * 2 + 0]),
                         qp1 * bf16_to_f32_exact(kp[lane * 2 + 1]));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qn_lo[i], cn_lo[i], dot);
            dot = fmaf(qn_hi[i], cn_hi[i], dot);
        }
        const float score = warp_reduce_sum(dot) * sm_scale;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        const float p     = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, p);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc_lo[i] = fmaf(acc_lo[i], alpha, p * cn_lo[i]);
            acc_hi[i] = fmaf(acc_hi[i], alpha, p * cn_hi[i]);
        }
        m_max = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    __syncthreads();

    /* Global max including learnable attention sink so exp(sink - g_max) <= 1.0 (zero overflow!) */
    const float sink_v = sink_param ? sink_param[h] : -FLT_MAX;
    float g_max = sink_v;
    #pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

    float denom = (sink_param && g_max > -FLT_MAX) ? expf(sink_v - g_max) : 0.0f;
    float my_ws = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float ws_w = (s_l[w] > 0.0f && s_m[w] > -FLT_MAX) ? expf(s_m[w] - g_max) : 0.0f;
        denom = fmaf(s_l[w], ws_w, denom);
        if (warp == w) my_ws = ws_w;
    }
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    __nv_bfloat16* dst = out_ckv + (static_cast<size_t>(m) * h_loc + h) * 512ULL;
    /* Merge 512 dims in 8 bank-conflict-free passes of 64 dims (2 dims/lane) in deterministic warp 0..7 order! */
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        s_acc[warp][lane * 2 + 0] = acc_lo[pass * 2 + 0] * my_ws;
        s_acc[warp][lane * 2 + 1] = acc_lo[pass * 2 + 1] * my_ws;
        __syncthreads();
        if (tid < 64) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_acc[w][tid];
            const int d_idx = (tid >> 1) * 16 + pass * 2 + (tid & 1);
            dst[d_idx] = f32_to_bf16_rn_exact(sum * inv_denom);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        s_acc[warp][lane * 2 + 0] = acc_hi[pass * 2 + 0] * my_ws;
        s_acc[warp][lane * 2 + 1] = acc_hi[pass * 2 + 1] * my_ws;
        __syncthreads();
        if (tid < 64) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_acc[w][tid];
            const int d_idx = (tid >> 1) * 16 + 8 + pass * 2 + (tid & 1);
            dst[d_idx] = f32_to_bf16_rn_exact(sum * inv_denom);
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * Hy4.1 / DeepSeek / GLM-5.4 1-Launch Multi-CTA Fused BF16 Router GEMV + SharedGate + Top-K
 *   - 4 warps/CTA = 4 experts/CTA -> E=512 experts = 128 CTAs (supports ANY arbitrary E >= 1!)
 *   - Self-resetting `atom.acq_rel.gpu` counter elects the last CTA to run exact FP32 Top-K
 *     directly over `scratch_prob[0..E-1]` with ZERO `E`-sized shared memory (no `E > 512` OOB)!
 *   - mode 1 (Hy4.1): Sigmoid(logit) -> L1 renorm across all E * route_scale (3.998) + bias -> Top-K
 *   - mode 0 (DeepSeek/GLM/Ling): Sigmoid(logit) + bias -> Top-K -> post-Top-K L1 renorm * route_scale
 * ========================================================================================= */
__global__ __launch_bounds__(128, 4) void k_hybrid_moe_router_topk_megakernel(
    const __nv_bfloat16* __restrict__ x,            /* [D] */
    const __nv_bfloat16* __restrict__ router_w,     /* [E, D] */
    const float*         __restrict__ e_bias,       /* [E] nullable */
    const __nv_bfloat16* __restrict__ shared_gate_w,/* [D] nullable */
    float*               __restrict__ scratch_prob, /* [E] */
    uint32_t*            __restrict__ d_done_ctr,   /* [1] zero-init, self-resetting */
    int32_t*             __restrict__ out_ids,      /* [top_k] */
    float*               __restrict__ out_weights,  /* [top_k] */
    float*               __restrict__ out_sh_gate,  /* [1] nullable */
    int E, int D, int top_k, int pre_bias_l1_mode, float route_scale)
{
    BE_PDL_ENTRY();
    __shared__ float   s_wval[4];
    __shared__ int32_t s_widx[4];
    __shared__ bool    s_last;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5; /* 0..3 */
    const int lane  = tid & 31;
    const int e     = blockIdx.x * 4 + warp;
    const int d8    = D >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    if (e < E) {
        const uint4* w4 = reinterpret_cast<const uint4*>(router_w + static_cast<size_t>(e) * D);
        float acc = 0.0f;
        for (int i = lane; i < d8; i += 32) {
            float xf[8], wf[8];
            unpack_bf16x8_u4(__ldg(&x4[i]), xf);
            unpack_bf16x8_u4(load_u4_l1_noalloc(w4, static_cast<size_t>(i)), wf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc = fmaf(xf[k], wf[k], acc);
        }
        const float logit = warp_reduce_sum(acc);
        if (lane == 0) scratch_prob[e] = sigmoid_f32(logit);
    }

    if (blockIdx.x == 0 && warp == 0 && shared_gate_w && out_sh_gate) {
        const uint4* sw4 = reinterpret_cast<const uint4*>(shared_gate_w);
        float sacc = 0.0f;
        for (int i = lane; i < d8; i += 32) {
            float xf[8], wf[8];
            unpack_bf16x8_u4(__ldg(&x4[i]), xf);
            unpack_bf16x8_u4(__ldg(&sw4[i]), wf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sacc = fmaf(xf[k], wf[k], sacc);
        }
        sacc = warp_reduce_sum(sacc);
        if (lane == 0) *out_sh_gate = sigmoid_f32(sacc);
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atom_acq_rel_gpu_inc(d_done_ctr);
        s_last = (prev == static_cast<uint32_t>(gridDim.x - 1u));
        if (s_last) { atomicExch(d_done_ctr, 0u); __threadfence(); }
    }
    __syncthreads();
    if (!s_last) return;

    float l1_part = 0.0f;
    for (int idx = tid; idx < E; idx += 128) {
        l1_part += __ldcg(&scratch_prob[idx]);
    }
    l1_part = warp_reduce_sum(l1_part);
    if (lane == 0) s_wval[warp] = l1_part;
    __syncthreads();

    const float tot_l1 = s_wval[0] + s_wval[1] + s_wval[2] + s_wval[3];
    __syncthreads();
    const float pre_scale = (pre_bias_l1_mode != 0) ? (route_scale / (tot_l1 + 1e-20f)) : 1.0f;

    float chosen_sum = 0.0f;
    const int k_lim = (top_k < E) ? top_k : E;
    for (int k = 0; k < k_lim; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = INT32_MAX;
        for (int idx = tid; idx < E; idx += 128) {
            const float raw_p = __ldcg(&scratch_prob[idx]);
            if (raw_p >= 0.0f) {
                const float sc = fmaf(raw_p, pre_scale, e_bias ? e_bias[idx] : 0.0f);
                if (sc > bv || (sc == bv && idx < bi)) { bv = sc; bi = idx; }
            }
        }
        warp_argmax_pair(bv, bi);
        if (lane == 0) { s_wval[warp] = bv; s_widx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 4) ? s_wval[lane] : -FLT_MAX;
            int32_t wi = (lane < 4) ? s_widx[lane] : INT32_MAX;
            warp_argmax_pair(wv, wi);
            if (lane == 0) {
                if (wi >= 0 && wi < E) {
                    const float pw = __ldcg(&scratch_prob[wi]) * pre_scale;
                    out_ids[k]     = wi;
                    out_weights[k] = pw;
                    chosen_sum    += pw;
                    __stcg(&scratch_prob[wi], -1.0f);
                    __threadfence();
                } else {
                    out_ids[k]     = 0;
                    out_weights[k] = 0.0f;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int k = k_lim; k < top_k; ++k) {
            out_ids[k] = 0;
            out_weights[k] = 0.0f;
        }
        if (pre_bias_l1_mode == 0) {
            const float post_norm = (chosen_sum > 0.0f) ? (route_scale / chosen_sum) : 0.0f;
            for (int k = 0; k < k_lim; ++k) out_weights[k] *= post_norm;
        }
    }
    BE_PDL_TAIL();
}

/* Generalized NVFP4 W4A16 Fused Gate + Up + ClampedSwiGLU Megakernel (128 threads = 4 warps = 8 rows/CTA) */
__global__ __launch_bounds__(128, 4) void k_hybrid_nvfp4_moe_gu_swiglu_megakernel(
    const __nv_bfloat16* __restrict__ x,          /* [K] */
    const int32_t*       __restrict__ route_ids,  /* [top_k] */
    const uint8_t*       __restrict__ gate_w,     /* [E, inter_loc, K/2] */
    const uint8_t*       __restrict__ gate_s,     /* [E, inter_loc, K/16] */
    const float*         __restrict__ gate_s2,    /* [E] */
    const uint8_t*       __restrict__ up_w,       /* [E, inter_loc, K/2] */
    const uint8_t*       __restrict__ up_s,       /* [E, inter_loc, K/16] */
    const float*         __restrict__ up_s2,      /* [E] */
    __nv_bfloat16*       __restrict__ mid_out,    /* [top_k, inter_loc] */
    int inter_loc, int K, int top_k, float swiglu_limit)
{
    BE_PDL_ENTRY();
    const int k_slot = blockIdx.y;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + warp;
    if (k_slot >= top_k || row >= inter_loc) return;

    const int e       = route_ids[k_slot];
    if (e < 0) {
        if (lane == 0) mid_out[static_cast<size_t>(k_slot) * inter_loc + row] = f32_to_bf16_rn_exact(0.0f);
        BE_PDL_TAIL();
        return;
    }
    const int n_grp16 = K >> 4;
    const size_t r_off = static_cast<size_t>(e) * inter_loc + row;
    const uint2*   gw = reinterpret_cast<const uint2*>(gate_w) + r_off * n_grp16;
    const uint2*   uw = reinterpret_cast<const uint2*>(up_w)   + r_off * n_grp16;
    const uint8_t* gs = gate_s + r_off * n_grp16;
    const uint8_t* us = up_s   + r_off * n_grp16;
    const uint4*   x4 = reinterpret_cast<const uint4*>(x);

    float ga = 0.0f, ua = 0.0f;
    for (int g = lane; g < n_grp16; g += 32) {
        const uint2   gwv = load_u2_l1_noalloc(gw, static_cast<size_t>(g));
        const uint2   uwv = load_u2_l1_noalloc(uw, static_cast<size_t>(g));
        const float   gsc = ue4m3_to_f32_fast(__ldg(&gs[g]));
        const float   usc = ue4m3_to_f32_fast(__ldg(&us[g]));
        float xf0[8], xf1[8];
        unpack_bf16x8_u4(__ldg(&x4[g * 2 + 0]), xf0);
        unpack_bf16x8_u4(__ldg(&x4[g * 2 + 1]), xf1);

        float dg = 0.0f, du = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dg = fmaf(e2m1_nib_to_f32_exact(gwv.x >> (j * 4)), xf0[j], dg);
            du = fmaf(e2m1_nib_to_f32_exact(uwv.x >> (j * 4)), xf0[j], du);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dg = fmaf(e2m1_nib_to_f32_exact(gwv.y >> (j * 4)), xf1[j], dg);
            du = fmaf(e2m1_nib_to_f32_exact(uwv.y >> (j * 4)), xf1[j], du);
        }
        ga = fmaf(dg, gsc, ga);
        ua = fmaf(du, usc, ua);
    }
    ga = warp_reduce_sum(ga);
    ua = warp_reduce_sum(ua);
    if (lane == 0) {
        const float g_val = ga * __ldg(&gate_s2[e]);
        const float u_val = ua * __ldg(&up_s2[e]);
        mid_out[static_cast<size_t>(k_slot) * inter_loc + row] =
            f32_to_bf16_rn_exact(hy41_clamped_swiglu(g_val, u_val, swiglu_limit));
    }
    BE_PDL_TAIL();
}

/* Generalized NVFP4 W4A16 Fused Down + Top-K Weighted Combine + Optional Residual Add (0 atomics!) */
__global__ __launch_bounds__(128, 4) void k_hybrid_nvfp4_moe_down_combine_res_megakernel(
    const __nv_bfloat16* __restrict__ mid_in,     /* [top_k, inter_loc] */
    const int32_t*       __restrict__ route_ids,  /* [top_k] */
    const float*         __restrict__ route_w,    /* [top_k] */
    const uint8_t*       __restrict__ down_w,     /* [E, out_dim, inter_loc/2] */
    const uint8_t*       __restrict__ down_s,     /* [E, out_dim, inter_loc/16] */
    const float*         __restrict__ down_s2,    /* [E] */
    const __nv_bfloat16* __restrict__ residual,   /* [out_dim] nullable */
    __nv_bfloat16*       __restrict__ out_bf16,   /* [out_dim] */
    int out_dim, int inter_loc, int top_k)
{
    BE_PDL_ENTRY();
    __shared__ float s_exp[64];
    const int row    = blockIdx.x;
    const int warp   = threadIdx.x >> 5; /* 0..3 */
    const int lane   = threadIdx.x & 31;
    if (row >= out_dim) return;

    const int n_grp16 = inter_loc >> 4;
    for (int k_slot = warp; k_slot < top_k && k_slot < 64; k_slot += 4) {
        const int e = route_ids[k_slot];
        if (e < 0) {
            if (lane == 0) s_exp[k_slot] = 0.0f;
            continue;
        }
        const size_t r_off = static_cast<size_t>(e) * out_dim + row;
        const uint2*   dw = reinterpret_cast<const uint2*>(down_w) + r_off * n_grp16;
        const uint8_t* ds = down_s + r_off * n_grp16;
        const uint4*   m4 = reinterpret_cast<const uint4*>(mid_in + static_cast<size_t>(k_slot) * inter_loc);

        float acc = 0.0f;
        for (int g = lane; g < n_grp16; g += 32) {
            const uint2 dwv = load_u2_l1_noalloc(dw, static_cast<size_t>(g));
            const float dsc = ue4m3_to_f32_fast(__ldg(&ds[g]));
            float mf0[8], mf1[8];
            unpack_bf16x8_u4(__ldg(&m4[g * 2 + 0]), mf0);
            unpack_bf16x8_u4(__ldg(&m4[g * 2 + 1]), mf1);
            float d = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(e2m1_nib_to_f32_exact(dwv.x >> (j * 4)), mf0[j], d);
            #pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(e2m1_nib_to_f32_exact(dwv.y >> (j * 4)), mf1[j], d);
            acc = fmaf(d, dsc, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            s_exp[k_slot] = acc * __ldg(&down_s2[e]) * route_w[k_slot];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        /* Deterministic fixed ascending k=0..top_k-1 sum! */
        float sum = residual ? bf16_to_f32_exact(residual[row]) : 0.0f;
        for (int k = 0; k < top_k && k < 64; ++k) sum += s_exp[k];
        out_bf16[row] = f32_to_bf16_rn_exact(sum);
    }
    BE_PDL_TAIL();
}

/* JANGH v2 (H32 OddCubicV2 2-bit/3-bit/4-bit) Fused Gate+Up+ClampedSwiGLU & Down+Combine Megakernels */
__device__ __forceinline__ float jangh_oddcubic_f32(uint32_t code, int bits) {
    if (bits == 2) {
        const float mag = (((code ^ (code >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
        return ((code & 2u) != 0u) ? mag : -mag;
    } else if (bits == 3) {
        const float u = static_cast<float>(code) - 3.5f;
        return u * fmaf(0.011599999999999997f, u * u, 0.47124999999999995f);
    } else {
        const float u = static_cast<float>(code) - 7.5f;
        return u * fmaf(0.002100000000000002f, u * u, 0.2405f);
    }
}

__global__ __launch_bounds__(128, 4) void k_hybrid_jangh2_moe_gu_swiglu_megakernel(
    const __nv_bfloat16* __restrict__ x,          /* [K] */
    const int32_t*       __restrict__ route_ids,  /* [top_k] */
    const uint32_t*      __restrict__ gate_w,     /* [E, inter_loc, words_per_row] */
    const float*         __restrict__ gate_s,     /* [E, inter_loc, K/32] */
    const uint32_t*      __restrict__ up_w,       /* [E, inter_loc, words_per_row] */
    const float*         __restrict__ up_s,       /* [E, inter_loc, K/32] */
    __nv_bfloat16*       __restrict__ mid_out,    /* [top_k, inter_loc] */
    int inter_loc, int K, int top_k, int bits, float swiglu_limit, int num_experts = 0)
{
    BE_PDL_ENTRY();
    __shared__ float s_xrot[4][32]; /* Cooperative 4xH32 rotated activation tile shared across all 4 warps */
    const int k_slot = blockIdx.y;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + warp;
    if (k_slot >= top_k) return;

    const bool valid_row = (row < inter_loc);
    const int e          = route_ids[k_slot];
    if (e < 0 || (num_experts > 0 && e >= num_experts)) {
        if (valid_row && lane == 0) {
            mid_out[static_cast<size_t>(k_slot) * inter_loc + row] = f32_to_bf16_rn_exact(0.0f);
        }
        BE_PDL_TAIL();
        return;
    }

    const int n_blk32   = K >> 5;
    const int wpr       = n_blk32 * bits; /* 32 * bits / 32 = bits uint32 words per H32 block! */
    const uint32_t mask = (1u << bits) - 1u;
    const size_t r_off  = valid_row ? (static_cast<size_t>(e) * inter_loc + row) : 0ULL;
    const uint32_t* gw  = gate_w + r_off * wpr;
    const uint32_t* uw  = up_w   + r_off * wpr;
    const float*    gs  = gate_s + r_off * n_blk32;
    const float*    us  = up_s   + r_off * n_blk32;

    float ga = 0.0f, ua = 0.0f;
    for (int blk0 = 0; blk0 < n_blk32; blk0 += 4) {
        const int load_blk = blk0 + warp;
        if (load_blk < n_blk32) {
            const int c = load_blk * 32 + lane;
            s_xrot[warp][lane] = warp_fwht32(bf16_to_f32_exact(__ldg(&x[c])), static_cast<uint32_t>(lane));
        }
        __syncthreads();
        if (valid_row) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int blk = blk0 + u;
                if (blk < n_blk32) {
                    const float xr    = s_xrot[u][lane];
                    const int c       = blk * 32 + lane;
                    const uint32_t b0 = static_cast<uint32_t>(c * bits);
                    const uint32_t wi = b0 >> 5u;
                    const uint32_t sh = b0 & 31u;
                    uint32_t qg = load_u32_l1_noalloc(gw, wi) >> sh;
                    uint32_t qu = load_u32_l1_noalloc(uw, wi) >> sh;
                    if (sh + static_cast<uint32_t>(bits) > 32u) {
                        qg |= load_u32_l1_noalloc(gw, wi + 1u) << (32u - sh);
                        qu |= load_u32_l1_noalloc(uw, wi + 1u) << (32u - sh);
                    }
                    ga = fmaf(jangh_oddcubic_f32(qg & mask, bits) * __ldg(&gs[blk]), xr, ga);
                    ua = fmaf(jangh_oddcubic_f32(qu & mask, bits) * __ldg(&us[blk]), xr, ua);
                }
            }
        }
        __syncthreads();
    }
    if (valid_row) {
        ga = warp_reduce_sum(ga);
        ua = warp_reduce_sum(ua);
        if (lane == 0) {
            mid_out[static_cast<size_t>(k_slot) * inter_loc + row] =
                f32_to_bf16_rn_exact(hy41_clamped_swiglu(ga, ua, swiglu_limit));
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 4) void k_hybrid_jangh2_moe_down_combine_res_megakernel(
    const __nv_bfloat16* __restrict__ mid_in,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    const uint32_t*      __restrict__ down_w,
    const float*         __restrict__ down_s,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16*       __restrict__ out_bf16,
    int out_dim, int inter_loc, int top_k, int bits, int num_experts = 0)
{
    BE_PDL_ENTRY();
    __shared__ float s_exp[64];
    const int row    = blockIdx.x;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    if (row >= out_dim) return;

    const int n_blk32   = inter_loc >> 5;
    const int wpr       = n_blk32 * bits;
    const uint32_t mask = (1u << bits) - 1u;

    for (int k_slot = warp; k_slot < top_k && k_slot < 64; k_slot += 4) {
        const int e = route_ids[k_slot];
        if (e < 0 || (num_experts > 0 && e >= num_experts)) {
            if (lane == 0) s_exp[k_slot] = 0.0f;
            continue;
        }
        const size_t r_off = static_cast<size_t>(e) * out_dim + row;
        const uint32_t* dw = down_w + r_off * wpr;
        const float*    ds = down_s + r_off * n_blk32;
        const __nv_bfloat16* mr = mid_in + static_cast<size_t>(k_slot) * inter_loc;

        float acc = 0.0f;
        for (int blk = 0; blk < n_blk32; ++blk) {
            const int c      = blk * 32 + lane;
            const float xr   = warp_fwht32(bf16_to_f32_exact(mr[c]), static_cast<uint32_t>(lane));
            const uint32_t b0 = static_cast<uint32_t>(c * bits);
            const uint32_t wi = b0 >> 5u;
            const uint32_t sh = b0 & 31u;
            uint32_t qd = load_u32_l1_noalloc(dw, wi) >> sh;
            if (sh + static_cast<uint32_t>(bits) > 32u) {
                qd |= load_u32_l1_noalloc(dw, wi + 1u) << (32u - sh);
            }
            acc = fmaf(jangh_oddcubic_f32(qd & mask, bits) * __ldg(&ds[blk]), xr, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) s_exp[k_slot] = acc * route_w[k_slot];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = residual ? bf16_to_f32_exact(residual[row]) : 0.0f;
        for (int k = 0; k < top_k && k < 64; ++k) sum += s_exp[k];
        out_bf16[row] = f32_to_bf16_rn_exact(sum);
    }
    BE_PDL_TAIL();
}

/* DFly2.1 Zero-KV Drafter 1-Launch Mega-Fused CatNorms: [RMSNorm(target_h); RMSNorm(embed(tok_id))] */
__global__ __launch_bounds__(256, 3) void k_hybrid_dfly2_cat_rmsnorm_megakernel(
    const __nv_bfloat16* __restrict__ target_h,   /* [M, D] */
    const int32_t*       __restrict__ tok_ids,    /* [M] */
    const __nv_bfloat16* __restrict__ embed_tbl,  /* [vocab, D] */
    const __nv_bfloat16* __restrict__ h_norm_w,   /* [D] */
    const __nv_bfloat16* __restrict__ emb_norm_w, /* [D] */
    __nv_bfloat16*       __restrict__ out_cat,    /* [M, 2 * D] */
    int M, int D, int vocab_size, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float sm_h[8], sm_e[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= M) return;

    int32_t tok = tok_ids[row];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const int d8 = D >> 3;
    const uint4* hp = reinterpret_cast<const uint4*>(target_h) + static_cast<size_t>(row) * d8;
    const uint4* ep = reinterpret_cast<const uint4*>(embed_tbl) + static_cast<size_t>(tok) * d8;

    float sq_h = 0.0f, sq_e = 0.0f;
    for (int i = tid; i < d8; i += 256) {
        float hv[8], ev[8];
        unpack_bf16x8_u4(hp[i], hv);
        unpack_bf16x8_u4(ep[i], ev);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sq_h = fmaf(hv[k], hv[k], sq_h);
            sq_e = fmaf(ev[k], ev[k], sq_e);
        }
    }
    sq_h = warp_reduce_sum(sq_h);
    sq_e = warp_reduce_sum(sq_e);
    if (lane == 0) { sm_h[warp] = sq_h; sm_e[warp] = sq_e; }
    __syncthreads();
    if (warp == 0) {
        const float th = warp_reduce_sum((lane < 8) ? sm_h[lane] : 0.0f);
        const float te = warp_reduce_sum((lane < 8) ? sm_e[lane] : 0.0f);
        if (lane == 0) {
            sm_h[0] = rsqrtf(th / static_cast<float>(D) + eps);
            sm_e[0] = rsqrtf(te / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();
    const float inv_h = sm_h[0], inv_e = sm_e[0];

    const uint4* hwp = reinterpret_cast<const uint4*>(h_norm_w);
    const uint4* ewp = reinterpret_cast<const uint4*>(emb_norm_w);
    uint4* dst_h     = reinterpret_cast<uint4*>(out_cat) + static_cast<size_t>(row) * (2 * d8);
    uint4* dst_e     = dst_h + d8;

    for (int i = tid; i < d8; i += 256) {
        float hv[8], ev[8], hw[8], ew[8], oh[8], oe[8];
        unpack_bf16x8_u4(hp[i], hv);
        unpack_bf16x8_u4(ep[i], ev);
        unpack_bf16x8_u4(__ldg(&hwp[i]), hw);
        unpack_bf16x8_u4(__ldg(&ewp[i]), ew);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            oh[k] = round_bf16_f32(hv[k] * inv_h) * hw[k];
            oe[k] = round_bf16_f32(ev[k] * inv_e) * ew[k];
        }
        dst_h[i] = pack_bf16x8_u4(oh);
        dst_e[i] = pack_bf16x8_u4(oe);
    }
    BE_PDL_TAIL();
}

/* DFly2.1 Confidence Head + Platt Margin Gate (`sigmoid(proj @ h + b)` & `sigmoid(a * margin + b)`) */
__global__ __launch_bounds__(256, 2) void k_hybrid_dfly2_confidence_platt(
    const __nv_bfloat16* __restrict__ h_rows,      /* [M, D] */
    const __nv_bfloat16* __restrict__ conf_w,      /* [D] */
    const __nv_bfloat16* __restrict__ conf_b,      /* [1] nullable */
    const float*         __restrict__ margins,     /* [M] nullable */
    float*               __restrict__ out_head_p,  /* [M] */
    float*               __restrict__ out_platt_p, /* [M] nullable */
    int M, int D, float platt_a, float platt_b)
{
    BE_PDL_ENTRY();
    __shared__ float sm[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= M) return;

    const int d8 = D >> 3;
    const uint4* hp = reinterpret_cast<const uint4*>(h_rows) + static_cast<size_t>(row) * d8;
    const uint4* wp = reinterpret_cast<const uint4*>(conf_w);
    float acc = 0.0f;
    for (int i = tid; i < d8; i += 256) {
        float hv[8], wv[8];
        unpack_bf16x8_u4(hp[i], hv);
        unpack_bf16x8_u4(__ldg(&wp[i]), wv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(hv[k], wv[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) {
            const float bias = conf_b ? bf16_to_f32_exact(conf_b[0]) : 0.0f;
            out_head_p[row] = sigmoid_f32(tot + bias);
            if (out_platt_p && margins) {
                out_platt_p[row] = sigmoid_f32(fmaf(platt_a, margins[row], platt_b));
            }
        }
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * Hy4.1 Engram Exact Barrett FastModPrime 16-Head Bigram/Trigram Hasher +
 * 1-Launch Mega-Fused Per-Head RMSNorm + Signed-Sqrt Gate + 4-Stream iHC Residual Add
 * ========================================================================================= */
static constexpr int kHy41EngramHeads   = 16;
static constexpr int kHy41EngramHeadDim = 96; /* 16 * 96 = 1536 BF16 = 3072 B/token */

static constexpr int64_t kHy41EngramMultipliers[4][3] = {
    {81853575799317LL, 39690085502883LL, 24229915018165LL}, /* L1  */
    {19457948045719LL, 44729556510419LL, 84779352922315LL}, /* L11 */
    {72974230057307LL, 21530602121221LL, 55998057243097LL}, /* L21 */
    {29128509562787LL, 16745155128523LL, 22474588302733LL}, /* L31 */
};

/* Exact Hy4.1 16-head prime modulus table (8 bigram heads + 8 trigram heads) */
static constexpr int64_t kHy41EngramDefaultPrimes[16] = {
    10319999LL, 10320017LL, 10320023LL, 10320049LL, 10320073LL, 10320089LL, 10320103LL, 10320109LL,
    10320131LL, 10320139LL, 10320167LL, 10320169LL, 10320197LL, 10320199LL, 10320229LL, 10320247LL
};

struct Hy41FastModPrime {
    uint64_t p   = 1;
    uint64_t inv = 0;

    __host__ void init(int64_t prime) noexcept {
        p   = static_cast<uint64_t>(prime > 1 ? prime : 1);
        inv = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) / p) + 1ULL;
    }

    __host__ inline uint32_t rem_euclid(int64_t z) const noexcept {
        const bool neg = (z < 0);
        const uint64_t az = neg ? (static_cast<uint64_t>(-(z + 1)) + 1ULL) : static_cast<uint64_t>(z);
        uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(az) * inv) >> 64);
        uint64_t r = 0ULL;
        if (q * p > az) {
            --q;
            r = az - q * p;
        } else {
            r = az - q * p;
            if (r >= p) r -= p;
        }
        if (neg && r != 0ULL) r = p - r;
        return static_cast<uint32_t>(r);
    }
};

/* Computes the 16 row offsets (each row = 192 B = 96 BF16) inside engram_L{1,11,21,31}.bin */
inline void hy41_engram_compute_head_rows(
    int slot_idx, int32_t t_minus_2, int32_t t_minus_1, int32_t t_cur,
    uint64_t total_table_rows, uint64_t out_row_indices[16])
{
    const int s = (slot_idx >= 0 && slot_idx < 4) ? slot_idx : 0;
    const int64_t m0 = kHy41EngramMultipliers[s][0];
    const int64_t m1 = kHy41EngramMultipliers[s][1];
    const int64_t m2 = kHy41EngramMultipliers[s][2];
    const int64_t bi_poly  = static_cast<int64_t>(t_minus_1) * m1 + static_cast<int64_t>(t_cur) * m0;
    const int64_t tri_poly = static_cast<int64_t>(t_minus_2) * m2 + bi_poly;

    uint64_t head_base = 0ULL;
    const uint64_t per_head_cap = (total_table_rows >= 16ULL) ? (total_table_rows / 16ULL) : total_table_rows;
    for (int h = 0; h < 16; ++h) {
        int64_t prime = kHy41EngramDefaultPrimes[h];
        if (per_head_cap > 0ULL && static_cast<uint64_t>(prime) > per_head_cap) {
            prime = static_cast<int64_t>(per_head_cap);
        }
        Hy41FastModPrime fm;
        fm.init(prime);
        const int64_t z = ((h < 8) ? bi_poly : tri_poly) ^ (static_cast<int64_t>(h + 1) * 0x9E3779B97F4A7C15LL);
        const uint32_t local_row = fm.rem_euclid(z);
        uint64_t abs_row = head_base + static_cast<uint64_t>(local_row);
        if (total_table_rows > 0ULL && abs_row >= total_table_rows) abs_row %= total_table_rows;
        out_row_indices[h] = abs_row;
        head_base += per_head_cap;
    }
}

/* 1-Launch Engram Per-Head RMSNorm (16 heads x 96 dims = 1536 BF16) */
__global__ __launch_bounds__(96, 4) void k_hybrid_engram_per_head_rmsnorm(
    const __nv_bfloat16* __restrict__ raw_engram, /* [M, 16, 96] */
    const __nv_bfloat16* __restrict__ head_norm_w,/* [16, 96] or [96] */
    __nv_bfloat16*       __restrict__ out_normed, /* [M, 16, 96] */
    int M, bool per_head_weight, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float sm[3];
    const int h    = blockIdx.x; /* 0..15 */
    const int row  = blockIdx.y; /* 0..M-1 */
    const int d    = threadIdx.x;/* 0..95 (3 warps of 32!) */
    const int lane = d & 31;
    const int warp = d >> 5;
    if (h >= kHy41EngramHeads || row >= M) return;

    const size_t base = (static_cast<size_t>(row) * kHy41EngramHeads + h) * kHy41EngramHeadDim;
    const float v = bf16_to_f32_exact(raw_engram[base + d]);
    const float ws = warp_reduce_sum(v * v);
    if (lane == 0) sm[warp] = ws;
    __syncthreads();
    const float tot = sm[0] + sm[1] + sm[2];
    const float inv = rsqrtf(tot * (1.0f / 96.0f) + eps);
    const float w   = bf16_to_f32_exact(head_norm_w[(per_head_weight ? (h * 96) : 0) + d]);
    out_normed[base + d] = f32_to_bf16_rn_exact(round_bf16_f32(v * inv) * w);
    BE_PDL_TAIL();
}

/* 1-Launch Engram Signed-Sqrt Gated 4-Stream iHC Residual Add:
 *   gate_c = copysign(sqrt(|raw_gate_c| + 1e-6), raw_gate_c) -> hc[c, d] += gate_c * engram_proj[d] */
__global__ __launch_bounds__(256, 4) void k_hybrid_engram_signed_sqrt_4stream_add(
    __nv_bfloat16*       __restrict__ hc_inout,    /* [M, 4, dim] */
    const __nv_bfloat16* __restrict__ engram_proj, /* [M, dim] */
    const float*         __restrict__ raw_gates4,  /* [M, 4] */
    int M, int dim)
{
    BE_PDL_ENTRY();
    const int row  = blockIdx.y;
    const int d8   = blockIdx.x * 256 + threadIdx.x;
    const int dim8 = dim >> 3;
    if (row >= M || d8 >= dim8) return;

    float g[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float rg = raw_gates4[row * 4 + c];
        const float sg = sqrtf(fabsf(rg) + 1e-6f);
        g[c] = (rg >= 0.0f) ? sg : -sg;
    }

    float ev[8];
    unpack_bf16x8_u4(reinterpret_cast<const uint4*>(engram_proj)[static_cast<size_t>(row) * dim8 + d8], ev);
    uint4* hp = reinterpret_cast<uint4*>(hc_inout) + static_cast<size_t>(row) * 4ULL * dim8;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float hv[8];
        unpack_bf16x8_u4(hp[c * dim8 + d8], hv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = fmaf(g[c], ev[k], hv[k]);
        hp[c * dim8 + d8] = pack_bf16x8_u4(hv);
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * SUITE 3: Peak-Roofline Block-Scaled NVFP4 (m16n8k64), JANGT (H128 12-bit Trellis),
 *          JANGHT (H32/H128), & GLM-5.4 DFlash2
 * ========================================================================================= */

/* Vectorized Dynamic BF16 [M, K] -> NVFP4 ([M, K/2] E2M1 + [M, K/16] UE4M3) Activation Quantizer */
__global__ __launch_bounds__(256, 4) void k_hybrid_quant_bf16_to_nvfp4(
    const __nv_bfloat16* __restrict__ x_bf16, /* [M, K] */
    uint8_t*             __restrict__ out_fp4,/* [M, K/2] */
    uint8_t*             __restrict__ out_sf, /* [M, K/16] */
    uint32_t M, uint32_t K, float inv_act_global_scale)
{
    BE_PDL_ENTRY();
    const uint32_t n_grp16 = K >> 4u;
    const size_t   gid     = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t   total   = static_cast<size_t>(M) * n_grp16;
    if (gid >= total) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16) + gid * 2ULL;
    float v0[8], v1[8];
    unpack_bf16x8_u4(__ldg(&x4[0]), v0);
    unpack_bf16x8_u4(__ldg(&x4[1]), v1);

    float gmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        gmax = fmaxf(gmax, fmaxf(fabsf(v0[j]), fabsf(v1[j])));
    }
    const uint8_t sf_u8 = f32_to_ue4m3_fast((gmax * (1.0f / 6.0f)) * inv_act_global_scale);
    const float   sf_f  = ue4m3_to_f32_fast(sf_u8);
    const float   inv_q = (sf_f > 0.0f) ? (inv_act_global_scale / sf_f) : 0.0f;

    uint32_t pk0 = 0u, pk1 = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        pk0 |= (cvt_f32x2_e2m1x2(v0[j * 2 + 0] * inv_q, v0[j * 2 + 1] * inv_q) & 0xFFu) << (j * 8);
        pk1 |= (cvt_f32x2_e2m1x2(v1[j * 2 + 0] * inv_q, v1[j * 2 + 1] * inv_q) & 0xFFu) << (j * 8);
    }
    reinterpret_cast<uint2*>(out_fp4)[gid] = make_uint2(pk0, pk1);
    out_sf[gid] = sf_u8;
    BE_PDL_TAIL();
}

/* 8-Warp 64x128x64 SMEM-Tiled Blackwell sm_120a/sm_121a NVFP4 OMMA.SF Tensor Core GEMM
 *   - Zero LDGSTS (0 odd_ur_ldgsts across all 4 Blackwell targets), 0 register spills!
 *   - 16B-aligned SMEM row stride [48] (12 banks shift/row) for vectorized STS.128!
 *   - Computes Y[M, N] = (A_fp4[M, K] @ B_fp4[N, K]^T) * global_scale
 *   - Writes BF16 output (and optional FP32 output for exact FP64 verification) */
__global__ __launch_bounds__(256, 2) void k_hybrid_nvfp4_tc_gemm_64x128x64(
    const uint8_t* __restrict__ a_fp4,   /* [M, K/2] */
    const uint8_t* __restrict__ sa_u8,   /* [M, K/16] UE4M3 */
    const uint8_t* __restrict__ b_fp4,   /* [N, K/2] */
    const uint8_t* __restrict__ sb_u8,   /* [N, K/16] UE4M3 */
    __nv_bfloat16* __restrict__ y_bf16,  /* [M, N] nullable */
    float*         __restrict__ y_f32,   /* [M, N] nullable */
    uint32_t M, uint32_t N, uint32_t K, float global_scale)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint8_t  sA[64][48];
    __shared__ __align__(16) uint8_t  sB[128][48];
    __shared__ __align__(16) uint32_t sSA[64];
    __shared__ __align__(16) uint32_t sSB[128];

    const uint32_t bm = blockIdx.y * 64u;
    const uint32_t bn = blockIdx.x * 128u;
    if (bm >= M || bn >= N) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;      /* 0..7 */
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2u;     /* 0..1 (32 M-rows/warp) */
    const uint32_t wn   = warp & 3u;      /* 0..3 (32 N-cols/warp) */
    const uint32_t g    = lane >> 2u;     /* 0..7 */
    const uint32_t t    = lane & 3u;      /* 0..3 */

    const uint32_t k_half  = K >> 1u;
    const uint32_t k_blk16 = K >> 4u;
    const uint32_t lr_b    = tid >> 1u;        /* 0..127 */
    const uint32_t lc_b    = (tid & 1u) << 4u; /* 0 or 16 */

    float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            c0[ms][ns] = 0.0f; c1[ms][ns] = 0.0f; c2[ms][ns] = 0.0f; c3[ms][ns] = 0.0f;
        }
    }

    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        const uint32_t kh = (k0 >> 1u) + lc_b;
        const uint32_t kb = k0 >> 4u;

        if (tid < 128u) {
            const uint32_t ar = bm + (tid >> 1u);
            const uint4 av = (ar < M)
                ? __ldg(reinterpret_cast<const uint4*>(a_fp4 + static_cast<size_t>(ar) * k_half + kh))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sA[tid >> 1u][lc_b]) = av;
        }
        {
            const uint32_t br = bn + lr_b;
            const uint4 bv = (br < N)
                ? load_u4_l1_noalloc(reinterpret_cast<const uint4*>(b_fp4 + static_cast<size_t>(br) * k_half + kh), 0ULL)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sB[lr_b][lc_b]) = bv;
        }
        if (tid < 64u) {
            if (bm + tid < M) {
                const uint8_t* sp = sa_u8 + static_cast<size_t>(bm + tid) * k_blk16 + kb;
                sSA[tid] = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                           (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
            } else {
                sSA[tid] = 0u;
            }
        } else if (tid < 192u) {
            const uint32_t bi = tid - 64u;
            if (bn + bi < N) {
                const uint8_t* sp = sb_u8 + static_cast<size_t>(bn + bi) * k_blk16 + kb;
                sSB[bi] = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                          (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
            } else {
                sSB[bi] = 0u;
            }
        }
        __syncthreads();

        uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            const uint32_t r0 = wm * 32u + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            a0[ms]  = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u]);
            a1[ms]  = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u]);
            a2[ms]  = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u + 16u]);
            a3[ms]  = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u + 16u]);
            sfa[ms] = (t < 2u) ? sSA[r0 + (t ? 8u : 0u)] : 0u;
        }
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t rn  = wn * 32u + ns * 8u + g;
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u]);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u + 16u]);
            const uint32_t sfb = (t == 0u) ? sSB[rn] : 0u;
            mma_nvfp4_m16n8k64_sf(c0[0][ns], c1[0][ns], c2[0][ns], c3[0][ns], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa[0], sfb);
            mma_nvfp4_m16n8k64_sf(c0[1][ns], c1[1][ns], c2[1][ns], c3[1][ns], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa[1], sfb);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = bm + wm * 32u + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t cc0 = bn + wn * 32u + ns * 8u + t * 2u;
            const uint32_t cc1 = cc0 + 1u;
            const float v00 = c0[ms][ns] * global_scale;
            const float v01 = c1[ms][ns] * global_scale;
            const float v10 = c2[ms][ns] * global_scale;
            const float v11 = c3[ms][ns] * global_scale;
            if (y_bf16) {
                if (r0 < M && cc0 < N) y_bf16[static_cast<size_t>(r0) * N + cc0] = f32_to_bf16_rn_exact(v00);
                if (r0 < M && cc1 < N) y_bf16[static_cast<size_t>(r0) * N + cc1] = f32_to_bf16_rn_exact(v01);
                if (r1 < M && cc0 < N) y_bf16[static_cast<size_t>(r1) * N + cc0] = f32_to_bf16_rn_exact(v10);
                if (r1 < M && cc1 < N) y_bf16[static_cast<size_t>(r1) * N + cc1] = f32_to_bf16_rn_exact(v11);
            }
            if (y_f32) {
                if (r0 < M && cc0 < N) y_f32[static_cast<size_t>(r0) * N + cc0] = v00;
                if (r0 < M && cc1 < N) y_f32[static_cast<size_t>(r0) * N + cc1] = v01;
                if (r1 < M && cc0 < N) y_f32[static_cast<size_t>(r1) * N + cc0] = v10;
                if (r1 < M && cc1 < N) y_f32[static_cast<size_t>(r1) * N + cc1] = v11;
            }
        }
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * Exact JANGT v1 (`v2_halfbits`, 12-bit state, H128, 1.0..3.0 bpw) Rate Table & Kernels
 * ========================================================================================= */
struct HybridJangtRate {
    uint32_t bits_x2;     /* 2 (1.0b), 3 (1.5b), 4 (2.0b), 5 (2.5b), 6 (3.0b) */
    uint32_t step_bits;   /* bits per 8 weights (4 states): 8, 12, 16, 20, 24 */
    uint32_t sh1, sh2, sh3;
    uint32_t mult;
    uint32_t mu0_bits, mu1_bits, inv_sd0_bits, inv_sd1_bits;
};

static constexpr HybridJangtRate kHybridJangtRates[5] = {
    {2u,  8u, 2u,  4u,  6u,  590428815u,  975997952u,  973625856u, 1066498029u, 1066470590u},
    {3u, 12u, 2u,  6u,  8u, 2124823417u, 3104522240u,  972209152u, 1066498020u, 1066437080u},
    {4u, 16u, 4u,  8u, 12u,  636231159u, 3137594880u, 3158043328u, 1066498050u, 1066506414u},
    {5u, 20u, 4u, 10u, 14u,  636231159u, 3137594880u, 3158043328u, 1066498050u, 1066506414u},
    {6u, 24u, 6u, 12u, 18u,  668265263u, 3089367040u,  983143936u, 1066498020u, 1066489146u},
};

struct HybridJangtParams {
    uint32_t bits_x2;
    uint32_t step_bits;
    uint32_t sh1, sh2, sh3;
    uint32_t mult;
    float    mu0, mu1, inv_sd0, inv_sd1;
    float    neg_mu_inv0, neg_mu_inv1;
};

inline HybridJangtParams make_hybrid_jangt_params(uint32_t bits_x2) {
    const uint32_t idx = (bits_x2 >= 2u && bits_x2 <= 6u) ? (bits_x2 - 2u) : 1u;
    const auto& r = kHybridJangtRates[idx];
    HybridJangtParams p{};
    p.bits_x2   = r.bits_x2;
    p.step_bits = r.step_bits;
    p.sh1 = r.sh1; p.sh2 = r.sh2; p.sh3 = r.sh3;
    p.mult = r.mult;
    memcpy(&p.mu0,     &r.mu0_bits,     4);
    memcpy(&p.mu1,     &r.mu1_bits,     4);
    memcpy(&p.inv_sd0, &r.inv_sd0_bits, 4);
    memcpy(&p.inv_sd1, &r.inv_sd1_bits, 4);
    p.neg_mu_inv0 = -p.mu0 * p.inv_sd0;
    p.neg_mu_inv1 = -p.mu1 * p.inv_sd1;
    return p;
}

/* Infers bits_x2 in {2,3,4,5,6} directly from (K, words_per_row) of jt_packed! */
inline uint32_t infer_jangt_bits_x2(uint32_t K, uint32_t words_per_row) {
    for (uint32_t bx2 = 2u; bx2 <= 6u; ++bx2) {
        const uint32_t t_last = (K / 2u) - 1u;
        const uint32_t off    = t_last * bx2 - ((bx2 & 1u) ? (t_last & 1u) : 0u);
        const uint32_t w_exp  = ((off + 12u + 31u) / 32u) + 1u;
        const uint32_t step   = kHybridJangtRates[bx2 - 2u].step_bits;
        const uint32_t w_tile = (K / 256u) * step + 2u;
        if (words_per_row == w_exp || words_per_row == w_tile || words_per_row == w_exp - 1u) {
            return bx2;
        }
    }
    return 3u;
}

__device__ __forceinline__ __half2 jangt_raw_half2(uint32_t st12, uint32_t mult) {
    const uint32_t p = (((st12 & 0xFFFu) * mult) & 0x8fff8fffu) | 0x30003000u;
    return *reinterpret_cast<const __half2*>(&p);
}

/* Step 1 for JANGT Decode & MXFP8 Tensor Core Prefill:
 *   Applies `x * su * cs` (zeroing outlier cols `ocol`), runs `warp_fwht128`,
 *   outputs FP32 transformed `x_hat [M, K]` AND OCP MXFP8 `act_fp8 [M, K] + act_sf [M, K/32]`! */
__global__ __launch_bounds__(256, 3) void k_hybrid_jangt_prep_h128_mxfp8(
    const __nv_bfloat16* __restrict__ x_in,     /* [M, K] */
    const float*         __restrict__ jt_su,    /* [K] nullable */
    const float*         __restrict__ jt_cs,    /* [K] nullable */
    const int32_t*       __restrict__ jt_ocol,  /* [n_out] nullable */
    float*               __restrict__ out_xhat, /* [M, K] nullable (used for exact W1.5A32 decode) */
    uint8_t*             __restrict__ out_fp8,  /* [M, K] nullable (used for MXFP8 TC prefill) */
    uint8_t*             __restrict__ out_sf,   /* [M, K/32] nullable */
    int M, int K, int n_out)
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_oc[16];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5; /* 0..7 -> 8 H128 blocks/iter = 1024 cols/iter! */
    const int lane = tid & 31;
    if (row >= M) return;

    if (tid < 16) {
        s_oc[tid] = (jt_ocol && tid < n_out) ? jt_ocol[tid] : -1;
    }
    __syncthreads();

    const __nv_bfloat16* xr = x_in + static_cast<size_t>(row) * K;
    const int n_blk128 = K >> 7;

    for (int blk = warp; blk < n_blk128; blk += 8) {
        const int i0 = (blk << 7) + (lane << 2);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(xr + i0));
        float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
        float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u);

        if (jt_su) {
            const float4 s4 = __ldg(reinterpret_cast<const float4*>(jt_su + i0));
            v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
        }
        if (jt_cs) {
            const float4 c4 = __ldg(reinterpret_cast<const float4*>(jt_cs + i0));
            v0 *= c4.x; v1 *= c4.y; v2 *= c4.z; v3 *= c4.w;
        }
        for (int j = 0; j < n_out && j < 16; ++j) {
            const int oc = s_oc[j];
            if (oc >= i0 && oc < i0 + 4) {
                if (oc == i0 + 0) v0 = 0.0f;
                if (oc == i0 + 1) v1 = 0.0f;
                if (oc == i0 + 2) v2 = 0.0f;
                if (oc == i0 + 3) v3 = 0.0f;
            }
        }
        warp_fwht128(v0, v1, v2, v3, static_cast<uint32_t>(lane));

        if (out_xhat) {
            *reinterpret_cast<float4*>(out_xhat + static_cast<size_t>(row) * K + i0) =
                make_float4(v0, v1, v2, v3);
        }
        if (out_fp8 && out_sf) {
            /* 8 threads (lane & ~7 .. +7) own 8 * 4 = 32 elements = 1 OCP MXFP8 UE8M0 group! */
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            uint8_t sc = ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 448.0f));
            if (sc > 253u) sc = 253u;
            const float   inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
            *reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K + i0) =
                pack4_fp8_e4m3(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
            if ((lane & 7) == 0) {
                out_sf[static_cast<size_t>(row) * (K >> 5) + (blk << 2) + (lane >> 3)] = sc;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Streaming L1::no_allocate JANGT v1 (`v2_halfbits` 12-bit trellis) Decode GEMV (supports all 5 rates!) */
__global__ __launch_bounds__(128, 4) void k_hybrid_jangt_gemv_streaming(
    const float*         __restrict__ x_hat,     /* [K] from k_hybrid_jangt_prep_h128_mxfp8 */
    const __nv_bfloat16* __restrict__ x_raw,     /* [K] raw BF16 input for outlier cols */
    const uint32_t*      __restrict__ jt_packed, /* [N, W] */
    const float*         __restrict__ jt_scale,  /* [N] */
    const int32_t*       __restrict__ jt_ocol,   /* [n_out] nullable */
    const __half*        __restrict__ jt_wout,   /* [N, n_out] nullable */
    __nv_bfloat16*       __restrict__ y_bf16,    /* [N] nullable */
    float*               __restrict__ y_f32,     /* [N] nullable */
    int N, int K, int W, int n_out, HybridJangtParams p)
{
    BE_PDL_ENTRY();
    const int warp = threadIdx.x >> 5; /* 0..3 -> 4 rows/CTA */
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint32_t* wr = jt_packed + static_cast<size_t>(row) * W;
    const int n_g8     = K >> 3;

    float acc = 0.0f;
    for (int g8 = lane; g8 < n_g8; g8 += 32) {
        const uint32_t bit = static_cast<uint32_t>(g8) * p.step_bits;
        const uint32_t wi  = bit >> 5u;
        const uint32_t sh  = bit & 31u;
        const uint32_t w0  = (wi < static_cast<uint32_t>(W)) ? load_u32_l1_noalloc(wr, wi) : 0u;
        const uint32_t w1  = (wi + 1u < static_cast<uint32_t>(W)) ? load_u32_l1_noalloc(wr, wi + 1u) : 0u;
        const uint32_t gb  = (sh == 0u) ? w0 : __funnelshift_r(w0, w1, sh);

        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_hat + g8 * 8 + 0));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_hat + g8 * 8 + 4));

        const float2 d0 = jangt_decode_pair_f32( gb           & 0xFFFu, p.mult, p.mu0, p.mu1, p.inv_sd0, p.inv_sd1);
        const float2 d1 = jangt_decode_pair_f32((gb >> p.sh1) & 0xFFFu, p.mult, p.mu0, p.mu1, p.inv_sd0, p.inv_sd1);
        const float2 d2 = jangt_decode_pair_f32((gb >> p.sh2) & 0xFFFu, p.mult, p.mu0, p.mu1, p.inv_sd0, p.inv_sd1);
        const float2 d3 = jangt_decode_pair_f32((gb >> p.sh3) & 0xFFFu, p.mult, p.mu0, p.mu1, p.inv_sd0, p.inv_sd1);

        acc = fmaf(d0.x, x0.x, fmaf(d0.y, x0.y, acc));
        acc = fmaf(d1.x, x0.z, fmaf(d1.y, x0.w, acc));
        acc = fmaf(d2.x, x1.x, fmaf(d2.y, x1.y, acc));
        acc = fmaf(d3.x, x1.z, fmaf(d3.y, x1.w, acc));
    }
    acc = warp_reduce_sum(acc) * __ldg(&jt_scale[row]);
    if (lane == 0) {
        if (n_out > 0 && jt_ocol && jt_wout && x_raw) {
            const __half* wor = jt_wout + static_cast<size_t>(row) * n_out;
            for (int j = 0; j < n_out; ++j) {
                const int oc = jt_ocol[j];
                if (oc >= 0 && oc < K) {
                    acc = fmaf(bf16_to_f32_exact(x_raw[oc]), __half2float(wor[j]), acc);
                }
            }
        }
        if (y_bf16) y_bf16[row] = f32_to_bf16_rn_exact(acc);
        if (y_f32)  y_f32[row]  = acc;
    }
    BE_PDL_TAIL();
}

/* On-the-Fly Decompressing Blackwell sm_120a/121a MXFP8 Tensor Core Prefill GEMM for JANGT (64x64x32)!
 *   Reads compressed 1.0..3.0 bpw `jt_packed` once per 64-token tile, decodes 32 weights/row in registers,
 *   packs into OCP MXFP8 SMEM, executes `mma_mxfp8_m16n8k32_sf`, scales by `jt_scale`, and adds FP16 outliers! */
__global__ __launch_bounds__(256, 2) void k_hybrid_jangt_tc_mxfp8_gemm_64x64x32(
    const uint8_t*       __restrict__ a_fp8,     /* [M, K] from k_hybrid_jangt_prep_h128_mxfp8 */
    const uint8_t*       __restrict__ sa_u8,     /* [M, K/32] UE8M0 */
    const __nv_bfloat16* __restrict__ x_raw,     /* [M, K] nullable (for outliers) */
    const uint32_t*      __restrict__ jt_packed, /* [N, W] */
    const float*         __restrict__ jt_scale,  /* [N] */
    const int32_t*       __restrict__ jt_ocol,   /* [n_out] nullable */
    const __half*        __restrict__ jt_wout,   /* [N, n_out] nullable */
    __nv_bfloat16*       __restrict__ y_bf16,    /* [M, N] nullable */
    float*               __restrict__ y_f32,     /* [M, N] nullable */
    uint32_t M, uint32_t N, uint32_t K, uint32_t W, int n_out, HybridJangtParams p)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint8_t sA[64][48];
    __shared__ __align__(16) uint8_t sB[64][48];
    __shared__ __align__(16) uint8_t sSA[64];
    __shared__ __align__(16) uint8_t sSB[64];

    const uint32_t bm = blockIdx.y * 64u;
    const uint32_t bn = blockIdx.x * 64u;
    if (bm >= M || bn >= N) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;  /* 0..7 */
    const uint32_t lane  = tid & 31u;
    const uint32_t wm    = warp >> 2u; /* 0..1 (32 M-rows) */
    const uint32_t wn    = warp & 3u;  /* 0..3 (16 N-cols) */
    const uint32_t g     = lane >> 2u; /* 0..7 */
    const uint32_t t     = lane & 3u;  /* 0..3 */
    const uint32_t k_blk = K >> 5u;

    /* 256 threads decode sB[64][32]: 4 threads cooperate per N-row (brow = tid >> 2, sub4 = tid & 3 -> 1 g8 = 8 weights!) */
    const uint32_t brow = tid >> 2u; /* 0..63 */
    const uint32_t sub4 = tid & 3u;  /* 0..3 */

    float c0[2][2], c1[2][2], c2[2][2], c3[2][2];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            c0[ms][ns] = 0.0f; c1[ms][ns] = 0.0f; c2[ms][ns] = 0.0f; c3[ms][ns] = 0.0f;
        }
    }

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        const uint32_t kb = k0 >> 5u;
        if (tid < 128u) {
            const uint32_t ar = tid >> 1u;
            const uint32_t ac = (tid & 1u) << 4u;
            *reinterpret_cast<uint4*>(&sA[ar][ac]) = (bm + ar < M)
                ? __ldg(reinterpret_cast<const uint4*>(a_fp8 + static_cast<size_t>(bm + ar) * K + k0 + ac))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            sSA[tid] = (bm + tid < M) ? sa_u8[static_cast<size_t>(bm + tid) * k_blk + kb] : 0x7Fu;
        }

        /* On-the-fly 12-bit trellis decode -> OCP MXFP8 for B[bn + brow, k0 .. k0 + 31]! */
        {
            float wv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (bn + brow < N) {
                const uint32_t* wr = jt_packed + static_cast<size_t>(bn + brow) * W;
                const uint32_t g8  = (k0 >> 3u) + sub4;
                const uint32_t bit = g8 * p.step_bits;
                const uint32_t wi  = bit >> 5u;
                const uint32_t sh  = bit & 31u;
                const uint32_t w0  = (wi < W) ? load_u32_l1_noalloc(wr, wi) : 0u;
                const uint32_t w1  = (wi + 1u < W) ? load_u32_l1_noalloc(wr, wi + 1u) : 0u;
                const uint32_t gb  = (sh == 0u) ? w0 : __funnelshift_r(w0, w1, sh);

                const float2 d0 = jangt_decode_pair_f32( gb           & 0xFFFu, p.mult, p.mu0, p.mu1, p.inv_sd0, p.inv_sd1);
                const float2 d1 = jangt_decode_pair_f32((gb >> p.sh1) & 0xFFFu, p.mult, p.mu0, p.mu1, p.inv_sd0, p.inv_sd1);
                const float2 d2 = jangt_decode_pair_f32((gb >> p.sh2) & 0xFFFu, p.mult, p.mu0, p.mu1, p.inv_sd0, p.inv_sd1);
                const float2 d3 = jangt_decode_pair_f32((gb >> p.sh3) & 0xFFFu, p.mult, p.mu0, p.mu1, p.inv_sd0, p.inv_sd1);
                wv[0] = d0.x; wv[1] = d0.y; wv[2] = d1.x; wv[3] = d1.y;
                wv[4] = d2.x; wv[5] = d2.y; wv[6] = d3.x; wv[7] = d3.y;
            }
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(wv[j]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            uint8_t sc = ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 448.0f));
            if (sc > 253u) sc = 253u;
            const float   inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc) << 23);
            uint2 q8;
            q8.x = pack4_fp8_e4m3(wv[0] * inv_s, wv[1] * inv_s, wv[2] * inv_s, wv[3] * inv_s);
            q8.y = pack4_fp8_e4m3(wv[4] * inv_s, wv[5] * inv_s, wv[6] * inv_s, wv[7] * inv_s);
            *reinterpret_cast<uint2*>(&sB[brow][sub4 * 8u]) = q8;
            if (sub4 == 0u) sSB[brow] = sc;
        }
        __syncthreads();

        uint32_t a0[2], a1[2], a2[2], a3[2], sa[2];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            const uint32_t r0 = wm * 32u + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            a0[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u]);
            a1[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u]);
            a2[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u + 16u]);
            a3[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u + 16u]);
            sa[ms] = (t < 2u) ? static_cast<uint32_t>(sSA[r0 + (t ? 8u : 0u)]) : 0x7Fu;
        }
        #pragma unroll
        for (uint32_t ns = 0u; ns < 2u; ++ns) {
            const uint32_t rn = wn * 16u + ns * 8u + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u + 16u]);
            const uint32_t sb = (t == 0u) ? static_cast<uint32_t>(sSB[rn]) : 0x7Fu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            mma_mxfp8_m16n8k32_sf<0, 0, 0, 0>(c0[0][ns], c1[0][ns], c2[0][ns], c3[0][ns], a0[0], a1[0], a2[0], a3[0], b0, b1, sa[0], sb);
            mma_mxfp8_m16n8k32_sf<0, 0, 0, 0>(c0[1][ns], c1[1][ns], c2[1][ns], c3[1][ns], a0[1], a1[1], a2[1], a3[1], b0, b1, sa[1], sb);
#else
            const float f_sa0 = decode_ue8m0_f32(static_cast<uint8_t>(sSA[wm * 32u + 0u * 16u + g]));
            const float f_sa1 = decode_ue8m0_f32(static_cast<uint8_t>(sSA[wm * 32u + 0u * 16u + g + 8u]));
            const float f_sa2 = decode_ue8m0_f32(static_cast<uint8_t>(sSA[wm * 32u + 1u * 16u + g]));
            const float f_sa3 = decode_ue8m0_f32(static_cast<uint8_t>(sSA[wm * 32u + 1u * 16u + g + 8u]));
            const float f_sb0 = decode_ue8m0_f32(static_cast<uint8_t>(sSB[wn * 16u + ns * 8u + t * 2u + 0u]));
            const float f_sb1 = decode_ue8m0_f32(static_cast<uint8_t>(sSB[wn * 16u + ns * 8u + t * 2u + 1u]));
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            mma_m16n8k32_e4m3(t0, t1, t2, t3, a0[0], a1[0], a2[0], a3[0], b0, b1);
            c0[0][ns] += t0 * f_sa0 * f_sb0; c1[0][ns] += t1 * f_sa0 * f_sb1;
            c2[0][ns] += t2 * f_sa1 * f_sb0; c3[0][ns] += t3 * f_sa1 * f_sb1;
            t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
            mma_m16n8k32_e4m3(t0, t1, t2, t3, a0[1], a1[1], a2[1], a3[1], b0, b1);
            c0[1][ns] += t0 * f_sa2 * f_sb0; c1[1][ns] += t1 * f_sa2 * f_sb1;
            c2[1][ns] += t2 * f_sa3 * f_sb0; c3[1][ns] += t3 * f_sa3 * f_sb1;
            (void)sa[0]; (void)sa[1]; (void)sb;
#endif
        }
        __syncthreads();
    }

    auto emit_elem = [&](uint32_t row, uint32_t col, float raw_acc) {
        if (row >= M || col >= N) return;
        float val = raw_acc * __ldg(&jt_scale[col]);
        if (n_out > 0 && jt_ocol && jt_wout && x_raw) {
            const __half* wor = jt_wout + static_cast<size_t>(col) * n_out;
            const __nv_bfloat16* xr = x_raw + static_cast<size_t>(row) * K;
            for (int j = 0; j < n_out; ++j) {
                const int oc = jt_ocol[j];
                if (oc >= 0 && static_cast<uint32_t>(oc) < K) {
                    val = fmaf(bf16_to_f32_exact(xr[oc]), __half2float(wor[j]), val);
                }
            }
        }
        if (y_bf16) y_bf16[static_cast<size_t>(row) * N + col] = f32_to_bf16_rn_exact(val);
        if (y_f32)  y_f32[static_cast<size_t>(row) * N + col]  = val;
    };

    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = bm + wm * 32u + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 2u; ++ns) {
            const uint32_t cc0 = bn + wn * 16u + ns * 8u + t * 2u;
            emit_elem(r0, cc0,      c0[ms][ns]);
            emit_elem(r0, cc0 + 1u, c1[ms][ns]);
            emit_elem(r1, cc0,      c2[ms][ns]);
            emit_elem(r1, cc0 + 1u, c3[ms][ns]);
        }
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * GLM-5.4 DFlash2 Dynamic Grouped Conv (`taps=2, g=16`) + Fused PostConv+Add+RMSNorm +
 * 256-Rank Predecessor/Successor Markov Selector + Platt Gate
 * ========================================================================================= */
__global__ __launch_bounds__(256, 4) void k_hybrid_dflash2_grouped_conv_bf16(
    const __nv_bfloat16* __restrict__ x,          /* [rows, D] */
    const __nv_bfloat16* __restrict__ delta,      /* [rows, 2, 2, D/16] */
    const __nv_bfloat16* __restrict__ base_kernel,/* [2, 2, D] */
    __nv_bfloat16*       __restrict__ out,        /* [rows, D] */
    int rows, int D, int side)
{
    BE_PDL_ENTRY();
    const int ch  = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    if (ch >= D || row >= rows) return;
    const int n_grp = D >> 4;
    const int grp   = ch >> 4;

    float acc = 0.0f;
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        if (t <= row) {
            const float xv = bf16_to_f32_exact(x[static_cast<size_t>(row - t) * D + ch]);
            const float bv = bf16_to_f32_exact(base_kernel[(static_cast<size_t>(side) * 2ULL + t) * D + ch]);
            const float dv = bf16_to_f32_exact(delta[(static_cast<size_t>(row * 2 + side) * 2ULL + t) * n_grp + grp]);
            acc = fmaf(bv + dv, xv, acc);
        }
    }
    out[static_cast<size_t>(row) * D + ch] = f32_to_bf16_rn_exact(acc);
    BE_PDL_TAIL();
}

/* Mega-Fused Post-Conv (side=1) + In-Place Residual Add + RMSNorm (generalized for D <= 8192) */
__global__ __launch_bounds__(256, 3) void k_hybrid_dflash2_postconv_add_rmsnorm_megakernel(
    __nv_bfloat16*       __restrict__ h_res,      /* [rows, D] in/out residual */
    const __nv_bfloat16* __restrict__ y_branch,   /* [rows, D] */
    const __nv_bfloat16* __restrict__ delta,      /* [rows, 2, 2, D/16] */
    const __nv_bfloat16* __restrict__ base_kernel,/* [2, 2, D] */
    const __nv_bfloat16* __restrict__ norm_w,     /* [D] nullable */
    __nv_bfloat16*       __restrict__ out_normed, /* [rows, D] nullable */
    int rows, int D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float sw[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= rows) return;

    const int n_grp = D >> 4;
    const __nv_bfloat16* base0 = base_kernel + 2ULL * D;
    const __nv_bfloat16* base1 = base0 + D;
    const __nv_bfloat16* del0  = delta + static_cast<size_t>(row * 2 + 1) * 2ULL * n_grp;
    const __nv_bfloat16* del1  = del0 + n_grp;
    const __nv_bfloat16* y0    = y_branch + static_cast<size_t>(row) * D;
    const __nv_bfloat16* y1    = (row > 0) ? (y_branch + static_cast<size_t>(row - 1) * D) : nullptr;
    __nv_bfloat16*       hr    = h_res + static_cast<size_t>(row) * D;

    float sq = 0.0f;
    for (int ch = tid; ch < D; ch += 256) {
        const int grp = ch >> 4;
        float acc = (bf16_to_f32_exact(__ldg(&base0[ch])) + bf16_to_f32_exact(__ldg(&del0[grp]))) *
                    bf16_to_f32_exact(__ldg(&y0[ch]));
        if (y1) {
            acc = fmaf(bf16_to_f32_exact(__ldg(&base1[ch])) + bf16_to_f32_exact(__ldg(&del1[grp])),
                       bf16_to_f32_exact(__ldg(&y1[ch])), acc);
        }
        const float conv_bf = round_bf16_f32(acc);
        const float sum_bf  = round_bf16_f32(bf16_to_f32_exact(hr[ch]) + conv_bf);
        hr[ch] = f32_to_bf16_rn_exact(sum_bf);
        sq = fmaf(sum_bf, sum_bf, sq);
    }
    if (!norm_w || !out_normed) {
        BE_PDL_TAIL();
        return;
    }

    sq = warp_reduce_sum(sq);
    if (lane == 0) sw[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_reduce_sum((lane < 8) ? sw[lane] : 0.0f);
        if (lane == 0) sw[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    __nv_bfloat16* ox = out_normed + static_cast<size_t>(row) * D;
    for (int ch = tid; ch < D; ch += 256) {
        const float rn = round_bf16_f32(bf16_to_f32_exact(hr[ch]) * inv);
        ox[ch] = f32_to_bf16_rn_exact(rn * bf16_to_f32_exact(__ldg(&norm_w[ch])));
    }
    BE_PDL_TAIL();
}

/* GLM-5.4 DFlash2 Multi-CTA Candidate Selector:
 *   (hidden_proj @ h + predecessor_codebook[prev_tok]) @ successor_codebook^T + Platt Gate
 *   Supports 1-launch multi-CTA parallel split-vocab / split-candidate scan via self-resetting `d_done_ctr`! */
__global__ __launch_bounds__(256, 2) void k_hybrid_dflash2_markov_select_platt(
    const __nv_bfloat16* __restrict__ h_vec,       /* [D] (6144) */
    const __nv_bfloat16* __restrict__ hidden_proj, /* [256, D] */
    const __nv_bfloat16* __restrict__ pred_cb,     /* [vocab, 256] */
    const __nv_bfloat16* __restrict__ succ_cb,     /* [vocab, 256] */
    const int32_t*       __restrict__ cand_ids,    /* [num_cands] nullable (NULL = full scan) */
    int32_t prev_tok, int32_t num_cands, int32_t vocab_size, int32_t D,
    float platt_a, float platt_b,
    int32_t*  __restrict__ out_best_id,
    float*    __restrict__ out_margin,
    float*    __restrict__ out_platt_prob,
    float*    __restrict__ d_partial_v = nullptr,  /* [gridDim.x * 2] when gridDim.x > 1 */
    int32_t*  __restrict__ d_partial_i = nullptr,  /* [gridDim.x * 2] when gridDim.x > 1 */
    uint32_t* __restrict__ d_done_ctr  = nullptr)  /* [1] zero-init, self-resetting when gridDim.x > 1 */
{
    BE_PDL_ENTRY();
    __shared__ float   s_ctx[256];
    __shared__ float   s_v1[8], s_v2[8];
    __shared__ int32_t s_i1[8], s_i2[8];
    __shared__ bool    s_is_last;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d8   = D >> 3;

    /* Phase 1: 8 warps compute hidden_proj[256, D] @ h_vec[D] + pred_cb[prev_tok] into s_ctx[256]! */
    const uint4* h4 = reinterpret_cast<const uint4*>(h_vec);
    const int32_t ptok = (prev_tok >= 0 && prev_tok < vocab_size) ? prev_tok : 0;
    for (int r = warp; r < 256; r += 8) {
        const uint4* w4 = reinterpret_cast<const uint4*>(hidden_proj + static_cast<size_t>(r) * D);
        float acc = 0.0f;
        for (int i = lane; i < d8; i += 32) {
            float hf[8], wf[8];
            unpack_bf16x8_u4(__ldg(&h4[i]), hf);
            unpack_bf16x8_u4(__ldg(&w4[i]), wf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc = fmaf(hf[k], wf[k], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            s_ctx[r] = round_bf16_f32(acc) + bf16_to_f32_exact(pred_cb[static_cast<size_t>(ptok) * 256ULL + r]);
        }
    }
    __syncthreads();

    /* Phase 2: Score candidates against succ_cb[cand, 256] across all gridDim.x * 8 warps! */
    float b1_v = -FLT_MAX, b2_v = -FLT_MAX;
    int32_t b1_i = INT32_MAX, b2_i = INT32_MAX;
    const int32_t limit   = cand_ids ? num_cands : vocab_size;
    const int32_t c_start = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    const int32_t c_step  = static_cast<int32_t>(gridDim.x) * 8;

    for (int32_t ci = c_start; ci < limit; ci += c_step) {
        const int32_t tok = cand_ids ? cand_ids[ci] : ci;
        if (tok < 0 || tok >= vocab_size) continue;
        const uint4* s4 = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(tok) * 256ULL);
        float sf[8];
        unpack_bf16x8_u4(load_u4_l1_noalloc(s4, static_cast<size_t>(lane)), sf);
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dot = fmaf(sf[k], s_ctx[lane * 8 + k], dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            if (dot > b1_v || (dot == b1_v && tok < b1_i)) {
                b2_v = b1_v; b2_i = b1_i;
                b1_v = dot;  b1_i = tok;
            } else if (dot > b2_v || (dot == b2_v && tok < b2_i)) {
                b2_v = dot;  b2_i = tok;
            }
        }
    }
    if (lane == 0) {
        s_v1[warp] = b1_v; s_i1[warp] = b1_i;
        s_v2[warp] = b2_v; s_i2[warp] = b2_i;
    }
    __syncthreads();

    const bool multi_cta = (gridDim.x > 1u && d_partial_v && d_partial_i && d_done_ctr);
    float cta_v1 = -FLT_MAX, cta_v2 = -FLT_MAX;
    int32_t cta_i1 = INT32_MAX, cta_i2 = INT32_MAX;
    if (warp == 0) {
        cta_v1 = (lane < 8) ? s_v1[lane] : -FLT_MAX;
        cta_i1 = (lane < 8) ? s_i1[lane] : INT32_MAX;
        cta_v2 = (lane < 8) ? s_v2[lane] : -FLT_MAX;
        cta_i2 = (lane < 8) ? s_i2[lane] : INT32_MAX;
        warp_top2_margin(cta_v1, cta_i1, cta_v2, cta_i2);
        if (lane == 0) {
            if (multi_cta) {
                d_partial_v[blockIdx.x * 2u + 0u] = cta_v1;
                d_partial_v[blockIdx.x * 2u + 1u] = cta_v2;
                d_partial_i[blockIdx.x * 2u + 0u] = cta_i1;
                d_partial_i[blockIdx.x * 2u + 1u] = cta_i2;
                __threadfence();
                const uint32_t prev = atom_acq_rel_gpu_inc(d_done_ctr);
                s_is_last = (prev == (gridDim.x - 1u));
                if (s_is_last) { atomicExch(d_done_ctr, 0u); __threadfence(); }
            } else {
                s_is_last = (blockIdx.x == 0u);
            }
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    if (warp == 0) {
        float v1 = cta_v1, v2 = cta_v2;
        int32_t i1 = cta_i1, i2 = cta_i2;
        if (multi_cta) {
            v1 = -FLT_MAX; v2 = -FLT_MAX;
            i1 = INT32_MAX; i2 = INT32_MAX;
            const uint32_t total_pairs = gridDim.x * 2u;
            for (uint32_t idx = static_cast<uint32_t>(lane); idx < total_pairs; idx += 32u) {
                const float   cv = __ldcg(&d_partial_v[idx]);
                const int32_t ci = __ldcg(&d_partial_i[idx]);
                if (ci >= 0 && ci < vocab_size && cv > -FLT_MAX) {
                    if (cv > v1 || (cv == v1 && ci < i1)) {
                        if (ci != i1) { v2 = v1; i2 = i1; }
                        v1 = cv; i1 = ci;
                    } else if (ci != i1 && (cv > v2 || (cv == v2 && ci < i2))) {
                        v2 = cv; i2 = ci;
                    }
                }
            }
            warp_top2_margin(v1, i1, v2, i2);
        }
        if (lane == 0) {
            const float margin = v1 - v2;
            if (out_best_id)    *out_best_id    = (i1 < vocab_size) ? i1 : 0;
            if (out_margin)     *out_margin     = margin;
            if (out_platt_prob) *out_platt_prob = sigmoid_f32(fmaf(platt_a, margin, platt_b));
        }
    }
    BE_PDL_TAIL();
}

/* =========================================================================================
 * SUITE 4: 27L Native Vision (ViT) + 2x2 Spatial Merger + 3D M-RoPE [12, 10, 10]
 *          (Zero Host Syncs Across All 27 Layers + Tensor Core FlashAttention & GEMMs!)
 * ========================================================================================= */

static constexpr int   kVitHidden        = 1152;
static constexpr int   kVitHeads         = 16;
static constexpr int   kVitHeadDim       = 72;
static constexpr int   kVitInter         = 4304;
static constexpr int   kVitPosEdge       = 128;
static constexpr int   kVitMergerInter   = 4608; /* 1152 * 4 */
static constexpr int   kVitOutHidden     = 3072;
static constexpr float kVitNormEps       = 1.0e-5f;

/* Patch Im2Col [3, H, W] -> [gh * gw, 768] (3 * 16 * 16 = 768 BF16) */
__global__ __launch_bounds__(256, 4) void k_hybrid_vit_patch_im2col_16x16(
    const float*   __restrict__ rgb_chw,     /* [3, H, W] FP32 normalized pixels */
    __nv_bfloat16* __restrict__ patches_out, /* [gh * gw, 768] */
    int gh, int gw)
{
    BE_PDL_ENTRY();
    const int p = blockIdx.x;
    if (p >= gh * gw) return;
    const int py = (p / gw) * 16;
    const int px = (p % gw) * 16;
    const int H  = gh * 16;
    const int W  = gw * 16;
    __nv_bfloat16* dst = patches_out + static_cast<size_t>(p) * 768ULL;

    for (int idx = threadIdx.x; idx < 768; idx += 256) {
        const int ch = idx >> 8;        /* 0..2 */
        const int rem = idx & 255;
        const int ky = rem >> 4;        /* 0..15 */
        const int kx = rem & 15;        /* 0..15 */
        const float v = rgb_chw[(static_cast<size_t>(ch) * H + (py + ky)) * W + (px + kx)];
        dst[idx] = f32_to_bf16_rn_exact(v);
    }
    BE_PDL_TAIL();
}

/* PyTorch-Exact Bilinear 128x128 Position Embedding Interpolation + Patch Bias Add */
__global__ __launch_bounds__(256, 4) void k_hybrid_vit_pos_interp_add(
    __nv_bfloat16*       __restrict__ hidden,  /* [gh * gw, 1152] in/out */
    const __nv_bfloat16* __restrict__ patch_b, /* [1152] */
    const __nv_bfloat16* __restrict__ pos_emb, /* [16385, 1152] (row 0 = CLS, rows 1..16384 = 128x128) */
    int gh, int gw)
{
    BE_PDL_ENTRY();
    const int p = blockIdx.x;
    if (gh <= 0 || gw <= 0 || p >= gh * gw) return;
    __nv_bfloat16* dst = hidden + static_cast<size_t>(p) * kVitHidden;

    if (!pos_emb) {
        for (int d = threadIdx.x; d < kVitHidden; d += 256) {
            const float h = bf16_to_f32_exact(dst[d]) + (patch_b ? bf16_to_f32_exact(__ldg(&patch_b[d])) : 0.0f);
            dst[d] = f32_to_bf16_rn_exact(h);
        }
        BE_PDL_TAIL();
        return;
    }

    const int r = p / gw;
    const int c = p - r * gw;

    const float sy = static_cast<float>(kVitPosEdge) / (static_cast<float>(gh) + 0.1f);
    const float sx = static_cast<float>(kVitPosEdge) / (static_cast<float>(gw) + 0.1f);
    float fy = (static_cast<float>(r) + 0.5f) * sy - 0.5f;
    float fx = (static_cast<float>(c) + 0.5f) * sx - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(kVitPosEdge - 1));
    fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(kVitPosEdge - 1));

    const int y0 = static_cast<int>(floorf(fy));
    const int x0 = static_cast<int>(floorf(fx));
    const int y1 = min(y0 + 1, kVitPosEdge - 1);
    const int x1 = min(x0 + 1, kVitPosEdge - 1);
    const float wy = fy - static_cast<float>(y0);
    const float wx = fx - static_cast<float>(x0);
    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const __nv_bfloat16* p00 = pos_emb + static_cast<size_t>(1 + y0 * kVitPosEdge + x0) * kVitHidden;
    const __nv_bfloat16* p01 = pos_emb + static_cast<size_t>(1 + y0 * kVitPosEdge + x1) * kVitHidden;
    const __nv_bfloat16* p10 = pos_emb + static_cast<size_t>(1 + y1 * kVitPosEdge + x0) * kVitHidden;
    const __nv_bfloat16* p11 = pos_emb + static_cast<size_t>(1 + y1 * kVitPosEdge + x1) * kVitHidden;

    for (int d = threadIdx.x; d < kVitHidden; d += 256) {
        const float interp =
            w00 * bf16_to_f32_exact(__ldg(&p00[d])) +
            w01 * bf16_to_f32_exact(__ldg(&p01[d])) +
            w10 * bf16_to_f32_exact(__ldg(&p10[d])) +
            w11 * bf16_to_f32_exact(__ldg(&p11[d]));
        const float h = bf16_to_f32_exact(dst[d]) + (patch_b ? bf16_to_f32_exact(__ldg(&patch_b[d])) : 0.0f);
        dst[d] = f32_to_bf16_rn_exact(round_bf16_f32(h) + round_bf16_f32(interp));
    }
    BE_PDL_TAIL();
}

/* Exact FP32 LayerNorm on [N_rows, D] */
__global__ __launch_bounds__(256, 4) void k_hybrid_vit_layernorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16*       __restrict__ out,
    int N_rows, int D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float sm_m[8], sm_v[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= N_rows) return;

    const __nv_bfloat16* xr = x   + static_cast<size_t>(row) * D;
    __nv_bfloat16*       yr = out + static_cast<size_t>(row) * D;

    float s = 0.0f;
    for (int d = tid; d < D; d += 256) s += bf16_to_f32_exact(xr[d]);
    s = warp_reduce_sum(s);
    if (lane == 0) sm_m[warp] = s;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_reduce_sum((lane < 8) ? sm_m[lane] : 0.0f);
        if (lane == 0) sm_m[0] = tot / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = sm_m[0];

    float vs = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float df = bf16_to_f32_exact(xr[d]) - mean;
        vs = fmaf(df, df, vs);
    }
    vs = warp_reduce_sum(vs);
    if (lane == 0) sm_v[warp] = vs;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_reduce_sum((lane < 8) ? sm_v[lane] : 0.0f);
        if (lane == 0) sm_v[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm_v[0];

    for (int d = tid; d < D; d += 256) {
        const float xn = (bf16_to_f32_exact(xr[d]) - mean) * inv;
        const float y  = fmaf(xn, bf16_to_f32_exact(__ldg(&w[d])), bf16_to_f32_exact(__ldg(&b[d])));
        yr[d] = f32_to_bf16_rn_exact(y);
    }
    BE_PDL_TAIL();
}

/* Native Blackwell `mma.m16n8k16.bf16` Tensor Core GEMM (64x64x32) with Mega-Fused Epilogues!
 *   EPI_MODE == 0: Y = A @ W^T + bias
 *   EPI_MODE == 1: Y = GELU_erf(A @ W^T + bias)
 *   EPI_MODE == 2: Y = Residual + round_bf16(A @ W^T + bias)
 *   Handles arbitrary M, N, K (K multiple of 16, N any integer)! Zero LDGSTS, zero spills! */
template <int EPI_MODE>
__global__ __launch_bounds__(128, 3) void k_hybrid_bf16_tc_gemm_epilogue(
    const __nv_bfloat16* __restrict__ A,        /* [M, K] */
    const __nv_bfloat16* __restrict__ W,        /* [N, K] */
    const __nv_bfloat16* __restrict__ bias,     /* [N] nullable */
    const __nv_bfloat16* __restrict__ residual, /* [M, N] nullable (used when EPI_MODE == 2) */
    __nv_bfloat16*       __restrict__ Y,        /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t sA[64][40];
    __shared__ __align__(16) uint16_t sB[64][40];

    const uint32_t bm = blockIdx.y * 64u;
    const uint32_t bn = blockIdx.x * 64u;
    if (bm >= M || bn >= N) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u; /* 0..3 */
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1u;/* 0..1 (32 M-rows) */
    const uint32_t wn   = warp & 1u; /* 0..1 (32 N-cols) */
    const uint32_t g    = lane >> 2u;/* 0..7 */
    const uint32_t t    = lane & 3u; /* 0..3 */

    float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            c0[ms][ns] = 0.0f; c1[ms][ns] = 0.0f; c2[ms][ns] = 0.0f; c3[ms][ns] = 0.0f;
        }
    }

    const uint32_t lr  = tid >> 1u;        /* 0..63 */
    const uint32_t lc8 = (tid & 1u) << 4u; /* 0 or 16 (in BF16 elements = 8 or 16? Wait: uint4 = 8 BF16!) */

    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        const uint32_t cur_k = (K - k0 < 32u) ? (K - k0) : 32u;
        /* Load 64 x 32 BF16 = 256 uint4s (2 uint4s per thread across 128 threads!) */
        #pragma unroll
        for (uint32_t rep = 0u; rep < 2u; ++rep) {
            const uint32_t idx  = tid + rep * 128u;
            const uint32_t r    = idx >> 2u;        /* 0..63 */
            const uint32_t c_el = (idx & 3u) << 3u; /* 0, 8, 16, 24 */
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (bm + r < M && c_el < cur_k) {
                const uint16_t* ap = reinterpret_cast<const uint16_t*>(A + static_cast<size_t>(bm + r) * K + k0 + c_el);
                if (((reinterpret_cast<uintptr_t>(ap) & 15ULL) == 0ULL) && (c_el + 8u <= cur_k)) {
                    av = __ldg(reinterpret_cast<const uint4*>(ap));
                } else {
                    const uint32_t p0 = (c_el + 0u < cur_k ? static_cast<uint32_t>(ap[0]) : 0u) |
                                        ((c_el + 1u < cur_k ? static_cast<uint32_t>(ap[1]) : 0u) << 16u);
                    const uint32_t p1 = (c_el + 2u < cur_k ? static_cast<uint32_t>(ap[2]) : 0u) |
                                        ((c_el + 3u < cur_k ? static_cast<uint32_t>(ap[3]) : 0u) << 16u);
                    const uint32_t p2 = (c_el + 4u < cur_k ? static_cast<uint32_t>(ap[4]) : 0u) |
                                        ((c_el + 5u < cur_k ? static_cast<uint32_t>(ap[5]) : 0u) << 16u);
                    const uint32_t p3 = (c_el + 6u < cur_k ? static_cast<uint32_t>(ap[6]) : 0u) |
                                        ((c_el + 7u < cur_k ? static_cast<uint32_t>(ap[7]) : 0u) << 16u);
                    av = make_uint4(p0, p1, p2, p3);
                }
            }
            *reinterpret_cast<uint4*>(&sA[r][c_el]) = av;

            uint4 bv = make_uint4(0u, 0u, 0u, 0u);
            if (bn + r < N && c_el < cur_k) {
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(bn + r) * K + k0 + c_el);
                if (((reinterpret_cast<uintptr_t>(bp) & 15ULL) == 0ULL) && (c_el + 8u <= cur_k)) {
                    bv = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(bp), 0ULL);
                } else {
                    const uint32_t p0 = (c_el + 0u < cur_k ? static_cast<uint32_t>(bp[0]) : 0u) |
                                        ((c_el + 1u < cur_k ? static_cast<uint32_t>(bp[1]) : 0u) << 16u);
                    const uint32_t p1 = (c_el + 2u < cur_k ? static_cast<uint32_t>(bp[2]) : 0u) |
                                        ((c_el + 3u < cur_k ? static_cast<uint32_t>(bp[3]) : 0u) << 16u);
                    const uint32_t p2 = (c_el + 4u < cur_k ? static_cast<uint32_t>(bp[4]) : 0u) |
                                        ((c_el + 5u < cur_k ? static_cast<uint32_t>(bp[5]) : 0u) << 16u);
                    const uint32_t p3 = (c_el + 6u < cur_k ? static_cast<uint32_t>(bp[6]) : 0u) |
                                        ((c_el + 7u < cur_k ? static_cast<uint32_t>(bp[7]) : 0u) << 16u);
                    bv = make_uint4(p0, p1, p2, p3);
                }
            }
            *reinterpret_cast<uint4*>(&sB[r][c_el]) = bv;
        }
        (void)lr; (void)lc8;
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t ko = ks * 16u;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (uint32_t ms = 0u; ms < 2u; ++ms) {
                const uint32_t r0 = wm * 32u + ms * 16u + g;
                const uint32_t r1 = r0 + 8u;
                a0[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][ko + t * 2u]);
                a1[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][ko + t * 2u]);
                a2[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][ko + t * 2u + 8u]);
                a3[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][ko + t * 2u + 8u]);
            }
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t rn = wn * 32u + ns * 8u + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][ko + t * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][ko + t * 2u + 8u]);
                mma_m16n8k16_bf16(c0[0][ns], c1[0][ns], c2[0][ns], c3[0][ns], a0[0], a1[0], a2[0], a3[0], b0, b1);
                mma_m16n8k16_bf16(c0[1][ns], c1[1][ns], c2[1][ns], c3[1][ns], a0[1], a1[1], a2[1], a3[1], b0, b1);
            }
        }
        __syncthreads();
    }

    auto write_epilogue = [&](uint32_t r, uint32_t c, float acc) {
        if (r >= M || c >= N) return;
        const size_t off = static_cast<size_t>(r) * N + c;
        const float b = bias ? bf16_to_f32_exact(__ldg(&bias[c])) : 0.0f;
        float v = round_bf16_f32(acc) + b;
        if constexpr (EPI_MODE == 1) {
            v = gelu_erf_f32(v);
        } else if constexpr (EPI_MODE == 2) {
            const float res = residual ? bf16_to_f32_exact(residual[off]) : 0.0f;
            v = res + round_bf16_f32(v);
        }
        Y[off] = f32_to_bf16_rn_exact(v);
    };

    #pragma unroll
    for (uint32_t ms = 0u; ms < 2u; ++ms) {
        const uint32_t r0 = bm + wm * 32u + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t cc0 = bn + wn * 32u + ns * 8u + t * 2u;
            write_epilogue(r0, cc0,      c0[ms][ns]);
            write_epilogue(r0, cc0 + 1u, c1[ms][ns]);
            write_epilogue(r1, cc0,      c2[ms][ns]);
            write_epilogue(r1, cc0 + 1u, c3[ms][ns]);
        }
    }
    BE_PDL_TAIL();
}

/* Optional Fused 2D Axial RoPE on Q & K [gh * gw, 16, 72] (18 height pairs + 18 width pairs = 72 dims!) */
__global__ __launch_bounds__(256, 4) void k_hybrid_vit_2d_axial_rope_h72(
    __nv_bfloat16* __restrict__ Q, /* [gh * gw, 1152] */
    __nv_bfloat16* __restrict__ K, /* [gh * gw, 1152] */
    int gh, int gw, float ln_rope_theta)
{
    BE_PDL_ENTRY();
    const int p = blockIdx.x;
    if (p >= gh * gw) return;
    const int row = p / gw;
    const int col = p - row * gw;

    /* 16 heads * 36 pairs = 576 pairs per patch */
    for (int hp = threadIdx.x; hp < kVitHeads * 36; hp += 256) {
        const int h    = hp / 36;
        const int pair = hp - h * 36;
        const bool is_w = (pair >= 18);
        const int sub_p = is_w ? (pair - 18) : pair;
        const float pos = static_cast<float>(is_w ? col : row);
        const float inv_f = expf(-static_cast<float>(2 * sub_p) * (1.0f / 36.0f) * ln_rope_theta);
        float s = 0.0f, c = 1.0f;
        be_sincosf_zerostack(pos * inv_f, &s, &c);

        const size_t base = static_cast<size_t>(p) * kVitHidden + h * kVitHeadDim + sub_p + (is_w ? 36 : 0);
        /* Rotate-half within each 36-dim axial subspace ([0..17] paired with [18..35]) */
        {
            const float q0 = bf16_to_f32_exact(Q[base]);
            const float q1 = bf16_to_f32_exact(Q[base + 18]);
            Q[base]      = f32_to_bf16_rn_exact(q0 * c - q1 * s);
            Q[base + 18] = f32_to_bf16_rn_exact(q1 * c + q0 * s);
        }
        {
            const float k0 = bf16_to_f32_exact(K[base]);
            const float k1 = bf16_to_f32_exact(K[base + 18]);
            K[base]      = f32_to_bf16_rn_exact(k0 * c - k1 * s);
            K[base + 18] = f32_to_bf16_rn_exact(k1 * c + k0 * s);
        }
    }
    BE_PDL_TAIL();
}

/* Tensor-Core FlashAttention-2 for Bidirectional ViT (`16` heads x `head_dim = 72`, padded to `80` in SMEM!)
 *   Grid: ((seq_len + 63) / 64, 16), Block: 128 threads (4 warps = 64 queries/CTA, BN_KV = 16 keys/step)
 *   Register-resident `P[16, 16]` directly feeds `mma_m16n8k16_bf16` (0 SMEM P-spill, 0 LDGSTS, 0 spills!) */
__global__ __launch_bounds__(128, 2) void k_hybrid_vit_flash_sdpa_h72_tc(
    const __nv_bfloat16* __restrict__ Q, /* [seq_len, 16 * 72] */
    const __nv_bfloat16* __restrict__ K, /* [seq_len, 16 * 72] */
    const __nv_bfloat16* __restrict__ V, /* [seq_len, 16 * 72] */
    __nv_bfloat16*       __restrict__ O, /* [seq_len, 16 * 72] */
    int seq_len)
{
    BE_PDL_ENTRY();
    constexpr float kScale = 0.11785113019775793f; /* 1 / sqrt(72) */
    __shared__ __align__(16) uint16_t sm_q[64][88];
    __shared__ __align__(16) uint16_t sm_k[16][88];
    __shared__ __align__(16) uint16_t sm_v[16][80];

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5; /* 0..3 -> 16 queries/warp */
    const int lane  = tid & 31;
    const int g     = lane >> 2;/* 0..7 */
    const int t     = lane & 3; /* 0..3 */
    const int h     = blockIdx.y;
    const int q_cta = blockIdx.x * 64;
    const int h_off = h * kVitHeadDim;

    /* Cooperative preload Q[64, 72] -> sm_q[64, 80] (zero-padded cols 72..79) -> warp registers! */
    for (int idx = tid; idx < 64 * 80; idx += 128) {
        const int qr = idx / 80;
        const int qc = idx - qr * 80;
        uint16_t val = 0u;
        if (q_cta + qr < seq_len && qc < kVitHeadDim) {
            const __nv_bfloat16 b = __ldg(&Q[static_cast<size_t>(q_cta + qr) * kVitHidden + h_off + qc]);
            val = *reinterpret_cast<const uint16_t*>(&b);
        }
        sm_q[qr][qc] = val;
    }
    __syncthreads();

    uint32_t q_a0[5], q_a1[5], q_a2[5], q_a3[5];
    const int qr0 = warp * 16 + g;
    const int qr1 = qr0 + 8;
    #pragma unroll
    for (int kd = 0; kd < 5; ++kd) {
        const int ko = kd * 16;
        q_a0[kd] = *reinterpret_cast<const uint32_t*>(&sm_q[qr0][ko + t * 2]);
        q_a1[kd] = *reinterpret_cast<const uint32_t*>(&sm_q[qr1][ko + t * 2]);
        q_a2[kd] = *reinterpret_cast<const uint32_t*>(&sm_q[qr0][ko + t * 2 + 8]);
        q_a3[kd] = *reinterpret_cast<const uint32_t*>(&sm_q[qr1][ko + t * 2 + 8]);
    }
    __syncthreads();

    float o0[9], o1[9], o2[9], o3[9];
    #pragma unroll
    for (int dd = 0; dd < 9; ++dd) {
        o0[dd] = 0.0f; o1[dd] = 0.0f; o2[dd] = 0.0f; o3[dd] = 0.0f;
    }
    float m_max0 = -1.0e30f, m_max1 = -1.0e30f;
    float l_sum0 = 0.0f,     l_sum1 = 0.0f;

    for (int k_base = 0; k_base < seq_len; k_base += 16) {
        const int bn = min(16, seq_len - k_base);
        for (int idx = tid; idx < 16 * 80; idx += 128) {
            const int kr = idx / 80;
            const int kc = idx - kr * 80;
            uint16_t kval = 0u, vval = 0u;
            if (kr < bn && kc < kVitHeadDim) {
                const size_t goff = static_cast<size_t>(k_base + kr) * kVitHidden + h_off + kc;
                const __nv_bfloat16 kb = __ldg(&K[goff]);
                const __nv_bfloat16 vb = __ldg(&V[goff]);
                kval = *reinterpret_cast<const uint16_t*>(&kb);
                vval = *reinterpret_cast<const uint16_t*>(&vb);
            }
            sm_k[kr][kc] = kval;
            if (kc < 72) sm_v[kr][kc] = vval;
        }
        __syncthreads();

        /* 1. Tensor Core S[16, 16] = Q[16, 80] @ K[16, 80]^T (2 N-tiles of 8 x 5 K-tiles of 16) */
        float s0[2] = {0.0f, 0.0f}, s1[2] = {0.0f, 0.0f};
        float s2[2] = {0.0f, 0.0f}, s3[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int kr = ns * 8 + g;
            #pragma unroll
            for (int kd = 0; kd < 5; ++kd) {
                const int ko = kd * 16;
                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][ko + t * 2]);
                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][ko + t * 2 + 8]);
                mma_m16n8k16_bf16(s0[ns], s1[ns], s2[ns], s3[ns],
                                  q_a0[kd], q_a1[kd], q_a2[kd], q_a3[kd], kb0, kb1);
            }
            const int c0_k = ns * 8 + t * 2 + 0;
            const int c1_k = ns * 8 + t * 2 + 1;
            s0[ns] = (c0_k < bn) ? (s0[ns] * kScale) : -1.0e30f;
            s1[ns] = (c1_k < bn) ? (s1[ns] * kScale) : -1.0e30f;
            s2[ns] = (c0_k < bn) ? (s2[ns] * kScale) : -1.0e30f;
            s3[ns] = (c1_k < bn) ? (s3[ns] * kScale) : -1.0e30f;
        }

        /* 2. Online Softmax across the 4 threads of each MMA row (`t = 0..3`) */
        float rmax0 = fmaxf(fmaxf(s0[0], s1[0]), fmaxf(s0[1], s1[1]));
        float rmax1 = fmaxf(fmaxf(s2[0], s3[0]), fmaxf(s2[1], s3[1]));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float m_new0 = fmaxf(m_max0, rmax0);
        const float m_new1 = fmaxf(m_max1, rmax1);
        const float alpha0 = expf(m_max0 - m_new0);
        const float alpha1 = expf(m_max1 - m_new1);

        const float p00 = expf(s0[0] - m_new0), p01 = expf(s1[0] - m_new0);
        const float p10 = expf(s0[1] - m_new0), p11 = expf(s1[1] - m_new0);
        const float p20 = expf(s2[0] - m_new1), p21 = expf(s3[0] - m_new1);
        const float p30 = expf(s2[1] - m_new1), p31 = expf(s3[1] - m_new1);

        float psum0 = (p00 + p01) + (p10 + p11);
        float psum1 = (p20 + p21) + (p30 + p31);
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);

        l_sum0 = fmaf(l_sum0, alpha0, psum0);
        l_sum1 = fmaf(l_sum1, alpha1, psum1);
        m_max0 = m_new0;
        m_max1 = m_new1;

        #pragma unroll
        for (int dd = 0; dd < 9; ++dd) {
            o0[dd] *= alpha0; o1[dd] *= alpha0;
            o2[dd] *= alpha1; o3[dd] *= alpha1;
        }

        /* 3. Tensor Core O[16, 72] += (P_hi + P_lo)[16, 16] @ V[16, 72] (Ozaki 2-pass P -> 14-bit precision!) */
        uint32_t pa0_hi, pa0_lo, pa1_hi, pa1_lo, pa2_hi, pa2_lo, pa3_hi, pa3_lo;
        ozaki_split_bf16_hilo(p00, p01, pa0_hi, pa0_lo);
        ozaki_split_bf16_hilo(p20, p21, pa1_hi, pa1_lo);
        ozaki_split_bf16_hilo(p10, p11, pa2_hi, pa2_lo);
        ozaki_split_bf16_hilo(p30, p31, pa3_hi, pa3_lo);

        const int vk0 = t * 2;
        const int vk1 = vk0 + 8;
        #pragma unroll
        for (int dd = 0; dd < 9; ++dd) {
            const int vc = dd * 8 + g;
            const uint32_t vb0 = static_cast<uint32_t>(sm_v[vk0][vc]) |
                                 (static_cast<uint32_t>(sm_v[vk0 + 1][vc]) << 16);
            const uint32_t vb1 = static_cast<uint32_t>(sm_v[vk1][vc]) |
                                 (static_cast<uint32_t>(sm_v[vk1 + 1][vc]) << 16);
            mma_m16n8k16_bf16(o0[dd], o1[dd], o2[dd], o3[dd], pa0_hi, pa1_hi, pa2_hi, pa3_hi, vb0, vb1);
            mma_m16n8k16_bf16(o0[dd], o1[dd], o2[dd], o3[dd], pa0_lo, pa1_lo, pa2_lo, pa3_lo, vb0, vb1);
        }
        __syncthreads();
    }

    const float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
    const float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    const int gq0 = q_cta + qr0;
    const int gq1 = q_cta + qr1;
    #pragma unroll
    for (int dd = 0; dd < 9; ++dd) {
        const int dc0 = dd * 8 + t * 2;
        if (gq0 < seq_len) {
            __nv_bfloat16* op0 = O + static_cast<size_t>(gq0) * kVitHidden + h_off + dc0;
            op0[0] = f32_to_bf16_rn_exact(o0[dd] * inv0);
            op0[1] = f32_to_bf16_rn_exact(o1[dd] * inv0);
        }
        if (gq1 < seq_len) {
            __nv_bfloat16* op1 = O + static_cast<size_t>(gq1) * kVitHidden + h_off + dc0;
            op1[0] = f32_to_bf16_rn_exact(o2[dd] * inv1);
            op1[1] = f32_to_bf16_rn_exact(o3[dd] * inv1);
        }
    }
    BE_PDL_TAIL();
}

/* Mega-Fused Perceive RMSNorm(1152, 1e-5) + 2x2 Spatial Patch Merger Im2Col:
 *   Reads [gh * gw, 1152], RMSNorms all 4 patches of each 2x2 spatial cell in 1 CTA,
 *   and writes [(gh/2)*(gw/2), 4608] in exact PyTorch Conv2d(1152, 4608, k=2, s=2) layout! */
__global__ __launch_bounds__(256, 3) void k_hybrid_vit_rmsnorm_im2col_2x2_megakernel(
    const __nv_bfloat16* __restrict__ src,     /* [gh * gw, 1152] */
    const __nv_bfloat16* __restrict__ norm_w,  /* [1152] */
    __nv_bfloat16*       __restrict__ dst_2x2, /* [(gh/2)*(gw/2), 4608] */
    int gh, int gw, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float sm[4][8];
    const int cell = blockIdx.x;
    const int rows = gh >> 1;
    const int cw   = gw >> 1;
    if (cell >= rows * cw) return;

    const int mr   = cell / cw;
    const int mc   = cell - mr * cw;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const __nv_bfloat16* p[4] = {
        src + static_cast<size_t>((2 * mr + 0) * gw + (2 * mc + 0)) * kVitHidden,
        src + static_cast<size_t>((2 * mr + 0) * gw + (2 * mc + 1)) * kVitHidden,
        src + static_cast<size_t>((2 * mr + 1) * gw + (2 * mc + 0)) * kVitHidden,
        src + static_cast<size_t>((2 * mr + 1) * gw + (2 * mc + 1)) * kVitHidden
    };

    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int d = tid; d < kVitHidden; d += 256) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = bf16_to_f32_exact(p[k][d]);
            sq[k] = fmaf(v, v, sq[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float ws = warp_reduce_sum(sq[k]);
        if (lane == 0) sm[k][warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float tot = warp_reduce_sum((lane < 8) ? sm[k][lane] : 0.0f);
            if (lane == 0) sm[k][0] = rsqrtf(tot * (1.0f / static_cast<float>(kVitHidden)) + eps);
        }
    }
    __syncthreads();

    const float inv0 = sm[0][0], inv1 = sm[1][0], inv2 = sm[2][0], inv3 = sm[3][0];
    __nv_bfloat16* dr = dst_2x2 + static_cast<size_t>(cell) * kVitMergerInter;
    for (int c = tid; c < kVitHidden; c += 256) {
        const float w = bf16_to_f32_exact(__ldg(&norm_w[c]));
        dr[c * 4 + 0] = f32_to_bf16_rn_exact(bf16_to_f32_exact(p[0][c]) * inv0 * w);
        dr[c * 4 + 1] = f32_to_bf16_rn_exact(bf16_to_f32_exact(p[1][c]) * inv1 * w);
        dr[c * 4 + 2] = f32_to_bf16_rn_exact(bf16_to_f32_exact(p[2][c]) * inv2 * w);
        dr[c * 4 + 3] = f32_to_bf16_rn_exact(bf16_to_f32_exact(p[3][c]) * inv3 * w);
    }
    BE_PDL_TAIL();
}

/* Perceive Stage 3: Append learned `image_newline [3072]` at the end of each merged row!
 *   512x384 -> gh=24, gw=32 (768 patches) -> rows=12, cw=16 (192 merged) + 12 newlines = 204 visual tokens! */
__global__ __launch_bounds__(256, 4) void k_hybrid_vit_append_newline(
    const __nv_bfloat16* __restrict__ proj2_out, /* [rows * cw, 3072] */
    const __nv_bfloat16* __restrict__ newline_v, /* [3072] */
    __nv_bfloat16*       __restrict__ out_tokens,/* [rows * (cw + 1), 3072] */
    int rows, int cw)
{
    BE_PDL_ENTRY();
    const int cols = cw + 1;
    const int tok  = blockIdx.x;
    if (tok >= rows * cols) return;
    const int r = tok / cols;
    const int c = tok - r * cols;
    __nv_bfloat16* dst = out_tokens + static_cast<size_t>(tok) * kVitOutHidden;
    if (c == cw) {
        for (int d = threadIdx.x; d < kVitOutHidden; d += 256) dst[d] = __ldg(&newline_v[d]);
    } else {
        const __nv_bfloat16* src = proj2_out + static_cast<size_t>(r * cw + c) * kVitOutHidden;
        for (int d = threadIdx.x; d < kVitOutHidden; d += 256) dst[d] = src[d];
    }
    BE_PDL_TAIL();
}

struct HybridVitLayerWeights {
    const __nv_bfloat16 *ln1_w, *ln1_b;
    const __nv_bfloat16 *q_w, *q_b;
    const __nv_bfloat16 *k_w, *k_b;
    const __nv_bfloat16 *v_w, *v_b;
    const __nv_bfloat16 *o_w, *o_b;
    const __nv_bfloat16 *ln2_w, *ln2_b;
    const __nv_bfloat16 *fc1_w, *fc1_b;
    const __nv_bfloat16 *fc2_w, *fc2_b;
};

struct HybridVit27Weights {
    const __nv_bfloat16 *patch_w, *patch_b; /* [1152, 768], [1152] */
    const __nv_bfloat16 *pos_emb;           /* [16385, 1152] */
    HybridVitLayerWeights layers[27];
    const __nv_bfloat16 *perceive_norm_w;   /* [1152] */
    const __nv_bfloat16 *proj0_w, *proj0_b; /* [4608, 4608], [4608] */
    const __nv_bfloat16 *proj2_w, *proj2_b; /* [3072, 4608], [3072] */
    const __nv_bfloat16 *image_newline;     /* [3072] */
};

struct HybridVitWorkspace {
    __nv_bfloat16 *d_patches = nullptr; /* [max_p, 768] */
    __nv_bfloat16 *d_h       = nullptr; /* [max_p, 1152] */
    __nv_bfloat16 *d_ln      = nullptr; /* [max_p, 1152] */
    __nv_bfloat16 *d_q       = nullptr; /* [max_p, 1152] */
    __nv_bfloat16 *d_k       = nullptr; /* [max_p, 1152] */
    __nv_bfloat16 *d_v       = nullptr; /* [max_p, 1152] */
    __nv_bfloat16 *d_attn    = nullptr; /* [max_p, 1152] */
    __nv_bfloat16 *d_mlp     = nullptr; /* [max_p, 4608] (reused for FC1 [4304] & perceive [4608]!) */
    __nv_bfloat16 *d_merg    = nullptr; /* [max_p / 4, 4608] */
    __nv_bfloat16 *d_proj2   = nullptr; /* [max_p / 4, 3072] */

    bool alloc(int max_patches) {
        free_all();
        auto ok = [](cudaError_t e) { return e == cudaSuccess; };
        const size_t mp = static_cast<size_t>(max_patches);
        const size_t mc = (mp + 3ULL) / 4ULL;
        bool good = true;
        good &= ok(cudaMalloc(&d_patches, mp * 768ULL  * 2ULL));
        good &= ok(cudaMalloc(&d_h,       mp * 1152ULL * 2ULL));
        good &= ok(cudaMalloc(&d_ln,      mp * 1152ULL * 2ULL));
        good &= ok(cudaMalloc(&d_q,       mp * 1152ULL * 2ULL));
        good &= ok(cudaMalloc(&d_k,       mp * 1152ULL * 2ULL));
        good &= ok(cudaMalloc(&d_v,       mp * 1152ULL * 2ULL));
        good &= ok(cudaMalloc(&d_attn,    mp * 1152ULL * 2ULL));
        good &= ok(cudaMalloc(&d_mlp,     mp * 4608ULL * 2ULL));
        good &= ok(cudaMalloc(&d_merg,    mc * 4608ULL * 2ULL));
        good &= ok(cudaMalloc(&d_proj2,   mc * 3072ULL * 2ULL));
        if (!good) free_all();
        return good;
    }

    void free_all() {
        auto fp = [](__nv_bfloat16*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_proj2); fp(d_merg); fp(d_mlp); fp(d_attn); fp(d_v); fp(d_k); fp(d_q); fp(d_ln); fp(d_h); fp(d_patches);
    }
};

/* Runs Full 27-Layer Native ViT + 2x2 Spatial Merger with ZERO Host Syncs! */
inline void launch_hybrid_vit_27l_full(
    const float*             d_rgb_chw, /* [3, gh*16, gw*16] */
    const HybridVit27Weights& w,
    HybridVitWorkspace&      ws,
    __nv_bfloat16*           d_out_visual_tokens, /* [(gh/2) * (gw/2 + 1), 3072] */
    int gh, int gw, int num_layers, bool use_2d_rope, cudaStream_t stream)
{
    const int n_p   = gh * gw;
    const int rows  = gh >> 1;
    const int cw    = gw >> 1;
    const int n_m   = rows * cw;
    const uint32_t gm_p = static_cast<uint32_t>((n_p + 63) / 64);
    const uint32_t gm_m = static_cast<uint32_t>((n_m + 63) / 64);

    be_launch_pdl(stream, dim3(n_p), dim3(256), 0, true,
        k_hybrid_vit_patch_im2col_16x16, d_rgb_chw, ws.d_patches, gh, gw);
    be_launch_pdl(stream, dim3((kVitHidden + 63) / 64, gm_p), dim3(128), 0, true,
        k_hybrid_bf16_tc_gemm_epilogue<0>, ws.d_patches, w.patch_w, static_cast<const __nv_bfloat16*>(nullptr),
        static_cast<const __nv_bfloat16*>(nullptr), ws.d_h, static_cast<uint32_t>(n_p), static_cast<uint32_t>(kVitHidden), 768u);
    be_launch_pdl(stream, dim3(n_p), dim3(256), 0, true,
        k_hybrid_vit_pos_interp_add, ws.d_h, w.patch_b, w.pos_emb, gh, gw);

    for (int L = 0; L < num_layers; ++L) {
        const auto& lw = w.layers[L];
        be_launch_pdl(stream, dim3(n_p), dim3(256), 0, true,
            k_hybrid_vit_layernorm_bf16, ws.d_h, lw.ln1_w, lw.ln1_b, ws.d_ln, n_p, kVitHidden, kVitNormEps);

        be_launch_pdl(stream, dim3((kVitHidden + 63) / 64, gm_p), dim3(128), 0, true,
            k_hybrid_bf16_tc_gemm_epilogue<0>, ws.d_ln, lw.q_w, lw.q_b,
            static_cast<const __nv_bfloat16*>(nullptr), ws.d_q, static_cast<uint32_t>(n_p), 1152u, 1152u);
        be_launch_pdl(stream, dim3((kVitHidden + 63) / 64, gm_p), dim3(128), 0, true,
            k_hybrid_bf16_tc_gemm_epilogue<0>, ws.d_ln, lw.k_w, lw.k_b,
            static_cast<const __nv_bfloat16*>(nullptr), ws.d_k, static_cast<uint32_t>(n_p), 1152u, 1152u);
        be_launch_pdl(stream, dim3((kVitHidden + 63) / 64, gm_p), dim3(128), 0, true,
            k_hybrid_bf16_tc_gemm_epilogue<0>, ws.d_ln, lw.v_w, lw.v_b,
            static_cast<const __nv_bfloat16*>(nullptr), ws.d_v, static_cast<uint32_t>(n_p), 1152u, 1152u);

        if (use_2d_rope) {
            be_launch_pdl(stream, dim3(n_p), dim3(256), 0, true,
                k_hybrid_vit_2d_axial_rope_h72, ws.d_q, ws.d_k, gh, gw, 9.21034037f /* ln(10000) */);
        }

        be_launch_pdl(stream, dim3(gm_p, kVitHeads), dim3(128), 0, true,
            k_hybrid_vit_flash_sdpa_h72_tc, ws.d_q, ws.d_k, ws.d_v, ws.d_attn, n_p);

        be_launch_pdl(stream, dim3((kVitHidden + 63) / 64, gm_p), dim3(128), 0, true,
            k_hybrid_bf16_tc_gemm_epilogue<2>, ws.d_attn, lw.o_w, lw.o_b, ws.d_h, ws.d_h,
            static_cast<uint32_t>(n_p), 1152u, 1152u);

        be_launch_pdl(stream, dim3(n_p), dim3(256), 0, true,
            k_hybrid_vit_layernorm_bf16, ws.d_h, lw.ln2_w, lw.ln2_b, ws.d_ln, n_p, kVitHidden, kVitNormEps);

        be_launch_pdl(stream, dim3((kVitInter + 63) / 64, gm_p), dim3(128), 0, true,
            k_hybrid_bf16_tc_gemm_epilogue<1>, ws.d_ln, lw.fc1_w, lw.fc1_b,
            static_cast<const __nv_bfloat16*>(nullptr), ws.d_mlp, static_cast<uint32_t>(n_p), 4304u, 1152u);

        be_launch_pdl(stream, dim3((kVitHidden + 63) / 64, gm_p), dim3(128), 0, true,
            k_hybrid_bf16_tc_gemm_epilogue<2>, ws.d_mlp, lw.fc2_w, lw.fc2_b, ws.d_h, ws.d_h,
            static_cast<uint32_t>(n_p), 1152u, 4304u);
    }

    /* 2x2 Spatial Merger: RMSNorm + 2x2 Im2Col -> Conv(4608->4608)+GELU -> Conv(4608->3072)+bias -> image_newline! */
    be_launch_pdl(stream, dim3(n_m), dim3(256), 0, true,
        k_hybrid_vit_rmsnorm_im2col_2x2_megakernel, ws.d_h, w.perceive_norm_w, ws.d_merg, gh, gw, kVitNormEps);
    be_launch_pdl(stream, dim3((kVitMergerInter + 63) / 64, gm_m), dim3(128), 0, true,
        k_hybrid_bf16_tc_gemm_epilogue<1>, ws.d_merg, w.proj0_w, w.proj0_b,
        static_cast<const __nv_bfloat16*>(nullptr), ws.d_mlp, static_cast<uint32_t>(n_m), 4608u, 4608u);
    be_launch_pdl(stream, dim3((kVitOutHidden + 63) / 64, gm_m), dim3(128), 0, true,
        k_hybrid_bf16_tc_gemm_epilogue<0>, ws.d_mlp, w.proj2_w, w.proj2_b,
        static_cast<const __nv_bfloat16*>(nullptr), ws.d_proj2, static_cast<uint32_t>(n_m), 3072u, 4608u);
    be_launch_pdl(stream, dim3(rows * (cw + 1)), dim3(256), 0, true,
        k_hybrid_vit_append_newline, ws.d_proj2, w.image_newline, d_out_visual_tokens, rows, cw);
}

/* =========================================================================================
 * Exact 3D Multimodal RoPE with Sections [12, 10, 10] (Temporal=12, Height=10, Width=10 pairs = 64 rotary dims)
 *   - Supports BOTH rotate-half (neox=true: pair (p, p+32)) and interleaved (neox=false: pair (2p, 2p+1))!
 *   - Contiguous section assignment: pairs [0..11] -> T, pairs [12..21] -> H, pairs [22..31] -> W!
 *   - Zero stack frame via `be_sincosf_zerostack`!
 * ========================================================================================= */
__global__ __launch_bounds__(32, 8) void k_hybrid_mrope_3d_12_10_10(
    __nv_bfloat16* __restrict__ qk_inout,   /* [M, num_heads, head_dim] (head_dim >= 64) */
    const int32_t* __restrict__ pos_thw,    /* [3, M] -> row 0: T[0..M-1], row 1: H[0..M-1], row 2: W[0..M-1] */
    int M, int num_heads, int head_dim, float ln_rope_theta, bool rotate_half_mode)
{
    BE_PDL_ENTRY();
    const int h    = blockIdx.x;
    const int m    = blockIdx.y;
    const int pair = threadIdx.x; /* 0..31 -> 32 pairs = 64 rotary dims! */
    if (h >= num_heads || m >= M || pair >= 32) return;

    int32_t coord = 0;
    if (pair < 12) {
        coord = pos_thw[0 * M + m]; /* Temporal section (12 pairs) */
    } else if (pair < 22) {
        coord = pos_thw[1 * M + m]; /* Height section   (10 pairs) */
    } else {
        coord = pos_thw[2 * M + m]; /* Width section    (10 pairs) */
    }

    const float inv_freq = expf(-static_cast<float>(2 * pair) * (1.0f / 64.0f) * ln_rope_theta);
    float s = 0.0f, c = 1.0f;
    be_sincosf_zerostack(static_cast<float>(coord) * inv_freq, &s, &c);

    __nv_bfloat16* hp = qk_inout + (static_cast<size_t>(m) * num_heads + h) * head_dim;
    const int i0 = rotate_half_mode ? pair        : (2 * pair);
    const int i1 = rotate_half_mode ? (pair + 32) : (2 * pair + 1);
    const float x0 = bf16_to_f32_exact(hp[i0]);
    const float x1 = bf16_to_f32_exact(hp[i1]);
    hp[i0] = f32_to_bf16_rn_exact(x0 * c - x1 * s);
    hp[i1] = f32_to_bf16_rn_exact(x1 * c + x0 * s);
    BE_PDL_TAIL();
}

/* =========================================================================================
 * SUITE 5: 2-Phase Chunked (`BT=64`) Blackwell Tensor-Core `m16n8k16` WY GDN Prefill
 *   - Eliminates the Qwen3.5 / Qwen3.8 scalar GDN cold-prefill bottleneck (`67.6%` of PF2048!)
 *   - Phase 1 (`k_spark_gdn_wy64_phase1_tc`): Grid = [ceil(M/64), H_v], Block = 128 (4 warps).
 *     Computes L2-normalized Q/K, non-positive cumulative decay `G[i] <= 0` (ZERO exp overflow!),
 *     Ozaki 3-pass TC `P = tril((Q @ K^T) * exp(G_i - G_j))` & `A = strict_tril(beta * (K @ K^T) * exp)`,
 *     exact FP32 block-16 `64x64` unit lower-triangular inversion `T = (I + A)^{-1}`,
 *     and Ozaki 3-pass TC `W = (T * diag(beta * exp(G))) @ K` & `U = (T * diag(beta)) @ V`.
 *   - Phase 2 (`k_spark_gdn_wy64_phase2_tc`): Grid = [ceil(D_v/32), H_v], Block = 128 (4 warps).
 *     SMEM-resident `S[128][33]` state recurrence over `BT=64` chunks via Ozaki 3-pass TC `m16n8k16`:
 *       `Delta = U - W @ S`, `Y = Q_dec @ S + P @ Delta`, `S = keep * S + K_end^T @ Delta`.
 *   - Phase 3 (`k_spark_gdn_post_rmsnorm_gate`): Grid = [M, H_v], Block = 128.
 *     Fused per-head RMSNorm + SiLU/Sigmoid output gate.
 *   - Supports odd `T = 137, 317, 1025, 4097`, GQA `H_k <= H_v`, `D_k <= 128`, `D_v <= 128`,
 *     strict single-exit `BE_PDL_ENTRY()` / `BE_PDL_TAIL()`, 0 spills, 0 stack, 0 `__half2`.
 * ========================================================================================= */

static constexpr uint32_t kSparkGdnBT     = 64u;
static constexpr uint32_t kSparkGdnMaxD   = 128u;
static constexpr uint32_t kSparkGdnLd64   = 72u; /* 144B: 16B aligned, 0-bank-conflict ldmatrix */
static constexpr uint32_t kSparkGdnLd32   = 40u; /*  80B: 16B aligned, 0-bank-conflict ldmatrix */
static constexpr uint32_t kSparkGdnLd16   = 24u; /*  48B: 16B aligned, 0-bank-conflict ldmatrix */

__device__ __forceinline__ void hyb_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void hyb_ldmatrix_x2(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void hyb_ldmatrix_x2_trans(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void hyb_split2_bf16_hilo(
    float v0, float v1, uint16_t* hi, uint16_t* lo, uint32_t idx)
{
    const uint32_t h = pack_bf16x2_u32(v0, v1);
    const float h0 = __uint_as_float(h << 16u);
    const float h1 = __uint_as_float(h & 0xFFFF0000u);
    *reinterpret_cast<uint32_t*>(&hi[idx]) = h;
    *reinterpret_cast<uint32_t*>(&lo[idx]) = pack_bf16x2_u32(__fadd_rn(v0, -h0), __fadd_rn(v1, -h1));
}

__device__ __forceinline__ void hyb_split4_bf16_hilo(
    float4 v, uint16_t* hi, uint16_t* lo, uint32_t idx)
{
    hyb_split2_bf16_hilo(v.x, v.y, hi, lo, idx + 0u);
    hyb_split2_bf16_hilo(v.z, v.w, hi, lo, idx + 2u);
}

__device__ __forceinline__ void hyb_mma3_bf16(
    float& d0, float& d1, float& d2, float& d3,
    const uint32_t (&ah)[4], const uint32_t (&al)[4],
    const uint32_t (&bh)[2], const uint32_t (&bl)[2])
{
    mma_m16n8k16_bf16(d0, d1, d2, d3, al[0], al[1], al[2], al[3], bh[0], bh[1]);
    mma_m16n8k16_bf16(d0, d1, d2, d3, ah[0], ah[1], ah[2], ah[3], bl[0], bl[1]);
    mma_m16n8k16_bf16(d0, d1, d2, d3, ah[0], ah[1], ah[2], ah[3], bh[0], bh[1]);
}

/* Phase 1: Intra-chunk L2-norm + Ozaki-3P TC P & A + exact FP32 block-16 64x64 WY invert + TC W & U.
 *   Writes FP32 scratch sized per macro-stripe (stripe_m=128 -> 16.5 MiB <= 24 MiB GB10 L2!). */
__global__ __launch_bounds__(128, 2) void k_spark_gdn_wy64_phase1_tc(
    const float* __restrict__ qkv,      /* [M_tot, 2*H_k*D_k + H_v*D_v] */
    const float* __restrict__ a_in,     /* [M_tot, H_v] */
    const float* __restrict__ b_in,     /* [M_tot, H_v] */
    const float* __restrict__ a_log,    /* [H_v] */
    const float* __restrict__ dt_bias,  /* [H_v] */
    float*       __restrict__ w_out,    /* [H_v, n_chunks, 64, 128] FP32 */
    float*       __restrict__ u_out,    /* [H_v, n_chunks, 64, 128] FP32 */
    float*       __restrict__ q_dec_out,/* [H_v, n_chunks, 64, 128] FP32 */
    float*       __restrict__ k_end_out,/* [H_v, n_chunks, 64, 128] FP32 */
    float*       __restrict__ p_out,    /* [H_v, n_chunks, 64, 64]  FP32 */
    float*       __restrict__ keep_out, /* [H_v, n_chunks] */
    uint32_t m_start, uint32_t m_end,
    uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v, uint32_t n_chunks)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        struct {
            uint16_t hi[64][kSparkGdnLd64];
            uint16_t lo[64][kSparkGdnLd64];
        } q2;
        float A_T[64][68];
    } s_u1;
    __shared__ __align__(16) struct {
        uint16_t hi[64][kSparkGdnLd64];
        uint16_t lo[64][kSparkGdnLd64];
    } s_kv;
    __shared__ __align__(16) union {
        float blk[16][68];
        struct {
            uint16_t hi[16][kSparkGdnLd64];
            uint16_t lo[16][kSparkGdnLd64];
        } ts;
    } s_u3;
    __shared__ float s_G[64];
    __shared__ float s_beta[64];
    __shared__ float s_inv_q[64];
    __shared__ float s_inv_k[64];

    const uint32_t c_idx = blockIdx.x;
    const uint32_t hv    = blockIdx.y;
    const uint32_t t0    = m_start + c_idx * kSparkGdnBT;
    const uint32_t bt    = (t0 < m_end) ? min(kSparkGdnBT, m_end - t0) : 0u;

    if (c_idx < n_chunks && hv < H_v && bt > 0u && H_k > 0u && H_v >= H_k && D_k <= 128u && D_v <= 128u) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t warp  = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t g     = lane >> 2u;
        const uint32_t t2    = (lane & 3u) << 1u;

        const uint32_t hk        = hv / (H_v / H_k);
        const uint32_t q_dim     = H_k * D_k;
        const uint32_t conv_dim  = 2u * q_dim + H_v * D_v;
        const float    neg_exp_a = -expf(__ldg(&a_log[hv]));
        const float    dtb       = __ldg(&dt_bias[hv]);
        const float    scale_q   = rsqrtf(static_cast<float>(D_k));

        /* 1. Compute per-token G (prefix sum <= 0), beta, and L2 norm scales inv_q / inv_k */
        if (tid < 64u) {
            float gv = 0.0f, bv = 0.0f;
            if (tid < bt) {
                const size_t gi = static_cast<size_t>(t0 + tid) * H_v + hv;
                const float a_pre = __ldg(&a_in[gi]) + dtb;
                const float sp = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
                gv = neg_exp_a * sp;
                bv = sigmoid_f32(__ldg(&b_in[gi]));
            }
            s_G[tid] = gv;
            s_beta[tid] = bv;
        }
        for (uint32_t u = 0u; u < 16u; ++u) {
            const uint32_t i = warp * 16u + u;
            float qq = 0.0f, kk = 0.0f;
            if (i < bt) {
                const float* row = qkv + static_cast<size_t>(t0 + i) * conv_dim;
                const float* qr  = row + hk * D_k;
                const float* kr  = row + q_dim + hk * D_k;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t d = s * 32u + lane;
                    if (d < D_k) {
                        const float qv = __ldg(&qr[d]);
                        const float kv = __ldg(&kr[d]);
                        qq = fmaf(qv, qv, qq);
                        kk = fmaf(kv, kv, kk);
                    }
                }
            }
            qq = warp_reduce_sum(qq);
            kk = warp_reduce_sum(kk);
            if (lane == 0u) {
                s_inv_q[i] = (i < bt) ? (rsqrtf(qq + 1e-6f) * scale_q) : 0.0f;
                s_inv_k[i] = (i < bt) ? rsqrtf(kk + 1e-6f) : 0.0f;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float acc = 0.0f;
            for (uint32_t i = 0u; i < bt; ++i) {
                acc += s_G[i];
                s_G[i] = acc;
            }
            for (uint32_t i = bt; i < 64u; ++i) s_G[i] = acc;
            keep_out[static_cast<size_t>(hv) * n_chunks + c_idx] = expf(acc);
        }
        __syncthreads();

        const float g_last = s_G[bt - 1u];
        const size_t chunk_off128 = (static_cast<size_t>(hv) * n_chunks + c_idx) * (64ULL * 128ULL);
        const size_t chunk_off64  = (static_cast<size_t>(hv) * n_chunks + c_idx) * (64ULL * 64ULL);

        /* 2. Ozaki 3-Pass TC P = Q @ K^T and A = K @ K^T in two 64-col halves (0..63, 64..127)
         *    Simultaneously streams FP32 Q_dec and K_end into L2-resident scratch */
        float p0[8], p1[8], p2[8], p3[8];
        float a0[8], a1[8], a2[8], a3[8];
        #pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            p0[ns] = p1[ns] = p2[ns] = p3[ns] = 0.0f;
            a0[ns] = a1[ns] = a2[ns] = a3[ns] = 0.0f;
        }

        const uint32_t wr0 = warp * 16u;
        const uint32_t max_ns = (warp + 1u) * 2u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        for (uint32_t dh = 0u; dh < 2u; ++dh) {
            const uint32_t d_base = dh * 64u;
            for (uint32_t idx = tid; idx < 64u * 32u; idx += 128u) {
                const uint32_t i  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                const uint32_t d0 = d_base + c2;
                float qv0 = 0.0f, qv1 = 0.0f, kv0 = 0.0f, kv1 = 0.0f;
                if (i < bt) {
                    const float* row = qkv + static_cast<size_t>(t0 + i) * conv_dim;
                    const float iq = s_inv_q[i], ik = s_inv_k[i];
                    if (d0 + 0u < D_k) {
                        qv0 = __ldg(&row[hk * D_k + d0 + 0u]) * iq;
                        kv0 = __ldg(&row[q_dim + hk * D_k + d0 + 0u]) * ik;
                    }
                    if (d0 + 1u < D_k) {
                        qv1 = __ldg(&row[hk * D_k + d0 + 1u]) * iq;
                        kv1 = __ldg(&row[q_dim + hk * D_k + d0 + 1u]) * ik;
                    }
                }
                hyb_split2_bf16_hilo(qv0, qv1, s_u1.q2.hi[i], s_u1.q2.lo[i], c2);
                hyb_split2_bf16_hilo(kv0, kv1, s_kv.hi[i],    s_kv.lo[i],    c2);
                const float e_gi  = (i < bt) ? expf(s_G[i]) : 0.0f;
                const float e_end = (i < bt) ? expf(g_last - s_G[i]) : 0.0f;
                const size_t dst = chunk_off128 + static_cast<size_t>(i) * 128ULL + d0;
                *reinterpret_cast<float2*>(&q_dec_out[dst]) = make_float2(qv0 * e_gi, qv1 * e_gi);
                *reinterpret_cast<float2*>(&k_end_out[dst]) = make_float2(kv0 * e_end, kv1 * e_end);
            }
            __syncthreads();

            if (d_base < D_k) {
                #pragma unroll
                for (uint32_t k0 = 0u; k0 < 64u; k0 += 16u) {
                    uint32_t qh[4], ql[4], kh[4], kl[4];
                    hyb_ldmatrix_x4(qh, &s_u1.q2.hi[a_ldm_r][k0 + a_ldm_c]);
                    hyb_ldmatrix_x4(ql, &s_u1.q2.lo[a_ldm_r][k0 + a_ldm_c]);
                    hyb_ldmatrix_x4(kh, &s_kv.hi[a_ldm_r][k0 + a_ldm_c]);
                    hyb_ldmatrix_x4(kl, &s_kv.lo[a_ldm_r][k0 + a_ldm_c]);
                    for (uint32_t ns = 0u; ns < max_ns; ++ns) {
                        uint32_t bkh[2], bkl[2];
                        hyb_ldmatrix_x2(bkh, &s_kv.hi[(ns << 3u) + b_ldm_r][k0 + b_ldm_c]);
                        hyb_ldmatrix_x2(bkl, &s_kv.lo[(ns << 3u) + b_ldm_r][k0 + b_ldm_c]);
                        hyb_mma3_bf16(p0[ns], p1[ns], p2[ns], p3[ns], qh, ql, bkh, bkl);
                        hyb_mma3_bf16(a0[ns], a1[ns], a2[ns], a3[ns], kh, kl, bkh, bkl);
                    }
                }
            }
            __syncthreads();
        }

        /* 3. Write FP32 P[64, 64] to L2 scratch & strict-lower A[64, 64] to s_u1.A_T */
        {
            float* p_dst = p_out + chunk_off64;
            const uint32_t r0 = wr0 + g;
            const uint32_t r1 = r0 + 8u;
            const float g_r0 = s_G[r0], g_r1 = s_G[r1];
            const float b_r0 = s_beta[r0], b_r1 = s_beta[r1];
            #pragma unroll
            for (uint32_t ns = 0u; ns < 8u; ++ns) {
                const uint32_t c0 = (ns << 3u) + t2;
                const uint32_t c1 = c0 + 1u;
                const float g_c0 = s_G[c0], g_c1 = s_G[c1];
                const float e00 = (r0 < bt && c0 <= r0) ? expf(g_r0 - g_c0) : 0.0f;
                const float e01 = (r0 < bt && c1 <= r0) ? expf(g_r0 - g_c1) : 0.0f;
                const float e10 = (r1 < bt && c0 <= r1) ? expf(g_r1 - g_c0) : 0.0f;
                const float e11 = (r1 < bt && c1 <= r1) ? expf(g_r1 - g_c1) : 0.0f;
                *reinterpret_cast<float2*>(&p_dst[r0 * 64u + c0]) = make_float2(
                    (r0 < bt && c0 <= r0) ? (p0[ns] * e00) : 0.0f,
                    (r0 < bt && c1 <= r0) ? (p1[ns] * e01) : 0.0f);
                *reinterpret_cast<float2*>(&p_dst[r1 * 64u + c0]) = make_float2(
                    (r1 < bt && c0 <= r1) ? (p2[ns] * e10) : 0.0f,
                    (r1 < bt && c1 <= r1) ? (p3[ns] * e11) : 0.0f);

                s_u1.A_T[r0][c0] = (r0 < bt && c0 < r0) ? (b_r0 * a0[ns] * e00) : ((r0 == c0) ? 1.0f : 0.0f);
                s_u1.A_T[r0][c1] = (r0 < bt && c1 < r0) ? (b_r0 * a1[ns] * e01) : ((r0 == c1) ? 1.0f : 0.0f);
                s_u1.A_T[r1][c0] = (r1 < bt && c0 < r1) ? (b_r1 * a2[ns] * e10) : ((r1 == c0) ? 1.0f : 0.0f);
                s_u1.A_T[r1][c1] = (r1 < bt && c1 < r1) ? (b_r1 * a3[ns] * e11) : ((r1 == c1) ? 1.0f : 0.0f);
            }
        }
        __syncthreads();

        /* 4. Exact FP32 Block-16 Inversion T = (I + A)^{-1} in-place on s_u1.A_T[64][68] */
        if (lane < 16u) {
            const uint32_t b = warp * 16u;
            for (uint32_t r = 1u; r < 16u; ++r) {
                float acc = 0.0f;
                if (lane < r) {
                    acc = -s_u1.A_T[b + r][b + lane];
                    for (uint32_t m = lane + 1u; m < r; ++m) {
                        acc = fmaf(-s_u1.A_T[b + r][b + m], s_u1.A_T[b + m][b + lane], acc);
                    }
                }
                __syncwarp(0x0000FFFFu);
                if (lane < r) s_u1.A_T[b + r][b + lane] = acc;
                __syncwarp(0x0000FFFFu);
            }
        }
        __syncthreads();

        for (uint32_t br = 1u; br < 4u; ++br) {
            const uint32_t r_off = br * 16u;
            const uint32_t n_cols = br * 16u;
            for (uint32_t idx = tid; idx < 16u * n_cols; idx += 128u) {
                const uint32_t r = idx / n_cols;
                const uint32_t c = idx - r * n_cols;
                float s = 0.0f;
                for (uint32_t k = 0u; k <= r; ++k) {
                    s = fmaf(-s_u1.A_T[r_off + r][r_off + k], s_u1.A_T[r_off + k][c], s);
                }
                s_u3.blk[r][c] = s;
            }
            __syncthreads();

            for (uint32_t idx = tid; idx < 16u * n_cols; idx += 128u) {
                const uint32_t r  = idx / n_cols;
                const uint32_t c  = idx - r * n_cols;
                const uint32_t bc = c >> 4u;
                float s = 0.0f;
                for (uint32_t bk = bc; bk < br; ++bk) {
                    const uint32_t k_start = (bk == bc) ? c : (bk * 16u);
                    const uint32_t k_end   = (bk + 1u) * 16u;
                    for (uint32_t k = k_start; k < k_end; ++k) {
                        s = fmaf(s_u3.blk[r][k], s_u1.A_T[k][c], s);
                    }
                }
                s_u1.A_T[r_off + r][c] = s;
            }
            __syncthreads();
        }

        /* 5. Ozaki 3-Pass TC W = (T * diag(beta * exp(G))) @ K_norm -> w_out [64, 128] (FP32)
         *    and U = (T * diag(beta)) @ V -> u_out [64, 128] (FP32) */
        for (uint32_t mode = 0u; mode < 2u; ++mode) {
            const bool is_u = (mode == 1u);
            const uint32_t d_lim = is_u ? D_v : D_k;
            float* dst_mat = (is_u ? u_out : w_out) + chunk_off128;

            for (uint32_t dh = 0u; dh < 2u; ++dh) {
                const uint32_t d_base = dh * 64u;
                if (d_base >= d_lim) {
                    for (uint32_t idx = tid; idx < 64u * 32u; idx += 128u) {
                        const uint32_t i  = idx >> 5u;
                        const uint32_t c2 = (idx & 31u) << 1u;
                        *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(i) * 128ULL + d_base + c2]) = make_float2(0.0f, 0.0f);
                    }
                    continue;
                }
                for (uint32_t idx = tid; idx < 64u * 32u; idx += 128u) {
                    const uint32_t i  = idx >> 5u;
                    const uint32_t c2 = (idx & 31u) << 1u;
                    const uint32_t d0 = d_base + c2;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (i < bt) {
                        const float* row = qkv + static_cast<size_t>(t0 + i) * conv_dim;
                        if (is_u) {
                            const float* vr = row + 2u * q_dim + hv * D_v;
                            if (d0 + 0u < D_v) v0 = __ldg(&vr[d0 + 0u]);
                            if (d0 + 1u < D_v) v1 = __ldg(&vr[d0 + 1u]);
                        } else {
                            const float* kr = row + q_dim + hk * D_k;
                            const float ik = s_inv_k[i];
                            if (d0 + 0u < D_k) v0 = __ldg(&kr[d0 + 0u]) * ik;
                            if (d0 + 1u < D_k) v1 = __ldg(&kr[d0 + 1u]) * ik;
                        }
                    }
                    hyb_split2_bf16_hilo(v0, v1, s_kv.hi[i], s_kv.lo[i], c2);
                }
                __syncthreads();

                const uint32_t n_warp = warp * 16u;
                for (uint32_t br = 0u; br < 4u; ++br) {
                    const uint32_t r_off = br * 16u;
                    const uint32_t k_lim_br = (br + 1u) * 16u;
                    for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
                        const uint32_t r  = idx >> 5u;
                        const uint32_t c2 = (idx & 31u) << 1u;
                        float tv0 = 0.0f, tv1 = 0.0f;
                        if (r_off + r < bt && c2 < k_lim_br) {
                            const float sc0 = is_u ? s_beta[c2 + 0u] : (s_beta[c2 + 0u] * expf(s_G[c2 + 0u]));
                            const float sc1 = is_u ? s_beta[c2 + 1u] : (s_beta[c2 + 1u] * expf(s_G[c2 + 1u]));
                            tv0 = (c2 + 0u <= r_off + r) ? (s_u1.A_T[r_off + r][c2 + 0u] * sc0) : 0.0f;
                            tv1 = (c2 + 1u <= r_off + r) ? (s_u1.A_T[r_off + r][c2 + 1u] * sc1) : 0.0f;
                        }
                        hyb_split2_bf16_hilo(tv0, tv1, s_u3.ts.hi[r], s_u3.ts.lo[r], c2);
                    }
                    __syncthreads();

                    float o0_a = 0.0f, o1_a = 0.0f, o2_a = 0.0f, o3_a = 0.0f;
                    float o0_b = 0.0f, o1_b = 0.0f, o2_b = 0.0f, o3_b = 0.0f;
                    for (uint32_t k0 = 0u; k0 < k_lim_br; k0 += 16u) {
                        uint32_t tah[4], tal[4], bh0[2], bl0[2], bh1[2], bl1[2];
                        hyb_ldmatrix_x4(tah, &s_u3.ts.hi[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                        hyb_ldmatrix_x4(tal, &s_u3.ts.lo[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                        hyb_ldmatrix_x2_trans(bh0, &s_kv.hi[k0 + (lane & 15u)][n_warp]);
                        hyb_ldmatrix_x2_trans(bl0, &s_kv.lo[k0 + (lane & 15u)][n_warp]);
                        hyb_ldmatrix_x2_trans(bh1, &s_kv.hi[k0 + (lane & 15u)][n_warp + 8u]);
                        hyb_ldmatrix_x2_trans(bl1, &s_kv.lo[k0 + (lane & 15u)][n_warp + 8u]);
                        hyb_mma3_bf16(o0_a, o1_a, o2_a, o3_a, tah, tal, bh0, bl0);
                        hyb_mma3_bf16(o0_b, o1_b, o2_b, o3_b, tah, tal, bh1, bl1);
                    }
                    const uint32_t gr0 = r_off + g;
                    const uint32_t gr1 = gr0 + 8u;
                    const uint32_t gc0 = d_base + n_warp + t2;
                    const uint32_t gc1 = gc0 + 8u;
                    *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(gr0) * 128ULL + gc0]) = make_float2(o0_a, o1_a);
                    *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(gr1) * 128ULL + gc0]) = make_float2(o2_a, o3_a);
                    *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(gr0) * 128ULL + gc1]) = make_float2(o0_b, o1_b);
                    *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(gr1) * 128ULL + gc1]) = make_float2(o2_b, o3_b);
                    __syncthreads();
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Phase 2: Inter-chunk S[128, 32] SMEM-resident L2-Hit Ozaki-3P TC Recurrence + Intra-chunk Output
 *   Grid = [ceil(D_v / 32), H_v], Block = 128 (4 warps x 8 cols of D_v each)
 *   31.0 KiB SMEM -> 3 CTAs/SM on GB10, 100% coalesced float4 L2 loads, ~1e-4 FP64 accuracy! */
__global__ __launch_bounds__(128, 3) void k_spark_gdn_wy64_phase2_tc(
    const float* __restrict__ w_in,      /* [H_v, n_chunks, 64, 128] FP32 */
    const float* __restrict__ u_in,      /* [H_v, n_chunks, 64, 128] FP32 */
    const float* __restrict__ q_dec_in,  /* [H_v, n_chunks, 64, 128] FP32 */
    const float* __restrict__ k_end_in,  /* [H_v, n_chunks, 64, 128] FP32 */
    const float* __restrict__ p_in,      /* [H_v, n_chunks, 64, 64]  FP32 */
    const float* __restrict__ keep_in,   /* [H_v, n_chunks] */
    float*       __restrict__ state,     /* [H_v, D_k, D_v] (in/out) */
    float*       __restrict__ y_raw_out, /* [M_tot, H_v, D_v] */
    uint32_t m_start, uint32_t m_end,
    uint32_t H_v, uint32_t D_k, uint32_t D_v, uint32_t n_chunks)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_S[128][33]; /* 16,896 B */
    __shared__ __align__(16) union {
        struct {
            uint16_t sh[16][kSparkGdnLd32]; /*  1,280 B */
            uint16_t sl[16][kSparkGdnLd32]; /*  1,280 B */
            uint16_t wh[64][kSparkGdnLd16]; /*  3,072 B */
            uint16_t wl[64][kSparkGdnLd16]; /*  3,072 B */
            uint16_t qh[64][kSparkGdnLd16]; /*  3,072 B */
            uint16_t ql[64][kSparkGdnLd16]; /*  3,072 B */
        } a; /* 14,848 B */
        struct {
            uint16_t dh[64][kSparkGdnLd32]; /*  5,120 B */
            uint16_t dl[64][kSparkGdnLd32]; /*  5,120 B */
            uint16_t ph[16][kSparkGdnLd64]; /*  2,304 B */
            uint16_t pl[16][kSparkGdnLd64]; /*  2,304 B */
        } b; /* 14,848 B */
    } s_u;

    const uint32_t vt     = blockIdx.x;
    const uint32_t hv     = blockIdx.y;
    const uint32_t v_col0 = vt * 32u;

    if (hv < H_v && v_col0 < D_v && n_chunks > 0u && D_k <= 128u) {
        const uint32_t tid    = threadIdx.x;
        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t2     = (lane & 3u) << 1u;
        const uint32_t w_col0 = warp * 8u;
        const uint32_t lc0    = w_col0 + t2;
        const uint32_t gc0    = v_col0 + lc0;

        float* g_S = state + static_cast<size_t>(hv) * D_k * D_v;
        for (uint32_t idx = tid; idx < 128u * 32u; idx += 128u) {
            const uint32_t r = idx >> 5u;
            const uint32_t c = idx & 31u;
            s_S[r][c] = (r < D_k && v_col0 + c < D_v) ? g_S[static_cast<size_t>(r) * D_v + v_col0 + c] : 0.0f;
        }
        __syncthreads();

        const size_t h_off128 = static_cast<size_t>(hv) * n_chunks * (64ULL * 128ULL);
        const size_t h_off64  = static_cast<size_t>(hv) * n_chunks * (64ULL * 64ULL);

        for (uint32_t c_idx = 0u; c_idx < n_chunks; ++c_idx) {
            const uint32_t t0 = m_start + c_idx * kSparkGdnBT;
            const uint32_t bt = min(kSparkGdnBT, m_end - t0);
            const size_t c128 = h_off128 + static_cast<size_t>(c_idx) * (64ULL * 128ULL);
            const size_t c64  = h_off64  + static_cast<size_t>(c_idx) * (64ULL * 64ULL);

            /* 1. Delta = U - W @ S and Y_inter = Q_dec @ S in ONE S-pass (128-bit float4 L2 loads!) */
            float wd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wd2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wd3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float yd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float yd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float yd2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float yd3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            const float* w_c = w_in + c128;
            const float* q_c = q_dec_in + c128;
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                if (ks >= D_k) break;
                /* 128 threads x 2 pairs = 16 rows x 32 cols of S */
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t idx = tid + k * 128u;
                    const uint32_t r   = idx >> 4u;
                    const uint32_t c2  = (idx & 15u) << 1u;
                    hyb_split2_bf16_hilo(s_S[ks + r][c2], s_S[ks + r][c2 + 1u], s_u.a.sh[r], s_u.a.sl[r], c2);
                }
                /* 128 threads x 2 float4 loads = 64 rows x 16 cols of BOTH W and Q_dec */
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t idx = tid + k * 128u;
                    const uint32_t r   = idx >> 2u;
                    const uint32_t c4  = (idx & 3u) << 2u;
                    const size_t off   = static_cast<size_t>(r) * 128ULL + ks + c4;
                    hyb_split4_bf16_hilo(__ldg(reinterpret_cast<const float4*>(&w_c[off])), s_u.a.wh[r], s_u.a.wl[r], c4);
                    hyb_split4_bf16_hilo(__ldg(reinterpret_cast<const float4*>(&q_c[off])), s_u.a.qh[r], s_u.a.ql[r], c4);
                }
                __syncthreads();

                uint32_t bsh[2], bsl[2];
                hyb_ldmatrix_x2_trans(bsh, &s_u.a.sh[lane & 15u][w_col0]);
                hyb_ldmatrix_x2_trans(bsl, &s_u.a.sl[lane & 15u][w_col0]);
                #pragma unroll
                for (uint32_t rb = 0u; rb < 4u; ++rb) {
                    uint32_t wh[4], wl[4], qh[4], ql[4];
                    hyb_ldmatrix_x4(wh, &s_u.a.wh[rb * 16u + (lane & 15u)][(lane >> 4u) << 3u]);
                    hyb_ldmatrix_x4(wl, &s_u.a.wl[rb * 16u + (lane & 15u)][(lane >> 4u) << 3u]);
                    hyb_ldmatrix_x4(qh, &s_u.a.qh[rb * 16u + (lane & 15u)][(lane >> 4u) << 3u]);
                    hyb_ldmatrix_x4(ql, &s_u.a.ql[rb * 16u + (lane & 15u)][(lane >> 4u) << 3u]);
                    hyb_mma3_bf16(wd0[rb], wd1[rb], wd2[rb], wd3[rb], wh, wl, bsh, bsl);
                    hyb_mma3_bf16(yd0[rb], yd1[rb], yd2[rb], yd3[rb], qh, ql, bsh, bsl);
                }
                __syncthreads();
            }

            /* Directly split Delta = U - W @ S into s_u.b.{dh, dl} */
            const float* u_c = u_in + c128;
            #pragma unroll
            for (uint32_t rb = 0u; rb < 4u; ++rb) {
                const uint32_t r0 = rb * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const float d0v = (r0 < bt && gc0 + 0u < D_v) ? (__ldg(&u_c[static_cast<size_t>(r0) * 128ULL + gc0 + 0u]) - wd0[rb]) : 0.0f;
                const float d1v = (r0 < bt && gc0 + 1u < D_v) ? (__ldg(&u_c[static_cast<size_t>(r0) * 128ULL + gc0 + 1u]) - wd1[rb]) : 0.0f;
                const float d2v = (r1 < bt && gc0 + 0u < D_v) ? (__ldg(&u_c[static_cast<size_t>(r1) * 128ULL + gc0 + 0u]) - wd2[rb]) : 0.0f;
                const float d3v = (r1 < bt && gc0 + 1u < D_v) ? (__ldg(&u_c[static_cast<size_t>(r1) * 128ULL + gc0 + 1u]) - wd3[rb]) : 0.0f;
                hyb_split2_bf16_hilo(d0v, d1v, s_u.b.dh[r0], s_u.b.dl[r0], lc0);
                hyb_split2_bf16_hilo(d2v, d3v, s_u.b.dh[r1], s_u.b.dl[r1], lc0);
            }
            __syncthreads();

            /* 2. Y = Y_inter + P[64, 64] @ Delta[64, 32] (128-bit float4 L2 loads of P!) */
            const float* p_c = p_in + c64;
            for (uint32_t rb = 0u; rb < 4u; ++rb) {
                const uint32_t r_off = rb * 16u;
                const uint32_t k_lim_rb = (rb + 1u) * 16u;
                /* 128 threads x 2 float4s = 16 rows x 64 cols */
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t idx = tid + k * 128u;
                    const uint32_t r   = idx >> 4u;
                    const uint32_t c4  = (idx & 15u) << 2u;
                    float4 pv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (c4 < k_lim_rb) {
                        pv = __ldg(reinterpret_cast<const float4*>(&p_c[static_cast<size_t>(r_off + r) * 64ULL + c4]));
                    }
                    hyb_split4_bf16_hilo(pv, s_u.b.ph[r], s_u.b.pl[r], c4);
                }
                __syncthreads();

                for (uint32_t k0 = 0u; k0 < k_lim_rb; k0 += 16u) {
                    uint32_t ph[4], pl[4], bdh[2], bdl[2];
                    hyb_ldmatrix_x4(ph, &s_u.b.ph[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                    hyb_ldmatrix_x4(pl, &s_u.b.pl[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                    hyb_ldmatrix_x2_trans(bdh, &s_u.b.dh[k0 + (lane & 15u)][w_col0]);
                    hyb_ldmatrix_x2_trans(bdl, &s_u.b.dl[k0 + (lane & 15u)][w_col0]);
                    hyb_mma3_bf16(yd0[rb], yd1[rb], yd2[rb], yd3[rb], ph, pl, bdh, bdl);
                }
                const uint32_t r0 = r_off + g;
                const uint32_t r1 = r0 + 8u;
                if (r0 < bt) {
                    float* yr0 = y_raw_out + (static_cast<size_t>(t0 + r0) * H_v + hv) * D_v;
                    if (gc0 + 0u < D_v) yr0[gc0 + 0u] = yd0[rb];
                    if (gc0 + 1u < D_v) yr0[gc0 + 1u] = yd1[rb];
                }
                if (r1 < bt) {
                    float* yr1 = y_raw_out + (static_cast<size_t>(t0 + r1) * H_v + hv) * D_v;
                    if (gc0 + 0u < D_v) yr1[gc0 + 0u] = yd2[rb];
                    if (gc0 + 1u < D_v) yr1[gc0 + 1u] = yd3[rb];
                }
                __syncthreads();
            }

            /* 3. State update: S[128, 32] = keep * S + K_end^T[128, 64] @ Delta[64, 32]
             *    100% coalesced float4 loads along contiguous D_k=[r0..r0+15], transposed into SMEM! */
            const float keep = __ldg(&keep_in[static_cast<size_t>(hv) * n_chunks + c_idx]);
            const float* k_c = k_end_in + c128;
            for (uint32_t r0 = 0u; r0 < D_k; r0 += 16u) {
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t idx = tid + k * 128u; /* 0..255 = 64 rows * 4 float4s */
                    const uint32_t t_  = idx >> 2u;
                    const uint32_t dl4 = (idx & 3u) << 2u;
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(&k_c[static_cast<size_t>(t_) * 128ULL + r0 + dl4]));
                    const uint32_t h01 = pack_bf16x2_u32(kv.x, kv.y);
                    const uint32_t h23 = pack_bf16x2_u32(kv.z, kv.w);
                    const uint32_t l01 = pack_bf16x2_u32(
                        __fadd_rn(kv.x, -__uint_as_float(h01 << 16u)),
                        __fadd_rn(kv.y, -__uint_as_float(h01 & 0xFFFF0000u)));
                    const uint32_t l23 = pack_bf16x2_u32(
                        __fadd_rn(kv.z, -__uint_as_float(h23 << 16u)),
                        __fadd_rn(kv.w, -__uint_as_float(h23 & 0xFFFF0000u)));
                    s_u.b.ph[dl4 + 0u][t_] = static_cast<uint16_t>(h01 & 0xFFFFu);
                    s_u.b.ph[dl4 + 1u][t_] = static_cast<uint16_t>(h01 >> 16u);
                    s_u.b.ph[dl4 + 2u][t_] = static_cast<uint16_t>(h23 & 0xFFFFu);
                    s_u.b.ph[dl4 + 3u][t_] = static_cast<uint16_t>(h23 >> 16u);
                    s_u.b.pl[dl4 + 0u][t_] = static_cast<uint16_t>(l01 & 0xFFFFu);
                    s_u.b.pl[dl4 + 1u][t_] = static_cast<uint16_t>(l01 >> 16u);
                    s_u.b.pl[dl4 + 2u][t_] = static_cast<uint16_t>(l23 & 0xFFFFu);
                    s_u.b.pl[dl4 + 3u][t_] = static_cast<uint16_t>(l23 >> 16u);
                }
                __syncthreads();

                float s0 = s_S[r0 + g][lc0 + 0u]      * keep;
                float s1 = s_S[r0 + g][lc0 + 1u]      * keep;
                float s2 = s_S[r0 + g + 8u][lc0 + 0u] * keep;
                float s3 = s_S[r0 + g + 8u][lc0 + 1u] * keep;
                #pragma unroll
                for (uint32_t k0 = 0u; k0 < 64u; k0 += 16u) {
                    uint32_t kh[4], kl[4], bdh[2], bdl[2];
                    hyb_ldmatrix_x4(kh, &s_u.b.ph[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                    hyb_ldmatrix_x4(kl, &s_u.b.pl[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                    hyb_ldmatrix_x2_trans(bdh, &s_u.b.dh[k0 + (lane & 15u)][w_col0]);
                    hyb_ldmatrix_x2_trans(bdl, &s_u.b.dl[k0 + (lane & 15u)][w_col0]);
                    hyb_mma3_bf16(s0, s1, s2, s3, kh, kl, bdh, bdl);
                }
                s_S[r0 + g][lc0 + 0u]      = s0;
                s_S[r0 + g][lc0 + 1u]      = s1;
                s_S[r0 + g + 8u][lc0 + 0u] = s2;
                s_S[r0 + g + 8u][lc0 + 1u] = s3;
                __syncthreads();
            }
        }

        for (uint32_t idx = tid; idx < 128u * 32u; idx += 128u) {
            const uint32_t r = idx >> 5u;
            const uint32_t c = idx & 31u;
            if (r < D_k && v_col0 + c < D_v) {
                g_S[static_cast<size_t>(r) * D_v + v_col0 + c] = s_S[r][c];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Phase 3: Fused Per-Head RMSNorm + SiLU / Sigmoid Output Gate */
__global__ __launch_bounds__(128, 4) void k_spark_gdn_post_rmsnorm_gate(
    const float* __restrict__ y_raw,   /* [M, H_v, D_v] */
    const float* __restrict__ z_gate,  /* [M, H_v, D_v] (nullable) */
    const float* __restrict__ norm_w,  /* [D_v] (nullable) */
    float*       __restrict__ out,     /* [M, H_v, D_v] */
    uint32_t M, uint32_t H_v, uint32_t D_v, float rms_eps, uint32_t z_sig)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];
    const uint32_t m    = blockIdx.x;
    const uint32_t hv   = blockIdx.y;
    const uint32_t d    = threadIdx.x;
    const uint32_t warp = d >> 5u;
    const uint32_t lane = d & 31u;

    if (m < M && hv < H_v && D_v <= 128u) {
        const size_t base = (static_cast<size_t>(m) * H_v + hv) * D_v;
        const float yv = (d < D_v) ? __ldg(&y_raw[base + d]) : 0.0f;
        const float ws = warp_reduce_sum(yv * yv);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float inv_rms = rsqrtf(tot / static_cast<float>(D_v) + rms_eps);
        if (d < D_v) {
            const float nw = norm_w ? __ldg(&norm_w[d]) : 1.0f;
            float res = yv * inv_rms * nw;
            if (z_gate) {
                const float zv = __ldg(&z_gate[base + d]);
                res *= (z_sig != 0u) ? sigmoid_f32(zv) : silu_f32(zv);
            }
            out[base + d] = res;
        }
    }
    BE_PDL_TAIL();
}

struct SparkGdnWy64Scratch {
    float*   d_w       = nullptr;
    float*   d_u       = nullptr;
    float*   d_q_dec   = nullptr;
    float*   d_k_end   = nullptr;
    float*   d_p       = nullptr;
    float*   d_keep    = nullptr;
    float*   d_y_raw   = nullptr;
    uint32_t stripe_m  = 0u;
    uint32_t hv_cap    = 0u;
    uint32_t dv_cap    = 0u;

    bool ensure(uint32_t max_m, uint32_t H_v, uint32_t D_v) {
        /* Cap stripe_m so full-FP32 Phase 1 -> Phase 2 working set stays inside GB10's 24 MiB L2!
         * At H_v=48, stripe_m=128 (2 chunks): w+u+q_dec+k_end+p+y_raw = 16.5 MiB <= 24 MiB L2! */
        const uint32_t l2_cap = (H_v >= 32u) ? 128u : ((H_v >= 16u) ? 256u : 512u);
        const uint32_t capped = (max_m < l2_cap) ? max_m : l2_cap;
        const uint32_t want_m = ((capped + kSparkGdnBT - 1u) / kSparkGdnBT) * kSparkGdnBT;
        const uint32_t sm = (want_m < kSparkGdnBT) ? kSparkGdnBT : want_m;
        if (d_w && sm <= stripe_m && H_v <= hv_cap && D_v <= dv_cap) return true;
        free_all();
        const uint32_t nc = sm / kSparkGdnBT;
        const size_t n128 = static_cast<size_t>(H_v) * nc * 64ULL * 128ULL;
        const size_t n64  = static_cast<size_t>(H_v) * nc * 64ULL * 64ULL;
        const size_t nyr  = static_cast<size_t>(sm) * H_v * D_v;
        if (cudaMalloc(&d_w,     n128 * sizeof(float)) != cudaSuccess) { free_all(); return false; }
        if (cudaMalloc(&d_u,     n128 * sizeof(float)) != cudaSuccess) { free_all(); return false; }
        if (cudaMalloc(&d_q_dec, n128 * sizeof(float)) != cudaSuccess) { free_all(); return false; }
        if (cudaMalloc(&d_k_end, n128 * sizeof(float)) != cudaSuccess) { free_all(); return false; }
        if (cudaMalloc(&d_p,     n64  * sizeof(float)) != cudaSuccess) { free_all(); return false; }
        if (cudaMalloc(&d_keep,  static_cast<size_t>(H_v) * nc * sizeof(float)) != cudaSuccess) { free_all(); return false; }
        if (cudaMalloc(&d_y_raw, nyr  * sizeof(float)) != cudaSuccess) { free_all(); return false; }
        stripe_m = sm;
        hv_cap   = H_v;
        dv_cap   = D_v;
        return true;
    }

    void free_all() {
        if (d_y_raw) { cudaFree(d_y_raw); d_y_raw = nullptr; }
        if (d_keep)  { cudaFree(d_keep);  d_keep  = nullptr; }
        if (d_p)     { cudaFree(d_p);     d_p     = nullptr; }
        if (d_k_end) { cudaFree(d_k_end); d_k_end = nullptr; }
        if (d_q_dec) { cudaFree(d_q_dec); d_q_dec = nullptr; }
        if (d_u)     { cudaFree(d_u);     d_u     = nullptr; }
        if (d_w)     { cudaFree(d_w);     d_w     = nullptr; }
        stripe_m = hv_cap = dv_cap = 0u;
    }
};

inline cudaError_t launch_spark_gdn_wy64_prefill(
    const float* d_qkv,
    const float* d_z,
    const float* d_a,
    const float* d_b,
    const float* d_a_log,
    const float* d_dt_bias,
    const float* d_norm_w,
    float*       d_state,
    float*       d_out,
    SparkGdnWy64Scratch& sc,
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v,
    float rms_eps, uint32_t z_sig = 0u,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || H_k == 0u || H_v == 0u || (H_v % H_k) != 0u ||
        D_k == 0u || D_k > 128u || D_v == 0u || D_v > 128u ||
        !d_qkv || !d_a || !d_b || !d_a_log || !d_dt_bias || !d_state || !d_out) {
        return cudaErrorInvalidValue;
    }
    if (!sc.ensure(M, H_v, D_v)) return cudaErrorMemoryAllocation;

    const uint32_t v_tiles = (D_v + 31u) >> 5u;
    const size_t   v_row_el = static_cast<size_t>(H_v) * D_v;
    for (uint32_t m0 = 0u; m0 < M; m0 += sc.stripe_m) {
        const uint32_t cur_m    = (M - m0 < sc.stripe_m) ? (M - m0) : sc.stripe_m;
        const uint32_t n_chunks = (cur_m + kSparkGdnBT - 1u) / kSparkGdnBT;
        cudaError_t err = be_launch_pdl(
            stream, dim3(n_chunks, H_v), dim3(128u), 0, enable_pdl,
            k_spark_gdn_wy64_phase1_tc,
            d_qkv, d_a, d_b, d_a_log, d_dt_bias,
            sc.d_w, sc.d_u, sc.d_q_dec, sc.d_k_end, sc.d_p, sc.d_keep,
            m0, m0 + cur_m, H_k, H_v, D_k, D_v, n_chunks);
        if (err != cudaSuccess) return err;

        err = be_launch_pdl(
            stream, dim3(v_tiles, H_v), dim3(128u), 0, enable_pdl,
            k_spark_gdn_wy64_phase2_tc,
            sc.d_w, sc.d_u, sc.d_q_dec, sc.d_k_end, sc.d_p, sc.d_keep,
            d_state, sc.d_y_raw,
            0u, cur_m, H_v, D_k, D_v, n_chunks);
        if (err != cudaSuccess) return err;

        err = be_launch_pdl(
            stream, dim3(cur_m, H_v), dim3(128u), 0, enable_pdl,
            k_spark_gdn_post_rmsnorm_gate,
            sc.d_y_raw,
            d_z ? (d_z + static_cast<size_t>(m0) * v_row_el) : static_cast<const float*>(nullptr),
            d_norm_w,
            d_out + static_cast<size_t>(m0) * v_row_el,
            cur_m, H_v, D_v, rms_eps, z_sig);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

/* ============================================================================
 * Wave 30A: Tiled GDN Depthwise Conv1D+SiLU Prefill & Multi-Slot Continuous
 *           Batching Kernels (ShortConv + GDN Conv1D + GDN Recurrence, 0-ULP!)
 * ============================================================================ */

/* Block-Y Tiled Depthwise Causal Conv1D + SiLU (`M >= 64`, `2 <= K <= 8`):
 *   - Saturates all SMs with grid `(ceil(C/256), ceil(M/64))` instead of `(ceil(C/256), 1)`
 *   - Keeps `w[0..K-1]` and rolling state `reg_st[0..K-2]` 100% in registers (zero DRAM state
 *     writes per token!)
 *   - `conv_state` is strictly READ-ONLY here; `k_hybrid_depthwise_conv1d_tail_state` writes
 *     the final `K-1` inputs ONCE afterwards -> 100% race-free & 0-ULP bit-identical! */
__global__ __launch_bounds__(256, 4) void k_hybrid_depthwise_conv1d_silu_tiled(
    const float* __restrict__ x_in,       /* [M, C] */
    const float* __restrict__ conv_w,     /* [C, K] */
    const float* __restrict__ conv_state, /* [C, K-1] read-only prior state */
    float*       __restrict__ out,        /* [M, C] */
    uint32_t M, uint32_t C, uint32_t K)
{
    BE_PDL_ENTRY();
    constexpr uint32_t kTileM = 64u;
    const uint32_t c  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m0 = blockIdx.y * kTileM;
    if (c < C && m0 < M && K >= 2u && K <= 8u) {
        const uint32_t km1   = K - 1u;
        const uint32_t m_end = (m0 + kTileM < M) ? (m0 + kTileM) : M;
        const float*   w     = conv_w + static_cast<size_t>(c) * K;
        const float*   st_in = conv_state + static_cast<size_t>(c) * km1;

        float rw[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            rw[k] = (k < K) ? __ldg(&w[k]) : 0.0f;
        }
        float rs[7];
        #pragma unroll
        for (uint32_t k = 0u; k < 7u; ++k) {
            if (k < km1) {
                const int src_m = static_cast<int>(m0) - static_cast<int>(km1) + static_cast<int>(k);
                rs[k] = (src_m < 0)
                    ? __ldg(&st_in[static_cast<uint32_t>(static_cast<int>(km1) + src_m)])
                    : __ldg(&x_in[static_cast<size_t>(src_m) * C + c]);
            } else {
                rs[k] = 0.0f;
            }
        }

        for (uint32_t m = m0; m < m_end; ++m) {
            const float x = __ldg(&x_in[static_cast<size_t>(m) * C + c]);
            float acc = 0.0f;
            if (km1 == 3u) {
                acc = fmaf(rs[0], rw[0], acc); rs[0] = rs[1];
                acc = fmaf(rs[1], rw[1], acc); rs[1] = rs[2];
                acc = fmaf(rs[2], rw[2], acc); rs[2] = x;
                acc = fmaf(x,     rw[3], acc);
            } else {
                for (uint32_t k = 0u; k < km1; ++k) {
                    acc = fmaf(rs[k], rw[k], acc);
                    if (k + 1u < km1) rs[k] = rs[k + 1u];
                }
                acc = fmaf(x, rw[km1], acc);
                rs[km1 - 1u] = x;
            }
            out[static_cast<size_t>(m) * C + c] = silu_f32(acc);
        }
    }
    BE_PDL_TAIL();
}

/* Tail-state commit for `k_hybrid_depthwise_conv1d_silu_tiled` (writes final K-1 tokens ONCE). */
__global__ __launch_bounds__(256, 4) void k_hybrid_depthwise_conv1d_tail_state(
    const float* __restrict__ x_in,       /* [M, C] */
    float*       __restrict__ conv_state, /* [C, K-1] updated in-place */
    uint32_t M, uint32_t C, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < C && K >= 2u && K <= 8u && M > 0u) {
        const uint32_t km1 = K - 1u;
        float* st = conv_state + static_cast<size_t>(c) * km1;
        if (M >= km1) {
            const uint32_t base = M - km1;
            for (uint32_t k = 0u; k < km1; ++k) {
                st[k] = __ldg(&x_in[static_cast<size_t>(base + k) * C + c]);
            }
        } else {
            const uint32_t keep = km1 - M;
            for (uint32_t k = 0u; k < keep; ++k) st[k] = st[k + M];
            for (uint32_t k = 0u; k < M; ++k)    st[keep + k] = __ldg(&x_in[static_cast<size_t>(k) * C + c]);
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_hybrid_depthwise_conv1d_silu_tiled(
    const float* x_in,
    const float* conv_w,
    float* conv_state,
    float* out,
    uint32_t M, uint32_t C, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || C == 0u || K < 2u || K > 8u || !x_in || !conv_w || !conv_state || !out) {
        return cudaErrorInvalidValue;
    }
    const dim3 g_conv((C + 255u) / 256u, (M + 63u) / 64u, 1u);
    cudaError_t err = be_launch_pdl(
        stream, g_conv, dim3(256u), 0u, enable_pdl,
        k_hybrid_depthwise_conv1d_silu_tiled,
        x_in, conv_w, conv_state, out, M, C, K);
    if (err != cudaSuccess) return err;
    return be_launch_pdl(
        stream, dim3((C + 255u) / 256u), dim3(256u), 0u, enable_pdl,
        k_hybrid_depthwise_conv1d_tail_state,
        x_in, conv_state, M, C, K);
}

/* Wave descriptor for up to 32 concurrent slots in Continuous Batching (`B = 1..64` in <=32 waves) */
struct SparkHybridSlotWaveDesc {
    uint32_t slot[32];
};

/* Multi-Slot Batched ShortConv Decode (`M = 1` per slot, 0-ULP identical to `k_eng_shortconv_rows`!)
 * Grid: (ceil(H / 256), wb), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_hybrid_shortconv_batched_slots(
    const float* __restrict__ in_proj_out,    /* [wb, 3*H] */
    const float* __restrict__ conv_w,         /* [H, K] */
    float*       __restrict__ conv_state_pool,/* [num_slots, H, K-1] */
    float*       __restrict__ out,            /* [wb, H] */
    const __grid_constant__ SparkHybridSlotWaveDesc sdesc,
    uint32_t wb, uint32_t H, uint32_t K, uint32_t layout_bcx)
{
    BE_PDL_ENTRY();
    const uint32_t c  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t bi = blockIdx.y;
    if (c < H && bi < wb && K >= 2u) {
        const uint32_t km1  = K - 1u;
        const uint32_t slot = sdesc.slot[bi];
        const float*   w    = conv_w + static_cast<size_t>(c) * K;
        const size_t   slot_elems = static_cast<size_t>(H) * km1;
        float*         st   = conv_state_pool + static_cast<size_t>(slot) * slot_elems + static_cast<size_t>(c) * km1;
        const float*   row  = in_proj_out + static_cast<size_t>(bi) * (3u * H);
        const float Bv = layout_bcx ? row[c]           : row[H + c];
        const float Cv = layout_bcx ? row[H + c]       : row[2u * H + c];
        const float xv = layout_bcx ? row[2u * H + c]  : row[c];
        const float gx = Bv * xv;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < km1; ++k) {
            acc = fmaf(st[k], w[k], acc);
            if (k + 1u < km1) st[k] = st[k + 1u];
        }
        acc = fmaf(gx, w[km1], acc);
        st[km1 - 1u] = gx;
        out[static_cast<size_t>(bi) * H + c] = Cv * acc;
    }
    BE_PDL_TAIL();
}

/* Multi-Slot Batched Depthwise Conv1D + SiLU Decode (`M = 1` per slot, 0-ULP identical to `k_eng_depthwise_conv1d_silu`!)
 * Grid: (ceil(C / 256), wb), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_hybrid_depthwise_conv1d_silu_batched_slots(
    const float* __restrict__ x_in,           /* [wb, C] */
    const float* __restrict__ conv_w,         /* [C, K] */
    float*       __restrict__ conv_state_pool,/* [num_slots, C, K-1] */
    float*       __restrict__ out,            /* [wb, C] */
    const __grid_constant__ SparkHybridSlotWaveDesc sdesc,
    uint32_t wb, uint32_t C, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t c  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t bi = blockIdx.y;
    if (c < C && bi < wb && K >= 2u) {
        const uint32_t km1  = K - 1u;
        const uint32_t slot = sdesc.slot[bi];
        const float*   w    = conv_w + static_cast<size_t>(c) * K;
        const size_t   slot_elems = static_cast<size_t>(C) * km1;
        float*         st   = conv_state_pool + static_cast<size_t>(slot) * slot_elems + static_cast<size_t>(c) * km1;
        const float    x    = x_in[static_cast<size_t>(bi) * C + c];
        float acc = 0.0f;
        for (uint32_t k = 0u; k < km1; ++k) {
            acc = fmaf(st[k], w[k], acc);
            if (k + 1u < km1) st[k] = st[k + 1u];
        }
        acc = fmaf(x, w[km1], acc);
        st[km1 - 1u] = x;
        out[static_cast<size_t>(bi) * C + c] = silu_f32(acc);
    }
    BE_PDL_TAIL();
}

/* Multi-Slot Batched GDN SSM Recurrence (`M = 1` per slot, ZERO dynamic SMEM, 0-ULP identical to `k_eng_gdn_rows`!)
 * Each CTA handles `(hv, bi)` across all `D_v <= 128` columns; each thread streams column `col` of `S[D_k, D_v]`
 * directly (no 64 KiB SMEM copy -> 4x CTA occupancy!). Grid: (H_v, wb), Block: D_v. */
__global__ __launch_bounds__(128, 4) void k_hybrid_gdn_batched_slots(
    const float* __restrict__ qkv,       /* [wb, conv_dim] post-conv SiLU */
    const float* __restrict__ a_proj,    /* [wb, H_v] */
    const float* __restrict__ b_proj,    /* [wb, H_v] */
    const float* __restrict__ z_gate,    /* [wb, H_v * D_v] */
    const float* __restrict__ A_log,     /* [H_v] */
    const float* __restrict__ dt_bias,   /* [H_v] */
    const float* __restrict__ norm_w,    /* [D_v] */
    float*       __restrict__ state_pool,/* [num_slots, H_v, D_k, D_v] */
    float*       __restrict__ out,       /* [wb, H_v * D_v] */
    const __grid_constant__ SparkHybridSlotWaveDesc sdesc,
    uint32_t wb, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v, float norm_eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_wsum[4];
    const uint32_t hv  = blockIdx.x;
    const uint32_t bi  = blockIdx.y;
    const uint32_t col = threadIdx.x;
    if (hv < H_v && bi < wb && col < D_v && H_k > 0u && H_v >= H_k && D_k > 0u && D_v > 0u && D_k <= 128u && D_v <= 128u) {
        const uint32_t n_act   = (blockDim.x < D_v) ? blockDim.x : D_v;
        const uint32_t n_warps = (n_act + 31u) >> 5u;
        if (col < 4u) s_wsum[col] = 0.0f;
        const uint32_t hk       = hv / (H_v / H_k);
        const uint32_t q_dim    = H_k * D_k;
        const uint32_t k_dim    = H_k * D_k;
        const uint32_t v_dim    = H_v * D_v;
        const uint32_t conv_dim = q_dim + k_dim + v_dim;
        const uint32_t slot     = sdesc.slot[bi];
        const float a_exp       = -expf(__ldg(&A_log[hv]));
        const float dtb         = __ldg(&dt_bias[hv]);
        const float nw          = norm_w ? __ldg(&norm_w[col]) : 1.0f;
        const float inv_sqrt_d  = rsqrtf(static_cast<float>(D_k));

        const float* row   = qkv + static_cast<size_t>(bi) * conv_dim;
        const float* q_row = row + hk * D_k;
        const float* k_row = row + q_dim + hk * D_k;
        const float  vv    = row[q_dim + k_dim + hv * D_v + col];

        float q_ss = 0.0f, k_ss = 0.0f;
        for (uint32_t j = col; j < D_k; j += n_act) {
            const float qj = q_row[j];
            const float kj = k_row[j];
            s_q[j] = qj;
            s_k[j] = kj;
            q_ss = fmaf(qj, qj, q_ss);
            k_ss = fmaf(kj, kj, k_ss);
        }
        const float qsq = warp_reduce_sum(q_ss);
        if ((col & 31u) == 0u) s_wsum[col >> 5u] = qsq;
        __syncthreads();
        const float qn = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) + 1e-6f);
        __syncthreads();
        const float ksq = warp_reduce_sum(k_ss);
        if ((col & 31u) == 0u) s_wsum[col >> 5u] = ksq;
        __syncthreads();
        const float kn = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) + 1e-6f);
        __syncthreads();
        for (uint32_t j = col; j < D_k; j += n_act) {
            s_q[j] = (s_q[j] * qn) * inv_sqrt_d;
            s_k[j] = s_k[j] * kn;
        }
        __syncthreads();

        const float a_val = a_proj[static_cast<size_t>(bi) * H_v + hv] + dtb;
        const float sp    = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float dec   = expf(a_exp * sp);
        const float beta  = sigmoid_f32(b_proj[static_cast<size_t>(bi) * H_v + hv]);

        const size_t slot_stride = static_cast<size_t>(H_v) * D_k * D_v;
        float* g_S = state_pool + static_cast<size_t>(slot) * slot_stride + static_cast<size_t>(hv) * D_k * D_v;

        /* Pass 1: decay + pred = k^T (dec * S) (reads g_S once, matches k_eng_gdn_rows exact FP32!) */
        float pred = 0.0f;
        for (uint32_t j = 0u; j < D_k; ++j) {
            const float sj = g_S[j * D_v + col] * dec;
            pred = fmaf(s_k[j], sj, pred);
        }
        const float bdel = beta * (vv - pred);

        /* Pass 2: update g_S in-place + accumulate y = q^T S_new (exact same FMA order as k_eng_gdn_rows!) */
        float y = 0.0f;
        for (uint32_t j = 0u; j < D_k; ++j) {
            const float sj_dec = g_S[j * D_v + col] * dec;
            const float sj_new = fmaf(s_k[j], bdel, sj_dec);
            g_S[j * D_v + col] = sj_new;
            y = fmaf(s_q[j], sj_new, y);
        }

        const float ysq = warp_reduce_sum(y * y);
        if ((col & 31u) == 0u) s_wsum[col >> 5u] = ysq;
        __syncthreads();
        float y_tot = 0.0f;
        for (uint32_t w = 0u; w < n_warps; ++w) y_tot += s_wsum[w];
        const float inv_rms = rsqrtf(y_tot / static_cast<float>(D_v) + norm_eps);
        const float zv      = z_gate[static_cast<size_t>(bi) * v_dim + hv * D_v + col];
        out[static_cast<size_t>(bi) * v_dim + hv * D_v + col] = (y * inv_rms * nw) * silu_f32(zv);
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::hybrids

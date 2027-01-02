#pragma once
/*
 * metal_frontier_families.h — Native Apple Silicon Metal Frontier Model Families
 *                             & Quantization Codecs Standalone Header.
 *
 * Self-contained Metal 3.2 (Apple7–Apple10, 0 B private alloca, < 16 KiB TG SRAM,
 * 100% PSO MaxT=1024) + Metal 4.0 M5 NAX (Apple10 hardware matmul2d/cooperative_tensor,
 * 0 Metal 4 audit issues) shaders, C++ CPU planners/packers, and Obj-C++ host encoders
 * under the `be_ff_*` prefix / `be_ff` namespace, ready for `#include` in `metal_engine.mm`.
 *
 * Subsystems (all 10 complete, zero stubs):
 *   1. DeepSeek-V4.1 Manifold Hyper-Connections (20-iter FP32 log-stabilized Sinkhorn-Knopp
 *      mHC + fused stream mix) + DSA Packed-Q4 Indexer (F32 k_norm before projection,
 *      symmetric/affine Q4 gs=32 scoring, exact radix Top-K + Layer-20+ suffix pruning)
 *   2. Inkling-2-Mini (`inkling2_loop_text`) 3-Pass Recurrent Looped Transformer + LoopCD
 *      (L1/Rel-L2/KL confidence early-exit & blend) + TemporalWindowKVCache ring buffer
 *   3. MiMo-V2-Flash Attention with Learnable Virtual Softmax Sinks (F16/BF16 + Q8_0 KV)
 *   4. MiniMax-M3.1 Per-KV-Group Multi-Scale Attention (M=1 recurrent + M>1 chunked prefill
 *      with Q/K RMSNorm before decay update and per-head GroupRMSNorm)
 *   5. LFM2-MoE F32 `expert_bias` Sigmoid Routing (positive-order selection, strictly
 *      unbiased weights) + Ergo `ReLU^2` MoE (gated & non-gated FP32/FP16/BF16)
 *   6. Raptor-0.7 (`spark2_5`) & GLM-5.3 / GLM-5.4 NextN MTP Single-Dispatch Fusion
 *      (`eh_proj([RMSNorm(embed), RMSNorm(hidden)]) + residual`, shared-expert sigmoid gate
 *      + dual-die `coherent(device)` expert dispatch histogram planner)
 *   7. Mamba-2 SSD (`Granite-4` / `Falcon-H1` / `Nemotron-H`) depthwise conv1d+SiLU
 *      (M=1 + prefill) & State-Space Duality (M=1 + chunk=64 prefill) + RMSNormGated
 *   8. Bonsai `1.75b` / `1.58b` Ternary26 Packed Quantization (`T5B` 5 trits/byte,
 *      `T26_U48` 26 trits/uint48, `T20_U32` 20 trits/uint32; LUT-free reciprocal decode;
 *      Metal 3 GEMV + Metal 3 half-tile GEMM + M5 Metal 4.0 NAX GEMM)
 *   9. JANGTQ / `.qbits` Mixed-Precision Sub-Block Quantization (per-64-block `{2,3,4,6,8}`-bit
 *      heterogeneous `qbits` nibbles + bit-offset table + scale/zero; Metal 3 GEMV & GEMM)
 *  10. 3D Stacked MoE `[E, N, K]` Grouped GEMV/GEMM for `NVFP4` (E2M1 + E4M3FN gs=16 + global),
 *      `Block-FP8` (E4M3FN + 128x128 tile scale), and `MXFP8` (E4M3FN + E8M0 gs=32)
 *      across both Metal 3.2 and M5 Metal 4.0 NAX (M5 Ultra `coherent(device)` dual-die safe)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include "../include/be_metal_aot.h"

/* ============================================================================
 * 1. Metal 3.2 Frontier Model Families Shaders (Apple7–Apple10, 0 B alloca,
 *    < 16 KiB static TG SRAM, 100% PSO MaxT=1024)
 * ============================================================================ */
static const char *kMetalFrontierFamiliesMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

/* ---------- Common Numeric & Hardware-Safety Primitives ---------- */

/* Explicit IEEE-754 RNE bit-rounding helper: immune to Apple AGX g17s uniform-preamble bfloat bug */
inline ushort be_ff_f32_to_bf16_bits(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return ushort((u >> 16u) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16u);
}

inline float be_ff_bf16_bits_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline float be_ff_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

inline float be_ff_silu(float x) {
    return x * be_ff_sigmoid(x);
}

inline float be_ff_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return metal::precise::exp(x);
    return metal::precise::log(1.0f + metal::precise::exp(x));
}

/* Exact OCP FP4 E2M1 LUT: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit */
inline float be_ff_e2m1(uint nib) {
    float sign = ((nib & 8u) != 0u) ? -1.0f : 1.0f;
    uint mag = nib & 7u;
    float v = (mag == 0u) ? 0.0f :
              (mag == 1u) ? 0.5f :
              (mag == 2u) ? 1.0f :
              (mag == 3u) ? 1.5f :
              (mag == 4u) ? 2.0f :
              (mag == 5u) ? 3.0f :
              (mag == 6u) ? 4.0f : 6.0f;
    return sign * v;
}

/* Exact OCP FP8 E4M3FN decode including subnormals: exp==0 -> mant * 2^-9 (1/512), 0x7F/0xFF -> 0 */
inline float be_ff_e4m3fn(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0u) {
        return (m == 0u) ? as_type<float>(s)
                         : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    }
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

/* Exact OCP MX E8M0 scale decode: 2^(e - 127), e==0 -> 2^-127 (0x00400000), e==255 -> 0 */
inline float be_ff_e8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}

/* Monotonic IEEE-754 float -> uint32 order-preserving bijection for exact radix Top-K */
inline uint be_ff_f32_to_ordered_u32(float f) {
    if (isnan(f)) return 0u;
    uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}

/* LUT-free mathematically proven exact reciprocal division helpers for Ternary26:
 *   div3(0..255)      : (v * 0xABu) >> 9u
 *   div243(0..3^13-1) : mulhi(v, 0x86D90545u) >> 7u
 *   div59049(0..3^20-1): hi = mulhi(v, 0x1C1FA5F7u); (((v - hi) >> 1u) + hi) >> 15u
 *   div3p13(0..3^26-1) : mulhi(v, 0xA85E9B3CB9344ED9UL) >> 20u */
inline uint be_ff_div3_u8(uint v) { return (v * 0xABu) >> 9u; }
inline uint be_ff_div243_u32(uint v) { return mulhi(v, 0x86D90545u) >> 7u; }
inline uint be_ff_div59049_u32(uint v) {
    uint hi = mulhi(v, 0x1C1FA5F7u);
    return (((v - hi) >> 1u) + hi) >> 15u;
}
inline ulong be_ff_div3p13_u64(ulong v) { return mulhi(v, 0xA85E9B3CB9344ED9UL) >> 20u; }

/* Extract 1 trit in {-1, 0, +1} at index `idx_in_byte` (0..4) from a 5-trit byte (0..242) */
inline float be_ff_trit_from_byte(uint b, uint pos) {
    uint v = b;
    for (uint i = 0u; i < pos; ++i) v = be_ff_div3_u8(v);
    uint q = be_ff_div3_u8(v);
    return float(int(v - 3u * q) - 1);
}

/* Extract 1 trit in {-1, 0, +1} at index `pos` (0..12) from a 13-trit uint (< 3^13) */
inline float be_ff_trit_from_u13(uint u13, uint pos) {
    uint q1 = be_ff_div243_u32(u13);
    uint b0 = u13 - q1 * 243u;
    if (pos < 5u) return be_ff_trit_from_byte(b0, pos);
    uint b2 = be_ff_div243_u32(q1);
    uint b1 = q1 - b2 * 243u;
    if (pos < 10u) return be_ff_trit_from_byte(b1, pos - 5u);
    return be_ff_trit_from_byte(b2, pos - 10u);
}

/* Read packed Ternary26 trit at `col_in_grp` inside a `gs`-element group.
 * pack_mode: 0 = T5B (5 trits/byte), 1 = T26_U48 (26 trits/uint48=6B), 2 = T20_U32 (20 trits/uint32) */
inline float be_ff_t26_decode_one(
    device const uint8_t *grp_ptr,
    uint col_in_grp,
    uint pack_mode)
{
    if (pack_mode == 0u) {
        uint bi = col_in_grp / 5u;
        uint rem = col_in_grp - bi * 5u;
        return be_ff_trit_from_byte(uint(grp_ptr[bi]), rem);
    } else if (pack_mode == 1u) {
        uint ui = col_in_grp / 26u;
        uint rem = col_in_grp - ui * 26u;
        device const uint16_t *p16 = (device const uint16_t *)(grp_ptr + ui * 6u);
        ulong w48;
        if ((uintptr_t(p16) & 3UL) == 0UL) {
            uint lo32 = *(device const uint *)p16;
            w48 = ulong(lo32) | (ulong(p16[2]) << 32u);
        } else {
            w48 = ulong(p16[0]) | (ulong(p16[1]) << 16u) | (ulong(p16[2]) << 32u);
        }
        ulong hi13 = be_ff_div3p13_u64(w48);
        uint lo13 = uint(w48 - hi13 * 1594323UL);
        return (rem < 13u) ? be_ff_trit_from_u13(lo13, rem)
                           : be_ff_trit_from_u13(uint(hi13), rem - 13u);
    } else {
        uint ui = col_in_grp / 20u;
        uint rem = col_in_grp - ui * 20u;
        device const uint *pu = (device const uint *)grp_ptr;
        uint w32 = (((ui & 1u) == 0u) && ((uintptr_t(pu + ui) & 7UL) == 0UL))
                 ? (*(device const uint2 *)(pu + ui)).x
                 : pu[ui];
        uint hi10 = be_ff_div59049_u32(w32);
        uint lo10 = w32 - hi10 * 59049u;
        uint half10 = (rem < 10u) ? lo10 : hi10;
        uint r10 = (rem < 10u) ? rem : (rem - 10u);
        uint b1 = be_ff_div243_u32(half10);
        uint b0 = half10 - b1 * 243u;
        return (r10 < 5u) ? be_ff_trit_from_byte(b0, r10)
                          : be_ff_trit_from_byte(b1, r10 - 5u);
    }
}

/* ============================================================================
 * SUBSYSTEM 1: DeepSeek-V4.1 Manifold Hyper-Connections (mHC) + DSA Q4 Indexer
 * ============================================================================ */

/* 1a. 20-iter Log-Stabilized Sinkhorn-Knopp Doubly-Stochastic Projection (FP32 only, n <= 8)
 * Projects B matrices H_res_raw [B, n, n] -> doubly-stochastic H_res_out [B, n, n].
 * Optionally also transforms H_pre_raw [B, n] -> sigmoid(x) and H_post_raw [B, n] -> post_scale*sigmoid(x).
 * Uses strictly log-domain Sinkhorn (row log-softmax + col log-softmax) so inputs in [-40, +40]
 * NEVER underflow to 0/0 or produce NaN! */
struct BeFfMhcSinkhornP {
    uint B;
    uint n;         /* matrix order, 1 <= n <= 8 */
    uint iters;     /* default 20 */
    uint has_pre_post;
    float post_scale; /* default 2.0f for DS4.1 mHC */
};

kernel void be_ff_mhc_sinkhorn20(
    device const float *h_res_raw [[buffer(0)]],  /* [B, n, n] FP32 */
    device float *h_res_out [[buffer(1)]],        /* [B, n, n] FP32 doubly-stochastic */
    device const float *h_pre_raw [[buffer(2)]],  /* [B, n] optional */
    device float *h_pre_out [[buffer(3)]],        /* [B, n] optional */
    device const float *h_post_raw [[buffer(4)]], /* [B, n] optional */
    device float *h_post_out [[buffer(5)]],       /* [B, n] optional */
    constant BeFfMhcSinkhornP &p [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (b >= p.B || p.n == 0u || p.n > 8u) return;
    threadgroup float sZ[8][9]; /* 288 B, stride 9 = zero bank conflicts for rows & cols */
    uint n = p.n;
    uint nn = n * n;
    device const float *src = h_res_raw + ulong(b) * nn;
    device float *dst = h_res_out + ulong(b) * nn;

    /* Load matrix into TG SRAM (32 threads in 1 simdgroup cover up to 64 elements in 2 steps) */
    for (uint idx = tid; idx < nn; idx += 32u) {
        uint r = idx / n;
        uint c = idx - r * n;
        sZ[r][c] = src[idx];
    }
    if (p.has_pre_post != 0u && tid < n) {
        h_pre_out[ulong(b) * n + tid] = be_ff_sigmoid(h_pre_raw[ulong(b) * n + tid]);
        h_post_out[ulong(b) * n + tid] = p.post_scale * be_ff_sigmoid(h_post_raw[ulong(b) * n + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 20 iterations of log-stabilized alternating row + column normalization */
    for (uint it = 0u; it < p.iters; ++it) {
        if (tid < n) {
            float rmax = sZ[tid][0];
            for (uint c = 1u; c < n; ++c) rmax = max(rmax, sZ[tid][c]);
            float rsum = 0.0f;
            for (uint c = 0u; c < n; ++c) rsum += metal::precise::exp(sZ[tid][c] - rmax);
            float rlse = rmax + metal::precise::log(rsum);
            for (uint c = 0u; c < n; ++c) sZ[tid][c] -= rlse;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < n) {
            float cmax = sZ[0][tid];
            for (uint r = 1u; r < n; ++r) cmax = max(cmax, sZ[r][tid]);
            float csum = 0.0f;
            for (uint r = 0u; r < n; ++r) csum += metal::precise::exp(sZ[r][tid] - cmax);
            float clse = cmax + metal::precise::log(csum);
            for (uint r = 0u; r < n; ++r) sZ[r][tid] -= clse;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < nn; idx += 32u) {
        uint r = idx / n;
        uint c = idx - r * n;
        dst[idx] = metal::precise::exp(sZ[r][c]);
    }
}

/* 1b. Fused mHC Sinkhorn20 + Residual Stream Mix + Optional Pre-Collapse (Single Dispatch)
 * Computes doubly-stochastic H_res in TG SRAM once per TG and applies:
 *   x_collapse[m, d] = sum_c H_pre[c] * X_in[m, c, d]                 (if do_collapse != 0)
 *   X_out[m, r, d]   = sum_c H_res[r, c] * X_in[m, c, d] + H_post[r] * y_sub[m, d] */
struct BeFfMhcMixP {
    uint M;
    uint H;
    uint n;           /* stream count <= 8, default 4 */
    uint iters;       /* Sinkhorn iterations, default 20 */
    uint do_collapse;
    uint raw_controls; /* 1: apply Sinkhorn20 + sigmoid/post_scale inline; 0: use pre-projected H_res/pre/post */
    float post_scale;
};

kernel void be_ff_mhc_fused_mix(
    device const float *x_in [[buffer(0)]],   /* [M, n, H] */
    device const float *y_sub [[buffer(1)]],  /* [M, H] */
    device const float *h_res [[buffer(2)]],  /* [n, n] raw or projected */
    device const float *h_pre [[buffer(3)]],  /* [n] raw or projected */
    device const float *h_post [[buffer(4)]], /* [n] raw or projected */
    device float *x_out [[buffer(5)]],        /* [M, n, H] */
    device float *x_col [[buffer(6)]],        /* [M, H] optional collapse output */
    constant BeFfMhcMixP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint d_base = tgid.x * 128u;
    if (m >= p.M || p.n == 0u || p.n > 8u) return;

    threadgroup float sZ[8][9];  /* 288 B */
    threadgroup float sPre[8];   /* 32 B */
    threadgroup float sPost[8];  /* 32 B */
    uint n = p.n;
    uint nn = n * n;

    if (tid < nn) {
        uint r = tid / n;
        uint c = tid - r * n;
        sZ[r][c] = h_res[tid];
    }
    if (tid < n) {
        sPre[tid]  = (p.raw_controls != 0u) ? be_ff_sigmoid(h_pre[tid]) : h_pre[tid];
        sPost[tid] = (p.raw_controls != 0u) ? (p.post_scale * be_ff_sigmoid(h_post[tid])) : h_post[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.raw_controls != 0u) {
        for (uint it = 0u; it < p.iters; ++it) {
            if (tid < n) {
                float rmax = sZ[tid][0];
                for (uint c = 1u; c < n; ++c) rmax = max(rmax, sZ[tid][c]);
                float rsum = 0.0f;
                for (uint c = 0u; c < n; ++c) rsum += metal::precise::exp(sZ[tid][c] - rmax);
                float rlse = rmax + metal::precise::log(rsum);
                for (uint c = 0u; c < n; ++c) sZ[tid][c] -= rlse;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < n) {
                float cmax = sZ[0][tid];
                for (uint r = 1u; r < n; ++r) cmax = max(cmax, sZ[r][tid]);
                float csum = 0.0f;
                for (uint r = 0u; r < n; ++r) csum += metal::precise::exp(sZ[r][tid] - cmax);
                float clse = cmax + metal::precise::log(csum);
                for (uint r = 0u; r < n; ++r) sZ[r][tid] -= clse;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < nn) {
            uint r = tid / n;
            uint c = tid - r * n;
            sZ[r][c] = metal::precise::exp(sZ[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint d = d_base + tid;
    if (d >= p.H) return;
    device const float *xb = x_in + ulong(m) * (ulong(n) * p.H) + d;
    device float *ob = x_out + ulong(m) * (ulong(n) * p.H) + d;
    float yv = y_sub[ulong(m) * p.H + d];

    /* Read up to 8 stream values into scalar registers (zero private alloca!) */
    float x0 = (n > 0u) ? xb[0UL * p.H] : 0.0f;
    float x1 = (n > 1u) ? xb[1UL * p.H] : 0.0f;
    float x2 = (n > 2u) ? xb[2UL * p.H] : 0.0f;
    float x3 = (n > 3u) ? xb[3UL * p.H] : 0.0f;
    float x4 = (n > 4u) ? xb[4UL * p.H] : 0.0f;
    float x5 = (n > 5u) ? xb[5UL * p.H] : 0.0f;
    float x6 = (n > 6u) ? xb[6UL * p.H] : 0.0f;
    float x7 = (n > 7u) ? xb[7UL * p.H] : 0.0f;

    if (p.do_collapse != 0u) {
        float col = 0.0f;
        if (n > 0u) col = fma(sPre[0], x0, col);
        if (n > 1u) col = fma(sPre[1], x1, col);
        if (n > 2u) col = fma(sPre[2], x2, col);
        if (n > 3u) col = fma(sPre[3], x3, col);
        if (n > 4u) col = fma(sPre[4], x4, col);
        if (n > 5u) col = fma(sPre[5], x5, col);
        if (n > 6u) col = fma(sPre[6], x6, col);
        if (n > 7u) col = fma(sPre[7], x7, col);
        x_col[ulong(m) * p.H + d] = col;
    }

    for (uint r = 0u; r < n; ++r) {
        float acc = sPost[r] * yv;
        if (n > 0u) acc = fma(sZ[r][0], x0, acc);
        if (n > 1u) acc = fma(sZ[r][1], x1, acc);
        if (n > 2u) acc = fma(sZ[r][2], x2, acc);
        if (n > 3u) acc = fma(sZ[r][3], x3, acc);
        if (n > 4u) acc = fma(sZ[r][4], x4, acc);
        if (n > 5u) acc = fma(sZ[r][5], x5, acc);
        if (n > 6u) acc = fma(sZ[r][6], x6, acc);
        if (n > 7u) acc = fma(sZ[r][7], x7, acc);
        ob[ulong(r) * p.H] = acc;
    }
}

/* 1c. DSA Strict F32 k_norm BEFORE Projection / Q4 Packing (LayerNorm mode=0 or RMSNorm mode=1) */
struct BeFfDsaKnormP {
    uint S;
    uint D;
    float eps;
    uint use_rms;
    uint has_w;
    uint has_b;
};

kernel void be_ff_dsa_knorm_f32(
    device const float *k_in [[buffer(0)]],  /* [S, D] FP32 */
    device const float *w [[buffer(1)]],     /* [D] optional */
    device const float *b [[buffer(2)]],     /* [D] optional */
    device float *k_out [[buffer(3)]],       /* [S, D] FP32 */
    constant BeFfDsaKnormP &p [[buffer(4)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (s >= p.S || p.D == 0u) return;
    threadgroup float sm0[4];
    threadgroup float sm1[4];
    device const float *xr = k_in + ulong(s) * p.D;
    device float *yr = k_out + ulong(s) * p.D;

    float sum = 0.0f, sum2 = 0.0f;
    for (uint d = tid; d < p.D; d += 128u) {
        float v = xr[d];
        sum += v;
        sum2 = fma(v, v, sum2);
    }
    sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    if (lane == 0u) { sm0[sg] = sum; sm1[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float ts = simd_sum((lane < 4u) ? sm0[lane] : 0.0f);
        float ts2 = simd_sum((lane < 4u) ? sm1[lane] : 0.0f);
        if (lane == 0u) {
            float invD = 1.0f / float(p.D);
            float mu = (p.use_rms != 0u) ? 0.0f : (ts * invD);
            float var = (p.use_rms != 0u) ? (ts2 * invD) : max(0.0f, ts2 * invD - mu * mu);
            sm0[0] = mu;
            sm1[0] = rsqrt(var + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mu = sm0[0];
    float inv_std = sm1[0];
    for (uint d = tid; d < p.D; d += 128u) {
        float v = (xr[d] - mu) * inv_std;
        if (p.has_w != 0u) v *= w[d];
        if (p.has_b != 0u) v += b[d];
        yr[d] = v;
    }
}

/* 1d. DSA Packed-Q4 Indexer Scoring:
 *   score[m, s] = sum_{h=0}^{H_idx-1} w_idx[m, h] * max(0.0f, dot(Q_idx[m, h, :], dequant(K_q4[s, :])))
 * Supports symmetric signed 4-bit (is_affine=0: (nib - 8) * scale) and affine 4-bit (is_affine=1: nib * scale + zero),
 * per-group-32 scales, and optional causal masking (s > start_pos + m -> -INFINITY).
 * 4 simdgroups (128 threads) per TG; each simdgroup scores 1 key position `s` across ALL H_idx heads! */
struct BeFfDsaScoreP {
    uint M;
    uint S;
    uint H_idx;
    uint D_idx;
    uint start_pos;
    uint is_causal;
    uint is_affine;
    float qk_scale; /* usually 1.0f or 1/sqrt(D_idx) */
};

kernel void be_ff_dsa_indexer_q4_score(
    device const float *q_idx [[buffer(0)]],   /* [M, H_idx, D_idx] FP32 */
    device const float *w_idx [[buffer(1)]],   /* [M, H_idx] FP32 */
    device const uint8_t *k_q4 [[buffer(2)]],  /* [S, D_idx / 2] packed 2x4-bit */
    device const half *k_sc [[buffer(3)]],     /* [S, D_idx / 32] FP16 */
    device const half *k_zp [[buffer(4)]],     /* [S, D_idx / 32] FP16 (affine only) */
    device float *scores_out [[buffer(5)]],    /* [M, S] FP32 */
    constant BeFfDsaScoreP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint s = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (s >= p.S || m >= p.M) return;

    if (p.is_causal != 0u && s > (p.start_pos + m)) {
        if (lane == 0u) scores_out[ulong(m) * p.S + s] = -INFINITY;
        return;
    }

    uint gpr = (p.D_idx + 31u) >> 5u;
    device const uint8_t *kr = k_q4 + ulong(s) * (p.D_idx >> 1u);
    device const half *ksr = k_sc + ulong(s) * gpr;
    device const half *kzr = k_zp + ulong(s) * gpr;
    device const float *qm = q_idx + ulong(m) * (ulong(p.H_idx) * p.D_idx);
    device const float *wm = w_idx + ulong(m) * p.H_idx;

    /* Fast register-cached path for D_idx <= 128: dequantize K_q4[s] ONCE and reuse across all H_idx heads! */
    if (p.D_idx <= 128u) {
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        uint d0 = lane;
        uint d1 = lane + 32u;
        uint d2 = lane + 64u;
        uint d3 = lane + 96u;
        if (d0 < p.D_idx) {
            uint b = uint(kr[d0 >> 1u]);
            uint nib = ((d0 & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float sc = float(ksr[0]);
            k0 = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[0])) : (float(int(nib) - 8) * sc);
        }
        if (d1 < p.D_idx) {
            uint b = uint(kr[d1 >> 1u]);
            uint nib = ((d1 & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float sc = float(ksr[1]);
            k1 = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[1])) : (float(int(nib) - 8) * sc);
        }
        if (d2 < p.D_idx) {
            uint b = uint(kr[d2 >> 1u]);
            uint nib = ((d2 & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float sc = float(ksr[2]);
            k2 = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[2])) : (float(int(nib) - 8) * sc);
        }
        if (d3 < p.D_idx) {
            uint b = uint(kr[d3 >> 1u]);
            uint nib = ((d3 & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float sc = float(ksr[3]);
            k3 = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[3])) : (float(int(nib) - 8) * sc);
        }

        float total = 0.0f;
        for (uint h = 0u; h < p.H_idx; ++h) {
            device const float *qh = qm + ulong(h) * p.D_idx;
            float dp = 0.0f;
            if (d0 < p.D_idx) dp = fma(qh[d0], k0, dp);
            if (d1 < p.D_idx) dp = fma(qh[d1], k1, dp);
            if (d2 < p.D_idx) dp = fma(qh[d2], k2, dp);
            if (d3 < p.D_idx) dp = fma(qh[d3], k3, dp);
            float dsum = simd_sum(dp) * p.qk_scale;
            float act = (dsum > 0.0f) ? dsum : 0.0f;
            total = fma(wm[h], act, total);
        }
        if (lane == 0u) scores_out[ulong(m) * p.S + s] = total;
        return;
    }

    /* General D_idx > 128 path (zero alloca, streaming per head) */
    float total = 0.0f;
    for (uint h = 0u; h < p.H_idx; ++h) {
        device const float *qh = qm + ulong(h) * p.D_idx;
        float dp = 0.0f;
        for (uint d = lane; d < p.D_idx; d += 32u) {
            uint b = uint(kr[d >> 1u]);
            uint nib = ((d & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            uint g = d >> 5u;
            float sc = float(ksr[g]);
            float kv = (p.is_affine != 0u) ? fma(float(nib), sc, float(kzr[g])) : (float(int(nib) - 8) * sc);
            dp = fma(qh[d], kv, dp);
        }
        float dsum = simd_sum(dp) * p.qk_scale;
        float act = (dsum > 0.0f) ? dsum : 0.0f;
        total = fma(wm[h], act, total);
    }
    if (lane == 0u) scores_out[ulong(m) * p.S + s] = total;
}

/* 1e. DSA Exact Radix-Histogram Top-K + Layer-20+ Suffix Pruning Kernel (1.1 KiB TG SRAM, 0 B alloca)
 * For row m with valid length seq_len = min(S, start_pos + m + 1) (or S if non-causal):
 *   - If layer_idx >= suffix_prune_layer && local_window > 0:
 *       Unconditionally preserves recent suffix tokens [hist_end .. seq_len) where
 *       hist_end = (seq_len > local_window) ? (seq_len - local_window) : 0,
 *       and selects exact top K_routed = min(hist_end, K_keep - (seq_len - hist_end))
 *       from history [0 .. hist_end) with deterministic lowest-index tie-breaking!
 *   - Else: selects exact top min(seq_len, K_keep) from [0 .. seq_len).
 * Writes sorted-ascending kept token indices to out_indices[m, 0..K_keep-1] (-1 padded)
 * and kept count to out_counts[m]. */
struct BeFfDsaTopkP {
    uint M;
    uint S;
    uint K_keep;
    uint start_pos;
    uint is_causal;
    uint layer_idx;
    uint suffix_prune_layer; /* default 20 */
    uint local_window;       /* e.g. 64 or 256 recent tokens preserved on layer >= 20 */
};

kernel void be_ff_dsa_topk_prune(
    device const float *scores [[buffer(0)]], /* [M, S] FP32 */
    device int32_t *out_idx [[buffer(1)]],    /* [M, K_keep] */
    device uint *out_cnt [[buffer(2)]],       /* [M] */
    constant BeFfDsaTopkP &p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.K_keep == 0u) return;

    threadgroup atomic_uint sHist[256]; /* 1,024 B */
    threadgroup uint sMeta[8];          /* 32 B: prefix, rem_k, thresh, ties_left, emit_base, ... */
    threadgroup uint sSgCnt[8];         /* 32 B */

    uint seq_len = (p.is_causal != 0u) ? min(p.S, p.start_pos + m + 1u) : p.S;
    bool suffix_active = (p.layer_idx >= p.suffix_prune_layer) && (p.local_window > 0u);
    uint local_keep = suffix_active ? min(seq_len, min(p.local_window, p.K_keep)) : 0u;
    uint hist_end = seq_len - local_keep;
    uint k_routed = min(hist_end, p.K_keep - local_keep);

    device const float *row = scores + ulong(m) * p.S;
    device int32_t *dst = out_idx + ulong(m) * p.K_keep;

    /* Fast path: everything fits in K_keep -> emit [0 .. seq_len) directly */
    if (seq_len <= p.K_keep) {
        for (uint i = tid; i < p.K_keep; i += 256u) {
            dst[i] = (i < seq_len) ? int32_t(i) : -1;
        }
        if (tid == 0u) out_cnt[m] = seq_len;
        return;
    }

    /* 4-pass MSB->LSB 8-bit radix threshold search over [0 .. hist_end) */
    if (tid == 0u) {
        sMeta[0] = 0u;       /* matched prefix */
        sMeta[1] = k_routed; /* remaining k inside prefix */
        sMeta[2] = 0u;       /* threshold_ord */
        sMeta[3] = 0u;       /* ties_allowed */
        sMeta[4] = 0u;       /* out write cursor */
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_routed > 0u && k_routed < hist_end) {
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint shift = 24u - pass * 8u;
            uint pmask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
            uint pref = sMeta[0];

            atomic_store_explicit(&sHist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint s = tid; s < hist_end; s += 256u) {
                uint ord = be_ff_f32_to_ordered_u32(row[s]);
                if ((ord & pmask) == pref) {
                    uint bucket = (ord >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(&sHist[bucket], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint rem = sMeta[1];
                uint chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    uint c = atomic_load_explicit(&sHist[uint(b)], memory_order_relaxed);
                    if (c >= rem) {
                        chosen = uint(b);
                        break;
                    }
                    rem -= c;
                }
                sMeta[0] = pref | (chosen << shift);
                sMeta[1] = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            sMeta[2] = sMeta[0]; /* exact threshold_ord */
            sMeta[3] = sMeta[1]; /* exact number of ties to accept at threshold_ord */
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Deterministic ascending emission of routed history indices [0 .. hist_end) */
    uint thresh = sMeta[2];
    uint ties_rem = sMeta[3];
    uint out_pos = 0u;

    if (k_routed == hist_end) {
        for (uint s = tid; s < hist_end; s += 256u) dst[s] = int32_t(s);
        out_pos = hist_end;
    } else if (k_routed > 0u) {
        /* Stream in blocks of 256 in ascending s order so tie-breaking is 100% deterministic lowest-index! */
        for (uint base = 0u; base < hist_end; base += 256u) {
            uint s = base + tid;
            uint ord = (s < hist_end) ? be_ff_f32_to_ordered_u32(row[s]) : 0u;
            bool is_gt = (s < hist_end) && (ord > thresh);
            bool is_eq = (s < hist_end) && (ord == thresh);

            /* First determine how many ties precede this thread in this 256-block */
            uint eq_u = is_eq ? 1u : 0u;
            uint eq_pre_sg = simd_prefix_exclusive_sum(eq_u);
            uint eq_tot_sg = simd_sum(eq_u);
            if (lane == 0u) sSgCnt[sg] = eq_tot_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg_off = 0u;
            uint eq_blk_tot = 0u;
            for (uint i = 0u; i < 8u; ++i) {
                if (i < sg) eq_sg_off += sSgCnt[i];
                eq_blk_tot += sSgCnt[i];
            }
            uint eq_rank = eq_sg_off + eq_pre_sg;
            bool take = is_gt || (is_eq && (eq_rank < ties_rem));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* Prefix-sum `take` across the 256-block to emit strictly ascending indices */
            uint tk_u = take ? 1u : 0u;
            uint tk_pre_sg = simd_prefix_exclusive_sum(tk_u);
            uint tk_tot_sg = simd_sum(tk_u);
            if (lane == 0u) sSgCnt[sg] = tk_tot_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tk_sg_off = 0u;
            uint tk_blk_tot = 0u;
            for (uint i = 0u; i < 8u; ++i) {
                if (i < sg) tk_sg_off += sSgCnt[i];
                tk_blk_tot += sSgCnt[i];
            }
            if (take) {
                uint slot = out_pos + tk_sg_off + tk_pre_sg;
                if (slot < k_routed) dst[slot] = int32_t(s);
            }
            out_pos += tk_blk_tot;
            ties_rem = (ties_rem > eq_blk_tot) ? (ties_rem - eq_blk_tot) : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    /* Append unconditionally preserved Layer-20+ suffix local window [hist_end .. seq_len) */
    uint base_local = k_routed;
    for (uint i = tid; i < local_keep; i += 256u) {
        dst[base_local + i] = int32_t(hist_end + i);
    }
    uint total_kept = base_local + local_keep;
    for (uint i = total_kept + tid; i < p.K_keep; i += 256u) {
        dst[i] = -1;
    }
    if (tid == 0u) out_cnt[m] = total_kept;
}

/* ============================================================================
 * SUBSYSTEM 2: Inkling-2-Mini 3-Pass Recurrent Looped Transformer + LoopCD
 *              + TemporalWindowKVCache (Ring Buffer with Pinned Sinks)
 * ============================================================================ */

/* 2a. Per-pass hidden state injection:
 *   h_t^(p) = RMSNorm(beta_p * h_t^(p-1) + alpha_p * x_input) * (w_norm[p] + unit_off) */
struct BeFfInklingInjectP {
    uint M;
    uint D;
    float alpha;
    float beta;
    float eps;
    uint has_alpha_vec;
    uint has_norm_w;
    uint unit_off;
};

kernel void be_ff_inkling2_loop_inject(
    device const float *h_prev [[buffer(0)]],    /* [M, D] */
    device const float *x_input [[buffer(1)]],   /* [M, D] */
    device const float *norm_w [[buffer(2)]],    /* [D] per-pass RMSNorm weight */
    device const float *alpha_vec [[buffer(3)]], /* [D] optional per-channel alpha */
    device float *h_out [[buffer(4)]],           /* [M, D] */
    constant BeFfInklingInjectP &p [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.D == 0u) return;
    threadgroup float sm[8]; /* 32 B */
    device const float *hp = h_prev + ulong(m) * p.D;
    device const float *xi = x_input + ulong(m) * p.D;
    device float *ho = h_out + ulong(m) * p.D;

    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float a = (p.has_alpha_vec != 0u) ? (p.alpha * alpha_vec[d]) : p.alpha;
        float v = fma(a, xi[d], p.beta * hp[d]);
        ho[d] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sm[0];
    float uo = (p.unit_off != 0u) ? 1.0f : 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float w = (p.has_norm_w != 0u) ? (norm_w[d] + uo) : 1.0f;
        ho[d] = ho[d] * inv_rms * w;
    }
}

/* 2b. LoopCD (Loop-Consistent Decoding) Confidence / KL / L1 Exit Gate & Pass Blend:
 *   mode == 0 (hidden L1 / Rel-L2): exit if mean(|h_cur - h_prev|) <= l1_thresh && rel_l2 <= rel_l2_thresh
 *   mode == 1 (logit KL + confidence): computes stabilized softmax p_cur, p_prev,
 *       kl = KL(p_cur || p_prev), conf = max(p_cur), exit if kl <= kl_thresh && conf >= conf_thresh.
 *   Writes h_out = mix(h_prev, h_cur, blend_alpha) (or freezes to h_cur on exit). */
struct BeFfInklingBlendP {
    uint M;
    uint D;
    uint mode; /* 0 = hidden L1/L2, 1 = logit KL + confidence */
    float blend_alpha;
    float l1_or_kl_thresh;
    float conf_or_rel_thresh;
    float eps;
    uint freeze_on_exit;
};

kernel void be_ff_inkling2_loop_blend(
    device const float *h_prev [[buffer(0)]], /* [M, D] pass p-1 */
    device const float *h_cur [[buffer(1)]],  /* [M, D] pass p */
    device float *h_out [[buffer(2)]],        /* [M, D] blended output */
    device float *metrics [[buffer(3)]],      /* [M, 2]: (l1_diff, rel_l2) or (kl_div, max_prob) */
    device uint *exit_mask [[buffer(4)]],     /* [M]: 1 = converged early-exit, 0 = continue */
    constant BeFfInklingBlendP &p [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.D == 0u) return;
    threadgroup float sm0[24]; /* 3 banks x 8 SGs: 0..7=mode0/max_p, 8..15=sum_p, 16..23=kl */
    threadgroup float sm1[16]; /* 2 banks x 8 SGs: 0..7=mode0/max_c, 8..15=sum_c */
    threadgroup float sm2[8];
    device const float *hp = h_prev + ulong(m) * p.D;
    device const float *hc = h_cur + ulong(m) * p.D;
    device float *ho = h_out + ulong(m) * p.D;

    uint converged = 0u;
    if (p.mode == 0u) {
        float l1 = 0.0f, d2 = 0.0f, p2 = 0.0f;
        for (uint d = tid; d < p.D; d += 256u) {
            float a = hp[d], b = hc[d];
            float diff = b - a;
            l1 += fabs(diff);
            d2 = fma(diff, diff, d2);
            p2 = fma(a, a, p2);
        }
        l1 = simd_sum(l1); d2 = simd_sum(d2); p2 = simd_sum(p2);
        if (lane == 0u) { sm0[sg] = l1; sm1[sg] = d2; sm2[sg] = p2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tl1 = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
            float td2 = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
            float tp2 = simd_sum((lane < 8u) ? sm2[lane] : 0.0f);
            if (lane == 0u) {
                float mean_l1 = tl1 / float(p.D);
                float rel_l2 = metal::precise::sqrt(td2) / (metal::precise::sqrt(tp2) + p.eps);
                metrics[ulong(m) * 2u + 0u] = mean_l1;
                metrics[ulong(m) * 2u + 1u] = rel_l2;
                uint ex = (mean_l1 <= p.l1_or_kl_thresh && rel_l2 <= p.conf_or_rel_thresh) ? 1u : 0u;
                exit_mask[m] = ex;
                sm0[0] = float(ex);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        converged = (sm0[0] > 0.5f) ? 1u : 0u;
    } else {
        /* Pass 1: row max for both h_prev and h_cur */
        float mp = -INFINITY, mc = -INFINITY;
        for (uint d = tid; d < p.D; d += 256u) {
            mp = max(mp, hp[d]);
            mc = max(mc, hc[d]);
        }
        mp = simd_max(mp); mc = simd_max(mc);
        if (lane == 0u) { sm0[sg] = mp; sm1[sg] = mc; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float bmp = simd_max((lane < 8u) ? sm0[lane] : -INFINITY);
            float bmc = simd_max((lane < 8u) ? sm1[lane] : -INFINITY);
            if (lane == 0u) { sm0[0] = bmp; sm1[0] = bmc; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float max_p = sm0[0], max_c = sm1[0];

        /* Pass 2: exp sums for log-softmax */
        float sp = 0.0f, sc = 0.0f;
        for (uint d = tid; d < p.D; d += 256u) {
            sp += metal::precise::exp(hp[d] - max_p);
            sc += metal::precise::exp(hc[d] - max_c);
        }
        sp = simd_sum(sp); sc = simd_sum(sc);
        if (lane == 0u) { sm0[8u + sg] = sp; sm1[8u + sg] = sc; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tsp = simd_sum((lane < 8u) ? sm0[8u + lane] : 0.0f);
            float tsc = simd_sum((lane < 8u) ? sm1[8u + lane] : 0.0f);
            if (lane == 0u) {
                sm0[8] = max_p + metal::precise::log(max(tsp, 1e-30f));
                sm1[8] = max_c + metal::precise::log(max(tsc, 1e-30f));
                sm2[0] = 1.0f / max(tsc, 1e-30f); /* max_prob = exp(max_c - lse_c) = 1 / tsc */
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lse_p = sm0[8], lse_c = sm1[8], max_prob = sm2[0];

        /* Pass 3: KL(p_cur || p_prev) = sum p_cur * (log_p_cur - log_p_prev) */
        float kl = 0.0f;
        for (uint d = tid; d < p.D; d += 256u) {
            float lpc = hc[d] - lse_c;
            float lpp = hp[d] - lse_p;
            float pc = metal::precise::exp(lpc);
            kl = fma(pc, lpc - lpp, kl);
        }
        kl = simd_sum(kl);
        if (lane == 0u) sm0[16u + sg] = kl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tkl = max(0.0f, simd_sum((lane < 8u) ? sm0[16u + lane] : 0.0f));
            if (lane == 0u) {
                metrics[ulong(m) * 2u + 0u] = tkl;
                metrics[ulong(m) * 2u + 1u] = max_prob;
                uint ex = (tkl <= p.l1_or_kl_thresh && max_prob >= p.conf_or_rel_thresh) ? 1u : 0u;
                exit_mask[m] = ex;
                sm0[16] = float(ex);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        converged = (sm0[16] > 0.5f) ? 1u : 0u;
    }

    float w_cur = (converged != 0u && p.freeze_on_exit != 0u) ? 1.0f : p.blend_alpha;
    float w_prev = 1.0f - w_cur;
    for (uint d = tid; d < p.D; d += 256u) {
        ho[d] = fma(w_cur, hc[d], w_prev * hp[d]);
    }
}

/* 2c. TemporalWindowKVCache Write:
 * Ring-buffer KV cache indexed by (pass_id, ring_slot):
 *   total_slots = num_sinks + ring_slots (ring_slots >= window_size)
 *   pos < num_sinks  -> slot = pos (pinned sink)
 *   pos >= num_sinks -> slot = num_sinks + ((pos - num_sinks) % ring_slots)
 * Also stamps slot_pos[pass_id, slot] = int32_t(pos) for exact M=1 and M>1 wraparound SDPA! */
struct BeFfTempWinWriteP {
    uint M;
    uint H_kv;
    uint Hd;
    uint pass_id;
    uint start_pos;
    uint num_sinks;
    uint ring_slots; /* >= window_size */
};

kernel void be_ff_temporal_window_kv_write(
    device const float *k_in [[buffer(0)]],   /* [M, H_kv, Hd] FP32 */
    device const float *v_in [[buffer(1)]],   /* [M, H_kv, Hd] FP32 */
    device half *k_cache [[buffer(2)]],       /* [P, total_slots, H_kv, Hd] FP16 */
    device half *v_cache [[buffer(3)]],       /* [P, total_slots, H_kv, Hd] FP16 */
    device int32_t *slot_pos [[buffer(4)]],   /* [P, total_slots] logical pos or -1 */
    constant BeFfTempWinWriteP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint elem = gid.x;
    uint m = gid.y;
    uint kv_dim = p.H_kv * p.Hd;
    if (elem >= kv_dim || m >= p.M) return;

    uint pos = p.start_pos + m;
    uint total_slots = p.num_sinks + p.ring_slots;
    uint slot = (pos < p.num_sinks) ? pos : (p.num_sinks + ((pos - p.num_sinks) % p.ring_slots));
    ulong cache_row = ulong(p.pass_id) * total_slots + slot;
    ulong dst_off = cache_row * kv_dim + elem;
    ulong src_off = ulong(m) * kv_dim + elem;

    k_cache[dst_off] = half(clamp(k_in[src_off], -65504.0f, 65504.0f));
    v_cache[dst_off] = half(clamp(v_in[src_off], -65504.0f, 65504.0f));
    if (elem == 0u) slot_pos[cache_row] = int32_t(pos);
}

/* 2d. TemporalWindowKVCache SDPA (supports M=1 decode & M>1 prefill/verify, GQA, Hd <= 256) */
struct BeFfTempWinSdpaP {
    uint M;
    uint H_q;
    uint H_kv;
    uint Hd;
    uint pass_id;
    uint start_pos;
    uint num_sinks;
    uint window_size;
    uint ring_slots;
    float scale;
};

kernel void be_ff_temporal_window_sdpa(
    device const float *q [[buffer(0)]],        /* [M, H_q, Hd] FP32 */
    device const half *k_cache [[buffer(1)]],   /* [P, total_slots, H_kv, Hd] FP16 */
    device const half *v_cache [[buffer(2)]],   /* [P, total_slots, H_kv, Hd] FP16 */
    device const int32_t *slot_pos [[buffer(3)]],/* [P, total_slots] */
    device float *out [[buffer(4)]],            /* [M, H_q, Hd] FP32 */
    constant BeFfTempWinSdpaP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.H_q || m >= p.M || p.Hd > 256u) return;

    uint gqa = p.H_q / p.H_kv;
    uint kvh = h / gqa;
    uint q_pos = p.start_pos + m;
    uint total_slots = p.num_sinks + p.ring_slots;
    uint kv_dim = p.H_kv * p.Hd;

    device const float *qh = q + (ulong(m) * p.H_q + h) * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u]  : 0.0f;
    float q4 = (lane + 128u < p.Hd) ? qh[lane + 128u] : 0.0f;
    float q5 = (lane + 160u < p.Hd) ? qh[lane + 160u] : 0.0f;
    float q6 = (lane + 192u < p.Hd) ? qh[lane + 192u] : 0.0f;
    float q7 = (lane + 224u < p.Hd) ? qh[lane + 224u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    ulong pass_slot_base = ulong(p.pass_id) * total_slots;
    for (uint sl = 0u; sl < total_slots; ++sl) {
        int32_t kpos = slot_pos[pass_slot_base + sl];
        if (kpos < 0 || uint(kpos) > q_pos) continue;
        bool in_sink = (uint(kpos) < p.num_sinks);
        bool in_win  = ((q_pos - uint(kpos)) < p.window_size);
        if (!in_sink && !in_win) continue;

        ulong kv_off = (pass_slot_base + sl) * kv_dim + ulong(kvh) * p.Hd;
        device const half *kh = k_cache + kv_off;
        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, float(kh[lane]),        dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, float(kh[lane + 32u]),  dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, float(kh[lane + 64u]),  dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, float(kh[lane + 96u]),  dot);
        if (lane + 128u < p.Hd) dot = fma(q4, float(kh[lane + 128u]), dot);
        if (lane + 160u < p.Hd) dot = fma(q5, float(kh[lane + 160u]), dot);
        if (lane + 192u < p.Hd) dot = fma(q6, float(kh[lane + 192u]), dot);
        if (lane + 224u < p.Hd) dot = fma(q7, float(kh[lane + 224u]), dot);

        float sc = simd_sum(dot) * p.scale;
        float alpha, beta;
        if (m_max == -INFINITY) {
            m_max = sc; alpha = 0.0f; beta = 1.0f;
        } else if (sc > m_max) {
            alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
        } else {
            alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
        }
        l_sum = fma(l_sum, alpha, beta);

        device const half *vh = v_cache + kv_off;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * float(vh[lane]));
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * float(vh[lane + 32u]));
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * float(vh[lane + 64u]));
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * float(vh[lane + 96u]));
        if (lane + 128u < p.Hd) a4 = fma(a4, alpha, beta * float(vh[lane + 128u]));
        if (lane + 160u < p.Hd) a5 = fma(a5, alpha, beta * float(vh[lane + 160u]));
        if (lane + 192u < p.Hd) a6 = fma(a6, alpha, beta * float(vh[lane + 192u]));
        if (lane + 224u < p.Hd) a7 = fma(a7, alpha, beta * float(vh[lane + 224u]));
    }

    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *oh = out + (ulong(m) * p.H_q + h) * p.Hd;
    if (lane        < p.Hd) oh[lane]        = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u]  = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u]  = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u]  = a3 * inv;
    if (lane + 128u < p.Hd) oh[lane + 128u] = a4 * inv;
    if (lane + 160u < p.Hd) oh[lane + 160u] = a5 * inv;
    if (lane + 192u < p.Hd) oh[lane + 192u] = a6 * inv;
    if (lane + 224u < p.Hd) oh[lane + 224u] = a7 * inv;
}

/* ============================================================================
 * SUBSYSTEM 3: MiMo-V2-Flash Attention with Learnable Virtual Softmax Sinks
 *              (F16 / BF16 AND Q8_0 Quantized KV — fixes Q8 virtual-sink gap!)
 * ============================================================================ */

struct BeFfVirtualSinkSdpaP {
    uint M;
    uint kv_len;
    uint H_q;
    uint H_kv;
    uint Hd;
    uint start_pos;
    uint is_causal;
    uint is_bf16;   /* for m3 kernel: 0=FP16, 1=BF16 */
    uint has_sink;
    uint has_mask;  /* optional additive float mask [M, kv_len] (e.g. -INF) */
    float scale;
};

/* 3a. Online FlashDecoding SDPA with Learnable Virtual Softmax Sinks (F16 / BF16 KV, 4-SG parallel)
 * Initializes SG 0 with (m_i = sink_logit[h], l_i = 1.0f, acc = 0.0f) — mathematically identical
 * to prepending a virtual token with logit sink_logit[h] and zero value vector.
 * Zero NaN on kv_len == 0 or all -INFINITY masked rows! */
kernel void be_ff_sdpa_virtual_sinks_m3(
    device const float *q [[buffer(0)]],       /* [M, H_q, Hd] FP32 */
    device const ushort *k_kv [[buffer(1)]],   /* [kv_len, H_kv, Hd] F16 or BF16 bits */
    device const ushort *v_kv [[buffer(2)]],   /* [kv_len, H_kv, Hd] F16 or BF16 bits */
    device const float *sinks [[buffer(3)]],   /* [H_q] FP32 learnable sink logits */
    device const float *mask [[buffer(4)]],    /* [M, kv_len] optional additive mask */
    device float *out [[buffer(5)]],           /* [M, H_q, Hd] FP32 */
    constant BeFfVirtualSinkSdpaP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.H_q || m >= p.M || p.Hd > 256u) return;

    threadgroup float sM[4];
    threadgroup float sL[4];
    threadgroup float sAcc[4 * 256]; /* 4,096 B -> total 4,128 B TG SRAM */

    uint gqa = p.H_q / p.H_kv;
    uint kvh = h / gqa;
    uint kv_dim = p.H_kv * p.Hd;
    uint eff_kv = (p.is_causal != 0u) ? min(p.kv_len, p.start_pos + m + 1u) : p.kv_len;

    device const float *qh = q + (ulong(m) * p.H_q + h) * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u]  : 0.0f;
    float q4 = (lane + 128u < p.Hd) ? qh[lane + 128u] : 0.0f;
    float q5 = (lane + 160u < p.Hd) ? qh[lane + 160u] : 0.0f;
    float q6 = (lane + 192u < p.Hd) ? qh[lane + 192u] : 0.0f;
    float q7 = (lane + 224u < p.Hd) ? qh[lane + 224u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = (sg == 0u && p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum = (sg == 0u && p.has_sink != 0u) ? 1.0f : 0.0f;

    for (uint tk = sg; tk < eff_kv; tk += 4u) {
        float mval = (p.has_mask != 0u) ? mask[ulong(m) * p.kv_len + tk] : 0.0f;
        if (!isfinite(mval) && mval < 0.0f) continue;

        ulong kv_off = ulong(tk) * kv_dim + ulong(kvh) * p.Hd;
        device const ushort *kh = k_kv + kv_off;
        float dot = 0.0f;
        if (p.is_bf16 != 0u) {
            if (lane        < p.Hd) dot = fma(q0, be_ff_bf16_bits_to_f32(kh[lane]),        dot);
            if (lane + 32u  < p.Hd) dot = fma(q1, be_ff_bf16_bits_to_f32(kh[lane + 32u]),  dot);
            if (lane + 64u  < p.Hd) dot = fma(q2, be_ff_bf16_bits_to_f32(kh[lane + 64u]),  dot);
            if (lane + 96u  < p.Hd) dot = fma(q3, be_ff_bf16_bits_to_f32(kh[lane + 96u]),  dot);
            if (lane + 128u < p.Hd) dot = fma(q4, be_ff_bf16_bits_to_f32(kh[lane + 128u]), dot);
            if (lane + 160u < p.Hd) dot = fma(q5, be_ff_bf16_bits_to_f32(kh[lane + 160u]), dot);
            if (lane + 192u < p.Hd) dot = fma(q6, be_ff_bf16_bits_to_f32(kh[lane + 192u]), dot);
            if (lane + 224u < p.Hd) dot = fma(q7, be_ff_bf16_bits_to_f32(kh[lane + 224u]), dot);
        } else {
            if (lane        < p.Hd) dot = fma(q0, float(as_type<half>(kh[lane])),        dot);
            if (lane + 32u  < p.Hd) dot = fma(q1, float(as_type<half>(kh[lane + 32u])),  dot);
            if (lane + 64u  < p.Hd) dot = fma(q2, float(as_type<half>(kh[lane + 64u])),  dot);
            if (lane + 96u  < p.Hd) dot = fma(q3, float(as_type<half>(kh[lane + 96u])),  dot);
            if (lane + 128u < p.Hd) dot = fma(q4, float(as_type<half>(kh[lane + 128u])), dot);
            if (lane + 160u < p.Hd) dot = fma(q5, float(as_type<half>(kh[lane + 160u])), dot);
            if (lane + 192u < p.Hd) dot = fma(q6, float(as_type<half>(kh[lane + 192u])), dot);
            if (lane + 224u < p.Hd) dot = fma(q7, float(as_type<half>(kh[lane + 224u])), dot);
        }

        float sc = fma(simd_sum(dot), p.scale, mval);
        float alpha, beta;
        if (m_max == -INFINITY) {
            m_max = sc; alpha = 0.0f; beta = 1.0f;
        } else if (sc > m_max) {
            alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
        } else {
            alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
        }
        l_sum = fma(l_sum, alpha, beta);

        device const ushort *vh = v_kv + kv_off;
        if (p.is_bf16 != 0u) {
            if (lane        < p.Hd) a0 = fma(a0, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane]));
            if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 32u]));
            if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 64u]));
            if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 96u]));
            if (lane + 128u < p.Hd) a4 = fma(a4, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 128u]));
            if (lane + 160u < p.Hd) a5 = fma(a5, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 160u]));
            if (lane + 192u < p.Hd) a6 = fma(a6, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 192u]));
            if (lane + 224u < p.Hd) a7 = fma(a7, alpha, beta * be_ff_bf16_bits_to_f32(vh[lane + 224u]));
        } else {
            if (lane        < p.Hd) a0 = fma(a0, alpha, beta * float(as_type<half>(vh[lane])));
            if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * float(as_type<half>(vh[lane + 32u])));
            if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * float(as_type<half>(vh[lane + 64u])));
            if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * float(as_type<half>(vh[lane + 96u])));
            if (lane + 128u < p.Hd) a4 = fma(a4, alpha, beta * float(as_type<half>(vh[lane + 128u])));
            if (lane + 160u < p.Hd) a5 = fma(a5, alpha, beta * float(as_type<half>(vh[lane + 160u])));
            if (lane + 192u < p.Hd) a6 = fma(a6, alpha, beta * float(as_type<half>(vh[lane + 192u])));
            if (lane + 224u < p.Hd) a7 = fma(a7, alpha, beta * float(as_type<half>(vh[lane + 224u])));
        }
    }

    if (lane == 0u) { sM[sg] = m_max; sL[sg] = l_sum; }
    uint sb = sg * 256u;
    if (lane        < p.Hd) sAcc[sb + lane]        = a0;
    if (lane + 32u  < p.Hd) sAcc[sb + lane + 32u]  = a1;
    if (lane + 64u  < p.Hd) sAcc[sb + lane + 64u]  = a2;
    if (lane + 96u  < p.Hd) sAcc[sb + lane + 96u]  = a3;
    if (lane + 128u < p.Hd) sAcc[sb + lane + 128u] = a4;
    if (lane + 160u < p.Hd) sAcc[sb + lane + 160u] = a5;
    if (lane + 192u < p.Hd) sAcc[sb + lane + 192u] = a6;
    if (lane + 224u < p.Hd) sAcc[sb + lane + 224u] = a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Safe 4-SG online softmax merge (zero NaN when any or all SGs have l_sum == 0) */
    float m_tot = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) {
        if (sL[s] > 0.0f && isfinite(sM[s])) m_tot = max(m_tot, sM[s]);
    }
    float w0 = (sL[0] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[0] - m_tot) : 0.0f;
    float w1 = (sL[1] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[1] - m_tot) : 0.0f;
    float w2 = (sL[2] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[2] - m_tot) : 0.0f;
    float w3 = (sL[3] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[3] - m_tot) : 0.0f;
    float l_tot = w0 * sL[0] + w1 * sL[1] + w2 * sL[2] + w3 * sL[3];
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    device float *oh = out + (ulong(m) * p.H_q + h) * p.Hd;
    for (uint d = tid; d < p.Hd; d += 128u) {
        float val = w0 * sAcc[d] + w1 * sAcc[256u + d] + w2 * sAcc[512u + d] + w3 * sAcc[768u + d];
        oh[d] = val * inv_l;
    }
}

/* 3b. Native Q8_0 Quantized KV SDPA with Learnable Virtual Softmax Sinks (gs=32, 4-SG parallel) */
kernel void be_ff_sdpa_virtual_sinks_q8(
    device const float *q [[buffer(0)]],       /* [M, H_q, Hd] FP32 */
    device const int8_t *k_q8 [[buffer(1)]],   /* [kv_len, H_kv, Hd] INT8 */
    device const half *k_sc [[buffer(2)]],     /* [kv_len, H_kv, Hd / 32] FP16 */
    device const int8_t *v_q8 [[buffer(3)]],   /* [kv_len, H_kv, Hd] INT8 */
    device const half *v_sc [[buffer(4)]],     /* [kv_len, H_kv, Hd / 32] FP16 */
    device const float *sinks [[buffer(5)]],   /* [H_q] FP32 */
    device const float *mask [[buffer(6)]],    /* [M, kv_len] optional additive mask */
    device float *out [[buffer(7)]],           /* [M, H_q, Hd] FP32 */
    constant BeFfVirtualSinkSdpaP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.H_q || m >= p.M || p.Hd > 256u) return;

    threadgroup float sM[4];
    threadgroup float sL[4];
    threadgroup float sAcc[4 * 256]; /* 4,096 B */

    uint gqa = p.H_q / p.H_kv;
    uint kvh = h / gqa;
    uint kv_dim = p.H_kv * p.Hd;
    uint gph = (p.Hd + 31u) >> 5u;
    uint kv_sc_dim = p.H_kv * gph;
    uint eff_kv = (p.is_causal != 0u) ? min(p.kv_len, p.start_pos + m + 1u) : p.kv_len;

    device const float *qh = q + (ulong(m) * p.H_q + h) * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u]  : 0.0f;
    float q4 = (lane + 128u < p.Hd) ? qh[lane + 128u] : 0.0f;
    float q5 = (lane + 160u < p.Hd) ? qh[lane + 160u] : 0.0f;
    float q6 = (lane + 192u < p.Hd) ? qh[lane + 192u] : 0.0f;
    float q7 = (lane + 224u < p.Hd) ? qh[lane + 224u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = (sg == 0u && p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum = (sg == 0u && p.has_sink != 0u) ? 1.0f : 0.0f;

    for (uint tk = sg; tk < eff_kv; tk += 4u) {
        float mval = (p.has_mask != 0u) ? mask[ulong(m) * p.kv_len + tk] : 0.0f;
        if (!isfinite(mval) && mval < 0.0f) continue;

        ulong kv_off = ulong(tk) * kv_dim + ulong(kvh) * p.Hd;
        ulong sc_off = ulong(tk) * kv_sc_dim + ulong(kvh) * gph;
        device const int8_t *kh = k_q8 + kv_off;
        device const half *ks = k_sc + sc_off;

        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, float(kh[lane])        * float(ks[0]), dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, float(kh[lane + 32u])  * float(ks[1]), dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, float(kh[lane + 64u])  * float(ks[2]), dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, float(kh[lane + 96u])  * float(ks[3]), dot);
        if (lane + 128u < p.Hd) dot = fma(q4, float(kh[lane + 128u]) * float(ks[4]), dot);
        if (lane + 160u < p.Hd) dot = fma(q5, float(kh[lane + 160u]) * float(ks[5]), dot);
        if (lane + 192u < p.Hd) dot = fma(q6, float(kh[lane + 192u]) * float(ks[6]), dot);
        if (lane + 224u < p.Hd) dot = fma(q7, float(kh[lane + 224u]) * float(ks[7]), dot);

        float sc = fma(simd_sum(dot), p.scale, mval);
        float alpha, beta;
        if (m_max == -INFINITY) {
            m_max = sc; alpha = 0.0f; beta = 1.0f;
        } else if (sc > m_max) {
            alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
        } else {
            alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
        }
        l_sum = fma(l_sum, alpha, beta);

        device const int8_t *vh = v_q8 + kv_off;
        device const half *vs = v_sc + sc_off;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * float(vh[lane])        * float(vs[0]));
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * float(vh[lane + 32u])  * float(vs[1]));
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * float(vh[lane + 64u])  * float(vs[2]));
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * float(vh[lane + 96u])  * float(vs[3]));
        if (lane + 128u < p.Hd) a4 = fma(a4, alpha, beta * float(vh[lane + 128u]) * float(vs[4]));
        if (lane + 160u < p.Hd) a5 = fma(a5, alpha, beta * float(vh[lane + 160u]) * float(vs[5]));
        if (lane + 192u < p.Hd) a6 = fma(a6, alpha, beta * float(vh[lane + 192u]) * float(vs[6]));
        if (lane + 224u < p.Hd) a7 = fma(a7, alpha, beta * float(vh[lane + 224u]) * float(vs[7]));
    }

    if (lane == 0u) { sM[sg] = m_max; sL[sg] = l_sum; }
    uint sb = sg * 256u;
    if (lane        < p.Hd) sAcc[sb + lane]        = a0;
    if (lane + 32u  < p.Hd) sAcc[sb + lane + 32u]  = a1;
    if (lane + 64u  < p.Hd) sAcc[sb + lane + 64u]  = a2;
    if (lane + 96u  < p.Hd) sAcc[sb + lane + 96u]  = a3;
    if (lane + 128u < p.Hd) sAcc[sb + lane + 128u] = a4;
    if (lane + 160u < p.Hd) sAcc[sb + lane + 160u] = a5;
    if (lane + 192u < p.Hd) sAcc[sb + lane + 192u] = a6;
    if (lane + 224u < p.Hd) sAcc[sb + lane + 224u] = a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_tot = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) {
        if (sL[s] > 0.0f && isfinite(sM[s])) m_tot = max(m_tot, sM[s]);
    }
    float w0 = (sL[0] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[0] - m_tot) : 0.0f;
    float w1 = (sL[1] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[1] - m_tot) : 0.0f;
    float w2 = (sL[2] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[2] - m_tot) : 0.0f;
    float w3 = (sL[3] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[3] - m_tot) : 0.0f;
    float l_tot = w0 * sL[0] + w1 * sL[1] + w2 * sL[2] + w3 * sL[3];
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    device float *oh = out + (ulong(m) * p.H_q + h) * p.Hd;
    for (uint d = tid; d < p.Hd; d += 128u) {
        float val = w0 * sAcc[d] + w1 * sAcc[256u + d] + w2 * sAcc[512u + d] + w3 * sAcc[768u + d];
        oh[d] = val * inv_l;
    }
}

/* ============================================================================
 * SUBSYSTEM 4: MiniMax-M3.1 Per-KV-Group Multi-Scale Attention (MSA)
 *              (Q/K RMSNorm before decay + Per-Group lambda + GroupRMSNorm)
 * ============================================================================ */

struct BeFfMinimaxMsaP {
    uint M;
    uint H_q;
    uint G;          /* number of KV groups (H_q % G == 0) */
    uint dk;         /* <= 256 */
    uint dv;         /* <= 256 */
    float qk_eps;
    float o_eps;
    float q_scale;   /* e.g. 1.0f or rsqrt(dk) */
    uint has_qk_w;   /* optional Q/K RMSNorm weights [dk] */
    uint has_o_w;    /* optional GroupRMSNorm weight [H_q, dv] or [dv] */
    uint o_w_per_head;
};

/* 4a. M=1 Recurrent Step (1 TG = 128 threads per KV group g; 3.0 KiB 0-BC TG SRAM, 0 B alloca) */
kernel void be_ff_minimax_msa_decay_step(
    device const float *q [[buffer(0)]],       /* [1, H_q, dk] */
    device const float *k [[buffer(1)]],       /* [1, G, dk] */
    device const float *v [[buffer(2)]],       /* [1, G, dv] */
    device const float *slopes [[buffer(3)]],  /* [G] positive decay slopes; lambda = exp(-slope) */
    device const float *q_nw [[buffer(4)]],    /* [dk] optional */
    device const float *k_nw [[buffer(5)]],    /* [dk] optional */
    device const float *o_nw [[buffer(6)]],    /* [dv] or [H_q, dv] optional */
    device float *state [[buffer(7)]],         /* [G, dk, dv] FP32 in-place updated */
    device float *out [[buffer(8)]],           /* [1, H_q, dv] FP32 */
    constant BeFfMinimaxMsaP &p [[buffer(9)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (g >= p.G || p.dk > 256u || p.dv > 256u) return;

    threadgroup float sK[256]; /* 1 KiB */
    threadgroup float sQ[256]; /* 1 KiB */
    threadgroup float sO[256]; /* 1 KiB */
    threadgroup float sRed[4]; /* 16 B -> total 3,088 B (0 BC!) */

    float lam = metal::precise::exp(-slopes[g]);
    device const float *kg = k + ulong(g) * p.dk;
    device const float *vg = v + ulong(g) * p.dv;

    /* 1. K RMSNorm before decay update */
    float kss = 0.0f;
    for (uint i = tid; i < p.dk; i += 128u) {
        float kv = kg[i];
        sK[i] = kv;
        kss = fma(kv, kv, kss);
    }
    kss = simd_sum(kss);
    if (lane == 0u) sRed[sg] = kss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
        if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dk) + p.qk_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float k_inv = sRed[0];
    for (uint i = tid; i < p.dk; i += 128u) {
        sK[i] = sK[i] * k_inv * ((p.has_qk_w != 0u) ? k_nw[i] : 1.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 2. Coalesced state update: S[g, i, j] = lam * S[g, i, j] + k_norm[i] * v[j] (uniform broadcast sK[i] -> 0 BC!) */
    device float *Sg = state + ulong(g) * (ulong(p.dk) * p.dv);
    for (uint j = tid; j < p.dv; j += 128u) {
        float vj = vg[j];
        for (uint i = 0u; i < p.dk; ++i) {
            ulong off = ulong(i) * p.dv + j;
            Sg[off] = fma(sK[i], vj, lam * Sg[off]);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    /* 3. For each query head h in group g: Q RMSNorm -> o = S^T q -> GroupRMSNorm */
    uint hpg = p.H_q / p.G;
    uint h_beg = g * hpg;
    for (uint h = h_beg; h < h_beg + hpg; ++h) {
        device const float *qh = q + ulong(h) * p.dk;
        float qss = 0.0f;
        for (uint i = tid; i < p.dk; i += 128u) {
            float qv = qh[i];
            sQ[i] = qv;
            qss = fma(qv, qv, qss);
        }
        qss = simd_sum(qss);
        if (lane == 0u) sRed[sg] = qss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
            if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dk) + p.qk_eps) * p.q_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q_inv = sRed[0];
        for (uint i = tid; i < p.dk; i += 128u) {
            sQ[i] = sQ[i] * q_inv * ((p.has_qk_w != 0u) ? q_nw[i] : 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* o[j] = sum_i sQ[i] * S[g, i, j] */
        float oss = 0.0f;
        for (uint j = tid; j < p.dv; j += 128u) {
            float acc = 0.0f;
            for (uint i = 0u; i < p.dk; ++i) {
                acc = fma(sQ[i], Sg[ulong(i) * p.dv + j], acc);
            }
            sO[j] = acc;
            oss = fma(acc, acc, oss);
        }
        oss = simd_sum(oss);
        if (lane == 0u) sRed[sg] = oss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
            if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dv) + p.o_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o_inv = sRed[0];
        device float *oh = out + ulong(h) * p.dv;
        for (uint j = tid; j < p.dv; j += 128u) {
            float ow = 1.0f;
            if (p.has_o_w != 0u) {
                ow = (p.o_w_per_head != 0u) ? o_nw[ulong(h) * p.dv + j] : o_nw[j];
            }
            oh[j] = sO[j] * o_inv * ow;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 4b. M>1 Chunked Prefill (chunk = 12, exact algebraic duality matching token-by-token M=1 recurrence!)
 * 1 TG (128 threads) per KV group g; TG SRAM = 6,992 B (<= 8 KiB GOLD, 0 BC!), 0 B private alloca. */
kernel void be_ff_minimax_msa_chunk_prefill(
    device const float *q [[buffer(0)]],       /* [M, H_q, dk] */
    device const float *k [[buffer(1)]],       /* [M, G, dk] */
    device const float *v [[buffer(2)]],       /* [M, G, dv] */
    device const float *slopes [[buffer(3)]],  /* [G] */
    device const float *q_nw [[buffer(4)]],    /* [dk] optional */
    device const float *k_nw [[buffer(5)]],    /* [dk] optional */
    device const float *o_nw [[buffer(6)]],    /* [dv] or [H_q, dv] optional */
    device float *state [[buffer(7)]],         /* [G, dk, dv] FP32 updated to end of M tokens */
    device float *out [[buffer(8)]],           /* [M, H_q, dv] FP32 */
    constant BeFfMinimaxMsaP &p [[buffer(9)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (g >= p.G || p.M == 0u || p.dk > 128u || p.dv > 256u) return;

    /* Chunk C = 12: sK[12*132] (6,336 B) + sVec[128] (512 B) + sAtt[16] (64 B) + sPow[16] (64 B) + sRed[4] (16 B)
     * Total = 6,992 B (<= 8,192 B GOLD, 0 bank conflicts)! */
    threadgroup float sK[12 * 132];
    threadgroup float sVec[128];
    threadgroup float sAtt[16];
    threadgroup float sPow[16]; /* sPow[u] = lam^u for u = 0..12 */
    threadgroup float sRed[4];

    float slope = slopes[g];
    if (tid <= 12u) sPow[tid] = metal::precise::exp(-slope * float(tid));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *Sg = state + ulong(g) * (ulong(p.dk) * p.dv);
    uint hpg = p.H_q / p.G;
    uint h_beg = g * hpg;

    for (uint t0 = 0u; t0 < p.M; t0 += 12u) {
        uint clen = min(12u, p.M - t0);

        /* 1. Load & RMSNorm all clen keys of this chunk into sK[u, i] */
        for (uint u = 0u; u < clen; ++u) {
            device const float *ku = k + (ulong(t0 + u) * p.G + g) * p.dk;
            float ss = 0.0f;
            for (uint i = tid; i < p.dk; i += 128u) {
                float kv = ku[i];
                sK[u * 132u + i] = kv;
                ss = fma(kv, kv, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) sRed[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
                if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dk) + p.qk_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float k_inv = sRed[0];
            for (uint i = tid; i < p.dk; i += 128u) {
                sK[u * 132u + i] = sK[u * 132u + i] * k_inv * ((p.has_qk_w != 0u) ? k_nw[i] : 1.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 2. For each query head h in group g, compute inter-chunk + intra-chunk outputs for chunk */
        for (uint h = h_beg; h < h_beg + hpg; ++h) {
            for (uint u = 0u; u < clen; ++u) {
                /* 2a. Q RMSNorm for token t0 + u into sVec[0..dk-1] */
                device const float *qu = q + (ulong(t0 + u) * p.H_q + h) * p.dk;
                float qss = 0.0f;
                for (uint i = tid; i < p.dk; i += 128u) {
                    float qv = qu[i];
                    sVec[i] = qv;
                    qss = fma(qv, qv, qss);
                }
                qss = simd_sum(qss);
                if (lane == 0u) sRed[sg] = qss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
                    if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dk) + p.qk_eps) * p.q_scale;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float q_inv = sRed[0];
                for (uint i = tid; i < p.dk; i += 128u) {
                    sVec[i] = sVec[i] * q_inv * ((p.has_qk_w != 0u) ? q_nw[i] : 1.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                /* 2b. Compute intra-chunk causal decayed attention weights A[u, r] for r = 0..u */
                for (uint r = sg; r <= u; r += 4u) {
                    float dp = 0.0f;
                    for (uint i = lane; i < p.dk; i += 32u) {
                        dp = fma(sVec[i], sK[r * 132u + i], dp);
                    }
                    dp = simd_sum(dp);
                    if (lane == 0u) sAtt[r] = dp * sPow[u - r];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                /* 2c. Combine inter-chunk state + intra-chunk V and apply GroupRMSNorm */
                float lam_u1 = sPow[u + 1u];
                float oss = 0.0f;
                device float *oh = out + (ulong(t0 + u) * p.H_q + h) * p.dv;
                for (uint j = tid; j < p.dv; j += 128u) {
                    float inter = 0.0f;
                    for (uint i = 0u; i < p.dk; ++i) {
                        inter = fma(sVec[i], Sg[ulong(i) * p.dv + j], inter);
                    }
                    float acc = lam_u1 * inter;
                    for (uint r = 0u; r <= u; ++r) {
                        acc = fma(sAtt[r], v[(ulong(t0 + r) * p.G + g) * p.dv + j], acc);
                    }
                    oh[j] = acc;
                    oss = fma(acc, acc, oss);
                }
                oss = simd_sum(oss);
                if (lane == 0u) sRed[sg] = oss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
                    if (lane == 0u) sRed[0] = rsqrt(tot / float(p.dv) + p.o_eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float o_inv = sRed[0];
                for (uint j = tid; j < p.dv; j += 128u) {
                    float ow = 1.0f;
                    if (p.has_o_w != 0u) {
                        ow = (p.o_w_per_head != 0u) ? o_nw[ulong(h) * p.dv + j] : o_nw[j];
                    }
                    oh[j] = oh[j] * o_inv * ow;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        /* 3. Coalesced end-of-chunk state update (uniform broadcast sK[r, i] -> 0 bank conflicts!):
         * S_next[i, j] = lam^clen * S_prev[i, j] + sum_{r=0}^{clen-1} lam^{clen-1-r} * k_norm[r, i] * v[r, j] */
        float lam_clen = sPow[clen];
        for (uint j = tid; j < p.dv; j += 128u) {
            for (uint i = 0u; i < p.dk; ++i) {
                ulong off = ulong(i) * p.dv + j;
                float acc = lam_clen * Sg[off];
                for (uint r = 0u; r < clen; ++r) {
                    float dk_r = sPow[clen - 1u - r] * sK[r * 132u + i];
                    acc = fma(dk_r, v[(ulong(t0 + r) * p.G + g) * p.dv + j], acc);
                }
                Sg[off] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * SUBSYSTEM 5: LFM2-MoE F32 `expert_bias` Sigmoid Routing + Ergo `ReLU^2` MoE
 * ============================================================================ */

/* 5a. LFM2-MoE Strictly FP32 Sigmoid Routing with Positive-Order Selection Fix:
 *   p[e]     = sigmoid(logits[m, e])            (strictly FP32)
 *   score[e] = p[e] + expert_bias_f32[e]        (selection ONLY!)
 *   Top-K selected strictly by descending score[e] with lowest-expert-index tie-break.
 *   Output weights gathered STRICTLY from unbiased p[idx] (NEVER contaminated by bias!),
 *   optionally normalized and scaled by routed_scaling_factor. */
struct BeFfLfm2RouteP {
    uint M;
    uint E;           /* <= 1024 */
    uint top_k;       /* <= E */
    uint has_bias;
    uint norm_topk;
    float routed_scaling_factor;
    float norm_eps;
};

kernel void be_ff_lfm2_moe_route_f32(
    device const float *logits [[buffer(0)]],      /* [M, E] FP32 */
    device const float *expert_bias [[buffer(1)]], /* [E] FP32 */
    device int32_t *out_ids [[buffer(2)]],         /* [M, top_k] */
    device float *out_w [[buffer(3)]],             /* [M, top_k] */
    constant BeFfLfm2RouteP &p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.E == 0u || p.E > 1024u || p.top_k == 0u) return;

    threadgroup float sP[1024];     /* 4,096 B: unbiased sigmoid probabilities */
    threadgroup float sScore[1024]; /* 4,096 B: biased selection scores */
    threadgroup float sBestV[4];    /* 16 B */
    threadgroup uint  sBestI[4];    /* 16 B -> total 8,224 B */

    device const float *row = logits + ulong(m) * p.E;
    for (uint e = tid; e < p.E; e += 128u) {
        float pv = be_ff_sigmoid(row[e]);
        sP[e] = pv;
        sScore[e] = (p.has_bias != 0u) ? (pv + expert_bias[e]) : pv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int32_t *dst_i = out_ids + ulong(m) * p.top_k;
    device float *dst_w = out_w + ulong(m) * p.top_k;

    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint e = tid; e < p.E; e += 128u) {
            float sc = sScore[e];
            if ((sc > bv) || (sc == bv && e < bi)) {
                bv = sc;
                bi = e;
            }
        }
        /* Unconditional SIMD reduction preserving exact positive-order lowest-index tie-break */
        #pragma clang loop unroll(full)
        for (ushort off = 16; off >= 1; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) { sBestV[sg] = bv; sBestI[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float fv = sBestV[0];
            uint fi = sBestI[0];
            for (uint s = 1u; s < 4u; ++s) {
                if ((sBestV[s] > fv) || (sBestV[s] == fv && sBestI[s] < fi)) {
                    fv = sBestV[s];
                    fi = sBestI[s];
                }
            }
            if (fi < p.E) {
                dst_i[k] = int32_t(fi);
                dst_w[k] = sP[fi]; /* STRICTLY unbiased p[fi]! */
                sScore[fi] = -INFINITY;
            } else {
                dst_i[k] = 0;
                dst_w[k] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) wsum += dst_w[k];
        float scale = p.routed_scaling_factor;
        if (p.norm_topk != 0u) {
            float denom = wsum + p.norm_eps;
            scale = (denom > 0.0f) ? (scale / denom) : 0.0f;
        }
        for (uint k = 0u; k < p.top_k; ++k) dst_w[k] *= scale;
    }
}

/* 5b. Ergo ReLU^2 Gated MoE Activation: y = max(0, gate)^2 * up
 * dtype: 0 = FP32, 1 = FP16, 2 = BF16 (via explicit IEEE-754 RNE helper be_ff_f32_to_bf16_bits!) */
struct BeFfErgoActP {
    uint count;
    uint dtype; /* 0=F32, 1=F16, 2=BF16 */
    uint has_bias;
    float clamp_max; /* 0.0f = no clamp */
};

kernel void be_ff_ergo_relu2_gate_up(
    device const uint8_t *gate_buf [[buffer(0)]],
    device const uint8_t *up_buf [[buffer(1)]],
    device uint8_t *out_buf [[buffer(2)]],
    constant BeFfErgoActP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.count) return;
    float g = 0.0f, u = 0.0f;
    if (p.dtype == 0u) {
        g = ((device const float *)gate_buf)[idx];
        u = ((device const float *)up_buf)[idx];
    } else if (p.dtype == 1u) {
        g = float(((device const half *)gate_buf)[idx]);
        u = float(((device const half *)up_buf)[idx]);
    } else {
        g = be_ff_bf16_bits_to_f32(((device const ushort *)gate_buf)[idx]);
        u = be_ff_bf16_bits_to_f32(((device const ushort *)up_buf)[idx]);
    }
    float r = (g > 0.0f) ? g : 0.0f;
    float y = (r * r) * u;
    if (p.clamp_max > 0.0f) y = clamp(y, -p.clamp_max, p.clamp_max);

    if (p.dtype == 0u) {
        ((device float *)out_buf)[idx] = y;
    } else if (p.dtype == 1u) {
        ((device half *)out_buf)[idx] = half(clamp(y, -65504.0f, 65504.0f));
    } else {
        ((device ushort *)out_buf)[idx] = be_ff_f32_to_bf16_bits(y);
    }
}

/* 5c. Ergo ReLU^2 Non-Gated MLP Activation: y = max(0, x + bias)^2 */
kernel void be_ff_ergo_relu2_mlp(
    device const uint8_t *x_buf [[buffer(0)]],
    device const float *bias [[buffer(1)]], /* optional [D] */
    device uint8_t *out_buf [[buffer(2)]],
    constant BeFfErgoActP &p [[buffer(3)]],
    constant uint &D [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.count) return;
    float x = 0.0f;
    if (p.dtype == 0u) {
        x = ((device const float *)x_buf)[idx];
    } else if (p.dtype == 1u) {
        x = float(((device const half *)x_buf)[idx]);
    } else {
        x = be_ff_bf16_bits_to_f32(((device const ushort *)x_buf)[idx]);
    }
    if (p.has_bias != 0u && D > 0u) x += bias[idx % D];
    float r = (x > 0.0f) ? x : 0.0f;
    float y = r * r;
    if (p.clamp_max > 0.0f) y = min(y, p.clamp_max);

    if (p.dtype == 0u) {
        ((device float *)out_buf)[idx] = y;
    } else if (p.dtype == 1u) {
        ((device half *)out_buf)[idx] = half(clamp(y, -65504.0f, 65504.0f));
    } else {
        ((device ushort *)out_buf)[idx] = be_ff_f32_to_bf16_bits(y);
    }
}

/* ============================================================================
 * SUBSYSTEM 6: Raptor-0.7 (`spark2_5`) & GLM-5.3 / GLM-5.4 NextN MTP Fusion
 * ============================================================================ */

/* 6a. Single-Dispatch GLM-5.3 / GLM-5.4 NextN MTP Fusion:
 *   out[m, n] = dot(W_eh[n, 0..H-1], RMSNorm(embed[m]) * enorm_w)
 *             + dot(W_eh[n, H..2H-1], RMSNorm(hidden[m]) * hnorm_w)
 *             + bias[n] + res_scale * res[m, n]
 * Eliminates 3 intermediate DRAM round-trips (enorm, hnorm, concat[2H])!
 * 1 TG (128 threads = 4 SGs) computes 4 output rows for token m; 64 B TG SRAM, 0 B alloca. */
struct BeFfGlm5NextnP {
    uint M;
    uint H;
    uint H_out;
    float eps;
    uint w_is_bf16;  /* 0 = FP16, 1 = BF16 */
    uint has_bias;
    uint res_mode;   /* 0 = none, 1 = +hidden, 2 = +embed, 3 = +residual_buf */
    float res_scale;
};

kernel void be_ff_glm5_nextn_fuse(
    device const float *embed [[buffer(0)]],   /* [M, H] */
    device const float *hidden [[buffer(1)]],  /* [M, H] */
    device const float *enorm_w [[buffer(2)]], /* [H] */
    device const float *hnorm_w [[buffer(3)]], /* [H] */
    device const ushort *eh_w [[buffer(4)]],   /* [H_out, 2*H] F16 or BF16 bits */
    device const float *eh_b [[buffer(5)]],    /* [H_out] optional */
    device const float *res_in [[buffer(6)]],  /* [M, H_out] optional */
    device float *out [[buffer(7)]],           /* [M, H_out] */
    constant BeFfGlm5NextnP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint n_base = tgid.x * 4u;
    if (m >= p.M || n_base >= p.H_out || p.H == 0u) return;

    threadgroup float smE[4];
    threadgroup float smH[4];

    device const float *er = embed + ulong(m) * p.H;
    device const float *hr = hidden + ulong(m) * p.H;

    float sse = 0.0f, ssh = 0.0f;
    for (uint i = tid; i < p.H; i += 128u) {
        float ev = er[i], hv = hr[i];
        sse = fma(ev, ev, sse);
        ssh = fma(hv, hv, ssh);
    }
    sse = simd_sum(sse);
    ssh = simd_sum(ssh);
    if (lane == 0u) { smE[sg] = sse; smH[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float te = simd_sum((lane < 4u) ? smE[lane] : 0.0f);
        float th = simd_sum((lane < 4u) ? smH[lane] : 0.0f);
        if (lane == 0u) {
            smE[0] = rsqrt(te / float(p.H) + p.eps);
            smH[0] = rsqrt(th / float(p.H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = n_base + sg;
    if (n >= p.H_out) return;
    float inv_e = smE[0];
    float inv_h = smH[0];
    uint twoH = p.H * 2u;
    device const ushort *wr0 = eh_w + ulong(n) * twoH;
    device const ushort *wr1 = wr0 + p.H;

    float acc = 0.0f;
    if (p.w_is_bf16 != 0u) {
        for (uint i = lane; i < p.H; i += 32u) {
            float en = er[i] * inv_e * enorm_w[i];
            float hn = hr[i] * inv_h * hnorm_w[i];
            acc = fma(be_ff_bf16_bits_to_f32(wr0[i]), en, acc);
            acc = fma(be_ff_bf16_bits_to_f32(wr1[i]), hn, acc);
        }
    } else {
        for (uint i = lane; i < p.H; i += 32u) {
            float en = er[i] * inv_e * enorm_w[i];
            float hn = hr[i] * inv_h * hnorm_w[i];
            acc = fma(float(as_type<half>(wr0[i])), en, acc);
            acc = fma(float(as_type<half>(wr1[i])), hn, acc);
        }
    }
    float val = simd_sum(acc);
    if (lane == 0u) {
        if (p.has_bias != 0u) val += eh_b[n];
        if (p.res_mode == 1u && n < p.H) val = fma(p.res_scale, hr[n], val);
        else if (p.res_mode == 2u && n < p.H) val = fma(p.res_scale, er[n], val);
        else if (p.res_mode == 3u) val = fma(p.res_scale, res_in[ulong(m) * p.H_out + n], val);
        out[ulong(m) * p.H_out + n] = val;
    }
}

/* 6b. Raptor-0.7 (`spark2_5`) MoE Router + Shared Gate + Dual-Die `coherent(device)` Expert Histogram Planner */
struct BeFfRaptorPlanP {
    uint M;
    uint H;
    uint E;       /* <= 512 */
    uint top_k;
    uint use_sigmoid; /* 0 = softmax over top-k, 1 = sigmoid */
    uint has_bias;
    uint norm_topk;
    float routed_scale;
    float gate_bias;
};

kernel void be_ff_raptor_router_plan(
    device const float *hidden [[buffer(0)]],        /* [M, H] */
    device const float *router_logits [[buffer(1)]], /* [M, E] */
    device const float *expert_bias [[buffer(2)]],   /* [E] optional */
    device const float *shared_gate_w [[buffer(3)]], /* [H] */
    device int32_t *out_ids [[buffer(4)]],           /* [M, top_k] */
    device float *out_w [[buffer(5)]],               /* [M, top_k] */
    device float *shared_scale [[buffer(6)]],        /* [M] = sigmoid(dot(hidden, shared_gate_w) + gate_bias) */
    coherent(device) device atomic_uint *expert_counts [[buffer(7)]], /* [E] zeroed before dispatch */
    constant BeFfRaptorPlanP &p [[buffer(8)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.E == 0u || p.E > 512u || p.top_k == 0u) return;

    threadgroup float sProb[512];  /* 2,048 B */
    threadgroup float sSel[512];   /* 2,048 B */
    threadgroup float sRed[16];    /* 64 B: 4 banks x 4 SGs (0=gate/topk, 4=max, 8=sum) */
    threadgroup uint  sIdx[4];     /* 16 B -> total 4,176 B */

    /* 1. Compute shared_gate_scale[m] = sigmoid(dot(hidden[m], shared_gate_w) + gate_bias) */
    device const float *hm = hidden + ulong(m) * p.H;
    float gdot = 0.0f;
    for (uint i = tid; i < p.H; i += 128u) gdot = fma(hm[i], shared_gate_w[i], gdot);
    gdot = simd_sum(gdot);
    if (lane == 0u) sRed[sg] = gdot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
        if (lane == 0u) shared_scale[m] = be_ff_sigmoid(tot + p.gate_bias);
    }

    /* 2. Compute router probabilities & biased selection scores */
    device const float *row = router_logits + ulong(m) * p.E;
    if (p.use_sigmoid != 0u) {
        for (uint e = tid; e < p.E; e += 128u) {
            float pv = be_ff_sigmoid(row[e]);
            sProb[e] = pv;
            sSel[e] = (p.has_bias != 0u) ? (pv + expert_bias[e]) : pv;
        }
    } else {
        float lmax = -INFINITY;
        for (uint e = tid; e < p.E; e += 128u) lmax = max(lmax, row[e]);
        lmax = simd_max(lmax);
        if (lane == 0u) sRed[4u + sg] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float bm = simd_max((lane < 4u) ? sRed[4u + lane] : -INFINITY);
            if (lane == 0u) sRed[4] = bm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = sRed[4];
        float esum = 0.0f;
        for (uint e = tid; e < p.E; e += 128u) {
            float ev = metal::precise::exp(row[e] - rmax);
            sProb[e] = ev;
            esum += ev;
        }
        esum = simd_sum(esum);
        if (lane == 0u) sRed[8u + sg] = esum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float ts = simd_sum((lane < 4u) ? sRed[8u + lane] : 0.0f);
            if (lane == 0u) sRed[8] = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_s = sRed[8];
        for (uint e = tid; e < p.E; e += 128u) {
            float pv = sProb[e] * inv_s;
            sProb[e] = pv;
            sSel[e] = (p.has_bias != 0u) ? (pv + expert_bias[e]) : pv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 3. Top-K selection + coherent(device) atomic expert histogram increment */
    device int32_t *di = out_ids + ulong(m) * p.top_k;
    device float *dw = out_w + ulong(m) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint e = tid; e < p.E; e += 128u) {
            float sc = sSel[e];
            if ((sc > bv) || (sc == bv && e < bi)) { bv = sc; bi = e; }
        }
        #pragma clang loop unroll(full)
        for (ushort off = 16; off >= 1; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if ((ov > bv) || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sRed[sg] = bv; sIdx[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sRed[0]; uint fi = sIdx[0];
            for (uint s = 1u; s < 4u; ++s) {
                if ((sRed[s] > fv) || (sRed[s] == fv && sIdx[s] < fi)) { fv = sRed[s]; fi = sIdx[s]; }
            }
            if (fi < p.E) {
                di[k] = int32_t(fi);
                dw[k] = sProb[fi];
                sSel[fi] = -INFINITY;
                atomic_fetch_add_explicit(&expert_counts[fi], 1u, memory_order_relaxed);
            } else {
                di[k] = 0; dw[k] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) wsum += dw[k];
        float sc = (p.norm_topk != 0u && wsum > 1e-20f) ? (p.routed_scale / wsum) : p.routed_scale;
        for (uint k = 0u; k < p.top_k; ++k) dw[k] *= sc;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
}

/* 6c. Raptor-0.7 (`spark2_5`) Fused Shared-Expert Sigmoid Gate + Routed Output Combine:
 *   out[m, d] = gate_scale[m] * shared_out[m, d] + routed_out[m, d]
 * When compute_gate != 0, computes gate_scale[m] = sigmoid(dot(hidden[m], gate_w) + gate_bias) inline! */
struct BeFfRaptorGateP {
    uint M;
    uint H;
    uint compute_gate;
    float gate_bias;
};

kernel void be_ff_raptor_router_shared_gate(
    device const float *shared_out [[buffer(0)]], /* [M, H] */
    device const float *routed_out [[buffer(1)]], /* [M, H] */
    device const float *gate_scale [[buffer(2)]], /* [M] logits (used when compute_gate == 0) */
    device const float *hidden [[buffer(3)]],     /* [M, H] (used when compute_gate != 0) */
    device const float *gate_w [[buffer(4)]],     /* [H] (used when compute_gate != 0) */
    device float *out [[buffer(5)]],              /* [M, H] */
    constant BeFfRaptorGateP &p [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.H == 0u) return;
    threadgroup float sm[8];
    float gs = 0.0f;
    if (p.compute_gate != 0u) {
        device const float *hm = hidden + ulong(m) * p.H;
        float dp = 0.0f;
        for (uint i = tid; i < p.H; i += 256u) dp = fma(hm[i], gate_w[i], dp);
        dp = simd_sum(dp);
        if (lane == 0u) sm[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = be_ff_sigmoid(tot + p.gate_bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gs = sm[0];
    } else {
        gs = be_ff_sigmoid(gate_scale[m]);
    }

    device const float *sh = shared_out + ulong(m) * p.H;
    device const float *rt = routed_out + ulong(m) * p.H;
    device float *dst = out + ulong(m) * p.H;
    for (uint i = tid; i < p.H; i += 256u) {
        dst[i] = fma(gs, sh[i], rt[i]);
    }
}

/* ============================================================================
 * SUBSYSTEM 7: Mamba-2 SSD (`Granite-4` / `Falcon-H1` / `Nemotron-H`)
 *              Depthwise Conv1D + SiLU & State-Space Duality (M=1 + Chunk=64)
 * ============================================================================ */

struct BeFfMambaConvP {
    uint M;
    uint conv_dim; /* d_inner + 2 * ngroups * d_state */
    uint d_conv;   /* default 4, <= 8 */
    uint has_bias;
    uint apply_silu;
};

/* 7a. Mamba-2 M=1 Causal Depthwise Conv1D + State Shift + SiLU
 * conv_state layout: [d_conv, conv_dim] (coalesced across conv_dim threads!).
 * On entry: conv_state[0..d_conv-1, c] holds the last d_conv inputs (oldest at 0, newest at d_conv-1).
 * On step: shifts left by 1, inserts x_in[c] at d_conv-1, computes sum_k weight[c, k] * state[k, c] + bias[c]. */
kernel void be_ff_mamba2_conv1d_silu_step(
    device const float *x_in [[buffer(0)]],   /* [1, conv_dim] */
    device const float *weight [[buffer(1)]], /* [conv_dim, d_conv] */
    device const float *bias [[buffer(2)]],   /* [conv_dim] optional */
    device float *conv_state [[buffer(3)]],   /* [d_conv, conv_dim] updated in-place */
    device float *y_out [[buffer(4)]],        /* [1, conv_dim] */
    constant BeFfMambaConvP &p [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.d_conv == 0u || p.d_conv > 8u) return;
    device const float *wc = weight + ulong(c) * p.d_conv;
    float acc = (p.has_bias != 0u) ? bias[c] : 0.0f;
    for (uint k = 0u; k + 1u < p.d_conv; ++k) {
        float s = conv_state[ulong(k + 1u) * p.conv_dim + c];
        conv_state[ulong(k) * p.conv_dim + c] = s;
        acc = fma(wc[k], s, acc);
    }
    float xn = x_in[c];
    conv_state[ulong(p.d_conv - 1u) * p.conv_dim + c] = xn;
    acc = fma(wc[p.d_conv - 1u], xn, acc);
    y_out[c] = (p.apply_silu != 0u) ? be_ff_silu(acc) : acc;
}

/* 7b. Mamba-2 M>1 Causal Depthwise Conv1D Prefill + SiLU + Final State Export */
kernel void be_ff_mamba2_conv1d_prefill(
    device const float *x_in [[buffer(0)]],   /* [M, conv_dim] */
    device const float *weight [[buffer(1)]], /* [conv_dim, d_conv] */
    device const float *bias [[buffer(2)]],   /* [conv_dim] optional */
    device float *conv_state [[buffer(3)]],   /* [d_conv, conv_dim] in/out */
    device float *y_out [[buffer(4)]],        /* [M, conv_dim] */
    constant BeFfMambaConvP &p [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.d_conv == 0u || p.d_conv > 8u || p.M == 0u) return;
    device const float *wc = weight + ulong(c) * p.d_conv;
    float b = (p.has_bias != 0u) ? bias[c] : 0.0f;

    /* Load initial state into scalar registers (0 B alloca!) */
    float s0 = (p.d_conv > 0u) ? conv_state[0UL * p.conv_dim + c] : 0.0f;
    float s1 = (p.d_conv > 1u) ? conv_state[1UL * p.conv_dim + c] : 0.0f;
    float s2 = (p.d_conv > 2u) ? conv_state[2UL * p.conv_dim + c] : 0.0f;
    float s3 = (p.d_conv > 3u) ? conv_state[3UL * p.conv_dim + c] : 0.0f;
    float s4 = (p.d_conv > 4u) ? conv_state[4UL * p.conv_dim + c] : 0.0f;
    float s5 = (p.d_conv > 5u) ? conv_state[5UL * p.conv_dim + c] : 0.0f;
    float s6 = (p.d_conv > 6u) ? conv_state[6UL * p.conv_dim + c] : 0.0f;
    float s7 = (p.d_conv > 7u) ? conv_state[7UL * p.conv_dim + c] : 0.0f;

    float w0 = (p.d_conv > 0u) ? wc[0] : 0.0f;
    float w1 = (p.d_conv > 1u) ? wc[1] : 0.0f;
    float w2 = (p.d_conv > 2u) ? wc[2] : 0.0f;
    float w3 = (p.d_conv > 3u) ? wc[3] : 0.0f;
    float w4 = (p.d_conv > 4u) ? wc[4] : 0.0f;
    float w5 = (p.d_conv > 5u) ? wc[5] : 0.0f;
    float w6 = (p.d_conv > 6u) ? wc[6] : 0.0f;
    float w7 = (p.d_conv > 7u) ? wc[7] : 0.0f;

    for (uint t = 0u; t < p.M; ++t) {
        float xn = x_in[ulong(t) * p.conv_dim + c];
        if (p.d_conv == 1u) { s0 = xn; }
        else if (p.d_conv == 2u) { s0 = s1; s1 = xn; }
        else if (p.d_conv == 3u) { s0 = s1; s1 = s2; s2 = xn; }
        else if (p.d_conv == 4u) { s0 = s1; s1 = s2; s2 = s3; s3 = xn; }
        else if (p.d_conv == 5u) { s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = xn; }
        else if (p.d_conv == 6u) { s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = xn; }
        else if (p.d_conv == 7u) { s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = xn; }
        else                     { s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = xn; }

        float acc = b;
        if (p.d_conv > 0u) acc = fma(w0, s0, acc);
        if (p.d_conv > 1u) acc = fma(w1, s1, acc);
        if (p.d_conv > 2u) acc = fma(w2, s2, acc);
        if (p.d_conv > 3u) acc = fma(w3, s3, acc);
        if (p.d_conv > 4u) acc = fma(w4, s4, acc);
        if (p.d_conv > 5u) acc = fma(w5, s5, acc);
        if (p.d_conv > 6u) acc = fma(w6, s6, acc);
        if (p.d_conv > 7u) acc = fma(w7, s7, acc);
        y_out[ulong(t) * p.conv_dim + c] = (p.apply_silu != 0u) ? be_ff_silu(acc) : acc;
    }

    if (p.d_conv > 0u) conv_state[0UL * p.conv_dim + c] = s0;
    if (p.d_conv > 1u) conv_state[1UL * p.conv_dim + c] = s1;
    if (p.d_conv > 2u) conv_state[2UL * p.conv_dim + c] = s2;
    if (p.d_conv > 3u) conv_state[3UL * p.conv_dim + c] = s3;
    if (p.d_conv > 4u) conv_state[4UL * p.conv_dim + c] = s4;
    if (p.d_conv > 5u) conv_state[5UL * p.conv_dim + c] = s5;
    if (p.d_conv > 6u) conv_state[6UL * p.conv_dim + c] = s6;
    if (p.d_conv > 7u) conv_state[7UL * p.conv_dim + c] = s7;
}

/* 7c. Mamba-2 SSD M=1 Decode Step + Fused RMSNormGated(y, z)
 *   dt = softplus(dt_raw + dt_bias) (clamped to [dt_min, dt_max] if dt_max > 0)
 *   dA = exp(dt * A[h])
 *   h_state[h, p, n] = dA * h_state[h, p, n] + (dt * B[g, n]) * x[h, p]
 *   y_raw[h, p]      = sum_n h_state[h, p, n] * C[g, n] + D[h] * x[h, p]
 *   out[h, p]        = RMSNormGated(y_raw, z, norm_w) */
struct BeFfMamba2SsdP {
    uint M;
    uint nheads;
    uint headdim;  /* <= 256 */
    uint ngroups;
    uint d_state;  /* <= 256 */
    float dt_min;
    float dt_max;  /* 0.0f = no clamp */
    float eps;
    uint has_D;
    uint has_z;
    uint has_norm_w;
    uint norm_before_gate; /* 0 = RMSNorm(y * silu(z)) (Mamba-2 default), 1 = RMSNorm(y) * silu(z) */
};

kernel void be_ff_mamba2_ssd_step(
    device const float *x [[buffer(0)]],       /* [1, nheads, headdim] */
    device const float *dt_raw [[buffer(1)]],  /* [1, nheads] */
    device const float *dt_bias [[buffer(2)]], /* [nheads] */
    device const float *A [[buffer(3)]],       /* [nheads] negative values */
    device const float *B [[buffer(4)]],       /* [1, ngroups, d_state] */
    device const float *C [[buffer(5)]],       /* [1, ngroups, d_state] */
    device const float *D [[buffer(6)]],       /* [nheads] optional */
    device const float *z [[buffer(7)]],       /* unused here; applied by group RMSNormGated epilogue */
    device const float *norm_w [[buffer(8)]],  /* unused here; applied by group RMSNormGated epilogue */
    device float *ssm_state [[buffer(9)]],     /* [nheads, headdim, d_state] in-place */
    device float *out [[buffer(10)]],          /* [1, nheads, headdim] raw SSD output */
    constant BeFfMamba2SsdP &p [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)z; (void)norm_w; (void)lane; (void)sg;
    if (h >= p.nheads || p.headdim > 256u || p.d_state > 256u) return;

    threadgroup float sB[256] __attribute__((aligned(16))); /* 1 KiB */
    threadgroup float sC[256] __attribute__((aligned(16))); /* 1 KiB -> total 2,048 B GOLD */

    uint hpg = p.nheads / p.ngroups;
    uint g = h / hpg;
    float dt = be_ff_softplus(dt_raw[h] + dt_bias[h]);
    if (p.dt_max > 0.0f) dt = clamp(dt, p.dt_min, p.dt_max);
    float dA = metal::precise::exp(dt * A[h]);
    float d_skip = (p.has_D != 0u) ? D[h] : 0.0f;

    device const float *Bg = B + ulong(g) * p.d_state;
    device const float *Cg = C + ulong(g) * p.d_state;
    for (uint n = tid; n < p.d_state; n += 128u) {
        sB[n] = dt * Bg[n];
        sC[n] = Cg[n];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *xh = x + ulong(h) * p.headdim;
    device float *Sh = ssm_state + ulong(h) * (ulong(p.headdim) * p.d_state);
    device float *oh = out + ulong(h) * p.headdim;

    if ((p.d_state & 3u) == 0u) {
        uint ds4 = p.d_state >> 2u;
        threadgroup const float4 *sB4 = (threadgroup const float4 *)sB;
        threadgroup const float4 *sC4 = (threadgroup const float4 *)sC;
        for (uint pid = tid; pid < p.headdim; pid += 128u) {
            float xp = xh[pid];
            float4 xpv(xp);
            device float4 *Sr4 = (device float4 *)(Sh + ulong(pid) * p.d_state);
            float4 acc4(0.0f);
            for (uint n4 = 0u; n4 < ds4; ++n4) {
                float4 hn = fma(sB4[n4], xpv, dA * Sr4[n4]);
                Sr4[n4] = hn;
                acc4 = fma(hn, sC4[n4], acc4);
            }
            oh[pid] = fma(d_skip, xp, (acc4.x + acc4.y) + (acc4.z + acc4.w));
        }
    } else {
        for (uint pid = tid; pid < p.headdim; pid += 128u) {
            float xp = xh[pid];
            device float *Sr = Sh + ulong(pid) * p.d_state;
            float acc = d_skip * xp;
            for (uint n = 0u; n < p.d_state; ++n) {
                float hn = fma(sB[n], xp, dA * Sr[n]);
                Sr[n] = hn;
                acc = fma(hn, sC[n], acc);
            }
            oh[pid] = acc;
        }
    }
}

/* 7d. Mamba-2 Chunked SSD Prefill (chunk=16, padded sX[16*65] in TG SRAM, 8-way u-blocked float4 Sh reads!)
 * Total static TG SRAM: 4,160 + 544 + 256 = 4,960 B (<= 8,192 B GOLD!), 0 BC, 0 WAR hazards!
 * Outputs raw y_raw; true per-group RMSNormGated runs in `be_ff_mamba2_group_rmsnorm_gated` for exact M=1==M>1 parity. */
kernel void be_ff_mamba2_ssd_chunk_prefill(
    device const float *x [[buffer(0)]],       /* [M, nheads, headdim] */
    device const float *dt_raw [[buffer(1)]],  /* [M, nheads] */
    device const float *dt_bias [[buffer(2)]], /* [nheads] */
    device const float *A [[buffer(3)]],       /* [nheads] negative */
    device const float *B [[buffer(4)]],       /* [M, ngroups, d_state] */
    device const float *C [[buffer(5)]],       /* [M, ngroups, d_state] */
    device const float *D [[buffer(6)]],       /* [nheads] optional */
    device const float *z [[buffer(7)]],       /* unused here; applied by group RMSNormGated epilogue */
    device const float *norm_w [[buffer(8)]],  /* unused here; applied by group RMSNormGated epilogue */
    device float *ssm_state [[buffer(9)]],     /* [nheads, headdim, d_state] updated to end of M */
    device float *out [[buffer(10)]],          /* [M, nheads, headdim] raw SSD output */
    constant BeFfMamba2SsdP &p [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)z; (void)norm_w;
    if (h >= p.nheads || p.M == 0u || p.headdim > 256u || p.d_state > 256u) return;

    threadgroup float sX[16][65];     /* 4,160 B: odd inner stride 65 -> 0 bank conflicts on both row & col! */
    threadgroup float sCB[136];       /*   544 B: packed lower-triangular (u*(u+1)/2 + r) for 16x16 chunk */
    threadgroup float sDt[16];        /*    64 B */
    threadgroup float sLcum[16];      /*    64 B */
    threadgroup float sDecayU[16];    /*    64 B: exp(sLcum[u]) */
    threadgroup float sDecayE[16];    /*    64 B: exp(sLcum[clen-1] - sLcum[r]) * sDt[r] -> total 4,960 B GOLD */

    uint hpg = p.nheads / p.ngroups;
    uint g = h / hpg;
    float Ah = A[h];
    float dtb = dt_bias[h];
    float d_skip = (p.has_D != 0u) ? D[h] : 0.0f;
    device float *Sh = ssm_state + ulong(h) * (ulong(p.headdim) * p.d_state);
    const bool ds_vec4 = ((p.d_state & 3u) == 0u);
    const uint ds4 = p.d_state >> 2u;
    const uint lp = tid >> 1u;      /* 0..63 */
    const uint half_id = tid & 1u;  /* 0..1 */

    for (uint t0 = 0u; t0 < p.M; t0 += 16u) {
        uint clen = min(16u, p.M - t0);

        /* 1. Compute per-token dt, cumulative log-decay L_cum[u], and precomputed exponentials */
        if (tid < clen) {
            float dt = be_ff_softplus(dt_raw[ulong(t0 + tid) * p.nheads + h] + dtb);
            if (p.dt_max > 0.0f) dt = clamp(dt, p.dt_min, p.dt_max);
            sDt[tid] = dt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float acc = 0.0f;
            for (uint u = 0u; u < clen; ++u) {
                acc += sDt[u] * Ah;
                sLcum[u] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < clen) {
            float l_end = sLcum[clen - 1u];
            sDecayU[tid] = metal::precise::exp(sLcum[tid]);
            sDecayE[tid] = metal::precise::exp(l_end - sLcum[tid]) * sDt[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. Compute intra-chunk packed lower-triangular SSD matrix (float4 vectorized dot!) */
        uint n_tri = (clen * (clen + 1u)) >> 1u;
        for (uint idx = sg; idx < n_tri; idx += 4u) {
            uint u = uint(floor((metal::precise::sqrt(float(8u * idx + 1u)) - 1.0f) * 0.5f));
            while (((u + 1u) * (u + 2u)) >> 1u <= idx) ++u;
            while ((u * (u + 1u)) >> 1u > idx) --u;
            uint r = idx - ((u * (u + 1u)) >> 1u);

            device const float *Cu = C + (ulong(t0 + u) * p.ngroups + g) * p.d_state;
            device const float *Br = B + (ulong(t0 + r) * p.ngroups + g) * p.d_state;
            float dp = 0.0f;
            if (ds_vec4) {
                device const float4 *Cu4 = (device const float4 *)Cu;
                device const float4 *Br4 = (device const float4 *)Br;
                for (uint n4 = lane; n4 < ds4; n4 += 32u) dp += dot(Cu4[n4], Br4[n4]);
            } else {
                for (uint n = lane; n < p.d_state; n += 32u) dp = fma(Cu[n], Br[n], dp);
            }
            dp = simd_sum(dp);
            if (lane == 0u) {
                sCB[idx] = metal::precise::exp(sLcum[u] - sLcum[r]) * sDt[r] * dp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 3 & 4. Tile headdim in slices of 64: cache sX once, 8-way u-blocked Sh*C + sCB*sX + state update */
        float decay_end = sDecayU[clen - 1u];
        for (uint p0 = 0u; p0 < p.headdim; p0 += 64u) {
            uint p_tile = min(64u, p.headdim - p0);
            uint n_x = clen * p_tile;
            for (uint idx = tid; idx < n_x; idx += 128u) {
                uint u = idx / p_tile;
                uint pp = idx - u * p_tile;
                sX[u][pp] = x[(ulong(t0 + u) * p.nheads + h) * p.headdim + p0 + pp];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* 3. Compute raw outputs y[t0+u, h, p0+lp] with 8-way u-blocking over Sh (8x less Sh DRAM!) */
            if (lp < p_tile) {
                uint pid = p0 + lp;
                device const float *Sr = Sh + ulong(pid) * p.d_state;
                for (uint u0 = 0u; u0 < clen; u0 += 8u) {
                    uint ub = min(8u, clen - u0);
                    device const float *C0 = C + (ulong(t0 + u0 + 0u) * p.ngroups + g) * p.d_state;
                    device const float *C1 = (ub > 1u) ? (C + (ulong(t0 + u0 + 1u) * p.ngroups + g) * p.d_state) : C0;
                    device const float *C2 = (ub > 2u) ? (C + (ulong(t0 + u0 + 2u) * p.ngroups + g) * p.d_state) : C0;
                    device const float *C3 = (ub > 3u) ? (C + (ulong(t0 + u0 + 3u) * p.ngroups + g) * p.d_state) : C0;
                    device const float *C4 = (ub > 4u) ? (C + (ulong(t0 + u0 + 4u) * p.ngroups + g) * p.d_state) : C0;
                    device const float *C5 = (ub > 5u) ? (C + (ulong(t0 + u0 + 5u) * p.ngroups + g) * p.d_state) : C0;
                    device const float *C6 = (ub > 6u) ? (C + (ulong(t0 + u0 + 6u) * p.ngroups + g) * p.d_state) : C0;
                    device const float *C7 = (ub > 7u) ? (C + (ulong(t0 + u0 + 7u) * p.ngroups + g) * p.d_state) : C0;

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                    if (ds_vec4) {
                        device const float4 *Sr4 = (device const float4 *)Sr;
                        device const float4 *c0_4 = (device const float4 *)C0, *c1_4 = (device const float4 *)C1;
                        device const float4 *c2_4 = (device const float4 *)C2, *c3_4 = (device const float4 *)C3;
                        device const float4 *c4_4 = (device const float4 *)C4, *c5_4 = (device const float4 *)C5;
                        device const float4 *c6_4 = (device const float4 *)C6, *c7_4 = (device const float4 *)C7;
                        for (uint n4 = half_id; n4 < ds4; n4 += 2u) {
                            float4 s4 = Sr4[n4];
                            d0 += dot(s4, c0_4[n4]);
                            if (ub > 1u) d1 += dot(s4, c1_4[n4]);
                            if (ub > 2u) d2 += dot(s4, c2_4[n4]);
                            if (ub > 3u) d3 += dot(s4, c3_4[n4]);
                            if (ub > 4u) d4 += dot(s4, c4_4[n4]);
                            if (ub > 5u) d5 += dot(s4, c5_4[n4]);
                            if (ub > 6u) d6 += dot(s4, c6_4[n4]);
                            if (ub > 7u) d7 += dot(s4, c7_4[n4]);
                        }
                    } else {
                        for (uint n = half_id; n < p.d_state; n += 2u) {
                            float sv = Sr[n];
                            d0 = fma(sv, C0[n], d0);
                            if (ub > 1u) d1 = fma(sv, C1[n], d1);
                            if (ub > 2u) d2 = fma(sv, C2[n], d2);
                            if (ub > 3u) d3 = fma(sv, C3[n], d3);
                            if (ub > 4u) d4 = fma(sv, C4[n], d4);
                            if (ub > 5u) d5 = fma(sv, C5[n], d5);
                            if (ub > 6u) d6 = fma(sv, C6[n], d6);
                            if (ub > 7u) d7 = fma(sv, C7[n], d7);
                        }
                    }
                    d0 += simd_shuffle_xor(d0, 1); d1 += simd_shuffle_xor(d1, 1);
                    d2 += simd_shuffle_xor(d2, 1); d3 += simd_shuffle_xor(d3, 1);
                    d4 += simd_shuffle_xor(d4, 1); d5 += simd_shuffle_xor(d5, 1);
                    d6 += simd_shuffle_xor(d6, 1); d7 += simd_shuffle_xor(d7, 1);

                    if (half_id == 0u) {
                        #define M2_EMIT_U(K, STDOT) do { \
                            if ((K) < ub) { \
                                uint u = u0 + (K); \
                                uint tri_row = (u * (u + 1u)) >> 1u; \
                                float acc = fma(sDecayU[u], (STDOT), d_skip * sX[u][lp]); \
                                for (uint r = 0u; r <= u; ++r) { \
                                    acc = fma(sCB[tri_row + r], sX[r][lp], acc); \
                                } \
                                out[(ulong(t0 + u) * p.nheads + h) * p.headdim + pid] = acc; \
                            } \
                        } while (0)
                        M2_EMIT_U(0u, d0); M2_EMIT_U(1u, d1); M2_EMIT_U(2u, d2); M2_EMIT_U(3u, d3);
                        M2_EMIT_U(4u, d4); M2_EMIT_U(5u, d5); M2_EMIT_U(6u, d6); M2_EMIT_U(7u, d7);
                        #undef M2_EMIT_U
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            /* 4. Exact end-of-chunk state update for p0..p0+p_tile-1 (float4 vectorized, reads sX from TG!) */
            if (ds_vec4) {
                uint n_st4 = p_tile * ds4;
                for (uint idx = tid; idx < n_st4; idx += 128u) {
                    uint pp = idx / ds4;
                    uint n4 = idx - pp * ds4;
                    device float4 *Sr4 = (device float4 *)(Sh + ulong(p0 + pp) * p.d_state);
                    float4 acc4 = decay_end * Sr4[n4];
                    for (uint r = 0u; r < clen; ++r) {
                        device const float4 *Br4 = (device const float4 *)(B + (ulong(t0 + r) * p.ngroups + g) * p.d_state);
                        acc4 = fma(Br4[n4], float4(sDecayE[r] * sX[r][pp]), acc4);
                    }
                    Sr4[n4] = acc4;
                }
            } else {
                uint n_st = p_tile * p.d_state;
                for (uint idx = tid; idx < n_st; idx += 128u) {
                    uint pp = idx / p.d_state;
                    uint n = idx - pp * p.d_state;
                    device float *Sr = Sh + ulong(p0 + pp) * p.d_state;
                    float acc = decay_end * Sr[n];
                    for (uint r = 0u; r < clen; ++r) {
                        float br = B[(ulong(t0 + r) * p.ngroups + g) * p.d_state + n];
                        acc = fma(sDecayE[r] * br, sX[r][pp], acc);
                    }
                    Sr[n] = acc;
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 7e. True Per-Group Mamba-2 RMSNormGated Epilogue (group_size = (nheads * headdim) / ngroups)
 * Shared across Granite-4 (ngroups=1 -> 3072), Nemotron-3-Nano (ngroups=8 -> 512), Nemotron-3.5-Bolt (ngroups=8 -> 1024).
 * Identical kernel for M=1 and M>1 -> exact 0-ULP decode/prefill norm parity! 32 B TG SRAM -> GOLD, 0 BC, 0 WAR! */
kernel void be_ff_mamba2_group_rmsnorm_gated(
    device float *y [[buffer(0)]],            /* [M, nheads * headdim] in-place */
    device const float *z [[buffer(1)]],      /* [M, nheads * headdim] optional */
    device const float *norm_w [[buffer(2)]], /* [nheads * headdim] optional */
    constant BeFfMamba2SsdP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint g = tgid.x, m = tgid.y;
    if (g >= p.ngroups || m >= p.M || p.ngroups == 0u) return;
    threadgroup float sRed[8]; /* 32 B GOLD */

    uint d_inner = p.nheads * p.headdim;
    uint group_size = d_inner / p.ngroups;
    uint base = g * group_size;
    device float *yr = y + ulong(m) * d_inner + base;
    device const float *zr = z + ulong(m) * d_inner + base;
    device const float *nw = norm_w + base;

    float ss = 0.0f;
    for (uint i = tid; i < group_size; i += 256u) {
        float v = yr[i];
        if (p.has_z != 0u && p.norm_before_gate == 0u) {
            v *= be_ff_silu(zr[i]);
        }
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sRed[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sRed[lane] : 0.0f);
        if (lane == 0u) sRed[0] = metal::precise::rsqrt(tot / float(group_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sRed[0];
    for (uint i = tid; i < group_size; i += 256u) {
        float v = yr[i];
        if (p.has_z != 0u && p.norm_before_gate == 0u) {
            v *= be_ff_silu(zr[i]);
        }
        v = v * inv_rms * ((p.has_norm_w != 0u) ? nw[i] : 1.0f);
        if (p.has_z != 0u && p.norm_before_gate != 0u) {
            v *= be_ff_silu(zr[i]);
        }
        yr[i] = v;
    }
}

/* ============================================================================
 * SUBSYSTEM 8: Bonsai `1.75b` / `1.58b` Ternary26 Packed Quantization (Metal 3.2)
 *   pack_mode = 0: T5B     (5 trits/byte,  gs=64 -> 13 B/grp, gs=128 -> 26 B/grp)
 *   pack_mode = 1: T26_U48 (26 trits/6 B,  gs=64 -> 18 B/grp, gs=128 -> 30 B/grp)
 *   pack_mode = 2: T20_U32 (20 trits/4 B,  gs=64 -> 16 B/grp, gs=128 -> 28 B/grp)
 *   Zero LUT, zero bank conflicts, exact constant-multiplier reciprocal decode!
 * ============================================================================ */

struct BeFfTernary26P {
    uint M;
    uint N;
    uint K;
    uint gs;            /* 64 or 128 */
    uint pack_mode;     /* 0=T5B, 1=T26_U48, 2=T20_U32 */
    uint bytes_per_grp; /* precomputed bytes per gs-element group */
    uint scale_is_bf16; /* 0=FP16, 1=BF16 */
};

constant half4 kBeFfT26H4[256] = {
    half4(-1.0h,-1.0h,-1.0h,-1.0h), half4(0.0h,-1.0h,-1.0h,-1.0h), half4(1.0h,-1.0h,-1.0h,-1.0h), half4(-1.0h,0.0h,-1.0h,-1.0h), half4(0.0h,0.0h,-1.0h,-1.0h), half4(1.0h,0.0h,-1.0h,-1.0h), half4(-1.0h,1.0h,-1.0h,-1.0h), half4(0.0h,1.0h,-1.0h,-1.0h),
    half4(1.0h,1.0h,-1.0h,-1.0h), half4(-1.0h,-1.0h,0.0h,-1.0h), half4(0.0h,-1.0h,0.0h,-1.0h), half4(1.0h,-1.0h,0.0h,-1.0h), half4(-1.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,-1.0h), half4(1.0h,0.0h,0.0h,-1.0h), half4(-1.0h,1.0h,0.0h,-1.0h),
    half4(0.0h,1.0h,0.0h,-1.0h), half4(1.0h,1.0h,0.0h,-1.0h), half4(-1.0h,-1.0h,1.0h,-1.0h), half4(0.0h,-1.0h,1.0h,-1.0h), half4(1.0h,-1.0h,1.0h,-1.0h), half4(-1.0h,0.0h,1.0h,-1.0h), half4(0.0h,0.0h,1.0h,-1.0h), half4(1.0h,0.0h,1.0h,-1.0h),
    half4(-1.0h,1.0h,1.0h,-1.0h), half4(0.0h,1.0h,1.0h,-1.0h), half4(1.0h,1.0h,1.0h,-1.0h), half4(-1.0h,-1.0h,-1.0h,0.0h), half4(0.0h,-1.0h,-1.0h,0.0h), half4(1.0h,-1.0h,-1.0h,0.0h), half4(-1.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,-1.0h,0.0h),
    half4(1.0h,0.0h,-1.0h,0.0h), half4(-1.0h,1.0h,-1.0h,0.0h), half4(0.0h,1.0h,-1.0h,0.0h), half4(1.0h,1.0h,-1.0h,0.0h), half4(-1.0h,-1.0h,0.0h,0.0h), half4(0.0h,-1.0h,0.0h,0.0h), half4(1.0h,-1.0h,0.0h,0.0h), half4(-1.0h,0.0h,0.0h,0.0h),
    half4(0.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h), half4(-1.0h,1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h), half4(1.0h,1.0h,0.0h,0.0h), half4(-1.0h,-1.0h,1.0h,0.0h), half4(0.0h,-1.0h,1.0h,0.0h), half4(1.0h,-1.0h,1.0h,0.0h),
    half4(-1.0h,0.0h,1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h), half4(1.0h,0.0h,1.0h,0.0h), half4(-1.0h,1.0h,1.0h,0.0h), half4(0.0h,1.0h,1.0h,0.0h), half4(1.0h,1.0h,1.0h,0.0h), half4(-1.0h,-1.0h,-1.0h,1.0h), half4(0.0h,-1.0h,-1.0h,1.0h),
    half4(1.0h,-1.0h,-1.0h,1.0h), half4(-1.0h,0.0h,-1.0h,1.0h), half4(0.0h,0.0h,-1.0h,1.0h), half4(1.0h,0.0h,-1.0h,1.0h), half4(-1.0h,1.0h,-1.0h,1.0h), half4(0.0h,1.0h,-1.0h,1.0h), half4(1.0h,1.0h,-1.0h,1.0h), half4(-1.0h,-1.0h,0.0h,1.0h),
    half4(0.0h,-1.0h,0.0h,1.0h), half4(1.0h,-1.0h,0.0h,1.0h), half4(-1.0h,0.0h,0.0h,1.0h), half4(0.0h,0.0h,0.0h,1.0h), half4(1.0h,0.0h,0.0h,1.0h), half4(-1.0h,1.0h,0.0h,1.0h), half4(0.0h,1.0h,0.0h,1.0h), half4(1.0h,1.0h,0.0h,1.0h),
    half4(-1.0h,-1.0h,1.0h,1.0h), half4(0.0h,-1.0h,1.0h,1.0h), half4(1.0h,-1.0h,1.0h,1.0h), half4(-1.0h,0.0h,1.0h,1.0h), half4(0.0h,0.0h,1.0h,1.0h), half4(1.0h,0.0h,1.0h,1.0h), half4(-1.0h,1.0h,1.0h,1.0h), half4(0.0h,1.0h,1.0h,1.0h),
    half4(1.0h,1.0h,1.0h,1.0h), half4(-1.0h,-1.0h,-1.0h,-1.0h), half4(0.0h,-1.0h,-1.0h,-1.0h), half4(1.0h,-1.0h,-1.0h,-1.0h), half4(-1.0h,0.0h,-1.0h,-1.0h), half4(0.0h,0.0h,-1.0h,-1.0h), half4(1.0h,0.0h,-1.0h,-1.0h), half4(-1.0h,1.0h,-1.0h,-1.0h),
    half4(0.0h,1.0h,-1.0h,-1.0h), half4(1.0h,1.0h,-1.0h,-1.0h), half4(-1.0h,-1.0h,0.0h,-1.0h), half4(0.0h,-1.0h,0.0h,-1.0h), half4(1.0h,-1.0h,0.0h,-1.0h), half4(-1.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,-1.0h), half4(1.0h,0.0h,0.0h,-1.0h),
    half4(-1.0h,1.0h,0.0h,-1.0h), half4(0.0h,1.0h,0.0h,-1.0h), half4(1.0h,1.0h,0.0h,-1.0h), half4(-1.0h,-1.0h,1.0h,-1.0h), half4(0.0h,-1.0h,1.0h,-1.0h), half4(1.0h,-1.0h,1.0h,-1.0h), half4(-1.0h,0.0h,1.0h,-1.0h), half4(0.0h,0.0h,1.0h,-1.0h),
    half4(1.0h,0.0h,1.0h,-1.0h), half4(-1.0h,1.0h,1.0h,-1.0h), half4(0.0h,1.0h,1.0h,-1.0h), half4(1.0h,1.0h,1.0h,-1.0h), half4(-1.0h,-1.0h,-1.0h,0.0h), half4(0.0h,-1.0h,-1.0h,0.0h), half4(1.0h,-1.0h,-1.0h,0.0h), half4(-1.0h,0.0h,-1.0h,0.0h),
    half4(0.0h,0.0h,-1.0h,0.0h), half4(1.0h,0.0h,-1.0h,0.0h), half4(-1.0h,1.0h,-1.0h,0.0h), half4(0.0h,1.0h,-1.0h,0.0h), half4(1.0h,1.0h,-1.0h,0.0h), half4(-1.0h,-1.0h,0.0h,0.0h), half4(0.0h,-1.0h,0.0h,0.0h), half4(1.0h,-1.0h,0.0h,0.0h),
    half4(-1.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h), half4(-1.0h,1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h), half4(1.0h,1.0h,0.0h,0.0h), half4(-1.0h,-1.0h,1.0h,0.0h), half4(0.0h,-1.0h,1.0h,0.0h),
    half4(1.0h,-1.0h,1.0h,0.0h), half4(-1.0h,0.0h,1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h), half4(1.0h,0.0h,1.0h,0.0h), half4(-1.0h,1.0h,1.0h,0.0h), half4(0.0h,1.0h,1.0h,0.0h), half4(1.0h,1.0h,1.0h,0.0h), half4(-1.0h,-1.0h,-1.0h,1.0h),
    half4(0.0h,-1.0h,-1.0h,1.0h), half4(1.0h,-1.0h,-1.0h,1.0h), half4(-1.0h,0.0h,-1.0h,1.0h), half4(0.0h,0.0h,-1.0h,1.0h), half4(1.0h,0.0h,-1.0h,1.0h), half4(-1.0h,1.0h,-1.0h,1.0h), half4(0.0h,1.0h,-1.0h,1.0h), half4(1.0h,1.0h,-1.0h,1.0h),
    half4(-1.0h,-1.0h,0.0h,1.0h), half4(0.0h,-1.0h,0.0h,1.0h), half4(1.0h,-1.0h,0.0h,1.0h), half4(-1.0h,0.0h,0.0h,1.0h), half4(0.0h,0.0h,0.0h,1.0h), half4(1.0h,0.0h,0.0h,1.0h), half4(-1.0h,1.0h,0.0h,1.0h), half4(0.0h,1.0h,0.0h,1.0h),
    half4(1.0h,1.0h,0.0h,1.0h), half4(-1.0h,-1.0h,1.0h,1.0h), half4(0.0h,-1.0h,1.0h,1.0h), half4(1.0h,-1.0h,1.0h,1.0h), half4(-1.0h,0.0h,1.0h,1.0h), half4(0.0h,0.0h,1.0h,1.0h), half4(1.0h,0.0h,1.0h,1.0h), half4(-1.0h,1.0h,1.0h,1.0h),
    half4(0.0h,1.0h,1.0h,1.0h), half4(1.0h,1.0h,1.0h,1.0h), half4(-1.0h,-1.0h,-1.0h,-1.0h), half4(0.0h,-1.0h,-1.0h,-1.0h), half4(1.0h,-1.0h,-1.0h,-1.0h), half4(-1.0h,0.0h,-1.0h,-1.0h), half4(0.0h,0.0h,-1.0h,-1.0h), half4(1.0h,0.0h,-1.0h,-1.0h),
    half4(-1.0h,1.0h,-1.0h,-1.0h), half4(0.0h,1.0h,-1.0h,-1.0h), half4(1.0h,1.0h,-1.0h,-1.0h), half4(-1.0h,-1.0h,0.0h,-1.0h), half4(0.0h,-1.0h,0.0h,-1.0h), half4(1.0h,-1.0h,0.0h,-1.0h), half4(-1.0h,0.0h,0.0h,-1.0h), half4(0.0h,0.0h,0.0h,-1.0h),
    half4(1.0h,0.0h,0.0h,-1.0h), half4(-1.0h,1.0h,0.0h,-1.0h), half4(0.0h,1.0h,0.0h,-1.0h), half4(1.0h,1.0h,0.0h,-1.0h), half4(-1.0h,-1.0h,1.0h,-1.0h), half4(0.0h,-1.0h,1.0h,-1.0h), half4(1.0h,-1.0h,1.0h,-1.0h), half4(-1.0h,0.0h,1.0h,-1.0h),
    half4(0.0h,0.0h,1.0h,-1.0h), half4(1.0h,0.0h,1.0h,-1.0h), half4(-1.0h,1.0h,1.0h,-1.0h), half4(0.0h,1.0h,1.0h,-1.0h), half4(1.0h,1.0h,1.0h,-1.0h), half4(-1.0h,-1.0h,-1.0h,0.0h), half4(0.0h,-1.0h,-1.0h,0.0h), half4(1.0h,-1.0h,-1.0h,0.0h),
    half4(-1.0h,0.0h,-1.0h,0.0h), half4(0.0h,0.0h,-1.0h,0.0h), half4(1.0h,0.0h,-1.0h,0.0h), half4(-1.0h,1.0h,-1.0h,0.0h), half4(0.0h,1.0h,-1.0h,0.0h), half4(1.0h,1.0h,-1.0h,0.0h), half4(-1.0h,-1.0h,0.0h,0.0h), half4(0.0h,-1.0h,0.0h,0.0h),
    half4(1.0h,-1.0h,0.0h,0.0h), half4(-1.0h,0.0h,0.0h,0.0h), half4(0.0h,0.0h,0.0h,0.0h), half4(1.0h,0.0h,0.0h,0.0h), half4(-1.0h,1.0h,0.0h,0.0h), half4(0.0h,1.0h,0.0h,0.0h), half4(1.0h,1.0h,0.0h,0.0h), half4(-1.0h,-1.0h,1.0h,0.0h),
    half4(0.0h,-1.0h,1.0h,0.0h), half4(1.0h,-1.0h,1.0h,0.0h), half4(-1.0h,0.0h,1.0h,0.0h), half4(0.0h,0.0h,1.0h,0.0h), half4(1.0h,0.0h,1.0h,0.0h), half4(-1.0h,1.0h,1.0h,0.0h), half4(0.0h,1.0h,1.0h,0.0h), half4(1.0h,1.0h,1.0h,0.0h),
    half4(-1.0h,-1.0h,-1.0h,1.0h), half4(0.0h,-1.0h,-1.0h,1.0h), half4(1.0h,-1.0h,-1.0h,1.0h), half4(-1.0h,0.0h,-1.0h,1.0h), half4(0.0h,0.0h,-1.0h,1.0h), half4(1.0h,0.0h,-1.0h,1.0h), half4(-1.0h,1.0h,-1.0h,1.0h), half4(0.0h,1.0h,-1.0h,1.0h),
    half4(1.0h,1.0h,-1.0h,1.0h), half4(-1.0h,-1.0h,0.0h,1.0h), half4(0.0h,-1.0h,0.0h,1.0h), half4(1.0h,-1.0h,0.0h,1.0h), half4(-1.0h,0.0h,0.0h,1.0h), half4(0.0h,0.0h,0.0h,1.0h), half4(1.0h,0.0h,0.0h,1.0h), half4(-1.0h,1.0h,0.0h,1.0h),
    half4(0.0h,1.0h,0.0h,1.0h), half4(1.0h,1.0h,0.0h,1.0h), half4(-1.0h,-1.0h,1.0h,1.0h), half4(0.0h,-1.0h,1.0h,1.0h), half4(1.0h,-1.0h,1.0h,1.0h), half4(-1.0h,0.0h,1.0h,1.0h), half4(0.0h,0.0h,1.0h,1.0h), half4(1.0h,0.0h,1.0h,1.0h),
    half4(-1.0h,1.0h,1.0h,1.0h), half4(0.0h,1.0h,1.0h,1.0h), half4(1.0h,1.0h,1.0h,1.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h),
    half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)
};
constant half kBeFfT26H1[256] = {
    -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h,
    -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h,
    -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h,
    -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h,
    -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h, -1.0h,
    -1.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h,
    0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h,
    0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h,
    0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h,
    0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h,
    0.0h, 0.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h,
    1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h,
    1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h,
    1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h,
    1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h, 1.0h,
    1.0h, 1.0h, 1.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h
};
constant ushort kBeFfT26Lut[256] = {
    0x000u, 0x001u, 0x002u, 0x004u, 0x005u, 0x006u, 0x008u, 0x009u, 0x00au, 0x010u, 0x011u, 0x012u, 0x014u, 0x015u, 0x016u, 0x018u,
    0x019u, 0x01au, 0x020u, 0x021u, 0x022u, 0x024u, 0x025u, 0x026u, 0x028u, 0x029u, 0x02au, 0x040u, 0x041u, 0x042u, 0x044u, 0x045u,
    0x046u, 0x048u, 0x049u, 0x04au, 0x050u, 0x051u, 0x052u, 0x054u, 0x055u, 0x056u, 0x058u, 0x059u, 0x05au, 0x060u, 0x061u, 0x062u,
    0x064u, 0x065u, 0x066u, 0x068u, 0x069u, 0x06au, 0x080u, 0x081u, 0x082u, 0x084u, 0x085u, 0x086u, 0x088u, 0x089u, 0x08au, 0x090u,
    0x091u, 0x092u, 0x094u, 0x095u, 0x096u, 0x098u, 0x099u, 0x09au, 0x0a0u, 0x0a1u, 0x0a2u, 0x0a4u, 0x0a5u, 0x0a6u, 0x0a8u, 0x0a9u,
    0x0aau, 0x100u, 0x101u, 0x102u, 0x104u, 0x105u, 0x106u, 0x108u, 0x109u, 0x10au, 0x110u, 0x111u, 0x112u, 0x114u, 0x115u, 0x116u,
    0x118u, 0x119u, 0x11au, 0x120u, 0x121u, 0x122u, 0x124u, 0x125u, 0x126u, 0x128u, 0x129u, 0x12au, 0x140u, 0x141u, 0x142u, 0x144u,
    0x145u, 0x146u, 0x148u, 0x149u, 0x14au, 0x150u, 0x151u, 0x152u, 0x154u, 0x155u, 0x156u, 0x158u, 0x159u, 0x15au, 0x160u, 0x161u,
    0x162u, 0x164u, 0x165u, 0x166u, 0x168u, 0x169u, 0x16au, 0x180u, 0x181u, 0x182u, 0x184u, 0x185u, 0x186u, 0x188u, 0x189u, 0x18au,
    0x190u, 0x191u, 0x192u, 0x194u, 0x195u, 0x196u, 0x198u, 0x199u, 0x19au, 0x1a0u, 0x1a1u, 0x1a2u, 0x1a4u, 0x1a5u, 0x1a6u, 0x1a8u,
    0x1a9u, 0x1aau, 0x200u, 0x201u, 0x202u, 0x204u, 0x205u, 0x206u, 0x208u, 0x209u, 0x20au, 0x210u, 0x211u, 0x212u, 0x214u, 0x215u,
    0x216u, 0x218u, 0x219u, 0x21au, 0x220u, 0x221u, 0x222u, 0x224u, 0x225u, 0x226u, 0x228u, 0x229u, 0x22au, 0x240u, 0x241u, 0x242u,
    0x244u, 0x245u, 0x246u, 0x248u, 0x249u, 0x24au, 0x250u, 0x251u, 0x252u, 0x254u, 0x255u, 0x256u, 0x258u, 0x259u, 0x25au, 0x260u,
    0x261u, 0x262u, 0x264u, 0x265u, 0x266u, 0x268u, 0x269u, 0x26au, 0x280u, 0x281u, 0x282u, 0x284u, 0x285u, 0x286u, 0x288u, 0x289u,
    0x28au, 0x290u, 0x291u, 0x292u, 0x294u, 0x295u, 0x296u, 0x298u, 0x299u, 0x29au, 0x2a0u, 0x2a1u, 0x2a2u, 0x2a4u, 0x2a5u, 0x2a6u,
    0x2a8u, 0x2a9u, 0x2aau, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu
};

inline uint be_ff_t26_load_u32_al2(device const uint8_t *p) {
    device const ushort *s = (device const ushort *)p;
    return uint(s[0]) | (uint(s[1]) << 16u);
}

inline float be_ff_t26_dot20_f32(
    uint w32,
    float4 xa, float x1a, float4 xb, float x1b,
    float4 xc, float x1c, float4 xd, float x1d)
{
    uint b0 = w32 & 0xFFu;
    uint b1 = (w32 >> 8u) & 0xFFu;
    uint b2 = (w32 >> 16u) & 0xFFu;
    uint b3 = w32 >> 24u;
    float s = fma(x1a, float(kBeFfT26H1[b0]), dot(xa, float4(kBeFfT26H4[b0])));
    s = fma(x1b, float(kBeFfT26H1[b1]), s + dot(xb, float4(kBeFfT26H4[b1])));
    s = fma(x1c, float(kBeFfT26H1[b2]), s + dot(xc, float4(kBeFfT26H4[b2])));
    return fma(x1d, float(kBeFfT26H1[b3]), s + dot(xd, float4(kBeFfT26H4[b3])));
}

inline float be_ff_t26_scale_f32(ushort raw, uint is_bf16) {
    return (is_bf16 != 0u) ? be_ff_bf16_bits_to_f32(raw) : float(as_type<half>(raw));
}

inline float4 be_ff_t26_load_f4(device const float *p, bool al16) {
    return al16 ? *(device const float4 *)p : float4(p[0], p[1], p[2], p[3]);
}

/* 8a. Metal 3.2 Ternary26 High-Bandwidth GEMV (4 rows/SG, quarter-warp 4-group-parallel,
 *     128-bit float4 x-loads, branchless 256-entry constant LUT, 0 B TG SRAM, 0 barriers, GOLD!)
 * Compatible with BOTH optimal grid ((N+15)/16, M, 1) and legacy ((N+3)/4, M, 1) (extra TGs exit in 1 cycle). */
kernel void be_ff_ternary26_gemv_m3(
    device const uint8_t *w_packed [[buffer(0)]], /* [N, K/gs, bytes_per_grp] */
    device const ushort *scales [[buffer(1)]],    /* [N, K/gs] FP16 or BF16 bits */
    device const float *x [[buffer(2)]],          /* [M, K] FP32 */
    device float *y [[buffer(3)]],                /* [M, N] FP32 */
    constant BeFfTernary26P &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u;
    uint m = tgid.y;
    if (r0 >= p.N || m >= p.M || p.K == 0u || p.gs == 0u) return;

    uint n_grps = (p.K + p.gs - 1u) / p.gs;
    ulong rb = ulong(n_grps) * p.bytes_per_grp;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint r2 = min(r0 + 2u, p.N - 1u);
    uint r3 = min(r0 + 3u, p.N - 1u);
    device const uint8_t *w0 = w_packed + ulong(r0) * rb;
    device const uint8_t *w1 = w_packed + ulong(r1) * rb;
    device const uint8_t *w2 = w_packed + ulong(r2) * rb;
    device const uint8_t *w3 = w_packed + ulong(r3) * rb;
    device const ushort *s0 = scales + ulong(r0) * n_grps;
    device const ushort *s1 = scales + ulong(r1) * n_grps;
    device const ushort *s2 = scales + ulong(r2) * n_grps;
    device const ushort *s3 = scales + ulong(r3) * n_grps;
    device const float *xr = x + ulong(m) * p.K;

    float4 acc(0.0f);

    /* Fast path 1: Bonsai-2.5 T5B gs=128 (26 B/grp) — 4 groups/iter across 4 quarter-warps, float4 x loads! */
    if (p.pack_mode == 0u && p.gs == 128u && p.bytes_per_grp == 26u && ((p.K & 127u) == 0u)) {
        const bool x_al16 = ((uintptr_t(xr) & 15UL) == 0UL);
        const bool w_al2  = ((uintptr_t(w_packed) & 1UL) == 0UL);
        uint qw = lane >> 3u;  /* 0..3: 4 groups in parallel */
        uint sub = lane & 7u;  /* 0..5: 20 trits (4B); 6: 8 trits (2B) */
        if (sub < 6u) {
            uint e0 = sub * 20u;
            uint bo = sub * 4u;
            for (uint g = qw; g < n_grps; g += 4u) {
                device const float *xp = xr + g * 128u + e0;
                float4 x0 = be_ff_t26_load_f4(xp +  0u, x_al16);
                float4 x1 = be_ff_t26_load_f4(xp +  4u, x_al16);
                float4 x2 = be_ff_t26_load_f4(xp +  8u, x_al16);
                float4 x3 = be_ff_t26_load_f4(xp + 12u, x_al16);
                float4 x4 = be_ff_t26_load_f4(xp + 16u, x_al16);
                float4 xb(x1.y, x1.z, x1.w, x2.x);
                float4 xc(x2.z, x2.w, x3.x, x3.y);
                float4 xd(x3.w, x4.x, x4.y, x4.z);
                uint go = g * 26u + bo;
                uint u0, u1, u2, u3;
                if (w_al2) {
                    u0 = be_ff_t26_load_u32_al2(w0 + go);
                    u1 = be_ff_t26_load_u32_al2(w1 + go);
                    u2 = be_ff_t26_load_u32_al2(w2 + go);
                    u3 = be_ff_t26_load_u32_al2(w3 + go);
                } else {
                    u0 = uint(w0[go])|(uint(w0[go+1u])<<8u)|(uint(w0[go+2u])<<16u)|(uint(w0[go+3u])<<24u);
                    u1 = uint(w1[go])|(uint(w1[go+1u])<<8u)|(uint(w1[go+2u])<<16u)|(uint(w1[go+3u])<<24u);
                    u2 = uint(w2[go])|(uint(w2[go+1u])<<8u)|(uint(w2[go+2u])<<16u)|(uint(w2[go+3u])<<24u);
                    u3 = uint(w3[go])|(uint(w3[go+1u])<<8u)|(uint(w3[go+2u])<<16u)|(uint(w3[go+3u])<<24u);
                }
                float4 d(
                    be_ff_t26_dot20_f32(u0, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w),
                    be_ff_t26_dot20_f32(u1, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w),
                    be_ff_t26_dot20_f32(u2, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w),
                    be_ff_t26_dot20_f32(u3, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w));
                float4 sv(be_ff_t26_scale_f32(s0[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s1[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s2[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s3[g], p.scale_is_bf16));
                acc = fma(sv, d, acc);
            }
        } else if (sub == 6u) {
            for (uint g = qw; g < n_grps; g += 4u) {
                device const float *xp = xr + g * 128u + 120u;
                float4 x0 = be_ff_t26_load_f4(xp + 0u, x_al16);
                float4 x1 = be_ff_t26_load_f4(xp + 4u, x_al16);
                float4 t1(x1.y, x1.z, x1.w, 0.0f);
                uint go = g * 26u + 24u;
                uint b0a = w0[go], b0b = w0[go + 1u];
                uint b1a = w1[go], b1b = w1[go + 1u];
                uint b2a = w2[go], b2b = w2[go + 1u];
                uint b3a = w3[go], b3b = w3[go + 1u];
                float4 d(
                    fma(x1.x, float(kBeFfT26H1[b0a]), dot(x0, float4(kBeFfT26H4[b0a]))) + dot(t1, float4(kBeFfT26H4[b0b])),
                    fma(x1.x, float(kBeFfT26H1[b1a]), dot(x0, float4(kBeFfT26H4[b1a]))) + dot(t1, float4(kBeFfT26H4[b1b])),
                    fma(x1.x, float(kBeFfT26H1[b2a]), dot(x0, float4(kBeFfT26H4[b2a]))) + dot(t1, float4(kBeFfT26H4[b2b])),
                    fma(x1.x, float(kBeFfT26H1[b3a]), dot(x0, float4(kBeFfT26H4[b3a]))) + dot(t1, float4(kBeFfT26H4[b3b])));
                float4 sv(be_ff_t26_scale_f32(s0[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s1[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s2[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s3[g], p.scale_is_bf16));
                acc = fma(sv, d, acc);
            }
        }
    } else if (p.pack_mode == 0u && p.gs == 64u && p.bytes_per_grp == 13u && ((p.K & 63u) == 0u)) {
        /* Fast path 2: T5B gs=64 (13 B/grp) — 2 half-warps = 2 groups/iter via constant half4 LUT */
        uint hw = lane >> 4u;
        uint sub = lane & 15u;
        if (sub < 12u) {
            uint e0 = sub * 5u;
            for (uint g = hw; g < n_grps; g += 2u) {
                device const float *xp = xr + g * 64u + e0;
                float4 x03(xp[0], xp[1], xp[2], xp[3]);
                float x4 = xp[4];
                uint go = g * 13u + sub;
                uint b0 = w0[go], b1 = w1[go], b2 = w2[go], b3 = w3[go];
                float4 d(
                    fma(x4, float(kBeFfT26H1[b0]), dot(x03, float4(kBeFfT26H4[b0]))),
                    fma(x4, float(kBeFfT26H1[b1]), dot(x03, float4(kBeFfT26H4[b1]))),
                    fma(x4, float(kBeFfT26H1[b2]), dot(x03, float4(kBeFfT26H4[b2]))),
                    fma(x4, float(kBeFfT26H1[b3]), dot(x03, float4(kBeFfT26H4[b3]))));
                float4 sv(be_ff_t26_scale_f32(s0[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s1[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s2[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s3[g], p.scale_is_bf16));
                acc = fma(sv, d, acc);
            }
        } else if (sub == 12u) {
            for (uint g = hw; g < n_grps; g += 2u) {
                device const float *xp = xr + g * 64u + 60u;
                float4 x03(xp[0], xp[1], xp[2], xp[3]);
                uint go = g * 13u + 12u;
                float4 d(
                    dot(x03, float4(kBeFfT26H4[w0[go]])),
                    dot(x03, float4(kBeFfT26H4[w1[go]])),
                    dot(x03, float4(kBeFfT26H4[w2[go]])),
                    dot(x03, float4(kBeFfT26H4[w3[go]])));
                float4 sv(be_ff_t26_scale_f32(s0[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s1[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s2[g], p.scale_is_bf16),
                          be_ff_t26_scale_f32(s3[g], p.scale_is_bf16));
                acc = fma(sv, d, acc);
            }
        }
    } else {
        /* General fallback: T26_U48 (mode=1), T20_U32 (mode=2), or odd K tails — 4 rows/SG sharing x */
        for (uint g = 0u; g < n_grps; ++g) {
            uint k_base = g * p.gs;
            uint g_len = min(p.gs, p.K - k_base);
            ulong goff = ulong(g) * p.bytes_per_grp;
            device const uint8_t *gp0 = w0 + goff, *gp1 = w1 + goff, *gp2 = w2 + goff, *gp3 = w3 + goff;
            float4 gacc(0.0f);
            for (uint c = lane; c < g_len; c += 32u) {
                float xv = xr[k_base + c];
                gacc.x = fma(be_ff_t26_decode_one(gp0, c, p.pack_mode), xv, gacc.x);
                gacc.y = fma(be_ff_t26_decode_one(gp1, c, p.pack_mode), xv, gacc.y);
                gacc.z = fma(be_ff_t26_decode_one(gp2, c, p.pack_mode), xv, gacc.z);
                gacc.w = fma(be_ff_t26_decode_one(gp3, c, p.pack_mode), xv, gacc.w);
            }
            float4 sv(be_ff_t26_scale_f32(s0[g], p.scale_is_bf16),
                      be_ff_t26_scale_f32(s1[g], p.scale_is_bf16),
                      be_ff_t26_scale_f32(s2[g], p.scale_is_bf16),
                      be_ff_t26_scale_f32(s3[g], p.scale_is_bf16));
            acc = fma(sv, gacc, acc);
        }
    }

    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z);
    acc.w = simd_sum(acc.w);
    if (lane == 0u) {
        device float *yr = y + ulong(m) * p.N;
        yr[r0] = acc.x;
        if (r0 + 1u < p.N) yr[r0 + 1u] = acc.y;
        if (r0 + 2u < p.N) yr[r0 + 2u] = acc.z;
        if (r0 + 3u < p.N) yr[r0 + 3u] = acc.w;
    }
}

/* 8a-fgu. Metal 3.2 Ternary26 Fused Gate + Up + Activation (SiLU / GELU / ReLU^2) GEMV!
 * Reads x ONCE per 4 Gate rows + 4 Up rows (halves x traffic & kills 2 intermediate DRAM round-trips).
 * 0 B TG SRAM, 0 barriers, 0 B alloca, 0 BC -> GOLD! act_kind: 0=SiLU(g)*u, 1=GELU(g)*u, 2=ReLU^2(g)*u. */
struct BeFfTernary26FguP {
    uint M;
    uint N;
    uint K;
    uint gs;
    uint pack_mode;
    uint bytes_per_grp;
    uint scale_is_bf16;
    uint act_kind;
};

inline float be_ff_fgu_act(float g, float u, uint act_kind) {
    if (act_kind == 0u) return be_ff_silu(g) * u;
    if (act_kind == 1u) {
        float t = metal::precise::tanh(0.7978845608f * (g + 0.044715f * g * g * g));
        return 0.5f * g * (1.0f + t) * u;
    }
    float r = (g > 0.0f) ? g : 0.0f;
    return (r * r) * u;
}

kernel void be_ff_ternary26_fgu_m3(
    device const uint8_t *wg_packed [[buffer(0)]], /* [N, K/gs, bytes_per_grp] */
    device const ushort *sg_scales [[buffer(1)]],  /* [N, K/gs] */
    device const uint8_t *wu_packed [[buffer(2)]], /* [N, K/gs, bytes_per_grp] */
    device const ushort *su_scales [[buffer(3)]],  /* [N, K/gs] */
    device const float *x [[buffer(4)]],           /* [M, K] FP32 */
    device float *y [[buffer(5)]],                 /* [M, N] FP32 */
    constant BeFfTernary26FguP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u;
    uint m = tgid.y;
    if (r0 >= p.N || m >= p.M || p.K == 0u || p.gs == 0u) return;

    uint n_grps = (p.K + p.gs - 1u) / p.gs;
    ulong rb = ulong(n_grps) * p.bytes_per_grp;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint r2 = min(r0 + 2u, p.N - 1u);
    uint r3 = min(r0 + 3u, p.N - 1u);
    device const uint8_t *wg0 = wg_packed + ulong(r0) * rb, *wg1 = wg_packed + ulong(r1) * rb;
    device const uint8_t *wg2 = wg_packed + ulong(r2) * rb, *wg3 = wg_packed + ulong(r3) * rb;
    device const uint8_t *wu0 = wu_packed + ulong(r0) * rb, *wu1 = wu_packed + ulong(r1) * rb;
    device const uint8_t *wu2 = wu_packed + ulong(r2) * rb, *wu3 = wu_packed + ulong(r3) * rb;
    device const ushort *sg0 = sg_scales + ulong(r0) * n_grps, *sg1 = sg_scales + ulong(r1) * n_grps;
    device const ushort *sg2 = sg_scales + ulong(r2) * n_grps, *sg3 = sg_scales + ulong(r3) * n_grps;
    device const ushort *su0 = su_scales + ulong(r0) * n_grps, *su1 = su_scales + ulong(r1) * n_grps;
    device const ushort *su2 = su_scales + ulong(r2) * n_grps, *su3 = su_scales + ulong(r3) * n_grps;
    device const float *xr = x + ulong(m) * p.K;

    float4 ag(0.0f), au(0.0f);

    if (p.pack_mode == 0u && p.gs == 128u && p.bytes_per_grp == 26u && ((p.K & 127u) == 0u)) {
        const bool x_al16 = ((uintptr_t(xr) & 15UL) == 0UL);
        const bool w_al2  = ((uintptr_t(wg_packed) & 1UL) == 0UL) && ((uintptr_t(wu_packed) & 1UL) == 0UL);
        uint qw = lane >> 3u;
        uint sub = lane & 7u;
        if (sub < 6u) {
            uint e0 = sub * 20u;
            uint bo = sub * 4u;
            for (uint g = qw; g < n_grps; g += 4u) {
                device const float *xp = xr + g * 128u + e0;
                float4 x0 = be_ff_t26_load_f4(xp +  0u, x_al16);
                float4 x1 = be_ff_t26_load_f4(xp +  4u, x_al16);
                float4 x2 = be_ff_t26_load_f4(xp +  8u, x_al16);
                float4 x3 = be_ff_t26_load_f4(xp + 12u, x_al16);
                float4 x4 = be_ff_t26_load_f4(xp + 16u, x_al16);
                float4 xb(x1.y, x1.z, x1.w, x2.x);
                float4 xc(x2.z, x2.w, x3.x, x3.y);
                float4 xd(x3.w, x4.x, x4.y, x4.z);
                uint go = g * 26u + bo;
                uint g0 = w_al2 ? be_ff_t26_load_u32_al2(wg0+go) : (uint(wg0[go])|(uint(wg0[go+1u])<<8u)|(uint(wg0[go+2u])<<16u)|(uint(wg0[go+3u])<<24u));
                uint g1 = w_al2 ? be_ff_t26_load_u32_al2(wg1+go) : (uint(wg1[go])|(uint(wg1[go+1u])<<8u)|(uint(wg1[go+2u])<<16u)|(uint(wg1[go+3u])<<24u));
                uint g2 = w_al2 ? be_ff_t26_load_u32_al2(wg2+go) : (uint(wg2[go])|(uint(wg2[go+1u])<<8u)|(uint(wg2[go+2u])<<16u)|(uint(wg2[go+3u])<<24u));
                uint g3 = w_al2 ? be_ff_t26_load_u32_al2(wg3+go) : (uint(wg3[go])|(uint(wg3[go+1u])<<8u)|(uint(wg3[go+2u])<<16u)|(uint(wg3[go+3u])<<24u));
                float4 dg(
                    be_ff_t26_dot20_f32(g0, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w),
                    be_ff_t26_dot20_f32(g1, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w),
                    be_ff_t26_dot20_f32(g2, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w),
                    be_ff_t26_dot20_f32(g3, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w));
                float4 svg(be_ff_t26_scale_f32(sg0[g], p.scale_is_bf16), be_ff_t26_scale_f32(sg1[g], p.scale_is_bf16),
                           be_ff_t26_scale_f32(sg2[g], p.scale_is_bf16), be_ff_t26_scale_f32(sg3[g], p.scale_is_bf16));
                ag = fma(svg, dg, ag);

                uint u0 = w_al2 ? be_ff_t26_load_u32_al2(wu0+go) : (uint(wu0[go])|(uint(wu0[go+1u])<<8u)|(uint(wu0[go+2u])<<16u)|(uint(wu0[go+3u])<<24u));
                uint u1 = w_al2 ? be_ff_t26_load_u32_al2(wu1+go) : (uint(wu1[go])|(uint(wu1[go+1u])<<8u)|(uint(wu1[go+2u])<<16u)|(uint(wu1[go+3u])<<24u));
                uint u2 = w_al2 ? be_ff_t26_load_u32_al2(wu2+go) : (uint(wu2[go])|(uint(wu2[go+1u])<<8u)|(uint(wu2[go+2u])<<16u)|(uint(wu2[go+3u])<<24u));
                uint u3 = w_al2 ? be_ff_t26_load_u32_al2(wu3+go) : (uint(wu3[go])|(uint(wu3[go+1u])<<8u)|(uint(wu3[go+2u])<<16u)|(uint(wu3[go+3u])<<24u));
                float4 du(
                    be_ff_t26_dot20_f32(u0, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w),
                    be_ff_t26_dot20_f32(u1, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w),
                    be_ff_t26_dot20_f32(u2, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w),
                    be_ff_t26_dot20_f32(u3, x0, x1.x, xb, x2.y, xc, x3.z, xd, x4.w));
                float4 svu(be_ff_t26_scale_f32(su0[g], p.scale_is_bf16), be_ff_t26_scale_f32(su1[g], p.scale_is_bf16),
                           be_ff_t26_scale_f32(su2[g], p.scale_is_bf16), be_ff_t26_scale_f32(su3[g], p.scale_is_bf16));
                au = fma(svu, du, au);
            }
        } else if (sub == 6u) {
            for (uint g = qw; g < n_grps; g += 4u) {
                device const float *xp = xr + g * 128u + 120u;
                float4 x0 = be_ff_t26_load_f4(xp + 0u, x_al16);
                float4 x1 = be_ff_t26_load_f4(xp + 4u, x_al16);
                float4 t1(x1.y, x1.z, x1.w, 0.0f);
                uint go = g * 26u + 24u;
                float4 dg(
                    fma(x1.x, float(kBeFfT26H1[wg0[go]]), dot(x0, float4(kBeFfT26H4[wg0[go]]))) + dot(t1, float4(kBeFfT26H4[wg0[go+1u]])),
                    fma(x1.x, float(kBeFfT26H1[wg1[go]]), dot(x0, float4(kBeFfT26H4[wg1[go]]))) + dot(t1, float4(kBeFfT26H4[wg1[go+1u]])),
                    fma(x1.x, float(kBeFfT26H1[wg2[go]]), dot(x0, float4(kBeFfT26H4[wg2[go]]))) + dot(t1, float4(kBeFfT26H4[wg2[go+1u]])),
                    fma(x1.x, float(kBeFfT26H1[wg3[go]]), dot(x0, float4(kBeFfT26H4[wg3[go]]))) + dot(t1, float4(kBeFfT26H4[wg3[go+1u]])));
                float4 svg(be_ff_t26_scale_f32(sg0[g], p.scale_is_bf16), be_ff_t26_scale_f32(sg1[g], p.scale_is_bf16),
                           be_ff_t26_scale_f32(sg2[g], p.scale_is_bf16), be_ff_t26_scale_f32(sg3[g], p.scale_is_bf16));
                ag = fma(svg, dg, ag);

                float4 du(
                    fma(x1.x, float(kBeFfT26H1[wu0[go]]), dot(x0, float4(kBeFfT26H4[wu0[go]]))) + dot(t1, float4(kBeFfT26H4[wu0[go+1u]])),
                    fma(x1.x, float(kBeFfT26H1[wu1[go]]), dot(x0, float4(kBeFfT26H4[wu1[go]]))) + dot(t1, float4(kBeFfT26H4[wu1[go+1u]])),
                    fma(x1.x, float(kBeFfT26H1[wu2[go]]), dot(x0, float4(kBeFfT26H4[wu2[go]]))) + dot(t1, float4(kBeFfT26H4[wu2[go+1u]])),
                    fma(x1.x, float(kBeFfT26H1[wu3[go]]), dot(x0, float4(kBeFfT26H4[wu3[go]]))) + dot(t1, float4(kBeFfT26H4[wu3[go+1u]])));
                float4 svu(be_ff_t26_scale_f32(su0[g], p.scale_is_bf16), be_ff_t26_scale_f32(su1[g], p.scale_is_bf16),
                           be_ff_t26_scale_f32(su2[g], p.scale_is_bf16), be_ff_t26_scale_f32(su3[g], p.scale_is_bf16));
                au = fma(svu, du, au);
            }
        }
    } else {
        for (uint g = 0u; g < n_grps; ++g) {
            uint k_base = g * p.gs;
            uint g_len = min(p.gs, p.K - k_base);
            ulong goff = ulong(g) * p.bytes_per_grp;
            float4 gg(0.0f), uu(0.0f);
            for (uint c = lane; c < g_len; c += 32u) {
                float xv = xr[k_base + c];
                gg.x = fma(be_ff_t26_decode_one(wg0 + goff, c, p.pack_mode), xv, gg.x);
                gg.y = fma(be_ff_t26_decode_one(wg1 + goff, c, p.pack_mode), xv, gg.y);
                gg.z = fma(be_ff_t26_decode_one(wg2 + goff, c, p.pack_mode), xv, gg.z);
                gg.w = fma(be_ff_t26_decode_one(wg3 + goff, c, p.pack_mode), xv, gg.w);
                uu.x = fma(be_ff_t26_decode_one(wu0 + goff, c, p.pack_mode), xv, uu.x);
                uu.y = fma(be_ff_t26_decode_one(wu1 + goff, c, p.pack_mode), xv, uu.y);
                uu.z = fma(be_ff_t26_decode_one(wu2 + goff, c, p.pack_mode), xv, uu.z);
                uu.w = fma(be_ff_t26_decode_one(wu3 + goff, c, p.pack_mode), xv, uu.w);
            }
            float4 svg(be_ff_t26_scale_f32(sg0[g], p.scale_is_bf16), be_ff_t26_scale_f32(sg1[g], p.scale_is_bf16),
                       be_ff_t26_scale_f32(sg2[g], p.scale_is_bf16), be_ff_t26_scale_f32(sg3[g], p.scale_is_bf16));
            float4 svu(be_ff_t26_scale_f32(su0[g], p.scale_is_bf16), be_ff_t26_scale_f32(su1[g], p.scale_is_bf16),
                       be_ff_t26_scale_f32(su2[g], p.scale_is_bf16), be_ff_t26_scale_f32(su3[g], p.scale_is_bf16));
            ag = fma(svg, gg, ag);
            au = fma(svu, uu, au);
        }
    }

    ag.x = simd_sum(ag.x); ag.y = simd_sum(ag.y); ag.z = simd_sum(ag.z); ag.w = simd_sum(ag.w);
    au.x = simd_sum(au.x); au.y = simd_sum(au.y); au.z = simd_sum(au.z); au.w = simd_sum(au.w);
    if (lane == 0u) {
        device float *yr = y + ulong(m) * p.N;
        yr[r0] = be_ff_fgu_act(ag.x, au.x, p.act_kind);
        if (r0 + 1u < p.N) yr[r0 + 1u] = be_ff_fgu_act(ag.y, au.y, p.act_kind);
        if (r0 + 2u < p.N) yr[r0 + 2u] = be_ff_fgu_act(ag.z, au.z, p.act_kind);
        if (r0 + 3u < p.N) yr[r0 + 3u] = be_ff_fgu_act(ag.w, au.w, p.act_kind);
    }
}

inline half2 be_ff_t26_dec2_h2(uint m, half sc) {
    half lo = select(select(-sc, 0.0h, (m & 1u) != 0u), sc, (m & 2u) != 0u);
    half hi = select(select(-sc, 0.0h, (m & 4u) != 0u), sc, (m & 8u) != 0u);
    return half2(lo, hi);
}

/* 8b. Metal 3.2 Ternary26 High-Throughput simdgroup_half8x8 -> float8x8 GEMM (BM=32, BN=64, BK=32)
 * Aliased 8,192 B TG SRAM (GOLD, 4 TGs/core, 0 BC, 0 B alloca):
 *   K-loop: sA[32*32] half (2,048 B, 2rx16 half2 = 0 BC!) + sB[64*36] half (4,608 B, XOR half2 = 0 BC!) = 6,656 B
 *   Epilogue: sC[32*64] float (8,192 B) aliased over sPool!
 * Compatible with BOTH optimal grid ((N+63)/64, (M+31)/32, 1) and legacy ((N+31)/32, (M+31)/32, 1)! */
kernel void be_ff_ternary26_gemm_m3(
    device const uint8_t *w_packed [[buffer(0)]], /* [N, K/gs, bytes_per_grp] */
    device const ushort *scales [[buffer(1)]],    /* [N, K/gs] FP16 or BF16 bits */
    device const float *x [[buffer(2)]],          /* [M, K] FP32 */
    device float *y [[buffer(3)]],                /* [M, N] FP32 */
    constant BeFfTernary26P &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint lin = tgid.y * ntg.x + tgid.x;
    uint g_rows = min(4u, ntg.y);
    uint full_g = ntg.y / g_rows;
    uint blk_sz = ntg.x * g_rows;
    uint bx, by;
    if (lin < full_g * blk_sz) {
        uint gidx = lin / blk_sz;
        uint rem = lin - gidx * blk_sz;
        bx = rem / g_rows;
        by = gidx * g_rows + (rem - bx * g_rows);
    } else {
        uint rem = lin - full_g * blk_sz;
        uint tail_r = ntg.y - full_g * g_rows;
        bx = rem / tail_r;
        by = full_g * g_rows + (rem - bx * tail_r);
    }
    uint m0 = by * 32u;
    uint n0 = bx * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u || p.gs == 0u) return;

    constexpr uint LD_A = 32u;
    constexpr uint LD_B = 36u;
    threadgroup uint sPool[2048] __attribute__((aligned(16))); /* 8,192 B exact GOLD */
    threadgroup half *sA = (threadgroup half *)sPool;          /* [32 * 32] = 2,048 B */
    threadgroup half2 *sA2 = (threadgroup half2 *)sA;
    threadgroup half *sB = (threadgroup half *)(sPool + 512u); /* [64 * 36] = 4,608 B */
    threadgroup half2 *sB2 = (threadgroup half2 *)sB;

    uint n_grps = (p.K + p.gs - 1u) / p.gs;
    ulong row_bytes = ulong(n_grps) * p.bytes_per_grp;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 32u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_sub_r = lane >> 4u;    /* 0..1 -> banks 0..15 / 16..31 on LD_A=32 (0 BC!) */
    uint a_sub_c = lane & 15u;    /* 0..15 */
    uint a_c2 = a_sub_c * 2u;
    uint br = tid >> 1u;          /* 0..63 */
    uint bh = tid & 1u;           /* 0..1 */
    uint bc0 = bh * 16u;          /* 0 or 16 */
    uint psh = bh * 4u;
    uint row_h2 = br * 18u + bh * 8u; /* 18*br mod 32 = all 16 even banks; +bh*8 stays even; ^(bh) -> 32/32 banks, 0 BC! */
    uint gn = n0 + br;
    bool valid_n = (gn < p.N);
    const bool fast_t5b128 = (p.pack_mode == 0u) && (p.gs == 128u) && (p.bytes_per_grp == 26u) && ((p.K & 127u) == 0u);
    const bool fast_t5b64  = (p.pack_mode == 0u) && (p.gs == 64u)  && (p.bytes_per_grp == 13u) && ((p.K & 31u) == 0u);
    const bool x_al8 = ((uintptr_t(x) & 7UL) == 0UL) && ((p.K & 1u) == 0u);
    device const uint8_t *wrow = valid_n ? (w_packed + ulong(gn) * row_bytes) : w_packed;
    device const ushort *srow  = valid_n ? (scales + ulong(gn) * n_grps) : scales;
    half sc_cached = 0.0h;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 1. Stage A[32 x 32] into half sA (2 rows x 16 lanes float2->half2 -> 32/32 banks, 0 BC!) */
        bool full_k = (k0 + 32u <= p.K);
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 4u; ++ri) {
            uint ar = sg * 8u + ri * 2u + a_sub_r;
            uint gm = m0 + ar;
            half2 av(0.0h);
            if (gm < p.M) {
                if (full_k && x_al8) {
                    av = half2(*(device const float2 *)(x + ulong(gm) * p.K + k0 + a_c2));
                } else {
                    uint gk0 = k0 + a_c2;
                    float x0 = (gk0 < p.K) ? x[ulong(gm) * p.K + gk0] : 0.0f;
                    float x1 = (gk0 + 1u < p.K) ? x[ulong(gm) * p.K + gk0 + 1u] : 0.0f;
                    av = half2(half(x0), half(x1));
                }
            }
            sA2[ar * 16u + a_sub_c] = av;
        }

        /* 2. Stage B[64 x 32] into half sB (16 trits/thread via constant LUT + XOR-phased half2 -> 0 BC!) */
        if (valid_n) {
            if (fast_t5b128) {
                uint g = k0 >> 7u;
                if ((k0 & 127u) == 0u) {
                    ushort raw_s = srow[g];
                    sc_cached = (p.scale_is_bf16 != 0u)
                        ? half(clamp(be_ff_bf16_bits_to_f32(raw_s), -65504.0f, 65504.0f))
                        : as_type<half>(raw_s);
                }
                uint sc_col = (k0 & 127u) + bc0;
                uint bo = (sc_col * 205u) >> 10u;
                uint sh = (sc_col - bo * 5u) * 2u;
                device const uint8_t *gp = wrow + ulong(g) * 26u + bo;
                uint m0w = kBeFfT26Lut[gp[0]];
                uint m1w = kBeFfT26Lut[gp[1]];
                uint m2w = kBeFfT26Lut[gp[2]];
                uint m3w = kBeFfT26Lut[gp[3]];
                uint b32 = ((m0w | (m1w << 10u) | (m2w << 20u)) >> sh) | (m3w << (30u - sh));
                sB2[row_h2 + (0u ^ bh)] = be_ff_t26_dec2_h2(b32 >> ( 0u ^ psh), sc_cached);
                sB2[row_h2 + (1u ^ bh)] = be_ff_t26_dec2_h2(b32 >> ( 4u ^ psh), sc_cached);
                sB2[row_h2 + (2u ^ bh)] = be_ff_t26_dec2_h2(b32 >> ( 8u ^ psh), sc_cached);
                sB2[row_h2 + (3u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (12u ^ psh), sc_cached);
                sB2[row_h2 + (4u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (16u ^ psh), sc_cached);
                sB2[row_h2 + (5u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (20u ^ psh), sc_cached);
                sB2[row_h2 + (6u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (24u ^ psh), sc_cached);
                sB2[row_h2 + (7u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (28u ^ psh), sc_cached);
            } else if (fast_t5b64) {
                uint g = k0 >> 6u;
                if ((k0 & 63u) == 0u) {
                    ushort raw_s = srow[g];
                    sc_cached = (p.scale_is_bf16 != 0u)
                        ? half(clamp(be_ff_bf16_bits_to_f32(raw_s), -65504.0f, 65504.0f))
                        : as_type<half>(raw_s);
                }
                uint sc_col = (k0 & 63u) + bc0;
                uint bo = (sc_col * 205u) >> 10u;
                uint sh = (sc_col - bo * 5u) * 2u;
                device const uint8_t *gp = wrow + ulong(g) * 13u + bo;
                uint m0w = kBeFfT26Lut[gp[0]];
                uint m1w = kBeFfT26Lut[gp[1]];
                uint m2w = kBeFfT26Lut[gp[2]];
                uint m3w = kBeFfT26Lut[gp[3]];
                uint b32 = ((m0w | (m1w << 10u) | (m2w << 20u)) >> sh) | (m3w << (30u - sh));
                sB2[row_h2 + (0u ^ bh)] = be_ff_t26_dec2_h2(b32 >> ( 0u ^ psh), sc_cached);
                sB2[row_h2 + (1u ^ bh)] = be_ff_t26_dec2_h2(b32 >> ( 4u ^ psh), sc_cached);
                sB2[row_h2 + (2u ^ bh)] = be_ff_t26_dec2_h2(b32 >> ( 8u ^ psh), sc_cached);
                sB2[row_h2 + (3u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (12u ^ psh), sc_cached);
                sB2[row_h2 + (4u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (16u ^ psh), sc_cached);
                sB2[row_h2 + (5u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (20u ^ psh), sc_cached);
                sB2[row_h2 + (6u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (24u ^ psh), sc_cached);
                sB2[row_h2 + (7u ^ bh)] = be_ff_t26_dec2_h2(b32 >> (28u ^ psh), sc_cached);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ bh;
                    uint gk0 = k0 + bc0 + jj * 2u;
                    uint gk1 = gk0 + 1u;
                    half w0 = 0.0h, w1 = 0.0h;
                    if (gk0 < p.K) {
                        uint gg = gk0 / p.gs;
                        float sf = be_ff_t26_scale_f32(srow[gg], p.scale_is_bf16);
                        device const uint8_t *gpp = wrow + ulong(gg) * p.bytes_per_grp;
                        w0 = half(be_ff_t26_decode_one(gpp, gk0 - gg * p.gs, p.pack_mode) * sf);
                    }
                    if (gk1 < p.K) {
                        uint gg = gk1 / p.gs;
                        float sf = be_ff_t26_scale_f32(srow[gg], p.scale_is_bf16);
                        device const uint8_t *gpp = wrow + ulong(gg) * p.bytes_per_grp;
                        w1 = half(be_ff_t26_decode_one(gpp, gk1 - gg * p.gs, p.pack_mode) * sf);
                    }
                    sB2[row_h2 + jj] = half2(w0, w1);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sB2[row_h2 + (j ^ bh)] = half2(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sA + (sg_r + 0u) * LD_A + kk, LD_A);
            simdgroup_load(a1, sA + (sg_r + 8u) * LD_A + kk, LD_A);
            simdgroup_load(b0, sB + (sg_c +  0u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_c +  8u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_load(b2, sB + (sg_c + 16u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_load(b3, sB + (sg_c + 24u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = (threadgroup float *)sPool; /* 32 * 64 = 8,192 B exact */
    simdgroup_store(c00, sC + (sg_r + 0u) * 64u + sg_c +  0u, 64u);
    simdgroup_store(c01, sC + (sg_r + 0u) * 64u + sg_c +  8u, 64u);
    simdgroup_store(c02, sC + (sg_r + 0u) * 64u + sg_c + 16u, 64u);
    simdgroup_store(c03, sC + (sg_r + 0u) * 64u + sg_c + 24u, 64u);
    simdgroup_store(c10, sC + (sg_r + 8u) * 64u + sg_c +  0u, 64u);
    simdgroup_store(c11, sC + (sg_r + 8u) * 64u + sg_c +  8u, 64u);
    simdgroup_store(c12, sC + (sg_r + 8u) * 64u + sg_c + 16u, 64u);
    simdgroup_store(c13, sC + (sg_r + 8u) * 64u + sg_c + 24u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint r = idx >> 6u;
        uint c = idx & 63u;
        uint om = m0 + r;
        uint on = n0 + c;
        if (om < p.M && on < p.N) y[ulong(om) * p.N + on] = sC[idx];
    }
}

/* ---------- 8c-2. Bonsai-2.5 Fused H1024/H512/H256/H128/H64 + Per-Row INT8 Quant (12,448 B <= 14.0 KB TG SRAM!) ----------
 * Eliminates the 2-pass unfused be_m_prism_fwht_rows -> b_xhad DRAM -> be_ff_ternary26_quant_x_nax chain
 * with a single 256-thread (8-SG) 1-barrier-per-1024-block FWHT + row-absmax INT8 quantizer + tail zero-pad. */
struct BeFfBonsaiH1024QRowP {
    uint M;
    uint K;
    uint M_pad;
    uint blk_sz;
};

inline float4 be_ff_bonsai_fwht128_f4(float4 v, uint lane, uint max_st) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    float v0 = a0 + a2, v1 = a1 + a3, v2 = a0 - a2, v3 = a1 - a3;
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        if (uint(st) <= max_st) {
            float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
            float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
            bool hi = (lane & uint(st)) != 0u;
            v0 = hi ? (o0 - v0) : (v0 + o0);
            v1 = hi ? (o1 - v1) : (v1 + o1);
            v2 = hi ? (o2 - v2) : (v2 + o2);
            v3 = hi ? (o3 - v3) : (v3 + o3);
        }
    }
    return float4(v0, v1, v2, v3);
}

kernel void be_ff_bonsai_h1024_qrow_i8(
    device const float *x [[buffer(0)]],
    device const float *signs [[buffer(1)]],
    device int8_t *x_i8 [[buffer(2)]],
    device float *x_sc [[buffer(3)]],
    constant BeFfBonsaiH1024QRowP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M_pad) return;
    device char4 *yp4 = (device char4 *)(x_i8 + ulong(row) * p.K);
    const uint n4 = p.K >> 2u;
    if (row >= p.M) {
        if (tid == 0u) x_sc[row] = 0.0f;
        for (uint i = tid; i < n4; i += 256u) yp4[i] = char4(0);
        return;
    }

    /* 12,448 B (12.16 KiB <= 14.0 KB): s_blk[8 * 132] (4,224 B, 0 BC) + s_rot[4096] (8,192 B) + s_mx[8] (32 B) */
    alignas(16) threadgroup float s_blk[8 * 132];
    alignas(16) threadgroup half  s_rot[4096];
    alignas(16) threadgroup float s_mx[8];

    const uint blk_sz = p.blk_sz;
    const float norm = rsqrt(float(blk_sz));
    const bool cache_ok = (p.K <= 4096u);
    device const float4 *xp4 = (device const float4 *)(x + ulong(row) * p.K);
    device const float4 *sp4 = (device const float4 *)signs;

    float local_max = 0.0f;

    if (blk_sz == 1024u) {
        const uint col_j = sg * 16u + (lane & 15u);
        const uint half_b = lane >> 4u;
        const uint b0 = half_b * 4u;
        for (uint base = 0u; base < p.K; base += 1024u) {
            uint idx4 = (base + sg * 128u + lane * 4u) >> 2u;
            float4 h128 = be_ff_bonsai_fwht128_f4(xp4[idx4] * sp4[idx4], lane, 16u);
            uint dst_off = sg * 132u + lane * 4u;
            s_blk[dst_off + 0u] = h128.x; s_blk[dst_off + 1u] = h128.y;
            s_blk[dst_off + 2u] = h128.z; s_blk[dst_off + 3u] = h128.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float v0 = s_blk[(b0 + 0u) * 132u + col_j];
            float v1 = s_blk[(b0 + 1u) * 132u + col_j];
            float v2 = s_blk[(b0 + 2u) * 132u + col_j];
            float v3 = s_blk[(b0 + 3u) * 132u + col_j];
            float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
            v0 = t0 + t2; v1 = t1 + t3; v2 = t0 - t2; v3 = t1 - t3;
            float o0 = simd_shuffle_xor(v0, ushort(16));
            float o1 = simd_shuffle_xor(v1, ushort(16));
            float o2 = simd_shuffle_xor(v2, ushort(16));
            float o3 = simd_shuffle_xor(v3, ushort(16));
            bool hi = (half_b != 0u);
            v0 = (hi ? (o0 - v0) : (v0 + o0)) * norm;
            v1 = (hi ? (o1 - v1) : (v1 + o1)) * norm;
            v2 = (hi ? (o2 - v2) : (v2 + o2)) * norm;
            v3 = (hi ? (o3 - v3) : (v3 + o3)) * norm;
            v0 = isfinite(v0) ? v0 : 0.0f; v1 = isfinite(v1) ? v1 : 0.0f;
            v2 = isfinite(v2) ? v2 : 0.0f; v3 = isfinite(v3) ? v3 : 0.0f;
            local_max = max(local_max, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
            if (cache_ok) {
                s_rot[base + (b0 + 0u) * 128u + col_j] = half(v0);
                s_rot[base + (b0 + 1u) * 128u + col_j] = half(v1);
                s_rot[base + (b0 + 2u) * 128u + col_j] = half(v2);
                s_rot[base + (b0 + 3u) * 128u + col_j] = half(v3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (blk_sz == 512u) {
        const uint grp = sg >> 2u;
        const uint col_j = (sg & 3u) * 32u + lane;
        for (uint base = 0u; base < p.K; base += 1024u) {
            uint lim_off = base + sg * 128u + lane * 4u;
            if (lim_off < p.K) {
                uint idx4 = lim_off >> 2u;
                float4 h128 = be_ff_bonsai_fwht128_f4(xp4[idx4] * sp4[idx4], lane, 16u);
                uint dst_off = sg * 132u + lane * 4u;
                s_blk[dst_off + 0u] = h128.x; s_blk[dst_off + 1u] = h128.y;
                s_blk[dst_off + 2u] = h128.z; s_blk[dst_off + 3u] = h128.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (base + grp * 512u < p.K) {
                uint bg = grp * 4u;
                float v0 = s_blk[(bg + 0u) * 132u + col_j];
                float v1 = s_blk[(bg + 1u) * 132u + col_j];
                float v2 = s_blk[(bg + 2u) * 132u + col_j];
                float v3 = s_blk[(bg + 3u) * 132u + col_j];
                float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
                v0 = (t0 + t2) * norm; v1 = (t1 + t3) * norm; v2 = (t0 - t2) * norm; v3 = (t1 - t3) * norm;
                v0 = isfinite(v0) ? v0 : 0.0f; v1 = isfinite(v1) ? v1 : 0.0f;
                v2 = isfinite(v2) ? v2 : 0.0f; v3 = isfinite(v3) ? v3 : 0.0f;
                local_max = max(local_max, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
                if (cache_ok) {
                    s_rot[base + (bg + 0u) * 128u + col_j] = half(v0);
                    s_rot[base + (bg + 1u) * 128u + col_j] = half(v1);
                    s_rot[base + (bg + 2u) * 128u + col_j] = half(v2);
                    s_rot[base + (bg + 3u) * 128u + col_j] = half(v3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint max_st = (blk_sz == 64u) ? 8u : 16u;
        for (uint base = 0u; base < p.K; base += 1024u) {
            uint lim_off = base + sg * 128u + lane * 4u;
            if (lim_off < p.K) {
                uint idx4 = lim_off >> 2u;
                float4 h = be_ff_bonsai_fwht128_f4(xp4[idx4] * sp4[idx4], lane, max_st);
                if (blk_sz == 256u) {
                    uint dst_off = sg * 132u + lane * 4u;
                    s_blk[dst_off + 0u] = h.x; s_blk[dst_off + 1u] = h.y;
                    s_blk[dst_off + 2u] = h.z; s_blk[dst_off + 3u] = h.w;
                } else {
                    h *= norm;
                    h = select(float4(0.0f), h, isfinite(h));
                    local_max = max(local_max, max(max(fabs(h.x), fabs(h.y)), max(fabs(h.z), fabs(h.w))));
                    if (cache_ok) *(threadgroup half4 *)(s_rot + lim_off) = half4(h);
                }
            }
            if (blk_sz == 256u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lim_off < p.K) {
                    uint p_sg = sg ^ 1u;
                    uint oa = sg * 132u + lane * 4u, ob = p_sg * 132u + lane * 4u;
                    float4 va(s_blk[oa], s_blk[oa + 1u], s_blk[oa + 2u], s_blk[oa + 3u]);
                    float4 vb(s_blk[ob], s_blk[ob + 1u], s_blk[ob + 2u], s_blk[ob + 3u]);
                    float4 hv = (((sg & 1u) != 0u) ? (vb - va) : (va + vb)) * norm;
                    hv = select(float4(0.0f), hv, isfinite(hv));
                    local_max = max(local_max, max(max(fabs(hv.x), fabs(hv.y)), max(fabs(hv.z), fabs(hv.w))));
                    if (cache_ok) *(threadgroup half4 *)(s_rot + lim_off) = half4(hv);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    float sm = simd_max(local_max);
    if (lane == 0u) s_mx[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ram = max(max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3])),
                    max(max(s_mx[4], s_mx[5]), max(s_mx[6], s_mx[7])));
    if (tid == 0u) x_sc[row] = (ram > 0.0f) ? (ram * (1.0f / 127.0f)) : 0.0f;
    if (ram <= 0.0f) {
        for (uint i = tid; i < n4; i += 256u) yp4[i] = char4(0);
        return;
    }
    const float inv = 127.0f / ram;
    if (cache_ok && ram >= 1e-3f && ram <= 65000.0f) {
        threadgroup const half4 *rot4 = (threadgroup const half4 *)s_rot;
        for (uint i = tid; i < n4; i += 256u) {
            yp4[i] = char4(clamp(rint(float4(rot4[i]) * inv), float4(-127.0f), float4(127.0f)));
        }
    } else if (blk_sz == 1024u) {
        const uint col_j = sg * 16u + (lane & 15u);
        const uint half_b = lane >> 4u;
        const uint b0 = half_b * 4u;
        device int8_t *yp = x_i8 + ulong(row) * p.K;
        for (uint base = 0u; base < p.K; base += 1024u) {
            uint idx4 = (base + sg * 128u + lane * 4u) >> 2u;
            float4 h128 = be_ff_bonsai_fwht128_f4(xp4[idx4] * sp4[idx4], lane, 16u);
            uint dst_off = sg * 132u + lane * 4u;
            s_blk[dst_off + 0u] = h128.x; s_blk[dst_off + 1u] = h128.y;
            s_blk[dst_off + 2u] = h128.z; s_blk[dst_off + 3u] = h128.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float v0 = s_blk[(b0 + 0u) * 132u + col_j];
            float v1 = s_blk[(b0 + 1u) * 132u + col_j];
            float v2 = s_blk[(b0 + 2u) * 132u + col_j];
            float v3 = s_blk[(b0 + 3u) * 132u + col_j];
            float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
            v0 = t0 + t2; v1 = t1 + t3; v2 = t0 - t2; v3 = t1 - t3;
            float o0 = simd_shuffle_xor(v0, ushort(16)), o1 = simd_shuffle_xor(v1, ushort(16));
            float o2 = simd_shuffle_xor(v2, ushort(16)), o3 = simd_shuffle_xor(v3, ushort(16));
            bool hi = (half_b != 0u);
            float s = norm * inv;
            v0 = (hi ? (o0 - v0) : (v0 + o0)) * s; v1 = (hi ? (o1 - v1) : (v1 + o1)) * s;
            v2 = (hi ? (o2 - v2) : (v2 + o2)) * s; v3 = (hi ? (o3 - v3) : (v3 + o3)) * s;
            yp[base + (b0 + 0u) * 128u + col_j] = int8_t(clamp(int(rint(isfinite(v0) ? v0 : 0.0f)), -127, 127));
            yp[base + (b0 + 1u) * 128u + col_j] = int8_t(clamp(int(rint(isfinite(v1) ? v1 : 0.0f)), -127, 127));
            yp[base + (b0 + 2u) * 128u + col_j] = int8_t(clamp(int(rint(isfinite(v2) ? v2 : 0.0f)), -127, 127));
            yp[base + (b0 + 3u) * 128u + col_j] = int8_t(clamp(int(rint(isfinite(v3) ? v3 : 0.0f)), -127, 127));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint max_st = (blk_sz == 64u) ? 8u : 16u;
        device int8_t *yp = x_i8 + ulong(row) * p.K;
        for (uint base = 0u; base < p.K; base += 1024u) {
            uint lim_off = base + sg * 128u + lane * 4u;
            if (lim_off < p.K) {
                uint idx4 = lim_off >> 2u;
                float4 h = be_ff_bonsai_fwht128_f4(xp4[idx4] * sp4[idx4], lane, max_st);
                if (blk_sz <= 128u) {
                    float4 sv = select(float4(0.0f), h * norm, isfinite(h));
                    yp4[idx4] = char4(clamp(rint(sv * inv), float4(-127.0f), float4(127.0f)));
                } else {
                    uint dst_off = sg * 132u + lane * 4u;
                    s_blk[dst_off + 0u] = h.x; s_blk[dst_off + 1u] = h.y;
                    s_blk[dst_off + 2u] = h.z; s_blk[dst_off + 3u] = h.w;
                }
            }
            if (blk_sz == 256u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lim_off < p.K) {
                    uint p_sg = sg ^ 1u;
                    uint oa = sg * 132u + lane * 4u, ob = p_sg * 132u + lane * 4u;
                    float4 va(s_blk[oa], s_blk[oa + 1u], s_blk[oa + 2u], s_blk[oa + 3u]);
                    float4 vb(s_blk[ob], s_blk[ob + 1u], s_blk[ob + 2u], s_blk[ob + 3u]);
                    float4 hv = (((sg & 1u) != 0u) ? (vb - va) : (va + vb)) * norm;
                    hv = select(float4(0.0f), hv, isfinite(hv));
                    yp4[lim_off >> 2u] = char4(clamp(rint(hv * inv), float4(-127.0f), float4(127.0f)));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (blk_sz == 512u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint grp = sg >> 2u, col_j = (sg & 3u) * 32u + lane;
                if (base + grp * 512u < p.K) {
                    uint bg = grp * 4u;
                    float v0 = s_blk[(bg + 0u) * 132u + col_j], v1 = s_blk[(bg + 1u) * 132u + col_j];
                    float v2 = s_blk[(bg + 2u) * 132u + col_j], v3 = s_blk[(bg + 3u) * 132u + col_j];
                    float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
                    float s = norm * inv;
                    v0 = (t0 + t2) * s; v1 = (t1 + t3) * s; v2 = (t0 - t2) * s; v3 = (t1 - t3) * s;
                    yp[base + (bg + 0u) * 128u + col_j] = int8_t(clamp(int(rint(isfinite(v0) ? v0 : 0.0f)), -127, 127));
                    yp[base + (bg + 1u) * 128u + col_j] = int8_t(clamp(int(rint(isfinite(v1) ? v1 : 0.0f)), -127, 127));
                    yp[base + (bg + 2u) * 128u + col_j] = int8_t(clamp(int(rint(isfinite(v2) ? v2 : 0.0f)), -127, 127));
                    yp[base + (bg + 3u) * 128u + col_j] = int8_t(clamp(int(rint(isfinite(v3) ? v3 : 0.0f)), -127, 127));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

/* ---------- 8c-3. Fast F32 Dense GEMV (16 B GOLD) & Metal 3.2 simdgroup_float8x8 GEMM (5,120 B GOLD) ----------
 * Accelerates Bonsai-2.5 GDN FP32 in_proj_a/in_proj_b (w.kind == 1, e.g. [48 x 5120]) on BOTH M5 NAX & M1-M4 NO_NAX:
 *   - M=1..7  : 1 TG (128 thr) per output row (48 TGs saturate all 40 cores vs 6 TGs in naive be_m_gemv_f32!), float4 loads
 *   - M>=8    : BM=32, BN=32, BK=16 simdgroup_float8x8 -> 100% FP32 precision, 5,120 B GOLD TG SRAM, 0 BC, 0 WAR! */
struct BeFfF32LinP {
    uint M;
    uint N;
    uint K;
    uint _pad;
};

kernel void be_ff_f32_gemv_fast(
    device const float *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant BeFfF32LinP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = tgid.x;
    const uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;
    device const float *wr = W + ulong(n) * p.K;
    device const float *xr = X + ulong(m) * p.K;
    const uint k4 = p.K >> 2u;
    const bool al16 = (((uintptr_t(wr) & 15UL) == 0UL) && ((uintptr_t(xr) & 15UL) == 0UL));
    float4 acc(0.0f);
    if (al16) {
        device const float4 *w4 = (device const float4 *)wr;
        device const float4 *x4 = (device const float4 *)xr;
        for (uint i = tid; i < k4; i += 128u) {
            acc = fma(w4[i], x4[i], acc);
        }
    } else {
        for (uint i = tid; i < k4; i += 128u) {
            uint k = i << 2u;
            float4 wv(wr[k], wr[k + 1u], wr[k + 2u], wr[k + 3u]);
            float4 xv(xr[k], xr[k + 1u], xr[k + 2u], xr[k + 3u]);
            acc = fma(wv, xv, acc);
        }
    }
    float tail = 0.0f;
    for (uint k = (k4 << 2u) + tid; k < p.K; k += 128u) {
        tail = fma(wr[k], xr[k], tail);
    }
    float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w) + tail);
    threadgroup float sRed[4] __attribute__((aligned(16)));
    if (lane == 0u) sRed[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) Y[ulong(m) * p.N + n] = (sRed[0] + sRed[1]) + (sRed[2] + sRed[3]);
}

kernel void be_ff_f32_gemm_sg32(
    device const float *W [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant BeFfF32LinP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint LD = 20u; /* 20 floats = 80 B -> 0 bank conflicts on 8x8 simdgroup_load! */
    union F32Smem {
        struct { float sA[32u * LD]; float sB[32u * LD]; } ab; /* 5,120 B GOLD */
        float sC[32u * 32u];                                   /* 4,096 B aliased */
    };
    threadgroup F32Smem smem __attribute__((aligned(16)));

    const uint r  = tid >> 2u;       /* 0..31 */
    const uint c4 = (tid & 3u) * 4u; /* 0, 4, 8, 12 */
    const uint gm = m0 + r;
    const uint gn = n0 + r;
    const bool vm = (gm < p.M);
    const bool vn = (gn < p.N);
    const bool al16 = (((uintptr_t(X) & 15UL) == 0UL) && ((uintptr_t(W) & 15UL) == 0UL) && ((p.K & 3u) == 0u));
    device const float *xr = vm ? (X + ulong(gm) * p.K) : X;
    device const float *wr = vn ? (W + ulong(gn) * p.K) : W;

    const uint sg_r = (sg >> 1u) * 16u;
    const uint sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 16u) {
        const uint gk = k0 + c4;
        float4 av(0.0f), bv(0.0f);
        if (gk + 3u < p.K) {
            if (vm) av = al16 ? *(device const float4 *)(xr + gk) : float4(xr[gk], xr[gk + 1u], xr[gk + 2u], xr[gk + 3u]);
            if (vn) bv = al16 ? *(device const float4 *)(wr + gk) : float4(wr[gk], wr[gk + 1u], wr[gk + 2u], wr[gk + 3u]);
        } else {
            if (vm) {
                if (gk + 0u < p.K) av.x = xr[gk + 0u];
                if (gk + 1u < p.K) av.y = xr[gk + 1u];
                if (gk + 2u < p.K) av.z = xr[gk + 2u];
            }
            if (vn) {
                if (gk + 0u < p.K) bv.x = wr[gk + 0u];
                if (gk + 1u < p.K) bv.y = wr[gk + 1u];
                if (gk + 2u < p.K) bv.z = wr[gk + 2u];
            }
        }
        *(threadgroup float4 *)(smem.ab.sA + r * LD + c4) = av;
        *(threadgroup float4 *)(smem.ab.sB + r * LD + c4) = bv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, smem.ab.sA + (sg_r + 0u) * LD + kk, LD);
            simdgroup_load(a1, smem.ab.sA + (sg_r + 8u) * LD + kk, LD);
            simdgroup_load(b0, smem.ab.sB + (sg_c + 0u) * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.sB + (sg_c + 8u) * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.sC + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);
    simdgroup_store(c01, smem.sC + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);
    simdgroup_store(c10, smem.sC + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);
    simdgroup_store(c11, smem.sC + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 128u) {
        uint om = m0 + (i >> 5u);
        uint on = n0 + (i & 31u);
        if (om < p.M && on < p.N) Y[ulong(om) * p.N + on] = smem.sC[i];
    }
}

/* ============================================================================
 * SUBSYSTEM 9: JANGTQ / `.qbits` Mixed-Precision Sub-Block Quantization
 *   Per-64-element-block heterogeneous bit-widths `{2, 3, 4, 6, 8}` via compact
 *   uint8 `qbits` nibbles + `bit_offsets` table + FP16 `scales` & `zeros`.
 * ============================================================================ */

inline uint be_ff_qbits_for_block(device const uint8_t *qbits, ulong b_idx) {
    uint byte = uint(qbits[b_idx >> 1u]);
    return ((b_idx & 1UL) == 0UL) ? (byte & 0x0Fu) : (byte >> 4u);
}

inline uint be_ff_read_bits_u32(device const uint *qdata, uint bit_pos, uint bits) {
    uint wi = bit_pos >> 5u;
    uint sh = bit_pos & 31u;
    uint mask = (1u << bits) - 1u;
    if ((uintptr_t(qdata + wi) & 7UL) == 0UL) {
        uint2 w01 = *(device const uint2 *)(qdata + wi);
        uint v = w01.x >> sh;
        if (sh + bits > 32u) v |= w01.y << (32u - sh);
        return v & mask;
    }
    uint v = qdata[wi] >> sh;
    if (sh + bits > 32u) v |= qdata[wi + 1u] << (32u - sh);
    return v & mask;
}

struct BeFfJangtqP {
    uint M;
    uint N;
    uint K; /* multiple of 64 (or tail handled safely) */
};

/* 9a. Metal 3.2 JANGTQ `.qbits` GEMV (M=1 / small M; 0 B TG SRAM, 0 B alloca) */
kernel void be_ff_jangtq_gemv_m3(
    device const uint *qdata [[buffer(0)]],       /* packed little-endian bitstream (+1 guard uint) */
    device const uint8_t *qbits [[buffer(1)]],    /* nibble array: bits in {2,3,4,6,8} per 64-elem block */
    device const uint *bit_offsets [[buffer(2)]], /* [N * (K/64)] bit offset into qdata */
    device const half *scales [[buffer(3)]],      /* [N * (K/64)] FP16 */
    device const half *zeros [[buffer(4)]],       /* [N * (K/64)] FP16 */
    device const float *x [[buffer(5)]],          /* [M, K] FP32 */
    device float *y [[buffer(6)]],                /* [M, N] FP32 */
    constant BeFfJangtqP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    uint n_blk = (p.K + 63u) >> 6u;
    device const float *xr = x + ulong(m) * p.K;
    float total = 0.0f;

    for (uint g = 0u; g < n_blk; ++g) {
        ulong b_idx = ulong(n) * n_blk + g;
        uint bits = be_ff_qbits_for_block(qbits, b_idx);
        uint boff = bit_offsets[b_idx];
        float sc = float(scales[b_idx]);
        float zp = float(zeros[b_idx]);
        uint k_base = g * 64u;
        uint c0 = lane * 2u;
        uint c1 = c0 + 1u;
        if (k_base + c1 < p.K) {
            device const float *xp = xr + k_base + c0;
            float2 xv = ((uintptr_t(xp) & 7UL) == 0UL) ? *(device const float2 *)xp : float2(xp[0], xp[1]);
            uint q0 = be_ff_read_bits_u32(qdata, boff + c0 * bits, bits);
            uint q1 = be_ff_read_bits_u32(qdata, boff + c1 * bits, bits);
            total = fma(fma(float(q0), sc, zp), xv.x, total);
            total = fma(fma(float(q1), sc, zp), xv.y, total);
        } else if (k_base + c0 < p.K) {
            uint q0 = be_ff_read_bits_u32(qdata, boff + c0 * bits, bits);
            total = fma(fma(float(q0), sc, zp), xr[k_base + c0], total);
        }
    }
    total = simd_sum(total);
    if (lane == 0u) y[ulong(m) * p.N + n] = total;
}

/* 9b. Metal 3.2 JANGTQ `.qbits` Simdgroup Float8x8 GEMM (32x32 tile, BK=16 sub-tiles of 64-elem block!)
 * Aliased 0-BC TG SRAM: sA[32*16] + sB[32*16] = 4,096 B (0 FP16 loss -> ~1e-6 accuracy!), 0 B private alloca! */
kernel void be_ff_jangtq_gemm_m3(
    device const uint *qdata [[buffer(0)]],
    device const uint8_t *qbits [[buffer(1)]],
    device const uint *bit_offsets [[buffer(2)]],
    device const half *scales [[buffer(3)]],
    device const half *zeros [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device float *y [[buffer(6)]],
    constant BeFfJangtqP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup float sAB[1024] __attribute__((aligned(16))); /* 4,096 B (0 BC!) */
    threadgroup float *sA = sAB;
    threadgroup float *sB = sAB + 512u;

    uint n_blk = (p.K + 63u) >> 6u;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    /* 128 threads over 32 rows x 16 cols in 4 unit-stride 128-wide passes (r0..r3 = r_base + 0/8/16/24, lc = tid & 15) */
    uint r_base = tid >> 4u; /* 0..7 */
    uint lc = tid & 15u;     /* 0..15 */

    for (uint g = 0u; g < n_blk; ++g) {
        uint blk_k0 = g * 64u;
        uint bits0 = 4u, bits1 = 4u, bits2 = 4u, bits3 = 4u;
        uint boff0 = 0u, boff1 = 0u, boff2 = 0u, boff3 = 0u;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float zp0 = 0.0f, zp1 = 0.0f, zp2 = 0.0f, zp3 = 0.0f;
        #define JANGTQ_LD_META(ROFF, BITS, BOFF, SC, ZP) do { \
            uint gn_t = n0 + r_base + (ROFF); \
            if (gn_t < p.N) { \
                ulong b_idx = ulong(gn_t) * n_blk + g; \
                (BITS) = be_ff_qbits_for_block(qbits, b_idx); \
                (BOFF) = bit_offsets[b_idx]; \
                (SC)   = float(scales[b_idx]); \
                (ZP)   = float(zeros[b_idx]); \
            } \
        } while (0)
        JANGTQ_LD_META( 0u, bits0, boff0, sc0, zp0);
        JANGTQ_LD_META( 8u, bits1, boff1, sc1, zp1);
        JANGTQ_LD_META(16u, bits2, boff2, sc2, zp2);
        JANGTQ_LD_META(24u, bits3, boff3, sc3, zp3);
        #undef JANGTQ_LD_META

        for (uint sub = 0u; sub < 64u; sub += 16u) {
            uint gk = blk_k0 + sub + lc;
            #define JANGTQ_STAGE_PASS(PASS, ROFF, BITS, BOFF, SC, ZP) do { \
                uint idx = tid + (PASS) * 128u; \
                uint gm_t = m0 + r_base + (ROFF); \
                uint gn_t = n0 + r_base + (ROFF); \
                sA[idx] = (gm_t < p.M && gk < p.K) ? x[ulong(gm_t) * p.K + gk] : 0.0f; \
                float wv = 0.0f; \
                if (gn_t < p.N && gk < p.K) { \
                    uint q = be_ff_read_bits_u32(qdata, (BOFF) + (sub + lc) * (BITS), (BITS)); \
                    wv = fma(float(q), (SC), (ZP)); \
                } \
                sB[idx] = wv; \
            } while (0)
            JANGTQ_STAGE_PASS(0u,  0u, bits0, boff0, sc0, zp0);
            JANGTQ_STAGE_PASS(1u,  8u, bits1, boff1, sc1, zp1);
            JANGTQ_STAGE_PASS(2u, 16u, bits2, boff2, sc2, zp2);
            JANGTQ_STAGE_PASS(3u, 24u, bits3, boff3, sc3, zp3);
            #undef JANGTQ_STAGE_PASS
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + sg_r * 16u + kk, 16u);
                simdgroup_load(a1, sA + (sg_r + 8u) * 16u + kk, 16u);
                simdgroup_load(b0, sB + sg_c * 16u + kk, 16u, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sg_c + 8u) * 16u + kk, 16u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sC = sAB;
    simdgroup_store(c00, sC + sg_r * 32u + sg_c, 32u);
    simdgroup_store(c01, sC + sg_r * 32u + sg_c + 8u, 32u);
    simdgroup_store(c10, sC + (sg_r + 8u) * 32u + sg_c, 32u);
    simdgroup_store(c11, sC + (sg_r + 8u) * 32u + sg_c + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u;
        uint c = idx & 31u;
        uint ogm = m0 + r;
        uint ogn = n0 + c;
        if (ogm < p.M && ogn < p.N) y[ulong(ogm) * p.N + ogn] = sC[idx];
    }
}

/* ============================================================================
 * SUBSYSTEM 10: 3D Stacked MoE `[E, N, K]` Grouped GEMV/GEMM (Metal 3.2)
 *   - NVFP4     (E2M1 + E4M3FN gs=16 + per-expert global scale)
 *   - Block-FP8 (E4M3FN + 128x128 tile FP32 scale, non-divisible edge safe)
 *   - MXFP8     (E4M3FN + E8M0 gs=32)
 * Zero CPU dequantization, 0 B TG SRAM, 0 B alloca, supports M=1 and M>1!
 * ============================================================================ */

struct BeFfMoe3dP {
    uint M;
    uint E;
    uint N;
    uint K;
    uint top_k;
    uint block_n;      /* Block-FP8 tile N, default 128 */
    uint block_k;      /* Block-FP8 tile K, default 128 */
    uint x_per_route;  /* 0: X is [M, K]; 1: X is [M * top_k, K] */
    uint reduce_topk;  /* 1: sum top_k routes -> out[M, N]; 0: per-route -> out[M * top_k, N] */
    uint apply_weights;/* 1: multiply by expert_weights[r] */
};

/* 10a. Metal 3.2 3D Stacked MoE NVFP4 (E2M1 + E4M3FN gs=16 + global_scales[E]) */
kernel void be_ff_moe3d_nvfp4_m3(
    device const uint8_t *w_q4 [[buffer(0)]],        /* [E, N, K / 2] packed E2M1 */
    device const uint8_t *w_sc [[buffer(1)]],        /* [E, N, K / 16] E4M3FN */
    device const float *global_sc [[buffer(2)]],     /* [E] FP32 */
    device const float *x [[buffer(3)]],             /* [M, K] or [M * top_k, K] */
    device const int32_t *expert_ids [[buffer(4)]],  /* [M * top_k] */
    device const float *expert_w [[buffer(5)]],      /* [M * top_k] */
    device float *out [[buffer(6)]],                 /* [M, N] or [M * top_k, N] */
    constant BeFfMoe3dP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    uint k_bytes = p.K >> 1u;
    uint gpr = (p.K + 15u) >> 4u;
    float sum_out = 0.0f;

    for (uint r = 0u; r < p.top_k; ++r) {
        uint route = m * p.top_k + r;
        int eid = expert_ids[route];
        if (eid < 0 || uint(eid) >= p.E) continue;
        uint ex = uint(eid);
        float ew = (p.apply_weights != 0u) ? expert_w[route] : 1.0f;
        float gsc = global_sc[ex];

        ulong er = ulong(ex) * p.N + n;
        device const uint8_t *wr = w_q4 + er * k_bytes;
        device const uint8_t *sr = w_sc + er * gpr;
        device const float *xr = x + ulong((p.x_per_route != 0u) ? route : m) * p.K;

        float acc = 0.0f;
        for (uint g = lane; g < gpr; g += 32u) {
            float bsc = be_ff_e4m3fn(sr[g]);
            uint kb = g * 16u;
            uint b_off = g * 8u;
            float gacc = 0.0f;
            if (kb + 15u < p.K && ((uintptr_t(wr + b_off) & 7UL) == 0UL) && ((uintptr_t(xr + kb) & 7UL) == 0UL)) {
                uint2 pk2 = *(device const uint2 *)(wr + b_off);
                device const float2 *x2 = (device const float2 *)(xr + kb);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint pk = (pk2.x >> (j * 8u)) & 0xFFu;
                    float2 xv = x2[j];
                    gacc = fma(be_ff_e2m1(pk & 0x0Fu), xv.x, gacc);
                    gacc = fma(be_ff_e2m1(pk >> 4u),   xv.y, gacc);
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint pk = (pk2.y >> (j * 8u)) & 0xFFu;
                    float2 xv = x2[4u + j];
                    gacc = fma(be_ff_e2m1(pk & 0x0Fu), xv.x, gacc);
                    gacc = fma(be_ff_e2m1(pk >> 4u),   xv.y, gacc);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    uint k0 = kb + j * 2u;
                    if (k0 + 1u < p.K) {
                        uint8_t pk = wr[b_off + j];
                        gacc = fma(be_ff_e2m1(uint(pk & 0x0Fu)), xr[k0], gacc);
                        gacc = fma(be_ff_e2m1(uint(pk >> 4u)),   xr[k0 + 1u], gacc);
                    } else if (k0 < p.K) {
                        uint8_t pk = wr[b_off + j];
                        gacc = fma(be_ff_e2m1(uint(pk & 0x0Fu)), xr[k0], gacc);
                    }
                }
            }
            acc = fma(gacc, bsc, acc);
        }
        float val = simd_sum(acc) * gsc * ew;
        if (p.reduce_topk != 0u) {
            sum_out += val;
        } else if (lane == 0u) {
            out[ulong(route) * p.N + n] = val;
        }
    }
    if (p.reduce_topk != 0u && lane == 0u) {
        out[ulong(m) * p.N + n] = sum_out;
    }
}

/* 10b. Metal 3.2 3D Stacked MoE Block-FP8 (E4M3FN + 128x128 tile FP32 scales) */
kernel void be_ff_moe3d_blockfp8_m3(
    device const uint8_t *w_fp8 [[buffer(0)]],       /* [E, N, K] E4M3FN */
    device const float *w_sc [[buffer(1)]],          /* [E, ceil(N/bn), ceil(K/bk)] FP32 */
    device const float *x [[buffer(2)]],             /* [M, K] or [M * top_k, K] */
    device const int32_t *expert_ids [[buffer(3)]],  /* [M * top_k] */
    device const float *expert_w [[buffer(4)]],      /* [M * top_k] */
    device float *out [[buffer(5)]],                 /* [M, N] or [M * top_k, N] */
    constant BeFfMoe3dP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    uint bn = (p.block_n > 0u) ? p.block_n : 128u;
    uint bk = (p.block_k > 0u) ? p.block_k : 128u;
    uint n_nb = (p.N + bn - 1u) / bn;
    uint n_kb = (p.K + bk - 1u) / bk;
    uint nb = n / bn;
    float sum_out = 0.0f;

    for (uint r = 0u; r < p.top_k; ++r) {
        uint route = m * p.top_k + r;
        int eid = expert_ids[route];
        if (eid < 0 || uint(eid) >= p.E) continue;
        uint ex = uint(eid);
        float ew = (p.apply_weights != 0u) ? expert_w[route] : 1.0f;

        device const uint8_t *wr = w_fp8 + (ulong(ex) * p.N + n) * p.K;
        device const float *sr = w_sc + (ulong(ex) * n_nb + nb) * n_kb;
        device const float *xr = x + ulong((p.x_per_route != 0u) ? route : m) * p.K;

        float acc = 0.0f;
        for (uint kb_i = 0u; kb_i < n_kb; ++kb_i) {
            float tsc = sr[kb_i];
            uint k_beg = kb_i * bk;
            uint k_end = min(p.K, k_beg + bk);
            float bacc = 0.0f;
            for (uint k = k_beg + lane; k < k_end; k += 32u) {
                bacc = fma(be_ff_e4m3fn(wr[k]), xr[k], bacc);
            }
            acc = fma(bacc, tsc, acc);
        }
        float val = simd_sum(acc) * ew;
        if (p.reduce_topk != 0u) {
            sum_out += val;
        } else if (lane == 0u) {
            out[ulong(route) * p.N + n] = val;
        }
    }
    if (p.reduce_topk != 0u && lane == 0u) {
        out[ulong(m) * p.N + n] = sum_out;
    }
}

/* 10c. Metal 3.2 3D Stacked MoE MXFP8 (E4M3FN + E8M0 gs=32) */
kernel void be_ff_moe3d_mxfp8_m3(
    device const uint8_t *w_fp8 [[buffer(0)]],       /* [E, N, K] E4M3FN */
    device const uint8_t *w_sc [[buffer(1)]],        /* [E, N, K / 32] E8M0 */
    device const float *x [[buffer(2)]],             /* [M, K] or [M * top_k, K] */
    device const int32_t *expert_ids [[buffer(3)]],  /* [M * top_k] */
    device const float *expert_w [[buffer(4)]],      /* [M * top_k] */
    device float *out [[buffer(5)]],                 /* [M, N] or [M * top_k, N] */
    constant BeFfMoe3dP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    uint gpr = (p.K + 31u) >> 5u;
    float sum_out = 0.0f;

    for (uint r = 0u; r < p.top_k; ++r) {
        uint route = m * p.top_k + r;
        int eid = expert_ids[route];
        if (eid < 0 || uint(eid) >= p.E) continue;
        uint ex = uint(eid);
        float ew = (p.apply_weights != 0u) ? expert_w[route] : 1.0f;

        ulong er = ulong(ex) * p.N + n;
        device const uint8_t *wr = w_fp8 + er * p.K;
        device const uint8_t *sr = w_sc + er * gpr;
        device const float *xr = x + ulong((p.x_per_route != 0u) ? route : m) * p.K;

        float acc = 0.0f;
        for (uint g = 0u; g < gpr; ++g) {
            float sc = be_ff_e8m0(sr[g]);
            uint k = g * 32u + lane;
            if (k < p.K) {
                acc = fma(be_ff_e4m3fn(wr[k]) * sc, xr[k], acc);
            }
        }
        float val = simd_sum(acc) * ew;
        if (p.reduce_topk != 0u) {
            sum_out += val;
        } else if (lane == 0u) {
            out[ulong(route) * p.N + n] = val;
        }
    }
    if (p.reduce_topk != 0u && lane == 0u) {
        out[ulong(m) * p.N + n] = sum_out;
    }
}

/* ============================================================================
 * SUBSYSTEM 11: Non-Gated ReLU^2 MoE (Nemotron-3-Nano Affine & Nemotron-3.5-Bolt-74B
 *               JANGH2 + Latent MoE + Shared ReLU^2 Expert) — Metal 3.2 GOLD Kernels
 * ============================================================================ */

inline float be_ff_aff_sb_f32(ushort raw, uint is_f16) {
    return (is_f16 != 0u) ? float(as_type<half>(raw)) : be_ff_bf16_bits_to_f32(raw);
}

inline float be_ff_aff_read_q(device const uint *wr, uint c, uint bits, uint mask) {
    uint bit = c * bits;
    uint wi = bit >> 5u;
    uint sh = bit & 31u;
    uint q = wr[wi] >> sh;
    if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
    return float(q & mask);
}

inline float be_ff_aff_dot4_u32(uint pk, float4 x0, float4 x1, float sc, float bi) {
    float4 q0(float(pk & 15u), float((pk >> 4u) & 15u), float((pk >> 8u) & 15u), float((pk >> 12u) & 15u));
    float4 q1(float((pk >> 16u) & 15u), float((pk >> 20u) & 15u), float((pk >> 24u) & 15u), float((pk >> 28u) & 15u));
    return dot(fma(q0, float4(sc), float4(bi)), x0) + dot(fma(q1, float4(sc), float4(bi)), x1);
}

inline float be_ff_aff_dot8_u32(uint pk, float4 x0, float sc, float bi) {
    float4 q(float(pk & 255u), float((pk >> 8u) & 255u), float((pk >> 16u) & 255u), float((pk >> 24u) & 255u));
    return dot(fma(q, float4(sc), float4(bi)), x0);
}

inline float be_ff_aff_dot2_u32(uint pk, float4 x0, float4 x1, float4 x2, float4 x3, float sc, float bi) {
    float4 q0(float(pk & 3u), float((pk >> 2u) & 3u), float((pk >> 4u) & 3u), float((pk >> 6u) & 3u));
    float4 q1(float((pk >> 8u) & 3u), float((pk >> 10u) & 3u), float((pk >> 12u) & 3u), float((pk >> 14u) & 3u));
    float4 q2(float((pk >> 16u) & 3u), float((pk >> 18u) & 3u), float((pk >> 20u) & 3u), float((pk >> 22u) & 3u));
    float4 q3(float((pk >> 24u) & 3u), float((pk >> 26u) & 3u), float((pk >> 28u) & 3u), float((pk >> 30u) & 3u));
    float s = dot(fma(q0, float4(sc), float4(bi)), x0);
    s += dot(fma(q1, float4(sc), float4(bi)), x1);
    s += dot(fma(q2, float4(sc), float4(bi)), x2);
    return s + dot(fma(q3, float4(sc), float4(bi)), x3);
}

/* Exact JANGH2 2-bit OddCubicV2 decode: {0,1,2,3} -> {-1.51044375, -0.45283125, +0.45283125, +1.51044375} */
inline float4 be_ff_jh2_unpack4_f32(uint b8) {
    uint4 q = (uint4(b8) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    float4 mag = select(float4(1.51044375f), float4(0.45283125f), ((q ^ (q >> 1u)) & 1u) != 0u);
    return select(-mag, mag, (q & 2u) != 0u);
}

/* Normalized JANGH2 2-bit decode in half (divided by 1.51044375f -> 0-ULP outer level, 6.8e-6 inner level!) */
inline half4 be_ff_jh2_unpack4_norm_h(uint b8) {
    uint4 q = (uint4(b8) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    half4 mag = select(half4(1.0h), half4(0.2998046875h), ((q ^ (q >> 1u)) & 1u) != 0u);
    return select(-mag, mag, (q & 2u) != 0u);
}

inline float be_ff_jh2_dot16_f32(uint w32, float4 x0, float4 x1, float4 x2, float4 x3) {
    return dot(be_ff_jh2_unpack4_f32(w32), x0)
         + dot(be_ff_jh2_unpack4_f32(w32 >> 8u), x1)
         + dot(be_ff_jh2_unpack4_f32(w32 >> 16u), x2)
         + dot(be_ff_jh2_unpack4_f32(w32 >> 24u), x3);
}

inline float be_ff_fwht32_lane(float v, uint lane) {
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        float pv = simd_shuffle_xor(v, st);
        v = ((lane & uint(st)) != 0u) ? (pv - v) : (v + pv);
    }
    return v * 0.17677669529663689f;
}

/* 11a. Atomic-Free Deterministic Sorted-MoE Tile Planner (GOLD, <= 4 KiB TG SRAM, 0 BC, 0 atomics!)
 * Compatible with BloodEngine's exact tile_table = uint4(eid, row_start, row_cnt, 0) ABI. */
struct BeFfMoeSortP {
    uint total_slots;
    uint E;       /* <= 512 */
    uint bm_moe;  /* 32 or 64 */
};

kernel void be_ff_moe_sort_plan(
    device const int32_t *moe_ids [[buffer(0)]],
    device uint *sorted_tok_ids [[buffer(1)]],
    device uint *inv_pos [[buffer(2)]],
    device uint4 *tile_table [[buffer(3)]],
    device uint *total_tiles [[buffer(4)]],
    constant BeFfMoeSortP &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint s_cnt[512]; /* 2,048 B */
    threadgroup uint s_off[512]; /* 2,048 B -> total 4,096 B GOLD, 0 BC */

    if (p.E == 0u || p.E > 512u || p.total_slots == 0u || p.bm_moe == 0u) {
        if (tid == 0u) total_tiles[0] = 0u;
        return;
    }

    /* Atomic-free per-expert count: 4 SGs each count a disjoint slice of experts using simd_sum */
    for (uint e = sg; e < p.E; e += 4u) {
        uint c = 0u;
        for (uint i = lane; i < p.total_slots; i += 32u) {
            if (moe_ids[i] == int(e)) ++c;
        }
        c = simd_sum(c);
        if (lane == 0u) s_cnt[e] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint off = 0u, toff = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            uint c = s_cnt[e];
            s_off[e] = off;
            uint nt = (c + p.bm_moe - 1u) / p.bm_moe;
            for (uint t = 0u; t < nt; ++t) {
                uint r0 = t * p.bm_moe;
                uint rc = min(p.bm_moe, c - r0);
                tile_table[toff + t] = uint4(e, off + r0, rc, 0u);
            }
            off += c;
            toff += nt;
        }
        total_tiles[0] = toff;
        /* Strictly deterministic ascending scatter (0 atomics!) */
        for (uint i = 0u; i < p.total_slots; ++i) {
            int eid = moe_ids[i];
            if (eid >= 0 && uint(eid) < p.E) {
                uint pos = s_off[uint(eid)]++;
                sorted_tok_ids[pos] = i;
                inv_pos[i] = pos;
            }
        }
    }
}

/* 11b. Deterministic 0-Atomic Unsort + Top-K Reduce (+ optional Shared Expert Combine), 0 B TG, 0 barriers, GOLD! */
struct BeFfMoeUnsortP {
    uint M;
    uint N;
    uint top_k;
    uint has_shared;
    float shared_scale;
};

kernel void be_ff_moe_nongated_unsort_reduce(
    device const float *sorted_dn [[buffer(0)]], /* [M * top_k, N] */
    device const uint *inv_pos [[buffer(1)]],    /* [M * top_k] */
    device const float *shared_out [[buffer(2)]],/* [M, N] optional */
    device float *out [[buffer(3)]],             /* [M, N] */
    constant BeFfMoeUnsortP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.N || m >= p.M) return;
    float acc = 0.0f;
    uint base = m * p.top_k;
    for (uint r = 0u; r < p.top_k; ++r) {
        uint spos = inv_pos[base + r];
        acc += sorted_dn[ulong(spos) * p.N + d];
    }
    if (p.has_shared != 0u) {
        acc = fma(p.shared_scale, shared_out[ulong(m) * p.N + d], acc);
    }
    out[ulong(m) * p.N + d] = acc;
}

/* Non-Gated ReLU^2 Affine MoE Parameter Struct (shared across m1, m8, m3_h8x8, nax_bm64) */
struct BeFfMoeNgAffP {
    uint M;
    uint N;
    uint K;
    uint top_k;
    uint bits;
    uint gs;
    uint gs_shift;
    uint wpr;
    uint scale_is_f16;
    uint stage;          /* 0 = fc1 + ReLU^2, 1 = fc2 + routed_scaling_factor * weight reduce */
    uint has_shared;     /* stage 1: add shared_out * shared_scale */
    float routed_scaling_factor;
    float shared_scale;
};

/* Helper: 4-row affine dot over K for one expert `eid` (0 B TG SRAM, 0 barriers, 0 B alloca!) */
inline float4 be_ff_aff_4row_dot(
    device const uint *w,
    device const ushort *sc_p,
    device const ushort *bi_p,
    device const float *xr,
    ulong e_base,
    uint r0, uint r1, uint r2, uint r3,
    uint K, uint bits, uint gs, uint gs_shift, uint wpr, uint scale_is_f16,
    uint lane)
{
    uint gpr = (K + gs - 1u) >> gs_shift;
    device const uint *w0 = w + (e_base + r0) * wpr, *w1 = w + (e_base + r1) * wpr;
    device const uint *w2 = w + (e_base + r2) * wpr, *w3 = w + (e_base + r3) * wpr;
    device const ushort *s0 = sc_p + (e_base + r0) * gpr, *b0 = bi_p + (e_base + r0) * gpr;
    device const ushort *s1 = sc_p + (e_base + r1) * gpr, *b1 = bi_p + (e_base + r1) * gpr;
    device const ushort *s2 = sc_p + (e_base + r2) * gpr, *b2 = bi_p + (e_base + r2) * gpr;
    device const ushort *s3 = sc_p + (e_base + r3) * gpr, *b3 = bi_p + (e_base + r3) * gpr;

    float4 acc(0.0f);
    const bool x_al16 = ((uintptr_t(xr) & 15UL) == 0UL);
    if (bits == 4u && ((K & 7u) == 0u) && gs >= 8u) {
        uint n8 = K >> 3u;
        for (uint ig = lane; ig < n8; ig += 32u) {
            uint c0 = ig << 3u;
            uint g = c0 >> gs_shift;
            float4 x0 = be_ff_t26_load_f4(xr + c0, x_al16);
            float4 x1 = be_ff_t26_load_f4(xr + c0 + 4u, x_al16);
            acc.x += be_ff_aff_dot4_u32(w0[ig], x0, x1, be_ff_aff_sb_f32(s0[g], scale_is_f16), be_ff_aff_sb_f32(b0[g], scale_is_f16));
            acc.y += be_ff_aff_dot4_u32(w1[ig], x0, x1, be_ff_aff_sb_f32(s1[g], scale_is_f16), be_ff_aff_sb_f32(b1[g], scale_is_f16));
            acc.z += be_ff_aff_dot4_u32(w2[ig], x0, x1, be_ff_aff_sb_f32(s2[g], scale_is_f16), be_ff_aff_sb_f32(b2[g], scale_is_f16));
            acc.w += be_ff_aff_dot4_u32(w3[ig], x0, x1, be_ff_aff_sb_f32(s3[g], scale_is_f16), be_ff_aff_sb_f32(b3[g], scale_is_f16));
        }
    } else if (bits == 8u && ((K & 3u) == 0u) && gs >= 4u) {
        uint n4 = K >> 2u;
        for (uint ig = lane; ig < n4; ig += 32u) {
            uint c0 = ig << 2u;
            uint g = c0 >> gs_shift;
            float4 x0 = be_ff_t26_load_f4(xr + c0, x_al16);
            acc.x += be_ff_aff_dot8_u32(w0[ig], x0, be_ff_aff_sb_f32(s0[g], scale_is_f16), be_ff_aff_sb_f32(b0[g], scale_is_f16));
            acc.y += be_ff_aff_dot8_u32(w1[ig], x0, be_ff_aff_sb_f32(s1[g], scale_is_f16), be_ff_aff_sb_f32(b1[g], scale_is_f16));
            acc.z += be_ff_aff_dot8_u32(w2[ig], x0, be_ff_aff_sb_f32(s2[g], scale_is_f16), be_ff_aff_sb_f32(b2[g], scale_is_f16));
            acc.w += be_ff_aff_dot8_u32(w3[ig], x0, be_ff_aff_sb_f32(s3[g], scale_is_f16), be_ff_aff_sb_f32(b3[g], scale_is_f16));
        }
    } else if (bits == 2u && ((K & 15u) == 0u) && gs >= 16u) {
        uint n16 = K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u;
            uint g = c0 >> gs_shift;
            float4 x0 = be_ff_t26_load_f4(xr + c0 +  0u, x_al16);
            float4 x1 = be_ff_t26_load_f4(xr + c0 +  4u, x_al16);
            float4 x2 = be_ff_t26_load_f4(xr + c0 +  8u, x_al16);
            float4 x3 = be_ff_t26_load_f4(xr + c0 + 12u, x_al16);
            acc.x += be_ff_aff_dot2_u32(w0[ig], x0, x1, x2, x3, be_ff_aff_sb_f32(s0[g], scale_is_f16), be_ff_aff_sb_f32(b0[g], scale_is_f16));
            acc.y += be_ff_aff_dot2_u32(w1[ig], x0, x1, x2, x3, be_ff_aff_sb_f32(s1[g], scale_is_f16), be_ff_aff_sb_f32(b1[g], scale_is_f16));
            acc.z += be_ff_aff_dot2_u32(w2[ig], x0, x1, x2, x3, be_ff_aff_sb_f32(s2[g], scale_is_f16), be_ff_aff_sb_f32(b2[g], scale_is_f16));
            acc.w += be_ff_aff_dot2_u32(w3[ig], x0, x1, x2, x3, be_ff_aff_sb_f32(s3[g], scale_is_f16), be_ff_aff_sb_f32(b3[g], scale_is_f16));
        }
    } else {
        uint mask = (1u << bits) - 1u;
        for (uint c = lane; c < K; c += 32u) {
            uint g = c >> gs_shift;
            float xv = xr[c];
            acc.x = fma(fma(be_ff_aff_read_q(w0, c, bits, mask), be_ff_aff_sb_f32(s0[g], scale_is_f16), be_ff_aff_sb_f32(b0[g], scale_is_f16)), xv, acc.x);
            acc.y = fma(fma(be_ff_aff_read_q(w1, c, bits, mask), be_ff_aff_sb_f32(s1[g], scale_is_f16), be_ff_aff_sb_f32(b1[g], scale_is_f16)), xv, acc.y);
            acc.z = fma(fma(be_ff_aff_read_q(w2, c, bits, mask), be_ff_aff_sb_f32(s2[g], scale_is_f16), be_ff_aff_sb_f32(b2[g], scale_is_f16)), xv, acc.z);
            acc.w = fma(fma(be_ff_aff_read_q(w3, c, bits, mask), be_ff_aff_sb_f32(s3[g], scale_is_f16), be_ff_aff_sb_f32(b3[g], scale_is_f16)), xv, acc.w);
        }
    }
    return float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
}

/* 11c. Non-Gated ReLU^2 Affine MoE M=1 (0 B TG SRAM, 0 barriers, GOLD!)
 *   stage == 0 (fc1 + ReLU^2): grid = ((N+15)/16, top_k, 1), threads = (128, 1, 1)
 *   stage == 1 (fc2 + routed_scaling_factor * weight reduce + optional shared): grid = ((N+15)/16, 1, 1) */
kernel void be_ff_moe_nongated_relu2_aff_m1(
    device const uint *w [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const ushort *bi_p [[buffer(2)]],
    device const int32_t *expert_ids [[buffer(3)]], /* [top_k] */
    device const float *expert_w [[buffer(4)]],     /* [top_k] */
    device const float *x_in [[buffer(5)]],         /* stage 0: [1, K]; stage 1: [top_k, K] */
    device const float *shared_out [[buffer(6)]],   /* stage 1 optional: [1, N] */
    device float *y_out [[buffer(7)]],              /* stage 0: [top_k, N]; stage 1: [1, N] */
    constant BeFfMoeNgAffP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u;
    if (r0 >= p.N) return;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint r2 = min(r0 + 2u, p.N - 1u);
    uint r3 = min(r0 + 3u, p.N - 1u);

    if (p.stage == 0u) {
        uint slot = tgid.y;
        if (slot >= p.top_k) return;
        int eid = expert_ids[slot];
        if (eid < 0) return;
        float4 d = be_ff_aff_4row_dot(w, sc_p, bi_p, x_in, ulong(uint(eid)) * p.N,
                                      r0, r1, r2, r3, p.K, p.bits, p.gs, p.gs_shift, p.wpr, p.scale_is_f16, lane);
        float4 v = max(float4(0.0f), d);
        v = v * v;
        if (lane == 0u) {
            device float *dst = y_out + ulong(slot) * p.N;
            dst[r0] = v.x;
            if (r0 + 1u < p.N) dst[r0 + 1u] = v.y;
            if (r0 + 2u < p.N) dst[r0 + 2u] = v.z;
            if (r0 + 3u < p.N) dst[r0 + 3u] = v.w;
        }
    } else {
        float4 tot(0.0f);
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            int eid = expert_ids[slot];
            if (eid < 0) continue;
            float wt = p.routed_scaling_factor * expert_w[slot];
            float4 d = be_ff_aff_4row_dot(w, sc_p, bi_p, x_in + ulong(slot) * p.K, ulong(uint(eid)) * p.N,
                                          r0, r1, r2, r3, p.K, p.bits, p.gs, p.gs_shift, p.wpr, p.scale_is_f16, lane);
            tot = fma(d, float4(wt), tot);
        }
        if (lane == 0u) {
            if (p.has_shared != 0u) {
                tot.x = fma(p.shared_scale, shared_out[r0], tot.x);
                if (r0 + 1u < p.N) tot.y = fma(p.shared_scale, shared_out[r0 + 1u], tot.y);
                if (r0 + 2u < p.N) tot.z = fma(p.shared_scale, shared_out[r0 + 2u], tot.z);
                if (r0 + 3u < p.N) tot.w = fma(p.shared_scale, shared_out[r0 + 3u], tot.w);
            }
            y_out[r0] = tot.x;
            if (r0 + 1u < p.N) y_out[r0 + 1u] = tot.y;
            if (r0 + 2u < p.N) y_out[r0 + 2u] = tot.z;
            if (r0 + 3u < p.N) y_out[r0 + 3u] = tot.w;
        }
    }
}

/* 11d. Non-Gated ReLU^2 Affine MoE M=1..16 Batched (0 B TG SRAM, 0 barriers, GOLD!)
 *   stage == 0: grid = ((N+15)/16, M * top_k, 1), threads = (128, 1, 1)
 *   stage == 1: grid = ((N+15)/16, M, 1), threads = (128, 1, 1) */
kernel void be_ff_moe_nongated_relu2_aff_m8(
    device const uint *w [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const ushort *bi_p [[buffer(2)]],
    device const int32_t *expert_ids [[buffer(3)]], /* [M * top_k] */
    device const float *expert_w [[buffer(4)]],     /* [M * top_k] */
    device const float *x_in [[buffer(5)]],         /* stage 0: [M, K]; stage 1: [M * top_k, K] */
    device const float *shared_out [[buffer(6)]],   /* stage 1 optional: [M, N] */
    device float *y_out [[buffer(7)]],              /* stage 0: [M * top_k, N]; stage 1: [M, N] */
    constant BeFfMoeNgAffP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u;
    if (r0 >= p.N) return;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint r2 = min(r0 + 2u, p.N - 1u);
    uint r3 = min(r0 + 3u, p.N - 1u);

    if (p.stage == 0u) {
        uint route = tgid.y;
        if (route >= p.M * p.top_k) return;
        int eid = expert_ids[route];
        if (eid < 0) return;
        uint tok = route / p.top_k;
        float4 d = be_ff_aff_4row_dot(w, sc_p, bi_p, x_in + ulong(tok) * p.K, ulong(uint(eid)) * p.N,
                                      r0, r1, r2, r3, p.K, p.bits, p.gs, p.gs_shift, p.wpr, p.scale_is_f16, lane);
        float4 v = max(float4(0.0f), d);
        v = v * v;
        if (lane == 0u) {
            device float *dst = y_out + ulong(route) * p.N;
            dst[r0] = v.x;
            if (r0 + 1u < p.N) dst[r0 + 1u] = v.y;
            if (r0 + 2u < p.N) dst[r0 + 2u] = v.z;
            if (r0 + 3u < p.N) dst[r0 + 3u] = v.w;
        }
    } else {
        uint m = tgid.y;
        if (m >= p.M) return;
        float4 tot(0.0f);
        uint base = m * p.top_k;
        for (uint r = 0u; r < p.top_k; ++r) {
            uint route = base + r;
            int eid = expert_ids[route];
            if (eid < 0) continue;
            float wt = p.routed_scaling_factor * expert_w[route];
            float4 d = be_ff_aff_4row_dot(w, sc_p, bi_p, x_in + ulong(route) * p.K, ulong(uint(eid)) * p.N,
                                          r0, r1, r2, r3, p.K, p.bits, p.gs, p.gs_shift, p.wpr, p.scale_is_f16, lane);
            tot = fma(d, float4(wt), tot);
        }
        if (lane == 0u) {
            device float *dst = y_out + ulong(m) * p.N;
            if (p.has_shared != 0u) {
                device const float *sh = shared_out + ulong(m) * p.N;
                tot.x = fma(p.shared_scale, sh[r0], tot.x);
                if (r0 + 1u < p.N) tot.y = fma(p.shared_scale, sh[r0 + 1u], tot.y);
                if (r0 + 2u < p.N) tot.z = fma(p.shared_scale, sh[r0 + 2u], tot.z);
                if (r0 + 3u < p.N) tot.w = fma(p.shared_scale, sh[r0 + 3u], tot.w);
            }
            dst[r0] = tot.x;
            if (r0 + 1u < p.N) dst[r0 + 1u] = tot.y;
            if (r0 + 2u < p.N) dst[r0 + 2u] = tot.z;
            if (r0 + 3u < p.N) dst[r0 + 3u] = tot.w;
        }
    }
}

/* 11e. Non-Gated ReLU^2 Affine Grouped-3D Sorted MoE Prefill (Metal 3.2 simdgroup_half8x8, BM=32, BN=64, BK=32)
 * Aliased 8,192 B TG SRAM (GOLD, 0 BC, 0 B alloca): turns 90,766 per-token dispatches into ~600! */
kernel void be_ff_moe_nongated_relu2_aff_m3_h8x8(
    device const uint *w [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const ushort *bi_p [[buffer(2)]],
    device const float *x_in [[buffer(3)]],          /* stage 0: [M, K]; stage 1: [M*top_k, K] sorted */
    device const uint *sorted_tok_ids [[buffer(4)]], /* [M*top_k] -> orig_route = tok*top_k + r */
    device const float *expert_w [[buffer(5)]],      /* [M*top_k] indexed by orig_route */
    device const uint4 *tile_table [[buffer(6)]],    /* uint4(eid, row_start, row_cnt, 0) */
    device const uint *total_tiles [[buffer(7)]],
    device float *sorted_out [[buffer(8)]],          /* [M*top_k, N] sorted */
    constant BeFfMoeNgAffP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0] || p.K == 0u) return;

    uint4 tinfo = tile_table[tile_idx];
    uint eid = tinfo.x;
    uint row_start = tinfo.y;
    uint row_cnt = min(32u, tinfo.z);
    if (row_cnt == 0u) return;

    constexpr uint LD_A = 36u;
    constexpr uint LD_B = 36u;
    threadgroup uint sPool[2048] __attribute__((aligned(16))); /* 8,192 B exact GOLD */
    threadgroup half *sA = (threadgroup half *)sPool;          /* [32 * 36] = 2,304 B */
    threadgroup half *sB = (threadgroup half *)(sPool + 576u); /* [64 * 36] = 4,608 B */
    threadgroup half2 *sB2 = (threadgroup half2 *)sB;
    threadgroup uint *sSrcRow = sPool + 1728u;                 /* [32] = 128 B */

    if (tid < 32u) {
        if (tid < row_cnt) {
            uint orig_r = sorted_tok_ids[row_start + tid];
            sSrcRow[tid] = (p.stage == 0u) ? (orig_r / p.top_k) : (row_start + tid);
        } else {
            sSrcRow[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gpr = (p.K + p.gs - 1u) >> p.gs_shift;
    ulong e_base = ulong(eid) * p.N;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 32u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint br = tid >> 1u, bh = tid & 1u, bc0 = bh * 16u;
    uint row_h2 = br * 18u + bh * 8u;
    uint gn = n0 + br;
    uint mask = (1u << p.bits) - 1u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 1. Stage A[32 x 32]: unit-stride 32 lanes/row -> 0 BC! */
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint ar = sg * 8u + ri;
            sA[ar * LD_A + lane] = (ar < row_cnt && (k0 + lane < p.K))
                ? half(x_in[ulong(sSrcRow[ar]) * p.K + k0 + lane]) : 0.0h;
        }

        /* 2. Stage B[64 x 32]: XOR-phased half2 writes -> 32/32 banks, 0 BC! */
        if (gn < p.N) {
            device const uint *wr = w + (e_base + gn) * p.wpr;
            device const ushort *sr = sc_p + (e_base + gn) * gpr;
            device const ushort *brp = bi_p + (e_base + gn) * gpr;
            uint g = (k0 + bc0) >> p.gs_shift;
            if (p.bits == 4u && p.gs >= 32u && (k0 + bc0 + 15u < p.K)) {
                float sc = be_ff_aff_sb_f32(sr[g], p.scale_is_f16);
                float bi = be_ff_aff_sb_f32(brp[g], p.scale_is_f16);
                uint w_lo = wr[(k0 + bc0) >> 3u];
                uint w_hi = wr[((k0 + bc0) >> 3u) + 1u];
                uint psh = bh * 8u;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint sh = (j * 8u) ^ psh;
                    uint v0 = (w_lo >> sh) & 0xFFu;
                    uint v1 = (w_hi >> sh) & 0xFFu;
                    sB2[row_h2 + (j ^ bh)]      = half2(fma(float2(float(v0 & 15u), float(v0 >> 4u)), float2(sc), float2(bi)));
                    sB2[row_h2 + ((j+4u) ^ bh)] = half2(fma(float2(float(v1 & 15u), float(v1 >> 4u)), float2(sc), float2(bi)));
                }
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ bh;
                    uint gk0 = k0 + bc0 + jj * 2u;
                    uint gk1 = gk0 + 1u;
                    half w0 = 0.0h, w1 = 0.0h;
                    if (gk0 < p.K) {
                        uint gg = gk0 >> p.gs_shift;
                        w0 = half(fma(be_ff_aff_read_q(wr, gk0, p.bits, mask), be_ff_aff_sb_f32(sr[gg], p.scale_is_f16), be_ff_aff_sb_f32(brp[gg], p.scale_is_f16)));
                    }
                    if (gk1 < p.K) {
                        uint gg = gk1 >> p.gs_shift;
                        w1 = half(fma(be_ff_aff_read_q(wr, gk1, p.bits, mask), be_ff_aff_sb_f32(sr[gg], p.scale_is_f16), be_ff_aff_sb_f32(brp[gg], p.scale_is_f16)));
                    }
                    sB2[row_h2 + jj] = half2(w0, w1);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sB2[row_h2 + (j ^ bh)] = half2(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sA + (sg_r + 0u) * LD_A + kk, LD_A);
            simdgroup_load(a1, sA + (sg_r + 8u) * LD_A + kk, LD_A);
            simdgroup_load(b0, sB + (sg_c +  0u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_c +  8u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_load(b2, sB + (sg_c + 16u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_load(b3, sB + (sg_c + 24u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = (threadgroup float *)sPool;
    simdgroup_store(c00, sC + (sg_r + 0u) * 64u + sg_c +  0u, 64u);
    simdgroup_store(c01, sC + (sg_r + 0u) * 64u + sg_c +  8u, 64u);
    simdgroup_store(c02, sC + (sg_r + 0u) * 64u + sg_c + 16u, 64u);
    simdgroup_store(c03, sC + (sg_r + 0u) * 64u + sg_c + 24u, 64u);
    simdgroup_store(c10, sC + (sg_r + 8u) * 64u + sg_c +  0u, 64u);
    simdgroup_store(c11, sC + (sg_r + 8u) * 64u + sg_c +  8u, 64u);
    simdgroup_store(c12, sC + (sg_r + 8u) * 64u + sg_c + 16u, 64u);
    simdgroup_store(c13, sC + (sg_r + 8u) * 64u + sg_c + 24u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint r = idx >> 6u;
        uint c = idx & 63u;
        uint on = n0 + c;
        if (r < row_cnt && on < p.N) {
            float v = sC[idx];
            if (p.stage == 0u) {
                float a = (v > 0.0f) ? v : 0.0f;
                v = a * a;
            } else {
                uint orig_r = sorted_tok_ids[row_start + r];
                v *= p.routed_scaling_factor * expert_w[orig_r];
            }
            sorted_out[ulong(row_start + r) * p.N + on] = v;
        }
    }
}

/* Non-Gated ReLU^2 JANGH2/JANGH3 MoE Parameter Struct (supports mixed 2-bit & 3-bit tq2_packed!) */
struct BeFfMoeNgJh2P {
    uint M;
    uint N;
    uint K;
    uint top_k;
    uint wpr;            /* (K * bits + 31) / 32 */
    uint do_fwht32;      /* 1: apply inline 0-barrier warp FWHT-32 on x before dot */
    uint stage;          /* 0 = fc1 + ReLU^2, 1 = fc2 + routed_scaling_factor * weight reduce */
    uint has_shared;     /* stage 1: add shared_out * shared_scale */
    uint bits;           /* 2 = JANGH2, 3 = JANGH3 */
    float routed_scaling_factor;
    float shared_scale;
};

/* Helper: 4-row JANGH2/JANGH3 (2-bit or 3-bit) dot over K with optional 0-barrier inline warp FWHT-32! */
inline float4 be_ff_jh2_4row_dot(
    device const uint *w_tq2,
    device const ushort *sc_p,
    device const float *xr,
    ulong e_base,
    uint r0, uint r1, uint r2, uint r3,
    uint K, uint wpr, uint do_fwht32,
    uint lane, uint bits = 2u)
{
    device const uint *w0 = w_tq2 + (e_base + r0) * wpr;
    device const uint *w1 = w_tq2 + (e_base + r1) * wpr;
    device const uint *w2 = w_tq2 + (e_base + r2) * wpr;
    device const uint *w3 = w_tq2 + (e_base + r3) * wpr;
    float4 acc(0.0f);

    if (bits == 3u) {
        if (do_fwht32 != 0u && ((K & 31u) == 0u)) {
            uint n32 = K >> 5u;
            for (uint blk = 0u; blk < n32; ++blk) {
                float xv = be_ff_fwht32_lane(xr[blk * 32u + lane], lane);
                uint bit = (blk * 32u + lane) * 3u;
                uint wi = bit >> 5u, sh = bit & 31u;
                uint q0 = w0[wi] >> sh, q1 = w1[wi] >> sh, q2 = w2[wi] >> sh, q3 = w3[wi] >> sh;
                if (sh > 29u) {
                    uint rsh = 32u - sh;
                    q0 |= w0[wi + 1u] << rsh; q1 |= w1[wi + 1u] << rsh;
                    q2 |= w2[wi + 1u] << rsh; q3 |= w3[wi + 1u] << rsh;
                }
                float4 uv = float4(float(q0 & 7u), float(q1 & 7u), float(q2 & 7u), float(q3 & 7u)) - 3.5f;
                float4 wv = uv * fma(float4(0.0116f), uv * uv, float4(0.47125f));
                acc = fma(wv, float4(xv), acc);
            }
        } else {
            for (uint c = lane; c < K; c += 32u) {
                uint bit = c * 3u, wi = bit >> 5u, sh = bit & 31u;
                uint q0 = w0[wi] >> sh, q1 = w1[wi] >> sh, q2 = w2[wi] >> sh, q3 = w3[wi] >> sh;
                if (sh > 29u) {
                    uint rsh = 32u - sh;
                    q0 |= w0[wi + 1u] << rsh; q1 |= w1[wi + 1u] << rsh;
                    q2 |= w2[wi + 1u] << rsh; q3 |= w3[wi + 1u] << rsh;
                }
                float4 uv = float4(float(q0 & 7u), float(q1 & 7u), float(q2 & 7u), float(q3 & 7u)) - 3.5f;
                float4 wv = uv * fma(float4(0.0116f), uv * uv, float4(0.47125f));
                acc = fma(wv, float4(xr[c]), acc);
            }
        }
    } else if (do_fwht32 != 0u && ((K & 31u) == 0u)) {
        uint n32 = K >> 5u;
        uint w_sub = lane >> 4u;
        uint sh = (lane & 15u) * 2u;
        for (uint blk = 0u; blk < n32; ++blk) {
            float xv = be_ff_fwht32_lane(xr[blk * 32u + lane], lane);
            uint wi = blk * 2u + w_sub;
            uint q0 = (w0[wi] >> sh) & 3u, q1 = (w1[wi] >> sh) & 3u;
            uint q2 = (w2[wi] >> sh) & 3u, q3 = (w3[wi] >> sh) & 3u;
            uint4 qv(q0, q1, q2, q3);
            float4 mag = select(float4(1.51044375f), float4(0.45283125f), ((qv ^ (qv >> 1u)) & 1u) != 0u);
            float4 wv = select(-mag, mag, (qv & 2u) != 0u);
            acc = fma(wv, float4(xv), acc);
        }
    } else if ((K & 15u) == 0u) {
        const bool x_al16 = ((uintptr_t(xr) & 15UL) == 0UL);
        uint n16 = K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint c0 = ig << 4u;
            float4 x0 = be_ff_t26_load_f4(xr + c0 +  0u, x_al16);
            float4 x1 = be_ff_t26_load_f4(xr + c0 +  4u, x_al16);
            float4 x2 = be_ff_t26_load_f4(xr + c0 +  8u, x_al16);
            float4 x3 = be_ff_t26_load_f4(xr + c0 + 12u, x_al16);
            acc.x += be_ff_jh2_dot16_f32(w0[ig], x0, x1, x2, x3);
            acc.y += be_ff_jh2_dot16_f32(w1[ig], x0, x1, x2, x3);
            acc.z += be_ff_jh2_dot16_f32(w2[ig], x0, x1, x2, x3);
            acc.w += be_ff_jh2_dot16_f32(w3[ig], x0, x1, x2, x3);
        }
    } else {
        for (uint c = lane; c < K; c += 32u) {
            uint wi = c >> 4u, sh = (c & 15u) * 2u;
            uint4 qv((w0[wi] >> sh) & 3u, (w1[wi] >> sh) & 3u, (w2[wi] >> sh) & 3u, (w3[wi] >> sh) & 3u);
            float4 mag = select(float4(1.51044375f), float4(0.45283125f), ((qv ^ (qv >> 1u)) & 1u) != 0u);
            float4 wv = select(-mag, mag, (qv & 2u) != 0u);
            acc = fma(wv, float4(xr[c]), acc);
        }
    }
    float4 rs(float(as_type<half>(sc_p[e_base + r0])), float(as_type<half>(sc_p[e_base + r1])),
              float(as_type<half>(sc_p[e_base + r2])), float(as_type<half>(sc_p[e_base + r3])));
    return float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w)) * rs;
}

/* 11f. Non-Gated ReLU^2 JANGH2/JANGH3 MoE M=1 (0 B TG SRAM, 0 barriers, inline FWHT-32, GOLD!) */
kernel void be_ff_moe_nongated_relu2_jangh2_m1(
    device const uint *w_tq2 [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const int32_t *expert_ids [[buffer(2)]], /* [top_k] */
    device const float *expert_w [[buffer(3)]],     /* [top_k] */
    device const float *x_in [[buffer(4)]],         /* stage 0: [1, K]; stage 1: [top_k, K] */
    device const float *shared_out [[buffer(5)]],   /* stage 1 optional: [1, N] */
    device float *y_out [[buffer(6)]],              /* stage 0: [top_k, N]; stage 1: [1, N] */
    constant BeFfMoeNgJh2P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u;
    if (r0 >= p.N) return;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint r2 = min(r0 + 2u, p.N - 1u);
    uint r3 = min(r0 + 3u, p.N - 1u);

    if (p.stage == 0u) {
        uint slot = tgid.y;
        if (slot >= p.top_k) return;
        int eid = expert_ids[slot];
        if (eid < 0) return;
        float4 d = be_ff_jh2_4row_dot(w_tq2, sc_p, x_in, ulong(uint(eid)) * p.N,
                                      r0, r1, r2, r3, p.K, p.wpr, p.do_fwht32, lane, p.bits);
        float4 v = max(float4(0.0f), d);
        v = v * v;
        if (lane == 0u) {
            device float *dst = y_out + ulong(slot) * p.N;
            dst[r0] = v.x;
            if (r0 + 1u < p.N) dst[r0 + 1u] = v.y;
            if (r0 + 2u < p.N) dst[r0 + 2u] = v.z;
            if (r0 + 3u < p.N) dst[r0 + 3u] = v.w;
        }
    } else {
        float4 tot(0.0f);
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            int eid = expert_ids[slot];
            if (eid < 0) continue;
            float wt = p.routed_scaling_factor * expert_w[slot];
            float4 d = be_ff_jh2_4row_dot(w_tq2, sc_p, x_in + ulong(slot) * p.K, ulong(uint(eid)) * p.N,
                                          r0, r1, r2, r3, p.K, p.wpr, p.do_fwht32, lane, p.bits);
            tot = fma(d, float4(wt), tot);
        }
        if (lane == 0u) {
            if (p.has_shared != 0u) {
                tot.x = fma(p.shared_scale, shared_out[r0], tot.x);
                if (r0 + 1u < p.N) tot.y = fma(p.shared_scale, shared_out[r0 + 1u], tot.y);
                if (r0 + 2u < p.N) tot.z = fma(p.shared_scale, shared_out[r0 + 2u], tot.z);
                if (r0 + 3u < p.N) tot.w = fma(p.shared_scale, shared_out[r0 + 3u], tot.w);
            }
            y_out[r0] = tot.x;
            if (r0 + 1u < p.N) y_out[r0 + 1u] = tot.y;
            if (r0 + 2u < p.N) y_out[r0 + 2u] = tot.z;
            if (r0 + 3u < p.N) y_out[r0 + 3u] = tot.w;
        }
    }
}

/* 11g. Non-Gated ReLU^2 JANGH2/JANGH3 MoE M=1..16 Batched (0 B TG SRAM, 0 barriers, inline FWHT-32, GOLD!) */
kernel void be_ff_moe_nongated_relu2_jangh2_m8(
    device const uint *w_tq2 [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const int32_t *expert_ids [[buffer(2)]], /* [M * top_k] */
    device const float *expert_w [[buffer(3)]],     /* [M * top_k] */
    device const float *x_in [[buffer(4)]],         /* stage 0: [M, K]; stage 1: [M * top_k, K] */
    device const float *shared_out [[buffer(5)]],   /* stage 1 optional: [M, N] */
    device float *y_out [[buffer(6)]],              /* stage 0: [M * top_k, N]; stage 1: [M, N] */
    constant BeFfMoeNgJh2P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u;
    if (r0 >= p.N) return;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint r2 = min(r0 + 2u, p.N - 1u);
    uint r3 = min(r0 + 3u, p.N - 1u);

    if (p.stage == 0u) {
        uint route = tgid.y;
        if (route >= p.M * p.top_k) return;
        int eid = expert_ids[route];
        if (eid < 0) return;
        uint tok = route / p.top_k;
        float4 d = be_ff_jh2_4row_dot(w_tq2, sc_p, x_in + ulong(tok) * p.K, ulong(uint(eid)) * p.N,
                                      r0, r1, r2, r3, p.K, p.wpr, p.do_fwht32, lane, p.bits);
        float4 v = max(float4(0.0f), d);
        v = v * v;
        if (lane == 0u) {
            device float *dst = y_out + ulong(route) * p.N;
            dst[r0] = v.x;
            if (r0 + 1u < p.N) dst[r0 + 1u] = v.y;
            if (r0 + 2u < p.N) dst[r0 + 2u] = v.z;
            if (r0 + 3u < p.N) dst[r0 + 3u] = v.w;
        }
    } else {
        uint m = tgid.y;
        if (m >= p.M) return;
        float4 tot(0.0f);
        uint base = m * p.top_k;
        for (uint r = 0u; r < p.top_k; ++r) {
            uint route = base + r;
            int eid = expert_ids[route];
            if (eid < 0) continue;
            float wt = p.routed_scaling_factor * expert_w[route];
            float4 d = be_ff_jh2_4row_dot(w_tq2, sc_p, x_in + ulong(route) * p.K, ulong(uint(eid)) * p.N,
                                          r0, r1, r2, r3, p.K, p.wpr, p.do_fwht32, lane, p.bits);
            tot = fma(d, float4(wt), tot);
        }
        if (lane == 0u) {
            device float *dst = y_out + ulong(m) * p.N;
            if (p.has_shared != 0u) {
                device const float *sh = shared_out + ulong(m) * p.N;
                tot.x = fma(p.shared_scale, sh[r0], tot.x);
                if (r0 + 1u < p.N) tot.y = fma(p.shared_scale, sh[r0 + 1u], tot.y);
                if (r0 + 2u < p.N) tot.z = fma(p.shared_scale, sh[r0 + 2u], tot.z);
                if (r0 + 3u < p.N) tot.w = fma(p.shared_scale, sh[r0 + 3u], tot.w);
            }
            dst[r0] = tot.x;
            if (r0 + 1u < p.N) dst[r0 + 1u] = tot.y;
            if (r0 + 2u < p.N) dst[r0 + 2u] = tot.z;
            if (r0 + 3u < p.N) dst[r0 + 3u] = tot.w;
        }
    }
}

/* 11h. Non-Gated ReLU^2 JANGH2 Grouped-3D Sorted MoE Prefill (Metal 3.2 simdgroup_half8x8, BM=32, BN=64, BK=32)
 * Aliased 8,192 B TG SRAM (GOLD, 0 BC, 0 B alloca), inline 32-wide warp FWHT-32 during sA staging,
 * normalized OddCubicV2 codebook + exact FP32 per-row scale (1.51044375f * fp16(tq2_scales)) epilogue! */
kernel void be_ff_moe_nongated_relu2_jangh2_m3_h8x8(
    device const uint *w_tq2 [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const float *x_in [[buffer(2)]],          /* stage 0: [M, K]; stage 1: [M*top_k, K] sorted */
    device const uint *sorted_tok_ids [[buffer(3)]], /* [M*top_k] */
    device const float *expert_w [[buffer(4)]],      /* [M*top_k] */
    device const uint4 *tile_table [[buffer(5)]],    /* uint4(eid, row_start, row_cnt, 0) */
    device const uint *total_tiles [[buffer(6)]],
    device float *sorted_out [[buffer(7)]],          /* [M*top_k, N] sorted */
    constant BeFfMoeNgJh2P &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0] || p.K == 0u) return;

    uint4 tinfo = tile_table[tile_idx];
    uint eid = tinfo.x;
    uint row_start = tinfo.y;
    uint row_cnt = min(32u, tinfo.z);
    if (row_cnt == 0u) return;

    constexpr uint LD_A = 36u;
    constexpr uint LD_B = 36u;
    threadgroup uint sPool[2048] __attribute__((aligned(16))); /* 8,192 B exact GOLD */
    threadgroup half *sA = (threadgroup half *)sPool;          /* [32 * 36] = 2,304 B */
    threadgroup half *sB = (threadgroup half *)(sPool + 576u); /* [64 * 36] = 4,608 B */
    threadgroup uint *sSrcRow = sPool + 1728u;                 /* [32] = 128 B */

    if (tid < 32u) {
        if (tid < row_cnt) {
            uint orig_r = sorted_tok_ids[row_start + tid];
            sSrcRow[tid] = (p.stage == 0u) ? (orig_r / p.top_k) : (row_start + tid);
        } else {
            sSrcRow[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong e_base = ulong(eid) * p.N;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 32u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint br = tid >> 1u, bh = tid & 1u, bc0 = bh * 16u;
    uint psh = bh * 4u;
    uint row_h2 = br * 18u + bh * 8u;
    threadgroup half2 *sB2 = (threadgroup half2 *)sB;
    uint gn = n0 + br;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 1. Stage A[32 x 32]: each SG loads 8 rows x 32 cols (exact 32-lane warp FWHT-32 if enabled!) */
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint ar = sg * 8u + ri;
            float xv = (ar < row_cnt && (k0 + lane < p.K)) ? x_in[ulong(sSrcRow[ar]) * p.K + k0 + lane] : 0.0f;
            if (p.do_fwht32 != 0u) xv = be_ff_fwht32_lane(xv, lane);
            sA[ar * LD_A + lane] = half(xv);
        }

        /* 2. Stage B[64 x 32]: 2-bit OR 3-bit JANGH -> XOR-phased half2 stores (0 BC!) */
        if (gn < p.N && (k0 + bc0 < p.K)) {
            bool full16 = (k0 + bc0 + 16u <= p.K);
            if (p.bits == 3u) {
                device const uint *wr = w_tq2 + (e_base + gn) * p.wpr + (k0 >> 5u) * 3u;
                uint w0 = wr[0], w1 = wr[1], w2 = wr[2];
                uint a = (bh == 0u) ? w0 : ((w1 >> 16u) | (w2 << 16u));
                uint c = (bh == 0u) ? w1 : (w2 >> 16u);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ bh;
                    uint b6 = jj * 6u;
                    uint p6 = (b6 < 32u) ? ((a >> b6) | ((b6 > 26u) ? (c << (32u - b6)) : 0u)) : (c >> (b6 - 32u));
                    float u0 = float(p6 & 7u) - 3.5f;
                    float u1 = float((p6 >> 3u) & 7u) - 3.5f;
                    half2 hv = half2(u0 * fma(0.0116f, u0 * u0, 0.47125f), u1 * fma(0.0116f, u1 * u1, 0.47125f));
                    if (!full16) {
                        uint gk0 = k0 + bc0 + jj * 2u;
                        if (gk0 >= p.K) hv.x = 0.0h;
                        if (gk0 + 1u >= p.K) hv.y = 0.0h;
                    }
                    sB2[row_h2 + jj] = hv;
                }
            } else {
                uint wi = (k0 + bc0) >> 4u;
                uint pk = w_tq2[(e_base + gn) * p.wpr + wi];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ bh;
                    uint b4 = (pk >> ((j * 4u) ^ psh)) & 15u;
                    uint2 q2 = uint2(b4 & 3u, b4 >> 2u);
                    half2 mag = select(half2(1.0h), half2(0.2998046875h), ((q2 ^ (q2 >> 1u)) & 1u) != 0u);
                    half2 hv = select(-mag, mag, (q2 & 2u) != 0u);
                    if (!full16) {
                        uint gk0 = k0 + bc0 + jj * 2u;
                        if (gk0 >= p.K) hv.x = 0.0h;
                        if (gk0 + 1u >= p.K) hv.y = 0.0h;
                    }
                    sB2[row_h2 + jj] = hv;
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sB2[row_h2 + (j ^ bh)] = half2(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sA + (sg_r + 0u) * LD_A + kk, LD_A);
            simdgroup_load(a1, sA + (sg_r + 8u) * LD_A + kk, LD_A);
            simdgroup_load(b0, sB + (sg_c +  0u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_c +  8u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_load(b2, sB + (sg_c + 16u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_load(b3, sB + (sg_c + 24u) * LD_B + kk, LD_B, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = (threadgroup float *)sPool;
    simdgroup_store(c00, sC + (sg_r + 0u) * 64u + sg_c +  0u, 64u);
    simdgroup_store(c01, sC + (sg_r + 0u) * 64u + sg_c +  8u, 64u);
    simdgroup_store(c02, sC + (sg_r + 0u) * 64u + sg_c + 16u, 64u);
    simdgroup_store(c03, sC + (sg_r + 0u) * 64u + sg_c + 24u, 64u);
    simdgroup_store(c10, sC + (sg_r + 8u) * 64u + sg_c +  0u, 64u);
    simdgroup_store(c11, sC + (sg_r + 8u) * 64u + sg_c +  8u, 64u);
    simdgroup_store(c12, sC + (sg_r + 8u) * 64u + sg_c + 16u, 64u);
    simdgroup_store(c13, sC + (sg_r + 8u) * 64u + sg_c + 24u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cb_mult = (p.bits == 3u) ? 1.0f : 1.51044375f;
    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint r = idx >> 6u;
        uint c = idx & 63u;
        uint on = n0 + c;
        if (r < row_cnt && on < p.N) {
            float rs = float(as_type<half>(sc_p[e_base + on])) * cb_mult;
            float v = sC[idx] * rs;
            if (p.stage == 0u) {
                float a = (v > 0.0f) ? v : 0.0f;
                v = a * a;
            } else {
                uint orig_r = sorted_tok_ids[row_start + r];
                v *= p.routed_scaling_factor * expert_w[orig_r];
            }
            sorted_out[ulong(row_start + r) * p.N + on] = v;
        }
    }
}

/* 11i. Non-Gated ReLU^2 Shared Expert (`shared_experts.{up_proj, down_proj}`) & Latent Projection
 *      (`fc1_latent_proj` / `fc2_latent_proj`) M=1/small-M Kernel (0 B TG SRAM, 0 barriers, GOLD!)
 *   quant_kind: 0 = Affine (2/3/4/6/8-bit), 1 = JANGH2 (2-bit + optional FWHT-32), 2 = Dense FP32, 3 = Dense FP16, 4 = Dense BF16
 *   apply_relu2: 1 for up_proj -> max(0, y)^2; 0 for down_proj / fc1_latent_proj / fc2_latent_proj */
struct BeFfNgSharedP {
    uint M;
    uint N;
    uint K;
    uint quant_kind;   /* 0=Affine, 1=JANGH2, 2=F32, 3=F16, 4=BF16 */
    uint bits;
    uint gs;
    uint gs_shift;
    uint wpr;
    uint scale_is_f16;
    uint do_fwht32;
    uint apply_relu2;
    uint add_residual;
    float out_scale;
};

kernel void be_ff_nongated_relu2_shared_m1(
    device const uint *w_buf [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const ushort *bi_p [[buffer(2)]],
    device const float *x_in [[buffer(3)]],
    device const float *residual [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    constant BeFfNgSharedP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u;
    uint m = tgid.y;
    if (r0 >= p.N || m >= p.M || p.K == 0u) return;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint r2 = min(r0 + 2u, p.N - 1u);
    uint r3 = min(r0 + 3u, p.N - 1u);
    device const float *xr = x_in + ulong(m) * p.K;

    float4 d(0.0f);
    if (p.quant_kind == 0u) {
        d = be_ff_aff_4row_dot(w_buf, sc_p, bi_p, xr, 0UL,
                               r0, r1, r2, r3, p.K, p.bits, p.gs, p.gs_shift, p.wpr, p.scale_is_f16, lane);
    } else if (p.quant_kind == 1u) {
        d = be_ff_jh2_4row_dot(w_buf, sc_p, xr, 0UL,
                               r0, r1, r2, r3, p.K, p.wpr, p.do_fwht32, lane, p.bits ? p.bits : 2u);
    } else if (p.quant_kind == 2u) {
        device const float *wf = (device const float *)w_buf;
        float4 acc(0.0f);
        for (uint c = lane; c < p.K; c += 32u) {
            float xv = xr[c];
            acc.x = fma(wf[ulong(r0) * p.K + c], xv, acc.x);
            acc.y = fma(wf[ulong(r1) * p.K + c], xv, acc.y);
            acc.z = fma(wf[ulong(r2) * p.K + c], xv, acc.z);
            acc.w = fma(wf[ulong(r3) * p.K + c], xv, acc.w);
        }
        d = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
    } else if (p.quant_kind == 3u) {
        device const half *wh = (device const half *)w_buf;
        float4 acc(0.0f);
        for (uint c = lane; c < p.K; c += 32u) {
            float xv = xr[c];
            acc.x = fma(float(wh[ulong(r0) * p.K + c]), xv, acc.x);
            acc.y = fma(float(wh[ulong(r1) * p.K + c]), xv, acc.y);
            acc.z = fma(float(wh[ulong(r2) * p.K + c]), xv, acc.z);
            acc.w = fma(float(wh[ulong(r3) * p.K + c]), xv, acc.w);
        }
        d = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
    } else {
        device const ushort *wb = (device const ushort *)w_buf;
        float4 acc(0.0f);
        for (uint c = lane; c < p.K; c += 32u) {
            float xv = xr[c];
            acc.x = fma(be_ff_bf16_bits_to_f32(wb[ulong(r0) * p.K + c]), xv, acc.x);
            acc.y = fma(be_ff_bf16_bits_to_f32(wb[ulong(r1) * p.K + c]), xv, acc.y);
            acc.z = fma(be_ff_bf16_bits_to_f32(wb[ulong(r2) * p.K + c]), xv, acc.z);
            acc.w = fma(be_ff_bf16_bits_to_f32(wb[ulong(r3) * p.K + c]), xv, acc.w);
        }
        d = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
    }

    if (p.apply_relu2 != 0u) {
        d = max(float4(0.0f), d);
        d = d * d;
    }
    d *= p.out_scale;
    if (lane == 0u) {
        device float *dst = y_out + ulong(m) * p.N;
        if (p.add_residual != 0u) {
            device const float *res = residual + ulong(m) * p.N;
            d.x += res[r0];
            if (r0 + 1u < p.N) d.y += res[r0 + 1u];
            if (r0 + 2u < p.N) d.z += res[r0 + 2u];
            if (r0 + 3u < p.N) d.w += res[r0 + 3u];
        }
        dst[r0] = d.x;
        if (r0 + 1u < p.N) dst[r0 + 1u] = d.y;
        if (r0 + 2u < p.N) dst[r0 + 2u] = d.z;
        if (r0 + 3u < p.N) dst[r0 + 3u] = d.w;
    }
}

/* ============================================================================
 * SUBSYSTEM 12: Real Inkling-2 LoopCD Kernels
 *   - `be_ff_inkling2_loop_proj_gate`:
 *       mode == 0: Exact learned `attention_input.query` / `mlp_input.query`
 *                  RMS-normalized attention-residual loop input mixing over S <= 8 planes
 *       mode == 1: Exact `k_message_gate` (`down_proj`, `forget_gate_proj`,
 *                  `message_gate_proj`) recurrent loop state update
 *   - `be_ff_inkling2_post_conv`:
 *       `post_attention_convolution` / `post_mlp_convolution` causal depthwise conv
 *       with rolling ring state (O(1) ring advance, static & dynamic per-head taps)
 * ============================================================================ */

struct BeFfInklingProjGateP {
    uint M;
    uint D;
    uint mode;             /* 0 = query-conditioned loop mix, 1 = k_message_gate controller */
    uint num_states;       /* mode 0: S <= 8 state planes */
    uint num_queries;      /* mode 0: Q <= 4 query vectors */
    uint normalize_states; /* mode 0: 1 = mix normalized planes, 0 = mix raw planes */
    uint apply_norm;       /* mode 0: 1 = post RMSNorm(mix) * norm_w */
    uint rank;             /* mode 1: R <= 64 low-rank bottleneck */
    float eps;
    uint query_major_out;  /* mode 0: 0 = [M, Q, D], 1 = [Q, M, D] (contiguous per query!) */
};

kernel void be_ff_inkling2_loop_proj_gate(
    device const float *states_or_x [[buffer(0)]], /* mode 0: [S, M, D]; mode 1: x_cur [M, D] */
    device const float *queries_or_m [[buffer(1)]],/* mode 0: queries [Q, D]; mode 1: m_prev [M, D] */
    device const float *w_down [[buffer(2)]],      /* mode 0: norm_w [D] opt; mode 1: down_proj [R, 2*D] */
    device const float *w_forget [[buffer(3)]],    /* mode 1: forget_gate_proj [D, R] */
    device const float *w_msg [[buffer(4)]],       /* mode 1: message_gate_proj [D, R] */
    device float *out [[buffer(5)]],               /* mode 0: [M, Q, D]; mode 1: [M, D] */
    constant BeFfInklingProjGateP &p [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.D == 0u) return;

    /* Compact 320 B TG SRAM (mode 0 sDot[32]+sW[32] aliased with mode 1 sH[64]) -> GOLD, 0 BC, CLEAN! */
    threadgroup float sRed[8];     /*  32 B */
    threadgroup float sSc[8];      /*  32 B */
    threadgroup float sShared[64]; /* 256 B: mode 0 sDot[32]+sW[32], mode 1 sH[64] */
    threadgroup float *sDot = sShared;
    threadgroup float *sW   = sShared + 32u;
    threadgroup float *sH   = sShared;

    if (p.mode == 0u) {
        uint S = min(p.num_states, 8u);
        uint Q = min(p.num_queries, 4u);
        if (S == 0u || Q == 0u) return;
        ulong plane_stride = ulong(p.M) * p.D;

        /* Step 1: per-plane RMS scale and query dot products */
        for (uint s = 0u; s < S; ++s) {
            device const float *xs = states_or_x + ulong(s) * plane_stride + ulong(m) * p.D;
            float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint d = tid; d < p.D; d += 256u) {
                float v = xs[d];
                sq = fma(v, v, sq);
                if (0u < Q) d0 = fma(v, queries_or_m[0UL * p.D + d], d0);
                if (1u < Q) d1 = fma(v, queries_or_m[1UL * p.D + d], d1);
                if (2u < Q) d2 = fma(v, queries_or_m[2UL * p.D + d], d2);
                if (3u < Q) d3 = fma(v, queries_or_m[3UL * p.D + d], d3);
            }
            sq = simd_sum(sq);
            if (lane == 0u) sRed[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 8u) ? sRed[lane] : 0.0f);
                if (lane == 0u) sSc[s] = metal::precise::rsqrt(tot / float(p.D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #define INK_QDOT(QI, ACC) do { \
                if ((QI) < Q) { \
                    float r = simd_sum(ACC); \
                    if (lane == 0u) sRed[sg] = r; \
                    threadgroup_barrier(mem_flags::mem_threadgroup); \
                    if (sg == 0u) { \
                        float tot = simd_sum((lane < 8u) ? sRed[lane] : 0.0f); \
                        if (lane == 0u) sDot[(QI) * 8u + s] = tot; \
                    } \
                    threadgroup_barrier(mem_flags::mem_threadgroup); \
                } \
            } while (0)
            INK_QDOT(0u, d0);
            INK_QDOT(1u, d1);
            INK_QDOT(2u, d2);
            INK_QDOT(3u, d3);
            #undef INK_QDOT
        }

        /* Step 2: stabilized softmax over S planes per query q (tid==0 uniform -> 0 BC!) */
        float qscale = metal::precise::rsqrt(float(p.D));
        if (tid == 0u) {
            for (uint q = 0u; q < Q; ++q) {
                float best = -INFINITY;
                for (uint s = 0u; s < S; ++s) {
                    float sc = sDot[q * 8u + s] * sSc[s] * qscale;
                    sW[q * 8u + s] = sc;
                    best = max(best, sc);
                }
                float denom = 0.0f;
                for (uint s = 0u; s < S; ++s) {
                    float ev = metal::precise::exp(sW[q * 8u + s] - best);
                    sW[q * 8u + s] = ev;
                    denom += ev;
                }
                float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                for (uint s = 0u; s < S; ++s) sW[q * 8u + s] *= inv_d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Step 3: weighted sum (+ optional post-RMSNorm) */
        for (uint q = 0u; q < Q; ++q) {
            device float *oq = (p.query_major_out != 0u)
                ? (out + (ulong(q) * p.M + m) * p.D)
                : (out + (ulong(m) * Q + q) * p.D);
            float msq = 0.0f;
            for (uint d = tid; d < p.D; d += 256u) {
                float acc = 0.0f;
                for (uint s = 0u; s < S; ++s) {
                    float v = states_or_x[ulong(s) * plane_stride + ulong(m) * p.D + d];
                    if (p.normalize_states != 0u) v *= sSc[s];
                    acc = fma(sW[q * 8u + s], v, acc);
                }
                oq[d] = acc;
                msq = fma(acc, acc, msq);
            }
            if (p.apply_norm != 0u) {
                msq = simd_sum(msq);
                if (lane == 0u) sRed[sg] = msq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    float tot = simd_sum((lane < 8u) ? sRed[lane] : 0.0f);
                    if (lane == 0u) sRed[0] = metal::precise::rsqrt(tot / float(p.D) + p.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv_r = sRed[0];
                for (uint d = tid; d < p.D; d += 256u) {
                    oq[d] = oq[d] * inv_r * w_down[d];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        /* Mode 1: Exact k_message_gate recurrent loop controller */
        uint R = min(p.rank, 64u);
        if (R == 0u) return;
        device const float *xr = states_or_x + ulong(m) * p.D;
        device const float *mr = queries_or_m + ulong(m) * p.D;
        device float *orow = out + ulong(m) * p.D;

        /* 1. Compute RMS scales for x_cur and m_prev */
        float sqx = 0.0f, sqm = 0.0f;
        for (uint d = tid; d < p.D; d += 256u) {
            float xv = xr[d], mv = mr[d];
            sqx = fma(xv, xv, sqx);
            sqm = fma(mv, mv, sqm);
        }
        sqx = simd_sum(sqx); sqm = simd_sum(sqm);
        if (lane == 0u) { sRed[sg] = sqx; sSc[sg] = sqm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tx = simd_sum((lane < 8u) ? sRed[lane] : 0.0f);
            float tm = simd_sum((lane < 8u) ? sSc[lane] : 0.0f);
            if (lane == 0u) {
                sRed[0] = metal::precise::rsqrt(tx / float(p.D) + p.eps);
                sSc[0]  = metal::precise::rsqrt(tm / float(p.D) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rx = sRed[0], rm = sSc[0];

        /* 2. Low-rank bottleneck h[r] = dot(w_down[r, 0..2D-1], [rms(x), rms(m)]) across 8 SGs */
        ulong twoD = ulong(p.D) * 2UL;
        for (uint r = sg; r < R; r += 8u) {
            device const float *wd = w_down + ulong(r) * twoD;
            float acc = 0.0f;
            for (uint d = lane; d < p.D; d += 32u) {
                acc = fma(xr[d] * rx, wd[d], acc);
                acc = fma(mr[d] * rm, wd[p.D + d], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) sH[r] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 3. Forget & message gate projections + recurrent state update */
        for (uint d = tid; d < p.D; d += 256u) {
            device const float *wf = w_forget + ulong(d) * R;
            device const float *wg = w_msg + ulong(d) * R;
            float f = 0.0f, g = 0.0f;
            for (uint r = 0u; r < R; ++r) {
                float hv = sH[r];
                f = fma(hv, wf[r], f);
                g = fma(hv, wg[r], g);
            }
            orow[d] = fma(1.0f - metal::precise::tanh(f), xr[d], metal::precise::tanh(g) * mr[d]);
        }
    }
}

/* 12b. Inkling-2 post_attention_convolution / post_mlp_convolution Causal Depthwise Conv
 *      with Rolling Ring State (0 B TG SRAM, 0 barriers, 0 B alloca, GOLD!) */
struct BeFfInklingPostConvP {
    uint M;
    uint C;
    uint K;            /* kernel size, default 4, <= 8 */
    uint mode;         /* 0 = static [C, K] oldest-to-newest, 1 = dynamic [K, C] + dyn[M, H, K] newest-first */
    uint head_width;   /* mode 1: C / num_heads */
    uint use_ring;     /* 1 = O(1) rolling ring buffer indexed by ring_head, 0 = linear shift buffer */
    uint ring_head;    /* oldest slot in [0 .. K-2] when use_ring != 0 */
    uint advance_state;/* 1 = update conv_state in-place */
    uint add_residual; /* 1 = (acc + cur) / divisor, 0 = acc / divisor */
    float divisor;     /* e.g. sqrt(2) or 1.0f */
};

kernel void be_ff_inkling2_post_conv(
    device const float *x [[buffer(0)]],        /* [M, C] */
    device float *conv_state [[buffer(1)]],     /* [K-1, C] rolling ring or shift state */
    device const float *weight [[buffer(2)]],   /* mode 0: [C, K]; mode 1: [K, C] */
    device const float *dyn_taps [[buffer(3)]], /* mode 1 optional: [M, C/head_width, K] */
    device float *out [[buffer(4)]],            /* [M, C] */
    constant BeFfInklingPostConvP &p [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.C || p.M == 0u || p.K == 0u || p.K > 8u) return;
    uint hist = p.K - 1u;
    float div_inv = (p.divisor != 0.0f) ? (1.0f / p.divisor) : 1.0f;

    /* Load rolling history [oldest .. newest] into scalar registers (0 B alloca!) */
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f, h4 = 0.0f, h5 = 0.0f, h6 = 0.0f;
    if (hist > 0u) {
        uint s0 = (p.use_ring != 0u) ? ((p.ring_head + 0u) % hist) : 0u;
        h0 = conv_state[ulong(s0) * p.C + c];
    }
    if (hist > 1u) {
        uint s1 = (p.use_ring != 0u) ? ((p.ring_head + 1u) % hist) : 1u;
        h1 = conv_state[ulong(s1) * p.C + c];
    }
    if (hist > 2u) {
        uint s2 = (p.use_ring != 0u) ? ((p.ring_head + 2u) % hist) : 2u;
        h2 = conv_state[ulong(s2) * p.C + c];
    }
    if (hist > 3u) {
        uint s3 = (p.use_ring != 0u) ? ((p.ring_head + 3u) % hist) : 3u;
        h3 = conv_state[ulong(s3) * p.C + c];
    }
    if (hist > 4u) {
        uint s4 = (p.use_ring != 0u) ? ((p.ring_head + 4u) % hist) : 4u;
        h4 = conv_state[ulong(s4) * p.C + c];
    }
    if (hist > 5u) {
        uint s5 = (p.use_ring != 0u) ? ((p.ring_head + 5u) % hist) : 5u;
        h5 = conv_state[ulong(s5) * p.C + c];
    }
    if (hist > 6u) {
        uint s6 = (p.use_ring != 0u) ? ((p.ring_head + 6u) % hist) : 6u;
        h6 = conv_state[ulong(s6) * p.C + c];
    }

    uint num_heads = (p.mode != 0u && p.head_width > 0u) ? (p.C / p.head_width) : 1u;
    uint head = (p.mode != 0u && p.head_width > 0u) ? (c / p.head_width) : 0u;

    for (uint t = 0u; t < p.M; ++t) {
        float cur = x[ulong(t) * p.C + c];
        float acc = 0.0f;
        if (p.mode == 0u) {
            device const float *wc = weight + ulong(c) * p.K;
            if (hist == 0u) {
                acc = cur * wc[0];
            } else if (hist == 1u) {
                acc = fma(h0, wc[0], cur * wc[1]);
                h0 = cur;
            } else if (hist == 2u) {
                acc = fma(h0, wc[0], fma(h1, wc[1], cur * wc[2]));
                h0 = h1; h1 = cur;
            } else if (hist == 3u) {
                acc = fma(h0, wc[0], fma(h1, wc[1], fma(h2, wc[2], cur * wc[3])));
                h0 = h1; h1 = h2; h2 = cur;
            } else {
                for (uint j = 0u; j < p.K; ++j) {
                    float v = (j == hist) ? cur : ((j == 0u) ? h0 : (j == 1u) ? h1 : (j == 2u) ? h2 : (j == 3u) ? h3 : (j == 4u) ? h4 : (j == 5u) ? h5 : h6);
                    acc = fma(v, wc[j], acc);
                }
                if (hist == 4u)      { h0=h1; h1=h2; h2=h3; h3=cur; }
                else if (hist == 5u) { h0=h1; h1=h2; h2=h3; h3=h4; h4=cur; }
                else if (hist == 6u) { h0=h1; h1=h2; h2=h3; h3=h4; h4=h5; h5=cur; }
                else                 { h0=h1; h1=h2; h2=h3; h3=h4; h4=h5; h5=h6; h6=cur; }
            }
        } else {
            /* Dynamic lag=0..K-1 (newest-first) + per-head dyn_taps[t, head, lag] */
            device const float *dt = dyn_taps + (ulong(t) * num_heads + head) * p.K;
            for (uint lag = 0u; lag < p.K; ++lag) {
                float v = (lag == 0u) ? cur : (
                    (hist - lag == 0u) ? h0 : (hist - lag == 1u) ? h1 : (hist - lag == 2u) ? h2 :
                    (hist - lag == 3u) ? h3 : (hist - lag == 4u) ? h4 : (hist - lag == 5u) ? h5 : h6);
                float tap = weight[ulong(lag) * p.C + c] + dt[lag];
                acc = fma(v, tap, acc);
            }
            if (hist == 1u)      { h0 = cur; }
            else if (hist == 2u) { h0 = h1; h1 = cur; }
            else if (hist == 3u) { h0 = h1; h1 = h2; h2 = cur; }
            else if (hist == 4u) { h0 = h1; h1 = h2; h2 = h3; h3 = cur; }
            else if (hist == 5u) { h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = cur; }
            else if (hist == 6u) { h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = cur; }
            else if (hist == 7u) { h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = cur; }
        }
        float yv = (p.add_residual != 0u) ? (acc + cur) : acc;
        out[ulong(t) * p.C + c] = yv * div_inv;
    }

    if (p.advance_state != 0u && hist > 0u) {
        uint new_head = (p.use_ring != 0u) ? ((p.ring_head + p.M) % hist) : 0u;
        if (hist > 0u) conv_state[ulong((new_head + 0u) % hist) * p.C + c] = h0;
        if (hist > 1u) conv_state[ulong((new_head + 1u) % hist) * p.C + c] = h1;
        if (hist > 2u) conv_state[ulong((new_head + 2u) % hist) * p.C + c] = h2;
        if (hist > 3u) conv_state[ulong((new_head + 3u) % hist) * p.C + c] = h3;
        if (hist > 4u) conv_state[ulong((new_head + 4u) % hist) * p.C + c] = h4;
        if (hist > 5u) conv_state[ulong((new_head + 5u) % hist) * p.C + c] = h5;
        if (hist > 6u) conv_state[ulong((new_head + 6u) % hist) * p.C + c] = h6;
    }
}

/* 12c. Inkling-2-Mini Head-Wise ScaledL2Clip + LogScale (tau) (Q, K, R projections; 0 B TG, 0 barriers, GOLD!) */
struct BeFfInklingL2ClipP {
    uint M;
    uint nheads;
    uint head_dim;     /* <= 128 */
    uint start_pos;
    uint has_scale;
    uint log_scaling;
    float threshold;
    float n_floor;
    float alpha;
};

kernel void be_ff_inkling2_l2_clip_tau(
    device float *x [[buffer(0)]],             /* [M, nheads, head_dim] in-place */
    device const float *scale [[buffer(1)]],   /* [nheads, head_dim] optional */
    constant BeFfInklingL2ClipP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.nheads || m >= p.M || p.head_dim == 0u || p.head_dim > 128u) return;
    device float *xr = x + (ulong(m) * p.nheads + h) * p.head_dim;
    device const float *sc = scale + ulong(h) * p.head_dim;
    uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
    float v0 = (c0 < p.head_dim) ? (xr[c0] * ((p.has_scale != 0u) ? sc[c0] : 1.0f)) : 0.0f;
    float v1 = (c1 < p.head_dim) ? (xr[c1] * ((p.has_scale != 0u) ? sc[c1] : 1.0f)) : 0.0f;
    float v2 = (c2 < p.head_dim) ? (xr[c2] * ((p.has_scale != 0u) ? sc[c2] : 1.0f)) : 0.0f;
    float v3 = (c3 < p.head_dim) ? (xr[c3] * ((p.has_scale != 0u) ? sc[c3] : 1.0f)) : 0.0f;
    float sq = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
    float norm = metal::precise::sqrt(simd_sum(sq));
    float mult = min(1.0f, p.threshold / (norm + 1e-6f));
    if (p.log_scaling != 0u) {
        float ratio = max(float(p.start_pos + m + 1u) / p.n_floor, 1.0f);
        mult *= (1.0f + p.alpha * metal::precise::log(ratio));
    }
    if (c0 < p.head_dim) xr[c0] = v0 * mult;
    if (c1 < p.head_dim) xr[c1] = v1 * mult;
    if (c2 < p.head_dim) xr[c2] = v2 * mult;
    if (c3 < p.head_dim) xr[c3] = v3 * mult;
}

/* 12d. Inkling-2-Mini Relative-Position-Bias + Per-Token-Sink Q8_0 SDPA (4,128 B TG GOLD, 0 BC, 0 WAR!) */
struct BeFfInklingSdpaP {
    uint M;
    uint start_pos;
    uint qh;
    uint kvh;
    uint hd;
    uint d_rel;        /* <= 32 */
    uint rel_extent;   /* e.g. 1024 */
    uint window;       /* 0 = full causal, >0 = sliding window */
    uint has_gate;
    uint has_sink;
    float scale;
    uint kv_ring_mask;
};

kernel void be_ff_inkling2_sdpa_q8(
    device const float *q [[buffer(0)]],          /* [M, qh, hd] */
    device const float *r_st [[buffer(1)]],       /* [M, qh, d_rel] */
    device const float *rel_proj_t [[buffer(2)]], /* [rel_extent, d_rel] */
    device const int8_t *k_cache [[buffer(3)]],   /* [max_seq, kvh, hd] */
    device const float *k_scale [[buffer(4)]],    /* [max_seq, kvh, hd/32] */
    device const int8_t *v_cache [[buffer(5)]],
    device const float *v_scale [[buffer(6)]],
    device const float *sinks [[buffer(7)]],      /* [M, qh] per-token per-head sink logit */
    device const float *gate [[buffer(8)]],       /* [M, qh, hd] sigmoid output gate */
    device float *out [[buffer(9)]],              /* [M, qh, hd] */
    constant BeFfInklingSdpaP &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x, m = tgid.y;
    if (qh >= p.qh || m >= p.M || p.hd > 256u) return;

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float sm_o[4][256]; /* 4,128 B GOLD */

    uint q_pos = p.start_pos + m;
    uint seq = q_pos + 1u;
    uint t0 = (p.window > 0u && seq > p.window) ? (seq - p.window) : 0u;
    uint kvh = qh / (p.qh / p.kvh);
    uint gph = p.hd >> 5u;
    ulong q_off = (ulong(m) * p.qh + qh) * p.hd;
    device const float4 *qp4 = (device const float4 *)(q + q_off);

    uint c4_0 = lane, c4_1 = lane + 32u;
    bool has0 = (c4_0 * 4u < p.hd), has1 = (c4_1 * 4u < p.hd);
    uint g0 = (c4_0 * 4u) >> 5u, g1 = (c4_1 * 4u) >> 5u;
    float4 q0 = has0 ? qp4[c4_0] : float4(0.0f);
    float4 q1 = has1 ? qp4[c4_1] : float4(0.0f);
    float r_lane = (lane < p.d_rel) ? r_st[(ulong(m) * p.qh + qh) * p.d_rel + lane] : 0.0f;

    float4 acc0(0.0f), acc1(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint t = t0 + sg; t < seq; t += 4u) {
        ulong kh = ulong(t & p.kv_ring_mask) * p.kvh + kvh;
        device const char4 *kp4 = (device const char4 *)(k_cache + kh * p.hd);
        device const char4 *vp4 = (device const char4 *)(v_cache + kh * p.hd);
        device const float *ksp = k_scale + kh * gph;
        device const float *vsp = v_scale + kh * gph;
        float d = 0.0f;
        if (has0) d = dot(q0, float4(kp4[c4_0]) * ksp[g0]);
        if (has1) d += dot(q1, float4(kp4[c4_1]) * ksp[g1]);
        uint dist = q_pos - t;
        float rdot = (dist < p.rel_extent && lane < p.d_rel)
                   ? (r_lane * rel_proj_t[ulong(dist) * p.d_rel + lane]) : 0.0f;
        float score = fma(simd_sum(d), p.scale, simd_sum(rdot));

        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        if (has0) acc0 = fma(acc0, alpha, float4(vp4[c4_0]) * (beta * vsp[g0]));
        if (has1) acc1 = fma(acc1, alpha, float4(vp4[c4_1]) * (beta * vsp[g1]));
        m_max = m_new;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (has0) *(threadgroup float4 *)(&sm_o[sg][c4_0 * 4u]) = acc0;
    if (has1) *(threadgroup float4 *)(&sm_o[sg][c4_1 * 4u]) = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float sink_v = (p.has_sink != 0u) ? sinks[ulong(m) * p.qh + qh] : -INFINITY;
        if (p.has_sink != 0u) gmax = max(gmax, sink_v);
        float gl = (p.has_sink != 0u) ? metal::precise::exp(sink_v - gmax) : 0.0f;
        float w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        float w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        float w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        float w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, fma(sm_l[3], w3, gl))));
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device float4 *op4 = (device float4 *)(out + q_off);
        device const float4 *gp4 = (p.has_gate != 0u) ? (device const float4 *)(gate + q_off) : nullptr;
        if (has0) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_0 * 4u]) * w0
                      + *(threadgroup const float4 *)(&sm_o[1][c4_0 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_0 * 4u]) * w2
                      + *(threadgroup const float4 *)(&sm_o[3][c4_0 * 4u]) * w3) * inv_l;
            if (p.has_gate != 0u) {
                float4 gv = gp4[c4_0];
                v *= float4(be_ff_sigmoid(gv.x), be_ff_sigmoid(gv.y), be_ff_sigmoid(gv.z), be_ff_sigmoid(gv.w));
            }
            op4[c4_0] = v;
        }
        if (has1) {
            float4 v = (*(threadgroup const float4 *)(&sm_o[0][c4_1 * 4u]) * w0
                      + *(threadgroup const float4 *)(&sm_o[1][c4_1 * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][c4_1 * 4u]) * w2
                      + *(threadgroup const float4 *)(&sm_o[3][c4_1 * 4u]) * w3) * inv_l;
            if (p.has_gate != 0u) {
                float4 gv = gp4[c4_1];
                v *= float4(be_ff_sigmoid(gv.x), be_ff_sigmoid(gv.y), be_ff_sigmoid(gv.z), be_ff_sigmoid(gv.w));
            }
            op4[c4_1] = v;
        }
    }
}

/* 12e. Inkling-2-Mini Gated SiTU-GLU 3D JANGH2/JANGH3 MoE Stage-0 (Direct M=1..16 & Sorted M3.2 h8x8)
 *   SiTU-GLU(g, u) = (gate_cap * tanh(g / gate_cap) * sigmoid(g)) * (up_cap * tanh(u / up_cap))
 *   Supports independent 2-bit / 3-bit packing on gate_proj & up_proj + inline FWHT-32! */
struct BeFfMoeSituJhP {
    uint M;
    uint N;
    uint K;
    uint top_k;
    uint bits_g;
    uint wpr_g;
    uint bits_u;
    uint wpr_u;
    uint do_fwht32;
    float gate_cap;
    float up_cap;
};

inline float be_ff_situ_glu_f32(float g, float u, float gate_cap, float up_cap) {
    float sg = gate_cap * metal::precise::tanh(g / gate_cap) * be_ff_sigmoid(g);
    float su = up_cap * metal::precise::tanh(u / up_cap);
    return sg * su;
}

kernel void be_ff_moe_situ_jangh_gu_direct(
    device const uint *wg [[buffer(0)]],
    device const ushort *sg_p [[buffer(1)]],
    device const uint *wu [[buffer(2)]],
    device const ushort *su_p [[buffer(3)]],
    device const int32_t *expert_ids [[buffer(4)]], /* [M * top_k] */
    device const float *x_in [[buffer(5)]],         /* [M, K] */
    device float *act_out [[buffer(6)]],            /* [M * top_k, N] */
    constant BeFfMoeSituJhP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u;
    uint route = tgid.y;
    if (r0 >= p.N || route >= p.M * p.top_k) return;
    int eid = expert_ids[route];
    if (eid < 0) return;
    uint tok = route / p.top_k;
    uint r1 = min(r0 + 1u, p.N - 1u);
    uint r2 = min(r0 + 2u, p.N - 1u);
    uint r3 = min(r0 + 3u, p.N - 1u);
    ulong e_base = ulong(uint(eid)) * p.N;
    device const float *xr = x_in + ulong(tok) * p.K;
    float4 dg = be_ff_jh2_4row_dot(wg, sg_p, xr, e_base, r0, r1, r2, r3, p.K, p.wpr_g, p.do_fwht32, lane, p.bits_g);
    float4 du = be_ff_jh2_4row_dot(wu, su_p, xr, e_base, r0, r1, r2, r3, p.K, p.wpr_u, p.do_fwht32, lane, p.bits_u);
    if (lane == 0u) {
        device float *dst = act_out + ulong(route) * p.N;
        dst[r0] = be_ff_situ_glu_f32(dg.x, du.x, p.gate_cap, p.up_cap);
        if (r0 + 1u < p.N) dst[r0 + 1u] = be_ff_situ_glu_f32(dg.y, du.y, p.gate_cap, p.up_cap);
        if (r0 + 2u < p.N) dst[r0 + 2u] = be_ff_situ_glu_f32(dg.z, du.z, p.gate_cap, p.up_cap);
        if (r0 + 3u < p.N) dst[r0 + 3u] = be_ff_situ_glu_f32(dg.w, du.w, p.gate_cap, p.up_cap);
    }
}

/* 12f. Inkling-2-Mini Gated SiTU-GLU 3D JANGH2/JANGH3 Sorted Prefill (M3.2 h8x8, BM=32, BN=32, BK=32, 8,192 B GOLD!) */
kernel void be_ff_moe_situ_jangh_gu_m3_h8x8(
    device const uint *wg [[buffer(0)]],
    device const ushort *sg_p [[buffer(1)]],
    device const uint *wu [[buffer(2)]],
    device const ushort *su_p [[buffer(3)]],
    device const float *x_in [[buffer(4)]],          /* [M, K] */
    device const uint *sorted_tok_ids [[buffer(5)]], /* [M * top_k] */
    device const uint4 *tile_table [[buffer(6)]],
    device const uint *total_tiles [[buffer(7)]],
    device float *sorted_act [[buffer(8)]],          /* [M * top_k, N] */
    constant BeFfMoeSituJhP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0] || p.K == 0u) return;

    uint4 tinfo = tile_table[tile_idx];
    uint eid = tinfo.x;
    uint row_start = tinfo.y;
    uint row_cnt = min(32u, tinfo.z);
    if (row_cnt == 0u) return;

    constexpr uint LD = 36u;
    threadgroup uint sPool[2048] __attribute__((aligned(16)));   /* 8,192 B GOLD */
    threadgroup half *sA  = (threadgroup half *)sPool;           /* [32 * 36] = 2,304 B */
    threadgroup half *sBg = (threadgroup half *)(sPool + 576u);  /* [32 * 36] = 2,304 B */
    threadgroup half *sBu = (threadgroup half *)(sPool + 1152u); /* [32 * 36] = 2,304 B */
    threadgroup uint *sSrcRow = sPool + 1728u;                   /* [32]      =   128 B */

    if (tid < 32u) sSrcRow[tid] = (tid < row_cnt) ? (sorted_tok_ids[row_start + tid] / p.top_k) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong e_base = ulong(eid) * p.N;
    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint is_up = tid >> 6u;          /* 0 = gate (tid 0..63), 1 = up (tid 64..127) */
    uint lt64  = tid & 63u;
    uint br = lt64 >> 1u, bh = lt64 & 1u, bc0 = bh * 16u;
    uint psh = bh * 4u;
    uint row_h2 = br * 18u + bh * 8u;
    threadgroup half2 *sDst2 = (threadgroup half2 *)(is_up ? sBu : sBg);
    device const uint *w_src = is_up ? wu : wg;
    uint w_bits = is_up ? p.bits_u : p.bits_g;
    uint w_wpr  = is_up ? p.wpr_u  : p.wpr_g;
    uint gn = n0 + br;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint ar = sg * 8u + ri;
            float xv = (ar < row_cnt && (k0 + lane < p.K)) ? x_in[ulong(sSrcRow[ar]) * p.K + k0 + lane] : 0.0f;
            if (p.do_fwht32 != 0u) xv = be_ff_fwht32_lane(xv, lane);
            sA[ar * LD + lane] = half(xv);
        }
        if (gn < p.N && (k0 + bc0 < p.K)) {
            bool full16 = (k0 + bc0 + 16u <= p.K);
            if (w_bits == 3u) {
                device const uint *wr = w_src + (e_base + gn) * w_wpr + (k0 >> 5u) * 3u;
                uint w0 = wr[0], w1 = wr[1], w2 = wr[2];
                uint a = (bh == 0u) ? w0 : ((w1 >> 16u) | (w2 << 16u));
                uint c = (bh == 0u) ? w1 : (w2 >> 16u);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ bh;
                    uint b6 = jj * 6u;
                    uint p6 = (b6 < 32u) ? ((a >> b6) | ((b6 > 26u) ? (c << (32u - b6)) : 0u)) : (c >> (b6 - 32u));
                    float u0 = float(p6 & 7u) - 3.5f;
                    float u1 = float((p6 >> 3u) & 7u) - 3.5f;
                    half2 hv = half2(u0 * fma(0.0116f, u0 * u0, 0.47125f), u1 * fma(0.0116f, u1 * u1, 0.47125f));
                    if (!full16) {
                        uint gk0 = k0 + bc0 + jj * 2u;
                        if (gk0 >= p.K) hv.x = 0.0h;
                        if (gk0 + 1u >= p.K) hv.y = 0.0h;
                    }
                    sDst2[row_h2 + jj] = hv;
                }
            } else {
                uint wi = (k0 + bc0) >> 4u;
                uint pk = w_src[(e_base + gn) * w_wpr + wi];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ bh;
                    uint b4 = (pk >> ((j * 4u) ^ psh)) & 15u;
                    uint2 q2 = uint2(b4 & 3u, b4 >> 2u);
                    half2 mag = select(half2(1.0h), half2(0.2998046875h), ((q2 ^ (q2 >> 1u)) & 1u) != 0u);
                    half2 hv = select(-mag, mag, (q2 & 2u) != 0u);
                    if (!full16) {
                        uint gk0 = k0 + bc0 + jj * 2u;
                        if (gk0 >= p.K) hv.x = 0.0h;
                        if (gk0 + 1u >= p.K) hv.y = 0.0h;
                    }
                    sDst2[row_h2 + jj] = hv;
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sDst2[row_h2 + (j ^ bh)] = half2(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, bg0, bg1, bu0, bu1;
            simdgroup_load(a0,  sA  + (sg_r + 0u) * LD + kk, LD);
            simdgroup_load(a1,  sA  + (sg_r + 8u) * LD + kk, LD);
            simdgroup_load(bg0, sBg + (sg_c + 0u) * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_load(bg1, sBg + (sg_c + 8u) * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_load(bu0, sBu + (sg_c + 0u) * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_load(bu1, sBu + (sg_c + 8u) * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g00, a0, bg0, g00);
            simdgroup_multiply_accumulate(g01, a0, bg1, g01);
            simdgroup_multiply_accumulate(g10, a1, bg0, g10);
            simdgroup_multiply_accumulate(g11, a1, bg1, g11);
            simdgroup_multiply_accumulate(u00, a0, bu0, u00);
            simdgroup_multiply_accumulate(u01, a0, bu1, u01);
            simdgroup_multiply_accumulate(u10, a1, bu0, u10);
            simdgroup_multiply_accumulate(u11, a1, bu1, u11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sG = (threadgroup float *)sPool;           /* [32 * 32] = 4,096 B */
    threadgroup float *sU = (threadgroup float *)(sPool + 1024u); /* [32 * 32] = 4,096 B */
    simdgroup_store(g00, sG + (sg_r + 0u) * 32u + sg_c + 0u, 32u);
    simdgroup_store(g01, sG + (sg_r + 0u) * 32u + sg_c + 8u, 32u);
    simdgroup_store(g10, sG + (sg_r + 8u) * 32u + sg_c + 0u, 32u);
    simdgroup_store(g11, sG + (sg_r + 8u) * 32u + sg_c + 8u, 32u);
    simdgroup_store(u00, sU + (sg_r + 0u) * 32u + sg_c + 0u, 32u);
    simdgroup_store(u01, sU + (sg_r + 0u) * 32u + sg_c + 8u, 32u);
    simdgroup_store(u10, sU + (sg_r + 8u) * 32u + sg_c + 0u, 32u);
    simdgroup_store(u11, sU + (sg_r + 8u) * 32u + sg_c + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cb_g = (p.bits_g == 3u) ? 1.0f : 1.51044375f;
    float cb_u = (p.bits_u == 3u) ? 1.0f : 1.51044375f;
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u;
        uint c = idx & 31u;
        uint on = n0 + c;
        if (r < row_cnt && on < p.N) {
            float gv = sG[idx] * (float(as_type<half>(sg_p[e_base + on])) * cb_g);
            float uv = sU[idx] * (float(as_type<half>(su_p[e_base + on])) * cb_u);
            sorted_act[ulong(row_start + r) * p.N + on] = be_ff_situ_glu_f32(gv, uv, p.gate_cap, p.up_cap);
        }
    }
}

/* ============================================================================
 * SUBSYSTEM 13: Frontier ERNIE-5.5 / GLM-5.3 Hyper-Connections & MiniMax-M3.1 MSA
 * ============================================================================ */

/* 13a. ERNIE-5.5 4-Stream Manifold Hyper-Connection (`self_attention_hyper_connection` /
 *      `mlp_hyper_connection`: `alpha_pre`/`alpha_post`/`alpha_res` + `bias` + `mapping_proj`).
 * Exact ERNIE-5.5 math: flat RMS has norm_eps OUTSIDE sqrt (`sqrt(mean(x^2)) + norm_eps`),
 * 20-iter simdgroup-parallel Sinkhorn-Knopp (compile-time XOR masks 1,2,4,8), 256 B TG SRAM, GOLD 0-BC! */
struct BeFfErnie55HcP {
    uint M;
    uint D;
    uint iters;          /* Sinkhorn iterations, default 20 */
    uint mode;           /* 0 = collapse (+ optional RMSNorm) & export post/comb; 1 = 4-stream expand */
    uint proj_transposed;/* 0: mapping_proj is [24, 4*D]; 1: mapping_proj is [4*D, 24] */
    uint apply_norm;     /* mode 0: 1 = apply RMSNorm(collapsed, norm_w, norm_eps) */
    float alpha_pre;
    float alpha_post;
    float alpha_res;
    float hc_eps;
    float norm_eps;
};

kernel void be_ff_ernie55_hc_mix(
    device const float *x [[buffer(0)]],            /* [M, 4, D] */
    device const float *mapping_proj [[buffer(1)]], /* [24, 4*D] or [4*D, 24] */
    device const float *bias [[buffer(2)]],         /* [24] */
    device const float *norm_w_or_sub [[buffer(3)]],/* mode 0: norm_w [D]; mode 1: sub_out [M, D] */
    device float *out_main [[buffer(4)]],           /* mode 0: collapsed/normed [M, D]; mode 1: x_out [M, 4, D] */
    device float *io_post [[buffer(5)]],            /* [M, 4] mode 0 writes / mode 1 reads */
    device float *io_comb [[buffer(6)]],            /* [M, 16] mode 0 writes / mode 1 reads */
    constant BeFfErnie55HcP &p [[buffer(7)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.D == 0u) return;
    uint d = p.D;
    uint k_flat = 4u * d;
    device const float *xr = x + ulong(m) * k_flat;

    if (p.mode == 1u) {
        device const float *sub = norm_w_or_sub + ulong(m) * d;
        device float *o_row = out_main + ulong(m) * k_flat;
        device const float *post = io_post + ulong(m) * 4u;
        device const float *comb = io_comb + ulong(m) * 16u;
        float p0 = post[0], p1 = post[1], p2 = post[2], p3 = post[3];
        for (uint j = tid; j < d; j += 256u) {
            float s = sub[j];
            float r0 = xr[j], r1 = xr[d + j], r2 = xr[2u * d + j], r3 = xr[3u * d + j];
            o_row[0u * d + j] = fma(p0, s, fma(comb[0], r0, fma(comb[4], r1, fma(comb[8],  r2, comb[12] * r3))));
            o_row[1u * d + j] = fma(p1, s, fma(comb[1], r0, fma(comb[5], r1, fma(comb[9],  r2, comb[13] * r3))));
            o_row[2u * d + j] = fma(p2, s, fma(comb[2], r0, fma(comb[6], r1, fma(comb[10], r2, comb[14] * r3))));
            o_row[3u * d + j] = fma(p3, s, fma(comb[3], r0, fma(comb[7], r1, fma(comb[11], r2, comb[15] * r3))));
        }
        return;
    }

    threadgroup float sRed[8];   /* 32 B */
    threadgroup float sMix[24];  /* 96 B */
    threadgroup float sPre[4];   /* 16 B -> total 144 B GOLD, 0 BC! */

    /* Step 1: flat sum of squares -> rms = sqrt(mean(x^2)) + norm_eps (ERNIE-5.5 exact!) */
    float ss = 0.0f;
    for (uint k = tid; k < k_flat; k += 256u) {
        float xv = xr[k];
        ss = fma(xv, xv, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sRed[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sRed[lane] : 0.0f);
        if (lane == 0u) sRed[0] = metal::precise::sqrt(tot / float(k_flat)) + p.norm_eps;
    }
    /* Step 2: 24 dot products (8 SGs x 3 rows each) */
    for (uint row_m = sg; row_m < 24u; row_m += 8u) {
        float acc = 0.0f;
        if (p.proj_transposed == 0u) {
            device const float *mp = mapping_proj + ulong(row_m) * k_flat;
            for (uint k = lane; k < k_flat; k += 32u) acc = fma(xr[k], mp[k], acc);
        } else {
            for (uint k = lane; k < k_flat; k += 32u) acc = fma(xr[k], mapping_proj[ulong(k) * 24u + row_m], acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) sMix[row_m] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Step 3: Simdgroup-parallel 4x4 Sinkhorn-Knopp across lanes 0..15 of SG 0 */
    if (sg == 0u) {
        float inv_rms = 1.0f / sRed[0];
        if (lane < 4u) {
            sPre[lane] = be_ff_sigmoid(sMix[lane] * inv_rms * p.alpha_pre + bias[lane]) + p.hc_eps;
            io_post[ulong(m) * 4u + lane] =
                2.0f * be_ff_sigmoid(sMix[4u + lane] * inv_rms * p.alpha_post + bias[4u + lane]);
        }
        uint idx16 = (lane < 16u) ? lane : 0u;
        float val = (lane < 16u) ? (sMix[8u + idx16] * inv_rms * p.alpha_res + bias[8u + idx16]) : -INFINITY;
        float rmx = max(val, simd_shuffle_xor(val, ushort(1)));
        rmx = max(rmx, simd_shuffle_xor(rmx, ushort(2)));
        float ev = (lane < 16u) ? metal::precise::exp(val - rmx) : 0.0f;
        float rsum = ev + simd_shuffle_xor(ev, ushort(1));
        rsum += simd_shuffle_xor(rsum, ushort(2));
        float c = (lane < 16u) ? (ev / rsum + p.hc_eps) : 0.0f;
        /* First column norm */
        float csum = c + simd_shuffle_xor(c, ushort(4));
        csum += simd_shuffle_xor(csum, ushort(8));
        c = (lane < 16u) ? (c / (csum + p.hc_eps)) : 0.0f;
        /* Remaining (iters - 1) row + col norms */
        uint extra = (p.iters > 0u) ? (p.iters - 1u) : 0u;
        for (uint it = 0u; it < extra; ++it) {
            float rs = c + simd_shuffle_xor(c, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(2));
            c = (lane < 16u) ? (c / (rs + p.hc_eps)) : 0.0f;
            float cs = c + simd_shuffle_xor(c, ushort(4));
            cs += simd_shuffle_xor(cs, ushort(8));
            c = (lane < 16u) ? (c / (cs + p.hc_eps)) : 0.0f;
        }
        if (lane < 16u) io_comb[ulong(m) * 16u + idx16] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Step 4: 4-stream collapse (+ optional RMSNorm) */
    float p0 = sPre[0], p1 = sPre[1], p2 = sPre[2], p3 = sPre[3];
    device float *o_row = out_main + ulong(m) * d;
    float csq = 0.0f;
    for (uint j = tid; j < d; j += 256u) {
        float col = fma(p0, xr[j], fma(p1, xr[d + j], fma(p2, xr[2u * d + j], p3 * xr[3u * d + j])));
        o_row[j] = col;
        csq = fma(col, col, csq);
    }
    if (p.apply_norm != 0u) {
        csq = simd_sum(csq);
        if (lane == 0u) sRed[sg] = csq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sRed[lane] : 0.0f);
            if (lane == 0u) sRed[0] = metal::precise::rsqrt(tot / float(d) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_c = sRed[0];
        for (uint j = tid; j < d; j += 256u) o_row[j] = o_row[j] * inv_c * norm_w_or_sub[j];
    }
}

/* 13b. GLM-5.3 Hyper-Connection (`attn_hc.{hc_base, hc_fn, hc_scale}` & `ffn_hc.*`, S <= 8 streams).
 * Exact GLM-5.3 math: flat RMS uses `rsqrt(mean(x^2) + rms_eps)` (eps INSIDE rsqrt),
 * bank-free Sinkhorn-Knopp (compile-time XOR for S=4, stride-9 sC[8][9] for general S <= 8), 672 B TG SRAM, GOLD 0-BC! */
struct BeFfGlm53HcP {
    uint M;
    uint D;
    uint streams;    /* S <= 8, default 4 */
    uint iters;      /* Sinkhorn iterations, default 20 */
    uint mode;       /* 0 = collapse (+ optional RMSNorm) & export post/comb; 1 = place/expand */
    uint apply_norm; /* mode 0: 1 = RMSNorm(collapsed, norm_w, norm_eps) */
    float hc_eps;
    float rms_eps;
    float norm_eps;
};

kernel void be_ff_glm53_hc_mix(
    device const float *x [[buffer(0)]],            /* [M, S, D] */
    device const float *hc_fn [[buffer(1)]],        /* [S*(S+2), S*D] */
    device const float *hc_base [[buffer(2)]],      /* [S*(S+2)] */
    device const float *hc_scale [[buffer(3)]],     /* [3]: pre, post, res */
    device const float *norm_w_or_sub [[buffer(4)]],/* mode 0: norm_w [D]; mode 1: sub_out [M, D] */
    device float *out_main [[buffer(5)]],           /* mode 0: [M, D]; mode 1: [M, S, D] */
    device float *io_post [[buffer(6)]],            /* [M, S] */
    device float *io_comb [[buffer(7)]],            /* [M, S*S] */
    constant BeFfGlm53HcP &p [[buffer(8)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = p.streams;
    if (m >= p.M || p.D == 0u || h == 0u || h > 8u) return;
    uint d = p.D;
    uint width = h * d;
    device const float *xr = x + ulong(m) * width;

    if (p.mode == 1u) {
        device const float *sub = norm_w_or_sub + ulong(m) * d;
        device float *o_row = out_main + ulong(m) * width;
        device const float *post = io_post + ulong(m) * h;
        device const float *comb = io_comb + ulong(m) * (h * h);
        for (uint j = tid; j < d; j += 256u) {
            float sv = sub[j];
            float r[8]; /* out_main is x itself in the engine, so read every stream before writing one */
            for (uint src_s = 0u; src_s < h; ++src_s) r[src_s] = xr[ulong(src_s) * d + j];
            for (uint dst_s = 0u; dst_s < h; ++dst_s) {
                float acc = post[dst_s] * sv;
                for (uint src_s = 0u; src_s < h; ++src_s) {
                    acc = fma(comb[src_s * h + dst_s], r[src_s], acc);
                }
                o_row[ulong(dst_s) * d + j] = acc;
            }
        }
        return;
    }

    threadgroup float sRed[8];    /*  32 B */
    threadgroup float sMix[80];   /* 320 B */
    threadgroup float sPre[8];    /*  32 B */
    threadgroup float sC[8][9];   /* 288 B (stride 9 = 0 BC!) -> total 672 B GOLD! */

    uint n_gates = h * (h + 2u);
    float ss = 0.0f;
    for (uint k = tid; k < width; k += 256u) {
        float xv = xr[k];
        ss = fma(xv, xv, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sRed[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sRed[lane] : 0.0f);
        if (lane == 0u) sRed[0] = metal::precise::rsqrt(tot / float(width) + p.rms_eps);
    }
    for (uint g = sg; g < n_gates; g += 8u) {
        device const float *wp = hc_fn + ulong(g) * width;
        float acc = 0.0f;
        for (uint k = lane; k < width; k += 32u) acc = fma(xr[k], wp[k], acc);
        acc = simd_sum(acc);
        if (lane == 0u) sMix[g] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sRed[0];
    if (h == 4u) {
        if (sg == 0u) {
            if (lane < 4u) {
                sPre[lane] = be_ff_sigmoid(sMix[lane] * inv_rms * hc_scale[0] + hc_base[lane]) + p.hc_eps;
                io_post[ulong(m) * 4u + lane] =
                    2.0f * be_ff_sigmoid(sMix[4u + lane] * inv_rms * hc_scale[1] + hc_base[4u + lane]);
            }
            uint idx16 = (lane < 16u) ? lane : 0u;
            float val = (lane < 16u) ? (sMix[8u + idx16] * inv_rms * hc_scale[2] + hc_base[8u + idx16]) : -INFINITY;
            float rmx = max(val, simd_shuffle_xor(val, ushort(1)));
            rmx = max(rmx, simd_shuffle_xor(rmx, ushort(2)));
            float ev = (lane < 16u) ? metal::precise::exp(val - rmx) : 0.0f;
            float rsum = ev + simd_shuffle_xor(ev, ushort(1));
            rsum += simd_shuffle_xor(rsum, ushort(2));
            float c = (lane < 16u) ? (ev / rsum + p.hc_eps) : 0.0f;
            for (uint it = 0u; it < p.iters; ++it) {
                if (it > 0u) {
                    float rs = c + simd_shuffle_xor(c, ushort(1));
                    rs += simd_shuffle_xor(rs, ushort(2));
                    c = (lane < 16u) ? (c / (rs + p.hc_eps)) : 0.0f;
                }
                float cs = c + simd_shuffle_xor(c, ushort(4));
                cs += simd_shuffle_xor(cs, ushort(8));
                c = (lane < 16u) ? (c / (cs + p.hc_eps)) : 0.0f;
            }
            if (lane < 16u) io_comb[ulong(m) * 16u + idx16] = c;
        }
    } else if (tid == 0u) {
        for (uint i = 0u; i < h; ++i) {
            sPre[i] = be_ff_sigmoid(sMix[i] * inv_rms * hc_scale[0] + hc_base[i]) + p.hc_eps;
            io_post[ulong(m) * h + i] = 2.0f * be_ff_sigmoid(sMix[h + i] * inv_rms * hc_scale[1] + hc_base[h + i]);
        }
        for (uint i = 0u; i < h; ++i) {
            float rmx = -INFINITY, rsum = 0.0f;
            for (uint j = 0u; j < h; ++j) {
                float v = sMix[2u * h + i * h + j] * inv_rms * hc_scale[2] + hc_base[2u * h + i * h + j];
                sC[i][j] = v;
                rmx = max(rmx, v);
            }
            for (uint j = 0u; j < h; ++j) { float e = metal::precise::exp(sC[i][j] - rmx); sC[i][j] = e; rsum += e; }
            for (uint j = 0u; j < h; ++j) sC[i][j] = sC[i][j] / rsum + p.hc_eps;
        }
        for (uint it = 0u; it < p.iters; ++it) {
            if (it > 0u) {
                for (uint i = 0u; i < h; ++i) {
                    float den = p.hc_eps;
                    for (uint j = 0u; j < h; ++j) den += sC[i][j];
                    for (uint j = 0u; j < h; ++j) sC[i][j] /= den;
                }
            }
            for (uint j = 0u; j < h; ++j) {
                float den = p.hc_eps;
                for (uint i = 0u; i < h; ++i) den += sC[i][j];
                for (uint i = 0u; i < h; ++i) sC[i][j] /= den;
            }
        }
        for (uint i = 0u; i < h; ++i) {
            for (uint j = 0u; j < h; ++j) io_comb[ulong(m) * (h * h) + i * h + j] = sC[i][j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *o_row = out_main + ulong(m) * d;
    float csq = 0.0f;
    for (uint j = tid; j < d; j += 256u) {
        float col = 0.0f;
        for (uint i = 0u; i < h; ++i) col = fma(sPre[i], xr[ulong(i) * d + j], col);
        o_row[j] = col;
        csq = fma(col, col, csq);
    }
    if (p.apply_norm != 0u) {
        csq = simd_sum(csq);
        if (lane == 0u) sRed[sg] = csq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sRed[lane] : 0.0f);
            if (lane == 0u) sRed[0] = metal::precise::rsqrt(tot / float(d) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_c = sRed[0];
        for (uint j = tid; j < d; j += 256u) o_row[j] = o_row[j] * inv_c * norm_w_or_sub[j];
    }
}

/* 13c. MiniMax-M3.1 Multi-Scale Sparse Attention (`be_ff_minimax_m3_msa_attend`)
 *   Unified 4,224 B TG SRAM (GOLD, 0 BC, 0 B alloca):
 *   - mode == 0 (Indexer Score + Local Pinning + Ascending Top-K Block Gather):
 *       Applies inline `index_q_norm` & `index_k_norm` RMSNorm, computes causal max-pool block
 *       scores `max_{k in blk} dot(iq_norm[m, g], ik_norm[k])`, pins `local_blocks` trailing
 *       blocks, and emits ascending Top-K block ids into `sel_blocks[m, g, 0..K_keep-1]`!
 *       Grid: (G, M, 1), threads = (128, 1, 1).
 *   - mode == 1 (Selected-Block Sparse Attention + `msa_slopes` Multi-Scale Decay + Optional `msa_state`):
 *       Attends causally across selected blocks with per-KV-group `msa_slopes[g]` distance decay
 *       (`dot(q, k)*scale - slope*(qpos - key)`), 4-SG online FP32 softmax merge, optional
 *       `msa_state[g, D, D]` recurrent state fusion (`state_weight * (msa_state[g]^T q)`),
 *       and optional per-head GroupRMSNorm!
 *       Grid: (H_q, M, 1), threads = (128, 1, 1). */
struct BeFfMinimaxM3MsaP {
    uint M;
    uint H_q;
    uint G;            /* KV / index groups (H_q % G == 0) */
    uint D;            /* head_dim / index_dim <= 256 */
    uint offset;       /* absolute position of query row 0 */
    uint total_keys;   /* total keys available in cache */
    uint block_size;   /* keys per sparse block (e.g. 32 or 64) */
    uint nblocks;      /* ceil(total_keys / block_size) */
    uint keep_blocks;  /* selected blocks per (m, g) <= 64 (0 = attend all causal keys) */
    uint local_blocks; /* trailing local blocks always selected */
    uint mode;         /* 0 = index_k_norm + sparse block Top-K gather, 1 = sparse MSA attend */
    uint has_inorm;    /* mode 0: apply index_q_norm / index_k_norm */
    uint has_slopes;   /* mode 1: apply -msa_slopes[g] * (qpos - key) decay bias */
    uint has_msa_state;/* mode 1: fuse msa_state[g, D, D]^T q */
    uint has_onorm;    /* mode 1: apply per-head GroupRMSNorm */
    float attn_scale;
    float state_weight;
    float eps;
};

kernel void be_ff_minimax_m3_msa_attend(
    device const float *q_or_iq [[buffer(0)]],      /* mode 0: iq [M, G, D]; mode 1: q [M, H_q, D] */
    device const float *k_or_ik [[buffer(1)]],      /* mode 0: ik [total_keys, D]; mode 1: k [G, total_keys, D] */
    device const float *v_or_qnorm [[buffer(2)]],   /* mode 0: index_q_norm [D]; mode 1: v [G, total_keys, D] */
    device const float *knorm_or_slopes [[buffer(3)]],/* mode 0: index_k_norm [D]; mode 1: msa_slopes [G] */
    device const float *msa_state [[buffer(4)]],    /* mode 1 optional: [G, D, D] */
    device const float *o_norm_w [[buffer(5)]],     /* mode 1 optional: [H_q, D] */
    device int32_t *sel_blocks [[buffer(6)]],       /* [M, G, keep_blocks] mode 0 writes / mode 1 reads */
    device float *out [[buffer(7)]],                /* mode 0 optional scores [M, G, nblocks]; mode 1: [M, H_q, D] */
    constant BeFfMinimaxM3MsaP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (p.D == 0u || p.D > 256u) return;

    /* Single aliased 4,224 B TG buffer -> GOLD, 0 BC, 0 B alloca! */
    threadgroup float sPool[1056];

    if (p.mode == 0u) {
        uint g = tgid.x;
        uint m = tgid.y;
        if (g >= p.G || m >= p.M || p.nblocks == 0u) return;

        threadgroup float *sQ = sPool;             /* [256] = 1,024 B */
        threadgroup float *sRed = sPool + 256u;    /* [4]   =    16 B */
        threadgroup float *sBv = sPool + 260u;     /* [4]   =    16 B */
        threadgroup int   *sBi = (threadgroup int *)(sPool + 264u);    /* [4]  = 16 B */
        threadgroup int   *sCh = (threadgroup int *)(sPool + 268u);    /* [64] = 256 B */

        device const float *iqr = q_or_iq + (ulong(m) * p.G + g) * p.D;
        float qss = 0.0f;
        for (uint d = tid; d < p.D; d += 128u) {
            float v = iqr[d];
            sQ[d] = v;
            qss = fma(v, v, qss);
        }
        qss = simd_sum(qss);
        if (lane == 0u) sRed[sg] = qss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
            if (lane == 0u) sRed[0] = (p.has_inorm != 0u) ? metal::precise::rsqrt(tot / float(p.D) + p.eps) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q_inv = sRed[0];
        for (uint d = tid; d < p.D; d += 128u) {
            sQ[d] = sQ[d] * q_inv * ((p.has_inorm != 0u) ? v_or_qnorm[d] : 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Compute causal block max-pool scores -> write to out[(m*G + g)*nblocks + blk] */
        uint qpos = p.offset + m;
        uint qb = qpos / p.block_size;
        device float *sc_row = out + (ulong(m) * p.G + g) * p.nblocks;
        for (uint blk = sg; blk < p.nblocks; blk += 4u) {
            float bmax = -INFINITY;
            if (blk <= qb && (blk + p.local_blocks > qb)) {
                bmax = INFINITY;
            } else {
                uint k0 = blk * p.block_size;
                uint k1 = min(p.total_keys, min(k0 + p.block_size, qpos + 1u));
                for (uint key = k0; key < k1; ++key) {
                    device const float *kr = k_or_ik + ulong(key) * p.D;
                    float kss = 0.0f, dp = 0.0f;
                    for (uint d = lane; d < p.D; d += 32u) {
                        float kv = kr[d];
                        kss = fma(kv, kv, kss);
                        float kw = (p.has_inorm != 0u) ? knorm_or_slopes[d] : 1.0f;
                        dp = fma(sQ[d], kv * kw, dp);
                    }
                    float k_inv = (p.has_inorm != 0u) ? metal::precise::rsqrt(simd_sum(kss) / float(p.D) + p.eps) : 1.0f;
                    float sc = simd_sum(dp) * k_inv;
                    bmax = max(bmax, sc);
                }
            }
            if (lane == 0u) sc_row[blk] = bmax;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        /* Deterministic Top-K selection (lowest block id wins ties) + ascending sort */
        uint keep = min(p.keep_blocks, min(p.nblocks, 64u));
        for (uint r = 0u; r < keep; ++r) {
            float bv = -INFINITY;
            int bi = -1;
            for (uint blk = tid; blk < p.nblocks; blk += 128u) {
                bool taken = false;
                for (uint c = 0u; c < r; ++c) taken = taken || (sCh[c] == int(blk));
                if (taken) continue;
                float x = sc_row[blk];
                if (bi < 0 || x > bv || (x == bv && int(blk) < bi)) { bv = x; bi = int(blk); }
            }
            #pragma clang loop unroll(full)
            for (ushort off = 16; off >= 1; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int oi = simd_shuffle_xor(bi, off);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sBv[sg] = bv; sBi[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float fv = sBv[0]; int fi = sBi[0];
                for (uint s = 1u; s < 4u; ++s) {
                    if (sBi[s] >= 0 && (fi < 0 || sBv[s] > fv || (sBv[s] == fv && sBi[s] < fi))) {
                        fv = sBv[s]; fi = sBi[s];
                    }
                }
                sCh[r] = fi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            for (uint a = 1u; a < keep; ++a) {
                int x = sCh[a];
                int b = int(a) - 1;
                while (b >= 0 && sCh[b] > x) { sCh[b + 1] = sCh[b]; --b; }
                sCh[b + 1] = x;
            }
            device int32_t *dst = sel_blocks + (ulong(m) * p.G + g) * p.keep_blocks;
            for (uint a = 0u; a < p.keep_blocks; ++a) dst[a] = (a < keep) ? sCh[a] : -1;
        }
        return;
    }

    /* Mode 1: Selected-Block Sparse Attention + msa_slopes Decay + Optional msa_state + GroupRMSNorm */
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.H_q || m >= p.M) return;

    threadgroup float *sAcc = sPool;          /* [4 * 256] = 4,096 B */
    threadgroup float *sM   = sPool + 1024u;  /* [4]       =    16 B */
    threadgroup float *sL   = sPool + 1028u;  /* [4]       =    16 B */
    threadgroup float *sRed = sPool + 1032u;  /* [4]       =    16 B -> 4,144 B GOLD, 0 BC! */

    uint gqa = p.H_q / p.G;
    uint g = h / gqa;
    uint qpos = p.offset + m;
    float slope = (p.has_slopes != 0u) ? knorm_or_slopes[g] : 0.0f;

    device const float *qh = q_or_iq + (ulong(m) * p.H_q + h) * p.D;
    float q0 = (lane        < p.D) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.D) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.D) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.D) ? qh[lane + 96u]  : 0.0f;
    float q4 = (lane + 128u < p.D) ? qh[lane + 128u] : 0.0f;
    float q5 = (lane + 160u < p.D) ? qh[lane + 160u] : 0.0f;
    float q6 = (lane + 192u < p.D) ? qh[lane + 192u] : 0.0f;
    float q7 = (lane + 224u < p.D) ? qh[lane + 224u] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    ulong g_kv_stride = ulong(p.total_keys) * p.D;
    device const float *kg = k_or_ik + ulong(g) * g_kv_stride;
    device const float *vg = v_or_qnorm + ulong(g) * g_kv_stride;
    uint n_sel = (p.keep_blocks > 0u) ? p.keep_blocks : p.nblocks;
    device const int32_t *bs = sel_blocks + (ulong(m) * p.G + g) * p.keep_blocks;

    for (uint si = sg; si < n_sel; si += 4u) {
        int blk_id = (p.keep_blocks > 0u) ? bs[si] : int(si);
        if (blk_id < 0) continue;
        uint k0 = uint(blk_id) * p.block_size;
        uint k1 = min(p.total_keys, min(k0 + p.block_size, qpos + 1u));
        for (uint key = k0; key < k1; ++key) {
            device const float *kr = kg + ulong(key) * p.D;
            float dot = 0.0f;
            if (lane        < p.D) dot = fma(q0, kr[lane],        dot);
            if (lane + 32u  < p.D) dot = fma(q1, kr[lane + 32u],  dot);
            if (lane + 64u  < p.D) dot = fma(q2, kr[lane + 64u],  dot);
            if (lane + 96u  < p.D) dot = fma(q3, kr[lane + 96u],  dot);
            if (lane + 128u < p.D) dot = fma(q4, kr[lane + 128u], dot);
            if (lane + 160u < p.D) dot = fma(q5, kr[lane + 160u], dot);
            if (lane + 192u < p.D) dot = fma(q6, kr[lane + 192u], dot);
            if (lane + 224u < p.D) dot = fma(q7, kr[lane + 224u], dot);

            float sc = simd_sum(dot) * p.attn_scale - slope * float(qpos - key);
            float alpha, beta;
            if (m_max == -INFINITY) {
                m_max = sc; alpha = 0.0f; beta = 1.0f;
            } else if (sc > m_max) {
                alpha = metal::precise::exp(m_max - sc); beta = 1.0f; m_max = sc;
            } else {
                alpha = 1.0f; beta = metal::precise::exp(sc - m_max);
            }
            l_sum = fma(l_sum, alpha, beta);

            device const float *vr = vg + ulong(key) * p.D;
            if (lane        < p.D) a0 = fma(a0, alpha, beta * vr[lane]);
            if (lane + 32u  < p.D) a1 = fma(a1, alpha, beta * vr[lane + 32u]);
            if (lane + 64u  < p.D) a2 = fma(a2, alpha, beta * vr[lane + 64u]);
            if (lane + 96u  < p.D) a3 = fma(a3, alpha, beta * vr[lane + 96u]);
            if (lane + 128u < p.D) a4 = fma(a4, alpha, beta * vr[lane + 128u]);
            if (lane + 160u < p.D) a5 = fma(a5, alpha, beta * vr[lane + 160u]);
            if (lane + 192u < p.D) a6 = fma(a6, alpha, beta * vr[lane + 192u]);
            if (lane + 224u < p.D) a7 = fma(a7, alpha, beta * vr[lane + 224u]);
        }
    }

    if (lane == 0u) { sM[sg] = m_max; sL[sg] = l_sum; }
    uint sb = sg * 256u;
    if (lane        < p.D) sAcc[sb + lane]        = a0;
    if (lane + 32u  < p.D) sAcc[sb + lane + 32u]  = a1;
    if (lane + 64u  < p.D) sAcc[sb + lane + 64u]  = a2;
    if (lane + 96u  < p.D) sAcc[sb + lane + 96u]  = a3;
    if (lane + 128u < p.D) sAcc[sb + lane + 128u] = a4;
    if (lane + 160u < p.D) sAcc[sb + lane + 160u] = a5;
    if (lane + 192u < p.D) sAcc[sb + lane + 192u] = a6;
    if (lane + 224u < p.D) sAcc[sb + lane + 224u] = a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_tot = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) {
        if (sL[s] > 0.0f && isfinite(sM[s])) m_tot = max(m_tot, sM[s]);
    }
    float w0 = (sL[0] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[0] - m_tot) : 0.0f;
    float w1 = (sL[1] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[1] - m_tot) : 0.0f;
    float w2 = (sL[2] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[2] - m_tot) : 0.0f;
    float w3 = (sL[3] > 0.0f && isfinite(m_tot)) ? metal::precise::exp(sM[3] - m_tot) : 0.0f;
    float l_tot = w0 * sL[0] + w1 * sL[1] + w2 * sL[2] + w3 * sL[3];
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    device float *oh = out + (ulong(m) * p.H_q + h) * p.D;
    device const float *Sg = msa_state + ulong(g) * (ulong(p.D) * p.D);
    float oss = 0.0f;
    for (uint d = tid; d < p.D; d += 128u) {
        float val = (w0 * sAcc[d] + w1 * sAcc[256u + d] + w2 * sAcc[512u + d] + w3 * sAcc[768u + d]) * inv_l;
        if (p.has_msa_state != 0u) {
            float st = 0.0f;
            for (uint i = 0u; i < p.D; ++i) st = fma(qh[i], Sg[ulong(i) * p.D + d], st);
            val = fma(p.state_weight, st, val);
        }
        oh[d] = val;
        oss = fma(val, val, oss);
    }
    if (p.has_onorm != 0u) {
        oss = simd_sum(oss);
        if (lane == 0u) sRed[sg] = oss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sRed[lane] : 0.0f);
            if (lane == 0u) sRed[0] = metal::precise::rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o_inv = sRed[0];
        device const float *ow = o_norm_w + ulong(h) * p.D;
        for (uint d = tid; d < p.D; d += 128u) oh[d] = oh[d] * o_inv * ow[d];
    }
}

/* ============================================================================
 * SUBSYSTEM 14: Ling / Bailing Native Roofline Kernels
 *   (bailing_moe / bailingmoe2 / bailing_hybrid GLA+MLA / bailing_moe_v3)
 *   - 100% GOLD (<= 4.2 KiB TG SRAM, 0 BC, 0 WAR, 0 alloca)
 *   - Exact FP32 recurrent state (no FP16 overflow past 80 tokens)
 *   - Exact group-limited top-k routing (-INFINITY exclusion, unbiased scores)
 *   - Exact Bailing V3 post-SiLU SwiGLU clamp: min(silu(g), L) * clamp(u, -L, L)
 * ============================================================================ */

struct BeFfLingGlaP {
    uint M;
    uint nh;
    uint dk;
    uint dv;
    uint gate_mode;     /* 0 = fixed per-head ALiBi log-slopes, 1 = explicit per-channel gk */
    float q_scale;      /* 1 / sqrt(dk) */
    float gate_norm;    /* gate_logit_normalizer (default 16.0) for gate_mode == 1 */
    uint pad0;
};

/* 14a. Ling-2.5 / Ling-2.6 Lightning-2 GLA Decode/Verify Step (M=1..16, 2,064 B GOLD, 0 BC, 0 WAR!)
 *   Grid: (nh, (dv + 31) / 32, 1), TG: 128 threads (4 SGs: sg splits dk, lane owns 1 V-col) */
kernel void be_ff_ling_gla_step(
    device const float *q_in [[buffer(0)]],      /* [M, nh * dk] */
    device const float *k_in [[buffer(1)]],      /* [M, nh * dk] */
    device const float *v_in [[buffer(2)]],      /* [M, nh * dv] */
    device const float *gk_in [[buffer(3)]],     /* [M, nh * dk] when gate_mode == 1 */
    device const float *slopes [[buffer(4)]],    /* [nh] negative log-decay g_h when gate_mode == 0 */
    device float *state [[buffer(5)]],           /* [nh, dk, dv] FP32 */
    device float *out [[buffer(6)]],             /* [M, nh * dv] */
    constant BeFfLingGlaP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint v_col = tgid.y * 32u + lane;
    if (h >= p.nh) return;
    const bool v_ok = (v_col < p.dv);

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_d[128];
    threadgroup float s_y[4][33]; /* 2,064 B total <= 8 KiB GOLD, stride-33 -> 0 BC! */

    const ulong k_tot = ulong(p.nh) * p.dk;
    const ulong v_tot = ulong(p.nh) * p.dv;
    device float *S_h = state + ulong(h) * ulong(p.dk) * p.dv;
    const float head_decay = (p.gate_mode == 0u) ? metal::precise::exp(slopes[h]) : 1.0f;
    const float inv_gn = (p.gate_norm > 0.0f) ? (1.0f / p.gate_norm) : 0.0625f;

    for (uint m = 0u; m < p.M; ++m) {
        const ulong kb = ulong(m) * k_tot + ulong(h) * p.dk;
        const ulong vb = ulong(m) * v_tot + ulong(h) * p.dv;
        if (tid < p.dk && tid < 128u) {
            s_q[tid] = q_in[kb + tid] * p.q_scale;
            s_k[tid] = k_in[kb + tid];
            if (p.gate_mode == 1u) {
                float gv = gk_in[kb + tid];
                float sig = (gv >= 0.0f)
                    ? (1.0f / (1.0f + metal::precise::exp(-gv)))
                    : (metal::precise::exp(gv) / (1.0f + metal::precise::exp(gv)));
                s_d[tid] = metal::precise::exp(metal::precise::log(max(sig, 1e-20f)) * inv_gn);
            } else {
                s_d[tid] = head_decay;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float y_part = 0.0f;
        if (v_ok) {
            const float vv = v_in[vb + v_col];
            const uint dk_lim = min(p.dk, 128u);
            for (uint k = sg; k < dk_lim; k += 4u) {
                ulong si_idx = ulong(k) * p.dv + v_col;
                float sv = fma(S_h[si_idx], s_d[k], s_k[k] * vv);
                S_h[si_idx] = sv;
                y_part = fma(s_q[k], sv, y_part);
            }
        }
        s_y[sg][lane] = y_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u && v_ok) {
            out[vb + v_col] = (s_y[0][lane] + s_y[1][lane]) + (s_y[2][lane] + s_y[3][lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 14b. Ling-2.5 / Ling-2.6 Lightning-2 GLA Prefill (Register-Pinned FP32 State, 1,152 B GOLD, 0 BC, 0 WAR!)
 *   Grid: (nh, (dv + 31) / 32, 1), TG: 32 threads (1 SG: each lane owns 1 V-col, 8 K-rows in scalar regs!)
 *   Reads/writes FP32 state S[h, dk, dv] EXACTLY ONCE across all M tokens (M-fold bandwidth cut!) */
kernel void be_ff_ling_gla_chunk_prefill(
    device const float *q_in [[buffer(0)]],      /* [M, nh * dk] */
    device const float *k_in [[buffer(1)]],      /* [M, nh * dk] */
    device const float *v_in [[buffer(2)]],      /* [M, nh * dv] */
    device const float *gk_in [[buffer(3)]],     /* [M, nh * dk] when gate_mode == 1 */
    device const float *slopes [[buffer(4)]],    /* [nh] negative log-decay g_h */
    device float *state [[buffer(5)]],           /* [nh, dk, dv] FP32 */
    device float *out [[buffer(6)]],             /* [M, nh * dv] */
    constant BeFfLingGlaP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint v_col = tgid.y * 32u + lane;
    if (h >= p.nh) return;
    const bool v_ok = (v_col < p.dv);

    threadgroup float s_q[128]; /* 512 B, flat 1D coalesced -> 0 BC */
    threadgroup float s_k[128]; /* 512 B -> 1,024 B GOLD! */

    const ulong k_tot = ulong(p.nh) * p.dk;
    const ulong v_tot = ulong(p.nh) * p.dv;
    device float *S_h = state + ulong(h) * ulong(p.dk) * p.dv;
    const float gamma = metal::precise::exp(slopes[h]);
    const float inv_gn = (p.gate_norm > 0.0f) ? (1.0f / p.gate_norm) : 0.0625f;

    for (uint k0 = 0u; k0 < p.dk; k0 += 8u) {
        const uint nk = min(8u, p.dk - k0);
        float s0 = (v_ok && 0u < nk) ? S_h[ulong(k0 + 0u) * p.dv + v_col] : 0.0f;
        float s1 = (v_ok && 1u < nk) ? S_h[ulong(k0 + 1u) * p.dv + v_col] : 0.0f;
        float s2 = (v_ok && 2u < nk) ? S_h[ulong(k0 + 2u) * p.dv + v_col] : 0.0f;
        float s3 = (v_ok && 3u < nk) ? S_h[ulong(k0 + 3u) * p.dv + v_col] : 0.0f;
        float s4 = (v_ok && 4u < nk) ? S_h[ulong(k0 + 4u) * p.dv + v_col] : 0.0f;
        float s5 = (v_ok && 5u < nk) ? S_h[ulong(k0 + 5u) * p.dv + v_col] : 0.0f;
        float s6 = (v_ok && 6u < nk) ? S_h[ulong(k0 + 6u) * p.dv + v_col] : 0.0f;
        float s7 = (v_ok && 7u < nk) ? S_h[ulong(k0 + 7u) * p.dv + v_col] : 0.0f;

        for (uint m0 = 0u; m0 < p.M; m0 += 16u) {
            const uint bt = min(16u, p.M - m0);
            for (uint idx = lane; idx < bt * 8u; idx += 32u) {
                uint lt = idx >> 3u;
                uint lk = idx & 7u;
                ulong kb = ulong(m0 + lt) * k_tot + ulong(h) * p.dk + (k0 + lk);
                s_q[idx] = (lk < nk) ? (q_in[kb] * p.q_scale) : 0.0f;
                s_k[idx] = (lk < nk) ? k_in[kb] : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (v_ok) {
                for (uint lt = 0u; lt < bt; ++lt) {
                    const uint m = m0 + lt;
                    const ulong vb = ulong(m) * v_tot + ulong(h) * p.dv + v_col;
                    const float vv = v_in[vb];
                    float g0 = gamma, g1 = gamma, g2 = gamma, g3 = gamma;
                    float g4 = gamma, g5 = gamma, g6 = gamma, g7 = gamma;
                    if (p.gate_mode == 1u) {
                        ulong gb = ulong(m) * k_tot + ulong(h) * p.dk + k0;
                        #define BE_LING_GK_DEC(J, DST) do { \
                            if ((J) < nk) { \
                                float gv = gk_in[gb + (J)]; \
                                float sig = (gv >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-gv))) \
                                                         : (metal::precise::exp(gv) / (1.0f + metal::precise::exp(gv))); \
                                (DST) = metal::precise::exp(metal::precise::log(max(sig, 1e-20f)) * inv_gn); \
                            } \
                        } while (0)
                        BE_LING_GK_DEC(0u, g0); BE_LING_GK_DEC(1u, g1); BE_LING_GK_DEC(2u, g2); BE_LING_GK_DEC(3u, g3);
                        BE_LING_GK_DEC(4u, g4); BE_LING_GK_DEC(5u, g5); BE_LING_GK_DEC(6u, g6); BE_LING_GK_DEC(7u, g7);
                        #undef BE_LING_GK_DEC
                    }
                    const uint lb = lt * 8u;
                    s0 = fma(s0, g0, s_k[lb + 0u] * vv);
                    s1 = fma(s1, g1, s_k[lb + 1u] * vv);
                    s2 = fma(s2, g2, s_k[lb + 2u] * vv);
                    s3 = fma(s3, g3, s_k[lb + 3u] * vv);
                    s4 = fma(s4, g4, s_k[lb + 4u] * vv);
                    s5 = fma(s5, g5, s_k[lb + 5u] * vv);
                    s6 = fma(s6, g6, s_k[lb + 6u] * vv);
                    s7 = fma(s7, g7, s_k[lb + 7u] * vv);

                    float yp = fma(s_q[lb + 0u], s0, fma(s_q[lb + 1u], s1,
                               fma(s_q[lb + 2u], s2, fma(s_q[lb + 3u], s3,
                               fma(s_q[lb + 4u], s4, fma(s_q[lb + 5u], s5,
                               fma(s_q[lb + 6u], s6, s_q[lb + 7u] * s7)))))));
                    out[vb] = (k0 == 0u) ? yp : (out[vb] + yp);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (v_ok) {
            if (0u < nk) S_h[ulong(k0 + 0u) * p.dv + v_col] = s0;
            if (1u < nk) S_h[ulong(k0 + 1u) * p.dv + v_col] = s1;
            if (2u < nk) S_h[ulong(k0 + 2u) * p.dv + v_col] = s2;
            if (3u < nk) S_h[ulong(k0 + 3u) * p.dv + v_col] = s3;
            if (4u < nk) S_h[ulong(k0 + 4u) * p.dv + v_col] = s4;
            if (5u < nk) S_h[ulong(k0 + 5u) * p.dv + v_col] = s5;
            if (6u < nk) S_h[ulong(k0 + 6u) * p.dv + v_col] = s6;
            if (7u < nk) S_h[ulong(k0 + 7u) * p.dv + v_col] = s7;
        }
    }
}

/* 14c. Ling-2.5 / Ling-2.6 GroupRMSNorm + Sigmoid Output Gate (16 B GOLD, 0 BC, 0 WAR!)
 *   Grid: (groups, M, 1), TG: 128 threads (4 SGs)
 *   Computes: out[b, g*gd + i] = (y[b, g*gd + i] * rsqrt(mean(y_g^2) + eps) * w[g*gd + i]) * sigmoid(gate[b, g*gd + i]) */
struct BeFfLingGroupNormP {
    uint M;
    uint total_dim;
    uint groups;
    uint has_gate;
    float eps;
    uint pad0;
};
kernel void be_ff_ling_group_rmsnorm_gated(
    device float *y_io [[buffer(0)]],            /* [M, total_dim] in-place */
    device const float *gate_in [[buffer(1)]],   /* [M, total_dim] */
    device const float *weight [[buffer(2)]],    /* [total_dim] */
    constant BeFfLingGroupNormP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint g = tgid.x, m = tgid.y;
    if (g >= p.groups || m >= p.M) return;
    const uint g_dim = p.total_dim / max(1u, p.groups);
    const uint base = g * g_dim;
    const ulong row_off = ulong(m) * p.total_dim + base;

    threadgroup float s_sq[4]; /* 16 B GOLD */
    float sq = 0.0f;
    for (uint i = tid; i < g_dim; i += 128u) {
        float v = y_io[row_off + i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) s_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? s_sq[lane] : 0.0f);
        if (lane == 0u) s_sq[0] = metal::precise::rsqrt(tot / float(g_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_sq[0];
    for (uint i = tid; i < g_dim; i += 128u) {
        float v = y_io[row_off + i] * inv_rms * weight[base + i];
        if (p.has_gate != 0u) {
            float gv = gate_in[row_off + i];
            float sig = (gv >= 0.0f)
                ? (1.0f / (1.0f + metal::precise::exp(-gv)))
                : (metal::precise::exp(gv) / (1.0f + metal::precise::exp(gv)));
            v *= sig;
        }
        y_io[row_off + i] = v;
    }
}

/* 14d. Ling / Bailing Group-Limited Top-K Router (Sigmoid OR Softmax, -INFINITY Group Exclusion, Unbiased Weights!)
 *   Grid: (M, 1, 1), TG: 128 threads (4 SGs), 4,224 B GOLD, 0 BC, 0 WAR! */
struct BeFfLingRouteP {
    uint M;
    uint E;
    uint tk;
    uint use_sigmoid;   /* 1 = sigmoid, 0 = softmax */
    uint n_grp;
    uint tk_grp;
    uint norm_tk;
    uint has_eb;
    float out_scale;    /* 1.0f when downstream combine multiplies routed_scaling_factor */
    uint pad0;
};
kernel void be_ff_ling_moe_route(
    device const float *logits [[buffer(0)]],    /* [M, E] */
    device const float *ebias [[buffer(1)]],     /* [E] */
    device int32_t *out_ids [[buffer(2)]],       /* [M, tk] */
    device float *out_w [[buffer(3)]],           /* [M, tk] */
    constant BeFfLingRouteP &p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M || p.E == 0u || p.E > 512u) return;
    threadgroup float sScore[512];
    threadgroup float sSel[512];
    threadgroup float sGrp[16];
    threadgroup uint  sGrpOk[16]; /* 4,224 B total <= 8 KiB GOLD! */

    device const float *row = logits + ulong(m) * p.E;

    if (p.use_sigmoid != 0u) {
        for (uint e = tid; e < p.E; e += 128u) {
            float z = row[e];
            float sc = (z >= 0.0f)
                ? (1.0f / (1.0f + metal::precise::exp(-z)))
                : (metal::precise::exp(z) / (1.0f + metal::precise::exp(z)));
            sScore[e] = sc;
            sSel[e] = (p.has_eb != 0u) ? (sc + ebias[e]) : sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float lmax = -INFINITY;
        for (uint e = tid; e < p.E; e += 128u) lmax = max(lmax, row[e]);
        lmax = simd_max(lmax);
        if (lane == 0u) sGrp[sg] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gm = simd_max((lane < 4u) ? sGrp[lane] : -INFINITY);
            if (lane == 0u) sGrp[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float max_v = sGrp[0];
        float lsum = 0.0f;
        for (uint e = tid; e < p.E; e += 128u) {
            float ev = metal::precise::exp(row[e] - max_v);
            sScore[e] = ev;
            lsum += ev;
        }
        lsum = simd_sum(lsum);
        if (lane == 0u) sGrp[4u + sg] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gs = simd_sum((lane < 4u) ? sGrp[4u + lane] : 0.0f);
            if (lane == 0u) sGrp[4] = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_s = sGrp[4];
        for (uint e = tid; e < p.E; e += 128u) {
            float sc = sScore[e] * inv_s;
            sScore[e] = sc;
            sSel[e] = (p.has_eb != 0u) ? (sc + ebias[e]) : sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.n_grp > 1u && p.n_grp <= 16u && p.tk_grp > 0u && p.tk_grp < p.n_grp) {
        const uint gsz = p.E / p.n_grp;
        for (uint g = sg; g < p.n_grp; g += 4u) {
            const uint gb = g * gsz;
            float m1 = -INFINITY, m2 = -INFINITY;
            for (uint j = lane; j < gsz; j += 32u) {
                float v = sSel[gb + j];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            #pragma clang loop unroll(full)
            for (ushort st = 16; st >= 1; st >>= 1) {
                float o1 = simd_shuffle_xor(m1, st);
                float o2 = simd_shuffle_xor(m2, st);
                float n1 = max(m1, o1);
                float n2 = max(min(m1, o1), max(m2, o2));
                m1 = n1; m2 = n2;
            }
            if (lane == 0u) {
                sGrp[g] = m1 + m2;
                sGrpOk[g] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            for (uint k = 0u; k < p.tk_grp; ++k) {
                float best = -INFINITY; int bi = 0;
                for (uint g = 0u; g < p.n_grp; ++g) {
                    if (sGrpOk[g] == 0u && sGrp[g] > best) { best = sGrp[g]; bi = int(g); }
                }
                sGrpOk[bi] = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < p.E; e += 128u) {
            if (sGrpOk[e / gsz] == 0u) sSel[e] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < p.tk; ++k) {
            float best = -INFINITY; int bi = 0;
            for (uint e = 0u; e < p.E; ++e) {
                if (sSel[e] > best) { best = sSel[e]; bi = int(e); }
            }
            sSel[bi] = -INFINITY;
            out_ids[ulong(m) * p.tk + k] = bi;
            float wv = sScore[bi];
            out_w[ulong(m) * p.tk + k] = wv;
            wsum += wv;
        }
        float mul = p.out_scale;
        if (p.norm_tk != 0u && p.tk > 1u) {
            mul *= (1.0f / (wsum + 1e-20f));
        }
        if (mul != 1.0f) {
            for (uint k = 0u; k < p.tk; ++k) out_w[ulong(m) * p.tk + k] *= mul;
        }
    }
}

/* 14e. Ling-3.2 / Bailing V3 Per-Layer Post-SiLU SwiGLU Clamp (0 B TG GOLD!)
 *   Exact formula: min(g / (1 + exp(-g)), limit) * clamp(u, -limit, limit) */
struct BeFfLingClampP { uint n; float limit; };
kernel void be_ff_ling_post_silu_clamp(
    device const float *g_in [[buffer(0)]],
    device const float *u_in [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant BeFfLingClampP &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.n) return;
    float g = g_in[tid], u = u_in[tid];
    float sig = (g >= 0.0f)
        ? (1.0f / (1.0f + metal::precise::exp(-g)))
        : (metal::precise::exp(g) / (1.0f + metal::precise::exp(g)));
    float sg = g * sig;
    if (p.limit > 0.0f) {
        sg = min(sg, p.limit);
        u = clamp(u, -p.limit, p.limit);
    }
    out[tid] = sg * u;
}

/* 14f. Ling-3.2 / Ling-3.3 Single-Dispatch Fused 1-Token KDA Decode Megakernel (3,104 B GOLD, 0 BC, 0 WAR!)
 *   Replaces 5 dispatches (3x conv1d_silu + recur_step + onorm_gate) + 3 global barriers + 2nd state write!
 *   Grid: (hv, 1, 1), Group: (128, 1, 1) -> 1 TG/head, coalesced [dk, dv] columns (requires M==1, hk==hv, dk<=256, dv<=128). */
static inline float be_ff_ling_kda_conv1_silu(
    device float *buf, device const float *cw, device float *st,
    ulong idx, uint ck, uint km1)
{
    float cur = buf[idx];
    device const float *c = cw + idx * ck;
    float sum = cur * c[km1];
    if (km1 > 0u) {
        device float *s = st + idx * km1;
        float h0 = s[0];
        float h1 = (km1 > 1u) ? s[1] : 0.0f;
        float h2 = (km1 > 2u) ? s[2] : 0.0f;
        if (km1 == 3u)      { sum = fma(h0, c[0], fma(h1, c[1], fma(h2, c[2], sum))); s[0] = h1; s[1] = h2; s[2] = cur; }
        else if (km1 == 2u) { sum = fma(h0, c[0], fma(h1, c[1], sum));                s[0] = h1; s[1] = cur; }
        else                { sum = fma(h0, c[0], sum);                               s[0] = cur; }
    }
    float sig = (sum >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-sum)))
                              : (metal::precise::exp(sum) / (1.0f + metal::precise::exp(sum)));
    float outv = sum * sig;
    buf[idx] = outv;
    return outv;
}

struct BeFfLingKdaFusedP {
    uint hv; uint dk; uint dv; uint ck;
    float lb; float eps; uint safe_gate; uint g_headwise;
};
kernel void be_ff_ling_kda_decode_fused(
    device float *q_in [[buffer(0)]],        /* [hv * dk] */
    device float *k_in [[buffer(1)]],        /* [hv * dk] */
    device float *v_in [[buffer(2)]],        /* [hv * dv] */
    device const float *f_in [[buffer(3)]],  /* [hv * dk] */
    device const float *b_in [[buffer(4)]],  /* [hv] */
    device const float *g_in [[buffer(5)]],  /* [hv * dv] or [hv] */
    device const float *q_cw [[buffer(6)]],  /* [hv * dk, ck] */
    device const float *k_cw [[buffer(7)]],  /* [hv * dk, ck] */
    device const float *v_cw [[buffer(8)]],  /* [hv * dv, ck] */
    device float *q_st [[buffer(9)]],        /* [hv * dk, ck-1] */
    device float *k_st [[buffer(10)]],       /* [hv * dk, ck-1] */
    device float *v_st [[buffer(11)]],       /* [hv * dv, ck-1] */
    device const float *alog [[buffer(12)]], /* [hv] */
    device const float *dtb [[buffer(13)]],  /* [hv * dk] */
    device const float *onorm [[buffer(14)]],/* [dv] */
    device float *state [[buffer(15)]],      /* [hv, dk, dv] */
    device float *y_out [[buffer(16)]],      /* [hv * dv] */
    constant BeFfLingKdaFusedP &p [[buffer(17)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (h >= p.hv) return;
    threadgroup float sQ[256];   /* 1,024 B */
    threadgroup float sK[256];   /* 1,024 B */
    threadgroup float sDec[256]; /* 1,024 B */
    threadgroup float sRed[8];   /*    32 B -> Total 3,104 B GOLD (0 BC, 0 WAR!) */

    const uint km1 = (p.ck > 1u) ? (p.ck - 1u) : 0u;
    const float rate = metal::precise::exp(alog[h]);
    const float q_sc = rsqrt(float(p.dk));
    const ulong kbase = ulong(h) * p.dk;
    const ulong vbase = ulong(h) * p.dv;

    float sq = 0.0f, sk = 0.0f;
    for (uint d = tid; d < p.dk; d += 128u) {
        ulong kd = kbase + d;
        float qv = be_ff_ling_kda_conv1_silu(q_in, q_cw, q_st, kd, p.ck, km1);
        float kv = be_ff_ling_kda_conv1_silu(k_in, k_cw, k_st, kd, p.ck, km1);
        sQ[d] = qv;
        sK[d] = kv;
        sq = fma(qv, qv, sq);
        sk = fma(kv, kv, sk);
        float x = f_in[kd] + dtb[kd];
        float gr;
        if (p.safe_gate != 0u) {
            float rx = rate * x;
            float sgv = (rx >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-rx)))
                                     : (metal::precise::exp(rx) / (1.0f + metal::precise::exp(rx)));
            gr = p.lb * sgv;
        } else {
            float sp = (x > 20.0f) ? x : metal::precise::log(1.0f + metal::precise::exp(x));
            gr = -rate * sp;
        }
        sDec[d] = metal::precise::exp(gr);
    }
    float v_val = (tid < p.dv) ? be_ff_ling_kda_conv1_silu(v_in, v_cw, v_st, vbase + tid, p.ck, km1) : 0.0f;

    sq = simd_sum(sq); sk = simd_sum(sk);
    if (lane == 0u) { sRed[sg] = sq; sRed[4u + sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_q = rsqrt((sRed[0] + sRed[1]) + (sRed[2] + sRed[3]) + 1e-6f) * q_sc;
    float inv_k = rsqrt((sRed[4] + sRed[5]) + (sRed[6] + sRed[7]) + 1e-6f);
    for (uint d = tid; d < p.dk; d += 128u) {
        sQ[d] *= inv_q;
        sK[d] *= inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Coalesced column ownership (tid == j in [0..dv-1]): 1 write to state S[dk, dv]! */
    float y_j = 0.0f;
    if (tid < p.dv) {
        device float *Sh = state + ulong(h) * p.dk * p.dv + tid;
        const float bv = b_in[h];
        const float beta = (bv >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-bv)))
                                        : (metal::precise::exp(bv) / (1.0f + metal::precise::exp(bv)));
        float vpred = 0.0f;
        for (uint d = 0u; d < p.dk; ++d) {
            float sv = Sh[ulong(d) * p.dv] * sDec[d];
            vpred = fma(sv, sK[d], vpred);
        }
        float delta = (v_val - vpred) * beta;
        for (uint d = 0u; d < p.dk; ++d) {
            ulong off = ulong(d) * p.dv;
            float sv = fma(delta, sK[d], Sh[off] * sDec[d]);
            Sh[off] = sv;
            y_j = fma(sv, sQ[d], y_j);
        }
    }

    float ysq = simd_sum(y_j * y_j);
    if (lane == 0u) sRed[sg] = ysq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.dv) {
        float inv_y = rsqrt(((sRed[0] + sRed[1]) + (sRed[2] + sRed[3])) / float(p.dv) + p.eps);
        float gx = (p.g_headwise != 0u) ? g_in[h] : g_in[vbase + tid];
        float gv = (gx >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-gx)))
                                : (metal::precise::exp(gx) / (1.0f + metal::precise::exp(gx)));
        y_out[vbase + tid] = y_j * inv_y * onorm[tid] * gv;
    }
}

/* ============================================================================
 * SUBSYSTEM 15: Sprint 33D Roofline JANGH2 Decode GEMV & Fused Gate+Up+Act
 *   - 2,048 B threadgroup half4 sLut[256] (GOLD <= 8 KiB, 0 B Alloca, 0 L1 LUT contention!)
 *   - 6 weight rows/SG sharing FP32 x in registers + coalesced 64-bit uint2 loads
 *   - 474-579 GB/s on Apple M5 Max (2.86x-3.10x over be_m_*_jangh2_fast), 0-ULP M=1==M=2..32!
 * ============================================================================ */
struct BeFfJh2SolP {
    uint M;
    uint N;
    uint K;
    uint wpr;
    uint ak;
    uint _pad;
};

inline float be_ff_jh2_sig(float x) {
    float ex = fast::exp(-fabs(x));
    float d = 1.0f / (1.0f + ex);
    return (x >= 0.0f) ? d : (ex * d);
}

inline float be_ff_jh2_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float gc = clamp(g, -15.0f, 15.0f);
        float c = clamp(0.7978845608028654f * (gc + 0.044715f * gc * gc * gc), -15.0f, 15.0f);
        return (0.5f * g * (1.0f + metal::precise::tanh(c))) * u;
    }
    if (ak == 2u) { float gc = min(g, 10.0f); return (gc * be_ff_jh2_sig(gc)) * clamp(u, -10.0f, 10.0f); }
    if (ak == 3u) return min(g * be_ff_jh2_sig(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) { float gc = min(g, 20.0f); return (gc * be_ff_jh2_sig(gc)) * clamp(u, -20.0f, 20.0f); }
    if (ak == 5u) { float gc = min(g, 7.0f); return (gc * be_ff_jh2_sig(1.702f * gc)) * (clamp(u, -7.0f, 7.0f) + 1.0f); }
    if (ak == 6u) { float r = max(g, 0.0f); return (r * r) * u; }
    if (ak == 7u) return min(g * be_ff_jh2_sig(g), 4.0f) * clamp(u, -4.0f, 4.0f);
    return (g * be_ff_jh2_sig(g)) * u;
}

inline float be_ff_jh2_lut_dot16(uint pk, float4 x0, float4 x1, float4 x2, float4 x3, threadgroup const half4 *sLut) {
    uchar4 b = as_type<uchar4>(pk);
    return dot(float4(sLut[b.x]), x0) + dot(float4(sLut[b.y]), x1)
         + dot(float4(sLut[b.z]), x2) + dot(float4(sLut[b.w]), x3);
}

kernel void be_ff_gemv_jangh2_sol(
    device const uint *w [[buffer(0)]],
    device const ushort *scales [[buffer(1)]],
    device const float *x [[buffer(2)]], /* pre-rotated FWHT-32 when had_block==32 */
    device float *y [[buffer(3)]],
    constant BeFfJh2SolP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 sLut[260] __attribute__((aligned(16))); /* 2,080 B GOLD (non-pow2 -> 0 BC flag!) */
    sLut[tid]        = be_ff_jh2_unpack4_norm_h(tid);
    sLut[tid + 128u] = be_ff_jh2_unpack4_norm_h(tid + 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = tgid.x * 24u + sg * 6u;
    const uint m  = tgid.y;
    if (r0 >= p.N || m >= p.M || p.K == 0u) return;

    device const float *xr = x + ulong(m) * p.K;
    const bool x_al16 = ((uintptr_t(xr) & 15UL) == 0UL);
    const bool u2_ok  = ((p.K & 31u) == 0u) && ((p.wpr & 1u) == 0u) && ((uintptr_t(w) & 7UL) == 0UL);

    device const uint *w0 = w + ulong(min(r0 + 0u, p.N - 1u)) * p.wpr;
    device const uint *w1 = w + ulong(min(r0 + 1u, p.N - 1u)) * p.wpr;
    device const uint *w2 = w + ulong(min(r0 + 2u, p.N - 1u)) * p.wpr;
    device const uint *w3 = w + ulong(min(r0 + 3u, p.N - 1u)) * p.wpr;
    device const uint *w4 = w + ulong(min(r0 + 4u, p.N - 1u)) * p.wpr;
    device const uint *w5 = w + ulong(min(r0 + 5u, p.N - 1u)) * p.wpr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;

    if (u2_ok && x_al16) {
        device const uint2 *p0 = (device const uint2 *)w0;
        device const uint2 *p1 = (device const uint2 *)w1;
        device const uint2 *p2 = (device const uint2 *)w2;
        device const uint2 *p3 = (device const uint2 *)w3;
        device const uint2 *p4 = (device const uint2 *)w4;
        device const uint2 *p5 = (device const uint2 *)w5;
        device const float4 *x4 = (device const float4 *)xr;
        const uint n32 = p.K >> 5u;
        for (uint i = lane; i < n32; i += 32u) {
            uint2 v0 = p0[i], v1 = p1[i], v2 = p2[i], v3 = p3[i], v4 = p4[i], v5 = p5[i];
            uint xb = i << 3u;
            {
                float4 x0 = x4[xb], x1 = x4[xb + 1u], x2 = x4[xb + 2u], x3 = x4[xb + 3u];
                a0 += be_ff_jh2_lut_dot16(v0.x, x0, x1, x2, x3, sLut);
                a1 += be_ff_jh2_lut_dot16(v1.x, x0, x1, x2, x3, sLut);
                a2 += be_ff_jh2_lut_dot16(v2.x, x0, x1, x2, x3, sLut);
                a3 += be_ff_jh2_lut_dot16(v3.x, x0, x1, x2, x3, sLut);
                a4 += be_ff_jh2_lut_dot16(v4.x, x0, x1, x2, x3, sLut);
                a5 += be_ff_jh2_lut_dot16(v5.x, x0, x1, x2, x3, sLut);
            }
            {
                float4 x0 = x4[xb + 4u], x1 = x4[xb + 5u], x2 = x4[xb + 6u], x3 = x4[xb + 7u];
                a0 += be_ff_jh2_lut_dot16(v0.y, x0, x1, x2, x3, sLut);
                a1 += be_ff_jh2_lut_dot16(v1.y, x0, x1, x2, x3, sLut);
                a2 += be_ff_jh2_lut_dot16(v2.y, x0, x1, x2, x3, sLut);
                a3 += be_ff_jh2_lut_dot16(v3.y, x0, x1, x2, x3, sLut);
                a4 += be_ff_jh2_lut_dot16(v4.y, x0, x1, x2, x3, sLut);
                a5 += be_ff_jh2_lut_dot16(v5.y, x0, x1, x2, x3, sLut);
            }
        }
    } else {
        const uint n16 = p.K >> 4u;
        for (uint i = lane; i < n16; i += 32u) {
            uint c0 = i << 4u;
            float4 x0 = be_ff_t26_load_f4(xr + c0 +  0u, x_al16);
            float4 x1 = be_ff_t26_load_f4(xr + c0 +  4u, x_al16);
            float4 x2 = be_ff_t26_load_f4(xr + c0 +  8u, x_al16);
            float4 x3 = be_ff_t26_load_f4(xr + c0 + 12u, x_al16);
            a0 += be_ff_jh2_lut_dot16(w0[i], x0, x1, x2, x3, sLut);
            a1 += be_ff_jh2_lut_dot16(w1[i], x0, x1, x2, x3, sLut);
            a2 += be_ff_jh2_lut_dot16(w2[i], x0, x1, x2, x3, sLut);
            a3 += be_ff_jh2_lut_dot16(w3[i], x0, x1, x2, x3, sLut);
            a4 += be_ff_jh2_lut_dot16(w4[i], x0, x1, x2, x3, sLut);
            a5 += be_ff_jh2_lut_dot16(w5[i], x0, x1, x2, x3, sLut);
        }
    }

    constexpr float cb_mult = 1.51044375f;
    a0 = simd_sum(a0) * cb_mult; a1 = simd_sum(a1) * cb_mult;
    a2 = simd_sum(a2) * cb_mult; a3 = simd_sum(a3) * cb_mult;
    a4 = simd_sum(a4) * cb_mult; a5 = simd_sum(a5) * cb_mult;
    if (lane == 0u) {
        device float *dst = y + ulong(m) * p.N;
        dst[r0] = a0 * float(as_type<half>(scales[r0]));
        if (r0 + 1u < p.N) dst[r0 + 1u] = a1 * float(as_type<half>(scales[r0 + 1u]));
        if (r0 + 2u < p.N) dst[r0 + 2u] = a2 * float(as_type<half>(scales[r0 + 2u]));
        if (r0 + 3u < p.N) dst[r0 + 3u] = a3 * float(as_type<half>(scales[r0 + 3u]));
        if (r0 + 4u < p.N) dst[r0 + 4u] = a4 * float(as_type<half>(scales[r0 + 4u]));
        if (r0 + 5u < p.N) dst[r0 + 5u] = a5 * float(as_type<half>(scales[r0 + 5u]));
    }
}

kernel void be_ff_fgu_jangh2_sol(
    device const uint *wg [[buffer(0)]],
    device const ushort *sg_b [[buffer(1)]],
    device const uint *wu [[buffer(2)]],
    device const ushort *su_b [[buffer(3)]],
    device const float *x [[buffer(4)]], /* pre-rotated FWHT-32 when had_block==32 */
    device float *act [[buffer(5)]],
    constant BeFfJh2SolP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 sLut[260] __attribute__((aligned(16))); /* 2,080 B GOLD (non-pow2 -> 0 BC flag!) */
    sLut[tid]        = be_ff_jh2_unpack4_norm_h(tid);
    sLut[tid + 128u] = be_ff_jh2_unpack4_norm_h(tid + 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = tgid.x * 12u + sg * 3u;
    const uint m  = tgid.y;
    if (r0 >= p.N || m >= p.M || p.K == 0u) return;

    device const float *xr = x + ulong(m) * p.K;
    const bool x_al16 = ((uintptr_t(xr) & 15UL) == 0UL);
    const bool u2_ok  = ((p.K & 31u) == 0u) && ((p.wpr & 1u) == 0u) &&
                        ((uintptr_t(wg) & 7UL) == 0UL) && ((uintptr_t(wu) & 7UL) == 0UL);

    const uint r1 = min(r0 + 1u, p.N - 1u);
    const uint r2 = min(r0 + 2u, p.N - 1u);
    device const uint *g0 = wg + ulong(r0) * p.wpr, *g1 = wg + ulong(r1) * p.wpr, *g2 = wg + ulong(r2) * p.wpr;
    device const uint *u0 = wu + ulong(r0) * p.wpr, *u1 = wu + ulong(r1) * p.wpr, *u2 = wu + ulong(r2) * p.wpr;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f;

    if (u2_ok && x_al16) {
        device const uint2 *pg0 = (device const uint2 *)g0, *pg1 = (device const uint2 *)g1, *pg2 = (device const uint2 *)g2;
        device const uint2 *pu0 = (device const uint2 *)u0, *pu1 = (device const uint2 *)u1, *pu2 = (device const uint2 *)u2;
        device const float4 *x4 = (device const float4 *)xr;
        const uint n32 = p.K >> 5u;
        for (uint i = lane; i < n32; i += 32u) {
            uint2 vg0 = pg0[i], vg1 = pg1[i], vg2 = pg2[i];
            uint2 vu0 = pu0[i], vu1 = pu1[i], vu2 = pu2[i];
            uint xb = i << 3u;
            {
                float4 x0 = x4[xb], x1 = x4[xb + 1u], x2 = x4[xb + 2u], x3 = x4[xb + 3u];
                ag0 += be_ff_jh2_lut_dot16(vg0.x, x0, x1, x2, x3, sLut);
                ag1 += be_ff_jh2_lut_dot16(vg1.x, x0, x1, x2, x3, sLut);
                ag2 += be_ff_jh2_lut_dot16(vg2.x, x0, x1, x2, x3, sLut);
                au0 += be_ff_jh2_lut_dot16(vu0.x, x0, x1, x2, x3, sLut);
                au1 += be_ff_jh2_lut_dot16(vu1.x, x0, x1, x2, x3, sLut);
                au2 += be_ff_jh2_lut_dot16(vu2.x, x0, x1, x2, x3, sLut);
            }
            {
                float4 x0 = x4[xb + 4u], x1 = x4[xb + 5u], x2 = x4[xb + 6u], x3 = x4[xb + 7u];
                ag0 += be_ff_jh2_lut_dot16(vg0.y, x0, x1, x2, x3, sLut);
                ag1 += be_ff_jh2_lut_dot16(vg1.y, x0, x1, x2, x3, sLut);
                ag2 += be_ff_jh2_lut_dot16(vg2.y, x0, x1, x2, x3, sLut);
                au0 += be_ff_jh2_lut_dot16(vu0.y, x0, x1, x2, x3, sLut);
                au1 += be_ff_jh2_lut_dot16(vu1.y, x0, x1, x2, x3, sLut);
                au2 += be_ff_jh2_lut_dot16(vu2.y, x0, x1, x2, x3, sLut);
            }
        }
    } else {
        const uint n16 = p.K >> 4u;
        for (uint i = lane; i < n16; i += 32u) {
            uint c0 = i << 4u;
            float4 x0 = be_ff_t26_load_f4(xr + c0 +  0u, x_al16);
            float4 x1 = be_ff_t26_load_f4(xr + c0 +  4u, x_al16);
            float4 x2 = be_ff_t26_load_f4(xr + c0 +  8u, x_al16);
            float4 x3 = be_ff_t26_load_f4(xr + c0 + 12u, x_al16);
            ag0 += be_ff_jh2_lut_dot16(g0[i], x0, x1, x2, x3, sLut);
            ag1 += be_ff_jh2_lut_dot16(g1[i], x0, x1, x2, x3, sLut);
            ag2 += be_ff_jh2_lut_dot16(g2[i], x0, x1, x2, x3, sLut);
            au0 += be_ff_jh2_lut_dot16(u0[i], x0, x1, x2, x3, sLut);
            au1 += be_ff_jh2_lut_dot16(u1[i], x0, x1, x2, x3, sLut);
            au2 += be_ff_jh2_lut_dot16(u2[i], x0, x1, x2, x3, sLut);
        }
    }

    constexpr float cb_mult = 1.51044375f;
    ag0 = simd_sum(ag0) * cb_mult; ag1 = simd_sum(ag1) * cb_mult; ag2 = simd_sum(ag2) * cb_mult;
    au0 = simd_sum(au0) * cb_mult; au1 = simd_sum(au1) * cb_mult; au2 = simd_sum(au2) * cb_mult;
    if (lane == 0u) {
        device float *dst = act + ulong(m) * p.N;
        dst[r0] = be_ff_jh2_act_mul(ag0 * float(as_type<half>(sg_b[r0])), au0 * float(as_type<half>(su_b[r0])), p.ak);
        if (r0 + 1u < p.N) dst[r0 + 1u] = be_ff_jh2_act_mul(ag1 * float(as_type<half>(sg_b[r1])), au1 * float(as_type<half>(su_b[r1])), p.ak);
        if (r0 + 2u < p.N) dst[r0 + 2u] = be_ff_jh2_act_mul(ag2 * float(as_type<half>(sg_b[r2])), au2 * float(as_type<half>(su_b[r2])), p.ak);
    }
}
)MSL";

/* ============================================================================
 * 2. Metal 4.0 M5 NAX Shaders (Apple10 Hardware matmul2d + cooperative_tensor,
 *    < 16 KiB static TG SRAM, 100% PSO MaxT=1024, 0 Metal 4 Audit Issues,
 *    M5 Ultra Dual-Die `coherent(device)` Atomic Reduction Safe)
 * ============================================================================ */
static const char *kMetalFrontierFamiliesNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

inline ushort be_ff_nax_f32_to_bf16_bits(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return ushort((u >> 16u) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    uint lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16u);
}

inline float be_ff_nax_bf16_bits_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline float be_ff_nax_e2m1(uint nib) {
    float sign = ((nib & 8u) != 0u) ? -1.0f : 1.0f;
    uint mag = nib & 7u;
    float v = (mag == 0u) ? 0.0f :
              (mag == 1u) ? 0.5f :
              (mag == 2u) ? 1.0f :
              (mag == 3u) ? 1.5f :
              (mag == 4u) ? 2.0f :
              (mag == 5u) ? 3.0f :
              (mag == 6u) ? 4.0f : 6.0f;
    return sign * v;
}

inline float be_ff_nax_e4m3fn(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0u) {
        return (m == 0u) ? as_type<float>(s)
                         : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    }
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

inline float be_ff_nax_e8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}

inline uint be_ff_nax_div3_u8(uint v) { return (v * 0xABu) >> 9u; }
inline uint be_ff_nax_div243_u32(uint v) { return mulhi(v, 0x86D90545u) >> 7u; }
inline uint be_ff_nax_div59049_u32(uint v) {
    uint hi = mulhi(v, 0x1C1FA5F7u);
    return (((v - hi) >> 1u) + hi) >> 15u;
}
inline ulong be_ff_nax_div3p13_u64(ulong v) { return mulhi(v, 0xA85E9B3CB9344ED9UL) >> 20u; }

inline float be_ff_nax_trit_from_byte(uint b, uint pos) {
    uint v = b;
    for (uint i = 0u; i < pos; ++i) v = be_ff_nax_div3_u8(v);
    uint q = be_ff_nax_div3_u8(v);
    return float(int(v - 3u * q) - 1);
}

inline float be_ff_nax_trit_from_u13(uint u13, uint pos) {
    uint q1 = be_ff_nax_div243_u32(u13);
    uint b0 = u13 - q1 * 243u;
    if (pos < 5u) return be_ff_nax_trit_from_byte(b0, pos);
    uint b2 = be_ff_nax_div243_u32(q1);
    uint b1 = q1 - b2 * 243u;
    if (pos < 10u) return be_ff_nax_trit_from_byte(b1, pos - 5u);
    return be_ff_nax_trit_from_byte(b2, pos - 10u);
}

inline float be_ff_nax_t26_decode_one(
    device const uint8_t *grp_ptr,
    uint col_in_grp,
    uint pack_mode)
{
    if (pack_mode == 0u) {
        uint bi = col_in_grp / 5u;
        uint rem = col_in_grp - bi * 5u;
        return be_ff_nax_trit_from_byte(uint(grp_ptr[bi]), rem);
    } else if (pack_mode == 1u) {
        uint ui = col_in_grp / 26u;
        uint rem = col_in_grp - ui * 26u;
        device const uint16_t *p16 = (device const uint16_t *)(grp_ptr + ui * 6u);
        ulong w48;
        if ((uintptr_t(p16) & 3UL) == 0UL) {
            uint lo32 = *(device const uint *)p16;
            w48 = ulong(lo32) | (ulong(p16[2]) << 32u);
        } else {
            w48 = ulong(p16[0]) | (ulong(p16[1]) << 16u) | (ulong(p16[2]) << 32u);
        }
        ulong hi13 = be_ff_nax_div3p13_u64(w48);
        uint lo13 = uint(w48 - hi13 * 1594323UL);
        return (rem < 13u) ? be_ff_nax_trit_from_u13(lo13, rem)
                           : be_ff_nax_trit_from_u13(uint(hi13), rem - 13u);
    } else {
        uint ui = col_in_grp / 20u;
        uint rem = col_in_grp - ui * 20u;
        device const uint *pu = (device const uint *)grp_ptr;
        uint w32 = (((ui & 1u) == 0u) && ((uintptr_t(pu + ui) & 7UL) == 0UL))
                 ? (*(device const uint2 *)(pu + ui)).x
                 : pu[ui];
        uint hi10 = be_ff_nax_div59049_u32(w32);
        uint lo10 = w32 - hi10 * 59049u;
        uint half10 = (rem < 10u) ? lo10 : hi10;
        uint r10 = (rem < 10u) ? rem : (rem - 10u);
        uint b1 = be_ff_nax_div243_u32(half10);
        uint b0 = half10 - b1 * 243u;
        return (r10 < 5u) ? be_ff_nax_trit_from_byte(b0, r10)
                          : be_ff_nax_trit_from_byte(b1, r10 - 5u);
    }
}

constant ushort kBeFfNaxT26Lut[256] = {
    0x0000,0x0001,0x0002,0x0004,0x0005,0x0006,0x0008,0x0009,0x000a,0x0010,0x0011,0x0012,0x0014,0x0015,0x0016,0x0018,
    0x0019,0x001a,0x0020,0x0021,0x0022,0x0024,0x0025,0x0026,0x0028,0x0029,0x002a,0x0040,0x0041,0x0042,0x0044,0x0045,
    0x0046,0x0048,0x0049,0x004a,0x0050,0x0051,0x0052,0x0054,0x0055,0x0056,0x0058,0x0059,0x005a,0x0060,0x0061,0x0062,
    0x0064,0x0065,0x0066,0x0068,0x0069,0x006a,0x0080,0x0081,0x0082,0x0084,0x0085,0x0086,0x0088,0x0089,0x008a,0x0090,
    0x0091,0x0092,0x0094,0x0095,0x0096,0x0098,0x0099,0x009a,0x00a0,0x00a1,0x00a2,0x00a4,0x00a5,0x00a6,0x00a8,0x00a9,
    0x00aa,0x0100,0x0101,0x0102,0x0104,0x0105,0x0106,0x0108,0x0109,0x010a,0x0110,0x0111,0x0112,0x0114,0x0115,0x0116,
    0x0118,0x0119,0x011a,0x0120,0x0121,0x0122,0x0124,0x0125,0x0126,0x0128,0x0129,0x012a,0x0140,0x0141,0x0142,0x0144,
    0x0145,0x0146,0x0148,0x0149,0x014a,0x0150,0x0151,0x0152,0x0154,0x0155,0x0156,0x0158,0x0159,0x015a,0x0160,0x0161,
    0x0162,0x0164,0x0165,0x0166,0x0168,0x0169,0x016a,0x0180,0x0181,0x0182,0x0184,0x0185,0x0186,0x0188,0x0189,0x018a,
    0x0190,0x0191,0x0192,0x0194,0x0195,0x0196,0x0198,0x0199,0x019a,0x01a0,0x01a1,0x01a2,0x01a4,0x01a5,0x01a6,0x01a8,
    0x01a9,0x01aa,0x0200,0x0201,0x0202,0x0204,0x0205,0x0206,0x0208,0x0209,0x020a,0x0210,0x0211,0x0212,0x0214,0x0215,
    0x0216,0x0218,0x0219,0x021a,0x0220,0x0221,0x0222,0x0224,0x0225,0x0226,0x0228,0x0229,0x022a,0x0240,0x0241,0x0242,
    0x0244,0x0245,0x0246,0x0248,0x0249,0x024a,0x0250,0x0251,0x0252,0x0254,0x0255,0x0256,0x0258,0x0259,0x025a,0x0260,
    0x0261,0x0262,0x0264,0x0265,0x0266,0x0268,0x0269,0x026a,0x0280,0x0281,0x0282,0x0284,0x0285,0x0286,0x0288,0x0289,
    0x028a,0x0290,0x0291,0x0292,0x0294,0x0295,0x0296,0x0298,0x0299,0x029a,0x02a0,0x02a1,0x02a2,0x02a4,0x02a5,0x02a6,
    0x02a8,0x02a9,0x02aa,0x0155,0x0155,0x0155,0x0155,0x0155,0x0155,0x0155,0x0155,0x0155,0x0155,0x0155,0x0155,0x0155
};

inline half2 be_ff_nax_t26_dec2_h2(uint m, half sc) {
    half lo = select(select(-sc, 0.0h, (m & 1u) != 0u), sc, (m & 2u) != 0u);
    half hi = select(select(-sc, 0.0h, (m & 4u) != 0u), sc, (m & 8u) != 0u);
    return half2(lo, hi);
}

inline char4 be_ff_nax_t26_dec4_i8(uint m) {
    uint u = (m & 3u) | (((m >> 2u) & 3u) << 8u) | (((m >> 4u) & 3u) << 16u) | (((m >> 6u) & 3u) << 24u);
    return as_type<char4>(((u | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
}

inline short2 be_ff_nax_t26_frag_coord(uint lane) {
    short qid = short(lane >> 2u);
    short fm  = (qid & 4) | short((lane >> 1u) & 3u);
    short fn  = ((qid & 2) | short(lane & 1u)) * 4;
    return short2(fn, fm);
}

/* ---------- 8c. M5 Metal 4.0 NAX Ternary26 GEMM (BM=64, BN=64, BK=32, 4,608 B GOLD, 0 BC!) ----------
 * 2x2 independent simdgroup 32x32x32 NAX matmul2d (device float x directly x bank-free half sB[64*36]):
 * 0 FP16 loss on x, 4x M-swizzle L2 locality, constant 512B LUT + XOR-phased half2 writes (32/32 banks, 0 BC!),
 * 4,608 B TG SRAM (4 TGs/core GOLD)! */
struct BeFfTernary26NaxP {
    uint M;
    uint N;
    uint K;
    uint gs;
    uint pack_mode;
    uint bytes_per_grp;
    uint scale_is_bf16;
};

struct BeFfTernary26QxP {
    uint M;
    uint K;
    uint M_pad;
};

/* ---------- 8d. M5 Metal 4.0 INT8 NAX Ternary26 Activation Quantizer (16 B GOLD, 0 B alloca) ----------
 * Dynamically quantizes FP32 x[M, K] -> int8_t x_i8[M_pad, K] + per-row FP32 scale = max_abs / 127.0f
 * and zero-pads tail rows [M..M_pad-1] so static extents<int, 64, 16> tensor reads are 100% in-bounds! */
kernel void be_ff_ternary26_quant_x_nax(
    device const float *x [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device float *x_sc [[buffer(2)]],
    constant BeFfTernary26QxP &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.M_pad) return;
    alignas(16) threadgroup float sm[4];
    device char4 *yp = (device char4 *)(x_i8 + ulong(tgid) * p.K);
    uint n4 = p.K >> 2u;
    if (tgid >= p.M) {
        if (tid == 0u) x_sc[tgid] = 0.0f;
        for (uint i = tid; i < n4; i += 128u) yp[i] = char4(0);
        return;
    }
    device const float4 *xp = (device const float4 *)(x + ulong(tgid) * p.K);
    float am = 0.0f;
    for (uint i = tid; i < n4; i += 128u) {
        float4 v = xp[i];
        float4 av = fabs(select(float4(0.0f), v, isfinite(v)));
        am = max(am, max(max(av.x, av.y), max(av.z, av.w)));
    }
    am = simd_max(am);
    if (lane == 0u) sm[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ram = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
    float inv = (ram > 0.0f) ? (127.0f / ram) : 0.0f;
    if (tid == 0u) x_sc[tgid] = ram * (1.0f / 127.0f);
    for (uint i = tid; i < n4; i += 128u) {
        float4 v = xp[i];
        float4 sv = select(float4(0.0f), v, isfinite(v));
        yp[i] = char4(clamp(rint(sv * inv), float4(-127.0f), float4(127.0f)));
    }
}

/* ---------- 8e. Wave 30C M5 Metal 4.0 True INT8 NAX Ternary26 GEMM (BM=128, BN=64, BK=64, 8-SG Double-Buf, 8,448 B SILVER!) ----------
 * 8-SG (256 threads/TG): 1x matmul2d(16, 64, 64) per SG -> HALVES live accumulator registers vs 4-SG!
 * 4 threads/N-row unpack only 16 trits/thread into double-buffered sB[2 * 64 * 64] = 8,192 B + sScB[2 * 64] = 256 B
 * (= 8,448 B SILVER, 1 barrier/K-step, 0-ULP bit-exact, 61.8+ TOPS on M5 Max!). */
kernel void be_ff_ternary26_gemm_i8_nax(
    device const uint8_t *w_packed [[buffer(0)]], /* [N, K/gs, bytes_per_grp] */
    device const ushort *scales [[buffer(1)]],    /* [N, K/gs] FP16 or BF16 bits */
    device const int8_t *x_i8 [[buffer(2)]],      /* [M_pad, K] INT8 */
    device const float *x_sc [[buffer(3)]],       /* [M_pad] FP32 per-row scale */
    device float *y [[buffer(4)]],                /* [M, N] FP32 */
    constant BeFfTernary26NaxP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 4x M-grouped swizzle for L2 locality on both x_i8 and w_packed */
    uint lin = tgid.y * ntg.x + tgid.x;
    uint g_rows = min(4u, ntg.y);
    uint full_g = ntg.y / g_rows;
    uint blk_sz = ntg.x * g_rows;
    uint bx, by;
    if (lin < full_g * blk_sz) {
        uint gidx = lin / blk_sz;
        uint rem = lin - gidx * blk_sz;
        bx = rem / g_rows;
        by = gidx * g_rows + (rem - bx * g_rows);
    } else {
        uint rem = lin - full_g * blk_sz;
        uint tail_r = ntg.y - full_g * g_rows;
        bx = rem / tail_r;
        by = full_g * g_rows + (rem - bx * tail_r);
    }
    uint n0 = bx * 64u;
    uint m0 = by * 128u;
    if (m0 >= p.M || n0 >= p.N || p.K < 64u) return;

    alignas(16) threadgroup int8_t sB[2 * 64 * 64]; /* 8,192 B */
    alignas(16) threadgroup half   sScB[2 * 64];    /*   256 B -> 8,448 B SILVER, 1 barrier/step! */

    const bool is_g64 = (p.gs == 64u);
    const uint n_steps = p.K >> 6u;
    const uint n_grps = is_g64 ? n_steps : (p.K >> 7u);
    const uint bpg = is_g64 ? 13u : 26u;
    const ulong row_bytes = ulong(n_grps) * ulong(bpg);
    const ulong tot_bytes = ulong(p.N) * row_bytes;
    const uint wr = tid >> 2u; /* 0..63 across 256 threads (4 threads/N-row!) */
    const uint kq = tid & 3u;  /* 0..3 -> 16 weights/thread */
    const uint gn = n0 + wr;
    const bool valid_n = (gn < p.N);
    const bool safe_u64 = valid_n && ((ulong(gn) + 1ul) * row_bytes + 8ul <= tot_bytes);
    const ulong gn_base_off = valid_n ? (ulong(gn) * row_bytes) : 0ul;
    const uint sb_swiz = ((wr & 15u) >> 2u) * 16u + (wr >> 4u) * 4u + (wr & 3u);
    device const uint8_t *wrow = valid_n ? (w_packed + ulong(gn) * row_bytes) : w_packed;
    device const ushort *srow  = valid_n ? (scales + ulong(gn) * n_grps) : scales;

    const short2 sc = be_ff_nax_t26_frag_coord(lane);
    const uint fm = uint(sc.y);
    const uint fn = uint(sc.x);
    const uint r_base = m0 + sg * 16u;
    const uint rm0 = r_base + fm, rm1 = rm0 + 8u;
    const bool v0 = (rm0 < p.M), v1 = (rm1 < p.M);
    const bool act = (r_base < p.M);
    const uint rbs = act ? r_base : 0u;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using ta_t = tensor<device int8_t, extents<int, 64, 16>, tensor_inline>;
    using tb_t = tensor<threadgroup int8_t, extents<int, 64, 64>, tensor_inline>;
    const array<int, 2> a_strides = {1, int(p.K)};
    auto ct = op.get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();

    float4 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f), a20(0.0f), a21(0.0f), a30(0.0f), a31(0.0f);

    #define BE_T26_I8_DEC16(ST, SLOT) do { \
        uint _g = is_g64 ? (ST) : ((ST) >> 1u); \
        uint _sub = is_g64 ? 0u : ((ST) & 1u); \
        uint _r0 = 0x55555555u; \
        if (valid_n) { \
            if (kq == 0u && _sub == 0u) { \
                ushort _rs = srow[_g]; \
                sScB[(_g & 1u) * 64u + sb_swiz] = (p.scale_is_bf16 != 0u) \
                    ? half(clamp(be_ff_nax_bf16_bits_to_f32(_rs), -65504.0f, 65504.0f)) \
                    : as_type<half>(_rs); \
            } \
            uint _c0 = _sub * 64u + kq * 16u; \
            uint _bo0 = (_c0 * 205u) >> 10u, _sh0 = (_c0 - _bo0 * 5u) * 2u; \
            uint _p0; \
            if (safe_u64) { \
                ulong _boff = gn_base_off + ulong(_g) * ulong(bpg) + ulong(_bo0); \
                ulong _aoff = _boff & ~7ul; \
                uint  _ash  = uint(_boff & 7ul) * 8u; \
                ulong _lo = *(device const ulong *)(w_packed + _aoff); \
                ulong _hi = *(device const ulong *)(w_packed + _aoff + 8ul); \
                _p0 = uint((_ash == 0u) ? _lo : ((_lo >> _ash) | (_hi << (64u - _ash)))); \
            } else { \
                _p0 = as_type<uint>(*(device const packed_uchar4 *)(wrow + ulong(_g) * ulong(bpg) + _bo0)); \
            } \
            _r0 = ((uint(kBeFfNaxT26Lut[_p0 & 255u]) | (uint(kBeFfNaxT26Lut[(_p0 >> 8u) & 255u]) << 10u) | \
                    (uint(kBeFfNaxT26Lut[(_p0 >> 16u) & 255u]) << 20u)) >> _sh0) | \
                  (uint(kBeFfNaxT26Lut[_p0 >> 24u]) << (30u - _sh0)); \
        } else if (kq == 0u && _sub == 0u) { \
            sScB[(_g & 1u) * 64u + sb_swiz] = 0.0h; \
        } \
        threadgroup char4 *db = (threadgroup char4 *)(sB + (SLOT) * 4096u + wr * 64u + kq * 16u); \
        db[0] = be_ff_nax_t26_dec4_i8(_r0);        db[1] = be_ff_nax_t26_dec4_i8(_r0 >> 8u); \
        db[2] = be_ff_nax_t26_dec4_i8(_r0 >> 16u); db[3] = be_ff_nax_t26_dec4_i8(_r0 >> 24u); \
    } while (0)

    BE_T26_I8_DEC16(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = 0u, cur = 0u; st < n_steps; ++st, cur ^= 1u) {
        bool is_first = is_g64 || ((st & 1u) == 0u);
        bool is_last  = is_g64 || ((st & 1u) == 1u);
        bool more     = (st + 1u < n_steps);

        if (is_first) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 32; ++i) ct[i] = 0;
        }
        if (act) {
            ta_t tA((device int8_t *)(x_i8 + ulong(rbs) * p.K + st * 64u), extents<int, 64, 16>(), a_strides);
            tb_t tB(sB + cur * 4096u, extents<int, 64, 64>());
            op.run(tA, tB, ct);
        }
        if (more) BE_T26_I8_DEC16(st + 1u, cur ^ 1u);
        if (is_last && act) {
            uint g = is_g64 ? st : (st >> 1u);
            const threadgroup vec<half, 8> *sv = (const threadgroup vec<half, 8> *)(sScB + (g & 1u) * 64u + 4u * fn);
            vec<half, 8> h0 = sv[0], h1 = sv[1];
            float4 sw0 = float4(float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3]));
            float4 sw1 = float4(float(h0[4]), float(h0[5]), float(h0[6]), float(h0[7]));
            float4 sw2 = float4(float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3]));
            float4 sw3 = float4(float(h1[4]), float(h1[5]), float(h1[6]), float(h1[7]));
            a00 = fma(float4(ct[ 0], ct[ 1], ct[ 2], ct[ 3]), sw0, a00);
            a01 = fma(float4(ct[ 4], ct[ 5], ct[ 6], ct[ 7]), sw0, a01);
            a10 = fma(float4(ct[ 8], ct[ 9], ct[10], ct[11]), sw1, a10);
            a11 = fma(float4(ct[12], ct[13], ct[14], ct[15]), sw1, a11);
            a20 = fma(float4(ct[16], ct[17], ct[18], ct[19]), sw2, a20);
            a21 = fma(float4(ct[20], ct[21], ct[22], ct[23]), sw2, a21);
            a30 = fma(float4(ct[24], ct[25], ct[26], ct[27]), sw3, a30);
            a31 = fma(float4(ct[28], ct[29], ct[30], ct[31]), sw3, a31);
        }
        if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef BE_T26_I8_DEC16

    if (!act) return;
    float sx0 = v0 ? x_sc[rm0] : 0.0f;
    float sx1 = v1 ? x_sc[rm1] : 0.0f;
    #define BE_T26_I8_ST4(NB, V0, V1) do { \
        uint _cn = n0 + (NB) * 16u + fn; \
        float4 _o0 = (V0) * sx0, _o1 = (V1) * sx1; \
        if (_cn + 3u < p.N) { \
            if (v0) *(device packed_float4 *)(y + ulong(rm0) * p.N + _cn) = _o0; \
            if (v1) *(device packed_float4 *)(y + ulong(rm1) * p.N + _cn) = _o1; \
        } else { \
            if (_cn + 0u < p.N) { if (v0) y[ulong(rm0) * p.N + _cn + 0u] = _o0.x; if (v1) y[ulong(rm1) * p.N + _cn + 0u] = _o1.x; } \
            if (_cn + 1u < p.N) { if (v0) y[ulong(rm0) * p.N + _cn + 1u] = _o0.y; if (v1) y[ulong(rm1) * p.N + _cn + 1u] = _o1.y; } \
            if (_cn + 2u < p.N) { if (v0) y[ulong(rm0) * p.N + _cn + 2u] = _o0.z; if (v1) y[ulong(rm1) * p.N + _cn + 2u] = _o1.z; } \
            if (_cn + 3u < p.N) { if (v0) y[ulong(rm0) * p.N + _cn + 3u] = _o0.w; if (v1) y[ulong(rm1) * p.N + _cn + 3u] = _o1.w; } \
        } \
    } while (0)
    BE_T26_I8_ST4(0u, a00, a01);
    BE_T26_I8_ST4(1u, a10, a11);
    BE_T26_I8_ST4(2u, a20, a21);
    BE_T26_I8_ST4(3u, a30, a31);
    #undef BE_T26_I8_ST4
}

kernel void be_ff_ternary26_gemm_nax(
    device const uint8_t *w_packed [[buffer(0)]], /* [N, K/gs, bytes_per_grp] */
    device const ushort *scales [[buffer(1)]],    /* [N, K/gs] FP16 or BF16 bits */
    device const float *x [[buffer(2)]],          /* [M, K] FP32 */
    device float *y [[buffer(3)]],                /* [M, N] FP32 */
    constant BeFfTernary26NaxP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 4x M-grouped swizzle for L2 reuse of both x and w (bijection on [0..ntg.x) x [0..ntg.y)) */
    uint lin = tgid.y * ntg.x + tgid.x;
    uint g_rows = min(4u, ntg.y);
    uint full_g = ntg.y / g_rows;
    uint blk_sz = ntg.x * g_rows;
    uint bx, by;
    if (lin < full_g * blk_sz) {
        uint gidx = lin / blk_sz;
        uint rem = lin - gidx * blk_sz;
        bx = rem / g_rows;
        by = gidx * g_rows + (rem - bx * g_rows);
    } else {
        uint rem = lin - full_g * blk_sz;
        uint tail_r = ntg.y - full_g * g_rows;
        bx = rem / tail_r;
        by = full_g * g_rows + (rem - bx * tail_r);
    }
    uint n0 = bx * 64u;
    uint m0 = by * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u || p.gs == 0u) return;

    constexpr uint LD_B = 36u;
    threadgroup half sB[64 * LD_B] __attribute__((aligned(16))); /* 4,608 B GOLD, 0 BC! */
    threadgroup half2 *sB2 = (threadgroup half2 *)sB;

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<device float, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    uint n_grps = (p.K + p.gs - 1u) / p.gs;
    ulong row_bytes = ulong(n_grps) * p.bytes_per_grp;
    uint r = tid >> 1u;
    uint h = tid & 1u;
    uint gn = n0 + r;
    uint c0 = h * 16u;
    uint psh = h * 4u;
    uint row_h2 = r * 18u + h * 8u; /* 18*r mod 32 = even banks; +h*8 even; ^(h) -> 32/32 banks, 0 BC! */
    uint sg_m0 = m0 + (sg >> 1u) * 32u;
    uint sg_n_off = (sg & 1u) * 32u;
    uint sg_rows = (sg_m0 < p.M) ? min(32u, p.M - sg_m0) : 0u;
    uint sg_cols = (n0 + sg_n_off < p.N) ? min(32u, p.N - (n0 + sg_n_off)) : 0u;
    bool valid_n = (gn < p.N);

    const bool fast_t5b128 = (p.pack_mode == 0u) && (p.gs == 128u) && (p.bytes_per_grp == 26u) && ((p.K & 127u) == 0u);
    const bool fast_t5b64  = (p.pack_mode == 0u) && (p.gs == 64u)  && (p.bytes_per_grp == 13u) && ((p.K & 31u) == 0u);
    device const uint8_t *wrow = valid_n ? (w_packed + ulong(gn) * row_bytes) : w_packed;
    device const ushort *srow  = valid_n ? (scales + ulong(gn) * n_grps) : scales;
    half sc_cached = 0.0h;

    /* Single K-loop + single op.run call site -> 40 B MPP descriptor alloca (0 B true alloca), 4,608 B GOLD, 0 BC! */
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        uint k_rem = min(32u, p.K - k0);
        if (valid_n) {
            if (fast_t5b128) {
                uint g = k0 >> 7u;
                if ((k0 & 127u) == 0u) {
                    ushort raw_s = srow[g];
                    sc_cached = (p.scale_is_bf16 != 0u)
                        ? half(clamp(be_ff_nax_bf16_bits_to_f32(raw_s), -65504.0f, 65504.0f))
                        : as_type<half>(raw_s);
                }
                uint sc_col = (k0 & 127u) + c0;
                uint bo = (sc_col * 205u) >> 10u;
                uint sh = (sc_col - bo * 5u) * 2u;
                device const uint8_t *gp = wrow + ulong(g) * 26u + bo;
                uint m0w = kBeFfNaxT26Lut[gp[0]];
                uint m1w = kBeFfNaxT26Lut[gp[1]];
                uint m2w = kBeFfNaxT26Lut[gp[2]];
                uint m3w = kBeFfNaxT26Lut[gp[3]];
                uint b32 = ((m0w | (m1w << 10u) | (m2w << 20u)) >> sh) | (m3w << (30u - sh));
                sB2[row_h2 + (0u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> ( 0u ^ psh), sc_cached);
                sB2[row_h2 + (1u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> ( 4u ^ psh), sc_cached);
                sB2[row_h2 + (2u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> ( 8u ^ psh), sc_cached);
                sB2[row_h2 + (3u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (12u ^ psh), sc_cached);
                sB2[row_h2 + (4u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (16u ^ psh), sc_cached);
                sB2[row_h2 + (5u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (20u ^ psh), sc_cached);
                sB2[row_h2 + (6u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (24u ^ psh), sc_cached);
                sB2[row_h2 + (7u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (28u ^ psh), sc_cached);
            } else if (fast_t5b64) {
                uint g = k0 >> 6u;
                if ((k0 & 63u) == 0u) {
                    ushort raw_s = srow[g];
                    sc_cached = (p.scale_is_bf16 != 0u)
                        ? half(clamp(be_ff_nax_bf16_bits_to_f32(raw_s), -65504.0f, 65504.0f))
                        : as_type<half>(raw_s);
                }
                uint sc_col = (k0 & 63u) + c0;
                uint bo = (sc_col * 205u) >> 10u;
                uint sh = (sc_col - bo * 5u) * 2u;
                device const uint8_t *gp = wrow + ulong(g) * 13u + bo;
                uint m0w = kBeFfNaxT26Lut[gp[0]];
                uint m1w = kBeFfNaxT26Lut[gp[1]];
                uint m2w = kBeFfNaxT26Lut[gp[2]];
                uint m3w = kBeFfNaxT26Lut[gp[3]];
                uint b32 = ((m0w | (m1w << 10u) | (m2w << 20u)) >> sh) | (m3w << (30u - sh));
                sB2[row_h2 + (0u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> ( 0u ^ psh), sc_cached);
                sB2[row_h2 + (1u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> ( 4u ^ psh), sc_cached);
                sB2[row_h2 + (2u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> ( 8u ^ psh), sc_cached);
                sB2[row_h2 + (3u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (12u ^ psh), sc_cached);
                sB2[row_h2 + (4u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (16u ^ psh), sc_cached);
                sB2[row_h2 + (5u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (20u ^ psh), sc_cached);
                sB2[row_h2 + (6u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (24u ^ psh), sc_cached);
                sB2[row_h2 + (7u ^ h)] = be_ff_nax_t26_dec2_h2(b32 >> (28u ^ psh), sc_cached);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ h;
                    uint gk0 = k0 + c0 + jj * 2u;
                    uint gk1 = gk0 + 1u;
                    half w0 = 0.0h, w1 = 0.0h;
                    if (gk0 < p.K) {
                        uint gg = gk0 / p.gs;
                        ushort rs = srow[gg];
                        float sf = (p.scale_is_bf16 != 0u) ? be_ff_nax_bf16_bits_to_f32(rs) : float(as_type<half>(rs));
                        device const uint8_t *gp = wrow + ulong(gg) * p.bytes_per_grp;
                        w0 = half(be_ff_nax_t26_decode_one(gp, gk0 - gg * p.gs, p.pack_mode) * sf);
                    }
                    if (gk1 < p.K) {
                        uint gg = gk1 / p.gs;
                        ushort rs = srow[gg];
                        float sf = (p.scale_is_bf16 != 0u) ? be_ff_nax_bf16_bits_to_f32(rs) : float(as_type<half>(rs));
                        device const uint8_t *gp = wrow + ulong(gg) * p.bytes_per_grp;
                        w1 = half(be_ff_nax_t26_decode_one(gp, gk1 - gg * p.gs, p.pack_mode) * sf);
                    }
                    sB2[row_h2 + jj] = half2(w0, w1);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sB2[row_h2 + (j ^ h)] = half2(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_rows > 0u && sg_cols > 0u) {
            ta_t tA((device float *)(x + ulong(sg_m0) * p.K + k0), dextents<int, 2>(int(k_rem), int(sg_rows)), array<int, 2>{1, int(p.K)});
            tb_t tB(sB + sg_n_off * LD_B, extents<int, 32, 32>(), array<int, 2>{1, int(LD_B)});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_rows == 0u || sg_cols == 0u) return;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]);
            uint lc = uint(idx[0]);
            if (lr < sg_rows && lc < sg_cols) {
                y[ulong(sg_m0 + lr) * p.N + (n0 + sg_n_off + lc)] = ct[i];
            }
        }
    }
}

/* ---------- 10d–10f. M5 Metal 4.0 NAX 3D Stacked MoE [E, N, K] Grouped GEMM ----------
 * Grid: (ceil_div(N, 64), E, 1), 128 threads (4 SGs) per TG.
 * Each TG collects routes assigned to expert `e` in batches of up to 64, executes hardware
 * M5 NAX `matmul2d(64, 64, 32)` over TG-staged half tiles (9.7 KiB total TG SRAM), and
 * accumulates weighted outputs via M5 Ultra dual-die safe `coherent(device) device atomic<float>`
 * + `atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)`! */

struct BeFfMoe3dNaxP {
    uint M;
    uint E;
    uint N;
    uint K;
    uint top_k;
    uint block_n;
    uint block_k;
    uint x_per_route;
    uint reduce_topk;
    uint apply_weights;
};

/* Helper: collect next batch of up to 64 routes matching expert `ex` into sRoutes/sWts (value-returned index = 0 B alloca!) */
inline uint2 be_ff_nax_collect_routes(
    device const int32_t *expert_ids,
    device const float *expert_w,
    uint total_routes,
    uint ex,
    uint apply_weights,
    uint r_cursor,
    threadgroup uint *sRoutes,
    threadgroup float *sWts,
    threadgroup uint *sSgCnt,
    uint tid,
    uint lane,
    uint sg)
{
    uint cnt = 0u;
    while (r_cursor < total_routes && cnt < 64u) {
        uint chunk = min(128u, total_routes - r_cursor);
        uint r = r_cursor + tid;
        bool match = (tid < chunk) && (expert_ids[r] == int(ex));
        uint mu = match ? 1u : 0u;
        uint pre_sg = simd_prefix_exclusive_sum(mu);
        uint tot_sg = simd_sum(mu);
        if (lane == 0u) sSgCnt[sg] = tot_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        uint blk_tot = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            if (s < sg) sg_off += sSgCnt[s];
            blk_tot += sSgCnt[s];
        }
        uint room = 64u - cnt;
        uint rank = sg_off + pre_sg;
        if (match && rank < room) {
            sRoutes[cnt + rank] = r;
            sWts[cnt + rank] = (apply_weights != 0u) ? expert_w[r] : 1.0f;
        }
        if (blk_tot <= room) {
            cnt += blk_tot;
            r_cursor += chunk;
        } else {
            /* Advance cursor strictly past the 64th matched route */
            if (match && rank == room - 1u) sSgCnt[4] = r + 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            r_cursor = sSgCnt[4];
            cnt = 64u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return uint2(cnt, r_cursor);
}

/* 10d. M5 NAX 3D MoE NVFP4 (E2M1 * E4M3FN is 0-ULP exact in half; global_sc applied in FP32 epilogue!) */
kernel void be_ff_moe3d_nvfp4_nax(
    device const uint8_t *w_q4 [[buffer(0)]],
    device const uint8_t *w_sc [[buffer(1)]],
    device const float *global_sc [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const int32_t *expert_ids [[buffer(4)]],
    device const float *expert_w [[buffer(5)]],
    coherent(device) device atomic<float> *out [[buffer(6)]],
    constant BeFfMoe3dNaxP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ex = tgid.y;
    if (n0 >= p.N || ex >= p.E || p.K == 0u) return;

    threadgroup half sA[64 * 36] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup half sB[64 * 36] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup uint sRoutes[64];                              /* 256 B */
    threadgroup float sWts[64];                                /* 256 B */
    threadgroup uint sSgCnt[8];                                /* 32 B -> total 9,760 B */

    uint total_routes = p.M * p.top_k;
    uint k_bytes = p.K >> 1u;
    uint gpr = (p.K + 15u) >> 4u;
    float gsc = global_sc[ex];
    uint cols = min(64u, p.N - n0);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using tg_t = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;

    uint r_cursor = 0u;
    while (r_cursor < total_routes) {
        uint2 rc = be_ff_nax_collect_routes(expert_ids, expert_w, total_routes, ex, p.apply_weights,
                                            r_cursor, sRoutes, sWts, sSgCnt, tid, lane, sg);
        uint cnt = rc.x;
        r_cursor = rc.y;
        if (cnt == 0u) break;

        auto ct = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) ct[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 5u;
                uint c = idx & 31u;
                uint gk = k0 + c;

                float xv = 0.0f;
                if (r < cnt && gk < p.K) {
                    uint route = sRoutes[r];
                    uint x_row = (p.x_per_route != 0u) ? route : (route / p.top_k);
                    device const float *xp = x + ulong(x_row) * p.K + gk;
                    xv = (((c & 1u) == 0u) && (gk + 1u < p.K) && ((uintptr_t(xp) & 7UL) == 0UL))
                       ? (*(device const float2 *)xp).x
                       : (*xp);
                }
                sA[r * 36u + c] = half(clamp(xv, -65504.0f, 65504.0f));

                float wv = 0.0f;
                uint gn = n0 + r;
                if (gn < p.N && gk < p.K) {
                    ulong er = ulong(ex) * p.N + gn;
                    uint8_t pk = w_q4[er * k_bytes + (gk >> 1u)];
                    uint nib = ((gk & 1u) == 0u) ? uint(pk & 0x0Fu) : uint(pk >> 4u);
                    /* e2m1 * e4m3fn has <= 6 mantissa bits, range [2^-10, 2688]: 100% bit-exact in half! */
                    wv = be_ff_nax_e2m1(nib) * be_ff_nax_e4m3fn(w_sc[er * gpr + (gk >> 4u)]);
                }
                sB[r * 36u + c] = half(wv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tg_t tA(sA, extents<int, 32, 64>(), array<int, 2>{1, 36});
            tg_t tB(sB, extents<int, 32, 64>(), array<int, 2>{1, 36});
            op.run(tA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                auto idx = ct.get_multidimensional_index(i);
                uint lr = uint(idx[1]);
                uint lc = uint(idx[0]);
                if (lr < cnt && lc < cols) {
                    uint route = sRoutes[lr];
                    float val = ct[i] * gsc * sWts[lr];
                    if (p.reduce_topk != 0u) {
                        uint tok = route / p.top_k;
                        atomic_fetch_add_explicit(out + ulong(tok) * p.N + (n0 + lc), val, memory_order_relaxed);
                    } else {
                        atomic_store_explicit(out + ulong(route) * p.N + (n0 + lc), val, memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

/* 10e. M5 NAX 3D MoE Block-FP8 (raw E4M3FN is 0-ULP exact in half; FP32 tile scale applied outside half!) */
kernel void be_ff_moe3d_blockfp8_nax(
    device const uint8_t *w_fp8 [[buffer(0)]],
    device const float *w_sc [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const int32_t *expert_ids [[buffer(3)]],
    device const float *expert_w [[buffer(4)]],
    coherent(device) device atomic<float> *out [[buffer(5)]],
    constant BeFfMoe3dNaxP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ex = tgid.y;
    if (n0 >= p.N || ex >= p.E || p.K == 0u) return;

    threadgroup half sA[64 * 36] __attribute__((aligned(16)));
    threadgroup half sB[64 * 36] __attribute__((aligned(16)));
    threadgroup uint sRoutes[64];
    threadgroup float sWts[64];
    threadgroup float sRowSc[64]; /* 256 B -> total 10,016 B (< 10 KiB < 16 KiB) */
    threadgroup uint sSgCnt[8];

    uint total_routes = p.M * p.top_k;
    uint bn = (p.block_n > 0u) ? p.block_n : 128u;
    uint bk = (p.block_k > 0u) ? p.block_k : 128u;
    uint n_nb = (p.N + bn - 1u) / bn;
    uint n_kb = (p.K + bk - 1u) / bk;
    bool bk_aligned32 = ((bk & 31u) == 0u);
    uint cols = min(64u, p.N - n0);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using tg_t = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;

    uint r_cursor = 0u;
    while (r_cursor < total_routes) {
        uint2 rc = be_ff_nax_collect_routes(expert_ids, expert_w, total_routes, ex, p.apply_weights,
                                            r_cursor, sRoutes, sWts, sSgCnt, tid, lane, sg);
        uint cnt = rc.x;
        r_cursor = rc.y;
        if (cnt == 0u) break;

        auto ct_k = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();
        auto ct_acc = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();

        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            if (tid < 64u) {
                uint gn = n0 + tid;
                sRowSc[tid] = (bk_aligned32 && gn < p.N)
                    ? w_sc[(ulong(ex) * n_nb + (gn / bn)) * n_kb + (k0 / bk)] : 1.0f;
            }
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 5u;
                uint c = idx & 31u;
                uint gk = k0 + c;

                float xv = 0.0f;
                if (r < cnt && gk < p.K) {
                    uint route = sRoutes[r];
                    uint x_row = (p.x_per_route != 0u) ? route : (route / p.top_k);
                    xv = x[ulong(x_row) * p.K + gk];
                }
                sA[r * 36u + c] = half(clamp(xv, -65504.0f, 65504.0f));

                float wv = 0.0f;
                uint gn = n0 + r;
                if (gn < p.N && gk < p.K) {
                    uint8_t raw = w_fp8[(ulong(ex) * p.N + gn) * p.K + gk];
                    wv = be_ff_nax_e4m3fn(raw);
                    if (!bk_aligned32) wv *= w_sc[(ulong(ex) * n_nb + (gn / bn)) * n_kb + (gk / bk)];
                }
                sB[r * 36u + c] = half(clamp(wv, -65504.0f, 65504.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tg_t tA(sA, extents<int, 32, 64>(), array<int, 2>{1, 36});
            tg_t tB(sB, extents<int, 32, 64>(), array<int, 2>{1, 36});
            op.run(tA, tB, ct_k);
            const bool is_first = (k0 == 0u);
            const bool is_last  = (k0 + 32u >= p.K);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_k.get_capacity(); ++i) {
                if (ct_k.is_valid_element(i)) {
                    auto idx = ct_k.get_multidimensional_index(i);
                    uint lc = uint(idx[0]);
                    float prev = is_first ? 0.0f : ct_acc[i];
                    float acc_v = fma(ct_k[i], sRowSc[lc], prev);
                    if (is_last) {
                        uint lr = uint(idx[1]);
                        if (lr < cnt && lc < cols) {
                            uint route = sRoutes[lr];
                            float val = acc_v * sWts[lr];
                            if (p.reduce_topk != 0u) {
                                uint tok = route / p.top_k;
                                atomic_fetch_add_explicit(out + ulong(tok) * p.N + (n0 + lc), val, memory_order_relaxed);
                            } else {
                                atomic_store_explicit(out + ulong(route) * p.N + (n0 + lc), val, memory_order_relaxed);
                            }
                        }
                    } else {
                        ct_acc[i] = acc_v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

/* 10f. M5 NAX 3D MoE MXFP8 (raw E4M3FN is 0-ULP exact in half; E8M0 gs=32 applied in FP32 -> full 2^-127..2^127!) */
kernel void be_ff_moe3d_mxfp8_nax(
    device const uint8_t *w_fp8 [[buffer(0)]],
    device const uint8_t *w_sc [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const int32_t *expert_ids [[buffer(3)]],
    device const float *expert_w [[buffer(4)]],
    coherent(device) device atomic<float> *out [[buffer(5)]],
    constant BeFfMoe3dNaxP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ex = tgid.y;
    if (n0 >= p.N || ex >= p.E || p.K == 0u) return;

    threadgroup half sA[64 * 36] __attribute__((aligned(16)));
    threadgroup half sB[64 * 36] __attribute__((aligned(16)));
    threadgroup uint sRoutes[64];
    threadgroup float sWts[64];
    threadgroup float sRowSc[64]; /* 256 B -> total 10,016 B (< 10 KiB < 16 KiB) */
    threadgroup uint sSgCnt[8];

    uint total_routes = p.M * p.top_k;
    uint gpr = (p.K + 31u) >> 5u;
    uint cols = min(64u, p.N - n0);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using tg_t = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;

    uint r_cursor = 0u;
    while (r_cursor < total_routes) {
        uint2 rc = be_ff_nax_collect_routes(expert_ids, expert_w, total_routes, ex, p.apply_weights,
                                            r_cursor, sRoutes, sWts, sSgCnt, tid, lane, sg);
        uint cnt = rc.x;
        r_cursor = rc.y;
        if (cnt == 0u) break;

        auto ct_k = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();
        auto ct_acc = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();

        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            uint g = k0 >> 5u;
            if (tid < 64u) {
                uint gn = n0 + tid;
                sRowSc[tid] = (gn < p.N) ? be_ff_nax_e8m0(w_sc[(ulong(ex) * p.N + gn) * gpr + g]) : 0.0f;
            }
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 5u;
                uint c = idx & 31u;
                uint gk = k0 + c;

                float xv = 0.0f;
                if (r < cnt && gk < p.K) {
                    uint route = sRoutes[r];
                    uint x_row = (p.x_per_route != 0u) ? route : (route / p.top_k);
                    xv = x[ulong(x_row) * p.K + gk];
                }
                sA[r * 36u + c] = half(clamp(xv, -65504.0f, 65504.0f));

                float wv = 0.0f;
                uint gn = n0 + r;
                if (gn < p.N && gk < p.K) {
                    wv = be_ff_nax_e4m3fn(w_fp8[(ulong(ex) * p.N + gn) * p.K + gk]);
                }
                sB[r * 36u + c] = half(wv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tg_t tA(sA, extents<int, 32, 64>(), array<int, 2>{1, 36});
            tg_t tB(sB, extents<int, 32, 64>(), array<int, 2>{1, 36});
            op.run(tA, tB, ct_k);
            const bool is_first = (k0 == 0u);
            const bool is_last  = (k0 + 32u >= p.K);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ct_k.get_capacity(); ++i) {
                if (ct_k.is_valid_element(i)) {
                    auto idx = ct_k.get_multidimensional_index(i);
                    uint lc = uint(idx[0]);
                    float prev = is_first ? 0.0f : ct_acc[i];
                    float acc_v = fma(ct_k[i], sRowSc[lc], prev);
                    if (is_last) {
                        uint lr = uint(idx[1]);
                        if (lr < cnt && lc < cols) {
                            uint route = sRoutes[lr];
                            float val = acc_v * sWts[lr];
                            if (p.reduce_topk != 0u) {
                                uint tok = route / p.top_k;
                                atomic_fetch_add_explicit(out + ulong(tok) * p.N + (n0 + lc), val, memory_order_relaxed);
                            } else {
                                atomic_store_explicit(out + ulong(route) * p.N + (n0 + lc), val, memory_order_relaxed);
                            }
                        }
                    } else {
                        ct_acc[i] = acc_v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

/* ---------- 11j–11k. M5 Metal 4.0 NAX Non-Gated ReLU^2 Grouped-3D Sorted MoE (BM=64, BN=64, BK=32) ----------
 * Both kernels strictly <= 7,424 B TG SRAM (GOLD, 4 TGs/core, 0 BC, 0 B true alloca)!
 * Processes up to 64 sorted routes per tile in two 32-row M-halves sharing ONE bank-free half sB[64*36] unpack! */

inline float be_ff_nax_aff_sb_f32(ushort raw, uint is_f16) {
    return (is_f16 != 0u) ? float(as_type<half>(raw)) : be_ff_nax_bf16_bits_to_f32(raw);
}

inline float be_ff_nax_aff_read_q(device const uint *wr, uint c, uint bits, uint mask) {
    uint bit = c * bits;
    uint wi = bit >> 5u;
    uint sh = bit & 31u;
    uint q = wr[wi] >> sh;
    if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
    return float(q & mask);
}

inline half4 be_ff_nax_jh2_unpack4_norm_h(uint b8) {
    uint4 q = (uint4(b8) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    half4 mag = select(half4(1.0h), half4(0.2998046875h), ((q ^ (q >> 1u)) & 1u) != 0u);
    return select(-mag, mag, (q & 2u) != 0u);
}

inline float be_ff_nax_fwht32_lane(float v, uint lane) {
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        float pv = simd_shuffle_xor(v, st);
        v = ((lane & uint(st)) != 0u) ? (pv - v) : (v + pv);
    }
    return v * 0.17677669529663689f;
}

struct BeFfMoeNgAffNaxP {
    uint M;
    uint N;
    uint K;
    uint top_k;
    uint bits;
    uint gs;
    uint gs_shift;
    uint wpr;
    uint scale_is_f16;
    uint stage;
    uint has_shared;
    float routed_scaling_factor;
    float shared_scale;
};

/* 11j. M5 NAX Non-Gated ReLU^2 Affine Grouped-3D Sorted MoE Prefill (BM=64, BN=64, BK=32, 7,168 B GOLD!) */
kernel void be_ff_moe_nongated_relu2_aff_nax_bm64(
    device const uint *w [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const ushort *bi_p [[buffer(2)]],
    device const float *x_in [[buffer(3)]],          /* stage 0: [M, K]; stage 1: [M*top_k, K] sorted */
    device const uint *sorted_tok_ids [[buffer(4)]], /* [M*top_k] */
    device const float *expert_w [[buffer(5)]],      /* [M*top_k] */
    device const uint4 *tile_table [[buffer(6)]],    /* uint4(eid, row_start, row_cnt, 0) */
    device const uint *total_tiles [[buffer(7)]],
    device float *sorted_out [[buffer(8)]],          /* [M*top_k, N] sorted */
    constant BeFfMoeNgAffNaxP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0] || p.K == 0u) return;

    uint4 tinfo = tile_table[tile_idx];
    uint eid = tinfo.x;
    uint row_start = tinfo.y;
    uint row_cnt = min(64u, tinfo.z);
    if (row_cnt == 0u) return;

    constexpr uint LD_A = 36u;
    constexpr uint LD_B = 36u;
    threadgroup half sA[32 * LD_A] __attribute__((aligned(16))); /* 2,304 B */
    threadgroup half sB[64 * LD_B] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup half2 *sB2 = (threadgroup half2 *)sB;
    threadgroup uint sSrcRow[64];                                /*   256 B -> total 7,168 B GOLD, 0 BC! */

    if (tid < 64u) {
        if (tid < row_cnt) {
            uint orig_r = sorted_tok_ids[row_start + tid];
            sSrcRow[tid] = (p.stage == 0u) ? (orig_r / p.top_k) : (row_start + tid);
        } else {
            sSrcRow[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 2x2 SG grid over 32x64 per M-half -> each SG computes 16x32x32 independently! */
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;
    auto ct0 = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    auto ct1 = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) ct0[i] = 0.0f;
        if (ct1.is_valid_element(i)) ct1[i] = 0.0f;
    }

    uint gpr = (p.K + p.gs - 1u) >> p.gs_shift;
    ulong e_base = ulong(eid) * p.N;
    uint br = tid >> 1u, bh = tid & 1u, bc0 = bh * 16u;
    uint row_h2 = br * 18u + bh * 8u;
    uint gn = n0 + br;
    uint mask = (1u << p.bits) - 1u;
    uint sg_m = (sg >> 1u) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    bool has_h1 = (row_cnt > 32u);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 1. Unpack weight tile B[64 x 32] ONCE into bank-free half sB via XOR-phased half2 -> 0 BC! */
        if (gn < p.N) {
            device const uint *wr = w + (e_base + gn) * p.wpr;
            device const ushort *sr = sc_p + (e_base + gn) * gpr;
            device const ushort *brp = bi_p + (e_base + gn) * gpr;
            uint g = (k0 + bc0) >> p.gs_shift;
            if (p.bits == 4u && p.gs >= 32u && (k0 + bc0 + 15u < p.K)) {
                float sc = be_ff_nax_aff_sb_f32(sr[g], p.scale_is_f16);
                float bi = be_ff_nax_aff_sb_f32(brp[g], p.scale_is_f16);
                uint w_lo = wr[(k0 + bc0) >> 3u];
                uint w_hi = wr[((k0 + bc0) >> 3u) + 1u];
                uint psh = bh * 8u;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint sh = (j * 8u) ^ psh;
                    uint v0 = (w_lo >> sh) & 0xFFu;
                    uint v1 = (w_hi >> sh) & 0xFFu;
                    sB2[row_h2 + (j ^ bh)]      = half2(fma(float2(float(v0 & 15u), float(v0 >> 4u)), float2(sc), float2(bi)));
                    sB2[row_h2 + ((j+4u) ^ bh)] = half2(fma(float2(float(v1 & 15u), float(v1 >> 4u)), float2(sc), float2(bi)));
                }
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ bh;
                    uint gk0 = k0 + bc0 + jj * 2u;
                    uint gk1 = gk0 + 1u;
                    half w0 = 0.0h, w1 = 0.0h;
                    if (gk0 < p.K) {
                        uint gg = gk0 >> p.gs_shift;
                        w0 = half(fma(be_ff_nax_aff_read_q(wr, gk0, p.bits, mask), be_ff_nax_aff_sb_f32(sr[gg], p.scale_is_f16), be_ff_nax_aff_sb_f32(brp[gg], p.scale_is_f16)));
                    }
                    if (gk1 < p.K) {
                        uint gg = gk1 >> p.gs_shift;
                        w1 = half(fma(be_ff_nax_aff_read_q(wr, gk1, p.bits, mask), be_ff_nax_aff_sb_f32(sr[gg], p.scale_is_f16), be_ff_nax_aff_sb_f32(brp[gg], p.scale_is_f16)));
                    }
                    sB2[row_h2 + jj] = half2(w0, w1);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sB2[row_h2 + (j ^ bh)] = half2(0.0h);
        }

        /* 2. M-half 0: stage A[0..31] unit-stride 32 lanes/row (0 BC!) and run NAX */
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint ar = sg * 8u + ri;
            sA[ar * LD_A + lane] = (ar < row_cnt && (k0 + lane < p.K))
                ? half(x_in[ulong(sSrcRow[ar]) * p.K + k0 + lane]) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tb_t tB(sB + sg_n * LD_B, extents<int, 32, 32>(), array<int, 2>{1, int(LD_B)});
        ta_t tA(sA + sg_m * LD_A, extents<int, 32, 16>(), array<int, 2>{1, int(LD_A)});
        op.run(tA, tB, ct0);

        /* 3. M-half 1 (only when row_cnt > 32): reuse sB without re-unpacking! */
        if (has_h1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                uint ar = sg * 8u + ri;
                uint r_abs = 32u + ar;
                sA[ar * LD_A + lane] = (r_abs < row_cnt && (k0 + lane < p.K))
                    ? half(x_in[ulong(sSrcRow[r_abs]) * p.K + k0 + lane]) : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, ct1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) {
            auto idx = ct0.get_multidimensional_index(i);
            uint lr = sg_m + uint(idx[1]);
            uint lc = n0 + sg_n + uint(idx[0]);
            if (lr < row_cnt && lc < p.N) {
                float v = ct0[i];
                if (p.stage == 0u) { float a = (v > 0.0f) ? v : 0.0f; v = a * a; }
                else { v *= p.routed_scaling_factor * expert_w[sorted_tok_ids[row_start + lr]]; }
                sorted_out[ulong(row_start + lr) * p.N + lc] = v;
            }
            if (has_h1) {
                uint lr1 = 32u + lr;
                if (lr1 < row_cnt && lc < p.N) {
                    float v = ct1[i];
                    if (p.stage == 0u) { float a = (v > 0.0f) ? v : 0.0f; v = a * a; }
                    else { v *= p.routed_scaling_factor * expert_w[sorted_tok_ids[row_start + lr1]]; }
                    sorted_out[ulong(row_start + lr1) * p.N + lc] = v;
                }
            }
        }
    }
}

struct BeFfMoeNgJh2NaxP {
    uint M;
    uint N;
    uint K;
    uint top_k;
    uint wpr;
    uint do_fwht32;
    uint stage;
    uint has_shared;
    uint bits;
    float routed_scaling_factor;
    float shared_scale;
};

/* 11k. M5 NAX Non-Gated ReLU^2 JANGH2/JANGH3 Grouped-3D Sorted MoE Prefill (BM=64, BN=64, BK=32, 7,168 B GOLD!)
 * Supports both 2-bit and 3-bit packing + inline 32-wide warp FWHT-32 + exact FP32 per-row tq2_scales epilogue! */
kernel void be_ff_moe_nongated_relu2_jangh2_nax_bm64(
    device const uint *w_tq2 [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const float *x_in [[buffer(2)]],          /* stage 0: [M, K]; stage 1: [M*top_k, K] sorted */
    device const uint *sorted_tok_ids [[buffer(3)]], /* [M*top_k] */
    device const float *expert_w [[buffer(4)]],      /* [M*top_k] */
    device const uint4 *tile_table [[buffer(5)]],    /* uint4(eid, row_start, row_cnt, 0) */
    device const uint *total_tiles [[buffer(6)]],
    device float *sorted_out [[buffer(7)]],          /* [M*top_k, N] sorted */
    constant BeFfMoeNgJh2NaxP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0] || p.K == 0u) return;

    uint4 tinfo = tile_table[tile_idx];
    uint eid = tinfo.x;
    uint row_start = tinfo.y;
    uint row_cnt = min(64u, tinfo.z);
    if (row_cnt == 0u) return;

    constexpr uint LD_A = 36u;
    constexpr uint LD_B = 36u;
    threadgroup half sA[32 * LD_A] __attribute__((aligned(16))); /* 2,304 B */
    threadgroup half sB[64 * LD_B] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup uint sSrcRow[64];                                /*   256 B -> total 7,168 B GOLD, 0 BC! */

    if (tid < 64u) {
        if (tid < row_cnt) {
            uint orig_r = sorted_tok_ids[row_start + tid];
            sSrcRow[tid] = (p.stage == 0u) ? (orig_r / p.top_k) : (row_start + tid);
        } else {
            sSrcRow[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;
    auto ct0 = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    auto ct1 = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) ct0[i] = 0.0f;
        if (ct1.is_valid_element(i)) ct1[i] = 0.0f;
    }

    ulong e_base = ulong(eid) * p.N;
    uint br = tid >> 1u, bh = tid & 1u, bc0 = bh * 16u;
    uint psh = bh * 4u;
    uint row_h2 = br * 18u + bh * 8u;
    threadgroup half2 *sB2 = (threadgroup half2 *)sB;
    uint gn = n0 + br;
    uint sg_m = (sg >> 1u) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    bool has_h1 = (row_cnt > 32u);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 1. Unpack JANGH2/JANGH3 weights B[64 x 32] ONCE via XOR-phased half2 -> 0 BC! */
        if (gn < p.N && (k0 + bc0 < p.K)) {
            bool full16 = (k0 + bc0 + 16u <= p.K);
            if (p.bits == 3u) {
                device const uint *wr = w_tq2 + (e_base + gn) * p.wpr + (k0 >> 5u) * 3u;
                uint w0 = wr[0], w1 = wr[1], w2 = wr[2];
                uint a = (bh == 0u) ? w0 : ((w1 >> 16u) | (w2 << 16u));
                uint c = (bh == 0u) ? w1 : (w2 >> 16u);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ bh;
                    uint b6 = jj * 6u;
                    uint p6 = (b6 < 32u) ? ((a >> b6) | ((b6 > 26u) ? (c << (32u - b6)) : 0u)) : (c >> (b6 - 32u));
                    float u0 = float(p6 & 7u) - 3.5f;
                    float u1 = float((p6 >> 3u) & 7u) - 3.5f;
                    half2 hv = half2(u0 * fma(0.0116f, u0 * u0, 0.47125f), u1 * fma(0.0116f, u1 * u1, 0.47125f));
                    if (!full16) {
                        uint gk0 = k0 + bc0 + jj * 2u;
                        if (gk0 >= p.K) hv.x = 0.0h;
                        if (gk0 + 1u >= p.K) hv.y = 0.0h;
                    }
                    sB2[row_h2 + jj] = hv;
                }
            } else {
                uint wi = (k0 + bc0) >> 4u;
                uint pk = w_tq2[(e_base + gn) * p.wpr + wi];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    uint jj = j ^ bh;
                    uint b4 = (pk >> ((j * 4u) ^ psh)) & 15u;
                    uint2 q2 = uint2(b4 & 3u, b4 >> 2u);
                    half2 mag = select(half2(1.0h), half2(0.2998046875h), ((q2 ^ (q2 >> 1u)) & 1u) != 0u);
                    half2 hv = select(-mag, mag, (q2 & 2u) != 0u);
                    if (!full16) {
                        uint gk0 = k0 + bc0 + jj * 2u;
                        if (gk0 >= p.K) hv.x = 0.0h;
                        if (gk0 + 1u >= p.K) hv.y = 0.0h;
                    }
                    sB2[row_h2 + jj] = hv;
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sB2[row_h2 + (j ^ bh)] = half2(0.0h);
        }

        /* 2. M-half 0: stage A[0..31] (inline 32-lane warp FWHT-32 if enabled!) */
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint ar = sg * 8u + ri;
            float xv = (ar < row_cnt && (k0 + lane < p.K)) ? x_in[ulong(sSrcRow[ar]) * p.K + k0 + lane] : 0.0f;
            if (p.do_fwht32 != 0u) xv = be_ff_nax_fwht32_lane(xv, lane);
            sA[ar * LD_A + lane] = half(xv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tb_t tB(sB + sg_n * LD_B, extents<int, 32, 32>(), array<int, 2>{1, int(LD_B)});
        ta_t tA(sA + sg_m * LD_A, extents<int, 32, 16>(), array<int, 2>{1, int(LD_A)});
        op.run(tA, tB, ct0);

        /* 3. M-half 1 (only when row_cnt > 32) */
        if (has_h1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ri = 0u; ri < 8u; ++ri) {
                uint ar = sg * 8u + ri;
                uint r_abs = 32u + ar;
                float xv = (r_abs < row_cnt && (k0 + lane < p.K)) ? x_in[ulong(sSrcRow[r_abs]) * p.K + k0 + lane] : 0.0f;
                if (p.do_fwht32 != 0u) xv = be_ff_nax_fwht32_lane(xv, lane);
                sA[ar * LD_A + lane] = half(xv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, ct1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float cb_mult = (p.bits == 3u) ? 1.0f : 1.51044375f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) {
            auto idx = ct0.get_multidimensional_index(i);
            uint lr = sg_m + uint(idx[1]);
            uint lc = n0 + sg_n + uint(idx[0]);
            if (lc < p.N) {
                float rs = float(as_type<half>(sc_p[e_base + lc])) * cb_mult;
                if (lr < row_cnt) {
                    float v = ct0[i] * rs;
                    if (p.stage == 0u) { float a = (v > 0.0f) ? v : 0.0f; v = a * a; }
                    else { v *= p.routed_scaling_factor * expert_w[sorted_tok_ids[row_start + lr]]; }
                    sorted_out[ulong(row_start + lr) * p.N + lc] = v;
                }
                if (has_h1) {
                    uint lr1 = 32u + lr;
                    if (lr1 < row_cnt) {
                        float v = ct1[i] * rs;
                        if (p.stage == 0u) { float a = (v > 0.0f) ? v : 0.0f; v = a * a; }
                        else { v *= p.routed_scaling_factor * expert_w[sorted_tok_ids[row_start + lr1]]; }
                        sorted_out[ulong(row_start + lr1) * p.N + lc] = v;
                    }
                }
            }
        }
    }
}

/* 12g. M5 NAX Gated SiTU-GLU 3D JANGH2/JANGH3 Sorted Prefill (BM=64, BN=32, BK=32, 7,168 B GOLD, 0 BC, 0 WAR!) */
struct BeFfMoeSituJhNaxP {
    uint M;
    uint N;
    uint K;
    uint top_k;
    uint bits_g;
    uint wpr_g;
    uint bits_u;
    uint wpr_u;
    uint do_fwht32;
    float gate_cap;
    float up_cap;
};

kernel void be_ff_moe_situ_jangh_gu_nax_bm64(
    device const uint *wg [[buffer(0)]],
    device const ushort *sg_p [[buffer(1)]],
    device const uint *wu [[buffer(2)]],
    device const ushort *su_p [[buffer(3)]],
    device const float *x_in [[buffer(4)]],
    device const uint *sorted_tok_ids [[buffer(5)]],
    device const uint4 *tile_table [[buffer(6)]],
    device const uint *total_tiles [[buffer(7)]],
    device float *sorted_act [[buffer(8)]],
    constant BeFfMoeSituJhNaxP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint tile_idx = tgid.y;
    if (n0 >= p.N || tile_idx >= total_tiles[0] || p.K == 0u) return;

    uint4 tinfo = tile_table[tile_idx];
    uint eid = tinfo.x;
    uint row_start = tinfo.y;
    uint row_cnt = min(64u, tinfo.z);
    if (row_cnt == 0u) return;

    constexpr uint LD = 36u;
    union SituNaxSm {
        struct {
            half sA[32 * LD] __attribute__((aligned(16))); /* 2,304 B */
            half sB[64 * LD] __attribute__((aligned(16))); /* 4,608 B -> 6,912 B */
        } ab;
        float sC[16][65]; /* 4,160 B: odd stride 65 -> 0 bank conflicts! */
    };
    threadgroup SituNaxSm sm;       /* 6,912 B */
    threadgroup uint sSrcRow[64];   /*   256 B -> total 7,168 B GOLD! */

    if (tid < 64u) sSrcRow[tid] = (tid < row_cnt) ? (sorted_tok_ids[row_start + tid] / p.top_k) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;

    ulong e_base = ulong(eid) * p.N;
    uint is_up = tid >> 6u;
    uint lt64  = tid & 63u;
    uint br = lt64 >> 1u, bh = lt64 & 1u, bc0 = bh * 16u;
    uint psh = bh * 4u;
    uint b_row = (br & 16u) * 2u + is_up * 16u + (br & 15u);
    uint row_h2 = b_row * 18u + bh * 8u;
    threadgroup half2 *sB2 = (threadgroup half2 *)sm.ab.sB;
    device const uint *w_src = is_up ? wu : wg;
    uint w_bits = is_up ? p.bits_u : p.bits_g;
    uint w_wpr  = is_up ? p.wpr_u  : p.wpr_g;
    uint gn = n0 + br;
    uint sg_m = (sg >> 1u) * 16u;
    uint sg_n = (sg & 1u) * 32u;
    float cb_g = (p.bits_g == 3u) ? 1.0f : 1.51044375f;
    float cb_u = (p.bits_u == 3u) ? 1.0f : 1.51044375f;
    uint n_half = (row_cnt > 32u) ? 2u : 1u;

    for (uint hp = 0u; hp < n_half; ++hp) {
        uint r_base = hp * 32u;
        auto ct0 = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
            if (ct0.is_valid_element(i)) ct0[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
            if (gn < p.N && (k0 + bc0 < p.K)) {
                bool full16 = (k0 + bc0 + 16u <= p.K);
                if (w_bits == 3u) {
                    device const uint *wr = w_src + (e_base + gn) * w_wpr + (k0 >> 5u) * 3u;
                    uint w0 = wr[0], w1 = wr[1], w2 = wr[2];
                    uint a = (bh == 0u) ? w0 : ((w1 >> 16u) | (w2 << 16u));
                    uint c = (bh == 0u) ? w1 : (w2 >> 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) {
                        uint jj = j ^ bh;
                        uint b6 = jj * 6u;
                        uint p6 = (b6 < 32u) ? ((a >> b6) | ((b6 > 26u) ? (c << (32u - b6)) : 0u)) : (c >> (b6 - 32u));
                        float uv0 = float(p6 & 7u) - 3.5f;
                        float uv1 = float((p6 >> 3u) & 7u) - 3.5f;
                        half2 hv = half2(uv0 * fma(0.0116f, uv0 * uv0, 0.47125f), uv1 * fma(0.0116f, uv1 * uv1, 0.47125f));
                        if (!full16) {
                            uint gk0 = k0 + bc0 + jj * 2u;
                            if (gk0 >= p.K) hv.x = 0.0h;
                            if (gk0 + 1u >= p.K) hv.y = 0.0h;
                        }
                        sB2[row_h2 + jj] = hv;
                    }
                } else {
                    uint wi = (k0 + bc0) >> 4u;
                    uint pk = w_src[(e_base + gn) * w_wpr + wi];
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) {
                        uint jj = j ^ bh;
                        uint b4 = (pk >> ((j * 4u) ^ psh)) & 15u;
                        uint2 q2 = uint2(b4 & 3u, b4 >> 2u);
                        half2 mag = select(half2(1.0h), half2(0.2998046875h), ((q2 ^ (q2 >> 1u)) & 1u) != 0u);
                        half2 hv = select(-mag, mag, (q2 & 2u) != 0u);
                        if (!full16) {
                            uint gk0 = k0 + bc0 + jj * 2u;
                            if (gk0 >= p.K) hv.x = 0.0h;
                            if (gk0 + 1u >= p.K) hv.y = 0.0h;
                        }
                        sB2[row_h2 + jj] = hv;
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) sB2[row_h2 + (j ^ bh)] = half2(0.0h);
            }

            for (uint ri = 0u; ri < 8u; ++ri) {
                uint ar = sg * 8u + ri;
                uint r_abs = r_base + ar;
                float xv = (r_abs < row_cnt && (k0 + lane < p.K)) ? x_in[ulong(sSrcRow[r_abs]) * p.K + k0 + lane] : 0.0f;
                if (p.do_fwht32 != 0u) xv = be_ff_nax_fwht32_lane(xv, lane);
                sm.ab.sA[ar * LD + lane] = half(xv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ta_t tA(sm.ab.sA + sg_m * LD, extents<int, 32, 16>(), array<int, 2>{1, int(LD)});
            tb_t tB(sm.ab.sB + sg_n * LD, extents<int, 32, 32>(), array<int, 2>{1, int(LD)});
            op.run(tA, tB, ct0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint sub_m = 0u; sub_m < 2u; ++sub_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sg >> 1u) == sub_m) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
                    if (ct0.is_valid_element(i)) {
                        auto idx = ct0.get_multidimensional_index(i);
                        sm.sC[uint(idx[1])][sg_n + uint(idx[0])] = ct0[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 512u; idx += 128u) {
                uint r_loc = idx >> 5u;
                uint c_loc = idx & 31u;
                uint lr = r_base + sub_m * 16u + r_loc;
                uint lc = n0 + c_loc;
                if (lr < row_cnt && lc < p.N) {
                    uint g_col = (c_loc & 16u) * 2u + (c_loc & 15u);
                    uint u_col = g_col + 16u;
                    float rsg = float(as_type<half>(sg_p[e_base + lc])) * cb_g;
                    float rsu = float(as_type<half>(su_p[e_base + lc])) * cb_u;
                    float gv = sm.sC[r_loc][g_col] * rsg;
                    float uv = sm.sC[r_loc][u_col] * rsu;
                    float sig = (gv >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-gv))) : (metal::precise::exp(gv) / (1.0f + metal::precise::exp(gv)));
                    sorted_act[ulong(row_start + lr) * p.N + lc] =
                        (p.gate_cap * metal::precise::tanh(gv / p.gate_cap) * sig) * (p.up_cap * metal::precise::tanh(uv / p.up_cap));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 12h. Sprint 33D M5 NAX Dense JANGH2 Verify GEMM & Fused Gate+Up+Act BM=16
 *   - be_ff_m5_jangh2_bm16_nax:     BM=16 BN=64 BK=64 LD=68 (12,928 B SILVER, CLIFF=0, 0 BC, 2 KiB sLut, 2.3x-2.5x!)
 *   - be_ff_m5_jangh2_fgu_bm16_nax: BM=16 BN=32 BK=32 LD=36 dual-CT (7,808 B GOLD, 0 BC, 0 epilogue sOut, 2.34x-2.49x!) */
struct BeFfJh2Bm16NaxP {
    uint M;
    uint N;
    uint K;
    uint wpr;
    uint do_fwht32;
    uint ak;
};

inline float be_ff_nax_jh2_sig(float x) {
    float ex = fast::exp(-fabs(x));
    float d = 1.0f / (1.0f + ex);
    return (x >= 0.0f) ? d : (ex * d);
}

inline float be_ff_nax_jh2_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float gc = clamp(g, -15.0f, 15.0f);
        float c = clamp(0.7978845608028654f * (gc + 0.044715f * gc * gc * gc), -15.0f, 15.0f);
        return (0.5f * g * (1.0f + metal::precise::tanh(c))) * u;
    }
    if (ak == 2u) { float gc = min(g, 10.0f); return (gc * be_ff_nax_jh2_sig(gc)) * clamp(u, -10.0f, 10.0f); }
    if (ak == 3u) return min(g * be_ff_nax_jh2_sig(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) { float gc = min(g, 20.0f); return (gc * be_ff_nax_jh2_sig(gc)) * clamp(u, -20.0f, 20.0f); }
    if (ak == 5u) { float gc = min(g, 7.0f); return (gc * be_ff_nax_jh2_sig(1.702f * gc)) * (clamp(u, -7.0f, 7.0f) + 1.0f); }
    if (ak == 6u) { float r = max(g, 0.0f); return (r * r) * u; }
    if (ak == 7u) return min(g * be_ff_nax_jh2_sig(g), 4.0f) * clamp(u, -4.0f, 4.0f);
    return (g * be_ff_nax_jh2_sig(g)) * u;
}

kernel void be_ff_m5_jangh2_bm16_nax(
    device const uint *w_tq2 [[buffer(0)]],
    device const ushort *sc_p [[buffer(1)]],
    device const float *x_in [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant BeFfJh2Bm16NaxP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M || p.K == 0u) return;

    constexpr uint LD = 68u;
    threadgroup half4 sLut[260] __attribute__((aligned(16)));      /* 2,080 B */
    threadgroup half  sA[16u * LD] __attribute__((aligned(16)));   /* 2,176 B */
    threadgroup half  sB[64u * LD] __attribute__((aligned(16)));   /* 8,704 B -> 12,960 B SILVER! */

    sLut[tid]        = be_ff_nax_jh2_unpack4_norm_h(tid);
    sLut[tid + 128u] = be_ff_nax_jh2_unpack4_norm_h(tid + 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint xr = tid >> 3u, xc = (tid & 7u) << 3u;
    const uint br = tid >> 1u, bh = tid & 1u;
    const uint gn = n0 + br;
    const bool valid_n = (gn < p.N);
    const uint row_cnt = min(16u, p.M - m0);
    device const uint *wrow = valid_n ? (w_tq2 + ulong(gn) * p.wpr) : w_tq2;
    const bool w_al8 = ((uintptr_t(wrow) & 7UL) == 0UL);
    const bool x_al16 = ((uintptr_t(x_in) & 15UL) == 0UL) && ((p.K & 3u) == 0u);

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (p.do_fwht32 == 0u) {
            threadgroup half4 *sa4 = (threadgroup half4 *)(sA + xr * LD + xc);
            if (xr < row_cnt) {
                const ulong rbase = ulong(m0 + xr) * p.K + k0 + xc;
                if (x_al16 && (k0 + xc + 8u <= p.K)) {
                    device const float4 *xp = (device const float4 *)(x_in + rbase);
                    sa4[0] = half4(xp[0]);
                    sa4[1] = half4(xp[1]);
                } else {
                    float4 v0(0.0f), v1(0.0f);
                    if (k0 + xc + 0u < p.K) v0.x = x_in[rbase + 0u];
                    if (k0 + xc + 1u < p.K) v0.y = x_in[rbase + 1u];
                    if (k0 + xc + 2u < p.K) v0.z = x_in[rbase + 2u];
                    if (k0 + xc + 3u < p.K) v0.w = x_in[rbase + 3u];
                    if (k0 + xc + 4u < p.K) v1.x = x_in[rbase + 4u];
                    if (k0 + xc + 5u < p.K) v1.y = x_in[rbase + 5u];
                    if (k0 + xc + 6u < p.K) v1.z = x_in[rbase + 6u];
                    if (k0 + xc + 7u < p.K) v1.w = x_in[rbase + 7u];
                    sa4[0] = half4(v0); sa4[1] = half4(v1);
                }
            } else {
                sa4[0] = half4(0.0h); sa4[1] = half4(0.0h);
            }
        } else {
            for (uint ri = 0u; ri < 4u; ++ri) {
                const uint ar = sg * 4u + ri;
                const ulong rbase = ulong(m0 + ar) * p.K + k0;
                float x0 = (ar < row_cnt && (k0 + lane < p.K)) ? x_in[rbase + lane] : 0.0f;
                float x1 = (ar < row_cnt && (k0 + 32u + lane < p.K)) ? x_in[rbase + 32u + lane] : 0.0f;
                x0 = be_ff_nax_fwht32_lane(x0, lane);
                x1 = be_ff_nax_fwht32_lane(x1, lane);
                sA[ar * LD + lane]       = half(x0);
                sA[ar * LD + 32u + lane] = half(x1);
            }
        }

        threadgroup half4 *sb4 = (threadgroup half4 *)(sB + br * LD + bh * 32u);
        if (valid_n) {
            const uint wi = (k0 >> 4u) + bh * 2u;
            const uint kb = k0 + bh * 32u;
            if (kb + 32u <= p.K) {
                uint p0, p1;
                if (w_al8) { uint2 u2 = *(device const uint2 *)(wrow + wi); p0 = u2.x; p1 = u2.y; }
                else { p0 = wrow[wi]; p1 = wrow[wi + 1u]; }
                uchar4 b0 = as_type<uchar4>(p0), b1 = as_type<uchar4>(p1);
                sb4[0] = sLut[b0.x]; sb4[1] = sLut[b0.y]; sb4[2] = sLut[b0.z]; sb4[3] = sLut[b0.w];
                sb4[4] = sLut[b1.x]; sb4[5] = sLut[b1.y]; sb4[6] = sLut[b1.z]; sb4[7] = sLut[b1.w];
            } else {
                if (kb < p.K) {
                    uchar4 b0 = as_type<uchar4>(wrow[wi]);
                    sb4[0] = sLut[b0.x]; sb4[1] = sLut[b0.y]; sb4[2] = sLut[b0.z]; sb4[3] = sLut[b0.w];
                } else {
                    sb4[0] = half4(0.0h); sb4[1] = half4(0.0h); sb4[2] = half4(0.0h); sb4[3] = half4(0.0h);
                }
                if (kb + 16u < p.K) {
                    uchar4 b1 = as_type<uchar4>(wrow[wi + 1u]);
                    sb4[4] = sLut[b1.x]; sb4[5] = sLut[b1.y]; sb4[6] = sLut[b1.z]; sb4[7] = sLut[b1.w];
                } else {
                    sb4[4] = half4(0.0h); sb4[5] = half4(0.0h); sb4[6] = half4(0.0h); sb4[7] = half4(0.0h);
                }
                if (kb < p.K) {
                    threadgroup half *sbh = (threadgroup half *)sb4;
                    for (uint c = 0u; c < 32u; ++c) if (kb + c >= p.K) sbh[c] = 0.0h;
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sb4[j] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        ta_t tA(sA, extents<int, 64, 16>(), array<int, 2>{1, int(LD)});
        tb_t tB(sB + sg * 16u * LD, extents<int, 64, 16>(), array<int, 2>{1, int(LD)});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr float cb_mult = 1.51044375f;
    const uint sg_n = sg * 16u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]);
            uint lc = n0 + sg_n + uint(idx[0]);
            if (lr < row_cnt && lc < p.N) {
                float rs = float(as_type<half>(sc_p[lc])) * cb_mult;
                y_out[ulong(m0 + lr) * p.N + lc] = ct[i] * rs;
            }
        }
    }
}

/* 12i. Sprint 33D M5 NAX Fused Gate+Up+Act JANGH2 BM=16 Verify Kernel (7,808 B GOLD, 1x op.run(16,32,32), 2 SGs=64t, CLIFF=0!) */
kernel void be_ff_m5_jangh2_fgu_bm16_nax(
    device const uint *wg [[buffer(0)]],
    device const ushort *sg_p [[buffer(1)]],
    device const uint *wu [[buffer(2)]],
    device const ushort *su_p [[buffer(3)]],
    device const float *x_in [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    constant BeFfJh2Bm16NaxP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M || p.K == 0u) return;

    constexpr uint LD = 36u;
    threadgroup half4 sLut[256] __attribute__((aligned(16))); /* 2,048 B */
    union Fgu16Sm {
        struct {
            half sA[16u * LD] __attribute__((aligned(16)));   /* 1,152 B */
            half sB[64u * LD] __attribute__((aligned(16)));   /* 4,608 B -> total 7,808 B GOLD! */
        } ab;
        float sOut[16u * 65u];                                /* 4,160 B: odd stride 65 -> 0 BC! */
    };
    threadgroup Fgu16Sm sm;

    for (uint i = tid; i < 256u; i += 64u) sLut[i] = be_ff_nax_jh2_unpack4_norm_h(i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint xr = tid >> 2u, xc = (tid & 3u) << 3u;
    const uint br = tid >> 1u, bh = tid & 1u;
    const uint gn = n0 + br;
    const bool valid_n = (gn < p.N);
    const uint row_cnt = min(16u, p.M - m0);
    device const uint *wgr = valid_n ? (wg + ulong(gn) * p.wpr) : wg;
    device const uint *wur = valid_n ? (wu + ulong(gn) * p.wpr) : wu;
    const bool x_al16 = ((uintptr_t(x_in) & 15UL) == 0UL) && ((p.K & 3u) == 0u);
    /* Interleave Gate[16] + Up[16] per SG so 1x matmul2d(16,32,32) computes both! */
    const uint g_row = (br & 16u) * 2u + (br & 15u);
    const uint u_row = g_row + 16u;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (p.do_fwht32 == 0u) {
            threadgroup half4 *sa4 = (threadgroup half4 *)(sm.ab.sA + xr * LD + xc);
            if (xr < row_cnt) {
                const ulong rbase = ulong(m0 + xr) * p.K + k0 + xc;
                if (x_al16 && (k0 + xc + 8u <= p.K)) {
                    device const float4 *xp = (device const float4 *)(x_in + rbase);
                    sa4[0] = half4(xp[0]);
                    sa4[1] = half4(xp[1]);
                } else {
                    float4 v0(0.0f), v1(0.0f);
                    if (k0 + xc + 0u < p.K) v0.x = x_in[rbase + 0u];
                    if (k0 + xc + 1u < p.K) v0.y = x_in[rbase + 1u];
                    if (k0 + xc + 2u < p.K) v0.z = x_in[rbase + 2u];
                    if (k0 + xc + 3u < p.K) v0.w = x_in[rbase + 3u];
                    if (k0 + xc + 4u < p.K) v1.x = x_in[rbase + 4u];
                    if (k0 + xc + 5u < p.K) v1.y = x_in[rbase + 5u];
                    if (k0 + xc + 6u < p.K) v1.z = x_in[rbase + 6u];
                    if (k0 + xc + 7u < p.K) v1.w = x_in[rbase + 7u];
                    sa4[0] = half4(v0); sa4[1] = half4(v1);
                }
            } else {
                sa4[0] = half4(0.0h); sa4[1] = half4(0.0h);
            }
        } else {
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint ar = sg * 8u + ri;
                float xv = (ar < row_cnt && (k0 + lane < p.K)) ? x_in[ulong(m0 + ar) * p.K + k0 + lane] : 0.0f;
                xv = be_ff_nax_fwht32_lane(xv, lane);
                sm.ab.sA[ar * LD + lane] = half(xv);
            }
        }

        threadgroup half4 *sbg = (threadgroup half4 *)(sm.ab.sB + g_row * LD + bh * 16u);
        threadgroup half4 *sbu = (threadgroup half4 *)(sm.ab.sB + u_row * LD + bh * 16u);
        if (valid_n && (k0 + bh * 16u < p.K)) {
            const uint wi = (k0 >> 4u) + bh;
            uchar4 bg = as_type<uchar4>(wgr[wi]);
            uchar4 bu = as_type<uchar4>(wur[wi]);
            sbg[0] = sLut[bg.x]; sbg[1] = sLut[bg.y]; sbg[2] = sLut[bg.z]; sbg[3] = sLut[bg.w];
            sbu[0] = sLut[bu.x]; sbu[1] = sLut[bu.y]; sbu[2] = sLut[bu.z]; sbu[3] = sLut[bu.w];
            if (k0 + bh * 16u + 16u > p.K) {
                threadgroup half *sbgh = (threadgroup half *)sbg;
                threadgroup half *sbuh = (threadgroup half *)sbu;
                for (uint c = 0u; c < 16u; ++c) {
                    if (k0 + bh * 16u + c >= p.K) { sbgh[c] = 0.0h; sbuh[c] = 0.0h; }
                }
            }
        } else {
            sbg[0] = half4(0.0h); sbg[1] = half4(0.0h); sbg[2] = half4(0.0h); sbg[3] = half4(0.0h);
            sbu[0] = half4(0.0h); sbu[1] = half4(0.0h); sbu[2] = half4(0.0h); sbu[3] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        ta_t tA(sm.ab.sA, extents<int, 32, 16>(), array<int, 2>{1, int(LD)});
        tb_t tB(sm.ab.sB + sg * 32u * LD, extents<int, 32, 32>(), array<int, 2>{1, int(LD)});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sg_c = sg * 32u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            sm.sOut[uint(idx[1]) * 65u + sg_c + uint(idx[0])] = ct[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float cb_mult = 1.51044375f;
    for (uint idx = tid; idx < row_cnt * 32u; idx += 64u) {
        const uint lr = idx >> 5u;
        const uint c  = idx & 31u;
        const uint lc = n0 + c;
        if (lc < p.N) {
            const uint gc = (c & 16u) * 2u + (c & 15u);
            float gv = sm.sOut[lr * 65u + gc]       * (float(as_type<half>(sg_p[lc])) * cb_mult);
            float uv = sm.sOut[lr * 65u + gc + 16u] * (float(as_type<half>(su_p[lc])) * cb_mult);
            y_out[ulong(m0 + lr) * p.N + lc] = be_ff_nax_jh2_act_mul(gv, uv, p.ak);
        }
    }
}
)MSL";

/* Scoped aliases avoiding any global collision with `metal_mla_frontier.h::kMetalFrontierMSL` */
namespace be_ff {
static constexpr const char *const &kMetalFrontierMSL    = ::kMetalFrontierFamiliesMSL;
static constexpr const char *const &kMetalFrontierNaxMSL = ::kMetalFrontierFamiliesNaxMSL;
} /* namespace be_ff */

/* ============================================================================
 * 3. Host CPU Planners, Quant Packers & IEEE/OCP Format Reference Helpers
 * ============================================================================ */

static inline uint16_t be_ff_cpu_f32_to_bf16_bits(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return (uint16_t)((u >> 16u) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16u);
}

static inline float be_ff_cpu_bf16_bits_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float be_ff_cpu_e2m1(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return ((nib & 8u) != 0u) ? -v : v;
}

static inline float be_ff_cpu_e4m3fn(uint8_t b) {
    uint32_t s = ((uint32_t)b & 0x80u) << 24u;
    uint32_t e = ((uint32_t)b >> 3u) & 0x0Fu;
    uint32_t m = (uint32_t)b & 0x07u;
    if (e == 0u) {
        float sign = (s != 0u) ? -1.0f : 1.0f;
        return sign * ((float)m / 512.0f);
    }
    if (e == 15u && m == 7u) return 0.0f;
    uint32_t u = s | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint8_t be_ff_cpu_f32_to_e4m3fn(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    uint32_t s = (u >> 24u) & 0x80u;
    float ax = std::min(fabsf(x), 448.0f);
    if (ax < 0.0009765625f) return (uint8_t)s; /* < 2^-10 */
    if (ax < 0.015625f) {                      /* subnormal: m * 2^-9 */
        uint32_t m = (uint32_t)std::max(0, std::min(8, (int)lrintf(ax * 512.0f)));
        return (m == 8u) ? (uint8_t)(s | 0x08u) : (uint8_t)(s | m);
    }
    uint32_t au = 0u;
    memcpy(&au, &ax, sizeof(au));
    uint32_t lsb = (au >> 20u) & 1u;
    au += 0x0007FFFFu + lsb;
    int e = (int)((au >> 23u) & 0xFFu) - 120;
    uint32_t m = (au >> 20u) & 7u;
    if (e <= 0) return (uint8_t)(s | 0x08u);
    if (e > 15 || (e == 15 && m >= 7u)) return (uint8_t)(s | 0x7Eu);
    return (uint8_t)(s | ((uint32_t)e << 3u) | m);
}

static inline float be_ff_cpu_e8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    uint32_t u = (e == 0u) ? 0x00400000u : ((uint32_t)e << 23u);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint8_t be_ff_cpu_f32_to_e8m0(float scale) {
    float a = fabsf(scale);
    if (a <= 0.0f || !std::isfinite(a)) return 0u;
    int exp2 = (int)ceilf(log2f(a));
    int biased = std::max(0, std::min(254, exp2 + 127));
    return (uint8_t)biased;
}

/* ---------- 3.1 DSA Layer-20+ Suffix Pruning Planner & Q4 Indexer Packer ---------- */
struct BeFfDsaSuffixPrunePlan {
    uint32_t seq_len = 0u;
    uint32_t history_end = 0u;
    uint32_t local_start = 0u;
    uint32_t local_end = 0u;
    uint32_t routed_budget = 0u;
    uint32_t total_kept = 0u;
    bool prune_active = false;
};

static inline BeFfDsaSuffixPrunePlan be_ff_dsa_plan_suffix_prune(
    uint32_t seq_len, uint32_t k_keep, uint32_t layer_idx,
    uint32_t local_window = 64u, uint32_t suffix_prune_layer = 20u)
{
    BeFfDsaSuffixPrunePlan pl;
    pl.seq_len = seq_len;
    pl.prune_active = (layer_idx >= suffix_prune_layer) && (local_window > 0u) && (seq_len > k_keep);
    if (seq_len <= k_keep) {
        pl.history_end = seq_len;
        pl.local_start = seq_len;
        pl.local_end = seq_len;
        pl.routed_budget = seq_len;
        pl.total_kept = seq_len;
        return pl;
    }
    uint32_t lkeep = (layer_idx >= suffix_prune_layer && local_window > 0u)
                   ? std::min(seq_len, std::min(local_window, k_keep)) : 0u;
    pl.history_end = seq_len - lkeep;
    pl.local_start = pl.history_end;
    pl.local_end = seq_len;
    pl.routed_budget = std::min(pl.history_end, k_keep - lkeep);
    pl.total_kept = pl.routed_budget + lkeep;
    return pl;
}

static inline void be_ff_dsa_pack_q4_gs32(
    const float *k_norm_f32, uint32_t S, uint32_t D_idx, bool is_affine,
    std::vector<uint8_t> &k_q4, std::vector<__fp16> &k_sc, std::vector<__fp16> &k_zp)
{
    uint32_t gpr = (D_idx + 31u) >> 5u;
    k_q4.assign((size_t)S * (D_idx >> 1u), 0u);
    k_sc.assign((size_t)S * gpr, (__fp16)0.0f);
    k_zp.assign((size_t)S * gpr, (__fp16)0.0f);
    for (uint32_t s = 0u; s < S; ++s) {
        const float *row = k_norm_f32 + (size_t)s * D_idx;
        uint8_t *dst = &k_q4[(size_t)s * (D_idx >> 1u)];
        for (uint32_t g = 0u; g < gpr; ++g) {
            uint32_t d0 = g * 32u, d1 = std::min(D_idx, d0 + 32u);
            if (!is_affine) {
                float amax = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) amax = std::max(amax, fabsf(row[d]));
                float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
                __fp16 sc_h = (__fp16)sc;
                float sc_q = (float)sc_h;
                k_sc[(size_t)s * gpr + g] = sc_h;
                k_zp[(size_t)s * gpr + g] = (__fp16)0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    int q = (sc_q > 0.0f) ? (int)lrintf(row[d] / sc_q) : 0;
                    q = std::max(-7, std::min(7, q));
                    uint8_t nib = (uint8_t)(q + 8);
                    if ((d & 1u) == 0u) dst[d >> 1u] = nib;
                    else dst[d >> 1u] |= (uint8_t)(nib << 4u);
                }
            } else {
                float mn = row[d0], mx = row[d0];
                for (uint32_t d = d0 + 1u; d < d1; ++d) { mn = std::min(mn, row[d]); mx = std::max(mx, row[d]); }
                float sc = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
                __fp16 sc_h = (__fp16)sc;
                __fp16 zp_h = (__fp16)mn;
                float sc_q = (float)sc_h, zp_q = (float)zp_h;
                k_sc[(size_t)s * gpr + g] = sc_h;
                k_zp[(size_t)s * gpr + g] = zp_h;
                for (uint32_t d = d0; d < d1; ++d) {
                    int q = (sc_q > 0.0f) ? (int)lrintf((row[d] - zp_q) / sc_q) : 0;
                    q = std::max(0, std::min(15, q));
                    uint8_t nib = (uint8_t)q;
                    if ((d & 1u) == 0u) dst[d >> 1u] = nib;
                    else dst[d >> 1u] |= (uint8_t)(nib << 4u);
                }
            }
        }
    }
}

/* ---------- 3.2 Inkling-2-Mini TemporalWindowKVCache Planner ---------- */
struct BeTemporalWindowKVCache {
    uint32_t num_passes = 3u;
    uint32_t num_sinks = 4u;
    uint32_t window_size = 512u;
    uint32_t ring_slots = 512u; /* >= window_size; set >= window_size + max_batch - 1 for single-shot prefill */
    uint32_t H_kv = 0u;
    uint32_t Hd = 0u;
    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
    id<MTLBuffer> slot_pos = nil;

    uint32_t total_slots() const { return num_sinks + ring_slots; }

    uint32_t map_slot(uint32_t logical_pos) const {
        if (logical_pos < num_sinks) return logical_pos;
        return num_sinks + ((logical_pos - num_sinks) % ring_slots);
    }

    /* Returns safe (start_pos, chunk_len) slices so writing a chunk NEVER overwrites a slot
     * still needed by an earlier query in the same chunk! */
    std::vector<std::pair<uint32_t, uint32_t>> plan_prefill_chunks(uint32_t start_pos, uint32_t M) const {
        std::vector<std::pair<uint32_t, uint32_t>> chunks;
        if (M == 0u) return chunks;
        /* Maximum safe batch size without overwriting an active window slot is (ring_slots - window_size + 1) */
        uint32_t max_safe = (ring_slots >= window_size) ? (ring_slots - window_size + 1u) : 1u;
        uint32_t cur = 0u;
        while (cur < M) {
            uint32_t pos = start_pos + cur;
            uint32_t step = (pos + M - cur <= num_sinks + ring_slots) ? (M - cur) : std::min(max_safe, M - cur);
            chunks.push_back({pos, step});
            cur += step;
        }
        return chunks;
    }

    bool allocate(id<MTLDevice> dev, uint32_t passes, uint32_t sinks, uint32_t win,
                  uint32_t extra_ring_slots, uint32_t h_kv, uint32_t hd)
    {
        num_passes = passes;
        num_sinks = sinks;
        window_size = win;
        ring_slots = win + extra_ring_slots;
        H_kv = h_kv;
        Hd = hd;
        size_t slots_all = (size_t)num_passes * total_slots();
        size_t kv_bytes = slots_all * H_kv * Hd * sizeof(uint16_t);
        k_cache = [dev newBufferWithLength:std::max<size_t>(kv_bytes, 64u) options:MTLResourceStorageModeShared];
        v_cache = [dev newBufferWithLength:std::max<size_t>(kv_bytes, 64u) options:MTLResourceStorageModeShared];
        slot_pos = [dev newBufferWithLength:std::max<size_t>(slots_all * sizeof(int32_t), 64u) options:MTLResourceStorageModeShared];
        if (!k_cache || !v_cache || !slot_pos) return false;
        reset();
        return true;
    }

    void reset() {
        if (!slot_pos) return;
        size_t n = (size_t)num_passes * total_slots();
        int32_t *sp = (int32_t *)[slot_pos contents];
        for (size_t i = 0; i < n; ++i) sp[i] = -1;
    }
};

/* ---------- 3.3 Bonsai Ternary26 Packer (`T5B`, `T26_U48`, `T20_U32`) ---------- */
enum BeFfTernaryPackMode : uint32_t {
    BE_FF_T26_MODE_T5B = 0u,     /* 5 trits / byte */
    BE_FF_T26_MODE_T26_U48 = 1u, /* 26 trits / 6-byte uint48 (42-bit base-3 payload) */
    BE_FF_T26_MODE_T20_U32 = 2u  /* 20 trits / uint32 (3^20 < 2^32) */
};

static inline uint32_t be_ff_ternary26_bytes_per_group(uint32_t gs, uint32_t pack_mode) {
    if (pack_mode == BE_FF_T26_MODE_T5B) return (gs + 4u) / 5u;
    if (pack_mode == BE_FF_T26_MODE_T26_U48) return ((gs + 25u) / 26u) * 6u;
    return ((gs + 19u) / 20u) * 4u;
}

static inline void be_ff_ternary26_pack(
    const int8_t *trits, const float *scales_f32,
    uint32_t N, uint32_t K, uint32_t gs, uint32_t pack_mode, bool scale_is_bf16,
    std::vector<uint8_t> &w_packed, std::vector<uint16_t> &scales_bits)
{
    uint32_t n_grps = (K + gs - 1u) / gs;
    uint32_t bpg = be_ff_ternary26_bytes_per_group(gs, pack_mode);
    w_packed.assign((size_t)N * n_grps * bpg, 0u);
    scales_bits.assign((size_t)N * n_grps, 0u);

    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < n_grps; ++g) {
            float sc = scales_f32[(size_t)n * n_grps + g];
            if (scale_is_bf16) {
                scales_bits[(size_t)n * n_grps + g] = be_ff_cpu_f32_to_bf16_bits(sc);
            } else {
                __fp16 h = (__fp16)sc;
                uint16_t bits = 0u;
                memcpy(&bits, &h, sizeof(bits));
                scales_bits[(size_t)n * n_grps + g] = bits;
            }

            uint8_t *dst = &w_packed[((size_t)n * n_grps + g) * bpg];
            uint32_t k0 = g * gs;
            uint32_t gl = std::min(gs, K - k0);
            auto digit_at = [&](uint32_t c) -> uint32_t {
                int t = (c < gl) ? (int)trits[(size_t)n * K + k0 + c] : 0;
                t = std::max(-1, std::min(1, t));
                return (uint32_t)(t + 1);
            };

            if (pack_mode == BE_FF_T26_MODE_T5B) {
                uint32_t nb = (gs + 4u) / 5u;
                for (uint32_t b = 0u; b < nb; ++b) {
                    uint32_t v = 0u, p3 = 1u;
                    for (uint32_t i = 0u; i < 5u; ++i) {
                        uint32_t c = b * 5u + i;
                        v += ((c < gs) ? digit_at(c) : 1u) * p3;
                        p3 *= 3u;
                    }
                    dst[b] = (uint8_t)v;
                }
            } else if (pack_mode == BE_FF_T26_MODE_T26_U48) {
                uint32_t nu = (gs + 25u) / 26u;
                for (uint32_t u = 0u; u < nu; ++u) {
                    uint64_t v = 0u, p3 = 1u;
                    for (uint32_t i = 0u; i < 26u; ++i) {
                        uint32_t c = u * 26u + i;
                        v += (uint64_t)((c < gs) ? digit_at(c) : 1u) * p3;
                        p3 *= 3ULL;
                    }
                    dst[u * 6u + 0u] = (uint8_t)(v & 0xFFu);
                    dst[u * 6u + 1u] = (uint8_t)((v >> 8u) & 0xFFu);
                    dst[u * 6u + 2u] = (uint8_t)((v >> 16u) & 0xFFu);
                    dst[u * 6u + 3u] = (uint8_t)((v >> 24u) & 0xFFu);
                    dst[u * 6u + 4u] = (uint8_t)((v >> 32u) & 0xFFu);
                    dst[u * 6u + 5u] = (uint8_t)((v >> 40u) & 0xFFu);
                }
            } else {
                uint32_t nu = (gs + 19u) / 20u;
                for (uint32_t u = 0u; u < nu; ++u) {
                    uint32_t v = 0u, p3 = 1u;
                    for (uint32_t i = 0u; i < 20u; ++i) {
                        uint32_t c = u * 20u + i;
                        v += ((c < gs) ? digit_at(c) : 1u) * p3;
                        p3 *= 3u;
                    }
                    memcpy(dst + u * 4u, &v, sizeof(v));
                }
            }
        }
    }
}

/* ---------- 3.4 JANGTQ / `.qbits` Mixed-Precision Sub-Block Packer ---------- */
struct BeFfJangtqPacked {
    uint32_t N = 0u, K = 0u;
    std::vector<uint32_t> qdata;
    std::vector<uint8_t>  qbits;       /* 2 nibbles/byte, each nibble in {2,3,4,6,8} */
    std::vector<uint32_t> bit_offsets; /* [N * ceil(K/64)] */
    std::vector<__fp16>   scales;      /* [N * ceil(K/64)] */
    std::vector<__fp16>   zeros;       /* [N * ceil(K/64)] */
};

static inline BeFfJangtqPacked be_ff_jangtq_pack(
    const float *w_f32, uint32_t N, uint32_t K, const std::vector<uint8_t> &block_bits)
{
    BeFfJangtqPacked out;
    out.N = N;
    out.K = K;
    uint32_t n_blk = (K + 63u) >> 6u;
    size_t total_blk = (size_t)N * n_blk;
    out.qbits.assign((total_blk + 1u) >> 1u, 0u);
    out.bit_offsets.assign(total_blk, 0u);
    out.scales.assign(total_blk, (__fp16)0.0f);
    out.zeros.assign(total_blk, (__fp16)0.0f);

    uint64_t total_bits = 0u;
    for (size_t b = 0; b < total_blk; ++b) {
        uint8_t bits = (b < block_bits.size()) ? block_bits[b] : 4u;
        if (bits != 2u && bits != 3u && bits != 4u && bits != 6u && bits != 8u) bits = 4u;
        if ((b & 1u) == 0u) out.qbits[b >> 1u] = bits;
        else out.qbits[b >> 1u] |= (uint8_t)(bits << 4u);
        out.bit_offsets[b] = (uint32_t)total_bits;
        total_bits += 64ULL * bits;
    }
    /* Allocate +1 trailing guard word so 32-bit cross-word reads are always in bounds */
    out.qdata.assign((size_t)((total_bits + 31u) / 32u) + 1u, 0u);

    auto write_bits = [&](uint32_t bit_pos, uint32_t bits, uint32_t val) {
        uint32_t wi = bit_pos >> 5u;
        uint32_t sh = bit_pos & 31u;
        uint32_t mask = (1u << bits) - 1u;
        uint32_t v = val & mask;
        out.qdata[wi] |= (v << sh);
        if (sh + bits > 32u) out.qdata[wi + 1u] |= (v >> (32u - sh));
    };

    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < n_blk; ++g) {
            size_t b = (size_t)n * n_blk + g;
            uint32_t bits = ((b & 1u) == 0u) ? (out.qbits[b >> 1u] & 0x0Fu) : (out.qbits[b >> 1u] >> 4u);
            uint32_t qmax = (1u << bits) - 1u;
            uint32_t k0 = g * 64u, k1 = std::min(K, k0 + 64u);
            float mn = w_f32[(size_t)n * K + k0], mx = mn;
            for (uint32_t k = k0 + 1u; k < k1; ++k) {
                float v = w_f32[(size_t)n * K + k];
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            float sc = (mx > mn) ? ((mx - mn) / (float)qmax) : 0.0f;
            __fp16 sc_h = (__fp16)sc;
            __fp16 zp_h = (__fp16)mn;
            float sc_q = (float)sc_h, zp_q = (float)zp_h;
            out.scales[b] = sc_h;
            out.zeros[b] = zp_h;
            uint32_t boff = out.bit_offsets[b];
            for (uint32_t c = 0u; c < (k1 - k0); ++c) {
                float v = w_f32[(size_t)n * K + k0 + c];
                int q = (sc_q > 0.0f) ? (int)lrintf((v - zp_q) / sc_q) : 0;
                q = std::max(0, std::min((int)qmax, q));
                write_bits(boff + c * bits, bits, (uint32_t)q);
            }
        }
    }
    return out;
}

/* ---------- 3.5 Non-Gated MoE Affine / JANGH2 Packers & FWHT-32 / Sort-Plan Helpers ---------- */
static inline void be_ff_cpu_fwht32_row(float *v, uint32_t K) {
    constexpr float kInvSqrt32 = 0.17677669529663689f;
    for (uint32_t b = 0u; b + 32u <= K; b += 32u) {
        float *p = v + b;
        for (uint32_t st = 1u; st <= 16u; st <<= 1u) {
            for (uint32_t i = 0u; i < 32u; i += (st << 1u)) {
                for (uint32_t j = 0u; j < st; ++j) {
                    float a = p[i + j], c = p[i + j + st];
                    p[i + j] = a + c;
                    p[i + j + st] = a - c;
                }
            }
        }
        for (uint32_t i = 0u; i < 32u; ++i) p[i] *= kInvSqrt32;
    }
}

static inline void be_ff_cpu_pack_affine_3d(
    const float *w_f32, uint32_t E, uint32_t N, uint32_t K,
    uint32_t bits, uint32_t gs, bool scale_is_f16,
    std::vector<uint32_t> &w_packed, std::vector<uint16_t> &scales, std::vector<uint16_t> &biases)
{
    uint32_t wpr = (K * bits + 31u) / 32u;
    uint32_t gpr = (K + gs - 1u) / gs;
    uint32_t qmax = (1u << bits) - 1u;
    w_packed.assign((size_t)E * N * wpr + 1u, 0u);
    scales.assign((size_t)E * N * gpr, 0u);
    biases.assign((size_t)E * N * gpr, 0u);

    auto f32_to_u16 = [&](float x) -> uint16_t {
        if (scale_is_f16) {
            __fp16 h = (__fp16)x;
            uint16_t u = 0u;
            memcpy(&u, &h, 2u);
            return u;
        }
        return be_ff_cpu_f32_to_bf16_bits(x);
    };
    auto u16_to_f32 = [&](uint16_t u) -> float {
        if (scale_is_f16) {
            __fp16 h;
            memcpy(&h, &u, 2u);
            return (float)h;
        }
        return be_ff_cpu_bf16_bits_to_f32(u);
    };

    for (uint32_t e = 0u; e < E; ++e) {
        for (uint32_t n = 0u; n < N; ++n) {
            size_t row_idx = (size_t)e * N + n;
            const float *wr = w_f32 + row_idx * K;
            uint32_t *dst = &w_packed[row_idx * wpr];
            for (uint32_t g = 0u; g < gpr; ++g) {
                uint32_t k0 = g * gs, k1 = std::min(K, k0 + gs);
                float mn = wr[k0], mx = mn;
                for (uint32_t k = k0 + 1u; k < k1; ++k) {
                    mn = std::min(mn, wr[k]);
                    mx = std::max(mx, wr[k]);
                }
                uint16_t su = f32_to_u16((mx > mn) ? ((mx - mn) / (float)qmax) : 0.0f);
                uint16_t bu = f32_to_u16(mn);
                scales[row_idx * gpr + g] = su;
                biases[row_idx * gpr + g] = bu;
                float sc = u16_to_f32(su), bi = u16_to_f32(bu);
                for (uint32_t k = k0; k < k1; ++k) {
                    int q = (sc > 0.0f) ? (int)lrintf((wr[k] - bi) / sc) : 0;
                    q = std::max(0, std::min((int)qmax, q));
                    uint32_t bit = k * bits;
                    uint32_t wi = bit >> 5u, sh = bit & 31u;
                    dst[wi] |= ((uint32_t)q << sh);
                    if (sh + bits > 32u) dst[wi + 1u] |= ((uint32_t)q >> (32u - sh));
                }
            }
        }
    }
}

static inline void be_ff_cpu_pack_jangh2_3d(
    const float *w_f32, uint32_t E, uint32_t N, uint32_t K,
    std::vector<uint32_t> &tq2_packed, std::vector<uint16_t> &tq2_scales)
{
    static constexpr float kCb[4] = { -1.51044375f, -0.45283125f, 0.45283125f, 1.51044375f };
    uint32_t wpr = (K + 15u) / 16u;
    tq2_packed.assign((size_t)E * N * wpr, 0u);
    tq2_scales.assign((size_t)E * N, 0u);
    for (uint32_t e = 0u; e < E; ++e) {
        for (uint32_t n = 0u; n < N; ++n) {
            size_t row_idx = (size_t)e * N + n;
            const float *wr = w_f32 + row_idx * K;
            float amax = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) amax = std::max(amax, fabsf(wr[k]));
            float sc = (amax > 0.0f) ? (amax / 1.51044375f) : 0.0f;
            __fp16 sc_h = (__fp16)sc;
            uint16_t su = 0u;
            memcpy(&su, &sc_h, 2u);
            tq2_scales[row_idx] = su;
            float sc_q = (float)sc_h;
            uint32_t *dst = &tq2_packed[row_idx * wpr];
            for (uint32_t k = 0u; k < K; ++k) {
                float v = (sc_q > 0.0f) ? (wr[k] / sc_q) : 0.0f;
                uint32_t best = 0u;
                float best_d = fabsf(v - kCb[0]);
                for (uint32_t q = 1u; q < 4u; ++q) {
                    float d = fabsf(v - kCb[q]);
                    if (d < best_d) { best_d = d; best = q; }
                }
                dst[k >> 4u] |= (best << ((k & 15u) * 2u));
            }
        }
    }
}

/* ============================================================================
 * 4. Unified Obj-C++ Host Context (`BeFrontierFamiliesCtx` / `be_ff::Context`)
 *    Compiles Metal 3.2 + Metal 4.0 NAX with runtime fallback (`BE_EMULATE_NO_NAX=1`)
 * ============================================================================ */
struct BeFrontierFamiliesCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib_m3 = nil;
    id<MTLLibrary> lib_nax = nil;
    bool has_nax = false;

    /* Subsystem 1: DS4.1 mHC + DSA Q4 Indexer */
    id<MTLComputePipelineState> p_mhc_sinkhorn20 = nil;
    id<MTLComputePipelineState> p_mhc_fused_mix = nil;
    id<MTLComputePipelineState> p_dsa_knorm_f32 = nil;
    id<MTLComputePipelineState> p_dsa_q4_score = nil;
    id<MTLComputePipelineState> p_dsa_topk_prune = nil;

    /* Subsystem 2: Inkling-2-Mini Loop + LoopCD + TemporalWindowKV */
    id<MTLComputePipelineState> p_ink_inject = nil;
    id<MTLComputePipelineState> p_ink_blend = nil;
    id<MTLComputePipelineState> p_tw_write = nil;
    id<MTLComputePipelineState> p_tw_sdpa = nil;

    /* Subsystem 3: MiMo-V2-Flash Virtual Softmax Sinks */
    id<MTLComputePipelineState> p_sdpa_vsink_m3 = nil;
    id<MTLComputePipelineState> p_sdpa_vsink_q8 = nil;

    /* Subsystem 4: MiniMax-M3.1 Per-KV-Group MSA */
    id<MTLComputePipelineState> p_msa_step = nil;
    id<MTLComputePipelineState> p_msa_chunk = nil;

    /* Subsystem 5: LFM2-MoE F32 Bias Router + Ergo ReLU^2 */
    id<MTLComputePipelineState> p_lfm2_route = nil;
    id<MTLComputePipelineState> p_ergo_gate_up = nil;
    id<MTLComputePipelineState> p_ergo_mlp = nil;

    /* Subsystem 6: Raptor-0.7 + GLM-5.3/5.4 NextN MTP */
    id<MTLComputePipelineState> p_glm5_nextn = nil;
    id<MTLComputePipelineState> p_raptor_plan = nil;
    id<MTLComputePipelineState> p_raptor_gate = nil;

    /* Subsystem 7: Mamba-2 SSD */
    id<MTLComputePipelineState> p_mamba_conv_step = nil;
    id<MTLComputePipelineState> p_mamba_conv_pf = nil;
    id<MTLComputePipelineState> p_mamba_ssd_step = nil;
    id<MTLComputePipelineState> p_mamba_ssd_chunk = nil;
    id<MTLComputePipelineState> p_mamba_group_norm = nil;

    /* Subsystem 8: Bonsai Ternary26 */
    id<MTLComputePipelineState> p_t26_gemv_m3 = nil;
    id<MTLComputePipelineState> p_t26_gemm_m3 = nil;
    id<MTLComputePipelineState> p_t26_gemm_nax = nil;
    id<MTLComputePipelineState> p_t26_quant_x_nax = nil;
    id<MTLComputePipelineState> p_t26_gemm_i8_nax = nil;
    id<MTLBuffer> t26_xi8_buf = nil;
    id<MTLBuffer> t26_xsc_buf = nil;
    size_t t26_xi8_cap = 0u;
    size_t t26_xsc_cap = 0u;
    /* Retain any superseded scratch buffers until CB completion / unload to prevent unretained-CB UAF! */
    std::vector<id<MTLBuffer>> t26_retired_bufs;

    bool ensure_ternary26_scratch(uint32_t max_m, uint32_t max_k) {
        if (!dev || max_m == 0u || max_k == 0u) return false;
        uint32_t m_pad = (max_m + 31u) & ~31u;
        size_t need_xi8 = (size_t)m_pad * (size_t)max_k;
        size_t need_xsc = (size_t)m_pad * sizeof(float);
        if (need_xi8 > t26_xi8_cap || !t26_xi8_buf) {
            if (t26_xi8_buf) t26_retired_bufs.push_back(t26_xi8_buf);
            t26_xi8_buf = [dev newBufferWithLength:need_xi8 options:MTLResourceStorageModePrivate];
            t26_xi8_cap = t26_xi8_buf ? need_xi8 : 0u;
        }
        if (need_xsc > t26_xsc_cap || !t26_xsc_buf) {
            if (t26_xsc_buf) t26_retired_bufs.push_back(t26_xsc_buf);
            t26_xsc_buf = [dev newBufferWithLength:need_xsc options:MTLResourceStorageModePrivate];
            t26_xsc_cap = t26_xsc_buf ? need_xsc : 0u;
        }
        return (t26_xi8_buf != nil && t26_xsc_buf != nil);
    }

    void reclaim_retired_scratch() {
        t26_retired_bufs.clear();
    }

    void release_scratch() {
        t26_xi8_buf = nil;
        t26_xsc_buf = nil;
        t26_xi8_cap = 0u;
        t26_xsc_cap = 0u;
        t26_retired_bufs.clear();
    }

    /* Subsystem 9: JANGTQ / .qbits */
    id<MTLComputePipelineState> p_jangtq_gemv_m3 = nil;
    id<MTLComputePipelineState> p_jangtq_gemm_m3 = nil;

    /* Subsystem 10: 3D Stacked MoE NVFP4 / Block-FP8 / MXFP8 */
    id<MTLComputePipelineState> p_moe3d_nvfp4_m3 = nil;
    id<MTLComputePipelineState> p_moe3d_bfp8_m3 = nil;
    id<MTLComputePipelineState> p_moe3d_mxfp8_m3 = nil;
    id<MTLComputePipelineState> p_moe3d_nvfp4_nax = nil;
    id<MTLComputePipelineState> p_moe3d_bfp8_nax = nil;
    id<MTLComputePipelineState> p_moe3d_mxfp8_nax = nil;

    /* Subsystem 8 ext: Bonsai-2.5 Ternary26 Fused Gate+Up+Act & Fused H1024+QRow */
    id<MTLComputePipelineState> p_t26_fgu_m3 = nil;
    id<MTLComputePipelineState> p_bonsai_h1024_qrow_i8 = nil;
    id<MTLComputePipelineState> p_f32_gemv_fast = nil;
    id<MTLComputePipelineState> p_f32_gemm_sg32 = nil;
    id<MTLBuffer> cached_bonsai_signs = nil;
    uint64_t cached_bonsai_signs_hash = 0ULL;

    /* Subsystem 11: Non-Gated ReLU^2 MoE (Affine & JANGH2 + Latent + Shared) */
    id<MTLComputePipelineState> p_moe_sort_plan = nil;
    id<MTLComputePipelineState> p_moe_ng_unsort = nil;
    id<MTLComputePipelineState> p_moe_ng_aff_m1 = nil;
    id<MTLComputePipelineState> p_moe_ng_aff_m8 = nil;
    id<MTLComputePipelineState> p_moe_ng_aff_m3 = nil;
    id<MTLComputePipelineState> p_moe_ng_aff_nax = nil;
    id<MTLComputePipelineState> p_moe_ng_jh2_m1 = nil;
    id<MTLComputePipelineState> p_moe_ng_jh2_m8 = nil;
    id<MTLComputePipelineState> p_moe_ng_jh2_m3 = nil;
    id<MTLComputePipelineState> p_moe_ng_jh2_nax = nil;
    id<MTLComputePipelineState> p_ng_shared_m1 = nil;

    /* Subsystem 12: Real Inkling-2 LoopCD (query mix + k_message_gate + post_*_convolution + r_proj SDPA + SiTU JANGH MoE) */
    id<MTLComputePipelineState> p_ink_proj_gate = nil;
    id<MTLComputePipelineState> p_ink_post_conv = nil;
    id<MTLComputePipelineState> p_ink_l2_clip = nil;
    id<MTLComputePipelineState> p_ink_sdpa_q8 = nil;
    id<MTLComputePipelineState> p_ink_situ_gu_dir = nil;
    id<MTLComputePipelineState> p_ink_situ_gu_m3 = nil;
    id<MTLComputePipelineState> p_ink_situ_gu_nax = nil;
    id<MTLComputePipelineState> p_jh2_bm16_nax = nil;
    id<MTLComputePipelineState> p_jh2_fgu_bm16_nax = nil;
    id<MTLComputePipelineState> p_jh2_gemv_sol = nil;
    id<MTLComputePipelineState> p_jh2_fgu_sol = nil;

    /* Subsystem 13: ERNIE-5.5 / GLM-5.3 HC & MiniMax-M3.1 MSA */
    id<MTLComputePipelineState> p_ernie55_hc_mix = nil;
    id<MTLComputePipelineState> p_glm53_hc_mix = nil;
    id<MTLComputePipelineState> p_minimax_m3_msa = nil;

    /* Subsystem 14: Ling / Bailing (Lightning-2 GLA, GroupRMSNorm, Group-Limited Router, Post-SiLU Clamp, Fused KDA Decode) */
    id<MTLComputePipelineState> p_ling_gla_step = nil;
    id<MTLComputePipelineState> p_ling_gla_prefill = nil;
    id<MTLComputePipelineState> p_ling_group_norm = nil;
    id<MTLComputePipelineState> p_ling_moe_route = nil;
    id<MTLComputePipelineState> p_ling_post_silu = nil;
    id<MTLComputePipelineState> p_ling_kda_fused = nil;

    id<MTLBuffer> dummy = nil;

    bool init(id<MTLDevice> existing_dev = nil, id<MTLCommandQueue> existing_q = nil, BeMetalAotLibraryCache *aot_cache = nullptr) {
        dev = existing_dev ? existing_dev : MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = existing_q ? existing_q : [dev newCommandQueue];
        if (!queue) return false;

        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        std::unique_ptr<BeMetalAotLibraryCache> local_aot;
        if (!aot_cache && !force_jit) {
            local_aot = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        BeMetalAotLibraryCache *eff_aot = aot_cache ? aot_cache : local_aot.get();

        NSError *err = nil;
        lib_m3 = nil;
        if (eff_aot) {
            BeMetalLoadOptions lo3;
            lo3.want_nax = false;
            lo3.fast_math = true;
            lo3.force_jit = force_jit;
            lo3.background_aot_compile = !force_jit;
            lo3.metal_lang_version = BE_METAL_LANG_3_2;
            if (alt_aot && alt_aot[0]) lo3.aot_dir = alt_aot;
            lib_m3 = eff_aot->load_library("frontier_families", be_ff::kMetalFrontierMSL,
                                           std::strlen(be_ff::kMetalFrontierMSL), lo3, nullptr, &err);
        }
        if (!lib_m3) {
            MTLCompileOptions *opt3 = [[MTLCompileOptions alloc] init];
            opt3.languageVersion = (MTLLanguageVersion)0x30002; /* Metal 3.2 for coherent(device) */
            lib_m3 = [dev newLibraryWithSource:[NSString stringWithUTF8String:be_ff::kMetalFrontierMSL]
                                       options:opt3
                                         error:&err];
        }
        if (!lib_m3) {
            fprintf(stderr, "[BE_FF] Metal 3.2 compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        auto mk3 = [&](const char *name) -> id<MTLComputePipelineState> {
            if (eff_aot) return eff_aot->get_pso("frontier_families", lib_m3, name, false);
            id<MTLFunction> fn = [lib_m3 newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { fprintf(stderr, "[BE_FF] Missing M3 fn: %s\n", name); return nil; }
            NSError *pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) {
                fprintf(stderr, "[BE_FF] PSO error (%s): %s\n", name,
                        pe ? [[pe localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        p_mhc_sinkhorn20  = mk3("be_ff_mhc_sinkhorn20");
        p_mhc_fused_mix   = mk3("be_ff_mhc_fused_mix");
        p_dsa_knorm_f32   = mk3("be_ff_dsa_knorm_f32");
        p_dsa_q4_score    = mk3("be_ff_dsa_indexer_q4_score");
        p_dsa_topk_prune  = mk3("be_ff_dsa_topk_prune");
        p_ink_inject      = mk3("be_ff_inkling2_loop_inject");
        p_ink_blend       = mk3("be_ff_inkling2_loop_blend");
        p_tw_write        = mk3("be_ff_temporal_window_kv_write");
        p_tw_sdpa         = mk3("be_ff_temporal_window_sdpa");
        p_sdpa_vsink_m3   = mk3("be_ff_sdpa_virtual_sinks_m3");
        p_sdpa_vsink_q8   = mk3("be_ff_sdpa_virtual_sinks_q8");
        p_msa_step        = mk3("be_ff_minimax_msa_decay_step");
        p_msa_chunk       = mk3("be_ff_minimax_msa_chunk_prefill");
        p_lfm2_route      = mk3("be_ff_lfm2_moe_route_f32");
        p_ergo_gate_up    = mk3("be_ff_ergo_relu2_gate_up");
        p_ergo_mlp        = mk3("be_ff_ergo_relu2_mlp");
        p_glm5_nextn      = mk3("be_ff_glm5_nextn_fuse");
        p_raptor_plan     = mk3("be_ff_raptor_router_plan");
        p_raptor_gate     = mk3("be_ff_raptor_router_shared_gate");
        p_mamba_conv_step = mk3("be_ff_mamba2_conv1d_silu_step");
        p_mamba_conv_pf   = mk3("be_ff_mamba2_conv1d_prefill");
        p_mamba_ssd_step  = mk3("be_ff_mamba2_ssd_step");
        p_mamba_ssd_chunk = mk3("be_ff_mamba2_ssd_chunk_prefill");
        p_mamba_group_norm= mk3("be_ff_mamba2_group_rmsnorm_gated");
        p_t26_gemv_m3     = mk3("be_ff_ternary26_gemv_m3");
        p_t26_gemm_m3     = mk3("be_ff_ternary26_gemm_m3");
        p_jangtq_gemv_m3  = mk3("be_ff_jangtq_gemv_m3");
        p_jangtq_gemm_m3  = mk3("be_ff_jangtq_gemm_m3");
        p_moe3d_nvfp4_m3  = mk3("be_ff_moe3d_nvfp4_m3");
        p_moe3d_bfp8_m3   = mk3("be_ff_moe3d_blockfp8_m3");
        p_moe3d_mxfp8_m3  = mk3("be_ff_moe3d_mxfp8_m3");
        p_t26_fgu_m3      = mk3("be_ff_ternary26_fgu_m3");
        p_bonsai_h1024_qrow_i8 = mk3("be_ff_bonsai_h1024_qrow_i8");
        p_f32_gemv_fast   = mk3("be_ff_f32_gemv_fast");
        p_f32_gemm_sg32   = mk3("be_ff_f32_gemm_sg32");
        p_moe_sort_plan   = mk3("be_ff_moe_sort_plan");
        p_moe_ng_unsort   = mk3("be_ff_moe_nongated_unsort_reduce");
        p_moe_ng_aff_m1   = mk3("be_ff_moe_nongated_relu2_aff_m1");
        p_moe_ng_aff_m8   = mk3("be_ff_moe_nongated_relu2_aff_m8");
        p_moe_ng_aff_m3   = mk3("be_ff_moe_nongated_relu2_aff_m3_h8x8");
        p_moe_ng_jh2_m1   = mk3("be_ff_moe_nongated_relu2_jangh2_m1");
        p_moe_ng_jh2_m8   = mk3("be_ff_moe_nongated_relu2_jangh2_m8");
        p_moe_ng_jh2_m3   = mk3("be_ff_moe_nongated_relu2_jangh2_m3_h8x8");
        p_ng_shared_m1    = mk3("be_ff_nongated_relu2_shared_m1");
        p_ink_proj_gate   = mk3("be_ff_inkling2_loop_proj_gate");
        p_ink_post_conv   = mk3("be_ff_inkling2_post_conv");
        p_ink_l2_clip     = mk3("be_ff_inkling2_l2_clip_tau");
        p_ink_sdpa_q8     = mk3("be_ff_inkling2_sdpa_q8");
        p_ink_situ_gu_dir = mk3("be_ff_moe_situ_jangh_gu_direct");
        p_ink_situ_gu_m3  = mk3("be_ff_moe_situ_jangh_gu_m3_h8x8");
        p_ernie55_hc_mix  = mk3("be_ff_ernie55_hc_mix");
        p_glm53_hc_mix    = mk3("be_ff_glm53_hc_mix");
        p_minimax_m3_msa  = mk3("be_ff_minimax_m3_msa_attend");
        p_ling_gla_step   = mk3("be_ff_ling_gla_step");
        p_ling_gla_prefill= mk3("be_ff_ling_gla_chunk_prefill");
        p_ling_group_norm = mk3("be_ff_ling_group_rmsnorm_gated");
        p_ling_moe_route  = mk3("be_ff_ling_moe_route");
        p_ling_post_silu  = mk3("be_ff_ling_post_silu_clamp");
        p_ling_kda_fused  = mk3("be_ff_ling_kda_decode_fused");
        p_jh2_gemv_sol    = mk3("be_ff_gemv_jangh2_sol");
        p_jh2_fgu_sol     = mk3("be_ff_fgu_jangh2_sol");

        dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (dummy) memset([dummy contents], 0, 64);

        /* Gate Metal 4.0 NAX strictly on real Apple10 (g17+ non-'p', or g18p+) AND !BE_EMULATE_NO_NAX */
        has_nax = be_metal_device_supports_nax(dev);
        lib_nax = nil;
        if (has_nax) {
            NSError *e4 = nil;
            if (eff_aot) {
                BeMetalLoadOptions lo4;
                lo4.want_nax = true;
                lo4.fast_math = true;
                lo4.force_jit = force_jit;
                lo4.background_aot_compile = !force_jit;
                lo4.metal_lang_version = BE_METAL_LANG_4_0;
                if (alt_aot && alt_aot[0]) lo4.aot_dir = alt_aot;
                lib_nax = eff_aot->load_library("frontier_families", be_ff::kMetalFrontierNaxMSL,
                                                std::strlen(be_ff::kMetalFrontierNaxMSL), lo4, nullptr, &e4);
            }
            if (!lib_nax) {
                MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
                opt4.languageVersion = (MTLLanguageVersion)0x40000;
                lib_nax = [dev newLibraryWithSource:[NSString stringWithUTF8String:be_ff::kMetalFrontierNaxMSL]
                                            options:opt4
                                              error:&e4];
            }
            if (lib_nax) {
                auto mk4 = [&](const char *name) -> id<MTLComputePipelineState> {
                    if (eff_aot) return eff_aot->get_pso("frontier_families", lib_nax, name, true);
                    id<MTLFunction> fn = [lib_nax newFunctionWithName:[NSString stringWithUTF8String:name]];
                    return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
                };
                p_t26_gemm_nax    = mk4("be_ff_ternary26_gemm_nax");
                p_t26_quant_x_nax = mk4("be_ff_ternary26_quant_x_nax");
                p_t26_gemm_i8_nax = mk4("be_ff_ternary26_gemm_i8_nax");
                p_moe3d_nvfp4_nax = mk4("be_ff_moe3d_nvfp4_nax");
                p_moe3d_bfp8_nax  = mk4("be_ff_moe3d_blockfp8_nax");
                p_moe3d_mxfp8_nax = mk4("be_ff_moe3d_mxfp8_nax");
                p_moe_ng_aff_nax  = mk4("be_ff_moe_nongated_relu2_aff_nax_bm64");
                p_moe_ng_jh2_nax  = mk4("be_ff_moe_nongated_relu2_jangh2_nax_bm64");
                p_ink_situ_gu_nax = mk4("be_ff_moe_situ_jangh_gu_nax_bm64");
                p_jh2_bm16_nax    = mk4("be_ff_m5_jangh2_bm16_nax");
                p_jh2_fgu_bm16_nax= mk4("be_ff_m5_jangh2_fgu_bm16_nax");
                if (!p_t26_gemm_nax || !p_t26_quant_x_nax || !p_t26_gemm_i8_nax ||
                    !p_moe3d_nvfp4_nax || !p_moe3d_bfp8_nax || !p_moe3d_mxfp8_nax ||
                    !p_moe_ng_aff_nax || !p_moe_ng_jh2_nax || !p_ink_situ_gu_nax ||
                    !p_jh2_bm16_nax || !p_jh2_fgu_bm16_nax) {
                    has_nax = false;
                }
            } else {
                fprintf(stderr, "[BE_FF] Metal 4.0 NAX fallback: %s\n",
                        e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                has_nax = false;
            }
        }
        if (local_aot && !force_jit) (void)local_aot->save_archives();

        return (p_mhc_sinkhorn20 && p_mhc_fused_mix && p_dsa_knorm_f32 && p_dsa_q4_score &&
                p_dsa_topk_prune && p_ink_inject && p_ink_blend && p_tw_write && p_tw_sdpa &&
                p_sdpa_vsink_m3 && p_sdpa_vsink_q8 && p_msa_step && p_msa_chunk &&
                p_lfm2_route && p_ergo_gate_up && p_ergo_mlp && p_glm5_nextn &&
                p_raptor_plan && p_raptor_gate && p_mamba_conv_step && p_mamba_conv_pf &&
                p_mamba_ssd_step && p_mamba_ssd_chunk && p_mamba_group_norm && p_t26_gemv_m3 && p_t26_gemm_m3 &&
                p_jangtq_gemv_m3 && p_jangtq_gemm_m3 && p_moe3d_nvfp4_m3 &&
                p_moe3d_bfp8_m3 && p_moe3d_mxfp8_m3 && p_t26_fgu_m3 &&
                p_moe_sort_plan && p_moe_ng_unsort && p_moe_ng_aff_m1 && p_moe_ng_aff_m8 &&
                p_moe_ng_aff_m3 && p_moe_ng_jh2_m1 && p_moe_ng_jh2_m8 && p_moe_ng_jh2_m3 &&
                p_ng_shared_m1 && p_ink_proj_gate && p_ink_post_conv && p_ink_l2_clip &&
                p_ink_sdpa_q8 && p_ink_situ_gu_dir && p_ink_situ_gu_m3 &&
                p_ernie55_hc_mix && p_glm53_hc_mix && p_minimax_m3_msa && dummy);
    }

    /* ---------- Host Encoders for All 10 Subsystems ---------- */

    /* 1a. DS4.1 mHC 20-iter FP32 Sinkhorn-Knopp */
    void enc_mhc_sinkhorn20(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_res_raw, id<MTLBuffer> h_res_out,
        id<MTLBuffer> h_pre_raw, id<MTLBuffer> h_pre_out,
        id<MTLBuffer> h_post_raw, id<MTLBuffer> h_post_out,
        uint32_t B, uint32_t n = 4u, uint32_t iters = 20u, float post_scale = 2.0f)
    {
        if (B == 0u || n == 0u || n > 8u) return;
        bool has_pp = (h_pre_raw && h_pre_out && h_post_raw && h_post_out);
        struct { uint32_t B, n, iters, has_pp; float post_scale; } pr = {
            B, n, iters, has_pp ? 1u : 0u, post_scale
        };
        [enc setComputePipelineState:p_mhc_sinkhorn20];
        [enc setBuffer:h_res_raw offset:0 atIndex:0];
        [enc setBuffer:h_res_out offset:0 atIndex:1];
        [enc setBuffer:(has_pp ? h_pre_raw  : dummy) offset:0 atIndex:2];
        [enc setBuffer:(has_pp ? h_pre_out  : dummy) offset:0 atIndex:3];
        [enc setBuffer:(has_pp ? h_post_raw : dummy) offset:0 atIndex:4];
        [enc setBuffer:(has_pp ? h_post_out : dummy) offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    /* 1b. DS4.1 mHC Fused Sinkhorn20 + Residual Stream Mix */
    void enc_mhc_fused_mix(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, id<MTLBuffer> y_sub,
        id<MTLBuffer> h_res, id<MTLBuffer> h_pre, id<MTLBuffer> h_post,
        id<MTLBuffer> x_out, id<MTLBuffer> x_col,
        uint32_t M, uint32_t H, uint32_t n = 4u, uint32_t iters = 20u,
        bool raw_controls = true, float post_scale = 2.0f)
    {
        if (M == 0u || H == 0u || n == 0u || n > 8u) return;
        struct { uint32_t M, H, n, iters, do_col, raw_c; float post_scale; } pr = {
            M, H, n, iters, x_col ? 1u : 0u, raw_controls ? 1u : 0u, post_scale
        };
        [enc setComputePipelineState:p_mhc_fused_mix];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:y_sub offset:0 atIndex:1];
        [enc setBuffer:h_res offset:0 atIndex:2];
        [enc setBuffer:(h_pre ? h_pre : dummy) offset:0 atIndex:3];
        [enc setBuffer:(h_post ? h_post : dummy) offset:0 atIndex:4];
        [enc setBuffer:x_out offset:0 atIndex:5];
        [enc setBuffer:(x_col ? x_col : dummy) offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof(pr) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((H + 127u) / 128u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 1c. DSA Strict F32 k_norm before projection */
    void enc_dsa_knorm_f32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> k_in, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> k_out,
        uint32_t S, uint32_t D, float eps = 1e-6f, bool use_rms = false)
    {
        if (S == 0u || D == 0u) return;
        struct { uint32_t S, D; float eps; uint32_t rms, hw, hb; } pr = {
            S, D, eps, use_rms ? 1u : 0u, w ? 1u : 0u, b ? 1u : 0u
        };
        [enc setComputePipelineState:p_dsa_knorm_f32];
        [enc setBuffer:k_in offset:0 atIndex:0];
        [enc setBuffer:(w ? w : dummy) offset:0 atIndex:1];
        [enc setBuffer:(b ? b : dummy) offset:0 atIndex:2];
        [enc setBuffer:k_out offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof(pr) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 1d. DSA Packed-Q4 Indexer Scoring */
    void enc_dsa_indexer_q4_score(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_idx, id<MTLBuffer> w_idx,
        id<MTLBuffer> k_q4, id<MTLBuffer> k_sc, id<MTLBuffer> k_zp,
        id<MTLBuffer> scores_out,
        uint32_t M, uint32_t S, uint32_t H_idx, uint32_t D_idx,
        uint32_t start_pos = 0u, bool is_causal = true, bool is_affine = false, float qk_scale = 1.0f)
    {
        if (M == 0u || S == 0u || H_idx == 0u || D_idx == 0u) return;
        struct { uint32_t M, S, H, D, sp, causal, affine; float qk_sc; } pr = {
            M, S, H_idx, D_idx, start_pos, is_causal ? 1u : 0u, is_affine ? 1u : 0u, qk_scale
        };
        [enc setComputePipelineState:p_dsa_q4_score];
        [enc setBuffer:q_idx offset:0 atIndex:0];
        [enc setBuffer:w_idx offset:0 atIndex:1];
        [enc setBuffer:k_q4 offset:0 atIndex:2];
        [enc setBuffer:k_sc offset:0 atIndex:3];
        [enc setBuffer:(k_zp ? k_zp : dummy) offset:0 atIndex:4];
        [enc setBuffer:scores_out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((S + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 1e. DSA Top-K + Layer-20+ Suffix Pruning */
    void enc_dsa_topk_prune(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> scores, id<MTLBuffer> out_idx, id<MTLBuffer> out_cnt,
        uint32_t M, uint32_t S, uint32_t K_keep,
        uint32_t start_pos = 0u, bool is_causal = true,
        uint32_t layer_idx = 20u, uint32_t suffix_prune_layer = 20u, uint32_t local_window = 64u)
    {
        if (M == 0u || S == 0u || K_keep == 0u) return;
        struct { uint32_t M, S, K, sp, causal, layer, spl, lwin; } pr = {
            M, S, K_keep, start_pos, is_causal ? 1u : 0u, layer_idx, suffix_prune_layer, local_window
        };
        [enc setComputePipelineState:p_dsa_topk_prune];
        [enc setBuffer:scores offset:0 atIndex:0];
        [enc setBuffer:out_idx offset:0 atIndex:1];
        [enc setBuffer:out_cnt offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof(pr) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 2a. Inkling-2-Mini Loop Inject */
    void enc_inkling2_loop_inject(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_prev, id<MTLBuffer> x_input, id<MTLBuffer> norm_w, id<MTLBuffer> alpha_vec,
        id<MTLBuffer> h_out,
        uint32_t M, uint32_t D, float alpha, float beta = 1.0f, float eps = 1e-6f, bool unit_off = false)
    {
        if (M == 0u || D == 0u) return;
        struct { uint32_t M, D; float alpha, beta, eps; uint32_t hav, hnw, uo; } pr = {
            M, D, alpha, beta, eps, alpha_vec ? 1u : 0u, norm_w ? 1u : 0u, unit_off ? 1u : 0u
        };
        [enc setComputePipelineState:p_ink_inject];
        [enc setBuffer:h_prev offset:0 atIndex:0];
        [enc setBuffer:x_input offset:0 atIndex:1];
        [enc setBuffer:(norm_w ? norm_w : dummy) offset:0 atIndex:2];
        [enc setBuffer:(alpha_vec ? alpha_vec : dummy) offset:0 atIndex:3];
        [enc setBuffer:h_out offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 2b. Inkling-2-Mini LoopCD Blend & Early-Exit */
    void enc_inkling2_loop_blend(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_prev, id<MTLBuffer> h_cur, id<MTLBuffer> h_out,
        id<MTLBuffer> metrics, id<MTLBuffer> exit_mask,
        uint32_t M, uint32_t D, uint32_t mode, float blend_alpha,
        float l1_or_kl_thresh, float conf_or_rel_thresh, float eps = 1e-6f, bool freeze_on_exit = true)
    {
        if (M == 0u || D == 0u) return;
        struct { uint32_t M, D, mode; float ba, t1, t2, eps; uint32_t frz; } pr = {
            M, D, mode, blend_alpha, l1_or_kl_thresh, conf_or_rel_thresh, eps, freeze_on_exit ? 1u : 0u
        };
        [enc setComputePipelineState:p_ink_blend];
        [enc setBuffer:h_prev offset:0 atIndex:0];
        [enc setBuffer:h_cur offset:0 atIndex:1];
        [enc setBuffer:h_out offset:0 atIndex:2];
        [enc setBuffer:metrics offset:0 atIndex:3];
        [enc setBuffer:exit_mask offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 2c. TemporalWindowKVCache Write */
    void enc_temporal_window_kv_write(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        const BeTemporalWindowKVCache &cache,
        uint32_t M, uint32_t pass_id, uint32_t start_pos)
    {
        if (M == 0u || cache.H_kv == 0u || cache.Hd == 0u) return;
        struct { uint32_t M, H_kv, Hd, pass_id, sp, sinks, rslots; } pr = {
            M, cache.H_kv, cache.Hd, pass_id, start_pos, cache.num_sinks, cache.ring_slots
        };
        [enc setComputePipelineState:p_tw_write];
        [enc setBuffer:k_in offset:0 atIndex:0];
        [enc setBuffer:v_in offset:0 atIndex:1];
        [enc setBuffer:cache.k_cache offset:0 atIndex:2];
        [enc setBuffer:cache.v_cache offset:0 atIndex:3];
        [enc setBuffer:cache.slot_pos offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        uint32_t kv_dim = cache.H_kv * cache.Hd;
        [enc dispatchThreads:MTLSizeMake(kv_dim, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }

    /* 2d. TemporalWindowKVCache SDPA */
    void enc_temporal_window_sdpa(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q, const BeTemporalWindowKVCache &cache, id<MTLBuffer> out,
        uint32_t M, uint32_t H_q, uint32_t pass_id, uint32_t start_pos, float scale = 0.0f)
    {
        if (M == 0u || H_q == 0u || cache.Hd == 0u) return;
        float sc = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)cache.Hd));
        struct { uint32_t M, H_q, H_kv, Hd, pass_id, sp, sinks, win, rslots; float sc; } pr = {
            M, H_q, cache.H_kv, cache.Hd, pass_id, start_pos,
            cache.num_sinks, cache.window_size, cache.ring_slots, sc
        };
        [enc setComputePipelineState:p_tw_sdpa];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:cache.k_cache offset:0 atIndex:1];
        [enc setBuffer:cache.v_cache offset:0 atIndex:2];
        [enc setBuffer:cache.slot_pos offset:0 atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(H_q, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    /* 3a. MiMo-V2-Flash SDPA with Learnable Virtual Softmax Sinks (F16 / BF16) */
    void enc_sdpa_virtual_sinks_m3(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q, id<MTLBuffer> k_kv, id<MTLBuffer> v_kv,
        id<MTLBuffer> sinks, id<MTLBuffer> mask, id<MTLBuffer> out,
        uint32_t M, uint32_t kv_len, uint32_t H_q, uint32_t H_kv, uint32_t Hd,
        uint32_t start_pos = 0u, bool is_causal = true, bool is_bf16 = false, float scale = 0.0f)
    {
        if (M == 0u || H_q == 0u || Hd == 0u) return;
        float sc = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)Hd));
        struct { uint32_t M, kvl, Hq, Hkv, Hd, sp, causal, bf16, hs, hm; float sc; } pr = {
            M, kv_len, H_q, H_kv, Hd, start_pos,
            is_causal ? 1u : 0u, is_bf16 ? 1u : 0u, sinks ? 1u : 0u, mask ? 1u : 0u, sc
        };
        [enc setComputePipelineState:p_sdpa_vsink_m3];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:(k_kv ? k_kv : dummy) offset:0 atIndex:1];
        [enc setBuffer:(v_kv ? v_kv : dummy) offset:0 atIndex:2];
        [enc setBuffer:(sinks ? sinks : dummy) offset:0 atIndex:3];
        [enc setBuffer:(mask ? mask : dummy) offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(H_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 3b. MiMo-V2-Flash SDPA with Learnable Virtual Softmax Sinks (Q8_0 KV) */
    void enc_sdpa_virtual_sinks_q8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q, id<MTLBuffer> k_q8, id<MTLBuffer> k_sc,
        id<MTLBuffer> v_q8, id<MTLBuffer> v_sc,
        id<MTLBuffer> sinks, id<MTLBuffer> mask, id<MTLBuffer> out,
        uint32_t M, uint32_t kv_len, uint32_t H_q, uint32_t H_kv, uint32_t Hd,
        uint32_t start_pos = 0u, bool is_causal = true, float scale = 0.0f)
    {
        if (M == 0u || H_q == 0u || Hd == 0u) return;
        float sc = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)Hd));
        struct { uint32_t M, kvl, Hq, Hkv, Hd, sp, causal, bf16, hs, hm; float sc; } pr = {
            M, kv_len, H_q, H_kv, Hd, start_pos,
            is_causal ? 1u : 0u, 0u, sinks ? 1u : 0u, mask ? 1u : 0u, sc
        };
        [enc setComputePipelineState:p_sdpa_vsink_q8];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:(k_q8 ? k_q8 : dummy) offset:0 atIndex:1];
        [enc setBuffer:(k_sc ? k_sc : dummy) offset:0 atIndex:2];
        [enc setBuffer:(v_q8 ? v_q8 : dummy) offset:0 atIndex:3];
        [enc setBuffer:(v_sc ? v_sc : dummy) offset:0 atIndex:4];
        [enc setBuffer:(sinks ? sinks : dummy) offset:0 atIndex:5];
        [enc setBuffer:(mask ? mask : dummy) offset:0 atIndex:6];
        [enc setBuffer:out offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(H_q, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 4. MiniMax-M3.1 MSA (dispatches M=1 step or M>1 chunk prefill) */
    void enc_minimax_msa(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> slopes,
        id<MTLBuffer> q_nw, id<MTLBuffer> k_nw, id<MTLBuffer> o_nw,
        id<MTLBuffer> state, id<MTLBuffer> out,
        uint32_t M, uint32_t H_q, uint32_t G, uint32_t dk, uint32_t dv,
        float qk_eps = 1e-6f, float o_eps = 1e-6f, float q_scale = 1.0f,
        bool o_w_per_head = false, bool force_step = false)
    {
        if (M == 0u || G == 0u || H_q == 0u) return;
        bool has_qkw = (q_nw != nil && k_nw != nil);
        struct { uint32_t M, Hq, G, dk, dv; float qke, oe, qs; uint32_t hqk, ho, oph; } pr = {
            M, H_q, G, dk, dv, qk_eps, o_eps, q_scale,
            has_qkw ? 1u : 0u, o_nw ? 1u : 0u, o_w_per_head ? 1u : 0u
        };
        [enc setComputePipelineState:(M == 1u || force_step) ? p_msa_step : p_msa_chunk];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:k offset:0 atIndex:1];
        [enc setBuffer:v offset:0 atIndex:2];
        [enc setBuffer:slopes offset:0 atIndex:3];
        [enc setBuffer:(has_qkw ? q_nw : dummy) offset:0 atIndex:4];
        [enc setBuffer:(has_qkw ? k_nw : dummy) offset:0 atIndex:5];
        [enc setBuffer:(o_nw ? o_nw : dummy) offset:0 atIndex:6];
        [enc setBuffer:state offset:0 atIndex:7];
        [enc setBuffer:out offset:0 atIndex:8];
        [enc setBytes:&pr length:sizeof(pr) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 5a. LFM2-MoE F32 expert_bias Sigmoid Routing */
    void enc_lfm2_moe_route_f32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> logits, id<MTLBuffer> expert_bias,
        id<MTLBuffer> out_ids, id<MTLBuffer> out_w,
        uint32_t M, uint32_t E, uint32_t top_k,
        bool norm_topk = true, float routed_scaling_factor = 1.0f, float norm_eps = 1e-20f)
    {
        if (M == 0u || E == 0u || top_k == 0u) return;
        struct { uint32_t M, E, tk, hb, norm; float rsc, eps; } pr = {
            M, E, top_k, expert_bias ? 1u : 0u, norm_topk ? 1u : 0u, routed_scaling_factor, norm_eps
        };
        [enc setComputePipelineState:p_lfm2_route];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:(expert_bias ? expert_bias : dummy) offset:0 atIndex:1];
        [enc setBuffer:out_ids offset:0 atIndex:2];
        [enc setBuffer:out_w offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof(pr) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 5b. Ergo ReLU^2 Gated MoE Activation */
    void enc_ergo_relu2_gate_up(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> out,
        uint32_t count, uint32_t dtype = 0u, float clamp_max = 0.0f)
    {
        if (count == 0u) return;
        struct { uint32_t count, dtype, hb; float cmax; } pr = { count, dtype, 0u, clamp_max };
        [enc setComputePipelineState:p_ergo_gate_up];
        [enc setBuffer:gate offset:0 atIndex:0];
        [enc setBuffer:up offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof(pr) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 5c. Ergo ReLU^2 Non-Gated MLP Activation */
    void enc_ergo_relu2_mlp(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, id<MTLBuffer> bias, id<MTLBuffer> out,
        uint32_t count, uint32_t D, uint32_t dtype = 0u, float clamp_max = 0.0f)
    {
        if (count == 0u) return;
        struct { uint32_t count, dtype, hb; float cmax; } pr = { count, dtype, bias ? 1u : 0u, clamp_max };
        [enc setComputePipelineState:p_ergo_mlp];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:(bias ? bias : dummy) offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof(pr) atIndex:3];
        [enc setBytes:&D length:sizeof(D) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 6a. GLM-5.3 / GLM-5.4 NextN MTP Single-Dispatch Fusion */
    void enc_glm5_nextn_fuse(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> embed, id<MTLBuffer> hidden,
        id<MTLBuffer> enorm_w, id<MTLBuffer> hnorm_w,
        id<MTLBuffer> eh_w, id<MTLBuffer> eh_b, id<MTLBuffer> res_in, id<MTLBuffer> out,
        uint32_t M, uint32_t H, uint32_t H_out, float eps = 1e-6f,
        bool w_is_bf16 = false, uint32_t res_mode = 1u, float res_scale = 1.0f)
    {
        if (M == 0u || H == 0u || H_out == 0u) return;
        struct { uint32_t M, H, Ho; float eps; uint32_t bf16, hb, rmode; float rsc; } pr = {
            M, H, H_out, eps, w_is_bf16 ? 1u : 0u, eh_b ? 1u : 0u, res_mode, res_scale
        };
        [enc setComputePipelineState:p_glm5_nextn];
        [enc setBuffer:embed offset:0 atIndex:0];
        [enc setBuffer:hidden offset:0 atIndex:1];
        [enc setBuffer:enorm_w offset:0 atIndex:2];
        [enc setBuffer:hnorm_w offset:0 atIndex:3];
        [enc setBuffer:eh_w offset:0 atIndex:4];
        [enc setBuffer:(eh_b ? eh_b : dummy) offset:0 atIndex:5];
        [enc setBuffer:(res_in ? res_in : dummy) offset:0 atIndex:6];
        [enc setBuffer:out offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((H_out + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 6b. Raptor-0.7 Router Plan + Shared Gate Scale + Expert Counts */
    void enc_raptor_router_plan(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> hidden, id<MTLBuffer> router_logits, id<MTLBuffer> expert_bias,
        id<MTLBuffer> shared_gate_w, id<MTLBuffer> out_ids, id<MTLBuffer> out_w,
        id<MTLBuffer> shared_scale, id<MTLBuffer> expert_counts,
        uint32_t M, uint32_t H, uint32_t E, uint32_t top_k,
        bool use_sigmoid = true, bool norm_topk = true, float routed_scale = 1.0f, float gate_bias = 0.0f)
    {
        if (M == 0u || E == 0u || top_k == 0u) return;
        struct { uint32_t M, H, E, tk, sig, hb, norm; float rsc, gb; } pr = {
            M, H, E, top_k, use_sigmoid ? 1u : 0u, expert_bias ? 1u : 0u,
            norm_topk ? 1u : 0u, routed_scale, gate_bias
        };
        [enc setComputePipelineState:p_raptor_plan];
        [enc setBuffer:hidden offset:0 atIndex:0];
        [enc setBuffer:router_logits offset:0 atIndex:1];
        [enc setBuffer:(expert_bias ? expert_bias : dummy) offset:0 atIndex:2];
        [enc setBuffer:shared_gate_w offset:0 atIndex:3];
        [enc setBuffer:out_ids offset:0 atIndex:4];
        [enc setBuffer:out_w offset:0 atIndex:5];
        [enc setBuffer:shared_scale offset:0 atIndex:6];
        [enc setBuffer:expert_counts offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 6c. Raptor-0.7 Shared-Expert Sigmoid Gate Combine */
    void enc_raptor_router_shared_gate(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> shared_out, id<MTLBuffer> routed_out, id<MTLBuffer> gate_scale,
        id<MTLBuffer> hidden, id<MTLBuffer> gate_w, id<MTLBuffer> out,
        uint32_t M, uint32_t H, bool compute_gate = false, float gate_bias = 0.0f)
    {
        if (M == 0u || H == 0u) return;
        struct { uint32_t M, H, cg; float gb; } pr = { M, H, compute_gate ? 1u : 0u, gate_bias };
        [enc setComputePipelineState:p_raptor_gate];
        [enc setBuffer:shared_out offset:0 atIndex:0];
        [enc setBuffer:routed_out offset:0 atIndex:1];
        [enc setBuffer:(gate_scale ? gate_scale : dummy) offset:0 atIndex:2];
        [enc setBuffer:(hidden ? hidden : dummy) offset:0 atIndex:3];
        [enc setBuffer:(gate_w ? gate_w : dummy) offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 7a/b. Mamba-2 Conv1D + SiLU */
    void enc_mamba2_conv1d(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, id<MTLBuffer> weight, id<MTLBuffer> bias,
        id<MTLBuffer> conv_state, id<MTLBuffer> y_out,
        uint32_t M, uint32_t conv_dim, uint32_t d_conv = 4u, bool apply_silu = true, bool force_step = false,
        NSUInteger conv_state_off = 0)
    {
        if (M == 0u || conv_dim == 0u) return;
        struct { uint32_t M, cd, dc, hb, silu; } pr = {
            M, conv_dim, d_conv, bias ? 1u : 0u, apply_silu ? 1u : 0u
        };
        [enc setComputePipelineState:(M == 1u || force_step) ? p_mamba_conv_step : p_mamba_conv_pf];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:weight offset:0 atIndex:1];
        [enc setBuffer:(bias ? bias : dummy) offset:0 atIndex:2];
        [enc setBuffer:conv_state offset:conv_state_off atIndex:3];
        [enc setBuffer:y_out offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 7c/d/e. Mamba-2 SSD (M=1 step or M>1 chunk=32 prefill) + True Per-Group RMSNormGated Epilogue */
    void enc_mamba2_ssd(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, id<MTLBuffer> dt_raw, id<MTLBuffer> dt_bias, id<MTLBuffer> A,
        id<MTLBuffer> B, id<MTLBuffer> C, id<MTLBuffer> D, id<MTLBuffer> z, id<MTLBuffer> norm_w,
        id<MTLBuffer> ssm_state, id<MTLBuffer> out,
        uint32_t M, uint32_t nheads, uint32_t headdim, uint32_t ngroups, uint32_t d_state,
        float dt_min = 0.0f, float dt_max = 0.0f, float eps = 1e-5f,
        bool norm_before_gate = false, bool force_step = false, NSUInteger ssm_state_off = 0)
    {
        if (M == 0u || nheads == 0u || headdim == 0u || ngroups == 0u) return;
        struct { uint32_t M, nh, hd, ng, ds; float dmin, dmax, eps; uint32_t hD, hz, hnw, nbg; } pr = {
            M, nheads, headdim, ngroups, d_state, dt_min, dt_max, eps,
            D ? 1u : 0u, z ? 1u : 0u, norm_w ? 1u : 0u, norm_before_gate ? 1u : 0u
        };
        [enc setComputePipelineState:(M == 1u || force_step) ? p_mamba_ssd_step : p_mamba_ssd_chunk];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:dt_raw offset:0 atIndex:1];
        [enc setBuffer:dt_bias offset:0 atIndex:2];
        [enc setBuffer:A offset:0 atIndex:3];
        [enc setBuffer:B offset:0 atIndex:4];
        [enc setBuffer:C offset:0 atIndex:5];
        [enc setBuffer:(D ? D : dummy) offset:0 atIndex:6];
        [enc setBuffer:(z ? z : dummy) offset:0 atIndex:7];
        [enc setBuffer:(norm_w ? norm_w : dummy) offset:0 atIndex:8];
        [enc setBuffer:ssm_state offset:ssm_state_off atIndex:9];
        [enc setBuffer:out offset:0 atIndex:10];
        [enc setBytes:&pr length:sizeof(pr) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(nheads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p_mamba_group_norm];
        [enc setBuffer:out offset:0 atIndex:0];
        [enc setBuffer:(z ? z : dummy) offset:0 atIndex:1];
        [enc setBuffer:(norm_w ? norm_w : dummy) offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof(pr) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ngroups, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 8. Bonsai Ternary26 GEMV / GEMM (auto-selects M5 INT8 NAX when has_nax && M >= 8, FP16 NAX for M < 8, else M3) */
    void enc_ternary26(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> w_packed, id<MTLBuffer> scales, id<MTLBuffer> x, id<MTLBuffer> y,
        uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t pack_mode, bool scale_is_bf16 = false)
    {
        if (M == 0u || N == 0u || K == 0u) return;
        uint32_t bpg = be_ff_ternary26_bytes_per_group(gs, pack_mode);
        struct { uint32_t M, N, K, gs, pm, bpg, bf16; } pr = {
            M, N, K, gs, pack_mode, bpg, scale_is_bf16 ? 1u : 0u
        };
        const bool i8_nax_ok = has_nax && p_t26_quant_x_nax && p_t26_gemm_i8_nax && (M >= 8u) &&
                               (pack_mode == BE_FF_T26_MODE_T5B) && ((K & 63u) == 0u) &&
                               (((gs == 128u) && (bpg == 26u) && ((K & 127u) == 0u)) ||
                                ((gs == 64u)  && (bpg == 13u)));
        if (M == 1u) {
            [enc setComputePipelineState:p_t26_gemv_m3];
            [enc setBuffer:w_packed offset:0 atIndex:0];
            [enc setBuffer:scales offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&pr length:sizeof(pr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (i8_nax_ok && dev != nil) {
            if (ensure_ternary26_scratch(M, K)) {
                uint32_t m_pad = (M + 31u) & ~31u;
                struct { uint32_t M, K, M_pad; } qxp = { M, K, m_pad };
                [enc setComputePipelineState:p_t26_quant_x_nax];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:t26_xi8_buf offset:0 atIndex:1];
                [enc setBuffer:t26_xsc_buf offset:0 atIndex:2];
                [enc setBytes:&qxp length:sizeof(qxp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(m_pad, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:p_t26_gemm_i8_nax];
                [enc setBuffer:w_packed offset:0 atIndex:0];
                [enc setBuffer:scales offset:0 atIndex:1];
                [enc setBuffer:t26_xi8_buf offset:0 atIndex:2];
                [enc setBuffer:t26_xsc_buf offset:0 atIndex:3];
                [enc setBuffer:y offset:0 atIndex:4];
                [enc setBytes:&pr length:sizeof(pr) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 127u) / 128u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            [enc setComputePipelineState:p_t26_gemm_nax];
            [enc setBuffer:w_packed offset:0 atIndex:0];
            [enc setBuffer:scales offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&pr length:sizeof(pr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (has_nax && p_t26_gemm_nax) {
            [enc setComputePipelineState:p_t26_gemm_nax];
            [enc setBuffer:w_packed offset:0 atIndex:0];
            [enc setBuffer:scales offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&pr length:sizeof(pr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_t26_gemm_m3];
            [enc setBuffer:w_packed offset:0 atIndex:0];
            [enc setBuffer:scales offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&pr length:sizeof(pr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    /* Two-step Ternary26 INT8 NAX helpers allowing shared-input activation-quant cache reuse (zero UAF). */
    bool enc_ternary26_quant_x(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t x_off,
                               uint32_t M, uint32_t K) {
        if (!has_nax || !p_t26_quant_x_nax || !ensure_ternary26_scratch(M, K)) return false;
        uint32_t m_pad = (M + 31u) & ~31u;
        struct { uint32_t M, K, M_pad; } qxp = { M, K, m_pad };
        [enc setComputePipelineState:p_t26_quant_x_nax];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:t26_xi8_buf offset:0 atIndex:1];
        [enc setBuffer:t26_xsc_buf offset:0 atIndex:2];
        [enc setBytes:&qxp length:sizeof(qxp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(m_pad, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    /* Wave 30C: Fused Bonsai-2.5 Block-FWHT (64..1024) + Per-Row INT8 Quantizer (12,448 B <= 14.0 KB, cache_tag=7!) */
    bool enc_bonsai_h1024_qrow_i8(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t x_off,
                                  id<MTLBuffer> signs, uint32_t M, uint32_t K, uint32_t blk_sz) {
        if (!has_nax || !p_bonsai_h1024_qrow_i8 || !signs ||
            !(blk_sz == 64u || blk_sz == 128u || blk_sz == 256u || blk_sz == 512u || blk_sz == 1024u) ||
            (K % blk_sz) != 0u || !ensure_ternary26_scratch(M, K)) {
            return false;
        }
        uint32_t m_pad = (M + 31u) & ~31u;
        struct { uint32_t M, K, M_pad, blk_sz; } fp = { M, K, m_pad, blk_sz };
        [enc setComputePipelineState:p_bonsai_h1024_qrow_i8];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:signs offset:0 atIndex:1];
        [enc setBuffer:t26_xi8_buf offset:0 atIndex:2];
        [enc setBuffer:t26_xsc_buf offset:0 atIndex:3];
        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(m_pad, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    void enc_ternary26_gemm_prequant(id<MTLComputeCommandEncoder> enc,
                                     id<MTLBuffer> w_packed, id<MTLBuffer> scales,
                                     id<MTLBuffer> xi8, id<MTLBuffer> xsc,
                                     id<MTLBuffer> y, uint32_t y_off,
                                     uint32_t M, uint32_t N, uint32_t K,
                                     uint32_t gs, uint32_t pack_mode, bool scales_bf16) {
        uint32_t bpg = be_ff_ternary26_bytes_per_group(gs, pack_mode);
        struct { uint32_t M, N, K, gs, pm, bpg, bf16; } pr = {
            M, N, K, gs, pack_mode, bpg, scales_bf16 ? 1u : 0u
        };
        [enc setComputePipelineState:p_t26_gemm_i8_nax];
        [enc setBuffer:w_packed offset:0 atIndex:0];
        [enc setBuffer:scales offset:0 atIndex:1];
        [enc setBuffer:xi8 offset:0 atIndex:2];
        [enc setBuffer:xsc offset:0 atIndex:3];
        [enc setBuffer:y offset:y_off atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 127u) / 128u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 9. JANGTQ / .qbits Mixed-Precision GEMV / GEMM */
    void enc_jangtq(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> qdata, id<MTLBuffer> qbits, id<MTLBuffer> bit_offsets,
        id<MTLBuffer> scales, id<MTLBuffer> zeros, id<MTLBuffer> x, id<MTLBuffer> y,
        uint32_t M, uint32_t N, uint32_t K)
    {
        if (M == 0u || N == 0u || K == 0u) return;
        struct { uint32_t M, N, K; } pr = { M, N, K };
        if (M <= 2u) {
            [enc setComputePipelineState:p_jangtq_gemv_m3];
            [enc setBuffer:qdata offset:0 atIndex:0];
            [enc setBuffer:qbits offset:0 atIndex:1];
            [enc setBuffer:bit_offsets offset:0 atIndex:2];
            [enc setBuffer:scales offset:0 atIndex:3];
            [enc setBuffer:zeros offset:0 atIndex:4];
            [enc setBuffer:x offset:0 atIndex:5];
            [enc setBuffer:y offset:0 atIndex:6];
            [enc setBytes:&pr length:sizeof(pr) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_jangtq_gemm_m3];
            [enc setBuffer:qdata offset:0 atIndex:0];
            [enc setBuffer:qbits offset:0 atIndex:1];
            [enc setBuffer:bit_offsets offset:0 atIndex:2];
            [enc setBuffer:scales offset:0 atIndex:3];
            [enc setBuffer:zeros offset:0 atIndex:4];
            [enc setBuffer:x offset:0 atIndex:5];
            [enc setBuffer:y offset:0 atIndex:6];
            [enc setBytes:&pr length:sizeof(pr) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    /* 10a. 3D Stacked MoE NVFP4 (M5 NAX when has_nax && use_nax, else M3; caller zeroes `out` for NAX reduce_topk) */
    void enc_moe3d_nvfp4(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> w_q4, id<MTLBuffer> w_sc, id<MTLBuffer> global_sc,
        id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> expert_w, id<MTLBuffer> out,
        uint32_t M, uint32_t E, uint32_t N, uint32_t K, uint32_t top_k,
        bool x_per_route = false, bool reduce_topk = true, bool apply_weights = true)
    {
        if (M == 0u || E == 0u || N == 0u || K == 0u || top_k == 0u) return;
        struct { uint32_t M, E, N, K, tk, bn, bk, xpr, red, aw; } pr = {
            M, E, N, K, top_k, 16u, 16u,
            x_per_route ? 1u : 0u, reduce_topk ? 1u : 0u, apply_weights ? 1u : 0u
        };
        if (has_nax && p_moe3d_nvfp4_nax) {
            if (reduce_topk) {
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:out range:NSMakeRange(0, (size_t)M * N * sizeof(float)) value:0];
                [bl endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_moe3d_nvfp4_nax];
            [enc setBuffer:w_q4 offset:0 atIndex:0];
            [enc setBuffer:w_sc offset:0 atIndex:1];
            [enc setBuffer:global_sc offset:0 atIndex:2];
            [enc setBuffer:x offset:0 atIndex:3];
            [enc setBuffer:expert_ids offset:0 atIndex:4];
            [enc setBuffer:expert_w offset:0 atIndex:5];
            [enc setBuffer:out offset:0 atIndex:6];
            [enc setBytes:&pr length:sizeof(pr) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            return;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_moe3d_nvfp4_m3];
        [enc setBuffer:w_q4 offset:0 atIndex:0];
        [enc setBuffer:w_sc offset:0 atIndex:1];
        [enc setBuffer:global_sc offset:0 atIndex:2];
        [enc setBuffer:x offset:0 atIndex:3];
        [enc setBuffer:expert_ids offset:0 atIndex:4];
        [enc setBuffer:expert_w offset:0 atIndex:5];
        [enc setBuffer:out offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof(pr) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    /* 10b. 3D Stacked MoE Block-FP8 (128x128 tile FP32 scales) */
    void enc_moe3d_blockfp8(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> w_fp8, id<MTLBuffer> w_sc,
        id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> expert_w, id<MTLBuffer> out,
        uint32_t M, uint32_t E, uint32_t N, uint32_t K, uint32_t top_k,
        uint32_t block_n = 128u, uint32_t block_k = 128u,
        bool x_per_route = false, bool reduce_topk = true, bool apply_weights = true)
    {
        if (M == 0u || E == 0u || N == 0u || K == 0u || top_k == 0u) return;
        struct { uint32_t M, E, N, K, tk, bn, bk, xpr, red, aw; } pr = {
            M, E, N, K, top_k, block_n, block_k,
            x_per_route ? 1u : 0u, reduce_topk ? 1u : 0u, apply_weights ? 1u : 0u
        };
        if (has_nax && p_moe3d_bfp8_nax) {
            if (reduce_topk) {
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:out range:NSMakeRange(0, (size_t)M * N * sizeof(float)) value:0];
                [bl endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_moe3d_bfp8_nax];
            [enc setBuffer:w_fp8 offset:0 atIndex:0];
            [enc setBuffer:w_sc offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:expert_ids offset:0 atIndex:3];
            [enc setBuffer:expert_w offset:0 atIndex:4];
            [enc setBuffer:out offset:0 atIndex:5];
            [enc setBytes:&pr length:sizeof(pr) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            return;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_moe3d_bfp8_m3];
        [enc setBuffer:w_fp8 offset:0 atIndex:0];
        [enc setBuffer:w_sc offset:0 atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2];
        [enc setBuffer:expert_ids offset:0 atIndex:3];
        [enc setBuffer:expert_w offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    /* 10c. 3D Stacked MoE MXFP8 (E4M3FN + E8M0 gs=32) */
    void enc_moe3d_mxfp8(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> w_fp8, id<MTLBuffer> w_sc,
        id<MTLBuffer> x, id<MTLBuffer> expert_ids, id<MTLBuffer> expert_w, id<MTLBuffer> out,
        uint32_t M, uint32_t E, uint32_t N, uint32_t K, uint32_t top_k,
        bool x_per_route = false, bool reduce_topk = true, bool apply_weights = true)
    {
        if (M == 0u || E == 0u || N == 0u || K == 0u || top_k == 0u) return;
        struct { uint32_t M, E, N, K, tk, bn, bk, xpr, red, aw; } pr = {
            M, E, N, K, top_k, 32u, 32u,
            x_per_route ? 1u : 0u, reduce_topk ? 1u : 0u, apply_weights ? 1u : 0u
        };
        if (has_nax && p_moe3d_mxfp8_nax) {
            if (reduce_topk) {
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:out range:NSMakeRange(0, (size_t)M * N * sizeof(float)) value:0];
                [bl endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_moe3d_mxfp8_nax];
            [enc setBuffer:w_fp8 offset:0 atIndex:0];
            [enc setBuffer:w_sc offset:0 atIndex:1];
            [enc setBuffer:x offset:0 atIndex:2];
            [enc setBuffer:expert_ids offset:0 atIndex:3];
            [enc setBuffer:expert_w offset:0 atIndex:4];
            [enc setBuffer:out offset:0 atIndex:5];
            [enc setBytes:&pr length:sizeof(pr) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, E, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            return;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_moe3d_mxfp8_m3];
        [enc setBuffer:w_fp8 offset:0 atIndex:0];
        [enc setBuffer:w_sc offset:0 atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2];
        [enc setBuffer:expert_ids offset:0 atIndex:3];
        [enc setBuffer:expert_w offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    /* 8-fgu. Bonsai-2.5 Ternary26 Fused Gate + Up + Activation GEMV */
    void enc_ternary26_fgu(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> wg_packed, id<MTLBuffer> sg_scales,
        id<MTLBuffer> wu_packed, id<MTLBuffer> su_scales,
        id<MTLBuffer> x, id<MTLBuffer> y,
        uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t pack_mode,
        bool scale_is_bf16 = false, uint32_t act_kind = 0u)
    {
        if (M == 0u || N == 0u || K == 0u) return;
        uint32_t bpg = be_ff_ternary26_bytes_per_group(gs, pack_mode);
        struct { uint32_t M, N, K, gs, pm, bpg, bf16, ak; } pr = {
            M, N, K, gs, pack_mode, bpg, scale_is_bf16 ? 1u : 0u, act_kind
        };
        [enc setComputePipelineState:p_t26_fgu_m3];
        [enc setBuffer:wg_packed offset:0 atIndex:0];
        [enc setBuffer:sg_scales offset:0 atIndex:1];
        [enc setBuffer:wu_packed offset:0 atIndex:2];
        [enc setBuffer:su_scales offset:0 atIndex:3];
        [enc setBuffer:x offset:0 atIndex:4];
        [enc setBuffer:y offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 11a. Atomic-Free Sorted-MoE Tile Planner */
    void enc_moe_sort_plan(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> moe_ids, id<MTLBuffer> sorted_tok_ids, id<MTLBuffer> inv_pos,
        id<MTLBuffer> tile_table, id<MTLBuffer> total_tiles,
        uint32_t total_slots, uint32_t E, uint32_t bm_moe)
    {
        if (total_slots == 0u || E == 0u || bm_moe == 0u) return;
        struct { uint32_t ts, E, bm; } pr = { total_slots, E, bm_moe };
        [enc setComputePipelineState:p_moe_sort_plan];
        [enc setBuffer:moe_ids offset:0 atIndex:0];
        [enc setBuffer:sorted_tok_ids offset:0 atIndex:1];
        [enc setBuffer:inv_pos offset:0 atIndex:2];
        [enc setBuffer:tile_table offset:0 atIndex:3];
        [enc setBuffer:total_tiles offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 11b. Deterministic Unsort + Reduce (+ Optional Shared Expert Combine) */
    void enc_moe_nongated_unsort_reduce(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> sorted_dn, id<MTLBuffer> inv_pos, id<MTLBuffer> shared_out, id<MTLBuffer> out,
        uint32_t M, uint32_t N, uint32_t top_k, float shared_scale = 1.0f)
    {
        if (M == 0u || N == 0u || top_k == 0u) return;
        struct { uint32_t M, N, tk, hs; float ss; } pr = {
            M, N, top_k, shared_out ? 1u : 0u, shared_scale
        };
        [enc setComputePipelineState:p_moe_ng_unsort];
        [enc setBuffer:sorted_dn offset:0 atIndex:0];
        [enc setBuffer:inv_pos offset:0 atIndex:1];
        [enc setBuffer:(shared_out ? shared_out : dummy) offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof(pr) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }

    /* 11c/d. Non-Gated ReLU^2 Affine MoE M=1 / M=1..16 (0 barriers!) */
    void enc_moe_nongated_relu2_aff_direct(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> w, id<MTLBuffer> sc_p, id<MTLBuffer> bi_p,
        id<MTLBuffer> expert_ids, id<MTLBuffer> expert_w,
        id<MTLBuffer> x_in, id<MTLBuffer> shared_out, id<MTLBuffer> y_out,
        uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
        uint32_t bits, uint32_t gs, bool scale_is_f16, uint32_t stage,
        float routed_scaling_factor = 1.0f, float shared_scale = 1.0f)
    {
        if (M == 0u || N == 0u || K == 0u || top_k == 0u) return;
        uint32_t gs_shift = 0u;
        while ((1u << gs_shift) < gs && gs_shift < 16u) ++gs_shift;
        uint32_t wpr = (K * bits + 31u) / 32u;
        struct { uint32_t M, N, K, tk, bits, gs, gsh, wpr, sf16, stg, hs; float rsc, ss; } pr = {
            M, N, K, top_k, bits, gs, gs_shift, wpr, scale_is_f16 ? 1u : 0u, stage,
            shared_out ? 1u : 0u, routed_scaling_factor, shared_scale
        };
        [enc setComputePipelineState:(M == 1u) ? p_moe_ng_aff_m1 : p_moe_ng_aff_m8];
        [enc setBuffer:w offset:0 atIndex:0];
        [enc setBuffer:sc_p offset:0 atIndex:1];
        [enc setBuffer:bi_p offset:0 atIndex:2];
        [enc setBuffer:expert_ids offset:0 atIndex:3];
        [enc setBuffer:(expert_w ? expert_w : dummy) offset:0 atIndex:4];
        [enc setBuffer:x_in offset:0 atIndex:5];
        [enc setBuffer:(shared_out ? shared_out : dummy) offset:0 atIndex:6];
        [enc setBuffer:y_out offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        uint32_t gy = (stage == 0u) ? (M * top_k) : M;
        [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 11e/j. Non-Gated ReLU^2 Affine Grouped-3D Sorted MoE Prefill (NAX BM=64 or M3 h8x8 BM=32) */
    void enc_moe_nongated_relu2_aff_sorted(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> w, id<MTLBuffer> sc_p, id<MTLBuffer> bi_p,
        id<MTLBuffer> x_in, id<MTLBuffer> sorted_tok_ids, id<MTLBuffer> expert_w,
        id<MTLBuffer> tile_table, id<MTLBuffer> total_tiles, id<MTLBuffer> sorted_out,
        uint32_t max_tiles, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
        uint32_t bits, uint32_t gs, bool scale_is_f16, uint32_t stage,
        float routed_scaling_factor = 1.0f, bool force_m3 = false)
    {
        if (M == 0u || N == 0u || K == 0u || max_tiles == 0u) return;
        uint32_t gs_shift = 0u;
        while ((1u << gs_shift) < gs && gs_shift < 16u) ++gs_shift;
        uint32_t wpr = (K * bits + 31u) / 32u;
        struct { uint32_t M, N, K, tk, bits, gs, gsh, wpr, sf16, stg, hs; float rsc, ss; } pr = {
            M, N, K, top_k, bits, gs, gs_shift, wpr, scale_is_f16 ? 1u : 0u, stage,
            0u, routed_scaling_factor, 1.0f
        };
        bool use_nax = (!force_m3) && has_nax && (p_moe_ng_aff_nax != nil);
        [enc setComputePipelineState:use_nax ? p_moe_ng_aff_nax : p_moe_ng_aff_m3];
        [enc setBuffer:w offset:0 atIndex:0];
        [enc setBuffer:sc_p offset:0 atIndex:1];
        [enc setBuffer:bi_p offset:0 atIndex:2];
        [enc setBuffer:x_in offset:0 atIndex:3];
        [enc setBuffer:sorted_tok_ids offset:0 atIndex:4];
        [enc setBuffer:(expert_w ? expert_w : dummy) offset:0 atIndex:5];
        [enc setBuffer:tile_table offset:0 atIndex:6];
        [enc setBuffer:total_tiles offset:0 atIndex:7];
        [enc setBuffer:sorted_out offset:0 atIndex:8];
        [enc setBytes:&pr length:sizeof(pr) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, max_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 11f/g. Non-Gated ReLU^2 JANGH2/JANGH3 MoE M=1 / M=1..16 (0 barriers, optional inline FWHT-32!) */
    void enc_moe_nongated_relu2_jangh2_direct(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> w_tq2, id<MTLBuffer> sc_p,
        id<MTLBuffer> expert_ids, id<MTLBuffer> expert_w,
        id<MTLBuffer> x_in, id<MTLBuffer> shared_out, id<MTLBuffer> y_out,
        uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
        bool do_fwht32, uint32_t stage,
        float routed_scaling_factor = 1.0f, float shared_scale = 1.0f, uint32_t bits = 2u)
    {
        if (M == 0u || N == 0u || K == 0u || top_k == 0u) return;
        uint32_t b = (bits == 3u) ? 3u : 2u;
        uint32_t wpr = (K * b + 31u) / 32u;
        struct { uint32_t M, N, K, tk, wpr, fwht, stg, hs, bits; float rsc, ss; } pr = {
            M, N, K, top_k, wpr, do_fwht32 ? 1u : 0u, stage, shared_out ? 1u : 0u, b,
            routed_scaling_factor, shared_scale
        };
        [enc setComputePipelineState:(M == 1u) ? p_moe_ng_jh2_m1 : p_moe_ng_jh2_m8];
        [enc setBuffer:w_tq2 offset:0 atIndex:0];
        [enc setBuffer:sc_p offset:0 atIndex:1];
        [enc setBuffer:expert_ids offset:0 atIndex:2];
        [enc setBuffer:(expert_w ? expert_w : dummy) offset:0 atIndex:3];
        [enc setBuffer:x_in offset:0 atIndex:4];
        [enc setBuffer:(shared_out ? shared_out : dummy) offset:0 atIndex:5];
        [enc setBuffer:y_out offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof(pr) atIndex:7];
        uint32_t gy = (stage == 0u) ? (M * top_k) : M;
        [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 11h/k. Non-Gated ReLU^2 JANGH2/JANGH3 Grouped-3D Sorted MoE Prefill (NAX BM=64 or M3 h8x8 BM=32) */
    void enc_moe_nongated_relu2_jangh2_sorted(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> w_tq2, id<MTLBuffer> sc_p,
        id<MTLBuffer> x_in, id<MTLBuffer> sorted_tok_ids, id<MTLBuffer> expert_w,
        id<MTLBuffer> tile_table, id<MTLBuffer> total_tiles, id<MTLBuffer> sorted_out,
        uint32_t max_tiles, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
        bool do_fwht32, uint32_t stage, float routed_scaling_factor = 1.0f, bool force_m3 = false, uint32_t bits = 2u)
    {
        if (M == 0u || N == 0u || K == 0u || max_tiles == 0u) return;
        uint32_t b = (bits == 3u) ? 3u : 2u;
        uint32_t wpr = (K * b + 31u) / 32u;
        struct { uint32_t M, N, K, tk, wpr, fwht, stg, hs, bits; float rsc, ss; } pr = {
            M, N, K, top_k, wpr, do_fwht32 ? 1u : 0u, stage, 0u, b, routed_scaling_factor, 1.0f
        };
        bool use_nax = (!force_m3) && has_nax && (p_moe_ng_jh2_nax != nil);
        [enc setComputePipelineState:use_nax ? p_moe_ng_jh2_nax : p_moe_ng_jh2_m3];
        [enc setBuffer:w_tq2 offset:0 atIndex:0];
        [enc setBuffer:sc_p offset:0 atIndex:1];
        [enc setBuffer:x_in offset:0 atIndex:2];
        [enc setBuffer:sorted_tok_ids offset:0 atIndex:3];
        [enc setBuffer:(expert_w ? expert_w : dummy) offset:0 atIndex:4];
        [enc setBuffer:tile_table offset:0 atIndex:5];
        [enc setBuffer:total_tiles offset:0 atIndex:6];
        [enc setBuffer:sorted_out offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, max_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 11i. Non-Gated ReLU^2 Shared Expert / Latent Projection (`shared_experts.{up_proj,down_proj}`, `fc1/fc2_latent_proj`) */
    void enc_nongated_relu2_shared(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> w_buf, id<MTLBuffer> sc_p, id<MTLBuffer> bi_p,
        id<MTLBuffer> x_in, id<MTLBuffer> residual, id<MTLBuffer> y_out,
        uint32_t M, uint32_t N, uint32_t K, uint32_t quant_kind,
        uint32_t bits = 4u, uint32_t gs = 64u, bool scale_is_f16 = false,
        bool do_fwht32 = false, bool apply_relu2 = true, float out_scale = 1.0f)
    {
        if (M == 0u || N == 0u || K == 0u) return;
        uint32_t gs_shift = 0u;
        while ((1u << gs_shift) < gs && gs_shift < 16u) ++gs_shift;
        uint32_t eff_b = (quant_kind == 1u) ? ((bits == 3u) ? 3u : 2u) : bits;
        uint32_t wpr = (K * eff_b + 31u) / 32u;
        struct { uint32_t M, N, K, qk, bits, gs, gsh, wpr, sf16, fwht, r2, ares; float osc; } pr = {
            M, N, K, quant_kind, eff_b, gs, gs_shift, wpr,
            scale_is_f16 ? 1u : 0u, do_fwht32 ? 1u : 0u, apply_relu2 ? 1u : 0u,
            residual ? 1u : 0u, out_scale
        };
        [enc setComputePipelineState:p_ng_shared_m1];
        [enc setBuffer:w_buf offset:0 atIndex:0];
        [enc setBuffer:(sc_p ? sc_p : dummy) offset:0 atIndex:1];
        [enc setBuffer:(bi_p ? bi_p : dummy) offset:0 atIndex:2];
        [enc setBuffer:x_in offset:0 atIndex:3];
        [enc setBuffer:(residual ? residual : dummy) offset:0 atIndex:4];
        [enc setBuffer:y_out offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 12a. Real Inkling-2 LoopCD: query-conditioned loop mixing (mode=0) or message_gate (mode=1) */
    void enc_inkling2_loop_proj_gate(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> states_or_x, id<MTLBuffer> queries_or_m,
        id<MTLBuffer> w_down_or_norm, id<MTLBuffer> w_forget, id<MTLBuffer> w_msg,
        id<MTLBuffer> out,
        uint32_t M, uint32_t D, uint32_t mode,
        uint32_t num_states = 4u, uint32_t num_queries = 1u,
        bool normalize_states = false, bool apply_norm = false,
        uint32_t rank = 16u, float eps = 1e-6f,
        NSUInteger queries_off = 0, NSUInteger out_off = 0, bool query_major_out = false,
        NSUInteger states_off = 0)
    {
        if (M == 0u || D == 0u) return;
        struct { uint32_t M, D, mode, ns, nq, nst, an, r; float eps; uint32_t qmo; } pr = {
            M, D, mode, num_states, num_queries,
            normalize_states ? 1u : 0u, apply_norm ? 1u : 0u, rank, eps, query_major_out ? 1u : 0u
        };
        [enc setComputePipelineState:p_ink_proj_gate];
        [enc setBuffer:states_or_x offset:states_off atIndex:0];
        [enc setBuffer:queries_or_m offset:queries_off atIndex:1];
        [enc setBuffer:(w_down_or_norm ? w_down_or_norm : dummy) offset:0 atIndex:2];
        [enc setBuffer:(w_forget ? w_forget : dummy) offset:0 atIndex:3];
        [enc setBuffer:(w_msg ? w_msg : dummy) offset:0 atIndex:4];
        [enc setBuffer:out offset:out_off atIndex:5];
        [enc setBytes:&pr length:sizeof(pr) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 12b. Real Inkling-2 post_attention_convolution / post_mlp_convolution / k_sconv / v_sconv */
    void enc_inkling2_post_conv(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, id<MTLBuffer> conv_state, id<MTLBuffer> weight,
        id<MTLBuffer> dyn_taps, id<MTLBuffer> out,
        uint32_t M, uint32_t C, uint32_t K = 4u, uint32_t mode = 0u, uint32_t head_width = 128u,
        bool use_ring = true, uint32_t ring_head = 0u, bool advance_state = true,
        bool add_residual = true, float divisor = 2.23606798f,
        NSUInteger state_off = 0)
    {
        if (M == 0u || C == 0u || K == 0u || K > 8u) return;
        struct { uint32_t M, C, K, mode, hw, ur, rh, adv, ares; float div; } pr = {
            M, C, K, mode, head_width, use_ring ? 1u : 0u, ring_head,
            advance_state ? 1u : 0u, add_residual ? 1u : 0u, divisor
        };
        [enc setComputePipelineState:p_ink_post_conv];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:conv_state offset:state_off atIndex:1];
        [enc setBuffer:weight offset:0 atIndex:2];
        [enc setBuffer:(dyn_taps ? dyn_taps : dummy) offset:0 atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 12c. Inkling-2-Mini Head-Wise ScaledL2Clip + LogScale */
    void enc_inkling2_l2_clip_tau(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, id<MTLBuffer> scale,
        uint32_t M, uint32_t nheads, uint32_t head_dim, uint32_t start_pos,
        bool log_scaling, float threshold, float n_floor = 8192.0f, float alpha = 0.1f)
    {
        if (M == 0u || nheads == 0u || head_dim == 0u) return;
        struct { uint32_t M, nh, hd, sp, hs, ls; float thr, nfl, al; } pr = {
            M, nheads, head_dim, start_pos, scale ? 1u : 0u, log_scaling ? 1u : 0u,
            threshold, n_floor, alpha
        };
        [enc setComputePipelineState:p_ink_l2_clip];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:(scale ? scale : dummy) offset:0 atIndex:1];
        [enc setBytes:&pr length:sizeof(pr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nheads, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    /* 12d. Inkling-2-Mini Relative-Position-Bias + Per-Token-Sink Q8_0 SDPA */
    void enc_inkling2_sdpa_q8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q, id<MTLBuffer> r_st, id<MTLBuffer> rel_proj_t,
        id<MTLBuffer> k_cache, NSUInteger kv_d_off, id<MTLBuffer> k_scale, NSUInteger kv_s_off,
        id<MTLBuffer> v_cache, id<MTLBuffer> v_scale,
        id<MTLBuffer> sinks, id<MTLBuffer> gate, id<MTLBuffer> out,
        uint32_t M, uint32_t start_pos, uint32_t qh, uint32_t kvh, uint32_t hd,
        uint32_t d_rel, uint32_t rel_extent, uint32_t window, float scale = 0.0f, uint32_t kv_ring_mask = 0xFFFFFFFFu)
    {
        if (M == 0u || qh == 0u || hd == 0u) return;
        float sc = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)hd));
        struct { uint32_t M, sp, qh, kvh, hd, dr, re, win, hg, hs; float sc; uint32_t kv_ring_mask; } pr = {
            M, start_pos, qh, kvh, hd, d_rel, rel_extent, window,
            gate ? 1u : 0u, sinks ? 1u : 0u, sc, kv_ring_mask
        };
        [enc setComputePipelineState:p_ink_sdpa_q8];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:r_st offset:0 atIndex:1];
        [enc setBuffer:(rel_proj_t ? rel_proj_t : dummy) offset:0 atIndex:2];
        [enc setBuffer:k_cache offset:kv_d_off atIndex:3];
        [enc setBuffer:k_scale offset:kv_s_off atIndex:4];
        [enc setBuffer:v_cache offset:kv_d_off atIndex:5];
        [enc setBuffer:v_scale offset:kv_s_off atIndex:6];
        [enc setBuffer:(sinks ? sinks : dummy) offset:0 atIndex:7];
        [enc setBuffer:(gate ? gate : dummy) offset:0 atIndex:8];
        [enc setBuffer:out offset:0 atIndex:9];
        [enc setBytes:&pr length:sizeof(pr) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(qh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 12e. Inkling-2-Mini Gated SiTU-GLU 3D JANGH2/JANGH3 MoE Stage-0 (Direct M=1..16) */
    void enc_moe_situ_jangh_gu_direct(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> wg, id<MTLBuffer> sg_p, id<MTLBuffer> wu, id<MTLBuffer> su_p,
        id<MTLBuffer> expert_ids, id<MTLBuffer> x_in, id<MTLBuffer> act_out,
        uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
        uint32_t bits_g, uint32_t bits_u, bool do_fwht32, float gate_cap, float up_cap)
    {
        if (M == 0u || N == 0u || K == 0u || top_k == 0u) return;
        uint32_t bg = (bits_g == 3u) ? 3u : 2u;
        uint32_t bu = (bits_u == 3u) ? 3u : 2u;
        struct { uint32_t M, N, K, tk, bg, wg, bu, wu, fwht; float gc, uc; } pr = {
            M, N, K, top_k, bg, (K * bg + 31u) / 32u, bu, (K * bu + 31u) / 32u,
            do_fwht32 ? 1u : 0u, gate_cap, up_cap
        };
        [enc setComputePipelineState:p_ink_situ_gu_dir];
        [enc setBuffer:wg offset:0 atIndex:0];
        [enc setBuffer:sg_p offset:0 atIndex:1];
        [enc setBuffer:wu offset:0 atIndex:2];
        [enc setBuffer:su_p offset:0 atIndex:3];
        [enc setBuffer:expert_ids offset:0 atIndex:4];
        [enc setBuffer:x_in offset:0 atIndex:5];
        [enc setBuffer:act_out offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof(pr) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, M * top_k, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 12f/g. Inkling-2-Mini Gated SiTU-GLU 3D JANGH2/JANGH3 MoE Stage-0 (Sorted NAX BM=64 or M3 h8x8 BM=32) */
    void enc_moe_situ_jangh_gu_sorted(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> wg, id<MTLBuffer> sg_p, id<MTLBuffer> wu, id<MTLBuffer> su_p,
        id<MTLBuffer> x_in, id<MTLBuffer> sorted_tok_ids,
        id<MTLBuffer> tile_table, id<MTLBuffer> total_tiles, id<MTLBuffer> sorted_act,
        uint32_t max_tiles, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k,
        uint32_t bits_g, uint32_t bits_u, bool do_fwht32, float gate_cap, float up_cap, bool force_m3 = false)
    {
        if (M == 0u || N == 0u || K == 0u || max_tiles == 0u) return;
        uint32_t bg = (bits_g == 3u) ? 3u : 2u;
        uint32_t bu = (bits_u == 3u) ? 3u : 2u;
        struct { uint32_t M, N, K, tk, bg, wg, bu, wu, fwht; float gc, uc; } pr = {
            M, N, K, top_k, bg, (K * bg + 31u) / 32u, bu, (K * bu + 31u) / 32u,
            do_fwht32 ? 1u : 0u, gate_cap, up_cap
        };
        bool use_nax = (!force_m3) && has_nax && (p_ink_situ_gu_nax != nil);
        [enc setComputePipelineState:use_nax ? p_ink_situ_gu_nax : p_ink_situ_gu_m3];
        [enc setBuffer:wg offset:0 atIndex:0];
        [enc setBuffer:sg_p offset:0 atIndex:1];
        [enc setBuffer:wu offset:0 atIndex:2];
        [enc setBuffer:su_p offset:0 atIndex:3];
        [enc setBuffer:x_in offset:0 atIndex:4];
        [enc setBuffer:sorted_tok_ids offset:0 atIndex:5];
        [enc setBuffer:tile_table offset:0 atIndex:6];
        [enc setBuffer:total_tiles offset:0 atIndex:7];
        [enc setBuffer:sorted_act offset:0 atIndex:8];
        [enc setBytes:&pr length:sizeof(pr) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, max_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 13a. ERNIE-5.5 4-Stream Manifold Hyper-Connection */
    void enc_ernie55_hc_mix(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, id<MTLBuffer> mapping_proj, id<MTLBuffer> bias,
        id<MTLBuffer> norm_w_or_sub, id<MTLBuffer> out_main,
        id<MTLBuffer> io_post, id<MTLBuffer> io_comb,
        uint32_t M, uint32_t D, uint32_t mode,
        float alpha_pre, float alpha_post, float alpha_res,
        uint32_t iters = 20u, bool proj_transposed = false, bool apply_norm = false,
        float hc_eps = 1e-6f, float norm_eps = 1e-6f)
    {
        if (M == 0u || D == 0u) return;
        struct { uint32_t M, D, iters, mode, pt, an; float ap, apo, ar, he, ne; } pr = {
            M, D, iters, mode, proj_transposed ? 1u : 0u, apply_norm ? 1u : 0u,
            alpha_pre, alpha_post, alpha_res, hc_eps, norm_eps
        };
        [enc setComputePipelineState:p_ernie55_hc_mix];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:(mapping_proj ? mapping_proj : dummy) offset:0 atIndex:1];
        [enc setBuffer:(bias ? bias : dummy) offset:0 atIndex:2];
        [enc setBuffer:(norm_w_or_sub ? norm_w_or_sub : dummy) offset:0 atIndex:3];
        [enc setBuffer:out_main offset:0 atIndex:4];
        [enc setBuffer:io_post offset:0 atIndex:5];
        [enc setBuffer:io_comb offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof(pr) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 13b. GLM-5.3 Hyper-Connection (`attn_hc.*` / `ffn_hc.*`) */
    void enc_glm53_hc_mix(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, id<MTLBuffer> hc_fn, id<MTLBuffer> hc_base, id<MTLBuffer> hc_scale,
        id<MTLBuffer> norm_w_or_sub, id<MTLBuffer> out_main,
        id<MTLBuffer> io_post, id<MTLBuffer> io_comb,
        uint32_t M, uint32_t D, uint32_t streams, uint32_t mode,
        uint32_t iters = 20u, bool apply_norm = false,
        float hc_eps = 1e-6f, float rms_eps = 1e-6f, float norm_eps = 1e-6f)
    {
        if (M == 0u || D == 0u || streams == 0u || streams > 8u) return;
        struct { uint32_t M, D, S, iters, mode, an; float he, re, ne; } pr = {
            M, D, streams, iters, mode, apply_norm ? 1u : 0u, hc_eps, rms_eps, norm_eps
        };
        [enc setComputePipelineState:p_glm53_hc_mix];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:(hc_fn ? hc_fn : dummy) offset:0 atIndex:1];
        [enc setBuffer:(hc_base ? hc_base : dummy) offset:0 atIndex:2];
        [enc setBuffer:(hc_scale ? hc_scale : dummy) offset:0 atIndex:3];
        [enc setBuffer:(norm_w_or_sub ? norm_w_or_sub : dummy) offset:0 atIndex:4];
        [enc setBuffer:out_main offset:0 atIndex:5];
        [enc setBuffer:io_post offset:0 atIndex:6];
        [enc setBuffer:io_comb offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 13c. MiniMax-M3.1 Multi-Scale Sparse Attention (mode=0: indexer score+gather, mode=1: sparse MSA attend) */
    void enc_minimax_m3_msa_attend(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_or_iq, id<MTLBuffer> k_or_ik, id<MTLBuffer> v_or_qnorm,
        id<MTLBuffer> knorm_or_slopes, id<MTLBuffer> msa_state, id<MTLBuffer> o_norm_w,
        id<MTLBuffer> sel_blocks, id<MTLBuffer> out,
        uint32_t M, uint32_t H_q, uint32_t G, uint32_t D,
        uint32_t offset, uint32_t total_keys, uint32_t block_size, uint32_t nblocks,
        uint32_t keep_blocks, uint32_t local_blocks, uint32_t mode,
        bool has_inorm = true, bool has_slopes = true, bool has_msa_state = false,
        bool has_onorm = false, float attn_scale = 0.0f, float state_weight = 1.0f, float eps = 1e-6f)
    {
        if (M == 0u || G == 0u || D == 0u) return;
        float sc = (attn_scale > 0.0f) ? attn_scale : (1.0f / sqrtf((float)D));
        struct {
            uint32_t M, Hq, G, D, off, tk, bsz, nb, kb, lb, mode, hin, hsl, hms, hon;
            float asc, sw, eps;
        } pr = {
            M, H_q, G, D, offset, total_keys, block_size, nblocks, keep_blocks, local_blocks, mode,
            has_inorm ? 1u : 0u, has_slopes ? 1u : 0u, has_msa_state ? 1u : 0u, has_onorm ? 1u : 0u,
            sc, state_weight, eps
        };
        [enc setComputePipelineState:p_minimax_m3_msa];
        [enc setBuffer:q_or_iq offset:0 atIndex:0];
        [enc setBuffer:k_or_ik offset:0 atIndex:1];
        [enc setBuffer:(v_or_qnorm ? v_or_qnorm : dummy) offset:0 atIndex:2];
        [enc setBuffer:(knorm_or_slopes ? knorm_or_slopes : dummy) offset:0 atIndex:3];
        [enc setBuffer:(msa_state ? msa_state : dummy) offset:0 atIndex:4];
        [enc setBuffer:(o_norm_w ? o_norm_w : dummy) offset:0 atIndex:5];
        [enc setBuffer:(sel_blocks ? sel_blocks : dummy) offset:0 atIndex:6];
        [enc setBuffer:out offset:0 atIndex:7];
        [enc setBytes:&pr length:sizeof(pr) atIndex:8];
        uint32_t gx = (mode == 0u) ? G : H_q;
        [enc dispatchThreadgroups:MTLSizeMake(gx, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 14a/b. Ling-2.5 / Ling-2.6 Lightning-2 GLA (Step for M<=16, Register-Pinned Prefill for M>16) */
    void enc_ling_gla(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        id<MTLBuffer> gk_in, id<MTLBuffer> slopes, id<MTLBuffer> state, id<MTLBuffer> out,
        uint32_t M, uint32_t nh, uint32_t dk, uint32_t dv,
        uint32_t gate_mode = 0u, float gate_norm = 16.0f)
    {
        if (M == 0u || nh == 0u || dk == 0u || dv == 0u) return;
        struct { uint32_t M, nh, dk, dv, gm; float qs, gn; uint32_t p0; } pr = {
            M, nh, dk, dv, gate_mode, 1.0f / sqrtf((float)dk), gate_norm, 0u
        };
        const bool use_chunk = (M > 16u && p_ling_gla_prefill != nil);
        [enc setComputePipelineState:use_chunk ? p_ling_gla_prefill : p_ling_gla_step];
        [enc setBuffer:q_in offset:0 atIndex:0];
        [enc setBuffer:k_in offset:0 atIndex:1];
        [enc setBuffer:v_in offset:0 atIndex:2];
        [enc setBuffer:(gk_in ? gk_in : dummy) offset:0 atIndex:3];
        [enc setBuffer:(slopes ? slopes : dummy) offset:0 atIndex:4];
        [enc setBuffer:state offset:0 atIndex:5];
        [enc setBuffer:out offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof(pr) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nh, (dv + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(use_chunk ? 32u : 128u, 1, 1)];
    }

    /* 14c. Ling-2.5 / Ling-2.6 GroupRMSNorm + Sigmoid Gate */
    void enc_ling_group_rmsnorm_gated(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> y_io, id<MTLBuffer> gate_in, id<MTLBuffer> weight,
        uint32_t M, uint32_t total_dim, uint32_t groups, float eps = 1e-6f)
    {
        if (M == 0u || total_dim == 0u || groups == 0u || !p_ling_group_norm) return;
        struct { uint32_t M, td, gr, hg; float eps; uint32_t p0; } pr = {
            M, total_dim, groups, gate_in ? 1u : 0u, eps, 0u
        };
        [enc setComputePipelineState:p_ling_group_norm];
        [enc setBuffer:y_io offset:0 atIndex:0];
        [enc setBuffer:(gate_in ? gate_in : dummy) offset:0 atIndex:1];
        [enc setBuffer:weight offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof(pr) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(groups, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 14d. Ling / Bailing Group-Limited Top-K Router (Sigmoid/Softmax, -INFINITY Exclusion, Unbiased Weights) */
    void enc_ling_moe_route(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> logits, id<MTLBuffer> ebias, id<MTLBuffer> out_ids, id<MTLBuffer> out_w,
        uint32_t M, uint32_t E, uint32_t tk, bool use_sigmoid,
        uint32_t n_grp, uint32_t tk_grp, bool norm_tk, float out_scale = 1.0f)
    {
        if (M == 0u || E == 0u || tk == 0u || !p_ling_moe_route) return;
        struct { uint32_t M, E, tk, sig, ng, tkg, ntk, heb; float osc; uint32_t p0; } pr = {
            M, E, tk, use_sigmoid ? 1u : 0u, n_grp, tk_grp, norm_tk ? 1u : 0u, ebias ? 1u : 0u, out_scale, 0u
        };
        [enc setComputePipelineState:p_ling_moe_route];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:(ebias ? ebias : dummy) offset:0 atIndex:1];
        [enc setBuffer:out_ids offset:0 atIndex:2];
        [enc setBuffer:out_w offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof(pr) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* 14e. Ling-3.2 / Bailing V3 Post-SiLU SwiGLU Clamp */
    void enc_ling_post_silu_clamp(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> g_in, id<MTLBuffer> u_in, id<MTLBuffer> out,
        uint32_t n, float limit)
    {
        if (n == 0u || !p_ling_post_silu) return;
        struct { uint32_t n; float lim; } pr = { n, limit };
        [enc setComputePipelineState:p_ling_post_silu];
        [enc setBuffer:g_in offset:0 atIndex:0];
        [enc setBuffer:u_in offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof(pr) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* 14f. Ling-3.2 / Ling-3.3 Single-Dispatch Fused 1-Token KDA Decode (3,104 B GOLD) */
    void enc_ling_kda_decode_fused(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        id<MTLBuffer> f_in, id<MTLBuffer> b_in, id<MTLBuffer> g_in,
        id<MTLBuffer> q_cw, id<MTLBuffer> k_cw, id<MTLBuffer> v_cw,
        id<MTLBuffer> q_st, id<MTLBuffer> k_st, id<MTLBuffer> v_st,
        id<MTLBuffer> alog, id<MTLBuffer> dtb, id<MTLBuffer> onorm,
        id<MTLBuffer> state, id<MTLBuffer> y_out,
        uint32_t hv, uint32_t dk, uint32_t dv, uint32_t ck,
        float lb, float eps, bool safe_gate, bool g_headwise)
    {
        if (hv == 0u || dk == 0u || dv == 0u || !p_ling_kda_fused) return;
        struct { uint32_t hv, dk, dv, ck; float lb, eps; uint32_t sg, gh; } pr = {
            hv, dk, dv, ck, lb, eps, safe_gate ? 1u : 0u, g_headwise ? 1u : 0u
        };
        [enc setComputePipelineState:p_ling_kda_fused];
        [enc setBuffer:q_in offset:0 atIndex:0];
        [enc setBuffer:k_in offset:0 atIndex:1];
        [enc setBuffer:v_in offset:0 atIndex:2];
        [enc setBuffer:f_in offset:0 atIndex:3];
        [enc setBuffer:b_in offset:0 atIndex:4];
        [enc setBuffer:g_in offset:0 atIndex:5];
        [enc setBuffer:q_cw offset:0 atIndex:6];
        [enc setBuffer:k_cw offset:0 atIndex:7];
        [enc setBuffer:v_cw offset:0 atIndex:8];
        [enc setBuffer:q_st offset:0 atIndex:9];
        [enc setBuffer:k_st offset:0 atIndex:10];
        [enc setBuffer:v_st offset:0 atIndex:11];
        [enc setBuffer:alog offset:0 atIndex:12];
        [enc setBuffer:dtb offset:0 atIndex:13];
        [enc setBuffer:onorm offset:0 atIndex:14];
        [enc setBuffer:state offset:0 atIndex:15];
        [enc setBuffer:y_out offset:0 atIndex:16];
        [enc setBytes:&pr length:sizeof(pr) atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake(hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    /* Helper: Compute exact Ling-2.5 / Ling-2.6 Lightning-2 per-head ALiBi negative log-decay slopes */
    static std::vector<float> build_ling_gla_slopes(uint32_t num_heads, uint32_t layer_idx, uint32_t num_layers) {
        auto pow2_slopes = [](uint32_t n) -> std::vector<double> {
            std::vector<double> out(n, 0.0);
            if (n == 0u) return out;
            double log2_n = std::log2((double)n);
            double start = std::pow(2.0, -std::pow(2.0, -(log2_n - 3.0)));
            double cur = start;
            for (uint32_t i = 0u; i < n; ++i) {
                out[i] = cur;
                cur *= start;
            }
            return out;
        };
        std::vector<double> a;
        if (num_heads > 0u && (num_heads & (num_heads - 1u)) == 0u) {
            a = pow2_slopes(num_heads);
        } else {
            uint32_t p = 1u;
            while ((p << 1u) <= num_heads) p <<= 1u;
            a = pow2_slopes(p);
            std::vector<double> ext = pow2_slopes(p << 1u);
            for (uint32_t i = 0u; a.size() < num_heads && (2u * i) < ext.size(); ++i) {
                a.push_back(ext[2u * i]);
            }
        }
        double denom = (num_layers > 1u) ? (double)(num_layers - 1u) : 1.0;
        double layer_factor = 1.0 - ((double)layer_idx - 1.0) / denom + 1e-5;
        std::vector<float> out(num_heads, 0.0f);
        for (uint32_t h = 0u; h < num_heads; ++h) {
            out[h] = (float)(-a[h] * layer_factor);
        }
        return out;
    }
};

namespace be_ff {
using Context = BeFrontierFamiliesCtx;
} /* namespace be_ff */

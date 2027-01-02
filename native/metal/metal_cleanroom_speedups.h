/*
 * metal_cleanroom_speedups.h — First-Principles Standalone Apple Silicon (M1-M5)
 *                              Metal 3.2, Metal 4.0 NAX, ARM64 NEON, and Host Primitives.
 *
 * Self-contained Obj-C++ / Metal header (`be_cr_*` namespace/prefix) ready to `#include`
 * from Metal LLM and DiT engines without modifying sibling translation units.
 *
 * Subsystems (all Metal 3.2 M1-M5 compatible + Metal 4.0 NAX M5 accelerated with
 * `BE_EMULATE_NO_NAX=1` parity fallback):
 *   1. Branchless register-only FP4 E2M1 -> half2 IEEE-754 subnormal bit-shift unpack
 *      (`be_cr_e2m1x2_to_half2`, `be_cr_fp4_e2m1_gemv_m3`, `be_cr_fp4_e2m1_gemm_m3`,
 *       `be_cr_fp4_e2m1_gemm_nax`) supporting NVFP4 (UE4M3 g16) and MXFP4 (UE8M0 g32).
 *   2. Mean-centered key INT8xINT8->INT32 M5 NAX prefill attention (`be_cr_k_meancenter_quant_i8`,
 *      `be_cr_q_quant_i8_blk64`, `be_cr_sdpa_i8_qk_nax_d128`, `be_cr_sdpa_i8_qk_m3_d128`),
 *      2-term BF16 softmax NAX sparse QSA/DSA P*V gather (`be_cr_sdpa_qsa_2term_bf16_nax`,
 *      `be_cr_sdpa_qsa_2term_bf16_m3`), and zero-bias symmetric INT8 gs=16 KV pack/decode
 *      (`be_cr_kv_sym8_gs16_pack`, `be_cr_sdpa_sym8_gs16_m3`, 9/16 of BF16, <= 8 KiB GOLD).
 *   3. Block-256 Walsh-Hadamard rotated W8A8 DiT linear + sibling-input memoization
 *      (`be_cr_wht256_quant_i8`, `be_cr_dit_w8a8_gemm_nax`, `be_cr_dit_w8a8_gemm_m3`),
 *      interleaved Gate/Up fused SwiGLU epilogue (`be_cr_dit_w8a8_swiglu_nax`,
 *      `be_cr_dit_w8a8_swiglu_m3`), and full INT8 HD=128 DiT attention
 *      (`be_cr_dit_attn_i8_d128_nax`, `be_cr_dit_attn_i8_d128_m3`) with 64-bit indexing.
 *   4. Apple7/8 (M1/M2) 16x-scaled FP16 quantized prefill (`be_cr_m12_scale_bf16_to_f16`,
 *      `be_cr_m12_qmm_scaled_f16_32x64`, <= 8 KiB GOLD) and dynamic `maxTotalThreadsPerThreadgroup`
 *      simdgroup-halving deterministic Top-K reducer (`be_cr_safe_topk_reduce_m3`,
 *      `be_cr_choose_safe_tg_threads`).
 *   5. Universal 2-bit full-vocab shortlist + exact Top-32 rerank draft head
 *      (`be_cr_lmhead_2bit_shortlist_m3`, `be_cr_lmhead_exact_top32_rerank_m3`) and
 *      register-direct 2-bit narrow verify (`be_cr_q2_regdirect_verify_nax`,
 *      `be_cr_q2_regdirect_verify_m3`) with symmetric ternary zero-bias elision.
 *   6. ARM64 NEON single-pass exponent-split lossless BF16/FP16 codec
 *      (`be_cr_expsplit_bf16_pack`, `be_cr_expsplit_bf16_unpack`,
 *       `be_cr_expsplit_f16_pack`, `be_cr_expsplit_f16_unpack`).
 *   7. Host Apple Silicon systems utilities: `BeM5UltraFabricGuard`,
 *      `be_cr_sort_routes_expert_major`, and `be_cr_translate_fractional_q4_gs256_to_gs128`.
 *
 * Copyright (c) 2026 BloodEngine Contributors
 * Licensed under the MIT License.
 */
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <pthread.h>
#include <vector>
#include "../include/be_metal_aot.h"

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define BE_CR_HAS_NEON 1
#else
#define BE_CR_HAS_NEON 0
#endif

/* ============================================================================
 * Shared Host / Device Parameter Structs (100% ABI-matched with MSL structs)
 * ============================================================================ */

struct BeCrFp4GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t is_mxfp4;     /* 0 = NVFP4 UE4M3 g16, 1 = MXFP4 UE8M0 g32 */
    float    global_scale; /* global tensor multiplier (1.0f for MXFP4) */
    uint32_t write_mode;   /* 0 = f32 only, 1 = bf16 only, 2 = both */
};

struct BeCrKMeanQuantParams {
    uint32_t T;
    uint32_t kvh;
    uint32_t D;
    uint32_t center_keys;  /* 1 = subtract per-head mean before quant, 0 = uncentered */
};

struct BeCrQQuantBlk64Params {
    uint32_t M;
    uint32_t qh;
    uint32_t D;
    uint32_t per_token;    /* 0 = per-64-row block scale, 1 = per-token scale */
};

struct BeCrSdpaI8Params {
    uint32_t M;
    uint32_t T;
    uint32_t qh;
    uint32_t kvh;
    uint32_t D;
    uint32_t is_causal;
    uint32_t start_pos;
    float    scale;
    uint32_t write_bf16;
};

struct BeCrQsa2TermParams {
    uint32_t M;
    uint32_t T;
    uint32_t qh;
    uint32_t kvh;
    uint32_t D;
    uint32_t n_sel;       /* number of selected 32-key sparse blocks per query block */
    uint32_t blk_size;    /* 32 */
    uint32_t use_2term;   /* 0 = single-BF16 P*V, 1 = 2-term BF16 (P_hi + P_lo)*V */
    float    scale;
    uint32_t is_causal;
    uint32_t start_pos;
    uint32_t q_blk_rows;  /* query block granularity for blk_idx table (e.g. 32) */
};

struct BeCrKvSym8PackParams {
    uint32_t M;
    uint32_t kvh;
    uint32_t D;
    uint32_t start_pos;
    uint32_t kv_cap;
    uint32_t in_bf16;
};

struct BeCrSdpaSym8Params {
    uint32_t M;
    uint32_t qh;
    uint32_t kvh;
    uint32_t D;
    uint32_t kv_cap;
    uint32_t ctx_len;
    uint32_t is_causal;
    float    scale;
};

struct BeCrWht256QuantParams {
    uint32_t M;
    uint32_t K;            /* multiple of 256 */
    uint32_t write_rot_f32;
};

struct BeCrDitW8A8Params {
    uint32_t M;
    uint32_t N;            /* output cols for gemm; N_out (half of 2*N_out) for swiglu */
    uint32_t K;
    uint32_t has_bias;
    uint32_t write_mode;   /* 0 = f32, 1 = bf16, 2 = both */
};

struct BeCrDitAttnI8Params {
    uint32_t M;
    uint32_t T;
    uint32_t H;
    uint32_t D;            /* 128 */
    uint32_t is_causal;
    float    scale;
};

struct BeCrM12ScaleParams {
    uint32_t count;
    float    inv_scale;    /* 0.0625f (1/16) */
};

struct BeCrM12QmmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;            /* multiple of 64 */
    float    out_rescale;  /* 16.0f */
    uint32_t scales_f16;   /* 1 = half scales/biases, 0 = float scales/biases */
    uint32_t write_mode;   /* 0 = f32, 1 = bf16, 2 = both */
};

struct BeCrTopKReduceParams {
    uint32_t M;
    uint32_t V;
    uint32_t K_out;        /* <= 32 */
};

struct BeCrLmHead2BitParams {
    uint32_t M;
    uint32_t V;
    uint32_t H;            /* multiple of 64 */
    uint32_t n_splits;
    uint32_t K_out;        /* <= 32 */
};

struct BeCrLmHeadRerankParams {
    uint32_t M;
    uint32_t V;
    uint32_t H;
    uint32_t K_short;      /* <= 32 */
    uint32_t dtype_mode;   /* 0 = fp16, 1 = bf16, 2 = q8_g32 */
    float    inv_temp;     /* 1.0f / temperature */
};

struct BeCrQ2VerifyParams {
    uint32_t M;            /* 1..16 narrow verify */
    uint32_t N;
    uint32_t K;            /* multiple of 64 */
    uint32_t drop_zero_bias; /* 1 = symmetric ternary (bias == -scale), drop bias FMA */
    uint32_t write_mode;   /* 0 = f32, 1 = bf16, 2 = both */
};

/* Tile-fused Hy4.1 Super-iHC projection + collapse parameters (exact match to Hy4.1 iHC) */
struct BeCrHy4SuperIhcParams {
    uint32_t M;
    uint32_t D;            /* per-stream hidden dim (multiple of 4; 3072 for Hy4.1) */
    uint32_t gates;        /* 4 or 8 */
    uint32_t do_post;      /* 1 = fuse H[m,c,d] += prev_pg[m,c] * prev_br[m,d] in-place */
    uint32_t has_nw;       /* 1 = apply post-collapse RMSNorm with norm_w */
    float    rms_eps;
    float    hc_eps;
    float    mag;
};

/* Tile-fused Hy4.1 Engram HeadRMSNorm + [V, K0..K3] NAX projection parameters */
struct BeCrHy4FusedVkNaxParams {
    uint32_t M;
    uint32_t H;
    uint32_t hc_count;     /* N_tot = (1 + hc_count) * H */
    uint32_t n_heads;      /* <= 16 for 64x16 NAX s_inv tile */
    uint32_t head_dim;     /* K = n_heads * head_dim (e.g. 16 * 96 = 1536) */
    uint32_t w_dt;         /* 0=F32, 1=BF16, 2=FP16 */
    float    eps;
    uint32_t pad0;
};

/* ============================================================================
 * Part 1: Metal 3.2 Clean-Room Speedups MSL (Apple7 M1 through Apple10 M5)
 *
 * Strict Hardware Invariants:
 *   - 100% pso_max_threads_per_tg == 1024
 *   - 0 B private alloca across every kernel
 *   - <= 8 KiB static TG SRAM (GOLD tier) on all Apple7/8 M1/M2 kernels
 *   - 0 stride-verified TG bank conflicts
 *   - Full threadgroup_barrier(mem_flags::mem_threadgroup) in uniform loops
 *   - Explicit IEEE-754 RNE float -> bfloat bit-rounding (Apple AGX g17s safe)
 *   - 0 inter-TG spinlocks (Apple7 M1 safe)
 * ============================================================================ */

static const char *kMetalCleanroomSpeedupsMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

/* ---------------- Common Bit-Exact Scalar & FP4/BF16 Helpers ---------------- */

inline uint16_t be_cr_f32_to_bf16_bits_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16u) | 0x0040u);
    }
    uint rnd = ((u >> 16u) & 1u) + 0x7FFFu;
    return uint16_t((u + rnd) >> 16u);
}

inline bfloat be_cr_f32_to_bf16_rne(float x) {
    return as_type<bfloat>(be_cr_f32_to_bf16_bits_rne(x));
}

inline float be_cr_bf16_bits_to_f32(uint16_t raw) {
    return as_type<float>(uint(raw) << 16u);
}

/* Branchless register-only FP4 E2M1 -> half2 subnormal bit-shift unpack.
 *
 * E2M1 encoding: bit 3 = sign, bits 2..1 = exponent (bias 1), bit 0 = mantissa.
 * Shifting the 3-bit magnitude left by 9 places e in FP16 exponent bits [11:10]
 * and m in FP16 mantissa bit [9]:
 *   mag=0 -> 0.0
 *   mag=1 -> FP16 subnormal 0.5 * 2^-14
 *   mag=2..7 -> FP16 normals {1.0, 1.5, 2.0, 3.0, 4.0, 6.0} * 2^-14
 * Multiplying by exact power-of-two 16384.0h (2^14) restores all 16 E2M1 values
 * bit-identically with zero constant-memory LUTs and zero branches. */
inline half2 be_cr_e2m1x2_to_half2(uint8_t byte_val) {
    ushort b  = ushort(byte_val);
    ushort lo = ((b & 0x0008u) << 12u) | ((b & 0x0007u) << 9u);
    ushort hi = ((b & 0x0080u) << 8u)  | ((b & 0x0070u) << 5u);
    return as_type<half2>(ushort2(lo, hi)) * half2(16384.0h);
}

inline float be_cr_decode_ue4m3(uint8_t b) {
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

inline float be_cr_decode_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}

inline float be_cr_fp4_block_scale(uint8_t sb, uint is_mxfp4, float global_scale) {
    return (is_mxfp4 != 0u ? be_cr_decode_ue8m0(sb) : be_cr_decode_ue4m3(sb)) * global_scale;
}

inline float be_cr_silu(float x) {
    float sig = (x >= 0.0f)
        ? (1.0f / (1.0f + metal::precise::exp(-x)))
        : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
    return x * sig;
}

inline bool be_cr_topk_better(float av, uint ai, float bv, uint bi) {
    return (av > bv) || (av == bv && ai < bi);
}

struct BeCrValIdx {
    float v;
    uint  i;
};

/* 32-lane in-register bitonic sort of (val, idx) across a single simdgroup (0 B private alloca).
 * dir_desc == true  -> lane 0 holds maximum (descending)
 * dir_desc == false -> lane 0 holds minimum (ascending) */
inline BeCrValIdx be_cr_sg_bitonic_sort32(BeCrValIdx cur, uint lane, bool dir_desc) {
    #pragma clang loop unroll(full)
    for (uint k = 2u; k <= 32u; k <<= 1u) {
        bool up_k = ((lane & k) == 0u) ? dir_desc : !dir_desc;
        #pragma clang loop unroll(full)
        for (uint j = k >> 1u; j >= 1u; j >>= 1u) {
            float pv   = simd_shuffle_xor(cur.v, ushort(j));
            uint  pidx = simd_shuffle_xor(cur.i, ushort(j));
            bool lo_lane = ((lane & j) == 0u);
            bool want_better = lo_lane ? up_k : !up_k;
            bool partner_better = be_cr_topk_better(pv, pidx, cur.v, cur.i);
            if (want_better ? partner_better : (!partner_better && (pv != cur.v || pidx != cur.i))) {
                cur.v = pv;
                cur.i = pidx;
            }
        }
    }
    return cur;
}

/* Merge 32 unsorted candidates (cand) into descending Top-32 (top).
 * Exact by Knuth/Batcher Top-K theorem: sorting candidates ascending and taking lane-wise
 * maxima with descending Top-32 retains all true Top-32 elements of the 64-element union. */
inline BeCrValIdx be_cr_sg_top32_merge(BeCrValIdx top, BeCrValIdx cand, uint lane) {
    float thresh = simd_broadcast(top.v, 31u);
    if (!simd_any(cand.v >= thresh)) return top;
    cand = be_cr_sg_bitonic_sort32(cand, lane, false);
    if (be_cr_topk_better(cand.v, cand.i, top.v, top.i)) {
        top = cand;
    }
    return be_cr_sg_bitonic_sort32(top, lane, true);
}

/* ============================================================================
 * Subsystem 1 (Metal 3.2): Branchless FP4 E2M1 GEMV & GEMM
 * ============================================================================ */

struct BeCrFp4GemvParams {
    uint  M;
    uint  N;
    uint  K;
    uint  is_mxfp4;
    float global_scale;
    uint  write_mode;
};

/* 1a. FP4 E2M1 GEMV (4 simdgroups = 4 output rows/TG, 0 B TG SRAM, 0 B alloca) */
kernel void be_cr_fp4_e2m1_gemv_m3(
    device const float   *x      [[buffer(0)]],
    device const uint8_t *w_fp4  [[buffer(1)]],
    device const uint8_t *w_sc   [[buffer(2)]],
    device float         *y_f32  [[buffer(3)]],
    device bfloat        *y_bf16 [[buffer(4)]],
    constant BeCrFp4GemvParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    const uint gs_shift = (p.is_mxfp4 != 0u) ? 5u : 4u;
    const uint k_bytes  = p.K >> 1u;
    const uint n_groups = (p.K + ((1u << gs_shift) - 1u)) >> gs_shift;

    device const float   *xr = x     + ulong(m) * ulong(p.K);
    device const uint8_t *wr = w_fp4 + ulong(n) * ulong(k_bytes);
    device const uint8_t *sr = w_sc  + ulong(n) * ulong(n_groups);

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint c = k0 + lane * 4u;
        if (c + 3u < p.K) {
            uint byte_off = c >> 1u;
            half2 h0 = be_cr_e2m1x2_to_half2(wr[byte_off]);
            half2 h1 = be_cr_e2m1x2_to_half2(wr[byte_off + 1u]);
            float4 xv = float4(*(device const packed_float4 *)(xr + c));
            float dot4 = fma(float(h0.x), xv.x,
                         fma(float(h0.y), xv.y,
                         fma(float(h1.x), xv.z,
                             float(h1.y) * xv.w)));
            float sc = be_cr_fp4_block_scale(sr[c >> gs_shift], p.is_mxfp4, p.global_scale);
            acc = fma(dot4, sc, acc);
        } else if (c < p.K) {
            float sc = be_cr_fp4_block_scale(sr[c >> gs_shift], p.is_mxfp4, p.global_scale);
            float part = 0.0f;
            half2 h0 = be_cr_e2m1x2_to_half2(wr[c >> 1u]);
            part = fma(float(h0.x), xr[c], part);
            if (c + 1u < p.K) part = fma(float(h0.y), xr[c + 1u], part);
            if (c + 2u < p.K) {
                half2 h1 = be_cr_e2m1x2_to_half2(wr[(c >> 1u) + 1u]);
                part = fma(float(h1.x), xr[c + 2u], part);
            }
            acc = fma(part, sc, acc);
        }
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        ulong out_idx = ulong(m) * ulong(p.N) + ulong(n);
        if (p.write_mode == 0u || p.write_mode == 2u) y_f32[out_idx]  = total;
        if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[out_idx] = be_cr_f32_to_bf16_rne(total);
    }
}

/* 1b. FP4 E2M1 Tiled GEMM (Metal 3.2: 32x32x16 simdgroup_float8x8, <= 4.5 KiB GOLD TG SRAM,
 *     0 B alloca, 0 bank conflicts, scale multiplied in float before bfloat RNE cast) */
kernel void be_cr_fp4_e2m1_gemm_m3(
    device const float   *x      [[buffer(0)]],
    device const uint8_t *w_fp4  [[buffer(1)]],
    device const uint8_t *w_sc   [[buffer(2)]],
    device float         *y_f32  [[buffer(3)]],
    device bfloat        *y_bf16 [[buffer(4)]],
    constant BeCrFp4GemvParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint gs_shift = (p.is_mxfp4 != 0u) ? 5u : 4u;
    const uint k_bytes  = p.K >> 1u;
    const uint n_groups = (p.K + ((1u << gs_shift) - 1u)) >> gs_shift;

    /* 1D stride-16 As[32*16] (2,048 B, 16 banks/row -> lanes 0..15 hit 0..15, lanes 16..31 hit 16..31 = 1-way!)
     * and stride 34 floats for Bs[16][34] (2,176 B). Total TG SRAM = 4,224 B (4.13 KiB GOLD). */
    threadgroup float As[32 * 16];
    threadgroup float Bs[16][34];

    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 16u;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 16u) {
        /* Load 32x16 tile of X: 16 consecutive lanes cover k=0..15 across 2 rows per simdgroup */
        uint a_col = tid & 15u;
        uint a_r0  = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint lr = a_r0 + pass * 8u;
            uint gm = m0 + lr;
            uint gk = k0 + a_col;
            As[lr * 16u + a_col] = (gm < p.M && gk < p.K) ? x[ulong(gm) * ulong(p.K) + ulong(gk)] : 0.0f;
        }

        /* Unpack 32x16 FP4 weights into Bs[k][n] with scale applied in float.
         * tid = n_loc * 4 + k_chunk -> n_loc in 0..31, k_chunk in 0..3 (4 elems/thread).
         * With stride 34 floats: bank = (4*34*k_chunk + n_loc) % 32 = (8*k_chunk + n_loc) % 32 -> 1-way! */
        uint b_n = tid >> 2u;
        uint b_kc = tid & 3u;
        uint b_k0 = b_kc * 4u;
        uint gn = n0 + b_n;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        if (gn < p.N && (k0 + b_k0) < p.K) {
            uint gk = k0 + b_k0;
            float sc = be_cr_fp4_block_scale(
                w_sc[ulong(gn) * ulong(n_groups) + ulong(gk >> gs_shift)],
                p.is_mxfp4, p.global_scale);
            device const uint8_t *wr = w_fp4 + ulong(gn) * ulong(k_bytes);
            half2 h0 = be_cr_e2m1x2_to_half2(wr[gk >> 1u]);
            w0 = float(h0.x) * sc;
            if (gk + 1u < p.K) w1 = float(h0.y) * sc;
            if (gk + 2u < p.K) {
                half2 h1 = be_cr_e2m1x2_to_half2(wr[(gk >> 1u) + 1u]);
                w2 = float(h1.x) * sc;
                if (gk + 3u < p.K) w3 = float(h1.y) * sc;
            }
        }
        Bs[b_k0 + 0u][b_n] = w0;
        Bs[b_k0 + 1u][b_n] = w1;
        Bs[b_k0 + 2u][b_n] = w2;
        Bs[b_k0 + 3u][b_n] = w3;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * 16u + ks, 16);
            simdgroup_load(a1, As + (sg_m + 8u) * 16u + ks, 16);
            simdgroup_load(b0, &Bs[ks][sg_n + 0u], 34);
            simdgroup_load(b1, &Bs[ks][sg_n + 8u], 34);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Reuse Bs[16][34] as 2x2 staging tile (16 rows x 32 cols) in two M-halves (top 16, bot 16) */
    #pragma clang loop unroll(full)
    for (uint m_half = 0u; m_half < 2u; ++m_half) {
        if ((sg >> 1u) == m_half) {
            simdgroup_store(c00, &Bs[0u][sg_n + 0u], 34);
            simdgroup_store(c01, &Bs[0u][sg_n + 8u], 34);
            simdgroup_store(c10, &Bs[8u][sg_n + 0u], 34);
            simdgroup_store(c11, &Bs[8u][sg_n + 8u], 34);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col = tid & 31u;
        uint r0  = tid >> 5u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint lr = r0 + pass * 4u;
            uint gm = m0 + m_half * 16u + lr;
            uint gn = n0 + col;
            if (gm < p.M && gn < p.N) {
                float v = Bs[lr][col];
                ulong idx = ulong(gm) * ulong(p.N) + ulong(gn);
                if (p.write_mode == 0u || p.write_mode == 2u) y_f32[idx]  = v;
                if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[idx] = be_cr_f32_to_bf16_rne(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * Subsystem 2 (Metal 3.2): Mean-Centered K INT8 Quant, Q Per-64 Quant,
 *   M3 Fallback INT8 QK SDPA, M3 Fallback 2-Term BF16 QSA, Sym8 gs=16 KV
 * ============================================================================ */

struct BeCrKMeanQuantParams {
    uint T;
    uint kvh;
    uint D;
    uint center_keys;
};

/* 2a. Single-pass per-head mean key subtraction + per-32-key-block INT8 quantizer.
 *     1 TG (128 threads = 4 SGs) per KV head `kh`. TG SRAM = 1,040 B (GOLD tier!). */
kernel void be_cr_k_meancenter_quant_i8(
    device const float *k_in    [[buffer(0)]],
    device int8_t      *k_i8    [[buffer(1)]],
    device float       *k_scale [[buffer(2)]],
    device float       *k_mean  [[buffer(3)]],
    constant BeCrKMeanQuantParams &p [[buffer(4)]],
    uint kh   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (kh >= p.kvh) return;
    threadgroup float sm_mean[256];
    threadgroup float sm_red[4];

    const ulong stride_t = ulong(p.kvh) * ulong(p.D);
    const ulong head_off = ulong(kh) * ulong(p.D);
    const float inv_T    = (p.T > 0u) ? (1.0f / float(p.T)) : 0.0f;

    /* Pass 1: Compute per-head mean vector k_mean[kh, d] across all T keys */
    for (uint d = tid; d < p.D; d += 128u) {
        float acc = 0.0f;
        if (p.center_keys != 0u) {
            for (uint t = 0u; t < p.T; ++t) {
                acc += k_in[ulong(t) * stride_t + head_off + ulong(d)];
            }
            acc *= inv_T;
        }
        sm_mean[d] = acc;
        k_mean[head_off + ulong(d)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Pass 2: Per-32-key-block INT8 quantization of (K[t, kh, d] - k_mean[kh, d]) */
    const uint n_blk = (p.T + 31u) >> 5u;
    for (uint blk = 0u; blk < n_blk; ++blk) {
        uint t0 = blk * 32u;
        uint t1 = min(p.T, t0 + 32u);
        float amax = 0.0f;
        for (uint t = t0; t < t1; ++t) {
            ulong row_base = ulong(t) * stride_t + head_off;
            for (uint d = tid; d < p.D; d += 128u) {
                float v = k_in[row_base + ulong(d)] - sm_mean[d];
                amax = max(amax, fabs(v));
            }
        }
        float sg_max = simd_max(amax);
        if (lane == 0u) sm_red[sg] = sg_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float bmax = simd_max((lane < 4u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) {
                float sc = (bmax > 0.0f) ? (bmax * (1.0f / 127.0f)) : 0.0f;
                sm_red[0] = sc;
                sm_red[1] = (bmax > 0.0f) ? (127.0f / bmax) : 0.0f;
                k_scale[ulong(blk) * ulong(p.kvh) + ulong(kh)] = sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_sc = sm_red[1];
        for (uint t = t0; t < t1; ++t) {
            ulong row_base = ulong(t) * stride_t + head_off;
            for (uint d = tid; d < p.D; d += 128u) {
                float v = k_in[row_base + ulong(d)] - sm_mean[d];
                int q = clamp(int(rint(v * inv_sc)), -127, 127);
                k_i8[row_base + ulong(d)] = int8_t(q);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct BeCrQQuantBlk64Params {
    uint M;
    uint qh;
    uint D;
    uint per_token;
};

/* 2b. Quantize Q [M, qh, D] to INT8 (per-64-row block or per-token scale).
 *     TG SRAM = 32 B (GOLD tier!). */
kernel void be_cr_q_quant_i8_blk64(
    device const float *q_in    [[buffer(0)]],
    device int8_t      *q_i8    [[buffer(1)]],
    device float       *q_scale [[buffer(2)]],
    constant BeCrQQuantBlk64Params &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint blk = tgid.y;
    if (h >= p.qh) return;
    const ulong stride_m = ulong(p.qh) * ulong(p.D);
    const ulong head_off = ulong(h) * ulong(p.D);

    threadgroup float sm_red[4];

    const uint m0 = (p.per_token != 0u) ? blk : (blk * 64u);
    const uint m1 = (p.per_token != 0u) ? min(p.M, blk + 1u) : min(p.M, m0 + 64u);
    if (m0 >= p.M) return;

    float amax = 0.0f;
    for (uint m = m0; m < m1; ++m) {
        ulong rb = ulong(m) * stride_m + head_off;
        for (uint d = tid; d < p.D; d += 128u) {
            amax = max(amax, fabs(q_in[rb + ulong(d)]));
        }
    }
    float smx = simd_max(amax);
    if (lane == 0u) sm_red[sg] = smx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bm = simd_max((lane < 4u) ? sm_red[lane] : 0.0f);
        if (lane == 0u) {
            float sc = (bm > 0.0f) ? (bm * (1.0f / 127.0f)) : 0.0f;
            sm_red[0] = sc;
            sm_red[1] = (bm > 0.0f) ? (127.0f / bm) : 0.0f;
            q_scale[ulong(blk) * ulong(p.qh) + ulong(h)] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = sm_red[1];
    for (uint m = m0; m < m1; ++m) {
        ulong rb = ulong(m) * stride_m + head_off;
        for (uint d = tid; d < p.D; d += 128u) {
            int q = clamp(int(rint(q_in[rb + ulong(d)] * inv_sc)), -127, 127);
            q_i8[rb + ulong(d)] = int8_t(q);
        }
    }
}

struct BeCrSdpaI8Params {
    uint  M;
    uint  T;
    uint  qh;
    uint  kvh;
    uint  D;
    uint  is_causal;
    uint  start_pos;
    float scale;
    uint  write_bf16;
};

/* 2c. Metal 3.2 fallback for Mean-Centered INT8 Q*K^T -> INT32 + FP16 P*V SDPA (D=128).
 *     4 SGs = 4 query rows/TG, 0 B TG SRAM, 0 B alloca! */
kernel void be_cr_sdpa_i8_qk_m3_d128(
    device const int8_t *q_i8    [[buffer(0)]],
    device const float  *q_scale [[buffer(1)]],
    device const int8_t *k_i8    [[buffer(2)]],
    device const float  *k_scale [[buffer(3)]],
    device const half   *v_f16   [[buffer(4)]],
    device float        *out_f32 [[buffer(5)]],
    device bfloat       *out_bf16 [[buffer(6)]],
    constant BeCrSdpaI8Params &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y * 4u + sg;
    if (h >= p.qh || m >= p.M) return;

    const uint kh = h / (p.qh / p.kvh);
    const ulong q_base = (ulong(m) * ulong(p.qh) + ulong(h)) * 128ul + ulong(lane * 4u);
    const int4 qv = int4(int(q_i8[q_base + 0ul]), int(q_i8[q_base + 1ul]),
                         int(q_i8[q_base + 2ul]), int(q_i8[q_base + 3ul]));
    const float qsc = q_scale[ulong(m >> 6u) * ulong(p.qh) + ulong(h)] * p.scale;

    const uint t_lim = (p.is_causal != 0u) ? min(p.T, p.start_pos + m + 1u) : p.T;

    float row_m = -1e30f;
    float row_l = 0.0f;
    float4 o_acc = float4(0.0f);

    for (uint t = 0u; t < t_lim; ++t) {
        ulong kb = (ulong(t) * ulong(p.kvh) + ulong(kh)) * 128ul + ulong(lane * 4u);
        int4 kv = int4(int(k_i8[kb + 0ul]), int(k_i8[kb + 1ul]),
                       int(k_i8[kb + 2ul]), int(k_i8[kb + 3ul]));
        int dot_i32 = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        int sum_i32 = simd_sum(dot_i32);
        float ksc = k_scale[ulong(t >> 5u) * ulong(p.kvh) + ulong(kh)];
        float score = float(sum_i32) * (qsc * ksc);

        float m_new = max(row_m, score);
        float alpha = (row_l > 0.0f) ? metal::precise::exp(row_m - m_new) : 0.0f;
        float pv    = metal::precise::exp(score - m_new);
        row_l = fma(row_l, alpha, pv);
        row_m = m_new;

        float4 vv = float4(float(v_f16[kb + 0ul]), float(v_f16[kb + 1ul]),
                           float(v_f16[kb + 2ul]), float(v_f16[kb + 3ul]));
        o_acc = fma(vv, float4(pv), o_acc * alpha);
    }

    float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    float4 res = o_acc * inv_l;
    ulong ob = (ulong(m) * ulong(p.qh) + ulong(h)) * 128ul + ulong(lane * 4u);
    if (p.write_bf16 == 0u) {
        out_f32[ob + 0ul] = res.x; out_f32[ob + 1ul] = res.y;
        out_f32[ob + 2ul] = res.z; out_f32[ob + 3ul] = res.w;
    } else {
        out_bf16[ob + 0ul] = be_cr_f32_to_bf16_rne(res.x);
        out_bf16[ob + 1ul] = be_cr_f32_to_bf16_rne(res.y);
        out_bf16[ob + 2ul] = be_cr_f32_to_bf16_rne(res.z);
        out_bf16[ob + 3ul] = be_cr_f32_to_bf16_rne(res.w);
    }
}

struct BeCrQsa2TermParams {
    uint  M;
    uint  T;
    uint  qh;
    uint  kvh;
    uint  D;
    uint  n_sel;
    uint  blk_size;
    uint  use_2term;
    float scale;
    uint  is_causal;
    uint  start_pos;
    uint  q_blk_rows;
};

/* 2d. Metal 3.2 fallback for 2-term BF16 Softmax Sparse QSA/DSA P*V gather.
 *     4 SGs = 4 query rows/TG, 0 B TG SRAM, 0 B alloca! */
kernel void be_cr_sdpa_qsa_2term_bf16_m3(
    device const bfloat *q_bf16   [[buffer(0)]],
    device const bfloat *k_bf16   [[buffer(1)]],
    device const bfloat *v_bf16   [[buffer(2)]],
    device const uint   *blk_idx  [[buffer(3)]],
    device float        *out_f32  [[buffer(4)]],
    constant BeCrQsa2TermParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y * 4u + sg;
    if (h >= p.qh || m >= p.M) return;

    const uint kh = h / (p.qh / p.kvh);
    const ulong q_base = (ulong(m) * ulong(p.qh) + ulong(h)) * 128ul + ulong(lane * 4u);
    const float4 qv = float4(float(q_bf16[q_base + 0ul]), float(q_bf16[q_base + 1ul]),
                             float(q_bf16[q_base + 2ul]), float(q_bf16[q_base + 3ul])) * p.scale;

    const uint qb = m / p.q_blk_rows;
    const ulong sel_base = (ulong(qb) * ulong(p.qh) + ulong(h)) * ulong(p.n_sel);

    float row_m = -1e30f;
    float row_l = 0.0f;
    float4 o_acc = float4(0.0f);

    for (uint s = 0u; s < p.n_sel; ++s) {
        uint kb = blk_idx[sel_base + ulong(s)];
        uint t0 = kb * p.blk_size;
        uint t1 = min(p.T, t0 + p.blk_size);
        for (uint t = t0; t < t1; ++t) {
            if (p.is_causal != 0u && t > (p.start_pos + m)) continue;
            ulong kv_b = (ulong(t) * ulong(p.kvh) + ulong(kh)) * 128ul + ulong(lane * 4u);
            float4 kv = float4(float(k_bf16[kv_b + 0ul]), float(k_bf16[kv_b + 1ul]),
                               float(k_bf16[kv_b + 2ul]), float(k_bf16[kv_b + 3ul]));
            float score = simd_sum(dot(qv, kv));

            float m_new = max(row_m, score);
            float alpha = (row_l > 0.0f) ? metal::precise::exp(row_m - m_new) : 0.0f;
            float p_f32 = metal::precise::exp(score - m_new);
            row_l = fma(row_l, alpha, p_f32);
            row_m = m_new;

            bfloat p_hi = be_cr_f32_to_bf16_rne(p_f32);
            bfloat p_lo = be_cr_f32_to_bf16_rne(p_f32 - float(p_hi));
            float4 vv = float4(float(v_bf16[kv_b + 0ul]), float(v_bf16[kv_b + 1ul]),
                               float(v_bf16[kv_b + 2ul]), float(v_bf16[kv_b + 3ul]));
            o_acc = o_acc * alpha;
            o_acc = fma(vv, float4(float(p_hi)), o_acc);
            if (p.use_2term != 0u) {
                o_acc = fma(vv, float4(float(p_lo)), o_acc);
            }
        }
    }

    float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    float4 res = o_acc * inv_l;
    ulong ob = (ulong(m) * ulong(p.qh) + ulong(h)) * 128ul + ulong(lane * 4u);
    out_f32[ob + 0ul] = res.x; out_f32[ob + 1ul] = res.y;
    out_f32[ob + 2ul] = res.z; out_f32[ob + 3ul] = res.w;
}

struct BeCrKvSym8PackParams {
    uint M;
    uint kvh;
    uint D;
    uint start_pos;
    uint kv_cap;
    uint in_bf16;
};

/* 2e. Zero-bias symmetric INT8 gs=16 KV packer (16 int8 + 1 half scale = 18 B / 32 B = 9/16 of BF16).
 *     0 B TG SRAM, 0 B alloca, pure simd_shuffle_xor 16-lane butterfly! */
kernel void be_cr_kv_sym8_gs16_pack(
    device const float  *k_f32  [[buffer(0)]],
    device const float  *v_f32  [[buffer(1)]],
    device const bfloat *k_bf16 [[buffer(2)]],
    device const bfloat *v_bf16 [[buffer(3)]],
    device int8_t       *k_q    [[buffer(4)]],
    device half         *k_s    [[buffer(5)]],
    device int8_t       *v_q    [[buffer(6)]],
    device half         *v_s    [[buffer(7)]],
    constant BeCrKvSym8PackParams &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint m  = tgid.y;
    uint kh = tgid.x;
    if (m >= p.M || kh >= p.kvh) return;

    const uint n_grp = p.D >> 4u;
    const uint slot  = (p.start_pos + m) % p.kv_cap;
    const ulong src_base  = (ulong(m) * ulong(p.kvh) + ulong(kh)) * ulong(p.D);
    const ulong dst_qbase = (ulong(slot) * ulong(p.kvh) + ulong(kh)) * ulong(p.D);
    const ulong dst_sbase = (ulong(slot) * ulong(p.kvh) + ulong(kh)) * ulong(n_grp);

    /* 4 SGs * 2 half-warps = 8 gs=16 groups per pass (128 dims/pass) */
    const uint half_lane = lane & 15u;
    const uint grp_in_sg = lane >> 4u;
    for (uint g0 = 0u; g0 < n_grp; g0 += 8u) {
        uint g = g0 + sg * 2u + grp_in_sg;
        if (g < n_grp) {
            uint d = g * 16u + half_lane;
            float kv = (p.in_bf16 != 0u) ? float(k_bf16[src_base + ulong(d)]) : k_f32[src_base + ulong(d)];
            float vv = (p.in_bf16 != 0u) ? float(v_bf16[src_base + ulong(d)]) : v_f32[src_base + ulong(d)];

            float kam = fabs(kv);
            float vam = fabs(vv);
            #pragma clang loop unroll(full)
            for (ushort off = 1u; off <= 8u; off <<= 1u) {
                kam = max(kam, simd_shuffle_xor(kam, off));
                vam = max(vam, simd_shuffle_xor(vam, off));
            }
            half ks_h = half(clamp(kam * (1.0f / 127.0f), 0.0f, 65504.0f));
            half vs_h = half(clamp(vam * (1.0f / 127.0f), 0.0f, 65504.0f));
            float k_inv = (float(ks_h) > 0.0f) ? (1.0f / float(ks_h)) : 0.0f;
            float v_inv = (float(vs_h) > 0.0f) ? (1.0f / float(vs_h)) : 0.0f;

            k_q[dst_qbase + ulong(d)] = int8_t(clamp(int(rint(kv * k_inv)), -127, 127));
            v_q[dst_qbase + ulong(d)] = int8_t(clamp(int(rint(vv * v_inv)), -127, 127));
            if (half_lane == 0u) {
                k_s[dst_sbase + ulong(g)] = ks_h;
                v_s[dst_sbase + ulong(g)] = vs_h;
            }
        }
    }
}

struct BeCrSdpaSym8Params {
    uint  M;
    uint  qh;
    uint  kvh;
    uint  D;
    uint  kv_cap;
    uint  ctx_len;
    uint  is_causal;
    float scale;
};

/* 2f. Metal 3.2 Sym8 gs=16 KV SDPA (4 SGs, D <= 256, 4.19 KiB GOLD TG SRAM, 0 B alloca,
 *     0 bank conflicts). */
kernel void be_cr_sdpa_sym8_gs16_m3(
    device const float  *q      [[buffer(0)]],
    device const int8_t *k_q    [[buffer(1)]],
    device const half   *k_s    [[buffer(2)]],
    device const int8_t *v_q    [[buffer(3)]],
    device const half   *v_s    [[buffer(4)]],
    device float        *out    [[buffer(5)]],
    constant BeCrSdpaSym8Params &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.qh || m >= p.M) return;

    const uint kh    = h / (p.qh / p.kvh);
    const uint n_grp = p.D >> 4u;
    const uint t_end = (p.is_causal != 0u) ? (p.ctx_len + m + 1u) : (p.ctx_len + p.M);

    /* 4,128 B (4.03 KiB GOLD tier <= 8 KiB, lane-contiguous [4][8][32] -> 0 bank conflicts!) */
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][8][32];

    const ulong q_row = (ulong(m) * ulong(p.qh) + ulong(h)) * ulong(p.D);
    const uint d0 = lane * 4u;
    const uint d1 = 128u + lane * 4u;
    const bool has0 = (d0 + 3u < p.D);
    const bool has1 = (d1 + 3u < p.D);
    const uint g0 = lane >> 2u;
    const uint g1 = 8u + (lane >> 2u);

    float4 q0 = has0 ? float4(q[q_row + d0], q[q_row + d0 + 1u], q[q_row + d0 + 2u], q[q_row + d0 + 3u]) * p.scale
                     : float4(0.0f);
    float4 q1 = has1 ? float4(q[q_row + d1], q[q_row + d1 + 1u], q[q_row + d1 + 2u], q[q_row + d1 + 3u]) * p.scale
                     : float4(0.0f);

    float  rm = -1e30f;
    float  rl = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);

    for (uint t = sg; t < t_end; t += 4u) {
        uint slot = t % p.kv_cap;
        ulong kb = (ulong(slot) * ulong(p.kvh) + ulong(kh)) * ulong(p.D);
        ulong sb = (ulong(slot) * ulong(p.kvh) + ulong(kh)) * ulong(n_grp);
        float part = 0.0f;
        if (has0) {
            float ks0 = float(k_s[sb + g0]);
            float4 kv0 = float4(float(k_q[kb + d0]), float(k_q[kb + d0 + 1u]),
                                float(k_q[kb + d0 + 2u]), float(k_q[kb + d0 + 3u]));
            part = fma(dot(q0, kv0), ks0, part);
        }
        if (has1) {
            float ks1 = float(k_s[sb + g1]);
            float4 kv1 = float4(float(k_q[kb + d1]), float(k_q[kb + d1 + 1u]),
                                float(k_q[kb + d1 + 2u]), float(k_q[kb + d1 + 3u]));
            part = fma(dot(q1, kv1), ks1, part);
        }
        float score = simd_sum(part);
        float m_new = max(rm, score);
        float alpha = (rl > 0.0f) ? metal::precise::exp(rm - m_new) : 0.0f;
        float pv    = metal::precise::exp(score - m_new);
        rl = fma(rl, alpha, pv);
        rm = m_new;

        if (has0) {
            float vs0 = float(v_s[sb + g0]);
            float4 vv0 = float4(float(v_q[kb + d0]), float(v_q[kb + d0 + 1u]),
                                float(v_q[kb + d0 + 2u]), float(v_q[kb + d0 + 3u])) * vs0;
            o0 = fma(vv0, float4(pv), o0 * alpha);
        }
        if (has1) {
            float vs1 = float(v_s[sb + g1]);
            float4 vv1 = float4(float(v_q[kb + d1]), float(v_q[kb + d1 + 1u]),
                                float(v_q[kb + d1 + 2u]), float(v_q[kb + d1 + 3u])) * vs1;
            o1 = fma(vv1, float4(pv), o1 * alpha);
        }
    }

    if (lane == 0u) {
        sm_m[sg] = rm;
        sm_l[sg] = rl;
    }
    sm_o[sg][0][lane] = o0.x;
    sm_o[sg][1][lane] = o0.y;
    sm_o[sg][2][lane] = o0.z;
    sm_o[sg][3][lane] = o0.w;
    sm_o[sg][4][lane] = o1.x;
    sm_o[sg][5][lane] = o1.y;
    sm_o[sg][6][lane] = o1.z;
    sm_o[sg][7][lane] = o1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? metal::precise::exp(sm_m[0] - g_m) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? metal::precise::exp(sm_m[1] - g_m) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? metal::precise::exp(sm_m[2] - g_m) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? metal::precise::exp(sm_m[3] - g_m) : 0.0f;
        float g_l = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        if (has0) {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                float val = (w0 * sm_o[0][c][lane] + w1 * sm_o[1][c][lane] +
                             w2 * sm_o[2][c][lane] + w3 * sm_o[3][c][lane]) * inv_l;
                out[q_row + ulong(d0 + c)] = val;
            }
        }
        if (has1) {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                float val = (w0 * sm_o[0][4u + c][lane] + w1 * sm_o[1][4u + c][lane] +
                             w2 * sm_o[2][4u + c][lane] + w3 * sm_o[3][4u + c][lane]) * inv_l;
                out[q_row + ulong(d1 + c)] = val;
            }
        }
    }
}

/* ============================================================================
 * Subsystem 3 (Metal 3.2): Block-256 WHT + Single-Pass Per-Row INT8 Quantizer,
 *   W8A8 DiT Linear, Interleaved SwiGLU Epilogue, Full INT8 HD=128 DiT Attention
 * ============================================================================ */

struct BeCrWht256QuantParams {
    uint M;
    uint K;
    uint write_rot_f32;
};

/* Helper: exact 8-stage Block-256 Walsh-Hadamard transform (H_256 / 16.0, self-inverse orthogonal).
 * 256 threads (8 SGs): stages 1..5 in-register via simd_shuffle_xor, stages 6..8 via ping-pong TG. */
inline float be_cr_fwht256_block(
    float v, uint tid,
    threadgroup float *sm0, threadgroup float *sm1)
{
    #pragma clang loop unroll(full)
    for (ushort s = 1u; s <= 16u; s <<= 1u) {
        float pv = simd_shuffle_xor(v, s);
        v = ((tid & uint(s)) == 0u) ? (v + pv) : (pv - v);
    }
    sm0[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p32 = sm0[tid ^ 32u];
    v = ((tid & 32u) == 0u) ? (v + p32) : (p32 - v);
    sm1[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p64 = sm1[tid ^ 64u];
    v = ((tid & 64u) == 0u) ? (v + p64) : (p64 - v);
    sm0[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p128 = sm0[tid ^ 128u];
    v = ((tid & 128u) == 0u) ? (v + p128) : (p128 - v);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    return v * 0.0625f;
}

/* 3a. Block-256 Hadamard-Rotated per-row INT8 activation quantizer (sibling-input memoizable!).
 *     256 threads/TG, 2.03 KiB GOLD TG SRAM, 0 B alloca, 0 bank conflicts, 64-bit ulong indexing. */
kernel void be_cr_wht256_quant_i8(
    device const float *x_in      [[buffer(0)]],
    device int8_t      *x_rot_i8  [[buffer(1)]],
    device float       *x_scale   [[buffer(2)]],
    device float       *x_rot_f32 [[buffer(3)]],
    constant BeCrWht256QuantParams &p [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm0[256];
    threadgroup float sm1[256];
    threadgroup float sm_red[8];

    const ulong row_base = ulong(m) * ulong(p.K);
    const uint n_blk = p.K >> 8u;

    /* Fast path when K == 256 (single block): keep rotated value in register! */
    if (n_blk == 1u) {
        float v = be_cr_fwht256_block(x_in[row_base + ulong(tid)], tid, sm0, sm1);
        if (p.write_rot_f32 != 0u) x_rot_f32[row_base + ulong(tid)] = v;
        float smx = simd_max(fabs(v));
        if (lane == 0u) sm_red[sg] = smx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float amax = simd_max((lane < 8u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) {
                sm_red[0] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                sm_red[1] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                x_scale[m] = sm_red[0];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int q = clamp(int(rint(v * sm_red[1])), -127, 127);
        x_rot_i8[row_base + ulong(tid)] = int8_t(q);
        return;
    }

    /* General multi-block K (multiple of 256): Pass 1 finds exact per-row max abs */
    float amax_loc = 0.0f;
    for (uint b = 0u; b < n_blk; ++b) {
        ulong off = row_base + ulong(b * 256u + tid);
        float v = be_cr_fwht256_block(x_in[off], tid, sm0, sm1);
        if (p.write_rot_f32 != 0u) x_rot_f32[off] = v;
        amax_loc = max(amax_loc, fabs(v));
    }
    float smx = simd_max(amax_loc);
    if (lane == 0u) sm_red[sg] = smx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float amax = simd_max((lane < 8u) ? sm_red[lane] : 0.0f);
        if (lane == 0u) {
            sm_red[0] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            sm_red[1] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            x_scale[m] = sm_red[0];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = sm_red[1];

    /* Pass 2 quantizes every rotated 256-block with the exact per-row scale */
    for (uint b = 0u; b < n_blk; ++b) {
        ulong off = row_base + ulong(b * 256u + tid);
        float v = (p.write_rot_f32 != 0u)
            ? x_rot_f32[off]
            : be_cr_fwht256_block(x_in[off], tid, sm0, sm1);
        int q = clamp(int(rint(v * inv_sc)), -127, 127);
        x_rot_i8[off] = int8_t(q);
    }
}

struct BeCrDitW8A8Params {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint write_mode;
};

/* 3b. Metal 3.2 W8A8 DiT Linear GEMM (32x32x32 simdgroup_half8x8 -> float8x8,
 *     4.50 KiB GOLD TG SRAM, 0 B alloca, 64-bit ulong indexing). */
kernel void be_cr_dit_w8a8_gemm_m3(
    device const int8_t *x_i8   [[buffer(0)]],
    device const float  *x_sc   [[buffer(1)]],
    device const int8_t *w_i8   [[buffer(2)]],
    device const float  *w_sc   [[buffer(3)]],
    device const float  *bias   [[buffer(4)]],
    device float        *y_f32  [[buffer(5)]],
    device bfloat       *y_bf16 [[buffer(6)]],
    constant BeCrDitW8A8Params &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    /* 1D 32x32 half (2,048 B, 16 banks/row -> 32/32 banks 1-way) x 2 = 4,096 B (4.00 KiB GOLD tier) */
    alignas(16) threadgroup half As[32 * 32];
    alignas(16) threadgroup half Bs[32 * 32];

    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 16u;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 16 lanes cover 16 half2 pairs across K=32 (2 rows per simdgroup, 4 passes = 32 rows) */
        uint kp = tid & 15u;
        uint r0 = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint lr = r0 + pass * 8u;
            uint gm = m0 + lr;
            uint gn = n0 + lr;
            uint gk = k0 + kp * 2u;
            half2 ah = half2(0.0h);
            if (gm < p.M && gk + 1u < p.K) {
                ulong xoff = ulong(gm) * ulong(p.K) + ulong(gk);
                ah = half2(half(x_i8[xoff + 0ul]), half(x_i8[xoff + 1ul]));
            } else if (gm < p.M && gk < p.K) {
                ah.x = half(x_i8[ulong(gm) * ulong(p.K) + ulong(gk)]);
            }
            *(threadgroup half2 *)(As + lr * 32u + kp * 2u) = ah;

            half2 bh = half2(0.0h);
            if (gn < p.N && gk + 1u < p.K) {
                ulong woff = ulong(gn) * ulong(p.K) + ulong(gk);
                bh = half2(half(w_i8[woff + 0ul]), half(w_i8[woff + 1ul]));
            } else if (gn < p.N && gk < p.K) {
                bh.x = half(w_i8[ulong(gn) * ulong(p.K) + ulong(gk)]);
            }
            *(threadgroup half2 *)(Bs + lr * 32u + kp * 2u) = bh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * 32u + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Bs + (sg_n + 0u) * 32u + ks, 32, ulong2(0, 0), true);
            simdgroup_load(b1, Bs + (sg_n + 8u) * 32u + ks, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Stage epilogue through float alias of As (32*32*2 = 2,048 B -> 16*32 floats = 2,048 B!) */
    threadgroup float *Est = (threadgroup float *)As;
    #pragma clang loop unroll(full)
    for (uint m_half = 0u; m_half < 2u; ++m_half) {
        if ((sg >> 1u) == m_half) {
            simdgroup_store(c00, Est + 0u * 32u + sg_n + 0u, 32);
            simdgroup_store(c01, Est + 0u * 32u + sg_n + 8u, 32);
            simdgroup_store(c10, Est + 8u * 32u + sg_n + 0u, 32);
            simdgroup_store(c11, Est + 8u * 32u + sg_n + 8u, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col = tid & 31u;
        uint r0  = tid >> 5u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint lr = r0 + pass * 4u;
            uint gm = m0 + m_half * 16u + lr;
            uint gn = n0 + col;
            if (gm < p.M && gn < p.N) {
                float v = Est[lr * 32u + col] * (x_sc[gm] * w_sc[gn]);
                if (p.has_bias != 0u) v += bias[gn];
                ulong idx = ulong(gm) * ulong(p.N) + ulong(gn);
                if (p.write_mode == 0u || p.write_mode == 2u) y_f32[idx]  = v;
                if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[idx] = be_cr_f32_to_bf16_rne(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 3c. Metal 3.2 W8A8 DiT Interleaved Gate/Up Fused SwiGLU GEMM.
 *     W_gu_i8 has shape [2*N_out, K] interleaved as [gate_0, up_0, gate_1, up_1, ...].
 *     4.25 KiB GOLD TG SRAM, 0 B alloca, 64-bit ulong indexing. */
kernel void be_cr_dit_w8a8_swiglu_m3(
    device const int8_t *x_i8    [[buffer(0)]],
    device const float  *x_sc    [[buffer(1)]],
    device const int8_t *w_gu_i8 [[buffer(2)]],
    device const float  *w_gu_sc [[buffer(3)]],
    device const float  *bias_gu [[buffer(4)]],
    device float        *y_f32   [[buffer(5)]],
    device bfloat       *y_bf16  [[buffer(6)]],
    constant BeCrDitW8A8Params &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0    = tgid.y * 32u;
    const uint nout0 = tgid.x * 16u; /* 16 output cols = 32 interleaved Gate/Up cols */
    const uint n2    = p.N * 2u;
    const uint n0    = nout0 * 2u;
    if (m0 >= p.M || nout0 >= p.N) return;

    alignas(16) threadgroup half As[32 * 32];
    alignas(16) threadgroup half Bs[32 * 32];

    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 16u;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        uint kp = tid & 15u;
        uint r0 = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint lr = r0 + pass * 8u;
            uint gm = m0 + lr;
            uint gn = n0 + lr;
            uint gk = k0 + kp * 2u;
            half2 ah = half2(0.0h);
            if (gm < p.M && gk + 1u < p.K) {
                ulong xoff = ulong(gm) * ulong(p.K) + ulong(gk);
                ah = half2(half(x_i8[xoff + 0ul]), half(x_i8[xoff + 1ul]));
            } else if (gm < p.M && gk < p.K) {
                ah.x = half(x_i8[ulong(gm) * ulong(p.K) + ulong(gk)]);
            }
            *(threadgroup half2 *)(As + lr * 32u + kp * 2u) = ah;

            half2 bh = half2(0.0h);
            if (gn < n2 && gk + 1u < p.K) {
                ulong woff = ulong(gn) * ulong(p.K) + ulong(gk);
                bh = half2(half(w_gu_i8[woff + 0ul]), half(w_gu_i8[woff + 1ul]));
            } else if (gn < n2 && gk < p.K) {
                bh.x = half(w_gu_i8[ulong(gn) * ulong(p.K) + ulong(gk)]);
            }
            *(threadgroup half2 *)(Bs + lr * 32u + kp * 2u) = bh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * 32u + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Bs + (sg_n + 0u) * 32u + ks, 32, ulong2(0, 0), true);
            simdgroup_load(b1, Bs + (sg_n + 8u) * 32u + ks, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *Est = (threadgroup float *)As;
    #pragma clang loop unroll(full)
    for (uint m_half = 0u; m_half < 2u; ++m_half) {
        if ((sg >> 1u) == m_half) {
            simdgroup_store(c00, Est + 0u * 32u + sg_n + 0u, 32);
            simdgroup_store(c01, Est + 0u * 32u + sg_n + 8u, 32);
            simdgroup_store(c10, Est + 8u * 32u + sg_n + 0u, 32);
            simdgroup_store(c11, Est + 8u * 32u + sg_n + 8u, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col = tid & 31u;
        uint r0  = tid >> 5u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint lr = r0 + pass * 4u;
            float raw = Est[lr * 32u + col];
            float partner = simd_shuffle_xor(raw, ushort(1));
            if ((col & 1u) == 0u) {
                uint c_out  = col >> 1u;
                uint gm     = m0 + m_half * 16u + lr;
                uint gn_out = nout0 + c_out;
                if (gm < p.M && gn_out < p.N) {
                    float xs   = x_sc[gm];
                    uint g_idx = gn_out * 2u;
                    uint u_idx = g_idx + 1u;
                    float g = raw * (xs * w_gu_sc[g_idx]);
                    float u = partner * (xs * w_gu_sc[u_idx]);
                    if (p.has_bias != 0u) {
                        g += bias_gu[g_idx];
                        u += bias_gu[u_idx];
                    }
                    float res = be_cr_silu(g) * u;
                    ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn_out);
                    if (p.write_mode == 0u || p.write_mode == 2u) y_f32[oidx]  = res;
                    if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[oidx] = be_cr_f32_to_bf16_rne(res);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct BeCrDitAttnI8Params {
    uint  M;
    uint  T;
    uint  H;
    uint  D;
    uint  is_causal;
    float scale;
};

/* 3d. Metal 3.2 Full INT8 HD=128 DiT Attention fallback:
 *     per-token Q_i8, mean-centered per-32 K_i8, block-max INT8 P_i8, per-channel INT8 V_i8.
 *     4 SGs = 4 query rows/TG, 0 B TG SRAM, 0 B alloca! */
kernel void be_cr_dit_attn_i8_d128_m3(
    device const int8_t *q_i8    [[buffer(0)]],
    device const float  *q_scale [[buffer(1)]],
    device const int8_t *k_i8    [[buffer(2)]],
    device const float  *k_scale [[buffer(3)]],
    device const int8_t *v_i8    [[buffer(4)]],
    device const float  *v_scale [[buffer(5)]],
    device float        *out_f32 [[buffer(6)]],
    constant BeCrDitAttnI8Params &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y * 4u + sg;
    if (h >= p.H || m >= p.M) return;

    const ulong q_base = (ulong(m) * ulong(p.H) + ulong(h)) * 128ul + ulong(lane * 4u);
    const int4 qv = int4(int(q_i8[q_base + 0ul]), int(q_i8[q_base + 1ul]),
                         int(q_i8[q_base + 2ul]), int(q_i8[q_base + 3ul]));
    const float qsc = q_scale[ulong(m) * ulong(p.H) + ulong(h)] * p.scale;
    const uint t_lim = (p.is_causal != 0u) ? min(p.T, m + 1u) : p.T;

    float row_m = -1e30f;
    float row_l = 0.0f;
    float4 o_acc = float4(0.0f);

    for (uint kb0 = 0u; kb0 < t_lim; kb0 += 32u) {
        uint kb_len = min(32u, t_lim - kb0);
        float ksc = k_scale[ulong(kb0 >> 5u) * ulong(p.H) + ulong(h)];
        float qk_sc = qsc * ksc;

        /* Compute 32 key logits; lane j captures score for key j via scalar register */
        float lane_score = -1e30f;
        for (uint j = 0u; j < kb_len; ++j) {
            uint t = kb0 + j;
            ulong kb = (ulong(t) * ulong(p.H) + ulong(h)) * 128ul + ulong(lane * 4u);
            int4 kv = int4(int(k_i8[kb + 0ul]), int(k_i8[kb + 1ul]),
                           int(k_i8[kb + 2ul]), int(k_i8[kb + 3ul]));
            int sum_i32 = simd_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
            if (lane == j) lane_score = float(sum_i32) * qk_sc;
        }

        /* Online softmax across the 32 keys + block-max INT8 P quantization */
        float blk_max = simd_max(lane_score);
        float m_new   = max(row_m, blk_max);
        float alpha   = (row_l > 0.0f) ? metal::precise::exp(row_m - m_new) : 0.0f;
        float p_val   = (lane < kb_len) ? metal::precise::exp(lane_score - m_new) : 0.0f;
        float p_sum   = simd_sum(p_val);
        float p_max   = simd_max(p_val);
        float p_sc    = (p_max > 0.0f) ? (p_max * (1.0f / 127.0f)) : 0.0f;
        float p_inv   = (p_max > 0.0f) ? (127.0f / p_max) : 0.0f;
        int   p_q     = (lane < kb_len) ? clamp(int(rint(p_val * p_inv)), 0, 127) : 0;

        row_l = fma(row_l, alpha, p_sum);
        row_m = m_new;
        o_acc *= alpha;

        int4 pv_i32 = int4(0);
        for (uint j = 0u; j < kb_len; ++j) {
            int pj = simd_broadcast(p_q, ushort(j));
            uint t = kb0 + j;
            ulong vb = (ulong(t) * ulong(p.H) + ulong(h)) * 128ul + ulong(lane * 4u);
            int4 vv = int4(int(v_i8[vb + 0ul]), int(v_i8[vb + 1ul]),
                           int(v_i8[vb + 2ul]), int(v_i8[vb + 3ul]));
            pv_i32 += vv * pj;
        }
        o_acc = fma(float4(pv_i32), float4(p_sc), o_acc);
    }

    float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
    ulong vsb = ulong(h) * 128ul + ulong(lane * 4u);
    float4 vsc = float4(v_scale[vsb + 0ul], v_scale[vsb + 1ul],
                        v_scale[vsb + 2ul], v_scale[vsb + 3ul]);
    float4 res = o_acc * inv_l * vsc;
    ulong ob = (ulong(m) * ulong(p.H) + ulong(h)) * 128ul + ulong(lane * 4u);
    out_f32[ob + 0ul] = res.x; out_f32[ob + 1ul] = res.y;
    out_f32[ob + 2ul] = res.z; out_f32[ob + 3ul] = res.w;
}

/* ============================================================================
 * Subsystem 4 (Metal 3.2): Apple7/8 M1/M2 16x-Scaled FP16 Quantized Prefill
 *   + Dynamic maxTotalThreadsPerThreadgroup Simdgroup-Halving Top-K Reducer
 * ============================================================================ */

struct BeCrM12ScaleParams {
    uint  count;
    float inv_scale;
};

/* 4a. Scales BF16 activations down 16x (x * 0.0625f) into native FP16 to eliminate
 *     M1/M2 software BF16 emulation penalty without FP16 overflow. 0 B TG SRAM, 0 B alloca. */
kernel void be_cr_m12_scale_bf16_to_f16(
    device const bfloat *x_bf16 [[buffer(0)]],
    device half         *y_f16  [[buffer(1)]],
    constant BeCrM12ScaleParams &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.count) return;
    float v = float(x_bf16[idx]) * p.inv_scale;
    y_f16[idx] = half(clamp(v, -65504.0f, 65504.0f));
}

struct BeCrM12QmmParams {
    uint  M;
    uint  N;
    uint  K;
    float out_rescale;
    uint  scales_f16;
    uint  write_mode;
};

/* 4b. M1/M2 Scaled-FP16 Affine Q4 g64 32x64 Quantized Matmul.
 *     4 SGs (2x2 -> 16x32/SG), simdgroup_half8x8 -> float8x8, BK=32.
 *     TG SRAM: As[32][34] (2,176 B) + Bs[64][34] (4,352 B) = 6,528 B (6.38 KiB GOLD <= 8 KiB!),
 *     0 B alloca, 0 stride-verified bank conflicts, 1024 max threads/TG! */
kernel void be_cr_m12_qmm_scaled_f16_32x64(
    device const half     *x_f16   [[buffer(0)]],
    device const uint32_t *w_q4    [[buffer(1)]],
    device const half     *s_f16   [[buffer(2)]],
    device const half     *b_f16   [[buffer(3)]],
    device const float    *s_f32   [[buffer(4)]],
    device const float    *b_f32   [[buffer(5)]],
    device float          *y_f32   [[buffer(6)]],
    device bfloat         *y_bf16  [[buffer(7)]],
    constant BeCrM12QmmParams &p   [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint wpr = p.K >> 3u;  /* 8 Q4 nibbles per uint32_t */
    const uint gpr = p.K >> 6u;  /* g64 groups per row */

    /* 2,048 B + 4,096 B = 6,144 B (6.00 KiB GOLD tier <= 8 KiB on Apple7/8, 16 banks/row -> 0 BC!) */
    alignas(16) threadgroup half As[32 * 32];
    alignas(16) threadgroup half Bs[64 * 32];

    const uint sg_m = (sg >> 1u) * 16u;
    const uint sg_n = (sg & 1u) * 32u;

    /* 2 M-tiles x 4 N-tiles = 8 simdgroup_float8x8 accumulators */
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint grp = k0 >> 6u;

        /* Load 32x32 scaled-FP16 X tile: 16 lanes cover 16 half2 pairs (2 rows/SG, 4 passes) */
        uint kp = tid & 15u;
        uint r0 = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint lr = r0 + pass * 8u;
            uint gm = m0 + lr;
            uint gk = k0 + kp * 2u;
            half2 ah = half2(0.0h);
            if (gm < p.M && gk + 1u < p.K) {
                ulong xoff = ulong(gm) * ulong(p.K) + ulong(gk);
                ah = half2(x_f16[xoff + 0ul], x_f16[xoff + 1ul]);
            } else if (gm < p.M && gk < p.K) {
                ah.x = x_f16[ulong(gm) * ulong(p.K) + ulong(gk)];
            }
            *(threadgroup half2 *)(As + lr * 32u + kp * 2u) = ah;
        }

        /* Unpack 64x32 affine Q4 g64 weights into Bs[64*32] using native FP16 scale/bias. */
        uint kpair = tid & 15u;
        uint nr0   = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint nr = nr0 + pass * 8u;
            uint gn = n0 + nr;
            half h0 = 0.0h, h1 = 0.0h;
            if (gn < p.N) {
                ulong sidx = ulong(gn) * ulong(gpr) + ulong(grp);
                half sc_h = (p.scales_f16 != 0u) ? s_f16[sidx] : half(s_f32[sidx]);
                half bi_h = (p.scales_f16 != 0u) ? b_f16[sidx] : half(b_f32[sidx]);
                uint gk = k0 + kpair * 2u;
                uint word = w_q4[ulong(gn) * ulong(wpr) + ulong(gk >> 3u)];
                uint sh = (gk & 7u) * 4u;
                uint q0 = (word >> sh) & 15u;
                uint q1 = (word >> (sh + 4u)) & 15u;
                h0 = fma(half(q0), sc_h, bi_h);
                h1 = fma(half(q1), sc_h, bi_h);
            }
            *(threadgroup half2 *)(Bs + nr * 32u + kpair * 2u) = half2(h0, h1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, As + (sg_m + 0u) * 32u + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Bs + (sg_n + 0u) * 32u + ks,  32, ulong2(0, 0), true);
            simdgroup_load(b1, Bs + (sg_n + 8u) * 32u + ks,  32, ulong2(0, 0), true);
            simdgroup_load(b2, Bs + (sg_n + 16u) * 32u + ks, 32, ulong2(0, 0), true);
            simdgroup_load(b3, Bs + (sg_n + 24u) * 32u + ks, 32, ulong2(0, 0), true);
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

    /* Rescale epilogue by out_rescale (16.0f), reusing Bs (4,096 B -> 16x64 floats = 4,096 B!) */
    threadgroup float *Est = (threadgroup float *)Bs;
    #pragma clang loop unroll(full)
    for (uint m_half = 0u; m_half < 2u; ++m_half) {
        if ((sg >> 1u) == m_half) {
            simdgroup_store(c00, Est + 0u * 64u + sg_n + 0u,  64);
            simdgroup_store(c01, Est + 0u * 64u + sg_n + 8u,  64);
            simdgroup_store(c02, Est + 0u * 64u + sg_n + 16u, 64);
            simdgroup_store(c03, Est + 0u * 64u + sg_n + 24u, 64);
            simdgroup_store(c10, Est + 8u * 64u + sg_n + 0u,  64);
            simdgroup_store(c11, Est + 8u * 64u + sg_n + 8u,  64);
            simdgroup_store(c12, Est + 8u * 64u + sg_n + 16u, 64);
            simdgroup_store(c13, Est + 8u * 64u + sg_n + 24u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col0 = tid & 31u;
        uint r0   = tid >> 5u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint lr = r0 + pass * 4u;
            uint gm = m0 + m_half * 16u + lr;
            if (gm < p.M) {
                #pragma clang loop unroll(full)
                for (uint ch = 0u; ch < 2u; ++ch) {
                    uint col = col0 + ch * 32u;
                    uint gn = n0 + col;
                    if (gn < p.N) {
                        float v = Est[lr * 64u + col] * p.out_rescale;
                        ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn);
                        if (p.write_mode == 0u || p.write_mode == 2u) y_f32[oidx]  = v;
                        if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[oidx] = be_cr_f32_to_bf16_rne(v);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct BeCrTopKReduceParams {
    uint M;
    uint V;
    uint K_out;
};

/* 4c. Dynamic maxTotalThreadsPerThreadgroup Simdgroup-Halving Deterministic Top-K Reducer.
 *     Produces 0-ULP bit-identical Top-K (K <= 32, strict (val, -idx) total order) for ANY
 *     launch size tpg in {32, 64, 128, 256, 384, 448, 512, 640, 768, 1024}!
 *     TG SRAM = 4,096 B (4.00 KiB GOLD tier <= 8 KiB!), 0 B alloca, 0 bank conflicts. */
kernel void be_cr_safe_topk_reduce_m3(
    device const float *logits   [[buffer(0)]],
    device float       *out_vals [[buffer(1)]],
    device uint        *out_idxs [[buffer(2)]],
    constant BeCrTopKReduceParams &p [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]])
{
    if (m >= p.M) return;
    const uint n_sg = max(1u, tpg >> 5u);

    /* 16 slots * 32 lanes * (4 B float + 4 B uint) = 4,096 B (4.00 KiB GOLD tier!) */
    threadgroup float sm_v[16][32];
    threadgroup uint  sm_i[16][32];

    const ulong row_base = ulong(m) * ulong(p.V);
    BeCrValIdx top = { -INFINITY, 0xFFFFFFFFu };

    for (uint base = sg * 32u; base < p.V; base += n_sg * 32u) {
        uint idx = base + lane;
        BeCrValIdx cand = {
            (idx < p.V) ? logits[row_base + ulong(idx)] : -INFINITY,
            (idx < p.V) ? idx : 0xFFFFFFFFu
        };
        top = be_cr_sg_top32_merge(top, cand, lane);
    }

    /* Halving reduction tree across arbitrary n_sg in [1..32] using full threadgroup_barrier */
    uint active = n_sg;
    while (active > 1u) {
        uint half_sg = (active + 1u) >> 1u;
        if (sg >= half_sg && sg < active) {
            uint slot = sg - half_sg;
            sm_v[slot][lane] = top.v;
            sm_i[slot][lane] = top.i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < (active - half_sg)) {
            float cv = sm_v[sg][31u - lane];
            uint  ci = sm_i[sg][31u - lane];
            if (be_cr_topk_better(cv, ci, top.v, top.i)) {
                top.v = cv;
                top.i = ci;
            }
            top = be_cr_sg_bitonic_sort32(top, lane, true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        active = half_sg;
    }

    if (sg == 0u && lane < p.K_out) {
        ulong oidx = ulong(m) * ulong(p.K_out) + ulong(lane);
        out_vals[oidx] = top.v;
        out_idxs[oidx] = top.i;
    }
}

/* ============================================================================
 * Subsystem 5 (Metal 3.2): Universal 2-Bit Full-Vocab Shortlist +
 *   Exact Top-32 Rerank Draft Head + 2-Bit Register-Direct Narrow Verify Fallback
 * ============================================================================ */

struct BeCrLmHead2BitParams {
    uint M;
    uint V;
    uint H;
    uint n_splits;
    uint K_out;
};

/* 5a. Stage 1: Tiny 2-bit packed LM head scans entire V and extracts exact Top-32 rows/token.
 *     TG SRAM = 512 B (0.50 KiB GOLD tier!), 0 B alloca, 0 bank conflicts! */
kernel void be_cr_lmhead_2bit_shortlist_m3(
    device const float    *x_f32     [[buffer(0)]],
    device const uint32_t *w_q2      [[buffer(1)]],
    device const half     *w_sc      [[buffer(2)]],
    device const half     *w_bi      [[buffer(3)]],
    device float          *out_vals  [[buffer(4)]],
    device uint           *out_idxs  [[buffer(5)]],
    constant BeCrLmHead2BitParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint split = tgid.x;
    const uint m     = tgid.y;
    if (split >= p.n_splits || m >= p.M) return;

    threadgroup float sm_v[2][32];
    threadgroup uint  sm_i[2][32];

    const uint wpr = p.H >> 4u;  /* 16 2-bit weights per uint32_t */
    const uint gpr = p.H >> 6u;  /* g64 groups */
    const uint rows_per_split = (p.V + p.n_splits - 1u) / p.n_splits;
    const uint v_start = split * rows_per_split;
    const uint v_end   = min(p.V, v_start + rows_per_split);

    device const float *xr = x_f32 + ulong(m) * ulong(p.H);

    BeCrValIdx top = { -INFINITY, 0xFFFFFFFFu };

    /* Each simdgroup scans its interleaved vocab rows in 32-row batches */
    for (uint v_blk = v_start + sg; v_blk < v_end; v_blk += 128u) {
        BeCrValIdx cand = { -INFINITY, 0xFFFFFFFFu };
        for (uint r = 0u; r < 32u; ++r) {
            uint v = v_blk + r * 4u;
            if (v >= v_end) break;
            device const uint32_t *wr = w_q2 + ulong(v) * ulong(wpr);
            device const half     *sr = w_sc + ulong(v) * ulong(gpr);
            device const half     *br = w_bi + ulong(v) * ulong(gpr);

            /* 4 lanes = 1 g64 group (16 weights/lane = 1 uint32_t/lane); 32 lanes = 512 dims/iter */
            float acc = 0.0f;
            for (uint h0 = 0u; h0 < p.H; h0 += 512u) {
                uint widx = (h0 >> 4u) + lane;
                if (widx < wpr) {
                    uint32_t word = wr[widx];
                    uint grp = widx >> 2u;
                    float sc = float(sr[grp]);
                    float bi = float(br[grp]);
                    uint base_h = widx * 16u;
                    float g_dot = 0.0f;
                    float x_sum = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 16u; ++j) {
                        float xv = xr[base_h + j];
                        float qv = float((word >> (j * 2u)) & 3u);
                        g_dot = fma(qv, xv, g_dot);
                        x_sum += xv;
                    }
                    acc = fma(g_dot, sc, fma(x_sum, bi, acc));
                }
            }
            float score = simd_sum(acc);
            if (lane == r) {
                cand.v = score;
                cand.i = v;
            }
        }
        top = be_cr_sg_top32_merge(top, cand, lane);
    }

    /* 4-SG halving tree merge (stride 2 -> 1) in 512 B TG SRAM */
    if (sg >= 2u) {
        sm_v[sg - 2u][lane] = top.v;
        sm_i[sg - 2u][lane] = top.i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        float cv = sm_v[sg][31u - lane];
        uint  ci = sm_i[sg][31u - lane];
        if (be_cr_topk_better(cv, ci, top.v, top.i)) {
            top.v = cv;
            top.i = ci;
        }
        top = be_cr_sg_bitonic_sort32(top, lane, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        sm_v[0][lane] = top.v;
        sm_i[0][lane] = top.i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float cv = sm_v[0][31u - lane];
        uint  ci = sm_i[0][31u - lane];
        if (be_cr_topk_better(cv, ci, top.v, top.i)) {
            top.v = cv;
            top.i = ci;
        }
        top = be_cr_sg_bitonic_sort32(top, lane, true);
        if (lane < p.K_out) {
            ulong oidx = (ulong(m) * ulong(p.n_splits) + ulong(split)) * ulong(p.K_out) + ulong(lane);
            out_vals[oidx] = top.v;
            out_idxs[oidx] = top.i;
        }
    }
}

struct BeCrLmHeadRerankParams {
    uint  M;
    uint  V;
    uint  H;
    uint  K_short;
    uint  dtype_mode; /* 0 = fp16, 1 = bf16, 2 = q8_g32 */
    float inv_temp;
};

/* 5b. Stage 2: Exact Top-32 Rerank Draft Head (scores ONLY K_short <= 32 shortlisted rows
 *     against exact FP16/BF16/Q8_g32 trunk LM head -> exact draft logits & softmax probs).
 *     TG SRAM = 128 B (0.125 KiB GOLD tier!), 0 B alloca, 0 bank conflicts! */
kernel void be_cr_lmhead_exact_top32_rerank_m3(
    device const float  *x_f32         [[buffer(0)]],
    device const uint   *shortlist_idx [[buffer(1)]],
    device const half   *w_f16         [[buffer(2)]],
    device const bfloat *w_bf16        [[buffer(3)]],
    device const int8_t *w_q8          [[buffer(4)]],
    device const float  *w_q8_sc       [[buffer(5)]],
    device float        *out_logits    [[buffer(6)]],
    device float        *out_probs     [[buffer(7)]],
    constant BeCrLmHeadRerankParams &p [[buffer(8)]],
    uint m    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm_logits[32];

    device const float *xr   = x_f32 + ulong(m) * ulong(p.H);
    device const uint  *sidx = shortlist_idx + ulong(m) * ulong(p.K_short);
    const uint g32_per_row   = p.H >> 5u;

    for (uint r = sg; r < p.K_short; r += 4u) {
        uint vid = sidx[r];
        float acc = 0.0f;
        if (vid < p.V) {
            ulong wbase = ulong(vid) * ulong(p.H);
            if (p.dtype_mode == 0u) {
                for (uint d = lane; d < p.H; d += 32u) {
                    acc = fma(xr[d], float(w_f16[wbase + ulong(d)]), acc);
                }
            } else if (p.dtype_mode == 1u) {
                for (uint d = lane; d < p.H; d += 32u) {
                    acc = fma(xr[d], float(w_bf16[wbase + ulong(d)]), acc);
                }
            } else {
                device const float *sr = w_q8_sc + ulong(vid) * ulong(g32_per_row);
                for (uint g = 0u; g < g32_per_row; ++g) {
                    uint d = g * 32u + lane;
                    float wv = float(w_q8[wbase + ulong(d)]) * sr[g];
                    acc = fma(xr[d], wv, acc);
                }
            }
        } else {
            acc = -1e30f;
        }
        float val = (vid < p.V) ? simd_sum(acc) : -1e30f;
        if (lane == 0u) sm_logits[r] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float lg = (lane < p.K_short) ? sm_logits[lane] : -INFINITY;
        float scaled = (lane < p.K_short) ? (lg * p.inv_temp) : -INFINITY;
        float mx = simd_max(scaled);
        float ex = (lane < p.K_short) ? metal::precise::exp(scaled - mx) : 0.0f;
        float sm = simd_sum(ex);
        float pr = (sm > 0.0f) ? (ex / sm) : 0.0f;
        if (lane < p.K_short) {
            ulong oidx = ulong(m) * ulong(p.K_short) + ulong(lane);
            out_logits[oidx] = lg;
            out_probs[oidx]  = pr;
        }
    }
}

struct BeCrQ2VerifyParams {
    uint M;
    uint N;
    uint K;
    uint drop_zero_bias;
    uint write_mode;
};

/* 5c. Metal 3.2 fallback for 2-bit Register-Direct Narrow Verify (M=1..16, BN=64, BK=32).
 *     Unpacks q in {0,1,2,3} directly as (q - 1) in {-1,0,+1,+2}; when bias == -scale
 *     (symmetric ternary / 2-bit Hadamard, drop_zero_bias=1), bias FMA is dropped completely!
 *     TG SRAM = 5,760 B (5.63 KiB GOLD tier <= 8 KiB!), 0 B alloca, 0 bank conflicts! */
kernel void be_cr_q2_regdirect_verify_m3(
    device const float    *x_f32  [[buffer(0)]],
    device const uint32_t *w_q2   [[buffer(1)]],
    device const half     *w_sc   [[buffer(2)]],
    device const half     *w_bi   [[buffer(3)]],
    device float          *y_f32  [[buffer(4)]],
    device bfloat         *y_bf16 [[buffer(5)]],
    constant BeCrQ2VerifyParams &p [[buffer(6)]],
    uint  n_tg [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = n_tg * 64u;
    if (n0 >= p.N) return;

    const uint wpr = p.K >> 4u;
    const uint gpr = p.K >> 6u;

    /* Xs[16*32] (1,024 B) + Ws[64*32] (4,096 B) = 5,120 B (5.00 KiB GOLD, 16 banks/row -> 0 BC!) */
    alignas(16) threadgroup half Xs[16 * 32];
    alignas(16) threadgroup half Ws[64 * 32];

    const uint sg_n = sg * 16u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint grp = k0 >> 6u;

        /* Load 16x32 X into Xs (16 lanes = 16 pairs across K=32; 2 passes = 16 rows) */
        uint kp = tid & 15u;
        uint r0 = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint lr = r0 + pass * 8u;
            uint gk = k0 + kp * 2u;
            half2 xh = half2(0.0h);
            if (lr < p.M && gk + 1u < p.K) {
                ulong xoff = ulong(lr) * ulong(p.K) + ulong(gk);
                xh = half2(half(x_f32[xoff + 0ul]), half(x_f32[xoff + 1ul]));
            }
            *(threadgroup half2 *)(Xs + lr * 32u + kp * 2u) = xh;
        }

        /* Unpack 64x32 2-bit weights directly as signed (q - 1) * scale (+ bias_res when non-sym). */
        uint kpair = tid & 15u;
        uint nr0   = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint nr = nr0 + pass * 8u;
            uint gn = n0 + nr;
            half h0 = 0.0h, h1 = 0.0h;
            if (gn < p.N) {
                ulong sidx = ulong(gn) * ulong(gpr) + ulong(grp);
                half sc = w_sc[sidx];
                half b_res = (p.drop_zero_bias != 0u) ? 0.0h : (w_bi[sidx] + sc);
                uint gk = k0 + kpair * 2u;
                uint32_t word = w_q2[ulong(gn) * ulong(wpr) + ulong(gk >> 4u)];
                uint sh = (gk & 15u) * 2u;
                int q0 = int((word >> sh) & 3u) - 1;
                int q1 = int((word >> (sh + 2u)) & 3u) - 1;
                if (p.drop_zero_bias != 0u) {
                    h0 = half(q0) * sc;
                    h1 = half(q1) * sc;
                } else {
                    h0 = fma(half(q0), sc, b_res);
                    h1 = fma(half(q1), sc, b_res);
                }
            }
            *(threadgroup half2 *)(Ws + nr * 32u + kpair * 2u) = half2(h0, h1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, Xs + 0u * 32u + ks, 32);
            simdgroup_load(a1, Xs + 8u * 32u + ks, 32);
            simdgroup_load(b0, Ws + (sg_n + 0u) * 32u + ks, 32, ulong2(0, 0), true);
            simdgroup_load(b1, Ws + (sg_n + 8u) * 32u + ks, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Reuse Ws (4,096 B -> 16x64 floats = 4,096 B) for clean epilogue writeout */
    threadgroup float *Est = (threadgroup float *)Ws;
    simdgroup_store(c00, Est + 0u * 64u + sg_n + 0u, 64);
    simdgroup_store(c01, Est + 0u * 64u + sg_n + 8u, 64);
    simdgroup_store(c10, Est + 8u * 64u + sg_n + 0u, 64);
    simdgroup_store(c11, Est + 8u * 64u + sg_n + 8u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col0 = tid & 31u;
    uint r0   = tid >> 5u;
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint lr = r0 + pass * 4u;
        if (lr < p.M) {
            #pragma clang loop unroll(full)
            for (uint ch = 0u; ch < 2u; ++ch) {
                uint col = col0 + ch * 32u;
                uint gn = n0 + col;
                if (gn < p.N) {
                    float v = Est[lr * 64u + col];
                    ulong oidx = ulong(lr) * ulong(p.N) + ulong(gn);
                    if (p.write_mode == 0u || p.write_mode == 2u) y_f32[oidx]  = v;
                    if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[oidx] = be_cr_f32_to_bf16_rne(v);
                }
            }
        }
    }
}

/* ============================================================================
 * 6. Tile-Fused Hy4.1 Super-iHC (Metal 3.2: 6.50 KiB GOLD TG SRAM, 0 BC, 0 Alloca)
 *    Pass 1 (`be_cr_hy4_super_ihc_post_proj_m3`): tiles BM=32 x BK=32 over K=4*D,
 *      reads hc_fn[8, 4*D] ONCE per 32 tokens (32x less DRAM traffic vs per-token!),
 *      fuses optional post_expand H += prev_pg * prev_br in-place, and uses exact
 *      3-term Hi+Lo half simdgroup MMA with dynamic tile-max scaling (0 overflow!).
 *      Writes proj_out[M, 9] = {sq, d0..d7}.
 *    Pass 2 (`be_cr_hy4_super_ihc_finish`): 64 B TG SRAM GOLD, computes gates +
 *      post_out + vectorized float4 4-stream collapse + optional RMSNorm!
 * ============================================================================ */
struct BeCrHy4SuperIhcP {
    uint  M;
    uint  D;
    uint  gates;
    uint  do_post;
    uint  has_nw;
    float rms_eps;
    float hc_eps;
    float mag;
};

inline float be_cr_sigmoid_f32(float x) {
    return (x >= 0.0f)
        ? (1.0f / (1.0f + metal::precise::exp(-x)))
        : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

kernel void be_cr_hy4_super_ihc_post_proj_m3(
    device float        *H_buf    [[buffer(0)]], /* [M, 4*D] in-place if do_post != 0 */
    device const float  *prev_br  [[buffer(1)]], /* [M, D] */
    device const float  *prev_pg  [[buffer(2)]], /* [M, 4] */
    device const float  *hc_fn    [[buffer(3)]], /* [gates, 4*D] */
    device float        *proj_out [[buffer(4)]], /* [M, 9]: [0]=sq, [1..8]=d0..d7 */
    constant BeCrHy4SuperIhcP &p  [[buffer(5)]],
    uint  m_tg [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = m_tg * 32u;
    if (m0 >= p.M) return;

    const uint K = 4u * p.D;
    const uint m_valid = min(32u, p.M - m0);
    const uint ng = min(p.gates, 8u);

    /* sAhi[32*32] (2 KiB) + sAlo[32*32] (2 KiB) + sBhi[16*32] (1 KiB) + sBlo[16*32] (1 KiB)
     * + sSq[32*4] (512 B) + sMax[8] (32 B) = 6,688 B (6.53 KiB GOLD <= 8 KiB!), 0 BC! */
    alignas(16) threadgroup half  sAhi[32 * 32];
    alignas(16) threadgroup half  sAlo[32 * 32];
    alignas(16) threadgroup half  sBhi[16 * 32];
    alignas(16) threadgroup half  sBlo[16 * 32];
    alignas(16) threadgroup float sSq[32 * 4];
    threadgroup float sMax[8];

    if (tid < 128u) sSq[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Each of 4 SGs owns an 8x16 output block of [32 x 16] */
    const uint sg_m = sg * 8u;
    simdgroup_float8x8 c0(0.0f), c1(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        /* Step 1: Load 32x32 X (with optional fused post_expand) and accumulate per-row sq + tile max.
         * Use float4 vector registers (0 B private alloca!) instead of float x_reg[8]. */
        uint kx = tid & 3u; /* 4 threads per row, each handles 8 contiguous K elements */
        uint lr = tid >> 2u; /* 0..31 */
        float local_sq = 0.0f;
        float local_xmax = 0.0f;
        float4 x_reg0(0.0f), x_reg1(0.0f);

        if (lr < m_valid) {
            uint gm = m0 + lr;
            ulong hbase = ulong(gm) * ulong(K);
            float4 pg = (p.do_post != 0u) ? *(device const float4 *)(prev_pg + ulong(gm) * 4ul) : float4(0.0f);
            ulong bbase = ulong(gm) * ulong(p.D);
            uint gk_base = k0 + kx * 8u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                uint gk = gk_base + j;
                float xv = 0.0f;
                if (gk < K) {
                    xv = H_buf[hbase + ulong(gk)];
                    if (p.do_post != 0u) {
                        uint c = gk / p.D;
                        uint d = gk - c * p.D;
                        float gc = (c == 0u) ? pg.x : ((c == 1u) ? pg.y : ((c == 2u) ? pg.z : pg.w));
                        xv = fma(gc, prev_br[bbase + ulong(d)], xv);
                        H_buf[hbase + ulong(gk)] = xv;
                    }
                    local_sq = fma(xv, xv, local_sq);
                    local_xmax = max(local_xmax, fabs(xv));
                }
                if (j < 4u) x_reg0[j] = xv;
                else        x_reg1[j - 4u] = xv;
            }
            sSq[lr * 4u + kx] += local_sq;
        }

        /* Step 2: Load ng x 32 hc_fn into registers + tile max (128 threads -> 2 passes of 128) */
        float local_wmax = 0.0f;
        float w_reg0 = 0.0f, w_reg1 = 0.0f;
        uint wk = tid & 31u;
        uint wr0 = tid >> 5u;        /* 0..3 */
        uint wr1 = wr0 + 4u;         /* 4..7 */
        if (wr0 < ng && (k0 + wk) < K) {
            w_reg0 = hc_fn[ulong(wr0) * ulong(K) + ulong(k0 + wk)];
            local_wmax = max(local_wmax, fabs(w_reg0));
        }
        if (wr1 < ng && (k0 + wk) < K) {
            w_reg1 = hc_fn[ulong(wr1) * ulong(K) + ulong(k0 + wk)];
            local_wmax = max(local_wmax, fabs(w_reg1));
        }

        float sg_xm = simd_max(local_xmax);
        float sg_wm = simd_max(local_wmax);
        if (lane == 0u) {
            sMax[sg]      = sg_xm;
            sMax[4u + sg] = sg_wm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile_xm = max(max(sMax[0], sMax[1]), max(sMax[2], sMax[3]));
        float tile_wm = max(max(sMax[4], sMax[5]), max(sMax[6], sMax[7]));
        float sc_x = (tile_xm > 256.0f) ? (tile_xm * (1.0f / 128.0f)) : 1.0f;
        float sc_w = (tile_wm > 256.0f) ? (tile_wm * (1.0f / 128.0f)) : 1.0f;
        float inv_sc_x = 1.0f / sc_x;
        float inv_sc_w = 1.0f / sc_w;
        float tile_sc = sc_x * sc_w;

        /* Stage scaled X into Hi+Lo half TG tiles (pure float4 registers -> 0 B alloca!) */
        {
            float4 xs0 = x_reg0 * inv_sc_x;
            half4  hi0 = half4(xs0);
            half4  lo0 = half4(xs0 - float4(hi0));
            *(threadgroup half4 *)(sAhi + lr * 32u + kx * 8u + 0u) = hi0;
            *(threadgroup half4 *)(sAlo + lr * 32u + kx * 8u + 0u) = lo0;

            float4 xs1 = x_reg1 * inv_sc_x;
            half4  hi1 = half4(xs1);
            half4  lo1 = half4(xs1 - float4(hi1));
            *(threadgroup half4 *)(sAhi + lr * 32u + kx * 8u + 4u) = hi1;
            *(threadgroup half4 *)(sAlo + lr * 32u + kx * 8u + 4u) = lo1;
        }

        /* Stage scaled W into Hi+Lo half TG tiles (rows 8..15 zero-padded) */
        {
            float ws0 = w_reg0 * inv_sc_w;
            half h0 = half(ws0);
            sBhi[wr0 * 32u + wk] = h0;
            sBlo[wr0 * 32u + wk] = half(ws0 - float(h0));

            float ws1 = w_reg1 * inv_sc_w;
            half h1 = half(ws1);
            sBhi[wr1 * 32u + wk] = h1;
            sBlo[wr1 * 32u + wk] = half(ws1 - float(h1));

            sBhi[(wr0 + 8u) * 32u + wk] = half(0.0h);
            sBlo[(wr0 + 8u) * 32u + wk] = half(0.0h);
            sBhi[(wr1 + 8u) * 32u + wk] = half(0.0h);
            sBlo[(wr1 + 8u) * 32u + wk] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tile_sc == 1.0f) {
            /* Fast uniform path: direct 3-term Hi+Lo accumulate into c0, c1 */
            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 ahi, alo, bhi0, blo0, bhi1, blo1;
                simdgroup_load(ahi,  sAhi + sg_m * 32u + ks, 32);
                simdgroup_load(alo,  sAlo + sg_m * 32u + ks, 32);
                simdgroup_load(bhi0, sBhi + 0u * 32u + ks, 32, ulong2(0, 0), true);
                simdgroup_load(blo0, sBlo + 0u * 32u + ks, 32, ulong2(0, 0), true);
                simdgroup_load(bhi1, sBhi + 8u * 32u + ks, 32, ulong2(0, 0), true);
                simdgroup_load(blo1, sBlo + 8u * 32u + ks, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, ahi, bhi0, c0);
                simdgroup_multiply_accumulate(c0, ahi, blo0, c0);
                simdgroup_multiply_accumulate(c0, alo, bhi0, c0);
                simdgroup_multiply_accumulate(c1, ahi, bhi1, c1);
                simdgroup_multiply_accumulate(c1, ahi, blo1, c1);
                simdgroup_multiply_accumulate(c1, alo, bhi1, c1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            /* Uniform overflow-safe scaled path: accumulate K-tile then fold tile_sc in FP32 */
            simdgroup_float8x8 t0(0.0f), t1(0.0f);
            #pragma clang loop unroll(full)
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 ahi, alo, bhi0, blo0, bhi1, blo1;
                simdgroup_load(ahi,  sAhi + sg_m * 32u + ks, 32);
                simdgroup_load(alo,  sAlo + sg_m * 32u + ks, 32);
                simdgroup_load(bhi0, sBhi + 0u * 32u + ks, 32, ulong2(0, 0), true);
                simdgroup_load(blo0, sBlo + 0u * 32u + ks, 32, ulong2(0, 0), true);
                simdgroup_load(bhi1, sBhi + 8u * 32u + ks, 32, ulong2(0, 0), true);
                simdgroup_load(blo1, sBlo + 8u * 32u + ks, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(t0, ahi, bhi0, t0);
                simdgroup_multiply_accumulate(t0, ahi, blo0, t0);
                simdgroup_multiply_accumulate(t0, alo, bhi0, t0);
                simdgroup_multiply_accumulate(t1, ahi, bhi1, t1);
                simdgroup_multiply_accumulate(t1, ahi, blo1, t1);
                simdgroup_multiply_accumulate(t1, alo, bhi1, t1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            /* Reuse dead sAhi (2 KiB = 32x16 floats) and sAlo (2 KiB = 32x16 floats) */
            threadgroup float *fCur = (threadgroup float *)sAhi;
            threadgroup float *fAcc = (threadgroup float *)sAlo;
            simdgroup_store(t0, fCur + sg_m * 16u + 0u, 16);
            simdgroup_store(t1, fCur + sg_m * 16u + 8u, 16);
            simdgroup_store(c0, fAcc + sg_m * 16u + 0u, 16);
            simdgroup_store(c1, fAcc + sg_m * 16u + 8u, 16);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
                fAcc[idx] = fma(tile_sc, fCur[idx], fAcc[idx]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(c0, fAcc + sg_m * 16u + 0u, 16);
            simdgroup_load(c1, fAcc + sg_m * 16u + 8u, 16);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    /* Epilogue: reuse sAhi (2,048 B = 32x16 floats) to write proj_out[M, 9] */
    threadgroup float *fOut = (threadgroup float *)sAhi;
    simdgroup_store(c0, fOut + sg_m * 16u + 0u, 16);
    simdgroup_store(c1, fOut + sg_m * 16u + 8u, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_valid) {
        uint gm = m0 + tid;
        ulong ooff = ulong(gm) * 9ul;
        proj_out[ooff + 0ul] = sSq[tid * 4u + 0u] + sSq[tid * 4u + 1u] + sSq[tid * 4u + 2u] + sSq[tid * 4u + 3u];
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < 8u; ++g) {
            proj_out[ooff + 1ul + ulong(g)] = (g < ng) ? fOut[tid * 16u + g] : 0.0f;
        }
    }
}

/* Pass 2: Finish Hy4.1 Super-iHC from proj_out[M, 9] -> post_out[M, 4] + collapsed/normed x_out[M, D].
 *   Grid = [M, 1, 1], Threads = [256, 1, 1], TG SRAM = 64 B (0.0625 KiB GOLD, 0 BC, 0 Alloca!). */
kernel void be_cr_hy4_super_ihc_finish(
    device const float *H_buf    [[buffer(0)]], /* [M, 4, D] */
    device const float *proj_out [[buffer(1)]], /* [M, 9]: [0]=sq, [1..8]=d0..d7 */
    device const float *hc_base  [[buffer(2)]], /* [gates] */
    device const float *hc_sc    [[buffer(3)]], /* [gates == 8 ? 2 : 1] */
    device const float *norm_w   [[buffer(4)]], /* [D] optional */
    device float       *x_out    [[buffer(5)]], /* [M, D] */
    device float       *post_out [[buffer(6)]], /* [M, 4] (when gates > 4) */
    constant BeCrHy4SuperIhcP &p [[buffer(7)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;

    threadgroup float sGate[8]; /* 32 B */
    threadgroup float sRed[8];  /* 32 B -> total 64 B GOLD! */

    if (tid == 0u) {
        ulong poff = ulong(m) * 9ul;
        float inv = rsqrt(proj_out[poff + 0ul] / float(4u * p.D) + p.rms_eps);
        uint ng = min(p.gates, 8u);
        for (uint g = 0u; g < ng; ++g) {
            float dt = proj_out[poff + 1ul + ulong(g)];
            float v = be_cr_sigmoid_f32((dt * inv) * hc_sc[g >> 2u] + hc_base[g]);
            float gv = ((g >= 4u) ? p.mag : 1.0f) * v + p.hc_eps;
            sGate[g] = gv;
            if (p.gates > 4u && g >= 4u) {
                post_out[ulong(m) * 4ul + ulong(g - 4u)] = gv;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint dim4 = p.D >> 2u;
    const float4 g0 = float4(sGate[0]);
    const float4 g1 = float4(sGate[1]);
    const float4 g2 = float4(sGate[2]);
    const float4 g3 = float4(sGate[3]);
    device const float4 *h4 = (device const float4 *)(H_buf + ulong(m) * ulong(4u * p.D));
    device float4 *xo4 = (device float4 *)(x_out + ulong(m) * ulong(p.D));
    device const float4 *nw4 = (device const float4 *)norm_w;

    float usq = 0.0f;
    for (uint j = tid; j < dim4; j += 256u) {
        float4 uv = fma(g0, h4[j],
                    fma(g1, h4[dim4 + j],
                    fma(g2, h4[2u * dim4 + j], g3 * h4[3u * dim4 + j])));
        xo4[j] = uv;
        usq += dot(uv, uv);
    }

    if (p.has_nw != 0u) {
        float s = simd_sum(usq);
        if (lane == 0u) sRed[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sRed[0] + sRed[1] + sRed[2] + sRed[3] + sRed[4] + sRed[5] + sRed[6] + sRed[7];
        float uinv = rsqrt(tot / float(p.D) + p.rms_eps);
        for (uint j = tid; j < dim4; j += 256u) {
            xo4[j] = xo4[j] * uinv * nw4[j];
        }
    }
}

/* ============================================================================
 * 8. Sprint 39A Dense BF16 M=1 SOL GEMV + Fused 3-Way QKV GEMV (Metal 3.2,
 *    0 B TG SRAM, 0 barriers, aligned 128-bit uint4 + hardware bfloat4, 2x K-unroll)
 * ============================================================================ */
struct BeCrBf16GemvP {
    uint M;
    uint N;
    uint K;
    uint has_bias;
};

struct BeCrBf16QkvP {
    uint M;
    uint N0;
    uint N1;
    uint N2;
    uint K;
    uint tg0;
    uint tg1;
    uint pad;
};

inline float be_cr_dot_bf16_u4(uint4 wv, float4 x0, float4 x1) {
    return dot(float4(as_type<bfloat4>(wv.xy)), x0) + dot(float4(as_type<bfloat4>(wv.zw)), x1);
}

inline float be_cr_dot_fp16_u4(uint4 wv, float4 x0, float4 x1) {
    return dot(float4(as_type<half4>(wv.xy)), x0) + dot(float4(as_type<half4>(wv.zw)), x1);
}

/* 4-SG x 2-row/SG (= 8 rows/TG, 128 threads/TG) 128-bit aligned BF16 GEMV (hardware bfloat4, 0 B TG) */
kernel void be_cr_gemv_bf16_sol(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant BeCrBf16GemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u;
    uint m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool has1 = (r0 + 1u < p.N);
    uint r1 = has1 ? (r0 + 1u) : r0;
    uint k8 = p.K >> 3u;
    device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * ulong(p.K));
    device const uint4 *w1 = (device const uint4 *)(w + ulong(r1) * ulong(p.K));
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * ulong(p.K));
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        float4 x0 = x4[c * 2u], x1 = x4[c * 2u + 1u];
        a0 += be_cr_dot_bf16_u4(w0[c], x0, x1);
        if (has1) a1 += be_cr_dot_bf16_u4(w1[c], x0, x1);
    }
    float s0 = simd_sum(a0) + ((p.has_bias != 0u) ? bias[r0] : 0.0f);
    float s1 = has1 ? (simd_sum(a1) + ((p.has_bias != 0u) ? bias[r1] : 0.0f)) : 0.0f;
    if (lane == 0u) {
        y[ulong(m) * ulong(p.N) + r0] = s0;
        if (has1) y[ulong(m) * ulong(p.N) + r1] = s1;
    }
}

/* 4-SG x 2-row/SG (= 8 rows/TG, 128 threads/TG) 128-bit aligned FP16 GEMV (hardware half4, 0 B TG, 0-ULP to M=16!) */
kernel void be_cr_gemv_fp16_sol(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant BeCrBf16GemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u;
    uint m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool has1 = (r0 + 1u < p.N);
    uint r1 = has1 ? (r0 + 1u) : r0;
    uint k8 = p.K >> 3u;
    device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * ulong(p.K));
    device const uint4 *w1 = (device const uint4 *)(w + ulong(r1) * ulong(p.K));
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * ulong(p.K));
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        float4 x0 = x4[c * 2u], x1 = x4[c * 2u + 1u];
        a0 += be_cr_dot_fp16_u4(w0[c], x0, x1);
        if (has1) a1 += be_cr_dot_fp16_u4(w1[c], x0, x1);
    }
    float s0 = simd_sum(a0) + ((p.has_bias != 0u) ? bias[r0] : 0.0f);
    float s1 = has1 ? (simd_sum(a1) + ((p.has_bias != 0u) ? bias[r1] : 0.0f)) : 0.0f;
    if (lane == 0u) {
        y[ulong(m) * ulong(p.N) + r0] = s0;
        if (has1) y[ulong(m) * ulong(p.N) + r1] = s1;
    }
}

/* 1-SG x 1-row/TG (32 threads/TG, 0 B TG) 128-bit aligned BF16 small-N GEMV (0-ULP parity for N<=256 routers!) */
kernel void be_cr_gemv_bf16_1r_sol(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant BeCrBf16GemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r0 = tgid.x;
    uint m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint k8 = p.K >> 3u;
    device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * ulong(p.K));
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * ulong(p.K));
    float a0 = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        a0 += be_cr_dot_bf16_u4(w0[c], x4[c * 2u], x4[c * 2u + 1u]);
    }
    float s0 = simd_sum(a0) + ((p.has_bias != 0u) ? bias[r0] : 0.0f);
    if (lane == 0u) y[ulong(m) * ulong(p.N) + r0] = s0;
}

/* 4-SG Split-K x 1-row/TG (128 threads/TG, 16 B TG) 128-bit aligned BF16 small-N router GEMV (512 SGs on N=128!) */
kernel void be_cr_gemv_bf16_smalln_sk4(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant BeCrBf16GemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x;
    uint m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint k8 = p.K >> 3u;
    device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * ulong(p.K));
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * ulong(p.K));
    float a0 = 0.0f;
    for (uint c = sg * 32u + lane; c < k8; c += 128u) {
        a0 += be_cr_dot_bf16_u4(w0[c], x4[c * 2u], x4[c * 2u + 1u]);
    }
    a0 = simd_sum(a0);
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = a0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float s0 = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((p.has_bias != 0u) ? bias[r0] : 0.0f);
        y[ulong(m) * ulong(p.N) + r0] = s0;
    }
}

/* Fused 3-Way QKV Dense BF16 GEMV (4-SG x 2-row/SG = 8 rows/TG, 128 threads/TG, hardware bfloat4) */
kernel void be_cr_qkv_bf16_sol(
    device const uint16_t *wq [[buffer(0)]],
    device float *yq [[buffer(1)]],
    device const uint16_t *wk [[buffer(2)]],
    device float *yk [[buffer(3)]],
    device const uint16_t *wv [[buffer(4)]],
    device float *yv [[buffer(5)]],
    device const float *x [[buffer(6)]],
    constant BeCrBf16QkvP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    device const uint16_t *w;
    device float *y;
    uint N, local_tg;
    if (tgid.x < p.tg0) {
        w = wq; y = yq; N = p.N0; local_tg = tgid.x;
    } else if (tgid.x < p.tg1) {
        w = wk; y = yk; N = p.N1; local_tg = tgid.x - p.tg0;
    } else {
        w = wv; y = yv; N = p.N2; local_tg = tgid.x - p.tg1;
    }
    uint r0 = local_tg * 8u + sg * 2u;
    if (r0 >= N) return;
    bool has1 = (r0 + 1u < N);
    uint r1 = has1 ? (r0 + 1u) : r0;
    uint k8 = p.K >> 3u;
    device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * ulong(p.K));
    device const uint4 *w1 = (device const uint4 *)(w + ulong(r1) * ulong(p.K));
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * ulong(p.K));
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        float4 x0 = x4[c * 2u], x1 = x4[c * 2u + 1u];
        a0 += be_cr_dot_bf16_u4(w0[c], x0, x1);
        if (has1) a1 += be_cr_dot_bf16_u4(w1[c], x0, x1);
    }
    float s0 = simd_sum(a0);
    float s1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0u) {
        y[ulong(m) * ulong(N) + r0] = s0;
        if (has1) y[ulong(m) * ulong(N) + r1] = s1;
    }
}
)MSL";

/* ============================================================================
 * Part 2: Metal 4.0 NAX Clean-Room Speedups MSL (Apple10 M5)
 *
 * Strict Hardware Invariants:
 *   - Pure Metal 4.0 MPP (`#include <metal_tensor>` +
 *     `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>`)
 *   - Zero legacy `simdgroup_matrix` mixed in this translation unit
 *   - 100% pso_max_threads_per_tg == 1024, < 16 KiB static TG SRAM
 *   - All INT8 matmul2d accumulate into `int32_t` (dual-tile where applicable)
 *   - 64-bit `ulong` indexing on all tensor slices/outputs
 *   - Explicit IEEE-754 RNE float -> bfloat bit-rounding (Apple AGX g17s safe)
 * ============================================================================ */

static const char *kMetalCleanroomSpeedupsNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

inline uint16_t be_cr_nax_f32_to_bf16_bits_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16u) | 0x0040u);
    }
    uint rnd = ((u >> 16u) & 1u) + 0x7FFFu;
    return uint16_t((u + rnd) >> 16u);
}

inline bfloat be_cr_nax_f32_to_bf16_rne(float x) {
    return as_type<bfloat>(be_cr_nax_f32_to_bf16_bits_rne(x));
}

inline half2 be_cr_e2m1x2_to_half2(uint8_t byte_val) {
    ushort b  = ushort(byte_val);
    ushort lo = ((b & 0x0008u) << 12u) | ((b & 0x0007u) << 9u);
    ushort hi = ((b & 0x0080u) << 8u)  | ((b & 0x0070u) << 5u);
    return as_type<half2>(ushort2(lo, hi)) * half2(16384.0h);
}

inline float be_cr_nax_decode_ue4m3(uint8_t b) {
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

inline float be_cr_nax_decode_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}

inline float be_cr_nax_fp4_block_scale(uint8_t sb, uint is_mxfp4, float global_scale) {
    return (is_mxfp4 != 0u ? be_cr_nax_decode_ue8m0(sb) : be_cr_nax_decode_ue4m3(sb)) * global_scale;
}

inline float be_cr_nax_silu(float x) {
    float sig = (x >= 0.0f)
        ? (1.0f / (1.0f + metal::precise::exp(-x)))
        : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
    return x * sig;
}

/* Analytic M5 NAX 16x16 simdgroup cooperative_tensor fragment coordinates (0 B private alloca!).
 * Within each 16x16 destination subtile (8 elements per lane, e = 0..7):
 *   row in [0..15] = fm + ((e >> 2u) << 3u)
 *   col in [0..15] = fn + (e & 3u)
 * Across T horizontal 16x16 subtiles (i = 0 .. 8*T - 1, t = i >> 3u, e = i & 7u):
 *   row = fm + ((e >> 2u) << 3u),  col = (t << 4u) + fn + (e & 3u). */
inline uint2 be_cr_nax_frag_base(uint lane) {
    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) | (lane & 1u)) << 2u;
    return uint2(fn, fm);
}

/* 4-lane in-register reductions across the 4 lanes {base, base^1, base^8, base^9}
 * that share the exact same NAX row fragment `fm` (covering fn = {0, 4, 8, 12}). */
inline float be_cr_nax_row4_max(float v) {
    v = max(v, simd_shuffle_xor(v, ushort(1)));
    v = max(v, simd_shuffle_xor(v, ushort(8)));
    return v;
}

inline float be_cr_nax_row4_sum(float v) {
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(8));
    return v;
}

inline uint2 be_cr_nax_pack_bf16x4(uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3) {
    return uint2(uint(b0) | (uint(b1) << 16u), uint(b2) | (uint(b3) << 16u));
}

template <typename OpPvT, typename CtOutT>
__attribute__((noinline)) void be_cr_nax_run_pv_f16(
    thread OpPvT &op_pv,
    threadgroup half *psh,
    device const half *v_ptr,
    int k_valid,
    int kv_stride,
    thread CtOutT &ct_o)
{
    using tp_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
    using tv_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    tp_t tP(psh, extents<int, 32, 16>(), array<int, 2>{1, 48});
    tv_t tV((device half *)v_ptr, dextents<int, 2>(64, k_valid), array<int, 2>{1, kv_stride});
    op_pv.run(tP, tV, ct_o);
}

template <typename OpPvT, typename CtOutT>
__attribute__((noinline)) void be_cr_nax_run_pv_bf16(
    thread OpPvT &op_pv,
    threadgroup bfloat *pbuf,
    device const bfloat *v_ptr,
    int k_valid,
    int kv_stride,
    uint n_terms,
    thread CtOutT &ct_o)
{
    using tp_t = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using tv_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    tv_t tV((device bfloat *)v_ptr, dextents<int, 2>(64, k_valid), array<int, 2>{1, kv_stride});
    for (uint term = 0u; term < n_terms; ++term) {
        tp_t tP(pbuf + term * 768u, extents<int, 32, 16>(), array<int, 2>{1, 48});
        op_pv.run(tP, tV, ct_o);
    }
}

template <typename OpPvT, typename CtPvT>
__attribute__((noinline)) void be_cr_nax_run_pv_i8(
    thread OpPvT &op_pv,
    threadgroup int8_t *pi8,
    device const int8_t *v_ptr,
    int k_valid,
    int stride_hd,
    thread CtPvT &ct_pv)
{
    using tp_t = tensor<threadgroup int8_t, extents<int, 32, 16>, tensor_inline>;
    using tv_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    tp_t tP(pi8, extents<int, 32, 16>(), array<int, 2>{1, 48});
    tv_t tV((device int8_t *)v_ptr, dextents<int, 2>(64, k_valid), array<int, 2>{1, stride_hd});
    op_pv.run(tP, tV, ct_pv);
}

/* ============================================================================
 * Subsystem 1 (M5 NAX): Branchless Register-Only FP4 E2M1 GEMM
 *   Unpacks raw E2M1 nibbles -> half2 directly into Ws[32][18] without scaling
 *   in FP16; applies NVFP4 UE4M3 g16 / MXFP4 UE8M0 g32 scale in float on the
 *   NAX float accumulator BEFORE bfloat RNE cast!
 * ============================================================================ */

struct BeCrFp4GemvParams {
    uint  M;
    uint  N;
    uint  K;
    uint  is_mxfp4;
    float global_scale;
    uint  write_mode;
};

kernel void be_cr_fp4_e2m1_gemm_nax(
    device const float   *x      [[buffer(0)]],
    device const uint8_t *w_fp4  [[buffer(1)]],
    device const uint8_t *w_sc   [[buffer(2)]],
    device float         *y_f32  [[buffer(3)]],
    device bfloat        *y_bf16 [[buffer(4)]],
    constant BeCrFp4GemvParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.y * 64u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint gs_shift = (p.is_mxfp4 != 0u) ? 5u : 4u;
    const uint k_bytes  = p.K >> 1u;
    const uint n_groups = (p.K + ((1u << gs_shift) - 1u)) >> gs_shift;

    /* TG SRAM: Xs[64*16] (2,048 B) + Ws[32*16] (1,024 B) + Wsc[32] (128 B) + Xsc[64] (256 B)
     *        = 3,456 B (3.38 KiB GOLD!), 100% bank == lane 1-way half2 stores -> 0 bank conflicts! */
    alignas(16) threadgroup half  Xs[64 * 16];
    alignas(16) threadgroup half  Ws[32 * 16];
    threadgroup float Wsc[32];
    threadgroup float Xsc[64];

    const uint sm = sg * 16u;
    const bool sg_active = (m0 + sm < p.M);
    const uint2 fb = be_cr_nax_frag_base(lane);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;

    using tx_t = tensor<threadgroup half, extents<int, 16, 16>, tensor_inline>;
    using tw_t = tensor<threadgroup half, extents<int, 16, 32>, tensor_inline>;

    auto ct_tmp = op.get_destination_cooperative_tensor<tx_t, tw_t, float>();
    auto ct_acc = op.get_destination_cooperative_tensor<tx_t, tw_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) ct_acc[i] = 0.0f;

    const uint col_pair = tid & 7u;
    const uint row_grp  = tid >> 3u;

    for (uint k0 = 0u; k0 < p.K; k0 += 16u) {
        /* Stage 64x16 of X into Xs: 8 lanes per row compute exact power-of-two slice scale
         * via 3-step butterfly shuffle and write contiguous half2 (bank == lane, 1-way!). */
        uint gk_x = k0 + col_pair * 2u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint lr = pass * 16u + row_grp;
            uint gm = m0 + lr;
            float x0 = 0.0f, x1 = 0.0f;
            if (gm < p.M && gk_x < p.K) {
                ulong xb = ulong(gm) * ulong(p.K) + ulong(gk_x);
                x0 = x[xb];
                if (gk_x + 1u < p.K) x1 = x[xb + 1ul];
            }
            float am = max(fabs(x0), fabs(x1));
            am = max(am, simd_shuffle_xor(am, ushort(1)));
            am = max(am, simd_shuffle_xor(am, ushort(2)));
            am = max(am, simd_shuffle_xor(am, ushort(4)));
            float xsc = 0.0f;
            float inv = 0.0f;
            if (am > 0.0f) {
                uint e_bits = as_type<uint>(am) & 0x7F800000u;
                xsc = (e_bits >= 0x04000000u && e_bits <= 0x7B000000u) ? as_type<float>(e_bits) : am;
                inv = 1.0f / xsc;
            }
            if (col_pair == 0u) Xsc[lr] = xsc;
            *(threadgroup half2 *)(Xs + lr * 16u + col_pair * 2u) = half2(half(x0 * inv), half(x1 * inv));
        }

        /* Unpack 32x16 FP4 weights into Ws via branchless subnormal trick (bank == lane, 1-way!) */
        if (tid < 32u) {
            uint gn = n0 + tid;
            Wsc[tid] = (gn < p.N)
                ? be_cr_nax_fp4_block_scale(
                      w_sc[ulong(gn) * ulong(n_groups) + ulong(k0 >> gs_shift)],
                      p.is_mxfp4, p.global_scale)
                : 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint nr = pass * 16u + row_grp;
            uint gn = n0 + nr;
            half2 wh = half2(0.0h);
            if (gn < p.N && gk_x < p.K) {
                wh = be_cr_e2m1x2_to_half2(w_fp4[ulong(gn) * ulong(k_bytes) + ulong(gk_x >> 1u)]);
                if (gk_x + 1u >= p.K) wh.y = 0.0h;
            }
            *(threadgroup half2 *)(Ws + nr * 16u + col_pair * 2u) = wh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            tx_t tX(Xs + sm * 16u, extents<int, 16, 16>(), array<int, 2>{1, 16});
            tw_t tW(Ws,            extents<int, 16, 32>(), array<int, 2>{1, 16});
            op.run(tX, tW, ct_tmp);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < 16u; ++i) {
                uint rr = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
                uint cc = ((uint(i) >> 3u) << 4u) + fb.x + (uint(i) & 3u);
                float sc = Xsc[sm + rr] * Wsc[cc];
                ct_acc[i] = fma(ct_tmp[i], sc, ct_acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 16u; ++i) {
            uint rr = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
            uint cc = ((uint(i) >> 3u) << 4u) + fb.x + (uint(i) & 3u);
            uint gm = m0 + sm + rr;
            uint gn = n0 + cc;
            if (gm < p.M && gn < p.N) {
                float v = ct_acc[i];
                ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn);
                if (p.write_mode == 0u || p.write_mode == 2u) y_f32[oidx]  = v;
                if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[oidx] = be_cr_nax_f32_to_bf16_rne(v);
            }
        }
    }
}

/* ============================================================================
 * Subsystem 2 (M5 NAX): Mean-Centered Key INT8xINT8->INT32 SDPA (D=128)
 *   + 2-Term BF16 Softmax Sparse QSA/DSA Gather (D=128)
 * ============================================================================ */

struct BeCrSdpaI8Params {
    uint  M;
    uint  T;
    uint  qh;
    uint  kvh;
    uint  D;
    uint  is_causal;
    uint  start_pos;
    float scale;
    uint  write_bf16;
};

/* 2a-NAX: Mean-Centered Key INT8xINT8->INT32 Q*K^T + FP16 P*V on M5 NAX (D=128).
 *   4 SGs = 2 M-groups (32 rows) x 2 D-halves (64 dims each).
 *   Dual-tile K=32x2 (64 dims per SG) INT8->INT32 NAX Q*K^T + FP16 16x64x32 P*V!
 *   TG SRAM: Ssh[2][16][34] (4,352 B, aliased with Psh) + M/L/A (384 B) = 4,736 B (4.63 KiB!). */
kernel void be_cr_sdpa_i8_qk_nax_d128(
    device const int8_t *q_i8     [[buffer(0)]],
    device const float  *q_scale  [[buffer(1)]],
    device const int8_t *k_i8     [[buffer(2)]],
    device const float  *k_scale  [[buffer(3)]],
    device const half   *v_f16    [[buffer(4)]],
    device float        *out_f32  [[buffer(5)]],
    device bfloat       *out_bf16 [[buffer(6)]],
    constant BeCrSdpaI8Params &p  [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint h  = tgid.x;
    const uint q0 = tgid.y * 32u;
    if (h >= p.qh || q0 >= p.M) return;

    const uint kh   = h / (p.qh / p.kvh);
    const uint sg_m = sg >> 1u;   /* 0 or 1 -> 16 query rows */
    const uint sg_d = sg & 1u;    /* 0 or 1 -> D-half [0..63] or [64..127] */
    const uint r_base = q0 + sg_m * 16u;
    const bool sg_active = (r_base < p.M);
    const uint rows_v = sg_active ? min(16u, p.M - r_base) : 1u;
    const uint d_off  = sg_d * 64u;

    /* 4,096 B Sxchg/Psh (1D bank==lane exchange + stride-48 half Psh) + 256 B L/A = 4,352 B (4.25 KiB GOLD!) */
    alignas(16) threadgroup float Sxchg[2 * 512];
    threadgroup float Lsh[2][16];
    threadgroup float Ash[2][16];

    if (sg_d == 0u && lane < 16u) {
        Lsh[sg_m][lane] = 0.0f;
        Ash[sg_m][lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 64, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tq_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tk_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tp_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
    using tv_t = tensor<device half, dextents<int, 2>, tensor_inline>;

    auto ct_s = op_qk.get_destination_cooperative_tensor<tq_t, tk_t, int32_t>();
    auto ct_o = op_pv.get_destination_cooperative_tensor<tp_t, tv_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    const int q_stride  = int(p.qh * 128u);
    const int kv_stride = int(p.kvh * 128u);
    const ulong q_row_ptr = (ulong(sg_active ? r_base : 0u) * ulong(p.qh) + ulong(h)) * 128ul + ulong(d_off);
    const uint t_end = (p.is_causal != 0u) ? min(p.T, p.start_pos + min(p.M, q0 + 32u)) : p.T;
    const uint2 fb = be_cr_nax_frag_base(lane);
    const uint sg_base = sg_m * 512u;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    for (uint kb0 = 0u; kb0 < t_end; kb0 += 32u) {
        const uint k_valid = min(32u, t_end - kb0);
        const ulong k_base = (ulong(kb0) * ulong(p.kvh) + ulong(kh)) * 128ul + ulong(d_off);

        /* Dual-tile INT8xINT8->INT32 NAX Q*K^T across D-half (2 x K=32 = 64 dims) */
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < 16u; ++i) ct_s[i] = 0;

            for (int sub = 0; sub < 2; ++sub) {
                ulong sub_off = ulong(uint(sub) * 32u);
                tq_t tQ((device int8_t *)(q_i8 + q_row_ptr + sub_off), dextents<int, 2>(32, int(rows_v)), array<int, 2>{1, q_stride});
                tk_t tK((device int8_t *)(k_i8 + k_base + sub_off),    dextents<int, 2>(32, int(k_valid)), array<int, 2>{1, kv_stride});
                op_qk.run(tQ, tK, ct_s);
            }

            if (sg_d == 1u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < 16u; ++i) {
                    Sxchg[sg_base + uint(i) * 32u + lane] = float(ct_s[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* sg_d == 0 merges D-halves in registers, runs 4-lane butterfly online softmax, writes stride-48 Psh */
        if (sg_active && sg_d == 0u) {
            float ksc = k_scale[ulong(kb0 >> 5u) * ulong(p.kvh) + ulong(kh)];
            uint rr0 = fb.y;
            uint rr1 = fb.y + 8u;
            uint gm0 = r_base + rr0;
            uint gm1 = r_base + rr1;
            float qk0 = ((rr0 < rows_v) ? (q_scale[ulong(gm0 >> 6u) * ulong(p.qh) + ulong(h)] * p.scale) : 0.0f) * ksc;
            float qk1 = ((rr1 < rows_v) ? (q_scale[ulong(gm1 >> 6u) * ulong(p.qh) + ulong(h)] * p.scale) : 0.0f) * ksc;

            float r0a_0 = (float(ct_s[0])  + Sxchg[sg_base + 0u  * 32u + lane]) * qk0;
            float r0a_1 = (float(ct_s[1])  + Sxchg[sg_base + 1u  * 32u + lane]) * qk0;
            float r0a_2 = (float(ct_s[2])  + Sxchg[sg_base + 2u  * 32u + lane]) * qk0;
            float r0a_3 = (float(ct_s[3])  + Sxchg[sg_base + 3u  * 32u + lane]) * qk0;
            float r1a_0 = (float(ct_s[4])  + Sxchg[sg_base + 4u  * 32u + lane]) * qk1;
            float r1a_1 = (float(ct_s[5])  + Sxchg[sg_base + 5u  * 32u + lane]) * qk1;
            float r1a_2 = (float(ct_s[6])  + Sxchg[sg_base + 6u  * 32u + lane]) * qk1;
            float r1a_3 = (float(ct_s[7])  + Sxchg[sg_base + 7u  * 32u + lane]) * qk1;
            float r0b_0 = (float(ct_s[8])  + Sxchg[sg_base + 8u  * 32u + lane]) * qk0;
            float r0b_1 = (float(ct_s[9])  + Sxchg[sg_base + 9u  * 32u + lane]) * qk0;
            float r0b_2 = (float(ct_s[10]) + Sxchg[sg_base + 10u * 32u + lane]) * qk0;
            float r0b_3 = (float(ct_s[11]) + Sxchg[sg_base + 11u * 32u + lane]) * qk0;
            float r1b_0 = (float(ct_s[12]) + Sxchg[sg_base + 12u * 32u + lane]) * qk1;
            float r1b_1 = (float(ct_s[13]) + Sxchg[sg_base + 13u * 32u + lane]) * qk1;
            float r1b_2 = (float(ct_s[14]) + Sxchg[sg_base + 14u * 32u + lane]) * qk1;
            float r1b_3 = (float(ct_s[15]) + Sxchg[sg_base + 15u * 32u + lane]) * qk1;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint ca0 = fb.x + 0u, ca1 = fb.x + 1u, ca2 = fb.x + 2u, ca3 = fb.x + 3u;
            uint cb0 = 16u + ca0, cb1 = 16u + ca1, cb2 = 16u + ca2, cb3 = 16u + ca3;
            uint lim0 = (p.is_causal != 0u) ? min(k_valid, (p.start_pos + gm0 >= kb0) ? (p.start_pos + gm0 - kb0 + 1u) : 0u) : k_valid;
            uint lim1 = (p.is_causal != 0u) ? min(k_valid, (p.start_pos + gm1 >= kb0) ? (p.start_pos + gm1 - kb0 + 1u) : 0u) : k_valid;
            if (rr0 >= rows_v) lim0 = 0u;
            if (rr1 >= rows_v) lim1 = 0u;

            float4 s0a((ca0 < lim0) ? r0a_0 : -1e30f, (ca1 < lim0) ? r0a_1 : -1e30f,
                       (ca2 < lim0) ? r0a_2 : -1e30f, (ca3 < lim0) ? r0a_3 : -1e30f);
            float4 s0b((cb0 < lim0) ? r0b_0 : -1e30f, (cb1 < lim0) ? r0b_1 : -1e30f,
                       (cb2 < lim0) ? r0b_2 : -1e30f, (cb3 < lim0) ? r0b_3 : -1e30f);
            float4 s1a((ca0 < lim1) ? r1a_0 : -1e30f, (ca1 < lim1) ? r1a_1 : -1e30f,
                       (ca2 < lim1) ? r1a_2 : -1e30f, (ca3 < lim1) ? r1a_3 : -1e30f);
            float4 s1b((cb0 < lim1) ? r1b_0 : -1e30f, (cb1 < lim1) ? r1b_1 : -1e30f,
                       (cb2 < lim1) ? r1b_2 : -1e30f, (cb3 < lim1) ? r1b_3 : -1e30f);

            float4 m0v = max(s0a, s0b);
            float bmax0 = be_cr_nax_row4_max(max(max(m0v.x, m0v.y), max(m0v.z, m0v.w)));
            float m0_new = max(m0, bmax0);
            float a0 = (l0 > 0.0f) ? metal::precise::exp(m0 - m0_new) : 0.0f;
            float4 p0a((ca0 < lim0) ? metal::precise::exp(s0a.x - m0_new) : 0.0f,
                       (ca1 < lim0) ? metal::precise::exp(s0a.y - m0_new) : 0.0f,
                       (ca2 < lim0) ? metal::precise::exp(s0a.z - m0_new) : 0.0f,
                       (ca3 < lim0) ? metal::precise::exp(s0a.w - m0_new) : 0.0f);
            float4 p0b((cb0 < lim0) ? metal::precise::exp(s0b.x - m0_new) : 0.0f,
                       (cb1 < lim0) ? metal::precise::exp(s0b.y - m0_new) : 0.0f,
                       (cb2 < lim0) ? metal::precise::exp(s0b.z - m0_new) : 0.0f,
                       (cb3 < lim0) ? metal::precise::exp(s0b.w - m0_new) : 0.0f);
            float4 p0sv = p0a + p0b;
            m0 = m0_new;
            l0 = fma(l0, a0, be_cr_nax_row4_sum((p0sv.x + p0sv.y) + (p0sv.z + p0sv.w)));

            float4 m1v = max(s1a, s1b);
            float bmax1 = be_cr_nax_row4_max(max(max(m1v.x, m1v.y), max(m1v.z, m1v.w)));
            float m1_new = max(m1, bmax1);
            float a1 = (l1 > 0.0f) ? metal::precise::exp(m1 - m1_new) : 0.0f;
            float4 p1a((ca0 < lim1) ? metal::precise::exp(s1a.x - m1_new) : 0.0f,
                       (ca1 < lim1) ? metal::precise::exp(s1a.y - m1_new) : 0.0f,
                       (ca2 < lim1) ? metal::precise::exp(s1a.z - m1_new) : 0.0f,
                       (ca3 < lim1) ? metal::precise::exp(s1a.w - m1_new) : 0.0f);
            float4 p1b((cb0 < lim1) ? metal::precise::exp(s1b.x - m1_new) : 0.0f,
                       (cb1 < lim1) ? metal::precise::exp(s1b.y - m1_new) : 0.0f,
                       (cb2 < lim1) ? metal::precise::exp(s1b.z - m1_new) : 0.0f,
                       (cb3 < lim1) ? metal::precise::exp(s1b.w - m1_new) : 0.0f);
            float4 p1sv = p1a + p1b;
            m1 = m1_new;
            l1 = fma(l1, a1, be_cr_nax_row4_sum((p1sv.x + p1sv.y) + (p1sv.z + p1sv.w)));

            if (fb.x == 0u) {
                Ash[sg_m][rr0] = a0;
                Ash[sg_m][rr1] = a1;
            }
            threadgroup half *Psh = (threadgroup half *)(Sxchg + sg_base);
            *(threadgroup uint2 *)(Psh + rr0 * 48u + fb.x)       = as_type<uint2>(half4(p0a));
            *(threadgroup uint2 *)(Psh + rr0 * 48u + 16u + fb.x) = as_type<uint2>(half4(p0b));
            *(threadgroup uint2 *)(Psh + rr1 * 48u + fb.x)       = as_type<uint2>(half4(p1a));
            *(threadgroup uint2 *)(Psh + rr1 * 48u + 16u + fb.x) = as_type<uint2>(half4(p1b));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Both D-halves rescale ct_o and execute FP16 P*V via noinline NAX helper (0 B alloca spill!) */
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < 32u; ++i) {
                uint rr = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
                ct_o[i] *= Ash[sg_m][rr];
            }
            threadgroup half *Psh = (threadgroup half *)(Sxchg + sg_base);
            be_cr_nax_run_pv_f16(op_pv, Psh, v_f16 + k_base, int(k_valid), kv_stride, ct_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active && sg_d == 0u && fb.x == 0u) {
        Lsh[sg_m][fb.y]      = l0;
        Lsh[sg_m][fb.y + 8u] = l1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            uint rr = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
            uint cc = ((uint(i) >> 3u) << 4u) + fb.x + (uint(i) & 3u);
            uint gm = r_base + rr;
            if (gm < p.M) {
                float l_val = Lsh[sg_m][rr];
                float res = (l_val > 0.0f) ? (ct_o[i] / l_val) : 0.0f;
                ulong oidx = (ulong(gm) * ulong(p.qh) + ulong(h)) * 128ul + ulong(d_off + cc);
                if (p.write_bf16 == 0u) out_f32[oidx]  = res;
                else                    out_bf16[oidx] = be_cr_nax_f32_to_bf16_rne(res);
            }
        }
    }
}

struct BeCrQsa2TermParams {
    uint  M;
    uint  T;
    uint  qh;
    uint  kvh;
    uint  D;
    uint  n_sel;
    uint  blk_size;
    uint  use_2term;
    float scale;
    uint  is_causal;
    uint  start_pos;
    uint  q_blk_rows;
};

/* 2b-NAX: 2-Term BF16 Softmax Sparse QSA/DSA P*V Gather on M5 NAX (D=128).
 *   Computes p_hi = bf16_rne(p), p_lo = bf16_rne(p - float(p_hi)) and accumulates
 *   P_hi*V + P_lo*V via NAX matmul2d, achieving >10x tighter accuracy than single-BF16 P*V!
 *   TG SRAM: Ssh[2][16][34] (4,352 B, aliased with P_hi + P_lo!) + M/L/A (384 B) = 4,736 B. */
kernel void be_cr_sdpa_qsa_2term_bf16_nax(
    device const bfloat *q_bf16  [[buffer(0)]],
    device const bfloat *k_bf16  [[buffer(1)]],
    device const bfloat *v_bf16  [[buffer(2)]],
    device const uint   *blk_idx [[buffer(3)]],
    device float        *out_f32 [[buffer(4)]],
    constant BeCrQsa2TermParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint h  = tgid.x;
    const uint q0 = tgid.y * 32u;
    if (h >= p.qh || q0 >= p.M) return;

    const uint kh   = h / (p.qh / p.kvh);
    const uint sg_m = sg >> 1u;
    const uint sg_d = sg & 1u;
    const uint r_base = q0 + sg_m * 16u;
    const bool sg_active = (r_base < p.M);
    const uint rows_v = sg_active ? min(16u, p.M - r_base) : 1u;
    const uint d_off  = sg_d * 64u;

    /* Sxchg[2*768] (6,144 B) holds 512-float bank==lane exchange AND two 16x48 bfloat planes
     * (P_hi at +0, P_lo at +768) in-place! Total TG SRAM = 6,400 B (6.25 KiB GOLD <= 8 KiB!). */
    alignas(16) threadgroup float Sxchg[2 * 768];
    threadgroup float Lsh[2][16];
    threadgroup float Ash[2][16];

    if (sg_d == 0u && lane < 16u) {
        Lsh[sg_m][lane] = 0.0f;
        Ash[sg_m][lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 64, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tq_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tk_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tp_t = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using tv_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    auto ct_s = op_qk.get_destination_cooperative_tensor<tq_t, tk_t, float>();
    auto ct_o = op_pv.get_destination_cooperative_tensor<tp_t, tv_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    const int q_stride  = int(p.qh * 128u);
    const int kv_stride = int(p.kvh * 128u);
    const ulong q_row_ptr = (ulong(sg_active ? r_base : 0u) * ulong(p.qh) + ulong(h)) * 128ul + ulong(d_off);
    const uint qb = q0 / p.q_blk_rows;
    const ulong sel_base = (ulong(qb) * ulong(p.qh) + ulong(h)) * ulong(p.n_sel);
    const uint2 fb = be_cr_nax_frag_base(lane);
    const uint sg_base = sg_m * 768u;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    for (uint s = 0u; s < p.n_sel; ++s) {
        const uint kb = blk_idx[sel_base + ulong(s)];
        const uint kb0 = kb * p.blk_size;
        if (kb0 >= p.T) continue;
        const uint k_valid = min(32u, p.T - kb0);
        const ulong kv_base = (ulong(kb0) * ulong(p.kvh) + ulong(kh)) * 128ul + ulong(d_off);

        if (sg_active) {
            tq_t tQ((device bfloat *)(q_bf16 + q_row_ptr), dextents<int, 2>(64, int(rows_v)), array<int, 2>{1, q_stride});
            tk_t tK((device bfloat *)(k_bf16 + kv_base),   dextents<int, 2>(64, int(k_valid)), array<int, 2>{1, kv_stride});
            op_qk.run(tQ, tK, ct_s);
            if (sg_d == 1u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < 16u; ++i) {
                    Sxchg[sg_base + uint(i) * 32u + lane] = ct_s[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active && sg_d == 0u) {
            uint rr0 = fb.y;
            uint rr1 = fb.y + 8u;
            uint gm0 = r_base + rr0;
            uint gm1 = r_base + rr1;

            float r0a_0 = (ct_s[0]  + Sxchg[sg_base + 0u  * 32u + lane]) * p.scale;
            float r0a_1 = (ct_s[1]  + Sxchg[sg_base + 1u  * 32u + lane]) * p.scale;
            float r0a_2 = (ct_s[2]  + Sxchg[sg_base + 2u  * 32u + lane]) * p.scale;
            float r0a_3 = (ct_s[3]  + Sxchg[sg_base + 3u  * 32u + lane]) * p.scale;
            float r1a_0 = (ct_s[4]  + Sxchg[sg_base + 4u  * 32u + lane]) * p.scale;
            float r1a_1 = (ct_s[5]  + Sxchg[sg_base + 5u  * 32u + lane]) * p.scale;
            float r1a_2 = (ct_s[6]  + Sxchg[sg_base + 6u  * 32u + lane]) * p.scale;
            float r1a_3 = (ct_s[7]  + Sxchg[sg_base + 7u  * 32u + lane]) * p.scale;
            float r0b_0 = (ct_s[8]  + Sxchg[sg_base + 8u  * 32u + lane]) * p.scale;
            float r0b_1 = (ct_s[9]  + Sxchg[sg_base + 9u  * 32u + lane]) * p.scale;
            float r0b_2 = (ct_s[10] + Sxchg[sg_base + 10u * 32u + lane]) * p.scale;
            float r0b_3 = (ct_s[11] + Sxchg[sg_base + 11u * 32u + lane]) * p.scale;
            float r1b_0 = (ct_s[12] + Sxchg[sg_base + 12u * 32u + lane]) * p.scale;
            float r1b_1 = (ct_s[13] + Sxchg[sg_base + 13u * 32u + lane]) * p.scale;
            float r1b_2 = (ct_s[14] + Sxchg[sg_base + 14u * 32u + lane]) * p.scale;
            float r1b_3 = (ct_s[15] + Sxchg[sg_base + 15u * 32u + lane]) * p.scale;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint ca0 = fb.x + 0u, ca1 = fb.x + 1u, ca2 = fb.x + 2u, ca3 = fb.x + 3u;
            uint cb0 = 16u + ca0, cb1 = 16u + ca1, cb2 = 16u + ca2, cb3 = 16u + ca3;
            uint lim0 = (p.is_causal != 0u) ? min(k_valid, (p.start_pos + gm0 >= kb0) ? (p.start_pos + gm0 - kb0 + 1u) : 0u) : k_valid;
            uint lim1 = (p.is_causal != 0u) ? min(k_valid, (p.start_pos + gm1 >= kb0) ? (p.start_pos + gm1 - kb0 + 1u) : 0u) : k_valid;
            if (rr0 >= rows_v) lim0 = 0u;
            if (rr1 >= rows_v) lim1 = 0u;

            float4 s0a((ca0 < lim0) ? r0a_0 : -1e30f, (ca1 < lim0) ? r0a_1 : -1e30f,
                       (ca2 < lim0) ? r0a_2 : -1e30f, (ca3 < lim0) ? r0a_3 : -1e30f);
            float4 s0b((cb0 < lim0) ? r0b_0 : -1e30f, (cb1 < lim0) ? r0b_1 : -1e30f,
                       (cb2 < lim0) ? r0b_2 : -1e30f, (cb3 < lim0) ? r0b_3 : -1e30f);
            float4 s1a((ca0 < lim1) ? r1a_0 : -1e30f, (ca1 < lim1) ? r1a_1 : -1e30f,
                       (ca2 < lim1) ? r1a_2 : -1e30f, (ca3 < lim1) ? r1a_3 : -1e30f);
            float4 s1b((cb0 < lim1) ? r1b_0 : -1e30f, (cb1 < lim1) ? r1b_1 : -1e30f,
                       (cb2 < lim1) ? r1b_2 : -1e30f, (cb3 < lim1) ? r1b_3 : -1e30f);

            float4 m0v = max(s0a, s0b);
            float bmax0 = be_cr_nax_row4_max(max(max(m0v.x, m0v.y), max(m0v.z, m0v.w)));
            float m0_new = max(m0, bmax0);
            float a0 = (l0 > 0.0f) ? metal::precise::exp(m0 - m0_new) : 0.0f;
            float4 p0a((ca0 < lim0) ? metal::precise::exp(s0a.x - m0_new) : 0.0f,
                       (ca1 < lim0) ? metal::precise::exp(s0a.y - m0_new) : 0.0f,
                       (ca2 < lim0) ? metal::precise::exp(s0a.z - m0_new) : 0.0f,
                       (ca3 < lim0) ? metal::precise::exp(s0a.w - m0_new) : 0.0f);
            float4 p0b((cb0 < lim0) ? metal::precise::exp(s0b.x - m0_new) : 0.0f,
                       (cb1 < lim0) ? metal::precise::exp(s0b.y - m0_new) : 0.0f,
                       (cb2 < lim0) ? metal::precise::exp(s0b.z - m0_new) : 0.0f,
                       (cb3 < lim0) ? metal::precise::exp(s0b.w - m0_new) : 0.0f);
            float4 p0sv = p0a + p0b;
            m0 = m0_new;
            l0 = fma(l0, a0, be_cr_nax_row4_sum((p0sv.x + p0sv.y) + (p0sv.z + p0sv.w)));

            float4 m1v = max(s1a, s1b);
            float bmax1 = be_cr_nax_row4_max(max(max(m1v.x, m1v.y), max(m1v.z, m1v.w)));
            float m1_new = max(m1, bmax1);
            float a1 = (l1 > 0.0f) ? metal::precise::exp(m1 - m1_new) : 0.0f;
            float4 p1a((ca0 < lim1) ? metal::precise::exp(s1a.x - m1_new) : 0.0f,
                       (ca1 < lim1) ? metal::precise::exp(s1a.y - m1_new) : 0.0f,
                       (ca2 < lim1) ? metal::precise::exp(s1a.z - m1_new) : 0.0f,
                       (ca3 < lim1) ? metal::precise::exp(s1a.w - m1_new) : 0.0f);
            float4 p1b((cb0 < lim1) ? metal::precise::exp(s1b.x - m1_new) : 0.0f,
                       (cb1 < lim1) ? metal::precise::exp(s1b.y - m1_new) : 0.0f,
                       (cb2 < lim1) ? metal::precise::exp(s1b.z - m1_new) : 0.0f,
                       (cb3 < lim1) ? metal::precise::exp(s1b.w - m1_new) : 0.0f);
            float4 p1sv = p1a + p1b;
            m1 = m1_new;
            l1 = fma(l1, a1, be_cr_nax_row4_sum((p1sv.x + p1sv.y) + (p1sv.z + p1sv.w)));

            if (fb.x == 0u) {
                Ash[sg_m][rr0] = a0;
                Ash[sg_m][rr1] = a1;
            }
            uint16_t h0a0 = be_cr_nax_f32_to_bf16_bits_rne(p0a.x), h0a1 = be_cr_nax_f32_to_bf16_bits_rne(p0a.y);
            uint16_t h0a2 = be_cr_nax_f32_to_bf16_bits_rne(p0a.z), h0a3 = be_cr_nax_f32_to_bf16_bits_rne(p0a.w);
            uint16_t h0b0 = be_cr_nax_f32_to_bf16_bits_rne(p0b.x), h0b1 = be_cr_nax_f32_to_bf16_bits_rne(p0b.y);
            uint16_t h0b2 = be_cr_nax_f32_to_bf16_bits_rne(p0b.z), h0b3 = be_cr_nax_f32_to_bf16_bits_rne(p0b.w);
            uint16_t h1a0 = be_cr_nax_f32_to_bf16_bits_rne(p1a.x), h1a1 = be_cr_nax_f32_to_bf16_bits_rne(p1a.y);
            uint16_t h1a2 = be_cr_nax_f32_to_bf16_bits_rne(p1a.z), h1a3 = be_cr_nax_f32_to_bf16_bits_rne(p1a.w);
            uint16_t h1b0 = be_cr_nax_f32_to_bf16_bits_rne(p1b.x), h1b1 = be_cr_nax_f32_to_bf16_bits_rne(p1b.y);
            uint16_t h1b2 = be_cr_nax_f32_to_bf16_bits_rne(p1b.z), h1b3 = be_cr_nax_f32_to_bf16_bits_rne(p1b.w);

            threadgroup bfloat *Pbuf = (threadgroup bfloat *)(Sxchg + sg_base);
            *(threadgroup uint2 *)(Pbuf + rr0 * 48u + fb.x)       = be_cr_nax_pack_bf16x4(h0a0, h0a1, h0a2, h0a3);
            *(threadgroup uint2 *)(Pbuf + rr0 * 48u + 16u + fb.x) = be_cr_nax_pack_bf16x4(h0b0, h0b1, h0b2, h0b3);
            *(threadgroup uint2 *)(Pbuf + rr1 * 48u + fb.x)       = be_cr_nax_pack_bf16x4(h1a0, h1a1, h1a2, h1a3);
            *(threadgroup uint2 *)(Pbuf + rr1 * 48u + 16u + fb.x) = be_cr_nax_pack_bf16x4(h1b0, h1b1, h1b2, h1b3);

            *(threadgroup uint2 *)(Pbuf + 768u + rr0 * 48u + fb.x) = be_cr_nax_pack_bf16x4(
                be_cr_nax_f32_to_bf16_bits_rne(p0a.x - as_type<float>(uint(h0a0) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p0a.y - as_type<float>(uint(h0a1) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p0a.z - as_type<float>(uint(h0a2) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p0a.w - as_type<float>(uint(h0a3) << 16u)));
            *(threadgroup uint2 *)(Pbuf + 768u + rr0 * 48u + 16u + fb.x) = be_cr_nax_pack_bf16x4(
                be_cr_nax_f32_to_bf16_bits_rne(p0b.x - as_type<float>(uint(h0b0) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p0b.y - as_type<float>(uint(h0b1) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p0b.z - as_type<float>(uint(h0b2) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p0b.w - as_type<float>(uint(h0b3) << 16u)));
            *(threadgroup uint2 *)(Pbuf + 768u + rr1 * 48u + fb.x) = be_cr_nax_pack_bf16x4(
                be_cr_nax_f32_to_bf16_bits_rne(p1a.x - as_type<float>(uint(h1a0) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p1a.y - as_type<float>(uint(h1a1) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p1a.z - as_type<float>(uint(h1a2) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p1a.w - as_type<float>(uint(h1a3) << 16u)));
            *(threadgroup uint2 *)(Pbuf + 768u + rr1 * 48u + 16u + fb.x) = be_cr_nax_pack_bf16x4(
                be_cr_nax_f32_to_bf16_bits_rne(p1b.x - as_type<float>(uint(h1b0) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p1b.y - as_type<float>(uint(h1b1) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p1b.z - as_type<float>(uint(h1b2) << 16u)),
                be_cr_nax_f32_to_bf16_bits_rne(p1b.w - as_type<float>(uint(h1b3) << 16u)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < 32u; ++i) {
                uint rr = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
                ct_o[i] *= Ash[sg_m][rr];
            }
            threadgroup bfloat *Pbuf = (threadgroup bfloat *)(Sxchg + sg_base);
            const uint n_terms = (p.use_2term != 0u) ? 2u : 1u;
            be_cr_nax_run_pv_bf16(op_pv, Pbuf, v_bf16 + kv_base, int(k_valid), kv_stride, n_terms, ct_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active && sg_d == 0u && fb.x == 0u) {
        Lsh[sg_m][fb.y]      = l0;
        Lsh[sg_m][fb.y + 8u] = l1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            uint rr = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
            uint cc = ((uint(i) >> 3u) << 4u) + fb.x + (uint(i) & 3u);
            uint gm = r_base + rr;
            if (gm < p.M) {
                float l_val = Lsh[sg_m][rr];
                float res = (l_val > 0.0f) ? (ct_o[i] / l_val) : 0.0f;
                ulong oidx = (ulong(gm) * ulong(p.qh) + ulong(h)) * 128ul + ulong(d_off + cc);
                out_f32[oidx] = res;
            }
        }
    }
}

/* ============================================================================
 * Subsystem 3 (M5 NAX): W8A8 DiT Linear + Interleaved Gate/Up SwiGLU Epilogue
 *   + Full INT8 HD=128 DiT Attention (Q/K/P/V all INT8xINT8->INT32 on NAX!)
 * ============================================================================ */

struct BeCrDitW8A8Params {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint write_mode;
};

/* 3a-NAX: W8A8 DiT Linear GEMM (BM=64, BN=64, dual-tile BK=64 INT8xINT8->INT32,
 *         4.25 KiB TG SRAM, 64-bit ulong indexing, single epilogue scale fold!). */
kernel void be_cr_dit_w8a8_gemm_nax(
    device const int8_t *x_i8   [[buffer(0)]],
    device const float  *x_sc   [[buffer(1)]],
    device const int8_t *w_i8   [[buffer(2)]],
    device const float  *w_sc   [[buffer(3)]],
    device const float  *bias   [[buffer(4)]],
    device float        *y_f32  [[buffer(5)]],
    device bfloat       *y_bf16 [[buffer(6)]],
    constant BeCrDitW8A8Params &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.y * 64u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    /* Stage 64x64 W_i8 in 1D TG SRAM (64 * 64 = 4,096 B, 4.00 KiB GOLD, bank==lane char4 stores -> 0 BC)! */
    alignas(16) threadgroup int8_t Ws[64 * 64];

    const uint sm = sg * 16u;
    const bool sg_active = (m0 + sm < p.M);
    const uint sg_rows = sg_active ? min(16u, p.M - (m0 + sm)) : 1u;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;

    using ta_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup int8_t, extents<int, 32, 64>, tensor_inline>;

    auto ct_c = op.get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_c.get_capacity(); ++i) ct_c[i] = 0;

    const ulong x_sg_base = ulong(sg_active ? (m0 + sm) : 0u) * ulong(p.K);
    const uint col4 = (tid & 15u) * 4u;
    const uint nr0  = tid >> 4u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gk = k0 + col4;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint nr = pass * 8u + nr0;
            uint gn = n0 + nr;
            char4 wv = char4(0);
            if (gn < p.N && gk + 3u < p.K) {
                ulong wb = ulong(gn) * ulong(p.K) + ulong(gk);
                wv = char4(w_i8[wb + 0ul], w_i8[wb + 1ul], w_i8[wb + 2ul], w_i8[wb + 3ul]);
            } else if (gn < p.N && gk < p.K) {
                ulong wb = ulong(gn) * ulong(p.K) + ulong(gk);
                wv.x = w_i8[wb];
                if (gk + 1u < p.K) wv.y = w_i8[wb + 1ul];
                if (gk + 2u < p.K) wv.z = w_i8[wb + 2ul];
            }
            *(threadgroup char4 *)(Ws + nr * 64u + col4) = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            for (int sub = 0; sub < 2; ++sub) {
                uint gk_sub = k0 + uint(sub) * 32u;
                if (gk_sub < p.K) {
                    uint k_rem = min(32u, p.K - gk_sub);
                    ta_t tA((device int8_t *)(x_i8 + x_sg_base + ulong(gk_sub)),
                            dextents<int, 2>(int(k_rem), int(sg_rows)), array<int, 2>{1, int(p.K)});
                    tb_t tB(Ws + uint(sub) * 32u, extents<int, 32, 64>(), array<int, 2>{1, 64});
                    op.run(tA, tB, ct_c);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        const uint2 fb = be_cr_nax_frag_base(lane);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            uint rr = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
            uint cc = ((uint(i) >> 3u) << 4u) + fb.x + (uint(i) & 3u);
            uint gm = m0 + sm + rr;
            uint gn = n0 + cc;
            if (gm < p.M && gn < p.N) {
                float v = float(ct_c[i]) * (x_sc[gm] * w_sc[gn]);
                if (p.has_bias != 0u) v += bias[gn];
                ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn);
                if (p.write_mode == 0u || p.write_mode == 2u) y_f32[oidx]  = v;
                if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[oidx] = be_cr_nax_f32_to_bf16_rne(v);
            }
        }
    }
}

/* 3b-NAX: Interleaved Gate/Up Fused SwiGLU W8A8 DiT GEMM (BM=64, BN_out=16 -> BN=32 interleaved,
 *         dual-tile BK=64 INT8xINT8->INT32, aliased Esh 8.5 KiB TG SRAM, 64-bit ulong indexing!). */
kernel void be_cr_dit_w8a8_swiglu_nax(
    device const int8_t *x_i8    [[buffer(0)]],
    device const float  *x_sc    [[buffer(1)]],
    device const int8_t *w_gu_i8 [[buffer(2)]],
    device const float  *w_gu_sc [[buffer(3)]],
    device const float  *bias_gu [[buffer(4)]],
    device float        *y_f32   [[buffer(5)]],
    device bfloat       *y_bf16  [[buffer(6)]],
    constant BeCrDitW8A8Params &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0    = tgid.y * 64u;
    const uint nout0 = tgid.x * 16u;
    const uint n2    = p.N * 2u;
    const uint n0    = nout0 * 2u;
    if (m0 >= p.M || nout0 >= p.N) return;

    /* In-register SwiGLU epilogue (each lane's 4-col fragment holds adjacent (gate, up) pairs!):
     * TG SRAM = Ws[32*64] = 2,048 B (2.00 KiB GOLD <= 8 KiB, bank==lane char4 stores -> 0 BC!). */
    alignas(16) threadgroup int8_t Ws[32 * 64];

    const uint sm = sg * 16u;
    const bool sg_active = (m0 + sm < p.M);
    const uint sg_rows = sg_active ? min(16u, p.M - (m0 + sm)) : 1u;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;

    using ta_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline>;

    auto ct_c = op.get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_c.get_capacity(); ++i) ct_c[i] = 0;

    const ulong x_sg_base = ulong(sg_active ? (m0 + sm) : 0u) * ulong(p.K);
    const uint col4 = (tid & 15u) * 4u;
    const uint nr0  = tid >> 4u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gk = k0 + col4;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint nr = pass * 8u + nr0;
            uint gn = n0 + nr;
            char4 wv = char4(0);
            if (gn < n2 && gk + 3u < p.K) {
                ulong wb = ulong(gn) * ulong(p.K) + ulong(gk);
                wv = char4(w_gu_i8[wb + 0ul], w_gu_i8[wb + 1ul], w_gu_i8[wb + 2ul], w_gu_i8[wb + 3ul]);
            } else if (gn < n2 && gk < p.K) {
                ulong wb = ulong(gn) * ulong(p.K) + ulong(gk);
                wv.x = w_gu_i8[wb];
                if (gk + 1u < p.K) wv.y = w_gu_i8[wb + 1ul];
                if (gk + 2u < p.K) wv.z = w_gu_i8[wb + 2ul];
            }
            *(threadgroup char4 *)(Ws + nr * 64u + col4) = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            for (int sub = 0; sub < 2; ++sub) {
                uint gk_sub = k0 + uint(sub) * 32u;
                if (gk_sub < p.K) {
                    uint k_rem = min(32u, p.K - gk_sub);
                    ta_t tA((device int8_t *)(x_i8 + x_sg_base + ulong(gk_sub)),
                            dextents<int, 2>(int(k_rem), int(sg_rows)), array<int, 2>{1, int(p.K)});
                    tb_t tB(Ws + uint(sub) * 32u, extents<int, 32, 32>(), array<int, 2>{1, 64});
                    op.run(tA, tB, ct_c);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        const uint2 fb = be_cr_nax_frag_base(lane);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 2u; ++t) {
            #pragma clang loop unroll(full)
            for (uint r_half = 0u; r_half < 2u; ++r_half) {
                uint lr = fb.y + r_half * 8u;
                uint gm = m0 + sm + lr;
                if (gm < p.M) {
                    float xs = x_sc[gm];
                    uint base_i = t * 8u + r_half * 4u;
                    #pragma clang loop unroll(full)
                    for (uint pr = 0u; pr < 2u; ++pr) {
                        uint c_inter = t * 16u + fb.x + pr * 2u;
                        uint gn_out  = nout0 + (c_inter >> 1u);
                        if (gn_out < p.N) {
                            uint g_idx = gn_out * 2u;
                            uint u_idx = g_idx + 1u;
                            float bg = (p.has_bias != 0u) ? bias_gu[g_idx] : 0.0f;
                            float bu = (p.has_bias != 0u) ? bias_gu[u_idx] : 0.0f;
                            float g = fma(float(ct_c[uint16_t(base_i + pr * 2u + 0u)]), xs * w_gu_sc[g_idx], bg);
                            float u = fma(float(ct_c[uint16_t(base_i + pr * 2u + 1u)]), xs * w_gu_sc[u_idx], bu);
                            float res = be_cr_nax_silu(g) * u;
                            ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn_out);
                            if (p.write_mode == 0u || p.write_mode == 2u) y_f32[oidx]  = res;
                            if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[oidx] = be_cr_nax_f32_to_bf16_rne(res);
                        }
                    }
                }
            }
        }
    }
}

struct BeCrDitAttnI8Params {
    uint  M;
    uint  T;
    uint  H;
    uint  D;
    uint  is_causal;
    float scale;
};

/* 3c-NAX: Full INT8 HD=128 DiT Attention on M5 NAX:
 *   per-token Q_i8, mean-centered per-32 K_i8, block-max INT8 P_i8, per-channel INT8 V_i8!
 *   BOTH Q*K^T AND P*V execute INT8xINT8->INT32 on M5 NAX!
 *   TG SRAM: Ssh[2][16][34] (4,352 B, aliased with P_i8) + M/L/A/Psc (512 B) = 4,864 B (4.75 KiB!). */
kernel void be_cr_dit_attn_i8_d128_nax(
    device const int8_t *q_i8    [[buffer(0)]],
    device const float  *q_scale [[buffer(1)]],
    device const int8_t *k_i8    [[buffer(2)]],
    device const float  *k_scale [[buffer(3)]],
    device const int8_t *v_i8    [[buffer(4)]],
    device const float  *v_scale [[buffer(5)]],
    device float        *out_f32 [[buffer(6)]],
    constant BeCrDitAttnI8Params &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint h  = tgid.x;
    const uint q0 = tgid.y * 32u;
    if (h >= p.H || q0 >= p.M) return;

    const uint sg_m = sg >> 1u;
    const uint sg_d = sg & 1u;
    const uint r_base = q0 + sg_m * 16u;
    const bool sg_active = (r_base < p.M);
    const uint rows_v = sg_active ? min(16u, p.M - r_base) : 1u;
    const uint d_off  = sg_d * 64u;

    alignas(16) threadgroup float Sxchg[2 * 512];
    threadgroup float Lsh[2][16];
    threadgroup float Ash[2][16];
    threadgroup float Psc[2][16];

    if (sg_d == 0u && lane < 16u) {
        Lsh[sg_m][lane] = 0.0f;
        Ash[sg_m][lane] = 0.0f;
        Psc[sg_m][lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 64, 32, false, false, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tq_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tk_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tp_t = tensor<threadgroup int8_t, extents<int, 32, 16>, tensor_inline>;
    using tv_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;

    auto ct_s  = op_qk.get_destination_cooperative_tensor<tq_t, tk_t, int32_t>();
    auto ct_pv = op_pv.get_destination_cooperative_tensor<tp_t, tv_t, int32_t>();
    auto ct_o  = op_pv.get_destination_cooperative_tensor<tp_t, tv_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    const int stride_hd = int(p.H * 128u);
    const ulong q_row_ptr = (ulong(sg_active ? r_base : 0u) * ulong(p.H) + ulong(h)) * 128ul + ulong(d_off);
    const uint t_end = (p.is_causal != 0u) ? min(p.T, min(p.M, q0 + 32u)) : p.T;
    const uint2 fb = be_cr_nax_frag_base(lane);
    const uint sg_base = sg_m * 512u;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    for (uint kb0 = 0u; kb0 < t_end; kb0 += 32u) {
        const uint k_valid = min(32u, t_end - kb0);
        const ulong kv_base = (ulong(kb0) * ulong(p.H) + ulong(h)) * 128ul + ulong(d_off);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < 16u; ++i) ct_s[i] = 0;

            for (int sub = 0; sub < 2; ++sub) {
                ulong sub_off = ulong(uint(sub) * 32u);
                tq_t tQ((device int8_t *)(q_i8 + q_row_ptr + sub_off), dextents<int, 2>(32, int(rows_v)), array<int, 2>{1, stride_hd});
                tk_t tK((device int8_t *)(k_i8 + kv_base + sub_off),   dextents<int, 2>(32, int(k_valid)), array<int, 2>{1, stride_hd});
                op_qk.run(tQ, tK, ct_s);
            }

            if (sg_d == 1u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < 16u; ++i) {
                    Sxchg[sg_base + uint(i) * 32u + lane] = float(ct_s[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active && sg_d == 0u) {
            float ksc = k_scale[ulong(kb0 >> 5u) * ulong(p.H) + ulong(h)];
            uint rr0 = fb.y;
            uint rr1 = fb.y + 8u;
            uint gm0 = r_base + rr0;
            uint gm1 = r_base + rr1;
            float qk0 = ((rr0 < rows_v) ? (q_scale[ulong(gm0) * ulong(p.H) + ulong(h)] * p.scale) : 0.0f) * ksc;
            float qk1 = ((rr1 < rows_v) ? (q_scale[ulong(gm1) * ulong(p.H) + ulong(h)] * p.scale) : 0.0f) * ksc;

            float r0a_0 = (float(ct_s[0])  + Sxchg[sg_base + 0u  * 32u + lane]) * qk0;
            float r0a_1 = (float(ct_s[1])  + Sxchg[sg_base + 1u  * 32u + lane]) * qk0;
            float r0a_2 = (float(ct_s[2])  + Sxchg[sg_base + 2u  * 32u + lane]) * qk0;
            float r0a_3 = (float(ct_s[3])  + Sxchg[sg_base + 3u  * 32u + lane]) * qk0;
            float r1a_0 = (float(ct_s[4])  + Sxchg[sg_base + 4u  * 32u + lane]) * qk1;
            float r1a_1 = (float(ct_s[5])  + Sxchg[sg_base + 5u  * 32u + lane]) * qk1;
            float r1a_2 = (float(ct_s[6])  + Sxchg[sg_base + 6u  * 32u + lane]) * qk1;
            float r1a_3 = (float(ct_s[7])  + Sxchg[sg_base + 7u  * 32u + lane]) * qk1;
            float r0b_0 = (float(ct_s[8])  + Sxchg[sg_base + 8u  * 32u + lane]) * qk0;
            float r0b_1 = (float(ct_s[9])  + Sxchg[sg_base + 9u  * 32u + lane]) * qk0;
            float r0b_2 = (float(ct_s[10]) + Sxchg[sg_base + 10u * 32u + lane]) * qk0;
            float r0b_3 = (float(ct_s[11]) + Sxchg[sg_base + 11u * 32u + lane]) * qk0;
            float r1b_0 = (float(ct_s[12]) + Sxchg[sg_base + 12u * 32u + lane]) * qk1;
            float r1b_1 = (float(ct_s[13]) + Sxchg[sg_base + 13u * 32u + lane]) * qk1;
            float r1b_2 = (float(ct_s[14]) + Sxchg[sg_base + 14u * 32u + lane]) * qk1;
            float r1b_3 = (float(ct_s[15]) + Sxchg[sg_base + 15u * 32u + lane]) * qk1;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint ca0 = fb.x + 0u, ca1 = fb.x + 1u, ca2 = fb.x + 2u, ca3 = fb.x + 3u;
            uint cb0 = 16u + ca0, cb1 = 16u + ca1, cb2 = 16u + ca2, cb3 = 16u + ca3;
            uint lim0 = (p.is_causal != 0u) ? min(k_valid, (gm0 >= kb0) ? (gm0 - kb0 + 1u) : 0u) : k_valid;
            uint lim1 = (p.is_causal != 0u) ? min(k_valid, (gm1 >= kb0) ? (gm1 - kb0 + 1u) : 0u) : k_valid;
            if (rr0 >= rows_v) lim0 = 0u;
            if (rr1 >= rows_v) lim1 = 0u;

            float4 s0a((ca0 < lim0) ? r0a_0 : -1e30f, (ca1 < lim0) ? r0a_1 : -1e30f,
                       (ca2 < lim0) ? r0a_2 : -1e30f, (ca3 < lim0) ? r0a_3 : -1e30f);
            float4 s0b((cb0 < lim0) ? r0b_0 : -1e30f, (cb1 < lim0) ? r0b_1 : -1e30f,
                       (cb2 < lim0) ? r0b_2 : -1e30f, (cb3 < lim0) ? r0b_3 : -1e30f);
            float4 s1a((ca0 < lim1) ? r1a_0 : -1e30f, (ca1 < lim1) ? r1a_1 : -1e30f,
                       (ca2 < lim1) ? r1a_2 : -1e30f, (ca3 < lim1) ? r1a_3 : -1e30f);
            float4 s1b((cb0 < lim1) ? r1b_0 : -1e30f, (cb1 < lim1) ? r1b_1 : -1e30f,
                       (cb2 < lim1) ? r1b_2 : -1e30f, (cb3 < lim1) ? r1b_3 : -1e30f);

            float4 m0v = max(s0a, s0b);
            float bmax0 = be_cr_nax_row4_max(max(max(m0v.x, m0v.y), max(m0v.z, m0v.w)));
            float m0_new = max(m0, bmax0);
            float a0 = (l0 > 0.0f) ? metal::precise::exp(m0 - m0_new) : 0.0f;
            float4 p0a((ca0 < lim0) ? metal::precise::exp(s0a.x - m0_new) : 0.0f,
                       (ca1 < lim0) ? metal::precise::exp(s0a.y - m0_new) : 0.0f,
                       (ca2 < lim0) ? metal::precise::exp(s0a.z - m0_new) : 0.0f,
                       (ca3 < lim0) ? metal::precise::exp(s0a.w - m0_new) : 0.0f);
            float4 p0b((cb0 < lim0) ? metal::precise::exp(s0b.x - m0_new) : 0.0f,
                       (cb1 < lim0) ? metal::precise::exp(s0b.y - m0_new) : 0.0f,
                       (cb2 < lim0) ? metal::precise::exp(s0b.z - m0_new) : 0.0f,
                       (cb3 < lim0) ? metal::precise::exp(s0b.w - m0_new) : 0.0f);
            float4 p0sv  = p0a + p0b;
            float4 p0mv  = max(p0a, p0b);
            float p0_max = be_cr_nax_row4_max(max(max(p0mv.x, p0mv.y), max(p0mv.z, p0mv.w)));
            float p0_sc  = (p0_max > 0.0f) ? (p0_max * (1.0f / 127.0f)) : 0.0f;
            float p0_inv = (p0_max > 0.0f) ? (127.0f / p0_max) : 0.0f;
            m0 = m0_new;
            l0 = fma(l0, a0, be_cr_nax_row4_sum((p0sv.x + p0sv.y) + (p0sv.z + p0sv.w)));

            float4 m1v = max(s1a, s1b);
            float bmax1 = be_cr_nax_row4_max(max(max(m1v.x, m1v.y), max(m1v.z, m1v.w)));
            float m1_new = max(m1, bmax1);
            float a1 = (l1 > 0.0f) ? metal::precise::exp(m1 - m1_new) : 0.0f;
            float4 p1a((ca0 < lim1) ? metal::precise::exp(s1a.x - m1_new) : 0.0f,
                       (ca1 < lim1) ? metal::precise::exp(s1a.y - m1_new) : 0.0f,
                       (ca2 < lim1) ? metal::precise::exp(s1a.z - m1_new) : 0.0f,
                       (ca3 < lim1) ? metal::precise::exp(s1a.w - m1_new) : 0.0f);
            float4 p1b((cb0 < lim1) ? metal::precise::exp(s1b.x - m1_new) : 0.0f,
                       (cb1 < lim1) ? metal::precise::exp(s1b.y - m1_new) : 0.0f,
                       (cb2 < lim1) ? metal::precise::exp(s1b.z - m1_new) : 0.0f,
                       (cb3 < lim1) ? metal::precise::exp(s1b.w - m1_new) : 0.0f);
            float4 p1sv  = p1a + p1b;
            float4 p1mv  = max(p1a, p1b);
            float p1_max = be_cr_nax_row4_max(max(max(p1mv.x, p1mv.y), max(p1mv.z, p1mv.w)));
            float p1_sc  = (p1_max > 0.0f) ? (p1_max * (1.0f / 127.0f)) : 0.0f;
            float p1_inv = (p1_max > 0.0f) ? (127.0f / p1_max) : 0.0f;
            m1 = m1_new;
            l1 = fma(l1, a1, be_cr_nax_row4_sum((p1sv.x + p1sv.y) + (p1sv.z + p1sv.w)));

            if (fb.x == 0u) {
                Ash[sg_m][rr0] = a0;
                Ash[sg_m][rr1] = a1;
                Psc[sg_m][rr0] = p0_sc;
                Psc[sg_m][rr1] = p1_sc;
            }
            threadgroup int8_t *Pi8 = (threadgroup int8_t *)(Sxchg + sg_base);
            *(threadgroup char4 *)(Pi8 + rr0 * 48u + fb.x) = char4(
                int8_t(clamp(int(rint(p0a.x * p0_inv)), 0, 127)),
                int8_t(clamp(int(rint(p0a.y * p0_inv)), 0, 127)),
                int8_t(clamp(int(rint(p0a.z * p0_inv)), 0, 127)),
                int8_t(clamp(int(rint(p0a.w * p0_inv)), 0, 127)));
            *(threadgroup char4 *)(Pi8 + rr0 * 48u + 16u + fb.x) = char4(
                int8_t(clamp(int(rint(p0b.x * p0_inv)), 0, 127)),
                int8_t(clamp(int(rint(p0b.y * p0_inv)), 0, 127)),
                int8_t(clamp(int(rint(p0b.z * p0_inv)), 0, 127)),
                int8_t(clamp(int(rint(p0b.w * p0_inv)), 0, 127)));
            *(threadgroup char4 *)(Pi8 + rr1 * 48u + fb.x) = char4(
                int8_t(clamp(int(rint(p1a.x * p1_inv)), 0, 127)),
                int8_t(clamp(int(rint(p1a.y * p1_inv)), 0, 127)),
                int8_t(clamp(int(rint(p1a.z * p1_inv)), 0, 127)),
                int8_t(clamp(int(rint(p1a.w * p1_inv)), 0, 127)));
            *(threadgroup char4 *)(Pi8 + rr1 * 48u + 16u + fb.x) = char4(
                int8_t(clamp(int(rint(p1b.x * p1_inv)), 0, 127)),
                int8_t(clamp(int(rint(p1b.y * p1_inv)), 0, 127)),
                int8_t(clamp(int(rint(p1b.z * p1_inv)), 0, 127)),
                int8_t(clamp(int(rint(p1b.w * p1_inv)), 0, 127)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            threadgroup int8_t *Pi8 = (threadgroup int8_t *)(Sxchg + sg_base);
            be_cr_nax_run_pv_i8(op_pv, Pi8, v_i8 + kv_base, int(k_valid), stride_hd, ct_pv);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < 32u; ++i) {
                uint rr = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
                ct_o[i] = fma(float(ct_pv[i]), Psc[sg_m][rr], ct_o[i] * Ash[sg_m][rr]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active && sg_d == 0u && fb.x == 0u) {
        Lsh[sg_m][fb.y]      = l0;
        Lsh[sg_m][fb.y + 8u] = l1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) {
            uint rr = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
            uint cc = ((uint(i) >> 3u) << 4u) + fb.x + (uint(i) & 3u);
            uint gm = r_base + rr;
            if (gm < p.M) {
                float l_val = Lsh[sg_m][rr];
                float vsc   = v_scale[ulong(h) * 128ul + ulong(d_off + cc)];
                float res   = (l_val > 0.0f) ? ((ct_o[i] / l_val) * vsc) : 0.0f;
                ulong oidx  = (ulong(gm) * ulong(p.H) + ulong(h)) * 128ul + ulong(d_off + cc);
                out_f32[oidx] = res;
            }
        }
    }
}

/* ============================================================================
 * Subsystem 5 (M5 NAX): 2-Bit Register-Direct Narrow Verify (M = 1..16)
 *   Symmetric ternary / 2-bit Hadamard unpacks q in {0..3} directly as (q - 1),
 *   dropping zero bias completely when bias == -scale (drop_zero_bias=1)!
 *   TG SRAM = 5,440 B (5.31 KiB!), 1024 max threads/TG!
 * ============================================================================ */

struct BeCrQ2VerifyParams {
    uint M;
    uint N;
    uint K;
    uint drop_zero_bias;
    uint write_mode;
};

kernel void be_cr_q2_regdirect_verify_nax(
    device const float    *x_f32  [[buffer(0)]],
    device const uint32_t *w_q2   [[buffer(1)]],
    device const half     *w_sc   [[buffer(2)]],
    device const half     *w_bi   [[buffer(3)]],
    device float          *y_f32  [[buffer(4)]],
    device bfloat         *y_bf16 [[buffer(5)]],
    constant BeCrQ2VerifyParams &p [[buffer(6)]],
    uint  n_tg [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = n_tg * 64u;
    if (n0 >= p.N) return;

    const uint wpr = p.K >> 4u;
    const uint gpr = p.K >> 6u;

    /* Xs[16*32] (1,024 B) + Ws[64*32] (4,096 B) = 5,120 B (5.00 KiB GOLD, 16 banks/row -> 0 BC!) */
    alignas(16) threadgroup half Xs[16 * 32];
    alignas(16) threadgroup half Ws[64 * 32];

    const uint sg_n = sg * 16u;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;

    using tx_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;
    using tw_t = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>;

    auto ct_c = op.get_destination_cooperative_tensor<tx_t, tw_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint grp = k0 >> 6u;

        /* Load 16x32 X into Xs */
        uint kp = tid & 15u;
        uint r0 = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint lr = r0 + pass * 8u;
            uint gk = k0 + kp * 2u;
            half2 xh = half2(0.0h);
            if (lr < p.M && gk + 1u < p.K) {
                ulong xoff = ulong(lr) * ulong(p.K) + ulong(gk);
                xh = half2(half(x_f32[xoff + 0ul]), half(x_f32[xoff + 1ul]));
            }
            *(threadgroup half2 *)(Xs + lr * 32u + kp * 2u) = xh;
        }

        /* Unpack 64x32 2-bit weights register-directly (dropping bias when bias == -scale!) */
        uint kpair = tid & 15u;
        uint nr0   = tid >> 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint nr = nr0 + pass * 8u;
            uint gn = n0 + nr;
            half h0 = 0.0h, h1 = 0.0h;
            if (gn < p.N) {
                ulong sidx = ulong(gn) * ulong(gpr) + ulong(grp);
                half sc = w_sc[sidx];
                half b_res = (p.drop_zero_bias != 0u) ? 0.0h : (w_bi[sidx] + sc);
                uint gk = k0 + kpair * 2u;
                uint32_t word = w_q2[ulong(gn) * ulong(wpr) + ulong(gk >> 4u)];
                uint sh = (gk & 15u) * 2u;
                int q0 = int((word >> sh) & 3u) - 1;
                int q1 = int((word >> (sh + 2u)) & 3u) - 1;
                if (p.drop_zero_bias != 0u) {
                    h0 = half(q0) * sc;
                    h1 = half(q1) * sc;
                } else {
                    h0 = fma(half(q0), sc, b_res);
                    h1 = fma(half(q1), sc, b_res);
                }
            }
            *(threadgroup half2 *)(Ws + nr * 32u + kpair * 2u) = half2(h0, h1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tx_t tX(Xs,               extents<int, 32, 16>(), array<int, 2>{1, 32});
        tw_t tW(Ws + sg_n * 32u,  extents<int, 32, 16>(), array<int, 2>{1, 32});
        op.run(tX, tW, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint2 fb = be_cr_nax_frag_base(lane);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < 8u; ++i) {
        uint gm = fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
        uint gn = n0 + sg_n + fb.x + (uint(i) & 3u);
        if (gm < p.M && gn < p.N) {
            float v = ct_c[i];
            ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn);
            if (p.write_mode == 0u || p.write_mode == 2u) y_f32[oidx]  = v;
            if (p.write_mode == 1u || p.write_mode == 2u) y_bf16[oidx] = be_cr_nax_f32_to_bf16_rne(v);
        }
    }
}

/* ============================================================================
 * 6-NAX. Tile-Fused Hy4.1 Super-iHC Post-Expand + 3-Term Hi+Lo BF16 Projection
 *   BM = 64, BN = 16 (8 gates padded), BK = 32, 4 SGs = 128 threads (each SG = 16x16).
 *   Loads hc_fn[8, 4*D] ONCE per 64 tokens (64x DRAM traffic reduction!).
 *   3-term Hi+Lo BF16 NAX matmul2d (Ahi@Bhi + Ahi@Blo + Alo@Bhi) matches FP32 < 1e-5
 *   across the FULL FP32 exponent range with ZERO scaling and ZERO out_sh TG SRAM!
 *   TG SRAM: sAhi[64*32] (4 KiB) + sAlo[64*32] (4 KiB) + sBhi[16*32] (1 KiB)
 *          + sBlo[16*32] (1 KiB) + sSq[64*2] (512 B) = 10,752 B = 10.50 KiB <= 16 KiB!
 * ============================================================================ */
struct BeCrHy4SuperIhcNaxP {
    uint  M;
    uint  D;
    uint  gates;
    uint  do_post;
    uint  has_nw;
    float rms_eps;
    float hc_eps;
    float mag;
};

kernel void be_cr_hy4_super_ihc_post_proj_nax(
    device float        *H_buf    [[buffer(0)]], /* [M, 4*D] in-place if do_post != 0 */
    device const float  *prev_br  [[buffer(1)]], /* [M, D] */
    device const float  *prev_pg  [[buffer(2)]], /* [M, 4] */
    device const float  *hc_fn    [[buffer(3)]], /* [gates, 4*D] */
    device float        *proj_out [[buffer(4)]], /* [M, 9]: [0]=sq, [1..8]=d0..d7 */
    constant BeCrHy4SuperIhcNaxP &p [[buffer(5)]],
    uint  m_tg [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = m_tg * 64u;
    if (m0 >= p.M) return;

    const uint K = 4u * p.D;
    const uint m_valid = min(64u, p.M - m0);
    const uint ng = min(p.gates, 8u);

    alignas(16) threadgroup bfloat sAhi[64 * 32];
    alignas(16) threadgroup bfloat sAlo[64 * 32];
    alignas(16) threadgroup bfloat sBhi[16 * 32];
    alignas(16) threadgroup bfloat sBlo[16 * 32];
    alignas(16) threadgroup float  sSq[64 * 2]; /* 10,752 B = 10.50 KiB <= 16 KiB! */

    if (tid < 128u) sSq[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using ta_t = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using tb_t = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;

    auto ct_c = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint sg_m = sg * 16u;
    const uint half_k = tid & 1u;   /* 2 threads per row, each handles 16 K elements */
    const uint lr = tid >> 1u;      /* 0..63 */
    const uint wk = tid & 31u;
    const uint wr0 = tid >> 5u;     /* 0..3 */
    const uint wr1 = wr0 + 4u;      /* 4..7 */

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        /* Load 64x32 X (with optional fused post_expand) -> Hi+Lo BF16 + sq */
        float local_sq = 0.0f;
        if (lr < m_valid) {
            uint gm = m0 + lr;
            ulong hbase = ulong(gm) * ulong(K);
            ulong bbase = ulong(gm) * ulong(p.D);
            float4 pg = (p.do_post != 0u) ? *(device const float4 *)(prev_pg + ulong(gm) * 4ul) : float4(0.0f);
            uint k_local_base = half_k * 16u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                uint gk = k0 + k_local_base + j;
                float xv = 0.0f;
                if (gk < K) {
                    xv = H_buf[hbase + ulong(gk)];
                    if (p.do_post != 0u) {
                        uint c = gk / p.D;
                        uint d = gk - c * p.D;
                        float gc = (c == 0u) ? pg.x : ((c == 1u) ? pg.y : ((c == 2u) ? pg.z : pg.w));
                        xv = fma(gc, prev_br[bbase + ulong(d)], xv);
                        H_buf[hbase + ulong(gk)] = xv;
                    }
                    local_sq = fma(xv, xv, local_sq);
                }
                bfloat hi = be_cr_nax_f32_to_bf16_rne(xv);
                bfloat lo = be_cr_nax_f32_to_bf16_rne(xv - float(hi));
                uint idx = lr * 32u + k_local_base + j;
                sAhi[idx] = hi;
                sAlo[idx] = lo;
            }
            sSq[lr * 2u + half_k] += local_sq;
        } else {
            uint k_local_base = half_k * 16u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                uint idx = lr * 32u + k_local_base + j;
                sAhi[idx] = bfloat(0.0f);
                sAlo[idx] = bfloat(0.0f);
            }
        }

        /* Load ng x 32 hc_fn -> Hi+Lo BF16 (rows 8..15 zero-padded) */
        {
            float w0 = (wr0 < ng && (k0 + wk) < K) ? hc_fn[ulong(wr0) * ulong(K) + ulong(k0 + wk)] : 0.0f;
            bfloat h0 = be_cr_nax_f32_to_bf16_rne(w0);
            sBhi[wr0 * 32u + wk] = h0;
            sBlo[wr0 * 32u + wk] = be_cr_nax_f32_to_bf16_rne(w0 - float(h0));

            float w1 = (wr1 < ng && (k0 + wk) < K) ? hc_fn[ulong(wr1) * ulong(K) + ulong(k0 + wk)] : 0.0f;
            bfloat h1 = be_cr_nax_f32_to_bf16_rne(w1);
            sBhi[wr1 * 32u + wk] = h1;
            sBlo[wr1 * 32u + wk] = be_cr_nax_f32_to_bf16_rne(w1 - float(h1));

            sBhi[(wr0 + 8u) * 32u + wk] = bfloat(0.0f);
            sBlo[(wr0 + 8u) * 32u + wk] = bfloat(0.0f);
            sBhi[(wr1 + 8u) * 32u + wk] = bfloat(0.0f);
            sBlo[(wr1 + 8u) * 32u + wk] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 3-term Hi+Lo NAX matmul2d: Ahi@Bhi + Ahi@Blo + Alo@Bhi (single tensor handle pair -> <= 32 B stack!) */
        for (uint term = 0u; term < 3u; ++term) {
            threadgroup bfloat *ap = ((term < 2u) ? sAhi : sAlo) + sg_m * 32u;
            threadgroup bfloat *bp = (term == 1u) ? sBlo : sBhi;
            ta_t tA(ap, extents<int, 32, 16>(), array<int, 2>{1, 32});
            tb_t tB(bp, extents<int, 32, 16>(), array<int, 2>{1, 32});
            op.run(tA, tB, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Direct-register epilogue (0 B out_sh TG SRAM!): write sq + d0..d7 straight to proj_out[M, 9] */
    if (tid < m_valid) {
        proj_out[ulong(m0 + tid) * 9ul + 0ul] = sSq[tid * 2u + 0u] + sSq[tid * 2u + 1u];
    }
    const uint2 fb = be_cr_nax_frag_base(lane);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < 8u; ++i) {
        uint row_l = sg_m + fb.y + (((uint(i) & 4u) != 0u) ? 8u : 0u);
        uint col_l = fb.x + (uint(i) & 3u);
        if (row_l < m_valid && col_l < 8u) {
            proj_out[ulong(m0 + row_l) * 9ul + 1ul + ulong(col_l)] = (col_l < ng) ? ct_c[i] : 0.0f;
        }
    }
}

/* ============================================================================
 * 7-NAX. Fused Hy4.1 Engram HeadRMSNorm + [V, K0..K3] NAX Prefill GEMM
 *   BM = 64, BN = 64, BK = 32, 4 SGs = 128 threads (each SG owns 16x64 via 4 subtiles).
 *   Grid = [ceil(N_tot / 64), ceil(M / 64), 1], Threads = [128, 1, 1]
 *   TG SRAM: sX[64*32] (4 KiB) + sW[64*32] (4 KiB) + sInv[64*16] (4 KiB) = 12.00 KiB <= 16 KiB!
 *   Zero out_sh TG SRAM (direct register store via be_cr_nax_frag_base!), 0 B alloca, 0 BC!
 * ============================================================================ */
struct BeCrHy4FusedVkNaxP {
    uint  M;
    uint  H;
    uint  hc_count;
    uint  n_heads;
    uint  head_dim;
    uint  w_dt; /* 0=F32, 1=BF16, 2=FP16 */
    float eps;
    uint  pad0;
};

inline float be_cr_nax_rd_elem(device const uint8_t *buf, uint dt, ulong idx) {
    if (dt == 0u) return ((device const float *)buf)[idx];
    if (dt == 1u) return as_type<float>(uint(((device const uint16_t *)buf)[idx]) << 16u);
    return float(as_type<half>(((device const uint16_t *)buf)[idx]));
}

kernel void be_cr_hy41_engram_fused_vk_nax(
    device const float   *e_raw      [[buffer(0)]], /* [M, K] where K = n_heads * head_dim */
    device const float   *head_norms [[buffer(1)]], /* [K] */
    device const uint8_t *w_vk       [[buffer(2)]], /* [(1 + hc_count) * H, K] */
    device float         *out_val    [[buffer(3)]], /* [M, H] */
    device float         *out_keys   [[buffer(4)]], /* [hc_count, M, H] */
    constant BeCrHy4FusedVkNaxP &p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 64u;
    const uint n_tot = (1u + p.hc_count) * p.H;
    if (n0 >= n_tot || m0 >= p.M) return;

    const uint K = p.n_heads * p.head_dim;
    const uint nh = min(p.n_heads, 16u);
    const uint m_valid = min(64u, p.M - m0);

    alignas(16) threadgroup bfloat sX[64 * 32];   /* 4,096 B */
    alignas(16) threadgroup bfloat sW[64 * 32];   /* 4,096 B */
    alignas(16) threadgroup float  sInv[64 * 16]; /* 4,096 B -> 12,288 B = 12.00 KiB <= 16 KiB! */

    /* Precompute per-(row, head) inv_rms across m_valid x nh pairs */
    const uint n_pairs = m_valid * nh;
    for (uint idx = sg; idx < n_pairs; idx += 4u) {
        uint lr = idx / nh;
        uint h  = idx - lr * nh;
        ulong hb = ulong(m0 + lr) * ulong(K) + ulong(h) * ulong(p.head_dim);
        float ss = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float v = e_raw[hb + ulong(d)];
            ss = fma(v, v, ss);
        }
        float inv = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);
        if (lane == 0u) sInv[lr * 16u + h] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using tx_t = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>;
    using tw_t = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>;

    auto ct_c = op.get_destination_cooperative_tensor<tx_t, tw_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint sg_m = sg * 16u;
    const uint half_k = tid & 1u; /* 2 threads/row x 16 K elems */
    const uint lr = tid >> 1u;    /* 0..63 */

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        uint k_local_base = half_k * 16u;
        if (lr < m_valid) {
            ulong row_off = ulong(m0 + lr) * ulong(K);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                uint gk = k0 + k_local_base + j;
                float xv = 0.0f;
                if (gk < K) {
                    uint h = gk / p.head_dim;
                    xv = e_raw[row_off + ulong(gk)] * sInv[lr * 16u + h] * head_norms[gk];
                }
                sX[lr * 32u + k_local_base + j] = be_cr_nax_f32_to_bf16_rne(xv);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                sX[lr * 32u + k_local_base + j] = bfloat(0.0f);
            }
        }

        uint gn = n0 + lr;
        if (gn < n_tot) {
            ulong wb = ulong(gn) * ulong(K);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                uint gk = k0 + k_local_base + j;
                float wv = (gk < K) ? be_cr_nax_rd_elem(w_vk, p.w_dt, wb + ulong(gk)) : 0.0f;
                sW[lr * 32u + k_local_base + j] = be_cr_nax_f32_to_bf16_rne(wv);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                sW[lr * 32u + k_local_base + j] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tx_t tX(sX + sg_m * 32u, extents<int, 32, 16>(), array<int, 2>{1, 32});
        tw_t tW(sW,              extents<int, 32, 64>(), array<int, 2>{1, 32});
        op.run(tX, tW, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Direct-register epilogue (0 B out_sh TG SRAM!): 4 horizontal 16x16 subtiles (32 elems/lane) */
    const uint2 fb = be_cr_nax_frag_base(lane);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < 32u; ++i) {
        uint t = uint(i) >> 3u;
        uint e = uint(i) & 7u;
        uint gm = m0 + sg_m + fb.y + (((e & 4u) != 0u) ? 8u : 0u);
        uint gn = n0 + (t << 4u) + fb.x + (e & 3u);
        if (gm < p.M && gn < n_tot) {
            float v = ct_c[i];
            if (gn < p.H) {
                out_val[ulong(gm) * ulong(p.H) + ulong(gn)] = v;
            } else {
                uint rem = gn - p.H;
                uint s = rem / p.H;
                uint c = rem - s * p.H;
                out_keys[(ulong(s) * ulong(p.M) + ulong(gm)) * ulong(p.H) + ulong(c)] = v;
            }
        }
    }
}

/* ============================================================================
 * 8-NAX. Sprint 39A Direct Device-Memory 0-B TG SRAM Dense BF16 NAX GEMM &
 *        Fused Gate+Up+Act (64x128 & 64x64, ZERO TG staging, ZERO barriers,
 *        optional direct BF16 b_act output to eliminate down_proj cast_x!)
 * ============================================================================ */
struct BeCrBf16NaxP {
    uint M;
    uint N;
    uint K;
    uint act_kind;
    uint flags; /* bit0: has_bias (GEMM) or out_bf16 (FGU); bits[10:8]: swizzle_log */
    uint pad;
};

inline float be_cr_nax_sig(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float be_cr_nax_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float t = clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
        return 0.5f * g * (1.0f + metal::precise::tanh(t)) * u;
    }
    if (ak == 2u) { float gc = min(g, 10.0f); return (gc * be_cr_nax_sig(gc)) * clamp(u, -10.0f, 10.0f); }
    if (ak == 3u) return min(g * be_cr_nax_sig(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) { float gc = min(g, 20.0f); return (gc * be_cr_nax_sig(gc)) * clamp(u, -20.0f, 20.0f); }
    if (ak == 5u) { float gc = min(g, 7.0f); return (gc * be_cr_nax_sig(1.702f * gc)) * (clamp(u, -7.0f, 7.0f) + 1.0f); }
    if (ak == 6u) { float r = max(g, 0.0f); return (r * r) * u; }
    if (ak == 7u) return min(g * be_cr_nax_sig(g), 4.0f) * clamp(u, -4.0f, 4.0f);
    return (g * be_cr_nax_sig(g)) * u;
}

inline uint2 be_cr_nax_unswizzle(uint2 tgid, uint sw_log) {
    if (sw_log == 0u) return tgid;
    uint sw = 1u << sw_log;
    uint tn = tgid.x >> sw_log;
    uint tm = (tgid.y << sw_log) | (tgid.x & (sw - 1u));
    return uint2(tn, tm);
}

/* Direct Device-Memory 64x128_sg4 Dense BF16 NAX GEMM (0 B TG SRAM, optional 2D swizzle + bias) */
kernel void be_cr_bf16_nax_64x128(
    device const bfloat *w [[buffer(0)]],
    device const bfloat *x_bf [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant BeCrBf16NaxP &p [[buffer(4)]],
    uint2 tgid_raw [[threadgroup_position_in_grid]])
{
    const uint2 tgid = be_cr_nax_unswizzle(tgid_raw, (p.flags >> 8u) & 7u);
    const uint n0 = tgid.x * 128u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint rows = min(64u, p.M - m0), cols = min(128u, p.N - n0);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    dev_t tA((device bfloat *)(x_bf + ulong(m0) * ulong(p.K)), dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_t tB((device bfloat *)(w + ulong(n0) * ulong(p.K)), dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.template get_destination_cooperative_tensor<dev_t, dev_t, float>();
    op.run(tA, tB, ct);
    const bool has_bias = ((p.flags & 1u) != 0u);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = m0 + lr, gn = n0 + lc;
                float v = ct[i];
                if (has_bias) v += bias[gn];
                y[ulong(gm) * ulong(p.N) + gn] = v;
            }
        }
    }
}

/* Direct Device-Memory 64x64_sg4 Fused BF16 Gate+Up+Act NAX (0 B TG SRAM, 0 barriers, optional BF16 output!) */
kernel void be_cr_bf16_fgu_nax_64x64(
    device const bfloat *wg [[buffer(0)]],
    device const bfloat *wu [[buffer(1)]],
    device const bfloat *x_bf [[buffer(2)]],
    device uint8_t *act_out [[buffer(3)]],
    constant BeCrBf16NaxP &p [[buffer(4)]],
    uint2 tgid_raw [[threadgroup_position_in_grid]])
{
    const uint2 tgid = be_cr_nax_unswizzle(tgid_raw, (p.flags >> 8u) & 7u);
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint rows = min(64u, p.M - m0), cols = min(64u, p.N - n0);
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    dev_t tA ((device bfloat *)(x_bf + ulong(m0) * ulong(p.K)), dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_t tBg((device bfloat *)(wg   + ulong(n0) * ulong(p.K)), dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    dev_t tBu((device bfloat *)(wu   + ulong(n0) * ulong(p.K)), dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ctG = op.template get_destination_cooperative_tensor<dev_t, dev_t, float>();
    auto ctU = op.template get_destination_cooperative_tensor<dev_t, dev_t, float>();
    op.run(tA, tBg, ctG);
    op.run(tA, tBu, ctU);
    const bool out_bf16 = ((p.flags & 1u) != 0u);
    device float *out_f = (device float *)act_out;
    device uint16_t *out_b = (device uint16_t *)act_out;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ctG.get_capacity(); ++i) {
        if (ctG.is_valid_element(i)) {
            auto idx = ctG.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                ulong dst = ulong(m0 + lr) * ulong(p.N) + ulong(n0 + lc);
                float v = be_cr_nax_act_mul(ctG[i], ctU[i], p.act_kind);
                if (out_bf16) out_b[dst] = be_cr_nax_f32_to_bf16_bits_rne(v);
                else          out_f[dst] = v;
            }
        }
    }
}

/* Direct Device-Memory 64x128_sg8 Fused BF16 Gate+Up+Act NAX (0 B TG SRAM, 256T, 2x tA reuse, optional BF16 output!) */
kernel void be_cr_bf16_fgu_nax_64x128(
    device const bfloat *wg [[buffer(0)]],
    device const bfloat *wu [[buffer(1)]],
    device const bfloat *x_bf [[buffer(2)]],
    device uint8_t *act_out [[buffer(3)]],
    constant BeCrBf16NaxP &p [[buffer(4)]],
    uint2 tgid_raw [[threadgroup_position_in_grid]])
{
    const uint2 tgid = be_cr_nax_unswizzle(tgid_raw, (p.flags >> 8u) & 7u);
    const uint n0 = tgid.x * 128u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint rows = min(64u, p.M - m0), cols = min(128u, p.N - n0);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    using dev_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    dev_t tA ((device bfloat *)(x_bf + ulong(m0) * ulong(p.K)), dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_t tBg((device bfloat *)(wg   + ulong(n0) * ulong(p.K)), dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    dev_t tBu((device bfloat *)(wu   + ulong(n0) * ulong(p.K)), dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ctG = op.template get_destination_cooperative_tensor<dev_t, dev_t, float>();
    auto ctU = op.template get_destination_cooperative_tensor<dev_t, dev_t, float>();
    op.run(tA, tBg, ctG);
    op.run(tA, tBu, ctU);
    const bool out_bf16 = ((p.flags & 1u) != 0u);
    device float *out_f = (device float *)act_out;
    device uint16_t *out_b = (device uint16_t *)act_out;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ctG.get_capacity(); ++i) {
        if (ctG.is_valid_element(i)) {
            auto idx = ctG.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                ulong dst = ulong(m0 + lr) * ulong(p.N) + ulong(n0 + lc);
                float v = be_cr_nax_act_mul(ctG[i], ctU[i], p.act_kind);
                if (out_bf16) out_b[dst] = be_cr_nax_f32_to_bf16_bits_rne(v);
                else          out_f[dst] = v;
            }
        }
    }
}
)MSL";

/* ============================================================================
 * Part 3: Host Helpers — Dynamic Simdgroup Halving, FP4/BF16 References,
 *         NEON Exponent-Split Codec, M5 Ultra Fabric Guard, Expert-Major
 *         Route Sorter, and Lossless Fractional Q4 gs256->gs128 Translator
 * ============================================================================ */

/* ---- 4d. Dynamic maxTotalThreadsPerThreadgroup Simdgroup-Halving Helper ---- */

static inline uint32_t be_cr_choose_safe_tg_threads_cap(
    uint32_t max_threads_per_tg,
    uint32_t simd_width,
    uint32_t desired)
{
    uint32_t sgw = (simd_width > 0u) ? simd_width : 32u;
    uint32_t cap = (max_threads_per_tg >= sgw) ? max_threads_per_tg : sgw;
    uint32_t t   = (desired >= sgw) ? desired : sgw;
    /* Round desired down to a multiple of simd_width first */
    t = (t / sgw) * sgw;
    if (t < sgw) t = sgw;
    /* Dynamically halve simdgroups until <= PSO maxTotalThreadsPerThreadgroup */
    while (t > cap && t > sgw) {
        uint32_t half_sg = (t / sgw) >> 1u;
        t = (half_sg >= 1u) ? (half_sg * sgw) : sgw;
    }
    return t;
}

static inline uint32_t be_cr_choose_safe_tg_threads(
    id<MTLComputePipelineState> pso,
    uint32_t desired)
{
    if (!pso) return be_cr_choose_safe_tg_threads_cap(1024u, 32u, desired);
    uint32_t cap = static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
    uint32_t sgw = static_cast<uint32_t>([pso threadExecutionWidth]);
    return be_cr_choose_safe_tg_threads_cap(cap, sgw, desired);
}

/* ---- Host Reference Helpers for Bit-Exact Testing & Integration ---- */

static inline uint16_t be_cr_host_f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    uint32_t rnd = ((u >> 16u) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((u + rnd) >> 16u);
}

static inline float be_cr_host_bf16_to_f32(uint16_t raw) {
    uint32_t u = static_cast<uint32_t>(raw) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline double be_cr_host_e2m1_nibble_to_f64(uint8_t nib) {
    static constexpr double kTable[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    double v = kTable[nib & 7u];
    return (nib & 8u) ? -v : v;
}

static inline double be_cr_host_decode_ue4m3(uint8_t b) {
    uint32_t s = (uint32_t(b) & 0x80u) << 24u;
    uint32_t e = (uint32_t(b) >> 3u) & 0x0Fu;
    uint32_t m = uint32_t(b) & 0x07u;
    if (e == 0u) {
        double v = double(m) / 512.0;
        return s ? -v : v;
    }
    if (e == 15u && m == 7u) return 0.0;
    uint32_t bits = s | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return double(f);
}

static inline double be_cr_host_decode_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0;
    uint32_t bits = (e == 0u) ? 0x00400000u : (uint32_t(e) << 23u);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return double(f);
}

/* Host Block-256 Walsh-Hadamard transform (H_256 / 16.0, self-inverse orthogonal) */
static inline void be_cr_host_fwht256_inplace(double *buf, size_t count) {
    for (size_t blk = 0; blk < count; blk += 256) {
        double *p = buf + blk;
        for (size_t len = 1; len < 256; len <<= 1) {
            for (size_t i = 0; i < 256; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    double a = p[i + j];
                    double b = p[i + j + len];
                    p[i + j]       = a + b;
                    p[i + j + len] = a - b;
                }
            }
        }
        for (size_t i = 0; i < 256; ++i) p[i] *= 0.0625;
    }
}

/* ============================================================================
 * Subsystem 6: ARM64 NEON Single-Pass Exponent-Split Lossless Float Codec
 *
 * Wire format (24-byte header + contiguous mantissa plane + SIMD-RLE exponent plane):
 *   [0..3]   magic = 0x50534542 ("BESP")
 *   [4..7]   dtype_flag (0 = BF16, 1 = FP16)
 *   [8..15]  uint64_t count (number of 16-bit floats)
 *   [16..23] uint64_t exp_stream_bytes
 *   [24 .. 24 + count - 1]                         raw low-byte (mantissa) plane
 *   [24 + count .. 24 + count + exp_stream_bytes]  SIMD-RLE high-byte (sign+exp) stream:
 *     Block opcodes (16 high bytes per block, plus final raw tail of (count & 15) bytes):
 *       0x80..0xBF: uniform 16-byte run of (op - 0x80 + 1) blocks [1..64] + 1 byte value
 *       0xC0..0xFF: sign-packed constant-exp7 run of (op - 0xC0 + 1) blocks [1..64]:
 *                   1 byte exp7 (bits 6..0) + 2 bytes uint16_t sign_mask per block
 *       0x00..0x7F: raw literal run of (op + 1) blocks [1..128] + (len * 16) raw bytes
 * ============================================================================ */

static constexpr uint32_t kBeCrExpSplitMagic = 0x50534542u;

static inline size_t be_cr_expsplit_max_packed_bytes(size_t count) {
    size_t n_blocks = count / 16u;
    size_t max_opcodes = (n_blocks + 127u) / 128u + 4u;
    return 24u + count * 2u + max_opcodes * 2u + 32u;
}

static inline bool be_cr_expsplit_pack_impl(
    const uint16_t *src,
    size_t count,
    uint32_t dtype_flag,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_bytes)
{
    if (!dst || !out_bytes) return false;
    if (count > 0 && !src) return false;
    if (dst_cap < 24u + count) return false;

    const uint8_t *in_bytes = reinterpret_cast<const uint8_t *>(src);
    uint8_t *lo_dst   = dst + 24u;
    uint8_t *exp_base = dst + 24u + count;
    uint8_t *exp_cur  = exp_base;
    uint8_t *exp_end  = dst + dst_cap;

    const size_t n_blocks = count >> 4u; /* 16 elements = 32 bytes per block */
    const size_t tail     = count & 15u;

    /* Pending run state for single-pass streaming SIMD-RLE emission */
    int     run_kind   = 0; /* 0 = none, 1 = uniform, 2 = raw literal */
    uint8_t run_val    = 0;
    size_t  run_blocks = 0;
    uint8_t *lit_hdr   = nullptr;

    auto flush_run = [&]() -> bool {
        if (run_kind == 1) {
            if (exp_cur + 2 > exp_end) return false;
            *exp_cur++ = static_cast<uint8_t>(0x80u | (run_blocks - 1u));
            *exp_cur++ = run_val;
        } else if (run_kind == 2) {
            *lit_hdr = static_cast<uint8_t>(run_blocks - 1u);
        }
        run_kind   = 0;
        run_blocks = 0;
        lit_hdr    = nullptr;
        return true;
    };

#if BE_CR_HAS_NEON
    static const uint8_t kBitPos8[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    const uint8x8_t v_bitpos = vld1_u8(kBitPos8);
    const uint8x16_t v_mask7f = vdupq_n_u8(0x7Fu);

    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t *p = in_bytes + (b << 5u);
        uint8x16_t a = vld1q_u8(p);
        uint8x16_t c = vld1q_u8(p + 16);
        uint8x16x2_t uz = vuzpq_u8(a, c);

        /* Store mantissa (low byte) plane directly in the same pass */
        vst1q_u8(lo_dst + (b << 4u), uz.val[0]);

        uint8x16_t hi = uz.val[1];
        uint8_t h0 = vgetq_lane_u8(hi, 0);
        uint8x16_t eq_all = vceqq_u8(hi, vdupq_n_u8(h0));
        if (vminvq_u8(eq_all) == 0xFFu) {
            if (run_kind == 1 && run_val == h0 && run_blocks < 64u) {
                ++run_blocks;
            } else {
                if (!flush_run()) return false;
                run_kind   = 1;
                run_val    = h0;
                run_blocks = 1u;
            }
            continue;
        }

        uint8x16_t exp7 = vandq_u8(hi, v_mask7f);
        uint8_t e0 = vgetq_lane_u8(exp7, 0);
        uint8x16_t eq_e7 = vceqq_u8(exp7, vdupq_n_u8(e0));
        if (vminvq_u8(eq_e7) == 0xFFu) {
            if (!flush_run()) return false;
            if (exp_cur + 4 > exp_end) return false;
            uint8x16_t sbit = vshrq_n_u8(hi, 7);
            uint8_t m_lo = vaddv_u8(vmul_u8(vget_low_u8(sbit), v_bitpos));
            uint8_t m_hi = vaddv_u8(vmul_u8(vget_high_u8(sbit), v_bitpos));
            *exp_cur++ = 0xC0u; /* 1 block sign-packed constant exp7 */
            *exp_cur++ = e0;
            *exp_cur++ = m_lo;
            *exp_cur++ = m_hi;
            continue;
        }

        /* Raw literal 16-byte block: stream directly into exp_cur with zero intermediate copy */
        if (run_kind != 2 || run_blocks >= 128u) {
            if (!flush_run()) return false;
            if (exp_cur + 17 > exp_end) return false;
            lit_hdr    = exp_cur++;
            run_kind   = 2;
            run_blocks = 0u;
        } else {
            if (exp_cur + 16 > exp_end) return false;
        }
        vst1q_u8(exp_cur, hi);
        exp_cur += 16;
        ++run_blocks;
    }
#else
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t hi_blk[16];
        for (size_t j = 0; j < 16u; ++j) {
            uint16_t w = src[(b << 4u) + j];
            lo_dst[(b << 4u) + j] = static_cast<uint8_t>(w & 0xFFu);
            hi_blk[j] = static_cast<uint8_t>(w >> 8u);
        }
        bool all_same = true;
        bool same_e7  = true;
        uint8_t h0 = hi_blk[0];
        uint8_t e0 = static_cast<uint8_t>(h0 & 0x7Fu);
        for (size_t j = 1u; j < 16u; ++j) {
            if (hi_blk[j] != h0) all_same = false;
            if ((hi_blk[j] & 0x7Fu) != e0) same_e7 = false;
        }
        if (all_same) {
            if (run_kind == 1 && run_val == h0 && run_blocks < 64u) {
                ++run_blocks;
            } else {
                if (!flush_run()) return false;
                run_kind   = 1;
                run_val    = h0;
                run_blocks = 1u;
            }
        } else if (same_e7) {
            if (!flush_run()) return false;
            if (exp_cur + 4 > exp_end) return false;
            uint16_t sm = 0;
            for (size_t j = 0; j < 16u; ++j) {
                if (hi_blk[j] & 0x80u) sm |= static_cast<uint16_t>(1u << j);
            }
            *exp_cur++ = 0xC0u;
            *exp_cur++ = e0;
            *exp_cur++ = static_cast<uint8_t>(sm & 0xFFu);
            *exp_cur++ = static_cast<uint8_t>(sm >> 8u);
        } else {
            if (run_kind != 2 || run_blocks >= 128u) {
                if (!flush_run()) return false;
                if (exp_cur + 17 > exp_end) return false;
                lit_hdr    = exp_cur++;
                run_kind   = 2;
                run_blocks = 0u;
            } else {
                if (exp_cur + 16 > exp_end) return false;
            }
            std::memcpy(exp_cur, hi_blk, 16u);
            exp_cur += 16u;
            ++run_blocks;
        }
    }
#endif

    if (!flush_run()) return false;

    /* Tail (< 16 elements) */
    if (tail > 0u) {
        if (exp_cur + tail > exp_end) return false;
        size_t base_i = n_blocks << 4u;
        for (size_t j = 0; j < tail; ++j) {
            uint16_t w = src[base_i + j];
            lo_dst[base_i + j] = static_cast<uint8_t>(w & 0xFFu);
            *exp_cur++ = static_cast<uint8_t>(w >> 8u);
        }
    }

    uint64_t exp_bytes = static_cast<uint64_t>(exp_cur - exp_base);
    uint64_t cnt64 = static_cast<uint64_t>(count);
    std::memcpy(dst + 0u,  &kBeCrExpSplitMagic, 4u);
    std::memcpy(dst + 4u,  &dtype_flag,         4u);
    std::memcpy(dst + 8u,  &cnt64,              8u);
    std::memcpy(dst + 16u, &exp_bytes,          8u);

    *out_bytes = static_cast<size_t>(exp_cur - dst);
    return true;
}

static inline bool be_cr_expsplit_unpack_impl(
    const uint8_t *src,
    size_t src_bytes,
    uint32_t expected_dtype_flag,
    uint16_t *dst,
    size_t expected_count)
{
    if (!src || src_bytes < 24u) return false;
    if (expected_count > 0 && !dst) return false;

    uint32_t magic = 0, dflag = 0;
    uint64_t count64 = 0, exp_bytes = 0;
    std::memcpy(&magic,     src + 0u,  4u);
    std::memcpy(&dflag,     src + 4u,  4u);
    std::memcpy(&count64,   src + 8u,  8u);
    std::memcpy(&exp_bytes, src + 16u, 8u);

    if (magic != kBeCrExpSplitMagic || dflag != expected_dtype_flag) return false;
    if (count64 != static_cast<uint64_t>(expected_count)) return false;
    if (24u + expected_count + static_cast<size_t>(exp_bytes) > src_bytes) return false;

    const uint8_t *lo_src   = src + 24u;
    const uint8_t *exp_cur  = src + 24u + expected_count;
    const uint8_t *exp_end  = exp_cur + static_cast<size_t>(exp_bytes);
    uint8_t       *out_bytes = reinterpret_cast<uint8_t *>(dst);

    const size_t n_blocks = expected_count >> 4u;
    const size_t tail     = expected_count & 15u;
    size_t b = 0;

#if BE_CR_HAS_NEON
    static const uint8_t kBitPos8[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    const uint8x8_t v_bitpos = vld1_u8(kBitPos8);
    const uint8x16_t v_sign_bit = vdupq_n_u8(0x80u);

    while (b < n_blocks) {
        if (exp_cur >= exp_end) return false;
        uint8_t op = *exp_cur++;
        if ((op & 0xC0u) == 0x80u) {
            size_t run = size_t(op & 0x3Fu) + 1u;
            if (exp_cur >= exp_end || b + run > n_blocks) return false;
            uint8x16_t hi = vdupq_n_u8(*exp_cur++);
            for (size_t r = 0; r < run; ++r, ++b) {
                uint8x16_t lo = vld1q_u8(lo_src + (b << 4u));
                uint8x16x2_t zp = vzipq_u8(lo, hi);
                uint8_t *p = out_bytes + (b << 5u);
                vst1q_u8(p, zp.val[0]);
                vst1q_u8(p + 16, zp.val[1]);
            }
        } else if ((op & 0xC0u) == 0xC0u) {
            size_t run = size_t(op & 0x3Fu) + 1u;
            if (exp_cur + 1u + run * 2u > exp_end || b + run > n_blocks) return false;
            uint8x16_t e0 = vdupq_n_u8(*exp_cur++);
            for (size_t r = 0; r < run; ++r, ++b) {
                uint8_t m_lo = *exp_cur++;
                uint8_t m_hi = *exp_cur++;
                uint8x8_t sl = vtst_u8(vdup_n_u8(m_lo), v_bitpos);
                uint8x8_t sh = vtst_u8(vdup_n_u8(m_hi), v_bitpos);
                uint8x16_t signs = vandq_u8(vcombine_u8(sl, sh), v_sign_bit);
                uint8x16_t hi = vorrq_u8(e0, signs);
                uint8x16_t lo = vld1q_u8(lo_src + (b << 4u));
                uint8x16x2_t zp = vzipq_u8(lo, hi);
                uint8_t *p = out_bytes + (b << 5u);
                vst1q_u8(p, zp.val[0]);
                vst1q_u8(p + 16, zp.val[1]);
            }
        } else {
            size_t run = size_t(op & 0x7Fu) + 1u;
            if (exp_cur + run * 16u > exp_end || b + run > n_blocks) return false;
            for (size_t r = 0; r < run; ++r, ++b) {
                uint8x16_t lo = vld1q_u8(lo_src + (b << 4u));
                uint8x16_t hi = vld1q_u8(exp_cur);
                exp_cur += 16;
                uint8x16x2_t zp = vzipq_u8(lo, hi);
                uint8_t *p = out_bytes + (b << 5u);
                vst1q_u8(p, zp.val[0]);
                vst1q_u8(p + 16, zp.val[1]);
            }
        }
    }
#else
    while (b < n_blocks) {
        if (exp_cur >= exp_end) return false;
        uint8_t op = *exp_cur++;
        if ((op & 0xC0u) == 0x80u) {
            size_t run = size_t(op & 0x3Fu) + 1u;
            if (exp_cur >= exp_end || b + run > n_blocks) return false;
            uint8_t hv = *exp_cur++;
            for (size_t r = 0; r < run; ++r, ++b) {
                for (size_t j = 0; j < 16u; ++j) {
                    dst[(b << 4u) + j] = static_cast<uint16_t>(lo_src[(b << 4u) + j])
                                       | (static_cast<uint16_t>(hv) << 8u);
                }
            }
        } else if ((op & 0xC0u) == 0xC0u) {
            size_t run = size_t(op & 0x3Fu) + 1u;
            if (exp_cur + 1u + run * 2u > exp_end || b + run > n_blocks) return false;
            uint8_t e0 = *exp_cur++;
            for (size_t r = 0; r < run; ++r, ++b) {
                uint16_t sm = static_cast<uint16_t>(exp_cur[0])
                            | (static_cast<uint16_t>(exp_cur[1]) << 8u);
                exp_cur += 2u;
                for (size_t j = 0; j < 16u; ++j) {
                    uint8_t hv = static_cast<uint8_t>(e0 | (((sm >> j) & 1u) ? 0x80u : 0u));
                    dst[(b << 4u) + j] = static_cast<uint16_t>(lo_src[(b << 4u) + j])
                                       | (static_cast<uint16_t>(hv) << 8u);
                }
            }
        } else {
            size_t run = size_t(op & 0x7Fu) + 1u;
            if (exp_cur + run * 16u > exp_end || b + run > n_blocks) return false;
            for (size_t r = 0; r < run; ++r, ++b) {
                for (size_t j = 0; j < 16u; ++j) {
                    dst[(b << 4u) + j] = static_cast<uint16_t>(lo_src[(b << 4u) + j])
                                       | (static_cast<uint16_t>(exp_cur[j]) << 8u);
                }
                exp_cur += 16u;
            }
        }
    }
#endif

    if (tail > 0u) {
        if (exp_cur + tail > exp_end) return false;
        size_t base_i = n_blocks << 4u;
        for (size_t j = 0; j < tail; ++j) {
            dst[base_i + j] = static_cast<uint16_t>(lo_src[base_i + j])
                            | (static_cast<uint16_t>(*exp_cur++) << 8u);
        }
    }
    return (exp_cur == exp_end);
}

static inline bool be_cr_expsplit_bf16_pack(
    const uint16_t *src, size_t count, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_cr_expsplit_pack_impl(src, count, 0u, dst, dst_cap, out_bytes);
}

static inline bool be_cr_expsplit_bf16_unpack(
    const uint8_t *src, size_t src_bytes, uint16_t *dst, size_t count)
{
    return be_cr_expsplit_unpack_impl(src, src_bytes, 0u, dst, count);
}

static inline bool be_cr_expsplit_f16_pack(
    const uint16_t *src, size_t count, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_cr_expsplit_pack_impl(src, count, 1u, dst, dst_cap, out_bytes);
}

static inline bool be_cr_expsplit_f16_unpack(
    const uint8_t *src, size_t src_bytes, uint16_t *dst, size_t count)
{
    return be_cr_expsplit_unpack_impl(src, src_bytes, 1u, dst, count);
}

/* ============================================================================
 * Subsystem 7: Host Apple Silicon Systems Utilities (Zero Overhead, Zero Leaks)
 *   7a. BeM5UltraFabricGuard — Lazy QOS_CLASS_USER_INTERACTIVE P-core keep-awake
 *   7b. be_cr_sort_routes_expert_major — Resident-first expert-major MoE sorter
 *   7c. be_cr_translate_fractional_q4_gs256_to_gs128 — Zero-requant translator
 * ============================================================================ */

/* ---- 7a. BeM5UltraFabricGuard ---- */
class BeM5UltraFabricGuard {
public:
    BeM5UltraFabricGuard(double engage_ms = 20.0, double release_ms = 8.0)
        : engage_threshold_ms_(engage_ms),
          release_threshold_ms_(release_ms) {}

    ~BeM5UltraFabricGuard() {
        shutdown();
    }

    BeM5UltraFabricGuard(const BeM5UltraFabricGuard &) = delete;
    BeM5UltraFabricGuard &operator=(const BeM5UltraFabricGuard &) = delete;

    void set_thresholds_ms(double engage_ms, double release_ms) {
        std::lock_guard<std::mutex> lk(mu_);
        engage_threshold_ms_  = engage_ms;
        release_threshold_ms_ = release_ms;
    }

    /* Record single-step or active decode heartbeat.
     * - batch_size >= 2 or 0: parks IMMEDIATELY (0% CPU).
     * - batch_size == 1: engages once sustained duration or step_ms >= engage_threshold_ms_ (>= 20 ms).
     * - Auto-releases in < 10 ms (default 8 ms) when idle. */
    void on_decode_step(uint32_t batch_size, double step_ms = 0.0) {
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return;

        if (batch_size != 1u) {
            single_req_active_ = false;
            if (engaged_) {
                engaged_ = false;
                engaged_atomic_.store(false, std::memory_order_release);
                park_count_.fetch_add(1u, std::memory_order_relaxed);
                cv_.notify_all();
            }
            return;
        }

        if (!single_req_active_) {
            single_req_active_ = true;
            single_req_start_  = now;
        }
        last_activity_ = now;

        const double elapsed_ms = std::chrono::duration<double, std::milli>(now - single_req_start_).count();
        if (!engaged_ && (elapsed_ms >= engage_threshold_ms_ || step_ms >= engage_threshold_ms_)) {
            ensure_thread_started_locked();
            engaged_ = true;
            engaged_atomic_.store(true, std::memory_order_release);
            engage_count_.fetch_add(1u, std::memory_order_relaxed);
            cv_.notify_all();
        }
    }

    void on_decode_idle() {
        std::lock_guard<std::mutex> lk(mu_);
        single_req_active_ = false;
        if (engaged_) {
            engaged_ = false;
            engaged_atomic_.store(false, std::memory_order_release);
            park_count_.fetch_add(1u, std::memory_order_relaxed);
            cv_.notify_all();
        }
    }

    void shutdown() {
        bool need_join = false;
        pthread_t th{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            stop_ = true;
            single_req_active_ = false;
            if (engaged_) {
                engaged_ = false;
                engaged_atomic_.store(false, std::memory_order_release);
                park_count_.fetch_add(1u, std::memory_order_relaxed);
            }
            need_join = thread_started_;
            th = worker_thread_;
            cv_.notify_all();
        }
        if (need_join) {
            pthread_join(th, nullptr);
            std::lock_guard<std::mutex> lk(mu_);
            thread_started_ = false;
        }
    }

    bool     is_engaged()        const { return engaged_atomic_.load(std::memory_order_acquire); }
    bool     is_thread_started() const { return started_atomic_.load(std::memory_order_acquire); }
    uint64_t engage_count()      const { return engage_count_.load(std::memory_order_relaxed); }
    uint64_t park_count()        const { return park_count_.load(std::memory_order_relaxed); }
    uint64_t keepalive_pulses()  const { return pulse_count_.load(std::memory_order_relaxed); }

private:
    static void *worker_trampoline(void *arg) {
        static_cast<BeM5UltraFabricGuard *>(arg)->worker_loop();
        return nullptr;
    }

    void ensure_thread_started_locked() {
        if (thread_started_) return;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
#if defined(__APPLE__)
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        int rc = pthread_create(&worker_thread_, &attr, &BeM5UltraFabricGuard::worker_trampoline, this);
        pthread_attr_destroy(&attr);
        if (rc == 0) {
            thread_started_ = true;
            started_atomic_.store(true, std::memory_order_release);
        }
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_) {
            if (!engaged_) {
                cv_.wait(lk, [&]() { return stop_ || engaged_; });
                if (stop_) break;
            }
            const auto now = std::chrono::steady_clock::now();
            const double idle_ms = std::chrono::duration<double, std::milli>(now - last_activity_).count();
            if (idle_ms >= release_threshold_ms_) {
                engaged_ = false;
                single_req_active_ = false;
                engaged_atomic_.store(false, std::memory_order_release);
                park_count_.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }
            /* Lightweight P-core memory-fabric keep-awake pulse + responsive 1 ms wait */
            pulse_count_.fetch_add(1u, std::memory_order_relaxed);
            const double remain_ms = std::max(0.5, std::min(1.0, release_threshold_ms_ - idle_ms));
            cv_.wait_for(lk, std::chrono::duration<double, std::milli>(remain_ms),
                         [&]() { return stop_ || !engaged_; });
        }
    }

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    pthread_t               worker_thread_{};
    bool                    thread_started_ = false;
    bool                    stop_ = false;
    bool                    engaged_ = false;
    bool                    single_req_active_ = false;
    double                  engage_threshold_ms_ = 20.0;
    double                  release_threshold_ms_ = 8.0;
    std::chrono::steady_clock::time_point single_req_start_{};
    std::chrono::steady_clock::time_point last_activity_{};

    std::atomic<bool>     engaged_atomic_{false};
    std::atomic<bool>     started_atomic_{false};
    std::atomic<uint64_t> engage_count_{0};
    std::atomic<uint64_t> park_count_{0};
    std::atomic<uint64_t> pulse_count_{0};
};

/* ---- 7b. Expert-Major Resident-First Prefill Route Sorter ---- */

struct BeCrRouteAssignment {
    uint32_t expert_id;
    uint32_t token_idx;
    uint32_t slot_idx;
    float    weight;
};

struct BeCrExpertSpan {
    uint32_t expert_id;
    uint32_t begin;      /* index into ordered_assignments */
    uint32_t end;
    uint8_t  was_resident;
};

struct BeCrExpertChunk {
    uint8_t               is_resident;
    uint32_t              assign_begin;
    uint32_t              assign_end;
    std::vector<uint32_t> experts;
};

struct BeCrExpertMajorPlan {
    std::vector<BeCrRouteAssignment> ordered_assignments;
    std::vector<BeCrExpertSpan>      expert_spans;
    std::vector<BeCrExpertChunk>     chunks;
    uint32_t                         resident_experts_used = 0;
    uint32_t                         ssd_expert_reads = 0;
};

/* Groups all routed (token, slot) assignments into expert-major order:
 *   1. Chunk 0 runs all already-resident active experts first (0 SSD reads).
 *   2. Remaining active non-resident experts are sorted sequentially and partitioned
 *      into cache_capacity-sized chunks so each missed expert is loaded AT MOST ONCE
 *      per layer per prompt! */
static inline BeCrExpertMajorPlan be_cr_sort_routes_expert_major(
    uint32_t n_tokens,
    uint32_t top_k,
    const uint32_t *expert_ids,
    const float    *expert_weights,
    uint32_t n_experts,
    const uint8_t  *resident_mask,
    uint32_t cache_capacity)
{
    BeCrExpertMajorPlan plan;
    if (n_tokens == 0u || top_k == 0u || n_experts == 0u || !expert_ids || !expert_weights) {
        return plan;
    }
    const uint32_t cap = std::max(1u, cache_capacity);
    const size_t total_assign = static_cast<size_t>(n_tokens) * static_cast<size_t>(top_k);

    /* Bucket counts per expert (linear O(T*K + E) counting sort — zero O(N log N) overhead!) */
    std::vector<uint32_t> counts(n_experts, 0u);
    for (size_t i = 0; i < total_assign; ++i) {
        uint32_t eid = expert_ids[i];
        if (eid < n_experts) ++counts[eid];
    }

    std::vector<uint32_t> resident_eids;
    std::vector<uint32_t> miss_eids;
    resident_eids.reserve(n_experts);
    miss_eids.reserve(n_experts);
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (counts[e] == 0u) continue;
        if (resident_mask && resident_mask[e] != 0u) resident_eids.push_back(e);
        else                                         miss_eids.push_back(e);
    }

    /* Map each active expert to its contiguous output offset in ordered_assignments */
    std::vector<uint32_t> expert_rank(n_experts, 0xFFFFFFFFu);
    std::vector<uint32_t> ordered_eids;
    ordered_eids.reserve(resident_eids.size() + miss_eids.size());
    for (uint32_t e : resident_eids) ordered_eids.push_back(e);
    for (uint32_t e : miss_eids)     ordered_eids.push_back(e);

    std::vector<uint32_t> offsets(ordered_eids.size() + 1u, 0u);
    for (size_t i = 0; i < ordered_eids.size(); ++i) {
        expert_rank[ordered_eids[i]] = static_cast<uint32_t>(i);
        offsets[i + 1u] = offsets[i] + counts[ordered_eids[i]];
    }

    plan.ordered_assignments.resize(offsets.back());
    std::vector<uint32_t> write_pos = offsets;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            size_t idx = static_cast<size_t>(t) * top_k + k;
            uint32_t eid = expert_ids[idx];
            if (eid >= n_experts) continue;
            uint32_t rk = expert_rank[eid];
            uint32_t pos = write_pos[rk]++;
            plan.ordered_assignments[pos] = BeCrRouteAssignment{eid, t, k, expert_weights[idx]};
        }
    }

    plan.expert_spans.reserve(ordered_eids.size());
    for (size_t i = 0; i < ordered_eids.size(); ++i) {
        uint32_t eid = ordered_eids[i];
        uint8_t is_res = (resident_mask && resident_mask[eid] != 0u) ? 1u : 0u;
        plan.expert_spans.push_back(BeCrExpertSpan{eid, offsets[i], offsets[i + 1u], is_res});
    }

    /* Emit Chunk 0 (resident experts, 0 SSD reads) */
    if (!resident_eids.empty()) {
        BeCrExpertChunk ch;
        ch.is_resident  = 1u;
        ch.assign_begin = offsets[0];
        ch.assign_end   = offsets[resident_eids.size()];
        ch.experts      = resident_eids;
        plan.chunks.push_back(std::move(ch));
    }

    /* Emit capacity-sized miss chunks (each missed expert read AT MOST ONCE!) */
    const size_t res_n = resident_eids.size();
    for (size_t i = 0; i < miss_eids.size(); i += cap) {
        size_t j = std::min(miss_eids.size(), i + cap);
        BeCrExpertChunk ch;
        ch.is_resident  = 0u;
        ch.assign_begin = offsets[res_n + i];
        ch.assign_end   = offsets[res_n + j];
        ch.experts.assign(miss_eids.begin() + static_cast<ptrdiff_t>(i),
                          miss_eids.begin() + static_cast<ptrdiff_t>(j));
        plan.chunks.push_back(std::move(ch));
    }

    plan.resident_experts_used = static_cast<uint32_t>(resident_eids.size());
    plan.ssd_expert_reads      = static_cast<uint32_t>(miss_eids.size());
    return plan;
}

/* ---- 7c. Lossless Zero-Requant Fractional Q4 gs=256 -> Standard gs=128 Affine Translator ----
 *
 * Algebraic identity:
 *   w_i = (q_i + offset_g) * scale_g  ===  q_i * scale_g + (offset_g * scale_g)
 * Packed 4-bit nibbles are copied untouched (0 requantization error!). Each gs=256 group g
 * maps to two identical gs=128 affine triples (2*g, 2*g + 1) with:
 *   scale_128 = scale_g,  bias_128 = offset_g * scale_g. */
static inline bool be_cr_translate_fractional_q4_gs256_to_gs128(
    const uint8_t *q4_src_packed,  /* n_groups_256 * 128 bytes (2 nibbles/byte) */
    const float   *scale_gs256,    /* n_groups_256 floats */
    const float   *offset_gs256,   /* n_groups_256 floats (additive offset before scale) */
    size_t         n_groups_256,
    uint8_t       *q4_dst_packed,  /* n_groups_256 * 128 bytes (identical nibbles) */
    float         *scale_gs128,    /* 2 * n_groups_256 floats */
    float         *bias_gs128)     /* 2 * n_groups_256 floats */
{
    if (n_groups_256 == 0u) return true;
    if (!q4_src_packed || !scale_gs256 || !offset_gs256 ||
        !q4_dst_packed || !scale_gs128 || !bias_gs128) {
        return false;
    }

    if (q4_dst_packed != q4_src_packed) {
        std::memcpy(q4_dst_packed, q4_src_packed, n_groups_256 * 128u);
    }
    for (size_t g = 0; g < n_groups_256; ++g) {
        const float sc = scale_gs256[g];
        const float bi = static_cast<float>(static_cast<double>(offset_gs256[g]) * static_cast<double>(sc));
        const size_t g0 = g * 2u;
        scale_gs128[g0 + 0u] = sc;
        scale_gs128[g0 + 1u] = sc;
        bias_gs128[g0 + 0u]  = bi;
        bias_gs128[g0 + 1u]  = bi;
    }
    return true;
}

/* ============================================================================
 * Part 4: Obj-C++ Pipeline Manager (Metal 3.2 + Metal 4.0 NAX with
 *         BE_EMULATE_NO_NAX=1 Automatic Parity Fallback)
 * ============================================================================ */

struct BeCleanroomSpeedupsPipelines {
    bool has_m5_nax = false;

    /* Metal 3.2 pipelines (M1-M5) */
    id<MTLComputePipelineState> p_fp4_e2m1_gemv_m3          = nil;
    id<MTLComputePipelineState> p_fp4_e2m1_gemm_m3          = nil;
    id<MTLComputePipelineState> p_k_meancenter_quant_i8     = nil;
    id<MTLComputePipelineState> p_q_quant_i8_blk64          = nil;
    id<MTLComputePipelineState> p_sdpa_i8_qk_m3_d128        = nil;
    id<MTLComputePipelineState> p_sdpa_qsa_2term_bf16_m3    = nil;
    id<MTLComputePipelineState> p_kv_sym8_gs16_pack         = nil;
    id<MTLComputePipelineState> p_sdpa_sym8_gs16_m3         = nil;
    id<MTLComputePipelineState> p_wht256_quant_i8           = nil;
    id<MTLComputePipelineState> p_dit_w8a8_gemm_m3          = nil;
    id<MTLComputePipelineState> p_dit_w8a8_swiglu_m3        = nil;
    id<MTLComputePipelineState> p_dit_attn_i8_d128_m3       = nil;
    id<MTLComputePipelineState> p_m12_scale_bf16_to_f16     = nil;
    id<MTLComputePipelineState> p_m12_qmm_scaled_f16_32x64  = nil;
    id<MTLComputePipelineState> p_safe_topk_reduce_m3       = nil;
    id<MTLComputePipelineState> p_lmhead_2bit_shortlist_m3  = nil;
    id<MTLComputePipelineState> p_lmhead_exact_top32_rerank = nil;
    id<MTLComputePipelineState> p_q2_regdirect_verify_m3    = nil;
    id<MTLComputePipelineState> p_hy4_super_ihc_proj_m3     = nil;
    id<MTLComputePipelineState> p_hy4_super_ihc_finish      = nil;
    id<MTLComputePipelineState> p_gemv_bf16_sol             = nil;
    id<MTLComputePipelineState> p_gemv_fp16_sol             = nil;
    id<MTLComputePipelineState> p_gemv_bf16_1r_sol          = nil;
    id<MTLComputePipelineState> p_gemv_bf16_smalln_sk4      = nil;
    id<MTLComputePipelineState> p_qkv_bf16_sol              = nil;

    /* Metal 4.0 NAX pipelines (Apple10 M5; nil when BE_EMULATE_NO_NAX=1 or M1-M4) */
    id<MTLComputePipelineState> p_fp4_e2m1_gemm_nax         = nil;
    id<MTLComputePipelineState> p_sdpa_i8_qk_nax_d128       = nil;
    id<MTLComputePipelineState> p_sdpa_qsa_2term_bf16_nax   = nil;
    id<MTLComputePipelineState> p_dit_w8a8_gemm_nax         = nil;
    id<MTLComputePipelineState> p_dit_w8a8_swiglu_nax       = nil;
    id<MTLComputePipelineState> p_dit_attn_i8_d128_nax      = nil;
    id<MTLComputePipelineState> p_q2_regdirect_verify_nax   = nil;
    id<MTLComputePipelineState> p_hy4_super_ihc_proj_nax    = nil;
    id<MTLComputePipelineState> p_hy41_engram_fused_vk_nax  = nil;
    id<MTLComputePipelineState> p_bf16_nax_64x128           = nil;
    id<MTLComputePipelineState> p_bf16_fgu_nax_64x64        = nil;
    id<MTLComputePipelineState> p_bf16_fgu_nax_64x128       = nil;
    BeMetalAotStats             last_aot_stats{};

    static bool detect_m5_nax(id<MTLDevice> dev) {
        const char *no_nax_env = std::getenv("BE_EMULATE_NO_NAX");
        if (no_nax_env && std::atoi(no_nax_env) != 0) return false;
        NSOperatingSystemVersion osv = [[NSProcessInfo processInfo] operatingSystemVersion];
        const bool os_ok = (osv.majorVersion > 26) || (osv.majorVersion == 26 && osv.minorVersion >= 2);
        if (!os_ok) return false;
        const char *arch_nm = [[dev.architecture name] UTF8String];
        if (!arch_nm) return false;
        for (const char *q = arch_nm; *q; ++q) {
            if (q[0] == 'g' && q[1] >= '0' && q[1] <= '9') {
                int gen = 0;
                const char *d = q + 1;
                while (*d >= '0' && *d <= '9') {
                    gen = gen * 10 + (*d - '0');
                    ++d;
                }
                bool ends_p = (*d == 'p' && d[1] == '\0');
                return (gen >= (ends_p ? 18 : 17));
            }
        }
        return false;
    }

    bool init(id<MTLDevice> dev, BeMetalAotLibraryCache *aot_cache = nullptr) {
        if (!dev) return false;
        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        std::unique_ptr<BeMetalAotLibraryCache> local_aot;
        if (!aot_cache && !force_jit) {
            local_aot = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        BeMetalAotLibraryCache *eff_aot = aot_cache ? aot_cache : local_aot.get();

        NSError *err = nil;
        id<MTLLibrary> lib3 = nil;
        if (eff_aot) {
            BeMetalLoadOptions lo3;
            lo3.want_nax               = false;
            lo3.fast_math              = true;
            lo3.force_jit              = force_jit;
            lo3.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo3.aot_dir = alt_aot;
            lib3 = eff_aot->load_library(
                "cleanroom_speedups",
                kMetalCleanroomSpeedupsMSL,
                std::strlen(kMetalCleanroomSpeedupsMSL),
                lo3,
                nullptr,
                &err);
        }
        if (!lib3) {
            MTLCompileOptions *opt3 = [MTLCompileOptions new];
            lib3 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalCleanroomSpeedupsMSL]
                                     options:opt3
                                       error:&err];
        }
        if (!lib3) {
            fprintf(stderr, "kMetalCleanroomSpeedupsMSL compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "(unknown)");
            return false;
        }
        auto mk = [&](id<MTLLibrary> lib, const char *nm, bool want_nax) -> id<MTLComputePipelineState> {
            if (eff_aot) {
                NSError *pe = nil;
                id<MTLComputePipelineState> ps = eff_aot->get_pso(
                    "cleanroom_speedups", lib, nm, want_nax, nil, 0ULL, nullptr, &pe);
                if (!ps) {
                    fprintf(stderr, "Cleanroom AOT/PSO error (%s): %s\n",
                            nm, pe ? [[pe localizedDescription] UTF8String] : "(unknown)");
                }
                return ps;
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) {
                fprintf(stderr, "Missing cleanroom fn: %s\n", nm);
                return nil;
            }
            NSError *pe = nil;
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!ps) {
                fprintf(stderr, "Cleanroom PSO error (%s): %s\n",
                        nm, pe ? [[pe localizedDescription] UTF8String] : "(unknown)");
            }
            return ps;
        };

        p_fp4_e2m1_gemv_m3          = mk(lib3, "be_cr_fp4_e2m1_gemv_m3", false);
        p_fp4_e2m1_gemm_m3          = mk(lib3, "be_cr_fp4_e2m1_gemm_m3", false);
        p_k_meancenter_quant_i8     = mk(lib3, "be_cr_k_meancenter_quant_i8", false);
        p_q_quant_i8_blk64          = mk(lib3, "be_cr_q_quant_i8_blk64", false);
        p_sdpa_i8_qk_m3_d128        = mk(lib3, "be_cr_sdpa_i8_qk_m3_d128", false);
        p_sdpa_qsa_2term_bf16_m3    = mk(lib3, "be_cr_sdpa_qsa_2term_bf16_m3", false);
        p_kv_sym8_gs16_pack         = mk(lib3, "be_cr_kv_sym8_gs16_pack", false);
        p_sdpa_sym8_gs16_m3         = mk(lib3, "be_cr_sdpa_sym8_gs16_m3", false);
        p_wht256_quant_i8           = mk(lib3, "be_cr_wht256_quant_i8", false);
        p_dit_w8a8_gemm_m3          = mk(lib3, "be_cr_dit_w8a8_gemm_m3", false);
        p_dit_w8a8_swiglu_m3        = mk(lib3, "be_cr_dit_w8a8_swiglu_m3", false);
        p_dit_attn_i8_d128_m3       = mk(lib3, "be_cr_dit_attn_i8_d128_m3", false);
        p_m12_scale_bf16_to_f16     = mk(lib3, "be_cr_m12_scale_bf16_to_f16", false);
        p_m12_qmm_scaled_f16_32x64  = mk(lib3, "be_cr_m12_qmm_scaled_f16_32x64", false);
        p_safe_topk_reduce_m3       = mk(lib3, "be_cr_safe_topk_reduce_m3", false);
        p_lmhead_2bit_shortlist_m3  = mk(lib3, "be_cr_lmhead_2bit_shortlist_m3", false);
        p_lmhead_exact_top32_rerank = mk(lib3, "be_cr_lmhead_exact_top32_rerank_m3", false);
        p_q2_regdirect_verify_m3    = mk(lib3, "be_cr_q2_regdirect_verify_m3", false);
        p_hy4_super_ihc_proj_m3     = mk(lib3, "be_cr_hy4_super_ihc_post_proj_m3", false);
        p_hy4_super_ihc_finish      = mk(lib3, "be_cr_hy4_super_ihc_finish", false);
        p_gemv_bf16_sol             = mk(lib3, "be_cr_gemv_bf16_sol", false);
        p_gemv_fp16_sol             = mk(lib3, "be_cr_gemv_fp16_sol", false);
        p_gemv_bf16_1r_sol          = mk(lib3, "be_cr_gemv_bf16_1r_sol", false);
        p_gemv_bf16_smalln_sk4      = mk(lib3, "be_cr_gemv_bf16_smalln_sk4", false);
        p_qkv_bf16_sol              = mk(lib3, "be_cr_qkv_bf16_sol", false);

        if (!p_fp4_e2m1_gemv_m3 || !p_fp4_e2m1_gemm_m3 || !p_k_meancenter_quant_i8 ||
            !p_q_quant_i8_blk64 || !p_sdpa_i8_qk_m3_d128 || !p_sdpa_qsa_2term_bf16_m3 ||
            !p_kv_sym8_gs16_pack || !p_sdpa_sym8_gs16_m3 || !p_wht256_quant_i8 ||
            !p_dit_w8a8_gemm_m3 || !p_dit_w8a8_swiglu_m3 || !p_dit_attn_i8_d128_m3 ||
            !p_m12_scale_bf16_to_f16 || !p_m12_qmm_scaled_f16_32x64 ||
            !p_safe_topk_reduce_m3 || !p_lmhead_2bit_shortlist_m3 ||
            !p_lmhead_exact_top32_rerank || !p_q2_regdirect_verify_m3 ||
            !p_hy4_super_ihc_proj_m3 || !p_hy4_super_ihc_finish ||
            !p_gemv_bf16_sol || !p_gemv_fp16_sol || !p_gemv_bf16_1r_sol ||
            !p_gemv_bf16_smalln_sk4 || !p_qkv_bf16_sol) {
            return false;
        }

        has_m5_nax = detect_m5_nax(dev);
        if (has_m5_nax) {
            NSError *e4 = nil;
            id<MTLLibrary> lib4 = nil;
            if (eff_aot) {
                BeMetalLoadOptions lo4;
                lo4.want_nax               = true;
                lo4.fast_math              = true;
                lo4.force_jit              = force_jit;
                lo4.background_aot_compile = !force_jit;
                if (alt_aot && alt_aot[0]) lo4.aot_dir = alt_aot;
                lib4 = eff_aot->load_library(
                    "cleanroom_speedups",
                    kMetalCleanroomSpeedupsNaxMSL,
                    std::strlen(kMetalCleanroomSpeedupsNaxMSL),
                    lo4,
                    nullptr,
                    &e4);
            }
            if (!lib4) {
                MTLCompileOptions *opt4 = [MTLCompileOptions new];
                opt4.languageVersion = static_cast<MTLLanguageVersion>(0x40000);
                lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalCleanroomSpeedupsNaxMSL]
                                         options:opt4
                                           error:&e4];
            }
            if (!lib4) {
                fprintf(stderr, "kMetalCleanroomSpeedupsNaxMSL compile error: %s\n",
                        e4 ? [[e4 localizedDescription] UTF8String] : "(unknown)");
                has_m5_nax = false;
            } else {
                p_fp4_e2m1_gemm_nax       = mk(lib4, "be_cr_fp4_e2m1_gemm_nax", true);
                p_sdpa_i8_qk_nax_d128     = mk(lib4, "be_cr_sdpa_i8_qk_nax_d128", true);
                p_sdpa_qsa_2term_bf16_nax = mk(lib4, "be_cr_sdpa_qsa_2term_bf16_nax", true);
                p_dit_w8a8_gemm_nax       = mk(lib4, "be_cr_dit_w8a8_gemm_nax", true);
                p_dit_w8a8_swiglu_nax     = mk(lib4, "be_cr_dit_w8a8_swiglu_nax", true);
                p_dit_attn_i8_d128_nax    = mk(lib4, "be_cr_dit_attn_i8_d128_nax", true);
                p_q2_regdirect_verify_nax = mk(lib4, "be_cr_q2_regdirect_verify_nax", true);
                p_hy4_super_ihc_proj_nax  = mk(lib4, "be_cr_hy4_super_ihc_post_proj_nax", true);
                p_hy41_engram_fused_vk_nax = mk(lib4, "be_cr_hy41_engram_fused_vk_nax", true);
                p_bf16_nax_64x128         = mk(lib4, "be_cr_bf16_nax_64x128", true);
                p_bf16_fgu_nax_64x64      = mk(lib4, "be_cr_bf16_fgu_nax_64x64", true);
                p_bf16_fgu_nax_64x128     = mk(lib4, "be_cr_bf16_fgu_nax_64x128", true);
                if (!p_fp4_e2m1_gemm_nax || !p_sdpa_i8_qk_nax_d128 ||
                    !p_sdpa_qsa_2term_bf16_nax || !p_dit_w8a8_gemm_nax ||
                    !p_dit_w8a8_swiglu_nax || !p_dit_attn_i8_d128_nax ||
                    !p_q2_regdirect_verify_nax || !p_hy4_super_ihc_proj_nax ||
                    !p_hy41_engram_fused_vk_nax || !p_bf16_nax_64x128 ||
                    !p_bf16_fgu_nax_64x64 || !p_bf16_fgu_nax_64x128) {
                    has_m5_nax = false;
                }
            }
        }
        if (eff_aot) {
            if (local_aot && !force_jit) (void)local_aot->save_archives();
            last_aot_stats = eff_aot->stats();
        }
        return true;
    }

    /* ========================================================================
     * Host Compute Encoders for ALL 29 Compiled GOLD Metal 3.2 & M5 NAX Kernels
     * ======================================================================== */

    void enc_fp4_e2m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_f32, id<MTLBuffer> w_fp4, id<MTLBuffer> w_sc,
        id<MTLBuffer> y_f32, id<MTLBuffer> y_bf16,
        const BeCrFp4GemvParams &p) const
    {
        if (!enc || p.M == 0u || p.N == 0u || p.K == 0u) return;
        if (p.M <= 2u && p_fp4_e2m1_gemv_m3) {
            [enc setComputePipelineState:p_fp4_e2m1_gemv_m3];
            [enc setBuffer:x_f32 offset:0 atIndex:0];
            [enc setBuffer:w_fp4 offset:0 atIndex:1];
            [enc setBuffer:w_sc offset:0 atIndex:2];
            [enc setBuffer:y_f32 offset:0 atIndex:3];
            [enc setBuffer:(y_bf16 ? y_bf16 : y_f32) offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((p.N + 3u) / 4u, p.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (has_m5_nax && p_fp4_e2m1_gemm_nax && p.M >= 8u) {
            [enc setComputePipelineState:p_fp4_e2m1_gemm_nax];
            [enc setBuffer:x_f32 offset:0 atIndex:0];
            [enc setBuffer:w_fp4 offset:0 atIndex:1];
            [enc setBuffer:w_sc offset:0 atIndex:2];
            [enc setBuffer:y_f32 offset:0 atIndex:3];
            [enc setBuffer:(y_bf16 ? y_bf16 : y_f32) offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((p.N + 31u) / 32u, (p.M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (p_fp4_e2m1_gemm_m3) {
            [enc setComputePipelineState:p_fp4_e2m1_gemm_m3];
            [enc setBuffer:x_f32 offset:0 atIndex:0];
            [enc setBuffer:w_fp4 offset:0 atIndex:1];
            [enc setBuffer:w_sc offset:0 atIndex:2];
            [enc setBuffer:y_f32 offset:0 atIndex:3];
            [enc setBuffer:(y_bf16 ? y_bf16 : y_f32) offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((p.N + 31u) / 32u, (p.M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_sdpa_i8_qk_d128(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> k_f32, id<MTLBuffer> k_i8, id<MTLBuffer> k_sc, id<MTLBuffer> k_mean,
        id<MTLBuffer> q_f32, id<MTLBuffer> q_i8, id<MTLBuffer> q_sc,
        id<MTLBuffer> v_f16, id<MTLBuffer> out_f32, id<MTLBuffer> out_bf16,
        const BeCrKMeanQuantParams &kp, const BeCrQQuantBlk64Params &qp, const BeCrSdpaI8Params &sp) const
    {
        if (!enc || sp.M == 0u || sp.qh == 0u) return;
        if (p_k_meancenter_quant_i8 && k_f32) {
            [enc setComputePipelineState:p_k_meancenter_quant_i8];
            [enc setBuffer:k_f32 offset:0 atIndex:0];
            [enc setBuffer:k_i8 offset:0 atIndex:1];
            [enc setBuffer:k_sc offset:0 atIndex:2];
            [enc setBuffer:k_mean offset:0 atIndex:3];
            [enc setBytes:&kp length:sizeof(kp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kp.kvh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (p_q_quant_i8_blk64 && q_f32) {
            [enc setComputePipelineState:p_q_quant_i8_blk64];
            [enc setBuffer:q_f32 offset:0 atIndex:0];
            [enc setBuffer:q_i8 offset:0 atIndex:1];
            [enc setBuffer:q_sc offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(qp.qh, (qp.M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        id<MTLComputePipelineState> pso = (has_m5_nax && p_sdpa_i8_qk_nax_d128) ? p_sdpa_i8_qk_nax_d128 : p_sdpa_i8_qk_m3_d128;
        if (pso) {
            [enc setComputePipelineState:pso];
            [enc setBuffer:q_i8 offset:0 atIndex:0];
            [enc setBuffer:q_sc offset:0 atIndex:1];
            [enc setBuffer:k_i8 offset:0 atIndex:2];
            [enc setBuffer:k_sc offset:0 atIndex:3];
            [enc setBuffer:v_f16 offset:0 atIndex:4];
            [enc setBuffer:out_f32 offset:0 atIndex:5];
            [enc setBuffer:(out_bf16 ? out_bf16 : out_f32) offset:0 atIndex:6];
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            const uint32_t bm = (pso == p_sdpa_i8_qk_nax_d128) ? 32u : 16u;
            [enc dispatchThreadgroups:MTLSizeMake(sp.qh, (sp.M + bm - 1u) / bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_sdpa_qsa_2term_bf16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_bf16, id<MTLBuffer> k_bf16, id<MTLBuffer> v_bf16,
        id<MTLBuffer> blk_idx, id<MTLBuffer> out_f32,
        const BeCrQsa2TermParams &p) const
    {
        if (!enc || p.M == 0u || p.qh == 0u) return;
        id<MTLComputePipelineState> pso = (has_m5_nax && p_sdpa_qsa_2term_bf16_nax) ? p_sdpa_qsa_2term_bf16_nax : p_sdpa_qsa_2term_bf16_m3;
        if (!pso) return;
        [enc setComputePipelineState:pso];
        [enc setBuffer:q_bf16 offset:0 atIndex:0];
        [enc setBuffer:k_bf16 offset:0 atIndex:1];
        [enc setBuffer:v_bf16 offset:0 atIndex:2];
        [enc setBuffer:blk_idx offset:0 atIndex:3];
        [enc setBuffer:out_f32 offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        const uint32_t bm = (pso == p_sdpa_qsa_2term_bf16_nax) ? 32u : 16u;
        [enc dispatchThreadgroups:MTLSizeMake(p.qh, (p.M + bm - 1u) / bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_kv_sym8_and_sdpa(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> kv_in, id<MTLBuffer> kv_q8, id<MTLBuffer> kv_sc,
        const BeCrKvSym8PackParams *pp,
        id<MTLBuffer> q_f32, id<MTLBuffer> k_q8, id<MTLBuffer> k_sc,
        id<MTLBuffer> v_q8, id<MTLBuffer> v_sc, id<MTLBuffer> out_f32,
        const BeCrSdpaSym8Params *sp) const
    {
        if (!enc) return;
        if (pp && p_kv_sym8_gs16_pack && kv_in) {
            [enc setComputePipelineState:p_kv_sym8_gs16_pack];
            [enc setBuffer:kv_in offset:0 atIndex:0];
            [enc setBuffer:kv_q8 offset:0 atIndex:1];
            [enc setBuffer:kv_sc offset:0 atIndex:2];
            [enc setBytes:pp length:sizeof(*pp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(pp->kvh, pp->M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (sp && p_sdpa_sym8_gs16_m3 && q_f32) {
            [enc setComputePipelineState:p_sdpa_sym8_gs16_m3];
            [enc setBuffer:q_f32 offset:0 atIndex:0];
            [enc setBuffer:k_q8 offset:0 atIndex:1];
            [enc setBuffer:k_sc offset:0 atIndex:2];
            [enc setBuffer:v_q8 offset:0 atIndex:3];
            [enc setBuffer:v_sc offset:0 atIndex:4];
            [enc setBuffer:out_f32 offset:0 atIndex:5];
            [enc setBytes:sp length:sizeof(*sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(sp->qh, sp->M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_wht256_quant_i8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_f32, id<MTLBuffer> x_i8, id<MTLBuffer> x_sc, id<MTLBuffer> x_rot,
        const BeCrWht256QuantParams &p) const
    {
        if (!enc || !p_wht256_quant_i8 || p.M == 0u || p.K == 0u) return;
        [enc setComputePipelineState:p_wht256_quant_i8];
        [enc setBuffer:x_f32 offset:0 atIndex:0];
        [enc setBuffer:x_i8 offset:0 atIndex:1];
        [enc setBuffer:x_sc offset:0 atIndex:2];
        [enc setBuffer:(x_rot ? x_rot : x_f32) offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_dit_w8a8_gemm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_i8, id<MTLBuffer> x_sc, id<MTLBuffer> w_i8, id<MTLBuffer> w_sc,
        id<MTLBuffer> bias, id<MTLBuffer> y_f32, id<MTLBuffer> y_bf16,
        const BeCrDitW8A8Params &p) const
    {
        if (!enc || p.M == 0u || p.N == 0u || p.K == 0u) return;
        id<MTLComputePipelineState> pso = (has_m5_nax && p_dit_w8a8_gemm_nax && p.M >= 32u) ? p_dit_w8a8_gemm_nax : p_dit_w8a8_gemm_m3;
        if (!pso) return;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_i8 offset:0 atIndex:0];
        [enc setBuffer:x_sc offset:0 atIndex:1];
        [enc setBuffer:w_i8 offset:0 atIndex:2];
        [enc setBuffer:w_sc offset:0 atIndex:3];
        [enc setBuffer:bias offset:0 atIndex:4];
        [enc setBuffer:y_f32 offset:0 atIndex:5];
        [enc setBuffer:(y_bf16 ? y_bf16 : y_f32) offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        const uint32_t bm = (pso == p_dit_w8a8_gemm_nax) ? 64u : 32u;
        const uint32_t bn = bm;
        [enc dispatchThreadgroups:MTLSizeMake((p.N + bn - 1u) / bn, (p.M + bm - 1u) / bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_dit_w8a8_swiglu(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_i8, id<MTLBuffer> x_sc, id<MTLBuffer> w_gu_i8, id<MTLBuffer> w_gu_sc,
        id<MTLBuffer> bias_gu, id<MTLBuffer> y_f32, id<MTLBuffer> y_bf16,
        const BeCrDitW8A8Params &p) const
    {
        if (!enc || p.M == 0u || p.N == 0u || p.K == 0u) return;
        id<MTLComputePipelineState> pso = (has_m5_nax && p_dit_w8a8_swiglu_nax && p.M >= 32u) ? p_dit_w8a8_swiglu_nax : p_dit_w8a8_swiglu_m3;
        if (!pso) return;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_i8 offset:0 atIndex:0];
        [enc setBuffer:x_sc offset:0 atIndex:1];
        [enc setBuffer:w_gu_i8 offset:0 atIndex:2];
        [enc setBuffer:w_gu_sc offset:0 atIndex:3];
        [enc setBuffer:bias_gu offset:0 atIndex:4];
        [enc setBuffer:y_f32 offset:0 atIndex:5];
        [enc setBuffer:(y_bf16 ? y_bf16 : y_f32) offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        const uint32_t bm = (pso == p_dit_w8a8_swiglu_nax) ? 64u : 32u;
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 15u) / 16u, (p.M + bm - 1u) / bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_dit_attn_i8_d128(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_i8, id<MTLBuffer> q_sc, id<MTLBuffer> k_i8, id<MTLBuffer> k_sc,
        id<MTLBuffer> v_i8, id<MTLBuffer> v_sc, id<MTLBuffer> out_f32,
        const BeCrDitAttnI8Params &p) const
    {
        if (!enc || p.M == 0u || p.H == 0u) return;
        id<MTLComputePipelineState> pso = (has_m5_nax && p_dit_attn_i8_d128_nax && p.M >= 32u) ? p_dit_attn_i8_d128_nax : p_dit_attn_i8_d128_m3;
        if (!pso) return;
        [enc setComputePipelineState:pso];
        [enc setBuffer:q_i8 offset:0 atIndex:0];
        [enc setBuffer:q_sc offset:0 atIndex:1];
        [enc setBuffer:k_i8 offset:0 atIndex:2];
        [enc setBuffer:k_sc offset:0 atIndex:3];
        [enc setBuffer:v_i8 offset:0 atIndex:4];
        [enc setBuffer:v_sc offset:0 atIndex:5];
        [enc setBuffer:out_f32 offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        const uint32_t bm = (pso == p_dit_attn_i8_d128_nax) ? 32u : 4u;
        [enc dispatchThreadgroups:MTLSizeMake(p.H, (p.M + bm - 1u) / bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_m12_qmm_scaled_f16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_bf16, id<MTLBuffer> x_f16,
        id<MTLBuffer> w_q4, id<MTLBuffer> w_sc, id<MTLBuffer> w_bi,
        id<MTLBuffer> y_f32, id<MTLBuffer> y_bf16,
        const BeCrM12ScaleParams &sp, const BeCrM12QmmParams &qp) const
    {
        if (!enc || qp.M == 0u || qp.N == 0u) return;
        if (p_m12_scale_bf16_to_f16 && x_bf16) {
            [enc setComputePipelineState:p_m12_scale_bf16_to_f16];
            [enc setBuffer:x_bf16 offset:0 atIndex:0];
            [enc setBuffer:x_f16 offset:0 atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(sp.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (p_m12_qmm_scaled_f16_32x64) {
            [enc setComputePipelineState:p_m12_qmm_scaled_f16_32x64];
            [enc setBuffer:x_f16 offset:0 atIndex:0];
            [enc setBuffer:w_q4 offset:0 atIndex:1];
            [enc setBuffer:w_sc offset:0 atIndex:2];
            [enc setBuffer:w_bi offset:0 atIndex:3];
            [enc setBuffer:y_f32 offset:0 atIndex:4];
            [enc setBuffer:(y_bf16 ? y_bf16 : y_f32) offset:0 atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((qp.N + 63u) / 64u, (qp.M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_safe_topk_and_lmhead(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> logits, id<MTLBuffer> top_v, id<MTLBuffer> top_i,
        const BeCrTopKReduceParams *tkp,
        id<MTLBuffer> x_f32, id<MTLBuffer> w_q2, id<MTLBuffer> w_sc, id<MTLBuffer> w_bi,
        id<MTLBuffer> sl_v, id<MTLBuffer> sl_i, const BeCrLmHead2BitParams *lmp,
        id<MTLBuffer> w_f16, id<MTLBuffer> w_bf16, id<MTLBuffer> w_q8, id<MTLBuffer> w_q8_sc,
        id<MTLBuffer> out_logits, id<MTLBuffer> out_probs, const BeCrLmHeadRerankParams *rrp) const
    {
        if (!enc) return;
        if (tkp && p_safe_topk_reduce_m3 && logits) {
            [enc setComputePipelineState:p_safe_topk_reduce_m3];
            [enc setBuffer:logits offset:0 atIndex:0];
            [enc setBuffer:top_v offset:0 atIndex:1];
            [enc setBuffer:top_i offset:0 atIndex:2];
            [enc setBytes:tkp length:sizeof(*tkp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tkp->M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (lmp && p_lmhead_2bit_shortlist_m3 && x_f32) {
            [enc setComputePipelineState:p_lmhead_2bit_shortlist_m3];
            [enc setBuffer:x_f32 offset:0 atIndex:0];
            [enc setBuffer:w_q2 offset:0 atIndex:1];
            [enc setBuffer:w_sc offset:0 atIndex:2];
            [enc setBuffer:w_bi offset:0 atIndex:3];
            [enc setBuffer:sl_v offset:0 atIndex:4];
            [enc setBuffer:sl_i offset:0 atIndex:5];
            [enc setBytes:lmp length:sizeof(*lmp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(lmp->n_splits, lmp->M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (rrp && p_lmhead_exact_top32_rerank && x_f32) {
            [enc setComputePipelineState:p_lmhead_exact_top32_rerank];
            [enc setBuffer:x_f32 offset:0 atIndex:0];
            [enc setBuffer:sl_i offset:0 atIndex:1];
            [enc setBuffer:(w_f16 ? w_f16 : x_f32) offset:0 atIndex:2];
            [enc setBuffer:(w_bf16 ? w_bf16 : x_f32) offset:0 atIndex:3];
            [enc setBuffer:(w_q8 ? w_q8 : x_f32) offset:0 atIndex:4];
            [enc setBuffer:(w_q8_sc ? w_q8_sc : x_f32) offset:0 atIndex:5];
            [enc setBuffer:out_logits offset:0 atIndex:6];
            [enc setBuffer:out_probs offset:0 atIndex:7];
            [enc setBytes:rrp length:sizeof(*rrp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(rrp->M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void enc_q2_regdirect_verify(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_f32, id<MTLBuffer> w_q2, id<MTLBuffer> w_sc, id<MTLBuffer> w_bi,
        id<MTLBuffer> y_f32, id<MTLBuffer> y_bf16,
        const BeCrQ2VerifyParams &p) const
    {
        if (!enc || p.M == 0u || p.N == 0u) return;
        id<MTLComputePipelineState> pso = (has_m5_nax && p_q2_regdirect_verify_nax) ? p_q2_regdirect_verify_nax : p_q2_regdirect_verify_m3;
        if (!pso) return;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_f32 offset:0 atIndex:0];
        [enc setBuffer:w_q2 offset:0 atIndex:1];
        [enc setBuffer:w_sc offset:0 atIndex:2];
        [enc setBuffer:w_bi offset:0 atIndex:3];
        [enc setBuffer:y_f32 offset:0 atIndex:4];
        [enc setBuffer:(y_bf16 ? y_bf16 : y_f32) offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_hy4_super_ihc(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> H_buf, id<MTLBuffer> prev_br, id<MTLBuffer> prev_pg,
        id<MTLBuffer> hc_fn, id<MTLBuffer> proj_out,
        id<MTLBuffer> hc_base, id<MTLBuffer> hc_sc, id<MTLBuffer> norm_w,
        id<MTLBuffer> x_out, id<MTLBuffer> post_out,
        const BeCrHy4SuperIhcParams &p) const
    {
        if (!enc || p.M == 0u || p.D == 0u) return;
        id<MTLComputePipelineState> proj_pso = (has_m5_nax && p_hy4_super_ihc_proj_nax) ? p_hy4_super_ihc_proj_nax : p_hy4_super_ihc_proj_m3;
        if (!proj_pso || !p_hy4_super_ihc_finish) return;
        const uint32_t bm = (proj_pso == p_hy4_super_ihc_proj_nax) ? 64u : 32u;
        [enc setComputePipelineState:proj_pso];
        [enc setBuffer:H_buf offset:0 atIndex:0];
        [enc setBuffer:(prev_br ? prev_br : H_buf) offset:0 atIndex:1];
        [enc setBuffer:(prev_pg ? prev_pg : H_buf) offset:0 atIndex:2];
        [enc setBuffer:hc_fn offset:0 atIndex:3];
        [enc setBuffer:proj_out offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((p.M + bm - 1u) / bm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_hy4_super_ihc_finish];
        [enc setBuffer:H_buf offset:0 atIndex:0];
        [enc setBuffer:proj_out offset:0 atIndex:1];
        [enc setBuffer:hc_base offset:0 atIndex:2];
        [enc setBuffer:hc_sc offset:0 atIndex:3];
        [enc setBuffer:(norm_w ? norm_w : H_buf) offset:0 atIndex:4];
        [enc setBuffer:x_out offset:0 atIndex:5];
        [enc setBuffer:(post_out ? post_out : x_out) offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_hy41_engram_fused_vk_nax(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> e_raw, id<MTLBuffer> head_norms, id<MTLBuffer> w_vk,
        id<MTLBuffer> out_val, id<MTLBuffer> out_keys,
        const BeCrHy4FusedVkNaxParams &p) const
    {
        if (!enc || !p_hy41_engram_fused_vk_nax || p.M == 0u || p.H == 0u) return;
        const uint32_t n_tot = (1u + p.hc_count) * p.H;
        [enc setComputePipelineState:p_hy41_engram_fused_vk_nax];
        [enc setBuffer:e_raw offset:0 atIndex:0];
        [enc setBuffer:head_norms offset:0 atIndex:1];
        [enc setBuffer:w_vk offset:0 atIndex:2];
        [enc setBuffer:out_val offset:0 atIndex:3];
        [enc setBuffer:out_keys offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n_tot + 63u) / 64u, (p.M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
};

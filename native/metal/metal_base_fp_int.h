/*
 * metal_base_fp_int.h — Clean-Room 1-Pass Zero-DRAM-Staging Apple Silicon Metal 4 NAX
 *                       & Metal 3 (M1-M4 / NO_NAX=1) Kernels for Base FP & Base INT:
 *
 *   - Base BF16 (kind==2) & Native FP16 (kind==3):
 *       * M5 NAX 1-pass BM=64/128 x BN=64 x BK=64 + fused Gate+Up+Act (ZERO b_nax_w copy!)
 *       * Metal 3 simdgroup_half8x8 BM=64 x BN=64 x BK=32 (10.24 KiB TG, 0 BC, NaN-safe)
 *       * Coalesced M=1 GEMV & 0-ULP M=2..16 Verify16 + Fused Gate+Up+Act
 *   - FP8 E4M3/E5M2 (kind==11: block-128x128/per-channel/per-tensor) & MXFP8 (kind==22, gs=32 E8M0):
 *       * M5 NAX 1-pass DB 1-barrier Full-K INT8xINT8->INT32 (10.25 KiB TG, 4-outlier exact epilogue)
 *       * M5 NAX 1-pass DB native BF16 for smaller shapes (ZERO b_nax_w DRAM write!)
 *       * Metal 3 scaled_float_mm BM=64 x BN=64 x BK=32 + M=1..16 0-ULP verify16
 *   - MXFP4 (kind==17, bits=0, gs=32 E8M0) & NVFP4 (kind==17, bits=1, gs=16 E4M3):
 *       * M5 NAX 1-pass DB 1-barrier Full-K INT8xINT8->INT32 + native BF16 + sorted-MoE BM=64
 *       * Metal 3 fp4_mm BM=64 x BN=64 x BK=32 + M=1..16 0-ULP verify16
 *   - Base INT8 (W8A8/W8A16 direct int8_t & Compressed-Tensors/TorchAO/MLX u8+128):
 *       * M5 NAX 1-pass DB 1-barrier BM=128/64 x BN=64 x BK=64 DIRECT int8_t -> INT8xINT8->INT32
 *         (ZERO weight dequant instructions — pure 2x M5 INT8 TOPS roofline!)
 *       * Metal 3 simdgroup_half8x8 BM=64 x BN=64 x BK=32 + M=1..16 0-ULP verify16
 *   - Base INT4 (AWQ/GPTQ/Compressed-Tensors W4A16 gs=32/64/128) & NF4 (kind==18):
 *       * M5 NAX 1-pass in-register nibble/LUT decode directly into NAX (ZERO b_nax_w!)
 *       * Metal 3 simdgroup_half8x8 BM=64 x BN=64 x BK=32 + M=1..16 0-ULP verify16
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../include/be_metal_aot.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>

/* ============================================================================
 * PART 1: Metal 3.2 Base & Universal M=1..16 Verify16 MSL (Apple7-Apple10)
 *   - ZERO Metal 4 / NAX references (compiles cleanly with -std=metal3.2)
 *   - ZERO stack allocas, <= 10.24 KiB TG SRAM (3-4 TGs/core on M1/M2!)
 *   - Strict IEEE bit-level NaN/Inf preservation even under -ffast-math
 *   - 0-ULP bit-identical verify16 (M=2..16) to M=1 decode GEMV
 * ============================================================================ */
static const char *kMetalBaseFpIntMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint FC_FPI_MODE [[function_constant(0)]];
constant uint FC_FPI_SUB  [[function_constant(1)]];

struct FpiDenseP {
    uint M;
    uint N;
    uint K;
    uint p0;   /* mode/bits/blk_n/is_nv/gs */
    uint p1;   /* blk_k/wpr/gsh/act_kind/is_e5m2 */
    uint p2;   /* has_bias/extra flags */
    float gm;  /* global_mult (NVFP4) or gm0 */
    float gm1; /* gm1 (FGU) */
};

struct FpiMoeFp4P {
    uint tk;
    uint N;
    uint K;
    uint is_nv;
    uint ak;
    uint has_bias;
};

/* IEEE bit-level finite / NaN guards immune to -ffast-math constant folding */
inline bool fpi_is_finite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}
inline float fpi_nan_f32() {
    return as_type<float>(0x7FC00000u);
}
inline half fpi_f32_to_half_ns(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return ((u & 0x007FFFFFu) != 0u)
            ? as_type<half>(ushort(0x7E00u))
            : as_type<half>(ushort(((u >> 16u) & 0x8000u) | 0x7C00u));
    }
    return half(clamp(x, -65504.0f, 65504.0f));
}
inline half4 fpi_f4_to_h4_ns(float4 v) {
    uint4 u = as_type<uint4>(v);
    if (any((u & 0x7F800000u) == 0x7F800000u)) {
        return half4(fpi_f32_to_half_ns(v.x), fpi_f32_to_half_ns(v.y),
                     fpi_f32_to_half_ns(v.z), fpi_f32_to_half_ns(v.w));
    }
    return half4(clamp(v, -65504.0f, 65504.0f));
}

inline float fpi_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline float fpi_fp16(uint16_t u) { return float(as_type<half>(u)); }
inline float4 fpi_bf16x4(uint2 w) {
    return as_type<float4>(uint4(w.x << 16u, w.x & 0xFFFF0000u, w.y << 16u, w.y & 0xFFFF0000u));
}

inline float fpi_sig(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float fpi_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float t = clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
        return 0.5f * g * (1.0f + metal::precise::tanh(t)) * u;
    }
    if (ak == 2u) { float gc = min(g, 10.0f); return (gc * fpi_sig(gc)) * clamp(u, -10.0f, 10.0f); }
    if (ak == 3u) return min(g * fpi_sig(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) { float gc = min(g, 20.0f); return (gc * fpi_sig(gc)) * clamp(u, -20.0f, 20.0f); }
    if (ak == 5u) { float gc = min(g, 7.0f); return (gc * fpi_sig(1.702f * gc)) * (clamp(u, -7.0f, 7.0f) + 1.0f); }
    if (ak == 6u) { float r = max(g, 0.0f); return (r * r) * u; }
    return (g * fpi_sig(g)) * u;
}

/* Exact E4M3FN (0x7f/0xff -> NaN!), E5M2, UE8M0 (0xff -> NaN!), E2M1 codecs */
inline float fpi_fp8_e4m3_ns(uint8_t b) {
    uint mag = uint(b) & 0x7Fu;
    if (mag == 0x7Fu) return fpi_nan_f32();
    ushort h = ushort((mag << 7u) | ((uint(b) & 0x80u) << 8u));
    return float(as_type<half>(h)) * 256.0f;
}
inline float fpi_fp8_e5m2_ns(uint8_t b) {
    return float(as_type<half>(ushort(uint(b) << 8u)));
}
inline float4 fpi_fp8_e4m3x4_ns(uint word) {
    ushort4 c = ushort4(word, word >> 8u, word >> 16u, word >> 24u) & ushort4(0xFFu);
    ushort4 m = c & ushort4(0x7Fu);
    ushort4 h = (m << 7u) | (((m + ushort4(1u)) >> 7u) << 14u) | ((c & ushort4(0x80u)) << 8u);
    return float4(as_type<half4>(h)) * 256.0f;
}
inline float4 fpi_fp8_e5m2x4_ns(uint word) {
    ushort4 c = ushort4(word, word >> 8u, word >> 16u, word >> 24u) & ushort4(0xFFu);
    return float4(as_type<half4>(c << 8u));
}
inline float4 fpi_fp8_dec4_ns(uint word, bool is_e5m2) {
    return is_e5m2 ? fpi_fp8_e5m2x4_ns(word) : fpi_fp8_e4m3x4_ns(word);
}
inline float fpi_ue8m0_ns(uint8_t e) {
    if (e == 0xFFu) return fpi_nan_f32();
    return as_type<float>((e == 0u) ? 0x00400000u : (uint(e) << 23u));
}
inline half4 fpi_e2m1x4_h4(uint u16) {
    ushort4 n = ushort4(u16, u16 >> 4u, u16 >> 8u, u16 >> 12u);
    ushort4 b = ((n & ushort4(7u)) << 9u) | ((n & ushort4(8u)) << 12u);
    return as_type<half4>(b) * 16384.0h;
}
inline float4 fpi_e2m1x4_f4(uint u16) { return float4(fpi_e2m1x4_h4(u16)); }

inline float4 fpi_load_f4_safe(device const float *p, uint col, uint K) {
    if (col + 4u <= K) return float4(*(device const packed_float4 *)p);
    return float4((col + 0u < K) ? p[0] : 0.0f, (col + 1u < K) ? p[1] : 0.0f,
                  (col + 2u < K) ? p[2] : 0.0f, (col + 3u < K) ? p[3] : 0.0f);
}

/* ============================================================================
 * 1A. Metal 3.2 simdgroup_half8x8 -> float8x8 BM=64 x BN=64 x BK=32 Prefill
 *     - TG SRAM: sX[64 * 40] (5,120 B) + sW[64 * 40] (5,120 B) = 10,240 B (10.0 KiB)
 *     - <= 10,922 B => 3 TGs/core on Apple7/8 (M1/M2), 16B aligned, 0 bank conflicts!
 *     - 4 SGs (128t): 2x2 layout, each SG computes 32x32 (4x4 grid of 8x8 tiles ->
 *       actually 2x4 = 16x32 in two passes? No: 4 SGs x (32x32) = 16 accumulators,
 *       or 4 SGs x (16x64)? Wait: 16 float8x8 accumulators fits in 128 regs/thread;
 *       to keep registers lean (<= 64 regs, MaxT=1024 on M1/M2!), use 8 SGs (256t):
 *       4x2 SG grid -> each SG owns ONLY 16x32 = 8 simdgroup_float8x8 accumulators!!
 *       256 threads/TG, 8 accumulators/SG, 10,240 B TG SRAM -> ZERO spills on M1-M5!)
 * ============================================================================ */
#define FPI_M3_64X64_DECL \
    threadgroup half sX[64 * 40] __attribute__((aligned(16))); \
    threadgroup half sW[64 * 40] __attribute__((aligned(16))); \
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u; \
    if (n0 >= p.N || m0 >= p.M) return; \
    const uint sg_m = sg >> 1u; /* 0..3 -> 4 x 16 = 64 rows */ \
    const uint sg_n = sg & 1u;  /* 0..1 -> 2 x 32 = 64 cols */ \
    const uint tid = sg * 32u + lane; \
    const uint x_row = tid >> 2u;       /* 0..63 */ \
    const uint x_c8  = (tid & 3u) << 3u; /* 0, 8, 16, 24 */ \
    const uint w_row = tid >> 2u;       /* 0..63 */ \
    const uint w_c8  = (tid & 3u) << 3u; /* 0, 8, 16, 24 */ \
    const uint gr_x = m0 + x_row; \
    const uint gr_w = n0 + w_row; \
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f); \
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

#define FPI_M3_64X64_LOAD_X(XBUF) do { \
    threadgroup half4 *dx = (threadgroup half4 *)(sX + x_row * 40u + x_c8); \
    if (gr_x < p.M) { \
        device const float *xp = (XBUF) + ulong(gr_x) * p.K + k0 + x_c8; \
        dx[0] = fpi_f4_to_h4_ns(fpi_load_f4_safe(xp + 0u, k0 + x_c8 + 0u, p.K)); \
        dx[1] = fpi_f4_to_h4_ns(fpi_load_f4_safe(xp + 4u, k0 + x_c8 + 4u, p.K)); \
    } else { \
        dx[0] = half4(0.0h); dx[1] = half4(0.0h); \
    } \
} while (0)

#define FPI_M3_64X64_MMA do { \
    _Pragma("clang loop unroll(full)") \
    for (uint ks = 0u; ks < 32u; ks += 8u) { \
        simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3; \
        simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 40u + ks, 40u); \
        simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 40u + ks, 40u); \
        simdgroup_load(mb0, sW + (sg_n * 32u +  0u) * 40u + ks, 40u, ulong2(0), true); \
        simdgroup_load(mb1, sW + (sg_n * 32u +  8u) * 40u + ks, 40u, ulong2(0), true); \
        simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 40u + ks, 40u, ulong2(0), true); \
        simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 40u + ks, 40u, ulong2(0), true); \
        simdgroup_multiply_accumulate(c00, ma0, mb0, c00); \
        simdgroup_multiply_accumulate(c01, ma0, mb1, c01); \
        simdgroup_multiply_accumulate(c02, ma0, mb2, c02); \
        simdgroup_multiply_accumulate(c03, ma0, mb3, c03); \
        simdgroup_multiply_accumulate(c10, ma1, mb0, c10); \
        simdgroup_multiply_accumulate(c11, ma1, mb1, c11); \
        simdgroup_multiply_accumulate(c12, ma1, mb2, c12); \
        simdgroup_multiply_accumulate(c13, ma1, mb3, c13); \
    } \
} while (0)

#define FPI_M3_64X64_STORE_TILE(ACC, OM, ON, SCALE_F, HAS_BIAS, BIAS_BUF) do { \
    if ((OM) < p.M && (ON) < p.N) { \
        if (!(HAS_BIAS) && (SCALE_F) == 1.0f && (OM) + 8u <= p.M && (ON) + 8u <= p.N) { \
            simdgroup_store((ACC), y + ulong(OM) * p.N + (ON), p.N); \
        } else { \
            simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint er = e >> 3u, ec = e & 7u; \
                if ((OM) + er < p.M && (ON) + ec < p.N) { \
                    float val = sEdge[sg * 64u + e] * (SCALE_F); \
                    if (HAS_BIAS) val += (BIAS_BUF)[(ON) + ec]; \
                    y[ulong((OM) + er) * p.N + (ON) + ec] = val; \
                } \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } \
} while (0)

#define FPI_M3_64X64_EPILOGUE(SCALE_F, HAS_BIAS, BIAS_BUF) do { \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    threadgroup float *sEdge = (threadgroup float *)sX; /* 1,280 floats >= 8 * 64 = 512 floats! */ \
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u; \
    uint on0 = n0 + sg_n * 32u; \
    FPI_M3_64X64_STORE_TILE(c00, om0, on0 +  0u, (SCALE_F), (HAS_BIAS), (BIAS_BUF)); \
    FPI_M3_64X64_STORE_TILE(c01, om0, on0 +  8u, (SCALE_F), (HAS_BIAS), (BIAS_BUF)); \
    FPI_M3_64X64_STORE_TILE(c02, om0, on0 + 16u, (SCALE_F), (HAS_BIAS), (BIAS_BUF)); \
    FPI_M3_64X64_STORE_TILE(c03, om0, on0 + 24u, (SCALE_F), (HAS_BIAS), (BIAS_BUF)); \
    FPI_M3_64X64_STORE_TILE(c10, om1, on0 +  0u, (SCALE_F), (HAS_BIAS), (BIAS_BUF)); \
    FPI_M3_64X64_STORE_TILE(c11, om1, on0 +  8u, (SCALE_F), (HAS_BIAS), (BIAS_BUF)); \
    FPI_M3_64X64_STORE_TILE(c12, om1, on0 + 16u, (SCALE_F), (HAS_BIAS), (BIAS_BUF)); \
    FPI_M3_64X64_STORE_TILE(c13, om1, on0 + 24u, (SCALE_F), (HAS_BIAS), (BIAS_BUF)); \
} while (0)

/* 1A-1. Metal 3 BF16 & FP16 BM=64 x BN=64 x BK=32 (FC_FPI_MODE: 0=BF16, 1=FP16) */
kernel void be_m3_fpi_fp_h8x8_64x64(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant FpiDenseP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    FPI_M3_64X64_DECL
    const bool is_fp16 = (FC_FPI_MODE == 1u);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        FPI_M3_64X64_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + w_row * 40u + w_c8);
        if (gr_w < p.N) {
            uint col = k0 + w_c8;
            device const uint16_t *wp = w + ulong(gr_w) * p.K + col;
            if (col + 8u <= p.K) {
                if (is_fp16) {
                    dw[0] = half4(*(device const packed_half4 *)(wp + 0u));
                    dw[1] = half4(*(device const packed_half4 *)(wp + 4u));
                } else {
                    uint4 raw = uint4(*(device const packed_uint4 *)wp);
                    dw[0] = fpi_f4_to_h4_ns(fpi_bf16x4(uint2(raw.x, raw.y)));
                    dw[1] = fpi_f4_to_h4_ns(fpi_bf16x4(uint2(raw.z, raw.w)));
                }
            } else {
                float4 v0(0.0f), v1(0.0f);
                for (uint j = 0u; j < 4u; ++j) {
                    if (col + j < p.K) v0[j] = is_fp16 ? fpi_fp16(wp[j]) : fpi_bf16(wp[j]);
                    if (col + 4u + j < p.K) v1[j] = is_fp16 ? fpi_fp16(wp[4u + j]) : fpi_bf16(wp[4u + j]);
                }
                dw[0] = fpi_f4_to_h4_ns(v0); dw[1] = fpi_f4_to_h4_ns(v1);
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FPI_M3_64X64_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FPI_M3_64X64_EPILOGUE(1.0f, p.p2 != 0u, bias);
}

/* 1A-2. Metal 3 Scaled-Float (FP8 E4M3 / E5M2 / MXFP8) BM=64 x BN=64 x BK=32
 *       FC_FPI_MODE: 0=FP8_E4M3, 1=FP8_E5M2, 2=MXFP8(g32 UE8M0) */
kernel void be_m3_fpi_scaled_float_mm_64x64(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant FpiDenseP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    FPI_M3_64X64_DECL
    const bool is_mx = (FC_FPI_MODE == 2u);
    const bool is_e5m2 = (FC_FPI_MODE == 1u);
    const uint bn = is_mx ? 1u : max(1u, p.p0);
    const uint bk = is_mx ? 32u : ((p.p1 > 0u) ? p.p1 : p.K);
    const bool bk_p2 = ((bk & (bk - 1u)) == 0u);
    const uint bk_sh = bk_p2 ? ctz(bk) : 0u;
    const uint gpr = (p.K + bk - 1u) / bk;
    device const float *sr_f = (!is_mx && gr_w < p.N) ? (((device const float *)s) + ulong(gr_w / bn) * gpr) : nullptr;
    device const uint8_t *sr_m = (is_mx && gr_w < p.N) ? (s + ulong(gr_w) * gpr) : nullptr;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        FPI_M3_64X64_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + w_row * 40u + w_c8);
        if (gr_w < p.N) {
            uint col = k0 + w_c8;
            if (col + 8u <= p.K) {
                uint g0 = bk_p2 ? (col >> bk_sh) : (col / bk);
                uint g1 = bk_p2 ? ((col + 4u) >> bk_sh) : ((col + 4u) / bk);
                float sc0 = is_mx ? fpi_ue8m0_ns(sr_m[g0]) : sr_f[g0];
                float sc1 = (g1 == g0) ? sc0 : (is_mx ? fpi_ue8m0_ns(sr_m[g1]) : sr_f[g1]);
                uint2 q2 = uint2(*(device const packed_uint2 *)(w + ulong(gr_w) * p.K + col));
                dw[0] = fpi_f4_to_h4_ns(fpi_fp8_dec4_ns(q2.x, is_e5m2) * sc0);
                dw[1] = fpi_f4_to_h4_ns(fpi_fp8_dec4_ns(q2.y, is_e5m2) * sc1);
            } else {
                float4 v0(0.0f), v1(0.0f);
                device const uint8_t *wr = w + ulong(gr_w) * p.K;
                for (uint j = 0u; j < 4u; ++j) {
                    if (col + j < p.K) {
                        uint g = bk_p2 ? ((col + j) >> bk_sh) : ((col + j) / bk);
                        float sc = is_mx ? fpi_ue8m0_ns(sr_m[g]) : sr_f[g];
                        v0[j] = (is_e5m2 ? fpi_fp8_e5m2_ns(wr[col + j]) : fpi_fp8_e4m3_ns(wr[col + j])) * sc;
                    }
                    if (col + 4u + j < p.K) {
                        uint g = bk_p2 ? ((col + 4u + j) >> bk_sh) : ((col + 4u + j) / bk);
                        float sc = is_mx ? fpi_ue8m0_ns(sr_m[g]) : sr_f[g];
                        v1[j] = (is_e5m2 ? fpi_fp8_e5m2_ns(wr[col + 4u + j]) : fpi_fp8_e4m3_ns(wr[col + 4u + j])) * sc;
                    }
                }
                dw[0] = fpi_f4_to_h4_ns(v0); dw[1] = fpi_f4_to_h4_ns(v1);
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FPI_M3_64X64_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FPI_M3_64X64_EPILOGUE(1.0f, p.p2 != 0u, bias);
}

/* 1A-3. Metal 3 MXFP4 / NVFP4 BM=64 x BN=64 x BK=32 (FC_FPI_MODE: 0=MXFP4, 1=NVFP4)
 *       Applies NVFP4 global_mult in FP32 epilogue to avoid FP16 subnormal underflow! */
kernel void be_m3_fpi_fp4_mm_64x64(
    device const uint *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant FpiDenseP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    FPI_M3_64X64_DECL
    const bool is_nv = (FC_FPI_MODE == 1u);
    const uint wpr = p.K >> 3u;
    const uint spr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        FPI_M3_64X64_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + w_row * 40u + w_c8);
        if (gr_w < p.N) {
            uint col = k0 + w_c8;
            if (col + 8u <= p.K) {
                uint q = w[ulong(gr_w) * wpr + (col >> 3u)];
                uint8_t sb = s[ulong(gr_w) * spr + (is_nv ? (col >> 4u) : (col >> 5u))];
                float sc = is_nv ? fpi_fp8_e4m3_ns(sb) : fpi_ue8m0_ns(sb);
                dw[0] = fpi_f4_to_h4_ns(fpi_e2m1x4_f4(q) * sc);
                dw[1] = fpi_f4_to_h4_ns(fpi_e2m1x4_f4(q >> 16u) * sc);
            } else {
                dw[0] = half4(0.0h); dw[1] = half4(0.0h);
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FPI_M3_64X64_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FPI_M3_64X64_EPILOGUE(p.gm, p.p2 != 0u, bias);
}

/* 1A-4. Metal 3 Base INT8 (W8A8/W8A16 direct int8_t & group-scaled u8+128) BM=64 x BN=64 x BK=32
 *       FC_FPI_MODE: 0=direct int8_t + per-row F32 scale, 1=u8+128 + BF16 group scale/bias */
kernel void be_m3_fpi_int8_h8x8_64x64(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant FpiDenseP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    FPI_M3_64X64_DECL
    const bool is_grp = (FC_FPI_MODE == 1u);
    const uint gsh = p.p1;
    const uint gpr = is_grp ? (p.K >> gsh) : 1u;
    const float row_sc = (!is_grp && gr_w < p.N) ? (((device const float *)s)[gr_w]) : 1.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        FPI_M3_64X64_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + w_row * 40u + w_c8);
        if (gr_w < p.N) {
            uint col = k0 + w_c8;
            if (col + 8u <= p.K) {
                uint2 q2 = uint2(*(device const packed_uint2 *)(w + ulong(gr_w) * p.K + col));
                if (!is_grp) {
                    dw[0] = fpi_f4_to_h4_ns(float4(as_type<char4>(q2.x)) * row_sc);
                    dw[1] = fpi_f4_to_h4_ns(float4(as_type<char4>(q2.y)) * row_sc);
                } else {
                    uint g = col >> gsh;
                    float sc = fpi_bf16(((device const uint16_t *)s)[ulong(gr_w) * gpr + g]);
                    float bi = fpi_bf16(b[ulong(gr_w) * gpr + g]);
                    dw[0] = fpi_f4_to_h4_ns(fma(float4(as_type<uchar4>(q2.x)), sc, bi));
                    dw[1] = fpi_f4_to_h4_ns(fma(float4(as_type<uchar4>(q2.y)), sc, bi));
                }
            } else {
                dw[0] = half4(0.0h); dw[1] = half4(0.0h);
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FPI_M3_64X64_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FPI_M3_64X64_EPILOGUE(1.0f, p.p2 != 0u, bias);
}

/* 1A-5. Metal 3 Base INT4 (AWQ/GPTQ/Compressed-Tensors W4A16) & NF4 BM=64 x BN=64 x BK=32
 *       FC_FPI_MODE: 0=INT4 W4A16 (u32 nibbles + BF16 s/b), 1=NF4 (u32 nibbles + BF16 absmax + float[16] lut) */
kernel void be_m3_fpi_int4_nf4_h8x8_64x64(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint8_t *b_or_lut [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant FpiDenseP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    FPI_M3_64X64_DECL
    const bool is_nf4 = (FC_FPI_MODE == 1u);
    const uint wpr = p.K >> 3u;
    const uint gsh = p.p1;
    const uint gpr = p.K >> gsh;
    device const float *lut = (device const float *)b_or_lut;
    device const uint16_t *bi_p = (device const uint16_t *)b_or_lut;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        FPI_M3_64X64_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + w_row * 40u + w_c8);
        if (gr_w < p.N) {
            uint col = k0 + w_c8;
            if (col + 8u <= p.K) {
                uint q = w[ulong(gr_w) * wpr + (col >> 3u)];
                uint g = col >> gsh;
                float sc = fpi_bf16(s[ulong(gr_w) * gpr + g]);
                if (is_nf4) {
                    float4 v0 = float4(lut[q & 15u], lut[(q >> 4u) & 15u], lut[(q >> 8u) & 15u], lut[(q >> 12u) & 15u]) * sc;
                    float4 v1 = float4(lut[(q >> 16u) & 15u], lut[(q >> 20u) & 15u], lut[(q >> 24u) & 15u], lut[(q >> 28u) & 15u]) * sc;
                    dw[0] = fpi_f4_to_h4_ns(v0); dw[1] = fpi_f4_to_h4_ns(v1);
                } else {
                    float bi = fpi_bf16(bi_p[ulong(gr_w) * gpr + g]);
                    float4 v0 = fma(float4(float(q & 15u), float((q >> 4u) & 15u), float((q >> 8u) & 15u), float((q >> 12u) & 15u)), sc, bi);
                    float4 v1 = fma(float4(float((q >> 16u) & 15u), float((q >> 20u) & 15u), float((q >> 24u) & 15u), float((q >> 28u) & 15u)), sc, bi);
                    dw[0] = fpi_f4_to_h4_ns(v0); dw[1] = fpi_f4_to_h4_ns(v1);
                }
            } else {
                dw[0] = half4(0.0h); dw[1] = half4(0.0h);
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FPI_M3_64X64_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FPI_M3_64X64_EPILOGUE(1.0f, p.p2 != 0u, bias);
}

/* 1A-6. Metal 3 Fused Gate+Up+Act BF16/FP16 BM=32 x BN=32 x BK=32 (7,680 B <= 8 KiB -> 4 TGs/core on M1/M2!) */
kernel void be_m3_fpi_fp_fgu_h8x8_32x32(
    device const uint16_t *wg [[buffer(0)]],
    device const uint16_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant FpiDenseP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 40] __attribute__((aligned(16)));
    threadgroup half sG[32 * 40] __attribute__((aligned(16)));
    threadgroup half sU[32 * 40] __attribute__((aligned(16))); /* Total: 7,680 B <= 8,192 B (4 TGs/core!) */
    const uint n0 = tgid.x * 32u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    const bool is_fp16 = (FC_FPI_MODE == 1u);
    const uint tid = sg * 32u + lane;
    const uint lr = tid >> 2u, c8 = (tid & 3u) << 3u;
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    simdgroup_float8x8 g00(0.0f), g01(0.0f), g10(0.0f), g11(0.0f);
    simdgroup_float8x8 u00(0.0f), u01(0.0f), u10(0.0f), u11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        threadgroup half4 *dx = (threadgroup half4 *)(sX + lr * 40u + c8);
        if (m0 + lr < p.M) {
            device const float *xp = x + ulong(m0 + lr) * p.K + k0 + c8;
            dx[0] = fpi_f4_to_h4_ns(fpi_load_f4_safe(xp + 0u, k0 + c8 + 0u, p.K));
            dx[1] = fpi_f4_to_h4_ns(fpi_load_f4_safe(xp + 4u, k0 + c8 + 4u, p.K));
        } else { dx[0] = half4(0.0h); dx[1] = half4(0.0h); }

        threadgroup half4 *dg = (threadgroup half4 *)(sG + lr * 40u + c8);
        threadgroup half4 *du = (threadgroup half4 *)(sU + lr * 40u + c8);
        if (n0 + lr < p.N && k0 + c8 + 8u <= p.K) {
            device const uint16_t *gp = wg + ulong(n0 + lr) * p.K + k0 + c8;
            device const uint16_t *up = wu + ulong(n0 + lr) * p.K + k0 + c8;
            if (is_fp16) {
                dg[0] = half4(*(device const packed_half4 *)(gp + 0u));
                dg[1] = half4(*(device const packed_half4 *)(gp + 4u));
                du[0] = half4(*(device const packed_half4 *)(up + 0u));
                du[1] = half4(*(device const packed_half4 *)(up + 4u));
            } else {
                uint4 rg = uint4(*(device const packed_uint4 *)gp);
                uint4 ru = uint4(*(device const packed_uint4 *)up);
                dg[0] = fpi_f4_to_h4_ns(fpi_bf16x4(uint2(rg.x, rg.y)));
                dg[1] = fpi_f4_to_h4_ns(fpi_bf16x4(uint2(rg.z, rg.w)));
                du[0] = fpi_f4_to_h4_ns(fpi_bf16x4(uint2(ru.x, ru.y)));
                du[1] = fpi_f4_to_h4_ns(fpi_bf16x4(uint2(ru.z, ru.w)));
            }
        } else {
            dg[0] = half4(0.0h); dg[1] = half4(0.0h); du[0] = half4(0.0h); du[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mg0, mg1, mu0, mu1;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 40u + ks, 40u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 40u + ks, 40u);
            simdgroup_load(mg0, sG + (sg_n * 16u + 0u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_load(mg1, sG + (sg_n * 16u + 8u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_load(mu0, sU + (sg_n * 16u + 0u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_load(mu1, sU + (sg_n * 16u + 8u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_multiply_accumulate(g00, ma0, mg0, g00); simdgroup_multiply_accumulate(g01, ma0, mg1, g01);
            simdgroup_multiply_accumulate(g10, ma1, mg0, g10); simdgroup_multiply_accumulate(g11, ma1, mg1, g11);
            simdgroup_multiply_accumulate(u00, ma0, mu0, u00); simdgroup_multiply_accumulate(u01, ma0, mu1, u01);
            simdgroup_multiply_accumulate(u10, ma1, mu0, u10); simdgroup_multiply_accumulate(u11, ma1, mu1, u11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sGt = (threadgroup float *)sX;
    threadgroup float *sUt = (threadgroup float *)sG;
    #define FPI_M3_FGU_EMIT(GACC, UACC, OM, ON) do { \
        if ((OM) < p.M && (ON) < p.N) { \
            simdgroup_store((GACC), sGt + sg * 64u, 8u); \
            simdgroup_store((UACC), sUt + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint er = e >> 3u, ec = e & 7u; \
                if ((OM) + er < p.M && (ON) + ec < p.N) \
                    act[ulong((OM) + er) * p.N + (ON) + ec] = fpi_act_mul(sGt[sg * 64u + e], sUt[sg * 64u + e], p.p1); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)
    uint om0 = m0 + sg_m * 16u, on0 = n0 + sg_n * 16u;
    FPI_M3_FGU_EMIT(g00, u00, om0,      on0);
    FPI_M3_FGU_EMIT(g01, u01, om0,      on0 + 8u);
    FPI_M3_FGU_EMIT(g10, u10, om0 + 8u, on0);
    FPI_M3_FGU_EMIT(g11, u11, om0 + 8u, on0 + 8u);
    #undef FPI_M3_FGU_EMIT
}

#undef FPI_M3_64X64_DECL
#undef FPI_M3_64X64_LOAD_X
#undef FPI_M3_64X64_MMA
#undef FPI_M3_64X64_STORE_TILE
#undef FPI_M3_64X64_EPILOGUE

/* ============================================================================
 * 1B. Universal Coalesced M=1 GEMV & 0-ULP Bit-Exact M=2..16 Verify16
 *     For every format below, GEMV (M=1) and Verify16 (M=2..16) share the
 *     EXACT same per-lane decode, FMA tree, and simd_sum -> 0-ULP parity!
 *     Zero stack allocas (float4 a0..a3), zero TG SRAM (MaxT=1024!).
 * ============================================================================ */
inline void fpi_v16_emit_row(
    device float *y, device const float *bias,
    uint row, uint m0, uint m_cnt, uint N, bool has_bias, float post_sc, uint lane,
    float4 a0, float4 a1, float4 a2, float4 a3)
{
    float bv = has_bias ? bias[row] : 0.0f;
    if (0u < m_cnt) { float s = simd_sum(a0.x) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 0u) * N + row] = s; }
    if (1u < m_cnt) { float s = simd_sum(a0.y) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 1u) * N + row] = s; }
    if (2u < m_cnt) { float s = simd_sum(a0.z) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 2u) * N + row] = s; }
    if (3u < m_cnt) { float s = simd_sum(a0.w) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 3u) * N + row] = s; }
    if (4u < m_cnt) { float s = simd_sum(a1.x) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 4u) * N + row] = s; }
    if (5u < m_cnt) { float s = simd_sum(a1.y) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 5u) * N + row] = s; }
    if (6u < m_cnt) { float s = simd_sum(a1.z) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 6u) * N + row] = s; }
    if (7u < m_cnt) { float s = simd_sum(a1.w) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 7u) * N + row] = s; }
    if (m_cnt > 8u) {
        if (8u  < m_cnt) { float s = simd_sum(a2.x) * post_sc + bv; if (lane == 0u) y[ulong(m0 +  8u) * N + row] = s; }
        if (9u  < m_cnt) { float s = simd_sum(a2.y) * post_sc + bv; if (lane == 0u) y[ulong(m0 +  9u) * N + row] = s; }
        if (10u < m_cnt) { float s = simd_sum(a2.z) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 10u) * N + row] = s; }
        if (11u < m_cnt) { float s = simd_sum(a2.w) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 11u) * N + row] = s; }
        if (12u < m_cnt) { float s = simd_sum(a3.x) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 12u) * N + row] = s; }
        if (13u < m_cnt) { float s = simd_sum(a3.y) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 13u) * N + row] = s; }
        if (14u < m_cnt) { float s = simd_sum(a3.z) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 14u) * N + row] = s; }
        if (15u < m_cnt) { float s = simd_sum(a3.w) * post_sc + bv; if (lane == 0u) y[ulong(m0 + 15u) * N + row] = s; }
    }
}
#define FPI_V16_EMIT_ROW(ROW, M0, MCNT, N, HAS_BIAS, BIAS_BUF, POST_SC) \
    fpi_v16_emit_row(y, (BIAS_BUF), (ROW), (M0), (MCNT), (N), (HAS_BIAS), (POST_SC), lane, a0, a1, a2, a3)

/* 1B-1. BF16 & FP16 Coalesced M=1 GEMV (4 SGs=128t, 2 rows/SG, 128-bit uint4 loads = 8 elems/load!) */
kernel void be_m_fpi_fp_gemv_fast(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant FpiDenseP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    bool is_fp16 = (FC_FPI_MODE == 1u);
    uint k8 = p.K >> 3u;
    device const uint16_t *w0 = w + ulong(r0) * p.K;
    device const uint16_t *w1 = v1 ? (w + ulong(r1) * p.K) : w0;
    device const float *xr = x + ulong(m) * p.K;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint i = lane; i < k8; i += 32u) {
        uint c = i << 3u;
        float4 x0 = float4(*(device const packed_float4 *)(xr + c));
        float4 x1 = float4(*(device const packed_float4 *)(xr + c + 4u));
        #define FPI_FP_DOT8(WP, ACC) do { \
            if (is_fp16) { \
                float4 wv0 = float4(*(device const packed_half4 *)((WP) + c)); \
                float4 wv1 = float4(*(device const packed_half4 *)((WP) + c + 4u)); \
                (ACC) += dot(wv0, x0) + dot(wv1, x1); \
            } else { \
                uint4 raw = uint4(*(device const packed_uint4 *)((WP) + c)); \
                (ACC) += dot(fpi_bf16x4(uint2(raw.x, raw.y)), x0) + dot(fpi_bf16x4(uint2(raw.z, raw.w)), x1); \
            } \
        } while (0)
        FPI_FP_DOT8(w0, a0);
        if (v1) FPI_FP_DOT8(w1, a1);
        #undef FPI_FP_DOT8
    }
    /* Odd tail K % 8 != 0 */
    uint tail0 = k8 << 3u;
    if (tail0 + lane < p.K) {
        uint c = tail0 + lane;
        float xv = xr[c];
        a0 = fma(is_fp16 ? fpi_fp16(w0[c]) : fpi_bf16(w0[c]), xv, a0);
        if (v1) a1 = fma(is_fp16 ? fpi_fp16(w1[c]) : fpi_bf16(w1[c]), xv, a1);
    }
    float s0 = simd_sum(a0) + ((p.p2 != 0u) ? bias[r0] : 0.0f);
    float s1 = v1 ? (simd_sum(a1) + ((p.p2 != 0u) ? bias[r1] : 0.0f)) : 0.0f;
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = s0;
        if (v1) y[ulong(m) * p.N + r1] = s1;
    }
}

/* 1B-2. BF16 & FP16 Single-Weight-Walk BM=16 Verify16 (256T 8 rows/TG, 0 B TG SRAM GOLD, 0 barriers, L1-cached x, 0-ULP to M=1!) */
kernel void be_m_fpi_fp_verify16(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant FpiDenseP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m0 = tgid.y * 16u;
    if (m0 >= p.M || row >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);
    bool is_fp16 = (FC_FPI_MODE == 1u);
    uint k8 = p.K >> 3u;
    device const uint16_t *wr = w + ulong(row) * p.K;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    #define FPI_MAC_FP_D(RI, ACC) do { \
        device const float *_xr = x + ulong(m0 + (RI)) * p.K + c; \
        (ACC) += dot(wv0, float4(*(device const packed_float4 *)(_xr))) \
               + dot(wv1, float4(*(device const packed_float4 *)(_xr + 4u))); \
    } while (0)
    #define FPI_MAC_FP_DG(RI, ACC) do { if ((RI) < m_cnt) FPI_MAC_FP_D(RI, ACC); } while (0)

    if (m_cnt == 16u) {
        for (uint i = lane; i < k8; i += 32u) {
            uint c = i << 3u;
            float4 wv0, wv1;
            if (is_fp16) {
                wv0 = float4(*(device const packed_half4 *)(wr + c));
                wv1 = float4(*(device const packed_half4 *)(wr + c + 4u));
            } else {
                uint4 raw = uint4(*(device const packed_uint4 *)(wr + c));
                wv0 = fpi_bf16x4(uint2(raw.x, raw.y));
                wv1 = fpi_bf16x4(uint2(raw.z, raw.w));
            }
            FPI_MAC_FP_D(0u, a0.x);  FPI_MAC_FP_D(1u, a0.y);  FPI_MAC_FP_D(2u, a0.z);  FPI_MAC_FP_D(3u, a0.w);
            FPI_MAC_FP_D(4u, a1.x);  FPI_MAC_FP_D(5u, a1.y);  FPI_MAC_FP_D(6u, a1.z);  FPI_MAC_FP_D(7u, a1.w);
            FPI_MAC_FP_D(8u, a2.x);  FPI_MAC_FP_D(9u, a2.y);  FPI_MAC_FP_D(10u, a2.z); FPI_MAC_FP_D(11u, a2.w);
            FPI_MAC_FP_D(12u, a3.x); FPI_MAC_FP_D(13u, a3.y); FPI_MAC_FP_D(14u, a3.z); FPI_MAC_FP_D(15u, a3.w);
        }
    } else {
        for (uint i = lane; i < k8; i += 32u) {
            uint c = i << 3u;
            float4 wv0, wv1;
            if (is_fp16) {
                wv0 = float4(*(device const packed_half4 *)(wr + c));
                wv1 = float4(*(device const packed_half4 *)(wr + c + 4u));
            } else {
                uint4 raw = uint4(*(device const packed_uint4 *)(wr + c));
                wv0 = fpi_bf16x4(uint2(raw.x, raw.y));
                wv1 = fpi_bf16x4(uint2(raw.z, raw.w));
            }
            FPI_MAC_FP_DG(0u, a0.x); FPI_MAC_FP_DG(1u, a0.y); FPI_MAC_FP_DG(2u, a0.z); FPI_MAC_FP_DG(3u, a0.w);
            FPI_MAC_FP_DG(4u, a1.x); FPI_MAC_FP_DG(5u, a1.y); FPI_MAC_FP_DG(6u, a1.z); FPI_MAC_FP_DG(7u, a1.w);
            if (m_cnt > 8u) {
                FPI_MAC_FP_DG(8u, a2.x);  FPI_MAC_FP_DG(9u, a2.y);  FPI_MAC_FP_DG(10u, a2.z); FPI_MAC_FP_DG(11u, a2.w);
                FPI_MAC_FP_DG(12u, a3.x); FPI_MAC_FP_DG(13u, a3.y); FPI_MAC_FP_DG(14u, a3.z); FPI_MAC_FP_DG(15u, a3.w);
            }
        }
    }
    #undef FPI_MAC_FP_D
    #undef FPI_MAC_FP_DG
    uint tail0 = k8 << 3u;
    if (tail0 + lane < p.K) {
        uint c = tail0 + lane;
        float wv = is_fp16 ? fpi_fp16(wr[c]) : fpi_bf16(wr[c]);
        for (uint r = 0u; r < m_cnt; ++r) {
            float xv = x[ulong(m0 + r) * p.K + c];
            if (r == 0u) a0.x = fma(wv, xv, a0.x); else if (r == 1u) a0.y = fma(wv, xv, a0.y);
            else if (r == 2u) a0.z = fma(wv, xv, a0.z); else if (r == 3u) a0.w = fma(wv, xv, a0.w);
            else if (r == 4u) a1.x = fma(wv, xv, a1.x); else if (r == 5u) a1.y = fma(wv, xv, a1.y);
            else if (r == 6u) a1.z = fma(wv, xv, a1.z); else if (r == 7u) a1.w = fma(wv, xv, a1.w);
            else if (r == 8u) a2.x = fma(wv, xv, a2.x); else if (r == 9u) a2.y = fma(wv, xv, a2.y);
            else if (r == 10u) a2.z = fma(wv, xv, a2.z); else if (r == 11u) a2.w = fma(wv, xv, a2.w);
            else if (r == 12u) a3.x = fma(wv, xv, a3.x); else if (r == 13u) a3.y = fma(wv, xv, a3.y);
            else if (r == 14u) a3.z = fma(wv, xv, a3.z); else a3.w = fma(wv, xv, a3.w);
        }
    }
    FPI_V16_EMIT_ROW(row, m0, m_cnt, p.N, p.p2 != 0u, bias, 1.0f);
}

/* 1B-3. BF16 & FP16 Fused Gate+Up+Act GEMV (M=1..16) */
kernel void be_m_fpi_fp_fgu_fast(
    device const uint16_t *wg [[buffer(0)]],
    device const uint16_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant FpiDenseP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    bool is_fp16 = (FC_FPI_MODE == 1u);
    uint k8 = p.K >> 3u;
    device const uint16_t *gr = wg + ulong(row) * p.K;
    device const uint16_t *ur = wu + ulong(row) * p.K;
    device const float *xr = x + ulong(m) * p.K;
    float ag = 0.0f, au = 0.0f;
    for (uint i = lane; i < k8; i += 32u) {
        uint c = i << 3u;
        float4 x0 = float4(*(device const packed_float4 *)(xr + c));
        float4 x1 = float4(*(device const packed_float4 *)(xr + c + 4u));
        if (is_fp16) {
            ag += dot(float4(*(device const packed_half4 *)(gr + c)), x0) + dot(float4(*(device const packed_half4 *)(gr + c + 4u)), x1);
            au += dot(float4(*(device const packed_half4 *)(ur + c)), x0) + dot(float4(*(device const packed_half4 *)(ur + c + 4u)), x1);
        } else {
            uint4 rg = uint4(*(device const packed_uint4 *)(gr + c));
            uint4 ru = uint4(*(device const packed_uint4 *)(ur + c));
            ag += dot(fpi_bf16x4(uint2(rg.x, rg.y)), x0) + dot(fpi_bf16x4(uint2(rg.z, rg.w)), x1);
            au += dot(fpi_bf16x4(uint2(ru.x, ru.y)), x0) + dot(fpi_bf16x4(uint2(ru.z, ru.w)), x1);
        }
    }
    uint tail0 = k8 << 3u;
    if (tail0 + lane < p.K) {
        uint c = tail0 + lane;
        float xv = xr[c];
        ag = fma(is_fp16 ? fpi_fp16(gr[c]) : fpi_bf16(gr[c]), xv, ag);
        au = fma(is_fp16 ? fpi_fp16(ur[c]) : fpi_bf16(ur[c]), xv, au);
    }
    float gs = simd_sum(ag), us = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = fpi_act_mul(gs, us, p.p1);
}

/* 1B-4. FP8 (E4M3/E5M2) & MXFP8 (g32 UE8M0) M=1 GEMV & 0-ULP BM=16 Verify16
 *       FC_FPI_MODE: 0=FP8_E4M3, 1=FP8_E5M2, 2=MXFP8 */
kernel void be_m_fpi_fp8_gemv_fast(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant FpiDenseP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    const bool is_mx = (FC_FPI_MODE == 2u);
    const bool is_e5m2 = (FC_FPI_MODE == 1u);
    const uint bn = is_mx ? 1u : max(1u, p.p0);
    const uint bk = is_mx ? 32u : ((p.p1 > 0u) ? p.p1 : p.K);
    const bool bk_p2 = ((bk & (bk - 1u)) == 0u);
    const uint bk_sh = bk_p2 ? ctz(bk) : 0u;
    const uint gpr = (p.K + bk - 1u) / bk;
    const uint k16 = p.K >> 4u;
    device const uint8_t *w0 = w + ulong(r0) * p.K;
    device const uint8_t *w1 = v1 ? (w + ulong(r1) * p.K) : w0;
    device const float *sf0 = !is_mx ? (((device const float *)s) + ulong(r0 / bn) * gpr) : nullptr;
    device const float *sf1 = (!is_mx && v1) ? (((device const float *)s) + ulong(r1 / bn) * gpr) : sf0;
    device const uint8_t *sm0 = is_mx ? (s + ulong(r0) * gpr) : nullptr;
    device const uint8_t *sm1 = (is_mx && v1) ? (s + ulong(r1) * gpr) : sm0;
    device const float *xr = x + ulong(m) * p.K;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint i = lane; i < k16; i += 32u) {
        uint c = i << 4u;
        float4 x0 = float4(*(device const packed_float4 *)(xr + c + 0u));
        float4 x1 = float4(*(device const packed_float4 *)(xr + c + 4u));
        float4 x2 = float4(*(device const packed_float4 *)(xr + c + 8u));
        float4 x3 = float4(*(device const packed_float4 *)(xr + c + 12u));
        uint g = bk_p2 ? (c >> bk_sh) : (c / bk);
        #define FPI_FP8_DOT16(WP, SF, SM, ACC) do { \
            uint4 q = uint4(*(device const packed_uint4 *)((WP) + c)); \
            float sc = is_mx ? fpi_ue8m0_ns((SM)[g]) : (SF)[g]; \
            float d = dot(fpi_fp8_dec4_ns(q.x, is_e5m2), x0) + dot(fpi_fp8_dec4_ns(q.y, is_e5m2), x1) \
                    + dot(fpi_fp8_dec4_ns(q.z, is_e5m2), x2) + dot(fpi_fp8_dec4_ns(q.w, is_e5m2), x3); \
            (ACC) = fma(d, sc, (ACC)); \
        } while (0)
        FPI_FP8_DOT16(w0, sf0, sm0, a0);
        if (v1) FPI_FP8_DOT16(w1, sf1, sm1, a1);
        #undef FPI_FP8_DOT16
    }
    uint tail0 = k16 << 4u;
    if (tail0 + lane < p.K) {
        uint c = tail0 + lane;
        uint g = bk_p2 ? (c >> bk_sh) : (c / bk);
        float xv = xr[c];
        float sc0 = is_mx ? fpi_ue8m0_ns(sm0[g]) : sf0[g];
        a0 = fma((is_e5m2 ? fpi_fp8_e5m2_ns(w0[c]) : fpi_fp8_e4m3_ns(w0[c])) * sc0, xv, a0);
        if (v1) {
            float sc1 = is_mx ? fpi_ue8m0_ns(sm1[g]) : sf1[g];
            a1 = fma((is_e5m2 ? fpi_fp8_e5m2_ns(w1[c]) : fpi_fp8_e4m3_ns(w1[c])) * sc1, xv, a1);
        }
    }
    float s0 = simd_sum(a0) + ((p.p2 != 0u) ? bias[r0] : 0.0f);
    float s1 = v1 ? (simd_sum(a1) + ((p.p2 != 0u) ? bias[r1] : 0.0f)) : 0.0f;
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = s0;
        if (v1) y[ulong(m) * p.N + r1] = s1;
    }
}

kernel void be_m_fpi_fp8_verify16(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant FpiDenseP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m0 = tgid.y * 16u;
    if (m0 >= p.M || row >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);
    const bool is_mx = (FC_FPI_MODE == 2u);
    const bool is_e5m2 = (FC_FPI_MODE == 1u);
    const uint bn = is_mx ? 1u : max(1u, p.p0);
    const uint bk = is_mx ? 32u : ((p.p1 > 0u) ? p.p1 : p.K);
    const bool bk_p2 = ((bk & (bk - 1u)) == 0u);
    const uint bk_sh = bk_p2 ? ctz(bk) : 0u;
    const uint gpr = (p.K + bk - 1u) / bk;
    const uint k16 = p.K >> 4u;
    device const uint8_t *wr = w + ulong(row) * p.K;
    device const float *sf = !is_mx ? (((device const float *)s) + ulong(row / bn) * gpr) : nullptr;
    device const uint8_t *sm = is_mx ? (s + ulong(row) * gpr) : nullptr;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    #define FPI_MAC_FP8_D(RI, ACC) do { \
        device const float *_xr = x + ulong(m0 + (RI)) * p.K + c; \
        float _d = dot(wv0, float4(*(device const packed_float4 *)(_xr + 0u))) \
                 + dot(wv1, float4(*(device const packed_float4 *)(_xr + 4u))) \
                 + dot(wv2, float4(*(device const packed_float4 *)(_xr + 8u))) \
                 + dot(wv3, float4(*(device const packed_float4 *)(_xr + 12u))); \
        (ACC) = fma(_d, sc, (ACC)); \
    } while (0)
    #define FPI_MAC_FP8_DG(RI, ACC) do { if ((RI) < m_cnt) FPI_MAC_FP8_D(RI, ACC); } while (0)

    if (m_cnt == 16u) {
        for (uint i = lane; i < k16; i += 32u) {
            uint c = i << 4u;
            uint g = bk_p2 ? (c >> bk_sh) : (c / bk);
            uint4 q = uint4(*(device const packed_uint4 *)(wr + c));
            float sc = is_mx ? fpi_ue8m0_ns(sm[g]) : sf[g];
            float4 wv0 = fpi_fp8_dec4_ns(q.x, is_e5m2), wv1 = fpi_fp8_dec4_ns(q.y, is_e5m2);
            float4 wv2 = fpi_fp8_dec4_ns(q.z, is_e5m2), wv3 = fpi_fp8_dec4_ns(q.w, is_e5m2);
            FPI_MAC_FP8_D(0u, a0.x);  FPI_MAC_FP8_D(1u, a0.y);  FPI_MAC_FP8_D(2u, a0.z);  FPI_MAC_FP8_D(3u, a0.w);
            FPI_MAC_FP8_D(4u, a1.x);  FPI_MAC_FP8_D(5u, a1.y);  FPI_MAC_FP8_D(6u, a1.z);  FPI_MAC_FP8_D(7u, a1.w);
            FPI_MAC_FP8_D(8u, a2.x);  FPI_MAC_FP8_D(9u, a2.y);  FPI_MAC_FP8_D(10u, a2.z); FPI_MAC_FP8_D(11u, a2.w);
            FPI_MAC_FP8_D(12u, a3.x); FPI_MAC_FP8_D(13u, a3.y); FPI_MAC_FP8_D(14u, a3.z); FPI_MAC_FP8_D(15u, a3.w);
        }
    } else {
        for (uint i = lane; i < k16; i += 32u) {
            uint c = i << 4u;
            uint g = bk_p2 ? (c >> bk_sh) : (c / bk);
            uint4 q = uint4(*(device const packed_uint4 *)(wr + c));
            float sc = is_mx ? fpi_ue8m0_ns(sm[g]) : sf[g];
            float4 wv0 = fpi_fp8_dec4_ns(q.x, is_e5m2), wv1 = fpi_fp8_dec4_ns(q.y, is_e5m2);
            float4 wv2 = fpi_fp8_dec4_ns(q.z, is_e5m2), wv3 = fpi_fp8_dec4_ns(q.w, is_e5m2);
            FPI_MAC_FP8_DG(0u, a0.x); FPI_MAC_FP8_DG(1u, a0.y); FPI_MAC_FP8_DG(2u, a0.z); FPI_MAC_FP8_DG(3u, a0.w);
            FPI_MAC_FP8_DG(4u, a1.x); FPI_MAC_FP8_DG(5u, a1.y); FPI_MAC_FP8_DG(6u, a1.z); FPI_MAC_FP8_DG(7u, a1.w);
            if (m_cnt > 8u) {
                FPI_MAC_FP8_DG(8u, a2.x);  FPI_MAC_FP8_DG(9u, a2.y);  FPI_MAC_FP8_DG(10u, a2.z); FPI_MAC_FP8_DG(11u, a2.w);
                FPI_MAC_FP8_DG(12u, a3.x); FPI_MAC_FP8_DG(13u, a3.y); FPI_MAC_FP8_DG(14u, a3.z); FPI_MAC_FP8_DG(15u, a3.w);
            }
        }
    }
    #undef FPI_MAC_FP8_D
    #undef FPI_MAC_FP8_DG
    uint tail0 = k16 << 4u;
    if (tail0 + lane < p.K) {
        uint c = tail0 + lane;
        uint g = bk_p2 ? (c >> bk_sh) : (c / bk);
        float sc = is_mx ? fpi_ue8m0_ns(sm[g]) : sf[g];
        float wv = (is_e5m2 ? fpi_fp8_e5m2_ns(wr[c]) : fpi_fp8_e4m3_ns(wr[c])) * sc;
        for (uint r = 0u; r < m_cnt; ++r) {
            float xv = x[ulong(m0 + r) * p.K + c];
            if (r == 0u) a0.x = fma(wv, xv, a0.x); else if (r == 1u) a0.y = fma(wv, xv, a0.y);
            else if (r == 2u) a0.z = fma(wv, xv, a0.z); else if (r == 3u) a0.w = fma(wv, xv, a0.w);
            else if (r == 4u) a1.x = fma(wv, xv, a1.x); else if (r == 5u) a1.y = fma(wv, xv, a1.y);
            else if (r == 6u) a1.z = fma(wv, xv, a1.z); else if (r == 7u) a1.w = fma(wv, xv, a1.w);
            else if (r == 8u) a2.x = fma(wv, xv, a2.x); else if (r == 9u) a2.y = fma(wv, xv, a2.y);
            else if (r == 10u) a2.z = fma(wv, xv, a2.z); else if (r == 11u) a2.w = fma(wv, xv, a2.w);
            else if (r == 12u) a3.x = fma(wv, xv, a3.x); else if (r == 13u) a3.y = fma(wv, xv, a3.y);
            else if (r == 14u) a3.z = fma(wv, xv, a3.z); else a3.w = fma(wv, xv, a3.w);
        }
    }
    FPI_V16_EMIT_ROW(row, m0, m_cnt, p.N, p.p2 != 0u, bias, 1.0f);
}

/* 1B-5. MXFP4 / NVFP4 BM=16 Verify16 (256T 8 rows/TG, 0 B TG SRAM GOLD, 0 barriers, L1-cached x, 0-ULP M=1..16!) */
kernel void be_m_fpi_fp4_verify16(
    device const uint *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant FpiDenseP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m0 = tgid.y * 16u;
    if (m0 >= p.M || row >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);
    const bool is_nv = (FC_FPI_MODE == 1u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint k16 = p.K >> 4u;
    device const uint *wr = w + ulong(row) * (p.K >> 3u);
    device const uint8_t *sr = s + ulong(row) * gpr;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    if (m_cnt == 1u) {
        device const float *xr = x + ulong(m0) * p.K;
        for (uint i = lane; i < k16; i += 32u) {
            uint c = i << 4u;
            uint2 q = uint2(*(device const packed_uint2 *)(wr + (i << 1u)));
            float sc = is_nv ? fpi_fp8_e4m3_ns(sr[i]) : fpi_ue8m0_ns(sr[i >> 1u]);
            float4 w0 = fpi_e2m1x4_f4(q.x), w1 = fpi_e2m1x4_f4(q.x >> 16u);
            float4 w2 = fpi_e2m1x4_f4(q.y), w3 = fpi_e2m1x4_f4(q.y >> 16u);
            float d = dot(w0, float4(*(device const packed_float4 *)(xr + c + 0u)))
                    + dot(w1, float4(*(device const packed_float4 *)(xr + c + 4u)))
                    + dot(w2, float4(*(device const packed_float4 *)(xr + c + 8u)))
                    + dot(w3, float4(*(device const packed_float4 *)(xr + c + 12u)));
            a0.x = fma(d, sc, a0.x);
        }
        FPI_V16_EMIT_ROW(row, m0, 1u, p.N, p.p2 != 0u, bias, p.gm);
        return;
    }

    #define FPI_MAC_FP4_D(RI, ACC) do { \
        device const float *_xr = x + ulong(m0 + (RI)) * p.K + c; \
        float _d = dot(w0, float4(*(device const packed_float4 *)(_xr + 0u))) \
                 + dot(w1, float4(*(device const packed_float4 *)(_xr + 4u))) \
                 + dot(w2, float4(*(device const packed_float4 *)(_xr + 8u))) \
                 + dot(w3, float4(*(device const packed_float4 *)(_xr + 12u))); \
        (ACC) = fma(_d, sc, (ACC)); \
    } while (0)
    #define FPI_MAC_FP4_DG(RI, ACC) do { if ((RI) < m_cnt) FPI_MAC_FP4_D(RI, ACC); } while (0)

    if (m_cnt == 16u) {
        for (uint i = lane; i < k16; i += 32u) {
            uint c = i << 4u;
            uint2 q = uint2(*(device const packed_uint2 *)(wr + (i << 1u)));
            float sc = is_nv ? fpi_fp8_e4m3_ns(sr[i]) : fpi_ue8m0_ns(sr[i >> 1u]);
            float4 w0 = fpi_e2m1x4_f4(q.x), w1 = fpi_e2m1x4_f4(q.x >> 16u);
            float4 w2 = fpi_e2m1x4_f4(q.y), w3 = fpi_e2m1x4_f4(q.y >> 16u);
            FPI_MAC_FP4_D(0u, a0.x);  FPI_MAC_FP4_D(1u, a0.y);  FPI_MAC_FP4_D(2u, a0.z);  FPI_MAC_FP4_D(3u, a0.w);
            FPI_MAC_FP4_D(4u, a1.x);  FPI_MAC_FP4_D(5u, a1.y);  FPI_MAC_FP4_D(6u, a1.z);  FPI_MAC_FP4_D(7u, a1.w);
            FPI_MAC_FP4_D(8u, a2.x);  FPI_MAC_FP4_D(9u, a2.y);  FPI_MAC_FP4_D(10u, a2.z); FPI_MAC_FP4_D(11u, a2.w);
            FPI_MAC_FP4_D(12u, a3.x); FPI_MAC_FP4_D(13u, a3.y); FPI_MAC_FP4_D(14u, a3.z); FPI_MAC_FP4_D(15u, a3.w);
        }
    } else {
        for (uint i = lane; i < k16; i += 32u) {
            uint c = i << 4u;
            uint2 q = uint2(*(device const packed_uint2 *)(wr + (i << 1u)));
            float sc = is_nv ? fpi_fp8_e4m3_ns(sr[i]) : fpi_ue8m0_ns(sr[i >> 1u]);
            float4 w0 = fpi_e2m1x4_f4(q.x), w1 = fpi_e2m1x4_f4(q.x >> 16u);
            float4 w2 = fpi_e2m1x4_f4(q.y), w3 = fpi_e2m1x4_f4(q.y >> 16u);
            FPI_MAC_FP4_DG(0u, a0.x); FPI_MAC_FP4_DG(1u, a0.y); FPI_MAC_FP4_DG(2u, a0.z); FPI_MAC_FP4_DG(3u, a0.w);
            FPI_MAC_FP4_DG(4u, a1.x); FPI_MAC_FP4_DG(5u, a1.y); FPI_MAC_FP4_DG(6u, a1.z); FPI_MAC_FP4_DG(7u, a1.w);
            if (m_cnt > 8u) {
                FPI_MAC_FP4_DG(8u, a2.x);  FPI_MAC_FP4_DG(9u, a2.y);  FPI_MAC_FP4_DG(10u, a2.z); FPI_MAC_FP4_DG(11u, a2.w);
                FPI_MAC_FP4_DG(12u, a3.x); FPI_MAC_FP4_DG(13u, a3.y); FPI_MAC_FP4_DG(14u, a3.z); FPI_MAC_FP4_DG(15u, a3.w);
            }
        }
    }
    #undef FPI_MAC_FP4_D
    #undef FPI_MAC_FP4_DG
    FPI_V16_EMIT_ROW(row, m0, m_cnt, p.N, p.p2 != 0u, bias, p.gm);
}

/* 1B-6. Base INT8 (W8A8/W8A16 direct int8_t & group-scaled u8+128) M=1 GEMV & 0-ULP Verify16
 *       FC_FPI_MODE: 0=direct int8_t + per-row F32 scale, 1=u8+128 + BF16 group scale/bias */
kernel void be_m_fpi_int8_gemv_fast(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant FpiDenseP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    const bool is_grp = (FC_FPI_MODE == 1u);
    const uint gsh = p.p1;
    const uint gpr = is_grp ? (p.K >> gsh) : 1u;
    const uint k16 = p.K >> 4u;
    device const uint8_t *w0 = w + ulong(r0) * p.K;
    device const uint8_t *w1 = v1 ? (w + ulong(r1) * p.K) : w0;
    device const float *xr = x + ulong(m) * p.K;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint i = lane; i < k16; i += 32u) {
        uint c = i << 4u;
        float4 x0 = float4(*(device const packed_float4 *)(xr + c + 0u));
        float4 x1 = float4(*(device const packed_float4 *)(xr + c + 4u));
        float4 x2 = float4(*(device const packed_float4 *)(xr + c + 8u));
        float4 x3 = float4(*(device const packed_float4 *)(xr + c + 12u));
        #define FPI_I8_DOT16(WP, ROW, ACC) do { \
            uint4 q = uint4(*(device const packed_uint4 *)((WP) + c)); \
            float4 wv0 = is_grp ? float4(as_type<uchar4>(q.x)) : float4(as_type<char4>(q.x)); \
            float4 wv1 = is_grp ? float4(as_type<uchar4>(q.y)) : float4(as_type<char4>(q.y)); \
            float4 wv2 = is_grp ? float4(as_type<uchar4>(q.z)) : float4(as_type<char4>(q.z)); \
            float4 wv3 = is_grp ? float4(as_type<uchar4>(q.w)) : float4(as_type<char4>(q.w)); \
            if (is_grp) { \
                uint g = c >> gsh; \
                float sc = fpi_bf16(((device const uint16_t *)s)[ulong(ROW) * gpr + g]); \
                float bi = fpi_bf16(b[ulong(ROW) * gpr + g]); \
                wv0 = fma(wv0, sc, bi); wv1 = fma(wv1, sc, bi); \
                wv2 = fma(wv2, sc, bi); wv3 = fma(wv3, sc, bi); \
            } \
            (ACC) += dot(wv0, x0) + dot(wv1, x1) + dot(wv2, x2) + dot(wv3, x3); \
        } while (0)
        FPI_I8_DOT16(w0, r0, a0);
        if (v1) FPI_I8_DOT16(w1, r1, a1);
        #undef FPI_I8_DOT16
    }
    float psc0 = !is_grp ? (((device const float *)s)[r0]) : 1.0f;
    float psc1 = (!is_grp && v1) ? (((device const float *)s)[r1]) : 1.0f;
    float s0 = simd_sum(a0) * psc0 + ((p.p2 != 0u) ? bias[r0] : 0.0f);
    float s1 = v1 ? (simd_sum(a1) * psc1 + ((p.p2 != 0u) ? bias[r1] : 0.0f)) : 0.0f;
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = s0;
        if (v1) y[ulong(m) * p.N + r1] = s1;
    }
}

kernel void be_m_fpi_int8_verify16(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant FpiDenseP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m0 = tgid.y * 16u;
    if (m0 >= p.M || row >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);
    const bool is_grp = (FC_FPI_MODE == 1u);
    const uint gsh = p.p1;
    const uint gpr = is_grp ? (p.K >> gsh) : 1u;
    const uint k16 = p.K >> 4u;
    device const uint8_t *wr = w + ulong(row) * p.K;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    #define FPI_MAC_I8_D(RI, ACC) do { \
        device const float *_xr = x + ulong(m0 + (RI)) * p.K + c; \
        (ACC) += dot(wv0, float4(*(device const packed_float4 *)(_xr + 0u))) \
               + dot(wv1, float4(*(device const packed_float4 *)(_xr + 4u))) \
               + dot(wv2, float4(*(device const packed_float4 *)(_xr + 8u))) \
               + dot(wv3, float4(*(device const packed_float4 *)(_xr + 12u))); \
    } while (0)
    #define FPI_MAC_I8_DG(RI, ACC) do { if ((RI) < m_cnt) FPI_MAC_I8_D(RI, ACC); } while (0)

    if (m_cnt == 16u) {
        for (uint i = lane; i < k16; i += 32u) {
            uint c = i << 4u;
            uint4 q = uint4(*(device const packed_uint4 *)(wr + c));
            float4 wv0 = is_grp ? float4(as_type<uchar4>(q.x)) : float4(as_type<char4>(q.x));
            float4 wv1 = is_grp ? float4(as_type<uchar4>(q.y)) : float4(as_type<char4>(q.y));
            float4 wv2 = is_grp ? float4(as_type<uchar4>(q.z)) : float4(as_type<char4>(q.z));
            float4 wv3 = is_grp ? float4(as_type<uchar4>(q.w)) : float4(as_type<char4>(q.w));
            if (is_grp) {
                float sc = fpi_bf16(((device const uint16_t *)s)[ulong(row) * gpr + (c >> gsh)]);
                float bi = fpi_bf16(b[ulong(row) * gpr + (c >> gsh)]);
                wv0 = fma(wv0, sc, bi); wv1 = fma(wv1, sc, bi);
                wv2 = fma(wv2, sc, bi); wv3 = fma(wv3, sc, bi);
            }
            FPI_MAC_I8_D(0u, a0.x);  FPI_MAC_I8_D(1u, a0.y);  FPI_MAC_I8_D(2u, a0.z);  FPI_MAC_I8_D(3u, a0.w);
            FPI_MAC_I8_D(4u, a1.x);  FPI_MAC_I8_D(5u, a1.y);  FPI_MAC_I8_D(6u, a1.z);  FPI_MAC_I8_D(7u, a1.w);
            FPI_MAC_I8_D(8u, a2.x);  FPI_MAC_I8_D(9u, a2.y);  FPI_MAC_I8_D(10u, a2.z); FPI_MAC_I8_D(11u, a2.w);
            FPI_MAC_I8_D(12u, a3.x); FPI_MAC_I8_D(13u, a3.y); FPI_MAC_I8_D(14u, a3.z); FPI_MAC_I8_D(15u, a3.w);
        }
    } else {
        for (uint i = lane; i < k16; i += 32u) {
            uint c = i << 4u;
            uint4 q = uint4(*(device const packed_uint4 *)(wr + c));
            float4 wv0 = is_grp ? float4(as_type<uchar4>(q.x)) : float4(as_type<char4>(q.x));
            float4 wv1 = is_grp ? float4(as_type<uchar4>(q.y)) : float4(as_type<char4>(q.y));
            float4 wv2 = is_grp ? float4(as_type<uchar4>(q.z)) : float4(as_type<char4>(q.z));
            float4 wv3 = is_grp ? float4(as_type<uchar4>(q.w)) : float4(as_type<char4>(q.w));
            if (is_grp) {
                float sc = fpi_bf16(((device const uint16_t *)s)[ulong(row) * gpr + (c >> gsh)]);
                float bi = fpi_bf16(b[ulong(row) * gpr + (c >> gsh)]);
                wv0 = fma(wv0, sc, bi); wv1 = fma(wv1, sc, bi);
                wv2 = fma(wv2, sc, bi); wv3 = fma(wv3, sc, bi);
            }
            FPI_MAC_I8_DG(0u, a0.x); FPI_MAC_I8_DG(1u, a0.y); FPI_MAC_I8_DG(2u, a0.z); FPI_MAC_I8_DG(3u, a0.w);
            FPI_MAC_I8_DG(4u, a1.x); FPI_MAC_I8_DG(5u, a1.y); FPI_MAC_I8_DG(6u, a1.z); FPI_MAC_I8_DG(7u, a1.w);
            if (m_cnt > 8u) {
                FPI_MAC_I8_DG(8u, a2.x);  FPI_MAC_I8_DG(9u, a2.y);  FPI_MAC_I8_DG(10u, a2.z); FPI_MAC_I8_DG(11u, a2.w);
                FPI_MAC_I8_DG(12u, a3.x); FPI_MAC_I8_DG(13u, a3.y); FPI_MAC_I8_DG(14u, a3.z); FPI_MAC_I8_DG(15u, a3.w);
            }
        }
    }
    #undef FPI_MAC_I8_D
    #undef FPI_MAC_I8_DG
    float psc = !is_grp ? (((device const float *)s)[row]) : 1.0f;
    FPI_V16_EMIT_ROW(row, m0, m_cnt, p.N, p.p2 != 0u, bias, psc);
}

/* 1B-7. Base INT4 (AWQ/GPTQ/Compressed-Tensors W4A16) & NF4 M=1 GEMV & 0-ULP BM=16 Verify16
 *       FC_FPI_MODE: 0=INT4 W4A16 (u32 nibbles + BF16 s/b), 1=NF4 (u32 nibbles + BF16 absmax + float[16] lut) */
kernel void be_m_fpi_int4_nf4_gemv_fast(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint8_t *b_or_lut [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant FpiDenseP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    const bool is_nf4 = (FC_FPI_MODE == 1u);
    const uint wpr = p.K >> 3u;
    const uint gsh = p.p1;
    const uint gpr = p.K >> gsh;
    const uint k16 = p.K >> 4u;
    device const uint *w0 = w + ulong(r0) * wpr;
    device const uint *w1 = v1 ? (w + ulong(r1) * wpr) : w0;
    device const float *lut = (device const float *)b_or_lut;
    device const uint16_t *bi_p = (device const uint16_t *)b_or_lut;
    device const float *xr = x + ulong(m) * p.K;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint i = lane; i < k16; i += 32u) {
        uint c = i << 4u;
        float4 x0 = float4(*(device const packed_float4 *)(xr + c + 0u));
        float4 x1 = float4(*(device const packed_float4 *)(xr + c + 4u));
        float4 x2 = float4(*(device const packed_float4 *)(xr + c + 8u));
        float4 x3 = float4(*(device const packed_float4 *)(xr + c + 12u));
        #define FPI_I4_DOT16(WP, ROW, ACC) do { \
            uint2 q = uint2(*(device const packed_uint2 *)((WP) + (i << 1u))); \
            uint g = c >> gsh; \
            float sc = fpi_bf16(s[ulong(ROW) * gpr + g]); \
            if (is_nf4) { \
                float4 wv0 = float4(lut[q.x & 15u], lut[(q.x >> 4u) & 15u], lut[(q.x >> 8u) & 15u], lut[(q.x >> 12u) & 15u]) * sc; \
                float4 wv1 = float4(lut[(q.x >> 16u) & 15u], lut[(q.x >> 20u) & 15u], lut[(q.x >> 24u) & 15u], lut[(q.x >> 28u) & 15u]) * sc; \
                float4 wv2 = float4(lut[q.y & 15u], lut[(q.y >> 4u) & 15u], lut[(q.y >> 8u) & 15u], lut[(q.y >> 12u) & 15u]) * sc; \
                float4 wv3 = float4(lut[(q.y >> 16u) & 15u], lut[(q.y >> 20u) & 15u], lut[(q.y >> 24u) & 15u], lut[(q.y >> 28u) & 15u]) * sc; \
                (ACC) += dot(wv0, x0) + dot(wv1, x1) + dot(wv2, x2) + dot(wv3, x3); \
            } else { \
                float bi = fpi_bf16(bi_p[ulong(ROW) * gpr + g]); \
                float4 wv0 = fma(float4(float(q.x & 15u), float((q.x >> 4u) & 15u), float((q.x >> 8u) & 15u), float((q.x >> 12u) & 15u)), sc, bi); \
                float4 wv1 = fma(float4(float((q.x >> 16u) & 15u), float((q.x >> 20u) & 15u), float((q.x >> 24u) & 15u), float((q.x >> 28u) & 15u)), sc, bi); \
                float4 wv2 = fma(float4(float(q.y & 15u), float((q.y >> 4u) & 15u), float((q.y >> 8u) & 15u), float((q.y >> 12u) & 15u)), sc, bi); \
                float4 wv3 = fma(float4(float((q.y >> 16u) & 15u), float((q.y >> 20u) & 15u), float((q.y >> 24u) & 15u), float((q.y >> 28u) & 15u)), sc, bi); \
                (ACC) += dot(wv0, x0) + dot(wv1, x1) + dot(wv2, x2) + dot(wv3, x3); \
            } \
        } while (0)
        FPI_I4_DOT16(w0, r0, a0);
        if (v1) FPI_I4_DOT16(w1, r1, a1);
        #undef FPI_I4_DOT16
    }
    float s0 = simd_sum(a0) + ((p.p2 != 0u) ? bias[r0] : 0.0f);
    float s1 = v1 ? (simd_sum(a1) + ((p.p2 != 0u) ? bias[r1] : 0.0f)) : 0.0f;
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = s0;
        if (v1) y[ulong(m) * p.N + r1] = s1;
    }
}

kernel void be_m_fpi_int4_nf4_verify16(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint8_t *b_or_lut [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant FpiDenseP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 8u + sg, m0 = tgid.y * 16u;
    if (m0 >= p.M || row >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);
    const bool is_nf4 = (FC_FPI_MODE == 1u);
    const uint wpr = p.K >> 3u;
    const uint gsh = p.p1;
    const uint gpr = p.K >> gsh;
    const uint k16 = p.K >> 4u;
    device const uint *wr = w + ulong(row) * wpr;
    device const float *lut = (device const float *)b_or_lut;
    device const uint16_t *bi_p = (device const uint16_t *)b_or_lut;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    #define FPI_MAC_I4_D(RI, ACC) do { \
        device const float *_xr = x + ulong(m0 + (RI)) * p.K + c; \
        (ACC) += dot(wv0, float4(*(device const packed_float4 *)(_xr + 0u))) \
               + dot(wv1, float4(*(device const packed_float4 *)(_xr + 4u))) \
               + dot(wv2, float4(*(device const packed_float4 *)(_xr + 8u))) \
               + dot(wv3, float4(*(device const packed_float4 *)(_xr + 12u))); \
    } while (0)
    #define FPI_MAC_I4_DG(RI, ACC) do { if ((RI) < m_cnt) FPI_MAC_I4_D(RI, ACC); } while (0)

    if (m_cnt == 16u) {
        for (uint i = lane; i < k16; i += 32u) {
            uint c = i << 4u;
            uint2 q = uint2(*(device const packed_uint2 *)(wr + (i << 1u)));
            uint g = c >> gsh;
            float sc = fpi_bf16(s[ulong(row) * gpr + g]);
            float4 wv0, wv1, wv2, wv3;
            if (is_nf4) {
                wv0 = float4(lut[q.x & 15u], lut[(q.x >> 4u) & 15u], lut[(q.x >> 8u) & 15u], lut[(q.x >> 12u) & 15u]) * sc;
                wv1 = float4(lut[(q.x >> 16u) & 15u], lut[(q.x >> 20u) & 15u], lut[(q.x >> 24u) & 15u], lut[(q.x >> 28u) & 15u]) * sc;
                wv2 = float4(lut[q.y & 15u], lut[(q.y >> 4u) & 15u], lut[(q.y >> 8u) & 15u], lut[(q.y >> 12u) & 15u]) * sc;
                wv3 = float4(lut[(q.y >> 16u) & 15u], lut[(q.y >> 20u) & 15u], lut[(q.y >> 24u) & 15u], lut[(q.y >> 28u) & 15u]) * sc;
            } else {
                float bi = fpi_bf16(bi_p[ulong(row) * gpr + g]);
                wv0 = fma(float4(float(q.x & 15u), float((q.x >> 4u) & 15u), float((q.x >> 8u) & 15u), float((q.x >> 12u) & 15u)), sc, bi);
                wv1 = fma(float4(float((q.x >> 16u) & 15u), float((q.x >> 20u) & 15u), float((q.x >> 24u) & 15u), float((q.x >> 28u) & 15u)), sc, bi);
                wv2 = fma(float4(float(q.y & 15u), float((q.y >> 4u) & 15u), float((q.y >> 8u) & 15u), float((q.y >> 12u) & 15u)), sc, bi);
                wv3 = fma(float4(float((q.y >> 16u) & 15u), float((q.y >> 20u) & 15u), float((q.y >> 24u) & 15u), float((q.y >> 28u) & 15u)), sc, bi);
            }
            FPI_MAC_I4_D(0u, a0.x);  FPI_MAC_I4_D(1u, a0.y);  FPI_MAC_I4_D(2u, a0.z);  FPI_MAC_I4_D(3u, a0.w);
            FPI_MAC_I4_D(4u, a1.x);  FPI_MAC_I4_D(5u, a1.y);  FPI_MAC_I4_D(6u, a1.z);  FPI_MAC_I4_D(7u, a1.w);
            FPI_MAC_I4_D(8u, a2.x);  FPI_MAC_I4_D(9u, a2.y);  FPI_MAC_I4_D(10u, a2.z); FPI_MAC_I4_D(11u, a2.w);
            FPI_MAC_I4_D(12u, a3.x); FPI_MAC_I4_D(13u, a3.y); FPI_MAC_I4_D(14u, a3.z); FPI_MAC_I4_D(15u, a3.w);
        }
    } else {
        for (uint i = lane; i < k16; i += 32u) {
            uint c = i << 4u;
            uint2 q = uint2(*(device const packed_uint2 *)(wr + (i << 1u)));
            uint g = c >> gsh;
            float sc = fpi_bf16(s[ulong(row) * gpr + g]);
            float4 wv0, wv1, wv2, wv3;
            if (is_nf4) {
                wv0 = float4(lut[q.x & 15u], lut[(q.x >> 4u) & 15u], lut[(q.x >> 8u) & 15u], lut[(q.x >> 12u) & 15u]) * sc;
                wv1 = float4(lut[(q.x >> 16u) & 15u], lut[(q.x >> 20u) & 15u], lut[(q.x >> 24u) & 15u], lut[(q.x >> 28u) & 15u]) * sc;
                wv2 = float4(lut[q.y & 15u], lut[(q.y >> 4u) & 15u], lut[(q.y >> 8u) & 15u], lut[(q.y >> 12u) & 15u]) * sc;
                wv3 = float4(lut[(q.y >> 16u) & 15u], lut[(q.y >> 20u) & 15u], lut[(q.y >> 24u) & 15u], lut[(q.y >> 28u) & 15u]) * sc;
            } else {
                float bi = fpi_bf16(bi_p[ulong(row) * gpr + g]);
                wv0 = fma(float4(float(q.x & 15u), float((q.x >> 4u) & 15u), float((q.x >> 8u) & 15u), float((q.x >> 12u) & 15u)), sc, bi);
                wv1 = fma(float4(float((q.x >> 16u) & 15u), float((q.x >> 20u) & 15u), float((q.x >> 24u) & 15u), float((q.x >> 28u) & 15u)), sc, bi);
                wv2 = fma(float4(float(q.y & 15u), float((q.y >> 4u) & 15u), float((q.y >> 8u) & 15u), float((q.y >> 12u) & 15u)), sc, bi);
                wv3 = fma(float4(float((q.y >> 16u) & 15u), float((q.y >> 20u) & 15u), float((q.y >> 24u) & 15u), float((q.y >> 28u) & 15u)), sc, bi);
            }
            FPI_MAC_I4_DG(0u, a0.x); FPI_MAC_I4_DG(1u, a0.y); FPI_MAC_I4_DG(2u, a0.z); FPI_MAC_I4_DG(3u, a0.w);
            FPI_MAC_I4_DG(4u, a1.x); FPI_MAC_I4_DG(5u, a1.y); FPI_MAC_I4_DG(6u, a1.z); FPI_MAC_I4_DG(7u, a1.w);
            if (m_cnt > 8u) {
                FPI_MAC_I4_DG(8u, a2.x);  FPI_MAC_I4_DG(9u, a2.y);  FPI_MAC_I4_DG(10u, a2.z); FPI_MAC_I4_DG(11u, a2.w);
                FPI_MAC_I4_DG(12u, a3.x); FPI_MAC_I4_DG(13u, a3.y); FPI_MAC_I4_DG(14u, a3.z); FPI_MAC_I4_DG(15u, a3.w);
            }
        }
    }
    #undef FPI_MAC_I4_D
    #undef FPI_MAC_I4_DG
    FPI_V16_EMIT_ROW(row, m0, m_cnt, p.N, p.p2 != 0u, bias, 1.0f);
}

#undef FPI_V16_EMIT_ROW
)MSL";

/* ============================================================================
 * PART 2: Metal 4.0 NAX/MPP 1-Pass Zero-b_nax_w MSL (Apple10 / M5+)
 *   - ZERO DRAM weight staging (b_nax_w eliminated across ALL Base FP & INT!)
 *   - Double-buffered 1-barrier K-64 loops (10.25 KiB - 12.0 KiB TG SRAM)
 *   - Direct L1-cached x_i8 / device bfloat / device half operands
 *   - 4-outlier KL-gated exact FP32 epilogue + strict bit-level NaN poisoning
 * ============================================================================ */
static const char *kMetalBaseFpIntNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint FC_FPI_MODE [[function_constant(0)]];
constant uint FC_FPI_SUB  [[function_constant(1)]];

struct FpiNaxP {
    uint M;
    uint N;
    uint K;
    uint p0;           /* blk_n / is_nv / gs / use_outliers */
    uint p1;           /* blk_k / gsh / act_kind / wpr */
    uint p2;           /* has_bias (bit0) | use_outliers (bit1) | u8_xor (bit2) */
    float gm;          /* global_mult */
    float gm1;         /* secondary mult */
};

struct FpiNaxMoeFp4P {
    uint tk;
    uint N;
    uint K;
    uint is_nv;
    uint ak;
    uint has_bias;
};

inline bool fpn_is_finite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}
inline float fpn_nan_f32() { return as_type<float>(0x7FC00000u); }
inline bfloat fpn_f32_to_bf16_ns(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return as_type<bfloat>(ushort(((u >> 16u) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u))));
    }
    return bfloat(x);
}
inline half fpn_f32_to_half_ns(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return ((u & 0x007FFFFFu) != 0u)
            ? as_type<half>(ushort(0x7E00u))
            : as_type<half>(ushort(((u >> 16u) & 0x8000u) | 0x7C00u));
    }
    return half(clamp(x, -65504.0f, 65504.0f));
}
inline float fpn_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline float fpn_fp8_e4m3_ns(uint8_t b) {
    uint mag = uint(b) & 0x7Fu;
    if (mag == 0x7Fu) return fpn_nan_f32();
    return float(as_type<half>(ushort((mag << 7u) | ((uint(b) & 0x80u) << 8u)))) * 256.0f;
}
inline float fpn_fp8_e5m2_ns(uint8_t b) { return float(as_type<half>(ushort(uint(b) << 8u))); }
inline float fpn_ue8m0_ns(uint8_t e) {
    if (e == 0xFFu) return fpn_nan_f32();
    return as_type<float>((e == 0u) ? 0x00400000u : (uint(e) << 23u));
}
inline float4 fpn_fp8_e4m3x4_ns(uint word) {
    ushort4 c = ushort4(word, word >> 8u, word >> 16u, word >> 24u) & ushort4(0xFFu);
    ushort4 m = c & ushort4(0x7Fu);
    ushort4 h = (m << 7u) | (((m + ushort4(1u)) >> 7u) << 14u) | ((c & ushort4(0x80u)) << 8u);
    return float4(as_type<half4>(h)) * 256.0f;
}
inline float4 fpn_fp8_e5m2x4_ns(uint word) {
    ushort4 c = ushort4(word, word >> 8u, word >> 16u, word >> 24u) & ushort4(0xFFu);
    return float4(as_type<half4>(c << 8u));
}
inline float4 fpn_e2m1x4_f4(uint u16) {
    ushort4 n = ushort4(u16, u16 >> 4u, u16 >> 8u, u16 >> 12u);
    ushort4 b = ((n & ushort4(7u)) << 9u) | ((n & ushort4(8u)) << 12u);
    return float4(as_type<half4>(b)) * 16384.0f;
}
inline float fpn_e2m1_nib(uint nib) {
    ushort b = ushort(((nib & 7u) << 9u) | ((nib & 8u) << 12u));
    return float(as_type<half>(b)) * 16384.0f;
}
inline uint fpn_f4_to_i8x4(float4 v, float inv_sc) {
    float4 q = clamp(rint(v * inv_sc), float4(-127.0f), float4(127.0f));
    return as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
}
inline float fpn_sig(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float fpn_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float t = clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
        return 0.5f * g * (1.0f + metal::precise::tanh(t)) * u;
    }
    if (ak == 2u) { float gc = min(g, 10.0f); return (gc * fpn_sig(gc)) * clamp(u, -10.0f, 10.0f); }
    if (ak == 3u) return min(g * fpn_sig(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) { float gc = min(g, 20.0f); return (gc * fpn_sig(gc)) * clamp(u, -20.0f, 20.0f); }
    if (ak == 5u) { float gc = min(g, 7.0f); return (gc * fpn_sig(1.702f * gc)) * (clamp(u, -7.0f, 7.0f) + 1.0f); }
    if (ak == 6u) { float r = max(g, 0.0f); return (r * r) * u; }
    return (g * fpn_sig(g)) * u;
}
inline short2 fpn_frag_coord(uint lane) {
    short qid = short(lane >> 2u);
    short fm  = (qid & 4) | short((lane >> 1u) & 3u);
    short fn  = ((qid & 2) | short(lane & 1u)) * 4;
    return short2(fn, fm);
}

/* ============================================================================
 * 2A. Activation Quantizers (0 B alloca, <= 16 KiB TG, strict IEEE NaN poison)
 * ============================================================================ */

/* Per-row exact INT8 + 4-outlier KL-gated quantizer (128t/row, 128 B GOLD TG, L1/L2 cached!) */
struct FpiQuantP { uint M; uint K; uint outlier_gate; uint _pad; };
kernel void be_m5_fpi_quant_x_row_kl(
    device const float *x [[buffer(0)]],
    device int8_t *xq [[buffer(1)]],
    device float *xsc [[buffer(2)]],
    device uint16_t *out_col [[buffer(3)]],
    device float *out_val [[buffer(4)]],
    constant FpiQuantP &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sg_max[4];
    threadgroup uint  sg_col[4];
    threadgroup float sg_sum[4];
    threadgroup uint  sg_fin[4];
    threadgroup float sg_pmax[2][4];
    threadgroup uint  sg_pcol[2][4];

    device const float *xr = x + ulong(row) * p.K;
    device int8_t *qr = xq + ulong(row) * p.K;
    const uint k4 = p.K >> 2u;
    const bool do_og = (p.outlier_gate != 0u) && (p.K <= 65534u);

    float lmax = 0.0f, lsum = 0.0f;
    uint lcol = 0u, lfin = 1u;
    for (uint c4 = tid; c4 < k4; c4 += 128u) {
        uint c = c4 << 2u;
        float4 v = float4(*(device const packed_float4 *)(xr + c));
        bool f4 = fpn_is_finite(v.x) && fpn_is_finite(v.y) && fpn_is_finite(v.z) && fpn_is_finite(v.w);
        lfin &= uint(f4);
        float a0 = fabs(v.x), a1 = fabs(v.y), a2 = fabs(v.z), a3 = fabs(v.w);
        if (do_og) {
            lsum += (a0 + a1) + (a2 + a3);
            if (a0 > lmax) { lmax = a0; lcol = c + 0u; }
            if (a1 > lmax) { lmax = a1; lcol = c + 1u; }
            if (a2 > lmax) { lmax = a2; lcol = c + 2u; }
            if (a3 > lmax) { lmax = a3; lcol = c + 3u; }
        } else {
            lmax = max(lmax, max(max(a0, a1), max(a2, a3)));
        }
    }
    /* Tail elements if K % 4 != 0 */
    uint tail0 = k4 << 2u;
    if (tid < (p.K - tail0)) {
        uint c = tail0 + tid;
        float v = xr[c];
        lfin &= uint(fpn_is_finite(v));
        float av = fabs(v);
        if (do_og) { lsum += av; if (av > lmax) { lmax = av; lcol = c; } }
        else lmax = max(lmax, av);
    }

    float sm = lmax;
    float sh1 = simd_shuffle_xor(sm, ushort(1)); sm = max(sm, sh1);
    float sh2 = simd_shuffle_xor(sm, ushort(2)); sm = max(sm, sh2);
    float sh4 = simd_shuffle_xor(sm, ushort(4)); sm = max(sm, sh4);
    float sh8 = simd_shuffle_xor(sm, ushort(8)); sm = max(sm, sh8);
    float sh16 = simd_shuffle_xor(sm, ushort(16)); sm = max(sm, sh16);

    uint fin_u = lfin;
    uint f1 = simd_shuffle_xor(fin_u, ushort(1)); fin_u &= f1;
    uint f2 = simd_shuffle_xor(fin_u, ushort(2)); fin_u &= f2;
    uint f4 = simd_shuffle_xor(fin_u, ushort(4)); fin_u &= f4;
    uint f8 = simd_shuffle_xor(fin_u, ushort(8)); fin_u &= f8;
    uint f16 = simd_shuffle_xor(fin_u, ushort(16)); fin_u &= f16;

    uint sc_l = do_og ? simd_min((lmax == sm) ? lcol : 0xFFFFFFFFu) : 0u;
    float ss_l = do_og ? simd_sum(lsum) : 0.0f;
    if (lane == 0u) { sg_max[sg] = sm; sg_fin[sg] = fin_u; sg_col[sg] = sc_l; sg_sum[sg] = ss_l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool all_fin = (sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3]) != 0u;
    float qmax = sg_max[0]; uint qcol0 = sg_col[0];
    if (sg_max[1] > qmax) { qmax = sg_max[1]; qcol0 = sg_col[1]; }
    if (sg_max[2] > qmax) { qmax = sg_max[2]; qcol0 = sg_col[2]; }
    if (sg_max[3] > qmax) { qmax = sg_max[3]; qcol0 = sg_col[3]; }
    float mean_abs = do_og ? ((sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]) / float(max(1u, p.K))) : 0.0f;

    uint oc0 = 0xFFFFu, oc1 = 0xFFFFu, oc2 = 0xFFFFu, oc3 = 0xFFFFu;
    float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;

    /* KL outlier peel (up to 4 extreme channels when max > 12 * mean_abs) */
    if (do_og && all_fin && qmax > 12.0f * mean_abs && qmax > 0.0f) {
        oc0 = qcol0;
        ov0 = xr[oc0];
        #pragma clang loop unroll(full)
        for (uint pass = 1u; pass <= 4u; ++pass) {
            const uint bank = pass & 1u;
            float pm = 0.0f; uint pc = 0u;
            for (uint c4 = tid; c4 < k4; c4 += 128u) {
                uint c = c4 << 2u;
                float4 v = float4(*(device const packed_float4 *)(xr + c));
                float a0 = ((c + 0u == oc0) || (c + 0u == oc1) || (c + 0u == oc2) || (c + 0u == oc3)) ? 0.0f : fabs(v.x);
                float a1 = ((c + 1u == oc0) || (c + 1u == oc1) || (c + 1u == oc2) || (c + 1u == oc3)) ? 0.0f : fabs(v.y);
                float a2 = ((c + 2u == oc0) || (c + 2u == oc1) || (c + 2u == oc2) || (c + 2u == oc3)) ? 0.0f : fabs(v.z);
                float a3 = ((c + 3u == oc0) || (c + 3u == oc1) || (c + 3u == oc2) || (c + 3u == oc3)) ? 0.0f : fabs(v.w);
                if (a0 > pm) { pm = a0; pc = c + 0u; }
                if (a1 > pm) { pm = a1; pc = c + 1u; }
                if (a2 > pm) { pm = a2; pc = c + 2u; }
                if (a3 > pm) { pm = a3; pc = c + 3u; }
            }
            float sm2 = pm;
            float s1 = simd_shuffle_xor(sm2, ushort(1)); sm2 = max(sm2, s1);
            float s2 = simd_shuffle_xor(sm2, ushort(2)); sm2 = max(sm2, s2);
            float s4 = simd_shuffle_xor(sm2, ushort(4)); sm2 = max(sm2, s4);
            float s8 = simd_shuffle_xor(sm2, ushort(8)); sm2 = max(sm2, s8);
            float s16 = simd_shuffle_xor(sm2, ushort(16)); sm2 = max(sm2, s16);
            uint sc2 = simd_min((pm == sm2) ? pc : 0xFFFFFFFFu);
            if (lane == 0u) { sg_pmax[bank][sg] = sm2; sg_pcol[bank][sg] = sc2; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gmx = sg_pmax[bank][0]; uint gcl = sg_pcol[bank][0];
            if (sg_pmax[bank][1] > gmx) { gmx = sg_pmax[bank][1]; gcl = sg_pcol[bank][1]; }
            if (sg_pmax[bank][2] > gmx) { gmx = sg_pmax[bank][2]; gcl = sg_pcol[bank][2]; }
            if (sg_pmax[bank][3] > gmx) { gmx = sg_pmax[bank][3]; gcl = sg_pcol[bank][3]; }
            qmax = gmx;
            if (pass < 4u && gmx > 12.0f * mean_abs && gmx > 0.0f) {
                if (pass == 1u) { oc1 = gcl; ov1 = xr[oc1]; }
                else if (pass == 2u) { oc2 = gcl; ov2 = xr[oc2]; }
                else { oc3 = gcl; ov3 = xr[oc3]; }
            } else {
                break;
            }
        }
    }

    float pre = (all_fin && qmax > 0.0f) ? ((qmax <= 1e-30f) ? 0x1p64f : ((qmax >= 1e30f) ? 0x1p-64f : 1.0f)) : 1.0f;
    float qmax_s = qmax * pre;
    float inv = (all_fin && qmax_s > 0.0f) ? (127.0f / qmax_s) : 0.0f;
    float sc_out = all_fin ? (qmax * (1.0f / 127.0f)) : fpn_nan_f32();

    for (uint c4 = tid; c4 < k4; c4 += 128u) {
        uint c = c4 << 2u;
        float4 v = float4(*(device const packed_float4 *)(xr + c));
        if (do_og) {
            if ((c + 0u == oc0) || (c + 0u == oc1) || (c + 0u == oc2) || (c + 0u == oc3)) v.x = 0.0f;
            if ((c + 1u == oc0) || (c + 1u == oc1) || (c + 1u == oc2) || (c + 1u == oc3)) v.y = 0.0f;
            if ((c + 2u == oc0) || (c + 2u == oc1) || (c + 2u == oc2) || (c + 2u == oc3)) v.z = 0.0f;
            if ((c + 3u == oc0) || (c + 3u == oc1) || (c + 3u == oc2) || (c + 3u == oc3)) v.w = 0.0f;
        }
        uint q4 = all_fin ? fpn_f4_to_i8x4(v * pre, inv) : 0u;
        *(device packed_char4 *)(qr + c) = as_type<char4>(q4);
    }
    if (tid < (p.K - tail0)) {
        uint c = tail0 + tid;
        float v = xr[c];
        if (do_og && ((c == oc0) || (c == oc1) || (c == oc2) || (c == oc3))) v = 0.0f;
        qr[c] = all_fin ? int8_t(clamp(rint((v * pre) * inv), -127.0f, 127.0f)) : int8_t(0);
    }
    if (tid == 0u) {
        xsc[row] = sc_out;
        if (p.outlier_gate != 0u) {
            ulong ob = ulong(row) * 4ul;
            out_col[ob + 0u] = uint16_t(oc0); out_col[ob + 1u] = uint16_t(oc1);
            out_col[ob + 2u] = uint16_t(oc2); out_col[ob + 3u] = uint16_t(oc3);
            out_val[ob + 0u] = ov0; out_val[ob + 1u] = ov1;
            out_val[ob + 2u] = ov2; out_val[ob + 3u] = ov3;
        }
    }
}

/* Per-64-group INT8 activation quantizer (writes xq[M,K] + float2 xsb[M, K/64] = {scale, scale*qsum}) */
kernel void be_m5_fpi_quant_x_g64(
    device const float *x [[buffer(0)]],
    device int8_t *xq [[buffer(1)]],
    device float2 *xsb [[buffer(2)]],
    constant FpiQuantP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint g = tgid.x * 4u + sg, row = tgid.y;
    uint groups = p.K >> 6u;
    if (g >= groups || row >= p.M) return;
    ulong base = ulong(row) * p.K + ulong(g) * 64ul;
    float v0 = x[base + lane * 2u], v1 = x[base + lane * 2u + 1u];
    bool fin = fpn_is_finite(v0) && fpn_is_finite(v1);
    uint fu = uint(fin);
    uint f1 = simd_shuffle_xor(fu, ushort(1)); fu &= f1;
    uint f2 = simd_shuffle_xor(fu, ushort(2)); fu &= f2;
    uint f4 = simd_shuffle_xor(fu, ushort(4)); fu &= f4;
    uint f8 = simd_shuffle_xor(fu, ushort(8)); fu &= f8;
    uint f16 = simd_shuffle_xor(fu, ushort(16)); fu &= f16;
    bool all_fin = (fu != 0u);
    float am = max(fabs(v0), fabs(v1));
    float a1 = simd_shuffle_xor(am, ushort(1)); am = max(am, a1);
    float a2 = simd_shuffle_xor(am, ushort(2)); am = max(am, a2);
    float a4 = simd_shuffle_xor(am, ushort(4)); am = max(am, a4);
    float a8 = simd_shuffle_xor(am, ushort(8)); am = max(am, a8);
    float a16 = simd_shuffle_xor(am, ushort(16)); am = max(am, a16);
    float sc = all_fin ? (am * (1.0f / 127.0f)) : fpn_nan_f32();
    float inv = (all_fin && am > 0.0f) ? (127.0f / am) : 0.0f;
    int q0 = all_fin ? int(clamp(rint(v0 * inv), -127.0f, 127.0f)) : 0;
    int q1 = all_fin ? int(clamp(rint(v1 * inv), -127.0f, 127.0f)) : 0;
    xq[base + lane * 2u] = int8_t(q0);
    xq[base + lane * 2u + 1u] = int8_t(q1);
    int qs = simd_sum(q0 + q1);
    if (lane == 0u) xsb[ulong(row) * groups + g] = float2(sc, all_fin ? (sc * float(qs)) : fpn_nan_f32());
}

/* ============================================================================
 * 2B. Base BF16 & Native FP16 1-Pass Zero-Copy NAX (BM=64/128 x BN=64 x BK=64)
 *     - Converts float X -> bfloat/half inline into double-buffered sX (ZERO b_nax_x!)
 *     - Reads W directly from L1-cached device bfloat/half (ZERO b_nax_w copy!)
 *     - 1 barrier per K-step, 0 stack allocas, strict NaN preservation!
 * ============================================================================ */
template <typename WType, uint BM, uint BK, bool DB>
inline void fpn_dense_fp_nax_core(
    device const WType *w,
    device const float *x,
    device const float *bias,
    device float *y,
    constant FpiNaxP &p,
    threadgroup WType *sX,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint LD = BK + 8u; /* 40 for BK=32 (80 B, 16B aligned, 0 bank conflicts) */
    constexpr uint TILE_X = BM * LD;
    constexpr uint NT = (BM / 16u) * 32u;
    const uint n0 = tgid.x * 64u, m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint r_base = m0 + sg * 16u;
    const bool sg_act = (r_base < p.M);
    const uint cols_v = min(64u, p.N - n0);

    constexpr auto desc = matmul2d_descriptor(16, 64, int(BK), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, int(BK), 16>;
    using a_ten = tensor<threadgroup WType, a_ext, tensor_inline>;
    using b_ten = tensor<device WType, dextents<int, 2>, tensor_inline>;
    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const uint n_iters = (p.K + BK - 1u) / BK;
    constexpr uint CHUNKS_PER_ROW = BK / 4u;
    constexpr uint TOT_CHUNKS = BM * CHUNKS_PER_ROW;

    #define FPN_STAGE_X_TILE(K0_V, BUF_V) do { \
        threadgroup WType *dst_tile = sX + (BUF_V) * TILE_X; \
        for (uint ch = tid; ch < TOT_CHUNKS; ch += NT) { \
            uint lr = ch / CHUNKS_PER_ROW; \
            uint c4 = (ch % CHUNKS_PER_ROW) * 4u; \
            uint gr = m0 + lr; \
            uint gk = (K0_V) + c4; \
            threadgroup WType *dp = dst_tile + lr * LD + c4; \
            if (gr < p.M && gk + 4u <= p.K) { \
                float4 fv = float4(*(device const packed_float4 *)(x + ulong(gr) * p.K + gk)); \
                if constexpr (metal::is_same_v<WType, half>) { \
                    dp[0] = fpn_f32_to_half_ns(fv.x); dp[1] = fpn_f32_to_half_ns(fv.y); \
                    dp[2] = fpn_f32_to_half_ns(fv.z); dp[3] = fpn_f32_to_half_ns(fv.w); \
                } else { \
                    dp[0] = fpn_f32_to_bf16_ns(fv.x); dp[1] = fpn_f32_to_bf16_ns(fv.y); \
                    dp[2] = fpn_f32_to_bf16_ns(fv.z); dp[3] = fpn_f32_to_bf16_ns(fv.w); \
                } \
            } else if (gr < p.M) { \
                for (uint j = 0u; j < 4u; ++j) { \
                    float fv = (gk + j < p.K) ? x[ulong(gr) * p.K + gk + j] : 0.0f; \
                    dp[j] = metal::is_same_v<WType, half> ? WType(fpn_f32_to_half_ns(fv)) : WType(fpn_f32_to_bf16_ns(fv)); \
                } \
            } else { \
                dp[0] = WType(0); dp[1] = WType(0); dp[2] = WType(0); dp[3] = WType(0); \
            } \
        } \
    } while (0)

    if constexpr (DB) {
        FPN_STAGE_X_TILE(0u, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it = 0u; it < n_iters; ++it) {
            uint cur = it & 1u, nxt = cur ^ 1u;
            uint k0 = it * BK, k_rem = min(BK, p.K - k0);
            if (sg_act) {
                a_ten tA(sX + cur * TILE_X + (sg * 16u) * LD, a_ext(), array<int, 2>{1, int(LD)});
                b_ten tB((device WType *)(w + ulong(n0) * p.K + k0), dextents<int, 2>(int(k_rem), int(cols_v)), array<int, 2>{1, int(p.K)});
                op.run(tA, tB, ct);
            }
            if (it + 1u < n_iters) FPN_STAGE_X_TILE((it + 1u) * BK, nxt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint it = 0u; it < n_iters; ++it) {
            uint k0 = it * BK, k_rem = min(BK, p.K - k0);
            FPN_STAGE_X_TILE(k0, 0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_act) {
                a_ten tA(sX + (sg * 16u) * LD, a_ext(), array<int, 2>{1, int(LD)});
                b_ten tB((device WType *)(w + ulong(n0) * p.K + k0), dextents<int, 2>(int(k_rem), int(cols_v)), array<int, 2>{1, int(p.K)});
                op.run(tA, tB, ct);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #undef FPN_STAGE_X_TILE

    if (!sg_act) return;
    const short2 sc = fpn_frag_coord(lane);
    const uint rm0 = r_base + uint(sc.y), rm1 = rm0 + 8u, fn = uint(sc.x);
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        uint cn = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn + c;
            if (gn < p.N) {
                float bv = (p.p2 & 1u) ? bias[gn] : 0.0f;
                if (vr0) y[ulong(rm0) * p.N + gn] = ct[8u * n + c] + bv;
                if (vr1) y[ulong(rm1) * p.N + gn] = ct[8u * n + 4u + c] + bv;
            }
        }
    }
}

kernel void be_m5_fpi_bf16_nax_64x64(
    device const bfloat *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
    constant FpiNaxP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat sX[2 * 64 * 40] __attribute__((aligned(16))); /* 10,240 B (10.0 KiB, SILVER, 1-barrier DB!) */
    fpn_dense_fp_nax_core<bfloat, 64u, 32u, true>(w, x, bias, y, p, sX, tgid, tid, lane, sg);
}

/* 2A-0. Cast f32 activation matrix x[M, K] -> native BF16/FP16 (0 B TG SRAM GOLD, ZERO weight copy!) */
kernel void be_m5_fpi_cast_x_fp(
    device const float *x [[buffer(0)]],
    device uint16_t *y [[buffer(1)]],
    constant uint2 &shape [[buffer(2)]], /* x=M, y=K */
    uint gid [[thread_position_in_grid]])
{
    ulong tot4 = (ulong(shape.x) * ulong(shape.y)) >> 2u;
    if (ulong(gid) >= tot4) return;
    ulong base = ulong(gid) << 2u;
    float4 v = float4(*(device const packed_float4 *)(x + base));
    if (FC_FPI_MODE == 1u) {
        half4 hv = half4(fpn_f32_to_half_ns(v.x), fpn_f32_to_half_ns(v.y), fpn_f32_to_half_ns(v.z), fpn_f32_to_half_ns(v.w));
        *(device packed_ushort4 *)(y + base) = as_type<ushort4>(hv);
    } else {
        bfloat4 bv = bfloat4(fpn_f32_to_bf16_ns(v.x), fpn_f32_to_bf16_ns(v.y), fpn_f32_to_bf16_ns(v.z), fpn_f32_to_bf16_ns(v.w));
        *(device packed_ushort4 *)(y + base) = as_type<ushort4>(bv);
    }
}

/* Native 64x128_sg4 Roofline NAX for Base BF16 & Native FP16 (0 B TG SRAM GOLD, ZERO b_nax_w copy!) */
template <typename WType>
inline void fpn_dense_fp_nax_64x128_core(
    device const WType *w, device const WType *x_fp, device const float *bias, device float *y,
    constant FpiNaxP &p, uint2 tgid)
{
    const uint n0 = tgid.x * 128u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint rows = min(64u, p.M - m0), cols = min(128u, p.N - n0);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_t = tensor<device WType, dextents<int, 2>, tensor_inline>;
    dev_t tA((device WType *)(x_fp + ulong(m0) * p.K), dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_t tB((device WType *)(w + ulong(n0) * p.K), dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.template get_destination_cooperative_tensor<dev_t, dev_t, float>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = m0 + lr, gn = n0 + lc;
                float v = ct[i];
                if ((p.p2 & 1u) != 0u) v += bias[gn];
                y[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}

kernel void be_m5_fpi_bf16_nax_128x64(
    device const bfloat *w [[buffer(0)]], device const bfloat *x_bf [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
    constant FpiNaxP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    fpn_dense_fp_nax_64x128_core<bfloat>(w, x_bf, bias, y, p, tgid);
}

kernel void be_m5_fpi_fp16_nax_64x64(
    device const half *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
    constant FpiNaxP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[2 * 64 * 40] __attribute__((aligned(16))); /* 10,240 B (10.0 KiB, SILVER, native FP16 NAX!) */
    fpn_dense_fp_nax_core<half, 64u, 32u, true>(w, x, bias, y, p, sX, tgid, tid, lane, sg);
}

kernel void be_m5_fpi_fp16_nax_128x64(
    device const half *w [[buffer(0)]], device const half *x_fp16 [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
    constant FpiNaxP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    fpn_dense_fp_nax_64x128_core<half>(w, x_fp16, bias, y, p, tgid);
}

/* 1-Pass Fused Gate+Up+SwiGLU/GeGLU NAX for Base BF16 & Native FP16 (BM=64, 32G+32U=BN64, BK=32, 10.0 KiB TG, 1 ct!) */
template <typename WType>
inline void fpn_fgu_fp_nax_core(
    device const WType *wg, device const WType *wu, device const float *x, device float *act,
    constant FpiNaxP &p, threadgroup WType *sX, threadgroup WType *sW,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint LD = 40u;
    const uint n0 = tgid.x * 32u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint r_base = m0 + sg * 16u;
    const bool sg_act = (r_base < p.M);

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 32, 16>;
    using b_ext = extents<int, 32, 64>;
    using a_ten = tensor<threadgroup WType, a_ext, tensor_inline>;
    using b_ten = tensor<threadgroup WType, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const uint n_iters = (p.K + 31u) >> 5u;
    for (uint it = 0u; it < n_iters; ++it) {
        uint k0 = it * 32u;
        for (uint ch = tid; ch < 64u * 8u; ch += 128u) {
            uint lr = ch >> 3u, c4 = (ch & 7u) << 2u, gr = m0 + lr, gk = k0 + c4;
            threadgroup WType *dp = sX + lr * LD + c4;
            if (gr < p.M && gk + 4u <= p.K) {
                float4 fv = float4(*(device const packed_float4 *)(x + ulong(gr) * p.K + gk));
                if constexpr (metal::is_same_v<WType, half>) {
                    dp[0] = fpn_f32_to_half_ns(fv.x); dp[1] = fpn_f32_to_half_ns(fv.y);
                    dp[2] = fpn_f32_to_half_ns(fv.z); dp[3] = fpn_f32_to_half_ns(fv.w);
                } else {
                    dp[0] = fpn_f32_to_bf16_ns(fv.x); dp[1] = fpn_f32_to_bf16_ns(fv.y);
                    dp[2] = fpn_f32_to_bf16_ns(fv.z); dp[3] = fpn_f32_to_bf16_ns(fv.w);
                }
            } else { dp[0] = WType(0); dp[1] = WType(0); dp[2] = WType(0); dp[3] = WType(0); }
        }
        /* Pack 32 Gate rows (sW[0..31]) + 32 Up rows (sW[32..63]) via 2x coalesced 16B loads/thread! */
        for (uint ch = tid; ch < 64u * 4u; ch += 128u) {
            uint lr = ch >> 2u, c8 = (ch & 3u) << 3u;
            uint gn = n0 + (lr & 31u), gk = k0 + c8;
            device const WType *src_w = (lr < 32u) ? wg : wu;
            threadgroup uint4 *dw = (threadgroup uint4 *)(sW + lr * LD + c8);
            if (gn < p.N && gk + 8u <= p.K) {
                *dw = uint4(*(device const packed_uint4 *)(src_w + ulong(gn) * p.K + gk));
            } else {
                *dw = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            a_ten tA(sX + (sg * 16u) * LD, a_ext(), array<int, 2>{1, int(LD)});
            b_ten tB(sW, b_ext(), array<int, 2>{1, int(LD)});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!sg_act) return;
    const short2 sc = fpn_frag_coord(lane);
    const uint rm0 = r_base + uint(sc.y), rm1 = rm0 + 8u, fn = uint(sc.x);
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 2u; ++n) {
        uint cn = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn + c;
            if (gn < p.N) {
                if (vr0) act[ulong(rm0) * p.N + gn] = fpn_act_mul(ct[8u * n + c], ct[8u * (n + 2u) + c], p.p1);
                if (vr1) act[ulong(rm1) * p.N + gn] = fpn_act_mul(ct[8u * n + 4u + c], ct[8u * (n + 2u) + 4u + c], p.p1);
            }
        }
    }
}

kernel void be_m5_fpi_bf16_fgu_nax_64x64(
    device const bfloat *wg [[buffer(0)]], device const bfloat *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant FpiNaxP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat sX[64 * 40] __attribute__((aligned(16)));
    threadgroup bfloat sW[64 * 40] __attribute__((aligned(16)));
    fpn_fgu_fp_nax_core<bfloat>(wg, wu, x, act, p, sX, sW, tgid, tid, lane, sg);
}

kernel void be_m5_fpi_fp16_fgu_nax_64x64(
    device const half *wg [[buffer(0)]], device const half *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant FpiNaxP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[64 * 40] __attribute__((aligned(16)));
    threadgroup half sW[64 * 40] __attribute__((aligned(16)));
    fpn_fgu_fp_nax_core<half>(wg, wu, x, act, p, sX, sW, tgid, tid, lane, sg);
}

/* ============================================================================
 * 2C. Direct INT8 (W8A8/W8A16) 1-Pass Double-Buffered 1-Barrier NAX
 *     - BM=128/64 x BN=64 x BK=64, 10.25 KiB TG SRAM (Ws[2*64*80] + w_sc[64])
 *     - ZERO weight dequant instructions (pure uint4 HBM -> Ws -> INT8xINT8->INT32!)
 *     - FC_FPI_MODE: 0=direct int8_t (0 ops!), 1=u8+128 (1 XOR ^ 0x80808080u)
 * ============================================================================ */
template <uint BM>
inline void fpn_int8_direct_nax_core(
    device const uint8_t *w,
    device const float *w_sc,
    device const int8_t *x_i8,
    device const float *x_sc,
    device const uint16_t *out_col,
    device const float *out_val,
    device const float *bias,
    device float *y,
    constant FpiNaxP &p,
    threadgroup int8_t *Ws,
    threadgroup float *Sw,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    constexpr uint NT = (BM / 16u) * 32u;
    const uint n0 = tgid.x * 64u, m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;
    const bool do_xor = (FC_FPI_MODE == 1u);
    const bool use_out = ((p.p2 & 2u) != 0u);
    const uint n_iters = p.K >> 6u;

    if (tid < 64u) Sw[tid] = (n0 + tid < p.N) ? w_sc[n0 + tid] : 0.0f;

    /* 256 threads (BM=128) -> 4 threads/row x 16B = 64B/row in 1 op!
     * 128 threads (BM=64)  -> 2 threads/row x 32B = 64B/row in 2 ops! */
    constexpr uint TPR = NT / 64u;
    const uint lr = tid / TPR, sub_l = tid % TPR;
    const uint gn = min(n0 + lr, p.N - 1u);
    const bool vr = (n0 + lr < p.N);
    device const uint8_t *wr = w + ulong(gn) * p.K;

    uint4 r0 = uint4(0u), r1 = uint4(0u);
    auto fetch_w = [&](uint it) {
        if (!vr) { r0 = uint4(0u); r1 = uint4(0u); return; }
        uint k0 = it * 64u;
        if constexpr (TPR == 4u) {
            r0 = uint4(*(device const packed_uint4 *)(wr + k0 + sub_l * 16u));
            if (do_xor) r0 ^= uint4(0x80808080u);
        } else {
            r0 = uint4(*(device const packed_uint4 *)(wr + k0 + sub_l * 32u));
            r1 = uint4(*(device const packed_uint4 *)(wr + k0 + sub_l * 32u + 16u));
            if (do_xor) { r0 ^= uint4(0x80808080u); r1 ^= uint4(0x80808080u); }
        }
    };
    auto store_w = [&](uint buf_idx) {
        threadgroup uint8_t *dst = (threadgroup uint8_t *)(Ws + buf_idx * TILE_SZ + lr * BK_PAD);
        if constexpr (TPR == 4u) {
            *(threadgroup uint4 *)(dst + sub_l * 16u) = r0;
        } else {
            *(threadgroup uint4 *)(dst + sub_l * 32u) = r0;
            *(threadgroup uint4 *)(dst + sub_l * 32u + 16u) = r1;
        }
    };

    const uint r_base = m0 + sg * 16u;
    const bool sg_act = (r_base < p.M);
    const uint rb_safe = sg_act ? r_base : 0u;
    const uint rows_v = sg_act ? min(16u, p.M - r_base) : 1u;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>;
    using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 64, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0;

    fetch_w(0u); store_w(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < n_iters; ++it) {
        uint cur = it & 1u, nxt = cur ^ 1u;
        bool more = (it + 1u < n_iters);
        if (more) fetch_w(it + 1u);
        if (sg_act) {
            a_ten tA((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + it * 64u), dextents<int, 2>(64, int(rows_v)), array<int, 2>{1, int(p.K)});
            b_ten tB(Ws + cur * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            op.run(tA, tB, ct);
        }
        if (more) store_w(nxt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_act) return;
    const short2 sc = fpn_frag_coord(lane);
    const uint rm0 = r_base + uint(sc.y), rm1 = rm0 + 8u, fn = uint(sc.x);
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    const float xs0 = vr0 ? x_sc[rm0] : 0.0f;
    const float xs1 = vr1 ? x_sc[rm1] : 0.0f;

    uint c0_0 = 0xFFFFu, c0_1 = 0xFFFFu, c0_2 = 0xFFFFu, c0_3 = 0xFFFFu;
    float v0_0 = 0.0f, v0_1 = 0.0f, v0_2 = 0.0f, v0_3 = 0.0f;
    uint c1_0 = 0xFFFFu, c1_1 = 0xFFFFu, c1_2 = 0xFFFFu, c1_3 = 0xFFFFu;
    float v1_0 = 0.0f, v1_1 = 0.0f, v1_2 = 0.0f, v1_3 = 0.0f;
    if (use_out) {
        if (vr0) {
            ulong b0 = ulong(rm0) * 4ul; c0_0 = out_col[b0];
            if (c0_0 != 0xFFFFu) { c0_1 = out_col[b0+1u]; c0_2 = out_col[b0+2u]; c0_3 = out_col[b0+3u]; v0_0 = out_val[b0]; v0_1 = out_val[b0+1u]; v0_2 = out_val[b0+2u]; v0_3 = out_val[b0+3u]; }
        }
        if (vr1) {
            ulong b1 = ulong(rm1) * 4ul; c1_0 = out_col[b1];
            if (c1_0 != 0xFFFFu) { c1_1 = out_col[b1+1u]; c1_2 = out_col[b1+2u]; c1_3 = out_col[b1+3u]; v1_0 = out_val[b1]; v1_1 = out_val[b1+1u]; v1_2 = out_val[b1+2u]; v1_3 = out_val[b1+3u]; }
        }
    }
    auto ex_w = [&](uint gn_i, uint col_i, float ws_i) -> float {
        int8_t qb = do_xor ? int8_t(w[ulong(gn_i) * p.K + col_i] ^ 0x80u) : int8_t(w[ulong(gn_i) * p.K + col_i]);
        return float(qb) * ws_i;
    };

    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        uint cn = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn_i = cn + c;
            if (gn_i < p.N) {
                float ws_i = Sw[n * 16u + fn + c];
                float bv = (p.p2 & 1u) ? bias[gn_i] : 0.0f;
                if (vr0) {
                    float acc = fma(float(ct[8u * n + c]), xs0 * ws_i, bv);
                    if (c0_0 != 0xFFFFu) {
                        acc = fma(v0_0, ex_w(gn_i, c0_0, ws_i), acc);
                        if (c0_1 != 0xFFFFu) acc = fma(v0_1, ex_w(gn_i, c0_1, ws_i), acc);
                        if (c0_2 != 0xFFFFu) acc = fma(v0_2, ex_w(gn_i, c0_2, ws_i), acc);
                        if (c0_3 != 0xFFFFu) acc = fma(v0_3, ex_w(gn_i, c0_3, ws_i), acc);
                    }
                    y[ulong(rm0) * p.N + gn_i] = acc;
                }
                if (vr1) {
                    float acc = fma(float(ct[8u * n + 4u + c]), xs1 * ws_i, bv);
                    if (c1_0 != 0xFFFFu) {
                        acc = fma(v1_0, ex_w(gn_i, c1_0, ws_i), acc);
                        if (c1_1 != 0xFFFFu) acc = fma(v1_1, ex_w(gn_i, c1_1, ws_i), acc);
                        if (c1_2 != 0xFFFFu) acc = fma(v1_2, ex_w(gn_i, c1_2, ws_i), acc);
                        if (c1_3 != 0xFFFFu) acc = fma(v1_3, ex_w(gn_i, c1_3, ws_i), acc);
                    }
                    y[ulong(rm1) * p.N + gn_i] = acc;
                }
            }
        }
    }
}

kernel void be_m5_fpi_int8_direct_nax_64x64(
    device const uint8_t *w [[buffer(0)]], device const float *w_sc [[buffer(1)]],
    device const int8_t *x_i8 [[buffer(2)]], device const float *x_sc [[buffer(3)]],
    device const uint16_t *out_col [[buffer(4)]], device const float *out_val [[buffer(5)]],
    device const float *bias [[buffer(6)]], device float *y [[buffer(7)]],
    constant FpiNaxP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16))); /* 10,240 B */
    threadgroup float Sw[64] __attribute__((aligned(16)));           /*    256 B -> 10.25 KiB! */
    fpn_int8_direct_nax_core<64u>(w, w_sc, x_i8, x_sc, out_col, out_val, bias, y, p, Ws, Sw, tgid, tid, lane, sg);
}

/* Direct INT8 64x128_sg4 Roofline NAX (0 B TG SRAM GOLD, ZERO weight copy, 119 TOPS peak!) */
kernel void be_m5_fpi_int8_direct_nax_128x64(
    device const uint8_t *w [[buffer(0)]], device const float *w_sc [[buffer(1)]],
    device const int8_t *x_i8 [[buffer(2)]], device const float *x_sc [[buffer(3)]],
    device const uint16_t *out_col [[buffer(4)]], device const float *out_val [[buffer(5)]],
    device const float *bias [[buffer(6)]], device float *y [[buffer(7)]],
    constant FpiNaxP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint n0 = tgid.x * 128u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint rows = min(64u, p.M - m0), cols = min(128u, p.N - n0);
    const bool use_out = ((p.p2 & 2u) != 0u);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tA((device int8_t *)(x_i8 + ulong(m0) * p.K), dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_i8_t tB((device int8_t *)(w + ulong(n0) * p.K), dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = m0 + lr, gn = n0 + lc;
                float xs = x_sc[gm], ws = w_sc[gn];
                if (!fpn_is_finite(xs) || !fpn_is_finite(ws)) {
                    y[ulong(gm) * p.N + gn] = fpn_nan_f32();
                } else {
                    float bv = ((p.p2 & 1u) != 0u) ? bias[gn] : 0.0f;
                    float acc = fma(float(ct[i]), xs * ws, bv);
                    if (use_out) {
                        ulong ob = ulong(gm) * 4ul;
                        uint c0 = out_col[ob];
                        if (c0 != 0xFFFFu) {
                            device const int8_t *wr = (device const int8_t *)(w + ulong(gn) * p.K);
                            acc = fma(out_val[ob], float(wr[c0]) * ws, acc);
                            uint c1 = out_col[ob + 1u];
                            if (c1 != 0xFFFFu) acc = fma(out_val[ob + 1u], float(wr[c1]) * ws, acc);
                            uint c2 = out_col[ob + 2u];
                            if (c2 != 0xFFFFu) acc = fma(out_val[ob + 2u], float(wr[c2]) * ws, acc);
                            uint c3 = out_col[ob + 3u];
                            if (c3 != 0xFFFFu) acc = fma(out_val[ob + 3u], float(wr[c3]) * ws, acc);
                        }
                    }
                    y[ulong(gm) * p.N + gn] = acc;
                }
            }
        }
    }
}

/* Zero-alloca inline helpers for Scaled-Float Full-K & INT4/INT8 Group NAX */
inline float fpn_sf_exact_w(
    uint mode, device const uint8_t *w, device const uint8_t *s, device const uint8_t *extra,
    uint row_i, uint col_i, uint K, uint bn, uint bk, bool bk_p2, uint bk_sh, uint gpr, float gm)
{
    if (mode <= 2u) {
        uint8_t b = w[ulong(row_i) * K + col_i];
        float v = (mode == 1u) ? fpn_fp8_e5m2_ns(b) : fpn_fp8_e4m3_ns(b);
        uint g = bk_p2 ? (col_i >> bk_sh) : (col_i / bk);
        float sc = (mode == 2u) ? fpn_ue8m0_ns(s[ulong(row_i) * gpr + g])
                                : (((device const float *)s)[ulong(row_i / bn) * gpr + g]);
        return v * sc;
    }
    if (mode == 3u || mode == 4u) {
        uint8_t byte = w[ulong(row_i) * (K >> 1u) + (col_i >> 1u)];
        uint nib = (col_i & 1u) ? (uint(byte) >> 4u) : (uint(byte) & 15u);
        uint g = (mode == 4u) ? (col_i >> 4u) : (col_i >> 5u);
        uint8_t sb = s[ulong(row_i) * gpr + g];
        float sc = (mode == 4u) ? fpn_fp8_e4m3_ns(sb) : fpn_ue8m0_ns(sb);
        return fpn_e2m1_nib(nib) * sc * gm;
    }
    if (mode == 6u) {
        uint wd = ((device const uint *)w)[ulong(row_i) * (K >> 3u) + (col_i >> 3u)];
        uint nib = (wd >> ((col_i & 7u) * 4u)) & 15u;
        uint g = col_i >> bk_sh;
        float sc = fpn_bf16(((device const uint16_t *)s)[ulong(row_i) * gpr + g]);
        float bi = fpn_bf16(((device const uint16_t *)extra)[ulong(row_i) * gpr + g]);
        return fma(float(nib), sc, bi);
    }
    if (mode == 7u) {
        uint8_t q = w[ulong(row_i) * K + col_i];
        uint g = col_i >> bk_sh;
        float sc = fpn_bf16(((device const uint16_t *)s)[ulong(row_i) * gpr + g]);
        float bi = fpn_bf16(((device const uint16_t *)extra)[ulong(row_i) * gpr + g]);
        return fma(float(q), sc, bi);
    }
    uint wd = ((device const uint *)w)[ulong(row_i) * (K >> 3u) + (col_i >> 3u)];
    uint nib = (wd >> ((col_i & 7u) * 4u)) & 15u;
    float sc = fpn_bf16(((device const uint16_t *)s)[ulong(row_i) * gpr + (col_i >> bk_sh)]);
    return ((device const float *)extra)[nib] * sc;
}

/* Fast branchless SIMD E4M3 / E2M1 / INT4 / INT8 -> packed int8x4 decoders (half4 2x ALU rate!)
 * Note: Phase 0 guarantees lbad=1 (skipping decode) if any byte is 0x7F NaN, so every finite normal/subnormal E4M3
 * byte satisfies half(bits = ((b&0x7F)<<7) | ((b&0x80)<<8)) == val * 2^-8 exactly in 3 ops! */
__attribute__((always_inline)) inline uint fpn_e4m3_x4_to_i8(uint w32, float sc256) {
    uchar4 b = as_type<uchar4>(w32);
    ushort4 bits = (ushort4(b & uchar4(0x7Fu)) << 7u) | (ushort4(b & uchar4(0x80u)) << 8u);
    float4 v = float4(as_type<half4>(bits)) * sc256;
    return as_type<uint>(char4(clamp(rint(v), float4(-127.0f), float4(127.0f))));
}
__attribute__((always_inline)) inline uint fpn_e4m3_x4_to_i8_h(uint w32, half sc_h) {
    uchar4 b = as_type<uchar4>(w32);
    ushort4 bits = (ushort4(b & uchar4(0x7Fu)) << 7u) | (ushort4(b & uchar4(0x80u)) << 8u);
    half4 v = as_type<half4>(bits) * sc_h;
    return as_type<uint>(char4(clamp(rint(v), half4(-127.0h), half4(127.0h))));
}
__attribute__((always_inline)) inline uint fpn_e2m1_x4_to_i8(uint w16, float sc16384) {
    ushort4 n = ushort4(w16, w16 >> 4u, w16 >> 8u, w16 >> 12u);
    ushort4 bits = ((n & ushort4(7u)) << 9u) | ((n & ushort4(8u)) << 12u);
    float4 v = float4(as_type<half4>(bits)) * sc16384;
    return as_type<uint>(char4(clamp(rint(v), float4(-127.0f), float4(127.0f))));
}
__attribute__((always_inline)) inline uint fpn_nib4_aff_h(uint u16, half sc_h, half bi_h) {
    half4 qh = half4(ushort4(u16 & 15u, (u16 >> 4u) & 15u, (u16 >> 8u) & 15u, (u16 >> 12u) & 15u));
    return as_type<uint>(char4(clamp(rint(fma(qh, sc_h, bi_h)), half4(-127.0h), half4(127.0h))));
}
__attribute__((always_inline)) inline uint fpn_u4_max_u7(uint4 v) {
    uchar4 m = max(max(as_type<uchar4>(v.x & 0x7F7F7F7Fu), as_type<uchar4>(v.y & 0x7F7F7F7Fu)),
                   max(as_type<uchar4>(v.z & 0x7F7F7F7Fu), as_type<uchar4>(v.w & 0x7F7F7F7Fu)));
    return uint(max(max(m.x, m.y), max(m.z, m.w)));
}

__attribute__((always_inline)) inline uint4 fpn_sf_decode16_i8(
    uint mode, device const uint8_t *w, device const uint8_t *s, device const uint8_t *extra,
    uint gn, uint c, uint K, uint bn, uint bk, bool bk_p2, uint bk_sh, uint gpr, float w_row_inv)
{
    if (mode == 2u) {
        uint4 q = uint4(*(device const packed_uint4 *)(w + ulong(gn) * K + c));
        float sc = fpn_ue8m0_ns(s[ulong(gn) * gpr + (c >> 5u)]);
        float mul256 = sc * (256.0f * w_row_inv);
        if (fabs(mul256) <= 16384.0f) {
            half mh = half(mul256);
            return uint4(fpn_e4m3_x4_to_i8_h(q.x, mh), fpn_e4m3_x4_to_i8_h(q.y, mh),
                         fpn_e4m3_x4_to_i8_h(q.z, mh), fpn_e4m3_x4_to_i8_h(q.w, mh));
        }
        return uint4(fpn_e4m3_x4_to_i8(q.x, mul256), fpn_e4m3_x4_to_i8(q.y, mul256),
                     fpn_e4m3_x4_to_i8(q.z, mul256), fpn_e4m3_x4_to_i8(q.w, mul256));
    }
    if (mode <= 1u) {
        uint4 q = uint4(*(device const packed_uint4 *)(w + ulong(gn) * K + c));
        uint g = bk_p2 ? (c >> bk_sh) : (c / bk);
        float sc = ((device const float *)s)[ulong(gn / bn) * gpr + g];
        if (mode == 0u) {
            float mul256 = sc * (256.0f * w_row_inv);
            if (fabs(mul256) <= 16384.0f) {
                half mh = half(mul256);
                return uint4(fpn_e4m3_x4_to_i8_h(q.x, mh), fpn_e4m3_x4_to_i8_h(q.y, mh),
                             fpn_e4m3_x4_to_i8_h(q.z, mh), fpn_e4m3_x4_to_i8_h(q.w, mh));
            }
            return uint4(fpn_e4m3_x4_to_i8(q.x, mul256), fpn_e4m3_x4_to_i8(q.y, mul256),
                         fpn_e4m3_x4_to_i8(q.z, mul256), fpn_e4m3_x4_to_i8(q.w, mul256));
        }
        float mul = sc * w_row_inv;
        return uint4(
            fpn_f4_to_i8x4(fpn_fp8_e5m2x4_ns(q.x), mul), fpn_f4_to_i8x4(fpn_fp8_e5m2x4_ns(q.y), mul),
            fpn_f4_to_i8x4(fpn_fp8_e5m2x4_ns(q.z), mul), fpn_f4_to_i8x4(fpn_fp8_e5m2x4_ns(q.w), mul));
    }
    if (mode == 3u || mode == 4u) {
        uint2 q = uint2(*(device const packed_uint2 *)(((device const uint *)w) + ulong(gn) * (K >> 3u) + (c >> 3u)));
        uint g = (mode == 4u) ? (c >> 4u) : (c >> 5u);
        float sc = (mode == 4u) ? fpn_fp8_e4m3_ns(s[ulong(gn) * gpr + g]) : fpn_ue8m0_ns(s[ulong(gn) * gpr + g]);
        float mul16384 = sc * (16384.0f * w_row_inv);
        return uint4(
            fpn_e2m1_x4_to_i8(q.x, mul16384), fpn_e2m1_x4_to_i8(q.x >> 16u, mul16384),
            fpn_e2m1_x4_to_i8(q.y, mul16384), fpn_e2m1_x4_to_i8(q.y >> 16u, mul16384));
    }
    if (mode == 6u) {
        uint2 q = uint2(*(device const packed_uint2 *)(((device const uint *)w) + ulong(gn) * (K >> 3u) + (c >> 3u)));
        uint g = c >> bk_sh;
        half sc_h = half(fpn_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]) * w_row_inv);
        half bi_h = half(fpn_bf16(((device const uint16_t *)extra)[ulong(gn) * gpr + g]) * w_row_inv);
        return uint4(
            fpn_nib4_aff_h(q.x, sc_h, bi_h), fpn_nib4_aff_h(q.x >> 16u, sc_h, bi_h),
            fpn_nib4_aff_h(q.y, sc_h, bi_h), fpn_nib4_aff_h(q.y >> 16u, sc_h, bi_h));
    }
    if (mode == 7u) {
        uint4 q = uint4(*(device const packed_uint4 *)(w + ulong(gn) * K + c));
        uint g = c >> bk_sh;
        half sc_h = half(fpn_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]) * w_row_inv);
        half bi_h = half(fpn_bf16(((device const uint16_t *)extra)[ulong(gn) * gpr + g]) * w_row_inv);
        return uint4(
            as_type<uint>(char4(clamp(rint(fma(half4(as_type<uchar4>(q.x)), sc_h, bi_h)), half4(-127.0h), half4(127.0h)))),
            as_type<uint>(char4(clamp(rint(fma(half4(as_type<uchar4>(q.y)), sc_h, bi_h)), half4(-127.0h), half4(127.0h)))),
            as_type<uint>(char4(clamp(rint(fma(half4(as_type<uchar4>(q.z)), sc_h, bi_h)), half4(-127.0h), half4(127.0h)))),
            as_type<uint>(char4(clamp(rint(fma(half4(as_type<uchar4>(q.w)), sc_h, bi_h)), half4(-127.0h), half4(127.0h)))));
    }
    device const float *nf4_lut = (device const float *)extra;
    uint2 q = uint2(*(device const packed_uint2 *)(((device const uint *)w) + ulong(gn) * (K >> 3u) + (c >> 3u)));
    float sc = fpn_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + (c >> bk_sh)]);
    half mh = half(sc * w_row_inv);
    return uint4(
        as_type<uint>(char4(clamp(rint(half4(half(nf4_lut[q.x & 15u]), half(nf4_lut[(q.x >> 4u) & 15u]), half(nf4_lut[(q.x >> 8u) & 15u]), half(nf4_lut[(q.x >> 12u) & 15u])) * mh), half4(-127.0h), half4(127.0h)))),
        as_type<uint>(char4(clamp(rint(half4(half(nf4_lut[(q.x >> 16u) & 15u]), half(nf4_lut[(q.x >> 20u) & 15u]), half(nf4_lut[(q.x >> 24u) & 15u]), half(nf4_lut[(q.x >> 28u) & 15u])) * mh), half4(-127.0h), half4(127.0h)))),
        as_type<uint>(char4(clamp(rint(half4(half(nf4_lut[q.y & 15u]), half(nf4_lut[(q.y >> 4u) & 15u]), half(nf4_lut[(q.y >> 8u) & 15u]), half(nf4_lut[(q.y >> 12u) & 15u])) * mh), half4(-127.0h), half4(127.0h)))),
        as_type<uint>(char4(clamp(rint(half4(half(nf4_lut[(q.y >> 16u) & 15u]), half(nf4_lut[(q.y >> 20u) & 15u]), half(nf4_lut[(q.y >> 24u) & 15u]), half(nf4_lut[(q.y >> 28u) & 15u])) * mh), half4(-127.0h), half4(127.0h)))));
}

inline uint fpn_nib4_to_i8(uint u16) {
    uint b0 = (u16 & 15u) | (((u16 >> 4u) & 15u) << 8u) | (((u16 >> 8u) & 15u) << 16u) | (((u16 >> 12u) & 15u) << 24u);
    return (b0 + 0x78787878u) ^ 0x80808080u;
}
inline uint4 fpn_unpack_i4_16(uint2 q2) {
    return uint4(fpn_nib4_to_i8(q2.x), fpn_nib4_to_i8(q2.x >> 16u), fpn_nib4_to_i8(q2.y), fpn_nib4_to_i8(q2.y >> 16u));
}

/* ============================================================================
 * 2D. 1-Pass Full-K Exact-Row-Max Double-Buffered 1-Barrier INT8 NAX (Register-Fed 2x 16x64x32!)
 *     Covers FP8 E4M3 (FC=0), FP8 E5M2 (FC=1), MXFP8 (FC=2), MXFP4 (FC=3),
 *     NVFP4 (FC=4), NF4 (FC=5), INT4_W4A16 (FC=6), and INT8_GRP (FC=7)!
 *     TG SRAM: Ws[2*64*80] (10,240 B) + Sw[64] (256 B) = 10,496 B (10.25 KiB)!
 *     ZERO b_nax_w DRAM write, 1 barrier / 64-K step, register-prefetched ct_a!
 * ============================================================================ */
template <uint BM>
inline void fpn_scaled_fullk_nax_core(
    device const uint8_t *w,
    device const uint8_t *s,
    device const uint8_t *extra, /* NF4 float[16] lut OR INT4/INT8 BF16 biases */
    device const int8_t *x_i8,
    device const float *x_sc,
    device const uint16_t *out_col,
    device const float *out_val,
    device const float *bias,
    device float *y,
    constant FpiNaxP &p,
    threadgroup int8_t *Ws,
    threadgroup float *Sw,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    constexpr uint NT = (BM / 16u) * 32u;
    constexpr uint TPR = NT / 64u; /* 2 for BM=64 (128T), 4 for BM=128 (256T) */
    const uint n0 = tgid.x * 64u, m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint mode = FC_FPI_MODE; /* 0=E4M3, 1=E5M2, 2=MXFP8, 3=MXFP4, 4=NVFP4, 5=NF4, 6=INT4_G, 7=INT8_G */
    const bool is_fp8 = (mode <= 2u);
    const bool is_mx8 = (mode == 2u);
    const bool is_e5m2 = (mode == 1u);
    const bool is_fp4 = (mode == 3u || mode == 4u);
    const bool is_nv4 = (mode == 4u);
    const bool is_aff = (mode == 6u || mode == 7u);
    const bool use_out = ((p.p2 & 2u) != 0u);

    const uint bn = (mode <= 1u) ? max(1u, p.p0) : 1u;
    const uint bk = (mode <= 1u) ? ((p.p1 > 0u) ? p.p1 : p.K)
                  : (is_mx8 ? 32u : (is_nv4 ? 16u : (is_fp4 ? 32u : max(16u, p.p0))));
    const bool bk_p2 = ((bk & (bk - 1u)) == 0u);
    const uint bk_sh = bk_p2 ? ctz(bk) : 0u;
    const uint gpr = (p.K + bk - 1u) / bk;
    const uint n_iters = p.K >> 6u;

    const uint lr = (BM == 128u) ? (tid >> 2u) : (tid >> 1u);
    const uint sub_l = tid & (TPR - 1u);
    const uint gn = min(n0 + lr, p.N - 1u);
    const bool vr = (n0 + lr < p.N);

    float lamax = 0.0f;
    uint lbad = 0u;
    if (vr) {
        if (is_mx8) {
            device const uint8_t *wr = w + ulong(gn) * p.K;
            device const uint8_t *sm = s + ulong(gn) * gpr;
            for (uint g = sub_l; g < gpr; g += TPR) {
                uint e = uint(sm[g]);
                uint c = g << 5u;
                uint4 q0 = uint4(*(device const packed_uint4 *)(wr + c));
                uint4 q1 = uint4(*(device const packed_uint4 *)(wr + c + 16u));
                uint bmax = max(fpn_u4_max_u7(q0), fpn_u4_max_u7(q1));
                if (e == 255u || bmax == 0x7Fu) lbad = 1u;
                else lamax = max(lamax, fpn_fp8_e4m3_ns(uint8_t(bmax)) * fpn_ue8m0_ns(uint8_t(e)));
            }
        } else if (is_fp8) {
            device const uint8_t *wr = w + ulong(gn) * p.K;
            device const float *sf = ((device const float *)s) + ulong(gn / bn) * gpr;
            /* Coalesced 64B-per-step scan across TPR lanes (fixes 128B-strided misses & 4x per-channel stall!) */
            for (uint c0 = 0u; c0 < p.K; c0 += bk) {
                uint g = bk_p2 ? (c0 >> bk_sh) : (c0 / bk);
                float sc = sf[g];
                if (!fpn_is_finite(sc)) lbad = 1u;
                uint c1 = min(c0 + bk, p.K);
                uint bmax = 0u;
                for (uint c = c0 + sub_l * 16u; c < c1; c += TPR * 16u) {
                    uint4 q = uint4(*(device const packed_uint4 *)(wr + c));
                    bmax = max(bmax, fpn_u4_max_u7(q));
                }
                if (is_e5m2) {
                    if (bmax >= 0x7Cu) lbad = 1u;
                    else lamax = max(lamax, fpn_fp8_e5m2_ns(uint8_t(bmax)) * fabs(sc));
                } else {
                    if (bmax == 0x7Fu) lbad = 1u;
                    else lamax = max(lamax, fpn_fp8_e4m3_ns(uint8_t(bmax)) * fabs(sc));
                }
            }
        } else if (is_fp4) {
            device const uint8_t *sr = s + ulong(gn) * gpr;
            for (uint g = sub_l; g < gpr; g += TPR) {
                float sc = is_nv4 ? fpn_fp8_e4m3_ns(sr[g]) : fpn_ue8m0_ns(sr[g]);
                if (!fpn_is_finite(sc)) lbad = 1u;
                lamax = max(lamax, fabs(sc) * 6.0f);
            }
        } else if (is_aff) {
            device const uint16_t *sr = ((device const uint16_t *)s) + ulong(gn) * gpr;
            device const uint16_t *br = ((device const uint16_t *)extra) + ulong(gn) * gpr;
            float qmx = (mode == 7u) ? 255.0f : 15.0f;
            for (uint g = sub_l; g < gpr; g += TPR) {
                float sc = fpn_bf16(sr[g]), bi = fpn_bf16(br[g]);
                if (!fpn_is_finite(sc) || !fpn_is_finite(bi)) lbad = 1u;
                lamax = max(lamax, max(fabs(bi), fabs(fma(qmx, sc, bi))));
            }
        } else {
            device const uint16_t *sr = ((device const uint16_t *)s) + ulong(gn) * gpr;
            for (uint g = sub_l; g < gpr; g += TPR) {
                float sc = fpn_bf16(sr[g]);
                if (!fpn_is_finite(sc)) lbad = 1u;
                lamax = max(lamax, fabs(sc));
            }
        }
    }
    float am1 = simd_shuffle_xor(lamax, ushort(1)); lamax = max(lamax, am1);
    uint bd1 = simd_shuffle_xor(lbad, ushort(1)); lbad |= bd1;
    if constexpr (TPR == 4u) {
        float am2 = simd_shuffle_xor(lamax, ushort(2)); lamax = max(lamax, am2);
        uint bd2 = simd_shuffle_xor(lbad, ushort(2)); lbad |= bd2;
    }
    const float w_row_inv = (vr && lbad == 0u && lamax > 0.0f) ? (127.0f / lamax) : 0.0f;
    if (sub_l == 0u) {
        float sc_w = (lbad != 0u) ? fpn_nan_f32() : (lamax * (1.0f / 127.0f));
        Sw[lr] = vr ? (is_fp4 ? (sc_w * p.gm) : sc_w) : 0.0f;
    }

    uint4 reg0 = uint4(0u), reg1 = uint4(0u);
    #define FPN_SF_FETCH(IT_V) do { \
        if (!vr || lbad != 0u) { reg0 = uint4(0u); reg1 = uint4(0u); } \
        else { \
            uint k0_f = (IT_V) * 64u; \
            if constexpr (TPR == 4u) { \
                reg0 = fpn_sf_decode16_i8(mode, w, s, extra, gn, k0_f + sub_l * 16u, p.K, bn, bk, bk_p2, bk_sh, gpr, w_row_inv); \
            } else { \
                reg0 = fpn_sf_decode16_i8(mode, w, s, extra, gn, k0_f + sub_l * 32u, p.K, bn, bk, bk_p2, bk_sh, gpr, w_row_inv); \
                reg1 = fpn_sf_decode16_i8(mode, w, s, extra, gn, k0_f + sub_l * 32u + 16u, p.K, bn, bk, bk_p2, bk_sh, gpr, w_row_inv); \
            } \
        } \
    } while (0)
    #define FPN_SF_STORE(BUF_V) do { \
        threadgroup uint8_t *dst = (threadgroup uint8_t *)(Ws + (BUF_V) * TILE_SZ + lr * BK_PAD); \
        if constexpr (TPR == 4u) { \
            *(threadgroup uint4 *)(dst + sub_l * 16u) = reg0; \
        } else { \
            *(threadgroup uint4 *)(dst + sub_l * 32u) = reg0; \
            *(threadgroup uint4 *)(dst + sub_l * 32u + 16u) = reg1; \
        } \
    } while (0)

    const uint r_base = m0 + sg * 16u;
    const bool sg_act = (r_base < p.M);
    const uint rb_safe = sg_act ? r_base : 0u;
    const uint rows_v = sg_act ? min(16u, p.M - r_base) : 1u;

    /* 2-half 16x64x32 tA/tB NAX pipeline (AOT + JIT bit-exact; avoids Metal 4 AOT ct_a bug!) */
    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ten = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0;

    FPN_SF_FETCH(0u);
    FPN_SF_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < n_iters; ++it) {
        uint cur = it & 1u, nxt = cur ^ 1u;
        uint k0 = it << 6u;
        bool more = (it + 1u < n_iters);
        if (more) FPN_SF_FETCH(it + 1u);
        if (sg_act) {
            a_ten tA0((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + k0), dextents<int, 2>(32, int(rows_v)), array<int, 2>{1, int(p.K)});
            b_ten tB0(Ws + cur * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            op.run(tA0, tB0, ct);
        }
        if (more) FPN_SF_STORE(nxt);
        if (sg_act) {
            a_ten tA1((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + k0 + 32u), dextents<int, 2>(32, int(rows_v)), array<int, 2>{1, int(p.K)});
            b_ten tB1(Ws + cur * TILE_SZ + 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
            op.run(tA1, tB1, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef FPN_SF_FETCH
    #undef FPN_SF_STORE

    if (!sg_act) return;
    const short2 sc = fpn_frag_coord(lane);
    const uint rm0 = r_base + uint(sc.y), rm1 = rm0 + 8u, fn = uint(sc.x);
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    const float xs0 = vr0 ? x_sc[rm0] : 0.0f;
    const float xs1 = vr1 ? x_sc[rm1] : 0.0f;
    const bool nan0 = vr0 && !fpn_is_finite(xs0);
    const bool nan1 = vr1 && !fpn_is_finite(xs1);

    uint c0_0 = 0xFFFFu, c0_1 = 0xFFFFu, c0_2 = 0xFFFFu, c0_3 = 0xFFFFu;
    float v0_0 = 0.0f, v0_1 = 0.0f, v0_2 = 0.0f, v0_3 = 0.0f;
    uint c1_0 = 0xFFFFu, c1_1 = 0xFFFFu, c1_2 = 0xFFFFu, c1_3 = 0xFFFFu;
    float v1_0 = 0.0f, v1_1 = 0.0f, v1_2 = 0.0f, v1_3 = 0.0f;
    if (use_out) {
        if (vr0 && !nan0) {
            ulong b0 = ulong(rm0) * 4ul; c0_0 = out_col[b0];
            if (c0_0 != 0xFFFFu) { c0_1 = out_col[b0+1u]; c0_2 = out_col[b0+2u]; c0_3 = out_col[b0+3u]; v0_0 = out_val[b0]; v0_1 = out_val[b0+1u]; v0_2 = out_val[b0+2u]; v0_3 = out_val[b0+3u]; }
        }
        if (vr1 && !nan1) {
            ulong b1 = ulong(rm1) * 4ul; c1_0 = out_col[b1];
            if (c1_0 != 0xFFFFu) { c1_1 = out_col[b1+1u]; c1_2 = out_col[b1+2u]; c1_3 = out_col[b1+3u]; v1_0 = out_val[b1]; v1_1 = out_val[b1+1u]; v1_2 = out_val[b1+2u]; v1_3 = out_val[b1+3u]; }
        }
    }

    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        uint cn = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn_i = cn + c;
            if (gn_i < p.N) {
                float ws_i = Sw[n * 16u + fn + c];
                bool wnan = !fpn_is_finite(ws_i);
                float bv = ((p.p2 & 1u) != 0u) ? bias[gn_i] : 0.0f;
                if (vr0) {
                    float acc = (nan0 || wnan) ? fpn_nan_f32() : fma(float(ct[8u * n + c]), xs0 * ws_i, bv);
                    if (c0_0 != 0xFFFFu && !wnan) {
                        acc = fma(v0_0, fpn_sf_exact_w(mode, w, s, extra, gn_i, c0_0, p.K, bn, bk, bk_p2, bk_sh, gpr, p.gm), acc);
                        if (c0_1 != 0xFFFFu) acc = fma(v0_1, fpn_sf_exact_w(mode, w, s, extra, gn_i, c0_1, p.K, bn, bk, bk_p2, bk_sh, gpr, p.gm), acc);
                        if (c0_2 != 0xFFFFu) acc = fma(v0_2, fpn_sf_exact_w(mode, w, s, extra, gn_i, c0_2, p.K, bn, bk, bk_p2, bk_sh, gpr, p.gm), acc);
                        if (c0_3 != 0xFFFFu) acc = fma(v0_3, fpn_sf_exact_w(mode, w, s, extra, gn_i, c0_3, p.K, bn, bk, bk_p2, bk_sh, gpr, p.gm), acc);
                    }
                    y[ulong(rm0) * p.N + gn_i] = acc;
                }
                if (vr1) {
                    float acc = (nan1 || wnan) ? fpn_nan_f32() : fma(float(ct[8u * n + 4u + c]), xs1 * ws_i, bv);
                    if (c1_0 != 0xFFFFu && !wnan) {
                        acc = fma(v1_0, fpn_sf_exact_w(mode, w, s, extra, gn_i, c1_0, p.K, bn, bk, bk_p2, bk_sh, gpr, p.gm), acc);
                        if (c1_1 != 0xFFFFu) acc = fma(v1_1, fpn_sf_exact_w(mode, w, s, extra, gn_i, c1_1, p.K, bn, bk, bk_p2, bk_sh, gpr, p.gm), acc);
                        if (c1_2 != 0xFFFFu) acc = fma(v1_2, fpn_sf_exact_w(mode, w, s, extra, gn_i, c1_2, p.K, bn, bk, bk_p2, bk_sh, gpr, p.gm), acc);
                        if (c1_3 != 0xFFFFu) acc = fma(v1_3, fpn_sf_exact_w(mode, w, s, extra, gn_i, c1_3, p.K, bn, bk, bk_p2, bk_sh, gpr, p.gm), acc);
                    }
                    y[ulong(rm1) * p.N + gn_i] = acc;
                }
            }
        }
    }
}

kernel void be_m5_fpi_scaled_fullk_nax_64x64(
    device const uint8_t *w [[buffer(0)]], device const uint8_t *s [[buffer(1)]],
    device const uint8_t *extra [[buffer(2)]], device const int8_t *x_i8 [[buffer(3)]],
    device const float *x_sc [[buffer(4)]], device const uint16_t *out_col [[buffer(5)]],
    device const float *out_val [[buffer(6)]], device const float *bias [[buffer(7)]],
    device float *y [[buffer(8)]], constant FpiNaxP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16)));
    threadgroup float Sw[64] __attribute__((aligned(16)));
    fpn_scaled_fullk_nax_core<64u>(w, s, extra, x_i8, x_sc, out_col, out_val, bias, y, p, Ws, Sw, tgid, tid, lane, sg);
}

kernel void be_m5_fpi_scaled_fullk_nax_128x64(
    device const uint8_t *w [[buffer(0)]], device const uint8_t *s [[buffer(1)]],
    device const uint8_t *extra [[buffer(2)]], device const int8_t *x_i8 [[buffer(3)]],
    device const float *x_sc [[buffer(4)]], device const uint16_t *out_col [[buffer(5)]],
    device const float *out_val [[buffer(6)]], device const float *bias [[buffer(7)]],
    device float *y [[buffer(8)]], constant FpiNaxP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16)));
    threadgroup float Sw[64] __attribute__((aligned(16)));
    fpn_scaled_fullk_nax_core<128u>(w, s, extra, x_i8, x_sc, out_col, out_val, bias, y, p, Ws, Sw, tgid, tid, lane, sg);
}

/* ============================================================================
 * 2E. 1-Pass Double-Buffered Native BF16 NAX for Smaller Matrices (M < 128 or N*K < 4M)
 *     Zero INT8 activation/weight quantization error, ZERO b_nax_w DRAM write!
 *     Covers FP8 E4M3 (0), FP8 E5M2 (1), MXFP8 (2), MXFP4 (3), NVFP4 (4), NF4 (5)!
 *     TG SRAM: sX[64 * 40] (5,120 B) + sW[64 * 40] (5,120 B) = 10,240 B (10.0 KiB)!
 * ============================================================================ */
kernel void be_m5_fpi_scaled_bf16_nax_64x64(
    device const uint8_t *w [[buffer(0)]], device const uint8_t *s [[buffer(1)]],
    device const uint8_t *extra [[buffer(2)]], device const float *x [[buffer(3)]],
    device const float *bias [[buffer(4)]], device float *y [[buffer(5)]],
    constant FpiNaxP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint LD = 40u;
    threadgroup bfloat sX[64 * LD] __attribute__((aligned(16)));
    threadgroup bfloat sW[64 * LD] __attribute__((aligned(16))); /* 10,240 B total (10.0 KiB)! */
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint mode = FC_FPI_MODE;
    const bool is_fp8 = (mode <= 2u), is_mx8 = (mode == 2u), is_e5m2 = (mode == 1u);
    const bool is_fp4 = (mode == 3u || mode == 4u), is_nv4 = (mode == 4u), is_nf4 = (mode == 5u);
    const uint bn = (mode <= 1u) ? max(1u, p.p0) : 1u;
    const uint bk = (mode <= 1u) ? ((p.p1 > 0u) ? p.p1 : p.K)
                  : (is_mx8 ? 32u : (is_nv4 ? 16u : (is_fp4 ? 32u : max(16u, p.p0))));
    const bool bk_p2 = ((bk & (bk - 1u)) == 0u);
    const uint bk_sh = bk_p2 ? ctz(bk) : 0u;
    const uint gpr = (p.K + bk - 1u) / bk;
    device const float *nf4_lut = is_nf4 ? (device const float *)extra : nullptr;
    device const uint16_t *nf4_s = is_nf4 ? (device const uint16_t *)s : nullptr;

    const uint lr = tid >> 1u, h16 = tid & 1u;
    const uint gx = m0 + lr, gw = n0 + lr;
    const uint r_base = m0 + sg * 16u;
    const bool sg_act = (r_base < p.M);

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 32, 16>; using a_ten = tensor<threadgroup bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>; using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;
    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* Stage X[64, 32] */
        threadgroup bfloat *dx = sX + lr * LD + h16 * 16u;
        uint col = k0 + h16 * 16u;
        if (gx < p.M) {
            for (uint j = 0u; j < 16u; ++j) dx[j] = (col + j < p.K) ? fpn_f32_to_bf16_ns(x[ulong(gx) * p.K + col + j]) : bfloat(0.0f);
        } else {
            for (uint j = 0u; j < 16u; ++j) dx[j] = bfloat(0.0f);
        }
        /* Stage W[64, 32] */
        threadgroup bfloat *dw = sW + lr * LD + h16 * 16u;
        if (gw < p.N && col + 16u <= p.K) {
            if (is_fp8) {
                uint4 q = uint4(*(device const packed_uint4 *)(w + ulong(gw) * p.K + col));
                uint g = bk_p2 ? (col >> bk_sh) : (col / bk);
                float sc = is_mx8 ? fpn_ue8m0_ns(s[ulong(gw) * gpr + g])
                                  : (((device const float *)s)[ulong(gw / bn) * gpr + g]);
                float4 v0 = (is_e5m2 ? fpn_fp8_e5m2x4_ns(q.x) : fpn_fp8_e4m3x4_ns(q.x)) * sc;
                float4 v1 = (is_e5m2 ? fpn_fp8_e5m2x4_ns(q.y) : fpn_fp8_e4m3x4_ns(q.y)) * sc;
                float4 v2 = (is_e5m2 ? fpn_fp8_e5m2x4_ns(q.z) : fpn_fp8_e4m3x4_ns(q.z)) * sc;
                float4 v3 = (is_e5m2 ? fpn_fp8_e5m2x4_ns(q.w) : fpn_fp8_e4m3x4_ns(q.w)) * sc;
                dw[0]=fpn_f32_to_bf16_ns(v0.x); dw[1]=fpn_f32_to_bf16_ns(v0.y); dw[2]=fpn_f32_to_bf16_ns(v0.z); dw[3]=fpn_f32_to_bf16_ns(v0.w);
                dw[4]=fpn_f32_to_bf16_ns(v1.x); dw[5]=fpn_f32_to_bf16_ns(v1.y); dw[6]=fpn_f32_to_bf16_ns(v1.z); dw[7]=fpn_f32_to_bf16_ns(v1.w);
                dw[8]=fpn_f32_to_bf16_ns(v2.x); dw[9]=fpn_f32_to_bf16_ns(v2.y); dw[10]=fpn_f32_to_bf16_ns(v2.z); dw[11]=fpn_f32_to_bf16_ns(v2.w);
                dw[12]=fpn_f32_to_bf16_ns(v3.x); dw[13]=fpn_f32_to_bf16_ns(v3.y); dw[14]=fpn_f32_to_bf16_ns(v3.z); dw[15]=fpn_f32_to_bf16_ns(v3.w);
            } else if (is_fp4) {
                uint2 q = uint2(*(device const packed_uint2 *)(((device const uint *)w) + ulong(gw) * (p.K >> 3u) + (col >> 3u)));
                uint g = is_nv4 ? (col >> 4u) : (col >> 5u);
                float sc = is_nv4 ? fpn_fp8_e4m3_ns(s[ulong(gw) * gpr + g]) : fpn_ue8m0_ns(s[ulong(gw) * gpr + g]);
                float4 v0 = fpn_e2m1x4_f4(q.x) * sc, v1 = fpn_e2m1x4_f4(q.x >> 16u) * sc;
                float4 v2 = fpn_e2m1x4_f4(q.y) * sc, v3 = fpn_e2m1x4_f4(q.y >> 16u) * sc;
                dw[0]=fpn_f32_to_bf16_ns(v0.x); dw[1]=fpn_f32_to_bf16_ns(v0.y); dw[2]=fpn_f32_to_bf16_ns(v0.z); dw[3]=fpn_f32_to_bf16_ns(v0.w);
                dw[4]=fpn_f32_to_bf16_ns(v1.x); dw[5]=fpn_f32_to_bf16_ns(v1.y); dw[6]=fpn_f32_to_bf16_ns(v1.z); dw[7]=fpn_f32_to_bf16_ns(v1.w);
                dw[8]=fpn_f32_to_bf16_ns(v2.x); dw[9]=fpn_f32_to_bf16_ns(v2.y); dw[10]=fpn_f32_to_bf16_ns(v2.z); dw[11]=fpn_f32_to_bf16_ns(v2.w);
                dw[12]=fpn_f32_to_bf16_ns(v3.x); dw[13]=fpn_f32_to_bf16_ns(v3.y); dw[14]=fpn_f32_to_bf16_ns(v3.z); dw[15]=fpn_f32_to_bf16_ns(v3.w);
            } else {
                uint2 q = uint2(*(device const packed_uint2 *)(((device const uint *)w) + ulong(gw) * (p.K >> 3u) + (col >> 3u)));
                float sc = fpn_bf16(nf4_s[ulong(gw) * gpr + (col >> bk_sh)]);
                for (uint j = 0u; j < 8u; ++j) {
                    dw[j]      = fpn_f32_to_bf16_ns(nf4_lut[(q.x >> (j * 4u)) & 15u] * sc);
                    dw[8u + j] = fpn_f32_to_bf16_ns(nf4_lut[(q.y >> (j * 4u)) & 15u] * sc);
                }
            }
        } else {
            for (uint j = 0u; j < 16u; ++j) dw[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            a_ten tA(sX + (sg * 16u) * LD, a_ext(), array<int, 2>{1, int(LD)});
            b_ten tB(sW, b_ext(), array<int, 2>{1, int(LD)});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!sg_act) return;
    const short2 sc = fpn_frag_coord(lane);
    const uint rm0 = r_base + uint(sc.y), rm1 = rm0 + 8u, fn = uint(sc.x);
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    const float post_sc = is_fp4 ? p.gm : 1.0f;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        uint cn = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn = cn + c;
            if (gn < p.N) {
                float bv = (p.p2 & 1u) ? bias[gn] : 0.0f;
                if (vr0) y[ulong(rm0) * p.N + gn] = fma(ct[8u * n + c], post_sc, bv);
                if (vr1) y[ulong(rm1) * p.N + gn] = fma(ct[8u * n + 4u + c], post_sc, bv);
            }
        }
    }
}

/* ============================================================================
 * 2F. 1-Pass Double-Buffered 1-Barrier INT4 (AWQ/GPTQ/CT W4A16) & Group-INT8 NAX
 *     Supports gs in {64, 128} (fixes AWQ/GPTQ/CT gs=128 2-pass b_nax_w cliff!)
 *     2x K-amortization when gs == 128 (2 NAX MMAs per FP32 rescale!)
 *     FC_FPI_MODE: 0=INT4 W4A16, 1=INT8 Group-Scaled (u8+128 -> ^0x80808080u)
 *     TG SRAM: Ws[2*64*80] (10,240 B) + Meta[2*64] (1,024 B) = 11,264 B (11.0 KiB)!
 * ============================================================================ */
template <uint BM>
inline void fpn_int_grp_nax_core(
    device const uint *w,
    device const uint16_t *s,
    device const uint16_t *b,
    device const int8_t *x_i8,
    device const float2 *x_sb64, /* {scale, scale * qsum} per 64-elem group */
    device const float *bias,
    device float *y,
    constant FpiNaxP &p,
    threadgroup int8_t *Ws,
    threadgroup float2 *Meta, /* {w_scale, b_eff = b + off * s} */
    uint2 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    constexpr uint NT = (BM / 16u) * 32u;
    constexpr uint TPR = NT / 64u;
    const uint n0 = tgid.x * 64u, m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool is_i8 = (FC_FPI_MODE == 1u);
    const float off_f = is_i8 ? 128.0f : 8.0f;
    const uint gsh = p.p1; /* 6 (gs=64) or 7 (gs=128) */
    const uint wpr = is_i8 ? (p.K >> 2u) : (p.K >> 3u);
    const uint gpr = p.K >> gsh;
    const uint Kg64 = p.K >> 6u;

    const uint lr = tid / TPR, sub_l = tid % TPR;
    const uint gn = min(n0 + lr, p.N - 1u);
    const bool vr = (n0 + lr < p.N);
    device const uint *wr = w + ulong(gn) * wpr;

    uint4 reg0 = uint4(0u), reg1 = uint4(0u);
    float2 meta_reg = float2(0.0f);

    #define FPN_IG_FETCH(IT_V) do { \
        if (!vr) { reg0 = uint4(0u); reg1 = uint4(0u); meta_reg = float2(0.0f); } \
        else { \
            uint k0_f = (IT_V) * 64u; \
            if (sub_l == 0u) { \
                uint g = k0_f >> gsh; \
                float sc_v = fpn_bf16(s[ulong(gn) * gpr + g]); \
                float bi_v = fpn_bf16(b[ulong(gn) * gpr + g]); \
                meta_reg = float2(sc_v, fma(off_f, sc_v, bi_v)); \
            } \
            if (is_i8) { \
                if constexpr (TPR == 4u) { \
                    reg0 = uint4(*(device const packed_uint4 *)(wr + (k0_f >> 2u) + sub_l * 4u)) ^ uint4(0x80808080u); \
                } else { \
                    reg0 = uint4(*(device const packed_uint4 *)(wr + (k0_f >> 2u) + sub_l * 8u)) ^ uint4(0x80808080u); \
                    reg1 = uint4(*(device const packed_uint4 *)(wr + (k0_f >> 2u) + sub_l * 8u + 4u)) ^ uint4(0x80808080u); \
                } \
            } else { \
                if constexpr (TPR == 4u) { \
                    uint2 q2 = uint2(*(device const packed_uint2 *)(wr + (k0_f >> 3u) + sub_l * 2u)); \
                    reg0 = fpn_unpack_i4_16(q2); \
                } else { \
                    uint4 q4 = uint4(*(device const packed_uint4 *)(wr + (k0_f >> 3u) + sub_l * 4u)); \
                    reg0 = fpn_unpack_i4_16(uint2(q4.x, q4.y)); \
                    reg1 = fpn_unpack_i4_16(uint2(q4.z, q4.w)); \
                } \
            } \
        } \
    } while (0)
    #define FPN_IG_STORE(BUF_V) do { \
        threadgroup uint8_t *dst = (threadgroup uint8_t *)(Ws + (BUF_V) * TILE_SZ + lr * BK_PAD); \
        if constexpr (TPR == 4u) { \
            *(threadgroup uint4 *)(dst + sub_l * 16u) = reg0; \
        } else { \
            *(threadgroup uint4 *)(dst + sub_l * 32u) = reg0; \
            *(threadgroup uint4 *)(dst + sub_l * 32u + 16u) = reg1; \
        } \
        if (sub_l == 0u) Meta[(BUF_V) * 64u + lr] = meta_reg; \
    } while (0)

    const short2 sc = fpn_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = m0 + sg * 16u;
    const bool sg_act = (r_base < p.M);
    const uint rm0 = r_base + fm, rm1 = rm0 + 8u;
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    const uint rb_safe = sg_act ? r_base : 0u;
    const uint rows_v = sg_act ? min(16u, p.M - r_base) : 1u;
    device const float2 *xsb0 = x_sb64 + ulong(vr0 ? rm0 : (p.M - 1u)) * Kg64;
    device const float2 *xsb1 = x_sb64 + ulong(vr1 ? rm1 : (p.M - 1u)) * Kg64;

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>; using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using a_fext = extents<int, 64, 16>; using a_ften = tensor<device int8_t, a_fext, tensor_inline>;
    using b_ext = extents<int, 64, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct = op.template get_destination_cooperative_tensor<a_ften, b_ten, int32_t>();

    vec<float, 8> a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    FPN_IG_FETCH(0u); FPN_IG_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool full_m = (r_base + 16u <= p.M);
    for (uint it = 0u; it < Kg64; ++it) {
        uint cur = it & 1u, nxt = cur ^ 1u;
        bool more = (it + 1u < Kg64);
        if (more) FPN_IG_FETCH(it + 1u);
        if (sg_act) {
            b_ten tB(Ws + cur * TILE_SZ, b_ext(), array<int, 2>{1, int(BK_PAD)});
            if (full_m) {
                a_ften tA((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + it * 64u), a_fext(), array<int, 2>{1, int(p.K)});
                op.run(tA, tB, ct);
            } else {
                a_ten tA((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + it * 64u), dextents<int, 2>(64, int(rows_v)), array<int, 2>{1, int(p.K)});
                op.run(tA, tB, ct);
            }

            float2 xm0 = vr0 ? xsb0[it] : float2(0.0f);
            float2 xm1 = vr1 ? xsb1[it] : float2(0.0f);
            threadgroup const float2 *mp = Meta + cur * 64u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                float2 w0 = mp[fn + c], w1 = mp[16u + fn + c], w2 = mp[32u + fn + c], w3 = mp[48u + fn + c];
                a0[c]      = fma(float(ct[c]),       xm0.x * w0.x, fma(xm0.y, w0.y, a0[c]));
                a0[4u + c] = fma(float(ct[4u + c]),  xm1.x * w0.x, fma(xm1.y, w0.y, a0[4u + c]));
                a1[c]      = fma(float(ct[8u + c]),  xm0.x * w1.x, fma(xm0.y, w1.y, a1[c]));
                a1[4u + c] = fma(float(ct[12u + c]), xm1.x * w1.x, fma(xm1.y, w1.y, a1[4u + c]));
                a2[c]      = fma(float(ct[16u + c]), xm0.x * w2.x, fma(xm0.y, w2.y, a2[c]));
                a2[4u + c] = fma(float(ct[20u + c]), xm1.x * w2.x, fma(xm1.y, w2.y, a2[4u + c]));
                a3[c]      = fma(float(ct[24u + c]), xm0.x * w3.x, fma(xm0.y, w3.y, a3[c]));
                a3[4u + c] = fma(float(ct[28u + c]), xm1.x * w3.x, fma(xm1.y, w3.y, a3[4u + c]));
            }
        }
        if (more) FPN_IG_STORE(nxt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef FPN_IG_FETCH
    #undef FPN_IG_STORE

    if (!sg_act) return;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        vec<float, 8> an = (n == 0u) ? a0 : ((n == 1u) ? a1 : ((n == 2u) ? a2 : a3));
        uint cn = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn_i = cn + c;
            if (gn_i < p.N) {
                float bv = (p.p2 & 1u) ? bias[gn_i] : 0.0f;
                if (vr0) y[ulong(rm0) * p.N + gn_i] = an[c] + bv;
                if (vr1) y[ulong(rm1) * p.N + gn_i] = an[4u + c] + bv;
            }
        }
    }
}

kernel void be_m5_fpi_int_grp_nax_64x64(
    device const uint *w [[buffer(0)]], device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]], device const int8_t *x_i8 [[buffer(3)]],
    device const float2 *x_sb64 [[buffer(4)]], device const float *bias [[buffer(5)]],
    device float *y [[buffer(6)]], constant FpiNaxP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16)));
    threadgroup float2 Meta[2 * 64] __attribute__((aligned(16)));
    fpn_int_grp_nax_core<64u>(w, s, b, x_i8, x_sb64, bias, y, p, Ws, Meta, tgid, tid, lane, sg);
}

kernel void be_m5_fpi_int_grp_nax_128x64(
    device const uint *w [[buffer(0)]], device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]], device const int8_t *x_i8 [[buffer(3)]],
    device const float2 *x_sb64 [[buffer(4)]], device const float *bias [[buffer(5)]],
    device float *y [[buffer(6)]], constant FpiNaxP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16)));
    threadgroup float2 Meta[2 * 64] __attribute__((aligned(16)));
    fpn_int_grp_nax_core<128u>(w, s, b, x_i8, x_sb64, bias, y, p, Ws, Meta, tgid, tid, lane, sg);
}

/* ============================================================================
 * 2G. Sorted-MoE NAX BM=64 for MXFP4 / NVFP4 (with optional per-expert bias!)
 *     TG SRAM: sX[64 * 40] + sW[64 * 40] = 10,240 B (10.0 KiB), 0 b_nax_w!
 * ============================================================================ */
kernel void be_m5_fpi_moe_gu_fp4_nax(
    device const uint *gw [[buffer(0)]], device const uint8_t *gs [[buffer(1)]], device const float *ggm [[buffer(2)]],
    device const uint *uw [[buffer(3)]], device const uint8_t *us [[buffer(4)]], device const float *ugm [[buffer(5)]],
    device const float *gb [[buffer(6)]], device const float *ub [[buffer(7)]],
    device const float *x [[buffer(8)]], device const uint *sorted_tok_ids [[buffer(9)]],
    device const uint4 *tile_table [[buffer(10)]], device const uint *total_tiles [[buffer(11)]],
    device float *act [[buffer(12)]], constant FpiNaxMoeFp4P &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint LD = 40u;
    threadgroup bfloat sBuf[128 * LD] __attribute__((aligned(16))); /* 10,240 B */
    threadgroup bfloat *sX = sBuf;
    threadgroup bfloat *sW = sBuf + 64u * LD;

    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 64u);
    if (rc == 0u) return;

    const bool is_nv = (p.is_nv != 0u);
    const uint wpr = p.K >> 3u, spr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    const uint xr = sg * 16u + (lane & 15u), xh = (lane >> 4u) * 16u;
    const uint tok = (xr < rc) ? (sorted_tok_ids[row0 + xr] / p.tk) : 0u;
    device const float *xrow = x + ulong(tok) * p.K;

    const uint is_up = sg >> 1u;
    const uint lr32 = (sg & 1u) * 16u + (lane & 15u);
    const uint h16 = lane >> 4u;
    const uint gr = n0 + lr32;
    const bool vr = (gr < p.N);
    const ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
    device const uint *wrow = ((is_up == 0u) ? gw : uw) + erow * wpr;
    device const uint8_t *srow = ((is_up == 0u) ? gs : us) + erow * spr;

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 32, 32>; using a_ten = tensor<threadgroup bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 32>; using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;
    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint r_base = sg_m * 32u, w_base = sg_n * 32u;
    const bool sg_act = (r_base < rc);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        threadgroup bfloat *dx = sX + xr * LD + xh;
        if (xr < rc) {
            for (uint j = 0u; j < 16u; ++j) dx[j] = fpn_f32_to_bf16_ns(xrow[k0 + xh + j]);
        } else {
            for (uint j = 0u; j < 16u; ++j) dx[j] = bfloat(0.0f);
        }
        threadgroup bfloat *dw = sW + (is_up * 32u + lr32) * LD + h16 * 16u;
        if (vr) {
            uint col = k0 + h16 * 16u;
            uint2 q = uint2(*(device const packed_uint2 *)(wrow + (col >> 3u)));
            float sc = is_nv ? fpn_fp8_e4m3_ns(srow[col >> 4u]) : fpn_ue8m0_ns(srow[col >> 5u]);
            float4 v0 = fpn_e2m1x4_f4(q.x) * sc, v1 = fpn_e2m1x4_f4(q.x >> 16u) * sc;
            float4 v2 = fpn_e2m1x4_f4(q.y) * sc, v3 = fpn_e2m1x4_f4(q.y >> 16u) * sc;
            dw[0]=fpn_f32_to_bf16_ns(v0.x); dw[1]=fpn_f32_to_bf16_ns(v0.y); dw[2]=fpn_f32_to_bf16_ns(v0.z); dw[3]=fpn_f32_to_bf16_ns(v0.w);
            dw[4]=fpn_f32_to_bf16_ns(v1.x); dw[5]=fpn_f32_to_bf16_ns(v1.y); dw[6]=fpn_f32_to_bf16_ns(v1.z); dw[7]=fpn_f32_to_bf16_ns(v1.w);
            dw[8]=fpn_f32_to_bf16_ns(v2.x); dw[9]=fpn_f32_to_bf16_ns(v2.y); dw[10]=fpn_f32_to_bf16_ns(v2.z); dw[11]=fpn_f32_to_bf16_ns(v2.w);
            dw[12]=fpn_f32_to_bf16_ns(v3.x); dw[13]=fpn_f32_to_bf16_ns(v3.y); dw[14]=fpn_f32_to_bf16_ns(v3.z); dw[15]=fpn_f32_to_bf16_ns(v3.w);
        } else {
            for (uint j = 0u; j < 16u; ++j) dw[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            a_ten tA(sX + r_base * LD, a_ext(), array<int, 2>{1, int(LD)});
            b_ten tB(sW + w_base * LD, b_ext(), array<int, 2>{1, int(LD)});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float g_gm = is_nv ? ggm[eid] : 1.0f;
    float u_gm = is_nv ? ugm[eid] : 1.0f;
    threadgroup float *sOut = (threadgroup float *)sBuf;
    using out_ten = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>;
    uint npass = (rc > 32u) ? 2u : 1u;
    for (uint pass = 0u; pass < npass; ++pass) {
        if (sg_m == pass) {
            out_ten tO(sOut + sg_n * 1024u, extents<int, 32, 32>(), array<int, 2>{1, 32});
            ct.store(tO);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_base = pass * 32u, h_rows = min(32u, rc - h_base);
        for (uint idx = tid; idx < h_rows * 32u; idx += 128u) {
            uint r = idx >> 5u, c = idx & 31u;
            if (n0 + c < p.N) {
                float gv = sOut[idx] * g_gm + ((p.has_bias & 1u) ? gb[ulong(eid) * p.N + n0 + c] : 0.0f);
                float uv = sOut[1024u + idx] * u_gm + ((p.has_bias & 2u) ? ub[ulong(eid) * p.N + n0 + c] : 0.0f);
                act[ulong(row0 + h_base + r) * p.N + n0 + c] = fpn_act_mul(gv, uv, p.ak);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m5_fpi_moe_dn_fp4_nax(
    device const uint *w [[buffer(0)]], device const uint8_t *s [[buffer(1)]], device const float *gm [[buffer(2)]],
    device const float *db [[buffer(3)]], device const float *act [[buffer(4)]],
    device const uint4 *tile_table [[buffer(5)]], device const uint *total_tiles [[buffer(6)]],
    device float *sdn [[buffer(7)]], constant FpiNaxMoeFp4P &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint LD = 40u;
    threadgroup bfloat sX[64 * LD] __attribute__((aligned(16)));
    threadgroup bfloat sW[64 * LD] __attribute__((aligned(16))); /* 10,240 B */
    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 64u);
    if (rc == 0u) return;

    const bool is_nv = (p.is_nv != 0u);
    const uint wpr = p.K >> 3u, spr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    const uint xr = sg * 16u + (lane & 15u), xh = (lane >> 4u) * 16u;
    device const float *xrow = act + ulong(row0 + xr) * p.K;
    const uint lr = xr, h16 = lane >> 4u, gr = n0 + lr;
    const bool vr = (gr < p.N);
    const ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
    device const uint *wrow = w + erow * wpr;
    device const uint8_t *srow = s + erow * spr;

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 32, 32>; using a_ten = tensor<threadgroup bfloat, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 32>; using b_ten = tensor<threadgroup bfloat, b_ext, tensor_inline>;
    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint r_base = sg_m * 32u, c_base = sg_n * 32u;
    const bool sg_act = (r_base < rc) && (n0 + c_base < p.N);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        threadgroup bfloat *dx = sX + xr * LD + xh;
        if (xr < rc) { for (uint j = 0u; j < 16u; ++j) dx[j] = fpn_f32_to_bf16_ns(xrow[k0 + xh + j]); }
        else         { for (uint j = 0u; j < 16u; ++j) dx[j] = bfloat(0.0f); }
        threadgroup bfloat *dw = sW + lr * LD + h16 * 16u;
        if (vr) {
            uint col = k0 + h16 * 16u;
            uint2 q = uint2(*(device const packed_uint2 *)(wrow + (col >> 3u)));
            float sc = is_nv ? fpn_fp8_e4m3_ns(srow[col >> 4u]) : fpn_ue8m0_ns(srow[col >> 5u]);
            float4 v0 = fpn_e2m1x4_f4(q.x) * sc, v1 = fpn_e2m1x4_f4(q.x >> 16u) * sc;
            float4 v2 = fpn_e2m1x4_f4(q.y) * sc, v3 = fpn_e2m1x4_f4(q.y >> 16u) * sc;
            dw[0]=fpn_f32_to_bf16_ns(v0.x); dw[1]=fpn_f32_to_bf16_ns(v0.y); dw[2]=fpn_f32_to_bf16_ns(v0.z); dw[3]=fpn_f32_to_bf16_ns(v0.w);
            dw[4]=fpn_f32_to_bf16_ns(v1.x); dw[5]=fpn_f32_to_bf16_ns(v1.y); dw[6]=fpn_f32_to_bf16_ns(v1.z); dw[7]=fpn_f32_to_bf16_ns(v1.w);
            dw[8]=fpn_f32_to_bf16_ns(v2.x); dw[9]=fpn_f32_to_bf16_ns(v2.y); dw[10]=fpn_f32_to_bf16_ns(v2.z); dw[11]=fpn_f32_to_bf16_ns(v2.w);
            dw[12]=fpn_f32_to_bf16_ns(v3.x); dw[13]=fpn_f32_to_bf16_ns(v3.y); dw[14]=fpn_f32_to_bf16_ns(v3.z); dw[15]=fpn_f32_to_bf16_ns(v3.w);
        } else {
            for (uint j = 0u; j < 16u; ++j) dw[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            a_ten tA(sX + r_base * LD, a_ext(), array<int, 2>{1, int(LD)});
            b_ten tB(sW + c_base * LD, b_ext(), array<int, 2>{1, int(LD)});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_act) {
        float d_gm = is_nv ? gm[eid] : 1.0f;
        uint cols = min(32u, p.N - (n0 + c_base));
        uint srows = min(32u, rc - r_base);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                auto idx = ct.get_multidimensional_index(i);
                uint lr_o = uint(idx[1]), lc_o = uint(idx[0]);
                if (lr_o < srows && lc_o < cols) {
                    uint gn_o = n0 + c_base + lc_o;
                    float bv = (p.has_bias != 0u) ? db[ulong(eid) * p.N + gn_o] : 0.0f;
                    sdn[ulong(row0 + r_base + lr_o) * p.N + gn_o] = fma(ct[i], d_gm, bv);
                }
            }
        }
    }
}

/* ============================================================================
 * 2G. 1-Pass Single-Walk BM=16 NAX SpecDec Verify Kernels (M=2..16, !strict_m1_parity)
 *     - Native BF16 / FP16: BM=16 x BN=64, execution_simdgroups<4>, 0 B TG GOLD (~0.95x of M=1!)
 *     - Direct INT8:        BM=16 x BN=32, execution_simdgroups<4>, 0 B TG GOLD (~1.10x of M=1!)
 *     - Scaled FP8/MXFP8/MXFP4/NVFP4/NF4/INT4/INT8_GRP: BM=16 x BN=32 x BK=128, 12.0 KiB TG,
 *       1 single dispatch (inline x cast -> sX + weight decode -> sW, ZERO b_nax_w!)
 * ============================================================================ */
template <typename W_T>
inline void fpn_fp_v16_nax_core(
    device const W_T *w, device const W_T *x_fp, device const float *bias, device float *y,
    constant FpiNaxP &p, uint2 tgid)
{
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint rows = min(16u, p.M - m0), cols = min(64u, p.N - n0);
    constexpr auto desc = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_t = tensor<device W_T, dextents<int, 2>, tensor_inline>;
    dev_t tA((device W_T *)(x_fp + ulong(m0) * p.K), dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_t tB((device W_T *)(w + ulong(n0) * p.K), dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.template get_destination_cooperative_tensor<dev_t, dev_t, float>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = m0 + lr, gn = n0 + lc;
                float bv = ((p.p2 & 1u) != 0u) ? bias[gn] : 0.0f;
                y[ulong(gm) * p.N + gn] = ct[i] + bv;
            }
        }
    }
}

kernel void be_m5_fpi_bf16_v16_nax(
    device const bfloat *w [[buffer(0)]], device const bfloat *x_fp [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
    constant FpiNaxP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]])
{
    fpn_fp_v16_nax_core<bfloat>(w, x_fp, bias, y, p, tgid);
}

kernel void be_m5_fpi_fp16_v16_nax(
    device const half *w [[buffer(0)]], device const half *x_fp [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
    constant FpiNaxP &p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]])
{
    fpn_fp_v16_nax_core<half>(w, x_fp, bias, y, p, tgid);
}

kernel void be_m5_fpi_int8_dir_v16_nax(
    device const uint8_t *w [[buffer(0)]], device const float *w_sc [[buffer(1)]],
    device const int8_t *x_i8 [[buffer(2)]], device const float *x_sc [[buffer(3)]],
    device const uint16_t *out_col [[buffer(4)]], device const float *out_val [[buffer(5)]],
    device const float *bias [[buffer(6)]], device float *y [[buffer(7)]],
    constant FpiNaxP &p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint rows = min(16u, p.M - m0), cols = min(32u, p.N - n0);
    const bool use_out = ((p.p2 & 2u) != 0u);
    constexpr auto desc = matmul2d_descriptor(
        16, 32, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_i8_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    dev_i8_t tA((device int8_t *)(x_i8 + ulong(m0) * p.K), dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_i8_t tB((device int8_t *)(w + ulong(n0) * p.K), dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_i8_t, dev_i8_t, int32_t>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = m0 + lr, gn = n0 + lc;
                float xs = x_sc[gm], ws = w_sc[gn];
                if (!fpn_is_finite(xs) || !fpn_is_finite(ws)) {
                    y[ulong(gm) * p.N + gn] = fpn_nan_f32();
                } else {
                    float bv = ((p.p2 & 1u) != 0u) ? bias[gn] : 0.0f;
                    float acc = fma(float(ct[i]), xs * ws, bv);
                    if (use_out) {
                        ulong ob = ulong(gm) * 4ul;
                        uint c0 = out_col[ob];
                        if (c0 != 0xFFFFu) {
                            device const int8_t *wr = (device const int8_t *)(w + ulong(gn) * p.K);
                            acc = fma(out_val[ob], float(wr[c0]) * ws, acc);
                            uint c1 = out_col[ob + 1u];
                            if (c1 != 0xFFFFu) acc = fma(out_val[ob + 1u], float(wr[c1]) * ws, acc);
                            uint c2 = out_col[ob + 2u];
                            if (c2 != 0xFFFFu) acc = fma(out_val[ob + 2u], float(wr[c2]) * ws, acc);
                            uint c3 = out_col[ob + 3u];
                            if (c3 != 0xFFFFu) acc = fma(out_val[ob + 3u], float(wr[c3]) * ws, acc);
                        }
                    }
                    y[ulong(gm) * p.N + gn] = acc;
                }
            }
        }
    }
}

/* 1-Dispatch Single-Walk BM=16 x BN=32 x BK=128 BF16 NAX for ALL Scaled FP & Base INT Formats
 * FC_FPI_MODE: 0=E4M3, 1=E5M2, 2=MXFP8, 3=MXFP4, 4=NVFP4, 5=NF4, 6=INT4_G, 7=INT8_G.
 * TG SRAM: sX[16*128] (4,096 B) + sW[32*128] (8,192 B) = 12,288 B (12.0 KiB, MaxT=1024, 0 spills!) */
kernel void be_m5_fpi_scaled_v16_nax(
    device const uint8_t *w [[buffer(0)]], device const uint8_t *s [[buffer(1)]],
    device const uint8_t *extra [[buffer(2)]], device const float *x [[buffer(3)]],
    device const float *bias [[buffer(4)]], device float *y [[buffer(5)]],
    constant FpiNaxP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat sX[16u * 128u] __attribute__((aligned(16))); /* 4,096 B */
    threadgroup bfloat sW[32u * 128u] __attribute__((aligned(16))); /* 8,192 B -> 12.0 KiB! */
    const uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint rows = min(16u, p.M - m0), cols = min(32u, p.N - n0);
    const uint mode = FC_FPI_MODE;
    const bool is_mx8 = (mode == 2u), is_e5m2 = (mode == 1u);
    const bool is_fp4 = (mode == 3u || mode == 4u), is_nv4 = (mode == 4u);
    const uint bn = (mode <= 1u) ? max(1u, p.p0) : 1u;
    const uint bk = (mode <= 1u) ? ((p.p1 > 0u) ? p.p1 : p.K)
                  : (is_mx8 ? 32u : (is_nv4 ? 16u : (is_fp4 ? 32u : max(16u, p.p0))));
    const bool bk_p2 = ((bk & (bk - 1u)) == 0u);
    const uint bk_sh = bk_p2 ? ctz(bk) : 0u;
    const uint gpr = (p.K + bk - 1u) / bk;

    const uint xr_l = tid >> 3u, xc_l = (tid & 7u) << 4u; /* 128T -> 16 rows x 16 elems */
    const uint wr_l = tid >> 2u, wc_l = (tid & 3u) << 5u; /* 128T -> 32 rows x 32 elems */
    const uint gn = n0 + wr_l;
    const bool vr = (gn < p.N);

    constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using a_t = tensor<threadgroup bfloat, extents<int, 128, 16>, tensor_inline>;
    using b_t = tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_t, b_t, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    #define FPN_V16_STBF4(DST, V4) do { \
        (DST)[0] = fpn_f32_to_bf16_ns((V4).x); (DST)[1] = fpn_f32_to_bf16_ns((V4).y); \
        (DST)[2] = fpn_f32_to_bf16_ns((V4).z); (DST)[3] = fpn_f32_to_bf16_ns((V4).w); \
    } while (0)

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        threadgroup bfloat *dx = sX + xr_l * 128u + xc_l;
        if (m0 + xr_l < p.M) {
            device const float *xp = x + ulong(m0 + xr_l) * p.K + k0 + xc_l;
            float4 x0 = float4(*(device const packed_float4 *)(xp + 0u));
            float4 x1 = float4(*(device const packed_float4 *)(xp + 4u));
            float4 x2 = float4(*(device const packed_float4 *)(xp + 8u));
            float4 x3 = float4(*(device const packed_float4 *)(xp + 12u));
            FPN_V16_STBF4(dx +  0u, x0); FPN_V16_STBF4(dx +  4u, x1);
            FPN_V16_STBF4(dx +  8u, x2); FPN_V16_STBF4(dx + 12u, x3);
        } else {
            for (uint j = 0u; j < 16u; ++j) dx[j] = bfloat(0.0f);
        }

        threadgroup bfloat *dw = sW + wr_l * 128u + wc_l;
        if (vr) {
            uint c = k0 + wc_l;
            if (mode <= 2u) {
                uint4 q0 = uint4(*(device const packed_uint4 *)(w + ulong(gn) * p.K + c));
                uint4 q1 = uint4(*(device const packed_uint4 *)(w + ulong(gn) * p.K + c + 16u));
                uint g = bk_p2 ? (c >> bk_sh) : (c / bk);
                float sc = is_mx8 ? fpn_ue8m0_ns(s[ulong(gn) * gpr + g])
                                  : (((device const float *)s)[ulong(gn / bn) * gpr + g]);
                FPN_V16_STBF4(dw +  0u, (is_e5m2 ? fpn_fp8_e5m2x4_ns(q0.x) : fpn_fp8_e4m3x4_ns(q0.x)) * sc);
                FPN_V16_STBF4(dw +  4u, (is_e5m2 ? fpn_fp8_e5m2x4_ns(q0.y) : fpn_fp8_e4m3x4_ns(q0.y)) * sc);
                FPN_V16_STBF4(dw +  8u, (is_e5m2 ? fpn_fp8_e5m2x4_ns(q0.z) : fpn_fp8_e4m3x4_ns(q0.z)) * sc);
                FPN_V16_STBF4(dw + 12u, (is_e5m2 ? fpn_fp8_e5m2x4_ns(q0.w) : fpn_fp8_e4m3x4_ns(q0.w)) * sc);
                FPN_V16_STBF4(dw + 16u, (is_e5m2 ? fpn_fp8_e5m2x4_ns(q1.x) : fpn_fp8_e4m3x4_ns(q1.x)) * sc);
                FPN_V16_STBF4(dw + 20u, (is_e5m2 ? fpn_fp8_e5m2x4_ns(q1.y) : fpn_fp8_e4m3x4_ns(q1.y)) * sc);
                FPN_V16_STBF4(dw + 24u, (is_e5m2 ? fpn_fp8_e5m2x4_ns(q1.z) : fpn_fp8_e4m3x4_ns(q1.z)) * sc);
                FPN_V16_STBF4(dw + 28u, (is_e5m2 ? fpn_fp8_e5m2x4_ns(q1.w) : fpn_fp8_e4m3x4_ns(q1.w)) * sc);
            } else if (is_fp4) {
                uint4 q = uint4(*(device const packed_uint4 *)(((device const uint *)w) + ulong(gn) * (p.K >> 3u) + (c >> 3u)));
                float sc0 = is_nv4 ? fpn_fp8_e4m3_ns(s[ulong(gn) * gpr + (c >> 4u)]) : fpn_ue8m0_ns(s[ulong(gn) * gpr + (c >> 5u)]);
                float sc1 = is_nv4 ? fpn_fp8_e4m3_ns(s[ulong(gn) * gpr + (c >> 4u) + 1u]) : sc0;
                FPN_V16_STBF4(dw +  0u, fpn_e2m1x4_f4(q.x) * sc0);       FPN_V16_STBF4(dw +  4u, fpn_e2m1x4_f4(q.x >> 16u) * sc0);
                FPN_V16_STBF4(dw +  8u, fpn_e2m1x4_f4(q.y) * sc0);       FPN_V16_STBF4(dw + 12u, fpn_e2m1x4_f4(q.y >> 16u) * sc0);
                FPN_V16_STBF4(dw + 16u, fpn_e2m1x4_f4(q.z) * sc1);       FPN_V16_STBF4(dw + 20u, fpn_e2m1x4_f4(q.z >> 16u) * sc1);
                FPN_V16_STBF4(dw + 24u, fpn_e2m1x4_f4(q.w) * sc1);       FPN_V16_STBF4(dw + 28u, fpn_e2m1x4_f4(q.w >> 16u) * sc1);
            } else if (mode == 6u) {
                uint4 q = uint4(*(device const packed_uint4 *)(((device const uint *)w) + ulong(gn) * (p.K >> 3u) + (c >> 3u)));
                uint g = c >> bk_sh;
                float sc = fpn_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
                float bi = fpn_bf16(((device const uint16_t *)extra)[ulong(gn) * gpr + g]);
                uint qw[4] = { q.x, q.y, q.z, q.w };
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint w32 = qw[j];
                    float4 v0 = fma(float4(float(w32 & 15u), float((w32 >> 4u) & 15u), float((w32 >> 8u) & 15u), float((w32 >> 12u) & 15u)), sc, bi);
                    float4 v1 = fma(float4(float((w32 >> 16u) & 15u), float((w32 >> 20u) & 15u), float((w32 >> 24u) & 15u), float((w32 >> 28u) & 15u)), sc, bi);
                    FPN_V16_STBF4(dw + j * 8u, v0); FPN_V16_STBF4(dw + j * 8u + 4u, v1);
                }
            } else if (mode == 7u) {
                uint4 q0 = uint4(*(device const packed_uint4 *)(w + ulong(gn) * p.K + c));
                uint4 q1 = uint4(*(device const packed_uint4 *)(w + ulong(gn) * p.K + c + 16u));
                uint g = c >> bk_sh;
                float sc = fpn_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
                float bi = fpn_bf16(((device const uint16_t *)extra)[ulong(gn) * gpr + g]);
                FPN_V16_STBF4(dw +  0u, fma(float4(as_type<uchar4>(q0.x)), sc, bi));
                FPN_V16_STBF4(dw +  4u, fma(float4(as_type<uchar4>(q0.y)), sc, bi));
                FPN_V16_STBF4(dw +  8u, fma(float4(as_type<uchar4>(q0.z)), sc, bi));
                FPN_V16_STBF4(dw + 12u, fma(float4(as_type<uchar4>(q0.w)), sc, bi));
                FPN_V16_STBF4(dw + 16u, fma(float4(as_type<uchar4>(q1.x)), sc, bi));
                FPN_V16_STBF4(dw + 20u, fma(float4(as_type<uchar4>(q1.y)), sc, bi));
                FPN_V16_STBF4(dw + 24u, fma(float4(as_type<uchar4>(q1.z)), sc, bi));
                FPN_V16_STBF4(dw + 28u, fma(float4(as_type<uchar4>(q1.w)), sc, bi));
            } else {
                device const float *lut = (device const float *)extra;
                uint4 q = uint4(*(device const packed_uint4 *)(((device const uint *)w) + ulong(gn) * (p.K >> 3u) + (c >> 3u)));
                float sc0 = fpn_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + (c >> bk_sh)]);
                float sc1 = fpn_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + ((c + 16u) >> bk_sh)]);
                uint qw[4] = { q.x, q.y, q.z, q.w };
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint w32 = qw[j];
                    float scj = (j < 2u) ? sc0 : sc1;
                    float4 v0 = float4(lut[w32 & 15u], lut[(w32 >> 4u) & 15u], lut[(w32 >> 8u) & 15u], lut[(w32 >> 12u) & 15u]) * scj;
                    float4 v1 = float4(lut[(w32 >> 16u) & 15u], lut[(w32 >> 20u) & 15u], lut[(w32 >> 24u) & 15u], lut[(w32 >> 28u) & 15u]) * scj;
                    FPN_V16_STBF4(dw + j * 8u, v0); FPN_V16_STBF4(dw + j * 8u + 4u, v1);
                }
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) dw[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a_t tA(sX, extents<int, 128, 16>(), array<int, 2>{1, 128});
        b_t tB(sW, extents<int, 128, 32>(), array<int, 2>{1, 128});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef FPN_V16_STBF4

    const float mult = is_fp4 ? p.gm : 1.0f;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = m0 + lr, gn_o = n0 + lc;
                float bv = ((p.p2 & 1u) != 0u) ? bias[gn_o] : 0.0f;
                y[ulong(gm) * p.N + gn_o] = fma(ct[i], mult, bv);
            }
        }
    }
}
)MSL";

/* ============================================================================
 * PART 3: Self-Contained Host Engine `BeMetalFpIntEngine` & Dispatch Hooks
 * ============================================================================ */
struct BeFpiDenseP {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    float gm;
    float gm1;
};

struct BeFpiQuantP {
    uint32_t M;
    uint32_t K;
    uint32_t outlier_gate;
    uint32_t _pad;
};

struct BeFpiMoeFp4P {
    uint32_t tk;
    uint32_t N;
    uint32_t K;
    uint32_t is_nv;
    uint32_t ak;
    uint32_t has_bias;
};

struct BeMetalFpIntEngine {
    id<MTLDevice> dev_ = nil;
    id<MTLLibrary> lib_base_ = nil;
    id<MTLLibrary> lib_nax_ = nil;
    BeMetalAotLibraryCache *aot_cache_ = nullptr;
    std::unique_ptr<BeMetalAotLibraryCache> owned_aot_;
    bool has_m5_nax = false;

    /* Metal 3.2 Base + Verify16 PSOs */
    id<MTLComputePipelineState> p_m3_fp_64x64[2] = {nil};          /* 0=BF16, 1=FP16 */
    id<MTLComputePipelineState> p_m3_fp_fgu[2] = {nil};            /* 0=BF16, 1=FP16 */
    id<MTLComputePipelineState> p_m3_sf_64x64[3] = {nil};          /* 0=E4M3, 1=E5M2, 2=MXFP8 */
    id<MTLComputePipelineState> p_m3_fp4_64x64[2] = {nil};         /* 0=MXFP4, 1=NVFP4 */
    id<MTLComputePipelineState> p_m3_int8_64x64[2] = {nil};        /* 0=direct i8, 1=u8+128 grp */
    id<MTLComputePipelineState> p_m3_int4_nf4_64x64[2] = {nil};    /* 0=INT4 W4A16, 1=NF4 */

    id<MTLComputePipelineState> p_gemv_fp[2] = {nil};
    id<MTLComputePipelineState> p_v16_fp[2] = {nil};
    id<MTLComputePipelineState> p_fgu_fp[2] = {nil};
    id<MTLComputePipelineState> p_gemv_fp8[3] = {nil};
    id<MTLComputePipelineState> p_v16_fp8[3] = {nil};
    id<MTLComputePipelineState> p_v16_fp4[2] = {nil};
    id<MTLComputePipelineState> p_gemv_int8[2] = {nil};
    id<MTLComputePipelineState> p_v16_int8[2] = {nil};
    id<MTLComputePipelineState> p_gemv_int4_nf4[2] = {nil};
    id<MTLComputePipelineState> p_v16_int4_nf4[2] = {nil};

    /* Metal 4.0 NAX PSOs */
    id<MTLComputePipelineState> p_nax_quant_row_kl = nil;
    id<MTLComputePipelineState> p_nax_quant_g64 = nil;
    id<MTLComputePipelineState> p_nax_cast_x_fp[2] = {nil};        /* 0=BF16, 1=FP16 */
    id<MTLComputePipelineState> p_nax_bf16_64 = nil;
    id<MTLComputePipelineState> p_nax_bf16_128 = nil;
    id<MTLComputePipelineState> p_nax_fp16_64 = nil;
    id<MTLComputePipelineState> p_nax_fp16_128 = nil;
    id<MTLComputePipelineState> p_nax_bf16_fgu = nil;
    id<MTLComputePipelineState> p_nax_fp16_fgu = nil;
    id<MTLComputePipelineState> p_nax_int8_dir_64[2] = {nil};      /* 0=raw i8, 1=u8^0x80 */
    id<MTLComputePipelineState> p_nax_int8_dir_128[2] = {nil};
    id<MTLComputePipelineState> p_nax_sf_fullk_64[8] = {nil};      /* 0=E4M3,1=E5M2,2=MXFP8,3=MXFP4,4=NVFP4,5=NF4,6=INT4_G,7=INT8_G */
    id<MTLComputePipelineState> p_nax_sf_fullk_128[8] = {nil};
    id<MTLComputePipelineState> p_nax_sf_bf16_64[6] = {nil};
    id<MTLComputePipelineState> p_nax_int_grp_64[2] = {nil};       /* 0=INT4 W4A16, 1=INT8 grp */
    id<MTLComputePipelineState> p_nax_int_grp_128[2] = {nil};
    id<MTLComputePipelineState> p_nax_moe_gu_fp4 = nil;
    id<MTLComputePipelineState> p_nax_moe_dn_fp4 = nil;
    id<MTLComputePipelineState> p_nax_bf16_v16 = nil;
    id<MTLComputePipelineState> p_nax_fp16_v16 = nil;
    id<MTLComputePipelineState> p_nax_int8_dir_v16 = nil;
    id<MTLComputePipelineState> p_nax_sf_v16[8] = {nil};

    /* Lazily allocated activation-quantization scratch (ZERO b_nax_w buffer!) */
    id<MTLBuffer> b_xq_ = nil;
    id<MTLBuffer> b_xfp_ = nil;
    id<MTLBuffer> b_xsc_ = nil;
    id<MTLBuffer> b_xsb64_ = nil;
    id<MTLBuffer> b_ocol_ = nil;
    id<MTLBuffer> b_oval_ = nil;
    id<MTLBuffer> b_dummy_ = nil;
    size_t xq_cap_ = 0u, xfp_cap_ = 0u, xsc_cap_ = 0u, xsb64_cap_ = 0u;

    id<MTLComputePipelineState> mk_fc(id<MTLLibrary> lib, const char *nm, uint32_t mode, uint32_t sub = 0u) {
        if (!lib || !dev_) return nil;
        MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&mode type:MTLDataTypeUInt atIndex:0];
        [fcv setConstantValue:&sub type:MTLDataTypeUInt atIndex:1];
        NSError *fe = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm] constantValues:fcv error:&fe];
        if (!fn) {
            fprintf(stderr, "Missing BaseFpInt fn %s(%u,%u): %s\n", nm, mode, sub, fe ? [[fe localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        NSError *pe = nil;
        id<MTLComputePipelineState> ps = [dev_ newComputePipelineStateWithFunction:fn error:&pe];
        if (!ps && pe) {
            fprintf(stderr, "BaseFpInt PSO err %s(%u,%u): %s\n", nm, mode, sub, [[pe localizedDescription] UTF8String]);
        }
        return ps;
    }

    id<MTLComputePipelineState> mk_plain(id<MTLLibrary> lib, const char *nm) {
        if (!lib || !dev_) return nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
        if (!fn) {
            fprintf(stderr, "Missing BaseFpInt fn %s\n", nm);
            return nil;
        }
        NSError *pe = nil;
        return [dev_ newComputePipelineStateWithFunction:fn error:&pe];
    }

    bool ensure_xfp_scratch(uint32_t M, uint32_t K) {
        if (!dev_) return false;
        size_t need = std::max<size_t>(64u, (size_t)M * (size_t)K * 2u);
        if (!b_xfp_ || need > xfp_cap_) {
            b_xfp_ = [dev_ newBufferWithLength:need options:MTLResourceStorageModePrivate];
            xfp_cap_ = b_xfp_ ? need : 0u;
        }
        return b_xfp_ != nil;
    }

    bool ensure_quant_scratch(uint32_t M, uint32_t K) {
        if (!dev_) return false;
        size_t need_xq = std::max<size_t>(64u, (size_t)M * (size_t)K);
        size_t need_xsc = std::max<size_t>(64u, (size_t)M * 4u);
        size_t need_sb = std::max<size_t>(64u, (size_t)M * (size_t)((K + 63u) >> 6u) * 8u);
        if (!b_xq_ || need_xq > xq_cap_) {
            b_xq_ = [dev_ newBufferWithLength:need_xq options:MTLResourceStorageModePrivate];
            xq_cap_ = b_xq_ ? need_xq : 0u;
        }
        if (!b_xsc_ || need_xsc > xsc_cap_) {
            b_xsc_ = [dev_ newBufferWithLength:need_xsc options:MTLResourceStorageModePrivate];
            b_ocol_ = [dev_ newBufferWithLength:std::max<size_t>(64u, (size_t)M * 8u) options:MTLResourceStorageModePrivate];
            b_oval_ = [dev_ newBufferWithLength:std::max<size_t>(64u, (size_t)M * 16u) options:MTLResourceStorageModePrivate];
            xsc_cap_ = (b_xsc_ && b_ocol_ && b_oval_) ? need_xsc : 0u;
        }
        if (!b_xsb64_ || need_sb > xsb64_cap_) {
            b_xsb64_ = [dev_ newBufferWithLength:need_sb options:MTLResourceStorageModePrivate];
            xsb64_cap_ = b_xsb64_ ? need_sb : 0u;
        }
        return b_xq_ != nil && b_xsc_ != nil && b_xsb64_ != nil && b_ocol_ != nil && b_oval_ != nil;
    }

    bool init(id<MTLDevice> dev, bool allow_nax = true, BeMetalAotLibraryCache *aot_cache = nullptr) {
        dev_ = dev;
        if (!dev_) return false;
        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        owned_aot_.reset();
        if (!aot_cache && !force_jit) {
            owned_aot_ = std::make_unique<BeMetalAotLibraryCache>(dev_, alt_aot);
        }
        aot_cache_ = aot_cache ? aot_cache : owned_aot_.get();
        b_dummy_ = [dev_ newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (b_dummy_) std::memset([b_dummy_ contents], 0, 64);

        NSError *err = nil;
        lib_base_ = nil;
        if (aot_cache_) {
            BeMetalLoadOptions lo;
            lo.want_nax = false;
            lo.fast_math = true;
            lo.force_jit = force_jit;
            lo.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo.aot_dir = alt_aot;
            lib_base_ = aot_cache_->load_library("base_fp_int", kMetalBaseFpIntMSL, std::strlen(kMetalBaseFpIntMSL), lo, nullptr, &err);
        }
        if (!lib_base_) {
            lib_base_ = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:kMetalBaseFpIntMSL]
                                           options:[[MTLCompileOptions alloc] init]
                                             error:&err];
        }
        if (!lib_base_) {
            fprintf(stderr, "kMetalBaseFpIntMSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        for (uint32_t m = 0u; m < 2u; ++m) {
            p_m3_fp_64x64[m]      = mk_fc(lib_base_, "be_m3_fpi_fp_h8x8_64x64", m);
            p_m3_fp_fgu[m]        = mk_fc(lib_base_, "be_m3_fpi_fp_fgu_h8x8_32x32", m);
            p_m3_fp4_64x64[m]     = mk_fc(lib_base_, "be_m3_fpi_fp4_mm_64x64", m);
            p_m3_int8_64x64[m]    = mk_fc(lib_base_, "be_m3_fpi_int8_h8x8_64x64", m);
            p_m3_int4_nf4_64x64[m]= mk_fc(lib_base_, "be_m3_fpi_int4_nf4_h8x8_64x64", m);
            p_gemv_fp[m]          = mk_fc(lib_base_, "be_m_fpi_fp_gemv_fast", m);
            p_v16_fp[m]           = mk_fc(lib_base_, "be_m_fpi_fp_verify16", m);
            p_fgu_fp[m]           = mk_fc(lib_base_, "be_m_fpi_fp_fgu_fast", m);
            p_v16_fp4[m]          = mk_fc(lib_base_, "be_m_fpi_fp4_verify16", m);
            p_gemv_int8[m]        = mk_fc(lib_base_, "be_m_fpi_int8_gemv_fast", m);
            p_v16_int8[m]         = mk_fc(lib_base_, "be_m_fpi_int8_verify16", m);
            p_gemv_int4_nf4[m]    = mk_fc(lib_base_, "be_m_fpi_int4_nf4_gemv_fast", m);
            p_v16_int4_nf4[m]     = mk_fc(lib_base_, "be_m_fpi_int4_nf4_verify16", m);
        }
        for (uint32_t m = 0u; m < 3u; ++m) {
            p_m3_sf_64x64[m] = mk_fc(lib_base_, "be_m3_fpi_scaled_float_mm_64x64", m);
            p_gemv_fp8[m]    = mk_fc(lib_base_, "be_m_fpi_fp8_gemv_fast", m);
            p_v16_fp8[m]     = mk_fc(lib_base_, "be_m_fpi_fp8_verify16", m);
        }

        lib_nax_ = nil;
        has_m5_nax = false;
        if (allow_nax && be_metal_device_supports_nax(dev_)) {
            NSError *err4 = nil;
            if (aot_cache_) {
                BeMetalLoadOptions lo4;
                lo4.want_nax = true;
                lo4.fast_math = true;
                lo4.force_jit = force_jit;
                lo4.background_aot_compile = !force_jit;
                if (alt_aot && alt_aot[0]) lo4.aot_dir = alt_aot;
                lib_nax_ = aot_cache_->load_library("base_fp_int", kMetalBaseFpIntNaxMSL, std::strlen(kMetalBaseFpIntNaxMSL), lo4, nullptr, &err4);
            }
            if (!lib_nax_) {
                MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
                opt4.languageVersion = (MTLLanguageVersion)BE_METAL_LANG_4_0;
                lib_nax_ = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:kMetalBaseFpIntNaxMSL]
                                              options:opt4
                                                error:&err4];
            }
            if (lib_nax_) {
                p_nax_quant_row_kl = mk_plain(lib_nax_, "be_m5_fpi_quant_x_row_kl");
                p_nax_quant_g64    = mk_plain(lib_nax_, "be_m5_fpi_quant_x_g64");
                p_nax_cast_x_fp[0] = mk_fc(lib_nax_, "be_m5_fpi_cast_x_fp", 0u);
                p_nax_cast_x_fp[1] = mk_fc(lib_nax_, "be_m5_fpi_cast_x_fp", 1u);
                p_nax_bf16_64      = mk_plain(lib_nax_, "be_m5_fpi_bf16_nax_64x64");
                p_nax_bf16_128     = mk_plain(lib_nax_, "be_m5_fpi_bf16_nax_128x64");
                p_nax_fp16_64      = mk_plain(lib_nax_, "be_m5_fpi_fp16_nax_64x64");
                p_nax_fp16_128     = mk_plain(lib_nax_, "be_m5_fpi_fp16_nax_128x64");
                p_nax_bf16_fgu     = mk_plain(lib_nax_, "be_m5_fpi_bf16_fgu_nax_64x64");
                p_nax_fp16_fgu     = mk_plain(lib_nax_, "be_m5_fpi_fp16_fgu_nax_64x64");
                p_nax_moe_gu_fp4   = mk_plain(lib_nax_, "be_m5_fpi_moe_gu_fp4_nax");
                p_nax_moe_dn_fp4   = mk_plain(lib_nax_, "be_m5_fpi_moe_dn_fp4_nax");
                p_nax_bf16_v16     = mk_plain(lib_nax_, "be_m5_fpi_bf16_v16_nax");
                p_nax_fp16_v16     = mk_plain(lib_nax_, "be_m5_fpi_fp16_v16_nax");
                p_nax_int8_dir_v16 = mk_plain(lib_nax_, "be_m5_fpi_int8_dir_v16_nax");
                for (uint32_t m = 0u; m < 2u; ++m) {
                    p_nax_int8_dir_64[m]  = mk_fc(lib_nax_, "be_m5_fpi_int8_direct_nax_64x64", m);
                    p_nax_int8_dir_128[m] = mk_fc(lib_nax_, "be_m5_fpi_int8_direct_nax_128x64", m);
                    p_nax_int_grp_64[m]   = mk_fc(lib_nax_, "be_m5_fpi_int_grp_nax_64x64", m);
                    p_nax_int_grp_128[m]  = mk_fc(lib_nax_, "be_m5_fpi_int_grp_nax_128x64", m);
                }
                for (uint32_t m = 0u; m < 8u; ++m) {
                    p_nax_sf_fullk_64[m]  = mk_fc(lib_nax_, "be_m5_fpi_scaled_fullk_nax_64x64", m);
                    p_nax_sf_fullk_128[m] = mk_fc(lib_nax_, "be_m5_fpi_scaled_fullk_nax_128x64", m);
                    p_nax_sf_v16[m]       = mk_fc(lib_nax_, "be_m5_fpi_scaled_v16_nax", m);
                    if (m < 6u) p_nax_sf_bf16_64[m] = mk_fc(lib_nax_, "be_m5_fpi_scaled_bf16_nax_64x64", m);
                }
                has_m5_nax = (p_nax_quant_row_kl != nil && p_nax_bf16_64 != nil && p_nax_fp16_64 != nil &&
                              p_nax_int8_dir_128[0] != nil && p_nax_sf_fullk_128[0] != nil);
            } else if (err4) {
                fprintf(stderr, "kMetalBaseFpIntNaxMSL compile warning: %s\n", [[err4 localizedDescription] UTF8String]);
            }
        }
        if (owned_aot_ && !force_jit) (void)owned_aot_->save_archives();
        return (p_m3_fp_64x64[0] != nil && p_m3_fp_64x64[1] != nil && p_v16_fp[0] != nil && p_v16_fp[1] != nil);
    }

    static inline uint32_t ctz32(uint32_t v) {
        uint32_t s = 0u;
        while (v > 1u && (v & 1u) == 0u) { v >>= 1u; ++s; }
        return s;
    }

    /* Self-contained 1-pass zero-b_nax_w dispatch for ALL Base FP & Base INT kinds:
     *   kind == 2  : Base BF16
     *   kind == 3  : Native FP16
     *   kind == 11 : Block/Per-Channel/Per-Tensor FP8 (E4M3 / E5M2)
     *   kind == 22 : MXFP8 (gs=32 UE8M0)
     *   kind == 17 : MXFP4 (bits=0, gs=32) / NVFP4 (bits=1, gs=16)
     *   kind == 18 : NF4 (bitsandbytes)
     *   kind == 4  : Base INT4 (AWQ/GPTQ/CT W4A16, gs=128) & Base INT8 (CT/TorchAO/MLX bits=8, gs=128)
     *   kind == 27 : Direct signed INT8 (W8A8/W8A16 raw int8_t + per-row F32 scale)
     * Returns true if dispatched (with bias already folded!); false to let caller fall back. */
    bool try_dispatch_linear(
        id<MTLComputeCommandEncoder> enc,
        bool is_conc,
        uint32_t kind, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr,
        float global_mult, bool is_fp8_e5m2,
        id<MTLBuffer> w_buf, id<MTLBuffer> s_buf, id<MTLBuffer> b_buf, id<MTLBuffer> bias_buf,
        id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, bool strict_m1_parity, bool allow_row_i8, bool *bias_done_out)
    {
        if (!enc || !w_buf || !x || !y || M == 0u || N == 0u || K == 0u) return false;
        auto bar = [&]() { if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        id<MTLBuffer> dummy = b_dummy_;
        id<MTLBuffer> bi_use = bias_buf ? bias_buf : dummy;
        const uint32_t hb = bias_buf ? 1u : 0u;
        const bool large_nk = ((uint64_t)N * (uint64_t)K >= 4000000ULL);
        const bool allow_fullk = allow_row_i8 && !strict_m1_parity && (M >= 128u) && large_nk && ((K & 63u) == 0u);
        const bool use_bm128 = (M >= 128u) && (((N + 63u) / 64u) * ((M + 127u) / 128u) >= 32u);

        /* 1. Native BF16 (kind==2) & Native FP16 (kind==3): ZERO copy/dequant! */
        if (kind == 2u || kind == 3u) {
            const uint32_t fm = (kind == 3u) ? 1u : 0u;
            if (M == 1u && p_gemv_fp[fm]) {
                BeFpiDenseP dp = { M, N, K, fm, 0u, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_gemv_fp[fm]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                [enc setBuffer:bi_use offset:0 atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 2u && M <= 16u && !strict_m1_parity && has_m5_nax && ((K & 31u) == 0u) &&
                p_nax_cast_x_fp[fm] && ensure_xfp_scratch(M, K)) {
                id<MTLComputePipelineState> pv = (fm == 1u) ? p_nax_fp16_v16 : p_nax_bf16_v16;
                if (pv) {
                    uint32_t sh[2] = { M, K };
                    uint64_t tot4 = ((uint64_t)M * (uint64_t)K) >> 2u;
                    [enc setComputePipelineState:p_nax_cast_x_fp[fm]];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xfp_ offset:0 atIndex:1];
                    [enc setBytes:sh length:sizeof(sh) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)tot4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar();
                    BeFpiDenseP dp = { M, N, K, fm, 0u, hb, 1.0f, 1.0f };
                    [enc setComputePipelineState:pv];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:b_xfp_ offset:0 atIndex:1];
                    [enc setBuffer:bi_use offset:0 atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            if (M >= 2u && (M <= 16u || (strict_m1_parity && M <= 32u)) && p_v16_fp[fm]) {
                BeFpiDenseP dp = { M, N, K, fm, 0u, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_v16_fp[fm]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                [enc setBuffer:bi_use offset:0 atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 17u && !strict_m1_parity && has_m5_nax && ((K & 31u) == 0u)) {
                id<MTLComputePipelineState> pl128 = (fm == 1u) ? p_nax_fp16_128 : p_nax_bf16_128;
                if (M >= 32u && pl128 && p_nax_cast_x_fp[fm] && ensure_xfp_scratch(M, K)) {
                    uint32_t sh[2] = { M, K };
                    uint64_t tot4 = ((uint64_t)M * (uint64_t)K) >> 2u;
                    [enc setComputePipelineState:p_nax_cast_x_fp[fm]];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xfp_ offset:0 atIndex:1];
                    [enc setBytes:sh length:sizeof(sh) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)tot4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar();
                    BeFpiDenseP dp = { M, N, K, fm, 0u, hb, 1.0f, 1.0f };
                    [enc setComputePipelineState:pl128];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:b_xfp_ offset:0 atIndex:1];
                    [enc setBuffer:bi_use offset:0 atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
                id<MTLComputePipelineState> pl = (fm == 1u) ? p_nax_fp16_64 : p_nax_bf16_64;
                if (pl) {
                    BeFpiDenseP dp = { M, N, K, fm, 0u, hb, 1.0f, 1.0f };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                    [enc setBuffer:bi_use offset:0 atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            if (M >= 17u && !strict_m1_parity && !has_m5_nax && p_m3_fp_64x64[fm]) {
                BeFpiDenseP dp = { M, N, K, fm, 0u, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_m3_fp_64x64[fm]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                [enc setBuffer:bi_use offset:0 atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            return false;
        }

        /* 2. Direct signed INT8 (kind==27: raw int8_t + per-row F32 scale) */
        if (kind == 27u && s_buf != nil) {
            if (M == 1u && ((K & 15u) == 0u) && p_gemv_int8[0]) {
                BeFpiDenseP dp = { M, N, K, 0u, 0u, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_gemv_int8[0]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 2u && M <= 16u && !strict_m1_parity && has_m5_nax && ((K & 63u) == 0u) &&
                p_nax_int8_dir_v16 && p_nax_quant_row_kl && ensure_quant_scratch(M, K)) {
                BeFpiQuantP qp = { M, K, 1u, 0u };
                [enc setComputePipelineState:p_nax_quant_row_kl];
                [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xq_ offset:0 atIndex:1];
                [enc setBuffer:b_xsc_ offset:0 atIndex:2]; [enc setBuffer:b_ocol_ offset:0 atIndex:3];
                [enc setBuffer:b_oval_ offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar();
                BeFpiDenseP dp = { M, N, K, 0u, 0u, hb | 2u, 1.0f, 1.0f };
                [enc setComputePipelineState:p_nax_int8_dir_v16];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:b_xq_ offset:0 atIndex:2]; [enc setBuffer:b_xsc_ offset:0 atIndex:3];
                [enc setBuffer:b_ocol_ offset:0 atIndex:4]; [enc setBuffer:b_oval_ offset:0 atIndex:5];
                [enc setBuffer:bi_use offset:0 atIndex:6]; [enc setBuffer:y offset:y_off atIndex:7];
                [enc setBytes:&dp length:sizeof(dp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 2u && (M <= 16u || (strict_m1_parity && M <= 32u)) && ((K & 15u) == 0u) && p_v16_int8[0]) {
                BeFpiDenseP dp = { M, N, K, 0u, 0u, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_v16_int8[0]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 17u && !strict_m1_parity && has_m5_nax && ((K & 63u) == 0u) && ensure_quant_scratch(M, K)) {
                BeFpiQuantP qp = { M, K, 1u, 0u };
                [enc setComputePipelineState:p_nax_quant_row_kl];
                [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xq_ offset:0 atIndex:1];
                [enc setBuffer:b_xsc_ offset:0 atIndex:2]; [enc setBuffer:b_ocol_ offset:0 atIndex:3];
                [enc setBuffer:b_oval_ offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar();
                const bool use_64x128 = (M >= 32u && p_nax_int8_dir_128[0] != nil);
                id<MTLComputePipelineState> pl = use_64x128 ? p_nax_int8_dir_128[0] : p_nax_int8_dir_64[0];
                BeFpiDenseP dp = { M, N, K, 0u, 0u, hb | 2u, 1.0f, 1.0f };
                [enc setComputePipelineState:pl];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:b_xq_ offset:0 atIndex:2]; [enc setBuffer:b_xsc_ offset:0 atIndex:3];
                [enc setBuffer:b_ocol_ offset:0 atIndex:4]; [enc setBuffer:b_oval_ offset:0 atIndex:5];
                [enc setBuffer:bi_use offset:0 atIndex:6]; [enc setBuffer:y offset:y_off atIndex:7];
                [enc setBytes:&dp length:sizeof(dp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(use_64x128 ? ((N + 127u) / 128u) : ((N + 63u) / 64u), (M + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 17u && !strict_m1_parity && !has_m5_nax && ((K & 7u) == 0u) && p_m3_int8_64x64[0]) {
                BeFpiDenseP dp = { M, N, K, 0u, 0u, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_m3_int8_64x64[0]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            return false;
        }

        /* 3. FP8 E4M3/E5M2 (kind==11) & MXFP8 (kind==22): 1-Pass Zero-b_nax_w! */
        if ((kind == 11u || kind == 22u) && s_buf != nil) {
            const uint32_t smode = (kind == 22u) ? 2u : (is_fp8_e5m2 ? 1u : 0u);
            const uint32_t bn = (kind == 22u) ? 1u : (bits & 0x7FFFFFFFu);
            const uint32_t bk = (kind == 22u) ? 32u : ((gs > 0u) ? gs : K);
            if (M == 1u && p_gemv_fp8[smode]) {
                BeFpiDenseP dp = { M, N, K, bn, bk, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_gemv_fp8[smode]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:bi_use offset:0 atIndex:3];
                [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 2u && M <= 16u && !strict_m1_parity && has_m5_nax && ((K & 127u) == 0u) && p_nax_sf_v16[smode]) {
                BeFpiDenseP dp = { M, N, K, bn, bk, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_nax_sf_v16[smode]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 2u && (M <= 16u || (strict_m1_parity && M <= 32u)) && p_v16_fp8[smode]) {
                BeFpiDenseP dp = { M, N, K, bn, bk, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_v16_fp8[smode]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:bi_use offset:0 atIndex:3];
                [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 17u && !strict_m1_parity && has_m5_nax && ((K & 31u) == 0u)) {
                if (allow_fullk && p_nax_sf_fullk_64[smode] && ensure_quant_scratch(M, K)) {
                    BeFpiQuantP qp = { M, K, 1u, 0u };
                    [enc setComputePipelineState:p_nax_quant_row_kl];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xq_ offset:0 atIndex:1];
                    [enc setBuffer:b_xsc_ offset:0 atIndex:2]; [enc setBuffer:b_ocol_ offset:0 atIndex:3];
                    [enc setBuffer:b_oval_ offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    bar();
                    id<MTLComputePipelineState> pl = (use_bm128 && p_nax_sf_fullk_128[smode]) ? p_nax_sf_fullk_128[smode] : p_nax_sf_fullk_64[smode];
                    const uint32_t bm = (pl == p_nax_sf_fullk_128[smode]) ? 128u : 64u;
                    BeFpiDenseP dp = { M, N, K, bn, bk, hb | 2u, 1.0f, 1.0f };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:b_xq_ offset:0 atIndex:3];
                    [enc setBuffer:b_xsc_ offset:0 atIndex:4]; [enc setBuffer:b_ocol_ offset:0 atIndex:5];
                    [enc setBuffer:b_oval_ offset:0 atIndex:6]; [enc setBuffer:bi_use offset:0 atIndex:7];
                    [enc setBuffer:y offset:y_off atIndex:8]; [enc setBytes:&dp length:sizeof(dp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake((bm / 16u) * 32u, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
                if (p_nax_sf_bf16_64[smode]) {
                    BeFpiDenseP dp = { M, N, K, bn, bk, hb, 1.0f, 1.0f };
                    [enc setComputePipelineState:p_nax_sf_bf16_64[smode]];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                    [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            if (M >= 17u && !strict_m1_parity && !has_m5_nax && p_m3_sf_64x64[smode]) {
                BeFpiDenseP dp = { M, N, K, bn, bk, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_m3_sf_64x64[smode]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:bi_use offset:0 atIndex:3];
                [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            return false;
        }

        /* 4. MXFP4 / NVFP4 (kind==17): 1-Pass Zero-b_nax_w! */
        if (kind == 17u && s_buf != nil && ((K & 31u) == 0u)) {
            const uint32_t is_nv = (bits != 0u) ? 1u : 0u;
            const uint32_t smode = 3u + is_nv; /* 3=MXFP4, 4=NVFP4 */
            if (M >= 2u && M <= 16u && !strict_m1_parity && has_m5_nax && ((K & 127u) == 0u) && p_nax_sf_v16[smode]) {
                BeFpiDenseP dp = { M, N, K, is_nv, gs, hb, global_mult, 1.0f };
                [enc setComputePipelineState:p_nax_sf_v16[smode]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 1u && (M <= 16u || (strict_m1_parity && M <= 32u)) && p_v16_fp4[is_nv]) {
                BeFpiDenseP dp = { M, N, K, is_nv, gs, hb, global_mult, 1.0f };
                [enc setComputePipelineState:p_v16_fp4[is_nv]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:bi_use offset:0 atIndex:3];
                [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 17u && !strict_m1_parity && has_m5_nax) {
                if (allow_fullk && p_nax_sf_fullk_64[smode] && ensure_quant_scratch(M, K)) {
                    BeFpiQuantP qp = { M, K, 1u, 0u };
                    [enc setComputePipelineState:p_nax_quant_row_kl];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xq_ offset:0 atIndex:1];
                    [enc setBuffer:b_xsc_ offset:0 atIndex:2]; [enc setBuffer:b_ocol_ offset:0 atIndex:3];
                    [enc setBuffer:b_oval_ offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    bar();
                    id<MTLComputePipelineState> pl = (use_bm128 && p_nax_sf_fullk_128[smode]) ? p_nax_sf_fullk_128[smode] : p_nax_sf_fullk_64[smode];
                    const uint32_t bm = (pl == p_nax_sf_fullk_128[smode]) ? 128u : 64u;
                    BeFpiDenseP dp = { M, N, K, is_nv, gs, hb | 2u, global_mult, 1.0f };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:b_xq_ offset:0 atIndex:3];
                    [enc setBuffer:b_xsc_ offset:0 atIndex:4]; [enc setBuffer:b_ocol_ offset:0 atIndex:5];
                    [enc setBuffer:b_oval_ offset:0 atIndex:6]; [enc setBuffer:bi_use offset:0 atIndex:7];
                    [enc setBuffer:y offset:y_off atIndex:8]; [enc setBytes:&dp length:sizeof(dp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake((bm / 16u) * 32u, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
                if (p_nax_sf_bf16_64[smode]) {
                    BeFpiDenseP dp = { M, N, K, is_nv, gs, hb, global_mult, 1.0f };
                    [enc setComputePipelineState:p_nax_sf_bf16_64[smode]];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                    [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            if (M >= 17u && !strict_m1_parity && !has_m5_nax && p_m3_fp4_64x64[is_nv]) {
                BeFpiDenseP dp = { M, N, K, is_nv, gs, hb, global_mult, 1.0f };
                [enc setComputePipelineState:p_m3_fp4_64x64[is_nv]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:bi_use offset:0 atIndex:3];
                [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            return false;
        }

        /* 5. NF4 (kind==18: bitsandbytes packed U32 + BF16 absmax + float[16] quant_map) */
        if (kind == 18u && s_buf != nil && b_buf != nil && gs >= 16u && ((gs & (gs - 1u)) == 0u) && ((K & 31u) == 0u)) {
            const uint32_t gsh = ctz32(gs);
            if (M == 1u && p_gemv_int4_nf4[1]) {
                BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_gemv_int4_nf4[1]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 2u && M <= 16u && !strict_m1_parity && has_m5_nax && ((K & 127u) == 0u) && p_nax_sf_v16[5]) {
                BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_nax_sf_v16[5]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 2u && (M <= 16u || (strict_m1_parity && M <= 32u)) && p_v16_int4_nf4[1]) {
                BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_v16_int4_nf4[1]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 17u && !strict_m1_parity && has_m5_nax) {
                if (allow_fullk && p_nax_sf_fullk_64[5] && ensure_quant_scratch(M, K)) {
                    BeFpiQuantP qp = { M, K, 1u, 0u };
                    [enc setComputePipelineState:p_nax_quant_row_kl];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xq_ offset:0 atIndex:1];
                    [enc setBuffer:b_xsc_ offset:0 atIndex:2]; [enc setBuffer:b_ocol_ offset:0 atIndex:3];
                    [enc setBuffer:b_oval_ offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    bar();
                    id<MTLComputePipelineState> pl = (use_bm128 && p_nax_sf_fullk_128[5]) ? p_nax_sf_fullk_128[5] : p_nax_sf_fullk_64[5];
                    const uint32_t bm = (pl == p_nax_sf_fullk_128[5]) ? 128u : 64u;
                    BeFpiDenseP dp = { M, N, K, gs, gsh, hb | 2u, 1.0f, 1.0f };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:b_xq_ offset:0 atIndex:3];
                    [enc setBuffer:b_xsc_ offset:0 atIndex:4]; [enc setBuffer:b_ocol_ offset:0 atIndex:5];
                    [enc setBuffer:b_oval_ offset:0 atIndex:6]; [enc setBuffer:bi_use offset:0 atIndex:7];
                    [enc setBuffer:y offset:y_off atIndex:8]; [enc setBytes:&dp length:sizeof(dp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake((bm / 16u) * 32u, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
                if (p_nax_sf_bf16_64[5]) {
                    BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                    [enc setComputePipelineState:p_nax_sf_bf16_64[5]];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                    [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            if (M >= 17u && !strict_m1_parity && !has_m5_nax && p_m3_int4_nf4_64x64[1]) {
                BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_m3_int4_nf4_64x64[1]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            return false;
        }

        /* 6. Base INT4 (AWQ/GPTQ/CT W4A16, gs==128) & Base INT8 (CT/TorchAO/MLX bits==8, gs==128)
         *    Fixes the gs==128 2-pass b_nax_w cliff in metal_engine.mm without touching MLX gs==64 Affine! */
        if (kind == 4u && (bits == 4u || bits == 8u) && gs == 128u && s_buf != nil && b_buf != nil && ((K & 127u) == 0u)) {
            const uint32_t imode = (bits == 8u) ? 1u : 0u;
            const uint32_t gsh = 7u;
            (void)wpr;
            if (M == 1u) {
                id<MTLComputePipelineState> pl = (imode == 1u) ? p_gemv_int8[1] : p_gemv_int4_nf4[0];
                if (pl) {
                    BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                    [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            if (M >= 2u && M <= 16u && !strict_m1_parity && has_m5_nax && p_nax_sf_v16[6u + imode]) {
                BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                [enc setComputePipelineState:p_nax_sf_v16[6u + imode]];
                [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 2u && (M <= 16u || (strict_m1_parity && M <= 32u))) {
                id<MTLComputePipelineState> pl = (imode == 1u) ? p_v16_int8[1] : p_v16_int4_nf4[0];
                if (pl) {
                    BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                    [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            if (M >= 17u && !strict_m1_parity && has_m5_nax && ensure_quant_scratch(M, K)) {
                const uint32_t fk_mode = 6u + imode; /* 6=INT4_G, 7=INT8_G */
                if (allow_fullk && p_nax_sf_fullk_64[fk_mode]) {
                    BeFpiQuantP qp = { M, K, 1u, 0u };
                    [enc setComputePipelineState:p_nax_quant_row_kl];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xq_ offset:0 atIndex:1];
                    [enc setBuffer:b_xsc_ offset:0 atIndex:2]; [enc setBuffer:b_ocol_ offset:0 atIndex:3];
                    [enc setBuffer:b_oval_ offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    bar();
                    id<MTLComputePipelineState> pl = (use_bm128 && p_nax_sf_fullk_128[fk_mode]) ? p_nax_sf_fullk_128[fk_mode] : p_nax_sf_fullk_64[fk_mode];
                    const uint32_t bm = (pl == p_nax_sf_fullk_128[fk_mode]) ? 128u : 64u;
                    BeFpiDenseP dp = { M, N, K, gs, gsh, hb | 2u, 1.0f, 1.0f };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:b_xq_ offset:0 atIndex:3];
                    [enc setBuffer:b_xsc_ offset:0 atIndex:4]; [enc setBuffer:b_ocol_ offset:0 atIndex:5];
                    [enc setBuffer:b_oval_ offset:0 atIndex:6]; [enc setBuffer:bi_use offset:0 atIndex:7];
                    [enc setBuffer:y offset:y_off atIndex:8]; [enc setBytes:&dp length:sizeof(dp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake((bm / 16u) * 32u, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
                if (p_nax_quant_g64 && p_nax_int_grp_64[imode]) {
                    BeFpiQuantP qp = { M, K, 0u, 0u };
                    [enc setComputePipelineState:p_nax_quant_g64];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_xq_ offset:0 atIndex:1];
                    [enc setBuffer:b_xsb64_ offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(((K >> 6u) + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    bar();
                    id<MTLComputePipelineState> pl = (use_bm128 && p_nax_int_grp_128[imode]) ? p_nax_int_grp_128[imode] : p_nax_int_grp_64[imode];
                    const uint32_t bm = (pl == p_nax_int_grp_128[imode]) ? 128u : 64u;
                    BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:b_xq_ offset:0 atIndex:3];
                    [enc setBuffer:b_xsb64_ offset:0 atIndex:4]; [enc setBuffer:bi_use offset:0 atIndex:5];
                    [enc setBuffer:y offset:y_off atIndex:6]; [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake((bm / 16u) * 32u, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            if (M >= 17u && !strict_m1_parity && !has_m5_nax) {
                id<MTLComputePipelineState> pl = (imode == 1u) ? p_m3_int8_64x64[1] : p_m3_int4_nf4_64x64[0];
                if (pl) {
                    BeFpiDenseP dp = { M, N, K, gs, gsh, hb, 1.0f, 1.0f };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s_buf offset:0 atIndex:1];
                    [enc setBuffer:b_buf offset:0 atIndex:2]; [enc setBuffer:x offset:x_off atIndex:3];
                    [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
        }
        return false;
    }

    /* 1-Pass Fused Gate+Up+Act dispatch for Base BF16 (kind==2) & Native FP16 (kind==3) */
    bool try_dispatch_fgu(
        id<MTLComputeCommandEncoder> enc,
        uint32_t kind, uint32_t N, uint32_t K, uint32_t act_kind,
        id<MTLBuffer> wg, id<MTLBuffer> wu, id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> act, NSUInteger act_off, uint32_t M, bool strict_m1_parity)
    {
        if (!enc || !wg || !wu || !x || !act || (kind != 2u && kind != 3u) || M == 0u) return false;
        const uint32_t fm = (kind == 3u) ? 1u : 0u;
        if ((M <= 16u || strict_m1_parity) && p_fgu_fp[fm]) {
            BeFpiDenseP dp = { M, N, K, fm, act_kind, 0u, 1.0f, 1.0f };
            [enc setComputePipelineState:p_fgu_fp[fm]];
            [enc setBuffer:wg offset:0 atIndex:0]; [enc setBuffer:wu offset:0 atIndex:1];
            [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:act offset:act_off atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
        if (M >= 17u && !strict_m1_parity && has_m5_nax && ((K & 31u) == 0u)) {
            id<MTLComputePipelineState> pl = (fm == 1u) ? p_nax_fp16_fgu : p_nax_bf16_fgu;
            if (pl) {
                BeFpiDenseP dp = { M, N, K, fm, act_kind, 0u, 1.0f, 1.0f };
                [enc setComputePipelineState:pl];
                [enc setBuffer:wg offset:0 atIndex:0]; [enc setBuffer:wu offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:act offset:act_off atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return true;
            }
        }
        if (M >= 17u && !strict_m1_parity && !has_m5_nax && p_m3_fp_fgu[fm]) {
            BeFpiDenseP dp = { M, N, K, fm, act_kind, 0u, 1.0f, 1.0f };
            [enc setComputePipelineState:p_m3_fp_fgu[fm]];
            [enc setBuffer:wg offset:0 atIndex:0]; [enc setBuffer:wu offset:0 atIndex:1];
            [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:act offset:act_off atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
        return false;
    }
};

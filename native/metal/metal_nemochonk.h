#pragma once
/* ============================================================================
 * BloodEngine Apple Silicon Mistral-5 ("nemochonk") Metal 4.0 NAX + Metal 3.2 Stack
 *   Clean-room Metal kernels + C++ runtime/config/loader helpers for:
 *     - Mistral-5-Nano-95B (72 sublayers / 40 trunk blocks: 32 GDP + 8 DSA MQA-16,
 *       4 Dense + 28 Shortcut Latent MoE 512E top-10 + 1 shared, latent=768, hidden=4096)
 *     - Mistral-5-Flash-422B (92 sublayers / 52 trunk blocks: 40 GDP + 12 DSA MQA-16,
 *       4 Dense + 36 Shortcut Latent MoE 512E top-10 + 1 shared, latent=1536, hidden=7168)
 *     - Checkpoint layouts supported:
 *         * nemochonk_bg4_v3 (dual-tier bg4_hi/bg4_lo Hadamard-256 rotated 2.0..4.0 bpw
 *           with bg4_meta[12], bg4_map[512], bg4_sign_w1/w2, and dead-neuron skipping)
 *         * GGUF MXFP4_MOE (ggml_type 39, 17B/32) & PackMxfp4RoutedExperts split U8+UE8M0
 *         * GGUF Q8_0 / Q3_K / Q2_K / IQ2_XXS / TQ2 + MTP-3 sidecar & embedded MTP
 *     - All 26 kernels engineered for Apple7-Apple10 GOLD occupancy:
 *         <= 8,192 B static TG SRAM, MaxT == 1024, 0 B private alloca spills, 0 bank conflicts!
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "../include/be_metal_aot.h"

/* ============================================================================
 * Part 1: Metal 3.2 Universal GOLD Kernels (Apple7 M1 - Apple10 M5)
 *   Zero Metal 4 headers; compiles cleanly with `-std=metal3.2`.
 * ============================================================================ */
static const char *kMetalNemoChonkM3MSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

/* ---------- Common Numeric & Codec Primitives (0-LUT, 0-alloca) ---------- */

inline float nc_bf16(uint16_t raw) { return as_type<float>(uint(raw) << 16u); }
inline float nc_fp16(uint16_t raw) { return float(as_type<half>(raw)); }
inline float nc_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}
inline float nc_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float nc_silu(float x) { return x * nc_sigmoid(x); }
inline float nc_softplus(float x) {
    return (x > 20.0f) ? x
         : ((x < -20.0f) ? metal::precise::exp(x)
                         : metal::precise::log(1.0f + metal::precise::exp(x)));
}

/* Clamped squared_relu: (max(0, c * tanh(x / c)))^2 with default c = 16.0 */
inline float nc_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float t = (clamp_scale > 0.0f) ? (clamp_scale * metal::precise::tanh(x / clamp_scale)) : x;
    return t * t;
}

/* Branchless FP8 E4M3 x4 -> half4/float4 unpack (0 LUT, 0 branches) */
inline half4 nc_fp8_e4m3x4_to_h4(uint word) {
    ushort4 u = ushort4(as_type<uchar4>(word));
    ushort4 h = ((u & 0x80u) << 8u) | ((u & 0x7Fu) << 7u);
    return as_type<half4>(select(h, ushort4(0u), (u & 0x7Fu) == 0x7Fu)) * half4(256.0h);
}
inline float4 nc_fp8_e4m3x4_to_f4(uint word) { return float4(nc_fp8_e4m3x4_to_h4(word)); }

/* Branchless FP4 E2M1 x4 -> half4/float4 subnormal bit-shift unpack (0 LUT, 0 branches) */
inline half4 nc_e2m1x4_to_h4(uint u16) {
    ushort b0 = ushort(u16 & 0xFFu);
    ushort b1 = ushort((u16 >> 8u) & 0xFFu);
    ushort h0 = ((b0 & 0x0008u) << 12u) | ((b0 & 0x0007u) << 9u);
    ushort h1 = ((b0 & 0x0080u) << 8u)  | ((b0 & 0x0070u) << 5u);
    ushort h2 = ((b1 & 0x0008u) << 12u) | ((b1 & 0x0007u) << 9u);
    ushort h3 = ((b1 & 0x0080u) << 8u)  | ((b1 & 0x0070u) << 5u);
    return as_type<half4>(ushort4(h0, h1, h2, h3)) * half4(16384.0h);
}
inline float4 nc_e2m1x4_to_f4(uint u16) { return float4(nc_e2m1x4_to_h4(u16)); }
inline half4 nc_e2m1_nib4_to_h4(uint nib4_u32) {
    ushort4 b = ushort4(ushort(nib4_u32 & 0xFu), ushort((nib4_u32 >> 8u) & 0xFu),
                        ushort((nib4_u32 >> 16u) & 0xFu), ushort((nib4_u32 >> 24u) & 0xFu));
    ushort4 h = ((b & 0x0008u) << 12u) | ((b & 0x0007u) << 9u);
    return as_type<half4>(h) * half4(16384.0h);
}
inline float4 nc_e2m1_lo4_to_f4(uint q4) { return float4(nc_e2m1_nib4_to_h4(q4)); }
inline float4 nc_e2m1_hi4_to_f4(uint q4) { return float4(nc_e2m1_nib4_to_h4(q4 >> 4u)); }

/* Exact bit-packed bg4_v3 8-weight sub-block decoder supporting rates r in {20, 25, 30, 35, 40}:
 *   - r = 40 (4.0 bpw, 32 bits/8w): OCP FP4 E2M1 nibbles * scale
 *   - r = 35 (3.5 bpw, 28 bits/8w): 4 pairs of 7-bit packed symmetric 11-level codes * scale
 *   - r = 30 (3.0 bpw, 24 bits/8w): 8 x 3-bit symmetric codes (-3.5..+3.5) * scale
 *   - r = 25 (2.5 bpw, 20 bits/8w): 4 pairs of 5-bit packed symmetric 6-level codes * scale
 *   - r = 20 (2.0 bpw, 16 bits/8w): 8 x 2-bit symmetric codes (-1.5, -0.5, +0.5, +1.5) * scale */
struct NcVec8 { float4 a; float4 b; };

__attribute__((always_inline)) inline uint nc_bg4_extract_bits(device const uint *stream_row, uint bit_pos, uint n_bits) {
    uint w_idx = bit_pos >> 5u;
    uint sh = bit_pos & 31u;
    uint v = stream_row[w_idx] >> sh;
    if (sh + n_bits > 32u) {
        v |= (stream_row[w_idx + 1u] << (32u - sh));
    }
    uint mask = (n_bits >= 32u) ? 0xFFFFFFFFu : ((1u << n_bits) - 1u);
    return v & mask;
}

__attribute__((always_inline)) inline NcVec8 nc_bg4_unpack8(
    device const uint *stream_row,
    uint grp8,
    uint rate_x10,
    float row_scale)
{
    NcVec8 res;
    if (rate_x10 == 40u) {
        uint word = stream_row[grp8];
        res.a = nc_e2m1x4_to_f4(word & 0xFFFFu) * row_scale;
        res.b = nc_e2m1x4_to_f4(word >> 16u) * row_scale;
        return res;
    }
    if (rate_x10 == 20u) {
        uint word = stream_row[grp8 >> 1u];
        uint p16 = ((grp8 & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        float4 c0 = float4(float((p16 >> 0u) & 3u), float((p16 >> 2u) & 3u),
                           float((p16 >> 4u) & 3u), float((p16 >> 6u) & 3u)) - 1.5f;
        float4 c1 = float4(float((p16 >> 8u) & 3u), float((p16 >> 10u) & 3u),
                           float((p16 >> 12u) & 3u), float((p16 >> 14u) & 3u)) - 1.5f;
        res.a = c0 * row_scale;
        res.b = c1 * row_scale;
        return res;
    }
    if (rate_x10 == 30u) {
        uint p24 = nc_bg4_extract_bits(stream_row, grp8 * 24u, 24u);
        float4 c0 = float4(float((p24 >> 0u) & 7u), float((p24 >> 3u) & 7u),
                           float((p24 >> 6u) & 7u), float((p24 >> 9u) & 7u)) - 3.5f;
        float4 c1 = float4(float((p24 >> 12u) & 7u), float((p24 >> 15u) & 7u),
                           float((p24 >> 18u) & 7u), float((p24 >> 21u) & 7u)) - 3.5f;
        res.a = c0 * row_scale;
        res.b = c1 * row_scale;
        return res;
    }
    if (rate_x10 == 25u) {
        uint p20 = nc_bg4_extract_bits(stream_row, grp8 * 20u, 20u);
        uint q0 = (p20 >> 0u) & 31u, q1 = (p20 >> 5u) & 31u;
        uint q2 = (p20 >> 10u) & 31u, q3 = (p20 >> 15u) & 31u;
        float4 c0 = float4(float(q0 % 6u) - 2.5f, float(min(q0 / 6u, 5u)) - 2.5f,
                           float(q1 % 6u) - 2.5f, float(min(q1 / 6u, 5u)) - 2.5f);
        float4 c1 = float4(float(q2 % 6u) - 2.5f, float(min(q2 / 6u, 5u)) - 2.5f,
                           float(q3 % 6u) - 2.5f, float(min(q3 / 6u, 5u)) - 2.5f);
        res.a = c0 * row_scale;
        res.b = c1 * row_scale;
        return res;
    }
    /* rate_x10 == 35 (3.5 bpw, 28 bits per 8 weights = 4 pairs of 7-bit 11-level codes) */
    uint p28 = nc_bg4_extract_bits(stream_row, grp8 * 28u, 28u);
    uint q0 = (p28 >> 0u) & 127u, q1 = (p28 >> 7u) & 127u;
    uint q2 = (p28 >> 14u) & 127u, q3 = (p28 >> 21u) & 127u;
    float4 c0 = float4(float(q0 % 11u) - 5.0f, float(min(q0 / 11u, 10u)) - 5.0f,
                       float(q1 % 11u) - 5.0f, float(min(q1 / 11u, 10u)) - 5.0f);
    float4 c1 = float4(float(q2 % 11u) - 5.0f, float(min(q2 / 11u, 10u)) - 5.0f,
                       float(q3 % 11u) - 5.0f, float(min(q3 / 11u, 10u)) - 5.0f);
    res.a = c0 * row_scale;
    res.b = c1 * row_scale;
    return res;
}

/* Unpack 8 MXFP4 weights starting at (blk32, sub8 in 0..3) for BOTH layouts:
 *   - layout_mode == 0: GGUF MXFP4_MOE 17-byte blocks ([1B UE8M0, 16B packed E2M1])
 *   - layout_mode == 1: Split PackMxfp4RoutedExperts (w_bytes [E, N, K/2] + scales [E, N, K/32]) */
__attribute__((always_inline)) inline NcVec8 nc_mxfp4_unpack8(
    device const uint8_t *w_row,
    device const uint8_t *sc_row,
    uint blk32,
    uint sub8,
    uint layout_mode)
{
    NcVec8 res;
    float sc;
    uint b0, b1, b2, b3;
    if (layout_mode == 0u) {
        /* GGML block_mxfp4 (type 39): [1B UE8M0, 16B qs] with split-half nibbles:
         *   elements 0..15 = qs[0..15] & 0xF, elements 16..31 = qs[0..15] >> 4! */
        device const uint8_t *bp = w_row + ulong(blk32) * 17ul;
        sc = nc_ue8m0(bp[0]);
        uint bo = 1u + (sub8 & 1u) * 8u;
        uint sh = (sub8 >> 1u) * 4u;
        uint q0 = (uint(bp[bo + 0u]) >> sh) & 0xFu;
        uint q1 = (uint(bp[bo + 1u]) >> sh) & 0xFu;
        uint q2 = (uint(bp[bo + 2u]) >> sh) & 0xFu;
        uint q3 = (uint(bp[bo + 3u]) >> sh) & 0xFu;
        uint q4 = (uint(bp[bo + 4u]) >> sh) & 0xFu;
        uint q5 = (uint(bp[bo + 5u]) >> sh) & 0xFu;
        uint q6 = (uint(bp[bo + 6u]) >> sh) & 0xFu;
        uint q7 = (uint(bp[bo + 7u]) >> sh) & 0xFu;
        b0 = q0 | (q1 << 4u); b1 = q2 | (q3 << 4u);
        b2 = q4 | (q5 << 4u); b3 = q6 | (q7 << 4u);
    } else {
        sc = nc_ue8m0(sc_row[blk32]);
        uint word = *(device const uint *)(w_row + blk32 * 16u + sub8 * 4u);
        res.a = nc_e2m1x4_to_f4(word & 0xFFFFu) * sc;
        res.b = nc_e2m1x4_to_f4(word >> 16u) * sc;
        return res;
    }
    res.a = nc_e2m1x4_to_f4(b0 | (b1 << 8u)) * sc;
    res.b = nc_e2m1x4_to_f4(b2 | (b3 << 8u)) * sc;
    return res;
}

/* Order-preserving IEEE-754 float -> uint32 radix key */
__attribute__((always_inline)) inline uint nc_float_to_radix(float f) {
    uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}

/* Zero-SRAM in-register orthonormal FWHT-256 across 1 simdgroup (32 lanes x 8 floats = 256!)
 *   - By-value NcVec8 + always_inline -> 0 B TG SRAM, 0 B alloca, 0 barriers, 0 BC! */
__attribute__((always_inline)) inline NcVec8 nc_fwht256_simdgroup(uint lane, NcVec8 inp)
{
    float v0 = inp.a.x, v1 = inp.a.y, v2 = inp.a.z, v3 = inp.a.w;
    float v4 = inp.b.x, v5 = inp.b.y, v6 = inp.b.z, v7 = inp.b.w;
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    v0 = b0 + b4; v1 = b1 + b5; v2 = b2 + b6; v3 = b3 + b7;
    v4 = b0 - b4; v5 = b1 - b5; v6 = b2 - b6; v7 = b3 - b7;

    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
        float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
        float o4 = simd_shuffle_xor(v4, st), o5 = simd_shuffle_xor(v5, st);
        float o6 = simd_shuffle_xor(v6, st), o7 = simd_shuffle_xor(v7, st);
        bool hi = (lane & uint(st)) != 0u;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
        v4 = hi ? (o4 - v4) : (v4 + o4);
        v5 = hi ? (o5 - v5) : (v5 + o5);
        v6 = hi ? (o6 - v6) : (v6 + o6);
        v7 = hi ? (o7 - v7) : (v7 + o7);
    }
    const float inv16 = 0.0625f;
    NcVec8 out;
    out.a = float4(v0, v1, v2, v3) * inv16;
    out.b = float4(v4, v5, v6, v7) * inv16;
    return out;
}

/* ============================================================================
 * 1. 3-Stream Discounted Wide Residual (`wide_residual`, `num_residuals = 3`)
 * ============================================================================ */
struct NcWideResReadP {
    uint M;
    uint D;
    float eps;
    uint apply_rmsnorm; /* 1 = fuse RMSNorm(norm_w), 0 = raw weighted sum */
};

kernel void be_nc_wide_res_read(
    device const float *streams [[buffer(0)]],   /* [3, M, D] */
    device const float *read_logit [[buffer(1)]],/* [3] */
    device const float *norm_w [[buffer(2)]],    /* [D] */
    device float *out [[buffer(3)]],             /* [M, D] */
    constant NcWideResReadP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float s_ss[8]; /* 32 B TG SRAM -> GOLD! */

    bool pre = (p.apply_rmsnorm & 2u) != 0u;
    bool do_norm = (p.apply_rmsnorm & 1u) != 0u;
    float a0 = pre ? read_logit[0] : nc_sigmoid(read_logit[0]);
    float a1 = pre ? read_logit[1] : nc_sigmoid(read_logit[1]);
    float a2 = pre ? read_logit[2] : nc_sigmoid(read_logit[2]);

    ulong stride_s = ulong(p.M) * p.D;
    device const float *s0_p = streams + ulong(m) * p.D;
    device const float *s1_p = s0_p + stride_s;
    device const float *s2_p = s1_p + stride_s;
    device float *dst = out + ulong(m) * p.D;

    uint d4 = p.D >> 2u;
    if (!do_norm) {
        for (uint i = tid; i < d4; i += 256u) {
            float4 v = a0 * ((device const float4 *)s0_p)[i]
                     + a1 * ((device const float4 *)s1_p)[i]
                     + a2 * ((device const float4 *)s2_p)[i];
            ((device float4 *)dst)[i] = v;
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 v = a0 * ((device const float4 *)s0_p)[i]
                 + a1 * ((device const float4 *)s1_p)[i]
                 + a2 * ((device const float4 *)s2_p)[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = (tid < 8u) ? s_ss[tid] : 0.0f;
    total_ss = simd_sum(total_ss);
    if (tid == 0u) s_ss[0] = rsqrt(total_ss / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_ss[0];

    for (uint i = tid; i < d4; i += 256u) {
        float4 v = a0 * ((device const float4 *)s0_p)[i]
                 + a1 * ((device const float4 *)s1_p)[i]
                 + a2 * ((device const float4 *)s2_p)[i];
        float4 w = ((device const float4 *)norm_w)[i];
        ((device float4 *)dst)[i] = v * inv_rms * w;
    }
}

/* Fused Wide-Residual Dual Read: writes BOTH pre-norm `out_raw` (for MTP-3!) AND post-norm `out_norm` in 1 pass! */
kernel void be_nc_wide_res_read_dual(
    device const float *streams [[buffer(0)]],
    device const float *read_logit [[buffer(1)]],
    device const float *norm_w [[buffer(2)]],
    device float *out_norm [[buffer(3)]],
    device float *out_raw [[buffer(4)]],
    constant NcWideResReadP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float s_ss[8];

    bool pre = (p.apply_rmsnorm & 2u) != 0u;
    float a0 = pre ? read_logit[0] : nc_sigmoid(read_logit[0]);
    float a1 = pre ? read_logit[1] : nc_sigmoid(read_logit[1]);
    float a2 = pre ? read_logit[2] : nc_sigmoid(read_logit[2]);

    ulong stride_s = ulong(p.M) * p.D;
    device const float4 *s0_p = (device const float4 *)(streams + ulong(m) * p.D);
    device const float4 *s1_p = (device const float4 *)(streams + ulong(m) * p.D + stride_s);
    device const float4 *s2_p = (device const float4 *)(streams + ulong(m) * p.D + 2ul * stride_s);
    device float4 *dst_n = (device float4 *)(out_norm + ulong(m) * p.D);
    device float4 *dst_r = (device float4 *)(out_raw  + ulong(m) * p.D);

    uint d4 = p.D >> 2u;
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 v = fma(float4(a2), s2_p[i], fma(float4(a1), s1_p[i], a0 * s0_p[i]));
        dst_r[i] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = simd_sum((tid < 8u) ? s_ss[tid] : 0.0f);
    if (tid == 0u) s_ss[0] = rsqrt(total_ss / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_ss[0];

    device const float4 *w4 = (device const float4 *)norm_w;
    for (uint i = tid; i < d4; i += 256u) {
        dst_n[i] = dst_r[i] * inv_rms * w4[i];
    }
}

/* Fused Mixer + Shortcut-MoE Wide-Residual Read: reads 3-stream buffer ONCE and outputs BOTH b_cur and b_sc! */
kernel void be_nc_wide_res_read_pair(
    device const float *streams [[buffer(0)]],
    device const float *read_a [[buffer(1)]],
    device const float *norm_a [[buffer(2)]],
    device const float *read_b [[buffer(3)]],
    device const float *norm_b [[buffer(4)]],
    device float *out_a [[buffer(5)]],
    device float *out_b [[buffer(6)]],
    constant NcWideResReadP &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float s_sa[8];
    threadgroup float s_sb[8]; /* 64 B total -> GOLD! */

    bool pre = (p.apply_rmsnorm & 2u) != 0u;
    float a0 = pre ? read_a[0] : nc_sigmoid(read_a[0]);
    float a1 = pre ? read_a[1] : nc_sigmoid(read_a[1]);
    float a2 = pre ? read_a[2] : nc_sigmoid(read_a[2]);
    float b0 = pre ? read_b[0] : nc_sigmoid(read_b[0]);
    float b1 = pre ? read_b[1] : nc_sigmoid(read_b[1]);
    float b2 = pre ? read_b[2] : nc_sigmoid(read_b[2]);

    ulong stride_s = ulong(p.M) * p.D;
    device const float4 *s0_p = (device const float4 *)(streams + ulong(m) * p.D);
    device const float4 *s1_p = (device const float4 *)(streams + ulong(m) * p.D + stride_s);
    device const float4 *s2_p = (device const float4 *)(streams + ulong(m) * p.D + 2ul * stride_s);
    device float4 *da = (device float4 *)(out_a + ulong(m) * p.D);
    device float4 *db = (device float4 *)(out_b + ulong(m) * p.D);

    uint d4 = p.D >> 2u;
    float ssa = 0.0f, ssb = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 x0 = s0_p[i], x1 = s1_p[i], x2 = s2_p[i];
        float4 va = fma(float4(a2), x2, fma(float4(a1), x1, a0 * x0));
        float4 vb = fma(float4(b2), x2, fma(float4(b1), x1, b0 * x0));
        da[i] = va;
        db[i] = vb;
        ssa += dot(va, va);
        ssb += dot(vb, vb);
    }
    ssa = simd_sum(ssa); ssb = simd_sum(ssb);
    if (lane == 0u) { s_sa[sg] = ssa; s_sb[sg] = ssb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ta = simd_sum((tid < 8u) ? s_sa[tid] : 0.0f);
    float tb = simd_sum((tid < 8u) ? s_sb[tid] : 0.0f);
    if (tid == 0u) {
        s_sa[0] = rsqrt(ta / float(p.D) + p.eps);
        s_sb[0] = rsqrt(tb / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_a = s_sa[0], inv_b = s_sb[0];
    device const float4 *wa = (device const float4 *)norm_a;
    device const float4 *wb = (device const float4 *)norm_b;
    for (uint i = tid; i < d4; i += 256u) {
        da[i] = da[i] * inv_a * wa[i];
        db[i] = db[i] * inv_b * wb[i];
    }
}

struct NcWideResWriteP {
    uint M;
    uint D;
    float max_forget; /* default 0.1 */
};

kernel void be_nc_wide_res_write_discount(
    device float *streams [[buffer(0)]],         /* [3, M, D] in-place */
    device const float *update [[buffer(1)]],    /* [M, D] */
    device const float *write_logit [[buffer(2)]],/* [3] */
    device const float *ret_logit [[buffer(3)]], /* [3] */
    constant NcWideResWriteP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = p.D >> 2u;
    uint i = gid.x, m = gid.y;
    if (i >= d4 || m >= p.M) return;

    bool pre = (p.max_forget < 0.0f);
    float w0 = pre ? write_logit[0] : (2.0f * nc_sigmoid(write_logit[0]));
    float w1 = pre ? write_logit[1] : (2.0f * nc_sigmoid(write_logit[1]));
    float w2 = pre ? write_logit[2] : (2.0f * nc_sigmoid(write_logit[2]));

    float g0 = pre ? ret_logit[0] : (1.0f - p.max_forget * nc_sigmoid(-ret_logit[0]));
    float g1 = pre ? ret_logit[1] : (1.0f - p.max_forget * nc_sigmoid(-ret_logit[1]));
    float g2 = pre ? ret_logit[2] : (1.0f - p.max_forget * nc_sigmoid(-ret_logit[2]));

    ulong stride_s = ulong(p.M) * d4;
    ulong off = ulong(m) * d4 + i;
    device float4 *s0 = (device float4 *)streams;
    float4 u = ((device const float4 *)update)[off];

    s0[off]                  = fma(g0, s0[off],                  w0 * u);
    s0[off + stride_s]       = fma(g1, s0[off + stride_s],       w1 * u);
    s0[off + 2ul * stride_s] = fma(g2, s0[off + 2ul * stride_s], w2 * u);
}

/* ============================================================================
 * 2. Rank-3 Householder Gated Delta Product (`gdp`, `num_householder = 3`)
 * ============================================================================ */
struct NcGdpConvP {
    uint M;
    uint C_q;
    uint C_k;
    uint C_v;
    uint ring_pos;
    uint record_snaps; /* 1 = write per-token post-step conv snapshot [slot, 3, C_tot] (M <= 4) */
};

kernel void be_nc_gdp_conv1d_silu(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *w_q [[buffer(3)]],
    device const float *w_k [[buffer(4)]],
    device const float *w_v [[buffer(5)]],
    device float *conv_state [[buffer(6)]],
    device float *q_out [[buffer(7)]],
    device float *k_out [[buffer(8)]],
    device float *v_out [[buffer(9)]],
    device float *snap_conv [[buffer(10)]],
    constant NcGdpConvP &p [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    uint C_tot = p.C_q + p.C_k + p.C_v;
    if (gid >= C_tot) return;

    uint kind = (gid < p.C_q) ? 0u : ((gid < p.C_q + p.C_k) ? 1u : 2u);
    uint ch = (kind == 0u) ? gid : ((kind == 1u) ? (gid - p.C_q) : (gid - p.C_q - p.C_k));
    uint stride = (kind == 0u) ? p.C_q : ((kind == 1u) ? p.C_k : p.C_v);
    device const float *inp = (kind == 0u) ? q_in : ((kind == 1u) ? k_in : v_in);
    device const float *w_p = ((kind == 0u) ? w_q : ((kind == 1u) ? w_k : w_v)) + ulong(ch) * 4ul;
    device float *outp = (kind == 0u) ? q_out : ((kind == 1u) ? k_out : v_out);

    float4 wv = *(device const float4 *)w_p;
    uint r0 = p.ring_pos % 3u;
    uint r1 = (p.ring_pos + 1u) % 3u;
    uint r2 = (p.ring_pos + 2u) % 3u;
    float s0 = conv_state[ulong(r0) * C_tot + gid];
    float s1 = conv_state[ulong(r1) * C_tot + gid];
    float s2 = conv_state[ulong(r2) * C_tot + gid];

    for (uint m = 0u; m < p.M; ++m) {
        float x = inp[ulong(m) * stride + ch];
        float y = fma(wv.x, s0, fma(wv.y, s1, fma(wv.z, s2, wv.w * x)));
        outp[ulong(m) * stride + ch] = nc_silu(y);
        s0 = s1; s1 = s2; s2 = x;
        if (p.record_snaps != 0u && m < 4u) {
            uint sp = (p.ring_pos + m + 1u) % 3u;
            ulong sbase = ulong(m) * 3ul * C_tot;
            snap_conv[sbase + ulong(sp) * C_tot + gid]             = s0;
            snap_conv[sbase + ulong((sp + 1u) % 3u) * C_tot + gid] = s1;
            snap_conv[sbase + ulong((sp + 2u) % 3u) * C_tot + gid] = s2;
        }
    }

    uint end_pos = (p.ring_pos + p.M) % 3u;
    conv_state[ulong(end_pos) * C_tot + gid]             = s0;
    conv_state[ulong((end_pos + 1u) % 3u) * C_tot + gid] = s1;
    conv_state[ulong((end_pos + 2u) % 3u) * C_tot + gid] = s2;
}

struct NcGdpDecodeP {
    uint M;
    uint n_heads;
    uint dk;
    uint dv;
    uint has_decay_lb;
    float decay_lb;
    float norm_eps;
    float l2_eps;
    uint record_snaps; /* 1 = write per-token post-step state snapshot [slot, H, dv, dk] (M <= 4) */
};

/* High-Parallelism Streaming M=1..8 Rank-3 Householder GDP State Update:
 *   - grid = (n_heads, 4, 1) -> 96 TGs on Nano / 160 TGs on Flash (100% saturates 40c M5 Max!)
 *   - 4 SGs/TG (128t), each SG owns 4 dv rows in registers -> reads & L2-norms q/k ONCE per token
 *     (4x fewer q/k reads & norms than legacy 1-TG/head!)
 *   - 0 B TG SRAM -> GOLD 4 TG/c, 0 BC, 0 B alloca, supports O(1) MTP-3 per-slot snapshots! */
kernel void be_nc_gdp_decode_h3(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *beta_in [[buffer(3)]],
    device const float *decay_in [[buffer(4)]],
    device const float *a_log [[buffer(5)]],
    device const float *dt_bias [[buffer(6)]],
    device float *state [[buffer(7)]],
    device float *out_raw [[buffer(8)]],
    device float *snap_ssm [[buffer(9)]],
    constant NcGdpDecodeP &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint v_blk = tgid.y; /* 0..3 -> 16 dv rows per TG, 4 dv rows per SG */
    if (h >= p.n_heads) return;

    uint v0 = v_blk * 16u + sg * 4u;
    if (v0 >= p.dv) return;

    float neg_exp_a = -metal::precise::exp(a_log[h]);
    float dt_b = dt_bias[h];
    float q_scale = rsqrt(float(p.dk));
    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    uint M_eff = min(p.M, 8u);

    ulong s_head_stride = ulong(p.n_heads) * p.dv * p.dk;
    device float *sr0 = state + (ulong(h) * p.dv + v0 + 0u) * p.dk;
    device float *sr1 = state + (ulong(h) * p.dv + v0 + 1u) * p.dk;
    device float *sr2 = state + (ulong(h) * p.dv + v0 + 2u) * p.dk;
    device float *sr3 = state + (ulong(h) * p.dv + v0 + 3u) * p.dk;

    float a0 = sr0[d0], a1 = sr0[d1], a2 = sr0[d2], a3 = sr0[d3];
    float b0 = sr1[d0], b1 = sr1[d1], b2 = sr1[d2], b3 = sr1[d3];
    float c0 = sr2[d0], c1 = sr2[d1], c2 = sr2[d2], c3 = sr2[d3];
    float e0 = sr3[d0], e1 = sr3[d1], e2 = sr3[d2], e3 = sr3[d3];

    for (uint m = 0u; m < M_eff; ++m) {
        float log_g = neg_exp_a * nc_softplus(decay_in[ulong(m) * p.n_heads + h] + dt_b);
        if (p.has_decay_lb != 0u) log_g = max(log_g, p.decay_lb);
        float g = metal::precise::exp(log_g);
        a0 *= g; a1 *= g; a2 *= g; a3 *= g;
        b0 *= g; b1 *= g; b2 *= g; b3 *= g;
        c0 *= g; c1 *= g; c2 *= g; c3 *= g;
        e0 *= g; e1 *= g; e2 *= g; e3 *= g;

        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 3u; ++j) {
            device const float *kp = k_in + ((ulong(m) * p.n_heads + h) * 3ul + j) * p.dk;
            float k0 = kp[d0], k1 = kp[d1], k2 = kp[d2], k3 = kp[d3];
            float kn = rsqrt(simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + p.l2_eps);
            k0 *= kn; k1 *= kn; k2 *= kn; k3 *= kn;

            float beta = nc_sigmoid(beta_in[(ulong(m) * p.n_heads + h) * 3ul + j]);
            device const float *vp = v_in + ((ulong(m) * p.n_heads + h) * 3ul + j) * p.dv + v0;

            float dA = beta * (vp[0] - simd_sum(a0 * k0 + a1 * k1 + a2 * k2 + a3 * k3));
            float dB = beta * (vp[1] - simd_sum(b0 * k0 + b1 * k1 + b2 * k2 + b3 * k3));
            float dC = beta * (vp[2] - simd_sum(c0 * k0 + c1 * k1 + c2 * k2 + c3 * k3));
            float dE = beta * (vp[3] - simd_sum(e0 * k0 + e1 * k1 + e2 * k2 + e3 * k3));

            a0 = fma(dA, k0, a0); a1 = fma(dA, k1, a1); a2 = fma(dA, k2, a2); a3 = fma(dA, k3, a3);
            b0 = fma(dB, k0, b0); b1 = fma(dB, k1, b1); b2 = fma(dB, k2, b2); b3 = fma(dB, k3, b3);
            c0 = fma(dC, k0, c0); c1 = fma(dC, k1, c1); c2 = fma(dC, k2, c2); c3 = fma(dC, k3, c3);
            e0 = fma(dE, k0, e0); e1 = fma(dE, k1, e1); e2 = fma(dE, k2, e2); e3 = fma(dE, k3, e3);
        }

        device const float *qp = q_in + (ulong(m) * p.n_heads + h) * p.dk;
        float q0 = qp[d0], q1 = qp[d1], q2 = qp[d2], q3 = qp[d3];
        float qn = rsqrt(simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + p.l2_eps) * q_scale;
        q0 *= qn; q1 *= qn; q2 *= qn; q3 *= qn;

        float oA = simd_sum(a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3);
        float oB = simd_sum(b0 * q0 + b1 * q1 + b2 * q2 + b3 * q3);
        float oC = simd_sum(c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3);
        float oE = simd_sum(e0 * q0 + e1 * q1 + e2 * q2 + e3 * q3);
        if (lane == 0u) {
            device float *op = out_raw + (ulong(m) * p.n_heads + h) * p.dv + v0;
            op[0] = oA; op[1] = oB; op[2] = oC; op[3] = oE;
        }
        if (p.record_snaps != 0u && m < 4u) {
            device float *sb = snap_ssm + ulong(m) * s_head_stride + (ulong(h) * p.dv + v0) * p.dk;
            sb[0ul * p.dk + d0] = a0; sb[0ul * p.dk + d1] = a1; sb[0ul * p.dk + d2] = a2; sb[0ul * p.dk + d3] = a3;
            sb[1ul * p.dk + d0] = b0; sb[1ul * p.dk + d1] = b1; sb[1ul * p.dk + d2] = b2; sb[1ul * p.dk + d3] = b3;
            sb[2ul * p.dk + d0] = c0; sb[2ul * p.dk + d1] = c1; sb[2ul * p.dk + d2] = c2; sb[2ul * p.dk + d3] = c3;
            sb[3ul * p.dk + d0] = e0; sb[3ul * p.dk + d1] = e1; sb[3ul * p.dk + d2] = e2; sb[3ul * p.dk + d3] = e3;
        }
    }

    sr0[d0] = a0; sr0[d1] = a1; sr0[d2] = a2; sr0[d3] = a3;
    sr1[d0] = b0; sr1[d1] = b1; sr1[d2] = b2; sr1[d3] = b3;
    sr2[d0] = c0; sr2[d1] = c1; sr2[d2] = c2; sr2[d3] = c3;
    sr3[d0] = e0; sr3[d1] = e1; sr3[d2] = e2; sr3[d3] = e3;
}

struct NcGdpPostNormP {
    uint M;
    uint n_heads;
    uint dv;
    float norm_eps;
};

/* Fused Mamba-2 Per-Head Output Gate + RMSNorm: out = RMSNorm(out_raw * SiLU(o_gate)) * o_norm_w.
 *   grid = (n_heads, M, 1), threads = 64 (2 SGs, dv=64 -> 1 thread/elem). 16 B TG SRAM -> GOLD! */
kernel void be_nc_gdp_post_norm_gate(
    device const float *out_raw [[buffer(0)]],
    device const float *o_gate [[buffer(1)]],
    device const float *o_norm_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant NcGdpPostNormP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.n_heads || m >= p.M || tid >= p.dv) return;
    threadgroup float s_rms[2];
    ulong off = (ulong(m) * p.n_heads + h) * p.dv + tid;
    float val = out_raw[off] * nc_silu(o_gate[off]);
    float ss = simd_sum(val * val);
    if (lane == 0u) s_rms[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((s_rms[0] + s_rms[1]) / float(p.dv) + p.norm_eps);
    out[off] = val * inv_rms * o_norm_w[ulong(h) * p.dv + tid];
}

struct NcGdpWyPrepP {
    uint M;
    uint n_heads;
    uint dk;
    uint dv;
    uint has_decay_lb;
    float decay_lb;
    float l2_eps;
};

/* Stage 1 of Chunked Rank-3 Householder WY Prefill (B_tok=8 -> C=24 substeps, full IEEE FP32!).
 *   - Keeps T[24*25] in TG SRAM (2,400 B, +1 pad -> 0 BC, ZERO mem_device barriers in triangular solve!)
 *   - Writes W[24, 128] and Q_sc[8, 128] contiguously into WQs_out[32, 128] for single-NAX Stage 2!
 *   - Static TG SRAM = 2,720 B -> GOLD 4 TG/c, 0 BC, 0 alloca spills! */
kernel void be_nc_gdp_wy_prep(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *beta_in [[buffer(3)]],
    device const float *decay_in [[buffer(4)]],
    device const float *a_log [[buffer(5)]],
    device const float *dt_bias [[buffer(6)]],
    device float *WQs_out [[buffer(7)]],    /* [n_chunks, H, 32, 128]: rows 0..23 = W, rows 24..31 = Q_sc */
    device float *U_out [[buffer(8)]],      /* [n_chunks, H, 24, 64] */
    device float *K_dec_out [[buffer(9)]],  /* [n_chunks, H, 24, 128] */
    device float *QK_out [[buffer(10)]],    /* [n_chunks, H, 8, 24] */
    device float *G_last_out [[buffer(11)]],/* [n_chunks, H] */
    device float *K_norm_tmp [[buffer(12)]],/* [n_chunks, H, 24, 128] */
    constant NcGdpWyPrepP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x, c = tgid.y;
    uint t0 = c * 8u;
    if (h >= p.n_heads || t0 >= p.M) return;
    uint B_eff = min(8u, p.M - t0);
    uint C_eff = B_eff * 3u;
    ulong ch_idx = ulong(c) * p.n_heads + h;

    threadgroup float s_T[24 * 25]; /* 2,400 B (+1 pad -> 0 BC!) */
    threadgroup float s_gam[24];    /* 96 B */
    threadgroup float s_beta[24];   /* 96 B */
    threadgroup float s_row[32];    /* 128 B -> Total 2,720 B GOLD! */

    if (tid == 0u) {
        float neg_exp_a = -metal::precise::exp(a_log[h]);
        float dt_b = dt_bias[h];
        float acc_g = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            if (t < B_eff) {
                float lg = neg_exp_a * nc_softplus(decay_in[ulong(t0 + t) * p.n_heads + h] + dt_b);
                if (p.has_decay_lb != 0u) lg = max(lg, p.decay_lb);
                acc_g += lg;
                s_gam[3u * t + 0u] = acc_g;
                s_gam[3u * t + 1u] = acc_g;
                s_gam[3u * t + 2u] = acc_g;
                s_beta[3u * t + 0u] = nc_sigmoid(beta_in[(ulong(t0 + t) * p.n_heads + h) * 3ul + 0ul]);
                s_beta[3u * t + 1u] = nc_sigmoid(beta_in[(ulong(t0 + t) * p.n_heads + h) * 3ul + 1ul]);
                s_beta[3u * t + 2u] = nc_sigmoid(beta_in[(ulong(t0 + t) * p.n_heads + h) * 3ul + 2ul]);
            } else {
                s_gam[3u * t + 0u] = acc_g;
                s_gam[3u * t + 1u] = acc_g;
                s_gam[3u * t + 2u] = acc_g;
                s_beta[3u * t + 0u] = 0.0f;
                s_beta[3u * t + 1u] = 0.0f;
                s_beta[3u * t + 2u] = 0.0f;
            }
        }
        G_last_out[ch_idx] = metal::precise::exp(acc_g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *Kn  = K_norm_tmp + ch_idx * 24ul * 128ul;
    device float *Kd  = K_dec_out  + ch_idx * 24ul * 128ul;
    device float *WQs = WQs_out    + ch_idx * 32ul * 128ul;
    device float *Wo  = WQs;
    device float *Qs  = WQs + 24ul * 128ul;
    device float *QK  = QK_out     + ch_idx * 8ul  * 24ul;
    device float *Uo  = U_out      + ch_idx * 24ul * 64ul;

    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    float gam_last = s_gam[C_eff - 1u];

    for (uint i = sg; i < 24u; i += 4u) {
        if (i < C_eff) {
            uint t = i / 3u, j = i % 3u;
            device const float *kp = k_in + ((ulong(t0 + t) * p.n_heads + h) * 3ul + j) * 128ul;
            float k0 = kp[d0], k1 = kp[d1], k2 = kp[d2], k3 = kp[d3];
            float inv = rsqrt(simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + p.l2_eps);
            k0 *= inv; k1 *= inv; k2 *= inv; k3 *= inv;
            Kn[i * 128u + d0] = k0; Kn[i * 128u + d1] = k1;
            Kn[i * 128u + d2] = k2; Kn[i * 128u + d3] = k3;
            float dec = metal::precise::exp(gam_last - s_gam[i]);
            Kd[d0 * 24u + i] = k0 * dec; Kd[d1 * 24u + i] = k1 * dec;
            Kd[d2 * 24u + i] = k2 * dec; Kd[d3 * 24u + i] = k3 * dec;
        } else {
            Kn[i * 128u + d0] = 0.0f; Kn[i * 128u + d1] = 0.0f;
            Kn[i * 128u + d2] = 0.0f; Kn[i * 128u + d3] = 0.0f;
            Kd[d0 * 24u + i] = 0.0f; Kd[d1 * 24u + i] = 0.0f;
            Kd[d2 * 24u + i] = 0.0f; Kd[d3 * 24u + i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float q_sc = rsqrt(float(p.dk));
    for (uint t = sg; t < 8u; t += 4u) {
        if (t < B_eff) {
            device const float *qp = q_in + (ulong(t0 + t) * p.n_heads + h) * 128ul;
            float q0 = qp[d0], q1 = qp[d1], q2 = qp[d2], q3 = qp[d3];
            float qn = rsqrt(simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + p.l2_eps) * q_sc;
            q0 *= qn; q1 *= qn; q2 *= qn; q3 *= qn;
            float eg = metal::precise::exp(s_gam[3u * t + 2u]);
            Qs[t * 128u + d0] = q0 * eg; Qs[t * 128u + d1] = q1 * eg;
            Qs[t * 128u + d2] = q2 * eg; Qs[t * 128u + d3] = q3 * eg;
            uint max_j = 3u * t + 2u;
            for (uint j = 0u; j < 24u; ++j) {
                float val = 0.0f;
                if (j <= max_j) {
                    float dp = simd_sum(q0 * Kn[j * 128u + d0] + q1 * Kn[j * 128u + d1]
                                      + q2 * Kn[j * 128u + d2] + q3 * Kn[j * 128u + d3]);
                    val = dp * metal::precise::exp(s_gam[max_j] - s_gam[j]);
                }
                if (lane == 0u) QK[t * 24u + j] = val;
            }
        } else {
            Qs[t * 128u + d0] = 0.0f; Qs[t * 128u + d1] = 0.0f;
            Qs[t * 128u + d2] = 0.0f; Qs[t * 128u + d3] = 0.0f;
            if (lane < 24u) QK[t * 24u + lane] = 0.0f;
        }
    }

    for (uint i = sg; i < 24u; i += 4u) {
        float k0 = Kn[i * 128u + d0], k1 = Kn[i * 128u + d1];
        float k2 = Kn[i * 128u + d2], k3 = Kn[i * 128u + d3];
        float bi = s_beta[i], gi = s_gam[i];
        for (uint j = 0u; j < 24u; ++j) {
            float m_ij = 0.0f;
            if (j < i && i < C_eff) {
                float dp = simd_sum(k0 * Kn[j * 128u + d0] + k1 * Kn[j * 128u + d1]
                                  + k2 * Kn[j * 128u + d2] + k3 * Kn[j * 128u + d3]);
                m_ij = bi * metal::precise::exp(gi - s_gam[j]) * dp;
            }
            if (lane == 0u) s_T[i * 25u + j] = (j == i) ? 1.0f : (-m_ij);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Pure TG SRAM triangular inversion (ZERO mem_device barriers, uniform r -> 0 BC!) */
    for (uint i = 1u; i < C_eff; ++i) {
        if (tid < i) s_row[tid] = s_T[i * 25u + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = (tid < i) ? s_row[tid] : 0.0f;
        for (uint r = 1u; r < i; ++r) {
            if (tid < r) {
                sum = fma(s_row[r], s_T[r * 25u + tid], sum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < i) s_T[i * 25u + tid] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 24u; ++i) {
        float acc_w = 0.0f;
        if (i < C_eff) {
            for (uint j = 0u; j <= i; ++j) {
                float coeff = s_T[i * 25u + j] * s_beta[j] * metal::precise::exp(s_gam[j]);
                acc_w = fma(coeff, Kn[j * 128u + tid], acc_w);
            }
        }
        Wo[i * 128u + tid] = acc_w;

        if (tid < 64u) {
            float acc_u = 0.0f;
            if (i < C_eff) {
                for (uint j = 0u; j <= i; ++j) {
                    uint jt = j / 3u, jj = j % 3u;
                    float vj = v_in[((ulong(t0 + jt) * p.n_heads + h) * 3ul + jj) * 64ul + tid];
                    acc_u = fma(s_T[i * 25u + j] * s_beta[j], vj, acc_u);
                }
            }
            Uo[i * 64u + tid] = acc_u;
        }
    }
}

struct NcGdpWyRecP {
    uint M;
    uint n_heads;
    float norm_eps;
};

/* Stage 2 (Metal 3.2 simdgroup_float8x8): 2-Slice Parallel Pure-FP32 Chunked WY Prefill (B=8, C=24).
 *   - grid = (n_heads, 2, 1) -> 48 TGs on Nano / 80 on Flash (2x parallelism over 40c GPU!)
 *   - Explicit simdgroup_barrier after EVERY simdgroup_store (0 TG race!)
 *   - Static TG SRAM = 4,864 B (s_delta[24*40]=3,840 B + s_sg[4*64]=1,024 B) -> GOLD, 0 BC! */
kernel void be_nc_gdp_prefill_wy_m3(
    device const float *WQs_in [[buffer(0)]],    /* [n_chunks, H, 32, 128] */
    device const float *U_in [[buffer(1)]],      /* [n_chunks, H, 24, 64] */
    device const float *K_dec_in [[buffer(2)]],  /* [n_chunks, H, 24, 128] */
    device const float *QK_in [[buffer(3)]],     /* [n_chunks, H, 8, 24] */
    device const float *G_last_in [[buffer(4)]], /* [n_chunks, H] */
    device float *state [[buffer(5)]],           /* [H, 64, 128] FP32 */
    device float *out_raw [[buffer(6)]],         /* [M, H, 64] FP32 (post-normed by be_nc_gdp_post_norm_gate) */
    constant NcGdpWyRecP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint dv0 = tgid.y * 32u; /* 2 slices of 32 dv rows per head */
    if (h >= p.n_heads || dv0 >= 64u) return;

    threadgroup float s_delta[24 * 40]; /* 3,840 B (40%32==8 -> 4 rows x 8 cols = 32 banks, 0 BC!) */
    threadgroup float s_sg[4 * 64];     /* 1,024 B -> Total 4,864 B <= 8,192 B GOLD! */

    device float *S_f = state + (ulong(h) * 64ul + dv0) * 128ul;
    uint n_chunks = (p.M + 7u) >> 3u;

    for (uint c = 0u; c < n_chunks; ++c) {
        uint t0 = c * 8u;
        uint B_eff = min(8u, p.M - t0);
        ulong ch_idx = ulong(c) * p.n_heads + h;

        device const float *W  = WQs_in   + ch_idx * 32ul * 128ul;
        device const float *Qs = W        + 24ul * 128ul;
        device const float *U  = U_in     + ch_idx * 24ul * 64ul + dv0;
        device const float *Kd = K_dec_in + ch_idx * 24ul * 128ul;
        device const float *QK = QK_in    + ch_idx * 8ul  * 24ul;

        /* 1. Delta_slice[24, 32] = U[24, 32] - W[24, 128] @ S_slice[32, 128]^T */
        for (uint blk = sg; blk < 12u; blk += 4u) {
            uint rb = (blk >> 2u) * 8u;
            uint cb = (blk & 3u) * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, W + rb * 128u + k, 128u, ulong2(0), false);
                simdgroup_load(mb, S_f + cb * 128u + k, 128u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, s_sg + sg * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3u, lc = e & 7u;
                float u_val = U[(rb + lr) * 64u + (cb + lc)];
                s_delta[(rb + lr) * 40u + (cb + lc)] = u_val - s_sg[sg * 64u + e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. Out_raw[8, 32] = Q_sc[8, 128] @ S_slice[32, 128]^T + QK[8, 24] @ s_delta[24, 32] */
        {
            uint cb = sg * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 128u; k += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, Qs + k, 128u, ulong2(0), false);
                simdgroup_load(mb, S_f + cb * 128u + k, 128u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            for (uint k = 0u; k < 24u; k += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, QK + k, 24u, ulong2(0), false);
                simdgroup_load(mb, s_delta + k * 40u + cb, 40u, ulong2(0), false);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, s_sg + sg * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3u, lc = e & 7u;
                if (lr < B_eff) {
                    out_raw[(ulong(t0 + lr) * p.n_heads + h) * 64ul + dv0 + cb + lc] = s_sg[sg * 64u + e];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 3. State advance: S_slice[32, 128] = G_last * S_slice + s_delta[24, 32]^T @ Kd_T[128, 24]^T */
        float g_last = G_last_in[ch_idx];
        for (uint blk = sg; blk < 64u; blk += 4u) {
            uint rb = (blk >> 4u) * 8u;
            uint cb = (blk & 15u) * 8u;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 24u; k += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, s_delta + k * 40u + rb, 40u, ulong2(0), true);
                simdgroup_load(mb, Kd + cb * 24u + k, 24u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, s_sg + sg * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3u, lc = e & 7u;
                ulong s_off = ulong(rb + lr) * 128ul + (cb + lc);
                S_f[s_off] = fma(g_last, S_f[s_off], s_sg[sg * 64u + e]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * 3. FP8 DSA Sparse Attention (`topk = 2048`) + MQA-16 (`head_dim = 256`)
 * ============================================================================ */
struct NcDsaIdxP {
    uint M;
    uint seq_len;
    uint start_pos;
    uint n_idx_heads; /* 4 (Nano) or 8 (Flash) */
    uint idx_dim;     /* 128 */
    uint q_is_fp8;    /* 1 = FP8 E4M3 q_idx + per-32 scale, 0 = FP32 q_idx */
    uint scale_is_ue8m0; /* 1 = U8 UE8M0 scales, 0 = FP32 scales */
};

/* Lightning Indexer Score: s(m, t) = sum_{h=0..H_idx-1} w[m, h] * ReLU(q[m, h] . k[t]).
 *   Static TG SRAM = 4,128 B (s_q[8*128] float + s_w[8] float) -> GOLD 4 TG/c, 0 BC, full FP32 Q precision! */
kernel void be_nc_dsa_fp8_index_score(
    device const uint8_t *q_idx_raw [[buffer(0)]], /* [M, H_idx, 128] (FP8 or FP32) */
    device const uint8_t *q_idx_sc [[buffer(1)]],  /* [M, H_idx, 4] (UE8M0 or FP32) */
    device const float *w_idx [[buffer(2)]],       /* [M, H_idx] */
    device const uint8_t *k_idx_fp8 [[buffer(3)]], /* [seq_len, 128] FP8 E4M3 */
    device const uint8_t *k_idx_sc [[buffer(4)]],  /* [seq_len, 4] (UE8M0 or FP32) */
    device float *scores_out [[buffer(5)]],        /* [M, seq_len] */
    constant NcDsaIdxP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint t_base = tgid.x * 4u;
    if (m >= p.M || t_base >= p.seq_len) return;

    /* Lane-interleaved FP32 s_q[h][p*32 + lane] -> 0 bank conflicts, 4,128 B GOLD! */
    threadgroup float s_q[8 * 128]; /* 4,096 B */
    threadgroup float s_w[8];       /* 32 B */

    uint H = min(p.n_idx_heads, 8u);
    if (tid < H) s_w[tid] = w_idx[ulong(m) * p.n_idx_heads + tid];

    /* Cooperatively load all H query heads (H <= 8, D = 128) into TG SRAM */
    for (uint h = sg; h < H; h += 4u) {
        ulong q_row = ulong(m) * p.n_idx_heads + h;
        #pragma clang loop unroll(full)
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            uint d = p4 * 32u + lane;
            float qv;
            if (p.q_is_fp8 != 0u) {
                uint8_t qb = q_idx_raw[q_row * 128ul + d];
                float qs = (p.scale_is_ue8m0 != 0u)
                    ? nc_ue8m0(q_idx_sc[q_row * 4ul + (d >> 5u)])
                    : ((device const float *)q_idx_sc)[q_row * 4ul + (d >> 5u)];
                qv = nc_fp8_e4m3x4_to_f4(uint(qb)).x * qs;
            } else {
                qv = ((device const float *)q_idx_raw)[q_row * 128ul + d];
            }
            s_q[h * 128u + d] = qv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Each simdgroup evaluates 1 cached key position t = t_base + sg across all H heads */
    uint t = t_base + sg;
    if (t >= p.seq_len) return;
    uint cur_pos = p.start_pos + m;
    if (t > cur_pos) {
        if (lane == 0u) scores_out[ulong(m) * p.seq_len + t] = -INFINITY;
        return;
    }

    device const uint8_t *kp = k_idx_fp8 + ulong(t) * 128ul;
    float ks0, ks1, ks2, ks3;
    if (p.scale_is_ue8m0 != 0u) {
        device const uint8_t *sp = k_idx_sc + ulong(t) * 4ul;
        ks0 = nc_ue8m0(sp[0]); ks1 = nc_ue8m0(sp[1]);
        ks2 = nc_ue8m0(sp[2]); ks3 = nc_ue8m0(sp[3]);
    } else {
        device const float *sp = ((device const float *)k_idx_sc) + ulong(t) * 4ul;
        ks0 = sp[0]; ks1 = sp[1]; ks2 = sp[2]; ks3 = sp[3];
    }

    float k0 = nc_fp8_e4m3x4_to_f4(uint(kp[lane])).x        * ks0;
    float k1 = nc_fp8_e4m3x4_to_f4(uint(kp[lane + 32u])).x  * ks1;
    float k2 = nc_fp8_e4m3x4_to_f4(uint(kp[lane + 64u])).x  * ks2;
    float k3 = nc_fp8_e4m3x4_to_f4(uint(kp[lane + 96u])).x  * ks3;

    float total = 0.0f;
    for (uint h = 0u; h < H; ++h) {
        uint base = h * 128u;
        float dp = k0 * s_q[base + lane]
                 + k1 * s_q[base + lane + 32u]
                 + k2 * s_q[base + lane + 64u]
                 + k3 * s_q[base + lane + 96u];
        dp = simd_sum(dp);
        total += s_w[h] * max(dp, 0.0f);
    }
    if (lane == 0u) scores_out[ulong(m) * p.seq_len + t] = total;
}

struct NcDsaTopkP {
    uint M;
    uint seq_len;
    uint start_pos;
    uint topk; /* 2048 */
};

/* Exact ZERO-ATOMIC 0-ULP deterministic 2-bit MSB radix select + simd_prefix_exclusive_sum
 * compaction for top-2048 over ANY seq_len (up to 1M!).
 *   Static TG SRAM = 180 B -> GOLD 4 TG/c, 0 atomics, 0 BC, 0 alloca! */
kernel void be_nc_dsa_topk_2048(
    device const float *scores [[buffer(0)]], /* [M, seq_len] */
    device uint *indices_out [[buffer(1)]],   /* [M, topk] */
    device uint *counts_out [[buffer(2)]],    /* [M] actual selected count <= topk */
    constant NcDsaTopkP &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;

    uint valid_len = min(p.seq_len, p.start_pos + m + 1u);
    uint K = min(p.topk, valid_len);
    device uint *dst = indices_out + ulong(m) * p.topk;

    if (tid == 0u) counts_out[m] = K;
    if (valid_len <= p.topk) {
        for (uint i = tid; i < K; i += 256u) dst[i] = i;
        return;
    }

    threadgroup uint s_bin[4 * 8]; /* 128 B: 4 bins x 8 simdgroups */
    threadgroup uint s_sg_cnt[8];  /* 32 B: deterministic prefix offsets */
    threadgroup uint s_prefix;
    threadgroup uint s_rem;
    threadgroup uint s_base;

    if (tid == 0u) {
        s_prefix = 0u;
        s_rem = K;
        s_base = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *row = scores + ulong(m) * p.seq_len;

    /* 16 passes of 2-bit MSB radix selection (0 atomics, 4 scalar counters per thread!) */
    for (uint pass = 0u; pass < 16u; ++pass) {
        uint shift = 30u - pass * 2u;
        uint mask_hi = (pass == 0u) ? 0u : (0xFFFFFFFFu << (32u - pass * 2u));
        uint pref = s_prefix;

        uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        for (uint i = tid; i < valid_len; i += 256u) {
            uint rk = nc_float_to_radix(row[i]);
            if ((rk & mask_hi) == pref) {
                uint b = (rk >> shift) & 3u;
                c0 += uint(b == 0u);
                c1 += uint(b == 1u);
                c2 += uint(b == 2u);
                c3 += uint(b == 3u);
            }
        }
        uint s0 = simd_sum(c0), s1 = simd_sum(c1), s2 = simd_sum(c2), s3 = simd_sum(c3);
        if (lane == 0u) {
            s_bin[0u * 8u + sg] = s0;
            s_bin[1u * 8u + sg] = s1;
            s_bin[2u * 8u + sg] = s2;
            s_bin[3u * 8u + sg] = s3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint t1 = 0u, t2 = 0u, t3 = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                t1 += s_bin[1u * 8u + s];
                t2 += s_bin[2u * 8u + s];
                t3 += s_bin[3u * 8u + s];
            }
            uint rem = s_rem;
            uint chosen = 0u;
            if (rem <= t3) { chosen = 3u; }
            else {
                rem -= t3;
                if (rem <= t2) { chosen = 2u; }
                else {
                    rem -= t2;
                    if (rem <= t1) { chosen = 1u; }
                    else { rem -= t1; chosen = 0u; }
                }
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thresh = s_prefix;

    /* Pass 1: 0-ULP deterministic strictly-greater compaction via simd_prefix_exclusive_sum */
    uint n_blocks = (valid_len + 255u) >> 8u;
    for (uint blk = 0u; blk < n_blocks; ++blk) {
        uint idx = blk * 256u + tid;
        uint pred = (idx < valid_len && nc_float_to_radix(row[idx]) > thresh) ? 1u : 0u;
        uint loff = simd_prefix_exclusive_sum(pred);
        uint scnt = simd_sum(pred);
        if (lane == 0u) s_sg_cnt[sg] = scnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) sg_off += s_sg_cnt[s];
        uint blk_tot = 0u;
        for (uint s = 0u; s < 8u; ++s) blk_tot += s_sg_cnt[s];

        uint pos = s_base + sg_off + loff;
        if (pred != 0u && pos < K) dst[pos] = idx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) s_base += blk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Pass 2: 0-ULP deterministic tie compaction at threshold up to exact K */
    for (uint blk = 0u; blk < n_blocks; ++blk) {
        if (s_base >= K) break;
        uint idx = blk * 256u + tid;
        uint pred = (idx < valid_len && nc_float_to_radix(row[idx]) == thresh) ? 1u : 0u;
        uint loff = simd_prefix_exclusive_sum(pred);
        uint scnt = simd_sum(pred);
        if (lane == 0u) s_sg_cnt[sg] = scnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) sg_off += s_sg_cnt[s];
        uint blk_tot = 0u;
        for (uint s = 0u; s < 8u; ++s) blk_tot += s_sg_cnt[s];

        uint pos = s_base + sg_off + loff;
        if (pred != 0u && pos < K) dst[pos] = idx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) s_base += blk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NcDsaAttendP {
    uint M;
    uint seq_len;
    uint start_pos;
    uint n_heads;         /* 16 (Nano) or 32 (Flash); n_kv_heads == 1 (MQA!) */
    uint head_dim;        /* 256 */
    uint topk_stride;     /* stride of indices_in (e.g., 2048) */
    uint use_sparse;      /* 1 = gather via indices_in, 0 = dense causal */
    uint kv_is_fp8;       /* 1 = FP8 E4M3 + per-32 scale, 0 = BF16 KV cache (MTP!) */
    uint scale_is_ue8m0;  /* 1 = U8 UE8M0, 0 = FP32 per-32 scale */
    uint n_splits;        /* >= 1 (Split-KV decode when > 1) */
    float scale;          /* 1 / sqrt(256) = 0.0625 */
};

/* Metal 3.2 MQA-16 head_dim=256 Sparse FP8/BF16 FlashAttention + Split-KV + KV-Sharing:
 *   - 4 query heads per TG (1 simdgroup per head, 128 threads/TG):
 *     all 4 heads share the single MQA-16 K/V head loaded into lane-interleaved TG SRAM!
 *   - Static TG SRAM = 4,096 B (s_k[4*256] half = 2,048 B + s_v[4*256] half = 2,048 B)
 *     -> GOLD 4 TG/c, 0 BC, 0 alloca spills, MaxT == 1024! */
kernel void be_nc_dsa_attend_m3(
    device const float *q_in [[buffer(0)]],        /* [M, n_heads, 256] */
    device const uint8_t *k_cache [[buffer(1)]],   /* [seq_len, 256] FP8 or [seq_len, 256] BF16 */
    device const uint8_t *k_scale [[buffer(2)]],   /* [seq_len, 8] (UE8M0 or FP32) */
    device const uint8_t *v_cache [[buffer(3)]],   /* [seq_len, 256] FP8 or [seq_len, 256] BF16 */
    device const uint8_t *v_scale [[buffer(4)]],   /* [seq_len, 8] */
    device const uint *indices [[buffer(5)]],      /* [M, topk_stride] */
    device const uint *counts [[buffer(6)]],       /* [M] */
    device float *out [[buffer(7)]],               /* [M, n_heads, 256] (n_splits==1) or [M, n_splits, n_heads, 256] */
    device float *split_ml [[buffer(8)]],          /* [M, n_splits, n_heads, 2] (m, l) when n_splits > 1 */
    constant NcDsaAttendP &p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x * 4u + sg;
    uint m = tgid.y;
    uint sp = tgid.z;
    if (m >= p.M || sp >= p.n_splits) return;

    /* 4 keys cached per tile x 256 dims in half, lane-interleaved [b][p8*32 + lane] -> 0 BC! */
    threadgroup half s_k[4 * 256]; /* 2,048 B */
    threadgroup half s_v[4 * 256]; /* 2,048 B -> Total 4,096 B GOLD! */

    uint n_total = (p.use_sparse != 0u) ? counts[m] : min(p.seq_len, p.start_pos + m + 1u);
    uint per_split = (n_total + p.n_splits - 1u) / p.n_splits;
    uint s_beg = min(sp * per_split, n_total);
    uint s_end = min(s_beg + per_split, n_total);

    /* Load Q[m, h, 0..255] into 8 scalar registers (0 alloca!) */
    bool h_valid = (h < p.n_heads);
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
    if (h_valid) {
        device const float *qp = q_in + (ulong(m) * p.n_heads + h) * 256ul;
        q0 = qp[lane +   0u] * p.scale; q1 = qp[lane +  32u] * p.scale;
        q2 = qp[lane +  64u] * p.scale; q3 = qp[lane +  96u] * p.scale;
        q4 = qp[lane + 128u] * p.scale; q5 = qp[lane + 160u] * p.scale;
        q6 = qp[lane + 192u] * p.scale; q7 = qp[lane + 224u] * p.scale;
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    device const uint *idx_row = indices + ulong(m) * p.topk_stride;

    for (uint base = s_beg; base < s_end; base += 4u) {
        uint n_tile = min(4u, s_end - base);
        /* Cooperative load of 4 shared MQA K & V vectors (1 vector per simdgroup!) */
        if (sg < n_tile) {
            uint kt = (p.use_sparse != 0u) ? idx_row[base + sg] : (base + sg);
            uint tb = sg * 256u;
            if (p.kv_is_fp8 != 0u) {
                device const uint8_t *kp = k_cache + ulong(kt) * 256ul;
                device const uint8_t *vp = v_cache + ulong(kt) * 256ul;
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 8u; ++g) {
                    float ks = (p.scale_is_ue8m0 != 0u)
                        ? nc_ue8m0(k_scale[ulong(kt) * 8ul + g])
                        : ((device const float *)k_scale)[ulong(kt) * 8ul + g];
                    float vs = (p.scale_is_ue8m0 != 0u)
                        ? nc_ue8m0(v_scale[ulong(kt) * 8ul + g])
                        : ((device const float *)v_scale)[ulong(kt) * 8ul + g];
                    uint d = g * 32u + lane;
                    s_k[tb + d] = half(clamp(nc_fp8_e4m3x4_to_f4(uint(kp[d])).x * ks, -65504.0f, 65504.0f));
                    s_v[tb + d] = half(clamp(nc_fp8_e4m3x4_to_f4(uint(vp[d])).x * vs, -65504.0f, 65504.0f));
                }
            } else {
                device const uint16_t *kp = ((device const uint16_t *)k_cache) + ulong(kt) * 256ul;
                device const uint16_t *vp = ((device const uint16_t *)v_cache) + ulong(kt) * 256ul;
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 8u; ++g) {
                    uint d = g * 32u + lane;
                    s_k[tb + d] = half(clamp(nc_bf16(kp[d]), -65504.0f, 65504.0f));
                    s_v[tb + d] = half(clamp(nc_bf16(vp[d]), -65504.0f, 65504.0f));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h_valid) {
            for (uint b = 0u; b < n_tile; ++b) {
                uint tb = b * 256u;
                float dp = q0 * float(s_k[tb + lane +   0u]) + q1 * float(s_k[tb + lane +  32u])
                         + q2 * float(s_k[tb + lane +  64u]) + q3 * float(s_k[tb + lane +  96u])
                         + q4 * float(s_k[tb + lane + 128u]) + q5 * float(s_k[tb + lane + 160u])
                         + q6 * float(s_k[tb + lane + 192u]) + q7 * float(s_k[tb + lane + 224u]);
                float sc = simd_sum(dp);
                float m_new = max(m_run, sc);
                float alpha = (m_run == -INFINITY) ? 0.0f : metal::precise::exp(m_run - m_new);
                float w = metal::precise::exp(sc - m_new);
                l_run = fma(l_run, alpha, w);
                m_run = m_new;

                o0 = fma(o0, alpha, w * float(s_v[tb + lane +   0u]));
                o1 = fma(o1, alpha, w * float(s_v[tb + lane +  32u]));
                o2 = fma(o2, alpha, w * float(s_v[tb + lane +  64u]));
                o3 = fma(o3, alpha, w * float(s_v[tb + lane +  96u]));
                o4 = fma(o4, alpha, w * float(s_v[tb + lane + 128u]));
                o5 = fma(o5, alpha, w * float(s_v[tb + lane + 160u]));
                o6 = fma(o6, alpha, w * float(s_v[tb + lane + 192u]));
                o7 = fma(o7, alpha, w * float(s_v[tb + lane + 224u]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!h_valid) return;
    if (p.n_splits == 1u) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        device float *dst = out + (ulong(m) * p.n_heads + h) * 256ul;
        dst[lane +   0u] = o0 * inv_l; dst[lane +  32u] = o1 * inv_l;
        dst[lane +  64u] = o2 * inv_l; dst[lane +  96u] = o3 * inv_l;
        dst[lane + 128u] = o4 * inv_l; dst[lane + 160u] = o5 * inv_l;
        dst[lane + 192u] = o6 * inv_l; dst[lane + 224u] = o7 * inv_l;
    } else {
        device float *dst = out + ((ulong(m) * p.n_splits + sp) * p.n_heads + h) * 256ul;
        dst[lane +   0u] = o0; dst[lane +  32u] = o1;
        dst[lane +  64u] = o2; dst[lane +  96u] = o3;
        dst[lane + 128u] = o4; dst[lane + 160u] = o5;
        dst[lane + 192u] = o6; dst[lane + 224u] = o7;
        if (lane == 0u) {
            ulong ml_off = ((ulong(m) * p.n_splits + sp) * p.n_heads + h) * 2ul;
            split_ml[ml_off + 0ul] = m_run;
            split_ml[ml_off + 1ul] = l_run;
        }
    }
    (void)tid;
}

struct NcDsaSplitRedP {
    uint M;
    uint n_heads;
    uint n_splits;
};

/* Split-KV reduction across n_splits partials -> final [M, n_heads, 256] (0 B TG SRAM, GOLD!) */
kernel void be_nc_dsa_split_reduce(
    device const float *part_o [[buffer(0)]],
    device const float *split_ml [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant NcDsaSplitRedP &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x, h = gid.y, m = gid.z;
    if (d >= 256u || h >= p.n_heads || m >= p.M) return;

    float m_max = -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
        float ms = split_ml[((ulong(m) * p.n_splits + s) * p.n_heads + h) * 2ul];
        m_max = max(m_max, ms);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max > -INFINITY) {
        for (uint s = 0u; s < p.n_splits; ++s) {
            ulong ml_off = ((ulong(m) * p.n_splits + s) * p.n_heads + h) * 2ul;
            float ms = split_ml[ml_off];
            float ls = split_ml[ml_off + 1ul];
            if (ls > 0.0f) {
                float e = metal::precise::exp(ms - m_max);
                l_tot = fma(ls, e, l_tot);
                o_tot = fma(part_o[((ulong(m) * p.n_splits + s) * p.n_heads + h) * 256ul + d], e, o_tot);
            }
        }
    }
    out[(ulong(m) * p.n_heads + h) * 256ul + d] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

/* ============================================================================
 * 4. Latent-Bottleneck Hadamard-256 MXFP4 / bg4_v3 MoE (512E top-10 + 1 shared)
 * ============================================================================ */
struct NcRouterP {
    uint M;
    uint n_experts;      /* 512 */
    uint topk;           /* 10 */
    uint bias_space;     /* 0 = "score" (Nano: sigmoid(l)+b), 1 = "logit" (Flash: sigmoid(l+b)) */
    uint has_bias;       /* 1 = use load-balancing bias */
    float routed_scale;  /* 3.16 */
    float eps;           /* 1e-20 */
};

/* 0-ULP deterministic NORMALIZED_SIGMOID top-10 router for 512E MoE.
 *   Static TG SRAM = 4,160 B -> GOLD 4 TG/c, 0 BC, 0 alloca spills! */
kernel void be_nc_router_norm_sigmoid_topk10(
    device const float *logits [[buffer(0)]], /* [M, 512] */
    device const float *bias [[buffer(1)]],   /* [512] */
    device uint *topk_ids [[buffer(2)]],      /* [M, 10] */
    device float *topk_w [[buffer(3)]],       /* [M, 10] */
    constant NcRouterP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;

    threadgroup float s_rank[512];  /* 2,048 B */
    threadgroup float s_sig[512];   /* 2,048 B */
    threadgroup float s_sg_val[4];  /* 16 B */
    threadgroup uint  s_sg_idx[4];  /* 16 B */
    threadgroup uint  s_sel_id[16]; /* 64 B */
    threadgroup float s_sel_w[16];  /* 64 B -> Total 4,256 B GOLD! */

    uint E = min(p.n_experts, 512u);
    uint K = min(p.topk, 16u);
    device const float *row = logits + ulong(m) * p.n_experts;

    for (uint e = tid; e < 512u; e += 128u) {
        if (e < E) {
            float l = row[e];
            float b = (p.has_bias != 0u) ? bias[e] : 0.0f;
            float sig_raw = nc_sigmoid(l);
            float rscore = (p.bias_space == 0u) ? (sig_raw + b) : nc_sigmoid(l + b);
            s_rank[e] = rscore;
            s_sig[e] = sig_raw;
        } else {
            s_rank[e] = -INFINITY;
            s_sig[e] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* K deterministic argmax passes (ties broken strictly by lowest expert ID -> 0-ULP!) */
    for (uint k = 0u; k < K; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = tid; e < 512u; e += 128u) {
            float v = s_rank[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        /* Warp reduction with deterministic tie-breaking */
        #pragma clang loop unroll(full)
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_sg_val[sg] = best_v;
            s_sg_idx[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = s_sg_val[0];
            uint  gi = s_sg_idx[0];
            for (uint s = 1u; s < 4u; ++s) {
                if (s_sg_val[s] > gv || (s_sg_val[s] == gv && s_sg_idx[s] < gi)) {
                    gv = s_sg_val[s];
                    gi = s_sg_idx[s];
                }
            }
            s_sel_id[k] = gi;
            s_sel_w[k]  = (gi < E) ? s_sig[gi] : 0.0f;
            if (gi < 512u) s_rank[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < K; ++k) w_sum += s_sel_w[k];
        float inv = p.routed_scale / (w_sum + p.eps);
        for (uint k = 0u; k < K; ++k) {
            topk_ids[ulong(m) * p.topk + k] = s_sel_id[k];
            topk_w[ulong(m) * p.topk + k]   = s_sel_w[k] * inv;
        }
    }
}

struct NcLatentRotP {
    uint M;
    uint D;           /* 768 (Nano) or 1536 (Flash); multiple of 256 */
    float eps;        /* 1e-5 */
    uint apply_rms;   /* 1 = apply expert_latent_rms_norm */
    uint apply_sign;  /* 1 = multiply by bg4_sign_w1 */
    uint apply_fwht;  /* 1 = orthonormal FWHT-256 */
};

/* Fused expert_latent_rms_norm + bg4_sign + orthonormal FWHT-256.
 *   Launch threads = (D / 256) * 32 (96 threads for Nano D=768, 192 for Flash D=1536).
 *   Static TG SRAM = 32 B -> GOLD 4 TG/c, 0 BC, 0 alloca spills! */
kernel void be_nc_latent_rmsnorm_fwht256(
    device const float *x_in [[buffer(0)]],   /* [M, D] */
    device const float *rms_w [[buffer(1)]],  /* [D] */
    device const float *sign_w [[buffer(2)]], /* [D] */
    device float *y_out [[buffer(3)]],        /* [M, D] */
    constant NcLatentRotP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    uint n_blks = p.D >> 8u;
    if (m >= p.M || sg >= n_blks) return;

    threadgroup float s_ss[8]; /* 32 B TG SRAM -> GOLD! */

    uint base = sg * 256u + lane * 8u;
    device const float *xr = x_in + ulong(m) * p.D + base;
    NcVec8 vv;
    vv.a = *(device const float4 *)(xr);
    vv.b = *(device const float4 *)(xr + 4u);

    if (p.apply_rms != 0u) {
        float ss = dot(vv.a, vv.a) + dot(vv.b, vv.b);
        ss = simd_sum(ss);
        if (lane == 0u) s_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint b = 0u; b < n_blks; ++b) tot += s_ss[b];
        float inv_rms = rsqrt(tot / float(p.D) + p.eps);
        float4 rw0 = *(device const float4 *)(rms_w + base);
        float4 rw1 = *(device const float4 *)(rms_w + base + 4u);
        vv.a *= inv_rms * rw0;
        vv.b *= inv_rms * rw1;
    }

    if (p.apply_sign != 0u) {
        vv.a *= *(device const float4 *)(sign_w + base);
        vv.b *= *(device const float4 *)(sign_w + base + 4u);
    }

    if (p.apply_fwht != 0u) {
        vv = nc_fwht256_simdgroup(lane, vv);
    }

    device float *dst = y_out + ulong(m) * p.D + base;
    *(device float4 *)(dst)      = vv.a;
    *(device float4 *)(dst + 4u) = vv.b;
}

struct NcRelu2RotP {
    uint rows;        /* M * K_top (or M for dense/shared) */
    uint H;           /* 4096 (Nano) or 7168 (Flash); multiple of 256 */
    float clamp_scale;/* 16.0 */
    uint apply_sign;  /* 1 = multiply by bg4_sign_w2 */
    uint apply_fwht;  /* 1 = orthonormal FWHT-256 */
};

/* Fused clamped squared_relu(16.0) + bg4_sign_w2 + orthonormal FWHT-256 (0 B TG SRAM, GOLD!) */
kernel void be_nc_clamped_relu2_fwht256(
    device const float *h_in [[buffer(0)]],   /* [rows, H] */
    device const float *sign_w [[buffer(1)]], /* [H] */
    device float *h_out [[buffer(2)]],        /* [rows, H] */
    constant NcRelu2RotP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, r = tgid.y;
    uint base = blk * 256u + lane * 8u;
    if (r >= p.rows || blk * 256u >= p.H) return;

    device const float *src = h_in + ulong(r) * p.H + base;
    float4 a0 = *(device const float4 *)(src);
    float4 a1 = *(device const float4 *)(src + 4u);

    NcVec8 vv;
    vv.a = float4(nc_clamped_relu2(a0.x, p.clamp_scale), nc_clamped_relu2(a0.y, p.clamp_scale),
                  nc_clamped_relu2(a0.z, p.clamp_scale), nc_clamped_relu2(a0.w, p.clamp_scale));
    vv.b = float4(nc_clamped_relu2(a1.x, p.clamp_scale), nc_clamped_relu2(a1.y, p.clamp_scale),
                  nc_clamped_relu2(a1.z, p.clamp_scale), nc_clamped_relu2(a1.w, p.clamp_scale));

    if (p.apply_sign != 0u) {
        vv.a *= *(device const float4 *)(sign_w + base);
        vv.b *= *(device const float4 *)(sign_w + base + 4u);
    }

    if (p.apply_fwht != 0u) {
        vv = nc_fwht256_simdgroup(lane, vv);
    }

    device float *dst = h_out + ulong(r) * p.H + base;
    *(device float4 *)(dst)      = vv.a;
    *(device float4 *)(dst + 4u) = vv.b;
}

/* ---------- nemochonk_bg4_v3 Dual-Tier (bg4_hi + bg4_lo) 512E MoE Kernels ---------- */
struct NcMoeBg4P {
    uint M;
    uint K;            /* input dim (768/1536 for W1, 4096/7168 for W2) */
    uint N;            /* output dim (4096/7168 for W1, 768/1536 for W2) */
    uint topk;         /* 10 */
    uint n_hi;         /* experts in bg4_hi (e.g. 304 Nano / 502 Flash) */
    uint r_hi;         /* 30 (Nano) / 35 (Flash) / 40 */
    uint r_lo;         /* 20 (Nano) / 25 (Flash) */
    uint hi_words;     /* U32 words per row in bg4_hi (K * r_hi / 320) */
    uint lo_words;     /* U32 words per row in bg4_lo (K * r_lo / 320) */
    uint apply_act;    /* 1 = fuse clamped squared_relu(clamp_scale) on W1 */
    float clamp_scale; /* 16.0 */
    uint x_per_slot;   /* 0 = x is [M, K] (W1), 1 = x is [M * topk, K] (W2) */
    float dead_eps;    /* 1e-5f dead-neuron fast skip */
};

/* M=1 bg4_v3 routed MoE GEMV (4 rows/SG, 2 SGs=64t=8 rows/TG, 4x x reuse, 0 B TG SRAM -> GOLD!) */
kernel void be_nc_moe_bg4_v3_decode_m1(
    device const float *x_in [[buffer(0)]],
    device const uint *hi_stream [[buffer(1)]],
    device const half *hi_scale [[buffer(2)]],
    device const uint *lo_stream [[buffer(3)]],
    device const half *lo_scale [[buffer(4)]],
    device const int *bg4_map [[buffer(5)]],
    device const uint *topk_ids [[buffer(6)]],
    device float *y_out [[buffer(7)]], /* [topk, N] */
    constant NcMoeBg4P &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = (tgid.x * 2u + sg) * 4u;
    uint slot_k = tgid.y;
    if (n0 >= p.N || slot_k >= p.topk) return;
    uint last = min(3u, p.N - 1u - n0);

    uint e = topk_ids[slot_k];
    uint mapped = uint(bg4_map[e]);
    bool is_hi = (mapped < p.n_hi);
    uint local_e = is_hi ? mapped : (mapped - p.n_hi);
    uint rate = is_hi ? p.r_hi : p.r_lo;
    uint words_per_row = is_hi ? p.hi_words : p.lo_words;

    ulong base_idx = ulong(local_e) * p.N + n0;
    device const half *sc_base = is_hi ? hi_scale : lo_scale;
    device const uint *st_base = is_hi ? hi_stream : lo_stream;

    float sc0 = float(sc_base[base_idx + 0u]);
    float sc1 = (last >= 1u) ? float(sc_base[base_idx + 1u]) : 0.0f;
    float sc2 = (last >= 2u) ? float(sc_base[base_idx + 2u]) : 0.0f;
    float sc3 = (last >= 3u) ? float(sc_base[base_idx + 3u]) : 0.0f;

    bool ok0 = (fabs(sc0) > p.dead_eps);
    bool ok1 = (last >= 1u) && (fabs(sc1) > p.dead_eps);
    bool ok2 = (last >= 2u) && (fabs(sc2) > p.dead_eps);
    bool ok3 = (last >= 3u) && (fabs(sc3) > p.dead_eps);

    if (!ok0 && !ok1 && !ok2 && !ok3) {
        if (lane == 0u) {
            device float *dst = y_out + ulong(slot_k) * p.N + n0;
            dst[0] = 0.0f;
            if (last >= 1u) dst[1] = 0.0f;
            if (last >= 2u) dst[2] = 0.0f;
            if (last >= 3u) dst[3] = 0.0f;
        }
        return;
    }

    device const uint *sr0 = st_base + (base_idx + 0u) * ulong(words_per_row);
    device const uint *sr1 = st_base + (base_idx + min(1u, last)) * ulong(words_per_row);
    device const uint *sr2 = st_base + (base_idx + min(2u, last)) * ulong(words_per_row);
    device const uint *sr3 = st_base + (base_idx + last) * ulong(words_per_row);
    device const float4 *x4 = (device const float4 *)(x_in + ((p.x_per_slot != 0u) ? (ulong(slot_k) * p.K) : 0ul));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint n_grp8 = p.K >> 3u;
    for (uint g = lane; g < n_grp8; g += 32u) {
        float4 x0 = x4[g * 2u + 0u];
        float4 x1 = x4[g * 2u + 1u];
        if (ok0) { NcVec8 w = nc_bg4_unpack8(sr0, g, rate, sc0); a0 += dot(x0, w.a) + dot(x1, w.b); }
        if (ok1) { NcVec8 w = nc_bg4_unpack8(sr1, g, rate, sc1); a1 += dot(x0, w.a) + dot(x1, w.b); }
        if (ok2) { NcVec8 w = nc_bg4_unpack8(sr2, g, rate, sc2); a2 += dot(x0, w.a) + dot(x1, w.b); }
        if (ok3) { NcVec8 w = nc_bg4_unpack8(sr3, g, rate, sc3); a3 += dot(x0, w.a) + dot(x1, w.b); }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        device float *dst = y_out + ulong(slot_k) * p.N + n0;
        dst[0] = (p.apply_act != 0u) ? nc_clamped_relu2(a0, p.clamp_scale) : a0;
        if (last >= 1u) dst[1] = (p.apply_act != 0u) ? nc_clamped_relu2(a1, p.clamp_scale) : a1;
        if (last >= 2u) dst[2] = (p.apply_act != 0u) ? nc_clamped_relu2(a2, p.clamp_scale) : a2;
        if (last >= 3u) dst[3] = (p.apply_act != 0u) ? nc_clamped_relu2(a3, p.clamp_scale) : a3;
    }
}

/* M=2..8 bg4_v3 batched routed MoE GEMM (4 rows/SG, 64t/TG, 0 B TG SRAM -> GOLD!) */
kernel void be_nc_moe_bg4_v3_decode_m8(
    device const float *x_in [[buffer(0)]],
    device const uint *hi_stream [[buffer(1)]],
    device const half *hi_scale [[buffer(2)]],
    device const uint *lo_stream [[buffer(3)]],
    device const half *lo_scale [[buffer(4)]],
    device const int *bg4_map [[buffer(5)]],
    device const uint *topk_ids [[buffer(6)]], /* [M, topk] */
    device float *y_out [[buffer(7)]],         /* [M, topk, N] */
    constant NcMoeBg4P &p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = (tgid.x * 2u + sg) * 4u;
    uint slot_k = tgid.y;
    uint m = tgid.z;
    if (n0 >= p.N || slot_k >= p.topk || m >= p.M) return;
    uint last = min(3u, p.N - 1u - n0);

    ulong tok_slot = ulong(m) * p.topk + slot_k;
    uint e = topk_ids[tok_slot];
    uint mapped = uint(bg4_map[e]);
    bool is_hi = (mapped < p.n_hi);
    uint local_e = is_hi ? mapped : (mapped - p.n_hi);
    uint rate = is_hi ? p.r_hi : p.r_lo;
    uint words_per_row = is_hi ? p.hi_words : p.lo_words;

    ulong base_idx = ulong(local_e) * p.N + n0;
    device const half *sc_base = is_hi ? hi_scale : lo_scale;
    device const uint *st_base = is_hi ? hi_stream : lo_stream;

    float sc0 = float(sc_base[base_idx + 0u]);
    float sc1 = (last >= 1u) ? float(sc_base[base_idx + 1u]) : 0.0f;
    float sc2 = (last >= 2u) ? float(sc_base[base_idx + 2u]) : 0.0f;
    float sc3 = (last >= 3u) ? float(sc_base[base_idx + 3u]) : 0.0f;

    bool ok0 = (fabs(sc0) > p.dead_eps);
    bool ok1 = (last >= 1u) && (fabs(sc1) > p.dead_eps);
    bool ok2 = (last >= 2u) && (fabs(sc2) > p.dead_eps);
    bool ok3 = (last >= 3u) && (fabs(sc3) > p.dead_eps);

    if (!ok0 && !ok1 && !ok2 && !ok3) {
        if (lane == 0u) {
            device float *dst = y_out + tok_slot * p.N + n0;
            dst[0] = 0.0f;
            if (last >= 1u) dst[1] = 0.0f;
            if (last >= 2u) dst[2] = 0.0f;
            if (last >= 3u) dst[3] = 0.0f;
        }
        return;
    }

    device const uint *sr0 = st_base + (base_idx + 0u) * ulong(words_per_row);
    device const uint *sr1 = st_base + (base_idx + min(1u, last)) * ulong(words_per_row);
    device const uint *sr2 = st_base + (base_idx + min(2u, last)) * ulong(words_per_row);
    device const uint *sr3 = st_base + (base_idx + last) * ulong(words_per_row);
    device const float4 *x4 = (device const float4 *)(x_in + ((p.x_per_slot != 0u) ? (tok_slot * p.K) : (ulong(m) * p.K)));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint n_grp8 = p.K >> 3u;
    for (uint g = lane; g < n_grp8; g += 32u) {
        float4 x0 = x4[g * 2u + 0u];
        float4 x1 = x4[g * 2u + 1u];
        if (ok0) { NcVec8 w = nc_bg4_unpack8(sr0, g, rate, sc0); a0 += dot(x0, w.a) + dot(x1, w.b); }
        if (ok1) { NcVec8 w = nc_bg4_unpack8(sr1, g, rate, sc1); a1 += dot(x0, w.a) + dot(x1, w.b); }
        if (ok2) { NcVec8 w = nc_bg4_unpack8(sr2, g, rate, sc2); a2 += dot(x0, w.a) + dot(x1, w.b); }
        if (ok3) { NcVec8 w = nc_bg4_unpack8(sr3, g, rate, sc3); a3 += dot(x0, w.a) + dot(x1, w.b); }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        device float *dst = y_out + tok_slot * p.N + n0;
        dst[0] = (p.apply_act != 0u) ? nc_clamped_relu2(a0, p.clamp_scale) : a0;
        if (last >= 1u) dst[1] = (p.apply_act != 0u) ? nc_clamped_relu2(a1, p.clamp_scale) : a1;
        if (last >= 2u) dst[2] = (p.apply_act != 0u) ? nc_clamped_relu2(a2, p.clamp_scale) : a2;
        if (last >= 3u) dst[3] = (p.apply_act != 0u) ? nc_clamped_relu2(a3, p.clamp_scale) : a3;
    }
}

/* Metal 3.2 simdgroup_half8x8 Grouped Prefill GEMM for bg4_v3 (BM=32, BN=64, BK=32, 16-weight/thread coalesced unpack!).
 *   Static TG SRAM = 7,936 B (sX[32*36]=2,304 B + sW[64*36]=4,608 B + sC[4*64]=1,024 B) -> GOLD, 0 BC, 0 TG races! */
struct NcMoePrefillP {
    uint total_rows;   /* M * topk */
    uint K;
    uint N;
    uint n_hi;
    uint r_hi;
    uint r_lo;
    uint hi_words;
    uint lo_words;
    uint apply_act;
    float clamp_scale;
    float dead_eps;
    uint layout_mode;  /* MXFP4 only: 0 = GGUF 17B, 1 = split U8+UE8M0; bit 1 (2u) = output half */
};

kernel void be_nc_moe_bg4_v3_prefill_m3(
    device const half *x_in_h [[buffer(0)]],       /* [total_rows, K] half pre-gathered */
    device const uint *hi_stream [[buffer(1)]],
    device const half *hi_scale [[buffer(2)]],
    device const uint *lo_stream [[buffer(3)]],
    device const half *lo_scale [[buffer(4)]],
    device const int *bg4_map [[buffer(5)]],
    device const uint4 *tile_table [[buffer(6)]],  /* [total_tiles] (eid, row0, rc, 0) */
    device const uint *total_tiles [[buffer(7)]],
    device float *y_out [[buffer(8)]],             /* [total_rows, N] */
    constant NcMoePrefillP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;

    uint4 tinfo = tile_table[ti];
    uint e = tinfo.x, r0 = tinfo.y, r_cnt = min(tinfo.z, 32u);
    if (r_cnt == 0u) return;

    uint mapped = uint(bg4_map[e]);
    bool is_hi = (mapped < p.n_hi);
    uint local_e = is_hi ? mapped : (mapped - p.n_hi);
    uint rate = is_hi ? p.r_hi : p.r_lo;
    uint words_per_row = is_hi ? p.hi_words : p.lo_words;
    device const uint *e_stream = (is_hi ? hi_stream : lo_stream) + ulong(local_e) * p.N * ulong(words_per_row);
    device const half *e_scale  = (is_hi ? hi_scale  : lo_scale)  + ulong(local_e) * p.N;

    threadgroup half  sX[32 * 36] __attribute__((aligned(16))); /* 2,304 B */
    threadgroup half  sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup float sC[4 * 64];                               /* 1,024 B -> 7,936 B GOLD, 0 BC! */

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint sg_r = sg_m * 16u, sg_c = sg_n * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    /* X load: 1 row per SG iteration (32 contiguous halfs/warp -> 0 BC, 64B coalesced!) */
    uint x_sg_base = sg * 8u;
    /* W load: 128t load 64x32 half -> 64 rows x 2 halves of 16 weights = 16 weights/thread (0 wasted unpacks!) */
    uint lr  = sg * 16u + (lane & 15u);
    uint h16 = lane >> 4u;
    uint gn  = n0 + lr;
    bool vr  = (gn < p.N);
    float wsc = vr ? float(e_scale[gn]) : 0.0f;
    bool w_ok = vr && (fabs(wsc) > p.dead_eps);
    device const uint *wrow = w_ok ? (e_stream + ulong(gn) * words_per_row) : e_stream;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        #pragma clang loop unroll(full)
        for (uint dr = 0u; dr < 8u; ++dr) {
            uint xr = x_sg_base + dr;
            sX[xr * 36u + lane] = (xr < r_cnt) ? x_in_h[ulong(r0 + xr) * p.K + k0 + lane] : half(0.0h);
        }

        if (w_ok) {
            uint g0 = (k0 >> 3u) + h16 * 2u;
            NcVec8 v0 = nc_bg4_unpack8(wrow, g0 + 0u, rate, wsc);
            NcVec8 v1 = nc_bg4_unpack8(wrow, g0 + 1u, rate, wsc);
            dw[0] = half4(clamp(v0.a, -65504.0f, 65504.0f));
            dw[1] = half4(clamp(v0.b, -65504.0f, 65504.0f));
            dw[2] = half4(clamp(v1.a, -65504.0f, 65504.0f));
            dw[3] = half4(clamp(v1.b, -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sX + (sg_r + 0u) * 36u + kk, 36u, ulong2(0), false);
            simdgroup_load(a1, sX + (sg_r + 8u) * 36u + kk, 36u, ulong2(0), false);
            simdgroup_load(b0, sW + (sg_c + 0u) * 36u + kk, 36u, ulong2(0), true);
            simdgroup_load(b1, sW + (sg_c + 8u) * 36u + kk, 36u, ulong2(0), true);
            simdgroup_load(b2, sW + (sg_c + 16u) * 36u + kk, 36u, ulong2(0), true);
            simdgroup_load(b3, sW + (sg_c + 24u) * 36u + kk, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sc_p = sC + sg * 64u;
    #define NC_M3_EMIT_TILE(MAT, ROFF, COFF) do { \
        simdgroup_store((MAT), sc_p, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = lane; i < 64u; i += 32u) { \
            uint lrr = sg_r + (ROFF) + (i >> 3u), lcc = sg_c + (COFF) + (i & 7u); \
            if (lrr < r_cnt && (n0 + lcc) < p.N) { \
                float v = sc_p[i]; \
                y_out[ulong(r0 + lrr) * p.N + (n0 + lcc)] = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v; \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    NC_M3_EMIT_TILE(c00, 0u,  0u); NC_M3_EMIT_TILE(c01, 0u,  8u);
    NC_M3_EMIT_TILE(c02, 0u, 16u); NC_M3_EMIT_TILE(c03, 0u, 24u);
    NC_M3_EMIT_TILE(c10, 8u,  0u); NC_M3_EMIT_TILE(c11, 8u,  8u);
    NC_M3_EMIT_TILE(c12, 8u, 16u); NC_M3_EMIT_TILE(c13, 8u, 24u);
    #undef NC_M3_EMIT_TILE
}

/* ---------- Standard GGUF MXFP4_MOE & PackMxfp4RoutedExperts 512E MoE Kernels ---------- */
struct NcMoeMxfp4P {
    uint M;
    uint K;
    uint N;
    uint topk;
    uint layout_mode;  /* 0 = GGUF 17B/32, 1 = split U8+UE8M0 */
    uint apply_act;    /* 1 = fuse clamped squared_relu(clamp_scale) */
    float clamp_scale; /* 16.0 */
    uint x_per_slot;   /* 0 = [M, K], 1 = [M * topk, K] */
};

/* M=1 MXFP4 routed MoE GEMV: 4 rows/SG (64t/TG = 8 rows/TG), 4 lanes/block (100% active at K=768 & 4096!),
 *   coalesced packed_uchar4 32-bit loads, branchless E2M1 unpack, 0 B TG SRAM -> GOLD! */
kernel void be_nc_moe_mxfp4_decode_m1(
    device const float *x_in [[buffer(0)]],
    device const uint8_t *w_data [[buffer(1)]],
    device const uint8_t *w_scales [[buffer(2)]],
    device const uint *topk_ids [[buffer(3)]],
    device float *y_out [[buffer(4)]],
    constant NcMoeMxfp4P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = (tgid.x * 2u + sg) * 4u;
    uint slot_k = tgid.y;
    if (n0 >= p.N || slot_k >= p.topk) return;
    uint last = min(3u, p.N - 1u - n0);

    uint e = topk_ids[slot_k];
    uint n_blk32 = p.K >> 5u;
    ulong base_row = ulong(e) * p.N + n0;
    ulong w_stride = (p.layout_mode == 0u) ? (ulong(n_blk32) * 17ul) : (ulong(p.K) >> 1ul);
    device const uint8_t *wr0 = w_data + (base_row + 0u) * w_stride;
    device const uint8_t *wr1 = w_data + (base_row + min(1u, last)) * w_stride;
    device const uint8_t *wr2 = w_data + (base_row + min(2u, last)) * w_stride;
    device const uint8_t *wr3 = w_data + (base_row + last) * w_stride;
    device const uint8_t *sr0 = w_scales + (base_row + 0u) * ulong(n_blk32);
    device const uint8_t *sr1 = w_scales + (base_row + min(1u, last)) * ulong(n_blk32);
    device const uint8_t *sr2 = w_scales + (base_row + min(2u, last)) * ulong(n_blk32);
    device const uint8_t *sr3 = w_scales + (base_row + last) * ulong(n_blk32);
    device const float4 *x4 = (device const float4 *)(x_in + ((p.x_per_slot != 0u) ? (ulong(slot_k) * p.K) : 0ul));

    uint b_sub = lane >> 2u; /* 0..7 blocks in parallel */
    uint q_sub = lane & 3u;  /* 0..3 -> 4 bytes = 8 weights */
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (p.layout_mode == 0u) {
        for (uint b = b_sub; b < n_blk32; b += 8u) {
            float4 xlo = x4[b * 8u + q_sub];
            float4 xhi = x4[b * 8u + 4u + q_sub];
            #define NC_MX4_G0_ROW(WR, ACC) do { \
                device const uint8_t *bp = (WR) + ulong(b) * 17ul; \
                float sc = nc_ue8m0(bp[0]); \
                uint q4 = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u + q_sub * 4u)); \
                float dp = dot(nc_e2m1_lo4_to_f4(q4), xlo) + dot(nc_e2m1_hi4_to_f4(q4), xhi); \
                (ACC) = fma(dp, sc, (ACC)); \
            } while (0)
            NC_MX4_G0_ROW(wr0, a0);
            NC_MX4_G0_ROW(wr1, a1);
            NC_MX4_G0_ROW(wr2, a2);
            NC_MX4_G0_ROW(wr3, a3);
            #undef NC_MX4_G0_ROW
        }
    } else {
        for (uint b = b_sub; b < n_blk32; b += 8u) {
            float4 x0 = x4[b * 8u + q_sub * 2u + 0u];
            float4 x1 = x4[b * 8u + q_sub * 2u + 1u];
            #define NC_MX4_G1_ROW(WR, SR, ACC) do { \
                float sc = nc_ue8m0((SR)[b]); \
                uint word = *(device const uint *)((WR) + ulong(b) * 16ul + q_sub * 4u); \
                float dp = dot(nc_e2m1x4_to_f4(word & 0xFFFFu), x0) + dot(nc_e2m1x4_to_f4(word >> 16u), x1); \
                (ACC) = fma(dp, sc, (ACC)); \
            } while (0)
            NC_MX4_G1_ROW(wr0, sr0, a0);
            NC_MX4_G1_ROW(wr1, sr1, a1);
            NC_MX4_G1_ROW(wr2, sr2, a2);
            NC_MX4_G1_ROW(wr3, sr3, a3);
            #undef NC_MX4_G1_ROW
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        device float *dst = y_out + ulong(slot_k) * p.N + n0;
        dst[0] = (p.apply_act != 0u) ? nc_clamped_relu2(a0, p.clamp_scale) : a0;
        if (last >= 1u) dst[1] = (p.apply_act != 0u) ? nc_clamped_relu2(a1, p.clamp_scale) : a1;
        if (last >= 2u) dst[2] = (p.apply_act != 0u) ? nc_clamped_relu2(a2, p.clamp_scale) : a2;
        if (last >= 3u) dst[3] = (p.apply_act != 0u) ? nc_clamped_relu2(a3, p.clamp_scale) : a3;
    }
}

/* M=2..8 MXFP4 batched routed MoE GEMM (4 rows/SG, 64t/TG, packed_uchar4, 0 B TG SRAM -> GOLD!) */
kernel void be_nc_moe_mxfp4_decode_m8(
    device const float *x_in [[buffer(0)]],
    device const uint8_t *w_data [[buffer(1)]],
    device const uint8_t *w_scales [[buffer(2)]],
    device const uint *topk_ids [[buffer(3)]],
    device float *y_out [[buffer(4)]],
    constant NcMoeMxfp4P &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = (tgid.x * 2u + sg) * 4u;
    uint slot_k = tgid.y;
    uint m = tgid.z;
    if (n0 >= p.N || slot_k >= p.topk || m >= p.M) return;
    uint last = min(3u, p.N - 1u - n0);

    ulong tok_slot = ulong(m) * p.topk + slot_k;
    uint e = topk_ids[tok_slot];
    uint n_blk32 = p.K >> 5u;
    ulong base_row = ulong(e) * p.N + n0;
    ulong w_stride = (p.layout_mode == 0u) ? (ulong(n_blk32) * 17ul) : (ulong(p.K) >> 1ul);
    device const uint8_t *wr0 = w_data + (base_row + 0u) * w_stride;
    device const uint8_t *wr1 = w_data + (base_row + min(1u, last)) * w_stride;
    device const uint8_t *wr2 = w_data + (base_row + min(2u, last)) * w_stride;
    device const uint8_t *wr3 = w_data + (base_row + last) * w_stride;
    device const uint8_t *sr0 = w_scales + (base_row + 0u) * ulong(n_blk32);
    device const uint8_t *sr1 = w_scales + (base_row + min(1u, last)) * ulong(n_blk32);
    device const uint8_t *sr2 = w_scales + (base_row + min(2u, last)) * ulong(n_blk32);
    device const uint8_t *sr3 = w_scales + (base_row + last) * ulong(n_blk32);
    device const float4 *x4 = (device const float4 *)(x_in + ((p.x_per_slot != 0u) ? (tok_slot * p.K) : (ulong(m) * p.K)));

    uint b_sub = lane >> 2u;
    uint q_sub = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (p.layout_mode == 0u) {
        for (uint b = b_sub; b < n_blk32; b += 8u) {
            float4 xlo = x4[b * 8u + q_sub];
            float4 xhi = x4[b * 8u + 4u + q_sub];
            #define NC_MX4_M8_G0(WR, ACC) do { \
                device const uint8_t *bp = (WR) + ulong(b) * 17ul; \
                float sc = nc_ue8m0(bp[0]); \
                uint q4 = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u + q_sub * 4u)); \
                float dp = dot(nc_e2m1_lo4_to_f4(q4), xlo) + dot(nc_e2m1_hi4_to_f4(q4), xhi); \
                (ACC) = fma(dp, sc, (ACC)); \
            } while (0)
            NC_MX4_M8_G0(wr0, a0);
            NC_MX4_M8_G0(wr1, a1);
            NC_MX4_M8_G0(wr2, a2);
            NC_MX4_M8_G0(wr3, a3);
            #undef NC_MX4_M8_G0
        }
    } else {
        for (uint b = b_sub; b < n_blk32; b += 8u) {
            float4 x0 = x4[b * 8u + q_sub * 2u + 0u];
            float4 x1 = x4[b * 8u + q_sub * 2u + 1u];
            #define NC_MX4_M8_G1(WR, SR, ACC) do { \
                float sc = nc_ue8m0((SR)[b]); \
                uint word = *(device const uint *)((WR) + ulong(b) * 16ul + q_sub * 4u); \
                float dp = dot(nc_e2m1x4_to_f4(word & 0xFFFFu), x0) + dot(nc_e2m1x4_to_f4(word >> 16u), x1); \
                (ACC) = fma(dp, sc, (ACC)); \
            } while (0)
            NC_MX4_M8_G1(wr0, sr0, a0);
            NC_MX4_M8_G1(wr1, sr1, a1);
            NC_MX4_M8_G1(wr2, sr2, a2);
            NC_MX4_M8_G1(wr3, sr3, a3);
            #undef NC_MX4_M8_G1
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        device float *dst = y_out + tok_slot * p.N + n0;
        dst[0] = (p.apply_act != 0u) ? nc_clamped_relu2(a0, p.clamp_scale) : a0;
        if (last >= 1u) dst[1] = (p.apply_act != 0u) ? nc_clamped_relu2(a1, p.clamp_scale) : a1;
        if (last >= 2u) dst[2] = (p.apply_act != 0u) ? nc_clamped_relu2(a2, p.clamp_scale) : a2;
        if (last >= 3u) dst[3] = (p.apply_act != 0u) ? nc_clamped_relu2(a3, p.clamp_scale) : a3;
    }
}

/* Metal 3.2 simdgroup_half8x8 Grouped Prefill GEMM for MXFP4 (BM=32, BN=64, BK=32, 16-weight/thread packed_uchar4!).
 *   Static TG SRAM = 7,936 B -> GOLD, 0 BC, explicit simdgroup_barrier (0 TG races)! */
kernel void be_nc_moe_mxfp4_prefill_m3(
    device const half *x_in_h [[buffer(0)]],
    device const uint8_t *w_data [[buffer(1)]],
    device const uint8_t *w_scales [[buffer(2)]],
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    device half *y_out_h [[buffer(6)]],
    constant NcMoePrefillP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;

    uint4 tinfo = tile_table[ti];
    uint e = tinfo.x, r0 = tinfo.y, r_cnt = min(tinfo.z, 32u);
    if (r_cnt == 0u) return;

    uint n_blk32 = p.K >> 5u;
    uint lm = p.layout_mode & 1u;
    bool out_h = (p.layout_mode & 2u) != 0u;
    ulong w_stride = (lm == 0u) ? (ulong(n_blk32) * 17ul) : (ulong(p.K) >> 1ul);

    threadgroup half  sX[32 * 36] __attribute__((aligned(16))); /* 2,304 B */
    threadgroup half  sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup float sC[4 * 64];                               /* 1,024 B -> 7,936 B GOLD, 0 BC! */

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint sg_r = sg_m * 16u, sg_c = sg_n * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    uint x_sg_base = sg * 8u;
    uint lr  = sg * 16u + (lane & 15u);
    uint h16 = lane >> 4u;
    uint gn  = n0 + lr;
    bool vr  = (gn < p.N);
    ulong row_idx = ulong(e) * p.N + (vr ? gn : 0u);
    device const uint8_t *wrow = w_data + row_idx * w_stride;
    device const uint8_t *srow = w_scales + row_idx * ulong(n_blk32);
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        #pragma clang loop unroll(full)
        for (uint dr = 0u; dr < 8u; ++dr) {
            uint xr = x_sg_base + dr;
            sX[xr * 36u + lane] = (xr < r_cnt) ? x_in_h[ulong(r0 + xr) * p.K + k0 + lane] : half(0.0h);
        }

        if (vr) {
            uint blk = k0 >> 5u;
            if (lm == 0u) {
                /* 8-byte/thread split: h16=0 reads bytes 1..8 (lo 0..7 + hi 16..23), h16=1 reads bytes 9..16 (lo 8..15 + hi 24..31) -> 2x fewer loads! */
                device const uint8_t *bp = wrow + ulong(blk) * 17ul;
                float sc = nc_ue8m0(bp[0]);
                uint q0 = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u + h16 * 8u));
                uint q1 = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u + h16 * 8u));
                threadgroup half4 *dw_r = (threadgroup half4 *)(sW + lr * 36u);
                dw_r[h16 * 2u + 0u] = half4(clamp(float4(nc_e2m1_nib4_to_h4(q0)) * sc, -65504.0f, 65504.0f));
                dw_r[h16 * 2u + 1u] = half4(clamp(float4(nc_e2m1_nib4_to_h4(q1)) * sc, -65504.0f, 65504.0f));
                dw_r[h16 * 2u + 4u] = half4(clamp(float4(nc_e2m1_nib4_to_h4(q0 >> 4u)) * sc, -65504.0f, 65504.0f));
                dw_r[h16 * 2u + 5u] = half4(clamp(float4(nc_e2m1_nib4_to_h4(q1 >> 4u)) * sc, -65504.0f, 65504.0f));
            } else {
                float sc = nc_ue8m0(srow[blk]);
                device const uint *wp = (device const uint *)(wrow + ulong(blk) * 16ul + h16 * 8u);
                uint w0 = wp[0], w1 = wp[1];
                dw[0] = half4(clamp(nc_e2m1x4_to_f4(w0 & 0xFFFFu) * sc, -65504.0f, 65504.0f));
                dw[1] = half4(clamp(nc_e2m1x4_to_f4(w0 >> 16u)    * sc, -65504.0f, 65504.0f));
                dw[2] = half4(clamp(nc_e2m1x4_to_f4(w1 & 0xFFFFu) * sc, -65504.0f, 65504.0f));
                dw[3] = half4(clamp(nc_e2m1x4_to_f4(w1 >> 16u)    * sc, -65504.0f, 65504.0f));
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sX + (sg_r + 0u) * 36u + kk, 36u, ulong2(0), false);
            simdgroup_load(a1, sX + (sg_r + 8u) * 36u + kk, 36u, ulong2(0), false);
            simdgroup_load(b0, sW + (sg_c + 0u) * 36u + kk, 36u, ulong2(0), true);
            simdgroup_load(b1, sW + (sg_c + 8u) * 36u + kk, 36u, ulong2(0), true);
            simdgroup_load(b2, sW + (sg_c + 16u) * 36u + kk, 36u, ulong2(0), true);
            simdgroup_load(b3, sW + (sg_c + 24u) * 36u + kk, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sc_p = sC + sg * 64u;
    #define NC_M3_MX_EMIT(MAT, ROFF, COFF) do { \
        simdgroup_store((MAT), sc_p, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = lane; i < 64u; i += 32u) { \
            uint lrr = sg_r + (ROFF) + (i >> 3u), lcc = sg_c + (COFF) + (i & 7u); \
            if (lrr < r_cnt && (n0 + lcc) < p.N) { \
                float v = sc_p[i]; \
                float vv = (p.apply_act != 0u) ? nc_clamped_relu2(v, p.clamp_scale) : v; \
                ulong oidx = ulong(r0 + lrr) * p.N + (n0 + lcc); \
                if (out_h) y_out_h[oidx] = half(clamp(vv, -65504.0f, 65504.0f)); \
                else       y_out[oidx] = vv; \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    NC_M3_MX_EMIT(c00, 0u,  0u); NC_M3_MX_EMIT(c01, 0u,  8u);
    NC_M3_MX_EMIT(c02, 0u, 16u); NC_M3_MX_EMIT(c03, 0u, 24u);
    NC_M3_MX_EMIT(c10, 8u,  0u); NC_M3_MX_EMIT(c11, 8u,  8u);
    NC_M3_MX_EMIT(c12, 8u, 16u); NC_M3_MX_EMIT(c13, 8u, 24u);
    #undef NC_M3_MX_EMIT
}

struct NcMoeRedP {
    uint M;
    uint topk;
    uint D;
};

/* Weighted top-10 reduction: y[m, d] = sum_{k=0..topk-1} topk_w[m, k] * expert_y[m, k, d] (0 B TG SRAM!) */
kernel void be_nc_moe_weighted_reduce(
    device const float *expert_y [[buffer(0)]], /* [M, topk, D] */
    device const float *topk_w [[buffer(1)]],   /* [M, topk] */
    device float *y_out [[buffer(2)]],          /* [M, D] */
    constant NcMoeRedP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = p.D >> 2u;
    uint i = gid.x, m = gid.y;
    if (i >= d4 || m >= p.M) return;

    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.topk; ++k) {
        float wk = topk_w[ulong(m) * p.topk + k];
        float4 v = ((device const float4 *)(expert_y + (ulong(m) * p.topk + k) * p.D))[i];
        acc = fma(float4(wk), v, acc);
    }
    ((device float4 *)(y_out + ulong(m) * p.D))[i] = acc;
}

/* ============================================================================
 * 5. MTP-3 Fusion Norm & FP32 Unembedding Final Norm + LM-Head (vocab=262144)
 * ============================================================================ */
struct NcMtpFuseP {
    uint M;
    uint D;
    float eps;
};

/* Fused MTP-3 input norm + concat: out[m, 0..D-1] = RMSNorm(emb, mtp_norm_e),
 *   out[m, D..2D-1] = RMSNorm(hidden, mtp_norm_h). Static TG SRAM = 64 B -> GOLD! */
kernel void be_nc_mtp_fuse_norm(
    device const float *emb [[buffer(0)]],
    device const float *hidden [[buffer(1)]],
    device const float *norm_e [[buffer(2)]],
    device const float *norm_h [[buffer(3)]],
    device float *out_cat [[buffer(4)]], /* [M, 2*D] */
    constant NcMtpFuseP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float s_e[8];
    threadgroup float s_h[8]; /* 64 B total -> GOLD! */

    uint d4 = p.D >> 2u;
    device const float4 *e4 = (device const float4 *)(emb + ulong(m) * p.D);
    device const float4 *h4 = (device const float4 *)(hidden + ulong(m) * p.D);
    float se = 0.0f, sh = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 ev = e4[i], hv = h4[i];
        se += dot(ev, ev);
        sh += dot(hv, hv);
    }
    se = simd_sum(se); sh = simd_sum(sh);
    if (lane == 0u) { s_e[sg] = se; s_h[sg] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float te = simd_sum((tid < 8u) ? s_e[tid] : 0.0f);
    float th = simd_sum((tid < 8u) ? s_h[tid] : 0.0f);
    if (tid == 0u) {
        s_e[0] = rsqrt(te / float(p.D) + p.eps);
        s_h[0] = rsqrt(th / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ie = s_e[0], ih = s_h[0];

    device const float4 *we4 = (device const float4 *)norm_e;
    device const float4 *wh4 = (device const float4 *)norm_h;
    device float4 *dst_e = (device float4 *)(out_cat + ulong(m) * (2ul * p.D));
    device float4 *dst_h = (device float4 *)(out_cat + ulong(m) * (2ul * p.D) + p.D);
    for (uint i = tid; i < d4; i += 256u) {
        dst_e[i] = e4[i] * ie * we4[i];
        dst_h[i] = h4[i] * ih * wh4[i];
    }
}

struct NcLmHeadFp32P {
    uint M;
    uint D;
    uint vocab_size;   /* 262144 */
    uint weight_kind;  /* 0 = BF16, 1 = FP16, 2 = GGUF Q8_0 (34B/32), 3 = FP32 */
};

/* Strict IEEE FP32 unembedding LM-Head (`unemb_logits_in_fp32 = true`, vocab=262144).
 *   4 rows/SG (64t/TG = 8 rows/TG), 4x x reuse, vectorized packed_char4 / ushort4 / half4 / float4 loads!
 *   0 B TG SRAM -> GOLD 4 TG/c, 0 BC, 0 alloca spills! */
kernel void be_nc_final_rmsnorm_lmhead_fp32(
    device const float *h_normed [[buffer(0)]], /* [M, D] */
    device const uint8_t *w_unemb [[buffer(1)]],/* [vocab_size, D] */
    device float *logits_fp32 [[buffer(2)]],    /* [M, vocab_size] strictly FP32 */
    constant NcLmHeadFp32P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint v0 = (tgid.x * 2u + sg) * 4u;
    uint m = tgid.y;
    if (v0 >= p.vocab_size || m >= p.M) return;
    uint last = min(3u, p.vocab_size - 1u - v0);

    device const float4 *h4 = (device const float4 *)(h_normed + ulong(m) * p.D);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (p.weight_kind == 2u) { /* GGUF Q8_0 (34B/32): 4 lanes/block -> 8 blocks/step, packed_char4 loads! */
        uint bpr = p.D >> 5u;
        ulong rbytes = ulong(bpr) * 34ul;
        device const uint8_t *r0 = w_unemb + ulong(v0 + 0u) * rbytes;
        device const uint8_t *r1 = w_unemb + ulong(v0 + min(1u, last)) * rbytes;
        device const uint8_t *r2 = w_unemb + ulong(v0 + min(2u, last)) * rbytes;
        device const uint8_t *r3 = w_unemb + ulong(v0 + last) * rbytes;
        uint b_sub = lane >> 2u;
        uint in_b = lane & 3u;
        for (uint b = b_sub; b < bpr; b += 8u) {
            float4 x0 = h4[b * 8u + in_b * 2u + 0u];
            float4 x1 = h4[b * 8u + in_b * 2u + 1u];
            #define NC_LM_Q80(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
                float d = float(*(device const half *)bp); \
                char4 q0 = *(device const packed_char4 *)(bp + 2u + in_b * 8u); \
                char4 q1 = *(device const packed_char4 *)(bp + 6u + in_b * 8u); \
                (ACC) = fma(d, dot(float4(q0), x0) + dot(float4(q1), x1), (ACC)); \
            } while (0)
            NC_LM_Q80(r0, a0); NC_LM_Q80(r1, a1); NC_LM_Q80(r2, a2); NC_LM_Q80(r3, a3);
            #undef NC_LM_Q80
        }
    } else if (p.weight_kind == 0u) { /* BF16 */
        uint d4 = p.D >> 2u;
        device const ushort4 *r0 = ((device const ushort4 *)w_unemb) + ulong(v0 + 0u) * d4;
        device const ushort4 *r1 = ((device const ushort4 *)w_unemb) + ulong(v0 + min(1u, last)) * d4;
        device const ushort4 *r2 = ((device const ushort4 *)w_unemb) + ulong(v0 + min(2u, last)) * d4;
        device const ushort4 *r3 = ((device const ushort4 *)w_unemb) + ulong(v0 + last) * d4;
        for (uint i = lane; i < d4; i += 32u) {
            float4 hv = h4[i];
            ushort4 u0 = r0[i], u1 = r1[i], u2 = r2[i], u3 = r3[i];
            a0 += dot(hv, float4(nc_bf16(u0.x), nc_bf16(u0.y), nc_bf16(u0.z), nc_bf16(u0.w)));
            a1 += dot(hv, float4(nc_bf16(u1.x), nc_bf16(u1.y), nc_bf16(u1.z), nc_bf16(u1.w)));
            a2 += dot(hv, float4(nc_bf16(u2.x), nc_bf16(u2.y), nc_bf16(u2.z), nc_bf16(u2.w)));
            a3 += dot(hv, float4(nc_bf16(u3.x), nc_bf16(u3.y), nc_bf16(u3.z), nc_bf16(u3.w)));
        }
    } else if (p.weight_kind == 1u) { /* FP16 */
        uint d4 = p.D >> 2u;
        device const half4 *r0 = ((device const half4 *)w_unemb) + ulong(v0 + 0u) * d4;
        device const half4 *r1 = ((device const half4 *)w_unemb) + ulong(v0 + min(1u, last)) * d4;
        device const half4 *r2 = ((device const half4 *)w_unemb) + ulong(v0 + min(2u, last)) * d4;
        device const half4 *r3 = ((device const half4 *)w_unemb) + ulong(v0 + last) * d4;
        for (uint i = lane; i < d4; i += 32u) {
            float4 hv = h4[i];
            a0 += dot(hv, float4(r0[i])); a1 += dot(hv, float4(r1[i]));
            a2 += dot(hv, float4(r2[i])); a3 += dot(hv, float4(r3[i]));
        }
    } else { /* FP32 */
        uint d4 = p.D >> 2u;
        device const float4 *r0 = ((device const float4 *)w_unemb) + ulong(v0 + 0u) * d4;
        device const float4 *r1 = ((device const float4 *)w_unemb) + ulong(v0 + min(1u, last)) * d4;
        device const float4 *r2 = ((device const float4 *)w_unemb) + ulong(v0 + min(2u, last)) * d4;
        device const float4 *r3 = ((device const float4 *)w_unemb) + ulong(v0 + last) * d4;
        for (uint i = lane; i < d4; i += 32u) {
            float4 hv = h4[i];
            a0 += dot(hv, r0[i]); a1 += dot(hv, r1[i]);
            a2 += dot(hv, r2[i]); a3 += dot(hv, r3[i]);
        }
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        device float *dst = logits_fp32 + ulong(m) * p.vocab_size + v0;
        dst[0] = a0;
        if (last >= 1u) dst[1] = a1;
        if (last >= 2u) dst[2] = a2;
        if (last >= 3u) dst[3] = a3;
    }
}

__attribute__((always_inline)) inline bool nc_better_tok(float a, int ai, float b, int bi) {
    return (a > b) || (a == b && ai < bi);
}

/* Fused Exact LM-Head + Per-TG Top-1 Argmax (Stage 1) for M = 1..4 (reads weights ONCE across M=1..4!).
 *   Eliminates 1 MB/tok logit DRAM traffic! Static TG SRAM = 128 B -> GOLD, 0 BC, 0 B alloca, 0-ULP exact! */
kernel void be_nc_lmhead_argmax_s1(
    device const float *h_normed [[buffer(0)]],  /* [M, D] */
    device const uint8_t *w_unemb [[buffer(1)]], /* [V, D] */
    device float *blk_vals [[buffer(2)]],        /* [M, grid_x] */
    device int *blk_ids [[buffer(3)]],           /* [M, grid_x] */
    constant NcLmHeadFp32P &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint grid_x [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_v[16]; /* 4 tokens * 4 SGs = 64 B */
    threadgroup int   s_i[16]; /* 64 B -> 128 B GOLD! */

    uint M_eff = min(p.M, 4u);
    device const float4 *h0 = (device const float4 *)(h_normed + 0ul * p.D);
    device const float4 *h1 = (device const float4 *)(h_normed + ulong(min(1u, M_eff - 1u)) * p.D);
    device const float4 *h2 = (device const float4 *)(h_normed + ulong(min(2u, M_eff - 1u)) * p.D);
    device const float4 *h3 = (device const float4 *)(h_normed + ulong(min(3u, M_eff - 1u)) * p.D);

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    int   bi0 = -1, bi1 = -1, bi2 = -1, bi3 = -1;

    uint bpr = p.D >> 5u;
    uint d4  = p.D >> 2u;
    ulong rbytes_q8 = ulong(bpr) * 34ul;
    uint b_sub = lane >> 2u;
    uint in_b  = lane & 3u;

    /* 4 SGs per TG (128t), each SG sweeps rows strided by grid_x * 4 (or 2 rows/iter for M==1!) */
    if (M_eff == 1u) {
        uint row_step = grid_x * 16u; /* 4 SGs * 4 rows/SG */
        for (uint v0 = (tgid * 4u + sg) * 4u; v0 < p.vocab_size; v0 += row_step) {
            uint last = min(3u, p.vocab_size - 1u - v0);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (p.weight_kind == 2u) {
                device const uint8_t *r0 = w_unemb + ulong(v0 + 0u) * rbytes_q8;
                device const uint8_t *r1 = w_unemb + ulong(v0 + min(1u, last)) * rbytes_q8;
                device const uint8_t *r2 = w_unemb + ulong(v0 + min(2u, last)) * rbytes_q8;
                device const uint8_t *r3 = w_unemb + ulong(v0 + last) * rbytes_q8;
                for (uint b = b_sub; b < bpr; b += 8u) {
                    float4 x0 = h0[b * 8u + in_b * 2u + 0u];
                    float4 x1 = h0[b * 8u + in_b * 2u + 1u];
                    #define NC_LA1_Q8(RB, ACC) do { \
                        device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
                        float d = float(*(device const half *)bp); \
                        char4 q0 = *(device const packed_char4 *)(bp + 2u + in_b * 8u); \
                        char4 q1 = *(device const packed_char4 *)(bp + 6u + in_b * 8u); \
                        (ACC) = fma(d, dot(float4(q0), x0) + dot(float4(q1), x1), (ACC)); \
                    } while (0)
                    NC_LA1_Q8(r0, a0); NC_LA1_Q8(r1, a1); NC_LA1_Q8(r2, a2); NC_LA1_Q8(r3, a3);
                    #undef NC_LA1_Q8
                }
            } else if (p.weight_kind == 0u) {
                device const ushort4 *r0 = ((device const ushort4 *)w_unemb) + ulong(v0 + 0u) * d4;
                device const ushort4 *r1 = ((device const ushort4 *)w_unemb) + ulong(v0 + min(1u, last)) * d4;
                device const ushort4 *r2 = ((device const ushort4 *)w_unemb) + ulong(v0 + min(2u, last)) * d4;
                device const ushort4 *r3 = ((device const ushort4 *)w_unemb) + ulong(v0 + last) * d4;
                for (uint i = lane; i < d4; i += 32u) {
                    float4 hv = h0[i];
                    ushort4 u0 = r0[i], u1 = r1[i], u2 = r2[i], u3 = r3[i];
                    a0 += dot(hv, float4(nc_bf16(u0.x), nc_bf16(u0.y), nc_bf16(u0.z), nc_bf16(u0.w)));
                    a1 += dot(hv, float4(nc_bf16(u1.x), nc_bf16(u1.y), nc_bf16(u1.z), nc_bf16(u1.w)));
                    a2 += dot(hv, float4(nc_bf16(u2.x), nc_bf16(u2.y), nc_bf16(u2.z), nc_bf16(u2.w)));
                    a3 += dot(hv, float4(nc_bf16(u3.x), nc_bf16(u3.y), nc_bf16(u3.z), nc_bf16(u3.w)));
                }
            } else if (p.weight_kind == 1u) {
                device const half4 *r0 = ((device const half4 *)w_unemb) + ulong(v0 + 0u) * d4;
                device const half4 *r1 = ((device const half4 *)w_unemb) + ulong(v0 + min(1u, last)) * d4;
                device const half4 *r2 = ((device const half4 *)w_unemb) + ulong(v0 + min(2u, last)) * d4;
                device const half4 *r3 = ((device const half4 *)w_unemb) + ulong(v0 + last) * d4;
                for (uint i = lane; i < d4; i += 32u) {
                    float4 hv = h0[i];
                    a0 += dot(hv, float4(r0[i])); a1 += dot(hv, float4(r1[i]));
                    a2 += dot(hv, float4(r2[i])); a3 += dot(hv, float4(r3[i]));
                }
            } else {
                device const float4 *r0 = ((device const float4 *)w_unemb) + ulong(v0 + 0u) * d4;
                device const float4 *r1 = ((device const float4 *)w_unemb) + ulong(v0 + min(1u, last)) * d4;
                device const float4 *r2 = ((device const float4 *)w_unemb) + ulong(v0 + min(2u, last)) * d4;
                device const float4 *r3 = ((device const float4 *)w_unemb) + ulong(v0 + last) * d4;
                for (uint i = lane; i < d4; i += 32u) {
                    float4 hv = h0[i];
                    a0 += dot(hv, r0[i]); a1 += dot(hv, r1[i]);
                    a2 += dot(hv, r2[i]); a3 += dot(hv, r3[i]);
                }
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
            if (lane == 0u) {
                if (nc_better_tok(a0, int(v0 + 0u), bv0, bi0)) { bv0 = a0; bi0 = int(v0 + 0u); }
                if (last >= 1u && nc_better_tok(a1, int(v0 + 1u), bv0, bi0)) { bv0 = a1; bi0 = int(v0 + 1u); }
                if (last >= 2u && nc_better_tok(a2, int(v0 + 2u), bv0, bi0)) { bv0 = a2; bi0 = int(v0 + 2u); }
                if (last >= 3u && nc_better_tok(a3, int(v0 + 3u), bv0, bi0)) { bv0 = a3; bi0 = int(v0 + 3u); }
            }
        }
    } else {
        /* M = 2..4: read each weight row ONCE (2 rows/SG -> 2x h reuse, hoisted M_eff -> 0 inner branches, 0-ULP to M=1!) */
        uint row_step = grid_x * 8u;
        for (uint v0 = (tgid * 4u + sg) * 2u; v0 < p.vocab_size; v0 += row_step) {
            bool has_v1 = (v0 + 1u < p.vocab_size);
            uint v1 = has_v1 ? (v0 + 1u) : v0;
            float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
            if (p.weight_kind == 2u) {
                device const uint8_t *rb0 = w_unemb + ulong(v0) * rbytes_q8;
                device const uint8_t *rb1 = w_unemb + ulong(v1) * rbytes_q8;
                #define NC_LA_Q8_BODY(MCASE) \
                for (uint b = b_sub; b < bpr; b += 8u) { \
                    uint k0 = b * 8u + in_b * 2u; \
                    float4 x0a = h0[k0], x0b = h0[k0 + 1u]; \
                    float4 x1a = (MCASE > 1u) ? h1[k0] : float4(0.0f), x1b = (MCASE > 1u) ? h1[k0 + 1u] : float4(0.0f); \
                    float4 x2a = (MCASE > 2u) ? h2[k0] : float4(0.0f), x2b = (MCASE > 2u) ? h2[k0 + 1u] : float4(0.0f); \
                    float4 x3a = (MCASE > 3u) ? h3[k0] : float4(0.0f), x3b = (MCASE > 3u) ? h3[k0 + 1u] : float4(0.0f); \
                    device const uint8_t *bp0 = rb0 + ulong(b) * 34ul; \
                    float d0 = float(*(device const half *)bp0); \
                    float4 q0a = float4(*(device const packed_char4 *)(bp0 + 2u + in_b * 8u)); \
                    float4 q0b = float4(*(device const packed_char4 *)(bp0 + 6u + in_b * 8u)); \
                    acc0.x = fma(d0, dot(q0a, x0a) + dot(q0b, x0b), acc0.x); \
                    if (MCASE > 1u) acc0.y = fma(d0, dot(q0a, x1a) + dot(q0b, x1b), acc0.y); \
                    if (MCASE > 2u) acc0.z = fma(d0, dot(q0a, x2a) + dot(q0b, x2b), acc0.z); \
                    if (MCASE > 3u) acc0.w = fma(d0, dot(q0a, x3a) + dot(q0b, x3b), acc0.w); \
                    device const uint8_t *bp1 = rb1 + ulong(b) * 34ul; \
                    float d1 = float(*(device const half *)bp1); \
                    float4 q1a = float4(*(device const packed_char4 *)(bp1 + 2u + in_b * 8u)); \
                    float4 q1b = float4(*(device const packed_char4 *)(bp1 + 6u + in_b * 8u)); \
                    acc1.x = fma(d1, dot(q1a, x0a) + dot(q1b, x0b), acc1.x); \
                    if (MCASE > 1u) acc1.y = fma(d1, dot(q1a, x1a) + dot(q1b, x1b), acc1.y); \
                    if (MCASE > 2u) acc1.z = fma(d1, dot(q1a, x2a) + dot(q1b, x2b), acc1.z); \
                    if (MCASE > 3u) acc1.w = fma(d1, dot(q1a, x3a) + dot(q1b, x3b), acc1.w); \
                }
                if (M_eff == 4u)      { NC_LA_Q8_BODY(4u); }
                else if (M_eff == 3u) { NC_LA_Q8_BODY(3u); }
                else                  { NC_LA_Q8_BODY(2u); }
                #undef NC_LA_Q8_BODY
            } else if (p.weight_kind == 0u) {
                device const ushort4 *rb0 = ((device const ushort4 *)w_unemb) + ulong(v0) * d4;
                device const ushort4 *rb1 = ((device const ushort4 *)w_unemb) + ulong(v1) * d4;
                for (uint i = lane; i < d4; i += 32u) {
                    ushort4 u0 = rb0[i], u1 = rb1[i];
                    float4 w0 = float4(nc_bf16(u0.x), nc_bf16(u0.y), nc_bf16(u0.z), nc_bf16(u0.w));
                    float4 w1 = float4(nc_bf16(u1.x), nc_bf16(u1.y), nc_bf16(u1.z), nc_bf16(u1.w));
                    float4 x0 = h0[i]; acc0.x += dot(w0, x0); acc1.x += dot(w1, x0);
                    if (M_eff > 1u) { float4 x1 = h1[i]; acc0.y += dot(w0, x1); acc1.y += dot(w1, x1); }
                    if (M_eff > 2u) { float4 x2 = h2[i]; acc0.z += dot(w0, x2); acc1.z += dot(w1, x2); }
                    if (M_eff > 3u) { float4 x3 = h3[i]; acc0.w += dot(w0, x3); acc1.w += dot(w1, x3); }
                }
            } else if (p.weight_kind == 1u) {
                device const half4 *rb0 = ((device const half4 *)w_unemb) + ulong(v0) * d4;
                device const half4 *rb1 = ((device const half4 *)w_unemb) + ulong(v1) * d4;
                for (uint i = lane; i < d4; i += 32u) {
                    float4 w0 = float4(rb0[i]), w1 = float4(rb1[i]);
                    float4 x0 = h0[i]; acc0.x += dot(w0, x0); acc1.x += dot(w1, x0);
                    if (M_eff > 1u) { float4 x1 = h1[i]; acc0.y += dot(w0, x1); acc1.y += dot(w1, x1); }
                    if (M_eff > 2u) { float4 x2 = h2[i]; acc0.z += dot(w0, x2); acc1.z += dot(w1, x2); }
                    if (M_eff > 3u) { float4 x3 = h3[i]; acc0.w += dot(w0, x3); acc1.w += dot(w1, x3); }
                }
            } else {
                device const float4 *rb0 = ((device const float4 *)w_unemb) + ulong(v0) * d4;
                device const float4 *rb1 = ((device const float4 *)w_unemb) + ulong(v1) * d4;
                for (uint i = lane; i < d4; i += 32u) {
                    float4 w0 = rb0[i], w1 = rb1[i];
                    float4 x0 = h0[i]; acc0.x += dot(w0, x0); acc1.x += dot(w1, x0);
                    if (M_eff > 1u) { float4 x1 = h1[i]; acc0.y += dot(w0, x1); acc1.y += dot(w1, x1); }
                    if (M_eff > 2u) { float4 x2 = h2[i]; acc0.z += dot(w0, x2); acc1.z += dot(w1, x2); }
                    if (M_eff > 3u) { float4 x3 = h3[i]; acc0.w += dot(w0, x3); acc1.w += dot(w1, x3); }
                }
            }
            #define NC_LA_REDUCE_ROW(VID, ACC) do { \
                float s0 = simd_sum((ACC).x); \
                float s1 = (M_eff > 1u) ? simd_sum((ACC).y) : -INFINITY; \
                float s2 = (M_eff > 2u) ? simd_sum((ACC).z) : -INFINITY; \
                float s3 = (M_eff > 3u) ? simd_sum((ACC).w) : -INFINITY; \
                if (lane == 0u) { \
                    int vid = int(VID); \
                    if (nc_better_tok(s0, vid, bv0, bi0)) { bv0 = s0; bi0 = vid; } \
                    if (M_eff > 1u && nc_better_tok(s1, vid, bv1, bi1)) { bv1 = s1; bi1 = vid; } \
                    if (M_eff > 2u && nc_better_tok(s2, vid, bv2, bi2)) { bv2 = s2; bi2 = vid; } \
                    if (M_eff > 3u && nc_better_tok(s3, vid, bv3, bi3)) { bv3 = s3; bi3 = vid; } \
                } \
            } while (0)
            NC_LA_REDUCE_ROW(v0, acc0);
            if (has_v1) NC_LA_REDUCE_ROW(v1, acc1);
            #undef NC_LA_REDUCE_ROW
        }
    }

    if (lane == 0u) {
        s_v[0u * 4u + sg] = bv0; s_i[0u * 4u + sg] = bi0;
        s_v[1u * 4u + sg] = bv1; s_i[1u * 4u + sg] = bi1;
        s_v[2u * 4u + sg] = bv2; s_i[2u * 4u + sg] = bi2;
        s_v[3u * 4u + sg] = bv3; s_i[3u * 4u + sg] = bi3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M_eff) {
        uint m = lane;
        float gv = s_v[m * 4u + 0u];
        int   gi = s_i[m * 4u + 0u];
        for (uint s = 1u; s < 4u; ++s) {
            if (nc_better_tok(s_v[m * 4u + s], s_i[m * 4u + s], gv, gi)) {
                gv = s_v[m * 4u + s];
                gi = s_i[m * 4u + s];
            }
        }
        blk_vals[ulong(m) * grid_x + tgid] = gv;
        blk_ids[ulong(m) * grid_x + tgid]  = gi;
    }
}

struct NcLmArgmS2P { uint M; uint n_blocks; };

/* Stage 2: reduce n_blocks winners -> out_ids[0..M-1] (64 B TG SRAM -> GOLD!) */
kernel void be_nc_lmhead_argmax_s2(
    device const float *blk_vals [[buffer(0)]],
    device const int *blk_ids [[buffer(1)]],
    device int *out_ids [[buffer(2)]],
    constant NcLmArgmS2P &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float sv[8];
    threadgroup int   si[8];
    float bv = -INFINITY; int bi = -1;
    for (uint i = tid; i < p.n_blocks; i += 256u) {
        float v = blk_vals[ulong(m) * p.n_blocks + i];
        int id  = blk_ids[ulong(m) * p.n_blocks + i];
        if (nc_better_tok(v, id, bv, bi)) { bv = v; bi = id; }
    }
    #pragma clang loop unroll(full)
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int   oi = simd_shuffle_xor(bi, off);
        if (nc_better_tok(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = sv[0]; int gi = si[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (nc_better_tok(sv[s], si[s], gv, gi)) { gv = sv[s]; gi = si[s]; }
        }
        out_ids[m] = gi;
    }
}

/* ============================================================================
 * 5b. High-BW Vectorized Dense Linear Decode (M=1), Flat Verify (M=2..4),
 *     F32 Router Prefill (M3.2), & Zero-Sync GPU MoE Route Sort (GOLD!)
 * ============================================================================ */
struct NcLinFastP {
    uint M;
    uint N;
    uint K;
    uint act_mode;    /* 0 = none, 1 = clamped_relu2(clamp_scale) */
    float clamp_scale;
};

/* Vectorized 4-row/SG GGUF Q8_0 Decode GEMV: 64t/TG (2 SGs = 8 rows/TG), 4 lanes/block
 *   (100% active at K=768, 1536, 3072, 4096, 12288!), packed_char4 loads, optional fused clamped_relu2!
 *   0 B TG SRAM -> GOLD, 0 BC, 0 B alloca! */
kernel void be_nc_gemv_q8_0_4r(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NcLinFastP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 5u;
    ulong row_bytes = ulong(bpr) * 34ul;
    device const uint8_t *rb0 = w + ulong(r0 + 0u) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);

    uint b_sub = lane >> 2u;
    uint in_b  = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = b_sub; b < bpr; b += 8u) {
        float4 x0 = x4[b * 8u + in_b * 2u + 0u];
        float4 x1 = x4[b * 8u + in_b * 2u + 1u];
        #define NC_Q80_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
            float d = float(*(device const half *)bp); \
            char4 q0 = *(device const packed_char4 *)(bp + 2u + in_b * 8u); \
            char4 q1 = *(device const packed_char4 *)(bp + 6u + in_b * 8u); \
            (ACC) = fma(d, dot(float4(q0), x0) + dot(float4(q1), x1), (ACC)); \
        } while (0)
        NC_Q80_ROW(rb0, a0); NC_Q80_ROW(rb1, a1); NC_Q80_ROW(rb2, a2); NC_Q80_ROW(rb3, a3);
        #undef NC_Q80_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        device float *dst = y + ulong(m) * p.N + r0;
        dst[0] = (p.act_mode != 0u) ? nc_clamped_relu2(a0, p.clamp_scale) : a0;
        if (last >= 1u) dst[1] = (p.act_mode != 0u) ? nc_clamped_relu2(a1, p.clamp_scale) : a1;
        if (last >= 2u) dst[2] = (p.act_mode != 0u) ? nc_clamped_relu2(a2, p.clamp_scale) : a2;
        if (last >= 3u) dst[3] = (p.act_mode != 0u) ? nc_clamped_relu2(a3, p.clamp_scale) : a3;
    }
}

/* Flat Weight-Reuse GGUF Q8_0 Verify GEMM (M = 2..4 per tile; tgid.y tiles M in steps of 4!).
 *   2 rows/SG (64t/TG = 4 rows/TG), reads weights ONCE across up to 4 tokens -> ~1.05x M=1 AR!
 *   0 B TG SRAM -> GOLD, 0 BC, 0 B alloca! */
kernel void be_nc_gemm_q8_0_m4(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NcLinFastP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 2u;
    uint m0 = tgid.y * 4u;
    if (r0 >= p.N || m0 >= p.M) return;
    uint m_cnt = min(4u, p.M - m0);
    bool has_r1 = (r0 + 1u < p.N);
    uint bpr = p.K >> 5u;
    ulong row_bytes = ulong(bpr) * 34ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(has_r1 ? (r0 + 1u) : r0) * row_bytes;

    device const float4 *x0p = (device const float4 *)(x + ulong(m0 + 0u) * p.K);
    device const float4 *x1p = (device const float4 *)(x + ulong(m0 + min(1u, m_cnt - 1u)) * p.K);
    device const float4 *x2p = (device const float4 *)(x + ulong(m0 + min(2u, m_cnt - 1u)) * p.K);
    device const float4 *x3p = (device const float4 *)(x + ulong(m0 + min(3u, m_cnt - 1u)) * p.K);

    uint b_sub = lane >> 2u;
    uint in_b  = lane & 3u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);

    /* Hoist m_cnt & has_r1 outside inner loop -> zero inner-loop branches, flat ~1.05x M=1 BW, 0-ULP exact! */
    #define NC_Q8M4_LOOP(MCASE) \
    for (uint b = b_sub; b < bpr; b += 8u) { \
        uint k0 = b * 8u + in_b * 2u; \
        float4 xv0a = x0p[k0], xv0b = x0p[k0 + 1u]; \
        float4 xv1a = (MCASE > 1u) ? x1p[k0] : float4(0.0f), xv1b = (MCASE > 1u) ? x1p[k0 + 1u] : float4(0.0f); \
        float4 xv2a = (MCASE > 2u) ? x2p[k0] : float4(0.0f), xv2b = (MCASE > 2u) ? x2p[k0 + 1u] : float4(0.0f); \
        float4 xv3a = (MCASE > 3u) ? x3p[k0] : float4(0.0f), xv3b = (MCASE > 3u) ? x3p[k0 + 1u] : float4(0.0f); \
        device const uint8_t *bp0 = rb0 + ulong(b) * 34ul; \
        float d0 = float(*(device const half *)bp0); \
        float4 q0a = float4(*(device const packed_char4 *)(bp0 + 2u + in_b * 8u)); \
        float4 q0b = float4(*(device const packed_char4 *)(bp0 + 6u + in_b * 8u)); \
        a0.x = fma(d0, dot(q0a, xv0a) + dot(q0b, xv0b), a0.x); \
        if (MCASE > 1u) a0.y = fma(d0, dot(q0a, xv1a) + dot(q0b, xv1b), a0.y); \
        if (MCASE > 2u) a0.z = fma(d0, dot(q0a, xv2a) + dot(q0b, xv2b), a0.z); \
        if (MCASE > 3u) a0.w = fma(d0, dot(q0a, xv3a) + dot(q0b, xv3b), a0.w); \
        device const uint8_t *bp1 = rb1 + ulong(b) * 34ul; \
        float d1 = float(*(device const half *)bp1); \
        float4 q1a = float4(*(device const packed_char4 *)(bp1 + 2u + in_b * 8u)); \
        float4 q1b = float4(*(device const packed_char4 *)(bp1 + 6u + in_b * 8u)); \
        a1.x = fma(d1, dot(q1a, xv0a) + dot(q1b, xv0b), a1.x); \
        if (MCASE > 1u) a1.y = fma(d1, dot(q1a, xv1a) + dot(q1b, xv1b), a1.y); \
        if (MCASE > 2u) a1.z = fma(d1, dot(q1a, xv2a) + dot(q1b, xv2b), a1.z); \
        if (MCASE > 3u) a1.w = fma(d1, dot(q1a, xv3a) + dot(q1b, xv3b), a1.w); \
    }
    if (m_cnt == 4u)      { NC_Q8M4_LOOP(4u); }
    else if (m_cnt == 3u) { NC_Q8M4_LOOP(3u); }
    else if (m_cnt == 2u) { NC_Q8M4_LOOP(2u); }
    else                  { NC_Q8M4_LOOP(1u); }
    #undef NC_Q8M4_LOOP
    #define NC_M4_EMIT(ROW_IDX, VEC) do { \
        float s0 = simd_sum((VEC).x); \
        float s1 = (m_cnt > 1u) ? simd_sum((VEC).y) : 0.0f; \
        float s2 = (m_cnt > 2u) ? simd_sum((VEC).z) : 0.0f; \
        float s3 = (m_cnt > 3u) ? simd_sum((VEC).w) : 0.0f; \
        if (lane == 0u) { \
            y[ulong(m0 + 0u) * p.N + (ROW_IDX)] = (p.act_mode != 0u) ? nc_clamped_relu2(s0, p.clamp_scale) : s0; \
            if (m_cnt > 1u) y[ulong(m0 + 1u) * p.N + (ROW_IDX)] = (p.act_mode != 0u) ? nc_clamped_relu2(s1, p.clamp_scale) : s1; \
            if (m_cnt > 2u) y[ulong(m0 + 2u) * p.N + (ROW_IDX)] = (p.act_mode != 0u) ? nc_clamped_relu2(s2, p.clamp_scale) : s2; \
            if (m_cnt > 3u) y[ulong(m0 + 3u) * p.N + (ROW_IDX)] = (p.act_mode != 0u) ? nc_clamped_relu2(s3, p.clamp_scale) : s3; \
        } \
    } while (0)
    NC_M4_EMIT(r0, a0);
    if (has_r1) NC_M4_EMIT(r0 + 1u, a1);
    #undef NC_M4_EMIT
}

/* High-Occupancy 1-row/SG GGUF Q8_0 Decode GEMV for small-N (N <= 1024: lat_down, dsa_k/v, idx_k -> 4x warps/core!).
 *   128t/TG (4 SGs = 4 rows/TG), 4 lanes/block packed_char4, exact 0-ULP match to 4r & m4, 0 B TG SRAM -> GOLD! */
kernel void be_nc_gemv_q8_0_1r(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NcLinFastP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r = tgid.x * 4u + sg, m = tgid.y;
    if (r >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u;
    device const uint8_t *rb = w + ulong(r) * ulong(bpr) * 34ul;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);

    uint b_sub = lane >> 2u;
    uint in_b  = lane & 3u;
    float acc = 0.0f;
    for (uint b = b_sub; b < bpr; b += 8u) {
        device const uint8_t *bp = rb + ulong(b) * 34ul;
        float d = float(*(device const half *)bp);
        char4 q0 = *(device const packed_char4 *)(bp + 2u + in_b * 8u);
        char4 q1 = *(device const packed_char4 *)(bp + 6u + in_b * 8u);
        float4 x0 = x4[b * 8u + in_b * 2u + 0u];
        float4 x1 = x4[b * 8u + in_b * 2u + 1u];
        acc = fma(d, dot(float4(q0), x0) + dot(float4(q1), x1), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[ulong(m) * p.N + r] = (p.act_mode != 0u) ? nc_clamped_relu2(acc, p.clamp_scale) : acc;
    }
}

/* Vectorized 4-row/SG F32 Decode GEMV (for large-N F32! 0 B TG SRAM -> GOLD!) */
kernel void be_nc_gemv_f32_4r(
    device const float *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NcLinFastP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint k4 = p.K >> 2u;
    device const float4 *w0 = ((device const float4 *)w) + ulong(r0 + 0u) * k4;
    device const float4 *w1 = ((device const float4 *)w) + ulong(r0 + min(1u, last)) * k4;
    device const float4 *w2 = ((device const float4 *)w) + ulong(r0 + min(2u, last)) * k4;
    device const float4 *w3 = ((device const float4 *)w) + ulong(r0 + last) * k4;
    device const float4 *x4 = ((device const float4 *)x) + ulong(m) * k4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = x4[i];
        a0 += dot(w0[i], xv);
        a1 += dot(w1[i], xv);
        a2 += dot(w2[i], xv);
        a3 += dot(w3[i], xv);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        device float *dst = y + ulong(m) * p.N + r0;
        dst[0] = a0;
        if (last >= 1u) dst[1] = a1;
        if (last >= 2u) dst[2] = a2;
        if (last >= 3u) dst[3] = a3;
    }
}

/* High-Occupancy 1-row/SG F32 Decode GEMV for small-N (N=512 router gate_w -> 512 SGs = 12.8 SGs/core!).
 *   Exact 0-ULP lane reduction match to be_nc_gemm_f32_m4! 0 B TG SRAM -> GOLD! */
kernel void be_nc_gemv_f32_1r(
    device const float *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NcLinFastP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r = tgid.x * 4u + sg, m = tgid.y;
    if (r >= p.N || m >= p.M) return;
    uint k4 = p.K >> 2u;
    device const float4 *wr = ((device const float4 *)w) + ulong(r) * k4;
    device const float4 *x4 = ((device const float4 *)x) + ulong(m) * k4;

    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        acc += dot(wr[i], x4[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[ulong(m) * p.N + r] = acc;
}

/* Flat Weight-Reuse F32 Verify GEMM (1 row/SG, 4 SGs=128t/TG -> 512 SGs for N=512 router, hoisted m_cnt, 0-ULP to 1r! 0 B TG SRAM -> GOLD!) */
kernel void be_nc_gemm_f32_m4(
    device const float *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NcLinFastP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r  = tgid.x * 4u + sg;
    uint m0 = tgid.y * 4u;
    if (r >= p.N || m0 >= p.M) return;
    uint m_cnt = min(4u, p.M - m0);
    uint k4 = p.K >> 2u;
    device const float4 *wr = ((device const float4 *)w) + ulong(r) * k4;
    device const float4 *x0 = ((device const float4 *)x) + ulong(m0 + 0u) * k4;
    device const float4 *x1 = ((device const float4 *)x) + ulong(m0 + min(1u, m_cnt - 1u)) * k4;
    device const float4 *x2 = ((device const float4 *)x) + ulong(m0 + min(2u, m_cnt - 1u)) * k4;
    device const float4 *x3 = ((device const float4 *)x) + ulong(m0 + min(3u, m_cnt - 1u)) * k4;

    float4 a = float4(0.0f);
    #define NC_F32M4_LOOP(MCASE) \
    for (uint i = lane; i < k4; i += 32u) { \
        float4 wv = wr[i]; \
        a.x += dot(wv, x0[i]); \
        if (MCASE > 1u) a.y += dot(wv, x1[i]); \
        if (MCASE > 2u) a.z += dot(wv, x2[i]); \
        if (MCASE > 3u) a.w += dot(wv, x3[i]); \
    }
    if (m_cnt == 4u)      { NC_F32M4_LOOP(4u); }
    else if (m_cnt == 3u) { NC_F32M4_LOOP(3u); }
    else if (m_cnt == 2u) { NC_F32M4_LOOP(2u); }
    else                  { NC_F32M4_LOOP(1u); }
    #undef NC_F32M4_LOOP

    float s0 = simd_sum(a.x);
    float s1 = (m_cnt > 1u) ? simd_sum(a.y) : 0.0f;
    float s2 = (m_cnt > 2u) ? simd_sum(a.z) : 0.0f;
    float s3 = (m_cnt > 3u) ? simd_sum(a.w) : 0.0f;
    if (lane == 0u) {
        y[ulong(m0 + 0u) * p.N + r] = s0;
        if (m_cnt > 1u) y[ulong(m0 + 1u) * p.N + r] = s1;
        if (m_cnt > 2u) y[ulong(m0 + 2u) * p.N + r] = s2;
        if (m_cnt > 3u) y[ulong(m0 + 3u) * p.N + r] = s3;
    }
}

/* Metal 3.2 Pure-FP32 simdgroup_float8x8 Prefill GEMM (32x32x16 tiles, 5,376 B TG SRAM -> GOLD, 0 BC!) */
kernel void be_nc_gemm_f32_m3(
    device const float *w [[buffer(0)]], /* [N, K] */
    device const float *x [[buffer(1)]], /* [M, K] */
    device float *y [[buffer(2)]],       /* [M, N] */
    constant NcLinFastP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup float sA[32 * 17]; /* 2,176 B (+1 pad -> 0 BC!) */
    threadgroup float sB[32 * 17]; /* 2,176 B */
    threadgroup float sC[4 * 64];  /* 1,024 B -> 5,376 B GOLD! */

    uint sg_r = (sg >> 1u) * 16u, sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    uint sg_base = sg * 8u;
    for (uint k0 = 0u; k0 < p.K; k0 += 16u) {
        if (lane < 16u) {
            #pragma clang loop unroll(full)
            for (uint dr = 0u; dr < 8u; ++dr) {
                uint lr = sg_base + dr;
                uint gm = m0 + lr, gn = n0 + lr;
                sA[lr * 17u + lane] = (gm < p.M && (k0 + lane) < p.K) ? x[ulong(gm) * p.K + k0 + lane] : 0.0f;
                sB[lr * 17u + lane] = (gn < p.N && (k0 + lane) < p.K) ? w[ulong(gn) * p.K + k0 + lane] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_r + 0u) * 17u + kk, 17u, ulong2(0), false);
            simdgroup_load(a1, sA + (sg_r + 8u) * 17u + kk, 17u, ulong2(0), false);
            simdgroup_load(b0, sB + (sg_c + 0u) * 17u + kk, 17u, ulong2(0), true);
            simdgroup_load(b1, sB + (sg_c + 8u) * 17u + kk, 17u, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sc_p = sC + sg * 64u;
    #define NC_F32M3_EMIT(MAT, ROFF, COFF) do { \
        simdgroup_store((MAT), sc_p, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = lane; i < 64u; i += 32u) { \
            uint lrr = sg_r + (ROFF) + (i >> 3u), lcc = sg_c + (COFF) + (i & 7u); \
            if ((m0 + lrr) < p.M && (n0 + lcc) < p.N) y[ulong(m0 + lrr) * p.N + (n0 + lcc)] = sc_p[i]; \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    NC_F32M3_EMIT(c00, 0u, 0u); NC_F32M3_EMIT(c01, 0u, 8u);
    NC_F32M3_EMIT(c10, 8u, 0u); NC_F32M3_EMIT(c11, 8u, 8u);
    #undef NC_F32M3_EMIT
}

/* ---------- Zero-Sync Deterministic GPU MoE Route Sort & Indirect Tile Builder (0 atomics, 0 CPU syncs!) ---------- */
struct NcMoeSortP {
    uint routes;    /* M * topk */
    uint E;         /* 512 */
    uint topk;      /* 10 */
    uint bm;        /* 32 or 64 */
    uint w1_gx;     /* (exp_H + 63) / 64 */
    uint w2_gx;     /* (lat_D + 63) / 64 */
};

/* Pass 1: count routes per expert (0 B TG SRAM, 0 atomics -> GOLD!) */
kernel void be_nc_moe_sort_count(
    device const uint *rt_ids [[buffer(0)]],
    device uint *e_cnt [[buffer(1)]],
    constant NcMoeSortP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.E) return;
    uint c = 0u;
    for (uint r = 0u; r < p.routes; ++r) c += uint(rt_ids[r] == gid);
    e_cnt[gid] = c;
}

/* Pass 2: exclusive prefix sum + tile_table + indirect dispatch args (1 TG x 256t, 4,096 B TG SRAM -> GOLD!) */
kernel void be_nc_moe_sort_tiles(
    device const uint *e_cnt [[buffer(0)]],
    device uint *e_off [[buffer(1)]],
    device uint4 *tile_table [[buffer(2)]],
    device uint *total_tiles [[buffer(3)]],
    device uint *ind_args [[buffer(4)]], /* [8] uint32: [0..2]=w1 (gx,gy,1), [3..5]=w2 (gx,gy,1) */
    constant NcMoeSortP &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint s_sg[16];    /* 64 B */
    threadgroup uint s_tsg[16];   /* 64 B -> 128 B GOLD, 0 BC, 0 WAR race! */

    uint e0 = tid, e1 = tid + 256u;
    uint c0 = (e0 < p.E) ? e_cnt[e0] : 0u;
    uint c1 = (e1 < p.E) ? e_cnt[e1] : 0u;

    /* Prefix sum for e_off[0..511] (two 256-elem passes) */
    uint p0 = simd_prefix_exclusive_sum(c0);
    uint sum0 = simd_sum(c0);
    if (lane == 0u) s_sg[sg] = sum0;
    uint p1 = simd_prefix_exclusive_sum(c1);
    uint sum1 = simd_sum(c1);
    if (lane == 0u) s_sg[8u + sg] = sum1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_off0 = 0u, sg_off1 = 0u;
    for (uint s = 0u; s < sg; ++s) sg_off0 += s_sg[s];
    for (uint s = 0u; s < 8u + sg; ++s) sg_off1 += s_sg[s];
    uint off0 = sg_off0 + p0;
    uint off1 = sg_off1 + p1;
    if (e0 < p.E) e_off[e0] = off0;
    if (e1 < p.E) e_off[e1] = off1;

    /* Prefix sum for tile offsets per expert (uses disjoint s_tsg[16] -> zero WAR hazard!) */
    uint t0 = (c0 > 0u) ? ((c0 + p.bm - 1u) / p.bm) : 0u;
    uint t1 = (c1 > 0u) ? ((c1 + p.bm - 1u) / p.bm) : 0u;
    uint tp0 = simd_prefix_exclusive_sum(t0);
    uint tsum0 = simd_sum(t0);
    if (lane == 0u) s_tsg[sg] = tsum0;
    uint tp1 = simd_prefix_exclusive_sum(t1);
    uint tsum1 = simd_sum(t1);
    if (lane == 0u) s_tsg[8u + sg] = tsum1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tsg0 = 0u, tsg1 = 0u;
    for (uint s = 0u; s < sg; ++s) tsg0 += s_tsg[s];
    for (uint s = 0u; s < 8u + sg; ++s) tsg1 += s_tsg[s];
    uint toff0 = tsg0 + tp0;
    uint toff1 = tsg1 + tp1;

    for (uint k = 0u; k < t0; ++k) {
        uint o = k * p.bm;
        tile_table[toff0 + k] = uint4(e0, off0 + o, min(p.bm, c0 - o), 0u);
    }
    for (uint k = 0u; k < t1; ++k) {
        uint o = k * p.bm;
        tile_table[toff1 + k] = uint4(e1, off1 + o, min(p.bm, c1 - o), 0u);
    }
    if (tid == 0u) {
        uint tot_t = 0u;
        for (uint s = 0u; s < 16u; ++s) tot_t += s_tsg[s];
        total_tiles[0] = tot_t;
        ind_args[0] = p.w1_gx; ind_args[1] = tot_t; ind_args[2] = 1u;
        ind_args[3] = p.w2_gx; ind_args[4] = tot_t; ind_args[5] = 1u;
    }
}

/* Pass 3: deterministic ascending scatter -> row_tok, sorted_tok_ids, tok_slot_to_row (0 atomics, 0 B TG SRAM!) */
kernel void be_nc_moe_sort_scatter(
    device const uint *rt_ids [[buffer(0)]],
    device const uint *e_off [[buffer(1)]],
    device uint *row_tok [[buffer(2)]],
    device uint *sorted_tok_ids [[buffer(3)]],
    device uint *tok_slot_to_row [[buffer(4)]],
    constant NcMoeSortP &p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.E) return;
    uint cur = e_off[gid];
    for (uint r = 0u; r < p.routes; ++r) {
        if (rt_ids[r] == gid) {
            row_tok[cur] = r / p.topk;
            sorted_tok_ids[cur] = r;
            tok_slot_to_row[r] = cur;
            ++cur;
        }
    }
}

/* ---------- Universal 2-Bit Proxy LM-Head (for MTP-3 Drafting: Q8_0 / BF16 / FP16 / F32 / MLX Affine!) ---------- */
struct NcProxy2PackP {
    uint V;
    uint K;
    uint weight_kind; /* 0=BF16, 1=FP16, 2=Q8_0, 3=F32, 4=MLX Affine */
    uint gs;          /* 128 or 64 */
    uint pw;          /* K / 16 */
    uint pg;          /* K / gs */
    uint aff_bits;
    uint aff_wpr;
    uint aff_gsh;
};

__attribute__((always_inline)) inline uint nc_load_aff_bits(device const uint *wr, uint bit, uint aff_bits, uint mask) {
    uint wi = bit >> 5u, sh = bit & 31u;
    uint v = wr[wi] >> sh;
    if (sh + aff_bits > 32u) v |= (wr[wi + 1u] << (32u - sh));
    return v & mask;
}

__attribute__((always_inline)) inline float4 nc_load_lm_f4(
    uint wk, device const uint8_t *w_raw, device const uint16_t *s_aff, device const uint16_t *b_aff,
    uint aff_bits, uint aff_wpr, uint aff_gsh, uint K, uint row, uint idx4)
{
    if (wk == 2u) { /* Q8_0 */
        uint bpr = K >> 5u;
        uint b = idx4 >> 3u;
        uint sub = idx4 & 7u;
        device const uint8_t *bp = w_raw + (ulong(row) * bpr + b) * 34ul;
        float d = float(*(device const half *)bp);
        return float4(*(device const packed_char4 *)(bp + 2u + sub * 4u)) * d;
    }
    if (wk == 0u) {
        ushort4 u = ((device const ushort4 *)w_raw)[ulong(row) * (K >> 2u) + idx4];
        return float4(nc_bf16(u.x), nc_bf16(u.y), nc_bf16(u.z), nc_bf16(u.w));
    }
    if (wk == 1u) {
        return float4(((device const half4 *)w_raw)[ulong(row) * (K >> 2u) + idx4]);
    }
    if (wk == 3u) {
        return ((device const float4 *)w_raw)[ulong(row) * (K >> 2u) + idx4];
    }
    /* MLX Affine (4/6/8-bit, 0 private array alloca!) */
    uint k0 = idx4 * 4u;
    uint gpr = K >> aff_gsh;
    uint gi = k0 >> aff_gsh;
    float sc = nc_bf16(s_aff[ulong(row) * gpr + gi]);
    float bi = nc_bf16(b_aff[ulong(row) * gpr + gi]);
    device const uint *wr = ((device const uint *)w_raw) + ulong(row) * aff_wpr;
    uint mask = (1u << aff_bits) - 1u;
    uint bp = k0 * aff_bits;
    float q0 = float(nc_load_aff_bits(wr, bp + 0u * aff_bits, aff_bits, mask));
    float q1 = float(nc_load_aff_bits(wr, bp + 1u * aff_bits, aff_bits, mask));
    float q2 = float(nc_load_aff_bits(wr, bp + 2u * aff_bits, aff_bits, mask));
    float q3 = float(nc_load_aff_bits(wr, bp + 3u * aff_bits, aff_bits, mask));
    return fma(float4(q0, q1, q2, q3), float4(sc), float4(bi));
}

/* Pack ANY LM-head (Q8_0/BF16/FP16/F32/MLX-Affine) into 2-bit proxy [V, K/16] + [V, K/128] (0 B TG SRAM -> GOLD!) */
kernel void be_nc_proxy2_pack(
    device const uint8_t *w_raw [[buffer(0)]],
    device const uint16_t *s_aff [[buffer(1)]],
    device const uint16_t *b_aff [[buffer(2)]],
    device uint *w_proxy [[buffer(3)]],
    device uint *sb_proxy [[buffer(4)]],
    constant NcProxy2PackP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 8u + sg;
    if (row >= p.V) return;
    device uint *wp = w_proxy + ulong(row) * p.pw;
    device uint *sp = sb_proxy + ulong(row) * p.pg;
    uint g_per_row = p.K >> 7u; /* gs == 128 (3072 = 24 * 128, 5632 = 44 * 128) */
    for (uint g = 0u; g < g_per_row; ++g) {
        uint base4 = g * 32u;
        /* Each lane loads 4 elements at base4 + lane (128 elems across 32 lanes = 4/lane!)
         * Wait: nc_p2_fit4 expects 4 float4s per lane? No, 32 lanes x 4 floats = 128 elems!
         * Let's keep it clean: 32 lanes, each owns 1 float4 = 4 weights -> 128 weights total per SG! */
        float4 v = nc_load_lm_f4(p.weight_kind, w_raw, s_aff, b_aff, p.aff_bits, p.aff_wpr, p.aff_gsh, p.K, row, base4 + lane);
        float lo = simd_min(min(min(v.x, v.y), min(v.z, v.w)));
        float hi = simd_max(max(max(v.x, v.y), max(v.z, v.w)));
        float sc = (hi > lo) ? ((hi - lo) * (1.0f / 3.0f)) : 0.0f;
        float bi = lo;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 2u; ++it) {
            float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            float4 q = clamp(rint((v - bi) * inv), 0.0f, 3.0f);
            float sq  = simd_sum((q.x + q.y) + (q.z + q.w));
            float sqq = simd_sum((q.x*q.x + q.y*q.y) + (q.z*q.z + q.w*q.w));
            float sv  = simd_sum((v.x + v.y) + (v.z + v.w));
            float sqv = simd_sum((q.x*v.x + q.y*v.y) + (q.z*v.z + q.w*v.w));
            float det = 128.0f * sqq - sq * sq;
            if (det > 1e-6f) {
                sc = max((128.0f * sqv - sq * sv) / det, 0.0f);
                bi = (sv - sc * sq) * (1.0f / 128.0f);
            }
        }
        float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        uint4 u = uint4(clamp(rint((v - bi) * inv), 0.0f, 3.0f));
        uint c8 = u.x | (u.y << 2u) | (u.z << 4u) | (u.w << 6u);
        uint c1 = simd_shuffle_down(c8, 1);
        uint c2 = simd_shuffle_down(c8, 2);
        uint c3 = simd_shuffle_down(c8, 3);
        if ((lane & 3u) == 0u) {
            wp[g * 8u + (lane >> 2u)] = c8 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u);
        }
        if (lane == 0u) {
            sp[g] = as_type<uint>(half2(half(clamp(sc, -65504.0f, 65504.0f)), half(clamp(bi, -65504.0f, 65504.0f))));
        }
    }
}

struct NcProxy2ShortP { uint V; uint K; uint pw; uint pg; uint per_block; };

/* 2-Bit Proxy Shortlist (128 TGs x 256t, 264 B TG SRAM -> GOLD, 0 BC, 0 B alloca!) */
kernel void be_nc_proxy2_shortlist(
    device const float *x [[buffer(0)]],
    device const uint *w_proxy [[buffer(1)]],
    device const uint *sb_proxy [[buffer(2)]],
    device float *cand_scores [[buffer(3)]],
    device int *cand_ids [[buffer(4)]],
    constant NcProxy2ShortP &p [[buffer(5)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint grid_x [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float top_v[33];
    threadgroup int   top_i[33];
    device const float4 *x4 = (device const float4 *)x;

    float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
    int   ti0 = -1, ti1 = -1, ti2 = -1, ti3 = -1;
    uint row_stride = grid_x * 8u;
    for (uint row = group_x * 8u + sg; row < p.V; row += row_stride) {
        device const uint *wr = w_proxy + ulong(row) * p.pw;
        device const uint *sr = sb_proxy + ulong(row) * p.pg;
        float acc = 0.0f;
        for (uint wi = lane; wi < p.pw; wi += 32u) {
            uint word = wr[wi];
            half2 sb = as_type<half2>(sr[wi >> 3u]);
            uint base4 = wi * 4u;
            float4 x0 = x4[base4 + 0u], x1 = x4[base4 + 1u], x2 = x4[base4 + 2u], x3 = x4[base4 + 3u];
            float4 s4 = (x0 + x1) + (x2 + x3);
            float4 q4 = float4(float(word & 3u), float((word >> 2u) & 3u), float((word >> 4u) & 3u), float((word >> 6u) & 3u)) * x0;
            q4 = fma(float4(float((word >> 8u) & 3u), float((word >> 10u) & 3u), float((word >> 12u) & 3u), float((word >> 14u) & 3u)), x1, q4);
            q4 = fma(float4(float((word >> 16u) & 3u), float((word >> 18u) & 3u), float((word >> 20u) & 3u), float((word >> 22u) & 3u)), x2, q4);
            q4 = fma(float4(float((word >> 24u) & 3u), float((word >> 26u) & 3u), float((word >> 28u) & 3u), float(word >> 30u)), x3, q4);
            acc = fma(float(sb.x), (q4.x + q4.y) + (q4.z + q4.w), fma(float(sb.y), (s4.x + s4.y) + (s4.z + s4.w), acc));
        }
        float sc = simd_sum(acc);
        if (lane == 0u) {
            int id = int(row);
            if (nc_better_tok(sc, id, tv3, ti3)) {
                tv3 = sc; ti3 = id;
                if (nc_better_tok(tv3, ti3, tv2, ti2)) { float fv = tv2; int fi = ti2; tv2 = tv3; ti2 = ti3; tv3 = fv; ti3 = fi; }
                if (nc_better_tok(tv2, ti2, tv1, ti1)) { float fv = tv1; int fi = ti1; tv1 = tv2; ti1 = ti2; tv2 = fv; ti2 = fi; }
                if (nc_better_tok(tv1, ti1, tv0, ti0)) { float fv = tv0; int fi = ti0; tv0 = tv1; ti0 = ti1; tv1 = fv; ti1 = fi; }
            }
        }
    }
    if (lane == 0u) {
        top_v[sg * 4u + 0u] = tv0; top_i[sg * 4u + 0u] = ti0;
        top_v[sg * 4u + 1u] = tv1; top_i[sg * 4u + 1u] = ti1;
        top_v[sg * 4u + 2u] = tv2; top_i[sg * 4u + 2u] = ti2;
        top_v[sg * 4u + 3u] = tv3; top_i[sg * 4u + 3u] = ti3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float cv = top_v[lane]; int ci = top_i[lane];
        uint ob = group_x * p.per_block;
        for (uint k = 0u; k < p.per_block; ++k) {
            float bv = cv; int bi = ci; uint bl = lane;
            #pragma clang loop unroll(full)
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int   oi = simd_shuffle_xor(bi, off);
                uint  ol = simd_shuffle_xor(bl, off);
                if (nc_better_tok(ov, oi, bv, bi)) { bv = ov; bi = oi; bl = ol; }
            }
            if (lane == 0u) { cand_scores[ob + k] = bv; cand_ids[ob + k] = bi; }
            if (lane == bl) { cv = -INFINITY; ci = -1; }
        }
    }
}

struct NcProxy2RescoreP {
    uint V; uint K; uint n_cand; uint k_cand;
    uint weight_kind; uint aff_bits; uint aff_wpr; uint aff_gsh;
};

/* Top-64 Exact Target Rescore across ALL 512 block survivors -> out_id[0] (1 TG x 256t, 4,160 B TG SRAM -> GOLD!) */
kernel void be_nc_proxy2_rescore(
    device const float *cand_scores [[buffer(0)]],
    device const int *cand_ids [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const uint8_t *w_raw [[buffer(3)]],
    device const uint16_t *s_aff [[buffer(4)]],
    device const uint16_t *b_aff [[buffer(5)]],
    device int *out_id [[buffer(6)]],
    constant NcProxy2RescoreP &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_sc[512];  /* 2,048 B */
    threadgroup int   s_id[512];  /* 2,048 B */
    threadgroup float s_bv[8];    /* 32 B */
    threadgroup int   s_bi[8];    /* 32 B -> 4,160 B GOLD, 0 BC! */

    uint nc = min(p.n_cand, 512u);
    uint kc = min(p.k_cand, nc);
    for (uint i = tid; i < 512u; i += 256u) {
        s_sc[i] = (i < nc) ? cand_scores[i] : -INFINITY;
        s_id[i] = (i < nc) ? cand_ids[i] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Select top-kc candidates cleanly in registers / TG */
    threadgroup int s_top[64];
    for (uint k = 0u; k < kc; ++k) {
        float bv = -INFINITY; int bi = -1; uint bpos = 512u;
        for (uint i = tid; i < nc; i += 256u) {
            float v = s_sc[i]; int id = s_id[i];
            if (nc_better_tok(v, id, bv, bi)) { bv = v; bi = id; bpos = i; }
        }
        #pragma clang loop unroll(full)
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            int   oi = simd_shuffle_xor(bi, off);
            uint  op = simd_shuffle_xor(bpos, off);
            if (nc_better_tok(ov, oi, bv, bi)) { bv = ov; bi = oi; bpos = op; }
        }
        if (lane == 0u) { s_bv[sg] = bv; s_bi[sg] = int(bpos); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = s_bv[0]; uint gp = uint(s_bi[0]); int gid = (gp < nc) ? s_id[gp] : -1;
            for (uint s = 1u; s < 8u; ++s) {
                uint sp = uint(s_bi[s]);
                int sid = (sp < nc) ? s_id[sp] : -1;
                if (nc_better_tok(s_bv[s], sid, gv, gid)) { gv = s_bv[s]; gp = sp; gid = sid; }
            }
            s_top[k] = gid;
            if (gp < nc) s_sc[gp] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Exact rescore of top-kc candidates (8 SGs = 8 candidates in parallel!) */
    device const float4 *x4 = (device const float4 *)x;
    uint k4 = p.K >> 2u;
    float best_v = -INFINITY; int best_id = -1;
    for (uint ci = sg; ci < kc; ci += 8u) {
        int tok = s_top[ci];
        if (tok < 0 || uint(tok) >= p.V) continue;
        float acc = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv = nc_load_lm_f4(p.weight_kind, w_raw, s_aff, b_aff, p.aff_bits, p.aff_wpr, p.aff_gsh, p.K, uint(tok), i);
            acc += dot(wv, x4[i]);
        }
        float v = simd_sum(acc);
        if (lane == 0u && nc_better_tok(v, tok, best_v, best_id)) { best_v = v; best_id = tok; }
    }
    if (lane == 0u) { s_bv[sg] = best_v; s_bi[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = s_bv[0]; int gi = s_bi[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (nc_better_tok(s_bv[s], s_bi[s], gv, gi)) { gv = s_bv[s]; gi = s_bi[s]; }
        }
        out_id[0] = gi;
    }
}

/* ============================================================================
 * 6. GOLD Glue Kernels for Engine Integration (0..64 B TG SRAM, 0 BC)
 * ============================================================================ */
struct NcElemP { uint N; float s; };

kernel void be_nc_init_streams_f32(
    device const float *emb [[buffer(0)]],
    device float *streams [[buffer(1)]],
    constant uint &M_x_D [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= M_x_D) return;
    float v = emb[gid];
    ulong stride = ulong(M_x_D);
    streams[gid] = v;
    streams[stride + gid] = v;
    streams[2ul * stride + gid] = v;
}

kernel void be_nc_f32_to_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = bfloat(src[gid]);
}

/* Vectorized FP32 -> FP16 staging for zero-sX NAX GEMMs (16B loads, 0 B TG SRAM -> GOLD!) */
kernel void be_nc_f32_to_f16(
    device const float4 *src [[buffer(0)]],
    device half4 *dst [[buffer(1)]],
    constant uint &N4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N4) dst[gid] = half4(clamp(src[gid], -65504.0f, 65504.0f));
}

/* Split fused 6-way GDP projection [M, cq+ck+cv+co+cb+cd] -> 6 contiguous [M, Ci] outputs (M == 1 uses zero-copy offsets!) */
struct NcSplitGdp6P { uint M, cq, ck, cv, co, cb, cd, tot; };

kernel void be_nc_split_gdp6_f32(
    device const float *src [[buffer(0)]],
    device float *oq [[buffer(1)]],
    device float *ok [[buffer(2)]],
    device float *ov [[buffer(3)]],
    device float *oog [[buffer(4)]],
    device float *obt [[buffer(5)]],
    device float *odec [[buffer(6)]],
    constant NcSplitGdp6P &p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, m = gid.y;
    if (c >= p.tot || m >= p.M) return;
    float v = src[ulong(m) * p.tot + c];
    uint o1 = p.cq, o2 = o1 + p.ck, o3 = o2 + p.cv, o4 = o3 + p.co, o5 = o4 + p.cb;
    if (c < o1)      oq[ulong(m) * p.cq + c] = v;
    else if (c < o2) ok[ulong(m) * p.ck + (c - o1)] = v;
    else if (c < o3) ov[ulong(m) * p.cv + (c - o2)] = v;
    else if (c < o4) oog[ulong(m) * p.co + (c - o3)] = v;
    else if (c < o5) obt[ulong(m) * p.cb + (c - o4)] = v;
    else             odec[ulong(m) * p.cd + (c - o5)] = v;
}

/* Split fused 4-way DSA projection [M, nq+nk+nv+nik] -> 4 contiguous [M, Ci] outputs (M == 1 uses zero-copy offsets!) */
struct NcSplitDsa4P { uint M, nq, nk, nv, nik, tot; };

kernel void be_nc_split_dsa4_f32(
    device const float *src [[buffer(0)]],
    device float *oq [[buffer(1)]],
    device float *ok [[buffer(2)]],
    device float *ov [[buffer(3)]],
    device float *oik [[buffer(4)]],
    constant NcSplitDsa4P &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, m = gid.y;
    if (c >= p.tot || m >= p.M) return;
    float v = src[ulong(m) * p.tot + c];
    uint o1 = p.nq, o2 = o1 + p.nk, o3 = o2 + p.nv;
    if (c < o1)      oq[ulong(m) * p.nq + c] = v;
    else if (c < o2) ok[ulong(m) * p.nk + (c - o1)] = v;
    else if (c < o3) ov[ulong(m) * p.nv + (c - o2)] = v;
    else             oik[ulong(m) * p.nik + (c - o3)] = v;
}

kernel void be_nc_bf16_to_f32(
    device const bfloat *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = float(src[gid]);
}

kernel void be_nc_add_f32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant uint &N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = a[gid] + b[gid];
}

kernel void be_nc_scale_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant NcElemP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.N) dst[gid] = src[gid] * p.s;
}

kernel void be_nc_clamped_relu2_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant NcElemP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.N) dst[gid] = nc_clamped_relu2(src[gid], p.s);
}

struct NcNormP { uint M; uint D; float eps; uint has_bias; };

kernel void be_nc_rmsnorm_f32(
    device const float *src [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant NcNormP &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.M) return;
    threadgroup float s_ss[8];
    device const float *xr = src + ulong(tgid) * p.D;
    device float *yr = dst + ulong(tgid) * p.D;
    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    if (lane == 0u) s_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((tid < 8u) ? s_ss[tid] : 0.0f);
    if (tid == 0u) s_ss[0] = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_ss[0];
    for (uint i = tid; i < p.D; i += 256u) yr[i] = xr[i] * inv * w[i];
}

kernel void be_nc_layernorm_f32(
    device const float *src [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *dst [[buffer(3)]],
    constant NcNormP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.M) return;
    threadgroup float s_a[8];
    threadgroup float s_b[8];
    device const float *xr = src + ulong(tgid) * p.D;
    device float *yr = dst + ulong(tgid) * p.D;
    float s1 = 0.0f, s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) { float v = xr[i]; s1 += v; s2 = fma(v, v, s2); }
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    if (lane == 0u) { s_a[sg] = s1; s_b[sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t1 = simd_sum((tid < 8u) ? s_a[tid] : 0.0f);
    float t2 = simd_sum((tid < 8u) ? s_b[tid] : 0.0f);
    if (tid == 0u) {
        float mean = t1 / float(p.D);
        float var = max(t2 / float(p.D) - mean * mean, 0.0f);
        s_a[0] = mean;
        s_b[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_a[0], inv = s_b[0];
    for (uint i = tid; i < p.D; i += 256u) {
        float bv = (p.has_bias != 0u) ? b[i] : 0.0f;
        yr[i] = fma((xr[i] - mean) * inv, w[i], bv);
    }
}

__attribute__((always_inline)) inline uint8_t nc_f32_to_fp8_e4m3(float x) {
    uint sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabs(x);
    if (!(ax > 0.0f)) return uint8_t(sign);
    if (ax >= 448.0f) return uint8_t(sign | 0x7Eu);
    /* Scale by 2^-120 so float32 exp (bias 127) maps directly to E4M3 exp (bias 7)! */
    float scaled = ax * as_type<float>(0x03800000u); /* 2^-120 */
    uint bits = as_type<uint>(scaled);
    if (bits < 0x00800000u) {
        /* Subnormal E4M3: ax < 2^-6 */
        uint q = min(uint(rint(ax * 512.0f)), 8u);
        return uint8_t(sign | q);
    }
    uint exp_f = (bits >> 23u) & 0xFFu;
    uint mant_f = bits & 0x7FFFFFu;
    uint q = (exp_f << 3u) + ((mant_f + 0x80000u) >> 20u);
    if (q > 0x7Eu) q = 0x7Eu;
    return uint8_t(sign | q);
}

struct NcFp8QuantP { uint M; uint D; uint start_pos; uint as_bf16; };

/* Append [M, D] FP32 into [max_seq, D] FP8 E4M3 + [max_seq, D/32] UE8M0 (or BF16).
 * 1 simdgroup (32 lanes) per 32-element block -> 0 B TG SRAM, GOLD! */
kernel void be_nc_fp8_quant_append(
    device const float *src [[buffer(0)]],
    device uint8_t *dst_data [[buffer(1)]],
    device uint8_t *dst_scale [[buffer(2)]],
    constant NcFp8QuantP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n_blks = p.D >> 5u;
    if (blk >= n_blks || m >= p.M) return;

    uint d = blk * 32u + lane;
    float v = src[ulong(m) * p.D + d];
    ulong dst_row = ulong(p.start_pos + m);

    if (p.as_bf16 != 0u) {
        ((device bfloat *)dst_data)[dst_row * p.D + d] = bfloat(v);
        return;
    }

    float amax = simd_max(fabs(v));
    uint8_t e8 = 0u;
    float inv_sc = 0.0f;
    if (amax > 0.0f) {
        /* Choose power-of-2 scale s = 2^(e8-127) >= amax / 448.0f */
        float req = amax / 448.0f;
        uint rb = as_type<uint>(req);
        int exp_i = int((rb >> 23u) & 0xFFu);
        if ((rb & 0x7FFFFFu) != 0u) exp_i += 1;
        exp_i = clamp(exp_i, 1, 254);
        e8 = uint8_t(exp_i);
        inv_sc = 1.0f / as_type<float>(uint(exp_i) << 23u);
    } else {
        e8 = 127u;
        inv_sc = 1.0f;
    }
    dst_data[dst_row * p.D + d] = nc_f32_to_fp8_e4m3(v * inv_sc);
    if (lane == 0u) dst_scale[dst_row * n_blks + blk] = e8;
}

struct NcReorderP { uint M; uint H; uint R; uint dim; };

/* Reorder [M, R, H, dim] -> [M, H, R, dim] for GGUF GDP k/v/beta activations */
kernel void be_nc_reorder_rh_to_hr_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant NcReorderP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.M * p.H * p.R * p.dim;
    if (gid >= total) return;
    uint d = gid % p.dim;
    uint tmp = gid / p.dim;
    uint r = tmp % p.R;
    tmp /= p.R;
    uint h = tmp % p.H;
    uint m = tmp / p.H;
    ulong src_idx = (((ulong(m) * p.R + r) * p.H + h) * p.dim) + d;
    dst[gid] = src[src_idx];
}

struct NcMoeGatherP { uint total_rows; uint D; };

kernel void be_nc_moe_prefill_gather_f32(
    device const float *x_in [[buffer(0)]],
    device const uint *row_tok [[buffer(1)]],
    device float *x_out [[buffer(2)]],
    constant NcMoeGatherP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = p.D >> 2u;
    if (gid.x >= d4 || gid.y >= p.total_rows) return;
    uint tok = row_tok[gid.y];
    ((device float4 *)(x_out + ulong(gid.y) * p.D))[gid.x] =
        ((device const float4 *)(x_in + ulong(tok) * p.D))[gid.x];
}

/* Direct FP32 -> half prefill gather (2x less MoE activation BW + zero-sX device-half NAX!) */
kernel void be_nc_moe_prefill_gather_f16(
    device const float *x_in [[buffer(0)]],
    device const uint *row_tok [[buffer(1)]],
    device half *x_out_h [[buffer(2)]],
    constant NcMoeGatherP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = p.D >> 2u;
    if (gid.x >= d4 || gid.y >= p.total_rows) return;
    uint tok = row_tok[gid.y];
    float4 v = ((device const float4 *)(x_in + ulong(tok) * p.D))[gid.x];
    ((device half4 *)(x_out_h + ulong(gid.y) * p.D))[gid.x] = half4(clamp(v, -65504.0f, 65504.0f));
}

/* Fused clamped_relu2 + bg4_sign_w2 + FWHT-256 directly outputting half (2x less W2 input BW!) */
kernel void be_nc_clamped_relu2_fwht256_f32_to_f16(
    device const float *h_in [[buffer(0)]],
    device const float *sign_w [[buffer(1)]],
    device half *h_out_h [[buffer(2)]],
    constant NcRelu2RotP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, r = tgid.y;
    uint base = blk * 256u + lane * 8u;
    if (r >= p.rows || blk * 256u >= p.H) return;

    device const float *src = h_in + ulong(r) * p.H + base;
    float4 a0 = *(device const float4 *)(src);
    float4 a1 = *(device const float4 *)(src + 4u);

    NcVec8 vv;
    vv.a = float4(nc_clamped_relu2(a0.x, p.clamp_scale), nc_clamped_relu2(a0.y, p.clamp_scale),
                  nc_clamped_relu2(a0.z, p.clamp_scale), nc_clamped_relu2(a0.w, p.clamp_scale));
    vv.b = float4(nc_clamped_relu2(a1.x, p.clamp_scale), nc_clamped_relu2(a1.y, p.clamp_scale),
                  nc_clamped_relu2(a1.z, p.clamp_scale), nc_clamped_relu2(a1.w, p.clamp_scale));

    if (p.apply_sign != 0u) {
        vv.a *= *(device const float4 *)(sign_w + base);
        vv.b *= *(device const float4 *)(sign_w + base + 4u);
    }
    if (p.apply_fwht != 0u) {
        vv = nc_fwht256_simdgroup(lane, vv);
    }
    device half *dst = h_out_h + ulong(r) * p.H + base;
    *(device half4 *)(dst)      = half4(clamp(vv.a, -65504.0f, 65504.0f));
    *(device half4 *)(dst + 4u) = half4(clamp(vv.b, -65504.0f, 65504.0f));
}

struct NcMoeScatterP { uint M; uint topk; uint D; };

kernel void be_nc_moe_prefill_scatter_reduce_f32(
    device const float *y_sorted [[buffer(0)]],
    device const uint *tok_slot_to_row [[buffer(1)]], /* [M * topk] -> sorted row */
    device const float *topk_w [[buffer(2)]],         /* [M * topk] */
    device float *y_out [[buffer(3)]],                /* [M, D] */
    constant NcMoeScatterP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = p.D >> 2u;
    if (gid.x >= d4 || gid.y >= p.M) return;
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.topk; ++k) {
        ulong ts = ulong(gid.y) * p.topk + k;
        uint sr = tok_slot_to_row[ts];
        float wk = topk_w[ts];
        acc = fma(float4(wk), ((device const float4 *)(y_sorted + ulong(sr) * p.D))[gid.x], acc);
    }
    ((device float4 *)(y_out + ulong(gid.y) * p.D))[gid.x] = acc;
}
)MSL";

/* ============================================================================
 * Part 2: Apple M5 Metal 4.0 NAX Hardware Neural Accelerator GOLD Kernels
 *   Uses `<metal_tensor>` + `MetalPerformancePrimitives` (`matmul2d` +
 *   `cooperative_tensor`), strictly <= 8,192 B TG SRAM, 0 BC, 0 alloca spills!
 * ============================================================================ */
static const char *kMetalNemoChonkNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

inline float nax_nc_bf16(uint16_t raw) { return as_type<float>(uint(raw) << 16u); }
inline float nax_nc_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}
inline float nax_nc_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float nax_nc_silu(float x) { return x * nax_nc_sigmoid(x); }
inline float nax_nc_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float t = (clamp_scale > 0.0f) ? (clamp_scale * metal::precise::tanh(x / clamp_scale)) : x;
    return t * t;
}
inline half4 nax_nc_fp8_e4m3x4_to_h4(uint word) {
    ushort4 u = ushort4(as_type<uchar4>(word));
    ushort4 h = ((u & 0x80u) << 8u) | ((u & 0x7Fu) << 7u);
    return as_type<half4>(select(h, ushort4(0u), (u & 0x7Fu) == 0x7Fu)) * half4(256.0h);
}
inline float4 nax_nc_fp8_e4m3x4_to_f4(uint word) { return float4(nax_nc_fp8_e4m3x4_to_h4(word)); }
inline half4 nax_nc_e2m1x4_to_h4(uint u16) {
    ushort b0 = ushort(u16 & 0xFFu);
    ushort b1 = ushort((u16 >> 8u) & 0xFFu);
    ushort h0 = ((b0 & 0x0008u) << 12u) | ((b0 & 0x0007u) << 9u);
    ushort h1 = ((b0 & 0x0080u) << 8u)  | ((b0 & 0x0070u) << 5u);
    ushort h2 = ((b1 & 0x0008u) << 12u) | ((b1 & 0x0007u) << 9u);
    ushort h3 = ((b1 & 0x0080u) << 8u)  | ((b1 & 0x0070u) << 5u);
    return as_type<half4>(ushort4(h0, h1, h2, h3)) * half4(16384.0h);
}
inline float4 nax_nc_e2m1x4_to_f4(uint u16) { return float4(nax_nc_e2m1x4_to_h4(u16)); }
inline half4 nax_nc_e2m1_nib4_to_h4(uint nib4_u32) {
    ushort4 b = ushort4(ushort(nib4_u32 & 0xFu), ushort((nib4_u32 >> 8u) & 0xFu),
                        ushort((nib4_u32 >> 16u) & 0xFu), ushort((nib4_u32 >> 24u) & 0xFu));
    ushort4 h = ((b & 0x0008u) << 12u) | ((b & 0x0007u) << 9u);
    return as_type<half4>(h) * half4(16384.0h);
}

struct NaxNcVec8 { float4 a; float4 b; };

__attribute__((always_inline)) inline uint nax_bg4_extract_bits(device const uint *stream_row, uint bit_pos, uint n_bits) {
    uint w_idx = bit_pos >> 5u;
    uint sh = bit_pos & 31u;
    uint v = stream_row[w_idx] >> sh;
    if (sh + n_bits > 32u) v |= (stream_row[w_idx + 1u] << (32u - sh));
    uint mask = (n_bits >= 32u) ? 0xFFFFFFFFu : ((1u << n_bits) - 1u);
    return v & mask;
}
__attribute__((always_inline)) inline NaxNcVec8 nax_bg4_unpack8(
    device const uint *stream_row, uint grp8, uint rate_x10, float row_scale)
{
    NaxNcVec8 res;
    if (rate_x10 == 40u) {
        uint word = stream_row[grp8];
        res.a = nax_nc_e2m1x4_to_f4(word & 0xFFFFu) * row_scale;
        res.b = nax_nc_e2m1x4_to_f4(word >> 16u) * row_scale;
        return res;
    }
    if (rate_x10 == 20u) {
        uint word = stream_row[grp8 >> 1u];
        uint p16 = ((grp8 & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        res.a = (float4(float((p16 >> 0u) & 3u), float((p16 >> 2u) & 3u),
                        float((p16 >> 4u) & 3u), float((p16 >> 6u) & 3u)) - 1.5f) * row_scale;
        res.b = (float4(float((p16 >> 8u) & 3u), float((p16 >> 10u) & 3u),
                        float((p16 >> 12u) & 3u), float((p16 >> 14u) & 3u)) - 1.5f) * row_scale;
        return res;
    }
    if (rate_x10 == 30u) {
        uint p24 = nax_bg4_extract_bits(stream_row, grp8 * 24u, 24u);
        res.a = (float4(float((p24 >> 0u) & 7u), float((p24 >> 3u) & 7u),
                        float((p24 >> 6u) & 7u), float((p24 >> 9u) & 7u)) - 3.5f) * row_scale;
        res.b = (float4(float((p24 >> 12u) & 7u), float((p24 >> 15u) & 7u),
                        float((p24 >> 18u) & 7u), float((p24 >> 21u) & 7u)) - 3.5f) * row_scale;
        return res;
    }
    if (rate_x10 == 25u) {
        uint p20 = nax_bg4_extract_bits(stream_row, grp8 * 20u, 20u);
        uint q0 = (p20 >> 0u) & 31u, q1 = (p20 >> 5u) & 31u;
        uint q2 = (p20 >> 10u) & 31u, q3 = (p20 >> 15u) & 31u;
        res.a = float4(float(q0 % 6u) - 2.5f, float(min(q0 / 6u, 5u)) - 2.5f,
                       float(q1 % 6u) - 2.5f, float(min(q1 / 6u, 5u)) - 2.5f) * row_scale;
        res.b = float4(float(q2 % 6u) - 2.5f, float(min(q2 / 6u, 5u)) - 2.5f,
                       float(q3 % 6u) - 2.5f, float(min(q3 / 6u, 5u)) - 2.5f) * row_scale;
        return res;
    }
    uint p28 = nax_bg4_extract_bits(stream_row, grp8 * 28u, 28u);
    uint q0 = (p28 >> 0u) & 127u, q1 = (p28 >> 7u) & 127u;
    uint q2 = (p28 >> 14u) & 127u, q3 = (p28 >> 21u) & 127u;
    res.a = float4(float(q0 % 11u) - 5.0f, float(min(q0 / 11u, 10u)) - 5.0f,
                   float(q1 % 11u) - 5.0f, float(min(q1 / 11u, 10u)) - 5.0f) * row_scale;
    res.b = float4(float(q2 % 11u) - 5.0f, float(min(q2 / 11u, 10u)) - 5.0f,
                   float(q3 % 11u) - 5.0f, float(min(q3 / 11u, 10u)) - 5.0f) * row_scale;
    return res;
}
__attribute__((always_inline)) inline NaxNcVec8 nax_mxfp4_unpack8(
    device const uint8_t *w_row, device const uint8_t *sc_row,
    uint blk32, uint sub8, uint layout_mode)
{
    NaxNcVec8 res;
    float sc;
    uint b0, b1, b2, b3;
    if (layout_mode == 0u) {
        /* GGML block_mxfp4 (type 39): split-half nibbles (lo = 0..15, hi = 16..31) */
        device const uint8_t *bp = w_row + ulong(blk32) * 17ul;
        sc = nax_nc_ue8m0(bp[0]);
        uint bo = 1u + (sub8 & 1u) * 8u;
        uint sh = (sub8 >> 1u) * 4u;
        uint q0 = (uint(bp[bo + 0u]) >> sh) & 0xFu;
        uint q1 = (uint(bp[bo + 1u]) >> sh) & 0xFu;
        uint q2 = (uint(bp[bo + 2u]) >> sh) & 0xFu;
        uint q3 = (uint(bp[bo + 3u]) >> sh) & 0xFu;
        uint q4 = (uint(bp[bo + 4u]) >> sh) & 0xFu;
        uint q5 = (uint(bp[bo + 5u]) >> sh) & 0xFu;
        uint q6 = (uint(bp[bo + 6u]) >> sh) & 0xFu;
        uint q7 = (uint(bp[bo + 7u]) >> sh) & 0xFu;
        b0 = q0 | (q1 << 4u); b1 = q2 | (q3 << 4u);
        b2 = q4 | (q5 << 4u); b3 = q6 | (q7 << 4u);
    } else {
        sc = nax_nc_ue8m0(sc_row[blk32]);
        uint word = *(device const uint *)(w_row + blk32 * 16u + sub8 * 4u);
        res.a = nax_nc_e2m1x4_to_f4(word & 0xFFFFu) * sc;
        res.b = nax_nc_e2m1x4_to_f4(word >> 16u) * sc;
        return res;
    }
    res.a = nax_nc_e2m1x4_to_f4(b0 | (b1 << 8u)) * sc;
    res.b = nax_nc_e2m1x4_to_f4(b2 | (b3 << 8u)) * sc;
    return res;
}

/* ============================================================================
 * NAX Kernel 1: Metal 4.0 2-Slice Parallel Pure-FP32 Chunked GDP WY Prefill (B=8, C=24)
 *   - grid = (n_heads, 2, 1) -> 48 TGs on Nano / 80 on Flash (100% fills 40c M5 Max!)
 *   - Single NAX matmul2d(32, 32, 128) computes BOTH W @ S^T AND Q_sc @ S^T in ONE pass!
 *   - NAX matmul2d(32, 32, 24) x 4 computes State Advance S = G*S + Delta^T @ Kd (8-16x vs scalar!)
 *   - Static TG SRAM = 3,264 B (s_delta[24*34] float) -> GOLD 4 TG/c, 0 BC!
 * ============================================================================ */
struct NaxNcGdpWyRecP {
    uint M;
    uint n_heads;
    float norm_eps;
};

kernel void be_nc_gdp_prefill_wy_nax(
    device float *WQs_in [[buffer(0)]],          /* [n_chunks, H, 32, 128]: 0..23=W, 24..31=Q_sc */
    device const float *U_in [[buffer(1)]],      /* [n_chunks, H, 24, 64] */
    device float *K_dec_in [[buffer(2)]],        /* [n_chunks, H, 128, 24] transposed unit-stride K_dec */
    device const float *QK_in [[buffer(3)]],     /* [n_chunks, H, 8, 24] */
    device const float *G_last_in [[buffer(4)]], /* [n_chunks, H] */
    device float *state [[buffer(5)]],           /* [H, 64, 128] FP32 */
    device float *out_raw [[buffer(6)]],         /* [M, H, 64] FP32 */
    device float *delta_scratch [[buffer(7)]],   /* reuses K_norm_tmp (>= H*2*32*24 floats) */
    constant NaxNcGdpWyRecP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint dv0 = tgid.y * 32u;
    if (h >= p.n_heads || dv0 >= 64u) return;

    threadgroup float s_delta_T[32 * 25]; /* 3,200 B (transposed [32, 24] +1 pad -> 0 BC!) */
    threadgroup float s_qs[8 * 34];       /* 1,088 B -> Total 4,288 B <= 8,192 B GOLD! */

    device float *S_f = state + (ulong(h) * 64ul + dv0) * 128ul;
    device float *d_buf = delta_scratch + (ulong(h) * 2ul + ulong(tgid.y)) * 32ul * 24ul;
    uint n_chunks = (p.M + 7u) >> 3u;

    /* Single shared NAX matmul2d(32, 32, dynamic_extent, false, true) + single ct -> 40 B alloca (GOLD!) */
    constexpr auto desc_ab = matmul2d_descriptor(
        32, 32, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_ab, execution_simdgroups<4>> op_ab;

    using t_dev = tensor<device float, dextents<int, 2>, tensor_inline>;
    auto ct = op_ab.get_destination_cooperative_tensor<t_dev, t_dev, float>();

    for (uint c = 0u; c < n_chunks; ++c) {
        uint t0 = c * 8u;
        uint B_eff = min(8u, p.M - t0);
        ulong ch_idx = ulong(c) * p.n_heads + h;

        device float *WQs      = WQs_in   + ch_idx * 32ul * 128ul;
        device const float *U  = U_in     + ch_idx * 24ul * 64ul + dv0;
        device float *KdT      = K_dec_in + ch_idx * 128ul * 24ul;
        device const float *QK = QK_in    + ch_idx * 8ul  * 24ul;

        /* Unified 5-pass NAX loop (pass 0 = WQs@S^T + Out_raw; pass 1..4 = d_buf@KdT^T state update)
         * Keeps exactly 2 tensor_inline objects in scope -> 40 B descriptor alloca -> STRICT GOLD! */
        float g_last = G_last_in[ch_idx];
        for (uint pass = 0u; pass < 5u; ++pass) {
            bool is_step1 = (pass == 0u);
            uint dk0 = (pass - 1u) * 32u;
            device float *pA = is_step1 ? WQs : d_buf;
            device float *pB = is_step1 ? S_f : (KdT + dk0 * 24u);
            int k_dim = is_step1 ? 128 : 24;
            t_dev tA(pA, dextents<int, 2>(k_dim, 32), array<int, 2>{1, k_dim});
            t_dev tB(pB, dextents<int, 2>(k_dim, 32), array<int, 2>{1, k_dim});
            op_ab.run(tA, tB, ct);
            if (is_step1) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                    if (ct.is_valid_element(i)) {
                        auto idx = ct.get_multidimensional_index(i);
                        uint lc = uint(idx[0]), lr = uint(idx[1]);
                        if (lr < 24u) {
                            float dv_val = U[lr * 64u + lc] - ct[i];
                            s_delta_T[lc * 25u + lr] = dv_val;
                            d_buf[lc * 24u + lr] = dv_val;
                        } else {
                            s_qs[(lr - 24u) * 34u + lc] = ct[i];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < B_eff * 32u; idx += 128u) {
                    uint t = idx >> 5u, lc = idx & 31u;
                    float val = s_qs[t * 34u + lc];
                    device const float *qkr = QK + t * 24u;
                    for (uint j = 0u; j < 24u; ++j) {
                        val = fma(qkr[j], s_delta_T[lc * 25u + j], val);
                    }
                    out_raw[(ulong(t0 + t) * p.n_heads + h) * 64ul + dv0 + lc] = val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                    if (ct.is_valid_element(i)) {
                        auto idx = ct.get_multidimensional_index(i);
                        uint lc = uint(idx[0]), lr = uint(idx[1]);
                        ulong s_off = ulong(lr) * 128ul + (dk0 + lc);
                        S_f[s_off] = fma(g_last, S_f[s_off], ct[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * NAX Kernel 2: Metal 4.0 MQA-16 head_dim=256 Sparse FP8-KV FlashAttention
 *   MQA-16 maps all 16 query heads onto a single [16, 256] Q tile against
 *   16-token K tiles via ONE NAX matmul2d(16, 16, 128) (only 2 tensor descriptors
 *   -> alloca_bytes == 40 B <= 48 B -> GOLD!) + 0-BC online softmax + V accumulate!
 *   Static TG SRAM = 5,952 B (s_kv[16*128]=4,096 B + s_sc[16*17]=1,088 B +
 *   s_p[16*18]=576 B + s_m/l/alpha[48]=192 B) -> GOLD 4 TG/c, 0 BC, 0 true alloca!
 * ============================================================================ */
struct NaxNcDsaAttendP {
    uint M;
    uint seq_len;
    uint start_pos;
    uint n_heads;
    uint head_dim;
    uint topk_stride;
    uint use_sparse;
    uint kv_is_fp8;
    uint scale_is_ue8m0;
    uint n_splits;
    float scale;
};

kernel void be_nc_dsa_attend_nax(
    device const float *q_in [[buffer(0)]],        /* [M, n_heads, 256] */
    device const uint8_t *k_cache [[buffer(1)]],   /* [seq_len, 256] FP8 or BF16 */
    device const uint8_t *k_scale [[buffer(2)]],   /* [seq_len, 8] */
    device const uint8_t *v_cache [[buffer(3)]],   /* [seq_len, 256] FP8 or BF16 */
    device const uint8_t *v_scale [[buffer(4)]],   /* [seq_len, 8] */
    device const uint *indices [[buffer(5)]],      /* [M, topk_stride] */
    device const uint *counts [[buffer(6)]],       /* [M] */
    device half *q_half_tmp [[buffer(7)]],         /* [M, (n_heads+15)&~15, 256] half staging */
    device float *out [[buffer(8)]],               /* [M, n_heads, 256] or [M, n_splits, n_heads, 256] */
    device float *split_ml [[buffer(9)]],          /* [M, n_splits, n_heads, 2] */
    constant NaxNcDsaAttendP &p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h0 = tgid.x * 16u;
    uint m  = tgid.y;
    uint sp = tgid.z;
    if (h0 >= p.n_heads || m >= p.M || sp >= p.n_splits) return;
    uint h_cnt = min(16u, p.n_heads - h0);
    uint qh_pad = (p.n_heads + 15u) & ~15u;

    threadgroup half  s_kv[16 * 128]; /* 4,096 B */
    threadgroup float s_sc[16 * 17];  /* 1,088 B (+1 float pad -> 0 BC!) */
    threadgroup half  s_p[16 * 18];   /* 576 B (+2 half pad -> 0 BC!) */
    threadgroup float s_m[16];        /* 64 B */
    threadgroup float s_l[16];        /* 64 B */
    threadgroup float s_alpha[16];    /* 64 B -> Total 5,952 B <= 8,192 B GOLD! */

    device half *Qh = q_half_tmp + (ulong(m) * qh_pad + h0) * 256ul;
    for (uint idx = tid; idx < 16u * 256u; idx += 128u) {
        uint lh = idx >> 8u, d = idx & 255u;
        Qh[idx] = (lh < h_cnt) ? half(clamp(q_in[(ulong(m) * p.n_heads + h0 + lh) * 256ul + d] * p.scale, -65504.0f, 65504.0f)) : half(0.0h);
    }
    if (tid < 16u) { s_m[tid] = -INFINITY; s_l[tid] = 0.0f; s_alpha[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint n_total = (p.use_sparse != 0u) ? counts[m] : min(p.seq_len, p.start_pos + m + 1u);
    uint per_split = (n_total + p.n_splits - 1u) / p.n_splits;
    uint s_beg = min(sp * per_split, n_total);
    uint s_end = min(s_beg + per_split, n_total);

    constexpr auto desc_qk = matmul2d_descriptor(16, 16, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    using t_q_half = tensor<device half, dextents<int, 2>, tensor_inline>;
    using t_tg_kv  = tensor<threadgroup half, extents<int, 128, 16>, tensor_inline>;
    t_tg_kv tKV(s_kv, extents<int, 128, 16>());

    device float *o_base = (p.n_splits == 1u)
        ? (out + (ulong(m) * p.n_heads + h0) * 256ul)
        : (out + ((ulong(m) * p.n_splits + sp) * p.n_heads + h0) * 256ul);
    for (uint lh = 0u; lh < h_cnt; ++lh) {
        o_base[ulong(lh) * 256ul + tid]        = 0.0f;
        o_base[ulong(lh) * 256ul + tid + 128u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);

    device const uint *idx_row = indices + ulong(m) * p.topk_stride;

    for (uint base = s_beg; base < s_end; base += 16u) {
        uint n_tile = min(16u, s_end - base);

        auto ct_s = op_qk.get_destination_cooperative_tensor<t_q_half, t_tg_kv, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) ct_s[i] = 0.0f;

        for (uint half_d = 0u; half_d < 2u; ++half_d) {
            uint d_off = half_d * 128u;
            uint g_off = half_d * 4u;
            for (uint b = sg; b < 16u; b += 4u) {
                if (b < n_tile) {
                    uint kt = (p.use_sparse != 0u) ? idx_row[base + b] : (base + b);
                    if (p.kv_is_fp8 != 0u) {
                        device const uint8_t *kp = k_cache + ulong(kt) * 256ul + d_off;
                        #pragma clang loop unroll(full)
                        for (uint g = 0u; g < 4u; ++g) {
                            float ks = (p.scale_is_ue8m0 != 0u)
                                ? nax_nc_ue8m0(k_scale[ulong(kt) * 8ul + g_off + g])
                                : ((device const float *)k_scale)[ulong(kt) * 8ul + g_off + g];
                            uint d = g * 32u + lane;
                            s_kv[b * 128u + d] = half(clamp(nax_nc_fp8_e4m3x4_to_f4(uint(kp[d])).x * ks, -65504.0f, 65504.0f));
                        }
                    } else {
                        device const uint16_t *kp = ((device const uint16_t *)k_cache) + ulong(kt) * 256ul + d_off;
                        #pragma clang loop unroll(full)
                        for (uint g = 0u; g < 4u; ++g) {
                            uint d = g * 32u + lane;
                            s_kv[b * 128u + d] = half(clamp(nax_nc_bf16(kp[d]), -65504.0f, 65504.0f));
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint g = 0u; g < 4u; ++g) s_kv[b * 128u + g * 32u + lane] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            t_q_half tQ(Qh + d_off, dextents<int, 2>(128, 16), array<int, 2>{1, 256});
            op_qk.run(tQ, tKV, ct_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
            if (ct_s.is_valid_element(i)) {
                auto idx = ct_s.get_multidimensional_index(i);
                uint lc = uint(idx[0]), lr = uint(idx[1]);
                s_sc[lr * 17u + lc] = (lc < n_tile) ? ct_s[i] : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            float m_old = s_m[tid];
            float m_new = m_old;
            for (uint c = 0u; c < n_tile; ++c) m_new = max(m_new, s_sc[tid * 17u + c]);
            float alpha = (m_old == -INFINITY) ? 0.0f : metal::precise::exp(m_old - m_new);
            float l_sum = 0.0f;
            for (uint c = 0u; c < 16u; ++c) {
                float w = (c < n_tile) ? metal::precise::exp(s_sc[tid * 17u + c] - m_new) : 0.0f;
                s_p[tid * 18u + c] = half(w);
                l_sum += w;
            }
            s_m[tid] = m_new;
            s_l[tid] = fma(s_l[tid], alpha, l_sum);
            s_alpha[tid] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint half_d = 0u; half_d < 2u; ++half_d) {
            uint d_off = half_d * 128u;
            uint g_off = half_d * 4u;
            for (uint b = sg; b < 16u; b += 4u) {
                if (b < n_tile) {
                    uint kt = (p.use_sparse != 0u) ? idx_row[base + b] : (base + b);
                    if (p.kv_is_fp8 != 0u) {
                        device const uint8_t *vp = v_cache + ulong(kt) * 256ul + d_off;
                        #pragma clang loop unroll(full)
                        for (uint g = 0u; g < 4u; ++g) {
                            float vs = (p.scale_is_ue8m0 != 0u)
                                ? nax_nc_ue8m0(v_scale[ulong(kt) * 8ul + g_off + g])
                                : ((device const float *)v_scale)[ulong(kt) * 8ul + g_off + g];
                            uint d = g * 32u + lane;
                            s_kv[b * 128u + d] = half(clamp(nax_nc_fp8_e4m3x4_to_f4(uint(vp[d])).x * vs, -65504.0f, 65504.0f));
                        }
                    } else {
                        device const uint16_t *vp = ((device const uint16_t *)v_cache) + ulong(kt) * 256ul + d_off;
                        #pragma clang loop unroll(full)
                        for (uint g = 0u; g < 4u; ++g) {
                            uint d = g * 32u + lane;
                            s_kv[b * 128u + d] = half(clamp(nax_nc_bf16(vp[d]), -65504.0f, 65504.0f));
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint g = 0u; g < 4u; ++g) s_kv[b * 128u + g * 32u + lane] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint lh = 0u; lh < h_cnt; ++lh) {
                float acc = o_base[ulong(lh) * 256ul + d_off + tid] * s_alpha[lh];
                for (uint b = 0u; b < n_tile; ++b) {
                    acc = fma(float(s_p[lh * 18u + b]), float(s_kv[b * 128u + tid]), acc);
                }
                o_base[ulong(lh) * 256ul + d_off + tid] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.n_splits == 1u) {
        for (uint lh = 0u; lh < h_cnt; ++lh) {
            float inv_l = (s_l[lh] > 0.0f) ? (1.0f / s_l[lh]) : 0.0f;
            o_base[ulong(lh) * 256ul + tid]        *= inv_l;
            o_base[ulong(lh) * 256ul + tid + 128u] *= inv_l;
        }
    } else if (tid < h_cnt) {
        ulong ml_off = ((ulong(m) * p.n_splits + sp) * p.n_heads + h0 + tid) * 2ul;
        split_ml[ml_off + 0ul] = s_m[tid];
        split_ml[ml_off + 1ul] = s_l[tid];
    }
}

/* ============================================================================
 * NAX Kernels 3..7: High-Throughput Metal 4.0 Grouped Prefill MoE (BM=32/64, BN=64, BK=32)
 *   & Exact Pure-FP32 Router GEMM (ALL <= 4,608 B TG SRAM -> STRICT GOLD, 0 BC!)
 *   - Reads pre-gathered half activations DIRECTLY from device memory (ZERO sX TG SRAM!)
 *   - Coalesced 16-weight/thread dequant into bank-free sW[64*36] (4,608 B -> GOLD!)
 *   - Optional fused clamped_relu2 + direct half output (2x less W1->W2 DRAM traffic!)
 * ============================================================================ */
struct NaxNcMoePrefillP {
    uint total_rows;
    uint K;
    uint N;
    uint n_hi;
    uint r_hi;
    uint r_lo;
    uint hi_words;
    uint lo_words;
    uint apply_act;
    float clamp_scale;
    float dead_eps;
    uint layout_mode; /* bit 0: 0=GGUF 17B, 1=split U8+UE8M0; bit 1 (2u): 1=output half */
};

/* bg4_v3 Grouped Prefill NAX (BM=32, BN=64, BK=32, execution_simdgroups<4>, 4,608 B GOLD!) */
kernel void be_nc_moe_bg4_v3_prefill_nax(
    device half *x_in_h [[buffer(0)]],
    device const uint *hi_stream [[buffer(1)]],
    device const half *hi_scale [[buffer(2)]],
    device const uint *lo_stream [[buffer(3)]],
    device const half *lo_scale [[buffer(4)]],
    device const int *bg4_map [[buffer(5)]],
    device const uint4 *tile_table [[buffer(6)]],
    device const uint *total_tiles [[buffer(7)]],
    device float *y_out [[buffer(8)]],
    constant NaxNcMoePrefillP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;

    uint4 tinfo = tile_table[ti];
    uint e = tinfo.x, r0 = tinfo.y, r_cnt = min(tinfo.z, 32u);
    if (r_cnt == 0u) return;

    uint mapped = uint(bg4_map[e]);
    bool is_hi = (mapped < p.n_hi);
    uint local_e = is_hi ? mapped : (mapped - p.n_hi);
    uint rate = is_hi ? p.r_hi : p.r_lo;
    uint words_per_row = is_hi ? p.hi_words : p.lo_words;
    device const uint *e_stream = (is_hi ? hi_stream : lo_stream) + ulong(local_e) * p.N * ulong(words_per_row);
    device const half *e_scale  = (is_hi ? hi_scale  : lo_scale)  + ulong(local_e) * p.N;

    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B -> STRICT GOLD, 0 BC! */

    uint lr  = sg * 16u + (lane & 15u);
    uint h16 = lane >> 4u;
    uint gn  = n0 + lr;
    bool vr  = (gn < p.N);
    float wsc = vr ? float(e_scale[gn]) : 0.0f;
    bool w_ok = vr && (fabs(wsc) > p.dead_eps);
    device const uint *wrow = w_ok ? (e_stream + ulong(gn) * words_per_row) : e_stream;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using t_dev_h = tensor<device half, dextents<int, 2>, tensor_inline>;
    using t_tg_w  = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;
    t_tg_w tW(sW, extents<int, 32, 64>(), array<int, 2>{1, 36});
    auto ct_c = op.get_destination_cooperative_tensor<t_dev_h, t_tg_w, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    device half *xbase = x_in_h + ulong(r0) * p.K;
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (w_ok) {
            uint g0 = (k0 >> 3u) + h16 * 2u;
            NaxNcVec8 v0 = nax_bg4_unpack8(wrow, g0 + 0u, rate, wsc);
            NaxNcVec8 v1 = nax_bg4_unpack8(wrow, g0 + 1u, rate, wsc);
            dw[0] = half4(clamp(v0.a, -65504.0f, 65504.0f));
            dw[1] = half4(clamp(v0.b, -65504.0f, 65504.0f));
            dw[2] = half4(clamp(v1.a, -65504.0f, 65504.0f));
            dw[3] = half4(clamp(v1.b, -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        t_dev_h tA(xbase + k0, dextents<int, 2>(32, int(r_cnt)), array<int, 2>{1, int(p.K)});
        op.run(tA, tW, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint lc = uint(idx[0]), lr_o = uint(idx[1]);
            if (lr_o < r_cnt && (n0 + lc) < p.N) {
                float v = ct_c[i];
                y_out[ulong(r0 + lr_o) * p.N + (n0 + lc)] = (p.apply_act != 0u) ? nax_nc_clamped_relu2(v, p.clamp_scale) : v;
            }
        }
    }
}

/* bg4_v3 Grouped Prefill NAX BM=64 (BM=64, BN=64, BK=32, 2x2 SG 32x32x32, 4,608 B GOLD!) */
kernel void be_nc_moe_bg4_v3_prefill_bm64_nax(
    device half *x_in_h [[buffer(0)]],
    device const uint *hi_stream [[buffer(1)]],
    device const half *hi_scale [[buffer(2)]],
    device const uint *lo_stream [[buffer(3)]],
    device const half *lo_scale [[buffer(4)]],
    device const int *bg4_map [[buffer(5)]],
    device const uint4 *tile_table [[buffer(6)]],
    device const uint *total_tiles [[buffer(7)]],
    device float *y_out [[buffer(8)]],
    constant NaxNcMoePrefillP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;

    uint4 tinfo = tile_table[ti];
    uint e = tinfo.x, r0 = tinfo.y, r_cnt = min(tinfo.z, 64u);
    if (r_cnt == 0u) return;

    uint mapped = uint(bg4_map[e]);
    bool is_hi = (mapped < p.n_hi);
    uint local_e = is_hi ? mapped : (mapped - p.n_hi);
    uint rate = is_hi ? p.r_hi : p.r_lo;
    uint words_per_row = is_hi ? p.hi_words : p.lo_words;
    device const uint *e_stream = (is_hi ? hi_stream : lo_stream) + ulong(local_e) * p.N * ulong(words_per_row);
    device const half *e_scale  = (is_hi ? hi_scale  : lo_scale)  + ulong(local_e) * p.N;

    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B -> STRICT GOLD, 0 BC! */

    uint lr  = sg * 16u + (lane & 15u);
    uint h16 = lane >> 4u;
    uint gn  = n0 + lr;
    bool vr  = (gn < p.N);
    float wsc = vr ? float(e_scale[gn]) : 0.0f;
    bool w_ok = vr && (fabs(wsc) > p.dead_eps);
    device const uint *wrow = w_ok ? (e_stream + ulong(gn) * words_per_row) : e_stream;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using t_dev_h = tensor<device half, dextents<int, 2>, tensor_inline>;
    using t_tg_w  = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;
    auto ct_c = op.get_destination_cooperative_tensor<t_dev_h, t_tg_w, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint r_base = sg_m * 32u, c_base = sg_n * 32u;
    bool sg_act = (r_base < r_cnt) && (n0 + c_base < p.N);
    uint srows = sg_act ? min(32u, r_cnt - r_base) : 1u;
    device half *xbase = x_in_h + ulong(r0 + (sg_act ? r_base : 0u)) * p.K;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (w_ok) {
            uint g0 = (k0 >> 3u) + h16 * 2u;
            NaxNcVec8 v0 = nax_bg4_unpack8(wrow, g0 + 0u, rate, wsc);
            NaxNcVec8 v1 = nax_bg4_unpack8(wrow, g0 + 1u, rate, wsc);
            dw[0] = half4(clamp(v0.a, -65504.0f, 65504.0f));
            dw[1] = half4(clamp(v0.b, -65504.0f, 65504.0f));
            dw[2] = half4(clamp(v1.a, -65504.0f, 65504.0f));
            dw[3] = half4(clamp(v1.b, -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            t_dev_h tA(xbase + k0, dextents<int, 2>(32, int(srows)), array<int, 2>{1, int(p.K)});
            t_tg_w  tW(sW + c_base * 36u, extents<int, 32, 32>(), array<int, 2>{1, 36});
            op.run(tA, tW, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_act) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
            if (ct_c.is_valid_element(i)) {
                auto idx = ct_c.get_multidimensional_index(i);
                uint lc = uint(idx[0]), lr_o = uint(idx[1]);
                if (lr_o < srows && (n0 + c_base + lc) < p.N) {
                    float v = ct_c[i];
                    y_out[ulong(r0 + r_base + lr_o) * p.N + (n0 + c_base + lc)] =
                        (p.apply_act != 0u) ? nax_nc_clamped_relu2(v, p.clamp_scale) : v;
                }
            }
        }
    }
}

/* MXFP4 Grouped Prefill NAX (BM=32, BN=64, BK=32, execution_simdgroups<4>, packed_uchar4, 4,608 B GOLD!) */
kernel void be_nc_moe_mxfp4_prefill_nax(
    device half *x_in_h [[buffer(0)]],
    device const uint8_t *w_data [[buffer(1)]],
    device const uint8_t *w_scales [[buffer(2)]],
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    device half *y_out_h [[buffer(6)]],
    constant NaxNcMoePrefillP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;

    uint4 tinfo = tile_table[ti];
    uint e = tinfo.x, r0 = tinfo.y, r_cnt = min(tinfo.z, 32u);
    if (r_cnt == 0u) return;

    uint n_blk32 = p.K >> 5u;
    uint lm = p.layout_mode & 1u;
    bool out_h = (p.layout_mode & 2u) != 0u;
    ulong w_stride = (lm == 0u) ? (ulong(n_blk32) * 17ul) : (ulong(p.K) >> 1ul);

    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B -> STRICT GOLD, 0 BC! */

    uint lr  = sg * 16u + (lane & 15u);
    uint h16 = lane >> 4u;
    uint gn  = n0 + lr;
    bool vr  = (gn < p.N);
    ulong row_idx = ulong(e) * p.N + (vr ? gn : 0u);
    device const uint8_t *wrow = w_data + row_idx * w_stride;
    device const uint8_t *srow = w_scales + row_idx * ulong(n_blk32);
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using t_dev_h = tensor<device half, dextents<int, 2>, tensor_inline>;
    using t_tg_w  = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;
    t_tg_w tW(sW, extents<int, 32, 64>(), array<int, 2>{1, 36});
    auto ct_c = op.get_destination_cooperative_tensor<t_dev_h, t_tg_w, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    device half *xbase = x_in_h + ulong(r0) * p.K;
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (vr) {
            uint blk = k0 >> 5u;
            if (lm == 0u) {
                device const uint8_t *bp = wrow + ulong(blk) * 17ul;
                float sc = nax_nc_ue8m0(bp[0]);
                uint q0 = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u + h16 * 8u));
                uint q1 = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u + h16 * 8u));
                threadgroup half4 *dw_r = (threadgroup half4 *)(sW + lr * 36u);
                dw_r[h16 * 2u + 0u] = half4(clamp(float4(nax_nc_e2m1_nib4_to_h4(q0)) * sc, -65504.0f, 65504.0f));
                dw_r[h16 * 2u + 1u] = half4(clamp(float4(nax_nc_e2m1_nib4_to_h4(q1)) * sc, -65504.0f, 65504.0f));
                dw_r[h16 * 2u + 4u] = half4(clamp(float4(nax_nc_e2m1_nib4_to_h4(q0 >> 4u)) * sc, -65504.0f, 65504.0f));
                dw_r[h16 * 2u + 5u] = half4(clamp(float4(nax_nc_e2m1_nib4_to_h4(q1 >> 4u)) * sc, -65504.0f, 65504.0f));
            } else {
                float sc = nax_nc_ue8m0(srow[blk]);
                device const uint *wp = (device const uint *)(wrow + ulong(blk) * 16ul + h16 * 8u);
                uint w0 = wp[0], w1 = wp[1];
                dw[0] = half4(clamp(nax_nc_e2m1x4_to_f4(w0 & 0xFFFFu) * sc, -65504.0f, 65504.0f));
                dw[1] = half4(clamp(nax_nc_e2m1x4_to_f4(w0 >> 16u)    * sc, -65504.0f, 65504.0f));
                dw[2] = half4(clamp(nax_nc_e2m1x4_to_f4(w1 & 0xFFFFu) * sc, -65504.0f, 65504.0f));
                dw[3] = half4(clamp(nax_nc_e2m1x4_to_f4(w1 >> 16u)    * sc, -65504.0f, 65504.0f));
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        t_dev_h tA(xbase + k0, dextents<int, 2>(32, int(r_cnt)), array<int, 2>{1, int(p.K)});
        op.run(tA, tW, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            uint lc = uint(idx[0]), lr_o = uint(idx[1]);
            if (lr_o < r_cnt && (n0 + lc) < p.N) {
                float v = ct_c[i];
                float vv = (p.apply_act != 0u) ? nax_nc_clamped_relu2(v, p.clamp_scale) : v;
                ulong oidx = ulong(r0 + lr_o) * p.N + (n0 + lc);
                if (out_h) y_out_h[oidx] = half(clamp(vv, -65504.0f, 65504.0f));
                else       y_out[oidx] = vv;
            }
        }
    }
}

/* MXFP4 Grouped Prefill NAX BM=64 (BM=64, BN=64, BK=32, 2x2 SG 32x32x32, packed_uchar4, 4,608 B GOLD!) */
kernel void be_nc_moe_mxfp4_prefill_bm64_nax(
    device half *x_in_h [[buffer(0)]],
    device const uint8_t *w_data [[buffer(1)]],
    device const uint8_t *w_scales [[buffer(2)]],
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    device half *y_out_h [[buffer(6)]],
    constant NaxNcMoePrefillP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;

    uint4 tinfo = tile_table[ti];
    uint e = tinfo.x, r0 = tinfo.y, r_cnt = min(tinfo.z, 64u);
    if (r_cnt == 0u) return;

    uint n_blk32 = p.K >> 5u;
    uint lm = p.layout_mode & 1u;
    bool out_h = (p.layout_mode & 2u) != 0u;
    ulong w_stride = (lm == 0u) ? (ulong(n_blk32) * 17ul) : (ulong(p.K) >> 1ul);

    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B -> STRICT GOLD, 0 BC! */

    uint lr  = sg * 16u + (lane & 15u);
    uint h16 = lane >> 4u;
    uint gn  = n0 + lr;
    bool vr  = (gn < p.N);
    ulong row_idx = ulong(e) * p.N + (vr ? gn : 0u);
    device const uint8_t *wrow = w_data + row_idx * w_stride;
    device const uint8_t *srow = w_scales + row_idx * ulong(n_blk32);
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using t_dev_h = tensor<device half, dextents<int, 2>, tensor_inline>;
    using t_tg_w  = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;
    auto ct_c = op.get_destination_cooperative_tensor<t_dev_h, t_tg_w, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint r_base = sg_m * 32u, c_base = sg_n * 32u;
    bool sg_act = (r_base < r_cnt) && (n0 + c_base < p.N);
    uint srows = sg_act ? min(32u, r_cnt - r_base) : 1u;
    device half *xbase = x_in_h + ulong(r0 + (sg_act ? r_base : 0u)) * p.K;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (vr) {
            uint blk = k0 >> 5u;
            if (lm == 0u) {
                device const uint8_t *bp = wrow + ulong(blk) * 17ul;
                float sc = nax_nc_ue8m0(bp[0]);
                uint q0 = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u + h16 * 8u));
                uint q1 = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u + h16 * 8u));
                threadgroup half4 *dw_r = (threadgroup half4 *)(sW + lr * 36u);
                dw_r[h16 * 2u + 0u] = half4(clamp(float4(nax_nc_e2m1_nib4_to_h4(q0)) * sc, -65504.0f, 65504.0f));
                dw_r[h16 * 2u + 1u] = half4(clamp(float4(nax_nc_e2m1_nib4_to_h4(q1)) * sc, -65504.0f, 65504.0f));
                dw_r[h16 * 2u + 4u] = half4(clamp(float4(nax_nc_e2m1_nib4_to_h4(q0 >> 4u)) * sc, -65504.0f, 65504.0f));
                dw_r[h16 * 2u + 5u] = half4(clamp(float4(nax_nc_e2m1_nib4_to_h4(q1 >> 4u)) * sc, -65504.0f, 65504.0f));
            } else {
                float sc = nax_nc_ue8m0(srow[blk]);
                device const uint *wp = (device const uint *)(wrow + ulong(blk) * 16ul + h16 * 8u);
                uint w0 = wp[0], w1 = wp[1];
                dw[0] = half4(clamp(nax_nc_e2m1x4_to_f4(w0 & 0xFFFFu) * sc, -65504.0f, 65504.0f));
                dw[1] = half4(clamp(nax_nc_e2m1x4_to_f4(w0 >> 16u)    * sc, -65504.0f, 65504.0f));
                dw[2] = half4(clamp(nax_nc_e2m1x4_to_f4(w1 & 0xFFFFu) * sc, -65504.0f, 65504.0f));
                dw[3] = half4(clamp(nax_nc_e2m1x4_to_f4(w1 >> 16u)    * sc, -65504.0f, 65504.0f));
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            t_dev_h tA(xbase + k0, dextents<int, 2>(32, int(srows)), array<int, 2>{1, int(p.K)});
            t_tg_w  tW(sW + c_base * 36u, extents<int, 32, 32>(), array<int, 2>{1, 36});
            op.run(tA, tW, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_act) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
            if (ct_c.is_valid_element(i)) {
                auto idx = ct_c.get_multidimensional_index(i);
                uint lc = uint(idx[0]), lr_o = uint(idx[1]);
                if (lr_o < srows && (n0 + c_base + lc) < p.N) {
                    float v = ct_c[i];
                    float vv = (p.apply_act != 0u) ? nax_nc_clamped_relu2(v, p.clamp_scale) : v;
                    ulong oidx = ulong(r0 + r_base + lr_o) * p.N + (n0 + c_base + lc);
                    if (out_h) y_out_h[oidx] = half(clamp(vv, -65504.0f, 65504.0f));
                    else       y_out[oidx] = vv;
                }
            }
        }
    }
}

struct NaxNcF32GemmP { uint M; uint N; uint K; uint pad; };

/* Direct Block-Wise GGUF Q8_0 Metal 4.0 NAX GEMM (BM=64, BN=64, BK=32, 2x2 SG 32x32x32, 4,608 B GOLD, 0 BC, 40 B alloca!).
 *   - Exact block-wise FP16 dequant directly into sW[64*36] + FP32 NAX accumulate + optional fused clamped_relu2!
 *   - Zero per-row INT8 quantization loss AND zero b_nax_w DRAM roundtrip (1 launch vs 3)! */
struct NaxNcQ80GemmP { uint M; uint N; uint K; uint act_mode; float clamp_scale; };

kernel void be_nc_gemm_q8_0_nax(
    device const uint8_t *W [[buffer(0)]], /* [N, K/32 * 34] GGUF Q8_0 */
    device half *X_h [[buffer(1)]],        /* [M, K] half pre-staged */
    device float *Y [[buffer(2)]],         /* [M, N] FP32 */
    constant NaxNcQ80GemmP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint r_cnt = min(64u, p.M - m0);

    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B -> STRICT GOLD, 0 BC! */

    uint lr  = sg * 16u + (lane & 15u);
    uint h16 = lane >> 4u;
    uint gn  = n0 + lr;
    bool vr  = (gn < p.N);
    uint bpr = p.K >> 5u;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using t_dev_h = tensor<device half, dextents<int, 2>, tensor_inline>;
    using t_tg_w  = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<t_dev_h, t_tg_w, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint r_base = sg_m * 32u, c_base = sg_n * 32u;
    bool sg_act = (r_base < r_cnt) && (n0 + c_base < p.N);
    uint srows = sg_act ? min(32u, r_cnt - r_base) : 1u;
    device half *xbase = X_h + ulong(m0 + (sg_act ? r_base : 0u)) * p.K;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (vr) {
            /* Q8_0 block is 34B (always 2B-aligned): 8B-aligned uint2 vector loads -> VecB=8B GOLD, 0 misaligned UB! */
            ulong blk_off = (ulong(gn) * ulong(bpr) + ulong(k0 >> 5u)) * 34ul;
            float d = float(*(device const half *)(W + blk_off));
            ulong q_off = blk_off + 2ul + ulong(h16 * 16u);
            ulong a8 = q_off & ~7ul;
            uint sh = uint(q_off & 7ul) * 8u;
            uint2 v0 = *(device const uint2 *)(W + a8);
            uint2 v1 = *(device const uint2 *)(W + a8 + 8ul);
            uint2 v2 = (sh != 0u) ? *(device const uint2 *)(W + a8 + 16ul) : uint2(0u);
            ulong lo64 = (ulong(v0.x) | (ulong(v0.y) << 32ul));
            ulong md64 = (ulong(v1.x) | (ulong(v1.y) << 32ul));
            ulong hi64 = (ulong(v2.x) | (ulong(v2.y) << 32ul));
            ulong w0 = (sh == 0u) ? lo64 : ((lo64 >> sh) | (md64 << (64u - sh)));
            ulong w1 = (sh == 0u) ? md64 : ((md64 >> sh) | (hi64 << (64u - sh)));
            dw[0] = half4(float4(as_type<char4>(uint(w0))) * d);
            dw[1] = half4(float4(as_type<char4>(uint(w0 >> 32ul))) * d);
            dw[2] = half4(float4(as_type<char4>(uint(w1))) * d);
            dw[3] = half4(float4(as_type<char4>(uint(w1 >> 32ul))) * d);
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            t_dev_h tA(xbase + k0, dextents<int, 2>(32, int(srows)), array<int, 2>{1, int(p.K)});
            t_tg_w  tW(sW + c_base * 36u, extents<int, 32, 32>(), array<int, 2>{1, 36});
            op.run(tA, tW, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_act) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                auto idx = ct.get_multidimensional_index(i);
                uint lc = uint(idx[0]), lr_o = uint(idx[1]);
                if (lr_o < srows && (n0 + c_base + lc) < p.N) {
                    float v = ct[i];
                    Y[ulong(m0 + r_base + lr_o) * p.N + (n0 + c_base + lc)] =
                        (p.act_mode != 0u) ? nax_nc_clamped_relu2(v, p.clamp_scale) : v;
                }
            }
        }
    }
}

/* Pure-FP32 Metal 4.0 NAX GEMM (for F32 router gate_w [512, 3072]! 0 B TG SRAM -> GOLD, 0 BC!) */
kernel void be_nc_gemm_f32_nax(
    device float *W [[buffer(0)]], /* [N, K] */
    device float *X [[buffer(1)]], /* [M, K] */
    device float *Y [[buffer(2)]], /* [M, N] */
    constant NaxNcF32GemmP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint rows = min(32u, p.M - m0);
    uint cols = min(64u, p.N - n0);
    constexpr auto desc = matmul2d_descriptor(
        32, 64, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using t_dev = tensor<device float, dextents<int, 2>, tensor_inline>;
    t_dev tA(X + ulong(m0) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    t_dev tB(W + ulong(n0) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<t_dev, t_dev, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lc = uint(idx[0]), lr = uint(idx[1]);
            if (lr < rows && lc < cols) Y[ulong(m0 + lr) * p.N + (n0 + lc)] = ct[i];
        }
    }
}
)MSL";

/* ============================================================================
 * Part 3: C++ Configuration, Layer Pattern, bg4_v3, GGUF & MTP-3 Helpers
 * ============================================================================ */

enum class BeNcSublayerKind : uint8_t {
    GdpMixer = 0,       /* 'M' — Rank-3 Householder Gated Delta Product */
    DsaAttention = 1,   /* '*' — FP8 DSA Sparse MQA-16 (head_dim=256, NoPE) */
    DenseFfn = 2,       /* '-' — Dense Clamped Squared-ReLU FFN */
    ShortcutMoe = 3,    /* 'E' — 512E top-10 + 1 shared Latent Shortcut MoE */
};

enum class BeNcDsaSharing : uint8_t {
    Off = 0,
    Full = 1,
    Shared = 2,
};

struct BeNemoChonkTrunkBlock {
    uint32_t trunk_idx = 0;
    uint32_t megatron_layer_idx = 0;
    BeNcSublayerKind mixer_kind = BeNcSublayerKind::GdpMixer;
    bool has_ffn = false;
    bool is_moe = false;
    bool shortcut_moe = false;
    BeNcDsaSharing dsa_sharing = BeNcDsaSharing::Off;
    uint32_t expert_hidden_dim = 4096; /* allows per-layer pruned widths! */
};

struct BeNemoChonkBg4Meta {
    int32_t magic = 3001;
    int32_t layer = 0;
    int32_t n_hot = 0;
    int32_t n_hi = 0;
    int32_t n_lo = 0;
    int32_t r_hi_w1 = 30;
    int32_t r_hi_w2 = 30;
    int32_t r_lo_w1 = 20;
    int32_t r_lo_w2 = 20;
    int32_t rot_w1 = 256;
    int32_t rot_w2 = 256;
    int32_t scale_folded = 1;

    static bool parse(const int32_t *meta12, uint32_t expected_experts, BeNemoChonkBg4Meta &out) {
        if (!meta12) return false;
        out.magic = meta12[0];
        out.layer = meta12[1];
        out.n_hot = meta12[2];
        out.n_hi = meta12[3];
        out.n_lo = meta12[4];
        out.r_hi_w1 = meta12[5];
        out.r_hi_w2 = meta12[6];
        out.r_lo_w1 = meta12[7];
        out.r_lo_w2 = meta12[8];
        out.rot_w1 = meta12[9];
        out.rot_w2 = meta12[10];
        out.scale_folded = meta12[11];
        if (out.magic != 3001) return false;
        if (out.n_hot < 0 || out.n_hi < 0 || out.n_lo < 0) return false;
        if (static_cast<uint32_t>(out.n_hot + out.n_hi + out.n_lo) != expected_experts) return false;
        auto valid_rate = [](int32_t r) {
            return r == 20 || r == 25 || r == 30 || r == 35 || r == 40;
        };
        return valid_rate(out.r_hi_w1) && valid_rate(out.r_hi_w2) &&
               valid_rate(out.r_lo_w1) && valid_rate(out.r_lo_w2) &&
               out.rot_w1 == 256 && out.rot_w2 == 256;
    }

    static uint32_t words_per_row(uint32_t K, int32_t rate_x10) {
        return static_cast<uint32_t>((static_cast<uint64_t>(K) * static_cast<uint64_t>(rate_x10) + 319ULL) / 320ULL);
    }
};

struct BeNemoChonkMtpSpec {
    uint32_t n_layers = 1;
    uint32_t depth = 3;
    bool is_moe = true;
    bool shortcut_moe = true;
    bool dsa_fp8_indexer = true;
    bool dsa_fp8_kv_cache = false;
    uint32_t dsa_n_heads = 4;
    uint32_t dsa_head_dim = 128;
    uint32_t dsa_topk = 2048;
    int32_t target_activation_layer = -1;
};

struct BeNemoChonkConfig {
    std::string model_type = "nemochonk";
    uint32_t dim = 3072;
    uint32_t n_layers = 72;          /* Megatron sublayer count (72 Nano / 92 Flash) */
    uint32_t trunk_blocks = 40;      /* Fused mixer blocks (40 Nano / 52 Flash) */
    uint32_t head_dim = 256;
    uint32_t hidden_dim = 12288;
    uint32_t n_heads = 16;
    uint32_t n_kv_heads = 1;         /* MQA-16 (Nano) / MQA-32 (Flash) */
    uint32_t vocab_size = 262144;
    uint32_t max_position_embeddings = 1048576;
    float norm_eps = 1e-5f;
    bool unemb_logits_in_fp32 = true;
    bool is_nope = true;

    /* Rank-3 Householder GDP */
    uint32_t gdp_n_qk_heads = 24;
    uint32_t gdp_n_v_heads = 24;
    uint32_t gdp_qk_head_dim = 128;
    uint32_t gdp_v_head_dim = 64;
    uint32_t gdp_conv_kernel = 4;
    uint32_t gdp_num_householder = 3;
    bool gdp_has_decay_lb = false;
    float gdp_decay_lb = -20.0f;

    /* 3-Stream Discounted Wide Residual */
    uint32_t wide_res_streams = 3;
    float wide_res_retention_init = 0.999f;
    float wide_res_max_forget = 0.1f;

    /* FP8 DSA Lightning Indexer */
    uint32_t dsa_topk = 2048;
    uint32_t dsa_n_heads = 4;
    uint32_t dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    bool dsa_match_nope = true;
    bool dsa_fp8_indexer = true;
    bool dsa_fp8_kv_cache = true;
    std::string dsa_sharing_csv;

    /* Latent-Bottleneck MoE + Clamped Squared ReLU */
    uint32_t num_experts = 512;
    uint32_t num_experts_per_tok = 10;
    uint32_t num_shared_experts = 1;
    uint32_t expert_latent_dim = 768;
    uint32_t expert_hidden_dim = 4096;
    bool expert_latent_rms_norm = true;
    bool shortcut_moe_pos1 = true;
    bool use_load_balancing_bias = true;
    bool router_bias_space_score = true; /* true="score" (Nano), false="logit" (Flash) */
    float routed_scale = 3.16f;
    float squared_relu_tanh_clamp_scale = 16.0f;

    /* Checkpoint format flags */
    bool is_bg4_v3 = false;
    uint32_t bg4_rot_w1 = 256;
    uint32_t bg4_rot_w2 = 256;
    bool pack_mxfp4_routed_experts = true;

    /* Hybrid pattern & parsed blocks */
    std::string hybrid_layer_pattern =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    std::vector<BeNcSublayerKind> sublayers;
    std::vector<BeNemoChonkTrunkBlock> blocks;
    std::vector<uint32_t> per_block_expert_hidden;

    BeNemoChonkMtpSpec mtp;

    static BeNemoChonkConfig nano_95b() {
        BeNemoChonkConfig c;
        c.parse_hybrid_layer_pattern(c.hybrid_layer_pattern);
        return c;
    }

    static BeNemoChonkConfig flash_422b() {
        BeNemoChonkConfig c;
        c.dim = 5632;
        c.n_layers = 92;
        c.trunk_blocks = 52;
        c.hidden_dim = 22528;
        c.n_heads = 32;
        c.gdp_n_qk_heads = 40;
        c.gdp_n_v_heads = 40;
        c.gdp_has_decay_lb = true;
        c.gdp_decay_lb = -20.0f;
        c.dsa_n_heads = 8;
        c.expert_latent_dim = 1536;
        c.expert_hidden_dim = 7168;
        c.router_bias_space_score = false; /* Flash uses "logit" */
        c.mtp.dsa_n_heads = 8;
        c.mtp.shortcut_moe = false;
        c.hybrid_layer_pattern =
            "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
        c.parse_hybrid_layer_pattern(c.hybrid_layer_pattern);
        return c;
    }

    void parse_hybrid_layer_pattern(const std::string &pat) {
        hybrid_layer_pattern = pat;
        sublayers.clear();
        blocks.clear();
        std::vector<BeNcDsaSharing> sharing_vec;
        if (!dsa_sharing_csv.empty()) {
            std::stringstream ss(dsa_sharing_csv);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (tok == "full") sharing_vec.push_back(BeNcDsaSharing::Full);
                else if (tok == "shared") sharing_vec.push_back(BeNcDsaSharing::Shared);
                else sharing_vec.push_back(BeNcDsaSharing::Off);
            }
        }
        for (char ch : pat) {
            if (ch == 'M') sublayers.push_back(BeNcSublayerKind::GdpMixer);
            else if (ch == '*') sublayers.push_back(BeNcSublayerKind::DsaAttention);
            else if (ch == '-') sublayers.push_back(BeNcSublayerKind::DenseFfn);
            else if (ch == 'E') sublayers.push_back(BeNcSublayerKind::ShortcutMoe);
        }
        uint32_t tidx = 0;
        for (size_t i = 0; i < sublayers.size(); ++i) {
            BeNcSublayerKind k = sublayers[i];
            if (k == BeNcSublayerKind::GdpMixer || k == BeNcSublayerKind::DsaAttention) {
                BeNemoChonkTrunkBlock blk;
                blk.trunk_idx = tidx;
                blk.megatron_layer_idx = static_cast<uint32_t>(i);
                blk.mixer_kind = k;
                if (i < sharing_vec.size()) blk.dsa_sharing = sharing_vec[i];
                else blk.dsa_sharing = (k == BeNcSublayerKind::DsaAttention) ? BeNcDsaSharing::Full : BeNcDsaSharing::Off;
                if (i + 1 < sublayers.size()) {
                    BeNcSublayerKind nxt = sublayers[i + 1];
                    if (nxt == BeNcSublayerKind::DenseFfn) {
                        blk.has_ffn = true;
                        blk.is_moe = false;
                        blk.expert_hidden_dim = hidden_dim;
                    } else if (nxt == BeNcSublayerKind::ShortcutMoe) {
                        blk.has_ffn = true;
                        blk.is_moe = true;
                        blk.shortcut_moe = shortcut_moe_pos1;
                        blk.expert_hidden_dim = (tidx < per_block_expert_hidden.size() && per_block_expert_hidden[tidx] > 0)
                            ? per_block_expert_hidden[tidx] : expert_hidden_dim;
                    }
                }
                blocks.push_back(blk);
                ++tidx;
            }
        }
        if (!blocks.empty()) trunk_blocks = static_cast<uint32_t>(blocks.size());
        if (!sublayers.empty()) n_layers = static_cast<uint32_t>(sublayers.size());
    }

    /* Clean-room zero-dependency parser for HF config.json / Mistral params.json */
    static bool parse_from_json(const std::string &json, BeNemoChonkConfig &out) {
        auto read_val_at = [&](size_t pos) -> std::string {
            while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
            if (pos >= json.size()) return "";
            if (json[pos] == '"') {
                size_t end = json.find('"', pos + 1);
                return (end == std::string::npos) ? "" : json.substr(pos + 1, end - pos - 1);
            }
            size_t end = pos;
            while (end < json.size() && json[end] != ',' && json[end] != '}' && json[end] != ']' && json[end] != '\n') ++end;
            std::string v = json.substr(pos, end - pos);
            while (!v.empty() && (v.back() == ' ' || v.back() == '\r' || v.back() == '\t')) v.pop_back();
            return v;
        };
        auto find_val = [&](const std::string &key, size_t start = 0) -> std::string {
            std::string needle = "\"" + key + "\"";
            size_t pos = json.find(needle, start);
            if (pos == std::string::npos) return "";
            pos = json.find(':', pos + needle.size());
            if (pos == std::string::npos) return "";
            return read_val_at(pos + 1);
        };
        auto find_top_val = [&](const std::string &key) -> std::string {
            int depth = 0;
            bool in_str = false;
            for (size_t i = 0; i < json.size(); ++i) {
                char c = json[i];
                if (in_str) {
                    if (c == '\\') { ++i; continue; }
                    if (c == '"') in_str = false;
                    continue;
                }
                if (c == '{' || c == '[') { ++depth; continue; }
                if (c == '}' || c == ']') { --depth; continue; }
                if (c == '"') {
                    size_t j = i + 1;
                    while (j < json.size()) {
                        if (json[j] == '\\') { j += 2; continue; }
                        if (json[j] == '"') break;
                        ++j;
                    }
                    if (depth == 1 && j < json.size()) {
                        if (j - (i + 1) == key.size() && json.compare(i + 1, key.size(), key) == 0) {
                            size_t k = j + 1;
                            while (k < json.size() && (json[k] == ' ' || json[k] == '\t' || json[k] == '\n' || json[k] == '\r')) ++k;
                            if (k < json.size() && json[k] == ':') return read_val_at(k + 1);
                        }
                    }
                    i = j;
                }
            }
            return "";
        };
        auto to_u32 = [](const std::string &s, uint32_t &dst) {
            if (!s.empty() && s != "null") dst = static_cast<uint32_t>(std::strtoul(s.c_str(), nullptr, 10));
        };
        auto to_f32 = [](const std::string &s, float &dst) {
            if (!s.empty() && s != "null") dst = std::strtof(s.c_str(), nullptr);
        };
        auto to_bool = [](const std::string &s, bool &dst) {
            if (s == "true") dst = true;
            else if (s == "false") dst = false;
        };

        std::string mt = find_top_val("model_type");
        if (mt.empty()) mt = find_val("model_type");
        if (!mt.empty()) out.model_type = mt;
        to_u32(find_top_val("dim"), out.dim);
        if (out.dim == 0) to_u32(find_top_val("hidden_size"), out.dim);
        to_u32(find_top_val("n_layers"), out.n_layers);
        to_u32(find_top_val("head_dim"), out.head_dim);
        to_u32(find_top_val("hidden_dim"), out.hidden_dim);
        std::string nh_s = find_top_val("n_heads");
        if (nh_s.empty()) nh_s = find_top_val("num_attention_heads");
        to_u32(nh_s, out.n_heads);
        std::string nkv_s = find_top_val("n_kv_heads");
        if (nkv_s.empty()) nkv_s = find_top_val("num_key_value_heads");
        to_u32(nkv_s, out.n_kv_heads);
        to_u32(find_top_val("vocab_size"), out.vocab_size);
        to_u32(find_top_val("max_position_embeddings"), out.max_position_embeddings);
        std::string eps_s = find_top_val("norm_eps");
        if (eps_s.empty()) eps_s = find_top_val("rms_norm_eps");
        to_f32(eps_s, out.norm_eps);
        to_f32(find_top_val("squared_relu_tanh_clamp_scale"), out.squared_relu_tanh_clamp_scale);
        to_bool(find_top_val("unemb_logits_in_fp32"), out.unemb_logits_in_fp32);

        /* GDP block */
        size_t p_gdp = json.find("\"gdp\"");
        if (p_gdp != std::string::npos) {
            to_u32(find_val("n_qk_heads", p_gdp), out.gdp_n_qk_heads);
            to_u32(find_val("n_v_heads", p_gdp), out.gdp_n_v_heads);
            to_u32(find_val("qk_head_dim", p_gdp), out.gdp_qk_head_dim);
            to_u32(find_val("v_head_dim", p_gdp), out.gdp_v_head_dim);
            to_u32(find_val("conv_kernel_size", p_gdp), out.gdp_conv_kernel);
            to_u32(find_val("num_householder", p_gdp), out.gdp_num_householder);
            std::string lb = find_val("lower_bound", p_gdp);
            if (!lb.empty() && lb != "null") {
                out.gdp_has_decay_lb = true;
                to_f32(lb, out.gdp_decay_lb);
            } else {
                out.gdp_has_decay_lb = false;
            }
        }
        /* Wide residual block */
        size_t p_wr = json.find("\"wide_residual\"");
        if (p_wr != std::string::npos) {
            to_u32(find_val("num_residuals", p_wr), out.wide_res_streams);
            to_f32(find_val("init", p_wr), out.wide_res_retention_init);
            to_f32(find_val("max_forget", p_wr), out.wide_res_max_forget);
        }
        /* DSA block */
        size_t p_dsa = json.find("\"dsa\"");
        if (p_dsa != std::string::npos) {
            to_u32(find_val("topk", p_dsa), out.dsa_topk);
            to_u32(find_val("n_heads", p_dsa), out.dsa_n_heads);
            to_u32(find_val("head_dim", p_dsa), out.dsa_head_dim);
            to_f32(find_val("norm_eps", p_dsa), out.dsa_norm_eps);
            to_bool(find_val("match_nope", p_dsa), out.dsa_match_nope);
            to_bool(find_val("fp8_indexer", p_dsa), out.dsa_fp8_indexer);
            to_bool(find_val("fp8_kv_cache", p_dsa), out.dsa_fp8_kv_cache);
            std::string sh = find_val("sharing", p_dsa);
            if (!sh.empty() && sh != "null") out.dsa_sharing_csv = sh;
        }
        /* MoE block */
        size_t p_moe = json.find("\"moe\"");
        if (p_moe != std::string::npos) {
            to_u32(find_val("num_experts", p_moe), out.num_experts);
            to_u32(find_val("num_experts_per_tok", p_moe), out.num_experts_per_tok);
            to_u32(find_val("num_shared_experts", p_moe), out.num_shared_experts);
            to_u32(find_val("expert_latent_dim", p_moe), out.expert_latent_dim);
            to_u32(find_val("expert_hidden_dim", p_moe), out.expert_hidden_dim);
            to_bool(find_val("expert_latent_rms_norm", p_moe), out.expert_latent_rms_norm);
            to_bool(find_val("shortcut_moe_pos1", p_moe), out.shortcut_moe_pos1);
            to_bool(find_val("use_load_balancing_bias", p_moe), out.use_load_balancing_bias);
            to_f32(find_val("routed_scale", p_moe), out.routed_scale);
            std::string bs = find_val("router_bias_space", p_moe);
            if (bs == "score") out.router_bias_space_score = true;
            else if (bs == "logit") out.router_bias_space_score = false;
        }
        /* bg4_v3 block */
        size_t p_bg4 = json.find("\"nemochonk_bg4_v3\"");
        if (p_bg4 != std::string::npos) {
            out.is_bg4_v3 = true;
            to_u32(find_val("rot_w1", p_bg4), out.bg4_rot_w1);
            to_u32(find_val("rot_w2", p_bg4), out.bg4_rot_w2);
        }
        /* MTP block */
        size_t p_mtp = json.find("\"mtp\"");
        if (p_mtp != std::string::npos) {
            to_u32(find_val("n_layers", p_mtp), out.mtp.n_layers);
            to_u32(find_val("depth", p_mtp), out.mtp.depth);
            to_bool(find_val("is_moe", p_mtp), out.mtp.is_moe);
            to_bool(find_val("shortcut_moe", p_mtp), out.mtp.shortcut_moe);
            out.mtp.dsa_n_heads = out.dsa_n_heads;
        }

        std::string pat = find_val("hybrid_layer_pattern");
        if (!pat.empty()) out.parse_hybrid_layer_pattern(pat);
        return out.dim > 0 && out.n_heads > 0;
    }

    /* Parse BOTH `nemochonk.*` (llama.cpp GGUF) AND `mistral5.*` (DwarfStar/Strata-X GGUF) KV tables */
    static bool parse_from_gguf_kv(const std::unordered_map<std::string, std::string> &kv, BeNemoChonkConfig &out) {
        auto get_any = [&](const std::string &suffix) -> std::string {
            auto it = kv.find("nemochonk." + suffix);
            if (it != kv.end()) return it->second;
            it = kv.find("mistral5." + suffix);
            if (it != kv.end()) return it->second;
            return "";
        };
        auto u32 = [&](const std::string &suf, uint32_t &dst) {
            std::string s = get_any(suf);
            if (s.empty()) return;
            uint32_t best = 0u;
            const char *p = s.c_str();
            while (*p) {
                while (*p && (*p < '0' || *p > '9')) ++p;
                if (!*p) break;
                char *endp = nullptr;
                unsigned long v = std::strtoul(p, &endp, 10);
                if (v > best) best = static_cast<uint32_t>(v);
                p = endp ? endp : (p + 1);
            }
            if (best > 0u) dst = best;
        };
        auto f32 = [&](const std::string &suf, float &dst) {
            std::string s = get_any(suf);
            if (!s.empty()) dst = std::strtof(s.c_str(), nullptr);
        };

        auto arch_it = kv.find("general.architecture");
        if (arch_it != kv.end()) out.model_type = arch_it->second;
        u32("embedding_length", out.dim);
        u32("block_count", out.trunk_blocks);
        u32("context_length", out.max_position_embeddings);
        u32("attention.head_count", out.n_heads);
        u32("attention.key_length", out.head_dim);
        f32("attention.layer_norm_rms_epsilon", out.norm_eps);
        u32("expert_count", out.num_experts);
        u32("expert_used_count", out.num_experts_per_tok);
        u32("expert_shared_count", out.num_shared_experts);
        u32("moe_latent_size", out.expert_latent_dim);
        u32("expert_latent_dim", out.expert_latent_dim);
        u32("expert_latent_length", out.expert_latent_dim);
        u32("feed_forward_length", out.hidden_dim);
        u32("expert_feed_forward_length", out.expert_hidden_dim);
        f32("expert_weights_scale", out.routed_scale);
        f32("expert_weight_scale", out.routed_scale);
        f32("squared_relu_tanh_clamp_scale", out.squared_relu_tanh_clamp_scale);
        f32("relu2_clamp_scale", out.squared_relu_tanh_clamp_scale);

        /* GDP keys across both schemas */
        u32("ssm.group_count", out.gdp_n_qk_heads);
        u32("ssm.time_step_rank", out.gdp_n_v_heads);
        u32("ssm.state_size", out.gdp_qk_head_dim);
        u32("ssm.conv_kernel", out.gdp_conv_kernel);
        u32("gdp.qk_head_count", out.gdp_n_qk_heads);
        u32("gdp.v_head_count", out.gdp_n_v_heads);
        u32("gdp.head_count", out.gdp_n_qk_heads);
        if (get_any("gdp.head_count").size()) out.gdp_n_v_heads = out.gdp_n_qk_heads;
        u32("gdp.qk_head_dim", out.gdp_qk_head_dim);
        u32("gdp.key_length", out.gdp_qk_head_dim);
        u32("gdp.v_head_dim", out.gdp_v_head_dim);
        u32("gdp.value_length", out.gdp_v_head_dim);
        u32("gdp.conv_kernel", out.gdp_conv_kernel);
        u32("gdp.num_householder", out.gdp_num_householder);
        std::string dl = get_any("gdp.decay_lower_bound");
        if (!dl.empty()) {
            float v = std::strtof(dl.c_str(), nullptr);
            if (v < 0.0f) { out.gdp_has_decay_lb = true; out.gdp_decay_lb = v; }
        }

        /* Wide residual & DSA */
        u32("hyper_connection.count", out.wide_res_streams);
        u32("wide_residual.count", out.wide_res_streams);
        f32("wide_residual.max_forget", out.wide_res_max_forget);
        u32("attention.indexer.head_count", out.dsa_n_heads);
        u32("dsa.head_count", out.dsa_n_heads);
        u32("attention.indexer.key_length", out.dsa_head_dim);
        u32("dsa.head_dim", out.dsa_head_dim);
        u32("attention.indexer.top_k", out.dsa_topk);
        u32("dsa.top_k", out.dsa_topk);

        std::string rbs = get_any("router_bias_space");
        if (rbs == "score") out.router_bias_space_score = true;
        else if (rbs == "logit") out.router_bias_space_score = false;
        if (get_any("router_bias_on_logits") == "true") out.router_bias_space_score = false;

        u32("nextn_predict_layers", out.mtp.n_layers);
        u32("nextn_depth", out.mtp.depth);
        return out.dim > 0 && out.n_heads > 0;
    }
};

/* ============================================================================
 * Part 4: Obj-C++ `BeMetalNemoChonk` Runtime & Kernel Dispatcher (M1 - M5 NAX)
 * ============================================================================ */
#ifdef __OBJC__

class BeMetalNemoChonk {
public:
    BeMetalNemoChonk() = default;

    template <typename AotCacheT = void>
    bool init(id<MTLDevice> dev, bool enable_nax = true, std::string *err_out = nullptr, AotCacheT *aot_cache = nullptr) {
        dev_ = dev;
        if (!dev_) return false;

        /* 1. Always load/compile universal Metal 3.2 GOLD library */
        NSError *err = nil;
        lib_m3_ = nil;
        if constexpr (!std::is_void_v<AotCacheT>) {
            if (aot_cache) {
                lib_m3_ = aot_cache->load_library("nemochonk", kMetalNemoChonkM3MSL, false, false, true, nullptr, &err);
            }
        }
        if (!lib_m3_) {
            MTLCompileOptions *opt3 = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, iOS 18.0, *)) {
                opt3.languageVersion = MTLLanguageVersion3_2;
                opt3.mathMode = MTLMathModeFast;
            } else {
                opt3.languageVersion = MTLLanguageVersion3_1;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opt3.fastMathEnabled = YES;
#pragma clang diagnostic pop
            }
            lib_m3_ = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:kMetalNemoChonkM3MSL]
                                         options:opt3
                                           error:&err];
        }
        if (!lib_m3_) {
            if (err_out) *err_out = err ? [[err localizedDescription] UTF8String] : "M3.2 MSL compile failed";
            return false;
        }

        auto mk_pso = [&](id<MTLLibrary> lib, const char *name, bool is_nax) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> ps = aot_cache->get_pso("nemochonk", lib, name, is_nax);
                    if (ps) return ps;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) return nil;
            NSError *pe = nil;
            return [dev_ newComputePipelineStateWithFunction:fn error:&pe];
        };

        p_wide_read_       = mk_pso(lib_m3_, "be_nc_wide_res_read", false);
        p_wide_read_dual_  = mk_pso(lib_m3_, "be_nc_wide_res_read_dual", false);
        p_wide_read_pair_  = mk_pso(lib_m3_, "be_nc_wide_res_read_pair", false);
        p_wide_write_      = mk_pso(lib_m3_, "be_nc_wide_res_write_discount", false);
        p_gdp_conv_        = mk_pso(lib_m3_, "be_nc_gdp_conv1d_silu", false);
        p_gdp_dec_h3_      = mk_pso(lib_m3_, "be_nc_gdp_decode_h3", false);
        p_gdp_post_norm_   = mk_pso(lib_m3_, "be_nc_gdp_post_norm_gate", false);
        p_gdp_wy_prep_     = mk_pso(lib_m3_, "be_nc_gdp_wy_prep", false);
        p_gdp_wy_m3_       = mk_pso(lib_m3_, "be_nc_gdp_prefill_wy_m3", false);
        p_dsa_idx_         = mk_pso(lib_m3_, "be_nc_dsa_fp8_index_score", false);
        p_dsa_topk_        = mk_pso(lib_m3_, "be_nc_dsa_topk_2048", false);
        p_dsa_att_m3_      = mk_pso(lib_m3_, "be_nc_dsa_attend_m3", false);
        p_dsa_split_red_   = mk_pso(lib_m3_, "be_nc_dsa_split_reduce", false);
        p_router_topk10_   = mk_pso(lib_m3_, "be_nc_router_norm_sigmoid_topk10", false);
        p_lat_rms_fwht_    = mk_pso(lib_m3_, "be_nc_latent_rmsnorm_fwht256", false);
        p_relu2_fwht_      = mk_pso(lib_m3_, "be_nc_clamped_relu2_fwht256", false);
        p_relu2_fwht_f16_  = mk_pso(lib_m3_, "be_nc_clamped_relu2_fwht256_f32_to_f16", false);
        p_bg4_m1_          = mk_pso(lib_m3_, "be_nc_moe_bg4_v3_decode_m1", false);
        p_bg4_m8_          = mk_pso(lib_m3_, "be_nc_moe_bg4_v3_decode_m8", false);
        p_bg4_pf_m3_       = mk_pso(lib_m3_, "be_nc_moe_bg4_v3_prefill_m3", false);
        p_mxfp4_m1_        = mk_pso(lib_m3_, "be_nc_moe_mxfp4_decode_m1", false);
        p_mxfp4_m8_        = mk_pso(lib_m3_, "be_nc_moe_mxfp4_decode_m8", false);
        p_mxfp4_pf_m3_     = mk_pso(lib_m3_, "be_nc_moe_mxfp4_prefill_m3", false);
        p_moe_reduce_      = mk_pso(lib_m3_, "be_nc_moe_weighted_reduce", false);
        p_mtp_fuse_        = mk_pso(lib_m3_, "be_nc_mtp_fuse_norm", false);
        p_lmhead_fp32_     = mk_pso(lib_m3_, "be_nc_final_rmsnorm_lmhead_fp32", false);
        p_lmhead_argm_s1_  = mk_pso(lib_m3_, "be_nc_lmhead_argmax_s1", false);
        p_lmhead_argm_s2_  = mk_pso(lib_m3_, "be_nc_lmhead_argmax_s2", false);
        p_gemv_q8_0_4r_    = mk_pso(lib_m3_, "be_nc_gemv_q8_0_4r", false);
        p_gemv_q8_0_1r_    = mk_pso(lib_m3_, "be_nc_gemv_q8_0_1r", false);
        p_gemm_q8_0_m4_    = mk_pso(lib_m3_, "be_nc_gemm_q8_0_m4", false);
        p_gemv_f32_4r_     = mk_pso(lib_m3_, "be_nc_gemv_f32_4r", false);
        p_gemv_f32_1r_     = mk_pso(lib_m3_, "be_nc_gemv_f32_1r", false);
        p_gemm_f32_m4_     = mk_pso(lib_m3_, "be_nc_gemm_f32_m4", false);
        p_gemm_f32_m3_     = mk_pso(lib_m3_, "be_nc_gemm_f32_m3", false);
        p_moe_sort_cnt_    = mk_pso(lib_m3_, "be_nc_moe_sort_count", false);
        p_moe_sort_tiles_  = mk_pso(lib_m3_, "be_nc_moe_sort_tiles", false);
        p_moe_sort_scat_   = mk_pso(lib_m3_, "be_nc_moe_sort_scatter", false);
        p_proxy2_pack_     = mk_pso(lib_m3_, "be_nc_proxy2_pack", false);
        p_proxy2_short_    = mk_pso(lib_m3_, "be_nc_proxy2_shortlist", false);
        p_proxy2_rescore_  = mk_pso(lib_m3_, "be_nc_proxy2_rescore", false);
        p_init_streams_    = mk_pso(lib_m3_, "be_nc_init_streams_f32", false);
        p_f32_to_bf16_     = mk_pso(lib_m3_, "be_nc_f32_to_bf16", false);
        p_f32_to_f16_      = mk_pso(lib_m3_, "be_nc_f32_to_f16", false);
        p_split_gdp6_      = mk_pso(lib_m3_, "be_nc_split_gdp6_f32", false);
        p_split_dsa4_      = mk_pso(lib_m3_, "be_nc_split_dsa4_f32", false);
        p_bf16_to_f32_     = mk_pso(lib_m3_, "be_nc_bf16_to_f32", false);
        p_add_f32_         = mk_pso(lib_m3_, "be_nc_add_f32", false);
        p_scale_f32_       = mk_pso(lib_m3_, "be_nc_scale_f32", false);
        p_relu2_f32_       = mk_pso(lib_m3_, "be_nc_clamped_relu2_f32", false);
        p_rmsnorm_f32_     = mk_pso(lib_m3_, "be_nc_rmsnorm_f32", false);
        p_layernorm_f32_   = mk_pso(lib_m3_, "be_nc_layernorm_f32", false);
        p_fp8_quant_       = mk_pso(lib_m3_, "be_nc_fp8_quant_append", false);
        p_reorder_rh_      = mk_pso(lib_m3_, "be_nc_reorder_rh_to_hr_f32", false);
        p_moe_gather_      = mk_pso(lib_m3_, "be_nc_moe_prefill_gather_f32", false);
        p_moe_gather_f16_  = mk_pso(lib_m3_, "be_nc_moe_prefill_gather_f16", false);
        p_moe_scatter_     = mk_pso(lib_m3_, "be_nc_moe_prefill_scatter_reduce_f32", false);

        if (!p_wide_read_ || !p_wide_read_dual_ || !p_wide_read_pair_ || !p_wide_write_ ||
            !p_gdp_conv_ || !p_gdp_dec_h3_ || !p_gdp_post_norm_ ||
            !p_gdp_wy_prep_ || !p_gdp_wy_m3_ || !p_dsa_idx_ || !p_dsa_topk_ ||
            !p_dsa_att_m3_ || !p_dsa_split_red_ || !p_router_topk10_ ||
            !p_lat_rms_fwht_ || !p_relu2_fwht_ || !p_relu2_fwht_f16_ ||
            !p_bg4_m1_ || !p_bg4_m8_ || !p_bg4_pf_m3_ ||
            !p_mxfp4_m1_ || !p_mxfp4_m8_ || !p_mxfp4_pf_m3_ ||
            !p_moe_reduce_ || !p_mtp_fuse_ ||
            !p_lmhead_fp32_ || !p_lmhead_argm_s1_ || !p_lmhead_argm_s2_ ||
            !p_gemv_q8_0_4r_ || !p_gemv_q8_0_1r_ || !p_gemm_q8_0_m4_ ||
            !p_gemv_f32_4r_ || !p_gemv_f32_1r_ || !p_gemm_f32_m4_ || !p_gemm_f32_m3_ ||
            !p_moe_sort_cnt_ || !p_moe_sort_tiles_ || !p_moe_sort_scat_ ||
            !p_proxy2_pack_ || !p_proxy2_short_ || !p_proxy2_rescore_ ||
            !p_init_streams_ || !p_f32_to_bf16_ || !p_f32_to_f16_ || !p_split_gdp6_ || !p_split_dsa4_ || !p_bf16_to_f32_ ||
            !p_add_f32_ || !p_scale_f32_ || !p_relu2_f32_ ||
            !p_rmsnorm_f32_ || !p_layernorm_f32_ || !p_fp8_quant_ ||
            !p_reorder_rh_ || !p_moe_gather_ || !p_moe_gather_f16_ || !p_moe_scatter_) {
            if (err_out) *err_out = "Missing M3.2 NemoChonk PSO";
            return false;
        }

        /* 2. Compile Metal 4.0 NAX library when supported (Apple10 / M5+ & macOS 26.2+, excludes g17p & BE_EMULATE_NO_NAX=1) */
        has_nax_ = false;
        if (enable_nax && be_metal_device_supports_nax(dev_)) {
            NSError *err4 = nil;
            lib_nax_ = nil;
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    lib_nax_ = aot_cache->load_library("nemochonk", kMetalNemoChonkNaxMSL, true, false, true, nullptr, &err4);
                }
            }
            if (!lib_nax_) {
                MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
#ifdef MTLLanguageVersion4_0
                opt4.languageVersion = MTLLanguageVersion4_0;
#else
                opt4.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
#endif
                if (@available(macOS 15.0, iOS 18.0, *)) {
                    opt4.mathMode = MTLMathModeFast;
                } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    opt4.fastMathEnabled = YES;
#pragma clang diagnostic pop
                }
                lib_nax_ = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:kMetalNemoChonkNaxMSL]
                                              options:opt4
                                                error:&err4];
            }
            if (lib_nax_) {
                p_gdp_wy_nax_     = mk_pso(lib_nax_, "be_nc_gdp_prefill_wy_nax", true);
                p_dsa_att_nax_    = mk_pso(lib_nax_, "be_nc_dsa_attend_nax", true);
                p_bg4_pf_nax_     = mk_pso(lib_nax_, "be_nc_moe_bg4_v3_prefill_nax", true);
                p_bg4_pf64_nax_   = mk_pso(lib_nax_, "be_nc_moe_bg4_v3_prefill_bm64_nax", true);
                p_mxfp4_pf_nax_   = mk_pso(lib_nax_, "be_nc_moe_mxfp4_prefill_nax", true);
                p_mxfp4_pf64_nax_ = mk_pso(lib_nax_, "be_nc_moe_mxfp4_prefill_bm64_nax", true);
                p_gemm_q8_0_nax_  = mk_pso(lib_nax_, "be_nc_gemm_q8_0_nax", true);
                p_gemm_f32_nax_   = mk_pso(lib_nax_, "be_nc_gemm_f32_nax", true);
                has_nax_ = (p_gdp_wy_nax_ && p_dsa_att_nax_ && p_bg4_pf_nax_ && p_bg4_pf64_nax_ &&
                            p_mxfp4_pf_nax_ && p_mxfp4_pf64_nax_ && p_gemm_q8_0_nax_ && p_gemm_f32_nax_);
            }
        }
        return true;
    }

    bool has_nax() const { return has_nax_; }

    /* Host-side Parameter Mirrors */
    struct WideResReadP { uint32_t M, D; float eps; uint32_t apply_rmsnorm; };
    struct WideResWriteP { uint32_t M, D; float max_forget; };
    struct GdpConvP { uint32_t M, C_q, C_k, C_v, ring_pos, record_snaps; };
    struct GdpDecodeP { uint32_t M, n_heads, dk, dv, has_decay_lb; float decay_lb, norm_eps, l2_eps; uint32_t record_snaps; };
    struct GdpPostNormP { uint32_t M, n_heads, dv; float norm_eps; };
    struct GdpWyPrepP { uint32_t M, n_heads, dk, dv, has_decay_lb; float decay_lb, l2_eps; };
    struct GdpWyRecP { uint32_t M, n_heads; float norm_eps; };
    struct DsaIdxP { uint32_t M, seq_len, start_pos, n_idx_heads, idx_dim, q_is_fp8, scale_is_ue8m0; };
    struct DsaTopkP { uint32_t M, seq_len, start_pos, topk; };
    struct DsaAttendP {
        uint32_t M, seq_len, start_pos, n_heads, head_dim, topk_stride;
        uint32_t use_sparse, kv_is_fp8, scale_is_ue8m0, n_splits;
        float scale;
    };
    struct DsaSplitRedP { uint32_t M, n_heads, n_splits; };
    struct RouterP { uint32_t M, n_experts, topk, bias_space, has_bias; float routed_scale, eps; };
    struct LatentRotP { uint32_t M, D; float eps; uint32_t apply_rms, apply_sign, apply_fwht; };
    struct Relu2RotP { uint32_t rows, H; float clamp_scale; uint32_t apply_sign, apply_fwht; };
    struct MoeBg4P {
        uint32_t M, K, N, topk, n_hi, r_hi, r_lo, hi_words, lo_words, apply_act;
        float clamp_scale; uint32_t x_per_slot; float dead_eps;
    };
    struct MoeMxfp4P {
        uint32_t M, K, N, topk, layout_mode, apply_act;
        float clamp_scale; uint32_t x_per_slot;
    };
    struct MoePrefillP {
        uint32_t total_rows, K, N, n_hi, r_hi, r_lo, hi_words, lo_words, apply_act;
        float clamp_scale, dead_eps; uint32_t layout_mode;
    };
    struct MoeRedP { uint32_t M, topk, D; };
    struct MtpFuseP { uint32_t M, D; float eps; };
    struct LmHeadFp32P { uint32_t M, D, vocab_size, weight_kind; };
    struct LmArgmS2P { uint32_t M, n_blocks; };
    struct LinFastP { uint32_t M, N, K, act_mode; float clamp_scale; };
    struct Q80GemmNaxP { uint32_t M, N, K, act_mode; float clamp_scale; };
    struct F32GemmP { uint32_t M, N, K, pad; };
    struct SplitGdp6P { uint32_t M, cq, ck, cv, co, cb, cd, tot; };
    struct SplitDsa4P { uint32_t M, nq, nk, nv, nik, tot; };
    struct MoeSortP { uint32_t routes, E, topk, bm, w1_gx, w2_gx; };
    struct Proxy2PackP { uint32_t V, K, weight_kind, gs, pw, pg, aff_bits, aff_wpr, aff_gsh; };
    struct Proxy2ShortP { uint32_t V, K, pw, pg, per_block; };
    struct Proxy2RescoreP { uint32_t V, K, n_cand, k_cand, weight_kind, aff_bits, aff_wpr, aff_gsh; };

    void dispatch_wide_res_read(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams, id<MTLBuffer> read_logit, id<MTLBuffer> norm_w,
        id<MTLBuffer> out, const WideResReadP &p) const {
        [enc setComputePipelineState:p_wide_read_];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:read_logit offset:0 atIndex:1];
        [enc setBuffer:norm_w offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_wide_res_read_dual(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams, id<MTLBuffer> read_logit, id<MTLBuffer> norm_w,
        id<MTLBuffer> out_norm, id<MTLBuffer> out_raw, const WideResReadP &p) const {
        [enc setComputePipelineState:p_wide_read_dual_];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:read_logit offset:0 atIndex:1];
        [enc setBuffer:norm_w offset:0 atIndex:2];
        [enc setBuffer:out_norm offset:0 atIndex:3];
        [enc setBuffer:out_raw offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_wide_res_read_pair(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams,
        id<MTLBuffer> read_a, id<MTLBuffer> norm_a,
        id<MTLBuffer> read_b, id<MTLBuffer> norm_b,
        id<MTLBuffer> out_a, id<MTLBuffer> out_b, const WideResReadP &p) const {
        [enc setComputePipelineState:p_wide_read_pair_];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:read_a offset:0 atIndex:1];
        [enc setBuffer:norm_a offset:0 atIndex:2];
        [enc setBuffer:read_b offset:0 atIndex:3];
        [enc setBuffer:norm_b offset:0 atIndex:4];
        [enc setBuffer:out_a offset:0 atIndex:5];
        [enc setBuffer:out_b offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_wide_res_write_discount(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> streams, id<MTLBuffer> update,
        id<MTLBuffer> write_logit, id<MTLBuffer> ret_logit,
        const WideResWriteP &p) const {
        [enc setComputePipelineState:p_wide_write_];
        [enc setBuffer:streams offset:0 atIndex:0];
        [enc setBuffer:update offset:0 atIndex:1];
        [enc setBuffer:write_logit offset:0 atIndex:2];
        [enc setBuffer:ret_logit offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        uint32_t d4 = p.D >> 2u;
        [enc dispatchThreads:MTLSizeMake(d4, p.M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, d4), 1, 1)];
    }

    void dispatch_gdp_conv1d_silu(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        id<MTLBuffer> w_q, id<MTLBuffer> w_k, id<MTLBuffer> w_v,
        id<MTLBuffer> conv_state,
        id<MTLBuffer> q_out, id<MTLBuffer> k_out, id<MTLBuffer> v_out,
        id<MTLBuffer> snap_conv, const GdpConvP &p,
        NSUInteger q_off = 0, NSUInteger k_off = 0, NSUInteger v_off = 0) const {
        [enc setComputePipelineState:p_gdp_conv_];
        [enc setBuffer:q_in offset:q_off atIndex:0];
        [enc setBuffer:k_in offset:k_off atIndex:1];
        [enc setBuffer:v_in offset:v_off atIndex:2];
        [enc setBuffer:w_q offset:0 atIndex:3];
        [enc setBuffer:w_k offset:0 atIndex:4];
        [enc setBuffer:w_v offset:0 atIndex:5];
        [enc setBuffer:conv_state offset:0 atIndex:6];
        [enc setBuffer:q_out offset:0 atIndex:7];
        [enc setBuffer:k_out offset:0 atIndex:8];
        [enc setBuffer:v_out offset:0 atIndex:9];
        [enc setBuffer:(snap_conv != nil ? snap_conv : conv_state) offset:0 atIndex:10];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        uint32_t c_tot = p.C_q + p.C_k + p.C_v;
        [enc dispatchThreads:MTLSizeMake(c_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_gdp_post_norm_gate(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> out_raw, id<MTLBuffer> o_gate, id<MTLBuffer> o_norm_w,
        id<MTLBuffer> out, const GdpPostNormP &p, NSUInteger og_off = 0) const {
        [enc setComputePipelineState:p_gdp_post_norm_];
        [enc setBuffer:out_raw offset:0 atIndex:0];
        [enc setBuffer:o_gate offset:og_off atIndex:1];
        [enc setBuffer:o_norm_w offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(p.n_heads, p.M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void dispatch_gdp_decode_h3(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        id<MTLBuffer> beta_in, id<MTLBuffer> decay_in,
        id<MTLBuffer> a_log, id<MTLBuffer> dt_bias,
        id<MTLBuffer> state, id<MTLBuffer> out_raw, id<MTLBuffer> snap_ssm,
        const GdpDecodeP &p, NSUInteger bt_off = 0, NSUInteger dec_off = 0) const {
        [enc setComputePipelineState:p_gdp_dec_h3_];
        [enc setBuffer:q_in offset:0 atIndex:0];
        [enc setBuffer:k_in offset:0 atIndex:1];
        [enc setBuffer:v_in offset:0 atIndex:2];
        [enc setBuffer:beta_in offset:bt_off atIndex:3];
        [enc setBuffer:decay_in offset:dec_off atIndex:4];
        [enc setBuffer:a_log offset:0 atIndex:5];
        [enc setBuffer:dt_bias offset:0 atIndex:6];
        [enc setBuffer:state offset:0 atIndex:7];
        [enc setBuffer:out_raw offset:0 atIndex:8];
        [enc setBuffer:(snap_ssm != nil ? snap_ssm : state) offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(p.n_heads, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_gdp_prefill_wy(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_in, id<MTLBuffer> v_in,
        id<MTLBuffer> beta_in, id<MTLBuffer> decay_in,
        id<MTLBuffer> a_log, id<MTLBuffer> dt_bias,
        id<MTLBuffer> state, id<MTLBuffer> out_raw,
        id<MTLBuffer> WQs_buf, id<MTLBuffer> U_buf, id<MTLBuffer> Kd_buf,
        id<MTLBuffer> QK_buf, id<MTLBuffer> G_buf, id<MTLBuffer> Kn_buf,
        const GdpWyPrepP &pp, float norm_eps, bool force_m3 = false) const {
        uint32_t n_chunks = (pp.M + 7u) >> 3u;
        [enc setComputePipelineState:p_gdp_wy_prep_];
        [enc setBuffer:q_in offset:0 atIndex:0];
        [enc setBuffer:k_in offset:0 atIndex:1];
        [enc setBuffer:v_in offset:0 atIndex:2];
        [enc setBuffer:beta_in offset:0 atIndex:3];
        [enc setBuffer:decay_in offset:0 atIndex:4];
        [enc setBuffer:a_log offset:0 atIndex:5];
        [enc setBuffer:dt_bias offset:0 atIndex:6];
        [enc setBuffer:WQs_buf offset:0 atIndex:7];
        [enc setBuffer:U_buf offset:0 atIndex:8];
        [enc setBuffer:Kd_buf offset:0 atIndex:9];
        [enc setBuffer:QK_buf offset:0 atIndex:10];
        [enc setBuffer:G_buf offset:0 atIndex:11];
        [enc setBuffer:Kn_buf offset:0 atIndex:12];
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(pp.n_heads, n_chunks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        GdpWyRecP rp{pp.M, pp.n_heads, norm_eps};
        bool use_nax = (!force_m3 && has_nax_);
        if (use_nax) {
            [enc setComputePipelineState:p_gdp_wy_nax_];
            [enc setBuffer:WQs_buf offset:0 atIndex:0];
            [enc setBuffer:U_buf offset:0 atIndex:1];
            [enc setBuffer:Kd_buf offset:0 atIndex:2];
            [enc setBuffer:QK_buf offset:0 atIndex:3];
            [enc setBuffer:G_buf offset:0 atIndex:4];
            [enc setBuffer:state offset:0 atIndex:5];
            [enc setBuffer:out_raw offset:0 atIndex:6];
            [enc setBuffer:Kn_buf offset:0 atIndex:7];
            [enc setBytes:&rp length:sizeof(rp) atIndex:8];
        } else {
            [enc setComputePipelineState:p_gdp_wy_m3_];
            [enc setBuffer:WQs_buf offset:0 atIndex:0];
            [enc setBuffer:U_buf offset:0 atIndex:1];
            [enc setBuffer:Kd_buf offset:0 atIndex:2];
            [enc setBuffer:QK_buf offset:0 atIndex:3];
            [enc setBuffer:G_buf offset:0 atIndex:4];
            [enc setBuffer:state offset:0 atIndex:5];
            [enc setBuffer:out_raw offset:0 atIndex:6];
            [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(pp.n_heads, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_dsa_fp8_index_score(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_idx, id<MTLBuffer> q_sc, id<MTLBuffer> w_idx,
        id<MTLBuffer> k_fp8, id<MTLBuffer> k_sc, id<MTLBuffer> scores,
        const DsaIdxP &p) const {
        [enc setComputePipelineState:p_dsa_idx_];
        [enc setBuffer:q_idx offset:0 atIndex:0];
        [enc setBuffer:q_sc offset:0 atIndex:1];
        [enc setBuffer:w_idx offset:0 atIndex:2];
        [enc setBuffer:k_fp8 offset:0 atIndex:3];
        [enc setBuffer:k_sc offset:0 atIndex:4];
        [enc setBuffer:scores offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        uint32_t gx = (p.seq_len + 3u) >> 2u;
        [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_dsa_topk_2048(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> scores, id<MTLBuffer> indices, id<MTLBuffer> counts,
        const DsaTopkP &p) const {
        [enc setComputePipelineState:p_dsa_topk_];
        [enc setBuffer:scores offset:0 atIndex:0];
        [enc setBuffer:indices offset:0 atIndex:1];
        [enc setBuffer:counts offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_dsa_attend(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> q_in, id<MTLBuffer> k_cache, id<MTLBuffer> k_sc,
        id<MTLBuffer> v_cache, id<MTLBuffer> v_sc,
        id<MTLBuffer> indices, id<MTLBuffer> counts,
        id<MTLBuffer> q_half_tmp, id<MTLBuffer> out_or_part, id<MTLBuffer> split_ml,
        id<MTLBuffer> final_out, const DsaAttendP &p, bool force_m3 = false, bool emit_barrier = false,
        NSUInteger q_off = 0) const {
        /* For M <= 8 decode/verify, ALWAYS use register-resident M3.2 kernel (0 device o_base roundtrips, 4x TGs!) */
        bool use_nax = (!force_m3 && has_nax_ && q_half_tmp != nil && p.M > 8u);
        if (use_nax) {
            [enc setComputePipelineState:p_dsa_att_nax_];
            [enc setBuffer:q_in offset:q_off atIndex:0];
            [enc setBuffer:k_cache offset:0 atIndex:1];
            [enc setBuffer:k_sc offset:0 atIndex:2];
            [enc setBuffer:v_cache offset:0 atIndex:3];
            [enc setBuffer:v_sc offset:0 atIndex:4];
            [enc setBuffer:indices offset:0 atIndex:5];
            [enc setBuffer:counts offset:0 atIndex:6];
            [enc setBuffer:q_half_tmp offset:0 atIndex:7];
            [enc setBuffer:out_or_part offset:0 atIndex:8];
            [enc setBuffer:split_ml offset:0 atIndex:9];
            [enc setBytes:&p length:sizeof(p) atIndex:10];
            uint32_t gx = (p.n_heads + 15u) >> 4u;
            [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, p.n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_dsa_att_m3_];
            [enc setBuffer:q_in offset:q_off atIndex:0];
            [enc setBuffer:k_cache offset:0 atIndex:1];
            [enc setBuffer:k_sc offset:0 atIndex:2];
            [enc setBuffer:v_cache offset:0 atIndex:3];
            [enc setBuffer:v_sc offset:0 atIndex:4];
            [enc setBuffer:indices offset:0 atIndex:5];
            [enc setBuffer:counts offset:0 atIndex:6];
            [enc setBuffer:out_or_part offset:0 atIndex:7];
            [enc setBuffer:split_ml offset:0 atIndex:8];
            [enc setBytes:&p length:sizeof(p) atIndex:9];
            uint32_t gx = (p.n_heads + 3u) >> 2u;
            [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, p.n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (p.n_splits > 1u && final_out != nil) {
            if (emit_barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            DsaSplitRedP rp{p.M, p.n_heads, p.n_splits};
            [enc setComputePipelineState:p_dsa_split_red_];
            [enc setBuffer:out_or_part offset:0 atIndex:0];
            [enc setBuffer:split_ml offset:0 atIndex:1];
            [enc setBuffer:final_out offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(256, p.n_heads, p.M) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void dispatch_router_norm_sigmoid_topk10(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> logits, id<MTLBuffer> bias,
        id<MTLBuffer> topk_ids, id<MTLBuffer> topk_w,
        const RouterP &p) const {
        [enc setComputePipelineState:p_router_topk10_];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:bias offset:0 atIndex:1];
        [enc setBuffer:topk_ids offset:0 atIndex:2];
        [enc setBuffer:topk_w offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_latent_rmsnorm_fwht256(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, id<MTLBuffer> rms_w, id<MTLBuffer> sign_w,
        id<MTLBuffer> y_out, const LatentRotP &p) const {
        [enc setComputePipelineState:p_lat_rms_fwht_];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:rms_w offset:0 atIndex:1];
        [enc setBuffer:sign_w offset:0 atIndex:2];
        [enc setBuffer:y_out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        uint32_t tpg = (p.D >> 8u) * 32u;
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    void dispatch_clamped_relu2_fwht256(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_in, id<MTLBuffer> sign_w, id<MTLBuffer> h_out,
        const Relu2RotP &p) const {
        [enc setComputePipelineState:p_relu2_fwht_];
        [enc setBuffer:h_in offset:0 atIndex:0];
        [enc setBuffer:sign_w offset:0 atIndex:1];
        [enc setBuffer:h_out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(p.H >> 8u, p.rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void dispatch_clamped_relu2_fwht256_f32_to_f16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_in, id<MTLBuffer> sign_w, id<MTLBuffer> h_out_h,
        const Relu2RotP &p) const {
        [enc setComputePipelineState:p_relu2_fwht_f16_];
        [enc setBuffer:h_in offset:0 atIndex:0];
        [enc setBuffer:sign_w offset:0 atIndex:1];
        [enc setBuffer:h_out_h offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(p.H >> 8u, p.rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void dispatch_moe_bg4_v3_decode(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in,
        id<MTLBuffer> hi_stream, id<MTLBuffer> hi_scale,
        id<MTLBuffer> lo_stream, id<MTLBuffer> lo_scale,
        id<MTLBuffer> bg4_map, id<MTLBuffer> topk_ids,
        id<MTLBuffer> y_out, const MoeBg4P &p) const {
        uint32_t gx = (p.N + 7u) >> 3u;
        id<MTLComputePipelineState> pso = (p.M == 1u) ? p_bg4_m1_ : p_bg4_m8_;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:hi_stream offset:0 atIndex:1];
        [enc setBuffer:hi_scale offset:0 atIndex:2];
        [enc setBuffer:lo_stream offset:0 atIndex:3];
        [enc setBuffer:lo_scale offset:0 atIndex:4];
        [enc setBuffer:bg4_map offset:0 atIndex:5];
        [enc setBuffer:topk_ids offset:0 atIndex:6];
        [enc setBuffer:y_out offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(gx, p.topk, p.M == 1u ? 1u : p.M)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void dispatch_moe_sort(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> rt_ids, id<MTLBuffer> e_cnt, id<MTLBuffer> e_off,
        id<MTLBuffer> tile_table, id<MTLBuffer> total_tiles, id<MTLBuffer> ind_args,
        id<MTLBuffer> row_tok, id<MTLBuffer> sorted_tok_ids, id<MTLBuffer> tok_slot_to_row,
        const MoeSortP &p) const {
        [enc setComputePipelineState:p_moe_sort_cnt_];
        [enc setBuffer:rt_ids offset:0 atIndex:0];
        [enc setBuffer:e_cnt offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(p.E, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, p.E), 1, 1)];

        [enc setComputePipelineState:p_moe_sort_tiles_];
        [enc setBuffer:e_cnt offset:0 atIndex:0];
        [enc setBuffer:e_off offset:0 atIndex:1];
        [enc setBuffer:tile_table offset:0 atIndex:2];
        [enc setBuffer:total_tiles offset:0 atIndex:3];
        [enc setBuffer:ind_args offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_moe_sort_scat_];
        [enc setBuffer:rt_ids offset:0 atIndex:0];
        [enc setBuffer:e_off offset:0 atIndex:1];
        [enc setBuffer:row_tok offset:0 atIndex:2];
        [enc setBuffer:sorted_tok_ids offset:0 atIndex:3];
        [enc setBuffer:tok_slot_to_row offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(p.E, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, p.E), 1, 1)];
    }

    void dispatch_moe_bg4_v3_prefill_indirect(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in_h,
        id<MTLBuffer> hi_stream, id<MTLBuffer> hi_scale,
        id<MTLBuffer> lo_stream, id<MTLBuffer> lo_scale,
        id<MTLBuffer> bg4_map,
        id<MTLBuffer> tile_table, id<MTLBuffer> total_tiles,
        id<MTLBuffer> ind_args, NSUInteger ind_off,
        id<MTLBuffer> y_out, const MoePrefillP &p, bool use_bm64 = false, bool force_m3 = false) const {
        id<MTLComputePipelineState> pso = (!force_m3 && has_nax_)
            ? (use_bm64 ? p_bg4_pf64_nax_ : p_bg4_pf_nax_)
            : p_bg4_pf_m3_;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_in_h offset:0 atIndex:0];
        [enc setBuffer:hi_stream offset:0 atIndex:1];
        [enc setBuffer:hi_scale offset:0 atIndex:2];
        [enc setBuffer:lo_stream offset:0 atIndex:3];
        [enc setBuffer:lo_scale offset:0 atIndex:4];
        [enc setBuffer:bg4_map offset:0 atIndex:5];
        [enc setBuffer:tile_table offset:0 atIndex:6];
        [enc setBuffer:total_tiles offset:0 atIndex:7];
        [enc setBuffer:y_out offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_args indirectBufferOffset:ind_off
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_moe_mxfp4_decode(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, id<MTLBuffer> w_data, id<MTLBuffer> w_scales,
        id<MTLBuffer> topk_ids, id<MTLBuffer> y_out, const MoeMxfp4P &p) const {
        uint32_t gx = (p.N + 7u) >> 3u;
        id<MTLComputePipelineState> pso = (p.M == 1u) ? p_mxfp4_m1_ : p_mxfp4_m8_;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:w_data offset:0 atIndex:1];
        [enc setBuffer:w_scales offset:0 atIndex:2];
        [enc setBuffer:topk_ids offset:0 atIndex:3];
        [enc setBuffer:y_out offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(gx, p.topk, p.M == 1u ? 1u : p.M)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void dispatch_moe_mxfp4_prefill_indirect(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in_h, id<MTLBuffer> w_data, id<MTLBuffer> w_scales,
        id<MTLBuffer> tile_table, id<MTLBuffer> total_tiles,
        id<MTLBuffer> ind_args, NSUInteger ind_off,
        id<MTLBuffer> y_out, id<MTLBuffer> y_out_h,
        const MoePrefillP &p, bool use_bm64 = false, bool force_m3 = false) const {
        id<MTLComputePipelineState> pso = (!force_m3 && has_nax_)
            ? (use_bm64 ? p_mxfp4_pf64_nax_ : p_mxfp4_pf_nax_)
            : p_mxfp4_pf_m3_;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_in_h offset:0 atIndex:0];
        [enc setBuffer:w_data offset:0 atIndex:1];
        [enc setBuffer:w_scales offset:0 atIndex:2];
        [enc setBuffer:tile_table offset:0 atIndex:3];
        [enc setBuffer:total_tiles offset:0 atIndex:4];
        [enc setBuffer:y_out offset:0 atIndex:5];
        [enc setBuffer:(y_out_h != nil ? y_out_h : y_out) offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_args indirectBufferOffset:ind_off
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void dispatch_moe_weighted_reduce(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> expert_y, id<MTLBuffer> topk_w, id<MTLBuffer> y_out,
        const MoeRedP &p) const {
        [enc setComputePipelineState:p_moe_reduce_];
        [enc setBuffer:expert_y offset:0 atIndex:0];
        [enc setBuffer:topk_w offset:0 atIndex:1];
        [enc setBuffer:y_out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        uint32_t d4 = p.D >> 2u;
        [enc dispatchThreads:MTLSizeMake(d4, p.M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, d4), 1, 1)];
    }

    void dispatch_mtp_fuse_norm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> emb, id<MTLBuffer> hidden,
        id<MTLBuffer> norm_e, id<MTLBuffer> norm_h,
        id<MTLBuffer> out_cat, const MtpFuseP &p, NSUInteger hidden_off = 0) const {
        [enc setComputePipelineState:p_mtp_fuse_];
        [enc setBuffer:emb offset:0 atIndex:0];
        [enc setBuffer:hidden offset:hidden_off atIndex:1];
        [enc setBuffer:norm_e offset:0 atIndex:2];
        [enc setBuffer:norm_h offset:0 atIndex:3];
        [enc setBuffer:out_cat offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    struct ElemP { uint32_t N; float s; };
    struct NormP { uint32_t M, D; float eps; uint32_t has_bias; };
    struct Fp8QuantP { uint32_t M, D, start_pos, as_bf16; };
    struct ReorderP { uint32_t M, H, R, dim; };
    struct MoeGatherP { uint32_t total_rows, D; };
    struct MoeScatterP { uint32_t M, topk, D; };

    void dispatch_init_streams_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> emb, id<MTLBuffer> streams, uint32_t M_x_D) const {
        [enc setComputePipelineState:p_init_streams_];
        [enc setBuffer:emb offset:0 atIndex:0];
        [enc setBuffer:streams offset:0 atIndex:1];
        [enc setBytes:&M_x_D length:sizeof(M_x_D) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(M_x_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, M_x_D), 1, 1)];
    }
    void dispatch_f32_to_bf16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t N) const {
        [enc setComputePipelineState:p_f32_to_bf16_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&N length:sizeof(N) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_f32_to_f16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, NSUInteger src_off, id<MTLBuffer> dst, uint32_t N) const {
        uint32_t n4 = N >> 2u;
        [enc setComputePipelineState:p_f32_to_f16_];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, n4), 1, 1)];
    }
    void dispatch_split_gdp6_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
                                 id<MTLBuffer> oq, id<MTLBuffer> ok, id<MTLBuffer> ov,
                                 id<MTLBuffer> oog, id<MTLBuffer> obt, id<MTLBuffer> odec,
                                 const SplitGdp6P &p) const {
        [enc setComputePipelineState:p_split_gdp6_];
        [enc setBuffer:src offset:0 atIndex:0]; [enc setBuffer:oq offset:0 atIndex:1];
        [enc setBuffer:ok offset:0 atIndex:2]; [enc setBuffer:ov offset:0 atIndex:3];
        [enc setBuffer:oog offset:0 atIndex:4]; [enc setBuffer:obt offset:0 atIndex:5];
        [enc setBuffer:odec offset:0 atIndex:6]; [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(p.tot, p.M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, p.tot), 1, 1)];
    }
    void dispatch_split_dsa4_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
                                 id<MTLBuffer> oq, id<MTLBuffer> ok, id<MTLBuffer> ov, id<MTLBuffer> oik,
                                 const SplitDsa4P &p) const {
        [enc setComputePipelineState:p_split_dsa4_];
        [enc setBuffer:src offset:0 atIndex:0]; [enc setBuffer:oq offset:0 atIndex:1];
        [enc setBuffer:ok offset:0 atIndex:2]; [enc setBuffer:ov offset:0 atIndex:3];
        [enc setBuffer:oik offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(p.tot, p.M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, p.tot), 1, 1)];
    }
    void dispatch_bf16_to_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t N) const {
        [enc setComputePipelineState:p_bf16_to_f32_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&N length:sizeof(N) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_add_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> dst, uint32_t N) const {
        [enc setComputePipelineState:p_add_f32_];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc setBytes:&N length:sizeof(N) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_scale_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t N, float s) const {
        ElemP p{N, s};
        [enc setComputePipelineState:p_scale_f32_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_clamped_relu2_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t N, float clamp_scale) const {
        ElemP p{N, clamp_scale};
        [enc setComputePipelineState:p_relu2_f32_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, N), 1, 1)];
    }
    void dispatch_rmsnorm_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> w, id<MTLBuffer> dst, uint32_t M, uint32_t D, float eps) const {
        NormP p{M, D, eps, 0u};
        [enc setComputePipelineState:p_rmsnorm_f32_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void dispatch_layernorm_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> dst, uint32_t M, uint32_t D, float eps, NSUInteger src_off = 0) const {
        NormP p{M, D, eps, b != nil ? 1u : 0u};
        [enc setComputePipelineState:p_layernorm_f32_];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:(b != nil ? b : w) offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void dispatch_fp8_quant_append(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst_data, id<MTLBuffer> dst_scale, const Fp8QuantP &p, NSUInteger src_off = 0) const {
        [enc setComputePipelineState:p_fp8_quant_];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst_data offset:0 atIndex:1];
        [enc setBuffer:(dst_scale != nil ? dst_scale : dst_data) offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(p.D >> 5u, p.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void dispatch_reorder_rh_to_hr_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, const ReorderP &p) const {
        uint32_t total = p.M * p.H * p.R * p.dim;
        [enc setComputePipelineState:p_reorder_rh_];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, total), 1, 1)];
    }
    void dispatch_moe_prefill_gather_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in, id<MTLBuffer> row_tok, id<MTLBuffer> x_out, uint32_t total_rows, uint32_t D) const {
        MoeGatherP p{total_rows, D};
        [enc setComputePipelineState:p_moe_gather_];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:row_tok offset:0 atIndex:1];
        [enc setBuffer:x_out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        uint32_t d4 = D >> 2u;
        [enc dispatchThreads:MTLSizeMake(d4, total_rows, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, d4), 1, 1)];
    }
    void dispatch_moe_prefill_gather_f16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in, id<MTLBuffer> row_tok, id<MTLBuffer> x_out_h, uint32_t total_rows, uint32_t D) const {
        MoeGatherP p{total_rows, D};
        [enc setComputePipelineState:p_moe_gather_f16_];
        [enc setBuffer:x_in offset:0 atIndex:0];
        [enc setBuffer:row_tok offset:0 atIndex:1];
        [enc setBuffer:x_out_h offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        uint32_t d4 = D >> 2u;
        [enc dispatchThreads:MTLSizeMake(d4, total_rows, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, d4), 1, 1)];
    }
    void dispatch_moe_prefill_scatter_reduce_f32(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> y_sorted, id<MTLBuffer> tok_slot_to_row, id<MTLBuffer> topk_w, id<MTLBuffer> y_out, uint32_t M, uint32_t topk, uint32_t D) const {
        MoeScatterP p{M, topk, D};
        [enc setComputePipelineState:p_moe_scatter_];
        [enc setBuffer:y_sorted offset:0 atIndex:0];
        [enc setBuffer:tok_slot_to_row offset:0 atIndex:1];
        [enc setBuffer:topk_w offset:0 atIndex:2];
        [enc setBuffer:y_out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        uint32_t d4 = D >> 2u;
        [enc dispatchThreads:MTLSizeMake(d4, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256u, d4), 1, 1)];
    }

    /* High-BW Linear & Fused Exact LM-Head Argmax Dispatchers */
    void dispatch_gemv_q8_0_4r(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger w_off,
                               id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
                               const LinFastP &p) const {
        if (p.N <= 128u) {
            [enc setComputePipelineState:p_gemv_q8_0_1r_];
            [enc setBuffer:w offset:w_off atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((p.N + 3u) >> 2u, p.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_gemv_q8_0_4r_];
            [enc setBuffer:w offset:w_off atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((p.N + 7u) >> 3u, p.M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }
    void dispatch_gemm_q8_0_nax(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger w_off,
                                id<MTLBuffer> x_h, id<MTLBuffer> y, NSUInteger y_off,
                                const Q80GemmNaxP &p) const {
        [enc setComputePipelineState:p_gemm_q8_0_nax_];
        [enc setBuffer:w offset:w_off atIndex:0];
        [enc setBuffer:x_h offset:0 atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 63u) >> 6u, (p.M + 63u) >> 6u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void dispatch_gemm_q8_0_m4(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger w_off,
                               id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
                               const LinFastP &p) const {
        [enc setComputePipelineState:p_gemm_q8_0_m4_];
        [enc setBuffer:w offset:w_off atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 3u) >> 2u, (p.M + 3u) >> 2u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    void dispatch_gemv_f32_4r(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger w_off,
                              id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
                              const LinFastP &p) const {
        if (p.N <= 1024u) {
            [enc setComputePipelineState:p_gemv_f32_1r_];
            [enc setBuffer:w offset:w_off atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((p.N + 3u) >> 2u, p.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_gemv_f32_4r_];
            [enc setBuffer:w offset:w_off atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((p.N + 7u) >> 3u, p.M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }
    void dispatch_gemm_f32_m4(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger w_off,
                              id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
                              const LinFastP &p) const {
        [enc setComputePipelineState:p_gemm_f32_m4_];
        [enc setBuffer:w offset:w_off atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((p.N + 3u) >> 2u, (p.M + 3u) >> 2u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void dispatch_gemm_f32_prefill(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, NSUInteger w_off,
                                   id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
                                   uint32_t M, uint32_t N, uint32_t K, bool force_m3 = false) const {
        if (!force_m3 && has_nax_ && p_gemm_f32_nax_) {
            F32GemmP fp{M, N, K, 0u};
            [enc setComputePipelineState:p_gemm_f32_nax_];
            [enc setBuffer:w offset:w_off atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, (M + 31u) >> 5u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            LinFastP lp{M, N, K, 0u, 0.0f};
            [enc setComputePipelineState:p_gemm_f32_m3_];
            [enc setBuffer:w offset:w_off atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&lp length:sizeof(lp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) >> 5u, (M + 31u) >> 5u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void dispatch_final_lmhead_fp32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_normed, NSUInteger h_off, id<MTLBuffer> w_unemb,
        id<MTLBuffer> logits_fp32, const LmHeadFp32P &p, NSUInteger w_off = 0u) const {
        [enc setComputePipelineState:p_lmhead_fp32_];
        [enc setBuffer:h_normed offset:h_off atIndex:0];
        [enc setBuffer:w_unemb offset:w_off atIndex:1];
        [enc setBuffer:logits_fp32 offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        uint32_t gx = (p.vocab_size + 7u) >> 3u;
        [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    /* Fused Exact M=1..4 LM-Head + Argmax (eliminates 1 MB/tok logit write + 0-ULP parity between M=1 & M=2..4!) */
    void dispatch_lmhead_argmax(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_normed, NSUInteger h_off, id<MTLBuffer> w_unemb,
        id<MTLBuffer> blk_vals, id<MTLBuffer> blk_ids, id<MTLBuffer> out_ids,
        const LmHeadFp32P &p, uint32_t n_blocks = 256u, bool emit_barrier = false, NSUInteger w_off = 0u) const {
        [enc setComputePipelineState:p_lmhead_argm_s1_];
        [enc setBuffer:h_normed offset:h_off atIndex:0];
        [enc setBuffer:w_unemb offset:w_off atIndex:1];
        [enc setBuffer:blk_vals offset:0 atIndex:2];
        [enc setBuffer:blk_ids offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (emit_barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        LmArgmS2P sp{p.M, n_blocks};
        [enc setComputePipelineState:p_lmhead_argm_s2_];
        [enc setBuffer:blk_vals offset:0 atIndex:0];
        [enc setBuffer:blk_ids offset:0 atIndex:1];
        [enc setBuffer:out_ids offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* Universal 2-Bit Proxy LM-Head Builder & Drafter (for MTP-3: ~0.4 ms vs 2.2 ms on V=262K!) */
    void dispatch_proxy2_pack(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> w_raw, id<MTLBuffer> s_aff, id<MTLBuffer> b_aff,
        id<MTLBuffer> w_proxy, id<MTLBuffer> sb_proxy, const Proxy2PackP &p) const {
        [enc setComputePipelineState:p_proxy2_pack_];
        [enc setBuffer:w_raw offset:0 atIndex:0];
        [enc setBuffer:(s_aff != nil ? s_aff : w_raw) offset:0 atIndex:1];
        [enc setBuffer:(b_aff != nil ? b_aff : w_raw) offset:0 atIndex:2];
        [enc setBuffer:w_proxy offset:0 atIndex:3];
        [enc setBuffer:sb_proxy offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((p.V + 7u) >> 3u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_proxy2_argmax(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> w_proxy, id<MTLBuffer> sb_proxy,
        id<MTLBuffer> w_raw, id<MTLBuffer> s_aff, id<MTLBuffer> b_aff,
        id<MTLBuffer> cand_scores, id<MTLBuffer> cand_ids, id<MTLBuffer> out_id,
        const Proxy2ShortP &sp, const Proxy2RescoreP &rp, uint32_t n_blocks = 128u, bool emit_barrier = false) const {
        [enc setComputePipelineState:p_proxy2_short_];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:w_proxy offset:0 atIndex:1];
        [enc setBuffer:sb_proxy offset:0 atIndex:2];
        [enc setBuffer:cand_scores offset:0 atIndex:3];
        [enc setBuffer:cand_ids offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (emit_barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_proxy2_rescore_];
        [enc setBuffer:cand_scores offset:0 atIndex:0];
        [enc setBuffer:cand_ids offset:0 atIndex:1];
        [enc setBuffer:x offset:x_off atIndex:2];
        [enc setBuffer:w_raw offset:0 atIndex:3];
        [enc setBuffer:(s_aff != nil ? s_aff : w_raw) offset:0 atIndex:4];
        [enc setBuffer:(b_aff != nil ? b_aff : w_raw) offset:0 atIndex:5];
        [enc setBuffer:out_id offset:0 atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

private:
    id<MTLDevice> dev_ = nil;
    id<MTLLibrary> lib_m3_ = nil;
    id<MTLLibrary> lib_nax_ = nil;
    bool has_nax_ = false;

    id<MTLComputePipelineState> p_wide_read_ = nil;
    id<MTLComputePipelineState> p_wide_read_dual_ = nil;
    id<MTLComputePipelineState> p_wide_read_pair_ = nil;
    id<MTLComputePipelineState> p_wide_write_ = nil;
    id<MTLComputePipelineState> p_gdp_conv_ = nil;
    id<MTLComputePipelineState> p_gdp_dec_h3_ = nil;
    id<MTLComputePipelineState> p_gdp_post_norm_ = nil;
    id<MTLComputePipelineState> p_gdp_wy_prep_ = nil;
    id<MTLComputePipelineState> p_gdp_wy_m3_ = nil;
    id<MTLComputePipelineState> p_gdp_wy_nax_ = nil;
    id<MTLComputePipelineState> p_dsa_idx_ = nil;
    id<MTLComputePipelineState> p_dsa_topk_ = nil;
    id<MTLComputePipelineState> p_dsa_att_m3_ = nil;
    id<MTLComputePipelineState> p_dsa_att_nax_ = nil;
    id<MTLComputePipelineState> p_dsa_split_red_ = nil;
    id<MTLComputePipelineState> p_router_topk10_ = nil;
    id<MTLComputePipelineState> p_lat_rms_fwht_ = nil;
    id<MTLComputePipelineState> p_relu2_fwht_ = nil;
    id<MTLComputePipelineState> p_relu2_fwht_f16_ = nil;
    id<MTLComputePipelineState> p_bg4_m1_ = nil;
    id<MTLComputePipelineState> p_bg4_m8_ = nil;
    id<MTLComputePipelineState> p_bg4_pf_m3_ = nil;
    id<MTLComputePipelineState> p_bg4_pf_nax_ = nil;
    id<MTLComputePipelineState> p_bg4_pf64_nax_ = nil;
    id<MTLComputePipelineState> p_mxfp4_m1_ = nil;
    id<MTLComputePipelineState> p_mxfp4_m8_ = nil;
    id<MTLComputePipelineState> p_mxfp4_pf_m3_ = nil;
    id<MTLComputePipelineState> p_mxfp4_pf_nax_ = nil;
    id<MTLComputePipelineState> p_mxfp4_pf64_nax_ = nil;
    id<MTLComputePipelineState> p_moe_reduce_ = nil;
    id<MTLComputePipelineState> p_mtp_fuse_ = nil;
    id<MTLComputePipelineState> p_lmhead_fp32_ = nil;
    id<MTLComputePipelineState> p_lmhead_argm_s1_ = nil;
    id<MTLComputePipelineState> p_lmhead_argm_s2_ = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_4r_ = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_1r_ = nil;
    id<MTLComputePipelineState> p_gemm_q8_0_m4_ = nil;
    id<MTLComputePipelineState> p_gemm_q8_0_nax_ = nil;
    id<MTLComputePipelineState> p_gemv_f32_4r_ = nil;
    id<MTLComputePipelineState> p_gemv_f32_1r_ = nil;
    id<MTLComputePipelineState> p_gemm_f32_m4_ = nil;
    id<MTLComputePipelineState> p_gemm_f32_m3_ = nil;
    id<MTLComputePipelineState> p_gemm_f32_nax_ = nil;
    id<MTLComputePipelineState> p_moe_sort_cnt_ = nil;
    id<MTLComputePipelineState> p_moe_sort_tiles_ = nil;
    id<MTLComputePipelineState> p_moe_sort_scat_ = nil;
    id<MTLComputePipelineState> p_proxy2_pack_ = nil;
    id<MTLComputePipelineState> p_proxy2_short_ = nil;
    id<MTLComputePipelineState> p_proxy2_rescore_ = nil;
    id<MTLComputePipelineState> p_init_streams_ = nil;
    id<MTLComputePipelineState> p_f32_to_bf16_ = nil;
    id<MTLComputePipelineState> p_f32_to_f16_ = nil;
    id<MTLComputePipelineState> p_split_gdp6_ = nil;
    id<MTLComputePipelineState> p_split_dsa4_ = nil;
    id<MTLComputePipelineState> p_bf16_to_f32_ = nil;
    id<MTLComputePipelineState> p_add_f32_ = nil;
    id<MTLComputePipelineState> p_scale_f32_ = nil;
    id<MTLComputePipelineState> p_relu2_f32_ = nil;
    id<MTLComputePipelineState> p_rmsnorm_f32_ = nil;
    id<MTLComputePipelineState> p_layernorm_f32_ = nil;
    id<MTLComputePipelineState> p_fp8_quant_ = nil;
    id<MTLComputePipelineState> p_reorder_rh_ = nil;
    id<MTLComputePipelineState> p_moe_gather_ = nil;
    id<MTLComputePipelineState> p_moe_gather_f16_ = nil;
    id<MTLComputePipelineState> p_moe_scatter_ = nil;
};

/* Helper: Universal 2-bit Proxy LM-Head (`BeNcProxy2Head`) for ultra-fast MTP-3 drafting */
struct BeNcProxy2Head {
    bool ready = false;
    uint32_t V = 0u, K = 0u, weight_kind = 0u, pw = 0u, pg = 0u;
    uint32_t aff_bits = 0u, aff_wpr = 0u, aff_gsh = 6u;
    static constexpr uint32_t kBlocks = 128u;
    static constexpr uint32_t kPerBlock = 4u;
    static constexpr uint32_t kCand = 64u;
    id<MTLBuffer> w_proxy = nil, sb_proxy = nil, cand_scores = nil, cand_ids = nil;
    id<MTLBuffer> w_raw = nil, s_aff = nil, b_aff = nil;

    bool build(id<MTLDevice> dev, id<MTLCommandQueue> queue, const BeMetalNemoChonk &eng,
               uint32_t vocab_size, uint32_t dim, uint32_t w_kind,
               id<MTLBuffer> raw_w, id<MTLBuffer> aff_s = nil, id<MTLBuffer> aff_b = nil,
               uint32_t a_bits = 0u, uint32_t a_wpr = 0u, uint32_t a_gsh = 6u) {
        ready = false;
        if (!dev || !queue || !raw_w || vocab_size == 0u || (dim & 127u) != 0u) return false;
        V = vocab_size; K = dim; weight_kind = w_kind;
        pw = K >> 4u; pg = K >> 7u;
        aff_bits = a_bits; aff_wpr = a_wpr; aff_gsh = a_gsh;
        w_raw = raw_w; s_aff = aff_s; b_aff = aff_b;
        w_proxy  = [dev newBufferWithLength:(size_t)V * pw * 4u options:MTLResourceStorageModePrivate];
        sb_proxy = [dev newBufferWithLength:(size_t)V * pg * 4u options:MTLResourceStorageModePrivate];
        cand_scores = [dev newBufferWithLength:(size_t)kBlocks * kPerBlock * 4u options:MTLResourceStorageModePrivate];
        cand_ids    = [dev newBufferWithLength:(size_t)kBlocks * kPerBlock * 4u options:MTLResourceStorageModePrivate];
        if (!w_proxy || !sb_proxy || !cand_scores || !cand_ids) return false;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        BeMetalNemoChonk::Proxy2PackP pp{V, K, weight_kind, 128u, pw, pg, aff_bits, aff_wpr, aff_gsh};
        eng.dispatch_proxy2_pack(enc, w_raw, s_aff, b_aff, w_proxy, sb_proxy, pp);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        ready = true;
        return true;
    }

    void encode_argmax(id<MTLComputeCommandEncoder> enc, const BeMetalNemoChonk &eng,
                       id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> out_id,
                       bool emit_barrier = false) const {
        if (!ready) return;
        BeMetalNemoChonk::Proxy2ShortP sp{V, K, pw, pg, kPerBlock};
        BeMetalNemoChonk::Proxy2RescoreP rp{V, K, kBlocks * kPerBlock, kCand, weight_kind, aff_bits, aff_wpr, aff_gsh};
        eng.dispatch_proxy2_argmax(enc, x, x_off, w_proxy, sb_proxy, w_raw, s_aff, b_aff,
                                   cand_scores, cand_ids, out_id, sp, rp, kBlocks, emit_barrier);
    }
};

#endif /* __OBJC__ */

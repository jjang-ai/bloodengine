#pragma once
/* ============================================================================
 * BloodEngine Native Compressed GPU Metal EXL3 Engine (Apple7 M1 - Apple10 M5)
 *   - Clean-room zero-BF16-expansion EXL3 trellis runtime (kind=23 linear, kind=24 1D embed)
 *   - Linear-algebraic factoring: y = diag(sv/128) * H_128 * (T^T * (H_128 * diag(su) * x))
 *   - Zero CPU 2D FWHT-128 at load (~3-4x lower RAM, ~39x faster load)
 *   - Wave 10E Roofline Universal EXL3 (ALL bpw 1.0..8.0 bpw / bits2=2..16!):
 *       * Lazy-cached Metal Function Constants (FC_BITS2, FC_VARIANT) across ALL 5 kernels!
 *       * bits2==8 (4.0 bpw): 1 simd_shuffle/tile, 1 uint32 load/lane
 *       * ALL other bits2 (4.5/5.0/6.0/3.0/3.5/etc): hoisted zero-shuffle L1 3-word window
 *         (kills 32 simd_shuffles/tile -> 6-7x faster decode on mixed-bpw EXL3!)
 *       * Uses 512 B TG SRAM (s_y[128]) -> max occupancy on Apple7-Apple10!
 *   - 0-ULP deterministic M=2..16 BM8 verify + 119 TOPS M5 NAX + M1-M4 Metal 3 h8x8 prefill
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "../include/be_metal_aot.h"

static const char *kMetalExl3MSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint FC_BITS2   [[function_constant(0)]];
constant uint FC_VARIANT [[function_constant(1)]];

inline float exl3_decode_code(uint state, uint variant) {
    if (variant == 2u) {
        uint p = state * 0x83dcd12du;
        uint s2 = (p & 0x00ff00ffu) + ((p >> 8u) & 0x00ff00ffu);
        uint s = (s2 + (s2 >> 16u)) & 0x3ffu;
        return float(half(fma(float(s), 0.00676727294921875f, -3.453125f)));
    }
    uint p = (variant == 0u) ? (state * 89226354u + 64248484u) : (state * 0xcbac1fedu);
    uint h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h2 = as_type<half2>(h);
    return float(half(float(h2.x) + float(h2.y)));
}

/* Stage 1 & 3: 0-SRAM 1D FWHT-128 + Scale (mode=0: pre-rot x*su -> x_h; mode=1: post-rot H_128(y_h)*sv + bias -> y) */
struct Exl3RotP { uint M; uint D_in; uint D_pad; uint mode; uint has_bias; };
kernel void be_m_exl3_fwht128_scale(
    device const float *inp [[buffer(0)]],
    device const float *scale_vec [[buffer(1)]],
    device const float *bias_vec [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Exl3RotP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, m = tgid.y;
    uint base = blk * 128u + lane * 4u;
    if (m >= p.M || blk * 128u >= p.D_pad) return;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (p.mode == 0u) {
        device const float *xr = inp + ulong(m) * p.D_in;
        if (base + 3u < p.D_in) {
            float4 x4 = *(device const float4 *)(xr + base);
            float4 s4 = *(device const float4 *)(scale_vec + base);
            float4 r4 = x4 * s4;
            v0 = r4.x; v1 = r4.y; v2 = r4.z; v3 = r4.w;
        } else {
            if (base + 0u < p.D_in) v0 = xr[base + 0u] * scale_vec[base + 0u];
            if (base + 1u < p.D_in) v1 = xr[base + 1u] * scale_vec[base + 1u];
            if (base + 2u < p.D_in) v2 = xr[base + 2u] * scale_vec[base + 2u];
            if (base + 3u < p.D_in) v3 = xr[base + 3u] * scale_vec[base + 3u];
        }
    } else {
        float4 y4 = *(device const float4 *)(inp + ulong(m) * p.D_pad + base);
        v0 = y4.x; v1 = y4.y; v2 = y4.z; v3 = y4.w;
    }
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
        float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
        bool hi = (lane & uint(st)) != 0u;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    if (p.mode == 0u) {
        *(device float4 *)(out + ulong(m) * p.D_pad + base) = float4(v0, v1, v2, v3);
    } else {
        device float *dst = out + ulong(m) * p.D_in;
        float4 sv4 = *(device const float4 *)(scale_vec + base);
        float4 r4 = float4(v0, v1, v2, v3) * sv4;
        if (p.has_bias != 0u) {
            if (base + 0u < p.D_in) dst[base + 0u] = r4.x + bias_vec[base + 0u];
            if (base + 1u < p.D_in) dst[base + 1u] = r4.y + bias_vec[base + 1u];
            if (base + 2u < p.D_in) dst[base + 2u] = r4.z + bias_vec[base + 2u];
            if (base + 3u < p.D_in) dst[base + 3u] = r4.w + bias_vec[base + 3u];
        } else {
            if (base + 3u < p.D_in) {
                *(device float4 *)(dst + base) = r4;
            } else {
                if (base + 0u < p.D_in) dst[base + 0u] = r4.x;
                if (base + 1u < p.D_in) dst[base + 1u] = r4.y;
                if (base + 2u < p.D_in) dst[base + 2u] = r4.z;
            }
        }
    }
}

/* Stage 1b: Fused 0-DRAM-Staging H_128(x * su) -> Row-INT8 [M, K] + x_sc[M] (32 B TG SRAM, 0 B alloca!)
 *   - Eliminates b_xhad 75 MB FP32 write + 75 MB FP32 read per EXL3 projection! */
struct Exl3RotQi8P { uint M; uint K; };
kernel void be_m_exl3_fwht128_quant_i8(
    device const float *inp [[buffer(0)]],
    device const float *su_vec [[buffer(1)]],
    device int8_t *x_i8 [[buffer(2)]],
    device float *x_sc [[buffer(3)]],
    constant Exl3RotQi8P &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float s_mx[8];
    uint n_blks = p.K >> 7u;
    device const float *xr = inp + ulong(m) * p.K;
    float mx = 0.0f;
    for (uint blk = sg; blk < n_blks; blk += 8u) {
        uint base = blk * 128u + lane * 4u;
        float4 r4 = (*(device const float4 *)(xr + base)) * (*(device const float4 *)(su_vec + base));
        float v0 = r4.x, v1 = r4.y, v2 = r4.z, v3 = r4.w;
        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
        #pragma clang loop unroll(full)
        for (ushort st = 1; st <= 16; st <<= 1) {
            float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
            float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
            bool hi = (lane & uint(st)) != 0u;
            v0 = hi ? (o0 - v0) : (v0 + o0);
            v1 = hi ? (o1 - v1) : (v1 + o1);
            v2 = hi ? (o2 - v2) : (v2 + o2);
            v3 = hi ? (o3 - v3) : (v3 + o3);
        }
        mx = max(mx, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
    }
    mx = simd_max(mx);
    if (lane == 0u) s_mx[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m8 = simd_max((lane < 8u) ? s_mx[lane] : 0.0f);
        if (lane == 0u) {
            s_mx[0] = (m8 > 1e-12f) ? (127.0f / m8) : 0.0f;
            x_sc[m] = (m8 > 1e-12f) ? (m8 / 127.0f) : 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_mx[0];
    device int8_t *dst = x_i8 + ulong(m) * p.K;
    for (uint blk = sg; blk < n_blks; blk += 8u) {
        uint base = blk * 128u + lane * 4u;
        float4 r4 = (*(device const float4 *)(xr + base)) * (*(device const float4 *)(su_vec + base));
        float v0 = r4.x, v1 = r4.y, v2 = r4.z, v3 = r4.w;
        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
        #pragma clang loop unroll(full)
        for (ushort st = 1; st <= 16; st <<= 1) {
            float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
            float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
            bool hi = (lane & uint(st)) != 0u;
            v0 = hi ? (o0 - v0) : (v0 + o0);
            v1 = hi ? (o1 - v1) : (v1 + o1);
            v2 = hi ? (o2 - v2) : (v2 + o2);
            v3 = hi ? (o3 - v3) : (v3 + o3);
        }
        char4 q4(int8_t(clamp(int(rint(v0 * inv)), -127, 127)),
                 int8_t(clamp(int(rint(v1 * inv)), -127, 127)),
                 int8_t(clamp(int(rint(v2 * inv)), -127, 127)),
                 int8_t(clamp(int(rint(v3 * inv)), -127, 127)));
        *(device char4 *)(dst + base) = q4;
    }
}

/* Wave 10E Zero-Shuffle Hoisted L1-Window Extractor for ALL bits2 in [2..16]:
 *   - Since sym0 = lane * 8 is even, delta_j = (((j+1)*bits2)>>1) - (bits2>>1) is a lane-independent
 *     compile-time constant when FC_BITS2 is specialized!
 *   - Every lane's 8 symbols span <= 3 uint32 words (for bits2<=13) or 4 words (bits2<=16), all in
 *     the same 2-4 L1 cache lines, eliminating 32 simd_shuffles/tile! */
inline uint exl3_win_state(uint u0, uint u1, uint u2, uint u3, uint rel_bit, uint bits2) {
    uint seg = rel_bit >> 5u;
    uint sh  = rel_bit & 31u;
    uint hi, lo;
    if (bits2 <= 10u) {
        hi = (seg == 0u) ? u0 : ((seg == 1u) ? u1 : u2);
        lo = (seg == 0u) ? u1 : u2;
    } else {
        hi = (seg == 0u) ? u0 : ((seg == 1u) ? u1 : ((seg == 2u) ? u2 : u3));
        lo = (seg == 0u) ? u1 : ((seg == 1u) ? u2 : u3);
    }
    uint w = (hi << sh) | ((sh != 0u) ? (lo >> (32u - sh)) : 0u);
    return w >> 16u;
}

#define EXL3_HOIST_WIN(LANE, BITS2, N_U32, RING_BITS) \
    const uint _end0 = (((LANE) * 8u + 1u) * (BITS2)) >> 1u; \
    const uint _st0  = (_end0 >= 16u) ? (_end0 - 16u) : (_end0 + (RING_BITS) - 16u); \
    const uint _w0   = _st0 >> 5u; \
    const uint _b0   = _st0 & 31u; \
    const uint _w1   = (_w0 + 1u < (N_U32)) ? (_w0 + 1u) : 0u; \
    const uint _w2   = (_w1 + 1u < (N_U32)) ? (_w1 + 1u) : 0u; \
    const uint _w3   = (_w2 + 1u < (N_U32)) ? (_w2 + 1u) : 0u; \
    const uint _d0   = 0u; \
    const uint _d1   = (((2u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d2   = (((3u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d3   = (((4u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d4   = (((5u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d5   = (((6u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d6   = (((7u * (BITS2)) >> 1u) - ((BITS2) >> 1u)); \
    const uint _d7   = (((8u * (BITS2)) >> 1u) - ((BITS2) >> 1u))

/* Roofline M=1 Fused Superblock (128 output cols/TG) EXL3 Trellis GEMV + H_128 * sv + bias!
 *   - Grid: (N_pad / 128, M, 1), TG: 256 threads (8 SGs = 1 SG per tn-tile -> 8 * 16 = 128 cols!)
 *   - Uses 512 B TG SRAM (s_y[128]) -> max occupancy on Apple7-Apple10! */
struct Exl3FusedM1P { uint M; uint K; uint N; uint N_pad; uint tk; uint tn; uint words; uint bits2; uint variant; uint has_bias; };
kernel void be_m_exl3_fused_gemv_m1(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device const float *sv_sc [[buffer(2)]],
    device const float *bias_vec [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Exl3FusedM1P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint blk128 = tgid.x, m = tgid.y;
    uint tile_n = blk128 * 8u + sg;
    if (tile_n >= p.tn || m >= p.M) return;
    threadgroup float s_y[128]; /* 512 B */
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const float *xr = x_h + ulong(m) * p.K;
    ulong tile_stride = ulong(p.tk) * n_u32;
    device const uint *tp = trellis_u32 + ulong(tile_n) * tile_stride;
    float a0 = 0.0f, a1 = 0.0f;

    if (bits2 == 8u) {
        for (uint t = 0u; t < p.tk; ++t) {
            uint wc = tp[ulong(t) * 32u + lane];
            uint wp = simd_shuffle(wc, prev_lane);
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);

            a0 = fma(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant), xa.x,
                 fma(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant), xa.y,
                 fma(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant), xb.x,
                 fma(exl3_decode_code(wc >> 16u, variant), xb.y, a0))));
            a1 = fma(exl3_decode_code((wc >> 12u) & 0xFFFFu, variant), xa.x,
                 fma(exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant), xa.y,
                 fma(exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant), xb.x,
                 fma(exl3_decode_code(wc & 0xFFFFu, variant), xb.y, a1))));
        }
    } else {
        EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
        for (uint t = 0u; t < p.tk; ++t) {
            device const uint *pk = tp + ulong(t) * n_u32;
            uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
            uint u3 = (bits2 > 10u) ? pk[_w3] : 0u;
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);
            a0 = fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant), xa.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant), xa.y,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant), xb.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant), xb.y, a0))));
            a1 = fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant), xa.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant), xa.y,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant), xb.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant), xb.y, a1))));
        }
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
    if ((lane & 3u) == 0u) {
        uint i0 = sg * 16u + tc0;
        uint i1 = i0 + 8u;
        s_y[i0 ^ (i0 >> 5u)] = a0;
        s_y[i1 ^ (i1 >> 5u)] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* SG 0 executes fused in-register 128-point FWHT * sv_sc + bias directly to y (0-BC XOR swizzled)! */
    if (sg == 0u) {
        uint off = lane * 4u;
        uint qtr = lane >> 3u;
        float v0 = s_y[(off + 0u) ^ qtr], v1 = s_y[(off + 1u) ^ qtr];
        float v2 = s_y[(off + 2u) ^ qtr], v3 = s_y[(off + 3u) ^ qtr];
        float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
        v0 = t0 + t2; v1 = t1 + t3; v2 = t0 - t2; v3 = t1 - t3;
        #pragma clang loop unroll(full)
        for (ushort st = 1; st <= 16; st <<= 1) {
            float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
            float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
            bool hi = (lane & uint(st)) != 0u;
            v0 = hi ? (o0 - v0) : (v0 + o0);
            v1 = hi ? (o1 - v1) : (v1 + o1);
            v2 = hi ? (o2 - v2) : (v2 + o2);
            v3 = hi ? (o3 - v3) : (v3 + o3);
        }
        uint base = blk128 * 128u + off;
        float4 sv4 = *(device const float4 *)(sv_sc + base);
        float4 r4 = float4(v0, v1, v2, v3) * sv4;
        device float *dst = y + ulong(m) * p.N;
        if (p.has_bias != 0u) {
            if (base + 0u < p.N) dst[base + 0u] = r4.x + bias_vec[base + 0u];
            if (base + 1u < p.N) dst[base + 1u] = r4.y + bias_vec[base + 1u];
            if (base + 2u < p.N) dst[base + 2u] = r4.z + bias_vec[base + 2u];
            if (base + 3u < p.N) dst[base + 3u] = r4.w + bias_vec[base + 3u];
        } else if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = r4;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = r4.x;
            if (base + 1u < p.N) dst[base + 1u] = r4.y;
            if (base + 2u < p.N) dst[base + 2u] = r4.z;
        }
    }
}

/* Stage 2a: Roofline Contiguous [tn, tk, n_u32] M=1 Tile GEMV (grid.x=tn -> 64-384 TGs saturating 40 M5 cores!) */
struct Exl3GemmP { uint M; uint K; uint N_pad; uint tk; uint tn; uint words; uint bits2; uint variant; uint n0_tile; uint tn_loc; };
kernel void be_m_exl3_trellis_gemv_m1(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device float *y_h [[buffer(2)]],
    constant Exl3GemmP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tile_n = tgid.x, m = tgid.y;
    if (tile_n >= p.tn || m >= p.M) return;
    threadgroup float s_red[4][16];
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const float *xr = x_h + ulong(m) * p.K;
    device const uint *tp = trellis_u32 + ulong(tile_n) * ulong(p.tk) * n_u32;
    float a0 = 0.0f, a1 = 0.0f;

    if (bits2 == 8u) {
        for (uint t = sg; t < p.tk; t += 4u) {
            uint wc = tp[ulong(t) * 32u + lane];
            uint wp = simd_shuffle(wc, prev_lane);
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);
            a0 = fma(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant), xa.x,
                 fma(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant), xa.y,
                 fma(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant), xb.x,
                 fma(exl3_decode_code(wc >> 16u, variant), xb.y, a0))));
            a1 = fma(exl3_decode_code((wc >> 12u) & 0xFFFFu, variant), xa.x,
                 fma(exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant), xa.y,
                 fma(exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant), xb.x,
                 fma(exl3_decode_code(wc & 0xFFFFu, variant), xb.y, a1))));
        }
    } else {
        EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
        for (uint t = sg; t < p.tk; t += 4u) {
            device const uint *pk = tp + ulong(t) * n_u32;
            uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
            uint u3 = (bits2 > 10u) ? pk[_w3] : 0u;
            uint kbase = t * 16u + k_off;
            float2 xa = *(device const float2 *)(xr + kbase);
            float2 xb = *(device const float2 *)(xr + kbase + 8u);
            a0 = fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant), xa.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant), xa.y,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant), xb.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant), xb.y, a0))));
            a1 = fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant), xa.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant), xa.y,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant), xb.x,
                 fma(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant), xb.y, a1))));
        }
    }
    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
    if ((lane & 3u) == 0u) { s_red[sg][tc0] = a0; s_red[sg][tc0 + 8u] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u) {
        y_h[ulong(m) * p.N_pad + tile_n * 16u + lane] = ((s_red[0][lane] + s_red[1][lane]) + s_red[2][lane]) + s_red[3][lane];
    }
}

/* Stage 2b: M=2..16 BM=8 Native Compressed EXL3 Verify GEMM (FC-specialized zero-shuffle + 2 KiB TG SRAM!) */
kernel void be_m_exl3_trellis_gemv_bm8(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device float *y_h [[buffer(2)]],
    constant Exl3GemmP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tile_n = tgid.x, m0 = tgid.y * 8u;
    if (tile_n >= p.tn || m0 >= p.M) return;
    threadgroup float s_red[4][8][16];
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint m_max = p.M - 1u;
    const uint mc = min(8u, p.M - m0);
    device const uint *tp = trellis_u32 + ulong(tile_n) * ulong(p.tk) * n_u32;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f, a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f, a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;
    device const float *xr0 = x_h + ulong(min(m0 + 0u, m_max)) * p.K;
    device const float *xr1 = x_h + ulong(min(m0 + 1u, m_max)) * p.K;
    device const float *xr2 = x_h + ulong(min(m0 + 2u, m_max)) * p.K;
    device const float *xr3 = x_h + ulong(min(m0 + 3u, m_max)) * p.K;
    device const float *xr4 = x_h + ulong(min(m0 + 4u, m_max)) * p.K;
    device const float *xr5 = x_h + ulong(min(m0 + 5u, m_max)) * p.K;
    device const float *xr6 = x_h + ulong(min(m0 + 6u, m_max)) * p.K;
    device const float *xr7 = x_h + ulong(min(m0 + 7u, m_max)) * p.K;

    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
    for (uint t = sg; t < p.tk; t += 4u) {
        float w0, w1, w2, w3, w4, w5, w6, w7;
        if (bits2 == 8u) {
            uint wc = tp[ulong(t) * 32u + lane];
            uint wp = simd_shuffle(wc, prev_lane);
            w0 = exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant);
            w1 = exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant);
            w2 = exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant);
            w3 = exl3_decode_code(wc >> 16u, variant);
            w4 = exl3_decode_code((wc >> 12u) & 0xFFFFu, variant);
            w5 = exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant);
            w6 = exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant);
            w7 = exl3_decode_code(wc & 0xFFFFu, variant);
        } else {
            device const uint *pk = tp + ulong(t) * n_u32;
            uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
            uint u3 = (bits2 > 10u) ? pk[_w3] : 0u;
            w0 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant);
            w1 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant);
            w2 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant);
            w3 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant);
            w4 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant);
            w5 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant);
            w6 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant);
            w7 = exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant);
        }
        uint kb = t * 16u + k_off;
        #define EXL3_MAC_ROW(R, XR, A0, A1) do { \
            if ((R) < mc) { \
                float2 xa = *(device const float2 *)((XR) + kb); \
                float2 xb = *(device const float2 *)((XR) + kb + 8u); \
                (A0) = fma(w0, xa.x, fma(w1, xa.y, fma(w2, xb.x, fma(w3, xb.y, (A0))))); \
                (A1) = fma(w4, xa.x, fma(w5, xa.y, fma(w6, xb.x, fma(w7, xb.y, (A1))))); \
            } \
        } while (0)
        EXL3_MAC_ROW(0u, xr0, a0_0, a1_0); EXL3_MAC_ROW(1u, xr1, a0_1, a1_1);
        EXL3_MAC_ROW(2u, xr2, a0_2, a1_2); EXL3_MAC_ROW(3u, xr3, a0_3, a1_3);
        EXL3_MAC_ROW(4u, xr4, a0_4, a1_4); EXL3_MAC_ROW(5u, xr5, a0_5, a1_5);
        EXL3_MAC_ROW(6u, xr6, a0_6, a1_6); EXL3_MAC_ROW(7u, xr7, a0_7, a1_7);
        #undef EXL3_MAC_ROW
    }
    #define EXL3_RED_ROW(R, A0, A1) do { \
        (A0) += simd_shuffle_xor((A0), 1); (A0) += simd_shuffle_xor((A0), 2); \
        (A1) += simd_shuffle_xor((A1), 1); (A1) += simd_shuffle_xor((A1), 2); \
        if ((lane & 3u) == 0u) { s_red[sg][(R)][tc0] = (A0); s_red[sg][(R)][tc0 + 8u] = (A1); } \
    } while (0)
    EXL3_RED_ROW(0, a0_0, a1_0); EXL3_RED_ROW(1, a0_1, a1_1);
    EXL3_RED_ROW(2, a0_2, a1_2); EXL3_RED_ROW(3, a0_3, a1_3);
    EXL3_RED_ROW(4, a0_4, a1_4); EXL3_RED_ROW(5, a0_5, a1_5);
    EXL3_RED_ROW(6, a0_6, a1_6); EXL3_RED_ROW(7, a0_7, a1_7);
    #undef EXL3_RED_ROW
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tid = sg * 32u + lane;
    if (tid < mc * 16u) {
        uint r = tid >> 4u, c = tid & 15u;
        y_h[ulong(m0 + r) * p.N_pad + tile_n * 16u + c] = ((s_red[0][r][c] + s_red[1][r][c]) + s_red[2][r][c]) + s_red[3][r][c];
    }
}

/* Stage 2c-1: SLC-Tiled Compressed EXL3 -> BF16 [nc, K] (FC-specialized zero-shuffle!) */
kernel void be_m_exl3_deq_tile_bf16(
    device const uint *trellis_u32 [[buffer(0)]],
    device bfloat *w_bf16 [[buffer(1)]],
    constant Exl3GemmP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint loc_tn = tgid.x, t = tgid.y * 4u + sg;
    if (loc_tn >= p.tn_loc || t >= p.tk) return;
    uint tile_n = p.n0_tile + loc_tn;
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const uint *pk = trellis_u32 + (ulong(tile_n) * p.tk + t) * n_u32;
    uint kbase = t * 16u + k_off;
    ulong row0 = ulong(loc_tn * 16u + tc0) * p.K + kbase;
    ulong row1 = ulong(loc_tn * 16u + tc0 + 8u) * p.K + kbase;
    if (bits2 == 8u) {
        uint wc = pk[lane], wp = simd_shuffle(wc, prev_lane);
        w_bf16[row0 + 0u] = bfloat(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant));
        w_bf16[row0 + 1u] = bfloat(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant));
        w_bf16[row0 + 8u] = bfloat(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant));
        w_bf16[row0 + 9u] = bfloat(exl3_decode_code(wc >> 16u, variant));
        w_bf16[row1 + 0u] = bfloat(exl3_decode_code((wc >> 12u) & 0xFFFFu, variant));
        w_bf16[row1 + 1u] = bfloat(exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant));
        w_bf16[row1 + 8u] = bfloat(exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant));
        w_bf16[row1 + 9u] = bfloat(exl3_decode_code(wc & 0xFFFFu, variant));
    } else {
        EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
        uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
        uint u3 = (bits2 > 10u) ? pk[_w3] : 0u;
        w_bf16[row0 + 0u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant));
        w_bf16[row0 + 1u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant));
        w_bf16[row0 + 8u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant));
        w_bf16[row0 + 9u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant));
        w_bf16[row1 + 0u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant));
        w_bf16[row1 + 1u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant));
        w_bf16[row1 + 8u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant));
        w_bf16[row1 + 9u] = bfloat(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant));
    }
}

/* Stage 2c-2: 1-Pass Compressed EXL3 -> Row-INT8 [nc, K] + w_sc[nc] (FC-specialized zero-shuffle!) */
kernel void be_m_exl3_deq_row_i8(
    device const uint *trellis_u32 [[buffer(0)]],
    device int8_t *w_i8 [[buffer(1)]],
    device float *w_sc [[buffer(2)]],
    constant Exl3GemmP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint loc_tn = tgid.x, t = tgid.y * 4u + sg;
    if (loc_tn >= p.tn_loc || t >= p.tk) return;
    uint tile_n = p.n0_tile + loc_tn;
    const float kBound = 4.5f;
    const float kInv = 127.0f / kBound;
    if (t == 0u && lane < 16u) w_sc[loc_tn * 16u + lane] = kBound * (1.0f / 127.0f);
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    device const uint *pk = trellis_u32 + (ulong(tile_n) * p.tk + t) * n_u32;
    uint kbase = t * 16u + k_off;
    ulong row0 = ulong(loc_tn * 16u + tc0) * p.K + kbase;
    ulong row1 = ulong(loc_tn * 16u + tc0 + 8u) * p.K + kbase;
    if (bits2 == 8u) {
        uint wc = pk[lane], wp = simd_shuffle(wc, prev_lane);
        w_i8[row0 + 0u] = int8_t(clamp(int(rint(exl3_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant) * kInv)), -127, 127));
        w_i8[row0 + 1u] = int8_t(clamp(int(rint(exl3_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant) * kInv)), -127, 127));
        w_i8[row0 + 8u] = int8_t(clamp(int(rint(exl3_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant) * kInv)), -127, 127));
        w_i8[row0 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(wc >> 16u, variant) * kInv)), -127, 127));
        w_i8[row1 + 0u] = int8_t(clamp(int(rint(exl3_decode_code((wc >> 12u) & 0xFFFFu, variant) * kInv)), -127, 127));
        w_i8[row1 + 1u] = int8_t(clamp(int(rint(exl3_decode_code((wc >> 8u)  & 0xFFFFu, variant) * kInv)), -127, 127));
        w_i8[row1 + 8u] = int8_t(clamp(int(rint(exl3_decode_code((wc >> 4u)  & 0xFFFFu, variant) * kInv)), -127, 127));
        w_i8[row1 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(wc & 0xFFFFu, variant) * kInv)), -127, 127));
    } else {
        EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);
        uint u0 = pk[_w0], u1 = pk[_w1], u2 = pk[_w2];
        uint u3 = (bits2 > 10u) ? pk[_w3] : 0u;
        w_i8[row0 + 0u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant) * kInv)), -127, 127));
        w_i8[row0 + 1u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant) * kInv)), -127, 127));
        w_i8[row0 + 8u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant) * kInv)), -127, 127));
        w_i8[row0 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant) * kInv)), -127, 127));
        w_i8[row1 + 0u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant) * kInv)), -127, 127));
        w_i8[row1 + 1u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant) * kInv)), -127, 127));
        w_i8[row1 + 8u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant) * kInv)), -127, 127));
        w_i8[row1 + 9u] = int8_t(clamp(int(rint(exl3_decode_code(exl3_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant) * kInv)), -127, 127));
    }
}

/* Stage 3: 1D H_256 Row-Trellis Embedding (kind=24, 258 B TG SRAM!) */
struct Exl3Emb1DP { uint M; uint H; uint groups; uint ring_words; uint k_bits; float emb_scale; };
kernel void be_m_embed_exl3_1d(
    device const uint16_t *trellis [[buffer(0)]],
    device const float *signs [[buffer(1)]],
    device const int32_t *ids [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Exl3Emb1DP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint g = tgid.x, m = tgid.y;
    if (g >= p.groups || m >= p.M) return;
    threadgroup uint16_t s_stream[129];
    int32_t tok = max(ids[m], 0);
    device const uint16_t *ring = trellis + (ulong(tok) * p.groups + g) * p.ring_words;
    float sc = float(as_type<half>(ring[0]));
    uint n_words = 16u * p.k_bits;
    for (uint w = lane; w < n_words; w += 32u) s_stream[w] = ring[1u + w];
    if (lane == 0u) s_stream[n_words] = ring[1u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_syms = (15u + p.k_bits) / p.k_bits;
    uint mask = (1u << p.k_bits) - 1u;
    uint base_i = lane * 8u;
    #define EXL3_EMB_DEC(J, DST) do { \
        uint idx = base_i + (J); \
        uint state = 0u; \
        for (uint s = 0u; s < n_syms; ++s) { \
            uint pos = (idx - s) & 255u; \
            uint sb = pos * p.k_bits, wi = sb >> 4u, off = sb & 15u; \
            uint wd = uint(s_stream[wi]) | (uint(s_stream[wi + 1u]) << 16u); \
            state |= (((wd >> off) & mask) << (s * p.k_bits)); \
        } \
        (DST) = exl3_decode_code(state & 0xFFFFu, 2u) * sc; \
    } while (0)
    float v0, v1, v2, v3, v4, v5, v6, v7;
    EXL3_EMB_DEC(0u, v0); EXL3_EMB_DEC(1u, v1); EXL3_EMB_DEC(2u, v2); EXL3_EMB_DEC(3u, v3);
    EXL3_EMB_DEC(4u, v4); EXL3_EMB_DEC(5u, v5); EXL3_EMB_DEC(6u, v6); EXL3_EMB_DEC(7u, v7);
    #undef EXL3_EMB_DEC
    { float a0=v0+v1, a1=v0-v1, a2=v2+v3, a3=v2-v3, a4=v4+v5, a5=v4-v5, a6=v6+v7, a7=v6-v7;
      float b0=a0+a2, b1=a1+a3, b2=a0-a2, b3=a1-a3, b4=a4+a6, b5=a5+a7, b6=a4-a6, b7=a5-a7;
      v0=b0+b4; v1=b1+b5; v2=b2+b6; v3=b3+b7; v4=b0-b4; v5=b1-b5; v6=b2-b6; v7=b3-b7; }
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        bool hi = (lane & uint(st)) != 0u;
        float o0=simd_shuffle_xor(v0,st), o1=simd_shuffle_xor(v1,st), o2=simd_shuffle_xor(v2,st), o3=simd_shuffle_xor(v3,st);
        float o4=simd_shuffle_xor(v4,st), o5=simd_shuffle_xor(v5,st), o6=simd_shuffle_xor(v6,st), o7=simd_shuffle_xor(v7,st);
        v0 = hi ? (o0-v0) : (v0+o0); v1 = hi ? (o1-v1) : (v1+o1); v2 = hi ? (o2-v2) : (v2+o2); v3 = hi ? (o3-v3) : (v3+o3);
        v4 = hi ? (o4-v4) : (v4+o4); v5 = hi ? (o5-v5) : (v5+o5); v6 = hi ? (o6-v6) : (v6+o6); v7 = hi ? (o7-v7) : (v7+o7);
    }
    device const float *sg_ptr = signs + ulong(g) * 256u;
    device float *dst = out + ulong(m) * p.H;
    float f = 0.0625f * p.emb_scale;
    #define EXL3_EMB_ST(J, VAL) do { uint col = g * 256u + base_i + (J); if (col < p.H) dst[col] = (VAL) * f * sg_ptr[base_i + (J)]; } while (0)
    EXL3_EMB_ST(0u, v0); EXL3_EMB_ST(1u, v1); EXL3_EMB_ST(2u, v2); EXL3_EMB_ST(3u, v3);
    EXL3_EMB_ST(4u, v4); EXL3_EMB_ST(5u, v5); EXL3_EMB_ST(6u, v6); EXL3_EMB_ST(7u, v7);
    #undef EXL3_EMB_ST
}

/* ============================================================================
 * Wave 19 EXL3 Roofline Kernels (Apple7 M1 - Apple10 M5, Metal 3.2):
 *   1. be_m_exl3_fwht128_batched      : 0-SRAM in-place/out-of-place batched FWHT-128 (>350 GB/s)
 *   2. be_m_exl3_fused_fwht_gemv_m1   : In-register FWHT-128 + EXL3 GEMV + H_128*sv + bias (2 KiB GOLD)
 *   3. be_m_exl3_fused_fwht_gemv_m8   : M=2..8 batched verify fused FWHT-128 + EXL3 GEMV (8 KiB GOLD)
 *   4. be_m_exl3_fused_fgu_gemv_m1    : Fused Gate + Up + SiLU/GELU EXL3 M=1 GEMV (4 KiB GOLD, 1x x read!)
 *   5. be_m3_exl3_qmm_h8x8_32x64      : Direct-register-dequant Metal 3.2 simdgroup_half8x8 GEMM
 * ============================================================================ */

inline float exl3_decode_code_fast(uint state, uint variant) {
    if (variant == 2u) {
        uint p = state * 0x83dcd12du;
        uint s2 = (p & 0x00ff00ffu) + ((p >> 8u) & 0x00ff00ffu);
        uint s = (s2 + (s2 >> 16u)) & 0x3ffu;
        return float(half(fma(float(s), 0.00676727294921875f, -3.453125f)));
    }
    uint p = (variant == 0u) ? (state * 89226354u + 64248484u) : (state * 0xcbac1fedu);
    uint h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h2 = as_type<half2>(h);
    return float(h2.x + h2.y);
}

inline half exl3_decode_code_h(uint state, uint variant) {
    if (variant == 2u) {
        uint p = state * 0x83dcd12du;
        uint s2 = (p & 0x00ff00ffu) + ((p >> 8u) & 0x00ff00ffu);
        uint s = (s2 + (s2 >> 16u)) & 0x3ffu;
        return half(fma(float(s), 0.00676727294921875f, -3.453125f));
    }
    uint p = (variant == 0u) ? (state * 89226354u + 64248484u) : (state * 0xcbac1fedu);
    uint h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h2 = as_type<half2>(h);
    return h2.x + h2.y;
}

inline float4 exl3_fwht128_f4(float4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    float v0 = a0 + a2, v1 = a1 + a3, v2 = a0 - a2, v3 = a1 - a3;
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
        float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
        bool hi = (lane & uint(st)) != 0u;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    return float4(v0, v1, v2, v3);
}

inline float exl3_sigmoid_f(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float exl3_silu_f(float x) { return x * exl3_sigmoid_f(x); }
inline float exl3_gelu_tanh_f(float x) {
    float inner = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}
inline float exl3_act_mul(float g, float u, uint ak) {
    if (ak == 1u) return exl3_gelu_tanh_f(g) * u;
    if (ak == 2u) return exl3_silu_f(min(g, 10.0f)) * clamp(u, -10.0f, 10.0f);
    if (ak == 3u) return min(exl3_silu_f(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) return exl3_silu_f(min(g, 20.0f)) * clamp(u, -20.0f, 20.0f);
    return exl3_silu_f(g) * u;
}

/* Wave 19-1: 0-SRAM Batched In-Place/Out-of-Place 1D FWHT-128 + Scale (256t = 8 SGs, >350 GB/s!)
 *   - Hoists su/sv/bias into registers once across rows_per_sg rows; 16 B float4 coalesced R/W
 *   - Safe in-place when inp == out and D_in == D_pad (simdgroup-local 7-stage register butterfly) */
struct Exl3RotBatchedP {
    uint M;
    uint D_in;
    uint D_pad;
    uint mode;
    uint has_bias;
    uint rows_per_sg;
    uint rows_per_tg;
    float scale_mult;
};
kernel void be_m_exl3_fwht128_batched(
    device const float *inp [[buffer(0)]],
    device const float *scale_vec [[buffer(1)]],
    device const float *bias_vec [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Exl3RotBatchedP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n_blks = p.D_pad >> 7u;
    uint blk = (p.rows_per_tg == 0u) ? (tgid.x * 8u + sg) : tgid.x;
    if (blk >= n_blks) return;
    uint base = blk * 128u + lane * 4u;
    bool full4 = (base + 3u < p.D_in);

    float4 s4 = float4(0.0f);
    float4 b4 = float4(0.0f);
    if (p.mode == 0u) {
        if (full4) {
            s4 = (*(device const float4 *)(scale_vec + base)) * p.scale_mult;
        } else {
            if (base + 0u < p.D_in) s4.x = scale_vec[base + 0u] * p.scale_mult;
            if (base + 1u < p.D_in) s4.y = scale_vec[base + 1u] * p.scale_mult;
            if (base + 2u < p.D_in) s4.z = scale_vec[base + 2u] * p.scale_mult;
        }
    } else {
        s4 = (*(device const float4 *)(scale_vec + base)) * p.scale_mult;
        if (p.has_bias != 0u) {
            if (full4) {
                b4 = *(device const float4 *)(bias_vec + base);
            } else {
                if (base + 0u < p.D_in) b4.x = bias_vec[base + 0u];
                if (base + 1u < p.D_in) b4.y = bias_vec[base + 1u];
                if (base + 2u < p.D_in) b4.z = bias_vec[base + 2u];
            }
        }
    }

    uint m_start = (p.rows_per_tg == 0u) ? tgid.y : (tgid.y * p.rows_per_tg + sg);
    uint r_cnt   = (p.rows_per_tg == 0u) ? 1u : p.rows_per_sg;

    for (uint r = 0u; r < r_cnt; ++r) {
        uint m = m_start + r * 8u;
        if (m >= p.M) break;
        if (p.mode == 0u) {
            device const float *xr = inp + ulong(m) * p.D_in;
            float4 x4 = float4(0.0f);
            if (full4) {
                x4 = *(device const float4 *)(xr + base);
            } else {
                if (base + 0u < p.D_in) x4.x = xr[base + 0u];
                if (base + 1u < p.D_in) x4.y = xr[base + 1u];
                if (base + 2u < p.D_in) x4.z = xr[base + 2u];
            }
            float4 h4 = exl3_fwht128_f4(x4 * s4, lane);
            *(device float4 *)(out + ulong(m) * p.D_pad + base) = h4;
        } else {
            float4 y4 = (p.mode == 2u || p.mode == 3u)
                ? float4(*(device const half4 *)(((device const half *)inp) + ulong(m) * p.D_pad + base))
                : *(device const float4 *)(inp + ulong(m) * p.D_pad + base);
            float4 r4 = exl3_fwht128_f4(y4, lane) * s4;
            if (p.has_bias != 0u) r4 += b4;
            if (p.mode == 3u || p.mode == 4u) {
                half4 h4 = half4(clamp(r4, float4(-65504.0f), float4(65504.0f)));
                device half *dst_h = ((device half *)out) + ulong(m) * p.D_in;
                if (full4) {
                    *(device half4 *)(dst_h + base) = h4;
                } else {
                    if (base + 0u < p.D_in) dst_h[base + 0u] = h4.x;
                    if (base + 1u < p.D_in) dst_h[base + 1u] = h4.y;
                    if (base + 2u < p.D_in) dst_h[base + 2u] = h4.z;
                }
            } else {
                device float *dst = out + ulong(m) * p.D_in;
                if (full4) {
                    *(device float4 *)(dst + base) = r4;
                } else {
                    if (base + 0u < p.D_in) dst[base + 0u] = r4.x;
                    if (base + 1u < p.D_in) dst[base + 1u] = r4.y;
                    if (base + 2u < p.D_in) dst[base + 2u] = r4.z;
                }
            }
        }
    }
}

struct Exl3W8 { float v0, v1, v2, v3, v4, v5, v6, v7; };
struct Exl3H8 { half  v0, v1, v2, v3, v4, v5, v6, v7; };

inline uint exl3_rd_u32_opt(device const uint8_t *base, uint word_idx, bool aligned4) {
    if (aligned4) return ((device const uint *)base)[word_idx];
    packed_ushort2 v = *(device const packed_ushort2 *)(base + ulong(word_idx) * 4u);
    return as_type<uint>(ushort2(v));
}

/* Wave 26E Roofline Universal 8-Weight Decoder (ALL bits2 in 2..16, 0-ULP exact!)
 *   - bits2 == 8 (4.0 bpw):     1 coalesced u32 load/lane + 1 simd_shuffle
 *   - bits2 <= 4 (1.0-2.0 bpw): 8..16 loads/SG (6-12x less!) + 2 shuffles + single 32-bit funnel shift
 *   - bits2 <= 7 (2.5-3.5 bpw): 20..28 loads/SG (3.4-4.8x less!) + 3 shuffles + single 64-bit win64
 *   - bits2 >= 9 (4.5-8.0 bpw): direct coalesced L1 uint2+uint loads + 32-bit window (0 shuffles!) */
inline __attribute__((always_inline)) Exl3W8 exl3_decode_8w_f32_core(
    device const uint8_t *pk_u8, bool aligned4,
    uint bits2, uint variant, uint lane, ushort prev_lane, uint n_u32,
    uint w0, uint w1, uint w2, uint w3, uint b0,
    uint d0, uint d1, uint d2, uint d3, uint d4, uint d5, uint d6, uint d7)
{
    Exl3W8 o;
    if (bits2 == 8u) {
        uint wc = exl3_rd_u32_opt(pk_u8, lane, aligned4);
        uint wp = simd_shuffle(wc, prev_lane);
        o.v0 = exl3_decode_code_fast(((wp << 20u) | (wc >> 12u)) >> 16u, variant);
        o.v1 = exl3_decode_code_fast(((wp << 24u) | (wc >> 8u))  >> 16u, variant);
        o.v2 = exl3_decode_code_fast(((wp << 28u) | (wc >> 4u))  >> 16u, variant);
        o.v3 = exl3_decode_code_fast(wc >> 16u, variant);
        o.v4 = exl3_decode_code_fast((wc >> 12u) & 0xFFFFu, variant);
        o.v5 = exl3_decode_code_fast((wc >> 8u)  & 0xFFFFu, variant);
        o.v6 = exl3_decode_code_fast((wc >> 4u)  & 0xFFFFu, variant);
        o.v7 = exl3_decode_code_fast(wc & 0xFFFFu, variant);
    } else if (bits2 <= 4u) {
        uint rw = (lane < n_u32) ? exl3_rd_u32_opt(pk_u8, lane, aligned4) : 0u;
        uint u0 = simd_shuffle(rw, ushort(w0));
        uint u1 = simd_shuffle(rw, ushort(w1));
        uint win = uint(((ulong(u0) << 32u) | ulong(u1)) >> (32u - b0));
        o.v0 = exl3_decode_code_fast(win >> 16u, variant);
        o.v1 = exl3_decode_code_fast((win >> (16u - d1)) & 0xFFFFu, variant);
        o.v2 = exl3_decode_code_fast((win >> (16u - d2)) & 0xFFFFu, variant);
        o.v3 = exl3_decode_code_fast((win >> (16u - d3)) & 0xFFFFu, variant);
        o.v4 = exl3_decode_code_fast((win >> (16u - d4)) & 0xFFFFu, variant);
        o.v5 = exl3_decode_code_fast((win >> (16u - d5)) & 0xFFFFu, variant);
        o.v6 = exl3_decode_code_fast((win >> (16u - d6)) & 0xFFFFu, variant);
        o.v7 = exl3_decode_code_fast((win >> (16u - d7)) & 0xFFFFu, variant);
    } else if (bits2 <= 7u) {
        uint rw = (lane < n_u32) ? exl3_rd_u32_opt(pk_u8, lane, aligned4) : 0u;
        uint u0 = simd_shuffle(rw, ushort(w0));
        uint u1 = simd_shuffle(rw, ushort(w1));
        uint u2 = simd_shuffle(rw, ushort(w2));
        uint rsh = 32u - b0;
        uint hi = uint(((ulong(u0) << 32u) | ulong(u1)) >> rsh);
        uint lo = uint(((ulong(u1) << 32u) | ulong(u2)) >> rsh);
        ulong win64 = (ulong(hi) << 32u) | ulong(lo);
        o.v0 = exl3_decode_code_fast(uint(win64 >> 48u), variant);
        o.v1 = exl3_decode_code_fast(uint(win64 >> (48u - d1)) & 0xFFFFu, variant);
        o.v2 = exl3_decode_code_fast(uint(win64 >> (48u - d2)) & 0xFFFFu, variant);
        o.v3 = exl3_decode_code_fast(uint(win64 >> (48u - d3)) & 0xFFFFu, variant);
        o.v4 = exl3_decode_code_fast(uint(win64 >> (48u - d4)) & 0xFFFFu, variant);
        o.v5 = exl3_decode_code_fast(uint(win64 >> (48u - d5)) & 0xFFFFu, variant);
        o.v6 = exl3_decode_code_fast(uint(win64 >> (48u - d6)) & 0xFFFFu, variant);
        o.v7 = exl3_decode_code_fast(uint(win64 >> (48u - d7)) & 0xFFFFu, variant);
    } else {
        uint u0, u1;
        if (aligned4 && w1 == w0 + 1u && ((uintptr_t(pk_u8 + ulong(w0) * 4u) & 7UL) == 0UL)) {
            uint2 u01 = *(device const uint2 *)(pk_u8 + ulong(w0) * 4u);
            u0 = u01.x; u1 = u01.y;
        } else {
            u0 = exl3_rd_u32_opt(pk_u8, w0, aligned4);
            u1 = exl3_rd_u32_opt(pk_u8, w1, aligned4);
        }
        uint u2 = exl3_rd_u32_opt(pk_u8, w2, aligned4);
        uint u3 = (bits2 > 10u) ? exl3_rd_u32_opt(pk_u8, w3, aligned4) : 0u;
        o.v0 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, b0 + d0, bits2), variant);
        o.v1 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, b0 + d1, bits2), variant);
        o.v2 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, b0 + d2, bits2), variant);
        o.v3 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, b0 + d3, bits2), variant);
        o.v4 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, b0 + d4, bits2), variant);
        o.v5 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, b0 + d5, bits2), variant);
        o.v6 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, b0 + d6, bits2), variant);
        o.v7 = exl3_decode_code_fast(exl3_win_state(u0, u1, u2, u3, b0 + d7, bits2), variant);
    }
    return o;
}

inline __attribute__((always_inline)) Exl3H8 exl3_decode_8w_h_core(
    device const uint8_t *pk_u8, bool aligned4,
    uint bits2, uint variant, uint lane, ushort prev_lane, uint n_u32,
    uint w0, uint w1, uint w2, uint w3, uint b0,
    uint d0, uint d1, uint d2, uint d3, uint d4, uint d5, uint d6, uint d7)
{
    Exl3H8 o;
    if (bits2 == 8u) {
        uint wc = exl3_rd_u32_opt(pk_u8, lane, aligned4);
        uint wp = simd_shuffle(wc, prev_lane);
        o.v0 = exl3_decode_code_h(((wp << 20u) | (wc >> 12u)) >> 16u, variant);
        o.v1 = exl3_decode_code_h(((wp << 24u) | (wc >> 8u))  >> 16u, variant);
        o.v2 = exl3_decode_code_h(((wp << 28u) | (wc >> 4u))  >> 16u, variant);
        o.v3 = exl3_decode_code_h(wc >> 16u, variant);
        o.v4 = exl3_decode_code_h((wc >> 12u) & 0xFFFFu, variant);
        o.v5 = exl3_decode_code_h((wc >> 8u)  & 0xFFFFu, variant);
        o.v6 = exl3_decode_code_h((wc >> 4u)  & 0xFFFFu, variant);
        o.v7 = exl3_decode_code_h(wc & 0xFFFFu, variant);
    } else if (bits2 <= 4u) {
        uint rw = (lane < n_u32) ? exl3_rd_u32_opt(pk_u8, lane, aligned4) : 0u;
        uint u0 = simd_shuffle(rw, ushort(w0));
        uint u1 = simd_shuffle(rw, ushort(w1));
        uint win = uint(((ulong(u0) << 32u) | ulong(u1)) >> (32u - b0));
        o.v0 = exl3_decode_code_h(win >> 16u, variant);
        o.v1 = exl3_decode_code_h((win >> (16u - d1)) & 0xFFFFu, variant);
        o.v2 = exl3_decode_code_h((win >> (16u - d2)) & 0xFFFFu, variant);
        o.v3 = exl3_decode_code_h((win >> (16u - d3)) & 0xFFFFu, variant);
        o.v4 = exl3_decode_code_h((win >> (16u - d4)) & 0xFFFFu, variant);
        o.v5 = exl3_decode_code_h((win >> (16u - d5)) & 0xFFFFu, variant);
        o.v6 = exl3_decode_code_h((win >> (16u - d6)) & 0xFFFFu, variant);
        o.v7 = exl3_decode_code_h((win >> (16u - d7)) & 0xFFFFu, variant);
    } else if (bits2 <= 7u) {
        uint rw = (lane < n_u32) ? exl3_rd_u32_opt(pk_u8, lane, aligned4) : 0u;
        uint u0 = simd_shuffle(rw, ushort(w0));
        uint u1 = simd_shuffle(rw, ushort(w1));
        uint u2 = simd_shuffle(rw, ushort(w2));
        uint rsh = 32u - b0;
        uint hi = uint(((ulong(u0) << 32u) | ulong(u1)) >> rsh);
        uint lo = uint(((ulong(u1) << 32u) | ulong(u2)) >> rsh);
        ulong win64 = (ulong(hi) << 32u) | ulong(lo);
        o.v0 = exl3_decode_code_h(uint(win64 >> 48u), variant);
        o.v1 = exl3_decode_code_h(uint(win64 >> (48u - d1)) & 0xFFFFu, variant);
        o.v2 = exl3_decode_code_h(uint(win64 >> (48u - d2)) & 0xFFFFu, variant);
        o.v3 = exl3_decode_code_h(uint(win64 >> (48u - d3)) & 0xFFFFu, variant);
        o.v4 = exl3_decode_code_h(uint(win64 >> (48u - d4)) & 0xFFFFu, variant);
        o.v5 = exl3_decode_code_h(uint(win64 >> (48u - d5)) & 0xFFFFu, variant);
        o.v6 = exl3_decode_code_h(uint(win64 >> (48u - d6)) & 0xFFFFu, variant);
        o.v7 = exl3_decode_code_h(uint(win64 >> (48u - d7)) & 0xFFFFu, variant);
    } else {
        uint u0, u1;
        if (aligned4 && w1 == w0 + 1u && ((uintptr_t(pk_u8 + ulong(w0) * 4u) & 7UL) == 0UL)) {
            uint2 u01 = *(device const uint2 *)(pk_u8 + ulong(w0) * 4u);
            u0 = u01.x; u1 = u01.y;
        } else {
            u0 = exl3_rd_u32_opt(pk_u8, w0, aligned4);
            u1 = exl3_rd_u32_opt(pk_u8, w1, aligned4);
        }
        uint u2 = exl3_rd_u32_opt(pk_u8, w2, aligned4);
        uint u3 = (bits2 > 10u) ? exl3_rd_u32_opt(pk_u8, w3, aligned4) : 0u;
        o.v0 = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, b0 + d0, bits2), variant);
        o.v1 = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, b0 + d1, bits2), variant);
        o.v2 = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, b0 + d2, bits2), variant);
        o.v3 = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, b0 + d3, bits2), variant);
        o.v4 = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, b0 + d4, bits2), variant);
        o.v5 = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, b0 + d5, bits2), variant);
        o.v6 = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, b0 + d6, bits2), variant);
        o.v7 = exl3_decode_code_h(exl3_win_state(u0, u1, u2, u3, b0 + d7, bits2), variant);
    }
    return o;
}

/* Wave 19-2: In-Register Fused FWHT-128 + EXL3 M=1 Decode GEMV (+ optional H_128 * sv + bias)
 *   - Grid: (N_pad / 128, M, 1), TG: 256/512/1024 threads (8/16/32 SGs -> 1/2/4 K-slices x 8 tn-tiles)
 *   - TG SRAM: 2,048 B (s_xh[4][64] float2, XOR-swizzled 0-BC, aliased for output reduction/FWHT!)
 *   - Eliminates 100% of separate be_m_exl3_fwht128_scale dispatches & b_xhad/b_yh DRAM roundtrips! */
struct Exl3FusedFwhtP {
    uint M;
    uint K;
    uint N;
    uint N_pad;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint has_su;
    uint apply_sv;
    uint has_bias;
    float sv_scale;
};
kernel void be_m_exl3_fused_fwht_gemv_m1(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *su_vec [[buffer(2)]],
    device const float *sv_vec [[buffer(3)]],
    device const float *bias_vec [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Exl3FusedFwhtP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint blk128 = tgid.x, m = tgid.y;
    if (blk128 * 8u >= p.tn || m >= p.M) return;

    threadgroup float2 s_xh2[16][64]; /* 8,192 B <= 8 KiB GOLD (up to 16 K-blocks batched, 0-BC) */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = min(4u, max(1u, nsg >> 3u));
    const uint batch_kb = min(nsg, 16u);
    const uint p_w0 = lane * 2u;
    const uint p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;

    uint tile_n = blk128 * 8u + sg_n;
    bool tn_ok = (tile_n < p.tn);
    device const uint *tp = trellis_u32 + ulong(tn_ok ? tile_n : 0u) * ulong(p.tk) * n_u32;
    device const float *xr = x + ulong(m) * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);

    uint n_kb = p.tk >> 3u;
    for (uint kb0 = 0u; kb0 < n_kb; kb0 += batch_kb) {
        if (sg < batch_kb && (kb0 + sg) < n_kb) {
            uint kbase_x = (kb0 + sg) * 128u + off4;
            float4 xv = float4(0.0f);
            if (kbase_x + 3u < p.K) {
                xv = *(device const float4 *)(xr + kbase_x);
                if (p.has_su != 0u) xv *= *(device const float4 *)(su_vec + kbase_x);
            } else {
                if (kbase_x + 0u < p.K) xv.x = xr[kbase_x + 0u] * ((p.has_su != 0u) ? su_vec[kbase_x + 0u] : 1.0f);
                if (kbase_x + 1u < p.K) xv.y = xr[kbase_x + 1u] * ((p.has_su != 0u) ? su_vec[kbase_x + 1u] : 1.0f);
                if (kbase_x + 2u < p.K) xv.z = xr[kbase_x + 2u] * ((p.has_su != 0u) ? su_vec[kbase_x + 2u] : 1.0f);
            }
            float4 hv = exl3_fwht128_f4(xv * kInvSqrt128, lane);
            s_xh2[sg][p_w0 ^ sw_w] = hv.xy;
            s_xh2[sg][p_w1 ^ sw_w] = hv.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tn_ok) {
            uint rem_t = min(batch_kb, n_kb - kb0) * 8u;
            uint t0 = kb0 * 8u;
            uint l3 = lane & 3u;
            if (bits2 == 8u) {
                for (uint t_loc = sg_k; t_loc < rem_t; t_loc += k_slices) {
                    uint bi = t_loc >> 3u;
                    uint tk_loc = t_loc & 7u;
                    uint pa = tk_loc * 8u + l3;
                    uint sw = (tk_loc >> 1u) & 1u;
                    float2 xa = s_xh2[bi][pa ^ sw];
                    float2 xb = s_xh2[bi][(pa + 4u) ^ sw];

                    uint wc = tp[ulong(t0 + t_loc) * 32u + lane];
                    uint wp = simd_shuffle(wc, prev_lane);
                    a0 = fma(exl3_decode_code_fast(((wp << 20u) | (wc >> 12u)) >> 16u, variant), xa.x,
                         fma(exl3_decode_code_fast(((wp << 24u) | (wc >> 8u))  >> 16u, variant), xa.y,
                         fma(exl3_decode_code_fast(((wp << 28u) | (wc >> 4u))  >> 16u, variant), xb.x,
                         fma(exl3_decode_code_fast(wc >> 16u, variant), xb.y, a0))));
                    a1 = fma(exl3_decode_code_fast((wc >> 12u) & 0xFFFFu, variant), xa.x,
                         fma(exl3_decode_code_fast((wc >> 8u)  & 0xFFFFu, variant), xa.y,
                         fma(exl3_decode_code_fast((wc >> 4u)  & 0xFFFFu, variant), xb.x,
                         fma(exl3_decode_code_fast(wc & 0xFFFFu, variant), xb.y, a1))));
                }
            } else {
                for (uint t_loc = sg_k; t_loc < rem_t; t_loc += k_slices) {
                    uint bi = t_loc >> 3u;
                    uint tk_loc = t_loc & 7u;
                    uint pa = tk_loc * 8u + l3;
                    uint sw = (tk_loc >> 1u) & 1u;
                    float2 xa = s_xh2[bi][pa ^ sw];
                    float2 xb = s_xh2[bi][(pa + 4u) ^ sw];

                    Exl3W8 qw = exl3_decode_8w_f32_core((device const uint8_t *)(tp + ulong(t0 + t_loc) * n_u32), true,
                                                        bits2, variant, lane, prev_lane, n_u32,
                                                        _w0, _w1, _w2, _w3, _b0, _d0, _d1, _d2, _d3, _d4, _d5, _d6, _d7);
                    a0 = fma(qw.v0, xa.x, fma(qw.v1, xa.y, fma(qw.v2, xb.x, fma(qw.v3, xb.y, a0))));
                    a1 = fma(qw.v4, xa.x, fma(qw.v5, xa.y, fma(qw.v6, xb.x, fma(qw.v7, xb.y, a1))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);

    threadgroup float *s_red = (threadgroup float *)s_xh2;
    if ((lane & 3u) == 0u) {
        uint i0 = sg_n * 16u + tc0;
        uint i1 = i0 + 8u;
        s_red[sg_k * 128u + (i0 ^ (i0 >> 5u))] = tn_ok ? a0 : 0.0f;
        s_red[sg_k * 128u + (i1 ^ (i1 >> 5u))] = tn_ok ? a1 : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        float4 yv = float4(s_red[s0], s_red[s1], s_red[s2], s_red[s3]);
        for (uint ks = 1u; ks < k_slices; ++ks) {
            threadgroup const float *sr = s_red + ks * 128u;
            yv += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
        }
        uint base = blk128 * 128u + off4;
        if (p.apply_sv == 0u) {
            *(device float4 *)(y + ulong(m) * p.N_pad + base) = yv * p.sv_scale;
            return;
        }
        float4 hv = exl3_fwht128_f4(yv, lane);
        float4 sv4 = (*(device const float4 *)(sv_vec + base)) * p.sv_scale;
        float4 r4 = hv * sv4;
        device float *dst = y + ulong(m) * p.N;
        if (p.has_bias != 0u) {
            if (base + 0u < p.N) dst[base + 0u] = r4.x + bias_vec[base + 0u];
            if (base + 1u < p.N) dst[base + 1u] = r4.y + bias_vec[base + 1u];
            if (base + 2u < p.N) dst[base + 2u] = r4.z + bias_vec[base + 2u];
            if (base + 3u < p.N) dst[base + 3u] = r4.w + bias_vec[base + 3u];
        } else if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = r4;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = r4.x;
            if (base + 1u < p.N) dst[base + 1u] = r4.y;
            if (base + 2u < p.N) dst[base + 2u] = r4.z;
        }
    }
}

/* Wave 19-3: Batched Verify M=2..8 Fused FWHT-128 + EXL3 Trellis GEMV (+ optional H_128 * sv + bias)
 *   - Grid: (N_pad / 128, (M + 7) / 8, 1), TG: 256/512 threads (8/16 SGs -> 1/2 K-slices x 8 tn-tiles)
 *   - TG SRAM: 8,192 B <= 8 KiB GOLD (s_xh2[2][8][64] float2, XOR-swizzled 0-BC, aliased for output!)
 *   - All 8 SGs per K-slice transform all mc <= 8 M-rows in parallel -> unpack trellis ONCE across 8 rows! */
kernel void be_m_exl3_fused_fwht_gemv_m8(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *su_vec [[buffer(2)]],
    device const float *sv_vec [[buffer(3)]],
    device const float *bias_vec [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Exl3FusedFwhtP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint blk128 = tgid.x, m0 = tgid.y * 8u;
    if (blk128 * 8u >= p.tn || m0 >= p.M) return;

    threadgroup float2 s_xh2[2][8][64]; /* 8,192 B <= 8 KiB GOLD! */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint mc = min(8u, p.M - m0);
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = min(2u, max(1u, nsg >> 3u));
    const uint p_w0 = lane * 2u;
    const uint p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;

    uint tile_n = blk128 * 8u + sg_n;
    bool tn_ok = (tile_n < p.tn);
    device const uint *tp = trellis_u32 + ulong(tn_ok ? tile_n : 0u) * ulong(p.tk) * n_u32;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f, a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f, a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;
    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);

    uint n_kb = p.tk >> 3u;
    for (uint kb0 = 0u; kb0 < n_kb; kb0 += k_slices) {
        uint kb = kb0 + sg_k;
        if (sg_n < mc && kb < n_kb) {
            device const float *xr = x + ulong(m0 + sg_n) * p.K;
            uint kbase_x = kb * 128u + off4;
            float4 xv = float4(0.0f);
            if (kbase_x + 3u < p.K) {
                xv = *(device const float4 *)(xr + kbase_x);
                if (p.has_su != 0u) xv *= *(device const float4 *)(su_vec + kbase_x);
            } else {
                if (kbase_x + 0u < p.K) xv.x = xr[kbase_x + 0u] * ((p.has_su != 0u) ? su_vec[kbase_x + 0u] : 1.0f);
                if (kbase_x + 1u < p.K) xv.y = xr[kbase_x + 1u] * ((p.has_su != 0u) ? su_vec[kbase_x + 1u] : 1.0f);
                if (kbase_x + 2u < p.K) xv.z = xr[kbase_x + 2u] * ((p.has_su != 0u) ? su_vec[kbase_x + 2u] : 1.0f);
            }
            float4 hv = exl3_fwht128_f4(xv * kInvSqrt128, lane);
            s_xh2[sg_k][sg_n][p_w0 ^ sw_w] = hv.xy;
            s_xh2[sg_k][sg_n][p_w1 ^ sw_w] = hv.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tn_ok && kb < n_kb) {
            uint t_base = kb * 8u;
            uint l3 = lane & 3u;
            for (uint tk_loc = 0u; tk_loc < 8u; ++tk_loc) {
                uint t = t_base + tk_loc;
                Exl3W8 qw = exl3_decode_8w_f32_core((device const uint8_t *)(tp + ulong(t) * n_u32), true,
                                                    bits2, variant, lane, prev_lane, n_u32,
                                                    _w0, _w1, _w2, _w3, _b0, _d0, _d1, _d2, _d3, _d4, _d5, _d6, _d7);
                float w0 = qw.v0, w1 = qw.v1, w2 = qw.v2, w3 = qw.v3;
                float w4 = qw.v4, w5 = qw.v5, w6 = qw.v6, w7 = qw.v7;
                uint pa = tk_loc * 8u + l3;
                uint sw = (tk_loc >> 1u) & 1u;
                uint ia = pa ^ sw;
                uint ib = (pa + 4u) ^ sw;
                #define EXL3_M8_MAC_UNCOND(R, A0, A1) do { \
                    float2 xa = s_xh2[sg_k][(R)][ia]; \
                    float2 xb = s_xh2[sg_k][(R)][ib]; \
                    (A0) = fma(w0, xa.x, fma(w1, xa.y, fma(w2, xb.x, fma(w3, xb.y, (A0))))); \
                    (A1) = fma(w4, xa.x, fma(w5, xa.y, fma(w6, xb.x, fma(w7, xb.y, (A1))))); \
                } while (0)
                if (mc == 8u) {
                    EXL3_M8_MAC_UNCOND(0u, a0_0, a1_0); EXL3_M8_MAC_UNCOND(1u, a0_1, a1_1);
                    EXL3_M8_MAC_UNCOND(2u, a0_2, a1_2); EXL3_M8_MAC_UNCOND(3u, a0_3, a1_3);
                    EXL3_M8_MAC_UNCOND(4u, a0_4, a1_4); EXL3_M8_MAC_UNCOND(5u, a0_5, a1_5);
                    EXL3_M8_MAC_UNCOND(6u, a0_6, a1_6); EXL3_M8_MAC_UNCOND(7u, a0_7, a1_7);
                } else {
                    if (0u < mc) EXL3_M8_MAC_UNCOND(0u, a0_0, a1_0);
                    if (1u < mc) EXL3_M8_MAC_UNCOND(1u, a0_1, a1_1);
                    if (2u < mc) EXL3_M8_MAC_UNCOND(2u, a0_2, a1_2);
                    if (3u < mc) EXL3_M8_MAC_UNCOND(3u, a0_3, a1_3);
                    if (4u < mc) EXL3_M8_MAC_UNCOND(4u, a0_4, a1_4);
                    if (5u < mc) EXL3_M8_MAC_UNCOND(5u, a0_5, a1_5);
                    if (6u < mc) EXL3_M8_MAC_UNCOND(6u, a0_6, a1_6);
                }
                #undef EXL3_M8_MAC_UNCOND
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *s_red = (threadgroup float *)s_xh2;
    uint i0 = sg_n * 16u + tc0;
    uint i1 = i0 + 8u;
    uint sw0 = i0 ^ (i0 >> 5u);
    uint sw1 = i1 ^ (i1 >> 5u);
    #define EXL3_M8_ST_ROW(R, A0, A1) do { \
        (A0) += simd_shuffle_xor((A0), 1); (A0) += simd_shuffle_xor((A0), 2); \
        (A1) += simd_shuffle_xor((A1), 1); (A1) += simd_shuffle_xor((A1), 2); \
        if ((R) < mc && (lane & 3u) == 0u) { \
            s_red[(sg_k * 8u + (R)) * 128u + sw0] = tn_ok ? (A0) : 0.0f; \
            s_red[(sg_k * 8u + (R)) * 128u + sw1] = tn_ok ? (A1) : 0.0f; \
        } \
    } while (0)
    EXL3_M8_ST_ROW(0u, a0_0, a1_0); EXL3_M8_ST_ROW(1u, a0_1, a1_1);
    EXL3_M8_ST_ROW(2u, a0_2, a1_2); EXL3_M8_ST_ROW(3u, a0_3, a1_3);
    EXL3_M8_ST_ROW(4u, a0_4, a1_4); EXL3_M8_ST_ROW(5u, a0_5, a1_5);
    EXL3_M8_ST_ROW(6u, a0_6, a1_6); EXL3_M8_ST_ROW(7u, a0_7, a1_7);
    #undef EXL3_M8_ST_ROW
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_k == 0u && sg_n < mc) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        threadgroup const float *sy0 = s_red + sg_n * 128u;
        float4 yv = float4(sy0[s0], sy0[s1], sy0[s2], sy0[s3]);
        if (k_slices > 1u) {
            threadgroup const float *sy1 = s_red + (8u + sg_n) * 128u;
            yv += float4(sy1[s0], sy1[s1], sy1[s2], sy1[s3]);
        }
        uint base = blk128 * 128u + off4;
        if (p.apply_sv == 0u) {
            *(device float4 *)(y + ulong(m0 + sg_n) * p.N_pad + base) = yv * p.sv_scale;
            return;
        }
        float4 hv = exl3_fwht128_f4(yv, lane);
        float4 sv4 = (*(device const float4 *)(sv_vec + base)) * p.sv_scale;
        float4 r4 = hv * sv4;
        device float *dst = y + ulong(m0 + sg_n) * p.N;
        if (p.has_bias != 0u) {
            if (base + 0u < p.N) dst[base + 0u] = r4.x + bias_vec[base + 0u];
            if (base + 1u < p.N) dst[base + 1u] = r4.y + bias_vec[base + 1u];
            if (base + 2u < p.N) dst[base + 2u] = r4.z + bias_vec[base + 2u];
            if (base + 3u < p.N) dst[base + 3u] = r4.w + bias_vec[base + 3u];
        } else if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = r4;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = r4.x;
            if (base + 1u < p.N) dst[base + 1u] = r4.y;
            if (base + 2u < p.N) dst[base + 2u] = r4.z;
        }
    }
}

/* Wave 19-4: Fused Gate + Up + SiLU/GELU EXL3 M=1 Decode GEMV
 *   - Grid: (N_pad / 128, M, 1), TG: 256/512/1024 threads (8/16/32 SGs -> 1/2/4 K-slices x 8 tn-tiles)
 *   - TG SRAM: 4,096 B <= 8 KiB GOLD (s_xh2[4][128] float2, XOR-swizzled 0-BC, 4 float accs/lane!)
 *   - Reads input hidden vector x ONCE -> transforms x*su_gate & x*su_up in registers ->
 *     dots BOTH W_gate and W_up in one launch -> applies H_128*sv + bias + act(g)*u! */
struct Exl3FguP {
    uint M;
    uint K;
    uint N;
    uint N_pad;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint act_kind;     /* 0=SiLU, 1=GELU_tanh, 2..4=clipped SiLU */
    uint same_su;      /* 1 if su_gate == su_up */
    uint has_bias_g;
    uint has_bias_u;
    float sv_scale;
};
kernel void be_m_exl3_fused_fgu_gemv_m1(
    device const uint *gate_u32 [[buffer(0)]],
    device const uint *up_u32 [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *su_gate [[buffer(3)]],
    device const float *su_up [[buffer(4)]],
    device const float *sv_gate [[buffer(5)]],
    device const float *sv_up [[buffer(6)]],
    device const float *bias_gate [[buffer(7)]],
    device const float *bias_up [[buffer(8)]],
    device float *y [[buffer(9)]],
    constant Exl3FguP &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint blk128 = tgid.x, m = tgid.y;
    if (blk128 * 8u >= p.tn || m >= p.M) return;

    threadgroup float2 s_xh2[8][128]; /* 8,192 B <= 8 KiB GOLD: 8 K-blocks batched, [bi][0..63]=gate, [64..127]=up */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = min(4u, max(1u, nsg >> 3u));
    const uint batch_kb = min(nsg, 8u);
    const uint p_w0 = lane * 2u;
    const uint p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;

    uint tile_n = blk128 * 8u + sg_n;
    bool tn_ok = (tile_n < p.tn);
    ulong off_t = ulong(tn_ok ? tile_n : 0u) * ulong(p.tk) * n_u32;
    device const uint *gp = gate_u32 + off_t;
    device const uint *up = up_u32 + off_t;
    device const float *xr = x + ulong(m) * p.K;

    float ga0 = 0.0f, ga1 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f;
    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);

    uint n_kb = p.tk >> 3u;
    for (uint kb0 = 0u; kb0 < n_kb; kb0 += batch_kb) {
        if (sg < batch_kb && (kb0 + sg) < n_kb) {
            uint kbase_x = (kb0 + sg) * 128u + off4;
            float4 xv = float4(0.0f);
            float4 sug = float4(0.0f);
            float4 suu = float4(0.0f);
            if (kbase_x + 3u < p.K) {
                xv = *(device const float4 *)(xr + kbase_x);
                sug = *(device const float4 *)(su_gate + kbase_x);
                if (p.same_su == 0u) suu = *(device const float4 *)(su_up + kbase_x);
            } else {
                if (kbase_x + 0u < p.K) { xv.x = xr[kbase_x + 0u]; sug.x = su_gate[kbase_x + 0u]; if (p.same_su == 0u) suu.x = su_up[kbase_x + 0u]; }
                if (kbase_x + 1u < p.K) { xv.y = xr[kbase_x + 1u]; sug.y = su_gate[kbase_x + 1u]; if (p.same_su == 0u) suu.y = su_up[kbase_x + 1u]; }
                if (kbase_x + 2u < p.K) { xv.z = xr[kbase_x + 2u]; sug.z = su_gate[kbase_x + 2u]; if (p.same_su == 0u) suu.z = su_up[kbase_x + 2u]; }
            }
            float4 xvs = xv * kInvSqrt128;
            float4 hg = exl3_fwht128_f4(xvs * sug, lane);
            s_xh2[sg][p_w0 ^ sw_w] = hg.xy;
            s_xh2[sg][p_w1 ^ sw_w] = hg.zw;
            if (p.same_su == 0u) {
                float4 hu = exl3_fwht128_f4(xvs * suu, lane);
                s_xh2[sg][64u + (p_w0 ^ sw_w)] = hu.xy;
                s_xh2[sg][64u + (p_w1 ^ sw_w)] = hu.zw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tn_ok) {
            uint rem_t = min(batch_kb, n_kb - kb0) * 8u;
            uint t0 = kb0 * 8u;
            uint l3 = lane & 3u;
            uint u_off = (p.same_su != 0u) ? 0u : 64u;
            if (bits2 == 8u) {
                for (uint t_loc = sg_k; t_loc < rem_t; t_loc += k_slices) {
                    uint bi = t_loc >> 3u;
                    uint tk_loc = t_loc & 7u;
                    uint pa = tk_loc * 8u + l3;
                    uint sw = (tk_loc >> 1u) & 1u;
                    uint ia = pa ^ sw, ib = (pa + 4u) ^ sw;
                    float2 xga = s_xh2[bi][ia], xgb = s_xh2[bi][ib];
                    float2 xua = s_xh2[bi][u_off + ia], xub = s_xh2[bi][u_off + ib];

                    ulong toff = ulong(t0 + t_loc) * 32u + lane;
                    uint gwc = gp[toff], uwc = up[toff];
                    uint gwp = simd_shuffle(gwc, prev_lane);
                    uint uwp = simd_shuffle(uwc, prev_lane);

                    ga0 = fma(exl3_decode_code_fast(((gwp << 20u) | (gwc >> 12u)) >> 16u, variant), xga.x,
                          fma(exl3_decode_code_fast(((gwp << 24u) | (gwc >> 8u))  >> 16u, variant), xga.y,
                          fma(exl3_decode_code_fast(((gwp << 28u) | (gwc >> 4u))  >> 16u, variant), xgb.x,
                          fma(exl3_decode_code_fast(gwc >> 16u, variant), xgb.y, ga0))));
                    ga1 = fma(exl3_decode_code_fast((gwc >> 12u) & 0xFFFFu, variant), xga.x,
                          fma(exl3_decode_code_fast((gwc >> 8u)  & 0xFFFFu, variant), xga.y,
                          fma(exl3_decode_code_fast((gwc >> 4u)  & 0xFFFFu, variant), xgb.x,
                          fma(exl3_decode_code_fast(gwc & 0xFFFFu, variant), xgb.y, ga1))));

                    ua0 = fma(exl3_decode_code_fast(((uwp << 20u) | (uwc >> 12u)) >> 16u, variant), xua.x,
                          fma(exl3_decode_code_fast(((uwp << 24u) | (uwc >> 8u))  >> 16u, variant), xua.y,
                          fma(exl3_decode_code_fast(((uwp << 28u) | (uwc >> 4u))  >> 16u, variant), xub.x,
                          fma(exl3_decode_code_fast(uwc >> 16u, variant), xub.y, ua0))));
                    ua1 = fma(exl3_decode_code_fast((uwc >> 12u) & 0xFFFFu, variant), xua.x,
                          fma(exl3_decode_code_fast((uwc >> 8u)  & 0xFFFFu, variant), xua.y,
                          fma(exl3_decode_code_fast((uwc >> 4u)  & 0xFFFFu, variant), xub.x,
                          fma(exl3_decode_code_fast(uwc & 0xFFFFu, variant), xub.y, ua1))));
                }
            } else {
                for (uint t_loc = sg_k; t_loc < rem_t; t_loc += k_slices) {
                    uint bi = t_loc >> 3u;
                    uint tk_loc = t_loc & 7u;
                    uint pa = tk_loc * 8u + l3;
                    uint sw = (tk_loc >> 1u) & 1u;
                    uint ia = pa ^ sw, ib = (pa + 4u) ^ sw;
                    float2 xga = s_xh2[bi][ia], xgb = s_xh2[bi][ib];
                    float2 xua = s_xh2[bi][u_off + ia], xub = s_xh2[bi][u_off + ib];
                    ulong toff = ulong(t0 + t_loc) * n_u32;

                    Exl3W8 gq = exl3_decode_8w_f32_core((device const uint8_t *)(gp + toff), true,
                                                        bits2, variant, lane, prev_lane, n_u32,
                                                        _w0, _w1, _w2, _w3, _b0, _d0, _d1, _d2, _d3, _d4, _d5, _d6, _d7);
                    ga0 = fma(gq.v0, xga.x, fma(gq.v1, xga.y, fma(gq.v2, xgb.x, fma(gq.v3, xgb.y, ga0))));
                    ga1 = fma(gq.v4, xga.x, fma(gq.v5, xga.y, fma(gq.v6, xgb.x, fma(gq.v7, xgb.y, ga1))));
                    Exl3W8 uq = exl3_decode_8w_f32_core((device const uint8_t *)(up + toff), true,
                                                        bits2, variant, lane, prev_lane, n_u32,
                                                        _w0, _w1, _w2, _w3, _b0, _d0, _d1, _d2, _d3, _d4, _d5, _d6, _d7);
                    ua0 = fma(uq.v0, xua.x, fma(uq.v1, xua.y, fma(uq.v2, xub.x, fma(uq.v3, xub.y, ua0))));
                    ua1 = fma(uq.v4, xua.x, fma(uq.v5, xua.y, fma(uq.v6, xub.x, fma(uq.v7, xub.y, ua1))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ga0 += simd_shuffle_xor(ga0, 1); ga0 += simd_shuffle_xor(ga0, 2);
    ga1 += simd_shuffle_xor(ga1, 1); ga1 += simd_shuffle_xor(ga1, 2);
    ua0 += simd_shuffle_xor(ua0, 1); ua0 += simd_shuffle_xor(ua0, 2);
    ua1 += simd_shuffle_xor(ua1, 1); ua1 += simd_shuffle_xor(ua1, 2);

    threadgroup float *s_red = (threadgroup float *)s_xh2;
    if ((lane & 3u) == 0u) {
        uint i0 = sg_n * 16u + tc0;
        uint i1 = i0 + 8u;
        uint s0 = i0 ^ (i0 >> 5u), s1 = i1 ^ (i1 >> 5u);
        s_red[sg_k * 256u + s0] = tn_ok ? ga0 : 0.0f;
        s_red[sg_k * 256u + s1] = tn_ok ? ga1 : 0.0f;
        s_red[sg_k * 256u + 128u + s0] = tn_ok ? ua0 : 0.0f;
        s_red[sg_k * 256u + 128u + s1] = tn_ok ? ua1 : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        float4 yg = float4(s_red[s0], s_red[s1], s_red[s2], s_red[s3]);
        float4 yu = float4(s_red[128u + s0], s_red[128u + s1], s_red[128u + s2], s_red[128u + s3]);
        for (uint ks = 1u; ks < k_slices; ++ks) {
            threadgroup const float *sr = s_red + ks * 256u;
            yg += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
            yu += float4(sr[128u + s0], sr[128u + s1], sr[128u + s2], sr[128u + s3]);
        }
        uint base = blk128 * 128u + off4;
        float4 g4 = exl3_fwht128_f4(yg, lane) * ((*(device const float4 *)(sv_gate + base)) * p.sv_scale);
        float4 u4 = exl3_fwht128_f4(yu, lane) * ((*(device const float4 *)(sv_up   + base)) * p.sv_scale);
        if (p.has_bias_g != 0u) {
            if (base + 0u < p.N) g4.x += bias_gate[base + 0u];
            if (base + 1u < p.N) g4.y += bias_gate[base + 1u];
            if (base + 2u < p.N) g4.z += bias_gate[base + 2u];
            if (base + 3u < p.N) g4.w += bias_gate[base + 3u];
        }
        if (p.has_bias_u != 0u) {
            if (base + 0u < p.N) u4.x += bias_up[base + 0u];
            if (base + 1u < p.N) u4.y += bias_up[base + 1u];
            if (base + 2u < p.N) u4.z += bias_up[base + 2u];
            if (base + 3u < p.N) u4.w += bias_up[base + 3u];
        }
        float4 r4 = float4(exl3_act_mul(g4.x, u4.x, p.act_kind),
                           exl3_act_mul(g4.y, u4.y, p.act_kind),
                           exl3_act_mul(g4.z, u4.z, p.act_kind),
                           exl3_act_mul(g4.w, u4.w, p.act_kind));
        device float *dst = y + ulong(m) * p.N;
        if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = r4;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = r4.x;
            if (base + 1u < p.N) dst[base + 1u] = r4.y;
            if (base + 2u < p.N) dst[base + 2u] = r4.z;
        }
    }
}

/* Wave 19-5: Direct-Register-Dequant Metal 3.2 simdgroup_half8x8 EXL3 Prefill GEMM (M1-M5)
 *   - BM=32, BN=64, BK=32, 4 SGs (128t, 2x2 SG grid -> 8 float8x8 accs = 0 B alloca!)
 *   - +8-padded half tiles: sX[32*40] (2,560 B) + transposed sW[32*72] (4,608 B) = 7,168 B <= 8 KiB GOLD!
 *   - Zero-BC half2 SIMD-transpose store into sW -> non-transposed simdgroup_load (eliminates 100% of
 *     be_m_exl3_deq_tile_bf16 DRAM micro-tile roundtrips with exact FP16 codebook precision!) */
struct Exl3M3H8P {
    uint M;
    uint K;
    uint N_pad;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint n0_tile;
    uint tn_loc;
    uint out_ld;
    float x_scale;
    float out_scale;
};
kernel void be_m3_exl3_qmm_h8x8_32x64(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device float *y_h [[buffer(2)]],
    constant Exl3M3H8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* Wave 29A M3.2 Roofline BM=64 BN=64 BK=32 (8 SGs = 256t, WM=4 x WN=2):
     *   - sX[64 * 40] (5,120 B, 0 BC!) + sW[32 * 68] (4,352 B, 0 BC!) = 9,472 B (9.25 KiB -> 3 TGs/core!)
     *   - 2x more M-rows per weight tile decode, 1 trellis tile/SG (zero shuffle!), 0 B alloca! */
    threadgroup half sX[64 * 40] __attribute__((aligned(16)));
    threadgroup half sW[32 * 68] __attribute__((aligned(16)));

    const uint loc_tn_base = tgid.x * 4u;
    const uint m0 = tgid.y * 64u;
    if (loc_tn_base >= p.tn_loc || m0 >= p.M) return;

    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32 = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);

    /* 8 SGs decode 2 tk x 4 tn = 8 tiles (1 tile/SG -> 2x decode throughput!) */
    const uint kt_sg = sg >> 2u; /* 0..1 */
    const uint tn_sg = sg & 3u;  /* 0..3 */
    const uint r0 = tn_sg * 16u + tc0;
    const uint r1 = r0 + 8u;
    const uint loc_tn = loc_tn_base + tn_sg;
    const uint tn_tile = p.n0_tile + loc_tn;
    const bool tn_ok = (loc_tn < p.tn_loc) && (tn_tile < p.tn);
    const ulong tile_stride = ulong(p.tk) * n_u32;
    device const uint *tp = trellis_u32 + ulong(tn_ok ? tn_tile : 0u) * tile_stride;

    /* 256 threads load 64 rows x 32 cols of X (2 float4s/thread = 8 halfs/thread, coalesced!) */
    const uint tid = sg * 32u + lane;
    const uint xr0 = tid >> 3u;            /* 0..31 */
    const uint xr1 = xr0 + 32u;            /* 32..63 */
    const uint xc4 = (tid & 7u) << 2u;     /* 0,4..28 */
    const bool ok_x0 = (m0 + xr0 < p.M);
    const bool ok_x1 = (m0 + xr1 < p.M);
    const float x_sc = p.x_scale;
    const bool unit_xsc = (x_sc == 1.0f);
    device const float *xp0 = x_h + ulong(ok_x0 ? (m0 + xr0) : 0u) * p.K + xc4;
    device const float *xp1 = x_h + ulong(ok_x1 ? (m0 + xr1) : 0u) * p.K + xc4;

    const uint sg_m = sg >> 1u; /* 0..3 -> 64 M rows (16/SG) */
    const uint sg_n = sg & 1u;  /* 0..1 -> 64 N cols (32/SG) */

    EXL3_HOIST_WIN(lane, bits2, n_u32, ring_bits);

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    const uint kbase = kt_sg * 16u + k_off;
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 vx0 = ok_x0 ? *(device const float4 *)(xp0 + k0) : float4(0.0f);
        float4 vx1 = ok_x1 ? *(device const float4 *)(xp1 + k0) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 40u + xc4) = half4(clamp(unit_xsc ? vx0 : (vx0 * x_sc), -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 40u + xc4) = half4(clamp(unit_xsc ? vx1 : (vx1 * x_sc), -65504.0f, 65504.0f));

        uint t_idx = (k0 >> 4u) + kt_sg;
        if (tn_ok) {
            Exl3H8 qh = exl3_decode_8w_h_core((device const uint8_t *)(tp + ulong(t_idx) * n_u32), true,
                                              bits2, variant, lane, prev_lane, n_u32,
                                              _w0, _w1, _w2, _w3, _b0, _d0, _d1, _d2, _d3, _d4, _d5, _d6, _d7);
            sW[(kbase + 0u) * 68u + r0] = qh.v0;
            sW[(kbase + 1u) * 68u + r0] = qh.v1;
            sW[(kbase + 8u) * 68u + r0] = qh.v2;
            sW[(kbase + 9u) * 68u + r0] = qh.v3;
            sW[(kbase + 0u) * 68u + r1] = qh.v4;
            sW[(kbase + 1u) * 68u + r1] = qh.v5;
            sW[(kbase + 8u) * 68u + r1] = qh.v6;
            sW[(kbase + 9u) * 68u + r1] = qh.v7;
        } else {
            sW[(kbase + 0u) * 68u + r0] = 0.0h;
            sW[(kbase + 1u) * 68u + r0] = 0.0h;
            sW[(kbase + 8u) * 68u + r0] = 0.0h;
            sW[(kbase + 9u) * 68u + r0] = 0.0h;
            sW[(kbase + 0u) * 68u + r1] = 0.0h;
            sW[(kbase + 1u) * 68u + r1] = 0.0h;
            sW[(kbase + 8u) * 68u + r1] = 0.0h;
            sW[(kbase + 9u) * 68u + r1] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 40u + ks, 40u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 40u + ks, 40u);
            simdgroup_load(mb0, sW + ks * 68u + sg_n * 32u +  0u, 68u);
            simdgroup_load(mb1, sW + ks * 68u + sg_n * 32u +  8u, 68u);
            simdgroup_load(mb2, sW + ks * 68u + sg_n * 32u + 16u, 68u);
            simdgroup_load(mb3, sW + ks * 68u + sg_n * 32u + 24u, 68u);
            simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
            simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
            simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
            simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
            simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
            simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
            simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
            simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
        }
        if (k0 + 32u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_c0 = p.n0_tile * 16u;
    uint n_lim = min(p.tn_loc * 16u, p.N_pad - out_c0);
    uint out_ld = (p.out_ld != 0u) ? p.out_ld : p.N_pad;
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u;
    uint on0 = loc_tn_base * 16u + sg_n * 32u;
    float o_sc = p.out_scale;
    bool unit_sc = (o_sc == 1.0f);

    if (unit_sc && om1 + 8u <= p.M && on0 + 32u <= n_lim) {
        simdgroup_store(c00, y_h + ulong(om0) * out_ld + (out_c0 + on0 +  0u), out_ld);
        simdgroup_store(c01, y_h + ulong(om0) * out_ld + (out_c0 + on0 +  8u), out_ld);
        simdgroup_store(c02, y_h + ulong(om0) * out_ld + (out_c0 + on0 + 16u), out_ld);
        simdgroup_store(c03, y_h + ulong(om0) * out_ld + (out_c0 + on0 + 24u), out_ld);
        simdgroup_store(c10, y_h + ulong(om1) * out_ld + (out_c0 + on0 +  0u), out_ld);
        simdgroup_store(c11, y_h + ulong(om1) * out_ld + (out_c0 + on0 +  8u), out_ld);
        simdgroup_store(c12, y_h + ulong(om1) * out_ld + (out_c0 + on0 + 16u), out_ld);
        simdgroup_store(c13, y_h + ulong(om1) * out_ld + (out_c0 + on0 + 24u), out_ld);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sEdge = (threadgroup float *)sX;
        #define EXL3_M3_STORE_EDGE(ACC, OM, ON) do { \
            if ((OM) < p.M && (ON) < n_lim) { \
                simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((OM) + er < p.M && (ON) + ec < n_lim) \
                        y_h[ulong((OM) + er) * out_ld + (out_c0 + (ON) + ec)] = sEdge[sg * 64u + e] * o_sc; \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } while (0)
        EXL3_M3_STORE_EDGE(c00, om0, on0 +  0u); EXL3_M3_STORE_EDGE(c01, om0, on0 +  8u);
        EXL3_M3_STORE_EDGE(c02, om0, on0 + 16u); EXL3_M3_STORE_EDGE(c03, om0, on0 + 24u);
        EXL3_M3_STORE_EDGE(c10, om1, on0 +  0u); EXL3_M3_STORE_EDGE(c11, om1, on0 +  8u);
        EXL3_M3_STORE_EDGE(c12, om1, on0 + 16u); EXL3_M3_STORE_EDGE(c13, om1, on0 + 24u);
        #undef EXL3_M3_STORE_EDGE
    }
}

/* ============================================================================
 * Wave 20A EXL3 Extreme Speedup Kernels (Metal 3.2 GOLD, Apple7 M1 - Apple10 M5):
 *   - Universal branchless mcg (var=1), mul1 (var=2), 3inst (var=0) across ALL kernels
 *   - Supports F32 / F16 (.suh/.svh zero-copy) / packed 1-bit u16 side vectors
 *   - Supports BOTH BloodEngine [tn, tk, n_u32] AND raw safetensors [tk, tn, n_u32] layouts
 *   - Supports BOTH stacked 3D [E, ...] AND per-expert offset tables (384E DeepSeek-V4.1!)
 *   1. be_m_exl3_fused_qkv_gemv_m1     : 1x FWHT-128 + simultaneous Q/K/V M=1 GEMV (3 KiB GOLD)
 *   2. be_m_exl3_moe_fgu_gemv_m1       : MoE M=1 FWHT-128 + w1/w3 Gate+Up+SwiGLU+limit (2 KiB GOLD)
 *   3. be_m_exl3_moe_fgu_gemv_m8       : MoE M=2..8 grouped FWHT-128 + w1/w3 FGU+limit (8 KiB GOLD)
 *   4. be_m_exl3_moe_down_reduce_m1    : MoE M=1 FWHT-128 + w2 Down + router-weight reduce (2 KiB GOLD)
 *   5. be_m_exl3_moe_down_reduce_m8    : MoE M=2..8 dedup FWHT-128 + w2 Down + reduce (4.6 KiB GOLD)
 *   6. be_m3_exl3_moe_h8x8_32x64       : M3.2 direct-register h8x8 sorted MoE prefill (7 KiB GOLD)
 *   7. be_m_exl3_moe_fwht128_out       : 0-SRAM batched MoE Stage-3 H_128*sv (+FGU/reduce) (0 B GOLD)
 * ============================================================================ */

inline float4 exl3_load_side4_typed(device const uint8_t *base, uint idx, uint dtype, uint lim) {
    if (dtype == 2u) {
        device const ushort *sp = (device const ushort *)base;
        uint w = uint(sp[idx >> 4u]);
        uint sh = idx & 15u;
        return float4(
            (idx + 0u < lim) ? (((w >> (sh + 0u)) & 1u) ? -1.0f : 1.0f) : 0.0f,
            (idx + 1u < lim) ? (((w >> (sh + 1u)) & 1u) ? -1.0f : 1.0f) : 0.0f,
            (idx + 2u < lim) ? (((w >> (sh + 2u)) & 1u) ? -1.0f : 1.0f) : 0.0f,
            (idx + 3u < lim) ? (((w >> (sh + 3u)) & 1u) ? -1.0f : 1.0f) : 0.0f);
    }
    if (dtype == 1u) {
        device const half *hp = (device const half *)base;
        if (idx + 3u < lim) {
            packed_half4 h4 = *(device const packed_half4 *)(hp + idx);
            return float4(float(h4.x), float(h4.y), float(h4.z), float(h4.w));
        }
        float4 r = float4(0.0f);
        if (idx + 0u < lim) r.x = float(hp[idx + 0u]);
        if (idx + 1u < lim) r.y = float(hp[idx + 1u]);
        if (idx + 2u < lim) r.z = float(hp[idx + 2u]);
        return r;
    }
    device const float *fp = (device const float *)base;
    if (idx + 3u < lim) return *(device const float4 *)(fp + idx);
    float4 r = float4(0.0f);
    if (idx + 0u < lim) r.x = fp[idx + 0u];
    if (idx + 1u < lim) r.y = fp[idx + 1u];
    if (idx + 2u < lim) r.z = fp[idx + 2u];
    return r;
}

inline float exl3_act_mul_lim(float g, float u, uint ak, float swiglu_limit) {
    if (swiglu_limit > 0.0f) {
        if (ak == 3u) return min(exl3_silu_f(g), swiglu_limit) * clamp(u, -swiglu_limit, swiglu_limit);
        if (ak == 1u) return exl3_gelu_tanh_f(min(g, swiglu_limit)) * clamp(u, -swiglu_limit, swiglu_limit);
        return exl3_silu_f(min(g, swiglu_limit)) * clamp(u, -swiglu_limit, swiglu_limit);
    }
    return exl3_act_mul(g, u, ak);
}

inline __attribute__((always_inline)) Exl3W8 exl3_decode_8w_f32(
    device const uint8_t *pk_u8, bool aligned4,
    uint bits2, uint variant, uint lane, ushort prev_lane,
    uint w0, uint w1, uint w2, uint w3, uint b0,
    uint d0, uint d1, uint d2, uint d3, uint d4, uint d5, uint d6, uint d7)
{
    return exl3_decode_8w_f32_core(pk_u8, aligned4, bits2, variant, lane, prev_lane, bits2 * 4u,
                                   w0, w1, w2, w3, b0, d0, d1, d2, d3, d4, d5, d6, d7);
}

#define EXL3_HOIST_WIN_P(PFX, LANE, BITS2) \
    const uint PFX##_nu32 = (BITS2) * 4u; \
    const uint PFX##_rb = (BITS2) * 128u; \
    const uint PFX##_end0 = (((LANE) * 8u + 1u) * (BITS2)) >> 1u; \
    const uint PFX##_st0  = (PFX##_end0 >= 16u) ? (PFX##_end0 - 16u) : (PFX##_end0 + PFX##_rb - 16u); \
    const uint PFX##_w0 = PFX##_st0 >> 5u; \
    const uint PFX##_b0 = PFX##_st0 & 31u; \
    const uint PFX##_w1 = (PFX##_w0 + 1u < PFX##_nu32) ? (PFX##_w0 + 1u) : 0u; \
    const uint PFX##_w2 = (PFX##_w1 + 1u < PFX##_nu32) ? (PFX##_w1 + 1u) : 0u; \
    const uint PFX##_w3 = (PFX##_w2 + 1u < PFX##_nu32) ? (PFX##_w2 + 1u) : 0u; \
    const uint PFX##_d0 = 0u; \
    const uint PFX##_d1 = ((2u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint PFX##_d2 = ((3u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint PFX##_d3 = ((4u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint PFX##_d4 = ((5u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint PFX##_d5 = ((6u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint PFX##_d6 = ((7u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint PFX##_d7 = ((8u * (BITS2)) >> 1u) - ((BITS2) >> 1u)

/* Wave 20A-1: Fused EXL3 QKV M=1 Decode GEMV (3,072 B GOLD, 0 BC, 0 alloca)
 *   - Computes input FWHT-128 ONCE (when same_su) or reads x ONCE (distinct su) and
 *     computes up to 3 balanced 128-col output blocks across Q, K, V simultaneously!
 *   - Grid: (n_tgs, M, 1) where n_tgs = ceil((bQ + bK + bV) / 3) (or custom balanced stride). */
struct Exl3FusedQkvP {
    uint M;
    uint K;
    uint Nq;
    uint Nk;
    uint Nv;
    uint bQ;
    uint bK;
    uint bV;
    uint n_tgs;
    uint tk;
    uint bits2_q;
    uint bits2_k;
    uint bits2_v;
    uint var_q;
    uint var_k;
    uint var_v;
    uint same_su;
    uint has_bias_q;
    uint has_bias_k;
    uint has_bias_v;
    uint su_dtype;
    uint sv_dtype;
    uint layout_k_major;
    float sv_scale;
};
kernel void be_m_exl3_fused_qkv_gemv_m1(
    device const uint8_t *wq [[buffer(0)]],
    device const uint8_t *wk [[buffer(1)]],
    device const uint8_t *wv [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const uint8_t *su_q [[buffer(4)]],
    device const uint8_t *su_k [[buffer(5)]],
    device const uint8_t *su_v [[buffer(6)]],
    device const uint8_t *sv_q [[buffer(7)]],
    device const uint8_t *sv_k [[buffer(8)]],
    device const uint8_t *sv_v [[buffer(9)]],
    device const float *bias_q [[buffer(10)]],
    device const float *bias_k [[buffer(11)]],
    device const float *bias_v [[buffer(12)]],
    device float *yq [[buffer(13)]],
    device float *yk [[buffer(14)]],
    device float *yv [[buffer(15)]],
    constant Exl3FusedQkvP &p [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    const uint m = tgid.y;
    const uint total_blks = p.bQ + p.bK + p.bV;
    if (tgid.x >= p.n_tgs || m >= p.M) return;

    threadgroup float2 s_xh2[16][64]; /* 8,192 B <= 8 KiB GOLD (up to 16 K-blocks batched, 0-BC) */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = min(4u, max(1u, nsg >> 3u));
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint p_w0 = lane * 2u;
    const uint p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;
    const uint l3 = lane & 3u;

    /* Assign up to 3 balanced 128-col superblocks across Q, K, V */
    const uint g0 = tgid.x;
    const uint g1 = tgid.x + p.n_tgs;
    const uint g2 = tgid.x + 2u * p.n_tgs;
    const bool en0 = (g0 < total_blks);
    const bool en1 = (g1 < total_blks);
    const bool en2 = (g2 < total_blks);

    const uint pr0 = (g0 < p.bQ) ? 0u : ((g0 < p.bQ + p.bK) ? 1u : 2u);
    const uint pr1 = (g1 < p.bQ) ? 0u : ((g1 < p.bQ + p.bK) ? 1u : 2u);
    const uint pr2 = (g2 < p.bQ) ? 0u : ((g2 < p.bQ + p.bK) ? 1u : 2u);
    const uint lb0 = (pr0 == 0u) ? g0 : ((pr0 == 1u) ? (g0 - p.bQ) : (g0 - p.bQ - p.bK));
    const uint lb1 = (pr1 == 0u) ? g1 : ((pr1 == 1u) ? (g1 - p.bQ) : (g1 - p.bQ - p.bK));
    const uint lb2 = (pr2 == 0u) ? g2 : ((pr2 == 1u) ? (g2 - p.bQ) : (g2 - p.bQ - p.bK));

    const bool single_su = (!en1 && !en2) || (p.same_su != 0u);
    const uint batch_kb  = single_su ? min(nsg, 16u) : min(nsg, 5u);
    const uint su_stride = single_su ? 1u : 3u;
    device const uint8_t *su_single = (pr0 == 0u) ? su_q : ((pr0 == 1u) ? su_k : su_v);
    const bool need_q = (!single_su) && ((en0 && pr0 == 0u) || (en1 && pr1 == 0u) || (en2 && pr2 == 0u));
    const bool need_k = (!single_su) && ((en0 && pr0 == 1u) || (en1 && pr1 == 1u) || (en2 && pr2 == 1u));
    const bool need_v = (!single_su) && ((en0 && pr0 == 2u) || (en1 && pr1 == 2u) || (en2 && pr2 == 2u));

    /* Compile-time FC folding when homogeneous (host dispatches FC=0/255 for mixed Q/K/V) */
    #define EXL3_QKV_SETUP(S, EN, PR, LB) \
        const uint b2_##S = (FC_BITS2 != 0u) ? FC_BITS2 : ((PR) == 0u ? p.bits2_q : ((PR) == 1u ? p.bits2_k : p.bits2_v)); \
        const uint vr_##S = (FC_VARIANT != 255u) ? FC_VARIANT : ((PR) == 0u ? p.var_q : ((PR) == 1u ? p.var_k : p.var_v)); \
        const uint tn_##S = ((PR) == 0u ? p.bQ : ((PR) == 1u ? p.bK : p.bV)) * 8u; \
        const uint n_bytes_##S = b2_##S * 16u; \
        const ulong tks_##S = (p.layout_k_major != 0u) ? (ulong(tn_##S) * n_bytes_##S) : ulong(n_bytes_##S); \
        const ulong tns_##S = (p.layout_k_major != 0u) ? ulong(n_bytes_##S) : (ulong(p.tk) * n_bytes_##S); \
        device const uint8_t *wb_##S = ((PR) == 0u ? wq : ((PR) == 1u ? wk : wv)); \
        device const uint8_t *tp_##S = wb_##S + ulong((EN) ? ((LB) * 8u + sg_n) : 0u) * tns_##S; \
        const bool al4_##S = ((uintptr_t(wb_##S) & 3UL) == 0UL); \
        const uint su_slot_##S = single_su ? 0u : (PR); \
        EXL3_HOIST_WIN_P(s##S, lane, b2_##S)

    EXL3_QKV_SETUP(0, en0, pr0, lb0);
    EXL3_QKV_SETUP(1, en1, pr1, lb1);
    EXL3_QKV_SETUP(2, en2, pr2, lb2);
    #undef EXL3_QKV_SETUP

    device const float *xr = x + ulong(m) * p.K;
    float a0_0 = 0.0f, a1_0 = 0.0f;
    float a0_1 = 0.0f, a1_1 = 0.0f;
    float a0_2 = 0.0f, a1_2 = 0.0f;

    const uint n_kb = p.tk >> 3u;
    for (uint kb0 = 0u; kb0 < n_kb; kb0 += batch_kb) {
        if (sg < batch_kb && (kb0 + sg) < n_kb) {
            const uint kbase = (kb0 + sg) * 128u + off4;
            float4 xv = float4(0.0f);
            if (kbase + 3u < p.K) {
                xv = *(device const float4 *)(xr + kbase);
            } else {
                if (kbase + 0u < p.K) xv.x = xr[kbase + 0u];
                if (kbase + 1u < p.K) xv.y = xr[kbase + 1u];
                if (kbase + 2u < p.K) xv.z = xr[kbase + 2u];
            }
            const float4 xvs = xv * kInvSqrt128;
            if (single_su) {
                float4 hs = exl3_fwht128_f4(xvs * exl3_load_side4_typed(su_single, kbase, p.su_dtype, p.K), lane);
                s_xh2[sg][p_w0 ^ sw_w] = hs.xy;
                s_xh2[sg][p_w1 ^ sw_w] = hs.zw;
            } else {
                const uint sb = sg * 3u;
                if (need_q) {
                    float4 hq = exl3_fwht128_f4(xvs * exl3_load_side4_typed(su_q, kbase, p.su_dtype, p.K), lane);
                    s_xh2[sb + 0u][p_w0 ^ sw_w] = hq.xy;
                    s_xh2[sb + 0u][p_w1 ^ sw_w] = hq.zw;
                }
                if (need_k) {
                    float4 hk = exl3_fwht128_f4(xvs * exl3_load_side4_typed(su_k, kbase, p.su_dtype, p.K), lane);
                    s_xh2[sb + 1u][p_w0 ^ sw_w] = hk.xy;
                    s_xh2[sb + 1u][p_w1 ^ sw_w] = hk.zw;
                }
                if (need_v) {
                    float4 hv = exl3_fwht128_f4(xvs * exl3_load_side4_typed(su_v, kbase, p.su_dtype, p.K), lane);
                    s_xh2[sb + 2u][p_w0 ^ sw_w] = hv.xy;
                    s_xh2[sb + 2u][p_w1 ^ sw_w] = hv.zw;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rem_t = min(batch_kb, n_kb - kb0) * 8u;
        const uint t0 = kb0 * 8u;
        for (uint t_loc = sg_k; t_loc < rem_t; t_loc += k_slices) {
            const uint bi = t_loc >> 3u;
            const uint tk_loc = t_loc & 7u;
            const uint t = t0 + t_loc;
            const uint sb = bi * su_stride;
            const uint pa = tk_loc * 8u + l3;
            const uint sw = (tk_loc >> 1u) & 1u;
            const uint ia = pa ^ sw, ib = (pa + 4u) ^ sw;
            #define EXL3_QKV_DOT(S, EN, A0, A1) do { \
                if (EN) { \
                    float2 xa = s_xh2[sb + su_slot_##S][ia]; \
                    float2 xb = s_xh2[sb + su_slot_##S][ib]; \
                    Exl3W8 qw = exl3_decode_8w_f32(tp_##S + ulong(t) * tks_##S, al4_##S, b2_##S, vr_##S, lane, prev_lane, \
                                                   s##S##_w0, s##S##_w1, s##S##_w2, s##S##_w3, s##S##_b0, \
                                                   s##S##_d0, s##S##_d1, s##S##_d2, s##S##_d3, s##S##_d4, s##S##_d5, s##S##_d6, s##S##_d7); \
                    (A0) = fma(qw.v0, xa.x, fma(qw.v1, xa.y, fma(qw.v2, xb.x, fma(qw.v3, xb.y, (A0))))); \
                    (A1) = fma(qw.v4, xa.x, fma(qw.v5, xa.y, fma(qw.v6, xb.x, fma(qw.v7, xb.y, (A1))))); \
                } \
            } while (0)
            EXL3_QKV_DOT(0, en0, a0_0, a1_0);
            if (en1) EXL3_QKV_DOT(1, true, a0_1, a1_1);
            if (en2) EXL3_QKV_DOT(2, true, a0_2, a1_2);
            #undef EXL3_QKV_DOT
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *s_red = (threadgroup float *)s_xh2; /* up to 4 * 3 * 128 = 1,536 floats <= 2,048 */
    const uint i0 = sg_n * 16u + tc0;
    const uint i1 = i0 + 8u;
    const uint sw0 = i0 ^ (i0 >> 5u), sw1 = i1 ^ (i1 >> 5u);
    #define EXL3_QKV_RED(S, EN, A0, A1) do { \
        (A0) += simd_shuffle_xor((A0), 1); (A0) += simd_shuffle_xor((A0), 2); \
        (A1) += simd_shuffle_xor((A1), 1); (A1) += simd_shuffle_xor((A1), 2); \
        if ((EN) && (lane & 3u) == 0u) { \
            s_red[(sg_k * 3u + (S)) * 128u + sw0] = (A0); \
            s_red[(sg_k * 3u + (S)) * 128u + sw1] = (A1); \
        } \
    } while (0)
    EXL3_QKV_RED(0u, en0, a0_0, a1_0);
    if (en1) EXL3_QKV_RED(1u, true, a0_1, a1_1);
    if (en2) EXL3_QKV_RED(2u, true, a0_2, a1_2);
    #undef EXL3_QKV_RED
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_k == 0u && sg_n < 3u) {
        const bool my_en = (sg_n == 0u) ? en0 : ((sg_n == 1u) ? en1 : en2);
        if (!my_en) return;
        const uint my_pr = (sg_n == 0u) ? pr0 : ((sg_n == 1u) ? pr1 : pr2);
        const uint my_lb = (sg_n == 0u) ? lb0 : ((sg_n == 1u) ? lb1 : lb2);
        const uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        const uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        threadgroup const float *sr0 = s_red + sg_n * 128u;
        float4 y4 = float4(sr0[s0], sr0[s1], sr0[s2], sr0[s3]);
        for (uint ks = 1u; ks < k_slices; ++ks) {
            threadgroup const float *srk = s_red + (ks * 3u + sg_n) * 128u;
            y4 += float4(srk[s0], srk[s1], srk[s2], srk[s3]);
        }
        const uint base = my_lb * 128u + off4;
        const uint N_out = (my_pr == 0u) ? p.Nq : ((my_pr == 1u) ? p.Nk : p.Nv);
        const uint N_pad = ((my_pr == 0u) ? p.bQ : ((my_pr == 1u) ? p.bK : p.bV)) * 128u;
        device const uint8_t *sv_p = (my_pr == 0u) ? sv_q : ((my_pr == 1u) ? sv_k : sv_v);
        device const float *bi_p = (my_pr == 0u) ? bias_q : ((my_pr == 1u) ? bias_k : bias_v);
        const uint hb = (my_pr == 0u) ? p.has_bias_q : ((my_pr == 1u) ? p.has_bias_k : p.has_bias_v);
        device float *dst = ((my_pr == 0u) ? yq : ((my_pr == 1u) ? yk : yv)) + ulong(m) * N_out;
        float4 r4 = exl3_fwht128_f4(y4, lane) * (exl3_load_side4_typed(sv_p, base, p.sv_dtype, N_pad) * p.sv_scale);
        if (hb != 0u) {
            if (base + 0u < N_out) dst[base + 0u] = r4.x + bi_p[base + 0u];
            if (base + 1u < N_out) dst[base + 1u] = r4.y + bi_p[base + 1u];
            if (base + 2u < N_out) dst[base + 2u] = r4.z + bi_p[base + 2u];
            if (base + 3u < N_out) dst[base + 3u] = r4.w + bi_p[base + 3u];
        } else if (base + 3u < N_out) {
            *(device float4 *)(dst + base) = r4;
        } else {
            if (base + 0u < N_out) dst[base + 0u] = r4.x;
            if (base + 1u < N_out) dst[base + 1u] = r4.y;
            if (base + 2u < N_out) dst[base + 2u] = r4.z;
        }
    }
}

/* Wave 20A-2: Fused EXL3 MoE M=1 Decode Gate + Up + SwiGLU (+ optional swiglu_limit)
 *   - Supports BOTH contiguous 3D [E, ...] AND per-expert offset tables (384E checkpoints!)
 *   - Grid: (N_pad / 128, M * top_k, 1), TG: 256/512 threads, 2,048 B TG SRAM (GOLD, 0 BC, 0 alloca) */
struct Exl3MoeFguP {
    uint M;
    uint K;
    uint N;
    uint N_pad;
    uint E;
    uint top_k;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint act_kind;
    uint same_su;
    uint use_offset_table;
    uint has_per_expert_cb;
    uint su_dtype;
    uint sv_dtype;
    uint layout_k_major;
    uint use_tile_table;
    uint write_sorted;
    uint n_tiles;
    ulong trellis_stride_bytes;
    ulong su_stride_bytes;
    ulong sv_stride_bytes;
    float sv_scale;
    float swiglu_limit;
};
kernel void be_m_exl3_moe_fgu_gemv_m1(
    device const uint8_t *gate_base [[buffer(0)]],
    device const uint8_t *up_base [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const uint8_t *su_gate_base [[buffer(3)]],
    device const uint8_t *su_up_base [[buffer(4)]],
    device const uint8_t *sv_gate_base [[buffer(5)]],
    device const uint8_t *sv_up_base [[buffer(6)]],
    device const int *topk_ids [[buffer(7)]],
    device const ulong *expert_trellis_offs [[buffer(8)]],
    device const ulong *suh_offs [[buffer(9)]],
    device const ulong *svh_offs [[buffer(10)]],
    device const ulong *cb_offs [[buffer(11)]],
    device float *y_mid [[buffer(12)]],
    constant Exl3MoeFguP &p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    const uint blk128 = tgid.x, route = tgid.y;
    if (blk128 * 8u >= p.tn || route >= p.M * p.top_k) return;

    const int eid_i = topk_ids[route];
    const uint m = route / p.top_k;
    if (eid_i < 0 || uint(eid_i) >= p.E) {
        if (sg == 0u) {
            uint base = blk128 * 128u + lane * 4u;
            device float *dst = y_mid + ulong(route) * p.N;
            if (base + 0u < p.N) dst[base + 0u] = 0.0f;
            if (base + 1u < p.N) dst[base + 1u] = 0.0f;
            if (base + 2u < p.N) dst[base + 2u] = 0.0f;
            if (base + 3u < p.N) dst[base + 3u] = 0.0f;
        }
        return;
    }
    const uint eid = uint(eid_i);

    threadgroup float2 s_xh2[16][64]; /* 8,192 B <= 8 KiB GOLD: same_su=16 K-blks; distinct=8 gate + 8 up */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = min(4u, max(1u, nsg >> 3u));
    const uint batch_kb = (p.same_su != 0u) ? min(nsg, 16u) : min(nsg, 8u);
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint p_w0 = lane * 2u, p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;
    const uint l3 = lane & 3u;

    uint g_b2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    uint g_vr = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    uint u_b2 = g_b2, u_vr = g_vr;
    uint su_dt = p.su_dtype, sv_dt = p.sv_dtype;
    if (FC_BITS2 == 0u && p.has_per_expert_cb != 0u) {
        ulong mg = cb_offs[eid];
        ulong mu = cb_offs[p.E + eid];
        if ((mg & 0xFFul) != 0ul) g_b2 = uint(mg & 0xFFul);
        if ((mu & 0xFFul) != 0ul) u_b2 = uint(mu & 0xFFul);
    }
    if (FC_VARIANT == 255u && p.has_per_expert_cb != 0u) {
        ulong mg = cb_offs[eid];
        ulong mu = cb_offs[p.E + eid];
        if (((mg >> 8u) & 0xFFul) != 0xFFul) g_vr = uint((mg >> 8u) & 0xFFul);
        if (((mu >> 8u) & 0xFFul) != 0xFFul) u_vr = uint((mu >> 8u) & 0xFFul);
    }

    device const uint8_t *wg_e = gate_base + ((p.use_offset_table != 0u) ? expert_trellis_offs[eid] : (ulong(eid) * p.trellis_stride_bytes));
    device const uint8_t *wu_e = up_base   + ((p.use_offset_table != 0u) ? expert_trellis_offs[p.E + eid] : (ulong(eid) * p.trellis_stride_bytes));
    device const uint8_t *sug_e = su_gate_base + ((p.use_offset_table != 0u) ? suh_offs[eid] : (ulong(eid) * p.su_stride_bytes));
    device const uint8_t *suu_e = su_up_base   + ((p.use_offset_table != 0u) ? suh_offs[p.E + eid] : (ulong(eid) * p.su_stride_bytes));
    device const uint8_t *svg_e = sv_gate_base + ((p.use_offset_table != 0u) ? svh_offs[eid] : (ulong(eid) * p.sv_stride_bytes));
    device const uint8_t *svu_e = sv_up_base   + ((p.use_offset_table != 0u) ? svh_offs[p.E + eid] : (ulong(eid) * p.sv_stride_bytes));

    const uint tile_n = blk128 * 8u + sg_n;
    const bool tn_ok = (tile_n < p.tn);
    const uint gn_bytes = g_b2 * 16u, un_bytes = u_b2 * 16u;
    const ulong g_tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * gn_bytes) : ulong(gn_bytes);
    const ulong g_tns = (p.layout_k_major != 0u) ? ulong(gn_bytes) : (ulong(p.tk) * gn_bytes);
    const ulong u_tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * un_bytes) : ulong(un_bytes);
    const ulong u_tns = (p.layout_k_major != 0u) ? ulong(un_bytes) : (ulong(p.tk) * un_bytes);
    device const uint8_t *gp = wg_e + ulong(tn_ok ? tile_n : 0u) * g_tns;
    device const uint8_t *up = wu_e + ulong(tn_ok ? tile_n : 0u) * u_tns;
    const bool g_al4 = ((uintptr_t(wg_e) & 3UL) == 0UL);
    const bool u_al4 = ((uintptr_t(wu_e) & 3UL) == 0UL);

    EXL3_HOIST_WIN_P(g, lane, g_b2);
    EXL3_HOIST_WIN_P(u, lane, u_b2);

    device const float *xr = x + ulong(m) * p.K;
    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    const uint n_kb = p.tk >> 3u;
    const uint u_bank = (p.same_su != 0u) ? 0u : 8u;

    for (uint kb0 = 0u; kb0 < n_kb; kb0 += batch_kb) {
        if (sg < batch_kb && (kb0 + sg) < n_kb) {
            const uint kbase = (kb0 + sg) * 128u + off4;
            float4 xv = float4(0.0f);
            if (kbase + 3u < p.K) xv = *(device const float4 *)(xr + kbase);
            else {
                if (kbase + 0u < p.K) xv.x = xr[kbase + 0u];
                if (kbase + 1u < p.K) xv.y = xr[kbase + 1u];
                if (kbase + 2u < p.K) xv.z = xr[kbase + 2u];
            }
            const float4 xvs = xv * kInvSqrt128;
            float4 hg = exl3_fwht128_f4(xvs * exl3_load_side4_typed(sug_e, kbase, su_dt, p.K), lane);
            s_xh2[sg][p_w0 ^ sw_w] = hg.xy;
            s_xh2[sg][p_w1 ^ sw_w] = hg.zw;
            if (p.same_su == 0u) {
                float4 hu = exl3_fwht128_f4(xvs * exl3_load_side4_typed(suu_e, kbase, su_dt, p.K), lane);
                s_xh2[8u + sg][p_w0 ^ sw_w] = hu.xy;
                s_xh2[8u + sg][p_w1 ^ sw_w] = hu.zw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tn_ok) {
            const uint rem_t = min(batch_kb, n_kb - kb0) * 8u;
            const uint t0 = kb0 * 8u;
            for (uint t_loc = sg_k; t_loc < rem_t; t_loc += k_slices) {
                const uint bi = t_loc >> 3u;
                const uint tk_loc = t_loc & 7u;
                const uint t = t0 + t_loc;
                const uint pa = tk_loc * 8u + l3;
                const uint sw = (tk_loc >> 1u) & 1u;
                const uint ia = pa ^ sw, ib = (pa + 4u) ^ sw;
                float2 xga = s_xh2[bi][ia], xgb = s_xh2[bi][ib];
                float2 xua = s_xh2[u_bank + bi][ia], xub = s_xh2[u_bank + bi][ib];
                Exl3W8 gq = exl3_decode_8w_f32(gp + ulong(t) * g_tks, g_al4, g_b2, g_vr, lane, prev_lane,
                                               g_w0, g_w1, g_w2, g_w3, g_b0, g_d0, g_d1, g_d2, g_d3, g_d4, g_d5, g_d6, g_d7);
                ga0 = fma(gq.v0, xga.x, fma(gq.v1, xga.y, fma(gq.v2, xgb.x, fma(gq.v3, xgb.y, ga0))));
                ga1 = fma(gq.v4, xga.x, fma(gq.v5, xga.y, fma(gq.v6, xgb.x, fma(gq.v7, xgb.y, ga1))));
                Exl3W8 uq = exl3_decode_8w_f32(up + ulong(t) * u_tks, u_al4, u_b2, u_vr, lane, prev_lane,
                                               u_w0, u_w1, u_w2, u_w3, u_b0, u_d0, u_d1, u_d2, u_d3, u_d4, u_d5, u_d6, u_d7);
                ua0 = fma(uq.v0, xua.x, fma(uq.v1, xua.y, fma(uq.v2, xub.x, fma(uq.v3, xub.y, ua0))));
                ua1 = fma(uq.v4, xua.x, fma(uq.v5, xua.y, fma(uq.v6, xub.x, fma(uq.v7, xub.y, ua1))));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ga0 += simd_shuffle_xor(ga0, 1); ga0 += simd_shuffle_xor(ga0, 2);
    ga1 += simd_shuffle_xor(ga1, 1); ga1 += simd_shuffle_xor(ga1, 2);
    ua0 += simd_shuffle_xor(ua0, 1); ua0 += simd_shuffle_xor(ua0, 2);
    ua1 += simd_shuffle_xor(ua1, 1); ua1 += simd_shuffle_xor(ua1, 2);

    threadgroup float *s_red = (threadgroup float *)s_xh2;
    if ((lane & 3u) == 0u) {
        uint i0 = sg_n * 16u + tc0, i1 = i0 + 8u;
        uint s0 = i0 ^ (i0 >> 5u), s1 = i1 ^ (i1 >> 5u);
        s_red[sg_k * 256u + s0] = tn_ok ? ga0 : 0.0f;
        s_red[sg_k * 256u + s1] = tn_ok ? ga1 : 0.0f;
        s_red[sg_k * 256u + 128u + s0] = tn_ok ? ua0 : 0.0f;
        s_red[sg_k * 256u + 128u + s1] = tn_ok ? ua1 : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        float4 yg = float4(s_red[s0], s_red[s1], s_red[s2], s_red[s3]);
        float4 yu = float4(s_red[128u + s0], s_red[128u + s1], s_red[128u + s2], s_red[128u + s3]);
        for (uint ks = 1u; ks < k_slices; ++ks) {
            threadgroup const float *sr = s_red + ks * 256u;
            yg += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
            yu += float4(sr[128u + s0], sr[128u + s1], sr[128u + s2], sr[128u + s3]);
        }
        uint base = blk128 * 128u + off4;
        float4 g4 = exl3_fwht128_f4(yg, lane) * (exl3_load_side4_typed(svg_e, base, sv_dt, p.N_pad) * p.sv_scale);
        float4 u4 = exl3_fwht128_f4(yu, lane) * (exl3_load_side4_typed(svu_e, base, sv_dt, p.N_pad) * p.sv_scale);
        float4 r4(exl3_act_mul_lim(g4.x, u4.x, p.act_kind, p.swiglu_limit),
                  exl3_act_mul_lim(g4.y, u4.y, p.act_kind, p.swiglu_limit),
                  exl3_act_mul_lim(g4.z, u4.z, p.act_kind, p.swiglu_limit),
                  exl3_act_mul_lim(g4.w, u4.w, p.act_kind, p.swiglu_limit));
        device float *dst = y_mid + ulong(route) * p.N;
        if (base + 3u < p.N) *(device float4 *)(dst + base) = r4;
        else {
            if (base + 0u < p.N) dst[base + 0u] = r4.x;
            if (base + 1u < p.N) dst[base + 1u] = r4.y;
            if (base + 2u < p.N) dst[base + 2u] = r4.z;
        }
    }
}

/* Wave 20A-3: Fused EXL3 MoE M=2..8 SpecDec/Batching Gate + Up + SwiGLU (+ swiglu_limit)
 *   - Consumes expert-grouped tile_table (uint4{eid, row_start, row_cnt<=8, 0}) OR direct topk_ids!
 *   - Unpacks w1 & w3 trellis ONCE across up to 8 tokens sharing expert eid!
 *   - Grid: (N_pad / 128, n_tiles, 1), TG: 256 threads (8 SGs), 8,192 B TG SRAM (GOLD, 0 BC, 0 alloca) */
kernel void be_m_exl3_moe_fgu_gemv_m8(
    device const uint8_t *gate_base [[buffer(0)]],
    device const uint8_t *up_base [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const uint8_t *su_gate_base [[buffer(3)]],
    device const uint8_t *su_up_base [[buffer(4)]],
    device const uint8_t *sv_gate_base [[buffer(5)]],
    device const uint8_t *sv_up_base [[buffer(6)]],
    device const int *topk_ids [[buffer(7)]],
    device const uint4 *tile_table [[buffer(8)]],
    device const uint *sorted_tok_ids [[buffer(9)]],
    device const ulong *expert_trellis_offs [[buffer(10)]],
    device const ulong *suh_offs [[buffer(11)]],
    device const ulong *svh_offs [[buffer(12)]],
    device const ulong *cb_offs [[buffer(13)]],
    device float *y_mid [[buffer(14)]],
    constant Exl3MoeFguP &p [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint blk128 = tgid.x, tile_idx = tgid.y;
    if (blk128 * 8u >= p.tn || tile_idx >= p.n_tiles) return;

    uint eid = 0u, row_start = 0u, mc = 1u;
    if (p.use_tile_table != 0u) {
        uint4 ti = tile_table[tile_idx];
        eid = ti.x; row_start = ti.y; mc = min(8u, ti.z);
        if (mc == 0u || eid >= p.E) return;
    } else {
        int ei = topk_ids[tile_idx];
        if (ei < 0 || uint(ei) >= p.E) return;
        eid = uint(ei); row_start = tile_idx; mc = 1u;
    }

    threadgroup float2 s_xh2[2][8][64]; /* EXACT 8,192 B <= 8 KiB GOLD! [0]=gate, [1]=up */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint p_w0 = lane * 2u, p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;
    const uint l3 = lane & 3u;

    uint g_b2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    uint g_vr = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    uint u_b2 = g_b2, u_vr = g_vr;
    if (FC_BITS2 == 0u && p.has_per_expert_cb != 0u) {
        ulong mg = cb_offs[eid];
        ulong mu = cb_offs[p.E + eid];
        if ((mg & 0xFFul) != 0ul) g_b2 = uint(mg & 0xFFul);
        if ((mu & 0xFFul) != 0ul) u_b2 = uint(mu & 0xFFul);
    }
    if (FC_VARIANT == 255u && p.has_per_expert_cb != 0u) {
        ulong mg = cb_offs[eid];
        ulong mu = cb_offs[p.E + eid];
        if (((mg >> 8u) & 0xFFul) != 0xFFul) g_vr = uint((mg >> 8u) & 0xFFul);
        if (((mu >> 8u) & 0xFFul) != 0xFFul) u_vr = uint((mu >> 8u) & 0xFFul);
    }

    device const uint8_t *wg_e  = gate_base    + ((p.use_offset_table != 0u) ? expert_trellis_offs[eid] : (ulong(eid) * p.trellis_stride_bytes));
    device const uint8_t *wu_e  = up_base      + ((p.use_offset_table != 0u) ? expert_trellis_offs[p.E + eid] : (ulong(eid) * p.trellis_stride_bytes));
    device const uint8_t *sug_e = su_gate_base + ((p.use_offset_table != 0u) ? suh_offs[eid] : (ulong(eid) * p.su_stride_bytes));
    device const uint8_t *suu_e = su_up_base   + ((p.use_offset_table != 0u) ? suh_offs[p.E + eid] : (ulong(eid) * p.su_stride_bytes));
    device const uint8_t *svg_e = sv_gate_base + ((p.use_offset_table != 0u) ? svh_offs[eid] : (ulong(eid) * p.sv_stride_bytes));
    device const uint8_t *svu_e = sv_up_base   + ((p.use_offset_table != 0u) ? svh_offs[p.E + eid] : (ulong(eid) * p.sv_stride_bytes));

    const uint tile_n = blk128 * 8u + sg;
    const bool tn_ok = (tile_n < p.tn);
    const uint gn_bytes = g_b2 * 16u, un_bytes = u_b2 * 16u;
    const ulong g_tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * gn_bytes) : ulong(gn_bytes);
    const ulong g_tns = (p.layout_k_major != 0u) ? ulong(gn_bytes) : (ulong(p.tk) * gn_bytes);
    const ulong u_tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * un_bytes) : ulong(un_bytes);
    const ulong u_tns = (p.layout_k_major != 0u) ? ulong(un_bytes) : (ulong(p.tk) * un_bytes);
    device const uint8_t *gp = wg_e + ulong(tn_ok ? tile_n : 0u) * g_tns;
    device const uint8_t *up = wu_e + ulong(tn_ok ? tile_n : 0u) * u_tns;
    const bool g_al4 = ((uintptr_t(wg_e) & 3UL) == 0UL);
    const bool u_al4 = ((uintptr_t(wu_e) & 3UL) == 0UL);

    EXL3_HOIST_WIN_P(g, lane, g_b2);
    EXL3_HOIST_WIN_P(u, lane, u_b2);

    const uint my_route = (sg < mc) ? ((p.use_tile_table != 0u) ? sorted_tok_ids[row_start + sg] : (row_start + sg)) : 0u;
    const uint my_tok   = my_route / p.top_k;
    const uint u_bank   = (p.same_su != 0u) ? 0u : 1u;

    float g0_0=0,g0_1=0,g0_2=0,g0_3=0,g0_4=0,g0_5=0,g0_6=0,g0_7=0;
    float g1_0=0,g1_1=0,g1_2=0,g1_3=0,g1_4=0,g1_5=0,g1_6=0,g1_7=0;
    float u0_0=0,u0_1=0,u0_2=0,u0_3=0,u0_4=0,u0_5=0,u0_6=0,u0_7=0;
    float u1_0=0,u1_1=0,u1_2=0,u1_3=0,u1_4=0,u1_5=0,u1_6=0,u1_7=0;

    const uint n_kb = p.tk >> 3u;
    for (uint kb = 0u; kb < n_kb; ++kb) {
        if (sg < mc) {
            device const float *xr = x + ulong(my_tok) * p.K;
            const uint kbase = kb * 128u + off4;
            float4 xv = float4(0.0f);
            if (kbase + 3u < p.K) xv = *(device const float4 *)(xr + kbase);
            else {
                if (kbase + 0u < p.K) xv.x = xr[kbase + 0u];
                if (kbase + 1u < p.K) xv.y = xr[kbase + 1u];
                if (kbase + 2u < p.K) xv.z = xr[kbase + 2u];
            }
            const float4 xvs = xv * kInvSqrt128;
            float4 hg = exl3_fwht128_f4(xvs * exl3_load_side4_typed(sug_e, kbase, p.su_dtype, p.K), lane);
            s_xh2[0][sg][p_w0 ^ sw_w] = hg.xy;
            s_xh2[0][sg][p_w1 ^ sw_w] = hg.zw;
            if (p.same_su == 0u) {
                float4 hu = exl3_fwht128_f4(xvs * exl3_load_side4_typed(suu_e, kbase, p.su_dtype, p.K), lane);
                s_xh2[1][sg][p_w0 ^ sw_w] = hu.xy;
                s_xh2[1][sg][p_w1 ^ sw_w] = hu.zw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tn_ok) {
            const uint t_base = kb * 8u;
            for (uint tk_loc = 0u; tk_loc < 8u; ++tk_loc) {
                const uint t = t_base + tk_loc;
                const uint pa = tk_loc * 8u + l3;
                const uint sw = (tk_loc >> 1u) & 1u;
                const uint ia = pa ^ sw, ib = (pa + 4u) ^ sw;
                Exl3W8 qw = exl3_decode_8w_f32(gp + ulong(t) * g_tks, g_al4, g_b2, g_vr, lane, prev_lane,
                                               g_w0, g_w1, g_w2, g_w3, g_b0, g_d0, g_d1, g_d2, g_d3, g_d4, g_d5, g_d6, g_d7);
                #define EXL3_MFGU_MAC(BANK, R, A0, A1) do { \
                    float2 xa = s_xh2[(BANK)][(R)][ia], xb = s_xh2[(BANK)][(R)][ib]; \
                    (A0) = fma(qw.v0, xa.x, fma(qw.v1, xa.y, fma(qw.v2, xb.x, fma(qw.v3, xb.y, (A0))))); \
                    (A1) = fma(qw.v4, xa.x, fma(qw.v5, xa.y, fma(qw.v6, xb.x, fma(qw.v7, xb.y, (A1))))); \
                } while (0)
                if (0u < mc) EXL3_MFGU_MAC(0u, 0u, g0_0, g1_0);
                if (1u < mc) EXL3_MFGU_MAC(0u, 1u, g0_1, g1_1);
                if (2u < mc) EXL3_MFGU_MAC(0u, 2u, g0_2, g1_2);
                if (3u < mc) EXL3_MFGU_MAC(0u, 3u, g0_3, g1_3);
                if (4u < mc) EXL3_MFGU_MAC(0u, 4u, g0_4, g1_4);
                if (5u < mc) EXL3_MFGU_MAC(0u, 5u, g0_5, g1_5);
                if (6u < mc) EXL3_MFGU_MAC(0u, 6u, g0_6, g1_6);
                if (7u < mc) EXL3_MFGU_MAC(0u, 7u, g0_7, g1_7);

                qw = exl3_decode_8w_f32(up + ulong(t) * u_tks, u_al4, u_b2, u_vr, lane, prev_lane,
                                        u_w0, u_w1, u_w2, u_w3, u_b0, u_d0, u_d1, u_d2, u_d3, u_d4, u_d5, u_d6, u_d7);
                if (0u < mc) EXL3_MFGU_MAC(u_bank, 0u, u0_0, u1_0);
                if (1u < mc) EXL3_MFGU_MAC(u_bank, 1u, u0_1, u1_1);
                if (2u < mc) EXL3_MFGU_MAC(u_bank, 2u, u0_2, u1_2);
                if (3u < mc) EXL3_MFGU_MAC(u_bank, 3u, u0_3, u1_3);
                if (4u < mc) EXL3_MFGU_MAC(u_bank, 4u, u0_4, u1_4);
                if (5u < mc) EXL3_MFGU_MAC(u_bank, 5u, u0_5, u1_5);
                if (6u < mc) EXL3_MFGU_MAC(u_bank, 6u, u0_6, u1_6);
                if (7u < mc) EXL3_MFGU_MAC(u_bank, 7u, u0_7, u1_7);
                #undef EXL3_MFGU_MAC
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *s_red = (threadgroup float *)s_xh2; /* [0..1023]=gate(8x128), [1024..2047]=up(8x128) */
    const uint i0 = sg * 16u + tc0, i1 = i0 + 8u;
    const uint sw0 = i0 ^ (i0 >> 5u), sw1 = i1 ^ (i1 >> 5u);
    #define EXL3_MFGU_ST(R, G0, G1, U0, U1) do { \
        (G0) += simd_shuffle_xor((G0), 1); (G0) += simd_shuffle_xor((G0), 2); \
        (G1) += simd_shuffle_xor((G1), 1); (G1) += simd_shuffle_xor((G1), 2); \
        (U0) += simd_shuffle_xor((U0), 1); (U0) += simd_shuffle_xor((U0), 2); \
        (U1) += simd_shuffle_xor((U1), 1); (U1) += simd_shuffle_xor((U1), 2); \
        if ((R) < mc && (lane & 3u) == 0u) { \
            s_red[(R) * 128u + sw0] = tn_ok ? (G0) : 0.0f; \
            s_red[(R) * 128u + sw1] = tn_ok ? (G1) : 0.0f; \
            s_red[1024u + (R) * 128u + sw0] = tn_ok ? (U0) : 0.0f; \
            s_red[1024u + (R) * 128u + sw1] = tn_ok ? (U1) : 0.0f; \
        } \
    } while (0)
    EXL3_MFGU_ST(0u, g0_0, g1_0, u0_0, u1_0); EXL3_MFGU_ST(1u, g0_1, g1_1, u0_1, u1_1);
    EXL3_MFGU_ST(2u, g0_2, g1_2, u0_2, u1_2); EXL3_MFGU_ST(3u, g0_3, g1_3, u0_3, u1_3);
    EXL3_MFGU_ST(4u, g0_4, g1_4, u0_4, u1_4); EXL3_MFGU_ST(5u, g0_5, g1_5, u0_5, u1_5);
    EXL3_MFGU_ST(6u, g0_6, g1_6, u0_6, u1_6); EXL3_MFGU_ST(7u, g0_7, g1_7, u0_7, u1_7);
    #undef EXL3_MFGU_ST
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < mc) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        threadgroup const float *rg = s_red + sg * 128u;
        threadgroup const float *ru = s_red + 1024u + sg * 128u;
        float4 yg(rg[s0], rg[s1], rg[s2], rg[s3]);
        float4 yu(ru[s0], ru[s1], ru[s2], ru[s3]);
        uint base = blk128 * 128u + off4;
        float4 g4 = exl3_fwht128_f4(yg, lane) * (exl3_load_side4_typed(svg_e, base, p.sv_dtype, p.N_pad) * p.sv_scale);
        float4 u4 = exl3_fwht128_f4(yu, lane) * (exl3_load_side4_typed(svu_e, base, p.sv_dtype, p.N_pad) * p.sv_scale);
        float4 r4(exl3_act_mul_lim(g4.x, u4.x, p.act_kind, p.swiglu_limit),
                  exl3_act_mul_lim(g4.y, u4.y, p.act_kind, p.swiglu_limit),
                  exl3_act_mul_lim(g4.z, u4.z, p.act_kind, p.swiglu_limit),
                  exl3_act_mul_lim(g4.w, u4.w, p.act_kind, p.swiglu_limit));
        const uint out_slot = (p.write_sorted != 0u) ? (row_start + sg) : my_route;
        device float *dst = y_mid + ulong(out_slot) * p.N;
        if (base + 3u < p.N) *(device float4 *)(dst + base) = r4;
        else {
            if (base + 0u < p.N) dst[base + 0u] = r4.x;
            if (base + 1u < p.N) dst[base + 1u] = r4.y;
            if (base + 2u < p.N) dst[base + 2u] = r4.z;
        }
    }
}

/* Wave 20A-4: Fused EXL3 MoE M=1 Down + Router-Weighted Reduction in ONE Launch!
 *   - Grid: (N_pad / 128, M, 1), TG: 256/512/1024 threads, 2,048 B TG SRAM (GOLD, 0 BC, 0 alloca)
 *   - Zero intermediate [top_k, hidden_size] DRAM write/read, zero atomics, deterministic order! */
struct Exl3MoeDownP {
    uint M;
    uint K;
    uint N;
    uint N_pad;
    uint E;
    uint top_k;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint use_offset_table;
    uint has_per_expert_cb;
    uint su_dtype;
    uint sv_dtype;
    uint layout_k_major;
    uint accumulate;
    ulong trellis_stride_bytes;
    ulong su_stride_bytes;
    ulong sv_stride_bytes;
    float sv_scale;
    float routed_scale;
};
kernel void be_m_exl3_moe_down_reduce_m1(
    device const uint8_t *down_base [[buffer(0)]],
    device const float *x_mid [[buffer(1)]],
    device const uint8_t *su_base [[buffer(2)]],
    device const uint8_t *sv_base [[buffer(3)]],
    device const int *topk_ids [[buffer(4)]],
    device const float *topk_weights [[buffer(5)]],
    device const ulong *expert_trellis_offs [[buffer(6)]],
    device const ulong *suh_offs [[buffer(7)]],
    device const ulong *svh_offs [[buffer(8)]],
    device const ulong *cb_offs [[buffer(9)]],
    device float *y [[buffer(10)]],
    constant Exl3MoeDownP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    const uint blk128 = tgid.x, m = tgid.y;
    if (blk128 * 8u >= p.tn || m >= p.M) return;

    threadgroup float2 s_xh2[8][64]; /* 4,096 B: partitioned across n_eg parallel expert groups */
    threadgroup float s_red[4 * 128]; /* 2,048 B -> Total = 6,144 B <= 8 KiB GOLD (0 BC, 0 race!) */
    const float kInvSqrt128 = 0.08838834764831844f;
    const uint sg_n = sg & 7u;
    const uint eg   = sg >> 3u;
    const uint n_eg = min(4u, max(1u, nsg >> 3u));
    const uint batch_kb = 8u / n_eg; /* 8 (256t/1eg), 4 (512t/2eg), 2 (1024t/4eg) */
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint p_w0 = lane * 2u, p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;
    const uint l3 = lane & 3u;
    const uint tile_n = blk128 * 8u + sg_n;
    const bool tn_ok = (tile_n < p.tn);
    const uint n_kb = p.tk >> 3u;

    float4 acc_out = float4(0.0f);

    for (uint ki0 = 0u; ki0 < p.top_k; ki0 += n_eg) {
        const uint ki = ki0 + eg;
        const uint slot = m * p.top_k + min(ki, p.top_k - 1u);
        const int eid_i = (ki < p.top_k) ? topk_ids[slot] : -1;
        const bool e_ok = (ki < p.top_k) && (eid_i >= 0) && (uint(eid_i) < p.E);
        const uint eid = e_ok ? uint(eid_i) : 0u;

        uint b2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
        uint vr = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
        if (FC_BITS2 == 0u && p.has_per_expert_cb != 0u && e_ok) {
            ulong me = cb_offs[eid];
            if ((me & 0xFFul) != 0ul) b2 = uint(me & 0xFFul);
        }
        if (FC_VARIANT == 255u && p.has_per_expert_cb != 0u && e_ok) {
            ulong me = cb_offs[eid];
            if (((me >> 8u) & 0xFFul) != 0xFFul) vr = uint((me >> 8u) & 0xFFul);
        }

        device const uint8_t *w_e  = down_base + ((p.use_offset_table != 0u) ? expert_trellis_offs[eid] : (ulong(eid) * p.trellis_stride_bytes));
        device const uint8_t *su_e = su_base   + ((p.use_offset_table != 0u) ? suh_offs[eid] : (ulong(eid) * p.su_stride_bytes));

        const uint n_bytes = b2 * 16u;
        const ulong tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * n_bytes) : ulong(n_bytes);
        const ulong tns = (p.layout_k_major != 0u) ? ulong(n_bytes) : (ulong(p.tk) * n_bytes);
        device const uint8_t *tp = w_e + ulong(tn_ok ? tile_n : 0u) * tns;
        const bool al4 = ((uintptr_t(w_e) & 3UL) == 0UL);

        EXL3_HOIST_WIN_P(d, lane, b2);

        device const float *xr = x_mid + ulong(slot) * p.K;
        const uint eg_base = eg * batch_kb;
        float a0 = 0.0f, a1 = 0.0f;

        for (uint kb0 = 0u; kb0 < n_kb; kb0 += batch_kb) {
            if (e_ok && sg_n < batch_kb && (kb0 + sg_n) < n_kb) {
                const uint kbase = (kb0 + sg_n) * 128u + off4;
                float4 xv = float4(0.0f);
                if (kbase + 3u < p.K) xv = *(device const float4 *)(xr + kbase);
                else {
                    if (kbase + 0u < p.K) xv.x = xr[kbase + 0u];
                    if (kbase + 1u < p.K) xv.y = xr[kbase + 1u];
                    if (kbase + 2u < p.K) xv.z = xr[kbase + 2u];
                }
                float4 hv = exl3_fwht128_f4((xv * kInvSqrt128) * exl3_load_side4_typed(su_e, kbase, p.su_dtype, p.K), lane);
                s_xh2[eg_base + sg_n][p_w0 ^ sw_w] = hv.xy;
                s_xh2[eg_base + sg_n][p_w1 ^ sw_w] = hv.zw;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (e_ok && tn_ok) {
                const uint rem_kb = min(batch_kb, n_kb - kb0);
                for (uint bi = 0u; bi < rem_kb; ++bi) {
                    const uint t_base = (kb0 + bi) * 8u;
                    const uint srow = eg_base + bi;
                    for (uint tk_loc = 0u; tk_loc < 8u; ++tk_loc) {
                        const uint t = t_base + tk_loc;
                        const uint pa = tk_loc * 8u + l3;
                        const uint sw = (tk_loc >> 1u) & 1u;
                        float2 xa = s_xh2[srow][pa ^ sw];
                        float2 xb = s_xh2[srow][(pa + 4u) ^ sw];
                        Exl3W8 qw = exl3_decode_8w_f32(tp + ulong(t) * tks, al4, b2, vr, lane, prev_lane,
                                                       d_w0, d_w1, d_w2, d_w3, d_b0, d_d0, d_d1, d_d2, d_d3, d_d4, d_d5, d_d6, d_d7);
                        a0 = fma(qw.v0, xa.x, fma(qw.v1, xa.y, fma(qw.v2, xb.x, fma(qw.v3, xb.y, a0))));
                        a1 = fma(qw.v4, xa.x, fma(qw.v5, xa.y, fma(qw.v6, xb.x, fma(qw.v7, xb.y, a1))));
                    }
                }
            }
            if (kb0 + batch_kb < n_kb) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
        a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);

        if ((lane & 3u) == 0u) {
            uint i0 = sg_n * 16u + tc0, i1 = i0 + 8u;
            s_red[eg * 128u + (i0 ^ (i0 >> 5u))] = (e_ok && tn_ok) ? a0 : 0.0f;
            s_red[eg * 128u + (i1 ^ (i1 >> 5u))] = (e_ok && tn_ok) ? a1 : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < n_eg) {
            const uint ki_o = ki0 + sg;
            float4 r4 = float4(0.0f);
            if (ki_o < p.top_k) {
                const uint sl_o = m * p.top_k + ki_o;
                const int eo_i = topk_ids[sl_o];
                if (eo_i >= 0 && uint(eo_i) < p.E) {
                    const uint e_o = uint(eo_i);
                    const float rw_o = topk_weights[sl_o] * p.routed_scale;
                    device const uint8_t *sv_o = sv_base + ((p.use_offset_table != 0u) ? svh_offs[e_o] : (ulong(e_o) * p.sv_stride_bytes));
                    uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
                    uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
                    threadgroup const float *sr = s_red + sg * 128u;
                    float4 yv(sr[s0], sr[s1], sr[s2], sr[s3]);
                    uint base = blk128 * 128u + off4;
                    r4 = (exl3_fwht128_f4(yv, lane) * (exl3_load_side4_typed(sv_o, base, p.sv_dtype, p.N_pad) * p.sv_scale)) * rw_o;
                }
            }
            if (n_eg == 1u) {
                acc_out += r4;
            } else {
                uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
                uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
                threadgroup float *sw_out = s_red + sg * 128u;
                sw_out[s0] = r4.x; sw_out[s1] = r4.y; sw_out[s2] = r4.z; sw_out[s3] = r4.w;
            }
        }
        if (n_eg > 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
                uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
                for (uint j = 0u; j < n_eg; ++j) {
                    threadgroup const float *sr = s_red + j * 128u;
                    acc_out += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
                }
            }
        }
    }

    if (sg == 0u) {
        uint base = blk128 * 128u + off4;
        device float *dst = y + ulong(m) * p.N;
        if (p.accumulate != 0u) {
            if (base + 3u < p.N) *(device float4 *)(dst + base) += acc_out;
            else {
                if (base + 0u < p.N) dst[base + 0u] += acc_out.x;
                if (base + 1u < p.N) dst[base + 1u] += acc_out.y;
                if (base + 2u < p.N) dst[base + 2u] += acc_out.z;
            }
        } else if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = acc_out;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = acc_out.x;
            if (base + 1u < p.N) dst[base + 1u] = acc_out.y;
            if (base + 2u < p.N) dst[base + 2u] = acc_out.z;
        }
    }
}

/* Wave 20A-5: Fused EXL3 MoE M=2..8 SpecDec Down + Deduplicated Router-Weighted Reduction!
 *   - Automatically deduplicates shared experts across up to 8 tokens in the tile -> reads each
 *     unique w2[eid] ONCE across all sharing tokens, zero atomics, 4,688 B TG SRAM (GOLD, 0 BC)!
 *   - Grid: (N_pad / 128, (M + 7) / 8, 1), TG: 256 threads (8 SGs: each SG owns 1 token's acc_out!) */
kernel void be_m_exl3_moe_down_reduce_m8(
    device const uint8_t *down_base [[buffer(0)]],
    device const float *x_mid [[buffer(1)]],
    device const uint8_t *su_base [[buffer(2)]],
    device const uint8_t *sv_base [[buffer(3)]],
    device const int *topk_ids [[buffer(4)]],
    device const float *topk_weights [[buffer(5)]],
    device const ulong *expert_trellis_offs [[buffer(6)]],
    device const ulong *suh_offs [[buffer(7)]],
    device const ulong *svh_offs [[buffer(8)]],
    device const ulong *cb_offs [[buffer(9)]],
    device float *y [[buffer(10)]],
    constant Exl3MoeDownP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint blk128 = tgid.x, m0 = tgid.y * 8u;
    if (blk128 * 8u >= p.tn || m0 >= p.M) return;

    const uint mc = min(8u, p.M - m0);
    threadgroup float2 s_xh2[8][64]; /* 4,096 B (aliased with s_red[8][128]) */
    threadgroup uint s_eids[64];     /* 256 B */
    threadgroup uint s_rmask[64];    /* 256 B */
    threadgroup uint s_slot[8];      /* 32 B */
    threadgroup float s_wt[8];       /* 32 B */
    threadgroup uint s_n_uniq[4];    /* 16 B -> Total = 4,688 B <= 8 KiB GOLD! */

    const float kInvSqrt128 = 0.08838834764831844f;
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint p_w0 = lane * 2u, p_w1 = p_w0 + 1u;
    const uint sw_w = (lane >> 3u) & 1u;
    const uint l3 = lane & 3u;
    const uint tile_n = blk128 * 8u + sg;
    const bool tn_ok = (tile_n < p.tn);
    const uint n_kb = p.tk >> 3u;

    float4 acc_out = float4(0.0f);

    for (uint k_base = 0u; k_base < p.top_k; k_base += 8u) {
        const uint k_end = min(p.top_k, k_base + 8u);
        const uint nu_bank = (k_base >> 3u) & 1u;
        if (sg == 0u && lane == 0u) {
            uint nu = 0u;
            for (uint r = 0u; r < mc; ++r) {
                const uint rbit = 1u << r;
                for (uint ki = k_base; ki < k_end; ++ki) {
                    const int ei = topk_ids[(m0 + r) * p.top_k + ki];
                    if (ei < 0 || uint(ei) >= p.E) continue;
                    const uint eid = uint(ei);
                    uint found = nu;
                    for (uint u = 0u; u < nu; ++u) {
                        if (s_eids[u] == eid && (s_rmask[u] & rbit) == 0u) { found = u; break; }
                    }
                    if (found == nu) {
                        s_eids[nu] = eid;
                        s_rmask[nu] = rbit;
                        ++nu;
                    } else {
                        s_rmask[found] |= rbit;
                    }
                }
            }
            s_n_uniq[nu_bank] = nu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nu = s_n_uniq[nu_bank];
        for (uint u = 0u; u < nu; ++u) {
            const uint eid = s_eids[u];
            const uint mask = s_rmask[u];
            const uint cnt = popcount(mask);

            if (sg == 0u && lane < mc) {
                const uint r = lane;
                if ((mask & (1u << r)) != 0u) {
                    const uint rk = popcount(mask & ((1u << r) - 1u));
                    uint match_slot = (m0 + r) * p.top_k + k_base;
                    float match_wt = 0.0f;
                    for (uint ki = k_base; ki < k_end; ++ki) {
                        const uint sl = (m0 + r) * p.top_k + ki;
                        if (topk_ids[sl] == int(eid)) {
                            match_slot = sl;
                            match_wt = topk_weights[sl] * p.routed_scale;
                            break;
                        }
                    }
                    s_slot[rk] = match_slot;
                    s_wt[r] = match_wt;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint b2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
            uint vr = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
            if (FC_BITS2 == 0u && p.has_per_expert_cb != 0u) {
                ulong me = cb_offs[eid];
                if ((me & 0xFFul) != 0ul) b2 = uint(me & 0xFFul);
            }
            if (FC_VARIANT == 255u && p.has_per_expert_cb != 0u) {
                ulong me = cb_offs[eid];
                if (((me >> 8u) & 0xFFul) != 0xFFul) vr = uint((me >> 8u) & 0xFFul);
            }

            device const uint8_t *w_e  = down_base + ((p.use_offset_table != 0u) ? expert_trellis_offs[eid] : (ulong(eid) * p.trellis_stride_bytes));
            device const uint8_t *su_e = su_base   + ((p.use_offset_table != 0u) ? suh_offs[eid] : (ulong(eid) * p.su_stride_bytes));
            device const uint8_t *sv_e = sv_base   + ((p.use_offset_table != 0u) ? svh_offs[eid] : (ulong(eid) * p.sv_stride_bytes));
            const uint n_bytes = b2 * 16u;
            const ulong tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * n_bytes) : ulong(n_bytes);
            const ulong tns = (p.layout_k_major != 0u) ? ulong(n_bytes) : (ulong(p.tk) * n_bytes);
            device const uint8_t *tp = w_e + ulong(tn_ok ? tile_n : 0u) * tns;
            const bool al4 = ((uintptr_t(w_e) & 3UL) == 0UL);

            EXL3_HOIST_WIN_P(d, lane, b2);

            float a0_0=0,a0_1=0,a0_2=0,a0_3=0,a0_4=0,a0_5=0,a0_6=0,a0_7=0;
            float a1_0=0,a1_1=0,a1_2=0,a1_3=0,a1_4=0,a1_5=0,a1_6=0,a1_7=0;

            for (uint kb = 0u; kb < n_kb; ++kb) {
                if (sg < cnt) {
                    device const float *xr = x_mid + ulong(s_slot[sg]) * p.K;
                    const uint kbase = kb * 128u + off4;
                    float4 xv = float4(0.0f);
                    if (kbase + 3u < p.K) xv = *(device const float4 *)(xr + kbase);
                    else {
                        if (kbase + 0u < p.K) xv.x = xr[kbase + 0u];
                        if (kbase + 1u < p.K) xv.y = xr[kbase + 1u];
                        if (kbase + 2u < p.K) xv.z = xr[kbase + 2u];
                    }
                    float4 hv = exl3_fwht128_f4((xv * kInvSqrt128) * exl3_load_side4_typed(su_e, kbase, p.su_dtype, p.K), lane);
                    s_xh2[sg][p_w0 ^ sw_w] = hv.xy;
                    s_xh2[sg][p_w1 ^ sw_w] = hv.zw;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tn_ok) {
                    const uint t_base = kb * 8u;
                    for (uint tk_loc = 0u; tk_loc < 8u; ++tk_loc) {
                        const uint t = t_base + tk_loc;
                        const uint pa = tk_loc * 8u + l3;
                        const uint sw = (tk_loc >> 1u) & 1u;
                        const uint ia = pa ^ sw, ib = (pa + 4u) ^ sw;
                        Exl3W8 qw = exl3_decode_8w_f32(tp + ulong(t) * tks, al4, b2, vr, lane, prev_lane,
                                                       d_w0, d_w1, d_w2, d_w3, d_b0, d_d0, d_d1, d_d2, d_d3, d_d4, d_d5, d_d6, d_d7);
                        #define EXL3_MDN_MAC(RK, A0, A1) do { \
                            float2 xa = s_xh2[(RK)][ia], xb = s_xh2[(RK)][ib]; \
                            (A0) = fma(qw.v0, xa.x, fma(qw.v1, xa.y, fma(qw.v2, xb.x, fma(qw.v3, xb.y, (A0))))); \
                            (A1) = fma(qw.v4, xa.x, fma(qw.v5, xa.y, fma(qw.v6, xb.x, fma(qw.v7, xb.y, (A1))))); \
                        } while (0)
                        if (0u < cnt) EXL3_MDN_MAC(0u, a0_0, a1_0);
                        if (1u < cnt) EXL3_MDN_MAC(1u, a0_1, a1_1);
                        if (2u < cnt) EXL3_MDN_MAC(2u, a0_2, a1_2);
                        if (3u < cnt) EXL3_MDN_MAC(3u, a0_3, a1_3);
                        if (4u < cnt) EXL3_MDN_MAC(4u, a0_4, a1_4);
                        if (5u < cnt) EXL3_MDN_MAC(5u, a0_5, a1_5);
                        if (6u < cnt) EXL3_MDN_MAC(6u, a0_6, a1_6);
                        if (7u < cnt) EXL3_MDN_MAC(7u, a0_7, a1_7);
                        #undef EXL3_MDN_MAC
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float *s_red = (threadgroup float *)s_xh2;
            const uint i0 = sg * 16u + tc0, i1 = i0 + 8u;
            const uint sw0 = i0 ^ (i0 >> 5u), sw1 = i1 ^ (i1 >> 5u);
            #define EXL3_MDN_ST(RK, A0, A1) do { \
                (A0) += simd_shuffle_xor((A0), 1); (A0) += simd_shuffle_xor((A0), 2); \
                (A1) += simd_shuffle_xor((A1), 1); (A1) += simd_shuffle_xor((A1), 2); \
                if ((RK) < cnt && (lane & 3u) == 0u) { \
                    s_red[(RK) * 128u + sw0] = tn_ok ? (A0) : 0.0f; \
                    s_red[(RK) * 128u + sw1] = tn_ok ? (A1) : 0.0f; \
                } \
            } while (0)
            EXL3_MDN_ST(0u, a0_0, a1_0); EXL3_MDN_ST(1u, a0_1, a1_1);
            EXL3_MDN_ST(2u, a0_2, a1_2); EXL3_MDN_ST(3u, a0_3, a1_3);
            EXL3_MDN_ST(4u, a0_4, a1_4); EXL3_MDN_ST(5u, a0_5, a1_5);
            EXL3_MDN_ST(6u, a0_6, a1_6); EXL3_MDN_ST(7u, a0_7, a1_7);
            #undef EXL3_MDN_ST
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < mc && ((mask & (1u << sg)) != 0u)) {
                const uint rk = popcount(mask & ((1u << sg) - 1u));
                uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
                uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
                threadgroup const float *sr = s_red + rk * 128u;
                float4 yv(sr[s0], sr[s1], sr[s2], sr[s3]);
                uint base = blk128 * 128u + off4;
                float4 r4 = exl3_fwht128_f4(yv, lane) * (exl3_load_side4_typed(sv_e, base, p.sv_dtype, p.N_pad) * p.sv_scale);
                acc_out = fma(float4(s_wt[sg]), r4, acc_out);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg < mc) {
        uint base = blk128 * 128u + off4;
        device float *dst = y + ulong(m0 + sg) * p.N;
        if (p.accumulate != 0u) {
            if (base + 3u < p.N) *(device float4 *)(dst + base) += acc_out;
            else {
                if (base + 0u < p.N) dst[base + 0u] += acc_out.x;
                if (base + 1u < p.N) dst[base + 1u] += acc_out.y;
                if (base + 2u < p.N) dst[base + 2u] += acc_out.z;
            }
        } else if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = acc_out;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = acc_out.x;
            if (base + 1u < p.N) dst[base + 1u] = acc_out.y;
            if (base + 2u < p.N) dst[base + 2u] = acc_out.z;
        }
    }
}

/* Zero-dynamic-shuffle CSR sorted segment scheduler (returns int3{row, expert, tile_rows}, 0 alloca!) */
template<int BM>
inline __attribute__((always_inline)) int3 exl3_schedule_row_tile_m3(
    device const int *offsets,
    int experts,
    int routes,
    int tile,
    uint lane)
{
    int tiles_before = 0;
    for (int e = 0; e < experts; e += 32) {
        int g = e + int(lane);
        int start = routes, end = routes;
        if (g < experts) {
            start = clamp(offsets[g], 0, routes);
            end   = clamp(offsets[g + 1], 0, routes);
        }
        int cnt = max(0, end - start);
        int n_tiles = (cnt + BM - 1) / BM;
        int tiles_through = tiles_before + simd_prefix_inclusive_sum(n_tiles);
        int owner = int(simd_sum(int(tiles_through <= tile)));
        if (owner < 32) {
            int expert = e + owner;
            if (expert >= experts) return int3(0, 0, 0);
            int g_start = clamp(offsets[expert], 0, routes);
            int g_end   = clamp(offsets[expert + 1], 0, routes);
            int g_before = simd_sum((int(lane) == owner) ? (tiles_through - n_tiles) : 0);
            int row = g_start + (tile - g_before) * BM;
            int tile_rows = min(BM, g_end - row);
            return int3(row, expert, max(0, tile_rows));
        }
        tiles_before += simd_sum(n_tiles);
    }
    return int3(0, 0, 0);
}

/* Wave 20A-6: Metal 3.2 GOLD Direct-Register simdgroup_half8x8 Sorted MoE Prefill (M1-M4 / NO_NAX)
 *   - BM=32, BN=64, BK=32, 4 SGs (128t), 7,168 B TG SRAM <= 8 KiB GOLD, 0 BC, 0 allocas!
 *   - Supports BOTH stacked 3D [E, ...] AND per-expert offset tables (expert_trellis_offs, cb_offs)! */
struct Exl3MoeM3H8P {
    uint routes;
    uint K;
    uint N_pad;
    uint E;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint use_offset_table;
    uint has_per_expert_cb;
    uint layout_k_major;
    uint _pad0;
    ulong trellis_stride_bytes;
    float x_scale;
    float out_scale;
};
kernel void be_m3_exl3_moe_h8x8_32x64(
    device const uint8_t *trellis_base [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device const int *offsets [[buffer(2)]],
    device const ulong *expert_trellis_offs [[buffer(3)]],
    device const ulong *cb_offs [[buffer(4)]],
    device float *y_h [[buffer(5)]],
    constant Exl3MoeM3H8P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 40] __attribute__((aligned(16))); /* 2,560 B (aliased for sEdge) */
    threadgroup half sW[32 * 72] __attribute__((aligned(16))); /* 4,608 B -> Total = 7,168 B GOLD! */

    const uint tn_base = tgid.x * 4u;
    if (tn_base >= p.tn) return;

    const int3 sched = exl3_schedule_row_tile_m3<32>(offsets, int(p.E), int(p.routes), int(tgid.y), lane);
    if (sched.z <= 0) return;
    const int first_row = sched.x, expert = sched.y, tile_rows = sched.z;

    const uint eid = uint(expert);
    uint bits2   = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    if (FC_BITS2 == 0u && p.has_per_expert_cb != 0u) {
        ulong me = cb_offs[eid];
        if ((me & 0xFFul) != 0ul) bits2 = uint(me & 0xFFul);
    }
    if (FC_VARIANT == 255u && p.has_per_expert_cb != 0u) {
        ulong me = cb_offs[eid];
        if (((me >> 8u) & 0xFFul) != 0xFFul) variant = uint((me >> 8u) & 0xFFul);
    }

    device const uint8_t *w_e = trellis_base + ((p.use_offset_table != 0u)
        ? expert_trellis_offs[eid] : (ulong(eid) * p.trellis_stride_bytes));
    const bool al4 = ((uintptr_t(w_e) & 3UL) == 0UL);
    const uint n_bytes = bits2 * 16u;
    const ulong tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * n_bytes) : ulong(n_bytes);
    const ulong tns = (p.layout_k_major != 0u) ? ulong(n_bytes) : (ulong(p.tk) * n_bytes);

    const uint k_off = (lane & 3u) << 1u;
    const uint tc0   = lane >> 2u;
    const uint r0    = sg * 16u + tc0;
    const uint r1    = r0 + 8u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint sg_m  = sg >> 1u;
    const uint sg_n  = sg & 1u;

    const uint tn_tile = tn_base + sg;
    const bool tn_ok   = (tn_tile < p.tn);
    const uint xr0     = sg + (lane >> 3u) * 4u;
    const uint xr1     = xr0 + 16u;
    const uint xc4     = (lane & 7u) << 2u;
    const uint tr_u    = uint(tile_rows);
    const uint fr_u    = uint(first_row);
    const bool ok_x0   = (xr0 < tr_u);
    const bool ok_x1   = (xr1 < tr_u);
    const float x_sc   = p.x_scale;
    const bool unit_x  = (x_sc == 1.0f);

    device const uint8_t *tp = w_e + ulong(tn_ok ? tn_tile : 0u) * tns;
    device const float *xp0 = x_h + ulong(ok_x0 ? (fr_u + xr0) : 0u) * p.K + xc4;
    device const float *xp1 = x_h + ulong(ok_x1 ? (fr_u + xr1) : 0u) * p.K + xc4;

    EXL3_HOIST_WIN_P(m, lane, bits2);

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 vx0 = ok_x0 ? *(device const float4 *)(xp0 + k0) : float4(0.0f);
        float4 vx1 = ok_x1 ? *(device const float4 *)(xp1 + k0) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 40u + xc4) = half4(clamp(unit_x ? vx0 : (vx0 * x_sc), -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 40u + xc4) = half4(clamp(unit_x ? vx1 : (vx1 * x_sc), -65504.0f, 65504.0f));

        uint tk0 = k0 >> 4u;
        for (uint kt = 0u; kt < 2u; ++kt) {
            uint kbase = kt * 16u + k_off;
            if (tn_ok && (tk0 + kt < p.tk)) {
                Exl3H8 qh = exl3_decode_8w_h_core(tp + ulong(tk0 + kt) * tks, al4,
                                                  bits2, variant, lane, prev_lane, m_nu32,
                                                  m_w0, m_w1, m_w2, m_w3, m_b0, m_d0, m_d1, m_d2, m_d3, m_d4, m_d5, m_d6, m_d7);
                sW[(kbase + 0u) * 72u + r0] = qh.v0;
                sW[(kbase + 1u) * 72u + r0] = qh.v1;
                sW[(kbase + 8u) * 72u + r0] = qh.v2;
                sW[(kbase + 9u) * 72u + r0] = qh.v3;
                sW[(kbase + 0u) * 72u + r1] = qh.v4;
                sW[(kbase + 1u) * 72u + r1] = qh.v5;
                sW[(kbase + 8u) * 72u + r1] = qh.v6;
                sW[(kbase + 9u) * 72u + r1] = qh.v7;
            } else {
                sW[(kbase + 0u) * 72u + r0] = 0.0h; sW[(kbase + 1u) * 72u + r0] = 0.0h;
                sW[(kbase + 8u) * 72u + r0] = 0.0h; sW[(kbase + 9u) * 72u + r0] = 0.0h;
                sW[(kbase + 0u) * 72u + r1] = 0.0h; sW[(kbase + 1u) * 72u + r1] = 0.0h;
                sW[(kbase + 8u) * 72u + r1] = 0.0h; sW[(kbase + 9u) * 72u + r1] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 40u + ks, 40u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 40u + ks, 40u);
            simdgroup_load(mb0, sW + ks * 72u + sg_n * 32u +  0u, 72u);
            simdgroup_load(mb1, sW + ks * 72u + sg_n * 32u +  8u, 72u);
            simdgroup_load(mb2, sW + ks * 72u + sg_n * 32u + 16u, 72u);
            simdgroup_load(mb3, sW + ks * 72u + sg_n * 32u + 24u, 72u);
            simdgroup_multiply_accumulate(c00, ma0, mb0, c00);
            simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
            simdgroup_multiply_accumulate(c02, ma0, mb2, c02);
            simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
            simdgroup_multiply_accumulate(c10, ma1, mb0, c10);
            simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
            simdgroup_multiply_accumulate(c12, ma1, mb2, c12);
            simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint n0 = tn_base * 16u;
    const uint om0 = sg_m * 16u, om1 = om0 + 8u;
    const uint on0 = n0 + sg_n * 32u;
    const float o_sc = p.out_scale;
    const bool unit_o = (o_sc == 1.0f);

    if (unit_o && om1 + 8u <= tr_u && on0 + 32u <= p.N_pad) {
        simdgroup_store(c00, y_h + ulong(fr_u + om0) * p.N_pad + (on0 +  0u), p.N_pad);
        simdgroup_store(c01, y_h + ulong(fr_u + om0) * p.N_pad + (on0 +  8u), p.N_pad);
        simdgroup_store(c02, y_h + ulong(fr_u + om0) * p.N_pad + (on0 + 16u), p.N_pad);
        simdgroup_store(c03, y_h + ulong(fr_u + om0) * p.N_pad + (on0 + 24u), p.N_pad);
        simdgroup_store(c10, y_h + ulong(fr_u + om1) * p.N_pad + (on0 +  0u), p.N_pad);
        simdgroup_store(c11, y_h + ulong(fr_u + om1) * p.N_pad + (on0 +  8u), p.N_pad);
        simdgroup_store(c12, y_h + ulong(fr_u + om1) * p.N_pad + (on0 + 16u), p.N_pad);
        simdgroup_store(c13, y_h + ulong(fr_u + om1) * p.N_pad + (on0 + 24u), p.N_pad);
    } else {
        threadgroup float *sEdge = (threadgroup float *)sX;
        #define EXL3_MM3_EDGE(ACC, OM, ON) do { \
            if ((OM) < tr_u && (ON) < p.N_pad) { \
                simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((OM) + er < tr_u && (ON) + ec < p.N_pad) \
                        y_h[ulong(fr_u + (OM) + er) * p.N_pad + ((ON) + ec)] = sEdge[sg * 64u + e] * o_sc; \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } while (0)
        EXL3_MM3_EDGE(c00, om0, on0 +  0u); EXL3_MM3_EDGE(c01, om0, on0 +  8u);
        EXL3_MM3_EDGE(c02, om0, on0 + 16u); EXL3_MM3_EDGE(c03, om0, on0 + 24u);
        EXL3_MM3_EDGE(c10, om1, on0 +  0u); EXL3_MM3_EDGE(c11, om1, on0 +  8u);
        EXL3_MM3_EDGE(c12, om1, on0 + 16u); EXL3_MM3_EDGE(c13, om1, on0 + 24u);
        #undef EXL3_MM3_EDGE
    }
}

/* Wave 20A-7: 0-SRAM Batched MoE Stage-3 H_128 * sv[expert] (+ Optional Fused SwiGLU / Scatter-Reduce!)
 *   - mode == 0: y_out[r] = H_128(yr_a[r]) * sv_a[e] * sv_scale
 *   - mode == 1: y_out[r] = act(H_128(yr_a[r])*sv_a[e], H_128(yr_b[r])*sv_b[e], act_kind, swiglu_limit)
 *   - mode == 2: y_out[m] = sum_{ki=0..top_k-1} wt[m,ki] * H_128(yr_a[tok_to_route[m,ki]]) * sv_a[topk_ids[m,ki]]
 *   - Grid: (N_pad / 128, (rows + 7) / 8, 1), TG: 256 threads (8 SGs), 0 B TG SRAM (GOLD!) */
inline ushort exl3_f32_to_bf16_rne(float v) {
    uint u = as_type<uint>(v);
    uint rnd = ((u >> 16u) & 1u) + 0x7FFFu;
    return ushort((u + rnd) >> 16u);
}

struct Exl3MoeOutP {
    uint rows;
    uint N;
    uint N_pad;
    uint E;
    uint top_k;
    uint mode;
    uint act_kind;
    uint use_offset_table;
    uint sv_dtype;
    uint accumulate;
    ulong sv_stride_bytes;
    float sv_scale;
    float swiglu_limit;
    float routed_scale;
};
kernel void be_m_exl3_moe_fwht128_out(
    device const float *yr_a [[buffer(0)]],
    device const float *yr_b [[buffer(1)]],
    device const uint8_t *sv_a_base [[buffer(2)]],
    device const uint8_t *sv_b_base [[buffer(3)]],
    device const int *expert_ids [[buffer(4)]],
    device const uint *tok_to_route [[buffer(5)]],
    device const float *topk_weights [[buffer(6)]],
    device const ulong *svh_offs [[buffer(7)]],
    device float *y_out [[buffer(8)]],
    constant Exl3MoeOutP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint blk = tgid.x;
    const uint row = tgid.y * 8u + sg;
    if (blk * 128u >= p.N_pad || row >= p.rows) return;
    const uint base = blk * 128u + lane * 4u;

    if (p.mode == 2u || p.mode == 3u) {
        float4 acc = float4(0.0f);
        for (uint ki = 0u; ki < p.top_k; ++ki) {
            const uint sl = row * p.top_k + ki;
            const int ei = expert_ids[sl];
            if (ei < 0 || uint(ei) >= p.E) continue;
            const uint eid = uint(ei);
            const uint sr = tok_to_route[sl];
            const float wt = topk_weights[sl] * p.routed_scale;
            float4 y4 = *(device const float4 *)(yr_a + ulong(sr) * p.N_pad + base);
            device const uint8_t *sv_e = sv_a_base + ((p.use_offset_table != 0u) ? svh_offs[eid] : (ulong(eid) * p.sv_stride_bytes));
            float4 r4 = exl3_fwht128_f4(y4, lane) * (exl3_load_side4_typed(sv_e, base, p.sv_dtype, p.N_pad) * p.sv_scale);
            acc = fma(float4(wt), r4, acc);
        }
        if (p.mode == 3u) {
            if (p.accumulate != 0u) {
                device const float *sh = yr_b + ulong(row) * p.N;
                if (base + 3u < p.N) acc += *(device const float4 *)(sh + base);
                else {
                    if (base + 0u < p.N) acc.x += sh[base + 0u];
                    if (base + 1u < p.N) acc.y += sh[base + 1u];
                    if (base + 2u < p.N) acc.z += sh[base + 2u];
                }
            }
            device ushort *dst_bf = ((device ushort *)y_out) + ulong(row) * p.N;
            ushort4 bf4(exl3_f32_to_bf16_rne(acc.x), exl3_f32_to_bf16_rne(acc.y),
                        exl3_f32_to_bf16_rne(acc.z), exl3_f32_to_bf16_rne(acc.w));
            if (base + 3u < p.N) {
                *(device ushort4 *)(dst_bf + base) = bf4;
            } else {
                if (base + 0u < p.N) dst_bf[base + 0u] = bf4.x;
                if (base + 1u < p.N) dst_bf[base + 1u] = bf4.y;
                if (base + 2u < p.N) dst_bf[base + 2u] = bf4.z;
            }
            return;
        }
        device float *dst = y_out + ulong(row) * p.N;
        if (p.accumulate != 0u) {
            if (base + 3u < p.N) *(device float4 *)(dst + base) += acc;
            else {
                if (base + 0u < p.N) dst[base + 0u] += acc.x;
                if (base + 1u < p.N) dst[base + 1u] += acc.y;
                if (base + 2u < p.N) dst[base + 2u] += acc.z;
            }
        } else if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = acc;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = acc.x;
            if (base + 1u < p.N) dst[base + 1u] = acc.y;
            if (base + 2u < p.N) dst[base + 2u] = acc.z;
        }
        return;
    }

    const int ei = expert_ids[row];
    device float *dst = y_out + ulong(row) * p.N;
    if (ei < 0 || uint(ei) >= p.E) {
        if (base + 0u < p.N) dst[base + 0u] = NAN;
        if (base + 1u < p.N) dst[base + 1u] = NAN;
        if (base + 2u < p.N) dst[base + 2u] = NAN;
        if (base + 3u < p.N) dst[base + 3u] = NAN;
        return;
    }
    const uint eid = uint(ei);
    device const uint8_t *sva_e = sv_a_base + ((p.use_offset_table != 0u) ? svh_offs[eid] : (ulong(eid) * p.sv_stride_bytes));
    float4 ya = *(device const float4 *)(yr_a + ulong(row) * p.N_pad + base);
    float4 ra = exl3_fwht128_f4(ya, lane) * (exl3_load_side4_typed(sva_e, base, p.sv_dtype, p.N_pad) * p.sv_scale);
    float4 out4 = ra;
    if (p.mode == 1u) {
        device const uint8_t *svb_e = sv_b_base + ((p.use_offset_table != 0u) ? svh_offs[p.E + eid] : (ulong(eid) * p.sv_stride_bytes));
        float4 yb = *(device const float4 *)(yr_b + ulong(row) * p.N_pad + base);
        float4 rb = exl3_fwht128_f4(yb, lane) * (exl3_load_side4_typed(svb_e, base, p.sv_dtype, p.N_pad) * p.sv_scale);
        out4 = float4(exl3_act_mul_lim(ra.x, rb.x, p.act_kind, p.swiglu_limit),
                      exl3_act_mul_lim(ra.y, rb.y, p.act_kind, p.swiglu_limit),
                      exl3_act_mul_lim(ra.z, rb.z, p.act_kind, p.swiglu_limit),
                      exl3_act_mul_lim(ra.w, rb.w, p.act_kind, p.swiglu_limit));
    }
    if (base + 3u < p.N) *(device float4 *)(dst + base) = out4;
    else {
        if (base + 0u < p.N) dst[base + 0u] = out4.x;
        if (base + 1u < p.N) dst[base + 1u] = out4.y;
        if (base + 2u < p.N) dst[base + 2u] = out4.z;
    }
}

/* ============================================================================
 * Wave 26E Roofline Pre-Rotated EXL3 Hetero MoE Decode + Grouped wo_a + M3.2 Sorted Rot
 *   - Kills 18x..40x redundant FWHT-128 & K-loop barriers in MoE M=1 decode!
 *   - All kernels <= 8,192 B TG SRAM (100% GOLD), 0 BC, 0 WAR, 0 alloca!
 * ============================================================================ */

/* Wave 26E-1: 0-SRAM Pre-Rotator for EXL3 MoE Decode (mode=0: Gate+Up, mode=1: Down)
 *   - Grid: (K/128, M * top_k, mode == 0 ? 2 : 1), TG: 32 threads (1 SG), 0 B TG SRAM GOLD! */
struct Exl3MoePreRotP {
    uint M;
    uint K;
    uint E;
    uint top_k;
    uint mode; /* 0 = gate+up from x[route/top_k], 1 = down from x[route] */
    uint use_offset_table;
    uint su_dtype;
    uint _pad0;
    ulong su_stride_bytes;
};
kernel void be_m_exl3_moe_prerot_f32(
    device const float *x [[buffer(0)]],
    device const uint8_t *su_a_base [[buffer(1)]],
    device const uint8_t *su_b_base [[buffer(2)]],
    device const int *topk_ids [[buffer(3)]],
    device const ulong *suh_offs [[buffer(4)]],
    device float *x_rot_a [[buffer(5)]],
    device float *x_rot_b [[buffer(6)]],
    constant Exl3MoePreRotP &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x, route = tgid.y, which = tgid.z;
    const uint total_routes = p.M * p.top_k;
    if (blk * 128u >= p.K || route >= total_routes) return;
    const uint base = blk * 128u + lane * 4u;
    const int ei = topk_ids[route];
    device float *dst = ((which == 0u) ? x_rot_a : x_rot_b) + ulong(route) * p.K + base;
    if (ei < 0 || uint(ei) >= p.E) {
        *(device float4 *)dst = float4(0.0f);
        return;
    }
    const uint eid = uint(ei);
    const uint src_row = (p.mode == 0u) ? (route / p.top_k) : route;
    device const float *xr = x + ulong(src_row) * p.K + base;
    float4 xv = *(device const float4 *)xr;
    device const uint8_t *su_p;
    if (which == 0u) {
        su_p = su_a_base + ((p.use_offset_table != 0u) ? suh_offs[eid] : (ulong(eid) * p.su_stride_bytes));
    } else {
        su_p = su_b_base + ((p.use_offset_table != 0u) ? suh_offs[p.E + eid] : (ulong(eid) * p.su_stride_bytes));
    }
    const float kInvSqrt128 = 0.08838834764831844f;
    float4 hv = exl3_fwht128_f4((xv * kInvSqrt128) * exl3_load_side4_typed(su_p, base, p.su_dtype, p.K), lane);
    *(device float4 *)dst = hv;
}

/* Wave 26E Round 6: Low-Register (<250 LiveRegs, 0 B alloca!) Direct-L1 Pure-ALU Pre-Rotated Tile Dot
 *   - Factored-linear mul1 (variant==2): hoists A*s + B and half() rounding OUT of K-loop (50% less FP ALU!)
 *   - Zero-ulong 32-bit funnel shift for bits2<=4 (2x K-pipelined!) and bits2==10 (5.0 bpw dense -> 490 GB/s!) */
inline __attribute__((always_inline)) float exl3_mul1_s_f32(uint state) {
    uint p = state * 0x83dcd12du;
    uint s2 = (p & 0x00ff00ffu) + ((p >> 8u) & 0x00ff00ffu);
    return float((s2 + (s2 >> 16u)) & 0x3ffu);
}

inline __attribute__((always_inline)) float exl3_dec_lin(uint state, uint variant) {
    return (variant == 2u) ? exl3_mul1_s_f32(state) : exl3_decode_code_fast(state, variant);
}

inline __attribute__((always_inline)) float2 exl3_dot_dense_fc(
    device const uint8_t *tp, ulong tks, bool al4,
    device const float *xr, uint tk, uint t_start, uint t_step,
    uint bits2, uint variant, uint lane, ushort prev_lane)
{
    EXL3_HOIST_WIN_P(g, lane, bits2);
    const uint rsh = 32u - g_b0;
    const bool z0 = (g_b0 == 0u);
    float a0 = 0.0f, a1 = 0.0f, xs = 0.0f;

    if (bits2 == 10u) {
        for (uint t = t_start; t < tk; t += t_step) {
            device const uint8_t *pk = tp + ulong(t) * tks;
            const uint kb = t * 16u;
            float2 xa = *(device const float2 *)(xr + kb);
            float2 xb = *(device const float2 *)(xr + kb + 8u);
            if (variant == 2u) xs += (xa.x + xa.y) + (xb.x + xb.y);
            uint u0 = exl3_rd_u32_opt(pk, g_w0, al4);
            uint u1 = exl3_rd_u32_opt(pk, g_w1, al4);
            uint u2 = exl3_rd_u32_opt(pk, g_w2, al4);
            uint hi = z0 ? u0 : ((u0 << g_b0) | (u1 >> rsh));
            uint lo = z0 ? u1 : ((u1 << g_b0) | (u2 >> rsh));
            uint mid = (hi << 20u) | (lo >> 12u);
            a0 = fma(exl3_dec_lin(hi >> 16u, variant), xa.x,
                 fma(exl3_dec_lin((hi >> 11u) & 0xFFFFu, variant), xa.y,
                 fma(exl3_dec_lin((hi >> 6u)  & 0xFFFFu, variant), xb.x,
                 fma(exl3_dec_lin((hi >> 1u)  & 0xFFFFu, variant), xb.y, a0))));
            a1 = fma(exl3_dec_lin(mid >> 16u, variant), xa.x,
                 fma(exl3_dec_lin((mid >> 11u) & 0xFFFFu, variant), xa.y,
                 fma(exl3_dec_lin((mid >> 6u)  & 0xFFFFu, variant), xb.x,
                 fma(exl3_dec_lin((mid >> 1u)  & 0xFFFFu, variant), xb.y, a1))));
        }
    } else if (bits2 == 8u) {
        for (uint t = t_start; t < tk; t += t_step) {
            device const uint8_t *pk = tp + ulong(t) * tks;
            const uint kb = t * 16u;
            float2 xa = *(device const float2 *)(xr + kb);
            float2 xb = *(device const float2 *)(xr + kb + 8u);
            if (variant == 2u) xs += (xa.x + xa.y) + (xb.x + xb.y);
            uint wc = exl3_rd_u32_opt(pk, lane, al4);
            uint wp = simd_shuffle(wc, prev_lane);
            a0 = fma(exl3_dec_lin(((wp << 20u) | (wc >> 12u)) >> 16u, variant), xa.x,
                 fma(exl3_dec_lin(((wp << 24u) | (wc >> 8u))  >> 16u, variant), xa.y,
                 fma(exl3_dec_lin(((wp << 28u) | (wc >> 4u))  >> 16u, variant), xb.x,
                 fma(exl3_dec_lin(wc >> 16u, variant), xb.y, a0))));
            a1 = fma(exl3_dec_lin((wc >> 12u) & 0xFFFFu, variant), xa.x,
                 fma(exl3_dec_lin((wc >> 8u)  & 0xFFFFu, variant), xa.y,
                 fma(exl3_dec_lin((wc >> 4u)  & 0xFFFFu, variant), xb.x,
                 fma(exl3_dec_lin(wc & 0xFFFFu, variant), xb.y, a1))));
        }
    } else if (bits2 <= 4u) {
        const uint s1 = 16u - g_d1, s2 = 16u - g_d2, s3 = 16u - g_d3;
        const uint s4 = 16u - g_d4, s5 = 16u - g_d5, s6 = 16u - g_d6, s7 = 16u - g_d7;
        uint t = t_start;
        if (al4) {
            for (; t + t_step < tk; t += t_step * 2u) {
                device const uint *pk0 = (device const uint *)(tp + ulong(t) * tks);
                device const uint *pk1 = (device const uint *)(tp + ulong(t + t_step) * tks);
                const uint kb0 = t * 16u, kb1 = (t + t_step) * 16u;
                float2 xa0 = *(device const float2 *)(xr + kb0);
                float2 xb0 = *(device const float2 *)(xr + kb0 + 8u);
                uint u0a = pk0[g_w0], u1a = pk0[g_w1];
                float2 xa1 = *(device const float2 *)(xr + kb1);
                float2 xb1 = *(device const float2 *)(xr + kb1 + 8u);
                uint u0b = pk1[g_w0], u1b = pk1[g_w1];
                if (variant == 2u) xs += (xa0.x + xa0.y) + (xb0.x + xb0.y) + (xa1.x + xa1.y) + (xb1.x + xb1.y);
                uint wina = z0 ? u0a : ((u0a << g_b0) | (u1a >> rsh));
                a0 = fma(exl3_dec_lin(wina >> 16u, variant), xa0.x,
                     fma(exl3_dec_lin((wina >> s1) & 0xFFFFu, variant), xa0.y,
                     fma(exl3_dec_lin((wina >> s2) & 0xFFFFu, variant), xb0.x,
                     fma(exl3_dec_lin((wina >> s3) & 0xFFFFu, variant), xb0.y, a0))));
                a1 = fma(exl3_dec_lin((wina >> s4) & 0xFFFFu, variant), xa0.x,
                     fma(exl3_dec_lin((wina >> s5) & 0xFFFFu, variant), xa0.y,
                     fma(exl3_dec_lin((wina >> s6) & 0xFFFFu, variant), xb0.x,
                     fma(exl3_dec_lin((wina >> s7) & 0xFFFFu, variant), xb0.y, a1))));
                uint winb = z0 ? u0b : ((u0b << g_b0) | (u1b >> rsh));
                a0 = fma(exl3_dec_lin(winb >> 16u, variant), xa1.x,
                     fma(exl3_dec_lin((winb >> s1) & 0xFFFFu, variant), xa1.y,
                     fma(exl3_dec_lin((winb >> s2) & 0xFFFFu, variant), xb1.x,
                     fma(exl3_dec_lin((winb >> s3) & 0xFFFFu, variant), xb1.y, a0))));
                a1 = fma(exl3_dec_lin((winb >> s4) & 0xFFFFu, variant), xa1.x,
                     fma(exl3_dec_lin((winb >> s5) & 0xFFFFu, variant), xa1.y,
                     fma(exl3_dec_lin((winb >> s6) & 0xFFFFu, variant), xb1.x,
                     fma(exl3_dec_lin((winb >> s7) & 0xFFFFu, variant), xb1.y, a1))));
            }
        }
        for (; t < tk; t += t_step) {
            device const uint8_t *pk = tp + ulong(t) * tks;
            const uint kb = t * 16u;
            float2 xa = *(device const float2 *)(xr + kb);
            float2 xb = *(device const float2 *)(xr + kb + 8u);
            if (variant == 2u) xs += (xa.x + xa.y) + (xb.x + xb.y);
            uint u0 = exl3_rd_u32_opt(pk, g_w0, al4);
            uint u1 = exl3_rd_u32_opt(pk, g_w1, al4);
            uint win = z0 ? u0 : ((u0 << g_b0) | (u1 >> rsh));
            a0 = fma(exl3_dec_lin(win >> 16u, variant), xa.x,
                 fma(exl3_dec_lin((win >> s1) & 0xFFFFu, variant), xa.y,
                 fma(exl3_dec_lin((win >> s2) & 0xFFFFu, variant), xb.x,
                 fma(exl3_dec_lin((win >> s3) & 0xFFFFu, variant), xb.y, a0))));
            a1 = fma(exl3_dec_lin((win >> s4) & 0xFFFFu, variant), xa.x,
                 fma(exl3_dec_lin((win >> s5) & 0xFFFFu, variant), xa.y,
                 fma(exl3_dec_lin((win >> s6) & 0xFFFFu, variant), xb.x,
                 fma(exl3_dec_lin((win >> s7) & 0xFFFFu, variant), xb.y, a1))));
        }
    } else if (bits2 <= 10u) {
        for (uint t = t_start; t < tk; t += t_step) {
            device const uint8_t *pk = tp + ulong(t) * tks;
            const uint kb = t * 16u;
            float2 xa = *(device const float2 *)(xr + kb);
            float2 xb = *(device const float2 *)(xr + kb + 8u);
            if (variant == 2u) xs += (xa.x + xa.y) + (xb.x + xb.y);
            uint u0 = exl3_rd_u32_opt(pk, g_w0, al4);
            uint u1 = exl3_rd_u32_opt(pk, g_w1, al4);
            uint u2 = exl3_rd_u32_opt(pk, g_w2, al4);
            uint hi = z0 ? u0 : ((u0 << g_b0) | (u1 >> rsh));
            uint lo = z0 ? u1 : ((u1 << g_b0) | (u2 >> rsh));
            ulong w64 = (ulong(hi) << 32u) | ulong(lo);
            a0 = fma(exl3_dec_lin(uint(w64 >> 48u), variant), xa.x,
                 fma(exl3_dec_lin(uint(w64 >> (48u - g_d1)) & 0xFFFFu, variant), xa.y,
                 fma(exl3_dec_lin(uint(w64 >> (48u - g_d2)) & 0xFFFFu, variant), xb.x,
                 fma(exl3_dec_lin(uint(w64 >> (48u - g_d3)) & 0xFFFFu, variant), xb.y, a0))));
            a1 = fma(exl3_dec_lin(uint(w64 >> (48u - g_d4)) & 0xFFFFu, variant), xa.x,
                 fma(exl3_dec_lin(uint(w64 >> (48u - g_d5)) & 0xFFFFu, variant), xa.y,
                 fma(exl3_dec_lin(uint(w64 >> (48u - g_d6)) & 0xFFFFu, variant), xb.x,
                 fma(exl3_dec_lin(uint(w64 >> (48u - g_d7)) & 0xFFFFu, variant), xb.y, a1))));
        }
    } else {
        for (uint t = t_start; t < tk; t += t_step) {
            device const uint8_t *pk = tp + ulong(t) * tks;
            const uint kb = t * 16u;
            float2 xa = *(device const float2 *)(xr + kb);
            float2 xb = *(device const float2 *)(xr + kb + 8u);
            if (variant == 2u) xs += (xa.x + xa.y) + (xb.x + xb.y);
            uint u0 = exl3_rd_u32_opt(pk, g_w0, al4);
            uint u1 = exl3_rd_u32_opt(pk, g_w1, al4);
            uint u2 = exl3_rd_u32_opt(pk, g_w2, al4);
            uint u3 = exl3_rd_u32_opt(pk, g_w3, al4);
            a0 = fma(exl3_dec_lin(exl3_win_state(u0, u1, u2, u3, g_b0 + g_d0, bits2), variant), xa.x,
                 fma(exl3_dec_lin(exl3_win_state(u0, u1, u2, u3, g_b0 + g_d1, bits2), variant), xa.y,
                 fma(exl3_dec_lin(exl3_win_state(u0, u1, u2, u3, g_b0 + g_d2, bits2), variant), xb.x,
                 fma(exl3_dec_lin(exl3_win_state(u0, u1, u2, u3, g_b0 + g_d3, bits2), variant), xb.y, a0))));
            a1 = fma(exl3_dec_lin(exl3_win_state(u0, u1, u2, u3, g_b0 + g_d4, bits2), variant), xa.x,
                 fma(exl3_dec_lin(exl3_win_state(u0, u1, u2, u3, g_b0 + g_d5, bits2), variant), xa.y,
                 fma(exl3_dec_lin(exl3_win_state(u0, u1, u2, u3, g_b0 + g_d6, bits2), variant), xb.x,
                 fma(exl3_dec_lin(exl3_win_state(u0, u1, u2, u3, g_b0 + g_d7, bits2), variant), xb.y, a1))));
        }
    }
    if (variant == 2u) {
        a0 = fma(a0, 0.00676727294921875f, xs * -3.453125f);
        a1 = fma(a1, 0.00676727294921875f, xs * -3.453125f);
    }
    return float2(a0, a1);
}

inline __attribute__((always_inline)) float2 exl3_dot_prerot_alu_dispatch(
    device const uint8_t *tp, ulong tks, bool al4,
    device const float *xr, uint tk, uint t_start, uint t_step,
    uint bits2, uint variant, uint lane, ushort prev_lane)
{
    return exl3_dot_dense_fc(tp, tks, al4, xr, tk, t_start, t_step, bits2, variant, lane, prev_lane);
}

/* Wave 26E-2: Zero-K-Barrier Pre-Rotated EXL3 MoE M=1 FGU GEMV (4,096 B GOLD, 0 BC, 4x-pipelined B2!)
 *   - Runs gate loop THEN up loop sequentially: halves live register pressure & lets gate/up independently
 *     dispatch to compile-time template<B2> 4x-pipelined loops while keeping 100% fused H_128*sv+SwiGLU! */
kernel void be_m_exl3_moe_fgu_prerot_m1(
    device const uint8_t *gate_base [[buffer(0)]],
    device const uint8_t *up_base [[buffer(1)]],
    device const float *x_rot_g [[buffer(2)]],
    device const float *x_rot_u [[buffer(3)]],
    device const uint8_t *sv_gate_base [[buffer(4)]],
    device const uint8_t *sv_up_base [[buffer(5)]],
    device const int *topk_ids [[buffer(6)]],
    device const ulong *expert_trellis_offs [[buffer(7)]],
    device const ulong *svh_offs [[buffer(8)]],
    device const ulong *cb_offs [[buffer(9)]],
    device float *y_mid [[buffer(10)]],
    constant Exl3MoeFguP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    const uint blk128 = tgid.x, route = tgid.y;
    if (blk128 * 8u >= p.tn || route >= p.M * p.top_k) return;

    const int eid_i = topk_ids[route];
    if (eid_i < 0 || uint(eid_i) >= p.E) {
        if (sg == 0u) {
            uint base = blk128 * 128u + lane * 4u;
            device float *dst = y_mid + ulong(route) * p.N;
            if (base + 0u < p.N) dst[base + 0u] = 0.0f;
            if (base + 1u < p.N) dst[base + 1u] = 0.0f;
            if (base + 2u < p.N) dst[base + 2u] = 0.0f;
            if (base + 3u < p.N) dst[base + 3u] = 0.0f;
        }
        return;
    }
    const uint eid = uint(eid_i);

    threadgroup float s_red[4 * 256]; /* 4,096 B <= 8 KiB GOLD (0 BC via XOR swizzle, 0 K-loop barriers!) */
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = min(4u, max(1u, nsg >> 3u));
    const uint tc0 = lane >> 2u;
    const uint k_off = (lane & 3u) << 1u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;

    uint g_b2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    uint g_vr = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    uint u_b2 = g_b2, u_vr = g_vr;
    if (FC_BITS2 == 0u && p.has_per_expert_cb != 0u) {
        ulong mg = cb_offs[eid];
        ulong mu = cb_offs[p.E + eid];
        if ((mg & 0xFFul) != 0ul) g_b2 = uint(mg & 0xFFul);
        if ((mu & 0xFFul) != 0ul) u_b2 = uint(mu & 0xFFul);
    }
    if (FC_VARIANT == 255u && p.has_per_expert_cb != 0u) {
        ulong mg = cb_offs[eid];
        ulong mu = cb_offs[p.E + eid];
        if (((mg >> 8u) & 0xFFul) != 0xFFul) g_vr = uint((mg >> 8u) & 0xFFul);
        if (((mu >> 8u) & 0xFFul) != 0xFFul) u_vr = uint((mu >> 8u) & 0xFFul);
    }

    device const uint8_t *wg_e  = gate_base    + ((p.use_offset_table != 0u) ? expert_trellis_offs[eid] : (ulong(eid) * p.trellis_stride_bytes));
    device const uint8_t *wu_e  = up_base      + ((p.use_offset_table != 0u) ? expert_trellis_offs[p.E + eid] : (ulong(eid) * p.trellis_stride_bytes));
    device const uint8_t *svg_e = sv_gate_base + ((p.use_offset_table != 0u) ? svh_offs[eid] : (ulong(eid) * p.sv_stride_bytes));
    device const uint8_t *svu_e = sv_up_base   + ((p.use_offset_table != 0u) ? svh_offs[p.E + eid] : (ulong(eid) * p.sv_stride_bytes));

    const uint tile_n = blk128 * 8u + sg_n;
    const bool tn_ok = (tile_n < p.tn);
    const uint gn_bytes = g_b2 * 16u, un_bytes = u_b2 * 16u;
    const ulong g_tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * gn_bytes) : ulong(gn_bytes);
    const ulong g_tns = (p.layout_k_major != 0u) ? ulong(gn_bytes) : (ulong(p.tk) * gn_bytes);
    const ulong u_tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * un_bytes) : ulong(un_bytes);
    const ulong u_tns = (p.layout_k_major != 0u) ? ulong(un_bytes) : (ulong(p.tk) * un_bytes);
    device const uint8_t *gp = wg_e + ulong(tn_ok ? tile_n : 0u) * g_tns;
    device const uint8_t *up = wu_e + ulong(tn_ok ? tile_n : 0u) * u_tns;
    const bool g_al4 = ((uintptr_t(wg_e) & 3UL) == 0UL);
    const bool u_al4 = ((uintptr_t(wu_e) & 3UL) == 0UL);

    device const float *xrg = x_rot_g + ulong(route) * p.K + k_off;
    device const float *xru = x_rot_u + ulong(route) * p.K + k_off;
    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;

    if (tn_ok) {
        float2 ga = exl3_dot_prerot_alu_dispatch(gp, g_tks, g_al4, xrg, p.tk, sg_k, k_slices, g_b2, g_vr, lane, prev_lane);
        float2 ua = exl3_dot_prerot_alu_dispatch(up, u_tks, u_al4, xru, p.tk, sg_k, k_slices, u_b2, u_vr, lane, prev_lane);
        ga0 = ga.x; ga1 = ga.y; ua0 = ua.x; ua1 = ua.y;
    }

    ga0 += simd_shuffle_xor(ga0, 1); ga0 += simd_shuffle_xor(ga0, 2);
    ga1 += simd_shuffle_xor(ga1, 1); ga1 += simd_shuffle_xor(ga1, 2);
    ua0 += simd_shuffle_xor(ua0, 1); ua0 += simd_shuffle_xor(ua0, 2);
    ua1 += simd_shuffle_xor(ua1, 1); ua1 += simd_shuffle_xor(ua1, 2);

    if ((lane & 3u) == 0u) {
        uint i0 = sg_n * 16u + tc0, i1 = i0 + 8u;
        uint s0 = i0 ^ (i0 >> 5u), s1 = i1 ^ (i1 >> 5u);
        s_red[sg_k * 256u + s0] = tn_ok ? ga0 : 0.0f;
        s_red[sg_k * 256u + s1] = tn_ok ? ga1 : 0.0f;
        s_red[sg_k * 256u + 128u + s0] = tn_ok ? ua0 : 0.0f;
        s_red[sg_k * 256u + 128u + s1] = tn_ok ? ua1 : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        float4 yg = float4(s_red[s0], s_red[s1], s_red[s2], s_red[s3]);
        float4 yu = float4(s_red[128u + s0], s_red[128u + s1], s_red[128u + s2], s_red[128u + s3]);
        for (uint ks = 1u; ks < k_slices; ++ks) {
            threadgroup const float *sr = s_red + ks * 256u;
            yg += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
            yu += float4(sr[128u + s0], sr[128u + s1], sr[128u + s2], sr[128u + s3]);
        }
        uint base = blk128 * 128u + off4;
        float4 g4 = exl3_fwht128_f4(yg, lane) * (exl3_load_side4_typed(svg_e, base, p.sv_dtype, p.N_pad) * p.sv_scale);
        float4 u4 = exl3_fwht128_f4(yu, lane) * (exl3_load_side4_typed(svu_e, base, p.sv_dtype, p.N_pad) * p.sv_scale);
        float4 r4(exl3_act_mul_lim(g4.x, u4.x, p.act_kind, p.swiglu_limit),
                  exl3_act_mul_lim(g4.y, u4.y, p.act_kind, p.swiglu_limit),
                  exl3_act_mul_lim(g4.z, u4.z, p.act_kind, p.swiglu_limit),
                  exl3_act_mul_lim(g4.w, u4.w, p.act_kind, p.swiglu_limit));
        device float *dst = y_mid + ulong(route) * p.N;
        if (base + 3u < p.N) *(device float4 *)(dst + base) = r4;
        else {
            if (base + 0u < p.N) dst[base + 0u] = r4.x;
            if (base + 1u < p.N) dst[base + 1u] = r4.y;
            if (base + 2u < p.N) dst[base + 2u] = r4.z;
        }
    }
}

/* Wave 26E-3: Zero-K-Barrier Pre-Rotated EXL3 MoE M=1 Down (2,048 B GOLD, 0 BC, 4x-pipelined B2!)
 *   - accumulate == 2u: Full-grid per-route mode (Grid = (N_pad/128, M*top_k, 1), 320 TGs = 8 TGs/core,
 *     1 uniform expert per TG, 0 cross-expert barriers, writes weighted H_128*sv*rw to y[route*N + col]!)
 *   - accumulate in {0,1}: In-TG reduction across top_k experts -> y[m*N + col]. */
kernel void be_m_exl3_moe_down_prerot_m1(
    device const uint8_t *down_base [[buffer(0)]],
    device const float *x_rot_d [[buffer(1)]],
    device const uint8_t *sv_base [[buffer(2)]],
    device const int *topk_ids [[buffer(3)]],
    device const float *topk_weights [[buffer(4)]],
    device const ulong *expert_trellis_offs [[buffer(5)]],
    device const ulong *svh_offs [[buffer(6)]],
    device const ulong *cb_offs [[buffer(7)]],
    device float *y [[buffer(8)]],
    constant Exl3MoeDownP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    const uint blk128 = tgid.x;
    if (blk128 * 8u >= p.tn) return;

    threadgroup float s_red[4 * 128]; /* 2,048 B <= 8 KiB GOLD (0 BC, 0 K-loop barriers!) */
    const uint sg_n = sg & 7u;
    const uint eg   = sg >> 3u;
    const uint n_eg = min(4u, max(1u, nsg >> 3u));
    const uint tc0 = lane >> 2u;
    const uint k_off = (lane & 3u) << 1u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint tile_n = blk128 * 8u + sg_n;
    const bool tn_ok = (tile_n < p.tn);

    if (p.accumulate == 2u) {
        const uint route = tgid.y;
        if (route >= p.M * p.top_k) return;
        const int eid_i = topk_ids[route];
        const bool e_ok = (eid_i >= 0) && (uint(eid_i) < p.E);
        if (!e_ok) {
            if (sg == 0u) {
                uint base = blk128 * 128u + off4;
                device float *dst = y + ulong(route) * p.N;
                if (base + 3u < p.N) *(device float4 *)(dst + base) = float4(0.0f);
                else {
                    if (base + 0u < p.N) dst[base + 0u] = 0.0f;
                    if (base + 1u < p.N) dst[base + 1u] = 0.0f;
                    if (base + 2u < p.N) dst[base + 2u] = 0.0f;
                }
            }
            return;
        }
        const uint eid = uint(eid_i);
        uint b2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
        uint vr = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
        if (FC_BITS2 == 0u && p.has_per_expert_cb != 0u) {
            ulong me = cb_offs[eid];
            if ((me & 0xFFul) != 0ul) b2 = uint(me & 0xFFul);
        }
        if (FC_VARIANT == 255u && p.has_per_expert_cb != 0u) {
            ulong me = cb_offs[eid];
            if (((me >> 8u) & 0xFFul) != 0xFFul) vr = uint((me >> 8u) & 0xFFul);
        }
        device const uint8_t *w_e  = down_base + ((p.use_offset_table != 0u) ? expert_trellis_offs[eid] : (ulong(eid) * p.trellis_stride_bytes));
        device const uint8_t *sv_e = sv_base   + ((p.use_offset_table != 0u) ? svh_offs[eid] : (ulong(eid) * p.sv_stride_bytes));
        const uint n_bytes = b2 * 16u;
        const ulong tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * n_bytes) : ulong(n_bytes);
        const ulong tns = (p.layout_k_major != 0u) ? ulong(n_bytes) : (ulong(p.tk) * n_bytes);
        device const uint8_t *tp = w_e + ulong(tn_ok ? tile_n : 0u) * tns;
        const bool al4 = ((uintptr_t(w_e) & 3UL) == 0UL);
        device const float *xr = x_rot_d + ulong(route) * p.K + k_off;
        float a0 = 0.0f, a1 = 0.0f;
        if (tn_ok) {
            float2 av = exl3_dot_prerot_alu_dispatch(tp, tks, al4, xr, p.tk, eg, n_eg, b2, vr, lane, prev_lane);
            a0 = av.x; a1 = av.y;
        }
        a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
        a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
        if ((lane & 3u) == 0u) {
            uint i0 = sg_n * 16u + tc0, i1 = i0 + 8u;
            s_red[eg * 128u + (i0 ^ (i0 >> 5u))] = tn_ok ? a0 : 0.0f;
            s_red[eg * 128u + (i1 ^ (i1 >> 5u))] = tn_ok ? a1 : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
            uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
            float4 yv(s_red[s0], s_red[s1], s_red[s2], s_red[s3]);
            for (uint ks = 1u; ks < n_eg; ++ks) {
                threadgroup const float *sr = s_red + ks * 128u;
                yv += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
            }
            const float rw = topk_weights[route] * p.routed_scale;
            const uint base = blk128 * 128u + off4;
            float4 r4 = (exl3_fwht128_f4(yv, lane) * (exl3_load_side4_typed(sv_e, base, p.sv_dtype, p.N_pad) * p.sv_scale)) * rw;
            device float *dst = y + ulong(route) * p.N;
            if (base + 3u < p.N) *(device float4 *)(dst + base) = r4;
            else {
                if (base + 0u < p.N) dst[base + 0u] = r4.x;
                if (base + 1u < p.N) dst[base + 1u] = r4.y;
                if (base + 2u < p.N) dst[base + 2u] = r4.z;
            }
        }
        return;
    }

    const uint m = tgid.y;
    if (m >= p.M) return;

    float4 acc_out = float4(0.0f);

    for (uint ki0 = 0u; ki0 < p.top_k; ki0 += n_eg) {
        const uint ki = ki0 + eg;
        const uint slot = m * p.top_k + min(ki, p.top_k - 1u);
        const int eid_i = (ki < p.top_k) ? topk_ids[slot] : -1;
        const bool e_ok = (ki < p.top_k) && (eid_i >= 0) && (uint(eid_i) < p.E);
        const uint eid = e_ok ? uint(eid_i) : 0u;

        uint b2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
        uint vr = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
        if (FC_BITS2 == 0u && p.has_per_expert_cb != 0u && e_ok) {
            ulong me = cb_offs[eid];
            if ((me & 0xFFul) != 0ul) b2 = uint(me & 0xFFul);
        }
        if (FC_VARIANT == 255u && p.has_per_expert_cb != 0u && e_ok) {
            ulong me = cb_offs[eid];
            if (((me >> 8u) & 0xFFul) != 0xFFul) vr = uint((me >> 8u) & 0xFFul);
        }

        device const uint8_t *w_e = down_base + ((p.use_offset_table != 0u) ? expert_trellis_offs[eid] : (ulong(eid) * p.trellis_stride_bytes));
        const uint n_bytes = b2 * 16u;
        const ulong tks = (p.layout_k_major != 0u) ? (ulong(p.tn) * n_bytes) : ulong(n_bytes);
        const ulong tns = (p.layout_k_major != 0u) ? ulong(n_bytes) : (ulong(p.tk) * n_bytes);
        device const uint8_t *tp = w_e + ulong(tn_ok ? tile_n : 0u) * tns;
        const bool al4 = ((uintptr_t(w_e) & 3UL) == 0UL);
        device const float *xr = x_rot_d + ulong(slot) * p.K + k_off;
        float a0 = 0.0f, a1 = 0.0f;

        if (e_ok && tn_ok) {
            float2 av = exl3_dot_prerot_alu_dispatch(tp, tks, al4, xr, p.tk, 0u, 1u, b2, vr, lane, prev_lane);
            a0 = av.x; a1 = av.y;
        }

        a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
        a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);

        if ((lane & 3u) == 0u) {
            uint i0 = sg_n * 16u + tc0, i1 = i0 + 8u;
            s_red[eg * 128u + (i0 ^ (i0 >> 5u))] = (e_ok && tn_ok) ? a0 : 0.0f;
            s_red[eg * 128u + (i1 ^ (i1 >> 5u))] = (e_ok && tn_ok) ? a1 : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < n_eg) {
            const uint ki_o = ki0 + sg;
            float4 r4 = float4(0.0f);
            if (ki_o < p.top_k) {
                const uint sl_o = m * p.top_k + ki_o;
                const int eo_i = topk_ids[sl_o];
                if (eo_i >= 0 && uint(eo_i) < p.E) {
                    const uint e_o = uint(eo_i);
                    const float rw_o = topk_weights[sl_o] * p.routed_scale;
                    device const uint8_t *sv_o = sv_base + ((p.use_offset_table != 0u) ? svh_offs[e_o] : (ulong(e_o) * p.sv_stride_bytes));
                    uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
                    uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
                    threadgroup const float *sr = s_red + sg * 128u;
                    float4 yv(sr[s0], sr[s1], sr[s2], sr[s3]);
                    uint base = blk128 * 128u + off4;
                    r4 = (exl3_fwht128_f4(yv, lane) * (exl3_load_side4_typed(sv_o, base, p.sv_dtype, p.N_pad) * p.sv_scale)) * rw_o;
                }
            }
            if (n_eg == 1u) {
                acc_out += r4;
            } else {
                uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
                uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
                threadgroup float *sw_out = s_red + sg * 128u;
                sw_out[s0] = r4.x; sw_out[s1] = r4.y; sw_out[s2] = r4.z; sw_out[s3] = r4.w;
            }
        }
        if (n_eg > 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
                uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
                for (uint j = 0u; j < n_eg; ++j) {
                    threadgroup const float *sr = s_red + j * 128u;
                    acc_out += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
                }
            }
        }
        if (ki0 + n_eg < p.top_k) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg == 0u) {
        uint base = blk128 * 128u + off4;
        device float *dst = y + ulong(m) * p.N;
        if (p.accumulate != 0u) {
            if (base + 3u < p.N) *(device float4 *)(dst + base) += acc_out;
            else {
                if (base + 0u < p.N) dst[base + 0u] += acc_out.x;
                if (base + 1u < p.N) dst[base + 1u] += acc_out.y;
                if (base + 2u < p.N) dst[base + 2u] += acc_out.z;
            }
        } else if (base + 3u < p.N) {
            *(device float4 *)(dst + base) = acc_out;
        } else {
            if (base + 0u < p.N) dst[base + 0u] = acc_out.x;
            if (base + 1u < p.N) dst[base + 1u] = acc_out.y;
            if (base + 2u < p.N) dst[base + 2u] = acc_out.z;
        }
    }
}

/* Wave 26E-6: Zero-K-Barrier Pre-Rotated Split-K Dense EXL3 M=1 GEMV (2,048 B GOLD, 0 BC, 0 WAR!)
 *   - Eliminates 256x..1010x redundant FWHT-128 & K-loop barriers on wq_b/wo_b/lm_head/wq_a/wkv/sh_w2!
 *   - split_k == 1: fuses H_128*sv + bias directly into y_out (and optional BF16 via RNE ushort4)!
 *   - split_k > 1:  saturates all 40 cores on narrow N (wkv N=512 -> 32 TGs, wq_a N=1280 -> 40 TGs!) */
struct Exl3DensePrerotP {
    uint K;
    uint N;
    uint N_pad;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint split_k;
    uint has_bias;
    uint out_mode; /* 0=F32, 1=BF16, 2=F32+BF16 (used when split_k == 1) */
    float sv_scale;
    uint _pad0;
};
kernel void be_m_exl3_dense_prerot_m1(
    device const uint *trellis_u32 [[buffer(0)]],
    device const float *x_h [[buffer(1)]],
    device const float *sv_vec [[buffer(2)]],
    device const float *bias_vec [[buffer(3)]],
    device float *y_f32 [[buffer(4)]],
    device ushort *y_bf16 [[buffer(5)]],
    constant Exl3DensePrerotP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    const uint blk128 = tgid.x, kp = tgid.y;
    if (blk128 * 8u >= p.tn || kp >= p.split_k) return;

    threadgroup float s_red[4 * 128]; /* 2,048 B GOLD (0 BC, 0 K-loop barriers!) */
    const uint bits2   = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_bytes = bits2 * 16u;
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = min(4u, max(1u, nsg >> 3u));
    const uint tc0 = lane >> 2u;
    const uint k_off = (lane & 3u) << 1u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;

    const uint tile_n = blk128 * 8u + sg_n;
    const bool tn_ok = (tile_n < p.tn);
    device const uint8_t *tp = ((device const uint8_t *)trellis_u32) + ulong(tn_ok ? tile_n : 0u) * ulong(p.tk) * n_bytes;
    device const float *xr = x_h + k_off;

    const uint t_chunk = (p.tk + p.split_k - 1u) / p.split_k;
    const uint t0 = kp * t_chunk;
    const uint t1 = min(p.tk, t0 + t_chunk);

    float a0 = 0.0f, a1 = 0.0f;
    if (tn_ok && t0 < t1) {
        float2 av = exl3_dot_prerot_alu_dispatch(tp, ulong(n_bytes), true, xr, t1, t0 + sg_k, k_slices,
                                                 bits2, variant, lane, prev_lane);
        a0 = av.x; a1 = av.y;
    }

    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);

    if ((lane & 3u) == 0u) {
        uint i0 = sg_n * 16u + tc0, i1 = i0 + 8u;
        s_red[sg_k * 128u + (i0 ^ (i0 >> 5u))] = tn_ok ? a0 : 0.0f;
        s_red[sg_k * 128u + (i1 ^ (i1 >> 5u))] = tn_ok ? a1 : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        float4 yv(s_red[s0], s_red[s1], s_red[s2], s_red[s3]);
        for (uint ks = 1u; ks < k_slices; ++ks) {
            threadgroup const float *sr = s_red + ks * 128u;
            yv += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
        }
        const uint base = blk128 * 128u + off4;
        if (p.split_k > 1u) {
            *(device float4 *)(y_f32 + ulong(kp) * p.N_pad + base) = yv;
            return;
        }
        float4 r4 = exl3_fwht128_f4(yv, lane) * ((*(device const float4 *)(sv_vec + base)) * p.sv_scale);
        if (p.has_bias != 0u) {
            if (base + 0u < p.N) r4.x += bias_vec[base + 0u];
            if (base + 1u < p.N) r4.y += bias_vec[base + 1u];
            if (base + 2u < p.N) r4.z += bias_vec[base + 2u];
            if (base + 3u < p.N) r4.w += bias_vec[base + 3u];
        }
        if (p.out_mode == 0u || p.out_mode == 2u) {
            if (base + 3u < p.N) *(device float4 *)(y_f32 + base) = r4;
            else {
                if (base + 0u < p.N) y_f32[base + 0u] = r4.x;
                if (base + 1u < p.N) y_f32[base + 1u] = r4.y;
                if (base + 2u < p.N) y_f32[base + 2u] = r4.z;
            }
        }
        if (p.out_mode == 1u || p.out_mode == 2u) {
            ushort4 b4(exl3_f32_to_bf16_rne(r4.x), exl3_f32_to_bf16_rne(r4.y),
                       exl3_f32_to_bf16_rne(r4.z), exl3_f32_to_bf16_rne(r4.w));
            if (base + 3u < p.N) *(device ushort4 *)(y_bf16 + base) = b4;
            else {
                if (base + 0u < p.N) y_bf16[base + 0u] = b4.x;
                if (base + 1u < p.N) y_bf16[base + 1u] = b4.y;
                if (base + 2u < p.N) y_bf16[base + 2u] = b4.z;
            }
        }
    }
}

/* Wave 26E-7: 0-SRAM Split-K Reduce + H_128 * sv (+ optional BF16 RNE) Epilogue (0 B TG GOLD!) */
kernel void be_m_exl3_splitk_out_m1(
    device const float *y_part [[buffer(0)]],
    device const float *sv_vec [[buffer(1)]],
    device const float *bias_vec [[buffer(2)]],
    device float *y_f32 [[buffer(3)]],
    device ushort *y_bf16 [[buffer(4)]],
    constant Exl3DensePrerotP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint blk128 = tgid;
    if (blk128 * 128u >= p.N_pad) return;
    const uint base = blk128 * 128u + lane * 4u;
    float4 yv = float4(0.0f);
    for (uint kp = 0u; kp < p.split_k; ++kp) {
        yv += *(device const float4 *)(y_part + ulong(kp) * p.N_pad + base);
    }
    float4 r4 = exl3_fwht128_f4(yv, lane) * ((*(device const float4 *)(sv_vec + base)) * p.sv_scale);
    if (p.has_bias != 0u) {
        if (base + 0u < p.N) r4.x += bias_vec[base + 0u];
        if (base + 1u < p.N) r4.y += bias_vec[base + 1u];
        if (base + 2u < p.N) r4.z += bias_vec[base + 2u];
        if (base + 3u < p.N) r4.w += bias_vec[base + 3u];
    }
    if (p.out_mode == 0u || p.out_mode == 2u) {
        if (base + 3u < p.N) *(device float4 *)(y_f32 + base) = r4;
        else {
            if (base + 0u < p.N) y_f32[base + 0u] = r4.x;
            if (base + 1u < p.N) y_f32[base + 1u] = r4.y;
            if (base + 2u < p.N) y_f32[base + 2u] = r4.z;
        }
    }
    if (p.out_mode == 1u || p.out_mode == 2u) {
        ushort4 b4(exl3_f32_to_bf16_rne(r4.x), exl3_f32_to_bf16_rne(r4.y),
                   exl3_f32_to_bf16_rne(r4.z), exl3_f32_to_bf16_rne(r4.w));
        if (base + 3u < p.N) *(device ushort4 *)(y_bf16 + base) = b4;
        else {
            if (base + 0u < p.N) y_bf16[base + 0u] = b4.x;
            if (base + 1u < p.N) y_bf16[base + 1u] = b4.y;
            if (base + 2u < p.N) y_bf16[base + 2u] = b4.z;
        }
    }
}

/* Wave 26E-4: 0-SRAM Sorted MoE Pre-Rotator -> FP32 (for M3.2 / BE_EMULATE_NO_NAX=1 h8x8 prefill!) */
struct Exl3RotF32SortedP {
    uint routes;
    uint K;
    uint E;
    uint in_rows;
    uint in_div;
    uint use_src_idx;
    uint su_dtype;
    uint use_offset_table;
    ulong su_stride_bytes;
    float in_scale;
};
kernel void be_m_exl3_rot_f32_sorted(
    device const float *x [[buffer(0)]],
    device const uint8_t *su_base [[buffer(1)]],
    device const int *sorted_expert_ids [[buffer(2)]],
    device const uint *sorted_tok_ids [[buffer(3)]],
    device const ulong *suh_offs [[buffer(4)]],
    device float *xh [[buffer(5)]],
    constant Exl3RotF32SortedP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x, row = tgid.y;
    if (blk * 128u >= p.K || row >= p.routes) return;
    const uint base = blk * 128u + lane * 4u;
    const int ei = sorted_expert_ids[row];
    device float *dst = xh + ulong(row) * p.K + base;
    if (ei < 0 || uint(ei) >= p.E) {
        *(device float4 *)dst = float4(0.0f);
        return;
    }
    const uint eid = uint(ei);
    uint src_row = row;
    if (p.use_src_idx != 0u) {
        src_row = sorted_tok_ids[row] / max(1u, p.in_div);
        if (src_row >= p.in_rows) { *(device float4 *)dst = float4(0.0f); return; }
    }
    device const uint8_t *su_e = su_base + ((p.use_offset_table != 0u) ? suh_offs[eid] : (ulong(eid) * p.su_stride_bytes));
    float4 xv = *(device const float4 *)(x + ulong(src_row) * p.K + base);
    float4 hv = exl3_fwht128_f4((xv * p.in_scale) * exl3_load_side4_typed(su_e, base, p.su_dtype, p.K), lane);
    *(device float4 *)dst = hv;
}

/* Wave 26E-5: Fused Grouped EXL3 wo_a (o_grp x [o_lora, grp_in]) Direct BF16->F32 M=1..8 GEMV!
 *   - Eliminates p_o_tr_in + 8 separate low-occupancy launches + p_o_tr_out (10 dispatches -> 1!)
 *   - Grid: (o_lora / 128, o_grp, M), TG: 512 threads (16 SGs), 8,192 B GOLD, 0 BC, 0 WAR! */
struct Exl3OGrpP {
    uint M;
    uint o_grp;
    uint o_lora;
    uint grp_in;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    ulong tr_grp_stride_u32;
    float sv_scale;
};
/* Wave 26E-5a: 0-SRAM Grouped BF16 -> H_128(x * su) Pre-Rotator for wo_a (256 TGs x 32 thr, 0 B GOLD!) */
kernel void be_m_exl3_ogrp_prerot_bf16(
    device const bfloat *x_bf [[buffer(0)]],
    device const float *su_grp [[buffer(1)]],
    device float *xh_grp [[buffer(2)]],
    constant Exl3OGrpP &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x, g = tgid.y, m = tgid.z;
    if (blk * 128u >= p.grp_in || g >= p.o_grp || m >= p.M) return;
    const uint base = blk * 128u + lane * 4u;
    const ulong off_x = ulong(m * p.o_grp + g) * p.grp_in + base;
    bfloat4 xb4 = *(device const bfloat4 *)(x_bf + off_x);
    float4 xv = float4(float(xb4.x), float(xb4.y), float(xb4.z), float(xb4.w)) *
                (*(device const float4 *)(su_grp + ulong(g) * p.grp_in + base));
    *(device float4 *)(xh_grp + off_x) = exl3_fwht128_f4(xv * 0.08838834764831844f, lane);
}

/* Wave 26E-5b: Zero-K-Barrier Pre-Rotated Grouped EXL3 wo_a M=1..8 GEMV (2,048 B GOLD, 0 BC, 480 GB/s!) */
kernel void be_m_exl3_ogrp_gemv_m1(
    device const uint *trellis_grp [[buffer(0)]],
    device const float *xh_grp [[buffer(1)]],
    device const float *sv_grp [[buffer(2)]],
    device float *y_f32 [[buffer(3)]],
    constant Exl3OGrpP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    const uint blk128 = tgid.x, g = tgid.y, m = tgid.z;
    if (blk128 * 8u >= p.tn || g >= p.o_grp || m >= p.M) return;

    threadgroup float s_red[4 * 128]; /* 2,048 B GOLD (0 BC, 0 K-loop barriers!) */
    const uint bits2 = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_bytes = bits2 * 16u;
    const uint tc0 = lane >> 2u;
    const uint k_off = (lane & 3u) << 1u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const uint off4 = lane * 4u;
    const uint qtr = lane >> 3u;
    const uint sg_n = sg & 7u;
    const uint sg_k = sg >> 3u;
    const uint k_slices = min(4u, max(1u, nsg >> 3u));

    const uint tile_n = blk128 * 8u + sg_n;
    const bool tn_ok = (tile_n < p.tn);
    device const uint8_t *tp = ((device const uint8_t *)(trellis_grp + ulong(g) * p.tr_grp_stride_u32)) +
                               ulong(tn_ok ? tile_n : 0u) * ulong(p.tk) * n_bytes;
    device const float *xr = xh_grp + ulong(m * p.o_grp + g) * p.grp_in + k_off;
    device const float *sv_v = sv_grp + ulong(g) * p.o_lora;

    float a0 = 0.0f, a1 = 0.0f;
    if (tn_ok) {
        float2 av = exl3_dot_prerot_alu_dispatch(tp, ulong(n_bytes), true, xr, p.tk, sg_k, k_slices,
                                                 bits2, variant, lane, prev_lane);
        a0 = av.x; a1 = av.y;
    }

    a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);

    if ((lane & 3u) == 0u) {
        uint i0 = sg_n * 16u + tc0, i1 = i0 + 8u;
        s_red[sg_k * 128u + (i0 ^ (i0 >> 5u))] = tn_ok ? a0 : 0.0f;
        s_red[sg_k * 128u + (i1 ^ (i1 >> 5u))] = tn_ok ? a1 : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint s0 = (off4 + 0u) ^ qtr, s1 = (off4 + 1u) ^ qtr;
        uint s2 = (off4 + 2u) ^ qtr, s3 = (off4 + 3u) ^ qtr;
        float4 yv = float4(s_red[s0], s_red[s1], s_red[s2], s_red[s3]);
        for (uint ks = 1u; ks < k_slices; ++ks) {
            threadgroup const float *sr = s_red + ks * 128u;
            yv += float4(sr[s0], sr[s1], sr[s2], sr[s3]);
        }
        uint base = blk128 * 128u + off4;
        float4 hv = exl3_fwht128_f4(yv, lane);
        float4 sv4 = (*(device const float4 *)(sv_v + base)) * p.sv_scale;
        device float *dst = y_f32 + ulong(m * p.o_grp + g) * p.o_lora;
        *(device float4 *)(dst + base) = hv * sv4;
    }
}
)MSL";

/* Wave 12C: Direct 1-Launch TG-Staged Coalesced EXL3 INT8 NAX (M5 Metal 4.0)
 *   - 4.0 KiB TG SRAM (sW[64][64]), ZERO b_nax_w DRAM write/read roundtrip!
 *   - Unpacks 4x4 trellis tiles (64 rows x 64 K) directly into sW int8 -> hardware matmul2d(64, 64, 64) int8xint8->int32! */
static const char *kMetalExl3NaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint FC_BITS2   [[function_constant(0)]];
constant uint FC_VARIANT [[function_constant(1)]];

inline float exl3_nax_decode_code(uint state, uint variant) {
    if (variant == 2u) {
        uint p = state * 0x83dcd12du;
        uint s2 = (p & 0x00ff00ffu) + ((p >> 8u) & 0x00ff00ffu);
        uint s = (s2 + (s2 >> 16u)) & 0x3ffu;
        return float(half(fma(float(s), 0.00676727294921875f, -3.453125f)));
    }
    uint p = (variant == 0u) ? (state * 89226354u + 64248484u) : (state * 0xcbac1fedu);
    uint h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h2 = as_type<half2>(h);
    return float(half(float(h2.x) + float(h2.y)));
}

inline int8_t exl3_nax_decode_code_i8(uint state, uint variant) {
    if (variant == 2u) {
        /* Bit-exact integer mul1 INT8 (0 diffs vs rint(fma(s, 0.24869728, -126.90234)) for all s in 0..1020!) */
        uint h = state * 0x83dcd12du;
        uint s1 = (h & 0x00ff00ffu) + ((h >> 8u) & 0x00ff00ffu);
        int s = int((s1 + (s1 >> 16u)) & 0x3ffu);
        return int8_t((s * 130389 - 66271232) >> 19);
    }
    /* Exact fixed-scale for mcg / 3inst: |h2.x + h2.y| <= 3.998046875 -> * 31.75f in [-126.94, +126.94] (no clamp needed!) */
    uint p = (variant == 0u) ? (state * 89226354u + 64248484u) : (state * 0xcbac1fedu);
    uint h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h2 = as_type<half2>(h);
    return int8_t(rint((float(h2.x) + float(h2.y)) * 31.75f));
}

inline uint exl3_nax_win_state(uint u0, uint u1, uint u2, uint u3, uint rel_bit, uint bits2) {
    uint seg = rel_bit >> 5u;
    uint sh  = rel_bit & 31u;
    uint hi, lo;
    if (bits2 <= 10u) {
        hi = (seg == 0u) ? u0 : ((seg == 1u) ? u1 : u2);
        lo = (seg == 0u) ? u1 : u2;
    } else {
        hi = (seg == 0u) ? u0 : ((seg == 1u) ? u1 : ((seg == 2u) ? u2 : u3));
        lo = (seg == 0u) ? u1 : ((seg == 1u) ? u2 : u3);
    }
    uint w = (hi << sh) | ((sh != 0u) ? (lo >> (32u - sh)) : 0u);
    return w >> 16u;
}

struct Exl3NaxI8P { uint M; uint K; uint N_pad; uint tk; uint tn; uint bits2; uint variant; };
kernel void be_m5_qmm_exl3_i8_nax(
    device const uint *trellis_u32 [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device const float *x_sc [[buffer(2)]],
    device float *y_h [[buffer(3)]],
    constant Exl3NaxI8P &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tn_base = tgid.x * 4u, y_row = tgid.y * 64u;
    if (tn_base >= p.tn || y_row >= p.M) return;
    uint rows = min(64u, p.M - y_row);
    uint tn_tile = tn_base + sg;
    bool tn_ok = (tn_tile < p.tn);
    uint cols = min(64u, (p.tn - tn_base) * 16u);

    threadgroup int8_t sW[4096] __attribute__((aligned(16))); /* 2 x [64 x 32] = 4.0 KiB! */

    const uint bits2   = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    const uint n_u32   = bits2 * 4u;
    const uint ring_bits = bits2 * 128u;
    const uint k_off = (lane & 3u) << 1u;
    const uint tc0   = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);
    const float kBound = 4.5f;
    const float kInv   = 127.0f / kBound;
    const float kScale = kBound * (1.0f / 127.0f);

    const uint _end0 = ((lane * 8u + 1u) * bits2) >> 1u;
    const uint _st0  = (_end0 >= 16u) ? (_end0 - 16u) : (_end0 + ring_bits - 16u);
    const uint _w0   = _st0 >> 5u;
    const uint _b0   = _st0 & 31u;
    const uint _w1   = (_w0 + 1u < n_u32) ? (_w0 + 1u) : 0u;
    const uint _w2   = (_w1 + 1u < n_u32) ? (_w1 + 1u) : 0u;
    const uint _w3   = (_w2 + 1u < n_u32) ? (_w2 + 1u) : 0u;
    const uint _d0   = 0u;
    const uint _d1   = ((2u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d2   = ((3u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d3   = ((4u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d4   = ((5u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d5   = ((6u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d6   = ((7u * bits2) >> 1u) - (bits2 >> 1u);
    const uint _d7   = ((8u * bits2) >> 1u) - (bits2 >> 1u);

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta_t = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using tw_t = tensor<threadgroup int8_t, extents<int, 32, 64>, tensor_inline>;
    auto ct = op.template get_destination_cooperative_tensor<ta_t, tw_t, int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) ct[i] = 0;

    uint r0 = sg * 16u + tc0, r1 = r0 + 8u;
    for (uint tk0 = 0u; tk0 < p.tk; tk0 += 4u) {
        #pragma clang loop unroll(full)
        for (uint kt = 0u; kt < 4u; ++kt) {
            uint t = tk0 + kt;
            uint half_off = (kt >> 1u) * 2048u;
            uint cbase = (kt & 1u) * 16u + k_off;
            threadgroup int8_t *w0_row = sW + half_off + r0 * 32u + cbase;
            threadgroup int8_t *w1_row = sW + half_off + r1 * 32u + cbase;
            if (tn_ok && t < p.tk) {
                device const uint *pk = trellis_u32 + (ulong(tn_tile) * p.tk + t) * n_u32;
                int8_t q0, q1, q2, q3, q4, q5, q6, q7;
                if (bits2 == 8u) {
                    uint wc = pk[lane], wp = simd_shuffle(wc, prev_lane);
                    q0 = int8_t(clamp(int(rint(exl3_nax_decode_code(((wp << 20u) | (wc >> 12u)) >> 16u, variant) * kInv)), -127, 127));
                    q1 = int8_t(clamp(int(rint(exl3_nax_decode_code(((wp << 24u) | (wc >> 8u))  >> 16u, variant) * kInv)), -127, 127));
                    q2 = int8_t(clamp(int(rint(exl3_nax_decode_code(((wp << 28u) | (wc >> 4u))  >> 16u, variant) * kInv)), -127, 127));
                    q3 = int8_t(clamp(int(rint(exl3_nax_decode_code(wc >> 16u, variant) * kInv)), -127, 127));
                    q4 = int8_t(clamp(int(rint(exl3_nax_decode_code((wc >> 12u) & 0xFFFFu, variant) * kInv)), -127, 127));
                    q5 = int8_t(clamp(int(rint(exl3_nax_decode_code((wc >> 8u)  & 0xFFFFu, variant) * kInv)), -127, 127));
                    q6 = int8_t(clamp(int(rint(exl3_nax_decode_code((wc >> 4u)  & 0xFFFFu, variant) * kInv)), -127, 127));
                    q7 = int8_t(clamp(int(rint(exl3_nax_decode_code(wc & 0xFFFFu, variant) * kInv)), -127, 127));
                } else {
                    uint u0, u1;
                    if (_w1 == _w0 + 1u && ((uintptr_t(pk + _w0) & 7UL) == 0UL)) {
                        uint2 u01 = *(device const uint2 *)(pk + _w0);
                        u0 = u01.x; u1 = u01.y;
                    } else {
                        u0 = pk[_w0]; u1 = pk[_w1];
                    }
                    uint u2 = pk[_w2];
                    uint u3 = (bits2 > 10u) ? pk[_w3] : 0u;
                    q0 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d0, bits2), variant) * kInv)), -127, 127));
                    q1 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d1, bits2), variant) * kInv)), -127, 127));
                    q2 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d2, bits2), variant) * kInv)), -127, 127));
                    q3 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d3, bits2), variant) * kInv)), -127, 127));
                    q4 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d4, bits2), variant) * kInv)), -127, 127));
                    q5 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d5, bits2), variant) * kInv)), -127, 127));
                    q6 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d6, bits2), variant) * kInv)), -127, 127));
                    q7 = int8_t(clamp(int(rint(exl3_nax_decode_code(exl3_nax_win_state(u0, u1, u2, u3, _b0 + _d7, bits2), variant) * kInv)), -127, 127));
                }
                w0_row[0u] = q0; w0_row[1u] = q1; w0_row[8u] = q2; w0_row[9u] = q3;
                w1_row[0u] = q4; w1_row[1u] = q5; w1_row[8u] = q6; w1_row[9u] = q7;
            } else {
                w0_row[0u] = 0; w0_row[1u] = 0; w0_row[8u] = 0; w0_row[9u] = 0;
                w1_row[0u] = 0; w1_row[1u] = 0; w1_row[8u] = 0; w1_row[9u] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int sub = 0; sub < 2; ++sub) {
            uint k_sub = tk0 * 16u + uint(sub) * 32u;
            if (k_sub < p.K) {
                uint k_cnt = min(32u, p.K - k_sub);
                ta_t tA(x_i8 + ulong(y_row) * p.K + k_sub, dextents<int, 2>(int(k_cnt), int(rows)), array<int, 2>{1, int(p.K)});
                tw_t tW(sW + uint(sub) * 2048u, extents<int, 32, 64>());
                op.run(tA, tW, ct);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint y_col = tn_base * 16u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = y_col + lc;
                y_h[ulong(gm) * p.N_pad + gn] = float(ct[i]) * (x_sc[gm] * kScale);
            }
        }
    }
}

/* ============================================================================
 * Wave 20A Metal 4.0 M5 NAX Direct-Register EXL3 Prefill Suite (100% GOLD!):
 *   - ZERO exl3_deq_row_i8 DRAM write/read materialization!
 *   - ZERO get_left_input_cooperative_tensor (100% M5 silicon deterministic!)
 *   - Double-buffered 0-BC Wsh[2 * 64 * 48] = 6,144 B (GOLD <= 8 KiB!)
 *   - Coalesced 32-bit uint SIMD-swapped stores + register-prefetched trellis loads
 *   - Q_MUL1 = 36.75f (exact SWAR FMA) & Q_MCG = 31.75f (99.9%+ INT8 dynamic range!)
 *   1. be_m5_exl3_rot_q8                   : Dense su + H_128 + INT8 quant (64 B GOLD)
 *   2. be_m5_exl3_rot_q8_sorted            : MoE sorted su[e] + H_128 + INT8 quant (64 B GOLD)
 *   3. be_m5_exl3_prefill_i8_nax_bm64      : Dense 64x64x32 sg4 direct-register NAX (6 KiB GOLD)
 *   4. be_m5_exl3_prefill_i8_nax_bm128     : Dense 128x64x32 sg8 1-tile/SG NAX (6 KiB GOLD, 62+ TF!)
 *   5. be_m5_exl3_sorted_prefill_i8_nax_m32: Sorted MoE 32x64x32 sg4 NAX (6 KiB GOLD)
 *   6. be_m5_exl3_sorted_prefill_i8_nax_m64: Sorted MoE 64x64x32 sg4 NAX (6 KiB GOLD)
 * ============================================================================ */

inline float4 exl3_nax_fwht128_f4(float4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    float v0 = a0 + a2, v1 = a1 + a3, v2 = a0 - a2, v3 = a1 - a3;
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        float o0 = simd_shuffle_xor(v0, st), o1 = simd_shuffle_xor(v1, st);
        float o2 = simd_shuffle_xor(v2, st), o3 = simd_shuffle_xor(v3, st);
        bool hi = (lane & uint(st)) != 0u;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    return float4(v0, v1, v2, v3);
}

inline float4 exl3_nax_load_side4(device const uint8_t *base, uint idx, uint dtype, uint lim) {
    if (dtype == 2u) {
        device const ushort *sp = (device const ushort *)base;
        uint w = uint(sp[idx >> 4u]);
        uint sh = idx & 15u;
        return float4(
            (idx + 0u < lim) ? (((w >> (sh + 0u)) & 1u) ? -1.0f : 1.0f) : 0.0f,
            (idx + 1u < lim) ? (((w >> (sh + 1u)) & 1u) ? -1.0f : 1.0f) : 0.0f,
            (idx + 2u < lim) ? (((w >> (sh + 2u)) & 1u) ? -1.0f : 1.0f) : 0.0f,
            (idx + 3u < lim) ? (((w >> (sh + 3u)) & 1u) ? -1.0f : 1.0f) : 0.0f);
    }
    if (dtype == 1u) {
        device const half *hp = (device const half *)base;
        if (idx + 3u < lim) {
            packed_half4 h4 = *(device const packed_half4 *)(hp + idx);
            return float4(float(h4.x), float(h4.y), float(h4.z), float(h4.w));
        }
        float4 r = float4(0.0f);
        if (idx + 0u < lim) r.x = float(hp[idx + 0u]);
        if (idx + 1u < lim) r.y = float(hp[idx + 1u]);
        if (idx + 2u < lim) r.z = float(hp[idx + 2u]);
        return r;
    }
    device const float *fp = (device const float *)base;
    if (idx + 3u < lim) return *(device const float4 *)(fp + idx);
    float4 r = float4(0.0f);
    if (idx + 0u < lim) r.x = fp[idx + 0u];
    if (idx + 1u < lim) r.y = fp[idx + 1u];
    if (idx + 2u < lim) r.z = fp[idx + 2u];
    return r;
}

inline __attribute__((always_inline)) uint exl3_nax_rd_u32(device const uint8_t *base, uint word_idx, bool aligned4) {
    if (aligned4) return ((device const uint *)base)[word_idx];
    packed_ushort2 v = *(device const packed_ushort2 *)(base + ulong(word_idx) * 4u);
    return as_type<uint>(ushort2(v));
}

#define EXL3_NAX_HOIST_WIN(LANE, BITS2) \
    const uint _n_u32 = (BITS2) * 4u; \
    const uint _ring_bits = (BITS2) * 128u; \
    const uint _end0 = (((LANE) * 8u + 1u) * (BITS2)) >> 1u; \
    const uint _st0  = (_end0 >= 16u) ? (_end0 - 16u) : (_end0 + _ring_bits - 16u); \
    const uint w0 = _st0 >> 5u; \
    const uint b0 = _st0 & 31u; \
    const uint w1 = (w0 + 1u < _n_u32) ? (w0 + 1u) : 0u; \
    const uint w2 = (w1 + 1u < _n_u32) ? (w1 + 1u) : 0u; \
    const uint w3 = (w2 + 1u < _n_u32) ? (w2 + 1u) : 0u; \
    const uint d0 = 0u; \
    const uint d1 = ((2u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint d2 = ((3u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint d3 = ((4u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint d4 = ((5u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint d5 = ((6u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint d6 = ((7u * (BITS2)) >> 1u) - ((BITS2) >> 1u); \
    const uint d7 = ((8u * (BITS2)) >> 1u) - ((BITS2) >> 1u)

inline __attribute__((always_inline)) uint4 exl3_nax_fetch_tile_regs(
    device const uint8_t *pk, bool valid, bool aligned4,
    uint bits2, uint lane, uint n_u32, uint w0, uint w1, uint w2, uint w3)
{
    if (!valid) return uint4(0u);
    if (bits2 <= 8u) {
        uint rw = (lane < n_u32) ? exl3_nax_rd_u32(pk, lane, aligned4) : 0u;
        return uint4(rw, 0u, 0u, 0u);
    }
    uint r0, r1;
    if (aligned4 && w1 == w0 + 1u && ((uintptr_t(pk + ulong(w0) * 4u) & 7UL) == 0UL)) {
        uint2 u01 = *(device const uint2 *)(pk + ulong(w0) * 4u);
        r0 = u01.x; r1 = u01.y;
    } else {
        r0 = exl3_nax_rd_u32(pk, w0, aligned4);
        r1 = exl3_nax_rd_u32(pk, w1, aligned4);
    }
    uint r2 = exl3_nax_rd_u32(pk, w2, aligned4);
    uint r3 = (bits2 > 10u) ? exl3_nax_rd_u32(pk, w3, aligned4) : 0u;
    return uint4(r0, r1, r2, r3);
}

/* 0-BC coalesced 32-bit uint store into Wsh (LD=48 bytes -> 32/32 bank bijection!) */
inline __attribute__((always_inline)) void exl3_nax_decode_store_tile16(
    bool valid, uint4 r,
    threadgroup int8_t *dst_tile, uint ld_bytes,
    uint bits2, uint variant, uint lane, uint tc0, ushort prev_lane,
    uint w0_i, uint w1_i, uint w2_i,
    uint b0, uint d0, uint d1, uint d2, uint d3, uint d4, uint d5, uint d6, uint d7)
{
    int8_t q0 = 0, q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0, q6 = 0, q7 = 0;
    if (valid) {
        if (bits2 == 8u) {
            uint wc = r.x, wp = simd_shuffle(wc, prev_lane);
            q0 = exl3_nax_decode_code_i8(((wp << 20u) | (wc >> 12u)) >> 16u, variant);
            q1 = exl3_nax_decode_code_i8(((wp << 24u) | (wc >> 8u))  >> 16u, variant);
            q2 = exl3_nax_decode_code_i8(((wp << 28u) | (wc >> 4u))  >> 16u, variant);
            q3 = exl3_nax_decode_code_i8(wc >> 16u, variant);
            q4 = exl3_nax_decode_code_i8((wc >> 12u) & 0xFFFFu, variant);
            q5 = exl3_nax_decode_code_i8((wc >> 8u)  & 0xFFFFu, variant);
            q6 = exl3_nax_decode_code_i8((wc >> 4u)  & 0xFFFFu, variant);
            q7 = exl3_nax_decode_code_i8(wc & 0xFFFFu, variant);
        } else if (bits2 <= 4u) {
            uint u0 = simd_shuffle(r.x, ushort(w0_i));
            uint u1 = simd_shuffle(r.x, ushort(w1_i));
            uint win = uint(((ulong(u0) << 32u) | ulong(u1)) >> (32u - b0));
            q0 = exl3_nax_decode_code_i8(win >> 16u, variant);
            q1 = exl3_nax_decode_code_i8((win >> (16u - d1)) & 0xFFFFu, variant);
            q2 = exl3_nax_decode_code_i8((win >> (16u - d2)) & 0xFFFFu, variant);
            q3 = exl3_nax_decode_code_i8((win >> (16u - d3)) & 0xFFFFu, variant);
            q4 = exl3_nax_decode_code_i8((win >> (16u - d4)) & 0xFFFFu, variant);
            q5 = exl3_nax_decode_code_i8((win >> (16u - d5)) & 0xFFFFu, variant);
            q6 = exl3_nax_decode_code_i8((win >> (16u - d6)) & 0xFFFFu, variant);
            q7 = exl3_nax_decode_code_i8((win >> (16u - d7)) & 0xFFFFu, variant);
        } else if (bits2 <= 7u) {
            uint u0 = simd_shuffle(r.x, ushort(w0_i));
            uint u1 = simd_shuffle(r.x, ushort(w1_i));
            uint u2 = simd_shuffle(r.x, ushort(w2_i));
            uint rsh = 32u - b0;
            uint hi = uint(((ulong(u0) << 32u) | ulong(u1)) >> rsh);
            uint lo = uint(((ulong(u1) << 32u) | ulong(u2)) >> rsh);
            ulong win64 = (ulong(hi) << 32u) | ulong(lo);
            q0 = exl3_nax_decode_code_i8(uint(win64 >> 48u), variant);
            q1 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d1)) & 0xFFFFu, variant);
            q2 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d2)) & 0xFFFFu, variant);
            q3 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d3)) & 0xFFFFu, variant);
            q4 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d4)) & 0xFFFFu, variant);
            q5 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d5)) & 0xFFFFu, variant);
            q6 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d6)) & 0xFFFFu, variant);
            q7 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d7)) & 0xFFFFu, variant);
        } else {
            q0 = exl3_nax_decode_code_i8(exl3_nax_win_state(r.x, r.y, r.z, r.w, b0 + d0, bits2), variant);
            q1 = exl3_nax_decode_code_i8(exl3_nax_win_state(r.x, r.y, r.z, r.w, b0 + d1, bits2), variant);
            q2 = exl3_nax_decode_code_i8(exl3_nax_win_state(r.x, r.y, r.z, r.w, b0 + d2, bits2), variant);
            q3 = exl3_nax_decode_code_i8(exl3_nax_win_state(r.x, r.y, r.z, r.w, b0 + d3, bits2), variant);
            q4 = exl3_nax_decode_code_i8(exl3_nax_win_state(r.x, r.y, r.z, r.w, b0 + d4, bits2), variant);
            q5 = exl3_nax_decode_code_i8(exl3_nax_win_state(r.x, r.y, r.z, r.w, b0 + d5, bits2), variant);
            q6 = exl3_nax_decode_code_i8(exl3_nax_win_state(r.x, r.y, r.z, r.w, b0 + d6, bits2), variant);
            q7 = exl3_nax_decode_code_i8(exl3_nax_win_state(r.x, r.y, r.z, r.w, b0 + d7, bits2), variant);
        }
    }
    ushort p0_lo = as_type<ushort>(char2(q0, q1));
    ushort p0_hi = as_type<ushort>(char2(q2, q3));
    ushort p1_lo = as_type<ushort>(char2(q4, q5));
    ushort p1_hi = as_type<ushort>(char2(q6, q7));
    ushort o0_lo = simd_shuffle_xor(p0_lo, ushort(1));
    ushort o0_hi = simd_shuffle_xor(p0_hi, ushort(1));
    ushort o1_lo = simd_shuffle_xor(p1_lo, ushort(1));
    ushort o1_hi = simd_shuffle_xor(p1_hi, ushort(1));
    bool odd = (lane & 1u) != 0u;
    uint w0 = odd ? (uint(o0_hi) | (uint(p0_hi) << 16u)) : (uint(p0_lo) | (uint(o0_lo) << 16u));
    uint w1 = odd ? (uint(o1_hi) | (uint(p1_hi) << 16u)) : (uint(p1_lo) | (uint(o1_lo) << 16u));
    uint c_off = ((lane & 1u) << 3u) | ((lane & 2u) << 1u);
    *(threadgroup uint *)(dst_tile + tc0 * ld_bytes + c_off) = w0;
    *(threadgroup uint *)(dst_tile + (tc0 + 8u) * ld_bytes + c_off) = w1;
}

/* Wave 26E Round 4: Direct-L1 Pure-ALU INT8 0-BC Wsh Store (0 cache thrash, 0 weight simd_shuffle, low LiveRegs!) */
inline __attribute__((always_inline)) void exl3_nax_dir_store_tile16(
    bool valid, device const uint8_t *pk, bool al4,
    threadgroup int8_t *dst_tile, uint ld_bytes,
    uint bits2, uint variant, uint lane, uint tc0, ushort prev_lane,
    uint w0_i, uint w1_i, uint w2_i, uint w3_i,
    uint b0, uint d0, uint d1, uint d2, uint d3, uint d4, uint d5, uint d6, uint d7)
{
    int8_t q0 = 0, q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0, q6 = 0, q7 = 0;
    if (valid) {
        if (bits2 <= 4u) {
            uint u0 = exl3_nax_rd_u32(pk, w0_i, al4);
            uint u1 = exl3_nax_rd_u32(pk, w1_i, al4);
            uint win = (b0 == 0u) ? u0 : ((u0 << b0) | (u1 >> (32u - b0)));
            q0 = exl3_nax_decode_code_i8(win >> 16u, variant);
            q1 = exl3_nax_decode_code_i8((win >> (16u - d1)) & 0xFFFFu, variant);
            q2 = exl3_nax_decode_code_i8((win >> (16u - d2)) & 0xFFFFu, variant);
            q3 = exl3_nax_decode_code_i8((win >> (16u - d3)) & 0xFFFFu, variant);
            q4 = exl3_nax_decode_code_i8((win >> (16u - d4)) & 0xFFFFu, variant);
            q5 = exl3_nax_decode_code_i8((win >> (16u - d5)) & 0xFFFFu, variant);
            q6 = exl3_nax_decode_code_i8((win >> (16u - d6)) & 0xFFFFu, variant);
            q7 = exl3_nax_decode_code_i8((win >> (16u - d7)) & 0xFFFFu, variant);
        } else if (bits2 == 8u) {
            uint wc = exl3_nax_rd_u32(pk, lane, al4);
            uint wp = simd_shuffle(wc, prev_lane);
            q0 = exl3_nax_decode_code_i8(((wp << 20u) | (wc >> 12u)) >> 16u, variant);
            q1 = exl3_nax_decode_code_i8(((wp << 24u) | (wc >> 8u))  >> 16u, variant);
            q2 = exl3_nax_decode_code_i8(((wp << 28u) | (wc >> 4u))  >> 16u, variant);
            q3 = exl3_nax_decode_code_i8(wc >> 16u, variant);
            q4 = exl3_nax_decode_code_i8((wc >> 12u) & 0xFFFFu, variant);
            q5 = exl3_nax_decode_code_i8((wc >> 8u)  & 0xFFFFu, variant);
            q6 = exl3_nax_decode_code_i8((wc >> 4u)  & 0xFFFFu, variant);
            q7 = exl3_nax_decode_code_i8(wc & 0xFFFFu, variant);
        } else if (bits2 <= 10u) {
            uint u0 = exl3_nax_rd_u32(pk, w0_i, al4);
            uint u1 = exl3_nax_rd_u32(pk, w1_i, al4);
            uint u2 = exl3_nax_rd_u32(pk, w2_i, al4);
            uint rsh = 32u - b0;
            uint hi = uint(((ulong(u0) << 32u) | ulong(u1)) >> rsh);
            uint lo = uint(((ulong(u1) << 32u) | ulong(u2)) >> rsh);
            ulong win64 = (ulong(hi) << 32u) | ulong(lo);
            q0 = exl3_nax_decode_code_i8(uint(win64 >> 48u), variant);
            q1 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d1)) & 0xFFFFu, variant);
            q2 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d2)) & 0xFFFFu, variant);
            q3 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d3)) & 0xFFFFu, variant);
            q4 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d4)) & 0xFFFFu, variant);
            q5 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d5)) & 0xFFFFu, variant);
            q6 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d6)) & 0xFFFFu, variant);
            q7 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d7)) & 0xFFFFu, variant);
        } else {
            uint u0 = exl3_nax_rd_u32(pk, w0_i, al4);
            uint u1 = exl3_nax_rd_u32(pk, w1_i, al4);
            uint u2 = exl3_nax_rd_u32(pk, w2_i, al4);
            uint u3 = exl3_nax_rd_u32(pk, w3_i, al4);
            q0 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d0, bits2), variant);
            q1 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d1, bits2), variant);
            q2 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d2, bits2), variant);
            q3 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d3, bits2), variant);
            q4 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d4, bits2), variant);
            q5 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d5, bits2), variant);
            q6 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d6, bits2), variant);
            q7 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d7, bits2), variant);
        }
    }
    ushort p0_lo = as_type<ushort>(char2(q0, q1));
    ushort p0_hi = as_type<ushort>(char2(q2, q3));
    ushort p1_lo = as_type<ushort>(char2(q4, q5));
    ushort p1_hi = as_type<ushort>(char2(q6, q7));
    ushort o0_lo = simd_shuffle_xor(p0_lo, ushort(1));
    ushort o0_hi = simd_shuffle_xor(p0_hi, ushort(1));
    ushort o1_lo = simd_shuffle_xor(p1_lo, ushort(1));
    ushort o1_hi = simd_shuffle_xor(p1_hi, ushort(1));
    bool odd = (lane & 1u) != 0u;
    uint w0 = odd ? (uint(o0_hi) | (uint(p0_hi) << 16u)) : (uint(p0_lo) | (uint(o0_lo) << 16u));
    uint w1 = odd ? (uint(o1_hi) | (uint(p1_hi) << 16u)) : (uint(p1_lo) | (uint(o1_lo) << 16u));
    uint c_off = ((lane & 1u) << 3u) | ((lane & 2u) << 1u);
    *(threadgroup uint *)(dst_tile + tc0 * ld_bytes + c_off) = w0;
    *(threadgroup uint *)(dst_tile + (tc0 + 8u) * ld_bytes + c_off) = w1;
}

template <bool X_IS_HALF = false>
inline void exl3_nax_rot_q8_row_core(
    device const void *xr_raw,
    device const uint8_t *su_e,
    device int8_t *xq_row,
    device float *xs_slot,
    threadgroup half *rot_tg,
    threadgroup float *s_mx,
    threadgroup uint *s_fin,
    uint K,
    uint has_su,
    uint su_dtype,
    float in_scale,
    bool use_tg_cache,
    bool row_valid,
    uint sg,
    uint lane)
{
    const uint tid = sg * 32u + lane;
    const uint K4 = K >> 2u;
    device char4 *dst4 = (device char4 *)xq_row;
    if (!row_valid) {
        if (tid == 0u) *xs_slot = NAN;
        for (uint c4 = tid; c4 < K4; c4 += 256u) dst4[c4] = char4(0);
        return;
    }

    auto ld_x4 = [&](uint base) -> float4 {
        if constexpr (X_IS_HALF) {
            return float4(*(device const half4 *)(((device const half *)xr_raw) + base));
        } else {
            return *(device const float4 *)(((device const float *)xr_raw) + base);
        }
    };

    const uint n_blks = K >> 7u;
    float local_max = 0.0f;
    uint local_fin = 1u;

    if (K <= 5120u) {
        /* 1-pass pure register cache (20 floats/thread = 5120 floats/row, 1 DRAM read, 0 B TG SRAM!) */
        float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f), c3 = float4(0.0f), c4 = float4(0.0f);
        #define EXL3_RQ8_BLK(BI, DST) do { \
            uint blk = (BI) * 8u + sg; \
            if (blk < n_blks) { \
                uint base = blk * 128u + lane * 4u; \
                float4 xv = ld_x4(base); \
                if (has_su != 0u) xv *= exl3_nax_load_side4(su_e, base, su_dtype, K); \
                xv *= in_scale; \
                local_fin &= uint(isfinite(xv.x) && isfinite(xv.y) && isfinite(xv.z) && isfinite(xv.w)); \
                float4 hv = exl3_nax_fwht128_f4(xv, lane); \
                local_fin &= uint(isfinite(hv.x) && isfinite(hv.y) && isfinite(hv.z) && isfinite(hv.w)); \
                float4 ah = fabs(hv); \
                local_max = max(local_max, max(max(ah.x, ah.y), max(ah.z, ah.w))); \
                (DST) = hv; \
            } \
        } while (0)
        EXL3_RQ8_BLK(0u, c0); EXL3_RQ8_BLK(1u, c1); EXL3_RQ8_BLK(2u, c2); EXL3_RQ8_BLK(3u, c3); EXL3_RQ8_BLK(4u, c4);
        #undef EXL3_RQ8_BLK

        float sm = local_max;
        sm = max(sm, simd_shuffle_xor(sm, ushort(1)));
        sm = max(sm, simd_shuffle_xor(sm, ushort(2)));
        sm = max(sm, simd_shuffle_xor(sm, ushort(4)));
        sm = max(sm, simd_shuffle_xor(sm, ushort(8)));
        sm = max(sm, simd_shuffle_xor(sm, ushort(16)));
        uint fu = local_fin;
        fu &= simd_shuffle_xor(fu, ushort(1));
        fu &= simd_shuffle_xor(fu, ushort(2));
        fu &= simd_shuffle_xor(fu, ushort(4));
        fu &= simd_shuffle_xor(fu, ushort(8));
        fu &= simd_shuffle_xor(fu, ushort(16));
        if (lane == 0u) { s_mx[sg] = sm; s_fin[sg] = fu; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float amax = max(max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3])),
                         max(max(s_mx[4], s_mx[5]), max(s_mx[6], s_mx[7])));
        bool all_fin = (((s_fin[0] & s_fin[1] & s_fin[2] & s_fin[3] & s_fin[4] & s_fin[5] & s_fin[6] & s_fin[7]) != 0u) && isfinite(amax));
        if (tid == 0u) *xs_slot = !all_fin ? NAN : ((amax == 0.0f) ? 1.0f : (amax * (1.0f / 127.0f)));
        if (!all_fin || amax == 0.0f) {
            for (uint c4 = tid; c4 < K4; c4 += 256u) dst4[c4] = char4(0);
            return;
        }
        float inv = 127.0f / amax;
        #define EXL3_RQ8_ST(BI, SRC) do { \
            uint blk = (BI) * 8u + sg; \
            if (blk < n_blks) { \
                uint base4 = (blk * 128u + lane * 4u) >> 2u; \
                float4 qv = rint((SRC) * inv); \
                dst4[base4] = char4(int8_t(clamp(int(qv.x), -127, 127)), int8_t(clamp(int(qv.y), -127, 127)), \
                                    int8_t(clamp(int(qv.z), -127, 127)), int8_t(clamp(int(qv.w), -127, 127))); \
            } \
        } while (0)
        EXL3_RQ8_ST(0u, c0); EXL3_RQ8_ST(1u, c1); EXL3_RQ8_ST(2u, c2); EXL3_RQ8_ST(3u, c3); EXL3_RQ8_ST(4u, c4);
        #undef EXL3_RQ8_ST
        return;
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    constexpr float kSqrt128    = 11.313708498984761f;
    for (uint blk = sg; blk < n_blks; blk += 8u) {
        uint base = blk * 128u + lane * 4u;
        float4 xv = ld_x4(base);
        if (has_su != 0u) xv *= exl3_nax_load_side4(su_e, base, su_dtype, K);
        xv *= in_scale;
        local_fin &= uint(isfinite(xv.x) && isfinite(xv.y) && isfinite(xv.z) && isfinite(xv.w));
        float4 hv = exl3_nax_fwht128_f4(xv, lane) * kInvSqrt128;
        local_fin &= uint(isfinite(hv.x) && isfinite(hv.y) && isfinite(hv.z) && isfinite(hv.w));
        float4 ah = fabs(hv);
        local_max = max(local_max, max(max(ah.x, ah.y), max(ah.z, ah.w)));
        if (use_tg_cache) {
            *(threadgroup half4 *)(rot_tg + base) = half4(hv);
        }
    }
    float sm = local_max;
    sm = max(sm, simd_shuffle_xor(sm, ushort(1)));
    sm = max(sm, simd_shuffle_xor(sm, ushort(2)));
    sm = max(sm, simd_shuffle_xor(sm, ushort(4)));
    sm = max(sm, simd_shuffle_xor(sm, ushort(8)));
    sm = max(sm, simd_shuffle_xor(sm, ushort(16)));
    uint fu = local_fin;
    fu &= simd_shuffle_xor(fu, ushort(1));
    fu &= simd_shuffle_xor(fu, ushort(2));
    fu &= simd_shuffle_xor(fu, ushort(4));
    fu &= simd_shuffle_xor(fu, ushort(8));
    fu &= simd_shuffle_xor(fu, ushort(16));
    if (lane == 0u) { s_mx[sg] = sm; s_fin[sg] = fu; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = max(max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3])),
                     max(max(s_mx[4], s_mx[5]), max(s_mx[6], s_mx[7])));
    bool all_fin = (((s_fin[0] & s_fin[1] & s_fin[2] & s_fin[3] & s_fin[4] & s_fin[5] & s_fin[6] & s_fin[7]) != 0u) && isfinite(amax));
    if (tid == 0u) *xs_slot = !all_fin ? NAN : ((amax == 0.0f) ? 1.0f : (amax * (kSqrt128 / 127.0f)));
    if (!all_fin || amax == 0.0f) {
        for (uint c4 = tid; c4 < K4; c4 += 256u) dst4[c4] = char4(0);
        return;
    }
    float inv = 127.0f / amax;
    if (use_tg_cache && amax >= 1e-3f && amax <= 65000.0f) {
        threadgroup const half4 *rot4 = (threadgroup const half4 *)rot_tg;
        for (uint c4 = tid; c4 < K4; c4 += 256u) {
            float4 qv = rint(float4(rot4[c4]) * inv);
            dst4[c4] = char4(int8_t(clamp(int(qv.x), -127, 127)), int8_t(clamp(int(qv.y), -127, 127)),
                             int8_t(clamp(int(qv.z), -127, 127)), int8_t(clamp(int(qv.w), -127, 127)));
        }
    } else {
        for (uint blk = sg; blk < n_blks; blk += 8u) {
            uint base = blk * 128u + lane * 4u;
            float4 xv = ld_x4(base);
            if (has_su != 0u) xv *= exl3_nax_load_side4(su_e, base, su_dtype, K);
            float4 hv = exl3_nax_fwht128_f4(xv * in_scale, lane) * kInvSqrt128;
            float4 qv = rint(hv * inv);
            dst4[base >> 2u] = char4(int8_t(clamp(int(qv.x), -127, 127)), int8_t(clamp(int(qv.y), -127, 127)),
                                     int8_t(clamp(int(qv.z), -127, 127)), int8_t(clamp(int(qv.w), -127, 127)));
        }
    }
}

/* Wave 29A NAX-1: Dense Fused su + H_128 + Per-Row INT8 Quantize (0 B TG <= 5120, 1-pass rot_tg <= 12288!) */
struct Exl3RotQ8P {
    uint M;
    uint K;
    uint has_su;
    uint su_dtype;
    float in_scale;
    uint use_tg_cache;
};
kernel void be_m5_exl3_rot_q8(
    device const float *x [[buffer(0)]],
    device const uint8_t *su [[buffer(1)]],
    device int8_t *xq [[buffer(2)]],
    device float *xs [[buffer(3)]],
    constant Exl3RotQ8P &p [[buffer(4)]],
    threadgroup half *rot_tg [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float s_mx[8];
    threadgroup uint s_fin[8];
    ulong off = ulong(row) * p.K;
    exl3_nax_rot_q8_row_core<false>(x + off, su, xq + off, xs + row, rot_tg, s_mx, s_fin,
                                    p.K, p.has_su, p.su_dtype, p.in_scale, p.use_tg_cache != 0u, true, sg, lane);
}

/* Sprint 34A: FP16-input Fused su + H_128 + Per-Row INT8 Quantize (half4 coalesced loads = 2x less input DRAM!) */
kernel void be_m5_exl3_rot_q8_h16(
    device const half *x [[buffer(0)]],
    device const uint8_t *su [[buffer(1)]],
    device int8_t *xq [[buffer(2)]],
    device float *xs [[buffer(3)]],
    constant Exl3RotQ8P &p [[buffer(4)]],
    threadgroup half *rot_tg [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float s_mx[8];
    threadgroup uint s_fin[8];
    ulong off = ulong(row) * p.K;
    exl3_nax_rot_q8_row_core<true>(x + off, su, xq + off, xs + row, rot_tg, s_mx, s_fin,
                                   p.K, p.has_su, p.su_dtype, p.in_scale, p.use_tg_cache != 0u, true, sg, lane);
}

/* Sprint 34A: Fused Dense MLP Act(gate, up) + su + H_128 + Per-Row INT8 Quantize (ZERO intermediate act buffer!) */
inline float exl3_nax_sig(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + exp(-x))) : (exp(x) / (1.0f + exp(x)));
}
inline float exl3_nax_silu(float x) { return x * exl3_nax_sig(x); }
inline float exl3_nax_gelu_tanh(float x) {
    float c = clamp(x, -10.0f, 10.0f);
    return 0.5f * x * (1.0f + metal::precise::tanh(0.7978845608f * (c + 0.044715f * c * c * c)));
}
inline float exl3_nax_act_mul(float g, float u, uint ak) {
    if (ak == 1u) return exl3_nax_gelu_tanh(g) * u;
    if (ak == 2u) return exl3_nax_silu(min(g, 10.0f)) * clamp(u, -10.0f, 10.0f);
    if (ak == 3u) return min(exl3_nax_silu(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) return exl3_nax_silu(min(g, 20.0f)) * clamp(u, -20.0f, 20.0f);
    if (ak == 5u) {
        float cg = min(g, 7.0f), cu = clamp(u, -7.0f, 7.0f);
        return cg * exl3_nax_sig(1.702f * cg) * (cu + 1.0f);
    }
    if (ak == 6u) { float r = max(g, 0.0f); return (r * r) * u; }
    if (ak == 7u) return min(exl3_nax_silu(g), 4.0f) * clamp(u, -4.0f, 4.0f);
    return exl3_nax_silu(g) * u;
}
struct Exl3MlpActRotQ8P {
    uint M;
    uint K;
    uint has_su;
    uint su_dtype;
    float in_scale;
    uint use_tg_cache;
    uint act_kind;
    uint in_half;
};
kernel void be_m5_exl3_mlp_act_rot_q8_h16(
    device const half *gate_raw [[buffer(0)]],
    device const half *up_raw [[buffer(1)]],
    device const uint8_t *su [[buffer(2)]],
    device int8_t *xq [[buffer(3)]],
    device float *xs [[buffer(4)]],
    constant Exl3MlpActRotQ8P &p [[buffer(5)]],
    threadgroup half *rot_tg [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float s_mx[8];
    threadgroup uint s_fin[8];
    const uint tid = sg * 32u + lane;
    const uint K = p.K, K4 = K >> 2u, n_blks = K >> 7u;
    const ulong off = ulong(row) * K;
    device char4 *dst4 = (device char4 *)(xq + off);
    const bool in_h16 = (p.in_half != 0u);
    device const half *gr_h = gate_raw + off;
    device const half *ur_h = up_raw + off;
    device const float *gr_f = ((device const float *)gate_raw) + off;
    device const float *ur_f = ((device const float *)up_raw) + off;

    auto ld_act4 = [&](uint base) -> float4 {
        float4 g4 = in_h16 ? float4(*(device const half4 *)(gr_h + base)) : *(device const float4 *)(gr_f + base);
        float4 u4 = in_h16 ? float4(*(device const half4 *)(ur_h + base)) : *(device const float4 *)(ur_f + base);
        return float4(exl3_nax_act_mul(g4.x, u4.x, p.act_kind),
                      exl3_nax_act_mul(g4.y, u4.y, p.act_kind),
                      exl3_nax_act_mul(g4.z, u4.z, p.act_kind),
                      exl3_nax_act_mul(g4.w, u4.w, p.act_kind));
    };

    float local_max = 0.0f;
    uint local_fin = 1u;
    if (K <= 5120u) {
        float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f), c3 = float4(0.0f), c4 = float4(0.0f);
        #define EXL3_MA_BLK(BI, DST) do { \
            uint blk = (BI) * 8u + sg; \
            if (blk < n_blks) { \
                uint base = blk * 128u + lane * 4u; \
                float4 xv = ld_act4(base); \
                if (p.has_su != 0u) xv *= exl3_nax_load_side4(su, base, p.su_dtype, K); \
                xv *= p.in_scale; \
                local_fin &= uint(isfinite(xv.x) && isfinite(xv.y) && isfinite(xv.z) && isfinite(xv.w)); \
                float4 hv = exl3_nax_fwht128_f4(xv, lane); \
                local_fin &= uint(isfinite(hv.x) && isfinite(hv.y) && isfinite(hv.z) && isfinite(hv.w)); \
                float4 ah = fabs(hv); \
                local_max = max(local_max, max(max(ah.x, ah.y), max(ah.z, ah.w))); \
                (DST) = hv; \
            } \
        } while (0)
        EXL3_MA_BLK(0u, c0); EXL3_MA_BLK(1u, c1); EXL3_MA_BLK(2u, c2); EXL3_MA_BLK(3u, c3); EXL3_MA_BLK(4u, c4);
        #undef EXL3_MA_BLK
        float sm = local_max;
        sm = max(sm, simd_shuffle_xor(sm, ushort(1))); sm = max(sm, simd_shuffle_xor(sm, ushort(2)));
        sm = max(sm, simd_shuffle_xor(sm, ushort(4))); sm = max(sm, simd_shuffle_xor(sm, ushort(8)));
        sm = max(sm, simd_shuffle_xor(sm, ushort(16)));
        uint fu = local_fin;
        fu &= simd_shuffle_xor(fu, ushort(1)); fu &= simd_shuffle_xor(fu, ushort(2));
        fu &= simd_shuffle_xor(fu, ushort(4)); fu &= simd_shuffle_xor(fu, ushort(8));
        fu &= simd_shuffle_xor(fu, ushort(16));
        if (lane == 0u) { s_mx[sg] = sm; s_fin[sg] = fu; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float amax = max(max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3])),
                         max(max(s_mx[4], s_mx[5]), max(s_mx[6], s_mx[7])));
        bool all_fin = (((s_fin[0] & s_fin[1] & s_fin[2] & s_fin[3] & s_fin[4] & s_fin[5] & s_fin[6] & s_fin[7]) != 0u) && isfinite(amax));
        if (tid == 0u) xs[row] = !all_fin ? NAN : ((amax == 0.0f) ? 1.0f : (amax * (1.0f / 127.0f)));
        if (!all_fin || amax == 0.0f) {
            for (uint c4 = tid; c4 < K4; c4 += 256u) dst4[c4] = char4(0);
            return;
        }
        float inv = 127.0f / amax;
        #define EXL3_MA_ST(BI, SRC) do { \
            uint blk = (BI) * 8u + sg; \
            if (blk < n_blks) { \
                uint base4 = (blk * 128u + lane * 4u) >> 2u; \
                float4 qv = rint((SRC) * inv); \
                dst4[base4] = char4(int8_t(clamp(int(qv.x), -127, 127)), int8_t(clamp(int(qv.y), -127, 127)), \
                                    int8_t(clamp(int(qv.z), -127, 127)), int8_t(clamp(int(qv.w), -127, 127))); \
            } \
        } while (0)
        EXL3_MA_ST(0u, c0); EXL3_MA_ST(1u, c1); EXL3_MA_ST(2u, c2); EXL3_MA_ST(3u, c3); EXL3_MA_ST(4u, c4);
        #undef EXL3_MA_ST
        return;
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    constexpr float kSqrt128    = 11.313708498984761f;
    const bool use_tg = (p.use_tg_cache != 0u);
    for (uint blk = sg; blk < n_blks; blk += 8u) {
        uint base = blk * 128u + lane * 4u;
        float4 xv = ld_act4(base);
        if (p.has_su != 0u) xv *= exl3_nax_load_side4(su, base, p.su_dtype, K);
        xv *= p.in_scale;
        local_fin &= uint(isfinite(xv.x) && isfinite(xv.y) && isfinite(xv.z) && isfinite(xv.w));
        float4 hv = exl3_nax_fwht128_f4(xv, lane) * kInvSqrt128;
        local_fin &= uint(isfinite(hv.x) && isfinite(hv.y) && isfinite(hv.z) && isfinite(hv.w));
        float4 ah = fabs(hv);
        local_max = max(local_max, max(max(ah.x, ah.y), max(ah.z, ah.w)));
        if (use_tg) *(threadgroup half4 *)(rot_tg + base) = half4(hv);
    }
    float sm = local_max;
    sm = max(sm, simd_shuffle_xor(sm, ushort(1))); sm = max(sm, simd_shuffle_xor(sm, ushort(2)));
    sm = max(sm, simd_shuffle_xor(sm, ushort(4))); sm = max(sm, simd_shuffle_xor(sm, ushort(8)));
    sm = max(sm, simd_shuffle_xor(sm, ushort(16)));
    uint fu = local_fin;
    fu &= simd_shuffle_xor(fu, ushort(1)); fu &= simd_shuffle_xor(fu, ushort(2));
    fu &= simd_shuffle_xor(fu, ushort(4)); fu &= simd_shuffle_xor(fu, ushort(8));
    fu &= simd_shuffle_xor(fu, ushort(16));
    if (lane == 0u) { s_mx[sg] = sm; s_fin[sg] = fu; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = max(max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3])),
                     max(max(s_mx[4], s_mx[5]), max(s_mx[6], s_mx[7])));
    bool all_fin = (((s_fin[0] & s_fin[1] & s_fin[2] & s_fin[3] & s_fin[4] & s_fin[5] & s_fin[6] & s_fin[7]) != 0u) && isfinite(amax));
    if (tid == 0u) xs[row] = !all_fin ? NAN : ((amax == 0.0f) ? 1.0f : (amax * (kSqrt128 / 127.0f)));
    if (!all_fin || amax == 0.0f) {
        for (uint c4 = tid; c4 < K4; c4 += 256u) dst4[c4] = char4(0);
        return;
    }
    float inv = 127.0f / amax;
    if (use_tg && amax >= 1e-3f && amax <= 65000.0f) {
        threadgroup const half4 *rot4 = (threadgroup const half4 *)rot_tg;
        for (uint c4 = tid; c4 < K4; c4 += 256u) {
            float4 qv = rint(float4(rot4[c4]) * inv);
            dst4[c4] = char4(int8_t(clamp(int(qv.x), -127, 127)), int8_t(clamp(int(qv.y), -127, 127)),
                             int8_t(clamp(int(qv.z), -127, 127)), int8_t(clamp(int(qv.w), -127, 127)));
        }
    } else {
        for (uint blk = sg; blk < n_blks; blk += 8u) {
            uint base = blk * 128u + lane * 4u;
            float4 xv = ld_act4(base);
            if (p.has_su != 0u) xv *= exl3_nax_load_side4(su, base, p.su_dtype, K);
            float4 hv = exl3_nax_fwht128_f4(xv * p.in_scale, lane) * kInvSqrt128;
            float4 qv = rint(hv * inv);
            dst4[base >> 2u] = char4(int8_t(clamp(int(qv.x), -127, 127)), int8_t(clamp(int(qv.y), -127, 127)),
                                     int8_t(clamp(int(qv.z), -127, 127)), int8_t(clamp(int(qv.w), -127, 127)));
        }
    }
}

/* Wave 29A NAX-2: Sorted MoE Fused su[expert] + H_128 + Per-Row INT8 Quantize (1-pass rot_tg <= 12288!) */
struct Exl3RotQ8SortedP {
    uint routes;
    uint K;
    uint E;
    uint in_rows;
    uint in_div;
    uint use_src_idx;
    uint has_su;
    uint su_dtype;
    uint use_offset_table;
    uint use_tg_cache;
    ulong su_stride_bytes;
    float in_scale;
};
kernel void be_m5_exl3_rot_q8_sorted(
    device const float *x [[buffer(0)]],
    device const uint8_t *su_base [[buffer(1)]],
    device const int *sorted_expert_ids [[buffer(2)]],
    device const uint *sorted_tok_ids [[buffer(3)]],
    device const ulong *suh_offs [[buffer(4)]],
    device int8_t *xq [[buffer(5)]],
    device float *xs [[buffer(6)]],
    constant Exl3RotQ8SortedP &p [[buffer(7)]],
    threadgroup half *rot_tg [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.routes) return;
    bool valid = true;
    uint src_row = row;
    if (p.use_src_idx != 0u) {
        src_row = sorted_tok_ids[row] / max(1u, p.in_div);
        if (src_row >= p.in_rows) { valid = false; src_row = 0u; }
    }
    int ei = sorted_expert_ids[row];
    uint eid = 0u;
    if (ei < 0 || uint(ei) >= p.E) valid = false;
    else eid = uint(ei);
    device const uint8_t *su_e = su_base + ((p.use_offset_table != 0u) ? suh_offs[eid] : (ulong(eid) * p.su_stride_bytes));
    threadgroup float s_mx[8];
    threadgroup uint s_fin[8];
    exl3_nax_rot_q8_row_core<false>(x + ulong(src_row) * p.K, su_e, xq + ulong(row) * p.K, xs + row,
                                    rot_tg, s_mx, s_fin, p.K, p.has_su, p.su_dtype, p.in_scale,
                                    p.use_tg_cache != 0u, valid, sg, lane);
}

/* ============================================================================
 * Wave 30C Roofline 8 KiB GOLD LD=64 BK=64 EXL3 INT8 NAX (69.8+ TOPS, +23% ABBA!):
 *   - 8,192 B GOLD Wsh[2][64 * 64] (contiguous LD=64 -> hardware tensor load, ZERO LD=80 stride!)
 *   - ZERO ring_tg SRAM, ZERO As TG SRAM, ZERO live fetch regs across MMA!
 *   - 64-bit funnel-shift extraction + split HALF0 -> MMA(16xBNx64) -> HALF1 overlap (1 barrier!)
 *   - Static extents<int, 64, 16>() fast path for full M-tiles (0 runtime bounds predicates!)
 *   - 4x M-grouped L2 swizzle + fixed Q_EXL3 = 36.75f (mul1) / 31.75f (mcg/3inst)
 * ============================================================================ */

inline __attribute__((always_inline)) void exl3_nax_dec_store_ld64(
    device const uint8_t *base_ptr,
    uint tk_idx, uint tn_idx, uint tk_lim, uint tn_lim,
    ulong tks, ulong tns, bool al4,
    threadgroup int8_t *ws_dst, uint tk_loc, uint tn_loc,
    uint bits2, uint variant, uint n_u32,
    uint lane, uint tc0, ushort prev_lane,
    uint w0_i, uint w1_i, uint w2_i, uint w3_i,
    uint b0, uint d0, uint d1, uint d2, uint d3, uint d4, uint d5, uint d6, uint d7)
{
    constexpr uint LD = 64u;
    const uint c_off = ((lane & 1u) << 3u) | ((lane & 2u) << 1u);
    const uint k_off = tk_loc * 16u + c_off;
    const uint r0 = tn_loc * 16u + tc0;
    const uint r1 = r0 + 8u;
    if (tk_idx >= tk_lim || tn_idx >= tn_lim) {
        *(threadgroup uint *)(ws_dst + r0 * LD + k_off) = 0u;
        *(threadgroup uint *)(ws_dst + r1 * LD + k_off) = 0u;
        return;
    }
    device const uint8_t *pk = base_ptr + ulong(tk_idx) * tks + ulong(tn_idx) * tns;
    int8_t q0, q1, q2, q3, q4, q5, q6, q7;
    if (bits2 == 8u) {
        uint wc = exl3_nax_rd_u32(pk, lane, al4);
        uint wp = simd_shuffle(wc, prev_lane);
        ulong w64 = (ulong(wp) << 32u) | ulong(wc);
        q0 = exl3_nax_decode_code_i8(uint(w64 >> 28u) & 0xFFFFu, variant);
        q1 = exl3_nax_decode_code_i8(uint(w64 >> 24u) & 0xFFFFu, variant);
        q2 = exl3_nax_decode_code_i8(uint(w64 >> 20u) & 0xFFFFu, variant);
        q3 = exl3_nax_decode_code_i8(wc >> 16u, variant);
        q4 = exl3_nax_decode_code_i8((wc >> 12u) & 0xFFFFu, variant);
        q5 = exl3_nax_decode_code_i8((wc >> 8u)  & 0xFFFFu, variant);
        q6 = exl3_nax_decode_code_i8((wc >> 4u)  & 0xFFFFu, variant);
        q7 = exl3_nax_decode_code_i8(wc & 0xFFFFu, variant);
    } else if (bits2 <= 4u) {
        uint lo = (lane < n_u32) ? exl3_nax_rd_u32(pk, lane, al4) : 0u;
        uint u0 = simd_shuffle(lo, ushort(w0_i));
        uint u1 = simd_shuffle(lo, ushort(w1_i));
        uint win = uint(((ulong(u0) << 32u) | ulong(u1)) >> (32u - b0));
        q0 = exl3_nax_decode_code_i8(win >> 16u, variant);
        q1 = exl3_nax_decode_code_i8((win >> (16u - d1)) & 0xFFFFu, variant);
        q2 = exl3_nax_decode_code_i8((win >> (16u - d2)) & 0xFFFFu, variant);
        q3 = exl3_nax_decode_code_i8((win >> (16u - d3)) & 0xFFFFu, variant);
        q4 = exl3_nax_decode_code_i8((win >> (16u - d4)) & 0xFFFFu, variant);
        q5 = exl3_nax_decode_code_i8((win >> (16u - d5)) & 0xFFFFu, variant);
        q6 = exl3_nax_decode_code_i8((win >> (16u - d6)) & 0xFFFFu, variant);
        q7 = exl3_nax_decode_code_i8((win >> (16u - d7)) & 0xFFFFu, variant);
    } else if (bits2 <= 7u) {
        uint lo = (lane < n_u32) ? exl3_nax_rd_u32(pk, lane, al4) : 0u;
        uint u0 = simd_shuffle(lo, ushort(w0_i));
        uint u1 = simd_shuffle(lo, ushort(w1_i));
        uint u2 = simd_shuffle(lo, ushort(w2_i));
        uint rsh = 32u - b0;
        uint w_hi = uint(((ulong(u0) << 32u) | ulong(u1)) >> rsh);
        uint w_lo = uint(((ulong(u1) << 32u) | ulong(u2)) >> rsh);
        ulong win64 = (ulong(w_hi) << 32u) | ulong(w_lo);
        q0 = exl3_nax_decode_code_i8(uint(win64 >> 48u), variant);
        q1 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d1)) & 0xFFFFu, variant);
        q2 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d2)) & 0xFFFFu, variant);
        q3 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d3)) & 0xFFFFu, variant);
        q4 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d4)) & 0xFFFFu, variant);
        q5 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d5)) & 0xFFFFu, variant);
        q6 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d6)) & 0xFFFFu, variant);
        q7 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d7)) & 0xFFFFu, variant);
    } else if (bits2 <= 12u) {
        uint u0 = exl3_nax_rd_u32(pk, w0_i, al4);
        uint u1 = exl3_nax_rd_u32(pk, w1_i, al4);
        uint u2 = exl3_nax_rd_u32(pk, w2_i, al4);
        uint rsh = 32u - b0;
        uint w_hi = uint(((ulong(u0) << 32u) | ulong(u1)) >> rsh);
        uint w_lo = uint(((ulong(u1) << 32u) | ulong(u2)) >> rsh);
        ulong win64 = (ulong(w_hi) << 32u) | ulong(w_lo);
        q0 = exl3_nax_decode_code_i8(uint(win64 >> 48u), variant);
        q1 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d1)) & 0xFFFFu, variant);
        q2 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d2)) & 0xFFFFu, variant);
        q3 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d3)) & 0xFFFFu, variant);
        q4 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d4)) & 0xFFFFu, variant);
        q5 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d5)) & 0xFFFFu, variant);
        q6 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d6)) & 0xFFFFu, variant);
        q7 = exl3_nax_decode_code_i8(uint(win64 >> (48u - d7)) & 0xFFFFu, variant);
    } else {
        uint u0 = exl3_nax_rd_u32(pk, w0_i, al4);
        uint u1 = exl3_nax_rd_u32(pk, w1_i, al4);
        uint u2 = exl3_nax_rd_u32(pk, w2_i, al4);
        uint u3 = exl3_nax_rd_u32(pk, w3_i, al4);
        q0 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d0, bits2), variant);
        q1 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d1, bits2), variant);
        q2 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d2, bits2), variant);
        q3 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d3, bits2), variant);
        q4 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d4, bits2), variant);
        q5 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d5, bits2), variant);
        q6 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d6, bits2), variant);
        q7 = exl3_nax_decode_code_i8(exl3_nax_win_state(u0, u1, u2, u3, b0 + d7, bits2), variant);
    }
    ushort p0_lo = as_type<ushort>(char2(q0, q1));
    ushort p0_hi = as_type<ushort>(char2(q2, q3));
    ushort p1_lo = as_type<ushort>(char2(q4, q5));
    ushort p1_hi = as_type<ushort>(char2(q6, q7));
    ushort o0_lo = simd_shuffle_xor(p0_lo, ushort(1));
    ushort o0_hi = simd_shuffle_xor(p0_hi, ushort(1));
    ushort o1_lo = simd_shuffle_xor(p1_lo, ushort(1));
    ushort o1_hi = simd_shuffle_xor(p1_hi, ushort(1));
    bool odd = (lane & 1u) != 0u;
    uint w0 = odd ? (uint(o0_hi) | (uint(p0_hi) << 16u)) : (uint(p0_lo) | (uint(o0_lo) << 16u));
    uint w1 = odd ? (uint(o1_hi) | (uint(p1_hi) << 16u)) : (uint(p1_lo) | (uint(o1_lo) << 16u));
    *(threadgroup uint *)(ws_dst + r0 * LD + k_off) = w0;
    *(threadgroup uint *)(ws_dst + r1 * LD + k_off) = w1;
}

template <int BN, int NSG, bool OUT_F16 = false>
inline void exl3_nax_gemm_bk64_core(
    device const uint8_t *base_ptr,
    device int8_t *x_i8,
    device const float *x_sc,
    device float *y_h,
    threadgroup int8_t *Wsh,
    uint K, uint N_pad, uint total_rows, uint tk, uint tn,
    uint bits2, uint variant, bool layout_k_major,
    uint first_row, uint tn_base, uint tile_rows,
    uint sg, uint lane)
{
    static_assert((BN == 64 && (NSG == 4 || NSG == 8)) || (BN == 32 && NSG == 2), "EXL3 BK64 NAX geometry");
    constexpr uint LD = 64u;
    constexpr uint TILE_BYTES = uint(BN) * LD;
    constexpr uint TN_SHIFT = (BN == 64) ? 2u : 1u;
    constexpr uint TN_MASK  = (BN == 64) ? 3u : 1u;
    constexpr uint N_ITERS  = uint(BN / 16);

    const uint n_bytes = bits2 * 16u;
    const ulong tks = layout_k_major ? (ulong(tn) * n_bytes) : ulong(n_bytes);
    const ulong tns = layout_k_major ? ulong(n_bytes) : (ulong(tk) * n_bytes);
    const bool al4 = ((uintptr_t(base_ptr) & 3UL) == 0UL);
    const uint tc0 = lane >> 2u;
    const ushort prev_lane = ushort((lane + 31u) & 31u);

    EXL3_NAX_HOIST_WIN(lane, bits2);

    const uint sm = sg * 16u;
    const bool active = (sm < tile_rows);
    const uint sg_rows = active ? min(16u, tile_rows - sm) : 0u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint lr0 = sm + fm;
    const uint lr1 = sm + fm + 8u;
    const bool v0 = active && (lr0 < tile_rows);
    const bool v1 = active && (lr1 < tile_rows);
    const uint gr0 = active ? min(first_row + min(lr0, tile_rows - 1u), total_rows - 1u) : 0u;
    const uint gr1 = active ? min(first_row + min(lr1, tile_rows - 1u), total_rows - 1u) : 0u;
    device int8_t *x_sg = active ? (x_i8 + ulong(first_row + sm) * K) : x_i8;

    const uint t0 = sg;
    const uint t1 = sg + uint(NSG);
    #define EXL3_NAX_DEC_HALF0(TK_B, WS_D) do { \
        exl3_nax_dec_store_ld64(base_ptr, (TK_B) + (t0 >> TN_SHIFT), tn_base + (t0 & TN_MASK), tk, tn, tks, tns, al4, \
                                (WS_D), t0 >> TN_SHIFT, t0 & TN_MASK, bits2, variant, _n_u32, \
                                lane, tc0, prev_lane, w0, w1, w2, w3, b0, d0, d1, d2, d3, d4, d5, d6, d7); \
        if constexpr (NSG == 4 || NSG == 2) { \
            const uint _t2 = sg + uint(NSG * 2); \
            exl3_nax_dec_store_ld64(base_ptr, (TK_B) + (_t2 >> TN_SHIFT), tn_base + (_t2 & TN_MASK), tk, tn, tks, tns, al4, \
                                    (WS_D), _t2 >> TN_SHIFT, _t2 & TN_MASK, bits2, variant, _n_u32, \
                                    lane, tc0, prev_lane, w0, w1, w2, w3, b0, d0, d1, d2, d3, d4, d5, d6, d7); \
        } \
    } while (0)
    #define EXL3_NAX_DEC_HALF1(TK_B, WS_D) do { \
        exl3_nax_dec_store_ld64(base_ptr, (TK_B) + (t1 >> TN_SHIFT), tn_base + (t1 & TN_MASK), tk, tn, tks, tns, al4, \
                                (WS_D), t1 >> TN_SHIFT, t1 & TN_MASK, bits2, variant, _n_u32, \
                                lane, tc0, prev_lane, w0, w1, w2, w3, b0, d0, d1, d2, d3, d4, d5, d6, d7); \
        if constexpr (NSG == 4 || NSG == 2) { \
            const uint _t3 = sg + uint(NSG * 3); \
            exl3_nax_dec_store_ld64(base_ptr, (TK_B) + (_t3 >> TN_SHIFT), tn_base + (_t3 & TN_MASK), tk, tn, tks, tns, al4, \
                                    (WS_D), _t3 >> TN_SHIFT, _t3 & TN_MASK, bits2, variant, _n_u32, \
                                    lane, tc0, prev_lane, w0, w1, w2, w3, b0, d0, d1, d2, d3, d4, d5, d6, d7); \
        } \
    } while (0)

    EXL3_NAX_DEC_HALF0(0u, Wsh);
    EXL3_NAX_DEC_HALF1(0u, Wsh);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Direct device-L1 A-tensor feed + contiguous LD=64 8 KiB GOLD B-tensor (1 barrier, 32 B alloca!) */
    constexpr auto desc = matmul2d_descriptor(
        16, BN, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> gemm_op;
    using a_tensor = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using a_static_t = tensor<device int8_t, extents<int, 64, 16>, tensor_inline>;
    using b_extents = extents<int, 64, BN>;
    using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    const array<int, 2> a_strides = {1, int(K)};

    auto ct_c = gemm_op.template get_destination_cooperative_tensor<a_static_t, b_tensor, int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0;

    for (uint k0 = 0u, cur = 0u; k0 < K; k0 += 64u, cur ^= 1u) {
        const uint next_k = k0 + 64u;
        const bool more = (next_k < K);
        threadgroup int8_t *ws = Wsh + cur * TILE_BYTES;
        threadgroup int8_t *ws_next = Wsh + (cur ^ 1u) * TILE_BYTES;

        if (more) {
            EXL3_NAX_DEC_HALF0(next_k >> 4u, ws_next);
        }
        if (active) {
            b_tensor tB(ws, b_extents());
            if (sg_rows == 16u) {
                a_static_t tA(x_sg + k0, extents<int, 64, 16>(), a_strides);
                gemm_op.run(tA, tB, ct_c);
            } else {
                a_tensor tA(x_sg + k0, dextents<int, 2>(64, int(sg_rows)), a_strides);
                gemm_op.run(tA, tB, ct_c);
            }
        }
        if (more) {
            EXL3_NAX_DEC_HALF1(next_k >> 4u, ws_next);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #undef EXL3_NAX_DEC_HALF0
    #undef EXL3_NAX_DEC_HALF1

    if (!active) return;

    const float w_sc = ((variant == 2u) ? (1.0f / 36.75f) : (1.0f / 31.75f)) * (OUT_F16 ? (1.0f / 128.0f) : 1.0f);
    const float sc0 = x_sc[gr0] * w_sc;
    const float sc1 = x_sc[gr1] * w_sc;
    const uint y_col = tn_base * 16u;
    const bool al16 = ((uintptr_t(y_h) & 15UL) == 0UL) && ((N_pad & 3u) == 0u);
    device half *y_h16 = (device half *)y_h;

    #pragma clang loop unroll(full)
    for (uint ni = 0u; ni < N_ITERS; ++ni) {
        const uint gc = y_col + ni * 16u + fn;
        if (gc + 3u < N_pad) {
            if (v0) {
                const float4 val0(
                    float(ct_c[ni * 8u + 0u]) * sc0,
                    float(ct_c[ni * 8u + 1u]) * sc0,
                    float(ct_c[ni * 8u + 2u]) * sc0,
                    float(ct_c[ni * 8u + 3u]) * sc0);
                if constexpr (OUT_F16) {
                    *(device half4 *)(y_h16 + ulong(gr0) * N_pad + gc) = half4(val0);
                } else {
                    device float *d0 = y_h + ulong(gr0) * N_pad + gc;
                    if (al16) *(device float4 *)d0 = val0;
                    else { d0[0] = val0.x; d0[1] = val0.y; d0[2] = val0.z; d0[3] = val0.w; }
                }
            }
            if (v1) {
                const float4 val1(
                    float(ct_c[ni * 8u + 4u]) * sc1,
                    float(ct_c[ni * 8u + 5u]) * sc1,
                    float(ct_c[ni * 8u + 6u]) * sc1,
                    float(ct_c[ni * 8u + 7u]) * sc1);
                if constexpr (OUT_F16) {
                    *(device half4 *)(y_h16 + ulong(gr1) * N_pad + gc) = half4(val1);
                } else {
                    device float *d1 = y_h + ulong(gr1) * N_pad + gc;
                    if (al16) *(device float4 *)d1 = val1;
                    else { d1[0] = val1.x; d1[1] = val1.y; d1[2] = val1.z; d1[3] = val1.w; }
                }
            }
        }
    }
}

/* Wave 30C NAX-3: 8 KiB GOLD LD=64 Dense EXL3 INT8 NAX Prefill BM=64 BN=64 BK=64 (8,192 B GOLD, L2 Swizzle!) */
struct Exl3NaxDensePrefillP {
    uint M;
    uint K;
    uint N_pad;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint layout_k_major;
};
kernel void be_m5_exl3_prefill_i8_nax_bm64(
    device const uint8_t *trellis [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device const float *x_sc [[buffer(2)]],
    device float *y_h [[buffer(3)]],
    constant Exl3NaxDensePrefillP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint lin = tgid.y * ntg.x + tgid.x;
    uint g_rows = min(4u, ntg.y), full_g = ntg.y / g_rows, blk_sz = ntg.x * g_rows;
    uint bx, by;
    if (lin < full_g * blk_sz) {
        uint gidx = lin / blk_sz, rem = lin - gidx * blk_sz;
        bx = rem / g_rows; by = gidx * g_rows + (rem - bx * g_rows);
    } else {
        uint rem = lin - full_g * blk_sz, tail_r = ntg.y - full_g * g_rows;
        bx = rem / tail_r; by = full_g * g_rows + (rem - bx * tail_r);
    }
    const uint tn_base = bx * 4u, y_row = by * 64u;
    if (tn_base >= p.tn || y_row >= p.M) return;
    threadgroup int8_t Wsh[2u * 64u * 64u] __attribute__((aligned(16))); /* 8,192 B GOLD */
    const uint bits2   = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    exl3_nax_gemm_bk64_core<64, 4>(trellis, x_i8, x_sc, y_h, Wsh, p.K, p.N_pad, p.M, p.tk, p.tn,
                                   bits2, variant, p.layout_k_major != 0u, y_row, tn_base, min(64u, p.M - y_row), sg, lane);
}

/* Wave 30C NAX-4: 8 KiB GOLD LD=64 Dense EXL3 INT8 NAX Prefill BM=128 BN=64 BK=64 (8,192 B GOLD, 69.8+ TOPS!) */
kernel void be_m5_exl3_prefill_i8_nax_bm128(
    device const uint8_t *trellis [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device const float *x_sc [[buffer(2)]],
    device float *y_h [[buffer(3)]],
    constant Exl3NaxDensePrefillP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint lin = tgid.y * ntg.x + tgid.x;
    uint g_rows = min(4u, ntg.y), full_g = ntg.y / g_rows, blk_sz = ntg.x * g_rows;
    uint bx, by;
    if (lin < full_g * blk_sz) {
        uint gidx = lin / blk_sz, rem = lin - gidx * blk_sz;
        bx = rem / g_rows; by = gidx * g_rows + (rem - bx * g_rows);
    } else {
        uint rem = lin - full_g * blk_sz, tail_r = ntg.y - full_g * g_rows;
        bx = rem / tail_r; by = full_g * g_rows + (rem - bx * tail_r);
    }
    const uint tn_base = bx * 4u, y_row = by * 128u;
    if (tn_base >= p.tn || y_row >= p.M) return;
    threadgroup int8_t Wsh[2u * 64u * 64u] __attribute__((aligned(16))); /* 8,192 B GOLD */
    const uint bits2   = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    exl3_nax_gemm_bk64_core<64, 8>(trellis, x_i8, x_sc, y_h, Wsh, p.K, p.N_pad, p.M, p.tk, p.tn,
                                   bits2, variant, p.layout_k_major != 0u, y_row, tn_base, min(128u, p.M - y_row), sg, lane);
}

/* Wave 32B NAX-4B: 8 KiB GOLD LD=64 Dense EXL3 INT8 NAX Prefill BM=128 BN=64 BK=64 with FP16 (1/128-prescaled) y_h!
 *   - Halves intermediate y_h DRAM write (in bm128) & read (in be_m_exl3_fwht128_batched mode=2)!
 *   - Keeps exact 8,192 B GOLD TG SRAM & 32 int32 accs/thread (zero register/occupancy cliff!). */
kernel void be_m5_exl3_prefill_i8_nax_bm128_f16(
    device const uint8_t *trellis [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device const float *x_sc [[buffer(2)]],
    device float *y_h [[buffer(3)]],
    constant Exl3NaxDensePrefillP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint lin = tgid.y * ntg.x + tgid.x;
    uint g_rows = min(4u, ntg.y), full_g = ntg.y / g_rows, blk_sz = ntg.x * g_rows;
    uint bx, by;
    if (lin < full_g * blk_sz) {
        uint gidx = lin / blk_sz, rem = lin - gidx * blk_sz;
        bx = rem / g_rows; by = gidx * g_rows + (rem - bx * g_rows);
    } else {
        uint rem = lin - full_g * blk_sz, tail_r = ntg.y - full_g * g_rows;
        bx = rem / tail_r; by = full_g * g_rows + (rem - bx * tail_r);
    }
    const uint tn_base = bx * 4u, y_row = by * 128u;
    if (tn_base >= p.tn || y_row >= p.M) return;
    threadgroup int8_t Wsh[2u * 64u * 64u] __attribute__((aligned(16))); /* 8,192 B GOLD */
    const uint bits2   = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    const uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    exl3_nax_gemm_bk64_core<64, 8, true>(trellis, x_i8, x_sc, y_h, Wsh, p.K, p.N_pad, p.M, p.tk, p.tn,
                                         bits2, variant, p.layout_k_major != 0u, y_row, tn_base, min(128u, p.M - y_row), sg, lane);
}

/* Zero-dynamic-shuffle CSR sorted segment scheduler (returns int3{row, expert, tile_rows}, 0 alloca!) */
template<int BM>
inline __attribute__((always_inline)) int3 exl3_nax_schedule_row_tile(
    device const int *offsets,
    int experts,
    int routes,
    int tile,
    uint lane)
{
    int tiles_before = 0;
    for (int e = 0; e < experts; e += 32) {
        int g = e + int(lane);
        int start = routes, end = routes;
        if (g < experts) {
            start = clamp(offsets[g], 0, routes);
            end   = clamp(offsets[g + 1], 0, routes);
        }
        int cnt = max(0, end - start);
        int n_tiles = (cnt + BM - 1) / BM;
        int tiles_through = tiles_before + simd_prefix_inclusive_sum(n_tiles);
        int owner = int(simd_sum(int(tiles_through <= tile)));
        if (owner < 32) {
            int expert = e + owner;
            if (expert >= experts) return int3(0, 0, 0);
            int g_start = clamp(offsets[expert], 0, routes);
            int g_end   = clamp(offsets[expert + 1], 0, routes);
            int g_before = simd_sum((int(lane) == owner) ? (tiles_through - n_tiles) : 0);
            int row = g_start + (tile - g_before) * BM;
            int tile_rows = min(BM, g_end - row);
            return int3(row, expert, max(0, tile_rows));
        }
        tiles_before += simd_sum(n_tiles);
    }
    return int3(0, 0, 0);
}

struct Exl3NaxSortedPrefillP {
    uint routes;
    uint K;
    uint N_pad;
    uint E;
    uint tk;
    uint tn;
    uint bits2;
    uint variant;
    uint use_offset_table;
    uint has_per_expert_cb;
    uint layout_k_major;
    uint _pad0;
    ulong trellis_stride_bytes;
};

template<int BM, int BN, int NSG>
inline void exl3_nax_sorted_prefill_alu_core(
    device const uint8_t *trellis_base,
    device int8_t *x_i8,
    device const float *x_sc,
    device const int *offsets,
    device const ulong *expert_trellis_offs,
    device const ulong *cb_offs,
    device float *y_h,
    constant Exl3NaxSortedPrefillP &p,
    threadgroup int8_t *Wsh,
    uint2 tgid,
    uint lane,
    uint sg)
{
    constexpr uint NTILES_N = uint(BN / 16);
    const uint tn_base = tgid.x * NTILES_N;
    if (tn_base >= p.tn) return;

    const int3 sched = exl3_nax_schedule_row_tile<BM>(offsets, int(p.E), int(p.routes), int(tgid.y), lane);
    if (sched.z <= 0) return;
    const uint first_row = uint(sched.x), eid = uint(sched.y), tile_rows = uint(sched.z);

    uint bits2   = (FC_BITS2 != 0u) ? FC_BITS2 : p.bits2;
    uint variant = (FC_VARIANT != 255u) ? FC_VARIANT : p.variant;
    if (FC_BITS2 == 0u && p.has_per_expert_cb != 0u) {
        ulong me = cb_offs[eid];
        if ((me & 0xFFul) != 0ul) bits2 = uint(me & 0xFFul);
    }
    if (FC_VARIANT == 255u && p.has_per_expert_cb != 0u) {
        ulong me = cb_offs[eid];
        if (((me >> 8u) & 0xFFul) != 0xFFul) variant = uint((me >> 8u) & 0xFFul);
    }

    device const uint8_t *w_e = trellis_base + ((p.use_offset_table != 0u)
        ? expert_trellis_offs[eid] : (ulong(eid) * p.trellis_stride_bytes));
    exl3_nax_gemm_bk64_core<BN, NSG>(w_e, x_i8, x_sc, y_h, Wsh, p.K, p.N_pad, p.routes, p.tk, p.tn,
                                     bits2, variant, p.layout_k_major != 0u, first_row, tn_base, tile_rows, sg, lane);
}

/* Wave 30C NAX-5a: 4 KiB GOLD LD=64 Sorted MoE BM=16 BN=32 BK=64 (2 SGs=64 thr, 4,096 B GOLD!) */
kernel void be_m5_exl3_sorted_prefill_i8_nax_m16(
    device const uint8_t *trellis_base [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device const float *x_sc [[buffer(2)]],
    device const int *offsets [[buffer(3)]],
    device const ulong *expert_trellis_offs [[buffer(4)]],
    device const ulong *cb_offs [[buffer(5)]],
    device float *y_h [[buffer(6)]],
    constant Exl3NaxSortedPrefillP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Wsh[2 * 32 * 64] __attribute__((aligned(16))); /* 4,096 B GOLD */
    exl3_nax_sorted_prefill_alu_core<16, 32, 2>(trellis_base, x_i8, x_sc, offsets, expert_trellis_offs,
                                                cb_offs, y_h, p, Wsh, tgid, lane, sg);
}

/* Wave 30C NAX-5b: 8 KiB GOLD LD=64 Sorted MoE BM=32 BN=64 BK=64 (4 SGs=128 thr, 8,192 B GOLD!) */
kernel void be_m5_exl3_sorted_prefill_i8_nax_m32(
    device const uint8_t *trellis_base [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device const float *x_sc [[buffer(2)]],
    device const int *offsets [[buffer(3)]],
    device const ulong *expert_trellis_offs [[buffer(4)]],
    device const ulong *cb_offs [[buffer(5)]],
    device float *y_h [[buffer(6)]],
    constant Exl3NaxSortedPrefillP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Wsh[2 * 64 * 64] __attribute__((aligned(16))); /* 8,192 B GOLD */
    exl3_nax_sorted_prefill_alu_core<32, 64, 4>(trellis_base, x_i8, x_sc, offsets, expert_trellis_offs,
                                                cb_offs, y_h, p, Wsh, tgid, lane, sg);
}

/* Wave 30C NAX-6: 8 KiB GOLD LD=64 Sorted MoE BM=64 BN=64 BK=64 (4 SGs=128 thr, 8,192 B GOLD!) */
kernel void be_m5_exl3_sorted_prefill_i8_nax_m64(
    device const uint8_t *trellis_base [[buffer(0)]],
    device int8_t *x_i8 [[buffer(1)]],
    device const float *x_sc [[buffer(2)]],
    device const int *offsets [[buffer(3)]],
    device const ulong *expert_trellis_offs [[buffer(4)]],
    device const ulong *cb_offs [[buffer(5)]],
    device float *y_h [[buffer(6)]],
    constant Exl3NaxSortedPrefillP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Wsh[2 * 64 * 64] __attribute__((aligned(16))); /* 8,192 B GOLD */
    exl3_nax_sorted_prefill_alu_core<64, 64, 4>(trellis_base, x_i8, x_sc, offsets, expert_trellis_offs,
                                                cb_offs, y_h, p, Wsh, tgid, lane, sg);
}
)MSL";

/* ============================================================================
 * Wave 20A Public Codebook / Side-Vector Types & Zero-Copy .basalt / Safetensors Reader
 * ============================================================================ */

enum BeExl3CodebookKind : uint32_t {
    BE_EXL3_CB_MCG   = 0u,
    BE_EXL3_CB_MUL1  = 1u,
    BE_EXL3_CB_3INST = 2u,
};

enum BeExl3SideDtype : uint32_t {
    BE_EXL3_SIDE_F32        = 0u,
    BE_EXL3_SIDE_F16        = 1u,
    BE_EXL3_SIDE_PACKED_U16 = 2u,
};

static inline uint32_t be_exl3_cb_to_variant(BeExl3CodebookKind cb) {
    if (cb == BE_EXL3_CB_MUL1) return 2u;
    if (cb == BE_EXL3_CB_MCG)  return 1u;
    return 0u;
}

static inline BeExl3CodebookKind be_exl3_variant_to_cb(uint32_t variant) {
    if (variant == 2u) return BE_EXL3_CB_MUL1;
    if (variant == 1u) return BE_EXL3_CB_MCG;
    return BE_EXL3_CB_3INST;
}

static inline uint64_t be_exl3_pack_cb_meta(uint32_t bits2, BeExl3CodebookKind cb) {
    return (uint64_t)(bits2 & 0xFFu) | ((uint64_t)(be_exl3_cb_to_variant(cb) & 0xFFu) << 8u);
}

static inline uint64_t be_exl3_pack_variant_meta(uint32_t bits2, uint32_t variant) {
    return (uint64_t)(bits2 & 0xFFu) | ((uint64_t)(variant & 0xFFu) << 8u);
}

enum BeBasaltContainerKind : uint32_t {
    BE_BASALT_KIND_UNKNOWN     = 0u,
    BE_BASALT_KIND_SAFETENSORS = 1u,
    BE_BASALT_KIND_BASALTMF    = 2u,
};

enum BeBasaltStatus : uint32_t {
    BE_BASALT_OK                   = 0u,
    BE_BASALT_ERR_IO               = 1u,
    BE_BASALT_ERR_TOO_SMALL        = 2u,
    BE_BASALT_ERR_BAD_MAGIC        = 3u,
    BE_BASALT_ERR_UNSUPPORTED_VER  = 4u,
    BE_BASALT_ERR_SCHEMA_REQUIRED  = 5u,
    BE_BASALT_ERR_MALFORMED_INDEX  = 6u,
};

struct BeBasaltTensorEntry {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t data_offset = 0u; /* absolute file byte offset */
    uint64_t byte_size   = 0u;
};

struct BeBasaltExl3Module {
    std::string prefix;
    uint64_t trellis_offset = 0u;
    uint64_t trellis_bytes  = 0u;
    uint64_t su_offset      = 0u;
    uint64_t su_bytes       = 0u;
    uint64_t sv_offset      = 0u;
    uint64_t sv_bytes       = 0u;
    uint32_t tk             = 0u;
    uint32_t tn             = 0u;
    uint32_t bits2          = 0u;
    BeExl3CodebookKind codebook = BE_EXL3_CB_MCG;
    BeExl3SideDtype su_dtype    = BE_EXL3_SIDE_F16;
    BeExl3SideDtype sv_dtype    = BE_EXL3_SIDE_F16;
    bool has_su = false;
    bool has_sv = false;
};

/* Zero-copy mmap single-file .basalt / Safetensors EXL3 container reader:
 *   - Probes exact "BASALTMF" 8-byte magic + u32 version (64 KiB header, 2 MiB section alignment)
 *     and reports structured error if binary section schema/version is unsupported (never guesses!).
 *   - Probes and parses standard Safetensors headers cleanly in-place with zero external JSON deps,
 *     automatically indexing EXL3 modules (.trellis, .suh/.su, .svh/.sv, .mul1/.mcg) including
 *     384E individual expert tensors (layers.{l}.ffn.experts.{e}.{w1,w2,w3}.*). */
struct BeBasaltReader {
    static constexpr size_t kBasaltHeaderBytes = 65536u;
    static constexpr size_t kBasaltSectionAlign = 2097152u;

    int fd_ = -1;
    uint8_t *map_ = nullptr;
    size_t file_size_ = 0u;
    BeBasaltContainerKind kind_ = BE_BASALT_KIND_UNKNOWN;
    BeBasaltStatus status_ = BE_BASALT_OK;
    uint32_t format_version_ = 0u;
    std::string error_msg_;
    std::vector<BeBasaltTensorEntry> tensors_;
    std::unordered_map<std::string, size_t> tensor_by_name_;
    std::vector<BeBasaltExl3Module> exl3_modules_;

    BeBasaltReader() = default;
    ~BeBasaltReader() { close(); }
    BeBasaltReader(const BeBasaltReader &) = delete;
    BeBasaltReader &operator=(const BeBasaltReader &) = delete;
    BeBasaltReader(BeBasaltReader &&o) noexcept { *this = std::move(o); }
    BeBasaltReader &operator=(BeBasaltReader &&o) noexcept {
        if (this != &o) {
            close();
            fd_ = o.fd_; o.fd_ = -1;
            map_ = o.map_; o.map_ = nullptr;
            file_size_ = o.file_size_; o.file_size_ = 0u;
            kind_ = o.kind_; o.kind_ = BE_BASALT_KIND_UNKNOWN;
            status_ = o.status_; o.status_ = BE_BASALT_OK;
            format_version_ = o.format_version_; o.format_version_ = 0u;
            error_msg_ = std::move(o.error_msg_);
            tensors_ = std::move(o.tensors_);
            tensor_by_name_ = std::move(o.tensor_by_name_);
            exl3_modules_ = std::move(o.exl3_modules_);
        }
        return *this;
    }

    void close() {
        if (map_ && map_ != MAP_FAILED && file_size_ > 0u) {
            ::munmap(map_, file_size_);
        }
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        map_ = nullptr;
        file_size_ = 0u;
        kind_ = BE_BASALT_KIND_UNKNOWN;
        status_ = BE_BASALT_OK;
        format_version_ = 0u;
        error_msg_.clear();
        tensors_.clear();
        tensor_by_name_.clear();
        exl3_modules_.clear();
    }

    bool is_open() const { return map_ != nullptr && file_size_ > 0u; }
    BeBasaltContainerKind kind() const { return kind_; }
    BeBasaltStatus status() const { return status_; }
    uint32_t version() const { return format_version_; }
    size_t file_size() const { return file_size_; }
    const uint8_t *data() const { return map_; }
    const std::string &error_message() const { return error_msg_; }
    const std::vector<BeBasaltTensorEntry> &tensors() const { return tensors_; }
    const std::vector<BeBasaltExl3Module> &exl3_modules() const { return exl3_modules_; }

    const BeBasaltTensorEntry *find_tensor(const std::string &name) const {
        auto it = tensor_by_name_.find(name);
        return (it != tensor_by_name_.end()) ? &tensors_[it->second] : nullptr;
    }

    id<MTLBuffer> new_zero_copy_metal_buffer(id<MTLDevice> dev, uint64_t byte_offset, uint64_t byte_len) const {
        if (!dev || !map_ || byte_offset + byte_len > file_size_ || byte_len == 0u) return nil;
        const size_t page_sz = (size_t)::getpagesize();
        if ((byte_offset % page_sz) != 0u || ((uintptr_t)(map_ + byte_offset) % page_sz) != 0u) return nil;
        const size_t aligned_len = ((size_t)byte_len + page_sz - 1u) & ~(page_sz - 1u);
        if (byte_offset + aligned_len > file_size_) return nil;
        return [dev newBufferWithBytesNoCopy:(void *)(map_ + byte_offset)
                                      length:aligned_len
                                     options:MTLResourceStorageModeShared
                                 deallocator:nil];
    }

    static uint32_t read_le32(const uint8_t *p) {
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
    }
    static uint64_t read_le64(const uint8_t *p) {
        return (uint64_t)read_le32(p) | ((uint64_t)read_le32(p + 4) << 32u);
    }

    bool open(const std::string &path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            status_ = BE_BASALT_ERR_IO;
            error_msg_ = "Failed to open file: " + path;
            return false;
        }
        struct stat st;
        if (::fstat(fd_, &st) != 0 || st.st_size < 16) {
            status_ = BE_BASALT_ERR_TOO_SMALL;
            error_msg_ = "File too small for EXL3/Basalt container header";
            ::close(fd_); fd_ = -1;
            return false;
        }
        file_size_ = (size_t)st.st_size;
        void *p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            status_ = BE_BASALT_ERR_IO;
            error_msg_ = "mmap(PROT_READ, MAP_PRIVATE) failed";
            ::close(fd_); fd_ = -1; file_size_ = 0u;
            return false;
        }
        map_ = static_cast<uint8_t *>(p);
        return probe_and_parse_();
    }

    bool parse_memory_view(const uint8_t *buf, size_t len) {
        close();
        if (!buf || len < 16u) {
            status_ = BE_BASALT_ERR_TOO_SMALL;
            error_msg_ = "Buffer too small for EXL3/Basalt container header";
            return false;
        }
        map_ = const_cast<uint8_t *>(buf);
        file_size_ = len;
        fd_ = -2; /* non-owning view: munmap skipped if fd_ == -2? Mark via helper */
        bool ok = probe_and_parse_();
        if (fd_ == -2) { map_ = nullptr; file_size_ = 0u; fd_ = -1; }
        return ok;
    }

private:
    static void skip_ws_(const char *s, size_t n, size_t &pos) {
        while (pos < n && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }
    static bool parse_jstr_(const char *s, size_t n, size_t &pos, std::string &out) {
        skip_ws_(s, n, pos);
        if (pos >= n || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < n) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < n) {
                char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    static bool parse_ju64_(const char *s, size_t n, size_t &pos, uint64_t &out) {
        skip_ws_(s, n, pos);
        if (pos >= n || !std::isdigit((unsigned char)s[pos])) return false;
        uint64_t v = 0u;
        while (pos < n && std::isdigit((unsigned char)s[pos])) {
            v = v * 10u + (uint64_t)(s[pos++] - '0');
        }
        out = v;
        return true;
    }
    static bool skip_jval_(const char *s, size_t n, size_t &pos) {
        skip_ws_(s, n, pos);
        if (pos >= n) return false;
        char c = s[pos];
        if (c == '"') { std::string tmp; return parse_jstr_(s, n, pos, tmp); }
        if (c == '{' || c == '[') {
            char open_c = c, close_c = (c == '{') ? '}' : ']';
            int depth = 0;
            while (pos < n) {
                char ch = s[pos++];
                if (ch == '"') {
                    --pos; std::string tmp; if (!parse_jstr_(s, n, pos, tmp)) return false;
                } else if (ch == open_c) {
                    ++depth;
                } else if (ch == close_c) {
                    if (--depth == 0) return true;
                }
            }
            return false;
        }
        while (pos < n && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && !std::isspace((unsigned char)s[pos])) ++pos;
        return true;
    }

    bool parse_safetensors_at_(uint64_t base_off) {
        if (base_off + 10u > file_size_) {
            status_ = BE_BASALT_ERR_TOO_SMALL;
            error_msg_ = "Truncated safetensors header";
            return false;
        }
        const uint64_t hdr_len = read_le64(map_ + base_off);
        const uint64_t data_base = base_off + 8u + hdr_len;
        if (hdr_len < 2u || hdr_len > (128ull << 20u) || data_base > file_size_) {
            status_ = BE_BASALT_ERR_MALFORMED_INDEX;
            error_msg_ = "Invalid safetensors header length";
            return false;
        }
        const char *js = reinterpret_cast<const char *>(map_ + base_off + 8u);
        size_t pos = 0u, n = (size_t)hdr_len;
        skip_ws_(js, n, pos);
        if (pos >= n || js[pos] != '{') {
            status_ = BE_BASALT_ERR_MALFORMED_INDEX;
            error_msg_ = "Safetensors header does not begin with JSON object";
            return false;
        }
        ++pos;
        while (pos < n) {
            skip_ws_(js, n, pos);
            if (pos < n && js[pos] == '}') break;
            std::string key;
            if (!parse_jstr_(js, n, pos, key)) { status_ = BE_BASALT_ERR_MALFORMED_INDEX; error_msg_ = "Malformed JSON key"; return false; }
            skip_ws_(js, n, pos);
            if (pos >= n || js[pos++] != ':') { status_ = BE_BASALT_ERR_MALFORMED_INDEX; error_msg_ = "Expected ':' after key"; return false; }
            if (key == "__metadata__") {
                if (!skip_jval_(js, n, pos)) { status_ = BE_BASALT_ERR_MALFORMED_INDEX; error_msg_ = "Malformed __metadata__"; return false; }
            } else {
                skip_ws_(js, n, pos);
                if (pos >= n || js[pos++] != '{') { status_ = BE_BASALT_ERR_MALFORMED_INDEX; error_msg_ = "Expected tensor object"; return false; }
                BeBasaltTensorEntry e;
                e.name = key;
                uint64_t o0 = 0u, o1 = 0u;
                bool has_offs = false;
                while (pos < n) {
                    skip_ws_(js, n, pos);
                    if (pos < n && js[pos] == '}') { ++pos; break; }
                    std::string fk;
                    if (!parse_jstr_(js, n, pos, fk)) { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                    skip_ws_(js, n, pos);
                    if (pos >= n || js[pos++] != ':') { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                    if (fk == "dtype") {
                        if (!parse_jstr_(js, n, pos, e.dtype)) { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                    } else if (fk == "shape") {
                        skip_ws_(js, n, pos);
                        if (pos >= n || js[pos++] != '[') { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                        while (pos < n) {
                            skip_ws_(js, n, pos);
                            if (pos < n && js[pos] == ']') { ++pos; break; }
                            uint64_t dim = 0u;
                            if (!parse_ju64_(js, n, pos, dim)) { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                            e.shape.push_back(dim);
                            skip_ws_(js, n, pos);
                            if (pos < n && js[pos] == ',') ++pos;
                        }
                    } else if (fk == "data_offsets") {
                        skip_ws_(js, n, pos);
                        if (pos >= n || js[pos++] != '[') { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                        if (!parse_ju64_(js, n, pos, o0)) { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                        skip_ws_(js, n, pos);
                        if (pos >= n || js[pos++] != ',') { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                        if (!parse_ju64_(js, n, pos, o1)) { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                        skip_ws_(js, n, pos);
                        if (pos >= n || js[pos++] != ']') { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                        has_offs = true;
                    } else {
                        if (!skip_jval_(js, n, pos)) { status_ = BE_BASALT_ERR_MALFORMED_INDEX; return false; }
                    }
                    skip_ws_(js, n, pos);
                    if (pos < n && js[pos] == ',') ++pos;
                }
                if (!has_offs || o1 < o0 || data_base + o1 > file_size_) {
                    status_ = BE_BASALT_ERR_MALFORMED_INDEX;
                    error_msg_ = "Out-of-bounds tensor data_offsets for " + e.name;
                    return false;
                }
                e.data_offset = data_base + o0;
                e.byte_size   = o1 - o0;
                tensor_by_name_[e.name] = tensors_.size();
                tensors_.push_back(std::move(e));
            }
            skip_ws_(js, n, pos);
            if (pos < n && js[pos] == ',') ++pos;
        }
        build_exl3_module_index_();
        status_ = BE_BASALT_OK;
        return true;
    }

    void build_exl3_module_index_() {
        exl3_modules_.clear();
        const std::string kSuffix = ".trellis";
        for (const auto &t : tensors_) {
            if (t.name.size() <= kSuffix.size()) continue;
            if (t.name.compare(t.name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;
            if (t.shape.size() != 3u) continue;
            BeBasaltExl3Module m;
            m.prefix = t.name.substr(0u, t.name.size() - kSuffix.size());
            m.trellis_offset = t.data_offset;
            m.trellis_bytes  = t.byte_size;
            m.tk = (uint32_t)t.shape[0];
            m.tn = (uint32_t)t.shape[1];
            m.bits2 = (uint32_t)(t.shape[2] / 8u);
            if (find_tensor(m.prefix + ".mul1"))      m.codebook = BE_EXL3_CB_MUL1;
            else if (find_tensor(m.prefix + ".mcg"))  m.codebook = BE_EXL3_CB_MCG;
            else                                      m.codebook = BE_EXL3_CB_3INST;
            auto bind_side = [&](const std::string &sh, const std::string &sp,
                                 uint64_t &off, uint64_t &sz, BeExl3SideDtype &dt, bool &has) {
                if (const auto *th = find_tensor(sh)) {
                    off = th->data_offset; sz = th->byte_size;
                    dt = (th->dtype == "F32") ? BE_EXL3_SIDE_F32 : BE_EXL3_SIDE_F16;
                    has = true;
                } else if (const auto *tp = find_tensor(sp)) {
                    off = tp->data_offset; sz = tp->byte_size;
                    dt = (tp->dtype == "F32") ? BE_EXL3_SIDE_F32
                       : ((tp->dtype == "F16") ? BE_EXL3_SIDE_F16 : BE_EXL3_SIDE_PACKED_U16);
                    has = true;
                }
            };
            bind_side(m.prefix + ".suh", m.prefix + ".su", m.su_offset, m.su_bytes, m.su_dtype, m.has_su);
            bind_side(m.prefix + ".svh", m.prefix + ".sv", m.sv_offset, m.sv_bytes, m.sv_dtype, m.has_sv);
            exl3_modules_.push_back(std::move(m));
        }
    }

    bool probe_and_parse_() {
        if (file_size_ >= 12u && std::memcmp(map_, "BASALTMF", 8u) == 0) {
            kind_ = BE_BASALT_KIND_BASALTMF;
            format_version_ = read_le32(map_ + 8u);
            if (file_size_ < kBasaltHeaderBytes) {
                status_ = BE_BASALT_ERR_TOO_SMALL;
                error_msg_ = "BASALTMF file smaller than 64 KiB header block";
                return false;
            }
            if (format_version_ != 2u && format_version_ != 3u) {
                status_ = BE_BASALT_ERR_UNSUPPORTED_VER;
                error_msg_ = "Unsupported BASALTMF container version " + std::to_string(format_version_) +
                             " (expected v2 single-file or v3 multi-part)";
                return false;
            }
            /* Check if an aligned embedded Safetensors section starts at kBasaltSectionAlign (2 MiB);
             * otherwise return structured BE_BASALT_ERR_SCHEMA_REQUIRED without guessing binary section structs. */
            if (file_size_ > kBasaltSectionAlign + 16u) {
                const uint64_t hl = read_le64(map_ + kBasaltSectionAlign);
                if (hl >= 2u && hl < (128ull << 20u) && kBasaltSectionAlign + 8u + hl <= file_size_ &&
                    map_[kBasaltSectionAlign + 8u] == '{') {
                    return parse_safetensors_at_(kBasaltSectionAlign);
                }
            }
            status_ = BE_BASALT_ERR_SCHEMA_REQUIRED;
            error_msg_ = "Detected BASALTMF v" + std::to_string(format_version_) +
                         " pack (" + std::to_string(file_size_) +
                         " B): binary section index requires explicit pack schema (refusing unverified offset guess)";
            return false;
        }
        const uint64_t hdr_len = read_le64(map_);
        if (hdr_len >= 2u && hdr_len < (128ull << 20u) && 8u + hdr_len <= file_size_ && map_[8] == '{') {
            kind_ = BE_BASALT_KIND_SAFETENSORS;
            format_version_ = 1u;
            return parse_safetensors_at_(0u);
        }
        kind_ = BE_BASALT_KIND_UNKNOWN;
        status_ = BE_BASALT_ERR_BAD_MAGIC;
        error_msg_ = "Unrecognized container magic (expected BASALTMF or Safetensors EXL3)";
        return false;
    }
};

struct MetalExl3Engine {
    id<MTLDevice> dev = nil;
    id<MTLLibrary> lib = nil;
    id<MTLLibrary> lib_nax = nil;
    id<MTLComputePipelineState> p_rot128 = nil;
    id<MTLComputePipelineState> p_rot128_qi8 = nil;
    id<MTLComputePipelineState> p_rot128_batched = nil;
    id<MTLComputePipelineState> p_fused_m1_gen = nil;
    id<MTLComputePipelineState> p_fused_m1_b8[3] = {nil, nil, nil};
    id<MTLComputePipelineState> p_fused_fwht_m1 = nil;
    id<MTLComputePipelineState> p_fused_fwht_m8 = nil;
    id<MTLComputePipelineState> p_fused_fgu_m1 = nil;
    id<MTLComputePipelineState> p_fused_qkv_m1 = nil;
    id<MTLComputePipelineState> p_moe_fgu_m1 = nil;
    id<MTLComputePipelineState> p_moe_fgu_m8 = nil;
    id<MTLComputePipelineState> p_moe_down_m1 = nil;
    id<MTLComputePipelineState> p_moe_down_m8 = nil;
    id<MTLComputePipelineState> p_moe_prerot = nil;
    id<MTLComputePipelineState> p_moe_fgu_prerot_m1 = nil;
    id<MTLComputePipelineState> p_moe_down_prerot_m1 = nil;
    id<MTLComputePipelineState> p_moe_rot_f32_sorted = nil;
    id<MTLComputePipelineState> p_ogrp_prerot_bf16 = nil;
    id<MTLComputePipelineState> p_ogrp_m1 = nil;
    id<MTLComputePipelineState> p_dense_prerot_m1 = nil;
    id<MTLComputePipelineState> p_splitk_out_m1 = nil;
    id<MTLComputePipelineState> p_moe_m3_h8x8 = nil;
    id<MTLComputePipelineState> p_moe_out = nil;
    id<MTLComputePipelineState> p_m3_h8x8 = nil;
    id<MTLComputePipelineState> p_gemv_m1 = nil;
    id<MTLComputePipelineState> p_gemv_m1_b8[3] = {nil, nil, nil};
    id<MTLComputePipelineState> p_gemv_bm8 = nil;
    id<MTLComputePipelineState> p_deq_bf16 = nil;
    id<MTLComputePipelineState> p_deq_i8 = nil;
    id<MTLComputePipelineState> p_nax_i8 = nil;
    id<MTLComputePipelineState> p_nax_rot_q8 = nil;
    id<MTLComputePipelineState> p_nax_rot_q8_h16 = nil;
    id<MTLComputePipelineState> p_nax_mlp_act_rot_q8_h16 = nil;
    id<MTLComputePipelineState> p_nax_rot_q8_sorted = nil;
    id<MTLComputePipelineState> p_nax_prefill_bm64 = nil;
    id<MTLComputePipelineState> p_nax_prefill_bm128 = nil;
    id<MTLComputePipelineState> p_nax_prefill_bm128_f16 = nil;
    id<MTLComputePipelineState> p_nax_sorted_m16 = nil;
    id<MTLComputePipelineState> p_nax_sorted_m32 = nil;
    id<MTLComputePipelineState> p_nax_sorted_m64 = nil;
    id<MTLComputePipelineState> p_emb_1d = nil;
    /* Lazy-cached per-(bits2=0,2..16, variant=0..2) specialized PSOs (slot 0 = hetero bits2 + specialized variant!) */
    id<MTLComputePipelineState> c_fused_m1[17][3]           = {};
    id<MTLComputePipelineState> c_fused_fwht_m1[17][3]      = {};
    id<MTLComputePipelineState> c_fused_fwht_m8[17][3]      = {};
    id<MTLComputePipelineState> c_fused_fgu_m1[17][3]       = {};
    id<MTLComputePipelineState> c_fused_qkv_m1[17][3]       = {};
    id<MTLComputePipelineState> c_moe_fgu_m1[17][3]         = {};
    id<MTLComputePipelineState> c_moe_fgu_m8[17][3]         = {};
    id<MTLComputePipelineState> c_moe_down_m1[17][3]        = {};
    id<MTLComputePipelineState> c_moe_down_m8[17][3]        = {};
    id<MTLComputePipelineState> c_moe_fgu_prerot_m1[17][3]  = {};
    id<MTLComputePipelineState> c_moe_down_prerot_m1[17][3] = {};
    id<MTLComputePipelineState> c_ogrp_m1[17][3]            = {};
    id<MTLComputePipelineState> c_dense_prerot_m1[17][3]    = {};
    id<MTLComputePipelineState> c_moe_m3_h8x8[17][3]        = {};
    id<MTLComputePipelineState> c_m3_h8x8[17][3]            = {};
    id<MTLComputePipelineState> c_gemv_m1[17][3]            = {};
    id<MTLComputePipelineState> c_gemv_bm8[17][3]           = {};
    id<MTLComputePipelineState> c_deq_bf16[17][3]           = {};
    id<MTLComputePipelineState> c_deq_i8[17][3]             = {};
    id<MTLComputePipelineState> c_nax_i8[17][3]             = {};
    id<MTLComputePipelineState> c_nax_bm64[17][3]           = {};
    id<MTLComputePipelineState> c_nax_bm128[17][3]          = {};
    id<MTLComputePipelineState> c_nax_bm128_f16[17][3]      = {};
    id<MTLComputePipelineState> c_nax_sorted_m16[17][3]     = {};
    id<MTLComputePipelineState> c_nax_sorted_m32[17][3]     = {};
    id<MTLComputePipelineState> c_nax_sorted_m64[17][3]     = {};
    uint32_t prewarmed_dense_mask_[17] = {};
    bool has_nax_ = false;
    BeMetalAotLibraryCache *aot_cache_ = nullptr;
    std::unique_ptr<BeMetalAotLibraryCache> owned_aot_;
    /* Shared-su cache tag (pointer + FNV1a content hash) for I8QuantCacheKey reuse across QKV / Gate+Up */
    id<MTLBuffer> cached_su_ = nil;
    uint64_t cached_su_hash_ = 0ULL;

    bool has_nax() const { return has_nax_ && lib_nax != nil; }

    /* Pre-specialize dense EXL3 pipelines for a model's (bits2, variant) at load time
     * so short-prompt TTFT never pays cold function-constant PSO compilation latency. */
    void prewarm_dense(uint32_t b2, uint32_t var) {
        if (b2 < 2u || b2 > 16u || var >= 3u) return;
        const uint32_t bit = 1u << var;
        if ((prewarmed_dense_mask_[b2] & bit) != 0u) return;
        prewarmed_dense_mask_[b2] |= bit;
        (void)get_fused_fwht_m1(b2, var);
        (void)get_fused_fwht_m8(b2, var);
        (void)get_fused_fgu_m1(b2, var);
        (void)get_dense_prerot_m1(b2, var);
        (void)get_m3_h8x8(b2, var);
        if (has_nax()) {
            (void)get_nax_bm64(b2, var);
            (void)get_nax_bm128(b2, var);
            (void)get_nax_bm128_f16(b2, var);
            (void)get_nax_i8(b2, var);
        }
    }

    id<MTLComputePipelineState> mk_fc_lib(id<MTLLibrary> L, const char *nm, uint32_t b2, uint32_t var) {
        if (!dev || !L) return nil;
        if (aot_cache_) {
            BeMetalFuncConstants fc;
            fc.set_u32(0, b2);
            fc.set_u32(1, var);
            return aot_cache_->get_pso("exl3", L, nm, (L == lib_nax), fc.values, fc.hash);
        }
        MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&b2  type:MTLDataTypeUInt atIndex:0];
        [fcv setConstantValue:&var type:MTLDataTypeUInt atIndex:1];
        NSError *fe = nil;
        id<MTLFunction> fn = [L newFunctionWithName:[NSString stringWithUTF8String:nm] constantValues:fcv error:&fe];
        if (!fn) { fprintf(stderr, "Missing EXL3 FC fn %s: %s\n", nm, [[fe localizedDescription] UTF8String]); return nil; }
        return [dev newComputePipelineStateWithFunction:fn error:nil];
    }
    id<MTLComputePipelineState> mk_fc(const char *nm, uint32_t b2, uint32_t var) {
        return mk_fc_lib(lib, nm, b2, var);
    }

    id<MTLComputePipelineState> get_fused_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_fused_m1[b2][var]) c_fused_m1[b2][var] = mk_fc("be_m_exl3_fused_gemv_m1", b2, var);
            if (c_fused_m1[b2][var]) return c_fused_m1[b2][var];
        }
        return p_fused_m1_gen;
    }
    id<MTLComputePipelineState> get_fused_fwht_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_fused_fwht_m1[b2][var]) c_fused_fwht_m1[b2][var] = mk_fc("be_m_exl3_fused_fwht_gemv_m1", b2, var);
            if (c_fused_fwht_m1[b2][var]) return c_fused_fwht_m1[b2][var];
        }
        return p_fused_fwht_m1;
    }
    id<MTLComputePipelineState> get_fused_fwht_m8(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_fused_fwht_m8[b2][var]) c_fused_fwht_m8[b2][var] = mk_fc("be_m_exl3_fused_fwht_gemv_m8", b2, var);
            if (c_fused_fwht_m8[b2][var]) return c_fused_fwht_m8[b2][var];
        }
        return p_fused_fwht_m8;
    }
    id<MTLComputePipelineState> get_fused_fgu_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_fused_fgu_m1[b2][var]) c_fused_fgu_m1[b2][var] = mk_fc("be_m_exl3_fused_fgu_gemv_m1", b2, var);
            if (c_fused_fgu_m1[b2][var]) return c_fused_fgu_m1[b2][var];
        }
        return p_fused_fgu_m1;
    }
    id<MTLComputePipelineState> get_m3_h8x8(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_m3_h8x8[b2][var]) c_m3_h8x8[b2][var] = mk_fc("be_m3_exl3_qmm_h8x8_32x64", b2, var);
            if (c_m3_h8x8[b2][var]) return c_m3_h8x8[b2][var];
        }
        return p_m3_h8x8;
    }
    id<MTLComputePipelineState> get_gemv_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_gemv_m1[b2][var]) c_gemv_m1[b2][var] = mk_fc("be_m_exl3_trellis_gemv_m1", b2, var);
            if (c_gemv_m1[b2][var]) return c_gemv_m1[b2][var];
        }
        return p_gemv_m1;
    }
    id<MTLComputePipelineState> get_gemv_bm8(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_gemv_bm8[b2][var]) c_gemv_bm8[b2][var] = mk_fc("be_m_exl3_trellis_gemv_bm8", b2, var);
            if (c_gemv_bm8[b2][var]) return c_gemv_bm8[b2][var];
        }
        return p_gemv_bm8;
    }
    id<MTLComputePipelineState> get_deq_bf16(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_deq_bf16[b2][var]) c_deq_bf16[b2][var] = mk_fc("be_m_exl3_deq_tile_bf16", b2, var);
            if (c_deq_bf16[b2][var]) return c_deq_bf16[b2][var];
        }
        return p_deq_bf16;
    }
    id<MTLComputePipelineState> get_deq_i8(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_deq_i8[b2][var]) c_deq_i8[b2][var] = mk_fc("be_m_exl3_deq_row_i8", b2, var);
            if (c_deq_i8[b2][var]) return c_deq_i8[b2][var];
        }
        return p_deq_i8;
    }
    id<MTLComputePipelineState> get_nax_i8(uint32_t b2, uint32_t var) {
        if (!lib_nax) return nil;
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_nax_i8[b2][var]) c_nax_i8[b2][var] = mk_fc_lib(lib_nax, "be_m5_qmm_exl3_i8_nax", b2, var);
            if (c_nax_i8[b2][var]) return c_nax_i8[b2][var];
        }
        return p_nax_i8;
    }
    id<MTLComputePipelineState> get_fused_qkv_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_fused_qkv_m1[b2][var]) c_fused_qkv_m1[b2][var] = mk_fc("be_m_exl3_fused_qkv_gemv_m1", b2, var);
            if (c_fused_qkv_m1[b2][var]) return c_fused_qkv_m1[b2][var];
        }
        return p_fused_qkv_m1;
    }
    id<MTLComputePipelineState> get_moe_fgu_m1(uint32_t b2, uint32_t var) {
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_moe_fgu_m1[b2][var]) c_moe_fgu_m1[b2][var] = mk_fc("be_m_exl3_moe_fgu_gemv_m1", b2, var);
            if (c_moe_fgu_m1[b2][var]) return c_moe_fgu_m1[b2][var];
        }
        return p_moe_fgu_m1;
    }
    id<MTLComputePipelineState> get_moe_fgu_m8(uint32_t b2, uint32_t var) {
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_moe_fgu_m8[b2][var]) c_moe_fgu_m8[b2][var] = mk_fc("be_m_exl3_moe_fgu_gemv_m8", b2, var);
            if (c_moe_fgu_m8[b2][var]) return c_moe_fgu_m8[b2][var];
        }
        return p_moe_fgu_m8;
    }
    id<MTLComputePipelineState> get_moe_down_m1(uint32_t b2, uint32_t var) {
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_moe_down_m1[b2][var]) c_moe_down_m1[b2][var] = mk_fc("be_m_exl3_moe_down_reduce_m1", b2, var);
            if (c_moe_down_m1[b2][var]) return c_moe_down_m1[b2][var];
        }
        return p_moe_down_m1;
    }
    id<MTLComputePipelineState> get_moe_down_m8(uint32_t b2, uint32_t var) {
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_moe_down_m8[b2][var]) c_moe_down_m8[b2][var] = mk_fc("be_m_exl3_moe_down_reduce_m8", b2, var);
            if (c_moe_down_m8[b2][var]) return c_moe_down_m8[b2][var];
        }
        return p_moe_down_m8;
    }
    id<MTLComputePipelineState> get_moe_fgu_prerot_m1(uint32_t b2, uint32_t var) {
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_moe_fgu_prerot_m1[b2][var]) c_moe_fgu_prerot_m1[b2][var] = mk_fc("be_m_exl3_moe_fgu_prerot_m1", b2, var);
            if (c_moe_fgu_prerot_m1[b2][var]) return c_moe_fgu_prerot_m1[b2][var];
        }
        return p_moe_fgu_prerot_m1;
    }
    id<MTLComputePipelineState> get_moe_down_prerot_m1(uint32_t b2, uint32_t var) {
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_moe_down_prerot_m1[b2][var]) c_moe_down_prerot_m1[b2][var] = mk_fc("be_m_exl3_moe_down_prerot_m1", b2, var);
            if (c_moe_down_prerot_m1[b2][var]) return c_moe_down_prerot_m1[b2][var];
        }
        return p_moe_down_prerot_m1;
    }
    id<MTLComputePipelineState> get_ogrp_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_ogrp_m1[b2][var]) c_ogrp_m1[b2][var] = mk_fc("be_m_exl3_ogrp_gemv_m1", b2, var);
            if (c_ogrp_m1[b2][var]) return c_ogrp_m1[b2][var];
        }
        return p_ogrp_m1;
    }
    id<MTLComputePipelineState> get_dense_prerot_m1(uint32_t b2, uint32_t var) {
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_dense_prerot_m1[b2][var]) c_dense_prerot_m1[b2][var] = mk_fc("be_m_exl3_dense_prerot_m1", b2, var);
            if (c_dense_prerot_m1[b2][var]) return c_dense_prerot_m1[b2][var];
        }
        return p_dense_prerot_m1;
    }
    id<MTLComputePipelineState> get_moe_m3_h8x8(uint32_t b2, uint32_t var) {
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_moe_m3_h8x8[b2][var]) c_moe_m3_h8x8[b2][var] = mk_fc("be_m3_exl3_moe_h8x8_32x64", b2, var);
            if (c_moe_m3_h8x8[b2][var]) return c_moe_m3_h8x8[b2][var];
        }
        return p_moe_m3_h8x8;
    }
    id<MTLComputePipelineState> get_nax_bm64(uint32_t b2, uint32_t var) {
        if (!lib_nax) return nil;
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_nax_bm64[b2][var]) c_nax_bm64[b2][var] = mk_fc_lib(lib_nax, "be_m5_exl3_prefill_i8_nax_bm64", b2, var);
            if (c_nax_bm64[b2][var]) return c_nax_bm64[b2][var];
        }
        return p_nax_prefill_bm64;
    }
    id<MTLComputePipelineState> get_nax_bm128(uint32_t b2, uint32_t var) {
        if (!lib_nax) return nil;
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_nax_bm128[b2][var]) c_nax_bm128[b2][var] = mk_fc_lib(lib_nax, "be_m5_exl3_prefill_i8_nax_bm128", b2, var);
            if (c_nax_bm128[b2][var]) return c_nax_bm128[b2][var];
        }
        return p_nax_prefill_bm128;
    }
    id<MTLComputePipelineState> get_nax_bm128_f16(uint32_t b2, uint32_t var) {
        if (!lib_nax) return nil;
        if (b2 >= 2u && b2 <= 16u && var < 3u) {
            if (!c_nax_bm128_f16[b2][var]) {
                c_nax_bm128_f16[b2][var] = mk_fc_lib(lib_nax, "be_m5_exl3_prefill_i8_nax_bm128_f16", b2, var);
            }
            if (c_nax_bm128_f16[b2][var]) return c_nax_bm128_f16[b2][var];
        }
        return p_nax_prefill_bm128_f16;
    }
    id<MTLComputePipelineState> get_nax_sorted_m16(uint32_t b2, uint32_t var) {
        if (!lib_nax) return nil;
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_nax_sorted_m16[b2][var]) c_nax_sorted_m16[b2][var] = mk_fc_lib(lib_nax, "be_m5_exl3_sorted_prefill_i8_nax_m16", b2, var);
            if (c_nax_sorted_m16[b2][var]) return c_nax_sorted_m16[b2][var];
        }
        return p_nax_sorted_m16;
    }
    id<MTLComputePipelineState> get_nax_sorted_m32(uint32_t b2, uint32_t var) {
        if (!lib_nax) return nil;
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_nax_sorted_m32[b2][var]) c_nax_sorted_m32[b2][var] = mk_fc_lib(lib_nax, "be_m5_exl3_sorted_prefill_i8_nax_m32", b2, var);
            if (c_nax_sorted_m32[b2][var]) return c_nax_sorted_m32[b2][var];
        }
        return p_nax_sorted_m32;
    }
    id<MTLComputePipelineState> get_nax_sorted_m64(uint32_t b2, uint32_t var) {
        if (!lib_nax) return nil;
        if ((b2 == 0u || (b2 >= 2u && b2 <= 16u)) && var < 3u) {
            if (!c_nax_sorted_m64[b2][var]) c_nax_sorted_m64[b2][var] = mk_fc_lib(lib_nax, "be_m5_exl3_sorted_prefill_i8_nax_m64", b2, var);
            if (c_nax_sorted_m64[b2][var]) return c_nax_sorted_m64[b2][var];
        }
        return p_nax_sorted_m64;
    }

    bool init(id<MTLDevice> d, bool has_m5_nax = false, BeMetalAotLibraryCache *aot_cache = nullptr) {
        dev = d;
        if (!dev) return false;
        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        owned_aot_.reset();
        if (!aot_cache && !force_jit) {
            owned_aot_ = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        aot_cache_ = aot_cache ? aot_cache : owned_aot_.get();

        NSError *err = nil;
        lib = nil;
        if (aot_cache_) {
            BeMetalLoadOptions lo;
            lo.want_nax = false;
            lo.fast_math = true;
            lo.force_jit = force_jit;
            lo.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo.aot_dir = alt_aot;
            lib = aot_cache_->load_library("exl3", kMetalExl3MSL, std::strlen(kMetalExl3MSL), lo, nullptr, &err);
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalExl3MSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) {
            fprintf(stderr, "kMetalExl3MSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char *nm) -> id<MTLComputePipelineState> {
            if (aot_cache_) return aot_cache_->get_pso("exl3", lib, nm, false);
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing EXL3 fn: %s\n", nm); return nil; }
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };
        p_rot128         = mk("be_m_exl3_fwht128_scale");
        p_rot128_qi8     = mk("be_m_exl3_fwht128_quant_i8");
        p_rot128_batched = mk("be_m_exl3_fwht128_batched");
        p_fused_m1_gen   = mk_fc("be_m_exl3_fused_gemv_m1", 0u, 255u);
        p_fused_fwht_m1  = mk_fc("be_m_exl3_fused_fwht_gemv_m1", 0u, 255u);
        p_fused_fwht_m8  = mk_fc("be_m_exl3_fused_fwht_gemv_m8", 0u, 255u);
        p_fused_fgu_m1   = mk_fc("be_m_exl3_fused_fgu_gemv_m1", 0u, 255u);
        p_fused_qkv_m1   = mk_fc("be_m_exl3_fused_qkv_gemv_m1", 0u, 255u);
        p_moe_fgu_m1     = mk_fc("be_m_exl3_moe_fgu_gemv_m1", 0u, 255u);
        p_moe_fgu_m8     = mk_fc("be_m_exl3_moe_fgu_gemv_m8", 0u, 255u);
        p_moe_down_m1    = mk_fc("be_m_exl3_moe_down_reduce_m1", 0u, 255u);
        p_moe_down_m8    = mk_fc("be_m_exl3_moe_down_reduce_m8", 0u, 255u);
        p_moe_prerot         = mk("be_m_exl3_moe_prerot_f32");
        p_moe_fgu_prerot_m1  = mk_fc("be_m_exl3_moe_fgu_prerot_m1", 0u, 255u);
        p_moe_down_prerot_m1 = mk_fc("be_m_exl3_moe_down_prerot_m1", 0u, 255u);
        p_moe_rot_f32_sorted = mk("be_m_exl3_rot_f32_sorted");
        p_ogrp_prerot_bf16   = mk("be_m_exl3_ogrp_prerot_bf16");
        p_ogrp_m1            = mk_fc("be_m_exl3_ogrp_gemv_m1", 0u, 255u);
        p_dense_prerot_m1    = mk_fc("be_m_exl3_dense_prerot_m1", 0u, 255u);
        p_splitk_out_m1      = mk("be_m_exl3_splitk_out_m1");
        p_moe_m3_h8x8    = mk_fc("be_m3_exl3_moe_h8x8_32x64", 0u, 255u);
        p_moe_out        = mk("be_m_exl3_moe_fwht128_out");
        p_m3_h8x8        = mk_fc("be_m3_exl3_qmm_h8x8_32x64", 0u, 255u);
        p_gemv_m1        = mk_fc("be_m_exl3_trellis_gemv_m1", 0u, 255u);
        p_gemv_bm8       = mk_fc("be_m_exl3_trellis_gemv_bm8", 0u, 255u);
        p_deq_bf16       = mk_fc("be_m_exl3_deq_tile_bf16", 0u, 255u);
        p_deq_i8         = mk_fc("be_m_exl3_deq_row_i8", 0u, 255u);
        for (uint32_t v = 0u; v < 3u; ++v) {
            p_fused_m1_b8[v] = c_fused_m1[8][v] = mk_fc("be_m_exl3_fused_gemv_m1", 8u, v);
            p_gemv_m1_b8[v]  = c_gemv_m1[8][v]  = mk_fc("be_m_exl3_trellis_gemv_m1", 8u, v);
        }
        p_emb_1d         = mk("be_m_embed_exl3_1d");
        lib_nax = nil;
        has_nax_ = false;
        if (has_m5_nax && !be_metal_emulate_no_nax() && be_metal_device_supports_nax(dev)) {
            NSError *err4 = nil;
            if (aot_cache_) {
                BeMetalLoadOptions lo4;
                lo4.want_nax = true;
                lo4.fast_math = true;
                lo4.force_jit = force_jit;
                lo4.background_aot_compile = !force_jit;
                if (alt_aot && alt_aot[0]) lo4.aot_dir = alt_aot;
                lib_nax = aot_cache_->load_library("exl3", kMetalExl3NaxMSL, std::strlen(kMetalExl3NaxMSL), lo4, nullptr, &err4);
            }
            if (!lib_nax) {
                MTLCompileOptions *opts4 = [[MTLCompileOptions alloc] init];
                opts4.languageVersion = (MTLLanguageVersion)((4u << 16u) | 0u);
                lib_nax = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalExl3NaxMSL]
                                            options:opts4
                                              error:&err4];
            }
            if (lib_nax) {
                auto mk4 = [&](const char *nm) -> id<MTLComputePipelineState> {
                    if (aot_cache_) return aot_cache_->get_pso("exl3", lib_nax, nm, true);
                    id<MTLFunction> fn = [lib_nax newFunctionWithName:[NSString stringWithUTF8String:nm]];
                    if (!fn) { fprintf(stderr, "Missing EXL3 NAX fn: %s\n", nm); return nil; }
                    return [dev newComputePipelineStateWithFunction:fn error:nil];
                };
                p_nax_i8             = mk_fc_lib(lib_nax, "be_m5_qmm_exl3_i8_nax", 0u, 255u);
                p_nax_rot_q8         = mk4("be_m5_exl3_rot_q8");
                p_nax_rot_q8_h16     = mk4("be_m5_exl3_rot_q8_h16");
                p_nax_mlp_act_rot_q8_h16 = mk4("be_m5_exl3_mlp_act_rot_q8_h16");
                p_nax_rot_q8_sorted  = mk4("be_m5_exl3_rot_q8_sorted");
                p_nax_prefill_bm64   = mk_fc_lib(lib_nax, "be_m5_exl3_prefill_i8_nax_bm64", 0u, 255u);
                p_nax_prefill_bm128  = mk_fc_lib(lib_nax, "be_m5_exl3_prefill_i8_nax_bm128", 0u, 255u);
                p_nax_prefill_bm128_f16 = mk_fc_lib(lib_nax, "be_m5_exl3_prefill_i8_nax_bm128_f16", 0u, 255u);
                p_nax_sorted_m16     = mk_fc_lib(lib_nax, "be_m5_exl3_sorted_prefill_i8_nax_m16", 0u, 255u);
                p_nax_sorted_m32     = mk_fc_lib(lib_nax, "be_m5_exl3_sorted_prefill_i8_nax_m32", 0u, 255u);
                p_nax_sorted_m64     = mk_fc_lib(lib_nax, "be_m5_exl3_sorted_prefill_i8_nax_m64", 0u, 255u);
                for (uint32_t v = 0u; v < 3u; ++v) {
                    c_nax_i8[8][v] = mk_fc_lib(lib_nax, "be_m5_qmm_exl3_i8_nax", 8u, v);
                }
                has_nax_ = (p_nax_rot_q8 && p_nax_rot_q8_sorted &&
                            p_nax_prefill_bm64 && p_nax_prefill_bm128 &&
                            p_nax_sorted_m16 && p_nax_sorted_m32 && p_nax_sorted_m64);
            } else if (err4) {
                fprintf(stderr, "kMetalExl3NaxMSL compile warning: %s\n", [[err4 localizedDescription] UTF8String]);
            }
        }
        if (owned_aot_ && !force_jit) (void)owned_aot_->save_archives();
        return (p_rot128 && p_rot128_batched && p_fused_m1_gen && p_fused_fwht_m1 &&
                p_fused_fwht_m8 && p_fused_fgu_m1 && p_fused_qkv_m1 &&
                p_moe_fgu_m1 && p_moe_fgu_m8 && p_moe_down_m1 && p_moe_down_m8 &&
                p_moe_prerot && p_moe_fgu_prerot_m1 && p_moe_down_prerot_m1 &&
                p_moe_rot_f32_sorted && p_ogrp_prerot_bf16 && p_ogrp_m1 &&
                p_dense_prerot_m1 && p_splitk_out_m1 &&
                p_moe_m3_h8x8 && p_moe_out && p_m3_h8x8 &&
                p_gemv_m1 && p_gemv_bm8 && p_deq_bf16 && p_deq_i8 && p_emb_1d);
    }

    /* =========================================================================
     * Wave 19 Host Dispatch Helpers (100% compatible with existing callers)
     * ========================================================================= */

    bool encode_fwht128_batched(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> inp, NSUInteger inp_off,
        id<MTLBuffer> scale_vec,
        id<MTLBuffer> bias_vec,
        id<MTLBuffer> out, NSUInteger out_off,
        uint32_t M, uint32_t D_in, uint32_t D_pad,
        uint32_t mode, bool has_bias = false,
        float scale_mult = 1.0f) const
    {
        if (!enc || !p_rot128_batched || !inp || !scale_vec || !out || M == 0u || (D_pad & 127u) != 0u) return false;
        const uint32_t n_blks = D_pad >> 7u;
        uint32_t rows_per_sg = 1u;
        uint32_t rows_per_tg = 0u;
        MTLSize grid;
        if (M < 8u) {
            rows_per_tg = 0u;
            grid = MTLSizeMake((n_blks + 7u) >> 3u, M, 1u);
        } else {
            rows_per_sg = 1u;
            rows_per_tg = 8u;
            grid = MTLSizeMake(n_blks, (M + 7u) >> 3u, 1u);
        }
        struct {
            uint32_t M, D_in, D_pad, mode, has_bias, rows_per_sg, rows_per_tg;
            float scale_mult;
        } rp = { M, D_in, D_pad, mode, has_bias ? 1u : 0u, rows_per_sg, rows_per_tg, scale_mult };
        id<MTLBuffer> b_safe = (has_bias && bias_vec) ? bias_vec : scale_vec;
        [enc setComputePipelineState:p_rot128_batched];
        [enc setBuffer:inp offset:inp_off atIndex:0];
        [enc setBuffer:scale_vec offset:0 atIndex:1];
        [enc setBuffer:b_safe offset:0 atIndex:2];
        [enc setBuffer:out offset:out_off atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_fused_gemv_m8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_u32,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_vec,
        id<MTLBuffer> sv_vec,
        id<MTLBuffer> bias_vec,
        id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        bool apply_sv = true, bool has_bias = false,
        bool sv_prescaled = true)
    {
        if (!enc || !trellis_u32 || !x || !y || M == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_fused_fwht_m8(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, tk, tn, bits2, variant, has_su, apply_sv, has_bias;
            float sv_scale;
        } fp = {
            M, K, N, N_pad, tk, tn, bits2, variant,
            su_vec ? 1u : 0u, apply_sv ? 1u : 0u, (apply_sv && has_bias && bias_vec) ? 1u : 0u,
            sv_sc
        };
        id<MTLBuffer> su_safe = su_vec ? su_vec : x;
        id<MTLBuffer> sv_safe = sv_vec ? sv_vec : y;
        id<MTLBuffer> bi_safe = (apply_sv && has_bias && bias_vec) ? bias_vec : sv_safe;
        const uint32_t n_blks = N_pad >> 7u;
        const uint32_t n_kb = K >> 7u;
        uint32_t tg_threads = (n_blks <= 64u && n_kb >= 2u) ? 512u : 256u;
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_threads > max_t) tg_threads = 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_u32 offset:0 atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:su_safe offset:0 atIndex:2];
        [enc setBuffer:sv_safe offset:0 atIndex:3];
        [enc setBuffer:bi_safe offset:0 atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&fp length:sizeof(fp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, (M + 7u) >> 3u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        return true;
    }

    bool encode_fused_gemv_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_u32,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_vec,
        id<MTLBuffer> sv_vec,
        id<MTLBuffer> bias_vec,
        id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        bool apply_sv = true, bool has_bias = false,
        bool sv_prescaled = true)
    {
        if (M >= 2u) {
            return encode_fused_gemv_m8(enc, trellis_u32, x, x_off, su_vec, sv_vec, bias_vec,
                                        y, y_off, M, K, N, N_pad, bits2, variant,
                                        apply_sv, has_bias, sv_prescaled);
        }
        if (!enc || !trellis_u32 || !x || !y || M == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_fused_fwht_m1(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, tk, tn, bits2, variant, has_su, apply_sv, has_bias;
            float sv_scale;
        } fp = {
            M, K, N, N_pad, tk, tn, bits2, variant,
            su_vec ? 1u : 0u, apply_sv ? 1u : 0u, (apply_sv && has_bias && bias_vec) ? 1u : 0u,
            sv_sc
        };
        id<MTLBuffer> su_safe = su_vec ? su_vec : x;
        id<MTLBuffer> sv_safe = sv_vec ? sv_vec : y;
        id<MTLBuffer> bi_safe = (apply_sv && has_bias && bias_vec) ? bias_vec : sv_safe;
        const uint32_t n_blks = N_pad >> 7u;
        const uint32_t n_kb = K >> 7u;
        uint32_t tg_threads = (n_blks <= 40u && n_kb >= 4u) ? 1024u : ((n_kb >= 2u) ? 512u : 256u);
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_threads > max_t) tg_threads = (max_t >= 512u) ? 512u : 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_u32 offset:0 atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:su_safe offset:0 atIndex:2];
        [enc setBuffer:sv_safe offset:0 atIndex:3];
        [enc setBuffer:bi_safe offset:0 atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&fp length:sizeof(fp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, M, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        return true;
    }

    bool encode_fused_fgu_gemv_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> gate_u32,
        id<MTLBuffer> up_u32,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_gate,
        id<MTLBuffer> su_up,
        id<MTLBuffer> sv_gate,
        id<MTLBuffer> sv_up,
        id<MTLBuffer> bias_gate,
        id<MTLBuffer> bias_up,
        id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        uint32_t act_kind = 0u,
        bool has_bias_g = false, bool has_bias_u = false,
        bool sv_prescaled = true)
    {
        if (!enc || !gate_u32 || !up_u32 || !x || !su_gate || !sv_gate || !sv_up || !y ||
            M == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_fused_fgu_m1(bits2, variant);
        if (!pso) return false;
        id<MTLBuffer> su_u_safe = su_up ? su_up : su_gate;
        const uint32_t same_su = (su_u_safe == su_gate) ? 1u : 0u;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, tk, tn, bits2, variant, act_kind, same_su, has_bias_g, has_bias_u;
            float sv_scale;
        } fp = {
            M, K, N, N_pad, tk, tn, bits2, variant, act_kind, same_su,
            (has_bias_g && bias_gate) ? 1u : 0u,
            (has_bias_u && bias_up) ? 1u : 0u,
            sv_sc
        };
        id<MTLBuffer> bg_safe = (has_bias_g && bias_gate) ? bias_gate : sv_gate;
        id<MTLBuffer> bu_safe = (has_bias_u && bias_up) ? bias_up : sv_up;
        const uint32_t n_blks = N_pad >> 7u;
        const uint32_t n_kb = K >> 7u;
        uint32_t tg_threads = (n_blks <= 40u && n_kb >= 4u) ? 1024u : ((n_kb >= 2u) ? 512u : 256u);
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_threads > max_t) tg_threads = (max_t >= 512u) ? 512u : 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:gate_u32 offset:0 atIndex:0];
        [enc setBuffer:up_u32 offset:0 atIndex:1];
        [enc setBuffer:x offset:x_off atIndex:2];
        [enc setBuffer:su_gate offset:0 atIndex:3];
        [enc setBuffer:su_u_safe offset:0 atIndex:4];
        [enc setBuffer:sv_gate offset:0 atIndex:5];
        [enc setBuffer:sv_up offset:0 atIndex:6];
        [enc setBuffer:bg_safe offset:0 atIndex:7];
        [enc setBuffer:bu_safe offset:0 atIndex:8];
        [enc setBuffer:y offset:y_off atIndex:9];
        [enc setBytes:&fp length:sizeof(fp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, M, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        return true;
    }

    bool encode_m3_qmm_h8x8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_u32,
        id<MTLBuffer> x_h, NSUInteger x_off,
        id<MTLBuffer> y_h, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        uint32_t n0_tile = 0u, uint32_t tn_loc = 0u,
        uint32_t out_ld = 0u,
        float x_scale = 1.0f, float out_scale = 1.0f,
        NSUInteger trellis_off = 0u)
    {
        if (!enc || !trellis_u32 || !x_h || !y_h || M == 0u || (K & 31u) != 0u || (N_pad & 15u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_m3_h8x8(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const uint32_t loc = (tn_loc != 0u) ? tn_loc : (tn - n0_tile);
        const uint32_t ld = (out_ld != 0u) ? out_ld : N_pad;
        struct {
            uint32_t M, K, N_pad, tk, tn, bits2, variant, n0_tile, tn_loc, out_ld;
            float x_scale, out_scale;
        } mp = { M, K, N_pad, tk, tn, bits2, variant, n0_tile, loc, ld, x_scale, out_scale };
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_u32 offset:trellis_off atIndex:0];
        [enc setBuffer:x_h offset:x_off atIndex:1];
        [enc setBuffer:y_h offset:y_off atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((loc + 3u) >> 2u, (M + 63u) >> 6u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    /* =========================================================================
     * Wave 20A Exact Host FP64 Reference Decoders (mcg, mul1, 3inst, Dense & MoE)
     * ========================================================================= */

    static inline float fp16_bits_to_f32(uint16_t h) {
        uint32_t s = (uint32_t)(h & 0x8000u) << 16u;
        uint32_t e = (uint32_t)(h >> 10u) & 0x1Fu;
        uint32_t m = (uint32_t)(h & 0x03FFu);
        uint32_t f;
        if (e == 0u) {
            if (m == 0u) {
                f = s;
            } else {
                e = 1u;
                while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
                m &= 0x03FFu;
                f = s | ((e + 112u) << 23u) | (m << 13u);
            }
        } else if (e == 31u) {
            f = s | 0x7F800000u | (m << 13u);
        } else {
            f = s | ((e + 112u) << 23u) | (m << 13u);
        }
        float out;
        std::memcpy(&out, &f, sizeof(out));
        return out;
    }

    static inline uint16_t f32_to_fp16_bits(float v) {
        uint32_t f;
        std::memcpy(&f, &v, sizeof(f));
        uint16_t s = (uint16_t)((f >> 16u) & 0x8000u);
        int32_t e = (int32_t)((f >> 23u) & 0xFFu) - 127;
        uint32_t m = f & 0x007FFFFFu;
        if (e == 128) return (uint16_t)(s | 0x7C00u | (m ? 1u : 0u));
        if (e > 15) return (uint16_t)(s | 0x7BFFu);
        if (e >= -14) {
            uint32_t round_bit = (m >> 12u) & 1u;
            uint32_t sticky = (m & 0x0FFFu) != 0u ? 1u : 0u;
            uint32_t hm = (m >> 13u);
            if (round_bit && (sticky || (hm & 1u))) {
                ++hm;
                if (hm == 0x0400u) { hm = 0u; ++e; }
            }
            if (e > 15) return (uint16_t)(s | 0x7C00u);
            return (uint16_t)(s | ((uint32_t)(e + 15) << 10u) | hm);
        }
        if (e < -24) return s;
        m |= 0x00800000u;
        uint32_t sh = (uint32_t)(-14 - e + 13);
        uint32_t hm = m >> sh;
        uint32_t rem = m & ((1u << sh) - 1u);
        uint32_t half_way = 1u << (sh - 1u);
        if (rem > half_way || (rem == half_way && (hm & 1u))) ++hm;
        return (uint16_t)(s | hm);
    }

    static inline double decode_codebook_variant_f64(uint16_t state, uint32_t variant) {
        if (variant == 2u) {
            uint32_t p = (uint32_t)state * 0x83dcd12du;
            uint32_t s = (p & 0xFFu) + ((p >> 8u) & 0xFFu) + ((p >> 16u) & 0xFFu) + (p >> 24u);
            double v = (double)(1024u + s) * (double)fp16_bits_to_f32(0x1eeeu) + (double)fp16_bits_to_f32(0xc931u);
            return (double)fp16_bits_to_f32(f32_to_fp16_bits((float)v));
        }
        uint32_t p = (variant == 0u) ? ((uint32_t)state * 89226354u + 64248484u) : ((uint32_t)state * 0xcbac1fedu);
        uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        double v = (double)fp16_bits_to_f32((uint16_t)h) + (double)fp16_bits_to_f32((uint16_t)(h >> 16u));
        return (double)fp16_bits_to_f32(f32_to_fp16_bits((float)v));
    }

    static inline double decode_codebook_f64(uint16_t state, BeExl3CodebookKind cb) {
        return decode_codebook_variant_f64(state, be_exl3_cb_to_variant(cb));
    }

    static inline void fwht128_f64(double *v, bool orthonormal = false) {
        for (uint32_t len = 1u; len < 128u; len <<= 1u) {
            for (uint32_t i = 0u; i < 128u; i += (len << 1u)) {
                for (uint32_t j = 0u; j < len; ++j) {
                    double a = v[i + j];
                    double b = v[i + j + len];
                    v[i + j]       = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        if (orthonormal) {
            const double inv = 1.0 / std::sqrt(128.0);
            for (uint32_t i = 0u; i < 128u; ++i) v[i] *= inv;
        }
    }

    static inline void decode_tile16x16_f64(
        const uint8_t *tile_bytes, uint32_t bits2, uint32_t variant, double out_16x16[256])
    {
        const uint32_t ring_bits = bits2 * 128u;
        const uint16_t *pk = reinterpret_cast<const uint16_t *>(tile_bytes);
        uint32_t end = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            end += (bits2 >> 1u) + (((bits2 & 1u) != 0u) ? (i & 1u) : 0u);
            uint16_t state = 0u;
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t pos = (end + ring_bits - 16u + b) % ring_bits;
                uint32_t wi = pos >> 5u;
                uint32_t wd = (uint32_t)pk[2u * wi] | ((uint32_t)pk[2u * wi + 1u] << 16u);
                state = (uint16_t)((state << 1u) | ((wd >> (31u - (pos & 31u))) & 1u));
            }
            uint32_t ln = i >> 3u, j = i & 7u;
            uint32_t tr = 2u * (ln & 3u) + (j & 1u) + 8u * ((j >> 1u) & 1u);
            uint32_t tc = (ln >> 2u) + 8u * (j >> 2u);
            out_16x16[tr * 16u + tc] = decode_codebook_variant_f64(state, variant);
        }
    }

    static inline double read_side_f64(const uint8_t *base, uint32_t idx, BeExl3SideDtype dt) {
        if (!base) return 1.0;
        if (dt == BE_EXL3_SIDE_PACKED_U16) {
            const uint16_t *sp = reinterpret_cast<const uint16_t *>(base);
            return ((sp[idx >> 4u] >> (idx & 15u)) & 1u) ? -1.0 : 1.0;
        }
        if (dt == BE_EXL3_SIDE_F16) {
            const uint16_t *hp = reinterpret_cast<const uint16_t *>(base);
            return (double)fp16_bits_to_f32(hp[idx]);
        }
        const float *fp = reinterpret_cast<const float *>(base);
        return (double)fp[idx];
    }

    static inline void reference_linear_f64(
        const uint8_t *trellis_bytes,
        const float *x,
        const uint8_t *su_bytes,
        const uint8_t *sv_bytes,
        const float *bias,
        double *y_out,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        BeExl3SideDtype sv_dtype = BE_EXL3_SIDE_F32,
        bool sv_prescaled = true,
        bool layout_k_major = false)
    {
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const size_t tile_bytes = (size_t)bits2 * 16u;
        std::vector<double> W_rot((size_t)K * N_pad, 0.0);
        double tile[256];
        for (uint32_t t = 0u; t < tk; ++t) {
            for (uint32_t n = 0u; n < tn; ++n) {
                size_t tidx = layout_k_major ? ((size_t)t * tn + n) : ((size_t)n * tk + t);
                decode_tile16x16_f64(trellis_bytes + tidx * tile_bytes, bits2, variant, tile);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        W_rot[(size_t)(t * 16u + r) * N_pad + (n * 16u + c)] = tile[r * 16u + c];
                    }
                }
            }
        }
        const double sv_mult = sv_prescaled ? 1.0 : (1.0 / 128.0);
        std::vector<double> xh(K), yh(N_pad);
        for (uint32_t m = 0u; m < M; ++m) {
            const float *xr = x + (size_t)m * K;
            for (uint32_t k = 0u; k < K; ++k) xh[k] = (double)xr[k] * read_side_f64(su_bytes, k, su_dtype);
            for (uint32_t b = 0u; b < K; b += 128u) fwht128_f64(&xh[b], false);
            std::fill(yh.begin(), yh.end(), 0.0);
            for (uint32_t k = 0u; k < K; ++k) {
                const double xk = xh[k];
                const double *wr = &W_rot[(size_t)k * N_pad];
                for (uint32_t n = 0u; n < N_pad; ++n) yh[n] += xk * wr[n];
            }
            for (uint32_t b = 0u; b < N_pad; b += 128u) fwht128_f64(&yh[b], false);
            double *yr = y_out + (size_t)m * N;
            for (uint32_t n = 0u; n < N; ++n) {
                double v = yh[n] * (read_side_f64(sv_bytes, n, sv_dtype) * sv_mult);
                if (bias) v += (double)bias[n];
                yr[n] = v;
            }
        }
    }

    static inline double reference_act_mul_f64(double g, double u, uint32_t act_kind, double swiglu_limit) {
        auto silu = [](double v) -> double {
            return (v >= 0.0) ? (v / (1.0 + std::exp(-v))) : (v * std::exp(v) / (1.0 + std::exp(v)));
        };
        auto gelu = [](double v) -> double {
            double inner = std::max(-15.0, std::min(15.0, 0.7978845608028654 * (v + 0.044715 * v * v * v)));
            return 0.5 * v * (1.0 + std::tanh(inner));
        };
        if (swiglu_limit > 0.0) {
            double uc = std::max(-swiglu_limit, std::min(swiglu_limit, u));
            if (act_kind == 3u) return std::min(silu(g), swiglu_limit) * uc;
            if (act_kind == 1u) return gelu(std::min(g, swiglu_limit)) * uc;
            return silu(std::min(g, swiglu_limit)) * uc;
        }
        if (act_kind == 1u) return gelu(g) * u;
        if (act_kind == 2u) return silu(std::min(g, 10.0)) * std::max(-10.0, std::min(10.0, u));
        if (act_kind == 3u) return std::min(silu(g), 10.0) * std::max(-10.0, std::min(10.0, u));
        if (act_kind == 4u) return silu(std::min(g, 20.0)) * std::max(-20.0, std::min(20.0, u));
        return silu(g) * u;
    }

    /* =========================================================================
     * Wave 20A Clean C++ Dispatch API Ready for Instant metal_engine.mm Wiring
     *   - Auto-selects M5 NAX vs Metal 3.2 h8x8 based on has_nax()
     *   - Supports dense + MoE (contiguous 3D & 384E per-expert offset tables)
     * ========================================================================= */

    bool encode_rot_q8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su, NSUInteger su_off,
        id<MTLBuffer> xq, NSUInteger xq_off,
        id<MTLBuffer> xs, NSUInteger xs_off,
        uint32_t M, uint32_t K,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        float in_scale = 1.0f) const
    {
        if (!enc || !p_nax_rot_q8 || !x || !xq || !xs || M == 0u || (K & 127u) != 0u) return false;
        const bool use_tg = (K > 5120u && K <= 12288u);
        struct { uint32_t M, K, has_su, su_dtype; float in_scale; uint32_t use_tg_cache; } rp = {
            M, K, su ? 1u : 0u, (uint32_t)su_dtype, in_scale, use_tg ? 1u : 0u
        };
        id<MTLBuffer> su_safe = su ? su : x;
        [enc setComputePipelineState:p_nax_rot_q8];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:su_safe offset:(su ? su_off : 0u) atIndex:1];
        [enc setBuffer:xq offset:xq_off atIndex:2];
        [enc setBuffer:xs offset:xs_off atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc setThreadgroupMemoryLength:(use_tg ? (NSUInteger)(K * 2u) : 16u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_rot_q8_h16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su, NSUInteger su_off,
        id<MTLBuffer> xq, NSUInteger xq_off,
        id<MTLBuffer> xs, NSUInteger xs_off,
        uint32_t M, uint32_t K,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        float in_scale = 1.0f) const
    {
        if (!enc || !p_nax_rot_q8_h16 || !x || !xq || !xs || M == 0u || (K & 127u) != 0u) return false;
        const bool use_tg = (K > 5120u && K <= 12288u);
        struct { uint32_t M, K, has_su, su_dtype; float in_scale; uint32_t use_tg_cache; } rp = {
            M, K, su ? 1u : 0u, (uint32_t)su_dtype, in_scale, use_tg ? 1u : 0u
        };
        id<MTLBuffer> su_safe = su ? su : x;
        [enc setComputePipelineState:p_nax_rot_q8_h16];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:su_safe offset:(su ? su_off : 0u) atIndex:1];
        [enc setBuffer:xq offset:xq_off atIndex:2];
        [enc setBuffer:xs offset:xs_off atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc setThreadgroupMemoryLength:(use_tg ? (NSUInteger)(K * 2u) : 16u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_mlp_act_rot_q8_h16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> gate, NSUInteger gate_off,
        id<MTLBuffer> up, NSUInteger up_off,
        id<MTLBuffer> su, NSUInteger su_off,
        id<MTLBuffer> xq, NSUInteger xq_off,
        id<MTLBuffer> xs, NSUInteger xs_off,
        uint32_t M, uint32_t K,
        uint32_t act_kind, bool in_half,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        float in_scale = 1.0f) const
    {
        if (!enc || !p_nax_mlp_act_rot_q8_h16 || !gate || !up || !xq || !xs || M == 0u || (K & 127u) != 0u) return false;
        const bool use_tg = (K > 5120u && K <= 12288u);
        struct { uint32_t M, K, has_su, su_dtype; float in_scale; uint32_t use_tg_cache, act_kind, in_half; } rp = {
            M, K, su ? 1u : 0u, (uint32_t)su_dtype, in_scale, use_tg ? 1u : 0u, act_kind, in_half ? 1u : 0u
        };
        id<MTLBuffer> su_safe = su ? su : gate;
        [enc setComputePipelineState:p_nax_mlp_act_rot_q8_h16];
        [enc setBuffer:gate offset:gate_off atIndex:0];
        [enc setBuffer:up offset:up_off atIndex:1];
        [enc setBuffer:su_safe offset:(su ? su_off : 0u) atIndex:2];
        [enc setBuffer:xq offset:xq_off atIndex:3];
        [enc setBuffer:xs offset:xs_off atIndex:4];
        [enc setBytes:&rp length:sizeof(rp) atIndex:5];
        [enc setThreadgroupMemoryLength:(use_tg ? (NSUInteger)(K * 2u) : 16u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_rot_q8_sorted(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_base, NSUInteger su_off,
        id<MTLBuffer> sorted_expert_ids, NSUInteger exp_off,
        id<MTLBuffer> sorted_tok_ids, NSUInteger tok_off,
        id<MTLBuffer> suh_offs, NSUInteger suh_offs_off,
        id<MTLBuffer> xq, NSUInteger xq_off,
        id<MTLBuffer> xs, NSUInteger xs_off,
        uint32_t routes, uint32_t K, uint32_t E,
        uint32_t in_rows, uint32_t in_div,
        bool use_src_idx, bool use_offset_table,
        uint64_t su_stride_bytes,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        float in_scale = 1.0f) const
    {
        if (!enc || !p_nax_rot_q8_sorted || !x || !sorted_expert_ids || !xq || !xs ||
            routes == 0u || (K & 127u) != 0u) return false;
        const bool use_tg = (K > 5120u && K <= 12288u);
        struct {
            uint32_t routes, K, E, in_rows, in_div, use_src_idx, has_su, su_dtype, use_offset_table, use_tg_cache;
            uint64_t su_stride_bytes;
            float in_scale;
        } rp = {
            routes, K, E, in_rows, in_div, use_src_idx ? 1u : 0u,
            su_base ? 1u : 0u, (uint32_t)su_dtype, use_offset_table ? 1u : 0u, use_tg ? 1u : 0u,
            su_stride_bytes, in_scale
        };
        id<MTLBuffer> su_safe = su_base ? su_base : x;
        id<MTLBuffer> tok_safe = (use_src_idx && sorted_tok_ids) ? sorted_tok_ids : sorted_expert_ids;
        id<MTLBuffer> off_safe = (use_offset_table && suh_offs) ? suh_offs : sorted_expert_ids;
        [enc setComputePipelineState:p_nax_rot_q8_sorted];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:su_safe offset:(su_base ? su_off : 0u) atIndex:1];
        [enc setBuffer:sorted_expert_ids offset:exp_off atIndex:2];
        [enc setBuffer:tok_safe offset:(use_src_idx && sorted_tok_ids ? tok_off : 0u) atIndex:3];
        [enc setBuffer:off_safe offset:(use_offset_table && suh_offs ? suh_offs_off : 0u) atIndex:4];
        [enc setBuffer:xq offset:xq_off atIndex:5];
        [enc setBuffer:xs offset:xs_off atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc setThreadgroupMemoryLength:(use_tg ? (NSUInteger)(K * 2u) : 16u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(routes, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_prefill_nax_bm64(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis, NSUInteger trellis_off,
        id<MTLBuffer> x_i8, NSUInteger x_off,
        id<MTLBuffer> x_sc, NSUInteger xsc_off,
        id<MTLBuffer> y_h, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        bool layout_k_major = false)
    {
        if (!enc || !has_nax() || !trellis || !x_i8 || !x_sc || !y_h ||
            M == 0u || (K & 31u) != 0u || (N_pad & 15u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_nax_bm64(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        struct { uint32_t M, K, N_pad, tk, tn, bits2, variant, layout_k_major; } dp = {
            M, K, N_pad, tk, tn, bits2, variant, layout_k_major ? 1u : 0u
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis offset:trellis_off atIndex:0];
        [enc setBuffer:x_i8 offset:x_off atIndex:1];
        [enc setBuffer:x_sc offset:xsc_off atIndex:2];
        [enc setBuffer:y_h offset:y_off atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((tn + 3u) >> 2u, (M + 63u) >> 6u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    bool encode_prefill_nax_bm128(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis, NSUInteger trellis_off,
        id<MTLBuffer> x_i8, NSUInteger x_off,
        id<MTLBuffer> x_sc, NSUInteger xsc_off,
        id<MTLBuffer> y_h, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        bool layout_k_major = false)
    {
        if (!enc || !has_nax() || !trellis || !x_i8 || !x_sc || !y_h ||
            M == 0u || (K & 31u) != 0u || (N_pad & 15u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_nax_bm128(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        struct { uint32_t M, K, N_pad, tk, tn, bits2, variant, layout_k_major; } dp = {
            M, K, N_pad, tk, tn, bits2, variant, layout_k_major ? 1u : 0u
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis offset:trellis_off atIndex:0];
        [enc setBuffer:x_i8 offset:x_off atIndex:1];
        [enc setBuffer:x_sc offset:xsc_off atIndex:2];
        [enc setBuffer:y_h offset:y_off atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((tn + 3u) >> 2u, (M + 127u) >> 7u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_prefill_nax_bm128_f16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis, NSUInteger trellis_off,
        id<MTLBuffer> x_i8, NSUInteger x_off,
        id<MTLBuffer> x_sc, NSUInteger xsc_off,
        id<MTLBuffer> y_h, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        bool layout_k_major = false)
    {
        if (!enc || !has_nax() || !trellis || !x_i8 || !x_sc || !y_h ||
            M == 0u || (K & 31u) != 0u || (N_pad & 15u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_nax_bm128_f16(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        struct { uint32_t M, K, N_pad, tk, tn, bits2, variant, layout_k_major; } dp = {
            M, K, N_pad, tk, tn, bits2, variant, layout_k_major ? 1u : 0u
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis offset:trellis_off atIndex:0];
        [enc setBuffer:x_i8 offset:x_off atIndex:1];
        [enc setBuffer:x_sc offset:xsc_off atIndex:2];
        [enc setBuffer:y_h offset:y_off atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((tn + 3u) >> 2u, (M + 127u) >> 7u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    /* Auto-selecting Dense Prefill (M5 NAX bm128/bm64 when has_nax(), else Metal 3.2 h8x8) */
    bool encode_prefill_dense(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis, NSUInteger trellis_off,
        id<MTLBuffer> x_f32, NSUInteger x_off,
        id<MTLBuffer> su,
        id<MTLBuffer> sv,
        id<MTLBuffer> bias,
        id<MTLBuffer> scratch_i8_or_xh,
        id<MTLBuffer> scratch_xsc,
        id<MTLBuffer> scratch_yh,
        id<MTLBuffer> y_out, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        bool has_bias = false,
        bool sv_prescaled = true,
        bool layout_k_major = false)
    {
        if (!enc || !trellis || !x_f32 || !su || !sv || !scratch_i8_or_xh || !scratch_yh || !y_out) return false;
        const float sv_mult = sv_prescaled ? 1.0f : (1.0f / 128.0f);
        if (has_nax() && scratch_xsc != nil) {
            if (!encode_rot_q8(enc, x_f32, x_off, su, 0, scratch_i8_or_xh, 0, scratch_xsc, 0, M, K)) return false;
            bool ok = (M >= 128u)
                ? encode_prefill_nax_bm128(enc, trellis, trellis_off, scratch_i8_or_xh, 0, scratch_xsc, 0,
                                           scratch_yh, 0, M, K, N_pad, bits2, variant, layout_k_major)
                : encode_prefill_nax_bm64(enc, trellis, trellis_off, scratch_i8_or_xh, 0, scratch_xsc, 0,
                                          scratch_yh, 0, M, K, N_pad, bits2, variant, layout_k_major);
            if (!ok) return false;
            return encode_fwht128_batched(enc, scratch_yh, 0, sv, bias, y_out, y_off, M, N, N_pad, 1u, has_bias, sv_mult);
        }
        /* Metal 3.2 fallback (M1-M4 / BE_EMULATE_NO_NAX=1): orthonormal scale avoids FP16 overflow */
        const float inv_sq = 0.08838834764831844f;
        const float out_sv_mult = sv_prescaled ? 11.313708498984761f : inv_sq;
        if (!encode_fwht128_batched(enc, x_f32, x_off, su, nil, scratch_i8_or_xh, 0, M, K, K, 0u, false, inv_sq)) return false;
        if (!encode_m3_qmm_h8x8(enc, trellis, scratch_i8_or_xh, 0, scratch_yh, 0, M, K, N_pad, bits2, variant, 0u, 0u, 0u, 1.0f, 1.0f, trellis_off)) return false;
        return encode_fwht128_batched(enc, scratch_yh, 0, sv, bias, y_out, y_off, M, N, N_pad, 1u, has_bias, out_sv_mult);
    }

    bool encode_fused_qkv_gemv_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> wq, NSUInteger wq_off,
        id<MTLBuffer> wk, NSUInteger wk_off,
        id<MTLBuffer> wv, NSUInteger wv_off,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_q, id<MTLBuffer> su_k, id<MTLBuffer> su_v,
        id<MTLBuffer> sv_q, id<MTLBuffer> sv_k, id<MTLBuffer> sv_v,
        id<MTLBuffer> bias_q, id<MTLBuffer> bias_k, id<MTLBuffer> bias_v,
        id<MTLBuffer> yq, NSUInteger yq_off,
        id<MTLBuffer> yk, NSUInteger yk_off,
        id<MTLBuffer> yv, NSUInteger yv_off,
        uint32_t M, uint32_t K,
        uint32_t Nq, uint32_t Nq_pad,
        uint32_t Nk, uint32_t Nk_pad,
        uint32_t Nv, uint32_t Nv_pad,
        uint32_t bits2_q, uint32_t var_q,
        uint32_t bits2_k, uint32_t var_k,
        uint32_t bits2_v, uint32_t var_v,
        bool sv_prescaled = true,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        BeExl3SideDtype sv_dtype = BE_EXL3_SIDE_F32,
        bool layout_k_major = false)
    {
        if (!enc || !wq || !wk || !wv || !x || !su_q || !sv_q || !sv_k || !sv_v || !yq || !yk || !yv ||
            M == 0u || (K & 127u) != 0u || (Nq_pad & 127u) != 0u || (Nk_pad & 127u) != 0u || (Nv_pad & 127u) != 0u)
            return false;
        const bool hom = (bits2_q == bits2_k && bits2_q == bits2_v && var_q == var_k && var_q == var_v);
        id<MTLComputePipelineState> pso = hom ? get_fused_qkv_m1(bits2_q, var_q) : p_fused_qkv_m1;
        if (!pso) return false;
        id<MTLBuffer> suk_s = su_k ? su_k : su_q;
        id<MTLBuffer> suv_s = su_v ? su_v : su_q;
        const uint32_t same_su = (suk_s == su_q && suv_s == su_q) ? 1u : 0u;
        const uint32_t bQ = Nq_pad >> 7u, bK = Nk_pad >> 7u, bV = Nv_pad >> 7u;
        const uint32_t tot_blks = bQ + bK + bV;
        /* Saturate 40-core GPUs: 1 blk/TG up to 80 blks (GQA), 2 blks/TG up to 160, 3 blks/TG above */
        const uint32_t n_tgs = (tot_blks <= 80u) ? tot_blks
                             : ((tot_blks <= 160u) ? ((tot_blks + 1u) / 2u) : ((tot_blks + 2u) / 3u));
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, Nq, Nk, Nv, bQ, bK, bV, n_tgs, tk;
            uint32_t bits2_q, bits2_k, bits2_v, var_q, var_k, var_v;
            uint32_t same_su, has_bias_q, has_bias_k, has_bias_v;
            uint32_t su_dtype, sv_dtype, layout_k_major;
            float sv_scale;
        } qp = {
            M, K, Nq, Nk, Nv, bQ, bK, bV, n_tgs, K >> 4u,
            bits2_q, bits2_k, bits2_v, var_q, var_k, var_v,
            same_su, bias_q ? 1u : 0u, bias_k ? 1u : 0u, bias_v ? 1u : 0u,
            (uint32_t)su_dtype, (uint32_t)sv_dtype, layout_k_major ? 1u : 0u,
            sv_sc
        };
        const uint32_t n_kb = K >> 7u;
        uint32_t tg_th = (n_tgs * M <= 32u && n_kb >= 4u) ? 1024u : ((n_kb >= 2u) ? 512u : 256u);
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_th > max_t) tg_th = (max_t >= 512u) ? 512u : 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:wq offset:wq_off atIndex:0];
        [enc setBuffer:wk offset:wk_off atIndex:1];
        [enc setBuffer:wv offset:wv_off atIndex:2];
        [enc setBuffer:x offset:x_off atIndex:3];
        [enc setBuffer:su_q offset:0 atIndex:4];
        [enc setBuffer:suk_s offset:0 atIndex:5];
        [enc setBuffer:suv_s offset:0 atIndex:6];
        [enc setBuffer:sv_q offset:0 atIndex:7];
        [enc setBuffer:sv_k offset:0 atIndex:8];
        [enc setBuffer:sv_v offset:0 atIndex:9];
        [enc setBuffer:(bias_q ? bias_q : sv_q) offset:0 atIndex:10];
        [enc setBuffer:(bias_k ? bias_k : sv_k) offset:0 atIndex:11];
        [enc setBuffer:(bias_v ? bias_v : sv_v) offset:0 atIndex:12];
        [enc setBuffer:yq offset:yq_off atIndex:13];
        [enc setBuffer:yk offset:yk_off atIndex:14];
        [enc setBuffer:yv offset:yv_off atIndex:15];
        [enc setBytes:&qp length:sizeof(qp) atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, M, 1u) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
        return true;
    }

    bool encode_moe_fgu_gemv_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> gate_base, id<MTLBuffer> up_base,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_gate_base, id<MTLBuffer> su_up_base,
        id<MTLBuffer> sv_gate_base, id<MTLBuffer> sv_up_base,
        id<MTLBuffer> topk_ids,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> suh_offs,
        id<MTLBuffer> svh_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y_mid, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t E, uint32_t top_k,
        uint32_t bits2, uint32_t variant,
        uint32_t act_kind = 0u,
        float swiglu_limit = 0.0f,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        uint64_t trellis_stride_bytes = 0u,
        uint64_t su_stride_bytes = 0u,
        uint64_t sv_stride_bytes = 0u,
        bool sv_prescaled = true,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        BeExl3SideDtype sv_dtype = BE_EXL3_SIDE_F32,
        bool layout_k_major = false)
    {
        if (!enc || !gate_base || !up_base || !x || !su_gate_base || !sv_gate_base || !sv_up_base ||
            !topk_ids || !y_mid || M == 0u || top_k == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u)
            return false;
        id<MTLComputePipelineState> pso = has_per_expert_cb ? p_moe_fgu_m1 : get_moe_fgu_m1(bits2, variant);
        if (!pso) return false;
        id<MTLBuffer> su_u_s = su_up_base ? su_up_base : su_gate_base;
        const uint32_t same_su = (!use_offset_table && su_u_s == su_gate_base) ? 1u : 0u;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        const uint64_t su_eb = (su_dtype == BE_EXL3_SIDE_F32) ? 4u : ((su_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t sv_eb = (sv_dtype == BE_EXL3_SIDE_F32) ? 4u : ((sv_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t su_st = su_stride_bytes ? su_stride_bytes : (su_eb ? (uint64_t)K * su_eb : ((uint64_t)K >> 3u));
        const uint64_t sv_st = sv_stride_bytes ? sv_stride_bytes : (sv_eb ? (uint64_t)N_pad * sv_eb : ((uint64_t)N_pad >> 3u));
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, E, top_k, tk, tn, bits2, variant, act_kind, same_su;
            uint32_t use_offset_table, has_per_expert_cb, su_dtype, sv_dtype, layout_k_major;
            uint32_t use_tile_table, write_sorted, n_tiles;
            uint64_t trellis_stride_bytes, su_stride_bytes, sv_stride_bytes;
            float sv_scale, swiglu_limit;
        } fp = {
            M, K, N, N_pad, E, top_k, tk, tn, bits2, variant, act_kind, same_su,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u,
            (uint32_t)su_dtype, (uint32_t)sv_dtype, layout_k_major ? 1u : 0u,
            0u, 0u, M * top_k,
            tr_st, su_st, sv_st, sv_sc, swiglu_limit
        };
        const uint32_t n_blks = N_pad >> 7u;
        const uint32_t n_kb = K >> 7u;
        uint32_t tg_th = (n_blks * M * top_k <= 32u && n_kb >= 4u) ? 1024u : ((n_kb >= 2u) ? 512u : 256u);
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_th > max_t) tg_th = (max_t >= 512u) ? 512u : 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:gate_base offset:0 atIndex:0];
        [enc setBuffer:up_base offset:0 atIndex:1];
        [enc setBuffer:x offset:x_off atIndex:2];
        [enc setBuffer:su_gate_base offset:0 atIndex:3];
        [enc setBuffer:su_u_s offset:0 atIndex:4];
        [enc setBuffer:sv_gate_base offset:0 atIndex:5];
        [enc setBuffer:sv_up_base offset:0 atIndex:6];
        [enc setBuffer:topk_ids offset:0 atIndex:7];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : topk_ids) offset:0 atIndex:8];
        [enc setBuffer:(suh_offs ? suh_offs : topk_ids) offset:0 atIndex:9];
        [enc setBuffer:(svh_offs ? svh_offs : topk_ids) offset:0 atIndex:10];
        [enc setBuffer:(cb_offs ? cb_offs : topk_ids) offset:0 atIndex:11];
        [enc setBuffer:y_mid offset:y_off atIndex:12];
        [enc setBytes:&fp length:sizeof(fp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, M * top_k, 1u) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
        return true;
    }

    bool encode_moe_fgu_gemv_m8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> gate_base, id<MTLBuffer> up_base,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_gate_base, id<MTLBuffer> su_up_base,
        id<MTLBuffer> sv_gate_base, id<MTLBuffer> sv_up_base,
        id<MTLBuffer> topk_ids,
        id<MTLBuffer> tile_table,
        id<MTLBuffer> sorted_tok_ids,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> suh_offs,
        id<MTLBuffer> svh_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y_mid, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t E, uint32_t top_k,
        uint32_t n_tiles,
        uint32_t bits2, uint32_t variant,
        uint32_t act_kind = 0u,
        float swiglu_limit = 0.0f,
        bool use_tile_table = true,
        bool write_sorted = false,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        uint64_t trellis_stride_bytes = 0u,
        uint64_t su_stride_bytes = 0u,
        uint64_t sv_stride_bytes = 0u,
        bool sv_prescaled = true,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        BeExl3SideDtype sv_dtype = BE_EXL3_SIDE_F32,
        bool layout_k_major = false)
    {
        if (!enc || !gate_base || !up_base || !x || !su_gate_base || !sv_gate_base || !sv_up_base ||
            !topk_ids || !y_mid || M == 0u || top_k == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u)
            return false;
        id<MTLComputePipelineState> pso = has_per_expert_cb ? p_moe_fgu_m8 : get_moe_fgu_m8(bits2, variant);
        if (!pso) return false;
        id<MTLBuffer> su_u_s = su_up_base ? su_up_base : su_gate_base;
        const uint32_t same_su = (!use_offset_table && su_u_s == su_gate_base) ? 1u : 0u;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint32_t nt = use_tile_table ? n_tiles : (M * top_k);
        if (nt == 0u) return true;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        const uint64_t su_eb = (su_dtype == BE_EXL3_SIDE_F32) ? 4u : ((su_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t sv_eb = (sv_dtype == BE_EXL3_SIDE_F32) ? 4u : ((sv_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t su_st = su_stride_bytes ? su_stride_bytes : (su_eb ? (uint64_t)K * su_eb : ((uint64_t)K >> 3u));
        const uint64_t sv_st = sv_stride_bytes ? sv_stride_bytes : (sv_eb ? (uint64_t)N_pad * sv_eb : ((uint64_t)N_pad >> 3u));
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, E, top_k, tk, tn, bits2, variant, act_kind, same_su;
            uint32_t use_offset_table, has_per_expert_cb, su_dtype, sv_dtype, layout_k_major;
            uint32_t use_tile_table, write_sorted, n_tiles;
            uint64_t trellis_stride_bytes, su_stride_bytes, sv_stride_bytes;
            float sv_scale, swiglu_limit;
        } fp = {
            M, K, N, N_pad, E, top_k, tk, tn, bits2, variant, act_kind, same_su,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u,
            (uint32_t)su_dtype, (uint32_t)sv_dtype, layout_k_major ? 1u : 0u,
            (use_tile_table && tile_table && sorted_tok_ids) ? 1u : 0u, write_sorted ? 1u : 0u, nt,
            tr_st, su_st, sv_st, sv_sc, swiglu_limit
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:gate_base offset:0 atIndex:0];
        [enc setBuffer:up_base offset:0 atIndex:1];
        [enc setBuffer:x offset:x_off atIndex:2];
        [enc setBuffer:su_gate_base offset:0 atIndex:3];
        [enc setBuffer:su_u_s offset:0 atIndex:4];
        [enc setBuffer:sv_gate_base offset:0 atIndex:5];
        [enc setBuffer:sv_up_base offset:0 atIndex:6];
        [enc setBuffer:topk_ids offset:0 atIndex:7];
        [enc setBuffer:(tile_table ? tile_table : topk_ids) offset:0 atIndex:8];
        [enc setBuffer:(sorted_tok_ids ? sorted_tok_ids : topk_ids) offset:0 atIndex:9];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : topk_ids) offset:0 atIndex:10];
        [enc setBuffer:(suh_offs ? suh_offs : topk_ids) offset:0 atIndex:11];
        [enc setBuffer:(svh_offs ? svh_offs : topk_ids) offset:0 atIndex:12];
        [enc setBuffer:(cb_offs ? cb_offs : topk_ids) offset:0 atIndex:13];
        [enc setBuffer:y_mid offset:y_off atIndex:14];
        [enc setBytes:&fp length:sizeof(fp) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(N_pad >> 7u, nt, 1u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_moe_down_reduce_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> down_base,
        id<MTLBuffer> x_mid, NSUInteger x_off,
        id<MTLBuffer> su_base,
        id<MTLBuffer> sv_base,
        id<MTLBuffer> topk_ids,
        id<MTLBuffer> topk_weights,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> suh_offs,
        id<MTLBuffer> svh_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t E, uint32_t top_k,
        uint32_t bits2, uint32_t variant,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        uint64_t trellis_stride_bytes = 0u,
        uint64_t su_stride_bytes = 0u,
        uint64_t sv_stride_bytes = 0u,
        bool sv_prescaled = true,
        bool accumulate = false,
        float routed_scale = 1.0f,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        BeExl3SideDtype sv_dtype = BE_EXL3_SIDE_F32,
        bool layout_k_major = false)
    {
        if (!enc || !down_base || !x_mid || !su_base || !sv_base || !topk_ids || !topk_weights || !y ||
            M == 0u || top_k == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = has_per_expert_cb ? p_moe_down_m1 : get_moe_down_m1(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        const uint64_t su_eb = (su_dtype == BE_EXL3_SIDE_F32) ? 4u : ((su_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t sv_eb = (sv_dtype == BE_EXL3_SIDE_F32) ? 4u : ((sv_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t su_st = su_stride_bytes ? su_stride_bytes : (su_eb ? (uint64_t)K * su_eb : ((uint64_t)K >> 3u));
        const uint64_t sv_st = sv_stride_bytes ? sv_stride_bytes : (sv_eb ? (uint64_t)N_pad * sv_eb : ((uint64_t)N_pad >> 3u));
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, E, top_k, tk, tn, bits2, variant;
            uint32_t use_offset_table, has_per_expert_cb, su_dtype, sv_dtype, layout_k_major, accumulate;
            uint64_t trellis_stride_bytes, su_stride_bytes, sv_stride_bytes;
            float sv_scale, routed_scale;
        } dp = {
            M, K, N, N_pad, E, top_k, tk, tn, bits2, variant,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u,
            (uint32_t)su_dtype, (uint32_t)sv_dtype, layout_k_major ? 1u : 0u, accumulate ? 1u : 0u,
            tr_st, su_st, sv_st, sv_sc, routed_scale
        };
        const uint32_t n_blks = N_pad >> 7u;
        uint32_t tg_th = (top_k >= 4u && n_blks * M <= 48u) ? 1024u : ((top_k >= 2u) ? 512u : 256u);
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_th > max_t) tg_th = (max_t >= 512u) ? 512u : 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:down_base offset:0 atIndex:0];
        [enc setBuffer:x_mid offset:x_off atIndex:1];
        [enc setBuffer:su_base offset:0 atIndex:2];
        [enc setBuffer:sv_base offset:0 atIndex:3];
        [enc setBuffer:topk_ids offset:0 atIndex:4];
        [enc setBuffer:topk_weights offset:0 atIndex:5];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : topk_ids) offset:0 atIndex:6];
        [enc setBuffer:(suh_offs ? suh_offs : topk_ids) offset:0 atIndex:7];
        [enc setBuffer:(svh_offs ? svh_offs : topk_ids) offset:0 atIndex:8];
        [enc setBuffer:(cb_offs ? cb_offs : topk_ids) offset:0 atIndex:9];
        [enc setBuffer:y offset:y_off atIndex:10];
        [enc setBytes:&dp length:sizeof(dp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, M, 1u) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
        return true;
    }

    bool encode_moe_down_reduce_m8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> down_base,
        id<MTLBuffer> x_mid, NSUInteger x_off,
        id<MTLBuffer> su_base,
        id<MTLBuffer> sv_base,
        id<MTLBuffer> topk_ids,
        id<MTLBuffer> topk_weights,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> suh_offs,
        id<MTLBuffer> svh_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t E, uint32_t top_k,
        uint32_t bits2, uint32_t variant,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        uint64_t trellis_stride_bytes = 0u,
        uint64_t su_stride_bytes = 0u,
        uint64_t sv_stride_bytes = 0u,
        bool sv_prescaled = true,
        bool accumulate = false,
        float routed_scale = 1.0f,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        BeExl3SideDtype sv_dtype = BE_EXL3_SIDE_F32,
        bool layout_k_major = false)
    {
        if (!enc || !down_base || !x_mid || !su_base || !sv_base || !topk_ids || !topk_weights || !y ||
            M == 0u || top_k == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = has_per_expert_cb ? p_moe_down_m8 : get_moe_down_m8(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        const uint64_t su_eb = (su_dtype == BE_EXL3_SIDE_F32) ? 4u : ((su_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t sv_eb = (sv_dtype == BE_EXL3_SIDE_F32) ? 4u : ((sv_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t su_st = su_stride_bytes ? su_stride_bytes : (su_eb ? (uint64_t)K * su_eb : ((uint64_t)K >> 3u));
        const uint64_t sv_st = sv_stride_bytes ? sv_stride_bytes : (sv_eb ? (uint64_t)N_pad * sv_eb : ((uint64_t)N_pad >> 3u));
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, E, top_k, tk, tn, bits2, variant;
            uint32_t use_offset_table, has_per_expert_cb, su_dtype, sv_dtype, layout_k_major, accumulate;
            uint64_t trellis_stride_bytes, su_stride_bytes, sv_stride_bytes;
            float sv_scale, routed_scale;
        } dp = {
            M, K, N, N_pad, E, top_k, tk, tn, bits2, variant,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u,
            (uint32_t)su_dtype, (uint32_t)sv_dtype, layout_k_major ? 1u : 0u, accumulate ? 1u : 0u,
            tr_st, su_st, sv_st, sv_sc, routed_scale
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:down_base offset:0 atIndex:0];
        [enc setBuffer:x_mid offset:x_off atIndex:1];
        [enc setBuffer:su_base offset:0 atIndex:2];
        [enc setBuffer:sv_base offset:0 atIndex:3];
        [enc setBuffer:topk_ids offset:0 atIndex:4];
        [enc setBuffer:topk_weights offset:0 atIndex:5];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : topk_ids) offset:0 atIndex:6];
        [enc setBuffer:(suh_offs ? suh_offs : topk_ids) offset:0 atIndex:7];
        [enc setBuffer:(svh_offs ? svh_offs : topk_ids) offset:0 atIndex:8];
        [enc setBuffer:(cb_offs ? cb_offs : topk_ids) offset:0 atIndex:9];
        [enc setBuffer:y offset:y_off atIndex:10];
        [enc setBytes:&dp length:sizeof(dp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(N_pad >> 7u, (M + 7u) >> 3u, 1u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_moe_sorted_prefill_nax_m32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_base,
        id<MTLBuffer> x_i8, NSUInteger x_off,
        id<MTLBuffer> x_sc, NSUInteger xsc_off,
        id<MTLBuffer> offsets,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y_h, NSUInteger y_off,
        uint32_t routes, uint32_t total_row_tiles,
        uint32_t K, uint32_t N_pad, uint32_t E,
        uint32_t bits2, uint32_t variant,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        uint64_t trellis_stride_bytes = 0u,
        bool layout_k_major = false)
    {
        if (!enc || !has_nax() || !trellis_base || !x_i8 || !x_sc || !offsets || !y_h ||
            routes == 0u || total_row_tiles == 0u || (K & 31u) != 0u || (N_pad & 15u) != 0u) return false;
        id<MTLComputePipelineState> pso = has_per_expert_cb ? p_nax_sorted_m32 : get_nax_sorted_m32(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        struct {
            uint32_t routes, K, N_pad, E, tk, tn, bits2, variant;
            uint32_t use_offset_table, has_per_expert_cb, layout_k_major, _pad0;
            uint64_t trellis_stride_bytes;
        } sp = {
            routes, K, N_pad, E, tk, tn, bits2, variant,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u, layout_k_major ? 1u : 0u, 0u,
            tr_st
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_base offset:0 atIndex:0];
        [enc setBuffer:x_i8 offset:x_off atIndex:1];
        [enc setBuffer:x_sc offset:xsc_off atIndex:2];
        [enc setBuffer:offsets offset:0 atIndex:3];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : offsets) offset:0 atIndex:4];
        [enc setBuffer:(cb_offs ? cb_offs : offsets) offset:0 atIndex:5];
        [enc setBuffer:y_h offset:y_off atIndex:6];
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((tn + 3u) >> 2u, total_row_tiles, 1u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    bool encode_moe_sorted_prefill_nax_m64(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_base,
        id<MTLBuffer> x_i8, NSUInteger x_off,
        id<MTLBuffer> x_sc, NSUInteger xsc_off,
        id<MTLBuffer> offsets,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y_h, NSUInteger y_off,
        uint32_t routes, uint32_t total_row_tiles,
        uint32_t K, uint32_t N_pad, uint32_t E,
        uint32_t bits2, uint32_t variant,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        uint64_t trellis_stride_bytes = 0u,
        bool layout_k_major = false)
    {
        if (!enc || !has_nax() || !trellis_base || !x_i8 || !x_sc || !offsets || !y_h ||
            routes == 0u || total_row_tiles == 0u || (K & 31u) != 0u || (N_pad & 15u) != 0u) return false;
        id<MTLComputePipelineState> pso = has_per_expert_cb ? p_nax_sorted_m64 : get_nax_sorted_m64(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        struct {
            uint32_t routes, K, N_pad, E, tk, tn, bits2, variant;
            uint32_t use_offset_table, has_per_expert_cb, layout_k_major, _pad0;
            uint64_t trellis_stride_bytes;
        } sp = {
            routes, K, N_pad, E, tk, tn, bits2, variant,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u, layout_k_major ? 1u : 0u, 0u,
            tr_st
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_base offset:0 atIndex:0];
        [enc setBuffer:x_i8 offset:x_off atIndex:1];
        [enc setBuffer:x_sc offset:xsc_off atIndex:2];
        [enc setBuffer:offsets offset:0 atIndex:3];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : offsets) offset:0 atIndex:4];
        [enc setBuffer:(cb_offs ? cb_offs : offsets) offset:0 atIndex:5];
        [enc setBuffer:y_h offset:y_off atIndex:6];
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((tn + 3u) >> 2u, total_row_tiles, 1u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    bool encode_moe_prefill_m3_h8x8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_base,
        id<MTLBuffer> x_h, NSUInteger x_off,
        id<MTLBuffer> offsets,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y_h, NSUInteger y_off,
        uint32_t routes, uint32_t total_row_tiles,
        uint32_t K, uint32_t N_pad, uint32_t E,
        uint32_t bits2, uint32_t variant,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        uint64_t trellis_stride_bytes = 0u,
        bool layout_k_major = false,
        float x_scale = 1.0f, float out_scale = 1.0f)
    {
        if (!enc || !trellis_base || !x_h || !offsets || !y_h ||
            routes == 0u || total_row_tiles == 0u || (K & 31u) != 0u || (N_pad & 15u) != 0u) return false;
        id<MTLComputePipelineState> pso = has_per_expert_cb ? p_moe_m3_h8x8 : get_moe_m3_h8x8(bits2, variant);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        struct {
            uint32_t routes, K, N_pad, E, tk, tn, bits2, variant;
            uint32_t use_offset_table, has_per_expert_cb, layout_k_major, _pad0;
            uint64_t trellis_stride_bytes;
            float x_scale, out_scale;
        } mp = {
            routes, K, N_pad, E, tk, tn, bits2, variant,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u, layout_k_major ? 1u : 0u, 0u,
            tr_st, x_scale, out_scale
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_base offset:0 atIndex:0];
        [enc setBuffer:x_h offset:x_off atIndex:1];
        [enc setBuffer:offsets offset:0 atIndex:2];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : offsets) offset:0 atIndex:3];
        [enc setBuffer:(cb_offs ? cb_offs : offsets) offset:0 atIndex:4];
        [enc setBuffer:y_h offset:y_off atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((tn + 3u) >> 2u, total_row_tiles, 1u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    bool encode_moe_fwht128_out(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> yr_a, NSUInteger ya_off,
        id<MTLBuffer> yr_b, NSUInteger yb_off,
        id<MTLBuffer> sv_a_base,
        id<MTLBuffer> sv_b_base,
        id<MTLBuffer> expert_ids,
        id<MTLBuffer> tok_to_route,
        id<MTLBuffer> topk_weights,
        id<MTLBuffer> svh_offs,
        id<MTLBuffer> y_out, NSUInteger y_off,
        uint32_t rows, uint32_t N, uint32_t N_pad, uint32_t E, uint32_t top_k,
        uint32_t mode,
        uint32_t act_kind = 0u,
        float swiglu_limit = 0.0f,
        bool use_offset_table = false,
        uint64_t sv_stride_bytes = 0u,
        bool sv_prescaled = true,
        bool accumulate = false,
        float routed_scale = 1.0f,
        BeExl3SideDtype sv_dtype = BE_EXL3_SIDE_F32,
        float extra_sv_mult = 1.0f) const
    {
        if (!enc || !p_moe_out || !yr_a || !sv_a_base || !expert_ids || !y_out ||
            rows == 0u || (N_pad & 127u) != 0u) return false;
        const uint64_t sv_eb = (sv_dtype == BE_EXL3_SIDE_F32) ? 4u : ((sv_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t sv_st = sv_stride_bytes ? sv_stride_bytes : (sv_eb ? (uint64_t)N_pad * sv_eb : ((uint64_t)N_pad >> 3u));
        const float sv_sc = (sv_prescaled ? 1.0f : (1.0f / 128.0f)) * extra_sv_mult;
        struct {
            uint32_t rows, N, N_pad, E, top_k, mode, act_kind, use_offset_table, sv_dtype, accumulate;
            uint64_t sv_stride_bytes;
            float sv_scale, swiglu_limit, routed_scale;
        } op = {
            rows, N, N_pad, E, top_k, mode, act_kind, use_offset_table ? 1u : 0u,
            (uint32_t)sv_dtype, accumulate ? 1u : 0u, sv_st, sv_sc, swiglu_limit, routed_scale
        };
        [enc setComputePipelineState:p_moe_out];
        [enc setBuffer:yr_a offset:ya_off atIndex:0];
        [enc setBuffer:(yr_b ? yr_b : yr_a) offset:(yr_b ? yb_off : ya_off) atIndex:1];
        [enc setBuffer:sv_a_base offset:0 atIndex:2];
        [enc setBuffer:(sv_b_base ? sv_b_base : sv_a_base) offset:0 atIndex:3];
        [enc setBuffer:expert_ids offset:0 atIndex:4];
        [enc setBuffer:(tok_to_route ? tok_to_route : expert_ids) offset:0 atIndex:5];
        [enc setBuffer:(topk_weights ? topk_weights : yr_a) offset:0 atIndex:6];
        [enc setBuffer:(svh_offs ? svh_offs : expert_ids) offset:0 atIndex:7];
        [enc setBuffer:y_out offset:y_off atIndex:8];
        [enc setBytes:&op length:sizeof(op) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(N_pad >> 7u, (rows + 7u) >> 3u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    /* Auto-selecting Sorted MoE Prefill (M5 NAX m32/m64 when has_nax(), else Metal 3.2 h8x8) */
    bool encode_moe_sorted_prefill(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_base,
        id<MTLBuffer> x_in, NSUInteger x_off,
        id<MTLBuffer> x_sc, NSUInteger xsc_off,
        id<MTLBuffer> offsets,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y_h, NSUInteger y_off,
        uint32_t routes, uint32_t total_row_tiles_32, uint32_t total_row_tiles_64,
        uint32_t K, uint32_t N_pad, uint32_t E,
        uint32_t bits2, uint32_t variant,
        bool use_m64_when_nax = true,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        uint64_t trellis_stride_bytes = 0u,
        bool layout_k_major = false)
    {
        if (has_nax() && x_sc != nil) {
            if (use_m64_when_nax && total_row_tiles_64 > 0u) {
                return encode_moe_sorted_prefill_nax_m64(
                    enc, trellis_base, x_in, x_off, x_sc, xsc_off, offsets, expert_trellis_offs, cb_offs,
                    y_h, y_off, routes, total_row_tiles_64, K, N_pad, E, bits2, variant,
                    use_offset_table, has_per_expert_cb, trellis_stride_bytes, layout_k_major);
            }
            return encode_moe_sorted_prefill_nax_m32(
                enc, trellis_base, x_in, x_off, x_sc, xsc_off, offsets, expert_trellis_offs, cb_offs,
                y_h, y_off, routes, total_row_tiles_32, K, N_pad, E, bits2, variant,
                use_offset_table, has_per_expert_cb, trellis_stride_bytes, layout_k_major);
        }
        return encode_moe_prefill_m3_h8x8(
            enc, trellis_base, x_in, x_off, offsets, expert_trellis_offs, cb_offs,
            y_h, y_off, routes, total_row_tiles_32, K, N_pad, E, bits2, variant,
            use_offset_table, has_per_expert_cb, trellis_stride_bytes, layout_k_major);
    }

    /* =========================================================================
     * Wave 26E Roofline EXL3 Dispatchers:
     *   - Zero-host-sync Indirect Sorted MoE Prefill (m16/m32/m64 NAX & m32 M3.2!)
     *   - Zero-K-Barrier Pre-Rotated MoE M=1 Decode (1-2 barriers total, 0-ULP!)
     *   - Single-Launch Grouped wo_a EXL3 BF16->F32 (64 TGs, 0 transposes!)
     * ========================================================================= */

    bool encode_moe_prerot_f32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_a_base, id<MTLBuffer> su_b_base,
        id<MTLBuffer> topk_ids, id<MTLBuffer> suh_offs,
        id<MTLBuffer> x_rot_a, NSUInteger xa_off,
        id<MTLBuffer> x_rot_b, NSUInteger xb_off,
        uint32_t M, uint32_t K, uint32_t E, uint32_t top_k,
        uint32_t mode,
        bool use_offset_table = false,
        uint64_t su_stride_bytes = 0u,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32) const
    {
        if (!enc || !p_moe_prerot || !x || !su_a_base || !topk_ids || !x_rot_a ||
            M == 0u || top_k == 0u || (K & 127u) != 0u) return false;
        const uint64_t su_eb = (su_dtype == BE_EXL3_SIDE_F32) ? 4u : ((su_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t su_st = su_stride_bytes ? su_stride_bytes : (su_eb ? (uint64_t)K * su_eb : ((uint64_t)K >> 3u));
        struct {
            uint32_t M, K, E, top_k, mode, use_offset_table, su_dtype, _pad0;
            uint64_t su_stride_bytes;
        } rp = { M, K, E, top_k, mode, use_offset_table ? 1u : 0u, (uint32_t)su_dtype, 0u, su_st };
        [enc setComputePipelineState:p_moe_prerot];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:su_a_base offset:0 atIndex:1];
        [enc setBuffer:(su_b_base ? su_b_base : su_a_base) offset:0 atIndex:2];
        [enc setBuffer:topk_ids offset:0 atIndex:3];
        [enc setBuffer:(suh_offs ? suh_offs : topk_ids) offset:0 atIndex:4];
        [enc setBuffer:x_rot_a offset:xa_off atIndex:5];
        [enc setBuffer:(x_rot_b ? x_rot_b : x_rot_a) offset:(x_rot_b ? xb_off : xa_off) atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, M * top_k, (mode == 0u) ? 2u : 1u)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return true;
    }

    bool encode_moe_fgu_prerot_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> gate_base, id<MTLBuffer> up_base,
        id<MTLBuffer> x_rot_g, NSUInteger xg_off,
        id<MTLBuffer> x_rot_u, NSUInteger xu_off,
        id<MTLBuffer> sv_gate_base, id<MTLBuffer> sv_up_base,
        id<MTLBuffer> topk_ids,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> svh_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y_mid, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t E, uint32_t top_k,
        uint32_t bits2, uint32_t variant,
        uint32_t act_kind = 0u,
        float swiglu_limit = 0.0f,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        bool hetero_variant = false,
        uint64_t trellis_stride_bytes = 0u,
        uint64_t sv_stride_bytes = 0u,
        bool sv_prescaled = true,
        BeExl3SideDtype sv_dtype = BE_EXL3_SIDE_F32,
        bool layout_k_major = false)
    {
        if (!enc || !gate_base || !up_base || !x_rot_g || !x_rot_u || !sv_gate_base || !sv_up_base ||
            !topk_ids || !y_mid || M == 0u || top_k == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        const uint32_t fc_b2 = has_per_expert_cb ? 0u : bits2;
        const uint32_t fc_vr = (has_per_expert_cb && hetero_variant) ? 255u : variant;
        id<MTLComputePipelineState> pso = (fc_vr == 255u) ? p_moe_fgu_prerot_m1 : get_moe_fgu_prerot_m1(fc_b2, fc_vr);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        const uint64_t sv_eb = (sv_dtype == BE_EXL3_SIDE_F32) ? 4u : ((sv_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t sv_st = sv_stride_bytes ? sv_stride_bytes : (sv_eb ? (uint64_t)N_pad * sv_eb : ((uint64_t)N_pad >> 3u));
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, K, N, N_pad, E, top_k, tk, tn, bits2, variant, act_kind, same_su;
            uint32_t use_offset_table, has_per_expert_cb, su_dtype, sv_dtype, layout_k_major;
            uint32_t use_tile_table, write_sorted, n_tiles;
            uint64_t trellis_stride_bytes, su_stride_bytes, sv_stride_bytes;
            float sv_scale, swiglu_limit;
        } fp = {
            M, K, N, N_pad, E, top_k, tk, tn, bits2, variant, act_kind, 0u,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u,
            0u, (uint32_t)sv_dtype, layout_k_major ? 1u : 0u,
            0u, 0u, M * top_k,
            tr_st, 0u, sv_st, sv_sc, swiglu_limit
        };
        const uint32_t n_blks = N_pad >> 7u;
        uint32_t tg_th = (n_blks * M * top_k <= 160u) ? 512u : 256u;
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_th > max_t) tg_th = 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:gate_base offset:0 atIndex:0];
        [enc setBuffer:up_base offset:0 atIndex:1];
        [enc setBuffer:x_rot_g offset:xg_off atIndex:2];
        [enc setBuffer:x_rot_u offset:xu_off atIndex:3];
        [enc setBuffer:sv_gate_base offset:0 atIndex:4];
        [enc setBuffer:sv_up_base offset:0 atIndex:5];
        [enc setBuffer:topk_ids offset:0 atIndex:6];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : topk_ids) offset:0 atIndex:7];
        [enc setBuffer:(svh_offs ? svh_offs : topk_ids) offset:0 atIndex:8];
        [enc setBuffer:(cb_offs ? cb_offs : topk_ids) offset:0 atIndex:9];
        [enc setBuffer:y_mid offset:y_off atIndex:10];
        [enc setBytes:&fp length:sizeof(fp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, M * top_k, 1u) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
        return true;
    }

    bool encode_moe_down_prerot_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> down_base,
        id<MTLBuffer> x_rot_d, NSUInteger xd_off,
        id<MTLBuffer> sv_base,
        id<MTLBuffer> topk_ids,
        id<MTLBuffer> topk_weights,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> svh_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t E, uint32_t top_k,
        uint32_t bits2, uint32_t variant,
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        bool hetero_variant = false,
        uint64_t trellis_stride_bytes = 0u,
        uint64_t sv_stride_bytes = 0u,
        bool sv_prescaled = true,
        bool accumulate = false,
        float routed_scale = 1.0f,
        BeExl3SideDtype sv_dtype = BE_EXL3_SIDE_F32,
        bool layout_k_major = false,
        bool split_routes = false)
    {
        if (!enc || !down_base || !x_rot_d || !sv_base || !topk_ids || !topk_weights || !y ||
            M == 0u || top_k == 0u || (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        const uint32_t fc_b2 = has_per_expert_cb ? 0u : bits2;
        const uint32_t fc_vr = (has_per_expert_cb && hetero_variant) ? 255u : variant;
        id<MTLComputePipelineState> pso = (fc_vr == 255u) ? p_moe_down_prerot_m1 : get_moe_down_prerot_m1(fc_b2, fc_vr);
        if (!pso) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        const uint64_t sv_eb = (sv_dtype == BE_EXL3_SIDE_F32) ? 4u : ((sv_dtype == BE_EXL3_SIDE_F16) ? 2u : 0u);
        const uint64_t sv_st = sv_stride_bytes ? sv_stride_bytes : (sv_eb ? (uint64_t)N_pad * sv_eb : ((uint64_t)N_pad >> 3u));
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        const uint32_t acc_mode = split_routes ? 2u : (accumulate ? 1u : 0u);
        struct {
            uint32_t M, K, N, N_pad, E, top_k, tk, tn, bits2, variant;
            uint32_t use_offset_table, has_per_expert_cb, su_dtype, sv_dtype, layout_k_major, accumulate;
            uint64_t trellis_stride_bytes, su_stride_bytes, sv_stride_bytes;
            float sv_scale, routed_scale;
        } dp = {
            M, K, N, N_pad, E, top_k, tk, tn, bits2, variant,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u,
            0u, (uint32_t)sv_dtype, layout_k_major ? 1u : 0u, acc_mode,
            tr_st, 0u, sv_st, sv_sc, routed_scale
        };
        const uint32_t n_blks = N_pad >> 7u;
        uint32_t tg_th = split_routes ? 256u : ((top_k >= 4u && n_blks * M <= 48u) ? 1024u : ((top_k >= 2u) ? 512u : 256u));
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_th > max_t) tg_th = (max_t >= 512u) ? 512u : 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:down_base offset:0 atIndex:0];
        [enc setBuffer:x_rot_d offset:xd_off atIndex:1];
        [enc setBuffer:sv_base offset:0 atIndex:2];
        [enc setBuffer:topk_ids offset:0 atIndex:3];
        [enc setBuffer:topk_weights offset:0 atIndex:4];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : topk_ids) offset:0 atIndex:5];
        [enc setBuffer:(svh_offs ? svh_offs : topk_ids) offset:0 atIndex:6];
        [enc setBuffer:(cb_offs ? cb_offs : topk_ids) offset:0 atIndex:7];
        [enc setBuffer:y offset:y_off atIndex:8];
        [enc setBytes:&dp length:sizeof(dp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, split_routes ? (M * top_k) : M, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
        return true;
    }

    /* Zero-K-Barrier Pre-Rotated Split-K Dense EXL3 M=1 Linear (with optional fused F32/BF16 RNE output!) */
    bool encode_dense_prerot_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_u32,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_vec,
        id<MTLBuffer> sv_vec,
        id<MTLBuffer> bias_vec,
        id<MTLBuffer> scratch_xh,
        id<MTLBuffer> scratch_part,
        id<MTLBuffer> y_f32, NSUInteger yf_off,
        id<MTLBuffer> y_bf16, NSUInteger yb_off,
        uint32_t K, uint32_t N, uint32_t N_pad,
        uint32_t bits2, uint32_t variant,
        uint32_t out_mode = 0u,
        bool has_bias = false,
        bool sv_prescaled = true,
        bool concurrent_enc = false)
    {
        if (!enc || !trellis_u32 || !x || !su_vec || !sv_vec || !scratch_xh || !p_splitk_out_m1 ||
            (K & 127u) != 0u || (N_pad & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_dense_prerot_m1(bits2, variant);
        if (!pso) return false;
        const float kInvSqrt128 = 0.08838834764831844f;
        const float sv_sc = sv_prescaled ? 11.313708498984761f : kInvSqrt128;
        if (!encode_fwht128_batched(enc, x, x_off, su_vec, nil, scratch_xh, 0, 1u, K, K, 0u, false, kInvSqrt128))
            return false;
        if (concurrent_enc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const uint32_t n_blks = N_pad >> 7u;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        uint32_t split_k = 1u;
        if (scratch_part != nil && tk >= 64u) {
            if (n_blks <= 6u) split_k = 8u;
            else if (n_blks <= 24u) split_k = 4u;
            else if (n_blks <= 32u && tk >= 256u) split_k = 2u;
        }
        if (split_k > 1u && [scratch_part length] < (NSUInteger)split_k * N_pad * 4u) split_k = 1u;
        const uint32_t tg_th = (split_k == 1u && n_blks <= 64u && tk >= 64u) ? 512u : 256u;
        struct {
            uint32_t K, N, N_pad, tk, tn, bits2, variant, split_k, has_bias, out_mode;
            float sv_scale;
            uint32_t _pad0;
        } dp = {
            K, N, N_pad, tk, tn, bits2, variant, split_k, (has_bias && bias_vec) ? 1u : 0u, out_mode, sv_sc, 0u
        };
        id<MTLBuffer> bi_s = (has_bias && bias_vec) ? bias_vec : sv_vec;
        id<MTLBuffer> yf_s = y_f32 ? y_f32 : scratch_xh;
        id<MTLBuffer> yb_s = y_bf16 ? y_bf16 : scratch_xh;
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_u32 offset:0 atIndex:0];
        [enc setBuffer:scratch_xh offset:0 atIndex:1];
        [enc setBuffer:sv_vec offset:0 atIndex:2];
        [enc setBuffer:bi_s offset:0 atIndex:3];
        [enc setBuffer:(split_k > 1u ? scratch_part : yf_s) offset:(split_k > 1u ? 0u : yf_off) atIndex:4];
        [enc setBuffer:yb_s offset:(y_bf16 ? yb_off : 0u) atIndex:5];
        [enc setBytes:&dp length:sizeof(dp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, split_k, 1u) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
        if (split_k > 1u) {
            if (concurrent_enc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_splitk_out_m1];
            [enc setBuffer:scratch_part offset:0 atIndex:0];
            [enc setBuffer:sv_vec offset:0 atIndex:1];
            [enc setBuffer:bi_s offset:0 atIndex:2];
            [enc setBuffer:yf_s offset:(y_f32 ? yf_off : 0u) atIndex:3];
            [enc setBuffer:yb_s offset:(y_bf16 ? yb_off : 0u) atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        return true;
    }

    bool encode_moe_rot_f32_sorted(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x, NSUInteger x_off,
        id<MTLBuffer> su_base, NSUInteger su_off,
        id<MTLBuffer> sorted_expert_ids, NSUInteger exp_off,
        id<MTLBuffer> sorted_tok_ids, NSUInteger tok_off,
        id<MTLBuffer> suh_offs, NSUInteger suh_offs_off,
        id<MTLBuffer> xh, NSUInteger xh_off,
        uint32_t routes, uint32_t K, uint32_t E,
        uint32_t in_rows, uint32_t in_div,
        bool use_src_idx, bool use_offset_table,
        uint64_t su_stride_bytes,
        BeExl3SideDtype su_dtype = BE_EXL3_SIDE_F32,
        float in_scale = 0.08838834764831844f) const
    {
        if (!enc || !p_moe_rot_f32_sorted || !x || !su_base || !sorted_expert_ids || !xh ||
            routes == 0u || (K & 127u) != 0u) return false;
        struct {
            uint32_t routes, K, E, in_rows, in_div, use_src_idx, su_dtype, use_offset_table;
            uint64_t su_stride_bytes;
            float in_scale;
        } rp = {
            routes, K, E, in_rows, in_div, use_src_idx ? 1u : 0u, (uint32_t)su_dtype,
            use_offset_table ? 1u : 0u, su_stride_bytes, in_scale
        };
        [enc setComputePipelineState:p_moe_rot_f32_sorted];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:su_base offset:su_off atIndex:1];
        [enc setBuffer:sorted_expert_ids offset:exp_off atIndex:2];
        [enc setBuffer:(use_src_idx && sorted_tok_ids ? sorted_tok_ids : sorted_expert_ids)
                offset:(use_src_idx && sorted_tok_ids ? tok_off : 0u) atIndex:3];
        [enc setBuffer:(use_offset_table && suh_offs ? suh_offs : sorted_expert_ids)
                offset:(use_offset_table && suh_offs ? suh_offs_off : 0u) atIndex:4];
        [enc setBuffer:xh offset:xh_off atIndex:5];
        [enc setBytes:&rp length:sizeof(rp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, routes, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return true;
    }

    bool encode_ogrp_gemv_m1(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_grp,
        id<MTLBuffer> x_bf, NSUInteger x_off,
        id<MTLBuffer> su_grp,
        id<MTLBuffer> sv_grp,
        id<MTLBuffer> scratch_xh,
        id<MTLBuffer> y_f32, NSUInteger y_off,
        uint32_t M, uint32_t o_grp, uint32_t o_lora, uint32_t grp_in,
        uint32_t bits2, uint32_t variant,
        uint64_t tr_grp_stride_u32,
        bool sv_prescaled = true,
        bool concurrent_enc = false)
    {
        if (!enc || !trellis_grp || !x_bf || !su_grp || !sv_grp || !scratch_xh || !y_f32 || !p_ogrp_prerot_bf16 ||
            M == 0u || o_grp == 0u || (grp_in & 127u) != 0u || (o_lora & 127u) != 0u) return false;
        id<MTLComputePipelineState> pso = get_ogrp_m1(bits2, variant);
        if (!pso) return false;
        const float sv_sc = sv_prescaled ? 11.313708498984761f : 0.08838834764831844f;
        struct {
            uint32_t M, o_grp, o_lora, grp_in, tk, tn, bits2, variant;
            uint64_t tr_grp_stride_u32;
            float sv_scale;
        } op = { M, o_grp, o_lora, grp_in, grp_in >> 4u, o_lora >> 4u, bits2, variant, tr_grp_stride_u32, sv_sc };
        [enc setComputePipelineState:p_ogrp_prerot_bf16];
        [enc setBuffer:x_bf offset:x_off atIndex:0];
        [enc setBuffer:su_grp offset:0 atIndex:1];
        [enc setBuffer:scratch_xh offset:0 atIndex:2];
        [enc setBytes:&op length:sizeof(op) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(grp_in >> 7u, o_grp, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (concurrent_enc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        uint32_t tg_th = ((o_lora >> 7u) * o_grp * M <= 96u) ? 512u : 256u;
        const uint32_t max_t = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        if (tg_th > max_t) tg_th = 256u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_grp offset:0 atIndex:0];
        [enc setBuffer:scratch_xh offset:0 atIndex:1];
        [enc setBuffer:sv_grp offset:0 atIndex:2];
        [enc setBuffer:y_f32 offset:y_off atIndex:3];
        [enc setBytes:&op length:sizeof(op) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(o_lora >> 7u, o_grp, M) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
        return true;
    }

    /* Zero-Host-Sync Indirect Sorted MoE Prefill (M5 NAX BM=16/32/64 BK=64 GOLD, or M3.2 h8x8 BM=32!) */
    bool encode_moe_sorted_prefill_indirect(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> trellis_base,
        id<MTLBuffer> x_in, NSUInteger x_off,
        id<MTLBuffer> x_sc, NSUInteger xsc_off,
        id<MTLBuffer> offsets,
        id<MTLBuffer> expert_trellis_offs,
        id<MTLBuffer> cb_offs,
        id<MTLBuffer> y_h, NSUInteger y_off,
        id<MTLBuffer> ind_buf, NSUInteger ind_off,
        uint32_t routes, uint32_t K, uint32_t N_pad, uint32_t E,
        uint32_t bits2, uint32_t variant,
        uint32_t bm_mode, /* 16, 32, or 64 (NAX); M3.2 always uses 32 */
        bool use_offset_table = false,
        bool has_per_expert_cb = false,
        bool hetero_variant = false,
        uint64_t trellis_stride_bytes = 0u,
        bool layout_k_major = false)
    {
        if (!enc || !trellis_base || !x_in || !offsets || !y_h || !ind_buf ||
            routes == 0u || (K & 31u) != 0u || (N_pad & 15u) != 0u) return false;
        const uint32_t tk = K >> 4u, tn = N_pad >> 4u;
        const uint64_t tr_st = trellis_stride_bytes ? trellis_stride_bytes : ((uint64_t)tk * tn * bits2 * 16u);
        const uint32_t fc_b2 = has_per_expert_cb ? 0u : bits2;
        const uint32_t fc_vr = (has_per_expert_cb && hetero_variant) ? 255u : variant;

        if (has_nax() && x_sc != nil) {
            id<MTLComputePipelineState> pso = nil;
            if (bm_mode == 16u) pso = (fc_vr == 255u) ? p_nax_sorted_m16 : get_nax_sorted_m16(fc_b2, fc_vr);
            else if (bm_mode == 64u) pso = (fc_vr == 255u) ? p_nax_sorted_m64 : get_nax_sorted_m64(fc_b2, fc_vr);
            else pso = (fc_vr == 255u) ? p_nax_sorted_m32 : get_nax_sorted_m32(fc_b2, fc_vr);
            if (!pso) return false;
            struct {
                uint32_t routes, K, N_pad, E, tk, tn, bits2, variant;
                uint32_t use_offset_table, has_per_expert_cb, layout_k_major, _pad0;
                uint64_t trellis_stride_bytes;
            } sp = {
                routes, K, N_pad, E, tk, tn, bits2, variant,
                use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u, layout_k_major ? 1u : 0u, 0u,
                tr_st
            };
            [enc setComputePipelineState:pso];
            [enc setBuffer:trellis_base offset:0 atIndex:0];
            [enc setBuffer:x_in offset:x_off atIndex:1];
            [enc setBuffer:x_sc offset:xsc_off atIndex:2];
            [enc setBuffer:offsets offset:0 atIndex:3];
            [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : offsets) offset:0 atIndex:4];
            [enc setBuffer:(cb_offs ? cb_offs : offsets) offset:0 atIndex:5];
            [enc setBuffer:y_h offset:y_off atIndex:6];
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:ind_off
                                  threadsPerThreadgroup:MTLSizeMake((bm_mode == 16u) ? 64u : 128u, 1, 1)];
            return true;
        }
        id<MTLComputePipelineState> pso = (fc_vr == 255u) ? p_moe_m3_h8x8 : get_moe_m3_h8x8(fc_b2, fc_vr);
        if (!pso) return false;
        struct {
            uint32_t routes, K, N_pad, E, tk, tn, bits2, variant;
            uint32_t use_offset_table, has_per_expert_cb, layout_k_major, _pad0;
            uint64_t trellis_stride_bytes;
            float x_scale, out_scale;
        } mp = {
            routes, K, N_pad, E, tk, tn, bits2, variant,
            use_offset_table ? 1u : 0u, has_per_expert_cb ? 1u : 0u, layout_k_major ? 1u : 0u, 0u,
            tr_st, 1.0f, 1.0f
        };
        [enc setComputePipelineState:pso];
        [enc setBuffer:trellis_base offset:0 atIndex:0];
        [enc setBuffer:x_in offset:x_off atIndex:1];
        [enc setBuffer:offsets offset:0 atIndex:2];
        [enc setBuffer:(expert_trellis_offs ? expert_trellis_offs : offsets) offset:0 atIndex:3];
        [enc setBuffer:(cb_offs ? cb_offs : offsets) offset:0 atIndex:4];
        [enc setBuffer:y_h offset:y_off atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:ind_off
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
};

using MetalExl3Ctx = MetalExl3Engine;
using BeMetalExl3  = MetalExl3Engine;

/* ============================================================================
 * Built-in Synthetic Parity + Roofline Micro-Benchmark Self-Test (< 45 MB RAM)
 * ============================================================================ */
static inline int be_exl3_wave19_selftest(id<MTLDevice> dev, bool run_bench = true) {
    if (!dev) {
        fprintf(stderr, "[exl3-w19-selftest] FAIL: nil MTLDevice\n");
        return 1;
    }
    MetalExl3Ctx ctx;
    if (!ctx.init(dev, !be_metal_emulate_no_nax())) {
        fprintf(stderr, "[exl3-w19-selftest] FAIL: MetalExl3Ctx::init() failed\n");
        return 1;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!q) return 1;

    auto rng_next = [](uint64_t &st) -> uint32_t {
        st ^= st >> 12u;
        st ^= st << 25u;
        st ^= st >> 27u;
        return (uint32_t)((st * 0x2545F4914F6CDD1DULL) >> 32u);
    };
    auto rng_f32 = [&](uint64_t &st) -> float {
        return ((float)(rng_next(st) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    };
    auto rel_l2 = [](const float *ref, const float *got, size_t n, float *max_abs_out = nullptr) -> double {
        double num = 0.0, den = 0.0;
        float ma = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            double d = (double)got[i] - (double)ref[i];
            num += d * d;
            den += (double)ref[i] * (double)ref[i];
            float ad = fabsf(got[i] - ref[i]);
            if (ad > ma) ma = ad;
        }
        if (max_abs_out) *max_abs_out = ma;
        return (den > 1e-18) ? std::sqrt(num / den) : std::sqrt(num);
    };
    auto cpu_act = [](float g, float u, uint32_t ak) -> float {
        if (ak == 1u) {
            float inner = std::max(-15.0f, std::min(15.0f, 0.7978845608028654f * (g + 0.044715f * g * g * g)));
            return 0.5f * g * (1.0f + std::tanh(inner)) * u;
        }
        float sig = (g >= 0.0f) ? (1.0f / (1.0f + std::exp(-g))) : (std::exp(g) / (1.0f + std::exp(g)));
        return (g * sig) * u;
    };

    const uint32_t test_bpw_bits2[] = { 2u, 3u, 4u, 5u, 6u, 8u, 10u, 12u, 16u }; /* 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0 bpw */
    const uint32_t n_rates = (uint32_t)(sizeof(test_bpw_bits2) / sizeof(test_bpw_bits2[0]));
    double worst_m1 = 0.0, worst_m8 = 0.0, worst_fgu = 0.0, worst_rot = 0.0, worst_h8 = 0.0;
    bool all_ok = true;

    @autoreleasepool {
        const uint32_t K = 384u;      /* non-512 multiple (3 * 128) tests tail K-blocks! */
        const uint32_t N = 300u;      /* non-128 multiple tests N tail + bias! */
        const uint32_t N_pad = 384u;
        const uint32_t tk = K >> 4u;
        const uint32_t tn = N_pad >> 4u;
        const uint32_t M_max = 11u;   /* non-8 multiple tests M8 tail! */

        uint64_t seed = 0x5EED19E3ULL;
        id<MTLBuffer> b_x    = [dev newBufferWithLength:(size_t)M_max * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xh   = [dev newBufferWithLength:(size_t)M_max * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xh2  = [dev newBufferWithLength:(size_t)M_max * K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_su_g = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_su_u = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sv_g = [dev newBufferWithLength:(size_t)N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sv_u = [dev newBufferWithLength:(size_t)N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bi_g = [dev newBufferWithLength:(size_t)N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bi_u = [dev newBufferWithLength:(size_t)N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_yh   = [dev newBufferWithLength:(size_t)M_max * N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_yref = [dev newBufferWithLength:(size_t)M_max * N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_yref2= [dev newBufferWithLength:(size_t)M_max * N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ygot = [dev newBufferWithLength:(size_t)M_max * N_pad * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dummy= [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];

        float *px = (float *)[b_x contents];
        for (size_t i = 0; i < (size_t)M_max * K; ++i) px[i] = rng_f32(seed);
        float *psug = (float *)[b_su_g contents], *psuu = (float *)[b_su_u contents];
        for (uint32_t i = 0; i < K; ++i) {
            psug[i] = (rng_next(seed) & 1u) ? -1.0f : 1.0f;
            psuu[i] = (rng_next(seed) & 1u) ? -1.0f : 1.0f;
        }
        float *psvg = (float *)[b_sv_g contents], *psvu = (float *)[b_sv_u contents];
        float *pbig = (float *)[b_bi_g contents], *pbiu = (float *)[b_bi_u contents];
        for (uint32_t i = 0; i < N_pad; ++i) {
            psvg[i] = ((rng_next(seed) & 1u) ? -1.0f : 1.0f) * (1.0f / 128.0f);
            psvu[i] = ((rng_next(seed) & 1u) ? -1.0f : 1.0f) * (1.0f / 128.0f);
            pbig[i] = rng_f32(seed) * 0.25f;
            pbiu[i] = rng_f32(seed) * 0.25f;
        }

        /* (A) Verify be_m_exl3_fwht128_batched (out-of-place + in-place) vs be_m_exl3_fwht128_scale */
        for (uint32_t m_case : { 1u, 5u, 11u }) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { m_case, K, K, 0u, 0u };
            [enc setComputePipelineState:ctx.p_rot128];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_su_g offset:0 atIndex:1];
            [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_xh offset:0 atIndex:3];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, m_case, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            std::memcpy([b_xh2 contents], [b_x contents], (size_t)m_case * K * 4u);
            ctx.encode_fwht128_batched(enc, b_xh2, 0, b_su_g, b_dummy, b_xh2, 0, m_case, K, K, 0u, false, 1.0f);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double er = rel_l2((const float *)[b_xh contents], (const float *)[b_xh2 contents], (size_t)m_case * K);
            if (er > worst_rot) worst_rot = er;
            if (er > 1e-5) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL rot128_batched M=%u err=%.3e\n", m_case, er); }
        }

        /* (B) Sweep bitrates 2, 3, 4, 6, 8 bpw (variants 0, 1, 2 cycling) */
        for (uint32_t ri = 0; ri < n_rates; ++ri) {
            const uint32_t bits2 = test_bpw_bits2[ri];
            const uint32_t variant = ri % 3u;
            const uint32_t n_u32 = bits2 * 4u;
            const size_t wbytes = (size_t)tn * tk * n_u32 * 4u;
            id<MTLBuffer> b_wg = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_wu = [dev newBufferWithLength:wbytes options:MTLResourceStorageModeShared];
            uint32_t *pwg = (uint32_t *)[b_wg contents];
            uint32_t *pwu = (uint32_t *)[b_wu contents];
            for (size_t i = 0; i < wbytes / 4u; ++i) {
                pwg[i] = rng_next(seed);
                pwu[i] = rng_next(seed);
            }

            /* (B1) M=1 Fused FWHT+EXL3 GEMV vs Unfused fwht128(0) + trellis_gemv_m1 + fwht128(1) */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { 1u, K, K, 0u, 0u };
                [enc setComputePipelineState:ctx.p_rot128];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_su_g offset:0 atIndex:1];
                [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_xh offset:0 atIndex:3];
                [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                    1u, K, N_pad, tk, tn, bits2 * 8u, bits2, variant, 0u, tn
                };
                [enc setComputePipelineState:ctx.get_gemv_m1(bits2, variant)];
                [enc setBuffer:b_wg offset:0 atIndex:0]; [enc setBuffer:b_xh offset:0 atIndex:1];
                [enc setBuffer:b_yh offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tn, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                struct { uint32_t M, D_in, D_pad, mode, hb; } rp1 = { 1u, N, N_pad, 1u, 1u };
                [enc setComputePipelineState:ctx.p_rot128];
                [enc setBuffer:b_yh offset:0 atIndex:0]; [enc setBuffer:b_sv_g offset:0 atIndex:1];
                [enc setBuffer:b_bi_g offset:0 atIndex:2]; [enc setBuffer:b_yref offset:0 atIndex:3];
                [enc setBytes:&rp1 length:sizeof(rp1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N_pad >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                ctx.encode_fused_gemv_m1(enc, b_wg, b_x, 0, b_su_g, b_sv_g, b_bi_g, b_ygot, 0,
                                         1u, K, N, N_pad, bits2, variant, true, true, true);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                double er = rel_l2((const float *)[b_yref contents], (const float *)[b_ygot contents], N);
                if (er > worst_m1) worst_m1 = er;
                if (er > 1e-4) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL fused_m1 bits2=%u var=%u err=%.3e\n", bits2, variant, er); }
            }

            /* (B2) M=11 Batched Verify be_m_exl3_fused_fwht_gemv_m8 vs Unfused bm8 */
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { M_max, K, K, 0u, 0u };
                [enc setComputePipelineState:ctx.p_rot128];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_su_g offset:0 atIndex:1];
                [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_xh offset:0 atIndex:3];
                [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, M_max, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                    M_max, K, N_pad, tk, tn, bits2 * 8u, bits2, variant, 0u, tn
                };
                [enc setComputePipelineState:ctx.get_gemv_bm8(bits2, variant)];
                [enc setBuffer:b_wg offset:0 atIndex:0]; [enc setBuffer:b_xh offset:0 atIndex:1];
                [enc setBuffer:b_yh offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tn, (M_max + 7u) >> 3u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                struct { uint32_t M, D_in, D_pad, mode, hb; } rp1 = { M_max, N, N_pad, 1u, 1u };
                [enc setComputePipelineState:ctx.p_rot128];
                [enc setBuffer:b_yh offset:0 atIndex:0]; [enc setBuffer:b_sv_g offset:0 atIndex:1];
                [enc setBuffer:b_bi_g offset:0 atIndex:2]; [enc setBuffer:b_yref offset:0 atIndex:3];
                [enc setBytes:&rp1 length:sizeof(rp1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N_pad >> 7u, M_max, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                ctx.encode_fused_gemv_m8(enc, b_wg, b_x, 0, b_su_g, b_sv_g, b_bi_g, b_ygot, 0,
                                         M_max, K, N, N_pad, bits2, variant, true, true, true);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                double er = rel_l2((const float *)[b_yref contents], (const float *)[b_ygot contents], (size_t)M_max * N);
                if (er > worst_m8) worst_m8 = er;
                if (er > 1e-4) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL fused_m8 bits2=%u var=%u err=%.3e\n", bits2, variant, er); }
            }

            /* (B3) M=1 Fused Gate + Up + SiLU/GELU (distinct su_gate/su_up + bias) */
            for (uint32_t ak = 0u; ak <= 1u; ++ak) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ctx.encode_fused_gemv_m1(enc, b_wg, b_x, 0, b_su_g, b_sv_g, b_bi_g, b_yref, 0,
                                         1u, K, N, N_pad, bits2, variant, true, true, true);
                ctx.encode_fused_gemv_m1(enc, b_wu, b_x, 0, b_su_u, b_sv_u, b_bi_u, b_yref2, 0,
                                         1u, K, N, N_pad, bits2, variant, true, true, true);
                ctx.encode_fused_fgu_gemv_m1(enc, b_wg, b_wu, b_x, 0, b_su_g, b_su_u, b_sv_g, b_sv_u,
                                             b_bi_g, b_bi_u, b_ygot, 0, 1u, K, N, N_pad,
                                             bits2, variant, ak, true, true, true);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::vector<float> ref_fgu(N);
                const float *rg = (const float *)[b_yref contents];
                const float *ru = (const float *)[b_yref2 contents];
                for (uint32_t i = 0; i < N; ++i) ref_fgu[i] = cpu_act(rg[i], ru[i], ak);
                double er = rel_l2(ref_fgu.data(), (const float *)[b_ygot contents], N);
                if (er > worst_fgu) worst_fgu = er;
                if (er > 1e-4) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL fused_fgu bits2=%u ak=%u err=%.3e\n", bits2, ak, er); }
            }

            /* (B4) M3.2 Direct-Register-Dequant be_m3_exl3_qmm_h8x8_32x64 vs FP32 bm8 (exact-half x_h) */
            {
                const uint32_t M_h8 = 37u; /* non-32 multiple tests edge store path! */
                id<MTLBuffer> b_xh_h = [dev newBufferWithLength:(size_t)M_h8 * K * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_yh_ref = [dev newBufferWithLength:(size_t)M_h8 * N_pad * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_yh_got = [dev newBufferWithLength:(size_t)M_h8 * N_pad * 4u options:MTLResourceStorageModeShared];
                float *pxh = (float *)[b_xh_h contents];
                for (size_t i = 0; i < (size_t)M_h8 * K; ++i) {
                    /* Quantize to exact 1/16 grid so half cast is lossless -> isolates kernel arithmetic! */
                    pxh[i] = std::round(rng_f32(seed) * 16.0f) * (1.0f / 16.0f);
                }
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                    M_h8, K, N_pad, tk, tn, bits2 * 8u, bits2, variant, 0u, tn
                };
                [enc setComputePipelineState:ctx.get_gemv_bm8(bits2, variant)];
                [enc setBuffer:b_wg offset:0 atIndex:0]; [enc setBuffer:b_xh_h offset:0 atIndex:1];
                [enc setBuffer:b_yh_ref offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tn, (M_h8 + 7u) >> 3u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                ctx.encode_m3_qmm_h8x8(enc, b_wg, b_xh_h, 0, b_yh_got, 0, M_h8, K, N_pad, bits2, variant);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                double er = rel_l2((const float *)[b_yh_ref contents], (const float *)[b_yh_got contents], (size_t)M_h8 * N_pad);
                if (er > worst_h8) worst_h8 = er;
                if (er > 1e-4) { all_ok = false; fprintf(stderr, "[exl3-w19-selftest] FAIL m3_h8x8 bits2=%u var=%u err=%.3e\n", bits2, variant, er); }
            }
        }
    }

    printf("EXL3_W19_PARITY status=%s rot128=%.3e fused_m1=%.3e fused_m8=%.3e fused_fgu=%.3e m3_h8x8=%.3e (rates=1,1.5,2,2.5,3,4,5,6,8bpw)\n",
           all_ok ? "PASS" : "FAIL", worst_rot, worst_m1, worst_m8, worst_fgu, worst_h8);

    if (run_bench && all_ok) {
        auto abba_gpu_ms = [&](uint32_t reps_per_cb, uint32_t rounds, auto &&fn_a, auto &&fn_b) -> std::pair<double, double> {
            auto run_one = [&](auto &&fn) -> double {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (uint32_t i = 0; i < reps_per_cb; ++i) fn(enc);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / (double)reps_per_cb;
            };
            for (uint32_t w = 0; w < 3u; ++w) { (void)run_one(fn_a); (void)run_one(fn_b); }
            std::vector<double> ta, tb;
            ta.reserve(rounds * 2u); tb.reserve(rounds * 2u);
            for (uint32_t r = 0; r < rounds; ++r) {
                ta.push_back(run_one(fn_a));
                tb.push_back(run_one(fn_b));
                tb.push_back(run_one(fn_b));
                ta.push_back(run_one(fn_a));
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tb.begin(), tb.end());
            return { ta[ta.size() / 2u], tb[tb.size() / 2u] };
        };

        /* Bench 1: M=1 4096x4096 (4.0 bpw) Fused vs Unfused (~9 MB peak) */
        double m1_4k_unfused = 0.0, m1_4k_fused = 0.0;
        @autoreleasepool {
            const uint32_t K = 4096u, N = 4096u, tk = K >> 4u, tn = N >> 4u, bits2 = 8u, var = 0u;
            id<MTLBuffer> bw  = [dev newBufferWithLength:(size_t)tn * tk * bits2 * 16u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bx  = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxh = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsu = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsv = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> byh = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> by  = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdm = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
            std::memset([bw contents], 0x5A, bw.length);
            auto res = abba_gpu_ms(16u, 5u,
                [&](id<MTLComputeCommandEncoder> enc) {
                    struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { 1u, K, K, 0u, 0u };
                    [enc setComputePipelineState:ctx.p_rot128];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bsu offset:0 atIndex:1];
                    [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:bxh offset:0 atIndex:3];
                    [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                        1u, K, N, tk, tn, bits2 * 8u, bits2, var, 0u, tn
                    };
                    [enc setComputePipelineState:ctx.get_gemv_m1(bits2, var)];
                    [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bxh offset:0 atIndex:1];
                    [enc setBuffer:byh offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(tn, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    struct { uint32_t M, D_in, D_pad, mode, hb; } rp1 = { 1u, N, N, 1u, 0u };
                    [enc setComputePipelineState:ctx.p_rot128];
                    [enc setBuffer:byh offset:0 atIndex:0]; [enc setBuffer:bsv offset:0 atIndex:1];
                    [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:by offset:0 atIndex:3];
                    [enc setBytes:&rp1 length:sizeof(rp1) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                },
                [&](id<MTLComputeCommandEncoder> enc) {
                    ctx.encode_fused_gemv_m1(enc, bw, bx, 0, bsu, bsv, bdm, by, 0, 1u, K, N, N, bits2, var, true, false, true);
                });
            m1_4k_unfused = res.first;
            m1_4k_fused = res.second;
        }

        /* Bench 2: M=1 4096x14336 (4.0 bpw) Fused vs Unfused (~29 MB peak) */
        double m1_14k_unfused = 0.0, m1_14k_fused = 0.0;
        @autoreleasepool {
            const uint32_t K = 4096u, N = 14336u, tk = K >> 4u, tn = N >> 4u, bits2 = 8u, var = 2u;
            id<MTLBuffer> bw  = [dev newBufferWithLength:(size_t)tn * tk * bits2 * 16u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bx  = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxh = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsu = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsv = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> by  = [dev newBufferWithLength:(size_t)N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdm = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
            std::memset([bw contents], 0x5A, bw.length);
            auto res = abba_gpu_ms(12u, 5u,
                [&](id<MTLComputeCommandEncoder> enc) {
                    struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { 1u, K, K, 0u, 0u };
                    [enc setComputePipelineState:ctx.p_rot128];
                    [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bsu offset:0 atIndex:1];
                    [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:bxh offset:0 atIndex:3];
                    [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    struct { uint32_t M, K, N, N_pad, tk, tn, words, bits2, var, hb; } fp = {
                        1u, K, N, N, tk, tn, bits2 * 8u, bits2, var, 0u
                    };
                    [enc setComputePipelineState:ctx.get_fused_m1(bits2, var)];
                    [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bxh offset:0 atIndex:1];
                    [enc setBuffer:bsv offset:0 atIndex:2]; [enc setBuffer:bdm offset:0 atIndex:3];
                    [enc setBuffer:by offset:0 atIndex:4]; [enc setBytes:&fp length:sizeof(fp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N >> 7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                },
                [&](id<MTLComputeCommandEncoder> enc) {
                    ctx.encode_fused_gemv_m1(enc, bw, bx, 0, bsu, bsv, bdm, by, 0, 1u, K, N, N, bits2, var, true, false, true);
                });
            m1_14k_unfused = res.first;
            m1_14k_fused = res.second;
        }

        /* Bench 3: M=512 4096x4096 M3.2 Prefill + FWHT-128 Batched BW (~40 MB peak) */
        double m3_h8_ms = 0.0, deq_only_ms = 0.0, rot_old_ms = 0.0, rot_new_ms = 0.0;
        @autoreleasepool {
            const uint32_t M = 512u, K = 4096u, N = 4096u, tk = K >> 4u, tn = N >> 4u, bits2 = 8u, var = 0u;
            id<MTLBuffer> bw   = [dev newBufferWithLength:(size_t)tn * tk * bits2 * 16u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxh  = [dev newBufferWithLength:(size_t)M * K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> byh  = [dev newBufferWithLength:(size_t)M * N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdeq = [dev newBufferWithLength:(size_t)2048u * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsu  = [dev newBufferWithLength:(size_t)K * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdm  = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
            std::memset([bw contents], 0x5A, bw.length);
            auto res_m3 = abba_gpu_ms(6u, 5u,
                [&](id<MTLComputeCommandEncoder> enc) {
                    id<MTLComputePipelineState> pd = ctx.get_deq_bf16(bits2, var);
                    for (uint32_t n0 = 0u; n0 < N; n0 += 2048u) {
                        struct { uint32_t M, K, N_pad, tk, tn, words, bits2, var, n0_t, tn_l; } ep = {
                            M, K, N, tk, tn, bits2 * 8u, bits2, var, n0 >> 4u, 2048u >> 4u
                        };
                        [enc setComputePipelineState:pd];
                        [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bdeq offset:0 atIndex:1];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(2048u >> 4u, (tk + 3u) >> 2u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                },
                [&](id<MTLComputeCommandEncoder> enc) {
                    ctx.encode_m3_qmm_h8x8(enc, bw, bxh, 0, byh, 0, M, K, N, bits2, var);
                });
            deq_only_ms = res_m3.first;
            m3_h8_ms = res_m3.second;

            auto res_rot = abba_gpu_ms(20u, 5u,
                [&](id<MTLComputeCommandEncoder> enc) {
                    struct { uint32_t M, D_in, D_pad, mode, hb; } rp0 = { M, K, K, 0u, 0u };
                    [enc setComputePipelineState:ctx.p_rot128];
                    [enc setBuffer:bxh offset:0 atIndex:0]; [enc setBuffer:bsu offset:0 atIndex:1];
                    [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:byh offset:0 atIndex:3];
                    [enc setBytes:&rp0 length:sizeof(rp0) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(K >> 7u, M, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                },
                [&](id<MTLComputeCommandEncoder> enc) {
                    ctx.encode_fwht128_batched(enc, bxh, 0, bsu, bdm, byh, 0, M, K, K, 0u, false, 1.0f);
                });
            rot_old_ms = res_rot.first;
            rot_new_ms = res_rot.second;
        }
        const double rot_gbps = (2.0 * 512.0 * 4096.0 * 4.0) / (rot_new_ms * 1e6);
        printf("EXL3_W19_BENCH m1_4k=%.4fms->%.4fms(%.2fx) m1_14k=%.4fms->%.4fms(%.2fx) m3_512x4k_h8x8=%.4fms(deq_alone=%.4fms) fwht128_batched=%.4fms->%.4fms(%.1fGB/s)\n",
               m1_4k_unfused, m1_4k_fused, m1_4k_unfused / std::max(m1_4k_fused, 1e-6),
               m1_14k_unfused, m1_14k_fused, m1_14k_unfused / std::max(m1_14k_fused, 1e-6),
               m3_h8_ms, deq_only_ms, rot_old_ms, rot_new_ms, rot_gbps);
    }

    return all_ok ? 0 : 1;
}

#pragma once
/* ============================================================================
 * BloodEngine Roofline GGUF (All 31+ Codecs + MoE) & NVFP4/MXFP4/FP8 Metal Kernels
 *   - 0 B private_alloca_bytes via function-constant specialized 1-pass row-INT8
 *     dequantizers feeding M5 NAX 119 TOPS 64x128_sg4 Full-K prefill!
 *   - Vectorized uint4/uint2 M=1 GEMVs + BM=8 verify GEMMs for Q4_K, Q6_K, Q8_0,
 *     Q4_0, IQ4_NL, IQ2_XXS (block-level!), NVFP4, MXFP4, MXFP8, Block-FP8
 *   - Contiguous 3D Sparse MoE kernels for NVFP4/MXFP4, FP8, and GGUF (Q4_K/Q6_K/IQ4_NL/Q8_0/Q4_0/EXT)
 *   - Supports SwiGLU, GeGLU, ACT_PRESILU_CLAMP10 (DS4.1/Hy4.1), ACT_POSTSILU_CLAMP10 (Ling-3.3)
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include "../include/be_metal_aot.h"
#include "../common/be_gguf_iq_grids.h"

static const char *kMetalGgufFp4MSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint FC_DEQ_KIND [[function_constant(0)]];

struct GfIqGrids {
    ulong iq2xxs[256];
    ulong iq2xs[512];
    ulong iq2s[1024];
    ulong iq1s[2048];
    uint  iq3xxs[256];
    uint  iq3s[512];
};

inline uint gf_ksigns(uint v7) { return v7 | ((uint(popcount(v7)) & 1u) << 7u); }

/* Branchless register-only FP4 E2M1 -> half2/half4/float4 subnormal bit-shift unpack (0 LUT, 0 branches!) */
inline half2 gf_e2m1x2_to_half2(uint8_t byte_val) {
    ushort b  = ushort(byte_val);
    ushort lo = ((b & 0x0008u) << 12u) | ((b & 0x0007u) << 9u);
    ushort hi = ((b & 0x0080u) << 8u)  | ((b & 0x0070u) << 5u);
    return as_type<half2>(ushort2(lo, hi)) * half2(16384.0h);
}
inline half4 gf_e2m1x4_to_half4(uint u16) {
    ushort b0 = ushort(u16 & 0xFFu);
    ushort b1 = ushort((u16 >> 8u) & 0xFFu);
    ushort h0 = ((b0 & 0x0008u) << 12u) | ((b0 & 0x0007u) << 9u);
    ushort h1 = ((b0 & 0x0080u) << 8u)  | ((b0 & 0x0070u) << 5u);
    ushort h2 = ((b1 & 0x0008u) << 12u) | ((b1 & 0x0007u) << 9u);
    ushort h3 = ((b1 & 0x0080u) << 8u)  | ((b1 & 0x0070u) << 5u);
    return as_type<half4>(ushort4(h0, h1, h2, h3)) * half4(16384.0h);
}
inline float4 gf_e2m1x4_to_f4(uint u16) { return float4(gf_e2m1x4_to_half4(u16)); }
inline half4 gf_e2m1_nib4_to_half4(uint nib4_u32) {
    ushort4 b = ushort4(ushort(nib4_u32 & 0xFu), ushort((nib4_u32 >> 8u) & 0xFu),
                        ushort((nib4_u32 >> 16u) & 0xFu), ushort((nib4_u32 >> 24u) & 0xFu));
    ushort4 h = ((b & 0x0008u) << 12u) | ((b & 0x0007u) << 9u);
    return as_type<half4>(h) * half4(16384.0h);
}
inline float4 gf_e2m1_lo4_to_f4(uint q4) { return float4(gf_e2m1_nib4_to_half4(q4)); }
inline float4 gf_e2m1_hi4_to_f4(uint q4) { return float4(gf_e2m1_nib4_to_half4(q4 >> 4u)); }
constant int8_t kGfIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float gf_fp16(uint16_t u) { return float(as_type<half>(u)); }
inline float gf_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline float gf_fp8_e4m3(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    float norm = as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
    float sub  = as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f));
    float v = (e == 0u) ? sub : norm;
    return ((uint(b) & 0x7Fu) == 0x7Fu) ? 0.0f : v;
}
inline float gf_fp8_e5m2(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 2u) & 0x1Fu;
    uint m = uint(b) & 0x03u;
    float norm = as_type<float>(s | ((e + 112u) << 23u) | (m << 21u));
    float sub  = as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 65536.0f));
    float v = (e == 0u) ? sub : norm;
    return ((uint(b) & 0x7Cu) == 0x7Cu) ? 0.0f : v;
}
inline half4 gf_fp8_e4m3x4_to_h4(uint word) {
    ushort4 u = ushort4(as_type<uchar4>(word));
    ushort4 h = ((u & 0x80u) << 8u) | ((u & 0x7Fu) << 7u);
    return as_type<half4>(select(h, ushort4(0u), (u & 0x7Fu) == 0x7Fu)) * half4(256.0h);
}
inline float4 gf_fp8_e4m3x4_to_f4(uint word) {
    return float4(gf_fp8_e4m3x4_to_h4(word));
}
inline float4 gf_fp8_e5m2x4_to_f4(uint word) {
    uint4 b = uint4(as_type<uchar4>(word));
    uint4 s = (b & 0x80u) << 24u;
    uint4 e = (b >> 2u) & 0x1Fu;
    uint4 m = b & 0x03u;
    float4 norm = as_type<float4>(s | ((e + 112u) << 23u) | (m << 21u));
    float4 sub  = as_type<float4>(s | 0x3F800000u) * (float4(m) * (1.0f / 65536.0f));
    float4 v = select(norm, sub, e == 0u);
    return select(v, float4(0.0f), (b & 0x7Cu) == 0x7Cu);
}
inline float gf_fp8_dec(uint8_t b, bool is_e5m2) { return is_e5m2 ? gf_fp8_e5m2(b) : gf_fp8_e4m3(b); }
inline float4 gf_fp8_dec4(uint word, bool is_e5m2) { return is_e5m2 ? gf_fp8_e5m2x4_to_f4(word) : gf_fp8_e4m3x4_to_f4(word); }
inline float gf_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}
inline float gf_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float gf_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float inner = clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
        return 0.5f * g * (1.0f + metal::precise::tanh(inner)) * u;
    }
    if (ak == 2u) { /* ACT_PRESILU_CLAMP10 (DS4.1 / Hy4.1) */
        float gc = min(g, 10.0f);
        return (gc * gf_sigmoid(gc)) * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 3u) { /* ACT_POSTSILU_CLAMP10 (Ling-3.3 L64..71) */
        float sg = min(g * gf_sigmoid(g), 10.0f);
        return sg * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 4u) { /* ACT_PRESILU_CLAMP20 (Ripple-65B ricursive) */
        float gc = min(g, 20.0f);
        return (gc * gf_sigmoid(gc)) * clamp(u, -20.0f, 20.0f);
    }
    if (ak == 5u) { /* gpt-oss: clamped at 7, sigmoid(1.702 g), up + 1. Same numbers as be_act_mul in metal_engine.mm */
        float gc = min(g, 7.0f);
        return (gc * gf_sigmoid(1.702f * gc)) * (clamp(u, -7.0f, 7.0f) + 1.0f);
    }
    if (ak == 6u) { /* Gated ReLU^2 */
        float r = max(g, 0.0f);
        return (r * r) * u;
    }
    if (ak == 7u) return min(g * gf_sigmoid(g), 4.0f) * clamp(u, -4.0f, 4.0f);
    return (g * gf_sigmoid(g)) * u;
}
inline uint gf_rd_u16(device const uint8_t *p, uint o) {
    return uint(as_type<ushort>(*(device const packed_uchar2 *)(p + o)));
}
inline uint gf_rd_u32(device const uint8_t *p, uint o) {
    return as_type<uint>(*(device const packed_uchar4 *)(p + o));
}
inline uint gf_rd_u32_p(device const uint8_t *p, uint o) {
    return as_type<uint>(*(device const packed_uchar4 *)(p + o));
}

struct GfLmHeadArgmaxP {
    uint V; uint K; uint bits; uint gs; uint wpr; uint gsh; uint has_bias; uint n_splits;
    float out_mult; float softcap;
};

inline float gf_lm_post(float v, device const float *bias, uint row, constant GfLmHeadArgmaxP &p) {
    if (p.has_bias != 0u) v += bias[row];
    v *= p.out_mult;
    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(clamp(v / p.softcap, -15.0f, 15.0f));
    return v;
}

__attribute__((always_inline)) inline void gf_q4k_sc_pair_u32(
    device const uint8_t *bp, uint grp,
    thread uint &s_lo, thread uint &m_lo, thread uint &s_hi, thread uint &m_hi)
{
    uint4 hdr = *(device const uint4 *)bp;
    uint sh = (grp & 1u) << 4u;
    uint u0 = hdr.y >> sh, u1 = hdr.z >> sh, u2 = hdr.w >> sh;
    bool hi = (grp >= 2u);
    s_lo = hi ? ((u2 & 15u)          | ((u0 >> 2u) & 48u))  : (u0 & 63u);
    s_hi = hi ? (((u2 >> 8u) & 15u)  | ((u0 >> 10u) & 48u)) : ((u0 >> 8u) & 63u);
    m_lo = hi ? (((u2 >> 4u) & 15u)  | ((u1 >> 2u) & 48u))  : (u1 & 63u);
    m_hi = hi ? (((u2 >> 12u) & 15u) | ((u1 >> 10u) & 48u)) : ((u1 >> 8u) & 63u);
}

__attribute__((always_inline)) inline float gf_q4k_blk_mac(
    device const uint8_t *bp, uint grp, uint in_g,
    float4 xlo, float4 xhi, float sx_lo, float sx_hi, float acc)
{
    uint4 hdr = *(device const uint4 *)bp;
    half2 d_dm = as_type<half2>(hdr.x);
    float d = float(d_dm.x), dm = float(d_dm.y);
    uint sh = (grp & 1u) << 4u;
    uint u0 = hdr.y >> sh, u1 = hdr.z >> sh, u2 = hdr.w >> sh;
    bool hi = (grp >= 2u);
    uint s_lo = hi ? ((u2 & 15u)          | ((u0 >> 2u) & 48u))  : (u0 & 63u);
    uint s_hi = hi ? (((u2 >> 8u) & 15u)  | ((u0 >> 10u) & 48u)) : ((u0 >> 8u) & 63u);
    uint m_lo = hi ? (((u2 >> 4u) & 15u)  | ((u1 >> 2u) & 48u))  : (u1 & 63u);
    uint m_hi = hi ? (((u2 >> 12u) & 15u) | ((u1 >> 10u) & 48u)) : ((u1 >> 8u) & 63u);
    uint q4 = *(device const uint *)(bp + 16u + grp * 32u + in_g);
    float4 vlo = float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
    float4 vhi = float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
    return fma(d * float(s_lo), dot(vlo, xlo), fma(-dm * float(m_lo), sx_lo,
           fma(d * float(s_hi), dot(vhi, xhi), fma(-dm * float(m_hi), sx_hi, acc))));
}

__attribute__((always_inline)) inline float gf_q4k_blk_mac16(
    device const uint8_t *bp, uint grp, uint in_g, uint sh, bool hi,
    float4 xlo0, float4 xlo1, float4 xhi0, float4 xhi1, float sxl, float sxh, float acc)
{
    uint4 hdr = *(device const uint4 *)bp;
    half2 d_dm = as_type<half2>(hdr.x);
    float d = float(d_dm.x), dm = float(d_dm.y);
    uint u0 = hdr.y >> sh, u1 = hdr.z >> sh, u2 = hdr.w >> sh;
    uint s_lo = hi ? ((u2 & 15u)          | ((u0 >> 2u) & 48u))  : (u0 & 63u);
    uint s_hi = hi ? (((u2 >> 8u) & 15u)  | ((u0 >> 10u) & 48u)) : ((u0 >> 8u) & 63u);
    uint m_lo = hi ? (((u2 >> 4u) & 15u)  | ((u1 >> 2u) & 48u))  : (u1 & 63u);
    uint m_hi = hi ? (((u2 >> 12u) & 15u) | ((u1 >> 10u) & 48u)) : ((u1 >> 8u) & 63u);
    uint2 q8 = *(device const uint2 *)(bp + 16u + grp * 32u + in_g);
    float dl = fma(float(q8.x & 15u), xlo0.x, fma(float((q8.x >> 8u) & 15u), xlo0.y,
               fma(float((q8.x >> 16u) & 15u), xlo0.z, fma(float((q8.x >> 24u) & 15u), xlo0.w,
               fma(float(q8.y & 15u), xlo1.x, fma(float((q8.y >> 8u) & 15u), xlo1.y,
               fma(float((q8.y >> 16u) & 15u), xlo1.z, float((q8.y >> 24u) & 15u) * xlo1.w)))))));
    float dh = fma(float((q8.x >> 4u) & 15u), xhi0.x, fma(float((q8.x >> 12u) & 15u), xhi0.y,
               fma(float((q8.x >> 20u) & 15u), xhi0.z, fma(float((q8.x >> 28u) & 15u), xhi0.w,
               fma(float((q8.y >> 4u) & 15u), xhi1.x, fma(float((q8.y >> 12u) & 15u), xhi1.y,
               fma(float((q8.y >> 20u) & 15u), xhi1.z, float((q8.y >> 28u) & 15u) * xhi1.w)))))));
    return fma(d, fma(float(s_lo), dl, float(s_hi) * dh),
           fma(-dm, fma(float(m_lo), sxl, float(m_hi) * sxh), acc));
}

__attribute__((always_inline)) inline float gf_q6k_vec_blk_mac(
    device const uint8_t *bp, uint ql_off, uint qh_off, uint qhs_lo, uint qhs_hi,
    uint sc_lo_i, uint sc_hi_i, float4 xv_lo, float4 xv_hi, float acc)
{
    float d = float(as_type<half>(*(device const packed_uchar2 *)(bp + 208u)));
    device const int8_t *sc = (device const int8_t *)(bp + 192u);
    uint ql4 = gf_rd_u32_p(bp, ql_off);
    uint qh4 = gf_rd_u32_p(bp, qh_off);
    float4 w_lo = float4(
        float(int(((ql4 >>  0u) & 15u) | ((((qh4 >>  0u) >> qhs_lo) & 3u) << 4u)) - 32),
        float(int(((ql4 >>  8u) & 15u) | ((((qh4 >>  8u) >> qhs_lo) & 3u) << 4u)) - 32),
        float(int(((ql4 >> 16u) & 15u) | ((((qh4 >> 16u) >> qhs_lo) & 3u) << 4u)) - 32),
        float(int(((ql4 >> 24u) & 15u) | ((((qh4 >> 24u) >> qhs_lo) & 3u) << 4u)) - 32));
    float4 w_hi = float4(
        float(int(((ql4 >>  4u) & 15u) | ((((qh4 >>  0u) >> qhs_hi) & 3u) << 4u)) - 32),
        float(int(((ql4 >> 12u) & 15u) | ((((qh4 >>  8u) >> qhs_hi) & 3u) << 4u)) - 32),
        float(int(((ql4 >> 20u) & 15u) | ((((qh4 >> 16u) >> qhs_hi) & 3u) << 4u)) - 32),
        float(int(((ql4 >> 28u) & 15u) | ((((qh4 >> 24u) >> qhs_hi) & 3u) << 4u)) - 32));
    return fma(d, fma(float(sc[sc_lo_i]), dot(w_lo, xv_lo), float(sc[sc_hi_i]) * dot(w_hi, xv_hi)), acc);
}

__attribute__((always_inline)) inline float gf_q5k_blk_mac(
    device const uint8_t *bp, uint grp, uint in_g, uint sh_lo, uint sh_hi,
    float4 xlo, float4 xhi, float sxl, float sxh, float acc)
{
    half2 d_dm = *(device const half2 *)bp;
    float d = float(d_dm.x), dm = float(d_dm.y);
    uint sl, ml, sh, mh;
    gf_q4k_sc_pair_u32(bp, grp, sl, ml, sh, mh);
    uint q4 = *(device const uint *)(bp + 48u + grp * 32u + in_g);
    uint h4 = *(device const uint *)(bp + 16u + in_g);
    float4 vlo = float4(
        float((q4 & 15u)          | ((((h4 >>  0u) >> sh_lo) & 1u) << 4u)),
        float(((q4 >>  8u) & 15u) | ((((h4 >>  8u) >> sh_lo) & 1u) << 4u)),
        float(((q4 >> 16u) & 15u) | ((((h4 >> 16u) >> sh_lo) & 1u) << 4u)),
        float(((q4 >> 24u) & 15u) | ((((h4 >> 24u) >> sh_lo) & 1u) << 4u)));
    float4 vhi = float4(
        float(((q4 >>  4u) & 15u) | ((((h4 >>  0u) >> sh_hi) & 1u) << 4u)),
        float(((q4 >> 12u) & 15u) | ((((h4 >>  8u) >> sh_hi) & 1u) << 4u)),
        float(((q4 >> 20u) & 15u) | ((((h4 >> 16u) >> sh_hi) & 1u) << 4u)),
        float(((q4 >> 28u) & 15u) | ((((h4 >> 24u) >> sh_hi) & 1u) << 4u)));
    return fma(d * float(sl), dot(vlo, xlo), fma(-dm * float(ml), sxl,
           fma(d * float(sh), dot(vhi, xhi), fma(-dm * float(mh), sxh, acc))));
}

__attribute__((always_inline)) inline float gf_iq4xs_blk_mac(
    device const uint8_t *bp, uint sc_byte, uint sc_sh, uint h_sh, uint q_off,
    float4 xlo, float4 xhi, float acc)
{
    uint dh = *(device const uint *)bp;
    float d = float(as_type<half>(ushort(dh & 0xFFFFu)));
    uint h = dh >> 16u;
    uint sc = ((bp[sc_byte] >> sc_sh) & 15u) | (((h >> h_sh) & 3u) << 4u);
    uint q4 = *(device const uint *)(bp + q_off);
    float4 vlo = float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]),
                        float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u]));
    float4 vhi = float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]),
                        float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u]));
    return fma(d * float(int(sc) - 32), dot(vlo, xlo) + dot(vhi, xhi), acc);
}

inline void gf_q4k_sc(device const uint8_t *sc, uint idx, thread uint &s_out, thread uint &m_out) {
    if (idx < 4u) {
        s_out = sc[idx] & 63u;
        m_out = sc[idx + 4u] & 63u;
    } else {
        s_out = (sc[idx + 4u] & 15u) | ((sc[idx - 4u] >> 6u) << 4u);
        m_out = (sc[idx + 4u] >> 4u) | ((sc[idx] >> 6u) << 4u);
    }
}
inline int gf_q3k_sc(device const uint8_t *sc12, uint is) {
    uint low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
    uint hi2  = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
    return int(low4 | (hi2 << 4u)) - 32;
}

/* ============================================================================
 * PART 1: 1-Pass Zero-Alloca Row-INT8 Dequantizers -> 119 TOPS M5 NAX 64x128_sg4
 * ============================================================================ */
struct DeqUnivRowP { uint n0; uint nc; uint N; uint K; uint bits; uint gs; uint wpr; float gm; };

/* 1a. NVFP4 (bits=1, gs=16, F8_E4M3) & MXFP4 (bits=0, gs=32, UE8M0) -> Row-INT8 (uint4 16B loads!) */
kernel void be_m5_deq_fp4_row_i8(
    device const uint *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device int8_t *w_i8 [[buffer(2)]],
    device float *w_sc [[buffer(3)]],
    constant DeqUnivRowP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint lr = tgid * 4u + sg;
    if (lr >= p.nc) return;
    uint gn = p.n0 + lr;
    bool is_nv = (p.bits != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    device const uint8_t *sr = s + ulong(gn) * gpr;
    float am = 0.0f;
    for (uint g = lane; g < gpr; g += 32u) {
        uint8_t sb = sr[g];
        float sc = is_nv ? fabs(gf_fp8_e4m3(sb)) : gf_ue8m0(sb);
        am = max(am, sc);
    }
    float am_sc = simd_max(am);
    float g_abs = fabs(p.gm);
    float g_sgn = (p.gm < 0.0f) ? -1.0f : 1.0f;
    float sc_base = am_sc * (6.0f / 127.0f);
    float sc_r = (am_sc > 0.0f && g_abs > 0.0f)
        ? ((g_abs > 1.0f && sc_base > 3.4028234e38f / g_abs) ? 3.4028234e38f : (sc_base * g_abs))
        : 0.0f;
    float q_mul = (am_sc > 0.0f && g_abs > 0.0f) ? ((127.0f / 6.0f) * g_sgn) : 0.0f;
    if (lane == 0u) w_sc[lr] = sc_r;

    device const uint4 *w16 = (device const uint4 *)(w + ulong(gn) * (p.K >> 3u));
    device char4 *d4 = (device char4 *)(w_i8 + ulong(lr) * p.K);
    uint n32 = p.K >> 5u;
    for (uint i = lane; i < n32; i += 32u) {
        uint4 q = w16[i];
        float sc0, sc1;
        if (is_nv) {
            sc0 = (am_sc > 0.0f) ? ((gf_fp8_e4m3(sr[i * 2u])      / am_sc) * q_mul) : 0.0f;
            sc1 = (am_sc > 0.0f) ? ((gf_fp8_e4m3(sr[i * 2u + 1u]) / am_sc) * q_mul) : 0.0f;
        } else {
            sc0 = (am_sc > 0.0f) ? ((gf_ue8m0(sr[i]) / am_sc) * q_mul) : 0.0f;
            sc1 = sc0;
        }
        #define GF_FP4_ST8(U, SC, DST) do { \
            float4 v0 = rint(gf_e2m1x4_to_f4(U) * (SC)); \
            float4 v1 = rint(gf_e2m1x4_to_f4((U) >> 16u) * (SC)); \
            d4[(DST)]      = char4(int8_t(clamp(int(v0.x), -127, 127)), int8_t(clamp(int(v0.y), -127, 127)), int8_t(clamp(int(v0.z), -127, 127)), int8_t(clamp(int(v0.w), -127, 127))); \
            d4[(DST) + 1u] = char4(int8_t(clamp(int(v1.x), -127, 127)), int8_t(clamp(int(v1.y), -127, 127)), int8_t(clamp(int(v1.z), -127, 127)), int8_t(clamp(int(v1.w), -127, 127))); \
        } while (0)
        GF_FP4_ST8(q.x, sc0, i * 8u + 0u);
        GF_FP4_ST8(q.y, sc0, i * 8u + 2u);
        GF_FP4_ST8(q.z, sc1, i * 8u + 4u);
        GF_FP4_ST8(q.w, sc1, i * 8u + 6u);
        #undef GF_FP4_ST8
    }
}

/* 1b. Block-FP8 (kind=11) & MXFP8 (kind=22) -> Row-INT8 (uint4 16B loads!) */
kernel void be_m5_deq_fp8_row_i8(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device int8_t *w_i8 [[buffer(2)]],
    device float *w_sc [[buffer(3)]],
    constant DeqUnivRowP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint lr = tgid * 4u + sg;
    if (lr >= p.nc) return;
    uint gn = p.n0 + lr;
    bool is_mx = (p.wpr == 22u);
    bool is_e5m2 = (!is_mx) && ((p.bits & 0x80000000u) != 0u);
    uint bn_raw = p.bits & 0x7FFFFFFFu;
    uint bk = is_mx ? 32u : ((p.gs > 0u) ? p.gs : p.K);
    uint bn = is_mx ? 1u  : ((bn_raw > 0u) ? bn_raw : 1u);
    bool bk_p2 = ((bk & (bk - 1u)) == 0u);
    uint bk_sh = bk_p2 ? ctz(bk) : 0u;
    uint gpr = (p.K + bk - 1u) / bk;
    device const uint4 *w16 = (device const uint4 *)(w + ulong(gn) * p.K);
    uint n16 = p.K >> 4u;
    float am = 0.0f;
    if (is_e5m2) {
        device const float *sr = ((device const float *)s) + ulong(gn / bn) * gpr;
        for (uint i = lane; i < n16; i += 32u) {
            uint g = bk_p2 ? ((i << 4u) >> bk_sh) : ((i << 4u) / bk);
            float sc = fabs(sr[g]);
            uint4 q = w16[i];
            float4 a0 = fabs(gf_fp8_e5m2x4_to_f4(q.x));
            float4 a1 = fabs(gf_fp8_e5m2x4_to_f4(q.y));
            float4 a2 = fabs(gf_fp8_e5m2x4_to_f4(q.z));
            float4 a3 = fabs(gf_fp8_e5m2x4_to_f4(q.w));
            float4 mx = max(max(a0, a1), max(a2, a3));
            am = max(am, max(max(mx.x, mx.y), max(mx.z, mx.w)) * sc);
        }
        am = simd_max(am);
    } else if (is_mx) {
        device const uint8_t *sr = s + ulong(gn) * gpr;
        for (uint g = lane; g < gpr; g += 32u) am = max(am, gf_ue8m0(sr[g]));
        am = simd_max(am);
    } else {
        device const float *sr = ((device const float *)s) + ulong(gn / bn) * gpr;
        for (uint g = lane; g < gpr; g += 32u) am = max(am, fabs(sr[g]));
        am = simd_max(am);
    }
    float sc_r = 0.0f;
    if (am > 0.0f) {
        if (is_e5m2) {
            sc_r = am * (1.0f / 127.0f);
        } else {
            constexpr float kFp8ScLim = 3.4028234e38f * (127.0f / 448.0f);
            sc_r = (am > kFp8ScLim) ? 3.4028234e38f : (am * (448.0f / 127.0f));
        }
    }
    float q_mul = (am > 0.0f) ? (is_e5m2 ? 127.0f : (127.0f / 448.0f)) : 0.0f;
    if (lane == 0u) w_sc[lr] = sc_r;

    device char4 *d4 = (device char4 *)(w_i8 + ulong(lr) * p.K);
    device const float *sr_f = ((device const float *)s) + ulong(gn / bn) * gpr;
    device const uint8_t *sr_m = s + ulong(gn) * gpr;
    for (uint i = lane; i < n16; i += 32u) {
        uint g = bk_p2 ? ((i << 4u) >> bk_sh) : ((i << 4u) / bk);
        float raw_sc = is_mx ? gf_ue8m0(sr_m[g]) : sr_f[g];
        float sc = (am > 0.0f) ? ((raw_sc / am) * q_mul) : 0.0f;
        uint4 q = w16[i];
        #define GF_FP8_ST4(U, DST) do { \
            float4 v = rint(gf_fp8_dec4((U), is_e5m2) * sc); \
            d4[(DST)] = char4(int8_t(clamp(int(v.x), -127, 127)), int8_t(clamp(int(v.y), -127, 127)), int8_t(clamp(int(v.z), -127, 127)), int8_t(clamp(int(v.w), -127, 127))); \
        } while (0)
        GF_FP8_ST4(q.x, i * 4u + 0u);
        GF_FP8_ST4(q.y, i * 4u + 1u);
        GF_FP8_ST4(q.z, i * 4u + 2u);
        GF_FP8_ST4(q.w, i * 4u + 3u);
        #undef GF_FP8_ST4
    }
}

/* 1c. Specialized Zero-Alloca GGUF -> Row-INT8 Dequantizer (FC_DEQ_KIND in {5,7,8,9,10,12,15,16,19})
 *   - Pass 1 scans block headers ONLY (12-16 B/256w) -> 1-pass weight streaming!
 *   - Zero private_alloca_bytes (0 B!), coalesced writes -> feeds 119 TOPS 64x128_sg4 NAX! */
kernel void be_m5_deq_gguf_row_i8(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device int8_t *w_i8 [[buffer(2)]],
    device float *w_sc [[buffer(3)]],
    constant DeqUnivRowP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint lr = tgid * 4u + sg;
    if (lr >= p.nc) return;
    uint gn = p.n0 + lr;
    device int8_t *dst = w_i8 + ulong(lr) * p.K;
    device char4 *d4 = (device char4 *)dst;

    if (FC_DEQ_KIND == 8u) {
        /* GGUF Q4_K (144 B / 256 weights) */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 144u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 144u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))));
            float dm = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 2u))));
            device const uint8_t *sc = bp + 4u;
            for (uint i = 0u; i < 8u; ++i) {
                uint s0, m0; gf_q4k_sc(sc, i, s0, m0);
                am = max(am, max(dm * float(m0), fabs(d * float(s0) * 15.0f - dm * float(m0))));
            }
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 144u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))) * inv;
            device const uint8_t *sc = bp + 4u;
            device const uint8_t *qs = bp + 16u;
            #pragma clang loop unroll(full)
            for (uint grp = 0u; grp < 4u; ++grp) {
                uint s0, m0, s1, m1;
                gf_q4k_sc(sc, grp * 2u, s0, m0);
                gf_q4k_sc(sc, grp * 2u + 1u, s1, m1);
                uint8_t qb = qs[grp * 32u + lane];
                float v0 = fma(d * float(s0), float(qb & 15u), -dm * float(m0));
                float v1 = fma(d * float(s1), float(qb >> 4u),  -dm * float(m1));
                dst[b * 256u + grp * 64u + lane]       = int8_t(clamp(int(rint(v0)), -127, 127));
                dst[b * 256u + grp * 64u + 32u + lane] = int8_t(clamp(int(rint(v1)), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 10u) {
        /* GGUF Q6_K (210 B / 256 weights) */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 210u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 210u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 208u))));
            device const int8_t *sc = (device const int8_t *)(bp + 192u);
            float msc = 0.0f;
            for (uint i = 0u; i < 16u; ++i) msc = max(msc, fabs(float(sc[i])));
            am = max(am, d * msc * 32.0f);
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 210u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u))) * inv;
            device const uint8_t *ql = bp;
            device const uint8_t *qh = bp + 128u;
            device const int8_t *sc = (device const int8_t *)(bp + 192u);
            uint is_off = lane >> 4u;
            for (uint h = 0u; h < 2u; ++h) {
                uint8_t ql0 = ql[h * 64u + lane], ql1 = ql[h * 64u + 32u + lane], qhb = qh[h * 32u + lane];
                int q0 = int((ql0 & 15u) | (((qhb >> 0u) & 3u) << 4u)) - 32;
                int q1 = int((ql1 & 15u) | (((qhb >> 2u) & 3u) << 4u)) - 32;
                int q2 = int((ql0 >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32;
                int q3 = int((ql1 >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32;
                uint sb = h * 8u + is_off;
                uint base = b * 256u + h * 128u + lane;
                dst[base + 0u]  = int8_t(clamp(int(rint(d * float(sc[sb + 0u]) * float(q0))), -127, 127));
                dst[base + 32u] = int8_t(clamp(int(rint(d * float(sc[sb + 2u]) * float(q1))), -127, 127));
                dst[base + 64u] = int8_t(clamp(int(rint(d * float(sc[sb + 4u]) * float(q2))), -127, 127));
                dst[base + 96u] = int8_t(clamp(int(rint(d * float(sc[sb + 6u]) * float(q3))), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 12u || FC_DEQ_KIND == 5u) {
        /* GGUF IQ4_NL (18 B/32) & Q4_0 (18 B/32) */
        uint bpr = p.K >> 5u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 18u;
        float mult = (FC_DEQ_KIND == 12u) ? 127.0f : 8.0f;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) am = max(am, fabs(gf_fp16(uint16_t(gf_rd_u16(row_b + ulong(b) * 18u, 0u)))));
        am = simd_max(am) * mult;
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 18u;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            device const uint8_t *qs = bp + 2u;
            uint base = b * 32u;
            for (uint j = 0u; j < 16u; ++j) {
                uint8_t qb = qs[j];
                float v0 = (FC_DEQ_KIND == 12u) ? float(kGfIq4Nl[qb & 15u]) : (float(int(qb & 15u) - 8));
                float v1 = (FC_DEQ_KIND == 12u) ? float(kGfIq4Nl[qb >> 4u])  : (float(int(qb >> 4u) - 8));
                dst[base + j]       = int8_t(clamp(int(rint(v0 * sc)), -127, 127));
                dst[base + 16u + j] = int8_t(clamp(int(rint(v1 * sc)), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 7u) {
        /* GGUF Q8_0 (34 B / 32 weights) */
        uint bpr = p.K >> 5u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 34u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) am = max(am, fabs(gf_fp16(uint16_t(gf_rd_u16(row_b + ulong(b) * 34u, 0u)))));
        am = simd_max(am) * 127.0f;
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 34u;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            device const int8_t *qs = (device const int8_t *)(bp + 2u);
            uint base = b * 32u;
            for (uint j = 0u; j < 32u; ++j) dst[base + j] = int8_t(clamp(int(rint(float(qs[j]) * sc)), -127, 127));
        }
    } else if (FC_DEQ_KIND == 9u) {
        /* GGUF Q5_K (176 B / 256 weights) */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 176u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 176u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))));
            float dm = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 2u))));
            device const uint8_t *sc = bp + 4u;
            for (uint i = 0u; i < 8u; ++i) {
                uint s0, m0; gf_q4k_sc(sc, i, s0, m0);
                am = max(am, max(dm * float(m0), fabs(d * float(s0) * 31.0f - dm * float(m0))));
            }
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 176u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))) * inv;
            device const uint8_t *sc = bp + 4u;
            uint8_t qhb = bp[16u + lane];
            device const uint8_t *qs = bp + 48u;
            #pragma clang loop unroll(full)
            for (uint grp = 0u; grp < 4u; ++grp) {
                uint s0, m0, s1, m1;
                gf_q4k_sc(sc, grp * 2u, s0, m0);
                gf_q4k_sc(sc, grp * 2u + 1u, s1, m1);
                uint8_t qb = qs[grp * 32u + lane];
                uint q0 = (qb & 15u) | (((qhb >> (grp * 2u)) & 1u) << 4u);
                uint q1 = (qb >> 4u) | (((qhb >> (grp * 2u + 1u)) & 1u) << 4u);
                dst[b * 256u + grp * 64u + lane]       = int8_t(clamp(int(rint(fma(d * float(s0), float(q0), -dm * float(m0)))), -127, 127));
                dst[b * 256u + grp * 64u + 32u + lane] = int8_t(clamp(int(rint(fma(d * float(s1), float(q1), -dm * float(m1)))), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 15u) {
        /* GGUF Q2_K (84 B / 256 weights) */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 84u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 84u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 80u)));
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 82u)));
            for (uint i = 0u; i < 16u; ++i) {
                uint8_t scb = bp[i];
                float m0 = fabs(-dm * float(scb >> 4u));
                float m3 = fabs(fma(d * float(scb & 15u), 3.0f, -dm * float(scb >> 4u)));
                am = max(am, max(m0, m3));
            }
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 84u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 80u))) * inv;
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 82u))) * inv;
            for (uint g = 0u; g < 2u; ++g) {
                uint8_t qb = bp[16u + g * 32u + lane];
                for (uint s = 0u; s < 4u; ++s) {
                    uint8_t scb = bp[g * 8u + s * 2u + (lane >> 4u)];
                    uint q = (qb >> (2u * s)) & 3u;
                    float v = fma(d * float(scb & 15u), float(q), -dm * float(scb >> 4u));
                    dst[b * 256u + g * 128u + s * 32u + lane] = int8_t(clamp(int(rint(v)), -127, 127));
                }
            }
        }
    } else if (FC_DEQ_KIND == 16u) {
        /* GGUF Q3_K (110 B / 256 weights) */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 110u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 110u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 108u))));
            device const uint8_t *sc12 = bp + 96u;
            float msc = 0.0f;
            for (uint is = 0u; is < 16u; ++is) {
                uint low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
                uint hi2 = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                msc = max(msc, fabs(float(int(low4 | (hi2 << 4u)) - 32)));
            }
            am = max(am, d * msc * 4.0f);
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 110u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 108u))) * inv;
            device const uint8_t *sc12 = bp + 96u;
            uint8_t hb = bp[lane];
            for (uint g = 0u; g < 2u; ++g) {
                uint8_t qb = bp[32u + g * 32u + lane];
                for (uint s = 0u; s < 4u; ++s) {
                    uint is = g * 8u + s * 2u + (lane >> 4u);
                    uint low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
                    uint hi2 = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                    int sc = int(low4 | (hi2 << 4u)) - 32;
                    int q = int(((qb >> (2u * s)) & 3u) | (((hb >> (4u * g + s)) & 1u) << 2u)) - 4;
                    dst[b * 256u + g * 128u + s * 32u + lane] = int8_t(clamp(int(rint(d * float(sc * q))), -127, 127));
                }
            }
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 16u) {
        /* GGUF IQ2_XXS (66 B / 256 weights): Block-level direct decode -> 6x faster prefill! */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 66u;
        uint ib32 = lane >> 2u;   /* 0..7 (which 32-elem sub-block) */
        uint l8   = lane & 3u;    /* 0..3 (which 8-elem group inside 32) */
        float am = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 66u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))));
            uint aux32 = gf_rd_u32(bp, 2u + ib32 * 8u + 4u);
            float db = d * (0.5f + float(aux32 >> 28u)) * 0.25f;
            ulong g64 = iq_gr->iq2xxs[bp[2u + ib32 * 8u + l8]];
            uint mg = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) mg = max(mg, uint((g64 >> (8u * j)) & 0xFFUL));
            am = max(am, db * float(mg));
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 66u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            uint aux32 = gf_rd_u32(bp, 2u + ib32 * 8u + 4u);
            float db = d * (0.5f + float(aux32 >> 28u)) * 0.25f;
            ulong g64 = iq_gr->iq2xxs[bp[2u + ib32 * 8u + l8]];
            uint signs = gf_ksigns((aux32 >> (7u * l8)) & 127u);
            uint base = b * 256u + ib32 * 32u + l8 * 8u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                float gv = float((g64 >> (8u * j)) & 0xFFUL);
                if (((signs >> j) & 1u) != 0u) gv = -gv;
                dst[base + j] = int8_t(clamp(int(rint(db * gv)), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 18u) {
        /* GGUF IQ3_XXS (98 B / 256 weights): 66 B qs (2 B fp16 d + 64 B grid idx) + 32 B scales_and_signs -> 119 TOPS M5 NAX! */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 98u;
        uint ib32 = lane >> 2u;   /* 0..7 */
        uint l8   = lane & 3u;    /* 0..3 (8 elems = two 4-elem grid lookups) */
        float am = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 98u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))));
            uint aux = gf_rd_u32(bp, 66u + ib32 * 4u);
            float db = d * (0.5f * (0.5f + float(aux >> 28u)));
            uint g0 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u]];
            uint g1 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u + 1u]];
            uint mg = max(max(max(g0 & 255u, (g0 >> 8u) & 255u), max((g0 >> 16u) & 255u, g0 >> 24u)),
                          max(max(g1 & 255u, (g1 >> 8u) & 255u), max((g1 >> 16u) & 255u, g1 >> 24u)));
            am = max(am, db * float(mg));
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 98u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            uint aux = gf_rd_u32(bp, 66u + ib32 * 4u);
            float db = d * (0.5f * (0.5f + float(aux >> 28u)));
            uint g0 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u]];
            uint g1 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u + 1u]];
            uint signs = gf_ksigns((aux >> (7u * l8)) & 127u);
            uint base = b * 256u + ib32 * 32u + l8 * 8u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                float v0 = db * float((g0 >> (8u * j)) & 255u);
                float v1 = db * float((g1 >> (8u * j)) & 255u);
                if (((signs >> j) & 1u) != 0u) v0 = -v0;
                if (((signs >> (j + 4u)) & 1u) != 0u) v1 = -v1;
                dst[base + j]      = int8_t(clamp(int(rint(v0)), -127, 127));
                dst[base + j + 4u] = int8_t(clamp(int(rint(v1)), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 23u) {
        /* GGUF IQ4_XS (136 B / 256 weights): 1-pass header-scan + coalesced 128 B burst -> 119 TOPS M5 NAX! */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 136u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 136u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))));
            uint h = gf_rd_u16(bp, 2u);
            uint sl4 = gf_rd_u32(bp, 4u);
            float msc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < 8u; ++g) {
                uint sc = ((sl4 >> (4u * g)) & 15u) | (((h >> (2u * g)) & 3u) << 4u);
                msc = max(msc, fabs(float(int(sc) - 32)));
            }
            am = max(am, d * msc * 127.0f);
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        uint g = lane >> 2u;
        uint l4 = (lane & 3u) * 4u;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 136u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            uint h = gf_rd_u16(bp, 2u);
            uint sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((h >> (2u * g)) & 3u) << 4u);
            float ds = d * float(int(sc) - 32);
            uint q4 = gf_rd_u32(bp, 8u + 16u * g + l4);
            float4 vlo = rint(float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]),
                                     float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u])) * ds);
            float4 vhi = rint(float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]),
                                     float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u])) * ds);
            uint dst4 = (b * 256u + g * 32u + l4) >> 2u;
            d4[dst4]      = char4(int8_t(clamp(int(vlo.x), -127, 127)), int8_t(clamp(int(vlo.y), -127, 127)),
                                  int8_t(clamp(int(vlo.z), -127, 127)), int8_t(clamp(int(vlo.w), -127, 127)));
            d4[dst4 + 4u] = char4(int8_t(clamp(int(vhi.x), -127, 127)), int8_t(clamp(int(vhi.y), -127, 127)),
                                  int8_t(clamp(int(vhi.z), -127, 127)), int8_t(clamp(int(vhi.w), -127, 127)));
        }
    } else if (FC_DEQ_KIND == 19u && (p.bits == 34u || p.bits == 35u)) {
        /* GGUF TQ1_0 (54 B/256) & TQ2_0 (66 B/256): exact ternary {-1, 0, +1} (+ TQ2_0 q==3 -> +2 range guard) */
        uint bsz = (p.bits == 34u) ? 54u : 66u;
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * bsz;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * bsz;
            float d_abs = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, bsz - 2u))));
            float tmax = 1.0f;
            if (p.bits == 35u) {
                uint c3 = 0u;
                for (uint wi = 0u; wi < 64u; wi += 4u) {
                    uint wd = gf_rd_u32(bp, wi);
                    c3 |= (wd & (wd >> 1u)) & 0x55555555u;
                }
                if (c3 != 0u) tmax = 2.0f;
            }
            am = max(am, d_abs * tmax);
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * bsz;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, bsz - 2u))) * inv;
            if (p.bits == 35u) {
                uint8_t q0 = bp[lane], q1 = bp[32u + lane];
                for (uint s = 0u; s < 4u; ++s) {
                    int t0 = int((q0 >> (2u * s)) & 3u) - 1;
                    int t1 = int((q1 >> (2u * s)) & 3u) - 1;
                    dst[b * 256u + s * 32u + lane]        = int8_t(clamp(int(rint(float(t0) * sc)), -127, 127));
                    dst[b * 256u + 128u + s * 32u + lane] = int8_t(clamp(int(rint(float(t1) * sc)), -127, 127));
                }
            } else {
                /* TQ1_0: 5 base-3 trits per byte across 48 qs bytes + 4 qh bytes (16 elems), branchless pow3 */
                for (uint i = lane; i < 256u; i += 32u) {
                    uint byte_v, pw;
                    if (i < 160u)      { byte_v = bp[i & 31u];                pw = i >> 5u; }
                    else if (i < 240u) { uint r = i - 160u; byte_v = bp[32u + (r & 15u)]; pw = r >> 4u; }
                    else               { uint r = i - 240u; byte_v = bp[48u + (r & 3u)];  pw = r >> 2u; }
                    uint p3 = (pw == 0u) ? 1u : ((pw == 1u) ? 3u : ((pw == 2u) ? 9u : ((pw == 3u) ? 27u : 81u)));
                    int t = int((3u * ((byte_v * p3) & 255u)) >> 8u) - 1;
                    dst[b * 256u + i] = int8_t(clamp(int(rint(float(t) * sc)), -127, 127));
                }
            }
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 41u) {
        /* GGUF Q1_0 (18 B / 128 weights): 2 B fp16 d + 16 B sign bits -> 119 TOPS M5 NAX! */
        uint bpr = p.K >> 7u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 18ul;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            am = max(am, fabs(gf_fp16(uint16_t(gf_rd_u16(row_b + ulong(b) * 18ul, 0u)))));
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        device char4 *d4 = (device char4 *)dst;
        uint b_off = 2u + (lane >> 1u);
        uint nsh = (lane & 1u) * 4u;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 18ul;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            int8_t pos = int8_t(clamp(int(rint(sc)), -127, 127));
            int8_t neg = int8_t(clamp(int(rint(-sc)), -127, 127));
            uint nib = (uint(bp[b_off]) >> nsh) & 15u;
            d4[b * 32u + lane] = char4((nib & 1u) ? pos : neg, (nib & 2u) ? pos : neg,
                                       (nib & 4u) ? pos : neg, (nib & 8u) ? pos : neg);
        }
    } else if (FC_DEQ_KIND == 6u) {
        /* GGUF Q5_0 (22 B / 32 weights) */
        uint bpr = p.K >> 5u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 22u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            am = max(am, fabs(gf_fp16(uint16_t(gf_rd_u16(row_b + ulong(b) * 22u, 0u)))));
        }
        am = simd_max(am) * 16.0f;
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 22u;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            uint qh = gf_rd_u32(bp, 2u);
            device const uint8_t *qs = bp + 6u;
            uint base = b * 32u;
            for (uint j = 0u; j < 16u; ++j) {
                uint8_t qb = qs[j];
                int q0 = int((qb & 15u) | (((qh >> j) & 1u) << 4u)) - 16;
                int q1 = int((qb >> 4u) | (((qh >> (16u + j)) & 1u) << 4u)) - 16;
                dst[base + j]       = int8_t(clamp(int(rint(float(q0) * sc)), -127, 127));
                dst[base + 16u + j] = int8_t(clamp(int(rint(float(q1) * sc)), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 13u) {
        /* GGUF Q4_1 (20 B / 32 weights) */
        uint bpr = p.K >> 5u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 20u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 20u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            float m = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
            am = max(am, max(fabs(m), fabs(fma(15.0f, d, m))));
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 20u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            float m = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))) * inv;
            device const uint8_t *qs = bp + 4u;
            uint base = b * 32u;
            for (uint j = 0u; j < 16u; ++j) {
                uint8_t qb = qs[j];
                dst[base + j]       = int8_t(clamp(int(rint(fma(float(qb & 15u), d, m))), -127, 127));
                dst[base + 16u + j] = int8_t(clamp(int(rint(fma(float(qb >> 4u), d, m))), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 14u) {
        /* GGUF Q5_1 (24 B / 32 weights) */
        uint bpr = p.K >> 5u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 24u;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 24u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            float m = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
            am = max(am, max(fabs(m), fabs(fma(31.0f, d, m))));
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 24u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            float m = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))) * inv;
            uint qh = gf_rd_u32(bp, 4u);
            device const uint8_t *qs = bp + 8u;
            uint base = b * 32u;
            for (uint j = 0u; j < 16u; ++j) {
                uint8_t qb = qs[j];
                uint q0 = (qb & 15u) | (((qh >> j) & 1u) << 4u);
                uint q1 = (qb >> 4u) | (((qh >> (16u + j)) & 1u) << 4u);
                dst[base + j]       = int8_t(clamp(int(rint(fma(float(q0), d, m))), -127, 127));
                dst[base + 16u + j] = int8_t(clamp(int(rint(fma(float(q1), d, m))), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 17u) {
        /* GGUF IQ2_XS (74 B / 256 weights) */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 74u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        float am = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 74u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))));
            uint q = gf_rd_u16(bp, 2u + ib32 * 8u + 2u * l8);
            uint ls = (bp[66u + ib32] >> (4u * (l8 >> 1u))) & 15u;
            float db = d * (0.25f * (0.5f + float(ls)));
            ulong g64 = iq_gr->iq2xs[q & 511u];
            uint mg = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) mg = max(mg, uint((g64 >> (8u * j)) & 0xFFUL));
            am = max(am, db * float(mg));
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 74u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            uint q = gf_rd_u16(bp, 2u + ib32 * 8u + 2u * l8);
            uint ls = (bp[66u + ib32] >> (4u * (l8 >> 1u))) & 15u;
            float db = d * (0.25f * (0.5f + float(ls)));
            ulong g64 = iq_gr->iq2xs[q & 511u];
            uint signs = gf_ksigns(q >> 9u);
            uint base = b * 256u + ib32 * 32u + l8 * 8u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                float gv = float((g64 >> (8u * j)) & 0xFFUL);
                if (((signs >> j) & 1u) != 0u) gv = -gv;
                dst[base + j] = int8_t(clamp(int(rint(db * gv)), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 22u) {
        /* GGUF IQ2_S (82 B / 256 weights) */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 82u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        float am = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 82u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))));
            uint idx = uint(bp[2u + 4u * ib32 + l8]) | (((uint(bp[66u + ib32]) >> (2u * l8)) & 3u) << 8u);
            uint ls = (bp[74u + ib32] >> (4u * (l8 >> 1u))) & 15u;
            float db = d * (0.25f * (0.5f + float(ls)));
            ulong g64 = iq_gr->iq2s[idx];
            uint mg = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) mg = max(mg, uint((g64 >> (8u * j)) & 0xFFUL));
            am = max(am, db * float(mg));
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 82u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            uint idx = uint(bp[2u + 4u * ib32 + l8]) | (((uint(bp[66u + ib32]) >> (2u * l8)) & 3u) << 8u);
            uint ls = (bp[74u + ib32] >> (4u * (l8 >> 1u))) & 15u;
            float db = d * (0.25f * (0.5f + float(ls)));
            ulong g64 = iq_gr->iq2s[idx];
            uint signs = bp[34u + 4u * ib32 + l8];
            uint base = b * 256u + ib32 * 32u + l8 * 8u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                float gv = float((g64 >> (8u * j)) & 0xFFUL);
                if (((signs >> j) & 1u) != 0u) gv = -gv;
                dst[base + j] = int8_t(clamp(int(rint(db * gv)), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 21u) {
        /* GGUF IQ3_S (110 B / 256 weights) */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 110u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        float am = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 110u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))));
            uint sc = (bp[106u + (ib32 >> 1u)] >> (4u * (ib32 & 1u))) & 15u;
            float db = d * float(1u + 2u * sc);
            uint qh = bp[66u + ib32];
            uint i0 = uint(bp[2u + 8u * ib32 + 2u * l8])      | (((qh >> (2u * l8)) & 1u) << 8u);
            uint i1 = uint(bp[2u + 8u * ib32 + 2u * l8 + 1u]) | (((qh >> (2u * l8 + 1u)) & 1u) << 8u);
            uint g0 = iq_gr->iq3s[i0], g1 = iq_gr->iq3s[i1];
            uint mg = max(max(max(g0 & 255u, (g0 >> 8u) & 255u), max((g0 >> 16u) & 255u, g0 >> 24u)),
                          max(max(g1 & 255u, (g1 >> 8u) & 255u), max((g1 >> 16u) & 255u, g1 >> 24u)));
            am = max(am, db * float(mg));
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 110u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            uint sc = (bp[106u + (ib32 >> 1u)] >> (4u * (ib32 & 1u))) & 15u;
            float db = d * float(1u + 2u * sc);
            uint qh = bp[66u + ib32];
            uint i0 = uint(bp[2u + 8u * ib32 + 2u * l8])      | (((qh >> (2u * l8)) & 1u) << 8u);
            uint i1 = uint(bp[2u + 8u * ib32 + 2u * l8 + 1u]) | (((qh >> (2u * l8 + 1u)) & 1u) << 8u);
            uint g0 = iq_gr->iq3s[i0], g1 = iq_gr->iq3s[i1];
            uint signs = bp[74u + 4u * ib32 + l8];
            uint base = b * 256u + ib32 * 32u + l8 * 8u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                float v0 = db * float((g0 >> (8u * j)) & 255u);
                float v1 = db * float((g1 >> (8u * j)) & 255u);
                if (((signs >> j) & 1u) != 0u) v0 = -v0;
                if (((signs >> (j + 4u)) & 1u) != 0u) v1 = -v1;
                dst[base + j]      = int8_t(clamp(int(rint(v0)), -127, 127));
                dst[base + j + 4u] = int8_t(clamp(int(rint(v1)), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 19u) {
        /* GGUF IQ1_S (50 B / 256 weights) */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 50u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        float am = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 50u;
            float d = fabs(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))));
            uint qh = gf_rd_u16(bp, 34u + 2u * ib32);
            am = max(am, d * float(2u * ((qh >> 12u) & 7u) + 1u) * 1.125f);
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 50u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * inv;
            uint qh = gf_rd_u16(bp, 34u + 2u * ib32);
            uint idx = uint(bp[2u + 4u * ib32 + l8]) | (((qh >> (3u * l8)) & 7u) << 8u);
            float db = d * float(2u * ((qh >> 12u) & 7u) + 1u);
            float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            ulong g64 = iq_gr->iq1s[idx];
            uint base = b * 256u + ib32 * 32u + l8 * 8u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                float gv = float(int(int8_t((g64 >> (8u * j)) & 0xFFUL))) + delta;
                dst[base + j] = int8_t(clamp(int(rint(db * gv)), -127, 127));
            }
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 29u) {
        /* GGUF IQ1_M (56 B / 256 weights): 1-load packed_ushort4 scales + coalesced char4 stores! */
        uint bpr = p.K >> 8u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 56u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        uint sc_w = ib32 >> 1u, sc_sh = 6u * (ib32 & 1u) + 3u * (l8 >> 1u);
        uint sh4 = 4u * (l8 & 1u);
        float am = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 56u;
            ushort4 sv = *(device const packed_ushort4 *)(bp + 48u);
            float d = fabs(gf_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) |
                                            ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u))));
            uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w)));
            uint sc = (sw >> sc_sh) & 7u;
            am = max(am, d * float(2u * sc + 1u) * 1.125f);
        }
        am = simd_max(am);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if (lane == 0u) w_sc[lr] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = row_b + ulong(b) * 56u;
            ushort4 sv = *(device const packed_ushort4 *)(bp + 48u);
            float d = gf_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) |
                                       ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u))) * inv;
            uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w)));
            uint sc = (sw >> sc_sh) & 7u;
            uint qh = bp[32u + 2u * ib32 + (l8 >> 1u)];
            uint idx = uint(bp[4u * ib32 + l8]) | (((qh >> sh4) & 7u) << 8u);
            float db = d * float(2u * sc + 1u);
            float delta = (qh & (8u << sh4)) ? -0.125f : 0.125f;
            ulong g64 = iq_gr->iq1s[idx];
            float4 v0 = rint((float4(as_type<char4>(uint(g64))) + delta) * db);
            float4 v1 = rint((float4(as_type<char4>(uint(g64 >> 32u))) + delta) * db);
            uint dst4 = (b * 256u + ib32 * 32u + l8 * 8u) >> 2u;
            d4[dst4]      = char4(int8_t(clamp(int(v0.x), -127, 127)), int8_t(clamp(int(v0.y), -127, 127)),
                                  int8_t(clamp(int(v0.z), -127, 127)), int8_t(clamp(int(v0.w), -127, 127)));
            d4[dst4 + 1u] = char4(int8_t(clamp(int(v1.x), -127, 127)), int8_t(clamp(int(v1.y), -127, 127)),
                                  int8_t(clamp(int(v1.z), -127, 127)), int8_t(clamp(int(v1.w), -127, 127)));
        }
    } else if (FC_DEQ_KIND == 19u && p.bits == 39u) {
        /* GGUF MXFP4 (17 B / 32 weights) -> Row-INT8 */
        uint bpr = p.K >> 5u;
        device const uint8_t *row_b = w + ulong(gn) * bpr * 17ul;
        float am = 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            am = max(am, gf_ue8m0(row_b[ulong(b) * 17ul]));
        }
        float am_sc = simd_max(am);
        if (lane == 0u) w_sc[lr] = (am_sc > 0.0f) ? (am_sc * (6.0f / 127.0f)) : 0.0f;
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = row_b + ulong(b) * 17ul;
            float sc = (am_sc > 0.0f) ? ((gf_ue8m0(bp[0]) / am_sc) * (127.0f / 6.0f)) : 0.0f;
            uint qx = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u));
            uint qy = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u));
            uint qz = as_type<uint>(*(device const packed_uchar4 *)(bp + 9u));
            uint qw = as_type<uint>(*(device const packed_uchar4 *)(bp + 13u));
            #define GF_MX4_ST4(FV, DST) do { \
                float4 _v = rint((FV) * sc); \
                d4[(DST)] = char4(int8_t(clamp(int(_v.x), -127, 127)), int8_t(clamp(int(_v.y), -127, 127)), \
                                  int8_t(clamp(int(_v.z), -127, 127)), int8_t(clamp(int(_v.w), -127, 127))); \
            } while (0)
            GF_MX4_ST4(gf_e2m1_lo4_to_f4(qx), b * 8u + 0u);
            GF_MX4_ST4(gf_e2m1_lo4_to_f4(qy), b * 8u + 1u);
            GF_MX4_ST4(gf_e2m1_lo4_to_f4(qz), b * 8u + 2u);
            GF_MX4_ST4(gf_e2m1_lo4_to_f4(qw), b * 8u + 3u);
            GF_MX4_ST4(gf_e2m1_hi4_to_f4(qx), b * 8u + 4u);
            GF_MX4_ST4(gf_e2m1_hi4_to_f4(qy), b * 8u + 5u);
            GF_MX4_ST4(gf_e2m1_hi4_to_f4(qz), b * 8u + 6u);
            GF_MX4_ST4(gf_e2m1_hi4_to_f4(qw), b * 8u + 7u);
            #undef GF_MX4_ST4
        }
    }
    (void)d4;
}

/* ============================================================================
 * PART 2: Roofline Coalesced M=1 GEMVs & M=2..16 BM=8 Verify GEMMs
 * ============================================================================ */
struct GfGemvP { uint M; uint N; uint K; uint bits; uint gs; uint wpr; float gm; uint ak; };

/* 2a. NVFP4 / MXFP4 Roofline M=1 GEMV (2 rows/SG, uint4 16B loads = 32 FP4 weights!) */
kernel void be_m_gemv_fp4_micro_fast(
    device const uint *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 4 SGs (128t) x 2 rows/SG = 8 rows/TG, uint4 loads (32 FP4 weights/iter), 2x x reuse! */
    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    bool is_nv = (p.bits != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint n32 = p.K >> 5u;
    device const uint4 *w0 = (device const uint4 *)(w + ulong(r0) * (p.K >> 3u));
    device const uint4 *w1 = v1 ? (device const uint4 *)(w + ulong(r1) * (p.K >> 3u)) : w0;
    device const uint8_t *s0 = s + ulong(r0) * gpr;
    device const uint8_t *s1 = v1 ? (s + ulong(r1) * gpr) : s0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float a0 = 0.0f, a1 = 0.0f;

    for (uint i = lane; i < n32; i += 32u) {
        float4 xv0 = x4[i * 8u + 0u], xv1 = x4[i * 8u + 1u], xv2 = x4[i * 8u + 2u], xv3 = x4[i * 8u + 3u];
        float4 xv4 = x4[i * 8u + 4u], xv5 = x4[i * 8u + 5u], xv6 = x4[i * 8u + 6u], xv7 = x4[i * 8u + 7u];
        #define GF_FP4_DOT32(W_PTR, S_PTR, ACC) do { \
            uint4 q = (W_PTR)[i]; \
            float sc_a = is_nv ? gf_fp8_e4m3((S_PTR)[i * 2u]) : gf_ue8m0((S_PTR)[i]); \
            float sc_b = is_nv ? gf_fp8_e4m3((S_PTR)[i * 2u + 1u]) : sc_a; \
            float d0 = dot(gf_e2m1x4_to_f4(q.x), xv0) + dot(gf_e2m1x4_to_f4(q.x >> 16u), xv1) \
                     + dot(gf_e2m1x4_to_f4(q.y), xv2) + dot(gf_e2m1x4_to_f4(q.y >> 16u), xv3); \
            float d1 = dot(gf_e2m1x4_to_f4(q.z), xv4) + dot(gf_e2m1x4_to_f4(q.z >> 16u), xv5) \
                     + dot(gf_e2m1x4_to_f4(q.w), xv6) + dot(gf_e2m1x4_to_f4(q.w >> 16u), xv7); \
            (ACC) = fma(d0, sc_a, fma(d1, sc_b, (ACC))); \
        } while (0)
        GF_FP4_DOT32(w0, s0, a0);
        if (v1) GF_FP4_DOT32(w1, s1, a1);
        #undef GF_FP4_DOT32
    }
    a0 = simd_sum(a0) * p.gm;
    if (v1) a1 = simd_sum(a1) * p.gm;
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (v1) y[ulong(m) * p.N + r1] = a1;
    }
}

/* 2b. NVFP4 / MXFP4 M=2..16 BM=8 Verify GEMM (0-ULP bit-identical reduction to M=1 GEMV + 8x weight reuse!) */
kernel void be_m_qmm_fp4_micro_bm8(
    device const uint *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    bool is_nv = (p.bits != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint n32 = p.K >> 5u, m_max = p.M - 1u;
    device const uint4 *w16 = (device const uint4 *)(w + ulong(row) * (p.K >> 3u));
    device const uint8_t *sr = s + ulong(row) * gpr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint i = lane; i < n32; i += 32u) {
        uint4 q = w16[i];
        float sc_a = is_nv ? gf_fp8_e4m3(sr[i * 2u]) : gf_ue8m0(sr[i]);
        float sc_b = is_nv ? gf_fp8_e4m3(sr[i * 2u + 1u]) : sc_a;
        float4 f0 = gf_e2m1x4_to_f4(q.x), f1 = gf_e2m1x4_to_f4(q.x >> 16u);
        float4 f2 = gf_e2m1x4_to_f4(q.y), f3 = gf_e2m1x4_to_f4(q.y >> 16u);
        float4 f4 = gf_e2m1x4_to_f4(q.z), f5 = gf_e2m1x4_to_f4(q.z >> 16u);
        float4 f6 = gf_e2m1x4_to_f4(q.w), f7 = gf_e2m1x4_to_f4(q.w >> 16u);
        #define GF_FP4_BM8_R(R, A) do { \
            device const float4 *xr = (device const float4 *)(x + ulong(min(m0 + (R), m_max)) * p.K) + i * 8u; \
            float d0 = dot(f0, xr[0]) + dot(f1, xr[1]) + dot(f2, xr[2]) + dot(f3, xr[3]); \
            float d1 = dot(f4, xr[4]) + dot(f5, xr[5]) + dot(f6, xr[6]) + dot(f7, xr[7]); \
            (A) = fma(d0, sc_a, fma(d1, sc_b, (A))); \
        } while (0)
        GF_FP4_BM8_R(0u, a0);
        if (m0 + 1u < p.M) GF_FP4_BM8_R(1u, a1);
        if (m0 + 2u < p.M) GF_FP4_BM8_R(2u, a2);
        if (m0 + 3u < p.M) GF_FP4_BM8_R(3u, a3);
        if (m0 + 4u < p.M) {
            GF_FP4_BM8_R(4u, a4);
            if (m0 + 5u < p.M) GF_FP4_BM8_R(5u, a5);
            if (m0 + 6u < p.M) GF_FP4_BM8_R(6u, a6);
            if (m0 + 7u < p.M) GF_FP4_BM8_R(7u, a7);
        }
        #undef GF_FP4_BM8_R
    }
    #define GF_FP4_BM8_ST(R, A) do { float t = simd_sum(A) * p.gm; if (lane == 0u && m0 + (R) < p.M) y[ulong(m0 + (R)) * p.N + row] = t; } while (0)
    GF_FP4_BM8_ST(0u, a0); GF_FP4_BM8_ST(1u, a1); GF_FP4_BM8_ST(2u, a2); GF_FP4_BM8_ST(3u, a3);
    GF_FP4_BM8_ST(4u, a4); GF_FP4_BM8_ST(5u, a5); GF_FP4_BM8_ST(6u, a6); GF_FP4_BM8_ST(7u, a7);
    #undef GF_FP4_BM8_ST
}

/* 2c. Block-FP8 M=2..16 BM=8 Verify GEMM (uint4 loads!) */
kernel void be_m_qmm_fp8_bm8(
    device const uint8_t *w [[buffer(0)]],
    device const float *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    bool is_e5m2 = (p.bits & 0x80000000u) != 0u;
    uint bn_raw = p.bits & 0x7FFFFFFFu;
    uint bn = (bn_raw > 0u) ? bn_raw : 1u, bk = (p.gs > 0u) ? p.gs : p.K;
    bool bk_p2 = ((bk & (bk - 1u)) == 0u);
    uint bk_sh = bk_p2 ? ctz(bk) : 0u;
    uint gpr = (p.K + bk - 1u) / bk, n16 = p.K >> 4u, m_max = p.M - 1u;
    device const uint4 *w16 = (device const uint4 *)(w + ulong(row) * p.K);
    device const float *sr = s + ulong(row / bn) * gpr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint i = lane; i < n16; i += 32u) {
        uint4 q = w16[i];
        float sc = sr[bk_p2 ? ((i << 4u) >> bk_sh) : ((i << 4u) / bk)];
        float4 f0 = gf_fp8_dec4(q.x, is_e5m2) * sc;
        float4 f1 = gf_fp8_dec4(q.y, is_e5m2) * sc;
        float4 f2 = gf_fp8_dec4(q.z, is_e5m2) * sc;
        float4 f3 = gf_fp8_dec4(q.w, is_e5m2) * sc;
        #define GF_FP8_BM8_R(R, A) do { \
            device const float4 *xr = (device const float4 *)(x + ulong(min(m0 + (R), m_max)) * p.K) + i * 4u; \
            (A) += dot(f0, xr[0]) + dot(f1, xr[1]) + dot(f2, xr[2]) + dot(f3, xr[3]); \
        } while (0)
        GF_FP8_BM8_R(0u, a0); GF_FP8_BM8_R(1u, a1); GF_FP8_BM8_R(2u, a2); GF_FP8_BM8_R(3u, a3);
        GF_FP8_BM8_R(4u, a4); GF_FP8_BM8_R(5u, a5); GF_FP8_BM8_R(6u, a6); GF_FP8_BM8_R(7u, a7);
        #undef GF_FP8_BM8_R
    }
    #define GF_FP8_BM8_ST(R, A) do { float t = simd_sum(A); if (lane == 0u && m0 + (R) < p.M) y[ulong(m0 + (R)) * p.N + row] = t; } while (0)
    GF_FP8_BM8_ST(0u, a0); GF_FP8_BM8_ST(1u, a1); GF_FP8_BM8_ST(2u, a2); GF_FP8_BM8_ST(3u, a3);
    GF_FP8_BM8_ST(4u, a4); GF_FP8_BM8_ST(5u, a5); GF_FP8_BM8_ST(6u, a6); GF_FP8_BM8_ST(7u, a7);
    #undef GF_FP8_BM8_ST
}

/* 2d. Roofline Block-Level GGUF Q4_K M=1 GEMV (2 rows/SG, 8 lanes/superblock, 16-byte qs loads -> 2x faster!) */
kernel void be_m_gemv_gguf_q4k_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* 4 SGs (128t) x 2 rows/SG = 8 rows/TG! Each SG strides 4 lanes per 64-elem chunk (each lane reads uint2=8B qs -> 16 weights)! */
    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    uint bpr = p.K >> 8u;
    device const uint8_t *rb0 = w + ulong(r0) * bpr * 144u;
    device const uint8_t *rb1 = v1 ? (w + ulong(r1) * bpr * 144u) : rb0;
    device const float *xr = x + ulong(m) * p.K;
    uint grp = lane >> 3u;       /* 0..3 (which 64-elem pair of 32-elem sub-blocks) */
    uint in_g = (lane & 7u) * 4u; /* 0,4,8,...,28 (4 consecutive bytes -> 4 low + 4 high weights!) */
    float a0 = 0.0f, a1 = 0.0f;

    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 32u);
        float sx_lo = xlo.x + xlo.y + xlo.z + xlo.w;
        float sx_hi = xhi.x + xhi.y + xhi.z + xhi.w;
        a0 = gf_q4k_blk_mac(rb0 + ulong(b) * 144ul, grp, in_g, xlo, xhi, sx_lo, sx_hi, a0);
        if (v1) a1 = gf_q4k_blk_mac(rb1 + ulong(b) * 144ul, grp, in_g, xlo, xhi, sx_lo, sx_hi, a1);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (v1) y[ulong(m) * p.N + r1] = a1;
    }
}

/* 2e. Roofline GGUF Q6_K M=1 GEMV (2 rows/SG, vectorized 4-elem decode!) */
kernel void be_m_gemv_gguf_q6k_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    uint bpr = p.K >> 8u;
    device const uint8_t *rb0 = w + ulong(r0) * bpr * 210u;
    device const uint8_t *rb1 = v1 ? (w + ulong(r1) * bpr * 210u) : rb0;
    device const float *xr = x + ulong(m) * p.K;
    uint is_off = lane >> 4u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb0 = b * 256u + lane, kb1 = kb0 + 128u;
        float x00 = xr[kb0], x01 = xr[kb0 + 32u], x02 = xr[kb0 + 64u], x03 = xr[kb0 + 96u];
        float x10 = xr[kb1], x11 = xr[kb1 + 32u], x12 = xr[kb1 + 64u], x13 = xr[kb1 + 96u];
        #define GF_Q6K_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 210u; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u))); \
            device const int8_t *sc = (device const int8_t *)(bp + 192u); \
            uint8_t ql0 = bp[lane], ql1 = bp[32u + lane], qh0 = bp[128u + lane]; \
            float s_a = fma(float(sc[is_off + 0u]) * float(int((ql0 & 15u) | (((qh0 >> 0u) & 3u) << 4u)) - 32), x00, \
                        fma(float(sc[is_off + 2u]) * float(int((ql1 & 15u) | (((qh0 >> 2u) & 3u) << 4u)) - 32), x01, \
                        fma(float(sc[is_off + 4u]) * float(int((ql0 >> 4u) | (((qh0 >> 4u) & 3u) << 4u)) - 32), x02, \
                            float(sc[is_off + 6u]) * float(int((ql1 >> 4u) | (((qh0 >> 6u) & 3u) << 4u)) - 32) * x03))); \
            uint8_t ql2 = bp[64u + lane], ql3 = bp[96u + lane], qh1 = bp[160u + lane]; \
            float s_b = fma(float(sc[8u + is_off + 0u]) * float(int((ql2 & 15u) | (((qh1 >> 0u) & 3u) << 4u)) - 32), x10, \
                        fma(float(sc[8u + is_off + 2u]) * float(int((ql3 & 15u) | (((qh1 >> 2u) & 3u) << 4u)) - 32), x11, \
                        fma(float(sc[8u + is_off + 4u]) * float(int((ql2 >> 4u) | (((qh1 >> 4u) & 3u) << 4u)) - 32), x12, \
                            float(sc[8u + is_off + 6u]) * float(int((ql3 >> 4u) | (((qh1 >> 6u) & 3u) << 4u)) - 32) * x13))); \
            (ACC) = fma(d, s_a + s_b, (ACC)); \
        } while (0)
        GF_Q6K_ROW(rb0, a0);
        if (v1) GF_Q6K_ROW(rb1, a1);
        #undef GF_Q6K_ROW
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (v1) y[ulong(m) * p.N + r1] = a1;
    }
}

/* 2e-2. Sprint 35A: 0-ULP Bit-Exact 4-Row/SG M=1 Roofline GEMVs (Q8_0, Q6_K, Q5_K -> 4x x-reuse + 4x DRAM ILP!) */
kernel void be_m_gemv_gguf_q8_0_4r(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N), v2 = (r0 + 2u < p.N), v3 = (r0 + 3u < p.N);
    uint bpr = p.K >> 5u, n8 = bpr >> 3u;
    ulong rstride = ulong(bpr) * 34ul;
    device const uint8_t *rb0 = w + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const uint8_t *rb2 = v2 ? (rb1 + rstride) : rb0;
    device const uint8_t *rb3 = v3 ? (rb2 + rstride) : rb0;
    device const float *xr0 = x + ulong(m) * p.K;
    uint blk_in8 = lane >> 2u, off8 = (lane & 3u) << 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint g8 = 0u; g8 < n8; ++g8) {
        uint b = (g8 << 3u) + blk_in8;
        device const float *xr = xr0 + (b << 5u) + off8;
        float4 x0 = float4(*(device const packed_float4 *)xr);
        float4 x1 = float4(*(device const packed_float4 *)(xr + 4u));
        #define GF_Q8_4R(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint2 q = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + 2u + off8))); \
            float dp = dot(float4(as_type<char4>(q.x)), x0) + dot(float4(as_type<char4>(q.y)), x1); \
            (ACC) = fma(dp, sc, (ACC)); \
        } while (0)
        GF_Q8_4R(rb0, a0);
        if (v1) GF_Q8_4R(rb1, a1);
        if (v2) GF_Q8_4R(rb2, a2);
        if (v3) GF_Q8_4R(rb3, a3);
        #undef GF_Q8_4R
    }
    for (uint b = (n8 << 3u); b < bpr; ++b) {
        float xv = xr0[(b << 5u) + lane];
        #define GF_Q8_4R_T(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            (ACC) = fma(float(((device const int8_t *)(bp + 2u))[lane]) * sc, xv, (ACC)); \
        } while (0)
        GF_Q8_4R_T(rb0, a0);
        if (v1) GF_Q8_4R_T(rb1, a1);
        if (v2) GF_Q8_4R_T(rb2, a2);
        if (v3) GF_Q8_4R_T(rb3, a3);
        #undef GF_Q8_4R_T
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);
    if (lane == 0u) {
        ulong yb = ulong(m) * p.N + r0;
        y[yb + 0u] = a0;
        if (v1) y[yb + 1u] = a1;
        if (v2) y[yb + 2u] = a2;
        if (v3) y[yb + 3u] = a3;
    }
}

/* Sprint 37A (Issue #235): 0-ULP Bit-Exact Q8_0 Fused Gate+Up+Act (4 SGs x 1 pair/SG = 4 rows/TG, 2x x-reuse, 38+ TGs/core!) */
kernel void be_m_fgu_gguf_q8_0_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u, n8 = bpr >> 3u;
    ulong rstride = ulong(bpr) * 34ul;
    device const uint8_t *rg = wg + ulong(row) * rstride;
    device const uint8_t *ru = wu + ulong(row) * rstride;
    device const float *xr0 = x + ulong(m) * p.K;
    uint blk_in8 = lane >> 2u, off8 = (lane & 3u) << 3u;
    float ag = 0.0f, au = 0.0f;

    for (uint g8 = 0u; g8 < n8; ++g8) {
        uint b = (g8 << 3u) + blk_in8;
        device const float *xr = xr0 + (b << 5u) + off8;
        float4 x0 = float4(*(device const packed_float4 *)xr);
        float4 x1 = float4(*(device const packed_float4 *)(xr + 4u));
        #define GF_Q8_FGU(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint2 q = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + 2u + off8))); \
            float dp = dot(float4(as_type<char4>(q.x)), x0) + dot(float4(as_type<char4>(q.y)), x1); \
            (ACC) = fma(dp, sc, (ACC)); \
        } while (0)
        GF_Q8_FGU(rg, ag);
        GF_Q8_FGU(ru, au);
        #undef GF_Q8_FGU
    }
    for (uint b = (n8 << 3u); b < bpr; ++b) {
        float xv = xr0[(b << 5u) + lane];
        #define GF_Q8_FGU_T(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            (ACC) = fma(float(((device const int8_t *)(bp + 2u))[lane]) * sc, xv, (ACC)); \
        } while (0)
        GF_Q8_FGU_T(rg, ag);
        GF_Q8_FGU_T(ru, au);
        #undef GF_Q8_FGU_T
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

/* Sprint 37A (Issue #235): High-Occupancy Split-K4 Q8_0 GEMV + Multi-Proj (TG=128, 2 rows/TG, 2 threads/block, 32 B TG SRAM!) */
inline void gf_q8_sk4_2r_emit(
    device const uint8_t *wp, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint tid, uint sg, uint lane,
    threadgroup float2 *sm)
{
    uint r0 = ltg * 2u;
    if (r0 >= N_out) return;
    bool v1 = (r0 + 1u < N_out);
    uint bpr = K >> 5u;
    ulong rstride = ulong(bpr) * 34ul;
    device const uint8_t *rb0 = wp + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float *xr0 = x + ulong(m) * K;
    uint h16 = (tid & 1u) << 4u;
    float a0 = 0.0f, a1 = 0.0f;

    for (uint b = (tid >> 1u); b < bpr; b += 64u) {
        device const float *xr = xr0 + (b << 5u) + h16;
        float4 x0 = float4(*(device const packed_float4 *)(xr +  0u));
        float4 x1 = float4(*(device const packed_float4 *)(xr +  4u));
        float4 x2 = float4(*(device const packed_float4 *)(xr +  8u));
        float4 x3 = float4(*(device const packed_float4 *)(xr + 12u));
        #define GF_Q8_SK4(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            device const uint8_t *qp = bp + 2u + h16; \
            uint2 q01 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(qp))); \
            uint2 q23 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(qp + 8u))); \
            float dp = (dot(float4(as_type<char4>(q01.x)), x0) + dot(float4(as_type<char4>(q01.y)), x1)) \
                     + (dot(float4(as_type<char4>(q23.x)), x2) + dot(float4(as_type<char4>(q23.y)), x3)); \
            (ACC) = fma(dp, sc, (ACC)); \
        } while (0)
        GF_Q8_SK4(rb0, a0);
        if (v1) GF_Q8_SK4(rb1, a1);
        #undef GF_Q8_SK4
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) sm[sg] = float2(a0, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = tot.x;
        if (v1) yp[yb + 1u] = tot.y;
    }
}

kernel void be_m_gemv_gguf_q8_0_sk4(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    gf_q8_sk4_2r_emit(w, x, y, m, p.N, p.K, tgid.x, tid, sg, lane, sm);
}

/* Sprint 37A (Issue #235): 0-ULP Bit-Exact Q8_0 Fused 2-Way / 3-Way Multi-Proj (4r + sk4 variants!) */
struct GfQmvMulti2P { uint M; uint N0; uint N1; uint K; uint tg0; uint pad; };
struct GfQmvMulti3P { uint M; uint N0; uint N1; uint N2; uint K; uint tg0; uint tg1; uint pad; };

kernel void be_m_qmv_multi2_sk4_gguf_q8_0(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const float *x [[buffer(4)]], constant GfQmvMulti2P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_q8_sk4_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else                gf_q8_sk4_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi3_sk4_gguf_q8_0(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const float *x [[buffer(6)]], constant GfQmvMulti3P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_q8_sk4_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else if (tgid.x < p.tg1) gf_q8_sk4_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
    else                     gf_q8_sk4_2r_emit(w2, x, y2, m, p.N2, p.K, tgid.x - p.tg1, tid, sg, lane, sm);
}

inline void gf_q8_4r_emit(
    device const uint8_t *wp, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint sg, uint lane)
{
    uint r0 = ltg * 16u + sg * 4u;
    if (r0 >= N_out) return;
    bool v1 = (r0 + 1u < N_out), v2 = (r0 + 2u < N_out), v3 = (r0 + 3u < N_out);
    uint bpr = K >> 5u, n8 = bpr >> 3u;
    ulong rstride = ulong(bpr) * 34ul;
    device const uint8_t *rb0 = wp + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const uint8_t *rb2 = v2 ? (rb1 + rstride) : rb0;
    device const uint8_t *rb3 = v3 ? (rb2 + rstride) : rb0;
    device const float *xr0 = x + ulong(m) * K;
    uint blk_in8 = lane >> 2u, off8 = (lane & 3u) << 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint g8 = 0u; g8 < n8; ++g8) {
        uint b = (g8 << 3u) + blk_in8;
        device const float *xr = xr0 + (b << 5u) + off8;
        float4 x0 = float4(*(device const packed_float4 *)xr);
        float4 x1 = float4(*(device const packed_float4 *)(xr + 4u));
        #define GF_Q8_M4R(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint2 q = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + 2u + off8))); \
            float dp = dot(float4(as_type<char4>(q.x)), x0) + dot(float4(as_type<char4>(q.y)), x1); \
            (ACC) = fma(dp, sc, (ACC)); \
        } while (0)
        GF_Q8_M4R(rb0, a0);
        if (v1) GF_Q8_M4R(rb1, a1);
        if (v2) GF_Q8_M4R(rb2, a2);
        if (v3) GF_Q8_M4R(rb3, a3);
        #undef GF_Q8_M4R
    }
    for (uint b = (n8 << 3u); b < bpr; ++b) {
        float xv = xr0[(b << 5u) + lane];
        #define GF_Q8_M4R_T(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            (ACC) = fma(float(((device const int8_t *)(bp + 2u))[lane]) * sc, xv, (ACC)); \
        } while (0)
        GF_Q8_M4R_T(rb0, a0);
        if (v1) GF_Q8_M4R_T(rb1, a1);
        if (v2) GF_Q8_M4R_T(rb2, a2);
        if (v3) GF_Q8_M4R_T(rb3, a3);
        #undef GF_Q8_M4R_T
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);
    if (lane == 0u) {
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = a0;
        if (v1) yp[yb + 1u] = a1;
        if (v2) yp[yb + 2u] = a2;
        if (v3) yp[yb + 3u] = a3;
    }
}

kernel void be_m_qmv_multi2_gguf_q8_0(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const float *x [[buffer(4)]], constant GfQmvMulti2P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_q8_4r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, sg, lane);
    else                gf_q8_4r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, sg, lane);
}

kernel void be_m_qmv_multi3_gguf_q8_0(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const float *x [[buffer(6)]], constant GfQmvMulti3P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_q8_4r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, sg, lane);
    else if (tgid.x < p.tg1) gf_q8_4r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, sg, lane);
    else                     gf_q8_4r_emit(w2, x, y2, m, p.N2, p.K, tgid.x - p.tg1, sg, lane);
}

kernel void be_m_gemv_gguf_q6k_4r(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N), v2 = (r0 + 2u < p.N), v3 = (r0 + 3u < p.N);
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 210ul;
    device const uint8_t *rb0 = w + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const uint8_t *rb2 = v2 ? (rb1 + rstride) : rb0;
    device const uint8_t *rb3 = v3 ? (rb2 + rstride) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint hh = lane >> 4u, sp = (lane >> 3u) & 1u, l4 = (lane & 7u) * 4u;
    uint ql_off = hh * 64u + sp * 32u + l4, qh_off = 128u + hh * 32u + l4;
    uint qhs_lo = sp * 2u, qhs_hi = (sp + 2u) * 2u;
    uint sc_lo_i = hh * 8u + sp * 2u + (l4 >> 4u), sc_hi_i = sc_lo_i + 4u;
    uint xoff_lo = hh * 32u + sp * 8u + (lane & 7u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv_lo = x4[b * 64u + xoff_lo];
        float4 xv_hi = x4[b * 64u + xoff_lo + 16u];
        a0 = gf_q6k_vec_blk_mac(rb0 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a0);
        if (v1) a1 = gf_q6k_vec_blk_mac(rb1 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a1);
        if (v2) a2 = gf_q6k_vec_blk_mac(rb2 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a2);
        if (v3) a3 = gf_q6k_vec_blk_mac(rb3 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a3);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);
    if (lane == 0u) {
        ulong yb = ulong(m) * p.N + r0;
        y[yb + 0u] = a0;
        if (v1) y[yb + 1u] = a1;
        if (v2) y[yb + 2u] = a2;
        if (v3) y[yb + 3u] = a3;
    }
}

/* ============================================================================
 * Sprint 42A: SOL M=1 Decode Suite for Q4_K, Q6_K, Q5_K, IQ4_XS, IQ4_NL, IQ2_XXS, TQ1_0
 *   - 4-SG Split-K (sk4, 2 rows/TG, 32 B TG SRAM GOLD) saturating 40c/80c GPUs for N < 8192!
 *   - Fused multi2/multi3 QKV projections cutting 72+ dispatches/tok!
 *   - Persistent Fused LM-Head + Warp Top-1 Argmax (Q6_K, Q4_K, Q5_K — ZERO b_log DRAM traffic!)
 * ============================================================================ */

inline void gf_q4k_sk4_2r_emit(
    device const uint8_t *wp, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint tid, uint sg, uint lane, threadgroup float2 *sm)
{
    uint r0 = ltg * 2u;
    if (r0 >= N_out) return;
    uint r = r0 + (sg & 1u);
    uint k_part = sg >> 1u;
    uint bpr = K >> 8u;
    ulong rstride = ulong(bpr) * 144ul;
    device const uint8_t *rb = wp + ulong(min(r, N_out - 1u)) * rstride;
    device const float *xr = x + ulong(m) * K;
    uint sub = lane >> 4u, l16 = lane & 15u;
    uint grp = l16 >> 2u, in_g = (l16 & 3u) * 8u;
    uint sh = (grp & 1u) << 4u;
    bool hi = (grp >= 2u);
    float acc = 0.0f;
    if (r < N_out) {
        for (uint b = k_part * 2u + sub; b < bpr; b += 4u) {
            uint kb = b * 256u + grp * 64u + in_g;
            float4 xlo0 = *(device const float4 *)(xr + kb);
            float4 xlo1 = *(device const float4 *)(xr + kb + 4u);
            float4 xhi0 = *(device const float4 *)(xr + kb + 32u);
            float4 xhi1 = *(device const float4 *)(xr + kb + 36u);
            float sxl = ((xlo0.x + xlo0.y) + (xlo0.z + xlo0.w)) + ((xlo1.x + xlo1.y) + (xlo1.z + xlo1.w));
            float sxh = ((xhi0.x + xhi0.y) + (xhi0.z + xhi0.w)) + ((xhi1.x + xhi1.y) + (xhi1.z + xhi1.w));
            acc = gf_q4k_blk_mac16(rb + ulong(b) * 144ul, grp, in_g, sh, hi, xlo0, xlo1, xhi0, xhi1, sxl, sxh, acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) sm[sg].x = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = sm[0].x + sm[2].x;
        if (r0 + 1u < N_out) yp[yb + 1u] = sm[1].x + sm[3].x;
    }
}

inline void gf_q4k_2r_emit(
    device const uint8_t *wp, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint sg, uint lane)
{
    uint r0 = ltg * 8u + sg * 2u;
    if (r0 >= N_out) return;
    bool v1 = (r0 + 1u < N_out);
    uint bpr = K >> 8u;
    ulong rstride = ulong(bpr) * 144ul;
    device const uint8_t *rb0 = wp + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float *xr = x + ulong(m) * K;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 32u);
        float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w);
        float sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
        a0 = gf_q4k_blk_mac(rb0 + ulong(b) * 144ul, grp, in_g, xlo, xhi, sxl, sxh, a0);
        if (v1) a1 = gf_q4k_blk_mac(rb1 + ulong(b) * 144ul, grp, in_g, xlo, xhi, sxl, sxh, a1);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) {
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = a0;
        if (v1) yp[yb + 1u] = a1;
    }
}

kernel void be_m_gemv_gguf_q4k_sk4(
    device const uint8_t *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    gf_q4k_sk4_2r_emit(w, x, y, m, p.N, p.K, tgid.x, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi2_sk4_gguf_q4k(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const float *x [[buffer(4)]], constant GfQmvMulti2P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_q4k_sk4_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else                gf_q4k_sk4_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi3_sk4_gguf_q4k(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const float *x [[buffer(6)]], constant GfQmvMulti3P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_q4k_sk4_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else if (tgid.x < p.tg1) gf_q4k_sk4_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
    else                     gf_q4k_sk4_2r_emit(w2, x, y2, m, p.N2, p.K, tgid.x - p.tg1, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi2_gguf_q4k(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const float *x [[buffer(4)]], constant GfQmvMulti2P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_q4k_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, sg, lane);
    else                gf_q4k_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, sg, lane);
}

kernel void be_m_qmv_multi3_gguf_q4k(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const float *x [[buffer(6)]], constant GfQmvMulti3P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_q4k_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, sg, lane);
    else if (tgid.x < p.tg1) gf_q4k_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, sg, lane);
    else                     gf_q4k_2r_emit(w2, x, y2, m, p.N2, p.K, tgid.x - p.tg1, sg, lane);
}

inline void gf_q6k_sk4_2r_emit(
    device const uint8_t *wp, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint tid, uint sg, uint lane, threadgroup float2 *sm)
{
    uint r0 = ltg * 2u;
    if (r0 >= N_out) return;
    bool v1 = (r0 + 1u < N_out);
    uint bpr = K >> 8u;
    ulong rstride = ulong(bpr) * 210ul;
    device const uint8_t *rb0 = wp + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * K);
    uint hh = lane >> 4u, sp = (lane >> 3u) & 1u, l4 = (lane & 7u) * 4u;
    uint ql_off = hh * 64u + sp * 32u + l4, qh_off = 128u + hh * 32u + l4;
    uint qhs_lo = sp * 2u, qhs_hi = (sp + 2u) * 2u;
    uint sc_lo_i = hh * 8u + sp * 2u + (l4 >> 4u), sc_hi_i = sc_lo_i + 4u;
    uint xoff_lo = hh * 32u + sp * 8u + (lane & 7u);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        float4 xv_lo = x4[b * 64u + xoff_lo];
        float4 xv_hi = x4[b * 64u + xoff_lo + 16u];
        a0 = gf_q6k_vec_blk_mac(rb0 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a0);
        if (v1) a1 = gf_q6k_vec_blk_mac(rb1 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a1);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) sm[sg] = float2(a0, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = tot.x;
        if (v1) yp[yb + 1u] = tot.y;
    }
}

inline void gf_q6k_4r_emit(
    device const uint8_t *wp, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint sg, uint lane)
{
    uint r0 = ltg * 16u + sg * 4u;
    if (r0 >= N_out) return;
    bool v1 = (r0 + 1u < N_out), v2 = (r0 + 2u < N_out), v3 = (r0 + 3u < N_out);
    uint bpr = K >> 8u;
    ulong rstride = ulong(bpr) * 210ul;
    device const uint8_t *rb0 = wp + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const uint8_t *rb2 = v2 ? (rb1 + rstride) : rb0;
    device const uint8_t *rb3 = v3 ? (rb2 + rstride) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * K);
    uint hh = lane >> 4u, sp = (lane >> 3u) & 1u, l4 = (lane & 7u) * 4u;
    uint ql_off = hh * 64u + sp * 32u + l4, qh_off = 128u + hh * 32u + l4;
    uint qhs_lo = sp * 2u, qhs_hi = (sp + 2u) * 2u;
    uint sc_lo_i = hh * 8u + sp * 2u + (l4 >> 4u), sc_hi_i = sc_lo_i + 4u;
    uint xoff_lo = hh * 32u + sp * 8u + (lane & 7u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv_lo = x4[b * 64u + xoff_lo];
        float4 xv_hi = x4[b * 64u + xoff_lo + 16u];
        a0 = gf_q6k_vec_blk_mac(rb0 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a0);
        if (v1) a1 = gf_q6k_vec_blk_mac(rb1 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a1);
        if (v2) a2 = gf_q6k_vec_blk_mac(rb2 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a2);
        if (v3) a3 = gf_q6k_vec_blk_mac(rb3 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a3);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);
    if (lane == 0u) {
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = a0;
        if (v1) yp[yb + 1u] = a1;
        if (v2) yp[yb + 2u] = a2;
        if (v3) yp[yb + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_q6k_sk4(
    device const uint8_t *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    gf_q6k_sk4_2r_emit(w, x, y, m, p.N, p.K, tgid.x, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi2_sk4_gguf_q6k(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const float *x [[buffer(4)]], constant GfQmvMulti2P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_q6k_sk4_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else                gf_q6k_sk4_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi3_sk4_gguf_q6k(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const float *x [[buffer(6)]], constant GfQmvMulti3P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_q6k_sk4_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else if (tgid.x < p.tg1) gf_q6k_sk4_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
    else                     gf_q6k_sk4_2r_emit(w2, x, y2, m, p.N2, p.K, tgid.x - p.tg1, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi2_gguf_q6k(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const float *x [[buffer(4)]], constant GfQmvMulti2P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_q6k_4r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, sg, lane);
    else                gf_q6k_4r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, sg, lane);
}

kernel void be_m_qmv_multi3_gguf_q6k(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const float *x [[buffer(6)]], constant GfQmvMulti3P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_q6k_4r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, sg, lane);
    else if (tgid.x < p.tg1) gf_q6k_4r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, sg, lane);
    else                     gf_q6k_4r_emit(w2, x, y2, m, p.N2, p.K, tgid.x - p.tg1, sg, lane);
}

kernel void be_m_gemv_gguf_q5k_sk4(
    device const uint8_t *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint r0 = tgid.x * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N);
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 176ul;
    device const uint8_t *rb0 = w + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float *xr = x + ulong(m) * p.K;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u, sh_lo = grp * 2u, sh_hi = sh_lo + 1u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 32u);
        float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w);
        float sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
        a0 = gf_q5k_blk_mac(rb0 + ulong(b) * 176ul, grp, in_g, sh_lo, sh_hi, xlo, xhi, sxl, sxh, a0);
        if (v1) a1 = gf_q5k_blk_mac(rb1 + ulong(b) * 176ul, grp, in_g, sh_lo, sh_hi, xlo, xhi, sxl, sxh, a1);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) sm[sg] = float2(a0, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        ulong yb = ulong(m) * p.N + r0;
        y[yb + 0u] = tot.x;
        if (v1) y[yb + 1u] = tot.y;
    }
}

kernel void be_m_gemv_gguf_iq4nl_sk4(
    device const uint8_t *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint r0 = tgid.x * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N);
    bool is_nl = (p.bits != 0u);
    uint bpr = p.K >> 5u;
    ulong rstride = ulong(bpr) * 18ul;
    device const uint8_t *rb0 = w + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = sg * 32u + lane; b < bpr; b += 128u) {
        float4 x0 = x4[b * 8u + 0u], x1 = x4[b * 8u + 1u], x2 = x4[b * 8u + 2u], x3 = x4[b * 8u + 3u];
        float4 x4v = x4[b * 8u + 4u], x5 = x4[b * 8u + 5u], x6 = x4[b * 8u + 6u], x7 = x4[b * 8u + 7u];
        #define GF_IQ4_SK4_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 18ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint w0 = gf_rd_u32_p(bp, 2u), w1 = gf_rd_u32_p(bp, 6u), w2 = gf_rd_u32_p(bp, 10u), w3 = gf_rd_u32_p(bp, 14u); \
            float dp = 0.0f; \
            if (is_nl) { \
                dp += dot(float4(kGfIq4Nl[w0&15u], kGfIq4Nl[(w0>>8u)&15u], kGfIq4Nl[(w0>>16u)&15u], kGfIq4Nl[(w0>>24u)&15u]), x0); \
                dp += dot(float4(kGfIq4Nl[w1&15u], kGfIq4Nl[(w1>>8u)&15u], kGfIq4Nl[(w1>>16u)&15u], kGfIq4Nl[(w1>>24u)&15u]), x1); \
                dp += dot(float4(kGfIq4Nl[w2&15u], kGfIq4Nl[(w2>>8u)&15u], kGfIq4Nl[(w2>>16u)&15u], kGfIq4Nl[(w2>>24u)&15u]), x2); \
                dp += dot(float4(kGfIq4Nl[w3&15u], kGfIq4Nl[(w3>>8u)&15u], kGfIq4Nl[(w3>>16u)&15u], kGfIq4Nl[(w3>>24u)&15u]), x3); \
                dp += dot(float4(kGfIq4Nl[(w0>>4u)&15u], kGfIq4Nl[(w0>>12u)&15u], kGfIq4Nl[(w0>>20u)&15u], kGfIq4Nl[(w0>>28u)&15u]), x4v); \
                dp += dot(float4(kGfIq4Nl[(w1>>4u)&15u], kGfIq4Nl[(w1>>12u)&15u], kGfIq4Nl[(w1>>20u)&15u], kGfIq4Nl[(w1>>28u)&15u]), x5); \
                dp += dot(float4(kGfIq4Nl[(w2>>4u)&15u], kGfIq4Nl[(w2>>12u)&15u], kGfIq4Nl[(w2>>20u)&15u], kGfIq4Nl[(w2>>28u)&15u]), x6); \
                dp += dot(float4(kGfIq4Nl[(w3>>4u)&15u], kGfIq4Nl[(w3>>12u)&15u], kGfIq4Nl[(w3>>20u)&15u], kGfIq4Nl[(w3>>28u)&15u]), x7); \
            } else { \
                dp += dot(float4(float(int(w0&15u)-8), float(int((w0>>8u)&15u)-8), float(int((w0>>16u)&15u)-8), float(int((w0>>24u)&15u)-8)), x0); \
                dp += dot(float4(float(int(w1&15u)-8), float(int((w1>>8u)&15u)-8), float(int((w1>>16u)&15u)-8), float(int((w1>>24u)&15u)-8)), x1); \
                dp += dot(float4(float(int(w2&15u)-8), float(int((w2>>8u)&15u)-8), float(int((w2>>16u)&15u)-8), float(int((w2>>24u)&15u)-8)), x2); \
                dp += dot(float4(float(int(w3&15u)-8), float(int((w3>>8u)&15u)-8), float(int((w3>>16u)&15u)-8), float(int((w3>>24u)&15u)-8)), x3); \
                dp += dot(float4(float(int((w0>>4u)&15u)-8), float(int((w0>>12u)&15u)-8), float(int((w0>>20u)&15u)-8), float(int((w0>>28u)&15u)-8)), x4v); \
                dp += dot(float4(float(int((w1>>4u)&15u)-8), float(int((w1>>12u)&15u)-8), float(int((w1>>20u)&15u)-8), float(int((w1>>28u)&15u)-8)), x5); \
                dp += dot(float4(float(int((w2>>4u)&15u)-8), float(int((w2>>12u)&15u)-8), float(int((w2>>20u)&15u)-8), float(int((w2>>28u)&15u)-8)), x6); \
                dp += dot(float4(float(int((w3>>4u)&15u)-8), float(int((w3>>12u)&15u)-8), float(int((w3>>20u)&15u)-8), float(int((w3>>28u)&15u)-8)), x7); \
            } \
            (ACC) = fma(dp, sc, (ACC)); \
        } while (0)
        GF_IQ4_SK4_ROW(rb0, a0);
        if (v1) GF_IQ4_SK4_ROW(rb1, a1);
        #undef GF_IQ4_SK4_ROW
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) sm[sg] = float2(a0, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        ulong yb = ulong(m) * p.N + r0;
        y[yb + 0u] = tot.x;
        if (v1) y[yb + 1u] = tot.y;
    }
}

/* Sprint 42A: Persistent Fused GGUF LM-Head + Warp Top-1 Argmax (Q6_K, Q4_K, Q5_K -> ZERO b_log DRAM traffic!) */
kernel void be_m_lmhead_argmax_gguf_q6k(
    device const uint8_t *w [[buffer(0)]],
    device const float *bias_vec [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *part_val [[buffer(3)]],
    device int *part_idx [[buffer(4)]],
    constant GfLmHeadArgmaxP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.n_splits) return;
    threadgroup float sm_v[4];
    threadgroup int   sm_i[4];
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 210ul;
    uint rows_per_tg = (((p.V + p.n_splits - 1u) / p.n_splits) + 15u) & ~15u;
    uint row_beg = tgid * rows_per_tg;
    uint row_end = min(p.V, row_beg + rows_per_tg);
    device const float4 *x4 = (device const float4 *)x;
    uint hh = lane >> 4u, sp = (lane >> 3u) & 1u, l4 = (lane & 7u) * 4u;
    uint ql_off = hh * 64u + sp * 32u + l4, qh_off = 128u + hh * 32u + l4;
    uint qhs_lo = sp * 2u, qhs_hi = (sp + 2u) * 2u;
    uint sc_lo_i = hh * 8u + sp * 2u + (l4 >> 4u), sc_hi_i = sc_lo_i + 4u;
    uint xoff_lo = hh * 32u + sp * 8u + (lane & 7u);
    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = row_beg + sg * 4u; r0 < row_end; r0 += 16u) {
        bool v1 = (r0 + 1u < row_end), v2 = (r0 + 2u < row_end), v3 = (r0 + 3u < row_end);
        device const uint8_t *rb0 = w + ulong(r0) * rstride;
        device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
        device const uint8_t *rb2 = v2 ? (rb1 + rstride) : rb0;
        device const uint8_t *rb3 = v3 ? (rb2 + rstride) : rb0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            float4 xv_lo = x4[b * 64u + xoff_lo];
            float4 xv_hi = x4[b * 64u + xoff_lo + 16u];
            a0 = gf_q6k_vec_blk_mac(rb0 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a0);
            if (v1) a1 = gf_q6k_vec_blk_mac(rb1 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a1);
            if (v2) a2 = gf_q6k_vec_blk_mac(rb2 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a2);
            if (v3) a3 = gf_q6k_vec_blk_mac(rb3 + ulong(b) * 210ul, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, a3);
        }
        a0 = simd_sum(a0);
        if (v1) a1 = simd_sum(a1);
        if (v2) a2 = simd_sum(a2);
        if (v3) a3 = simd_sum(a3);
        if (lane == 0u) {
            float u0 = gf_lm_post(a0, bias_vec, r0, p);
            if (u0 > bv || (u0 == bv && int(r0) < bi)) { bv = u0; bi = int(r0); }
            if (v1) { float u1 = gf_lm_post(a1, bias_vec, r0 + 1u, p); if (u1 > bv || (u1 == bv && int(r0 + 1u) < bi)) { bv = u1; bi = int(r0 + 1u); } }
            if (v2) { float u2 = gf_lm_post(a2, bias_vec, r0 + 2u, p); if (u2 > bv || (u2 == bv && int(r0 + 2u) < bi)) { bv = u2; bi = int(r0 + 2u); } }
            if (v3) { float u3 = gf_lm_post(a3, bias_vec, r0 + 3u, p); if (u3 > bv || (u3 == bv && int(r0 + 3u) < bi)) { bv = u3; bi = int(r0 + 3u); } }
        }
    }
    if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float tv = sm_v[0]; int ti = sm_i[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sm_v[s] > tv || (sm_v[s] == tv && sm_i[s] < ti)) { tv = sm_v[s]; ti = sm_i[s]; }
        }
        part_val[tgid] = tv;
        part_idx[tgid] = ti;
    }
}

kernel void be_m_lmhead_argmax_gguf_q4k(
    device const uint8_t *w [[buffer(0)]],
    device const float *bias_vec [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *part_val [[buffer(3)]],
    device int *part_idx [[buffer(4)]],
    constant GfLmHeadArgmaxP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.n_splits) return;
    threadgroup float sm_v[4];
    threadgroup int   sm_i[4];
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 144ul;
    uint rows_per_tg = (((p.V + p.n_splits - 1u) / p.n_splits) + 7u) & ~7u;
    uint row_beg = tgid * rows_per_tg;
    uint row_end = min(p.V, row_beg + rows_per_tg);
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u;
    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = row_beg + sg * 2u; r0 < row_end; r0 += 8u) {
        bool v1 = (r0 + 1u < row_end);
        device const uint8_t *rb0 = w + ulong(r0) * rstride;
        device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            uint kb = b * 256u + grp * 64u + in_g;
            float4 xlo = *(device const float4 *)(x + kb);
            float4 xhi = *(device const float4 *)(x + kb + 32u);
            float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w);
            float sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
            a0 = gf_q4k_blk_mac(rb0 + ulong(b) * 144ul, grp, in_g, xlo, xhi, sxl, sxh, a0);
            if (v1) a1 = gf_q4k_blk_mac(rb1 + ulong(b) * 144ul, grp, in_g, xlo, xhi, sxl, sxh, a1);
        }
        a0 = simd_sum(a0);
        if (v1) a1 = simd_sum(a1);
        if (lane == 0u) {
            float u0 = gf_lm_post(a0, bias_vec, r0, p);
            if (u0 > bv || (u0 == bv && int(r0) < bi)) { bv = u0; bi = int(r0); }
            if (v1) { float u1 = gf_lm_post(a1, bias_vec, r0 + 1u, p); if (u1 > bv || (u1 == bv && int(r0 + 1u) < bi)) { bv = u1; bi = int(r0 + 1u); } }
        }
    }
    if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float tv = sm_v[0]; int ti = sm_i[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sm_v[s] > tv || (sm_v[s] == tv && sm_i[s] < ti)) { tv = sm_v[s]; ti = sm_i[s]; }
        }
        part_val[tgid] = tv;
        part_idx[tgid] = ti;
    }
}

kernel void be_m_lmhead_argmax_gguf_q5k(
    device const uint8_t *w [[buffer(0)]],
    device const float *bias_vec [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *part_val [[buffer(3)]],
    device int *part_idx [[buffer(4)]],
    constant GfLmHeadArgmaxP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.n_splits) return;
    threadgroup float sm_v[4];
    threadgroup int   sm_i[4];
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 176ul;
    uint rows_per_tg = (((p.V + p.n_splits - 1u) / p.n_splits) + 7u) & ~7u;
    uint row_beg = tgid * rows_per_tg;
    uint row_end = min(p.V, row_beg + rows_per_tg);
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u, sh_lo = grp * 2u, sh_hi = sh_lo + 1u;
    float bv = -INFINITY;
    int bi = 0;

    for (uint r0 = row_beg + sg * 2u; r0 < row_end; r0 += 8u) {
        bool v1 = (r0 + 1u < row_end);
        device const uint8_t *rb0 = w + ulong(r0) * rstride;
        device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint b = 0u; b < bpr; ++b) {
            uint kb = b * 256u + grp * 64u + in_g;
            float4 xlo = *(device const float4 *)(x + kb);
            float4 xhi = *(device const float4 *)(x + kb + 32u);
            float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w);
            float sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
            a0 = gf_q5k_blk_mac(rb0 + ulong(b) * 176ul, grp, in_g, sh_lo, sh_hi, xlo, xhi, sxl, sxh, a0);
            if (v1) a1 = gf_q5k_blk_mac(rb1 + ulong(b) * 176ul, grp, in_g, sh_lo, sh_hi, xlo, xhi, sxl, sxh, a1);
        }
        a0 = simd_sum(a0);
        if (v1) a1 = simd_sum(a1);
        if (lane == 0u) {
            float u0 = gf_lm_post(a0, bias_vec, r0, p);
            if (u0 > bv || (u0 == bv && int(r0) < bi)) { bv = u0; bi = int(r0); }
            if (v1) { float u1 = gf_lm_post(a1, bias_vec, r0 + 1u, p); if (u1 > bv || (u1 == bv && int(r0 + 1u) < bi)) { bv = u1; bi = int(r0 + 1u); } }
        }
    }
    if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float tv = sm_v[0]; int ti = sm_i[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sm_v[s] > tv || (sm_v[s] == tv && sm_i[s] < ti)) { tv = sm_v[s]; ti = sm_i[s]; }
        }
        part_val[tgid] = tv;
        part_idx[tgid] = ti;
    }
}

kernel void be_m_gemv_gguf_q5k_4r(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 16u + sg * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N), v2 = (r0 + 2u < p.N), v3 = (r0 + 3u < p.N);
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 176ul;
    device const uint8_t *rb0 = w + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const uint8_t *rb2 = v2 ? (rb1 + rstride) : rb0;
    device const uint8_t *rb3 = v3 ? (rb2 + rstride) : rb0;
    device const float *xr = x + ulong(m) * p.K;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u, sh_lo = grp * 2u, sh_hi = sh_lo + 1u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 32u);
        float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w);
        float sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
        #define GF_Q5K_4R(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 176ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
            uint sl, ml, sh, mh; \
            gf_q4k_sc(bp + 4u, sh_lo, sl, ml); \
            gf_q4k_sc(bp + 4u, sh_hi, sh, mh); \
            uint q4 = gf_rd_u32_p(bp, 48u + grp * 32u + in_g); \
            uint h4 = gf_rd_u32_p(bp, 16u + in_g); \
            float4 vlo = float4( \
                float((q4 & 15u) | ((((h4 >> 0u)  >> sh_lo) & 1u) << 4u)), \
                float(((q4 >> 8u)  & 15u) | ((((h4 >> 8u)  >> sh_lo) & 1u) << 4u)), \
                float(((q4 >> 16u) & 15u) | ((((h4 >> 16u) >> sh_lo) & 1u) << 4u)), \
                float(((q4 >> 24u) & 15u) | ((((h4 >> 24u) >> sh_lo) & 1u) << 4u))); \
            float4 vhi = float4( \
                float(((q4 >> 4u)  & 15u) | ((((h4 >> 0u)  >> sh_hi) & 1u) << 4u)), \
                float(((q4 >> 12u) & 15u) | ((((h4 >> 8u)  >> sh_hi) & 1u) << 4u)), \
                float(((q4 >> 20u) & 15u) | ((((h4 >> 16u) >> sh_hi) & 1u) << 4u)), \
                float(((q4 >> 28u) & 15u) | ((((h4 >> 24u) >> sh_hi) & 1u) << 4u))); \
            float d_sl = d * float(sl), ndm_ml = -dm * float(ml); \
            float d_sh = d * float(sh), ndm_mh = -dm * float(mh); \
            (ACC) = fma(d_sl, dot(vlo, xlo), fma(ndm_ml, sxl, fma(d_sh, dot(vhi, xhi), fma(ndm_mh, sxh, (ACC))))); \
        } while (0)
        GF_Q5K_4R(rb0, a0);
        if (v1) GF_Q5K_4R(rb1, a1);
        if (v2) GF_Q5K_4R(rb2, a2);
        if (v3) GF_Q5K_4R(rb3, a3);
        #undef GF_Q5K_4R
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);
    if (lane == 0u) {
        ulong yb = ulong(m) * p.N + r0;
        y[yb + 0u] = a0;
        if (v1) y[yb + 1u] = a1;
        if (v2) y[yb + 2u] = a2;
        if (v3) y[yb + 3u] = a3;
    }
}

/* 2f. Roofline GGUF IQ4_NL & Q4_0 M=1 GEMV (2 rows/SG, 1 block per lane -> 32 blocks/iter = 1024 weights/iter!) */
kernel void be_m_gemv_gguf_iq4nl_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    bool is_nl = (p.bits != 0u);
    uint bpr = p.K >> 5u;
    device const uint8_t *rb0 = w + ulong(r0) * bpr * 18u;
    device const uint8_t *rb1 = v1 ? (w + ulong(r1) * bpr * 18u) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = lane; b < bpr; b += 32u) {
        float4 x0 = x4[b * 8u + 0u], x1 = x4[b * 8u + 1u], x2 = x4[b * 8u + 2u], x3 = x4[b * 8u + 3u];
        float4 x4v = x4[b * 8u + 4u], x5 = x4[b * 8u + 5u], x6 = x4[b * 8u + 6u], x7 = x4[b * 8u + 7u];
        #define GF_IQ4_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 18u; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint w0 = gf_rd_u32(bp, 2u), w1 = gf_rd_u32(bp, 6u), w2 = gf_rd_u32(bp, 10u), w3 = gf_rd_u32(bp, 14u); \
            float dp = 0.0f; \
            if (is_nl) { \
                dp += dot(float4(kGfIq4Nl[w0&15u], kGfIq4Nl[(w0>>8u)&15u], kGfIq4Nl[(w0>>16u)&15u], kGfIq4Nl[(w0>>24u)&15u]), x0); \
                dp += dot(float4(kGfIq4Nl[w1&15u], kGfIq4Nl[(w1>>8u)&15u], kGfIq4Nl[(w1>>16u)&15u], kGfIq4Nl[(w1>>24u)&15u]), x1); \
                dp += dot(float4(kGfIq4Nl[w2&15u], kGfIq4Nl[(w2>>8u)&15u], kGfIq4Nl[(w2>>16u)&15u], kGfIq4Nl[(w2>>24u)&15u]), x2); \
                dp += dot(float4(kGfIq4Nl[w3&15u], kGfIq4Nl[(w3>>8u)&15u], kGfIq4Nl[(w3>>16u)&15u], kGfIq4Nl[(w3>>24u)&15u]), x3); \
                dp += dot(float4(kGfIq4Nl[(w0>>4u)&15u], kGfIq4Nl[(w0>>12u)&15u], kGfIq4Nl[(w0>>20u)&15u], kGfIq4Nl[(w0>>28u)&15u]), x4v); \
                dp += dot(float4(kGfIq4Nl[(w1>>4u)&15u], kGfIq4Nl[(w1>>12u)&15u], kGfIq4Nl[(w1>>20u)&15u], kGfIq4Nl[(w1>>28u)&15u]), x5); \
                dp += dot(float4(kGfIq4Nl[(w2>>4u)&15u], kGfIq4Nl[(w2>>12u)&15u], kGfIq4Nl[(w2>>20u)&15u], kGfIq4Nl[(w2>>28u)&15u]), x6); \
                dp += dot(float4(kGfIq4Nl[(w3>>4u)&15u], kGfIq4Nl[(w3>>12u)&15u], kGfIq4Nl[(w3>>20u)&15u], kGfIq4Nl[(w3>>28u)&15u]), x7); \
            } else { \
                dp += dot(float4(float(int(w0&15u)-8), float(int((w0>>8u)&15u)-8), float(int((w0>>16u)&15u)-8), float(int((w0>>24u)&15u)-8)), x0); \
                dp += dot(float4(float(int(w1&15u)-8), float(int((w1>>8u)&15u)-8), float(int((w1>>16u)&15u)-8), float(int((w1>>24u)&15u)-8)), x1); \
                dp += dot(float4(float(int(w2&15u)-8), float(int((w2>>8u)&15u)-8), float(int((w2>>16u)&15u)-8), float(int((w2>>24u)&15u)-8)), x2); \
                dp += dot(float4(float(int(w3&15u)-8), float(int((w3>>8u)&15u)-8), float(int((w3>>16u)&15u)-8), float(int((w3>>24u)&15u)-8)), x3); \
                dp += dot(float4(float(int((w0>>4u)&15u)-8), float(int((w0>>12u)&15u)-8), float(int((w0>>20u)&15u)-8), float(int((w0>>28u)&15u)-8)), x4v); \
                dp += dot(float4(float(int((w1>>4u)&15u)-8), float(int((w1>>12u)&15u)-8), float(int((w1>>20u)&15u)-8), float(int((w1>>28u)&15u)-8)), x5); \
                dp += dot(float4(float(int((w2>>4u)&15u)-8), float(int((w2>>12u)&15u)-8), float(int((w2>>20u)&15u)-8), float(int((w2>>28u)&15u)-8)), x6); \
                dp += dot(float4(float(int((w3>>4u)&15u)-8), float(int((w3>>12u)&15u)-8), float(int((w3>>20u)&15u)-8), float(int((w3>>28u)&15u)-8)), x7); \
            } \
            (ACC) = fma(dp, sc, (ACC)); \
        } while (0)
        GF_IQ4_ROW(rb0, a0);
        if (v1) GF_IQ4_ROW(rb1, a1);
        #undef GF_IQ4_ROW
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (v1) y[ulong(m) * p.N + r1] = a1;
    }
}

/* 2g. Roofline Block-Level GGUF IQ2_XXS M=1 GEMV (2 KiB sGrid TG LUT + branchless select!) */
__attribute__((always_inline)) inline float gf_iq2xxs_blk_mac(
    device const uint8_t *bp, threadgroup const ulong *sGrid, uint ib32, uint l8,
    float4 xa, float4 xb, float acc)
{
    float d = float(as_type<half>(*(device const packed_uchar2 *)bp));
    uint aux32 = gf_rd_u32_p(bp, 2u + ib32 * 8u + 4u);
    float db = d * (0.5f + float(aux32 >> 28u)) * 0.25f;
    ulong g64 = sGrid[bp[2u + ib32 * 8u + l8]];
    uint sgn = gf_ksigns((aux32 >> (7u * l8)) & 127u);
    float4 ga = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), (uint4(sgn) & uint4(1u, 2u, 4u, 8u)) != uint4(0u));
    float4 gb = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), (uint4(sgn) & uint4(16u, 32u, 64u, 128u)) != uint4(0u));
    return fma(db, dot(ga, xa) + dot(gb, xb), acc);
}

kernel void be_m_gemv_gguf_iq2xxs_fast(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup ulong sGrid[256]; /* 2,048 B -> 4 TGs/core GOLD! */
    sGrid[tid] = iq_gr->iq2xxs[tid];
    sGrid[tid + 128u] = iq_gr->iq2xxs[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    uint bpr = p.K >> 8u;
    device const uint8_t *rb0 = w + ulong(r0) * bpr * 66ul;
    device const uint8_t *rb1 = v1 ? (w + ulong(r1) * bpr * 66ul) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xoff = (b * 256u + ib32 * 32u + l8 * 8u) >> 2u;
        float4 xa = x4[xoff], xb = x4[xoff + 1u];
        a0 = gf_iq2xxs_blk_mac(rb0 + ulong(b) * 66ul, sGrid, ib32, l8, xa, xb, a0);
        if (v1) a1 = gf_iq2xxs_blk_mac(rb1 + ulong(b) * 66ul, sGrid, ib32, l8, xa, xb, a1);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (v1) y[ulong(m) * p.N + r1] = a1;
    }
}

inline void gf_iq2xxs_sk4_2r_emit(
    device const uint8_t *wp, threadgroup const ulong *sGrid, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint tid, uint sg, uint lane, threadgroup float2 *sm)
{
    uint r0 = ltg * 2u;
    if (r0 >= N_out) return;
    bool v1 = (r0 + 1u < N_out);
    uint bpr = K >> 8u;
    ulong rstride = ulong(bpr) * 66ul;
    device const uint8_t *rb0 = wp + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        uint xoff = (b * 256u + ib32 * 32u + l8 * 8u) >> 2u;
        float4 xa = x4[xoff], xb = x4[xoff + 1u];
        a0 = gf_iq2xxs_blk_mac(rb0 + ulong(b) * 66ul, sGrid, ib32, l8, xa, xb, a0);
        if (v1) a1 = gf_iq2xxs_blk_mac(rb1 + ulong(b) * 66ul, sGrid, ib32, l8, xa, xb, a1);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) sm[sg] = float2(a0, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = tot.x;
        if (v1) yp[yb + 1u] = tot.y;
    }
}

kernel void be_m_gemv_gguf_iq2xxs_sk4(
    device const uint8_t *w [[buffer(0)]], device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup ulong sGrid[256];
    threadgroup float2 sm[4];
    sGrid[tid] = iq_gr->iq2xxs[tid];
    sGrid[tid + 128u] = iq_gr->iq2xxs[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint m = tgid.y;
    if (m >= p.M) return;
    gf_iq2xxs_sk4_2r_emit(w, sGrid, x, y, m, p.N, p.K, tgid.x, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi2_sk4_gguf_iq2xxs(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const GfIqGrids *iq_gr [[buffer(4)]], device const float *x [[buffer(5)]],
    constant GfQmvMulti2P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup ulong sGrid[256];
    threadgroup float2 sm[4];
    sGrid[tid] = iq_gr->iq2xxs[tid];
    sGrid[tid + 128u] = iq_gr->iq2xxs[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_iq2xxs_sk4_2r_emit(w0, sGrid, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else                gf_iq2xxs_sk4_2r_emit(w1, sGrid, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi3_sk4_gguf_iq2xxs(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const GfIqGrids *iq_gr [[buffer(6)]], device const float *x [[buffer(7)]],
    constant GfQmvMulti3P &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup ulong sGrid[256];
    threadgroup float2 sm[4];
    sGrid[tid] = iq_gr->iq2xxs[tid];
    sGrid[tid + 128u] = iq_gr->iq2xxs[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_iq2xxs_sk4_2r_emit(w0, sGrid, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else if (tgid.x < p.tg1) gf_iq2xxs_sk4_2r_emit(w1, sGrid, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
    else                     gf_iq2xxs_sk4_2r_emit(w2, sGrid, x, y2, m, p.N2, p.K, tgid.x - p.tg1, tid, sg, lane, sm);
}

/* 2g2. GGUF IQ3_XXS Vectorized Block-Level GEMV (98 B/256, 2 rows/SG, float4 x loads -> 5-10x faster!) */
kernel void be_m_gemv_gguf_iq3xxs_fast(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u, r1 = r0 + 1u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r1 < p.N);
    uint bpr = p.K >> 8u;
    device const uint8_t *rb0 = w + ulong(r0) * bpr * 98u;
    device const uint8_t *rb1 = v1 ? (w + ulong(r1) * bpr * 98u) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xb = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xv0 = x4[xb], xv1 = x4[xb + 1u];
        #define GF_IQ3XXS_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 98u; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint aux = gf_rd_u32(bp, 66u + ib32 * 4u); \
            float db = d * (0.5f * (0.5f + float(aux >> 28u))); \
            uint g0 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u]]; \
            uint g1 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u + 1u]]; \
            uint sgn = gf_ksigns((aux >> (7u * l8)) & 127u); \
            float4 w0 = float4(float(g0 & 255u) * ((sgn & 1u) ? -1.0f : 1.0f), \
                               float((g0 >> 8u) & 255u) * ((sgn & 2u) ? -1.0f : 1.0f), \
                               float((g0 >> 16u) & 255u) * ((sgn & 4u) ? -1.0f : 1.0f), \
                               float(g0 >> 24u) * ((sgn & 8u) ? -1.0f : 1.0f)); \
            float4 w1 = float4(float(g1 & 255u) * ((sgn & 16u) ? -1.0f : 1.0f), \
                               float((g1 >> 8u) & 255u) * ((sgn & 32u) ? -1.0f : 1.0f), \
                               float((g1 >> 16u) & 255u) * ((sgn & 64u) ? -1.0f : 1.0f), \
                               float(g1 >> 24u) * ((sgn & 128u) ? -1.0f : 1.0f)); \
            (ACC) = fma(db, dot(w0, xv0) + dot(w1, xv1), (ACC)); \
        } while (0)
        GF_IQ3XXS_ROW(rb0, a0);
        if (v1) GF_IQ3XXS_ROW(rb1, a1);
        #undef GF_IQ3XXS_ROW
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (v1) y[ulong(m) * p.N + r1] = a1;
    }
}

/* Sprint 42A: 4-SG Split-K IQ3_XXS GEMV with 1 KiB threadgroup sGrid[256] cache (2 rows/TG, 1056 B TG SRAM GOLD!) */
kernel void be_m_gemv_gguf_iq3xxs_sk4(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint sGrid[256];
    threadgroup float2 sm[4];
    sGrid[tid] = iq_gr->iq3xxs[tid];
    sGrid[tid + 128u] = iq_gr->iq3xxs[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = tgid.x * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N);
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 98ul;
    device const uint8_t *rb0 = w + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        uint xb = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xv0 = x4[xb], xv1 = x4[xb + 1u];
        #define GF_IQ3XXS_SK4_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 98ul; \
            float d = float(as_type<half>(*(device const packed_uchar2 *)bp)); \
            uint aux = gf_rd_u32_p(bp, 66u + ib32 * 4u); \
            float db = d * (0.5f * (0.5f + float(aux >> 28u))); \
            uint g0 = sGrid[bp[2u + ib32 * 8u + l8 * 2u]]; \
            uint g1 = sGrid[bp[2u + ib32 * 8u + l8 * 2u + 1u]]; \
            uint sgn = gf_ksigns((aux >> (7u * l8)) & 127u); \
            float4 w0 = select(float4(float(g0 & 255u), float((g0 >> 8u) & 255u), float((g0 >> 16u) & 255u), float(g0 >> 24u)), \
                              -float4(float(g0 & 255u), float((g0 >> 8u) & 255u), float((g0 >> 16u) & 255u), float(g0 >> 24u)), \
                              bool4((sgn & 1u) != 0u, (sgn & 2u) != 0u, (sgn & 4u) != 0u, (sgn & 8u) != 0u)); \
            float4 w1 = select(float4(float(g1 & 255u), float((g1 >> 8u) & 255u), float((g1 >> 16u) & 255u), float(g1 >> 24u)), \
                              -float4(float(g1 & 255u), float((g1 >> 8u) & 255u), float((g1 >> 16u) & 255u), float(g1 >> 24u)), \
                              bool4((sgn & 16u) != 0u, (sgn & 32u) != 0u, (sgn & 64u) != 0u, (sgn & 128u) != 0u)); \
            (ACC) = fma(db, dot(w0, xv0) + dot(w1, xv1), (ACC)); \
        } while (0)
        GF_IQ3XXS_SK4_ROW(rb0, a0);
        if (v1) GF_IQ3XXS_SK4_ROW(rb1, a1);
        #undef GF_IQ3XXS_SK4_ROW
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) sm[sg] = float2(a0, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        ulong yb = ulong(m) * p.N + r0;
        y[yb + 0u] = tot.x;
        if (v1) y[yb + 1u] = tot.y;
    }
}

/* 2g3. Roofline 4-Row/SG GGUF IQ4_XS M=1 GEMV (136 B/256, 4x x reuse, coalesced 128 B burst, 0 B alloca, MaxT=1024!) */
kernel void be_m_gemv_gguf_iq4xs_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 136ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float *xr = x + ulong(m) * p.K;
    uint g = lane >> 2u;
    uint l4 = (lane & 3u) * 4u;
    uint sc_byte = 4u + (g >> 1u);
    uint sc_sh = 4u * (g & 1u);
    uint h_sh = 2u * g;
    uint q_off = 8u + 16u * g + l4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + g * 32u + l4;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 16u);
        a0 = gf_iq4xs_blk_mac(rb0 + ulong(b) * 136ul, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, a0);
        a1 = gf_iq4xs_blk_mac(rb1 + ulong(b) * 136ul, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, a1);
        a2 = gf_iq4xs_blk_mac(rb2 + ulong(b) * 136ul, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, a2);
        a3 = gf_iq4xs_blk_mac(rb3 + ulong(b) * 136ul, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, a3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

inline void gf_iq4xs_sk4_2r_emit(
    device const uint8_t *wp, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint tid, uint sg, uint lane, threadgroup float2 *sm)
{
    uint r0 = ltg * 2u;
    if (r0 >= N_out) return;
    bool v1 = (r0 + 1u < N_out);
    uint bpr = K >> 8u;
    ulong rstride = ulong(bpr) * 136ul;
    device const uint8_t *rb0 = wp + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float *xr = x + ulong(m) * K;
    uint g = lane >> 2u, l4 = (lane & 3u) * 4u;
    uint sc_byte = 4u + (g >> 1u), sc_sh = 4u * (g & 1u), h_sh = 2u * g, q_off = 8u + 16u * g + l4;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        uint kb = b * 256u + g * 32u + l4;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 16u);
        a0 = gf_iq4xs_blk_mac(rb0 + ulong(b) * 136ul, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, a0);
        if (v1) a1 = gf_iq4xs_blk_mac(rb1 + ulong(b) * 136ul, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, a1);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) sm[sg] = float2(a0, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = tot.x;
        if (v1) yp[yb + 1u] = tot.y;
    }
}

inline void gf_iq4xs_2r_emit(
    device const uint8_t *wp, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint sg, uint lane)
{
    uint r0 = ltg * 8u + sg * 2u;
    if (r0 >= N_out) return;
    bool v1 = (r0 + 1u < N_out);
    uint bpr = K >> 8u;
    ulong rstride = ulong(bpr) * 136ul;
    device const uint8_t *rb0 = wp + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float *xr = x + ulong(m) * K;
    uint g = lane >> 2u, l4 = (lane & 3u) * 4u;
    uint sc_byte = 4u + (g >> 1u), sc_sh = 4u * (g & 1u), h_sh = 2u * g, q_off = 8u + 16u * g + l4;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + g * 32u + l4;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 16u);
        a0 = gf_iq4xs_blk_mac(rb0 + ulong(b) * 136ul, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, a0);
        if (v1) a1 = gf_iq4xs_blk_mac(rb1 + ulong(b) * 136ul, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, a1);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) {
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = a0;
        if (v1) yp[yb + 1u] = a1;
    }
}

kernel void be_m_gemv_gguf_iq4xs_sk4(
    device const uint8_t *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    gf_iq4xs_sk4_2r_emit(w, x, y, m, p.N, p.K, tgid.x, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi2_sk4_gguf_iq4xs(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const float *x [[buffer(4)]], constant GfQmvMulti2P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_iq4xs_sk4_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else                gf_iq4xs_sk4_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi3_sk4_gguf_iq4xs(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const float *x [[buffer(6)]], constant GfQmvMulti3P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_iq4xs_sk4_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else if (tgid.x < p.tg1) gf_iq4xs_sk4_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
    else                     gf_iq4xs_sk4_2r_emit(w2, x, y2, m, p.N2, p.K, tgid.x - p.tg1, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi2_gguf_iq4xs(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const float *x [[buffer(4)]], constant GfQmvMulti2P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_iq4xs_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, sg, lane);
    else                gf_iq4xs_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, sg, lane);
}

kernel void be_m_qmv_multi3_gguf_iq4xs(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const float *x [[buffer(6)]], constant GfQmvMulti3P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_iq4xs_2r_emit(w0, x, y0, m, p.N0, p.K, tgid.x, sg, lane);
    else if (tgid.x < p.tg1) gf_iq4xs_2r_emit(w1, x, y1, m, p.N1, p.K, tgid.x - p.tg0, sg, lane);
    else                     gf_iq4xs_2r_emit(w2, x, y2, m, p.N2, p.K, tgid.x - p.tg1, sg, lane);
}

/* 2g3b. Wave 16B Vectorized 4-Row/SG GGUF Decode GEMVs (2 SGs=64t, 8 rows/TG, 4x x reuse, 0 B alloca, MaxT=1024)
 *       Covers ALL remaining GGUF codecs: Q4_1, Q5_0, Q5_1, IQ3_S, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, TQ1_0, TQ2_0. */

kernel void be_m_gemv_gguf_q4_1_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 5u;
    ulong row_bytes = ulong(bpr) * 20ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = lane; b < bpr; b += 32u) {
        float4 x0 = x4[b * 8u + 0u], x1 = x4[b * 8u + 1u], x2 = x4[b * 8u + 2u], x3 = x4[b * 8u + 3u];
        float4 x4v = x4[b * 8u + 4u], x5 = x4[b * 8u + 5u], x6 = x4[b * 8u + 6u], x7 = x4[b * 8u + 7u];
        float4 sx4 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        float sx = (sx4.x + sx4.y) + (sx4.z + sx4.w);
        #define GF_Q41_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 20ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            float mn = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
            uint w0 = gf_rd_u32(bp, 4u), w1 = gf_rd_u32(bp, 8u), w2 = gf_rd_u32(bp, 12u), w3 = gf_rd_u32(bp, 16u); \
            float dp = dot(float4(float(w0 & 15u), float((w0 >> 8u) & 15u), float((w0 >> 16u) & 15u), float((w0 >> 24u) & 15u)), x0) \
                     + dot(float4(float(w1 & 15u), float((w1 >> 8u) & 15u), float((w1 >> 16u) & 15u), float((w1 >> 24u) & 15u)), x1) \
                     + dot(float4(float(w2 & 15u), float((w2 >> 8u) & 15u), float((w2 >> 16u) & 15u), float((w2 >> 24u) & 15u)), x2) \
                     + dot(float4(float(w3 & 15u), float((w3 >> 8u) & 15u), float((w3 >> 16u) & 15u), float((w3 >> 24u) & 15u)), x3) \
                     + dot(float4(float((w0 >> 4u) & 15u), float((w0 >> 12u) & 15u), float((w0 >> 20u) & 15u), float((w0 >> 28u) & 15u)), x4v) \
                     + dot(float4(float((w1 >> 4u) & 15u), float((w1 >> 12u) & 15u), float((w1 >> 20u) & 15u), float((w1 >> 28u) & 15u)), x5) \
                     + dot(float4(float((w2 >> 4u) & 15u), float((w2 >> 12u) & 15u), float((w2 >> 20u) & 15u), float((w2 >> 28u) & 15u)), x6) \
                     + dot(float4(float((w3 >> 4u) & 15u), float((w3 >> 12u) & 15u), float((w3 >> 20u) & 15u), float((w3 >> 28u) & 15u)), x7); \
            (ACC) = fma(dp, sc, fma(sx, mn, (ACC))); \
        } while (0)
        GF_Q41_ROW(rb0, a0);
        GF_Q41_ROW(rb1, a1);
        GF_Q41_ROW(rb2, a2);
        GF_Q41_ROW(rb3, a3);
        #undef GF_Q41_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_q5_0_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 5u;
    ulong row_bytes = ulong(bpr) * 22ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = lane; b < bpr; b += 32u) {
        float4 x0 = x4[b * 8u + 0u], x1 = x4[b * 8u + 1u], x2 = x4[b * 8u + 2u], x3 = x4[b * 8u + 3u];
        float4 x4v = x4[b * 8u + 4u], x5 = x4[b * 8u + 5u], x6 = x4[b * 8u + 6u], x7 = x4[b * 8u + 7u];
        float4 sx4 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        float sx = (sx4.x + sx4.y) + (sx4.z + sx4.w);
        #define GF_Q50_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 22ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint qh = gf_rd_u32(bp, 2u); \
            uint w0 = gf_rd_u32(bp, 6u), w1 = gf_rd_u32(bp, 10u), w2 = gf_rd_u32(bp, 14u), w3 = gf_rd_u32(bp, 18u); \
            float dp = dot(float4(float((w0 & 15u) | (((qh >> 0u) & 1u) << 4u)), float(((w0 >> 8u) & 15u) | (((qh >> 1u) & 1u) << 4u)), \
                                  float(((w0 >> 16u) & 15u) | (((qh >> 2u) & 1u) << 4u)), float(((w0 >> 24u) & 15u) | (((qh >> 3u) & 1u) << 4u))), x0) \
                     + dot(float4(float((w1 & 15u) | (((qh >> 4u) & 1u) << 4u)), float(((w1 >> 8u) & 15u) | (((qh >> 5u) & 1u) << 4u)), \
                                  float(((w1 >> 16u) & 15u) | (((qh >> 6u) & 1u) << 4u)), float(((w1 >> 24u) & 15u) | (((qh >> 7u) & 1u) << 4u))), x1) \
                     + dot(float4(float((w2 & 15u) | (((qh >> 8u) & 1u) << 4u)), float(((w2 >> 8u) & 15u) | (((qh >> 9u) & 1u) << 4u)), \
                                  float(((w2 >> 16u) & 15u) | (((qh >> 10u) & 1u) << 4u)), float(((w2 >> 24u) & 15u) | (((qh >> 11u) & 1u) << 4u))), x2) \
                     + dot(float4(float((w3 & 15u) | (((qh >> 12u) & 1u) << 4u)), float(((w3 >> 8u) & 15u) | (((qh >> 13u) & 1u) << 4u)), \
                                  float(((w3 >> 16u) & 15u) | (((qh >> 14u) & 1u) << 4u)), float(((w3 >> 24u) & 15u) | (((qh >> 15u) & 1u) << 4u))), x3) \
                     + dot(float4(float(((w0 >> 4u) & 15u) | (((qh >> 16u) & 1u) << 4u)), float(((w0 >> 12u) & 15u) | (((qh >> 17u) & 1u) << 4u)), \
                                  float(((w0 >> 20u) & 15u) | (((qh >> 18u) & 1u) << 4u)), float(((w0 >> 28u) & 15u) | (((qh >> 19u) & 1u) << 4u))), x4v) \
                     + dot(float4(float(((w1 >> 4u) & 15u) | (((qh >> 20u) & 1u) << 4u)), float(((w1 >> 12u) & 15u) | (((qh >> 21u) & 1u) << 4u)), \
                                  float(((w1 >> 20u) & 15u) | (((qh >> 22u) & 1u) << 4u)), float(((w1 >> 28u) & 15u) | (((qh >> 23u) & 1u) << 4u))), x5) \
                     + dot(float4(float(((w2 >> 4u) & 15u) | (((qh >> 24u) & 1u) << 4u)), float(((w2 >> 12u) & 15u) | (((qh >> 25u) & 1u) << 4u)), \
                                  float(((w2 >> 20u) & 15u) | (((qh >> 26u) & 1u) << 4u)), float(((w2 >> 28u) & 15u) | (((qh >> 27u) & 1u) << 4u))), x6) \
                     + dot(float4(float(((w3 >> 4u) & 15u) | (((qh >> 28u) & 1u) << 4u)), float(((w3 >> 12u) & 15u) | (((qh >> 29u) & 1u) << 4u)), \
                                  float(((w3 >> 20u) & 15u) | (((qh >> 30u) & 1u) << 4u)), float(((w3 >> 28u) & 15u) | (((qh >> 31u) & 1u) << 4u))), x7); \
            (ACC) = fma(dp - 16.0f * sx, sc, (ACC)); \
        } while (0)
        GF_Q50_ROW(rb0, a0);
        GF_Q50_ROW(rb1, a1);
        GF_Q50_ROW(rb2, a2);
        GF_Q50_ROW(rb3, a3);
        #undef GF_Q50_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_q5_1_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 5u;
    ulong row_bytes = ulong(bpr) * 24ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = lane; b < bpr; b += 32u) {
        float4 x0 = x4[b * 8u + 0u], x1 = x4[b * 8u + 1u], x2 = x4[b * 8u + 2u], x3 = x4[b * 8u + 3u];
        float4 x4v = x4[b * 8u + 4u], x5 = x4[b * 8u + 5u], x6 = x4[b * 8u + 6u], x7 = x4[b * 8u + 7u];
        float4 sx4 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        float sx = (sx4.x + sx4.y) + (sx4.z + sx4.w);
        #define GF_Q51_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 24ul; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            float mn = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
            uint qh = gf_rd_u32(bp, 4u); \
            uint w0 = gf_rd_u32(bp, 8u), w1 = gf_rd_u32(bp, 12u), w2 = gf_rd_u32(bp, 16u), w3 = gf_rd_u32(bp, 20u); \
            float dp = dot(float4(float((w0 & 15u) | (((qh >> 0u) & 1u) << 4u)), float(((w0 >> 8u) & 15u) | (((qh >> 1u) & 1u) << 4u)), \
                                  float(((w0 >> 16u) & 15u) | (((qh >> 2u) & 1u) << 4u)), float(((w0 >> 24u) & 15u) | (((qh >> 3u) & 1u) << 4u))), x0) \
                     + dot(float4(float((w1 & 15u) | (((qh >> 4u) & 1u) << 4u)), float(((w1 >> 8u) & 15u) | (((qh >> 5u) & 1u) << 4u)), \
                                  float(((w1 >> 16u) & 15u) | (((qh >> 6u) & 1u) << 4u)), float(((w1 >> 24u) & 15u) | (((qh >> 7u) & 1u) << 4u))), x1) \
                     + dot(float4(float((w2 & 15u) | (((qh >> 8u) & 1u) << 4u)), float(((w2 >> 8u) & 15u) | (((qh >> 9u) & 1u) << 4u)), \
                                  float(((w2 >> 16u) & 15u) | (((qh >> 10u) & 1u) << 4u)), float(((w2 >> 24u) & 15u) | (((qh >> 11u) & 1u) << 4u))), x2) \
                     + dot(float4(float((w3 & 15u) | (((qh >> 12u) & 1u) << 4u)), float(((w3 >> 8u) & 15u) | (((qh >> 13u) & 1u) << 4u)), \
                                  float(((w3 >> 16u) & 15u) | (((qh >> 14u) & 1u) << 4u)), float(((w3 >> 24u) & 15u) | (((qh >> 15u) & 1u) << 4u))), x3) \
                     + dot(float4(float(((w0 >> 4u) & 15u) | (((qh >> 16u) & 1u) << 4u)), float(((w0 >> 12u) & 15u) | (((qh >> 17u) & 1u) << 4u)), \
                                  float(((w0 >> 20u) & 15u) | (((qh >> 18u) & 1u) << 4u)), float(((w0 >> 28u) & 15u) | (((qh >> 19u) & 1u) << 4u))), x4v) \
                     + dot(float4(float(((w1 >> 4u) & 15u) | (((qh >> 20u) & 1u) << 4u)), float(((w1 >> 12u) & 15u) | (((qh >> 21u) & 1u) << 4u)), \
                                  float(((w1 >> 20u) & 15u) | (((qh >> 22u) & 1u) << 4u)), float(((w1 >> 28u) & 15u) | (((qh >> 23u) & 1u) << 4u))), x5) \
                     + dot(float4(float(((w2 >> 4u) & 15u) | (((qh >> 24u) & 1u) << 4u)), float(((w2 >> 12u) & 15u) | (((qh >> 25u) & 1u) << 4u)), \
                                  float(((w2 >> 20u) & 15u) | (((qh >> 26u) & 1u) << 4u)), float(((w2 >> 28u) & 15u) | (((qh >> 27u) & 1u) << 4u))), x6) \
                     + dot(float4(float(((w3 >> 4u) & 15u) | (((qh >> 28u) & 1u) << 4u)), float(((w3 >> 12u) & 15u) | (((qh >> 29u) & 1u) << 4u)), \
                                  float(((w3 >> 20u) & 15u) | (((qh >> 30u) & 1u) << 4u)), float(((w3 >> 28u) & 15u) | (((qh >> 31u) & 1u) << 4u))), x7); \
            (ACC) = fma(dp, sc, fma(sx, mn, (ACC))); \
        } while (0)
        GF_Q51_ROW(rb0, a0);
        GF_Q51_ROW(rb1, a1);
        GF_Q51_ROW(rb2, a2);
        GF_Q51_ROW(rb3, a3);
        #undef GF_Q51_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

/* Sprint 48A: Universal M1-M5 IQ3_S Block MAC (2 KiB L1-resident iq3s LUT, 32 B GOLD TG SRAM, branchless select!) */
__attribute__((always_inline)) inline float gf_iq3s_blk_mac(
    device const uint8_t *bp, device const uint *grid,
    uint ib32, uint l8, uint sc_byte, uint sc_sh, uint q_off, uint s_off,
    float4 xa, float4 xb4, float acc)
{
    float d = float(as_type<half>(*(device const packed_uchar2 *)bp));
    uint sc = (bp[sc_byte] >> sc_sh) & 15u;
    uint qh = bp[66u + ib32];
    packed_uchar2 qq = *(device const packed_uchar2 *)(bp + q_off);
    uint i0 = uint(qq.x) | (((qh >> (2u * l8)) & 1u) << 8u);
    uint i1 = uint(qq.y) | (((qh >> (2u * l8 + 1u)) & 1u) << 8u);
    uint g0 = grid[i0], g1 = grid[i1];
    uint sgn = bp[s_off];
    float4 w0 = float4(as_type<uchar4>(g0)) * select(float4(1.0f), float4(-1.0f), (uint4(sgn) & uint4(1u, 2u, 4u, 8u)) != uint4(0u));
    float4 w1 = float4(as_type<uchar4>(g1)) * select(float4(1.0f), float4(-1.0f), (uint4(sgn) & uint4(16u, 32u, 64u, 128u)) != uint4(0u));
    return fma(d * float(1u + 2u * sc), dot(w0, xa) + dot(w1, xb4), acc);
}

inline void gf_iq3s_sk4_2r_emit(
    device const uint8_t *wp, device const uint *grid, device const float *x, device float *yp,
    uint m, uint N_out, uint K, uint ltg, uint tid, uint sg, uint lane, threadgroup float2 *sm)
{
    uint r0 = ltg * 2u;
    if (r0 >= N_out) return;
    bool v1 = (r0 + 1u < N_out);
    uint bpr = K >> 8u;
    ulong rstride = ulong(bpr) * 110ul;
    device const uint8_t *rb0 = wp + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    uint sc_byte = 106u + (ib32 >> 1u), sc_sh = 4u * (ib32 & 1u);
    uint q_off = 2u + 8u * ib32 + 2u * l8;
    uint s_off = 74u + 4u * ib32 + l8;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
        a0 = gf_iq3s_blk_mac(rb0 + ulong(b) * 110ul, grid, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, a0);
        if (v1) a1 = gf_iq3s_blk_mac(rb1 + ulong(b) * 110ul, grid, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, a1);
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) sm[sg] = float2(a0, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        ulong yb = ulong(m) * N_out + r0;
        yp[yb + 0u] = tot.x;
        if (v1) yp[yb + 1u] = tot.y;
    }
}

kernel void be_m_gemv_gguf_iq3s_sk4(
    device const uint8_t *w [[buffer(0)]], device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4]; /* 32 B -> 4 TGs/core GOLD! */
    uint m = tgid.y;
    if (m >= p.M) return;
    gf_iq3s_sk4_2r_emit(w, iq_gr->iq3s, x, y, m, p.N, p.K, tgid.x, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi2_sk4_gguf_iq3s(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const GfIqGrids *iq_gr [[buffer(4)]], device const float *x [[buffer(5)]],
    constant GfQmvMulti2P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4]; /* 32 B -> 4 TGs/core GOLD! */
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0) gf_iq3s_sk4_2r_emit(w0, iq_gr->iq3s, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else                gf_iq3s_sk4_2r_emit(w1, iq_gr->iq3s, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
}

kernel void be_m_qmv_multi3_sk4_gguf_iq3s(
    device const uint8_t *w0 [[buffer(0)]], device float *y0 [[buffer(1)]],
    device const uint8_t *w1 [[buffer(2)]], device float *y1 [[buffer(3)]],
    device const uint8_t *w2 [[buffer(4)]], device float *y2 [[buffer(5)]],
    device const GfIqGrids *iq_gr [[buffer(6)]], device const float *x [[buffer(7)]],
    constant GfQmvMulti3P &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4]; /* 32 B -> 4 TGs/core GOLD! */
    uint m = tgid.y;
    if (m >= p.M) return;
    if (tgid.x < p.tg0)      gf_iq3s_sk4_2r_emit(w0, iq_gr->iq3s, x, y0, m, p.N0, p.K, tgid.x, tid, sg, lane, sm);
    else if (tgid.x < p.tg1) gf_iq3s_sk4_2r_emit(w1, iq_gr->iq3s, x, y1, m, p.N1, p.K, tgid.x - p.tg0, tid, sg, lane, sm);
    else                     gf_iq3s_sk4_2r_emit(w2, iq_gr->iq3s, x, y2, m, p.N2, p.K, tgid.x - p.tg1, tid, sg, lane, sm);
}

kernel void be_m_gemv_gguf_iq3s_fast(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 110ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    uint sc_byte = 106u + (ib32 >> 1u), sc_sh = 4u * (ib32 & 1u);
    uint q_off = 2u + 8u * ib32 + 2u * l8;
    uint s_off = 74u + 4u * ib32 + l8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
        a0 = gf_iq3s_blk_mac(rb0 + ulong(b) * 110ul, iq_gr->iq3s, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, a0);
        a1 = gf_iq3s_blk_mac(rb1 + ulong(b) * 110ul, iq_gr->iq3s, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, a1);
        a2 = gf_iq3s_blk_mac(rb2 + ulong(b) * 110ul, iq_gr->iq3s, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, a2);
        a3 = gf_iq3s_blk_mac(rb3 + ulong(b) * 110ul, iq_gr->iq3s, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, a3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_iq2xs_fast(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 74ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    uint q_off = 2u + 8u * ib32 + 2u * l8;
    uint ls_sh = 4u * (l8 >> 1u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
        #define GF_IQ2XS_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 74ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint q = gf_rd_u16(bp, q_off); \
            uint ls = (bp[66u + ib32] >> ls_sh) & 15u; \
            ulong g64 = iq_gr->iq2xs[q & 511u]; \
            uint sgn = gf_ksigns(q >> 9u); \
            float4 w0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u)); \
            float4 w1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u)); \
            (ACC) = fma(d * (0.25f * (0.5f + float(ls))), dot(w0, xa) + dot(w1, xb4), (ACC)); \
        } while (0)
        GF_IQ2XS_ROW(rb0, a0);
        GF_IQ2XS_ROW(rb1, a1);
        GF_IQ2XS_ROW(rb2, a2);
        GF_IQ2XS_ROW(rb3, a3);
        #undef GF_IQ2XS_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_iq2s_fast(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 82ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    uint q_off = 2u + 4u * ib32 + l8;
    uint s_off = 34u + 4u * ib32 + l8;
    uint ls_sh = 4u * (l8 >> 1u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
        #define GF_IQ2S_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 82ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint idx = uint(bp[q_off]) | (((uint(bp[66u + ib32]) >> (2u * l8)) & 3u) << 8u); \
            uint ls = (bp[74u + ib32] >> ls_sh) & 15u; \
            ulong g64 = iq_gr->iq2s[idx]; \
            uint sgn = bp[s_off]; \
            float4 w0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u)); \
            float4 w1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u)); \
            (ACC) = fma(d * (0.25f * (0.5f + float(ls))), dot(w0, xa) + dot(w1, xb4), (ACC)); \
        } while (0)
        GF_IQ2S_ROW(rb0, a0);
        GF_IQ2S_ROW(rb1, a1);
        GF_IQ2S_ROW(rb2, a2);
        GF_IQ2S_ROW(rb3, a3);
        #undef GF_IQ2S_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_iq1s_fast(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 50ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    uint q_off = 2u + 4u * ib32 + l8;
    uint qh_off = 34u + 2u * ib32;
    uint qh_sh = 3u * l8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
        float4 s4 = xa + xb4;
        float sx = (s4.x + s4.y) + (s4.z + s4.w);
        #define GF_IQ1S_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 50ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint qh = gf_rd_u16(bp, qh_off); \
            uint idx = uint(bp[q_off]) | (((qh >> qh_sh) & 7u) << 8u); \
            float db = d * float(2u * ((qh >> 12u) & 7u) + 1u); \
            float delta = (qh & 0x8000u) ? -0.125f : 0.125f; \
            ulong g64 = iq_gr->iq1s[idx]; \
            float4 w0 = float4(as_type<char4>(uint(g64))); \
            float4 w1 = float4(as_type<char4>(uint(g64 >> 32u))); \
            (ACC) = fma(db, fma(delta, sx, dot(w0, xa) + dot(w1, xb4)), (ACC)); \
        } while (0)
        GF_IQ1S_ROW(rb0, a0);
        GF_IQ1S_ROW(rb1, a1);
        GF_IQ1S_ROW(rb2, a2);
        GF_IQ1S_ROW(rb3, a3);
        #undef GF_IQ1S_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_iq1m_fast(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 56ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    uint q_off = 4u * ib32 + l8;
    uint qh_off = 32u + 2u * ib32 + (l8 >> 1u);
    uint sh4 = 4u * (l8 & 1u);
    uint sc_w = ib32 >> 1u;
    uint sc_sh = 6u * (ib32 & 1u) + 3u * (l8 >> 1u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
        float4 s4 = xa + xb4;
        float sx = (s4.x + s4.y) + (s4.z + s4.w);
        #define GF_IQ1M_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 56ul; \
            ushort4 sv = *(device const packed_ushort4 *)(bp + 48u); \
            float d = gf_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) | \
                                       ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u))); \
            uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w))); \
            uint qh = bp[qh_off]; \
            uint idx = uint(bp[q_off]) | (((qh >> sh4) & 7u) << 8u); \
            uint sc = (sw >> sc_sh) & 7u; \
            float db = d * float(2u * sc + 1u); \
            float delta = (qh & (8u << sh4)) ? -0.125f : 0.125f; \
            ulong g64 = iq_gr->iq1s[idx]; \
            float4 w0 = float4(as_type<char4>(uint(g64))); \
            float4 w1 = float4(as_type<char4>(uint(g64 >> 32u))); \
            (ACC) = fma(db, fma(delta, sx, dot(w0, xa) + dot(w1, xb4)), (ACC)); \
        } while (0)
        GF_IQ1M_ROW(rb0, a0);
        GF_IQ1M_ROW(rb1, a1);
        GF_IQ1M_ROW(rb2, a2);
        GF_IQ1M_ROW(rb3, a3);
        #undef GF_IQ1M_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_tq1_0_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 54ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint g4 = (lane & 7u) * 4u;
    uint ch0 = lane >> 3u;
    uint p3_ch0 = (ch0 == 0u) ? 1u : ((ch0 == 1u) ? 3u : ((ch0 == 2u) ? 9u : 27u));
    uint xoff2 = (lane < 8u) ? (32u + lane) : ((lane < 28u) ? (40u + (lane - 8u)) : (60u + (lane - 28u)));
    uint b2_off = (lane < 8u) ? (lane * 4u) : ((lane < 28u) ? (32u + ((lane - 8u) & 3u) * 4u) : 48u);
    uint p2_idx = (lane < 8u) ? 4u : ((lane < 28u) ? ((lane - 8u) >> 2u) : (lane - 28u));
    uint p3_ch2 = (p2_idx == 0u) ? 1u : ((p2_idx == 1u) ? 3u : ((p2_idx == 2u) ? 9u : ((p2_idx == 3u) ? 27u : 81u)));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv0 = x4[b * 64u + ch0 * 8u + (lane & 7u)];
        float4 xv1 = x4[b * 64u + xoff2];
        #define GF_TQ10_DEC4(U32, P3) float4( \
            float(int((3u * (((U32) & 255u) * (P3) & 255u)) >> 8u) - 1), \
            float(int((3u * ((((U32) >> 8u) & 255u) * (P3) & 255u)) >> 8u) - 1), \
            float(int((3u * ((((U32) >> 16u) & 255u) * (P3) & 255u)) >> 8u) - 1), \
            float(int((3u * ((((U32) >> 24u) & 255u) * (P3) & 255u)) >> 8u) - 1))
        #define GF_TQ10_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 54ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 52u))); \
            uint w0 = gf_rd_u32(bp, g4); \
            uint w1 = gf_rd_u32(bp, b2_off); \
            (ACC) = fma(dot(GF_TQ10_DEC4(w0, p3_ch0), xv0) + dot(GF_TQ10_DEC4(w1, p3_ch2), xv1), d, (ACC)); \
        } while (0)
        GF_TQ10_ROW(rb0, a0);
        GF_TQ10_ROW(rb1, a1);
        GF_TQ10_ROW(rb2, a2);
        GF_TQ10_ROW(rb3, a3);
        #undef GF_TQ10_ROW
        #undef GF_TQ10_DEC4
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_tq1_0_sk4(
    device const uint8_t *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4];
    uint r0 = tgid.x * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N);
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 54ul;
    device const uint8_t *rb0 = w + ulong(r0) * rstride;
    device const uint8_t *rb1 = v1 ? (rb0 + rstride) : rb0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint g4 = (lane & 7u) * 4u, ch0 = lane >> 3u;
    uint p3_ch0 = (ch0 == 0u) ? 1u : ((ch0 == 1u) ? 3u : ((ch0 == 2u) ? 9u : 27u));
    uint xoff2 = (lane < 8u) ? (32u + lane) : ((lane < 28u) ? (40u + (lane - 8u)) : (60u + (lane - 28u)));
    uint b2_off = (lane < 8u) ? (lane * 4u) : ((lane < 28u) ? (32u + ((lane - 8u) & 3u) * 4u) : 48u);
    uint p2_idx = (lane < 8u) ? 4u : ((lane < 28u) ? ((lane - 8u) >> 2u) : (lane - 28u));
    uint p3_ch2 = (p2_idx == 0u) ? 1u : ((p2_idx == 1u) ? 3u : ((p2_idx == 2u) ? 9u : ((p2_idx == 3u) ? 27u : 81u)));
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        float4 xv0 = x4[b * 64u + ch0 * 8u + (lane & 7u)];
        float4 xv1 = x4[b * 64u + xoff2];
        #define GF_TQ10_SK4_DEC4(U32, P3) float4( \
            float(int((3u * (((U32) & 255u) * (P3) & 255u)) >> 8u) - 1), \
            float(int((3u * ((((U32) >> 8u) & 255u) * (P3) & 255u)) >> 8u) - 1), \
            float(int((3u * ((((U32) >> 16u) & 255u) * (P3) & 255u)) >> 8u) - 1), \
            float(int((3u * ((((U32) >> 24u) & 255u) * (P3) & 255u)) >> 8u) - 1))
        #define GF_TQ10_SK4_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 54ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 52u))); \
            uint w0 = gf_rd_u32_p(bp, g4); \
            uint w1 = gf_rd_u32_p(bp, b2_off); \
            (ACC) = fma(dot(GF_TQ10_SK4_DEC4(w0, p3_ch0), xv0) + dot(GF_TQ10_SK4_DEC4(w1, p3_ch2), xv1), d, (ACC)); \
        } while (0)
        GF_TQ10_SK4_ROW(rb0, a0);
        if (v1) GF_TQ10_SK4_ROW(rb1, a1);
        #undef GF_TQ10_SK4_ROW
        #undef GF_TQ10_SK4_DEC4
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) sm[sg] = float2(a0, a1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        ulong yb = ulong(m) * p.N + r0;
        y[yb + 0u] = tot.x;
        if (v1) y[yb + 1u] = tot.y;
    }
}

kernel void be_m_gemv_gguf_tq2_0_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 66ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint hh = lane >> 4u;
    uint sh_base = ((lane >> 3u) & 1u) * 4u;
    uint l4 = (lane & 7u) * 4u;
    uint xoff0 = hh * 32u + ((lane >> 3u) & 1u) * 16u + (lane & 7u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv0 = x4[b * 64u + xoff0];
        float4 xv1 = x4[b * 64u + xoff0 + 8u];
        #define GF_TQ20_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 66ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 64u))); \
            uint q4 = gf_rd_u32(bp, hh * 32u + l4); \
            float4 w0 = float4(float(int(((q4 >> (0u + sh_base)) & 3u)) - 1), float(int(((q4 >> (8u + sh_base)) & 3u)) - 1), \
                               float(int(((q4 >> (16u + sh_base)) & 3u)) - 1), float(int(((q4 >> (24u + sh_base)) & 3u)) - 1)); \
            float4 w1 = float4(float(int(((q4 >> (2u + sh_base)) & 3u)) - 1), float(int(((q4 >> (10u + sh_base)) & 3u)) - 1), \
                               float(int(((q4 >> (18u + sh_base)) & 3u)) - 1), float(int(((q4 >> (26u + sh_base)) & 3u)) - 1)); \
            (ACC) = fma(dot(w0, xv0) + dot(w1, xv1), d, (ACC)); \
        } while (0)
        GF_TQ20_ROW(rb0, a0);
        GF_TQ20_ROW(rb1, a1);
        GF_TQ20_ROW(rb2, a2);
        GF_TQ20_ROW(rb3, a3);
        #undef GF_TQ20_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

/* 2g3c. Vectorized 4-Row/SG GGUF MXFP4 (gt=39), Q2_K, Q3_K, Q5_K Decode GEMVs
 *       (2 SGs=64t, 8 rows/TG, 4x x reuse, 16B float4/packed_uint4 loads, 0 B alloca, 0 BC, GOLD!) */
kernel void be_m_gemv_gguf_mxfp4_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 5u;
    ulong row_bytes = ulong(bpr) * 17ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = lane; b < bpr; b += 32u) {
        float4 x0 = x4[b * 8u + 0u], x1 = x4[b * 8u + 1u], x2 = x4[b * 8u + 2u], x3 = x4[b * 8u + 3u];
        float4 x4v = x4[b * 8u + 4u], x5 = x4[b * 8u + 5u], x6 = x4[b * 8u + 6u], x7 = x4[b * 8u + 7u];
        #define GF_MXFP4_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 17ul; \
            float sc = gf_ue8m0(bp[0]); \
            uint qx = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u)); \
            uint qy = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u)); \
            uint qz = as_type<uint>(*(device const packed_uchar4 *)(bp + 9u)); \
            uint qw = as_type<uint>(*(device const packed_uchar4 *)(bp + 13u)); \
            float dp = dot(gf_e2m1_lo4_to_f4(qx), x0) + dot(gf_e2m1_lo4_to_f4(qy), x1) \
                     + dot(gf_e2m1_lo4_to_f4(qz), x2) + dot(gf_e2m1_lo4_to_f4(qw), x3) \
                     + dot(gf_e2m1_hi4_to_f4(qx), x4v) + dot(gf_e2m1_hi4_to_f4(qy), x5) \
                     + dot(gf_e2m1_hi4_to_f4(qz), x6) + dot(gf_e2m1_hi4_to_f4(qw), x7); \
            (ACC) = fma(dp, sc, (ACC)); \
        } while (0)
        GF_MXFP4_ROW(rb0, a0);
        GF_MXFP4_ROW(rb1, a1);
        GF_MXFP4_ROW(rb2, a2);
        GF_MXFP4_ROW(rb3, a3);
        #undef GF_MXFP4_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_q2k_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 84ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint g = lane >> 4u;
    uint s0 = ((lane >> 3u) & 1u) * 2u;
    uint l4 = (lane & 7u) * 4u;
    uint q_off = 16u + g * 32u + l4;
    uint qsh0 = 2u * s0, qsh1 = qsh0 + 2u;
    uint sc_i0 = g * 8u + s0 * 2u + (l4 >> 4u);
    uint sc_i1 = sc_i0 + 2u;
    uint xoff0 = g * 32u + s0 * 8u + (lane & 7u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv0 = x4[b * 64u + xoff0];
        float4 xv1 = x4[b * 64u + xoff0 + 8u];
        float sx0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
        float sx1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);
        #define GF_Q2K_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 84ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 80u))); \
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 82u))); \
            uint8_t scb0 = bp[sc_i0], scb1 = bp[sc_i1]; \
            uint q4 = gf_rd_u32_p(bp, q_off); \
            float4 w0 = float4(float((q4 >> (0u + qsh0)) & 3u), float((q4 >> (8u + qsh0)) & 3u), \
                               float((q4 >> (16u + qsh0)) & 3u), float((q4 >> (24u + qsh0)) & 3u)); \
            float4 w1 = float4(float((q4 >> (0u + qsh1)) & 3u), float((q4 >> (8u + qsh1)) & 3u), \
                               float((q4 >> (16u + qsh1)) & 3u), float((q4 >> (24u + qsh1)) & 3u)); \
            float sp = fma(float(scb0 & 15u), dot(w0, xv0), float(scb1 & 15u) * dot(w1, xv1)); \
            float sm = fma(float(scb0 >> 4u), sx0, float(scb1 >> 4u) * sx1); \
            (ACC) = fma(d, sp, fma(-dm, sm, (ACC))); \
        } while (0)
        GF_Q2K_ROW(rb0, a0);
        GF_Q2K_ROW(rb1, a1);
        GF_Q2K_ROW(rb2, a2);
        GF_Q2K_ROW(rb3, a3);
        #undef GF_Q2K_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_q3k_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 110ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint g = lane >> 4u;
    uint s0 = ((lane >> 3u) & 1u) * 2u;
    uint l4 = (lane & 7u) * 4u;
    uint q_off = 32u + g * 32u + l4;
    uint qsh0 = 2u * s0, qsh1 = qsh0 + 2u;
    uint hsh0 = 4u * g + s0, hsh1 = hsh0 + 1u;
    uint sc_i0 = g * 8u + s0 * 2u + (l4 >> 4u);
    uint sc_i1 = sc_i0 + 2u;
    uint xoff0 = g * 32u + s0 * 8u + (lane & 7u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv0 = x4[b * 64u + xoff0];
        float4 xv1 = x4[b * 64u + xoff0 + 8u];
        #define GF_Q3K_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 110ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 108u))); \
            int sc0 = gf_q3k_sc(bp + 96u, sc_i0); \
            int sc1 = gf_q3k_sc(bp + 96u, sc_i1); \
            uint q4 = gf_rd_u32_p(bp, q_off); \
            uint hm4 = gf_rd_u32_p(bp, l4); \
            float4 w0 = float4( \
                float(int((((q4 >> (0u  + qsh0)) & 3u) | ((((hm4 >> 0u)  >> hsh0) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (8u  + qsh0)) & 3u) | ((((hm4 >> 8u)  >> hsh0) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (16u + qsh0)) & 3u) | ((((hm4 >> 16u) >> hsh0) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (24u + qsh0)) & 3u) | ((((hm4 >> 24u) >> hsh0) & 1u) << 2u))) - 4)); \
            float4 w1 = float4( \
                float(int((((q4 >> (0u  + qsh1)) & 3u) | ((((hm4 >> 0u)  >> hsh1) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (8u  + qsh1)) & 3u) | ((((hm4 >> 8u)  >> hsh1) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (16u + qsh1)) & 3u) | ((((hm4 >> 16u) >> hsh1) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (24u + qsh1)) & 3u) | ((((hm4 >> 24u) >> hsh1) & 1u) << 2u))) - 4)); \
            (ACC) = fma(d, fma(float(sc0), dot(w0, xv0), float(sc1) * dot(w1, xv1)), (ACC)); \
        } while (0)
        GF_Q3K_ROW(rb0, a0);
        GF_Q3K_ROW(rb1, a1);
        GF_Q3K_ROW(rb2, a2);
        GF_Q3K_ROW(rb3, a3);
        #undef GF_Q3K_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

kernel void be_m_gemv_gguf_q5k_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 176ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float *xr = x + ulong(m) * p.K;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u;
    uint sh_lo = grp * 2u, sh_hi = sh_lo + 1u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 32u);
        float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w);
        float sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
        #define GF_Q5K_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 176ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
            uint sl, ml, sh, mh; \
            gf_q4k_sc(bp + 4u, sh_lo, sl, ml); \
            gf_q4k_sc(bp + 4u, sh_hi, sh, mh); \
            uint q4 = gf_rd_u32_p(bp, 48u + grp * 32u + in_g); \
            uint h4 = gf_rd_u32_p(bp, 16u + in_g); \
            float4 vlo = float4( \
                float((q4 & 15u) | ((((h4 >> 0u)  >> sh_lo) & 1u) << 4u)), \
                float(((q4 >> 8u)  & 15u) | ((((h4 >> 8u)  >> sh_lo) & 1u) << 4u)), \
                float(((q4 >> 16u) & 15u) | ((((h4 >> 16u) >> sh_lo) & 1u) << 4u)), \
                float(((q4 >> 24u) & 15u) | ((((h4 >> 24u) >> sh_lo) & 1u) << 4u))); \
            float4 vhi = float4( \
                float(((q4 >> 4u)  & 15u) | ((((h4 >> 0u)  >> sh_hi) & 1u) << 4u)), \
                float(((q4 >> 12u) & 15u) | ((((h4 >> 8u)  >> sh_hi) & 1u) << 4u)), \
                float(((q4 >> 20u) & 15u) | ((((h4 >> 16u) >> sh_hi) & 1u) << 4u)), \
                float(((q4 >> 28u) & 15u) | ((((h4 >> 24u) >> sh_hi) & 1u) << 4u))); \
            (ACC) = fma(d * float(sl), dot(vlo, xlo), fma(-dm * float(ml), sxl, \
                    fma(d * float(sh), dot(vhi, xhi), fma(-dm * float(mh), sxh, (ACC))))); \
        } while (0)
        GF_Q5K_ROW(rb0, a0);
        GF_Q5K_ROW(rb1, a1);
        GF_Q5K_ROW(rb2, a2);
        GF_Q5K_ROW(rb3, a3);
        #undef GF_Q5K_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

/* 2g3d. Vectorized 4-Row/SG GGUF Q1_0 (gt=41, 18 B / 128 weights) Decode GEMV (64t, 8 rows/TG, 4x x reuse, GOLD!) */
kernel void be_m_gemv_gguf_q1_0_fast(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = (tgid.x * 2u + sg) * 4u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    uint last = min(3u, p.N - 1u - r0);
    uint bpr = p.K >> 7u;
    ulong row_bytes = ulong(bpr) * 18ul;
    device const uint8_t *rb0 = w + ulong(r0) * row_bytes;
    device const uint8_t *rb1 = w + ulong(r0 + min(1u, last)) * row_bytes;
    device const uint8_t *rb2 = w + ulong(r0 + min(2u, last)) * row_bytes;
    device const uint8_t *rb3 = w + ulong(r0 + last) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint b_off = 2u + (lane >> 1u);
    uint nsh = (lane & 1u) * 4u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv = x4[b * 32u + lane];
        #define GF_Q1_0_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 18ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint nib = (uint(bp[b_off]) >> nsh) & 15u; \
            float dp = (select(-xv.x, xv.x, (nib & 1u) != 0u) + select(-xv.y, xv.y, (nib & 2u) != 0u)) \
                     + (select(-xv.z, xv.z, (nib & 4u) != 0u) + select(-xv.w, xv.w, (nib & 8u) != 0u)); \
            (ACC) = fma(d, dp, (ACC)); \
        } while (0)
        GF_Q1_0_ROW(rb0, a0);
        GF_Q1_0_ROW(rb1, a1);
        GF_Q1_0_ROW(rb2, a2);
        GF_Q1_0_ROW(rb3, a3);
        #undef GF_Q1_0_ROW
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[ulong(m) * p.N + r0] = a0;
        if (last >= 1u) y[ulong(m) * p.N + r0 + 1u] = a1;
        if (last >= 2u) y[ulong(m) * p.N + r0 + 2u] = a2;
        if (last >= 3u) y[ulong(m) * p.N + r0 + 3u] = a3;
    }
}

/* 2g4. Single-Weight-Walk BM=16 GGUF IQ4_XS Verify (128T 4 rows/TG, 0 B TG SRAM GOLD, 0 barriers, L1-cached x, 0-ULP M=1..16!) */
kernel void be_m_gguf_verify16_iq4xs(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 16u;
    if (m0 >= p.M || row >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);
    uint bpr = p.K >> 8u;
    device const uint8_t *rb = w + ulong(row) * bpr * 136ul;
    uint g = lane >> 2u, l4 = (lane & 3u) * 4u;
    uint sc_byte = 4u + (g >> 1u), sc_sh = 4u * (g & 1u), h_sh = 2u * g, q_off = 8u + 16u * g + l4;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    if (m_cnt == 1u) {
        device const float *xr0 = x + ulong(m0) * p.K;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 136ul;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            uint h = gf_rd_u16(bp, 2u);
            uint sc = ((bp[sc_byte] >> sc_sh) & 15u) | (((h >> h_sh) & 3u) << 4u);
            float ds = d * float(int(sc) - 32);
            uint q4 = gf_rd_u32(bp, q_off);
            float4 vlo = float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]),
                                float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u]));
            float4 vhi = float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]),
                                float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u]));
            device const float *xr = xr0 + b * 256u + g * 32u + l4;
            a0.x = fma(ds, dot(vlo, *(device const float4 *)xr) + dot(vhi, *(device const float4 *)(xr + 16u)), a0.x);
        }
        float s0 = simd_sum(a0.x);
        if (lane == 0u) y[ulong(m0) * p.N + row] = s0;
        return;
    }

    #define GF_MAC_IQ4XS_D(RI, ACC) do { \
        device const float *_xr = x + ulong(m0 + (RI)) * p.K + kb; \
        (ACC) = fma(ds, dot(vlo, *(device const float4 *)_xr) + dot(vhi, *(device const float4 *)(_xr + 16u)), (ACC)); \
    } while (0)
    #define GF_MAC_IQ4XS_DG(RI, ACC) do { if ((RI) < m_cnt) GF_MAC_IQ4XS_D(RI, ACC); } while (0)

    if (m_cnt == 16u) {
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 136ul;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            uint h = gf_rd_u16(bp, 2u);
            uint sc = ((bp[sc_byte] >> sc_sh) & 15u) | (((h >> h_sh) & 3u) << 4u);
            float ds = d * float(int(sc) - 32);
            uint q4 = gf_rd_u32(bp, q_off);
            float4 vlo = float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]),
                                float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u]));
            float4 vhi = float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]),
                                float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u]));
            uint kb = b * 256u + g * 32u + l4;
            GF_MAC_IQ4XS_D(0u, a0.x);  GF_MAC_IQ4XS_D(1u, a0.y);  GF_MAC_IQ4XS_D(2u, a0.z);  GF_MAC_IQ4XS_D(3u, a0.w);
            GF_MAC_IQ4XS_D(4u, a1.x);  GF_MAC_IQ4XS_D(5u, a1.y);  GF_MAC_IQ4XS_D(6u, a1.z);  GF_MAC_IQ4XS_D(7u, a1.w);
            GF_MAC_IQ4XS_D(8u, a2.x);  GF_MAC_IQ4XS_D(9u, a2.y);  GF_MAC_IQ4XS_D(10u, a2.z); GF_MAC_IQ4XS_D(11u, a2.w);
            GF_MAC_IQ4XS_D(12u, a3.x); GF_MAC_IQ4XS_D(13u, a3.y); GF_MAC_IQ4XS_D(14u, a3.z); GF_MAC_IQ4XS_D(15u, a3.w);
        }
    } else {
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 136ul;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            uint h = gf_rd_u16(bp, 2u);
            uint sc = ((bp[sc_byte] >> sc_sh) & 15u) | (((h >> h_sh) & 3u) << 4u);
            float ds = d * float(int(sc) - 32);
            uint q4 = gf_rd_u32(bp, q_off);
            float4 vlo = float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]),
                                float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u]));
            float4 vhi = float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]),
                                float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u]));
            uint kb = b * 256u + g * 32u + l4;
            GF_MAC_IQ4XS_DG(0u, a0.x); GF_MAC_IQ4XS_DG(1u, a0.y); GF_MAC_IQ4XS_DG(2u, a0.z); GF_MAC_IQ4XS_DG(3u, a0.w);
            GF_MAC_IQ4XS_DG(4u, a1.x); GF_MAC_IQ4XS_DG(5u, a1.y); GF_MAC_IQ4XS_DG(6u, a1.z); GF_MAC_IQ4XS_DG(7u, a1.w);
            if (m_cnt > 8u) {
                GF_MAC_IQ4XS_DG(8u, a2.x);  GF_MAC_IQ4XS_DG(9u, a2.y);  GF_MAC_IQ4XS_DG(10u, a2.z); GF_MAC_IQ4XS_DG(11u, a2.w);
                GF_MAC_IQ4XS_DG(12u, a3.x); GF_MAC_IQ4XS_DG(13u, a3.y); GF_MAC_IQ4XS_DG(14u, a3.z); GF_MAC_IQ4XS_DG(15u, a3.w);
            }
        }
    }
    #undef GF_MAC_IQ4XS_D
    #undef GF_MAC_IQ4XS_DG
    #define GF_V16_EMIT_XS(IDX, ACC_EL) do { if ((IDX) < m_cnt) { float _s = simd_sum(ACC_EL); if (lane == 0u) y[ulong(m0 + (IDX)) * p.N + row] = _s; } } while (0)
    GF_V16_EMIT_XS(0u, a0.x);  GF_V16_EMIT_XS(1u, a0.y);  GF_V16_EMIT_XS(2u, a0.z);  GF_V16_EMIT_XS(3u, a0.w);
    GF_V16_EMIT_XS(4u, a1.x);  GF_V16_EMIT_XS(5u, a1.y);  GF_V16_EMIT_XS(6u, a1.z);  GF_V16_EMIT_XS(7u, a1.w);
    if (m_cnt > 8u) {
        GF_V16_EMIT_XS(8u, a2.x);  GF_V16_EMIT_XS(9u, a2.y);  GF_V16_EMIT_XS(10u, a2.z); GF_V16_EMIT_XS(11u, a2.w);
        GF_V16_EMIT_XS(12u, a3.x); GF_V16_EMIT_XS(13u, a3.y); GF_V16_EMIT_XS(14u, a3.z); GF_V16_EMIT_XS(15u, a3.w);
    }
    #undef GF_V16_EMIT_XS
}

/* 2g5. Fused Gate+Up+Act GGUF IQ4_XS M=1 (4 SGs, 0 B alloca, MaxT=1024!) */
kernel void be_m_fgu_gguf_iq4xs_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 136ul;
    device const uint8_t *rbg = wg + ulong(row) * row_bytes;
    device const uint8_t *rbu = wu + ulong(row) * row_bytes;
    device const float *xr = x + ulong(m) * p.K;
    uint g = lane >> 2u, l4 = (lane & 3u) * 4u;
    uint sc_byte = 4u + (g >> 1u), sc_sh = 4u * (g & 1u), h_sh = 2u * g, q_off = 8u + 16u * g + l4;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + g * 32u + l4;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 16u);
        #define GF_FGU_IQ4XS(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 136ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint h = gf_rd_u16(bp, 2u); \
            uint sc = ((bp[sc_byte] >> sc_sh) & 15u) | (((h >> h_sh) & 3u) << 4u); \
            uint q4 = gf_rd_u32(bp, q_off); \
            float4 vlo = float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]), \
                                float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u])); \
            float4 vhi = float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]), \
                                float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u])); \
            (ACC) = fma(d * float(int(sc) - 32), dot(vlo, xlo) + dot(vhi, xhi), (ACC)); \
        } while (0)
        GF_FGU_IQ4XS(rbg, ag);
        GF_FGU_IQ4XS(rbu, au);
        #undef GF_FGU_IQ4XS
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

/* 2h. GGUF Q4_K / Q6_K / IQ4_NL M=2..16 BM=8 Verify GEMMs (8x weight reuse during SpecDec!) */
kernel void be_m_qmm_gguf_q4k_bm8(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint bpr = p.K >> 8u, m_max = p.M - 1u;
    device const uint8_t *rb = w + ulong(row) * bpr * 144u;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        device const uint8_t *bp = rb + ulong(b) * 144u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
        uint s_lo, m_lo, s_hi, m_hi;
        gf_q4k_sc(bp + 4u, grp * 2u, s_lo, m_lo);
        gf_q4k_sc(bp + 4u, grp * 2u + 1u, s_hi, m_hi);
        uint q4 = gf_rd_u32(bp, 16u + grp * 32u + in_g);
        float4 vlo = float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u)) * (d * float(s_lo)) - (dm * float(m_lo));
        float4 vhi = float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u)) * (d * float(s_hi)) - (dm * float(m_hi));
        uint kb = b * 256u + grp * 64u + in_g;
        #define GF_Q4K_BM8_R(R, A) do { \
            device const float *xr = x + ulong(min(m0 + (R), m_max)) * p.K + kb; \
            (A) += dot(vlo, *(device const float4 *)xr) + dot(vhi, *(device const float4 *)(xr + 32u)); \
        } while (0)
        GF_Q4K_BM8_R(0u, a0); GF_Q4K_BM8_R(1u, a1); GF_Q4K_BM8_R(2u, a2); GF_Q4K_BM8_R(3u, a3);
        GF_Q4K_BM8_R(4u, a4); GF_Q4K_BM8_R(5u, a5); GF_Q4K_BM8_R(6u, a6); GF_Q4K_BM8_R(7u, a7);
        #undef GF_Q4K_BM8_R
    }
    #define GF_Q4K_BM8_ST(R, A) do { float t = simd_sum(A); if (lane == 0u && m0 + (R) < p.M) y[ulong(m0 + (R)) * p.N + row] = t; } while (0)
    GF_Q4K_BM8_ST(0u, a0); GF_Q4K_BM8_ST(1u, a1); GF_Q4K_BM8_ST(2u, a2); GF_Q4K_BM8_ST(3u, a3);
    GF_Q4K_BM8_ST(4u, a4); GF_Q4K_BM8_ST(5u, a5); GF_Q4K_BM8_ST(6u, a6); GF_Q4K_BM8_ST(7u, a7);
    #undef GF_Q4K_BM8_ST
}

/* 2h2. GGUF Q1_0 (gt=41) M=2..16 BM=8 Single-Weight-Walk Verify GEMM (0 B alloca, 0-ULP == M=1 GEMV!) */
kernel void be_m_qmm_gguf_q1_0_bm8(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint bpr = p.K >> 7u, m_max = p.M - 1u;
    device const uint8_t *rb = w + ulong(row) * bpr * 18ul;
    uint b_off = 2u + (lane >> 1u);
    uint nsh = (lane & 1u) * 4u;
    uint l4 = lane * 4u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        device const uint8_t *bp = rb + ulong(b) * 18ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint nib = (uint(bp[b_off]) >> nsh) & 15u;
        uint kb = b * 128u + l4;
        #define GF_Q1_0_BM8_R(R, A) do { \
            float4 xv = *(device const float4 *)(x + ulong(min(m0 + (R), m_max)) * p.K + kb); \
            float dp = (select(-xv.x, xv.x, (nib & 1u) != 0u) + select(-xv.y, xv.y, (nib & 2u) != 0u)) \
                     + (select(-xv.z, xv.z, (nib & 4u) != 0u) + select(-xv.w, xv.w, (nib & 8u) != 0u)); \
            (A) = fma(d, dp, (A)); \
        } while (0)
        GF_Q1_0_BM8_R(0u, a0); GF_Q1_0_BM8_R(1u, a1); GF_Q1_0_BM8_R(2u, a2); GF_Q1_0_BM8_R(3u, a3);
        GF_Q1_0_BM8_R(4u, a4); GF_Q1_0_BM8_R(5u, a5); GF_Q1_0_BM8_R(6u, a6); GF_Q1_0_BM8_R(7u, a7);
        #undef GF_Q1_0_BM8_R
    }
    #define GF_Q1_0_BM8_ST(R, A) do { float t = simd_sum(A); if (lane == 0u && m0 + (R) < p.M) y[ulong(m0 + (R)) * p.N + row] = t; } while (0)
    GF_Q1_0_BM8_ST(0u, a0); GF_Q1_0_BM8_ST(1u, a1); GF_Q1_0_BM8_ST(2u, a2); GF_Q1_0_BM8_ST(3u, a3);
    GF_Q1_0_BM8_ST(4u, a4); GF_Q1_0_BM8_ST(5u, a5); GF_Q1_0_BM8_ST(6u, a6); GF_Q1_0_BM8_ST(7u, a7);
    #undef GF_Q1_0_BM8_ST
}

/* 2i. Roofline Vectorized M=1 Fused Gate+Up+Act for Q4_K, IQ4_NL/Q4_0, and NVFP4/MXFP4 (16B loads, 0B alloca!) */
kernel void be_m_fgu_gguf_q4k_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    device const uint8_t *rbg = wg + ulong(row) * bpr * 144u;
    device const uint8_t *rbu = wu + ulong(row) * bpr * 144u;
    device const float *xr = x + ulong(m) * p.K;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 32u);
        float sxl = xlo.x + xlo.y + xlo.z + xlo.w, sxh = xhi.x + xhi.y + xhi.z + xhi.w;
        #define GF_FGU_Q4K(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 144u; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))), dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
            uint sl, ml, sh, mh; gf_q4k_sc(bp + 4u, grp * 2u, sl, ml); gf_q4k_sc(bp + 4u, grp * 2u + 1u, sh, mh); \
            uint q4 = gf_rd_u32(bp, 16u + grp * 32u + in_g); \
            float4 vlo = float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u)); \
            float4 vhi = float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u)); \
            (ACC) = fma(d * float(sl), dot(vlo, xlo), fma(-dm * float(ml), sxl, \
                    fma(d * float(sh), dot(vhi, xhi), fma(-dm * float(mh), sxh, (ACC))))); \
        } while (0)
        GF_FGU_Q4K(rbg, ag);
        GF_FGU_Q4K(rbu, au);
        #undef GF_FGU_Q4K
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_iq4nl_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    bool is_nl = (p.bits != 0u);
    uint bpr = p.K >> 5u;
    device const uint8_t *rbg = wg + ulong(row) * bpr * 18u;
    device const uint8_t *rbu = wu + ulong(row) * bpr * 18u;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float ag = 0.0f, au = 0.0f;
    for (uint b = lane; b < bpr; b += 32u) {
        float4 x0=x4[b*8u], x1=x4[b*8u+1u], x2=x4[b*8u+2u], x3=x4[b*8u+3u], x4v=x4[b*8u+4u], x5=x4[b*8u+5u], x6=x4[b*8u+6u], x7=x4[b*8u+7u];
        #define GF_FGU_IQ4(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 18u; \
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint w0=gf_rd_u32(bp,2u), w1=gf_rd_u32(bp,6u), w2=gf_rd_u32(bp,10u), w3=gf_rd_u32(bp,14u); \
            float dp = 0.0f; \
            if (is_nl) { \
                dp += dot(float4(kGfIq4Nl[w0&15u],kGfIq4Nl[(w0>>8u)&15u],kGfIq4Nl[(w0>>16u)&15u],kGfIq4Nl[(w0>>24u)&15u]),x0) \
                    + dot(float4(kGfIq4Nl[w1&15u],kGfIq4Nl[(w1>>8u)&15u],kGfIq4Nl[(w1>>16u)&15u],kGfIq4Nl[(w1>>24u)&15u]),x1) \
                    + dot(float4(kGfIq4Nl[w2&15u],kGfIq4Nl[(w2>>8u)&15u],kGfIq4Nl[(w2>>16u)&15u],kGfIq4Nl[(w2>>24u)&15u]),x2) \
                    + dot(float4(kGfIq4Nl[w3&15u],kGfIq4Nl[(w3>>8u)&15u],kGfIq4Nl[(w3>>16u)&15u],kGfIq4Nl[(w3>>24u)&15u]),x3) \
                    + dot(float4(kGfIq4Nl[(w0>>4u)&15u],kGfIq4Nl[(w0>>12u)&15u],kGfIq4Nl[(w0>>20u)&15u],kGfIq4Nl[(w0>>28u)&15u]),x4v) \
                    + dot(float4(kGfIq4Nl[(w1>>4u)&15u],kGfIq4Nl[(w1>>12u)&15u],kGfIq4Nl[(w1>>20u)&15u],kGfIq4Nl[(w1>>28u)&15u]),x5) \
                    + dot(float4(kGfIq4Nl[(w2>>4u)&15u],kGfIq4Nl[(w2>>12u)&15u],kGfIq4Nl[(w2>>20u)&15u],kGfIq4Nl[(w2>>28u)&15u]),x6) \
                    + dot(float4(kGfIq4Nl[(w3>>4u)&15u],kGfIq4Nl[(w3>>12u)&15u],kGfIq4Nl[(w3>>20u)&15u],kGfIq4Nl[(w3>>28u)&15u]),x7); \
            } else { \
                dp += dot(float4(float(int(w0&15u)-8),float(int((w0>>8u)&15u)-8),float(int((w0>>16u)&15u)-8),float(int((w0>>24u)&15u)-8)),x0) \
                    + dot(float4(float(int(w1&15u)-8),float(int((w1>>8u)&15u)-8),float(int((w1>>16u)&15u)-8),float(int((w1>>24u)&15u)-8)),x1) \
                    + dot(float4(float(int(w2&15u)-8),float(int((w2>>8u)&15u)-8),float(int((w2>>16u)&15u)-8),float(int((w2>>24u)&15u)-8)),x2) \
                    + dot(float4(float(int(w3&15u)-8),float(int((w3>>8u)&15u)-8),float(int((w3>>16u)&15u)-8),float(int((w3>>24u)&15u)-8)),x3) \
                    + dot(float4(float(int((w0>>4u)&15u)-8),float(int((w0>>12u)&15u)-8),float(int((w0>>20u)&15u)-8),float(int((w0>>28u)&15u)-8)),x4v) \
                    + dot(float4(float(int((w1>>4u)&15u)-8),float(int((w1>>12u)&15u)-8),float(int((w1>>20u)&15u)-8),float(int((w1>>28u)&15u)-8)),x5) \
                    + dot(float4(float(int((w2>>4u)&15u)-8),float(int((w2>>12u)&15u)-8),float(int((w2>>20u)&15u)-8),float(int((w2>>28u)&15u)-8)),x6) \
                    + dot(float4(float(int((w3>>4u)&15u)-8),float(int((w3>>12u)&15u)-8),float(int((w3>>20u)&15u)-8),float(int((w3>>28u)&15u)-8)),x7); \
            } \
            (ACC) = fma(dp, sc, (ACC)); \
        } while (0)
        GF_FGU_IQ4(rbg, ag);
        GF_FGU_IQ4(rbu, au);
        #undef GF_FGU_IQ4
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

/* 2i2. Vectorized M=1 Fused Gate+Up+Act for Q2_K, Q3_K, Q5_K, Q6_K, MXFP4 (4 SGs=128t, 16B loads, 0B alloca, GOLD!) */
kernel void be_m_fgu_gguf_mxfp4_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 5u;
    ulong row_bytes = ulong(bpr) * 17ul;
    device const uint8_t *rbg = wg + ulong(row) * row_bytes;
    device const uint8_t *rbu = wu + ulong(row) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float ag = 0.0f, au = 0.0f;
    for (uint b = lane; b < bpr; b += 32u) {
        float4 x0 = x4[b * 8u + 0u], x1 = x4[b * 8u + 1u], x2 = x4[b * 8u + 2u], x3 = x4[b * 8u + 3u];
        float4 x4v = x4[b * 8u + 4u], x5 = x4[b * 8u + 5u], x6 = x4[b * 8u + 6u], x7 = x4[b * 8u + 7u];
        #define GF_FGU_MXFP4(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 17ul; \
            float sc = gf_ue8m0(bp[0]); \
            uint qx = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u)); \
            uint qy = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u)); \
            uint qz = as_type<uint>(*(device const packed_uchar4 *)(bp + 9u)); \
            uint qw = as_type<uint>(*(device const packed_uchar4 *)(bp + 13u)); \
            float dp = dot(gf_e2m1_lo4_to_f4(qx), x0) + dot(gf_e2m1_lo4_to_f4(qy), x1) \
                     + dot(gf_e2m1_lo4_to_f4(qz), x2) + dot(gf_e2m1_lo4_to_f4(qw), x3) \
                     + dot(gf_e2m1_hi4_to_f4(qx), x4v) + dot(gf_e2m1_hi4_to_f4(qy), x5) \
                     + dot(gf_e2m1_hi4_to_f4(qz), x6) + dot(gf_e2m1_hi4_to_f4(qw), x7); \
            (ACC) = fma(dp, sc, (ACC)); \
        } while (0)
        GF_FGU_MXFP4(rbg, ag);
        GF_FGU_MXFP4(rbu, au);
        #undef GF_FGU_MXFP4
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_q2k_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 84ul;
    device const uint8_t *rbg = wg + ulong(row) * row_bytes;
    device const uint8_t *rbu = wu + ulong(row) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint g = lane >> 4u;
    uint s0 = ((lane >> 3u) & 1u) * 2u;
    uint l4 = (lane & 7u) * 4u;
    uint q_off = 16u + g * 32u + l4;
    uint qsh0 = 2u * s0, qsh1 = qsh0 + 2u;
    uint sc_i0 = g * 8u + s0 * 2u + (l4 >> 4u);
    uint sc_i1 = sc_i0 + 2u;
    uint xoff0 = g * 32u + s0 * 8u + (lane & 7u);
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv0 = x4[b * 64u + xoff0];
        float4 xv1 = x4[b * 64u + xoff0 + 8u];
        float sx0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
        float sx1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);
        #define GF_FGU_Q2K(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 84ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 80u))); \
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 82u))); \
            uint8_t scb0 = bp[sc_i0], scb1 = bp[sc_i1]; \
            uint q4 = gf_rd_u32_p(bp, q_off); \
            float4 w0 = float4(float((q4 >> (0u + qsh0)) & 3u), float((q4 >> (8u + qsh0)) & 3u), \
                               float((q4 >> (16u + qsh0)) & 3u), float((q4 >> (24u + qsh0)) & 3u)); \
            float4 w1 = float4(float((q4 >> (0u + qsh1)) & 3u), float((q4 >> (8u + qsh1)) & 3u), \
                               float((q4 >> (16u + qsh1)) & 3u), float((q4 >> (24u + qsh1)) & 3u)); \
            float sp = fma(float(scb0 & 15u), dot(w0, xv0), float(scb1 & 15u) * dot(w1, xv1)); \
            float sm = fma(float(scb0 >> 4u), sx0, float(scb1 >> 4u) * sx1); \
            (ACC) = fma(d, sp, fma(-dm, sm, (ACC))); \
        } while (0)
        GF_FGU_Q2K(rbg, ag);
        GF_FGU_Q2K(rbu, au);
        #undef GF_FGU_Q2K
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_q3k_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 110ul;
    device const uint8_t *rbg = wg + ulong(row) * row_bytes;
    device const uint8_t *rbu = wu + ulong(row) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint g = lane >> 4u;
    uint s0 = ((lane >> 3u) & 1u) * 2u;
    uint l4 = (lane & 7u) * 4u;
    uint q_off = 32u + g * 32u + l4;
    uint qsh0 = 2u * s0, qsh1 = qsh0 + 2u;
    uint hsh0 = 4u * g + s0, hsh1 = hsh0 + 1u;
    uint sc_i0 = g * 8u + s0 * 2u + (l4 >> 4u);
    uint sc_i1 = sc_i0 + 2u;
    uint xoff0 = g * 32u + s0 * 8u + (lane & 7u);
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv0 = x4[b * 64u + xoff0];
        float4 xv1 = x4[b * 64u + xoff0 + 8u];
        #define GF_FGU_Q3K(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 110ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 108u))); \
            int sc0 = gf_q3k_sc(bp + 96u, sc_i0); \
            int sc1 = gf_q3k_sc(bp + 96u, sc_i1); \
            uint q4 = gf_rd_u32_p(bp, q_off); \
            uint hm4 = gf_rd_u32_p(bp, l4); \
            float4 w0 = float4( \
                float(int((((q4 >> (0u  + qsh0)) & 3u) | ((((hm4 >> 0u)  >> hsh0) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (8u  + qsh0)) & 3u) | ((((hm4 >> 8u)  >> hsh0) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (16u + qsh0)) & 3u) | ((((hm4 >> 16u) >> hsh0) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (24u + qsh0)) & 3u) | ((((hm4 >> 24u) >> hsh0) & 1u) << 2u))) - 4)); \
            float4 w1 = float4( \
                float(int((((q4 >> (0u  + qsh1)) & 3u) | ((((hm4 >> 0u)  >> hsh1) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (8u  + qsh1)) & 3u) | ((((hm4 >> 8u)  >> hsh1) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (16u + qsh1)) & 3u) | ((((hm4 >> 16u) >> hsh1) & 1u) << 2u))) - 4), \
                float(int((((q4 >> (24u + qsh1)) & 3u) | ((((hm4 >> 24u) >> hsh1) & 1u) << 2u))) - 4)); \
            (ACC) = fma(d, fma(float(sc0), dot(w0, xv0), float(sc1) * dot(w1, xv1)), (ACC)); \
        } while (0)
        GF_FGU_Q3K(rbg, ag);
        GF_FGU_Q3K(rbu, au);
        #undef GF_FGU_Q3K
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_q5k_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 176ul;
    device const uint8_t *rbg = wg + ulong(row) * row_bytes;
    device const uint8_t *rbu = wu + ulong(row) * row_bytes;
    device const float *xr = x + ulong(m) * p.K;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u;
    uint sh_lo = grp * 2u, sh_hi = sh_lo + 1u;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 32u);
        float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w);
        float sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
        #define GF_FGU_Q5K(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 176ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
            uint sl, ml, sh, mh; \
            gf_q4k_sc(bp + 4u, sh_lo, sl, ml); \
            gf_q4k_sc(bp + 4u, sh_hi, sh, mh); \
            uint q4 = gf_rd_u32_p(bp, 48u + grp * 32u + in_g); \
            uint h4 = gf_rd_u32_p(bp, 16u + in_g); \
            float4 vlo = float4( \
                float((q4 & 15u) | ((((h4 >> 0u)  >> sh_lo) & 1u) << 4u)), \
                float(((q4 >> 8u)  & 15u) | ((((h4 >> 8u)  >> sh_lo) & 1u) << 4u)), \
                float(((q4 >> 16u) & 15u) | ((((h4 >> 16u) >> sh_lo) & 1u) << 4u)), \
                float(((q4 >> 24u) & 15u) | ((((h4 >> 24u) >> sh_lo) & 1u) << 4u))); \
            float4 vhi = float4( \
                float(((q4 >> 4u)  & 15u) | ((((h4 >> 0u)  >> sh_hi) & 1u) << 4u)), \
                float(((q4 >> 12u) & 15u) | ((((h4 >> 8u)  >> sh_hi) & 1u) << 4u)), \
                float(((q4 >> 20u) & 15u) | ((((h4 >> 16u) >> sh_hi) & 1u) << 4u)), \
                float(((q4 >> 28u) & 15u) | ((((h4 >> 24u) >> sh_hi) & 1u) << 4u))); \
            (ACC) = fma(d * float(sl), dot(vlo, xlo), fma(-dm * float(ml), sxl, \
                    fma(d * float(sh), dot(vhi, xhi), fma(-dm * float(mh), sxh, (ACC))))); \
        } while (0)
        GF_FGU_Q5K(rbg, ag);
        GF_FGU_Q5K(rbu, au);
        #undef GF_FGU_Q5K
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_q6k_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong row_bytes = ulong(bpr) * 210ul;
    device const uint8_t *rbg = wg + ulong(row) * row_bytes;
    device const uint8_t *rbu = wu + ulong(row) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint hh = lane >> 4u;
    uint sp = (lane >> 3u) & 1u;
    uint l4 = (lane & 7u) * 4u;
    uint ql_off = hh * 64u + sp * 32u + l4;
    uint qh_off = 128u + hh * 32u + l4;
    uint qhs_lo = sp * 2u, qhs_hi = (sp + 2u) * 2u;
    uint sc_lo_i = hh * 8u + sp * 2u + (l4 >> 4u);
    uint sc_hi_i = sc_lo_i + 4u;
    uint xoff_lo = hh * 32u + sp * 8u + (lane & 7u);
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv_lo = x4[b * 64u + xoff_lo];
        float4 xv_hi = x4[b * 64u + xoff_lo + 16u];
        #define GF_FGU_Q6K(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 210ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u))); \
            device const int8_t *sc = (device const int8_t *)(bp + 192u); \
            uint ql4 = gf_rd_u32_p(bp, ql_off); \
            uint qh4 = gf_rd_u32_p(bp, qh_off); \
            float4 w_lo = float4( \
                float(int(((ql4 >> 0u)  & 15u) | ((((qh4 >> 0u)  >> qhs_lo) & 3u) << 4u)) - 32), \
                float(int(((ql4 >> 8u)  & 15u) | ((((qh4 >> 8u)  >> qhs_lo) & 3u) << 4u)) - 32), \
                float(int(((ql4 >> 16u) & 15u) | ((((qh4 >> 16u) >> qhs_lo) & 3u) << 4u)) - 32), \
                float(int(((ql4 >> 24u) & 15u) | ((((qh4 >> 24u) >> qhs_lo) & 3u) << 4u)) - 32)); \
            float4 w_hi = float4( \
                float(int(((ql4 >> 4u)  & 15u) | ((((qh4 >> 0u)  >> qhs_hi) & 3u) << 4u)) - 32), \
                float(int(((ql4 >> 12u) & 15u) | ((((qh4 >> 8u)  >> qhs_hi) & 3u) << 4u)) - 32), \
                float(int(((ql4 >> 20u) & 15u) | ((((qh4 >> 16u) >> qhs_hi) & 3u) << 4u)) - 32), \
                float(int(((ql4 >> 28u) & 15u) | ((((qh4 >> 24u) >> qhs_hi) & 3u) << 4u)) - 32)); \
            (ACC) = fma(d, fma(float(sc[sc_lo_i]), dot(w_lo, xv_lo), float(sc[sc_hi_i]) * dot(w_hi, xv_hi)), (ACC)); \
        } while (0)
        GF_FGU_Q6K(rbg, ag);
        GF_FGU_Q6K(rbu, au);
        #undef GF_FGU_Q6K
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

/* Sprint 48A: 4-SG Split-K Fused Gate+Up+Act (Q4_K / Q6_K / IQ4_XS: 1 row/TG, 32 B TG SRAM GOLD!) */
kernel void be_m_fgu_gguf_q4k_sk4(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4]; /* 32 B -> 4 TGs/core GOLD! */
    uint row = tgid.x, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 144ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride;
    device const uint8_t *rbu = wu + ulong(row) * rstride;
    device const float *xr = x + ulong(m) * p.K;
    uint sub = lane >> 4u, l16 = lane & 15u;
    uint grp = l16 >> 2u, in_g = (l16 & 3u) * 8u;
    uint sh = (grp & 1u) << 4u;
    bool hi = (grp >= 2u);
    float ag = 0.0f, au = 0.0f;
    for (uint b = sg * 2u + sub; b < bpr; b += 8u) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo0 = *(device const float4 *)(xr + kb);
        float4 xlo1 = *(device const float4 *)(xr + kb + 4u);
        float4 xhi0 = *(device const float4 *)(xr + kb + 32u);
        float4 xhi1 = *(device const float4 *)(xr + kb + 36u);
        float sxl = ((xlo0.x + xlo0.y) + (xlo0.z + xlo0.w)) + ((xlo1.x + xlo1.y) + (xlo1.z + xlo1.w));
        float sxh = ((xhi0.x + xhi0.y) + (xhi0.z + xhi0.w)) + ((xhi1.x + xhi1.y) + (xhi1.z + xhi1.w));
        ulong bo = ulong(b) * 144ul;
        ag = gf_q4k_blk_mac16(rbg + bo, grp, in_g, sh, hi, xlo0, xlo1, xhi0, xhi1, sxl, sxh, ag);
        au = gf_q4k_blk_mac16(rbu + bo, grp, in_g, sh, hi, xlo0, xlo1, xhi0, xhi1, sxl, sxh, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) sm[sg] = float2(ag, au);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        act[ulong(m) * p.N + row] = gf_act_mul(tot.x, tot.y, p.ak);
    }
}

kernel void be_m_fgu_gguf_q5k_sk4(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4]; /* 32 B -> 4 TGs/core GOLD! */
    uint row = tgid.x, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 176ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride;
    device const uint8_t *rbu = wu + ulong(row) * rstride;
    device const float *xr = x + ulong(m) * p.K;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u, sh_lo = grp * 2u, sh_hi = sh_lo + 1u;
    float ag = 0.0f, au = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 32u);
        float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w);
        float sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
        ulong bo = ulong(b) * 176ul;
        ag = gf_q5k_blk_mac(rbg + bo, grp, in_g, sh_lo, sh_hi, xlo, xhi, sxl, sxh, ag);
        au = gf_q5k_blk_mac(rbu + bo, grp, in_g, sh_lo, sh_hi, xlo, xhi, sxl, sxh, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) sm[sg] = float2(ag, au);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        act[ulong(m) * p.N + row] = gf_act_mul(tot.x, tot.y, p.ak);
    }
}

kernel void be_m_fgu_gguf_q6k_sk4(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4]; /* 32 B -> 4 TGs/core GOLD! */
    uint row = tgid.x, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 210ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride;
    device const uint8_t *rbu = wu + ulong(row) * rstride;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint hh = lane >> 4u, sp = (lane >> 3u) & 1u, l4 = (lane & 7u) * 4u;
    uint ql_off = hh * 64u + sp * 32u + l4, qh_off = 128u + hh * 32u + l4;
    uint qhs_lo = sp * 2u, qhs_hi = (sp + 2u) * 2u;
    uint sc_lo_i = hh * 8u + sp * 2u + (l4 >> 4u), sc_hi_i = sc_lo_i + 4u;
    uint xoff_lo = hh * 32u + sp * 8u + (lane & 7u);
    float ag = 0.0f, au = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        float4 xv_lo = x4[b * 64u + xoff_lo];
        float4 xv_hi = x4[b * 64u + xoff_lo + 16u];
        ulong bo = ulong(b) * 210ul;
        ag = gf_q6k_vec_blk_mac(rbg + bo, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, ag);
        au = gf_q6k_vec_blk_mac(rbu + bo, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) sm[sg] = float2(ag, au);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        act[ulong(m) * p.N + row] = gf_act_mul(tot.x, tot.y, p.ak);
    }
}

kernel void be_m_fgu_gguf_iq4xs_sk4(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4]; /* 32 B -> 4 TGs/core GOLD! */
    uint row = tgid.x, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 136ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride;
    device const uint8_t *rbu = wu + ulong(row) * rstride;
    device const float *xr = x + ulong(m) * p.K;
    uint g = lane >> 2u, l4 = (lane & 3u) * 4u;
    uint sc_byte = 4u + (g >> 1u), sc_sh = 4u * (g & 1u), h_sh = 2u * g, q_off = 8u + 16u * g + l4;
    float ag = 0.0f, au = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        uint kb = b * 256u + g * 32u + l4;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 16u);
        ulong bo = ulong(b) * 136ul;
        ag = gf_iq4xs_blk_mac(rbg + bo, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, ag);
        au = gf_iq4xs_blk_mac(rbu + bo, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) sm[sg] = float2(ag, au);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        act[ulong(m) * p.N + row] = gf_act_mul(tot.x, tot.y, p.ak);
    }
}

/* Sprint 42A: 16-Lane/Block 1-Row/SG Roofline Fused Gate+Up+Act (Q4_K: 4 rows/TG, 100% coalesced 128B qs, 0 branches, ~55 regs!) */
kernel void be_m_fgu_gguf_q4k_2r(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 144ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride;
    device const uint8_t *rbu = wu + ulong(row) * rstride;
    device const float *xr = x + ulong(m) * p.K;
    uint sub = lane >> 4u, l16 = lane & 15u;
    uint grp = l16 >> 2u, in_g = (l16 & 3u) * 8u;
    uint sh = (grp & 1u) << 4u;
    bool hi = (grp >= 2u);
    float ag = 0.0f, au = 0.0f;
    for (uint b = sub; b < bpr; b += 2u) {
        uint kb = b * 256u + grp * 64u + in_g;
        float4 xlo0 = *(device const float4 *)(xr + kb);
        float4 xlo1 = *(device const float4 *)(xr + kb + 4u);
        float4 xhi0 = *(device const float4 *)(xr + kb + 32u);
        float4 xhi1 = *(device const float4 *)(xr + kb + 36u);
        float sxl = ((xlo0.x + xlo0.y) + (xlo0.z + xlo0.w)) + ((xlo1.x + xlo1.y) + (xlo1.z + xlo1.w));
        float sxh = ((xhi0.x + xhi0.y) + (xhi0.z + xhi0.w)) + ((xhi1.x + xhi1.y) + (xhi1.z + xhi1.w));
        ulong bo = ulong(b) * 144ul;
        ag = gf_q4k_blk_mac16(rbg + bo, grp, in_g, sh, hi, xlo0, xlo1, xhi0, xhi1, sxl, sxh, ag);
        au = gf_q4k_blk_mac16(rbu + bo, grp, in_g, sh, hi, xlo0, xlo1, xhi0, xhi1, sxl, sxh, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_q6k_2r(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N);
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 210ul;
    device const uint8_t *rbg0 = wg + ulong(r0) * rstride, *rbg1 = v1 ? (rbg0 + rstride) : rbg0;
    device const uint8_t *rbu0 = wu + ulong(r0) * rstride, *rbu1 = v1 ? (rbu0 + rstride) : rbu0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint hh = lane >> 4u, sp = (lane >> 3u) & 1u, l4 = (lane & 7u) * 4u;
    uint ql_off = hh * 64u + sp * 32u + l4, qh_off = 128u + hh * 32u + l4;
    uint qhs_lo = sp * 2u, qhs_hi = (sp + 2u) * 2u;
    uint sc_lo_i = hh * 8u + sp * 2u + (l4 >> 4u), sc_hi_i = sc_lo_i + 4u;
    uint xoff_lo = hh * 32u + sp * 8u + (lane & 7u);
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv_lo = x4[b * 64u + xoff_lo];
        float4 xv_hi = x4[b * 64u + xoff_lo + 16u];
        ulong bo = ulong(b) * 210ul;
        ag0 = gf_q6k_vec_blk_mac(rbg0 + bo, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, ag0);
        au0 = gf_q6k_vec_blk_mac(rbu0 + bo, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, au0);
        if (v1) {
            ag1 = gf_q6k_vec_blk_mac(rbg1 + bo, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, ag1);
            au1 = gf_q6k_vec_blk_mac(rbu1 + bo, ql_off, qh_off, qhs_lo, qhs_hi, sc_lo_i, sc_hi_i, xv_lo, xv_hi, au1);
        }
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    if (v1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
    if (lane == 0u) {
        ulong yb = ulong(m) * p.N + r0;
        act[yb + 0u] = gf_act_mul(ag0, au0, p.ak);
        if (v1) act[yb + 1u] = gf_act_mul(ag1, au1, p.ak);
    }
}

kernel void be_m_fgu_gguf_iq4xs_2r(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tgid.x * 8u + sg * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N);
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 136ul;
    device const uint8_t *rbg0 = wg + ulong(r0) * rstride, *rbg1 = v1 ? (rbg0 + rstride) : rbg0;
    device const uint8_t *rbu0 = wu + ulong(r0) * rstride, *rbu1 = v1 ? (rbu0 + rstride) : rbu0;
    device const float *xr = x + ulong(m) * p.K;
    uint g = lane >> 2u, l4 = (lane & 3u) * 4u;
    uint sc_byte = 4u + (g >> 1u), sc_sh = 4u * (g & 1u), h_sh = 2u * g, q_off = 8u + 16u * g + l4;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint kb = b * 256u + g * 32u + l4;
        float4 xlo = *(device const float4 *)(xr + kb);
        float4 xhi = *(device const float4 *)(xr + kb + 16u);
        ulong bo = ulong(b) * 136ul;
        ag0 = gf_iq4xs_blk_mac(rbg0 + bo, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, ag0);
        au0 = gf_iq4xs_blk_mac(rbu0 + bo, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, au0);
        if (v1) {
            ag1 = gf_iq4xs_blk_mac(rbg1 + bo, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, ag1);
            au1 = gf_iq4xs_blk_mac(rbu1 + bo, sc_byte, sc_sh, h_sh, q_off, xlo, xhi, au1);
        }
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    if (v1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
    if (lane == 0u) {
        ulong yb = ulong(m) * p.N + r0;
        act[yb + 0u] = gf_act_mul(ag0, au0, p.ak);
        if (v1) act[yb + 1u] = gf_act_mul(ag1, au1, p.ak);
    }
}

kernel void be_m_fgu_gguf_iq2xxs_fast(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const GfIqGrids *iq_gr [[buffer(2)]], device const float *x [[buffer(3)]],
    device float *act [[buffer(4)]], constant GfGemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup ulong sGrid[256];
    sGrid[tid] = iq_gr->iq2xxs[tid];
    sGrid[tid + 128u] = iq_gr->iq2xxs[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = tgid.x * 8u + sg * 2u, m = tgid.y;
    if (r0 >= p.N || m >= p.M) return;
    bool v1 = (r0 + 1u < p.N);
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 66ul;
    device const uint8_t *rbg0 = wg + ulong(r0) * rstride, *rbg1 = v1 ? (rbg0 + rstride) : rbg0;
    device const uint8_t *rbu0 = wu + ulong(r0) * rstride, *rbu1 = v1 ? (rbu0 + rstride) : rbu0;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xoff = (b * 256u + ib32 * 32u + l8 * 8u) >> 2u;
        float4 xa = x4[xoff], xb = x4[xoff + 1u];
        ulong bo = ulong(b) * 66ul;
        ag0 = gf_iq2xxs_blk_mac(rbg0 + bo, sGrid, ib32, l8, xa, xb, ag0);
        au0 = gf_iq2xxs_blk_mac(rbu0 + bo, sGrid, ib32, l8, xa, xb, au0);
        if (v1) {
            ag1 = gf_iq2xxs_blk_mac(rbg1 + bo, sGrid, ib32, l8, xa, xb, ag1);
            au1 = gf_iq2xxs_blk_mac(rbu1 + bo, sGrid, ib32, l8, xa, xb, au1);
        }
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    if (v1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
    if (lane == 0u) {
        ulong yb = ulong(m) * p.N + r0;
        act[yb + 0u] = gf_act_mul(ag0, au0, p.ak);
        if (v1) act[yb + 1u] = gf_act_mul(ag1, au1, p.ak);
    }
}

kernel void be_m_fgu_gguf_iq3xxs_fast(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const GfIqGrids *iq_gr [[buffer(2)]], device const float *x [[buffer(3)]],
    device float *act [[buffer(4)]], constant GfGemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 98ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride, *rbu = wu + ulong(row) * rstride;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xb = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xv0 = x4[xb], xv1 = x4[xb + 1u];
        #define GF_FGU_IQ3XXS(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 98ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint aux = gf_rd_u32_p(bp, 66u + ib32 * 4u); \
            float db = d * (0.5f * (0.5f + float(aux >> 28u))); \
            uint g0 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u]]; \
            uint g1 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u + 1u]]; \
            uint sgn = gf_ksigns((aux >> (7u * l8)) & 127u); \
            float4 w0 = float4(as_type<uchar4>(g0)) * select(float4(1.0f), float4(-1.0f), (uint4(sgn) & uint4(1u, 2u, 4u, 8u)) != uint4(0u)); \
            float4 w1 = float4(as_type<uchar4>(g1)) * select(float4(1.0f), float4(-1.0f), (uint4(sgn) & uint4(16u, 32u, 64u, 128u)) != uint4(0u)); \
            (ACC) = fma(db, dot(w0, xv0) + dot(w1, xv1), (ACC)); \
        } while (0)
        GF_FGU_IQ3XXS(rbg, ag);
        GF_FGU_IQ3XXS(rbu, au);
        #undef GF_FGU_IQ3XXS
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_iq3s_sk4(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const GfIqGrids *iq_gr [[buffer(2)]], device const float *x [[buffer(3)]],
    device float *act [[buffer(4)]], constant GfGemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float2 sm[4]; /* 32 B -> 4 TGs/core GOLD! */
    uint row = tgid.x, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 110ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride, *rbu = wu + ulong(row) * rstride;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    uint sc_byte = 106u + (ib32 >> 1u), sc_sh = 4u * (ib32 & 1u);
    uint q_off = 2u + 8u * ib32 + 2u * l8, s_off = 74u + 4u * ib32 + l8;
    float ag = 0.0f, au = 0.0f;
    for (uint b = sg; b < bpr; b += 4u) {
        uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
        ag = gf_iq3s_blk_mac(rbg + ulong(b) * 110ul, iq_gr->iq3s, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, ag);
        au = gf_iq3s_blk_mac(rbu + ulong(b) * 110ul, iq_gr->iq3s, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) sm[sg] = float2(ag, au);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        act[ulong(m) * p.N + row] = gf_act_mul(tot.x, tot.y, p.ak);
    }
}

kernel void be_m_fgu_gguf_iq3s_fast(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const GfIqGrids *iq_gr [[buffer(2)]], device const float *x [[buffer(3)]],
    device float *act [[buffer(4)]], constant GfGemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 110ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride, *rbu = wu + ulong(row) * rstride;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    uint sc_byte = 106u + (ib32 >> 1u), sc_sh = 4u * (ib32 & 1u);
    uint q_off = 2u + 8u * ib32 + 2u * l8, s_off = 74u + 4u * ib32 + l8;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
        ag = gf_iq3s_blk_mac(rbg + ulong(b) * 110ul, iq_gr->iq3s, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, ag);
        au = gf_iq3s_blk_mac(rbu + ulong(b) * 110ul, iq_gr->iq3s, ib32, l8, sc_byte, sc_sh, q_off, s_off, xa, xb4, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_iq2s_fast(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const GfIqGrids *iq_gr [[buffer(2)]], device const float *x [[buffer(3)]],
    device float *act [[buffer(4)]], constant GfGemvP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 82ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride, *rbu = wu + ulong(row) * rstride;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint ib32 = lane >> 2u, l8 = lane & 3u;
    uint q_off = 2u + 4u * ib32 + l8, s_off = 34u + 4u * ib32 + l8, ls_sh = 4u * (l8 >> 1u);
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
        float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
        #define GF_FGU_IQ2S(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 82ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint idx = uint(bp[q_off]) | (((uint(bp[66u + ib32]) >> (2u * l8)) & 3u) << 8u); \
            uint ls = (bp[74u + ib32] >> ls_sh) & 15u; \
            ulong g64 = iq_gr->iq2s[idx]; \
            uint sgn = bp[s_off]; \
            float4 w0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), (uint4(sgn) & uint4(1u, 2u, 4u, 8u)) != uint4(0u)); \
            float4 w1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), (uint4(sgn) & uint4(16u, 32u, 64u, 128u)) != uint4(0u)); \
            (ACC) = fma(d * (0.25f * (0.5f + float(ls))), dot(w0, xa) + dot(w1, xb4), (ACC)); \
        } while (0)
        GF_FGU_IQ2S(rbg, ag);
        GF_FGU_IQ2S(rbu, au);
        #undef GF_FGU_IQ2S
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_tq1_0_fast(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 8u;
    ulong rstride = ulong(bpr) * 54ul;
    device const uint8_t *rbg = wg + ulong(row) * rstride, *rbu = wu + ulong(row) * rstride;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint g4 = (lane & 7u) * 4u, ch0 = lane >> 3u;
    uint p3_ch0 = (ch0 == 0u) ? 1u : ((ch0 == 1u) ? 3u : ((ch0 == 2u) ? 9u : 27u));
    uint xoff2 = (lane < 8u) ? (32u + lane) : ((lane < 28u) ? (40u + (lane - 8u)) : (60u + (lane - 28u)));
    uint b2_off = (lane < 8u) ? (lane * 4u) : ((lane < 28u) ? (32u + ((lane - 8u) & 3u) * 4u) : 48u);
    uint p2_idx = (lane < 8u) ? 4u : ((lane < 28u) ? ((lane - 8u) >> 2u) : (lane - 28u));
    uint p3_ch2 = (p2_idx == 0u) ? 1u : ((p2_idx == 1u) ? 3u : ((p2_idx == 2u) ? 9u : ((p2_idx == 3u) ? 27u : 81u)));
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv0 = x4[b * 64u + ch0 * 8u + (lane & 7u)];
        float4 xv1 = x4[b * 64u + xoff2];
        #define GF_TQ10_FGU_DEC4(U32, P3) float4( \
            float(int((3u * (((U32) & 255u) * (P3) & 255u)) >> 8u) - 1), \
            float(int((3u * ((((U32) >> 8u) & 255u) * (P3) & 255u)) >> 8u) - 1), \
            float(int((3u * ((((U32) >> 16u) & 255u) * (P3) & 255u)) >> 8u) - 1), \
            float(int((3u * ((((U32) >> 24u) & 255u) * (P3) & 255u)) >> 8u) - 1))
        #define GF_TQ10_FGU_ROW(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 54ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 52u))); \
            uint w0 = gf_rd_u32_p(bp, g4); \
            uint w1 = gf_rd_u32_p(bp, b2_off); \
            (ACC) = fma(dot(GF_TQ10_FGU_DEC4(w0, p3_ch0), xv0) + dot(GF_TQ10_FGU_DEC4(w1, p3_ch2), xv1), d, (ACC)); \
        } while (0)
        GF_TQ10_FGU_ROW(rbg, ag);
        GF_TQ10_FGU_ROW(rbu, au);
        #undef GF_TQ10_FGU_ROW
        #undef GF_TQ10_FGU_DEC4
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_fgu_gguf_q1_0_fast(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint bpr = p.K >> 7u;
    ulong row_bytes = ulong(bpr) * 18ul;
    device const uint8_t *rbg = wg + ulong(row) * row_bytes;
    device const uint8_t *rbu = wu + ulong(row) * row_bytes;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    uint b_off = 2u + (lane >> 1u);
    uint nsh = (lane & 1u) * 4u;
    float ag = 0.0f, au = 0.0f;
    for (uint b = 0u; b < bpr; ++b) {
        float4 xv = x4[b * 32u + lane];
        #define GF_FGU_Q1_0(RB, ACC) do { \
            device const uint8_t *bp = (RB) + ulong(b) * 18ul; \
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
            uint nib = (uint(bp[b_off]) >> nsh) & 15u; \
            float dp = (select(-xv.x, xv.x, (nib & 1u) != 0u) + select(-xv.y, xv.y, (nib & 2u) != 0u)) \
                     + (select(-xv.z, xv.z, (nib & 4u) != 0u) + select(-xv.w, xv.w, (nib & 8u) != 0u)); \
            (ACC) = fma(d, dp, (ACC)); \
        } while (0)
        GF_FGU_Q1_0(rbg, ag);
        GF_FGU_Q1_0(rbu, au);
        #undef GF_FGU_Q1_0
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

struct GfFguFp4P { uint M; uint N; uint K; uint nv; uint ak; float gm0; float gm1; };
kernel void be_m_fgu_fp4_micro_fast(
    device const uint *gw [[buffer(0)]], device const uint8_t *gs [[buffer(1)]],
    device const uint *uw [[buffer(2)]], device const uint8_t *us [[buffer(3)]],
    device const float *x [[buffer(4)]], device float *act [[buffer(5)]],
    constant GfFguFp4P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    bool is_nv = (p.nv != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint n32 = p.K >> 5u;
    device const uint4 *wg = (device const uint4 *)(gw + ulong(row) * (p.K >> 3u));
    device const uint4 *wu = (device const uint4 *)(uw + ulong(row) * (p.K >> 3u));
    device const uint8_t *sg_p = gs + ulong(row) * gpr;
    device const uint8_t *su_p = us + ulong(row) * gpr;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float ag = 0.0f, au = 0.0f;
    for (uint i = lane; i < n32; i += 32u) {
        float4 xv0=x4[i*8u], xv1=x4[i*8u+1u], xv2=x4[i*8u+2u], xv3=x4[i*8u+3u], xv4=x4[i*8u+4u], xv5=x4[i*8u+5u], xv6=x4[i*8u+6u], xv7=x4[i*8u+7u];
        #define GF_FGU_FP4(WP, SP, ACC) do { \
            uint4 q = (WP)[i]; \
            float sca = is_nv ? gf_fp8_e4m3((SP)[i * 2u]) : gf_ue8m0((SP)[i]); \
            float scb = is_nv ? gf_fp8_e4m3((SP)[i * 2u + 1u]) : sca; \
            float d0 = dot(gf_e2m1x4_to_f4(q.x), xv0) + dot(gf_e2m1x4_to_f4(q.x >> 16u), xv1) \
                     + dot(gf_e2m1x4_to_f4(q.y), xv2) + dot(gf_e2m1x4_to_f4(q.y >> 16u), xv3); \
            float d1 = dot(gf_e2m1x4_to_f4(q.z), xv4) + dot(gf_e2m1x4_to_f4(q.z >> 16u), xv5) \
                     + dot(gf_e2m1x4_to_f4(q.w), xv6) + dot(gf_e2m1x4_to_f4(q.w >> 16u), xv7); \
            (ACC) = fma(d0, sca, fma(d1, scb, (ACC))); \
        } while (0)
        GF_FGU_FP4(wg, sg_p, ag);
        GF_FGU_FP4(wu, su_p, au);
        #undef GF_FGU_FP4
    }
    ag = simd_sum(ag) * p.gm0; au = simd_sum(au) * p.gm1;
    if (lane == 0u) act[ulong(m) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

/* 2j. Zero-CPU-Dequant Native Compressed GGUF Token Embedding Lookup (saves 1.3-2.5 GB RAM + 6.7x faster tied lm_head!) */
struct GfEmbP { uint M; uint H; uint kind; uint ext_gt; float scale; };
kernel void be_m_embed_gguf(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const int32_t *ids [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GfEmbP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, m = gid.y;
    if (h >= p.H || m >= p.M) return;
    ulong tok = ulong(max(ids[m], 0));
    float val = 0.0f;
    if (p.kind == 8u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint grp = r >> 6u, hi = (r >> 5u) & 1u, l = r & 31u;
        device const uint8_t *bp = w + (tok * bpr + b) * 144u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))), dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
        uint sc, mn; gf_q4k_sc(bp + 4u, grp * 2u + hi, sc, mn);
        uint8_t qb = bp[16u + grp * 32u + l];
        uint q = (hi == 0u) ? (qb & 15u) : (qb >> 4u);
        val = fma(d * float(sc), float(q), -dm * float(mn));
    } else if (p.kind == 10u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint hh = r >> 7u, sub = (r & 127u) >> 5u, l = r & 31u;
        device const uint8_t *bp = w + (tok * bpr + b) * 210u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u)));
        uint8_t ql = bp[hh * 64u + ((sub & 1u) * 32u) + l];
        uint8_t qh = bp[128u + hh * 32u + l];
        int q6 = int(((ql >> ((sub >= 2u) ? 4u : 0u)) & 15u) | (((qh >> (sub * 2u)) & 3u) << 4u)) - 32;
        int8_t sc = ((device const int8_t *)(bp + 192u))[hh * 8u + sub * 2u + (l >> 4u)];
        val = d * float(sc) * float(q6);
    } else if (p.kind == 7u) {
        uint bpr = p.H >> 5u, b = h >> 5u, l = h & 31u;
        device const uint8_t *bp = w + (tok * bpr + b) * 34u;
        val = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * float(((device const int8_t *)(bp + 2u))[l]);
    } else if (p.kind == 5u || p.kind == 12u) {
        uint bpr = p.H >> 5u, b = h >> 5u, l = h & 31u;
        device const uint8_t *bp = w + (tok * bpr + b) * 18u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint8_t qb = bp[2u + (l & 15u)];
        uint q = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        val = d * ((p.kind == 12u) ? float(kGfIq4Nl[q]) : float(int(q) - 8));
    } else if (p.kind == 19u && p.ext_gt == 16u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        device const uint8_t *bp = w + (tok * bpr + b) * 66u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint aux = gf_rd_u32(bp, 6u + 8u * g);
        uint signs = gf_ksigns((aux >> (7u * l)) & 127u);
        uint mag = uint((iq_gr->iq2xxs[bp[2u + 8u * g + l]] >> (8u * j)) & 255UL);
        val = d * (0.25f * (0.5f + float(aux >> 28u))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if (p.kind == 19u && p.ext_gt == 23u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint g = r >> 5u;
        device const uint8_t *bp = w + (tok * bpr + b) * 136u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint sh = gf_rd_u16(bp, 2u);
        uint sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4u);
        uint q = (bp[8u + 16u * g + (r & 15u)] >> (4u * ((r & 31u) >> 4u))) & 15u;
        val = d * float(int(sc) - 32) * float(kGfIq4Nl[q]);
    } else if (p.kind == 19u && p.ext_gt == 17u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        device const uint8_t *bp = w + (tok * bpr + b) * 74u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint q = gf_rd_u16(bp, 2u + 8u * g + 2u * l);
        uint ls = (bp[66u + g] >> (4u * (l >> 1u))) & 15u;
        uint signs = gf_ksigns(q >> 9u);
        uint mag = uint((iq_gr->iq2xs[q & 511u] >> (8u * j)) & 255UL);
        val = d * (0.25f * (0.5f + float(ls))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if (p.kind == 19u && p.ext_gt == 22u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        device const uint8_t *bp = w + (tok * bpr + b) * 82u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint idx = uint(bp[2u + 4u * g + l]) | (((uint(bp[66u + g]) >> (2u * l)) & 3u) << 8u);
        uint ls = (bp[74u + g] >> (4u * (l >> 1u))) & 15u;
        uint signs = bp[34u + 4u * g + l];
        uint mag = uint((iq_gr->iq2s[idx] >> (8u * j)) & 255UL);
        val = d * (0.25f * (0.5f + float(ls))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if (p.kind == 19u && p.ext_gt == 18u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        device const uint8_t *bp = w + (tok * bpr + b) * 98u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint aux = gf_rd_u32(bp, 66u + 4u * g);
        uint signs = gf_ksigns((aux >> (7u * l)) & 127u);
        uint mag = (iq_gr->iq3xxs[bp[2u + 8u * g + 2u * l + (j >> 2u)]] >> (8u * (j & 3u))) & 255u;
        val = d * (0.5f * (0.5f + float(aux >> 28u))) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if (p.kind == 19u && p.ext_gt == 21u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        device const uint8_t *bp = w + (tok * bpr + b) * 110u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint sc = (bp[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u;
        uint qh = bp[66u + g];
        uint sub = j >> 2u;
        uint idx = uint(bp[2u + 8u * g + 2u * l + sub]) | (((qh >> (2u * l + sub)) & 1u) << 8u);
        uint mag = (iq_gr->iq3s[idx] >> (8u * (j & 3u))) & 255u;
        uint signs = bp[74u + 4u * g + l];
        val = d * float(1u + 2u * sc) * float(mag) * (((signs >> j) & 1u) ? -1.0f : 1.0f);
    } else if (p.kind == 19u && p.ext_gt == 19u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        device const uint8_t *bp = w + (tok * bpr + b) * 50u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint qh = gf_rd_u16(bp, 34u + 2u * g);
        uint idx = uint(bp[2u + 4u * g + l]) | (((qh >> (3u * l)) & 7u) << 8u);
        float gv = float(int(int8_t((iq_gr->iq1s[idx] >> (8u * j)) & 255UL)));
        float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        val = d * float(2u * ((qh >> 12u) & 7u) + 1u) * (gv + delta);
    } else if (p.kind == 19u && p.ext_gt == 29u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        uint g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        device const uint8_t *bp = w + (tok * bpr + b) * 56u;
        ushort4 sv = *(device const packed_ushort4 *)(bp + 48u);
        float d = gf_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) |
                                   ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u)));
        uint sc_w = g >> 1u;
        uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w)));
        uint sc = (sw >> (6u * (g & 1u) + 3u * (l >> 1u))) & 7u;
        uint sh4 = 4u * (l & 1u);
        uint qh = bp[32u + 2u * g + (l >> 1u)];
        uint idx = uint(bp[4u * g + l]) | (((qh >> sh4) & 7u) << 8u);
        float gv = float(int(int8_t((iq_gr->iq1s[idx] >> (8u * j)) & 255UL)));
        float delta = (qh & (8u << sh4)) ? -0.125f : 0.125f;
        val = d * float(2u * sc + 1u) * (gv + delta);
    } else if (p.kind == 19u && p.ext_gt == 34u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        device const uint8_t *bp = w + (tok * bpr + b) * 54u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 52u)));
        uint byte_v, pw;
        if (r < 160u)      { byte_v = bp[r & 31u];                pw = r >> 5u; }
        else if (r < 240u) { uint rm = r - 160u; byte_v = bp[32u + (rm & 15u)]; pw = rm >> 4u; }
        else               { uint rm = r - 240u; byte_v = bp[48u + (rm & 3u)];  pw = rm >> 2u; }
        uint p3 = (pw == 0u) ? 1u : ((pw == 1u) ? 3u : ((pw == 2u) ? 9u : ((pw == 3u) ? 27u : 81u)));
        val = float(int((3u * ((byte_v * p3) & 255u)) >> 8u) - 1) * d;
    } else if (p.kind == 19u && p.ext_gt == 35u) {
        uint bpr = p.H >> 8u, b = h >> 8u, r = h & 255u;
        device const uint8_t *bp = w + (tok * bpr + b) * 66u;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 64u)));
        uint q = (bp[32u * (r >> 7u) + (r & 31u)] >> (2u * ((r & 127u) >> 5u))) & 3u;
        val = float(int(q) - 1) * d;
    } else if (p.kind == 19u && p.ext_gt == 39u) {
        uint bpr = p.H >> 5u, b = h >> 5u, l = h & 31u;
        device const uint8_t *bp = w + (tok * bpr + b) * 17u;
        float d = gf_ue8m0(bp[0]);
        uint8_t qb = bp[1u + (l & 15u)];
        uint nib = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        ushort hb = ((ushort(nib) & 0x0008u) << 12u) | ((ushort(nib) & 0x0007u) << 9u);
        val = float(as_type<half>(hb) * half(16384.0h)) * d;
    }
    out[ulong(m) * p.H + h] = val * p.scale;
}

/* ============================================================================
 * PART 3: 3D Sparse MoE Kernels for NVFP4/MXFP4, FP8, and GGUF (Q4_K/Q6_K/IQ4_NL/Q8_0/Q4_0)
 * ============================================================================ */
struct GfMoeP {
    uint top_k; uint N; uint K; uint bits; uint gs; uint bsz_row;
    uint ak; float rsc; uint has_sh; uint has_sg;
};

/* 3a. NVFP4/MXFP4 3D MoE Gate+Up+Act (M=1 fused top-K, per-expert inv_global_scale[E]!) */
kernel void be_m_moe_fp4_micro_gu(
    device const uint *gq [[buffer(0)]], device const uint8_t *gs_b [[buffer(1)]], device const float *g_gm [[buffer(2)]],
    device const uint *uq [[buffer(3)]], device const uint8_t *us_b [[buffer(4)]], device const float *u_gm [[buffer(5)]],
    device const int *top_ids [[buffer(6)]],
    device const float *x [[buffer(7)]],
    device float *act [[buffer(8)]],
    constant GfMoeP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, gslot = tgid.y;
    if (row >= p.N) return;
    uint m_tok = gslot / p.top_k;
    uint ex = uint(max(top_ids[gslot], 0));
    bool is_nv = (p.bits != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint n32 = p.K >> 5u;
    ulong er = ulong(ex) * p.N + row;
    device const uint4 *gw = (device const uint4 *)(gq + er * (p.K >> 3u));
    device const uint4 *uw = (device const uint4 *)(uq + er * (p.K >> 3u));
    device const uint8_t *gs = gs_b + er * gpr;
    device const uint8_t *us = us_b + er * gpr;
    device const float4 *x4 = (device const float4 *)(x + ulong(m_tok) * p.K);
    float ag = 0.0f, au = 0.0f;
    for (uint i = lane; i < n32; i += 32u) {
        float4 xv0 = x4[i * 8u + 0u], xv1 = x4[i * 8u + 1u], xv2 = x4[i * 8u + 2u], xv3 = x4[i * 8u + 3u];
        float4 xv4 = x4[i * 8u + 4u], xv5 = x4[i * 8u + 5u], xv6 = x4[i * 8u + 6u], xv7 = x4[i * 8u + 7u];
        #define GF_MFP4_D(W_P, S_P, A) do { \
            uint4 q = (W_P)[i]; \
            float sca = is_nv ? gf_fp8_e4m3((S_P)[i * 2u]) : gf_ue8m0((S_P)[i]); \
            float scb = is_nv ? gf_fp8_e4m3((S_P)[i * 2u + 1u]) : sca; \
            float d0 = dot(gf_e2m1x4_to_f4(q.x), xv0) + dot(gf_e2m1x4_to_f4(q.x >> 16u), xv1) \
                     + dot(gf_e2m1x4_to_f4(q.y), xv2) + dot(gf_e2m1x4_to_f4(q.y >> 16u), xv3); \
            float d1 = dot(gf_e2m1x4_to_f4(q.z), xv4) + dot(gf_e2m1x4_to_f4(q.z >> 16u), xv5) \
                     + dot(gf_e2m1x4_to_f4(q.w), xv6) + dot(gf_e2m1x4_to_f4(q.w >> 16u), xv7); \
            (A) = fma(d0, sca, fma(d1, scb, (A))); \
        } while (0)
        GF_MFP4_D(gw, gs, ag);
        GF_MFP4_D(uw, us, au);
        #undef GF_MFP4_D
    }
    ag = simd_sum(ag) * g_gm[ex];
    au = simd_sum(au) * u_gm[ex];
    if (lane == 0u) act[ulong(gslot) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

/* 3b. NVFP4/MXFP4 3D MoE Down + Weighted Combine + Optional Shared Add (M>=1!) */
kernel void be_m_moe_fp4_micro_dn(
    device const uint *dq [[buffer(0)]], device const uint8_t *ds_b [[buffer(1)]], device const float *d_gm [[buffer(2)]],
    device const int *top_ids [[buffer(3)]], device const float *top_w [[buffer(4)]],
    device const float *act [[buffer(5)]], device float *out [[buffer(6)]],
    device const float *sh_out [[buffer(7)]], device const float *sh_gate [[buffer(8)]],
    constant GfMoeP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m_tok = tgid.y;
    if (row >= p.N) return;
    bool is_nv = (p.bits != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint n32 = p.K >> 5u;
    float tot = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
        uint gslot = m_tok * p.top_k + s;
        uint ex = uint(max(top_ids[gslot], 0));
        float ew = top_w[gslot] * d_gm[ex];
        ulong er = ulong(ex) * p.N + row;
        device const uint4 *dw = (device const uint4 *)(dq + er * (p.K >> 3u));
        device const uint8_t *ds = ds_b + er * gpr;
        device const float4 *x4 = (device const float4 *)(act + ulong(gslot) * p.K);
        float acc = 0.0f;
        for (uint i = lane; i < n32; i += 32u) {
            uint4 q = dw[i];
            float sca = is_nv ? gf_fp8_e4m3(ds[i * 2u]) : gf_ue8m0(ds[i]);
            float scb = is_nv ? gf_fp8_e4m3(ds[i * 2u + 1u]) : sca;
            float d0 = dot(gf_e2m1x4_to_f4(q.x), x4[i*8u+0u]) + dot(gf_e2m1x4_to_f4(q.x >> 16u), x4[i*8u+1u])
                     + dot(gf_e2m1x4_to_f4(q.y), x4[i*8u+2u]) + dot(gf_e2m1x4_to_f4(q.y >> 16u), x4[i*8u+3u]);
            float d1 = dot(gf_e2m1x4_to_f4(q.z), x4[i*8u+4u]) + dot(gf_e2m1x4_to_f4(q.z >> 16u), x4[i*8u+5u])
                     + dot(gf_e2m1x4_to_f4(q.w), x4[i*8u+6u]) + dot(gf_e2m1x4_to_f4(q.w >> 16u), x4[i*8u+7u]);
            acc = fma(d0, sca, fma(d1, scb, acc));
        }
        tot = fma(simd_sum(acc), ew, tot);
    }
    if (lane == 0u) {
        float val = tot * p.rsc;
        if (p.has_sh != 0u) {
            float sh = sh_out[ulong(m_tok) * p.N + row];
            val += (p.has_sg != 0u) ? (gf_sigmoid(sh_gate[m_tok]) * sh) : sh;
        }
        out[ulong(m_tok) * p.N + row] = val;
    }
}

/* 3b1b. Strided-Slot Offload FP4 (MXFP4/NVFP4) 1-row/SG Micro Kernels (0-ULP bit-exact with be_m_moe_fp4_micro_{gu,dn}!) */
struct GfMoeOffFp4P {
    ulong slot_stride; ulong off_w0; ulong off_s0; ulong off_w1; ulong off_s1;
    uint top_k; uint N; uint K; uint bits; uint ak;
    float rsc; uint has_sh; uint has_sg; uint pad;
};
kernel void be_m_moe_offload_fp4_micro_gu(
    device const uint8_t *pool [[buffer(0)]],
    device const float *g_gm [[buffer(1)]],
    device const float *u_gm [[buffer(2)]],
    device const int *moe_slots [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device float *act [[buffer(6)]],
    constant GfMoeOffFp4P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, gslot = tgid.y;
    if (row >= p.N) return;
    uint m_tok = gslot / p.top_k;
    uint sid = uint(max(moe_slots[gslot], 0));
    uint ex = uint(max(top_ids[gslot], 0));
    ulong sb = ulong(sid) * p.slot_stride;
    bool is_nv = (p.bits != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint n32 = p.K >> 5u;
    device const uint4 *gw = (device const uint4 *)(((device const uint *)(pool + sb + p.off_w0)) + ulong(row) * (p.K >> 3u));
    device const uint4 *uw = (device const uint4 *)(((device const uint *)(pool + sb + p.off_w1)) + ulong(row) * (p.K >> 3u));
    device const uint8_t *gs = pool + sb + p.off_s0 + ulong(row) * gpr;
    device const uint8_t *us = pool + sb + p.off_s1 + ulong(row) * gpr;
    device const float4 *x4 = (device const float4 *)(x + ulong(m_tok) * p.K);
    float ag = 0.0f, au = 0.0f;
    for (uint i = lane; i < n32; i += 32u) {
        float4 xv0 = x4[i * 8u + 0u], xv1 = x4[i * 8u + 1u], xv2 = x4[i * 8u + 2u], xv3 = x4[i * 8u + 3u];
        float4 xv4 = x4[i * 8u + 4u], xv5 = x4[i * 8u + 5u], xv6 = x4[i * 8u + 6u], xv7 = x4[i * 8u + 7u];
        #define GF_OFF_MFP4_D(W_P, S_P, A) do { \
            uint4 q = (W_P)[i]; \
            float sca = is_nv ? gf_fp8_e4m3((S_P)[i * 2u]) : gf_ue8m0((S_P)[i]); \
            float scb = is_nv ? gf_fp8_e4m3((S_P)[i * 2u + 1u]) : sca; \
            float d0 = dot(gf_e2m1x4_to_f4(q.x), xv0) + dot(gf_e2m1x4_to_f4(q.x >> 16u), xv1) \
                     + dot(gf_e2m1x4_to_f4(q.y), xv2) + dot(gf_e2m1x4_to_f4(q.y >> 16u), xv3); \
            float d1 = dot(gf_e2m1x4_to_f4(q.z), xv4) + dot(gf_e2m1x4_to_f4(q.z >> 16u), xv5) \
                     + dot(gf_e2m1x4_to_f4(q.w), xv6) + dot(gf_e2m1x4_to_f4(q.w >> 16u), xv7); \
            (A) = fma(d0, sca, fma(d1, scb, (A))); \
        } while (0)
        GF_OFF_MFP4_D(gw, gs, ag);
        GF_OFF_MFP4_D(uw, us, au);
        #undef GF_OFF_MFP4_D
    }
    ag = simd_sum(ag) * g_gm[ex];
    au = simd_sum(au) * u_gm[ex];
    if (lane == 0u) act[ulong(gslot) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_moe_offload_fp4_micro_dn(
    device const uint8_t *pool [[buffer(0)]],
    device const float *d_gm [[buffer(1)]],
    device const int *moe_slots [[buffer(2)]],
    device const int *top_ids [[buffer(3)]],
    device const float *top_w [[buffer(4)]],
    device const float *act [[buffer(5)]],
    device float *out [[buffer(6)]],
    device const float *sh_out [[buffer(7)]],
    device const float *sh_gate [[buffer(8)]],
    constant GfMoeOffFp4P &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m_tok = tgid.y;
    if (row >= p.N) return;
    bool is_nv = (p.bits != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint n32 = p.K >> 5u;
    float tot = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
        uint gslot = m_tok * p.top_k + s;
        uint sid = uint(max(moe_slots[gslot], 0));
        uint ex = uint(max(top_ids[gslot], 0));
        float ew = top_w[gslot] * d_gm[ex];
        ulong sb = ulong(sid) * p.slot_stride;
        device const uint4 *dw = (device const uint4 *)(((device const uint *)(pool + sb + p.off_w0)) + ulong(row) * (p.K >> 3u));
        device const uint8_t *ds = pool + sb + p.off_s0 + ulong(row) * gpr;
        device const float4 *x4 = (device const float4 *)(act + ulong(gslot) * p.K);
        float acc = 0.0f;
        for (uint i = lane; i < n32; i += 32u) {
            uint4 q = dw[i];
            float sca = is_nv ? gf_fp8_e4m3(ds[i * 2u]) : gf_ue8m0(ds[i]);
            float scb = is_nv ? gf_fp8_e4m3(ds[i * 2u + 1u]) : sca;
            float d0 = dot(gf_e2m1x4_to_f4(q.x), x4[i*8u+0u]) + dot(gf_e2m1x4_to_f4(q.x >> 16u), x4[i*8u+1u])
                     + dot(gf_e2m1x4_to_f4(q.y), x4[i*8u+2u]) + dot(gf_e2m1x4_to_f4(q.y >> 16u), x4[i*8u+3u]);
            float d1 = dot(gf_e2m1x4_to_f4(q.z), x4[i*8u+4u]) + dot(gf_e2m1x4_to_f4(q.z >> 16u), x4[i*8u+5u])
                     + dot(gf_e2m1x4_to_f4(q.w), x4[i*8u+6u]) + dot(gf_e2m1x4_to_f4(q.w >> 16u), x4[i*8u+7u]);
            acc = fma(d0, sca, fma(d1, scb, acc));
        }
        tot = fma(simd_sum(acc), ew, tot);
    }
    if (lane == 0u) {
        float val = tot * p.rsc;
        if (p.has_sh != 0u) {
            float sh = sh_out[ulong(m_tok) * p.N + row];
            val += (p.has_sg != 0u) ? (gf_sigmoid(sh_gate[m_tok]) * sh) : sh;
        }
        out[ulong(m_tok) * p.N + row] = val;
    }
}
kernel void be_m_moe_mxfp8_gu(
    device const uint *gq [[buffer(0)]], device const uint8_t *gs_b [[buffer(1)]],
    device const uint *uq [[buffer(2)]], device const uint8_t *us_b [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device float *act [[buffer(6)]],
    constant GfMoeP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, gslot = tgid.y;
    if (row >= p.N) return;
    uint m_tok = gslot / p.top_k;
    uint ex = uint(max(top_ids[gslot], 0));
    uint n32 = p.K >> 5u;
    ulong er = ulong(ex) * p.N + row;
    device const uint4 *gw = (device const uint4 *)(((device const uint8_t *)gq) + er * p.K);
    device const uint4 *uw = (device const uint4 *)(((device const uint8_t *)uq) + er * p.K);
    device const uint8_t *gs = gs_b + er * n32;
    device const uint8_t *us = us_b + er * n32;
    device const float4 *x4 = (device const float4 *)(x + ulong(m_tok) * p.K);
    float ag = 0.0f, au = 0.0f;
    for (uint i = lane; i < n32; i += 32u) {
        float4 xv0 = x4[i * 8u + 0u], xv1 = x4[i * 8u + 1u], xv2 = x4[i * 8u + 2u], xv3 = x4[i * 8u + 3u];
        float4 xv4 = x4[i * 8u + 4u], xv5 = x4[i * 8u + 5u], xv6 = x4[i * 8u + 6u], xv7 = x4[i * 8u + 7u];
        #define GF_MFP8_D(W_P, S_P, A) do { \
            uint4 q0 = (W_P)[i * 2u + 0u], q1 = (W_P)[i * 2u + 1u]; \
            float sc = gf_ue8m0((S_P)[i]); \
            float d = dot(gf_fp8_e4m3x4_to_f4(q0.x), xv0) + dot(gf_fp8_e4m3x4_to_f4(q0.y), xv1) \
                    + dot(gf_fp8_e4m3x4_to_f4(q0.z), xv2) + dot(gf_fp8_e4m3x4_to_f4(q0.w), xv3) \
                    + dot(gf_fp8_e4m3x4_to_f4(q1.x), xv4) + dot(gf_fp8_e4m3x4_to_f4(q1.y), xv5) \
                    + dot(gf_fp8_e4m3x4_to_f4(q1.z), xv6) + dot(gf_fp8_e4m3x4_to_f4(q1.w), xv7); \
            (A) = fma(d, sc, (A)); \
        } while (0)
        GF_MFP8_D(gw, gs, ag);
        GF_MFP8_D(uw, us, au);
        #undef GF_MFP8_D
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(gslot) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

kernel void be_m_moe_mxfp8_dn(
    device const uint *dq [[buffer(0)]], device const uint8_t *ds_b [[buffer(1)]],
    device const int *top_ids [[buffer(2)]], device const float *top_w [[buffer(3)]],
    device const float *act [[buffer(4)]], device float *out [[buffer(5)]],
    device const float *sh_out [[buffer(6)]], device const float *sh_gate [[buffer(7)]],
    constant GfMoeP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m_tok = tgid.y;
    if (row >= p.N) return;
    uint n32 = p.K >> 5u;
    float tot = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
        uint gslot = m_tok * p.top_k + s;
        uint ex = uint(max(top_ids[gslot], 0));
        float ew = top_w[gslot];
        ulong er = ulong(ex) * p.N + row;
        device const uint4 *dw = (device const uint4 *)(((device const uint8_t *)dq) + er * p.K);
        device const uint8_t *ds = ds_b + er * n32;
        device const float4 *x4 = (device const float4 *)(act + ulong(gslot) * p.K);
        float acc = 0.0f;
        for (uint i = lane; i < n32; i += 32u) {
            uint4 q0 = dw[i * 2u + 0u], q1 = dw[i * 2u + 1u];
            float sc = gf_ue8m0(ds[i]);
            float d = dot(gf_fp8_e4m3x4_to_f4(q0.x), x4[i*8u+0u]) + dot(gf_fp8_e4m3x4_to_f4(q0.y), x4[i*8u+1u])
                    + dot(gf_fp8_e4m3x4_to_f4(q0.z), x4[i*8u+2u]) + dot(gf_fp8_e4m3x4_to_f4(q0.w), x4[i*8u+3u])
                    + dot(gf_fp8_e4m3x4_to_f4(q1.x), x4[i*8u+4u]) + dot(gf_fp8_e4m3x4_to_f4(q1.y), x4[i*8u+5u])
                    + dot(gf_fp8_e4m3x4_to_f4(q1.z), x4[i*8u+6u]) + dot(gf_fp8_e4m3x4_to_f4(q1.w), x4[i*8u+7u]);
            acc = fma(d, sc, acc);
        }
        tot = fma(simd_sum(acc), ew, tot);
    }
    if (lane == 0u) {
        float val = tot * p.rsc;
        if (p.has_sh != 0u) {
            float sh = sh_out[ulong(m_tok) * p.N + row];
            val += (p.has_sg != 0u) ? (gf_sigmoid(sh_gate[m_tok]) * sh) : sh;
        }
        out[ulong(m_tok) * p.N + row] = val;
    }
}

/* 3c. GGUF 3D MoE Exact M=1 & M=2..8 Verify Helpers (ALL 21 GGUF Codecs, 0-ULP M=1 == M=2..8, 16B loads!) */
__attribute__((always_inline)) inline void gf_moe_gguf_dot_fc(
    uint gt,
    device const uint8_t *rb0,
    device const uint8_t *rb1,
    bool do_two,
    device const GfIqGrids *iq_gr,
    device const float *xr,
    uint K,
    uint lane,
    thread float &a0,
    thread float &a1)
{
    device const float4 *x4 = (device const float4 *)xr;
    if (gt == 29u) {
        /* IQ1_M (56 B / 256): 1-load packed_ushort4 scales + 2x x4 loads (Stego-IQ1_MX!) */
        uint bpr = K >> 8u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        uint q_off = 4u * ib32 + l8;
        uint qh_off = 32u + 2u * ib32 + (l8 >> 1u);
        uint sh4 = 4u * (l8 & 1u);
        uint sc_w = ib32 >> 1u;
        uint sc_sh = 6u * (ib32 & 1u) + 3u * (l8 >> 1u);
        for (uint b = 0u; b < bpr; ++b) {
            uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
            float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
            float4 s4 = xa + xb4;
            float sx = (s4.x + s4.y) + (s4.z + s4.w);
            #define GF_M_IQ1M(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 56ul; \
                ushort4 sv = *(device const packed_ushort4 *)(bp + 48u); \
                float d = gf_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) | \
                                           ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u))); \
                uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w))); \
                uint sc = (sw >> sc_sh) & 7u; \
                uint qh = bp[qh_off]; \
                uint idx = uint(bp[q_off]) | (((qh >> sh4) & 7u) << 8u); \
                float db = d * float(2u * sc + 1u); \
                float delta = (qh & (8u << sh4)) ? -0.125f : 0.125f; \
                ulong g64 = iq_gr->iq1s[idx]; \
                float4 w0 = float4(as_type<char4>(uint(g64))); \
                float4 w1 = float4(as_type<char4>(uint(g64 >> 32u))); \
                (ACC) = fma(db, fma(delta, sx, dot(w0, xa) + dot(w1, xb4)), (ACC)); \
            } while (0)
            GF_M_IQ1M(rb0, a0);
            if (do_two) GF_M_IQ1M(rb1, a1);
            #undef GF_M_IQ1M
        }
    } else if (gt == 19u) {
        /* IQ1_S (50 B / 256) */
        uint bpr = K >> 8u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        uint q_off = 2u + 4u * ib32 + l8;
        uint qh_off = 34u + 2u * ib32;
        uint qh_sh = 3u * l8;
        for (uint b = 0u; b < bpr; ++b) {
            uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
            float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
            float4 s4 = xa + xb4;
            float sx = (s4.x + s4.y) + (s4.z + s4.w);
            #define GF_M_IQ1S(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 50ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                uint qh = gf_rd_u16(bp, qh_off); \
                uint idx = uint(bp[q_off]) | (((qh >> qh_sh) & 7u) << 8u); \
                float db = d * float(2u * ((qh >> 12u) & 7u) + 1u); \
                float delta = (qh & 0x8000u) ? -0.125f : 0.125f; \
                ulong g64 = iq_gr->iq1s[idx]; \
                float4 w0 = float4(as_type<char4>(uint(g64))); \
                float4 w1 = float4(as_type<char4>(uint(g64 >> 32u))); \
                (ACC) = fma(db, fma(delta, sx, dot(w0, xa) + dot(w1, xb4)), (ACC)); \
            } while (0)
            GF_M_IQ1S(rb0, a0);
            if (do_two) GF_M_IQ1S(rb1, a1);
            #undef GF_M_IQ1S
        }
    } else if (gt == 17u) {
        /* IQ2_XS (74 B / 256) */
        uint bpr = K >> 8u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        uint q_off = 2u + 8u * ib32 + 2u * l8;
        uint ls_sh = 4u * (l8 >> 1u);
        for (uint b = 0u; b < bpr; ++b) {
            uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
            float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
            #define GF_M_IQ2XS(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 74ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                uint q = gf_rd_u16(bp, q_off); \
                uint ls = (bp[66u + ib32] >> ls_sh) & 15u; \
                ulong g64 = iq_gr->iq2xs[q & 511u]; \
                uint sgn = gf_ksigns(q >> 9u); \
                float4 w0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u)); \
                float4 w1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u)); \
                (ACC) = fma(d * (0.25f * (0.5f + float(ls))), dot(w0, xa) + dot(w1, xb4), (ACC)); \
            } while (0)
            GF_M_IQ2XS(rb0, a0);
            if (do_two) GF_M_IQ2XS(rb1, a1);
            #undef GF_M_IQ2XS
        }
    } else if (gt == 22u) {
        /* IQ2_S (82 B / 256) */
        uint bpr = K >> 8u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        uint q_off = 2u + 4u * ib32 + l8;
        uint s_off = 34u + 4u * ib32 + l8;
        uint ls_sh = 4u * (l8 >> 1u);
        for (uint b = 0u; b < bpr; ++b) {
            uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
            float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
            #define GF_M_IQ2S(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 82ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                uint idx = uint(bp[q_off]) | (((uint(bp[66u + ib32]) >> (2u * l8)) & 3u) << 8u); \
                uint ls = (bp[74u + ib32] >> ls_sh) & 15u; \
                ulong g64 = iq_gr->iq2s[idx]; \
                uint sgn = bp[s_off]; \
                float4 w0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u)); \
                float4 w1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u)); \
                (ACC) = fma(d * (0.25f * (0.5f + float(ls))), dot(w0, xa) + dot(w1, xb4), (ACC)); \
            } while (0)
            GF_M_IQ2S(rb0, a0);
            if (do_two) GF_M_IQ2S(rb1, a1);
            #undef GF_M_IQ2S
        }
    } else if (gt == 21u) {
        /* IQ3_S (110 B / 256) */
        uint bpr = K >> 8u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        uint sc_byte = 106u + (ib32 >> 1u), sc_sh = 4u * (ib32 & 1u);
        uint q_off = 2u + 8u * ib32 + 2u * l8;
        uint s_off = 74u + 4u * ib32 + l8;
        for (uint b = 0u; b < bpr; ++b) {
            uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
            float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
            #define GF_M_IQ3S(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 110ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                uint sc = (bp[sc_byte] >> sc_sh) & 15u; \
                uint qh = bp[66u + ib32]; \
                uint i0 = uint(bp[q_off])      | (((qh >> (2u * l8)) & 1u) << 8u); \
                uint i1 = uint(bp[q_off + 1u]) | (((qh >> (2u * l8 + 1u)) & 1u) << 8u); \
                uint g0 = iq_gr->iq3s[i0], g1 = iq_gr->iq3s[i1]; \
                uint sgn = bp[s_off]; \
                float4 w0 = float4(as_type<uchar4>(g0)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u)); \
                float4 w1 = float4(as_type<uchar4>(g1)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u)); \
                (ACC) = fma(d * float(1u + 2u * sc), dot(w0, xa) + dot(w1, xb4), (ACC)); \
            } while (0)
            GF_M_IQ3S(rb0, a0);
            if (do_two) GF_M_IQ3S(rb1, a1);
            #undef GF_M_IQ3S
        }
    } else if (gt == 16u) {
        /* IQ2_XXS (66 B / 256) */
        uint bpr = K >> 8u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        for (uint b = 0u; b < bpr; ++b) {
            uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
            float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
            #define GF_M_IQ2XXS(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 66ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                uint aux32 = gf_rd_u32(bp, 6u + ib32 * 8u); \
                float db = d * (0.25f * (0.5f + float(aux32 >> 28u))); \
                ulong g64 = iq_gr->iq2xxs[bp[2u + ib32 * 8u + l8]]; \
                uint sgn = gf_ksigns((aux32 >> (7u * l8)) & 127u); \
                float4 w0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u)); \
                float4 w1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u)); \
                (ACC) = fma(db, dot(w0, xa) + dot(w1, xb4), (ACC)); \
            } while (0)
            GF_M_IQ2XXS(rb0, a0);
            if (do_two) GF_M_IQ2XXS(rb1, a1);
            #undef GF_M_IQ2XXS
        }
    } else if (gt == 18u) {
        /* IQ3_XXS (98 B / 256) */
        uint bpr = K >> 8u;
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        for (uint b = 0u; b < bpr; ++b) {
            uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
            float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
            #define GF_M_IQ3XXS(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 98ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                uint aux = gf_rd_u32(bp, 66u + ib32 * 4u); \
                float db = d * (0.5f * (0.5f + float(aux >> 28u))); \
                uint g0 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u]]; \
                uint g1 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u + 1u]]; \
                uint sgn = gf_ksigns((aux >> (7u * l8)) & 127u); \
                float4 w0 = float4(as_type<uchar4>(g0)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u)); \
                float4 w1 = float4(as_type<uchar4>(g1)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u)); \
                (ACC) = fma(db, dot(w0, xa) + dot(w1, xb4), (ACC)); \
            } while (0)
            GF_M_IQ3XXS(rb0, a0);
            if (do_two) GF_M_IQ3XXS(rb1, a1);
            #undef GF_M_IQ3XXS
        }
    } else if (gt == 23u) {
        /* IQ4_XS (136 B / 256) */
        uint bpr = K >> 8u;
        uint g = lane >> 2u, l4 = (lane & 3u) * 4u;
        uint sc_byte = 4u + (g >> 1u), sc_sh = 4u * (g & 1u), h_sh = 2u * g, q_off = 8u + 16u * g + l4;
        for (uint b = 0u; b < bpr; ++b) {
            uint kb = b * 256u + g * 32u + l4;
            float4 xlo = *(device const float4 *)(xr + kb);
            float4 xhi = *(device const float4 *)(xr + kb + 16u);
            #define GF_M_IQ4XS(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 136ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                uint h = gf_rd_u16(bp, 2u); \
                uint sc = ((bp[sc_byte] >> sc_sh) & 15u) | (((h >> h_sh) & 3u) << 4u); \
                uint q4 = gf_rd_u32(bp, q_off); \
                float4 vlo = float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]), \
                                    float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u])); \
                float4 vhi = float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]), \
                                    float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u])); \
                (ACC) = fma(d * float(int(sc) - 32), dot(vlo, xlo) + dot(vhi, xhi), (ACC)); \
            } while (0)
            GF_M_IQ4XS(rb0, a0);
            if (do_two) GF_M_IQ4XS(rb1, a1);
            #undef GF_M_IQ4XS
        }
    } else if (gt == 34u) {
        /* TQ1_0 (54 B / 256): vectorized 2x float4 */
        uint bpr = K >> 8u;
        uint g4 = (lane & 7u) * 4u;
        uint ch0 = lane >> 3u;
        uint p3_ch0 = (ch0 == 0u) ? 1u : ((ch0 == 1u) ? 3u : ((ch0 == 2u) ? 9u : 27u));
        uint xoff2 = (lane < 8u) ? (32u + lane) : ((lane < 28u) ? (40u + (lane - 8u)) : (60u + (lane - 28u)));
        uint b2_off = (lane < 8u) ? (lane * 4u) : ((lane < 28u) ? (32u + ((lane - 8u) & 3u) * 4u) : 48u);
        uint p2_idx = (lane < 8u) ? 4u : ((lane < 28u) ? ((lane - 8u) >> 2u) : (lane - 28u));
        uint p3_ch2 = (p2_idx == 0u) ? 1u : ((p2_idx == 1u) ? 3u : ((p2_idx == 2u) ? 9u : ((p2_idx == 3u) ? 27u : 81u)));
        for (uint b = 0u; b < bpr; ++b) {
            float4 xv0 = x4[b * 64u + ch0 * 8u + (lane & 7u)];
            float4 xv1 = x4[b * 64u + xoff2];
            #define GF_M_TQ10_DEC4(U32, P3) float4( \
                float(int((3u * (((U32) & 255u) * (P3) & 255u)) >> 8u) - 1), \
                float(int((3u * ((((U32) >> 8u) & 255u) * (P3) & 255u)) >> 8u) - 1), \
                float(int((3u * ((((U32) >> 16u) & 255u) * (P3) & 255u)) >> 8u) - 1), \
                float(int((3u * ((((U32) >> 24u) & 255u) * (P3) & 255u)) >> 8u) - 1))
            #define GF_M_TQ10(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 54ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 52u))); \
                uint w0 = gf_rd_u32(bp, g4), w1 = gf_rd_u32(bp, b2_off); \
                (ACC) = fma(dot(GF_M_TQ10_DEC4(w0, p3_ch0), xv0) + dot(GF_M_TQ10_DEC4(w1, p3_ch2), xv1), d, (ACC)); \
            } while (0)
            GF_M_TQ10(rb0, a0);
            if (do_two) GF_M_TQ10(rb1, a1);
            #undef GF_M_TQ10
            #undef GF_M_TQ10_DEC4
        }
    } else if (gt == 35u) {
        /* TQ2_0 (66 B / 256): vectorized 2x float4 */
        uint bpr = K >> 8u;
        uint hh = lane >> 4u;
        uint sh_base = ((lane >> 3u) & 1u) * 4u;
        uint l4 = (lane & 7u) * 4u;
        uint xoff0 = hh * 32u + ((lane >> 3u) & 1u) * 16u + (lane & 7u);
        for (uint b = 0u; b < bpr; ++b) {
            float4 xv0 = x4[b * 64u + xoff0];
            float4 xv1 = x4[b * 64u + xoff0 + 8u];
            #define GF_M_TQ20(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 66ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 64u))); \
                uint q4 = gf_rd_u32(bp, hh * 32u + l4); \
                float4 w0 = float4(float(int(((q4 >> (0u + sh_base)) & 3u)) - 1), float(int(((q4 >> (8u + sh_base)) & 3u)) - 1), \
                                   float(int(((q4 >> (16u + sh_base)) & 3u)) - 1), float(int(((q4 >> (24u + sh_base)) & 3u)) - 1)); \
                float4 w1 = float4(float(int(((q4 >> (2u + sh_base)) & 3u)) - 1), float(int(((q4 >> (10u + sh_base)) & 3u)) - 1), \
                                   float(int(((q4 >> (18u + sh_base)) & 3u)) - 1), float(int(((q4 >> (26u + sh_base)) & 3u)) - 1)); \
                (ACC) = fma(dot(w0, xv0) + dot(w1, xv1), d, (ACC)); \
            } while (0)
            GF_M_TQ20(rb0, a0);
            if (do_two) GF_M_TQ20(rb1, a1);
            #undef GF_M_TQ20
        }
    } else if (gt == 39u) {
        /* GGUF MXFP4 (17 B / 32 weights): 16B packed_uint4 + branchless E2M1 */
        uint bpr = K >> 5u;
        for (uint b = lane; b < bpr; b += 32u) {
            float4 x0 = x4[b * 8u + 0u], x1 = x4[b * 8u + 1u], x2 = x4[b * 8u + 2u], x3 = x4[b * 8u + 3u];
            float4 x4v = x4[b * 8u + 4u], x5 = x4[b * 8u + 5u], x6 = x4[b * 8u + 6u], x7 = x4[b * 8u + 7u];
            #define GF_M_MXFP4(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 17ul; \
                float sc = gf_ue8m0(bp[0]); \
                uint qx = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u)); \
                uint qy = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u)); \
                uint qz = as_type<uint>(*(device const packed_uchar4 *)(bp + 9u)); \
                uint qw = as_type<uint>(*(device const packed_uchar4 *)(bp + 13u)); \
                float dp = dot(gf_e2m1_lo4_to_f4(qx), x0) + dot(gf_e2m1_lo4_to_f4(qy), x1) \
                         + dot(gf_e2m1_lo4_to_f4(qz), x2) + dot(gf_e2m1_lo4_to_f4(qw), x3) \
                         + dot(gf_e2m1_hi4_to_f4(qx), x4v) + dot(gf_e2m1_hi4_to_f4(qy), x5) \
                         + dot(gf_e2m1_hi4_to_f4(qz), x6) + dot(gf_e2m1_hi4_to_f4(qw), x7); \
                (ACC) = fma(dp, sc, (ACC)); \
            } while (0)
            GF_M_MXFP4(rb0, a0);
            if (do_two) GF_M_MXFP4(rb1, a1);
            #undef GF_M_MXFP4
        }
    } else if (gt == 8u) {
        /* Q8_0 (34 B / 32): 4 lanes/block, coalesced 16B float4 x loads! */
        uint bpr = K >> 5u;
        uint q_in = (lane & 3u) * 8u;
        for (uint blk0 = 0u; blk0 < bpr; blk0 += 8u) {
            uint b = blk0 + (lane >> 2u);
            if (b < bpr) {
                uint xoff = b * 8u + (lane & 3u) * 2u;
                float4 xa = x4[xoff], xb4 = x4[xoff + 1u];
                #define GF_M_Q80(RB, ACC) do { \
                    device const uint8_t *bp = (RB) + ulong(b) * 34ul; \
                    float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                    float4 w0 = float4(as_type<char4>(gf_rd_u32(bp, 2u + q_in))); \
                    float4 w1 = float4(as_type<char4>(gf_rd_u32(bp, 6u + q_in))); \
                    (ACC) = fma(d, dot(w0, xa) + dot(w1, xb4), (ACC)); \
                } while (0)
                GF_M_Q80(rb0, a0);
                if (do_two) GF_M_Q80(rb1, a1);
                #undef GF_M_Q80
            }
        }
    } else if (gt == 12u) {
        /* Q4_K (144 B / 256) */
        uint bpr = K >> 8u, grp = lane >> 3u, in_g = (lane & 7u) * 4u;
        for (uint b = 0u; b < bpr; ++b) {
            uint kb = b * 256u + grp * 64u + in_g;
            float4 xlo = *(device const float4 *)(xr + kb);
            float4 xhi = *(device const float4 *)(xr + kb + 32u);
            float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w), sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
            #define GF_M_Q4K(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 144ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))), dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
                uint sl, ml, sh, mh; gf_q4k_sc(bp + 4u, grp*2u, sl, ml); gf_q4k_sc(bp + 4u, grp*2u+1u, sh, mh); \
                uint q4 = gf_rd_u32(bp, 16u + grp * 32u + in_g); \
                float4 vlo = float4(float(q4&15u), float((q4>>8u)&15u), float((q4>>16u)&15u), float((q4>>24u)&15u)); \
                float4 vhi = float4(float((q4>>4u)&15u), float((q4>>12u)&15u), float((q4>>20u)&15u), float((q4>>28u)&15u)); \
                (ACC) = fma(d*float(sl), dot(vlo, xlo), fma(-dm*float(ml), sxl, fma(d*float(sh), dot(vhi, xhi), fma(-dm*float(mh), sxh, (ACC))))); \
            } while (0)
            GF_M_Q4K(rb0, a0);
            if (do_two) GF_M_Q4K(rb1, a1);
            #undef GF_M_Q4K
        }
    } else if (gt == 13u) {
        /* Q5_K (176 B / 256) */
        uint bpr = K >> 8u, grp = lane >> 3u, in_g = (lane & 7u) * 4u;
        uint hb0 = grp * 2u, hb1 = grp * 2u + 1u;
        for (uint b = 0u; b < bpr; ++b) {
            uint kb = b * 256u + grp * 64u + in_g;
            float4 xlo = *(device const float4 *)(xr + kb);
            float4 xhi = *(device const float4 *)(xr + kb + 32u);
            float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w), sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w);
            #define GF_M_Q5K(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 176ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))), dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
                uint sl, ml, sh, mh; gf_q4k_sc(bp + 4u, hb0, sl, ml); gf_q4k_sc(bp + 4u, hb1, sh, mh); \
                uint qh4 = gf_rd_u32(bp, 16u + in_g); \
                uint q4 = gf_rd_u32(bp, 48u + grp * 32u + in_g); \
                float4 vlo = float4(float((q4 & 15u) | (((qh4 >> (0u + hb0)) & 1u) << 4u)), \
                                    float(((q4 >> 8u) & 15u) | (((qh4 >> (8u + hb0)) & 1u) << 4u)), \
                                    float(((q4 >> 16u) & 15u) | (((qh4 >> (16u + hb0)) & 1u) << 4u)), \
                                    float(((q4 >> 24u) & 15u) | (((qh4 >> (24u + hb0)) & 1u) << 4u))); \
                float4 vhi = float4(float(((q4 >> 4u) & 15u) | (((qh4 >> (0u + hb1)) & 1u) << 4u)), \
                                    float(((q4 >> 12u) & 15u) | (((qh4 >> (8u + hb1)) & 1u) << 4u)), \
                                    float(((q4 >> 20u) & 15u) | (((qh4 >> (16u + hb1)) & 1u) << 4u)), \
                                    float(((q4 >> 28u) & 15u) | (((qh4 >> (24u + hb1)) & 1u) << 4u))); \
                (ACC) = fma(d*float(sl), dot(vlo, xlo), fma(-dm*float(ml), sxl, fma(d*float(sh), dot(vhi, xhi), fma(-dm*float(mh), sxh, (ACC))))); \
            } while (0)
            GF_M_Q5K(rb0, a0);
            if (do_two) GF_M_Q5K(rb1, a1);
            #undef GF_M_Q5K
        }
    } else if (gt == 14u) {
        /* Q6_K (210 B / 256): coalesced 2x float4 loads */
        uint bpr = K >> 8u;
        uint hh = lane >> 4u, qp = (lane >> 3u) & 1u, l4 = (lane & 7u) * 4u;
        uint ql_off = hh * 64u + qp * 32u + l4;
        uint qh_off = 128u + hh * 32u + l4;
        uint sc_lo_i = hh * 8u + qp * 2u + (l4 >> 4u);
        uint sh_lo = qp * 2u, sh_hi = 4u + qp * 2u;
        for (uint b = 0u; b < bpr; ++b) {
            uint kb = b * 256u + hh * 128u + qp * 32u + l4;
            float4 xlo = *(device const float4 *)(xr + kb);
            float4 xhi = *(device const float4 *)(xr + kb + 64u);
            #define GF_M_Q6K(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 210ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u))); \
                device const int8_t *sc = (device const int8_t *)(bp + 192u); \
                uint ql4 = gf_rd_u32(bp, ql_off), qh4 = gf_rd_u32(bp, qh_off); \
                float4 vlo = float4(float(int((ql4 & 15u) | (((qh4 >> (0u + sh_lo)) & 3u) << 4u)) - 32), \
                                    float(int(((ql4 >> 8u) & 15u) | (((qh4 >> (8u + sh_lo)) & 3u) << 4u)) - 32), \
                                    float(int(((ql4 >> 16u) & 15u) | (((qh4 >> (16u + sh_lo)) & 3u) << 4u)) - 32), \
                                    float(int(((ql4 >> 24u) & 15u) | (((qh4 >> (24u + sh_lo)) & 3u) << 4u)) - 32)); \
                float4 vhi = float4(float(int(((ql4 >> 4u) & 15u) | (((qh4 >> (0u + sh_hi)) & 3u) << 4u)) - 32), \
                                    float(int(((ql4 >> 12u) & 15u) | (((qh4 >> (8u + sh_hi)) & 3u) << 4u)) - 32), \
                                    float(int(((ql4 >> 20u) & 15u) | (((qh4 >> (16u + sh_hi)) & 3u) << 4u)) - 32), \
                                    float(int(((ql4 >> 28u) & 15u) | (((qh4 >> (24u + sh_hi)) & 3u) << 4u)) - 32)); \
                (ACC) = fma(d, fma(float(sc[sc_lo_i]), dot(vlo, xlo), float(sc[sc_lo_i + 4u]) * dot(vhi, xhi)), (ACC)); \
            } while (0)
            GF_M_Q6K(rb0, a0);
            if (do_two) GF_M_Q6K(rb1, a1);
            #undef GF_M_Q6K
        }
    } else if (gt == 10u) {
        /* Q2_K (84 B / 256) */
        uint bpr = K >> 8u;
        uint g = lane >> 4u, s2 = (lane >> 3u) & 1u, l4 = (lane & 7u) * 4u;
        uint s0 = s2 * 2u, s1 = s0 + 1u;
        for (uint b = 0u; b < bpr; ++b) {
            uint kb = b * 256u + g * 128u + s0 * 32u + l4;
            float4 xa = *(device const float4 *)(xr + kb);
            float4 xb4 = *(device const float4 *)(xr + kb + 32u);
            float sxa = (xa.x + xa.y) + (xa.z + xa.w), sxb = (xb4.x + xb4.y) + (xb4.z + xb4.w);
            #define GF_M_Q2K(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 84ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 80u))), dm = gf_fp16(uint16_t(gf_rd_u16(bp, 82u))); \
                uint8_t sc0 = bp[g * 8u + s0 * 2u + (l4 >> 4u)], sc1 = bp[g * 8u + s1 * 2u + (l4 >> 4u)]; \
                uint q4 = gf_rd_u32(bp, 16u + g * 32u + l4); \
                float4 v0 = float4(float((q4 >> (0u + 2u*s0)) & 3u), float((q4 >> (8u + 2u*s0)) & 3u), \
                                   float((q4 >> (16u + 2u*s0)) & 3u), float((q4 >> (24u + 2u*s0)) & 3u)); \
                float4 v1 = float4(float((q4 >> (0u + 2u*s1)) & 3u), float((q4 >> (8u + 2u*s1)) & 3u), \
                                   float((q4 >> (16u + 2u*s1)) & 3u), float((q4 >> (24u + 2u*s1)) & 3u)); \
                (ACC) = fma(d*float(sc0&15u), dot(v0, xa), fma(-dm*float(sc0>>4u), sxa, \
                        fma(d*float(sc1&15u), dot(v1, xb4), fma(-dm*float(sc1>>4u), sxb, (ACC))))); \
            } while (0)
            GF_M_Q2K(rb0, a0);
            if (do_two) GF_M_Q2K(rb1, a1);
            #undef GF_M_Q2K
        }
    } else if (gt == 11u) {
        /* Q3_K (110 B / 256) */
        uint bpr = K >> 8u;
        uint g = lane >> 4u, s2 = (lane >> 3u) & 1u, l4 = (lane & 7u) * 4u;
        uint s0 = s2 * 2u, s1 = s0 + 1u;
        uint is0 = g * 8u + s0 * 2u + (l4 >> 4u), is1 = g * 8u + s1 * 2u + (l4 >> 4u);
        for (uint b = 0u; b < bpr; ++b) {
            uint kb = b * 256u + g * 128u + s0 * 32u + l4;
            float4 xa = *(device const float4 *)(xr + kb);
            float4 xb4 = *(device const float4 *)(xr + kb + 32u);
            #define GF_M_Q3K(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 110ul; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 108u))); \
                device const uint8_t *sc12 = bp + 96u; \
                uint lo0 = (is0 < 8u) ? (sc12[is0] & 15u) : ((sc12[is0 - 8u] >> 4u) & 15u); \
                uint hi0 = (sc12[8u + (is0 & 3u)] >> (2u * (is0 >> 2u))) & 3u; \
                uint lo1 = (is1 < 8u) ? (sc12[is1] & 15u) : ((sc12[is1 - 8u] >> 4u) & 15u); \
                uint hi1 = (sc12[8u + (is1 & 3u)] >> (2u * (is1 >> 2u))) & 3u; \
                uint qhw = gf_rd_u32(bp, l4), qsw = gf_rd_u32(bp, 32u + g * 32u + l4); \
                float4 v0 = float4(float(int(((qsw >> (0u + 2u*s0)) & 3u) | (((qhw >> (0u + 4u*g + s0)) & 1u) << 2u)) - 4), \
                                   float(int(((qsw >> (8u + 2u*s0)) & 3u) | (((qhw >> (8u + 4u*g + s0)) & 1u) << 2u)) - 4), \
                                   float(int(((qsw >> (16u + 2u*s0)) & 3u) | (((qhw >> (16u + 4u*g + s0)) & 1u) << 2u)) - 4), \
                                   float(int(((qsw >> (24u + 2u*s0)) & 3u) | (((qhw >> (24u + 4u*g + s0)) & 1u) << 2u)) - 4)); \
                float4 v1 = float4(float(int(((qsw >> (0u + 2u*s1)) & 3u) | (((qhw >> (0u + 4u*g + s1)) & 1u) << 2u)) - 4), \
                                   float(int(((qsw >> (8u + 2u*s1)) & 3u) | (((qhw >> (8u + 4u*g + s1)) & 1u) << 2u)) - 4), \
                                   float(int(((qsw >> (16u + 2u*s1)) & 3u) | (((qhw >> (16u + 4u*g + s1)) & 1u) << 2u)) - 4), \
                                   float(int(((qsw >> (24u + 2u*s1)) & 3u) | (((qhw >> (24u + 4u*g + s1)) & 1u) << 2u)) - 4)); \
                (ACC) = fma(d, fma(float(int(lo0 | (hi0 << 4u)) - 32), dot(v0, xa), float(int(lo1 | (hi1 << 4u)) - 32) * dot(v1, xb4)), (ACC)); \
            } while (0)
            GF_M_Q3K(rb0, a0);
            if (do_two) GF_M_Q3K(rb1, a1);
            #undef GF_M_Q3K
        }
    } else if (gt == 3u) {
        /* Q4_1 (20 B / 32) */
        uint bpr = K >> 5u;
        for (uint b = lane; b < bpr; b += 32u) {
            float4 x0=x4[b*8u], x1=x4[b*8u+1u], x2=x4[b*8u+2u], x3=x4[b*8u+3u], x4v=x4[b*8u+4u], x5=x4[b*8u+5u], x6=x4[b*8u+6u], x7=x4[b*8u+7u];
            float4 s4 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            float sx = (s4.x + s4.y) + (s4.z + s4.w);
            #define GF_M_Q41(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 20ul; \
                float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))), mn = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
                uint w0=gf_rd_u32(bp,4u), w1=gf_rd_u32(bp,8u), w2=gf_rd_u32(bp,12u), w3=gf_rd_u32(bp,16u); \
                float dp = dot(float4(float(w0&15u), float((w0>>8u)&15u), float((w0>>16u)&15u), float((w0>>24u)&15u)), x0) \
                         + dot(float4(float(w1&15u), float((w1>>8u)&15u), float((w1>>16u)&15u), float((w1>>24u)&15u)), x1) \
                         + dot(float4(float(w2&15u), float((w2>>8u)&15u), float((w2>>16u)&15u), float((w2>>24u)&15u)), x2) \
                         + dot(float4(float(w3&15u), float((w3>>8u)&15u), float((w3>>16u)&15u), float((w3>>24u)&15u)), x3) \
                         + dot(float4(float((w0>>4u)&15u), float((w0>>12u)&15u), float((w0>>20u)&15u), float((w0>>28u)&15u)), x4v) \
                         + dot(float4(float((w1>>4u)&15u), float((w1>>12u)&15u), float((w1>>20u)&15u), float((w1>>28u)&15u)), x5) \
                         + dot(float4(float((w2>>4u)&15u), float((w2>>12u)&15u), float((w2>>20u)&15u), float((w2>>28u)&15u)), x6) \
                         + dot(float4(float((w3>>4u)&15u), float((w3>>12u)&15u), float((w3>>20u)&15u), float((w3>>28u)&15u)), x7); \
                (ACC) = fma(dp, sc, fma(sx, mn, (ACC))); \
            } while (0)
            GF_M_Q41(rb0, a0);
            if (do_two) GF_M_Q41(rb1, a1);
            #undef GF_M_Q41
        }
    } else if (gt == 6u || gt == 7u) {
        /* Q5_0 (22 B / 32) & Q5_1 (24 B / 32) */
        bool is_51 = (gt == 7u);
        uint bpr = K >> 5u;
        for (uint b = lane; b < bpr; b += 32u) {
            float4 x0=x4[b*8u], x1=x4[b*8u+1u], x2=x4[b*8u+2u], x3=x4[b*8u+3u], x4v=x4[b*8u+4u], x5=x4[b*8u+5u], x6=x4[b*8u+6u], x7=x4[b*8u+7u];
            float4 s4 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            float sx = (s4.x + s4.y) + (s4.z + s4.w);
            #define GF_M_Q5X(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * (is_51 ? 24ul : 22ul); \
                float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                float mn = is_51 ? gf_fp16(uint16_t(gf_rd_u16(bp, 2u))) : (-16.0f * sc); \
                uint qh = gf_rd_u32(bp, is_51 ? 4u : 2u); \
                uint qo = is_51 ? 8u : 6u; \
                uint w0=gf_rd_u32(bp,qo), w1=gf_rd_u32(bp,qo+4u), w2=gf_rd_u32(bp,qo+8u), w3=gf_rd_u32(bp,qo+12u); \
                float dp = dot(float4(float((w0&15u)|(((qh>>0u)&1u)<<4u)), float(((w0>>8u)&15u)|(((qh>>1u)&1u)<<4u)), float(((w0>>16u)&15u)|(((qh>>2u)&1u)<<4u)), float(((w0>>24u)&15u)|(((qh>>3u)&1u)<<4u))), x0) \
                         + dot(float4(float((w1&15u)|(((qh>>4u)&1u)<<4u)), float(((w1>>8u)&15u)|(((qh>>5u)&1u)<<4u)), float(((w1>>16u)&15u)|(((qh>>6u)&1u)<<4u)), float(((w1>>24u)&15u)|(((qh>>7u)&1u)<<4u))), x1) \
                         + dot(float4(float((w2&15u)|(((qh>>8u)&1u)<<4u)), float(((w2>>8u)&15u)|(((qh>>9u)&1u)<<4u)), float(((w2>>16u)&15u)|(((qh>>10u)&1u)<<4u)), float(((w2>>24u)&15u)|(((qh>>11u)&1u)<<4u))), x2) \
                         + dot(float4(float((w3&15u)|(((qh>>12u)&1u)<<4u)), float(((w3>>8u)&15u)|(((qh>>13u)&1u)<<4u)), float(((w3>>16u)&15u)|(((qh>>14u)&1u)<<4u)), float(((w3>>24u)&15u)|(((qh>>15u)&1u)<<4u))), x3) \
                         + dot(float4(float(((w0>>4u)&15u)|(((qh>>16u)&1u)<<4u)), float(((w0>>12u)&15u)|(((qh>>17u)&1u)<<4u)), float(((w0>>20u)&15u)|(((qh>>18u)&1u)<<4u)), float(((w0>>28u)&15u)|(((qh>>19u)&1u)<<4u))), x4v) \
                         + dot(float4(float(((w1>>4u)&15u)|(((qh>>20u)&1u)<<4u)), float(((w1>>12u)&15u)|(((qh>>21u)&1u)<<4u)), float(((w1>>20u)&15u)|(((qh>>22u)&1u)<<4u)), float(((w1>>28u)&15u)|(((qh>>23u)&1u)<<4u))), x5) \
                         + dot(float4(float(((w2>>4u)&15u)|(((qh>>24u)&1u)<<4u)), float(((w2>>12u)&15u)|(((qh>>25u)&1u)<<4u)), float(((w2>>20u)&15u)|(((qh>>26u)&1u)<<4u)), float(((w2>>28u)&15u)|(((qh>>27u)&1u)<<4u))), x6) \
                         + dot(float4(float(((w3>>4u)&15u)|(((qh>>28u)&1u)<<4u)), float(((w3>>12u)&15u)|(((qh>>29u)&1u)<<4u)), float(((w3>>20u)&15u)|(((qh>>30u)&1u)<<4u)), float(((w3>>28u)&15u)|(((qh>>31u)&1u)<<4u))), x7); \
                (ACC) = fma(dp, sc, fma(sx, mn, (ACC))); \
            } while (0)
            GF_M_Q5X(rb0, a0);
            if (do_two) GF_M_Q5X(rb1, a1);
            #undef GF_M_Q5X
        }
    } else {
        /* IQ4_NL (20) or Q4_0 (2), 18 B / 32 */
        bool is_nl = (gt == 20u);
        uint bpr = K >> 5u;
        for (uint b = lane; b < bpr; b += 32u) {
            float4 x0=x4[b*8u], x1=x4[b*8u+1u], x2=x4[b*8u+2u], x3=x4[b*8u+3u], x4v=x4[b*8u+4u], x5=x4[b*8u+5u], x6=x4[b*8u+6u], x7=x4[b*8u+7u];
            #define GF_M_IQ4X(RB, ACC) do { \
                device const uint8_t *bp = (RB) + ulong(b) * 18ul; \
                float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                uint w0=gf_rd_u32(bp,2u), w1=gf_rd_u32(bp,6u), w2=gf_rd_u32(bp,10u), w3=gf_rd_u32(bp,14u); \
                float dp = 0.0f; \
                if (is_nl) { \
                    dp += dot(float4(kGfIq4Nl[w0&15u],kGfIq4Nl[(w0>>8u)&15u],kGfIq4Nl[(w0>>16u)&15u],kGfIq4Nl[(w0>>24u)&15u]),x0) \
                        + dot(float4(kGfIq4Nl[w1&15u],kGfIq4Nl[(w1>>8u)&15u],kGfIq4Nl[(w1>>16u)&15u],kGfIq4Nl[(w1>>24u)&15u]),x1) \
                        + dot(float4(kGfIq4Nl[w2&15u],kGfIq4Nl[(w2>>8u)&15u],kGfIq4Nl[(w2>>16u)&15u],kGfIq4Nl[(w2>>24u)&15u]),x2) \
                        + dot(float4(kGfIq4Nl[w3&15u],kGfIq4Nl[(w3>>8u)&15u],kGfIq4Nl[(w3>>16u)&15u],kGfIq4Nl[(w3>>24u)&15u]),x3) \
                        + dot(float4(kGfIq4Nl[(w0>>4u)&15u],kGfIq4Nl[(w0>>12u)&15u],kGfIq4Nl[(w0>>20u)&15u],kGfIq4Nl[(w0>>28u)&15u]),x4v) \
                        + dot(float4(kGfIq4Nl[(w1>>4u)&15u],kGfIq4Nl[(w1>>12u)&15u],kGfIq4Nl[(w1>>20u)&15u],kGfIq4Nl[(w1>>28u)&15u]),x5) \
                        + dot(float4(kGfIq4Nl[(w2>>4u)&15u],kGfIq4Nl[(w2>>12u)&15u],kGfIq4Nl[(w2>>20u)&15u],kGfIq4Nl[(w2>>28u)&15u]),x6) \
                        + dot(float4(kGfIq4Nl[(w3>>4u)&15u],kGfIq4Nl[(w3>>12u)&15u],kGfIq4Nl[(w3>>20u)&15u],kGfIq4Nl[(w3>>28u)&15u]),x7); \
                } else { \
                    dp += dot(float4(float(int(w0&15u)-8),float(int((w0>>8u)&15u)-8),float(int((w0>>16u)&15u)-8),float(int((w0>>24u)&15u)-8)),x0) \
                        + dot(float4(float(int(w1&15u)-8),float(int((w1>>8u)&15u)-8),float(int((w1>>16u)&15u)-8),float(int((w1>>24u)&15u)-8)),x1) \
                        + dot(float4(float(int(w2&15u)-8),float(int((w2>>8u)&15u)-8),float(int((w2>>16u)&15u)-8),float(int((w2>>24u)&15u)-8)),x2) \
                        + dot(float4(float(int(w3&15u)-8),float(int((w3>>8u)&15u)-8),float(int((w3>>16u)&15u)-8),float(int((w3>>24u)&15u)-8)),x3) \
                        + dot(float4(float(int((w0>>4u)&15u)-8),float(int((w0>>12u)&15u)-8),float(int((w0>>20u)&15u)-8),float(int((w0>>28u)&15u)-8)),x4v) \
                        + dot(float4(float(int((w1>>4u)&15u)-8),float(int((w1>>12u)&15u)-8),float(int((w1>>20u)&15u)-8),float(int((w1>>28u)&15u)-8)),x5) \
                        + dot(float4(float(int((w2>>4u)&15u)-8),float(int((w2>>12u)&15u)-8),float(int((w2>>20u)&15u)-8),float(int((w2>>28u)&15u)-8)),x6) \
                        + dot(float4(float(int((w3>>4u)&15u)-8),float(int((w3>>12u)&15u)-8),float(int((w3>>20u)&15u)-8),float(int((w3>>28u)&15u)-8)),x7); \
                } \
                (ACC) = fma(dp, sc, (ACC)); \
            } while (0)
            GF_M_IQ4X(rb0, a0);
            if (do_two) GF_M_IQ4X(rb1, a1);
            #undef GF_M_IQ4X
        }
    }
}

/* 3c. GGUF 3D MoE Gate+Up+Act (FC_DEQ_KIND==0: legacy Q4_K/Q6_K/Q8_0/Q4_0/IQ4_NL with 0 extra buffers;
 *     FC_DEQ_KIND>0: specialized across ALL 21 GGUF codecs incl. IQ1_M/IQ1_S/IQ2_XS/IQ2_S/IQ3_S/TQ1_0/TQ2_0;
 *     exact 0-ULP M=1 == M=2..8 verify via tgid.y = m*top_k + slot!) */
kernel void be_m_moe_gguf_gu(
    device const uint8_t *gw [[buffer(0)]],
    device const uint8_t *uw [[buffer(1)]],
    device const int *top_ids [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *act [[buffer(4)]],
    constant GfMoeP &p [[buffer(5)]],
    device const GfIqGrids *iq_gr [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, gslot = tgid.y;
    if (row >= p.N) return;
    uint m_tok = gslot / p.top_k;
    uint ex = uint(max(top_ids[gslot], 0));
    ulong er = ulong(ex) * p.N + row;
    device const uint8_t *gb = gw + er * p.bsz_row;
    device const uint8_t *ub = uw + er * p.bsz_row;
    device const float *xr = x + ulong(m_tok) * p.K;
    float ag = 0.0f, au = 0.0f;

    if (FC_DEQ_KIND != 0u) {
        gf_moe_gguf_dot_fc(FC_DEQ_KIND, gb, ub, true, iq_gr, xr, p.K, lane, ag, au);
    } else if (p.bits == 8u) { /* Q4_K */
        uint bpr = p.K >> 8u, grp = lane >> 3u, in_g = (lane & 7u) * 4u;
        for (uint b = 0u; b < bpr; ++b) {
            uint kb = b * 256u + grp * 64u + in_g;
            float4 xlo = *(device const float4 *)(xr + kb);
            float4 xhi = *(device const float4 *)(xr + kb + 32u);
            float sxl = xlo.x + xlo.y + xlo.z + xlo.w, sxh = xhi.x + xhi.y + xhi.z + xhi.w;
            #define GF_MQ4K(B_P, ACC) do { \
                device const uint8_t *bp = (B_P) + ulong(b) * 144u; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))), dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u))); \
                uint sl, ml, sh, mh; gf_q4k_sc(bp + 4u, grp*2u, sl, ml); gf_q4k_sc(bp + 4u, grp*2u+1u, sh, mh); \
                uint q4 = gf_rd_u32(bp, 16u + grp * 32u + in_g); \
                float4 vlo = float4(float(q4&15u), float((q4>>8u)&15u), float((q4>>16u)&15u), float((q4>>24u)&15u)); \
                float4 vhi = float4(float((q4>>4u)&15u), float((q4>>12u)&15u), float((q4>>20u)&15u), float((q4>>28u)&15u)); \
                (ACC) = fma(d*float(sl), dot(vlo, xlo), fma(-dm*float(ml), sxl, fma(d*float(sh), dot(vhi, xhi), fma(-dm*float(mh), sxh, (ACC))))); \
            } while (0)
            GF_MQ4K(gb, ag); GF_MQ4K(ub, au);
            #undef GF_MQ4K
        }
    } else if (p.bits == 10u) { /* Q6_K */
        uint bpr = p.K >> 8u, is_off = lane >> 4u;
        for (uint b = 0u; b < bpr; ++b) {
            uint kb0 = b * 256u + lane, kb1 = kb0 + 128u;
            float x00 = xr[kb0], x01 = xr[kb0+32u], x02 = xr[kb0+64u], x03 = xr[kb0+96u];
            float x10 = xr[kb1], x11 = xr[kb1+32u], x12 = xr[kb1+64u], x13 = xr[kb1+96u];
            #define GF_MQ6K(B_P, ACC) do { \
                device const uint8_t *bp = (B_P) + ulong(b) * 210u; \
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u))); \
                device const int8_t *sc = (device const int8_t *)(bp + 192u); \
                uint8_t ql0 = bp[lane], ql1 = bp[32u+lane], qh0 = bp[128u+lane]; \
                float sa = fma(float(sc[is_off+0u])*float(int((ql0&15u)|(((qh0>>0u)&3u)<<4u))-32), x00, \
                           fma(float(sc[is_off+2u])*float(int((ql1&15u)|(((qh0>>2u)&3u)<<4u))-32), x01, \
                           fma(float(sc[is_off+4u])*float(int((ql0>>4u)|(((qh0>>4u)&3u)<<4u))-32), x02, \
                               float(sc[is_off+6u])*float(int((ql1>>4u)|(((qh0>>6u)&3u)<<4u))-32)*x03))); \
                uint8_t ql2 = bp[64u+lane], ql3 = bp[96u+lane], qh1 = bp[160u+lane]; \
                float sb = fma(float(sc[8u+is_off+0u])*float(int((ql2&15u)|(((qh1>>0u)&3u)<<4u))-32), x10, \
                           fma(float(sc[8u+is_off+2u])*float(int((ql3&15u)|(((qh1>>2u)&3u)<<4u))-32), x11, \
                           fma(float(sc[8u+is_off+4u])*float(int((ql2>>4u)|(((qh1>>4u)&3u)<<4u))-32), x12, \
                               float(sc[8u+is_off+6u])*float(int((ql3>>4u)|(((qh1>>6u)&3u)<<4u))-32)*x13))); \
                (ACC) = fma(d, sa + sb, (ACC)); \
            } while (0)
            GF_MQ6K(gb, ag); GF_MQ6K(ub, au);
            #undef GF_MQ6K
        }
    } else if (p.bits == 7u) { /* Q8_0 */
        uint bpr = p.K >> 5u;
        for (uint b = 0u; b < bpr; ++b) {
            float xv = xr[b * 32u + lane];
            device const uint8_t *bg = gb + ulong(b) * 34u, *bu = ub + ulong(b) * 34u;
            ag = fma(gf_fp16(uint16_t(gf_rd_u16(bg, 0u))) * float(((device const int8_t *)(bg + 2u))[lane]), xv, ag);
            au = fma(gf_fp16(uint16_t(gf_rd_u16(bu, 0u))) * float(((device const int8_t *)(bu + 2u))[lane]), xv, au);
        }
    } else { /* IQ4_NL (12) or Q4_0 (5) */
        bool is_nl = (p.bits == 12u);
        uint bpr = p.K >> 5u;
        device const float4 *x4 = (device const float4 *)xr;
        for (uint b = lane; b < bpr; b += 32u) {
            float4 x0=x4[b*8u], x1=x4[b*8u+1u], x2=x4[b*8u+2u], x3=x4[b*8u+3u], x4v=x4[b*8u+4u], x5=x4[b*8u+5u], x6=x4[b*8u+6u], x7=x4[b*8u+7u];
            #define GF_MIQ4(B_P, ACC) do { \
                device const uint8_t *bp = (B_P) + ulong(b) * 18u; \
                float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))); \
                uint w0=gf_rd_u32(bp,2u), w1=gf_rd_u32(bp,6u), w2=gf_rd_u32(bp,10u), w3=gf_rd_u32(bp,14u); \
                float dp = 0.0f; \
                if (is_nl) { \
                    dp += dot(float4(kGfIq4Nl[w0&15u],kGfIq4Nl[(w0>>8u)&15u],kGfIq4Nl[(w0>>16u)&15u],kGfIq4Nl[(w0>>24u)&15u]),x0) \
                        + dot(float4(kGfIq4Nl[w1&15u],kGfIq4Nl[(w1>>8u)&15u],kGfIq4Nl[(w1>>16u)&15u],kGfIq4Nl[(w1>>24u)&15u]),x1) \
                        + dot(float4(kGfIq4Nl[w2&15u],kGfIq4Nl[(w2>>8u)&15u],kGfIq4Nl[(w2>>16u)&15u],kGfIq4Nl[(w2>>24u)&15u]),x2) \
                        + dot(float4(kGfIq4Nl[w3&15u],kGfIq4Nl[(w3>>8u)&15u],kGfIq4Nl[(w3>>16u)&15u],kGfIq4Nl[(w3>>24u)&15u]),x3) \
                        + dot(float4(kGfIq4Nl[(w0>>4u)&15u],kGfIq4Nl[(w0>>12u)&15u],kGfIq4Nl[(w0>>20u)&15u],kGfIq4Nl[(w0>>28u)&15u]),x4v) \
                        + dot(float4(kGfIq4Nl[(w1>>4u)&15u],kGfIq4Nl[(w1>>12u)&15u],kGfIq4Nl[(w1>>20u)&15u],kGfIq4Nl[(w1>>28u)&15u]),x5) \
                        + dot(float4(kGfIq4Nl[(w2>>4u)&15u],kGfIq4Nl[(w2>>12u)&15u],kGfIq4Nl[(w2>>20u)&15u],kGfIq4Nl[(w2>>28u)&15u]),x6) \
                        + dot(float4(kGfIq4Nl[(w3>>4u)&15u],kGfIq4Nl[(w3>>12u)&15u],kGfIq4Nl[(w3>>20u)&15u],kGfIq4Nl[(w3>>28u)&15u]),x7); \
                } else { \
                    dp += dot(float4(float(int(w0&15u)-8),float(int((w0>>8u)&15u)-8),float(int((w0>>16u)&15u)-8),float(int((w0>>24u)&15u)-8)),x0) \
                        + dot(float4(float(int(w1&15u)-8),float(int((w1>>8u)&15u)-8),float(int((w1>>16u)&15u)-8),float(int((w1>>24u)&15u)-8)),x1) \
                        + dot(float4(float(int(w2&15u)-8),float(int((w2>>8u)&15u)-8),float(int((w2>>16u)&15u)-8),float(int((w2>>24u)&15u)-8)),x2) \
                        + dot(float4(float(int(w3&15u)-8),float(int((w3>>8u)&15u)-8),float(int((w3>>16u)&15u)-8),float(int((w3>>24u)&15u)-8)),x3) \
                        + dot(float4(float(int((w0>>4u)&15u)-8),float(int((w0>>12u)&15u)-8),float(int((w0>>20u)&15u)-8),float(int((w0>>28u)&15u)-8)),x4v) \
                        + dot(float4(float(int((w1>>4u)&15u)-8),float(int((w1>>12u)&15u)-8),float(int((w1>>20u)&15u)-8),float(int((w1>>28u)&15u)-8)),x5) \
                        + dot(float4(float(int((w2>>4u)&15u)-8),float(int((w2>>12u)&15u)-8),float(int((w2>>20u)&15u)-8),float(int((w2>>28u)&15u)-8)),x6) \
                        + dot(float4(float(int((w3>>4u)&15u)-8),float(int((w3>>12u)&15u)-8),float(int((w3>>20u)&15u)-8),float(int((w3>>28u)&15u)-8)),x7); \
                } \
                (ACC) = fma(dp, sc, (ACC)); \
            } while (0)
            GF_MIQ4(gb, ag); GF_MIQ4(ub, au);
            #undef GF_MIQ4
        }
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[ulong(gslot) * p.N + row] = gf_act_mul(ag, au, p.ak);
}

/* 3d. GGUF 3D MoE Down + Weighted Combine + Optional Shared Add (exact 0-ULP M=1 == M=2..8 across ALL 21 codecs!) */
kernel void be_m_moe_gguf_dn(
    device const uint8_t *dw [[buffer(0)]],
    device const int *top_ids [[buffer(1)]], device const float *top_w [[buffer(2)]],
    device const float *act [[buffer(3)]], device float *out [[buffer(4)]],
    device const float *sh_out [[buffer(5)]], device const float *sh_gate [[buffer(6)]],
    constant GfMoeP &p [[buffer(7)]],
    device const GfIqGrids *iq_gr [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m_tok = tgid.y;
    if (row >= p.N) return;
    float tot = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
        uint gslot = m_tok * p.top_k + s;
        uint ex = uint(max(top_ids[gslot], 0));
        float ew = top_w[gslot];
        device const uint8_t *db = dw + (ulong(ex) * p.N + row) * p.bsz_row;
        device const float *xr = act + ulong(gslot) * p.K;
        float acc = 0.0f;
        if (FC_DEQ_KIND != 0u) {
            float dummy_a1 = 0.0f;
            gf_moe_gguf_dot_fc(FC_DEQ_KIND, db, db, false, iq_gr, xr, p.K, lane, acc, dummy_a1);
        } else if (p.bits == 8u) {
            uint bpr = p.K >> 8u, grp = lane >> 3u, in_g = (lane & 7u) * 4u;
            for (uint b = 0u; b < bpr; ++b) {
                uint kb = b * 256u + grp * 64u + in_g;
                float4 xlo = *(device const float4 *)(xr + kb);
                float4 xhi = *(device const float4 *)(xr + kb + 32u);
                float sxl = xlo.x + xlo.y + xlo.z + xlo.w, sxh = xhi.x + xhi.y + xhi.z + xhi.w;
                device const uint8_t *bp = db + ulong(b) * 144u;
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))), dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
                uint sl, ml, sh, mh; gf_q4k_sc(bp + 4u, grp*2u, sl, ml); gf_q4k_sc(bp + 4u, grp*2u+1u, sh, mh);
                uint q4 = gf_rd_u32(bp, 16u + grp * 32u + in_g);
                float4 vlo = float4(float(q4&15u), float((q4>>8u)&15u), float((q4>>16u)&15u), float((q4>>24u)&15u));
                float4 vhi = float4(float((q4>>4u)&15u), float((q4>>12u)&15u), float((q4>>20u)&15u), float((q4>>28u)&15u));
                acc = fma(d*float(sl), dot(vlo, xlo), fma(-dm*float(ml), sxl, fma(d*float(sh), dot(vhi, xhi), fma(-dm*float(mh), sxh, acc))));
            }
        } else if (p.bits == 10u) {
            uint bpr = p.K >> 8u, is_off = lane >> 4u;
            for (uint b = 0u; b < bpr; ++b) {
                uint kb0 = b * 256u + lane, kb1 = kb0 + 128u;
                device const uint8_t *bp = db + ulong(b) * 210u;
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u)));
                device const int8_t *sc = (device const int8_t *)(bp + 192u);
                uint8_t ql0 = bp[lane], ql1 = bp[32u+lane], qh0 = bp[128u+lane];
                float sa = fma(float(sc[is_off+0u])*float(int((ql0&15u)|(((qh0>>0u)&3u)<<4u))-32), xr[kb0],
                           fma(float(sc[is_off+2u])*float(int((ql1&15u)|(((qh0>>2u)&3u)<<4u))-32), xr[kb0+32u],
                           fma(float(sc[is_off+4u])*float(int((ql0>>4u)|(((qh0>>4u)&3u)<<4u))-32), xr[kb0+64u],
                               float(sc[is_off+6u])*float(int((ql1>>4u)|(((qh0>>6u)&3u)<<4u))-32)*xr[kb0+96u])));
                uint8_t ql2 = bp[64u+lane], ql3 = bp[96u+lane], qh1 = bp[160u+lane];
                float sb = fma(float(sc[8u+is_off+0u])*float(int((ql2&15u)|(((qh1>>0u)&3u)<<4u))-32), xr[kb1],
                           fma(float(sc[8u+is_off+2u])*float(int((ql3&15u)|(((qh1>>2u)&3u)<<4u))-32), xr[kb1+32u],
                           fma(float(sc[8u+is_off+4u])*float(int((ql2>>4u)|(((qh1>>4u)&3u)<<4u))-32), xr[kb1+64u],
                               float(sc[8u+is_off+6u])*float(int((ql3>>4u)|(((qh1>>6u)&3u)<<4u))-32)*xr[kb1+96u])));
                acc = fma(d, sa + sb, acc);
            }
        } else if (p.bits == 7u) {
            uint bpr = p.K >> 5u;
            for (uint b = 0u; b < bpr; ++b) {
                device const uint8_t *bp = db + ulong(b) * 34u;
                acc = fma(gf_fp16(uint16_t(gf_rd_u16(bp, 0u))) * float(((device const int8_t *)(bp + 2u))[lane]), xr[b * 32u + lane], acc);
            }
        } else {
            bool is_nl = (p.bits == 12u);
            uint bpr = p.K >> 5u;
            device const float4 *x4 = (device const float4 *)xr;
            for (uint b = lane; b < bpr; b += 32u) {
                device const uint8_t *bp = db + ulong(b) * 18u;
                float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
                uint w0=gf_rd_u32(bp,2u), w1=gf_rd_u32(bp,6u), w2=gf_rd_u32(bp,10u), w3=gf_rd_u32(bp,14u);
                float dp = 0.0f;
                if (is_nl) {
                    dp += dot(float4(kGfIq4Nl[w0&15u],kGfIq4Nl[(w0>>8u)&15u],kGfIq4Nl[(w0>>16u)&15u],kGfIq4Nl[(w0>>24u)&15u]),x4[b*8u])
                        + dot(float4(kGfIq4Nl[w1&15u],kGfIq4Nl[(w1>>8u)&15u],kGfIq4Nl[(w1>>16u)&15u],kGfIq4Nl[(w1>>24u)&15u]),x4[b*8u+1u])
                        + dot(float4(kGfIq4Nl[w2&15u],kGfIq4Nl[(w2>>8u)&15u],kGfIq4Nl[(w2>>16u)&15u],kGfIq4Nl[(w2>>24u)&15u]),x4[b*8u+2u])
                        + dot(float4(kGfIq4Nl[w3&15u],kGfIq4Nl[(w3>>8u)&15u],kGfIq4Nl[(w3>>16u)&15u],kGfIq4Nl[(w3>>24u)&15u]),x4[b*8u+3u])
                        + dot(float4(kGfIq4Nl[(w0>>4u)&15u],kGfIq4Nl[(w0>>12u)&15u],kGfIq4Nl[(w0>>20u)&15u],kGfIq4Nl[(w0>>28u)&15u]),x4[b*8u+4u])
                        + dot(float4(kGfIq4Nl[(w1>>4u)&15u],kGfIq4Nl[(w1>>12u)&15u],kGfIq4Nl[(w1>>20u)&15u],kGfIq4Nl[(w1>>28u)&15u]),x4[b*8u+5u])
                        + dot(float4(kGfIq4Nl[(w2>>4u)&15u],kGfIq4Nl[(w2>>12u)&15u],kGfIq4Nl[(w2>>20u)&15u],kGfIq4Nl[(w2>>28u)&15u]),x4[b*8u+6u])
                        + dot(float4(kGfIq4Nl[(w3>>4u)&15u],kGfIq4Nl[(w3>>12u)&15u],kGfIq4Nl[(w3>>20u)&15u],kGfIq4Nl[(w3>>28u)&15u]),x4[b*8u+7u]);
                } else {
                    dp += dot(float4(float(int(w0&15u)-8),float(int((w0>>8u)&15u)-8),float(int((w0>>16u)&15u)-8),float(int((w0>>24u)&15u)-8)),x4[b*8u])
                        + dot(float4(float(int(w1&15u)-8),float(int((w1>>8u)&15u)-8),float(int((w1>>16u)&15u)-8),float(int((w1>>24u)&15u)-8)),x4[b*8u+1u])
                        + dot(float4(float(int(w2&15u)-8),float(int((w2>>8u)&15u)-8),float(int((w2>>16u)&15u)-8),float(int((w2>>24u)&15u)-8)),x4[b*8u+2u])
                        + dot(float4(float(int(w3&15u)-8),float(int((w3>>8u)&15u)-8),float(int((w3>>16u)&15u)-8),float(int((w3>>24u)&15u)-8)),x4[b*8u+3u])
                        + dot(float4(float(int((w0>>4u)&15u)-8),float(int((w0>>12u)&15u)-8),float(int((w0>>20u)&15u)-8),float(int((w0>>28u)&15u)-8)),x4[b*8u+4u])
                        + dot(float4(float(int((w1>>4u)&15u)-8),float(int((w1>>12u)&15u)-8),float(int((w1>>20u)&15u)-8),float(int((w1>>28u)&15u)-8)),x4[b*8u+5u])
                        + dot(float4(float(int((w2>>4u)&15u)-8),float(int((w2>>12u)&15u)-8),float(int((w2>>20u)&15u)-8),float(int((w2>>28u)&15u)-8)),x4[b*8u+6u])
                        + dot(float4(float(int((w3>>4u)&15u)-8),float(int((w3>>12u)&15u)-8),float(int((w3>>20u)&15u)-8),float(int((w3>>28u)&15u)-8)),x4[b*8u+7u]);
                }
                acc = fma(dp, sc, acc);
            }
        }
        tot = fma(simd_sum(acc), ew, tot);
    }
    if (lane == 0u) {
        float val = tot * p.rsc;
        if (p.has_sh != 0u) {
            float sh = sh_out[ulong(m_tok) * p.N + row];
            val += (p.has_sg != 0u) ? (gf_sigmoid(sh_gate[m_tok]) * sh) : sh;
        }
        out[ulong(m_tok) * p.N + row] = val;
    }
}

/* 3d2. Strided-Slot Universal SSD-Offloaded GGUF MoE Gate+Up+Act & Down+Combine
 *      (exact 0-ULP parity across ALL 24 GGUF codecs via FC_DEQ_KIND, supports interleaved gpt-oss & per-expert biases!) */
inline float gf_off_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float gc = clamp(g, -15.0f, 15.0f);
        float inner = clamp(0.7978845608028654f * (gc + 0.044715f * gc * gc * gc), -15.0f, 15.0f);
        return 0.5f * g * (1.0f + metal::precise::tanh(inner)) * u;
    }
    if (ak == 2u) {
        float gc = min(g, 10.0f);
        return (gc * gf_sigmoid(gc)) * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 3u) return min(g * gf_sigmoid(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) {
        float gc = min(g, 20.0f);
        return (gc * gf_sigmoid(gc)) * clamp(u, -20.0f, 20.0f);
    }
    if (ak == 5u) { /* GPT-OSS clamp-7 QuickGELU/SwiGLU */
        float cg = min(g, 7.0f);
        float cu = clamp(u, -7.0f, 7.0f);
        return cg * gf_sigmoid(1.702f * cg) * (cu + 1.0f);
    }
    if (ak == 6u) {
        float r = max(g, 0.0f);
        return (r * r) * u;
    }
    if (ak == 7u) return min(g * gf_sigmoid(g), 4.0f) * clamp(u, -4.0f, 4.0f);
    return (g * gf_sigmoid(g)) * u;
}

struct GfMoeOffP {
    ulong slot_stride; ulong off_w0; ulong off_w1;
    uint top_k; uint N; uint K; uint bsz_row; uint ak;
    uint interleaved; uint has_gb; uint has_ub; uint has_db;
    float rsc; uint has_sh; uint has_sg; uint pad;
};

kernel void be_m_moe_offload_gu_gguf(
    device const uint8_t *pool [[buffer(0)]],
    device const int *moe_slots [[buffer(1)]],
    device const int *top_ids [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *gbias [[buffer(4)]],
    device const float *ubias [[buffer(5)]],
    device float *act [[buffer(6)]],
    constant GfMoeOffP &p [[buffer(7)]],
    device const GfIqGrids *iq_gr [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, gslot = tgid.y;
    if (row >= p.N) return;
    uint m_tok = gslot / p.top_k;
    uint sid = uint(max(moe_slots[gslot], 0));
    uint ex  = uint(max(top_ids[gslot], 0));
    ulong sb = ulong(sid) * p.slot_stride;
    device const uint8_t *gb = (p.interleaved != 0u)
        ? (pool + sb + p.off_w0 + ulong(2u * row) * p.bsz_row)
        : (pool + sb + p.off_w0 + ulong(row) * p.bsz_row);
    device const uint8_t *ub = (p.interleaved != 0u)
        ? (pool + sb + p.off_w0 + ulong(2u * row + 1u) * p.bsz_row)
        : (pool + sb + p.off_w1 + ulong(row) * p.bsz_row);
    device const float *xr = x + ulong(m_tok) * p.K;
    float ag = 0.0f, au = 0.0f;
    gf_moe_gguf_dot_fc(FC_DEQ_KIND, gb, ub, true, iq_gr, xr, p.K, lane, ag, au);
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) {
        if (p.has_gb != 0u) ag += gbias[ulong(ex) * p.N + row];
        if (p.has_ub != 0u) au += ubias[ulong(ex) * p.N + row];
        act[ulong(gslot) * p.N + row] = gf_off_act_mul(ag, au, p.ak);
    }
}

kernel void be_m_moe_offload_dn_gguf(
    device const uint8_t *pool [[buffer(0)]],
    device const int *moe_slots [[buffer(1)]],
    device const int *top_ids [[buffer(2)]],
    device const float *top_w [[buffer(3)]],
    device const float *act [[buffer(4)]],
    device const float *dbias [[buffer(5)]],
    device float *out [[buffer(6)]],
    device const float *sh_out [[buffer(7)]],
    device const float *sh_gate [[buffer(8)]],
    constant GfMoeOffP &p [[buffer(9)]],
    device const GfIqGrids *iq_gr [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m_tok = tgid.y;
    if (row >= p.N) return;
    float tot = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
        uint gslot = m_tok * p.top_k + s;
        uint sid = uint(max(moe_slots[gslot], 0));
        uint ex  = uint(max(top_ids[gslot], 0));
        float ew = top_w[gslot];
        device const uint8_t *db = pool + ulong(sid) * p.slot_stride + p.off_w0 + ulong(row) * p.bsz_row;
        device const float *xr = act + ulong(gslot) * p.K;
        float acc = 0.0f, dummy = 0.0f;
        gf_moe_gguf_dot_fc(FC_DEQ_KIND, db, db, false, iq_gr, xr, p.K, lane, acc, dummy);
        float dv = simd_sum(acc);
        if (p.has_db != 0u) dv += dbias[ulong(ex) * p.N + row];
        tot = fma(dv, ew, tot);
    }
    if (lane == 0u) {
        float val = tot * p.rsc;
        if (p.has_sh != 0u) {
            float sh = sh_out[ulong(m_tok) * p.N + row];
            val += (p.has_sg != 0u) ? (gf_sigmoid(sh_gate[m_tok]) * sh) : sh;
        }
        out[ulong(m_tok) * p.N + row] = val;
    }
}

/* 3e. Parallel-Over-M ShortConv Prefill Kernel (replaces serial M-loop in be_m_shortconv_rows -> 10-30x faster LFM2.5!) */
struct GfScParP { uint M; uint H; uint ck; };
kernel void be_m_shortconv_prefill_par(
    device const float *qkv [[buffer(0)]],
    device const float *cw [[buffer(1)]],
    device const float *st_in [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant GfScParP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, m = gid.y;
    if (h >= p.H || m >= p.M) return;
    uint km1 = p.ck - 1u;
    device const float *cwh = cw + ulong(h) * p.ck;
    device const float *sth = st_in + ulong(h) * km1;
    float sum = 0.0f;
    for (uint k = 0u; k < p.ck; ++k) {
        int src_m = int(m) - int(km1 - k);
        float bv;
        if (src_m < 0) {
            bv = sth[uint(int(km1) + src_m)];
        } else {
            device const float *row = qkv + ulong(src_m) * (3u * p.H);
            bv = row[h] * row[2u * p.H + h]; /* B * x */
        }
        sum = fma(bv, cwh[k], sum);
    }
    device const float *cur = qkv + ulong(m) * (3u * p.H);
    out[ulong(m) * p.H + h] = cur[p.H + h] * sum; /* C * conv(B*x) */
}

kernel void be_m_shortconv_save_state(
    device const float *qkv [[buffer(0)]],
    device float *st [[buffer(1)]],
    constant GfScParP &p [[buffer(2)]],
    uint h [[thread_position_in_grid]])
{
    if (h >= p.H) return;
    uint km1 = p.ck - 1u;
    device float *sth = st + ulong(h) * km1;
    #define GF_SC_RD(I, DST) do { \
        if ((I) < km1) { \
            int src_m = int(p.M) - int(km1 - (I)); \
            if (src_m < 0) (DST) = sth[uint(int(km1) + src_m)]; \
            else { device const float *row = qkv + ulong(src_m) * (3u * p.H); (DST) = row[h] * row[2u * p.H + h]; } \
        } \
    } while (0)
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
    GF_SC_RD(0u, t0); GF_SC_RD(1u, t1); GF_SC_RD(2u, t2); GF_SC_RD(3u, t3);
    GF_SC_RD(4u, t4); GF_SC_RD(5u, t5); GF_SC_RD(6u, t6); GF_SC_RD(7u, t7);
    #undef GF_SC_RD
    if (0u < km1) sth[0] = t0; if (1u < km1) sth[1] = t1; if (2u < km1) sth[2] = t2; if (3u < km1) sth[3] = t3;
    if (4u < km1) sth[4] = t4; if (5u < km1) sth[5] = t5; if (6u < km1) sth[6] = t6; if (7u < km1) sth[7] = t7;
}

/* ============================================================================
 * PART 4: Metal 3 Older-Apple-Silicon (M1/M2/M3/M4, Apple7-9, NO NAX!) Extreme Speedups
 *   - BM=16 BN=32 BK=32 Pure-FP32 simdgroup_float8x8 (<= 6.5 KiB TG SRAM -> 4 TGs/Core on M1/M2!)
 *   - Zero private_alloca_bytes (0 B!), padded sW[32*36] (0 bank conflicts!)
 *   - Gives M1-M4 Macs 8-12x faster GGUF Q4_K / NVFP4 / MXFP4 / JANGH2 prefill & verify!
 * ============================================================================ */
kernel void be_m3_qmm_gguf_q4k_sg32(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[16 * 32];  /* 2.0 KiB */
    threadgroup float sW[32 * 36];  /* 4.5 KiB -> 6.5 KiB total (4 TGs/core on M1/M2!) */
    uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0), bpr = p.K >> 8u;
    simdgroup_float8x8 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        {
            uint r0 = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r0 * 32u + c4) =
                (r0 < mc) ? *(device const float4 *)(x + ulong(m0 + r0) * p.K + k0 + c4) : float4(0.0f);
            uint r1 = r0 + 8u;
            *(threadgroup float4 *)(sX + r1 * 32u + c4) =
                (r1 < mc) ? *(device const float4 *)(x + ulong(m0 + r1) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 36u + h16 * 16u);
            if (gr < p.N) {
                uint b256 = k0 >> 8u, sub32 = (k0 & 255u) >> 5u;
                uint grp = sub32 >> 1u, hi32 = sub32 & 1u;
                device const uint8_t *bp = w + (ulong(gr) * bpr + b256) * 144u;
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u))), dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
                uint sc6, mn6; gf_q4k_sc(bp + 4u, sub32, sc6, mn6);
                float sc = d * float(sc6), mn = -dm * float(mn6);
                uint qoff = 16u + grp * 32u + h16 * 16u;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint q4 = gf_rd_u32(bp, qoff + j * 4u);
                    float4 qv = (hi32 == 0u)
                        ? float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u))
                        : float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
                    dw[j] = fma(qv, sc, mn);
                }
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sX + ks, 32u);
            simdgroup_load(ma1, sX + 8u * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(a00, sOut + sg * 16u, 32u);
    simdgroup_store(a01, sOut + sg * 16u + 8u, 32u);
    simdgroup_store(a10, sOut + 8u * 32u + sg * 16u, 32u);
    simdgroup_store(a11, sOut + 8u * 32u + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.N) y[ulong(m0 + r) * p.N + n0 + c] = sOut[idx];
    }
}

kernel void be_m3_qmm_fp4_sg32(
    device const uint *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[16 * 32];
    threadgroup float sW[32 * 36];
    uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;
    bool is_nv = (p.bits != 0u);
    uint mc = min(16u, p.M - m0), gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    simdgroup_float8x8 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        {
            uint r0 = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r0 * 32u + c4) =
                (r0 < mc) ? *(device const float4 *)(x + ulong(m0 + r0) * p.K + k0 + c4) : float4(0.0f);
            uint r1 = r0 + 8u;
            *(threadgroup float4 *)(sX + r1 * 32u + c4) =
                (r1 < mc) ? *(device const float4 *)(x + ulong(m0 + r1) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 36u + h16 * 16u);
            if (gr < p.N) {
                uint g16 = (k0 >> 4u) + h16;
                uint2 q = ((device const uint2 *)(w + ulong(gr) * (p.K >> 3u)))[g16];
                float sc = (is_nv ? gf_fp8_e4m3(s[ulong(gr) * gpr + g16]) : gf_ue8m0(s[ulong(gr) * gpr + (g16 >> 1u)])) * p.gm;
                dw[0] = gf_e2m1x4_to_f4(q.x) * sc;
                dw[1] = gf_e2m1x4_to_f4(q.x >> 16u) * sc;
                dw[2] = gf_e2m1x4_to_f4(q.y) * sc;
                dw[3] = gf_e2m1x4_to_f4(q.y >> 16u) * sc;
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sX + ks, 32u);
            simdgroup_load(ma1, sX + 8u * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(a00, sOut + sg * 16u, 32u);
    simdgroup_store(a01, sOut + sg * 16u + 8u, 32u);
    simdgroup_store(a10, sOut + 8u * 32u + sg * 16u, 32u);
    simdgroup_store(a11, sOut + 8u * 32u + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.N) y[ulong(m0 + r) * p.N + n0 + c] = sOut[idx];
    }
}

kernel void be_m3_qmm_jangh2_sg32(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]], /* post-FWHT32 */
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[16 * 32];
    threadgroup float sW[32 * 36];
    uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0);
    simdgroup_float8x8 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        {
            uint r0 = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r0 * 32u + c4) =
                (r0 < mc) ? *(device const float4 *)(x + ulong(m0 + r0) * p.K + k0 + c4) : float4(0.0f);
            uint r1 = r0 + 8u;
            *(threadgroup float4 *)(sX + r1 * 32u + c4) =
                (r1 < mc) ? *(device const float4 *)(x + ulong(m0 + r1) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 36u + h16 * 16u);
            if (gr < p.N) {
                float sc = gf_fp16(s[gr]);
                uint u = (w + ulong(gr) * p.wpr)[(k0 >> 4u) + h16];
                #define GF_JH2_F(Q) (((Q)==0u) ? -1.51044375f : (((Q)==1u) ? -0.45283125f : (((Q)==2u) ? 0.45283125f : 1.51044375f)))
                dw[0] = float4(GF_JH2_F(u&3u), GF_JH2_F((u>>2u)&3u), GF_JH2_F((u>>4u)&3u), GF_JH2_F((u>>6u)&3u)) * sc;
                dw[1] = float4(GF_JH2_F((u>>8u)&3u), GF_JH2_F((u>>10u)&3u), GF_JH2_F((u>>12u)&3u), GF_JH2_F((u>>14u)&3u)) * sc;
                dw[2] = float4(GF_JH2_F((u>>16u)&3u), GF_JH2_F((u>>18u)&3u), GF_JH2_F((u>>20u)&3u), GF_JH2_F((u>>22u)&3u)) * sc;
                dw[3] = float4(GF_JH2_F((u>>24u)&3u), GF_JH2_F((u>>26u)&3u), GF_JH2_F((u>>28u)&3u), GF_JH2_F((u>>30u)&3u)) * sc;
                #undef GF_JH2_F
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sX + ks, 32u);
            simdgroup_load(ma1, sX + 8u * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(a00, sOut + sg * 16u, 32u);
    simdgroup_store(a01, sOut + sg * 16u + 8u, 32u);
    simdgroup_store(a10, sOut + 8u * 32u + sg * 16u, 32u);
    simdgroup_store(a11, sOut + 8u * 32u + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.N) y[ulong(m0 + r) * p.N + n0 + c] = sOut[idx];
    }
}

kernel void be_m3_qmm_gguf_q6k_sg32(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[16 * 32];
    threadgroup float sW[32 * 36];
    uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint mc = min(16u, p.M - m0), bpr = p.K >> 8u;
    simdgroup_float8x8 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        {
            uint r0 = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r0 * 32u + c4) =
                (r0 < mc) ? *(device const float4 *)(x + ulong(m0 + r0) * p.K + k0 + c4) : float4(0.0f);
            uint r1 = r0 + 8u;
            *(threadgroup float4 *)(sX + r1 * 32u + c4) =
                (r1 < mc) ? *(device const float4 *)(x + ulong(m0 + r1) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 36u + h16 * 16u);
            if (gr < p.N) {
                uint b256 = k0 >> 8u, r256 = k0 & 255u;
                uint hh = r256 >> 7u, sub = (r256 & 127u) >> 5u;
                device const uint8_t *bp = w + (ulong(gr) * bpr + b256) * 210u;
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u)));
                float sc = d * float(((device const int8_t *)(bp + 192u))[hh * 8u + sub * 2u + h16]);
                uint ql_off = hh * 64u + ((sub & 1u) * 32u) + h16 * 16u;
                uint qh_off = 128u + hh * 32u + h16 * 16u;
                uint ql_sh = (sub >= 2u) ? 4u : 0u;
                uint qh_sh = sub * 2u;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint l4 = j * 4u;
                    uint ql4 = gf_rd_u32(bp, ql_off + l4);
                    uint qh4 = gf_rd_u32(bp, qh_off + l4);
                    dw[j] = float4(
                        float(int((((ql4 >>  0u) >> ql_sh) & 15u) | ((((qh4 >>  0u) >> qh_sh) & 3u) << 4u)) - 32),
                        float(int((((ql4 >>  8u) >> ql_sh) & 15u) | ((((qh4 >>  8u) >> qh_sh) & 3u) << 4u)) - 32),
                        float(int((((ql4 >> 16u) >> ql_sh) & 15u) | ((((qh4 >> 16u) >> qh_sh) & 3u) << 4u)) - 32),
                        float(int((((ql4 >> 24u) >> ql_sh) & 15u) | ((((qh4 >> 24u) >> qh_sh) & 3u) << 4u)) - 32)) * sc;
                }
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sX + ks, 32u);
            simdgroup_load(ma1, sX + 8u * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(a00, sOut + sg * 16u, 32u);
    simdgroup_store(a01, sOut + sg * 16u + 8u, 32u);
    simdgroup_store(a10, sOut + 8u * 32u + sg * 16u, 32u);
    simdgroup_store(a11, sOut + 8u * 32u + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.N) y[ulong(m0 + r) * p.N + n0 + c] = sOut[idx];
    }
}

kernel void be_m3_qmm_gguf_iq4nl_sg32(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[16 * 32];
    threadgroup float sW[32 * 36];
    uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;
    bool is_nl = (p.bits != 0u);
    uint mc = min(16u, p.M - m0), bpr = p.K >> 5u;
    simdgroup_float8x8 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        {
            uint r0 = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r0 * 32u + c4) =
                (r0 < mc) ? *(device const float4 *)(x + ulong(m0 + r0) * p.K + k0 + c4) : float4(0.0f);
            uint r1 = r0 + 8u;
            *(threadgroup float4 *)(sX + r1 * 32u + c4) =
                (r1 < mc) ? *(device const float4 *)(x + ulong(m0 + r1) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 36u + h16 * 16u);
            if (gr < p.N) {
                device const uint8_t *bp = w + (ulong(gr) * bpr + (k0 >> 5u)) * 18u;
                float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint q4 = gf_rd_u32(bp, 2u + j * 4u);
                    uint q0 = (h16 == 0u) ? (q4 & 15u) : ((q4 >> 4u) & 15u);
                    uint q1 = (h16 == 0u) ? ((q4 >> 8u) & 15u) : ((q4 >> 12u) & 15u);
                    uint q2 = (h16 == 0u) ? ((q4 >> 16u) & 15u) : ((q4 >> 20u) & 15u);
                    uint q3 = (h16 == 0u) ? ((q4 >> 24u) & 15u) : ((q4 >> 28u) & 15u);
                    dw[j] = is_nl
                        ? (float4(kGfIq4Nl[q0], kGfIq4Nl[q1], kGfIq4Nl[q2], kGfIq4Nl[q3]) * sc)
                        : (float4(float(int(q0)-8), float(int(q1)-8), float(int(q2)-8), float(int(q3)-8)) * sc);
                }
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sX + ks, 32u);
            simdgroup_load(ma1, sX + 8u * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(a00, sOut + sg * 16u, 32u);
    simdgroup_store(a01, sOut + sg * 16u + 8u, 32u);
    simdgroup_store(a10, sOut + 8u * 32u + sg * 16u, 32u);
    simdgroup_store(a11, sOut + 8u * 32u + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.N) y[ulong(m0 + r) * p.N + n0 + c] = sOut[idx];
    }
}

/* ============================================================================
 * 5. Metal 3 (M1-M4 / Apple7-Apple9) Roofline Half8x8 Cold-Prefill Kernels (M >= 64)
 *    - BM=32 x BN=64 x BK=32, 4 SGs (128t, 2x2 SG grid -> 8 scalar accs/SG = 0 B alloca!)
 *    - sX[32*36] (2.25 KiB) + sW[64*36] (4.50 KiB) + sEdge[4*64] (1.00 KiB) = 7.75 KiB <= 8 KiB!
 *    - 4 TGs/core on M1/M2, 8 TGs/core on M3/M4/M5, ZERO bank conflicts, function-constant specialized!
 * ============================================================================ */
struct M3AffH8P { uint M; uint N; uint K; uint wpr; uint gsh; };

#define M3_H8X8_MMA_AND_EPILOGUE \
    for (uint ks = 0u; ks < 32u; ks += 8u) { \
        simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3; \
        simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 36u + ks, 36u); \
        simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 36u + ks, 36u); \
        simdgroup_load(mb0, sW + (sg_n * 32u + 0u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_load(mb1, sW + (sg_n * 32u + 8u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_multiply_accumulate(c00, ma0, mb0, c00); \
        simdgroup_multiply_accumulate(c01, ma0, mb1, c01); \
        simdgroup_multiply_accumulate(c02, ma0, mb2, c02); \
        simdgroup_multiply_accumulate(c03, ma0, mb3, c03); \
        simdgroup_multiply_accumulate(c10, ma1, mb0, c10); \
        simdgroup_multiply_accumulate(c11, ma1, mb1, c11); \
        simdgroup_multiply_accumulate(c12, ma1, mb2, c12); \
        simdgroup_multiply_accumulate(c13, ma1, mb3, c13); \
    }

#define M3_H8X8_STORE_TILE(ACC, OM, ON) do { \
    if ((OM) < p.M && (ON) < p.N) { \
        if ((OM) + 8u <= p.M && (ON) + 8u <= p.N) { \
            simdgroup_store((ACC), y + ulong(OM) * p.N + (ON), p.N); \
        } else { \
            simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint lr = e >> 3u, lc = e & 7u; \
                if ((OM) + lr < p.M && (ON) + lc < p.N) y[ulong((OM) + lr) * p.N + (ON) + lc] = sEdge[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } \
} while (0)

#define M3_H8X8_EPILOGUE_ALL do { \
    threadgroup float *sEdge = (threadgroup float *)sX; \
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u; \
    uint on0 = n0 + sg_n * 32u; \
    M3_H8X8_STORE_TILE(c00, om0, on0 + 0u);  M3_H8X8_STORE_TILE(c01, om0, on0 + 8u); \
    M3_H8X8_STORE_TILE(c02, om0, on0 + 16u); M3_H8X8_STORE_TILE(c03, om0, on0 + 24u); \
    M3_H8X8_STORE_TILE(c10, om1, on0 + 0u);  M3_H8X8_STORE_TILE(c11, om1, on0 + 8u); \
    M3_H8X8_STORE_TILE(c12, om1, on0 + 16u); M3_H8X8_STORE_TILE(c13, om1, on0 + 24u); \
} while (0)

#define M3_H8X8_LOAD_X(XBUF) do { \
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u; \
    uint xr1 = xr0 + 16u; \
    float4 v0 = (m0 + xr0 < p.M) ? *(device const float4 *)((XBUF) + ulong(m0 + xr0) * p.K + k0 + xc4) : float4(0.0f); \
    float4 v1 = (m0 + xr1 < p.M) ? *(device const float4 *)((XBUF) + ulong(m0 + xr1) * p.K + k0 + xc4) : float4(0.0f); \
    *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f)); \
    *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f)); \
} while (0)

kernel void be_m3_qmm_aff_h8x8_32x64(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant M3AffH8P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint gpr = p.K >> p.gsh;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            uint g16 = (k0 >> 4u) + h16, g = (g16 << 4u) >> p.gsh;
            float sc = gf_bf16(s[ulong(gr) * gpr + g]);
            float bi = gf_bf16(b[ulong(gr) * gpr + g]);
            device const uint *wp = w + ulong(gr) * p.wpr;
            if (FC_DEQ_KIND == 4u) {
                uint2 wv = ((device const uint2 *)wp)[g16];
                dw[0] = half4(clamp(fma(float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u)), sc, bi), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u)), sc, bi), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u)), sc, bi), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u)), sc, bi), -65504.0f, 65504.0f));
            } else if (FC_DEQ_KIND == 6u) {
                uint o = g16 * 3u; uint w0 = wp[o], w1 = wp[o + 1u], w2 = wp[o + 2u];
                dw[0] = half4(clamp(fma(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), sc, bi), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | ((w1 & 15u) << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), sc, bi), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | ((w2 & 3u) << 4u)) & 63u), float((w2 >> 2u) & 63u)), sc, bi), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), sc, bi), -65504.0f, 65504.0f));
            } else if (FC_DEQ_KIND == 8u) {
                uint4 wv = ((device const uint4 *)wp)[g16];
                dw[0] = half4(clamp(fma(float4(as_type<uchar4>(wv.x)), sc, bi), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(as_type<uchar4>(wv.y)), sc, bi), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(as_type<uchar4>(wv.z)), sc, bi), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(as_type<uchar4>(wv.w)), sc, bi), -65504.0f, 65504.0f));
            } else if (FC_DEQ_KIND == 5u) {
                uint blk32 = k0 >> 5u, o = blk32 * 5u;
                uint u0 = (h16 == 0u) ? wp[o]      : ((wp[o + 2u] >> 16u) | (wp[o + 3u] << 16u));
                uint u1 = (h16 == 0u) ? wp[o + 1u] : ((wp[o + 3u] >> 16u) | (wp[o + 4u] << 16u));
                uint u2 = (h16 == 0u) ? wp[o + 2u] : (wp[o + 4u] >> 16u);
                dw[0] = half4(clamp(fma(float4(float(u0 & 31u), float((u0 >> 5u) & 31u), float((u0 >> 10u) & 31u), float((u0 >> 15u) & 31u)), sc, bi), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(float((u0 >> 20u) & 31u), float((u0 >> 25u) & 31u), float(((u0 >> 30u) | (u1 << 2u)) & 31u), float((u1 >> 3u) & 31u)), sc, bi), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(float((u1 >> 8u) & 31u), float((u1 >> 13u) & 31u), float((u1 >> 18u) & 31u), float((u1 >> 23u) & 31u)), sc, bi), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(float(((u1 >> 28u) | (u2 << 4u)) & 31u), float((u2 >> 1u) & 31u), float((u2 >> 6u) & 31u), float((u2 >> 11u) & 31u)), sc, bi), -65504.0f, 65504.0f));
            } else if (FC_DEQ_KIND == 3u) {
                uint blk32 = k0 >> 5u, o = blk32 * 3u;
                uint a = (h16 == 0u) ? wp[o] : ((wp[o + 1u] >> 16u) | (wp[o + 2u] << 16u));
                uint c = (h16 == 0u) ? wp[o + 1u] : (wp[o + 2u] >> 16u);
                dw[0] = half4(clamp(fma(float4(float(a & 7u), float((a >> 3u) & 7u), float((a >> 6u) & 7u), float((a >> 9u) & 7u)), sc, bi), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(float((a >> 12u) & 7u), float((a >> 15u) & 7u), float((a >> 18u) & 7u), float((a >> 21u) & 7u)), sc, bi), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(float((a >> 24u) & 7u), float((a >> 27u) & 7u), float(((a >> 30u) | (c << 2u)) & 7u), float((c >> 1u) & 7u)), sc, bi), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(float((c >> 4u) & 7u), float((c >> 7u) & 7u), float((c >> 10u) & 7u), float((c >> 13u) & 7u)), sc, bi), -65504.0f, 65504.0f));
            } else {
                uint wv = wp[g16];
                dw[0] = half4(clamp(fma(float4(float(wv & 3u), float((wv >> 2u) & 3u), float((wv >> 4u) & 3u), float((wv >> 6u) & 3u)), sc, bi), -65504.0f, 65504.0f));
                dw[1] = half4(clamp(fma(float4(float((wv >> 8u) & 3u), float((wv >> 10u) & 3u), float((wv >> 12u) & 3u), float((wv >> 14u) & 3u)), sc, bi), -65504.0f, 65504.0f));
                dw[2] = half4(clamp(fma(float4(float((wv >> 16u) & 3u), float((wv >> 18u) & 3u), float((wv >> 20u) & 3u), float((wv >> 22u) & 3u)), sc, bi), -65504.0f, 65504.0f));
                dw[3] = half4(clamp(fma(float4(float((wv >> 24u) & 3u), float((wv >> 26u) & 3u), float((wv >> 28u) & 3u), float((wv >> 30u) & 3u)), sc, bi), -65504.0f, 65504.0f));
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

kernel void be_m3_qmm_bf16_h8x8_32x64(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant M3AffH8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint out_c0 = p.wpr;
    uint out_ld = (p.gsh != 0u) ? p.gsh : p.N;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            device const uint4 *w4 = (device const uint4 *)(w + ulong(gr) * p.K + k0 + h16 * 16u);
            uint4 r0 = w4[0], r1 = w4[1];
            dw[0] = half4(clamp(float4(gf_bf16(uint16_t(r0.x)), gf_bf16(uint16_t(r0.x >> 16u)), gf_bf16(uint16_t(r0.y)), gf_bf16(uint16_t(r0.y >> 16u))), -65504.0f, 65504.0f));
            dw[1] = half4(clamp(float4(gf_bf16(uint16_t(r0.z)), gf_bf16(uint16_t(r0.z >> 16u)), gf_bf16(uint16_t(r0.w)), gf_bf16(uint16_t(r0.w >> 16u))), -65504.0f, 65504.0f));
            dw[2] = half4(clamp(float4(gf_bf16(uint16_t(r1.x)), gf_bf16(uint16_t(r1.x >> 16u)), gf_bf16(uint16_t(r1.y)), gf_bf16(uint16_t(r1.y >> 16u))), -65504.0f, 65504.0f));
            dw[3] = half4(clamp(float4(gf_bf16(uint16_t(r1.z)), gf_bf16(uint16_t(r1.z >> 16u)), gf_bf16(uint16_t(r1.w)), gf_bf16(uint16_t(r1.w >> 16u))), -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #define M3_H8X8_STORE_STRIDED(ACC, OM, ON) do { \
        if ((OM) < p.M && (ON) < p.N) { \
            if ((OM) + 8u <= p.M && (ON) + 8u <= p.N) { \
                simdgroup_store((ACC), y + ulong(OM) * out_ld + (out_c0 + (ON)), out_ld); \
            } else { \
                simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((OM) + er < p.M && (ON) + ec < p.N) y[ulong((OM) + er) * out_ld + (out_c0 + (ON) + ec)] = sEdge[sg * 64u + e]; \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } \
    } while (0)
    {
        threadgroup float *sEdge = (threadgroup float *)sX;
        uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u;
        uint on0 = n0 + sg_n * 32u;
        M3_H8X8_STORE_STRIDED(c00, om0, on0 + 0u);  M3_H8X8_STORE_STRIDED(c01, om0, on0 + 8u);
        M3_H8X8_STORE_STRIDED(c02, om0, on0 + 16u); M3_H8X8_STORE_STRIDED(c03, om0, on0 + 24u);
        M3_H8X8_STORE_STRIDED(c10, om1, on0 + 0u);  M3_H8X8_STORE_STRIDED(c11, om1, on0 + 8u);
        M3_H8X8_STORE_STRIDED(c12, om1, on0 + 16u); M3_H8X8_STORE_STRIDED(c13, om1, on0 + 24u);
    }
    #undef M3_H8X8_STORE_STRIDED
}

kernel void be_m3_qmm_gguf_q8_0_h8x8_32x64(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant M3AffH8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    uint n32 = p.K >> 5u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            device const uint8_t *bp = w + (ulong(gr) * n32 + (k0 >> 5u)) * 34u;
            float d = float(as_type<half>(ushort(uint(bp[0]) | (uint(bp[1]) << 8u))));
            device const int8_t *qs = (device const int8_t *)(bp + 2u + h16 * 16u);
            dw[0] = half4(clamp(float4(qs[0], qs[1], qs[2], qs[3]) * d, -65504.0f, 65504.0f));
            dw[1] = half4(clamp(float4(qs[4], qs[5], qs[6], qs[7]) * d, -65504.0f, 65504.0f));
            dw[2] = half4(clamp(float4(qs[8], qs[9], qs[10], qs[11]) * d, -65504.0f, 65504.0f));
            dw[3] = half4(clamp(float4(qs[12], qs[13], qs[14], qs[15]) * d, -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

kernel void be_m3_qmm_fp4_h8x8_32x64(
    device const uint *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    bool is_nv = (p.bits != 0u);
    uint wpr = p.K >> 3u, spr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            uint g16 = (k0 >> 4u) + h16;
            uint2 w2 = ((device const uint2 *)(w + ulong(gr) * wpr))[g16];
            uint8_t sb = s[ulong(gr) * spr + (is_nv ? g16 : (k0 >> 5u))];
            float sc = (is_nv ? gf_fp8_e4m3(sb) : gf_ue8m0(sb)) * p.gm;
            half hsc = half(clamp(sc, -10917.0f, 10917.0f));
            dw[0] = gf_e2m1x4_to_half4(w2.x) * hsc;
            dw[1] = gf_e2m1x4_to_half4(w2.x >> 16u) * hsc;
            dw[2] = gf_e2m1x4_to_half4(w2.y) * hsc;
            dw[3] = gf_e2m1x4_to_half4(w2.y >> 16u) * hsc;
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

constant float kGfJh2Lut[4] = { -1.51044375f, -0.45283125f, 0.45283125f, 1.51044375f };
kernel void be_m3_qmm_jh2_h8x8_32x64(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    float sc = (gr < p.N) ? gf_fp16(s[gr]) : 0.0f;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            uint word = w[ulong(gr) * p.wpr + (k0 >> 4u) + h16];
            dw[0] = half4(clamp(float4(kGfJh2Lut[word & 3u], kGfJh2Lut[(word >> 2u) & 3u], kGfJh2Lut[(word >> 4u) & 3u], kGfJh2Lut[(word >> 6u) & 3u]) * sc, -65504.0f, 65504.0f));
            dw[1] = half4(clamp(float4(kGfJh2Lut[(word >> 8u) & 3u], kGfJh2Lut[(word >> 10u) & 3u], kGfJh2Lut[(word >> 12u) & 3u], kGfJh2Lut[(word >> 14u) & 3u]) * sc, -65504.0f, 65504.0f));
            dw[2] = half4(clamp(float4(kGfJh2Lut[(word >> 16u) & 3u], kGfJh2Lut[(word >> 18u) & 3u], kGfJh2Lut[(word >> 20u) & 3u], kGfJh2Lut[(word >> 22u) & 3u]) * sc, -65504.0f, 65504.0f));
            dw[3] = half4(clamp(float4(kGfJh2Lut[(word >> 24u) & 3u], kGfJh2Lut[(word >> 26u) & 3u], kGfJh2Lut[(word >> 28u) & 3u], kGfJh2Lut[(word >> 30u) & 3u]) * sc, -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

/* Wave 12C: 128-Thread Metal 3 JANGH 32x64 Inline-H32 ROT_OUT (bits=2 & 3, 7,936 B <= 8 KiB, 0 B alloca!)
 *   - Runs inline FWHT-32 via simd_shuffle_xor on each 32x32 sX tile in registers (kills p_fwht32 + b_xhad DRAM pass!) */
constant float kGfJh3Lut[8] = {
    -2.146725f, -1.359375f, -0.746025f, -0.237075f,
     0.237075f,  0.746025f,  1.359375f,  2.146725f
};
kernel void be_m3_qmm_jh_rot_h8x8_32x64(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16))); /* 2,304 B (aliased for sEdge) */
    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B -> Total = 6,912 B <= 8 KiB GOLD! */
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    float sc = (gr < p.N) ? gf_fp16(s[gr]) : 0.0f;
    const bool do_fwht = (p.gs == 32u);
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 4 SGs load 8 rows each (32 lanes = 32 K cols), inline register FWHT-32 when p.gs == 32! */
        for (uint r = sg; r < 32u; r += 4u) {
            uint gm = m0 + r;
            float v = (gm < p.M) ? x[ulong(gm) * p.K + k0 + lane] : 0.0f;
            if (do_fwht) {
                #pragma clang loop unroll(full)
                for (ushort st = 1; st <= 16; st <<= 1) {
                    float pv = simd_shuffle_xor(v, st);
                    v = ((lane & uint(st)) == 0u) ? (v + pv) : (pv - v);
                }
                v *= 0.1767766953f;
            }
            sX[r * 36u + lane] = half(clamp(v, -65504.0f, 65504.0f));
        }

        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            if (p.bits == 2u) {
                uint word = w[ulong(gr) * p.wpr + (k0 >> 4u) + h16];
                dw[0] = half4(clamp(float4(kGfJh2Lut[word & 3u], kGfJh2Lut[(word >> 2u) & 3u], kGfJh2Lut[(word >> 4u) & 3u], kGfJh2Lut[(word >> 6u) & 3u]) * sc, -65504.0f, 65504.0f));
                dw[1] = half4(clamp(float4(kGfJh2Lut[(word >> 8u) & 3u], kGfJh2Lut[(word >> 10u) & 3u], kGfJh2Lut[(word >> 12u) & 3u], kGfJh2Lut[(word >> 14u) & 3u]) * sc, -65504.0f, 65504.0f));
                dw[2] = half4(clamp(float4(kGfJh2Lut[(word >> 16u) & 3u], kGfJh2Lut[(word >> 18u) & 3u], kGfJh2Lut[(word >> 20u) & 3u], kGfJh2Lut[(word >> 22u) & 3u]) * sc, -65504.0f, 65504.0f));
                dw[3] = half4(clamp(float4(kGfJh2Lut[(word >> 24u) & 3u], kGfJh2Lut[(word >> 26u) & 3u], kGfJh2Lut[(word >> 28u) & 3u], kGfJh2Lut[(word >> 30u) & 3u]) * sc, -65504.0f, 65504.0f));
            } else {
                /* 3-bit packed: 16 elems = 48 bits; 32 elems = 3 uint32 words! */
                device const uint *wr = w + ulong(gr) * p.wpr + (k0 >> 5u) * 3u;
                uint w0 = wr[0], w1 = wr[1], w2 = wr[2];
                if (h16 == 0u) {
                    uint b0 = w0, b1 = (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u);
                    dw[0] = half4(clamp(float4(kGfJh3Lut[b0 & 7u], kGfJh3Lut[(b0 >> 3u) & 7u], kGfJh3Lut[(b0 >> 6u) & 7u], kGfJh3Lut[(b0 >> 9u) & 7u]) * sc, -65504.0f, 65504.0f));
                    dw[1] = half4(clamp(float4(kGfJh3Lut[(b0 >> 12u) & 7u], kGfJh3Lut[(b0 >> 15u) & 7u], kGfJh3Lut[(b0 >> 18u) & 7u], kGfJh3Lut[(b0 >> 21u) & 7u]) * sc, -65504.0f, 65504.0f));
                    dw[2] = half4(clamp(float4(kGfJh3Lut[b1 & 7u], kGfJh3Lut[(b1 >> 3u) & 7u], kGfJh3Lut[(b1 >> 6u) & 7u], kGfJh3Lut[(b1 >> 9u) & 7u]) * sc, -65504.0f, 65504.0f));
                    dw[3] = half4(clamp(float4(kGfJh3Lut[(b1 >> 12u) & 7u], kGfJh3Lut[(b1 >> 15u) & 7u], kGfJh3Lut[(b1 >> 18u) & 7u], kGfJh3Lut[(b1 >> 21u) & 7u]) * sc, -65504.0f, 65504.0f));
                } else {
                    uint b0 = (w1 >> 16u) | ((w2 & 0xFFu) << 16u), b1 = w2 >> 8u;
                    dw[0] = half4(clamp(float4(kGfJh3Lut[b0 & 7u], kGfJh3Lut[(b0 >> 3u) & 7u], kGfJh3Lut[(b0 >> 6u) & 7u], kGfJh3Lut[(b0 >> 9u) & 7u]) * sc, -65504.0f, 65504.0f));
                    dw[1] = half4(clamp(float4(kGfJh3Lut[(b0 >> 12u) & 7u], kGfJh3Lut[(b0 >> 15u) & 7u], kGfJh3Lut[(b0 >> 18u) & 7u], kGfJh3Lut[(b0 >> 21u) & 7u]) * sc, -65504.0f, 65504.0f));
                    dw[2] = half4(clamp(float4(kGfJh3Lut[b1 & 7u], kGfJh3Lut[(b1 >> 3u) & 7u], kGfJh3Lut[(b1 >> 6u) & 7u], kGfJh3Lut[(b1 >> 9u) & 7u]) * sc, -65504.0f, 65504.0f));
                    dw[3] = half4(clamp(float4(kGfJh3Lut[(b1 >> 12u) & 7u], kGfJh3Lut[(b1 >> 15u) & 7u], kGfJh3Lut[(b1 >> 18u) & 7u], kGfJh3Lut[(b1 >> 21u) & 7u]) * sc, -65504.0f, 65504.0f));
                }
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

/* Wave 29E: Single-Weight-Walk BM=16 GGUF Verify Kernels (Q4_K, Q6_K, Q8_0) — 0 B TG SRAM GOLD, 0 barriers, L1-cached x, 0-ULP M=1..16! */
kernel void be_m_gguf_verify16_q4k(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 16u;
    if (m0 >= p.M || row >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);
    uint bpr = p.K >> 8u;
    device const uint8_t *rb = w + ulong(row) * bpr * 144u;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    if (m_cnt == 1u) {
        device const float *xr0 = x + ulong(m0) * p.K;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 144u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
            uint s_lo, m_lo, s_hi, m_hi;
            gf_q4k_sc(bp + 4u, grp * 2u, s_lo, m_lo);
            gf_q4k_sc(bp + 4u, grp * 2u + 1u, s_hi, m_hi);
            uint q4 = gf_rd_u32(bp, 16u + grp * 32u + in_g);
            float4 vlo = float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
            float4 vhi = float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
            float d_slo = d * float(s_lo), ndm_mlo = -dm * float(m_lo);
            float d_shi = d * float(s_hi), ndm_mhi = -dm * float(m_hi);
            device const float *xr = xr0 + b * 256u + grp * 64u + in_g;
            float4 xlo = *(device const float4 *)(xr);
            float4 xhi = *(device const float4 *)(xr + 32u);
            float sx_lo = xlo.x + xlo.y + xlo.z + xlo.w;
            float sx_hi = xhi.x + xhi.y + xhi.z + xhi.w;
            a0.x = fma(d_slo, dot(vlo, xlo), fma(ndm_mlo, sx_lo, fma(d_shi, dot(vhi, xhi), fma(ndm_mhi, sx_hi, a0.x))));
        }
        float s0 = simd_sum(a0.x);
        if (lane == 0u) y[ulong(m0) * p.N + row] = s0;
        return;
    }

    #define GF_MAC_Q4K_D(RI, ACC) do { \
        device const float *_xr = x + ulong(m0 + (RI)) * p.K + kb; \
        float4 _xlo = *(device const float4 *)(_xr); \
        float4 _xhi = *(device const float4 *)(_xr + 32u); \
        float _sx_lo = _xlo.x + _xlo.y + _xlo.z + _xlo.w; \
        float _sx_hi = _xhi.x + _xhi.y + _xhi.z + _xhi.w; \
        (ACC) = fma(d_slo, dot(vlo, _xlo), fma(ndm_mlo, _sx_lo, fma(d_shi, dot(vhi, _xhi), fma(ndm_mhi, _sx_hi, (ACC))))); \
    } while (0)
    #define GF_MAC_Q4K_DG(RI, ACC) do { if ((RI) < m_cnt) GF_MAC_Q4K_D(RI, ACC); } while (0)

    if (m_cnt == 16u) {
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 144u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
            uint s_lo, m_lo, s_hi, m_hi;
            gf_q4k_sc(bp + 4u, grp * 2u, s_lo, m_lo);
            gf_q4k_sc(bp + 4u, grp * 2u + 1u, s_hi, m_hi);
            uint q4 = gf_rd_u32(bp, 16u + grp * 32u + in_g);
            float4 vlo = float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
            float4 vhi = float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
            float d_slo = d * float(s_lo), ndm_mlo = -dm * float(m_lo);
            float d_shi = d * float(s_hi), ndm_mhi = -dm * float(m_hi);
            uint kb = b * 256u + grp * 64u + in_g;
            GF_MAC_Q4K_D(0u, a0.x);  GF_MAC_Q4K_D(1u, a0.y);  GF_MAC_Q4K_D(2u, a0.z);  GF_MAC_Q4K_D(3u, a0.w);
            GF_MAC_Q4K_D(4u, a1.x);  GF_MAC_Q4K_D(5u, a1.y);  GF_MAC_Q4K_D(6u, a1.z);  GF_MAC_Q4K_D(7u, a1.w);
            GF_MAC_Q4K_D(8u, a2.x);  GF_MAC_Q4K_D(9u, a2.y);  GF_MAC_Q4K_D(10u, a2.z); GF_MAC_Q4K_D(11u, a2.w);
            GF_MAC_Q4K_D(12u, a3.x); GF_MAC_Q4K_D(13u, a3.y); GF_MAC_Q4K_D(14u, a3.z); GF_MAC_Q4K_D(15u, a3.w);
        }
    } else {
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 144u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
            uint s_lo, m_lo, s_hi, m_hi;
            gf_q4k_sc(bp + 4u, grp * 2u, s_lo, m_lo);
            gf_q4k_sc(bp + 4u, grp * 2u + 1u, s_hi, m_hi);
            uint q4 = gf_rd_u32(bp, 16u + grp * 32u + in_g);
            float4 vlo = float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u));
            float4 vhi = float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
            float d_slo = d * float(s_lo), ndm_mlo = -dm * float(m_lo);
            float d_shi = d * float(s_hi), ndm_mhi = -dm * float(m_hi);
            uint kb = b * 256u + grp * 64u + in_g;
            GF_MAC_Q4K_DG(0u, a0.x); GF_MAC_Q4K_DG(1u, a0.y); GF_MAC_Q4K_DG(2u, a0.z); GF_MAC_Q4K_DG(3u, a0.w);
            GF_MAC_Q4K_DG(4u, a1.x); GF_MAC_Q4K_DG(5u, a1.y); GF_MAC_Q4K_DG(6u, a1.z); GF_MAC_Q4K_DG(7u, a1.w);
            if (m_cnt > 8u) {
                GF_MAC_Q4K_DG(8u, a2.x);  GF_MAC_Q4K_DG(9u, a2.y);  GF_MAC_Q4K_DG(10u, a2.z); GF_MAC_Q4K_DG(11u, a2.w);
                GF_MAC_Q4K_DG(12u, a3.x); GF_MAC_Q4K_DG(13u, a3.y); GF_MAC_Q4K_DG(14u, a3.z); GF_MAC_Q4K_DG(15u, a3.w);
            }
        }
    }
    #undef GF_MAC_Q4K_D
    #undef GF_MAC_Q4K_DG
    #define GF_V16_EMIT(IDX, ACC_EL) do { if ((IDX) < m_cnt) { float _s = simd_sum(ACC_EL); if (lane == 0u) y[ulong(m0 + (IDX)) * p.N + row] = _s; } } while (0)
    GF_V16_EMIT(0u, a0.x);  GF_V16_EMIT(1u, a0.y);  GF_V16_EMIT(2u, a0.z);  GF_V16_EMIT(3u, a0.w);
    GF_V16_EMIT(4u, a1.x);  GF_V16_EMIT(5u, a1.y);  GF_V16_EMIT(6u, a1.z);  GF_V16_EMIT(7u, a1.w);
    if (m_cnt > 8u) {
        GF_V16_EMIT(8u, a2.x);  GF_V16_EMIT(9u, a2.y);  GF_V16_EMIT(10u, a2.z); GF_V16_EMIT(11u, a2.w);
        GF_V16_EMIT(12u, a3.x); GF_V16_EMIT(13u, a3.y); GF_V16_EMIT(14u, a3.z); GF_V16_EMIT(15u, a3.w);
    }
    #undef GF_V16_EMIT
}

kernel void be_m_gguf_verify16_q6k(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 16u;
    if (m0 >= p.M || row >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);
    uint bpr = p.K >> 8u;
    device const uint8_t *rb = w + ulong(row) * bpr * 210u;
    uint is_off = lane >> 4u;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    if (m_cnt == 1u) {
        device const float *xr = x + ulong(m0) * p.K;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 210u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u)));
            device const int8_t *sc = (device const int8_t *)(bp + 192u);
            uint8_t ql0 = bp[lane], ql1 = bp[32u + lane], qh0 = bp[128u + lane];
            float w00 = float(sc[is_off + 0u]) * float(int((ql0 & 15u) | (((qh0 >> 0u) & 3u) << 4u)) - 32);
            float w01 = float(sc[is_off + 2u]) * float(int((ql1 & 15u) | (((qh0 >> 2u) & 3u) << 4u)) - 32);
            float w02 = float(sc[is_off + 4u]) * float(int((ql0 >> 4u) | (((qh0 >> 4u) & 3u) << 4u)) - 32);
            float w03 = float(sc[is_off + 6u]) * float(int((ql1 >> 4u) | (((qh0 >> 6u) & 3u) << 4u)) - 32);
            uint8_t ql2 = bp[64u + lane], ql3 = bp[96u + lane], qh1 = bp[160u + lane];
            float w10 = float(sc[8u + is_off + 0u]) * float(int((ql2 & 15u) | (((qh1 >> 0u) & 3u) << 4u)) - 32);
            float w11 = float(sc[8u + is_off + 2u]) * float(int((ql3 & 15u) | (((qh1 >> 2u) & 3u) << 4u)) - 32);
            float w12 = float(sc[8u + is_off + 4u]) * float(int((ql2 >> 4u) | (((qh1 >> 4u) & 3u) << 4u)) - 32);
            float w13 = float(sc[8u + is_off + 6u]) * float(int((ql3 >> 4u) | (((qh1 >> 6u) & 3u) << 4u)) - 32);
            uint kb0 = b * 256u + lane, kb1 = kb0 + 128u;
            float s_a = fma(w00, xr[kb0], fma(w01, xr[kb0 + 32u], fma(w02, xr[kb0 + 64u], w03 * xr[kb0 + 96u])));
            float s_b = fma(w10, xr[kb1], fma(w11, xr[kb1 + 32u], fma(w12, xr[kb1 + 64u], w13 * xr[kb1 + 96u])));
            a0.x = fma(d, s_a + s_b, a0.x);
        }
        float s0 = simd_sum(a0.x);
        if (lane == 0u) y[ulong(m0) * p.N + row] = s0;
        return;
    }

    #define GF_MAC_Q6K_D(RI, ACC) do { \
        device const float *_xr0 = x + ulong(m0 + (RI)) * p.K + kb0; \
        device const float *_xr1 = _xr0 + 128u; \
        float _sa = fma(w00, _xr0[0u], fma(w01, _xr0[32u], fma(w02, _xr0[64u], w03 * _xr0[96u]))); \
        float _sb = fma(w10, _xr1[0u], fma(w11, _xr1[32u], fma(w12, _xr1[64u], w13 * _xr1[96u]))); \
        (ACC) = fma(d, _sa + _sb, (ACC)); \
    } while (0)
    #define GF_MAC_Q6K_DG(RI, ACC) do { if ((RI) < m_cnt) GF_MAC_Q6K_D(RI, ACC); } while (0)

    if (m_cnt == 16u) {
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 210u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u)));
            device const int8_t *sc = (device const int8_t *)(bp + 192u);
            uint8_t ql0 = bp[lane], ql1 = bp[32u + lane], qh0 = bp[128u + lane];
            float w00 = float(sc[is_off + 0u]) * float(int((ql0 & 15u) | (((qh0 >> 0u) & 3u) << 4u)) - 32);
            float w01 = float(sc[is_off + 2u]) * float(int((ql1 & 15u) | (((qh0 >> 2u) & 3u) << 4u)) - 32);
            float w02 = float(sc[is_off + 4u]) * float(int((ql0 >> 4u) | (((qh0 >> 4u) & 3u) << 4u)) - 32);
            float w03 = float(sc[is_off + 6u]) * float(int((ql1 >> 4u) | (((qh0 >> 6u) & 3u) << 4u)) - 32);
            uint8_t ql2 = bp[64u + lane], ql3 = bp[96u + lane], qh1 = bp[160u + lane];
            float w10 = float(sc[8u + is_off + 0u]) * float(int((ql2 & 15u) | (((qh1 >> 0u) & 3u) << 4u)) - 32);
            float w11 = float(sc[8u + is_off + 2u]) * float(int((ql3 & 15u) | (((qh1 >> 2u) & 3u) << 4u)) - 32);
            float w12 = float(sc[8u + is_off + 4u]) * float(int((ql2 >> 4u) | (((qh1 >> 4u) & 3u) << 4u)) - 32);
            float w13 = float(sc[8u + is_off + 6u]) * float(int((ql3 >> 4u) | (((qh1 >> 6u) & 3u) << 4u)) - 32);
            uint kb0 = b * 256u + lane;
            GF_MAC_Q6K_D(0u, a0.x);  GF_MAC_Q6K_D(1u, a0.y);  GF_MAC_Q6K_D(2u, a0.z);  GF_MAC_Q6K_D(3u, a0.w);
            GF_MAC_Q6K_D(4u, a1.x);  GF_MAC_Q6K_D(5u, a1.y);  GF_MAC_Q6K_D(6u, a1.z);  GF_MAC_Q6K_D(7u, a1.w);
            GF_MAC_Q6K_D(8u, a2.x);  GF_MAC_Q6K_D(9u, a2.y);  GF_MAC_Q6K_D(10u, a2.z); GF_MAC_Q6K_D(11u, a2.w);
            GF_MAC_Q6K_D(12u, a3.x); GF_MAC_Q6K_D(13u, a3.y); GF_MAC_Q6K_D(14u, a3.z); GF_MAC_Q6K_D(15u, a3.w);
        }
    } else {
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 210u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u)));
            device const int8_t *sc = (device const int8_t *)(bp + 192u);
            uint8_t ql0 = bp[lane], ql1 = bp[32u + lane], qh0 = bp[128u + lane];
            float w00 = float(sc[is_off + 0u]) * float(int((ql0 & 15u) | (((qh0 >> 0u) & 3u) << 4u)) - 32);
            float w01 = float(sc[is_off + 2u]) * float(int((ql1 & 15u) | (((qh0 >> 2u) & 3u) << 4u)) - 32);
            float w02 = float(sc[is_off + 4u]) * float(int((ql0 >> 4u) | (((qh0 >> 4u) & 3u) << 4u)) - 32);
            float w03 = float(sc[is_off + 6u]) * float(int((ql1 >> 4u) | (((qh0 >> 6u) & 3u) << 4u)) - 32);
            uint8_t ql2 = bp[64u + lane], ql3 = bp[96u + lane], qh1 = bp[160u + lane];
            float w10 = float(sc[8u + is_off + 0u]) * float(int((ql2 & 15u) | (((qh1 >> 0u) & 3u) << 4u)) - 32);
            float w11 = float(sc[8u + is_off + 2u]) * float(int((ql3 & 15u) | (((qh1 >> 2u) & 3u) << 4u)) - 32);
            float w12 = float(sc[8u + is_off + 4u]) * float(int((ql2 >> 4u) | (((qh1 >> 4u) & 3u) << 4u)) - 32);
            float w13 = float(sc[8u + is_off + 6u]) * float(int((ql3 >> 4u) | (((qh1 >> 6u) & 3u) << 4u)) - 32);
            uint kb0 = b * 256u + lane;
            GF_MAC_Q6K_DG(0u, a0.x); GF_MAC_Q6K_DG(1u, a0.y); GF_MAC_Q6K_DG(2u, a0.z); GF_MAC_Q6K_DG(3u, a0.w);
            GF_MAC_Q6K_DG(4u, a1.x); GF_MAC_Q6K_DG(5u, a1.y); GF_MAC_Q6K_DG(6u, a1.z); GF_MAC_Q6K_DG(7u, a1.w);
            if (m_cnt > 8u) {
                GF_MAC_Q6K_DG(8u, a2.x);  GF_MAC_Q6K_DG(9u, a2.y);  GF_MAC_Q6K_DG(10u, a2.z); GF_MAC_Q6K_DG(11u, a2.w);
                GF_MAC_Q6K_DG(12u, a3.x); GF_MAC_Q6K_DG(13u, a3.y); GF_MAC_Q6K_DG(14u, a3.z); GF_MAC_Q6K_DG(15u, a3.w);
            }
        }
    }
    #undef GF_MAC_Q6K_D
    #undef GF_MAC_Q6K_DG
    #define GF_V16_EMIT(IDX, ACC_EL) do { if ((IDX) < m_cnt) { float _s = simd_sum(ACC_EL); if (lane == 0u) y[ulong(m0 + (IDX)) * p.N + row] = _s; } } while (0)
    GF_V16_EMIT(0u, a0.x);  GF_V16_EMIT(1u, a0.y);  GF_V16_EMIT(2u, a0.z);  GF_V16_EMIT(3u, a0.w);
    GF_V16_EMIT(4u, a1.x);  GF_V16_EMIT(5u, a1.y);  GF_V16_EMIT(6u, a1.z);  GF_V16_EMIT(7u, a1.w);
    if (m_cnt > 8u) {
        GF_V16_EMIT(8u, a2.x);  GF_V16_EMIT(9u, a2.y);  GF_V16_EMIT(10u, a2.z); GF_V16_EMIT(11u, a2.w);
        GF_V16_EMIT(12u, a3.x); GF_V16_EMIT(13u, a3.y); GF_V16_EMIT(14u, a3.z); GF_V16_EMIT(15u, a3.w);
    }
    #undef GF_V16_EMIT
}

/* Wave 29E: Q8_0 Single-Weight-Walk BM=16 Verify (8 blocks=256 elems/step, 2B-aligned packed_ushort4, 0 B TG SRAM GOLD, 0 barriers, 0-ULP M=1..16!) */
kernel void be_m_gguf_verify16_q8_0(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 16u;
    if (m0 >= p.M || row >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);
    uint bpr = p.K >> 5u, n8 = bpr >> 3u;
    device const uint8_t *rb = w + ulong(row) * bpr * 34ul;
    uint blk_in8 = lane >> 2u, off8 = (lane & 3u) << 3u;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    if (m_cnt == 1u) {
        device const float *xr0 = x + ulong(m0) * p.K;
        for (uint g8 = 0u; g8 < n8; ++g8) {
            uint b = (g8 << 3u) + blk_in8;
            device const uint8_t *bp = rb + ulong(b) * 34ul;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            uint2 q = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + 2u + off8)));
            float4 w0 = float4(as_type<char4>(q.x)), w1 = float4(as_type<char4>(q.y));
            device const float *xr = xr0 + (b << 5u) + off8;
            float dp = dot(w0, float4(*(device const packed_float4 *)xr))
                     + dot(w1, float4(*(device const packed_float4 *)(xr + 4u)));
            a0.x = fma(dp, sc, a0.x);
        }
        for (uint b = (n8 << 3u); b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 34ul;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            a0.x = fma(float(((device const int8_t *)(bp + 2u))[lane]) * sc, xr0[(b << 5u) + lane], a0.x);
        }
        float s0 = simd_sum(a0.x);
        if (lane == 0u) y[ulong(m0) * p.N + row] = s0;
        return;
    }

    #define GF_MAC_Q8_D(RI, ACC) do { \
        device const float *_xr = x + ulong(m0 + (RI)) * p.K + kb; \
        float _dp = dot(w0, float4(*(device const packed_float4 *)_xr)) \
                  + dot(w1, float4(*(device const packed_float4 *)(_xr + 4u))); \
        (ACC) = fma(_dp, sc, (ACC)); \
    } while (0)
    #define GF_MAC_Q8_DG(RI, ACC) do { if ((RI) < m_cnt) GF_MAC_Q8_D(RI, ACC); } while (0)

    if (m_cnt == 16u) {
        for (uint g8 = 0u; g8 < n8; ++g8) {
            uint b = (g8 << 3u) + blk_in8;
            device const uint8_t *bp = rb + ulong(b) * 34ul;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            uint2 q = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + 2u + off8)));
            float4 w0 = float4(as_type<char4>(q.x)), w1 = float4(as_type<char4>(q.y));
            uint kb = (b << 5u) + off8;
            GF_MAC_Q8_D(0u, a0.x);  GF_MAC_Q8_D(1u, a0.y);  GF_MAC_Q8_D(2u, a0.z);  GF_MAC_Q8_D(3u, a0.w);
            GF_MAC_Q8_D(4u, a1.x);  GF_MAC_Q8_D(5u, a1.y);  GF_MAC_Q8_D(6u, a1.z);  GF_MAC_Q8_D(7u, a1.w);
            GF_MAC_Q8_D(8u, a2.x);  GF_MAC_Q8_D(9u, a2.y);  GF_MAC_Q8_D(10u, a2.z); GF_MAC_Q8_D(11u, a2.w);
            GF_MAC_Q8_D(12u, a3.x); GF_MAC_Q8_D(13u, a3.y); GF_MAC_Q8_D(14u, a3.z); GF_MAC_Q8_D(15u, a3.w);
        }
    } else {
        for (uint g8 = 0u; g8 < n8; ++g8) {
            uint b = (g8 << 3u) + blk_in8;
            device const uint8_t *bp = rb + ulong(b) * 34ul;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            uint2 q = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + 2u + off8)));
            float4 w0 = float4(as_type<char4>(q.x)), w1 = float4(as_type<char4>(q.y));
            uint kb = (b << 5u) + off8;
            GF_MAC_Q8_DG(0u, a0.x); GF_MAC_Q8_DG(1u, a0.y); GF_MAC_Q8_DG(2u, a0.z); GF_MAC_Q8_DG(3u, a0.w);
            GF_MAC_Q8_DG(4u, a1.x); GF_MAC_Q8_DG(5u, a1.y); GF_MAC_Q8_DG(6u, a1.z); GF_MAC_Q8_DG(7u, a1.w);
            if (m_cnt > 8u) {
                GF_MAC_Q8_DG(8u, a2.x);  GF_MAC_Q8_DG(9u, a2.y);  GF_MAC_Q8_DG(10u, a2.z); GF_MAC_Q8_DG(11u, a2.w);
                GF_MAC_Q8_DG(12u, a3.x); GF_MAC_Q8_DG(13u, a3.y); GF_MAC_Q8_DG(14u, a3.z); GF_MAC_Q8_DG(15u, a3.w);
            }
        }
    }
    #undef GF_MAC_Q8_D
    #undef GF_MAC_Q8_DG
    for (uint b = (n8 << 3u); b < bpr; ++b) {
        device const uint8_t *bp = rb + ulong(b) * 34ul;
        float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        float wv = float(((device const int8_t *)(bp + 2u))[lane]) * sc;
        for (uint r = 0u; r < m_cnt; ++r) {
            float xv = x[ulong(m0 + r) * p.K + (b << 5u) + lane];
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
    #define GF_V16_EMIT(IDX, ACC_EL) do { if ((IDX) < m_cnt) { float _s = simd_sum(ACC_EL); if (lane == 0u) y[ulong(m0 + (IDX)) * p.N + row] = _s; } } while (0)
    GF_V16_EMIT(0u, a0.x);  GF_V16_EMIT(1u, a0.y);  GF_V16_EMIT(2u, a0.z);  GF_V16_EMIT(3u, a0.w);
    GF_V16_EMIT(4u, a1.x);  GF_V16_EMIT(5u, a1.y);  GF_V16_EMIT(6u, a1.z);  GF_V16_EMIT(7u, a1.w);
    if (m_cnt > 8u) {
        GF_V16_EMIT(8u, a2.x);  GF_V16_EMIT(9u, a2.y);  GF_V16_EMIT(10u, a2.z); GF_V16_EMIT(11u, a2.w);
        GF_V16_EMIT(12u, a3.x); GF_V16_EMIT(13u, a3.y); GF_V16_EMIT(14u, a3.z); GF_V16_EMIT(15u, a3.w);
    }
    #undef GF_V16_EMIT
}
/* Wave 11E: Metal 3 (M1-M4) 32x64 simdgroup_half8x8 Prefill for GGUF Q5_K, Q3_K, Q2_K, IQ4_NL/Q4_0, & FP8/MXFP8
 * (<= 7.9 KiB TG SRAM = 4 TGs/core on Apple7/8 M1/M2, 0 B alloca -> 3-7x faster M1-M4 prefill!) */
kernel void be_m3_qmm_gguf_q5k_h8x8_32x64(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant M3AffH8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    uint bpr = p.K >> 8u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            uint b = k0 >> 8u, in_b = k0 & 255u;
            uint grp = in_b >> 6u, hi = (in_b >> 5u) & 1u;
            device const uint8_t *bp = w + (ulong(gr) * bpr + b) * 176u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
            uint sc_u, mn_u; gf_q4k_sc(bp + 4u, grp * 2u + hi, sc_u, mn_u);
            float ds = d * float(sc_u), dmn = -dm * float(mn_u);
            uint hb_sh = grp * 2u + hi;
            uint off16 = h16 * 16u;
            device const uint8_t *qhp = bp + 16u + off16;
            device const uint8_t *qsp = bp + 48u + grp * 32u + off16;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint base = j * 4u;
                float4 qv = float4(
                    float(((hi ? (qsp[base + 0u] >> 4u) : (qsp[base + 0u] & 15u)) | (((qhp[base + 0u] >> hb_sh) & 1u) << 4u))),
                    float(((hi ? (qsp[base + 1u] >> 4u) : (qsp[base + 1u] & 15u)) | (((qhp[base + 1u] >> hb_sh) & 1u) << 4u))),
                    float(((hi ? (qsp[base + 2u] >> 4u) : (qsp[base + 2u] & 15u)) | (((qhp[base + 2u] >> hb_sh) & 1u) << 4u))),
                    float(((hi ? (qsp[base + 3u] >> 4u) : (qsp[base + 3u] & 15u)) | (((qhp[base + 3u] >> hb_sh) & 1u) << 4u))));
                dw[j] = half4(clamp(fma(qv, float4(ds), float4(dmn)), -65504.0f, 65504.0f));
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

kernel void be_m3_qmm_gguf_q3k_h8x8_32x64(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant M3AffH8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    uint bpr = p.K >> 8u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            uint b = k0 >> 8u, in_b = k0 & 255u;
            uint g = in_b >> 7u, s = (in_b >> 5u) & 3u;
            device const uint8_t *bp = w + (ulong(gr) * bpr + b) * 110u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 108u)));
            device const uint8_t *sc12 = bp + 96u;
            uint is = g * 8u + s * 2u + h16;
            uint low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
            uint hi2 = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
            float ds = d * float(int(low4 | (hi2 << 4u)) - 32);
            uint off16 = h16 * 16u;
            uint hb_sh = 4u * g + s;
            device const uint8_t *qhp = bp + off16;
            device const uint8_t *qsp = bp + 32u + g * 32u + off16;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint base = j * 4u;
                float4 qv = float4(
                    float(int(((qsp[base + 0u] >> (2u * s)) & 3u) | (((qhp[base + 0u] >> hb_sh) & 1u) << 2u)) - 4),
                    float(int(((qsp[base + 1u] >> (2u * s)) & 3u) | (((qhp[base + 1u] >> hb_sh) & 1u) << 2u)) - 4),
                    float(int(((qsp[base + 2u] >> (2u * s)) & 3u) | (((qhp[base + 2u] >> hb_sh) & 1u) << 2u)) - 4),
                    float(int(((qsp[base + 3u] >> (2u * s)) & 3u) | (((qhp[base + 3u] >> hb_sh) & 1u) << 2u)) - 4));
                dw[j] = half4(clamp(qv * ds, -65504.0f, 65504.0f));
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

kernel void be_m3_qmm_gguf_q2k_h8x8_32x64(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant M3AffH8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    uint bpr = p.K >> 8u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            uint b = k0 >> 8u, in_b = k0 & 255u;
            uint g = in_b >> 7u, s = (in_b >> 5u) & 3u;
            device const uint8_t *bp = w + (ulong(gr) * bpr + b) * 84u;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 80u)));
            float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 82u)));
            uint8_t scb = bp[g * 8u + s * 2u + h16];
            float ds = d * float(scb & 15u), dmn = -dm * float(scb >> 4u);
            device const uint8_t *qsp = bp + 16u + g * 32u + h16 * 16u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint base = j * 4u;
                float4 qv = float4(
                    float((qsp[base + 0u] >> (2u * s)) & 3u),
                    float((qsp[base + 1u] >> (2u * s)) & 3u),
                    float((qsp[base + 2u] >> (2u * s)) & 3u),
                    float((qsp[base + 3u] >> (2u * s)) & 3u));
                dw[j] = half4(clamp(fma(qv, float4(ds), float4(dmn)), -65504.0f, 65504.0f));
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

kernel void be_m3_qmm_gguf_iq4nl_h8x8_32x64(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    uint bpr = p.K >> 5u;
    bool is_nl = (p.bits != 0u);
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            device const uint8_t *bp = w + (ulong(gr) * bpr + (k0 >> 5u)) * 18u;
            float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            device const uint8_t *qs = bp + 2u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint base = j * 4u;
                uint q0 = h16 ? (qs[base + 0u] >> 4u) : (qs[base + 0u] & 15u);
                uint q1 = h16 ? (qs[base + 1u] >> 4u) : (qs[base + 1u] & 15u);
                uint q2 = h16 ? (qs[base + 2u] >> 4u) : (qs[base + 2u] & 15u);
                uint q3 = h16 ? (qs[base + 3u] >> 4u) : (qs[base + 3u] & 15u);
                float4 fv = is_nl
                    ? float4(float(kGfIq4Nl[q0]), float(kGfIq4Nl[q1]), float(kGfIq4Nl[q2]), float(kGfIq4Nl[q3]))
                    : float4(float(int(q0) - 8), float(int(q1) - 8), float(int(q2) - 8), float(int(q3) - 8));
                dw[j] = half4(clamp(fv * sc, -65504.0f, 65504.0f));
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

/* Wave 15A-Core: Metal 3 (M1-M4) 32x64 simdgroup_half8x8 Prefill for GGUF IQ4_XS (6,912 B <= 8 KiB GOLD, 0 B alloca -> 30x M3 speedup!) */
kernel void be_m3_qmm_gguf_iq4xs_h8x8_32x64(
    device const uint8_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant M3AffH8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    uint bpr = p.K >> 8u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
            device const uint8_t *bp = w + (ulong(gr) * bpr + b) * 136ul;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            uint h = gf_rd_u16(bp, 2u);
            uint sc_u = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((h >> (2u * g)) & 3u) << 4u);
            float ds = d * float(int(sc_u) - 32);
            uint qoff = 8u + 16u * g;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint q4 = gf_rd_u32(bp, qoff + j * 4u);
                float4 fv = (h16 == 0u)
                    ? float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]),
                             float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u]))
                    : float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]),
                             float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u]));
                dw[j] = half4(clamp(fv * ds, -65504.0f, 65504.0f));
            }
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

/* Wave 16B: Universal Metal 3.2 (M1-M4) <= 7 KiB GOLD 0-BC simdgroup_half8x8 32x64 Prefill for ALL GGUF_EXT + Q4_1/Q5_0/Q5_1
 * Supports gt = p.bits in {3:Q4_1, 6:Q5_0, 7:Q5_1, 16:IQ2_XXS, 17:IQ2_XS, 18:IQ3_XXS, 19:IQ1_S,
 *                          21:IQ3_S, 22:IQ2_S, 23:IQ4_XS, 29:IQ1_M, 34:TQ1_0, 35:TQ2_0}. */
__attribute__((always_inline)) inline void gf_deq16_gguf_ext_to_tg(
    uint gt,
    device const uint8_t *w,
    device const GfIqGrids *iq_gr,
    uint gr,
    uint K,
    uint k0,
    uint h16,
    threadgroup half4 *dw)
{
    if (gt == 3u) {
        /* Q4_1 (20 B / 32) */
        uint bpr = K >> 5u;
        device const uint8_t *bp = w + (ulong(gr) * bpr + (k0 >> 5u)) * 20ul;
        float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        float mn = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_rd_u32(bp, 4u + j * 4u);
            float4 fv = (h16 == 0u)
                ? float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u))
                : float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
            dw[j] = half4(clamp(fma(fv, float4(sc), float4(mn)), -65504.0f, 65504.0f));
        }
    } else if (gt == 6u || gt == 7u) {
        /* Q5_0 (22 B / 32) or Q5_1 (24 B / 32) */
        uint bpr = K >> 5u;
        bool is_51 = (gt == 7u);
        uint bsz = is_51 ? 24u : 22u;
        device const uint8_t *bp = w + (ulong(gr) * bpr + (k0 >> 5u)) * ulong(bsz);
        float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        float mn = is_51 ? gf_fp16(uint16_t(gf_rd_u16(bp, 2u))) : (-16.0f * sc);
        uint qh = gf_rd_u32(bp, is_51 ? 4u : 2u) >> (h16 * 16u);
        uint qoff = is_51 ? 8u : 6u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_rd_u32(bp, qoff + j * 4u);
            uint hb = (qh >> (j * 4u));
            uint b0 = (h16 == 0u) ? (q4 & 15u) : ((q4 >> 4u) & 15u);
            uint b1 = (h16 == 0u) ? ((q4 >> 8u) & 15u) : ((q4 >> 12u) & 15u);
            uint b2 = (h16 == 0u) ? ((q4 >> 16u) & 15u) : ((q4 >> 20u) & 15u);
            uint b3 = (h16 == 0u) ? ((q4 >> 24u) & 15u) : ((q4 >> 28u) & 15u);
            float4 fv = float4(float(b0 | (((hb >> 0u) & 1u) << 4u)),
                               float(b1 | (((hb >> 1u) & 1u) << 4u)),
                               float(b2 | (((hb >> 2u) & 1u) << 4u)),
                               float(b3 | (((hb >> 3u) & 1u) << 4u)));
            dw[j] = half4(clamp(fma(fv, float4(sc), float4(mn)), -65504.0f, 65504.0f));
        }
    } else if (gt == 23u) {
        /* IQ4_XS (136 B / 256) */
        uint bpr = K >> 8u, b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        device const uint8_t *bp = w + (ulong(gr) * bpr + b) * 136ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint h = gf_rd_u16(bp, 2u);
        uint sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((h >> (2u * g)) & 3u) << 4u);
        float ds = d * float(int(sc) - 32);
        uint qoff = 8u + 16u * g;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_rd_u32(bp, qoff + j * 4u);
            float4 fv = (h16 == 0u)
                ? float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]),
                         float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u]))
                : float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]),
                         float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u]));
            dw[j] = half4(clamp(fv * ds, -65504.0f, 65504.0f));
        }
    } else if (gt == 16u || gt == 17u || gt == 22u) {
        /* IQ2_XXS (66 B), IQ2_XS (74 B), IQ2_S (82 B) / 256 */
        uint bpr = K >> 8u, b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        uint bsz = (gt == 16u) ? 66u : ((gt == 17u) ? 74u : 82u);
        device const uint8_t *bp = w + (ulong(gr) * bpr + b) * ulong(bsz);
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint aux = (gt == 16u) ? gf_rd_u32(bp, 6u + 8u * g) : 0u;
        uint ls = (gt == 16u) ? (aux >> 28u)
                              : (((gt == 17u) ? bp[66u + g] : bp[74u + g]) >> (4u * h16)) & 15u;
        float db = d * (0.25f * (0.5f + float(ls)));
        #pragma clang loop unroll(full)
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint l = h16 * 2u + p2;
            ulong g64 = 0UL;
            uint sgn = 0u;
            if (gt == 16u) {
                g64 = iq_gr->iq2xxs[bp[2u + 8u * g + l]];
                sgn = gf_ksigns((aux >> (7u * l)) & 127u);
            } else if (gt == 17u) {
                uint q = gf_rd_u16(bp, 2u + 8u * g + 2u * l);
                g64 = iq_gr->iq2xs[q & 511u];
                sgn = gf_ksigns(q >> 9u);
            } else {
                uint idx = uint(bp[2u + 4u * g + l]) | (((uint(bp[66u + g]) >> (2u * l)) & 3u) << 8u);
                g64 = iq_gr->iq2s[idx];
                sgn = bp[34u + 4u * g + l];
            }
            float4 v0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
            float4 v1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
            dw[p2 * 2u + 0u] = half4(clamp(v0 * db, -65504.0f, 65504.0f));
            dw[p2 * 2u + 1u] = half4(clamp(v1 * db, -65504.0f, 65504.0f));
        }
    } else if (gt == 18u || gt == 21u) {
        /* IQ3_XXS (98 B) & IQ3_S (110 B) / 256 */
        uint bpr = K >> 8u, b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        bool is_3s = (gt == 21u);
        device const uint8_t *bp = w + (ulong(gr) * bpr + b) * (is_3s ? 110ul : 98ul);
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint aux = is_3s ? 0u : gf_rd_u32(bp, 66u + 4u * g);
        float db = is_3s
            ? (d * float(1u + 2u * ((bp[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u)))
            : (d * (0.5f * (0.5f + float(aux >> 28u))));
        uint qh = is_3s ? bp[66u + g] : 0u;
        #pragma clang loop unroll(full)
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint l = h16 * 2u + p2;
            uint g0, g1, sgn;
            if (is_3s) {
                uint i0 = uint(bp[2u + 8u * g + 2u * l])      | (((qh >> (2u * l)) & 1u) << 8u);
                uint i1 = uint(bp[2u + 8u * g + 2u * l + 1u]) | (((qh >> (2u * l + 1u)) & 1u) << 8u);
                g0 = iq_gr->iq3s[i0]; g1 = iq_gr->iq3s[i1];
                sgn = bp[74u + 4u * g + l];
            } else {
                g0 = iq_gr->iq3xxs[bp[2u + 8u * g + 2u * l]];
                g1 = iq_gr->iq3xxs[bp[2u + 8u * g + 2u * l + 1u]];
                sgn = gf_ksigns((aux >> (7u * l)) & 127u);
            }
            float4 v0 = float4(as_type<uchar4>(g0)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
            float4 v1 = float4(as_type<uchar4>(g1)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
            dw[p2 * 2u + 0u] = half4(clamp(v0 * db, -65504.0f, 65504.0f));
            dw[p2 * 2u + 1u] = half4(clamp(v1 * db, -65504.0f, 65504.0f));
        }
    } else if (gt == 19u || gt == 29u) {
        /* IQ1_S (50 B) & IQ1_M (56 B) / 256 */
        uint bpr = K >> 8u, b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        bool is_1m = (gt == 29u);
        device const uint8_t *bp = w + (ulong(gr) * bpr + b) * (is_1m ? 56ul : 50ul);
        float d = 0.0f, db = 0.0f;
        uint qh16 = 0u;
        if (is_1m) {
            ushort4 sv = *(device const packed_ushort4 *)(bp + 48u);
            d = gf_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) |
                                 ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u)));
            uint sc_w = g >> 1u;
            uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w)));
            uint sc = (sw >> (6u * (g & 1u) + 3u * h16)) & 7u;
            db = d * float(2u * sc + 1u);
            qh16 = bp[32u + 2u * g + h16];
        } else {
            d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            qh16 = gf_rd_u16(bp, 34u + 2u * g);
            db = d * float(2u * ((qh16 >> 12u) & 7u) + 1u);
        }
        #pragma clang loop unroll(full)
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint l = h16 * 2u + p2;
            uint idx;
            float delta;
            if (is_1m) {
                uint sh4 = 4u * p2;
                idx = uint(bp[4u * g + l]) | (((qh16 >> sh4) & 7u) << 8u);
                delta = (qh16 & (8u << sh4)) ? -0.125f : 0.125f;
            } else {
                idx = uint(bp[2u + 4u * g + l]) | (((qh16 >> (3u * l)) & 7u) << 8u);
                delta = (qh16 & 0x8000u) ? -0.125f : 0.125f;
            }
            ulong g64 = iq_gr->iq1s[idx];
            float4 v0 = (float4(as_type<char4>(uint(g64))) + delta) * db;
            float4 v1 = (float4(as_type<char4>(uint(g64 >> 32u))) + delta) * db;
            dw[p2 * 2u + 0u] = half4(clamp(v0, -65504.0f, 65504.0f));
            dw[p2 * 2u + 1u] = half4(clamp(v1, -65504.0f, 65504.0f));
        }
    } else if (gt == 35u) {
        /* TQ2_0 (66 B / 256) */
        uint bpr = K >> 8u, b = k0 >> 8u, in_b = k0 & 255u;
        uint hh = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = w + (ulong(gr) * bpr + b) * 66ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 64u)));
        device const uint8_t *qsp = bp + hh * 32u + h16 * 16u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint base = j * 4u;
            float4 fv = float4(
                float(int((qsp[base + 0u] >> (2u * s)) & 3u) - 1),
                float(int((qsp[base + 1u] >> (2u * s)) & 3u) - 1),
                float(int((qsp[base + 2u] >> (2u * s)) & 3u) - 1),
                float(int((qsp[base + 3u] >> (2u * s)) & 3u) - 1));
            dw[j] = half4(clamp(fv * d, -65504.0f, 65504.0f));
        }
    } else if (gt == 34u) {
        /* TQ1_0 (54 B / 256) */
        uint bpr = K >> 8u, b = k0 >> 8u, in_b = (k0 & 255u) + h16 * 16u;
        device const uint8_t *bp = w + (ulong(gr) * bpr + b) * 54ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 52u)));
        auto tq1_at = [&](uint i) -> float {
            uint byte_v, pw;
            if (i < 160u)      { byte_v = bp[i & 31u]; pw = i >> 5u; }
            else if (i < 240u) { uint r = i - 160u; byte_v = bp[32u + (r & 15u)]; pw = r >> 4u; }
            else               { uint r = i - 240u; byte_v = bp[48u + (r & 3u)]; pw = r >> 2u; }
            uint p3 = (pw == 0u) ? 1u : ((pw == 1u) ? 3u : ((pw == 2u) ? 9u : ((pw == 3u) ? 27u : 81u)));
            return float(int((3u * ((byte_v * p3) & 255u)) >> 8u) - 1) * d;
        };
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint i0 = in_b + j * 4u;
            float4 fv = float4(tq1_at(i0), tq1_at(i0 + 1u), tq1_at(i0 + 2u), tq1_at(i0 + 3u));
            dw[j] = half4(clamp(fv, -65504.0f, 65504.0f));
        }
    } else if (gt == 39u) {
        /* GGUF MXFP4 (17 B / 32 weights, branchless E2M1) */
        uint bpr = K >> 5u, b = k0 >> 5u;
        device const uint8_t *bp = w + (ulong(gr) * bpr + b) * 17ul;
        float sc = gf_ue8m0(bp[0]);
        uint sh = h16 * 4u;
        dw[0] = half4(clamp(float4(gf_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 1u))  >> sh)) * sc, -65504.0f, 65504.0f));
        dw[1] = half4(clamp(float4(gf_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 5u))  >> sh)) * sc, -65504.0f, 65504.0f));
        dw[2] = half4(clamp(float4(gf_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 9u))  >> sh)) * sc, -65504.0f, 65504.0f));
        dw[3] = half4(clamp(float4(gf_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 13u)) >> sh)) * sc, -65504.0f, 65504.0f));
    } else if (gt == 41u) {
        /* GGUF Q1_0 (18 B / 128 weights, branchless +/- d) */
        uint bpr = K >> 7u, b = k0 >> 7u;
        device const uint8_t *bp = w + (ulong(gr) * bpr + b) * 18ul;
        half dh = as_type<half>(uint16_t(gf_rd_u16(bp, 0u)));
        half ndh = -dh;
        uint byte_off = 2u + (((k0 & 127u) + h16 * 16u) >> 3u);
        uint b0 = bp[byte_off], b1 = bp[byte_off + 1u];
        dw[0] = half4((b0 & 1u) ? dh : ndh, (b0 & 2u) ? dh : ndh, (b0 & 4u) ? dh : ndh, (b0 & 8u) ? dh : ndh);
        dw[1] = half4((b0 & 16u) ? dh : ndh, (b0 & 32u) ? dh : ndh, (b0 & 64u) ? dh : ndh, (b0 & 128u) ? dh : ndh);
        dw[2] = half4((b1 & 1u) ? dh : ndh, (b1 & 2u) ? dh : ndh, (b1 & 4u) ? dh : ndh, (b1 & 8u) ? dh : ndh);
        dw[3] = half4((b1 & 16u) ? dh : ndh, (b1 & 32u) ? dh : ndh, (b1 & 64u) ? dh : ndh, (b1 & 128u) ? dh : ndh);
    } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
    }
}

kernel void be_m3_qmm_gguf_ext_h8x8_32x64(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            gf_deq16_gguf_ext_to_tg(p.bits, w, iq_gr, gr, p.K, k0, h16, dw);
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

kernel void be_m3_qmm_fp8_h8x8_32x64(
    device const uint8_t *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]], /* wpr==22 -> MXFP8 UE8M0 g32; else Block-FP8 (bits=bn, gs=bk) */
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    bool is_mx = (p.wpr == 22u);
    bool is_e5m2 = (!is_mx) && ((p.bits & 0x80000000u) != 0u);
    uint bn_raw = p.bits & 0x7FFFFFFFu;
    uint bk = is_mx ? 32u : ((p.gs > 0u) ? p.gs : p.K);
    uint bn = is_mx ? 1u  : ((bn_raw > 0u) ? bn_raw : 1u);
    bool bk_p2 = ((bk & (bk - 1u)) == 0u);
    uint bk_sh = bk_p2 ? ctz(bk) : 0u;
    uint gpr = (p.K + bk - 1u) / bk;
    device const float *sr_f = (gr < p.N) ? (((device const float *)s) + ulong(gr / bn) * gpr) : nullptr;
    device const uint8_t *sr_m = (gr < p.N) ? (s + ulong(gr) * gpr) : nullptr;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        M3_H8X8_LOAD_X(x);
        threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
        if (gr < p.N) {
            uint c0 = k0 + h16 * 16u;
            uint g = bk_p2 ? (c0 >> bk_sh) : (c0 / bk);
            float sc = is_mx ? gf_ue8m0(sr_m[g]) : sr_f[g];
            uint4 q = *(device const uint4 *)(w + ulong(gr) * p.K + c0);
            dw[0] = half4(clamp(gf_fp8_dec4(q.x, is_e5m2) * sc, -65504.0f, 65504.0f));
            dw[1] = half4(clamp(gf_fp8_dec4(q.y, is_e5m2) * sc, -65504.0f, 65504.0f));
            dw[2] = half4(clamp(gf_fp8_dec4(q.z, is_e5m2) * sc, -65504.0f, 65504.0f));
            dw[3] = half4(clamp(gf_fp8_dec4(q.w, is_e5m2) * sc, -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_H8X8_MMA_AND_EPILOGUE
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_H8X8_EPILOGUE_ALL;
}

#undef M3_H8X8_MMA_AND_EPILOGUE
#undef M3_H8X8_STORE_TILE
#undef M3_H8X8_EPILOGUE_ALL
#undef M3_H8X8_LOAD_X

/* ============================================================================
 * 5b. Wave 10D: Metal 3 (M1-M4 / Apple7-Apple9) <= 8 KiB, 0 B Alloca Sorted Grouped MoE
 *     - Gate+Up+Act: BM=32 x BN=32 x BK=32, 4 SGs (128t), sX[32*36]+sWg[32*36]+sWu[32*36] = 6,912 B <= 8 KiB!
 *     - Down:        BM=32 x BN=64 x BK=32, 4 SGs (128t), sX[32*36]+sW[64*36] = 6,912 B <= 8 KiB!
 *     - Eliminates 512x serial M=1 MoE weight reloads on M1-M4 (421 -> 2,000+ tok/s cold prefill!).
 * ============================================================================ */
struct M3MoeH8P { uint tk; uint N; uint K; uint wpr; uint gsh; uint ak; };

#define M3_MOE_GU_MMA do { \
    for (uint ks = 0u; ks < 32u; ks += 8u) { \
        simdgroup_half8x8 ma0, ma1, mg0, mg1, mu0, mu1; \
        simdgroup_load(ma0, sX  + (sg_m * 16u + 0u) * 36u + ks, 36u); \
        simdgroup_load(ma1, sX  + (sg_m * 16u + 8u) * 36u + ks, 36u); \
        simdgroup_load(mg0, sWg + (sg_n * 16u + 0u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_load(mg1, sWg + (sg_n * 16u + 8u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_load(mu0, sWu + (sg_n * 16u + 0u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_load(mu1, sWu + (sg_n * 16u + 8u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_multiply_accumulate(g00, ma0, mg0, g00); \
        simdgroup_multiply_accumulate(g01, ma0, mg1, g01); \
        simdgroup_multiply_accumulate(g10, ma1, mg0, g10); \
        simdgroup_multiply_accumulate(g11, ma1, mg1, g11); \
        simdgroup_multiply_accumulate(u00, ma0, mu0, u00); \
        simdgroup_multiply_accumulate(u01, ma0, mu1, u01); \
        simdgroup_multiply_accumulate(u10, ma1, mu0, u10); \
        simdgroup_multiply_accumulate(u11, ma1, mu1, u11); \
    } \
} while (0)

#define M3_MOE_GU_STORE_TILE(GA, UA, RM, CN) do { \
    simdgroup_store((GA), sG + sg * 64u, 8u); \
    simdgroup_store((UA), sU + sg * 64u, 8u); \
    simdgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint e = lane; e < 64u; e += 32u) { \
        uint lr = e >> 3u, lc = e & 7u; \
        if ((RM) + lr < rc && (CN) + lc < p.N) { \
            act[ulong(row0 + (RM) + lr) * p.N + (CN) + lc] = gf_act_mul(sG[sg * 64u + e], sU[sg * 64u + e], p.ak); \
        } \
    } \
    simdgroup_barrier(mem_flags::mem_threadgroup); \
} while (0)

#define M3_MOE_GU_EPILOGUE do { \
    threadgroup float *sG = (threadgroup float *)sX; \
    threadgroup float *sU = (threadgroup float *)sWg; \
    uint rm0 = sg_m * 16u, rm1 = rm0 + 8u, cn0 = n0 + sg_n * 16u, cn1 = cn0 + 8u; \
    M3_MOE_GU_STORE_TILE(g00, u00, rm0, cn0); \
    M3_MOE_GU_STORE_TILE(g01, u01, rm0, cn1); \
    M3_MOE_GU_STORE_TILE(g10, u10, rm1, cn0); \
    M3_MOE_GU_STORE_TILE(g11, u11, rm1, cn1); \
} while (0)

#define M3_MOE_DN_MMA do { \
    for (uint ks = 0u; ks < 32u; ks += 8u) { \
        simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3; \
        simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 36u + ks, 36u); \
        simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 36u + ks, 36u); \
        simdgroup_load(mb0, sW + (sg_n * 32u + 0u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_load(mb1, sW + (sg_n * 32u + 8u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 36u + ks, 36u, ulong2(0), true); \
        simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 36u + ks, 36u, ulong2(0), true); \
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

#define M3_MOE_DN_STORE_TILE(ACC, RM, CN) do { \
    if ((RM) < rc && (CN) < p.N) { \
        if ((RM) + 8u <= rc && (CN) + 8u <= p.N) { \
            simdgroup_store((ACC), sdn + ulong(row0 + (RM)) * p.N + (CN), p.N); \
        } else { \
            simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint lr = e >> 3u, lc = e & 7u; \
                if ((RM) + lr < rc && (CN) + lc < p.N) sdn[ulong(row0 + (RM) + lr) * p.N + (CN) + lc] = sEdge[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } \
} while (0)

#define M3_MOE_DN_EPILOGUE do { \
    threadgroup float *sEdge = (threadgroup float *)sX; \
    uint rm0 = sg_m * 16u, rm1 = rm0 + 8u, cn0 = n0 + sg_n * 32u; \
    M3_MOE_DN_STORE_TILE(c00, rm0, cn0 + 0u);  M3_MOE_DN_STORE_TILE(c01, rm0, cn0 + 8u); \
    M3_MOE_DN_STORE_TILE(c02, rm0, cn0 + 16u); M3_MOE_DN_STORE_TILE(c03, rm0, cn0 + 24u); \
    M3_MOE_DN_STORE_TILE(c10, rm1, cn0 + 0u);  M3_MOE_DN_STORE_TILE(c11, rm1, cn0 + 8u); \
    M3_MOE_DN_STORE_TILE(c12, rm1, cn0 + 16u); M3_MOE_DN_STORE_TILE(c13, rm1, cn0 + 24u); \
} while (0)

#define M3_MOE_UNPACK_AFF_HALF(DW, WP, SC, BI, K0, H16) do { \
    uint g16 = ((K0) >> 4u) + (H16); \
    if (FC_DEQ_KIND == 4u) { \
        uint2 wv = ((device const uint2 *)(WP))[g16]; \
        (DW)[0] = half4(clamp(fma(float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[1] = half4(clamp(fma(float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[2] = half4(clamp(fma(float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[3] = half4(clamp(fma(float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u)), (SC), (BI)), -65504.0f, 65504.0f)); \
    } else if (FC_DEQ_KIND == 6u) { \
        uint o = g16 * 3u; uint w0 = (WP)[o], w1 = (WP)[o + 1u], w2 = (WP)[o + 2u]; \
        (DW)[0] = half4(clamp(fma(float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[1] = half4(clamp(fma(float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | ((w1 & 15u) << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[2] = half4(clamp(fma(float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | ((w2 & 3u) << 4u)) & 63u), float((w2 >> 2u) & 63u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[3] = half4(clamp(fma(float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u)), (SC), (BI)), -65504.0f, 65504.0f)); \
    } else if (FC_DEQ_KIND == 8u) { \
        uint4 wv = ((device const uint4 *)(WP))[g16]; \
        (DW)[0] = half4(clamp(fma(float4(as_type<uchar4>(wv.x)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[1] = half4(clamp(fma(float4(as_type<uchar4>(wv.y)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[2] = half4(clamp(fma(float4(as_type<uchar4>(wv.z)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[3] = half4(clamp(fma(float4(as_type<uchar4>(wv.w)), (SC), (BI)), -65504.0f, 65504.0f)); \
    } else if (FC_DEQ_KIND == 5u) { \
        uint blk32 = (K0) >> 5u, o = blk32 * 5u; \
        uint u0 = ((H16) == 0u) ? (WP)[o]      : (((WP)[o + 2u] >> 16u) | ((WP)[o + 3u] << 16u)); \
        uint u1 = ((H16) == 0u) ? (WP)[o + 1u] : (((WP)[o + 3u] >> 16u) | ((WP)[o + 4u] << 16u)); \
        uint u2 = ((H16) == 0u) ? (WP)[o + 2u] : ((WP)[o + 4u] >> 16u); \
        (DW)[0] = half4(clamp(fma(float4(float(u0 & 31u), float((u0 >> 5u) & 31u), float((u0 >> 10u) & 31u), float((u0 >> 15u) & 31u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[1] = half4(clamp(fma(float4(float((u0 >> 20u) & 31u), float((u0 >> 25u) & 31u), float(((u0 >> 30u) | (u1 << 2u)) & 31u), float((u1 >> 3u) & 31u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[2] = half4(clamp(fma(float4(float((u1 >> 8u) & 31u), float((u1 >> 13u) & 31u), float((u1 >> 18u) & 31u), float((u1 >> 23u) & 31u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[3] = half4(clamp(fma(float4(float(((u1 >> 28u) | (u2 << 4u)) & 31u), float((u2 >> 1u) & 31u), float((u2 >> 6u) & 31u), float((u2 >> 11u) & 31u)), (SC), (BI)), -65504.0f, 65504.0f)); \
    } else if (FC_DEQ_KIND == 3u) { \
        uint blk32 = (K0) >> 5u, o = blk32 * 3u; \
        uint a = ((H16) == 0u) ? (WP)[o]      : (((WP)[o + 1u] >> 16u) | ((WP)[o + 2u] << 16u)); \
        uint c = ((H16) == 0u) ? (WP)[o + 1u] : ((WP)[o + 2u] >> 16u); \
        (DW)[0] = half4(clamp(fma(float4(float(a & 7u), float((a >> 3u) & 7u), float((a >> 6u) & 7u), float((a >> 9u) & 7u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[1] = half4(clamp(fma(float4(float((a >> 12u) & 7u), float((a >> 15u) & 7u), float((a >> 18u) & 7u), float((a >> 21u) & 7u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[2] = half4(clamp(fma(float4(float((a >> 24u) & 7u), float((a >> 27u) & 7u), float(((a >> 30u) | (c << 2u)) & 7u), float((c >> 1u) & 7u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[3] = half4(clamp(fma(float4(float((c >> 4u) & 7u), float((c >> 7u) & 7u), float((c >> 10u) & 7u), float((c >> 13u) & 7u)), (SC), (BI)), -65504.0f, 65504.0f)); \
    } else { \
        uint wv = (WP)[g16]; \
        (DW)[0] = half4(clamp(fma(float4(float(wv & 3u), float((wv >> 2u) & 3u), float((wv >> 4u) & 3u), float((wv >> 6u) & 3u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[1] = half4(clamp(fma(float4(float((wv >> 8u) & 3u), float((wv >> 10u) & 3u), float((wv >> 12u) & 3u), float((wv >> 14u) & 3u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[2] = half4(clamp(fma(float4(float((wv >> 16u) & 3u), float((wv >> 18u) & 3u), float((wv >> 20u) & 3u), float((wv >> 22u) & 3u)), (SC), (BI)), -65504.0f, 65504.0f)); \
        (DW)[3] = half4(clamp(fma(float4(float((wv >> 24u) & 3u), float((wv >> 26u) & 3u), float((wv >> 28u) & 3u), float((wv >> 30u) & 3u)), (SC), (BI)), -65504.0f, 65504.0f)); \
    } \
} while (0)

kernel void be_m3_moe_gu_aff_h8x8(
    device const uint *gw [[buffer(0)]], device const uint16_t *gs [[buffer(1)]], device const uint16_t *gb [[buffer(2)]],
    device const uint *uw [[buffer(3)]], device const uint16_t *us [[buffer(4)]], device const uint16_t *ub [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device const uint *sorted_tok_ids [[buffer(7)]],
    device const uint4 *tile_table [[buffer(8)]],
    device const uint *total_tiles [[buffer(9)]],
    device float *act [[buffer(10)]],
    constant M3MoeH8P &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWg[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWu[32 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = tinfo.z;
    if (rc == 0u) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint gpr = p.K >> p.gsh;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint tok0 = (xr0 < rc) ? (sorted_tok_ids[row0 + xr0] / p.tk) : 0u;
    uint tok1 = (xr1 < rc) ? (sorted_tok_ids[row0 + xr1] / p.tk) : 0u;
    uint is_u = sg >> 1u, lr = (sg & 1u) * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    ulong erow = ulong(eid) * p.N + gr;
    device const uint *wp = ((is_u == 0u) ? gw : uw) + erow * p.wpr;
    device const uint16_t *sp = ((is_u == 0u) ? gs : us) + erow * gpr;
    device const uint16_t *bp = ((is_u == 0u) ? gb : ub) + erow * gpr;
    threadgroup half4 *dw = (threadgroup half4 *)(((is_u == 0u) ? sWg : sWu) + lr * 36u + h16 * 16u);
    simdgroup_float8x8 g00(0.0f), g01(0.0f), g10(0.0f), g11(0.0f);
    simdgroup_float8x8 u00(0.0f), u01(0.0f), u10(0.0f), u11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(x + ulong(tok0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(x + ulong(tok1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (gr < p.N) {
            uint g = (k0 + h16 * 16u) >> p.gsh;
            float sc = gf_bf16(sp[g]), bi = gf_bf16(bp[g]);
            M3_MOE_UNPACK_AFF_HALF(dw, wp, sc, bi, k0, h16);
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_GU_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_GU_EPILOGUE;
}

kernel void be_m3_moe_dn_aff_h8x8(
    device const uint *w [[buffer(0)]], device const uint16_t *s [[buffer(1)]], device const uint16_t *b [[buffer(2)]],
    device const float *act [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]],
    device const uint *total_tiles [[buffer(5)]],
    device float *sdn [[buffer(6)]],
    constant M3MoeH8P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = tinfo.z;
    if (rc == 0u) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint gpr = p.K >> p.gsh;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    ulong erow = ulong(eid) * p.N + gr;
    device const uint *wp = w + erow * p.wpr;
    device const uint16_t *sp = s + erow * gpr;
    device const uint16_t *bp = b + erow * gpr;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(act + ulong(row0 + xr0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(act + ulong(row0 + xr1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (gr < p.N) {
            uint g = (k0 + h16 * 16u) >> p.gsh;
            float sc = gf_bf16(sp[g]), bi = gf_bf16(bp[g]);
            M3_MOE_UNPACK_AFF_HALF(dw, wp, sc, bi, k0, h16);
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_DN_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_DN_EPILOGUE;
}

kernel void be_m3_moe_gu_jh2_h8x8(
    device const uint *gw [[buffer(0)]], device const uint16_t *gs [[buffer(1)]],
    device const uint *uw [[buffer(2)]], device const uint16_t *us [[buffer(3)]],
    device const float *x [[buffer(4)]], /* post-FWHT32 [M, K] */
    device const uint *sorted_tok_ids [[buffer(5)]],
    device const uint4 *tile_table [[buffer(6)]],
    device const uint *total_tiles [[buffer(7)]],
    device float *act [[buffer(8)]],
    constant M3MoeH8P &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWg[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWu[32 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = tinfo.z;
    if (rc == 0u) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint tok0 = (xr0 < rc) ? (sorted_tok_ids[row0 + xr0] / p.tk) : 0u;
    uint tok1 = (xr1 < rc) ? (sorted_tok_ids[row0 + xr1] / p.tk) : 0u;
    uint is_u = sg >> 1u, lr = (sg & 1u) * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    ulong erow = ulong(eid) * p.N + gr;
    device const uint *wp = ((is_u == 0u) ? gw : uw) + erow * p.wpr;
    float sc = (gr < p.N) ? gf_fp16(((is_u == 0u) ? gs : us)[erow]) : 0.0f;
    threadgroup half4 *dw = (threadgroup half4 *)(((is_u == 0u) ? sWg : sWu) + lr * 36u + h16 * 16u);
    simdgroup_float8x8 g00(0.0f), g01(0.0f), g10(0.0f), g11(0.0f);
    simdgroup_float8x8 u00(0.0f), u01(0.0f), u10(0.0f), u11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(x + ulong(tok0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(x + ulong(tok1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (gr < p.N) {
            uint word = wp[(k0 >> 4u) + h16];
            dw[0] = half4(clamp(float4(kGfJh2Lut[word & 3u], kGfJh2Lut[(word >> 2u) & 3u], kGfJh2Lut[(word >> 4u) & 3u], kGfJh2Lut[(word >> 6u) & 3u]) * sc, -65504.0f, 65504.0f));
            dw[1] = half4(clamp(float4(kGfJh2Lut[(word >> 8u) & 3u], kGfJh2Lut[(word >> 10u) & 3u], kGfJh2Lut[(word >> 12u) & 3u], kGfJh2Lut[(word >> 14u) & 3u]) * sc, -65504.0f, 65504.0f));
            dw[2] = half4(clamp(float4(kGfJh2Lut[(word >> 16u) & 3u], kGfJh2Lut[(word >> 18u) & 3u], kGfJh2Lut[(word >> 20u) & 3u], kGfJh2Lut[(word >> 22u) & 3u]) * sc, -65504.0f, 65504.0f));
            dw[3] = half4(clamp(float4(kGfJh2Lut[(word >> 24u) & 3u], kGfJh2Lut[(word >> 26u) & 3u], kGfJh2Lut[(word >> 28u) & 3u], kGfJh2Lut[(word >> 30u) & 3u]) * sc, -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_GU_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_GU_EPILOGUE;
}

kernel void be_m3_moe_dn_jh2_h8x8(
    device const uint *w [[buffer(0)]], device const uint16_t *s [[buffer(1)]],
    device const float *act [[buffer(2)]], /* post-FWHT32 [tot_slots, K] */
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device float *sdn [[buffer(5)]],
    constant M3MoeH8P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = tinfo.z;
    if (rc == 0u) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    ulong erow = ulong(eid) * p.N + gr;
    device const uint *wp = w + erow * p.wpr;
    float sc = (gr < p.N) ? gf_fp16(s[erow]) : 0.0f;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(act + ulong(row0 + xr0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(act + ulong(row0 + xr1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (gr < p.N) {
            uint word = wp[(k0 >> 4u) + h16];
            dw[0] = half4(clamp(float4(kGfJh2Lut[word & 3u], kGfJh2Lut[(word >> 2u) & 3u], kGfJh2Lut[(word >> 4u) & 3u], kGfJh2Lut[(word >> 6u) & 3u]) * sc, -65504.0f, 65504.0f));
            dw[1] = half4(clamp(float4(kGfJh2Lut[(word >> 8u) & 3u], kGfJh2Lut[(word >> 10u) & 3u], kGfJh2Lut[(word >> 12u) & 3u], kGfJh2Lut[(word >> 14u) & 3u]) * sc, -65504.0f, 65504.0f));
            dw[2] = half4(clamp(float4(kGfJh2Lut[(word >> 16u) & 3u], kGfJh2Lut[(word >> 18u) & 3u], kGfJh2Lut[(word >> 20u) & 3u], kGfJh2Lut[(word >> 22u) & 3u]) * sc, -65504.0f, 65504.0f));
            dw[3] = half4(clamp(float4(kGfJh2Lut[(word >> 24u) & 3u], kGfJh2Lut[(word >> 26u) & 3u], kGfJh2Lut[(word >> 28u) & 3u], kGfJh2Lut[(word >> 30u) & 3u]) * sc, -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_DN_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_DN_EPILOGUE;
}

/* Wave 10D-2: Metal 3 (M1-M4) <= 8 KiB, 0 B Alloca 3-bit JANGH3 Down MoE (BM=32 x BN=64 x BK=32) */
kernel void be_m3_moe_dn_jh3_h8x8(
    device const uint *w [[buffer(0)]], device const uint16_t *s [[buffer(1)]],
    device const float *act [[buffer(2)]], /* post-FWHT32 [tot_slots, K] */
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device float *sdn [[buffer(5)]],
    constant M3MoeH8P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = tinfo.z;
    if (rc == 0u) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    ulong erow = ulong(eid) * p.N + gr;
    device const uint *wp = w + erow * p.wpr;
    float sc = (gr < p.N) ? gf_fp16(s[erow]) : 0.0f;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(act + ulong(row0 + xr0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(act + ulong(row0 + xr1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (gr < p.N) {
            uint o = (k0 >> 5u) * 3u;
            uint w0 = wp[o], w1 = wp[o + 1u], w2 = wp[o + 2u];
            uint a = (h16 == 0u) ? w0 : ((w1 >> 16u) | (w2 << 16u));
            uint c = (h16 == 0u) ? w1 : (w2 >> 16u);
            dw[0] = half4(clamp(float4(kGfJh3Lut[a & 7u], kGfJh3Lut[(a >> 3u) & 7u], kGfJh3Lut[(a >> 6u) & 7u], kGfJh3Lut[(a >> 9u) & 7u]) * sc, -65504.0f, 65504.0f));
            dw[1] = half4(clamp(float4(kGfJh3Lut[(a >> 12u) & 7u], kGfJh3Lut[(a >> 15u) & 7u], kGfJh3Lut[(a >> 18u) & 7u], kGfJh3Lut[(a >> 21u) & 7u]) * sc, -65504.0f, 65504.0f));
            dw[2] = half4(clamp(float4(kGfJh3Lut[(a >> 24u) & 7u], kGfJh3Lut[(a >> 27u) & 7u], kGfJh3Lut[((a >> 30u) | (c << 2u)) & 7u], kGfJh3Lut[(c >> 1u) & 7u]) * sc, -65504.0f, 65504.0f));
            dw[3] = half4(clamp(float4(kGfJh3Lut[(c >> 4u) & 7u], kGfJh3Lut[(c >> 7u) & 7u], kGfJh3Lut[(c >> 10u) & 7u], kGfJh3Lut[(c >> 13u) & 7u]) * sc, -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_DN_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_DN_EPILOGUE;
}

kernel void be_m3_moe_gu_bf16_h8x8(
    device const uint16_t *gw [[buffer(0)]], device const uint16_t *uw [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const uint *sorted_tok_ids [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]],
    device const uint *total_tiles [[buffer(5)]],
    device float *act [[buffer(6)]],
    constant M3MoeH8P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWg[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWu[32 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = tinfo.z;
    if (rc == 0u) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint tok0 = (xr0 < rc) ? (sorted_tok_ids[row0 + xr0] / p.tk) : 0u;
    uint tok1 = (xr1 < rc) ? (sorted_tok_ids[row0 + xr1] / p.tk) : 0u;
    uint is_u = sg >> 1u, lr = (sg & 1u) * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    ulong erow = ulong(eid) * p.N + gr;
    device const uint16_t *wp = ((is_u == 0u) ? gw : uw) + erow * p.K;
    threadgroup half4 *dw = (threadgroup half4 *)(((is_u == 0u) ? sWg : sWu) + lr * 36u + h16 * 16u);
    simdgroup_float8x8 g00(0.0f), g01(0.0f), g10(0.0f), g11(0.0f);
    simdgroup_float8x8 u00(0.0f), u01(0.0f), u10(0.0f), u11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(x + ulong(tok0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(x + ulong(tok1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (gr < p.N) {
            device const uint4 *w4 = (device const uint4 *)(wp + k0 + h16 * 16u);
            uint4 r0 = w4[0], r1 = w4[1];
            dw[0] = half4(clamp(float4(gf_bf16(uint16_t(r0.x)), gf_bf16(uint16_t(r0.x >> 16u)), gf_bf16(uint16_t(r0.y)), gf_bf16(uint16_t(r0.y >> 16u))), -65504.0f, 65504.0f));
            dw[1] = half4(clamp(float4(gf_bf16(uint16_t(r0.z)), gf_bf16(uint16_t(r0.z >> 16u)), gf_bf16(uint16_t(r0.w)), gf_bf16(uint16_t(r0.w >> 16u))), -65504.0f, 65504.0f));
            dw[2] = half4(clamp(float4(gf_bf16(uint16_t(r1.x)), gf_bf16(uint16_t(r1.x >> 16u)), gf_bf16(uint16_t(r1.y)), gf_bf16(uint16_t(r1.y >> 16u))), -65504.0f, 65504.0f));
            dw[3] = half4(clamp(float4(gf_bf16(uint16_t(r1.z)), gf_bf16(uint16_t(r1.z >> 16u)), gf_bf16(uint16_t(r1.w)), gf_bf16(uint16_t(r1.w >> 16u))), -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_GU_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_GU_EPILOGUE;
}

kernel void be_m3_moe_dn_bf16_h8x8(
    device const uint16_t *w [[buffer(0)]],
    device const float *act [[buffer(1)]],
    device const uint4 *tile_table [[buffer(2)]],
    device const uint *total_tiles [[buffer(3)]],
    device float *sdn [[buffer(4)]],
    constant M3MoeH8P &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = tinfo.z;
    if (rc == 0u) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    ulong erow = ulong(eid) * p.N + gr;
    device const uint16_t *wp = w + erow * p.K;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(act + ulong(row0 + xr0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(act + ulong(row0 + xr1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (gr < p.N) {
            device const uint4 *w4 = (device const uint4 *)(wp + k0 + h16 * 16u);
            uint4 r0 = w4[0], r1 = w4[1];
            dw[0] = half4(clamp(float4(gf_bf16(uint16_t(r0.x)), gf_bf16(uint16_t(r0.x >> 16u)), gf_bf16(uint16_t(r0.y)), gf_bf16(uint16_t(r0.y >> 16u))), -65504.0f, 65504.0f));
            dw[1] = half4(clamp(float4(gf_bf16(uint16_t(r0.z)), gf_bf16(uint16_t(r0.z >> 16u)), gf_bf16(uint16_t(r0.w)), gf_bf16(uint16_t(r0.w >> 16u))), -65504.0f, 65504.0f));
            dw[2] = half4(clamp(float4(gf_bf16(uint16_t(r1.x)), gf_bf16(uint16_t(r1.x >> 16u)), gf_bf16(uint16_t(r1.y)), gf_bf16(uint16_t(r1.y >> 16u))), -65504.0f, 65504.0f));
            dw[3] = half4(clamp(float4(gf_bf16(uint16_t(r1.z)), gf_bf16(uint16_t(r1.z >> 16u)), gf_bf16(uint16_t(r1.w)), gf_bf16(uint16_t(r1.w >> 16u))), -65504.0f, 65504.0f));
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_DN_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_DN_EPILOGUE;
}

/* Wave 11E: Metal 3 (M1-M4) MXFP4/NVFP4 Sorted Grouped Half8x8 MoE (6.9 KiB TG SRAM, 0 B alloca -> 2.5-3x Gemma-4/GPT-OSS M3 PF!)
 * Uses p.wpr != 0 -> NVFP4 (gs=16, F8_E4M3 + per-expert global_mult); p.wpr == 0 -> MXFP4 (gs=32, UE8M0). */
kernel void be_m3_moe_gu_fp4_h8x8(
    device const uint *gw [[buffer(0)]], device const uint8_t *gs [[buffer(1)]], device const float *g_gm [[buffer(2)]],
    device const uint *uw [[buffer(3)]], device const uint8_t *us [[buffer(4)]], device const float *u_gm [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device const uint *sorted_tok_ids [[buffer(7)]],
    device const uint4 *tile_table [[buffer(8)]],
    device const uint *total_tiles [[buffer(9)]],
    device float *act [[buffer(10)]],
    constant M3MoeH8P &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWg[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWu[32 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = tinfo.z;
    if (rc == 0u) return;
    bool is_nv = (p.wpr != 0u);
    uint wpr = p.K >> 3u, spr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint tok0 = (xr0 < rc) ? (sorted_tok_ids[row0 + xr0] / p.tk) : 0u;
    uint tok1 = (xr1 < rc) ? (sorted_tok_ids[row0 + xr1] / p.tk) : 0u;
    uint is_u = sg >> 1u, lr = (sg & 1u) * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    ulong erow = ulong(eid) * p.N + gr;
    device const uint *wp = ((is_u == 0u) ? gw : uw) + erow * wpr;
    device const uint8_t *sp = ((is_u == 0u) ? gs : us) + erow * spr;
    float egm = is_nv ? ((is_u == 0u) ? g_gm[eid] : u_gm[eid]) : 1.0f;
    threadgroup half4 *dw = (threadgroup half4 *)(((is_u == 0u) ? sWg : sWu) + lr * 36u + h16 * 16u);
    simdgroup_float8x8 g00(0.0f), g01(0.0f), g10(0.0f), g11(0.0f);
    simdgroup_float8x8 u00(0.0f), u01(0.0f), u10(0.0f), u11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(x + ulong(tok0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(x + ulong(tok1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (gr < p.N) {
            uint g16 = (k0 >> 4u) + h16;
            uint2 w2 = ((device const uint2 *)wp)[g16];
            uint8_t sb = sp[is_nv ? g16 : (k0 >> 5u)];
            float sc = (is_nv ? gf_fp8_e4m3(sb) : gf_ue8m0(sb)) * egm;
            half hsc = half(clamp(sc, -10917.0f, 10917.0f));
            dw[0] = gf_e2m1x4_to_half4(w2.x) * hsc;
            dw[1] = gf_e2m1x4_to_half4(w2.x >> 16u) * hsc;
            dw[2] = gf_e2m1x4_to_half4(w2.y) * hsc;
            dw[3] = gf_e2m1x4_to_half4(w2.y >> 16u) * hsc;
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_GU_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_GU_EPILOGUE;
}

kernel void be_m3_moe_dn_fp4_h8x8(
    device const uint *w [[buffer(0)]], device const uint8_t *s [[buffer(1)]], device const float *d_gm [[buffer(2)]],
    device const float *act [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]],
    device const uint *total_tiles [[buffer(5)]],
    device float *sdn [[buffer(6)]],
    constant M3MoeH8P &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = tinfo.z;
    if (rc == 0u) return;
    bool is_nv = (p.wpr != 0u);
    uint wpr = p.K >> 3u, spr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    ulong erow = ulong(eid) * p.N + gr;
    device const uint *wp = w + erow * wpr;
    device const uint8_t *sp = s + erow * spr;
    float egm = is_nv ? d_gm[eid] : 1.0f;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(act + ulong(row0 + xr0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(act + ulong(row0 + xr1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (gr < p.N) {
            uint g16 = (k0 >> 4u) + h16;
            uint2 w2 = ((device const uint2 *)wp)[g16];
            uint8_t sb = sp[is_nv ? g16 : (k0 >> 5u)];
            float sc = (is_nv ? gf_fp8_e4m3(sb) : gf_ue8m0(sb)) * egm;
            half hsc = half(clamp(sc, -10917.0f, 10917.0f));
            dw[0] = gf_e2m1x4_to_half4(w2.x) * hsc;
            dw[1] = gf_e2m1x4_to_half4(w2.x >> 16u) * hsc;
            dw[2] = gf_e2m1x4_to_half4(w2.y) * hsc;
            dw[3] = gf_e2m1x4_to_half4(w2.y >> 16u) * hsc;
        } else {
            dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_DN_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_DN_EPILOGUE;
}

/* ============================================================================
 * 5c. Grouped-3D GGUF MoE Prefill (ALL 21 GGUF Codecs, Metal 3.2 simdgroup_half8x8)
 *     - Gate+Up+Act: BM=32 x BN=32 x BK=32, 4 SGs (128t), 6,912 B <= 8 KiB, 0 BC, 0 B alloca!
 *     - Down:        BM=32 x BN=64 x BK=32, 4 SGs (128t), 6,912 B <= 8 KiB, 0 BC, 0 B alloca!
 *     - Function-constant specialized via FC_DEQ_KIND (canonical ggml_type) with runtime p.gt fallback.
 * ============================================================================ */
struct GfMoeGrpP {
    uint tk;
    uint N;
    uint K;
    uint gt;
    uint bsz_row;
    uint ak;
};

inline float gf_tq1_elem(device const uint8_t *bp, uint i, float d) {
    uint byte_v, pw;
    if (i < 160u)      { byte_v = bp[i & 31u]; pw = i >> 5u; }
    else if (i < 240u) { uint r = i - 160u; byte_v = bp[32u + (r & 15u)]; pw = r >> 4u; }
    else               { uint r = i - 240u; byte_v = bp[48u + (r & 3u)]; pw = r >> 2u; }
    uint p3 = (pw == 0u) ? 1u : ((pw == 1u) ? 3u : ((pw == 2u) ? 9u : ((pw == 3u) ? 27u : 81u)));
    return float(int((3u * ((byte_v * p3) & 255u)) >> 8u) - 1) * d;
}

__attribute__((always_inline)) inline void gf_deq16_gguf_row_to_tg(
    uint gt,
    device const uint8_t *row_ptr,
    device const GfIqGrids *iq_gr,
    uint k0,
    uint h16,
    threadgroup half4 *dw)
{
    if (gt == 12u) {
        /* Q4_K (144 B / 256 weights, 16B-aligned uint4 loads) */
        uint b = k0 >> 8u, sub32 = (k0 & 255u) >> 5u;
        uint grp = sub32 >> 1u, hi32 = sub32 & 1u;
        device const uint8_t *bp = row_ptr + ulong(b) * 144ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
        uint sc6, mn6; gf_q4k_sc(bp + 4u, sub32, sc6, mn6);
        float sc = d * float(sc6), mn = -dm * float(mn6);
        uint4 q16 = *(device const uint4 *)(bp + 16u + grp * 32u + h16 * 16u);
        #define GF_M3_Q4K_DW(W, IDX) do { \
            float4 qv = (hi32 == 0u) \
                ? float4(float((W) & 15u), float(((W) >> 8u) & 15u), float(((W) >> 16u) & 15u), float(((W) >> 24u) & 15u)) \
                : float4(float(((W) >> 4u) & 15u), float(((W) >> 12u) & 15u), float(((W) >> 20u) & 15u), float(((W) >> 28u) & 15u)); \
            dw[(IDX)] = half4(clamp(fma(qv, sc, mn), -65504.0f, 65504.0f)); \
        } while (0)
        GF_M3_Q4K_DW(q16.x, 0u); GF_M3_Q4K_DW(q16.y, 1u);
        GF_M3_Q4K_DW(q16.z, 2u); GF_M3_Q4K_DW(q16.w, 3u);
        #undef GF_M3_Q4K_DW
    } else if (gt == 13u) {
        /* Q5_K (176 B / 256 weights, 16B-aligned uint4 loads) */
        uint b = k0 >> 8u, in_b = k0 & 255u;
        uint grp = in_b >> 6u, hi = (in_b >> 5u) & 1u;
        device const uint8_t *bp = row_ptr + ulong(b) * 176ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
        uint sc_u, mn_u; gf_q4k_sc(bp + 4u, grp * 2u + hi, sc_u, mn_u);
        float ds = d * float(sc_u), dmn = -dm * float(mn_u);
        uint hb_sh = grp * 2u + hi;
        uint nib_sh = hi * 4u;
        uint4 qh16 = *(device const uint4 *)(bp + 16u + h16 * 16u);
        uint4 qs16 = *(device const uint4 *)(bp + 48u + grp * 32u + h16 * 16u);
        #define GF_M3_Q5K_DW(QSW, QHW, IDX) do { \
            float4 qv = float4( \
                float((((QSW) >> (0u  + nib_sh)) & 15u) | ((((QHW) >> (0u  + hb_sh)) & 1u) << 4u)), \
                float((((QSW) >> (8u  + nib_sh)) & 15u) | ((((QHW) >> (8u  + hb_sh)) & 1u) << 4u)), \
                float((((QSW) >> (16u + nib_sh)) & 15u) | ((((QHW) >> (16u + hb_sh)) & 1u) << 4u)), \
                float((((QSW) >> (24u + nib_sh)) & 15u) | ((((QHW) >> (24u + hb_sh)) & 1u) << 4u))); \
            dw[(IDX)] = half4(clamp(fma(qv, ds, dmn), -65504.0f, 65504.0f)); \
        } while (0)
        GF_M3_Q5K_DW(qs16.x, qh16.x, 0u); GF_M3_Q5K_DW(qs16.y, qh16.y, 1u);
        GF_M3_Q5K_DW(qs16.z, qh16.z, 2u); GF_M3_Q5K_DW(qs16.w, qh16.w, 3u);
        #undef GF_M3_Q5K_DW
    } else if (gt == 14u) {
        /* Q6_K (210 B / 256 weights) */
        uint b = k0 >> 8u, r256 = k0 & 255u;
        uint hh = r256 >> 7u, sub = (r256 & 127u) >> 5u;
        device const uint8_t *bp = row_ptr + ulong(b) * 210ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 208u)));
        float sc = d * float(((device const int8_t *)(bp + 192u))[hh * 8u + sub * 2u + h16]);
        uint ql_off = hh * 64u + ((sub & 1u) * 32u) + h16 * 16u;
        uint qh_off = 128u + hh * 32u + h16 * 16u;
        uint ql_sh = (sub >= 2u) ? 4u : 0u;
        uint qh_sh = sub * 2u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint l4 = j * 4u;
            uint ql4 = gf_rd_u32(bp, ql_off + l4);
            uint qh4 = gf_rd_u32(bp, qh_off + l4);
            float4 fv = float4(
                float(int((((ql4 >>  0u) >> ql_sh) & 15u) | ((((qh4 >>  0u) >> qh_sh) & 3u) << 4u)) - 32),
                float(int((((ql4 >>  8u) >> ql_sh) & 15u) | ((((qh4 >>  8u) >> qh_sh) & 3u) << 4u)) - 32),
                float(int((((ql4 >> 16u) >> ql_sh) & 15u) | ((((qh4 >> 16u) >> qh_sh) & 3u) << 4u)) - 32),
                float(int((((ql4 >> 24u) >> ql_sh) & 15u) | ((((qh4 >> 24u) >> qh_sh) & 3u) << 4u)) - 32));
            dw[j] = half4(clamp(fv * sc, -65504.0f, 65504.0f));
        }
    } else if (gt == 2u || gt == 20u) {
        /* Q4_0 (2) & IQ4_NL (20), 18 B / 32 weights */
        bool is_nl = (gt == 20u);
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 18ul;
        float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_rd_u32(bp, 2u + j * 4u);
            uint q0 = (h16 == 0u) ? (q4 & 15u) : ((q4 >> 4u) & 15u);
            uint q1 = (h16 == 0u) ? ((q4 >> 8u) & 15u) : ((q4 >> 12u) & 15u);
            uint q2 = (h16 == 0u) ? ((q4 >> 16u) & 15u) : ((q4 >> 20u) & 15u);
            uint q3 = (h16 == 0u) ? ((q4 >> 24u) & 15u) : ((q4 >> 28u) & 15u);
            float4 fv = is_nl
                ? float4(float(kGfIq4Nl[q0]), float(kGfIq4Nl[q1]), float(kGfIq4Nl[q2]), float(kGfIq4Nl[q3]))
                : float4(float(int(q0) - 8), float(int(q1) - 8), float(int(q2) - 8), float(int(q3) - 8));
            dw[j] = half4(clamp(fv * sc, -65504.0f, 65504.0f));
        }
    } else if (gt == 8u) {
        /* Q8_0 (34 B / 32 weights) */
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 34ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        device const int8_t *qs = (device const int8_t *)(bp + 2u + h16 * 16u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint base = j * 4u;
            dw[j] = half4(clamp(float4(qs[base], qs[base + 1u], qs[base + 2u], qs[base + 3u]) * d, -65504.0f, 65504.0f));
        }
    } else if (gt == 10u) {
        /* Q2_K (84 B / 256 weights) */
        uint b = k0 >> 8u, in_b = k0 & 255u;
        uint g = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = row_ptr + ulong(b) * 84ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 80u)));
        float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 82u)));
        uint8_t scb = bp[g * 8u + s * 2u + h16];
        float ds = d * float(scb & 15u), dmn = -dm * float(scb >> 4u);
        uint qoff = 16u + g * 32u + h16 * 16u;
        uint sh = 2u * s;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_rd_u32(bp, qoff + j * 4u);
            float4 qv = float4(
                float((q4 >> (0u  + sh)) & 3u), float((q4 >> (8u  + sh)) & 3u),
                float((q4 >> (16u + sh)) & 3u), float((q4 >> (24u + sh)) & 3u));
            dw[j] = half4(clamp(fma(qv, ds, dmn), -65504.0f, 65504.0f));
        }
    } else if (gt == 11u) {
        /* Q3_K (110 B / 256 weights) */
        uint b = k0 >> 8u, in_b = k0 & 255u;
        uint g = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = row_ptr + ulong(b) * 110ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 108u)));
        device const uint8_t *sc12 = bp + 96u;
        uint is = g * 8u + s * 2u + h16;
        uint low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
        uint hi2 = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
        float ds = d * float(int(low4 | (hi2 << 4u)) - 32);
        uint off16 = h16 * 16u;
        uint hb_sh = 4u * g + s;
        uint q_sh = 2u * s;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint l4 = j * 4u;
            uint qhw = gf_rd_u32(bp, off16 + l4);
            uint qsw = gf_rd_u32(bp, 32u + g * 32u + off16 + l4);
            float4 qv = float4(
                float(int(((qsw >> (0u  + q_sh)) & 3u) | ((((qhw >> (0u  + hb_sh)) & 1u) << 2u))) - 4),
                float(int(((qsw >> (8u  + q_sh)) & 3u) | ((((qhw >> (8u  + hb_sh)) & 1u) << 2u))) - 4),
                float(int(((qsw >> (16u + q_sh)) & 3u) | ((((qhw >> (16u + hb_sh)) & 1u) << 2u))) - 4),
                float(int(((qsw >> (24u + q_sh)) & 3u) | ((((qhw >> (24u + hb_sh)) & 1u) << 2u))) - 4));
            dw[j] = half4(clamp(qv * ds, -65504.0f, 65504.0f));
        }
    } else if (gt == 23u) {
        /* IQ4_XS (136 B / 256 weights) */
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        device const uint8_t *bp = row_ptr + ulong(b) * 136ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint h = gf_rd_u16(bp, 2u);
        uint sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((h >> (2u * g)) & 3u) << 4u);
        float ds = d * float(int(sc) - 32);
        uint qoff = 8u + 16u * g;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_rd_u32(bp, qoff + j * 4u);
            float4 fv = (h16 == 0u)
                ? float4(float(kGfIq4Nl[q4 & 15u]), float(kGfIq4Nl[(q4 >> 8u) & 15u]),
                         float(kGfIq4Nl[(q4 >> 16u) & 15u]), float(kGfIq4Nl[(q4 >> 24u) & 15u]))
                : float4(float(kGfIq4Nl[(q4 >> 4u) & 15u]), float(kGfIq4Nl[(q4 >> 12u) & 15u]),
                         float(kGfIq4Nl[(q4 >> 20u) & 15u]), float(kGfIq4Nl[(q4 >> 28u) & 15u]));
            dw[j] = half4(clamp(fv * ds, -65504.0f, 65504.0f));
        }
    } else if (gt == 21u || gt == 18u) {
        /* IQ3_S (110 B / 256) & IQ3_XXS (98 B / 256) */
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        bool is_3s = (gt == 21u);
        device const uint8_t *bp = row_ptr + ulong(b) * (is_3s ? 110ul : 98ul);
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint aux = is_3s ? 0u : gf_rd_u32(bp, 66u + 4u * g);
        float db = is_3s
            ? (d * float(1u + 2u * ((bp[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u)))
            : (d * (0.5f * (0.5f + float(aux >> 28u))));
        uint qh = is_3s ? bp[66u + g] : 0u;
        #pragma clang loop unroll(full)
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint l = h16 * 2u + p2;
            uint g0, g1, sgn;
            if (is_3s) {
                uint i0 = uint(bp[2u + 8u * g + 2u * l])      | (((qh >> (2u * l)) & 1u) << 8u);
                uint i1 = uint(bp[2u + 8u * g + 2u * l + 1u]) | (((qh >> (2u * l + 1u)) & 1u) << 8u);
                g0 = iq_gr->iq3s[i0]; g1 = iq_gr->iq3s[i1];
                sgn = bp[74u + 4u * g + l];
            } else {
                g0 = iq_gr->iq3xxs[bp[2u + 8u * g + 2u * l]];
                g1 = iq_gr->iq3xxs[bp[2u + 8u * g + 2u * l + 1u]];
                sgn = gf_ksigns((aux >> (7u * l)) & 127u);
            }
            float4 v0 = float4(as_type<uchar4>(g0)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
            float4 v1 = float4(as_type<uchar4>(g1)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
            dw[p2 * 2u + 0u] = half4(clamp(v0 * db, -65504.0f, 65504.0f));
            dw[p2 * 2u + 1u] = half4(clamp(v1 * db, -65504.0f, 65504.0f));
        }
    } else if (gt == 3u) {
        /* Q4_1 (20 B / 32 weights) */
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 20ul;
        float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        float mn = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_rd_u32(bp, 4u + j * 4u);
            float4 fv = (h16 == 0u)
                ? float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u))
                : float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
            dw[j] = half4(clamp(fma(fv, float4(sc), float4(mn)), -65504.0f, 65504.0f));
        }
    } else if (gt == 6u || gt == 7u) {
        /* Q5_0 (22 B / 32) & Q5_1 (24 B / 32) */
        bool is_51 = (gt == 7u);
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * (is_51 ? 24ul : 22ul);
        float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        float mn = is_51 ? gf_fp16(uint16_t(gf_rd_u16(bp, 2u))) : (-16.0f * sc);
        uint qh = gf_rd_u32(bp, is_51 ? 4u : 2u) >> (h16 * 16u);
        uint qoff = is_51 ? 8u : 6u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_rd_u32(bp, qoff + j * 4u);
            uint hb = (qh >> (j * 4u));
            uint b0 = (h16 == 0u) ? (q4 & 15u) : ((q4 >> 4u) & 15u);
            uint b1 = (h16 == 0u) ? ((q4 >> 8u) & 15u) : ((q4 >> 12u) & 15u);
            uint b2 = (h16 == 0u) ? ((q4 >> 16u) & 15u) : ((q4 >> 20u) & 15u);
            uint b3 = (h16 == 0u) ? ((q4 >> 24u) & 15u) : ((q4 >> 28u) & 15u);
            float4 fv = float4(float(b0 | (((hb >> 0u) & 1u) << 4u)),
                               float(b1 | (((hb >> 1u) & 1u) << 4u)),
                               float(b2 | (((hb >> 2u) & 1u) << 4u)),
                               float(b3 | (((hb >> 3u) & 1u) << 4u)));
            dw[j] = half4(clamp(fma(fv, float4(sc), float4(mn)), -65504.0f, 65504.0f));
        }
    } else if (gt == 16u || gt == 17u || gt == 22u) {
        /* IQ2_XXS (66 B), IQ2_XS (74 B), IQ2_S (82 B) / 256 */
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        uint bsz = (gt == 16u) ? 66u : ((gt == 17u) ? 74u : 82u);
        device const uint8_t *bp = row_ptr + ulong(b) * ulong(bsz);
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint aux = (gt == 16u) ? gf_rd_u32(bp, 6u + 8u * g) : 0u;
        uint ls = (gt == 16u) ? (aux >> 28u)
                              : (((gt == 17u) ? bp[66u + g] : bp[74u + g]) >> (4u * h16)) & 15u;
        float db = d * (0.25f * (0.5f + float(ls)));
        #pragma clang loop unroll(full)
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint l = h16 * 2u + p2;
            ulong g64 = 0UL; uint sgn = 0u;
            if (gt == 16u) {
                g64 = iq_gr->iq2xxs[bp[2u + 8u * g + l]];
                sgn = gf_ksigns((aux >> (7u * l)) & 127u);
            } else if (gt == 17u) {
                uint q = gf_rd_u16(bp, 2u + 8u * g + 2u * l);
                g64 = iq_gr->iq2xs[q & 511u];
                sgn = gf_ksigns(q >> 9u);
            } else {
                uint idx = uint(bp[2u + 4u * g + l]) | (((uint(bp[66u + g]) >> (2u * l)) & 3u) << 8u);
                g64 = iq_gr->iq2s[idx];
                sgn = bp[34u + 4u * g + l];
            }
            float4 v0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
            float4 v1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
            dw[p2 * 2u + 0u] = half4(clamp(v0 * db, -65504.0f, 65504.0f));
            dw[p2 * 2u + 1u] = half4(clamp(v1 * db, -65504.0f, 65504.0f));
        }
    } else if (gt == 19u || gt == 29u) {
        /* IQ1_S (50 B) & IQ1_M (56 B) / 256 */
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        bool is_1m = (gt == 29u);
        device const uint8_t *bp = row_ptr + ulong(b) * (is_1m ? 56ul : 50ul);
        float d = 0.0f, db = 0.0f; uint qh16 = 0u;
        if (is_1m) {
            ushort4 sv = *(device const packed_ushort4 *)(bp + 48u);
            d = gf_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) |
                                 ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u)));
            uint sc_w = g >> 1u;
            uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w)));
            uint sc = (sw >> (6u * (g & 1u) + 3u * h16)) & 7u;
            db = d * float(2u * sc + 1u);
            qh16 = bp[32u + 2u * g + h16];
        } else {
            d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            qh16 = gf_rd_u16(bp, 34u + 2u * g);
            db = d * float(2u * ((qh16 >> 12u) & 7u) + 1u);
        }
        #pragma clang loop unroll(full)
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint l = h16 * 2u + p2;
            uint idx; float delta;
            if (is_1m) {
                uint sh4 = 4u * p2;
                idx = uint(bp[4u * g + l]) | (((qh16 >> sh4) & 7u) << 8u);
                delta = (qh16 & (8u << sh4)) ? -0.125f : 0.125f;
            } else {
                idx = uint(bp[2u + 4u * g + l]) | (((qh16 >> (3u * l)) & 7u) << 8u);
                delta = (qh16 & 0x8000u) ? -0.125f : 0.125f;
            }
            ulong g64 = iq_gr->iq1s[idx];
            float4 v0 = (float4(as_type<char4>(uint(g64))) + delta) * db;
            float4 v1 = (float4(as_type<char4>(uint(g64 >> 32u))) + delta) * db;
            dw[p2 * 2u + 0u] = half4(clamp(v0, -65504.0f, 65504.0f));
            dw[p2 * 2u + 1u] = half4(clamp(v1, -65504.0f, 65504.0f));
        }
    } else if (gt == 35u) {
        /* TQ2_0 (66 B / 256) */
        uint b = k0 >> 8u, in_b = k0 & 255u;
        uint hh = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = row_ptr + ulong(b) * 66ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 64u)));
        device const uint8_t *qsp = bp + hh * 32u + h16 * 16u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint base = j * 4u;
            float4 fv = float4(
                float(int((qsp[base + 0u] >> (2u * s)) & 3u) - 1),
                float(int((qsp[base + 1u] >> (2u * s)) & 3u) - 1),
                float(int((qsp[base + 2u] >> (2u * s)) & 3u) - 1),
                float(int((qsp[base + 3u] >> (2u * s)) & 3u) - 1));
            dw[j] = half4(clamp(fv * d, -65504.0f, 65504.0f));
        }
    } else if (gt == 34u) {
        /* TQ1_0 (54 B / 256) */
        uint b = k0 >> 8u, in_b = (k0 & 255u) + h16 * 16u;
        device const uint8_t *bp = row_ptr + ulong(b) * 54ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 52u)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint i0 = in_b + j * 4u;
            dw[j] = half4(clamp(float4(gf_tq1_elem(bp, i0, d), gf_tq1_elem(bp, i0 + 1u, d),
                                       gf_tq1_elem(bp, i0 + 2u, d), gf_tq1_elem(bp, i0 + 3u, d)), -65504.0f, 65504.0f));
        }
    } else if (gt == 39u) {
        /* GGUF MXFP4 (17 B / 32 weights, branchless E2M1) */
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 17ul;
        float sc = gf_ue8m0(bp[0]);
        uint sh = h16 * 4u;
        dw[0] = half4(clamp(float4(gf_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 1u))  >> sh)) * sc, -65504.0f, 65504.0f));
        dw[1] = half4(clamp(float4(gf_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 5u))  >> sh)) * sc, -65504.0f, 65504.0f));
        dw[2] = half4(clamp(float4(gf_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 9u))  >> sh)) * sc, -65504.0f, 65504.0f));
        dw[3] = half4(clamp(float4(gf_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 13u)) >> sh)) * sc, -65504.0f, 65504.0f));
    } else if (gt == 41u) {
        /* GGUF Q1_0 (18 B / 128 weights) */
        device const uint8_t *bp = row_ptr + ulong(k0 >> 7u) * 18ul;
        half dh = as_type<half>(uint16_t(gf_rd_u16(bp, 0u)));
        half ndh = -dh;
        uint byte_off = 2u + (((k0 & 127u) + h16 * 16u) >> 3u);
        uint b0 = bp[byte_off], b1 = bp[byte_off + 1u];
        dw[0] = half4((b0 & 1u) ? dh : ndh, (b0 & 2u) ? dh : ndh, (b0 & 4u) ? dh : ndh, (b0 & 8u) ? dh : ndh);
        dw[1] = half4((b0 & 16u) ? dh : ndh, (b0 & 32u) ? dh : ndh, (b0 & 64u) ? dh : ndh, (b0 & 128u) ? dh : ndh);
        dw[2] = half4((b1 & 1u) ? dh : ndh, (b1 & 2u) ? dh : ndh, (b1 & 4u) ? dh : ndh, (b1 & 8u) ? dh : ndh);
        dw[3] = half4((b1 & 16u) ? dh : ndh, (b1 & 32u) ? dh : ndh, (b1 & 64u) ? dh : ndh, (b1 & 128u) ? dh : ndh);
    } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
    }
}

kernel void be_m3_moe_gu_gguf_h8x8(
    device const uint8_t *gw [[buffer(0)]],
    device const uint8_t *uw [[buffer(1)]],
    device const GfIqGrids *iq_gr [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const uint *sorted_tok_ids [[buffer(4)]],
    device const uint4 *tile_table [[buffer(5)]],
    device const uint *total_tiles [[buffer(6)]],
    device float *act [[buffer(7)]],
    constant GfMoeGrpP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWg[32 * 36] __attribute__((aligned(16)));
    threadgroup half sWu[32 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 32u);
    if (rc == 0u) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint tok0 = (xr0 < rc) ? (sorted_tok_ids[row0 + xr0] / p.tk) : 0u;
    uint tok1 = (xr1 < rc) ? (sorted_tok_ids[row0 + xr1] / p.tk) : 0u;
    uint is_u = sg >> 1u, lr = (sg & 1u) * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    bool vr = (gr < p.N);
    ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
    device const uint8_t *wrow = ((is_u == 0u) ? gw : uw) + erow * ulong(p.bsz_row);
    threadgroup half4 *dw = (threadgroup half4 *)(((is_u == 0u) ? sWg : sWu) + lr * 36u + h16 * 16u);
    simdgroup_float8x8 g00(0.0f), g01(0.0f), g10(0.0f), g11(0.0f);
    simdgroup_float8x8 u00(0.0f), u01(0.0f), u10(0.0f), u11(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(x + ulong(tok0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(x + ulong(tok1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (vr) gf_deq16_gguf_row_to_tg(gt, wrow, iq_gr, k0, h16, dw);
        else { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_GU_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_GU_EPILOGUE;
}

kernel void be_m3_moe_dn_gguf_h8x8(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *act [[buffer(2)]],
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device float *sdn [[buffer(5)]],
    constant GfMoeGrpP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[32 * 36] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 32u);
    if (rc == 0u) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = sg * 2u + ((lane >> 3u) & 1u) * 8u + (lane >> 4u), xc4 = (lane & 7u) << 2u, xr1 = xr0 + 16u;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    bool vr = (gr < p.N);
    ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
    device const uint8_t *wrow = w + erow * ulong(p.bsz_row);
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(act + ulong(row0 + xr0) * p.K + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(act + ulong(row0 + xr1) * p.K + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 36u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 36u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (vr) gf_deq16_gguf_row_to_tg(gt, wrow, iq_gr, k0, h16, dw);
        else { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        M3_MOE_DN_MMA;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    M3_MOE_DN_EPILOGUE;
}

/* Deterministic 0-atomic sorted_dn -> router-weighted output combine (100% ABI match with engine unsort_comb) */
struct GfMoeUnsortP { uint M; uint H; uint top_k; float routed_scale; uint has_shared; uint has_shared_gate; };
kernel void be_m_moe_gguf_unsort_combine(
    device const float *sorted_dn [[buffer(0)]],
    device const uint *inv_pos [[buffer(1)]],
    device const float *moe_w [[buffer(2)]],
    device const float *shared_out [[buffer(3)]],
    device const float *shared_gate [[buffer(4)]],
    device float *out_down [[buffer(5)]],
    constant GfMoeUnsortP &p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.H || m >= p.M) return;
    ulong sbase = ulong(m) * p.top_k;
    float acc = 0.0f;
    for (uint r = 0u; r < p.top_k; ++r) {
        uint pos = inv_pos[sbase + r];
        acc = fma(sorted_dn[ulong(pos) * p.H + d], moe_w[sbase + r], acc);
    }
    acc *= p.routed_scale;
    if (p.has_shared != 0u) {
        float sg = (p.has_shared_gate != 0u) ? gf_sigmoid(shared_gate[m]) : 1.0f;
        acc = fma(sg, shared_out[ulong(m) * p.H + d], acc);
    }
    out_down[ulong(m) * p.H + d] = acc;
}

#undef M3_MOE_GU_MMA
#undef M3_MOE_GU_STORE_TILE
#undef M3_MOE_GU_EPILOGUE
#undef M3_MOE_DN_MMA
#undef M3_MOE_DN_STORE_TILE
#undef M3_MOE_DN_EPILOGUE
#undef M3_MOE_UNPACK_AFF_HALF

/* 6. Lightweight Family Helpers (Ripple-65B ValRes Lerp, Gemma-4 Layer Scalar & Per-Expert Scale, Zero Alloca!) */
struct GfLerpP { uint n; float alpha; };
kernel void be_m_lerp_f32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant GfLerpP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.n) return;
    out[idx] = fma(p.alpha, b[idx] - a[idx], a[idx]);
}

kernel void be_m_scale_f32(
    device float *x [[buffer(0)]],
    constant GfLerpP &p [[buffer(1)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.n) return;
    x[idx] *= p.alpha;
}

kernel void be_m_moe_scale_w(
    device const int *ids [[buffer(0)]],
    device float *w [[buffer(1)]],
    device const float *pe_scale [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= n) return;
    int e = ids[idx];
    if (e >= 0) w[idx] *= pe_scale[e];
}

/* ============================================================================
 * PART 6B (Wave 29E): Metal 3.2 (M1-M4 / NO_NAX=1) FC-Specialized simdgroup_half8x8
 *   BM=32x64 (7,680 B TG = 4 TGs/core on M1/M2) & BM=64x64 (10,240 B TG = 3 TGs/core!)
 *   Covers ALL 23 quantized GGUF types (incl. Q4_K, Q6_K, IQ4_XS, Q8_0, Q5_K, Q4_0, IQ4_NL, ...)
 *   with LD=40 (16B aligned, 0 bank conflicts), 0 allocas, and IEEE bit-level NaN preservation!
 * ============================================================================ */
struct GfM3V29eP {
    uint M;
    uint N;
    uint K;
    uint gt;
    uint bsz_row;
    uint has_bias;
};

inline half gf_v29e_f32_to_half_ns(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return ((u & 0x007FFFFFu) != 0u)
            ? as_type<half>(ushort(0x7E00u))
            : as_type<half>(ushort(((u >> 16u) & 0x8000u) | 0x7C00u));
    }
    return half(clamp(x, -65504.0f, 65504.0f));
}
inline half4 gf_v29e_f4_to_h4_ns(float4 v) {
    uint4 u = as_type<uint4>(v);
    if (any((u & 0x7F800000u) == 0x7F800000u)) {
        return half4(gf_v29e_f32_to_half_ns(v.x), gf_v29e_f32_to_half_ns(v.y),
                     gf_v29e_f32_to_half_ns(v.z), gf_v29e_f32_to_half_ns(v.w));
    }
    return half4(clamp(v, -65504.0f, 65504.0f));
}

/* Metal 3.2 GGUF BM=32 x BN=64 x BK=32 (4 SGs=128t, 7,680 B <= 8 KiB -> 4 TGs/core on M1/M2!) */
kernel void be_m3_qmm_gguf_v29e_h8x8_32x64(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GfM3V29eP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 40] __attribute__((aligned(16)));
    threadgroup half sW[64 * 40] __attribute__((aligned(16))); /* 7,680 B <= 8,192 B (4 TGs/core!) */
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint tid = sg * 32u + lane;
    const uint x_row = tid >> 2u, x_c8 = (tid & 3u) << 3u;
    const uint w_row = tid >> 1u, h16 = tid & 1u, gr_w = n0 + w_row;
    const bool vr_w = (gr_w < p.N);
    device const uint8_t *wrow = w + ulong(vr_w ? gr_w : 0u) * ulong(p.bsz_row);

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        threadgroup half4 *dx = (threadgroup half4 *)(sX + x_row * 40u + x_c8);
        if (m0 + x_row < p.M) {
            device const float *xp = x + ulong(m0 + x_row) * p.K + k0 + x_c8;
            dx[0] = gf_v29e_f4_to_h4_ns(float4(*(device const packed_float4 *)(xp + 0u)));
            dx[1] = gf_v29e_f4_to_h4_ns(float4(*(device const packed_float4 *)(xp + 4u)));
        } else {
            dx[0] = half4(0.0h); dx[1] = half4(0.0h);
        }
        threadgroup half4 *dw = (threadgroup half4 *)(sW + w_row * 40u + h16 * 16u);
        if (vr_w) gf_deq16_gguf_row_to_tg(gt, wrow, iq_gr, k0, h16, dw);
        else { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 40u + ks, 40u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 40u + ks, 40u);
            simdgroup_load(mb0, sW + (sg_n * 32u +  0u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg_n * 32u +  8u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, ma0, mb0, c00); simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
            simdgroup_multiply_accumulate(c02, ma0, mb2, c02); simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
            simdgroup_multiply_accumulate(c10, ma1, mb0, c10); simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
            simdgroup_multiply_accumulate(c12, ma1, mb2, c12); simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sEdge = (threadgroup float *)sX;
    #define GF_M3_V29E_ST(ACC, OM, ON) do { \
        if ((OM) < p.M && (ON) < p.N) { \
            if (p.has_bias == 0u && (OM) + 8u <= p.M && (ON) + 8u <= p.N) { \
                simdgroup_store((ACC), y + ulong(OM) * p.N + (ON), p.N); \
            } else { \
                simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((OM) + er < p.M && (ON) + ec < p.N) { \
                        float v = sEdge[sg * 64u + e]; \
                        if (p.has_bias != 0u) v += bias[(ON) + ec]; \
                        y[ulong((OM) + er) * p.N + (ON) + ec] = v; \
                    } \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } \
    } while (0)
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u, on0 = n0 + sg_n * 32u;
    GF_M3_V29E_ST(c00, om0, on0 +  0u); GF_M3_V29E_ST(c01, om0, on0 +  8u);
    GF_M3_V29E_ST(c02, om0, on0 + 16u); GF_M3_V29E_ST(c03, om0, on0 + 24u);
    GF_M3_V29E_ST(c10, om1, on0 +  0u); GF_M3_V29E_ST(c11, om1, on0 +  8u);
    GF_M3_V29E_ST(c12, om1, on0 + 16u); GF_M3_V29E_ST(c13, om1, on0 + 24u);
    #undef GF_M3_V29E_ST
}

/* Metal 3.2 GGUF BM=64 x BN=64 x BK=32 (8 SGs=256t, 10,240 B <= 10.9 KiB -> 3 TGs/core, 2x weight reuse!) */
kernel void be_m3_qmm_gguf_v29e_h8x8_64x64(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GfM3V29eP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[64 * 40] __attribute__((aligned(16)));
    threadgroup half sW[64 * 40] __attribute__((aligned(16))); /* 10,240 B <= 10,922 B (3 TGs/core!) */
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (n0 >= p.N || m0 >= p.M) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint tid = sg * 32u + lane;
    const uint x_row = tid >> 2u, x_c8 = (tid & 3u) << 3u;
    const uint w_row = tid >> 1u, h16 = tid & 1u;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        threadgroup half4 *dx = (threadgroup half4 *)(sX + x_row * 40u + x_c8);
        if (m0 + x_row < p.M) {
            device const float *xp = x + ulong(m0 + x_row) * p.K + k0 + x_c8;
            dx[0] = gf_v29e_f4_to_h4_ns(float4(*(device const packed_float4 *)(xp + 0u)));
            dx[1] = gf_v29e_f4_to_h4_ns(float4(*(device const packed_float4 *)(xp + 4u)));
        } else {
            dx[0] = half4(0.0h); dx[1] = half4(0.0h);
        }
        if (tid < 128u) {
            uint gr_w = n0 + w_row;
            threadgroup half4 *dw = (threadgroup half4 *)(sW + w_row * 40u + h16 * 16u);
            if (gr_w < p.N) gf_deq16_gguf_row_to_tg(gt, w + ulong(gr_w) * ulong(p.bsz_row), iq_gr, k0, h16, dw);
            else { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 40u + ks, 40u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 40u + ks, 40u);
            simdgroup_load(mb0, sW + (sg_n * 32u +  0u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg_n * 32u +  8u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 40u + ks, 40u, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, ma0, mb0, c00); simdgroup_multiply_accumulate(c01, ma0, mb1, c01);
            simdgroup_multiply_accumulate(c02, ma0, mb2, c02); simdgroup_multiply_accumulate(c03, ma0, mb3, c03);
            simdgroup_multiply_accumulate(c10, ma1, mb0, c10); simdgroup_multiply_accumulate(c11, ma1, mb1, c11);
            simdgroup_multiply_accumulate(c12, ma1, mb2, c12); simdgroup_multiply_accumulate(c13, ma1, mb3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sEdge = (threadgroup float *)sX; /* 1,280 floats >= 8 * 64 = 512 floats */
    #define GF_M3_V29E_ST64(ACC, OM, ON) do { \
        if ((OM) < p.M && (ON) < p.N) { \
            if (p.has_bias == 0u && (OM) + 8u <= p.M && (ON) + 8u <= p.N) { \
                simdgroup_store((ACC), y + ulong(OM) * p.N + (ON), p.N); \
            } else { \
                simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((OM) + er < p.M && (ON) + ec < p.N) { \
                        float v = sEdge[sg * 64u + e]; \
                        if (p.has_bias != 0u) v += bias[(ON) + ec]; \
                        y[ulong((OM) + er) * p.N + (ON) + ec] = v; \
                    } \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } \
    } while (0)
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u, on0 = n0 + sg_n * 32u;
    GF_M3_V29E_ST64(c00, om0, on0 +  0u); GF_M3_V29E_ST64(c01, om0, on0 +  8u);
    GF_M3_V29E_ST64(c02, om0, on0 + 16u); GF_M3_V29E_ST64(c03, om0, on0 + 24u);
    GF_M3_V29E_ST64(c10, om1, on0 +  0u); GF_M3_V29E_ST64(c11, om1, on0 +  8u);
    GF_M3_V29E_ST64(c12, om1, on0 + 16u); GF_M3_V29E_ST64(c13, om1, on0 + 24u);
    #undef GF_M3_V29E_ST64
}

/* ============================================================================
 * Sprint 37A (Issue #235): Metal 3.2 (M1-M4 / NO_NAX=1) Direct-X + 10.0 KiB DB sW
 *   Q8_0 64x64 Dense MMA & Zero-TG In-Register Fused Gate+Up+Act (64x32)
 *   - 4 SGs (128t), ALL 128 threads load weights via 2x 64-bit packed_ushort4
 *   - 10,240 B DB sW (10.0 KiB <= 10,922 B -> 3 TGs/core on M1/M2, 0 BC, 0 alloca)
 *   - 1 threadgroup_barrier per K=32 step + split-issue prefetch + tile swizzle
 * ============================================================================ */
struct GfM3Q8XhP { uint M; uint N; uint K; uint bsz_row; uint p2; };

kernel void be_m3_gguf_cast_x_h16_pad(
    device const float *x [[buffer(0)]],
    device half *xh [[buffer(1)]],
    constant uint4 &d [[buffer(2)]], /* { M, K, M_pad, 0 } */
    uint2 gid [[thread_position_in_grid]])
{
    const uint c4 = gid.x << 2u;
    const uint r = gid.y;
    if (r >= d.z || c4 >= d.y) return;
    device half4 *dst = (device half4 *)(xh + ulong(r) * d.y + c4);
    if (r < d.x) {
        *dst = gf_v29e_f4_to_h4_ns(float4(*(device const packed_float4 *)(x + ulong(r) * d.y + c4)));
    } else {
        *dst = half4(0.0h);
    }
}

__attribute__((always_inline)) inline void gf_m3_q8_fetch16(
    device const uint8_t *wrow, uint k0, uint h16,
    thread uint16_t &pf_d, thread uint2 &pf_q01, thread uint2 &pf_q23)
{
    device const uint8_t *bp = wrow + ulong(k0 >> 5u) * 34ul;
    pf_d = uint16_t(gf_rd_u16(bp, 0u));
    device const uint8_t *qp = bp + 2u + (h16 << 4u);
    pf_q01 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(qp)));
    pf_q23 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(qp + 8u)));
}

__attribute__((always_inline)) inline void gf_m3_q8_deq_store16(
    threadgroup half *dw, uint16_t pf_d, uint2 pf_q01, uint2 pf_q23)
{
    const half dh = as_type<half>(pf_d);
    if ((uint(pf_d) & 0x7FFFu) < 0x5C00u) { /* |d| < 256 -> 128*|d| < 32768, exact in FP16! */
        *(threadgroup uint2 *)(dw +  0u) = as_type<uint2>(half4(as_type<char4>(pf_q01.x)) * dh);
        *(threadgroup uint2 *)(dw +  4u) = as_type<uint2>(half4(as_type<char4>(pf_q01.y)) * dh);
        *(threadgroup uint2 *)(dw +  8u) = as_type<uint2>(half4(as_type<char4>(pf_q23.x)) * dh);
        *(threadgroup uint2 *)(dw + 12u) = as_type<uint2>(half4(as_type<char4>(pf_q23.y)) * dh);
    } else {
        const float df = float(dh);
        *(threadgroup uint2 *)(dw +  0u) = as_type<uint2>(gf_v29e_f4_to_h4_ns(float4(as_type<char4>(pf_q01.x)) * df));
        *(threadgroup uint2 *)(dw +  4u) = as_type<uint2>(gf_v29e_f4_to_h4_ns(float4(as_type<char4>(pf_q01.y)) * df));
        *(threadgroup uint2 *)(dw +  8u) = as_type<uint2>(gf_v29e_f4_to_h4_ns(float4(as_type<char4>(pf_q23.x)) * df));
        *(threadgroup uint2 *)(dw + 12u) = as_type<uint2>(gf_v29e_f4_to_h4_ns(float4(as_type<char4>(pf_q23.y)) * df));
    }
}

#define GF_M3_Q8_DX_MMA_4X4(WC_PTR, X_TILE, K0_CUR, SN_G, SN_U) do { \
    _Pragma("clang loop unroll(full)") \
    for (uint ks = 0u; ks < 32u; ks += 8u) { \
        simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3; \
        simdgroup_load(mb0, (WC_PTR) + ((SN_G) + 0u) * 40u + ks, 40u, ulong2(0), true); \
        simdgroup_load(mb1, (WC_PTR) + ((SN_G) + 8u) * 40u + ks, 40u, ulong2(0), true); \
        simdgroup_load(mb2, (WC_PTR) + ((SN_U) + 0u) * 40u + ks, 40u, ulong2(0), true); \
        simdgroup_load(mb3, (WC_PTR) + ((SN_U) + 8u) * 40u + ks, 40u, ulong2(0), true); \
        simdgroup_load(ma0, (X_TILE) +  0u * ulong(p.K) + (K0_CUR) + ks, p.K); \
        simdgroup_load(ma1, (X_TILE) +  8u * ulong(p.K) + (K0_CUR) + ks, p.K); \
        simdgroup_multiply_accumulate(c00, ma0, mb0, c00); simdgroup_multiply_accumulate(c01, ma0, mb1, c01); \
        simdgroup_multiply_accumulate(c02, ma0, mb2, c02); simdgroup_multiply_accumulate(c03, ma0, mb3, c03); \
        simdgroup_multiply_accumulate(c13, ma1, mb3, c13); simdgroup_multiply_accumulate(c12, ma1, mb2, c12); \
        simdgroup_multiply_accumulate(c11, ma1, mb1, c11); simdgroup_multiply_accumulate(c10, ma1, mb0, c10); \
        simdgroup_load(ma0, (X_TILE) + 16u * ulong(p.K) + (K0_CUR) + ks, p.K); \
        simdgroup_load(ma1, (X_TILE) + 24u * ulong(p.K) + (K0_CUR) + ks, p.K); \
        simdgroup_multiply_accumulate(c20, ma0, mb0, c20); simdgroup_multiply_accumulate(c21, ma0, mb1, c21); \
        simdgroup_multiply_accumulate(c22, ma0, mb2, c22); simdgroup_multiply_accumulate(c23, ma0, mb3, c23); \
        simdgroup_multiply_accumulate(c33, ma1, mb3, c33); simdgroup_multiply_accumulate(c32, ma1, mb2, c32); \
        simdgroup_multiply_accumulate(c31, ma1, mb1, c31); simdgroup_multiply_accumulate(c30, ma1, mb0, c30); \
    } \
} while (0)

kernel void be_m3_qmm_gguf_q8_0_xh_64x64(
    device const uint8_t *w [[buffer(0)]],
    device const half *xh [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfM3Q8XhP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint LD = 40u, WSTR = 64u * LD;
    threadgroup half sW[2u * WSTR] __attribute__((aligned(16))); /* 10,240 B (10.0 KiB, 0 BC!) */
    const uint sw_log = (p.p2 >> 8u) & 7u;
    const uint sw_mask = (1u << sw_log) - 1u;
    const uint n0 = (tgid.x >> sw_log) * 64u;
    const uint m0 = ((tgid.y << sw_log) + (tgid.x & sw_mask)) * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    const uint tid = sg * 32u + lane, row = tid >> 1u, h16 = tid & 1u, c16 = h16 << 4u;
    const uint gr_w = n0 + row;
    const bool vw = (gr_w < p.N);
    device const uint8_t *wrow = vw ? (w + ulong(gr_w) * ulong(p.bsz_row)) : nullptr;

    const uint sm = (sg >> 1u) * 32u, sn = (sg & 1u) * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);
    simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);

    uint16_t pf_d = 0u;
    uint2 pf_q01 = uint2(0u), pf_q23 = uint2(0u);
    if (vw) {
        gf_m3_q8_fetch16(wrow, 0u, h16, pf_d, pf_q01, pf_q23);
        gf_m3_q8_deq_store16(sW + row * LD + c16, pf_d, pf_q01, pf_q23);
    } else {
        *(threadgroup uint4 *)(sW + row * LD + c16) = uint4(0u);
        *(threadgroup uint4 *)(sW + row * LD + c16 + 8u) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = p.K >> 5u;
    device const half *x_tile = xh + ulong(m0 + sm) * p.K;
    for (uint st = 0u; st < steps; ++st) {
        const uint cur = st & 1u, nxt = cur ^ 1u, k0 = st << 5u;
        const bool has_nxt = (st + 1u < steps);
        if (has_nxt && vw) {
            gf_m3_q8_fetch16(wrow, (st + 1u) << 5u, h16, pf_d, pf_q01, pf_q23);
        }
        const threadgroup half *Wc = sW + cur * WSTR;
        GF_M3_Q8_DX_MMA_4X4(Wc, x_tile, k0, sn, sn + 16u);
        if (has_nxt) {
            threadgroup half *dw = sW + nxt * WSTR + row * LD + c16;
            if (vw) {
                gf_m3_q8_deq_store16(dw, pf_d, pf_q01, pf_q23);
            } else {
                *(threadgroup uint4 *)(dw) = uint4(0u);
                *(threadgroup uint4 *)(dw + 8u) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sEdge = (threadgroup float *)sW;
    const bool has_b = ((p.p2 & 1u) != 0u);
    const uint om = m0 + sm, on = n0 + sn;
    #define GF_Q8_DX_ST(ACC, RM, CN) do { \
        if ((RM) < p.M && (CN) < p.N) { \
            if (!has_b && (RM) + 8u <= p.M && (CN) + 8u <= p.N) { \
                simdgroup_store((ACC), y + ulong(RM) * p.N + (CN), p.N); \
            } else { \
                simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((RM) + er < p.M && (CN) + ec < p.N) { \
                        float val = sEdge[sg * 64u + e]; \
                        if (has_b) val += bias[(CN) + ec]; \
                        y[ulong((RM) + er) * p.N + (CN) + ec] = val; \
                    } \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } \
    } while (0)
    GF_Q8_DX_ST(c00, om +  0u, on +  0u); GF_Q8_DX_ST(c01, om +  0u, on +  8u);
    GF_Q8_DX_ST(c02, om +  0u, on + 16u); GF_Q8_DX_ST(c03, om +  0u, on + 24u);
    GF_Q8_DX_ST(c10, om +  8u, on +  0u); GF_Q8_DX_ST(c11, om +  8u, on +  8u);
    GF_Q8_DX_ST(c12, om +  8u, on + 16u); GF_Q8_DX_ST(c13, om +  8u, on + 24u);
    GF_Q8_DX_ST(c20, om + 16u, on +  0u); GF_Q8_DX_ST(c21, om + 16u, on +  8u);
    GF_Q8_DX_ST(c22, om + 16u, on + 16u); GF_Q8_DX_ST(c23, om + 16u, on + 24u);
    GF_Q8_DX_ST(c30, om + 24u, on +  0u); GF_Q8_DX_ST(c31, om + 24u, on +  8u);
    GF_Q8_DX_ST(c32, om + 24u, on + 16u); GF_Q8_DX_ST(c33, om + 24u, on + 24u);
    #undef GF_Q8_DX_ST
}

kernel void be_m3_fgu_gguf_q8_0_xh_64x32(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const half *xh [[buffer(2)]],
    device float *act [[buffer(3)]],
    constant GfM3Q8XhP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint LD = 40u, WSTR = 64u * LD;
    threadgroup half sW[2u * WSTR] __attribute__((aligned(16))); /* 10,240 B (10.0 KiB, 0 BC!) */
    const uint sw_log = (p.p2 >> 8u) & 7u;
    const uint sw_mask = (1u << sw_log) - 1u;
    const uint n0 = (tgid.x >> sw_log) * 32u;
    const uint m0 = ((tgid.y << sw_log) + (tgid.x & sw_mask)) * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    const uint tid = sg * 32u + lane, row = tid >> 1u, h16 = tid & 1u, c16 = h16 << 4u;
    const uint gr_w = n0 + (row & 31u);
    const bool vw = (gr_w < p.N);
    const bool is_up = (row >= 32u);
    device const uint8_t *wrow = vw ? ((is_up ? wu : wg) + ulong(gr_w) * ulong(p.bsz_row)) : nullptr;

    const uint sm = (sg >> 1u) * 32u;
    const uint sn_g = (sg & 1u) * 16u;
    const uint sn_u = 32u + sn_g;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);
    simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);

    uint16_t pf_d = 0u;
    uint2 pf_q01 = uint2(0u), pf_q23 = uint2(0u);
    if (vw) {
        gf_m3_q8_fetch16(wrow, 0u, h16, pf_d, pf_q01, pf_q23);
        gf_m3_q8_deq_store16(sW + row * LD + c16, pf_d, pf_q01, pf_q23);
    } else {
        *(threadgroup uint4 *)(sW + row * LD + c16) = uint4(0u);
        *(threadgroup uint4 *)(sW + row * LD + c16 + 8u) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = p.K >> 5u;
    device const half *x_tile = xh + ulong(m0 + sm) * p.K;
    for (uint st = 0u; st < steps; ++st) {
        const uint cur = st & 1u, nxt = cur ^ 1u, k0 = st << 5u;
        const bool has_nxt = (st + 1u < steps);
        if (has_nxt && vw) {
            gf_m3_q8_fetch16(wrow, (st + 1u) << 5u, h16, pf_d, pf_q01, pf_q23);
        }
        const threadgroup half *Wc = sW + cur * WSTR;
        GF_M3_Q8_DX_MMA_4X4(Wc, x_tile, k0, sn_g, sn_u);
        if (has_nxt) {
            threadgroup half *dw = sW + nxt * WSTR + row * LD + c16;
            if (vw) {
                gf_m3_q8_deq_store16(dw, pf_d, pf_q01, pf_q23);
            } else {
                *(threadgroup uint4 *)(dw) = uint4(0u);
                *(threadgroup uint4 *)(dw + 8u) = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sEdge = (threadgroup float *)sW;
    const uint ak = p.p2 & 0xFFu;
    const uint om = m0 + sm, on = n0 + sn_g;
    #define GF_Q8_DX_FGU(GACC, UACC, RM, CN) do { \
        if ((RM) < p.M && (CN) < p.N) { \
            (GACC).thread_elements()[0] = gf_act_mul((GACC).thread_elements()[0], (UACC).thread_elements()[0], ak); \
            (GACC).thread_elements()[1] = gf_act_mul((GACC).thread_elements()[1], (UACC).thread_elements()[1], ak); \
            if ((RM) + 8u <= p.M && (CN) + 8u <= p.N) { \
                simdgroup_store((GACC), act + ulong(RM) * p.N + (CN), p.N); \
            } else { \
                simdgroup_store((GACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((RM) + er < p.M && (CN) + ec < p.N) \
                        act[ulong((RM) + er) * p.N + (CN) + ec] = sEdge[sg * 64u + e]; \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } \
    } while (0)
    GF_Q8_DX_FGU(c00, c02, om +  0u, on + 0u); GF_Q8_DX_FGU(c01, c03, om +  0u, on + 8u);
    GF_Q8_DX_FGU(c10, c12, om +  8u, on + 0u); GF_Q8_DX_FGU(c11, c13, om +  8u, on + 8u);
    GF_Q8_DX_FGU(c20, c22, om + 16u, on + 0u); GF_Q8_DX_FGU(c21, c23, om + 16u, on + 8u);
    GF_Q8_DX_FGU(c30, c32, om + 24u, on + 0u); GF_Q8_DX_FGU(c31, c33, om + 24u, on + 8u);
    #undef GF_Q8_DX_FGU
}

/* ============================================================================
 * Sprint 42A: Universal Metal 3.2 (M1-M4 / NO_NAX=1) Direct-X + 10.0 KiB DB sW
 *   64x64 Dense MMA & Zero-TG In-Register Fused Gate+Up+Act (64x32) for ALL 23 GGUF Codecs!
 *   FC-specialized on FC_DEQ_KIND -> 1 barrier/K32, 4x4 MMA/SG, 0 BC, 0 alloca, 3 TGs/core!
 * ============================================================================ */
struct GfM3V29eXhP { uint M; uint N; uint K; uint gt; uint bsz_row; uint p2; };

kernel void be_m3_qmm_gguf_v29e_xh_64x64(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const half *xh [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant GfM3V29eXhP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint LD = 40u, WSTR = 64u * LD;
    threadgroup half sW[2u * WSTR] __attribute__((aligned(16))); /* 10,240 B (10.0 KiB, 0 BC!) */
    const uint sw_log = (p.p2 >> 8u) & 7u;
    const uint sw_mask = (1u << sw_log) - 1u;
    const uint n0 = (tgid.x >> sw_log) * 64u;
    const uint m0 = ((tgid.y << sw_log) + (tgid.x & sw_mask)) * 64u;
    if (n0 >= p.N || m0 >= p.M) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;

    const uint tid = sg * 32u + lane, row = tid >> 1u, h16 = tid & 1u, c16 = h16 << 4u;
    const uint gr_w = n0 + row;
    const bool vw = (gr_w < p.N);
    device const uint8_t *wrow = vw ? (w + ulong(gr_w) * ulong(p.bsz_row)) : nullptr;

    const uint sm = (sg >> 1u) * 32u, sn = (sg & 1u) * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);
    simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);

    {
        threadgroup half4 *dw0 = (threadgroup half4 *)(sW + row * LD + c16);
        if (vw) gf_deq16_gguf_row_to_tg(gt, wrow, iq_gr, 0u, h16, dw0);
        else { dw0[0] = half4(0.0h); dw0[1] = half4(0.0h); dw0[2] = half4(0.0h); dw0[3] = half4(0.0h); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = p.K >> 5u;
    device const half *x_tile = xh + ulong(m0 + sm) * p.K;
    for (uint st = 0u; st < steps; ++st) {
        const uint cur = st & 1u, nxt = cur ^ 1u, k0 = st << 5u;
        const bool has_nxt = (st + 1u < steps);
        const threadgroup half *Wc = sW + cur * WSTR;
        GF_M3_Q8_DX_MMA_4X4(Wc, x_tile, k0, sn, sn + 16u);
        if (has_nxt) {
            threadgroup half4 *dw = (threadgroup half4 *)(sW + nxt * WSTR + row * LD + c16);
            if (vw) gf_deq16_gguf_row_to_tg(gt, wrow, iq_gr, (st + 1u) << 5u, h16, dw);
            else { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sEdge = (threadgroup float *)sW;
    const bool has_b = ((p.p2 & 1u) != 0u);
    const uint om = m0 + sm, on = n0 + sn;
    #define GF_V29E_DX_ST(ACC, RM, CN) do { \
        if ((RM) < p.M && (CN) < p.N) { \
            if (!has_b && (RM) + 8u <= p.M && (CN) + 8u <= p.N) { \
                simdgroup_store((ACC), y + ulong(RM) * p.N + (CN), p.N); \
            } else { \
                simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((RM) + er < p.M && (CN) + ec < p.N) { \
                        float val = sEdge[sg * 64u + e]; \
                        if (has_b) val += bias[(CN) + ec]; \
                        y[ulong((RM) + er) * p.N + (CN) + ec] = val; \
                    } \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } \
    } while (0)
    GF_V29E_DX_ST(c00, om +  0u, on +  0u); GF_V29E_DX_ST(c01, om +  0u, on +  8u);
    GF_V29E_DX_ST(c02, om +  0u, on + 16u); GF_V29E_DX_ST(c03, om +  0u, on + 24u);
    GF_V29E_DX_ST(c10, om +  8u, on +  0u); GF_V29E_DX_ST(c11, om +  8u, on +  8u);
    GF_V29E_DX_ST(c12, om +  8u, on + 16u); GF_V29E_DX_ST(c13, om +  8u, on + 24u);
    GF_V29E_DX_ST(c20, om + 16u, on +  0u); GF_V29E_DX_ST(c21, om + 16u, on +  8u);
    GF_V29E_DX_ST(c22, om + 16u, on + 16u); GF_V29E_DX_ST(c23, om + 16u, on + 24u);
    GF_V29E_DX_ST(c30, om + 24u, on +  0u); GF_V29E_DX_ST(c31, om + 24u, on +  8u);
    GF_V29E_DX_ST(c32, om + 24u, on + 16u); GF_V29E_DX_ST(c33, om + 24u, on + 24u);
    #undef GF_V29E_DX_ST
}

kernel void be_m3_fgu_gguf_v29e_xh_64x32(
    device const uint8_t *wg [[buffer(0)]],
    device const uint8_t *wu [[buffer(1)]],
    device const GfIqGrids *iq_gr [[buffer(2)]],
    device const half *xh [[buffer(3)]],
    device float *act [[buffer(4)]],
    constant GfM3V29eXhP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint LD = 40u, WSTR = 64u * LD;
    threadgroup half sW[2u * WSTR] __attribute__((aligned(16))); /* 10,240 B (10.0 KiB, 0 BC!) */
    const uint sw_log = (p.p2 >> 8u) & 7u;
    const uint sw_mask = (1u << sw_log) - 1u;
    const uint n0 = (tgid.x >> sw_log) * 32u;
    const uint m0 = ((tgid.y << sw_log) + (tgid.x & sw_mask)) * 64u;
    if (n0 >= p.N || m0 >= p.M) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;

    const uint tid = sg * 32u + lane, row = tid >> 1u, h16 = tid & 1u, c16 = h16 << 4u;
    const uint gr_w = n0 + (row & 31u);
    const bool vw = (gr_w < p.N);
    const bool is_up = (row >= 32u);
    device const uint8_t *wrow = vw ? ((is_up ? wu : wg) + ulong(gr_w) * ulong(p.bsz_row)) : nullptr;

    const uint sm = (sg >> 1u) * 32u;
    const uint sn_g = (sg & 1u) * 16u;
    const uint sn_u = 32u + sn_g;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);
    simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);

    {
        threadgroup half4 *dw0 = (threadgroup half4 *)(sW + row * LD + c16);
        if (vw) gf_deq16_gguf_row_to_tg(gt, wrow, iq_gr, 0u, h16, dw0);
        else { dw0[0] = half4(0.0h); dw0[1] = half4(0.0h); dw0[2] = half4(0.0h); dw0[3] = half4(0.0h); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint steps = p.K >> 5u;
    device const half *x_tile = xh + ulong(m0 + sm) * p.K;
    for (uint st = 0u; st < steps; ++st) {
        const uint cur = st & 1u, nxt = cur ^ 1u, k0 = st << 5u;
        const bool has_nxt = (st + 1u < steps);
        const threadgroup half *Wc = sW + cur * WSTR;
        GF_M3_Q8_DX_MMA_4X4(Wc, x_tile, k0, sn_g, sn_u);
        if (has_nxt) {
            threadgroup half4 *dw = (threadgroup half4 *)(sW + nxt * WSTR + row * LD + c16);
            if (vw) gf_deq16_gguf_row_to_tg(gt, wrow, iq_gr, (st + 1u) << 5u, h16, dw);
            else { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sEdge = (threadgroup float *)sW;
    const uint ak = p.p2 & 0xFFu;
    const uint om = m0 + sm, on = n0 + sn_g;
    #define GF_V29E_DX_FGU(GACC, UACC, RM, CN) do { \
        if ((RM) < p.M && (CN) < p.N) { \
            (GACC).thread_elements()[0] = gf_act_mul((GACC).thread_elements()[0], (UACC).thread_elements()[0], ak); \
            (GACC).thread_elements()[1] = gf_act_mul((GACC).thread_elements()[1], (UACC).thread_elements()[1], ak); \
            if ((RM) + 8u <= p.M && (CN) + 8u <= p.N) { \
                simdgroup_store((GACC), act + ulong(RM) * p.N + (CN), p.N); \
            } else { \
                simdgroup_store((GACC), sEdge + sg * 64u, 8u); \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                for (uint e = lane; e < 64u; e += 32u) { \
                    uint er = e >> 3u, ec = e & 7u; \
                    if ((RM) + er < p.M && (CN) + ec < p.N) \
                        act[ulong((RM) + er) * p.N + (CN) + ec] = sEdge[sg * 64u + e]; \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } \
    } while (0)
    GF_V29E_DX_FGU(c00, c02, om +  0u, on + 0u); GF_V29E_DX_FGU(c01, c03, om +  0u, on + 8u);
    GF_V29E_DX_FGU(c10, c12, om +  8u, on + 0u); GF_V29E_DX_FGU(c11, c13, om +  8u, on + 8u);
    GF_V29E_DX_FGU(c20, c22, om + 16u, on + 0u); GF_V29E_DX_FGU(c21, c23, om + 16u, on + 8u);
    GF_V29E_DX_FGU(c30, c32, om + 24u, on + 0u); GF_V29E_DX_FGU(c31, c33, om + 24u, on + 8u);
    #undef GF_V29E_DX_FGU
}
#undef GF_M3_Q8_DX_MMA_4X4

/* ============================================================================
 * PART 6C (Wave 29E): Universal 0-ULP BM=16 GGUF Verify16 for ALL Remaining GGUF Codecs!
 *   Bit-identical (0 ULP) to each codec's M=1 be_m_gemv_gguf_*_fast kernel:
 *   Q5_K, IQ4_NL/Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, MXFP4, TQ1_0, TQ2_0, Q1_0,
 *   plus FC-specialized IQ3_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ1_M!
 *   Zero stack allocas (float4 a0..a3), zero TG SRAM (MaxT=1024!).
 * ============================================================================ */
inline void gf_v16_emit16(
    device float *y, uint row, uint m0, uint m_cnt, uint N, uint lane,
    float4 a0, float4 a1, float4 a2, float4 a3)
{
    if (0u < m_cnt) { float s = simd_sum(a0.x); if (lane == 0u) y[ulong(m0 + 0u) * N + row] = s; }
    if (1u < m_cnt) { float s = simd_sum(a0.y); if (lane == 0u) y[ulong(m0 + 1u) * N + row] = s; }
    if (2u < m_cnt) { float s = simd_sum(a0.z); if (lane == 0u) y[ulong(m0 + 2u) * N + row] = s; }
    if (3u < m_cnt) { float s = simd_sum(a0.w); if (lane == 0u) y[ulong(m0 + 3u) * N + row] = s; }
    if (4u < m_cnt) { float s = simd_sum(a1.x); if (lane == 0u) y[ulong(m0 + 4u) * N + row] = s; }
    if (5u < m_cnt) { float s = simd_sum(a1.y); if (lane == 0u) y[ulong(m0 + 5u) * N + row] = s; }
    if (6u < m_cnt) { float s = simd_sum(a1.z); if (lane == 0u) y[ulong(m0 + 6u) * N + row] = s; }
    if (7u < m_cnt) { float s = simd_sum(a1.w); if (lane == 0u) y[ulong(m0 + 7u) * N + row] = s; }
    if (m_cnt > 8u) {
        if (8u  < m_cnt) { float s = simd_sum(a2.x); if (lane == 0u) y[ulong(m0 +  8u) * N + row] = s; }
        if (9u  < m_cnt) { float s = simd_sum(a2.y); if (lane == 0u) y[ulong(m0 +  9u) * N + row] = s; }
        if (10u < m_cnt) { float s = simd_sum(a2.z); if (lane == 0u) y[ulong(m0 + 10u) * N + row] = s; }
        if (11u < m_cnt) { float s = simd_sum(a2.w); if (lane == 0u) y[ulong(m0 + 11u) * N + row] = s; }
        if (12u < m_cnt) { float s = simd_sum(a3.x); if (lane == 0u) y[ulong(m0 + 12u) * N + row] = s; }
        if (13u < m_cnt) { float s = simd_sum(a3.y); if (lane == 0u) y[ulong(m0 + 13u) * N + row] = s; }
        if (14u < m_cnt) { float s = simd_sum(a3.z); if (lane == 0u) y[ulong(m0 + 14u) * N + row] = s; }
        if (15u < m_cnt) { float s = simd_sum(a3.w); if (lane == 0u) y[ulong(m0 + 15u) * N + row] = s; }
    }
}

/* 6C-1. Q5_K BM=16 Verify (0-ULP == be_m_gemv_gguf_q5k_fast!) */
kernel void be_m_gguf_verify16_q5k(
    device const uint8_t *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 16u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(16u, p.M - m0), bpr = p.K >> 8u;
    device const uint8_t *rb = w + ulong(row) * bpr * 176ul;
    uint grp = lane >> 3u, in_g = (lane & 7u) * 4u, sh_lo = grp * 2u, sh_hi = sh_lo + 1u;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
    for (uint b = 0u; b < bpr; ++b) {
        device const uint8_t *bp = rb + ulong(b) * 176ul;
        float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        float dm = gf_fp16(uint16_t(gf_rd_u16(bp, 2u)));
        uint sl, ml, sh, mh;
        gf_q4k_sc(bp + 4u, sh_lo, sl, ml);
        gf_q4k_sc(bp + 4u, sh_hi, sh, mh);
        uint q4 = gf_rd_u32_p(bp, 48u + grp * 32u + in_g);
        uint h4 = gf_rd_u32_p(bp, 16u + in_g);
        float4 vlo = float4(
            float((q4 & 15u) | ((((h4 >> 0u)  >> sh_lo) & 1u) << 4u)),
            float(((q4 >> 8u)  & 15u) | ((((h4 >> 8u)  >> sh_lo) & 1u) << 4u)),
            float(((q4 >> 16u) & 15u) | ((((h4 >> 16u) >> sh_lo) & 1u) << 4u)),
            float(((q4 >> 24u) & 15u) | ((((h4 >> 24u) >> sh_lo) & 1u) << 4u)));
        float4 vhi = float4(
            float(((q4 >> 4u)  & 15u) | ((((h4 >> 0u)  >> sh_hi) & 1u) << 4u)),
            float(((q4 >> 12u) & 15u) | ((((h4 >> 8u)  >> sh_hi) & 1u) << 4u)),
            float(((q4 >> 20u) & 15u) | ((((h4 >> 16u) >> sh_hi) & 1u) << 4u)),
            float(((q4 >> 28u) & 15u) | ((((h4 >> 24u) >> sh_hi) & 1u) << 4u)));
        float d_sl = d * float(sl), ndm_ml = -dm * float(ml);
        float d_sh = d * float(sh), ndm_mh = -dm * float(mh);
        uint kb = b * 256u + grp * 64u + in_g;
        #define GF_V16_Q5K_S(IDX, ACC) do { \
            if ((IDX) < m_cnt) { \
                device const float *xr = x + ulong(m0 + (IDX)) * p.K + kb; \
                float4 xlo = *(device const float4 *)(xr); \
                float4 xhi = *(device const float4 *)(xr + 32u); \
                float sxl = (xlo.x + xlo.y) + (xlo.z + xlo.w); \
                float sxh = (xhi.x + xhi.y) + (xhi.z + xhi.w); \
                (ACC) = fma(d_sl, dot(vlo, xlo), fma(ndm_ml, sxl, fma(d_sh, dot(vhi, xhi), fma(ndm_mh, sxh, (ACC))))); \
            } \
        } while (0)
        GF_V16_Q5K_S(0u, a0.x); GF_V16_Q5K_S(1u, a0.y); GF_V16_Q5K_S(2u, a0.z); GF_V16_Q5K_S(3u, a0.w);
        GF_V16_Q5K_S(4u, a1.x); GF_V16_Q5K_S(5u, a1.y); GF_V16_Q5K_S(6u, a1.z); GF_V16_Q5K_S(7u, a1.w);
        if (m_cnt > 8u) {
            GF_V16_Q5K_S(8u, a2.x);  GF_V16_Q5K_S(9u, a2.y);  GF_V16_Q5K_S(10u, a2.z); GF_V16_Q5K_S(11u, a2.w);
            GF_V16_Q5K_S(12u, a3.x); GF_V16_Q5K_S(13u, a3.y); GF_V16_Q5K_S(14u, a3.z); GF_V16_Q5K_S(15u, a3.w);
        }
        #undef GF_V16_Q5K_S
    }
    gf_v16_emit16(y, row, m0, m_cnt, p.N, lane, a0, a1, a2, a3);
}

/* 6C-2. Q4_0 & IQ4_NL BM=16 Verify (0-ULP == be_m_gemv_gguf_iq4nl_fast!) */
kernel void be_m_gguf_verify16_iq4nl(
    device const uint8_t *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant GfGemvP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 16u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(16u, p.M - m0), bpr = p.K >> 5u;
    bool is_nl = (p.bits != 0u);
    device const uint8_t *rb = w + ulong(row) * bpr * 18ul;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
    for (uint b = lane; b < bpr; b += 32u) {
        device const uint8_t *bp = rb + ulong(b) * 18ul;
        float sc = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
        uint w0 = gf_rd_u32(bp, 2u), w1 = gf_rd_u32(bp, 6u), w2 = gf_rd_u32(bp, 10u), w3 = gf_rd_u32(bp, 14u);
        float4 q0 = is_nl ? float4(kGfIq4Nl[w0&15u], kGfIq4Nl[(w0>>8u)&15u], kGfIq4Nl[(w0>>16u)&15u], kGfIq4Nl[(w0>>24u)&15u])
                          : float4(float(int(w0&15u)-8), float(int((w0>>8u)&15u)-8), float(int((w0>>16u)&15u)-8), float(int((w0>>24u)&15u)-8));
        float4 q1 = is_nl ? float4(kGfIq4Nl[w1&15u], kGfIq4Nl[(w1>>8u)&15u], kGfIq4Nl[(w1>>16u)&15u], kGfIq4Nl[(w1>>24u)&15u])
                          : float4(float(int(w1&15u)-8), float(int((w1>>8u)&15u)-8), float(int((w1>>16u)&15u)-8), float(int((w1>>24u)&15u)-8));
        float4 q2 = is_nl ? float4(kGfIq4Nl[w2&15u], kGfIq4Nl[(w2>>8u)&15u], kGfIq4Nl[(w2>>16u)&15u], kGfIq4Nl[(w2>>24u)&15u])
                          : float4(float(int(w2&15u)-8), float(int((w2>>8u)&15u)-8), float(int((w2>>16u)&15u)-8), float(int((w2>>24u)&15u)-8));
        float4 q3 = is_nl ? float4(kGfIq4Nl[w3&15u], kGfIq4Nl[(w3>>8u)&15u], kGfIq4Nl[(w3>>16u)&15u], kGfIq4Nl[(w3>>24u)&15u])
                          : float4(float(int(w3&15u)-8), float(int((w3>>8u)&15u)-8), float(int((w3>>16u)&15u)-8), float(int((w3>>24u)&15u)-8));
        float4 q4 = is_nl ? float4(kGfIq4Nl[(w0>>4u)&15u], kGfIq4Nl[(w0>>12u)&15u], kGfIq4Nl[(w0>>20u)&15u], kGfIq4Nl[(w0>>28u)&15u])
                          : float4(float(int((w0>>4u)&15u)-8), float(int((w0>>12u)&15u)-8), float(int((w0>>20u)&15u)-8), float(int((w0>>28u)&15u)-8));
        float4 q5 = is_nl ? float4(kGfIq4Nl[(w1>>4u)&15u], kGfIq4Nl[(w1>>12u)&15u], kGfIq4Nl[(w1>>20u)&15u], kGfIq4Nl[(w1>>28u)&15u])
                          : float4(float(int((w1>>4u)&15u)-8), float(int((w1>>12u)&15u)-8), float(int((w1>>20u)&15u)-8), float(int((w1>>28u)&15u)-8));
        float4 q6 = is_nl ? float4(kGfIq4Nl[(w2>>4u)&15u], kGfIq4Nl[(w2>>12u)&15u], kGfIq4Nl[(w2>>20u)&15u], kGfIq4Nl[(w2>>28u)&15u])
                          : float4(float(int((w2>>4u)&15u)-8), float(int((w2>>12u)&15u)-8), float(int((w2>>20u)&15u)-8), float(int((w2>>28u)&15u)-8));
        float4 q7 = is_nl ? float4(kGfIq4Nl[(w3>>4u)&15u], kGfIq4Nl[(w3>>12u)&15u], kGfIq4Nl[(w3>>20u)&15u], kGfIq4Nl[(w3>>28u)&15u])
                          : float4(float(int((w3>>4u)&15u)-8), float(int((w3>>12u)&15u)-8), float(int((w3>>20u)&15u)-8), float(int((w3>>28u)&15u)-8));
        #define GF_V16_IQ4_S(IDX, ACC) do { \
            if ((IDX) < m_cnt) { \
                device const float4 *x4 = (device const float4 *)(x + ulong(m0 + (IDX)) * p.K + b * 32u); \
                float dp = 0.0f; \
                dp += dot(q0, x4[0]); dp += dot(q1, x4[1]); dp += dot(q2, x4[2]); dp += dot(q3, x4[3]); \
                dp += dot(q4, x4[4]); dp += dot(q5, x4[5]); dp += dot(q6, x4[6]); dp += dot(q7, x4[7]); \
                (ACC) = fma(dp, sc, (ACC)); \
            } \
        } while (0)
        GF_V16_IQ4_S(0u, a0.x); GF_V16_IQ4_S(1u, a0.y); GF_V16_IQ4_S(2u, a0.z); GF_V16_IQ4_S(3u, a0.w);
        GF_V16_IQ4_S(4u, a1.x); GF_V16_IQ4_S(5u, a1.y); GF_V16_IQ4_S(6u, a1.z); GF_V16_IQ4_S(7u, a1.w);
        if (m_cnt > 8u) {
            GF_V16_IQ4_S(8u, a2.x);  GF_V16_IQ4_S(9u, a2.y);  GF_V16_IQ4_S(10u, a2.z); GF_V16_IQ4_S(11u, a2.w);
            GF_V16_IQ4_S(12u, a3.x); GF_V16_IQ4_S(13u, a3.y); GF_V16_IQ4_S(14u, a3.z); GF_V16_IQ4_S(15u, a3.w);
        }
        #undef GF_V16_IQ4_S
    }
    gf_v16_emit16(y, row, m0, m_cnt, p.N, lane, a0, a1, a2, a3);
}

/* 6C-3. Universal FC-Specialized BM=16 Verify for ALL Remaining 32/128/256-Elem GGUF Codecs!
 *   FC_DEQ_KIND in {3:Q4_1, 6:Q5_0, 7:Q5_1, 10:Q2_K, 11:Q3_K, 16:IQ2_XXS, 17:IQ2_XS,
 *                   18:IQ3_XXS, 19:IQ1_S, 21:IQ3_S, 22:IQ2_S, 29:IQ1_M, 34:TQ1_0,
 *                   35:TQ2_0, 39:MXFP4, 41:Q1_0}
 *   0-ULP bit-identical to each codec's M=1 be_m_gemv_gguf_*_fast kernel! */
kernel void be_m_gguf_verify16_univ(
    device const uint8_t *w [[buffer(0)]],
    device const GfIqGrids *iq_gr [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant GfGemvP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m0 = tgid.y * 16u;
    if (row >= p.N || m0 >= p.M) return;
    uint m_cnt = min(16u, p.M - m0);
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.bits;
    float4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);

    if (gt == 3u || gt == 6u || gt == 7u || gt == 39u) {
        uint bpr = p.K >> 5u;
        uint bsz = (gt == 3u) ? 20u : ((gt == 6u) ? 22u : ((gt == 7u) ? 24u : 17u));
        device const uint8_t *rb = w + ulong(row) * bpr * ulong(bsz);
        for (uint b = lane; b < bpr; b += 32u) {
            device const uint8_t *bp = rb + ulong(b) * ulong(bsz);
            float sc = (gt == 39u) ? gf_ue8m0(bp[0]) : gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            float mn = (gt == 3u || gt == 7u) ? gf_fp16(uint16_t(gf_rd_u16(bp, 2u))) : 0.0f;
            float4 q0, q1, q2, q3, q4, q5, q6, q7;
            if (gt == 39u) {
                uint qx = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u));
                uint qy = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u));
                uint qz = as_type<uint>(*(device const packed_uchar4 *)(bp + 9u));
                uint qw = as_type<uint>(*(device const packed_uchar4 *)(bp + 13u));
                q0 = gf_e2m1_lo4_to_f4(qx); q1 = gf_e2m1_lo4_to_f4(qy); q2 = gf_e2m1_lo4_to_f4(qz); q3 = gf_e2m1_lo4_to_f4(qw);
                q4 = gf_e2m1_hi4_to_f4(qx); q5 = gf_e2m1_hi4_to_f4(qy); q6 = gf_e2m1_hi4_to_f4(qz); q7 = gf_e2m1_hi4_to_f4(qw);
            } else if (gt == 3u) {
                uint w0 = gf_rd_u32(bp, 4u), w1 = gf_rd_u32(bp, 8u), w2 = gf_rd_u32(bp, 12u), w3 = gf_rd_u32(bp, 16u);
                q0 = float4(float(w0&15u), float((w0>>8u)&15u), float((w0>>16u)&15u), float((w0>>24u)&15u));
                q1 = float4(float(w1&15u), float((w1>>8u)&15u), float((w1>>16u)&15u), float((w1>>24u)&15u));
                q2 = float4(float(w2&15u), float((w2>>8u)&15u), float((w2>>16u)&15u), float((w2>>24u)&15u));
                q3 = float4(float(w3&15u), float((w3>>8u)&15u), float((w3>>16u)&15u), float((w3>>24u)&15u));
                q4 = float4(float((w0>>4u)&15u), float((w0>>12u)&15u), float((w0>>20u)&15u), float((w0>>28u)&15u));
                q5 = float4(float((w1>>4u)&15u), float((w1>>12u)&15u), float((w1>>20u)&15u), float((w1>>28u)&15u));
                q6 = float4(float((w2>>4u)&15u), float((w2>>12u)&15u), float((w2>>20u)&15u), float((w2>>28u)&15u));
                q7 = float4(float((w3>>4u)&15u), float((w3>>12u)&15u), float((w3>>20u)&15u), float((w3>>28u)&15u));
            } else {
                uint qh = gf_rd_u32(bp, (gt == 7u) ? 4u : 2u);
                uint qo = (gt == 7u) ? 8u : 6u;
                uint w0 = gf_rd_u32(bp, qo), w1 = gf_rd_u32(bp, qo+4u), w2 = gf_rd_u32(bp, qo+8u), w3 = gf_rd_u32(bp, qo+12u);
                q0 = float4(float((w0&15u)|(((qh>>0u)&1u)<<4u)), float(((w0>>8u)&15u)|(((qh>>1u)&1u)<<4u)), float(((w0>>16u)&15u)|(((qh>>2u)&1u)<<4u)), float(((w0>>24u)&15u)|(((qh>>3u)&1u)<<4u)));
                q1 = float4(float((w1&15u)|(((qh>>4u)&1u)<<4u)), float(((w1>>8u)&15u)|(((qh>>5u)&1u)<<4u)), float(((w1>>16u)&15u)|(((qh>>6u)&1u)<<4u)), float(((w1>>24u)&15u)|(((qh>>7u)&1u)<<4u)));
                q2 = float4(float((w2&15u)|(((qh>>8u)&1u)<<4u)), float(((w2>>8u)&15u)|(((qh>>9u)&1u)<<4u)), float(((w2>>16u)&15u)|(((qh>>10u)&1u)<<4u)), float(((w2>>24u)&15u)|(((qh>>11u)&1u)<<4u)));
                q3 = float4(float((w3&15u)|(((qh>>12u)&1u)<<4u)), float(((w3>>8u)&15u)|(((qh>>13u)&1u)<<4u)), float(((w3>>16u)&15u)|(((qh>>14u)&1u)<<4u)), float(((w3>>24u)&15u)|(((qh>>15u)&1u)<<4u)));
                q4 = float4(float(((w0>>4u)&15u)|(((qh>>16u)&1u)<<4u)), float(((w0>>12u)&15u)|(((qh>>17u)&1u)<<4u)), float(((w0>>20u)&15u)|(((qh>>18u)&1u)<<4u)), float(((w0>>28u)&15u)|(((qh>>19u)&1u)<<4u)));
                q5 = float4(float(((w1>>4u)&15u)|(((qh>>20u)&1u)<<4u)), float(((w1>>12u)&15u)|(((qh>>21u)&1u)<<4u)), float(((w1>>20u)&15u)|(((qh>>22u)&1u)<<4u)), float(((w1>>28u)&15u)|(((qh>>23u)&1u)<<4u)));
                q6 = float4(float(((w2>>4u)&15u)|(((qh>>24u)&1u)<<4u)), float(((w2>>12u)&15u)|(((qh>>25u)&1u)<<4u)), float(((w2>>20u)&15u)|(((qh>>26u)&1u)<<4u)), float(((w2>>28u)&15u)|(((qh>>27u)&1u)<<4u)));
                q7 = float4(float(((w3>>4u)&15u)|(((qh>>28u)&1u)<<4u)), float(((w3>>12u)&15u)|(((qh>>29u)&1u)<<4u)), float(((w3>>20u)&15u)|(((qh>>30u)&1u)<<4u)), float(((w3>>28u)&15u)|(((qh>>31u)&1u)<<4u)));
            }
            #define GF_V16_B32_S(IDX, ACC) do { \
                if ((IDX) < m_cnt) { \
                    device const float4 *x4 = (device const float4 *)(x + ulong(m0 + (IDX)) * p.K + b * 32u); \
                    float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3], x4v = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7]; \
                    float dp = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3) + dot(q4, x4v) + dot(q5, x5) + dot(q6, x6) + dot(q7, x7); \
                    if (gt == 39u) { (ACC) = fma(dp, sc, (ACC)); } \
                    else { \
                        float4 sx4 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7); \
                        float sx = (sx4.x + sx4.y) + (sx4.z + sx4.w); \
                        if (gt == 6u) (ACC) = fma(dp - 16.0f * sx, sc, (ACC)); \
                        else          (ACC) = fma(dp, sc, fma(sx, mn, (ACC))); \
                    } \
                } \
            } while (0)
            GF_V16_B32_S(0u, a0.x); GF_V16_B32_S(1u, a0.y); GF_V16_B32_S(2u, a0.z); GF_V16_B32_S(3u, a0.w);
            GF_V16_B32_S(4u, a1.x); GF_V16_B32_S(5u, a1.y); GF_V16_B32_S(6u, a1.z); GF_V16_B32_S(7u, a1.w);
            if (m_cnt > 8u) {
                GF_V16_B32_S(8u, a2.x);  GF_V16_B32_S(9u, a2.y);  GF_V16_B32_S(10u, a2.z); GF_V16_B32_S(11u, a2.w);
                GF_V16_B32_S(12u, a3.x); GF_V16_B32_S(13u, a3.y); GF_V16_B32_S(14u, a3.z); GF_V16_B32_S(15u, a3.w);
            }
            #undef GF_V16_B32_S
        }
    } else if (gt == 41u) {
        uint bpr = p.K >> 7u;
        device const uint8_t *rb = w + ulong(row) * bpr * 18ul;
        uint b_off = 2u + (lane >> 1u), nsh = (lane & 1u) * 4u;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * 18ul;
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
            uint nib = (uint(bp[b_off]) >> nsh) & 15u;
            uint xoff = b * 32u + lane;
            #define GF_V16_Q1_S(IDX, ACC) do { \
                if ((IDX) < m_cnt) { \
                    float4 xv = ((device const float4 *)(x + ulong(m0 + (IDX)) * p.K))[xoff]; \
                    float dp = (select(-xv.x, xv.x, (nib & 1u) != 0u) + select(-xv.y, xv.y, (nib & 2u) != 0u)) \
                             + (select(-xv.z, xv.z, (nib & 4u) != 0u) + select(-xv.w, xv.w, (nib & 8u) != 0u)); \
                    (ACC) = fma(d, dp, (ACC)); \
                } \
            } while (0)
            GF_V16_Q1_S(0u, a0.x); GF_V16_Q1_S(1u, a0.y); GF_V16_Q1_S(2u, a0.z); GF_V16_Q1_S(3u, a0.w);
            GF_V16_Q1_S(4u, a1.x); GF_V16_Q1_S(5u, a1.y); GF_V16_Q1_S(6u, a1.z); GF_V16_Q1_S(7u, a1.w);
            if (m_cnt > 8u) {
                GF_V16_Q1_S(8u, a2.x);  GF_V16_Q1_S(9u, a2.y);  GF_V16_Q1_S(10u, a2.z); GF_V16_Q1_S(11u, a2.w);
                GF_V16_Q1_S(12u, a3.x); GF_V16_Q1_S(13u, a3.y); GF_V16_Q1_S(14u, a3.z); GF_V16_Q1_S(15u, a3.w);
            }
            #undef GF_V16_Q1_S
        }
    } else if (gt == 10u || gt == 11u) {
        uint bpr = p.K >> 8u;
        uint bsz = (gt == 10u) ? 84u : 110u;
        device const uint8_t *rb = w + ulong(row) * bpr * ulong(bsz);
        uint g = lane >> 4u, s0 = ((lane >> 3u) & 1u) * 2u, l4 = (lane & 7u) * 4u;
        uint q_off = ((gt == 10u) ? 16u : 32u) + g * 32u + l4;
        uint qsh0 = 2u * s0, qsh1 = qsh0 + 2u, hsh0 = 4u * g + s0, hsh1 = hsh0 + 1u;
        uint sc_i0 = g * 8u + s0 * 2u + (l4 >> 4u), sc_i1 = sc_i0 + 2u;
        uint xoff0 = g * 32u + s0 * 8u + (lane & 7u);
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * ulong(bsz);
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, (gt == 10u) ? 80u : 108u)));
            float dm = (gt == 10u) ? gf_fp16(uint16_t(gf_rd_u16(bp, 82u))) : 0.0f;
            uint q4 = gf_rd_u32_p(bp, q_off);
            float s0f, s1f, m0f = 0.0f, m1f = 0.0f;
            float4 w0, w1;
            if (gt == 10u) {
                uint8_t scb0 = bp[sc_i0], scb1 = bp[sc_i1];
                s0f = float(scb0 & 15u); s1f = float(scb1 & 15u);
                m0f = float(scb0 >> 4u); m1f = float(scb1 >> 4u);
                w0 = float4(float((q4>>(0u+qsh0))&3u), float((q4>>(8u+qsh0))&3u), float((q4>>(16u+qsh0))&3u), float((q4>>(24u+qsh0))&3u));
                w1 = float4(float((q4>>(0u+qsh1))&3u), float((q4>>(8u+qsh1))&3u), float((q4>>(16u+qsh1))&3u), float((q4>>(24u+qsh1))&3u));
            } else {
                s0f = float(gf_q3k_sc(bp + 96u, sc_i0)); s1f = float(gf_q3k_sc(bp + 96u, sc_i1));
                uint hm4 = gf_rd_u32_p(bp, l4);
                w0 = float4(float(int((((q4>>(0u+qsh0))&3u)|((((hm4>>0u)>>hsh0)&1u)<<2u)))-4),
                            float(int((((q4>>(8u+qsh0))&3u)|((((hm4>>8u)>>hsh0)&1u)<<2u)))-4),
                            float(int((((q4>>(16u+qsh0))&3u)|((((hm4>>16u)>>hsh0)&1u)<<2u)))-4),
                            float(int((((q4>>(24u+qsh0))&3u)|((((hm4>>24u)>>hsh0)&1u)<<2u)))-4));
                w1 = float4(float(int((((q4>>(0u+qsh1))&3u)|((((hm4>>0u)>>hsh1)&1u)<<2u)))-4),
                            float(int((((q4>>(8u+qsh1))&3u)|((((hm4>>8u)>>hsh1)&1u)<<2u)))-4),
                            float(int((((q4>>(16u+qsh1))&3u)|((((hm4>>16u)>>hsh1)&1u)<<2u)))-4),
                            float(int((((q4>>(24u+qsh1))&3u)|((((hm4>>24u)>>hsh1)&1u)<<2u)))-4));
            }
            uint xb = b * 64u + xoff0;
            #define GF_V16_Q23K_S(IDX, ACC) do { \
                if ((IDX) < m_cnt) { \
                    device const float4 *x4 = (device const float4 *)(x + ulong(m0 + (IDX)) * p.K); \
                    float4 xv0 = x4[xb], xv1 = x4[xb + 8u]; \
                    if (gt == 10u) { \
                        float sx0 = (xv0.x + xv0.y) + (xv0.z + xv0.w), sx1 = (xv1.x + xv1.y) + (xv1.z + xv1.w); \
                        float sp = fma(s0f, dot(w0, xv0), s1f * dot(w1, xv1)); \
                        float sm = fma(m0f, sx0, m1f * sx1); \
                        (ACC) = fma(d, sp, fma(-dm, sm, (ACC))); \
                    } else { \
                        (ACC) = fma(d, fma(s0f, dot(w0, xv0), s1f * dot(w1, xv1)), (ACC)); \
                    } \
                } \
            } while (0)
            GF_V16_Q23K_S(0u, a0.x); GF_V16_Q23K_S(1u, a0.y); GF_V16_Q23K_S(2u, a0.z); GF_V16_Q23K_S(3u, a0.w);
            GF_V16_Q23K_S(4u, a1.x); GF_V16_Q23K_S(5u, a1.y); GF_V16_Q23K_S(6u, a1.z); GF_V16_Q23K_S(7u, a1.w);
            if (m_cnt > 8u) {
                GF_V16_Q23K_S(8u, a2.x);  GF_V16_Q23K_S(9u, a2.y);  GF_V16_Q23K_S(10u, a2.z); GF_V16_Q23K_S(11u, a2.w);
                GF_V16_Q23K_S(12u, a3.x); GF_V16_Q23K_S(13u, a3.y); GF_V16_Q23K_S(14u, a3.z); GF_V16_Q23K_S(15u, a3.w);
            }
            #undef GF_V16_Q23K_S
        }
    } else if (gt == 34u || gt == 35u) {
        uint bpr = p.K >> 8u;
        uint bsz = (gt == 34u) ? 54u : 66u;
        device const uint8_t *rb = w + ulong(row) * bpr * ulong(bsz);
        uint g4 = (lane & 7u) * 4u, ch0 = lane >> 3u;
        uint p3_ch0 = (ch0 == 0u) ? 1u : ((ch0 == 1u) ? 3u : ((ch0 == 2u) ? 9u : 27u));
        uint xoff2 = (lane < 8u) ? (32u + lane) : ((lane < 28u) ? (40u + (lane - 8u)) : (60u + (lane - 28u)));
        uint b2_off = (lane < 8u) ? (lane * 4u) : ((lane < 28u) ? (32u + ((lane - 8u) & 3u) * 4u) : 48u);
        uint p2_idx = (lane < 8u) ? 4u : ((lane < 28u) ? ((lane - 8u) >> 2u) : (lane - 28u));
        uint p3_ch2 = (p2_idx == 0u) ? 1u : ((p2_idx == 1u) ? 3u : ((p2_idx == 2u) ? 9u : ((p2_idx == 3u) ? 27u : 81u)));
        uint hh = lane >> 4u, sh_base = ((lane >> 3u) & 1u) * 4u, l4 = (lane & 7u) * 4u;
        uint xoff_tq2 = hh * 32u + ((lane >> 3u) & 1u) * 16u + (lane & 7u);
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * ulong(bsz);
            float d = gf_fp16(uint16_t(gf_rd_u16(bp, (gt == 34u) ? 52u : 64u)));
            float4 w0, w1;
            uint x0_i, x1_i;
            if (gt == 34u) {
                uint u0 = gf_rd_u32(bp, g4), u1 = gf_rd_u32(bp, b2_off);
                w0 = float4(float(int((3u*(((u0)&255u)*p3_ch0&255u))>>8u)-1), float(int((3u*((((u0)>>8u)&255u)*p3_ch0&255u))>>8u)-1),
                            float(int((3u*((((u0)>>16u)&255u)*p3_ch0&255u))>>8u)-1), float(int((3u*((((u0)>>24u)&255u)*p3_ch0&255u))>>8u)-1));
                w1 = float4(float(int((3u*(((u1)&255u)*p3_ch2&255u))>>8u)-1), float(int((3u*((((u1)>>8u)&255u)*p3_ch2&255u))>>8u)-1),
                            float(int((3u*((((u1)>>16u)&255u)*p3_ch2&255u))>>8u)-1), float(int((3u*((((u1)>>24u)&255u)*p3_ch2&255u))>>8u)-1));
                x0_i = b * 64u + ch0 * 8u + (lane & 7u); x1_i = b * 64u + xoff2;
            } else {
                uint q4 = gf_rd_u32(bp, hh * 32u + l4);
                w0 = float4(float(int(((q4>>(0u+sh_base))&3u))-1), float(int(((q4>>(8u+sh_base))&3u))-1),
                            float(int(((q4>>(16u+sh_base))&3u))-1), float(int(((q4>>(24u+sh_base))&3u))-1));
                w1 = float4(float(int(((q4>>(2u+sh_base))&3u))-1), float(int(((q4>>(10u+sh_base))&3u))-1),
                            float(int(((q4>>(18u+sh_base))&3u))-1), float(int(((q4>>(26u+sh_base))&3u))-1));
                x0_i = b * 64u + xoff_tq2; x1_i = x0_i + 8u;
            }
            #define GF_V16_TQ_S(IDX, ACC) do { \
                if ((IDX) < m_cnt) { \
                    device const float4 *x4 = (device const float4 *)(x + ulong(m0 + (IDX)) * p.K); \
                    (ACC) = fma(dot(w0, x4[x0_i]) + dot(w1, x4[x1_i]), d, (ACC)); \
                } \
            } while (0)
            GF_V16_TQ_S(0u, a0.x); GF_V16_TQ_S(1u, a0.y); GF_V16_TQ_S(2u, a0.z); GF_V16_TQ_S(3u, a0.w);
            GF_V16_TQ_S(4u, a1.x); GF_V16_TQ_S(5u, a1.y); GF_V16_TQ_S(6u, a1.z); GF_V16_TQ_S(7u, a1.w);
            if (m_cnt > 8u) {
                GF_V16_TQ_S(8u, a2.x);  GF_V16_TQ_S(9u, a2.y);  GF_V16_TQ_S(10u, a2.z); GF_V16_TQ_S(11u, a2.w);
                GF_V16_TQ_S(12u, a3.x); GF_V16_TQ_S(13u, a3.y); GF_V16_TQ_S(14u, a3.z); GF_V16_TQ_S(15u, a3.w);
            }
            #undef GF_V16_TQ_S
        }
    } else {
        /* IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ3_S(21), IQ2_S(22), IQ1_M(29) */
        uint bpr = p.K >> 8u;
        uint bsz = (gt == 16u) ? 66u : ((gt == 17u) ? 74u : ((gt == 18u) ? 98u : ((gt == 19u) ? 50u : ((gt == 21u) ? 110u : ((gt == 22u) ? 82u : 56u)))));
        device const uint8_t *rb = w + ulong(row) * bpr * ulong(bsz);
        uint ib32 = lane >> 2u, l8 = lane & 3u;
        for (uint b = 0u; b < bpr; ++b) {
            device const uint8_t *bp = rb + ulong(b) * ulong(bsz);
            float db = 0.0f, delta = 0.0f;
            float4 w0(0.0f), w1(0.0f);
            bool has_delta = (gt == 19u || gt == 29u);
            if (gt == 16u) {
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
                uint aux32 = gf_rd_u32(bp, 2u + ib32 * 8u + 4u);
                db = d * (0.5f + float(aux32 >> 28u)) * 0.25f;
                ulong g64 = iq_gr->iq2xxs[bp[2u + ib32 * 8u + l8]];
                uint sgn = gf_ksigns((aux32 >> (7u * l8)) & 127u);
                w0 = float4(float((g64>>0u)&255UL), float((g64>>8u)&255UL), float((g64>>16u)&255UL), float((g64>>24u)&255UL));
                w1 = float4(float((g64>>32u)&255UL), float((g64>>40u)&255UL), float((g64>>48u)&255UL), float((g64>>56u)&255UL));
                if (sgn & 1u) w0.x = -w0.x; if (sgn & 2u) w0.y = -w0.y; if (sgn & 4u) w0.z = -w0.z; if (sgn & 8u) w0.w = -w0.w;
                if (sgn & 16u) w1.x = -w1.x; if (sgn & 32u) w1.y = -w1.y; if (sgn & 64u) w1.z = -w1.z; if (sgn & 128u) w1.w = -w1.w;
            } else if (gt == 17u) {
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
                uint q = gf_rd_u16(bp, 2u + 8u * ib32 + 2u * l8);
                uint ls = (bp[66u + ib32] >> (4u * (l8 >> 1u))) & 15u;
                ulong g64 = iq_gr->iq2xs[q & 511u];
                uint sgn = gf_ksigns(q >> 9u);
                w0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn&1u, sgn&2u, sgn&4u, sgn&8u));
                w1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn&16u, sgn&32u, sgn&64u, sgn&128u));
                db = d * (0.25f * (0.5f + float(ls)));
            } else if (gt == 18u) {
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
                uint aux = gf_rd_u32(bp, 66u + ib32 * 4u);
                db = d * (0.5f * (0.5f + float(aux >> 28u)));
                uint g0 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u]];
                uint g1 = iq_gr->iq3xxs[bp[2u + ib32 * 8u + l8 * 2u + 1u]];
                uint sgn = gf_ksigns((aux >> (7u * l8)) & 127u);
                w0 = float4(float(g0&255u)*((sgn&1u)?-1.0f:1.0f), float((g0>>8u)&255u)*((sgn&2u)?-1.0f:1.0f), float((g0>>16u)&255u)*((sgn&4u)?-1.0f:1.0f), float(g0>>24u)*((sgn&8u)?-1.0f:1.0f));
                w1 = float4(float(g1&255u)*((sgn&16u)?-1.0f:1.0f), float((g1>>8u)&255u)*((sgn&32u)?-1.0f:1.0f), float((g1>>16u)&255u)*((sgn&64u)?-1.0f:1.0f), float(g1>>24u)*((sgn&128u)?-1.0f:1.0f));
            } else if (gt == 21u) {
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
                uint sc = (bp[106u + (ib32 >> 1u)] >> (4u * (ib32 & 1u))) & 15u;
                uint qh = bp[66u + ib32];
                uint q_off = 2u + 8u * ib32 + 2u * l8;
                uint g0 = iq_gr->iq3s[uint(bp[q_off]) | (((qh >> (2u * l8)) & 1u) << 8u)];
                uint g1 = iq_gr->iq3s[uint(bp[q_off + 1u]) | (((qh >> (2u * l8 + 1u)) & 1u) << 8u)];
                uint sgn = bp[74u + 4u * ib32 + l8];
                w0 = float4(as_type<uchar4>(g0)) * select(float4(1.0f), float4(-1.0f), bool4(sgn&1u, sgn&2u, sgn&4u, sgn&8u));
                w1 = float4(as_type<uchar4>(g1)) * select(float4(1.0f), float4(-1.0f), bool4(sgn&16u, sgn&32u, sgn&64u, sgn&128u));
                db = d * float(1u + 2u * sc);
            } else if (gt == 22u) {
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
                uint idx = uint(bp[2u + 4u * ib32 + l8]) | (((uint(bp[66u + ib32]) >> (2u * l8)) & 3u) << 8u);
                uint ls = (bp[74u + ib32] >> (4u * (l8 >> 1u))) & 15u;
                ulong g64 = iq_gr->iq2s[idx];
                uint sgn = bp[34u + 4u * ib32 + l8];
                w0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn&1u, sgn&2u, sgn&4u, sgn&8u));
                w1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn&16u, sgn&32u, sgn&64u, sgn&128u));
                db = d * (0.25f * (0.5f + float(ls)));
            } else if (gt == 19u) {
                float d = gf_fp16(uint16_t(gf_rd_u16(bp, 0u)));
                uint qh = gf_rd_u16(bp, 34u + 2u * ib32);
                uint idx = uint(bp[2u + 4u * ib32 + l8]) | (((qh >> (3u * l8)) & 7u) << 8u);
                db = d * float(2u * ((qh >> 12u) & 7u) + 1u);
                delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                ulong g64 = iq_gr->iq1s[idx];
                w0 = float4(as_type<char4>(uint(g64))); w1 = float4(as_type<char4>(uint(g64 >> 32u)));
            } else {
                ushort4 sv = *(device const packed_ushort4 *)(bp + 48u);
                float d = gf_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) | ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u)));
                uint sc_w = ib32 >> 1u;
                uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w)));
                uint qh = bp[32u + 2u * ib32 + (l8 >> 1u)];
                uint sh4 = 4u * (l8 & 1u);
                uint idx = uint(bp[4u * ib32 + l8]) | (((qh >> sh4) & 7u) << 8u);
                uint sc = (sw >> (6u * (ib32 & 1u) + 3u * (l8 >> 1u))) & 7u;
                db = d * float(2u * sc + 1u);
                delta = (qh & (8u << sh4)) ? -0.125f : 0.125f;
                ulong g64 = iq_gr->iq1s[idx];
                w0 = float4(as_type<char4>(uint(g64))); w1 = float4(as_type<char4>(uint(g64 >> 32u)));
            }
            uint xoff = b * 64u + ib32 * 8u + l8 * 2u;
            #define GF_V16_IQ_S(IDX, ACC) do { \
                if ((IDX) < m_cnt) { \
                    device const float4 *x4 = (device const float4 *)(x + ulong(m0 + (IDX)) * p.K); \
                    float4 xa = x4[xoff], xb = x4[xoff + 1u]; \
                    if (has_delta) { float4 s4 = xa + xb; float sx = (s4.x + s4.y) + (s4.z + s4.w); (ACC) = fma(db, fma(delta, sx, dot(w0, xa) + dot(w1, xb)), (ACC)); } \
                    else           { (ACC) = fma(db, dot(w0, xa) + dot(w1, xb), (ACC)); } \
                } \
            } while (0)
            GF_V16_IQ_S(0u, a0.x); GF_V16_IQ_S(1u, a0.y); GF_V16_IQ_S(2u, a0.z); GF_V16_IQ_S(3u, a0.w);
            GF_V16_IQ_S(4u, a1.x); GF_V16_IQ_S(5u, a1.y); GF_V16_IQ_S(6u, a1.z); GF_V16_IQ_S(7u, a1.w);
            if (m_cnt > 8u) {
                GF_V16_IQ_S(8u, a2.x);  GF_V16_IQ_S(9u, a2.y);  GF_V16_IQ_S(10u, a2.z); GF_V16_IQ_S(11u, a2.w);
                GF_V16_IQ_S(12u, a3.x); GF_V16_IQ_S(13u, a3.y); GF_V16_IQ_S(14u, a3.z); GF_V16_IQ_S(15u, a3.w);
            }
            #undef GF_V16_IQ_S
        }
    }
    gf_v16_emit16(y, row, m0, m_cnt, p.N, lane, a0, a1, a2, a3);
}

/* ============================================================================
 * Sprint 35A: GPU-Direct GGUF VRAM PLE Hash + Gather + Dequant (IQ4_NL/Q8_0/Q4_0/Q5_1/BF16/F16/F32)
 *   - Grid: (M * n_heads_tot, 1, 1), TG: (head_dim, 1, 1) (e.g. 128 threads/TG)
 *   - 8 B TG SRAM, 1 single barrier (ZERO loop reuse -> war-race-xray CLEAN!)
 *   - Exact BeQwen4PleHasher EOS-segmented 64-bit unsigned/signed hash parity!
 * ============================================================================ */
struct BePleGgufVramP {
    uint  M;
    uint  exec_mode;       /* 0=SEQ, 1=TREE, 2=BATCH, 3=ASYNC_HIST */
    uint  ngram_size;      /* 2..4 (3 for Qwen4) */
    uint  heads_per_ngram; /* 8 for Qwen4 */
    uint  n_heads_tot;     /* 16 for Qwen4 */
    uint  head_dim;        /* 128 for Qwen4 */
    uint  ple_dim;         /* 2048 for Qwen4 */
    uint  gguf_gt;         /* 20=IQ4_NL, 8=Q8_0, 2=Q4_0, 7=Q5_1, 30=BF16, 1=F16, 0=F32 */
    uint  row_bytes;       /* bytes per row in w_raw */
    uint  start_pos;
    int   eos_id;
    int   hist_prev1;
    int   hist_prev2;
    uint  unsigned_mode;   /* 1=GGUF unsigned %, 0=signed rem_euclid */
    float weight_scale;
    uint  max_rows_lo;     /* low 32 bits of shard row count (0=unchecked) */
};

constant static constexpr int8_t kPleGgufIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

kernel void be_m_ple_gguf_vram_hash_gather(
    device const int *toks [[buffer(0)]],
    device const int *tree_parent [[buffer(1)]],
    device const uint *slot_ids [[buffer(2)]],
    device const int *slot_hist4 [[buffer(3)]],
    device const long *mults [[buffer(4)]],
    device const long *sizes [[buffer(5)]],
    device const long *offsets [[buffer(6)]],
    device const uchar *w_raw [[buffer(7)]],
    device float *out_emb [[buffer(8)]],
    constant BePleGgufVramP &p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint m = tgid / p.n_heads_tot;
    uint h = tgid - m * p.n_heads_tot;
    if (m >= p.M || h >= p.n_heads_tot) return;

    threadgroup ulong sh_row[1];
    if (tid == 0u) {
        int t0 = p.eos_id, p1 = p.eos_id, p2 = p.eos_id, p3 = p.eos_id;
        if (p.exec_mode == 3u) {
            uint pos = p.start_pos + m;
            t0 = toks[pos];
            p1 = (pos >= 1u) ? toks[pos - 1u] : p.eos_id;
            p2 = (pos >= 2u) ? toks[pos - 2u] : p.eos_id;
            p3 = (pos >= 3u) ? toks[pos - 3u] : p.eos_id;
        } else if (p.exec_mode == 1u) {
            t0 = toks[m];
            int anc = tree_parent[m];
            uint past = 0u;
            int pv[3];
            for (uint s = 0u; s < 3u; ++s) {
                if (anc >= 0 && uint(anc) < p.M) {
                    pv[s] = toks[uint(anc)];
                    anc = tree_parent[uint(anc)];
                } else {
                    ++past;
                    pv[s] = (past == 1u) ? p.hist_prev1 : ((past == 2u) ? p.hist_prev2 : p.eos_id);
                }
            }
            p1 = pv[0]; p2 = pv[1]; p3 = pv[2];
        } else if (p.exec_mode == 2u) {
            uint sl = slot_ids[m];
            device const int *sh = slot_hist4 + ulong(sl) * 4ul;
            t0 = toks[m]; p1 = sh[2]; p2 = sh[1]; p3 = sh[0];
        } else {
            t0 = toks[m];
            p1 = (m >= 1u) ? toks[m - 1u] : p.hist_prev1;
            p2 = (m >= 2u) ? toks[m - 2u] : ((m == 1u) ? p.hist_prev1 : p.hist_prev2);
            p3 = (m >= 3u) ? toks[m - 3u] : ((m == 2u) ? p.hist_prev1 : ((m == 1u) ? p.hist_prev2 : p.eos_id));
        }

        int sh[4];
        sh[0] = t0;
        bool hit_eos = false;
        if (p1 == p.eos_id) hit_eos = true;
        sh[1] = hit_eos ? p.eos_id : p1;
        if (p2 == p.eos_id) hit_eos = true;
        sh[2] = hit_eos ? p.eos_id : p2;
        if (p3 == p.eos_id) hit_eos = true;
        sh[3] = hit_eos ? p.eos_id : p3;

        uint ord = (h / p.heads_per_ngram) + 1u;
        ulong mixed = ulong(long(sh[0])) * ulong(mults[0]);
        for (uint k = 1u; k <= ord && k < p.ngram_size && k < 4u; ++k) {
            mixed ^= ulong(long(sh[k])) * ulong(mults[k]);
        }
        long sz = sizes[h];
        ulong slot = 0ul;
        if (sz > 0L) {
            if (p.unsigned_mode != 0u) {
                slot = mixed % ulong(sz);
            } else {
                long r = long(mixed) % sz;
                if (r < 0L) r += sz;
                slot = ulong(r);
            }
        }
        sh_row[0] = slot + ulong(offsets[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong row = sh_row[0];
    device const uchar *rp = w_raw + row * ulong(p.row_bytes);
    device float *dst = out_emb + ulong(m) * p.ple_dim + ulong(h) * p.head_dim;

    for (uint d = tid; d < p.head_dim; d += 128u) {
        float val = 0.0f;
        if (p.gguf_gt == 20u) {
            /* IQ4_NL: 18 B / 32 elems (fp16 d + 16 nib bytes) */
            uint blk = d >> 5u;
            uint loc = d & 31u;
            device const uchar *bp = rp + ulong(blk) * 18ul;
            float sc = float(as_type<half>(ushort(uint(bp[0]) | (uint(bp[1]) << 8u))));
            uchar qb = bp[2u + (loc & 15u)];
            uint nib = (loc < 16u) ? (qb & 15u) : (qb >> 4u);
            val = float(kPleGgufIq4Nl[nib]) * sc;
        } else if (p.gguf_gt == 8u) {
            /* Q8_0: 34 B / 32 elems */
            uint blk = d >> 5u;
            uint loc = d & 31u;
            device const uchar *bp = rp + ulong(blk) * 34ul;
            float sc = float(as_type<half>(ushort(uint(bp[0]) | (uint(bp[1]) << 8u))));
            val = float(as_type<char>(bp[2u + loc])) * sc;
        } else if (p.gguf_gt == 2u) {
            /* Q4_0: 18 B / 32 elems */
            uint blk = d >> 5u;
            uint loc = d & 31u;
            device const uchar *bp = rp + ulong(blk) * 18ul;
            float sc = float(as_type<half>(ushort(uint(bp[0]) | (uint(bp[1]) << 8u))));
            uchar qb = bp[2u + (loc & 15u)];
            int q = int((loc < 16u) ? (qb & 15u) : (qb >> 4u)) - 8;
            val = float(q) * sc;
        } else if (p.gguf_gt == 7u) {
            /* Q5_1: 24 B / 32 elems */
            uint blk = d >> 5u;
            uint loc = d & 31u;
            device const uchar *bp = rp + ulong(blk) * 24ul;
            float sc = float(as_type<half>(ushort(uint(bp[0]) | (uint(bp[1]) << 8u))));
            float mn = float(as_type<half>(ushort(uint(bp[2]) | (uint(bp[3]) << 8u))));
            uint qh = uint(bp[4]) | (uint(bp[5]) << 8u) | (uint(bp[6]) << 16u) | (uint(bp[7]) << 24u);
            uchar qb = bp[8u + (loc & 15u)];
            uint q4 = (loc < 16u) ? (qb & 15u) : (qb >> 4u);
            uint q5 = q4 | (((qh >> loc) & 1u) << 4u);
            val = fma(float(q5), sc, mn);
        } else if (p.gguf_gt == 30u) {
            ushort raw = ushort(uint(rp[d * 2u]) | (uint(rp[d * 2u + 1u]) << 8u));
            val = as_type<float>(uint(raw) << 16u);
        } else if (p.gguf_gt == 1u) {
            ushort raw = ushort(uint(rp[d * 2u]) | (uint(rp[d * 2u + 1u]) << 8u));
            val = float(as_type<half>(raw));
        } else {
            val = ((device const float *)rp)[d];
        }
        dst[d] = val * p.weight_scale;
    }
}
)MSL";

/* ============================================================================
 * PART 7: Apple M5 Metal 4.0 NAX Single-Pass Grouped-3D GGUF MoE Prefill
 *   - Zero DRAM weight materialization (on-the-fly GGUF -> TG half dequant!)
 *   - Zero activation pre-quantization pass (reads FP32 x/act directly into TG half!)
 *   - 2x2 SG hardware 32x32x32 matmul2d<execution_simdgroup> -> 9,216 B TG SRAM (<= 10.9 KiB),
 *     0 bank conflicts (+4 half / +8 B padded stride=36), 0 user alloca spills, MaxT=1024!
 *   - Function-constant specialized via FC_DEQ_KIND (canonical ggml_type) with runtime p.gt fallback.
 *   - Supports ALL 21 GGUF block formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K,
 *     Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, TQ1_0, TQ2_0.
 * ============================================================================ */
static const char *kMetalGgufFp4NaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint FC_DEQ_KIND [[function_constant(0)]];

struct GfNaxIqGrids {
    ulong iq2xxs[256];
    ulong iq2xs[512];
    ulong iq2s[1024];
    ulong iq1s[2048];
    uint  iq3xxs[256];
    uint  iq3s[512];
};

struct GfNaxMoeGrpP {
    uint tk;
    uint N;
    uint K;
    uint gt;
    uint bsz_row;
    uint ak;
};

constant int8_t kGfNaxIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline uint gf_nax_ksigns(uint v7) { return v7 | ((uint(popcount(v7)) & 1u) << 7u); }
inline float gf_nax_fp16(uint16_t u) { return float(as_type<half>(u)); }
inline float gf_nax_ue8m0(uint8_t e) {
    if (e == 255u) return 0.0f;
    return (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23u);
}
inline half4 gf_nax_e2m1_nib4_to_half4(uint nib4_u32) {
    ushort4 b = ushort4(ushort(nib4_u32 & 0xFu), ushort((nib4_u32 >> 8u) & 0xFu),
                        ushort((nib4_u32 >> 16u) & 0xFu), ushort((nib4_u32 >> 24u) & 0xFu));
    ushort4 h = ((b & 0x0008u) << 12u) | ((b & 0x0007u) << 9u);
    return as_type<half4>(h) * half4(16384.0h);
}
inline uint gf_nax_rd_u16(device const uint8_t *p, uint o) { return uint(p[o]) | (uint(p[o + 1u]) << 8u); }
inline uint gf_nax_rd_u32(device const uint8_t *p, uint o) {
    return uint(p[o]) | (uint(p[o + 1u]) << 8u) | (uint(p[o + 2u]) << 16u) | (uint(p[o + 3u]) << 24u);
}
__attribute__((always_inline)) inline uint2 gf_nax_q4k_sc2(device const uint8_t *sc, uint idx) {
    if (idx < 4u) return uint2(sc[idx] & 63u, sc[idx + 4u] & 63u);
    return uint2((sc[idx + 4u] & 15u) | ((sc[idx - 4u] >> 6u) << 4u),
                 (sc[idx + 4u] >> 4u) | ((sc[idx] >> 6u) << 4u));
}
inline void gf_nax_q4k_sc(device const uint8_t *sc, uint idx, thread uint &s_out, thread uint &m_out) {
    uint2 r = gf_nax_q4k_sc2(sc, idx);
    s_out = r.x; m_out = r.y;
}
inline float gf_nax_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float gf_nax_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float inner = clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
        return 0.5f * g * (1.0f + metal::precise::tanh(inner)) * u;
    }
    if (ak == 2u) {
        float gc = min(g, 10.0f);
        return (gc * gf_nax_sigmoid(gc)) * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 3u) {
        float sg = min(g * gf_nax_sigmoid(g), 10.0f);
        return sg * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 4u) {
        float gc = min(g, 20.0f);
        return (gc * gf_nax_sigmoid(gc)) * clamp(u, -20.0f, 20.0f);
    }
    if (ak == 5u) { /* gpt-oss */
        float gc = min(g, 7.0f);
        return (gc * gf_nax_sigmoid(1.702f * gc)) * (clamp(u, -7.0f, 7.0f) + 1.0f);
    }
    if (ak == 6u) { /* Gated ReLU^2 */
        float r = max(g, 0.0f);
        return (r * r) * u;
    }
    if (ak == 7u) return min(g * gf_nax_sigmoid(g), 4.0f) * clamp(u, -4.0f, 4.0f);
    return (g * gf_nax_sigmoid(g)) * u;
}

inline float gf_nax_tq1_elem(device const uint8_t *bp, uint i, float d) {
    uint byte_v, pw;
    if (i < 160u)      { byte_v = bp[i & 31u]; pw = i >> 5u; }
    else if (i < 240u) { uint r = i - 160u; byte_v = bp[32u + (r & 15u)]; pw = r >> 4u; }
    else               { uint r = i - 240u; byte_v = bp[48u + (r & 3u)]; pw = r >> 2u; }
    uint p3 = (pw == 0u) ? 1u : ((pw == 1u) ? 3u : ((pw == 2u) ? 9u : ((pw == 3u) ? 27u : 81u)));
    return float(int((3u * ((byte_v * p3) & 255u)) >> 8u) - 1) * d;
}

__attribute__((always_inline)) inline void gf_nax_deq16_gguf_row_to_tg(
    uint gt,
    device const uint8_t *row_ptr,
    device const GfNaxIqGrids *iq_gr,
    uint k0,
    uint h16,
    threadgroup half4 *dw)
{
    if (gt == 12u) {
        /* Q4_K (144 B / 256 weights, 16B-aligned uint4 load) */
        uint b = k0 >> 8u, sub32 = (k0 & 255u) >> 5u;
        uint grp = sub32 >> 1u, hi32 = sub32 & 1u;
        device const uint8_t *bp = row_ptr + ulong(b) * 144ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        uint sc6, mn6; gf_nax_q4k_sc(bp + 4u, sub32, sc6, mn6);
        float sc = d * float(sc6), mn = -dm * float(mn6);
        uint4 q16 = *(device const uint4 *)(bp + 16u + grp * 32u + h16 * 16u);
        #define GF_NX_Q4K_DW(W, IDX) do { \
            float4 qv = (hi32 == 0u) \
                ? float4(float((W) & 15u), float(((W) >> 8u) & 15u), float(((W) >> 16u) & 15u), float(((W) >> 24u) & 15u)) \
                : float4(float(((W) >> 4u) & 15u), float(((W) >> 12u) & 15u), float(((W) >> 20u) & 15u), float(((W) >> 28u) & 15u)); \
            dw[(IDX)] = half4(clamp(fma(qv, sc, mn), -65504.0f, 65504.0f)); \
        } while (0)
        GF_NX_Q4K_DW(q16.x, 0u); GF_NX_Q4K_DW(q16.y, 1u);
        GF_NX_Q4K_DW(q16.z, 2u); GF_NX_Q4K_DW(q16.w, 3u);
        #undef GF_NX_Q4K_DW
    } else if (gt == 13u) {
        /* Q5_K (176 B / 256 weights, 16B-aligned uint4 loads) */
        uint b = k0 >> 8u, in_b = k0 & 255u;
        uint grp = in_b >> 6u, hi = (in_b >> 5u) & 1u;
        device const uint8_t *bp = row_ptr + ulong(b) * 176ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        uint sc_u, mn_u; gf_nax_q4k_sc(bp + 4u, grp * 2u + hi, sc_u, mn_u);
        float ds = d * float(sc_u), dmn = -dm * float(mn_u);
        uint hb_sh = grp * 2u + hi;
        uint nib_sh = hi * 4u;
        uint4 qh16 = *(device const uint4 *)(bp + 16u + h16 * 16u);
        uint4 qs16 = *(device const uint4 *)(bp + 48u + grp * 32u + h16 * 16u);
        #define GF_NX_Q5K_DW(QSW, QHW, IDX) do { \
            float4 qv = float4( \
                float((((QSW) >> (0u  + nib_sh)) & 15u) | ((((QHW) >> (0u  + hb_sh)) & 1u) << 4u)), \
                float((((QSW) >> (8u  + nib_sh)) & 15u) | ((((QHW) >> (8u  + hb_sh)) & 1u) << 4u)), \
                float((((QSW) >> (16u + nib_sh)) & 15u) | ((((QHW) >> (16u + hb_sh)) & 1u) << 4u)), \
                float((((QSW) >> (24u + nib_sh)) & 15u) | ((((QHW) >> (24u + hb_sh)) & 1u) << 4u))); \
            dw[(IDX)] = half4(clamp(fma(qv, ds, dmn), -65504.0f, 65504.0f)); \
        } while (0)
        GF_NX_Q5K_DW(qs16.x, qh16.x, 0u); GF_NX_Q5K_DW(qs16.y, qh16.y, 1u);
        GF_NX_Q5K_DW(qs16.z, qh16.z, 2u); GF_NX_Q5K_DW(qs16.w, qh16.w, 3u);
        #undef GF_NX_Q5K_DW
    } else if (gt == 14u) {
        /* Q6_K (210 B / 256 weights) */
        uint b = k0 >> 8u, r256 = k0 & 255u;
        uint hh = r256 >> 7u, sub = (r256 & 127u) >> 5u;
        device const uint8_t *bp = row_ptr + ulong(b) * 210ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 208u)));
        float sc = d * float(((device const int8_t *)(bp + 192u))[hh * 8u + sub * 2u + h16]);
        uint ql_off = hh * 64u + ((sub & 1u) * 32u) + h16 * 16u;
        uint qh_off = 128u + hh * 32u + h16 * 16u;
        uint ql_sh = (sub >= 2u) ? 4u : 0u;
        uint qh_sh = sub * 2u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint l4 = j * 4u;
            uint ql4 = gf_nax_rd_u32(bp, ql_off + l4);
            uint qh4 = gf_nax_rd_u32(bp, qh_off + l4);
            float4 fv = float4(
                float(int((((ql4 >>  0u) >> ql_sh) & 15u) | ((((qh4 >>  0u) >> qh_sh) & 3u) << 4u)) - 32),
                float(int((((ql4 >>  8u) >> ql_sh) & 15u) | ((((qh4 >>  8u) >> qh_sh) & 3u) << 4u)) - 32),
                float(int((((ql4 >> 16u) >> ql_sh) & 15u) | ((((qh4 >> 16u) >> qh_sh) & 3u) << 4u)) - 32),
                float(int((((ql4 >> 24u) >> ql_sh) & 15u) | ((((qh4 >> 24u) >> qh_sh) & 3u) << 4u)) - 32));
            dw[j] = half4(clamp(fv * sc, -65504.0f, 65504.0f));
        }
    } else if (gt == 2u || gt == 20u) {
        /* Q4_0 (2) & IQ4_NL (20), 18 B / 32 weights */
        bool is_nl = (gt == 20u);
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 18ul;
        float sc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_nax_rd_u32(bp, 2u + j * 4u);
            uint q0 = (h16 == 0u) ? (q4 & 15u) : ((q4 >> 4u) & 15u);
            uint q1 = (h16 == 0u) ? ((q4 >> 8u) & 15u) : ((q4 >> 12u) & 15u);
            uint q2 = (h16 == 0u) ? ((q4 >> 16u) & 15u) : ((q4 >> 20u) & 15u);
            uint q3 = (h16 == 0u) ? ((q4 >> 24u) & 15u) : ((q4 >> 28u) & 15u);
            float4 fv = is_nl
                ? float4(float(kGfNaxIq4Nl[q0]), float(kGfNaxIq4Nl[q1]), float(kGfNaxIq4Nl[q2]), float(kGfNaxIq4Nl[q3]))
                : float4(float(int(q0) - 8), float(int(q1) - 8), float(int(q2) - 8), float(int(q3) - 8));
            dw[j] = half4(clamp(fv * sc, -65504.0f, 65504.0f));
        }
    } else if (gt == 8u) {
        /* Q8_0 (34 B / 32 weights) */
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 34ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        device const int8_t *qs = (device const int8_t *)(bp + 2u + h16 * 16u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint base = j * 4u;
            dw[j] = half4(clamp(float4(qs[base], qs[base + 1u], qs[base + 2u], qs[base + 3u]) * d, -65504.0f, 65504.0f));
        }
    } else if (gt == 10u) {
        /* Q2_K (84 B / 256 weights) */
        uint b = k0 >> 8u, in_b = k0 & 255u;
        uint g = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = row_ptr + ulong(b) * 84ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 80u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 82u)));
        uint8_t scb = bp[g * 8u + s * 2u + h16];
        float ds = d * float(scb & 15u), dmn = -dm * float(scb >> 4u);
        uint qoff = 16u + g * 32u + h16 * 16u;
        uint sh = 2u * s;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_nax_rd_u32(bp, qoff + j * 4u);
            float4 qv = float4(
                float((q4 >> (0u  + sh)) & 3u), float((q4 >> (8u  + sh)) & 3u),
                float((q4 >> (16u + sh)) & 3u), float((q4 >> (24u + sh)) & 3u));
            dw[j] = half4(clamp(fma(qv, ds, dmn), -65504.0f, 65504.0f));
        }
    } else if (gt == 11u) {
        /* Q3_K (110 B / 256 weights) */
        uint b = k0 >> 8u, in_b = k0 & 255u;
        uint g = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = row_ptr + ulong(b) * 110ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 108u)));
        device const uint8_t *sc12 = bp + 96u;
        uint is = g * 8u + s * 2u + h16;
        uint low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
        uint hi2 = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
        float ds = d * float(int(low4 | (hi2 << 4u)) - 32);
        uint off16 = h16 * 16u;
        uint hb_sh = 4u * g + s;
        uint q_sh = 2u * s;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint l4 = j * 4u;
            uint qhw = gf_nax_rd_u32(bp, off16 + l4);
            uint qsw = gf_nax_rd_u32(bp, 32u + g * 32u + off16 + l4);
            float4 qv = float4(
                float(int(((qsw >> (0u  + q_sh)) & 3u) | ((((qhw >> (0u  + hb_sh)) & 1u) << 2u))) - 4),
                float(int(((qsw >> (8u  + q_sh)) & 3u) | ((((qhw >> (8u  + hb_sh)) & 1u) << 2u))) - 4),
                float(int(((qsw >> (16u + q_sh)) & 3u) | ((((qhw >> (16u + hb_sh)) & 1u) << 2u))) - 4),
                float(int(((qsw >> (24u + q_sh)) & 3u) | ((((qhw >> (24u + hb_sh)) & 1u) << 2u))) - 4));
            dw[j] = half4(clamp(qv * ds, -65504.0f, 65504.0f));
        }
    } else if (gt == 23u) {
        /* IQ4_XS (136 B / 256 weights) */
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        device const uint8_t *bp = row_ptr + ulong(b) * 136ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint h = gf_nax_rd_u16(bp, 2u);
        uint sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((h >> (2u * g)) & 3u) << 4u);
        float ds = d * float(int(sc) - 32);
        uint qoff = 8u + 16u * g;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_nax_rd_u32(bp, qoff + j * 4u);
            float4 fv = (h16 == 0u)
                ? float4(float(kGfNaxIq4Nl[q4 & 15u]), float(kGfNaxIq4Nl[(q4 >> 8u) & 15u]),
                         float(kGfNaxIq4Nl[(q4 >> 16u) & 15u]), float(kGfNaxIq4Nl[(q4 >> 24u) & 15u]))
                : float4(float(kGfNaxIq4Nl[(q4 >> 4u) & 15u]), float(kGfNaxIq4Nl[(q4 >> 12u) & 15u]),
                         float(kGfNaxIq4Nl[(q4 >> 20u) & 15u]), float(kGfNaxIq4Nl[(q4 >> 28u) & 15u]));
            dw[j] = half4(clamp(fv * ds, -65504.0f, 65504.0f));
        }
    } else if (gt == 21u || gt == 18u) {
        /* IQ3_S (110 B / 256) & IQ3_XXS (98 B / 256) */
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        bool is_3s = (gt == 21u);
        device const uint8_t *bp = row_ptr + ulong(b) * (is_3s ? 110ul : 98ul);
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint aux = is_3s ? 0u : gf_nax_rd_u32(bp, 66u + 4u * g);
        float db = is_3s
            ? (d * float(1u + 2u * ((bp[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u)))
            : (d * (0.5f * (0.5f + float(aux >> 28u))));
        uint qh = is_3s ? bp[66u + g] : 0u;
        #pragma clang loop unroll(full)
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint l = h16 * 2u + p2;
            uint g0, g1, sgn;
            if (is_3s) {
                uint i0 = uint(bp[2u + 8u * g + 2u * l])      | (((qh >> (2u * l)) & 1u) << 8u);
                uint i1 = uint(bp[2u + 8u * g + 2u * l + 1u]) | (((qh >> (2u * l + 1u)) & 1u) << 8u);
                g0 = iq_gr->iq3s[i0]; g1 = iq_gr->iq3s[i1];
                sgn = bp[74u + 4u * g + l];
            } else {
                g0 = iq_gr->iq3xxs[bp[2u + 8u * g + 2u * l]];
                g1 = iq_gr->iq3xxs[bp[2u + 8u * g + 2u * l + 1u]];
                sgn = gf_nax_ksigns((aux >> (7u * l)) & 127u);
            }
            float4 v0 = float4(as_type<uchar4>(g0)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
            float4 v1 = float4(as_type<uchar4>(g1)) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
            dw[p2 * 2u + 0u] = half4(clamp(v0 * db, -65504.0f, 65504.0f));
            dw[p2 * 2u + 1u] = half4(clamp(v1 * db, -65504.0f, 65504.0f));
        }
    } else if (gt == 3u) {
        /* Q4_1 (20 B / 32 weights) */
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 20ul;
        float sc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float mn = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_nax_rd_u32(bp, 4u + j * 4u);
            float4 fv = (h16 == 0u)
                ? float4(float(q4 & 15u), float((q4 >> 8u) & 15u), float((q4 >> 16u) & 15u), float((q4 >> 24u) & 15u))
                : float4(float((q4 >> 4u) & 15u), float((q4 >> 12u) & 15u), float((q4 >> 20u) & 15u), float((q4 >> 28u) & 15u));
            dw[j] = half4(clamp(fma(fv, float4(sc), float4(mn)), -65504.0f, 65504.0f));
        }
    } else if (gt == 6u || gt == 7u) {
        /* Q5_0 (22 B / 32) & Q5_1 (24 B / 32) */
        bool is_51 = (gt == 7u);
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * (is_51 ? 24ul : 22ul);
        float sc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float mn = is_51 ? gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u))) : (-16.0f * sc);
        uint qh = gf_nax_rd_u32(bp, is_51 ? 4u : 2u) >> (h16 * 16u);
        uint qoff = is_51 ? 8u : 6u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint q4 = gf_nax_rd_u32(bp, qoff + j * 4u);
            uint hb = (qh >> (j * 4u));
            uint b0 = (h16 == 0u) ? (q4 & 15u) : ((q4 >> 4u) & 15u);
            uint b1 = (h16 == 0u) ? ((q4 >> 8u) & 15u) : ((q4 >> 12u) & 15u);
            uint b2 = (h16 == 0u) ? ((q4 >> 16u) & 15u) : ((q4 >> 20u) & 15u);
            uint b3 = (h16 == 0u) ? ((q4 >> 24u) & 15u) : ((q4 >> 28u) & 15u);
            float4 fv = float4(float(b0 | (((hb >> 0u) & 1u) << 4u)),
                               float(b1 | (((hb >> 1u) & 1u) << 4u)),
                               float(b2 | (((hb >> 2u) & 1u) << 4u)),
                               float(b3 | (((hb >> 3u) & 1u) << 4u)));
            dw[j] = half4(clamp(fma(fv, float4(sc), float4(mn)), -65504.0f, 65504.0f));
        }
    } else if (gt == 16u || gt == 17u || gt == 22u) {
        /* IQ2_XXS (66 B), IQ2_XS (74 B), IQ2_S (82 B) / 256 */
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        uint bsz = (gt == 16u) ? 66u : ((gt == 17u) ? 74u : 82u);
        device const uint8_t *bp = row_ptr + ulong(b) * ulong(bsz);
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint aux = (gt == 16u) ? gf_nax_rd_u32(bp, 6u + 8u * g) : 0u;
        uint ls = (gt == 16u) ? (aux >> 28u)
                              : (((gt == 17u) ? bp[66u + g] : bp[74u + g]) >> (4u * h16)) & 15u;
        float db = d * (0.25f * (0.5f + float(ls)));
        #pragma clang loop unroll(full)
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint l = h16 * 2u + p2;
            ulong g64 = 0UL; uint sgn = 0u;
            if (gt == 16u) {
                g64 = iq_gr->iq2xxs[bp[2u + 8u * g + l]];
                sgn = gf_nax_ksigns((aux >> (7u * l)) & 127u);
            } else if (gt == 17u) {
                uint q = gf_nax_rd_u16(bp, 2u + 8u * g + 2u * l);
                g64 = iq_gr->iq2xs[q & 511u];
                sgn = gf_nax_ksigns(q >> 9u);
            } else {
                uint idx = uint(bp[2u + 4u * g + l]) | (((uint(bp[66u + g]) >> (2u * l)) & 3u) << 8u);
                g64 = iq_gr->iq2s[idx];
                sgn = bp[34u + 4u * g + l];
            }
            float4 v0 = float4(as_type<uchar4>(uint(g64))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
            float4 v1 = float4(as_type<uchar4>(uint(g64 >> 32u))) * select(float4(1.0f), float4(-1.0f), bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
            dw[p2 * 2u + 0u] = half4(clamp(v0 * db, -65504.0f, 65504.0f));
            dw[p2 * 2u + 1u] = half4(clamp(v1 * db, -65504.0f, 65504.0f));
        }
    } else if (gt == 19u || gt == 29u) {
        /* IQ1_S (50 B) & IQ1_M (56 B) / 256 */
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        bool is_1m = (gt == 29u);
        device const uint8_t *bp = row_ptr + ulong(b) * (is_1m ? 56ul : 50ul);
        float d = 0.0f, db = 0.0f; uint qh16 = 0u;
        if (is_1m) {
            ushort4 sv = *(device const packed_ushort4 *)(bp + 48u);
            d = gf_nax_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) |
                                     ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u)));
            uint sc_w = g >> 1u;
            uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w)));
            uint sc = (sw >> (6u * (g & 1u) + 3u * h16)) & 7u;
            db = d * float(2u * sc + 1u);
            qh16 = bp[32u + 2u * g + h16];
        } else {
            d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
            qh16 = gf_nax_rd_u16(bp, 34u + 2u * g);
            db = d * float(2u * ((qh16 >> 12u) & 7u) + 1u);
        }
        #pragma clang loop unroll(full)
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint l = h16 * 2u + p2;
            uint idx; float delta;
            if (is_1m) {
                uint sh4 = 4u * p2;
                idx = uint(bp[4u * g + l]) | (((qh16 >> sh4) & 7u) << 8u);
                delta = (qh16 & (8u << sh4)) ? -0.125f : 0.125f;
            } else {
                idx = uint(bp[2u + 4u * g + l]) | (((qh16 >> (3u * l)) & 7u) << 8u);
                delta = (qh16 & 0x8000u) ? -0.125f : 0.125f;
            }
            ulong g64 = iq_gr->iq1s[idx];
            float4 v0 = (float4(as_type<char4>(uint(g64))) + delta) * db;
            float4 v1 = (float4(as_type<char4>(uint(g64 >> 32u))) + delta) * db;
            dw[p2 * 2u + 0u] = half4(clamp(v0, -65504.0f, 65504.0f));
            dw[p2 * 2u + 1u] = half4(clamp(v1, -65504.0f, 65504.0f));
        }
    } else if (gt == 35u) {
        /* TQ2_0 (66 B / 256) */
        uint b = k0 >> 8u, in_b = k0 & 255u;
        uint hh = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = row_ptr + ulong(b) * 66ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 64u)));
        device const uint8_t *qsp = bp + hh * 32u + h16 * 16u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint base = j * 4u;
            float4 fv = float4(
                float(int((qsp[base + 0u] >> (2u * s)) & 3u) - 1),
                float(int((qsp[base + 1u] >> (2u * s)) & 3u) - 1),
                float(int((qsp[base + 2u] >> (2u * s)) & 3u) - 1),
                float(int((qsp[base + 3u] >> (2u * s)) & 3u) - 1));
            dw[j] = half4(clamp(fv * d, -65504.0f, 65504.0f));
        }
    } else if (gt == 34u) {
        /* TQ1_0 (54 B / 256) */
        uint b = k0 >> 8u, in_b = (k0 & 255u) + h16 * 16u;
        device const uint8_t *bp = row_ptr + ulong(b) * 54ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 52u)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint i0 = in_b + j * 4u;
            dw[j] = half4(clamp(float4(gf_nax_tq1_elem(bp, i0, d), gf_nax_tq1_elem(bp, i0 + 1u, d),
                                       gf_nax_tq1_elem(bp, i0 + 2u, d), gf_nax_tq1_elem(bp, i0 + 3u, d)), -65504.0f, 65504.0f));
        }
    } else if (gt == 39u) {
        /* GGUF MXFP4 (17 B / 32 weights, branchless E2M1) */
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 17ul;
        float sc = gf_nax_ue8m0(bp[0]);
        uint sh = h16 * 4u;
        dw[0] = half4(clamp(float4(gf_nax_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 1u))  >> sh)) * sc, -65504.0f, 65504.0f));
        dw[1] = half4(clamp(float4(gf_nax_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 5u))  >> sh)) * sc, -65504.0f, 65504.0f));
        dw[2] = half4(clamp(float4(gf_nax_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 9u))  >> sh)) * sc, -65504.0f, 65504.0f));
        dw[3] = half4(clamp(float4(gf_nax_e2m1_nib4_to_half4(as_type<uint>(*(device const packed_uchar4 *)(bp + 13u)) >> sh)) * sc, -65504.0f, 65504.0f));
    } else if (gt == 41u) {
        /* GGUF Q1_0 (18 B / 128 weights) */
        device const uint8_t *bp = row_ptr + ulong(k0 >> 7u) * 18ul;
        half dh = as_type<half>(uint16_t(gf_nax_rd_u16(bp, 0u)));
        half ndh = -dh;
        uint byte_off = 2u + (((k0 & 127u) + h16 * 16u) >> 3u);
        uint b0 = bp[byte_off], b1 = bp[byte_off + 1u];
        dw[0] = half4((b0 & 1u) ? dh : ndh, (b0 & 2u) ? dh : ndh, (b0 & 4u) ? dh : ndh, (b0 & 8u) ? dh : ndh);
        dw[1] = half4((b0 & 16u) ? dh : ndh, (b0 & 32u) ? dh : ndh, (b0 & 64u) ? dh : ndh, (b0 & 128u) ? dh : ndh);
        dw[2] = half4((b1 & 1u) ? dh : ndh, (b1 & 2u) ? dh : ndh, (b1 & 4u) ? dh : ndh, (b1 & 8u) ? dh : ndh);
        dw[3] = half4((b1 & 16u) ? dh : ndh, (b1 & 32u) ? dh : ndh, (b1 & 64u) ? dh : ndh, (b1 & 128u) ? dh : ndh);
    } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
    }
}

/* M5 NAX Grouped-3D GGUF MoE Fused Gate+Up+Act (BM=64, 64 packed Gate+Up rows = 32 out cols, BK=32, 9,216 B TG!) */
kernel void be_m5_moe_gu_gguf_bm64_nax(
    device const uint8_t *gw [[buffer(0)]],
    device const uint8_t *uw [[buffer(1)]],
    device const GfNaxIqGrids *iq_gr [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const uint *sorted_tok_ids [[buffer(4)]],
    device const uint4 *tile_table [[buffer(5)]],
    device const uint *total_tiles [[buffer(6)]],
    device float *act [[buffer(7)]],
    constant GfNaxMoeGrpP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sBuf[128 * 36] __attribute__((aligned(16))); /* 9,216 B <= 10,922 B, 0 BC! */
    threadgroup half *sX = sBuf;
    threadgroup half *sW = sBuf + 64u * 36u;

    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 64u);
    if (rc == 0u) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;

    uint xr = sg * 16u + (lane & 15u), xh = (lane >> 4u) * 16u;
    uint tok = (xr < rc) ? (sorted_tok_ids[row0 + xr] / p.tk) : 0u;
    device const float *xrow = x + ulong(tok) * p.K;

    uint is_up = sg >> 1u;
    uint lr32 = (sg & 1u) * 16u + (lane & 15u);
    uint h16 = lane >> 4u;
    uint gr = n0 + lr32;
    bool vr = (gr < p.N);
    ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
    device const uint8_t *wrow = ((is_up == 0u) ? gw : uw) + erow * ulong(p.bsz_row);
    threadgroup half4 *dx = (threadgroup half4 *)(sX + xr * 36u + xh);
    threadgroup half4 *dw = (threadgroup half4 *)(sW + (is_up * 32u + lr32) * 36u + h16 * 16u);

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 32, 32>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 32>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint r_base = sg_m * 32u, w_base = sg_n * 32u;
    bool sg_act = (r_base < rc);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (xr < rc) {
            device const float4 *xp = (device const float4 *)(xrow + k0 + xh);
            dx[0] = half4(clamp(xp[0], -65504.0f, 65504.0f));
            dx[1] = half4(clamp(xp[1], -65504.0f, 65504.0f));
            dx[2] = half4(clamp(xp[2], -65504.0f, 65504.0f));
            dx[3] = half4(clamp(xp[3], -65504.0f, 65504.0f));
        } else {
            dx[0] = half4(0.0h); dx[1] = half4(0.0h); dx[2] = half4(0.0h); dx[3] = half4(0.0h);
        }
        if (vr) gf_nax_deq16_gguf_row_to_tg(gt, wrow, iq_gr, k0, h16, dw);
        else { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            a_ten tA(sX + r_base * 36u, a_ext(), array<int, 2>{1, 36});
            b_ten tB(sW + w_base * 36u, b_ext(), array<int, 2>{1, 36});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sOut = (threadgroup float *)sBuf; /* 2,304 floats >= 2 x 32 x 32 = 2,048 floats */
    using out_ten = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>;
    uint npass = (rc > 32u) ? 2u : 1u;
    for (uint pass = 0u; pass < npass; ++pass) {
        if (sg_m == pass) {
            out_ten tO(sOut + sg_n * 1024u, extents<int, 32, 32>(), array<int, 2>{1, 32});
            ct.store(tO);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_base = pass * 32u;
        uint h_rows = min(32u, rc - h_base);
        for (uint idx = tid; idx < h_rows * 32u; idx += 128u) {
            uint r = idx >> 5u, c = idx & 31u;
            if (n0 + c < p.N) {
                act[ulong(row0 + h_base + r) * p.N + n0 + c] = gf_nax_act_mul(sOut[idx], sOut[1024u + idx], p.ak);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* M5 NAX Grouped-3D GGUF MoE Down Projection (BM=64, BN=64, BK=32, 2x2 SG 32x32x32, 9,216 B TG!) */
kernel void be_m5_moe_dn_gguf_bm64_nax(
    device const uint8_t *w [[buffer(0)]],
    device const GfNaxIqGrids *iq_gr [[buffer(1)]],
    device const float *act [[buffer(2)]],
    device const uint4 *tile_table [[buffer(3)]],
    device const uint *total_tiles [[buffer(4)]],
    device float *sdn [[buffer(5)]],
    constant GfNaxMoeGrpP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    threadgroup half sX[64 * 36] __attribute__((aligned(16))); /* 4,608 B */
    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B -> 9,216 B <= 10,922 B, 0 BC! */

    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 64u);
    if (rc == 0u) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;

    uint xr = sg * 16u + (lane & 15u), xh = (lane >> 4u) * 16u;
    device const float *xrow = act + ulong(row0 + xr) * p.K;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    bool vr = (gr < p.N);
    device const uint8_t *wrow = w + (ulong(eid) * p.N + (vr ? gr : 0u)) * ulong(p.bsz_row);
    threadgroup half4 *dx = (threadgroup half4 *)(sX + xr * 36u + xh);
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = extents<int, 32, 32>; using a_ten = tensor<threadgroup half, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 32>; using b_ten = tensor<threadgroup half, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint r_base = sg_m * 32u, c_base = sg_n * 32u;
    bool sg_act = (r_base < rc) && (n0 + c_base < p.N);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (xr < rc) {
            device const float4 *xp = (device const float4 *)(xrow + k0 + xh);
            dx[0] = half4(clamp(xp[0], -65504.0f, 65504.0f));
            dx[1] = half4(clamp(xp[1], -65504.0f, 65504.0f));
            dx[2] = half4(clamp(xp[2], -65504.0f, 65504.0f));
            dx[3] = half4(clamp(xp[3], -65504.0f, 65504.0f));
        } else {
            dx[0] = half4(0.0h); dx[1] = half4(0.0h); dx[2] = half4(0.0h); dx[3] = half4(0.0h);
        }
        if (vr) gf_nax_deq16_gguf_row_to_tg(gt, wrow, iq_gr, k0, h16, dw);
        else { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            a_ten tA(sX + r_base * 36u, a_ext(), array<int, 2>{1, 36});
            b_ten tB(sW + c_base * 36u, b_ext(), array<int, 2>{1, 36});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_act) {
        uint cols = min(32u, p.N - (n0 + c_base));
        uint srows = min(32u, rc - r_base);
        using out_ten = tensor<device float, dextents<int, 2>, tensor_inline>;
        out_ten tO(sdn + ulong(row0 + r_base) * p.N + n0 + c_base, dextents<int, 2>(int(cols), int(srows)), array<int, 2>{1, int(p.N)});
        ct.store(tO);
    }
}

/* ============================================================================
 * PART 7B (Wave 29E): 1-Pass Zero-b_nax_w GGUF INT8 NAX Prefill + Grouped-3D MoE
 *   - Eliminates 2-pass `enc_deq_row_i8 -> b_nax_w` DRAM weight round-trip across
 *     ALL 23 quantized GGUF types (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
 *     Q2_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S,
 *     IQ1_M, TQ1_0, TQ2_0, MXFP4, Q1_0)!
 *   - Full-K INT8 NAX (BM=64/128 x BN=64 x BK=64, 10.25 KiB TG, 1 barrier/64-K,
 *     4-outlier KL-gated exact FP32 epilogue) -> beats 110+ INT8 TOPS roofline!
 *   - G32 INT8 NAX (BM=64/128 x BN=64 x BK=64, 13.0 KiB TG, 1 barrier/64-K, exact
 *     int8 weight decode for 19/23 codecs, SwiGLU-safe down_proj & M=17..127)!
 *   - Grouped-3D GGUF MoE INT8 NAX (BM=64, Gate+Up packed 32+32=64 rows, inline
 *     register activation + direct act_xq/act_xmeta output -> ZERO act_f32 write!)
 * ============================================================================ */
struct GfNaxQuantP { uint M; uint K; uint outlier_gate; uint _pad; };
struct GfNaxDenseP { uint M; uint N; uint K; uint gt; uint bsz_row; uint flags; };
struct GgufXMeta32 { float scale; short qsum_lo; short qsum_hi; };
struct GfBlkMeta32 { float wsc; float blo; float bhi; };
struct GfNaxMoeGatherP { uint tot_slots; uint tk; uint K; uint _pad; };

constant int8_t kGfNaxE2M1x2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

inline bool gf_nax_is_finite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}
inline float gf_nax_nan_f32() { return as_type<float>(0x7FC00000u); }
inline short2 gf_nax_frag_coord(uint lane) {
    short qid = short(lane >> 2u);
    short fm  = (qid & 4) | short((lane >> 1u) & 3u);
    short fn  = ((qid & 2) | short(lane & 1u)) * 4;
    return short2(fn, fm);
}
inline uint gf_nax_f4_to_i8x4(float4 v, float inv_sc) {
    float4 q = clamp(rint(v * inv_sc), float4(-127.0f), float4(127.0f));
    return as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
}
inline uint gf_nax_f4_to_i8x4_off(float4 v, float sc, float off) {
    float4 q = clamp(rint(fma(v, sc, off)), float4(-127.0f), float4(127.0f));
    return as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
}
inline int gf_nax_q3k_sc(device const uint8_t *sc12, uint is) {
    uint low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
    uint hi2  = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
    return int(low4 | (hi2 << 4u)) - 32;
}
inline int8_t gf_nax_tq1_trit(device const uint8_t *bp, uint i) {
    uint byte_v, pw;
    if (i < 160u)      { byte_v = bp[i & 31u]; pw = i >> 5u; }
    else if (i < 240u) { uint r = i - 160u; byte_v = bp[32u + (r & 15u)]; pw = r >> 4u; }
    else               { uint r = i - 240u; byte_v = bp[48u + (r & 3u)]; pw = r >> 2u; }
    uint p3 = (pw == 0u) ? 1u : ((pw == 1u) ? 3u : ((pw == 2u) ? 9u : ((pw == 3u) ? 27u : 81u)));
    return int8_t(int((3u * ((byte_v * p3) & 255u)) >> 8u) - 1);
}

/* 7B-1. Per-row 4-outlier KL-gated INT8 activation quantizer (128t/row, 128 B GOLD TG, L1/L2 cached!) */
kernel void be_m5_gguf_quant_x_row_kl(
    device const float *x [[buffer(0)]],
    device int8_t *xq [[buffer(1)]],
    device float *xsc [[buffer(2)]],
    device uint16_t *out_col [[buffer(3)]],
    device float *out_val [[buffer(4)]],
    constant GfNaxQuantP &p [[buffer(5)]],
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
        lfin &= uint(gf_nax_is_finite(v.x) && gf_nax_is_finite(v.y) && gf_nax_is_finite(v.z) && gf_nax_is_finite(v.w));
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
    float sm = lmax;
    float s1 = simd_shuffle_xor(sm, ushort(1)); sm = max(sm, s1);
    float s2 = simd_shuffle_xor(sm, ushort(2)); sm = max(sm, s2);
    float s4 = simd_shuffle_xor(sm, ushort(4)); sm = max(sm, s4);
    float s8 = simd_shuffle_xor(sm, ushort(8)); sm = max(sm, s8);
    float s16 = simd_shuffle_xor(sm, ushort(16)); sm = max(sm, s16);
    uint fu = lfin;
    uint f1 = simd_shuffle_xor(fu, ushort(1)); fu &= f1;
    uint f2 = simd_shuffle_xor(fu, ushort(2)); fu &= f2;
    uint f4 = simd_shuffle_xor(fu, ushort(4)); fu &= f4;
    uint f8 = simd_shuffle_xor(fu, ushort(8)); fu &= f8;
    uint f16 = simd_shuffle_xor(fu, ushort(16)); fu &= f16;
    uint sc_l = do_og ? simd_min((lmax == sm) ? lcol : 0xFFFFFFFFu) : 0u;
    float ss_l = do_og ? simd_sum(lsum) : 0.0f;
    if (lane == 0u) { sg_max[sg] = sm; sg_fin[sg] = fu; sg_col[sg] = sc_l; sg_sum[sg] = ss_l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool all_fin = (sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3]) != 0u;
    float qmax = sg_max[0]; uint qcol0 = sg_col[0];
    if (sg_max[1] > qmax) { qmax = sg_max[1]; qcol0 = sg_col[1]; }
    if (sg_max[2] > qmax) { qmax = sg_max[2]; qcol0 = sg_col[2]; }
    if (sg_max[3] > qmax) { qmax = sg_max[3]; qcol0 = sg_col[3]; }
    float mean_abs = do_og ? ((sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]) / float(max(1u, p.K))) : 0.0f;

    uint oc0 = 0xFFFFu, oc1 = 0xFFFFu, oc2 = 0xFFFFu, oc3 = 0xFFFFu;
    float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;
    if (do_og && all_fin && qmax > 12.0f * mean_abs && qmax > 0.0f) {
        oc0 = qcol0; ov0 = xr[oc0];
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
            float p1 = simd_shuffle_xor(sm2, ushort(1)); sm2 = max(sm2, p1);
            float p2 = simd_shuffle_xor(sm2, ushort(2)); sm2 = max(sm2, p2);
            float p4 = simd_shuffle_xor(sm2, ushort(4)); sm2 = max(sm2, p4);
            float p8 = simd_shuffle_xor(sm2, ushort(8)); sm2 = max(sm2, p8);
            float p16 = simd_shuffle_xor(sm2, ushort(16)); sm2 = max(sm2, p16);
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
    float sc_out = all_fin ? (qmax * (1.0f / 127.0f)) : gf_nax_nan_f32();
    for (uint c4 = tid; c4 < k4; c4 += 128u) {
        uint c = c4 << 2u;
        float4 v = float4(*(device const packed_float4 *)(xr + c));
        if (do_og) {
            if ((c + 0u == oc0) || (c + 0u == oc1) || (c + 0u == oc2) || (c + 0u == oc3)) v.x = 0.0f;
            if ((c + 1u == oc0) || (c + 1u == oc1) || (c + 1u == oc2) || (c + 1u == oc3)) v.y = 0.0f;
            if ((c + 2u == oc0) || (c + 2u == oc1) || (c + 2u == oc2) || (c + 2u == oc3)) v.z = 0.0f;
            if ((c + 3u == oc0) || (c + 3u == oc1) || (c + 3u == oc2) || (c + 3u == oc3)) v.w = 0.0f;
        }
        *(device packed_char4 *)(qr + c) = as_type<char4>(all_fin ? gf_nax_f4_to_i8x4(v * pre, inv) : 0u);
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

/* 7B-2. Per-32-group INT8 activation quantizer (0 B TG, writes xq[M,K] + 8B GgufXMeta32[M, K/32]) */
kernel void be_m5_gguf_quant_x_g32(
    device const float *x [[buffer(0)]],
    device int8_t *xq [[buffer(1)]],
    device GgufXMeta32 *xmeta [[buffer(2)]],
    constant GfNaxQuantP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint g = tgid.x * 4u + sg, row = tgid.y;
    uint groups = p.K >> 5u;
    if (g >= groups || row >= p.M) return;
    ulong base = ulong(row) * p.K + ulong(g) * 32ul;
    float v = x[base + lane];
    uint fu = uint(gf_nax_is_finite(v));
    uint f1 = simd_shuffle_xor(fu, ushort(1)); fu &= f1;
    uint f2 = simd_shuffle_xor(fu, ushort(2)); fu &= f2;
    uint f4 = simd_shuffle_xor(fu, ushort(4)); fu &= f4;
    uint f8 = simd_shuffle_xor(fu, ushort(8)); fu &= f8;
    uint f16 = simd_shuffle_xor(fu, ushort(16)); fu &= f16;
    bool all_fin = (fu != 0u);
    float am = fabs(v);
    float a1 = simd_shuffle_xor(am, ushort(1)); am = max(am, a1);
    float a2 = simd_shuffle_xor(am, ushort(2)); am = max(am, a2);
    float a4 = simd_shuffle_xor(am, ushort(4)); am = max(am, a4);
    float a8 = simd_shuffle_xor(am, ushort(8)); am = max(am, a8);
    float a16 = simd_shuffle_xor(am, ushort(16)); am = max(am, a16);
    float pre = (all_fin && am > 0.0f) ? ((am <= 1e-30f) ? 0x1p64f : ((am >= 1e30f) ? 0x1p-64f : 1.0f)) : 1.0f;
    float am_s = am * pre;
    float inv = (all_fin && am_s > 0.0f) ? (127.0f / am_s) : 0.0f;
    int qi = all_fin ? int(clamp(rint((v * pre) * inv), -127.0f, 127.0f)) : 0;
    xq[base + lane] = int8_t(qi);
    int qlo = simd_sum((lane < 16u) ? qi : 0);
    int qhi = simd_sum((lane >= 16u) ? qi : 0);
    if (lane == 0u) {
        xmeta[ulong(row) * groups + g] = all_fin
            ? GgufXMeta32{ am * (1.0f / 127.0f), short(qlo), short(qhi) }
            : GgufXMeta32{ gf_nax_nan_f32(), short(0), short(0) };
    }
}

/* 7B-3. Grouped-3D MoE Gather + Quantize-G32 (gathers x[sorted_tok_ids[s]/tk] -> contiguous sorted_xq!) */
kernel void be_m5_moe_gather_quant_x_g32(
    device const float *x [[buffer(0)]],
    device const uint *sorted_tok_ids [[buffer(1)]],
    device int8_t *sorted_xq [[buffer(2)]],
    device GgufXMeta32 *sorted_xmeta [[buffer(3)]],
    constant GfNaxMoeGatherP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint g = tgid.x * 4u + sg, slot = tgid.y;
    uint groups = p.K >> 5u;
    if (g >= groups || slot >= p.tot_slots) return;
    uint tok = sorted_tok_ids[slot] / p.tk;
    float v = x[ulong(tok) * p.K + ulong(g) * 32ul + lane];
    uint fu = uint(gf_nax_is_finite(v));
    uint f1 = simd_shuffle_xor(fu, ushort(1)); fu &= f1;
    uint f2 = simd_shuffle_xor(fu, ushort(2)); fu &= f2;
    uint f4 = simd_shuffle_xor(fu, ushort(4)); fu &= f4;
    uint f8 = simd_shuffle_xor(fu, ushort(8)); fu &= f8;
    uint f16 = simd_shuffle_xor(fu, ushort(16)); fu &= f16;
    bool all_fin = (fu != 0u);
    float am = fabs(v);
    float a1 = simd_shuffle_xor(am, ushort(1)); am = max(am, a1);
    float a2 = simd_shuffle_xor(am, ushort(2)); am = max(am, a2);
    float a4 = simd_shuffle_xor(am, ushort(4)); am = max(am, a4);
    float a8 = simd_shuffle_xor(am, ushort(8)); am = max(am, a8);
    float a16 = simd_shuffle_xor(am, ushort(16)); am = max(am, a16);
    float pre = (all_fin && am > 0.0f) ? ((am <= 1e-30f) ? 0x1p64f : ((am >= 1e30f) ? 0x1p-64f : 1.0f)) : 1.0f;
    float am_s = am * pre;
    float inv = (all_fin && am_s > 0.0f) ? (127.0f / am_s) : 0.0f;
    int qi = all_fin ? int(clamp(rint((v * pre) * inv), -127.0f, 127.0f)) : 0;
    sorted_xq[ulong(slot) * p.K + ulong(g) * 32ul + lane] = int8_t(qi);
    int qlo = simd_sum((lane < 16u) ? qi : 0);
    int qhi = simd_sum((lane >= 16u) ? qi : 0);
    if (lane == 0u) {
        sorted_xmeta[ulong(slot) * groups + g] = all_fin
            ? GgufXMeta32{ am * (1.0f / 127.0f), short(qlo), short(qhi) }
            : GgufXMeta32{ gf_nax_nan_f32(), short(0), short(0) };
    }
}

/* Exact single-weight dequantizer across ALL 23 quantized GGUF types (used ONLY on rare 4-outlier channels!) */
inline float gf_nax_deq_single_elem(uint gt, device const uint8_t *row, device const GfNaxIqGrids *iq_gr, uint k) {
    if (gt == 2u || gt == 20u) {
        device const uint8_t *bp = row + ulong(k >> 5u) * 18ul;
        float sc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint l = k & 31u; uint qb = bp[2u + (l & 15u)];
        uint q = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        return sc * ((gt == 20u) ? float(kGfNaxIq4Nl[q]) : float(int(q) - 8));
    }
    if (gt == 3u) {
        device const uint8_t *bp = row + ulong(k >> 5u) * 20ul;
        float sc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float mn = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        uint l = k & 31u; uint qb = bp[4u + (l & 15u)];
        uint q = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        return fma(float(q), sc, mn);
    }
    if (gt == 6u || gt == 7u) {
        bool is51 = (gt == 7u);
        device const uint8_t *bp = row + ulong(k >> 5u) * (is51 ? 24ul : 22ul);
        float sc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float mn = is51 ? gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u))) : (-16.0f * sc);
        uint qh = gf_nax_rd_u32(bp, is51 ? 4u : 2u);
        uint l = k & 31u; uint qb = bp[(is51 ? 8u : 6u) + (l & 15u)];
        uint lo = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        return fma(float(lo | (((qh >> l) & 1u) << 4u)), sc, mn);
    }
    if (gt == 8u) {
        device const uint8_t *bp = row + ulong(k >> 5u) * 34ul;
        return gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u))) * float(int8_t(bp[2u + (k & 31u)]));
    }
    if (gt == 10u) {
        device const uint8_t *bp = row + ulong(k >> 8u) * 84ul;
        uint r = k & 255u, g = r >> 7u, s = (r >> 5u) & 3u, l = r & 31u;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 80u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 82u)));
        uint8_t scb = bp[g * 8u + s * 2u + (l >> 4u)];
        uint q = (bp[16u + g * 32u + l] >> (2u * s)) & 3u;
        return fma(d * float(scb & 15u), float(q), -dm * float(scb >> 4u));
    }
    if (gt == 11u) {
        device const uint8_t *bp = row + ulong(k >> 8u) * 110ul;
        uint r = k & 255u, g = r >> 7u, s = (r >> 5u) & 3u, l = r & 31u;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 108u)));
        int sc = gf_nax_q3k_sc(bp + 96u, g * 8u + s * 2u + (l >> 4u));
        uint qlo = (bp[32u + g * 32u + l] >> (2u * s)) & 3u;
        uint qhi = (bp[l] >> (4u * g + s)) & 1u;
        return d * float(sc) * float(int(qlo | (qhi << 2u)) - 4);
    }
    if (gt == 12u) {
        device const uint8_t *bp = row + ulong(k >> 8u) * 144ul;
        uint r = k & 255u, grp = r >> 6u, hi = (r >> 5u) & 1u, l = r & 31u;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        uint2 sm = gf_nax_q4k_sc2(bp + 4u, grp * 2u + hi);
        uint qb = bp[16u + grp * 32u + l];
        uint q = (hi == 0u) ? (qb & 15u) : (qb >> 4u);
        return fma(d * float(sm.x), float(q), -dm * float(sm.y));
    }
    if (gt == 13u) {
        device const uint8_t *bp = row + ulong(k >> 8u) * 176ul;
        uint r = k & 255u, grp = r >> 6u, hi = (r >> 5u) & 1u, l = r & 31u;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        uint2 sm = gf_nax_q4k_sc2(bp + 4u, grp * 2u + hi);
        uint qb = bp[48u + grp * 32u + l];
        uint lo = (hi == 0u) ? (qb & 15u) : (qb >> 4u);
        uint hb = (bp[16u + l] >> (grp * 2u + hi)) & 1u;
        return fma(d * float(sm.x), float(lo | (hb << 4u)), -dm * float(sm.y));
    }
    if (gt == 14u) {
        device const uint8_t *bp = row + ulong(k >> 8u) * 210ul;
        uint r = k & 255u, hh = r >> 7u, sub = (r & 127u) >> 5u, l = r & 31u;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 208u)));
        uint ql = bp[hh * 64u + ((sub & 1u) * 32u) + l];
        uint qh = bp[128u + hh * 32u + l];
        int q6 = int(((ql >> ((sub >= 2u) ? 4u : 0u)) & 15u) | (((qh >> (sub * 2u)) & 3u) << 4u)) - 32;
        int8_t sc = int8_t(bp[192u + hh * 8u + sub * 2u + (l >> 4u)]);
        return d * float(sc) * float(q6);
    }
    if (gt == 23u) {
        device const uint8_t *bp = row + ulong(k >> 8u) * 136ul;
        uint r = k & 255u, g = r >> 5u;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint sh = gf_nax_rd_u16(bp, 2u);
        uint sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4u);
        uint q = (bp[8u + 16u * g + (r & 15u)] >> (4u * ((r & 31u) >> 4u))) & 15u;
        return d * float(int(sc) - 32) * float(kGfNaxIq4Nl[q]);
    }
    if (gt == 39u) {
        device const uint8_t *bp = row + ulong(k >> 5u) * 17ul;
        uint l = k & 31u; uint qb = bp[1u + (l & 15u)];
        uint q = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        return (0.5f * gf_nax_ue8m0(bp[0])) * float(kGfNaxE2M1x2[q]);
    }
    if (gt == 34u) {
        device const uint8_t *bp = row + ulong(k >> 8u) * 54ul;
        return float(gf_nax_tq1_trit(bp, k & 255u)) * gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 52u)));
    }
    if (gt == 35u) {
        device const uint8_t *bp = row + ulong(k >> 8u) * 66ul;
        uint r = k & 255u;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 64u)));
        uint q = (bp[32u * (r >> 7u) + (r & 31u)] >> (2u * ((r & 127u) >> 5u))) & 3u;
        return float(int(q) - 1) * d;
    }
    if (gt == 41u) {
        device const uint8_t *bp = row + ulong(k >> 7u) * 18ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint r = k & 127u;
        return (((bp[2u + (r >> 3u)] >> (r & 7u)) & 1u) != 0u) ? d : -d;
    }
    if (gt == 16u || gt == 17u || gt == 18u || gt == 19u || gt == 21u || gt == 22u || gt == 29u) {
        uint r = k & 255u, g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        uint bsz = (gt == 16u) ? 66u : ((gt == 17u) ? 74u : ((gt == 18u) ? 98u : ((gt == 19u) ? 50u : ((gt == 21u) ? 110u : ((gt == 22u) ? 82u : 56u)))));
        device const uint8_t *bp = row + ulong(k >> 8u) * ulong(bsz);
        if (gt == 21u) {
            float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
            uint sc = (bp[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u;
            uint qh = bp[66u + g];
            uint idx = uint(bp[2u + 8u * g + 2u * l + (j >> 2u)]) | (((qh >> (2u * l + (j >> 2u))) & 1u) << 8u);
            uint mag = (iq_gr->iq3s[idx] >> (8u * (j & 3u))) & 255u;
            float sgn = ((bp[74u + 4u * g + l] >> j) & 1u) ? -1.0f : 1.0f;
            return d * float(1u + 2u * sc) * float(mag) * sgn;
        }
        if (gt == 18u) {
            float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
            uint aux = gf_nax_rd_u32(bp, 66u + 4u * g);
            uint sgn_b = gf_nax_ksigns((aux >> (7u * l)) & 127u);
            uint mag = (iq_gr->iq3xxs[bp[2u + 8u * g + 2u * l + (j >> 2u)]] >> (8u * (j & 3u))) & 255u;
            return d * (0.5f * (0.5f + float(aux >> 28u))) * float(mag) * (((sgn_b >> j) & 1u) ? -1.0f : 1.0f);
        }
        if (gt == 16u || gt == 17u || gt == 22u) {
            float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
            ulong g64 = 0UL; uint sgn_b = 0u; uint ls = 0u;
            if (gt == 16u) {
                uint aux = gf_nax_rd_u32(bp, 6u + 8u * g);
                ls = aux >> 28u; g64 = iq_gr->iq2xxs[bp[2u + 8u * g + l]]; sgn_b = gf_nax_ksigns((aux >> (7u * l)) & 127u);
            } else if (gt == 17u) {
                uint q = gf_nax_rd_u16(bp, 2u + 8u * g + 2u * l);
                ls = (bp[66u + g] >> (4u * (l >> 1u))) & 15u; g64 = iq_gr->iq2xs[q & 511u]; sgn_b = gf_nax_ksigns(q >> 9u);
            } else {
                uint idx = uint(bp[2u + 4u * g + l]) | (((uint(bp[66u + g]) >> (2u * l)) & 3u) << 8u);
                ls = (bp[74u + g] >> (4u * (l >> 1u))) & 15u; g64 = iq_gr->iq2s[idx]; sgn_b = bp[34u + 4u * g + l];
            }
            uint mag = uint((g64 >> (8u * j)) & 255UL);
            return d * (0.25f * (0.5f + float(ls))) * float(mag) * (((sgn_b >> j) & 1u) ? -1.0f : 1.0f);
        }
        if (gt == 19u) {
            float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
            uint qh = gf_nax_rd_u16(bp, 34u + 2u * g);
            uint idx = uint(bp[2u + 4u * g + l]) | (((qh >> (3u * l)) & 7u) << 8u);
            float gv = float(int8_t((iq_gr->iq1s[idx] >> (8u * j)) & 255UL));
            return d * float(2u * ((qh >> 12u) & 7u) + 1u) * (gv + ((qh & 0x8000u) ? -0.125f : 0.125f));
        }
        ushort4 sv = *(device const packed_ushort4 *)(bp + 48u);
        float d = gf_nax_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) | ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u)));
        uint sc_w = g >> 1u;
        uint sw = (sc_w == 0u) ? uint(sv.x) : ((sc_w == 1u) ? uint(sv.y) : ((sc_w == 2u) ? uint(sv.z) : uint(sv.w)));
        uint sc = (sw >> (6u * (g & 1u) + 3u * (l >> 1u))) & 7u;
        uint qh = bp[32u + 2u * g + (l >> 1u)];
        uint sh4 = 4u * (l & 1u);
        uint idx = uint(bp[4u * g + l]) | (((qh >> sh4) & 7u) << 8u);
        float gv = float(int8_t((iq_gr->iq1s[idx] >> (8u * j)) & 255UL));
        return d * float(2u * sc + 1u) * (gv + ((qh & (8u << sh4)) ? -0.125f : 0.125f));
    }
    return 0.0f;
}

/* Header-only analytical row-max bound across ALL 23 quantized GGUF types (~4% weight read!) */
template <uint TPR>
__attribute__((always_inline)) inline float2 gf_nax_row_max_bound(
    uint gt, device const uint8_t *row, uint K, uint sub_l, bool vr)
{
    float rmax = 0.0f;
    uint fin_u = 1u;
    if (vr) {
        if (gt == 2u || gt == 3u || gt == 6u || gt == 7u || gt == 8u || gt == 20u || gt == 39u) {
            uint bpr = K >> 5u;
            uint bsz = (gt == 2u || gt == 20u) ? 18u : ((gt == 3u) ? 20u : ((gt == 6u) ? 22u : ((gt == 7u) ? 24u : ((gt == 8u) ? 34u : 17u))));
            for (uint b = sub_l; b < bpr; b += TPR) {
                device const uint8_t *bp = row + ulong(b) * ulong(bsz);
                if (gt == 39u) {
                    float sc = gf_nax_ue8m0(bp[0]);
                    fin_u &= uint(gf_nax_is_finite(sc));
                    rmax = max(rmax, fabs(sc) * 6.0f);
                } else {
                    float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
                    fin_u &= uint(gf_nax_is_finite(d));
                    if (gt == 3u || gt == 7u) {
                        float m = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
                        fin_u &= uint(gf_nax_is_finite(m));
                        float qmx = (gt == 3u) ? 15.0f : 31.0f;
                        rmax = max(rmax, max(fabs(m), fabs(fma(qmx, d, m))));
                    } else {
                        float mult = (gt == 8u) ? 128.0f : ((gt == 20u) ? 127.0f : ((gt == 6u) ? 16.0f : 8.0f));
                        rmax = max(rmax, fabs(d) * mult);
                    }
                }
            }
        } else if (gt == 41u) {
            uint bpr = K >> 7u;
            for (uint b = sub_l; b < bpr; b += TPR) {
                float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(row + ulong(b) * 18ul, 0u)));
                fin_u &= uint(gf_nax_is_finite(d));
                rmax = max(rmax, fabs(d));
            }
        } else {
            uint bpr = K >> 8u;
            uint bsz = (gt == 12u) ? 144u : ((gt == 13u) ? 176u : ((gt == 14u) ? 210u : ((gt == 23u) ? 136u
                     : ((gt == 10u) ? 84u : ((gt == 11u) ? 110u : ((gt == 34u) ? 54u : ((gt == 35u) ? 66u
                     : ((gt == 16u) ? 66u : ((gt == 17u) ? 74u : ((gt == 18u) ? 98u : ((gt == 19u) ? 50u
                     : ((gt == 21u) ? 110u : ((gt == 22u) ? 82u : 56u)))))))))))));
            for (uint b = sub_l; b < bpr; b += TPR) {
                device const uint8_t *bp = row + ulong(b) * ulong(bsz);
                if (gt == 12u || gt == 13u) {
                    float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
                    float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
                    fin_u &= uint(gf_nax_is_finite(d) && gf_nax_is_finite(dm));
                    float qmx = (gt == 12u) ? 15.0f : 31.0f;
                    #pragma clang loop unroll(full)
                    for (uint s = 0u; s < 8u; ++s) {
                        uint2 sm = gf_nax_q4k_sc2(bp + 4u, s);
                        float m = -dm * float(sm.y);
                        rmax = max(rmax, max(fabs(m), fabs(fma(qmx * d, float(sm.x), m))));
                    }
                } else if (gt == 14u) {
                    float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 208u)));
                    fin_u &= uint(gf_nax_is_finite(d));
                    int msc = 0;
                    #pragma clang loop unroll(full)
                    for (uint is = 0u; is < 16u; ++is) msc = max(msc, abs(int(int8_t(bp[192u + is]))));
                    rmax = max(rmax, fabs(d) * float(msc) * 32.0f);
                } else if (gt == 23u) {
                    float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
                    fin_u &= uint(gf_nax_is_finite(d));
                    uint sh = gf_nax_rd_u16(bp, 2u);
                    int msc = 0;
                    #pragma clang loop unroll(full)
                    for (uint g = 0u; g < 8u; ++g) {
                        uint sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4u);
                        msc = max(msc, abs(int(sc) - 32));
                    }
                    rmax = max(rmax, fabs(d) * float(msc) * 127.0f);
                } else if (gt == 10u) {
                    float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 80u)));
                    float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 82u)));
                    fin_u &= uint(gf_nax_is_finite(d) && gf_nax_is_finite(dm));
                    #pragma clang loop unroll(full)
                    for (uint is = 0u; is < 16u; ++is) {
                        uint8_t scb = bp[is];
                        float m = -dm * float(scb >> 4u);
                        rmax = max(rmax, max(fabs(m), fabs(fma(3.0f * d, float(scb & 15u), m))));
                    }
                } else if (gt == 11u) {
                    float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 108u)));
                    fin_u &= uint(gf_nax_is_finite(d));
                    int msc = 0;
                    #pragma clang loop unroll(full)
                    for (uint is = 0u; is < 16u; ++is) msc = max(msc, abs(gf_nax_q3k_sc(bp + 96u, is)));
                    rmax = max(rmax, fabs(d) * float(msc) * 4.0f);
                } else if (gt == 34u || gt == 35u) {
                    float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, (gt == 34u) ? 52u : 64u)));
                    fin_u &= uint(gf_nax_is_finite(d));
                    rmax = max(rmax, fabs(d));
                } else if (gt == 29u) {
                    ushort4 sv = *(device const packed_ushort4 *)(bp + 48u);
                    float d = gf_nax_fp16(uint16_t((uint(sv.x) >> 12u) | ((uint(sv.y) >> 8u) & 0xF0u) | ((uint(sv.z) >> 4u) & 0xF00u) | (uint(sv.w) & 0xF000u)));
                    fin_u &= uint(gf_nax_is_finite(d));
                    rmax = max(rmax, fabs(d) * 15.0f * 1.125f);
                } else {
                    float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
                    fin_u &= uint(gf_nax_is_finite(d));
                    float mf = (gt == 21u) ? (31.0f * 15.0f) : ((gt == 18u) ? (7.75f * 62.0f) : ((gt == 19u) ? (15.0f * 1.125f) : (3.875f * 43.0f)));
                    rmax = max(rmax, fabs(d) * mf);
                }
            }
        }
    }
    float rm1 = simd_shuffle_xor(rmax, ushort(1)); rmax = max(rmax, rm1);
    uint fn1 = simd_shuffle_xor(fin_u, ushort(1)); fin_u &= fn1;
    if constexpr (TPR == 4u) {
        float rm2 = simd_shuffle_xor(rmax, ushort(2)); rmax = max(rmax, rm2);
        uint fn2 = simd_shuffle_xor(fin_u, ushort(2)); fin_u &= fn2;
    }
    bool ok = (fin_u != 0u) && gf_nax_is_finite(rmax);
    if (!vr) return float2(0.0f, 0.0f);
    if (!ok) return float2(0.0f, gf_nax_nan_f32());
    if (rmax > 1e-36f) return float2(127.0f / rmax, rmax * (1.0f / 127.0f));
    return float2(0.0f, 0.0f);
}

/* Zero-alloca inline pack helpers for Full-K & G32 GGUF INT8 NAX */
inline uint gf_nax_iq4nl_lu4(uint w, uint s) {
    return as_type<uint>(char4(kGfNaxIq4Nl[(w >> s) & 15u], kGfNaxIq4Nl[(w >> (8u + s)) & 15u],
                               kGfNaxIq4Nl[(w >> (16u + s)) & 15u], kGfNaxIq4Nl[(w >> (24u + s)) & 15u]));
}
inline uint gf_nax_e2m1x2_lu4(uint w, uint s) {
    return as_type<uint>(char4(kGfNaxE2M1x2[(w >> s) & 15u], kGfNaxE2M1x2[(w >> (8u + s)) & 15u],
                               kGfNaxE2M1x2[(w >> (16u + s)) & 15u], kGfNaxE2M1x2[(w >> (24u + s)) & 15u]));
}
inline uint gf_nax_sub8_u4(uint u) { return (u + 0x78787878u) ^ 0x80808080u; }
inline uint gf_nax_m5_u4(uint u4, uint hb4, bool is51) {
    uint h = ((hb4 & 1u) << 4u) | (((hb4 >> 1u) & 1u) << 12u) | (((hb4 >> 2u) & 1u) << 20u) | (((hb4 >> 3u) & 1u) << 28u);
    uint v = u4 | h;
    return is51 ? v : ((v + 0x70707070u) ^ 0x80808080u);
}
inline uint gf_nax_iq_sg4(uint u, uint sgn) {
    uchar4 v = as_type<uchar4>(u);
    return as_type<uint>(char4((sgn & 1u) ? -int8_t(v.x) : int8_t(v.x), (sgn & 2u) ? -int8_t(v.y) : int8_t(v.y),
                               (sgn & 4u) ? -int8_t(v.z) : int8_t(v.z), (sgn & 8u) ? -int8_t(v.w) : int8_t(v.w)));
}
inline uint gf_nax_q1_pk4(uint bval, uint sh) {
    return as_type<uint>(char4(((bval >> (sh+0u)) & 1u) ? 1 : -1, ((bval >> (sh+1u)) & 1u) ? 1 : -1,
                               ((bval >> (sh+2u)) & 1u) ? 1 : -1, ((bval >> (sh+3u)) & 1u) ? 1 : -1));
}
inline uint gf_nax_q4k_sc4(uint W, uint sh, half sc_h, half mn_h) {
    half4 qv = half4(ushort4((W >> sh) & 15u, (W >> (8u + sh)) & 15u,
                             (W >> (16u + sh)) & 15u, (W >> (24u + sh)) & 15u));
    return as_type<uint>(char4(clamp(rint(fma(qv, sc_h, mn_h)), half4(-127.0h), half4(127.0h))));
}
inline uint gf_nax_iq4_sc4(uint W, uint nsh, half ds_h) {
    half4 fv = half4(half(kGfNaxIq4Nl[(W >> nsh) & 15u]), half(kGfNaxIq4Nl[(W >> (8u + nsh)) & 15u]),
                     half(kGfNaxIq4Nl[(W >> (16u + nsh)) & 15u]), half(kGfNaxIq4Nl[(W >> (24u + nsh)) & 15u]));
    return as_type<uint>(char4(clamp(rint(fv * ds_h), half4(-127.0h), half4(127.0h))));
}
inline uint gf_nax_q6k_sc4(uint ql4, uint qh4, uint ql_sh, uint qh_sh, half sc_h) {
    half4 fv = half4(
        short(int((((ql4 >>  0u) >> ql_sh) & 15u) | ((((qh4 >>  0u) >> qh_sh) & 3u) << 4u)) - 32),
        short(int((((ql4 >>  8u) >> ql_sh) & 15u) | ((((qh4 >>  8u) >> qh_sh) & 3u) << 4u)) - 32),
        short(int((((ql4 >> 16u) >> ql_sh) & 15u) | ((((qh4 >> 16u) >> qh_sh) & 3u) << 4u)) - 32),
        short(int((((ql4 >> 24u) >> ql_sh) & 15u) | ((((qh4 >> 24u) >> qh_sh) & 3u) << 4u)) - 32));
    return as_type<uint>(char4(clamp(rint(fv * sc_h), half4(-127.0h), half4(127.0h))));
}
inline uint gf_nax_q5k_sc4(uint QSW, uint QHW, uint nib_sh, uint hb_sh, half ds_h, half mn_h) {
    half4 qv = half4(ushort4(
        ((QSW >> (0u + nib_sh)) & 15u) | (((QHW >> (0u + hb_sh)) & 1u) << 4u),
        ((QSW >> (8u + nib_sh)) & 15u) | (((QHW >> (8u + hb_sh)) & 1u) << 4u),
        ((QSW >> (16u + nib_sh)) & 15u) | (((QHW >> (16u + hb_sh)) & 1u) << 4u),
        ((QSW >> (24u + nib_sh)) & 15u) | (((QHW >> (24u + hb_sh)) & 1u) << 4u)));
    return as_type<uint>(char4(clamp(rint(fma(qv, ds_h, mn_h)), half4(-127.0h), half4(127.0h))));
}
inline uint gf_nax_q3k_pk4(uint qhw, uint qsw, uint q_sh, uint hb_sh, int sc) {
    int v0 = -(sc * (int(((qsw >> (0u  + q_sh)) & 3u) | (((qhw >> (0u  + hb_sh)) & 1u) << 2u)) - 4));
    int v1 = -(sc * (int(((qsw >> (8u  + q_sh)) & 3u) | (((qhw >> (8u  + hb_sh)) & 1u) << 2u)) - 4));
    int v2 = -(sc * (int(((qsw >> (16u + q_sh)) & 3u) | (((qhw >> (16u + hb_sh)) & 1u) << 2u)) - 4));
    int v3 = -(sc * (int(((qsw >> (24u + q_sh)) & 3u) | (((qhw >> (24u + hb_sh)) & 1u) << 2u)) - 4));
    return as_type<uint>(char4(int8_t(v0), int8_t(v1), int8_t(v2), int8_t(v3)));
}

/* Decode 16 weights directly into 4 packed uint (= 16 int8_t) scaled by inv_rmax for Full-K INT8 NAX! */
__attribute__((always_inline)) inline uint4 gf_nax_deq16_to_i8_scaled(
    uint gt, device const uint8_t *row_ptr, device const GfNaxIqGrids *iq_gr,
    uint k0, uint h16, float inv_rmax)
{
    if (inv_rmax == 0.0f) return uint4(0u);
    if (gt == 12u) {
        uint b = k0 >> 8u, sub32 = (k0 & 255u) >> 5u, grp = sub32 >> 1u, hi32 = sub32 & 1u;
        device const uint8_t *bp = row_ptr + ulong(b) * 144ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        uint2 sm6 = gf_nax_q4k_sc2(bp + 4u, sub32);
        half sc_h = half((d * float(sm6.x)) * inv_rmax), mn_h = half((-dm * float(sm6.y)) * inv_rmax);
        uint4 q16 = *(device const uint4 *)(bp + 16u + grp * 32u + h16 * 16u);
        uint sh = hi32 * 4u;
        return uint4(gf_nax_q4k_sc4(q16.x, sh, sc_h, mn_h), gf_nax_q4k_sc4(q16.y, sh, sc_h, mn_h),
                     gf_nax_q4k_sc4(q16.z, sh, sc_h, mn_h), gf_nax_q4k_sc4(q16.w, sh, sc_h, mn_h));
    }
    if (gt == 23u) {
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        device const uint8_t *bp = row_ptr + ulong(b) * 136ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint sh = gf_nax_rd_u16(bp, 2u);
        uint sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4u);
        half ds_h = half((d * float(int(sc) - 32)) * inv_rmax);
        /* block_iq4_xs is 136B (8B-aligned) and qoff = 8 + 16*g (8B-aligned) -> 2x packed_uint2 = 64b loads! */
        uint qoff = 8u + 16u * g, nsh = h16 * 4u;
        uint2 qa = uint2(*(device const packed_uint2 *)(bp + qoff + 0u));
        uint2 qb = uint2(*(device const packed_uint2 *)(bp + qoff + 8u));
        return uint4(gf_nax_iq4_sc4(qa.x, nsh, ds_h), gf_nax_iq4_sc4(qa.y, nsh, ds_h),
                     gf_nax_iq4_sc4(qb.x, nsh, ds_h), gf_nax_iq4_sc4(qb.y, nsh, ds_h));
    }
    if (gt == 14u) {
        uint b = k0 >> 8u, r256 = k0 & 255u, hh = r256 >> 7u, sub = (r256 & 127u) >> 5u;
        device const uint8_t *bp = row_ptr + ulong(b) * 210ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 208u)));
        half sc_h = half((d * float(((device const int8_t *)(bp + 192u))[hh * 8u + sub * 2u + h16])) * inv_rmax);
        uint ql_off = hh * 64u + ((sub & 1u) * 32u) + h16 * 16u;
        uint qh_off = 128u + hh * 32u + h16 * 16u;
        uint ql_sh = (sub >= 2u) ? 4u : 0u, qh_sh = sub * 2u;
        uint2 qla = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + ql_off + 0u)));
        uint2 qlb = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + ql_off + 8u)));
        uint2 qha = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + qh_off + 0u)));
        uint2 qhb = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + qh_off + 8u)));
        return uint4(
            gf_nax_q6k_sc4(qla.x, qha.x, ql_sh, qh_sh, sc_h), gf_nax_q6k_sc4(qla.y, qha.y, ql_sh, qh_sh, sc_h),
            gf_nax_q6k_sc4(qlb.x, qhb.x, ql_sh, qh_sh, sc_h), gf_nax_q6k_sc4(qlb.y, qhb.y, ql_sh, qh_sh, sc_h));
    }
    if (gt == 13u) {
        uint b = k0 >> 8u, in_b = k0 & 255u, grp = in_b >> 6u, hi = (in_b >> 5u) & 1u;
        device const uint8_t *bp = row_ptr + ulong(b) * 176ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        uint2 sm5 = gf_nax_q4k_sc2(bp + 4u, grp * 2u + hi);
        half ds_h = half((d * float(sm5.x)) * inv_rmax), mn_h = half((-dm * float(sm5.y)) * inv_rmax);
        uint hb_sh = grp * 2u + hi, nib_sh = hi * 4u;
        uint4 qh16 = *(device const uint4 *)(bp + 16u + h16 * 16u);
        uint4 qs16 = *(device const uint4 *)(bp + 48u + grp * 32u + h16 * 16u);
        return uint4(gf_nax_q5k_sc4(qs16.x, qh16.x, nib_sh, hb_sh, ds_h, mn_h),
                     gf_nax_q5k_sc4(qs16.y, qh16.y, nib_sh, hb_sh, ds_h, mn_h),
                     gf_nax_q5k_sc4(qs16.z, qh16.z, nib_sh, hb_sh, ds_h, mn_h),
                     gf_nax_q5k_sc4(qs16.w, qh16.w, nib_sh, hb_sh, ds_h, mn_h));
    }
    if (gt == 8u) {
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 34ul;
        float d_s = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u))) * inv_rmax;
        device const uint8_t *qp = bp + 2u + h16 * 16u;
        uint2 qa = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(qp + 0u)));
        uint2 qb = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(qp + 8u)));
        half dh = half(d_s);
        return uint4(
            as_type<uint>(char4(clamp(rint(half4(as_type<char4>(qa.x)) * dh), half4(-127.0h), half4(127.0h)))),
            as_type<uint>(char4(clamp(rint(half4(as_type<char4>(qa.y)) * dh), half4(-127.0h), half4(127.0h)))),
            as_type<uint>(char4(clamp(rint(half4(as_type<char4>(qb.x)) * dh), half4(-127.0h), half4(127.0h)))),
            as_type<uint>(char4(clamp(rint(half4(as_type<char4>(qb.y)) * dh), half4(-127.0h), half4(127.0h)))));
    }
    if (gt == 2u || gt == 20u) {
        bool is_nl = (gt == 20u);
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 18ul;
        float sc_s = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u))) * inv_rmax;
        half sc_h = half(sc_s), mn_h = half(-8.0f * sc_s);
        uint nsh = h16 * 4u;
        uint2 qa = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + 2u)));
        uint2 qb = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(bp + 10u)));
        if (is_nl) {
            return uint4(gf_nax_iq4_sc4(qa.x, nsh, sc_h), gf_nax_iq4_sc4(qa.y, nsh, sc_h),
                         gf_nax_iq4_sc4(qb.x, nsh, sc_h), gf_nax_iq4_sc4(qb.y, nsh, sc_h));
        }
        return uint4(gf_nax_q4k_sc4(qa.x, nsh, sc_h, mn_h), gf_nax_q4k_sc4(qa.y, nsh, sc_h, mn_h),
                     gf_nax_q4k_sc4(qb.x, nsh, sc_h, mn_h), gf_nax_q4k_sc4(qb.y, nsh, sc_h, mn_h));
    }
    if (gt == 39u) {
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 17ul;
        float sc_s = (0.5f * gf_nax_ue8m0(bp[0])) * inv_rmax;
        uint nsh = h16 * 4u;
        uint w0 = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u));
        uint w1 = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u));
        uint w2 = as_type<uint>(*(device const packed_uchar4 *)(bp + 9u));
        uint w3 = as_type<uint>(*(device const packed_uchar4 *)(bp + 13u));
        return uint4(
            gf_nax_f4_to_i8x4(float4(as_type<char4>(gf_nax_e2m1x2_lu4(w0, nsh))), sc_s),
            gf_nax_f4_to_i8x4(float4(as_type<char4>(gf_nax_e2m1x2_lu4(w1, nsh))), sc_s),
            gf_nax_f4_to_i8x4(float4(as_type<char4>(gf_nax_e2m1x2_lu4(w2, nsh))), sc_s),
            gf_nax_f4_to_i8x4(float4(as_type<char4>(gf_nax_e2m1x2_lu4(w3, nsh))), sc_s));
    }
    uint base_k = k0 + h16 * 16u;
    float4 fv0 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  0u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  1u),
                        gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  2u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  3u));
    float4 fv1 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  4u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  5u),
                        gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  6u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  7u));
    float4 fv2 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  8u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k +  9u),
                        gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k + 10u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k + 11u));
    float4 fv3 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k + 12u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k + 13u),
                        gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k + 14u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, base_k + 15u));
    return uint4(gf_nax_f4_to_i8x4(fv0, inv_rmax), gf_nax_f4_to_i8x4(fv1, inv_rmax),
                 gf_nax_f4_to_i8x4(fv2, inv_rmax), gf_nax_f4_to_i8x4(fv3, inv_rmax));
}

/* 7B-4. 1-Pass Full-K Double-Buffered 1-Barrier INT8 NAX Dense GGUF (Register-Fed 2x 16x64x32! BM=64/128 x BN=64 x BK=64, 10.25 KiB TG!)
 *   - ZERO b_nax_w DRAM write, FC-specialized on FC_DEQ_KIND = gt (ALL 23 codecs, incl. dense IQ4_XS +13.4%!) */
template <uint BM>
inline void gf_nax_fullk_dense_core(
    device const uint8_t *w, device const GfNaxIqGrids *iq_gr,
    device const int8_t *x_i8, device const float *x_sc,
    device const uint16_t *out_col, device const float *out_val,
    device const float *bias, device float *y,
    constant GfNaxDenseP &p,
    threadgroup int8_t *Ws, threadgroup float *Sw,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    constexpr uint NT = (BM / 16u) * 32u;
    constexpr uint TPR = NT / 64u; /* 2 for BM=64 (128T), 4 for BM=128 (256T) */
    const uint n0 = tgid.x * 64u, m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    const bool use_out = ((p.flags & 2u) != 0u);
    const uint n_iters = p.K >> 6u;

    const uint lr = (BM == 128u) ? (tid >> 2u) : (tid >> 1u);
    const uint sub_l = tid & (TPR - 1u);
    const uint gn = min(n0 + lr, p.N - 1u);
    const bool vr = (n0 + lr < p.N);
    device const uint8_t *wrow = w + ulong(gn) * ulong(p.bsz_row);

    float2 rmb = gf_nax_row_max_bound<TPR>(gt, wrow, p.K, sub_l, vr);
    float inv_rmax = rmb.x, w_sc_v = rmb.y;
    if (sub_l == 0u) Sw[lr] = w_sc_v;

    uint4 reg0 = uint4(0u), reg1 = uint4(0u);
    #define GF_FK_FETCH(IT_V) do { \
        if (!vr || inv_rmax == 0.0f) { reg0 = uint4(0u); reg1 = uint4(0u); } \
        else { \
            uint k0_f = (IT_V) * 64u; \
            if constexpr (TPR == 4u) { \
                uint k32 = k0_f + (sub_l >> 1u) * 32u; \
                reg0 = gf_nax_deq16_to_i8_scaled(gt, wrow, iq_gr, k32, sub_l & 1u, inv_rmax); \
            } else { \
                uint k32 = k0_f + sub_l * 32u; \
                reg0 = gf_nax_deq16_to_i8_scaled(gt, wrow, iq_gr, k32, 0u, inv_rmax); \
                reg1 = gf_nax_deq16_to_i8_scaled(gt, wrow, iq_gr, k32, 1u, inv_rmax); \
            } \
        } \
    } while (0)
    #define GF_FK_STORE(BUF_V) do { \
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

    GF_FK_FETCH(0u);
    GF_FK_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < n_iters; ++it) {
        uint cur = it & 1u, nxt = cur ^ 1u;
        uint k0 = it << 6u;
        bool more = (it + 1u < n_iters);
        if (more) GF_FK_FETCH(it + 1u);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            if (sg_act) {
                a_ten tA((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + k0 + h * 32u), dextents<int, 2>(32, int(rows_v)), array<int, 2>{1, int(p.K)});
                b_ten tB(Ws + cur * TILE_SZ + h * 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
                op.run(tA, tB, ct);
            }
            if (h == 0u && more) GF_FK_STORE(nxt);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef GF_FK_FETCH
    #undef GF_FK_STORE

    if (!sg_act) return;
    const short2 sc = gf_nax_frag_coord(lane);
    const uint rm0 = r_base + uint(sc.y), rm1 = rm0 + 8u, fn = uint(sc.x);
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    const float xs0 = vr0 ? x_sc[rm0] : 0.0f;
    const float xs1 = vr1 ? x_sc[rm1] : 0.0f;
    const bool nan0 = vr0 && !gf_nax_is_finite(xs0);
    const bool nan1 = vr1 && !gf_nax_is_finite(xs1);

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
                bool wnan = !gf_nax_is_finite(ws_i);
                float bv = ((p.flags & 1u) != 0u) ? bias[gn_i] : 0.0f;
                device const uint8_t *rp = w + ulong(gn_i) * ulong(p.bsz_row);
                if (vr0) {
                    float acc = (nan0 || wnan) ? gf_nax_nan_f32() : fma(float(ct[8u * n + c]), xs0 * ws_i, bv);
                    if (c0_0 != 0xFFFFu && !wnan) {
                        acc = fma(v0_0, gf_nax_deq_single_elem(gt, rp, iq_gr, c0_0), acc);
                        if (c0_1 != 0xFFFFu) acc = fma(v0_1, gf_nax_deq_single_elem(gt, rp, iq_gr, c0_1), acc);
                        if (c0_2 != 0xFFFFu) acc = fma(v0_2, gf_nax_deq_single_elem(gt, rp, iq_gr, c0_2), acc);
                        if (c0_3 != 0xFFFFu) acc = fma(v0_3, gf_nax_deq_single_elem(gt, rp, iq_gr, c0_3), acc);
                    }
                    y[ulong(rm0) * p.N + gn_i] = acc;
                }
                if (vr1) {
                    float acc = (nan1 || wnan) ? gf_nax_nan_f32() : fma(float(ct[8u * n + 4u + c]), xs1 * ws_i, bv);
                    if (c1_0 != 0xFFFFu && !wnan) {
                        acc = fma(v1_0, gf_nax_deq_single_elem(gt, rp, iq_gr, c1_0), acc);
                        if (c1_1 != 0xFFFFu) acc = fma(v1_1, gf_nax_deq_single_elem(gt, rp, iq_gr, c1_1), acc);
                        if (c1_2 != 0xFFFFu) acc = fma(v1_2, gf_nax_deq_single_elem(gt, rp, iq_gr, c1_2), acc);
                        if (c1_3 != 0xFFFFu) acc = fma(v1_3, gf_nax_deq_single_elem(gt, rp, iq_gr, c1_3), acc);
                    }
                    y[ulong(rm1) * p.N + gn_i] = acc;
                }
            }
        }
    }
}

kernel void be_m5_gguf_fullk_nax_64x64(
    device const uint8_t *w [[buffer(0)]], device const GfNaxIqGrids *iq_gr [[buffer(1)]],
    device const int8_t *x_i8 [[buffer(2)]], device const float *x_sc [[buffer(3)]],
    device const uint16_t *out_col [[buffer(4)]], device const float *out_val [[buffer(5)]],
    device const float *bias [[buffer(6)]], device float *y [[buffer(7)]],
    constant GfNaxDenseP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16))); /* 10,240 B */
    threadgroup float Sw[64] __attribute__((aligned(16)));           /*    256 B -> 10.25 KiB! */
    gf_nax_fullk_dense_core<64u>(w, iq_gr, x_i8, x_sc, out_col, out_val, bias, y, p, Ws, Sw, tgid, tid, lane, sg);
}

kernel void be_m5_gguf_fullk_nax_128x64(
    device const uint8_t *w [[buffer(0)]], device const GfNaxIqGrids *iq_gr [[buffer(1)]],
    device const int8_t *x_i8 [[buffer(2)]], device const float *x_sc [[buffer(3)]],
    device const uint16_t *out_col [[buffer(4)]], device const float *out_val [[buffer(5)]],
    device const float *bias [[buffer(6)]], device float *y [[buffer(7)]],
    constant GfNaxDenseP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16))); /* 10,240 B */
    threadgroup float Sw[64] __attribute__((aligned(16)));           /*    256 B -> 10.25 KiB! */
    gf_nax_fullk_dense_core<128u>(w, iq_gr, x_i8, x_sc, out_col, out_val, bias, y, p, Ws, Sw, tgid, tid, lane, sg);
}

/* Sprint 42A: 1-Pass Full-K DB 1-Barrier INT8 NAX Fused Gate+Up+Act (BM=64/128 x BN=32 x BK=64, 10.25 KiB TG!)
 *   - Eliminates b_gate/b_up DRAM round-trips, standalone be_m_mlp_act, and halves x_i8 reads across ALL 23 GGUF codecs! */
template <uint BM>
inline void gf_nax_fullk_fgu_core(
    device const uint8_t *wg, device const uint8_t *wu, device const GfNaxIqGrids *iq_gr,
    device const int8_t *x_i8, device const float *x_sc,
    device const uint16_t *out_col, device const float *out_val,
    device float *act,
    constant GfNaxDenseP &p,
    threadgroup int8_t *Ws, threadgroup float *Sw,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    constexpr uint NT = (BM / 16u) * 32u;
    constexpr uint TPR = NT / 64u;
    const uint n0 = tgid.x * 32u, m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    const bool use_out = ((p.flags & 2u) != 0u);
    const uint ak = (p.flags >> 8u) & 0xFFu;
    const uint n_iters = p.K >> 6u;

    const uint lr = (BM == 128u) ? (tid >> 2u) : (tid >> 1u);
    const uint sub_l = tid & (TPR - 1u);
    const bool is_up = (lr >= 32u);
    const uint ln = lr & 31u;
    const uint gn = min(n0 + ln, p.N - 1u);
    const bool vr = (n0 + ln < p.N);
    device const uint8_t *wrow = (is_up ? wu : wg) + ulong(gn) * ulong(p.bsz_row);

    float2 rmb = gf_nax_row_max_bound<TPR>(gt, wrow, p.K, sub_l, vr);
    float inv_rmax = rmb.x, w_sc_v = rmb.y;
    if (sub_l == 0u) Sw[lr] = w_sc_v;

    uint4 reg0 = uint4(0u), reg1 = uint4(0u);
    #define GF_FKF_FETCH(IT_V) do { \
        if (!vr || inv_rmax == 0.0f) { reg0 = uint4(0u); reg1 = uint4(0u); } \
        else { \
            uint k0_f = (IT_V) * 64u; \
            if constexpr (TPR == 4u) { \
                uint k32 = k0_f + (sub_l >> 1u) * 32u; \
                reg0 = gf_nax_deq16_to_i8_scaled(gt, wrow, iq_gr, k32, sub_l & 1u, inv_rmax); \
            } else { \
                uint k32 = k0_f + sub_l * 32u; \
                reg0 = gf_nax_deq16_to_i8_scaled(gt, wrow, iq_gr, k32, 0u, inv_rmax); \
                reg1 = gf_nax_deq16_to_i8_scaled(gt, wrow, iq_gr, k32, 1u, inv_rmax); \
            } \
        } \
    } while (0)
    #define GF_FKF_STORE(BUF_V) do { \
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

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ten = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct = op.template get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct.get_capacity(); ++i) ct[i] = 0;

    GF_FKF_FETCH(0u);
    GF_FKF_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < n_iters; ++it) {
        uint cur = it & 1u, nxt = cur ^ 1u;
        uint k0 = it << 6u;
        bool more = (it + 1u < n_iters);
        if (more) GF_FKF_FETCH(it + 1u);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            if (sg_act) {
                a_ten tA((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + k0 + h * 32u), dextents<int, 2>(32, int(rows_v)), array<int, 2>{1, int(p.K)});
                b_ten tB(Ws + cur * TILE_SZ + h * 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
                op.run(tA, tB, ct);
            }
            if (h == 0u && more) GF_FKF_STORE(nxt);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef GF_FKF_FETCH
    #undef GF_FKF_STORE

    if (!sg_act) return;
    const short2 sc = gf_nax_frag_coord(lane);
    const uint rm0 = r_base + uint(sc.y), rm1 = rm0 + 8u, fn = uint(sc.x);
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    const float xs0 = vr0 ? x_sc[rm0] : 0.0f;
    const float xs1 = vr1 ? x_sc[rm1] : 0.0f;
    const bool nan0 = vr0 && !gf_nax_is_finite(xs0);
    const bool nan1 = vr1 && !gf_nax_is_finite(xs1);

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
    for (uint n = 0u; n < 2u; ++n) {
        uint cn = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn_i = cn + c;
            if (gn_i < p.N) {
                uint sidx = n * 16u + fn + c;
                float ws_g = Sw[sidx], ws_u = Sw[32u + sidx];
                bool wnan = !gf_nax_is_finite(ws_g) || !gf_nax_is_finite(ws_u);
                device const uint8_t *rpg = wg + ulong(gn_i) * ulong(p.bsz_row);
                device const uint8_t *rpu = wu + ulong(gn_i) * ulong(p.bsz_row);
                if (vr0) {
                    if (nan0 || wnan) {
                        act[ulong(rm0) * p.N + gn_i] = gf_nax_nan_f32();
                    } else {
                        float gv = float(ct[8u * n + c]) * (xs0 * ws_g);
                        float uv = float(ct[8u * (n + 2u) + c]) * (xs0 * ws_u);
                        if (c0_0 != 0xFFFFu) {
                            gv = fma(v0_0, gf_nax_deq_single_elem(gt, rpg, iq_gr, c0_0), gv);
                            uv = fma(v0_0, gf_nax_deq_single_elem(gt, rpu, iq_gr, c0_0), uv);
                            if (c0_1 != 0xFFFFu) { gv = fma(v0_1, gf_nax_deq_single_elem(gt, rpg, iq_gr, c0_1), gv); uv = fma(v0_1, gf_nax_deq_single_elem(gt, rpu, iq_gr, c0_1), uv); }
                            if (c0_2 != 0xFFFFu) { gv = fma(v0_2, gf_nax_deq_single_elem(gt, rpg, iq_gr, c0_2), gv); uv = fma(v0_2, gf_nax_deq_single_elem(gt, rpu, iq_gr, c0_2), uv); }
                            if (c0_3 != 0xFFFFu) { gv = fma(v0_3, gf_nax_deq_single_elem(gt, rpg, iq_gr, c0_3), gv); uv = fma(v0_3, gf_nax_deq_single_elem(gt, rpu, iq_gr, c0_3), uv); }
                        }
                        act[ulong(rm0) * p.N + gn_i] = gf_nax_act_mul(gv, uv, ak);
                    }
                }
                if (vr1) {
                    if (nan1 || wnan) {
                        act[ulong(rm1) * p.N + gn_i] = gf_nax_nan_f32();
                    } else {
                        float gv = float(ct[8u * n + 4u + c]) * (xs1 * ws_g);
                        float uv = float(ct[8u * (n + 2u) + 4u + c]) * (xs1 * ws_u);
                        if (c1_0 != 0xFFFFu) {
                            gv = fma(v1_0, gf_nax_deq_single_elem(gt, rpg, iq_gr, c1_0), gv);
                            uv = fma(v1_0, gf_nax_deq_single_elem(gt, rpu, iq_gr, c1_0), uv);
                            if (c1_1 != 0xFFFFu) { gv = fma(v1_1, gf_nax_deq_single_elem(gt, rpg, iq_gr, c1_1), gv); uv = fma(v1_1, gf_nax_deq_single_elem(gt, rpu, iq_gr, c1_1), uv); }
                            if (c1_2 != 0xFFFFu) { gv = fma(v1_2, gf_nax_deq_single_elem(gt, rpg, iq_gr, c1_2), gv); uv = fma(v1_2, gf_nax_deq_single_elem(gt, rpu, iq_gr, c1_2), uv); }
                            if (c1_3 != 0xFFFFu) { gv = fma(v1_3, gf_nax_deq_single_elem(gt, rpg, iq_gr, c1_3), gv); uv = fma(v1_3, gf_nax_deq_single_elem(gt, rpu, iq_gr, c1_3), uv); }
                        }
                        act[ulong(rm1) * p.N + gn_i] = gf_nax_act_mul(gv, uv, ak);
                    }
                }
            }
        }
    }
}

kernel void be_m5_gguf_fullk_fgu_nax_64x32(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const GfNaxIqGrids *iq_gr [[buffer(2)]],
    device const int8_t *x_i8 [[buffer(3)]], device const float *x_sc [[buffer(4)]],
    device const uint16_t *out_col [[buffer(5)]], device const float *out_val [[buffer(6)]],
    device float *act [[buffer(7)]], constant GfNaxDenseP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16)));
    threadgroup float Sw[64] __attribute__((aligned(16)));
    gf_nax_fullk_fgu_core<64u>(wg, wu, iq_gr, x_i8, x_sc, out_col, out_val, act, p, Ws, Sw, tgid, tid, lane, sg);
}

kernel void be_m5_gguf_fullk_fgu_nax_128x32(
    device const uint8_t *wg [[buffer(0)]], device const uint8_t *wu [[buffer(1)]],
    device const GfNaxIqGrids *iq_gr [[buffer(2)]],
    device const int8_t *x_i8 [[buffer(3)]], device const float *x_sc [[buffer(4)]],
    device const uint16_t *out_col [[buffer(5)]], device const float *out_val [[buffer(6)]],
    device float *act [[buffer(7)]], constant GfNaxDenseP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16)));
    threadgroup float Sw[64] __attribute__((aligned(16)));
    gf_nax_fullk_fgu_core<128u>(wg, wu, iq_gr, x_i8, x_sc, out_col, out_val, act, p, Ws, Sw, tgid, tid, lane, sg);
}

/* Exact 32-weight GGUF -> int8_t block decoder (19/23 codecs 100% lossless exact int8, 4/23 analytic tight!) */
__attribute__((always_inline)) inline void gf_nax_decode_block32_i8(
    uint gt, device const uint8_t *row_ptr, device const GfNaxIqGrids *iq_gr,
    uint k0, thread uint4 &qlo_out, thread uint4 &qhi_out, thread GfBlkMeta32 &m_out)
{
    m_out = GfBlkMeta32{0.0f, 0.0f, 0.0f};
    if (gt == 12u) {
        /* Q4_K (exact uint4 nibbles in [0,15] as int8_t!) */
        uint b = k0 >> 8u, sub32 = (k0 & 255u) >> 5u, grp = sub32 >> 1u, hi32 = sub32 & 1u;
        device const uint8_t *bp = row_ptr + ulong(b) * 144ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        uint2 sm6 = gf_nax_q4k_sc2(bp + 4u, sub32);
        m_out.wsc = d * float(sm6.x);
        m_out.blo = -dm * float(sm6.y); m_out.bhi = m_out.blo;
        uint sh = hi32 * 4u;
        uint4 a = *(device const uint4 *)(bp + 16u + grp * 32u);
        uint4 c = *(device const uint4 *)(bp + 16u + grp * 32u + 16u);
        qlo_out = (a >> sh) & uint4(0x0F0F0F0Fu);
        qhi_out = (c >> sh) & uint4(0x0F0F0F0Fu);
        return;
    }
    if (gt == 8u) {
        /* Q8_0 (exact direct int8_t copy!) */
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 34ul;
        m_out.wsc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        qlo_out = uint4(gf_nax_rd_u32(bp, 2u), gf_nax_rd_u32(bp, 6u), gf_nax_rd_u32(bp, 10u), gf_nax_rd_u32(bp, 14u));
        qhi_out = uint4(gf_nax_rd_u32(bp, 18u), gf_nax_rd_u32(bp, 22u), gf_nax_rd_u32(bp, 26u), gf_nax_rd_u32(bp, 30u));
        return;
    }
    if (gt == 23u) {
        /* IQ4_XS (exact int8_t via kGfNaxIq4Nl!) */
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        device const uint8_t *bp = row_ptr + ulong(b) * 136ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint sh = gf_nax_rd_u16(bp, 2u);
        uint sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4u);
        m_out.wsc = d * float(int(sc) - 32);
        uint qoff = 8u + 16u * g;
        uint w0 = gf_nax_rd_u32(bp, qoff), w1 = gf_nax_rd_u32(bp, qoff + 4u), w2 = gf_nax_rd_u32(bp, qoff + 8u), w3 = gf_nax_rd_u32(bp, qoff + 12u);
        qlo_out = uint4(gf_nax_iq4nl_lu4(w0, 0u), gf_nax_iq4nl_lu4(w1, 0u), gf_nax_iq4nl_lu4(w2, 0u), gf_nax_iq4nl_lu4(w3, 0u));
        qhi_out = uint4(gf_nax_iq4nl_lu4(w0, 4u), gf_nax_iq4nl_lu4(w1, 4u), gf_nax_iq4nl_lu4(w2, 4u), gf_nax_iq4nl_lu4(w3, 4u));
        return;
    }
    if (gt == 13u) {
        /* Q5_K (exact 5-bit unsigned [0,31] as int8_t!) */
        uint b = k0 >> 8u, in_b = k0 & 255u, grp = in_b >> 6u, hi = (in_b >> 5u) & 1u;
        device const uint8_t *bp = row_ptr + ulong(b) * 176ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u)));
        uint2 sm5 = gf_nax_q4k_sc2(bp + 4u, grp * 2u + hi);
        m_out.wsc = d * float(sm5.x); m_out.blo = -dm * float(sm5.y); m_out.bhi = m_out.blo;
        uint hb = grp * 2u + hi, nsh = hi * 4u;
        uint4 qs0 = *(device const uint4 *)(bp + 48u + grp * 32u);
        uint4 qh0 = *(device const uint4 *)(bp + 16u);
        uint4 qs1 = *(device const uint4 *)(bp + 48u + grp * 32u + 16u);
        uint4 qh1 = *(device const uint4 *)(bp + 32u);
        qlo_out = ((qs0 >> nsh) & uint4(0x0F0F0F0Fu)) | (((qh0 >> hb) & uint4(0x01010101u)) << 4u);
        qhi_out = ((qs1 >> nsh) & uint4(0x0F0F0F0Fu)) | (((qh1 >> hb) & uint4(0x01010101u)) << 4u);
        return;
    }
    if (gt == 14u) {
        /* Q6_K (analytic-tight per-32 int8_t: 4x finer than q6!) */
        uint b = k0 >> 8u, r256 = k0 & 255u, hh = r256 >> 7u, sub = (r256 & 127u) >> 5u;
        device const uint8_t *bp = row_ptr + ulong(b) * 210ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 208u)));
        float sc_lo = float(((device const int8_t *)(bp + 192u))[hh * 8u + sub * 2u + 0u]);
        float sc_hi = float(((device const int8_t *)(bp + 192u))[hh * 8u + sub * 2u + 1u]);
        float msc = max(fabs(sc_lo), fabs(sc_hi));
        if (msc == 0.0f) { qlo_out = uint4(0u); qhi_out = uint4(0u); m_out.wsc = 0.0f; return; }
        float am = msc * 32.0f;
        m_out.wsc = d * am * (1.0f / 127.0f);
        float ml0 = (sc_lo / am) * 127.0f, ml1 = (sc_hi / am) * 127.0f;
        uint ql_off = hh * 64u + ((sub & 1u) * 32u), qh_off = 128u + hh * 32u;
        uint ql_sh = (sub >= 2u) ? 4u : 0u, qh_sh = sub * 2u;
        qlo_out = uint4(
            gf_nax_q6k_sc4(gf_nax_rd_u32(bp, ql_off+0u),  gf_nax_rd_u32(bp, qh_off+0u),  ql_sh, qh_sh, ml0),
            gf_nax_q6k_sc4(gf_nax_rd_u32(bp, ql_off+4u),  gf_nax_rd_u32(bp, qh_off+4u),  ql_sh, qh_sh, ml0),
            gf_nax_q6k_sc4(gf_nax_rd_u32(bp, ql_off+8u),  gf_nax_rd_u32(bp, qh_off+8u),  ql_sh, qh_sh, ml0),
            gf_nax_q6k_sc4(gf_nax_rd_u32(bp, ql_off+12u), gf_nax_rd_u32(bp, qh_off+12u), ql_sh, qh_sh, ml0));
        qhi_out = uint4(
            gf_nax_q6k_sc4(gf_nax_rd_u32(bp, ql_off+16u), gf_nax_rd_u32(bp, qh_off+16u), ql_sh, qh_sh, ml1),
            gf_nax_q6k_sc4(gf_nax_rd_u32(bp, ql_off+20u), gf_nax_rd_u32(bp, qh_off+20u), ql_sh, qh_sh, ml1),
            gf_nax_q6k_sc4(gf_nax_rd_u32(bp, ql_off+24u), gf_nax_rd_u32(bp, qh_off+24u), ql_sh, qh_sh, ml1),
            gf_nax_q6k_sc4(gf_nax_rd_u32(bp, ql_off+28u), gf_nax_rd_u32(bp, qh_off+28u), ql_sh, qh_sh, ml1));
        return;
    }
    if (gt == 2u || gt == 20u) {
        bool is_nl = (gt == 20u);
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 18ul;
        m_out.wsc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint w0 = gf_nax_rd_u32(bp, 2u), w1 = gf_nax_rd_u32(bp, 6u), w2 = gf_nax_rd_u32(bp, 10u), w3 = gf_nax_rd_u32(bp, 14u);
        if (is_nl) {
            qlo_out = uint4(gf_nax_iq4nl_lu4(w0, 0u), gf_nax_iq4nl_lu4(w1, 0u), gf_nax_iq4nl_lu4(w2, 0u), gf_nax_iq4nl_lu4(w3, 0u));
            qhi_out = uint4(gf_nax_iq4nl_lu4(w0, 4u), gf_nax_iq4nl_lu4(w1, 4u), gf_nax_iq4nl_lu4(w2, 4u), gf_nax_iq4nl_lu4(w3, 4u));
        } else {
            qlo_out = uint4(gf_nax_sub8_u4(w0 & 0x0F0F0F0Fu), gf_nax_sub8_u4(w1 & 0x0F0F0F0Fu), gf_nax_sub8_u4(w2 & 0x0F0F0F0Fu), gf_nax_sub8_u4(w3 & 0x0F0F0F0Fu));
            qhi_out = uint4(gf_nax_sub8_u4((w0 >> 4u) & 0x0F0F0F0Fu), gf_nax_sub8_u4((w1 >> 4u) & 0x0F0F0F0Fu), gf_nax_sub8_u4((w2 >> 4u) & 0x0F0F0F0Fu), gf_nax_sub8_u4((w3 >> 4u) & 0x0F0F0F0Fu));
        }
        return;
    }
    if (gt == 3u) {
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 20ul;
        m_out.wsc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        m_out.blo = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u))); m_out.bhi = m_out.blo;
        uint w0 = gf_nax_rd_u32(bp, 4u), w1 = gf_nax_rd_u32(bp, 8u), w2 = gf_nax_rd_u32(bp, 12u), w3 = gf_nax_rd_u32(bp, 16u);
        qlo_out = uint4(w0, w1, w2, w3) & uint4(0x0F0F0F0Fu);
        qhi_out = (uint4(w0, w1, w2, w3) >> 4u) & uint4(0x0F0F0F0Fu);
        return;
    }
    if (gt == 6u || gt == 7u) {
        bool is51 = (gt == 7u);
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * (is51 ? 24ul : 22ul);
        m_out.wsc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        m_out.blo = is51 ? gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 2u))) : 0.0f; m_out.bhi = m_out.blo;
        uint qh = gf_nax_rd_u32(bp, is51 ? 4u : 2u);
        uint qo = is51 ? 8u : 6u;
        uint w0 = gf_nax_rd_u32(bp, qo), w1 = gf_nax_rd_u32(bp, qo + 4u), w2 = gf_nax_rd_u32(bp, qo + 8u), w3 = gf_nax_rd_u32(bp, qo + 12u);
        qlo_out = uint4(gf_nax_m5_u4(w0 & 0x0F0F0F0Fu, qh, is51), gf_nax_m5_u4(w1 & 0x0F0F0F0Fu, qh >> 4u, is51),
                        gf_nax_m5_u4(w2 & 0x0F0F0F0Fu, qh >> 8u, is51), gf_nax_m5_u4(w3 & 0x0F0F0F0Fu, qh >> 12u, is51));
        qhi_out = uint4(gf_nax_m5_u4((w0 >> 4u) & 0x0F0F0F0Fu, qh >> 16u, is51), gf_nax_m5_u4((w1 >> 4u) & 0x0F0F0F0Fu, qh >> 20u, is51),
                        gf_nax_m5_u4((w2 >> 4u) & 0x0F0F0F0Fu, qh >> 24u, is51), gf_nax_m5_u4((w3 >> 4u) & 0x0F0F0F0Fu, qh >> 28u, is51));
        return;
    }
    if (gt == 10u) {
        /* Q2_K: EXACT int8_t (sc*q in [0,45]) + exact per-16 b_lo / b_hi! */
        uint b = k0 >> 8u, in_b = k0 & 255u, g = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = row_ptr + ulong(b) * 84ul;
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 80u)));
        float dm = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 82u)));
        uint8_t scb0 = bp[g * 8u + s * 2u + 0u], scb1 = bp[g * 8u + s * 2u + 1u];
        uint s0 = scb0 & 15u, s1 = scb1 & 15u;
        m_out.wsc = d; m_out.blo = -dm * float(scb0 >> 4u); m_out.bhi = -dm * float(scb1 >> 4u);
        uint qoff = 16u + g * 32u, sh = 2u * s;
        qlo_out = uint4(((gf_nax_rd_u32(bp, qoff+0u) >> sh) & 0x03030303u) * s0, ((gf_nax_rd_u32(bp, qoff+4u) >> sh) & 0x03030303u) * s0,
                        ((gf_nax_rd_u32(bp, qoff+8u) >> sh) & 0x03030303u) * s0, ((gf_nax_rd_u32(bp, qoff+12u) >> sh) & 0x03030303u) * s0);
        qhi_out = uint4(((gf_nax_rd_u32(bp, qoff+16u) >> sh) & 0x03030303u) * s1, ((gf_nax_rd_u32(bp, qoff+20u) >> sh) & 0x03030303u) * s1,
                        ((gf_nax_rd_u32(bp, qoff+24u) >> sh) & 0x03030303u) * s1, ((gf_nax_rd_u32(bp, qoff+28u) >> sh) & 0x03030303u) * s1);
        return;
    }
    if (gt == 11u) {
        /* Q3_K: EXACT int8_t via -(sc * (q3 - 4)) in [-128, +124] with w_sc = -d! */
        uint b = k0 >> 8u, in_b = k0 & 255u, g = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = row_ptr + ulong(b) * 110ul;
        m_out.wsc = -gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 108u)));
        int sc0 = gf_nax_q3k_sc(bp + 96u, g * 8u + s * 2u + 0u);
        int sc1 = gf_nax_q3k_sc(bp + 96u, g * 8u + s * 2u + 1u);
        uint hb_sh = 4u * g + s, q_sh = 2u * s, qbase = 32u + g * 32u;
        qlo_out = uint4(
            gf_nax_q3k_pk4(gf_nax_rd_u32(bp, 0u),  gf_nax_rd_u32(bp, qbase+0u),  q_sh, hb_sh, sc0),
            gf_nax_q3k_pk4(gf_nax_rd_u32(bp, 4u),  gf_nax_rd_u32(bp, qbase+4u),  q_sh, hb_sh, sc0),
            gf_nax_q3k_pk4(gf_nax_rd_u32(bp, 8u),  gf_nax_rd_u32(bp, qbase+8u),  q_sh, hb_sh, sc0),
            gf_nax_q3k_pk4(gf_nax_rd_u32(bp, 12u), gf_nax_rd_u32(bp, qbase+12u), q_sh, hb_sh, sc0));
        qhi_out = uint4(
            gf_nax_q3k_pk4(gf_nax_rd_u32(bp, 16u), gf_nax_rd_u32(bp, qbase+16u), q_sh, hb_sh, sc1),
            gf_nax_q3k_pk4(gf_nax_rd_u32(bp, 20u), gf_nax_rd_u32(bp, qbase+20u), q_sh, hb_sh, sc1),
            gf_nax_q3k_pk4(gf_nax_rd_u32(bp, 24u), gf_nax_rd_u32(bp, qbase+24u), q_sh, hb_sh, sc1),
            gf_nax_q3k_pk4(gf_nax_rd_u32(bp, 28u), gf_nax_rd_u32(bp, qbase+28u), q_sh, hb_sh, sc1));
        return;
    }
    if (gt == 39u) {
        device const uint8_t *bp = row_ptr + ulong(k0 >> 5u) * 17ul;
        m_out.wsc = 0.5f * gf_nax_ue8m0(bp[0]);
        uint w0 = as_type<uint>(*(device const packed_uchar4 *)(bp + 1u));
        uint w1 = as_type<uint>(*(device const packed_uchar4 *)(bp + 5u));
        uint w2 = as_type<uint>(*(device const packed_uchar4 *)(bp + 9u));
        uint w3 = as_type<uint>(*(device const packed_uchar4 *)(bp + 13u));
        qlo_out = uint4(gf_nax_e2m1x2_lu4(w0, 0u), gf_nax_e2m1x2_lu4(w1, 0u), gf_nax_e2m1x2_lu4(w2, 0u), gf_nax_e2m1x2_lu4(w3, 0u));
        qhi_out = uint4(gf_nax_e2m1x2_lu4(w0, 4u), gf_nax_e2m1x2_lu4(w1, 4u), gf_nax_e2m1x2_lu4(w2, 4u), gf_nax_e2m1x2_lu4(w3, 4u));
        return;
    }
    if (gt == 35u) {
        uint b = k0 >> 8u, in_b = k0 & 255u, hh = in_b >> 7u, s = (in_b >> 5u) & 3u;
        device const uint8_t *bp = row_ptr + ulong(b) * 66ul;
        m_out.wsc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 64u)));
        uint off = hh * 32u, sh = 2u * s;
        qlo_out = uint4((((gf_nax_rd_u32(bp, off+0u) >> sh) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u,
                        (((gf_nax_rd_u32(bp, off+4u) >> sh) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u,
                        (((gf_nax_rd_u32(bp, off+8u) >> sh) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u,
                        (((gf_nax_rd_u32(bp, off+12u) >> sh) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u);
        qhi_out = uint4((((gf_nax_rd_u32(bp, off+16u) >> sh) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u,
                        (((gf_nax_rd_u32(bp, off+20u) >> sh) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u,
                        (((gf_nax_rd_u32(bp, off+24u) >> sh) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u,
                        (((gf_nax_rd_u32(bp, off+28u) >> sh) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u);
        return;
    }
    if (gt == 34u) {
        uint b = k0 >> 8u, in_b = k0 & 255u;
        device const uint8_t *bp = row_ptr + ulong(b) * 54ul;
        m_out.wsc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 52u)));
        #define GF_TQ1_P4(O) as_type<uint>(char4(gf_nax_tq1_trit(bp, in_b+(O)), gf_nax_tq1_trit(bp, in_b+(O)+1u), gf_nax_tq1_trit(bp, in_b+(O)+2u), gf_nax_tq1_trit(bp, in_b+(O)+3u)))
        qlo_out = uint4(GF_TQ1_P4(0u), GF_TQ1_P4(4u), GF_TQ1_P4(8u), GF_TQ1_P4(12u));
        qhi_out = uint4(GF_TQ1_P4(16u), GF_TQ1_P4(20u), GF_TQ1_P4(24u), GF_TQ1_P4(28u));
        #undef GF_TQ1_P4
        return;
    }
    if (gt == 41u) {
        device const uint8_t *bp = row_ptr + ulong(k0 >> 7u) * 18ul;
        m_out.wsc = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint bo = 2u + ((k0 & 127u) >> 3u);
        uint b0 = bp[bo], b1 = bp[bo+1u], b2 = bp[bo+2u], b3 = bp[bo+3u];
        qlo_out = uint4(gf_nax_q1_pk4(b0, 0u), gf_nax_q1_pk4(b0, 4u), gf_nax_q1_pk4(b1, 0u), gf_nax_q1_pk4(b1, 4u));
        qhi_out = uint4(gf_nax_q1_pk4(b2, 0u), gf_nax_q1_pk4(b2, 4u), gf_nax_q1_pk4(b3, 0u), gf_nax_q1_pk4(b3, 4u));
        return;
    }
    if (gt == 16u || gt == 18u || gt == 21u || gt == 19u) {
        uint b = k0 >> 8u, g = (k0 & 255u) >> 5u;
        uint bsz = (gt == 16u) ? 66u : ((gt == 18u) ? 98u : ((gt == 21u) ? 110u : 50u));
        device const uint8_t *bp = row_ptr + ulong(b) * ulong(bsz);
        float d = gf_nax_fp16(uint16_t(gf_nax_rd_u16(bp, 0u)));
        uint aux = (gt == 16u) ? gf_nax_rd_u32(bp, 6u + 8u * g) : ((gt == 18u) ? gf_nax_rd_u32(bp, 66u + 4u * g) : 0u);
        uint qh = (gt == 21u) ? bp[66u + g] : ((gt == 19u) ? gf_nax_rd_u16(bp, 34u + 2u * g) : 0u);
        if (gt == 21u)      m_out.wsc = d * float(1u + 2u * ((bp[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u));
        else if (gt == 18u) m_out.wsc = d * (0.5f * (0.5f + float(aux >> 28u)));
        else if (gt == 16u) m_out.wsc = d * (0.25f * (0.5f + float(aux >> 28u)));
        else {
            m_out.wsc = d * float(2u * ((qh >> 12u) & 7u) + 1u);
            m_out.blo = m_out.wsc * ((qh & 0x8000u) ? -0.125f : 0.125f);
            m_out.bhi = m_out.blo;
        }
        uint r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, r4 = 0u, r5 = 0u, r6 = 0u, r7 = 0u;
        #define GF_IQ_PAIR(L, OUT_A, OUT_B) do { \
            if (gt == 19u) { \
                ulong g64 = iq_gr->iq1s[uint(bp[2u + 4u * g + (L)]) | (((qh >> (3u * (L))) & 7u) << 8u)]; \
                (OUT_A) = uint(g64); (OUT_B) = uint(g64 >> 32u); \
            } else if (gt == 16u) { \
                ulong g64 = iq_gr->iq2xxs[bp[2u + 8u * g + (L)]]; \
                uint sgn = gf_nax_ksigns((aux >> (7u * (L))) & 127u); \
                (OUT_A) = gf_nax_iq_sg4(uint(g64), sgn); (OUT_B) = gf_nax_iq_sg4(uint(g64 >> 32u), sgn >> 4u); \
            } else if (gt == 18u) { \
                uint sgn = gf_nax_ksigns((aux >> (7u * (L))) & 127u); \
                (OUT_A) = gf_nax_iq_sg4(iq_gr->iq3xxs[bp[2u + 8u * g + 2u * (L)]], sgn); \
                (OUT_B) = gf_nax_iq_sg4(iq_gr->iq3xxs[bp[2u + 8u * g + 2u * (L) + 1u]], sgn >> 4u); \
            } else { \
                uint sgn = bp[74u + 4u * g + (L)]; \
                uint i0 = uint(bp[2u + 8u * g + 2u * (L)])      | (((qh >> (2u * (L))) & 1u) << 8u); \
                uint i1 = uint(bp[2u + 8u * g + 2u * (L) + 1u]) | (((qh >> (2u * (L) + 1u)) & 1u) << 8u); \
                (OUT_A) = gf_nax_iq_sg4(iq_gr->iq3s[i0], sgn); (OUT_B) = gf_nax_iq_sg4(iq_gr->iq3s[i1], sgn >> 4u); \
            } \
        } while (0)
        GF_IQ_PAIR(0u, r0, r1); GF_IQ_PAIR(1u, r2, r3); GF_IQ_PAIR(2u, r4, r5); GF_IQ_PAIR(3u, r6, r7);
        #undef GF_IQ_PAIR
        qlo_out = uint4(r0, r1, r2, r3); qhi_out = uint4(r4, r5, r6, r7);
        return;
    }
    /* IQ2_XS(17), IQ2_S(22), IQ1_M(29): exact-max tight per-32 int8_t */
    float4 v0 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  0u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  1u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  2u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  3u));
    float4 v1 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  4u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  5u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  6u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  7u));
    float4 v2 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  8u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 +  9u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 10u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 11u));
    float4 v3 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 12u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 13u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 14u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 15u));
    float4 v4 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 16u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 17u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 18u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 19u));
    float4 v5 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 20u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 21u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 22u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 23u));
    float4 v6 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 24u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 25u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 26u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 27u));
    float4 v7 = float4(gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 28u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 29u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 30u), gf_nax_deq_single_elem(gt, row_ptr, iq_gr, k0 + 31u));
    float4 m4 = max(max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))), max(max(fabs(v4), fabs(v5)), max(fabs(v6), fabs(v7))));
    float am = max(max(m4.x, m4.y), max(m4.z, m4.w));
    float inv = (am > 1e-36f) ? (127.0f / am) : 0.0f;
    m_out.wsc = am * (1.0f / 127.0f);
    qlo_out = uint4(gf_nax_f4_to_i8x4(v0, inv), gf_nax_f4_to_i8x4(v1, inv), gf_nax_f4_to_i8x4(v2, inv), gf_nax_f4_to_i8x4(v3, inv));
    qhi_out = uint4(gf_nax_f4_to_i8x4(v4, inv), gf_nax_f4_to_i8x4(v5, inv), gf_nax_f4_to_i8x4(v6, inv), gf_nax_f4_to_i8x4(v7, inv));
}

/* 7B-5. 1-Pass Double-Buffered 1-Barrier Per-32 GGUF INT8 NAX (BM=64/128 x BN=64 x BK=64, 13.0 KiB TG!)
 *   - SwiGLU-safe down_proj & M=17..127 (ZERO weight re-quant loss on 19/23 codecs, ZERO b_nax_w!) */
template <uint BM>
inline void gf_nax_g32_dense_core(
    device const uint8_t *w, device const GfNaxIqGrids *iq_gr,
    device const int8_t *x_i8, device const GgufXMeta32 *xmeta,
    device const float *bias, device float *y,
    constant GfNaxDenseP &p,
    threadgroup int8_t *Ws, threadgroup GfBlkMeta32 *Meta,
    uint2 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    const uint n0 = tgid.x * 64u, m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    const uint groups = p.K >> 5u;
    const uint n_iters = (groups + 1u) >> 1u;

    /* First 128 threads decode 64 rows x 2 blocks of 32 weights = 4,096 weights per K=64 step! */
    const bool loader = (tid < 128u);
    const uint lr = tid >> 1u, sub = tid & 1u;
    const uint gn = min(n0 + lr, p.N - 1u);
    const bool vr = loader && (n0 + lr < p.N);
    device const uint8_t *wrow = w + ulong(gn) * ulong(p.bsz_row);

    uint4 rq0 = uint4(0u), rq1 = uint4(0u);
    GfBlkMeta32 rmeta = {0.0f, 0.0f, 0.0f};
    #define GF_G32_FETCH(IT_V) do { \
        if (loader) { \
            uint g32_f = (IT_V) * 2u + sub; \
            if (vr && g32_f < groups) { gf_nax_decode_block32_i8(gt, wrow, iq_gr, g32_f * 32u, rq0, rq1, rmeta); } \
            else { rq0 = uint4(0u); rq1 = uint4(0u); rmeta = GfBlkMeta32{0.0f, 0.0f, 0.0f}; } \
        } \
    } while (0)
    #define GF_G32_STORE(BUF_V) do { \
        if (loader) { \
            threadgroup uint8_t *dst = (threadgroup uint8_t *)(Ws + (BUF_V) * TILE_SZ + lr * BK_PAD + sub * 32u); \
            *(threadgroup uint4 *)(dst + 0u)  = rq0; \
            *(threadgroup uint4 *)(dst + 16u) = rq1; \
            Meta[(BUF_V) * 128u + lr * 2u + sub] = rmeta; \
        } \
    } while (0)

    const short2 sc = gf_nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_base = m0 + sg * 16u;
    const bool sg_act = (r_base < p.M);
    const uint rb_safe = sg_act ? r_base : 0u;
    const uint rows_v = sg_act ? min(16u, p.M - r_base) : 1u;
    const uint rm0 = r_base + fm, rm1 = rm0 + 8u;
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    device const GgufXMeta32 *xm0_p = xmeta + ulong(vr0 ? rm0 : (p.M - 1u)) * groups;
    device const GgufXMeta32 *xm1_p = xmeta + ulong(vr1 ? rm1 : (p.M - 1u)) * groups;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>; using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    vec<float, 8> a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
    bool nan0 = false, nan1 = false;

    GF_G32_FETCH(0u); GF_G32_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < n_iters; ++it) {
        uint cur = it & 1u, nxt = cur ^ 1u;
        bool more = (it + 1u < n_iters);
        if (more) GF_G32_FETCH(it + 1u);
        if (sg_act) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                uint g32 = it * 2u + s;
                if (g32 < groups) {
                    a_ten tA((device int8_t *)(x_i8 + ulong(rb_safe) * p.K + g32 * 32u), dextents<int, 2>(32, int(rows_v)), array<int, 2>{1, int(p.K)});
                    b_ten tB(Ws + cur * TILE_SZ + s * 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
                    op.run(tA, tB, ct);

                    GgufXMeta32 m0v = vr0 ? xm0_p[g32] : GgufXMeta32{0.0f, 0, 0};
                    GgufXMeta32 m1v = vr1 ? xm1_p[g32] : GgufXMeta32{0.0f, 0, 0};
                    if (vr0 && !gf_nax_is_finite(m0v.scale)) nan0 = true;
                    if (vr1 && !gf_nax_is_finite(m1v.scale)) nan1 = true;
                    float x0_lo = m0v.scale * float(m0v.qsum_lo), x0_hi = m0v.scale * float(m0v.qsum_hi);
                    float x1_lo = m1v.scale * float(m1v.qsum_lo), x1_hi = m1v.scale * float(m1v.qsum_hi);
                    threadgroup const GfBlkMeta32 *mp = Meta + cur * 128u;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        GfBlkMeta32 w0 = mp[(fn + c) * 2u + s];
                        GfBlkMeta32 w1 = mp[(16u + fn + c) * 2u + s];
                        GfBlkMeta32 w2 = mp[(32u + fn + c) * 2u + s];
                        GfBlkMeta32 w3 = mp[(48u + fn + c) * 2u + s];
                        a0[c]      = fma(float(ct[c]),       m0v.scale * w0.wsc, fma(x0_lo, w0.blo, fma(x0_hi, w0.bhi, a0[c])));
                        a0[4u + c] = fma(float(ct[4u + c]),  m1v.scale * w0.wsc, fma(x1_lo, w0.blo, fma(x1_hi, w0.bhi, a0[4u + c])));
                        a1[c]      = fma(float(ct[8u + c]),  m0v.scale * w1.wsc, fma(x0_lo, w1.blo, fma(x0_hi, w1.bhi, a1[c])));
                        a1[4u + c] = fma(float(ct[12u + c]), m1v.scale * w1.wsc, fma(x1_lo, w1.blo, fma(x1_hi, w1.bhi, a1[4u + c])));
                        a2[c]      = fma(float(ct[16u + c]), m0v.scale * w2.wsc, fma(x0_lo, w2.blo, fma(x0_hi, w2.bhi, a2[c])));
                        a2[4u + c] = fma(float(ct[20u + c]), m1v.scale * w2.wsc, fma(x1_lo, w2.blo, fma(x1_hi, w2.bhi, a2[4u + c])));
                        a3[c]      = fma(float(ct[24u + c]), m0v.scale * w3.wsc, fma(x0_lo, w3.blo, fma(x0_hi, w3.bhi, a3[c])));
                        a3[4u + c] = fma(float(ct[28u + c]), m1v.scale * w3.wsc, fma(x1_lo, w3.blo, fma(x1_hi, w3.bhi, a3[4u + c])));
                    }
                }
            }
        }
        if (more) GF_G32_STORE(nxt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef GF_G32_FETCH
    #undef GF_G32_STORE

    if (!sg_act) return;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        vec<float, 8> an = (n == 0u) ? a0 : ((n == 1u) ? a1 : ((n == 2u) ? a2 : a3));
        uint cn = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn_i = cn + c;
            if (gn_i < p.N) {
                float bv = (p.flags & 1u) ? bias[gn_i] : 0.0f;
                if (vr0) y[ulong(rm0) * p.N + gn_i] = nan0 ? gf_nax_nan_f32() : (an[c] + bv);
                if (vr1) y[ulong(rm1) * p.N + gn_i] = nan1 ? gf_nax_nan_f32() : (an[4u + c] + bv);
            }
        }
    }
}

kernel void be_m5_gguf_g32_nax_64x64(
    device const uint8_t *w [[buffer(0)]], device const GfNaxIqGrids *iq_gr [[buffer(1)]],
    device const int8_t *x_i8 [[buffer(2)]], device const GgufXMeta32 *xmeta [[buffer(3)]],
    device const float *bias [[buffer(4)]], device float *y [[buffer(5)]],
    constant GfNaxDenseP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16)));      /* 10,240 B */
    threadgroup GfBlkMeta32 Meta[2 * 128] __attribute__((aligned(16)));   /*  3,072 B -> 13.0 KiB! */
    gf_nax_g32_dense_core<64u>(w, iq_gr, x_i8, xmeta, bias, y, p, Ws, Meta, tgid, tid, lane, sg);
}

kernel void be_m5_gguf_g32_nax_128x64(
    device const uint8_t *w [[buffer(0)]], device const GfNaxIqGrids *iq_gr [[buffer(1)]],
    device const int8_t *x_i8 [[buffer(2)]], device const GgufXMeta32 *xmeta [[buffer(3)]],
    device const float *bias [[buffer(4)]], device float *y [[buffer(5)]],
    constant GfNaxDenseP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int8_t Ws[2 * 64 * 80] __attribute__((aligned(16)));      /* 10,240 B */
    threadgroup GfBlkMeta32 Meta[2 * 128] __attribute__((aligned(16)));   /*  3,072 B -> 13.0 KiB! */
    gf_nax_g32_dense_core<128u>(w, iq_gr, x_i8, xmeta, bias, y, p, Ws, Meta, tgid, tid, lane, sg);
}

/* 7B-6. Grouped-3D GGUF MoE INT8 NAX Fused Gate+Up+Act -> Direct act_xq + act_xmeta (BM=64, 13.0 KiB TG!)
 *   - Packs 32 Gate rows (0..31) + 32 Up rows (32..63) in Ws -> every lane holds matching (Gate, Up) in registers!
 *   - Double-buffered 1-barrier K=64 loop, ZERO b_moe_act_f32 write, ZERO quant dispatch before Down! */
kernel void be_m5_moe_gu_gguf_i8_nax(
    device const uint8_t *gw [[buffer(0)]],
    device const uint8_t *uw [[buffer(1)]],
    device const GfNaxIqGrids *iq_gr [[buffer(2)]],
    device const int8_t *sorted_xq [[buffer(3)]],
    device const GgufXMeta32 *sorted_xmeta [[buffer(4)]],
    device const uint4 *tile_table [[buffer(5)]],
    device const uint *total_tiles [[buffer(6)]],
    device int8_t *act_xq [[buffer(7)]],
    device GgufXMeta32 *act_xmeta [[buffer(8)]],
    constant GfNaxMoeGrpP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    threadgroup int8_t Ws[2 * TILE_SZ] __attribute__((aligned(16)));      /* 10,240 B (>= 8,192 B sAct reuse!) */
    threadgroup GfBlkMeta32 Meta[2 * 128] __attribute__((aligned(16)));   /*  3,072 B -> 13.0 KiB! */

    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 64u);
    if (rc == 0u) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    const uint groups = p.K >> 5u;
    const uint n_iters = (groups + 1u) >> 1u;

    /* 128 threads = 64 packed rows (0..31 Gate, 32..63 Up) x 2 blocks of 32 weights */
    const uint lr = tid >> 1u, sub = tid & 1u;
    const uint is_up = lr >> 5u, lr32 = lr & 31u;
    const uint gr = n0 + lr32;
    const bool vr = (gr < p.N);
    ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
    device const uint8_t *wrow = ((is_up == 0u) ? gw : uw) + erow * ulong(p.bsz_row);

    uint4 rq0 = uint4(0u), rq1 = uint4(0u);
    GfBlkMeta32 rmeta = {0.0f, 0.0f, 0.0f};
    #define GF_MOEGU_FETCH(IT_V) do { \
        uint g32_f = (IT_V) * 2u + sub; \
        if (vr && g32_f < groups) { gf_nax_decode_block32_i8(gt, wrow, iq_gr, g32_f * 32u, rq0, rq1, rmeta); } \
        else { rq0 = uint4(0u); rq1 = uint4(0u); rmeta = GfBlkMeta32{0.0f, 0.0f, 0.0f}; } \
    } while (0)
    #define GF_MOEGU_STORE(BUF_V) do { \
        threadgroup uint8_t *dst = (threadgroup uint8_t *)(Ws + (BUF_V) * TILE_SZ + lr * BK_PAD + sub * 32u); \
        *(threadgroup uint4 *)(dst + 0u)  = rq0; \
        *(threadgroup uint4 *)(dst + 16u) = rq1; \
        Meta[(BUF_V) * 128u + lr * 2u + sub] = rmeta; \
    } while (0)

    const short2 sc = gf_nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_local = sg * 16u;
    const bool sg_act = (r_local < rc);
    const uint rows_v = sg_act ? min(16u, rc - r_local) : 1u;
    const uint rl0 = r_local + fm, rl1 = rl0 + 8u;
    const bool vr0 = (rl0 < rc), vr1 = (rl1 < rc);
    device const GgufXMeta32 *xm0_p = sorted_xmeta + ulong(row0 + (vr0 ? rl0 : 0u)) * groups;
    device const GgufXMeta32 *xm1_p = sorted_xmeta + ulong(row0 + (vr1 ? rl1 : 0u)) * groups;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>; using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    vec<float, 8> g0(0.0f), g1(0.0f), u0(0.0f), u1(0.0f);
    bool nan0 = false, nan1 = false;

    GF_MOEGU_FETCH(0u); GF_MOEGU_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < n_iters; ++it) {
        uint cur = it & 1u, nxt = cur ^ 1u;
        bool more = (it + 1u < n_iters);
        if (more) GF_MOEGU_FETCH(it + 1u);
        if (sg_act) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                uint g32 = it * 2u + s;
                if (g32 < groups) {
                    a_ten tA((device int8_t *)(sorted_xq + ulong(row0 + r_local) * p.K + g32 * 32u), dextents<int, 2>(32, int(rows_v)), array<int, 2>{1, int(p.K)});
                    b_ten tB(Ws + cur * TILE_SZ + s * 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
                    op.run(tA, tB, ct);

                    GgufXMeta32 m0v = vr0 ? xm0_p[g32] : GgufXMeta32{0.0f, 0, 0};
                    GgufXMeta32 m1v = vr1 ? xm1_p[g32] : GgufXMeta32{0.0f, 0, 0};
                    if (vr0 && !gf_nax_is_finite(m0v.scale)) nan0 = true;
                    if (vr1 && !gf_nax_is_finite(m1v.scale)) nan1 = true;
                    float x0_lo = m0v.scale * float(m0v.qsum_lo), x0_hi = m0v.scale * float(m0v.qsum_hi);
                    float x1_lo = m1v.scale * float(m1v.qsum_lo), x1_hi = m1v.scale * float(m1v.qsum_hi);
                    threadgroup const GfBlkMeta32 *mp = Meta + cur * 128u;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        GfBlkMeta32 wg0 = mp[(fn + c) * 2u + s];
                        GfBlkMeta32 wg1 = mp[(16u + fn + c) * 2u + s];
                        GfBlkMeta32 wu0 = mp[(32u + fn + c) * 2u + s];
                        GfBlkMeta32 wu1 = mp[(48u + fn + c) * 2u + s];
                        g0[c]      = fma(float(ct[c]),       m0v.scale * wg0.wsc, fma(x0_lo, wg0.blo, fma(x0_hi, wg0.bhi, g0[c])));
                        g0[4u + c] = fma(float(ct[4u + c]),  m1v.scale * wg0.wsc, fma(x1_lo, wg0.blo, fma(x1_hi, wg0.bhi, g0[4u + c])));
                        g1[c]      = fma(float(ct[8u + c]),  m0v.scale * wg1.wsc, fma(x0_lo, wg1.blo, fma(x0_hi, wg1.bhi, g1[c])));
                        g1[4u + c] = fma(float(ct[12u + c]), m1v.scale * wg1.wsc, fma(x1_lo, wg1.blo, fma(x1_hi, wg1.bhi, g1[4u + c])));
                        u0[c]      = fma(float(ct[16u + c]), m0v.scale * wu0.wsc, fma(x0_lo, wu0.blo, fma(x0_hi, wu0.bhi, u0[c])));
                        u0[4u + c] = fma(float(ct[20u + c]), m1v.scale * wu0.wsc, fma(x1_lo, wu0.blo, fma(x1_hi, wu0.bhi, u0[4u + c])));
                        u1[c]      = fma(float(ct[24u + c]), m0v.scale * wu1.wsc, fma(x0_lo, wu1.blo, fma(x0_hi, wu1.bhi, u1[c])));
                        u1[4u + c] = fma(float(ct[28u + c]), m1v.scale * wu1.wsc, fma(x1_lo, wu1.blo, fma(x1_hi, wu1.bhi, u1[4u + c])));
                    }
                }
            }
        }
        if (more) GF_MOEGU_STORE(nxt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef GF_MOEGU_FETCH
    #undef GF_MOEGU_STORE

    /* Inline fused activation + direct G32 quantize into act_xq / act_xmeta (reuses Ws as 4x16x32 float sAct!) */
    if (!sg_act) return;
    threadgroup float *sAct = ((threadgroup float *)Ws) + sg * 512u;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        uint c0 = fn + c, c1 = 16u + fn + c;
        sAct[fm * 32u + c0]       = nan0 ? gf_nax_nan_f32() : gf_nax_act_mul(g0[c], u0[c], p.ak);
        sAct[(fm + 8u) * 32u + c0]= nan1 ? gf_nax_nan_f32() : gf_nax_act_mul(g0[4u + c], u0[4u + c], p.ak);
        sAct[fm * 32u + c1]       = nan0 ? gf_nax_nan_f32() : gf_nax_act_mul(g1[c], u1[c], p.ak);
        sAct[(fm + 8u) * 32u + c1]= nan1 ? gf_nax_nan_f32() : gf_nax_act_mul(g1[4u + c], u1[4u + c], p.ak);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_grps = p.N >> 5u;
    const uint g_out = n0 >> 5u;
    for (uint r = 0u; r < rows_v; ++r) {
        float v = (n0 + lane < p.N) ? sAct[r * 32u + lane] : 0.0f;
        uint fu = uint(gf_nax_is_finite(v));
        uint f1 = simd_shuffle_xor(fu, ushort(1)); fu &= f1;
        uint f2 = simd_shuffle_xor(fu, ushort(2)); fu &= f2;
        uint f4 = simd_shuffle_xor(fu, ushort(4)); fu &= f4;
        uint f8 = simd_shuffle_xor(fu, ushort(8)); fu &= f8;
        uint f16 = simd_shuffle_xor(fu, ushort(16)); fu &= f16;
        bool all_fin = (fu != 0u);
        float am = fabs(v);
        float a1 = simd_shuffle_xor(am, ushort(1)); am = max(am, a1);
        float a2 = simd_shuffle_xor(am, ushort(2)); am = max(am, a2);
        float a4 = simd_shuffle_xor(am, ushort(4)); am = max(am, a4);
        float a8 = simd_shuffle_xor(am, ushort(8)); am = max(am, a8);
        float a16 = simd_shuffle_xor(am, ushort(16)); am = max(am, a16);
        float pre = (all_fin && am > 0.0f) ? ((am <= 1e-30f) ? 0x1p64f : ((am >= 1e30f) ? 0x1p-64f : 1.0f)) : 1.0f;
        float am_s = am * pre;
        float inv = (all_fin && am_s > 0.0f) ? (127.0f / am_s) : 0.0f;
        int qi = all_fin ? int(clamp(rint((v * pre) * inv), -127.0f, 127.0f)) : 0;
        if (n0 + lane < p.N) act_xq[ulong(row0 + r_local + r) * p.N + n0 + lane] = int8_t(qi);
        int qlo = simd_sum((lane < 16u) ? qi : 0);
        int qhi = simd_sum((lane >= 16u) ? qi : 0);
        if (lane == 0u) {
            act_xmeta[ulong(row0 + r_local + r) * n_grps + g_out] = all_fin
                ? GgufXMeta32{ am * (1.0f / 127.0f), short(qlo), short(qhi) }
                : GgufXMeta32{ gf_nax_nan_f32(), short(0), short(0) };
        }
    }
}

/* 7B-7. Grouped-3D GGUF MoE INT8 NAX Down Projection (BM=64, BN=64, BK=64 DB 1-barrier, 13.0 KiB TG!) */
kernel void be_m5_moe_dn_gguf_i8_nax(
    device const uint8_t *w [[buffer(0)]],
    device const GfNaxIqGrids *iq_gr [[buffer(1)]],
    device const int8_t *act_xq [[buffer(2)]],
    device const GgufXMeta32 *act_xmeta [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]],
    device const uint *total_tiles [[buffer(5)]],
    device float *sdn [[buffer(6)]],
    constant GfNaxMoeGrpP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BK_PAD = 80u, TILE_SZ = 64u * BK_PAD;
    threadgroup int8_t Ws[2 * TILE_SZ] __attribute__((aligned(16)));      /* 10,240 B */
    threadgroup GfBlkMeta32 Meta[2 * 128] __attribute__((aligned(16)));   /*  3,072 B -> 13.0 KiB! */

    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 64u);
    if (rc == 0u) return;
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    const uint groups = p.K >> 5u;
    const uint n_iters = (groups + 1u) >> 1u;

    const uint lr = tid >> 1u, sub = tid & 1u;
    const uint gr = n0 + lr;
    const bool vr = (gr < p.N);
    device const uint8_t *wrow = w + (ulong(eid) * p.N + (vr ? gr : 0u)) * ulong(p.bsz_row);

    uint4 rq0 = uint4(0u), rq1 = uint4(0u);
    GfBlkMeta32 rmeta = {0.0f, 0.0f, 0.0f};
    #define GF_MOEDN_FETCH(IT_V) do { \
        uint g32_f = (IT_V) * 2u + sub; \
        if (vr && g32_f < groups) { gf_nax_decode_block32_i8(gt, wrow, iq_gr, g32_f * 32u, rq0, rq1, rmeta); } \
        else { rq0 = uint4(0u); rq1 = uint4(0u); rmeta = GfBlkMeta32{0.0f, 0.0f, 0.0f}; } \
    } while (0)
    #define GF_MOEDN_STORE(BUF_V) do { \
        threadgroup uint8_t *dst = (threadgroup uint8_t *)(Ws + (BUF_V) * TILE_SZ + lr * BK_PAD + sub * 32u); \
        *(threadgroup uint4 *)(dst + 0u)  = rq0; \
        *(threadgroup uint4 *)(dst + 16u) = rq1; \
        Meta[(BUF_V) * 128u + lr * 2u + sub] = rmeta; \
    } while (0)

    const short2 sc = gf_nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint r_local = sg * 16u;
    const bool sg_act = (r_local < rc);
    const uint rows_v = sg_act ? min(16u, rc - r_local) : 1u;
    const uint rl0 = r_local + fm, rl1 = rl0 + 8u;
    const bool vr0 = (rl0 < rc), vr1 = (rl1 < rc);
    device const GgufXMeta32 *xm0_p = act_xmeta + ulong(row0 + (vr0 ? rl0 : 0u)) * groups;
    device const GgufXMeta32 *xm1_p = act_xmeta + ulong(row0 + (vr1 ? rl1 : 0u)) * groups;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ext = dextents<int, 2>; using a_ten = tensor<device int8_t, a_ext, tensor_inline>;
    using b_ext = extents<int, 32, 64>; using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    vec<float, 8> a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
    bool nan0 = false, nan1 = false;

    GF_MOEDN_FETCH(0u); GF_MOEDN_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < n_iters; ++it) {
        uint cur = it & 1u, nxt = cur ^ 1u;
        bool more = (it + 1u < n_iters);
        if (more) GF_MOEDN_FETCH(it + 1u);
        if (sg_act) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                uint g32 = it * 2u + s;
                if (g32 < groups) {
                    a_ten tA((device int8_t *)(act_xq + ulong(row0 + r_local) * p.K + g32 * 32u), dextents<int, 2>(32, int(rows_v)), array<int, 2>{1, int(p.K)});
                    b_ten tB(Ws + cur * TILE_SZ + s * 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
                    op.run(tA, tB, ct);

                    GgufXMeta32 m0v = vr0 ? xm0_p[g32] : GgufXMeta32{0.0f, 0, 0};
                    GgufXMeta32 m1v = vr1 ? xm1_p[g32] : GgufXMeta32{0.0f, 0, 0};
                    if (vr0 && !gf_nax_is_finite(m0v.scale)) nan0 = true;
                    if (vr1 && !gf_nax_is_finite(m1v.scale)) nan1 = true;
                    float x0_lo = m0v.scale * float(m0v.qsum_lo), x0_hi = m0v.scale * float(m0v.qsum_hi);
                    float x1_lo = m1v.scale * float(m1v.qsum_lo), x1_hi = m1v.scale * float(m1v.qsum_hi);
                    threadgroup const GfBlkMeta32 *mp = Meta + cur * 128u;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        GfBlkMeta32 w0 = mp[(fn + c) * 2u + s];
                        GfBlkMeta32 w1 = mp[(16u + fn + c) * 2u + s];
                        GfBlkMeta32 w2 = mp[(32u + fn + c) * 2u + s];
                        GfBlkMeta32 w3 = mp[(48u + fn + c) * 2u + s];
                        a0[c]      = fma(float(ct[c]),       m0v.scale * w0.wsc, fma(x0_lo, w0.blo, fma(x0_hi, w0.bhi, a0[c])));
                        a0[4u + c] = fma(float(ct[4u + c]),  m1v.scale * w0.wsc, fma(x1_lo, w0.blo, fma(x1_hi, w0.bhi, a0[4u + c])));
                        a1[c]      = fma(float(ct[8u + c]),  m0v.scale * w1.wsc, fma(x0_lo, w1.blo, fma(x0_hi, w1.bhi, a1[c])));
                        a1[4u + c] = fma(float(ct[12u + c]), m1v.scale * w1.wsc, fma(x1_lo, w1.blo, fma(x1_hi, w1.bhi, a1[4u + c])));
                        a2[c]      = fma(float(ct[16u + c]), m0v.scale * w2.wsc, fma(x0_lo, w2.blo, fma(x0_hi, w2.bhi, a2[c])));
                        a2[4u + c] = fma(float(ct[20u + c]), m1v.scale * w2.wsc, fma(x1_lo, w2.blo, fma(x1_hi, w2.bhi, a2[4u + c])));
                        a3[c]      = fma(float(ct[24u + c]), m0v.scale * w3.wsc, fma(x0_lo, w3.blo, fma(x0_hi, w3.bhi, a3[c])));
                        a3[4u + c] = fma(float(ct[28u + c]), m1v.scale * w3.wsc, fma(x1_lo, w3.blo, fma(x1_hi, w3.bhi, a3[4u + c])));
                    }
                }
            }
        }
        if (more) GF_MOEDN_STORE(nxt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef GF_MOEDN_FETCH
    #undef GF_MOEDN_STORE

    if (!sg_act) return;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        vec<float, 8> an = (n == 0u) ? a0 : ((n == 1u) ? a1 : ((n == 2u) ? a2 : a3));
        uint cn = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn_i = cn + c;
            if (gn_i < p.N) {
                if (vr0) sdn[ulong(row0 + rl0) * p.N + gn_i] = nan0 ? gf_nax_nan_f32() : an[c];
                if (vr1) sdn[ulong(row0 + rl1) * p.N + gn_i] = nan1 ? gf_nax_nan_f32() : an[4u + c];
            }
        }
    }
}

/* 7B-8. 1-Pass Split-K-4-SG Direct INT8 x INT8 -> INT32 NAX GGUF Verify Kernel (BM=16 x BN=32 x BK=128, 6.2 KiB GOLD!)
 *   - 4 simdgroups split BK=128 (each sg runs 1x 16x32x32 NAX per K=128 step -> 2x fewer barriers, 3.2x wave fill on M5 Max!)
 *   - 1 inline decode site -> low regs, eliminates sX cast & barrier, 0 bank conflicts! */
kernel void be_m5_gguf_v16_nax(
    device const uint8_t *w [[buffer(0)]], device const GfNaxIqGrids *iq_gr [[buffer(1)]],
    device const int8_t *x_i8 [[buffer(2)]], device const GgufXMeta32 *xmeta [[buffer(3)]],
    device const float *bias [[buffer(4)]], device float *y [[buffer(5)]],
    constant GfNaxDenseP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BK_PAD = 144u; /* 128 + 16 pad (16B aligned, 0 bank conflicts!) */
    threadgroup int8_t Ws[32u * BK_PAD] __attribute__((aligned(16))); /* 4,608 B (>= 4,096 B reduce reuse!) */
    threadgroup float mWsc[136u] __attribute__((aligned(16)));        /*   544 B */
    threadgroup float mBlo[136u] __attribute__((aligned(16)));        /*   544 B */
    threadgroup float mBhi[136u] __attribute__((aligned(16)));        /*   544 B -> 6,240 B (6.1 KiB GOLD!) */
    const uint n0 = tgid.x * 32u, m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint rows = min(16u, p.M - m0);
    const uint gt = (FC_DEQ_KIND != 0u) ? FC_DEQ_KIND : p.gt;
    const uint groups = p.K >> 5u;

    /* 128 threads = 32 rows x 4 G32 blocks = 4,096 INT8 weights per K=128 step! */
    const uint lr = tid >> 2u, sub = tid & 3u;
    const uint gn_l = min(n0 + lr, p.N - 1u);
    const bool vr_l = (n0 + lr < p.N);
    device const uint8_t *wrow = w + ulong(gn_l) * ulong(p.bsz_row);

    const short2 sc = gf_nax_frag_coord(lane);
    const uint fm = uint(sc.y), fn = uint(sc.x);
    const uint rm0 = m0 + fm, rm1 = rm0 + 8u;
    const bool vr0 = (rm0 < p.M), vr1 = (rm1 < p.M);
    device const GgufXMeta32 *xm0_p = xmeta + ulong(vr0 ? rm0 : (p.M - 1u)) * groups;
    device const GgufXMeta32 *xm1_p = xmeta + ulong(vr1 ? rm1 : (p.M - 1u)) * groups;

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, metal::execution_simdgroup> op;
    using a_ten = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using b_ext = extents<int, 32, 32>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct = op.get_destination_cooperative_tensor<a_ten, b_ten, int32_t>();

    vec<float, 8> a0(0.0f), a1(0.0f);
    bool nan0 = false, nan1 = false;

    for (uint g0 = 0u; g0 < groups; g0 += 4u) {
        uint g32_f = g0 + sub;
        uint4 rq0 = uint4(0u), rq1 = uint4(0u);
        GfBlkMeta32 rmeta = {0.0f, 0.0f, 0.0f};
        if (vr_l && g32_f < groups) {
            gf_nax_decode_block32_i8(gt, wrow, iq_gr, g32_f * 32u, rq0, rq1, rmeta);
        }
        threadgroup uint8_t *dst = (threadgroup uint8_t *)(Ws + lr * BK_PAD + sub * 32u);
        *(threadgroup uint4 *)(dst + 0u)  = rq0;
        *(threadgroup uint4 *)(dst + 16u) = rq1;
        uint midx = sub * 34u + lr;
        mWsc[midx] = rmeta.wsc; mBlo[midx] = rmeta.blo; mBhi[midx] = rmeta.bhi;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g32 = g0 + sg;
        if (g32 < groups) {
            a_ten tA((device int8_t *)(x_i8 + ulong(m0) * p.K + g32 * 32u), dextents<int, 2>(32, int(rows)), array<int, 2>{1, int(p.K)});
            b_ten tB(Ws + sg * 32u, b_ext(), array<int, 2>{1, int(BK_PAD)});
            op.run(tA, tB, ct);

            GgufXMeta32 m0v = vr0 ? xm0_p[g32] : GgufXMeta32{0.0f, 0, 0};
            GgufXMeta32 m1v = vr1 ? xm1_p[g32] : GgufXMeta32{0.0f, 0, 0};
            if (vr0 && !gf_nax_is_finite(m0v.scale)) nan0 = true;
            if (vr1 && !gf_nax_is_finite(m1v.scale)) nan1 = true;
            float x0_lo = m0v.scale * float(m0v.qsum_lo), x0_hi = m0v.scale * float(m0v.qsum_hi);
            float x1_lo = m1v.scale * float(m1v.qsum_lo), x1_hi = m1v.scale * float(m1v.qsum_hi);
            uint mb0 = sg * 34u + fn, mb1 = mb0 + 16u;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                float wsc0 = mWsc[mb0 + c], blo0 = mBlo[mb0 + c], bhi0 = mBhi[mb0 + c];
                float wsc1 = mWsc[mb1 + c], blo1 = mBlo[mb1 + c], bhi1 = mBhi[mb1 + c];
                a0[c]      = fma(float(ct[c]),       m0v.scale * wsc0, fma(x0_lo, blo0, fma(x0_hi, bhi0, a0[c])));
                a0[4u + c] = fma(float(ct[4u + c]),  m1v.scale * wsc0, fma(x1_lo, blo0, fma(x1_hi, bhi0, a0[4u + c])));
                a1[c]      = fma(float(ct[8u + c]),  m0v.scale * wsc1, fma(x0_lo, blo1, fma(x0_hi, bhi1, a1[c])));
                a1[4u + c] = fma(float(ct[12u + c]), m1v.scale * wsc1, fma(x1_lo, blo1, fma(x1_hi, bhi1, a1[4u + c])));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Reduce 4 split-K simdgroups in-place inside Ws (reused as 2x 16x32 float = 4,096 B <= 4,608 B!) */
    threadgroup float *sRed = (threadgroup float *)Ws;
    if (sg >= 2u) {
        threadgroup float *rbase = sRed + (sg - 2u) * 512u;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            rbase[fm * 32u + fn + c]              = nan0 ? gf_nax_nan_f32() : a0[c];
            rbase[(fm + 8u) * 32u + fn + c]       = nan1 ? gf_nax_nan_f32() : a0[4u + c];
            rbase[fm * 32u + 16u + fn + c]        = nan0 ? gf_nax_nan_f32() : a1[c];
            rbase[(fm + 8u) * 32u + 16u + fn + c] = nan1 ? gf_nax_nan_f32() : a1[4u + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        threadgroup float *rpeer = sRed + sg * 512u;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            a0[c]      = (nan0 ? gf_nax_nan_f32() : a0[c])      + rpeer[fm * 32u + fn + c];
            a0[4u + c] = (nan1 ? gf_nax_nan_f32() : a0[4u + c]) + rpeer[(fm + 8u) * 32u + fn + c];
            a1[c]      = (nan0 ? gf_nax_nan_f32() : a1[c])      + rpeer[fm * 32u + 16u + fn + c];
            a1[4u + c] = (nan1 ? gf_nax_nan_f32() : a1[4u + c]) + rpeer[(fm + 8u) * 32u + 16u + fn + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            sRed[fm * 32u + fn + c]              = a0[c];
            sRed[(fm + 8u) * 32u + fn + c]       = a0[4u + c];
            sRed[fm * 32u + 16u + fn + c]        = a1[c];
            sRed[(fm + 8u) * 32u + 16u + fn + c] = a1[4u + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            uint gn0 = n0 + fn + c, gn1 = n0 + 16u + fn + c;
            if (gn0 < p.N) {
                float bv = ((p.flags & 1u) != 0u) ? bias[gn0] : 0.0f;
                if (vr0) y[ulong(rm0) * p.N + gn0] = a0[c]      + sRed[fm * 32u + fn + c] + bv;
                if (vr1) y[ulong(rm1) * p.N + gn0] = a0[4u + c] + sRed[(fm + 8u) * 32u + fn + c] + bv;
            }
            if (gn1 < p.N) {
                float bv = ((p.flags & 1u) != 0u) ? bias[gn1] : 0.0f;
                if (vr0) y[ulong(rm0) * p.N + gn1] = a1[c]      + sRed[fm * 32u + 16u + fn + c] + bv;
                if (vr1) y[ulong(rm1) * p.N + gn1] = a1[4u + c] + sRed[(fm + 8u) * 32u + 16u + fn + c] + bv;
            }
        }
    }
}
)MSL";

/* Host ABI structs & GGUF codec metadata helpers for grouped-3D MoE */
struct BeGfMoeGrpP {
    uint32_t tk;
    uint32_t N;
    uint32_t K;
    uint32_t gt;
    uint32_t bsz_row;
    uint32_t ak;
};

struct BeGfMoeUnsortP {
    uint32_t M;
    uint32_t H;
    uint32_t top_k;
    float routed_scale;
    uint32_t has_shared;
    uint32_t has_shared_gate;
};

struct BeGfM3V29eP {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t gt;
    uint32_t bsz_row;
    uint32_t has_bias;
};

struct BeGfNaxQuantP {
    uint32_t M;
    uint32_t K;
    uint32_t outlier_gate;
    uint32_t _pad;
};

struct BeGfNaxDenseP {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t gt;
    uint32_t bsz_row;
    uint32_t flags;
};

struct BeGfNaxMoeGatherP {
    uint32_t tot_slots;
    uint32_t tk;
    uint32_t K;
    uint32_t _pad;
};

static inline uint32_t be_gguf_kind_to_gt(uint32_t kind, uint32_t ext_gt = 0u) {
    switch (kind) {
        case 5u:  return 2u;   /* Q4_0 */
        case 13u: return 3u;   /* Q4_1 */
        case 6u:  return 6u;   /* Q5_0 */
        case 14u: return 7u;   /* Q5_1 */
        case 7u:  return 8u;   /* Q8_0 */
        case 15u: return 10u;  /* Q2_K */
        case 16u: return 11u;  /* Q3_K */
        case 8u:  return 12u;  /* Q4_K */
        case 9u:  return 13u;  /* Q5_K */
        case 10u: return 14u;  /* Q6_K */
        case 12u: return 20u;  /* IQ4_NL */
        case 19u: return ext_gt;
        default:  return 0u;
    }
}

static inline uint32_t be_gguf_row_bytes(uint32_t gt, uint32_t K) {
    switch (gt) {
        case 2u:  return (K >> 5u) * 18u;   /* Q4_0 */
        case 3u:  return (K >> 5u) * 20u;   /* Q4_1 */
        case 6u:  return (K >> 5u) * 22u;   /* Q5_0 */
        case 7u:  return (K >> 5u) * 24u;   /* Q5_1 */
        case 8u:  return (K >> 5u) * 34u;   /* Q8_0 */
        case 10u: return (K >> 8u) * 84u;   /* Q2_K */
        case 11u: return (K >> 8u) * 110u;  /* Q3_K */
        case 12u: return (K >> 8u) * 144u;  /* Q4_K */
        case 13u: return (K >> 8u) * 176u;  /* Q5_K */
        case 14u: return (K >> 8u) * 210u;  /* Q6_K */
        case 16u: return (K >> 8u) * 66u;   /* IQ2_XXS */
        case 17u: return (K >> 8u) * 74u;   /* IQ2_XS */
        case 18u: return (K >> 8u) * 98u;   /* IQ3_XXS */
        case 19u: return (K >> 8u) * 50u;   /* IQ1_S */
        case 20u: return (K >> 5u) * 18u;   /* IQ4_NL */
        case 21u: return (K >> 8u) * 110u;  /* IQ3_S */
        case 22u: return (K >> 8u) * 82u;   /* IQ2_S */
        case 23u: return (K >> 8u) * 136u;  /* IQ4_XS */
        case 29u: return (K >> 8u) * 56u;   /* IQ1_M */
        case 34u: return (K >> 8u) * 54u;   /* TQ1_0 */
        case 35u: return (K >> 8u) * 66u;   /* TQ2_0 */
        case 39u: return (K >> 5u) * 17u;   /* MXFP4 */
        case 41u: return (K >> 7u) * 18u;   /* Q1_0 */
        default:  return 0u;
    }
}

static inline const char *be_gguf_gt_name(uint32_t gt) {
    switch (gt) {
        case 2u:  return "Q4_0";
        case 3u:  return "Q4_1";
        case 6u:  return "Q5_0";
        case 7u:  return "Q5_1";
        case 8u:  return "Q8_0";
        case 10u: return "Q2_K";
        case 11u: return "Q3_K";
        case 12u: return "Q4_K";
        case 13u: return "Q5_K";
        case 14u: return "Q6_K";
        case 16u: return "IQ2_XXS";
        case 17u: return "IQ2_XS";
        case 18u: return "IQ3_XXS";
        case 19u: return "IQ1_S";
        case 20u: return "IQ4_NL";
        case 21u: return "IQ3_S";
        case 22u: return "IQ2_S";
        case 23u: return "IQ4_XS";
        case 29u: return "IQ1_M";
        case 34u: return "TQ1_0";
        case 35u: return "TQ2_0";
        case 39u: return "MXFP4";
        case 41u: return "Q1_0";
        default:  return "UNKNOWN";
    }
}

struct MetalGgufFp4Engine {
    id<MTLDevice> dev_ = nil;
    id<MTLLibrary> lib_base_ = nil;
    id<MTLLibrary> lib_nax_ = nil;
    BeMetalAotLibraryCache *aot_cache_ = nullptr;
    std::unique_ptr<BeMetalAotLibraryCache> owned_aot_;
    bool has_m5_nax = false;

    id<MTLComputePipelineState> p_deq_fp4_row_i8 = nil;
    id<MTLComputePipelineState> p_deq_fp8_row_i8 = nil;
    id<MTLComputePipelineState> p_deq_gguf_row_i8[24] = {nil};
    id<MTLComputePipelineState> p_gemv_fp4_fast = nil;
    id<MTLComputePipelineState> p_qmm_fp4_bm8 = nil;
    id<MTLComputePipelineState> p_qmm_fp8_bm8 = nil;
    id<MTLComputePipelineState> p_gemv_q4k_fast = nil;
    id<MTLComputePipelineState> p_gemv_q6k_fast = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_4r = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_sk4 = nil;
    id<MTLComputePipelineState> p_fgu_q8_0_fast = nil;
    id<MTLComputePipelineState> p_qmv_multi2_q8_0 = nil;
    id<MTLComputePipelineState> p_qmv_multi3_q8_0 = nil;
    id<MTLComputePipelineState> p_qmv_multi2_sk4_q8_0 = nil;
    id<MTLComputePipelineState> p_qmv_multi3_sk4_q8_0 = nil;
    id<MTLComputePipelineState> p_m3_cast_x_h16_pad = nil;
    id<MTLComputePipelineState> p_m3_q8_0_xh_64x64 = nil;
    id<MTLComputePipelineState> p_m3_fgu_q8_0_xh_64x32 = nil;
    /* Sprint 42A: Non-Q8_0 GGUF SOL M=1 Decode (sk4, multi2/3 QKV, 2r/new FGUs, Fused LM-Head Argmax) */
    id<MTLComputePipelineState> p_gemv_q4k_sk4 = nil;
    id<MTLComputePipelineState> p_qmv_multi2_q4k = nil;
    id<MTLComputePipelineState> p_qmv_multi3_q4k = nil;
    id<MTLComputePipelineState> p_qmv_multi2_sk4_q4k = nil;
    id<MTLComputePipelineState> p_qmv_multi3_sk4_q4k = nil;
    id<MTLComputePipelineState> p_fgu_q4k_2r = nil;
    id<MTLComputePipelineState> p_fgu_q4k_sk4 = nil;
    id<MTLComputePipelineState> p_gemv_q6k_sk4 = nil;
    id<MTLComputePipelineState> p_qmv_multi2_q6k = nil;
    id<MTLComputePipelineState> p_qmv_multi3_q6k = nil;
    id<MTLComputePipelineState> p_qmv_multi2_sk4_q6k = nil;
    id<MTLComputePipelineState> p_qmv_multi3_sk4_q6k = nil;
    id<MTLComputePipelineState> p_fgu_q6k_2r = nil;
    id<MTLComputePipelineState> p_fgu_q6k_sk4 = nil;
    id<MTLComputePipelineState> p_gemv_q5k_sk4 = nil;
    id<MTLComputePipelineState> p_fgu_q5k_sk4 = nil;
    id<MTLComputePipelineState> p_gemv_iq4nl_sk4 = nil;
    id<MTLComputePipelineState> p_gemv_iq4xs_sk4 = nil;
    id<MTLComputePipelineState> p_qmv_multi2_iq4xs = nil;
    id<MTLComputePipelineState> p_qmv_multi3_iq4xs = nil;
    id<MTLComputePipelineState> p_qmv_multi2_sk4_iq4xs = nil;
    id<MTLComputePipelineState> p_qmv_multi3_sk4_iq4xs = nil;
    id<MTLComputePipelineState> p_fgu_iq4xs_2r = nil;
    id<MTLComputePipelineState> p_fgu_iq4xs_sk4 = nil;
    id<MTLComputePipelineState> p_gemv_iq2xxs_sk4 = nil;
    id<MTLComputePipelineState> p_qmv_multi2_sk4_iq2xxs = nil;
    id<MTLComputePipelineState> p_qmv_multi3_sk4_iq2xxs = nil;
    id<MTLComputePipelineState> p_fgu_iq2xxs_fast = nil;
    id<MTLComputePipelineState> p_fgu_iq3xxs_fast = nil;
    id<MTLComputePipelineState> p_gemv_iq3s_sk4 = nil;
    id<MTLComputePipelineState> p_qmv_multi2_sk4_iq3s = nil;
    id<MTLComputePipelineState> p_qmv_multi3_sk4_iq3s = nil;
    id<MTLComputePipelineState> p_fgu_iq3s_sk4 = nil;
    id<MTLComputePipelineState> p_fgu_iq3s_fast = nil;
    id<MTLComputePipelineState> p_fgu_iq2s_fast = nil;
    id<MTLComputePipelineState> p_gemv_tq1_0_sk4 = nil;
    id<MTLComputePipelineState> p_fgu_tq1_0_fast = nil;
    id<MTLComputePipelineState> p_lmhead_argmax_q6k = nil;
    id<MTLComputePipelineState> p_lmhead_argmax_q4k = nil;
    id<MTLComputePipelineState> p_lmhead_argmax_q5k = nil;
    id<MTLComputePipelineState> p_m3_gguf_v29e_xh_64[44] = {nil};
    id<MTLComputePipelineState> p_m3_gguf_v29e_fgu_xh[44] = {nil};
    id<MTLComputePipelineState> p_nax_gguf_fullk_fgu_64[44] = {nil};
    id<MTLComputePipelineState> p_nax_gguf_fullk_fgu_128[44] = {nil};
    id<MTLComputePipelineState> p_gemv_q6k_4r = nil;
    id<MTLComputePipelineState> p_gemv_q5k_4r = nil;
    id<MTLComputePipelineState> p_gemv_iq4nl_fast = nil;
    id<MTLComputePipelineState> p_gemv_iq2xxs_fast = nil;
    id<MTLComputePipelineState> p_gemv_iq3xxs_fast = nil;
    id<MTLComputePipelineState> p_gemv_iq3xxs_sk4 = nil;
    id<MTLComputePipelineState> p_gemv_iq4xs_fast = nil;
    id<MTLComputePipelineState> p_gguf_verify16_iq4xs = nil;
    id<MTLComputePipelineState> p_fgu_iq4xs_fast = nil;
    id<MTLComputePipelineState> p_m3_iq4xs_h8x8 = nil;
    id<MTLComputePipelineState> p_qmm_q4k_bm8 = nil;
    id<MTLComputePipelineState> p_fgu_q4k_fast = nil;
    id<MTLComputePipelineState> p_fgu_iq4nl_fast = nil;
    id<MTLComputePipelineState> p_fgu_fp4_fast = nil;
    id<MTLComputePipelineState> p_embed_gguf = nil;
    id<MTLComputePipelineState> p_ple_gguf_vram_hash_gather = nil;
    id<MTLComputePipelineState> p_moe_fp4_gu = nil;
    id<MTLComputePipelineState> p_moe_fp4_dn = nil;
    id<MTLComputePipelineState> p_moe_off_fp4_micro_gu = nil;
    id<MTLComputePipelineState> p_moe_off_fp4_micro_dn = nil;
    id<MTLComputePipelineState> p_moe_mxfp8_gu = nil;
    id<MTLComputePipelineState> p_moe_mxfp8_dn = nil;
    id<MTLComputePipelineState> p_moe_gguf_gu = nil;
    id<MTLComputePipelineState> p_moe_gguf_dn = nil;
    id<MTLComputePipelineState> p_moe_gguf_gu_fc[44] = {nil};
    id<MTLComputePipelineState> p_moe_gguf_dn_fc[44] = {nil};
    id<MTLComputePipelineState> p_sc_prefill_par = nil;
    id<MTLComputePipelineState> p_sc_save_st = nil;
    id<MTLComputePipelineState> p_m3_q4k_sg32 = nil;
    id<MTLComputePipelineState> p_m3_q6k_sg32 = nil;
    id<MTLComputePipelineState> p_m3_iq4nl_sg32 = nil;
    id<MTLComputePipelineState> p_m3_fp4_sg32 = nil;
    id<MTLComputePipelineState> p_m3_jh2_sg32 = nil;
    id<MTLComputePipelineState> p_m3_aff_h8x8[9] = {nil};
    id<MTLComputePipelineState> p_m3_bf16_h8x8 = nil;
    id<MTLComputePipelineState> p_m3_q8_0_h8x8 = nil;
    id<MTLComputePipelineState> p_m3_q5k_h8x8 = nil;
    id<MTLComputePipelineState> p_m3_q3k_h8x8 = nil;
    id<MTLComputePipelineState> p_m3_q2k_h8x8 = nil;
    id<MTLComputePipelineState> p_m3_iq4nl_h8x8 = nil;
    id<MTLComputePipelineState> p_m3_fp8_h8x8 = nil;
    id<MTLComputePipelineState> p_m3_fp4_h8x8 = nil;
    id<MTLComputePipelineState> p_m3_jh2_h8x8 = nil;
    id<MTLComputePipelineState> p_m3_jh_rot_h8x8 = nil;
    id<MTLComputePipelineState> p_gguf_verify16_q4k = nil;
    id<MTLComputePipelineState> p_gguf_verify16_q6k = nil;
    id<MTLComputePipelineState> p_gguf_verify16_q8_0 = nil;
    id<MTLComputePipelineState> p_m3_moe_gu_aff[9] = {nil};
    id<MTLComputePipelineState> p_m3_moe_dn_aff[9] = {nil};
    id<MTLComputePipelineState> p_m3_moe_gu_jh2 = nil;
    id<MTLComputePipelineState> p_m3_moe_dn_jh2 = nil;
    id<MTLComputePipelineState> p_m3_moe_dn_jh3 = nil;
    id<MTLComputePipelineState> p_m3_moe_gu_bf16 = nil;
    id<MTLComputePipelineState> p_m3_moe_dn_bf16 = nil;
    id<MTLComputePipelineState> p_m3_moe_gu_fp4 = nil;
    id<MTLComputePipelineState> p_m3_moe_dn_fp4 = nil;
    id<MTLComputePipelineState> p_lerp_f32 = nil;
    id<MTLComputePipelineState> p_scale_f32 = nil;
    id<MTLComputePipelineState> p_moe_scale_w = nil;
    /* Wave 16B: Full remaining GGUF vectorized 4-row decode GEMVs + Universal M3.2 half8x8 GGUF_EXT prefill */
    id<MTLComputePipelineState> p_gemv_q4_1_fast = nil;
    id<MTLComputePipelineState> p_gemv_q5_0_fast = nil;
    id<MTLComputePipelineState> p_gemv_q5_1_fast = nil;
    id<MTLComputePipelineState> p_gemv_iq3s_fast = nil;
    id<MTLComputePipelineState> p_gemv_iq2xs_fast = nil;
    id<MTLComputePipelineState> p_gemv_iq2s_fast = nil;
    id<MTLComputePipelineState> p_gemv_iq1s_fast = nil;
    id<MTLComputePipelineState> p_gemv_iq1m_fast = nil;
    id<MTLComputePipelineState> p_gemv_tq1_0_fast = nil;
    id<MTLComputePipelineState> p_gemv_tq2_0_fast = nil;
    id<MTLComputePipelineState> p_gemv_mxfp4_fast = nil;
    id<MTLComputePipelineState> p_gemv_q2k_fast = nil;
    id<MTLComputePipelineState> p_gemv_q3k_fast = nil;
    id<MTLComputePipelineState> p_gemv_q5k_fast = nil;
    id<MTLComputePipelineState> p_fgu_mxfp4_fast = nil;
    id<MTLComputePipelineState> p_fgu_q2k_fast = nil;
    id<MTLComputePipelineState> p_fgu_q3k_fast = nil;
    id<MTLComputePipelineState> p_fgu_q5k_fast = nil;
    id<MTLComputePipelineState> p_fgu_q6k_fast = nil;
    id<MTLComputePipelineState> p_gemv_q1_0_fast = nil;
    id<MTLComputePipelineState> p_qmm_q1_0_bm8 = nil;
    id<MTLComputePipelineState> p_fgu_q1_0_fast = nil;
    id<MTLComputePipelineState> p_m3_gguf_ext_h8x8 = nil;
    /* Grouped-3D GGUF MoE Prefill PSOs (indexed by canonical ggml_type 0..43; 0 = generic fallback) */
    id<MTLComputePipelineState> p_m3_moe_gu_gguf[44] = {nil};
    id<MTLComputePipelineState> p_m3_moe_dn_gguf[44] = {nil};
    id<MTLComputePipelineState> p_m5_moe_gu_gguf[44] = {nil};
    id<MTLComputePipelineState> p_m5_moe_dn_gguf[44] = {nil};
    id<MTLComputePipelineState> p_moe_off_gu_gguf_fc[44] = {nil};
    id<MTLComputePipelineState> p_moe_off_dn_gguf_fc[44] = {nil};
    id<MTLComputePipelineState> p_moe_gguf_unsort_comb = nil;

    /* Wave 29E: Universal M3.2 h8x8 (32x64 & 64x64), Universal 0-ULP Verify16,
     *   1-Pass Zero-b_nax_w GGUF INT8 NAX (Full-K + G32) & Grouped-3D MoE INT8 NAX! */
    id<MTLComputePipelineState> p_gguf_verify16_q5k = nil;
    id<MTLComputePipelineState> p_gguf_verify16_iq4nl = nil;
    id<MTLComputePipelineState> p_gguf_verify16_univ[44] = {nil};
    id<MTLComputePipelineState> p_m3_gguf_v29e_32x64[44] = {nil};
    id<MTLComputePipelineState> p_m3_gguf_v29e_64x64[44] = {nil};
    id<MTLComputePipelineState> p_nax_gguf_quant_row_kl = nil;
    id<MTLComputePipelineState> p_nax_gguf_quant_g32 = nil;
    id<MTLComputePipelineState> p_nax_moe_gather_quant_g32 = nil;
    id<MTLComputePipelineState> p_nax_gguf_fullk_64[44] = {nil};
    id<MTLComputePipelineState> p_nax_gguf_fullk_128[44] = {nil};
    id<MTLComputePipelineState> p_nax_gguf_g32_64[44] = {nil};
    id<MTLComputePipelineState> p_nax_gguf_g32_128[44] = {nil};
    id<MTLComputePipelineState> p_nax_gguf_v16[44] = {nil};
    id<MTLComputePipelineState> p_nax_moe_gu_gguf_i8[44] = {nil};
    id<MTLComputePipelineState> p_nax_moe_dn_gguf_i8[44] = {nil};

    /* Lazily allocated activation-quantization scratch (ZERO b_nax_w!) */
    id<MTLBuffer> b_v29e_xq_ = nil;
    id<MTLBuffer> b_v29e_xsc_ = nil;
    id<MTLBuffer> b_v29e_ocol_ = nil;
    id<MTLBuffer> b_v29e_oval_ = nil;
    id<MTLBuffer> b_v29e_xm32_ = nil;
    id<MTLBuffer> b_v29e_moe_xq_ = nil;
    id<MTLBuffer> b_v29e_moe_xm_ = nil;
    id<MTLBuffer> b_v29e_moe_axq_ = nil;
    id<MTLBuffer> b_v29e_moe_axm_ = nil;
    id<MTLBuffer> b_v29e_dummy_ = nil;
    id<MTLBuffer> b_m3_xh_ = nil;
    size_t m3_xh_cap_ = 0u;
    id<MTLComputeCommandEncoder> m3_xh_enc_ = nil;
    id<MTLBuffer> m3_xh_src_buf_ = nil;
    NSUInteger m3_xh_src_off_ = 0u;
    uint32_t m3_xh_src_M_ = 0u, m3_xh_src_K_ = 0u;
    /* Sprint 42A: Coherent x-quantization cache across Q/K/V and Gate/Up on M5 NAX */
    id<MTLComputeCommandEncoder> v29e_xq_enc_ = nil;
    id<MTLBuffer> v29e_xq_src_buf_ = nil;
    NSUInteger v29e_xq_src_off_ = 0u;
    uint32_t v29e_xq_src_M_ = 0u, v29e_xq_src_K_ = 0u, v29e_xq_mode_ = 0u;
    NSMutableArray<id<MTLBuffer>> *retired_scratch_ = nil;
    size_t v29e_xq_cap_ = 0u, v29e_xsc_cap_ = 0u, v29e_xm32_cap_ = 0u;
    size_t v29e_moe_xq_cap_ = 0u, v29e_moe_axq_cap_ = 0u;

    void invalidate_x_cache(id<MTLBuffer> buf = nil) {
        if (buf == nil || buf == m3_xh_src_buf_) {
            m3_xh_enc_ = nil; m3_xh_src_buf_ = nil; m3_xh_src_off_ = 0u; m3_xh_src_M_ = 0u; m3_xh_src_K_ = 0u;
        }
        if (buf == nil || buf == v29e_xq_src_buf_) {
            v29e_xq_enc_ = nil; v29e_xq_src_buf_ = nil; v29e_xq_src_off_ = 0u; v29e_xq_src_M_ = 0u; v29e_xq_src_K_ = 0u; v29e_xq_mode_ = 0u;
        }
    }

    static inline uint32_t m3_swizzle_log(uint32_t tiles_m) {
        return (tiles_m >= 8u) ? 3u : ((tiles_m >= 4u) ? 2u : ((tiles_m >= 2u) ? 1u : 0u));
    }

    bool ensure_m3_xh_scratch(uint32_t M_pad, uint32_t K) {
        if (!dev_) return false;
        size_t need = std::max<size_t>(64u, (size_t)M_pad * (size_t)K * 2u);
        if (!b_m3_xh_ || need > m3_xh_cap_) {
            retire_scratch(b_m3_xh_);
            b_m3_xh_ = [dev_ newBufferWithLength:need options:MTLResourceStorageModePrivate];
            m3_xh_cap_ = b_m3_xh_ ? need : 0u;
            invalidate_x_cache(nil);
        }
        return b_m3_xh_ != nil;
    }

    bool prepare_m3_xh(
        id<MTLComputeCommandEncoder> enc, bool is_conc,
        id<MTLBuffer> x, NSUInteger x_off, uint32_t M, uint32_t K, bool allow_x_cache)
    {
        if (!p_m3_cast_x_h16_pad || ((K & 3u) != 0u)) return false;
        const uint32_t M_pad = (M + 63u) & ~63u;
        if (!ensure_m3_xh_scratch(M_pad, K)) return false;
        const bool hit = allow_x_cache && (m3_xh_enc_ == enc) && (m3_xh_src_buf_ == x) &&
                         (m3_xh_src_off_ == x_off) && (m3_xh_src_M_ == M) && (m3_xh_src_K_ == K);
        if (hit) return true;
        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        uint32_t d4[4] = { M, K, M_pad, 0u };
        [enc setComputePipelineState:p_m3_cast_x_h16_pad];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:b_m3_xh_ offset:0 atIndex:1];
        [enc setBytes:d4 length:sizeof(d4) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(K >> 2u, M_pad, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (allow_x_cache) {
            m3_xh_enc_ = enc; m3_xh_src_buf_ = x; m3_xh_src_off_ = x_off; m3_xh_src_M_ = M; m3_xh_src_K_ = K;
        } else {
            invalidate_x_cache(nil);
        }
        return true;
    }

    void retire_scratch(id<MTLBuffer> b) {
        if (!b) return;
        if (!retired_scratch_) retired_scratch_ = [NSMutableArray new];
        [retired_scratch_ addObject:b];
    }

    id<MTLComputePipelineState> mk_fc_lib(id<MTLLibrary> L, const char *nm, uint32_t kind) {
        if (!L || !dev_) return nil;
        MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&kind type:MTLDataTypeUInt atIndex:0];
        NSError *fe = nil;
        id<MTLFunction> fn = [L newFunctionWithName:[NSString stringWithUTF8String:nm] constantValues:fcv error:&fe];
        if (!fn) {
            fprintf(stderr, "Missing GGUF FC fn %s(%u): %s\n", nm, kind, fe ? [[fe localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        NSError *pe = nil;
        id<MTLComputePipelineState> ps = [dev_ newComputePipelineStateWithFunction:fn error:&pe];
        if (!ps && pe) {
            fprintf(stderr, "GGUF PSO error %s(%u): %s\n", nm, kind, [[pe localizedDescription] UTF8String]);
        }
        return ps;
    }

    id<MTLComputePipelineState> get_m_moe_gguf_gu(uint32_t gt) {
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (idx == 0u) return p_moe_gguf_gu;
        if (!p_moe_gguf_gu_fc[idx]) p_moe_gguf_gu_fc[idx] = mk_fc_lib(lib_base_, "be_m_moe_gguf_gu", idx);
        return p_moe_gguf_gu_fc[idx] ? p_moe_gguf_gu_fc[idx] : p_moe_gguf_gu;
    }
    id<MTLComputePipelineState> get_m_moe_gguf_dn(uint32_t gt) {
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (idx == 0u) return p_moe_gguf_dn;
        if (!p_moe_gguf_dn_fc[idx]) p_moe_gguf_dn_fc[idx] = mk_fc_lib(lib_base_, "be_m_moe_gguf_dn", idx);
        return p_moe_gguf_dn_fc[idx] ? p_moe_gguf_dn_fc[idx] : p_moe_gguf_dn;
    }
    id<MTLComputePipelineState> get_m_moe_offload_gu_gguf(uint32_t gt) {
        uint32_t idx = (gt > 0u && gt < 44u) ? gt : 0u;
        if (idx == 0u) return nil;
        if (!p_moe_off_gu_gguf_fc[idx]) p_moe_off_gu_gguf_fc[idx] = mk_fc_lib(lib_base_, "be_m_moe_offload_gu_gguf", idx);
        return p_moe_off_gu_gguf_fc[idx];
    }
    id<MTLComputePipelineState> get_m_moe_offload_dn_gguf(uint32_t gt) {
        uint32_t idx = (gt > 0u && gt < 44u) ? gt : 0u;
        if (idx == 0u) return nil;
        if (!p_moe_off_dn_gguf_fc[idx]) p_moe_off_dn_gguf_fc[idx] = mk_fc_lib(lib_base_, "be_m_moe_offload_dn_gguf", idx);
        return p_moe_off_dn_gguf_fc[idx];
    }
    id<MTLComputePipelineState> get_m3_moe_gu_gguf(uint32_t gt) {
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_m3_moe_gu_gguf[idx]) p_m3_moe_gu_gguf[idx] = mk_fc_lib(lib_base_, "be_m3_moe_gu_gguf_h8x8", idx);
        return p_m3_moe_gu_gguf[idx] ? p_m3_moe_gu_gguf[idx] : p_m3_moe_gu_gguf[0];
    }
    id<MTLComputePipelineState> get_m3_moe_dn_gguf(uint32_t gt) {
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_m3_moe_dn_gguf[idx]) p_m3_moe_dn_gguf[idx] = mk_fc_lib(lib_base_, "be_m3_moe_dn_gguf_h8x8", idx);
        return p_m3_moe_dn_gguf[idx] ? p_m3_moe_dn_gguf[idx] : p_m3_moe_dn_gguf[0];
    }
    id<MTLComputePipelineState> get_m5_moe_gu_gguf(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_m5_moe_gu_gguf[idx]) p_m5_moe_gu_gguf[idx] = mk_fc_lib(lib_nax_, "be_m5_moe_gu_gguf_bm64_nax", idx);
        return p_m5_moe_gu_gguf[idx] ? p_m5_moe_gu_gguf[idx] : p_m5_moe_gu_gguf[0];
    }
    id<MTLComputePipelineState> get_m5_moe_dn_gguf(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_m5_moe_dn_gguf[idx]) p_m5_moe_dn_gguf[idx] = mk_fc_lib(lib_nax_, "be_m5_moe_dn_gguf_bm64_nax", idx);
        return p_m5_moe_dn_gguf[idx] ? p_m5_moe_dn_gguf[idx] : p_m5_moe_dn_gguf[0];
    }

    /* Wave 29E lazy FC getters */
    id<MTLComputePipelineState> get_verify16_univ(uint32_t gt) {
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_gguf_verify16_univ[idx]) p_gguf_verify16_univ[idx] = mk_fc_lib(lib_base_, "be_m_gguf_verify16_univ", idx);
        return p_gguf_verify16_univ[idx];
    }
    id<MTLComputePipelineState> get_m3_gguf_h8x8_32(uint32_t gt) {
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_m3_gguf_v29e_32x64[idx]) p_m3_gguf_v29e_32x64[idx] = mk_fc_lib(lib_base_, "be_m3_qmm_gguf_v29e_h8x8_32x64", idx);
        return p_m3_gguf_v29e_32x64[idx];
    }
    id<MTLComputePipelineState> get_m3_gguf_h8x8_64(uint32_t gt) {
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_m3_gguf_v29e_64x64[idx]) p_m3_gguf_v29e_64x64[idx] = mk_fc_lib(lib_base_, "be_m3_qmm_gguf_v29e_h8x8_64x64", idx);
        return p_m3_gguf_v29e_64x64[idx];
    }
    id<MTLComputePipelineState> get_m3_gguf_xh_64(uint32_t gt) {
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_m3_gguf_v29e_xh_64[idx]) p_m3_gguf_v29e_xh_64[idx] = mk_fc_lib(lib_base_, "be_m3_qmm_gguf_v29e_xh_64x64", idx);
        return p_m3_gguf_v29e_xh_64[idx];
    }
    id<MTLComputePipelineState> get_m3_gguf_fgu_xh_64x32(uint32_t gt) {
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_m3_gguf_v29e_fgu_xh[idx]) p_m3_gguf_v29e_fgu_xh[idx] = mk_fc_lib(lib_base_, "be_m3_fgu_gguf_v29e_xh_64x32", idx);
        return p_m3_gguf_v29e_fgu_xh[idx];
    }
    id<MTLComputePipelineState> get_nax_gguf_fullk_64(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_nax_gguf_fullk_64[idx]) p_nax_gguf_fullk_64[idx] = mk_fc_lib(lib_nax_, "be_m5_gguf_fullk_nax_64x64", idx);
        return p_nax_gguf_fullk_64[idx];
    }
    id<MTLComputePipelineState> get_nax_gguf_fullk_128(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_nax_gguf_fullk_128[idx]) p_nax_gguf_fullk_128[idx] = mk_fc_lib(lib_nax_, "be_m5_gguf_fullk_nax_128x64", idx);
        return p_nax_gguf_fullk_128[idx];
    }
    id<MTLComputePipelineState> get_nax_gguf_fullk_fgu_64(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_nax_gguf_fullk_fgu_64[idx]) p_nax_gguf_fullk_fgu_64[idx] = mk_fc_lib(lib_nax_, "be_m5_gguf_fullk_fgu_nax_64x32", idx);
        return p_nax_gguf_fullk_fgu_64[idx];
    }
    id<MTLComputePipelineState> get_nax_gguf_fullk_fgu_128(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_nax_gguf_fullk_fgu_128[idx]) p_nax_gguf_fullk_fgu_128[idx] = mk_fc_lib(lib_nax_, "be_m5_gguf_fullk_fgu_nax_128x32", idx);
        return p_nax_gguf_fullk_fgu_128[idx];
    }
    id<MTLComputePipelineState> get_nax_gguf_g32_64(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_nax_gguf_g32_64[idx]) p_nax_gguf_g32_64[idx] = mk_fc_lib(lib_nax_, "be_m5_gguf_g32_nax_64x64", idx);
        return p_nax_gguf_g32_64[idx];
    }
    id<MTLComputePipelineState> get_nax_gguf_g32_128(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_nax_gguf_g32_128[idx]) p_nax_gguf_g32_128[idx] = mk_fc_lib(lib_nax_, "be_m5_gguf_g32_nax_128x64", idx);
        return p_nax_gguf_g32_128[idx];
    }
    id<MTLComputePipelineState> get_nax_gguf_v16(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_nax_gguf_v16[idx]) p_nax_gguf_v16[idx] = mk_fc_lib(lib_nax_, "be_m5_gguf_v16_nax", idx);
        return p_nax_gguf_v16[idx];
    }
    id<MTLComputePipelineState> get_nax_moe_gu_gguf_i8(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_nax_moe_gu_gguf_i8[idx]) p_nax_moe_gu_gguf_i8[idx] = mk_fc_lib(lib_nax_, "be_m5_moe_gu_gguf_i8_nax", idx);
        return p_nax_moe_gu_gguf_i8[idx];
    }
    id<MTLComputePipelineState> get_nax_moe_dn_gguf_i8(uint32_t gt) {
        if (!lib_nax_) return nil;
        uint32_t idx = (gt < 44u) ? gt : 0u;
        if (!p_nax_moe_dn_gguf_i8[idx]) p_nax_moe_dn_gguf_i8[idx] = mk_fc_lib(lib_nax_, "be_m5_moe_dn_gguf_i8_nax", idx);
        return p_nax_moe_dn_gguf_i8[idx];
    }

    bool ensure_v29e_dense_scratch(uint32_t M, uint32_t K) {
        if (!dev_) return false;
        size_t need_xq = std::max<size_t>(64u, (size_t)M * (size_t)K);
        size_t need_xsc = std::max<size_t>(64u, (size_t)M * 4u);
        size_t need_xm = std::max<size_t>(64u, (size_t)M * (size_t)((K + 31u) >> 5u) * 8u);
        if (!b_v29e_xq_ || need_xq > v29e_xq_cap_) {
            retire_scratch(b_v29e_xq_);
            b_v29e_xq_ = [dev_ newBufferWithLength:need_xq options:MTLResourceStorageModePrivate];
            v29e_xq_cap_ = b_v29e_xq_ ? need_xq : 0u;
        }
        if (!b_v29e_xsc_ || need_xsc > v29e_xsc_cap_) {
            retire_scratch(b_v29e_xsc_); retire_scratch(b_v29e_ocol_); retire_scratch(b_v29e_oval_);
            b_v29e_xsc_ = [dev_ newBufferWithLength:need_xsc options:MTLResourceStorageModePrivate];
            b_v29e_ocol_ = [dev_ newBufferWithLength:std::max<size_t>(64u, (size_t)M * 8u) options:MTLResourceStorageModePrivate];
            b_v29e_oval_ = [dev_ newBufferWithLength:std::max<size_t>(64u, (size_t)M * 16u) options:MTLResourceStorageModePrivate];
            v29e_xsc_cap_ = (b_v29e_xsc_ && b_v29e_ocol_ && b_v29e_oval_) ? need_xsc : 0u;
        }
        if (!b_v29e_xm32_ || need_xm > v29e_xm32_cap_) {
            retire_scratch(b_v29e_xm32_);
            b_v29e_xm32_ = [dev_ newBufferWithLength:need_xm options:MTLResourceStorageModePrivate];
            v29e_xm32_cap_ = b_v29e_xm32_ ? need_xm : 0u;
        }
        return b_v29e_xq_ && b_v29e_xsc_ && b_v29e_ocol_ && b_v29e_oval_ && b_v29e_xm32_;
    }

    bool ensure_v29e_moe_scratch(uint32_t tot_slots, uint32_t K, uint32_t inter) {
        if (!dev_) return false;
        size_t need_x = std::max<size_t>(64u, (size_t)tot_slots * (size_t)K);
        size_t need_a = std::max<size_t>(64u, (size_t)tot_slots * (size_t)inter);
        if (!b_v29e_moe_xq_ || need_x > v29e_moe_xq_cap_) {
            retire_scratch(b_v29e_moe_xq_); retire_scratch(b_v29e_moe_xm_);
            b_v29e_moe_xq_ = [dev_ newBufferWithLength:need_x options:MTLResourceStorageModePrivate];
            b_v29e_moe_xm_ = [dev_ newBufferWithLength:std::max<size_t>(64u, (size_t)tot_slots * (size_t)((K + 31u) >> 5u) * 8u)
                                              options:MTLResourceStorageModePrivate];
            v29e_moe_xq_cap_ = (b_v29e_moe_xq_ && b_v29e_moe_xm_) ? need_x : 0u;
        }
        if (!b_v29e_moe_axq_ || need_a > v29e_moe_axq_cap_) {
            retire_scratch(b_v29e_moe_axq_); retire_scratch(b_v29e_moe_axm_);
            b_v29e_moe_axq_ = [dev_ newBufferWithLength:need_a options:MTLResourceStorageModePrivate];
            b_v29e_moe_axm_ = [dev_ newBufferWithLength:std::max<size_t>(64u, (size_t)tot_slots * (size_t)((inter + 31u) >> 5u) * 8u)
                                               options:MTLResourceStorageModePrivate];
            v29e_moe_axq_cap_ = (b_v29e_moe_axq_ && b_v29e_moe_axm_) ? need_a : 0u;
        }
        return b_v29e_moe_xq_ && b_v29e_moe_xm_ && b_v29e_moe_axq_ && b_v29e_moe_axm_;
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

        NSError *err = nil;
        lib_base_ = nil;
        if (aot_cache_) {
            BeMetalLoadOptions lo;
            lo.want_nax = false;
            lo.fast_math = true;
            lo.force_jit = force_jit;
            lo.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo.aot_dir = alt_aot;
            lib_base_ = aot_cache_->load_library("gguf_fp4", kMetalGgufFp4MSL, std::strlen(kMetalGgufFp4MSL), lo, nullptr, &err);
        }
        if (!lib_base_) {
            lib_base_ = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:kMetalGgufFp4MSL]
                                           options:[[MTLCompileOptions alloc] init]
                                             error:&err];
        }
        if (!lib_base_) {
            fprintf(stderr, "kMetalGgufFp4MSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        id<MTLLibrary> lib = lib_base_;
        auto mk = [&](const char *nm) -> id<MTLComputePipelineState> {
            if (aot_cache_) return aot_cache_->get_pso("gguf_fp4", lib, nm, false);
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing GGUF/FP4 fn: %s\n", nm); return nil; }
            return [dev_ newComputePipelineStateWithFunction:fn error:nil];
        };
        auto mk_fc = [&](const char *nm, uint32_t kind) -> id<MTLComputePipelineState> {
            return mk_fc_lib(lib, nm, kind);
        };
        p_deq_fp4_row_i8 = mk("be_m5_deq_fp4_row_i8");
        p_deq_fp8_row_i8 = mk("be_m5_deq_fp8_row_i8");
        const uint32_t gkinds[] = {5u, 6u, 7u, 8u, 9u, 10u, 12u, 13u, 14u, 15u, 16u, 19u};
        for (uint32_t k : gkinds) p_deq_gguf_row_i8[k] = mk_fc("be_m5_deq_gguf_row_i8", k);
        p_gemv_fp4_fast    = mk("be_m_gemv_fp4_micro_fast");
        p_qmm_fp4_bm8      = mk("be_m_qmm_fp4_micro_bm8");
        p_qmm_fp8_bm8      = mk("be_m_qmm_fp8_bm8");
        p_gemv_q4k_fast    = mk("be_m_gemv_gguf_q4k_fast");
        p_gemv_q6k_fast    = mk("be_m_gemv_gguf_q6k_fast");
        p_gemv_q8_0_4r     = mk("be_m_gemv_gguf_q8_0_4r");
        p_gemv_q8_0_sk4    = mk("be_m_gemv_gguf_q8_0_sk4");
        p_fgu_q8_0_fast    = mk("be_m_fgu_gguf_q8_0_fast");
        p_qmv_multi2_q8_0  = mk("be_m_qmv_multi2_gguf_q8_0");
        p_qmv_multi3_q8_0  = mk("be_m_qmv_multi3_gguf_q8_0");
        p_qmv_multi2_sk4_q8_0 = mk("be_m_qmv_multi2_sk4_gguf_q8_0");
        p_qmv_multi3_sk4_q8_0 = mk("be_m_qmv_multi3_sk4_gguf_q8_0");
        p_m3_cast_x_h16_pad = mk("be_m3_gguf_cast_x_h16_pad");
        p_m3_q8_0_xh_64x64 = mk("be_m3_qmm_gguf_q8_0_xh_64x64");
        p_m3_fgu_q8_0_xh_64x32 = mk("be_m3_fgu_gguf_q8_0_xh_64x32");
        p_gemv_q4k_sk4     = mk("be_m_gemv_gguf_q4k_sk4");
        p_qmv_multi2_q4k   = mk("be_m_qmv_multi2_gguf_q4k");
        p_qmv_multi3_q4k   = mk("be_m_qmv_multi3_gguf_q4k");
        p_qmv_multi2_sk4_q4k = mk("be_m_qmv_multi2_sk4_gguf_q4k");
        p_qmv_multi3_sk4_q4k = mk("be_m_qmv_multi3_sk4_gguf_q4k");
        p_fgu_q4k_2r       = mk("be_m_fgu_gguf_q4k_2r");
        p_fgu_q4k_sk4      = mk("be_m_fgu_gguf_q4k_sk4");
        p_gemv_q6k_sk4     = mk("be_m_gemv_gguf_q6k_sk4");
        p_qmv_multi2_q6k   = mk("be_m_qmv_multi2_gguf_q6k");
        p_qmv_multi3_q6k   = mk("be_m_qmv_multi3_gguf_q6k");
        p_qmv_multi2_sk4_q6k = mk("be_m_qmv_multi2_sk4_gguf_q6k");
        p_qmv_multi3_sk4_q6k = mk("be_m_qmv_multi3_sk4_gguf_q6k");
        p_fgu_q6k_2r       = mk("be_m_fgu_gguf_q6k_2r");
        p_fgu_q6k_sk4      = mk("be_m_fgu_gguf_q6k_sk4");
        p_gemv_q5k_sk4     = mk("be_m_gemv_gguf_q5k_sk4");
        p_fgu_q5k_sk4      = mk("be_m_fgu_gguf_q5k_sk4");
        p_gemv_iq4nl_sk4   = mk("be_m_gemv_gguf_iq4nl_sk4");
        p_gemv_iq4xs_sk4   = mk("be_m_gemv_gguf_iq4xs_sk4");
        p_qmv_multi2_iq4xs = mk("be_m_qmv_multi2_gguf_iq4xs");
        p_qmv_multi3_iq4xs = mk("be_m_qmv_multi3_gguf_iq4xs");
        p_qmv_multi2_sk4_iq4xs = mk("be_m_qmv_multi2_sk4_gguf_iq4xs");
        p_qmv_multi3_sk4_iq4xs = mk("be_m_qmv_multi3_sk4_gguf_iq4xs");
        p_fgu_iq4xs_2r     = mk("be_m_fgu_gguf_iq4xs_2r");
        p_fgu_iq4xs_sk4    = mk("be_m_fgu_gguf_iq4xs_sk4");
        p_gemv_iq2xxs_sk4  = mk("be_m_gemv_gguf_iq2xxs_sk4");
        p_qmv_multi2_sk4_iq2xxs = mk("be_m_qmv_multi2_sk4_gguf_iq2xxs");
        p_qmv_multi3_sk4_iq2xxs = mk("be_m_qmv_multi3_sk4_gguf_iq2xxs");
        p_fgu_iq2xxs_fast  = mk("be_m_fgu_gguf_iq2xxs_fast");
        p_fgu_iq3xxs_fast  = mk("be_m_fgu_gguf_iq3xxs_fast");
        p_gemv_iq3s_sk4    = mk("be_m_gemv_gguf_iq3s_sk4");
        p_qmv_multi2_sk4_iq3s = mk("be_m_qmv_multi2_sk4_gguf_iq3s");
        p_qmv_multi3_sk4_iq3s = mk("be_m_qmv_multi3_sk4_gguf_iq3s");
        p_fgu_iq3s_sk4     = mk("be_m_fgu_gguf_iq3s_sk4");
        p_fgu_iq3s_fast    = mk("be_m_fgu_gguf_iq3s_fast");
        p_fgu_iq2s_fast    = mk("be_m_fgu_gguf_iq2s_fast");
        p_gemv_tq1_0_sk4   = mk("be_m_gemv_gguf_tq1_0_sk4");
        p_fgu_tq1_0_fast   = mk("be_m_fgu_gguf_tq1_0_fast");
        p_lmhead_argmax_q6k = mk("be_m_lmhead_argmax_gguf_q6k");
        p_lmhead_argmax_q4k = mk("be_m_lmhead_argmax_gguf_q4k");
        p_lmhead_argmax_q5k = mk("be_m_lmhead_argmax_gguf_q5k");
        p_gemv_q6k_4r      = mk("be_m_gemv_gguf_q6k_4r");
        p_gemv_q5k_4r      = mk("be_m_gemv_gguf_q5k_4r");
        p_gemv_iq4nl_fast  = mk("be_m_gemv_gguf_iq4nl_fast");
        p_gemv_iq2xxs_fast = mk("be_m_gemv_gguf_iq2xxs_fast");
        p_gemv_iq3xxs_fast = mk("be_m_gemv_gguf_iq3xxs_fast");
        p_gemv_iq3xxs_sk4  = mk("be_m_gemv_gguf_iq3xxs_sk4");
        p_gemv_iq4xs_fast  = mk("be_m_gemv_gguf_iq4xs_fast");
        p_gguf_verify16_iq4xs = mk("be_m_gguf_verify16_iq4xs");
        p_fgu_iq4xs_fast   = mk("be_m_fgu_gguf_iq4xs_fast");
        p_m3_iq4xs_h8x8    = mk("be_m3_qmm_gguf_iq4xs_h8x8_32x64");
        p_qmm_q4k_bm8      = mk("be_m_qmm_gguf_q4k_bm8");
        p_fgu_q4k_fast     = mk("be_m_fgu_gguf_q4k_fast");
        p_fgu_iq4nl_fast   = mk("be_m_fgu_gguf_iq4nl_fast");
        p_fgu_fp4_fast     = mk("be_m_fgu_fp4_micro_fast");
        p_embed_gguf       = mk("be_m_embed_gguf");
        p_ple_gguf_vram_hash_gather = mk("be_m_ple_gguf_vram_hash_gather");
        p_moe_fp4_gu       = mk("be_m_moe_fp4_micro_gu");
        p_moe_fp4_dn       = mk("be_m_moe_fp4_micro_dn");
        p_moe_off_fp4_micro_gu = mk("be_m_moe_offload_fp4_micro_gu");
        p_moe_off_fp4_micro_dn = mk("be_m_moe_offload_fp4_micro_dn");
        p_moe_mxfp8_gu     = mk("be_m_moe_mxfp8_gu");
        p_moe_mxfp8_dn     = mk("be_m_moe_mxfp8_dn");
        p_moe_gguf_gu      = mk_fc("be_m_moe_gguf_gu", 0u);
        p_moe_gguf_dn      = mk_fc("be_m_moe_gguf_dn", 0u);
        p_sc_prefill_par   = mk("be_m_shortconv_prefill_par");
        p_sc_save_st       = mk("be_m_shortconv_save_state");
        p_m3_q4k_sg32      = mk("be_m3_qmm_gguf_q4k_sg32");
        p_m3_q6k_sg32      = mk("be_m3_qmm_gguf_q6k_sg32");
        p_m3_iq4nl_sg32    = mk("be_m3_qmm_gguf_iq4nl_sg32");
        p_m3_fp4_sg32      = mk("be_m3_qmm_fp4_sg32");
        p_m3_jh2_sg32      = mk("be_m3_qmm_jangh2_sg32");
        const uint32_t abits[] = {2u, 3u, 4u, 5u, 6u, 8u};
        for (uint32_t ab : abits) {
            p_m3_aff_h8x8[ab]   = mk_fc("be_m3_qmm_aff_h8x8_32x64", ab);
            p_m3_moe_gu_aff[ab] = mk_fc("be_m3_moe_gu_aff_h8x8", ab);
            p_m3_moe_dn_aff[ab] = mk_fc("be_m3_moe_dn_aff_h8x8", ab);
        }
        p_m3_bf16_h8x8     = mk("be_m3_qmm_bf16_h8x8_32x64");
        p_m3_q8_0_h8x8     = mk("be_m3_qmm_gguf_q8_0_h8x8_32x64");
        p_m3_q5k_h8x8      = mk("be_m3_qmm_gguf_q5k_h8x8_32x64");
        p_m3_q3k_h8x8      = mk("be_m3_qmm_gguf_q3k_h8x8_32x64");
        p_m3_q2k_h8x8      = mk("be_m3_qmm_gguf_q2k_h8x8_32x64");
        p_m3_iq4nl_h8x8    = mk("be_m3_qmm_gguf_iq4nl_h8x8_32x64");
        p_m3_fp8_h8x8      = mk("be_m3_qmm_fp8_h8x8_32x64");
        p_m3_fp4_h8x8      = mk("be_m3_qmm_fp4_h8x8_32x64");
        p_m3_jh2_h8x8      = mk("be_m3_qmm_jh2_h8x8_32x64");
        p_m3_jh_rot_h8x8   = mk("be_m3_qmm_jh_rot_h8x8_32x64");
        p_gguf_verify16_q4k  = mk("be_m_gguf_verify16_q4k");
        p_gguf_verify16_q6k  = mk("be_m_gguf_verify16_q6k");
        p_gguf_verify16_q8_0 = mk("be_m_gguf_verify16_q8_0");
        p_gguf_verify16_q5k  = mk("be_m_gguf_verify16_q5k");
        p_gguf_verify16_iq4nl= mk("be_m_gguf_verify16_iq4nl");
        b_v29e_dummy_ = [dev_ newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (b_v29e_dummy_) std::memset([b_v29e_dummy_ contents], 0, 64);
        p_m3_moe_gu_jh2    = mk("be_m3_moe_gu_jh2_h8x8");
        p_m3_moe_dn_jh2    = mk("be_m3_moe_dn_jh2_h8x8");
        p_m3_moe_dn_jh3    = mk("be_m3_moe_dn_jh3_h8x8");
        p_m3_moe_gu_bf16   = mk("be_m3_moe_gu_bf16_h8x8");
        p_m3_moe_dn_bf16   = mk("be_m3_moe_dn_bf16_h8x8");
        p_m3_moe_gu_fp4    = mk("be_m3_moe_gu_fp4_h8x8");
        p_m3_moe_dn_fp4    = mk("be_m3_moe_dn_fp4_h8x8");
        p_lerp_f32         = mk("be_m_lerp_f32");
        p_scale_f32        = mk("be_m_scale_f32");
        p_moe_scale_w      = mk("be_m_moe_scale_w");
        p_gemv_q4_1_fast   = mk("be_m_gemv_gguf_q4_1_fast");
        p_gemv_q5_0_fast   = mk("be_m_gemv_gguf_q5_0_fast");
        p_gemv_q5_1_fast   = mk("be_m_gemv_gguf_q5_1_fast");
        p_gemv_iq3s_fast   = mk("be_m_gemv_gguf_iq3s_fast");
        p_gemv_iq2xs_fast  = mk("be_m_gemv_gguf_iq2xs_fast");
        p_gemv_iq2s_fast   = mk("be_m_gemv_gguf_iq2s_fast");
        p_gemv_iq1s_fast   = mk("be_m_gemv_gguf_iq1s_fast");
        p_gemv_iq1m_fast   = mk("be_m_gemv_gguf_iq1m_fast");
        p_gemv_tq1_0_fast  = mk("be_m_gemv_gguf_tq1_0_fast");
        p_gemv_tq2_0_fast  = mk("be_m_gemv_gguf_tq2_0_fast");
        p_gemv_mxfp4_fast  = mk("be_m_gemv_gguf_mxfp4_fast");
        p_gemv_q2k_fast    = mk("be_m_gemv_gguf_q2k_fast");
        p_gemv_q3k_fast    = mk("be_m_gemv_gguf_q3k_fast");
        p_gemv_q5k_fast    = mk("be_m_gemv_gguf_q5k_fast");
        p_fgu_mxfp4_fast   = mk("be_m_fgu_gguf_mxfp4_fast");
        p_fgu_q2k_fast     = mk("be_m_fgu_gguf_q2k_fast");
        p_fgu_q3k_fast     = mk("be_m_fgu_gguf_q3k_fast");
        p_fgu_q5k_fast     = mk("be_m_fgu_gguf_q5k_fast");
        p_fgu_q6k_fast     = mk("be_m_fgu_gguf_q6k_fast");
        p_gemv_q1_0_fast   = mk("be_m_gemv_gguf_q1_0_fast");
        p_qmm_q1_0_bm8     = mk("be_m_qmm_gguf_q1_0_bm8");
        p_fgu_q1_0_fast    = mk("be_m_fgu_gguf_q1_0_fast");
        p_m3_gguf_ext_h8x8 = mk("be_m3_qmm_gguf_ext_h8x8_32x64");
        p_moe_gguf_unsort_comb = mk("be_m_moe_gguf_unsort_combine");

        /* Precompile primary Q4_K (gt=12) grouped-3D MoE PSOs; all other codecs lazily specialize on first use */
        p_m3_moe_gu_gguf[12] = mk_fc("be_m3_moe_gu_gguf_h8x8", 12u);
        p_m3_moe_dn_gguf[12] = mk_fc("be_m3_moe_dn_gguf_h8x8", 12u);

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
                lib_nax_ = aot_cache_->load_library("gguf_fp4", kMetalGgufFp4NaxMSL, std::strlen(kMetalGgufFp4NaxMSL), lo4, nullptr, &err4);
            }
            if (!lib_nax_) {
                MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
                opt4.languageVersion = (MTLLanguageVersion)BE_METAL_LANG_4_0;
                lib_nax_ = [dev_ newLibraryWithSource:[NSString stringWithUTF8String:kMetalGgufFp4NaxMSL]
                                              options:opt4
                                                error:&err4];
            }
            if (lib_nax_) {
                auto mk_nax = [&](const char *nm) -> id<MTLComputePipelineState> {
                    id<MTLFunction> fn = [lib_nax_ newFunctionWithName:[NSString stringWithUTF8String:nm]];
                    return fn ? [dev_ newComputePipelineStateWithFunction:fn error:nil] : nil;
                };
                p_nax_gguf_quant_row_kl    = mk_nax("be_m5_gguf_quant_x_row_kl");
                p_nax_gguf_quant_g32       = mk_nax("be_m5_gguf_quant_x_g32");
                p_nax_moe_gather_quant_g32 = mk_nax("be_m5_moe_gather_quant_x_g32");
                p_m5_moe_gu_gguf[12] = mk_fc_lib(lib_nax_, "be_m5_moe_gu_gguf_bm64_nax", 12u);
                p_m5_moe_dn_gguf[12] = mk_fc_lib(lib_nax_, "be_m5_moe_dn_gguf_bm64_nax", 12u);
                p_nax_moe_gu_gguf_i8[12] = mk_fc_lib(lib_nax_, "be_m5_moe_gu_gguf_i8_nax", 12u);
                p_nax_moe_dn_gguf_i8[12] = mk_fc_lib(lib_nax_, "be_m5_moe_dn_gguf_i8_nax", 12u);
                has_m5_nax = (p_m5_moe_gu_gguf[12] != nil && p_m5_moe_dn_gguf[12] != nil);
            } else if (err4) {
                fprintf(stderr, "kMetalGgufFp4NaxMSL compile warning: %s\n", [[err4 localizedDescription] UTF8String]);
            }
        }
        if (owned_aot_ && !force_jit) (void)owned_aot_->save_archives();
        return (p_deq_fp4_row_i8 && p_deq_fp8_row_i8 && p_gemv_fp4_fast && p_gemv_q4k_fast &&
                p_moe_fp4_gu && p_moe_gguf_gu && p_m3_moe_gu_gguf[12] && p_m3_moe_dn_gguf[12]);
    }

    static inline bool gguf_k_aligned(uint32_t gt, uint32_t K) {
        if (gt == 2u || gt == 3u || gt == 6u || gt == 7u || gt == 8u || gt == 20u || gt == 39u) return (K & 31u) == 0u;
        if (gt == 41u) return (K & 127u) == 0u;
        return (K & 255u) == 0u;
    }

    /* Wave 29E Universal 1-Pass Zero-b_nax_w GGUF Dense Linear Dispatch (ALL 23 quantized codecs!)
     *   - M == 2..16 (or strict_m1_parity): Universal 0-ULP BM=16 verify16 across ALL 23 codecs!
     *   - M >= 17 on M5 NAX: 1-pass Full-K INT8 NAX (large matrices, incl. dense IQ4_XS +13.4%!)
     *                        + 1-pass G32 INT8 NAX (M=17..127 / down_proj / exact weights)!
     *   - M >= 17 on Metal 3 (NO_NAX=1): FC-specialized simdgroup_half8x8 64x64 / 32x64 across ALL 23 codecs! */
    bool try_dispatch_gguf_linear_v29e(
        id<MTLComputeCommandEncoder> enc,
        bool is_conc,
        uint32_t kind, uint32_t ext_gt, uint32_t N, uint32_t K,
        id<MTLBuffer> w_buf, id<MTLBuffer> iq_grids_buf, id<MTLBuffer> bias_buf,
        id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> y, NSUInteger y_off,
        uint32_t M, bool strict_m1_parity, bool allow_row_i8, bool *bias_done_out, NSUInteger w_off = 0u)
    {
        if (!enc || !w_buf || !x || !y || M == 0u || N == 0u || K == 0u) return false;
        const uint32_t gt = be_gguf_kind_to_gt(kind, ext_gt);
        if (gt == 0u || !gguf_k_aligned(gt, K)) return false;
        const uint32_t bsz_row = be_gguf_row_bytes(gt, K);
        if (bsz_row == 0u) return false;
        auto bar = [&]() { if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        id<MTLBuffer> dummy = b_v29e_dummy_;
        id<MTLBuffer> bi_use = bias_buf ? bias_buf : dummy;
        id<MTLBuffer> iq_use = iq_grids_buf ? iq_grids_buf : dummy;
        const uint32_t hb = bias_buf ? 1u : 0u;

        /* 1A. Fast Direct INT8 x INT8 -> INT32 BM=16 x BN=64 NAX Verify for M=9..16 (DFlash2/large verify).
         * For M=2..8 (MTP/small verify), direct FP32 verify16_* is faster (8x more TGs, 0 quant/barrier) and 0-ULP! */
        if (M >= 9u && M <= 16u && !strict_m1_parity && has_m5_nax && p_nax_gguf_quant_g32 != nil && ensure_v29e_dense_scratch(M, K)) {
            id<MTLComputePipelineState> pv = get_nax_gguf_v16(gt);
            if (pv) {
                const bool x_hit = (v29e_xq_enc_ == enc) && (v29e_xq_src_buf_ == x) && (v29e_xq_src_off_ == x_off) &&
                                   (v29e_xq_src_M_ == M) && (v29e_xq_src_K_ == K) && (v29e_xq_mode_ == 2u);
                if (!x_hit) {
                    bar();
                    BeGfNaxQuantP qp = { M, K, 0u, 0u };
                    [enc setComputePipelineState:p_nax_gguf_quant_g32];
                    [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_v29e_xq_ offset:0 atIndex:1];
                    [enc setBuffer:b_v29e_xm32_ offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(((K >> 5u) + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    bar();
                    v29e_xq_enc_ = enc; v29e_xq_src_buf_ = x; v29e_xq_src_off_ = x_off;
                    v29e_xq_src_M_ = M; v29e_xq_src_K_ = K; v29e_xq_mode_ = 2u;
                }
                BeGfNaxDenseP dp = { M, N, K, gt, bsz_row, hb };
                [enc setComputePipelineState:pv];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:iq_use offset:0 atIndex:1];
                [enc setBuffer:b_v29e_xq_ offset:0 atIndex:2]; [enc setBuffer:b_v29e_xm32_ offset:0 atIndex:3];
                [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
        }

        /* 1A-0. Sprint 35A/37A/42A: High-Occupancy SOL M=1 Roofline GEMVs (sk4 for small/med N, 2r/4r for large N!)
         *       Never route M=1 (!strict_m1_parity) through 16-row register-bloated verify16 kernels! */
        if (M == 1u && !strict_m1_parity) {
            struct { uint32_t M, N, K, bits, gs, wpr; float gm; uint32_t ak; } fp = { 1u, N, K, gt, 256u, bsz_row, 1.0f, 0u };
            if (N < 8192u && K >= 1024u) {
                id<MTLComputePipelineState> psk4 = nil;
                bool needs_iq = false;
                if (gt == 8u && p_gemv_q8_0_sk4)      { psk4 = p_gemv_q8_0_sk4;   fp.bits = 7u; fp.gs = 32u; }
                else if (gt == 12u && p_gemv_q4k_sk4) { psk4 = p_gemv_q4k_sk4;    fp.bits = 8u; }
                else if (gt == 14u && p_gemv_q6k_sk4) { psk4 = p_gemv_q6k_sk4;    fp.bits = 10u; }
                else if (gt == 13u && p_gemv_q5k_sk4) { psk4 = p_gemv_q5k_sk4;    fp.bits = 13u; }
                else if (gt == 23u && p_gemv_iq4xs_sk4) { psk4 = p_gemv_iq4xs_sk4; fp.bits = 23u; }
                else if ((gt == 2u || gt == 20u) && p_gemv_iq4nl_sk4) { psk4 = p_gemv_iq4nl_sk4; fp.bits = (gt == 20u) ? 1u : 0u; fp.gs = 32u; }
                else if (gt == 16u && p_gemv_iq2xxs_sk4) { psk4 = p_gemv_iq2xxs_sk4; fp.bits = 16u; needs_iq = true; }
                else if (gt == 18u && p_gemv_iq3xxs_sk4) { psk4 = p_gemv_iq3xxs_sk4; fp.bits = 18u; needs_iq = true; }
                else if (gt == 21u && p_gemv_iq3s_sk4)   { psk4 = p_gemv_iq3s_sk4;   fp.bits = 21u; needs_iq = true; }
                else if (gt == 34u && p_gemv_tq1_0_sk4) { psk4 = p_gemv_tq1_0_sk4; fp.bits = 34u; }
                if (psk4) {
                    [enc setComputePipelineState:psk4];
                    if (needs_iq) {
                        [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:iq_use offset:0 atIndex:1];
                        [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                    } else {
                        [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                        [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&fp length:sizeof(fp) atIndex:3];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((N + 1u) / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (bias_done_out) *bias_done_out = false;
                    return true;
                }
            }
            /* Large-N or K<1024 dedicated M=1 fast GEMVs (4r=16 rows/TG, 2r=8 rows/TG 128t, or 4r-2sg=8 rows/TG 64t) */
            id<MTLComputePipelineState> pfast = nil;
            uint32_t rpt = 8u, tpg = 128u;
            bool needs_iq = false;
            if (gt == 8u && p_gemv_q8_0_4r)        { pfast = p_gemv_q8_0_4r;    fp.bits = 7u;  fp.gs = 32u; rpt = 16u; tpg = 128u; }
            else if (gt == 14u && p_gemv_q6k_4r)   { pfast = p_gemv_q6k_4r;     fp.bits = 10u; rpt = 16u; tpg = 128u; }
            else if (gt == 13u && p_gemv_q5k_4r)   { pfast = p_gemv_q5k_4r;     fp.bits = 13u; rpt = 16u; tpg = 128u; }
            else if (gt == 12u && p_gemv_q4k_fast) { pfast = p_gemv_q4k_fast;   fp.bits = 8u;  rpt = 8u;  tpg = 128u; }
            else if ((gt == 2u || gt == 20u) && p_gemv_iq4nl_fast) { pfast = p_gemv_iq4nl_fast; fp.bits = (gt == 20u) ? 1u : 0u; fp.gs = 32u; rpt = 8u; tpg = 128u; }
            else if (gt == 23u && p_gemv_iq4xs_fast)  { pfast = p_gemv_iq4xs_fast;  fp.bits = 23u; rpt = 8u; tpg = 64u; }
            else if (gt == 16u && p_gemv_iq2xxs_fast) { pfast = p_gemv_iq2xxs_fast; fp.bits = 16u; rpt = 8u; tpg = 128u; needs_iq = true; }
            else if (gt == 18u && p_gemv_iq3xxs_fast) { pfast = p_gemv_iq3xxs_fast; fp.bits = 18u; rpt = 8u; tpg = 128u; needs_iq = true; }
            else if (gt == 21u && p_gemv_iq3s_fast)   { pfast = p_gemv_iq3s_fast;   fp.bits = 21u; rpt = 8u; tpg = 64u;  needs_iq = true; }
            else if (gt == 17u && p_gemv_iq2xs_fast)  { pfast = p_gemv_iq2xs_fast;  fp.bits = 17u; rpt = 8u; tpg = 64u;  needs_iq = true; }
            else if (gt == 22u && p_gemv_iq2s_fast)   { pfast = p_gemv_iq2s_fast;   fp.bits = 22u; rpt = 8u; tpg = 64u;  needs_iq = true; }
            else if (gt == 34u && p_gemv_tq1_0_fast)  { pfast = p_gemv_tq1_0_fast;  fp.bits = 34u; rpt = 8u; tpg = 64u; }
            else if (gt == 35u && p_gemv_tq2_0_fast)  { pfast = p_gemv_tq2_0_fast;  fp.bits = 35u; rpt = 8u; tpg = 64u; }
            else if (gt == 10u && p_gemv_q2k_fast)    { pfast = p_gemv_q2k_fast;    fp.bits = 15u; rpt = 8u; tpg = 64u; }
            else if (gt == 11u && p_gemv_q3k_fast)    { pfast = p_gemv_q3k_fast;    fp.bits = 16u; rpt = 8u; tpg = 64u; }
            if (pfast) {
                [enc setComputePipelineState:pfast];
                if (needs_iq) {
                    [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:iq_use offset:0 atIndex:1];
                    [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                } else {
                    [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                    [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&fp length:sizeof(fp) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake((N + rpt - 1u) / rpt, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                if (bias_done_out) *bias_done_out = false;
                return true;
            }
        }

        /* 1B. Universal 0-ULP BM=16 Verify16 for M == 1..16 (and M == 1..32 under strict_m1_parity)
         *     Using the exact same lane mapping & FMA order for M=1 and M=2..16 guarantees 0-ULP parity
         *     across ALL 23 GGUF codecs (critical for DFlash2 / DSpark / MTP acceptance)! */
        if (M >= 1u && (M <= 16u || (strict_m1_parity && M <= 32u))) {
            struct { uint32_t M, N, K, bits, gs, wpr; float gm; uint32_t ak; } fp = { M, N, K, gt, 256u, bsz_row, 1.0f, 0u };
            if (gt == 12u && p_gguf_verify16_q4k) {
                fp.bits = 8u;
                [enc setComputePipelineState:p_gguf_verify16_q4k];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            } else if (gt == 14u && p_gguf_verify16_q6k) {
                fp.bits = 10u;
                [enc setComputePipelineState:p_gguf_verify16_q6k];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            } else if (gt == 8u && p_gguf_verify16_q8_0) {
                fp.bits = 7u; fp.gs = 32u;
                [enc setComputePipelineState:p_gguf_verify16_q8_0];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            } else if (gt == 23u && p_gguf_verify16_iq4xs) {
                fp.bits = 23u;
                [enc setComputePipelineState:p_gguf_verify16_iq4xs];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            } else if (gt == 13u && p_gguf_verify16_q5k) {
                fp.bits = 13u;
                [enc setComputePipelineState:p_gguf_verify16_q5k];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            } else if ((gt == 2u || gt == 20u) && p_gguf_verify16_iq4nl) {
                fp.bits = (gt == 20u) ? 1u : 0u; fp.gs = 32u;
                [enc setComputePipelineState:p_gguf_verify16_iq4nl];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:x offset:x_off atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2]; [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            } else {
                id<MTLComputePipelineState> pu = get_verify16_univ(gt);
                if (!pu) return false;
                [enc setComputePipelineState:pu];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:iq_use offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            }
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (bias_done_out) *bias_done_out = false; /* caller adds w.bias via p_bias (0-ULP to M=1!) */
            return true;
        }

        if (M < 17u || strict_m1_parity) return false;

        /* 2. M5 NAX 1-Pass Zero-b_nax_w INT8 NAX (Full-K for large dense matrices, G32 for medium/down_proj)
         *    Sprint 42A: Coherent x-quantization cache across Q/K/V and Gate/Up + large_nk >= 2,000,000! */
        if (has_m5_nax && ensure_v29e_dense_scratch(M, K)) {
            const bool large_nk = ((uint64_t)N * (uint64_t)K >= 2000000ULL);
            const bool use_bm128 = (M >= 128u) && (((N + 63u) / 64u) * ((M + 127u) / 128u) >= 32u);
            const bool use_fullk = allow_row_i8 && (M >= 128u) && large_nk && ((K & 63u) == 0u) && (p_nax_gguf_quant_row_kl != nil);
            if (use_fullk) {
                id<MTLComputePipelineState> pl = use_bm128 ? get_nax_gguf_fullk_128(gt) : get_nax_gguf_fullk_64(gt);
                if (pl) {
                    const uint32_t bm = use_bm128 ? 128u : 64u;
                    const bool x_hit = (v29e_xq_enc_ == enc) && (v29e_xq_src_buf_ == x) && (v29e_xq_src_off_ == x_off) &&
                                       (v29e_xq_src_M_ == M) && (v29e_xq_src_K_ == K) && (v29e_xq_mode_ == 1u);
                    if (!x_hit) {
                        bar();
                        BeGfNaxQuantP qp = { M, K, 1u, 0u };
                        [enc setComputePipelineState:p_nax_gguf_quant_row_kl];
                        [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_v29e_xq_ offset:0 atIndex:1];
                        [enc setBuffer:b_v29e_xsc_ offset:0 atIndex:2]; [enc setBuffer:b_v29e_ocol_ offset:0 atIndex:3];
                        [enc setBuffer:b_v29e_oval_ offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        bar();
                        v29e_xq_enc_ = enc; v29e_xq_src_buf_ = x; v29e_xq_src_off_ = x_off;
                        v29e_xq_src_M_ = M; v29e_xq_src_K_ = K; v29e_xq_mode_ = 1u;
                    }
                    BeGfNaxDenseP dp = { M, N, K, gt, bsz_row, hb | 2u };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:iq_use offset:0 atIndex:1];
                    [enc setBuffer:b_v29e_xq_ offset:0 atIndex:2]; [enc setBuffer:b_v29e_xsc_ offset:0 atIndex:3];
                    [enc setBuffer:b_v29e_ocol_ offset:0 atIndex:4]; [enc setBuffer:b_v29e_oval_ offset:0 atIndex:5];
                    [enc setBuffer:bi_use offset:0 atIndex:6]; [enc setBuffer:y offset:y_off atIndex:7];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake((bm / 16u) * 32u, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            if (p_nax_gguf_quant_g32 != nil) {
                id<MTLComputePipelineState> pl = use_bm128 ? get_nax_gguf_g32_128(gt) : get_nax_gguf_g32_64(gt);
                if (pl) {
                    const uint32_t bm = use_bm128 ? 128u : 64u;
                    const bool x_hit = (v29e_xq_enc_ == enc) && (v29e_xq_src_buf_ == x) && (v29e_xq_src_off_ == x_off) &&
                                       (v29e_xq_src_M_ == M) && (v29e_xq_src_K_ == K) && (v29e_xq_mode_ == 2u);
                    if (!x_hit) {
                        bar();
                        BeGfNaxQuantP qp = { M, K, 0u, 0u };
                        [enc setComputePipelineState:p_nax_gguf_quant_g32];
                        [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_v29e_xq_ offset:0 atIndex:1];
                        [enc setBuffer:b_v29e_xm32_ offset:0 atIndex:2]; [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(((K >> 5u) + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        bar();
                        v29e_xq_enc_ = enc; v29e_xq_src_buf_ = x; v29e_xq_src_off_ = x_off;
                        v29e_xq_src_M_ = M; v29e_xq_src_K_ = K; v29e_xq_mode_ = 2u;
                    }
                    BeGfNaxDenseP dp = { M, N, K, gt, bsz_row, hb };
                    [enc setComputePipelineState:pl];
                    [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:iq_use offset:0 atIndex:1];
                    [enc setBuffer:b_v29e_xq_ offset:0 atIndex:2]; [enc setBuffer:b_v29e_xm32_ offset:0 atIndex:3];
                    [enc setBuffer:bi_use offset:0 atIndex:4]; [enc setBuffer:y offset:y_off atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake((bm / 16u) * 32u, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
        }

        /* 3. Metal 3.2 (NO_NAX=1 / M1-M4) Direct-X 64x64 DB sW across ALL 23 GGUF codecs! */
        if (!has_m5_nax) {
            if (gt == 8u && M >= 17u && N > 32u && p_m3_q8_0_xh_64x64 &&
                prepare_m3_xh(enc, is_conc, x, x_off, M, K, true)) {
                const uint32_t tiles_m = (M + 63u) / 64u, tiles_n = (N + 63u) / 64u;
                const uint32_t sw_log = m3_swizzle_log(tiles_m), sw = 1u << sw_log;
                struct { uint32_t M, N, K, bsz_row, p2; } xp = { M, N, K, bsz_row, hb | (sw_log << 8u) };
                [enc setComputePipelineState:p_m3_q8_0_xh_64x64];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:b_m3_xh_ offset:0 atIndex:1];
                [enc setBuffer:bi_use offset:0 atIndex:2]; [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&xp length:sizeof(xp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tiles_n * sw, (tiles_m + sw - 1u) / sw, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
            if (M >= 17u && N > 32u && ((K & 31u) == 0u) && prepare_m3_xh(enc, is_conc, x, x_off, M, K, true)) {
                id<MTLComputePipelineState> pxh = get_m3_gguf_xh_64(gt);
                if (pxh) {
                    const uint32_t tiles_m = (M + 63u) / 64u, tiles_n = (N + 63u) / 64u;
                    const uint32_t sw_log = m3_swizzle_log(tiles_m), sw = 1u << sw_log;
                    struct { uint32_t M, N, K, gt, bsz_row, p2; } xp = { M, N, K, gt, bsz_row, hb | (sw_log << 8u) };
                    [enc setComputePipelineState:pxh];
                    [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:iq_use offset:0 atIndex:1];
                    [enc setBuffer:b_m3_xh_ offset:0 atIndex:2]; [enc setBuffer:bi_use offset:0 atIndex:3];
                    [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&xp length:sizeof(xp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(tiles_n * sw, (tiles_m + sw - 1u) / sw, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (bias_done_out) *bias_done_out = true;
                    return true;
                }
            }
            const bool use_64 = (M >= 64u) && (((N + 63u) / 64u) * ((M + 63u) / 64u) >= 32u);
            id<MTLComputePipelineState> pl = use_64 ? get_m3_gguf_h8x8_64(gt) : get_m3_gguf_h8x8_32(gt);
            if (pl) {
                const uint32_t bm = use_64 ? 64u : 32u;
                BeGfM3V29eP mp = { M, N, K, gt, bsz_row, hb };
                [enc setComputePipelineState:pl];
                [enc setBuffer:w_buf offset:w_off atIndex:0]; [enc setBuffer:iq_use offset:0 atIndex:1];
                [enc setBuffer:x offset:x_off atIndex:2]; [enc setBuffer:bi_use offset:0 atIndex:3];
                [enc setBuffer:y offset:y_off atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + bm - 1u) / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(use_64 ? 256u : 128u, 1, 1)];
                if (bias_done_out) *bias_done_out = true;
                return true;
            }
        }
        return false;
    }

    /* Sprint 37A (Issue #235): Metal 3.2 Direct-X + 10.0 KiB DB sW Fused Q8_0 Gate+Up+Act (64x32, ZERO b_gate/b_up DRAM!) */
    bool try_dispatch_fgu_m3_q8_0(
        id<MTLComputeCommandEncoder> enc, bool is_conc,
        uint32_t N, uint32_t K, uint32_t act_kind,
        id<MTLBuffer> wg, id<MTLBuffer> wu,
        id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> act, NSUInteger act_off,
        uint32_t M, bool allow_x_cache, NSUInteger wg_off = 0u, NSUInteger wu_off = 0u)
    {
        if (has_m5_nax || !enc || !wg || !wu || !x || !act || M < 17u || N == 0u || K == 0u || (K & 31u) != 0u) return false;
        if (!p_m3_fgu_q8_0_xh_64x32 || !prepare_m3_xh(enc, is_conc, x, x_off, M, K, allow_x_cache)) return false;
        const uint32_t bsz_row = (K >> 5u) * 34u;
        const uint32_t tiles_m = (M + 63u) / 64u, tiles_n = (N + 31u) / 32u;
        const uint32_t sw_log = m3_swizzle_log(tiles_m), sw = 1u << sw_log;
        struct { uint32_t M, N, K, bsz_row, p2; } xp = { M, N, K, bsz_row, (act_kind & 0xFFu) | (sw_log << 8u) };
        [enc setComputePipelineState:p_m3_fgu_q8_0_xh_64x32];
        [enc setBuffer:wg offset:wg_off atIndex:0]; [enc setBuffer:wu offset:wu_off atIndex:1];
        [enc setBuffer:b_m3_xh_ offset:0 atIndex:2]; [enc setBuffer:act offset:act_off atIndex:3];
        [enc setBytes:&xp length:sizeof(xp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tiles_n * sw, (tiles_m + sw - 1u) / sw, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    /* Sprint 42A: Universal Metal 3.2 Direct-X + 10.0 KiB DB sW Fused Gate+Up+Act (64x32) for ALL 23 GGUF Codecs! */
    bool try_dispatch_fgu_m3_v29e(
        id<MTLComputeCommandEncoder> enc, bool is_conc,
        uint32_t kind, uint32_t ext_gt, uint32_t N, uint32_t K, uint32_t act_kind,
        id<MTLBuffer> wg, id<MTLBuffer> wu, id<MTLBuffer> iq_grids_buf,
        id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> act, NSUInteger act_off,
        uint32_t M, bool allow_x_cache, NSUInteger wg_off = 0u, NSUInteger wu_off = 0u)
    {
        if (has_m5_nax || !enc || !wg || !wu || !x || !act || M < 17u || N == 0u || K == 0u) return false;
        const uint32_t gt = be_gguf_kind_to_gt(kind, ext_gt);
        if (gt == 0u || !gguf_k_aligned(gt, K) || (K & 31u) != 0u) return false;
        if (gt == 8u) return try_dispatch_fgu_m3_q8_0(enc, is_conc, N, K, act_kind, wg, wu, x, x_off, act, act_off, M, allow_x_cache, wg_off, wu_off);
        const uint32_t bsz_row = be_gguf_row_bytes(gt, K);
        if (bsz_row == 0u) return false;
        id<MTLComputePipelineState> pl = get_m3_gguf_fgu_xh_64x32(gt);
        if (!pl || !prepare_m3_xh(enc, is_conc, x, x_off, M, K, allow_x_cache)) return false;
        id<MTLBuffer> iq_use = iq_grids_buf ? iq_grids_buf : b_v29e_dummy_;
        const uint32_t tiles_m = (M + 63u) / 64u, tiles_n = (N + 31u) / 32u;
        const uint32_t sw_log = m3_swizzle_log(tiles_m), sw = 1u << sw_log;
        struct { uint32_t M, N, K, gt, bsz_row, p2; } xp = { M, N, K, gt, bsz_row, (act_kind & 0xFFu) | (sw_log << 8u) };
        [enc setComputePipelineState:pl];
        [enc setBuffer:wg offset:wg_off atIndex:0]; [enc setBuffer:wu offset:wu_off atIndex:1];
        [enc setBuffer:iq_use offset:0 atIndex:2]; [enc setBuffer:b_m3_xh_ offset:0 atIndex:3];
        [enc setBuffer:act offset:act_off atIndex:4]; [enc setBytes:&xp length:sizeof(xp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tiles_n * sw, (tiles_m + sw - 1u) / sw, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    /* Sprint 42A: Universal M5 NAX 1-Pass Full-K DB 1-Barrier Fused Gate+Up+Act (64/128 x 32) for ALL 23 GGUF Codecs! */
    bool try_dispatch_fgu_nax_v29e(
        id<MTLComputeCommandEncoder> enc, bool is_conc,
        uint32_t kind, uint32_t ext_gt, uint32_t N, uint32_t K, uint32_t act_kind,
        id<MTLBuffer> wg, id<MTLBuffer> wu, id<MTLBuffer> iq_grids_buf,
        id<MTLBuffer> x, NSUInteger x_off, id<MTLBuffer> act, NSUInteger act_off,
        uint32_t M, NSUInteger wg_off = 0u, NSUInteger wu_off = 0u)
    {
        if (!has_m5_nax || !enc || !wg || !wu || !x || !act || M < 128u || N == 0u || K == 0u || (K & 63u) != 0u) return false;
        if ((uint64_t)N * (uint64_t)K < 2000000ULL || p_nax_gguf_quant_row_kl == nil) return false;
        const uint32_t gt = be_gguf_kind_to_gt(kind, ext_gt);
        if (gt == 0u || !gguf_k_aligned(gt, K)) return false;
        const uint32_t bsz_row = be_gguf_row_bytes(gt, K);
        if (bsz_row == 0u || !ensure_v29e_dense_scratch(M, K)) return false;
        const bool use_bm128 = (M >= 128u) && (((N + 31u) / 32u) * ((M + 127u) / 128u) >= 32u);
        id<MTLComputePipelineState> pl = use_bm128 ? get_nax_gguf_fullk_fgu_128(gt) : get_nax_gguf_fullk_fgu_64(gt);
        if (!pl) return false;
        auto bar = [&]() { if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        id<MTLBuffer> iq_use = iq_grids_buf ? iq_grids_buf : b_v29e_dummy_;
        const bool x_hit = (v29e_xq_enc_ == enc) && (v29e_xq_src_buf_ == x) && (v29e_xq_src_off_ == x_off) &&
                           (v29e_xq_src_M_ == M) && (v29e_xq_src_K_ == K) && (v29e_xq_mode_ == 1u);
        if (!x_hit) {
            bar();
            BeGfNaxQuantP qp = { M, K, 1u, 0u };
            [enc setComputePipelineState:p_nax_gguf_quant_row_kl];
            [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:b_v29e_xq_ offset:0 atIndex:1];
            [enc setBuffer:b_v29e_xsc_ offset:0 atIndex:2]; [enc setBuffer:b_v29e_ocol_ offset:0 atIndex:3];
            [enc setBuffer:b_v29e_oval_ offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            bar();
            v29e_xq_enc_ = enc; v29e_xq_src_buf_ = x; v29e_xq_src_off_ = x_off;
            v29e_xq_src_M_ = M; v29e_xq_src_K_ = K; v29e_xq_mode_ = 1u;
        }
        const uint32_t bm = use_bm128 ? 128u : 64u;
        BeGfNaxDenseP dp = { M, N, K, gt, bsz_row, 2u | ((act_kind & 0xFFu) << 8u) };
        [enc setComputePipelineState:pl];
        [enc setBuffer:wg offset:wg_off atIndex:0]; [enc setBuffer:wu offset:wu_off atIndex:1];
        [enc setBuffer:iq_use offset:0 atIndex:2];
        [enc setBuffer:b_v29e_xq_ offset:0 atIndex:3]; [enc setBuffer:b_v29e_xsc_ offset:0 atIndex:4];
        [enc setBuffer:b_v29e_ocol_ offset:0 atIndex:5]; [enc setBuffer:b_v29e_oval_ offset:0 atIndex:6];
        [enc setBuffer:act offset:act_off atIndex:7]; [enc setBytes:&dp length:sizeof(dp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + bm - 1u) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake((bm / 16u) * 32u, 1, 1)];
        return true;
    }

    /* Wave 29E Grouped-3D GGUF MoE INT8 NAX Dispatch (BM=64 DB 1-barrier, ZERO act_f32 write!)
     *   EMPIRICAL GUARD: IQ4_XS (gt == 23u) routed MoE returns false so caller keeps it on
     *   half NAX `be_m5_moe_{gu,dn}_gguf_bm64_nax` (where routed MoE IQ4_XS is faster than INT8 NAX). */
    bool try_dispatch_gguf_moe_v29e(
        id<MTLComputeCommandEncoder> enc,
        bool is_conc,
        uint32_t tot_slots, uint32_t top_k, uint32_t disp_tiles,
        uint32_t H, uint32_t inter, uint32_t cur_act,
        uint32_t gu_gt, uint32_t dn_gt, uint32_t gu_bsz_row, uint32_t dn_bsz_row,
        id<MTLBuffer> gw, id<MTLBuffer> uw, id<MTLBuffer> dw,
        id<MTLBuffer> iq_grids, id<MTLBuffer> x_in,
        id<MTLBuffer> stoks, id<MTLBuffer> tiles, id<MTLBuffer> ntiles,
        id<MTLBuffer> sdn, NSUInteger gw_off = 0u, NSUInteger uw_off = 0u, NSUInteger dw_off = 0u)
    {
        if (!has_m5_nax || !enc || !p_nax_moe_gather_quant_g32) return false;
        /* Empirical guard: keep IQ4_XS (gt == 23u) routed MoE on half NAX! */
        if (gu_gt == 23u || dn_gt == 23u) return false;
        if (!gguf_k_aligned(gu_gt, H) || !gguf_k_aligned(dn_gt, inter) || (inter & 31u) != 0u) return false;
        id<MTLComputePipelineState> p_gu = get_nax_moe_gu_gguf_i8(gu_gt);
        id<MTLComputePipelineState> p_dn = get_nax_moe_dn_gguf_i8(dn_gt);
        if (!p_gu || !p_dn || !ensure_v29e_moe_scratch(tot_slots, H, inter)) return false;

        auto bar = [&]() { if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        id<MTLBuffer> iq_use = iq_grids ? iq_grids : b_v29e_dummy_;

        /* 1. Gather & quantize x[sorted_tok_ids[s]/tk] -> contiguous sorted_xq + sorted_xmeta */
        BeGfNaxMoeGatherP gp = { tot_slots, top_k, H, 0u };
        [enc setComputePipelineState:p_nax_moe_gather_quant_g32];
        [enc setBuffer:x_in offset:0 atIndex:0]; [enc setBuffer:stoks offset:0 atIndex:1];
        [enc setBuffer:b_v29e_moe_xq_ offset:0 atIndex:2]; [enc setBuffer:b_v29e_moe_xm_ offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((H >> 5u) + 3u) / 4u, tot_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar();

        /* 2. Fused Gate+Up+Act INT8 NAX -> direct act_xq + act_xmeta (ZERO act_f32 write!) */
        BeGfMoeGrpP gup = { top_k, inter, H, gu_gt, gu_bsz_row, cur_act };
        [enc setComputePipelineState:p_gu];
        [enc setBuffer:gw offset:gw_off atIndex:0]; [enc setBuffer:uw offset:uw_off atIndex:1];
        [enc setBuffer:iq_use offset:0 atIndex:2]; [enc setBuffer:b_v29e_moe_xq_ offset:0 atIndex:3];
        [enc setBuffer:b_v29e_moe_xm_ offset:0 atIndex:4]; [enc setBuffer:tiles offset:0 atIndex:5];
        [enc setBuffer:ntiles offset:0 atIndex:6]; [enc setBuffer:b_v29e_moe_axq_ offset:0 atIndex:7];
        [enc setBuffer:b_v29e_moe_axm_ offset:0 atIndex:8]; [enc setBytes:&gup length:sizeof(gup) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 31u) / 32u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar();

        /* 3. Down INT8 NAX -> sdn (float) */
        BeGfMoeGrpP dnp = { top_k, H, inter, dn_gt, dn_bsz_row, 0u };
        [enc setComputePipelineState:p_dn];
        [enc setBuffer:dw offset:dw_off atIndex:0]; [enc setBuffer:iq_use offset:0 atIndex:1];
        [enc setBuffer:b_v29e_moe_axq_ offset:0 atIndex:2]; [enc setBuffer:b_v29e_moe_axm_ offset:0 atIndex:3];
        [enc setBuffer:tiles offset:0 atIndex:4]; [enc setBuffer:ntiles offset:0 atIndex:5];
        [enc setBuffer:sdn offset:0 atIndex:6]; [enc setBytes:&dnp length:sizeof(dnp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, disp_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        bar();
        return true;
    }
};

/* ============================================================================
 * PART 8: Exact FP64 CPU Reference & Self-Test for Grouped-3D GGUF MoE
 *   Tests BOTH Metal 3.2 h8x8 (BM=32) AND M5 NAX (BM=64) across Q4_0, Q4_K,
 *   Q5_K, Q6_K, Q8_0, IQ4_XS, IQ3_S (+ Q2_K, Q3_K, IQ4_NL, IQ3_XXS, Q4_1,
 *   Q5_0, Q5_1) and SiLU / GELU / ReLU^2 against exact FP64 CPU ground truth.
 * ============================================================================ */
static inline float be_gf_host_fp16_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, sizeof(h));
    return static_cast<float>(h);
}

static inline uint16_t be_gf_host_f32_to_fp16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

static inline uint16_t be_gf_host_rd_u16(const uint8_t *p, size_t o) {
    return static_cast<uint16_t>(uint32_t(p[o]) | (uint32_t(p[o + 1]) << 8u));
}

static inline uint32_t be_gf_host_rd_u32(const uint8_t *p, size_t o) {
    return uint32_t(p[o]) | (uint32_t(p[o + 1]) << 8u) |
           (uint32_t(p[o + 2]) << 16u) | (uint32_t(p[o + 3]) << 24u);
}

static inline void be_gf_host_wr_u16(uint8_t *p, size_t o, uint16_t v) {
    p[o] = static_cast<uint8_t>(v & 0xFFu);
    p[o + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

static inline double be_gf_host_deq_elem(uint32_t gt, const uint8_t *row, uint32_t k) {
    static constexpr int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    auto q4k_sc = [](const uint8_t *sc, uint32_t idx, uint32_t &s_out, uint32_t &m_out) {
        if (idx < 4u) {
            s_out = sc[idx] & 63u;
            m_out = sc[idx + 4u] & 63u;
        } else {
            s_out = (sc[idx + 4u] & 15u) | ((sc[idx - 4u] >> 6u) << 4u);
            m_out = (sc[idx + 4u] >> 4u) | ((sc[idx] >> 6u) << 4u);
        }
    };
    if (gt == 2u || gt == 20u) {
        const uint8_t *bp = row + size_t(k >> 5u) * 18u;
        double sc = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        uint32_t l = k & 31u;
        uint8_t qb = bp[2u + (l & 15u)];
        uint32_t q = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        return sc * ((gt == 20u) ? double(kIq4Nl[q]) : double(int(q) - 8));
    }
    if (gt == 3u) {
        const uint8_t *bp = row + size_t(k >> 5u) * 20u;
        double sc = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        double mn = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 2u));
        uint32_t l = k & 31u;
        uint8_t qb = bp[4u + (l & 15u)];
        uint32_t q = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        return double(q) * sc + mn;
    }
    if (gt == 6u || gt == 7u) {
        bool is_51 = (gt == 7u);
        const uint8_t *bp = row + size_t(k >> 5u) * (is_51 ? 24u : 22u);
        double sc = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        double mn = is_51 ? be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 2u)) : (-16.0 * sc);
        uint32_t qh = be_gf_host_rd_u32(bp, is_51 ? 4u : 2u);
        uint32_t l = k & 31u;
        uint8_t qb = bp[(is_51 ? 8u : 6u) + (l & 15u)];
        uint32_t lo = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        uint32_t hi = (qh >> l) & 1u;
        return double(lo | (hi << 4u)) * sc + mn;
    }
    if (gt == 8u) {
        const uint8_t *bp = row + size_t(k >> 5u) * 34u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        return d * double(static_cast<int8_t>(bp[2u + (k & 31u)]));
    }
    if (gt == 10u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 84u;
        uint32_t in_b = k & 255u;
        uint32_t g = in_b >> 7u, s = (in_b >> 5u) & 3u, l = in_b & 31u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 80u));
        double dm = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 82u));
        uint8_t scb = bp[g * 8u + s * 2u + (l >> 4u)];
        uint32_t q = (bp[16u + g * 32u + l] >> (2u * s)) & 3u;
        return d * double(scb & 15u) * double(q) - dm * double(scb >> 4u);
    }
    if (gt == 11u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 110u;
        uint32_t in_b = k & 255u;
        uint32_t g = in_b >> 7u, s = (in_b >> 5u) & 3u, l = in_b & 31u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 108u));
        const uint8_t *sc12 = bp + 96u;
        uint32_t is = g * 8u + s * 2u + (l >> 4u);
        uint32_t low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
        uint32_t hi2 = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
        int sc = int(low4 | (hi2 << 4u)) - 32;
        uint32_t qlo = (bp[32u + g * 32u + l] >> (2u * s)) & 3u;
        uint32_t qhi = (bp[l] >> (4u * g + s)) & 1u;
        return d * double(sc) * double(int(qlo | (qhi << 2u)) - 4);
    }
    if (gt == 12u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 144u;
        uint32_t r = k & 255u;
        uint32_t grp = r >> 6u, hi = (r >> 5u) & 1u, l = r & 31u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        double dm = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 2u));
        uint32_t sc = 0, mn = 0; q4k_sc(bp + 4u, grp * 2u + hi, sc, mn);
        uint8_t qb = bp[16u + grp * 32u + l];
        uint32_t q = (hi == 0u) ? (qb & 15u) : (qb >> 4u);
        return d * double(sc) * double(q) - dm * double(mn);
    }
    if (gt == 13u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 176u;
        uint32_t r = k & 255u;
        uint32_t grp = r >> 6u, hi = (r >> 5u) & 1u, l = r & 31u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        double dm = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 2u));
        uint32_t sc = 0, mn = 0; q4k_sc(bp + 4u, grp * 2u + hi, sc, mn);
        uint8_t qb = bp[48u + grp * 32u + l];
        uint32_t lo = (hi == 0u) ? (qb & 15u) : (qb >> 4u);
        uint32_t hb = (bp[16u + l] >> (grp * 2u + hi)) & 1u;
        return d * double(sc) * double(lo | (hb << 4u)) - dm * double(mn);
    }
    if (gt == 14u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 210u;
        uint32_t r = k & 255u;
        uint32_t hh = r >> 7u, sub = (r & 127u) >> 5u, l = r & 31u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 208u));
        uint8_t ql = bp[hh * 64u + ((sub & 1u) * 32u) + l];
        uint8_t qh = bp[128u + hh * 32u + l];
        int q6 = int(((ql >> ((sub >= 2u) ? 4u : 0u)) & 15u) | (((qh >> (sub * 2u)) & 3u) << 4u)) - 32;
        int8_t sc = static_cast<int8_t>(bp[192u + hh * 8u + sub * 2u + (l >> 4u)]);
        return d * double(sc) * double(q6);
    }
    if (gt == 23u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 136u;
        uint32_t r = k & 255u, g = r >> 5u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        uint32_t sh = be_gf_host_rd_u16(bp, 2u);
        uint32_t sc = ((bp[4u + (g >> 1u)] >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4u);
        uint32_t q = (bp[8u + 16u * g + (r & 15u)] >> (4u * ((r & 31u) >> 4u))) & 15u;
        return d * double(int(sc) - 32) * double(kIq4Nl[q]);
    }
    if (gt == 21u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 110u;
        uint32_t r = k & 255u, g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        uint32_t sc = (bp[106u + (g >> 1u)] >> (4u * (g & 1u))) & 15u;
        uint32_t qh = bp[66u + g];
        uint32_t idx = uint32_t(bp[2u + 8u * g + 2u * l + (j >> 2u)]) |
                       (((qh >> (2u * l + (j >> 2u))) & 1u) << 8u);
        uint32_t mag = (kBeHostIqGrids.iq3s[idx] >> (8u * (j & 3u))) & 255u;
        uint32_t signs = bp[74u + 4u * g + l];
        double sgn = ((signs >> j) & 1u) ? -1.0 : 1.0;
        return d * double(1u + 2u * sc) * double(mag) * sgn;
    }
    if (gt == 18u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 98u;
        uint32_t r = k & 255u, g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        uint32_t aux = be_gf_host_rd_u32(bp, 66u + 4u * g);
        uint32_t v7 = (aux >> (7u * l)) & 127u;
        uint32_t signs = v7 | ((uint32_t(__builtin_popcount(v7)) & 1u) << 7u);
        uint32_t mag = (kBeHostIqGrids.iq3xxs[bp[2u + 8u * g + 2u * l + (j >> 2u)]] >> (8u * (j & 3u))) & 255u;
        double sgn = ((signs >> j) & 1u) ? -1.0 : 1.0;
        return d * (0.5 * (0.5 + double(aux >> 28u))) * double(mag) * sgn;
    }
    if (gt == 16u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 66u;
        uint32_t r = k & 255u, g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        uint32_t aux = be_gf_host_rd_u32(bp, 6u + 8u * g);
        uint32_t v7 = (aux >> (7u * l)) & 127u;
        uint32_t signs = v7 | ((uint32_t(__builtin_popcount(v7)) & 1u) << 7u);
        uint32_t mag = uint32_t((kBeHostIqGrids.iq2xxs[bp[2u + 8u * g + l]] >> (8u * j)) & 255ULL);
        double sgn = ((signs >> j) & 1u) ? -1.0 : 1.0;
        return d * (0.25 * (0.5 + double(aux >> 28u))) * double(mag) * sgn;
    }
    if (gt == 17u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 74u;
        uint32_t r = k & 255u, g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        uint32_t q = be_gf_host_rd_u16(bp, 2u + 8u * g + 2u * l);
        uint32_t ls = (bp[66u + g] >> (4u * (l >> 1u))) & 15u;
        uint32_t v7 = q >> 9u;
        uint32_t signs = v7 | ((uint32_t(__builtin_popcount(v7)) & 1u) << 7u);
        uint32_t mag = uint32_t((kBeHostIqGrids.iq2xs[q & 511u] >> (8u * j)) & 255ULL);
        double sgn = ((signs >> j) & 1u) ? -1.0 : 1.0;
        return d * (0.25 * (0.5 + double(ls))) * double(mag) * sgn;
    }
    if (gt == 22u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 82u;
        uint32_t r = k & 255u, g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        uint32_t idx = uint32_t(bp[2u + 4u * g + l]) | (((uint32_t(bp[66u + g]) >> (2u * l)) & 3u) << 8u);
        uint32_t ls = (bp[74u + g] >> (4u * (l >> 1u))) & 15u;
        uint32_t signs = bp[34u + 4u * g + l];
        uint32_t mag = uint32_t((kBeHostIqGrids.iq2s[idx] >> (8u * j)) & 255ULL);
        double sgn = ((signs >> j) & 1u) ? -1.0 : 1.0;
        return d * (0.25 * (0.5 + double(ls))) * double(mag) * sgn;
    }
    if (gt == 19u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 50u;
        uint32_t r = k & 255u, g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        uint32_t qh = be_gf_host_rd_u16(bp, 34u + 2u * g);
        uint32_t idx = uint32_t(bp[2u + 4u * g + l]) | (((qh >> (3u * l)) & 7u) << 8u);
        double gv = double(static_cast<int8_t>((kBeHostIqGrids.iq1s[idx] >> (8u * j)) & 255ULL));
        double delta = (qh & 0x8000u) ? -0.125 : 0.125;
        return d * double(2u * ((qh >> 12u) & 7u) + 1u) * (gv + delta);
    }
    if (gt == 29u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 56u;
        uint32_t r = k & 255u, g = r >> 5u, l = (r & 31u) >> 3u, j = r & 7u;
        uint32_t s0 = be_gf_host_rd_u16(bp, 48u), s1 = be_gf_host_rd_u16(bp, 50u);
        uint32_t s2 = be_gf_host_rd_u16(bp, 52u), s3 = be_gf_host_rd_u16(bp, 54u);
        uint16_t d16 = static_cast<uint16_t>((s0 >> 12u) | ((s1 >> 8u) & 0xF0u) |
                                             ((s2 >> 4u) & 0xF00u) | (s3 & 0xF000u));
        double d = be_gf_host_fp16_to_f32(d16);
        uint32_t sw = be_gf_host_rd_u16(bp, 48u + 2u * (g >> 1u));
        uint32_t sc = (sw >> (6u * (g & 1u) + 3u * (l >> 1u))) & 7u;
        uint32_t sh4 = 4u * (l & 1u);
        uint32_t qh = bp[32u + 2u * g + (l >> 1u)];
        uint32_t idx = uint32_t(bp[4u * g + l]) | (((qh >> sh4) & 7u) << 8u);
        double gv = double(static_cast<int8_t>((kBeHostIqGrids.iq1s[idx] >> (8u * j)) & 255ULL));
        double delta = (qh & (8u << sh4)) ? -0.125 : 0.125;
        return d * double(2u * sc + 1u) * (gv + delta);
    }
    if (gt == 34u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 54u;
        uint32_t r = k & 255u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 52u));
        uint32_t byte_v = 0u, pw = 0u;
        if (r < 160u)      { byte_v = bp[r & 31u]; pw = r >> 5u; }
        else if (r < 240u) { uint32_t rm = r - 160u; byte_v = bp[32u + (rm & 15u)]; pw = rm >> 4u; }
        else               { uint32_t rm = r - 240u; byte_v = bp[48u + (rm & 3u)]; pw = rm >> 2u; }
        static constexpr uint32_t kP3[5] = {1u, 3u, 9u, 27u, 81u};
        uint32_t q = (byte_v * kP3[pw]) & 255u;
        return double(int((3u * q) >> 8u) - 1) * d;
    }
    if (gt == 35u) {
        const uint8_t *bp = row + size_t(k >> 8u) * 66u;
        uint32_t r = k & 255u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 64u));
        uint32_t q = (bp[32u * (r >> 7u) + (r & 31u)] >> (2u * ((r & 127u) >> 5u))) & 3u;
        return double(int(q) - 1) * d;
    }
    if (gt == 39u) {
        static constexpr double kE2M1[16] = {
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
        };
        const uint8_t *bp = row + size_t(k >> 5u) * 17u;
        uint8_t e = bp[0];
        float d = 0.0f;
        if (e != 255u) {
            uint32_t bits = (e == 0u) ? 0x00400000u : (uint32_t(e) << 23u);
            std::memcpy(&d, &bits, sizeof(d));
        }
        uint32_t l = k & 31u;
        uint8_t qb = bp[1u + (l & 15u)];
        uint32_t q = (l < 16u) ? (qb & 15u) : (qb >> 4u);
        return double(d) * kE2M1[q];
    }
    if (gt == 41u) {
        const uint8_t *bp = row + size_t(k >> 7u) * 18u;
        double d = be_gf_host_fp16_to_f32(be_gf_host_rd_u16(bp, 0u));
        uint32_t r = k & 127u;
        return (((bp[2u + (r >> 3u)] >> (r & 7u)) & 1u) != 0u) ? d : -d;
    }
    return 0.0;
}

static inline void be_gf_host_fill_gguf_tensor(uint32_t gt, uint32_t rows, uint32_t K, uint8_t *dst, uint32_t seed) {
    uint32_t st = seed ^ (gt * 0x9E3779B9u);
    auto nxt = [&]() -> uint32_t {
        st ^= st << 13u; st ^= st >> 17u; st ^= st << 5u;
        return st;
    };
    const uint32_t bsz_row = be_gguf_row_bytes(gt, K);
    const size_t total_bytes = size_t(rows) * bsz_row;
    for (size_t i = 0; i < total_bytes; ++i) dst[i] = static_cast<uint8_t>(nxt() & 0xFFu);

    auto rand_sc = [&](float lo, float hi) -> uint16_t {
        float u = float(nxt() & 0xFFFFu) * (1.0f / 65535.0f);
        return be_gf_host_f32_to_fp16(lo + (hi - lo) * u);
    };

    const bool is32 = (gt == 2u || gt == 3u || gt == 6u || gt == 7u || gt == 8u || gt == 20u || gt == 39u);
    const bool is128 = (gt == 41u);
    const uint32_t bpr = is32 ? (K >> 5u) : (is128 ? (K >> 7u) : (K >> 8u));
    const uint32_t bsz = bsz_row / bpr;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < bpr; ++b) {
            uint8_t *bp = dst + size_t(r) * bsz_row + size_t(b) * bsz;
            if (gt == 2u)       { be_gf_host_wr_u16(bp, 0u, rand_sc(0.015f, 0.045f)); }
            else if (gt == 20u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.001f, 0.004f)); }
            else if (gt == 3u)  { be_gf_host_wr_u16(bp, 0u, rand_sc(0.015f, 0.045f)); be_gf_host_wr_u16(bp, 2u, rand_sc(-0.25f, -0.05f)); }
            else if (gt == 6u)  { be_gf_host_wr_u16(bp, 0u, rand_sc(0.008f, 0.025f)); }
            else if (gt == 7u)  { be_gf_host_wr_u16(bp, 0u, rand_sc(0.008f, 0.025f)); be_gf_host_wr_u16(bp, 2u, rand_sc(-0.25f, -0.05f)); }
            else if (gt == 8u)  { be_gf_host_wr_u16(bp, 0u, rand_sc(0.0015f, 0.004f)); }
            else if (gt == 10u) { be_gf_host_wr_u16(bp, 80u, rand_sc(0.004f, 0.012f)); be_gf_host_wr_u16(bp, 82u, rand_sc(0.002f, 0.008f)); }
            else if (gt == 11u) { be_gf_host_wr_u16(bp, 108u, rand_sc(0.002f, 0.006f)); }
            else if (gt == 12u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.0005f, 0.0015f)); be_gf_host_wr_u16(bp, 2u, rand_sc(0.0005f, 0.0015f)); }
            else if (gt == 13u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.0003f, 0.0009f)); be_gf_host_wr_u16(bp, 2u, rand_sc(0.0003f, 0.0009f)); }
            else if (gt == 14u) { be_gf_host_wr_u16(bp, 208u, rand_sc(0.0002f, 0.0006f)); }
            else if (gt == 23u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.0001f, 0.0003f)); }
            else if (gt == 21u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.0001f, 0.0003f)); }
            else if (gt == 18u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.0002f, 0.0006f)); }
            else if (gt == 16u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.0004f, 0.0012f)); }
            else if (gt == 17u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.0004f, 0.0012f)); }
            else if (gt == 22u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.0004f, 0.0012f)); }
            else if (gt == 19u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.004f, 0.012f)); }
            else if (gt == 29u) {
                uint16_t d16 = rand_sc(0.004f, 0.012f);
                for (uint32_t si = 0u; si < 4u; ++si) {
                    uint16_t lo12 = static_cast<uint16_t>(nxt() & 0x0FFFu);
                    uint16_t hi4  = static_cast<uint16_t>(((d16 >> (si * 4u)) & 0x0Fu) << 12u);
                    be_gf_host_wr_u16(bp, 48u + si * 2u, static_cast<uint16_t>(lo12 | hi4));
                }
            }
            else if (gt == 34u) { be_gf_host_wr_u16(bp, 52u, rand_sc(0.02f, 0.06f)); }
            else if (gt == 35u) { be_gf_host_wr_u16(bp, 64u, rand_sc(0.02f, 0.06f)); }
            else if (gt == 39u) { bp[0] = static_cast<uint8_t>(120u + (nxt() % 7u)); }
            else if (gt == 41u) { be_gf_host_wr_u16(bp, 0u, rand_sc(0.02f, 0.06f)); }
        }
    }
}

static inline double be_gf_host_act_mul(double g, double u, uint32_t ak) {
    if (ak == 1u) {
        double inner = std::max(-15.0, std::min(15.0, 0.7978845608028654 * (g + 0.044715 * g * g * g)));
        return 0.5 * g * (1.0 + std::tanh(inner)) * u;
    }
    if (ak == 5u) {
        double gc = std::min(g, 7.0);
        return gc / (1.0 + std::exp(-1.702 * gc)) * (std::max(-7.0, std::min(7.0, u)) + 1.0);
    }
    if (ak == 6u) {
        double r = (g > 0.0) ? g : 0.0;
        return (r * r) * u;
    }
    double sig = (g >= 0.0) ? (1.0 / (1.0 + std::exp(-g))) : (std::exp(g) / (1.0 + std::exp(g)));
    return (g * sig) * u;
}

static inline bool be_m_gguf_moe_selftest(id<MTLDevice> dev, id<MTLCommandQueue> queue, bool has_nax) {
    if (!dev || !queue) return false;
    MetalGgufFp4Engine eng;
    if (!eng.init(dev, has_nax)) {
        fprintf(stderr, "[gguf-moe-selftest] MetalGgufFp4Engine::init failed!\n");
        return false;
    }
    const bool run_nax = has_nax && eng.has_m5_nax;

    /* Non-uniform routing across E=8 experts (includes empty expert, single-token expert, partial & multi-tile counts!) */
    const uint32_t M = 48u, E = 8u, tk = 2u, H = 256u, I = 256u;
    const uint32_t tot_slots = M * tk;
    std::vector<int32_t> top_ids(tot_slots);
    std::vector<float> top_w(tot_slots);
    std::vector<float> x_host(size_t(M) * H);

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < H; ++k) {
            x_host[size_t(m) * H + k] = 0.5f * std::sin(float(m * 13u + k * 7u) * 0.031f)
                                      + 0.25f * std::cos(float(m * 5u + k * 11u) * 0.019f);
        }
        /* Skew routing so expert 0 gets ~40 slots (>32), expert 7 gets 0 slots, others get 1..20 slots */
        int32_t e0 = (m < 38u) ? 0 : int32_t(1u + (m % 6u));
        int32_t e1 = (m == 0u) ? 6 : int32_t(1u + ((m * 3u + 1u) % 5u));
        if (e1 == e0) e1 = (e0 + 1) % 7;
        top_ids[m * tk + 0u] = e0;
        top_ids[m * tk + 1u] = e1;
        float w0 = 0.55f + 0.15f * std::sin(float(m));
        top_w[m * tk + 0u] = w0;
        top_w[m * tk + 1u] = 1.0f - w0;
    }

    auto build_plan = [&](uint32_t bm, std::vector<uint32_t> &stoks, std::vector<uint32_t> &inv,
                          std::vector<uint32_t> &tiles, uint32_t &ntiles) {
        std::vector<uint32_t> cnt(E, 0u), off(E, 0u), cur(E, 0u);
        for (uint32_t i = 0; i < tot_slots; ++i) cnt[uint32_t(top_ids[i])]++;
        uint32_t acc = 0u;
        for (uint32_t e = 0; e < E; ++e) { off[e] = acc; cur[e] = acc; acc += cnt[e]; }
        stoks.assign(tot_slots, 0u);
        inv.assign(tot_slots, 0u);
        for (uint32_t i = 0; i < tot_slots; ++i) {
            uint32_t e = uint32_t(top_ids[i]);
            uint32_t pos = cur[e]++;
            stoks[pos] = i;
            inv[i] = pos;
        }
        tiles.clear();
        ntiles = 0u;
        for (uint32_t e = 0; e < E; ++e) {
            uint32_t c = cnt[e];
            for (uint32_t r0 = 0u; r0 < c; r0 += bm) {
                tiles.push_back(e);
                tiles.push_back(off[e] + r0);
                tiles.push_back(std::min(bm, c - r0));
                tiles.push_back(0u);
                ntiles++;
            }
        }
    };

    id<MTLBuffer> b_iq = [dev newBufferWithBytes:&kBeHostIqGrids length:sizeof(kBeHostIqGrids) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_x  = [dev newBufferWithBytes:x_host.data() length:x_host.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_tw = [dev newBufferWithBytes:top_w.data() length:top_w.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_act = [dev newBufferWithLength:size_t(tot_slots) * I * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_sdn = [dev newBufferWithLength:size_t(tot_slots) * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_out = [dev newBufferWithLength:size_t(M) * H * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dm  = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];

    std::vector<uint32_t> st32, inv32, tiles32; uint32_t nt32 = 0u;
    build_plan(32u, st32, inv32, tiles32, nt32);
    id<MTLBuffer> b_st32 = [dev newBufferWithBytes:st32.data() length:st32.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_in32 = [dev newBufferWithBytes:inv32.data() length:inv32.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_tl32 = [dev newBufferWithBytes:tiles32.data() length:tiles32.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_nt32 = [dev newBufferWithBytes:&nt32 length:4 options:MTLResourceStorageModeShared];

    std::vector<uint32_t> st64, inv64, tiles64; uint32_t nt64 = 0u;
    build_plan(64u, st64, inv64, tiles64, nt64);
    id<MTLBuffer> b_st64 = [dev newBufferWithBytes:st64.data() length:st64.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_in64 = [dev newBufferWithBytes:inv64.data() length:inv64.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_tl64 = [dev newBufferWithBytes:tiles64.data() length:tiles64.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_nt64 = [dev newBufferWithBytes:&nt64 length:4 options:MTLResourceStorageModeShared];

    struct TestCase { uint32_t gt; uint32_t ak; };
    const TestCase cases[] = {
        {2u, 0u},  /* Q4_0   + SiLU  */
        {12u, 0u}, /* Q4_K   + SiLU  */
        {13u, 1u}, /* Q5_K   + GELU  */
        {14u, 6u}, /* Q6_K   + ReLU2 */
        {8u, 0u},  /* Q8_0   + SiLU  */
        {23u, 0u}, /* IQ4_XS + SiLU  */
        {21u, 1u}, /* IQ3_S  + GELU  */
        {10u, 0u}, /* Q2_K   + SiLU  */
        {11u, 0u}, /* Q3_K   + SiLU  */
        {20u, 0u}, /* IQ4_NL + SiLU  */
        {18u, 0u}, /* IQ3_XXS+ SiLU  */
        {3u, 0u},  /* Q4_1   + SiLU  */
        {6u, 0u},  /* Q5_0   + SiLU  */
        {7u, 0u},  /* Q5_1   + SiLU  */
        {29u, 0u}, /* IQ1_M  + SiLU  */
        {19u, 0u}, /* IQ1_S  + SiLU  */
        {17u, 0u}, /* IQ2_XS + SiLU  */
        {22u, 0u}, /* IQ2_S  + SiLU  */
        {16u, 0u}, /* IQ2_XXS+ SiLU  */
        {34u, 0u}, /* TQ1_0  + SiLU  */
        {35u, 0u}, /* TQ2_0  + SiLU  */
        {39u, 0u}, /* MXFP4  + SiLU  */
        {39u, 5u}, /* MXFP4  + gpt-oss */
        {41u, 0u}, /* Q1_0   + SiLU  */
    };

    bool all_ok = true;
    printf("[gguf-moe-selftest] M=%u E=%u tk=%u H=%u I=%u (M5_NAX=%s)\n",
           M, E, tk, H, I, run_nax ? "ON" : "OFF");
    printf("  %-8s %-5s | %-12s %-12s | %-12s %-12s | Status\n",
           "Codec", "Act", "M3.2 RelErr", "M3.2 MaxAbs", "NAX RelErr", "NAX MaxAbs");

    for (const TestCase &tc : cases) {
        const uint32_t gt = tc.gt, ak = tc.ak;
        const uint32_t bsz_gu = be_gguf_row_bytes(gt, H);
        const uint32_t bsz_dn = be_gguf_row_bytes(gt, I);
        std::vector<uint8_t> wg(size_t(E) * I * bsz_gu);
        std::vector<uint8_t> wu(size_t(E) * I * bsz_gu);
        std::vector<uint8_t> wd(size_t(E) * H * bsz_dn);
        be_gf_host_fill_gguf_tensor(gt, E * I, H, wg.data(), 0x13579BDFu);
        be_gf_host_fill_gguf_tensor(gt, E * I, H, wu.data(), 0x2468ACE1u);
        be_gf_host_fill_gguf_tensor(gt, E * H, I, wd.data(), 0x55AA33CCu);

        /* Exact FP64 CPU reference */
        std::vector<double> ref_out(size_t(M) * H, 0.0);
        std::vector<double> a_tmp(I, 0.0);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < tk; ++s) {
                uint32_t e = uint32_t(top_ids[m * tk + s]);
                double ew = double(top_w[m * tk + s]);
                for (uint32_t i = 0; i < I; ++i) {
                    const uint8_t *rg = wg.data() + (size_t(e) * I + i) * bsz_gu;
                    const uint8_t *ru = wu.data() + (size_t(e) * I + i) * bsz_gu;
                    double ag = 0.0, au = 0.0;
                    for (uint32_t k = 0; k < H; ++k) {
                        double xv = double(x_host[size_t(m) * H + k]);
                        ag += be_gf_host_deq_elem(gt, rg, k) * xv;
                        au += be_gf_host_deq_elem(gt, ru, k) * xv;
                    }
                    a_tmp[i] = be_gf_host_act_mul(ag, au, ak);
                }
                for (uint32_t h = 0; h < H; ++h) {
                    const uint8_t *rd = wd.data() + (size_t(e) * H + h) * bsz_dn;
                    double ad = 0.0;
                    for (uint32_t i = 0; i < I; ++i) ad += be_gf_host_deq_elem(gt, rd, i) * a_tmp[i];
                    ref_out[size_t(m) * H + h] += ew * ad;
                }
            }
        }

        id<MTLBuffer> b_wg = [dev newBufferWithBytes:wg.data() length:wg.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_wu = [dev newBufferWithBytes:wu.data() length:wu.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_wd = [dev newBufferWithBytes:wd.data() length:wd.size() options:MTLResourceStorageModeShared];

        auto eval_err = [&](double &rel_err, double &max_abs) {
            const float *got = static_cast<const float *>([b_out contents]);
            double num = 0.0, den = 0.0;
            max_abs = 0.0;
            for (size_t idx = 0; idx < size_t(M) * H; ++idx) {
                double diff = double(got[idx]) - ref_out[idx];
                num += diff * diff;
                den += ref_out[idx] * ref_out[idx];
                max_abs = std::max(max_abs, std::fabs(diff));
            }
            rel_err = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
        };

        /* 1. Metal 3.2 h8x8 grouped-3D MoE */
        double m3_rel = 1.0, m3_max = 1.0;
        {
            id<MTLComputePipelineState> p_gu = eng.get_m3_moe_gu_gguf(gt);
            id<MTLComputePipelineState> p_dn = eng.get_m3_moe_dn_gguf(gt);
            if (!p_gu || !p_dn || !eng.p_moe_gguf_unsort_comb) { all_ok = false; continue; }
            std::memset([b_out contents], 0, size_t(M) * H * sizeof(float));
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            BeGfMoeGrpP pgu = { tk, I, H, gt, bsz_gu, ak };
            [enc setComputePipelineState:p_gu];
            [enc setBuffer:b_wg offset:0 atIndex:0]; [enc setBuffer:b_wu offset:0 atIndex:1];
            [enc setBuffer:b_iq offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3];
            [enc setBuffer:b_st32 offset:0 atIndex:4]; [enc setBuffer:b_tl32 offset:0 atIndex:5];
            [enc setBuffer:b_nt32 offset:0 atIndex:6]; [enc setBuffer:b_act offset:0 atIndex:7];
            [enc setBytes:&pgu length:sizeof(pgu) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, nt32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            BeGfMoeGrpP pdn = { tk, H, I, gt, bsz_dn, 0u };
            [enc setComputePipelineState:p_dn];
            [enc setBuffer:b_wd offset:0 atIndex:0]; [enc setBuffer:b_iq offset:0 atIndex:1];
            [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBuffer:b_tl32 offset:0 atIndex:3];
            [enc setBuffer:b_nt32 offset:0 atIndex:4]; [enc setBuffer:b_sdn offset:0 atIndex:5];
            [enc setBytes:&pdn length:sizeof(pdn) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, nt32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            BeGfMoeUnsortP pu = { M, H, tk, 1.0f, 0u, 0u };
            [enc setComputePipelineState:eng.p_moe_gguf_unsort_comb];
            [enc setBuffer:b_sdn offset:0 atIndex:0]; [enc setBuffer:b_in32 offset:0 atIndex:1];
            [enc setBuffer:b_tw offset:0 atIndex:2]; [enc setBuffer:b_dm offset:0 atIndex:3];
            [enc setBuffer:b_dm offset:0 atIndex:4]; [enc setBuffer:b_out offset:0 atIndex:5];
            [enc setBytes:&pu length:sizeof(pu) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            eval_err(m3_rel, m3_max);
        }

        /* 2. M5 NAX bm64 grouped-3D MoE */
        double nax_rel = 0.0, nax_max = 0.0;
        if (run_nax) {
            id<MTLComputePipelineState> p_gu = eng.get_m5_moe_gu_gguf(gt);
            id<MTLComputePipelineState> p_dn = eng.get_m5_moe_dn_gguf(gt);
            if (!p_gu || !p_dn) { all_ok = false; continue; }
            std::memset([b_out contents], 0, size_t(M) * H * sizeof(float));
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            BeGfMoeGrpP pgu = { tk, I, H, gt, bsz_gu, ak };
            [enc setComputePipelineState:p_gu];
            [enc setBuffer:b_wg offset:0 atIndex:0]; [enc setBuffer:b_wu offset:0 atIndex:1];
            [enc setBuffer:b_iq offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3];
            [enc setBuffer:b_st64 offset:0 atIndex:4]; [enc setBuffer:b_tl64 offset:0 atIndex:5];
            [enc setBuffer:b_nt64 offset:0 atIndex:6]; [enc setBuffer:b_act offset:0 atIndex:7];
            [enc setBytes:&pgu length:sizeof(pgu) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, nt64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            BeGfMoeGrpP pdn = { tk, H, I, gt, bsz_dn, 0u };
            [enc setComputePipelineState:p_dn];
            [enc setBuffer:b_wd offset:0 atIndex:0]; [enc setBuffer:b_iq offset:0 atIndex:1];
            [enc setBuffer:b_act offset:0 atIndex:2]; [enc setBuffer:b_tl64 offset:0 atIndex:3];
            [enc setBuffer:b_nt64 offset:0 atIndex:4]; [enc setBuffer:b_sdn offset:0 atIndex:5];
            [enc setBytes:&pdn length:sizeof(pdn) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, nt64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            BeGfMoeUnsortP pu = { M, H, tk, 1.0f, 0u, 0u };
            [enc setComputePipelineState:eng.p_moe_gguf_unsort_comb];
            [enc setBuffer:b_sdn offset:0 atIndex:0]; [enc setBuffer:b_in64 offset:0 atIndex:1];
            [enc setBuffer:b_tw offset:0 atIndex:2]; [enc setBuffer:b_dm offset:0 atIndex:3];
            [enc setBuffer:b_dm offset:0 atIndex:4]; [enc setBuffer:b_out offset:0 atIndex:5];
            [enc setBytes:&pu length:sizeof(pu) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            eval_err(nax_rel, nax_max);
        }

        const bool ok_m3 = (m3_rel < 1e-3);
        const bool ok_nx = (!run_nax) || (nax_rel < 1e-3);
        const bool ok = ok_m3 && ok_nx;
        if (!ok) all_ok = false;
        const char *ak_nm = (ak == 1u) ? "GELU" : ((ak == 5u) ? "GOSS" : ((ak == 6u) ? "ReLU2" : "SiLU"));
        if (run_nax) {
            printf("  %-8s %-5s | %.3e    %.3e    | %.3e    %.3e    | %s\n",
                   be_gguf_gt_name(gt), ak_nm, m3_rel, m3_max, nax_rel, nax_max, ok ? "PASS" : "FAIL");
        } else {
            printf("  %-8s %-5s | %.3e    %.3e    | %-12s %-12s | %s\n",
                   be_gguf_gt_name(gt), ak_nm, m3_rel, m3_max, "N/A", "N/A", ok ? "PASS" : "FAIL");
        }
    }
    return all_ok;
}

/* ============================================================================
 * PART 9: Deterministic Sibling PLE & MMProj Sidecar Discovery (C++20)
 *   Priority:
 *     - PLE: matching model stem (stripping split -00001-of-00002 and quant
 *            suffixes like -Q4_K_M / -IQ1_MX / -UD-Q4_K_M) > BF16 > F16 > Q8_0
 *            > lexicographical filename order.
 *     - MMProj: mmproj-BF16.gguf > mmproj-F16.gguf > mmproj-F32.gguf >
 *               named BF16 > F16 > F32 > lexicographical filename order.
 *   Strictly ignores hidden '.' files, .part/temp artifacts, directories,
 *   imatrix files (*-imatrix.gguf / *_imatrix.gguf / imatrix*.gguf), and self.
 * ============================================================================ */
static inline std::string be_gguf_ascii_lower(const std::string &s) {
    std::string out = s;
    for (char &c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    }
    return out;
}

static inline std::string be_gguf_basename(const std::string &path) {
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1u);
}

static inline bool be_gguf_ends_with(const std::string &s, const char *suf) {
    const size_t slen = std::strlen(suf);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suf) == 0;
}

static inline bool be_gguf_starts_with(const std::string &s, const char *pre) {
    const size_t plen = std::strlen(pre);
    return s.size() >= plen && s.compare(0u, plen, pre) == 0;
}

static inline bool be_gguf_is_delim(char c) {
    return c == '-' || c == '_' || c == '.';
}

static inline bool be_gguf_is_digit(char c) {
    return c >= '0' && c <= '9';
}

static inline bool be_gguf_is_alnum_or_us(char c) {
    return be_gguf_is_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static inline bool be_gguf_has_temp_suffix(const std::string &low) {
    return be_gguf_ends_with(low, ".part")
        || be_gguf_ends_with(low, ".tmp")
        || be_gguf_ends_with(low, ".temp")
        || be_gguf_ends_with(low, ".download")
        || be_gguf_ends_with(low, ".incomplete")
        || be_gguf_ends_with(low, ".partial");
}

static inline bool be_gguf_is_temp_or_partial_name(const std::string &name) {
    const std::string base = be_gguf_basename(name);
    if (base.empty() || base[0] == '.') return true;
    const std::string low = be_gguf_ascii_lower(base);
    if (be_gguf_has_temp_suffix(low)) return true;
    if (!be_gguf_ends_with(low, ".gguf") || low.size() <= 5u) return false;
    return be_gguf_has_temp_suffix(low.substr(0u, low.size() - 5u));
}

static inline bool be_gguf_completed_stem(const std::string &name, std::string &stem_out) {
    const std::string base = be_gguf_basename(name);
    if (base.empty() || base[0] == '.') return false;
    if (be_gguf_is_temp_or_partial_name(base)) return false;
    const std::string low = be_gguf_ascii_lower(base);
    if (low.size() <= 5u || !be_gguf_ends_with(low, ".gguf")) return false;
    stem_out = low.substr(0u, low.size() - 5u);
    return true;
}

static inline bool be_gguf_is_imatrix_name(const std::string &name) {
    std::string stem;
    if (!be_gguf_completed_stem(name, stem)) return false;
    return be_gguf_ends_with(stem, "-imatrix")
        || be_gguf_ends_with(stem, "_imatrix")
        || be_gguf_starts_with(stem, "imatrix");
}

static inline bool be_gguf_is_ple_sidecar_name(const std::string &name) {
    std::string stem;
    if (!be_gguf_completed_stem(name, stem)) return false;
    if (be_gguf_is_imatrix_name(name)) return false;
    return stem.find("-ple-") != std::string::npos
        || stem.find("_ple_") != std::string::npos
        || be_gguf_ends_with(stem, "-ple")
        || be_gguf_ends_with(stem, "_ple")
        || be_gguf_starts_with(stem, "ple-")
        || be_gguf_starts_with(stem, "ple_");
}

static inline bool be_gguf_is_mmproj_name(const std::string &name) {
    std::string stem;
    if (!be_gguf_completed_stem(name, stem)) return false;
    if (be_gguf_is_imatrix_name(name)) return false;
    return stem == "mmproj"
        || be_gguf_starts_with(stem, "mmproj-")
        || be_gguf_starts_with(stem, "mmproj_")
        || stem.find("-mmproj") != std::string::npos
        || stem.find("_mmproj") != std::string::npos;
}

static inline std::string be_gguf_strip_split_suffix(const std::string &stem) {
    if (stem.size() < 16u) return stem;
    const size_t start = stem.size() - 15u;
    if (stem[start] != '-') return stem;
    if (stem.compare(start + 6u, 4u, "-of-") != 0) return stem;
    for (size_t i = 0u; i < 5u; ++i) {
        if (!be_gguf_is_digit(stem[start + 1u + i]) || !be_gguf_is_digit(stem[start + 10u + i])) {
            return stem;
        }
    }
    return stem.substr(0u, start);
}

static inline bool be_gguf_is_quant_rest(const std::string &rest) {
    if (rest.empty() || !be_gguf_is_digit(rest[0])) return false;
    for (char c : rest) {
        if (!be_gguf_is_alnum_or_us(c)) return false;
    }
    size_t d = 0u;
    while (d < rest.size() && be_gguf_is_digit(rest[d])) ++d;
    return d == rest.size() || rest[d] == '_';
}

static inline std::string be_gguf_strip_quant_suffix(const std::string &stem) {
    for (size_t i = 0u; i < stem.size(); ++i) {
        if (be_gguf_is_delim(stem[i]) && i + 1u < stem.size()) {
            std::string suffix = stem.substr(i + 1u);
            std::string quant = (be_gguf_starts_with(suffix, "ud-") || be_gguf_starts_with(suffix, "ud_"))
                ? suffix.substr(3u) : suffix;
            if (quant == "bf16" || quant == "f16" || quant == "f32" ||
                quant == "f64" || quant == "mxfp4" || quant == "nvfp4") {
                return stem.substr(0u, i);
            }
            if (be_gguf_starts_with(quant, "iq") && be_gguf_is_quant_rest(quant.substr(2u))) {
                return stem.substr(0u, i);
            }
            if (be_gguf_starts_with(quant, "tq") && be_gguf_is_quant_rest(quant.substr(2u))) {
                return stem.substr(0u, i);
            }
            if (be_gguf_starts_with(quant, "q") && be_gguf_is_quant_rest(quant.substr(1u))) {
                return stem.substr(0u, i);
            }
        }
    }
    return stem;
}

static inline std::string be_gguf_ple_model_stem(const std::string &path_or_name, bool is_sidecar) {
    const std::string low = be_gguf_ascii_lower(be_gguf_basename(path_or_name));
    const std::string no_ext = (be_gguf_ends_with(low, ".gguf") && low.size() > 5u)
        ? low.substr(0u, low.size() - 5u) : low;
    const std::string raw = be_gguf_strip_quant_suffix(be_gguf_strip_split_suffix(no_ext));
    if (!is_sidecar) return raw;
    size_t pos = raw.find("-ple-");
    if (pos != std::string::npos) return raw.substr(0u, pos);
    pos = raw.find("_ple_");
    if (pos != std::string::npos) return raw.substr(0u, pos);
    if (be_gguf_ends_with(raw, "-ple") && raw.size() > 4u) return raw.substr(0u, raw.size() - 4u);
    if (be_gguf_ends_with(raw, "_ple") && raw.size() > 4u) return raw.substr(0u, raw.size() - 4u);
    if (be_gguf_starts_with(raw, "ple-") && raw.size() > 4u) return raw.substr(4u);
    if (be_gguf_starts_with(raw, "ple_") && raw.size() > 4u) return raw.substr(4u);
    return raw;
}

static inline bool be_gguf_stem_has_delimited_suffix(const std::string &stem, const char *suf) {
    const size_t slen = std::strlen(suf);
    if (stem.size() <= slen || !be_gguf_ends_with(stem, suf)) return false;
    return be_gguf_is_delim(stem[stem.size() - slen - 1u]);
}

static inline uint8_t be_gguf_ple_quant_rank(const std::string &base_name) {
    const std::string low = be_gguf_ascii_lower(base_name);
    const std::string stem = (be_gguf_ends_with(low, ".gguf") && low.size() > 5u)
        ? low.substr(0u, low.size() - 5u) : low;
    if (be_gguf_stem_has_delimited_suffix(stem, "bf16")) return 0u;
    if (be_gguf_stem_has_delimited_suffix(stem, "f16"))  return 1u;
    if (be_gguf_stem_has_delimited_suffix(stem, "q8_0")) return 2u;
    return 3u;
}

static inline uint8_t be_gguf_mmproj_rank(const std::string &base_name) {
    if (base_name == "mmproj-BF16.gguf") return 0u;
    const std::string low = be_gguf_ascii_lower(base_name);
    if (low == "mmproj-bf16.gguf") return 1u;
    if (base_name == "mmproj-F16.gguf") return 2u;
    if (low == "mmproj-f16.gguf") return 3u;
    if (base_name == "mmproj-F32.gguf") return 4u;
    if (low == "mmproj-f32.gguf") return 5u;
    const std::string stem = (be_gguf_ends_with(low, ".gguf") && low.size() > 5u)
        ? low.substr(0u, low.size() - 5u) : low;
    if (be_gguf_stem_has_delimited_suffix(stem, "bf16")) return 6u;
    if (be_gguf_stem_has_delimited_suffix(stem, "f16"))  return 7u;
    if (be_gguf_stem_has_delimited_suffix(stem, "f32"))  return 8u;
    return 9u;
}

static inline std::string be_discover_sibling_ple_gguf(const std::string &model_path) {
    if (model_path.empty()) return std::string();
    std::error_code ec;
    const std::filesystem::path mp(model_path);
    const bool is_dir = std::filesystem::is_directory(mp, ec);
    const std::filesystem::path dir = is_dir ? mp
        : (mp.has_parent_path() && !mp.parent_path().empty() ? mp.parent_path() : std::filesystem::path("."));
    const std::string self_name = is_dir ? std::string() : mp.filename().string();
    const std::string model_stem = is_dir ? std::string() : be_gguf_ple_model_stem(self_name, false);

    bool has_best = false;
    bool best_non_match = true;
    uint8_t best_qrank = 255u;
    std::string best_fname;
    std::filesystem::path best_path;

    std::filesystem::directory_iterator it(dir, ec);
    if (ec) return std::string();
    for (const auto &entry : it) {
        std::error_code eec;
        if (!entry.is_regular_file(eec) || eec) continue;
        const std::string fname = entry.path().filename().string();
        if (!be_gguf_is_ple_sidecar_name(fname)) continue;
        if (!self_name.empty() && fname == self_name) continue;
        const bool non_match = is_dir ? true : (be_gguf_ple_model_stem(fname, true) != model_stem);
        const uint8_t qrank = be_gguf_ple_quant_rank(fname);
        bool better = false;
        if (!has_best) {
            better = true;
        } else if (non_match != best_non_match) {
            better = !non_match;
        } else if (qrank != best_qrank) {
            better = (qrank < best_qrank);
        } else {
            better = (fname < best_fname);
        }
        if (better) {
            has_best = true;
            best_non_match = non_match;
            best_qrank = qrank;
            best_fname = fname;
            best_path = entry.path();
        }
    }
    return has_best ? best_path.string() : std::string();
}

static inline std::string be_discover_sibling_mmproj_gguf(const std::string &model_path) {
    if (model_path.empty()) return std::string();
    std::error_code ec;
    const std::filesystem::path mp(model_path);
    const bool is_dir = std::filesystem::is_directory(mp, ec);
    const std::filesystem::path dir = is_dir ? mp
        : (mp.has_parent_path() && !mp.parent_path().empty() ? mp.parent_path() : std::filesystem::path("."));
    const std::string self_name = is_dir ? std::string() : mp.filename().string();

    bool has_best = false;
    uint8_t best_rank = 255u;
    std::string best_fname;
    std::filesystem::path best_path;

    std::filesystem::directory_iterator it(dir, ec);
    if (ec) return std::string();
    for (const auto &entry : it) {
        std::error_code eec;
        if (!entry.is_regular_file(eec) || eec) continue;
        const std::string fname = entry.path().filename().string();
        if (!be_gguf_is_mmproj_name(fname)) continue;
        if (!self_name.empty() && fname == self_name) continue;
        const uint8_t rank = be_gguf_mmproj_rank(fname);
        bool better = false;
        if (!has_best) {
            better = true;
        } else if (rank != best_rank) {
            better = (rank < best_rank);
        } else {
            better = (fname < best_fname);
        }
        if (better) {
            has_best = true;
            best_rank = rank;
            best_fname = fname;
            best_path = entry.path();
        }
    }
    return has_best ? best_path.string() : std::string();
}

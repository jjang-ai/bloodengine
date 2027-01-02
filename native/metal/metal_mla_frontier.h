#pragma once
/* ============================================================================
 * BloodEngine Apple Silicon Frontier Primitives (M1-M5 Metal 3 + Metal 4)
 *   1. Absorbed Latent MLA (24x-64x KV RAM reduction, 42x decode BW reduction!)
 *      + Learned Attention Sink (Q8/BF16 crash-safe online softmax)
 *      + Sliding Window (SWA-128/512) + Sparse Top-K Gather (CSA/DSA/CSA2)
 *      + Elementwise/Headwise Attention Gate + Single-Latent K=V (DS4.1)
 *   2. 3D M-RoPE + Interleaved / Split-Half Trailing-PE RoPE + CLA KV Sharing
 *   3. KDA (Key-Dependent Decay Attention — Ling-3.3 63/72 layers, 3x conv1d_silu)
 *   4. Frontier MoE Routers: Group-Limited Top-K (Ling-3.3/DS-V3) & SqrtSoftplus (DS4.1)
 *   5. JANGT Down MoE (with optional per-expert jt_cs col-scale — Ling-3.3 JANGT1.5 / DS4.1)
 *   6. Hy4.1 4-Stream Super-iHC + DS4.1 20-iter Sinkhorn-Knopp mHC + LatentMoE Helpers
 *   7. True O(1) Baker-Renaming Suffix Automaton (BeBakerSam) for Universal SpecDec
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>
#include "../include/be_metal_aot.h"

static const char *kMetalFrontierMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float fr_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline float fr_fp16(uint16_t u) { return float(as_type<half>(u)); }
inline float fr_fp8_e4m3(uint8_t b) {
    uint s = uint(b >> 7u) << 31u, e = (b >> 3u) & 0xFu, m = b & 0x7u;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}
inline float4 fr_fp8_e4m3_4(uchar4 v) {
    return float4(fr_fp8_e4m3(v.x), fr_fp8_e4m3(v.y), fr_fp8_e4m3(v.z), fr_fp8_e4m3(v.w));
}
inline uint8_t fr_f32_to_fp8_e4m3(float x) {
    uint u = as_type<uint>(x);
    uint sign = (u >> 24u) & 0x80u;
    float ax = fabs(x);
    if (ax >= 448.0f) return uint8_t(sign | 0x7Eu);
    if (ax < 0.0009765625f) return uint8_t(sign);
    if (ax < 0.015625f) {
        uint m = uint(rint(ax * 512.0f));
        if (m >= 8u) return uint8_t(sign | 0x08u);
        return uint8_t(sign | (m & 0x7u));
    }
    uint au = u & 0x7FFFFFFFu;
    int exp = int(au >> 23u) - 127;
    uint frac = (au >> 19u) & 0xFu; /* 4 bits: 3 mant + 1 round */
    uint mant = (frac + 1u) >> 1u;
    if (mant >= 8u) { mant = 0u; exp += 1; }
    int e4 = exp + 7;
    if (e4 >= 15) {
        if (e4 > 15 || mant >= 7u) return uint8_t(sign | 0x7Eu);
    }
    if (e4 <= 0) return uint8_t(sign);
    return uint8_t(sign | (uint(e4) << 3u) | (mant & 0x7u));
}
inline float fr_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float fr_softplus(float x) {
    return (x > 20.0f) ? x : ((x < -20.0f) ? metal::precise::exp(x) : metal::precise::log(1.0f + metal::precise::exp(x)));
}

/* ============================================================================
 * 1. Trailing-PE RoPE (Split-Half OR Interleaved Pairs + Optional 3D M-RoPE!)
 * ============================================================================ */
struct FrRopeExtP {
    uint M; uint nh; uint hs; uint poff; uint pdim; uint sp;
    float th; float msc; uint hinv; uint interleaved;
    uint use_mrope; uint sec0; uint sec1; uint sec2;
};

struct FrBatchRagMeta { uint is_batch; uint max_seq; uint slot_id[32]; uint slot_pos[32]; };

kernel void be_m_rope_pe_ext(
    device float *buf [[buffer(0)]],
    device const float *inv_freq [[buffer(1)]],
    device const int32_t *pos3d [[buffer(2)]], /* [3, M] when use_mrope != 0 */
    constant FrRopeExtP &p [[buffer(3)]],
    constant FrBatchRagMeta &bm [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, m = tgid.y;
    uint half_d = p.pdim >> 1u;
    if (h >= p.nh || m >= p.M || tid >= half_d) return;
    float pos_f = (bm.is_batch != 0u) ? float(bm.slot_pos[m]) : float(p.sp + m);
    if (p.use_mrope != 0u) {
        uint plane = 0u;
        if (p.interleaved != 0u) {
            /* Qwen3-VL / Hy4.1 interleaved 3D M-RoPE: T,H,W,T,H,W,... up to 3*sec1/sec2 */
            uint mod3 = tid % 3u;
            if (mod3 == 1u && (tid / 3u) < p.sec1) plane = 1u;
            else if (mod3 == 2u && (tid / 3u) < p.sec2) plane = 2u;
        } else {
            if (tid >= p.sec0 + p.sec1) plane = 2u;
            else if (tid >= p.sec0) plane = 1u;
        }
        pos_f = float(pos3d[ulong(plane) * p.M + m]);
    }
    float freq = (p.hinv != 0u) ? inv_freq[tid] : metal::precise::pow(p.th, -float(2u * tid) / float(p.pdim));
    float ang = pos_f * freq;
    float c = metal::precise::cos(ang) * p.msc;
    float s = metal::precise::sin(ang) * p.msc;
    device float *v = buf + (ulong(m) * p.nh + h) * p.hs + p.poff;
    uint i0 = (p.interleaved != 0u) ? (2u * tid) : tid;
    uint i1 = (p.interleaved != 0u) ? (2u * tid + 1u) : (tid + half_d);
    float a = v[i0], b = v[i1];
    v[i0] = a * c - b * s;
    v[i1] = a * s + b * c;
}

/* ============================================================================
 * 2. Absorbed Latent MLA (24x-64x KV RAM savings, 42x decode BW savings!)
 *   - Latent KV cache stores BF16 [max_seq, kv_lora + pe_dim] (ONLY 1152 B/tok!)
 *   - Supports: learned attention sink, SWA window, sparse top-K indices,
 *     single-latent K=V (DS4.1), elementwise & headwise attention gate!
 * ============================================================================ */
struct FrMlaLatP { uint M; uint sp; uint kl; uint pe; uint ms; uint lat_mode; /* 0=BF16, 1=Q8_0, 2=FP8_E4M3 */ };
kernel void be_m_mla_latent_append_bf16(
    device const float *c_kv [[buffer(0)]],   /* [M, kl] (post kv_a_layernorm!) */
    device const float *k_pe [[buffer(1)]],   /* [M, kl + pe] (k_pe at +kl) */
    device uint16_t *lat_cache [[buffer(2)]], /* [max_batch * ms, kl + pe] BF16 */
    constant FrMlaLatP &p [[buffer(3)]],
    constant FrBatchRagMeta &bm [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    uint stride = p.kl + p.pe;
    if (d >= stride || m >= p.M) return;
    uint sl  = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint pos = (bm.is_batch != 0u) ? bm.slot_pos[m] : (p.sp + m);
    if (pos >= p.ms) return;
    float v = (d < p.kl) ? c_kv[ulong(m) * p.kl + d] : k_pe[ulong(m) * stride + d];
    lat_cache[(ulong(sl) * p.ms + pos) * stride + d] = uint16_t(as_type<uint>(v) >> 16u);
}

/* Quantized c_kv (Q8_0 INT8 or FP8_E4M3 per-32 group) + lossless BF16 k_pe latent append (0 B TG, 0 barriers!) */
kernel void be_m_mla_latent_append_quant(
    device const float *c_kv [[buffer(0)]],    /* [M, kl] */
    device const float *k_pe [[buffer(1)]],    /* [M, kl + pe] (k_pe at +kl) */
    device uint8_t *lat_cache [[buffer(2)]],   /* [max_batch * ms, kl + pe * 2] bytes */
    device float *lat_scale [[buffer(3)]],     /* [max_batch * ms, kl / 32] F32 scales */
    constant FrMlaLatP &p [[buffer(4)]],
    constant FrBatchRagMeta &bm [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint grp = tgid.x, m = tgid.y;
    uint n_cgrp = p.kl >> 5u;
    uint n_pgrp = (p.pe + 31u) >> 5u;
    if (m >= p.M || grp >= (n_cgrp + n_pgrp)) return;
    uint sl  = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint pos = (bm.is_batch != 0u) ? bm.slot_pos[m] : (p.sp + m);
    if (pos >= p.ms) return;
    ulong tok_idx = ulong(sl) * p.ms + pos;
    uint row_bytes = p.kl + p.pe * 2u;
    device uint8_t *dst_row = lat_cache + tok_idx * row_bytes;
    if (grp < n_cgrp) {
        uint d = grp * 32u + lane;
        float v = c_kv[ulong(m) * p.kl + d];
        float amax = simd_max(fabs(v));
        if (p.lat_mode == 2u) {
            float sc = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            dst_row[d] = fr_f32_to_fp8_e4m3(v * inv);
            if (lane == 0u) lat_scale[tok_idx * n_cgrp + grp] = sc;
        } else {
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q = int(clamp(rint(v * inv), -127.0f, 127.0f));
            ((device int8_t *)dst_row)[d] = int8_t(q);
            if (lane == 0u) lat_scale[tok_idx * n_cgrp + grp] = sc;
        }
    } else {
        uint pd = (grp - n_cgrp) * 32u + lane;
        if (pd < p.pe) {
            float v = k_pe[ulong(m) * (p.kl + p.pe) + p.kl + pd];
            ((device uint16_t *)(dst_row + p.kl))[pd] = uint16_t(as_type<uint>(v) >> 16u);
        }
    }
}

/* Absorb Q_nope [M, QH, nope] x W_UK [QH, nope, kl] -> Q_abs [M, QH, kl] (BF16 W_UK!) */
struct FrMlaAbsP { uint M; uint qh; uint nope; uint pe; uint kl; uint vd; };
kernel void be_m_mla_absorb_q_nope(
    device const float *q [[buffer(0)]],       /* [M, QH, nope + pe] */
    device const uint16_t *w_uk [[buffer(1)]], /* [QH, kl, nope] BF16 (pre-transposed for contiguous dot!) */
    device float *q_abs [[buffer(2)]],         /* [M, QH, kl + pe] */
    constant FrMlaAbsP &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint k_idx = tgid.x * 4u + sg;
    uint h = tgid.y, m = tgid.z;
    if (h >= p.qh || m >= p.M) return;
    uint hd = p.nope + p.pe, astr = p.kl + p.pe;
    device const float *qh_p = q + (ulong(m) * p.qh + h) * hd;
    device float *dst = q_abs + (ulong(m) * p.qh + h) * astr;
    if (k_idx < p.kl) {
        device const uint16_t *wr = w_uk + (ulong(h) * p.kl + k_idx) * p.nope;
        float acc = 0.0f;
        uint n4 = p.nope >> 2u;
        device const float4 *q4 = (device const float4 *)qh_p;
        device const ushort4 *w4 = (device const ushort4 *)wr;
        for (uint i = lane; i < n4; i += 32u) {
            ushort4 wu = w4[i];
            acc += dot(q4[i], float4(fr_bf16(wu.x), fr_bf16(wu.y), fr_bf16(wu.z), fr_bf16(wu.w)));
        }
        acc = simd_sum(acc);
        if (lane == 0u) dst[k_idx] = acc;
    } else if (k_idx < astr && lane == 0u) {
        dst[k_idx] = qh_p[p.nope + (k_idx - p.kl)];
    }
}

/* Batched M<=8 Absorbed Q_nope (reads W_uk ONCE across M tokens -> 6-8x less DRAM, 0-ULP bit-exact with M=1!) */
kernel void be_m_mla_absorb_q_nope_m8(
    device const float *q [[buffer(0)]],       /* [M, QH, nope + pe] */
    device const uint16_t *w_uk [[buffer(1)]], /* [QH, kl, nope] BF16 */
    device float *q_abs [[buffer(2)]],         /* [M, QH, kl + pe] */
    constant FrMlaAbsP &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint k_idx = tgid.x * 4u + sg;
    uint h = tgid.y, m0 = tgid.z * 8u;
    if (h >= p.qh || m0 >= p.M) return;
    uint mn = min(8u, p.M - m0);
    uint hd = p.nope + p.pe, astr = p.kl + p.pe;
    ulong q_mstr = ulong(p.qh) * hd;
    ulong d_mstr = ulong(p.qh) * astr;
    device const float *q_base = q + ulong(m0) * q_mstr + ulong(h) * hd;
    device float *d_base = q_abs + ulong(m0) * d_mstr + ulong(h) * astr;
    if (k_idx < p.kl) {
        device const ushort4 *w4 = (device const ushort4 *)(w_uk + (ulong(h) * p.kl + k_idx) * p.nope);
        uint n4 = p.nope >> 2u;
        device const float4 *q0 = (device const float4 *)(q_base + 0UL * q_mstr);
        device const float4 *q1 = (mn > 1u) ? (device const float4 *)(q_base + 1UL * q_mstr) : q0;
        device const float4 *q2 = (mn > 2u) ? (device const float4 *)(q_base + 2UL * q_mstr) : q0;
        device const float4 *q3 = (mn > 3u) ? (device const float4 *)(q_base + 3UL * q_mstr) : q0;
        device const float4 *q4 = (mn > 4u) ? (device const float4 *)(q_base + 4UL * q_mstr) : q0;
        device const float4 *q5 = (mn > 5u) ? (device const float4 *)(q_base + 5UL * q_mstr) : q0;
        device const float4 *q6 = (mn > 6u) ? (device const float4 *)(q_base + 6UL * q_mstr) : q0;
        device const float4 *q7 = (mn > 7u) ? (device const float4 *)(q_base + 7UL * q_mstr) : q0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint i = lane; i < n4; i += 32u) {
            ushort4 wu = w4[i];
            float4 wf = float4(fr_bf16(wu.x), fr_bf16(wu.y), fr_bf16(wu.z), fr_bf16(wu.w));
            a0 += dot(q0[i], wf);
            if (mn > 1u) a1 += dot(q1[i], wf);
            if (mn > 2u) a2 += dot(q2[i], wf);
            if (mn > 3u) a3 += dot(q3[i], wf);
            if (mn > 4u) a4 += dot(q4[i], wf);
            if (mn > 5u) a5 += dot(q5[i], wf);
            if (mn > 6u) a6 += dot(q6[i], wf);
            if (mn > 7u) a7 += dot(q7[i], wf);
        }
        a0 = simd_sum(a0);
        if (mn > 1u) a1 = simd_sum(a1);
        if (mn > 2u) a2 = simd_sum(a2);
        if (mn > 3u) a3 = simd_sum(a3);
        if (mn > 4u) a4 = simd_sum(a4);
        if (mn > 5u) a5 = simd_sum(a5);
        if (mn > 6u) a6 = simd_sum(a6);
        if (mn > 7u) a7 = simd_sum(a7);
        if (lane == 0u) {
            d_base[0UL * d_mstr + k_idx] = a0;
            if (mn > 1u) d_base[1UL * d_mstr + k_idx] = a1;
            if (mn > 2u) d_base[2UL * d_mstr + k_idx] = a2;
            if (mn > 3u) d_base[3UL * d_mstr + k_idx] = a3;
            if (mn > 4u) d_base[4UL * d_mstr + k_idx] = a4;
            if (mn > 5u) d_base[5UL * d_mstr + k_idx] = a5;
            if (mn > 6u) d_base[6UL * d_mstr + k_idx] = a6;
            if (mn > 7u) d_base[7UL * d_mstr + k_idx] = a7;
        }
    } else if (k_idx < astr && lane == 0u) {
        uint po = p.nope + (k_idx - p.kl);
        for (uint m = 0u; m < mn; ++m) d_base[ulong(m) * d_mstr + k_idx] = q_base[ulong(m) * q_mstr + po];
    }
}

/* Absorbed Latent MLA SDPA (Split-KV capable for M=1..16 + causal for M>=1!
 *   - Reads ONLY 576 BF16s (1.15 KB) per cached token!
 *   - Handles learned attention sink, sliding window, sparse top-K gather, and single-latent K=V! */
struct FrMlaSdpaP {
    uint M; uint sp; uint qh; uint kl; uint pe; float sc;
    uint win; uint has_sink; uint n_sparse; uint n_splits;
    uint split_bs; uint lat_mode; /* lat_mode: 0=BF16, 1=Q8_0 c_kv+BF16 k_pe, 2=FP8_E4M3 c_kv+BF16 k_pe */
};

__attribute__((always_inline)) inline void fr_mla_load_kv8_to_half4(
    device const uint8_t *lat_sl,
    device const float *lat_sc_sl,
    uint kt, uint gdk, uint kl, uint pe, uint lat_mode,
    threadgroup half4 *dst)
{
    uint stride = kl + pe;
    if (lat_mode == 0u) {
        if (gdk + 7u < stride) {
            uint4 r = *(device const uint4 *)(lat_sl + (ulong(kt) * stride + gdk) * 2ul);
            dst[0] = half4(clamp(float4(fr_bf16(uint16_t(r.x)), fr_bf16(uint16_t(r.x >> 16u)), fr_bf16(uint16_t(r.y)), fr_bf16(uint16_t(r.y >> 16u))), -65504.0f, 65504.0f));
            dst[1] = half4(clamp(float4(fr_bf16(uint16_t(r.z)), fr_bf16(uint16_t(r.z >> 16u)), fr_bf16(uint16_t(r.w)), fr_bf16(uint16_t(r.w >> 16u))), -65504.0f, 65504.0f));
        } else {
            device const uint16_t *kp = (device const uint16_t *)lat_sl + ulong(kt) * stride;
            half4 z0(0.0h), z1(0.0h);
            if (gdk + 0u < stride) z0.x = half(clamp(fr_bf16(kp[gdk + 0u]), -65504.0f, 65504.0f));
            if (gdk + 1u < stride) z0.y = half(clamp(fr_bf16(kp[gdk + 1u]), -65504.0f, 65504.0f));
            if (gdk + 2u < stride) z0.z = half(clamp(fr_bf16(kp[gdk + 2u]), -65504.0f, 65504.0f));
            if (gdk + 3u < stride) z0.w = half(clamp(fr_bf16(kp[gdk + 3u]), -65504.0f, 65504.0f));
            if (gdk + 4u < stride) z1.x = half(clamp(fr_bf16(kp[gdk + 4u]), -65504.0f, 65504.0f));
            if (gdk + 5u < stride) z1.y = half(clamp(fr_bf16(kp[gdk + 5u]), -65504.0f, 65504.0f));
            if (gdk + 6u < stride) z1.z = half(clamp(fr_bf16(kp[gdk + 6u]), -65504.0f, 65504.0f));
            if (gdk + 7u < stride) z1.w = half(clamp(fr_bf16(kp[gdk + 7u]), -65504.0f, 65504.0f));
            dst[0] = z0; dst[1] = z1;
        }
    } else {
        uint row_b = kl + pe * 2u;
        device const uint8_t *row_p = lat_sl + ulong(kt) * row_b;
        if (gdk + 7u < kl) {
            float sc = lat_sc_sl[ulong(kt) * (kl >> 5u) + (gdk >> 5u)];
            uint2 u = *(device const uint2 *)(row_p + gdk);
            if (lat_mode == 2u) {
                dst[0] = half4(clamp(fr_fp8_e4m3_4(as_type<uchar4>(u.x)) * sc, -65504.0f, 65504.0f));
                dst[1] = half4(clamp(fr_fp8_e4m3_4(as_type<uchar4>(u.y)) * sc, -65504.0f, 65504.0f));
            } else {
                dst[0] = half4(clamp(float4(as_type<char4>(u.x)) * sc, -65504.0f, 65504.0f));
                dst[1] = half4(clamp(float4(as_type<char4>(u.y)) * sc, -65504.0f, 65504.0f));
            }
        } else if (gdk >= kl) {
            uint poff = gdk - kl;
            if (poff + 7u < pe) {
                uint4 r = *(device const uint4 *)(row_p + kl + poff * 2u);
                dst[0] = half4(clamp(float4(fr_bf16(uint16_t(r.x)), fr_bf16(uint16_t(r.x >> 16u)), fr_bf16(uint16_t(r.y)), fr_bf16(uint16_t(r.y >> 16u))), -65504.0f, 65504.0f));
                dst[1] = half4(clamp(float4(fr_bf16(uint16_t(r.z)), fr_bf16(uint16_t(r.z >> 16u)), fr_bf16(uint16_t(r.w)), fr_bf16(uint16_t(r.w >> 16u))), -65504.0f, 65504.0f));
            } else {
                device const uint16_t *kp = (device const uint16_t *)(row_p + kl);
                half4 z0(0.0h), z1(0.0h);
                if (poff + 0u < pe) z0.x = half(clamp(fr_bf16(kp[poff + 0u]), -65504.0f, 65504.0f));
                if (poff + 1u < pe) z0.y = half(clamp(fr_bf16(kp[poff + 1u]), -65504.0f, 65504.0f));
                if (poff + 2u < pe) z0.z = half(clamp(fr_bf16(kp[poff + 2u]), -65504.0f, 65504.0f));
                if (poff + 3u < pe) z0.w = half(clamp(fr_bf16(kp[poff + 3u]), -65504.0f, 65504.0f));
                if (poff + 4u < pe) z1.x = half(clamp(fr_bf16(kp[poff + 4u]), -65504.0f, 65504.0f));
                if (poff + 5u < pe) z1.y = half(clamp(fr_bf16(kp[poff + 5u]), -65504.0f, 65504.0f));
                if (poff + 6u < pe) z1.z = half(clamp(fr_bf16(kp[poff + 6u]), -65504.0f, 65504.0f));
                if (poff + 7u < pe) z1.w = half(clamp(fr_bf16(kp[poff + 7u]), -65504.0f, 65504.0f));
                dst[0] = z0; dst[1] = z1;
            }
        } else {
            dst[0] = half4(0.0h); dst[1] = half4(0.0h);
        }
    }
}

/* MQA-16 Shared-Latent Split-KV Absorbed MLA Decode (Metal 3.2 simdgroup_half8x8, GOLD 7,680 B, 0 BC!)
 *   - 16x less DRAM reads of lat_kv vs per-head grid.y == qh!
 *   - 7,680 B (7.50 KiB <= 8 KiB) TG SRAM (GOLD!), 0 B alloca, 0 BC, MaxT=1024
 *   - Supports BF16, Q8_0 (c_kv INT8 + k_pe BF16), and FP8_E4M3 (c_kv FP8 + k_pe BF16)
 *   - Supports fixed split_bs (0-ULP B=1 == B=8 ragged batch parity!), nsp up to 128, SWA & sinks! */
kernel void be_m5_mla_mqa16_splitkv_fast512(
    device const float *q_abs [[buffer(0)]],      /* [M, qh, kl + pe] */
    device const uint8_t *lat_kv [[buffer(1)]],   /* [max_batch * max_seq, row_bytes] */
    device const float *lat_sc [[buffer(2)]],     /* [max_batch * max_seq, kl/32] (when lat_mode != 0) */
    device const float *sinks [[buffer(3)]],      /* [qh] optional learned sink logit */
    device float *part_out [[buffer(4)]],         /* [M, qh, n_splits, kl + 2] */
    constant FrMlaSdpaP &p [[buffer(5)]],
    constant FrBatchRagMeta &bm [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[32 * 68] __attribute__((aligned(16))); /* 4,352 B */
    threadgroup half sQ[16 * 68]  __attribute__((aligned(16))); /* 2,176 B */
    threadgroup half sP[16 * 36]  __attribute__((aligned(16))); /* 1,152 B -> Total 7,680 B (GOLD!) */
    uint spi = tgid.x, h0 = tgid.y * 16u, m = tgid.z;
    if (spi >= p.n_splits || h0 >= p.qh || m >= p.M) return;

    uint stride = p.kl + p.pe;
    uint sl = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint seq_len = (bm.is_batch != 0u) ? (bm.slot_pos[m] + 1u) : (p.sp + m + 1u);
    uint row_bytes = (p.lat_mode == 0u) ? (stride * 2u) : (p.kl + p.pe * 2u);
    device const uint8_t *lat_sl = lat_kv + ulong(sl) * bm.max_seq * row_bytes;
    device const float *lat_sc_sl = lat_sc + ulong(sl) * bm.max_seq * (p.kl >> 5u);
    uint t_lo = (p.win > 0u && seq_len > p.win) ? (seq_len - p.win) : 0u;
    uint total_n = seq_len - t_lo;
    uint per_sp = (p.split_bs > 0u) ? p.split_bs : ((total_n + p.n_splits - 1u) / p.n_splits);
    uint i_beg = spi * per_sp;
    uint i_end = min(total_n, i_beg + per_sp);
    uint t_lim = t_lo + i_end;
    uint n_tiles = min(8u, p.kl >> 6u);

    simdgroup_float8x8 o00(0.0f), o01(0.0f), o02(0.0f), o03(0.0f);
    simdgroup_float8x8 o04(0.0f), o05(0.0f), o06(0.0f), o07(0.0f);
    simdgroup_float8x8 o10(0.0f), o11(0.0f), o12(0.0f), o13(0.0f);
    simdgroup_float8x8 o14(0.0f), o15(0.0f), o16(0.0f), o17(0.0f);

    uint h_lo = h0 + sg;
    uint h_hi = h0 + 8u + sg;
    float m_max0 = (spi == 0u && p.has_sink != 0u && h_lo < p.qh) ? sinks[h_lo] : -INFINITY;
    float l_sum0 = (spi == 0u && p.has_sink != 0u && h_lo < p.qh) ? 1.0f : 0.0f;
    float m_max1 = (spi == 0u && p.has_sink != 0u && h_hi < p.qh) ? sinks[h_hi] : -INFINITY;
    float l_sum1 = (spi == 0u && p.has_sink != 0u && h_hi < p.qh) ? 1.0f : 0.0f;

    uint sg_m = sg >> 2u, sg_c = sg & 3u;
    uint qr = tid >> 4u, qc = (tid & 15u) * 4u;
    uint kr = tid >> 3u, kc = (tid & 7u) * 8u;
    const float sc_log2 = p.sc * 1.44269504089f;

    for (uint ii = i_beg; ii < i_end; ii += 32u) {
        uint t0 = t_lo + ii;
        simdgroup_float8x8 sc_acc(0.0f);
        for (uint d0 = 0u; d0 < stride; d0 += 64u) {
            uint gh = h0 + qr, gdq = d0 + qc;
            threadgroup half4 *dq = (threadgroup half4 *)(sQ + qr * 68u + qc);
            if (gh < p.qh && gdq + 3u < stride) {
                float4 qv = *(device const float4 *)(q_abs + (ulong(m) * p.qh + gh) * stride + gdq);
                *dq = half4(clamp(qv, -65504.0f, 65504.0f));
            } else {
                half4 z(0.0h);
                if (gh < p.qh) {
                    device const float *qp = q_abs + (ulong(m) * p.qh + gh) * stride;
                    if (gdq + 0u < stride) z.x = half(clamp(qp[gdq + 0u], -65504.0f, 65504.0f));
                    if (gdq + 1u < stride) z.y = half(clamp(qp[gdq + 1u], -65504.0f, 65504.0f));
                    if (gdq + 2u < stride) z.z = half(clamp(qp[gdq + 2u], -65504.0f, 65504.0f));
                    if (gdq + 3u < stride) z.w = half(clamp(qp[gdq + 3u], -65504.0f, 65504.0f));
                }
                *dq = z;
            }
            uint kt = t0 + kr, gdk = d0 + kc;
            threadgroup half4 *dkv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_lim) {
                fr_mla_load_kv8_to_half4(lat_sl, lat_sc_sl, kt, gdk, p.kl, p.pe, p.lat_mode, dkv);
            } else {
                dkv[0] = half4(0.0h); dkv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sQ + (sg_m * 8u) * 68u + ks, 68u);
                simdgroup_load(mk, sKV + (sg_c * 8u) * 68u + ks, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(sc_acc, mq, mk, sc_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *sS = (threadgroup float *)sKV;
        threadgroup float *sDiag = sS + 576u;
        simdgroup_store(sc_acc, sS + sg * 72u, 8u);
        if (tid < 128u) sDiag[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kpos = t0 + lane;
        uint tile_c = lane >> 3u, in_c = lane & 7u;
        #define FR_MQA16_SM(ROW_OFF, SG_BLK, HEAD_ID, MMAX, LSUM, DIAG_OFF) do { \
            float score = sS[((SG_BLK) * 4u + tile_c) * 72u + sg * 8u + in_c] * sc_log2; \
            bool valid = ((HEAD_ID) < p.qh) && (kpos < t_lim); \
            if (!valid) score = -1e30f; \
            float rmax = simd_max(score); \
            float alp = 1.0f, pv = 0.0f; \
            if (rmax > -1e29f) { \
                float pm_l2 = ((MMAX) == -INFINITY) ? -1e30f : ((MMAX) * 1.44269504089f); \
                float nm_l2 = max(pm_l2, rmax); \
                alp = ((MMAX) == -INFINITY) ? 0.0f : fast::exp2(pm_l2 - nm_l2); \
                pv = valid ? fast::exp2(score - nm_l2) : 0.0f; \
                (LSUM) = (LSUM) * alp + simd_sum(pv); \
                (MMAX) = nm_l2 * 0.69314718056f; \
            } \
            sP[(ROW_OFF) * 36u + lane] = half(pv); \
            if (lane == 0u) sDiag[(DIAG_OFF) + sg * 8u + sg] = alp; \
        } while (0)
        FR_MQA16_SM(sg,      0u, h_lo, m_max0, l_sum0, 0u);
        FR_MQA16_SM(sg + 8u, 1u, h_hi, m_max1, l_sum1, 64u);
        #undef FR_MQA16_SM
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_alp0, m_alp1, m_tmp;
        simdgroup_load(m_alp0, sDiag, 8u);
        simdgroup_load(m_alp1, sDiag + 64u, 8u);
        #define FR_MQA16_SC(O0, O1) do { \
            simdgroup_multiply(m_tmp, m_alp0, (O0)); (O0) = m_tmp; \
            simdgroup_multiply(m_tmp, m_alp1, (O1)); (O1) = m_tmp; \
        } while (0)
        if (n_tiles > 0u) FR_MQA16_SC(o00, o10);
        if (n_tiles > 1u) FR_MQA16_SC(o01, o11);
        if (n_tiles > 2u) FR_MQA16_SC(o02, o12);
        if (n_tiles > 3u) FR_MQA16_SC(o03, o13);
        if (n_tiles > 4u) FR_MQA16_SC(o04, o14);
        if (n_tiles > 5u) FR_MQA16_SC(o05, o15);
        if (n_tiles > 6u) FR_MQA16_SC(o06, o16);
        if (n_tiles > 7u) FR_MQA16_SC(o07, o17);
        #undef FR_MQA16_SC
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0u; c < n_tiles; ++c) {
            uint kt = t0 + kr, gdv = c * 64u + kc;
            threadgroup half4 *dv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_lim) {
                fr_mla_load_kv8_to_half4(lat_sl, lat_sc_sl, kt, gdv, p.kl, p.pe, p.lat_mode, dv);
            } else {
                dv[0] = half4(0.0h); dv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #define FR_MQA16_V(O0, O1) do { \
                for (uint ks = 0u; ks < 32u; ks += 8u) { \
                    simdgroup_half8x8 mp0, mp1, mv; \
                    simdgroup_load(mv,  sKV + ks * 68u + sg * 8u, 68u); \
                    simdgroup_load(mp0, sP + ks, 36u); \
                    simdgroup_load(mp1, sP + 8u * 36u + ks, 36u); \
                    simdgroup_multiply_accumulate((O0), mp0, mv, (O0)); \
                    simdgroup_multiply_accumulate((O1), mp1, mv, (O1)); \
                } \
            } while (0)
            if      (c == 0u) FR_MQA16_V(o00, o10);
            else if (c == 1u) FR_MQA16_V(o01, o11);
            else if (c == 2u) FR_MQA16_V(o02, o12);
            else if (c == 3u) FR_MQA16_V(o03, o13);
            else if (c == 4u) FR_MQA16_V(o04, o14);
            else if (c == 5u) FR_MQA16_V(o05, o15);
            else if (c == 6u) FR_MQA16_V(o06, o16);
            else              FR_MQA16_V(o07, o17);
            #undef FR_MQA16_V
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sOut = (threadgroup float *)sKV;
    uint pstr = p.kl + 2u;
    #define FR_MQA16_ST(O0, O1, CIDX) do { \
        if ((CIDX) < n_tiles) { \
            uint col0 = (CIDX) * 64u + sg * 8u; \
            simdgroup_store((O0), sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + r < p.qh && col0 + c < p.kl) \
                    part_out[((ulong(m) * p.qh + h0 + r) * p.n_splits + spi) * pstr + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_store((O1), sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + 8u + r < p.qh && col0 + c < p.kl) \
                    part_out[((ulong(m) * p.qh + h0 + 8u + r) * p.n_splits + spi) * pstr + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)
    FR_MQA16_ST(o00, o10, 0u); FR_MQA16_ST(o01, o11, 1u); FR_MQA16_ST(o02, o12, 2u); FR_MQA16_ST(o03, o13, 3u);
    FR_MQA16_ST(o04, o14, 4u); FR_MQA16_ST(o05, o15, 5u); FR_MQA16_ST(o06, o16, 6u); FR_MQA16_ST(o07, o17, 7u);
    #undef FR_MQA16_ST
    if (lane == 0u) {
        if (h_lo < p.qh) {
            device float *d0 = part_out + ((ulong(m) * p.qh + h_lo) * p.n_splits + spi) * pstr;
            d0[p.kl] = m_max0; d0[p.kl + 1u] = l_sum0;
        }
        if (h_hi < p.qh) {
            device float *d1 = part_out + ((ulong(m) * p.qh + h_hi) * p.n_splits + spi) * pstr;
            d1[p.kl] = m_max1; d1[p.kl + 1u] = l_sum1;
        }
    }
}

/* MQA-16 Shared-Latent FlashMLA Prefill (Metal 3.2 fallback: 1 token x 16 heads, 256 threads, GOLD 7,680 B, 0 BC!) */
kernel void be_m5_mla_flash_prefill_mqa16(
    device const float *q_abs [[buffer(0)]],      /* [M, qh, kl + pe] */
    device const uint8_t *lat_kv [[buffer(1)]],   /* [max_seq, row_bytes] */
    device const float *lat_sc [[buffer(2)]],     /* [max_seq, kl/32] */
    device const float *sinks [[buffer(3)]],      /* [qh] optional learned sink logit */
    device float *lat_out [[buffer(4)]],          /* [M, qh, kl] */
    constant FrMlaSdpaP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[32 * 68] __attribute__((aligned(16))); /* 4,352 B */
    threadgroup half sQ[16 * 68]  __attribute__((aligned(16))); /* 2,176 B */
    threadgroup half sP[16 * 36]  __attribute__((aligned(16))); /* 1,152 B -> Total 7,680 B (GOLD, 0 BC!) */
    uint q0 = tgid.x, h0 = tgid.y * 16u;
    if (q0 >= p.M || h0 >= p.qh) return;
    uint stride = p.kl + p.pe;
    uint t_max = p.sp + q0 + 1u;
    uint t_lo = (p.win > 0u && t_max > p.win) ? (t_max - p.win) : 0u;
    uint n_tiles = min(8u, p.kl >> 6u);

    simdgroup_float8x8 o00(0.0f), o01(0.0f), o02(0.0f), o03(0.0f);
    simdgroup_float8x8 o04(0.0f), o05(0.0f), o06(0.0f), o07(0.0f);
    simdgroup_float8x8 o10(0.0f), o11(0.0f), o12(0.0f), o13(0.0f);
    simdgroup_float8x8 o14(0.0f), o15(0.0f), o16(0.0f), o17(0.0f);

    uint h_lo = h0 + sg, h_hi = h0 + 8u + sg;
    float m_max0 = (p.has_sink != 0u && h_lo < p.qh) ? sinks[h_lo] : -INFINITY;
    float l_sum0 = (p.has_sink != 0u && h_lo < p.qh) ? 1.0f : 0.0f;
    float m_max1 = (p.has_sink != 0u && h_hi < p.qh) ? sinks[h_hi] : -INFINITY;
    float l_sum1 = (p.has_sink != 0u && h_hi < p.qh) ? 1.0f : 0.0f;

    uint sg_m = sg >> 2u, sg_c = sg & 3u;
    uint qr = tid >> 4u, qc = (tid & 15u) * 4u;
    uint kr = tid >> 3u, kc = (tid & 7u) * 8u;
    const float sc_log2 = p.sc * 1.44269504089f;

    for (uint t0 = t_lo; t0 < t_max; t0 += 32u) {
        simdgroup_float8x8 sc_acc(0.0f);
        for (uint d0 = 0u; d0 < stride; d0 += 64u) {
            uint gh = h0 + qr, gdq = d0 + qc;
            threadgroup half4 *dq = (threadgroup half4 *)(sQ + qr * 68u + qc);
            if (gh < p.qh && gdq + 3u < stride) {
                float4 qv = *(device const float4 *)(q_abs + (ulong(q0) * p.qh + gh) * stride + gdq);
                *dq = half4(clamp(qv, -65504.0f, 65504.0f));
            } else {
                half4 z(0.0h);
                if (gh < p.qh) {
                    device const float *qp = q_abs + (ulong(q0) * p.qh + gh) * stride;
                    if (gdq + 0u < stride) z.x = half(clamp(qp[gdq + 0u], -65504.0f, 65504.0f));
                    if (gdq + 1u < stride) z.y = half(clamp(qp[gdq + 1u], -65504.0f, 65504.0f));
                    if (gdq + 2u < stride) z.z = half(clamp(qp[gdq + 2u], -65504.0f, 65504.0f));
                    if (gdq + 3u < stride) z.w = half(clamp(qp[gdq + 3u], -65504.0f, 65504.0f));
                }
                *dq = z;
            }
            uint kt = t0 + kr, gdk = d0 + kc;
            threadgroup half4 *dkv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_max) fr_mla_load_kv8_to_half4(lat_kv, lat_sc, kt, gdk, p.kl, p.pe, p.lat_mode, dkv);
            else { dkv[0] = half4(0.0h); dkv[1] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sQ  + (sg_m * 8u) * 68u + ks, 68u);
                simdgroup_load(mk, sKV + (sg_c * 8u) * 68u + ks, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(sc_acc, mq, mk, sc_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *sS = (threadgroup float *)sKV;
        threadgroup float *sDiag = sS + 576u;
        simdgroup_store(sc_acc, sS + sg * 72u, 8u);
        if (tid < 128u) sDiag[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kpos = t0 + lane;
        uint tile_c = lane >> 3u, in_c = lane & 7u;
        #define FR_PF32_SM(ROW_OFF, SG_BLK, HEAD_ID, MMAX, LSUM, DIAG_OFF) do { \
            float score = sS[((SG_BLK) * 4u + tile_c) * 72u + sg * 8u + in_c] * sc_log2; \
            bool valid = ((HEAD_ID) < p.qh) && (kpos < t_max); \
            if (!valid) score = -1e30f; \
            float rmax = simd_max(score); \
            float alp = 1.0f, pv = 0.0f; \
            if (rmax > -1e29f) { \
                float pm_l2 = ((MMAX) == -INFINITY) ? -1e30f : ((MMAX) * 1.44269504089f); \
                float nm_l2 = max(pm_l2, rmax); \
                alp = ((MMAX) == -INFINITY) ? 0.0f : fast::exp2(pm_l2 - nm_l2); \
                pv = valid ? fast::exp2(score - nm_l2) : 0.0f; \
                (LSUM) = (LSUM) * alp + simd_sum(pv); \
                (MMAX) = nm_l2 * 0.69314718056f; \
            } \
            sP[(ROW_OFF) * 36u + lane] = half(pv); \
            if (lane == 0u) sDiag[(DIAG_OFF) + sg * 8u + sg] = alp; \
        } while (0)
        FR_PF32_SM(sg,      0u, h_lo, m_max0, l_sum0, 0u);
        FR_PF32_SM(sg + 8u, 1u, h_hi, m_max1, l_sum1, 64u);
        #undef FR_PF32_SM
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_alp0, m_alp1, m_tmp;
        simdgroup_load(m_alp0, sDiag, 8u);
        simdgroup_load(m_alp1, sDiag + 64u, 8u);
        #define FR_PF32_SC(O0, O1) do { \
            simdgroup_multiply(m_tmp, m_alp0, (O0)); (O0) = m_tmp; \
            simdgroup_multiply(m_tmp, m_alp1, (O1)); (O1) = m_tmp; \
        } while (0)
        if (n_tiles > 0u) FR_PF32_SC(o00, o10);
        if (n_tiles > 1u) FR_PF32_SC(o01, o11);
        if (n_tiles > 2u) FR_PF32_SC(o02, o12);
        if (n_tiles > 3u) FR_PF32_SC(o03, o13);
        if (n_tiles > 4u) FR_PF32_SC(o04, o14);
        if (n_tiles > 5u) FR_PF32_SC(o05, o15);
        if (n_tiles > 6u) FR_PF32_SC(o06, o16);
        if (n_tiles > 7u) FR_PF32_SC(o07, o17);
        #undef FR_PF32_SC
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0u; c < n_tiles; ++c) {
            uint kt = t0 + kr, gdv = c * 64u + kc;
            threadgroup half4 *dv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_max) fr_mla_load_kv8_to_half4(lat_kv, lat_sc, kt, gdv, p.kl, p.pe, p.lat_mode, dv);
            else { dv[0] = half4(0.0h); dv[1] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #define FR_PF32_V(O0, O1) do { \
                for (uint ks = 0u; ks < 32u; ks += 8u) { \
                    simdgroup_half8x8 mp0, mp1, mv; \
                    simdgroup_load(mv,  sKV + ks * 68u + sg * 8u, 68u); \
                    simdgroup_load(mp0, sP + ks, 36u); \
                    simdgroup_load(mp1, sP + 8u * 36u + ks, 36u); \
                    simdgroup_multiply_accumulate((O0), mp0, mv, (O0)); \
                    simdgroup_multiply_accumulate((O1), mp1, mv, (O1)); \
                } \
            } while (0)
            if      (c == 0u) FR_PF32_V(o00, o10);
            else if (c == 1u) FR_PF32_V(o01, o11);
            else if (c == 2u) FR_PF32_V(o02, o12);
            else if (c == 3u) FR_PF32_V(o03, o13);
            else if (c == 4u) FR_PF32_V(o04, o14);
            else if (c == 5u) FR_PF32_V(o05, o15);
            else if (c == 6u) FR_PF32_V(o06, o16);
            else              FR_PF32_V(o07, o17);
            #undef FR_PF32_V
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sOut = (threadgroup float *)sKV;
    threadgroup float *sDiag = (threadgroup float *)sQ;
    if (tid < 128u) sDiag[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        sDiag[ 0u + sg * 8u + sg] = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        sDiag[64u + sg * 8u + sg] = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 mi0, mi1, m_out;
    simdgroup_load(mi0, sDiag +  0u, 8u);
    simdgroup_load(mi1, sDiag + 64u, 8u);
    #define FR_PF32_ST(O0, O1, CIDX) do { \
        if ((CIDX) < n_tiles) { \
            uint col0 = (CIDX) * 64u + sg * 8u; \
            simdgroup_multiply(m_out, mi0, (O0)); \
            simdgroup_store(m_out, sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + r < p.qh && col0 + c < p.kl) \
                    lat_out[(ulong(q0) * p.qh + h0 + r) * p.kl + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_multiply(m_out, mi1, (O1)); \
            simdgroup_store(m_out, sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + 8u + r < p.qh && col0 + c < p.kl) \
                    lat_out[(ulong(q0) * p.qh + h0 + 8u + r) * p.kl + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)
    FR_PF32_ST(o00, o10, 0u); FR_PF32_ST(o01, o11, 1u); FR_PF32_ST(o02, o12, 2u); FR_PF32_ST(o03, o13, 3u);
    FR_PF32_ST(o04, o14, 4u); FR_PF32_ST(o05, o15, 5u); FR_PF32_ST(o06, o16, 6u); FR_PF32_ST(o07, o17, 7u);
    #undef FR_PF32_ST
}

kernel void be_m_mla_absorbed_sdpa_part(
    device const float *q_abs [[buffer(0)]],      /* [M, QH, kl + pe] */
    device const uint16_t *lat_kv [[buffer(1)]],  /* [max_batch * max_seq, kl + pe] BF16 */
    device const float *sinks [[buffer(2)]],      /* [QH] optional learned sink logit */
    device const int32_t *sp_idx [[buffer(3)]],   /* [M, n_sparse] optional sparse KV indices */
    device float *part_out [[buffer(4)]],         /* [M, QH, n_splits, kl + 2] (out[kl], m, l) */
    constant FrMlaSdpaP &p [[buffer(5)]],
    constant FrBatchRagMeta &bm [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint spi = tgid.x, h = tgid.y, m = tgid.z;
    if (spi >= p.n_splits || h >= p.qh || m >= p.M) return;
    uint stride = p.kl + p.pe;
    uint sl = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint seq_len = (bm.is_batch != 0u) ? (bm.slot_pos[m] + 1u) : (p.sp + m + 1u);
    device const uint16_t *lat_sl = lat_kv + ulong(sl) * bm.max_seq * stride;
    uint t_lo = (p.win > 0u && seq_len > p.win) ? (seq_len - p.win) : 0u;
    uint total_n = (p.n_sparse > 0u && p.n_sparse < (seq_len - t_lo)) ? p.n_sparse : (seq_len - t_lo);
    uint per_sp = (total_n + p.n_splits - 1u) / p.n_splits;
    uint i_beg = spi * per_sp;
    uint i_end = min(total_n, i_beg + per_sp);

    /* 128 threads (4 SGs): stage Q_abs[kl+pe] in threadgroup SRAM (2.3 KiB!) -> 0 DRAM re-reads! */
    threadgroup float sQ[640];
    threadgroup float sOut[512];
    threadgroup float sDot[4];
    device const float *qh = q_abs + (ulong(m) * p.qh + h) * stride;
    for (uint d = tid; d < stride; d += 128u) sQ[d] = qh[d];
    for (uint d = tid; d < p.kl; d += 128u) sOut[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = (spi == 0u && p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum = (spi == 0u && p.has_sink != 0u) ? 1.0f : 0.0f;

    for (uint ii = i_beg; ii < i_end; ++ii) {
        uint t = (p.n_sparse > 0u && p.n_sparse < (seq_len - t_lo)) ? uint(sp_idx[ulong(m) * p.n_sparse + ii]) : (t_lo + ii);
        if (t >= seq_len) continue;
        device const ushort4 *kv4 = (device const ushort4 *)(lat_sl + ulong(t) * stride);
        float dpart = 0.0f;
        uint s4 = stride >> 2u;
        for (uint j = tid; j < s4; j += 128u) {
            ushort4 ku = kv4[j];
            float4 kv = float4(fr_bf16(ku.x), fr_bf16(ku.y), fr_bf16(ku.z), fr_bf16(ku.w));
            dpart += dot(kv, *(threadgroup const float4 *)(sQ + j * 4u));
        }
        dpart = simd_sum(dpart);
        if (lane == 0u) sDot[sg] = dpart;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (sDot[0] + sDot[1] + sDot[2] + sDot[3]) * p.sc;
        float nm = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - nm);
        float beta  = metal::precise::exp(score - nm);
        l_sum = l_sum * alpha + beta;
        m_max = nm;
        uint kl4 = p.kl >> 2u;
        for (uint j = tid; j < kl4; j += 128u) {
            ushort4 ku = kv4[j];
            float4 kv = float4(fr_bf16(ku.x), fr_bf16(ku.y), fr_bf16(ku.z), fr_bf16(ku.w));
            threadgroup float4 *op = (threadgroup float4 *)(sOut + j * 4u);
            *op = (*op) * alpha + kv * beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst = part_out + ((ulong(m) * p.qh + h) * p.n_splits + spi) * (p.kl + 2u);
    for (uint d = tid; d < p.kl; d += 128u) dst[d] = sOut[d];
    if (tid == 0u) { dst[p.kl] = m_max; dst[p.kl + 1u] = l_sum; }
}

/* Wave 10E: 1-Pass Register-Resident 4-Token-Per-Barrier Absorbed MLA Decode (kl == 512, pe <= 128)!
 * - 64 B TG SRAM (100% occupancy M1-M5), 0 B alloca, 1024 MaxT
 * - Reads lat_kv[t] ONCE per token into registers (2x less DRAM BW vs 2-pass)
 * - 1 threadgroup_barrier per 4 KV tokens (8x fewer barriers)
 * - Supports ragged batching (slot_id/slot_pos), learned sinks, and SWA! */
kernel void be_m_mla_absorbed_sdpa_fast512(
    device const float *q_abs [[buffer(0)]],      /* [M, QH, 512 + pe] */
    device const uint16_t *lat_kv [[buffer(1)]],  /* [max_batch * max_seq, 512 + pe] BF16 */
    device const float *sinks [[buffer(2)]],      /* [QH] optional learned sink logit */
    device float *part_out [[buffer(3)]],         /* [M, QH, n_splits, 514] */
    constant FrMlaSdpaP &p [[buffer(4)]],
    constant FrBatchRagMeta &bm [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint spi = tgid.x, h = tgid.y, m = tgid.z;
    if (spi >= p.n_splits || h >= p.qh || m >= p.M) return;
    uint stride = 512u + p.pe;
    uint sl = (bm.is_batch != 0u) ? bm.slot_id[m] : 0u;
    uint seq_len = (bm.is_batch != 0u) ? (bm.slot_pos[m] + 1u) : (p.sp + m + 1u);
    device const uint16_t *lat_sl = lat_kv + ulong(sl) * bm.max_seq * stride;
    uint t_lo = (p.win > 0u && seq_len > p.win) ? (seq_len - p.win) : 0u;
    uint total_n = seq_len - t_lo;
    uint per_sp = (total_n + p.n_splits - 1u) / p.n_splits;
    uint i_beg = spi * per_sp;
    uint i_end = min(total_n, i_beg + per_sp);

    device const float *qh = q_abs + (ulong(m) * p.qh + h) * stride;
    float4 q_v = *(device const float4 *)(qh + tid * 4u);
    uint pe4 = p.pe >> 2u;
    float4 q_pe = (tid < pe4) ? *(device const float4 *)(qh + 512u + tid * 4u) : float4(0.0f);
    float4 o_acc = float4(0.0f);

    threadgroup float sDot[32]; /* 2 banks x 4 tokens x 4 SGs: a slow simdgroup may still read the last bank */
    uint bk = 0u;
    float m_max = (spi == 0u && p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum = (spi == 0u && p.has_sink != 0u) ? 1.0f : 0.0f;

    uint ii = i_beg;
    for (; ii + 3u < i_end; ii += 4u) {
        uint t0 = t_lo + ii;
        device const ushort4 *k0 = (device const ushort4 *)(lat_sl + ulong(t0 + 0u) * stride);
        device const ushort4 *k1 = (device const ushort4 *)(lat_sl + ulong(t0 + 1u) * stride);
        device const ushort4 *k2 = (device const ushort4 *)(lat_sl + ulong(t0 + 2u) * stride);
        device const ushort4 *k3 = (device const ushort4 *)(lat_sl + ulong(t0 + 3u) * stride);
        ushort4 u0 = k0[tid], u1 = k1[tid], u2 = k2[tid], u3 = k3[tid];
        float4 kv0 = float4(fr_bf16(u0.x), fr_bf16(u0.y), fr_bf16(u0.z), fr_bf16(u0.w));
        float4 kv1 = float4(fr_bf16(u1.x), fr_bf16(u1.y), fr_bf16(u1.z), fr_bf16(u1.w));
        float4 kv2 = float4(fr_bf16(u2.x), fr_bf16(u2.y), fr_bf16(u2.z), fr_bf16(u2.w));
        float4 kv3 = float4(fr_bf16(u3.x), fr_bf16(u3.y), fr_bf16(u3.z), fr_bf16(u3.w));
        float d0 = dot(kv0, q_v), d1 = dot(kv1, q_v), d2 = dot(kv2, q_v), d3 = dot(kv3, q_v);
        if (tid < pe4) {
            ushort4 p0 = k0[128u + tid], p1 = k1[128u + tid], p2 = k2[128u + tid], p3 = k3[128u + tid];
            d0 += dot(float4(fr_bf16(p0.x), fr_bf16(p0.y), fr_bf16(p0.z), fr_bf16(p0.w)), q_pe);
            d1 += dot(float4(fr_bf16(p1.x), fr_bf16(p1.y), fr_bf16(p1.z), fr_bf16(p1.w)), q_pe);
            d2 += dot(float4(fr_bf16(p2.x), fr_bf16(p2.y), fr_bf16(p2.z), fr_bf16(p2.w)), q_pe);
            d3 += dot(float4(fr_bf16(p3.x), fr_bf16(p3.y), fr_bf16(p3.z), fr_bf16(p3.w)), q_pe);
        }
        d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
        bk ^= 16u;
        if (lane == 0u) {
            sDot[bk + 0u * 4u + sg] = d0; sDot[bk + 1u * 4u + sg] = d1;
            sDot[bk + 2u * 4u + sg] = d2; sDot[bk + 3u * 4u + sg] = d3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc0 = (sDot[bk + 0u] + sDot[bk + 1u] + sDot[bk + 2u] + sDot[bk + 3u])  * p.sc;
        float sc1 = (sDot[bk + 4u] + sDot[bk + 5u] + sDot[bk + 6u] + sDot[bk + 7u])  * p.sc;
        float sc2 = (sDot[bk + 8u] + sDot[bk + 9u] + sDot[bk + 10u] + sDot[bk + 11u]) * p.sc;
        float sc3 = (sDot[bk + 12u] + sDot[bk + 13u] + sDot[bk + 14u] + sDot[bk + 15u]) * p.sc;
        float nm = max(m_max, max(max(sc0, sc1), max(sc2, sc3)));
        float alp = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - nm);
        float b0 = metal::precise::exp(sc0 - nm);
        float b1 = metal::precise::exp(sc1 - nm);
        float b2 = metal::precise::exp(sc2 - nm);
        float b3 = metal::precise::exp(sc3 - nm);
        l_sum = l_sum * alp + (b0 + b1 + b2 + b3);
        m_max = nm;
        o_acc = o_acc * alp + kv0 * b0 + kv1 * b1 + kv2 * b2 + kv3 * b3;
    }
    for (; ii < i_end; ++ii) {
        uint t = t_lo + ii;
        device const ushort4 *kt = (device const ushort4 *)(lat_sl + ulong(t) * stride);
        ushort4 ut = kt[tid];
        float4 kv = float4(fr_bf16(ut.x), fr_bf16(ut.y), fr_bf16(ut.z), fr_bf16(ut.w));
        float dt = dot(kv, q_v);
        if (tid < pe4) {
            ushort4 pt = kt[128u + tid];
            dt += dot(float4(fr_bf16(pt.x), fr_bf16(pt.y), fr_bf16(pt.z), fr_bf16(pt.w)), q_pe);
        }
        dt = simd_sum(dt);
        bk ^= 16u;
        if (lane == 0u) sDot[bk + sg] = dt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = (sDot[bk] + sDot[bk + 1u] + sDot[bk + 2u] + sDot[bk + 3u]) * p.sc;
        float nm = max(m_max, sc);
        float alp = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - nm);
        float bt  = metal::precise::exp(sc - nm);
        l_sum = l_sum * alp + bt;
        m_max = nm;
        o_acc = o_acc * alp + kv * bt;
    }

    device float *dst = part_out + ((ulong(m) * p.qh + h) * p.n_splits + spi) * 514u;
    *(device float4 *)(dst + tid * 4u) = o_acc;
    if (tid == 0u) { dst[512u] = m_max; dst[513u] = l_sum; }
}

kernel void be_m_mla_absorbed_sdpa_merge(
    device const float *part_out [[buffer(0)]], /* [M, QH, n_splits, kl + 2] */
    device float *lat_out [[buffer(1)]],        /* [M, QH, kl] */
    constant FrMlaSdpaP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.qh || m >= p.M) return;
    threadgroup float s_w[256]; /* 1,024 B GOLD: cache split weights once per TG! */
    threadgroup float s_meta[2];
    device const float *base = part_out + (ulong(m) * p.qh + h) * p.n_splits * (p.kl + 2u);
    uint nsp_c = min(p.n_splits, 256u);
    if (tid == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < p.n_splits; ++s) gm = max(gm, base[s * (p.kl + 2u) + p.kl]);
        float gl = 0.0f;
        for (uint s = 0u; s < p.n_splits; ++s) {
            float ms = base[s * (p.kl + 2u) + p.kl];
            float ls = base[s * (p.kl + 2u) + p.kl + 1u];
            float w = (ms > -INFINITY && ls > 0.0f) ? metal::precise::exp(ms - gm) : 0.0f;
            if (s < 256u) s_w[s] = w;
            gl = fma(ls, w, gl);
        }
        s_meta[0] = gm;
        s_meta[1] = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = s_meta[0], inv_l = s_meta[1];
    device float *dst = lat_out + (ulong(m) * p.qh + h) * p.kl;
    for (uint d = tid; d < p.kl; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < nsp_c; ++s) {
            float w = s_w[s];
            if (w > 0.0f) acc = fma(base[s * (p.kl + 2u) + d], w, acc);
        }
        for (uint s = nsp_c; s < p.n_splits; ++s) {
            float ms = base[s * (p.kl + 2u) + p.kl];
            if (ms > -INFINITY) acc = fma(base[s * (p.kl + 2u) + d], metal::precise::exp(ms - gm), acc);
        }
        dst[d] = acc * inv_l;
    }
}

/* Project absorbed latent output [M, QH, kl] x W_UV [QH, vd, kl] -> [M, QH, vd] + optional sigmoid gate! */
struct FrMlaVProjP { uint M; uint qh; uint kl; uint vd; uint gate_mode; /* 0=none, 1=elemwise, 2=headwise */ };
kernel void be_m_mla_project_v(
    device const float *lat_out [[buffer(0)]], /* [M, QH, kl] */
    device const uint16_t *w_uv [[buffer(1)]], /* [QH, vd, kl] BF16 */
    device const float *gate [[buffer(2)]],    /* [M, QH*vd] (mode=1) or [M, QH] (mode=2) */
    device float *out [[buffer(3)]],           /* [M, QH, vd] */
    constant FrMlaVProjP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint v_idx = tgid.x * 4u + sg;
    uint h = tgid.y, m = tgid.z;
    if (v_idx >= p.vd || h >= p.qh || m >= p.M) return;
    device const float4 *l4 = (device const float4 *)(lat_out + (ulong(m) * p.qh + h) * p.kl);
    device const ushort4 *w4 = (device const ushort4 *)(w_uv + (ulong(h) * p.vd + v_idx) * p.kl);
    float acc = 0.0f;
    uint kl4 = p.kl >> 2u;
    for (uint i = lane; i < kl4; i += 32u) {
        ushort4 wu = w4[i];
        acc += dot(l4[i], float4(fr_bf16(wu.x), fr_bf16(wu.y), fr_bf16(wu.z), fr_bf16(wu.w)));
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.gate_mode == 1u) acc *= fr_sigmoid(gate[(ulong(m) * p.qh + h) * p.vd + v_idx]);
        else if (p.gate_mode == 2u) acc *= fr_sigmoid(gate[ulong(m) * p.qh + h]);
        out[(ulong(m) * p.qh + h) * p.vd + v_idx] = acc;
    }
}

/* Batched M<=8 MLA V Projection (reads W_uv ONCE across M tokens -> 6-8x less DRAM, 0-ULP bit-exact with M=1!) */
kernel void be_m_mla_project_v_m8(
    device const float *lat_out [[buffer(0)]], /* [M, QH, kl] */
    device const uint16_t *w_uv [[buffer(1)]], /* [QH, vd, kl] BF16 */
    device const float *gate [[buffer(2)]],    /* [M, QH*vd] (mode=1) or [M, QH] (mode=2) */
    device float *out [[buffer(3)]],           /* [M, QH, vd] */
    constant FrMlaVProjP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint v_idx = tgid.x * 4u + sg;
    uint h = tgid.y, m0 = tgid.z * 8u;
    if (v_idx >= p.vd || h >= p.qh || m0 >= p.M) return;
    uint mn = min(8u, p.M - m0);
    ulong l_mstr = ulong(p.qh) * p.kl;
    device const float *l_base = lat_out + ulong(m0) * l_mstr + ulong(h) * p.kl;
    device const float4 *l0 = (device const float4 *)(l_base + 0UL * l_mstr);
    device const float4 *l1 = (mn > 1u) ? (device const float4 *)(l_base + 1UL * l_mstr) : l0;
    device const float4 *l2 = (mn > 2u) ? (device const float4 *)(l_base + 2UL * l_mstr) : l0;
    device const float4 *l3 = (mn > 3u) ? (device const float4 *)(l_base + 3UL * l_mstr) : l0;
    device const float4 *l4 = (mn > 4u) ? (device const float4 *)(l_base + 4UL * l_mstr) : l0;
    device const float4 *l5 = (mn > 5u) ? (device const float4 *)(l_base + 5UL * l_mstr) : l0;
    device const float4 *l6 = (mn > 6u) ? (device const float4 *)(l_base + 6UL * l_mstr) : l0;
    device const float4 *l7 = (mn > 7u) ? (device const float4 *)(l_base + 7UL * l_mstr) : l0;
    device const ushort4 *w4 = (device const ushort4 *)(w_uv + (ulong(h) * p.vd + v_idx) * p.kl);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    uint kl4 = p.kl >> 2u;
    for (uint i = lane; i < kl4; i += 32u) {
        ushort4 wu = w4[i];
        float4 wf = float4(fr_bf16(wu.x), fr_bf16(wu.y), fr_bf16(wu.z), fr_bf16(wu.w));
        a0 += dot(l0[i], wf);
        if (mn > 1u) a1 += dot(l1[i], wf);
        if (mn > 2u) a2 += dot(l2[i], wf);
        if (mn > 3u) a3 += dot(l3[i], wf);
        if (mn > 4u) a4 += dot(l4[i], wf);
        if (mn > 5u) a5 += dot(l5[i], wf);
        if (mn > 6u) a6 += dot(l6[i], wf);
        if (mn > 7u) a7 += dot(l7[i], wf);
    }
    a0 = simd_sum(a0);
    if (mn > 1u) a1 = simd_sum(a1);
    if (mn > 2u) a2 = simd_sum(a2);
    if (mn > 3u) a3 = simd_sum(a3);
    if (mn > 4u) a4 = simd_sum(a4);
    if (mn > 5u) a5 = simd_sum(a5);
    if (mn > 6u) a6 = simd_sum(a6);
    if (mn > 7u) a7 = simd_sum(a7);
    if (lane == 0u) {
        float av[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
        for (uint m = 0u; m < mn; ++m) {
            float v = av[m];
            ulong gm = ulong(m0 + m);
            if (p.gate_mode == 1u) v *= fr_sigmoid(gate[(gm * p.qh + h) * p.vd + v_idx]);
            else if (p.gate_mode == 2u) v *= fr_sigmoid(gate[gm * p.qh + h]);
            out[(gm * p.qh + h) * p.vd + v_idx] = v;
        }
    }
}

/* ============================================================================
 * 3. KDA (Key-Dependent Decay Attention — Ling-3.3 63/72 layers!)
 *   - Separate depthwise causal conv1d + SiLU on Q, K, V (ck=4)
 *   - Per-element diagonal decay: exp(max(-exp(A_log[h]) * softplus(f + dt_bias), lb))
 *   - Coalesced float4 state S[hv, dk, dv] recurrence + RMSNorm * gate(g)
 * ============================================================================ */
struct FrKdaConvP { uint M; uint D; uint ck; uint apply_silu; };
kernel void be_m_kda_conv1d_silu(
    device float *x [[buffer(0)]],        /* [M, D] in-place */
    device const float *cw [[buffer(1)]], /* [D, ck] */
    device float *st [[buffer(2)]],       /* [D, ck - 1] */
    constant FrKdaConvP &p [[buffer(3)]],
    uint d [[thread_position_in_grid]])
{
    if (d >= p.D) return;
    uint km1 = p.ck - 1u;
    device const float *c = cw + ulong(d) * p.ck;
    device float *s = st + ulong(d) * km1;
    float h0 = (km1 > 0u) ? s[0] : 0.0f;
    float h1 = (km1 > 1u) ? s[1] : 0.0f;
    float h2 = (km1 > 2u) ? s[2] : 0.0f;
    for (uint m = 0u; m < p.M; ++m) {
        float cur = x[ulong(m) * p.D + d];
        float sum = cur * c[km1];
        if (km1 == 3u) {
            sum = fma(h0, c[0], fma(h1, c[1], fma(h2, c[2], sum)));
            h0 = h1; h1 = h2; h2 = cur;
        } else if (km1 == 2u) {
            sum = fma(h0, c[0], fma(h1, c[1], sum));
            h0 = h1; h1 = cur;
        } else if (km1 == 1u) {
            sum = fma(h0, c[0], sum);
            h0 = cur;
        }
        x[ulong(m) * p.D + d] = (p.apply_silu != 0u) ? (sum * fr_sigmoid(sum)) : sum;
    }
    if (km1 > 0u) s[0] = h0;
    if (km1 > 1u) s[1] = h1;
    if (km1 > 2u) s[2] = h2;
}

struct FrKdaStepP {
    uint M; uint hk; uint hv; uint dk; uint dv;
    float lb; float eps; uint safe_gate; uint g_headwise;
};
kernel void be_m_kda_recur_step(
    device const float *q_in [[buffer(0)]],   /* [M, hk * dk] */
    device const float *k_in [[buffer(1)]],   /* [M, hk * dk] */
    device const float *v_in [[buffer(2)]],   /* [M, hv * dv] */
    device const float *f_in [[buffer(3)]],   /* [M, hv * dk] */
    device const float *b_in [[buffer(4)]],   /* [M, hv] */
    device const float *alog [[buffer(5)]],   /* [hv] */
    device const float *dtb [[buffer(6)]],    /* [hv * dk] */
    device float *state [[buffer(7)]],        /* [hv, dk, dv] */
    device float *y_out [[buffer(8)]],        /* [M, hv * dv] */
    constant FrKdaStepP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    /* Grid = (dv / 16, hv), threads = 128 (4 SGs x 4 dv-cols/SG = 16 dv cols/TG, coalesced float4!) */
    uint dv0 = tgid.x * 16u + sg * 4u;
    uint h = tgid.y;
    if (h >= p.hv || dv0 >= p.dv) return;
    uint kh = (p.hv == p.hk) ? h : (h / (p.hv / p.hk));
    float rate = metal::precise::exp(alog[h]);
    float q_sc = rsqrt(float(p.dk));
    threadgroup float sQ[256], sK[256], sDec[256];
    threadgroup float sNq[4], sNk[4];

    for (uint m = 0u; m < p.M; ++m) {
        device const float *qm = q_in + (ulong(m) * p.hk + kh) * p.dk;
        device const float *km = k_in + (ulong(m) * p.hk + kh) * p.dk;
        device const float *fm = f_in + (ulong(m) * p.hv + h)  * p.dk;
        device const float *dt = dtb  + ulong(h) * p.dk;
        float sq = 0.0f, sk = 0.0f;
        for (uint d = tid; d < p.dk; d += 128u) {
            float qv = qm[d], kv = km[d];
            sq = fma(qv, qv, sq); sk = fma(kv, kv, sk);
            float gr = (p.safe_gate != 0u)
                ? (p.lb * fr_sigmoid(rate * (fm[d] + dt[d])))
                : (-rate * fr_softplus(fm[d] + dt[d]));
            sDec[d] = metal::precise::exp(gr);
        }
        sq = simd_sum(sq); sk = simd_sum(sk);
        if (lane == 0u) { sNq[sg] = sq; sNk[sg] = sk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_q = rsqrt(sNq[0] + sNq[1] + sNq[2] + sNq[3] + 1e-6f) * q_sc;
        float inv_k = rsqrt(sNk[0] + sNk[1] + sNk[2] + sNk[3] + 1e-6f);
        for (uint d = tid; d < p.dk; d += 128u) { sQ[d] = qm[d] * inv_q; sK[d] = km[d] * inv_k; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float beta = fr_sigmoid(b_in[ulong(m) * p.hv + h]);
        device float *Sh = state + ulong(h) * p.dk * p.dv;
        float4 vpred = float4(0.0f);
        for (uint d = lane; d < p.dk; d += 32u) {
            device float4 *sp = (device float4 *)(Sh + ulong(d) * p.dv + dv0);
            float4 sv = (*sp) * sDec[d];
            *sp = sv;
            vpred += sv * sK[d];
        }
        vpred = float4(simd_sum(vpred.x), simd_sum(vpred.y), simd_sum(vpred.z), simd_sum(vpred.w));
        float4 vm = *(device const float4 *)(v_in + (ulong(m) * p.hv + h) * p.dv + dv0);
        float4 delta = (vm - vpred) * beta;
        const bool state_only = ((p.g_headwise & 2u) != 0u);
        float4 yv = float4(0.0f);
        for (uint d = lane; d < p.dk; d += 32u) {
            device float4 *sp = (device float4 *)(Sh + ulong(d) * p.dv + dv0);
            float4 sv = (*sp) + delta * sK[d];
            *sp = sv;
            if (!state_only) yv += sv * sQ[d];
        }
        if (!state_only) {
            yv = float4(simd_sum(yv.x), simd_sum(yv.y), simd_sum(yv.z), simd_sum(yv.w));
            if (lane == 0u) *(device float4 *)(y_out + (ulong(m) * p.hv + h) * p.dv + dv0) = yv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * Wave 12C: 3-Dispatch Chunked WY BT=64 KDA Prefill (<= 16 KiB TG, 0 B Alloca!)
 *   1. be_m_kda_wy64_pairwise_tri: L2 norm + vector-decay G[r,d] + K_hat/Q_hat/K_end + pairwise A, QKT
 *   2. be_m_kda_wy64_forward_sub:  64x64 exact lower-triangular forward substitution T_inv = A^-1
 *   3. be_m_kda_wy64_recur:        Register-resident S[dk,dv] simdgroup_float8x8 batched recurrence!
 * ============================================================================ */
kernel void be_m_kda_wy64_pairwise_tri(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *f_in [[buffer(2)]],
    device const float *b_in [[buffer(3)]],
    device const float *alog [[buffer(4)]],
    device const float *dtb [[buffer(5)]],
    device float *qhat_out [[buffer(6)]],   /* [M, hv * dk] */
    device float *khat_out [[buffer(7)]],   /* [M, hv * dk] */
    device float *kend_out [[buffer(8)]],   /* [M, hv * dk] */
    device float *gend_out [[buffer(9)]],   /* [hv, n_chunks, dk] (exp(G_end)) */
    device float *tinv_out [[buffer(10)]],  /* [hv, n_chunks, 4096] */
    device float *qkt_out [[buffer(11)]],   /* [hv, n_chunks, 4096] */
    constant FrKdaStepP &p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint cidx = tgid.x, h = tgid.y;
    const uint n_chunks = (p.M + 63u) >> 6u;
    if (cidx >= n_chunks || h >= p.hv) return;
    const uint c0 = cidx * 64u;
    const uint clen = min(64u, p.M - c0);
    const uint kh = (p.hv == p.hk) ? h : (h / (p.hv / p.hk));
    const float rate = metal::precise::exp(alog[h]);
    const float q_sc = rsqrt(float(p.dk));
    const ulong blk_base = (ulong(h) * n_chunks + cidx) * 4096u;
    const ulong ge_base  = (ulong(h) * n_chunks + cidx) * p.dk;

    threadgroup float sQ[64 * 16]; /* 4,096 B */
    threadgroup float sK[64 * 17]; /* 4,352 B (stride 17 = 0 bank conflicts on c*17+dl!) */
    threadgroup float sG[64 * 17]; /* 4,352 B (stride 17 = 0 bank conflicts on c*17+dl!) */
    threadgroup float sB[64], sInvQ[64], sInvK[64]; /* 768 B -> Total 13,568 B <= 16 KiB! */

    /* Step 1: Per-row L2 norms + beta */
    for (uint r = sg; r < clen; r += 4u) {
        device const float *qm = q_in + (ulong(c0 + r) * p.hk + kh) * p.dk;
        device const float *km = k_in + (ulong(c0 + r) * p.hk + kh) * p.dk;
        float sq = 0.0f, sk = 0.0f;
        for (uint d = lane; d < p.dk; d += 32u) { float qv = qm[d], kv = km[d]; sq = fma(qv, qv, sq); sk = fma(kv, kv, sk); }
        sq = simd_sum(sq); sk = simd_sum(sk);
        if (lane == 0u) {
            sInvQ[r] = rsqrt(sq + 1e-6f) * q_sc;
            sInvK[r] = rsqrt(sk + 1e-6f);
            sB[r]    = fr_sigmoid(b_in[ulong(c0 + r) * p.hv + h]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Step 2: Tile across d in chunks of 16, accumulating exact vector-decay pairwise dots */
    for (uint d0 = 0u; d0 < p.dk; d0 += 16u) {
        /* 16 threads do inclusive prefix-sum along r=0..clen-1 for their d_loc column! */
        if (tid < 16u) {
            uint d = d0 + tid;
            float dt_v = dtb[ulong(h) * p.dk + d];
            float g_acc = 0.0f;
            for (uint r = 0u; r < clen; ++r) {
                float fv = f_in[(ulong(c0 + r) * p.hv + h) * p.dk + d];
                float gr = (p.safe_gate != 0u)
                    ? (p.lb * fr_sigmoid(rate * (fv + dt_v)))
                    : (-rate * fr_softplus(fv + dt_v));
                g_acc += gr;
                sG[r * 17u + tid] = g_acc;
                sQ[r * 16u + tid] = q_in[(ulong(c0 + r) * p.hk + kh) * p.dk + d] * sInvQ[r];
                sK[r * 17u + tid] = k_in[(ulong(c0 + r) * p.hk + kh) * p.dk + d] * sInvK[r];
            }
            float g_end = (clen > 0u) ? sG[(clen - 1u) * 17u + tid] : 0.0f;
            gend_out[ge_base + d] = metal::precise::exp(g_end);
            for (uint r = 0u; r < clen; ++r) {
                float gr = sG[r * 17u + tid];
                float eg = metal::precise::exp(gr);
                float ee = metal::precise::exp(g_end - gr);
                ulong out_o = (ulong(c0 + r) * p.hv + h) * p.dk + d;
                qhat_out[out_o] = sQ[r * 16u + tid] * eg;
                khat_out[out_o] = sK[r * 17u + tid] * eg;
                kend_out[out_o] = sK[r * 17u + tid] * ee;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_first = (d0 == 0u);
        const bool is_last  = (d0 + 16u >= p.dk);
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            uint r = idx >> 6u, c = idx & 63u;
            if (r >= c && r < clen) {
                float dkk = 0.0f, dqk = 0.0f;
                #pragma clang loop unroll(full)
                for (uint dl = 0u; dl < 16u; ++dl) {
                    float dec = metal::precise::exp(sG[r * 17u + dl] - sG[c * 17u + dl]);
                    float kc = sK[c * 17u + dl] * dec;
                    dkk = fma(sK[r * 17u + dl], kc, dkk);
                    dqk = fma(sQ[r * 16u + dl], kc, dqk);
                }
                float tot_kk = is_first ? dkk : (tinv_out[blk_base + idx] + dkk);
                float tot_qk = is_first ? dqk : (qkt_out[blk_base + idx] + dqk);
                if (is_last) {
                    tinv_out[blk_base + idx] = (r > c) ? (-sB[r] * tot_kk) : 1.0f;
                    qkt_out[blk_base + idx]  = tot_qk;
                } else {
                    tinv_out[blk_base + idx] = tot_kk;
                    qkt_out[blk_base + idx]  = tot_qk;
                }
            } else if (is_last) {
                tinv_out[blk_base + idx] = (r == c) ? 1.0f : 0.0f;
                qkt_out[blk_base + idx]  = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Dispatch 2: 64x64 Exact Lower-Triangular Forward Substitution (16.0 KiB TG, 0 B Alloca!) */
kernel void be_m_kda_wy64_forward_sub(
    device float *tinv [[buffer(0)]], /* [hv, n_chunks, 4096] in-place */
    constant FrKdaStepP &p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint cidx = tgid.x, h = tgid.y;
    const uint n_chunks = (p.M + 63u) >> 6u;
    if (cidx >= n_chunks || h >= p.hv) return;
    const uint clen = min(64u, p.M - cidx * 64u);
    const ulong blk_base = (ulong(h) * n_chunks + cidx) * 4096u;
    threadgroup float sT[64 * 64]; /* 16,384 B (16.0 KiB) */

    for (uint i = tid; i < 4096u; i += 64u) sT[i] = tinv[blk_base + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 1u; r < clen; ++r) {
        float acc = 0.0f;
        if (tid < r) {
            acc = sT[r * 64u + tid];
            for (uint k = tid + 1u; k < r; ++k) acc = fma(sT[r * 64u + k], sT[k * 64u + tid], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < r) sT[r * 64u + tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < 4096u; i += 64u) tinv[blk_base + i] = sT[i];
}

/* Dispatch 3: Register-Resident S[dk=128, dv=128] simdgroup_float8x8 BT=64 KDA Recurrence (16.0 KiB TG, 0 B Alloca!) */
kernel void be_m_kda_wy64_recur(
    device const float *qhat_in [[buffer(0)]],
    device const float *khat_in [[buffer(1)]],
    device const float *kend_in [[buffer(2)]],
    device const float *gend_in [[buffer(3)]],
    device const float *v_in [[buffer(4)]],
    device const float *b_in [[buffer(5)]],
    device const float *tinv_in [[buffer(6)]],
    device const float *qkt_in [[buffer(7)]],
    device float *state [[buffer(8)]],     /* [hv, dk, dv] */
    device float *y_out [[buffer(9)]],     /* [M, hv * dv] */
    constant FrKdaStepP &p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint dv_tg = tgid.x * 32u;
    const uint dv_sg = dv_tg + sg * 8u;
    const uint h = tgid.y;
    if (h >= p.hv || dv_tg >= p.dv) return;
    const uint n_chunks = (p.M + 63u) >> 6u;

    threadgroup float sMat[64 * 32]  __attribute__((aligned(16))); /* 8,192 B (rhs / U) */
    threadgroup float sQK[64 * 16]   __attribute__((aligned(16))); /* 4,096 B */
    threadgroup float sTblk[32 * 32] __attribute__((aligned(16))); /* 4,096 B -> Total = 16,384 B (16.0 KiB)! */

    /* Load S[dk=128, dv_sg..dv_sg+7] into 16 simdgroup_float8x8 registers ONCE! */
    device float *Sh = state + ulong(h) * p.dk * p.dv + dv_sg;
    simdgroup_float8x8 st0, st1, st2, st3, st4, st5, st6, st7;
    simdgroup_float8x8 st8, st9, st10, st11, st12, st13, st14, st15;
    simdgroup_load(st0,  Sh + ulong(  0u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st1,  Sh + ulong(  8u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st2,  Sh + ulong( 16u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st3,  Sh + ulong( 24u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st4,  Sh + ulong( 32u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st5,  Sh + ulong( 40u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st6,  Sh + ulong( 48u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st7,  Sh + ulong( 56u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st8,  Sh + ulong( 64u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st9,  Sh + ulong( 72u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st10, Sh + ulong( 80u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st11, Sh + ulong( 88u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st12, Sh + ulong( 96u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st13, Sh + ulong(104u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st14, Sh + ulong(112u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_load(st15, Sh + ulong(120u) * p.dv, p.dv, ulong2(0), false);

    for (uint cidx = 0u; cidx < n_chunks; ++cidx) {
        const uint c0 = cidx * 64u;
        const uint clen = min(64u, p.M - c0);
        const ulong blk_base = (ulong(h) * n_chunks + cidx) * 4096u;
        const ulong ge_base  = (ulong(h) * n_chunks + cidx) * p.dk;

        /* Step A: Compute KS[64, 32] -> sMat, and QS[64, 32] -> y_out (two 32-row halves!) */
        for (uint hm = 0u; hm < 2u; ++hm) {
            uint r_off = hm * 32u;
            simdgroup_float8x8 ks0(0.0f), ks1(0.0f), ks2(0.0f), ks3(0.0f);
            simdgroup_float8x8 qs0(0.0f), qs1(0.0f), qs2(0.0f), qs3(0.0f);
            #define KDA_KS_PAIR(KOFF, STA, STB) do { \
                for (uint i = tid; i < 128u; i += 128u) { \
                    uint lr = i >> 2u, lc4 = (i & 3u) * 4u; \
                    uint gr = r_off + lr; \
                    if (gr < clen) { \
                        ulong o = (ulong(c0 + gr) * p.hv + h) * p.dk + (KOFF) + lc4; \
                        *(threadgroup float4 *)(sQK + lr * 16u + lc4)       = *(device const float4 *)(khat_in + o); \
                        *(threadgroup float4 *)(sQK + 512u + lr * 16u + lc4) = *(device const float4 *)(qhat_in + o); \
                    } else { \
                        *(threadgroup float4 *)(sQK + lr * 16u + lc4)       = float4(0.0f); \
                        *(threadgroup float4 *)(sQK + 512u + lr * 16u + lc4) = float4(0.0f); \
                    } \
                } \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                simdgroup_float8x8 a0, a1; \
                simdgroup_load(a0, sQK +   0u, 16u); simdgroup_load(a1, sQK +   8u, 16u); \
                simdgroup_multiply_accumulate(ks0, a0, (STA), ks0); simdgroup_multiply_accumulate(ks0, a1, (STB), ks0); \
                simdgroup_load(a0, sQK + 128u, 16u); simdgroup_load(a1, sQK + 136u, 16u); \
                simdgroup_multiply_accumulate(ks1, a0, (STA), ks1); simdgroup_multiply_accumulate(ks1, a1, (STB), ks1); \
                simdgroup_load(a0, sQK + 256u, 16u); simdgroup_load(a1, sQK + 264u, 16u); \
                simdgroup_multiply_accumulate(ks2, a0, (STA), ks2); simdgroup_multiply_accumulate(ks2, a1, (STB), ks2); \
                simdgroup_load(a0, sQK + 384u, 16u); simdgroup_load(a1, sQK + 392u, 16u); \
                simdgroup_multiply_accumulate(ks3, a0, (STA), ks3); simdgroup_multiply_accumulate(ks3, a1, (STB), ks3); \
                simdgroup_load(a0, sQK + 512u, 16u); simdgroup_load(a1, sQK + 520u, 16u); \
                simdgroup_multiply_accumulate(qs0, a0, (STA), qs0); simdgroup_multiply_accumulate(qs0, a1, (STB), qs0); \
                simdgroup_load(a0, sQK + 640u, 16u); simdgroup_load(a1, sQK + 648u, 16u); \
                simdgroup_multiply_accumulate(qs1, a0, (STA), qs1); simdgroup_multiply_accumulate(qs1, a1, (STB), qs1); \
                simdgroup_load(a0, sQK + 768u, 16u); simdgroup_load(a1, sQK + 776u, 16u); \
                simdgroup_multiply_accumulate(qs2, a0, (STA), qs2); simdgroup_multiply_accumulate(qs2, a1, (STB), qs2); \
                simdgroup_load(a0, sQK + 896u, 16u); simdgroup_load(a1, sQK + 904u, 16u); \
                simdgroup_multiply_accumulate(qs3, a0, (STA), qs3); simdgroup_multiply_accumulate(qs3, a1, (STB), qs3); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)
            KDA_KS_PAIR(  0u, st0,  st1);  KDA_KS_PAIR( 16u, st2,  st3);
            KDA_KS_PAIR( 32u, st4,  st5);  KDA_KS_PAIR( 48u, st6,  st7);
            KDA_KS_PAIR( 64u, st8,  st9);  KDA_KS_PAIR( 80u, st10, st11);
            KDA_KS_PAIR( 96u, st12, st13); KDA_KS_PAIR(112u, st14, st15);
            #undef KDA_KS_PAIR
            simdgroup_store(ks0, sMat + (r_off +  0u) * 32u + sg * 8u, 32u);
            simdgroup_store(ks1, sMat + (r_off +  8u) * 32u + sg * 8u, 32u);
            simdgroup_store(ks2, sMat + (r_off + 16u) * 32u + sg * 8u, 32u);
            simdgroup_store(ks3, sMat + (r_off + 24u) * 32u + sg * 8u, 32u);
            simdgroup_store(qs0, sTblk +   0u + sg * 8u, 32u);
            simdgroup_store(qs1, sTblk + 256u + sg * 8u, 32u);
            simdgroup_store(qs2, sTblk + 512u + sg * 8u, 32u);
            simdgroup_store(qs3, sTblk + 768u + sg * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 1024u; i += 128u) {
                uint lr = i >> 5u, c = i & 31u, gr = r_off + lr;
                if (gr < clen) y_out[(ulong(c0 + gr) * p.hv + h) * p.dv + dv_tg + c] = sTblk[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Step B: rhs = beta * (V - KS) in-place in sMat */
        for (uint i = tid; i < 2048u; i += 128u) {
            uint r = i >> 5u, c = i & 31u;
            if (r < clen) {
                float vr = v_in[(ulong(c0 + r) * p.hv + h) * p.dv + dv_tg + c];
                float br = fr_sigmoid(b_in[ulong(c0 + r) * p.hv + h]);
                sMat[i] = br * (vr - sMat[i]);
            } else {
                sMat[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Step C: U = T_inv[64, 64] * rhs (compute U1 FIRST so R0 stays intact in sMat[0..31]!) */
        {
            simdgroup_float8x8 u10(0.0f), u11(0.0f), u12(0.0f), u13(0.0f);
            for (uint kb = 0u; kb < 2u; ++kb) {
                for (uint i = tid; i < 1024u; i += 128u) {
                    uint lr = i >> 5u, lc = i & 31u;
                    sTblk[i] = tinv_in[blk_base + (32u + lr) * 64u + kb * 32u + lc];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_float8x8 bR, aT;
                    simdgroup_load(bR, sMat + (kb * 32u + ks) * 32u + sg * 8u, 32u);
                    simdgroup_load(aT, sTblk +   0u + ks, 32u); simdgroup_multiply_accumulate(u10, aT, bR, u10);
                    simdgroup_load(aT, sTblk + 256u + ks, 32u); simdgroup_multiply_accumulate(u11, aT, bR, u11);
                    simdgroup_load(aT, sTblk + 512u + ks, 32u); simdgroup_multiply_accumulate(u12, aT, bR, u12);
                    simdgroup_load(aT, sTblk + 768u + ks, 32u); simdgroup_multiply_accumulate(u13, aT, bR, u13);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_float8x8 u00(0.0f), u01(0.0f), u02(0.0f), u03(0.0f);
            for (uint i = tid; i < 1024u; i += 128u) {
                uint lr = i >> 5u, lc = i & 31u;
                sTblk[i] = tinv_in[blk_base + lr * 64u + lc];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 bR, aT;
                simdgroup_load(bR, sMat + ks * 32u + sg * 8u, 32u);
                simdgroup_load(aT, sTblk +   0u + ks, 32u); simdgroup_multiply_accumulate(u00, aT, bR, u00);
                simdgroup_load(aT, sTblk + 256u + ks, 32u); simdgroup_multiply_accumulate(u01, aT, bR, u01);
                simdgroup_load(aT, sTblk + 512u + ks, 32u); simdgroup_multiply_accumulate(u02, aT, bR, u02);
                simdgroup_load(aT, sTblk + 768u + ks, 32u); simdgroup_multiply_accumulate(u03, aT, bR, u03);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(u00, sMat +  0u * 32u + sg * 8u, 32u);
            simdgroup_store(u01, sMat +  8u * 32u + sg * 8u, 32u);
            simdgroup_store(u02, sMat + 16u * 32u + sg * 8u, 32u);
            simdgroup_store(u03, sMat + 24u * 32u + sg * 8u, 32u);
            simdgroup_store(u10, sMat + 32u * 32u + sg * 8u, 32u);
            simdgroup_store(u11, sMat + 40u * 32u + sg * 8u, 32u);
            simdgroup_store(u12, sMat + 48u * 32u + sg * 8u, 32u);
            simdgroup_store(u13, sMat + 56u * 32u + sg * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Step D: y_out += QKT[64, 64] * U[64, 32] */
        for (uint hm = 0u; hm < 2u; ++hm) {
            uint r_off = hm * 32u;
            simdgroup_float8x8 y0(0.0f), y1(0.0f), y2(0.0f), y3(0.0f);
            for (uint kb = 0u; kb <= hm; ++kb) {
                for (uint i = tid; i < 1024u; i += 128u) {
                    uint lr = i >> 5u, lc = i & 31u;
                    sTblk[i] = qkt_in[blk_base + (r_off + lr) * 64u + kb * 32u + lc];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_float8x8 bU, aQ;
                    simdgroup_load(bU, sMat + (kb * 32u + ks) * 32u + sg * 8u, 32u);
                    simdgroup_load(aQ, sTblk +   0u + ks, 32u); simdgroup_multiply_accumulate(y0, aQ, bU, y0);
                    simdgroup_load(aQ, sTblk + 256u + ks, 32u); simdgroup_multiply_accumulate(y1, aQ, bU, y1);
                    simdgroup_load(aQ, sTblk + 512u + ks, 32u); simdgroup_multiply_accumulate(y2, aQ, bU, y2);
                    simdgroup_load(aQ, sTblk + 768u + ks, 32u); simdgroup_multiply_accumulate(y3, aQ, bU, y3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(y0, sTblk +   0u + sg * 8u, 32u);
            simdgroup_store(y1, sTblk + 256u + sg * 8u, 32u);
            simdgroup_store(y2, sTblk + 512u + sg * 8u, 32u);
            simdgroup_store(y3, sTblk + 768u + sg * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 1024u; i += 128u) {
                uint lr = i >> 5u, c = i & 31u, gr = r_off + lr;
                if (gr < clen) y_out[(ulong(c0 + gr) * p.hv + h) * p.dv + dv_tg + c] += sTblk[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Step E: Decay S[dk, dv] row-wise by exp(G_end[d]) and update S += K_end^T[128, 64] * U[64, 32]! */
        for (uint i = tid; i < 256u; i += 128u) sTblk[i] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #define KDA_DEC_UPD(KOFF, STA, STB) do { \
            if (tid < 16u) { \
                uint blk = tid >> 3u, r = tid & 7u; \
                sTblk[blk * 72u + r * 8u + r] = gend_in[ge_base + (KOFF) + tid]; \
            } \
            for (uint i = tid; i < 256u; i += 128u) { \
                uint lr = i >> 2u, lc4 = (i & 3u) * 4u; \
                *(threadgroup float4 *)(sQK + lr * 16u + lc4) = (lr < clen) \
                    ? *(device const float4 *)(kend_in + (ulong(c0 + lr) * p.hv + h) * p.dk + (KOFF) + lc4) \
                    : float4(0.0f); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_float8x8 mD0, mD1, mT; \
            simdgroup_load(mD0, sTblk +  0u, 8u); simdgroup_multiply(mT, mD0, (STA)); (STA) = mT; \
            simdgroup_load(mD1, sTblk + 72u, 8u); simdgroup_multiply(mT, mD1, (STB)); (STB) = mT; \
            for (uint ts = 0u; ts < 64u; ts += 8u) { \
                simdgroup_float8x8 aK0, aK1, bU; \
                simdgroup_load(aK0, sQK + ts * 16u + 0u, 16u, ulong2(0), true); \
                simdgroup_load(aK1, sQK + ts * 16u + 8u, 16u, ulong2(0), true); \
                simdgroup_load(bU,  sMat + ts * 32u + sg * 8u, 32u); \
                simdgroup_multiply_accumulate((STA), aK0, bU, (STA)); \
                simdgroup_multiply_accumulate((STB), aK1, bU, (STB)); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)
        KDA_DEC_UPD(  0u, st0,  st1);  KDA_DEC_UPD( 16u, st2,  st3);
        KDA_DEC_UPD( 32u, st4,  st5);  KDA_DEC_UPD( 48u, st6,  st7);
        KDA_DEC_UPD( 64u, st8,  st9);  KDA_DEC_UPD( 80u, st10, st11);
        KDA_DEC_UPD( 96u, st12, st13); KDA_DEC_UPD(112u, st14, st15);
        #undef KDA_DEC_UPD
    }

    simdgroup_store(st0,  Sh + ulong(  0u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st1,  Sh + ulong(  8u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st2,  Sh + ulong( 16u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st3,  Sh + ulong( 24u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st4,  Sh + ulong( 32u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st5,  Sh + ulong( 40u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st6,  Sh + ulong( 48u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st7,  Sh + ulong( 56u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st8,  Sh + ulong( 64u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st9,  Sh + ulong( 72u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st10, Sh + ulong( 80u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st11, Sh + ulong( 88u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st12, Sh + ulong( 96u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st13, Sh + ulong(104u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st14, Sh + ulong(112u) * p.dv, p.dv, ulong2(0), false);
    simdgroup_store(st15, Sh + ulong(120u) * p.dv, p.dv, ulong2(0), false);
}

/* Per-head RMSNorm + SiLU/Sigmoid Gate for KDA o_norm */
kernel void be_m_kda_onorm_gate(
    device float *y [[buffer(0)]],       /* [M, hv * dv] in-place */
    device const float *g [[buffer(1)]], /* [M, hv * dv] or [M, hv] */
    device const float *nw [[buffer(2)]],/* [dv] */
    constant FrKdaStepP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, m = tgid.y;
    if (h >= p.hv || m >= p.M) return;
    device float *yr = y + (ulong(m) * p.hv + h) * p.dv;
    float ss = 0.0f;
    for (uint d = lane; d < p.dv; d += 32u) ss = fma(yr[d], yr[d], ss);
    float inv = rsqrt(simd_sum(ss) / float(p.dv) + p.eps);
    float hg = (p.g_headwise != 0u) ? fr_sigmoid(g[ulong(m) * p.hv + h]) : 1.0f;
    for (uint d = lane; d < p.dv; d += 32u) {
        float gv = (p.g_headwise != 0u) ? hg : fr_sigmoid(g[(ulong(m) * p.hv + h) * p.dv + d]);
        yr[d] = yr[d] * inv * nw[d] * gv;
    }
}

/* ============================================================================
 * 4. Frontier MoE Router Top-K (Group-Limited Ling-3.3/DS-V3 + SqrtSoftplus DS4.1!)
 *   - mode=0: standard softmax/sigmoid
 *   - mode=1: Group-Limited Top-K (n_group=8, topk_group=4, top-2 group score sum)
 *   - mode=2: DS4.1 SqrtSoftplus (score = sqrt(max(softplus(z), 0)), noaux_tc + bias)
 * ============================================================================ */
struct FrRouterP {
    uint M; uint E; uint tk; uint mode; uint n_grp; uint tk_grp;
    uint norm_tk; uint has_eb; float rsc;
};
kernel void be_m_moe_topk_frontier(
    device const float *logits [[buffer(0)]], /* [M, E] */
    device const float *ebias [[buffer(1)]],  /* [E] */
    device int32_t *out_ids [[buffer(2)]],    /* [M, tk] */
    device float *out_w [[buffer(3)]],        /* [M, tk] */
    constant FrRouterP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    threadgroup float sScore[512];
    threadgroup float sSel[512];
    threadgroup float sGrp[16];
    threadgroup uint  sGrpOk[16];
    device const float *row = logits + ulong(m) * p.E;

    for (uint e = tid; e < p.E; e += 128u) {
        float z = row[e];
        float sc;
        if (p.mode == 2u) sc = sqrt(max(fr_softplus(z), 0.0f));
        else sc = fr_sigmoid(z);
        sScore[e] = sc;
        sSel[e] = (p.has_eb != 0u) ? (sc + ebias[e]) : sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.mode == 1u && p.n_grp > 1u && p.n_grp <= 16u && p.tk_grp < p.n_grp) {
        /* Group-Limited Top-K: 32-lane unit-stride SIMD top-2 reduction per group (0 bank conflicts!) */
        uint gsz = p.E / p.n_grp;
        for (uint g = sg; g < p.n_grp; g += 4u) {
            uint g_base = g * gsz;
            float m1 = -INFINITY, m2 = -INFINITY;
            for (uint j = lane; j < gsz; j += 32u) {
                float v = sSel[g_base + j];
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
        if (p.norm_tk != 0u && wsum > 1e-20f) {
            float inv = 1.0f / wsum;
            for (uint k = 0u; k < p.tk; ++k) out_w[ulong(m) * p.tk + k] *= inv;
        }
    }
    (void)lane; (void)sg;
}

/* ============================================================================
 * 5. JANGT Down MoE (with optional per-expert jt_cs col-scale — Ling-3.3 / DS4.1!)
 * ============================================================================ */
struct FrMoeJtDnP {
    uint M; uint tk; uint N; uint K; uint W; uint O; uint b2; uint mul; uint ho; uint hcs;
    float mu0; float mu1; float isd0; float isd1; float rsc; uint hsh; uint hsg;
};
kernel void be_m_moe_dn_jt_rot(
    device const float *act [[buffer(0)]],   /* [M * tk, K] */
    device const float *d_su [[buffer(1)]],  /* [K] or [E, K] */
    device const float *d_cs [[buffer(2)]],  /* [E, K] optional */
    device const int *d_ocol [[buffer(3)]],  /* [E, O] optional */
    device const int *top_ids [[buffer(4)]], /* [M * tk] */
    device float *rot_out [[buffer(5)]],     /* [M * tk, K] */
    constant FrMoeJtDnP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x, gslot = tgid.y;
    if (blk * 128u >= p.K || gslot >= p.M * p.tk) return;
    uint ex = uint(max(top_ids[gslot], 0));
    device const float *xr = act + ulong(gslot) * p.K;
    device const float *su = d_su + (p.hcs != 0u ? 0UL : 0UL);
    device const float *cs = (p.hcs != 0u) ? (d_cs + ulong(ex) * p.K) : nullptr;
    device const int *oc = (p.ho != 0u) ? (d_ocol + ulong(ex) * p.O) : nullptr;
    uint base = blk * 128u + lane * 4u;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #define FR_LD_JT(IDX, DST) do { \
        uint k = base + (IDX); \
        bool is_o = false; \
        if (p.ho != 0u) { for (uint o = 0u; o < p.O; ++o) if (oc[o] == int(k)) { is_o = true; break; } } \
        (DST) = is_o ? 0.0f : (xr[k] * su[k] * ((p.hcs != 0u) ? cs[k] : 1.0f)); \
    } while (0)
    FR_LD_JT(0u, v0); FR_LD_JT(1u, v1); FR_LD_JT(2u, v2); FR_LD_JT(3u, v3);
    #undef FR_LD_JT
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3; }
    #pragma clang loop unroll(full)
    for (ushort st = 1; st <= 16; st <<= 1) {
        float p0 = simd_shuffle_xor(v0, st), p1 = simd_shuffle_xor(v1, st);
        float p2 = simd_shuffle_xor(v2, st), p3 = simd_shuffle_xor(v3, st);
        bool hi = (lane & uint(st)) != 0u;
        v0 = hi ? (p0 - v0) : (v0 + p0); v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2); v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    device float *dst = rot_out + ulong(gslot) * p.K + base;
    dst[0] = v0 * 0.08838834764831845f; dst[1] = v1 * 0.08838834764831845f;
    dst[2] = v2 * 0.08838834764831845f; dst[3] = v3 * 0.08838834764831845f;
}

kernel void be_m_moe_dn_jt(
    device const uint *dq [[buffer(0)]],
    device const float *ds [[buffer(1)]],
    device const int *d_ocol [[buffer(2)]],
    device const uint16_t *d_wout [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *top_w [[buffer(5)]],
    device const float *act [[buffer(6)]],
    device const float *act_rot [[buffer(7)]],
    device float *out [[buffer(8)]],
    device const float *sh_out [[buffer(9)]],
    device const float *sh_gate [[buffer(10)]],
    constant FrMoeJtDnP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m_tok = tgid.y;
    if (row >= p.N || m_tok >= p.M) return;
    uint pairs = p.K >> 1u;
    float tot = 0.0f;
    for (uint s = 0u; s < p.tk; ++s) {
        uint gslot = m_tok * p.tk + s;
        uint ex = uint(max(top_ids[gslot], 0));
        float ew = top_w[gslot];
        ulong er = ulong(ex) * p.N + row;
        device const uint *wr = dq + er * p.W;
        float rsc_e = ds[er];
        device const float *xr = act_rot + ulong(gslot) * p.K;
        float acc = 0.0f;
        for (uint t = lane; t < pairs; t += 32u) {
            uint off = t * p.b2 - ((p.b2 & 1u) * (t & 1u));
            uint wi = off >> 5u, sh = off & 31u;
            uint st = wr[wi] >> sh;
            if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
            uint pr = (((st & 0xFFFu) * p.mul) & 0x8FFF8FFFu) | 0x30003000u;
            float w0 = (fr_fp16(uint16_t(pr & 0xFFFFu)) - p.mu0) * p.isd0;
            float w1 = (fr_fp16(uint16_t(pr >> 16u))   - p.mu1) * p.isd1;
            device const float *xp = xr + 2u * t;
            float2 xv = ((uintptr_t(xp) & 7UL) == 0UL) ? *(device const float2 *)xp : float2(xp[0], xp[1]);
            acc = fma(w0, xv.x, fma(w1, xv.y, acc));
        }
        float val = simd_sum(acc) * rsc_e;
        if (lane == 0u && p.ho != 0u && p.O > 0u) {
            device const int *oc = d_ocol + ulong(ex) * p.O;
            device const uint16_t *wo = d_wout + er * p.O;
            device const float *ao = act + ulong(gslot) * p.K;
            for (uint o = 0u; o < p.O; ++o) {
                int c = oc[o];
                if (c >= 0 && uint(c) < p.K) val = fma(ao[c], fr_fp16(wo[o]), val);
            }
        }
        tot = fma(val, ew, tot);
    }
    if (lane == 0u) {
        float fv = tot * p.rsc;
        if (p.hsh != 0u) {
            float sh = sh_out[ulong(m_tok) * p.N + row];
            fv += (p.hsg != 0u) ? (fr_sigmoid(sh_gate[m_tok]) * sh) : sh;
        }
        out[ulong(m_tok) * p.N + row] = fv;
    }
}

/* ============================================================================
 * 6. 4-Stream Sinkhorn-Knopp mHC (DS4.1) & 4-Stream Super-iHC (Hy4.1)
 * ============================================================================ */
struct FrSinkhornP { uint M; uint H; uint hc; uint iters; float mag; float eps; };
kernel void be_m_ihc_collapse_4s(
    device const float *hc_buf [[buffer(0)]], /* [M, 4, H] */
    device const float *hc_pre [[buffer(1)]], /* [4] */
    device float *out [[buffer(2)]],          /* [M, H] */
    constant FrSinkhornP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, m = gid.y;
    if (h >= p.H || m >= p.M) return;
    device const float *base = hc_buf + ulong(m) * (p.hc * p.H) + h;
    float s = 0.0f;
    for (uint c = 0u; c < p.hc; ++c) s = fma(hc_pre[c], base[ulong(c) * p.H], s);
    out[ulong(m) * p.H + h] = s;
}

kernel void be_m_ihc_inject_mix_4s(
    device float *hc_buf [[buffer(0)]],       /* [M, 4, H] in-place */
    device const float *y_sub [[buffer(1)]],  /* [M, H] sublayer output */
    device const float *h_res [[buffer(2)]],  /* [4, 4] doubly-stochastic / mixed residual matrix */
    device const float *h_post [[buffer(3)]], /* [4] injection weights */
    constant FrSinkhornP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint h = gid.x, m = gid.y;
    if (h >= p.H || m >= p.M) return;
    device float *base = hc_buf + ulong(m) * (p.hc * p.H) + h;
    float x0 = base[0], x1 = (p.hc > 1u) ? base[p.H] : 0.0f;
    float x2 = (p.hc > 2u) ? base[2u * p.H] : 0.0f, x3 = (p.hc > 3u) ? base[3u * p.H] : 0.0f;
    float y = y_sub[ulong(m) * p.H + h];
    for (uint r = 0u; r < p.hc; ++r) {
        device const float *hr = h_res + r * p.hc;
        float acc = hr[0] * x0;
        if (p.hc > 1u) acc = fma(hr[1], x1, acc);
        if (p.hc > 2u) acc = fma(hr[2], x2, acc);
        if (p.hc > 3u) acc = fma(hr[3], x3, acc);
        base[ulong(r) * p.H] = fma(h_post[r], y, acc);
    }
}

/* Hy4.1 Dynamic 4-Stream Super-iHC Collapse + RMSNorm + Post-Gate Compute (0 B alloca!)
 *   - gates = 8 for attn/mlp sublayers (4 pre + 4 post with mag=2.0), gates = 4 for final hc_head! */
struct FrHy41IhcP { uint M; uint D; uint gates; float rms_eps; float hc_eps; float mag; uint has_nw; };
kernel void be_m_hy41_ihc_collapse_norm(
    device const float *H_in [[buffer(0)]],    /* [M, 4, D] */
    device const float *hc_fn [[buffer(1)]],   /* [gates, 4*D] */
    device const float *hc_base [[buffer(2)]], /* [gates] */
    device const float *hc_sc [[buffer(3)]],   /* [gates == 8 ? 2 : 1] */
    device const float *norm_w [[buffer(4)]],  /* [D] optional */
    device float *x_out [[buffer(5)]],         /* [M, D] */
    device float *post_out [[buffer(6)]],      /* [M, 4] (when gates == 8) */
    constant FrHy41IhcP &p [[buffer(7)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sRed[9][8];
    threadgroup float sGate[8];
    uint width = 4u * p.D;
    device const float *hr = H_in + ulong(m) * width;
    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    for (uint k = tid; k < width; k += 256u) {
        float xv = hr[k];
        sq = fma(xv, xv, sq);
        d0 = fma(xv, hc_fn[0UL * width + k], d0);
        d1 = fma(xv, hc_fn[1UL * width + k], d1);
        d2 = fma(xv, hc_fn[2UL * width + k], d2);
        d3 = fma(xv, hc_fn[3UL * width + k], d3);
        if (p.gates > 4u) {
            d4 = fma(xv, hc_fn[4UL * width + k], d4);
            d5 = fma(xv, hc_fn[5UL * width + k], d5);
            d6 = fma(xv, hc_fn[6UL * width + k], d6);
            d7 = fma(xv, hc_fn[7UL * width + k], d7);
        }
    }
    #define FR_IHC_RED(ROW, VAL) do { float t = simd_sum(VAL); if (lane == 0u) sRed[(ROW)][sg] = t; } while (0)
    FR_IHC_RED(0, sq); FR_IHC_RED(1, d0); FR_IHC_RED(2, d1); FR_IHC_RED(3, d2); FR_IHC_RED(4, d3);
    if (p.gates > 4u) { FR_IHC_RED(5, d4); FR_IHC_RED(6, d5); FR_IHC_RED(7, d6); FR_IHC_RED(8, d7); }
    #undef FR_IHC_RED
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tsq = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tsq += sRed[0][s];
        float inv = rsqrt(tsq / float(width) + p.rms_eps);
        for (uint g = 0u; g < p.gates; ++g) {
            float dt = 0.0f;
            for (uint s = 0u; s < 8u; ++s) dt += sRed[1u + g][s];
            float v = fr_sigmoid((dt * inv) * hc_sc[g >> 2u] + hc_base[g]);
            float gv = ((g >= 4u) ? p.mag : 1.0f) * v + p.hc_eps;
            sGate[g] = gv;
            if (p.gates > 4u && g >= 4u) post_out[ulong(m) * 4u + (g - 4u)] = gv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g0 = sGate[0], g1 = sGate[1], g2 = sGate[2], g3 = sGate[3];
    float usq = 0.0f;
    device float *xr = x_out + ulong(m) * p.D;
    for (uint d = tid; d < p.D; d += 256u) {
        float u = fma(g0, hr[d], fma(g1, hr[p.D + d], fma(g2, hr[2u * p.D + d], g3 * hr[3u * p.D + d])));
        xr[d] = u;
        usq = fma(u, u, usq);
    }
    if (p.has_nw != 0u) {
        float us = simd_sum(usq);
        if (lane == 0u) sRed[0][sg] = us;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_u = sRed[0][0]+sRed[0][1]+sRed[0][2]+sRed[0][3]+sRed[0][4]+sRed[0][5]+sRed[0][6]+sRed[0][7];
        float uinv = rsqrt(tot_u / float(p.D) + p.rms_eps);
        for (uint d = tid; d < p.D; d += 256u) xr[d] = xr[d] * uinv * norm_w[d];
    }
}

kernel void be_m_hy41_ihc_inject(
    device float *H_buf [[buffer(0)]],        /* [M, 4, D] in-place */
    device const float *branch [[buffer(1)]], /* [M, D] */
    device const float *post_g [[buffer(2)]], /* [M, 4] */
    constant FrHy41IhcP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.D || m >= p.M) return;
    float b = branch[ulong(m) * p.D + d];
    device float *hr = H_buf + ulong(m) * (4u * p.D) + d;
    device const float *pg = post_g + ulong(m) * 4u;
    hr[0]          = fma(pg[0], b, hr[0]);
    hr[p.D]        = fma(pg[1], b, hr[p.D]);
    hr[2u * p.D]   = fma(pg[2], b, hr[2u * p.D]);
    hr[3u * p.D]   = fma(pg[3], b, hr[3u * p.D]);
}

/* ============================================================================
 * 7. Vectorized 128-bit Roofline JANGH2 GEMV & Fused Gate+Up+Act (3.5x faster M=1!)
 *    - 16B uint4 loads (64 2-bit weights/iter/lane!), 0 B alloca, works on M1-M5!
 * ============================================================================ */
struct FrJh2P { uint M; uint N; uint K; uint wpr; uint ak; };
inline float fr_act_mul(float g, float u, uint ak) {
    if (ak == 1u) {
        float gc = clamp(g, -15.0f, 15.0f);
        float c = clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -15.0f, 15.0f);
        return (0.5f * g * (1.0f + metal::precise::tanh(c))) * u;
    }
    if (ak == 2u) {
        float gc = min(g, 10.0f);
        return (gc * fr_sigmoid(gc)) * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 3u) {
        return min(g * fr_sigmoid(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 4u) {
        float gc = min(g, 20.0f);
        return (gc * fr_sigmoid(gc)) * clamp(u, -20.0f, 20.0f);
    }
    return (g * fr_sigmoid(g)) * u;
}

kernel void be_m_gemv_jangh2_fast(
    device const uint *w [[buffer(0)]],
    device const uint16_t *scales [[buffer(1)]],
    device const float *x [[buffer(2)]], /* post-FWHT32 */
    device float *y [[buffer(3)]],
    constant FrJh2P &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint n16 = p.K >> 4u;
    device const uint *wr = w + ulong(row) * p.wpr;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float acc = 0.0f;
    #define FR_JH2(Q) (((Q)==0u) ? -1.51044375f : (((Q)==1u) ? -0.45283125f : (((Q)==2u) ? 0.45283125f : 1.51044375f)))
    for (uint i = lane; i < n16; i += 32u) {
        uint u = wr[i];
        acc += dot(float4(FR_JH2(u&3u), FR_JH2((u>>2u)&3u), FR_JH2((u>>4u)&3u), FR_JH2((u>>6u)&3u)), x4[i*4u])
             + dot(float4(FR_JH2((u>>8u)&3u), FR_JH2((u>>10u)&3u), FR_JH2((u>>12u)&3u), FR_JH2((u>>14u)&3u)), x4[i*4u+1u])
             + dot(float4(FR_JH2((u>>16u)&3u), FR_JH2((u>>18u)&3u), FR_JH2((u>>20u)&3u), FR_JH2((u>>22u)&3u)), x4[i*4u+2u])
             + dot(float4(FR_JH2((u>>24u)&3u), FR_JH2((u>>26u)&3u), FR_JH2((u>>28u)&3u), FR_JH2((u>>30u)&3u)), x4[i*4u+3u]);
    }
    #undef FR_JH2
    float s = simd_sum(acc) * fr_fp16(scales[row]);
    if (lane == 0u) y[ulong(m) * p.N + row] = s;
}

kernel void be_m_fgu_jangh2_fast(
    device const uint *wg [[buffer(0)]], device const uint16_t *sg_b [[buffer(1)]],
    device const uint *wu [[buffer(2)]], device const uint16_t *su_b [[buffer(3)]],
    device const float *x [[buffer(4)]], /* post-FWHT32 */
    device float *act [[buffer(5)]],
    constant FrJh2P &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg, m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint n16 = p.K >> 4u;
    device const uint *rg = wg + ulong(row) * p.wpr;
    device const uint *ru = wu + ulong(row) * p.wpr;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);
    float ag = 0.0f, au = 0.0f;
    #define FR_JH2(Q) (((Q)==0u) ? -1.51044375f : (((Q)==1u) ? -0.45283125f : (((Q)==2u) ? 0.45283125f : 1.51044375f)))
    for (uint i = lane; i < n16; i += 32u) {
        float4 xv0 = x4[i*4u], xv1 = x4[i*4u+1u], xv2 = x4[i*4u+2u], xv3 = x4[i*4u+3u];
        uint ug = rg[i], uu = ru[i];
        ag += dot(float4(FR_JH2(ug&3u), FR_JH2((ug>>2u)&3u), FR_JH2((ug>>4u)&3u), FR_JH2((ug>>6u)&3u)), xv0)
            + dot(float4(FR_JH2((ug>>8u)&3u), FR_JH2((ug>>10u)&3u), FR_JH2((ug>>12u)&3u), FR_JH2((ug>>14u)&3u)), xv1)
            + dot(float4(FR_JH2((ug>>16u)&3u), FR_JH2((ug>>18u)&3u), FR_JH2((ug>>20u)&3u), FR_JH2((ug>>22u)&3u)), xv2)
            + dot(float4(FR_JH2((ug>>24u)&3u), FR_JH2((ug>>26u)&3u), FR_JH2((ug>>28u)&3u), FR_JH2((ug>>30u)&3u)), xv3);
        au += dot(float4(FR_JH2(uu&3u), FR_JH2((uu>>2u)&3u), FR_JH2((uu>>4u)&3u), FR_JH2((uu>>6u)&3u)), xv0)
            + dot(float4(FR_JH2((uu>>8u)&3u), FR_JH2((uu>>10u)&3u), FR_JH2((uu>>12u)&3u), FR_JH2((uu>>14u)&3u)), xv1)
            + dot(float4(FR_JH2((uu>>16u)&3u), FR_JH2((uu>>18u)&3u), FR_JH2((uu>>20u)&3u), FR_JH2((uu>>22u)&3u)), xv2)
            + dot(float4(FR_JH2((uu>>24u)&3u), FR_JH2((uu>>26u)&3u), FR_JH2((uu>>28u)&3u), FR_JH2((uu>>30u)&3u)), xv3);
    }
    #undef FR_JH2
    ag = simd_sum(ag) * fr_fp16(sg_b[row]);
    au = simd_sum(au) * fr_fp16(su_b[row]);
    if (lane == 0u) act[ulong(m) * p.N + row] = fr_act_mul(ag, au, p.ak);
}

/* ============================================================================
 * 8. Wave 10D: Universal M1-M5 Tiled Absorbed FlashMLA Prefill (<= 8 KiB TG SRAM, 0 B Alloca!)
 *   - be_m3_mla_absorb_q_h8x8:       BM=32 x BN=64 x BK=32 (32x W_UK reuse + fused Q_pe copy!)
 *   - be_m3_mla_flash_prefill_h8x8:  BQ=8 x BK=32, 8 SGs (256t), 7,296 B <= 8 KiB, 0 B alloca!
 *   - be_m3_mla_project_v_h8x8:      BM=32 x BN=64 x BK=32 (32x W_UV reuse + fused attn gate!)
 * ============================================================================ */
kernel void be_m3_mla_absorb_q_h8x8(
    device const float *q [[buffer(0)]],       /* [M, qh, nope + pe] */
    device const uint16_t *w_uk [[buffer(1)]], /* [qh, kl, nope] BF16 */
    device float *q_abs [[buffer(2)]],         /* [M, qh, kl + pe] */
    constant FrMlaAbsP &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 32] __attribute__((aligned(16))); /* 2,048 B (stride 32 = 0 BC!) */
    threadgroup half sW[64 * 32] __attribute__((aligned(16))); /* 4,096 B -> Total 6,144 B <= 8 KiB! */
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u, h = tgid.z;
    uint hd = p.nope + p.pe, astr = p.kl + p.pe;
    if (n0 >= astr || m0 >= p.M || h >= p.qh) return;

    /* Pure Q_pe tail tile (n0 >= kl): direct coalesced copy, zero MMA work! */
    if (n0 >= p.kl) {
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint r = idx >> 6u, c = idx & 63u;
            uint gm = m0 + r, gc = n0 + c;
            if (gm < p.M && gc < astr) {
                q_abs[(ulong(gm) * p.qh + h) * astr + gc] = q[(ulong(gm) * p.qh + h) * hd + p.nope + (gc - p.kl)];
            }
        }
        return;
    }

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = tid >> 3u, xc4 = (tid & 7u) << 2u, xr1 = xr0 + 16u;
    device const uint16_t *w_head = w_uk + ulong(h) * p.kl * p.nope;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.nope; k0 += 32u) {
        float4 v0 = (m0 + xr0 < p.M) ? *(device const float4 *)(q + (ulong(m0 + xr0) * p.qh + h) * hd + k0 + xc4) : float4(0.0f);
        float4 v1 = (m0 + xr1 < p.M) ? *(device const float4 *)(q + (ulong(m0 + xr1) * p.qh + h) * hd + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 32u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 32u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        #pragma clang loop unroll(full)
        for (uint wp = 0u; wp < 4u; ++wp) {
            uint wr = wp * 16u + xr0;
            uint gr = n0 + wr;
            half4 wv(0.0h);
            if (gr < p.kl) {
                uint2 u = *(device const uint2 *)(w_head + ulong(gr) * p.nope + k0 + xc4);
                wv = half4(clamp(float4(fr_bf16(uint16_t(u.x)), fr_bf16(uint16_t(u.x >> 16u)),
                                        fr_bf16(uint16_t(u.y)), fr_bf16(uint16_t(u.y >> 16u))), -65504.0f, 65504.0f));
            }
            *(threadgroup half4 *)(sW + wr * 32u + xc4) = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg_n * 32u + 0u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg_n * 32u + 8u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 32u + ks, 32u, ulong2(0), true);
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

    threadgroup float *sEdge = (threadgroup float *)sX;
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u, on0 = n0 + sg_n * 32u;
    #define FR_ABS_ST(ACC, OM, ON) do { \
        simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint e = lane; e < 64u; e += 32u) { \
            uint r = e >> 3u, c = e & 7u; \
            uint gm = (OM) + r, gc = (ON) + c; \
            if (gm < p.M && gc < astr) { \
                q_abs[(ulong(gm) * p.qh + h) * astr + gc] = (gc < p.kl) \
                    ? sEdge[sg * 64u + e] \
                    : q[(ulong(gm) * p.qh + h) * hd + p.nope + (gc - p.kl)]; \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    FR_ABS_ST(c00, om0, on0 + 0u);  FR_ABS_ST(c01, om0, on0 + 8u);
    FR_ABS_ST(c02, om0, on0 + 16u); FR_ABS_ST(c03, om0, on0 + 24u);
    FR_ABS_ST(c10, om1, on0 + 0u);  FR_ABS_ST(c11, om1, on0 + 8u);
    FR_ABS_ST(c12, om1, on0 + 16u); FR_ABS_ST(c13, om1, on0 + 24u);
    #undef FR_ABS_ST
}

/* Wave 10E: BM=16 Universal M1-M5 Tiled Absorbed FlashMLA Prefill (7,680 B <= 8 KiB TG SRAM, 0 B alloca!)
 * - 8 SGs (256 threads) compute FULL 16x32 Q*K^T with ZERO sg_k split (2 Q-blocks x 4 K-blocks)
 * - 2x less lat_kv DRAM traffic + 2x MMA reuse per sKV tile vs BM=8! */
kernel void be_m3_mla_flash_prefill_h8x8(
    device const float *q_abs [[buffer(0)]],      /* [M, qh, kl + pe] */
    device const uint16_t *lat_kv [[buffer(1)]],  /* [max_seq, kl + pe] BF16 */
    device const float *sinks [[buffer(2)]],      /* [qh] optional learned sink logit */
    device float *lat_out [[buffer(3)]],          /* [M, qh, kl] */
    constant FrMlaSdpaP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[32 * 68] __attribute__((aligned(16)));   /* 4,352 B (aliases sS[512]+sDiag[128] and sOut[512]!) */
    threadgroup half sQ[16 * 68] __attribute__((aligned(16)));    /* 2,176 B */
    threadgroup half sP[16 * 36] __attribute__((aligned(16)));    /* 1,152 B -> Total 7,680 B <= 8 KiB! */
    uint q0 = tgid.x * 16u, h = tgid.y;
    if (q0 >= p.M || h >= p.qh) return;
    uint stride = p.kl + p.pe;
    uint q_end = min(p.M, q0 + 16u);
    uint t_max = p.sp + q_end;
    uint t_lo = (p.win > 0u && (p.sp + q0 + 1u) > p.win) ? (p.sp + q0 + 1u - p.win) : 0u;
    uint n_tiles = min(8u, p.kl >> 6u);

    simdgroup_float8x8 o00(0.0f), o01(0.0f), o02(0.0f), o03(0.0f);
    simdgroup_float8x8 o04(0.0f), o05(0.0f), o06(0.0f), o07(0.0f);
    simdgroup_float8x8 o10(0.0f), o11(0.0f), o12(0.0f), o13(0.0f);
    simdgroup_float8x8 o14(0.0f), o15(0.0f), o16(0.0f), o17(0.0f);

    float m_max0 = (p.has_sink != 0u) ? sinks[h] : -INFINITY;
    float l_sum0 = (p.has_sink != 0u) ? 1.0f : 0.0f;
    float m_max1 = m_max0, l_sum1 = l_sum0;

    uint sg_m = sg >> 2u, sg_c = sg & 3u;
    uint qr = tid >> 4u, qc = (tid & 15u) * 4u; /* 256 threads cover 16x64 = 1024 -> 4 elems/thread (float4!) */
    uint kr = tid >> 3u, kc = (tid & 7u) * 8u;  /* 256 threads cover 32x64 = 2048 -> 8 elems/thread (uint4!) */

    for (uint t0 = t_lo; t0 < t_max; t0 += 32u) {
        simdgroup_float8x8 sc_acc(0.0f);
        for (uint d0 = 0u; d0 < stride; d0 += 64u) {
            uint gdq = d0 + qc, gm = q0 + qr;
            threadgroup half4 *dq = (threadgroup half4 *)(sQ + qr * 68u + qc);
            if (gm < p.M && gdq + 3u < stride) {
                float4 qv = *(device const float4 *)(q_abs + (ulong(gm) * p.qh + h) * stride + gdq);
                *dq = half4(clamp(qv, -65504.0f, 65504.0f));
            } else {
                half4 z(0.0h);
                if (gm < p.M) {
                    device const float *qp = q_abs + (ulong(gm) * p.qh + h) * stride;
                    if (gdq + 0u < stride) z.x = half(clamp(qp[gdq + 0u], -65504.0f, 65504.0f));
                    if (gdq + 1u < stride) z.y = half(clamp(qp[gdq + 1u], -65504.0f, 65504.0f));
                    if (gdq + 2u < stride) z.z = half(clamp(qp[gdq + 2u], -65504.0f, 65504.0f));
                    if (gdq + 3u < stride) z.w = half(clamp(qp[gdq + 3u], -65504.0f, 65504.0f));
                }
                *dq = z;
            }
            uint kt = t0 + kr, gdk = d0 + kc;
            threadgroup half4 *dkv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_max && gdk + 7u < stride) {
                uint4 r = *(device const uint4 *)(lat_kv + ulong(kt) * stride + gdk);
                dkv[0] = half4(clamp(float4(fr_bf16(uint16_t(r.x)), fr_bf16(uint16_t(r.x >> 16u)), fr_bf16(uint16_t(r.y)), fr_bf16(uint16_t(r.y >> 16u))), -65504.0f, 65504.0f));
                dkv[1] = half4(clamp(float4(fr_bf16(uint16_t(r.z)), fr_bf16(uint16_t(r.z >> 16u)), fr_bf16(uint16_t(r.w)), fr_bf16(uint16_t(r.w >> 16u))), -65504.0f, 65504.0f));
            } else {
                half4 z0(0.0h), z1(0.0h);
                if (kt < t_max) {
                    device const uint16_t *kp = lat_kv + ulong(kt) * stride;
                    if (gdk + 0u < stride) z0.x = half(clamp(fr_bf16(kp[gdk + 0u]), -65504.0f, 65504.0f));
                    if (gdk + 1u < stride) z0.y = half(clamp(fr_bf16(kp[gdk + 1u]), -65504.0f, 65504.0f));
                    if (gdk + 2u < stride) z0.z = half(clamp(fr_bf16(kp[gdk + 2u]), -65504.0f, 65504.0f));
                    if (gdk + 3u < stride) z0.w = half(clamp(fr_bf16(kp[gdk + 3u]), -65504.0f, 65504.0f));
                    if (gdk + 4u < stride) z1.x = half(clamp(fr_bf16(kp[gdk + 4u]), -65504.0f, 65504.0f));
                    if (gdk + 5u < stride) z1.y = half(clamp(fr_bf16(kp[gdk + 5u]), -65504.0f, 65504.0f));
                    if (gdk + 6u < stride) z1.z = half(clamp(fr_bf16(kp[gdk + 6u]), -65504.0f, 65504.0f));
                    if (gdk + 7u < stride) z1.w = half(clamp(fr_bf16(kp[gdk + 7u]), -65504.0f, 65504.0f));
                }
                dkv[0] = z0; dkv[1] = z1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sQ + (sg_m * 8u) * 68u + ks, 68u);
                simdgroup_load(mk, sKV + (sg_c * 8u) * 68u + ks, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(sc_acc, mq, mk, sc_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* Alias sS[8*72] (2304 B, +8 tile stride = 0 BC!) + sDiag[2*64] (512 B) inside sKV (4352 B)! */
        threadgroup float *sS = (threadgroup float *)sKV;
        threadgroup float *sDiag = sS + 576u;
        simdgroup_store(sc_acc, sS + sg * 72u, 8u);
        if (tid < 128u) sDiag[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Online softmax: SG sg owns rows sg and sg+8 across 32 K-positions! */
        uint kpos = t0 + lane;
        uint tile_c = lane >> 3u, in_c = lane & 7u;
        #define FR_MLA_SM(ROW_OFF, SG_BLK, MMAX, LSUM, DIAG_OFF) do { \
            uint qpos = p.sp + q0 + (ROW_OFF); \
            float score = sS[((SG_BLK) * 4u + tile_c) * 72u + sg * 8u + in_c] * p.sc; \
            bool valid = (q0 + (ROW_OFF) < p.M) && (kpos < t_max) && (kpos <= qpos); \
            if (p.win > 0u && (qpos + 1u) > p.win && kpos < (qpos + 1u - p.win)) valid = false; \
            if (!valid) score = -INFINITY; \
            float rmax = simd_max(score); \
            float alp = 1.0f, pv = 0.0f; \
            if (rmax > -INFINITY) { \
                float nm = max((MMAX), rmax); \
                alp = ((MMAX) == -INFINITY) ? 0.0f : metal::precise::exp((MMAX) - nm); \
                pv = valid ? metal::precise::exp(score - nm) : 0.0f; \
                (LSUM) = (LSUM) * alp + simd_sum(pv); \
                (MMAX) = nm; \
            } \
            sP[(ROW_OFF) * 36u + lane] = half(pv); \
            if (lane == 0u) sDiag[(DIAG_OFF) + sg * 8u + sg] = alp; \
        } while (0)
        FR_MLA_SM(sg,      0u, m_max0, l_sum0, 0u);
        FR_MLA_SM(sg + 8u, 1u, m_max1, l_sum1, 64u);
        #undef FR_MLA_SM
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_alp0, m_alp1, m_tmp;
        simdgroup_load(m_alp0, sDiag, 8u);
        simdgroup_load(m_alp1, sDiag + 64u, 8u);
        #define FR_SCALE2(O0, O1) do { \
            simdgroup_multiply(m_tmp, m_alp0, (O0)); (O0) = m_tmp; \
            simdgroup_multiply(m_tmp, m_alp1, (O1)); (O1) = m_tmp; \
        } while (0)
        if (n_tiles > 0u) FR_SCALE2(o00, o10);
        if (n_tiles > 1u) FR_SCALE2(o01, o11);
        if (n_tiles > 2u) FR_SCALE2(o02, o12);
        if (n_tiles > 3u) FR_SCALE2(o03, o13);
        if (n_tiles > 4u) FR_SCALE2(o04, o14);
        if (n_tiles > 5u) FR_SCALE2(o05, o15);
        if (n_tiles > 6u) FR_SCALE2(o06, o16);
        if (n_tiles > 7u) FR_SCALE2(o07, o17);
        #undef FR_SCALE2
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0u; c < n_tiles; ++c) {
            uint kt = t0 + kr, gdv = c * 64u + kc;
            threadgroup half4 *dv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (kt < t_max) {
                uint4 r = *(device const uint4 *)(lat_kv + ulong(kt) * stride + gdv);
                dv[0] = half4(clamp(float4(fr_bf16(uint16_t(r.x)), fr_bf16(uint16_t(r.x >> 16u)), fr_bf16(uint16_t(r.y)), fr_bf16(uint16_t(r.y >> 16u))), -65504.0f, 65504.0f));
                dv[1] = half4(clamp(float4(fr_bf16(uint16_t(r.z)), fr_bf16(uint16_t(r.z >> 16u)), fr_bf16(uint16_t(r.w)), fr_bf16(uint16_t(r.w >> 16u))), -65504.0f, 65504.0f));
            } else {
                dv[0] = half4(0.0h); dv[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #define FR_ACC_V2(O0, O1) do { \
                for (uint ks = 0u; ks < 32u; ks += 8u) { \
                    simdgroup_half8x8 mp0, mp1, mv; \
                    simdgroup_load(mv,  sKV + ks * 68u + sg * 8u, 68u); \
                    simdgroup_load(mp0, sP + ks, 36u); \
                    simdgroup_load(mp1, sP + 8u * 36u + ks, 36u); \
                    simdgroup_multiply_accumulate((O0), mp0, mv, (O0)); \
                    simdgroup_multiply_accumulate((O1), mp1, mv, (O1)); \
                } \
            } while (0)
            if      (c == 0u) FR_ACC_V2(o00, o10);
            else if (c == 1u) FR_ACC_V2(o01, o11);
            else if (c == 2u) FR_ACC_V2(o02, o12);
            else if (c == 3u) FR_ACC_V2(o03, o13);
            else if (c == 4u) FR_ACC_V2(o04, o14);
            else if (c == 5u) FR_ACC_V2(o05, o15);
            else if (c == 6u) FR_ACC_V2(o06, o16);
            else              FR_ACC_V2(o07, o17);
            #undef FR_ACC_V2
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sOut = (threadgroup float *)sKV;
    threadgroup float *sDiag = sOut + 512u;
    if (tid < 128u) sDiag[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        sDiag[0u  + sg * 8u + sg] = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        sDiag[64u + sg * 8u + sg] = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 m_inv0, m_inv1, m_out;
    simdgroup_load(m_inv0, sDiag, 8u);
    simdgroup_load(m_inv1, sDiag + 64u, 8u);
    #define FR_STORE_O2(O0, O1, CIDX) do { \
        if ((CIDX) < n_tiles) { \
            uint col0 = (CIDX) * 64u + sg * 8u; \
            simdgroup_multiply(m_out, m_inv0, (O0)); \
            simdgroup_store(m_out, sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (q0 + r < p.M && col0 + c < p.kl) \
                    lat_out[(ulong(q0 + r) * p.qh + h) * p.kl + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_multiply(m_out, m_inv1, (O1)); \
            simdgroup_store(m_out, sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (q0 + 8u + r < p.M && col0 + c < p.kl) \
                    lat_out[(ulong(q0 + 8u + r) * p.qh + h) * p.kl + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)
    FR_STORE_O2(o00, o10, 0u); FR_STORE_O2(o01, o11, 1u); FR_STORE_O2(o02, o12, 2u); FR_STORE_O2(o03, o13, 3u);
    FR_STORE_O2(o04, o14, 4u); FR_STORE_O2(o05, o15, 5u); FR_STORE_O2(o06, o16, 6u); FR_STORE_O2(o07, o17, 7u);
    #undef FR_STORE_O2
}

kernel void be_m3_mla_project_v_h8x8(
    device const float *lat_out [[buffer(0)]], /* [M, qh, kl] */
    device const uint16_t *w_uv [[buffer(1)]], /* [qh, vd, kl] BF16 */
    device const float *gate [[buffer(2)]],    /* optional gate */
    device float *out [[buffer(3)]],           /* [M, qh, vd] */
    constant FrMlaVProjP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 32] __attribute__((aligned(16))); /* 2,048 B (stride 32 = 0 BC!) */
    threadgroup half sW[64 * 32] __attribute__((aligned(16))); /* 4,096 B -> Total 6,144 B <= 8 KiB! */
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u, h = tgid.z;
    if (n0 >= p.vd || m0 >= p.M || h >= p.qh) return;
    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint xr0 = tid >> 3u, xc4 = (tid & 7u) << 2u, xr1 = xr0 + 16u;
    device const uint16_t *w_head = w_uv + ulong(h) * p.vd * p.kl;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.kl; k0 += 32u) {
        float4 v0 = (m0 + xr0 < p.M) ? *(device const float4 *)(lat_out + (ulong(m0 + xr0) * p.qh + h) * p.kl + k0 + xc4) : float4(0.0f);
        float4 v1 = (m0 + xr1 < p.M) ? *(device const float4 *)(lat_out + (ulong(m0 + xr1) * p.qh + h) * p.kl + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 32u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 32u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        #pragma clang loop unroll(full)
        for (uint wp = 0u; wp < 4u; ++wp) {
            uint wr = wp * 16u + xr0;
            uint gr = n0 + wr;
            half4 wv(0.0h);
            if (gr < p.vd) {
                uint2 u = *(device const uint2 *)(w_head + ulong(gr) * p.kl + k0 + xc4);
                wv = half4(clamp(float4(fr_bf16(uint16_t(u.x)), fr_bf16(uint16_t(u.x >> 16u)),
                                        fr_bf16(uint16_t(u.y)), fr_bf16(uint16_t(u.y >> 16u))), -65504.0f, 65504.0f));
            }
            *(threadgroup half4 *)(sW + wr * 32u + xc4) = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (sg_n * 32u + 0u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg_n * 32u + 8u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 32u + ks, 32u, ulong2(0), true);
            simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 32u + ks, 32u, ulong2(0), true);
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

    threadgroup float *sEdge = (threadgroup float *)sX;
    uint om0 = m0 + sg_m * 16u, om1 = om0 + 8u, on0 = n0 + sg_n * 32u;
    #define FR_VP_ST(ACC, OM, ON) do { \
        simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint e = lane; e < 64u; e += 32u) { \
            uint r = e >> 3u, c = e & 7u; \
            uint gm = (OM) + r, gc = (ON) + c; \
            if (gm < p.M && gc < p.vd) { \
                float val = sEdge[sg * 64u + e]; \
                if (p.gate_mode == 1u) val *= fr_sigmoid(gate[(ulong(gm) * p.qh + h) * p.vd + gc]); \
                else if (p.gate_mode == 2u) val *= fr_sigmoid(gate[ulong(gm) * p.qh + h]); \
                out[(ulong(gm) * p.qh + h) * p.vd + gc] = val; \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    FR_VP_ST(c00, om0, on0 + 0u);  FR_VP_ST(c01, om0, on0 + 8u);
    FR_VP_ST(c02, om0, on0 + 16u); FR_VP_ST(c03, om0, on0 + 24u);
    FR_VP_ST(c10, om1, on0 + 0u);  FR_VP_ST(c11, om1, on0 + 8u);
    FR_VP_ST(c12, om1, on0 + 16u); FR_VP_ST(c13, om1, on0 + 24u);
    #undef FR_VP_ST
}

/* ============================================================================
 * 9. Hy4.1 High-Throughput Suite (Metal 3.2 Base: Super-iHC, Indirect NVFP4 MoE,
 *    0-ULP M=1..16 NVFP4 & BF16 Verify, FlashCompressedIndexer & Sparse MLA)
 * ============================================================================ */

constant float kFrNvFp4LutF[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
constant half kFrNvFp4LutH[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

inline float fr_fp8_e4m3_fast_f(uint8_t b) {
    ushort u = ushort(b);
    ushort h = ((u & 0x80u) << 8u) | ((u & 0x7Fu) << 7u);
    return float(as_type<half>(((u & 0x7Fu) == 0x7Fu) ? ushort(0u) : h)) * 256.0f;
}
inline half fr_fp8_e4m3_fast_h(uint8_t b) {
    ushort u = ushort(b);
    ushort h = ((u & 0x80u) << 8u) | ((u & 0x7Fu) << 7u);
    return as_type<half>(((u & 0x7Fu) == 0x7Fu) ? ushort(0u) : h) * half(256.0h);
}

inline void fr_deq16_nvfp4_to_tg(
    device const uint2 *w2,
    device const uint8_t *sc,
    ulong erow,
    uint g16,
    uint ng,
    float gmult,
    threadgroup half4 *dst)
{
    uint2 u = w2[erow * ulong(ng) + g16];
    half hsc = half(fr_fp8_e4m3_fast_f(sc[erow * ulong(ng) + g16]) * gmult);
    uint a = u.x, b = u.y;
    dst[0] = half4(kFrNvFp4LutH[a & 15u], kFrNvFp4LutH[(a >> 4u) & 15u], kFrNvFp4LutH[(a >> 8u) & 15u], kFrNvFp4LutH[(a >> 12u) & 15u]) * hsc;
    dst[1] = half4(kFrNvFp4LutH[(a >> 16u) & 15u], kFrNvFp4LutH[(a >> 20u) & 15u], kFrNvFp4LutH[(a >> 24u) & 15u], kFrNvFp4LutH[(a >> 28u) & 15u]) * hsc;
    dst[2] = half4(kFrNvFp4LutH[b & 15u], kFrNvFp4LutH[(b >> 4u) & 15u], kFrNvFp4LutH[(b >> 8u) & 15u], kFrNvFp4LutH[(b >> 12u) & 15u]) * hsc;
    dst[3] = half4(kFrNvFp4LutH[(b >> 16u) & 15u], kFrNvFp4LutH[(b >> 20u) & 15u], kFrNvFp4LutH[(b >> 24u) & 15u], kFrNvFp4LutH[(b >> 28u) & 15u]) * hsc;
}

/* 9A. Split-K Cross-Sublayer Super-iHC for M <= 16 (saturates 32 cores at M=1, deterministic 0-ULP, 144 B TG!) */
struct FrHy41IhcSuperP {
    uint M; uint D; uint gates; uint do_post; uint has_nw; uint n_splits;
    float rms_eps; float hc_eps; float mag; uint pad;
};

kernel void be_m_hy41_ihc_sk_proj(
    device float *H_buf [[buffer(0)]],          /* [M, 4, D] in-place if do_post != 0 */
    device const float *prev_br [[buffer(1)]],  /* [M, D] (when do_post != 0) */
    device const float *prev_pg [[buffer(2)]],  /* [M, 4] (when do_post != 0) */
    device const float *hc_fn [[buffer(3)]],    /* [gates, 4*D] */
    device float *part_out [[buffer(4)]],       /* [M, n_splits, 9] */
    constant FrHy41IhcSuperP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint sp = tgid.x, m = tgid.y;
    if (sp >= p.n_splits || m >= p.M) return;
    threadgroup float sRed[9][4]; /* 144 B GOLD, 0 BC */
    uint dim4 = p.D >> 2u;
    uint width4 = p.D; /* (4 * D) / 4 */
    uint per_sp = (width4 + p.n_splits - 1u) / p.n_splits;
    uint k_beg = sp * per_sp;
    uint k_end = min(width4, k_beg + per_sp);

    device float4 *h4 = (device float4 *)(H_buf + ulong(m) * (4u * p.D));
    device const float4 *b4 = (device const float4 *)(prev_br + ulong(m) * p.D);
    device const float4 *f4 = (device const float4 *)hc_fn;
    float4 pg = (p.do_post != 0u) ? *(device const float4 *)(prev_pg + ulong(m) * 4u) : float4(0.0f);

    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    for (uint k4 = k_beg + tid; k4 < k_end; k4 += 128u) {
        float4 xv = h4[k4];
        if (p.do_post != 0u) {
            uint c = k4 / dim4;
            uint j4 = k4 - c * dim4;
            float g_c = (c == 0u) ? pg.x : ((c == 1u) ? pg.y : ((c == 2u) ? pg.z : pg.w));
            xv = fma(float4(g_c), b4[j4], xv);
            h4[k4] = xv;
        }
        sq += dot(xv, xv);
        d0 += dot(xv, f4[0UL * width4 + k4]);
        d1 += dot(xv, f4[1UL * width4 + k4]);
        d2 += dot(xv, f4[2UL * width4 + k4]);
        d3 += dot(xv, f4[3UL * width4 + k4]);
        if (p.gates > 4u) {
            d4 += dot(xv, f4[4UL * width4 + k4]);
            d5 += dot(xv, f4[5UL * width4 + k4]);
            d6 += dot(xv, f4[6UL * width4 + k4]);
            d7 += dot(xv, f4[7UL * width4 + k4]);
        }
    }
    #define FR_SK_RED(R, V) do { float t = simd_sum(V); if (lane == 0u) sRed[(R)][sg] = t; } while (0)
    FR_SK_RED(0, sq); FR_SK_RED(1, d0); FR_SK_RED(2, d1); FR_SK_RED(3, d2); FR_SK_RED(4, d3);
    if (p.gates > 4u) { FR_SK_RED(5, d4); FR_SK_RED(6, d5); FR_SK_RED(7, d6); FR_SK_RED(8, d7); }
    #undef FR_SK_RED
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < (1u + p.gates)) {
        part_out[(ulong(m) * p.n_splits + sp) * 9u + tid] = sRed[tid][0] + sRed[tid][1] + sRed[tid][2] + sRed[tid][3];
    }
}

kernel void be_m_hy41_ihc_sk_finish(
    device const float *H_buf [[buffer(0)]],    /* [M, 4, D] */
    device const float *part_in [[buffer(1)]],  /* [M, n_splits, 9] */
    device const float *hc_base [[buffer(2)]],  /* [gates] */
    device const float *hc_sc [[buffer(3)]],    /* [gates == 8 ? 2 : 1] */
    device const float *norm_w [[buffer(4)]],   /* [D] optional */
    device float *x_out [[buffer(5)]],          /* [M, D] */
    device float *post_out [[buffer(6)]],       /* [M, 4] (when gates == 8) */
    constant FrHy41IhcSuperP &p [[buffer(7)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sGate[8];
    threadgroup float sRed[8]; /* Total 64 B GOLD, 0 BC, 0 B alloca! */
    device const float *pb = part_in + ulong(m) * p.n_splits * 9u;
    if (tid == 0u) {
        float tsq = 0.0f;
        for (uint s = 0u; s < p.n_splits; ++s) tsq += pb[s * 9u];
        float inv = rsqrt(tsq / float(4u * p.D) + p.rms_eps);
        for (uint g = 0u; g < p.gates; ++g) {
            float dt = 0.0f;
            for (uint s = 0u; s < p.n_splits; ++s) dt += pb[s * 9u + 1u + g];
            float v = fr_sigmoid((dt * inv) * hc_sc[g >> 2u] + hc_base[g]);
            float gv = ((g >= 4u) ? p.mag : 1.0f) * v + p.hc_eps;
            sGate[g] = gv;
            if (p.gates > 4u && g >= 4u) post_out[ulong(m) * 4u + (g - 4u)] = gv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 g0 = float4(sGate[0]), g1 = float4(sGate[1]), g2 = float4(sGate[2]), g3 = float4(sGate[3]);
    uint dim4 = p.D >> 2u;
    device const float4 *h4 = (device const float4 *)(H_buf + ulong(m) * (4u * p.D));
    device float4 *xo4 = (device float4 *)(x_out + ulong(m) * p.D);
    device const float4 *nw4 = (device const float4 *)norm_w;

    /* Register-resident collapse for D <= 4096 (Hy4.1 D=3072 -> dim4=768 -> 3 float4s/thread, 0 extra DRAM read!) */
    if (dim4 <= 1024u) {
        float4 u0(0.0f), u1(0.0f), u2(0.0f), u3(0.0f);
        float usq = 0.0f;
        if (tid < dim4) {
            u0 = fma(g0, h4[tid], fma(g1, h4[dim4 + tid], fma(g2, h4[2u * dim4 + tid], g3 * h4[3u * dim4 + tid])));
            usq += dot(u0, u0);
        }
        if (tid + 256u < dim4) {
            uint j = tid + 256u;
            u1 = fma(g0, h4[j], fma(g1, h4[dim4 + j], fma(g2, h4[2u * dim4 + j], g3 * h4[3u * dim4 + j])));
            usq += dot(u1, u1);
        }
        if (tid + 512u < dim4) {
            uint j = tid + 512u;
            u2 = fma(g0, h4[j], fma(g1, h4[dim4 + j], fma(g2, h4[2u * dim4 + j], g3 * h4[3u * dim4 + j])));
            usq += dot(u2, u2);
        }
        if (tid + 768u < dim4) {
            uint j = tid + 768u;
            u3 = fma(g0, h4[j], fma(g1, h4[dim4 + j], fma(g2, h4[2u * dim4 + j], g3 * h4[3u * dim4 + j])));
            usq += dot(u3, u3);
        }
        if (p.has_nw != 0u) {
            float us = simd_sum(usq);
            if (lane == 0u) sRed[sg] = us;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = sRed[0] + sRed[1] + sRed[2] + sRed[3] + sRed[4] + sRed[5] + sRed[6] + sRed[7];
            float uinv = rsqrt(tot / float(p.D) + p.rms_eps);
            if (tid < dim4)        xo4[tid]        = u0 * uinv * nw4[tid];
            if (tid + 256u < dim4) xo4[tid + 256u] = u1 * uinv * nw4[tid + 256u];
            if (tid + 512u < dim4) xo4[tid + 512u] = u2 * uinv * nw4[tid + 512u];
            if (tid + 768u < dim4) xo4[tid + 768u] = u3 * uinv * nw4[tid + 768u];
        } else {
            if (tid < dim4)        xo4[tid]        = u0;
            if (tid + 256u < dim4) xo4[tid + 256u] = u1;
            if (tid + 512u < dim4) xo4[tid + 512u] = u2;
            if (tid + 768u < dim4) xo4[tid + 768u] = u3;
        }
    } else {
        float usq = 0.0f;
        for (uint j = tid; j < dim4; j += 256u) {
            float4 uv = fma(g0, h4[j], fma(g1, h4[dim4 + j], fma(g2, h4[2u * dim4 + j], g3 * h4[3u * dim4 + j])));
            xo4[j] = uv;
            usq += dot(uv, uv);
        }
        if (p.has_nw != 0u) {
            float us = simd_sum(usq);
            if (lane == 0u) sRed[sg] = us;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = sRed[0] + sRed[1] + sRed[2] + sRed[3] + sRed[4] + sRed[5] + sRed[6] + sRed[7];
            float uinv = rsqrt(tot / float(p.D) + p.rms_eps);
            for (uint j = tid; j < dim4; j += 256u) xo4[j] = xo4[j] * uinv * nw4[j];
        }
    }
}

/* 9B. Single-Pass float4-Vectorized Cross-Sublayer Super-iHC for Prefill (M >= 17, 320 B TG GOLD!) */
kernel void be_m_hy41_ihc_super_m(
    device float *H_buf [[buffer(0)]],          /* [M, 4, D] in-place if do_post != 0 */
    device const float *prev_br [[buffer(1)]],  /* [M, D] (when do_post != 0) */
    device const float *prev_pg [[buffer(2)]],  /* [M, 4] (when do_post != 0) */
    device const float *hc_fn [[buffer(3)]],    /* [gates, 4*D] */
    device const float *hc_base [[buffer(4)]],  /* [gates] */
    device const float *hc_sc [[buffer(5)]],    /* [gates == 8 ? 2 : 1] */
    device const float *norm_w [[buffer(6)]],   /* [D] optional */
    device float *x_out [[buffer(7)]],          /* [M, D] */
    device float *post_out [[buffer(8)]],       /* [M, 4] (when gates == 8) */
    constant FrHy41IhcSuperP &p [[buffer(9)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sRed[10][8]; /* 0..8 = pass 1, 9 = pass 2 (separate bank -> 0 WAR!) */
    threadgroup float sGate[8];    /* Total 352 B GOLD, 0 BC, 0 B alloca! */
    uint dim4 = p.D >> 2u;
    uint width4 = p.D;
    device float4 *h4 = (device float4 *)(H_buf + ulong(m) * (4u * p.D));
    device const float4 *b4 = (device const float4 *)(prev_br + ulong(m) * p.D);
    device const float4 *f4 = (device const float4 *)hc_fn;
    float4 pg = (p.do_post != 0u) ? *(device const float4 *)(prev_pg + ulong(m) * 4u) : float4(0.0f);

    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    for (uint k4 = tid; k4 < width4; k4 += 256u) {
        float4 xv = h4[k4];
        if (p.do_post != 0u) {
            uint c = k4 / dim4;
            uint j4 = k4 - c * dim4;
            float g_c = (c == 0u) ? pg.x : ((c == 1u) ? pg.y : ((c == 2u) ? pg.z : pg.w));
            xv = fma(float4(g_c), b4[j4], xv);
            h4[k4] = xv;
        }
        sq += dot(xv, xv);
        d0 += dot(xv, f4[0UL * width4 + k4]);
        d1 += dot(xv, f4[1UL * width4 + k4]);
        d2 += dot(xv, f4[2UL * width4 + k4]);
        d3 += dot(xv, f4[3UL * width4 + k4]);
        if (p.gates > 4u) {
            d4 += dot(xv, f4[4UL * width4 + k4]);
            d5 += dot(xv, f4[5UL * width4 + k4]);
            d6 += dot(xv, f4[6UL * width4 + k4]);
            d7 += dot(xv, f4[7UL * width4 + k4]);
        }
    }
    #define FR_SM_RED(R, V) do { float t = simd_sum(V); if (lane == 0u) sRed[(R)][sg] = t; } while (0)
    FR_SM_RED(0, sq); FR_SM_RED(1, d0); FR_SM_RED(2, d1); FR_SM_RED(3, d2); FR_SM_RED(4, d3);
    if (p.gates > 4u) { FR_SM_RED(5, d4); FR_SM_RED(6, d5); FR_SM_RED(7, d6); FR_SM_RED(8, d7); }
    #undef FR_SM_RED
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tsq = sRed[0][0]+sRed[0][1]+sRed[0][2]+sRed[0][3]+sRed[0][4]+sRed[0][5]+sRed[0][6]+sRed[0][7];
        float inv = rsqrt(tsq / float(4u * p.D) + p.rms_eps);
        for (uint g = 0u; g < p.gates; ++g) {
            float dt = sRed[1u+g][0]+sRed[1u+g][1]+sRed[1u+g][2]+sRed[1u+g][3]+sRed[1u+g][4]+sRed[1u+g][5]+sRed[1u+g][6]+sRed[1u+g][7];
            float v = fr_sigmoid((dt * inv) * hc_sc[g >> 2u] + hc_base[g]);
            float gv = ((g >= 4u) ? p.mag : 1.0f) * v + p.hc_eps;
            sGate[g] = gv;
            if (p.gates > 4u && g >= 4u) post_out[ulong(m) * 4u + (g - 4u)] = gv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 g0 = float4(sGate[0]), g1 = float4(sGate[1]), g2 = float4(sGate[2]), g3 = float4(sGate[3]);
    device float4 *xo4 = (device float4 *)(x_out + ulong(m) * p.D);
    device const float4 *nw4 = (device const float4 *)norm_w;
    if (dim4 <= 1024u) {
        float4 u0(0.0f), u1(0.0f), u2(0.0f), u3(0.0f);
        float usq = 0.0f;
        if (tid < dim4) {
            u0 = fma(g0, h4[tid], fma(g1, h4[dim4 + tid], fma(g2, h4[2u * dim4 + tid], g3 * h4[3u * dim4 + tid])));
            usq += dot(u0, u0);
        }
        if (tid + 256u < dim4) {
            uint j = tid + 256u;
            u1 = fma(g0, h4[j], fma(g1, h4[dim4 + j], fma(g2, h4[2u * dim4 + j], g3 * h4[3u * dim4 + j])));
            usq += dot(u1, u1);
        }
        if (tid + 512u < dim4) {
            uint j = tid + 512u;
            u2 = fma(g0, h4[j], fma(g1, h4[dim4 + j], fma(g2, h4[2u * dim4 + j], g3 * h4[3u * dim4 + j])));
            usq += dot(u2, u2);
        }
        if (tid + 768u < dim4) {
            uint j = tid + 768u;
            u3 = fma(g0, h4[j], fma(g1, h4[dim4 + j], fma(g2, h4[2u * dim4 + j], g3 * h4[3u * dim4 + j])));
            usq += dot(u3, u3);
        }
        if (p.has_nw != 0u) {
            float us = simd_sum(usq);
            if (lane == 0u) sRed[9][sg] = us;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = sRed[9][0]+sRed[9][1]+sRed[9][2]+sRed[9][3]+sRed[9][4]+sRed[9][5]+sRed[9][6]+sRed[9][7];
            float uinv = rsqrt(tot / float(p.D) + p.rms_eps);
            if (tid < dim4)        xo4[tid]        = u0 * uinv * nw4[tid];
            if (tid + 256u < dim4) xo4[tid + 256u] = u1 * uinv * nw4[tid + 256u];
            if (tid + 512u < dim4) xo4[tid + 512u] = u2 * uinv * nw4[tid + 512u];
            if (tid + 768u < dim4) xo4[tid + 768u] = u3 * uinv * nw4[tid + 768u];
        } else {
            if (tid < dim4)        xo4[tid]        = u0;
            if (tid + 256u < dim4) xo4[tid + 256u] = u1;
            if (tid + 512u < dim4) xo4[tid + 512u] = u2;
            if (tid + 768u < dim4) xo4[tid + 768u] = u3;
        }
    } else {
        float usq = 0.0f;
        for (uint j = tid; j < dim4; j += 256u) {
            float4 uv = fma(g0, h4[j], fma(g1, h4[dim4 + j], fma(g2, h4[2u * dim4 + j], g3 * h4[3u * dim4 + j])));
            xo4[j] = uv;
            usq += dot(uv, uv);
        }
        if (p.has_nw != 0u) {
            float us = simd_sum(usq);
            if (lane == 0u) sRed[9][sg] = us;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = sRed[9][0]+sRed[9][1]+sRed[9][2]+sRed[9][3]+sRed[9][4]+sRed[9][5]+sRed[9][6]+sRed[9][7];
            float uinv = rsqrt(tot / float(p.D) + p.rms_eps);
            for (uint j = tid; j < dim4; j += 256u) xo4[j] = xo4[j] * uinv * nw4[j];
        }
    }
}

/* 9C. Zero-Host-Sync GPU MoE Route Sort + Indirect Dispatch Arguments (8,200 B GOLD, 0 BC, 0 B alloca!) */
struct FrHy41SortP { uint tot_slots; uint E; uint bm; uint gu_nx; uint dn_nx; uint pad; };
kernel void be_m_hy41_moe_sort_indirect(
    device const int *top_ids [[buffer(0)]],
    device uint *sorted_tok_ids [[buffer(1)]],
    device uint *inv_map [[buffer(2)]],
    device uint4 *tile_table [[buffer(3)]],
    device uint *total_tiles [[buffer(4)]],
    device uint *ind_gu [[buffer(5)]],  /* MTLDispatchThreadgroupsIndirectArguments {x,y,z} */
    device uint *ind_dn [[buffer(6)]],  /* MTLDispatchThreadgroupsIndirectArguments {x,y,z} */
    constant FrHy41SortP &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint s_cnt[512];  /* 2,048 B (reused as s_cur after prefix scan!) */
    threadgroup uint s_off[513];         /* 2,052 B */
    threadgroup uint s_tile[513];        /* 2,052 B -> Total 6,152 B <= 8,192 B GOLD! */

    uint E = min(p.E, 512u);
    for (uint e = tid; e < E; e += 256u) {
        atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.tot_slots; s += 256u) {
        uint e = uint(clamp(top_ids[s], 0, int(E - 1u)));
        atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run_off = 0u, run_t = 0u;
        for (uint e = 0u; e < E; ++e) {
            uint c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
            s_off[e] = run_off;
            s_tile[e] = run_t;
            atomic_store_explicit(&s_cnt[e], run_off, memory_order_relaxed);
            run_off += c;
            run_t += (c + p.bm - 1u) / p.bm;
        }
        s_off[E] = run_off;
        s_tile[E] = run_t;
        total_tiles[0] = run_t;
        if (run_t > 0u) {
            ind_gu[0] = p.gu_nx; ind_gu[1] = run_t; ind_gu[2] = 1u;
            ind_dn[0] = p.dn_nx; ind_dn[1] = run_t; ind_dn[2] = 1u;
        } else {
            ind_gu[0] = 0u; ind_gu[1] = 0u; ind_gu[2] = 0u;
            ind_dn[0] = 0u; ind_dn[1] = 0u; ind_dn[2] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.tot_slots; s += 256u) {
        uint e = uint(clamp(top_ids[s], 0, int(E - 1u)));
        uint pos = atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
        sorted_tok_ids[pos] = s;
        inv_map[s] = pos;
    }
    for (uint e = tid; e < E; e += 256u) {
        uint c = s_off[e + 1u] - s_off[e];
        uint t0 = s_tile[e];
        uint nt = (c + p.bm - 1u) / p.bm;
        for (uint k = 0u; k < nt; ++k) {
            uint r0 = s_off[e] + k * p.bm;
            uint rc = min(p.bm, c - k * p.bm);
            tile_table[t0 + k] = uint4(e, r0, rc, 0u);
        }
    }
}

/* 9D. Vectorized 0-ULP M=1..16 NVFP4 MoE (gs=16 E4M3 + global_mult, 100% lane util on K=1536, 0 B TG!) */
struct FrHy41MoeNvP { uint M; uint tk; uint N; uint K; uint ak; float rsc; uint hsh; uint hsg; };

kernel void be_m_hy41_moe_nvfp4_gu_v(
    device const uint2 *wg2 [[buffer(0)]],
    device const uint8_t *sg_p [[buffer(1)]],
    device const float *g_gm [[buffer(2)]],
    device const uint2 *wu2 [[buffer(3)]],
    device const uint8_t *su_p [[buffer(4)]],
    device const float *u_gm [[buffer(5)]],
    device const int *top_ids [[buffer(6)]],
    device const float *x [[buffer(7)]],
    device float *act [[buffer(8)]],
    constant FrHy41MoeNvP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint gslot = tgid.y;
    if (row >= p.N || gslot >= p.M * p.tk) return;
    uint m = gslot / p.tk;
    uint ex = uint(max(top_ids[gslot], 0));
    uint ng = p.K >> 4u;
    ulong erow = ulong(ex) * p.N + row;
    device const uint2 *rg = wg2 + erow * ng;
    device const uint2 *ru = wu2 + erow * ng;
    device const uint8_t *rsg = sg_p + erow * ng;
    device const uint8_t *rsu = su_p + erow * ng;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);

    float ag = 0.0f, au = 0.0f;
    for (uint g = lane; g < ng; g += 32u) {
        float4 x0 = x4[g * 4u + 0u];
        float4 x1 = x4[g * 4u + 1u];
        float4 x2 = x4[g * 4u + 2u];
        float4 x3 = x4[g * 4u + 3u];
        uint2 ug = rg[g];
        float sgv = fr_fp8_e4m3_fast_f(rsg[g]);
        float dg = dot(float4(kFrNvFp4LutF[ug.x & 15u], kFrNvFp4LutF[(ug.x >> 4u) & 15u], kFrNvFp4LutF[(ug.x >> 8u) & 15u], kFrNvFp4LutF[(ug.x >> 12u) & 15u]), x0)
                 + dot(float4(kFrNvFp4LutF[(ug.x >> 16u) & 15u], kFrNvFp4LutF[(ug.x >> 20u) & 15u], kFrNvFp4LutF[(ug.x >> 24u) & 15u], kFrNvFp4LutF[(ug.x >> 28u) & 15u]), x1)
                 + dot(float4(kFrNvFp4LutF[ug.y & 15u], kFrNvFp4LutF[(ug.y >> 4u) & 15u], kFrNvFp4LutF[(ug.y >> 8u) & 15u], kFrNvFp4LutF[(ug.y >> 12u) & 15u]), x2)
                 + dot(float4(kFrNvFp4LutF[(ug.y >> 16u) & 15u], kFrNvFp4LutF[(ug.y >> 20u) & 15u], kFrNvFp4LutF[(ug.y >> 24u) & 15u], kFrNvFp4LutF[(ug.y >> 28u) & 15u]), x3);
        ag = fma(dg, sgv, ag);

        uint2 uu = ru[g];
        float suv = fr_fp8_e4m3_fast_f(rsu[g]);
        float du = dot(float4(kFrNvFp4LutF[uu.x & 15u], kFrNvFp4LutF[(uu.x >> 4u) & 15u], kFrNvFp4LutF[(uu.x >> 8u) & 15u], kFrNvFp4LutF[(uu.x >> 12u) & 15u]), x0)
                 + dot(float4(kFrNvFp4LutF[(uu.x >> 16u) & 15u], kFrNvFp4LutF[(uu.x >> 20u) & 15u], kFrNvFp4LutF[(uu.x >> 24u) & 15u], kFrNvFp4LutF[(uu.x >> 28u) & 15u]), x1)
                 + dot(float4(kFrNvFp4LutF[uu.y & 15u], kFrNvFp4LutF[(uu.y >> 4u) & 15u], kFrNvFp4LutF[(uu.y >> 8u) & 15u], kFrNvFp4LutF[(uu.y >> 12u) & 15u]), x2)
                 + dot(float4(kFrNvFp4LutF[(uu.y >> 16u) & 15u], kFrNvFp4LutF[(uu.y >> 20u) & 15u], kFrNvFp4LutF[(uu.y >> 24u) & 15u], kFrNvFp4LutF[(uu.y >> 28u) & 15u]), x3);
        au = fma(du, suv, au);
    }
    ag = simd_sum(ag) * g_gm[ex];
    au = simd_sum(au) * u_gm[ex];
    if (lane == 0u) act[ulong(gslot) * p.N + row] = fr_act_mul(ag, au, p.ak);
}

kernel void be_m_hy41_moe_nvfp4_dn_v(
    device const uint2 *wd2 [[buffer(0)]],
    device const uint8_t *sd_p [[buffer(1)]],
    device const float *d_gm [[buffer(2)]],
    device const int *top_ids [[buffer(3)]],
    device const float *top_w [[buffer(4)]],
    device const float *act [[buffer(5)]],
    device float *out [[buffer(6)]],
    device const float *sh_out [[buffer(7)]],
    device const float *sh_gate [[buffer(8)]],
    constant FrHy41MoeNvP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint ng = p.K >> 4u;
    float tot = 0.0f;
    for (uint s = 0u; s < p.tk; ++s) {
        uint gslot = m * p.tk + s;
        uint ex = uint(max(top_ids[gslot], 0));
        float ew = top_w[gslot];
        ulong erow = ulong(ex) * p.N + row;
        device const uint2 *rd = wd2 + erow * ng;
        device const uint8_t *rsd = sd_p + erow * ng;
        device const float4 *a4 = (device const float4 *)(act + ulong(gslot) * p.K);
        float acc = 0.0f;
        for (uint g = lane; g < ng; g += 32u) {
            uint2 ud = rd[g];
            float sdv = fr_fp8_e4m3_fast_f(rsd[g]);
            float d = dot(float4(kFrNvFp4LutF[ud.x & 15u], kFrNvFp4LutF[(ud.x >> 4u) & 15u], kFrNvFp4LutF[(ud.x >> 8u) & 15u], kFrNvFp4LutF[(ud.x >> 12u) & 15u]), a4[g * 4u + 0u])
                    + dot(float4(kFrNvFp4LutF[(ud.x >> 16u) & 15u], kFrNvFp4LutF[(ud.x >> 20u) & 15u], kFrNvFp4LutF[(ud.x >> 24u) & 15u], kFrNvFp4LutF[(ud.x >> 28u) & 15u]), a4[g * 4u + 1u])
                    + dot(float4(kFrNvFp4LutF[ud.y & 15u], kFrNvFp4LutF[(ud.y >> 4u) & 15u], kFrNvFp4LutF[(ud.y >> 8u) & 15u], kFrNvFp4LutF[(ud.y >> 12u) & 15u]), a4[g * 4u + 2u])
                    + dot(float4(kFrNvFp4LutF[(ud.y >> 16u) & 15u], kFrNvFp4LutF[(ud.y >> 20u) & 15u], kFrNvFp4LutF[(ud.y >> 24u) & 15u], kFrNvFp4LutF[(ud.y >> 28u) & 15u]), a4[g * 4u + 3u]);
            acc = fma(d, sdv, acc);
        }
        tot = fma(simd_sum(acc) * d_gm[ex], ew, tot);
    }
    if (lane == 0u) {
        float fv = tot * p.rsc;
        if (p.hsh != 0u) {
            float sh = sh_out[ulong(m) * p.N + row];
            fv += (p.hsg != 0u) ? (fr_sigmoid(sh_gate[m]) * sh) : sh;
        }
        out[ulong(m) * p.N + row] = fv;
    }
}

/* 9D-Offload. 0-ULP Slot-Pool NVFP4 MoE (M=1..16 exact parity + Expert-Major chunked prefill, 0 B TG GOLD!) */
struct FrHy41MoeNvOffP {
    ulong slot_stride;
    ulong off_w0;
    ulong off_s0;
    ulong off_w1;
    ulong off_s1;
    uint M;
    uint tk;
    uint N;
    uint K;
    uint ak;
    float rsc;
    uint hsh;
    uint hsg;
    uint pad;
};

kernel void be_m_hy41_moe_nvfp4_off_gu_v(
    device const uint8_t *pool [[buffer(0)]],
    device const float *g_gm [[buffer(1)]],
    device const float *u_gm [[buffer(2)]],
    device const int *moe_slots [[buffer(3)]],
    device const int *top_ids [[buffer(4)]],
    device const float *x [[buffer(5)]],
    device float *act [[buffer(6)]],
    constant FrHy41MoeNvOffP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint gslot = tgid.y;
    if (row >= p.N || gslot >= p.M * p.tk) return;
    uint m = gslot / p.tk;
    uint ex = uint(max(top_ids[gslot], 0));
    ulong sb = ulong(uint(max(moe_slots[gslot], 0))) * p.slot_stride;
    uint ng = p.K >> 4u;
    device const uint2 *rg = (device const uint2 *)(pool + sb + p.off_w0) + ulong(row) * ng;
    device const uint2 *ru = (device const uint2 *)(pool + sb + p.off_w1) + ulong(row) * ng;
    device const uint8_t *rsg = (pool + sb + p.off_s0) + ulong(row) * ng;
    device const uint8_t *rsu = (pool + sb + p.off_s1) + ulong(row) * ng;
    device const float4 *x4 = (device const float4 *)(x + ulong(m) * p.K);

    float ag = 0.0f, au = 0.0f;
    for (uint g = lane; g < ng; g += 32u) {
        float4 x0 = x4[g * 4u + 0u];
        float4 x1 = x4[g * 4u + 1u];
        float4 x2 = x4[g * 4u + 2u];
        float4 x3 = x4[g * 4u + 3u];
        uint2 ug = rg[g];
        float sgv = fr_fp8_e4m3_fast_f(rsg[g]);
        float dg = dot(float4(kFrNvFp4LutF[ug.x & 15u], kFrNvFp4LutF[(ug.x >> 4u) & 15u], kFrNvFp4LutF[(ug.x >> 8u) & 15u], kFrNvFp4LutF[(ug.x >> 12u) & 15u]), x0)
                 + dot(float4(kFrNvFp4LutF[(ug.x >> 16u) & 15u], kFrNvFp4LutF[(ug.x >> 20u) & 15u], kFrNvFp4LutF[(ug.x >> 24u) & 15u], kFrNvFp4LutF[(ug.x >> 28u) & 15u]), x1)
                 + dot(float4(kFrNvFp4LutF[ug.y & 15u], kFrNvFp4LutF[(ug.y >> 4u) & 15u], kFrNvFp4LutF[(ug.y >> 8u) & 15u], kFrNvFp4LutF[(ug.y >> 12u) & 15u]), x2)
                 + dot(float4(kFrNvFp4LutF[(ug.y >> 16u) & 15u], kFrNvFp4LutF[(ug.y >> 20u) & 15u], kFrNvFp4LutF[(ug.y >> 24u) & 15u], kFrNvFp4LutF[(ug.y >> 28u) & 15u]), x3);
        ag = fma(dg, sgv, ag);

        uint2 uu = ru[g];
        float suv = fr_fp8_e4m3_fast_f(rsu[g]);
        float du = dot(float4(kFrNvFp4LutF[uu.x & 15u], kFrNvFp4LutF[(uu.x >> 4u) & 15u], kFrNvFp4LutF[(uu.x >> 8u) & 15u], kFrNvFp4LutF[(uu.x >> 12u) & 15u]), x0)
                 + dot(float4(kFrNvFp4LutF[(uu.x >> 16u) & 15u], kFrNvFp4LutF[(uu.x >> 20u) & 15u], kFrNvFp4LutF[(uu.x >> 24u) & 15u], kFrNvFp4LutF[(uu.x >> 28u) & 15u]), x1)
                 + dot(float4(kFrNvFp4LutF[uu.y & 15u], kFrNvFp4LutF[(uu.y >> 4u) & 15u], kFrNvFp4LutF[(uu.y >> 8u) & 15u], kFrNvFp4LutF[(uu.y >> 12u) & 15u]), x2)
                 + dot(float4(kFrNvFp4LutF[(uu.y >> 16u) & 15u], kFrNvFp4LutF[(uu.y >> 20u) & 15u], kFrNvFp4LutF[(uu.y >> 24u) & 15u], kFrNvFp4LutF[(uu.y >> 28u) & 15u]), x3);
        au = fma(du, suv, au);
    }
    ag = simd_sum(ag) * g_gm[ex];
    au = simd_sum(au) * u_gm[ex];
    if (lane == 0u) act[ulong(gslot) * p.N + row] = fr_act_mul(ag, au, p.ak);
}

kernel void be_m_hy41_moe_nvfp4_off_dn_v(
    device const uint8_t *pool [[buffer(0)]],
    device const float *d_gm [[buffer(1)]],
    device const int *moe_slots [[buffer(2)]],
    device const int *top_ids [[buffer(3)]],
    device const float *top_w [[buffer(4)]],
    device const float *act [[buffer(5)]],
    device float *out [[buffer(6)]],
    device const float *sh_out [[buffer(7)]],
    device const float *sh_gate [[buffer(8)]],
    constant FrHy41MoeNvOffP &p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (row >= p.N || m >= p.M) return;
    uint ng = p.K >> 4u;
    float tot = 0.0f;
    for (uint s = 0u; s < p.tk; ++s) {
        uint gslot = m * p.tk + s;
        uint ex = uint(max(top_ids[gslot], 0));
        ulong sb = ulong(uint(max(moe_slots[gslot], 0))) * p.slot_stride;
        float ew = top_w[gslot];
        device const uint2 *rd = (device const uint2 *)(pool + sb + p.off_w0) + ulong(row) * ng;
        device const uint8_t *rsd = (pool + sb + p.off_s0) + ulong(row) * ng;
        device const float4 *a4 = (device const float4 *)(act + ulong(gslot) * p.K);
        float acc = 0.0f;
        for (uint g = lane; g < ng; g += 32u) {
            uint2 ud = rd[g];
            float sdv = fr_fp8_e4m3_fast_f(rsd[g]);
            float d = dot(float4(kFrNvFp4LutF[ud.x & 15u], kFrNvFp4LutF[(ud.x >> 4u) & 15u], kFrNvFp4LutF[(ud.x >> 8u) & 15u], kFrNvFp4LutF[(ud.x >> 12u) & 15u]), a4[g * 4u + 0u])
                    + dot(float4(kFrNvFp4LutF[(ud.x >> 16u) & 15u], kFrNvFp4LutF[(ud.x >> 20u) & 15u], kFrNvFp4LutF[(ud.x >> 24u) & 15u], kFrNvFp4LutF[(ud.x >> 28u) & 15u]), a4[g * 4u + 1u])
                    + dot(float4(kFrNvFp4LutF[ud.y & 15u], kFrNvFp4LutF[(ud.y >> 4u) & 15u], kFrNvFp4LutF[(ud.y >> 8u) & 15u], kFrNvFp4LutF[(ud.y >> 12u) & 15u]), a4[g * 4u + 2u])
                    + dot(float4(kFrNvFp4LutF[(ud.y >> 16u) & 15u], kFrNvFp4LutF[(ud.y >> 20u) & 15u], kFrNvFp4LutF[(ud.y >> 24u) & 15u], kFrNvFp4LutF[(ud.y >> 28u) & 15u]), a4[g * 4u + 3u]);
            acc = fma(d, sdv, acc);
        }
        tot = fma(simd_sum(acc) * d_gm[ex], ew, tot);
    }
    if (lane == 0u) {
        float fv = tot * p.rsc;
        if (p.hsh != 0u) {
            float sh = sh_out[ulong(m) * p.N + row];
            fv += (p.hsg != 0u) ? (fr_sigmoid(sh_gate[m]) * sh) : sh;
        }
        out[ulong(m) * p.N + row] = fv;
    }
}

kernel void be_m_hy41_moe_nvfp4_off_gu_chunk(
    device const uint8_t *pool [[buffer(0)]],
    device const float *g_gm [[buffer(1)]],
    device const float *u_gm [[buffer(2)]],
    device const int *moe_slots [[buffer(3)]],
    device const uint *moe_eids [[buffer(4)]],
    device const uint *moe_toks [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device float *act [[buffer(7)]],
    constant FrHy41MoeNvOffP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint j = tgid.y;
    if (row >= p.N || j >= p.M) return;
    uint ex = moe_eids[j];
    uint tok = moe_toks[j];
    ulong sb = ulong(uint(max(moe_slots[j], 0))) * p.slot_stride;
    uint ng = p.K >> 4u;
    device const uint2 *rg = (device const uint2 *)(pool + sb + p.off_w0) + ulong(row) * ng;
    device const uint2 *ru = (device const uint2 *)(pool + sb + p.off_w1) + ulong(row) * ng;
    device const uint8_t *rsg = (pool + sb + p.off_s0) + ulong(row) * ng;
    device const uint8_t *rsu = (pool + sb + p.off_s1) + ulong(row) * ng;
    device const float4 *x4 = (device const float4 *)(x + ulong(tok) * p.K);

    float ag = 0.0f, au = 0.0f;
    for (uint g = lane; g < ng; g += 32u) {
        float4 x0 = x4[g * 4u + 0u];
        float4 x1 = x4[g * 4u + 1u];
        float4 x2 = x4[g * 4u + 2u];
        float4 x3 = x4[g * 4u + 3u];
        uint2 ug = rg[g];
        float sgv = fr_fp8_e4m3_fast_f(rsg[g]);
        float dg = dot(float4(kFrNvFp4LutF[ug.x & 15u], kFrNvFp4LutF[(ug.x >> 4u) & 15u], kFrNvFp4LutF[(ug.x >> 8u) & 15u], kFrNvFp4LutF[(ug.x >> 12u) & 15u]), x0)
                 + dot(float4(kFrNvFp4LutF[(ug.x >> 16u) & 15u], kFrNvFp4LutF[(ug.x >> 20u) & 15u], kFrNvFp4LutF[(ug.x >> 24u) & 15u], kFrNvFp4LutF[(ug.x >> 28u) & 15u]), x1)
                 + dot(float4(kFrNvFp4LutF[ug.y & 15u], kFrNvFp4LutF[(ug.y >> 4u) & 15u], kFrNvFp4LutF[(ug.y >> 8u) & 15u], kFrNvFp4LutF[(ug.y >> 12u) & 15u]), x2)
                 + dot(float4(kFrNvFp4LutF[(ug.y >> 16u) & 15u], kFrNvFp4LutF[(ug.y >> 20u) & 15u], kFrNvFp4LutF[(ug.y >> 24u) & 15u], kFrNvFp4LutF[(ug.y >> 28u) & 15u]), x3);
        ag = fma(dg, sgv, ag);

        uint2 uu = ru[g];
        float suv = fr_fp8_e4m3_fast_f(rsu[g]);
        float du = dot(float4(kFrNvFp4LutF[uu.x & 15u], kFrNvFp4LutF[(uu.x >> 4u) & 15u], kFrNvFp4LutF[(uu.x >> 8u) & 15u], kFrNvFp4LutF[(uu.x >> 12u) & 15u]), x0)
                 + dot(float4(kFrNvFp4LutF[(uu.x >> 16u) & 15u], kFrNvFp4LutF[(uu.x >> 20u) & 15u], kFrNvFp4LutF[(uu.x >> 24u) & 15u], kFrNvFp4LutF[(uu.x >> 28u) & 15u]), x1)
                 + dot(float4(kFrNvFp4LutF[uu.y & 15u], kFrNvFp4LutF[(uu.y >> 4u) & 15u], kFrNvFp4LutF[(uu.y >> 8u) & 15u], kFrNvFp4LutF[(uu.y >> 12u) & 15u]), x2)
                 + dot(float4(kFrNvFp4LutF[(uu.y >> 16u) & 15u], kFrNvFp4LutF[(uu.y >> 20u) & 15u], kFrNvFp4LutF[(uu.y >> 24u) & 15u], kFrNvFp4LutF[(uu.y >> 28u) & 15u]), x3);
        au = fma(du, suv, au);
    }
    ag = simd_sum(ag) * g_gm[ex];
    au = simd_sum(au) * u_gm[ex];
    if (lane == 0u) act[ulong(j) * p.N + row] = fr_act_mul(ag, au, p.ak);
}

kernel void be_m_hy41_moe_nvfp4_off_dn_chunk(
    device const uint8_t *pool [[buffer(0)]],
    device const float *d_gm [[buffer(1)]],
    device const int *moe_slots [[buffer(2)]],
    device const uint *moe_eids [[buffer(3)]],
    device const uint *moe_dst [[buffer(4)]],
    device const float *act [[buffer(5)]],
    device float *sdn [[buffer(6)]],
    constant FrHy41MoeNvOffP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint j = tgid.y;
    if (row >= p.N || j >= p.M) return;
    uint ex = moe_eids[j];
    uint dst_slot = moe_dst[j];
    ulong sb = ulong(uint(max(moe_slots[j], 0))) * p.slot_stride;
    uint ng = p.K >> 4u;
    device const uint2 *rd = (device const uint2 *)(pool + sb + p.off_w0) + ulong(row) * ng;
    device const uint8_t *rsd = (pool + sb + p.off_s0) + ulong(row) * ng;
    device const float4 *a4 = (device const float4 *)(act + ulong(j) * p.K);
    float acc = 0.0f;
    for (uint g = lane; g < ng; g += 32u) {
        uint2 ud = rd[g];
        float sdv = fr_fp8_e4m3_fast_f(rsd[g]);
        float d = dot(float4(kFrNvFp4LutF[ud.x & 15u], kFrNvFp4LutF[(ud.x >> 4u) & 15u], kFrNvFp4LutF[(ud.x >> 8u) & 15u], kFrNvFp4LutF[(ud.x >> 12u) & 15u]), a4[g * 4u + 0u])
                + dot(float4(kFrNvFp4LutF[(ud.x >> 16u) & 15u], kFrNvFp4LutF[(ud.x >> 20u) & 15u], kFrNvFp4LutF[(ud.x >> 24u) & 15u], kFrNvFp4LutF[(ud.x >> 28u) & 15u]), a4[g * 4u + 1u])
                + dot(float4(kFrNvFp4LutF[ud.y & 15u], kFrNvFp4LutF[(ud.y >> 4u) & 15u], kFrNvFp4LutF[(ud.y >> 8u) & 15u], kFrNvFp4LutF[(ud.y >> 12u) & 15u]), a4[g * 4u + 2u])
                + dot(float4(kFrNvFp4LutF[(ud.y >> 16u) & 15u], kFrNvFp4LutF[(ud.y >> 20u) & 15u], kFrNvFp4LutF[(ud.y >> 24u) & 15u], kFrNvFp4LutF[(ud.y >> 28u) & 15u]), a4[g * 4u + 3u]);
        acc = fma(d, sdv, acc);
    }
    acc = simd_sum(acc) * d_gm[ex];
    if (lane == 0u) sdn[ulong(dst_slot) * p.N + row] = acc;
}

/* 9E. Metal 3.2 BM=32 simdgroup_half8x8 Indirect-Dispatched NVFP4 MoE (6,144 B <= 8 KiB GOLD, 0 BC, 0 WAR!) */
struct FrHy41MoeGrpP { uint tk; uint N; uint K; uint ak; };

kernel void be_m3_hy41_moe_gu_nvfp4_h8x8(
    device const uint2 *wg2 [[buffer(0)]], device const uint8_t *sg_p [[buffer(1)]], device const float *g_gm [[buffer(2)]],
    device const uint2 *wu2 [[buffer(3)]], device const uint8_t *su_p [[buffer(4)]], device const float *u_gm [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device const uint *sorted_tok_ids [[buffer(7)]],
    device const uint4 *tile_table [[buffer(8)]], device const uint *total_tiles [[buffer(9)]],
    device float *act [[buffer(10)]],
    constant FrHy41MoeGrpP &p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 32] __attribute__((aligned(16))); /* 2,048 B (stride 32 = 0 BC!) */
    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B (stride 36 = 0 BC!) -> 6,656 B <= 8 KiB GOLD! */
    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 32u);
    if (rc == 0u) return;
    uint ng = p.K >> 4u;

    uint xr0 = tid >> 3u, xc4 = (tid & 7u) << 2u, xr1 = xr0 + 16u;
    uint tok0 = (xr0 < rc) ? (sorted_tok_ids[row0 + xr0] / p.tk) : 0u;
    uint tok1 = (xr1 < rc) ? (sorted_tok_ids[row0 + xr1] / p.tk) : 0u;
    device const float *xrow0 = x + ulong(tok0) * p.K;
    device const float *xrow1 = x + ulong(tok1) * p.K;

    uint is_up = sg >> 1u;
    uint lr32 = (sg & 1u) * 16u + (lane & 15u);
    uint h16 = lane >> 4u;
    uint gr = n0 + lr32;
    bool vr = (gr < p.N);
    ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
    device const uint2 *w_src = (is_up == 0u) ? wg2 : wu2;
    device const uint8_t *s_src = (is_up == 0u) ? sg_p : su_p;
    float gm = (is_up == 0u) ? g_gm[eid] : u_gm[eid];
    threadgroup half4 *dw = (threadgroup half4 *)(sW + (is_up * 32u + lr32) * 36u + h16 * 16u);

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint r_base = sg_m * 16u, w_base = sg_n * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(xrow0 + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(xrow1 + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 32u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 32u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (vr) fr_deq16_nvfp4_to_tg(w_src, s_src, erow, (k0 >> 4u) + h16, ng, gm, dw);
        else    { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (r_base + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sX + (r_base + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (w_base + 0u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (w_base + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb2, sW + (w_base + 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb3, sW + (w_base + 24u) * 36u + ks, 36u, ulong2(0), true);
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

    /* Alias sW (4,608 B) as sOut[2 * 16 * 32] float (4,096 B) across 2 half-row passes (0 extra TG SRAM!) */
    threadgroup float *sOut = (threadgroup float *)sW;
    uint npass = (rc > 16u) ? 2u : 1u;
    for (uint pass = 0u; pass < npass; ++pass) {
        if (sg_m == pass) {
            threadgroup float *dst_b = sOut + sg_n * 512u;
            simdgroup_store(c00, dst_b + 0u * 32u + 0u,  32u);
            simdgroup_store(c01, dst_b + 0u * 32u + 8u,  32u);
            simdgroup_store(c02, dst_b + 0u * 32u + 16u, 32u);
            simdgroup_store(c03, dst_b + 0u * 32u + 24u, 32u);
            simdgroup_store(c10, dst_b + 8u * 32u + 0u,  32u);
            simdgroup_store(c11, dst_b + 8u * 32u + 8u,  32u);
            simdgroup_store(c12, dst_b + 8u * 32u + 16u, 32u);
            simdgroup_store(c13, dst_b + 8u * 32u + 24u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_base = pass * 16u;
        uint h_rows = min(16u, rc - h_base);
        for (uint idx = tid; idx < h_rows * 32u; idx += 128u) {
            uint r = idx >> 5u, c = idx & 31u;
            if (n0 + c < p.N) {
                act[ulong(row0 + h_base + r) * p.N + n0 + c] = fr_act_mul(sOut[idx], sOut[512u + idx], p.ak);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m3_hy41_moe_dn_nvfp4_h8x8(
    device const uint2 *wd2 [[buffer(0)]], device const uint8_t *sd_p [[buffer(1)]], device const float *d_gm [[buffer(2)]],
    device const float *act [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]], device const uint *total_tiles [[buffer(5)]],
    device float *sorted_dn [[buffer(6)]],
    constant FrHy41MoeGrpP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 32] __attribute__((aligned(16))); /* 2,048 B (stride 32 = 0 BC!) */
    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B (stride 36 = 0 BC!) -> 6,656 B <= 8 KiB GOLD! */
    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= total_tiles[0]) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 32u);
    if (rc == 0u) return;
    uint ng = p.K >> 4u;
    float gm = d_gm[eid];

    uint xr0 = tid >> 3u, xc4 = (tid & 7u) << 2u, xr1 = xr0 + 16u;
    device const float *xrow0 = act + ulong(row0 + xr0) * p.K;
    device const float *xrow1 = act + ulong(row0 + xr1) * p.K;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    bool vr = (gr < p.N);
    ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint r_base = sg_m * 16u, c_base = sg_n * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(xrow0 + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(xrow1 + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 32u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 32u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (vr) fr_deq16_nvfp4_to_tg(wd2, sd_p, erow, (k0 >> 4u) + h16, ng, gm, dw);
        else    { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (r_base + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sX + (r_base + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (c_base + 0u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (c_base + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb2, sW + (c_base + 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb3, sW + (c_base + 24u) * 36u + ks, 36u, ulong2(0), true);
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

    threadgroup float *sEdge = (threadgroup float *)sW;
    #define FR_M3_DN_ST(ACC, OR, OC) do { \
        simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint e = lane; e < 64u; e += 32u) { \
            uint r = e >> 3u, c = e & 7u; \
            uint gr_o = (OR) + r, gc_o = n0 + (OC) + c; \
            if (gr_o < rc && gc_o < p.N) sorted_dn[ulong(row0 + gr_o) * p.N + gc_o] = sEdge[sg * 64u + e]; \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    FR_M3_DN_ST(c00, r_base + 0u, c_base + 0u);  FR_M3_DN_ST(c01, r_base + 0u, c_base + 8u);
    FR_M3_DN_ST(c02, r_base + 0u, c_base + 16u); FR_M3_DN_ST(c03, r_base + 0u, c_base + 24u);
    FR_M3_DN_ST(c10, r_base + 8u, c_base + 0u);  FR_M3_DN_ST(c11, r_base + 8u, c_base + 8u);
    FR_M3_DN_ST(c12, r_base + 8u, c_base + 16u); FR_M3_DN_ST(c13, r_base + 8u, c_base + 24u);
    #undef FR_M3_DN_ST
}

/* 9E-Offload. Metal 3.2 BM=32 simdgroup_half8x8 Offloaded Slot-Pool NVFP4 MoE (6,656 B GOLD, 0 BC, 0 WAR!) */
struct FrHy41MoeOffGrpP {
    ulong slot_stride;
    ulong off_w0;
    ulong off_s0;
    ulong off_w1;
    ulong off_s1;
    uint n_tiles;
    uint N;
    uint K;
    uint ak;
};

kernel void be_m3_hy41_moe_gu_nvfp4_off_h8x8(
    device const uint8_t *pool [[buffer(0)]],
    device const float *g_gm [[buffer(1)]], device const float *u_gm [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const uint *moe_toks [[buffer(4)]],
    device const uint4 *tile_table [[buffer(5)]],
    device float *act [[buffer(6)]],
    constant FrHy41MoeOffGrpP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 32] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= p.n_tiles) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 32u), sl = tinfo.w;
    if (rc == 0u) return;
    uint ng = p.K >> 4u;
    ulong sb = ulong(sl) * p.slot_stride;

    uint xr0 = tid >> 3u, xc4 = (tid & 7u) << 2u, xr1 = xr0 + 16u;
    uint tok0 = (xr0 < rc) ? moe_toks[row0 + xr0] : 0u;
    uint tok1 = (xr1 < rc) ? moe_toks[row0 + xr1] : 0u;
    device const float *xrow0 = x + ulong(tok0) * p.K;
    device const float *xrow1 = x + ulong(tok1) * p.K;

    uint is_up = sg >> 1u;
    uint lr32 = (sg & 1u) * 16u + (lane & 15u);
    uint h16 = lane >> 4u, gr = n0 + lr32;
    bool vr = (gr < p.N);
    ulong erow = ulong(vr ? gr : 0u);
    device const uint2 *w_src = (device const uint2 *)(pool + sb + ((is_up == 0u) ? p.off_w0 : p.off_w1));
    device const uint8_t *s_src = pool + sb + ((is_up == 0u) ? p.off_s0 : p.off_s1);
    float gm = (is_up == 0u) ? g_gm[eid] : u_gm[eid];
    threadgroup half4 *dw = (threadgroup half4 *)(sW + (is_up * 32u + lr32) * 36u + h16 * 16u);

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint r_base = sg_m * 16u, w_base = sg_n * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(xrow0 + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(xrow1 + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 32u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 32u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (vr) fr_deq16_nvfp4_to_tg(w_src, s_src, erow, (k0 >> 4u) + h16, ng, gm, dw);
        else    { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (r_base + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sX + (r_base + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (w_base + 0u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (w_base + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb2, sW + (w_base + 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb3, sW + (w_base + 24u) * 36u + ks, 36u, ulong2(0), true);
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

    threadgroup float *sOut = (threadgroup float *)sW;
    uint npass = (rc > 16u) ? 2u : 1u;
    for (uint pass = 0u; pass < npass; ++pass) {
        if (sg_m == pass) {
            threadgroup float *dst_b = sOut + sg_n * 512u;
            simdgroup_store(c00, dst_b + 0u * 32u + 0u,  32u);
            simdgroup_store(c01, dst_b + 0u * 32u + 8u,  32u);
            simdgroup_store(c02, dst_b + 0u * 32u + 16u, 32u);
            simdgroup_store(c03, dst_b + 0u * 32u + 24u, 32u);
            simdgroup_store(c10, dst_b + 8u * 32u + 0u,  32u);
            simdgroup_store(c11, dst_b + 8u * 32u + 8u,  32u);
            simdgroup_store(c12, dst_b + 8u * 32u + 16u, 32u);
            simdgroup_store(c13, dst_b + 8u * 32u + 24u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_base = pass * 16u;
        uint h_rows = min(16u, rc - h_base);
        for (uint idx = tid; idx < h_rows * 32u; idx += 128u) {
            uint r = idx >> 5u, c = idx & 31u;
            if (n0 + c < p.N) {
                act[ulong(row0 + h_base + r) * p.N + n0 + c] = fr_act_mul(sOut[idx], sOut[512u + idx], p.ak);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m3_hy41_moe_dn_nvfp4_off_h8x8(
    device const uint8_t *pool [[buffer(0)]],
    device const float *d_gm [[buffer(1)]],
    device const float *act [[buffer(2)]],
    device const uint *moe_dst [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]],
    device float *sdn [[buffer(5)]],
    constant FrHy41MoeOffGrpP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 32] __attribute__((aligned(16)));
    threadgroup half sW[64 * 36] __attribute__((aligned(16)));
    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= p.n_tiles) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 32u), sl = tinfo.w;
    if (rc == 0u) return;
    uint ng = p.K >> 4u;
    ulong sb = ulong(sl) * p.slot_stride;
    float gm = d_gm[eid];

    uint xr0 = tid >> 3u, xc4 = (tid & 7u) << 2u, xr1 = xr0 + 16u;
    device const float *xrow0 = act + ulong(row0 + xr0) * p.K;
    device const float *xrow1 = act + ulong(row0 + xr1) * p.K;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    bool vr = (gr < p.N);
    ulong erow = ulong(vr ? gr : 0u);
    device const uint2 *wd2 = (device const uint2 *)(pool + sb + p.off_w0);
    device const uint8_t *sd_p = pool + sb + p.off_s0;
    threadgroup half4 *dw = (threadgroup half4 *)(sW + lr * 36u + h16 * 16u);

    uint sg_m = sg >> 1u, sg_n = sg & 1u;
    uint r_base = sg_m * 16u, c_base = sg_n * 32u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        float4 v0 = (xr0 < rc) ? *(device const float4 *)(xrow0 + k0 + xc4) : float4(0.0f);
        float4 v1 = (xr1 < rc) ? *(device const float4 *)(xrow1 + k0 + xc4) : float4(0.0f);
        *(threadgroup half4 *)(sX + xr0 * 32u + xc4) = half4(clamp(v0, -65504.0f, 65504.0f));
        *(threadgroup half4 *)(sX + xr1 * 32u + xc4) = half4(clamp(v1, -65504.0f, 65504.0f));
        if (vr) fr_deq16_nvfp4_to_tg(wd2, sd_p, erow, (k0 >> 4u) + h16, ng, gm, dw);
        else    { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (r_base + 0u) * 32u + ks, 32u);
            simdgroup_load(ma1, sX + (r_base + 8u) * 32u + ks, 32u);
            simdgroup_load(mb0, sW + (c_base + 0u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (c_base + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb2, sW + (c_base + 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb3, sW + (c_base + 24u) * 36u + ks, 36u, ulong2(0), true);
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

    threadgroup float *sEdge = (threadgroup float *)sW;
    #define FR_M3_OFF_DN_ST(ACC, OR, OC) do { \
        simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint e = lane; e < 64u; e += 32u) { \
            uint r = e >> 3u, c = e & 7u; \
            uint gr_o = (OR) + r, gc_o = n0 + (OC) + c; \
            if (gr_o < rc && gc_o < p.N) sdn[ulong(moe_dst[row0 + gr_o]) * p.N + gc_o] = sEdge[sg * 64u + e]; \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    FR_M3_OFF_DN_ST(c00, r_base + 0u, c_base + 0u);  FR_M3_OFF_DN_ST(c01, r_base + 0u, c_base + 8u);
    FR_M3_OFF_DN_ST(c02, r_base + 0u, c_base + 16u); FR_M3_OFF_DN_ST(c03, r_base + 0u, c_base + 24u);
    FR_M3_OFF_DN_ST(c10, r_base + 8u, c_base + 0u);  FR_M3_OFF_DN_ST(c11, r_base + 8u, c_base + 8u);
    FR_M3_OFF_DN_ST(c12, r_base + 8u, c_base + 16u); FR_M3_OFF_DN_ST(c13, r_base + 8u, c_base + 24u);
    #undef FR_M3_OFF_DN_ST
}

/* 9F. Single-Weight-Walk 0-ULP BF16 M=1..8 Verify GEMV (0 B TG, 0 B alloca, exact M=1 == M=2..8!) */
struct FrHy41Bf16M8P { uint M; uint N; uint K; uint pad; };
kernel void be_m_hy41_bf16_verify_m8(
    device const uint4 *w4 [[buffer(0)]], /* [N, K/8] BF16 */
    device const float *x [[buffer(1)]],  /* [M, K] F32 */
    device float *y [[buffer(2)]],        /* [M, N] F32 */
    constant FrHy41Bf16M8P &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint m0 = tgid.y * 8u;
    if (row >= p.N || m0 >= p.M) return;
    uint mn = min(8u, p.M - m0);
    uint k8 = p.K >> 3u;
    device const uint4 *wr = w4 + ulong(row) * k8;
    device const float4 *x0 = (device const float4 *)(x + ulong(m0 + 0u) * p.K);
    device const float4 *x1 = (mn > 1u) ? (device const float4 *)(x + ulong(m0 + 1u) * p.K) : x0;
    device const float4 *x2 = (mn > 2u) ? (device const float4 *)(x + ulong(m0 + 2u) * p.K) : x0;
    device const float4 *x3 = (mn > 3u) ? (device const float4 *)(x + ulong(m0 + 3u) * p.K) : x0;
    device const float4 *x4 = (mn > 4u) ? (device const float4 *)(x + ulong(m0 + 4u) * p.K) : x0;
    device const float4 *x5 = (mn > 5u) ? (device const float4 *)(x + ulong(m0 + 5u) * p.K) : x0;
    device const float4 *x6 = (mn > 6u) ? (device const float4 *)(x + ulong(m0 + 6u) * p.K) : x0;
    device const float4 *x7 = (mn > 7u) ? (device const float4 *)(x + ulong(m0 + 7u) * p.K) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint i = lane; i < k8; i += 32u) {
        uint4 u = wr[i];
        float4 wa = float4(fr_bf16(uint16_t(u.x)), fr_bf16(uint16_t(u.x >> 16u)), fr_bf16(uint16_t(u.y)), fr_bf16(uint16_t(u.y >> 16u)));
        float4 wb = float4(fr_bf16(uint16_t(u.z)), fr_bf16(uint16_t(u.z >> 16u)), fr_bf16(uint16_t(u.w)), fr_bf16(uint16_t(u.w >> 16u)));
        uint i2 = i * 2u;
        a0 += dot(wa, x0[i2]) + dot(wb, x0[i2 + 1u]);
        if (mn > 1u) a1 += dot(wa, x1[i2]) + dot(wb, x1[i2 + 1u]);
        if (mn > 2u) a2 += dot(wa, x2[i2]) + dot(wb, x2[i2 + 1u]);
        if (mn > 3u) a3 += dot(wa, x3[i2]) + dot(wb, x3[i2 + 1u]);
        if (mn > 4u) a4 += dot(wa, x4[i2]) + dot(wb, x4[i2 + 1u]);
        if (mn > 5u) a5 += dot(wa, x5[i2]) + dot(wb, x5[i2 + 1u]);
        if (mn > 6u) a6 += dot(wa, x6[i2]) + dot(wb, x6[i2 + 1u]);
        if (mn > 7u) a7 += dot(wa, x7[i2]) + dot(wb, x7[i2 + 1u]);
    }
    a0 = simd_sum(a0);
    if (mn > 1u) a1 = simd_sum(a1);
    if (mn > 2u) a2 = simd_sum(a2);
    if (mn > 3u) a3 = simd_sum(a3);
    if (mn > 4u) a4 = simd_sum(a4);
    if (mn > 5u) a5 = simd_sum(a5);
    if (mn > 6u) a6 = simd_sum(a6);
    if (mn > 7u) a7 = simd_sum(a7);
    if (lane == 0u) {
        y[ulong(m0 + 0u) * p.N + row] = a0;
        if (mn > 1u) y[ulong(m0 + 1u) * p.N + row] = a1;
        if (mn > 2u) y[ulong(m0 + 2u) * p.N + row] = a2;
        if (mn > 3u) y[ulong(m0 + 3u) * p.N + row] = a3;
        if (mn > 4u) y[ulong(m0 + 4u) * p.N + row] = a4;
        if (mn > 5u) y[ulong(m0 + 5u) * p.N + row] = a5;
        if (mn > 6u) y[ulong(m0 + 6u) * p.N + row] = a6;
        if (mn > 7u) y[ulong(m0 + 7u) * p.N + row] = a7;
    }
}

/* 9G. Hy4.1 FlashCompressedIndexer (IndexPool 4:1 Gated Softmax + ReLU-MQA Score + Exact Top-511+Own Radix + MQA-16 Sparse MLA) */
struct FrHy41DsaPoolP { uint num_groups; uint dst_grp_off; uint base_pos; float theta; float rms_eps; uint has_inv; };

kernel void be_m_hy41_dsa_pool_group4(
    device const float *k_tok [[buffer(0)]],      /* [max_seq, 128] normed token keys */
    device const float *W_kv [[buffer(1)]],       /* [128, 128] F32 */
    device const float *W_kg [[buffer(2)]],       /* [128, 128] F32 */
    device const float *intra_ape [[buffer(3)]],  /* [4, 128] F32 */
    device const float *key_norm [[buffer(4)]],   /* [128] F32 */
    device const float *inv_freq [[buffer(5)]],   /* [32] F32 optional */
    device float *K_grp_out [[buffer(6)]],        /* [max_groups, 128] F32 */
    constant FrHy41DsaPoolP &p [[buffer(7)]],
    uint g_loc [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (g_loc >= p.num_groups) return;
    threadgroup float sTok[4 * 128]; /* 2,048 B */
    threadgroup float sPool[128];    /*   512 B */
    threadgroup float sRed[4];       /*    16 B -> Total 2,576 B GOLD, 0 BC, 0 B alloca! */

    uint grp = p.dst_grp_off + g_loc;
    device const float *kt_base = k_tok + ulong(grp) * 4u * 128u;
    sTok[0u * 128u + tid] = kt_base[0u * 128u + tid];
    sTok[1u * 128u + tid] = kt_base[1u * 128u + tid];
    sTok[2u * 128u + tid] = kt_base[2u * 128u + tid];
    sTok[3u * 128u + tid] = kt_base[3u * 128u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float g0 = intra_ape[0u * 128u + tid];
    float g1 = intra_ape[1u * 128u + tid];
    float g2 = intra_ape[2u * 128u + tid];
    float g3 = intra_ape[3u * 128u + tid];
    device const float4 *wkv4 = (device const float4 *)(W_kv + ulong(tid) * 128u);
    device const float4 *wkg4 = (device const float4 *)(W_kg + ulong(tid) * 128u);
    threadgroup const float4 *t0 = (threadgroup const float4 *)(sTok + 0u * 128u);
    threadgroup const float4 *t1 = (threadgroup const float4 *)(sTok + 1u * 128u);
    threadgroup const float4 *t2 = (threadgroup const float4 *)(sTok + 2u * 128u);
    threadgroup const float4 *t3 = (threadgroup const float4 *)(sTok + 3u * 128u);
    for (uint k4 = 0u; k4 < 32u; ++k4) {
        float4 wv = wkv4[k4], wg = wkg4[k4];
        float4 x0 = t0[k4], x1 = t1[k4], x2 = t2[k4], x3 = t3[k4];
        v0 += dot(x0, wv); g0 += dot(x0, wg);
        v1 += dot(x1, wv); g1 += dot(x1, wg);
        v2 += dot(x2, wv); g2 += dot(x2, wg);
        v3 += dot(x3, wv); g3 += dot(x3, wg);
    }
    float mx = max(max(g0, g1), max(g2, g3));
    float e0 = metal::precise::exp(g0 - mx), e1 = metal::precise::exp(g1 - mx);
    float e2 = metal::precise::exp(g2 - mx), e3 = metal::precise::exp(g3 - mx);
    float pooled = (e0 * v0 + e1 * v1 + e2 * v2 + e3 * v3) / (e0 + e1 + e2 + e3);
    float sq = simd_sum(pooled * pooled);
    if (lane == 0u) sRed[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sRed[0] + sRed[1] + sRed[2] + sRed[3]) * (1.0f / 128.0f) + p.rms_eps);
    sPool[tid] = pooled * inv_rms * key_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dst = K_grp_out + ulong(grp) * 128u;
    if (tid < 64u) {
        dst[tid] = sPool[tid];
    } else {
        uint rd = tid - 64u;
        uint pair = rd >> 1u;
        float freq = (p.has_inv != 0u) ? inv_freq[pair] : metal::precise::pow(p.theta, -float(2u * pair) * (1.0f / 64.0f));
        float ang = float(p.base_pos + g_loc * 4u) * freq;
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        float xe = sPool[64u + (pair << 1u)];
        float xo = sPool[64u + (pair << 1u) + 1u];
        dst[tid] = ((rd & 1u) == 0u) ? (xe * cs - xo * sn) : (xo * cs + xe * sn);
    }
}

struct FrHy41DsaScoreP { uint M; uint start_pos; uint g_total; uint score_stride; };

kernel void be_m_hy41_dsa_score_groups(
    device const float *Q_ix [[buffer(0)]],      /* [M, 16, 128] post tail-64 RoPE */
    device const float *w_ix [[buffer(1)]],      /* [M, 16] raw head weights */
    device const float *K_grp [[buffer(2)]],     /* [g_total, 128] */
    device float *scores_out [[buffer(3)]],      /* [M, score_stride] */
    constant FrHy41DsaScoreP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint g_blk = tgid.x * 32u, m = tgid.y;
    if (m >= p.M || g_blk >= p.g_total) return;
    threadgroup float sQ[8 * 128]; /* 4,096 B (2x8-head exact FP32 passes -> 4,160 B <= 8 KiB GOLD!) */
    threadgroup float sW[16];      /*    64 B */
    if (tid < 16u) sW[tid] = w_ix[ulong(m) * 16u + tid] * 0.0220970869f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint g0 = g_blk + 0u + sg, g1 = g_blk + 8u + sg, g2 = g_blk + 16u + sg, g3 = g_blk + 24u + sg;
    float4 kv0 = (g0 < p.g_total) ? ((device const float4 *)(K_grp + ulong(g0) * 128u))[lane] : float4(0.0f);
    float4 kv1 = (g1 < p.g_total) ? ((device const float4 *)(K_grp + ulong(g1) * 128u))[lane] : float4(0.0f);
    float4 kv2 = (g2 < p.g_total) ? ((device const float4 *)(K_grp + ulong(g2) * 128u))[lane] : float4(0.0f);
    float4 kv3 = (g3 < p.g_total) ? ((device const float4 *)(K_grp + ulong(g3) * 128u))[lane] : float4(0.0f);

    for (uint hp = 0u; hp < 2u; ++hp) {
        device const float4 *qs4 = (device const float4 *)(Q_ix + ulong(m) * 2048u + hp * 1024u);
        ((threadgroup float4 *)sQ)[tid] = qs4[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0u; h < 8u; ++h) {
            float4 qv = ((threadgroup const float4 *)(sQ + h * 128u))[lane];
            float wh = sW[hp * 8u + h];
            if (g0 < p.g_total) { float d = simd_sum(dot(qv, kv0)); if (d > 0.0f) acc0 = fma(d, wh, acc0); }
            if (g1 < p.g_total) { float d = simd_sum(dot(qv, kv1)); if (d > 0.0f) acc1 = fma(d, wh, acc1); }
            if (g2 < p.g_total) { float d = simd_sum(dot(qv, kv2)); if (d > 0.0f) acc2 = fma(d, wh, acc2); }
            if (g3 < p.g_total) { float d = simd_sum(dot(qv, kv3)); if (d > 0.0f) acc3 = fma(d, wh, acc3); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        if (g0 < p.g_total) scores_out[ulong(m) * p.score_stride + g0] = acc0;
        if (g1 < p.g_total) scores_out[ulong(m) * p.score_stride + g1] = acc1;
        if (g2 < p.g_total) scores_out[ulong(m) * p.score_stride + g2] = acc2;
        if (g3 < p.g_total) scores_out[ulong(m) * p.score_stride + g3] = acc3;
    }
}

inline uint fr_f2ord(float v) {
    if (v == 0.0f) v = 0.0f;
    uint u = as_type<uint>(v);
    uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

/* Exact 8-pass 4-bit Zero-Atomic Radix Top-511 Historical Groups (deterministic ascending g, 0-ULP, 2,688 B GOLD, 0 BC!) */
kernel void be_m_hy41_dsa_topk512(
    device const float *scores_in [[buffer(0)]], /* [M, score_stride] */
    device int32_t *topk_toks [[buffer(1)]],     /* [M, 2048] */
    constant FrHy41DsaScoreP &p [[buffer(2)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup uint s_hsg[8][17]; /* 544 B (stride 17 -> 0 BC, 0 atomics!) */
    threadgroup uint s_wcnt[8];    /*  32 B */
    threadgroup uint s_meta[4];    /*  16 B -> Total 592 B GOLD, 0 BC, 0 WAR, 0 B alloca! */

    uint q_pos = p.start_pos + m;
    uint own_grp = q_pos >> 2u;
    uint valid_end = min(own_grp, p.g_total);
    device const float *srow = scores_in + ulong(m) * p.score_stride;
    device int4 *out4 = (device int4 *)(topk_toks + ulong(m) * 2048u);

    if (valid_end <= 511u) {
        for (uint gi = tid; gi < 511u; gi += 256u) {
            int4 v = int4(-1);
            if (gi < valid_end) {
                uint t0 = gi << 2u;
                v.x = (t0 + 0u <= q_pos) ? int32_t(t0 + 0u) : -1;
                v.y = (t0 + 1u <= q_pos) ? int32_t(t0 + 1u) : -1;
                v.z = (t0 + 2u <= q_pos) ? int32_t(t0 + 2u) : -1;
                v.w = (t0 + 3u <= q_pos) ? int32_t(t0 + 3u) : -1;
            }
            out4[gi] = v;
        }
    } else {
        uint prefix = 0u;
        uint target = 511u;
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint shift = 28u - pass * 4u;
            uint b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u, b5 = 0u, b6 = 0u, b7 = 0u;
            uint b8 = 0u, b9 = 0u, b10 = 0u, b11 = 0u, b12 = 0u, b13 = 0u, b14 = 0u, b15 = 0u;
            for (uint g = tid; g < valid_end; g += 256u) {
                uint ord = fr_f2ord(srow[g]);
                bool match = (pass == 0u) || ((ord >> (shift + 4u)) == prefix);
                if (match) {
                    uint nib = (ord >> shift) & 15u;
                    b0  += (nib ==  0u) ? 1u : 0u; b1  += (nib ==  1u) ? 1u : 0u;
                    b2  += (nib ==  2u) ? 1u : 0u; b3  += (nib ==  3u) ? 1u : 0u;
                    b4  += (nib ==  4u) ? 1u : 0u; b5  += (nib ==  5u) ? 1u : 0u;
                    b6  += (nib ==  6u) ? 1u : 0u; b7  += (nib ==  7u) ? 1u : 0u;
                    b8  += (nib ==  8u) ? 1u : 0u; b9  += (nib ==  9u) ? 1u : 0u;
                    b10 += (nib == 10u) ? 1u : 0u; b11 += (nib == 11u) ? 1u : 0u;
                    b12 += (nib == 12u) ? 1u : 0u; b13 += (nib == 13u) ? 1u : 0u;
                    b14 += (nib == 14u) ? 1u : 0u; b15 += (nib == 15u) ? 1u : 0u;
                }
            }
            #define FR_HB(IDX, VAL) do { uint s = simd_sum(VAL); if (lane == 0u) s_hsg[sg][(IDX)] = s; } while (0)
            FR_HB( 0, b0);  FR_HB( 1, b1);  FR_HB( 2, b2);  FR_HB( 3, b3);
            FR_HB( 4, b4);  FR_HB( 5, b5);  FR_HB( 6, b6);  FR_HB( 7, b7);
            FR_HB( 8, b8);  FR_HB( 9, b9);  FR_HB(10, b10); FR_HB(11, b11);
            FR_HB(12, b12); FR_HB(13, b13); FR_HB(14, b14); FR_HB(15, b15);
            #undef FR_HB
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, chosen = 0u, rem = target;
                for (int b = 15; b >= 0; --b) {
                    uint ub = uint(b);
                    uint c = s_hsg[0][ub]+s_hsg[1][ub]+s_hsg[2][ub]+s_hsg[3][ub]+s_hsg[4][ub]+s_hsg[5][ub]+s_hsg[6][ub]+s_hsg[7][ub];
                    if (acc + c >= target) { chosen = ub; rem = target - acc; break; }
                    acc += c;
                }
                s_meta[0] = chosen;
                s_meta[1] = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix = (prefix << 4u) | s_meta[0];
            target = s_meta[1];
        }
        if (tid == 0u) {
            s_meta[2] = prefix;
            s_meta[3] = target;
        }
        for (uint gi = tid; gi < 511u; gi += 256u) out4[gi] = int4(-1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Deterministic simd_prefix_exclusive_sum compaction directly to device out4 (0 atomics, 0 TG BC -> 0-ULP!) */
        uint tk = s_meta[2];
        uint eq_lim = s_meta[3];
        uint out_base = 0u;
        uint eq_seen = 0u;
        for (uint base = 0u; base < valid_end && out_base < 511u; base += 256u) {
            uint g = base + tid;
            bool is_gt = (g < valid_end) && (fr_f2ord(srow[g]) > tk);
            bool is_eq = (g < valid_end) && (fr_f2ord(srow[g]) == tk);
            uint eq_ex = simd_prefix_exclusive_sum(is_eq ? 1u : 0u);
            uint eq_sg = simd_sum(is_eq ? 1u : 0u);
            if (lane == 0u) s_wcnt[sg] = eq_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_before = eq_seen + eq_ex;
            uint eq_chunk = 0u;
            for (uint w = 0u; w < 8u; ++w) {
                uint c = s_wcnt[w];
                if (w < sg) eq_before += c;
                eq_chunk += c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool take = is_gt || (is_eq && eq_before < eq_lim);
            uint tk_ex = simd_prefix_exclusive_sum(take ? 1u : 0u);
            uint tk_sg = simd_sum(take ? 1u : 0u);
            if (lane == 0u) s_wcnt[sg] = tk_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint dst = out_base + tk_ex;
            uint tk_chunk = 0u;
            for (uint w = 0u; w < 8u; ++w) {
                uint c = s_wcnt[w];
                if (w < sg) dst += c;
                tk_chunk += c;
            }
            if (take && dst < 511u) {
                uint t0 = g << 2u;
                out4[dst] = int4(
                    (t0 + 0u <= q_pos) ? int32_t(t0 + 0u) : -1,
                    (t0 + 1u <= q_pos) ? int32_t(t0 + 1u) : -1,
                    (t0 + 2u <= q_pos) ? int32_t(t0 + 2u) : -1,
                    (t0 + 3u <= q_pos) ? int32_t(t0 + 3u) : -1);
            }
            out_base += tk_chunk;
            eq_seen += eq_chunk;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) {
        uint t0 = own_grp << 2u;
        out4[511] = int4(
            (t0 + 0u <= q_pos) ? int32_t(t0 + 0u) : -1,
            (t0 + 1u <= q_pos) ? int32_t(t0 + 1u) : -1,
            (t0 + 2u <= q_pos) ? int32_t(t0 + 2u) : -1,
            (t0 + 3u <= q_pos) ? int32_t(t0 + 3u) : -1);
    }
}

/* MQA-16 Shared-Latent Sparse Absorbed MLA (7,680 B GOLD, 0 BC, 16x less lat_kv DRAM BW than per-head!) */
kernel void be_m_hy41_mla_sparse_mqa16(
    device const float *q_abs [[buffer(0)]],      /* [M, qh, kl + pe] */
    device const uint8_t *lat_kv [[buffer(1)]],   /* [max_seq, row_bytes] */
    device const float *lat_sc [[buffer(2)]],     /* [max_seq, kl/32] */
    device const float *sinks [[buffer(3)]],      /* [qh] optional */
    device const int32_t *sp_idx [[buffer(4)]],   /* [M, n_sparse] */
    device float *part_out [[buffer(5)]],         /* [M, qh, n_splits, kl + 2] */
    constant FrMlaSdpaP &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[32 * 68] __attribute__((aligned(16))); /* 4,352 B */
    threadgroup half sQ[16 * 68]  __attribute__((aligned(16))); /* 2,176 B */
    threadgroup half sP[16 * 36]  __attribute__((aligned(16))); /* 1,152 B -> 7,680 B GOLD! */
    uint spi = tgid.x, h0 = tgid.y * 16u, m = tgid.z;
    if (spi >= p.n_splits || h0 >= p.qh || m >= p.M) return;

    uint stride = p.kl + p.pe;
    uint seq_len = p.sp + m + 1u;
    uint total_n = p.n_sparse;
    uint per_sp = (total_n + p.n_splits - 1u) / p.n_splits;
    uint i_beg = spi * per_sp;
    uint i_end = min(total_n, i_beg + per_sp);
    uint n_tiles = min(8u, p.kl >> 6u);
    device const int32_t *sp_row = sp_idx + ulong(m) * p.n_sparse;

    simdgroup_float8x8 o00(0.0f), o01(0.0f), o02(0.0f), o03(0.0f);
    simdgroup_float8x8 o04(0.0f), o05(0.0f), o06(0.0f), o07(0.0f);
    simdgroup_float8x8 o10(0.0f), o11(0.0f), o12(0.0f), o13(0.0f);
    simdgroup_float8x8 o14(0.0f), o15(0.0f), o16(0.0f), o17(0.0f);

    uint h_lo = h0 + sg, h_hi = h0 + 8u + sg;
    float m_max0 = (spi == 0u && p.has_sink != 0u && h_lo < p.qh) ? sinks[h_lo] : -INFINITY;
    float l_sum0 = (spi == 0u && p.has_sink != 0u && h_lo < p.qh) ? 1.0f : 0.0f;
    float m_max1 = (spi == 0u && p.has_sink != 0u && h_hi < p.qh) ? sinks[h_hi] : -INFINITY;
    float l_sum1 = (spi == 0u && p.has_sink != 0u && h_hi < p.qh) ? 1.0f : 0.0f;

    uint sg_m = sg >> 2u, sg_c = sg & 3u;
    uint qr = tid >> 4u, qc = (tid & 15u) * 4u;
    uint kr = tid >> 3u, kc = (tid & 7u) * 8u;
    const float sc_log2 = p.sc * 1.44269504089f;

    for (uint ii = i_beg; ii < i_end; ii += 32u) {
        simdgroup_float8x8 sc_acc(0.0f);
        int32_t raw_kt = (ii + kr < i_end) ? sp_row[ii + kr] : -1;
        bool valid_kr = (raw_kt >= 0 && uint(raw_kt) < seq_len);
        uint kt = valid_kr ? uint(raw_kt) : 0u;
        for (uint d0 = 0u; d0 < stride; d0 += 64u) {
            uint gh = h0 + qr, gdq = d0 + qc;
            threadgroup half4 *dq = (threadgroup half4 *)(sQ + qr * 68u + qc);
            if (gh < p.qh && gdq + 3u < stride) {
                float4 qv = *(device const float4 *)(q_abs + (ulong(m) * p.qh + gh) * stride + gdq);
                *dq = half4(clamp(qv, -65504.0f, 65504.0f));
            } else {
                half4 z(0.0h);
                if (gh < p.qh) {
                    device const float *qp = q_abs + (ulong(m) * p.qh + gh) * stride;
                    if (gdq + 0u < stride) z.x = half(clamp(qp[gdq + 0u], -65504.0f, 65504.0f));
                    if (gdq + 1u < stride) z.y = half(clamp(qp[gdq + 1u], -65504.0f, 65504.0f));
                    if (gdq + 2u < stride) z.z = half(clamp(qp[gdq + 2u], -65504.0f, 65504.0f));
                    if (gdq + 3u < stride) z.w = half(clamp(qp[gdq + 3u], -65504.0f, 65504.0f));
                }
                *dq = z;
            }
            uint gdk = d0 + kc;
            threadgroup half4 *dkv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (valid_kr) fr_mla_load_kv8_to_half4(lat_kv, lat_sc, kt, gdk, p.kl, p.pe, p.lat_mode, dkv);
            else { dkv[0] = half4(0.0h); dkv[1] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sQ + (sg_m * 8u) * 68u + ks, 68u);
                simdgroup_load(mk, sKV + (sg_c * 8u) * 68u + ks, 68u, ulong2(0), true);
                simdgroup_multiply_accumulate(sc_acc, mq, mk, sc_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *sS = (threadgroup float *)sKV;
        threadgroup float *sDiag = sS + 576u;
        simdgroup_store(sc_acc, sS + sg * 72u, 8u);
        if (tid < 128u) sDiag[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int32_t lane_kt = (ii + lane < i_end) ? sp_row[ii + lane] : -1;
        bool lane_ok = (lane_kt >= 0 && uint(lane_kt) < seq_len);
        uint tile_c = lane >> 3u, in_c = lane & 7u;
        #define FR_SP_SM(ROW_OFF, SG_BLK, HEAD_ID, MMAX, LSUM, DIAG_OFF) do { \
            float score = sS[((SG_BLK) * 4u + tile_c) * 72u + sg * 8u + in_c] * sc_log2; \
            bool valid = ((HEAD_ID) < p.qh) && lane_ok; \
            if (!valid) score = -1e30f; \
            float rmax = simd_max(score); \
            float alp = 1.0f, pv = 0.0f; \
            if (rmax > -1e29f) { \
                float pm_l2 = ((MMAX) == -INFINITY) ? -1e30f : ((MMAX) * 1.44269504089f); \
                float nm_l2 = max(pm_l2, rmax); \
                alp = ((MMAX) == -INFINITY) ? 0.0f : fast::exp2(pm_l2 - nm_l2); \
                pv = valid ? fast::exp2(score - nm_l2) : 0.0f; \
                (LSUM) = (LSUM) * alp + simd_sum(pv); \
                (MMAX) = nm_l2 * 0.69314718056f; \
            } \
            sP[(ROW_OFF) * 36u + lane] = half(pv); \
            if (lane == 0u) sDiag[(DIAG_OFF) + sg * 8u + sg] = alp; \
        } while (0)
        FR_SP_SM(sg,      0u, h_lo, m_max0, l_sum0, 0u);
        FR_SP_SM(sg + 8u, 1u, h_hi, m_max1, l_sum1, 64u);
        #undef FR_SP_SM
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_alp0, m_alp1, m_tmp;
        simdgroup_load(m_alp0, sDiag, 8u);
        simdgroup_load(m_alp1, sDiag + 64u, 8u);
        #define FR_SP_SC(O0, O1) do { \
            simdgroup_multiply(m_tmp, m_alp0, (O0)); (O0) = m_tmp; \
            simdgroup_multiply(m_tmp, m_alp1, (O1)); (O1) = m_tmp; \
        } while (0)
        if (n_tiles > 0u) FR_SP_SC(o00, o10);
        if (n_tiles > 1u) FR_SP_SC(o01, o11);
        if (n_tiles > 2u) FR_SP_SC(o02, o12);
        if (n_tiles > 3u) FR_SP_SC(o03, o13);
        if (n_tiles > 4u) FR_SP_SC(o04, o14);
        if (n_tiles > 5u) FR_SP_SC(o05, o15);
        if (n_tiles > 6u) FR_SP_SC(o06, o16);
        if (n_tiles > 7u) FR_SP_SC(o07, o17);
        #undef FR_SP_SC
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0u; c < n_tiles; ++c) {
            uint gdv = c * 64u + kc;
            threadgroup half4 *dv = (threadgroup half4 *)(sKV + kr * 68u + kc);
            if (valid_kr) fr_mla_load_kv8_to_half4(lat_kv, lat_sc, kt, gdv, p.kl, p.pe, p.lat_mode, dv);
            else { dv[0] = half4(0.0h); dv[1] = half4(0.0h); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #define FR_SP_V(O0, O1) do { \
                for (uint ks = 0u; ks < 32u; ks += 8u) { \
                    simdgroup_half8x8 mp0, mp1, mv; \
                    simdgroup_load(mv,  sKV + ks * 68u + sg * 8u, 68u); \
                    simdgroup_load(mp0, sP + ks, 36u); \
                    simdgroup_load(mp1, sP + 8u * 36u + ks, 36u); \
                    simdgroup_multiply_accumulate((O0), mp0, mv, (O0)); \
                    simdgroup_multiply_accumulate((O1), mp1, mv, (O1)); \
                } \
            } while (0)
            if      (c == 0u) FR_SP_V(o00, o10);
            else if (c == 1u) FR_SP_V(o01, o11);
            else if (c == 2u) FR_SP_V(o02, o12);
            else if (c == 3u) FR_SP_V(o03, o13);
            else if (c == 4u) FR_SP_V(o04, o14);
            else if (c == 5u) FR_SP_V(o05, o15);
            else if (c == 6u) FR_SP_V(o06, o16);
            else              FR_SP_V(o07, o17);
            #undef FR_SP_V
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *sOut = (threadgroup float *)sKV;
    uint pstr = p.kl + 2u;
    #define FR_SP_ST(O0, O1, CIDX) do { \
        if ((CIDX) < n_tiles) { \
            uint col0 = (CIDX) * 64u + sg * 8u; \
            simdgroup_store((O0), sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + r < p.qh && col0 + c < p.kl) \
                    part_out[((ulong(m) * p.qh + h0 + r) * p.n_splits + spi) * pstr + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            simdgroup_store((O1), sOut + sg * 64u, 8u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint e = lane; e < 64u; e += 32u) { \
                uint r = e >> 3u, c = e & 7u; \
                if (h0 + 8u + r < p.qh && col0 + c < p.kl) \
                    part_out[((ulong(m) * p.qh + h0 + 8u + r) * p.n_splits + spi) * pstr + col0 + c] = sOut[sg * 64u + e]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } while (0)
    FR_SP_ST(o00, o10, 0u); FR_SP_ST(o01, o11, 1u); FR_SP_ST(o02, o12, 2u); FR_SP_ST(o03, o13, 3u);
    FR_SP_ST(o04, o14, 4u); FR_SP_ST(o05, o15, 5u); FR_SP_ST(o06, o16, 6u); FR_SP_ST(o07, o17, 7u);
    #undef FR_SP_ST
    if (lane == 0u) {
        if (h_lo < p.qh) {
            device float *d0 = part_out + ((ulong(m) * p.qh + h_lo) * p.n_splits + spi) * pstr;
            d0[p.kl] = m_max0; d0[p.kl + 1u] = l_sum0;
        }
        if (h_hi < p.qh) {
            device float *d1 = part_out + ((ulong(m) * p.qh + h_hi) * p.n_splits + spi) * pstr;
            d1[p.kl] = m_max1; d1[p.kl + 1u] = l_sum1;
        }
    }
}
)MSL";

/* ============================================================================
 * Metal 4.0 Apple10 M5 NAX Dedicated NVFP4-Only Indirect-Dispatched MoE
 *   - Auto-compiled to mla_frontier_nax.metallib / be_metal_nax.metallib!
 *   - 9,216 B <= 10,922 B (GOLD, 3 TGs/core!), 0 BC, 0 WAR, 0 B alloca!
 *   - Branchless NVFP4 (gs=16 E4M3 + global_mult) + Indirect Dispatch (0 empty TGs!)
 * ============================================================================ */
static const char *kMetalHy41NaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

inline half hy41_nax_fp4_h(uint nib) {
    uint mag = nib & 7u;
    half v = (mag < 4u) ? (half(mag) * 0.5h) : ((mag == 4u) ? 2.0h : ((mag == 5u) ? 3.0h : ((mag == 6u) ? 4.0h : 6.0h)));
    return ((nib & 8u) != 0u) ? -v : v;
}

inline float hy41_nax_sig(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

inline float hy41_nax_act_mul(float g, float u, uint ak) {
    if (ak == 2u) {
        float gc = min(g, 10.0f);
        return (gc * hy41_nax_sig(gc)) * clamp(u, -10.0f, 10.0f);
    }
    if (ak == 3u) return min(g * hy41_nax_sig(g), 10.0f) * clamp(u, -10.0f, 10.0f);
    if (ak == 4u) {
        float gc = min(g, 20.0f);
        return (gc * hy41_nax_sig(gc)) * clamp(u, -20.0f, 20.0f);
    }
    return (g * hy41_nax_sig(g)) * u;
}

inline float hy41_nax_fp8_e4m3_f(uint8_t b) {
    ushort u = ushort(b);
    ushort h = ((u & 0x80u) << 8u) | ((u & 0x7Fu) << 7u);
    return float(as_type<half>(((u & 0x7Fu) == 0x7Fu) ? ushort(0u) : h)) * 256.0f;
}

inline void hy41_nax_deq16_nvfp4(
    device const uint2 *w2,
    device const uint8_t *sc,
    ulong erow,
    uint g16,
    uint ng,
    float gmult,
    threadgroup half4 *dw)
{
    uint2 u = w2[erow * ulong(ng) + g16];
    half hsc = half(hy41_nax_fp8_e4m3_f(sc[erow * ulong(ng) + g16]) * gmult);
    uint a = u.x, b = u.y;
    dw[0] = half4(hy41_nax_fp4_h(a), hy41_nax_fp4_h(a >> 4u), hy41_nax_fp4_h(a >> 8u), hy41_nax_fp4_h(a >> 12u)) * hsc;
    dw[1] = half4(hy41_nax_fp4_h(a >> 16u), hy41_nax_fp4_h(a >> 20u), hy41_nax_fp4_h(a >> 24u), hy41_nax_fp4_h(a >> 28u)) * hsc;
    dw[2] = half4(hy41_nax_fp4_h(b), hy41_nax_fp4_h(b >> 4u), hy41_nax_fp4_h(b >> 8u), hy41_nax_fp4_h(b >> 12u)) * hsc;
    dw[3] = half4(hy41_nax_fp4_h(b >> 16u), hy41_nax_fp4_h(b >> 20u), hy41_nax_fp4_h(b >> 24u), hy41_nax_fp4_h(b >> 28u)) * hsc;
}

struct Hy41NaxMoeP { uint tk; uint N; uint K; uint ak; };

kernel void be_m5_hy41_moe_gu_nvfp4_bm64(
    device const uint2 *wg2 [[buffer(0)]], device const uint8_t *sg_p [[buffer(1)]], device const float *g_gm [[buffer(2)]],
    device const uint2 *wu2 [[buffer(3)]], device const uint8_t *su_p [[buffer(4)]], device const float *u_gm [[buffer(5)]],
    device const float *x [[buffer(6)]],
    device const uint *sorted_tok_ids [[buffer(7)]],
    device const uint4 *tile_table [[buffer(8)]], device const uint *total_tiles [[buffer(9)]],
    device float *act [[buffer(10)]],
    constant Hy41NaxMoeP &p [[buffer(11)]],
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
    uint ng = p.K >> 4u;

    uint xr = sg * 16u + (lane & 15u), xh = (lane >> 4u) * 16u;
    uint tok = (xr < rc) ? (sorted_tok_ids[row0 + xr] / p.tk) : 0u;
    device const float *xrow = x + ulong(tok) * p.K;

    uint is_up = sg >> 1u;
    uint lr32 = (sg & 1u) * 16u + (lane & 15u);
    uint h16 = lane >> 4u, gr = n0 + lr32;
    bool vr = (gr < p.N);
    ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
    device const uint2 *w_src = (is_up == 0u) ? wg2 : wu2;
    device const uint8_t *s_src = (is_up == 0u) ? sg_p : su_p;
    float gm = (is_up == 0u) ? g_gm[eid] : u_gm[eid];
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
        if (vr) hy41_nax_deq16_nvfp4(w_src, s_src, erow, (k0 >> 4u) + h16, ng, gm, dw);
        else    { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            a_ten tA(sX + r_base * 36u, a_ext(), array<int, 2>{1, 36});
            b_ten tB(sW + w_base * 36u, b_ext(), array<int, 2>{1, 36});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sOut = (threadgroup float *)sBuf;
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
                act[ulong(row0 + h_base + r) * p.N + n0 + c] = hy41_nax_act_mul(sOut[idx], sOut[1024u + idx], p.ak);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m5_hy41_moe_dn_nvfp4_bm64(
    device const uint2 *wd2 [[buffer(0)]], device const uint8_t *sd_p [[buffer(1)]], device const float *d_gm [[buffer(2)]],
    device const float *act [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]], device const uint *total_tiles [[buffer(5)]],
    device float *sorted_dn [[buffer(6)]],
    constant Hy41NaxMoeP &p [[buffer(7)]],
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
    uint ng = p.K >> 4u;
    float gm = d_gm[eid];

    uint xr = sg * 16u + (lane & 15u), xh = (lane >> 4u) * 16u;
    device const float *xrow = act + ulong(row0 + xr) * p.K;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    bool vr = (gr < p.N);
    ulong erow = ulong(eid) * p.N + (vr ? gr : 0u);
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
        if (vr) hy41_nax_deq16_nvfp4(wd2, sd_p, erow, (k0 >> 4u) + h16, ng, gm, dw);
        else    { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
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
        out_ten tO(sorted_dn + ulong(row0 + r_base) * p.N + n0 + c_base, dextents<int, 2>(int(cols), int(srows)), array<int, 2>{1, int(p.N)});
        ct.store(tO);
    }
}

/* Offloaded Slot-Pool M5 NAX BM=64 NVFP4 Prefill MoE (9,216 B, 0 BC, 0 WAR, 64x less DRAM than GEMV!) */
struct Hy41NaxMoeOffP {
    ulong slot_stride;
    ulong off_w0;
    ulong off_s0;
    ulong off_w1;
    ulong off_s1;
    uint n_tiles;
    uint N;
    uint K;
    uint ak;
};

kernel void be_m5_hy41_moe_gu_nvfp4_off_bm64(
    device const uint8_t *pool [[buffer(0)]],
    device const float *g_gm [[buffer(1)]], device const float *u_gm [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const uint *moe_toks [[buffer(4)]],
    device const uint4 *tile_table [[buffer(5)]],
    device float *act [[buffer(6)]],
    constant Hy41NaxMoeOffP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sBuf[128 * 36] __attribute__((aligned(16)));
    threadgroup half *sX = sBuf;
    threadgroup half *sW = sBuf + 64u * 36u;

    uint n0 = tgid.x * 32u, ti = tgid.y;
    if (n0 >= p.N || ti >= p.n_tiles) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 64u), sl = tinfo.w;
    if (rc == 0u) return;
    uint ng = p.K >> 4u;
    ulong sb = ulong(sl) * p.slot_stride;

    uint xr = sg * 16u + (lane & 15u), xh = (lane >> 4u) * 16u;
    uint tok = (xr < rc) ? moe_toks[row0 + xr] : 0u;
    device const float *xrow = x + ulong(tok) * p.K;

    uint is_up = sg >> 1u;
    uint lr32 = (sg & 1u) * 16u + (lane & 15u);
    uint h16 = lane >> 4u, gr = n0 + lr32;
    bool vr = (gr < p.N);
    ulong erow = ulong(vr ? gr : 0u);
    device const uint2 *w_src = (device const uint2 *)(pool + sb + ((is_up == 0u) ? p.off_w0 : p.off_w1));
    device const uint8_t *s_src = pool + sb + ((is_up == 0u) ? p.off_s0 : p.off_s1);
    float gm = (is_up == 0u) ? g_gm[eid] : u_gm[eid];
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
        if (vr) hy41_nax_deq16_nvfp4(w_src, s_src, erow, (k0 >> 4u) + h16, ng, gm, dw);
        else    { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            a_ten tA(sX + r_base * 36u, a_ext(), array<int, 2>{1, 36});
            b_ten tB(sW + w_base * 36u, b_ext(), array<int, 2>{1, 36});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sOut = (threadgroup float *)sBuf;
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
                act[ulong(row0 + h_base + r) * p.N + n0 + c] = hy41_nax_act_mul(sOut[idx], sOut[1024u + idx], p.ak);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m5_hy41_moe_dn_nvfp4_off_bm64(
    device const uint8_t *pool [[buffer(0)]],
    device const float *d_gm [[buffer(1)]],
    device const float *act [[buffer(2)]],
    device const uint *moe_dst [[buffer(3)]],
    device const uint4 *tile_table [[buffer(4)]],
    device float *sdn [[buffer(5)]],
    constant Hy41NaxMoeOffP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sBuf[128 * 36] __attribute__((aligned(16)));
    threadgroup half *sX = sBuf;
    threadgroup half *sW = sBuf + 64u * 36u;

    uint n0 = tgid.x * 64u, ti = tgid.y;
    if (n0 >= p.N || ti >= p.n_tiles) return;
    uint4 tinfo = tile_table[ti];
    uint eid = tinfo.x, row0 = tinfo.y, rc = min(tinfo.z, 64u), sl = tinfo.w;
    if (rc == 0u) return;
    uint ng = p.K >> 4u;
    ulong sb = ulong(sl) * p.slot_stride;
    float gm = d_gm[eid];

    uint xr = sg * 16u + (lane & 15u), xh = (lane >> 4u) * 16u;
    device const float *xrow = act + ulong(row0 + xr) * p.K;
    uint lr = sg * 16u + (lane & 15u), h16 = lane >> 4u, gr = n0 + lr;
    bool vr = (gr < p.N);
    ulong erow = ulong(vr ? gr : 0u);
    device const uint2 *wd2 = (device const uint2 *)(pool + sb + p.off_w0);
    device const uint8_t *sd_p = pool + sb + p.off_s0;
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
        if (vr) hy41_nax_deq16_nvfp4(wd2, sd_p, erow, (k0 >> 4u) + h16, ng, gm, dw);
        else    { dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_act) {
            a_ten tA(sX + r_base * 36u, a_ext(), array<int, 2>{1, 36});
            b_ten tB(sW + c_base * 36u, b_ext(), array<int, 2>{1, 36});
            op.run(tA, tB, ct);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sOut = (threadgroup float *)sBuf;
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
        for (uint idx = tid; idx < h_rows * 64u; idx += 128u) {
            uint r = idx >> 6u, c = idx & 63u;
            if (n0 + c < p.N) {
                uint half_blk = (c >> 5u);
                uint lc = c & 31u;
                sdn[ulong(moe_dst[row0 + h_base + r]) * p.N + n0 + c] = sOut[half_blk * 1024u + r * 32u + lc];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * Standard MLA Non-Absorbed BQ=64 NAX FlashAttention2 Prefill (Apple10 M5)
 *   - be_m5_mla_q_pack_hm_f16:          [M, qh, 192] F32 -> [qh, M, 192] F16 (0 B TG, GOLD!)
 *   - be_m5_mla_expand_k_nax:           c_kv (BF16/Q8/FP8) x W_UK -> [qh, T, 128] F16 (5.0 KiB TG, GOLD!)
 *   - be_m5_mla_expand_v_nax:           c_kv (BF16/Q8/FP8) x W_UV^T -> [qh, T, 128] F16 (5.0 KiB TG, GOLD!)
 *   - be_m5_mla_fa2_nonabs_d192_d128_nax: BQ=64 x BK=32 D_qk=192 D_v=128 NAX FA2 (13.0 KiB TG <= 16 KiB, 0 BC, 0 spills!)
 * ============================================================================ */

inline short2 mla_nax_frag_coord(uint lane) {
    short qid = short(lane >> 2u);
    short fm  = (qid & 4) | short((lane >> 1u) & 3u);
    short fn  = ((qid & 2) | short(lane & 1u)) * 4;
    return short2(fn, fm);
}

inline float mla_nax_bf16_f(uint16_t u) {
    return as_type<float>(uint(u) << 16u);
}

struct MlaNonAbsQPackP { uint M; uint M_pad; uint qh; uint dqk; };

kernel void be_m5_mla_q_pack_hm_f16(
    device const float *q [[buffer(0)]],   /* [M, qh, dqk] F32 (dqk=192 or 256) */
    device half *q_hm [[buffer(1)]],       /* [qh, M_pad, dqk] F16 (zero-padded to mult of 16) */
    constant MlaNonAbsQPackP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint dqk4 = p.dqk >> 2u;
    uint t_loc = tid / dqk4;
    uint c4 = (tid - t_loc * dqk4) * 4u;
    uint m = tgid.x * 4u + t_loc;
    uint h = tgid.y;
    if (m >= p.M_pad || h >= p.qh) return;
    half4 hv(0.0h);
    if (m < p.M) {
        float4 v = *(device const float4 *)(q + (ulong(m) * p.qh + h) * ulong(p.dqk) + c4);
        hv = half4(clamp(v, -65504.0f, 65504.0f));
    }
    *(device half4 *)(q_hm + (ulong(h) * p.M_pad + m) * ulong(p.dqk) + c4) = hv;
}

struct MlaNonAbsExpandP {
    uint t_base; uint t_len; uint qh; uint kl;
    uint pe; uint lat_mode; uint out_dim; uint pad1;
};

inline void mla_nax_load_ckv16_bf(
    device const uint8_t *lat_kv,
    device const float *lat_sc,
    uint kt, uint k0, uint c0, uint kl, uint pe, uint lat_mode,
    threadgroup bfloat *dst)
{
    if (lat_mode == 0u) {
        const device uint4 *sp = reinterpret_cast<const device uint4 *>(
            lat_kv + (ulong(kt) * (kl + pe) + k0 + c0) * 2ul);
        uint4 v0 = sp[0], v1 = sp[1];
        threadgroup uint *dp = reinterpret_cast<threadgroup uint *>(dst);
        dp[0] = v0.x; dp[1] = v0.y; dp[2] = v0.z; dp[3] = v0.w;
        dp[4] = v1.x; dp[5] = v1.y; dp[6] = v1.z; dp[7] = v1.w;
    } else {
        uint row_b = kl + pe * 2u;
        float sc = lat_sc[ulong(kt) * (kl >> 5u) + (k0 >> 5u)];
        uint4 u = *(const device uint4 *)(lat_kv + ulong(kt) * row_b + k0 + c0);
        threadgroup bfloat2 *db = reinterpret_cast<threadgroup bfloat2 *>(dst);
        if (lat_mode == 2u) {
            uchar4 a0 = as_type<uchar4>(u.x), a1 = as_type<uchar4>(u.y);
            uchar4 a2 = as_type<uchar4>(u.z), a3 = as_type<uchar4>(u.w);
            db[0] = bfloat2(float2(hy41_nax_fp8_e4m3_f(a0.x), hy41_nax_fp8_e4m3_f(a0.y)) * sc);
            db[1] = bfloat2(float2(hy41_nax_fp8_e4m3_f(a0.z), hy41_nax_fp8_e4m3_f(a0.w)) * sc);
            db[2] = bfloat2(float2(hy41_nax_fp8_e4m3_f(a1.x), hy41_nax_fp8_e4m3_f(a1.y)) * sc);
            db[3] = bfloat2(float2(hy41_nax_fp8_e4m3_f(a1.z), hy41_nax_fp8_e4m3_f(a1.w)) * sc);
            db[4] = bfloat2(float2(hy41_nax_fp8_e4m3_f(a2.x), hy41_nax_fp8_e4m3_f(a2.y)) * sc);
            db[5] = bfloat2(float2(hy41_nax_fp8_e4m3_f(a2.z), hy41_nax_fp8_e4m3_f(a2.w)) * sc);
            db[6] = bfloat2(float2(hy41_nax_fp8_e4m3_f(a3.x), hy41_nax_fp8_e4m3_f(a3.y)) * sc);
            db[7] = bfloat2(float2(hy41_nax_fp8_e4m3_f(a3.z), hy41_nax_fp8_e4m3_f(a3.w)) * sc);
        } else {
            char4 c0v = as_type<char4>(u.x), c1v = as_type<char4>(u.y);
            char4 c2v = as_type<char4>(u.z), c3v = as_type<char4>(u.w);
            db[0] = bfloat2(float2(c0v.x, c0v.y) * sc); db[1] = bfloat2(float2(c0v.z, c0v.w) * sc);
            db[2] = bfloat2(float2(c1v.x, c1v.y) * sc); db[3] = bfloat2(float2(c1v.z, c1v.w) * sc);
            db[4] = bfloat2(float2(c2v.x, c2v.y) * sc); db[5] = bfloat2(float2(c2v.z, c2v.w) * sc);
            db[6] = bfloat2(float2(c3v.x, c3v.y) * sc); db[7] = bfloat2(float2(c3v.z, c3v.w) * sc);
        }
    }
}

/* Expand compressed latent c_kv[t_base..t_base+t_len) x W_UK[h, kl, 128] -> K_nope[h, t_len, 128] F16
 * Grid: [2, ceil_div(t_len, 64), qh], Group: [128, 1, 1] (execution_simdgroups<4>, 5,120 B TG = GOLD!) */
kernel void be_m5_mla_expand_k_nax(
    device const uint8_t *lat_kv [[buffer(0)]],
    device const float *lat_sc [[buffer(1)]],
    device const bfloat *w_uk [[buffer(2)]],   /* [qh, kl, 128] BF16 */
    device half *k_nope_out [[buffer(3)]],     /* [qh, t_len, 128] F16 */
    constant MlaNonAbsExpandP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint d0 = tgid.x * 64u;
    const uint t_off = tgid.y * 64u;
    const uint h = tgid.z;
    if (d0 >= p.out_dim || t_off >= p.t_len || h >= p.qh) return;
    const uint rows = min(64u, p.t_len - t_off);

    alignas(16) threadgroup bfloat sX[64][34]; /* 4,352 B (GOLD <= 8 KiB, 17 banks/row -> 0 BC!) */

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using x_ten = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>;
    using w_ten = tensor<device bfloat, extents<int, 64, 32>, tensor_inline>;
    x_ten tX(&sX[0][0], extents<int, 32, 64>(), array<int, 2>{1, 34});
    auto ct = op.template get_destination_cooperative_tensor<x_ten, w_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const uint r = tid >> 1u;
    const uint c0 = (tid & 1u) * 16u;
    const bool r_valid = (r < rows);
    const uint kt = p.t_base + t_off + r;
    const device bfloat *w_head = w_uk + ulong(h) * p.kl * ulong(p.out_dim) + d0;

    for (uint k0 = 0u; k0 < p.kl; k0 += 32u) {
        if (r_valid) {
            mla_nax_load_ckv16_bf(lat_kv, lat_sc, kt, k0, c0, p.kl, p.pe, p.lat_mode, &sX[r][c0]);
        } else {
            threadgroup uint *dp = reinterpret_cast<threadgroup uint *>(&sX[r][c0]);
            dp[0] = 0u; dp[1] = 0u; dp[2] = 0u; dp[3] = 0u;
            dp[4] = 0u; dp[5] = 0u; dp[6] = 0u; dp[7] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        w_ten tW(const_cast<device bfloat *>(w_head + ulong(k0) * ulong(p.out_dim)),
                 extents<int, 64, 32>(), array<int, 2>{1, int(p.out_dim)});
        op.run(tX, tW, ct);
        if (k0 + 32u < p.kl) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto ct_h = op.template get_destination_cooperative_tensor<x_ten, w_ten, half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct_h[i] = half(clamp(ct[i], -65504.0f, 65504.0f));
    using out_ten = tensor<device half, dextents<int, 2>, tensor_inline>;
    out_ten tOut(k_nope_out + (ulong(h) * p.t_len + t_off) * ulong(p.out_dim) + d0,
                 dextents<int, 2>(64, int(rows)), array<int, 2>{1, int(p.out_dim)});
    ct_h.store(tOut);
}

/* Expand compressed latent c_kv[t_base..t_base+t_len) x W_UV[h, 128, kl]^T -> V[h, t_len, 128] F16
 * Grid: [2, ceil_div(t_len, 64), qh], Group: [128, 1, 1] (execution_simdgroups<4>, 5,120 B TG = GOLD!) */
kernel void be_m5_mla_expand_v_nax(
    device const uint8_t *lat_kv [[buffer(0)]],
    device const float *lat_sc [[buffer(1)]],
    device const bfloat *w_uv [[buffer(2)]],   /* [qh, 128, kl] BF16 */
    device half *v_out [[buffer(3)]],          /* [qh, t_len, 128] F16 */
    constant MlaNonAbsExpandP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint d0 = tgid.x * 64u;
    const uint t_off = tgid.y * 64u;
    const uint h = tgid.z;
    if (d0 >= p.out_dim || t_off >= p.t_len || h >= p.qh) return;
    const uint rows = min(64u, p.t_len - t_off);

    alignas(16) threadgroup bfloat sX[64][34]; /* 4,352 B (GOLD <= 8 KiB, 17 banks/row -> 0 BC!) */

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using x_ten = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>;
    using w_ten = tensor<device bfloat, extents<int, 32, 64>, tensor_inline>;
    x_ten tX(&sX[0][0], extents<int, 32, 64>(), array<int, 2>{1, 34});
    auto ct = op.template get_destination_cooperative_tensor<x_ten, w_ten, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const uint r = tid >> 1u;
    const uint c0 = (tid & 1u) * 16u;
    const bool r_valid = (r < rows);
    const uint kt = p.t_base + t_off + r;
    const device bfloat *w_head = w_uv + (ulong(h) * ulong(p.out_dim) + d0) * p.kl;

    for (uint k0 = 0u; k0 < p.kl; k0 += 32u) {
        if (r_valid) {
            mla_nax_load_ckv16_bf(lat_kv, lat_sc, kt, k0, c0, p.kl, p.pe, p.lat_mode, &sX[r][c0]);
        } else {
            threadgroup uint *dp = reinterpret_cast<threadgroup uint *>(&sX[r][c0]);
            dp[0] = 0u; dp[1] = 0u; dp[2] = 0u; dp[3] = 0u;
            dp[4] = 0u; dp[5] = 0u; dp[6] = 0u; dp[7] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        w_ten tW(const_cast<device bfloat *>(w_head + k0),
                 extents<int, 32, 64>(), array<int, 2>{1, int(p.kl)});
        op.run(tX, tW, ct);
        if (k0 + 32u < p.kl) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto ct_h = op.template get_destination_cooperative_tensor<x_ten, w_ten, half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct_h[i] = half(clamp(ct[i], -65504.0f, 65504.0f));
    using out_ten = tensor<device half, dextents<int, 2>, tensor_inline>;
    out_ten tOut(v_out + (ulong(h) * p.t_len + t_off) * ulong(p.out_dim) + d0,
                 dextents<int, 2>(64, int(rows)), array<int, 2>{1, int(p.out_dim)});
    ct_h.store(tOut);
}

/* Non-Absorbed MLA BQ=64 x BK=64 NAX FlashAttention2 (D_qk=192, D_v=128)
 *   - Grid: [ceil_div(M, 64), qh, 1], Group: [128, 1, 1] (4 SGs x 16 Q-rows = BQ=64, BK=64!)
 *   - S = Q_nope[64x128] @ K_nope[64x128]^T + Q_rope[64x64] @ K_rope[64x64]^T
 *   - O = P[64x64] @ V[64x128], 100% in-register FP32 online softmax (0 Ssh, 0 s_fac!)
 *   - TG SRAM: Qsh[4][16][64] (8,192 B) + KVsh[64][64] (8,192 B) = 16,384 B <= 16 KiB, <= 40 B alloca (0 spills, 0 BC!)
 *   - Supports multi-chunk KV accumulation (chunk_flags: bit0=IS_FIRST, bit1=IS_LAST), sinks, SWA, gate_mode 0/1/2! */
struct MlaNonAbsFa2P {
    uint M; uint sp; uint qh; uint kl;
    uint pe; float sc; uint win; uint has_sink;
    uint gate_mode; uint lat_mode; uint chunk_t0; uint chunk_len;
    uint chunk_flags; uint M_pad; uint pad1; uint pad2;
};

kernel void be_m5_mla_fa2_nonabs_d192_d128_nax(
    device const half *q_hm [[buffer(0)]],        /* [qh, M_pad, 192] F16 */
    device const half *k_nope [[buffer(1)]],      /* [qh, chunk_len, 128] F16 */
    device const half *v_mat [[buffer(2)]],       /* [qh, chunk_len, 128] F16 */
    device const uint8_t *lat_kv [[buffer(3)]],   /* [max_seq, row_bytes] (K_rope BF16 at +rope_off) */
    device const float *sinks [[buffer(4)]],      /* [qh] optional */
    device const float *gate [[buffer(5)]],       /* [M, qh*128] (mode=1) or [M, qh] (mode=2) */
    device float *out [[buffer(6)]],              /* [M, qh, 128] F32 */
    device float *ml_buf [[buffer(7)]],           /* [M, qh, 2] F32 (used only if multi-chunk) */
    constant MlaNonAbsFa2P &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint q0 = tgid.x * 64u;
    const uint qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;

    const bool is_first = ((p.chunk_flags & 1u) != 0u);
    const bool is_last  = ((p.chunk_flags & 2u) != 0u);
    const uint q_end_tg = min(p.M, q0 + 64u);
    const uint q_max_pos = p.sp + q_end_tg - 1u;
    const uint q_min_pos = p.sp + q0;
    const uint win_lo = (p.win > 0u && (q_min_pos + 1u) > p.win) ? (q_min_pos + 1u - p.win) : 0u;
    const uint k_beg = max(win_lo, p.chunk_t0);
    const uint k_end = min(q_max_pos + 1u, p.chunk_t0 + p.chunk_len);
    if (!is_first && !is_last && k_beg >= k_end) return;

    alignas(16) threadgroup half Qsh[4][16][64]; /* 8,192 B (Q[64][64] in QK, P[4][16][64] in PV) */
    alignas(16) threadgroup half KVsh[64][64];   /* 8,192 B (K/V[64][64] -> Total 16,384 B <= 16 KiB!) */

    const uint r_base = q0 + sg * 16u;
    const bool sg_active = (r_base < p.M);
    const uint rows_v = sg_active ? min(16u, p.M - r_base) : 1u;

    const short2 fc = mla_nax_frag_coord(lane);
    const uint fm = uint(fc.y), fn = uint(fc.x);
    const uint fm1 = fm + 8u;

    constexpr auto d_qk = matmul2d_descriptor(
        16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_pv = matmul2d_descriptor(
        16, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, metal::execution_simdgroup> op_qk;
    matmul2d<d_pv, metal::execution_simdgroup> op_pv;

    using ta_t = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;
    ta_t tA(&Qsh[sg][0][0], extents<int, 64, 16>());
    tb_t tB(&KVsh[0][0], extents<int, 64, 64>());

    auto ct_s  = op_qk.template get_destination_cooperative_tensor<ta_t, tb_t, float>();
    auto ct_o0 = op_pv.template get_destination_cooperative_tensor<ta_t, tb_t, float>();
    auto ct_o1 = op_pv.template get_destination_cooperative_tensor<ta_t, tb_t, float>();

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc_log2 = p.sc * LOG2E;
    const bool has_sk = (p.has_sink != 0u);
    const float sink_l2 = has_sk ? (sinks[qh] * LOG2E) : -1e30f;

    float row_m0 = sink_l2, row_l0 = has_sk ? 1.0f : 0.0f;
    float row_m1 = sink_l2, row_l1 = has_sk ? 1.0f : 0.0f;
    if (is_first) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) { ct_o0[i] = 0.0f; ct_o1[i] = 0.0f; }
    } else if (sg_active) {
        if (fm < rows_v) {
            float2 ml0 = *(device const float2 *)(ml_buf + (ulong(r_base + fm) * p.qh + qh) * 2ul);
            row_m0 = ml0.x; row_l0 = ml0.y;
        }
        if (fm1 < rows_v) {
            float2 ml1 = *(device const float2 *)(ml_buf + (ulong(r_base + fm1) * p.qh + qh) * 2ul);
            row_m1 = ml1.x; row_l1 = ml1.y;
        }
        #pragma clang loop unroll(full)
        for (ushort nt = 0u; nt < 4u; ++nt) {
            uint dc0 = nt * 16u + fn;
            uint dc1 = 64u + dc0;
            if (fm < rows_v) {
                float4 a0 = *(device const float4 *)(out + (ulong(r_base + fm) * p.qh + qh) * 128ul + dc0);
                float4 a1 = *(device const float4 *)(out + (ulong(r_base + fm) * p.qh + qh) * 128ul + dc1);
                ct_o0[8u * nt + 0u] = a0.x; ct_o0[8u * nt + 1u] = a0.y; ct_o0[8u * nt + 2u] = a0.z; ct_o0[8u * nt + 3u] = a0.w;
                ct_o1[8u * nt + 0u] = a1.x; ct_o1[8u * nt + 1u] = a1.y; ct_o1[8u * nt + 2u] = a1.z; ct_o1[8u * nt + 3u] = a1.w;
            } else {
                ct_o0[8u * nt + 0u] = 0.0f; ct_o0[8u * nt + 1u] = 0.0f; ct_o0[8u * nt + 2u] = 0.0f; ct_o0[8u * nt + 3u] = 0.0f;
                ct_o1[8u * nt + 0u] = 0.0f; ct_o1[8u * nt + 1u] = 0.0f; ct_o1[8u * nt + 2u] = 0.0f; ct_o1[8u * nt + 3u] = 0.0f;
            }
            if (fm1 < rows_v) {
                float4 b0 = *(device const float4 *)(out + (ulong(r_base + fm1) * p.qh + qh) * 128ul + dc0);
                float4 b1 = *(device const float4 *)(out + (ulong(r_base + fm1) * p.qh + qh) * 128ul + dc1);
                ct_o0[8u * nt + 4u] = b0.x; ct_o0[8u * nt + 5u] = b0.y; ct_o0[8u * nt + 6u] = b0.z; ct_o0[8u * nt + 7u] = b0.w;
                ct_o1[8u * nt + 4u] = b1.x; ct_o1[8u * nt + 5u] = b1.y; ct_o1[8u * nt + 6u] = b1.z; ct_o1[8u * nt + 7u] = b1.w;
            } else {
                ct_o0[8u * nt + 4u] = 0.0f; ct_o0[8u * nt + 5u] = 0.0f; ct_o0[8u * nt + 6u] = 0.0f; ct_o0[8u * nt + 7u] = 0.0f;
                ct_o1[8u * nt + 4u] = 0.0f; ct_o1[8u * nt + 5u] = 0.0f; ct_o1[8u * nt + 6u] = 0.0f; ct_o1[8u * nt + 7u] = 0.0f;
            }
        }
    }

    const uint qr_l = lane >> 1u;          /* 0..15 within SG */
    const uint qc_l = (lane & 1u) * 32u;   /* 0 or 32 */
    const uint kr   = tid >> 1u;           /* 0..63 */
    const uint kc   = (tid & 1u) * 32u;    /* 0 or 32 */
    const ulong q_sg_row_off = (ulong(qh) * p.M_pad + (sg_active ? (r_base + qr_l) : 0u)) * 192ul;
    const ulong kv_head_off = ulong(qh) * p.chunk_len * 128ul;
    const uint row_bytes = (p.lat_mode == 0u) ? ((p.kl + p.pe) * 2u) : (p.kl + p.pe * 2u);
    const uint rope_byte_off = (p.lat_mode == 0u) ? (p.kl * 2u) : p.kl;
    const uint qpos0 = p.sp + r_base + fm;
    const uint qpos1 = p.sp + r_base + fm1;
    const uint wlo0 = (p.win > 0u && (qpos0 + 1u) > p.win) ? (qpos0 + 1u - p.win) : 0u;
    const uint wlo1 = (p.win > 0u && (qpos1 + 1u) > p.win) ? (qpos1 + 1u - p.win) : 0u;
    const uint sg_wlo_max = (p.win > 0u && (p.sp + r_base + 16u) > p.win) ? (p.sp + r_base + 16u - p.win) : 0u;

    const uint rel_beg = (k_beg < k_end) ? (k_beg - p.chunk_t0) : 0u;
    const uint rel_end = (k_beg < k_end) ? (k_end - p.chunk_t0) : 0u;

    for (uint rel_k = rel_beg; rel_k < rel_end; rel_k += 64u) {
        const uint kb_pos = p.chunk_t0 + rel_k;
        const uint kt = kb_pos + kr;
        const bool k_valid = (kt < k_end);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < ct_s.get_capacity(); ++i) ct_s[i] = 0.0f;

        /* 5 unified sub-phases (0..2 = QK d=0..191, 3 = softmax+PV d=0..63, 4 = PV d=64..127) sharing ONE tA & ONE tB! */
        #pragma clang loop unroll_count(1)
        for (uint ph = 0u; ph < 5u; ++ph) {
            threadgroup uint4 *kdst = reinterpret_cast<threadgroup uint4 *>(&KVsh[kr][kc]);
            if (ph < 3u) {
                /* Load Q[64][64] slice into Qsh[sg] */
                threadgroup uint4 *qdst = reinterpret_cast<threadgroup uint4 *>(&Qsh[sg][qr_l][qc_l]);
                if (sg_active) {
                    const device uint4 *qsrc = reinterpret_cast<const device uint4 *>(
                        q_hm + q_sg_row_off + ph * 64u + qc_l);
                    qdst[0] = qsrc[0]; qdst[1] = qsrc[1]; qdst[2] = qsrc[2]; qdst[3] = qsrc[3];
                } else {
                    qdst[0] = uint4(0u); qdst[1] = uint4(0u); qdst[2] = uint4(0u); qdst[3] = uint4(0u);
                }
                /* Load K[64][64] slice (K_nope[0..63], K_nope[64..127], or K_rope[0..63]) into KVsh */
                if (k_valid) {
                    if (ph < 2u) {
                        const device uint4 *ksrc = reinterpret_cast<const device uint4 *>(
                            k_nope + kv_head_off + ulong(rel_k + kr) * 128ul + ph * 64u + kc);
                        kdst[0] = ksrc[0]; kdst[1] = ksrc[1]; kdst[2] = ksrc[2]; kdst[3] = ksrc[3];
                    } else {
                        const device uint4 *rsrc = reinterpret_cast<const device uint4 *>(
                            lat_kv + ulong(kt) * row_bytes + rope_byte_off + kc * 2u);
                        threadgroup half4 *rdst = reinterpret_cast<threadgroup half4 *>(&KVsh[kr][kc]);
                        #pragma clang loop unroll(full)
                        for (uint seg = 0u; seg < 4u; ++seg) {
                            uint4 rv = rsrc[seg];
                            rdst[seg * 2u + 0u] = half4(clamp(float4(
                                mla_nax_bf16_f(uint16_t(rv.x)), mla_nax_bf16_f(uint16_t(rv.x >> 16u)),
                                mla_nax_bf16_f(uint16_t(rv.y)), mla_nax_bf16_f(uint16_t(rv.y >> 16u))), -65504.0f, 65504.0f));
                            rdst[seg * 2u + 1u] = half4(clamp(float4(
                                mla_nax_bf16_f(uint16_t(rv.z)), mla_nax_bf16_f(uint16_t(rv.z >> 16u)),
                                mla_nax_bf16_f(uint16_t(rv.w)), mla_nax_bf16_f(uint16_t(rv.w >> 16u))), -65504.0f, 65504.0f));
                        }
                    }
                } else {
                    kdst[0] = uint4(0u); kdst[1] = uint4(0u); kdst[2] = uint4(0u); kdst[3] = uint4(0u);
                }
            } else {
                /* Load V[64][64] slice (ph=3 -> d=0..63, ph=4 -> d=64..127) into KVsh */
                if (k_valid) {
                    const device uint4 *vsrc = reinterpret_cast<const device uint4 *>(
                        v_mat + kv_head_off + ulong(rel_k + kr) * 128ul + (ph - 3u) * 64u + kc);
                    kdst[0] = vsrc[0]; kdst[1] = vsrc[1]; kdst[2] = vsrc[2]; kdst[3] = vsrc[3];
                } else {
                    kdst[0] = uint4(0u); kdst[1] = uint4(0u); kdst[2] = uint4(0u); kdst[3] = uint4(0u);
                }
                /* On ph==3, overlap 100% in-register FP32 online softmax -> P[4][16][64] in Qsh! */
                if (ph == 3u && sg_active) {
                    const bool all_in = (kb_pos + 63u < k_end) &&
                                        (kb_pos + 63u <= p.sp + r_base) &&
                                        (p.win == 0u || kb_pos >= sg_wlo_max);
                    const bool v0 = (fm < rows_v), v1 = (fm1 < rows_v);

                    float4 s00(ct_s[0],  ct_s[1],  ct_s[2],  ct_s[3]);
                    float4 s01(ct_s[8],  ct_s[9],  ct_s[10], ct_s[11]);
                    float4 s02(ct_s[16], ct_s[17], ct_s[18], ct_s[19]);
                    float4 s03(ct_s[24], ct_s[25], ct_s[26], ct_s[27]);
                    float4 s10(ct_s[4],  ct_s[5],  ct_s[6],  ct_s[7]);
                    float4 s11(ct_s[12], ct_s[13], ct_s[14], ct_s[15]);
                    float4 s12(ct_s[20], ct_s[21], ct_s[22], ct_s[23]);
                    float4 s13(ct_s[28], ct_s[29], ct_s[30], ct_s[31]);

                    if (all_in) {
                        float4 z(-1e30f);
                        s00 = v0 ? (s00 * sc_log2) : z; s01 = v0 ? (s01 * sc_log2) : z;
                        s02 = v0 ? (s02 * sc_log2) : z; s03 = v0 ? (s03 * sc_log2) : z;
                        s10 = v1 ? (s10 * sc_log2) : z; s11 = v1 ? (s11 * sc_log2) : z;
                        s12 = v1 ? (s12 * sc_log2) : z; s13 = v1 ? (s13 * sc_log2) : z;
                    } else {
                        #define MLA_NA_M4(VEC, KOFF, RV, QP, WL) do { \
                            uint _kp = kb_pos + (KOFF); \
                            (VEC).x = ((RV) && (_kp + 0u < k_end) && (_kp + 0u <= (QP)) && (_kp + 0u >= (WL))) ? ((VEC).x * sc_log2) : -1e30f; \
                            (VEC).y = ((RV) && (_kp + 1u < k_end) && (_kp + 1u <= (QP)) && (_kp + 1u >= (WL))) ? ((VEC).y * sc_log2) : -1e30f; \
                            (VEC).z = ((RV) && (_kp + 2u < k_end) && (_kp + 2u <= (QP)) && (_kp + 2u >= (WL))) ? ((VEC).z * sc_log2) : -1e30f; \
                            (VEC).w = ((RV) && (_kp + 3u < k_end) && (_kp + 3u <= (QP)) && (_kp + 3u >= (WL))) ? ((VEC).w * sc_log2) : -1e30f; \
                        } while (0)
                        MLA_NA_M4(s00,  0u + fn, v0, qpos0, wlo0); MLA_NA_M4(s01, 16u + fn, v0, qpos0, wlo0);
                        MLA_NA_M4(s02, 32u + fn, v0, qpos0, wlo0); MLA_NA_M4(s03, 48u + fn, v0, qpos0, wlo0);
                        MLA_NA_M4(s10,  0u + fn, v1, qpos1, wlo1); MLA_NA_M4(s11, 16u + fn, v1, qpos1, wlo1);
                        MLA_NA_M4(s12, 32u + fn, v1, qpos1, wlo1); MLA_NA_M4(s13, 48u + fn, v1, qpos1, wlo1);
                        #undef MLA_NA_M4
                    }

                    #define MLA_NA_EXP4(S, NM) float4( \
                        ((S).x <= -1e29f) ? 0.0f : fast::exp2((S).x - (NM)), \
                        ((S).y <= -1e29f) ? 0.0f : fast::exp2((S).y - (NM)), \
                        ((S).z <= -1e29f) ? 0.0f : fast::exp2((S).z - (NM)), \
                        ((S).w <= -1e29f) ? 0.0f : fast::exp2((S).w - (NM)))

                    /* Row fm online softmax across 64 keys (4 lanes sharing fm: xor 1, xor 8) */
                    float4 m0v = max(max(s00, s01), max(s02, s03));
                    float m0 = max(max(m0v.x, m0v.y), max(m0v.z, m0v.w));
                    m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
                    m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
                    float alp0 = 1.0f;
                    half4 p00(0.0h), p01(0.0h), p02(0.0h), p03(0.0h);
                    if (m0 > -1e29f) {
                        float nm0 = max(row_m0, m0);
                        alp0 = (row_m0 <= -1e29f) ? 0.0f : fast::exp2(row_m0 - nm0);
                        float4 e00 = MLA_NA_EXP4(s00, nm0), e01 = MLA_NA_EXP4(s01, nm0);
                        float4 e02 = MLA_NA_EXP4(s02, nm0), e03 = MLA_NA_EXP4(s03, nm0);
                        float4 es0 = (e00 + e01) + (e02 + e03);
                        float ls0 = (es0.x + es0.y) + (es0.z + es0.w);
                        ls0 += simd_shuffle_xor(ls0, ushort(1));
                        ls0 += simd_shuffle_xor(ls0, ushort(8));
                        row_l0 = fma(row_l0, alp0, ls0);
                        row_m0 = nm0;
                        p00 = half4(e00); p01 = half4(e01); p02 = half4(e02); p03 = half4(e03);
                    }

                    /* Row fm+8 online softmax across 64 keys */
                    float4 m1v = max(max(s10, s11), max(s12, s13));
                    float m1 = max(max(m1v.x, m1v.y), max(m1v.z, m1v.w));
                    m1 = max(m1, simd_shuffle_xor(m1, ushort(1)));
                    m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
                    float alp1 = 1.0f;
                    half4 p10(0.0h), p11(0.0h), p12(0.0h), p13(0.0h);
                    if (m1 > -1e29f) {
                        float nm1 = max(row_m1, m1);
                        alp1 = (row_m1 <= -1e29f) ? 0.0f : fast::exp2(row_m1 - nm1);
                        float4 e10 = MLA_NA_EXP4(s10, nm1), e11 = MLA_NA_EXP4(s11, nm1);
                        float4 e12 = MLA_NA_EXP4(s12, nm1), e13 = MLA_NA_EXP4(s13, nm1);
                        float4 es1 = (e10 + e11) + (e12 + e13);
                        float ls1 = (es1.x + es1.y) + (es1.z + es1.w);
                        ls1 += simd_shuffle_xor(ls1, ushort(1));
                        ls1 += simd_shuffle_xor(ls1, ushort(8));
                        row_l1 = fma(row_l1, alp1, ls1);
                        row_m1 = nm1;
                        p10 = half4(e10); p11 = half4(e11); p12 = half4(e12); p13 = half4(e13);
                    }
                    #undef MLA_NA_EXP4

                    if (alp0 != 1.0f || alp1 != 1.0f) {
                        #pragma clang loop unroll(full)
                        for (ushort nt = 0u; nt < 4u; ++nt) {
                            #pragma clang loop unroll(full)
                            for (ushort c = 0u; c < 4u; ++c) {
                                ct_o0[8u * nt + c]      *= alp0;
                                ct_o0[8u * nt + 4u + c] *= alp1;
                                ct_o1[8u * nt + c]      *= alp0;
                                ct_o1[8u * nt + 4u + c] *= alp1;
                            }
                        }
                    }
                    *(threadgroup half4 *)(&Qsh[sg][fm][ 0u + fn]) = p00;
                    *(threadgroup half4 *)(&Qsh[sg][fm][16u + fn]) = p01;
                    *(threadgroup half4 *)(&Qsh[sg][fm][32u + fn]) = p02;
                    *(threadgroup half4 *)(&Qsh[sg][fm][48u + fn]) = p03;
                    *(threadgroup half4 *)(&Qsh[sg][fm1][ 0u + fn]) = p10;
                    *(threadgroup half4 *)(&Qsh[sg][fm1][16u + fn]) = p11;
                    *(threadgroup half4 *)(&Qsh[sg][fm1][32u + fn]) = p12;
                    *(threadgroup half4 *)(&Qsh[sg][fm1][48u + fn]) = p13;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
                if (ph < 3u)       op_qk.run(tA, tB, ct_s);
                else if (ph == 3u) op_pv.run(tA, tB, ct_o0);
                else               op_pv.run(tA, tB, ct_o1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!sg_active) return;
    if (is_last) {
        const float inv0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
        const float inv1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
        const float hg0 = (p.gate_mode == 2u && fm  < rows_v) ? hy41_nax_sig(gate[ulong(r_base + fm)  * p.qh + qh]) : 1.0f;
        const float hg1 = (p.gate_mode == 2u && fm1 < rows_v) ? hy41_nax_sig(gate[ulong(r_base + fm1) * p.qh + qh]) : 1.0f;
        const float s0 = inv0 * hg0;
        const float s1 = inv1 * hg1;
        #pragma clang loop unroll(full)
        for (ushort nt = 0u; nt < 4u; ++nt) {
            uint dc0 = nt * 16u + fn;
            uint dc1 = 64u + dc0;
            if (fm < rows_v) {
                ulong o0 = (ulong(r_base + fm) * p.qh + qh) * 128ul + dc0;
                ulong o1 = (ulong(r_base + fm) * p.qh + qh) * 128ul + dc1;
                float4 r0(ct_o0[8u * nt + 0u] * s0, ct_o0[8u * nt + 1u] * s0, ct_o0[8u * nt + 2u] * s0, ct_o0[8u * nt + 3u] * s0);
                float4 r1(ct_o1[8u * nt + 0u] * s0, ct_o1[8u * nt + 1u] * s0, ct_o1[8u * nt + 2u] * s0, ct_o1[8u * nt + 3u] * s0);
                if (p.gate_mode == 1u) {
                    float4 g0 = *(device const float4 *)(gate + o0);
                    float4 g1 = *(device const float4 *)(gate + o1);
                    r0 *= float4(hy41_nax_sig(g0.x), hy41_nax_sig(g0.y), hy41_nax_sig(g0.z), hy41_nax_sig(g0.w));
                    r1 *= float4(hy41_nax_sig(g1.x), hy41_nax_sig(g1.y), hy41_nax_sig(g1.z), hy41_nax_sig(g1.w));
                }
                *(device float4 *)(out + o0) = r0;
                *(device float4 *)(out + o1) = r1;
            }
            if (fm1 < rows_v) {
                ulong o0 = (ulong(r_base + fm1) * p.qh + qh) * 128ul + dc0;
                ulong o1 = (ulong(r_base + fm1) * p.qh + qh) * 128ul + dc1;
                float4 r0(ct_o0[8u * nt + 4u] * s1, ct_o0[8u * nt + 5u] * s1, ct_o0[8u * nt + 6u] * s1, ct_o0[8u * nt + 7u] * s1);
                float4 r1(ct_o1[8u * nt + 4u] * s1, ct_o1[8u * nt + 5u] * s1, ct_o1[8u * nt + 6u] * s1, ct_o1[8u * nt + 7u] * s1);
                if (p.gate_mode == 1u) {
                    float4 g0 = *(device const float4 *)(gate + o0);
                    float4 g1 = *(device const float4 *)(gate + o1);
                    r0 *= float4(hy41_nax_sig(g0.x), hy41_nax_sig(g0.y), hy41_nax_sig(g0.z), hy41_nax_sig(g0.w));
                    r1 *= float4(hy41_nax_sig(g1.x), hy41_nax_sig(g1.y), hy41_nax_sig(g1.z), hy41_nax_sig(g1.w));
                }
                *(device float4 *)(out + o0) = r0;
                *(device float4 *)(out + o1) = r1;
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (ushort nt = 0u; nt < 4u; ++nt) {
            uint dc0 = nt * 16u + fn;
            uint dc1 = 64u + dc0;
            if (fm < rows_v) {
                ulong o0 = (ulong(r_base + fm) * p.qh + qh) * 128ul + dc0;
                ulong o1 = (ulong(r_base + fm) * p.qh + qh) * 128ul + dc1;
                *(device float4 *)(out + o0) = float4(ct_o0[8u * nt + 0u], ct_o0[8u * nt + 1u], ct_o0[8u * nt + 2u], ct_o0[8u * nt + 3u]);
                *(device float4 *)(out + o1) = float4(ct_o1[8u * nt + 0u], ct_o1[8u * nt + 1u], ct_o1[8u * nt + 2u], ct_o1[8u * nt + 3u]);
            }
            if (fm1 < rows_v) {
                ulong o0 = (ulong(r_base + fm1) * p.qh + qh) * 128ul + dc0;
                ulong o1 = (ulong(r_base + fm1) * p.qh + qh) * 128ul + dc1;
                *(device float4 *)(out + o0) = float4(ct_o0[8u * nt + 4u], ct_o0[8u * nt + 5u], ct_o0[8u * nt + 6u], ct_o0[8u * nt + 7u]);
                *(device float4 *)(out + o1) = float4(ct_o1[8u * nt + 4u], ct_o1[8u * nt + 5u], ct_o1[8u * nt + 6u], ct_o1[8u * nt + 7u]);
            }
        }
        if (fn == 0u) {
            if (fm  < rows_v) *(device float2 *)(ml_buf + (ulong(r_base + fm)  * p.qh + qh) * 2ul) = float2(row_m0, row_l0);
            if (fm1 < rows_v) *(device float2 *)(ml_buf + (ulong(r_base + fm1) * p.qh + qh) * 2ul) = float2(row_m1, row_l1);
        }
    }
}

/* Non-Absorbed MLA BQ=32 x BK=32 NAX FlashAttention2 (D_qk=256 = nope192+pe64, D_v=256, e.g. GLM-4.7-Flash!)
 *   - Grid: [ceil_div(M, 32), qh, 1], Group: [128, 1, 1] (2 sg_m x 2 sg_d = BQ=32, 2x128 dims!)
 *   - TG SRAM: 16,384 B (16.0 KiB <= 16 KiB, 0 BC, 0 spills -> 2 TGs/core!)
 *   - Zero QK duplication: sg_d=0 computes d=0..127, sg_d=1 computes d=128..255 (K_nope[128..191]+K_rope[0..63])! */
union alignas(16) MlaD256Sh {
    half  KV_sh[2u][32u * 64u]; /* 8,192 B */
    float S_sh[2u][16u * 32u];  /* 4,096 B <= 8,192 B */
};
union alignas(16) MlaD256QP {
    half  Q_sh[4u][16u * 64u];  /* 8,192 B */
    struct {
        half  P_sh[2u][16u * 36u]; /* 2,304 B (0 BC!) */
        float fac_sh[2u][16u];     /*   128 B */
    } pf;
};

kernel void be_m5_mla_fa2_nonabs_d256_d256_nax(
    device const half *q_hm [[buffer(0)]],        /* [qh, M_pad, 256] F16 (0..191 nope, 192..255 rope) */
    device const half *k_nope [[buffer(1)]],      /* [qh, chunk_len, 192] F16 */
    device const half *v_mat [[buffer(2)]],       /* [qh, chunk_len, 256] F16 */
    device const uint8_t *lat_kv [[buffer(3)]],   /* [max_seq, row_bytes] (K_rope BF16 at +rope_off) */
    device const float *sinks [[buffer(4)]],      /* [qh] optional */
    device const float *gate [[buffer(5)]],       /* [M, qh*256] (mode=1) or [M, qh] (mode=2) */
    device float *out [[buffer(6)]],              /* [M, qh, 256] F32 */
    device float *ml_buf [[buffer(7)]],           /* [M, qh, 2] F32 (multi-chunk) */
    constant MlaNonAbsFa2P &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint q0 = tgid.x * 32u;
    const uint qh = tgid.y;
    if (q0 >= p.M || qh >= p.qh) return;

    const bool is_first = ((p.chunk_flags & 1u) != 0u);
    const bool is_last  = ((p.chunk_flags & 2u) != 0u);
    const uint q_end_tg = min(p.M, q0 + 32u);
    const uint q_max_pos = p.sp + q_end_tg - 1u;
    const uint q_min_pos = p.sp + q0;
    const uint win_lo = (p.win > 0u && (q_min_pos + 1u) > p.win) ? (q_min_pos + 1u - p.win) : 0u;
    const uint k_beg = max(win_lo, p.chunk_t0);
    const uint k_end = min(q_max_pos + 1u, p.chunk_t0 + p.chunk_len);
    if (!is_first && !is_last && k_beg >= k_end) return;

    threadgroup MlaD256Sh sh;
    threadgroup MlaD256QP qp;

    const uint sg_m = sg >> 1u;
    const uint sg_d = sg & 1u;
    const uint d_off = sg_d * 128u;
    const uint r_base = q0 + sg_m * 16u;
    const bool sg_active = (r_base < p.M);
    const uint rows_v = sg_active ? min(16u, p.M - r_base) : 1u;

    const short2 fc = mla_nax_frag_coord(lane);
    const uint fm = uint(fc.y), fn = uint(fc.x);
    const uint fm1 = fm + 8u;

    constexpr auto d_qk = matmul2d_descriptor(
        16, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_pv = matmul2d_descriptor(
        16, 64, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, metal::execution_simdgroup> op_qk;
    matmul2d<d_pv, metal::execution_simdgroup> op_pv;

    using a_ten = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
    using b_ten = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>;

    auto ct_s  = op_qk.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    auto ct_o0 = op_pv.template get_destination_cooperative_tensor<a_ten, b_ten, float>();
    auto ct_o1 = op_pv.template get_destination_cooperative_tensor<a_ten, b_ten, float>();

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc_log2 = p.sc * LOG2E;
    const bool has_sk = (p.has_sink != 0u);
    const float sink_l2 = has_sk ? (sinks[qh] * LOG2E) : -1e30f;

    float row_m0 = sink_l2, row_l0 = has_sk ? 1.0f : 0.0f;
    float row_m1 = sink_l2, row_l1 = has_sk ? 1.0f : 0.0f;

    if (is_first) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) { ct_o0[i] = 0.0f; ct_o1[i] = 0.0f; }
    } else if (sg_active) {
        if (sg_d == 0u) {
            if (fm < rows_v) {
                float2 ml0 = *(device const float2 *)(ml_buf + (ulong(r_base + fm) * p.qh + qh) * 2ul);
                row_m0 = ml0.x; row_l0 = ml0.y;
            }
            if (fm1 < rows_v) {
                float2 ml1 = *(device const float2 *)(ml_buf + (ulong(r_base + fm1) * p.qh + qh) * 2ul);
                row_m1 = ml1.x; row_l1 = ml1.y;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort nt = 0u; nt < 4u; ++nt) {
            uint dc0 = d_off + nt * 16u + fn;
            uint dc1 = dc0 + 64u;
            if (fm < rows_v) {
                float4 a0 = *(device const float4 *)(out + (ulong(r_base + fm) * p.qh + qh) * 256ul + dc0);
                float4 a1 = *(device const float4 *)(out + (ulong(r_base + fm) * p.qh + qh) * 256ul + dc1);
                ct_o0[8u * nt + 0u] = a0.x; ct_o0[8u * nt + 1u] = a0.y; ct_o0[8u * nt + 2u] = a0.z; ct_o0[8u * nt + 3u] = a0.w;
                ct_o1[8u * nt + 0u] = a1.x; ct_o1[8u * nt + 1u] = a1.y; ct_o1[8u * nt + 2u] = a1.z; ct_o1[8u * nt + 3u] = a1.w;
            } else {
                ct_o0[8u * nt + 0u] = 0.0f; ct_o0[8u * nt + 1u] = 0.0f; ct_o0[8u * nt + 2u] = 0.0f; ct_o0[8u * nt + 3u] = 0.0f;
                ct_o1[8u * nt + 0u] = 0.0f; ct_o1[8u * nt + 1u] = 0.0f; ct_o1[8u * nt + 2u] = 0.0f; ct_o1[8u * nt + 3u] = 0.0f;
            }
            if (fm1 < rows_v) {
                float4 b0 = *(device const float4 *)(out + (ulong(r_base + fm1) * p.qh + qh) * 256ul + dc0);
                float4 b1 = *(device const float4 *)(out + (ulong(r_base + fm1) * p.qh + qh) * 256ul + dc1);
                ct_o0[8u * nt + 4u] = b0.x; ct_o0[8u * nt + 5u] = b0.y; ct_o0[8u * nt + 6u] = b0.z; ct_o0[8u * nt + 7u] = b0.w;
                ct_o1[8u * nt + 4u] = b1.x; ct_o1[8u * nt + 5u] = b1.y; ct_o1[8u * nt + 6u] = b1.z; ct_o1[8u * nt + 7u] = b1.w;
            } else {
                ct_o0[8u * nt + 4u] = 0.0f; ct_o0[8u * nt + 5u] = 0.0f; ct_o0[8u * nt + 6u] = 0.0f; ct_o0[8u * nt + 7u] = 0.0f;
                ct_o1[8u * nt + 4u] = 0.0f; ct_o1[8u * nt + 5u] = 0.0f; ct_o1[8u * nt + 6u] = 0.0f; ct_o1[8u * nt + 7u] = 0.0f;
            }
        }
    }

    const uint qr_l = lane >> 1u;
    const uint qc_l = (lane & 1u) * 32u;
    const uint kv_half = tid >> 6u;
    const uint sub = tid & 63u;
    const uint kv_r = sub >> 1u;
    const uint kv_c32 = (sub & 1u) * 32u;
    const ulong q_sg_row_off = (ulong(qh) * p.M_pad + (sg_active ? (r_base + qr_l) : 0u)) * 256ul + d_off;
    const ulong kv_head_k_off = ulong(qh) * p.chunk_len * 192ul;
    const ulong kv_head_v_off = ulong(qh) * p.chunk_len * 256ul;
    const uint row_bytes = (p.lat_mode == 0u) ? ((p.kl + p.pe) * 2u) : (p.kl + p.pe * 2u);
    const uint rope_byte_off = (p.lat_mode == 0u) ? (p.kl * 2u) : p.kl;
    const uint qpos0 = p.sp + r_base + fm;
    const uint qpos1 = p.sp + r_base + fm1;
    const uint wlo0 = (p.win > 0u && (qpos0 + 1u) > p.win) ? (qpos0 + 1u - p.win) : 0u;
    const uint wlo1 = (p.win > 0u && (qpos1 + 1u) > p.win) ? (qpos1 + 1u - p.win) : 0u;
    const uint q_sg_min = p.sp + r_base;
    const uint q_sg_max = p.sp + r_base + rows_v - 1u;
    const uint wlo_sg_min = (p.win > 0u && (q_sg_min + 1u) > p.win) ? (q_sg_min + 1u - p.win) : 0u;
    const uint wlo_sg_max = (p.win > 0u && (q_sg_max + 1u) > p.win) ? (q_sg_max + 1u - p.win) : 0u;

    const uint rel_beg = (k_beg < k_end) ? (k_beg - p.chunk_t0) : 0u;
    const uint rel_end = (k_beg < k_end) ? (k_end - p.chunk_t0) : 0u;

    for (uint rel_k = rel_beg; rel_k < rel_end; rel_k += 32u) {
        const uint kb_pos = p.chunk_t0 + rel_k;
        const uint blk = min(32u, k_end - kb_pos);
        const uint kt = kb_pos + kv_r;
        const bool k_valid = (kv_r < blk);
        const bool sg_need = sg_active && (kb_pos <= q_sg_max) && (p.win == 0u || (kb_pos + blk) > wlo_sg_min);

        if (sg_need) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < 16u; ++i) ct_s[i] = 0.0f;
        }

        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 4u; ++step) {
            const uint is_pv = step >> 1u;
            const uint sub_p = step & 1u;
            if (is_pv == 0u) {
                threadgroup uint4 *kdst = reinterpret_cast<threadgroup uint4 *>(&sh.KV_sh[kv_half][kv_r * 64u + kv_c32]);
                if (k_valid) {
                    if (kv_half == 0u || sub_p == 0u) {
                        uint col_k = kv_half * 128u + sub_p * 64u + kv_c32;
                        const device uint4 *ksrc = reinterpret_cast<const device uint4 *>(
                            k_nope + kv_head_k_off + ulong(rel_k + kv_r) * 192ul + col_k);
                        kdst[0] = ksrc[0]; kdst[1] = ksrc[1]; kdst[2] = ksrc[2]; kdst[3] = ksrc[3];
                    } else {
                        const device uint4 *rsrc = reinterpret_cast<const device uint4 *>(
                            lat_kv + ulong(kt) * row_bytes + rope_byte_off + kv_c32 * 2u);
                        threadgroup half4 *rdst = reinterpret_cast<threadgroup half4 *>(&sh.KV_sh[1][kv_r * 64u + kv_c32]);
                        #pragma clang loop unroll(full)
                        for (uint seg = 0u; seg < 4u; ++seg) {
                            uint4 rv = rsrc[seg];
                            rdst[seg * 2u + 0u] = half4(clamp(float4(
                                mla_nax_bf16_f(uint16_t(rv.x)), mla_nax_bf16_f(uint16_t(rv.x >> 16u)),
                                mla_nax_bf16_f(uint16_t(rv.y)), mla_nax_bf16_f(uint16_t(rv.y >> 16u))), -65504.0f, 65504.0f));
                            rdst[seg * 2u + 1u] = half4(clamp(float4(
                                mla_nax_bf16_f(uint16_t(rv.z)), mla_nax_bf16_f(uint16_t(rv.z >> 16u)),
                                mla_nax_bf16_f(uint16_t(rv.w)), mla_nax_bf16_f(uint16_t(rv.w >> 16u))), -65504.0f, 65504.0f));
                        }
                    }
                } else {
                    kdst[0] = uint4(0u); kdst[1] = uint4(0u); kdst[2] = uint4(0u); kdst[3] = uint4(0u);
                }
                if (sg_need) {
                    threadgroup uint4 *qdst = reinterpret_cast<threadgroup uint4 *>(&qp.Q_sh[sg][qr_l * 64u + qc_l]);
                    const device uint4 *qsrc = reinterpret_cast<const device uint4 *>(
                        q_hm + q_sg_row_off + sub_p * 64u + qc_l);
                    qdst[0] = qsrc[0]; qdst[1] = qsrc[1]; qdst[2] = qsrc[2]; qdst[3] = qsrc[3];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                if (sub_p == 0u) {
                    if (sg_need && sg_d == 1u) {
                        #pragma clang loop unroll(full)
                        for (uint e = 0u; e < 16u; ++e) sh.S_sh[sg_m][e * 32u + lane] = ct_s[e];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float fac0 = 1.0f, fac1 = 1.0f;
                    if (sg_need && sg_d == 0u) {
                        const bool all_in = (rows_v == 16u) && (blk == 32u) &&
                                            (kb_pos + 31u <= q_sg_min) &&
                                            (p.win == 0u || kb_pos >= wlo_sg_max);
                        const bool v0 = (fm < rows_v), v1 = (fm1 < rows_v);
                        float mx0 = row_m0, mx1 = row_m1;
                        if (all_in) {
                            #pragma clang loop unroll(full)
                            for (uint e = 0u; e < 16u; ++e) {
                                float sv = (ct_s[e] + sh.S_sh[sg_m][e * 32u + lane]) * sc_log2;
                                ct_s[e] = sv;
                                if ((e & 4u) != 0u) mx1 = max(mx1, sv); else mx0 = max(mx0, sv);
                            }
                        } else {
                            #pragma clang loop unroll(full)
                            for (uint e = 0u; e < 16u; ++e) {
                                float sv = ct_s[e] + sh.S_sh[sg_m][e * 32u + lane];
                                bool is_r1 = ((e & 4u) != 0u);
                                uint kc = ((e >= 8u) ? 16u : 0u) + fn + (e & 3u);
                                uint tk = kb_pos + kc;
                                bool ok = (kc < blk) && (is_r1 ? (v1 && tk >= wlo1 && tk <= qpos1) : (v0 && tk >= wlo0 && tk <= qpos0));
                                sv = ok ? (sv * sc_log2) : -1e30f;
                                ct_s[e] = sv;
                                if (is_r1) mx1 = max(mx1, sv); else mx0 = max(mx0, sv);
                            }
                        }
                        mx0 = max(mx0, simd_shuffle_xor(mx0, ushort(1))); mx0 = max(mx0, simd_shuffle_xor(mx0, ushort(8)));
                        mx1 = max(mx1, simd_shuffle_xor(mx1, ushort(1))); mx1 = max(mx1, simd_shuffle_xor(mx1, ushort(8)));
                        fac0 = (row_l0 == 0.0f || mx0 <= -1e29f) ? 0.0f : fast::exp2(row_m0 - mx0);
                        fac1 = (row_l1 == 0.0f || mx1 <= -1e29f) ? 0.0f : fast::exp2(row_m1 - mx1);
                        row_m0 = mx0; row_m1 = mx1;
                        float sum0 = 0.0f, sum1 = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint e = 0u; e < 16u; ++e) {
                            bool is_r1 = ((e & 4u) != 0u);
                            float sv = ct_s[e];
                            float pv = (sv <= -1e29f) ? 0.0f : fast::exp2(sv - (is_r1 ? mx1 : mx0));
                            uint kc = ((e >= 8u) ? 16u : 0u) + fn + (e & 3u);
                            uint lr = is_r1 ? fm1 : fm;
                            qp.pf.P_sh[sg_m][lr * 36u + kc] = half(pv);
                            if (is_r1) sum1 += pv; else sum0 += pv;
                        }
                        sum0 += simd_shuffle_xor(sum0, ushort(1)); sum0 += simd_shuffle_xor(sum0, ushort(8));
                        sum1 += simd_shuffle_xor(sum1, ushort(1)); sum1 += simd_shuffle_xor(sum1, ushort(8));
                        row_l0 = fma(row_l0, fac0, sum0); row_l1 = fma(row_l1, fac1, sum1);
                        if (fn == 0u) { qp.pf.fac_sh[sg_m][fm] = fac0; qp.pf.fac_sh[sg_m][fm1] = fac1; }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg_need) {
                        if (sg_d == 1u) { fac0 = qp.pf.fac_sh[sg_m][fm]; fac1 = qp.pf.fac_sh[sg_m][fm1]; }
                        if (fac0 != 1.0f || fac1 != 1.0f) {
                            #pragma clang loop unroll(full)
                            for (ushort nt = 0u; nt < 4u; ++nt) {
                                #pragma clang loop unroll(full)
                                for (ushort c = 0u; c < 4u; ++c) {
                                    ct_o0[8u * nt + c]      *= fac0; ct_o1[8u * nt + c]      *= fac0;
                                    ct_o0[8u * nt + 4u + c] *= fac1; ct_o1[8u * nt + 4u + c] *= fac1;
                                }
                            }
                        }
                    }
                }
                threadgroup uint4 *vdst = reinterpret_cast<threadgroup uint4 *>(&sh.KV_sh[kv_half][kv_r * 64u + kv_c32]);
                if (k_valid) {
                    uint col_v = kv_half * 128u + sub_p * 64u + kv_c32;
                    const device uint4 *vsrc = reinterpret_cast<const device uint4 *>(
                        v_mat + kv_head_v_off + ulong(rel_k + kv_r) * 256ul + col_v);
                    vdst[0] = vsrc[0]; vdst[1] = vsrc[1]; vdst[2] = vsrc[2]; vdst[3] = vsrc[3];
                } else {
                    vdst[0] = uint4(0u); vdst[1] = uint4(0u); vdst[2] = uint4(0u); vdst[3] = uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (sg_need) {
                threadgroup half *pA = (is_pv == 0u) ? (&qp.Q_sh[sg][0]) : (&qp.pf.P_sh[sg_m][0]);
                int stA = (is_pv == 0u) ? 64 : 36;
                a_ten tA(pA, extents<int, 64, 16>(), array<int, 2>{1, stA});
                b_ten tB(&sh.KV_sh[sg_d][0], extents<int, 64, 32>());
                if (is_pv == 0u)      op_qk.run(tA, tB, ct_s);
                else if (sub_p == 0u) op_pv.run(tA, tB, ct_o0);
                else                  op_pv.run(tA, tB, ct_o1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (is_last) {
        if (sg_active && sg_d == 0u && fn == 0u) {
            qp.pf.fac_sh[sg_m][fm]  = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
            qp.pf.fac_sh[sg_m][fm1] = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg_active) return;
        const float inv0 = qp.pf.fac_sh[sg_m][fm];
        const float inv1 = qp.pf.fac_sh[sg_m][fm1];
        const float hg0 = (p.gate_mode == 2u && fm  < rows_v) ? hy41_nax_sig(gate[ulong(r_base + fm)  * p.qh + qh]) : 1.0f;
        const float hg1 = (p.gate_mode == 2u && fm1 < rows_v) ? hy41_nax_sig(gate[ulong(r_base + fm1) * p.qh + qh]) : 1.0f;
        const float s0 = inv0 * hg0;
        const float s1 = inv1 * hg1;
        #pragma clang loop unroll(full)
        for (ushort nt = 0u; nt < 4u; ++nt) {
            uint dc0 = d_off + nt * 16u + fn;
            uint dc1 = dc0 + 64u;
            if (fm < rows_v) {
                ulong o0 = (ulong(r_base + fm) * p.qh + qh) * 256ul + dc0;
                ulong o1 = (ulong(r_base + fm) * p.qh + qh) * 256ul + dc1;
                float4 r0(ct_o0[8u * nt + 0u] * s0, ct_o0[8u * nt + 1u] * s0, ct_o0[8u * nt + 2u] * s0, ct_o0[8u * nt + 3u] * s0);
                float4 r1(ct_o1[8u * nt + 0u] * s0, ct_o1[8u * nt + 1u] * s0, ct_o1[8u * nt + 2u] * s0, ct_o1[8u * nt + 3u] * s0);
                if (p.gate_mode == 1u) {
                    float4 g0 = *(device const float4 *)(gate + o0);
                    float4 g1 = *(device const float4 *)(gate + o1);
                    r0 *= float4(hy41_nax_sig(g0.x), hy41_nax_sig(g0.y), hy41_nax_sig(g0.z), hy41_nax_sig(g0.w));
                    r1 *= float4(hy41_nax_sig(g1.x), hy41_nax_sig(g1.y), hy41_nax_sig(g1.z), hy41_nax_sig(g1.w));
                }
                *(device float4 *)(out + o0) = r0;
                *(device float4 *)(out + o1) = r1;
            }
            if (fm1 < rows_v) {
                ulong o0 = (ulong(r_base + fm1) * p.qh + qh) * 256ul + dc0;
                ulong o1 = (ulong(r_base + fm1) * p.qh + qh) * 256ul + dc1;
                float4 r0(ct_o0[8u * nt + 4u] * s1, ct_o0[8u * nt + 5u] * s1, ct_o0[8u * nt + 6u] * s1, ct_o0[8u * nt + 7u] * s1);
                float4 r1(ct_o1[8u * nt + 4u] * s1, ct_o1[8u * nt + 5u] * s1, ct_o1[8u * nt + 6u] * s1, ct_o1[8u * nt + 7u] * s1);
                if (p.gate_mode == 1u) {
                    float4 g0 = *(device const float4 *)(gate + o0);
                    float4 g1 = *(device const float4 *)(gate + o1);
                    r0 *= float4(hy41_nax_sig(g0.x), hy41_nax_sig(g0.y), hy41_nax_sig(g0.z), hy41_nax_sig(g0.w));
                    r1 *= float4(hy41_nax_sig(g1.x), hy41_nax_sig(g1.y), hy41_nax_sig(g1.z), hy41_nax_sig(g1.w));
                }
                *(device float4 *)(out + o0) = r0;
                *(device float4 *)(out + o1) = r1;
            }
        }
    } else {
        if (!sg_active) return;
        #pragma clang loop unroll(full)
        for (ushort nt = 0u; nt < 4u; ++nt) {
            uint dc0 = d_off + nt * 16u + fn;
            uint dc1 = dc0 + 64u;
            if (fm < rows_v) {
                ulong o0 = (ulong(r_base + fm) * p.qh + qh) * 256ul + dc0;
                ulong o1 = (ulong(r_base + fm) * p.qh + qh) * 256ul + dc1;
                *(device float4 *)(out + o0) = float4(ct_o0[8u * nt + 0u], ct_o0[8u * nt + 1u], ct_o0[8u * nt + 2u], ct_o0[8u * nt + 3u]);
                *(device float4 *)(out + o1) = float4(ct_o1[8u * nt + 0u], ct_o1[8u * nt + 1u], ct_o1[8u * nt + 2u], ct_o1[8u * nt + 3u]);
            }
            if (fm1 < rows_v) {
                ulong o0 = (ulong(r_base + fm1) * p.qh + qh) * 256ul + dc0;
                ulong o1 = (ulong(r_base + fm1) * p.qh + qh) * 256ul + dc1;
                *(device float4 *)(out + o0) = float4(ct_o0[8u * nt + 4u], ct_o0[8u * nt + 5u], ct_o0[8u * nt + 6u], ct_o0[8u * nt + 7u]);
                *(device float4 *)(out + o1) = float4(ct_o1[8u * nt + 4u], ct_o1[8u * nt + 5u], ct_o1[8u * nt + 6u], ct_o1[8u * nt + 7u]);
            }
        }
        if (sg_d == 0u && fn == 0u) {
            if (fm  < rows_v) *(device float2 *)(ml_buf + (ulong(r_base + fm)  * p.qh + qh) * 2ul) = float2(row_m0, row_l0);
            if (fm1 < rows_v) *(device float2 *)(ml_buf + (ulong(r_base + fm1) * p.qh + qh) * 2ul) = float2(row_m1, row_l1);
        }
    }
}
)MSL";

/* True O(1) Online Baker-Renaming Suffix Automaton (BeBakerSam) for Universal Zero-Draft-Cost SpecDec */
struct BeBakerSam {
    struct State {
        int len = 0;
        int link = -1;
        int endpos = -1; /* rightmost occurrence index in token history */
        std::unordered_map<int32_t, int> next;
    };
    std::vector<State> st;
    int last = 0;
    uint32_t cur_depth = 5u;
    uint32_t ar_cooldown = 0u;
    uint32_t consec_zero = 0u;
    double ar_ms_ema = 0.0;

    BeBakerSam() { reset(); }
    void reset() {
        st.clear();
        st.reserve(4096);
        st.push_back(State{0, -1, -1, {}});
        last = 0;
        cur_depth = 5u;
        ar_cooldown = 0u;
        consec_zero = 0u;
    }
    void extend(int32_t tok, int pos) {
        int cur = (int)st.size();
        st.push_back(State{st[last].len + 1, 0, pos, {}});
        int p = last;
        while (p != -1 && st[p].next.find(tok) == st[p].next.end()) {
            st[p].next[tok] = cur;
            p = st[p].link;
        }
        if (p == -1) {
            st[cur].link = 0;
        } else {
            int q = st[p].next[tok];
            if (st[p].len + 1 == st[q].len) {
                st[cur].link = q;
            } else {
                int clone = (int)st.size();
                st.push_back(State{st[p].len + 1, st[q].link, st[q].endpos, st[q].next});
                while (p != -1) {
                    auto it = st[p].next.find(tok);
                    if (it == st[p].next.end() || it->second != q) break;
                    it->second = clone;
                    p = st[p].link;
                }
                st[q].link = st[cur].link = clone;
            }
        }
        /* Propagate freshest endpos up the suffix link chain (bounded O(log N) amortized) */
        for (int u = st[cur].link; u > 0; u = st[u].link) {
            if (st[u].endpos == pos) break;
            st[u].endpos = pos;
        }
        last = cur;
    }
    uint32_t propose(const std::vector<int32_t>& hist, uint32_t max_k, uint32_t forced_k, std::vector<int32_t>& out) {
        out.clear();
        if (hist.size() < 4u || max_k == 0u) return 0u;
        if (forced_k == 0u && ar_cooldown > 0u) { --ar_cooldown; return 0u; }
        /* Match longest proper suffix of hist[0..n-1] that occurred strictly before n-1 */
        const int n = (int)hist.size();
        const int look = std::min(n - 1, 16);
        int best_ep = -1, best_len = 0;
        for (int start = n - look; start < n - 1; ++start) {
            int u = 0, matched = 0;
            for (int j = start; j < n; ++j) {
                auto it = st[u].next.find(hist[j]);
                if (it == st[u].next.end()) { u = -1; break; }
                u = it->second;
                ++matched;
            }
            if (u > 0 && matched >= 2) {
                /* Walk suffix links to find a strictly earlier occurrence */
                int v = u;
                while (v > 0 && st[v].endpos >= n - 1) v = st[v].link;
                /* Or use direct suffix scan if cloned state updated to n-1 */
                if (v > 0 && st[v].endpos >= 0 && st[v].endpos + 1 < n) {
                    best_ep = st[v].endpos;
                    best_len = st[v].len;
                    break;
                }
            }
        }
        /* Fast exact tail fallback on last 4096 tokens if SAM endpos shadowed by current tip */
        if (best_ep < 0) {
            int lim = std::max(2, n - 4096);
            int32_t c0 = hist[n - 1], c1 = hist[n - 2], c2 = hist[n - 3];
            for (int i = n - 2; i >= lim; --i) {
                if (hist[i] == c0 && hist[i - 1] == c1) {
                    if (hist[i - 2] == c2) { best_ep = i; best_len = 3; break; }
                    if (best_ep < 0) { best_ep = i; best_len = 2; }
                }
            }
        }
        if (best_ep < 0 || (best_len < 3 && consec_zero >= 2u && forced_k == 0u)) return 0u;
        uint32_t want = (forced_k > 0u) ? std::min(forced_k, max_k) : std::min(cur_depth, max_k);
        uint32_t avail = (uint32_t)std::max(0, (n - 1) - (best_ep + 1));
        uint32_t k = std::min(want, avail);
        for (uint32_t j = 0u; j < k; ++j) out.push_back(hist[(size_t)best_ep + 1u + j]);
        return k;
    }
    void observe_ar(double ms) {
        if (ms > 0.0) ar_ms_ema = (ar_ms_ema <= 0.0) ? ms : (0.75 * ar_ms_ema + 0.25 * ms);
    }
    void observe_spec(uint32_t k_draft, uint32_t acc, double verify_ms) {
        double ms_tok = verify_ms / (double)(1u + acc);
        if (acc == k_draft && cur_depth < 12u) { cur_depth = std::min(12u, cur_depth + 2u); consec_zero = 0u; }
        else if (acc == 0u) {
            ++consec_zero;
            if (cur_depth > 2u) --cur_depth;
            if (consec_zero >= 3u) { ar_cooldown = 4u; consec_zero = 0u; }
        } else {
            consec_zero = 0u;
            if (ar_ms_ema > 0.0 && ms_tok > ar_ms_ema * 1.10 && cur_depth > 2u) --cur_depth;
            else if (acc + 1u >= k_draft && cur_depth < 10u) ++cur_depth;
        }
    }
};

struct MetalFrontierEngine {
    id<MTLComputePipelineState> p_rope_pe_ext = nil;
    id<MTLComputePipelineState> p_mla_lat_append = nil;
    id<MTLComputePipelineState> p_mla_lat_append_quant = nil;
    id<MTLComputePipelineState> p_mla_absorb_q = nil;
    id<MTLComputePipelineState> p_mla_absorb_q_m8 = nil;
    id<MTLComputePipelineState> p_mla_sdpa_part = nil;
    id<MTLComputePipelineState> p_mla_sdpa_fast512 = nil;
    id<MTLComputePipelineState> p_mla_mqa16 = nil;
    id<MTLComputePipelineState> p_mla_sdpa_merge = nil;
    id<MTLComputePipelineState> p_mla_proj_v = nil;
    id<MTLComputePipelineState> p_mla_proj_v_m8 = nil;
    id<MTLComputePipelineState> p_mla_absorb_q_h8x8 = nil;
    id<MTLComputePipelineState> p_mla_flash_pf_h8x8 = nil;
    id<MTLComputePipelineState> p_mla_flash_pf_mqa = nil;
    id<MTLComputePipelineState> p_mla_proj_v_h8x8 = nil;
    id<MTLComputePipelineState> p_kda_conv = nil;
    id<MTLComputePipelineState> p_kda_recur = nil;
    id<MTLComputePipelineState> p_kda_onorm = nil;
    id<MTLComputePipelineState> p_kda_wy64_tri = nil;
    id<MTLComputePipelineState> p_kda_wy64_fsub = nil;
    id<MTLComputePipelineState> p_kda_wy64_recur = nil;
    id<MTLComputePipelineState> p_moe_topk_fr = nil;
    id<MTLComputePipelineState> p_moe_dn_jt_rot = nil;
    id<MTLComputePipelineState> p_moe_dn_jt = nil;
    id<MTLComputePipelineState> p_ihc_col = nil;
    id<MTLComputePipelineState> p_ihc_inj = nil;
    id<MTLComputePipelineState> p_hy41_ihc_col = nil;
    id<MTLComputePipelineState> p_hy41_ihc_inj = nil;
    id<MTLComputePipelineState> p_hy41_ihc_sk_proj = nil;
    id<MTLComputePipelineState> p_hy41_ihc_sk_fin = nil;
    id<MTLComputePipelineState> p_hy41_ihc_super_m = nil;
    id<MTLComputePipelineState> p_hy41_moe_sort_ind = nil;
    id<MTLComputePipelineState> p_hy41_moe_nvfp4_gu_v = nil;
    id<MTLComputePipelineState> p_hy41_moe_nvfp4_dn_v = nil;
    id<MTLComputePipelineState> p_hy41_moe_nvfp4_off_gu_v = nil;
    id<MTLComputePipelineState> p_hy41_moe_nvfp4_off_dn_v = nil;
    id<MTLComputePipelineState> p_hy41_moe_nvfp4_off_gu_chunk = nil;
    id<MTLComputePipelineState> p_hy41_moe_nvfp4_off_dn_chunk = nil;
    id<MTLComputePipelineState> p_m3_hy41_moe_gu_nvfp4 = nil;
    id<MTLComputePipelineState> p_m3_hy41_moe_dn_nvfp4 = nil;
    id<MTLComputePipelineState> p_m3_hy41_moe_gu_nvfp4_off = nil;
    id<MTLComputePipelineState> p_m3_hy41_moe_dn_nvfp4_off = nil;
    id<MTLComputePipelineState> p_m5_hy41_moe_gu_nvfp4 = nil;
    id<MTLComputePipelineState> p_m5_hy41_moe_dn_nvfp4 = nil;
    id<MTLComputePipelineState> p_m5_hy41_moe_gu_nvfp4_off = nil;
    id<MTLComputePipelineState> p_m5_hy41_moe_dn_nvfp4_off = nil;
    id<MTLComputePipelineState> p_mla_q_pack_hm_f16 = nil;
    id<MTLComputePipelineState> p_mla_expand_k_nax = nil;
    id<MTLComputePipelineState> p_mla_expand_v_nax = nil;
    id<MTLComputePipelineState> p_mla_fa2_nonabs_d192_d128_nax = nil;
    id<MTLComputePipelineState> p_mla_fa2_nonabs_d256_d256_nax = nil;
    id<MTLComputePipelineState> p_hy41_bf16_verify_m8 = nil;
    id<MTLComputePipelineState> p_hy41_dsa_pool = nil;
    id<MTLComputePipelineState> p_hy41_dsa_score = nil;
    id<MTLComputePipelineState> p_hy41_dsa_topk = nil;
    id<MTLComputePipelineState> p_hy41_mla_sp_mqa16 = nil;
    id<MTLComputePipelineState> p_gemv_jh2_fast = nil;
    id<MTLComputePipelineState> p_fgu_jh2_fast = nil;

    bool init(id<MTLDevice> dev, BeMetalAotLibraryCache *aot_cache = nullptr, bool has_m5_nax = false) {
        if (!dev) return false;
        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        std::unique_ptr<BeMetalAotLibraryCache> local_aot;
        if (!aot_cache && !force_jit) {
            local_aot = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        BeMetalAotLibraryCache *eff_aot = aot_cache ? aot_cache : local_aot.get();

        NSError *err = nil;
        id<MTLLibrary> lib = nil;
        if (eff_aot) {
            BeMetalLoadOptions lo;
            lo.want_nax = false;
            lo.fast_math = true;
            lo.force_jit = force_jit;
            lo.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo.aot_dir = alt_aot;
            lib = eff_aot->load_library("mla_frontier", kMetalFrontierMSL, std::strlen(kMetalFrontierMSL), lo, nullptr, &err);
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalFrontierMSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) {
            fprintf(stderr, "kMetalFrontierMSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char *nm) -> id<MTLComputePipelineState> {
            if (eff_aot) return eff_aot->get_pso("mla_frontier", lib, nm, false);
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing Frontier fn: %s\n", nm); return nil; }
            return [dev newComputePipelineStateWithFunction:fn error:nil];
        };
        p_rope_pe_ext    = mk("be_m_rope_pe_ext");
        p_mla_lat_append = mk("be_m_mla_latent_append_bf16");
        p_mla_lat_append_quant = mk("be_m_mla_latent_append_quant");
        p_mla_absorb_q   = mk("be_m_mla_absorb_q_nope");
        p_mla_absorb_q_m8 = mk("be_m_mla_absorb_q_nope_m8");
        p_mla_sdpa_part    = mk("be_m_mla_absorbed_sdpa_part");
        p_mla_sdpa_fast512 = mk("be_m_mla_absorbed_sdpa_fast512");
        p_mla_mqa16 = mk("be_m5_mla_mqa16_splitkv_fast512");
        p_mla_sdpa_merge   = mk("be_m_mla_absorbed_sdpa_merge");
        p_mla_proj_v     = mk("be_m_mla_project_v");
        p_mla_proj_v_m8  = mk("be_m_mla_project_v_m8");
        p_mla_absorb_q_h8x8 = mk("be_m3_mla_absorb_q_h8x8");
        p_mla_flash_pf_h8x8 = mk("be_m3_mla_flash_prefill_h8x8");
        p_mla_flash_pf_mqa = mk("be_m5_mla_flash_prefill_mqa16");
        p_mla_proj_v_h8x8   = mk("be_m3_mla_project_v_h8x8");
        p_kda_conv       = mk("be_m_kda_conv1d_silu");
        p_kda_recur      = mk("be_m_kda_recur_step");
        p_kda_onorm      = mk("be_m_kda_onorm_gate");
        p_kda_wy64_tri   = mk("be_m_kda_wy64_pairwise_tri");
        p_kda_wy64_fsub  = mk("be_m_kda_wy64_forward_sub");
        p_kda_wy64_recur = mk("be_m_kda_wy64_recur");
        p_moe_topk_fr    = mk("be_m_moe_topk_frontier");
        p_moe_dn_jt_rot  = mk("be_m_moe_dn_jt_rot");
        p_moe_dn_jt      = mk("be_m_moe_dn_jt");
        p_ihc_col        = mk("be_m_ihc_collapse_4s");
        p_ihc_inj        = mk("be_m_ihc_inject_mix_4s");
        p_hy41_ihc_col   = mk("be_m_hy41_ihc_collapse_norm");
        p_hy41_ihc_inj   = mk("be_m_hy41_ihc_inject");
        p_hy41_ihc_sk_proj    = mk("be_m_hy41_ihc_sk_proj");
        p_hy41_ihc_sk_fin     = mk("be_m_hy41_ihc_sk_finish");
        p_hy41_ihc_super_m    = mk("be_m_hy41_ihc_super_m");
        p_hy41_moe_sort_ind   = mk("be_m_hy41_moe_sort_indirect");
        p_hy41_moe_nvfp4_gu_v = mk("be_m_hy41_moe_nvfp4_gu_v");
        p_hy41_moe_nvfp4_dn_v = mk("be_m_hy41_moe_nvfp4_dn_v");
        p_hy41_moe_nvfp4_off_gu_v = mk("be_m_hy41_moe_nvfp4_off_gu_v");
        p_hy41_moe_nvfp4_off_dn_v = mk("be_m_hy41_moe_nvfp4_off_dn_v");
        p_hy41_moe_nvfp4_off_gu_chunk = mk("be_m_hy41_moe_nvfp4_off_gu_chunk");
        p_hy41_moe_nvfp4_off_dn_chunk = mk("be_m_hy41_moe_nvfp4_off_dn_chunk");
        p_m3_hy41_moe_gu_nvfp4 = mk("be_m3_hy41_moe_gu_nvfp4_h8x8");
        p_m3_hy41_moe_dn_nvfp4 = mk("be_m3_hy41_moe_dn_nvfp4_h8x8");
        p_m3_hy41_moe_gu_nvfp4_off = mk("be_m3_hy41_moe_gu_nvfp4_off_h8x8");
        p_m3_hy41_moe_dn_nvfp4_off = mk("be_m3_hy41_moe_dn_nvfp4_off_h8x8");
        p_hy41_bf16_verify_m8  = mk("be_m_hy41_bf16_verify_m8");
        p_hy41_dsa_pool        = mk("be_m_hy41_dsa_pool_group4");
        p_hy41_dsa_score       = mk("be_m_hy41_dsa_score_groups");
        p_hy41_dsa_topk        = mk("be_m_hy41_dsa_topk512");
        p_hy41_mla_sp_mqa16    = mk("be_m_hy41_mla_sparse_mqa16");
        p_gemv_jh2_fast  = mk("be_m_gemv_jangh2_fast");
        p_fgu_jh2_fast   = mk("be_m_fgu_jangh2_fast");

        if (has_m5_nax) {
            NSError *e4 = nil;
            id<MTLLibrary> lib4 = nil;
            if (eff_aot) {
                BeMetalLoadOptions lo4;
                lo4.want_nax = true;
                lo4.fast_math = true;
                lo4.force_jit = force_jit;
                lo4.background_aot_compile = !force_jit;
                if (alt_aot && alt_aot[0]) lo4.aot_dir = alt_aot;
                lib4 = eff_aot->load_library("mla_frontier", kMetalHy41NaxMSL, std::strlen(kMetalHy41NaxMSL), lo4, nullptr, &e4);
            }
            if (!lib4) {
                MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
                opt4.languageVersion = (MTLLanguageVersion)((4u << 16u) | 0u);
                lib4 = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalHy41NaxMSL]
                                         options:opt4
                                           error:&e4];
            }
            if (lib4) {
                auto mk4 = [&](const char *nm) -> id<MTLComputePipelineState> {
                    if (eff_aot) return eff_aot->get_pso("mla_frontier", lib4, nm, true);
                    id<MTLFunction> fn = [lib4 newFunctionWithName:[NSString stringWithUTF8String:nm]];
                    return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
                };
                p_m5_hy41_moe_gu_nvfp4 = mk4("be_m5_hy41_moe_gu_nvfp4_bm64");
                p_m5_hy41_moe_dn_nvfp4 = mk4("be_m5_hy41_moe_dn_nvfp4_bm64");
                p_m5_hy41_moe_gu_nvfp4_off = mk4("be_m5_hy41_moe_gu_nvfp4_off_bm64");
                p_m5_hy41_moe_dn_nvfp4_off = mk4("be_m5_hy41_moe_dn_nvfp4_off_bm64");
                p_mla_q_pack_hm_f16 = mk4("be_m5_mla_q_pack_hm_f16");
                p_mla_expand_k_nax = mk4("be_m5_mla_expand_k_nax");
                p_mla_expand_v_nax = mk4("be_m5_mla_expand_v_nax");
                p_mla_fa2_nonabs_d192_d128_nax = mk4("be_m5_mla_fa2_nonabs_d192_d128_nax");
                p_mla_fa2_nonabs_d256_d256_nax = mk4("be_m5_mla_fa2_nonabs_d256_d256_nax");
            } else if (e4) {
                fprintf(stderr, "kMetalHy41NaxMSL compile warn: %s\n", [[e4 localizedDescription] UTF8String]);
            }
        }
        if (local_aot && !force_jit) (void)local_aot->save_archives();
        return (p_mla_sdpa_part && p_kda_recur && p_moe_topk_fr && p_moe_dn_jt && p_hy41_ihc_col && p_gemv_jh2_fast);
    }

    /* 4-Stream Sinkhorn mHC Collapse & Inject-Mix Dispatch Helpers (`be_m_ihc_{collapse,inject_mix}_4s`) */
    bool encode_ihc_collapse_4s(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> hc_buf, id<MTLBuffer> hc_pre, id<MTLBuffer> out_buf,
        uint32_t M, uint32_t H, uint32_t hc = 4u, float eps = 1e-6f) const
    {
        if (!enc || !p_ihc_col || !hc_buf || !hc_pre || !out_buf || M == 0u || H == 0u) return false;
        struct { uint32_t M, H, hc, iters; float mag, eps; } p = { M, H, hc, 0u, 1.0f, eps };
        [enc setComputePipelineState:p_ihc_col];
        [enc setBuffer:hc_buf offset:0 atIndex:0];
        [enc setBuffer:hc_pre offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    bool encode_ihc_inject_mix_4s(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> hc_buf, id<MTLBuffer> y_sub, id<MTLBuffer> h_res, id<MTLBuffer> h_post,
        uint32_t M, uint32_t H, uint32_t hc = 4u, float eps = 1e-6f) const
    {
        if (!enc || !p_ihc_inj || !hc_buf || !y_sub || !h_res || !h_post || M == 0u || H == 0u) return false;
        struct { uint32_t M, H, hc, iters; float mag, eps; } p = { M, H, hc, 0u, 1.0f, eps };
        [enc setComputePipelineState:p_ihc_inj];
        [enc setBuffer:hc_buf offset:0 atIndex:0];
        [enc setBuffer:y_sub offset:0 atIndex:1];
        [enc setBuffer:h_res offset:0 atIndex:2];
        [enc setBuffer:h_post offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }
};

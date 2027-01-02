/*
 * metal_dflash2.h — Native Apple Silicon Metal 5-Layer DFlash2 Block-Diffusion Speculative Drafter
 *                   (Multi-Layer Target Hidden-State Tap Capture, Grouped Dynamic Conv,
 *                    Non-Causal SWA-2048 Circular Ring GQA Attention, Row-Indexed Active-Vocab
 *                    Draft LM-Head, 256-Rank Markov Candidate Selector, & Rule-0 Adaptive Controller).
 *
 * Strictly preserves 0-ULP greedy parity (`AR == SpecDec`, `diff == -1`) via full-vocab target verify.
 * Works across BOTH Apple M5 (Metal 4 NAX) and Apple M1-M4 (Metal 3).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <string>
#include <unordered_map>
#include <vector>

static const char* kMetalDFlash2MSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float df2_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline uint16_t df2_f32_to_bf16_rn(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16u) | 0x0040u);
    uint rb = 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t((u + rb) >> 16u);
}
inline float df2_round_bf16(float f) { return df2_bf16(df2_f32_to_bf16_rn(f)); }
inline float df2_fp16(uint16_t u) { return float(as_type<half>(u)); }

struct Df2TapP { uint M; uint H; uint tap_idx; uint n_taps; };
kernel void be_m_df2_capture_tap(
    device const float *src [[buffer(0)]],
    device float *taps [[buffer(1)]],
    constant Df2TapP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    ulong tot = ulong(p.M) * p.H;
    if (ulong(idx) >= tot) return;
    uint row = idx / p.H;
    uint col = idx - row * p.H;
    taps[ulong(row) * (p.n_taps * p.H) + ulong(p.tap_idx) * p.H + col] = src[idx];
}

struct Df2ConvP { uint rows; uint H; uint taps; uint group_size; float eps; uint skip_row0; uint has_conv; };

/* Grouped Dynamic Conv side 0 (pre-sublayer) */
kernel void be_m_df2_conv0(
    device const float *x [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    device const uint16_t *base [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Df2ConvP &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint ch = gid.x, row = gid.y;
    if (ch >= p.H || row >= p.rows) return;
    uint groups = p.H / p.group_size;
    uint grp = ch / p.group_size;
    float acc = 0.0f;
    for (uint t = 0u; t < p.taps && t <= row; ++t) {
        float xv = x[ulong(row - t) * p.H + ch];
        float bv = df2_bf16(base[ulong(t) * p.H + ch]);
        float dv = delta[(ulong(row * 2u) * p.taps + t) * groups + grp];
        acc = fma(bv + dv, xv, acc);
    }
    out[ulong(row) * p.H + ch] = acc;
}

/* Fused Grouped Dynamic Conv side 1 (post-sublayer, BF16 training rounding) + Residual Add + Next RMSNorm */
kernel void be_m_df2_conv1_add_rms(
    device float *h [[buffer(0)]],
    device const float *y [[buffer(1)]],
    device const float *delta [[buffer(2)]],
    device const uint16_t *base [[buffer(3)]],
    device const float *next_w [[buffer(4)]],
    device float *next_x [[buffer(5)]],
    constant Df2ConvP &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float sm[8];
    device float *hr = h + ulong(row) * p.H;
    float sq_h = 0.0f;

    if (p.has_conv != 0u) {
        uint groups = p.H / p.group_size;
        for (uint ch = tid; ch < p.H; ch += 256u) {
            uint grp = ch / p.group_size;
            float acc = 0.0f;
            for (uint t = 0u; t < p.taps && t <= row; ++t) {
                float yv = y[ulong(row - t) * p.H + ch];
                float bv = df2_bf16(base[ulong(p.taps + t) * p.H + ch]);
                float dv = delta[(ulong(row * 2u + 1u) * p.taps + t) * groups + grp];
                acc = fma(bv + dv, yv, acc);
            }
            float ybf  = df2_round_bf16(acc);
            float hnew = df2_round_bf16(hr[ch] + ybf);
            hr[ch] = hnew;
            sq_h = fma(hnew, hnew, sq_h);
        }
    } else {
        device const float *yr = y + ulong(row) * p.H;
        for (uint ch = tid; ch < p.H; ch += 256u) {
            float hnew = df2_round_bf16(hr[ch] + yr[ch]);
            hr[ch] = hnew;
            sq_h = fma(hnew, hnew, sq_h);
        }
    }
    if (p.skip_row0 != 0u && row == 0u) return;

    float s = simd_sum(sq_h);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = metal::precise::rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_h = sm[0];
    uint out_row = (p.skip_row0 != 0u) ? (row - 1u) : row;
    device float *nr = next_x + ulong(out_row) * p.H;
    for (uint ch = tid; ch < p.H; ch += 256u) {
        nr[ch] = df2_round_bf16(hr[ch] * inv_h * next_w[ch]);
    }
}

struct Df2QkRopeP { uint M; uint qh; uint kvh; uint hd; uint kv_cap; uint start_pos; float eps; uint has_qn; uint has_kn; };
/* Fused Q/K RMSNorm + NeoX Half-Split RoPE + Circular Ring BF16 KV Write (qh==0 during commit_taps) */
kernel void be_m_df2_qknorm_rope_kv_ring(
    device float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *qn [[buffer(3)]],
    device const float *kn [[buffer(4)]],
    device const float *inv_freq [[buffer(5)]],
    device bfloat *k_cache [[buffer(6)]],
    device bfloat *v_cache [[buffer(7)]],
    constant Df2QkRopeP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h_idx = tgid.x, m = tgid.y;
    if (m >= p.M || h_idx >= p.qh + p.kvh) return;
    const uint hd = p.hd, half_d = hd >> 1u;
    const float pos_f = float(p.start_pos + m);
    threadgroup float s_vec[256];

    if (h_idx < p.qh) {
        ulong base = (ulong(m) * p.qh + h_idx) * hd;
        float sq = 0.0f;
        for (uint d = lane; d < hd; d += 32u) { float xv = q[base + d]; sq = fma(xv, xv, sq); }
        float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);
        for (uint d = lane; d < hd; d += 32u) {
            float xv = q[base + d];
            if (p.has_qn != 0u) xv *= inv * qn[d];
            s_vec[d] = xv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < half_d; i += 32u) {
            float ang = pos_f * inv_freq[i];
            float sv = sin(ang), cv = cos(ang);
            float x0 = s_vec[i], x1 = s_vec[i + half_d];
            q[base + i]          = x0 * cv - x1 * sv;
            q[base + i + half_d] = x1 * cv + x0 * sv;
        }
        return;
    }

    uint kh = h_idx - p.qh;
    ulong kbase = (ulong(m) * p.kvh + kh) * hd;
    float sq = 0.0f;
    for (uint d = lane; d < hd; d += 32u) { float kv = k[kbase + d]; sq = fma(kv, kv, sq); }
    float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);
    for (uint d = lane; d < hd; d += 32u) {
        float kv = k[kbase + d];
        if (p.has_kn != 0u) kv *= inv * kn[d];
        s_vec[d] = kv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint ring_slot = (p.start_pos + m) % p.kv_cap;
    ulong dst = (ulong(kh) * p.kv_cap + ring_slot) * hd;
    for (uint i = lane; i < half_d; i += 32u) {
        float ang = pos_f * inv_freq[i];
        float sv = sin(ang), cv = cos(ang);
        float x0 = s_vec[i], x1 = s_vec[i + half_d];
        k_cache[dst + i]          = bfloat(x0 * cv - x1 * sv);
        k_cache[dst + i + half_d] = bfloat(x1 * cv + x0 * sv);
        v_cache[dst + i]          = bfloat(v[kbase + i]);
        v_cache[dst + i + half_d] = bfloat(v[kbase + i + half_d]);
    }
}

/* 4-SG Vectorized bfloat4 Zero-Modulo Causal/Non-Causal SWA-2048 Circular Ring GQA Attention for DFlash2 (Grid (qh, M) x 128 threads, HD <= 256!) */
struct Df2AttnP { uint M; uint qh; uint kvh; uint hd; uint kv_cap; uint block_ctx_len; uint window; float scale; uint is_causal; };
kernel void be_m_df2_noncausal_attn(
    device const float *q [[buffer(0)]],
    device const bfloat *k_cache [[buffer(1)]],
    device const bfloat *v_cache [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Df2AttnP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x, row = tgid.y;
    if (qh >= p.qh || row >= p.M) return;
    const uint hd = p.hd;
    const uint kh = qh / (p.qh / p.kvh);
    const long bcl = long(p.block_ctx_len);
    const long k_hi = (p.is_causal != 0u) ? (bcl + long(row) + 1L) : (bcl + long(p.M));
    const long k_lo = (p.window > 0u)
        ? min((p.is_causal != 0u) ? (bcl + long(row)) : bcl, max(0L, bcl + long(row) + 1L - long(p.window)))
        : 0L;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    alignas(16) threadgroup float sm_o[4][256];

    ulong qbase = (ulong(row) * p.qh + qh) * hd;
    ulong kh_base = ulong(kh) * p.kv_cap * hd;
    const uint cap = p.kv_cap;
    const long kp_start = k_lo + long(sg);
    uint slot = (kp_start < k_hi) ? uint(ulong(kp_start) % ulong(cap)) : 0u;
    float m_max = -1e30f, l_sum = 0.0f;

    if (hd == 128u) {
        /* Fast vectorized bfloat4 path: 32 lanes x 4 = 128, ZERO inner-loop branches or 64-bit modulo! */
        float4 qv = ((device const float4 *)(q + qbase))[lane] * p.scale;
        float4 acc = float4(0.0f);
        for (long kp = kp_start; kp < k_hi; kp += 4L) {
            ulong kbase = kh_base + ulong(slot) * 128ul;
            float4 kv = float4(((device const bfloat4 *)(k_cache + kbase))[lane]);
            float4 vv = float4(((device const bfloat4 *)(v_cache + kbase))[lane]);
            float sc = simd_sum(dot(qv, kv));
            float nm = max(m_max, sc);
            float al = (m_max <= -1e29f) ? 0.0f : metal::precise::exp(m_max - nm);
            float be = metal::precise::exp(sc - nm);
            l_sum = fma(l_sum, al, be);
            acc = fma(acc, al, vv * be);
            m_max = nm;
            slot += 4u;
            if (slot >= cap) slot -= cap;
        }
        if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
        ((threadgroup float4 *)&sm_o[sg][0])[lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
            float w0 = (sm_m[0] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[0] - gm);
            float w1 = (sm_m[1] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[1] - gm);
            float w2 = (sm_m[2] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[2] - gm);
            float w3 = (sm_m[3] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[3] - gm);
            float gl = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
            float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            float4 vo = ((threadgroup float4 *)&sm_o[0][0])[lane] * w0
                      + ((threadgroup float4 *)&sm_o[1][0])[lane] * w1
                      + ((threadgroup float4 *)&sm_o[2][0])[lane] * w2
                      + ((threadgroup float4 *)&sm_o[3][0])[lane] * w3;
            ((device float4 *)(out + qbase))[lane] = vo * inv_l;
        }
        return;
    }

    float qv0 = (lane +   0u < hd) ? (q[qbase + lane +   0u] * p.scale) : 0.0f;
    float qv1 = (lane +  32u < hd) ? (q[qbase + lane +  32u] * p.scale) : 0.0f;
    float qv2 = (lane +  64u < hd) ? (q[qbase + lane +  64u] * p.scale) : 0.0f;
    float qv3 = (lane +  96u < hd) ? (q[qbase + lane +  96u] * p.scale) : 0.0f;
    float qv4 = (lane + 128u < hd) ? (q[qbase + lane + 128u] * p.scale) : 0.0f;
    float qv5 = (lane + 160u < hd) ? (q[qbase + lane + 160u] * p.scale) : 0.0f;
    float qv6 = (lane + 192u < hd) ? (q[qbase + lane + 192u] * p.scale) : 0.0f;
    float qv7 = (lane + 224u < hd) ? (q[qbase + lane + 224u] * p.scale) : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (long kp = kp_start; kp < k_hi; kp += 4L) {
        ulong kbase = kh_base + ulong(slot) * hd;
        float dot_v = 0.0f;
        if (lane +   0u < hd) dot_v = fma(qv0, float(k_cache[kbase + lane +   0u]), dot_v);
        if (lane +  32u < hd) dot_v = fma(qv1, float(k_cache[kbase + lane +  32u]), dot_v);
        if (lane +  64u < hd) dot_v = fma(qv2, float(k_cache[kbase + lane +  64u]), dot_v);
        if (lane +  96u < hd) dot_v = fma(qv3, float(k_cache[kbase + lane +  96u]), dot_v);
        if (lane + 128u < hd) dot_v = fma(qv4, float(k_cache[kbase + lane + 128u]), dot_v);
        if (lane + 160u < hd) dot_v = fma(qv5, float(k_cache[kbase + lane + 160u]), dot_v);
        if (lane + 192u < hd) dot_v = fma(qv6, float(k_cache[kbase + lane + 192u]), dot_v);
        if (lane + 224u < hd) dot_v = fma(qv7, float(k_cache[kbase + lane + 224u]), dot_v);
        float sc = simd_sum(dot_v);
        float nm = max(m_max, sc);
        float al = (m_max <= -1e29f) ? 0.0f : metal::precise::exp(m_max - nm);
        float be = metal::precise::exp(sc - nm);
        l_sum = l_sum * al + be;
        if (lane +   0u < hd) a0 = fma(be, float(v_cache[kbase + lane +   0u]), a0 * al);
        if (lane +  32u < hd) a1 = fma(be, float(v_cache[kbase + lane +  32u]), a1 * al);
        if (lane +  64u < hd) a2 = fma(be, float(v_cache[kbase + lane +  64u]), a2 * al);
        if (lane +  96u < hd) a3 = fma(be, float(v_cache[kbase + lane +  96u]), a3 * al);
        if (lane + 128u < hd) a4 = fma(be, float(v_cache[kbase + lane + 128u]), a4 * al);
        if (lane + 160u < hd) a5 = fma(be, float(v_cache[kbase + lane + 160u]), a5 * al);
        if (lane + 192u < hd) a6 = fma(be, float(v_cache[kbase + lane + 192u]), a6 * al);
        if (lane + 224u < hd) a7 = fma(be, float(v_cache[kbase + lane + 224u]), a7 * al);
        m_max = nm;
        slot += 4u;
        if (slot >= cap) slot -= cap;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (lane +   0u < hd) sm_o[sg][lane +   0u] = a0;
    if (lane +  32u < hd) sm_o[sg][lane +  32u] = a1;
    if (lane +  64u < hd) sm_o[sg][lane +  64u] = a2;
    if (lane +  96u < hd) sm_o[sg][lane +  96u] = a3;
    if (lane + 128u < hd) sm_o[sg][lane + 128u] = a4;
    if (lane + 160u < hd) sm_o[sg][lane + 160u] = a5;
    if (lane + 192u < hd) sm_o[sg][lane + 192u] = a6;
    if (lane + 224u < hd) sm_o[sg][lane + 224u] = a7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[0] - gm);
        float w1 = (sm_m[1] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[1] - gm);
        float w2 = (sm_m[2] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[2] - gm);
        float w3 = (sm_m[3] <= -1e29f) ? 0.0f : metal::precise::exp(sm_m[3] - gm);
        float gl = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ulong obase = (ulong(row) * p.qh + qh) * hd;
        for (uint d = lane; d < hd; d += 32u) {
            float v_out = w0 * sm_o[0][d] + w1 * sm_o[1][d] + w2 * sm_o[2][d] + w3 * sm_o[3][d];
            out[obase + d] = v_out * inv_l;
        }
    }
}

/* Zero-Barrier 0-B TG SRAM Unpack-Once 128-Bit Row-Indexed Active-Vocab Draft LM-Head (4 SGs/TG, M <= 16!) */
struct Df2IdxLmP { uint M; uint num_active; uint K; uint bits; uint gs; uint wpr; float out_mult; float softcap; uint col_off; uint col_stride; };

/* Wave 8B: Contiguous Q4/g64 Proposal-Only Active-Vocab Head via Pure-FP32 simdgroup_float8x8 (BM=8, BN=32, BK=32, 0 BC GOLD!) */
kernel void be_m_df2_q4_sg32_lm(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *logits [[buffer(4)]],
    constant Df2IdxLmP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sX[8 * 32];
    threadgroup float sW[32 * 36]; /* Stride 36 (+4 pad): 0 bank conflicts on transposed simdgroup_load, 5,632 B total TG! */
    uint n0 = tgid.x * 32u, m0 = tgid.y * 8u;
    if (n0 >= p.num_active || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0), gpr = p.K / p.gs;
    uint stride = (p.col_stride > 0u) ? p.col_stride : p.num_active;
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        {
            uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
            *(threadgroup float4 *)(sX + r * 32u + c4) =
                (r < mc) ? *(device const float4 *)(x + ulong(m0 + r) * p.K + k0 + c4) : float4(0.0f);
        }
        {
            uint lr = tid >> 1u, h16 = tid & 1u, gr = n0 + lr;
            threadgroup float4 *dw = (threadgroup float4 *)(sW + lr * 36u + h16 * 16u);
            if (gr < p.num_active) {
                uint g16 = (k0 >> 4u) + h16, g = (g16 << 4u) / p.gs;
                float sc = df2_bf16(s[ulong(gr) * gpr + g]), bi = df2_bf16(b[ulong(gr) * gpr + g]);
                uint2 wv = ((device const uint2 *)(w + ulong(gr) * p.wpr))[g16];
                dw[0] = fma(float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u)), sc, bi);
                dw[1] = fma(float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u)), sc, bi);
                dw[2] = fma(float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u)), sc, bi);
                dw[3] = fma(float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u)), sc, bi);
            } else {
                dw[0] = 0.0f; dw[1] = 0.0f; dw[2] = 0.0f; dw[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 ma, mb0, mb1;
            simdgroup_load(ma, sX + ks, 32u);
            simdgroup_load(mb0, sW + (sg * 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg * 16u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sOut = sW;
    simdgroup_store(acc0, sOut + sg * 16u, 32u);
    simdgroup_store(acc1, sOut + sg * 16u + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < mc * 32u; idx += 64u) {
        uint r = idx >> 5u, c = idx & 31u;
        if (n0 + c < p.num_active) {
            float v = sOut[idx] * p.out_mult;
            if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
            logits[ulong(m0 + r) * stride + p.col_off + n0 + c] = v;
        }
    }
}

kernel void be_m_df2_idx_lm_affine(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const int *active_rows [[buffer(3)]],
    device const float *x [[buffer(4)]],
    device float *logits [[buffer(5)]],
    constant Df2IdxLmP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint a_idx = tgid.x * 4u + sg;
    uint m0 = tgid.y * 8u;
    if (a_idx >= p.num_active || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0);
    uint stride = (p.col_stride > 0u) ? p.col_stride : p.num_active;
    uint v_row = uint(active_rows[p.col_off + a_idx]);
    uint gpr = p.K / p.gs;
    device const uint *wr = w + ulong(v_row) * p.wpr;
    device const uint16_t *sr = s + ulong(v_row) * gpr;
    device const uint16_t *br = b + ulong(v_row) * gpr;
    device const float *xb = x + ulong(m0) * p.K;
    uint k4 = p.K >> 2u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #define DF2_DOT16_ONE(M_OFF, ACC) do { \
        device const float4 *p4 = ((device const float4 *)xb) + ulong(M_OFF) * k4 + (ig << 2u); \
        float4 x0 = p4[0], x1 = p4[1], x2 = p4[2], x3 = p4[3]; \
        float4 s4 = (x0 + x1) + (x2 + x3); \
        float sx = (s4.x + s4.y) + (s4.z + s4.w); \
        float qx = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3); \
        (ACC) += fma(qx, sc, sx * bi); \
    } while (0)

    #define DF2_DOT16_M() do { \
        DF2_DOT16_ONE(0u, a0); \
        if (mc > 1u) DF2_DOT16_ONE(1u, a1); \
        if (mc > 2u) DF2_DOT16_ONE(2u, a2); \
        if (mc > 3u) DF2_DOT16_ONE(3u, a3); \
        if (mc > 4u) DF2_DOT16_ONE(4u, a4); \
        if (mc > 5u) DF2_DOT16_ONE(5u, a5); \
        if (mc > 6u) DF2_DOT16_ONE(6u, a6); \
        if (mc > 7u) DF2_DOT16_ONE(7u, a7); \
    } while (0)

    const bool fast16 = ((p.K & 15u) == 0u) && ((p.gs & 15u) == 0u);
    if (p.bits == 8u && fast16) {
        uint n16 = p.K >> 4u;
        device const uint4 *w4 = (device const uint4 *)wr;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) / p.gs;
            float sc = df2_bf16(sr[g]), bi = df2_bf16(br[g]);
            uint4 wv = w4[ig];
            float4 q0 = float4(as_type<uchar4>(wv.x)), q1 = float4(as_type<uchar4>(wv.y));
            float4 q2 = float4(as_type<uchar4>(wv.z)), q3 = float4(as_type<uchar4>(wv.w));
            DF2_DOT16_M();
        }
    } else if (p.bits == 6u && fast16) {
        uint n16 = p.K >> 4u;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) / p.gs, o = ig * 3u;
            float sc = df2_bf16(sr[g]), bi = df2_bf16(br[g]);
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            float4 q0 = float4(float(w0 & 63u), float((w0 >> 6u) & 63u), float((w0 >> 12u) & 63u), float((w0 >> 18u) & 63u));
            float4 q1 = float4(float((w0 >> 24u) & 63u), float(((w0 >> 30u) | ((w1 & 15u) << 2u)) & 63u), float((w1 >> 4u) & 63u), float((w1 >> 10u) & 63u));
            float4 q2 = float4(float((w1 >> 16u) & 63u), float((w1 >> 22u) & 63u), float(((w1 >> 28u) | ((w2 & 3u) << 4u)) & 63u), float((w2 >> 2u) & 63u));
            float4 q3 = float4(float((w2 >> 8u) & 63u), float((w2 >> 14u) & 63u), float((w2 >> 20u) & 63u), float((w2 >> 26u) & 63u));
            DF2_DOT16_M();
        }
    } else if (p.bits == 4u && fast16) {
        uint n16 = p.K >> 4u;
        device const uint2 *w2 = (device const uint2 *)wr;
        for (uint ig = lane; ig < n16; ig += 32u) {
            uint g = (ig << 4u) / p.gs;
            float sc = df2_bf16(sr[g]), bi = df2_bf16(br[g]);
            uint2 wv = w2[ig];
            float4 q0 = float4(float(wv.x & 15u), float((wv.x >> 4u) & 15u), float((wv.x >> 8u) & 15u), float((wv.x >> 12u) & 15u));
            float4 q1 = float4(float((wv.x >> 16u) & 15u), float((wv.x >> 20u) & 15u), float((wv.x >> 24u) & 15u), float((wv.x >> 28u) & 15u));
            float4 q2 = float4(float(wv.y & 15u), float((wv.y >> 4u) & 15u), float((wv.y >> 8u) & 15u), float((wv.y >> 12u) & 15u));
            float4 q3 = float4(float((wv.y >> 16u) & 15u), float((wv.y >> 20u) & 15u), float((wv.y >> 24u) & 15u), float((wv.y >> 28u) & 15u));
            DF2_DOT16_M();
        }
    } else {
        uint mask = (1u << p.bits) - 1u;
        for (uint col = lane; col < p.K; col += 32u) {
            uint bit = col * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint q = wr[wi] >> sh;
            if (sh + p.bits > 32u && wi + 1u < p.wpr) q |= wr[wi + 1u] << (32u - sh);
            uint g = col / p.gs;
            float wv = fma(float(q & mask), df2_bf16(sr[g]), df2_bf16(br[g]));
            a0 = fma(wv, xb[col], a0);
            if (mc > 1u) a1 = fma(wv, xb[ulong(1u) * p.K + col], a1);
            if (mc > 2u) a2 = fma(wv, xb[ulong(2u) * p.K + col], a2);
            if (mc > 3u) a3 = fma(wv, xb[ulong(3u) * p.K + col], a3);
            if (mc > 4u) a4 = fma(wv, xb[ulong(4u) * p.K + col], a4);
            if (mc > 5u) a5 = fma(wv, xb[ulong(5u) * p.K + col], a5);
            if (mc > 6u) a6 = fma(wv, xb[ulong(6u) * p.K + col], a6);
            if (mc > 7u) a7 = fma(wv, xb[ulong(7u) * p.K + col], a7);
        }
    }
    #undef DF2_DOT16_ONE
    #undef DF2_DOT16_M

    #define DF2_STORE(M_IDX, ACC) do { \
        if ((M_IDX) < mc) { \
            float v = simd_sum(ACC) * p.out_mult; \
            if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap); \
            if (lane == 0u) logits[ulong(m0 + (M_IDX)) * stride + p.col_off + a_idx] = v; \
        } \
    } while (0)
    DF2_STORE(0u, a0); DF2_STORE(1u, a1); DF2_STORE(2u, a2); DF2_STORE(3u, a3);
    DF2_STORE(4u, a4); DF2_STORE(5u, a5); DF2_STORE(6u, a6); DF2_STORE(7u, a7);
    #undef DF2_STORE
}

kernel void be_m_df2_idx_lm_bf16(
    device const uint16_t *w [[buffer(0)]],
    device const int *active_rows [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *logits [[buffer(3)]],
    constant Df2IdxLmP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint a_idx = tgid.x * 4u + sg;
    uint m0 = tgid.y * 8u;
    if (a_idx >= p.num_active || m0 >= p.M) return;
    uint mc = min(8u, p.M - m0);
    uint stride = (p.col_stride > 0u) ? p.col_stride : p.num_active;
    uint v_row = uint(active_rows[p.col_off + a_idx]);
    device const uint4 *w4 = (device const uint4 *)(w + ulong(v_row) * p.K);
    device const float4 *xb = (device const float4 *)(x + ulong(m0) * p.K);
    uint k4 = p.K >> 2u, k8 = p.K >> 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint c = lane; c < k8; c += 32u) {
        uint4 wv = w4[c];
        float4 wf0 = float4(as_type<bfloat4>(wv.xy)), wf1 = float4(as_type<bfloat4>(wv.zw));
        uint c2 = c * 2u;
        a0 += dot(wf0, xb[c2]) + dot(wf1, xb[c2 + 1u]);
        if (mc > 1u) a1 += dot(wf0, xb[k4 + c2]) + dot(wf1, xb[k4 + c2 + 1u]);
        if (mc > 2u) a2 += dot(wf0, xb[2u * k4 + c2]) + dot(wf1, xb[2u * k4 + c2 + 1u]);
        if (mc > 3u) a3 += dot(wf0, xb[3u * k4 + c2]) + dot(wf1, xb[3u * k4 + c2 + 1u]);
        if (mc > 4u) a4 += dot(wf0, xb[4u * k4 + c2]) + dot(wf1, xb[4u * k4 + c2 + 1u]);
        if (mc > 5u) a5 += dot(wf0, xb[5u * k4 + c2]) + dot(wf1, xb[5u * k4 + c2 + 1u]);
        if (mc > 6u) a6 += dot(wf0, xb[6u * k4 + c2]) + dot(wf1, xb[6u * k4 + c2 + 1u]);
        if (mc > 7u) a7 += dot(wf0, xb[7u * k4 + c2]) + dot(wf1, xb[7u * k4 + c2 + 1u]);
    }
    #define DF2_STORE_BF(M_IDX, ACC) do { \
        if ((M_IDX) < mc) { \
            float v = simd_sum(ACC) * p.out_mult; \
            if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap); \
            if (lane == 0u) logits[ulong(m0 + (M_IDX)) * stride + p.col_off + a_idx] = v; \
        } \
    } while (0)
    DF2_STORE_BF(0u, a0); DF2_STORE_BF(1u, a1); DF2_STORE_BF(2u, a2); DF2_STORE_BF(3u, a3);
    DF2_STORE_BF(4u, a4); DF2_STORE_BF(5u, a5); DF2_STORE_BF(6u, a6); DF2_STORE_BF(7u, a7);
    #undef DF2_STORE_BF
}

struct Df2TopKCandM { float val; int id; };
struct Df2TopKP { uint depth; uint num_cols; uint has_ids; };
/* Wave 8B.4 + 22C: 2-Stage 32-Chunk Parallel Top-16 (simd_shuffle_down, 4.16 KiB TG, 0 BC GOLD!) */
kernel void be_m_df2_top16_part(
    device const float *logits [[buffer(0)]],
    device const int *row_ids [[buffer(1)]],
    device Df2TopKCandM *part_out [[buffer(2)]],
    constant Df2TopKP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint chunk = tgid.x, row = tgid.y;
    if (chunk >= 32u || row >= p.depth) return;
    uint csz = (p.num_cols + 31u) >> 5u;
    uint lo = chunk * csz, hi = min(p.num_cols, lo + csz);
    device const float *lr = logits + ulong(row) * p.num_cols;
    float t0 = -1e30f, t1 = -1e30f;
    int i0 = -1, i1 = -1;
    for (uint i = lo + tid; i < hi; i += 256u) {
        float lv = lr[i];
        int gid = (p.has_ids != 0u) ? row_ids[i] : int(i);
        if (lv > t0 || (lv == t0 && (i0 < 0 || gid < i0))) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1 || (lv == t1 && (i1 < 0 || gid < i1))) { t1 = lv; i1 = gid; }
    }
    threadgroup float c_val[512];
    threadgroup int   c_id[512];
    threadgroup float sm_v[8];
    threadgroup int   sm_p[8];
    threadgroup int   sm_i[8];
    c_val[tid] = t0; c_id[tid] = i0;
    c_val[tid + 256u] = t1; c_id[tid + 256u] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong out_base = (ulong(row) * 32u + chunk) * 16u;
    for (uint k = 0u; k < 16u; ++k) {
        float bv = c_val[tid]; int bp = int(tid); int bid = c_id[tid];
        float bv2 = c_val[tid + 256u]; int bid2 = c_id[tid + 256u];
        if (bv2 > bv || (bv2 == bv && bid2 >= 0 && (bid < 0 || bid2 < bid))) { bv = bv2; bp = int(tid + 256u); bid = bid2; }
        for (ushort st = 16; st >= 1; st >>= 1) {
            float ov = simd_shuffle_down(bv, st);
            int op = simd_shuffle_down(bp, st);
            int oid = simd_shuffle_down(bid, st);
            if (ov > bv || (ov == bv && oid >= 0 && (bid < 0 || oid < bid))) { bv = ov; bp = op; bid = oid; }
        }
        if (lane == 0u) { sm_v[sg] = bv; sm_p[sg] = bp; sm_i[sg] = bid; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gv = (lane < 8u) ? sm_v[lane] : -1e30f;
            int gp = (lane < 8u) ? sm_p[lane] : 0;
            int gid = (lane < 8u) ? sm_i[lane] : -1;
            for (ushort st = 4; st >= 1; st >>= 1) {
                float ov = simd_shuffle_down(gv, st);
                int op = simd_shuffle_down(gp, st);
                int oid = simd_shuffle_down(gid, st);
                if (ov > gv || (ov == gv && oid >= 0 && (gid < 0 || oid < gid))) { gv = ov; gp = op; gid = oid; }
            }
            if (lane == 0u) {
                part_out[out_base + k] = Df2TopKCandM{ gv, gid };
                c_val[uint(gp)] = -1e30f;
                c_id[uint(gp)] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_df2_top16_merge(
    device const Df2TopKCandM *part_in [[buffer(0)]],
    device Df2TopKCandM *top16_out [[buffer(1)]],
    constant Df2TopKP &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.depth) return;
    device const Df2TopKCandM *pr = part_in + ulong(row) * 512u;
    threadgroup float c_val[512];
    threadgroup int   c_id[512];
    threadgroup float sm_v[8];
    threadgroup int   sm_p[8];
    threadgroup int   sm_i[8];
    c_val[tid] = pr[tid].val; c_id[tid] = pr[tid].id;
    c_val[tid + 256u] = pr[tid + 256u].val; c_id[tid + 256u] = pr[tid + 256u].id;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 16u; ++k) {
        float bv = c_val[tid]; int bp = int(tid); int bid = c_id[tid];
        float bv2 = c_val[tid + 256u]; int bid2 = c_id[tid + 256u];
        if (bv2 > bv || (bv2 == bv && bid2 >= 0 && (bid < 0 || bid2 < bid))) { bv = bv2; bp = int(tid + 256u); bid = bid2; }
        for (ushort st = 16; st >= 1; st >>= 1) {
            float ov = simd_shuffle_down(bv, st);
            int op = simd_shuffle_down(bp, st);
            int oid = simd_shuffle_down(bid, st);
            if (ov > bv || (ov == bv && oid >= 0 && (bid < 0 || oid < bid))) { bv = ov; bp = op; bid = oid; }
        }
        if (lane == 0u) { sm_v[sg] = bv; sm_p[sg] = bp; sm_i[sg] = bid; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gv = (lane < 8u) ? sm_v[lane] : -1e30f;
            int gp = (lane < 8u) ? sm_p[lane] : 0;
            int gid = (lane < 8u) ? sm_i[lane] : -1;
            for (ushort st = 4; st >= 1; st >>= 1) {
                float ov = simd_shuffle_down(gv, st);
                int op = simd_shuffle_down(gp, st);
                int oid = simd_shuffle_down(gid, st);
                if (ov > gv || (ov == gv && oid >= 0 && (gid < 0 || oid < gid))) { gv = ov; gp = op; gid = oid; }
            }
            if (lane == 0u) {
                top16_out[row * 16u + k] = Df2TopKCandM{ gv, gid };
                c_val[uint(gp)] = -1e30f;
                c_id[uint(gp)] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_df2_extract_top16(
    device const float *logits [[buffer(0)]],
    device const int *row_ids [[buffer(1)]],
    device Df2TopKCandM *top16_out [[buffer(2)]],
    constant Df2TopKP &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.depth) return;
    device const float *lr = logits + ulong(row) * p.num_cols;
    float t0 = -1e30f, t1 = -1e30f;
    int i0 = -1, i1 = -1;
    for (uint i = tid; i < p.num_cols; i += 256u) {
        float lv = lr[i];
        int gid = (p.has_ids != 0u) ? row_ids[i] : int(i);
        if (lv > t0 || (lv == t0 && (i0 < 0 || gid < i0))) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1 || (lv == t1 && (i1 < 0 || gid < i1))) { t1 = lv; i1 = gid; }
    }
    threadgroup float c_val[512];
    threadgroup int   c_id[512];
    threadgroup float sm_v[8];
    threadgroup int   sm_p[8];
    threadgroup int   sm_i[8];
    c_val[tid] = t0; c_id[tid] = i0;
    c_val[tid + 256u] = t1; c_id[tid + 256u] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 16u; ++k) {
        float bv = c_val[tid]; int bp = int(tid); int bid = c_id[tid];
        float bv2 = c_val[tid + 256u]; int bid2 = c_id[tid + 256u];
        if (bv2 > bv || (bv2 == bv && bid2 >= 0 && (bid < 0 || bid2 < bid))) { bv = bv2; bp = int(tid + 256u); bid = bid2; }
        for (ushort st = 16; st >= 1; st >>= 1) {
            float ov = simd_shuffle_down(bv, st);
            int op = simd_shuffle_down(bp, st);
            int oid = simd_shuffle_down(bid, st);
            if (ov > bv || (ov == bv && oid >= 0 && (bid < 0 || oid < bid))) { bv = ov; bp = op; bid = oid; }
        }
        if (lane == 0u) { sm_v[sg] = bv; sm_p[sg] = bp; sm_i[sg] = bid; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gv = (lane < 8u) ? sm_v[lane] : -1e30f;
            int gp = (lane < 8u) ? sm_p[lane] : 0;
            int gid = (lane < 8u) ? sm_i[lane] : -1;
            for (ushort st = 4; st >= 1; st >>= 1) {
                float ov = simd_shuffle_down(gv, st);
                int op = simd_shuffle_down(gp, st);
                int oid = simd_shuffle_down(gid, st);
                if (ov > gv || (ov == gv && oid >= 0 && (gid < 0 || oid < gid))) { gv = ov; gp = op; gid = oid; }
            }
            if (lane == 0u) {
                top16_out[row * 16u + k] = Df2TopKCandM{ gv, gid };
                c_val[uint(gp)] = -1e30f;
                c_id[uint(gp)] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct Df2MarkovP { int anchor_id; uint depth; uint rank; uint top_k; float softcap; uint softcap_after; uint has_sel; };
kernel void be_m_df2_markov_select(
    device const Df2TopKCandM *top16 [[buffer(0)]],
    device const float *sel_h [[buffer(1)]],
    device const uint16_t *pred_cb [[buffer(2)]],
    device const uint16_t *succ_cb [[buffer(3)]],
    device int *out_ids [[buffer(4)]],
    constant Df2MarkovP &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_scores[16];
    threadgroup int   s_cids[16];
    threadgroup float s_ph[256];
    threadgroup int   s_prev;
    if (tid == 0u) s_prev = p.anchor_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = 0u; row < p.depth; ++row) {
        int prev = s_prev;
        if (p.has_sel != 0u && p.rank > 0u && tid < p.rank) {
            float pv = (prev >= 0) ? df2_bf16(pred_cb[ulong(prev) * p.rank + tid]) : 0.0f;
            s_ph[tid] = pv * sel_h[ulong(row) * p.rank + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint k = sg + pass * 8u;
            if (k < p.top_k) {
                Df2TopKCandM cand = top16[row * 16u + k];
                float edge = 0.0f;
                if (p.has_sel != 0u && p.rank > 0u && cand.id >= 0) {
                    device const uint16_t *sc = succ_cb + ulong(cand.id) * p.rank;
                    float sum = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) sum = fma(s_ph[r], df2_bf16(sc[r]), sum);
                    edge = simd_sum(sum);
                }
                if (lane == 0u) {
                    float score = cand.val + edge;
                    if (p.softcap > 0.0f && p.softcap_after != 0u) score = p.softcap * metal::precise::tanh(score / p.softcap);
                    s_scores[k] = score;
                    s_cids[k]   = cand.id;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float b0 = -1e30f; int id0 = 0;
            for (uint k = 0u; k < p.top_k; ++k) {
                float sc = s_scores[k]; int cid = s_cids[k];
                if (cid < 0) continue;
                if (sc > b0 || (sc == b0 && cid < id0)) { b0 = sc; id0 = cid; }
            }
            out_ids[row] = id0;
            s_prev = id0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Wave 12C: Single-Dispatch Parallel Markov Lattice Edges (Grid (16, depth, 1) x 128 threads, 1.0 KiB TG, 0 B alloca!)
 * Computes all pairwise 16x16 predecessor->successor edge scores for every depth row in ONE parallel GPU wave! */
struct Df2LatticeEdgeP { int anchor_id; uint depth; uint rank; uint top_k; float softcap; uint softcap_after; uint has_sel; };
kernel void be_m_dflash2_lattice_edges(
    device const Df2TopKCandM *top16 [[buffer(0)]],
    device const float *sel_h [[buffer(1)]],
    device const uint16_t *pred_cb [[buffer(2)]],
    device const uint16_t *succ_cb [[buffer(3)]],
    device float *edges_out [[buffer(4)]], /* [depth, 16, 16] */
    constant Df2LatticeEdgeP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint pk = tgid.x, row = tgid.y;
    if (pk >= 16u || row >= p.depth) return;
    if (row == 0u && pk > 0u) return;
    int prev = (row == 0u) ? p.anchor_id : top16[(row - 1u) * 16u + pk].id;
    threadgroup float s_ph[256];
    if (p.has_sel != 0u && p.rank > 0u) {
        for (uint r = tid; r < p.rank; r += 128u) {
            float pv = (prev >= 0) ? df2_bf16(pred_cb[ulong(prev) * p.rank + r]) : 0.0f;
            s_ph[r] = pv * sel_h[ulong(row) * p.rank + r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong obase = (ulong(row) * 16u + pk) * 16u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint sk = sg + pass * 4u;
        if (sk < p.top_k) {
            Df2TopKCandM cand = top16[row * 16u + sk];
            float edge = 0.0f;
            if (p.has_sel != 0u && p.rank > 0u && cand.id >= 0 && prev >= 0) {
                device const uint16_t *sc = succ_cb + ulong(cand.id) * p.rank;
                float sum = 0.0f;
                for (uint r = lane; r < p.rank; r += 32u) sum = fma(s_ph[r], df2_bf16(sc[r]), sum);
                edge = simd_sum(sum);
            }
            if (lane == 0u) {
                float score = cand.val + edge;
                if (p.softcap > 0.0f && p.softcap_after != 0u) score = p.softcap * metal::precise::tanh(score / p.softcap);
                edges_out[obase + sk] = score;
            }
        }
    }
}

/* Wave 8C + 12C: 1-TG Wide [8, 16, 32] Best-First Markov Lattice Tree Selector (< 15 us, W <= 32, 0 B alloca!)
 * Every prefix [0 .. w-1] is an optimal rooted subtree with exact expected accepts prefix_exp[w]! */
struct Df2TreeOut {
    uint count;
    int  toks[32];
    int  parent[32];
    uint depth[32];
    uint anc_mask[32];
    float node_prob[32];
    float prefix_exp[33];
};
struct Df2TreeP {
    int   anchor_id;
    uint  depth;
    uint  max_nodes;
    uint  rank;
    uint  top_k;
    float softcap;
    uint  softcap_after;
    uint  has_sel;
    uint  max_branch_root;
    uint  max_branch_inner;
    float branch_min_ratio;
    float temp;
    uint  use_edges;
};
kernel void be_m_df2_markov_tree_select(
    device const Df2TopKCandM *top16 [[buffer(0)]],
    device const float *sel_h [[buffer(1)]],
    device const uint16_t *pred_cb [[buffer(2)]],
    device const uint16_t *succ_cb [[buffer(3)]],
    device Df2TreeOut *out [[buffer(4)]],
    constant Df2TreeP &p [[buffer(5)]],
    device const float *edges_in [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_scores[16];
    threadgroup float s_exps[16];
    threadgroup int   s_cids[16];
    threadgroup float s_ph[256];

    threadgroup uint  t_cnt;
    threadgroup int   t_toks[32];
    threadgroup int   t_par[32];
    threadgroup uint  t_dep[32];
    threadgroup uint  t_anc[32];
    threadgroup uint  t_topk[32];
    threadgroup float t_prob[32];

    threadgroup int   f_tok[96];
    threadgroup int   f_par[96];
    threadgroup uint  f_dep[96];
    threadgroup uint  f_topk[96];
    threadgroup float f_prob[96];
    threadgroup uint  f_cnt;

    threadgroup int   s_exp_node[2]; /* 2-bank ping-pong across loop iters (zero-barrier WAR-free) */
    threadgroup uint  s_done[2];

    uint max_n = min(p.max_nodes, 32u);
    if (tid == 0u) {
        t_cnt = 1u;
        t_toks[0] = p.anchor_id;
        t_par[0]  = -1;
        t_dep[0]  = 0u;
        t_anc[0]  = 1u;
        t_topk[0] = 0u;
        t_prob[0] = 1.0f;
        f_cnt = 0u;
        s_exp_node[0] = 0;
        s_exp_node[1] = -1;
        s_done[0] = (max_n <= 1u || p.depth == 0u) ? 1u : 0u;
        s_done[1] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint iter = 0u; iter < 32u; ++iter) {
        uint cur = iter & 1u, nxt = cur ^ 1u;
        if (s_done[cur] != 0u) break;
        int u = s_exp_node[cur];
        if (u >= 0 && t_dep[uint(u)] < p.depth) {
            uint row = t_dep[uint(u)];
            if (p.use_edges != 0u) {
                if (tid < p.top_k) {
                    uint pk = (row == 0u) ? 0u : t_topk[uint(u)];
                    s_scores[tid] = edges_in[(ulong(row) * 16u + pk) * 16u + tid];
                    s_cids[tid]   = top16[row * 16u + tid].id;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                int prev = t_toks[uint(u)];
                if (p.has_sel != 0u && p.rank > 0u && tid < p.rank) {
                    float pv = (prev >= 0) ? df2_bf16(pred_cb[ulong(prev) * p.rank + tid]) : 0.0f;
                    s_ph[tid] = pv * sel_h[ulong(row) * p.rank + tid];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint pass = 0u; pass < 2u; ++pass) {
                    uint k = sg + pass * 8u;
                    if (k < p.top_k) {
                        Df2TopKCandM cand = top16[row * 16u + k];
                        float edge = 0.0f;
                        if (p.has_sel != 0u && p.rank > 0u && cand.id >= 0) {
                            device const uint16_t *sc = succ_cb + ulong(cand.id) * p.rank;
                            float sum = 0.0f;
                            for (uint r = lane; r < p.rank; r += 32u) sum = fma(s_ph[r], df2_bf16(sc[r]), sum);
                            edge = simd_sum(sum);
                        }
                        if (lane == 0u) {
                            float score = cand.val + edge;
                            if (p.softcap > 0.0f && p.softcap_after != 0u) score = p.softcap * metal::precise::tanh(score / p.softcap);
                            s_scores[k] = score;
                            s_cids[k]   = cand.id;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tid == 0u) {
                float inv_t = (p.temp > 1e-4f) ? (1.0f / p.temp) : 1.0f;
                float smax = -1e30f;
                for (uint k = 0u; k < p.top_k; ++k) {
                    if (s_cids[k] >= 0 && s_scores[k] > smax) smax = s_scores[k];
                }
                float esum = 0.0f;
                for (uint k = 0u; k < p.top_k; ++k) {
                    float e = (s_cids[k] >= 0) ? metal::precise::exp((s_scores[k] - smax) * inv_t) : 0.0f;
                    s_exps[k] = e;
                    esum += e;
                }
                float inv_esum = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
                uint B = (u == 0) ? p.max_branch_root : p.max_branch_inner;
                if (B < 1u) B = 1u;
                if (B > p.top_k) B = p.top_k;
                uint used_mask = 0u;
                float p_prob = t_prob[uint(u)];
                uint c_dep = row + 1u;
                for (uint b = 0u; b < B; ++b) {
                    float bsc = -1e30f; int bk = -1;
                    for (uint k = 0u; k < p.top_k; ++k) {
                        if ((used_mask & (1u << k)) != 0u || s_cids[k] < 0) continue;
                        if (s_scores[k] > bsc || (s_scores[k] == bsc && (bk < 0 || s_cids[k] < s_cids[uint(bk)]))) {
                            bsc = s_scores[k]; bk = int(k);
                        }
                    }
                    if (bk < 0) break;
                    used_mask |= (1u << uint(bk));
                    float cond_p = s_exps[uint(bk)] * inv_esum;
                    if (b > 0u && cond_p < p.branch_min_ratio) break;
                    if (f_cnt < 96u) {
                        uint fi = f_cnt++;
                        f_tok[fi]  = s_cids[uint(bk)];
                        f_par[fi]  = u;
                        f_dep[fi]  = c_dep;
                        f_topk[fi] = uint(bk);
                        f_prob[fi] = p_prob * cond_p;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            if (t_cnt >= max_n || f_cnt == 0u) {
                s_done[nxt] = 1u;
                s_exp_node[nxt] = -1;
            } else {
                float bp = -1.0f; int bi = -1;
                for (uint i = 0u; i < f_cnt; ++i) {
                    if (f_prob[i] > bp || (f_prob[i] == bp && (bi < 0 || f_dep[i] < f_dep[uint(bi)]))) {
                        bp = f_prob[i]; bi = int(i);
                    }
                }
                if (bi < 0) {
                    s_done[nxt] = 1u;
                    s_exp_node[nxt] = -1;
                } else {
                    uint idx = t_cnt++;
                    int par = f_par[uint(bi)];
                    t_toks[idx] = f_tok[uint(bi)];
                    t_par[idx]  = par;
                    t_dep[idx]  = f_dep[uint(bi)];
                    t_anc[idx]  = t_anc[uint(par)] | (1u << idx);
                    t_topk[idx] = f_topk[uint(bi)];
                    t_prob[idx] = f_prob[uint(bi)];
                    uint last = --f_cnt;
                    if (uint(bi) != last) {
                        f_tok[uint(bi)]  = f_tok[last];
                        f_par[uint(bi)]  = f_par[last];
                        f_dep[uint(bi)]  = f_dep[last];
                        f_topk[uint(bi)] = f_topk[last];
                        f_prob[uint(bi)] = f_prob[last];
                    }
                    s_exp_node[nxt] = int(idx);
                    s_done[nxt] = (t_cnt >= max_n) ? 1u : 0u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out->count = t_cnt;
        float cum = 0.0f;
        out->prefix_exp[0] = 0.0f;
        out->prefix_exp[1] = 0.0f;
        for (uint i = 0u; i < t_cnt; ++i) {
            out->toks[i]      = t_toks[i];
            out->parent[i]    = t_par[i];
            out->depth[i]     = t_dep[i];
            out->anc_mask[i]  = t_anc[i];
            out->node_prob[i] = t_prob[i];
            if (i > 0u) {
                cum += t_prob[i];
                out->prefix_exp[i + 1u] = cum;
            }
        }
        for (uint w = t_cnt + 1u; w <= 32u; ++w) out->prefix_exp[w] = cum;
    }
}

/* Wave 8C + 12C: 1-Launch Race-Free In-Place Tap Compaction along Strictly Increasing Winning Tree Path (W <= 32!) */
struct Df2GatherTapsP { uint n_commit; uint tap_w4; uint path_idx[32]; };
kernel void be_m_df2_gather_taps(
    device float4 *taps [[buffer(0)]],
    constant Df2GatherTapsP &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.tap_w4) return;
    for (uint i = 1u; i < p.n_commit; ++i) {
        uint src = p.path_idx[i];
        if (src != i) taps[ulong(i) * p.tap_w4 + gid] = taps[ulong(src) * p.tap_w4 + gid];
    }
}

/* ============================================================================
 * Wave 12C: 2-Stage Top-128 Certified GPU Gumbel-Max / Lossless SpecDec Sampler
 *   - Stage 1 (be_m_spec_sample_s1): Grid (32, M, 1) x 256 threads (4.2 KiB TG, 0 B alloca!)
 *     Computes exact full-vocab (max, sum_exp) AND extracts 32 x 8 = 256 global top candidates.
 *   - Stage 2 (be_m_spec_sample_s2): Grid (M, 1, 1) x 256 threads (3.6 KiB TG, 0 B alloca!)
 *     256-element parallel Bitonic Sort -> Top-128 exact full-vocab softmax -> min_p -> top_p ->
 *     deterministic SplitMix64 sampling:
 *       mode == 0: direct AR / common-random-numbers SpecDec draw (exact marginal p(x) + 0-ULP seed parity!)
 *       mode == 1: lossless Leviathan/Chen coupled rejection (accept w.p. min(1, p(d)/q(d)),
 *                  residual draw from norm(max(0, p(x) - q(x))))!
 * ============================================================================ */
struct SpecSampleP {
    uint  M;
    uint  V;
    float temp;
    float top_p;
    float min_p;
    uint  seed_lo;
    uint  seed_hi;
    uint  step_base;
    uint  mode;      /* 0=direct/CRN sample, 1=coupled rejection+residual */
    uint  has_qdist; /* 1 if draft_q_ids/probs provided for mode==1 */
    uint  use_depth; /* 1 to add depth_map[row] instead of row to step_base */
    uint  _pad;
};
inline float spec_sm64_u01(ulong seed, ulong stream) {
    ulong z = seed + (stream * 0x9E3779B97F4A7C15ul) + 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31u);
    /* Map top 24 bits strictly into (0, 1) */
    return (float((z >> 40u) & 0xFFFFFFul) + 0.5f) * (1.0f / 16777216.0f);
}
kernel void be_m_spec_sample_s1(
    device const float *logits [[buffer(0)]],
    device Df2TopKCandM *part_cands [[buffer(1)]], /* [M, 32, 8] */
    device float2 *part_stats [[buffer(2)]],       /* [M, 32] = (c_max, c_sum_exp) */
    constant SpecSampleP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint chunk = tgid.x, row = tgid.y;
    if (chunk >= 32u || row >= p.M) return;
    uint csz = (p.V + 31u) >> 5u;
    uint lo = chunk * csz, hi = min(p.V, lo + csz);
    device const float *lr = logits + ulong(row) * p.V;
    float inv_t = (p.temp > 1e-6f) ? (1.0f / p.temp) : 1.0f;

    float t0 = -1e30f, t1 = -1e30f;
    int i0 = -1, i1 = -1;
    for (uint i = lo + tid; i < hi; i += 256u) {
        float lv = lr[i];
        if (!isfinite(lv)) lv = -1e30f;
        int gid = int(i);
        if (lv > t0 || (lv == t0 && (i0 < 0 || gid < i0))) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1 || (lv == t1 && (i1 < 0 || gid < i1))) { t1 = lv; i1 = gid; }
    }

    threadgroup float c_val[512];
    threadgroup int   c_id[512];
    threadgroup float sm_v[8];
    threadgroup int   sm_p[8];
    threadgroup float sm_l[8];

    /* Chunk exact max for numerically stable full-vocab softmax */
    float smx = simd_max(t0);
    if (lane == 0u) sm_v[sg] = smx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max((lane < 8u) ? sm_v[lane] : -1e30f);
        if (lane == 0u) sm_v[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cmax = sm_v[0];
    float sexp = 0.0f;
    if (p.temp > 1e-6f && cmax > -1e29f) {
        for (uint i = lo + tid; i < hi; i += 256u) {
            float lv = lr[i];
            if (isfinite(lv)) sexp += metal::precise::exp((lv - cmax) * inv_t);
        }
    }
    float sg_se = simd_sum(sexp);
    if (lane == 0u) sm_l[sg] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm_l[lane] : 0.0f);
        if (lane == 0u) part_stats[ulong(row) * 32u + chunk] = float2(cmax, tot);
    }

    c_val[tid] = t0; c_id[tid] = i0;
    c_val[tid + 256u] = t1; c_id[tid + 256u] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(row) * 32u + chunk) * 8u;
    for (uint k = 0u; k < 8u; ++k) {
        float bv = c_val[tid]; int bp = int(tid); int bid = c_id[tid];
        float bv2 = c_val[tid + 256u]; int bid2 = c_id[tid + 256u];
        if (bv2 > bv || (bv2 == bv && bid2 >= 0 && (bid < 0 || bid2 < bid))) { bv = bv2; bp = int(tid + 256u); bid = bid2; }
        for (ushort st = 16; st >= 1; st >>= 1) {
            float ov = simd_shuffle_down(bv, st);
            int op = simd_shuffle_down(bp, st);
            int oid = simd_shuffle_down(bid, st);
            if (ov > bv || (ov == bv && oid >= 0 && (bid < 0 || oid < bid))) { bv = ov; bp = op; bid = oid; }
        }
        if (lane == 0u) { sm_v[sg] = bv; sm_p[sg] = bp; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gv = (lane < 8u) ? sm_v[lane] : -1e30f;
            int gp = (lane < 8u) ? sm_p[lane] : 0;
            int gid = (lane < 8u) ? c_id[uint(gp)] : -1;
            for (ushort st = 4; st >= 1; st >>= 1) {
                float ov = simd_shuffle_down(gv, st);
                int op = simd_shuffle_down(gp, st);
                int oid = simd_shuffle_down(gid, st);
                if (ov > gv || (ov == gv && oid >= 0 && (gid < 0 || oid < gid))) { gv = ov; gp = op; gid = oid; }
            }
            if (lane == 0u) {
                part_cands[out_base + k] = Df2TopKCandM{ c_val[uint(gp)], c_id[uint(gp)] };
                c_val[uint(gp)] = -1e30f;
                c_id[uint(gp)] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_spec_sample_s2(
    device const Df2TopKCandM *part_cands [[buffer(0)]], /* [M, 256] */
    device const float2 *part_stats [[buffer(1)]],       /* [M, 32] */
    device const int *draft_ids [[buffer(2)]],           /* [M] (mode==1) */
    device const Df2TopKCandM *draft_q [[buffer(3)]],    /* [M, 16] optional soft draft q(val=prob, id=tok) */
    device const uint *depth_map [[buffer(4)]],          /* [M] optional tree depth */
    device int *out_tok [[buffer(5)]],                   /* [M] */
    device uint *out_accept [[buffer(6)]],               /* [M] (mode==1) */
    constant SpecSampleP &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float c_val[256];
    threadgroup int   c_id[256];
    threadgroup float s_p[128];
    threadgroup float s_r[128];
    threadgroup float s_cm[32];
    threadgroup float s_cl[32];

    Df2TopKCandM c = part_cands[ulong(row) * 256u + tid];
    c_val[tid] = c.val;
    c_id[tid]  = c.id;
    if (tid < 32u) {
        float2 st = part_stats[ulong(row) * 32u + tid];
        s_cm[tid] = st.x;
        s_cl[tid] = st.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Exact 256-element parallel Bitonic Sort descending (tie-break smaller token ID) */
    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0u);
                float va = c_val[tid], vb = c_val[ixj];
                int ia = c_id[tid], ib = c_id[ixj];
                bool a_gt_b = (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
                if (desc ? (!a_gt_b) : a_gt_b) {
                    c_val[tid] = vb; c_id[tid] = ib;
                    c_val[ixj] = va; c_id[ixj] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        if (p.temp <= 1e-6f || c_id[0] < 0) {
            int top0 = (c_id[0] >= 0) ? c_id[0] : 0;
            out_tok[row] = top0;
            if (p.mode != 0u) out_accept[row] = (draft_ids[row] == top0) ? 1u : 0u;
            return;
        }
        float inv_t = 1.0f / p.temp;
        float gmax = -1e30f;
        for (uint i = 0u; i < 32u; ++i) gmax = max(gmax, s_cm[i]);
        float gsum = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            if (s_cm[i] > -1e29f) gsum += s_cl[i] * metal::precise::exp((s_cm[i] - gmax) * inv_t);
        }
        float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 1.0f;
        float p0 = (c_id[0] >= 0) ? (metal::precise::exp((c_val[0] - gmax) * inv_t) * inv_g) : 0.0f;
        float min_thresh = (p.min_p > 0.0f) ? (p.min_p * p0) : 0.0f;

        uint keep = 0u;
        float cum_p = 0.0f;
        float top_p_lim = (p.top_p > 0.0f && p.top_p < 1.0f) ? p.top_p : 1.0f;
        for (uint i = 0u; i < 128u; ++i) {
            if (c_id[i] < 0) break;
            float pi = metal::precise::exp((c_val[i] - gmax) * inv_t) * inv_g;
            if (i > 0u && pi < min_thresh) break;
            s_p[i] = pi;
            cum_p += pi;
            keep = i + 1u;
            if (cum_p >= top_p_lim) break;
        }
        if (keep == 0u) { s_p[0] = 1.0f; keep = 1u; cum_p = 1.0f; }
        float inv_norm = (cum_p > 0.0f) ? (1.0f / cum_p) : 1.0f;
        for (uint i = 0u; i < keep; ++i) s_p[i] *= inv_norm;

        ulong seed = ulong(p.seed_lo) | (ulong(p.seed_hi) << 32u);
        ulong step_id = ulong(p.step_base) + ulong((p.use_depth != 0u) ? depth_map[row] : row);

        if (p.mode == 0u) {
            float u = spec_sm64_u01(seed, step_id);
            float acc = 0.0f;
            int chosen = c_id[0];
            for (uint i = 0u; i < keep; ++i) {
                if (s_p[i] <= 0.0f) continue;
                acc += s_p[i];
                chosen = c_id[i];
                if (u < acc) break;
            }
            out_tok[row] = chosen;
            out_accept[row] = 0u;
        } else {
            int dtok = draft_ids[row];
            float pd = 0.0f;
            for (uint i = 0u; i < keep; ++i) if (c_id[i] == dtok) { pd = s_p[i]; break; }
            float qd = (dtok >= 0) ? 1.0f : 0.0f;
            if (p.has_qdist != 0u && dtok >= 0) {
                qd = 0.0f;
                for (uint k = 0u; k < 16u; ++k) {
                    Df2TopKCandM qc = draft_q[ulong(row) * 16u + k];
                    if (qc.id == dtok) { qd = max(qc.val, 1e-7f); break; }
                }
                if (qd <= 0.0f) qd = 1e-7f;
            }
            float u_acc = spec_sm64_u01(seed, step_id * 2ul);
            bool accepted = (dtok >= 0) && (pd > 0.0f) && (u_acc * qd < pd);
            out_accept[row] = accepted ? 1u : 0u;

            /* Coupled lossless residual norm(max(0, p(x) - q(x))) (or full p(x) if dtok < 0 bonus slot!) */
            float rsum = 0.0f;
            for (uint i = 0u; i < keep; ++i) {
                float qi = 0.0f;
                if (dtok >= 0) {
                    if (p.has_qdist != 0u) {
                        for (uint k = 0u; k < 16u; ++k) {
                            Df2TopKCandM qc = draft_q[ulong(row) * 16u + k];
                            if (qc.id == c_id[i]) { qi = qc.val; break; }
                        }
                    } else if (c_id[i] == dtok) {
                        qi = 1.0f;
                    }
                }
                float ri = max(0.0f, s_p[i] - qi);
                s_r[i] = ri;
                rsum += ri;
            }
            float u_res = spec_sm64_u01(seed, step_id * 2ul + 1ul);
            int chosen = c_id[0];
            if (rsum > 1e-12f) {
                float inv_r = 1.0f / rsum, acc = 0.0f;
                for (uint i = 0u; i < keep; ++i) {
                    if (s_r[i] <= 0.0f) continue;
                    acc += s_r[i] * inv_r;
                    chosen = c_id[i];
                    if (u_res < acc) break;
                }
            } else {
                float acc = 0.0f;
                for (uint i = 0u; i < keep; ++i) {
                    if (s_p[i] <= 0.0f) continue;
                    acc += s_p[i];
                    chosen = c_id[i];
                    if (u_res < acc) break;
                }
            }
            out_tok[row] = chosen;
        }
    }
}

/* ============================================================================
 * Wave 22C: GPU-Native Non-Greedy Exact Speculative Rejection Sampling (KL = 0,
 *           0 Distribution Bias, Reusable Across ALL 6 SpecDec Lanes!)
 *   - Deterministic Philox4x32-10 PRNG keyed by (seed, step_id, pos, channel)
 *   - Identical temperature + top_k + min_p + top_p filtering on BOTH draft & target
 *   - Certified Top-128 TG-SRAM fast path + exact uncertified full-vocab radix fallback
 *   - Single command buffer: s1 -> s2 -> be_spec_exact_reject_sample (0 host stalls!)
 *   - Exact 0-ULP greedy argmax limit at temperature <= 0
 *   - GOLD occupancy (<= 3.6 KiB TG SRAM, 0 BC, 0 B alloca, MaxT = 1024)
 * ============================================================================ */
constant constexpr uint kBeSpecTopCap = 128u;
constant constexpr uint kBeSpecPartHdr = 8u;
constant constexpr uint kBeSpecPartWords = kBeSpecPartHdr + 2u * kBeSpecTopCap;

struct BeSpecExactP {
    uint  M;
    uint  V;
    uint  chunks;
    uint  top_k;
    float temperature;
    float top_p;
    float min_p;
    uint  seed_lo;
    uint  seed_hi;
    uint  step_lo;
    uint  step_hi;
    uint  channel;
    uint  K;
    uint  has_draft_dist;
    uint  pad0;
    uint  pad1;
};

struct BeSpecRowDist {
    uint  count;
    uint  certified;
    float gmax;
    float total_w;
    uint  cut_key;
    uint  tie_keep;
    float renorm_inv;
    int   sampled_id;
    int   ids[128];
    float probs[128];
};

__attribute__((always_inline)) inline uint be_spec_float_key(float f) {
    uint u = (f == 0.0f) ? 0u : as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}

__attribute__((always_inline)) inline bool be_spec_better(float a, uint ai, float b, uint bi) {
    if (ai == 0xFFFFFFFFu) return false;
    if (bi == 0xFFFFFFFFu) return true;
    uint ka = be_spec_float_key(a), kb = be_spec_float_key(b);
    return (ka > kb) || (ka == kb && ai < bi);
}

__attribute__((always_inline)) inline uint4 be_spec_philox4x32(uint4 c, uint2 k) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < 10; ++r) {
        uint hi0 = mulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
        uint hi1 = mulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k += uint2(0x9E3779B9u, 0xBB67AE85u);
    }
    return c;
}

__attribute__((always_inline)) inline float be_spec_u01(uint r) {
    /* Strictly in (0, 1) with exact 24-bit uniform float32 mantissa */
    return (float(r >> 8u) + 0.5f) * 5.9604644775390625e-8f;
}

__attribute__((always_inline)) inline float be_spec_tg256_sum(
    float v, threadgroup float *sh, ushort lane, ushort sg)
{
    v = simd_sum(v);
    if (lane == 0u) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

__attribute__((always_inline)) inline float be_spec_tg256_max(
    float v, threadgroup float *sh, ushort lane, ushort sg)
{
    v = simd_max(v);
    if (lane == 0u) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = simd_max((lane < 8u) ? sh[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

__attribute__((always_inline)) inline uint be_spec_tg256_sum_u(
    uint v, threadgroup uint *sh, ushort lane, ushort sg)
{
    v = simd_sum(v);
    if (lane == 0u) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint res = simd_sum((lane < 8u) ? sh[lane] : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

__attribute__((always_inline)) inline uint be_spec_tg256_rank(
    bool flag, thread uint &total, threadgroup uint *sh, ushort lane, ushort sg)
{
    uint t = flag ? 1u : 0u;
    uint incl = simd_prefix_inclusive_sum(t);
    if (lane == 31u) sh[sg] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gc = (lane < 8u) ? sh[lane] : 0u;
    uint before = simd_prefix_exclusive_sum(gc);
    total = simd_sum(gc);
    uint rank = simd_broadcast(before, sg) + incl - t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rank;
}

__attribute__((always_inline)) inline int be_spec_tg256_argmax(
    float v, int id, thread float &out_v,
    threadgroup float *sh_f, threadgroup int *sh_i, ushort lane, ushort sg)
{
    #define BE_SPEC_AM(OFF, V, I) { \
        float ov = simd_shuffle_down(V, ushort(OFF)); \
        int oi = simd_shuffle_down(I, ushort(OFF)); \
        if (oi >= 0 && ((I) < 0 || ov > (V) || (ov == (V) && oi < (I)))) { (V) = ov; (I) = oi; } \
    }
    BE_SPEC_AM(16, v, id); BE_SPEC_AM(8, v, id); BE_SPEC_AM(4, v, id); BE_SPEC_AM(2, v, id); BE_SPEC_AM(1, v, id);
    if (lane == 0u) { sh_f[sg] = v; sh_i[sg] = id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bv = (lane < 8u) ? sh_f[lane] : -INFINITY;
    int bi = (lane < 8u) ? sh_i[lane] : -1;
    BE_SPEC_AM(4, bv, bi); BE_SPEC_AM(2, bv, bi); BE_SPEC_AM(1, bv, bi);
    #undef BE_SPEC_AM
    out_v = simd_broadcast(bv, 0);
    int res = simd_broadcast(bi, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

template <uint WIDTH, uint STRIDE>
__attribute__((always_inline)) inline void be_spec_bitonic_simd(
    thread float &sv, thread uint &si, ushort tid)
{
    float ov = simd_shuffle_xor(sv, ushort(STRIDE));
    uint oi = simd_shuffle_xor(si, ushort(STRIDE));
    bool want_first = ((uint(tid) & WIDTH) == 0u) == ((uint(tid) & STRIDE) == 0u);
    bool other_better = be_spec_better(ov, oi, sv, si);
    bool self_better  = be_spec_better(sv, si, ov, oi);
    if (want_first ? other_better : self_better) { sv = ov; si = oi; }
}

template <uint WIDTH, uint STRIDE>
__attribute__((always_inline)) inline void be_spec_bitonic_tg(
    threadgroup float *tg_s, threadgroup uint *tg_i,
    thread float &sv, thread uint &si, ushort tid)
{
    tg_s[tid] = sv;
    tg_i[tid] = si;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint partner = uint(tid) ^ STRIDE; /* (partner & 31) == lane for STRIDE >= 32 -> 0 BC! */
    float ov = tg_s[partner];
    uint oi = tg_i[partner];
    bool want_first = ((uint(tid) & WIDTH) == 0u) == ((uint(tid) & STRIDE) == 0u);
    bool other_better = be_spec_better(ov, oi, sv, si);
    bool self_better  = be_spec_better(sv, si, ov, oi);
    if (want_first ? other_better : self_better) { sv = ov; si = oi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

__attribute__((always_inline)) inline void be_spec_bitonic256_desc(
    threadgroup float *tg_s, threadgroup uint *tg_i, ushort tid)
{
    float sv = tg_s[tid];
    uint si = tg_i[tid];
    be_spec_bitonic_simd<2u, 1u>(sv, si, tid);
    be_spec_bitonic_simd<4u, 2u>(sv, si, tid);  be_spec_bitonic_simd<4u, 1u>(sv, si, tid);
    be_spec_bitonic_simd<8u, 4u>(sv, si, tid);  be_spec_bitonic_simd<8u, 2u>(sv, si, tid);  be_spec_bitonic_simd<8u, 1u>(sv, si, tid);
    be_spec_bitonic_simd<16u, 8u>(sv, si, tid); be_spec_bitonic_simd<16u, 4u>(sv, si, tid); be_spec_bitonic_simd<16u, 2u>(sv, si, tid); be_spec_bitonic_simd<16u, 1u>(sv, si, tid);
    be_spec_bitonic_simd<32u, 16u>(sv, si, tid); be_spec_bitonic_simd<32u, 8u>(sv, si, tid); be_spec_bitonic_simd<32u, 4u>(sv, si, tid); be_spec_bitonic_simd<32u, 2u>(sv, si, tid); be_spec_bitonic_simd<32u, 1u>(sv, si, tid);
    be_spec_bitonic_tg<64u, 32u>(tg_s, tg_i, sv, si, tid);
    be_spec_bitonic_simd<64u, 16u>(sv, si, tid); be_spec_bitonic_simd<64u, 8u>(sv, si, tid); be_spec_bitonic_simd<64u, 4u>(sv, si, tid); be_spec_bitonic_simd<64u, 2u>(sv, si, tid); be_spec_bitonic_simd<64u, 1u>(sv, si, tid);
    be_spec_bitonic_tg<128u, 64u>(tg_s, tg_i, sv, si, tid);
    be_spec_bitonic_tg<128u, 32u>(tg_s, tg_i, sv, si, tid);
    be_spec_bitonic_simd<128u, 16u>(sv, si, tid); be_spec_bitonic_simd<128u, 8u>(sv, si, tid); be_spec_bitonic_simd<128u, 4u>(sv, si, tid); be_spec_bitonic_simd<128u, 2u>(sv, si, tid); be_spec_bitonic_simd<128u, 1u>(sv, si, tid);
    be_spec_bitonic_tg<256u, 128u>(tg_s, tg_i, sv, si, tid);
    be_spec_bitonic_tg<256u, 64u>(tg_s, tg_i, sv, si, tid);
    be_spec_bitonic_tg<256u, 32u>(tg_s, tg_i, sv, si, tid);
    be_spec_bitonic_simd<256u, 16u>(sv, si, tid); be_spec_bitonic_simd<256u, 8u>(sv, si, tid); be_spec_bitonic_simd<256u, 4u>(sv, si, tid); be_spec_bitonic_simd<256u, 2u>(sv, si, tid); be_spec_bitonic_simd<256u, 1u>(sv, si, tid);
    tg_s[tid] = sv;
    tg_i[tid] = si;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/* Stage 1: Chunked Exact Top-128 + Full-Vocab Softmax Summary (Grid (chunks, M, 1) x 256, 2.4 KiB TG, GOLD!) */
kernel void be_spec_residual_sample_s1(
    device const float *logits [[buffer(0)]],
    device uint *partial [[buffer(1)]],
    constant BeSpecExactP &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint chunk = tgid.x, row = tgid.y;
    if (chunk >= p.chunks || row >= p.M) return;

    threadgroup float tg_s[256];
    threadgroup uint  tg_i[256];
    threadgroup float sh_f[8];
    threadgroup uint  sh_u[8];
    threadgroup int   sh_i[8];

    uint chunk_len = (p.V + p.chunks - 1u) / p.chunks;
    uint lo = min(chunk * chunk_len, p.V);
    uint hi = min(lo + chunk_len, p.V);
    device const float *lr = logits + ulong(row) * p.V;
    float inv_t = (p.temperature > 0.0f) ? (1.0f / p.temperature) : 1.0f;

    tg_s[tid] = -INFINITY;
    tg_i[tid] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint finite = 0u;
    uint bad_f = 0u;
    float best_s = -INFINITY;
    int best_id = -1;
    float m_t = -INFINITY;
    float sum_t = 0.0f;
    float thresh_s = -INFINITY;
    uint thresh_i = 0xFFFFFFFFu;
    float dropped_max = -INFINITY;

    for (uint base = lo; base < hi; base += 256u) {
        uint v = base + uint(tid);
        float s = -INFINITY;
        if (v < hi) {
            float raw = lr[v];
            if (isnan(raw) || raw == INFINITY) { bad_f = 1u; s = -INFINITY; }
            else s = raw;
        }
        bool valid = (v < hi) && (s != -INFINITY);
        if (valid) {
            finite++;
            if (best_id < 0 || s > best_s || (s == best_s && int(v) < best_id)) { best_s = s; best_id = int(v); }
            if (p.temperature > 0.0f) {
                if (m_t == -INFINITY) { m_t = s; sum_t = 1.0f; }
                else if (s > m_t) { sum_t = sum_t * metal::precise::exp((m_t - s) * inv_t) + 1.0f; m_t = s; }
                else { sum_t += metal::precise::exp((s - m_t) * inv_t); }
            }
        }
        bool beat = valid && be_spec_better(s, v, thresh_s, thresh_i);
        if (valid && !beat) dropped_max = max(dropped_max, s);

        /* Conflict-free 2-half streaming merge: every TG write uses tid or (128+tid) -> 0 BC! */
        uint beat_lo = (tid < kBeSpecTopCap && beat) ? 1u : 0u;
        uint beat_hi = (tid >= kBeSpecTopCap && beat) ? 1u : 0u;
        uint any_lo = be_spec_tg256_sum_u(beat_lo, sh_u, lane, sg);
        if (any_lo != 0u) {
            if (tid < kBeSpecTopCap) {
                tg_s[kBeSpecTopCap + tid] = beat ? s : -INFINITY;
                tg_i[kBeSpecTopCap + tid] = beat ? v : 0xFFFFFFFFu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            be_spec_bitonic256_desc(tg_s, tg_i, tid);
            if (tid == 0u && tg_i[kBeSpecTopCap] != 0xFFFFFFFFu) dropped_max = max(dropped_max, tg_s[kBeSpecTopCap]);
            thresh_s = tg_s[kBeSpecTopCap - 1u];
            thresh_i = tg_i[kBeSpecTopCap - 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint any_hi = be_spec_tg256_sum_u(beat_hi, sh_u, lane, sg);
        if (any_hi != 0u) {
            if (tid >= kBeSpecTopCap) {
                tg_s[tid] = beat ? s : -INFINITY;
                tg_i[tid] = beat ? v : 0xFFFFFFFFu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            be_spec_bitonic256_desc(tg_s, tg_i, tid);
            if (tid == 0u && tg_i[kBeSpecTopCap] != 0xFFFFFFFFu) dropped_max = max(dropped_max, tg_s[kBeSpecTopCap]);
            thresh_s = tg_s[kBeSpecTopCap - 1u];
            thresh_i = tg_i[kBeSpecTopCap - 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint any_bad = be_spec_tg256_sum_u(bad_f, sh_u, lane, sg);
    uint tot_fin = be_spec_tg256_sum_u(finite, sh_u, lane, sg);
    float chunk_top = -INFINITY;
    int chunk_am = be_spec_tg256_argmax(best_s, best_id, chunk_top, sh_f, sh_i, lane, sg);
    float w_t = (p.temperature > 0.0f && m_t != -INFINITY && tot_fin != 0u)
        ? (sum_t * metal::precise::exp((m_t - chunk_top) * inv_t)) : 0.0f;
    float chunk_mass = be_spec_tg256_sum(w_t, sh_f, lane, sg);
    float chunk_drop = be_spec_tg256_max(dropped_max, sh_f, lane, sg);
    uint written = min(tot_fin, kBeSpecTopCap);

    device uint *dst = partial + (ulong(row) * p.chunks + chunk) * kBeSpecPartWords;
    if (tid == 0u) {
        dst[0] = (any_bad != 0u) ? 1u : 0u;
        dst[1] = tot_fin;
        dst[2] = as_type<uint>(chunk_top);
        dst[3] = uint(chunk_am);
        dst[4] = as_type<uint>(chunk_mass);
        dst[5] = as_type<uint>(chunk_drop);
        dst[6] = written;
        dst[7] = 0u;
    }
    if (tid < kBeSpecTopCap) {
        dst[kBeSpecPartHdr + 2u * uint(tid)]      = as_type<uint>(tg_s[tid]);
        dst[kBeSpecPartHdr + 2u * uint(tid) + 1u] = tg_i[tid];
    }
}

/* Stage 2: Merge Chunk Top-128 -> Exact Filtered Distribution (Certified Top-128 OR Exact Full-Vocab Radix!)
 * Grid (M, 1, 1) x 256, 3.3 KiB TG SRAM, 0 BC, 0 B alloca, GOLD! */
kernel void be_spec_residual_sample_s2(
    device const float *logits [[buffer(0)]],
    device const uint *partial [[buffer(1)]],
    device BeSpecRowDist *out_dist [[buffer(2)]],
    device int *out_sampled [[buffer(3)]],
    constant BeSpecExactP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;

    threadgroup float tg_s[256];
    threadgroup uint  tg_i[256];
    threadgroup float s_w[128];
    threadgroup float sh_f[8];
    threadgroup uint  sh_u[8];
    threadgroup int   sh_i[8];
    threadgroup float s_bin[8][17]; /* Odd stride 17 -> 0 BC! */

    device const float *lr = logits + ulong(row) * p.V;
    tg_s[tid] = -INFINITY;
    tg_i[tid] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint finite = 0u;
    float best_s = -INFINITY;
    int best_id = -1;
    float extra_max_t = -INFINITY;
    for (uint c = uint(tid); c < p.chunks; c += 256u) {
        device const uint *src = partial + (ulong(row) * p.chunks + c) * kBeSpecPartWords;
        uint fc = src[1];
        finite += fc;
        if (fc != 0u) {
            float cs = as_type<float>(src[2]);
            int ci = int(src[3]);
            if (best_id < 0 || cs > best_s || (cs == best_s && ci < best_id)) { best_s = cs; best_id = ci; }
            extra_max_t = max(extra_max_t, as_type<float>(src[5]));
        }
    }
    finite = be_spec_tg256_sum_u(finite, sh_u, lane, sg);
    float gmax = -INFINITY;
    int argmax_id = be_spec_tg256_argmax(best_s, best_id, gmax, sh_f, sh_i, lane, sg);
    float extra_max = be_spec_tg256_max(extra_max_t, sh_f, lane, sg);

    /* Greedy limit (temperature <= 0) or empty finite vocab -> exact 0-ULP argmax! */
    if (p.temperature <= 0.0f || finite == 0u || argmax_id < 0) {
        if (tid == 0u) {
            int ans = (argmax_id >= 0) ? argmax_id : 0;
            out_dist[row].count = 1u;
            out_dist[row].certified = 1u;
            out_dist[row].gmax = gmax;
            out_dist[row].total_w = 1.0f;
            out_dist[row].cut_key = 0u;
            out_dist[row].tie_keep = 0u;
            out_dist[row].renorm_inv = 1.0f;
            out_dist[row].sampled_id = ans;
            out_dist[row].ids[0] = ans;
            out_dist[row].probs[0] = 1.0f;
            out_sampled[row] = ans;
        }
        return;
    }

    float inv_t = 1.0f / p.temperature;
    float total_w = 0.0f;
    for (uint c = uint(tid); c < p.chunks; c += 256u) {
        device const uint *src = partial + (ulong(row) * p.chunks + c) * kBeSpecPartWords;
        if (src[1] != 0u) {
            float cs = as_type<float>(src[2]);
            float cm = as_type<float>(src[4]);
            total_w += cm * metal::precise::exp((cs - gmax) * inv_t);
        }
    }
    total_w = be_spec_tg256_sum(total_w, sh_f, lane, sg);

    /* Merge per-chunk Top-128 lists into global Top-128 */
    bool have_first = false;
    for (uint c = 0u; c < p.chunks; ++c) {
        device const uint *src = partial + (ulong(row) * p.chunks + c) * kBeSpecPartWords;
        uint cnt = src[6];
        if (cnt == 0u) continue;
        float c_max = as_type<float>(src[2]);
        if (!have_first) {
            if (tid < kBeSpecTopCap) {
                if (tid < cnt) {
                    tg_s[tid] = as_type<float>(src[kBeSpecPartHdr + 2u * uint(tid)]);
                    tg_i[tid] = src[kBeSpecPartHdr + 2u * uint(tid) + 1u];
                } else {
                    tg_s[tid] = -INFINITY; tg_i[tid] = 0xFFFFFFFFu;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            have_first = true;
            continue;
        }
        if (tg_i[kBeSpecTopCap - 1u] != 0xFFFFFFFFu &&
            be_spec_float_key(c_max) < be_spec_float_key(tg_s[kBeSpecTopCap - 1u])) {
            extra_max = max(extra_max, c_max);
            continue;
        }
        if (tid < kBeSpecTopCap) {
            if (tid < cnt) {
                tg_s[kBeSpecTopCap + tid] = as_type<float>(src[kBeSpecPartHdr + 2u * uint(tid)]);
                tg_i[kBeSpecTopCap + tid] = src[kBeSpecPartHdr + 2u * uint(tid) + 1u];
            } else {
                tg_s[kBeSpecTopCap + tid] = -INFINITY; tg_i[kBeSpecTopCap + tid] = 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        be_spec_bitonic256_desc(tg_s, tg_i, tid);
        if (tg_i[kBeSpecTopCap] != 0xFFFFFFFFu) extra_max = max(extra_max, tg_s[kBeSpecTopCap]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint k_cnt = min(finite, kBeSpecTopCap);
    float w_loc = (tid < k_cnt) ? metal::precise::exp((tg_s[tid] - gmax) * inv_t) : 0.0f;
    bool pass_minp = (tid == 0u) || (p.min_p <= 0.0f) || (w_loc >= p.min_p);
    float w128_mp = be_spec_tg256_sum((tid < k_cnt && pass_minp) ? w_loc : 0.0f, sh_f, lane, sg);
    bool topk_fits = (p.top_k > 0u && p.top_k <= kBeSpecTopCap);
    bool minp_cuts_tail = (p.min_p > 0.0f) &&
        (extra_max == -INFINITY || metal::precise::exp((extra_max - gmax) * inv_t) < p.min_p);
    bool no_tie = (finite <= kBeSpecTopCap) || (extra_max == -INFINITY) ||
                  (be_spec_float_key(tg_s[kBeSpecTopCap - 1u]) > be_spec_float_key(extra_max));
    bool topp_fits = (p.top_k == 0u) && (p.top_p > 0.0f && p.top_p < 1.0f) && no_tie &&
                     (w128_mp >= (p.top_p + 1e-5f) * total_w);
    bool certified = (finite <= kBeSpecTopCap) || topk_fits || minp_cuts_tail || topp_fits;

    uint4 rnd = be_spec_philox4x32(
        uint4(row, p.channel, p.step_lo, p.step_hi),
        uint2(p.seed_lo, p.seed_hi));
    float u_draw = be_spec_u01(rnd.x);

    if (certified) {
        if (tid < kBeSpecTopCap) {
            uint lim = (p.top_k > 0u) ? min(p.top_k, k_cnt) : k_cnt;
            s_w[tid] = (tid < lim && pass_minp) ? w_loc : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint lim = (p.top_k > 0u) ? min(p.top_k, k_cnt) : k_cnt;
            float z_mp = 0.0f;
            for (uint i = 0u; i < lim; ++i) z_mp += s_w[i];
            uint keep = lim;
            float z_fin = z_mp;
            if (p.top_p > 0.0f && p.top_p < 1.0f && z_mp > 0.0f) {
                /* z_mp is the weight of these 128 only; without top_k and min_p the cut is a share of all */
                float target_m = p.top_p * ((p.top_k == 0u && p.min_p <= 0.0f) ? total_w : z_mp);
                float cum = 0.0f;
                keep = 0u;
                for (uint i = 0u; i < lim; ++i) {
                    if (s_w[i] <= 0.0f) continue;
                    cum += s_w[i];
                    keep = i + 1u;
                    if (cum >= target_m) break;
                }
                if (keep == 0u) keep = 1u;
                z_fin = 0.0f;
                for (uint i = 0u; i < keep; ++i) z_fin += s_w[i];
            }
            if (z_fin <= 0.0f) { s_w[0] = 1.0f; keep = 1u; z_fin = 1.0f; }
            float inv_z = 1.0f / z_fin;
            uint out_n = 0u;
            int chosen = int(tg_i[0]);
            float cdf = 0.0f;
            bool picked = false;
            for (uint i = 0u; i < keep; ++i) {
                if (s_w[i] <= 0.0f || tg_i[i] == 0xFFFFFFFFu) continue;
                float pr = s_w[i] * inv_z;
                out_dist[row].ids[out_n] = int(tg_i[i]);
                out_dist[row].probs[out_n] = pr;
                cdf += pr;
                if (!picked && u_draw <= cdf) { chosen = int(tg_i[i]); picked = true; }
                out_n++;
            }
            if (out_n == 0u) {
                out_dist[row].ids[0] = argmax_id;
                out_dist[row].probs[0] = 1.0f;
                out_n = 1u;
                chosen = argmax_id;
            }
            out_dist[row].count = out_n;
            out_dist[row].certified = 1u;
            out_dist[row].gmax = gmax;
            out_dist[row].total_w = total_w;
            out_dist[row].cut_key = 0u;
            out_dist[row].tie_keep = 0u;
            out_dist[row].renorm_inv = inv_z;
            out_dist[row].sampled_id = chosen;
            out_sampled[row] = chosen;
        }
        return;
    }

    /* Exact Uncertified Full-Vocab Radix Path (top_k > 128 or flat distribution > 128 nucleus) */
    uint cut_key = 0u;
    uint tie_keep = 0xFFFFFFFFu;

    /* Step A: Exact Top-K descending 4-bit radix select when top_k > 128 */
    if (p.top_k > 0u && p.top_k < finite) {
        uint pref = 0u, mask = 0u, need = p.top_k;
        for (int shift = 28; shift >= 0; shift -= 4) {
            if (lane < 16u) s_bin[sg][lane] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c0=0u,c1=0u,c2=0u,c3=0u,c4=0u,c5=0u,c6=0u,c7=0u;
            uint c8=0u,c9=0u,c10=0u,c11=0u,c12=0u,c13=0u,c14=0u,c15=0u;
            for (uint v = uint(tid); v < p.V; v += 256u) {
                float s = lr[v];
                if (!isfinite(s)) continue;
                uint ky = be_spec_float_key(s);
                if ((ky & mask) == pref) {
                    uint d = (ky >> shift) & 15u;
                    if (d==0u) c0++; else if (d==1u) c1++; else if (d==2u) c2++; else if (d==3u) c3++;
                    else if (d==4u) c4++; else if (d==5u) c5++; else if (d==6u) c6++; else if (d==7u) c7++;
                    else if (d==8u) c8++; else if (d==9u) c9++; else if (d==10u) c10++; else if (d==11u) c11++;
                    else if (d==12u) c12++; else if (d==13u) c13++; else if (d==14u) c14++; else c15++;
                }
            }
            uint s0=simd_sum(c0),s1=simd_sum(c1),s2=simd_sum(c2),s3=simd_sum(c3);
            uint s4=simd_sum(c4),s5=simd_sum(c5),s6=simd_sum(c6),s7=simd_sum(c7);
            uint s8=simd_sum(c8),s9=simd_sum(c9),s10=simd_sum(c10),s11=simd_sum(c11);
            uint s12=simd_sum(c12),s13=simd_sum(c13),s14=simd_sum(c14),s15=simd_sum(c15);
            if (lane == 0u) {
                s_bin[sg][0]=float(s0); s_bin[sg][1]=float(s1); s_bin[sg][2]=float(s2); s_bin[sg][3]=float(s3);
                s_bin[sg][4]=float(s4); s_bin[sg][5]=float(s5); s_bin[sg][6]=float(s6); s_bin[sg][7]=float(s7);
                s_bin[sg][8]=float(s8); s_bin[sg][9]=float(s9); s_bin[sg][10]=float(s10); s_bin[sg][11]=float(s11);
                s_bin[sg][12]=float(s12); s_bin[sg][13]=float(s13); s_bin[sg][14]=float(s14); s_bin[sg][15]=float(s15);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, pick_d = 0u, pick_n = need;
                for (int d = 15; d >= 0; --d) {
                    uint tot_d = 0u;
                    for (uint g = 0u; g < 8u; ++g) tot_d += uint(s_bin[g][uint(d)]);
                    if (acc + tot_d >= need || d == 0) { pick_d = uint(d); pick_n = need - acc; break; }
                    acc += tot_d;
                }
                sh_u[0] = pick_d; sh_u[1] = pick_n;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pref |= sh_u[0] << shift;
            mask |= 15u << shift;
            need = sh_u[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cut_key = pref;
        tie_keep = need;
    }

    /* Step B: Exact Z after top_k + min_p */
    float z_mp = 0.0f;
    uint seen_tie = 0u;
    for (uint base = 0u; base < p.V; base += 256u) {
        uint v = base + uint(tid);
        float s = (v < p.V) ? lr[v] : -INFINITY;
        bool fin = (v < p.V) && isfinite(s);
        uint ky = fin ? be_spec_float_key(s) : 0u;
        bool is_tie = fin && (ky == cut_key);
        uint tc = 0u;
        uint tr = seen_tie + be_spec_tg256_rank(is_tie, tc, sh_u, lane, sg);
        seen_tie += tc;
        bool live = fin && ((ky > cut_key) || (is_tie && tr < tie_keep));
        if (live) {
            float w = metal::precise::exp((s - gmax) * inv_t);
            if (p.min_p <= 0.0f || w >= p.min_p || int(v) == argmax_id) z_mp += w;
        }
    }
    z_mp = be_spec_tg256_sum(z_mp, sh_f, lane, sg);

    /* Step C: Exact Top-P descending 4-bit radix cumulative mass search */
    if (p.top_p > 0.0f && p.top_p < 1.0f && z_mp > 0.0f) {
        float target_m = p.top_p * z_mp;
        uint pref = 0u, mask = 0u;
        float acc_m = 0.0f;
        for (int shift = 28; shift >= 0; shift -= 4) {
            float b0=0.0f,b1=0.0f,b2=0.0f,b3=0.0f,b4=0.0f,b5=0.0f,b6=0.0f,b7=0.0f;
            float b8=0.0f,b9=0.0f,b10=0.0f,b11=0.0f,b12=0.0f,b13=0.0f,b14=0.0f,b15=0.0f;
            uint st_tie = 0u;
            for (uint base = 0u; base < p.V; base += 256u) {
                uint v = base + uint(tid);
                float s = (v < p.V) ? lr[v] : -INFINITY;
                bool fin = (v < p.V) && isfinite(s);
                uint ky = fin ? be_spec_float_key(s) : 0u;
                bool is_tie = fin && (ky == cut_key);
                uint tc = 0u;
                uint tr = st_tie + be_spec_tg256_rank(is_tie, tc, sh_u, lane, sg);
                st_tie += tc;
                bool live = fin && ((ky > cut_key) || (is_tie && tr < tie_keep));
                if (live && (ky & mask) == pref) {
                    float w = metal::precise::exp((s - gmax) * inv_t);
                    if (p.min_p <= 0.0f || w >= p.min_p || int(v) == argmax_id) {
                        uint d = (ky >> shift) & 15u;
                        if (d==0u) b0+=w; else if (d==1u) b1+=w; else if (d==2u) b2+=w; else if (d==3u) b3+=w;
                        else if (d==4u) b4+=w; else if (d==5u) b5+=w; else if (d==6u) b6+=w; else if (d==7u) b7+=w;
                        else if (d==8u) b8+=w; else if (d==9u) b9+=w; else if (d==10u) b10+=w; else if (d==11u) b11+=w;
                        else if (d==12u) b12+=w; else if (d==13u) b13+=w; else if (d==14u) b14+=w; else b15+=w;
                    }
                }
            }
            float r0=simd_sum(b0),r1=simd_sum(b1),r2=simd_sum(b2),r3=simd_sum(b3);
            float r4=simd_sum(b4),r5=simd_sum(b5),r6=simd_sum(b6),r7=simd_sum(b7);
            float r8=simd_sum(b8),r9=simd_sum(b9),r10=simd_sum(b10),r11=simd_sum(b11);
            float r12=simd_sum(b12),r13=simd_sum(b13),r14=simd_sum(b14),r15=simd_sum(b15);
            if (lane == 0u) {
                s_bin[sg][0]=r0; s_bin[sg][1]=r1; s_bin[sg][2]=r2; s_bin[sg][3]=r3;
                s_bin[sg][4]=r4; s_bin[sg][5]=r5; s_bin[sg][6]=r6; s_bin[sg][7]=r7;
                s_bin[sg][8]=r8; s_bin[sg][9]=r9; s_bin[sg][10]=r10; s_bin[sg][11]=r11;
                s_bin[sg][12]=r12; s_bin[sg][13]=r13; s_bin[sg][14]=r14; s_bin[sg][15]=r15;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float run = acc_m;
                uint pick_d = 0u;
                float pick_base = acc_m;
                for (int d = 15; d >= 0; --d) {
                    float td = 0.0f;
                    for (uint g = 0u; g < 8u; ++g) td += s_bin[g][uint(d)];
                    if (run + td >= target_m || d == 0) { pick_d = uint(d); pick_base = run; break; }
                    run += td;
                }
                sh_u[0] = pick_d;
                sh_f[0] = pick_base;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pref |= sh_u[0] << shift;
            mask |= 15u << shift;
            acc_m = sh_f[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        /* Determine exact number of tie tokens needed at key == pref */
        float tie_w = 0.0f;
        uint tie_cnt = 0u;
        float above_m = 0.0f;
        for (uint v = uint(tid); v < p.V; v += 256u) {
            float s = lr[v];
            if (!isfinite(s)) continue;
            uint ky = be_spec_float_key(s);
            float w = metal::precise::exp((s - gmax) * inv_t);
            if (p.min_p > 0.0f && w < p.min_p && int(v) != argmax_id) continue;
            if (ky > pref) above_m += w;
            else if (ky == pref) { tie_cnt++; tie_w = max(tie_w, w); }
        }
        above_m = be_spec_tg256_sum(above_m, sh_f, lane, sg);
        tie_cnt = be_spec_tg256_sum_u(tie_cnt, sh_u, lane, sg);
        tie_w = be_spec_tg256_max(tie_w, sh_f, lane, sg);
        uint need_ties = (tie_w > 0.0f && target_m > above_m)
            ? uint(ceil((target_m - above_m) / tie_w)) : 0u;
        if (above_m <= 0.0f && need_ties == 0u && tie_cnt > 0u) need_ties = 1u;
        if (need_ties > tie_cnt) need_ties = tie_cnt;
        if (pref > cut_key) { cut_key = pref; tie_keep = need_ties; }
        else if (pref == cut_key) { tie_keep = min(tie_keep, need_ties); }
    }

    /* Step D: Final exact Z_final & parallel block-prefix-sum Inverse-CDF draw */
    float z_fin = 0.0f;
    uint st2 = 0u;
    for (uint base = 0u; base < p.V; base += 256u) {
        uint v = base + uint(tid);
        float s = (v < p.V) ? lr[v] : -INFINITY;
        bool fin = (v < p.V) && isfinite(s);
        uint ky = fin ? be_spec_float_key(s) : 0u;
        bool is_tie = fin && (ky == cut_key);
        uint tc = 0u;
        uint tr = st2 + be_spec_tg256_rank(is_tie, tc, sh_u, lane, sg);
        st2 += tc;
        bool live = fin && ((ky > cut_key) || (is_tie && tr < tie_keep));
        if (live) {
            float w = metal::precise::exp((s - gmax) * inv_t);
            if (p.min_p <= 0.0f || w >= p.min_p || int(v) == argmax_id) z_fin += w;
        }
    }
    z_fin = be_spec_tg256_sum(z_fin, sh_f, lane, sg);
    float inv_zf = (z_fin > 0.0f) ? (1.0f / z_fin) : 1.0f;
    float target_u = u_draw * z_fin;
    float run_cdf = 0.0f;
    int chosen = argmax_id;
    bool found = false;
    uint st3 = 0u;
    for (uint base = 0u; base < p.V; base += 256u) {
        uint v = base + uint(tid);
        float s = (v < p.V) ? lr[v] : -INFINITY;
        bool fin = (v < p.V) && isfinite(s);
        uint ky = fin ? be_spec_float_key(s) : 0u;
        bool is_tie = fin && (ky == cut_key);
        uint tc = 0u;
        uint tr = st3 + be_spec_tg256_rank(is_tie, tc, sh_u, lane, sg);
        st3 += tc;
        float w = 0.0f;
        if (fin && ((ky > cut_key) || (is_tie && tr < tie_keep))) {
            float ww = metal::precise::exp((s - gmax) * inv_t);
            if (p.min_p <= 0.0f || ww >= p.min_p || int(v) == argmax_id) w = ww;
        }
        /* Inclusive prefix sum across 256 threads */
        float sg_incl = simd_prefix_inclusive_sum(w);
        if (lane == 31u) sh_f[sg] = sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gc = (lane < 8u) ? sh_f[lane] : 0.0f;
        float sg_before = simd_prefix_exclusive_sum(gc);
        float blk_tot = simd_sum(gc);
        float my_cdf = run_cdf + simd_broadcast(sg_before, sg) + sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!found && run_cdf + blk_tot >= target_u) {
            bool hit = (w > 0.0f) && (my_cdf >= target_u);
            uint hit_v = hit ? v : 0xFFFFFFFFu;
            uint sg_m = simd_min(hit_v);
            if (lane == 0u) sh_u[sg] = sg_m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint g_min = simd_min((lane < 8u) ? sh_u[lane] : 0xFFFFFFFFu);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (g_min != 0xFFFFFFFFu) { chosen = int(g_min); found = true; }
        }
        run_cdf += blk_tot;
    }

    if (tid == 0u) {
        out_dist[row].count = 0u;
        out_dist[row].certified = 0u;
        out_dist[row].gmax = gmax;
        out_dist[row].total_w = total_w;
        out_dist[row].cut_key = cut_key;
        out_dist[row].tie_keep = tie_keep;
        out_dist[row].renorm_inv = inv_zf;
        out_dist[row].sampled_id = chosen;
        out_sampled[row] = chosen;
    }
}

/* Exact Single-Command-Buffer Leviathan-Chen Speculative Rejection + Normalized Residual Sampler!
 * Grid (1, 1, 1) x 256 threads, 2.7 KiB TG SRAM, 0 BC, 0 B alloca, GOLD!
 * Zero host-GPU stalls across all K draft positions + bonus/correction token! */
kernel void be_spec_exact_reject_sample(
    device const BeSpecRowDist *target_dists [[buffer(0)]], /* [K + 1] */
    device const BeSpecRowDist *draft_dists [[buffer(1)]],  /* [K] (optional when has_draft_dist == 0) */
    device const float *target_logits [[buffer(2)]],        /* [K + 1, V] (only read if !certified) */
    device const float *draft_logits [[buffer(3)]],         /* [K, V] (only read if !certified) */
    device const int *draft_ids [[buffer(4)]],              /* [K] */
    device int *out_tokens [[buffer(5)]],                   /* [K + 1] */
    device uint *out_meta [[buffer(6)]],                    /* [4]: accepted, emitted, reject_pos, status */
    constant BeSpecExactP &p [[buffer(7)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup int   s_pid[128];
    threadgroup float s_pp[128];
    threadgroup int   s_qid[128];
    threadgroup float s_qp[128];
    threadgroup float s_rv[128];
    threadgroup float sh_f[8];
    threadgroup uint  sh_u[8];
    threadgroup uint  s_ctrl[5]; /* 0=accepted, 1=emitted, 2=reject_pos, 3..4=ping-pong stopped */

    if (tid == 0u) { s_ctrl[0] = 0u; s_ctrl[1] = 0u; s_ctrl[2] = p.K; s_ctrl[3] = 0u; s_ctrl[4] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos <= p.K; ++pos) {
        uint stop_cur = 3u + (pos & 1u);
        uint stop_nxt = 3u + ((pos + 1u) & 1u);
        if (s_ctrl[stop_cur] != 0u) break;

        /* 1. Greedy limit (temperature <= 0): exact 0-ULP argmax match! */
        if (p.temperature <= 0.0f) {
            if (tid == 0u) {
                int t_tok = target_dists[pos].sampled_id;
                if (pos < p.K && draft_ids[pos] == t_tok) {
                    out_tokens[pos] = t_tok;
                    s_ctrl[0] = pos + 1u;
                    s_ctrl[stop_nxt] = 0u;
                } else {
                    out_tokens[pos] = t_tok;
                    s_ctrl[1] = pos + 1u;
                    s_ctrl[2] = pos;
                    s_ctrl[stop_nxt] = 1u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        /* 2. Non-greedy exact Leviathan-Chen rejection sampling (KL = 0, 0 bias!) */
        uint4 rnd = be_spec_philox4x32(
            uint4(pos, 0x52454A31u, p.step_lo, p.step_hi),
            uint2(p.seed_lo, p.seed_hi));
        float u_acc = be_spec_u01(rnd.x);
        float u_res = be_spec_u01(rnd.y);

        /* Bonus slot pos == K: all K drafts accepted -> sample exact bonus token from p_K! */
        if (pos == p.K) {
            bool t_cert = (target_dists[pos].certified != 0u);
            if (t_cert) {
                if (tid == 0u) {
                    uint np = target_dists[pos].count;
                    float cdf = 0.0f;
                    int chosen = (np > 0u) ? target_dists[pos].ids[0] : target_dists[pos].sampled_id;
                    for (uint i = 0u; i < np; ++i) {
                        if (target_dists[pos].probs[i] <= 0.0f) continue;
                        cdf += target_dists[pos].probs[i];
                        chosen = target_dists[pos].ids[i];
                        if (u_res < cdf) break;
                    }
                    out_tokens[pos] = chosen;
                    s_ctrl[1] = pos + 1u;
                    s_ctrl[2] = pos;
                    s_ctrl[stop_nxt] = 1u;
                }
            } else {
                /* Uncertified bonus draw using u_res via exact full-vocab CDF */
                device const float *tl = target_logits + ulong(pos) * p.V;
                float gmax = target_dists[pos].gmax;
                uint ck = target_dists[pos].cut_key, tk = target_dists[pos].tie_keep;
                float inv_z = target_dists[pos].renorm_inv, inv_t = 1.0f / p.temperature;
                float run_c = 0.0f;
                int chosen = target_dists[pos].sampled_id;
                bool found = false;
                uint st = 0u;
                for (uint base = 0u; base < p.V; base += 256u) {
                    uint v = base + uint(tid);
                    float s = (v < p.V) ? tl[v] : -INFINITY;
                    bool fin = (v < p.V) && isfinite(s);
                    uint ky = fin ? be_spec_float_key(s) : 0u;
                    bool is_t = fin && (ky == ck);
                    uint tc = 0u;
                    uint tr = st + be_spec_tg256_rank(is_t, tc, sh_u, lane, sg);
                    st += tc;
                    float pr = 0.0f;
                    if (fin && ((ky > ck) || (is_t && tr < tk))) {
                        float ww = metal::precise::exp((s - gmax) * inv_t);
                        if (p.min_p <= 0.0f || ww >= p.min_p || int(v) == target_dists[pos].sampled_id) pr = ww * inv_z;
                    }
                    float sg_i = simd_prefix_inclusive_sum(pr);
                    if (lane == 31u) sh_f[sg] = sg_i;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float gc = (lane < 8u) ? sh_f[lane] : 0.0f;
                    float sg_b = simd_prefix_exclusive_sum(gc);
                    float bt = simd_sum(gc);
                    float mc = run_c + simd_broadcast(sg_b, sg) + sg_i;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (!found && run_c + bt >= u_res) {
                        uint hv = (pr > 0.0f && mc >= u_res) ? v : 0xFFFFFFFFu;
                        uint sm = simd_min(hv);
                        if (lane == 0u) sh_u[sg] = sm;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint gm = simd_min((lane < 8u) ? sh_u[lane] : 0xFFFFFFFFu);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (gm != 0xFFFFFFFFu) { chosen = int(gm); found = true; }
                    }
                    run_c += bt;
                }
                if (tid == 0u) {
                    out_tokens[pos] = chosen;
                    s_ctrl[1] = pos + 1u;
                    s_ctrl[2] = pos;
                    s_ctrl[stop_nxt] = 1u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }

        /* Draft position pos < K */
        int x = draft_ids[pos];
        bool t_cert = (target_dists[pos].certified != 0u);
        bool d_cert = (p.has_draft_dist == 0u) || (draft_dists[pos].certified != 0u);

        if (t_cert && d_cert) {
            uint np = target_dists[pos].count;
            uint nq = (p.has_draft_dist != 0u) ? draft_dists[pos].count : 1u;
            if (tid < 128u) {
                s_pid[tid] = (tid < np) ? target_dists[pos].ids[tid] : -1;
                s_pp[tid]  = (tid < np) ? target_dists[pos].probs[tid] : 0.0f;
                if (p.has_draft_dist != 0u) {
                    s_qid[tid] = (tid < nq) ? draft_dists[pos].ids[tid] : -1;
                    s_qp[tid]  = (tid < nq) ? draft_dists[pos].probs[tid] : 0.0f;
                } else {
                    s_qid[tid] = (tid == 0u) ? x : -1;
                    s_qp[tid]  = (tid == 0u && x >= 0) ? 1.0f : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* Parallel exact lookup of p(x) and q(x) + strict acceptance test p(x) > 0 && u_acc * q(x) < p(x) */
            float px_loc = (tid < np && s_pid[tid] == x) ? s_pp[tid] : 0.0f;
            float qx_loc = (tid < nq && s_qid[tid] == x) ? s_qp[tid] : 0.0f;
            float px = be_spec_tg256_sum(px_loc, sh_f, lane, sg);
            float qx = be_spec_tg256_sum(qx_loc, sh_f, lane, sg);

            bool accepted = (x >= 0 && uint(x) < p.V) && (px > 0.0f) && (u_acc * qx < px);
            if (accepted) {
                if (tid == 0u) {
                    out_tokens[pos] = x;
                    s_ctrl[0] = pos + 1u;
                    s_ctrl[stop_nxt] = 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            /* First rejection at pos: compute exact residual r(v) = max(0, p(v) - q(v)) / Z in parallel! */
            float rv = 0.0f;
            if (tid < np) {
                int pid = s_pid[tid];
                float qv = 0.0f;
                for (uint j = 0u; j < nq; ++j) {
                    if (s_qid[j] == pid) { qv = s_qp[j]; break; }
                }
                rv = max(0.0f, s_pp[tid] - qv);
                s_rv[tid] = rv;
            }
            float z_r = be_spec_tg256_sum(rv, sh_f, lane, sg);
            if (tid == 0u) {
                int chosen = (np > 0u) ? s_pid[0] : 0;
                if (z_r > 1e-12f) {
                    float target_r = u_res * z_r;
                    float cdf = 0.0f;
                    for (uint i = 0u; i < np; ++i) {
                        if (s_rv[i] <= 0.0f) continue;
                        cdf += s_rv[i];
                        chosen = s_pid[i];
                        if (target_r < cdf) break;
                    }
                } else {
                    float cdf = 0.0f;
                    for (uint i = 0u; i < np; ++i) {
                        if (s_pp[i] <= 0.0f) continue;
                        cdf += s_pp[i];
                        chosen = s_pid[i];
                        if (u_res < cdf) break;
                    }
                }
                out_tokens[pos] = chosen;
                s_ctrl[1] = pos + 1u;
                s_ctrl[2] = pos;
                s_ctrl[stop_nxt] = 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }

        /* Uncertified Full-Vocab Exact Leviathan-Chen Rejection + Residual Path */
        {
            device const float *tl = target_logits + ulong(pos) * p.V;
            device const float *dl = (p.has_draft_dist != 0u) ? (draft_logits + ulong(pos) * p.V) : tl;
            float inv_t = 1.0f / p.temperature;
            float tgmax = target_dists[pos].gmax, tinvz = target_dists[pos].renorm_inv;
            uint tck = target_dists[pos].cut_key, ttk = target_dists[pos].tie_keep;
            float dgmax = (p.has_draft_dist != 0u) ? draft_dists[pos].gmax : 0.0f;
            float dinvz = (p.has_draft_dist != 0u) ? draft_dists[pos].renorm_inv : 1.0f;
            uint dck = (p.has_draft_dist != 0u) ? draft_dists[pos].cut_key : 0u;
            uint dtk = (p.has_draft_dist != 0u) ? draft_dists[pos].tie_keep : 0u;

            /* Pass 1: exact p(x), q(x), and residual partition Z_r = sum_v max(0, p(v) - q(v)) */
            float px_l = 0.0f, qx_l = 0.0f, zr_l = 0.0f;
            uint st_t = 0u, st_d = 0u;
            for (uint base = 0u; base < p.V; base += 256u) {
                uint v = base + uint(tid);
                bool in_v = (v < p.V);
                float ts = in_v ? tl[v] : -INFINITY;
                bool tfin = in_v && isfinite(ts);
                uint tky = tfin ? be_spec_float_key(ts) : 0u;
                bool tis_t = tfin && (tky == tck);
                uint ttc = 0u;
                uint ttr = st_t + be_spec_tg256_rank(tis_t, ttc, sh_u, lane, sg);
                st_t += ttc;
                float pv = 0.0f;
                if (t_cert) {
                    uint np = target_dists[pos].count;
                    for (uint i = 0u; i < np; ++i) if (target_dists[pos].ids[i] == int(v)) { pv = target_dists[pos].probs[i]; break; }
                } else if (tfin && ((tky > tck) || (tis_t && ttr < ttk))) {
                    float ww = metal::precise::exp((ts - tgmax) * inv_t);
                    if (p.min_p <= 0.0f || ww >= p.min_p) pv = ww * tinvz;
                }

                float qv = 0.0f;
                if (p.has_draft_dist == 0u) {
                    qv = (in_v && int(v) == x) ? 1.0f : 0.0f;
                } else if (d_cert) {
                    uint nq = draft_dists[pos].count;
                    for (uint i = 0u; i < nq; ++i) if (draft_dists[pos].ids[i] == int(v)) { qv = draft_dists[pos].probs[i]; break; }
                } else {
                    float ds = in_v ? dl[v] : -INFINITY;
                    bool dfin = in_v && isfinite(ds);
                    uint dky = dfin ? be_spec_float_key(ds) : 0u;
                    bool dis_t = dfin && (dky == dck);
                    uint dtc = 0u;
                    uint dtr = st_d + be_spec_tg256_rank(dis_t, dtc, sh_u, lane, sg);
                    st_d += dtc;
                    if (dfin && ((dky > dck) || (dis_t && dtr < dtk))) {
                        float ww = metal::precise::exp((ds - dgmax) * inv_t);
                        if (p.min_p <= 0.0f || ww >= p.min_p) qv = ww * dinvz;
                    }
                }
                if (in_v && int(v) == x) { px_l = pv; qx_l = qv; }
                if (in_v) zr_l += max(0.0f, pv - qv);
            }
            float px = be_spec_tg256_sum(px_l, sh_f, lane, sg);
            float qx = be_spec_tg256_sum(qx_l, sh_f, lane, sg);
            float z_r = be_spec_tg256_sum(zr_l, sh_f, lane, sg);

            if (x >= 0 && uint(x) < p.V && px > 0.0f && u_acc * qx < px) {
                if (tid == 0u) { out_tokens[pos] = x; s_ctrl[0] = pos + 1u; s_ctrl[stop_nxt] = 0u; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            /* Pass 2: exact inverse-CDF sample from residual max(0, p(v) - q(v)) / z_r */
            float target_r = u_res * z_r;
            float run_c = 0.0f;
            int chosen = target_dists[pos].sampled_id;
            bool found = false;
            st_t = 0u; st_d = 0u;
            for (uint base = 0u; base < p.V; base += 256u) {
                uint v = base + uint(tid);
                bool in_v = (v < p.V);
                float ts = in_v ? tl[v] : -INFINITY;
                bool tfin = in_v && isfinite(ts);
                uint tky = tfin ? be_spec_float_key(ts) : 0u;
                bool tis_t = tfin && (tky == tck);
                uint ttc = 0u;
                uint ttr = st_t + be_spec_tg256_rank(tis_t, ttc, sh_u, lane, sg);
                st_t += ttc;
                float pv = 0.0f;
                if (t_cert) {
                    uint np = target_dists[pos].count;
                    for (uint i = 0u; i < np; ++i) if (target_dists[pos].ids[i] == int(v)) { pv = target_dists[pos].probs[i]; break; }
                } else if (tfin && ((tky > tck) || (tis_t && ttr < ttk))) {
                    float ww = metal::precise::exp((ts - tgmax) * inv_t);
                    if (p.min_p <= 0.0f || ww >= p.min_p) pv = ww * tinvz;
                }
                float qv = 0.0f;
                if (p.has_draft_dist == 0u) {
                    qv = (in_v && int(v) == x) ? 1.0f : 0.0f;
                } else if (d_cert) {
                    uint nq = draft_dists[pos].count;
                    for (uint i = 0u; i < nq; ++i) if (draft_dists[pos].ids[i] == int(v)) { qv = draft_dists[pos].probs[i]; break; }
                } else {
                    float ds = in_v ? dl[v] : -INFINITY;
                    bool dfin = in_v && isfinite(ds);
                    uint dky = dfin ? be_spec_float_key(ds) : 0u;
                    bool dis_t = dfin && (dky == dck);
                    uint dtc = 0u;
                    uint dtr = st_d + be_spec_tg256_rank(dis_t, dtc, sh_u, lane, sg);
                    st_d += dtc;
                    if (dfin && ((dky > dck) || (dis_t && dtr < dtk))) {
                        float ww = metal::precise::exp((ds - dgmax) * inv_t);
                        if (p.min_p <= 0.0f || ww >= p.min_p) qv = ww * dinvz;
                    }
                }
                float rv = in_v ? ((z_r > 1e-12f) ? max(0.0f, pv - qv) : pv) : 0.0f;
                float sg_i = simd_prefix_inclusive_sum(rv);
                if (lane == 31u) sh_f[sg] = sg_i;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float gc = (lane < 8u) ? sh_f[lane] : 0.0f;
                float sg_b = simd_prefix_exclusive_sum(gc);
                float bt = simd_sum(gc);
                float mc = run_c + simd_broadcast(sg_b, sg) + sg_i;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!found && run_c + bt >= target_r) {
                    uint hv = (rv > 0.0f && mc >= target_r) ? v : 0xFFFFFFFFu;
                    uint sm = simd_min(hv);
                    if (lane == 0u) sh_u[sg] = sm;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint gm = simd_min((lane < 8u) ? sh_u[lane] : 0xFFFFFFFFu);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (gm != 0xFFFFFFFFu) { chosen = int(gm); found = true; }
                }
                run_c += bt;
            }
            if (tid == 0u) {
                out_tokens[pos] = chosen;
                s_ctrl[1] = pos + 1u;
                s_ctrl[2] = pos;
                s_ctrl[stop_nxt] = 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }
    }

    if (tid == 0u) {
        out_meta[0] = s_ctrl[0];
        out_meta[1] = s_ctrl[1];
        out_meta[2] = s_ctrl[2];
        out_meta[3] = 0u;
    }
}

/* ============================================================================
 * Wave 22C: Y-Tree Parallel Multi-Branch Draft Verification (B = 2..4 branches,
 *           1-Simdgroup 0 B TG SRAM, 0 BC, 0 B alloca, GOLD!)
 *   Evaluates all <= 32 tree nodes in ONE single-simdgroup bitwise ancestor-ballot
 *   pass, picks deepest verified branch, and emits compaction mask + path indices!
 * ============================================================================ */
struct BeSpecYTreeP {
    uint total_nodes;
    uint num_branches;
    uint use_accept_flags;
    uint pad0;
};
struct BeSpecYTreeWinnerM {
    uint winning_branch;
    uint accepted_len;
    uint path_len;
    uint compact_mask;
    uint winning_node;
    uint branch_accepts[4];
    uint path_nodes[32];
    int  emitted_tokens[32];
};
kernel void be_spec_ytree_select_best_branch(
    device const int  *plan_tokens [[buffer(0)]],   /* [32] */
    device const int  *plan_parent [[buffer(1)]],   /* [32] */
    device const uint *plan_depth [[buffer(2)]],    /* [32] */
    device const uint *plan_anc_mask [[buffer(3)]], /* [32] */
    device const uint *plan_branch [[buffer(4)]],   /* [32] (0..B-1 or 0xFFFFFFFFu for root/trunk) */
    device const int  *target_picks [[buffer(5)]],  /* [32] target next-token pick at each node */
    device const uint *accept_flags [[buffer(6)]],  /* [32] optional per-node accept flag (non-greedy) */
    device BeSpecYTreeWinnerM *out [[buffer(7)]],
    constant BeSpecYTreeP &p [[buffer(8)]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint n = uint(lane);
    bool in_tree = (n < p.total_nodes);
    int tok = in_tree ? plan_tokens[n] : -1;
    int par = in_tree ? plan_parent[n] : -1;
    uint dep = in_tree ? plan_depth[n] : 0u;
    uint amask = in_tree ? plan_anc_mask[n] : 0u;
    uint bid = in_tree ? plan_branch[n] : 0xFFFFFFFFu;

    bool edge_ok = false;
    if (in_tree) {
        if (n == 0u) edge_ok = true;
        else if (p.use_accept_flags != 0u) edge_ok = (accept_flags[n] != 0u);
        else edge_ok = (par >= 0 && uint(par) < p.total_nodes && target_picks[uint(par)] == tok);
    }

    uint ok_mask = uint(simd_vote::vote_t(simd_ballot(edge_ok)));
    bool path_ok = in_tree && (amask != 0u) && ((amask & ok_mask) == amask);
    uint my_dep = path_ok ? dep : 0u;

    /* Per-branch deepest accepted depth (B <= 4) via pure-SIMD reduction */
    uint b0 = simd_max((path_ok && bid == 0u) ? dep : 0u);
    uint b1 = simd_max((path_ok && bid == 1u) ? dep : 0u);
    uint b2 = simd_max((path_ok && bid == 2u) ? dep : 0u);
    uint b3 = simd_max((path_ok && bid == 3u) ? dep : 0u);

    /* Global deepest accepted node across all 32 lanes (tie-break: lower node index) */
    uint best_d = my_dep;
    uint best_n = path_ok ? n : 0u;
    #define YT_RED(OFF) { \
        uint od = simd_shuffle_down(best_d, ushort(OFF)); \
        uint on = simd_shuffle_down(best_n, ushort(OFF)); \
        if (od > best_d || (od == best_d && on < best_n)) { best_d = od; best_n = on; } \
    }
    YT_RED(16); YT_RED(8); YT_RED(4); YT_RED(2); YT_RED(1);
    #undef YT_RED

    if (lane == 0u) {
        uint win_mask = (best_n < p.total_nodes) ? plan_anc_mask[best_n] : 1u;
        uint win_b = (best_n < p.total_nodes && plan_branch[best_n] < p.num_branches)
            ? plan_branch[best_n] : 0u;
        out->winning_branch = win_b;
        out->accepted_len = best_d;
        out->path_len = best_d + 1u;
        out->compact_mask = win_mask;
        out->winning_node = best_n;
        out->branch_accepts[0] = b0;
        out->branch_accepts[1] = b1;
        out->branch_accepts[2] = b2;
        out->branch_accepts[3] = b3;

        /* Topologically ordered set bits of win_mask give strictly increasing path_nodes[0..best_d]! */
        uint m = win_mask;
        uint idx = 0u;
        while (m != 0u && idx < 32u) {
            uint node = ctz(m);
            m &= (m - 1u);
            out->path_nodes[idx] = node;
            if (idx > 0u) out->emitted_tokens[idx - 1u] = plan_tokens[node];
            idx++;
        }
        /* Final bonus/correction token from target_picks[best_n] */
        if (idx > 0u && idx <= 32u) {
            out->emitted_tokens[idx - 1u] = target_picks[best_n];
        }
    }
}

/* ============================================================================
 * Wave 22C: Eagle-3 3-Layer Hidden-State Feature Fusion ([h_early, h_mid, h_late]
 *           -> fc -> drafter_block) — 32 B / 0 B TG SRAM, 0 BC, 0 B alloca, GOLD!
 * ============================================================================ */
struct BeEagle3FuseP {
    uint  M;
    uint  H;
    uint  has_tap_norm;
    float eps;
    float w_early;
    float w_mid;
    float w_late;
    uint  pad0;
};
kernel void be_spec_eagle3_fuse_3layer(
    device const float *h_early [[buffer(0)]],    /* [M, H] */
    device const float *h_mid [[buffer(1)]],      /* [M, H] */
    device const float *h_late [[buffer(2)]],     /* [M, H] */
    device const float *tap_norm_w [[buffer(3)]], /* [3 * H] optional per-tap RMSNorm */
    device float *out_cat3 [[buffer(4)]],         /* [M, 3 * H] */
    constant BeEagle3FuseP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],  /* (tap in 0..2, m in 0..M-1) */
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tap = tgid.x, row = tgid.y;
    if (tap >= 3u || row >= p.M) return;
    threadgroup float sm[8];
    device const float *src = (tap == 0u) ? (h_early + ulong(row) * p.H)
                            : ((tap == 1u) ? (h_mid + ulong(row) * p.H) : (h_late + ulong(row) * p.H));
    float scale = (tap == 0u) ? p.w_early : ((tap == 1u) ? p.w_mid : p.w_late);
    device float *dst = out_cat3 + ulong(row) * (3u * p.H) + ulong(tap) * p.H;

    float inv = 1.0f;
    if (p.has_tap_norm != 0u) {
        float sq = 0.0f;
        if ((p.H & 3u) == 0u) {
            uint h4 = p.H >> 2u;
            device const float4 *s4 = (device const float4 *)src;
            for (uint c = tid; c < h4; c += 256u) {
                float4 v = s4[c];
                sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
            }
        } else {
            for (uint d = tid; d < p.H; d += 256u) { float v = src[d]; sq = fma(v, v, sq); }
        }
        float s = simd_sum(sq);
        if (lane == 0u) sm[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = 1.0f / metal::precise::sqrt(tot / float(p.H) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv = sm[0];
    }
    float s_inv = scale * inv;
    device const float *nw = tap_norm_w + ulong(tap) * p.H;
    if ((p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device const float4 *s4 = (device const float4 *)src;
        device const float4 *nw4 = (device const float4 *)nw;
        device float4 *d4 = (device float4 *)dst;
        for (uint c = tid; c < h4; c += 256u) {
            float4 v = s4[c] * s_inv;
            if (p.has_tap_norm != 0u) v *= nw4[c];
            d4[c] = v;
        }
    } else {
        for (uint d = tid; d < p.H; d += 256u) {
            float v = src[d] * s_inv;
            if (p.has_tap_norm != 0u) v *= nw[d];
            dst[d] = v;
        }
    }
}

struct BeEagle3FcP {
    uint  M;
    uint  H;
    uint  fc_is_bf16;
    uint  has_emb;
    float emb_alpha;
    uint  has_bias;
    uint  pad0;
    uint  pad1;
};
kernel void be_spec_eagle3_fc_block_in(
    device const float *cat3 [[buffer(0)]],        /* [M, 3 * H] */
    device const uint16_t *fc_bf16 [[buffer(1)]],  /* [H, 3 * H] BF16 */
    device const float *fc_f32 [[buffer(2)]],      /* [H, 3 * H] FP32 */
    device const float *fc_bias [[buffer(3)]],     /* [H] optional */
    device const float *tok_emb [[buffer(4)]],     /* [M, H] optional */
    device float *out_h [[buffer(5)]],             /* [M, H] */
    constant BeEagle3FcP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],   /* ((H+3)/4, M) x 128 */
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n = tgid.x * 4u + sg;
    uint m = tgid.y;
    if (n >= p.H || m >= p.M) return;
    uint K = 3u * p.H;
    device const float *xr = cat3 + ulong(m) * K;
    float acc = 0.0f;
    if (p.fc_is_bf16 != 0u) {
        device const uint16_t *wr = fc_bf16 + ulong(n) * K;
        if ((K & 7u) == 0u) {
            uint k8 = K >> 3u;
            device const uint4 *w4 = (device const uint4 *)wr;
            device const float4 *x4 = (device const float4 *)xr;
            float4 a0 = float4(0.0f), a1 = float4(0.0f);
            for (uint c = lane; c < k8; c += 32u) {
                uint4 wv = w4[c];
                a0 = fma(float4(as_type<bfloat4>(wv.xy)), x4[2u * c], a0);
                a1 = fma(float4(as_type<bfloat4>(wv.zw)), x4[2u * c + 1u], a1);
            }
            float4 s4 = a0 + a1;
            acc = (s4.x + s4.y) + (s4.z + s4.w);
        } else {
            for (uint c = lane; c < K; c += 32u) acc = fma(df2_bf16(wr[c]), xr[c], acc);
        }
    } else {
        device const float *wr = fc_f32 + ulong(n) * K;
        if ((K & 7u) == 0u) {
            uint k8 = K >> 3u;
            device const float4 *w4 = (device const float4 *)wr;
            device const float4 *x4 = (device const float4 *)xr;
            float4 a0 = float4(0.0f), a1 = float4(0.0f);
            for (uint c = lane; c < k8; c += 32u) {
                a0 = fma(w4[2u * c], x4[2u * c], a0);
                a1 = fma(w4[2u * c + 1u], x4[2u * c + 1u], a1);
            }
            float4 s4 = a0 + a1;
            acc = (s4.x + s4.y) + (s4.z + s4.w);
        } else if ((K & 3u) == 0u) {
            uint k4 = K >> 2u;
            device const float4 *w4 = (device const float4 *)wr;
            device const float4 *x4 = (device const float4 *)xr;
            float4 a0 = float4(0.0f);
            for (uint c = lane; c < k4; c += 32u) a0 = fma(w4[c], x4[c], a0);
            acc = (a0.x + a0.y) + (a0.z + a0.w);
        } else {
            for (uint c = lane; c < K; c += 32u) acc = fma(wr[c], xr[c], acc);
        }
    }
    float v = simd_sum(acc);
    if (lane == 0u) {
        if (p.has_bias != 0u) v += fc_bias[n];
        if (p.has_emb != 0u) v = fma(p.emb_alpha, tok_emb[ulong(m) * p.H + n], v);
        out_h[ulong(m) * p.H + n] = v;
    }
}

struct BeEagle3NormP { uint M; uint H; float eps; uint unit_off; };
kernel void be_spec_eagle3_post_norm(
    device float *h [[buffer(0)]],              /* [M, H] in-place */
    device const float *norm_w [[buffer(1)]],   /* [H] */
    constant BeEagle3NormP &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.M) return;
    threadgroup float sm[8];
    device float *hr = h + ulong(row) * p.H;
    float sq = 0.0f;
    if ((p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device const float4 *h4p = (device const float4 *)hr;
        for (uint c = tid; c < h4; c += 256u) {
            float4 v = h4p[c];
            sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        }
    } else {
        for (uint d = tid; d < p.H; d += 256u) { float v = hr[d]; sq = fma(v, v, sq); }
    }
    float s = simd_sum(sq);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = 1.0f / metal::precise::sqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    if ((p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device float4 *h4p = (device float4 *)hr;
        device const float4 *w4p = (device const float4 *)norm_w;
        for (uint c = tid; c < h4; c += 256u) {
            float4 wv = (p.unit_off != 0u) ? (float4(1.0f) + w4p[c]) : w4p[c];
            h4p[c] = h4p[c] * inv * wv;
        }
    } else {
        for (uint d = tid; d < p.H; d += 256u) {
            float wv = (p.unit_off != 0u) ? (1.0f + norm_w[d]) : norm_w[d];
            hr[d] = hr[d] * inv * wv;
        }
    }
}
)MSL";

struct Df2TreeOutHost {
    uint32_t count;
    int32_t  toks[32];
    int32_t  parent[32];
    uint32_t depth[32];
    uint32_t anc_mask[32];
    float    node_prob[32];
    float    prefix_exp[33];
};

/* ============================================================================
 * Wave 22C Host Structs & Reusable Non-Greedy Exact Sampler, Y-Tree & Eagle-3
 * ============================================================================ */

struct BeSpecExactParamsHost {
    uint32_t M = 1u;
    uint32_t V = 0u;
    uint32_t chunks = 32u;
    uint32_t top_k = 0u;
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    float    min_p = 0.0f;
    uint32_t seed_lo = 42u;
    uint32_t seed_hi = 0u;
    uint32_t step_lo = 0u;
    uint32_t step_hi = 0u;
    uint32_t channel = 0u;
    uint32_t K = 0u;
    uint32_t has_draft_dist = 1u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};

struct BeSpecRowDistHost {
    uint32_t count;
    uint32_t certified;
    float    gmax;
    float    total_w;
    uint32_t cut_key;
    uint32_t tie_keep;
    float    renorm_inv;
    int32_t  sampled_id;
    int32_t  ids[128];
    float    probs[128];
};

struct BeSpecYTreeWinner {
    uint32_t winning_branch;
    uint32_t accepted_len;
    uint32_t path_len;
    uint32_t compact_mask;
    uint32_t winning_node;
    uint32_t branch_accepts[4];
    uint32_t path_nodes[32];
    int32_t  emitted_tokens[32];
};

/* Y-Tree Parallel Multi-Branch Draft Verification Plan (B = 2..4 branches, total <= 32 nodes) */
struct BeSpecYTreePlan {
    uint32_t num_branches = 0u;
    uint32_t trunk_len = 0u;
    uint32_t total_nodes = 0u;
    uint32_t branch_offset[4]{};
    uint32_t branch_len[4]{};
    int32_t  tokens[32]{};
    int32_t  parent[32]{};
    uint32_t depth[32]{};
    uint32_t anc_mask[32]{};
    uint32_t branch_id[32]{};
    float    branch_prior[4]{ 1.0f, 1.0f, 1.0f, 1.0f };

    void clear() {
        num_branches = 0u;
        trunk_len = 0u;
        total_nodes = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) { branch_offset[b] = 0u; branch_len[b] = 0u; branch_prior[b] = 1.0f; }
        for (uint32_t i = 0u; i < 32u; ++i) {
            tokens[i] = -1; parent[i] = -1; depth[i] = 0u; anc_mask[i] = 0u; branch_id[i] = 0xFFFFFFFFu;
        }
    }

    /* Build topological Y-Tree from root anchor + optional shared trunk + B=2..4 parallel branches */
    bool build_from_branches(
        int32_t anchor,
        const std::vector<int32_t>& trunk,
        const std::vector<std::vector<int32_t>>& branches)
    {
        clear();
        if (branches.empty() || branches.size() > 4u) return false;
        tokens[0] = anchor;
        parent[0] = -1;
        depth[0] = 0u;
        anc_mask[0] = 1u;
        branch_id[0] = 0xFFFFFFFFu;
        total_nodes = 1u;

        uint32_t fork_node = 0u;
        for (int32_t t : trunk) {
            if (total_nodes >= 32u) break;
            uint32_t idx = total_nodes++;
            tokens[idx] = t;
            parent[idx] = (int32_t)fork_node;
            depth[idx] = depth[fork_node] + 1u;
            anc_mask[idx] = anc_mask[fork_node] | (1u << idx);
            branch_id[idx] = 0xFFFFFFFFu;
            fork_node = idx;
            trunk_len++;
        }

        num_branches = (uint32_t)branches.size();
        for (uint32_t b = 0u; b < num_branches; ++b) {
            branch_offset[b] = total_nodes;
            branch_len[b] = 0u;
            uint32_t prev = fork_node;
            for (int32_t t : branches[b]) {
                if (total_nodes >= 32u) break;
                uint32_t idx = total_nodes++;
                tokens[idx] = t;
                parent[idx] = (int32_t)prev;
                depth[idx] = depth[prev] + 1u;
                anc_mask[idx] = anc_mask[prev] | (1u << idx);
                branch_id[idx] = b;
                prev = idx;
                branch_len[b]++;
            }
        }
        return total_nodes >= 2u;
    }

    /* Convert a DFlash2 lattice tree into a Y-Tree plan (assigning up to 4 branches from root/fork) */
    bool build_from_df2_tree(const struct Df2TreeOutHost& tree, uint32_t max_branches = 4u) {
        clear();
        if (tree.count < 2u) return false;
        total_nodes = std::min<uint32_t>(tree.count, 32u);
        uint32_t b_cap = std::max<uint32_t>(1u, std::min<uint32_t>(max_branches, 4u));
        uint32_t next_b = 0u;
        for (uint32_t i = 0u; i < total_nodes; ++i) {
            tokens[i] = tree.toks[i];
            parent[i] = tree.parent[i];
            depth[i] = tree.depth[i];
            anc_mask[i] = tree.anc_mask[i];
            if (i == 0u) {
                branch_id[i] = 0xFFFFFFFFu;
            } else if (tree.parent[i] == 0) {
                uint32_t bid = (next_b < b_cap) ? next_b++ : (b_cap - 1u);
                branch_id[i] = bid;
                if (branch_len[bid] == 0u) branch_offset[bid] = i;
                branch_len[bid]++;
            } else {
                uint32_t pbid = branch_id[(uint32_t)tree.parent[i]];
                branch_id[i] = pbid;
                if (pbid < 4u) branch_len[pbid]++;
            }
        }
        num_branches = std::max<uint32_t>(1u, next_b);
        return true;
    }

    /* Combine primary neural draft branch + zero-compute suffix-copy parallel branches into Y-Tree */
    bool build_with_copy_branches(
        int32_t anchor,
        const std::vector<int32_t>& primary_branch,
        const std::vector<std::vector<int32_t>>& copy_branches)
    {
        std::vector<std::vector<int32_t>> cand;
        if (!primary_branch.empty()) cand.push_back(primary_branch);
        for (const auto& cb : copy_branches) {
            if (cb.empty() || cand.size() >= 4u) continue;
            bool dup = false;
            for (const auto& ex : cand) {
                if (ex == cb) { dup = true; break; }
            }
            if (!dup) cand.push_back(cb);
        }
        if (cand.empty()) return false;
        /* Factor out any shared prefix common to all candidate branches into shared trunk */
        std::vector<int32_t> shared_trunk;
        if (cand.size() >= 2u) {
            size_t min_len = cand[0].size();
            for (size_t b = 1u; b < cand.size(); ++b) min_len = std::min(min_len, cand[b].size());
            size_t pfx = 0u;
            while (pfx < min_len) {
                int32_t tok = cand[0][pfx];
                bool all_eq = true;
                for (size_t b = 1u; b < cand.size(); ++b) {
                    if (cand[b][pfx] != tok) { all_eq = false; break; }
                }
                if (!all_eq) break;
                shared_trunk.push_back(tok);
                ++pfx;
            }
            if (pfx > 0u) {
                std::vector<std::vector<int32_t>> trimmed;
                for (auto& br : cand) {
                    if (br.size() > pfx) trimmed.emplace_back(br.begin() + (ptrdiff_t)pfx, br.end());
                }
                if (trimmed.empty()) {
                    /* All branches were identical to shared_trunk: keep 1 branch from root */
                    return build_from_branches(anchor, {}, { shared_trunk });
                }
                cand = std::move(trimmed);
            }
        }
        return build_from_branches(anchor, shared_trunk, cand);
    }
};

/* Reusable GPU-Native Non-Greedy Exact SpecDec Rejection Sampler (shared across ALL 6 SpecDec lanes!) */
struct BeMetalSpecExactSampler {
    static constexpr uint32_t kPartWords = 8u + 256u;
    id<MTLComputePipelineState> p_s1 = nil;
    id<MTLComputePipelineState> p_s2 = nil;
    id<MTLComputePipelineState> p_reject = nil;
    id<MTLComputePipelineState> p_ytree = nil;

    id<MTLBuffer> b_tgt_part = nil;
    id<MTLBuffer> b_dft_part = nil;
    id<MTLBuffer> b_tgt_dist = nil;
    id<MTLBuffer> b_dft_dist = nil;
    id<MTLBuffer> b_tgt_samp = nil;
    id<MTLBuffer> b_dft_samp = nil;
    id<MTLBuffer> b_out_toks = nil;
    id<MTLBuffer> b_out_meta = nil;
    id<MTLBuffer> b_yt_toks = nil, b_yt_par = nil, b_yt_dep = nil, b_yt_anc = nil, b_yt_bid = nil;
    id<MTLBuffer> b_yt_picks = nil, b_yt_acc = nil, b_yt_win = nil;
    id<MTLBuffer> b_dummy = nil;
    uint32_t max_rows = 0u;
    bool ready = false;

    template <typename AotCacheT = void>
    bool init(id<MTLDevice> dev, uint32_t max_k = 32u, AotCacheT* aot_cache = nullptr) {
        if (ready && max_rows >= max_k + 1u) return true;
        if (!dev) return false;
        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        if constexpr (!std::is_void_v<AotCacheT>) {
            if (aot_cache) lib = aot_cache->load_library("dflash2", kMetalDFlash2MSL, false, true, true, nullptr, &err);
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDFlash2MSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) return false;
        auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> pso = aot_cache->get_pso("dflash2", lib, nm, false);
                    if (pso) return pso;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_s1     = mk("be_spec_residual_sample_s1");
        p_s2     = mk("be_spec_residual_sample_s2");
        p_reject = mk("be_spec_exact_reject_sample");
        p_ytree  = mk("be_spec_ytree_select_best_branch");

        max_rows = std::max<uint32_t>(33u, max_k + 1u);
        b_tgt_part = [dev newBufferWithLength:(size_t)max_rows * 32u * kPartWords * 4u options:MTLResourceStorageModePrivate];
        b_dft_part = [dev newBufferWithLength:(size_t)max_rows * 32u * kPartWords * 4u options:MTLResourceStorageModePrivate];
        b_tgt_dist = [dev newBufferWithLength:(size_t)max_rows * sizeof(BeSpecRowDistHost) options:MTLResourceStorageModeShared];
        b_dft_dist = [dev newBufferWithLength:(size_t)max_rows * sizeof(BeSpecRowDistHost) options:MTLResourceStorageModeShared];
        b_tgt_samp = [dev newBufferWithLength:(size_t)max_rows * 4u options:MTLResourceStorageModeShared];
        b_dft_samp = [dev newBufferWithLength:(size_t)max_rows * 4u options:MTLResourceStorageModeShared];
        b_out_toks = [dev newBufferWithLength:(size_t)max_rows * 4u options:MTLResourceStorageModeShared];
        b_out_meta = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        b_yt_toks  = [dev newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
        b_yt_par   = [dev newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
        b_yt_dep   = [dev newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
        b_yt_anc   = [dev newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
        b_yt_bid   = [dev newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
        b_yt_picks = [dev newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
        b_yt_acc   = [dev newBufferWithLength:32u * 4u options:MTLResourceStorageModeShared];
        b_yt_win   = [dev newBufferWithLength:sizeof(BeSpecYTreeWinner) options:MTLResourceStorageModeShared];
        b_dummy    = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        memset([b_dummy contents], 0, 64u);
        ready = (p_s1 && p_s2 && p_reject && p_ytree && b_tgt_part && b_tgt_dist && b_out_toks && b_out_meta && b_yt_win);
        return ready;
    }

    static uint32_t choose_chunks(uint32_t V) {
        if (V <= 256u) return 1u;
        uint32_t c = (V + 255u) / 256u;
        return std::min<uint32_t>(32u, c);
    }

    /* Encode exact filtered sample from logits [M, V] (used for both target or draft sampling!) */
    void encode_sample_dist(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> logits,
        id<MTLBuffer> part_buf,
        id<MTLBuffer> dist_buf,
        id<MTLBuffer> sampled_buf,
        uint32_t M,
        uint32_t V,
        float temperature,
        uint32_t top_k,
        float top_p,
        float min_p,
        uint64_t seed,
        uint64_t step_id,
        uint32_t channel) const
    {
        if (!ready || M == 0u || V == 0u) return;
        BeSpecExactParamsHost p{};
        p.M = M; p.V = V; p.chunks = choose_chunks(V);
        p.top_k = top_k; p.temperature = temperature; p.top_p = top_p; p.min_p = min_p;
        p.seed_lo = (uint32_t)(seed & 0xFFFFFFFFULL);
        p.seed_hi = (uint32_t)(seed >> 32u);
        p.step_lo = (uint32_t)(step_id & 0xFFFFFFFFULL);
        p.step_hi = (uint32_t)(step_id >> 32u);
        p.channel = channel;

        [enc setComputePipelineState:p_s1];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:part_buf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(p.chunks, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_s2];
        [enc setBuffer:logits offset:0 atIndex:0];
        [enc setBuffer:part_buf offset:0 atIndex:1];
        [enc setBuffer:dist_buf offset:0 atIndex:2];
        [enc setBuffer:sampled_buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* Single-Command-Buffer Exact Non-Greedy SpecDec Verification + Residual Sampling (0 host-GPU stalls!) */
    void encode_exact_reject_verify(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> target_logits, /* [K+1, V] FP32 */
        id<MTLBuffer> draft_logits,  /* [K, V] FP32 or nil for point-mass draft */
        id<MTLBuffer> draft_ids,     /* [K] int32 */
        uint32_t K,
        uint32_t V,
        float temperature,
        uint32_t top_k,
        float top_p,
        float min_p,
        uint64_t seed,
        uint64_t step_id) const
    {
        if (!ready || V == 0u || K + 1u > max_rows) return;
        encode_sample_dist(enc, target_logits, b_tgt_part, b_tgt_dist, b_tgt_samp,
                           K + 1u, V, temperature, top_k, top_p, min_p, seed, step_id, 0x54475431u);
        if (draft_logits != nil && K > 0u && temperature > 0.0f) {
            encode_sample_dist(enc, draft_logits, b_dft_part, b_dft_dist, b_dft_samp,
                               K, V, temperature, top_k, top_p, min_p, seed, step_id, 0x44465431u);
        }
        BeSpecExactParamsHost p{};
        p.M = K + 1u; p.V = V; p.chunks = choose_chunks(V);
        p.top_k = top_k; p.temperature = temperature; p.top_p = top_p; p.min_p = min_p;
        p.seed_lo = (uint32_t)(seed & 0xFFFFFFFFULL);
        p.seed_hi = (uint32_t)(seed >> 32u);
        p.step_lo = (uint32_t)(step_id & 0xFFFFFFFFULL);
        p.step_hi = (uint32_t)(step_id >> 32u);
        p.K = K;
        p.has_draft_dist = (draft_logits != nil && K > 0u) ? 1u : 0u;

        [enc setComputePipelineState:p_reject];
        [enc setBuffer:b_tgt_dist offset:0 atIndex:0];
        [enc setBuffer:b_dft_dist offset:0 atIndex:1];
        [enc setBuffer:target_logits offset:0 atIndex:2];
        [enc setBuffer:(draft_logits ? draft_logits : b_dummy) offset:0 atIndex:3];
        [enc setBuffer:(draft_ids ? draft_ids : b_dummy) offset:0 atIndex:4];
        [enc setBuffer:b_out_toks offset:0 atIndex:5];
        [enc setBuffer:b_out_meta offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    /* Encode Y-Tree Parallel Multi-Branch Selection on GPU (1 simdgroup, 0 B TG SRAM!) */
    void encode_ytree_select(
        id<MTLComputeCommandEncoder> enc,
        const BeSpecYTreePlan& plan,
        id<MTLBuffer> target_picks,
        id<MTLBuffer> accept_flags = nil) const
    {
        if (!ready || plan.total_nodes == 0u) return;
        memcpy([b_yt_toks contents], plan.tokens, 32u * 4u);
        memcpy([b_yt_par contents],  plan.parent, 32u * 4u);
        memcpy([b_yt_dep contents],  plan.depth, 32u * 4u);
        memcpy([b_yt_anc contents],  plan.anc_mask, 32u * 4u);
        memcpy([b_yt_bid contents],  plan.branch_id, 32u * 4u);
        struct { uint32_t total_nodes, num_branches, use_accept_flags, pad0; } yp = {
            plan.total_nodes, plan.num_branches, (accept_flags != nil) ? 1u : 0u, 0u
        };
        [enc setComputePipelineState:p_ytree];
        [enc setBuffer:b_yt_toks offset:0 atIndex:0];
        [enc setBuffer:b_yt_par offset:0 atIndex:1];
        [enc setBuffer:b_yt_dep offset:0 atIndex:2];
        [enc setBuffer:b_yt_anc offset:0 atIndex:3];
        [enc setBuffer:b_yt_bid offset:0 atIndex:4];
        [enc setBuffer:target_picks offset:0 atIndex:5];
        [enc setBuffer:(accept_flags ? accept_flags : b_dummy) offset:0 atIndex:6];
        [enc setBuffer:b_yt_win offset:0 atIndex:7];
        [enc setBytes:&yp length:sizeof(yp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
};

/* ============================================================================
 * Wave 22C: Eagle-3 Multi-Layer Feature Fusion Draft Adapter
 *   Fuses [h_early, h_mid, h_late] -> fc([H, 3*H]) -> drafter_block (+ d2t remap)
 * ============================================================================ */
struct BeEagle3DraftAdapter {
    bool ready = false;
    uint32_t H = 0u;
    uint32_t max_m = 32u;
    uint32_t early_layer_id = 2u;
    uint32_t mid_layer_id = 16u;
    uint32_t late_layer_id = 29u;
    bool fc_is_bf16 = false;
    bool has_tap_norm = false;
    bool has_post_norm = false;
    bool has_fc_bias = false;
    float rms_eps = 1e-6f;
    float emb_alpha = 1.0f;
    float w_early = 1.0f, w_mid = 1.0f, w_late = 1.0f;
    uint32_t post_norm_uo = 0u;

    id<MTLComputePipelineState> p_fuse3 = nil;
    id<MTLComputePipelineState> p_fc_in = nil;
    id<MTLComputePipelineState> p_post_norm = nil;

    id<MTLBuffer> fc_w = nil;        /* [H, 3*H] BF16 or FP32 */
    id<MTLBuffer> fc_bias = nil;     /* [H] FP32 optional */
    id<MTLBuffer> tap_norm_w = nil;  /* [3*H] FP32 optional */
    id<MTLBuffer> post_norm_w = nil; /* [H] FP32 optional */
    id<MTLBuffer> b_cat3 = nil;      /* [max_m, 3*H] FP32 */
    id<MTLBuffer> b_dummy = nil;
    std::vector<int32_t> d2t;        /* Optional draft-to-target vocab remap */

    void configure_tap_layers(uint32_t early_l, uint32_t mid_l, uint32_t late_l) {
        early_layer_id = early_l;
        mid_layer_id = mid_l;
        late_layer_id = late_l;
    }

    int tap_slot_for_layer(uint32_t layer_idx) const {
        if (layer_idx == early_layer_id) return 0;
        if (layer_idx == mid_layer_id) return 1;
        if (layer_idx == late_layer_id) return 2;
        return -1;
    }

    int32_t remap_draft_token(int32_t draft_id) const {
        if (d2t.empty() || draft_id < 0 || (size_t)draft_id >= d2t.size()) return draft_id;
        return draft_id + d2t[(size_t)draft_id];
    }

    template <typename AotCacheT = void>
    bool init(id<MTLDevice> dev, uint32_t hidden_size, uint32_t target_num_layers, uint32_t max_m_in = 32u, AotCacheT* aot_cache = nullptr) {
        if (!dev || hidden_size == 0u) return false;
        H = hidden_size;
        max_m = std::max<uint32_t>(16u, max_m_in);
        if (target_num_layers >= 6u) {
            early_layer_id = 2u;
            mid_layer_id   = target_num_layers / 2u;
            late_layer_id  = target_num_layers - 3u;
        } else {
            early_layer_id = 0u;
            mid_layer_id   = target_num_layers / 2u;
            late_layer_id  = (target_num_layers > 0u) ? (target_num_layers - 1u) : 0u;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        if constexpr (!std::is_void_v<AotCacheT>) {
            if (aot_cache) lib = aot_cache->load_library("dflash2", kMetalDFlash2MSL, false, true, true, nullptr, &err);
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDFlash2MSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) return false;
        auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> pso = aot_cache->get_pso("dflash2", lib, nm, false);
                    if (pso) return pso;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_fuse3     = mk("be_spec_eagle3_fuse_3layer");
        p_fc_in     = mk("be_spec_eagle3_fc_block_in");
        p_post_norm = mk("be_spec_eagle3_post_norm");
        b_cat3  = [dev newBufferWithLength:(size_t)max_m * 3u * H * 4u options:MTLResourceStorageModeShared];
        b_dummy = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        memset([b_dummy contents], 0, 64u);
        ready = (p_fuse3 && p_fc_in && p_post_norm && b_cat3 && b_dummy);
        return ready;
    }

    void encode_fuse_and_project(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> h_early,
        id<MTLBuffer> h_mid,
        id<MTLBuffer> h_late,
        id<MTLBuffer> tok_emb,
        id<MTLBuffer> out_block_in,
        uint32_t M) const
    {
        if (!ready || !fc_w || M == 0u || M > max_m) return;
        struct { uint32_t M, H, htn; float eps, we, wm, wl; uint32_t pad0; } fp = {
            M, H, (has_tap_norm && tap_norm_w) ? 1u : 0u, rms_eps, w_early, w_mid, w_late, 0u
        };
        [enc setComputePipelineState:p_fuse3];
        [enc setBuffer:h_early offset:0 atIndex:0];
        [enc setBuffer:h_mid offset:0 atIndex:1];
        [enc setBuffer:h_late offset:0 atIndex:2];
        [enc setBuffer:(tap_norm_w ? tap_norm_w : b_dummy) offset:0 atIndex:3];
        [enc setBuffer:b_cat3 offset:0 atIndex:4];
        [enc setBytes:&fp length:sizeof(fp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(3, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct { uint32_t M, H, is_bf, he; float ea; uint32_t hb, p0, p1; } cp = {
            M, H, fc_is_bf16 ? 1u : 0u, (tok_emb != nil) ? 1u : 0u, emb_alpha,
            (has_fc_bias && fc_bias) ? 1u : 0u, 0u, 0u
        };
        [enc setComputePipelineState:p_fc_in];
        [enc setBuffer:b_cat3 offset:0 atIndex:0];
        [enc setBuffer:(fc_is_bf16 ? fc_w : b_dummy) offset:0 atIndex:1];
        [enc setBuffer:(!fc_is_bf16 ? fc_w : b_dummy) offset:0 atIndex:2];
        [enc setBuffer:(fc_bias ? fc_bias : b_dummy) offset:0 atIndex:3];
        [enc setBuffer:(tok_emb ? tok_emb : b_dummy) offset:0 atIndex:4];
        [enc setBuffer:out_block_in offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((H + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (has_post_norm && post_norm_w) {
            struct { uint32_t M, H; float eps; uint32_t uo; } np = { M, H, rms_eps, post_norm_uo };
            [enc setComputePipelineState:p_post_norm];
            [enc setBuffer:out_block_in offset:0 atIndex:0];
            [enc setBuffer:post_norm_w offset:0 atIndex:1];
            [enc setBytes:&np length:sizeof(np) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
};

/* ============================================================================
 * Wave 22C Addendum: Dual-Drafter Hysteresis Coordinator (DFlash2 <-> NativeMtp)
 *   - EMA kept-tokens hysteresis over [2.9, 3.3], alpha = 0.25, cooldown = 4
 *   - Lazy deferred-tap / deferred-hidden buffer: ZERO compute on inactive
 *     drafter until a switch fires; target verification untouched (0-ULP AR
 *     identity across any number of switches!)
 * ============================================================================ */
enum class BeActiveDrafter : uint32_t {
    DFlash2   = 0u,
    NativeMtp = 1u
};

struct BeDeferredDraftSpan {
    id<MTLBuffer> hidden_buf = nil;
    size_t        hidden_offset = 0u;
    size_t        hidden_bytes = 0u;
    std::vector<int32_t> tokens;
    bool          is_prime = false;
};

struct BeDualDrafterCoordinator {
    static constexpr double   kDefaultLowThreshold  = 2.9;
    static constexpr double   kDefaultHighThreshold = 3.3;
    static constexpr double   kDefaultAlpha         = 0.25;
    static constexpr uint32_t kDefaultMinCycles     = 4u;
    static constexpr uint32_t kDefaultCooldown      = 4u;

    double   low_threshold   = kDefaultLowThreshold;
    double   high_threshold  = kDefaultHighThreshold;
    double   alpha           = kDefaultAlpha;
    uint32_t min_cycles      = kDefaultMinCycles;
    uint32_t cooldown_cycles = kDefaultCooldown;

    BeActiveDrafter active_         = BeActiveDrafter::DFlash2;
    bool            has_ema_        = false;
    double          ema_kept_       = 0.0;
    uint32_t        total_cycles_   = 0u;
    uint32_t        since_switch_   = 0u;
    uint32_t        switches_       = 0u;
    uint32_t        mtp_flushes_    = 0u;
    uint32_t        df2_flushes_    = 0u;
    uint64_t        inactive_ops_   = 0ULL;

    std::vector<BeDeferredDraftSpan> deferred_mtp_;
    std::vector<BeDeferredDraftSpan> deferred_df2_;

    void configure(double low = kDefaultLowThreshold, double high = kDefaultHighThreshold,
                   double ema_alpha = kDefaultAlpha, uint32_t min_c = kDefaultMinCycles,
                   uint32_t cooldown_c = kDefaultCooldown)
    {
        if (low > 0.0 && low < high) { low_threshold = low; high_threshold = high; }
        if (ema_alpha > 0.0 && ema_alpha <= 1.0) alpha = ema_alpha;
        min_cycles = min_c;
        cooldown_cycles = cooldown_c;
    }

    void reset() {
        active_       = BeActiveDrafter::DFlash2;
        has_ema_      = false;
        ema_kept_     = 0.0;
        total_cycles_ = 0u;
        since_switch_ = 0u;
        switches_     = 0u;
        mtp_flushes_  = 0u;
        df2_flushes_  = 0u;
        inactive_ops_ = 0ULL;
        deferred_mtp_.clear();
        deferred_df2_.clear();
    }

    BeActiveDrafter active() const { return active_; }
    const char* active_label() const {
        return (active_ == BeActiveDrafter::DFlash2) ? "dflash2" : "native_mtp";
    }
    bool     has_ema() const { return has_ema_; }
    double   ema_kept() const { return ema_kept_; }
    uint32_t switches() const { return switches_; }
    uint32_t total_cycles() const { return total_cycles_; }
    uint32_t mtp_flushes() const { return mtp_flushes_; }
    uint32_t dflash2_flushes() const { return df2_flushes_; }
    size_t   deferred_mtp_count() const { return deferred_mtp_.size(); }
    size_t   deferred_dflash2_count() const { return deferred_df2_.size(); }
    uint64_t inactive_compute_ops() const { return inactive_ops_; }

    /* Record one completed speculative cycle's kept count (accepted + 1).
     * Returns newly active drafter; sets *switched = true if a hysteresis transition fired. */
    BeActiveDrafter record_kept(uint32_t kept, bool* switched = nullptr) {
        if (switched) *switched = false;
        double k = (double)kept;
        ema_kept_ = has_ema_ ? (alpha * k + (1.0 - alpha) * ema_kept_) : k;
        has_ema_ = true;
        ++total_cycles_;
        ++since_switch_;
        if (total_cycles_ < min_cycles || since_switch_ < cooldown_cycles) {
            return active_;
        }
        bool do_switch = false;
        BeActiveDrafter next = active_;
        if (active_ == BeActiveDrafter::DFlash2 && ema_kept_ < low_threshold) {
            next = BeActiveDrafter::NativeMtp;
            do_switch = true;
        } else if (active_ == BeActiveDrafter::NativeMtp && ema_kept_ > high_threshold) {
            next = BeActiveDrafter::DFlash2;
            do_switch = true;
        }
        if (do_switch) {
            active_ = next;
            since_switch_ = 0u;
            ++switches_;
            if (switched) *switched = true;
        }
        return active_;
    }

    /* Queue confirmed target hidden/token span for lazy MTP catch-up while DFlash2 is active (0 MTP compute!) */
    void defer_mtp_span(id<MTLBuffer> hidden_buf, size_t hidden_offset, size_t hidden_bytes,
                        const int32_t* toks, size_t n_toks, bool is_prime = false)
    {
        if (active_ != BeActiveDrafter::DFlash2) return;
        BeDeferredDraftSpan sp;
        sp.hidden_buf = hidden_buf;
        sp.hidden_offset = hidden_offset;
        sp.hidden_bytes = hidden_bytes;
        if (toks && n_toks > 0u) sp.tokens.assign(toks, toks + n_toks);
        sp.is_prime = is_prime;
        deferred_mtp_.push_back(std::move(sp));
    }

    /* Queue confirmed target tap span for lazy DFlash2 catch-up while NativeMtp is active (0 DFlash2 compute!) */
    void defer_dflash2_span(id<MTLBuffer> tap_buf, size_t tap_offset, size_t tap_bytes,
                            const int32_t* toks, size_t n_toks, bool is_prime = false)
    {
        if (active_ != BeActiveDrafter::NativeMtp) return;
        BeDeferredDraftSpan sp;
        sp.hidden_buf = tap_buf;
        sp.hidden_offset = tap_offset;
        sp.hidden_bytes = tap_bytes;
        if (toks && n_toks > 0u) sp.tokens.assign(toks, toks + n_toks);
        sp.is_prime = is_prime;
        deferred_df2_.push_back(std::move(sp));
    }

    /* Bulk-flush deferred MTP spans once when switching DFlash2 -> NativeMtp */
    template <typename Fn>
    uint32_t flush_deferred_mtp(Fn&& on_span) {
        if (deferred_mtp_.empty()) return 0u;
        uint32_t n = (uint32_t)deferred_mtp_.size();
        for (const auto& sp : deferred_mtp_) on_span(sp);
        deferred_mtp_.clear();
        ++mtp_flushes_;
        return n;
    }

    /* Bulk-flush deferred DFlash2 tap spans once when switching NativeMtp -> DFlash2 */
    template <typename Fn>
    uint32_t flush_deferred_dflash2(Fn&& on_span) {
        if (deferred_df2_.empty()) return 0u;
        uint32_t n = (uint32_t)deferred_df2_.size();
        for (const auto& sp : deferred_df2_) on_span(sp);
        deferred_df2_.clear();
        ++df2_flushes_;
        return n;
    }
};

/* Rule-0 Empirical Adaptive Speculative Controller + Verbatim N-Gram Lookup (PR #55 port!) */
class BeMetalAdaptiveSpecCtrl {
public:
    void reset(uint32_t max_depth = 15u, uint32_t trained_block = 8u) {
        max_depth_ = std::max(2u, std::min(15u, max_depth));
        start_depth_ = std::max(2u, std::min(max_depth_, (trained_block > 1u) ? (trained_block - 1u) : 7u));
        for (int i = 0; i < 16; ++i) {
            pos_acc_[i] = 0.0;
            pos_obs_[i] = 0.0;
        }
        all_acc_ = 2.0 * 0.84;
        all_obs_ = 2.0;
        ar_steps_ = 0;
        ar_ms_ = 0.0;
        memset(draft_ms_, 0, sizeof(draft_ms_));
        memset(verify_ms_, 0, sizeof(verify_ms_));
        parked_ar_left_ = 0;
        sub_ar_streak_ = 0;
        reprobe_span_ = 8;
        lookup_acc_ema_ = 0.85;
        ngram_index_.clear();
        indexed_len_ = 0;
        spec_cycles_ = 0;
        last_depth_ = start_depth_;
        any_draft_ms_ = 0.0;
        last_w_ = 0u;
        tree_calib_ = 1.0;
        tree_draft_ms_ = 0.0;
    }

    uint32_t choose_tree_width(const Df2TreeOutHost& tree, uint32_t remaining_budget, uint32_t fixed_w) const {
        if (remaining_budget <= 1u || tree.count <= 1u) return 1u;
        if (fixed_w > 0u) return std::max<uint32_t>(2u, std::min<uint32_t>(fixed_w, tree.count));
        if (parked_ar_left_ > 0) return 1u;
        const uint32_t max_w = std::min<uint32_t>(tree.count, 32u);
        if (spec_cycles_ < 2u) return std::min<uint32_t>(max_w, 8u);

        double est_ar = ar_ms_;
        if (est_ar <= 0.0) {
            for (int w = 32; w >= 2; --w) {
                if (verify_ms_[w] > 0.0) {
                    est_ar = verify_ms_[w] / (1.0 + 0.14 * (double)(w - 1));
                    break;
                }
            }
        }
        if (est_ar <= 0.0) return std::min<uint32_t>(max_w, 16u);

        auto est_v_ms = [&](uint32_t w) -> double {
            if (verify_ms_[w] > 0.0) return verify_ms_[w];
            int lo = -1, hi = -1;
            for (int i = (int)w - 1; i >= 2; --i) if (verify_ms_[i] > 0.0) { lo = i; break; }
            for (int i = (int)w + 1; i <= 32; ++i) if (verify_ms_[i] > 0.0) { hi = i; break; }
            if (lo > 0 && hi > 0) {
                double t = (double)((int)w - lo) / (double)(hi - lo);
                return verify_ms_[lo] * (1.0 - t) + verify_ms_[hi] * t;
            }
            if (lo > 0) return verify_ms_[lo] * ((1.0 + 0.14 * (double)(w - 1)) / (1.0 + 0.14 * (double)(lo - 1)));
            if (hi > 0) return verify_ms_[hi] * ((1.0 + 0.14 * (double)(w - 1)) / (1.0 + 0.14 * (double)(hi - 1)));
            return est_ar * (1.0 + 0.14 * (double)(w - 1));
        };
        double d_ms = (tree_draft_ms_ > 0.0) ? tree_draft_ms_ : (0.28 * est_ar);
        /* Wave 12C Wide [8, 16, 32] Lattice Tree Ladder */
        static constexpr uint32_t kWLadder[] = { 4u, 8u, 12u, 16u, 24u, 32u };
        uint32_t best_w = std::min<uint32_t>(max_w, 8u);
        double best_rate = (1.0 / est_ar) * 0.85;
        for (uint32_t wc : kWLadder) {
            uint32_t w = std::min(wc, max_w);
            if (w < 2u) continue;
            double exp_toks = 1.0 + tree_calib_ * (double)tree.prefix_exp[w];
            double rate = exp_toks / std::max(d_ms + est_v_ms(w), 1e-4);
            if (rate > best_rate) { best_rate = rate; best_w = w; }
            if (w == max_w) break;
        }
        return best_w;
    }

    void observe_tree(uint32_t W, double pred_exp, uint32_t accepted, double draft_ms, double verify_ms, bool hit_leaf) {
        ++spec_cycles_;
        ar_steps_ = 0;
        if (draft_ms > 0.0) tree_draft_ms_ = (tree_draft_ms_ <= 0.0) ? draft_ms : (0.75 * tree_draft_ms_ + 0.25 * draft_ms);
        if (W >= 2u && W <= 32u && verify_ms > 0.0) {
            verify_ms_[W] = (verify_ms_[W] <= 0.0) ? verify_ms : (0.75 * verify_ms_[W] + 0.25 * verify_ms);
            last_w_ = W;
        }
        double obs_ratio = (double)accepted / std::max(0.25, pred_exp);
        if (obs_ratio > 1.6) obs_ratio = 1.6;
        /* Wiki Dead-End #42: only exempt childless-leaf saturation when acc >= max(3, W/2)! */
        if (hit_leaf && accepted >= std::max<uint32_t>(3u, W / 2u)) {
            if (obs_ratio > tree_calib_) tree_calib_ = std::min(1.35, 0.85 * tree_calib_ + 0.15 * obs_ratio);
        } else {
            tree_calib_ = std::max(0.35, std::min(1.35, 0.85 * tree_calib_ + 0.15 * obs_ratio));
        }
        if (ar_ms_ > 0.0) {
            double spec_rate = (double)(accepted + 1u) / std::max(draft_ms + verify_ms, 1e-4);
            if (spec_rate < (1.0 / ar_ms_) * 0.85) {
                if (++sub_ar_streak_ >= 4) {
                    parked_ar_left_ = reprobe_span_;
                    reprobe_span_ = std::min(16, reprobe_span_ * 2);
                    sub_ar_streak_ = 0;
                }
            } else {
                sub_ar_streak_ = 0;
                reprobe_span_ = 8;
            }
        }
    }

    uint32_t try_prompt_lookup(const std::vector<int32_t>& history, uint32_t max_k, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        const int n = (int)history.size();
        if (max_k == 0u || n < 16 || lookup_acc_ema_ < 0.35) return 0u;
        const int scan_lo = std::max(0, n - 32768);
        if (indexed_len_ > n) { ngram_index_.clear(); indexed_len_ = 0; }
        const int idx_start = std::max(2, std::max(indexed_len_, scan_lo + 2));
        for (int i = idx_start; i < n - 1; ++i) {
            uint64_t h = ((uint64_t)(uint32_t)history[i - 2] * 0x9E3779B97F4A7C15ULL)
                       ^ ((uint64_t)(uint32_t)history[i - 1] * 0xBF58476D1CE4E5B9ULL)
                       ^ ((uint64_t)(uint32_t)history[i]     * 0x94D049BB133111EBULL);
            h ^= (h >> 30);
            auto& b = ngram_index_[h];
            b.pos[3] = b.pos[2]; b.pos[2] = b.pos[1]; b.pos[1] = b.pos[0];
            b.pos[0] = i;
            if (b.cnt < 4) ++b.cnt;
        }
        indexed_len_ = std::max(indexed_len_, n - 1);
        uint64_t qh = ((uint64_t)(uint32_t)history[n - 3] * 0x9E3779B97F4A7C15ULL)
                    ^ ((uint64_t)(uint32_t)history[n - 2] * 0xBF58476D1CE4E5B9ULL)
                    ^ ((uint64_t)(uint32_t)history[n - 1] * 0x94D049BB133111EBULL);
        qh ^= (qh >> 30);
        auto it = ngram_index_.find(qh);
        if (it == ngram_index_.end()) return 0u;
        const int max_gram = std::min(16, n - 1);
        int best_pos = -1, best_len = 0;
        for (int c = 0; c < it->second.cnt; ++c) {
            const int end_i = it->second.pos[c];
            if (end_i < scan_lo + 4 || end_i >= n - 1) continue;
            if (history[end_i] != history[n - 1] || history[end_i - 1] != history[n - 2] || history[end_i - 2] != history[n - 3]) continue;
            int mlen = 3;
            while (mlen < max_gram && end_i - mlen >= scan_lo && history[end_i - mlen] == history[n - 1 - mlen]) ++mlen;
            if (mlen >= 5 && mlen > best_len && end_i + 1 < n) {
                best_len = mlen; best_pos = end_i + 1;
                if (mlen >= 8) break;
            }
        }
        if (best_pos < 0) return 0u;
        int copy_k = std::min((int)max_k, n - best_pos);
        if (best_len < 6) copy_k = std::min(copy_k, 10);
        if (copy_k < 4) return 0u;
        out_draft.assign(history.begin() + best_pos, history.begin() + best_pos + copy_k);
        return (uint32_t)copy_k;
    }

    uint32_t choose_depth(uint32_t remaining_budget, uint32_t fixed_k) const {
        if (remaining_budget <= 1u) return 0u;
        if (fixed_k > 0u) return std::min({ fixed_k, 15u, remaining_budget - 1u });
        if (parked_ar_left_ > 0) return 0u;
        const uint32_t cap = std::min(max_depth_, remaining_budget - 1u);
        const double est_ar = (ar_ms_ > 0.0) ? ar_ms_ : ((last_w_ > 0u && verify_ms_[last_w_] > 0.0) ? (verify_ms_[last_w_] / width_cost(last_w_)) : 0.0);
        if (est_ar <= 0.0) return std::min(start_depth_, cap);

        static constexpr uint32_t kLadder[] = { 3u, 5u, 7u, 9u, 11u, 13u, 15u };
        uint32_t best_k = 0u;
        double best_rate = (1.0 / est_ar) * 0.90;
        double expected = 1.0, reach = 1.0;
        uint32_t j = 0u, last = 0u;
        for (uint32_t k : kLadder) {
            const uint32_t kc = std::min(k, cap);
            if (kc == last) break;
            last = kc;
            for (; j < kc; ++j) {
                reach *= accept_rate(j);
                expected += reach;
            }
            const double v_ms = (verify_ms_[kc + 1u] > 0.0) ? verify_ms_[kc + 1u] : (est_ar * width_cost(kc + 1u));
            const double d_ms = (draft_ms_[kc] > 0.0) ? draft_ms_[kc] : ((any_draft_ms_ > 0.0) ? any_draft_ms_ : (0.13 * est_ar));
            const double rate = expected / std::max(d_ms + v_ms, 1e-4);
            if (rate > best_rate) { best_rate = rate; best_k = kc; }
        }
        if (best_k == 0u && ar_steps_ >= 16) best_k = std::min(3u, cap);
        return best_k;
    }

    void observe_ar(double ar_ms) {
        if (ar_ms <= 0.0) return;
        ar_ms_ = (ar_ms_ <= 0.0) ? ar_ms : (0.75 * ar_ms_ + 0.25 * ar_ms);
        ++ar_steps_;
        if (parked_ar_left_ > 0) --parked_ar_left_;
    }

    void observe_spec(uint32_t depth, uint32_t accepted, double draft_ms, double verify_ms, bool used_lookup) {
        ++spec_cycles_;
        last_depth_ = depth;
        if (used_lookup) {
            double frac = (double)accepted / std::max(1u, depth);
            lookup_acc_ema_ = 0.8 * lookup_acc_ema_ + 0.2 * frac;
        } else {
            ar_steps_ = 0;
            constexpr double kDecay = 0.90;
            const uint32_t seen = std::min(accepted + 1u, depth);
            const double keep = std::pow(0.97, (double)seen);
            all_acc_ = all_acc_ * keep + (double)std::min(accepted, depth);
            all_obs_ = all_obs_ * keep + (double)seen;
            for (uint32_t j = 0; j < depth && j < 16u; ++j) {
                if (j < accepted) {
                    pos_acc_[j] = pos_acc_[j] * kDecay + 1.0;
                    pos_obs_[j] = pos_obs_[j] * kDecay + 1.0;
                } else if (j == accepted) {
                    pos_acc_[j] = pos_acc_[j] * kDecay;
                    pos_obs_[j] = pos_obs_[j] * kDecay + 1.0;
                    break;
                }
            }
            if (depth >= 1u && depth <= 15u && draft_ms > 0.0) {
                draft_ms_[depth] = (draft_ms_[depth] <= 0.0) ? draft_ms : (0.75 * draft_ms_[depth] + 0.25 * draft_ms);
                any_draft_ms_ = draft_ms_[depth];
            }
        }
        const uint32_t W = depth + 1u;
        if (W >= 2u && W <= 16u && verify_ms > 0.0) {
            verify_ms_[W] = (verify_ms_[W] <= 0.0) ? verify_ms : (0.75 * verify_ms_[W] + 0.25 * verify_ms);
            last_w_ = W;
        }
        if (ar_ms_ > 0.0) {
            double spec_rate = (double)(accepted + 1u) / std::max(draft_ms + verify_ms, 1e-4);
            if (spec_rate < (1.0 / ar_ms_) * 0.85) {
                if (++sub_ar_streak_ >= 4) {
                    parked_ar_left_ = reprobe_span_;
                    reprobe_span_ = std::min(16, reprobe_span_ * 2); /* Wave 14 cap <= 16 */
                    sub_ar_streak_ = 0;
                }
            } else {
                sub_ar_streak_ = 0;
                reprobe_span_ = 8;
            }
        }
    }

private:
    double accept_rate(uint32_t j) const {
        constexpr double kLean = 4.0;
        return (pos_acc_[j] + kLean * all_acc_ / all_obs_) / (pos_obs_[j] + kLean);
    }
    static double width_cost(uint32_t W) { return 1.0 + 0.03 * (double)(W - 1u); }

    struct PosBucket { int32_t pos[4] = { -1, -1, -1, -1 }; int8_t cnt = 0; };
    uint32_t max_depth_ = 15u, start_depth_ = 7u, last_depth_ = 7u;
    double   pos_acc_[16]{}, pos_obs_[16]{};
    double   all_acc_ = 1.68, all_obs_ = 2.0;
    int      ar_steps_ = 0;
    double   ar_ms_ = 0.0;
    double   draft_ms_[17]{}, verify_ms_[34]{};
    int      parked_ar_left_ = 0, sub_ar_streak_ = 0, reprobe_span_ = 8;
    double   lookup_acc_ema_ = 0.85;
    std::unordered_map<uint64_t, PosBucket> ngram_index_;
    int      indexed_len_ = 0;
    uint64_t spec_cycles_ = 0;
    double   any_draft_ms_ = 0.0;
    uint32_t last_w_ = 0u;
    double   tree_calib_ = 1.0, tree_draft_ms_ = 0.0;
};

struct MetalDFlash2Layer {
    id<MTLBuffer> in_norm = nil, post_attn_norm = nil, q_norm = nil, k_norm = nil;
    id<MTLBuffer> attn_conv_base = nil, mlp_conv_base = nil;
    MetalMatrix   attn_conv_proj, mlp_conv_proj;
    MetalMatrix   q_proj, k_proj, v_proj, o_proj;
    MetalMatrix   gate_proj, up_proj, down_proj;
    id<MTLBuffer> k_cache = nil, v_cache = nil;
};

struct BeMetalDFlash2Drafter {
    bool loaded = false;
    uint32_t num_layers = 5, hidden_size = 2048, inter_size = 6144;
    uint32_t q_heads = 16, kv_heads = 2, head_dim = 128, vocab_size = 248320;
    uint32_t sliding_window = 2048, kv_cap = 2176, block_size = 8;
    int32_t  mask_token_id = 248077;
    uint32_t conv_kernel_size = 2, conv_group_size = 16;
    uint32_t selector_rank = 256, selector_top_k = 16;
    float    rms_eps = 1e-6f, rope_theta = 10000000.0f, output_mult = 1.0f, final_softcap = 0.0f;
    bool     softcap_after_corr = false, has_selector = false, is_causal = true;
    std::vector<uint8_t> layer_causal;
    std::vector<uint32_t> target_layer_ids;
    std::unordered_map<uint32_t, uint32_t> tap_slot_by_layer;

    /* Pipelines */
    id<MTLComputePipelineState> p_cap_tap = nil, p_conv0 = nil, p_conv1_rms = nil;
    id<MTLComputePipelineState> p_qkr_kv = nil, p_attn = nil;
    id<MTLComputePipelineState> p_idx_aff = nil, p_idx_bf16 = nil, p_q4_sg32_lm = nil, p_top16 = nil, p_top16_part = nil, p_top16_merge = nil, p_markov = nil, p_lattice_edges = nil, p_markov_tree = nil, p_gather_taps = nil;
    id<MTLComputePipelineState> p_spec_sample_s1 = nil, p_spec_sample_s2 = nil;
    id<MTLComputePipelineState> p_exact_res_s1 = nil, p_exact_res_s2 = nil, p_exact_reject = nil, p_ytree_select = nil;
    id<MTLComputePipelineState> p_eagle3_fuse3 = nil, p_eagle3_fc_in = nil, p_eagle3_post_norm = nil;

    /* Weights */
    MetalMatrix fc, sel_hidden_proj, q4_head;
    id<MTLBuffer> hidden_norm = nil, final_norm = nil, inv_freq = nil;
    id<MTLBuffer> pred_cb = nil, succ_cb = nil;
    std::vector<MetalDFlash2Layer> layers;
    uint64_t weight_bytes = 0;
    uint64_t checkpoint = 0ULL; /* PR #49: config + shard file identity for saved KV windows */

    /* Runtime state & GPU buffers */
    uint32_t kv_len = 0, commit_chunk = 2048, max_rows = 16, tap_cap_rows = 0;
    id<MTLBuffer> b_taps = nil, b_ids = nil, b_h = nil, b_x = nil, b_prep = nil, b_y = nil, b_delta = nil;
    id<MTLBuffer> b_q = nil, b_k = nil, b_v = nil, b_attn = nil, b_gate = nil, b_up = nil, b_act = nil;
    id<MTLBuffer> b_k_conc = nil, b_v_conc = nil;
    id<MTLBuffer> b_sel_h = nil, b_logits = nil, b_top16 = nil, b_top16_part = nil, b_out_ids = nil, b_lattice_edges = nil, b_tree_out = nil;
    id<MTLBuffer> b_samp_cands = nil, b_samp_stats = nil, b_samp_draft = nil, b_samp_depth = nil, b_samp_tok = nil, b_samp_acc = nil;

    /* Wave 12C: 2-Tier Progressive Draft Vocabulary (Tier 1: 32K fast base -> auto-promotes to Tier 2: 96K on OOV rise!) */
    uint32_t tier1_base_vocab = 32768u;
    uint32_t tier2_base_vocab = 98304u;
    uint32_t active_base_vocab = 32768u;
    uint32_t vocab_tier = 1u;
    uint32_t vocab_oov_hits = 0u, vocab_obs = 0u;
    std::vector<int32_t> h_active_rows;
    std::vector<uint8_t> h_active_bitmap;
    id<MTLBuffer> b_active_rows = nil;
    uint32_t active_count = 0;
    bool active_dirty = true;
    bool sampler_ready = false;

    BeMetalAdaptiveSpecCtrl ctrl;

    void reset_kv() { kv_len = 0; }

    void reset_active_vocab() {
        vocab_tier = (getenv("BE_DF2_TIER2") != nullptr && atoi(getenv("BE_DF2_TIER2")) != 0) ? 2u : 1u;
        active_base_vocab = (vocab_tier == 1u && vocab_size > 65536u) ? tier1_base_vocab : tier2_base_vocab;
        vocab_oov_hits = 0u; vocab_obs = 0u;
        h_active_rows.clear();
        h_active_bitmap.assign(vocab_size, 0u);
        active_dirty = true;
        auto add = [&](int32_t t) {
            if (t >= 0 && (uint32_t)t < vocab_size && !h_active_bitmap[(size_t)t]) {
                h_active_bitmap[(size_t)t] = 1u;
                h_active_rows.push_back(t);
            }
        };
        uint32_t base_lim = std::min(vocab_size, active_base_vocab);
        h_active_rows.reserve(std::min(vocab_size, tier2_base_vocab) + 1024u);
        for (uint32_t t = 0u; t < base_lim; ++t) add((int32_t)t);
        if (vocab_size > 248000u) {
            for (uint32_t t = 248000u; t < std::min(vocab_size, 248100u); ++t) add((int32_t)t);
        }
    }

    void promote_vocab_tier2() {
        if (vocab_tier >= 2u || vocab_size <= active_base_vocab) return;
        vocab_tier = 2u;
        active_base_vocab = std::min(vocab_size, tier2_base_vocab);
        /* Rebuild contiguous [0 .. active_base_vocab) prefix first so q4_head aligns identically! */
        std::vector<int32_t> extras;
        for (int32_t t : h_active_rows) if ((uint32_t)t >= active_base_vocab) extras.push_back(t);
        h_active_rows.clear();
        h_active_bitmap.assign(vocab_size, 0u);
        for (uint32_t t = 0u; t < active_base_vocab; ++t) { h_active_bitmap[t] = 1u; h_active_rows.push_back((int32_t)t); }
        for (int32_t t : extras) {
            if (t >= 0 && (uint32_t)t < vocab_size && !h_active_bitmap[(size_t)t]) {
                h_active_bitmap[(size_t)t] = 1u;
                h_active_rows.push_back(t);
            }
        }
        active_dirty = true;
    }

    void note_token(int32_t t) {
        if (t < 0 || (uint32_t)t >= vocab_size) return;
        ++vocab_obs;
        if (!h_active_bitmap[(size_t)t]) {
            ++vocab_oov_hits;
            h_active_bitmap[(size_t)t] = 1u;
            h_active_rows.push_back(t);
            active_dirty = true;
            if (vocab_tier == 1u && vocab_obs >= 64u && (vocab_oov_hits * 25u > vocab_obs || h_active_rows.size() > active_base_vocab + 2048u)) {
                promote_vocab_tier2();
            }
        }
    }

    void note_tokens(const int32_t* toks, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) note_token(toks[i]);
    }

    void sync_active_vocab() {
        if (!active_dirty || !b_active_rows) return;
        active_count = (uint32_t)h_active_rows.size();
        if (active_count > 0u) memcpy([b_active_rows contents], h_active_rows.data(), active_count * 4u);
        active_dirty = false;
    }

    template <typename AotCacheT = void>
    bool init_pipelines(id<MTLDevice> dev, AotCacheT* aot_cache = nullptr) {
        if (p_cap_tap && p_spec_sample_s1 && p_spec_sample_s2 && p_lattice_edges) return true;
        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        if constexpr (!std::is_void_v<AotCacheT>) {
            if (aot_cache) {
                lib = aot_cache->load_library("dflash2", kMetalDFlash2MSL, false, true, true, nullptr, &err);
            }
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDFlash2MSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) {
            fprintf(stderr, "kMetalDFlash2MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_void_v<AotCacheT>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> pso = aot_cache->get_pso("dflash2", lib, nm, false);
                    if (pso) return pso;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_cap_tap        = mk("be_m_df2_capture_tap");
        p_conv0          = mk("be_m_df2_conv0");
        p_conv1_rms      = mk("be_m_df2_conv1_add_rms");
        p_qkr_kv         = mk("be_m_df2_qknorm_rope_kv_ring");
        p_attn           = mk("be_m_df2_noncausal_attn");
        p_idx_aff        = mk("be_m_df2_idx_lm_affine");
        p_idx_bf16       = mk("be_m_df2_idx_lm_bf16");
        p_q4_sg32_lm     = mk("be_m_df2_q4_sg32_lm");
        p_top16          = mk("be_m_df2_extract_top16");
        p_top16_part     = mk("be_m_df2_top16_part");
        p_top16_merge    = mk("be_m_df2_top16_merge");
        p_markov         = mk("be_m_df2_markov_select");
        p_lattice_edges  = mk("be_m_dflash2_lattice_edges");
        p_markov_tree    = mk("be_m_df2_markov_tree_select");
        p_gather_taps    = mk("be_m_df2_gather_taps");
        p_spec_sample_s1   = mk("be_m_spec_sample_s1");
        p_spec_sample_s2   = mk("be_m_spec_sample_s2");
        p_exact_res_s1     = mk("be_spec_residual_sample_s1");
        p_exact_res_s2     = mk("be_spec_residual_sample_s2");
        p_exact_reject     = mk("be_spec_exact_reject_sample");
        p_ytree_select     = mk("be_spec_ytree_select_best_branch");
        p_eagle3_fuse3     = mk("be_spec_eagle3_fuse_3layer");
        p_eagle3_fc_in     = mk("be_spec_eagle3_fc_block_in");
        p_eagle3_post_norm = mk("be_spec_eagle3_post_norm");
        return (p_cap_tap && p_conv0 && p_conv1_rms && p_qkr_kv && p_attn && p_idx_aff && p_idx_bf16 && p_q4_sg32_lm &&
                p_top16 && p_top16_part && p_top16_merge && p_markov && p_lattice_edges && p_markov_tree && p_gather_taps &&
                p_spec_sample_s1 && p_spec_sample_s2 && p_exact_res_s1 && p_exact_res_s2 && p_exact_reject &&
                p_ytree_select && p_eagle3_fuse3 && p_eagle3_fc_in && p_eagle3_post_norm);
    }

    template <typename AotCacheT = void>
    bool init_sampler(id<MTLDevice> dev, uint32_t max_samp_m = 36u, AotCacheT* aot_cache = nullptr) {
        if (sampler_ready) return true;
        if (!init_pipelines(dev, aot_cache)) return false;
        b_samp_cands = [dev newBufferWithLength:(size_t)max_samp_m * 256u * 8u options:MTLResourceStorageModePrivate];
        b_samp_stats = [dev newBufferWithLength:(size_t)max_samp_m * 32u * 8u options:MTLResourceStorageModePrivate];
        b_samp_draft = [dev newBufferWithLength:(size_t)max_samp_m * 4u options:MTLResourceStorageModeShared];
        b_samp_depth = [dev newBufferWithLength:(size_t)max_samp_m * 4u options:MTLResourceStorageModeShared];
        b_samp_tok   = [dev newBufferWithLength:(size_t)max_samp_m * 4u options:MTLResourceStorageModeShared];
        b_samp_acc   = [dev newBufferWithLength:(size_t)max_samp_m * 4u options:MTLResourceStorageModeShared];
        sampler_ready = (p_spec_sample_s1 && p_spec_sample_s2 && b_samp_cands && b_samp_stats && b_samp_draft && b_samp_depth && b_samp_tok && b_samp_acc);
        return sampler_ready;
    }

    /* Wave 8B + 12C: Build Contiguous Q4/g64 Proposal-Only Head up to Tier-2 (96K) so Tier-1->Tier-2 promotion is instant! */
    void build_q4_proposal_head(id<MTLDevice> dev, const MetalMatrix& d_head) {
        if (getenv("BE_DF2_Q4_HEAD") != nullptr && atoi(getenv("BE_DF2_Q4_HEAD")) == 0) return;
        if (d_head.kind != 4u || d_head.bits != 8u || d_head.gs != 64u || d_head.signs != nil) return;
        if ((d_head.K & 63u) != 0u || d_head.N < 100000u || !d_head.w || !d_head.s || !d_head.b) return;
        const uint32_t N = std::min<uint32_t>(d_head.N, tier2_base_vocab);
        const uint32_t K = d_head.K, gs = 64u, gpr = K / gs, wpr = K / 8u;
        const uint8_t* sw = (const uint8_t*)[d_head.w contents] + d_head.w_off;
        const uint16_t* ss = (const uint16_t*)[d_head.s contents];
        const uint16_t* sb = (const uint16_t*)[d_head.b contents];
        if (!sw || !ss || !sb) return;
        auto bf16_f = [](uint16_t b) -> float { uint32_t u = (uint32_t)b << 16u; float f = 0.0f; memcpy(&f, &u, 4); return f; };
        auto f_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0; memcpy(&u, &f, 4);
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16u) | 0x0040u);
            return (uint16_t)((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
        };
        id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)N * wpr * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)N * gpr * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)N * gpr * 2u options:MTLResourceStorageModeShared];
        uint32_t* dw = (uint32_t*)[bw contents];
        uint16_t* ds = (uint16_t*)[bs contents];
        uint16_t* db = (uint16_t*)[bb contents];
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* wr = sw + (size_t)r * K;
            const uint16_t* sr = ss + (size_t)r * gpr;
            const uint16_t* br = sb + (size_t)r * gpr;
            uint32_t* dwr = dw + (size_t)r * wpr;
            uint16_t* dsr = ds + (size_t)r * gpr;
            uint16_t* dbr = db + (size_t)r * gpr;
            for (uint32_t g = 0u; g < gpr; ++g) {
                float sc8 = bf16_f(sr[g]), bi8 = bf16_f(br[g]);
                const uint8_t* wg = wr + g * gs;
                uint8_t mn = wg[0], mx = wg[0];
                for (uint32_t j = 1u; j < gs; ++j) { if (wg[j] < mn) mn = wg[j]; if (wg[j] > mx) mx = wg[j]; }
                float fmin = bi8 + sc8 * (float)mn;
                float fmax = bi8 + sc8 * (float)mx;
                uint16_t b_bf = f_bf16(fmin);
                float bi4 = bf16_f(b_bf);
                uint16_t s_bf = f_bf16((fmax > bi4) ? ((fmax - bi4) * (1.0f / 15.0f)) : 0.0f);
                float sc4 = bf16_f(s_bf);
                float inv_s = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;
                dsr[g] = s_bf; dbr[g] = b_bf;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    uint32_t pack = 0u;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        float v = bi8 + sc8 * (float)wg[w * 8u + i];
                        int q = (int)lrintf((v - bi4) * inv_s);
                        if (q < 0) q = 0; else if (q > 15) q = 15;
                        pack |= ((uint32_t)q << (i * 4u));
                    }
                    dwr[g * 8u + w] = pack;
                }
            }
        }
        q4_head.w = bw; q4_head.w_off = 0u; q4_head.w_len = (size_t)N * wpr * 4u; q4_head.is_mmap = false;
        q4_head.s = bs; q4_head.b = bb;
        q4_head.kind = 4u; q4_head.bits = 4u; q4_head.gs = gs; q4_head.wpr = wpr;
        q4_head.N = N; q4_head.K = K;
        weight_bytes += [bw length] + [bs length] + [bb length];
    }

    template <typename AotCacheT = void>
    bool load(id<MTLDevice> dev, const std::string& ddir, uint32_t target_H, uint32_t target_V, uint32_t target_L, uint32_t max_m_in, AotCacheT* aot_cache = nullptr) {
        std::string cfg_path = ddir + "/config.json";
        FILE* cf = fopen(cfg_path.c_str(), "rb");
        if (!cf) return false;
        fseek(cf, 0, SEEK_END); long csz = ftell(cf); fseek(cf, 0, SEEK_SET);
        std::string ctxt(csz, '\0'); fread(ctxt.data(), 1, csz, cf); fclose(cf);
        JVal rcfg; JParser jp{ ctxt.data(), ctxt.size(), 0 };
        if (!jp.pval(rcfg)) return false;
        if (!init_pipelines(dev, aot_cache)) return false;

        const JVal* tcfg = (rcfg.get("text_config") && rcfg.get("text_config")->kind == JVal::Obj) ? rcfg.get("text_config") : &rcfg;
        hidden_size    = (uint32_t)tcfg->i64("hidden_size", rcfg.i64("hidden_size", target_H));
        if (hidden_size != target_H) return false;
        num_layers     = (uint32_t)tcfg->i64("num_hidden_layers", rcfg.i64("num_hidden_layers", 5));
        inter_size     = (uint32_t)tcfg->i64("intermediate_size", rcfg.i64("intermediate_size", hidden_size * 3));
        q_heads        = (uint32_t)tcfg->i64("num_attention_heads", rcfg.i64("num_attention_heads", 16));
        kv_heads       = (uint32_t)tcfg->i64("num_key_value_heads", rcfg.i64("num_key_value_heads", 2));
        head_dim       = (uint32_t)tcfg->i64("head_dim", rcfg.i64("head_dim", hidden_size / q_heads));
        vocab_size     = target_V;
        sliding_window = (uint32_t)tcfg->i64("sliding_window", rcfg.i64("sliding_window", 2048));
        rms_eps        = (float)tcfg->f64("rms_norm_eps", rcfg.f64("rms_norm_eps", 1e-6));
        rope_theta     = (float)tcfg->f64("rope_theta", rcfg.f64("rope_theta", 10000000.0));
        if (const JVal* rp = tcfg->get("rope_parameters"); rp && rp->kind == JVal::Obj && rp->get("rope_theta")) {
            rope_theta = (float)rp->f64("rope_theta", rope_theta);
        }
        block_size     = (uint32_t)rcfg.i64("block_size", tcfg->i64("block_size", 8));
        bool has_is_causal = (tcfg->get("is_causal") && tcfg->get("is_causal")->kind == JVal::Bool) ||
                             (rcfg.get("is_causal") && rcfg.get("is_causal")->kind == JVal::Bool);
        is_causal = has_is_causal ? tcfg->boolean("is_causal", rcfg.boolean("is_causal", true)) : true;
        layer_causal.assign(num_layers, is_causal ? 1u : 0u);
        if (!has_is_causal) {
            const JVal* lt = tcfg->get("layer_types") ? tcfg->get("layer_types") : rcfg.get("layer_types");
            if (lt && lt->kind == JVal::Arr) {
                for (uint32_t i = 0u; i < num_layers && i < lt->arr.size(); ++i) {
                    layer_causal[i] = (lt->arr[i].str == "sliding_attention") ? 1u : 0u;
                }
            }
        }

        const JVal* dc = rcfg.get("dflash_config");
        if (!dc || dc->kind != JVal::Obj) dc = rcfg.get("dspark_config");
        if (dc && dc->kind == JVal::Obj) {
            block_size       = (uint32_t)dc->i64("block_size", block_size);
            mask_token_id    = (int32_t)dc->i64("mask_token_id", dc->i64("noise_token_id", mask_token_id));
            conv_kernel_size = (uint32_t)dc->i64("conv_kernel_size", 0);
            conv_group_size  = (uint32_t)dc->i64("conv_group_size", 16);
            selector_rank    = (uint32_t)dc->i64("selector_rank", selector_rank);
            selector_top_k   = (uint32_t)dc->i64("selector_top_k", selector_top_k);
            output_mult      = (float)dc->f64("output_multiplier", 1.0);
            if (dc->get("final_logit_softcapping") && dc->get("final_logit_softcapping")->kind == JVal::Num) {
                final_softcap = (float)dc->f64("final_logit_softcapping", 0.0);
            }
            if (const JVal* tids = dc->get("target_layer_ids"); tids && tids->kind == JVal::Arr) {
                target_layer_ids.clear();
                for (const auto& x : tids->arr) target_layer_ids.push_back((uint32_t)llround(x.num));
            }
        } else {
            conv_kernel_size = 0u;
            mask_token_id = (int32_t)rcfg.i64("mask_token_id", rcfg.i64("noise_token_id", tcfg->i64("mask_token_id", mask_token_id)));
            if (const JVal* tids = rcfg.get("target_layer_ids"); tids && tids->kind == JVal::Arr) {
                target_layer_ids.clear();
                for (const auto& x : tids->arr) target_layer_ids.push_back((uint32_t)llround(x.num));
            } else if (const JVal* tids2 = tcfg->get("target_layer_ids"); tids2 && tids2->kind == JVal::Arr) {
                target_layer_ids.clear();
                for (const auto& x : tids2->arr) target_layer_ids.push_back((uint32_t)llround(x.num));
            }
        }
        if (target_layer_ids.empty()) return false;
        /* Handle 1-based target_layer_ids (e.g. Inkling-2-Mini [5, 23, 41, 48] on 48 virtual layers!) */
        uint32_t max_tid = 0u;
        for (uint32_t tid_v : target_layer_ids) max_tid = std::max(max_tid, tid_v);
        bool one_based_taps = (max_tid == target_L && target_L > 0u);
        tap_slot_by_layer.clear();
        for (uint32_t i = 0; i < target_layer_ids.size(); ++i) {
            uint32_t li_idx = one_based_taps ? (target_layer_ids[i] - 1u) : target_layer_ids[i];
            if (li_idx < target_L) tap_slot_by_layer[li_idx] = i;
        }

        /* Index safetensors in ddir */
        std::unordered_map<std::string, TensorInfo> dts;
        DIR* dp = opendir(ddir.c_str());
        if (!dp) return false;
        std::vector<std::string> shards;
        while (struct dirent* e = readdir(dp)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") shards.push_back(ddir + "/" + n);
        }
        closedir(dp);
        std::sort(shards.begin(), shards.end());
        if (shards.empty()) return false;
        for (const auto& sp : shards) {
            FILE* f = fopen(sp.c_str(), "rb"); if (!f) continue;
            uint64_t hl = 0; fread(&hl, 8, 1, f);
            std::string ht(hl, '\0'); fread(ht.data(), 1, hl, f); fclose(f);
            JVal hv; JParser hp{ ht.data(), ht.size(), 0 }; hp.pval(hv);
            for (const auto& kv : hv.obj) {
                if (kv.first == "__metadata__" || kv.second.kind != JVal::Obj) continue;
                TensorInfo ti; ti.file = sp; ti.dtype = kv.second.string("dtype");
                if (auto sh = kv.second.get("shape")) for (auto& x : sh->arr) ti.shape.push_back((uint64_t)llround(x.num));
                if (auto of = kv.second.get("data_offsets")) {
                    uint64_t s0 = (uint64_t)llround(of->arr[0].num), s1 = (uint64_t)llround(of->arr[1].num);
                    ti.off = 8 + hl + s0; ti.len = s1 - s0;
                }
                dts[kv.first] = std::move(ti);
            }
        }

        uint32_t n_taps = (uint32_t)target_layer_ids.size();
        uint64_t wt = 0;
        const bool quant_trunk_q8 = (getenv("BE_DF2_BF16") == nullptr || atoi(getenv("BE_DF2_BF16")) == 0);
        const bool quant_mlp_q4   = (getenv("BE_DF2_MLP_Q4") != nullptr && atoi(getenv("BE_DF2_MLP_Q4")) != 0);
        const bool quant_fc_q8    = (getenv("BE_DF2_FC_Q8") != nullptr) ? (atoi(getenv("BE_DF2_FC_Q8")) != 0) : quant_trunk_q8;
        auto q_bf16_mat = [&](MetalMatrix& m, uint32_t bits) {
            if (!quant_trunk_q8 || m.kind != 2u || !m.w || (m.K & 63u) != 0u || m.N == 0u) return;
            const uint32_t gs = 64u, gpr = m.K / gs, wpr = (bits == 4u) ? (m.K / 8u) : (m.K / 4u);
            const uint16_t* src = (const uint16_t*)[m.w contents];
            if (!src) return;
            auto f32_to_bf16 = [](float f) -> uint16_t {
                uint32_t u = 0; memcpy(&u, &f, 4);
                if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16u) | 0x0040u);
                uint32_t rb = 0x7FFFu + ((u >> 16u) & 1u);
                return (uint16_t)((u + rb) >> 16u);
            };
            auto bf16_to_f32 = [](uint16_t b) -> float {
                uint32_t u = (uint32_t)b << 16u; float f = 0.0f; memcpy(&f, &u, 4); return f;
            };
            id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)m.N * wpr * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)m.N * gpr * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)m.N * gpr * 2u options:MTLResourceStorageModeShared];
            uint32_t* dst_w32 = (uint32_t*)[bw contents];
            uint8_t* dst_w8 = (uint8_t*)[bw contents];
            uint16_t* dst_s = (uint16_t*)[bs contents];
            uint16_t* dst_b = (uint16_t*)[bb contents];
            const float inv_qmax = (bits == 4u) ? (1.0f / 15.0f) : (1.0f / 255.0f);
            const int qmax = (bits == 4u) ? 15 : 255;
            for (uint32_t r = 0u; r < m.N; ++r) {
                const uint16_t* sr = src + (size_t)r * m.K;
                uint32_t* dr32 = dst_w32 + (size_t)r * wpr;
                uint8_t* dr8 = dst_w8 + (size_t)r * m.K;
                uint16_t* dsr = dst_s + (size_t)r * gpr;
                uint16_t* dbr = dst_b + (size_t)r * gpr;
                for (uint32_t g = 0u; g < gpr; ++g) {
                    const uint16_t* sg = sr + g * gs;
                    float vals[64];
                    float mn = bf16_to_f32(sg[0]), mx = mn;
                    vals[0] = mn;
                    for (uint32_t j = 1u; j < gs; ++j) {
                        float v = bf16_to_f32(sg[j]); vals[j] = v;
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    uint16_t b_bf = f32_to_bf16(mn);
                    float bi = bf16_to_f32(b_bf);
                    float sc_raw = (mx > bi) ? ((mx - bi) * inv_qmax) : 0.0f;
                    uint16_t s_bf = f32_to_bf16(sc_raw);
                    float sc = bf16_to_f32(s_bf);
                    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    dsr[g] = s_bf; dbr[g] = b_bf;
                    if (bits == 4u) {
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            uint32_t pack = 0u;
                            for (uint32_t i = 0u; i < 8u; ++i) {
                                int q = (int)lrintf((vals[w * 8u + i] - bi) * inv_s);
                                if (q < 0) q = 0; else if (q > qmax) q = qmax;
                                pack |= ((uint32_t)q << (i * 4u));
                            }
                            dr32[g * 8u + w] = pack;
                        }
                    } else {
                        uint8_t* dg = dr8 + g * gs;
                        for (uint32_t j = 0u; j < gs; ++j) {
                            int q = (int)lrintf((vals[j] - bi) * inv_s);
                            if (q < 0) q = 0; else if (q > qmax) q = qmax;
                            dg[j] = (uint8_t)q;
                        }
                    }
                }
            }
            size_t old_b = [m.w length];
            size_t new_b = [bw length] + [bs length] + [bb length];
            m.w = bw; m.s = bs; m.b = bb;
            m.kind = 4u; m.bits = bits; m.gs = gs; m.wpr = wpr;
            if (wt >= old_b) wt = wt - old_b + new_b;
        };
        auto q8_bf16_mat = [&](MetalMatrix& m) { q_bf16_mat(m, 8u); };

        /* Auto-detect tensor prefix (DFlash2 "", Qwen3DSpark "model."/"dspark.", DSparkMiniMax "language_model.model.dspark.") */
        std::string pfx;
        for (const char* cand : { "", "model.", "dspark.", "language_model.model.dspark." }) {
            if (mtl_has_any(dts, std::string(cand) + "fc")) { pfx = cand; break; }
        }
        load_mtl_matrix(dev, dts, pfx + "fc", hidden_size, n_taps * hidden_size, fc, wt, 0u, false);
        if (quant_fc_q8) q8_bf16_mat(fc);
        hidden_norm = load_vec_f32_mtl(dev, dts, pfx + "hidden_norm.weight", wt);
        final_norm  = load_vec_f32_mtl(dev, dts, pfx + "norm.weight", wt);
        if (!final_norm) final_norm = load_vec_f32_mtl(dev, dts, pfx + "final_norm.weight", wt);
        if (!fc.w || !hidden_norm || !final_norm) return false;

        if (mtl_has_any(dts, pfx + "candidate_selector.hidden_projection") &&
            dts.count(pfx + "candidate_selector.predecessor_codebook") &&
            dts.count(pfx + "candidate_selector.successor_codebook")) {
            load_mtl_matrix(dev, dts, pfx + "candidate_selector.hidden_projection", selector_rank, hidden_size, sel_hidden_proj, wt, 0u, false);
            pred_cb = load_mtl_buf_nocache(dev, dts.at(pfx + "candidate_selector.predecessor_codebook"), wt);
            succ_cb = load_mtl_buf_nocache(dev, dts.at(pfx + "candidate_selector.successor_codebook"), wt);
            has_selector = (sel_hidden_proj.w && pred_cb && succ_cb);
        }

        const uint32_t conv_out = (conv_kernel_size > 0u && conv_group_size > 0u)
            ? (2u * conv_kernel_size * (hidden_size / conv_group_size)) : 0u;
        kv_cap = sliding_window + 128u;
        layers.resize(num_layers);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            auto& L = layers[li];
            std::string lp = pfx + "layers." + std::to_string(li);
            if (dts.count(lp + ".decoder_layer.input_layernorm.weight")) lp += ".decoder_layer";
            L.in_norm        = load_vec_f32_mtl(dev, dts, lp + ".input_layernorm.weight", wt);
            L.post_attn_norm = load_vec_f32_mtl(dev, dts, lp + ".post_attention_layernorm.weight", wt);
            L.q_norm         = load_vec_f32_mtl(dev, dts, lp + ".self_attn.q_norm.weight", wt);
            L.k_norm         = load_vec_f32_mtl(dev, dts, lp + ".self_attn.k_norm.weight", wt);
            if (dts.count(lp + ".attention_conv.base_kernel") && mtl_has_any(dts, lp + ".attention_conv.kernel_projection")) {
                L.attn_conv_base = load_mtl_buf_nocache(dev, dts.at(lp + ".attention_conv.base_kernel"), wt);
                load_mtl_matrix(dev, dts, lp + ".attention_conv.kernel_projection", conv_out, hidden_size, L.attn_conv_proj, wt, 0u, false);
            }
            if (dts.count(lp + ".mlp_conv.base_kernel") && mtl_has_any(dts, lp + ".mlp_conv.kernel_projection")) {
                L.mlp_conv_base = load_mtl_buf_nocache(dev, dts.at(lp + ".mlp_conv.base_kernel"), wt);
                load_mtl_matrix(dev, dts, lp + ".mlp_conv.kernel_projection", conv_out, hidden_size, L.mlp_conv_proj, wt, 0u, false);
            }
            load_mtl_matrix(dev, dts, lp + ".self_attn.q_proj", q_heads * head_dim, hidden_size, L.q_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".self_attn.k_proj", kv_heads * head_dim, hidden_size, L.k_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".self_attn.v_proj", kv_heads * head_dim, hidden_size, L.v_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".self_attn.o_proj", hidden_size, q_heads * head_dim, L.o_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".mlp.gate_proj", inter_size, hidden_size, L.gate_proj, wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".mlp.up_proj",   inter_size, hidden_size, L.up_proj,   wt, 0u, false);
            load_mtl_matrix(dev, dts, lp + ".mlp.down_proj", hidden_size, inter_size, L.down_proj, wt, 0u, false);
            q8_bf16_mat(L.q_proj); q8_bf16_mat(L.k_proj); q8_bf16_mat(L.v_proj); q8_bf16_mat(L.o_proj);
            if (L.attn_conv_proj.w) q8_bf16_mat(L.attn_conv_proj);
            if (L.mlp_conv_proj.w)  q8_bf16_mat(L.mlp_conv_proj);
            uint32_t mlp_bits = quant_mlp_q4 ? 4u : 8u;
            q_bf16_mat(L.gate_proj, mlp_bits); q_bf16_mat(L.up_proj, mlp_bits); q_bf16_mat(L.down_proj, mlp_bits);
            size_t kv_bytes = (size_t)kv_heads * kv_cap * head_dim * 2u;
            L.k_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
            L.v_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        }
        weight_bytes = wt;
        /* PR #49: Tie saved DFlash2 KV windows to exact drafter config + shard files. */
        {
            std::string cid = "DF2|" + ctxt;
            bool ok_ck = !shards.empty();
            for (const auto& sp : shards) {
                struct stat st{};
                if (stat(sp.c_str(), &st) != 0) { ok_ck = false; break; }
                cid += "|" + sp + "|" + std::to_string((long long)st.st_size) + "|" +
                       std::to_string((long long)st.st_mtimespec.tv_sec) + "." +
                       std::to_string((long long)st.st_mtimespec.tv_nsec) + "|" +
                       std::to_string((unsigned long long)st.st_ino);
            }
            checkpoint = ok_ck ? be_ssd_fnv1a_64(cid.data(), cid.size()) : 0ULL;
        }

        /* Precompute RoPE inverse frequencies */
        std::vector<float> inv(head_dim / 2u);
        for (uint32_t i = 0; i < head_dim / 2u; ++i) {
            inv[i] = powf(rope_theta, -(float)(2u * i) / (float)head_dim);
        }
        inv_freq = [dev newBufferWithBytes:inv.data() length:inv.size() * 4u options:MTLResourceStorageModeShared];

        /* Allocate runtime scratch buffers */
        commit_chunk = std::max(max_m_in, 2048u);
        tap_cap_rows = commit_chunk;
        b_taps        = [dev newBufferWithLength:(size_t)tap_cap_rows * n_taps * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_ids         = [dev newBufferWithLength:max_rows * 4u options:MTLResourceStorageModeShared];
        b_h           = [dev newBufferWithLength:(size_t)commit_chunk * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_x           = [dev newBufferWithLength:(size_t)commit_chunk * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_prep        = [dev newBufferWithLength:(size_t)max_rows * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_y           = [dev newBufferWithLength:(size_t)max_rows * hidden_size * 4u options:MTLResourceStorageModeShared];
        b_delta       = [dev newBufferWithLength:(size_t)max_rows * std::max(1u, conv_out) * 4u options:MTLResourceStorageModeShared];
        b_q           = [dev newBufferWithLength:(size_t)max_rows * q_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_k           = [dev newBufferWithLength:(size_t)commit_chunk * kv_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_v           = [dev newBufferWithLength:(size_t)commit_chunk * kv_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_k_conc      = [dev newBufferWithLength:(size_t)num_layers * max_rows * kv_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_v_conc      = [dev newBufferWithLength:(size_t)num_layers * max_rows * kv_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_attn        = [dev newBufferWithLength:(size_t)max_rows * q_heads * head_dim * 4u options:MTLResourceStorageModeShared];
        b_gate        = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_up          = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_act         = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_sel_h       = [dev newBufferWithLength:(size_t)max_rows * std::max(1u, selector_rank) * 4u options:MTLResourceStorageModeShared];
        b_logits      = [dev newBufferWithLength:(size_t)max_rows * vocab_size * 4u options:MTLResourceStorageModeShared];
        b_top16       = [dev newBufferWithLength:(size_t)max_rows * 16u * 8u options:MTLResourceStorageModeShared];
        b_top16_part  = [dev newBufferWithLength:(size_t)max_rows * 32u * 16u * 8u options:MTLResourceStorageModePrivate];
        b_out_ids     = [dev newBufferWithLength:max_rows * 4u options:MTLResourceStorageModeShared];
        b_lattice_edges = [dev newBufferWithLength:(size_t)max_rows * 16u * 16u * 4u options:MTLResourceStorageModePrivate];
        b_tree_out    = [dev newBufferWithLength:sizeof(Df2TreeOutHost) options:MTLResourceStorageModeShared];
        b_active_rows = [dev newBufferWithLength:(size_t)vocab_size * 4u options:MTLResourceStorageModeShared];

        reset_active_vocab();
        uint32_t neural_max_k = (block_size > 1u) ? std::min<uint32_t>(15u, block_size - 1u) : 7u;
        ctrl.reset(neural_max_k, block_size);
        loaded = true;
        printf("METAL_DFLASH2_LOADED layers=%u block=%u taps=%u sel_rank=%u active_v=%zu wt=%.2fGB dir=%s\n",
               num_layers, block_size, n_taps, has_selector ? selector_rank : 0u,
               h_active_rows.size(), (double)weight_bytes / (1024.0 * 1024.0 * 1024.0), ddir.c_str());
        return true;
    }

    void add_to_rset(id<MTLResidencySet> rset) API_AVAILABLE(macos(15.0), ios(18.0)) {
        if (!loaded || !rset) return;
        auto ab = [&](id<MTLBuffer> b) { if (b) [rset addAllocation:b]; };
        auto am = [&](const MetalMatrix& m) { ab(m.w); ab(m.s); ab(m.b); ab(m.b_eff); ab(m.bias); };
        am(fc); am(sel_hidden_proj); am(q4_head);
        ab(hidden_norm); ab(final_norm); ab(inv_freq); ab(pred_cb); ab(succ_cb);
        for (const auto& L : layers) {
            ab(L.in_norm); ab(L.post_attn_norm); ab(L.q_norm); ab(L.k_norm);
            ab(L.attn_conv_base); ab(L.mlp_conv_base); ab(L.k_cache); ab(L.v_cache);
            am(L.attn_conv_proj); am(L.mlp_conv_proj);
            am(L.q_proj); am(L.k_proj); am(L.v_proj); am(L.o_proj);
            am(L.gate_proj); am(L.up_proj); am(L.down_proj);
        }
        id<MTLBuffer> sc[] = { b_taps, b_ids, b_h, b_x, b_prep, b_y, b_delta, b_q, b_k, b_v, b_k_conc, b_v_conc, b_attn,
                               b_gate, b_up, b_act, b_sel_h, b_logits, b_top16, b_top16_part, b_out_ids, b_lattice_edges, b_tree_out, b_active_rows };
        for (id<MTLBuffer> b : sc) ab(b);
    }
};

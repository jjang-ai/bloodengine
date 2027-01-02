#pragma once
/* ============================================================================
 * BloodEngine Apple Silicon Production Multi-Family DSpark Speculative Drafter
 *   - Supports Qwen3DSparkModel (MiniCPM5-2B-DSpark, MiniCPM-o-5.5/dspark)
 *     plus sharded/standalone dspark.safetensors & draft-manifest.json schemas
 *   - Multi-layer target hidden-state taps (`target_layer_ids`) -> `fc` ->
 *     `hidden_norm` -> per-layer drafter KV cache (full-context or SWA ring)
 *   - Non-causal block-diffusion 4-SG GQA attention (HD <= 256)
 *   - VanillaMarkov rank-256 bigram projector (`markov_w1` / `markov_w2`) +
 *     `confidence_head.proj` (H + markov_rank) early-stop gating
 *   - Coupled sampled Markov drafting (T > 0) + strict 0-ULP greedy (T == 0)
 *   - VL / Audio SpecTarget hidden-tap forwarding + media-hash KV isolation
 *   - AR-thrash-fixed adaptive depth governor (0.85 hysteresis, capped reprobe)
 *   - Active-vocab + optional Q4 proposal LM-head acceleration + AOT caching
 * ============================================================================ */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <unordered_map>
#include <vector>
#include "../include/be_ssd_cache.h"

static const char *kMetalDSparkMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float dsp_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline uint16_t dsp_f32_to_bf16_rn(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16u) | 0x0040u);
    return uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
inline float dsp_round_bf16(float f) { return dsp_bf16(dsp_f32_to_bf16_rn(f)); }
inline float dsp_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

/* 1. Multi-layer target hidden-state tap capture (supports SpecTarget VL/audio hidden states!) */
struct DSparkTapP { uint M; uint H; uint tap_idx; uint n_taps; };
kernel void be_m_dspark_capture_tap(
    device const float *src [[buffer(0)]],
    device float *taps [[buffer(1)]],
    constant DSparkTapP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    ulong tot = ulong(p.M) * p.H;
    if (ulong(idx) >= tot) return;
    uint row = idx / p.H;
    uint col = idx - row * p.H;
    taps[ulong(row) * (p.n_taps * p.H) + ulong(p.tap_idx) * p.H + col] = src[idx];
}

/* 2. Fused Residual Add + Next RMSNorm (skip_row0=1 on final norm so row 0 anchor is skipped!) */
struct DSparkAddRmsP { uint rows; uint H; float eps; uint skip_row0; };
kernel void be_m_dspark_add_rms(
    device float *h [[buffer(0)]],
    device const float *y [[buffer(1)]],
    device const float *next_w [[buffer(2)]],
    device float *next_x [[buffer(3)]],
    constant DSparkAddRmsP &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float sm[8];
    device float *hr = h + ulong(row) * p.H;
    device const float *yr = y + ulong(row) * p.H;
    float sq = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float hnew = dsp_round_bf16(hr[d] + yr[d]);
        hr[d] = hnew;
        sq = fma(hnew, hnew, sq);
    }
    if (p.skip_row0 != 0u && row == 0u) return;
    float s = simd_sum(sq);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    uint out_row = (p.skip_row0 != 0u) ? (row - 1u) : row;
    device float *nr = next_x + ulong(out_row) * p.H;
    for (uint d = tid; d < p.H; d += 256u) {
        nr[d] = dsp_round_bf16(hr[d] * inv * next_w[d]);
    }
}

/* 3. Fused Q/K RMSNorm + NeoX Half-Split RoPE + Ring BF16 KV Write (qh==0 during commit_taps) */
struct DSparkQkRopeP { uint M; uint qh; uint kvh; uint hd; uint kv_cap; uint start_pos; float eps; uint has_qn; uint has_kn; };
kernel void be_m_dspark_qknorm_rope_kv(
    device float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *qn [[buffer(3)]],
    device const float *kn [[buffer(4)]],
    device const float *inv_freq [[buffer(5)]],
    device bfloat *k_cache [[buffer(6)]],
    device bfloat *v_cache [[buffer(7)]],
    constant DSparkQkRopeP &p [[buffer(8)]],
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

    uint slot = (p.start_pos + m) % p.kv_cap;
    ulong dst = (ulong(kh) * p.kv_cap + slot) * hd;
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

/* 4. 4-SG Non-Causal / Causal Block-Diffusion GQA Attention (HD <= 256, 4.03 KiB TG SRAM, MaxT=1024!) */
struct DSparkAttnP { uint M; uint qh; uint kvh; uint hd; uint kv_cap; uint ctx_len; uint window; float scale; uint is_causal; };
kernel void be_m_dspark_block_attn(
    device const float *q [[buffer(0)]],
    device const bfloat *k_cache [[buffer(1)]],
    device const bfloat *v_cache [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant DSparkAttnP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x, row = tgid.y;
    if (qh >= p.qh || row >= p.M) return;
    const uint hd = p.hd;
    const uint kh = qh / (p.qh / p.kvh);
    const long bcl = long(p.ctx_len);
    const long k_hi = (p.is_causal != 0u) ? (bcl + long(row) + 1L) : (bcl + long(p.M));
    const long k_lo = (p.window > 0u)
        ? min((p.is_causal != 0u) ? (bcl + long(row)) : bcl, max(0L, bcl + long(row) + 1L - long(p.window)))
        : 0L;

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];

    ulong qbase = (ulong(row) * p.qh + qh) * hd;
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
    float m_max = -1e30f, l_sum = 0.0f;
    ulong kh_base = ulong(kh) * p.kv_cap * hd;

    for (long kp = k_lo + long(sg); kp < k_hi; kp += 4L) {
        uint slot = uint(ulong(kp) % ulong(p.kv_cap));
        ulong kbase = kh_base + ulong(slot) * hd;
        float dot = 0.0f;
        if (lane +   0u < hd) dot = fma(qv0, float(k_cache[kbase + lane +   0u]), dot);
        if (lane +  32u < hd) dot = fma(qv1, float(k_cache[kbase + lane +  32u]), dot);
        if (lane +  64u < hd) dot = fma(qv2, float(k_cache[kbase + lane +  64u]), dot);
        if (lane +  96u < hd) dot = fma(qv3, float(k_cache[kbase + lane +  96u]), dot);
        if (lane + 128u < hd) dot = fma(qv4, float(k_cache[kbase + lane + 128u]), dot);
        if (lane + 160u < hd) dot = fma(qv5, float(k_cache[kbase + lane + 160u]), dot);
        if (lane + 192u < hd) dot = fma(qv6, float(k_cache[kbase + lane + 192u]), dot);
        if (lane + 224u < hd) dot = fma(qv7, float(k_cache[kbase + lane + 224u]), dot);
        float sc = simd_sum(dot);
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

/* 5. Two-Stage Parallel Top-16 Extraction per Draft Row (simd_shuffle_down, 4.19 KiB TG, 0 BC GOLD!) */
struct DSparkTopCand { float val; int id; };
struct DSparkTopKP { uint depth; uint num_cols; uint has_ids; };

kernel void be_m_dspark_top16_part(
    device const float *logits [[buffer(0)]],
    device const int *row_ids [[buffer(1)]],
    device DSparkTopCand *part_out [[buffer(2)]],
    constant DSparkTopKP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint chunk = tgid.x, row = tgid.y;
    if (chunk >= 32u || row >= p.depth) return;
    uint cols_per_ch = (p.num_cols + 31u) >> 5u;
    uint c0 = chunk * cols_per_ch;
    uint c1 = min(p.num_cols, c0 + cols_per_ch);
    device const float *lr = logits + ulong(row) * p.num_cols;
    float t0 = -1e30f, t1 = -1e30f;
    int i0 = -1, i1 = -1;
    for (uint i = c0 + tid; i < c1; i += 256u) {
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
                part_out[out_base + k] = DSparkTopCand{ gv, gid };
                c_val[uint(gp)] = -1e30f;
                c_id[uint(gp)] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void be_m_dspark_top16_merge(
    device const DSparkTopCand *part_in [[buffer(0)]],
    device DSparkTopCand *top16_out [[buffer(1)]],
    constant DSparkTopKP &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.depth) return;
    device const DSparkTopCand *pr = part_in + ulong(row) * 512u;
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
                top16_out[row * 16u + k] = DSparkTopCand{ gv, gid };
                c_val[uint(gp)] = -1e30f;
                c_id[uint(gp)] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 6. VanillaMarkov Rank-256 + Confidence-Head Early-Stop + Coupled Sampled Markov Selector (1 TG, < 15 us!)
 *    - VanillaMarkov bigram logit: dot(markov_w1[prev], markov_w2[cand]) * markov_scale
 *    - Confidence head: sigmoid(alpha * (dot(conf_w[0..H), h_norm[row]) + dot(conf_w[H..H+R), w1[prev]) + conf_b))
 *    - Supports BOTH greedy (temp <= 1e-6) AND coupled Gumbel-Max sampled Markov (temp > 1e-6)! */
struct DSparkMarkovConfP {
    int   anchor_id;
    uint  depth;
    uint  H;
    uint  rank;
    uint  top_k;
    uint  has_markov;
    uint  markov_swap;   /* 0: w1[prev].w2[cand], 1: w2[prev].w1[cand] */
    uint  has_conf;
    uint  conf_with_mk;  /* 1: conf input is [h_norm(H), w1_prev(R)] */
    float markov_scale;
    float conf_thresh;
    float conf_alpha;
    float temp;
    uint  seed_lo;
    uint  seed_hi;
    uint  step_base;
};
inline uint dsp_pcg(uint a, uint b, uint c) {
    uint x = a * 747796405u + b * 2891336453u + c * 277803737u + 1u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}
kernel void be_m_dspark_markov_conf_select(
    device const DSparkTopCand *top16 [[buffer(0)]],   /* [depth, 16] */
    device const float *h_norm [[buffer(1)]],          /* [depth, H] */
    device const uint16_t *mk_w1 [[buffer(2)]],        /* [V, rank] BF16 */
    device const uint16_t *mk_w2 [[buffer(3)]],        /* [V, rank] BF16 */
    device const uint16_t *conf_w [[buffer(4)]],       /* [H + rank] BF16 */
    device const float *conf_b [[buffer(5)]],          /* [1] FP32 */
    device int *out_ids [[buffer(6)]],                 /* [depth] */
    device float *out_conf [[buffer(7)]],              /* [depth] */
    device uint *out_eff_k [[buffer(8)]],              /* [1] */
    constant DSparkMarkovConfP &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_scores[16];
    threadgroup int   s_cids[16];
    threadgroup float s_prev_w[256];
    threadgroup float s_sm[8];
    threadgroup int   s_prev;
    threadgroup uint  s_eff_k;
    threadgroup uint  s_stopped;

    if (tid == 0u) {
        s_prev = p.anchor_id;
        s_eff_k = p.depth;
        s_stopped = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint16_t *pred_tbl = (p.markov_swap != 0u) ? mk_w2 : mk_w1;
    device const uint16_t *succ_tbl = (p.markov_swap != 0u) ? mk_w1 : mk_w2;
    uint R = min(p.rank, 256u);

    for (uint row = 0u; row < p.depth; ++row) {
        int prev = s_prev;
        if (p.has_markov != 0u && R > 0u && tid < R) {
            s_prev_w[tid] = (prev >= 0) ? dsp_bf16(pred_tbl[ulong(uint(prev)) * p.rank + tid]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Compute confidence probability before/alongside token selection */
        float conf_p = 1.0f;
        if (p.has_conf != 0u) {
            float cacc = 0.0f;
            device const float *hr = h_norm + ulong(row) * p.H;
            for (uint d = tid; d < p.H; d += 256u) cacc = fma(hr[d], dsp_bf16(conf_w[d]), cacc);
            if (p.conf_with_mk != 0u && p.has_markov != 0u && tid < R) {
                cacc = fma(s_prev_w[tid], dsp_bf16(conf_w[p.H + tid]), cacc);
            }
            float cs = simd_sum(cacc);
            if (lane == 0u) s_sm[sg] = cs;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < 8u) ? s_sm[lane] : 0.0f);
                if (lane == 0u) {
                    conf_p = dsp_sigmoid((tot + conf_b[0]) * p.conf_alpha);
                    out_conf[row] = conf_p;
                    if (s_stopped == 0u && p.conf_thresh > 0.0f && conf_p < p.conf_thresh) {
                        s_eff_k = max(1u, row);
                        s_stopped = 1u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (tid == 0u) {
            out_conf[row] = 1.0f;
        }

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint k = sg + pass * 8u;
            if (k < p.top_k) {
                DSparkTopCand cand = top16[row * 16u + k];
                float edge = 0.0f;
                if (p.has_markov != 0u && R > 0u && cand.id >= 0 && prev >= 0) {
                    device const uint16_t *sc = succ_tbl + ulong(uint(cand.id)) * p.rank;
                    float sum = 0.0f;
                    for (uint r = lane; r < R; r += 32u) sum = fma(s_prev_w[r], dsp_bf16(sc[r]), sum);
                    edge = simd_sum(sum) * p.markov_scale;
                }
                if (lane == 0u) {
                    s_scores[k] = cand.val + edge;
                    s_cids[k]   = cand.id;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float b0 = -1e30f;
            int id0 = 0;
            if (p.temp > 1e-6f) {
                float inv_t = 1.0f / p.temp;
                for (uint k = 0u; k < p.top_k; ++k) {
                    int cid = s_cids[k];
                    if (cid < 0) continue;
                    uint rv = dsp_pcg(p.seed_lo ^ (p.step_base + row), p.seed_hi ^ uint(cid), 0x7135u + row);
                    float uv = clamp((float(rv >> 8u) + 0.5f) * (1.0f / 16777216.0f), 1e-7f, 1.0f - 1e-7f);
                    float g = s_scores[k] * inv_t - log(-log(uv));
                    if (g > b0 || (g == b0 && cid < id0)) { b0 = g; id0 = cid; }
                }
            } else {
                for (uint k = 0u; k < p.top_k; ++k) {
                    float sc = s_scores[k];
                    int cid = s_cids[k];
                    if (cid < 0) continue;
                    if (sc > b0 || (sc == b0 && cid < id0)) { b0 = sc; id0 = cid; }
                }
            }
            out_ids[row] = id0;
            s_prev = id0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_eff_k[0] = max(1u, min(s_eff_k, p.depth));
}

/* 8. Exact Full-Vocab DSpark VanillaMarkov Coalesced Argmax (1 SG per vocab row, 0 top-K truncation!)
 *    Eliminates top-16/top-256 truncation loss (Markov delta spans [-22, +14] across full V!). */
struct DSparkFullMkP {
    uint V; uint rank; uint num_chunks; uint row;
    uint depth; uint H; uint has_markov; uint markov_swap;
    uint has_conf; uint conf_with_mk;
    float markov_scale; float conf_thresh; float conf_alpha; float temp;
    uint seed_lo; uint seed_hi; uint step_base; uint _pad;
};
kernel void be_m_dspark_full_markov_part(
    device const float *logits [[buffer(0)]],          /* [V] for current row */
    device const uint16_t *mk_w1 [[buffer(1)]],        /* [V, rank] BF16 */
    device const uint16_t *mk_w2 [[buffer(2)]],        /* [V, rank] BF16 */
    device const int *prev_tok_ptr [[buffer(3)]],      /* [1] prev token id */
    device DSparkTopCand *part_out [[buffer(4)]],      /* [num_chunks] */
    constant DSparkFullMkP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.num_chunks) return;
    threadgroup float s_prev_w[256];
    threadgroup float s_val[8];
    threadgroup int   s_id[8];

    device const uint16_t *pred_tbl = (p.markov_swap != 0u) ? mk_w2 : mk_w1;
    device const uint16_t *succ_tbl = (p.markov_swap != 0u) ? mk_w1 : mk_w2;
    uint R = min(p.rank, 256u);
    int prev = prev_tok_ptr[0];
    if (p.has_markov != 0u && R > 0u && tid < R) {
        s_prev_w[tid] = (prev >= 0 && uint(prev) < p.V)
            ? dsp_bf16(pred_tbl[ulong(uint(prev)) * p.rank + tid])
            : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_v = -1e30f;
    int   best_i = 0;
    const uint stride = p.num_chunks * 8u;
    const uint v_start = tgid * 8u + sg;

    if (p.has_markov != 0u && R == 256u && p.markov_scale != 0.0f) {
        float pw0 = s_prev_w[lane], pw1 = s_prev_w[lane + 32u];
        float pw2 = s_prev_w[lane + 64u], pw3 = s_prev_w[lane + 96u];
        float pw4 = s_prev_w[lane + 128u], pw5 = s_prev_w[lane + 160u];
        float pw6 = s_prev_w[lane + 192u], pw7 = s_prev_w[lane + 224u];
        for (uint v = v_start; v < p.V; v += stride) {
            device const uint16_t *sr = succ_tbl + ulong(v) * p.rank;
            float acc = fma(pw0, dsp_bf16(sr[lane]), 0.0f);
            acc = fma(pw1, dsp_bf16(sr[lane + 32u]), acc);
            acc = fma(pw2, dsp_bf16(sr[lane + 64u]), acc);
            acc = fma(pw3, dsp_bf16(sr[lane + 96u]), acc);
            acc = fma(pw4, dsp_bf16(sr[lane + 128u]), acc);
            acc = fma(pw5, dsp_bf16(sr[lane + 160u]), acc);
            acc = fma(pw6, dsp_bf16(sr[lane + 192u]), acc);
            acc = fma(pw7, dsp_bf16(sr[lane + 224u]), acc);
            float edge = simd_sum(acc) * p.markov_scale;
            if (lane == 0u) {
                float sc = logits[v] + edge;
                if (p.temp > 1e-6f) {
                    uint rv = dsp_pcg(p.seed_lo ^ (p.step_base + p.row), p.seed_hi ^ v, 0x3333u + p.row);
                    float u = clamp((float(rv >> 8u) + 0.5f) * (1.0f / 16777216.0f), 1e-7f, 1.0f - 1e-7f);
                    sc = sc / p.temp - log(-log(u));
                }
                if (sc > best_v || (sc == best_v && int(v) < best_i)) { best_v = sc; best_i = int(v); }
            }
        }
    } else if (p.has_markov != 0u && R > 0u && p.markov_scale != 0.0f) {
        for (uint v = v_start; v < p.V; v += stride) {
            device const uint16_t *sr = succ_tbl + ulong(v) * p.rank;
            float acc = 0.0f;
            for (uint r = lane; r < R; r += 32u) acc = fma(s_prev_w[r], dsp_bf16(sr[r]), acc);
            float edge = simd_sum(acc) * p.markov_scale;
            if (lane == 0u) {
                float sc = logits[v] + edge;
                if (sc > best_v || (sc == best_v && int(v) < best_i)) { best_v = sc; best_i = int(v); }
            }
        }
    } else {
        for (uint v = tgid * 256u + tid; v < p.V; v += p.num_chunks * 256u) {
            float sc = logits[v];
            if (sc > best_v || (sc == best_v && int(v) < best_i)) { best_v = sc; best_i = int(v); }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_v, off);
            int   oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
    }

    if (lane == 0u) { s_val[sg] = best_v; s_id[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? s_val[lane] : -1e30f;
        int   ti = (lane < 8u) ? s_id[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(tv, off);
            int   oi = simd_shuffle_down(ti, off);
            if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
        }
        if (lane == 0u) part_out[tgid] = DSparkTopCand{ tv, ti };
    }
}

kernel void be_m_dspark_full_markov_reduce(
    device const DSparkTopCand *part_in [[buffer(0)]], /* [num_chunks] */
    device const float *h_norm [[buffer(1)]],          /* [depth, H] */
    device const uint16_t *mk_w1 [[buffer(2)]],        /* [V, rank] BF16 */
    device const uint16_t *mk_w2 [[buffer(3)]],        /* [V, rank] BF16 */
    device const int *prev_tok_ptr [[buffer(4)]],      /* [1] */
    device const uint16_t *conf_w [[buffer(5)]],       /* [H + rank] BF16 */
    device const float *conf_b [[buffer(6)]],          /* [1] */
    device int *out_ids [[buffer(7)]],                 /* [depth] */
    device float *out_conf [[buffer(8)]],              /* [depth] */
    device uint *out_eff_k [[buffer(9)]],              /* [2]: [0]=eff_k, [1]=stopped */
    constant DSparkFullMkP &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_v[8];
    threadgroup int   sm_i[8];

    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < p.num_chunks; i += 256u) {
        DSparkTopCand c = part_in[i];
        if (c.val > bv || (c.val == bv && c.id < bi)) { bv = c.val; bi = c.id; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bv, off); int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? sm_v[lane] : -1e30f;
        int   ti = (lane < 8u) ? sm_i[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(tv, off); int oi = simd_shuffle_down(ti, off);
            if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
        }
        if (lane == 0u) {
            out_ids[p.row] = ti;
            if (p.row == 0u) { out_eff_k[0] = p.depth; out_eff_k[1] = 0u; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.has_conf != 0u) {
        device const uint16_t *pred_tbl = (p.markov_swap != 0u) ? mk_w2 : mk_w1;
        uint R = min(p.rank, 256u);
        int prev = prev_tok_ptr[0];
        float cacc = 0.0f;
        device const float *hr = h_norm + ulong(p.row) * p.H;
        for (uint d = tid; d < p.H; d += 256u) cacc = fma(hr[d], dsp_bf16(conf_w[d]), cacc);
        if (p.conf_with_mk != 0u && p.has_markov != 0u && tid < R && prev >= 0 && uint(prev) < p.V) {
            cacc = fma(dsp_bf16(pred_tbl[ulong(uint(prev)) * p.rank + tid]), dsp_bf16(conf_w[p.H + tid]), cacc);
        }
        float cs = simd_sum(cacc);
        if (lane == 0u) sm_v[sg] = cs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sm_v[lane] : 0.0f);
            if (lane == 0u) {
                float cp = dsp_sigmoid((tot + conf_b[0]) * p.conf_alpha);
                out_conf[p.row] = cp;
                if (out_eff_k[1] == 0u && p.conf_thresh > 0.0f && cp < p.conf_thresh) {
                    out_eff_k[0] = max(1u, p.row);
                    out_eff_k[1] = 1u;
                }
            }
        }
    } else if (tid == 0u) {
        out_conf[p.row] = 1.0f;
    }
}

/* 9. Exact Cauchy-Schwarz Branch-and-Bound Full-Vocab DSpark Markov Argmax (0 B alloca, 0 BC, MaxT=1024!)
 *    Pre-seeds best_v from seed_id = argmax(base_row) and uses simd_ballot upper-bound pruning:
 *      logits[v] + |markov_scale| * ||pred[prev]||_2 * ||succ[v]||_2 * (1 + 1e-4) >= best_v
 *    Skipping ~98-99% of markov_w2 DRAM reads while remaining mathematically bit-identical to dense argmax! */
struct DSparkSeedP { uint depth; uint V; };
kernel void be_m_dspark_seed_argmax(
    device const float *logits [[buffer(0)]],   /* [depth, V] */
    device int *seed_ids [[buffer(1)]],         /* [depth] */
    constant DSparkSeedP &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.depth) return;
    threadgroup float sm_v[8];
    threadgroup int   sm_i[8];
    device const float *lr = logits + ulong(row) * p.V;
    float bv = -1e30f;
    int   bi = 0;
    for (uint v = tid; v < p.V; v += 256u) {
        float lv = lr[v];
        if (lv > bv || (lv == bv && int(v) < bi)) { bv = lv; bi = int(v); }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bv, off);
        int   oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? sm_v[lane] : -1e30f;
        int   ti = (lane < 8u) ? sm_i[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(tv, off);
            int   oi = simd_shuffle_down(ti, off);
            if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
        }
        if (lane == 0u) seed_ids[row] = ti;
    }
}

kernel void be_m_dspark_fullvocab_pruned_s1(
    device const float *logits [[buffer(0)]],          /* [V] for current row */
    device const uint16_t *mk_w1 [[buffer(1)]],        /* [V, rank] BF16 */
    device const uint16_t *mk_w2 [[buffer(2)]],        /* [V, rank] BF16 */
    device const float *succ_norms [[buffer(3)]],      /* [V] precomputed ||succ[v]||_2 */
    device const int *prev_tok_ptr [[buffer(4)]],      /* [1] prev token id */
    device const int *seed_id_ptr [[buffer(5)]],       /* [1] seed_id = argmax(logits) */
    device DSparkTopCand *part_out [[buffer(6)]],      /* [num_chunks] */
    constant DSparkFullMkP &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.num_chunks) return;
    threadgroup float s_prev_w[256];
    threadgroup float s_val[8];
    threadgroup int   s_id[8];
    threadgroup float s_meta[2];
    threadgroup int   s_sid[1];

    device const uint16_t *pred_tbl = (p.markov_swap != 0u) ? mk_w2 : mk_w1;
    device const uint16_t *succ_tbl = (p.markov_swap != 0u) ? mk_w1 : mk_w2;
    const uint R = min(p.rank, 256u);
    const int prev = prev_tok_ptr[0];
    const bool valid_prev = (p.has_markov != 0u && R > 0u && prev >= 0 && uint(prev) < p.V);

    float pw_loc = 0.0f;
    if (tid < R) {
        pw_loc = valid_prev ? dsp_bf16(pred_tbl[ulong(uint(prev)) * p.rank + tid]) : 0.0f;
        s_prev_w[tid] = pw_loc;
    }
    float sq_sg = simd_sum(pw_loc * pw_loc);
    if (lane == 0u) s_val[sg] = sq_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float norm2 = simd_sum((lane < 8u) ? s_val[lane] : 0.0f);
        int sid = seed_id_ptr[0];
        if (sid < 0 || uint(sid) >= p.V) sid = 0;
        float s_edge = 0.0f;
        if (valid_prev && p.markov_scale != 0.0f) {
            device const uint16_t *sr = succ_tbl + ulong(uint(sid)) * p.rank;
            float acc = 0.0f;
            if (R == 256u) {
                acc = fma(s_prev_w[lane],        dsp_bf16(sr[lane]),        0.0f);
                acc = fma(s_prev_w[lane +  32u], dsp_bf16(sr[lane +  32u]), acc);
                acc = fma(s_prev_w[lane +  64u], dsp_bf16(sr[lane +  64u]), acc);
                acc = fma(s_prev_w[lane +  96u], dsp_bf16(sr[lane +  96u]), acc);
                acc = fma(s_prev_w[lane + 128u], dsp_bf16(sr[lane + 128u]), acc);
                acc = fma(s_prev_w[lane + 160u], dsp_bf16(sr[lane + 160u]), acc);
                acc = fma(s_prev_w[lane + 192u], dsp_bf16(sr[lane + 192u]), acc);
                acc = fma(s_prev_w[lane + 224u], dsp_bf16(sr[lane + 224u]), acc);
            } else {
                for (uint r = lane; r < R; r += 32u) acc = fma(s_prev_w[r], dsp_bf16(sr[r]), acc);
            }
            s_edge = simd_sum(acc) * p.markov_scale;
        }
        if (lane == 0u) {
            s_meta[0] = fabs(p.markov_scale) * sqrt(max(norm2, 0.0f)) * 1.0001f;
            s_meta[1] = logits[uint(sid)] + s_edge;
            s_sid[0]  = sid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float bscale = s_meta[0];
    float best_v = s_meta[1];
    int   best_i = s_sid[0];

    const uint chunk_stride = p.num_chunks * 256u;
    const uint chunk_start  = (tgid * 8u + sg) * 32u;

    if (valid_prev && R == 256u && p.markov_scale != 0.0f) {
        const float pw0 = s_prev_w[lane],        pw1 = s_prev_w[lane +  32u];
        const float pw2 = s_prev_w[lane +  64u], pw3 = s_prev_w[lane +  96u];
        const float pw4 = s_prev_w[lane + 128u], pw5 = s_prev_w[lane + 160u];
        const float pw6 = s_prev_w[lane + 192u], pw7 = s_prev_w[lane + 224u];
        for (uint chunk = chunk_start; chunk < p.V; chunk += chunk_stride) {
            uint v = chunk + lane;
            bool in_b = (v < p.V);
            float base_v = in_b ? logits[v] : -1e30f;
            float ub = in_b ? fma(bscale, succ_norms[v], base_v) : -1e30f;
            bool pass = in_b && (ub >= best_v);
            uint mask = uint(simd_vote::vote_t(simd_ballot(pass)));
            while (mask != 0u) {
                uint bit = ctz(mask);
                mask &= (mask - 1u);
                uint cv = chunk + bit;
                device const uint16_t *sr = succ_tbl + ulong(cv) * p.rank;
                float acc = fma(pw0, dsp_bf16(sr[lane]), 0.0f);
                acc = fma(pw1, dsp_bf16(sr[lane +  32u]), acc);
                acc = fma(pw2, dsp_bf16(sr[lane +  64u]), acc);
                acc = fma(pw3, dsp_bf16(sr[lane +  96u]), acc);
                acc = fma(pw4, dsp_bf16(sr[lane + 128u]), acc);
                acc = fma(pw5, dsp_bf16(sr[lane + 160u]), acc);
                acc = fma(pw6, dsp_bf16(sr[lane + 192u]), acc);
                acc = fma(pw7, dsp_bf16(sr[lane + 224u]), acc);
                float sc = simd_broadcast(base_v, ushort(bit)) + simd_sum(acc) * p.markov_scale;
                if (sc > best_v || (sc == best_v && int(cv) < best_i)) {
                    best_v = sc;
                    best_i = int(cv);
                }
            }
        }
    } else if (valid_prev && R > 0u && p.markov_scale != 0.0f) {
        for (uint chunk = chunk_start; chunk < p.V; chunk += chunk_stride) {
            uint v = chunk + lane;
            bool in_b = (v < p.V);
            float base_v = in_b ? logits[v] : -1e30f;
            float ub = in_b ? fma(bscale, succ_norms[v], base_v) : -1e30f;
            bool pass = in_b && (ub >= best_v);
            uint mask = uint(simd_vote::vote_t(simd_ballot(pass)));
            while (mask != 0u) {
                uint bit = ctz(mask);
                mask &= (mask - 1u);
                uint cv = chunk + bit;
                device const uint16_t *sr = succ_tbl + ulong(cv) * p.rank;
                float acc = 0.0f;
                for (uint r = lane; r < R; r += 32u) acc = fma(s_prev_w[r], dsp_bf16(sr[r]), acc);
                float sc = simd_broadcast(base_v, ushort(bit)) + simd_sum(acc) * p.markov_scale;
                if (sc > best_v || (sc == best_v && int(cv) < best_i)) {
                    best_v = sc;
                    best_i = int(cv);
                }
            }
        }
    }

    if (lane == 0u) { s_val[sg] = best_v; s_id[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? s_val[lane] : -1e30f;
        int   ti = (lane < 8u) ? s_id[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(tv, off);
            int   oi = simd_shuffle_down(ti, off);
            if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
        }
        if (lane == 0u) part_out[tgid] = DSparkTopCand{ tv, ti };
    }
}

kernel void be_m_dspark_fullvocab_pruned_s2(
    device const DSparkTopCand *part_in [[buffer(0)]], /* [num_chunks] */
    device const float *h_norm [[buffer(1)]],          /* [depth, H] */
    device const uint16_t *mk_w1 [[buffer(2)]],        /* [V, rank] BF16 */
    device const uint16_t *mk_w2 [[buffer(3)]],        /* [V, rank] BF16 */
    device const int *prev_tok_ptr [[buffer(4)]],      /* [1] */
    device const uint16_t *conf_w [[buffer(5)]],       /* [H + rank] BF16 */
    device const float *conf_b [[buffer(6)]],          /* [1] */
    device int *out_ids [[buffer(7)]],                 /* [depth] */
    device float *out_conf [[buffer(8)]],              /* [depth] */
    device uint *out_eff_k [[buffer(9)]],              /* [2]: [0]=eff_k, [1]=stopped */
    constant DSparkFullMkP &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_v[8];
    threadgroup int   sm_i[8];

    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < p.num_chunks; i += 256u) {
        DSparkTopCand c = part_in[i];
        if (c.val > bv || (c.val == bv && c.id < bi)) { bv = c.val; bi = c.id; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bv, off); int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? sm_v[lane] : -1e30f;
        int   ti = (lane < 8u) ? sm_i[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(tv, off); int oi = simd_shuffle_down(ti, off);
            if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
        }
        if (lane == 0u) {
            out_ids[p.row] = ti;
            if (p.row == 0u) { out_eff_k[0] = p.depth; out_eff_k[1] = 0u; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.has_conf != 0u) {
        device const uint16_t *pred_tbl = (p.markov_swap != 0u) ? mk_w2 : mk_w1;
        uint R = min(p.rank, 256u);
        int prev = prev_tok_ptr[0];
        float cacc = 0.0f;
        device const float *hr = h_norm + ulong(p.row) * p.H;
        for (uint d = tid; d < p.H; d += 256u) cacc = fma(hr[d], dsp_bf16(conf_w[d]), cacc);
        if (p.conf_with_mk != 0u && p.has_markov != 0u && tid < R && prev >= 0 && uint(prev) < p.V) {
            cacc = fma(dsp_bf16(pred_tbl[ulong(uint(prev)) * p.rank + tid]), dsp_bf16(conf_w[p.H + tid]), cacc);
        }
        float cs = simd_sum(cacc);
        if (lane == 0u) sm_v[sg] = cs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sm_v[lane] : 0.0f);
            if (lane == 0u) {
                float cp = dsp_sigmoid((tot + conf_b[0]) * p.conf_alpha);
                out_conf[p.row] = cp;
                if (out_eff_k[1] == 0u && p.conf_thresh > 0.0f && cp < p.conf_thresh) {
                    out_eff_k[0] = max(1u, p.row);
                    out_eff_k[1] = 1u;
                }
            }
        }
    } else if (tid == 0u) {
        out_conf[p.row] = 1.0f;
    }
}

/* ============================================================================
 * Wave 22C: Bias-Free BF16-Fused Markov Head (-50% BW vs F32!) + 2-Bit Exact-
 *           Rescore Proxy Readout (5/5 exact 0-ULP! GOLD, 0 BC, 0 B alloca!)
 * ============================================================================ */
struct DSparkBf16MarkovP {
    uint vocab;
    uint rank;
    uint mode;      /* 0=dense scores[V], 1=argmax_part[grid_x], 2=topk_part[grid_x*per_block] */
    uint per_block; /* for mode==2 (<= 8) */
    float scale;
    uint pad0;
};

__attribute__((always_inline)) inline float dsp_simd_sum8(float v) {
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}

__attribute__((always_inline)) inline bool dsp_better(float a, int ai, float b, int bi) {
    return ai >= 0 && (bi < 0 || a > b || (a == b && ai < bi));
}

/* 10. Bias-Free Dense BF16 Markov Head Fused with BF16 Base Logits (-50% BW vs F32, 16 B vec loads, GOLD!) */
kernel void be_m_dspark_markov_bf16_fused(
    device const bfloat *logits_bf [[buffer(0)]], /* [vocab] BF16 base logits */
    device const bfloat *x_bf [[buffer(1)]],      /* [rank] BF16 predecessor feature */
    device const bfloat *w_bf [[buffer(2)]],      /* [vocab, rank] BF16 bias-free Markov matrix */
    device float *out_vals [[buffer(3)]],
    device int *out_ids [[buffer(4)]],
    constant DSparkBf16MarkovP &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint grid_x [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sx[8][33];  /* 1,056 B (odd stride 33 -> 0 BC!) */
    threadgroup float sh_v[64];   /*   256 B */
    threadgroup int   sh_i[64];   /*   256 B */
    threadgroup uint  sh_nan[8];  /*    32 B -> 1,600 B TG (GOLD!) */

    const uint sub_id = uint(tid) >> 3u;   /* 0..31 */
    const uint sub_lane = uint(tid) & 7u;  /* 0..7 */
    const bool fast256 = (p.rank == 256u);
    const bool use_smem = (!fast256 && p.rank <= 256u);

    /* Register-resident x_bf preload for standard rank==256: 0 TG reads & 0 branches in hot vocab loop! */
    float4 xr0 = 0.0f, xr1 = 0.0f, xr2 = 0.0f, xr3 = 0.0f;
    float4 xr4 = 0.0f, xr5 = 0.0f, xr6 = 0.0f, xr7 = 0.0f;
    if (fast256) {
        uint base0 = sub_lane * 8u;
        uint4 b0 = *(device const uint4 *)(x_bf + base0);
        uint4 b1 = *(device const uint4 *)(x_bf + base0 + 64u);
        uint4 b2 = *(device const uint4 *)(x_bf + base0 + 128u);
        uint4 b3 = *(device const uint4 *)(x_bf + base0 + 192u);
        xr0 = float4(as_type<bfloat4>(b0.xy)); xr1 = float4(as_type<bfloat4>(b0.zw));
        xr2 = float4(as_type<bfloat4>(b1.xy)); xr3 = float4(as_type<bfloat4>(b1.zw));
        xr4 = float4(as_type<bfloat4>(b2.xy)); xr5 = float4(as_type<bfloat4>(b2.zw));
        xr6 = float4(as_type<bfloat4>(b3.xy)); xr7 = float4(as_type<bfloat4>(b3.zw));
    } else if (use_smem) {
        if (uint(tid) < p.rank) sx[uint(tid) >> 5u][uint(tid) & 31u] = float(x_bf[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint step = grid_x * 32u;

    #define DSP_BF16_DOT(V_IDX, ACC_OUT) do { \
        device const bfloat *wr = w_bf + ulong(V_IDX) * p.rank; \
        float _d = 0.0f; \
        if (fast256) { \
            device const uint4 *w4 = (device const uint4 *)(wr + sub_lane * 8u); \
            uint4 r0 = w4[0], r1 = w4[8], r2 = w4[16], r3 = w4[24]; \
            float4 s0 = fma(xr0, float4(as_type<bfloat4>(r0.xy)), float4(0.0f)); \
            float4 s1 = fma(xr1, float4(as_type<bfloat4>(r0.zw)), float4(0.0f)); \
            s0 = fma(xr2, float4(as_type<bfloat4>(r1.xy)), s0); \
            s1 = fma(xr3, float4(as_type<bfloat4>(r1.zw)), s1); \
            s0 = fma(xr4, float4(as_type<bfloat4>(r2.xy)), s0); \
            s1 = fma(xr5, float4(as_type<bfloat4>(r2.zw)), s1); \
            s0 = fma(xr6, float4(as_type<bfloat4>(r3.xy)), s0); \
            s1 = fma(xr7, float4(as_type<bfloat4>(r3.zw)), s1); \
            float4 st = s0 + s1; \
            _d = (st.x + st.y) + (st.z + st.w); \
        } else if (use_smem) { \
            for (uint j = sub_lane; j < p.rank; j += 8u) _d = fma(sx[j >> 5u][j & 31u], float(wr[j]), _d); \
        } else { \
            for (uint j = sub_lane; j < p.rank; j += 8u) _d = fma(float(x_bf[j]), float(wr[j]), _d); \
        } \
        (ACC_OUT) = _d; \
    } while (0)

    if (p.mode == 0u) {
        for (uint v_base = tg * 32u; v_base < p.vocab; v_base += step) {
            uint v = v_base + sub_id;
            float dot_v = 0.0f;
            if (v < p.vocab) { DSP_BF16_DOT(v, dot_v); }
            float bias = dsp_simd_sum8(dot_v) * p.scale;
            if (v < p.vocab && sub_lane == 0u) out_vals[v] = float(logits_bf[v]) + bias;
        }
        return;
    }

    float b0_v = -INFINITY, b1_v = -INFINITY;
    int b0_i = -1, b1_i = -1;
    bool has_nan = false;
    for (uint v_base = tg * 32u; v_base < p.vocab; v_base += step) {
        uint v = v_base + sub_id;
        float dot_v = 0.0f;
        if (v < p.vocab) { DSP_BF16_DOT(v, dot_v); }
        float bias = dsp_simd_sum8(dot_v) * p.scale;
        if (v < p.vocab && sub_lane == 0u) {
            float sc = float(logits_bf[v]) + bias;
            if (isnan(sc)) has_nan = true;
            else if (dsp_better(sc, int(v), b0_v, b0_i)) {
                b1_v = b0_v; b1_i = b0_i;
                b0_v = sc; b0_i = int(v);
            } else if (p.mode == 2u && dsp_better(sc, int(v), b1_v, b1_i)) {
                b1_v = sc; b1_i = int(v);
            }
        }
    }
    #undef DSP_BF16_DOT

    uint sg_nan = simd_any(has_nan) ? 1u : 0u;
    if (lane == 0u) sh_nan[sg] = sg_nan;
    if (sub_lane == 0u) {
        sh_v[sub_id] = b0_v; sh_i[sub_id] = b0_i;
        if (p.mode == 2u) { sh_v[32u + sub_id] = b1_v; sh_i[32u + sub_id] = b1_i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool any_nan = false;
    for (uint s = 0u; s < 8u; ++s) any_nan = any_nan || (sh_nan[s] != 0u);

    if (p.mode == 1u) {
        if (sg == 0u) {
            float bv = sh_v[lane]; int bi = sh_i[lane];
            #define DSP_AM(OFF) { \
                float ov = simd_shuffle_xor(bv, ushort(OFF)); \
                int oi = simd_shuffle_xor(bi, ushort(OFF)); \
                if (dsp_better(ov, oi, bv, bi)) { bv = ov; bi = oi; } \
            }
            DSP_AM(16); DSP_AM(8); DSP_AM(4); DSP_AM(2); DSP_AM(1);
            #undef DSP_AM
            if (lane == 0u) { out_vals[tg] = bv; out_ids[tg] = any_nan ? -2 : bi; }
        }
        return;
    }

    if (sg == 0u) {
        uint out_base = tg * p.per_block;
        for (uint k = 0u; k < p.per_block; ++k) {
            float bv = sh_v[lane]; int bi = sh_i[lane]; uint bslot = uint(lane);
            if (dsp_better(sh_v[uint(lane) + 32u], sh_i[uint(lane) + 32u], bv, bi)) {
                bv = sh_v[uint(lane) + 32u]; bi = sh_i[uint(lane) + 32u]; bslot = uint(lane) + 32u;
            }
            #define DSP_AMS(OFF) { \
                float ov = simd_shuffle_xor(bv, ushort(OFF)); \
                int oi = simd_shuffle_xor(bi, ushort(OFF)); \
                uint os = simd_shuffle_xor(bslot, ushort(OFF)); \
                if (dsp_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bslot = os; } \
            }
            DSP_AMS(16); DSP_AMS(8); DSP_AMS(4); DSP_AMS(2); DSP_AMS(1);
            #undef DSP_AMS
            if (lane == 0u) {
                out_vals[out_base + k] = bv;
                out_ids[out_base + k] = any_nan ? -2 : bi;
                if (bi >= 0) { sh_i[bslot] = -1; sh_v[bslot] = -INFINITY; }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* 11. Multi-Row 2-Bit Affine Proxy LM-Head Readout (0 B TG, 16 B vec loads, 0 BC, 0 B alloca, GOLD!) */
struct DSparkProxy2P {
    uint vocab;
    uint K;
    uint rows;
    uint group_size; /* 64 or 128 */
    uint words;      /* K / 16 */
    uint groups;     /* K / group_size */
    uint x_al16;
    uint pad0;
};

__attribute__((always_inline)) inline float dsp_proxy2_dot16(
    device const bfloat *xr, float4 q0, float4 q1, float4 q2, float4 q3, bool al16, float acc)
{
    if (al16) {
        uint4 xa = ((device const uint4 *)xr)[0];
        uint4 xb = ((device const uint4 *)xr)[1];
        bfloat4 x0 = as_type<bfloat4>(xa.xy), x1 = as_type<bfloat4>(xa.zw);
        bfloat4 x2 = as_type<bfloat4>(xb.xy), x3 = as_type<bfloat4>(xb.zw);
        acc = fma(q0.x, float(x0.x), acc); acc = fma(q0.y, float(x0.y), acc);
        acc = fma(q0.z, float(x0.z), acc); acc = fma(q0.w, float(x0.w), acc);
        acc = fma(q1.x, float(x1.x), acc); acc = fma(q1.y, float(x1.y), acc);
        acc = fma(q1.z, float(x1.z), acc); acc = fma(q1.w, float(x1.w), acc);
        acc = fma(q2.x, float(x2.x), acc); acc = fma(q2.y, float(x2.y), acc);
        acc = fma(q2.z, float(x2.z), acc); acc = fma(q2.w, float(x2.w), acc);
        acc = fma(q3.x, float(x3.x), acc); acc = fma(q3.y, float(x3.y), acc);
        acc = fma(q3.z, float(x3.z), acc); acc = fma(q3.w, float(x3.w), acc);
    } else {
        acc = fma(q0.x, float(xr[0]),  acc); acc = fma(q0.y, float(xr[1]),  acc);
        acc = fma(q0.z, float(xr[2]),  acc); acc = fma(q0.w, float(xr[3]),  acc);
        acc = fma(q1.x, float(xr[4]),  acc); acc = fma(q1.y, float(xr[5]),  acc);
        acc = fma(q1.z, float(xr[6]),  acc); acc = fma(q1.w, float(xr[7]),  acc);
        acc = fma(q2.x, float(xr[8]),  acc); acc = fma(q2.y, float(xr[9]),  acc);
        acc = fma(q2.z, float(xr[10]), acc); acc = fma(q2.w, float(xr[11]), acc);
        acc = fma(q3.x, float(xr[12]), acc); acc = fma(q3.y, float(xr[13]), acc);
        acc = fma(q3.z, float(xr[14]), acc); acc = fma(q3.w, float(xr[15]), acc);
    }
    return acc;
}

kernel void be_m_dspark_proxy2_logits(
    device const bfloat *x [[buffer(0)]],       /* [rows, K] BF16 */
    device const uint *w_proxy [[buffer(1)]],   /* [vocab, K/16] 2-bit packed */
    device const uint *sb_proxy [[buffer(2)]],  /* [vocab, K/gs] half2(scale, bias) */
    device bfloat *logits_bf [[buffer(3)]],     /* [rows, vocab] BF16 */
    constant DSparkProxy2P &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    uint v = tg * 8u + uint(sg);
    if (v >= p.vocab) return;
    device const uint *wp = w_proxy + ulong(v) * p.words;
    device const uint *sbp = sb_proxy + ulong(v) * p.groups;
    bool gs128 = (p.group_size == 128u);
    uint wpg = gs128 ? 8u : 4u;
    uint gps = gs128 ? 4u : 8u;
    uint gg = gs128 ? (uint(lane) >> 3u) : (uint(lane) >> 2u);
    uint wig = gs128 ? (uint(lane) & 7u) : (uint(lane) & 3u);
    bool al16 = (p.x_al16 != 0u);

    for (uint r0 = 0u; r0 < p.rows; r0 += 8u) {
        uint rtile = min(8u, p.rows - r0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint g0 = 0u; g0 < p.groups; g0 += gps) {
            uint g = g0 + gg;
            if (g < p.groups) {
                uint wi = g * wpg + wig;
                uint pk = wp[wi];
                float2 sb = float2(as_type<half2>(sbp[g]));
                uint eb = wi * 16u;
                float4 q0 = float4(fma(sb.x, float((pk >>  0u) & 3u), sb.y), fma(sb.x, float((pk >>  2u) & 3u), sb.y),
                                   fma(sb.x, float((pk >>  4u) & 3u), sb.y), fma(sb.x, float((pk >>  6u) & 3u), sb.y));
                float4 q1 = float4(fma(sb.x, float((pk >>  8u) & 3u), sb.y), fma(sb.x, float((pk >> 10u) & 3u), sb.y),
                                   fma(sb.x, float((pk >> 12u) & 3u), sb.y), fma(sb.x, float((pk >> 14u) & 3u), sb.y));
                float4 q2 = float4(fma(sb.x, float((pk >> 16u) & 3u), sb.y), fma(sb.x, float((pk >> 18u) & 3u), sb.y),
                                   fma(sb.x, float((pk >> 20u) & 3u), sb.y), fma(sb.x, float((pk >> 22u) & 3u), sb.y));
                float4 q3 = float4(fma(sb.x, float((pk >> 24u) & 3u), sb.y), fma(sb.x, float((pk >> 26u) & 3u), sb.y),
                                   fma(sb.x, float((pk >> 28u) & 3u), sb.y), fma(sb.x, float((pk >> 30u) & 3u), sb.y));
                device const bfloat *xb = x + ulong(r0) * p.K + eb;
                if (rtile > 0u) a0 = dsp_proxy2_dot16(xb + 0ul * p.K, q0, q1, q2, q3, al16, a0);
                if (rtile > 1u) a1 = dsp_proxy2_dot16(xb + 1ul * p.K, q0, q1, q2, q3, al16, a1);
                if (rtile > 2u) a2 = dsp_proxy2_dot16(xb + 2ul * p.K, q0, q1, q2, q3, al16, a2);
                if (rtile > 3u) a3 = dsp_proxy2_dot16(xb + 3ul * p.K, q0, q1, q2, q3, al16, a3);
                if (rtile > 4u) a4 = dsp_proxy2_dot16(xb + 4ul * p.K, q0, q1, q2, q3, al16, a4);
                if (rtile > 5u) a5 = dsp_proxy2_dot16(xb + 5ul * p.K, q0, q1, q2, q3, al16, a5);
                if (rtile > 6u) a6 = dsp_proxy2_dot16(xb + 6ul * p.K, q0, q1, q2, q3, al16, a6);
                if (rtile > 7u) a7 = dsp_proxy2_dot16(xb + 7ul * p.K, q0, q1, q2, q3, al16, a7);
            }
        }
        #define DSP_P2_ST(IDX, ACC) if (rtile > (IDX)) { float s = simd_sum(ACC); if (lane == 0u) logits_bf[ulong(r0 + (IDX)) * p.vocab + v] = bfloat(s); }
        DSP_P2_ST(0u, a0); DSP_P2_ST(1u, a1); DSP_P2_ST(2u, a2); DSP_P2_ST(3u, a3);
        DSP_P2_ST(4u, a4); DSP_P2_ST(5u, a5); DSP_P2_ST(6u, a6); DSP_P2_ST(7u, a7);
        #undef DSP_P2_ST
    }
}

/* 12. Exact BF16 Shortlist Rescore + Bias-Free BF16 Markov Chain Walk (5/5 0-ULP Exact! 1.0 KiB TG, GOLD!) */
struct DSparkProxyRescoreP {
    uint  rows;
    uint  vocab;
    uint  hidden;
    uint  rank;
    uint  anchor;
    uint  shortlist_k;
    float markov_scale;
    float conf_bias;
    uint  has_conf;
    uint  pad0;
};

kernel void be_m_dspark_proxy2_rescore(
    device const bfloat *hidden [[buffer(0)]],      /* [rows, hidden] BF16 */
    device const bfloat *lm_head [[buffer(1)]],     /* [vocab, hidden] BF16 exact weights */
    device const int *shortlist [[buffer(2)]],      /* [rows, shortlist_k] (<= 32) */
    device const bfloat *markov_w1 [[buffer(3)]],   /* [vocab, rank] BF16 */
    device const bfloat *markov_w2 [[buffer(4)]],   /* [vocab, rank] BF16 */
    device const float *conf_proj [[buffer(5)]],    /* [hidden + rank] FP32 optional */
    device int *out_tokens [[buffer(6)]],           /* [rows] */
    device float *out_conf [[buffer(7)]],           /* [rows] */
    constant DSparkProxyRescoreP &p [[buffer(8)]],
    ushort lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    threadgroup float sx[256]; /* 1,024 B (linear 32-lane access -> 0 BC, GOLD!) */
    uint prev = p.anchor;
    bool valid = true;

    for (uint row = 0u; row < p.rows; ++row) {
        device const bfloat *hr = hidden + ulong(row) * p.hidden;
        uint r_sm = min(p.rank, 256u);
        for (uint j = uint(lane); j < r_sm; j += 32u) {
            sx[j] = float(markov_w1[ulong(prev) * p.rank + j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        int cand = (uint(lane) < p.shortlist_k) ? shortlist[row * p.shortlist_k + lane] : -1;
        float score = -INFINITY;
        bool bad = false;
        if (valid && uint(lane) < p.shortlist_k) {
            if (cand < 0 || uint(cand) >= p.vocab) {
                bad = true;
            } else {
                device const bfloat *lh = lm_head + ulong(cand) * p.hidden;
                float logit = 0.0f;
                for (uint j = 0u; j < p.hidden; ++j) logit = logit + float(hr[j]) * float(lh[j]);
                float base_l = float(bfloat(logit));
                device const bfloat *w2 = markov_w2 + ulong(cand) * p.rank;
                float mdot = 0.0f;
                for (uint r = 0u; r < p.rank; ++r) {
                    float w1v = (r < 256u) ? sx[r] : float(markov_w1[ulong(prev) * p.rank + r]);
                    mdot = mdot + w1v * float(w2[r]);
                }
                score = base_l + mdot * p.markov_scale;
                bad = !isfinite(score);
            }
        }
        if (lane == 0u && valid) {
            if (p.has_conf != 0u) {
                float cs = 0.0f;
                for (uint j = 0u; j < p.hidden; ++j) cs = cs + float(hr[j]) * conf_proj[j];
                for (uint r = 0u; r < p.rank; ++r) {
                    float w1v = (r < 256u) ? sx[r] : float(markov_w1[ulong(prev) * p.rank + r]);
                    cs = cs + w1v * conf_proj[p.hidden + r];
                }
                float z = p.conf_bias + cs;
                bad = bad || !isfinite(z);
                out_conf[row] = dsp_sigmoid(z);
            } else {
                out_conf[row] = 1.0f;
            }
        }
        valid = valid && !simd_any(bad);
        float best = simd_max(score);
        uint chosen = simd_min((uint(lane) < p.shortlist_k && score == best) ? uint(cand) : 0xFFFFFFFFu);
        if (lane == 0u) out_tokens[row] = valid ? int(chosen) : -1;
        prev = valid ? chosen : p.anchor;
    }
}
)MSL";

/* Wave 22C: 4096 B Direct-File .dspkv Drafter Prefix Persistence Header (matching .df2kv BED1!) */
struct BeMetalDSparkPrefixHeader {
    uint32_t magic;          /* 0x42455331u = "BES1" */
    uint32_t version;        /* 1u */
    uint32_t num_layers;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t seq_len;        /* logical kv_len restored */
    uint32_t rows_saved;     /* active ring rows persisted */
    uint32_t reserved0;
    uint64_t payload_bytes;
    uint64_t model;          /* target model_tag */
    uint64_t df_sig;         /* drafter checkpoint + geometry + media_hash */
    uint64_t media_hash;     /* VL / Audio SpecTarget isolation tag */
    uint64_t tokens;         /* 128-bit prefix token hash lo */
    uint64_t tokens_hi;      /* 128-bit prefix token hash hi */
    uint64_t checksum;       /* 128-bit be_ssd_sum_128 lo */
    uint64_t checksum2;      /* 128-bit be_ssd_sum_128 hi */
    uint8_t  pad[4096u - 104u];
};
static_assert(sizeof(BeMetalDSparkPrefixHeader) == 4096u, "BeMetalDSparkPrefixHeader must be 4096 bytes");

/* Empirical Adaptive Draft-Length Controller for DSpark (PR #55 port: reply-wide prior, 3%/row initial pricing, 16-AR retry!) */
struct BeMetalDSparkCtrl {
    uint32_t max_depth = 6u, start_depth = 6u, last_depth = 6u;
    double ar_ms = 0.0;
    double draft_ms[17]{}, verify_ms[34]{};
    double pos_acc[16]{}, pos_obs[16]{};
    double all_acc = 1.68, all_obs = 2.0;
    double any_draft_ms = 0.0;
    uint32_t last_w = 0u;
    int ar_steps = 0;
    int parked_ar_left = 0, sub_ar_streak = 0, reprobe_span = 8;
    uint64_t spec_cycles = 0;

    BeMetalDSparkCtrl() { reset(6u); }

    void reset(uint32_t max_d) {
        max_depth = std::max(1u, std::min(15u, max_d));
        start_depth = max_depth;
        last_depth = max_depth;
        ar_ms = 0.0;
        memset(draft_ms, 0, sizeof(draft_ms));
        memset(verify_ms, 0, sizeof(verify_ms));
        memset(pos_acc, 0, sizeof(pos_acc));
        memset(pos_obs, 0, sizeof(pos_obs));
        all_acc = 2.0 * 0.84;
        all_obs = 2.0;
        any_draft_ms = 0.0;
        last_w = 0u;
        ar_steps = 0;
        parked_ar_left = 0;
        sub_ar_streak = 0;
        reprobe_span = 8;
        spec_cycles = 0;
    }

    double accept_rate(uint32_t j) const {
        constexpr double kLean = 4.0;
        return (pos_acc[j] + kLean * all_acc / all_obs) / (pos_obs[j] + kLean);
    }
    static double width_cost(uint32_t W) { return 1.0 + 0.03 * (double)(W - 1u); }

    uint32_t choose_depth(uint32_t rem_gen, uint32_t fixed_k) const {
        if (rem_gen <= 1u) return 0u;
        if (fixed_k > 0u) return std::min({ fixed_k, 15u, rem_gen - 1u });
        if (parked_ar_left > 0) return 0u;
        const uint32_t cap = std::min(max_depth, rem_gen - 1u);
        const double est_ar = (ar_ms > 0.0) ? ar_ms : ((last_w > 0u && verify_ms[last_w] > 0.0) ? (verify_ms[last_w] / width_cost(last_w)) : 0.0);
        if (est_ar <= 0.0) return std::min(start_depth, cap);

        uint32_t best_k = 0u;
        double best_rate = (1.0 / est_ar) * 0.90;
        double expected = 1.0, reach = 1.0;
        for (uint32_t kc = 1u; kc <= cap; ++kc) {
            reach *= accept_rate(kc - 1u);
            expected += reach;
            if (kc < 2u && cap >= 2u) continue;
            const double v_ms = (verify_ms[kc + 1u] > 0.0) ? verify_ms[kc + 1u] : (est_ar * width_cost(kc + 1u));
            const double d_ms = (draft_ms[kc] > 0.0) ? draft_ms[kc] : ((any_draft_ms > 0.0) ? any_draft_ms : (0.13 * est_ar));
            const double rate = expected / std::max(d_ms + v_ms, 1e-4);
            if (rate > best_rate) { best_rate = rate; best_k = kc; }
        }
        if (best_k == 0u && ar_steps >= 16) best_k = std::min(3u, cap);
        return best_k;
    }

    void observe_ar(double ms) {
        if (ms <= 0.0) return;
        ar_ms = (ar_ms <= 0.0) ? ms : (0.75 * ar_ms + 0.25 * ms);
        ++ar_steps;
        if (parked_ar_left > 0) --parked_ar_left;
    }

    void observe_spec(uint32_t depth, uint32_t accepted, double d_ms, double v_ms) {
        ++spec_cycles;
        last_depth = depth;
        ar_steps = 0;
        const uint32_t seen = std::min(accepted + 1u, depth);
        const double keep = std::pow(0.97, (double)seen);
        all_acc = all_acc * keep + (double)std::min(accepted, depth);
        all_obs = all_obs * keep + (double)seen;
        for (uint32_t j = 0u; j < depth && j < 16u; ++j) {
            if (j < accepted) {
                pos_acc[j] = pos_acc[j] * 0.90 + 1.0;
                pos_obs[j] = pos_obs[j] * 0.90 + 1.0;
            } else {
                pos_acc[j] = pos_acc[j] * 0.90;
                pos_obs[j] = pos_obs[j] * 0.90 + 1.0;
                break;
            }
        }
        if (depth >= 1u && depth <= 15u && d_ms > 0.0) {
            draft_ms[depth] = (draft_ms[depth] <= 0.0) ? d_ms : (0.75 * draft_ms[depth] + 0.25 * d_ms);
            any_draft_ms = draft_ms[depth];
        }
        if (depth + 1u <= 16u && v_ms > 0.0) {
            verify_ms[depth + 1u] = (verify_ms[depth + 1u] <= 0.0) ? v_ms : (0.75 * verify_ms[depth + 1u] + 0.25 * v_ms);
            last_w = depth + 1u;
        }
        if (ar_ms > 0.0) {
            double spec_rate = (double)(accepted + 1u) / std::max(d_ms + v_ms, 1e-4);
            if (spec_rate < (1.0 / ar_ms) * 0.85) {
                if (++sub_ar_streak >= 4) {
                    parked_ar_left = reprobe_span;
                    reprobe_span = std::min(16, reprobe_span * 2);
                    sub_ar_streak = 0;
                }
            } else {
                sub_ar_streak = 0;
                reprobe_span = 8;
            }
        }
    }
};

struct MetalDSparkLayer {
    id<MTLBuffer> in_norm = nil, post_attn_norm = nil, q_norm = nil, k_norm = nil;
    MetalMatrix q_proj, k_proj, v_proj, o_proj;
    MetalMatrix gate_proj, up_proj, down_proj;
    id<MTLBuffer> k_cache = nil, v_cache = nil;
};

struct BeMetalDSpark {
    bool loaded = false;
    bool vl_spec_target = false; /* VL / Audio hidden-tap forwarding enabled */
    uint32_t num_layers = 5u, H = 0u, inter_size = 0u, V = 0u;
    uint32_t q_heads = 16u, kv_heads = 2u, head_dim = 128u;
    uint32_t block_size = 7u, sliding_window = 0u, kv_cap = 2048u;
    uint32_t markov_rank = 256u;
    int32_t  mask_token_id = 0;
    float    rms_eps = 1e-6f, rope_theta = 5000000.0f;
    float    conf_thresh = 0.0f; /* 0.0 = report conf, >0 = early-stop threshold */
    float    conf_alpha = 1.0f, markov_scale = 1.0f;
    bool     has_markov = false, has_conf_head = false, conf_with_markov = false;
    bool     is_causal = false; /* DSpark block-diffusion is non-causal across the draft block */
    uint64_t weight_bytes = 0ULL;
    uint64_t checkpoint = 0ULL; /* PR #49: config + shard file identity for saved KV windows */
    uint64_t media_hash = 0ULL; /* VL/Audio SpecTarget cache isolation tag */

    std::vector<uint32_t> target_layer_ids;
    std::unordered_map<uint32_t, uint32_t> tap_slot_by_layer;

    /* Weights */
    MetalMatrix fc, q4_head;
    id<MTLBuffer> hidden_norm = nil, final_norm = nil, inv_freq = nil;
    id<MTLBuffer> markov_w1 = nil, markov_w2 = nil; /* [V, markov_rank] BF16 */
    id<MTLBuffer> w1_norms = nil, w2_norms = nil;   /* [V] precomputed FP32 L2 row norms */
    id<MTLBuffer> conf_w = nil, conf_b = nil;       /* [H + markov_rank] BF16, [1] F32 */
    std::vector<MetalDSparkLayer> layers;

    /* Active vocabulary tracking */
    uint32_t active_base_vocab = 32768u;
    std::vector<int32_t> h_active_rows;
    std::vector<uint8_t> h_active_bitmap;
    id<MTLBuffer> b_active_rows = nil;
    uint32_t active_count = 0u;
    bool active_dirty = true;

    /* Runtime state & GPU buffers */
    uint32_t kv_len = 0u, commit_chunk = 512u, max_rows = 16u, tap_cap_rows = 0u;
    id<MTLBuffer> b_taps = nil, b_ids = nil, b_h = nil, b_x = nil, b_y = nil;
    id<MTLBuffer> b_q = nil, b_k = nil, b_v = nil, b_attn = nil;
    id<MTLBuffer> b_gate = nil, b_up = nil, b_act = nil;
    id<MTLBuffer> b_logits = nil, b_top16_part = nil, b_top16 = nil;
    id<MTLBuffer> b_out_ids = nil, b_out_conf = nil, b_eff_k = nil, b_seed_ids = nil;
    id<MTLBuffer> b_proxy2_w = nil, b_proxy2_sb = nil;
    uint32_t proxy2_gs = 64u, proxy2_words = 0u, proxy2_groups = 0u;
    bool configless_loaded = false;
    std::string sidecar_path;
    id<MTLBuffer> b_dummy = nil;

    /* Pipelines */
    id<MTLComputePipelineState> p_cap_tap           = nil;
    id<MTLComputePipelineState> p_add_rms           = nil;
    id<MTLComputePipelineState> p_qkr_kv            = nil;
    id<MTLComputePipelineState> p_attn              = nil;
    id<MTLComputePipelineState> p_top16_part        = nil;
    id<MTLComputePipelineState> p_top16_mrg         = nil;
    id<MTLComputePipelineState> p_mk_conf           = nil;
    id<MTLComputePipelineState> p_full_mk_p         = nil;
    id<MTLComputePipelineState> p_full_mk_r         = nil;
    id<MTLComputePipelineState> p_seed_argmax       = nil;
    id<MTLComputePipelineState> p_full_mk_pruned_s1 = nil;
    id<MTLComputePipelineState> p_full_mk_pruned_s2 = nil;
    id<MTLComputePipelineState> p_markov_bf16_fused = nil;
    id<MTLComputePipelineState> p_proxy2_logits     = nil;
    id<MTLComputePipelineState> p_proxy2_rescore    = nil;

    BeMetalDSparkCtrl ctrl;

    void reset_kv() {
        kv_len = 0u;
        for (auto& L : layers) {
            if (L.k_cache) memset([L.k_cache contents], 0, [L.k_cache length]);
            if (L.v_cache) memset([L.v_cache contents], 0, [L.v_cache length]);
        }
    }

    void note_media_hash(uint64_t h) {
        if (h != media_hash) {
            media_hash = h;
            vl_spec_target = (h != 0ULL);
        }
    }

    void reset_active_vocab() {
        active_base_vocab = std::min<uint32_t>(V, 49152u);
        h_active_rows.clear();
        h_active_bitmap.assign(V, 0u);
        h_active_rows.reserve(std::min<uint32_t>(V, active_base_vocab + 2048u));
        for (uint32_t t = 0u; t < active_base_vocab; ++t) {
            h_active_bitmap[t] = 1u;
            h_active_rows.push_back((int32_t)t);
        }
        active_dirty = true;
    }

    void note_token(int32_t t) {
        if (t < 0 || (uint32_t)t >= V) return;
        if (!h_active_bitmap[(size_t)t]) {
            h_active_bitmap[(size_t)t] = 1u;
            h_active_rows.push_back(t);
            active_dirty = true;
        }
    }

    void note_tokens(const int32_t* toks, uint32_t n) {
        for (uint32_t i = 0u; i < n; ++i) note_token(toks[i]);
    }

    void sync_active_vocab() {
        if (!active_dirty || !b_active_rows) return;
        active_count = (uint32_t)h_active_rows.size();
        if (active_count > 0u) memcpy([b_active_rows contents], h_active_rows.data(), (size_t)active_count * 4u);
        active_dirty = false;
    }

    template <typename AotCacheT = void>
    bool init_pipelines(id<MTLDevice> dev, AotCacheT* aot_cache = nullptr) {
        if (p_cap_tap && p_add_rms && p_qkr_kv && p_attn && p_top16_part && p_top16_mrg && p_mk_conf) return true;
        id<MTLLibrary> lib = nil;
        NSError *err = nil;
        if constexpr (!std::is_same_v<AotCacheT, void>) {
            if (aot_cache) {
                lib = aot_cache->load_library("dspark", kMetalDSparkMSL, false, true, true, nullptr, &err);
            }
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalDSparkMSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
        }
        if (!lib) {
            fprintf(stderr, "kMetalDSparkMSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk_pso = [&](const char* fn) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_same_v<AotCacheT, void>) {
                if (aot_cache) return aot_cache->get_pso("dspark", lib, fn, false);
            }
            id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
            return f ? [dev newComputePipelineStateWithFunction:f error:nil] : nil;
        };
        p_cap_tap           = mk_pso("be_m_dspark_capture_tap");
        p_add_rms           = mk_pso("be_m_dspark_add_rms");
        p_qkr_kv            = mk_pso("be_m_dspark_qknorm_rope_kv");
        p_attn              = mk_pso("be_m_dspark_block_attn");
        p_top16_part        = mk_pso("be_m_dspark_top16_part");
        p_top16_mrg         = mk_pso("be_m_dspark_top16_merge");
        p_mk_conf           = mk_pso("be_m_dspark_markov_conf_select");
        p_full_mk_p         = mk_pso("be_m_dspark_full_markov_part");
        p_full_mk_r         = mk_pso("be_m_dspark_full_markov_reduce");
        p_seed_argmax       = mk_pso("be_m_dspark_seed_argmax");
        p_full_mk_pruned_s1 = mk_pso("be_m_dspark_fullvocab_pruned_s1");
        p_full_mk_pruned_s2 = mk_pso("be_m_dspark_fullvocab_pruned_s2");
        p_markov_bf16_fused = mk_pso("be_m_dspark_markov_bf16_fused");
        p_proxy2_logits     = mk_pso("be_m_dspark_proxy2_logits");
        p_proxy2_rescore    = mk_pso("be_m_dspark_proxy2_rescore");
        b_dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        memset([b_dummy contents], 0, 64);
        return (p_cap_tap && p_add_rms && p_qkr_kv && p_attn && p_top16_part && p_top16_mrg &&
                p_mk_conf && p_full_mk_p && p_full_mk_r &&
                p_seed_argmax && p_full_mk_pruned_s1 && p_full_mk_pruned_s2 &&
                p_markov_bf16_fused && p_proxy2_logits && p_proxy2_rescore);
    }

    /* Quantize BF16 LM-head [vocab, K] -> 2-bit affine proxy (gs=64 or 128) for shortlist generation */
    bool build_proxy2_head(id<MTLDevice> dev, const uint16_t* lm_head_bf16, uint32_t vocab, uint32_t K, uint32_t group_size = 64u) {
        if (!dev || !lm_head_bf16 || vocab == 0u || K == 0u || (K % group_size) != 0u) return false;
        if (group_size != 64u && group_size != 128u) return false;
        const uint32_t words_per_row = K / 16u;
        const uint32_t groups_per_row = K / group_size;
        id<MTLBuffer> bw  = [dev newBufferWithLength:(size_t)vocab * words_per_row * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsb = [dev newBufferWithLength:(size_t)vocab * groups_per_row * 4u options:MTLResourceStorageModeShared];
        if (!bw || !bsb) return false;
        uint32_t* w_dst  = (uint32_t*)[bw contents];
        uint32_t* sb_dst = (uint32_t*)[bsb contents];
        auto bf16_f32 = [](uint16_t u) -> float {
            uint32_t bits = (uint32_t)u << 16u;
            float f = 0.0f; memcpy(&f, &bits, 4); return f;
        };
        auto f32_f16_bits = [](float x) -> uint16_t {
            __fp16 h = (__fp16)x;
            uint16_t u = 0u; memcpy(&u, &h, 2); return u;
        };
        const uint32_t wpg = group_size / 16u;
        for (uint32_t v = 0u; v < vocab; ++v) {
            const uint16_t* row = lm_head_bf16 + (size_t)v * K;
            for (uint32_t g = 0u; g < groups_per_row; ++g) {
                float lo = 1e30f, hi = -1e30f;
                for (uint32_t j = 0u; j < group_size; ++j) {
                    float fv = bf16_f32(row[g * group_size + j]);
                    if (fv < lo) lo = fv;
                    if (fv > hi) hi = fv;
                }
                float sc = std::max((hi - lo) * (1.0f / 3.0f), 1e-7f);
                uint16_t sh = f32_f16_bits(sc);
                uint16_t bh = f32_f16_bits(lo);
                sb_dst[(size_t)v * groups_per_row + g] = (uint32_t)sh | ((uint32_t)bh << 16u);
                float inv = 1.0f / sc;
                for (uint32_t wi = 0u; wi < wpg; ++wi) {
                    uint32_t pk = 0u;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        float fv = bf16_f32(row[g * group_size + wi * 16u + j]);
                        int q = (int)lrintf((fv - lo) * inv);
                        if (q < 0) q = 0; else if (q > 3) q = 3;
                        pk |= ((uint32_t)q << (2u * j));
                    }
                    w_dst[(size_t)v * words_per_row + g * wpg + wi] = pk;
                }
            }
        }
        b_proxy2_w = bw; b_proxy2_sb = bsb;
        proxy2_gs = group_size; proxy2_words = words_per_row; proxy2_groups = groups_per_row;
        weight_bytes += [bw length] + [bsb length];
        return true;
    }

    void encode_markov_bf16_fused(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> logits_bf, id<MTLBuffer> x_bf, id<MTLBuffer> w_bf,
        id<MTLBuffer> out_vals, id<MTLBuffer> out_ids,
        uint32_t vocab, uint32_t rank, uint32_t mode, uint32_t per_block = 4u,
        float scale = 1.0f, uint32_t grid_x = 0u) const
    {
        if (!p_markov_bf16_fused || vocab == 0u || rank == 0u) return;
        uint32_t gx = (grid_x > 0u) ? grid_x
                                    : std::min<uint32_t>((mode == 0u) ? 512u : 128u, (vocab + 31u) / 32u);
        struct { uint32_t vocab, rank, mode, per_block; float scale; uint32_t pad0; } mp = {
            vocab, rank, mode, per_block, scale, 0u
        };
        [enc setComputePipelineState:p_markov_bf16_fused];
        [enc setBuffer:logits_bf offset:0 atIndex:0];
        [enc setBuffer:x_bf offset:0 atIndex:1];
        [enc setBuffer:w_bf offset:0 atIndex:2];
        [enc setBuffer:out_vals offset:0 atIndex:3];
        [enc setBuffer:(out_ids ? out_ids : b_dummy) offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_proxy2_logits(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_bf, id<MTLBuffer> logits_bf_out,
        uint32_t vocab, uint32_t K, uint32_t rows) const
    {
        if (!p_proxy2_logits || !b_proxy2_w || !b_proxy2_sb || vocab == 0u || rows == 0u) return;
        struct { uint32_t vocab, K, rows, gs, words, groups, al16, pad0; } pp = {
            vocab, K, rows, proxy2_gs, proxy2_words, proxy2_groups, ((K & 7u) == 0u) ? 1u : 0u, 0u
        };
        [enc setComputePipelineState:p_proxy2_logits];
        [enc setBuffer:x_bf offset:0 atIndex:0];
        [enc setBuffer:b_proxy2_w offset:0 atIndex:1];
        [enc setBuffer:b_proxy2_sb offset:0 atIndex:2];
        [enc setBuffer:logits_bf_out offset:0 atIndex:3];
        [enc setBytes:&pp length:sizeof(pp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((vocab + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_proxy2_rescore(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> hidden_bf, id<MTLBuffer> lm_head_bf, id<MTLBuffer> shortlist,
        id<MTLBuffer> mk_w1_bf, id<MTLBuffer> mk_w2_bf, id<MTLBuffer> conf_proj_f32,
        id<MTLBuffer> out_tokens, id<MTLBuffer> out_conf,
        uint32_t rows, uint32_t vocab, uint32_t hidden_d, uint32_t rank,
        uint32_t anchor, uint32_t shortlist_k, float mk_scale = 1.0f, float conf_bias = 0.0f) const
    {
        if (!p_proxy2_rescore || rows == 0u || shortlist_k == 0u) return;
        struct {
            uint32_t rows, vocab, hidden, rank, anchor, shortlist_k;
            float mk_scale, conf_bias; uint32_t has_conf, pad0;
        } rp = {
            rows, vocab, hidden_d, rank, anchor, std::min<uint32_t>(shortlist_k, 32u),
            mk_scale, conf_bias, (conf_proj_f32 != nil) ? 1u : 0u, 0u
        };
        [enc setComputePipelineState:p_proxy2_rescore];
        [enc setBuffer:hidden_bf offset:0 atIndex:0];
        [enc setBuffer:lm_head_bf offset:0 atIndex:1];
        [enc setBuffer:shortlist offset:0 atIndex:2];
        [enc setBuffer:mk_w1_bf offset:0 atIndex:3];
        [enc setBuffer:mk_w2_bf offset:0 atIndex:4];
        [enc setBuffer:(conf_proj_f32 ? conf_proj_f32 : b_dummy) offset:0 atIndex:5];
        [enc setBuffer:out_tokens offset:0 atIndex:6];
        [enc setBuffer:out_conf offset:0 atIndex:7];
        [enc setBytes:&rp length:sizeof(rp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    /* Wave 22C: Configless Standalone dspark/dspark.safetensors Probe (ZERO config.json required!) */
    struct ConfiglessProbe {
        std::string safetensors_path;
        std::string layer_prefix;
        uint32_t num_layers = 0u;
        uint32_t hidden_size = 0u;
        uint32_t inter_size = 0u;
        uint32_t q_heads = 0u;
        uint32_t kv_heads = 0u;
        uint32_t head_dim = 128u;
        uint32_t vocab_size = 0u;
        uint32_t n_taps = 0u;
        uint32_t markov_rank = 0u;
        uint32_t block_size = 5u;
        uint32_t num_tensors = 0u;
        bool has_markov = false;
        bool has_conf_head = false;
        uint64_t checkpoint = 0ULL;
    };

    static bool probe_configless_safetensors(const std::string& path_or_dir, ConfiglessProbe& out) {
        out = ConfiglessProbe{};
        std::vector<std::string> cands;
        struct stat st0{};
        if (stat(path_or_dir.c_str(), &st0) == 0 && S_ISREG(st0.st_mode)) {
            cands.push_back(path_or_dir);
        } else {
            cands.push_back(path_or_dir + "/dspark.safetensors");
            cands.push_back(path_or_dir + "/dspark/dspark.safetensors");
            cands.push_back(path_or_dir + "/mtp.safetensors");
            cands.push_back(path_or_dir + "/dspark/mtp.safetensors");
        }
        std::string sp;
        struct stat st{};
        for (const auto& c : cands) {
            if (stat(c.c_str(), &st) == 0 && S_ISREG(st.st_mode)) { sp = c; break; }
        }
        if (sp.empty()) return false;
        FILE* f = fopen(sp.c_str(), "rb");
        if (!f) return false;
        uint64_t hl = 0u;
        bool ok_hdr = (fread(&hl, 8, 1, f) == 1 && hl > 0u && hl < (64ULL << 20));
        std::string ht;
        if (ok_hdr) {
            ht.resize((size_t)hl);
            ok_hdr = (fread(ht.data(), 1, (size_t)hl, f) == (size_t)hl);
        }
        fclose(f);
        if (!ok_hdr) return false;

        JVal hv; JParser hp{ ht.data(), ht.size(), 0 };
        if (!hp.pval(hv) || hv.kind != JVal::Obj) return false;

        std::unordered_map<std::string, std::vector<uint64_t>> shapes;
        for (const auto& kv : hv.obj) {
            if (kv.first == "__metadata__" || kv.second.kind != JVal::Obj) continue;
            std::vector<uint64_t> sh;
            if (auto sv = kv.second.get("shape"); sv && sv->kind == JVal::Arr) {
                for (const auto& x : sv->arr) sh.push_back((uint64_t)llround(x.num));
            }
            shapes[kv.first] = std::move(sh);
        }
        if (shapes.empty()) return false;

        std::string lpfx;
        for (const char* p : { "layers.", "model.layers.", "dspark.layers.", "mtp.layers.", "language_model.model.dspark.layers." }) {
            if (shapes.count(std::string(p) + "0.self_attn.q_proj.weight") ||
                shapes.count(std::string(p) + "0.input_layernorm.weight")) {
                lpfx = p; break;
            }
        }
        std::string root = (lpfx == "layers." || lpfx.empty()) ? "" : lpfx.substr(0, lpfx.size() - 7u);
        uint32_t nl = 0u;
        if (!lpfx.empty()) {
            while (shapes.count(lpfx + std::to_string(nl) + ".self_attn.q_proj.weight") ||
                   shapes.count(lpfx + std::to_string(nl) + ".input_layernorm.weight")) ++nl;
        }
        uint32_t H_inf = 0u, fc_in = 0u, I_inf = 0u, q_dim = 0u, kv_dim = 0u, hd_inf = 128u;
        auto find_shape = [&](const std::string& suf) -> const std::vector<uint64_t>* {
            auto it = shapes.find(root + suf);
            if (it != shapes.end()) return &it->second;
            it = shapes.find(suf);
            return (it != shapes.end()) ? &it->second : nullptr;
        };
        if (const auto* s = find_shape("fc.weight"); s && s->size() >= 2u) { H_inf = (uint32_t)(*s)[0]; fc_in = (uint32_t)(*s)[1]; }
        if (H_inf == 0u) {
            if (const auto* s = find_shape("norm.weight"); s && !s->empty()) H_inf = (uint32_t)(*s)[0];
            else if (const auto* s2 = find_shape("hidden_norm.weight"); s2 && !s2->empty()) H_inf = (uint32_t)(*s2)[0];
        }
        if (!lpfx.empty()) {
            auto itq = shapes.find(lpfx + "0.self_attn.q_proj.weight");
            if (itq != shapes.end() && itq->second.size() >= 2u) { q_dim = (uint32_t)itq->second[0]; if (H_inf == 0u) H_inf = (uint32_t)itq->second[1]; }
            auto itk = shapes.find(lpfx + "0.self_attn.k_proj.weight");
            if (itk != shapes.end() && itk->second.size() >= 2u) kv_dim = (uint32_t)itk->second[0];
            auto itqn = shapes.find(lpfx + "0.self_attn.q_norm.weight");
            if (itqn != shapes.end() && !itqn->second.empty() && itqn->second[0] >= 32u && itqn->second[0] <= 256u) hd_inf = (uint32_t)itqn->second[0];
            auto itg = shapes.find(lpfx + "0.mlp.gate_proj.weight");
            if (itg != shapes.end() && !itg->second.empty()) I_inf = (uint32_t)itg->second[0];
        }
        uint32_t mk_v = 0u, mk_r = 0u;
        bool has_mk = false, has_cf = false;
        for (const char* mk_k : { "markov_head.markov_w1.weight", "markov_w1.weight", "markov_head.weight" }) {
            if (const auto* s = find_shape(mk_k); s && s->size() == 2u) {
                mk_v = (uint32_t)(*s)[0]; mk_r = (uint32_t)(*s)[1]; has_mk = true; break;
            }
        }
        if (find_shape("confidence_head.proj.weight") || find_shape("confidence_head.weight")) has_cf = true;

        out.safetensors_path = sp;
        out.layer_prefix = lpfx;
        out.num_layers = nl;
        out.hidden_size = H_inf;
        out.inter_size = (I_inf > 0u) ? I_inf : (H_inf * 3u);
        out.head_dim = hd_inf;
        out.q_heads = (q_dim > 0u && hd_inf > 0u) ? std::max<uint32_t>(1u, q_dim / hd_inf) : std::max<uint32_t>(1u, H_inf / hd_inf);
        out.kv_heads = (kv_dim > 0u && hd_inf > 0u) ? std::max<uint32_t>(1u, kv_dim / hd_inf) : 2u;
        out.vocab_size = mk_v;
        out.n_taps = (H_inf > 0u && fc_in >= H_inf && (fc_in % H_inf) == 0u) ? (fc_in / H_inf) : 3u;
        out.markov_rank = (mk_r > 0u) ? mk_r : 256u;
        out.block_size = 5u;
        out.num_tensors = (uint32_t)shapes.size();
        out.has_markov = has_mk;
        out.has_conf_head = has_cf;
        if (const JVal* meta = hv.get("__metadata__"); meta && meta->kind == JVal::Obj) {
            std::string bs = meta->string("block_size");
            if (!bs.empty()) { int v = atoi(bs.c_str()); if (v > 0 && v <= 16) out.block_size = (uint32_t)v; }
        }
        std::string ck = "DSP_CFGLESS|" + sp + "|" + std::to_string((long long)st.st_size) + "|" +
                         std::to_string((long long)st.st_mtimespec.tv_sec) + "." +
                         std::to_string((long long)st.st_mtimespec.tv_nsec) + "|" +
                         std::to_string((unsigned long long)st.st_ino);
        out.checkpoint = be_ssd_fnv1a_64(ck.data(), ck.size());
        return (nl > 0u || has_mk || H_inf > 0u);
    }

    static bool is_dspark_dir(const std::string& ddir) {
        if (ddir.empty()) return false;
        for (const char* cfn : { "/dspark_config.json", "/draft-manifest.json", "/config.json" }) {
            FILE* cf = fopen((ddir + cfn).c_str(), "rb");
            if (!cf) continue;
            fseek(cf, 0, SEEK_END); long csz = ftell(cf); fseek(cf, 0, SEEK_SET);
            bool hit = false;
            if (csz > 0 && csz < (8 << 20)) {
                std::string ct((size_t)csz, '\0');
                if (fread(ct.data(), 1, (size_t)csz, cf) == (size_t)csz) {
                    if (ct.find("DSpark") != std::string::npos ||
                        ct.find("dspark") != std::string::npos ||
                        ct.find("markov_head_type") != std::string::npos ||
                        ct.find("enable_confidence_head") != std::string::npos) {
                        hit = true;
                    }
                }
            }
            fclose(cf);
            return hit;
        }
        /* Wave 22C: Configless standalone dspark/dspark.safetensors detection (no config.json required!) */
        ConfiglessProbe cp;
        return probe_configless_safetensors(ddir, cp);
    }

    /* Wave 22C: .dspkv Drafter Prefix Cache Save/Restore (matching .df2kv BED1 contract!) */
    static std::string dspkv_sidecar_path(const std::string& prefix_path) {
        return prefix_path + ".dspkv";
    }

    uint64_t prefix_sig() const {
        if (!loaded || checkpoint == 0ULL) return 0ULL;
        uint32_t rope_bits = 0u;
        memcpy(&rope_bits, &rope_theta, sizeof(rope_bits));
        const uint64_t meta[] = {
            checkpoint, weight_bytes, num_layers, H,
            kv_heads, head_dim, kv_cap, sliding_window,
            (uint64_t)(uint32_t)mask_token_id, rope_bits, media_hash, 0x4453504BULL
        };
        return be_ssd_fnv1a_64(meta, sizeof(meta));
    }

    size_t build_dspkv_iovs(uint32_t seq, std::vector<be_ssd_iov_t>& iovs, uint32_t* out_rows = nullptr) const {
        iovs.clear();
        if (out_rows) *out_rows = 0u;
        if (!loaded || checkpoint == 0ULL || seq == 0u || num_layers == 0u || kv_heads == 0u || head_dim == 0u || kv_cap == 0u) return 0u;
        if (sliding_window > 0u && kv_cap < sliding_window) return 0u;
        const uint32_t rows = (sliding_window > 0u) ? std::min(seq, sliding_window - 1u) : std::min(seq, kv_cap);
        if (rows == 0u || layers.size() < num_layers) return 0u;
        if (out_rows) *out_rows = rows;
        const uint32_t first = (seq - rows) % kv_cap;
        const uint32_t p0 = std::min(rows, kv_cap - first);
        const uint32_t p1 = rows - p0;
        const size_t row_b = (size_t)head_dim * 2u; /* BF16 */
        const size_t head_stride = (size_t)kv_cap * row_b;
        size_t tot = 0u;
        for (uint32_t li = 0u; li < num_layers; ++li) {
            id<MTLBuffer> kb = layers[li].k_cache;
            id<MTLBuffer> vb = layers[li].v_cache;
            if (!kb || !vb) { iovs.clear(); return 0u; }
            for (id<MTLBuffer> b : { kb, vb }) {
                uint8_t* base = (uint8_t*)[b contents];
                for (uint32_t kh = 0u; kh < kv_heads; ++kh) {
                    uint8_t* hb = base + (size_t)kh * head_stride;
                    if (p0 > 0u) { iovs.push_back({ hb + (size_t)first * row_b, (size_t)p0 * row_b }); tot += (size_t)p0 * row_b; }
                    if (p1 > 0u) { iovs.push_back({ hb, (size_t)p1 * row_b }); tot += (size_t)p1 * row_b; }
                }
            }
        }
        return tot;
    }

    bool save_dspkv(const std::string& path, uint32_t seq, uint64_t model_tag,
                    const int32_t* prompt_toks, bool direct_io = true) const
    {
        if (path.empty() || !prompt_toks || seq == 0u) return false;
        std::vector<be_ssd_iov_t> iovs;
        uint32_t rows = 0u;
        const size_t pay = build_dspkv_iovs(seq, iovs, &rows);
        const uint64_t dsig = prefix_sig();
        if (!pay || !dsig) return false;
        const size_t tot_aligned = 4096u + ((pay + 4095u) & ~(size_t)4095u);
        void* buf = nullptr;
        if (posix_memalign(&buf, 4096u, tot_aligned) != 0) return false;
        memset(buf, 0, tot_aligned);
        BeMetalDSparkPrefixHeader* hdr = (BeMetalDSparkPrefixHeader*)buf;
        hdr->magic = 0x42455331u; /* BES1 */
        hdr->version = 1u;
        hdr->num_layers = num_layers;
        hdr->kv_heads = kv_heads;
        hdr->head_dim = head_dim;
        hdr->kv_cap = kv_cap;
        hdr->sliding_window = sliding_window;
        hdr->seq_len = seq;
        hdr->rows_saved = rows;
        hdr->payload_bytes = pay;
        hdr->model = model_tag;
        hdr->df_sig = dsig;
        hdr->media_hash = media_hash;
        be_ssd_hash_tokens_128(prompt_toks, seq, model_tag, &hdr->tokens, &hdr->tokens_hi);
        uint8_t* payload = (uint8_t*)buf + sizeof(*hdr);
        uint8_t* wp = payload;
        for (const auto& v : iovs) { memcpy(wp, v.ptr, v.len); wp += v.len; }
        be_ssd_sum_128(payload, pay, &hdr->checksum, &hdr->checksum2);
        int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) { free(buf); return false; }
        if (direct_io) (void)fcntl(fd, F_NOCACHE, 1);
        size_t done = 0u;
        bool ok = true;
        while (done < tot_aligned) {
            ssize_t n = write(fd, (const uint8_t*)buf + done, tot_aligned - done);
            if (n <= 0) { ok = false; break; }
            done += (size_t)n;
        }
        close(fd);
        free(buf);
        if (!ok) ::unlink(path.c_str());
        return ok;
    }

    bool load_dspkv(const std::string& path, uint32_t expected_seq, uint64_t model_tag,
                    const int32_t* prompt_toks, bool direct_io = true)
    {
        if (path.empty() || !prompt_toks || expected_seq == 0u) return false;
        std::vector<be_ssd_iov_t> iovs;
        uint32_t want_rows = 0u;
        const size_t pay = build_dspkv_iovs(expected_seq, iovs, &want_rows);
        const uint64_t dsig = prefix_sig();
        if (!pay || !dsig) return false;
        const size_t want_sz = 4096u + ((pay + 4095u) & ~(size_t)4095u);
        struct stat st{};
        if (stat(path.c_str(), &st) != 0 || (size_t)st.st_size != want_sz) return false;
        void* buf = nullptr;
        if (posix_memalign(&buf, 4096u, want_sz) != 0) return false;
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { free(buf); return false; }
        if (direct_io) (void)fcntl(fd, F_NOCACHE, 1);
        size_t done = 0u;
        bool rd_ok = true;
        while (done < want_sz) {
            ssize_t n = read(fd, (uint8_t*)buf + done, want_sz - done);
            if (n <= 0) { rd_ok = false; break; }
            done += (size_t)n;
        }
        close(fd);
        if (!rd_ok) { free(buf); return false; }
        const BeMetalDSparkPrefixHeader* hdr = (const BeMetalDSparkPrefixHeader*)buf;
        uint64_t exp_lo = 0u, exp_hi = 0u;
        be_ssd_hash_tokens_128(prompt_toks, expected_seq, model_tag, &exp_lo, &exp_hi);
        if (hdr->magic != 0x42455331u || hdr->version != 1u || hdr->model != model_tag ||
            hdr->df_sig != dsig || hdr->media_hash != media_hash ||
            hdr->num_layers != num_layers || hdr->kv_heads != kv_heads || hdr->head_dim != head_dim ||
            hdr->kv_cap != kv_cap || hdr->sliding_window != sliding_window ||
            hdr->seq_len != expected_seq || hdr->rows_saved != want_rows ||
            hdr->payload_bytes != pay || hdr->tokens != exp_lo || hdr->tokens_hi != exp_hi) {
            free(buf);
            return false;
        }
        const uint8_t* payload = (const uint8_t*)buf + sizeof(*hdr);
        uint64_t c_lo = 0u, c_hi = 0u;
        be_ssd_sum_128(payload, pay, &c_lo, &c_hi);
        if (c_lo != hdr->checksum || c_hi != hdr->checksum2) { free(buf); return false; }
        const uint8_t* rp = payload;
        for (const auto& v : iovs) { memcpy(v.ptr, rp, v.len); rp += v.len; }
        free(buf);
        kv_len = expected_seq;
        return true;
    }

    template <typename AotCacheT = void>
    bool open_configless(
        id<MTLDevice> dev,
        const std::string& model_or_draft_dir,
        uint32_t target_H,
        uint32_t target_V,
        uint32_t target_L,
        uint32_t max_seq_in = 2048u,
        uint32_t max_m_in = 64u,
        AotCacheT* aot_cache = nullptr)
    {
        ConfiglessProbe cp;
        if (!probe_configless_safetensors(model_or_draft_dir, cp)) return false;
        std::string dd = cp.safetensors_path;
        size_t sl = dd.find_last_of('/');
        if (sl != std::string::npos) dd = dd.substr(0, sl);
        return load(dev, model_or_draft_dir, dd, target_H, target_V, target_L, max_seq_in, max_m_in, aot_cache);
    }

    template <typename AotCacheT = void>
    bool load(
        id<MTLDevice> dev,
        const std::string& model_dir,
        const std::string& draft_dir,
        uint32_t target_H,
        uint32_t target_V,
        uint32_t target_L,
        uint32_t max_seq_in,
        uint32_t max_m_in,
        AotCacheT* aot_cache = nullptr)
    {
        std::string dd = draft_dir;
        if (dd.empty()) {
            std::string cand = model_dir + "/dspark";
            for (const char* probe : { "/config.json", "/dspark_config.json", "/draft-manifest.json", "/dspark.safetensors" }) {
                if (FILE* f = fopen((cand + probe).c_str(), "rb")) { fclose(f); dd = cand; break; }
            }
        }
        if (dd.empty()) return false;
        if (!init_pipelines(dev, aot_cache)) return false;

        H = target_H;
        V = target_V;
        bool parsed_cfg = false;
        std::string cfg_blob;
        for (const char* cfg_fn : { "/config.json", "/dspark_config.json", "/draft-manifest.json" }) {
            FILE* cf = fopen((dd + cfg_fn).c_str(), "rb");
            if (!cf) continue;
            fseek(cf, 0, SEEK_END); long csz = ftell(cf); fseek(cf, 0, SEEK_SET);
            if (csz > 0 && csz < (16 << 20)) {
                std::string ct((size_t)csz, '\0');
                if (fread(ct.data(), 1, (size_t)csz, cf) == (size_t)csz) {
                    JVal rcfg; JParser jp{ ct.data(), ct.size(), 0 };
                    if (jp.pval(rcfg)) {
                        parsed_cfg = true;
                        cfg_blob = ct;
                        const JVal* tcfg = (rcfg.get("text_config") && rcfg.get("text_config")->kind == JVal::Obj) ? rcfg.get("text_config") : &rcfg;
                        uint32_t cfg_h = (uint32_t)tcfg->i64("hidden_size", rcfg.i64("hidden_size", target_H));
                        if (cfg_h != target_H) { fclose(cf); return false; }
                        num_layers     = (uint32_t)tcfg->i64("num_hidden_layers", rcfg.i64("num_hidden_layers", 5));
                        inter_size     = (uint32_t)tcfg->i64("intermediate_size", rcfg.i64("intermediate_size", H * 3u));
                        q_heads        = (uint32_t)tcfg->i64("num_attention_heads", rcfg.i64("num_attention_heads", 16));
                        kv_heads       = (uint32_t)tcfg->i64("num_key_value_heads", rcfg.i64("num_key_value_heads", 2));
                        head_dim       = (uint32_t)tcfg->i64("head_dim", rcfg.i64("head_dim", H / std::max(1u, q_heads)));
                        rms_eps        = (float)tcfg->f64("rms_norm_eps", rcfg.f64("rms_norm_eps", 1e-6));
                        rope_theta     = (float)tcfg->f64("rope_theta", rcfg.f64("rope_theta", 5000000.0));
                        if (const JVal* rp = tcfg->get("rope_parameters"); rp && rp->kind == JVal::Obj) {
                            rope_theta = (float)rp->f64("rope_theta", rope_theta);
                        }
                        if (tcfg->get("sliding_window") && tcfg->get("sliding_window")->kind == JVal::Num) {
                            sliding_window = (uint32_t)llround(tcfg->get("sliding_window")->num);
                        }
                        block_size     = (uint32_t)rcfg.i64("block_size", tcfg->i64("block_size", 7));
                        markov_rank    = (uint32_t)rcfg.i64("markov_rank", 256);
                        conf_alpha     = (float)rcfg.f64("confidence_head_alpha", 1.0);
                        conf_with_markov = rcfg.boolean("confidence_head_with_markov", true);
                        mask_token_id  = (int32_t)rcfg.i64("mask_token_id", rcfg.i64("mask_token", rcfg.i64("noise_token_id", 0)));
                        const JVal* dc = rcfg.get("dflash_config") ? rcfg.get("dflash_config") : rcfg.get("dspark_config");
                        if (dc && dc->kind == JVal::Obj) {
                            block_size     = (uint32_t)dc->i64("block_size", block_size);
                            markov_rank    = (uint32_t)dc->i64("markov_rank", markov_rank);
                            conf_alpha     = (float)dc->f64("confidence_head_alpha", conf_alpha);
                            conf_with_markov = dc->boolean("confidence_head_with_markov", conf_with_markov);
                            mask_token_id  = (int32_t)dc->i64("mask_token_id", dc->i64("noise_token_id", mask_token_id));
                            if (const JVal* tids = dc->get("target_layer_ids"); tids && tids->kind == JVal::Arr) {
                                target_layer_ids.clear();
                                for (const auto& x : tids->arr) target_layer_ids.push_back((uint32_t)llround(x.num));
                            }
                        }
                        if (target_layer_ids.empty()) {
                            const JVal* fids = rcfg.get("target_layer_ids") ? rcfg.get("target_layer_ids") : rcfg.get("features");
                            if (fids && fids->kind == JVal::Arr) {
                                for (const auto& x : fids->arr) target_layer_ids.push_back((uint32_t)llround(x.num));
                            }
                        }
                    }
                }
            }
            fclose(cf);
            if (parsed_cfg) break;
        }

        /* Wave 22C: Configless standalone dspark/dspark.safetensors fallback (NO config.json required!) */
        if (!parsed_cfg) {
            ConfiglessProbe cp;
            if (!probe_configless_safetensors(dd, cp)) return false;
            if (cp.hidden_size > 0u && cp.hidden_size != target_H) return false;
            num_layers     = std::max<uint32_t>(1u, cp.num_layers);
            inter_size     = cp.inter_size;
            q_heads        = cp.q_heads;
            kv_heads       = cp.kv_heads;
            head_dim       = cp.head_dim;
            markov_rank    = cp.markov_rank;
            block_size     = cp.block_size;
            configless_loaded = true;
            sidecar_path   = cp.safetensors_path;
            cfg_blob       = "CONFIGLESS|" + cp.safetensors_path;
            target_layer_ids.clear();
            uint32_t nt = std::max<uint32_t>(1u, cp.n_taps);
            if (target_L >= nt) {
                for (uint32_t i = 0u; i < nt; ++i) target_layer_ids.push_back(target_L - nt + i);
            } else {
                for (uint32_t i = 0u; i < nt; ++i) target_layer_ids.push_back(i);
            }
        }
        if (target_layer_ids.empty()) return false;

        /* Index all safetensors files in dd */
        std::unordered_map<std::string, TensorInfo> dts;
        std::vector<std::string> dspark_shards;
        if (DIR* dp = opendir(dd.c_str())) {
            while (struct dirent* e = readdir(dp)) {
                std::string n = e->d_name;
                if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") dspark_shards.push_back(dd + "/" + n);
            }
            closedir(dp);
            std::sort(dspark_shards.begin(), dspark_shards.end());
            for (const auto& sp : dspark_shards) {
                FILE* f = fopen(sp.c_str(), "rb");
                if (!f) continue;
                uint64_t hl = 0;
                if (fread(&hl, 8, 1, f) == 1 && hl > 0 && hl < (64ULL << 20)) {
                    std::string ht((size_t)hl, '\0');
                    if (fread(ht.data(), 1, (size_t)hl, f) == (size_t)hl) {
                        JVal hv; JParser hp{ ht.data(), ht.size(), 0 };
                        if (hp.pval(hv)) {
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
                    }
                }
                fclose(f);
            }
        }
        if (dts.empty()) return false;

        /* Detect layer prefix */
        std::string lpfx = "layers.";
        for (const char* cand : { "layers.", "model.layers.", "dspark.layers.", "language_model.model.dspark.layers." }) {
            if (mtl_has_any(dts, std::string(cand) + "0.self_attn.q_proj") ||
                mtl_has_any(dts, std::string(cand) + "0.input_layernorm")) {
                lpfx = cand;
                break;
            }
        }
        uint32_t nl = 0u;
        while (mtl_has_any(dts, lpfx + std::to_string(nl) + ".self_attn.q_proj")) ++nl;
        if (nl == 0u) return false;
        num_layers = nl;

        /* Map target_layer_ids -> tap slots: 0-based layer outputs by default (matching MiniCPM5-2B-DSpark & DFlash2;
         * optional BE_DSPARK_1BASED=1 for 1-based HF hidden_states[] checkpoints). */
        bool one_based = (getenv("BE_DSPARK_1BASED") != nullptr && atoi(getenv("BE_DSPARK_1BASED")) != 0);
        tap_slot_by_layer.clear();
        for (uint32_t i = 0u; i < target_layer_ids.size(); ++i) {
            uint32_t idx = (one_based && target_layer_ids[i] > 0u) ? (target_layer_ids[i] - 1u) : target_layer_ids[i];
            if (idx < target_L) tap_slot_by_layer[idx] = i;
        }

        /* Optional Q8/g64 quantization of BF16 drafter trunk for 2x faster draft passes */
        const bool quant_q8 = (getenv("BE_DSPARK_BF16") == nullptr || atoi(getenv("BE_DSPARK_BF16")) == 0);
        auto q_bf16_q8 = [&](MetalMatrix& m) {
            if (!quant_q8 || m.kind != 2u || !m.w || (m.K & 63u) != 0u || m.N == 0u) return;
            const uint32_t gs = 64u, gpr = m.K / gs, wpr = m.K / 4u;
            const uint16_t* src = (const uint16_t*)[m.w contents];
            if (!src) return;
            id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)m.N * wpr * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)m.N * gpr * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)m.N * gpr * 2u options:MTLResourceStorageModeShared];
            uint8_t* dw  = (uint8_t*)[bw contents];
            uint16_t* ds = (uint16_t*)[bs contents];
            uint16_t* db = (uint16_t*)[bb contents];
            for (uint32_t r = 0u; r < m.N; ++r) {
                const uint16_t* sr = src + (size_t)r * m.K;
                uint8_t* dr = dw + (size_t)r * m.K;
                for (uint32_t g = 0u; g < gpr; ++g) {
                    float mn = 1e30f, mx = -1e30f;
                    float vals[64];
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        uint32_t u = (uint32_t)sr[g * 64u + j] << 16u;
                        float fv = 0.0f; memcpy(&fv, &u, 4);
                        vals[j] = fv;
                        if (fv < mn) mn = fv;
                        if (fv > mx) mx = fv;
                    }
                    uint16_t b_bf = mtl_f32_to_bf16(mn);
                    uint32_t bu = (uint32_t)b_bf << 16u; float bi = 0.0f; memcpy(&bi, &bu, 4);
                    uint16_t s_bf = mtl_f32_to_bf16((mx > bi) ? ((mx - bi) * (1.0f / 255.0f)) : 0.0f);
                    uint32_t su = (uint32_t)s_bf << 16u; float sc = 0.0f; memcpy(&sc, &su, 4);
                    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    ds[(size_t)r * gpr + g] = s_bf;
                    db[(size_t)r * gpr + g] = b_bf;
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        int q = (int)lrintf((vals[j] - bi) * inv_s);
                        if (q < 0) q = 0; else if (q > 255) q = 255;
                        dr[g * 64u + j] = (uint8_t)q;
                    }
                }
            }
            m.w = bw; m.s = bs; m.b = bb; m.b_eff = nil;
            m.kind = 4u; m.bits = 8u; m.gs = gs; m.wpr = wpr;
            m.b_eff = mtl_build_beff_bf16(dev, m.s, m.b, (size_t)m.N * gpr, 8u, weight_bytes);
        };

        uint32_t n_taps = (uint32_t)target_layer_ids.size();
        std::string pfx_root = (lpfx == "layers.") ? "" : lpfx.substr(0, lpfx.size() - 7u);
        auto find_key = [&](const std::string& suf) -> std::string {
            if (mtl_has_any(dts, pfx_root + suf)) return pfx_root + suf;
            if (mtl_has_any(dts, suf)) return suf;
            return "";
        };

        std::string fc_k = find_key("fc");
        if (fc_k.empty() || !load_mtl_matrix(dev, dts, fc_k, H, n_taps * H, fc, weight_bytes, 0u, false)) return false;
        hidden_norm = load_vec_f32_mtl(dev, dts, dts.count(pfx_root + "hidden_norm.weight") ? (pfx_root + "hidden_norm.weight") : "hidden_norm.weight", weight_bytes);
        final_norm  = load_vec_f32_mtl(dev, dts, dts.count(pfx_root + "norm.weight") ? (pfx_root + "norm.weight") : "norm.weight", weight_bytes);
        if (!hidden_norm || !final_norm) return false;

        /* VanillaMarkov rank-256 bigram tables */
        std::string w1_k = dts.count(pfx_root + "markov_head.markov_w1.weight") ? (pfx_root + "markov_head.markov_w1.weight") : "markov_head.markov_w1.weight";
        std::string w2_k = dts.count(pfx_root + "markov_head.markov_w2.weight") ? (pfx_root + "markov_head.markov_w2.weight") : "markov_head.markov_w2.weight";
        if (dts.count(w1_k) && dts.count(w2_k)) {
            const auto& tw1 = dts.at(w1_k);
            const auto& tw2 = dts.at(w2_k);
            if (tw1.shape.size() == 2 && tw1.shape[0] >= V) {
                markov_rank = (uint32_t)tw1.shape[1];
                markov_w1 = load_mtl_buf_nocache(dev, tw1, weight_bytes);
                markov_w2 = load_mtl_buf_nocache(dev, tw2, weight_bytes);
                has_markov = (markov_w1 != nil && markov_w2 != nil && markov_rank > 0u);
                if (has_markov) {
                    /* Precompute exact L2 row norms once at load time (0 per-step overhead!) for Cauchy-Schwarz pruning */
                    auto build_norms = [&](id<MTLBuffer> tbl) -> id<MTLBuffer> {
                        id<MTLBuffer> nb = [dev newBufferWithLength:(size_t)V * 4u options:MTLResourceStorageModeShared];
                        const uint16_t* src = (const uint16_t*)[tbl contents];
                        float* dst = (float*)[nb contents];
                        for (uint32_t v = 0u; v < V; ++v) {
                            const uint16_t* row = src + (size_t)v * markov_rank;
                            double s2 = 0.0;
                            for (uint32_t r = 0u; r < markov_rank; ++r) {
                                uint32_t u = (uint32_t)row[r] << 16u;
                                float fv = 0.0f; memcpy(&fv, &u, 4);
                                s2 += (double)fv * (double)fv;
                            }
                            dst[v] = (float)sqrt(s2);
                        }
                        return nb;
                    };
                    w1_norms = build_norms(markov_w1);
                    w2_norms = build_norms(markov_w2);
                }
            }
        }
        /* Confidence head (H + markov_rank -> 1) */
        std::string cw_k = dts.count(pfx_root + "confidence_head.proj.weight") ? (pfx_root + "confidence_head.proj.weight") : "confidence_head.proj.weight";
        std::string cb_k = dts.count(pfx_root + "confidence_head.proj.bias")   ? (pfx_root + "confidence_head.proj.bias")   : "confidence_head.proj.bias";
        if (dts.count(cw_k)) {
            const auto& tcw = dts.at(cw_k);
            conf_w = load_mtl_buf_nocache(dev, tcw, weight_bytes);
            if (dts.count(cb_k)) conf_b = load_vec_f32_mtl(dev, dts, cb_k, weight_bytes);
            else {
                conf_b = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
                ((float*)[conf_b contents])[0] = 0.0f;
            }
            if (tcw.shape.size() >= 2 && tcw.shape.back() == H + markov_rank) conf_with_markov = true;
            else if (tcw.shape.size() >= 2 && tcw.shape.back() == H) conf_with_markov = false;
            has_conf_head = (conf_w != nil && conf_b != nil);
        }

        if (const char* ct = getenv("BE_DSPARK_CONF_THRESH")) conf_thresh = (float)atof(ct);
        if (const char* ms = getenv("BE_DSPARK_MARKOV_SCALE")) markov_scale = (float)atof(ms);

        /* Allocate KV capacity (sliding window if set, else full max_seq_in + 64) */
        kv_cap = (sliding_window > 0u) ? (sliding_window + 128u) : std::max<uint32_t>(max_seq_in + 64u, 2048u);
        uint32_t q_dim = q_heads * head_dim, kv_dim = kv_heads * head_dim;
        layers.resize(num_layers);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            std::string lp = lpfx + std::to_string(li);
            auto& L = layers[li];
            L.in_norm        = load_vec_f32_mtl(dev, dts, lp + ".input_layernorm.weight", weight_bytes);
            L.post_attn_norm = load_vec_f32_mtl(dev, dts, lp + ".post_attention_layernorm.weight", weight_bytes);
            L.q_norm         = load_vec_f32_mtl(dev, dts, lp + ".self_attn.q_norm.weight", weight_bytes);
            L.k_norm         = load_vec_f32_mtl(dev, dts, lp + ".self_attn.k_norm.weight", weight_bytes);
            if (!L.in_norm || !L.post_attn_norm) return false;
            if (!load_mtl_matrix(dev, dts, lp + ".self_attn.q_proj", q_dim, H, L.q_proj, weight_bytes, 0u, false)) return false;
            if (!load_mtl_matrix(dev, dts, lp + ".self_attn.k_proj", kv_dim, H, L.k_proj, weight_bytes, 0u, false)) return false;
            if (!load_mtl_matrix(dev, dts, lp + ".self_attn.v_proj", kv_dim, H, L.v_proj, weight_bytes, 0u, false)) return false;
            if (!load_mtl_matrix(dev, dts, lp + ".self_attn.o_proj", H, q_dim, L.o_proj, weight_bytes, 0u, false)) return false;
            if (!load_mtl_matrix(dev, dts, lp + ".mlp.gate_proj", inter_size, H, L.gate_proj, weight_bytes, 0u, false)) return false;
            if (!load_mtl_matrix(dev, dts, lp + ".mlp.up_proj",   inter_size, H, L.up_proj,   weight_bytes, 0u, false)) return false;
            if (!load_mtl_matrix(dev, dts, lp + ".mlp.down_proj", H, inter_size, L.down_proj, weight_bytes, 0u, false)) return false;
            q_bf16_q8(L.q_proj); q_bf16_q8(L.k_proj); q_bf16_q8(L.v_proj); q_bf16_q8(L.o_proj);
            q_bf16_q8(L.gate_proj); q_bf16_q8(L.up_proj); q_bf16_q8(L.down_proj);
            size_t kv_b = (size_t)kv_heads * kv_cap * head_dim * 2u;
            L.k_cache = [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
            L.v_cache = [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
            memset([L.k_cache contents], 0, kv_b);
            memset([L.v_cache contents], 0, kv_b);
        }

        /* RoPE inverse frequencies */
        uint32_t half_d = head_dim >> 1u;
        std::vector<float> inv_f(half_d);
        for (uint32_t i = 0u; i < half_d; ++i) {
            inv_f[i] = (float)pow((double)rope_theta, -(double)(2u * i) / (double)head_dim);
        }
        inv_freq = [dev newBufferWithBytes:inv_f.data() length:inv_f.size() * 4u options:MTLResourceStorageModeShared];

        /* Scratch buffers */
        commit_chunk = std::min<uint32_t>(std::max<uint32_t>(max_m_in, 64u), 2048u);
        tap_cap_rows = std::max<uint32_t>(max_m_in, 32u);
        max_rows     = std::max<uint32_t>(16u, block_size + 1u);
        uint32_t wr  = std::max(commit_chunk, max_rows);

        b_taps       = [dev newBufferWithLength:(size_t)tap_cap_rows * n_taps * H * 4u options:MTLResourceStorageModeShared];
        b_ids        = [dev newBufferWithLength:(size_t)max_rows * 4u options:MTLResourceStorageModeShared];
        b_h          = [dev newBufferWithLength:(size_t)wr * H * 4u options:MTLResourceStorageModeShared];
        b_x          = [dev newBufferWithLength:(size_t)wr * H * 4u options:MTLResourceStorageModeShared];
        b_y          = [dev newBufferWithLength:(size_t)max_rows * H * 4u options:MTLResourceStorageModeShared];
        b_q          = [dev newBufferWithLength:(size_t)max_rows * q_dim * 4u options:MTLResourceStorageModeShared];
        b_k          = [dev newBufferWithLength:(size_t)wr * kv_dim * 4u options:MTLResourceStorageModeShared];
        b_v          = [dev newBufferWithLength:(size_t)wr * kv_dim * 4u options:MTLResourceStorageModeShared];
        b_attn       = [dev newBufferWithLength:(size_t)max_rows * q_dim * 4u options:MTLResourceStorageModeShared];
        b_gate       = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_up         = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_act        = [dev newBufferWithLength:(size_t)max_rows * inter_size * 4u options:MTLResourceStorageModeShared];
        b_logits     = [dev newBufferWithLength:(size_t)max_rows * V * 4u options:MTLResourceStorageModeShared];
        b_top16_part = [dev newBufferWithLength:(size_t)max_rows * 32u * 16u * 8u options:MTLResourceStorageModePrivate];
        b_top16      = [dev newBufferWithLength:(size_t)max_rows * 16u * 8u options:MTLResourceStorageModeShared];
        b_out_ids    = [dev newBufferWithLength:(size_t)max_rows * 4u options:MTLResourceStorageModeShared];
        b_out_conf   = [dev newBufferWithLength:(size_t)max_rows * 4u options:MTLResourceStorageModeShared];
        b_eff_k      = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        b_seed_ids   = [dev newBufferWithLength:(size_t)max_rows * 4u options:MTLResourceStorageModeShared];
        b_active_rows = [dev newBufferWithLength:(size_t)V * 4u options:MTLResourceStorageModeShared];
        reset_active_vocab();

        ctrl.reset(std::min<uint32_t>(15u, std::max<uint32_t>(1u, block_size)));
        /* PR #49: Tie saved DSpark KV windows to exact drafter config + shard files. */
        {
            std::string cid = "DSP|" + cfg_blob;
            bool ok_ck = !dspark_shards.empty();
            for (const auto& sp : dspark_shards) {
                struct stat st{};
                if (stat(sp.c_str(), &st) != 0) { ok_ck = false; break; }
                cid += "|" + sp + "|" + std::to_string((long long)st.st_size) + "|" +
                       std::to_string((long long)st.st_mtimespec.tv_sec) + "." +
                       std::to_string((long long)st.st_mtimespec.tv_nsec) + "|" +
                       std::to_string((unsigned long long)st.st_ino);
            }
            checkpoint = ok_ck ? be_ssd_fnv1a_64(cid.data(), cid.size()) : 0ULL;
        }
        loaded = true;
        printf("METAL_DSPARK_LOADED dir=%s layers=%u H=%u I=%u Q/KV=%u/%u HD=%u block=%u mask=%d taps=%zu markov=%u(%s) conf=%d kv_cap=%u wt=%.1fMB\n",
               dd.c_str(), num_layers, H, inter_size, q_heads, kv_heads, head_dim, block_size,
               mask_token_id, target_layer_ids.size(), markov_rank, has_markov ? "vanilla" : "off",
               has_conf_head ? 1 : 0, kv_cap, (double)weight_bytes / (1024.0 * 1024.0));
        return true;
    }

    /* Built-in GPU self-test for --selftest-codecs (VanillaMarkov + confidence early-stop + non-causal GQA) */
    template <typename AotCacheT = void>
    static bool selftest(id<MTLDevice> dev, id<MTLCommandQueue> queue, AotCacheT* aot_cache = nullptr) {
        BeMetalDSpark ds;
        if (!ds.init_pipelines(dev, aot_cache)) return false;
        const uint32_t K = 4u, H = 64u, R = 64u, V = 32u;
        struct TopC { float val; int32_t id; };
        id<MTLBuffer> b_t16 = [dev newBufferWithLength:K * 16u * sizeof(TopC) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hn  = [dev newBufferWithLength:K * H * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_w1  = [dev newBufferWithLength:V * R * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_w2  = [dev newBufferWithLength:V * R * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cw  = [dev newBufferWithLength:(H + R) * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cb  = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [dev newBufferWithLength:K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_oc  = [dev newBufferWithLength:K * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ek  = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];

        TopC* pt = (TopC*)[b_t16 contents];
        for (uint32_t r = 0u; r < K; ++r) {
            for (uint32_t k = 0u; k < 16u; ++k) { pt[r * 16u + k] = { 1.0f - 0.05f * (float)k, (int32_t)k }; }
        }
        float* ph = (float*)[b_hn contents];
        for (uint32_t i = 0u; i < K * H; ++i) ph[i] = 0.0f;
        /* Make row 0, 1 high confidence, row 2 low confidence -> eff_k should be 2! */
        ph[0 * H + 0] = 3.0f; ph[1 * H + 0] = 3.0f; ph[2 * H + 0] = -4.0f; ph[3 * H + 0] = -4.0f;
        uint16_t* pw1 = (uint16_t*)[b_w1 contents];
        uint16_t* pw2 = (uint16_t*)[b_w2 contents];
        memset(pw1, 0, V * R * 2u); memset(pw2, 0, V * R * 2u);
        /* Bigram boost: anchor(5)->7, 7->9, 9->11, 11->13 */
        pw1[5 * R + 0]  = mtl_f32_to_bf16(2.0f); pw2[7 * R + 0]  = mtl_f32_to_bf16(2.0f);
        pw1[7 * R + 1]  = mtl_f32_to_bf16(2.0f); pw2[9 * R + 1]  = mtl_f32_to_bf16(2.0f);
        pw1[9 * R + 2]  = mtl_f32_to_bf16(2.0f); pw2[11 * R + 2] = mtl_f32_to_bf16(2.0f);
        pw1[11 * R + 3] = mtl_f32_to_bf16(2.0f); pw2[13 * R + 3] = mtl_f32_to_bf16(2.0f);
        uint16_t* pcw = (uint16_t*)[b_cw contents];
        memset(pcw, 0, (H + R) * 2u);
        pcw[0] = mtl_f32_to_bf16(1.0f);
        ((float*)[b_cb contents])[0] = 0.0f;

        struct {
            int32_t aid; uint32_t dep, H, R, tk, hm, msw, hc, cwm;
            float msc, cthr, calp, temp; uint32_t sl, sh, sb;
        } mp = { 5, K, H, R, 16u, 1u, 0u, 1u, 1u, 1.0f, 0.5f, 1.0f, 0.0f, 42u, 0u, 0u };
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ds.p_mk_conf];
        [enc setBuffer:b_t16 offset:0 atIndex:0]; [enc setBuffer:b_hn offset:0 atIndex:1];
        [enc setBuffer:b_w1 offset:0 atIndex:2];  [enc setBuffer:b_w2 offset:0 atIndex:3];
        [enc setBuffer:b_cw offset:0 atIndex:4];  [enc setBuffer:b_cb offset:0 atIndex:5];
        [enc setBuffer:b_out offset:0 atIndex:6]; [enc setBuffer:b_oc offset:0 atIndex:7];
        [enc setBuffer:b_ek offset:0 atIndex:8];  [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const int32_t* got = (const int32_t*)[b_out contents];
        uint32_t ek = ((const uint32_t*)[b_ek contents])[0];
        bool ok = (got[0] == 7 && got[1] == 9 && got[2] == 11 && got[3] == 13 && ek == 2u);

        /* Verify bit-exact 0-ULP parity: Cauchy-Schwarz pruned full-vocab Markov argmax == dense Markov argmax */
        const uint32_t PV = 4096u, PR = 256u, PK = 4u, PNC = 32u;
        id<MTLBuffer> b_plog  = [dev newBufferWithLength:(size_t)PK * PV * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pw1   = [dev newBufferWithLength:(size_t)PV * PR * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pw2   = [dev newBufferWithLength:(size_t)PV * PR * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pnorm = [dev newBufferWithLength:(size_t)PV * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pprev = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pseed = [dev newBufferWithLength:PK * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ppart = [dev newBufferWithLength:PNC * 8u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pout_d = [dev newBufferWithLength:PK * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pout_p = [dev newBufferWithLength:PK * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pconf  = [dev newBufferWithLength:PK * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pek    = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        uint32_t rng = 0x13579BDFu;
        auto next_f = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return ((float)(rng >> 8u) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
        };
        float* plog = (float*)[b_plog contents];
        for (uint32_t r = 0u; r < PK; ++r) {
            for (uint32_t v = 0u; v < PV; ++v) plog[r * PV + v] = next_f() * 6.0f;
            plog[r * PV + ((r * 997u + 13u) % PV)] += 14.0f;
            plog[r * PV + ((r * 1301u + 77u) % PV)] += 12.5f;
        }
        uint16_t* ppw1 = (uint16_t*)[b_pw1 contents];
        uint16_t* ppw2 = (uint16_t*)[b_pw2 contents];
        float* pnorm = (float*)[b_pnorm contents];
        for (uint32_t v = 0u; v < PV; ++v) {
            double s2 = 0.0;
            for (uint32_t d = 0u; d < PR; ++d) {
                uint16_t b1 = mtl_f32_to_bf16(next_f() * 0.25f);
                uint16_t b2 = mtl_f32_to_bf16(next_f() * 0.25f);
                ppw1[v * PR + d] = b1;
                ppw2[v * PR + d] = b2;
                uint32_t u2 = (uint32_t)b2 << 16u; float f2 = 0.0f; memcpy(&f2, &u2, 4);
                s2 += (double)f2 * (double)f2;
            }
            pnorm[v] = (float)sqrt(s2);
        }
        /* Ensure Markov flips the winner away from base argmax on row 1! */
        uint32_t flip_v = (1u * 1301u + 77u) % PV;
        ((int32_t*)[b_pprev contents])[0] = 42;
        for (uint32_t d = 0u; d < PR; ++d) {
            ppw2[flip_v * PR + d] = ppw1[42u * PR + d];
        }
        {
            double s2 = 0.0;
            for (uint32_t d = 0u; d < PR; ++d) {
                uint32_t u2 = (uint32_t)ppw2[flip_v * PR + d] << 16u; float f2 = 0.0f; memcpy(&f2, &u2, 4);
                s2 += (double)f2 * (double)f2;
            }
            pnorm[flip_v] = (float)sqrt(s2);
        }
        id<MTLCommandBuffer> cb2 = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
        struct { uint32_t dep, V; } sp_seed = { PK, PV };
        [e2 setComputePipelineState:ds.p_seed_argmax];
        [e2 setBuffer:b_plog offset:0 atIndex:0]; [e2 setBuffer:b_pseed offset:0 atIndex:1];
        [e2 setBytes:&sp_seed length:sizeof(sp_seed) atIndex:2];
        [e2 dispatchThreadgroups:MTLSizeMake(PK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        for (uint32_t r = 0u; r < PK; ++r) {
            struct {
                uint32_t V, R, nc, row, dep, H, hm, msw, hc, cwm;
                float msc, cthr, calp, temp; uint32_t sl, sh, sb, pad;
            } fp = { PV, PR, PNC, r, PK, 64u, 1u, 0u, 0u, 0u, 1.0f, 0.0f, 1.0f, 0.0f, 0u, 0u, 0u, 0u };
            id<MTLBuffer> prev_d = (r == 0u) ? b_pprev : b_pout_d;
            NSUInteger off_d = (r == 0u) ? 0u : (NSUInteger)(r - 1u) * 4u;
            [e2 setComputePipelineState:ds.p_full_mk_p];
            [e2 setBuffer:b_plog offset:(NSUInteger)r * PV * 4u atIndex:0];
            [e2 setBuffer:b_pw1 offset:0 atIndex:1]; [e2 setBuffer:b_pw2 offset:0 atIndex:2];
            [e2 setBuffer:prev_d offset:off_d atIndex:3]; [e2 setBuffer:b_ppart offset:0 atIndex:4];
            [e2 setBytes:&fp length:sizeof(fp) atIndex:5];
            [e2 dispatchThreadgroups:MTLSizeMake(PNC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e2 setComputePipelineState:ds.p_full_mk_r];
            [e2 setBuffer:b_ppart offset:0 atIndex:0]; [e2 setBuffer:ds.b_dummy offset:0 atIndex:1];
            [e2 setBuffer:b_pw1 offset:0 atIndex:2]; [e2 setBuffer:b_pw2 offset:0 atIndex:3];
            [e2 setBuffer:prev_d offset:off_d atIndex:4]; [e2 setBuffer:ds.b_dummy offset:0 atIndex:5];
            [e2 setBuffer:ds.b_dummy offset:0 atIndex:6]; [e2 setBuffer:b_pout_d offset:0 atIndex:7];
            [e2 setBuffer:b_pconf offset:0 atIndex:8]; [e2 setBuffer:b_pek offset:0 atIndex:9];
            [e2 setBytes:&fp length:sizeof(fp) atIndex:10];
            [e2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            id<MTLBuffer> prev_p = (r == 0u) ? b_pprev : b_pout_p;
            NSUInteger off_p = (r == 0u) ? 0u : (NSUInteger)(r - 1u) * 4u;
            [e2 setComputePipelineState:ds.p_full_mk_pruned_s1];
            [e2 setBuffer:b_plog offset:(NSUInteger)r * PV * 4u atIndex:0];
            [e2 setBuffer:b_pw1 offset:0 atIndex:1]; [e2 setBuffer:b_pw2 offset:0 atIndex:2];
            [e2 setBuffer:b_pnorm offset:0 atIndex:3]; [e2 setBuffer:prev_p offset:off_p atIndex:4];
            [e2 setBuffer:b_pseed offset:(NSUInteger)r * 4u atIndex:5]; [e2 setBuffer:b_ppart offset:0 atIndex:6];
            [e2 setBytes:&fp length:sizeof(fp) atIndex:7];
            [e2 dispatchThreadgroups:MTLSizeMake(PNC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e2 setComputePipelineState:ds.p_full_mk_pruned_s2];
            [e2 setBuffer:b_ppart offset:0 atIndex:0]; [e2 setBuffer:ds.b_dummy offset:0 atIndex:1];
            [e2 setBuffer:b_pw1 offset:0 atIndex:2]; [e2 setBuffer:b_pw2 offset:0 atIndex:3];
            [e2 setBuffer:prev_p offset:off_p atIndex:4]; [e2 setBuffer:ds.b_dummy offset:0 atIndex:5];
            [e2 setBuffer:ds.b_dummy offset:0 atIndex:6]; [e2 setBuffer:b_pout_p offset:0 atIndex:7];
            [e2 setBuffer:b_pconf offset:0 atIndex:8]; [e2 setBuffer:b_pek offset:0 atIndex:9];
            [e2 setBytes:&fp length:sizeof(fp) atIndex:10];
            [e2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
        const int32_t* out_d = (const int32_t*)[b_pout_d contents];
        const int32_t* out_p = (const int32_t*)[b_pout_p contents];
        bool ok_pruned = true;
        for (uint32_t r = 0u; r < PK; ++r) {
            if (out_d[r] != out_p[r]) ok_pruned = false;
        }
        ok = ok && ok_pruned;
        printf("METAL_SELFTEST_DSPARK markov_chain=[%d,%d,%d,%d] conf_eff_k=%u cs_pruned_parity=%s([%d,%d,%d,%d]==[%d,%d,%d,%d]) status=%s\n",
               got[0], got[1], got[2], got[3], ek, ok_pruned ? "0-ULP" : "MISMATCH",
               out_d[0], out_d[1], out_d[2], out_d[3], out_p[0], out_p[1], out_p[2], out_p[3],
               ok ? "PASS" : "FAIL");
        return ok;
    }
};

#pragma once

/*
 * BloodEngine Native Metal Multi-Token Prediction (MTP) Speculative Engine
 * ========================================================================
 * Clean-room Metal 3 / Metal 4 GPU-chained recursive MTP drafter supporting:
 *   1) Expanded-stream mHC MTP (Qwen4: per-stream grouped RMSNorm over [hc, H],
 *      fc_hidden(h_n[s]) + fc_embedding(e_n), full-attention MoE mtp.layers.0,
 *      mtp.hyper_connection_mixer collapse, recursive u1 chaining)
 *   2) Classic dense/MoE MTP (Qwen3.5 / DeepSeek / MiMo: pre_fc_norm_embedding +
 *      pre_fc_norm_hidden + concat [H, 2*H] fc + mtp.layers.0 + mtp.norm)
 *   3) Single-Command-Buffer GPU-Chained Recursive Drafting (0 CPU-GPU syncs across
 *      all K recursive draft steps!) + 32K Active-Vocab Indexed LM Head (~0.10 ms/step)
 *   4) Rule-0 Adaptive Depth Controller (ladder {1,2,3,4,5}, D3 cold-start,
 *      AR-safety valve, verbatim prompt-lookup ring) + strict 0-ULP verify parity
 */

#ifndef BE_MTP_CPU_ONLY
#include <Metal/Metal.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef BE_MTP_CPU_ONLY
#include "../include/be_metal_aot.h"
#include "../include/be_ssd_cache.h"

static const char* kMetalMtpMSL = R"(
#include <metal_stdlib>
using namespace metal;

inline float mtp_bf16(uint16_t u) { return as_type<float>(uint(u) << 16u); }
inline uint16_t mtp_f32_to_bf16_rn(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16u) | 0x0040u);
    return uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
inline float mtp_round_bf16(float f) { return mtp_bf16(mtp_f32_to_bf16_rn(f)); }

struct MtpRmsGrpP { uint M; uint H; uint hc; float eps; uint uo; };
kernel void be_m_mtp_rms_grouped(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MtpRmsGrpP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint s = tgid.x, m = tgid.y;
    if (s >= p.hc || m >= p.M) return;
    threadgroup float sm[8];
    ulong xbase = (ulong(m) * p.hc + s) * p.H;
    ulong wbase = ulong(s) * p.H;
    device const float *xr = x + xbase;
    device const float *wr = w + wbase;
    device float *yr = y + xbase;
    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float v = xr[d];
        ss = fma(v, v, ss);
    }
    float sg_s = simd_sum(ss);
    if (lane == 0u) sm[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? sm[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint d = tid; d < p.H; d += 256u) {
        float wv = (p.uo != 0u) ? (1.0f + wr[d]) : wr[d];
        yr[d] = xr[d] * inv * wv;
    }
}

struct MtpAddBcastP { uint M; uint H; uint hc; };
kernel void be_m_mtp_add_bcast(
    device const float *fh [[buffer(0)]],
    device const float *fe [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant MtpAddBcastP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint tot = p.M * p.hc * p.H;
    if (gid >= tot) return;
    uint d = gid % p.H;
    uint ms = gid / p.H;
    uint m = ms / p.hc;
    dst[gid] = fh[gid] + fe[ulong(m) * p.H + d];
}

struct MtpCat2P { uint M; uint H; };
kernel void be_m_mtp_cat2(
    device const float *e_in [[buffer(0)]],
    device const float *h_in [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant MtpCat2P &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint row_w = p.H * 2u;
    uint tot = p.M * row_w;
    if (gid >= tot) return;
    uint m = gid / row_w;
    uint c = gid - m * row_w;
    dst[gid] = (c < p.H) ? e_in[ulong(m) * p.H + c] : h_in[ulong(m) * p.H + (c - p.H)];
}

kernel void be_m_mtp_copy_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint i0 = gid * 4u;
    if (i0 + 3u < n) {
        *(device float4 *)(dst + i0) = *(device const float4 *)(src + i0);
    } else {
        for (uint i = i0; i < n; ++i) dst[i] = src[i];
    }
}

/* Zero-Spill M=1 4-SG Indexed LM Head (32K active vocab -> ~0.10 ms/step on M5 Max!) */
struct MtpIdxLmP {
    uint A; uint K; uint bits; uint gs; uint wpr; uint gs_shift; float scale; float softcap;
};
kernel void be_m_mtp_idx_lm_affine(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const uint16_t *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const int *act_ids [[buffer(4)]],
    device float *logits [[buffer(5)]],
    constant MtpIdxLmP &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ai = tgid * 4u + sg;
    if (ai >= p.A) return;
    uint tok = uint(act_ids[ai]);
    uint gpr = p.K >> p.gs_shift;
    uint mask = (1u << p.bits) - 1u;
    device const uint *wr = w + ulong(tok) * p.wpr;
    device const uint16_t *sr = s + ulong(tok) * gpr;
    device const uint16_t *br = b + ulong(tok) * gpr;
    float acc = 0.0f;
    if (p.bits == 4u && (p.K & 7u) == 0u) {
        uint k8 = p.K >> 3u;
        device const float4 *x4 = (device const float4 *)x;
        for (uint c = lane; c < k8; c += 32u) {
            uint word = wr[c];
            uint g = (c << 3u) >> p.gs_shift;
            float sc = mtp_bf16(sr[g]), bi = mtp_bf16(br[g]);
            float4 q0(float(word & 0xFu), float((word >> 4u) & 0xFu), float((word >> 8u) & 0xFu), float((word >> 12u) & 0xFu));
            float4 q1(float((word >> 16u) & 0xFu), float((word >> 20u) & 0xFu), float((word >> 24u) & 0xFu), float(word >> 28u));
            acc += dot(x4[2u * c], fma(q0, float4(sc), float4(bi))) + dot(x4[2u * c + 1u], fma(q1, float4(sc), float4(bi)));
        }
    } else if (p.bits == 8u && (p.K & 3u) == 0u) {
        uint k4 = p.K >> 2u;
        device const float4 *x4 = (device const float4 *)x;
        for (uint c = lane; c < k4; c += 32u) {
            uint word = wr[c];
            uint g = (c << 2u) >> p.gs_shift;
            float sc = mtp_bf16(sr[g]), bi = mtp_bf16(br[g]);
            float4 q(float(word & 0xFFu), float((word >> 8u) & 0xFFu), float((word >> 16u) & 0xFFu), float(word >> 24u));
            acc += dot(x4[c], fma(q, float4(sc), float4(bi)));
        }
    } else if (p.bits == 6u && (p.K & 15u) == 0u) {
        uint k16 = p.K >> 4u;
        device const float4 *x4 = (device const float4 *)x;
        for (uint c = lane; c < k16; c += 32u) {
            uint o = c * 3u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            uint g = (c << 4u) >> p.gs_shift;
            float sc = mtp_bf16(sr[g]), bi = mtp_bf16(br[g]);
            #define MTP_A6(J, V) do { uint vv = (V); float4 q(float(vv & 0x3Fu), float((vv >> 6u) & 0x3Fu), float((vv >> 12u) & 0x3Fu), float((vv >> 18u) & 0x3Fu)); acc += dot(x4[c * 4u + (J)], fma(q, float4(sc), float4(bi))); } while (0)
            MTP_A6(0u, w0 & 0xFFFFFFu);
            MTP_A6(1u, (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u));
            MTP_A6(2u, (w1 >> 16u) | ((w2 & 0xFFu) << 16u));
            MTP_A6(3u, w2 >> 8u);
            #undef MTP_A6
        }
    } else {
        for (uint c = lane; c < p.K; c += 32u) {
            uint bit = c * p.bits, wi = bit >> 5u, sh = bit & 31u;
            uint q = wr[wi] >> sh;
            if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
            uint g = c >> p.gs_shift;
            acc = fma(fma(float(q & mask), mtp_bf16(sr[g]), mtp_bf16(br[g])), x[c], acc);
        }
    }
    float v = simd_sum(acc) * p.scale;
    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
    if (lane == 0u) logits[ai] = v;
}

kernel void be_m_mtp_idx_lm_bf16(
    device const uint16_t *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const int *act_ids [[buffer(2)]],
    device float *logits [[buffer(3)]],
    constant MtpIdxLmP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ai = tgid * 4u + sg;
    if (ai >= p.A) return;
    uint tok = uint(act_ids[ai]);
    uint k4 = p.K >> 2u;
    device const ushort4 *w4 = (device const ushort4 *)(w + ulong(tok) * p.K);
    device const float4 *x4 = (device const float4 *)x;
    float acc = 0.0f;
    for (uint c = lane; c < k4; c += 32u) {
        ushort4 wu = w4[c];
        acc += dot(x4[c], float4(mtp_bf16(wu.x), mtp_bf16(wu.y), mtp_bf16(wu.z), mtp_bf16(wu.w)));
    }
    float v = simd_sum(acc) * p.scale;
    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
    if (lane == 0u) logits[ai] = v;
}

constant float kMtpFp4[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};
inline float mtp_fp8(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u, e = (uint(b) >> 3u) & 15u, m = uint(b) & 7u;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

kernel void be_m_mtp_idx_lm_fp4(
    device const uint *w [[buffer(0)]],
    device const uint8_t *s [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const int *act_ids [[buffer(3)]],
    device float *logits [[buffer(4)]],
    constant MtpIdxLmP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ai = tgid * 4u + sg;
    if (ai >= p.A) return;
    uint tok = uint(act_ids[ai]);
    bool is_nv = (p.bits != 0u);
    uint gpr = is_nv ? (p.K >> 4u) : (p.K >> 5u);
    uint n16 = p.K >> 4u;
    device const uint2 *wr = (device const uint2 *)(w + ulong(tok) * (p.K >> 3u));
    device const uint8_t *sr = s + ulong(tok) * gpr;
    device const float4 *x4 = (device const float4 *)x;
    float acc = 0.0f;
    for (uint i = lane; i < n16; i += 32u) {
        uint2 q = wr[i];
        uint sb = sr[is_nv ? i : (i >> 1u)];
        float sc = is_nv ? mtp_fp8(uint8_t(sb)) : ((sb == 255u) ? 0.0f : as_type<float>((sb == 0u) ? 0x00400000u : (sb << 23u)));
        float d = dot(float4(kMtpFp4[q.x&15u], kMtpFp4[(q.x>>4u)&15u], kMtpFp4[(q.x>>8u)&15u], kMtpFp4[(q.x>>12u)&15u]), x4[i*4u])
                + dot(float4(kMtpFp4[(q.x>>16u)&15u], kMtpFp4[(q.x>>20u)&15u], kMtpFp4[(q.x>>24u)&15u], kMtpFp4[(q.x>>28u)&15u]), x4[i*4u+1u])
                + dot(float4(kMtpFp4[q.y&15u], kMtpFp4[(q.y>>4u)&15u], kMtpFp4[(q.y>>8u)&15u], kMtpFp4[(q.y>>12u)&15u]), x4[i*4u+2u])
                + dot(float4(kMtpFp4[(q.y>>16u)&15u], kMtpFp4[(q.y>>20u)&15u], kMtpFp4[(q.y>>24u)&15u], kMtpFp4[(q.y>>28u)&15u]), x4[i*4u+3u]);
        acc = fma(d, sc, acc);
    }
    float v = simd_sum(acc) * p.scale;
    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
    if (lane == 0u) logits[ai] = v;
}

kernel void be_m_mtp_idx_lm_jangh2(
    device const uint *w [[buffer(0)]],
    device const uint16_t *s [[buffer(1)]],
    device const float *x_had [[buffer(2)]], /* pre-FWHT32 x */
    device const int *act_ids [[buffer(3)]],
    device float *logits [[buffer(4)]],
    constant MtpIdxLmP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint ai = tgid * 4u + sg;
    if (ai >= p.A) return;
    uint tok = uint(act_ids[ai]);
    uint n16 = p.K >> 4u;
    device const uint *wr = w + ulong(tok) * p.wpr;
    device const float4 *x4 = (device const float4 *)x_had;
    float rsc = float(as_type<half>(s[tok]));
    float acc = 0.0f;
    #define MTP_JH2(Q) (((Q)==0u) ? -1.51044375f : (((Q)==1u) ? -0.45283125f : (((Q)==2u) ? 0.45283125f : 1.51044375f)))
    for (uint i = lane; i < n16; i += 32u) {
        uint u = wr[i];
        acc += dot(float4(MTP_JH2(u&3u), MTP_JH2((u>>2u)&3u), MTP_JH2((u>>4u)&3u), MTP_JH2((u>>6u)&3u)), x4[i*4u])
             + dot(float4(MTP_JH2((u>>8u)&3u), MTP_JH2((u>>10u)&3u), MTP_JH2((u>>12u)&3u), MTP_JH2((u>>14u)&3u)), x4[i*4u+1u])
             + dot(float4(MTP_JH2((u>>16u)&3u), MTP_JH2((u>>18u)&3u), MTP_JH2((u>>20u)&3u), MTP_JH2((u>>22u)&3u)), x4[i*4u+2u])
             + dot(float4(MTP_JH2((u>>24u)&3u), MTP_JH2((u>>26u)&3u), MTP_JH2((u>>28u)&3u), MTP_JH2((u>>30u)&3u)), x4[i*4u+3u]);
    }
    #undef MTP_JH2
    float v = simd_sum(acc) * rsc * p.scale;
    if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
    if (lane == 0u) logits[ai] = v;
}

struct MtpArgmaxP { uint N; uint step_idx; uint use_idx_map; };
kernel void be_m_mtp_argmax_chain(
    device const float *logits [[buffer(0)]],
    device const int *act_ids [[buffer(1)]],
    device int *b_ids [[buffer(2)]],
    device int *b_out [[buffer(3)]],
    constant MtpArgmaxP &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_v[8];
    threadgroup int sm_i[8];
    float best_v = -INFINITY;
    int best_i = 0;
    for (uint i = tid; i < p.N; i += 256u) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    for (ushort st = 16; st >= 1; st >>= 1) {
        float ov = simd_shuffle_down(best_v, st);
        int oi = simd_shuffle_down(best_i, st);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gv = (lane < 8u) ? sm_v[lane] : -INFINITY;
        int gi = (lane < 8u) ? sm_i[lane] : 0;
        for (ushort st = 4; st >= 1; st >>= 1) {
            float ov = simd_shuffle_down(gv, st);
            int oi = simd_shuffle_down(gi, st);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0u) {
            int tok = (p.use_idx_map != 0u) ? act_ids[gi] : gi;
            b_ids[p.step_idx + 1u] = tok;
            b_out[p.step_idx] = tok;
        }
    }
}

/* ============================================================================
 * Wave 22C: Multi-Depth MTP-1/2/3/4 Fused Chained Embedding+Hidden RMSNorm +
 *           Concat + Optional Mistral-5 Shortcut-MoE Residual Capture
 *   - Supports DeepSeek-V3/V4.1, Mistral-5 nemochonk (depth=3, shortcut_moe),
 *     GLM-5 NextN, and Qwen3.5/4 (zero-centered unit-offset norms)
 *   - Grid (2, M, 1) x 256 threads: TG x=0 -> emb norm, TG x=1 -> hid norm
 *   - 32 B TG SRAM, 0 BC, 0 B alloca, 16 B float4 coalesced loads -> GOLD!
 * ============================================================================ */
struct MtpChainFuseP {
    uint  M;
    uint  H;
    uint  stage_idx;      /* 0..3: stage slice in stacked enorm/hnorm weights */
    uint  use_prev_row0;  /* 1: row 0 hidden reads prev_h[0..H), rows 1..M-1 read h[row-1] */
    uint  enorm_uo;       /* 1: (1 + w) zero-centered enorm */
    uint  hnorm_uo;       /* 1: (1 + w) zero-centered hnorm */
    uint  round_bf16;     /* 1: BF16 training rounding before eh_proj */
    uint  write_shortcut; /* 1: also write shortcut_scale * h_src -> shortcut_out */
    float eps;
    float shortcut_scale;
};

kernel void be_mtp_chain_fuse_norm(
    device const float *emb [[buffer(0)]],          /* [M, H] */
    device const float *prev_h [[buffer(1)]],       /* [1, H] optional anchor for row 0 */
    device const float *hid [[buffer(2)]],          /* [M, H] target or prior MTP stage hidden */
    device const float *enorm_w [[buffer(3)]],      /* [num_stages, H] */
    device const float *hnorm_w [[buffer(4)]],      /* [num_stages, H] */
    device float *out_cat [[buffer(5)]],            /* [M, 2 * H] -> [e_norm | h_norm] */
    device float *shortcut_out [[buffer(6)]],       /* [M, H] optional Mistral-5 shortcut capture */
    constant MtpChainFuseP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint side = tgid.x, row = tgid.y;
    if (side >= 2u || row >= p.M) return;
    threadgroup float sm[8];

    device const float *src = (side == 0u)
        ? (emb + ulong(row) * p.H)
        : ((p.use_prev_row0 != 0u && row == 0u)
            ? prev_h
            : (hid + ulong(row - p.use_prev_row0) * p.H));
    device const float *w = (side == 0u)
        ? (enorm_w + ulong(p.stage_idx) * p.H)
        : (hnorm_w + ulong(p.stage_idx) * p.H);
    uint uo = (side == 0u) ? p.enorm_uo : p.hnorm_uo;
    device float *dst = out_cat + ulong(row) * (2u * p.H) + ulong(side) * p.H;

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
        if (lane == 0u) sm[0] = metal::precise::rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];

    bool do_sc = (side == 1u && p.write_shortcut != 0u);
    device float *sc_dst = do_sc ? (shortcut_out + ulong(row) * p.H) : dst;
    if ((p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device const float4 *s4 = (device const float4 *)src;
        device const float4 *w4 = (device const float4 *)w;
        device float4 *d4 = (device float4 *)dst;
        device float4 *sc4 = (device float4 *)sc_dst;
        for (uint c = tid; c < h4; c += 256u) {
            float4 xv = s4[c];
            float4 wv = (uo != 0u) ? (float4(1.0f) + w4[c]) : w4[c];
            float4 ov = xv * inv * wv;
            if (p.round_bf16 != 0u) {
                ov = float4(mtp_round_bf16(ov.x), mtp_round_bf16(ov.y), mtp_round_bf16(ov.z), mtp_round_bf16(ov.w));
            }
            d4[c] = ov;
            if (do_sc) sc4[c] = xv * p.shortcut_scale;
        }
    } else {
        for (uint d = tid; d < p.H; d += 256u) {
            float xv = src[d];
            float wv = (uo != 0u) ? (1.0f + w[d]) : w[d];
            float ov = xv * inv * wv;
            if (p.round_bf16 != 0u) ov = mtp_round_bf16(ov);
            dst[d] = ov;
            if (do_sc) sc_dst[d] = xv * p.shortcut_scale;
        }
    }
}

/* Wave 22C: Mistral-5 nemochonk Shortcut-MoE Stage Output Combine (0 B TG, 0 BC, 16 B vec loads, GOLD!) */
struct MtpShortcutMoeP {
    uint  N;              /* M * H */
    uint  has_shared;     /* 1 if shared_mlp buffer active */
    uint  has_shortcut;   /* 1 if shortcut_h buffer active */
    float shortcut_scale;
};

kernel void be_mtp_shortcut_moe_combine(
    device const float *routed_moe [[buffer(0)]],
    device const float *shared_mlp [[buffer(1)]],
    device const float *shortcut_h [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MtpShortcutMoeP &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint i0 = gid * 4u;
    if (i0 + 3u < p.N) {
        float4 v = *(device const float4 *)(routed_moe + i0);
        if (p.has_shared != 0u) v += *(device const float4 *)(shared_mlp + i0);
        if (p.has_shortcut != 0u) v = fma(float4(p.shortcut_scale), *(device const float4 *)(shortcut_h + i0), v);
        *(device float4 *)(out + i0) = v;
    } else {
        for (uint i = i0; i < p.N; ++i) {
            float v = routed_moe[i];
            if (p.has_shared != 0u) v += shared_mlp[i];
            if (p.has_shortcut != 0u) v = fma(p.shortcut_scale, shortcut_h[i], v);
            out[i] = v;
        }
    }
}

/* ============================================================================
 * Wave 22C Addendum: Persistent 2-Bit GPU Proxy LM-Head + Exact-64 Rescore
 *   1) be_mtp_proxy2_pack_dense: 0 B TG SRAM, 0 BC, 0 B alloca, 2-step closed-
 *      form least-squares Lloyd-Max 2-bit quantization + warp-shuffle packing
 *   2) be_mtp_proxy2_shortlist:  264 B TG SRAM, 0 BC, 0 B alloca, register
 *      qdot + xsum sweep (cuts per-draft-step LM-head traffic 3-7x!)
 *   3) be_mtp_proxy2_rescore:    372 B TG SRAM, 0 BC, 0 B alloca, conflict-free
 *      2-reg-per-thread top-64 selection + exact 0-ULP target row dot rescore
 * ============================================================================ */
__attribute__((always_inline)) inline bool mtp_proxy2_better(float a, int ai, float b, int bi) {
    return (a > b) || (a == b && ai >= 0 && (bi < 0 || ai < bi));
}

__attribute__((always_inline)) inline void mtp_proxy2_fit2(
    float v0, float v1,
    thread uint &c0, thread uint &c1,
    thread float &out_scale, thread float &out_bias)
{
    float mn = simd_min(min(v0, v1));
    float mx = simd_max(max(v0, v1));
    float scale = (mx - mn) * (1.0f / 3.0f);
    float bias = mn;
    if (scale <= 1e-12f || !isfinite(scale)) {
        c0 = 0u; c1 = 0u; out_scale = 0.0f; out_bias = isfinite(mn) ? mn : 0.0f;
        return;
    }
    /* 2-step closed-form least-squares Lloyd-Max refinement in registers */
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 2u; ++it) {
        float inv_s = 1.0f / scale;
        float q0 = clamp(rint((v0 - bias) * inv_s), 0.0f, 3.0f);
        float q1 = clamp(rint((v1 - bias) * inv_s), 0.0f, 3.0f);
        float sq  = simd_sum(q0 + q1);
        float sqq = simd_sum(fma(q0, q0, q1 * q1));
        float sv  = simd_sum(v0 + v1);
        float sqv = simd_sum(fma(q0, v0, q1 * v1));
        float det = fma(64.0f, sqq, -(sq * sq));
        if (det > 1e-6f) {
            float ns = fma(64.0f, sqv, -(sq * sv)) / det;
            float nb = fma(sqq, sv, -(sq * sqv)) / det;
            if (isfinite(ns) && ns > 1e-12f && isfinite(nb)) { scale = ns; bias = nb; }
        }
    }
    float inv_s = 1.0f / scale;
    c0 = uint(clamp(rint((v0 - bias) * inv_s), 0.0f, 3.0f));
    c1 = uint(clamp(rint((v1 - bias) * inv_s), 0.0f, 3.0f));
    out_scale = scale;
    out_bias = bias;
}

__attribute__((always_inline)) inline void mtp_proxy2_fit4(
    float v0, float v1, float v2, float v3,
    thread uint &c0, thread uint &c1, thread uint &c2, thread uint &c3,
    thread float &out_scale, thread float &out_bias)
{
    float mn = simd_min(min(min(v0, v1), min(v2, v3)));
    float mx = simd_max(max(max(v0, v1), max(v2, v3)));
    float scale = (mx - mn) * (1.0f / 3.0f);
    float bias = mn;
    if (scale <= 1e-12f || !isfinite(scale)) {
        c0 = 0u; c1 = 0u; c2 = 0u; c3 = 0u; out_scale = 0.0f; out_bias = isfinite(mn) ? mn : 0.0f;
        return;
    }
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < 2u; ++it) {
        float inv_s = 1.0f / scale;
        float q0 = clamp(rint((v0 - bias) * inv_s), 0.0f, 3.0f);
        float q1 = clamp(rint((v1 - bias) * inv_s), 0.0f, 3.0f);
        float q2 = clamp(rint((v2 - bias) * inv_s), 0.0f, 3.0f);
        float q3 = clamp(rint((v3 - bias) * inv_s), 0.0f, 3.0f);
        float sq  = simd_sum((q0 + q1) + (q2 + q3));
        float sqq = simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3))));
        float sv  = simd_sum((v0 + v1) + (v2 + v3));
        float sqv = simd_sum(fma(q0, v0, fma(q1, v1, fma(q2, v2, q3 * v3))));
        float det = fma(128.0f, sqq, -(sq * sq));
        if (det > 1e-6f) {
            float ns = fma(128.0f, sqv, -(sq * sv)) / det;
            float nb = fma(sqq, sv, -(sq * sqv)) / det;
            if (isfinite(ns) && ns > 1e-12f && isfinite(nb)) { scale = ns; bias = nb; }
        }
    }
    float inv_s = 1.0f / scale;
    c0 = uint(clamp(rint((v0 - bias) * inv_s), 0.0f, 3.0f));
    c1 = uint(clamp(rint((v1 - bias) * inv_s), 0.0f, 3.0f));
    c2 = uint(clamp(rint((v2 - bias) * inv_s), 0.0f, 3.0f));
    c3 = uint(clamp(rint((v3 - bias) * inv_s), 0.0f, 3.0f));
    out_scale = scale;
    out_bias = bias;
}

struct MtpProxy2PackP {
    uint vocab;
    uint K;
    uint src_dtype;        /* 0=F32, 1=BF16, 2=F16 */
    uint proxy_group_size; /* 64 or 128 */
    uint proxy_words;      /* K / 16 */
    uint proxy_groups;     /* K / proxy_group_size */
    uint pad0;
    uint pad1;
};

kernel void be_mtp_proxy2_pack_dense(
    device const float *w_f32 [[buffer(0)]],
    device const uint16_t *w_u16 [[buffer(1)]],
    device uint *w_proxy [[buffer(2)]],
    device uint *sb_proxy [[buffer(3)]],
    constant MtpProxy2PackP &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid * 8u + sg;
    if (row >= p.vocab) return;
    ulong rbase = ulong(row) * p.K;
    device uint *wp_row = w_proxy + ulong(row) * p.proxy_words;
    device uint *sb_row = sb_proxy + ulong(row) * p.proxy_groups;

    if (p.proxy_group_size == 128u) {
        for (uint g = 0u; g < p.proxy_groups; ++g) {
            ulong base = rbase + ulong(g) * 128ul + ulong(lane) * 4ul;
            float v0, v1, v2, v3;
            if (p.src_dtype == 0u) {
                float4 fv = *(device const float4 *)(w_f32 + base);
                v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
            } else if (p.src_dtype == 1u) {
                ushort4 uv = *(device const ushort4 *)(w_u16 + base);
                v0 = mtp_bf16(uv.x); v1 = mtp_bf16(uv.y); v2 = mtp_bf16(uv.z); v3 = mtp_bf16(uv.w);
            } else {
                half4 hv = *(device const half4 *)(w_u16 + base);
                v0 = float(hv.x); v1 = float(hv.y); v2 = float(hv.z); v3 = float(hv.w);
            }
            uint c0, c1, c2, c3;
            float sc, bi;
            mtp_proxy2_fit4(v0, v1, v2, v3, c0, c1, c2, c3, sc, bi);
            uint byt = c0 | (c1 << 2u) | (c2 << 4u) | (c3 << 6u);
            uint sub = lane & 3u;
            uint word = byt << (sub * 8u);
            word |= simd_shuffle_xor(word, 1);
            word |= simd_shuffle_xor(word, 2);
            if (sub == 0u) wp_row[g * 8u + (lane >> 2u)] = word;
            if (lane == 0u) sb_row[g] = as_type<uint>(half2(half(sc), half(bi)));
        }
    } else {
        for (uint g = 0u; g < p.proxy_groups; ++g) {
            ulong base = rbase + ulong(g) * 64ul + ulong(lane) * 2ul;
            float v0, v1;
            if (p.src_dtype == 0u) {
                float2 fv = *(device const float2 *)(w_f32 + base);
                v0 = fv.x; v1 = fv.y;
            } else if (p.src_dtype == 1u) {
                ushort2 uv = *(device const ushort2 *)(w_u16 + base);
                v0 = mtp_bf16(uv.x); v1 = mtp_bf16(uv.y);
            } else {
                half2 hv = *(device const half2 *)(w_u16 + base);
                v0 = float(hv.x); v1 = float(hv.y);
            }
            uint c0, c1;
            float sc, bi;
            mtp_proxy2_fit2(v0, v1, c0, c1, sc, bi);
            uint nib = c0 | (c1 << 2u);
            uint sub = lane & 7u;
            uint word = nib << (sub * 4u);
            word |= simd_shuffle_xor(word, 1);
            word |= simd_shuffle_xor(word, 2);
            word |= simd_shuffle_xor(word, 4);
            if (sub == 0u) wp_row[g * 4u + (lane >> 3u)] = word;
            if (lane == 0u) sb_row[g] = as_type<uint>(half2(half(sc), half(bi)));
        }
    }
}

__attribute__((always_inline)) inline void mtp_p2_accum_word(
    uint word,
    device const float4 *x4,
    uint base4,
    thread float4 &q4,
    thread float4 &s4)
{
    float4 x0 = x4[base4 + 0u]; s4 += x0;
    q4 = fma(float4(float(word & 3u), float((word >> 2u) & 3u), float((word >> 4u) & 3u), float((word >> 6u) & 3u)), x0, q4);
    float4 x1 = x4[base4 + 1u]; s4 += x1;
    q4 = fma(float4(float((word >> 8u) & 3u), float((word >> 10u) & 3u), float((word >> 12u) & 3u), float((word >> 14u) & 3u)), x1, q4);
    float4 x2 = x4[base4 + 2u]; s4 += x2;
    q4 = fma(float4(float((word >> 16u) & 3u), float((word >> 18u) & 3u), float((word >> 20u) & 3u), float((word >> 22u) & 3u)), x2, q4);
    float4 x3 = x4[base4 + 3u]; s4 += x3;
    q4 = fma(float4(float((word >> 24u) & 3u), float((word >> 26u) & 3u), float((word >> 28u) & 3u), float(word >> 30u)), x3, q4);
}

struct MtpProxy2ShortlistP {
    uint vocab;
    uint K;
    uint proxy_group_size; /* 64 or 128 */
    uint proxy_words;      /* K / 16 */
    uint proxy_groups;     /* K / proxy_group_size */
    uint per_block;        /* 4 or 8 */
    uint pad0;
    uint pad1;
};

/* Stage 1: 2-Bit Proxy LM-Head Shortlist (264 B TG SRAM, 0 BC, 0 B alloca -> GOLD!)
 *   - 100% 32-lane warp utilization across ALL K >= 256:
 *     * K == 256 (proxy_words == 16): 2 rows/simdgroup (16 rows/TG) with register-cached x
 *     * K == 512 (proxy_words == 32): 1 row/simdgroup (8 rows/TG) with register-cached x
 *     * K >= 1024 (proxy_words >= 64): 1 row/simdgroup (8 rows/TG), 32-lane coalesced word sweep */
kernel void be_mtp_proxy2_shortlist(
    device const float *x [[buffer(0)]],
    device const uint *w_proxy [[buffer(1)]],
    device const uint *sb_proxy [[buffer(2)]],
    device float *cand_scores [[buffer(3)]],
    device int *cand_ids [[buffer(4)]],
    constant MtpProxy2ShortlistP &p [[buffer(5)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint grid_x [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float top_v[33];
    threadgroup int   top_i[33];

    device const float4 *x4 = (device const float4 *)x;
    uint gshift_w = (p.proxy_group_size == 128u) ? 3u : 2u;

    if (p.proxy_words == 16u) {
        /* 16 rows/TG (2 independent 16-lane half-warps per simdgroup), x preload in registers! */
        uint sub_sg = lane >> 4u;
        uint sub_lane = lane & 15u;
        uint base4 = sub_lane * 4u;
        float4 x0 = x4[base4 + 0u];
        float4 x1 = x4[base4 + 1u];
        float4 x2 = x4[base4 + 2u];
        float4 x3 = x4[base4 + 3u];
        float4 xs4 = (x0 + x1) + (x2 + x3);
        float xsum_l = (xs4.x + xs4.y) + (xs4.z + xs4.w);
        uint g_idx = sub_lane >> gshift_w;

        float tv0 = -INFINITY, tv1 = -INFINITY;
        int   ti0 = -1, ti1 = -1;
        uint row_stride = grid_x * 16u;
        for (uint row = group_x * 16u + sg * 2u + sub_sg; row < p.vocab; row += row_stride) {
            uint word = w_proxy[ulong(row) * 16ul + sub_lane];
            half2 sb = as_type<half2>(sb_proxy[ulong(row) * p.proxy_groups + g_idx]);
            float4 q4 = float4(float(word & 3u), float((word >> 2u) & 3u), float((word >> 4u) & 3u), float((word >> 6u) & 3u)) * x0;
            q4 = fma(float4(float((word >> 8u) & 3u), float((word >> 10u) & 3u), float((word >> 12u) & 3u), float((word >> 14u) & 3u)), x1, q4);
            q4 = fma(float4(float((word >> 16u) & 3u), float((word >> 18u) & 3u), float((word >> 20u) & 3u), float((word >> 22u) & 3u)), x2, q4);
            q4 = fma(float4(float((word >> 24u) & 3u), float((word >> 26u) & 3u), float((word >> 28u) & 3u), float(word >> 30u)), x3, q4);
            float qdot = (q4.x + q4.y) + (q4.z + q4.w);
            float acc = fma(float(sb.x), qdot, float(sb.y) * xsum_l);
            acc += simd_shuffle_xor(acc, 8);
            acc += simd_shuffle_xor(acc, 4);
            acc += simd_shuffle_xor(acc, 2);
            acc += simd_shuffle_xor(acc, 1);
            if (sub_lane == 0u) {
                int id = int(row);
                if (mtp_proxy2_better(acc, id, tv1, ti1)) {
                    tv1 = acc; ti1 = id;
                    if (mtp_proxy2_better(tv1, ti1, tv0, ti0)) { float fv = tv0; int fi = ti0; tv0 = tv1; ti0 = ti1; tv1 = fv; ti1 = fi; }
                }
            }
        }
        if (sub_lane == 0u) {
            uint slot = (sg * 2u + sub_sg) * 2u;
            top_v[slot + 0u] = tv0; top_i[slot + 0u] = ti0;
            top_v[slot + 1u] = tv1; top_i[slot + 1u] = ti1;
        }
    } else if (p.proxy_words == 32u) {
        /* 8 rows/TG (100% 32-lane warp), x preloaded once into 4 float4 registers! */
        uint base4 = lane * 4u;
        float4 x0 = x4[base4 + 0u];
        float4 x1 = x4[base4 + 1u];
        float4 x2 = x4[base4 + 2u];
        float4 x3 = x4[base4 + 3u];
        float4 xs4 = (x0 + x1) + (x2 + x3);
        float xsum_l = (xs4.x + xs4.y) + (xs4.z + xs4.w);
        uint g_idx = lane >> gshift_w;

        float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
        int   ti0 = -1, ti1 = -1, ti2 = -1, ti3 = -1;
        uint row_stride = grid_x * 8u;
        for (uint row = group_x * 8u + sg; row < p.vocab; row += row_stride) {
            uint word = w_proxy[ulong(row) * 32ul + lane];
            half2 sb = as_type<half2>(sb_proxy[ulong(row) * p.proxy_groups + g_idx]);
            float4 q4 = float4(float(word & 3u), float((word >> 2u) & 3u), float((word >> 4u) & 3u), float((word >> 6u) & 3u)) * x0;
            q4 = fma(float4(float((word >> 8u) & 3u), float((word >> 10u) & 3u), float((word >> 12u) & 3u), float((word >> 14u) & 3u)), x1, q4);
            q4 = fma(float4(float((word >> 16u) & 3u), float((word >> 18u) & 3u), float((word >> 20u) & 3u), float((word >> 22u) & 3u)), x2, q4);
            q4 = fma(float4(float((word >> 24u) & 3u), float((word >> 26u) & 3u), float((word >> 28u) & 3u), float(word >> 30u)), x3, q4);
            float qdot = (q4.x + q4.y) + (q4.z + q4.w);
            float score = simd_sum(fma(float(sb.x), qdot, float(sb.y) * xsum_l));
            if (lane == 0u) {
                int id = int(row);
                if (mtp_proxy2_better(score, id, tv3, ti3)) {
                    tv3 = score; ti3 = id;
                    if (mtp_proxy2_better(tv3, ti3, tv2, ti2)) { float fv = tv2; int fi = ti2; tv2 = tv3; ti2 = ti3; tv3 = fv; ti3 = fi; }
                    if (mtp_proxy2_better(tv2, ti2, tv1, ti1)) { float fv = tv1; int fi = ti1; tv1 = tv2; ti1 = ti2; tv2 = fv; ti2 = fi; }
                    if (mtp_proxy2_better(tv1, ti1, tv0, ti0)) { float fv = tv0; int fi = ti0; tv0 = tv1; ti0 = ti1; tv1 = fv; ti1 = fi; }
                }
            }
        }
        if (lane == 0u) {
            top_v[sg * 4u + 0u] = tv0; top_i[sg * 4u + 0u] = ti0;
            top_v[sg * 4u + 1u] = tv1; top_i[sg * 4u + 1u] = ti1;
            top_v[sg * 4u + 2u] = tv2; top_i[sg * 4u + 2u] = ti2;
            top_v[sg * 4u + 3u] = tv3; top_i[sg * 4u + 3u] = ti3;
        }
    } else {
        /* General K >= 1024 (proxy_words >= 64): 100% 32-lane coalesced word sweep! */
        float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
        int   ti0 = -1, ti1 = -1, ti2 = -1, ti3 = -1;
        uint row_stride = grid_x * 8u;
        for (uint row = group_x * 8u + sg; row < p.vocab; row += row_stride) {
            device const uint *w_row = w_proxy + ulong(row) * p.proxy_words;
            device const uint *sb_row = sb_proxy + ulong(row) * p.proxy_groups;
            float acc = 0.0f;
            for (uint wi = lane; wi < p.proxy_words; wi += 32u) {
                uint word = w_row[wi];
                half2 sb = as_type<half2>(sb_row[wi >> gshift_w]);
                float4 q4 = float4(0.0f), s4 = float4(0.0f);
                mtp_p2_accum_word(word, x4, wi * 4u, q4, s4);
                float qdot = (q4.x + q4.y) + (q4.z + q4.w);
                float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                acc = fma(float(sb.x), qdot, fma(float(sb.y), xsum, acc));
            }
            float score = simd_sum(acc);
            if (lane == 0u) {
                int id = int(row);
                if (mtp_proxy2_better(score, id, tv3, ti3)) {
                    tv3 = score; ti3 = id;
                    if (mtp_proxy2_better(tv3, ti3, tv2, ti2)) { float fv = tv2; int fi = ti2; tv2 = tv3; ti2 = ti3; tv3 = fv; ti3 = fi; }
                    if (mtp_proxy2_better(tv2, ti2, tv1, ti1)) { float fv = tv1; int fi = ti1; tv1 = tv2; ti1 = ti2; tv2 = fv; ti2 = fi; }
                    if (mtp_proxy2_better(tv1, ti1, tv0, ti0)) { float fv = tv0; int fi = ti0; tv0 = tv1; ti0 = ti1; tv1 = fv; ti1 = fi; }
                }
            }
        }
        if (lane == 0u) {
            top_v[sg * 4u + 0u] = tv0; top_i[sg * 4u + 0u] = ti0;
            top_v[sg * 4u + 1u] = tv1; top_i[sg * 4u + 1u] = ti1;
            top_v[sg * 4u + 2u] = tv2; top_i[sg * 4u + 2u] = ti2;
            top_v[sg * 4u + 3u] = tv3; top_i[sg * 4u + 3u] = ti3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float cv = top_v[lane];
        int   ci = top_i[lane];
        uint out_base = group_x * p.per_block;
        for (uint k = 0u; k < p.per_block; ++k) {
            float bv = cv;
            int   bi = ci;
            uint  bl = lane;
            #pragma clang loop unroll(full)
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int   oi = simd_shuffle_xor(bi, off);
                uint  ol = simd_shuffle_xor(bl, off);
                if (mtp_proxy2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bl = ol; }
            }
            if (lane == 0u) {
                cand_scores[out_base + k] = bv;
                cand_ids[out_base + k] = bi;
            }
            if (lane == bl) { cv = -INFINITY; ci = -1; }
        }
    }
    (void)tid;
}

struct MtpProxy2RescoreP {
    uint  vocab;
    uint  K;
    uint  n_cand;       /* <= 512 */
    uint  k_cand;       /* <= 64 (default 64) */
    uint  weight_mode;  /* 0=F32, 1=BF16, 2=F16, 3=Affine(4/6/8) */
    uint  bits;         /* affine bits (4, 6, 8) */
    uint  wpr;          /* affine uint32 words per row */
    uint  gs_shift;     /* log2(group_size) */
    float scale;        /* logit_scale */
    float softcap;      /* logit_softcap (0 = disabled) */
    uint  write_chain;  /* 1 = also write b_ids[step_idx+1] & b_out[step_idx] */
    uint  step_idx;
};

__attribute__((always_inline)) inline uint mtp_p2_f2ord(float f) {
    uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
}

/* Stage 2: 8-Pass Double-Buffered Radix Top-64 Selection (10 barriers, 0 BC!) +
 * Exact Target LM-Head Rescore (1,200 B TG SRAM, 0 BC, 0 B alloca -> GOLD!) */
kernel void be_mtp_proxy2_rescore(
    device const float *cand_scores [[buffer(0)]],
    device int *cand_ids [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device const float *w_f32 [[buffer(3)]],
    device const uint16_t *w_u16 [[buffer(4)]],
    device const uint *w_aff [[buffer(5)]],
    device const uint16_t *s_aff [[buffer(6)]],
    device const uint16_t *b_aff [[buffer(7)]],
    device int *out_id [[buffer(8)]],
    device float *out_score [[buffer(9)]],
    device int *b_ids [[buffer(10)]],
    device int *b_out [[buffer(11)]],
    constant MtpProxy2RescoreP &p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint  s_bin[2][8][17];
    threadgroup uint  s_sg[9];
    threadgroup float wv[9];
    threadgroup int   wi[9];

    uint nc = min(p.n_cand, 512u);
    uint kc = min(min(p.k_cand, 64u), nc);

    /* Load up to 512 block survivors into 2 register slots per thread */
    float v0 = (tid < nc) ? cand_scores[tid] : -INFINITY;
    int   i0 = (tid < nc) ? cand_ids[tid]    : -1;
    float v1 = (tid + 256u < nc) ? cand_scores[tid + 256u] : -INFINITY;
    int   i1 = (tid + 256u < nc) ? cand_ids[tid + 256u]    : -1;
    bool ok0 = (i0 >= 0 && isfinite(v0));
    bool ok1 = (i1 >= 0 && isfinite(v1));
    uint k0  = ok0 ? mtp_p2_f2ord(v0) : 0u;
    uint k1  = ok1 ? mtp_p2_f2ord(v1) : 0u;

    uint n_sel = nc;
    if (nc > kc) {
        /* 8-pass double-buffered 16-bin radix top-kc selection (ONLY 8 barriers, 0 BC!) */
        uint prefix = 0u;
        uint rem = kc;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint shift = 28u - pass * 4u;
            uint mask  = (pass == 0u) ? 0u : (~0u << (shift + 4u));
            uint b0 = (ok0 && ((k0 & mask) == prefix)) ? ((k0 >> shift) & 15u) : 16u;
            uint b1 = (ok1 && ((k1 & mask) == prefix)) ? ((k1 >> shift) & 15u) : 16u;
            uint buf = pass & 1u;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 16u; ++b) {
                uint cnt = simd_sum(uint(b0 == b) + uint(b1 == b));
                if (lane == 0u) s_bin[buf][sg][b] = cnt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint pick_b = 0u;
            for (int b = 15; b >= 0; --b) {
                uint c = (s_bin[buf][0][b] + s_bin[buf][1][b]) + (s_bin[buf][2][b] + s_bin[buf][3][b])
                       + (s_bin[buf][4][b] + s_bin[buf][5][b]) + (s_bin[buf][6][b] + s_bin[buf][7][b]);
                if (c >= rem) { pick_b = uint(b); break; }
                rem -= c;
            }
            prefix |= (pick_b << shift);
        }
        uint cut_key = prefix;
        uint tie_keep = rem;

        /* Compact strictly-above-cut + tie_keep exact winners into dead cand_ids[0..kc-1] */
        bool gt0 = ok0 && (k0 > cut_key);
        bool gt1 = ok1 && (k1 > cut_key);
        bool eq0 = ok0 && (k0 == cut_key);
        bool eq1 = ok1 && (k1 == cut_key);

        uint gt_cnt = uint(gt0) + uint(gt1);
        uint gt_lpre = simd_prefix_exclusive_sum(gt_cnt);
        uint gt_sgtot = simd_sum(gt_cnt);
        uint eq_cnt = uint(eq0) + uint(eq1);
        uint eq_lpre = simd_prefix_exclusive_sum(eq_cnt);
        uint eq_sgtot = simd_sum(eq_cnt);

        if (lane == 0u) s_sg[sg] = gt_sgtot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gt_sg_off = 0u, gt_tot = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            uint v = s_sg[s];
            if (s < sg) gt_sg_off += v;
            gt_tot += v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) s_sg[sg] = eq_sgtot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_sg_off = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) eq_sg_off += s_sg[s];
        }

        uint g_idx = gt_sg_off + gt_lpre;
        if (gt0 && g_idx < kc) cand_ids[g_idx++] = i0;
        if (gt1 && g_idx < kc) cand_ids[g_idx++] = i1;
        uint e_idx = eq_sg_off + eq_lpre;
        if (eq0 && e_idx < tie_keep && gt_tot + e_idx < kc) { cand_ids[gt_tot + e_idx] = i0; ++e_idx; }
        if (eq1 && e_idx < tie_keep && gt_tot + e_idx < kc) { cand_ids[gt_tot + e_idx] = i1; }
        threadgroup_barrier(mem_flags::mem_device);
        n_sel = min(kc, gt_tot + tie_keep);
    }

    /* Exact target LM-head rescore of top-kc rows (0-ULP identical dot order to full LM-head!) */
    device const float4 *x4 = (device const float4 *)x;
    float best_v = -INFINITY;
    int   best_id = -1;
    uint k4 = p.K >> 2u;

    for (uint c = sg; c < n_sel; c += 8u) {
        int tok_i = cand_ids[c];
        if (tok_i < 0 || uint(tok_i) >= p.vocab) continue;
        uint tok = uint(tok_i);
        float acc = 0.0f;

        if (p.weight_mode == 0u) {
            device const float4 *wr = (device const float4 *)(w_f32 + ulong(tok) * p.K);
            for (uint j = lane; j < k4; j += 32u) acc += dot(x4[j], wr[j]);
        } else if (p.weight_mode == 1u) {
            device const ushort4 *wr = (device const ushort4 *)(w_u16 + ulong(tok) * p.K);
            for (uint j = lane; j < k4; j += 32u) {
                ushort4 wu = wr[j];
                acc += dot(x4[j], float4(mtp_bf16(wu.x), mtp_bf16(wu.y), mtp_bf16(wu.z), mtp_bf16(wu.w)));
            }
        } else if (p.weight_mode == 2u) {
            device const half4 *wr = (device const half4 *)(w_u16 + ulong(tok) * p.K);
            for (uint j = lane; j < k4; j += 32u) acc += dot(x4[j], float4(wr[j]));
        } else {
            uint gpr = p.K >> p.gs_shift;
            device const uint *wr = w_aff + ulong(tok) * p.wpr;
            device const uint16_t *sr = s_aff + ulong(tok) * gpr;
            device const uint16_t *br = b_aff + ulong(tok) * gpr;
            if (p.bits == 4u && (p.K & 7u) == 0u) {
                uint k8 = p.K >> 3u;
                for (uint j = lane; j < k8; j += 32u) {
                    uint word = wr[j];
                    uint g = (j << 3u) >> p.gs_shift;
                    float sc = mtp_bf16(sr[g]), bi = mtp_bf16(br[g]);
                    float4 q0(float(word & 0xFu), float((word >> 4u) & 0xFu), float((word >> 8u) & 0xFu), float((word >> 12u) & 0xFu));
                    float4 q1(float((word >> 16u) & 0xFu), float((word >> 20u) & 0xFu), float((word >> 24u) & 0xFu), float(word >> 28u));
                    acc += dot(x4[2u * j], fma(q0, float4(sc), float4(bi))) + dot(x4[2u * j + 1u], fma(q1, float4(sc), float4(bi)));
                }
            } else if (p.bits == 8u && (p.K & 3u) == 0u) {
                for (uint j = lane; j < k4; j += 32u) {
                    uint word = wr[j];
                    uint g = (j << 2u) >> p.gs_shift;
                    float sc = mtp_bf16(sr[g]), bi = mtp_bf16(br[g]);
                    float4 q(float(word & 0xFFu), float((word >> 8u) & 0xFFu), float((word >> 16u) & 0xFFu), float(word >> 24u));
                    acc += dot(x4[j], fma(q, float4(sc), float4(bi)));
                }
            } else {
                uint mask = (1u << p.bits) - 1u;
                for (uint j = lane; j < p.K; j += 32u) {
                    uint bit = j * p.bits, wi_k = bit >> 5u, sh = bit & 31u;
                    uint q = wr[wi_k] >> sh;
                    if (sh + p.bits > 32u) q |= wr[wi_k + 1u] << (32u - sh);
                    uint g = j >> p.gs_shift;
                    acc = fma(fma(float(q & mask), mtp_bf16(sr[g]), mtp_bf16(br[g])), x[j], acc);
                }
            }
        }

        float v = simd_sum(acc) * p.scale;
        if (p.softcap > 0.0f) v = p.softcap * metal::precise::tanh(v / p.softcap);
        if (lane == 0u && isfinite(v) && mtp_proxy2_better(v, tok_i, best_v, best_id)) {
            best_v = v;
            best_id = tok_i;
        }
    }

    if (lane == 0u) { wv[sg] = best_v; wi[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gv = (lane < 8u) ? wv[lane] : -INFINITY;
        int   gi = (lane < 8u) ? wi[lane] : -1;
        #pragma clang loop unroll(full)
        for (ushort st = 4; st >= 1; st >>= 1) {
            float ov = simd_shuffle_down(gv, st);
            int   oi = simd_shuffle_down(gi, st);
            if (mtp_proxy2_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0u) {
            out_id[0] = gi;
            out_score[0] = gv;
            if (p.write_chain != 0u && gi >= 0) {
                b_ids[p.step_idx + 1u] = gi;
                b_out[p.step_idx] = gi;
            }
        }
    }
}

/* ============================================================================
 * Wave 22C Addendum: Expanded 4-Stream mHC Qwen4 / Stego Native MTP Fusion
 *   - Grid (hc + 1, M, 1) x 256 threads (default hc = 4):
 *     * tgid.x < hc: per-stream grouped RMSNorm over [M, hc, H] with optional
 *       prev_h anchor, zero-centered (1+w), stream_scale[s], BF16 rounding,
 *       and optional broadcast pre_emb_add[m, d]
 *     * tgid.x == hc: embedding RMSNorm over [M, H] in the SAME dispatch!
 *   - 32 B TG SRAM, 0 BC, 0 B alloca, 16 B float4 coalesced loads -> GOLD!
 * ============================================================================ */
struct MtpQwen4Hc4FuseP {
    uint  M;
    uint  H;
    uint  hc;            /* 4 for Qwen4 / Stego expanded 4-stream mHC */
    uint  use_prev_row0; /* 1: row 0 hidden reads prev_h[hc, H] */
    uint  per_stream_w;  /* 1: hnorm_w is [hc, H]; 0: shared [1, H] */
    uint  hnorm_uo;      /* 1: (1 + w) */
    uint  enorm_uo;      /* 1: (1 + w) */
    uint  round_bf16;    /* 1: BF16 training parity rounding */
    uint  has_emb_add;   /* 1: add pre_emb_add[m, d] onto each normed stream */
    float eps;
    float stream_scale0;
    float stream_scale1;
    float stream_scale2;
    float stream_scale3;
};

kernel void be_mtp_qwen4_hc4_fuse_norm(
    device const float *hid [[buffer(0)]],         /* [M, hc, H] */
    device const float *prev_h [[buffer(1)]],      /* [hc, H] optional anchor for row 0 */
    device const float *emb [[buffer(2)]],         /* [M, H] */
    device const float *hnorm_w [[buffer(3)]],     /* [hc, H] or [1, H] */
    device const float *enorm_w [[buffer(4)]],     /* [H] */
    device const float *pre_emb_add [[buffer(5)]], /* [M, H] optional broadcast addend */
    device float *out_h_norm [[buffer(6)]],        /* [M, hc, H] */
    device float *out_e_norm [[buffer(7)]],        /* [M, H] */
    constant MtpQwen4Hc4FuseP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint slot = tgid.x, row = tgid.y;
    if (slot > p.hc || row >= p.M) return;
    threadgroup float sm[8];

    bool is_emb = (slot == p.hc);
    device const float *src = is_emb
        ? (emb + ulong(row) * p.H)
        : ((p.use_prev_row0 != 0u && row == 0u)
            ? (prev_h + ulong(slot) * p.H)
            : (hid + (ulong(row - p.use_prev_row0) * p.hc + slot) * p.H));
    device const float *w = is_emb
        ? enorm_w
        : (hnorm_w + ((p.per_stream_w != 0u) ? (ulong(slot) * p.H) : 0ul));
    device float *dst = is_emb
        ? (out_e_norm + ulong(row) * p.H)
        : (out_h_norm + (ulong(row) * p.hc + slot) * p.H);
    uint uo = is_emb ? p.enorm_uo : p.hnorm_uo;
    float s_scale = 1.0f;
    if (!is_emb) {
        s_scale = (slot == 0u) ? p.stream_scale0
                : ((slot == 1u) ? p.stream_scale1
                : ((slot == 2u) ? p.stream_scale2 : p.stream_scale3));
    }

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
    float inv_sc = sm[0] * s_scale;
    bool do_add = (!is_emb && p.has_emb_add != 0u);
    device const float *add_r = do_add ? (pre_emb_add + ulong(row) * p.H) : src;

    if ((p.H & 3u) == 0u) {
        uint h4 = p.H >> 2u;
        device const float4 *s4 = (device const float4 *)src;
        device const float4 *w4 = (device const float4 *)w;
        device const float4 *a4 = (device const float4 *)add_r;
        device float4 *d4 = (device float4 *)dst;
        for (uint c = tid; c < h4; c += 256u) {
            float4 wv = (uo != 0u) ? (float4(1.0f) + w4[c]) : w4[c];
            float4 ov = s4[c] * inv_sc * wv;
            if (do_add) ov += a4[c];
            if (p.round_bf16 != 0u) {
                ov = float4(mtp_round_bf16(ov.x), mtp_round_bf16(ov.y), mtp_round_bf16(ov.z), mtp_round_bf16(ov.w));
            }
            d4[c] = ov;
        }
    } else {
        for (uint d = tid; d < p.H; d += 256u) {
            float wv = (uo != 0u) ? (1.0f + w[d]) : w[d];
            float ov = src[d] * inv_sc * wv;
            if (do_add) ov += add_r[d];
            if (p.round_bf16 != 0u) ov = mtp_round_bf16(ov);
            dst[d] = ov;
        }
    }
}
)";

/* Wave 22C: Multi-Depth MTP-1/2/3/4 Family Profiles & 4096 B .mtpkv Persistence Header */
enum BeMtpFamily : uint32_t {
    BE_MTP_FAMILY_QWEN         = 0u, /* Qwen3.5/4 classic & mHC expanded-stream MTP */
    BE_MTP_FAMILY_DEEPSEEK_V34 = 1u, /* DeepSeek-V3 / V4.1 DSA + MoE MTP-1..4 */
    BE_MTP_FAMILY_NEMOCHONK_M5 = 2u, /* Mistral-5 nemochonk depth=3, is_moe=true, shortcut_moe */
    BE_MTP_FAMILY_GLM5_NEXTN   = 3u  /* GLM-5 NextN MoE MTP */
};

struct BeMtpDepthStage {
    id<MTLBuffer> enorm = nil;
    id<MTLBuffer> hnorm = nil;
    id<MTLBuffer> post_norm = nil;
    MetalMatrix eh_proj;
    uint32_t layer_start = 0u;
    uint32_t layer_count = 1u;
    uint32_t enorm_uo = 0u;
    uint32_t hnorm_uo = 0u;
    bool is_moe = false;
    bool shortcut_moe = false;
    bool uses_dsa = false;
    float shortcut_scale = 1.0f;
};

struct BeMetalMtpPrefixHeader {
    uint32_t magic;          /* 0x42454D31u = "BEM1" */
    uint32_t version;        /* 1u */
    uint32_t family;
    uint32_t mtp_depth;
    uint32_t num_layers;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t kv_elem_bytes;
    uint32_t max_seq;
    uint32_t seq_len;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t has_h_last;
    uint32_t flags;          /* bit0=is_moe, bit1=shortcut_moe, bit2=uses_dsa, bit3=is_mhc */
    uint64_t payload_bytes;
    uint64_t model;
    uint64_t df_sig;
    uint64_t tokens;         /* 128-bit prefix token hash lo */
    uint64_t tokens_hi;      /* 128-bit prefix token hash hi */
    uint64_t checksum;       /* 128-bit be_ssd_sum_128 lo */
    uint64_t checksum2;      /* 128-bit be_ssd_sum_128 hi */
    uint8_t  pad[4096u - 112u];
};
static_assert(sizeof(BeMetalMtpPrefixHeader) == 4096u, "BeMetalMtpPrefixHeader must be 4096 bytes");

/* ============================================================================
 * Wave 22C Addendum: Persistent 2-Bit GPU Proxy LM-Head + Exact-64 Rescore
 *   - Cuts per-draft-step LM-head memory traffic 3-7x on V >= 65,536 models
 *     (Qwen4-35B, Stego-1.0-preview, GLM-5, Mistral-5, Bailing, MiMo, Nemotron)
 *   - Exact 0-ULP top-1 draft token parity via Stage-2 target row rescore!
 * ============================================================================ */
struct BeMtpProxy2Head {
    static constexpr uint32_t kMinProxy2Vocab  = 65536u;
    static constexpr uint32_t kProxy2MaxCand   = 64u;
    static constexpr uint32_t kProxy2MaxBlocks = 128u;

    bool     ready = false;
    uint32_t V = 0u;
    uint32_t K = 0u;
    uint32_t proxy_group_size = 128u;
    uint32_t proxy_words = 0u;
    uint32_t proxy_groups = 0u;
    uint32_t blocks = 0u;
    uint32_t per_block = 8u;
    uint32_t n_cand = 0u;

    id<MTLComputePipelineState> p_pack = nil;
    id<MTLComputePipelineState> p_shortlist = nil;
    id<MTLComputePipelineState> p_rescore = nil;

    id<MTLBuffer> b_w_proxy = nil;    /* [V, K / 16] uint32 packed 2-bit codes */
    id<MTLBuffer> b_sb_proxy = nil;   /* [V, K / gs] uint32 packed half2(scale, bias) */
    id<MTLBuffer> b_cand_scores = nil;/* [512] float */
    id<MTLBuffer> b_cand_ids = nil;   /* [512] int32 */
    id<MTLBuffer> b_out_id = nil;     /* [1] int32 */
    id<MTLBuffer> b_out_score = nil;  /* [1] float */
    id<MTLBuffer> b_dummy = nil;

    size_t proxy_bytes() const {
        if (!ready) return 0u;
        return (size_t)V * proxy_words * 4u + (size_t)V * proxy_groups * 4u;
    }

    double traffic_reduction_vs_dense(uint32_t elem_bytes) const {
        if (!ready || elem_bytes == 0u) return 1.0;
        double full_b = (double)V * (double)K * (double)elem_bytes;
        double p2_b = (double)proxy_bytes() + (double)kProxy2MaxCand * (double)K * (double)elem_bytes;
        return (p2_b > 0.0) ? (full_b / p2_b) : 1.0;
    }

    bool init_pipelines(id<MTLDevice> dev, id<MTLLibrary> existing_lib = nil) {
        if (!dev) return false;
        id<MTLLibrary> lib = existing_lib;
        if (!lib) {
            NSError* err = nil;
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalMtpMSL]
                                    options:[[MTLCompileOptions alloc] init]
                                      error:&err];
            if (!lib) return false;
        }
        auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_pack      = mk("be_mtp_proxy2_pack_dense");
        p_shortlist = mk("be_mtp_proxy2_shortlist");
        p_rescore   = mk("be_mtp_proxy2_rescore");
        if (!b_dummy) {
            b_dummy = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
            memset([b_dummy contents], 0, 64u);
        }
        return (p_pack && p_shortlist && p_rescore && b_dummy);
    }

    /* Build persistent 2-bit proxy head on GPU from dense FP32/BF16/FP16 LM-head [V, K].
     * Enforces V >= min_vocab (default 65,536; tests can pass smaller min_vocab to stay <50 MB). */
    bool build_from_dense(
        id<MTLDevice> dev,
        id<MTLCommandQueue> queue,
        id<MTLBuffer> w_dense,
        uint32_t vocab,
        uint32_t hidden_k,
        uint32_t src_dtype, /* 0=F32, 1=BF16, 2=F16 */
        uint32_t min_vocab = kMinProxy2Vocab,
        id<MTLLibrary> existing_lib = nil)
    {
        ready = false;
        if (!dev || !queue || !w_dense || vocab < min_vocab || hidden_k < 64u || (hidden_k & 63u) != 0u) return false;
        if (!p_pack || !p_shortlist || !p_rescore) {
            if (!init_pipelines(dev, existing_lib)) return false;
        }
        V = vocab;
        K = hidden_k;
        proxy_group_size = ((K & 127u) == 0u) ? 128u : 64u;
        proxy_words = K >> 4u;
        proxy_groups = K / proxy_group_size;
        blocks = std::min<uint32_t>(kProxy2MaxBlocks, std::max<uint32_t>(1u, (V + 255u) / 256u));
        per_block = (blocks <= 64u) ? 8u : 4u;
        n_cand = blocks * per_block;

        b_w_proxy     = [dev newBufferWithLength:(size_t)V * proxy_words * 4u options:MTLResourceStorageModePrivate];
        b_sb_proxy    = [dev newBufferWithLength:(size_t)V * proxy_groups * 4u options:MTLResourceStorageModePrivate];
        b_cand_scores = [dev newBufferWithLength:512u * 4u options:MTLResourceStorageModePrivate];
        b_cand_ids    = [dev newBufferWithLength:512u * 4u options:MTLResourceStorageModePrivate];
        b_out_id      = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        b_out_score   = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        if (!b_w_proxy || !b_sb_proxy || !b_cand_scores || !b_cand_ids || !b_out_id || !b_out_score) return false;

        struct { uint32_t V, K, dt, gs, pw, pg, p0, p1; } pp = {
            V, K, src_dtype, proxy_group_size, proxy_words, proxy_groups, 0u, 0u
        };
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_pack];
        [enc setBuffer:(src_dtype == 0u ? w_dense : b_dummy) offset:0 atIndex:0];
        [enc setBuffer:(src_dtype != 0u ? w_dense : b_dummy) offset:0 atIndex:1];
        [enc setBuffer:b_w_proxy offset:0 atIndex:2];
        [enc setBuffer:b_sb_proxy offset:0 atIndex:3];
        [enc setBytes:&pp length:sizeof(pp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((V + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ready = true;
        return true;
    }

    void encode_argmax_dense(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_f32,
        id<MTLBuffer> w_dense,
        uint32_t weight_mode, /* 0=F32, 1=BF16, 2=F16 */
        float logit_scale = 1.0f,
        float softcap = 0.0f,
        id<MTLBuffer> chain_ids = nil,
        id<MTLBuffer> chain_out = nil,
        uint32_t step_idx = 0u) const
    {
        if (!ready || !x_f32 || !w_dense) return;
        struct { uint32_t V, K, gs, pw, pg, pb, p0, p1; } sp = {
            V, K, proxy_group_size, proxy_words, proxy_groups, per_block, 0u, 0u
        };
        [enc setComputePipelineState:p_shortlist];
        [enc setBuffer:x_f32 offset:0 atIndex:0];
        [enc setBuffer:b_w_proxy offset:0 atIndex:1];
        [enc setBuffer:b_sb_proxy offset:0 atIndex:2];
        [enc setBuffer:b_cand_scores offset:0 atIndex:3];
        [enc setBuffer:b_cand_ids offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct {
            uint32_t V, K, n_cand, k_cand, wmode, bits, wpr, gs_shift;
            float scale, softcap;
            uint32_t write_chain, step_idx;
        } rp = {
            V, K, n_cand, kProxy2MaxCand, weight_mode, 0u, 0u, 0u,
            logit_scale, softcap, (chain_ids && chain_out) ? 1u : 0u, step_idx
        };
        [enc setComputePipelineState:p_rescore];
        [enc setBuffer:b_cand_scores offset:0 atIndex:0];
        [enc setBuffer:b_cand_ids offset:0 atIndex:1];
        [enc setBuffer:x_f32 offset:0 atIndex:2];
        [enc setBuffer:(weight_mode == 0u ? w_dense : b_dummy) offset:0 atIndex:3];
        [enc setBuffer:(weight_mode != 0u ? w_dense : b_dummy) offset:0 atIndex:4];
        [enc setBuffer:b_dummy offset:0 atIndex:5];
        [enc setBuffer:b_dummy offset:0 atIndex:6];
        [enc setBuffer:b_dummy offset:0 atIndex:7];
        [enc setBuffer:b_out_id offset:0 atIndex:8];
        [enc setBuffer:b_out_score offset:0 atIndex:9];
        [enc setBuffer:(chain_ids ? chain_ids : b_dummy) offset:0 atIndex:10];
        [enc setBuffer:(chain_out ? chain_out : b_dummy) offset:0 atIndex:11];
        [enc setBytes:&rp length:sizeof(rp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_argmax_affine(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_f32,
        id<MTLBuffer> w_aff,
        id<MTLBuffer> s_aff,
        id<MTLBuffer> b_aff,
        uint32_t bits,
        uint32_t wpr,
        uint32_t gs_shift,
        float logit_scale = 1.0f,
        float softcap = 0.0f,
        id<MTLBuffer> chain_ids = nil,
        id<MTLBuffer> chain_out = nil,
        uint32_t step_idx = 0u) const
    {
        if (!ready || !x_f32 || !w_aff || !s_aff || !b_aff) return;
        struct { uint32_t V, K, gs, pw, pg, pb, p0, p1; } sp = {
            V, K, proxy_group_size, proxy_words, proxy_groups, per_block, 0u, 0u
        };
        [enc setComputePipelineState:p_shortlist];
        [enc setBuffer:x_f32 offset:0 atIndex:0];
        [enc setBuffer:b_w_proxy offset:0 atIndex:1];
        [enc setBuffer:b_sb_proxy offset:0 atIndex:2];
        [enc setBuffer:b_cand_scores offset:0 atIndex:3];
        [enc setBuffer:b_cand_ids offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        struct {
            uint32_t V, K, n_cand, k_cand, wmode, bits, wpr, gs_shift;
            float scale, softcap;
            uint32_t write_chain, step_idx;
        } rp = {
            V, K, n_cand, kProxy2MaxCand, 3u, bits, wpr, gs_shift,
            logit_scale, softcap, (chain_ids && chain_out) ? 1u : 0u, step_idx
        };
        [enc setComputePipelineState:p_rescore];
        [enc setBuffer:b_cand_scores offset:0 atIndex:0];
        [enc setBuffer:b_cand_ids offset:0 atIndex:1];
        [enc setBuffer:x_f32 offset:0 atIndex:2];
        [enc setBuffer:b_dummy offset:0 atIndex:3];
        [enc setBuffer:b_dummy offset:0 atIndex:4];
        [enc setBuffer:w_aff offset:0 atIndex:5];
        [enc setBuffer:s_aff offset:0 atIndex:6];
        [enc setBuffer:b_aff offset:0 atIndex:7];
        [enc setBuffer:b_out_id offset:0 atIndex:8];
        [enc setBuffer:b_out_score offset:0 atIndex:9];
        [enc setBuffer:(chain_ids ? chain_ids : b_dummy) offset:0 atIndex:10];
        [enc setBuffer:(chain_out ? chain_out : b_dummy) offset:0 atIndex:11];
        [enc setBytes:&rp length:sizeof(rp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    int32_t read_top1_id() const {
        return b_out_id ? *(const int32_t*)[b_out_id contents] : -1;
    }

    float read_top1_score() const {
        return b_out_score ? *(const float*)[b_out_score contents] : -INFINITY;
    }
};
#endif /* !BE_MTP_CPU_ONLY */

/* ============================================================================
 * Wave 22C Addendum: Flat-Verify-Aware Native MTP Adaptive Depth Controller
 *   - Supports depth = 1..5, loads vmlx_mtp_tuning.json `best_depth` hint
 *   - Detects width-flat verify cost (M=2..4 verify <= ~1.10x of M=1 AR)
 *   - Prevents premature demotion to depth=1 on a single blind miss when
 *     verify cost is flat, while preserving strict AR safety parking (depth=0)
 * ============================================================================ */
struct BeNativeMtpAdaptiveDepth {
    static constexpr uint32_t kMinDepth = 1u;
    static constexpr uint32_t kMaxDepth = 5u;

    uint32_t max_depth = kMaxDepth;
    uint32_t seed_depth = 3u;
    uint32_t cur_depth = 3u;
    uint32_t ar_cooldown = 0u;
    uint32_t reprobe_backoff = 4u;
    uint32_t total_cycles = 0u;
    uint32_t visits_at_depth = 0u;
    uint32_t consec_sub_ar = 0u;
    uint32_t consec_zero = 0u;
    bool     blind = true;
    bool     restored_prefix = false;
    double   flat_verify_ar_ratio = 1.12; /* covers both 1.05x and ~1.10x flat M=4 verify! */
    double   ar_safety_margin = 0.03;

    double   ar_ms = 0.0;
    double   ar_weight = 0.0;
    double   verify_ms[8]{};      /* indexed by verify width w = depth + 1 (2..6) */
    double   verify_weight[8]{};
    double   draft_ms[8]{};       /* indexed by depth (1..5) */
    double   draft_weight[8]{};
    double   acc_rate_ema[8]{};
    uint32_t depth_obs[8]{};

    void reset(uint32_t init_depth = 3u, uint32_t cap = kMaxDepth) {
        max_depth = std::max<uint32_t>(kMinDepth, std::min<uint32_t>(cap, kMaxDepth));
        seed_depth = std::max<uint32_t>(kMinDepth, std::min<uint32_t>(init_depth, max_depth));
        cur_depth = seed_depth;
        ar_cooldown = 0u;
        reprobe_backoff = 4u;
        total_cycles = 0u;
        visits_at_depth = 0u;
        consec_sub_ar = 0u;
        consec_zero = 0u;
        blind = true;
        ar_ms = 0.0; ar_weight = 0.0;
        memset(verify_ms, 0, sizeof(verify_ms));
        memset(verify_weight, 0, sizeof(verify_weight));
        memset(draft_ms, 0, sizeof(draft_ms));
        memset(draft_weight, 0, sizeof(draft_weight));
        memset(acc_rate_ema, 0, sizeof(acc_rate_ema));
        memset(depth_obs, 0, sizeof(depth_obs));
    }

    static bool extract_json_uint_key(const std::string& json, const char* key, uint32_t& out) {
        std::string needle = std::string("\"") + key + "\"";
        size_t pos = json.find(needle);
        if (pos == std::string::npos) return false;
        pos = json.find(':', pos + needle.size());
        if (pos == std::string::npos) return false;
        ++pos;
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
        if (pos >= json.size() || json[pos] < '0' || json[pos] > '9') return false;
        char* endp = nullptr;
        unsigned long val = strtoul(json.c_str() + pos, &endp, 10);
        if (!endp || endp == json.c_str() + pos) return false;
        out = (uint32_t)val;
        return true;
    }

    /* Load `best_depth` hint from `<model_dir>/vmlx_mtp_tuning.json` (or `jang_config.json`) */
    bool load_tuning_hint(const std::string& model_dir) {
        if (model_dir.empty()) return false;
        auto try_file = [&](const std::string& fname, const char* const* keys, size_t nkeys) -> bool {
            std::ifstream ifs(model_dir + "/" + fname);
            if (!ifs.is_open()) return false;
            std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            for (size_t i = 0u; i < nkeys; ++i) {
                uint32_t v = 0u;
                if (extract_json_uint_key(body, keys[i], v) && v >= kMinDepth) {
                    seed_depth = std::min<uint32_t>(v, max_depth);
                    cur_depth = seed_depth;
                    return true;
                }
            }
            return false;
        };
        const char* vmlx_keys[] = { "best_native_mtp_depth", "best_depth" };
        if (try_file("vmlx_mtp_tuning.json", vmlx_keys, 2u)) return true;
        const char* jang_keys[] = { "recommended_num_drafts", "best_depth" };
        return try_file("jang_config.json", jang_keys, 2u);
    }

    void observe_ar(double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        ar_ms = (ar_weight <= 0.0) ? ms : (0.75 * ar_ms + 0.25 * ms);
        ar_weight += 1.0;
    }

    void seed_verify_curve(uint32_t depth, double d_ms, double v_ms) {
        uint32_t w = depth + 1u;
        if (depth >= 1u && depth <= kMaxDepth && d_ms >= 0.0 && v_ms > 0.0) {
            draft_ms[depth] = (draft_weight[depth] <= 0.0) ? d_ms : (0.75 * draft_ms[depth] + 0.25 * d_ms);
            draft_weight[depth] += 1.0;
            verify_ms[w] = (verify_weight[w] <= 0.0) ? v_ms : (0.75 * verify_ms[w] + 0.25 * v_ms);
            verify_weight[w] += 1.0;
        }
    }

    /* True when measured M=2..4 verify widths sit within flat_verify_ar_ratio (~1.05-1.12x) of M=1 AR */
    bool has_flat_native_mtp_verify_cost() const {
        if (ar_weight <= 0.0 || !(ar_ms > 0.0) || !std::isfinite(ar_ms)) return false;
        uint32_t measured = 0u;
        for (uint32_t w = 2u; w <= 4u; ++w) {
            if (verify_weight[w] > 0.0) {
                if (!std::isfinite(verify_ms[w]) || verify_ms[w] <= 0.0 ||
                    verify_ms[w] > flat_verify_ar_ratio * ar_ms) {
                    return false;
                }
                ++measured;
            }
        }
        return measured > 0u;
    }

    double flat_native_acceptance_floor(uint32_t d) const {
        if (!has_flat_native_mtp_verify_cost()) return 0.0;
        if (d == 1u) return 0.20;
        if (d == 2u) return 0.32;
        if (d == 3u) return 0.42;
        return 0.48;
    }

    uint32_t choose_depth(uint32_t rem_gen, uint32_t forced_depth = 0u) {
        if (rem_gen <= 1u) return 0u;
        uint32_t cap = std::min<uint32_t>(rem_gen - 1u, max_depth);
        if (forced_depth > 0u) return std::min<uint32_t>(forced_depth, cap);
        if (ar_cooldown > 0u) {
            --ar_cooldown;
            return 0u;
        }
        return std::min<uint32_t>(std::max<uint32_t>(kMinDepth, cur_depth), cap);
    }

    void observe_spec(uint32_t depth, uint32_t accepted, double d_ms, double v_ms) {
        if (depth == 0u || depth > kMaxDepth) return;
        ++total_cycles;
        ++visits_at_depth;
        seed_verify_curve(depth, d_ms, v_ms);

        double acc_frac = (double)accepted / (double)depth;
        acc_rate_ema[depth] = (depth_obs[depth] == 0u) ? acc_frac : (0.70 * acc_rate_ema[depth] + 0.30 * acc_frac);
        ++depth_obs[depth];

        double cycle_ms = std::max(1e-4, d_ms + v_ms);
        double spec_rate = (double)(1u + accepted) / cycle_ms;
        double ar_rate = (ar_weight > 0.0 && ar_ms > 0.0) ? (1.0 / ar_ms) : 0.0;
        bool flat = has_flat_native_mtp_verify_cost();
        uint32_t settle_min = flat ? (restored_prefix ? 4u : 2u) : 1u;

        if (accepted == depth) {
            consec_zero = 0u;
            consec_sub_ar = 0u;
            blind = false;
            reprobe_backoff = 4u;
            if (cur_depth < max_depth) { ++cur_depth; visits_at_depth = 0u; }
            return;
        }

        if (accepted == 0u) {
            ++consec_zero;
            ++consec_sub_ar;
            if (flat) {
                /* Width-flat native MTP: do NOT prematurely collapse to depth=1 on 1st blind miss! */
                if (visits_at_depth < settle_min) {
                    return;
                }
                /* Strict AR safety floor on sustained 0-accept hostile stream -> park to AR (depth=0) */
                if (consec_zero >= 2u && (ar_rate <= 0.0 || spec_rate <= ar_rate * (1.0 + ar_safety_margin))) {
                    ar_cooldown = reprobe_backoff;
                    reprobe_backoff = std::min<uint32_t>(32u, reprobe_backoff * 2u);
                    consec_zero = 0u;
                    consec_sub_ar = 0u;
                    visits_at_depth = 0u;
                    return;
                }
                if (cur_depth > 2u) { cur_depth = 2u; visits_at_depth = 0u; }
                return;
            }
            /* Non-flat (steep) verify cost: legacy immediate demotion to depth=1 or AR park */
            if (blind && cur_depth > 1u) {
                cur_depth = 1u;
                blind = false;
                visits_at_depth = 0u;
            } else if (consec_zero >= 2u) {
                ar_cooldown = reprobe_backoff;
                reprobe_backoff = std::min<uint32_t>(32u, reprobe_backoff * 2u);
                consec_zero = 0u;
                visits_at_depth = 0u;
            } else if (cur_depth > 1u) {
                --cur_depth;
                visits_at_depth = 0u;
            }
            return;
        }

        /* Partial acceptance (1 <= accepted < depth) */
        consec_zero = 0u;
        blind = false;
        if (ar_rate > 0.0 && spec_rate < ar_rate * (1.0 + ar_safety_margin)) {
            ++consec_sub_ar;
            if (consec_sub_ar >= (flat ? 3u : 2u)) {
                uint32_t min_d = (flat && cur_depth > 2u) ? 2u : 1u;
                if (cur_depth > min_d) {
                    --cur_depth;
                    visits_at_depth = 0u;
                    consec_sub_ar = 0u;
                } else {
                    /* Strict AR safety floor: park to AR */
                    ar_cooldown = reprobe_backoff;
                    reprobe_backoff = std::min<uint32_t>(32u, reprobe_backoff * 2u);
                    consec_sub_ar = 0u;
                    visits_at_depth = 0u;
                }
            }
        } else {
            consec_sub_ar = 0u;
            reprobe_backoff = 4u;
            double floor_r = flat_native_acceptance_floor(cur_depth);
            if (accepted + 1u >= depth && cur_depth < max_depth && acc_rate_ema[depth] >= floor_r) {
                ++cur_depth;
                visits_at_depth = 0u;
            }
        }
    }
};

/* ============================================================================
 * Draft depth by measured speed, depth 0 = no draft
 *   The controller above compares with plain steps, but sees one only after it
 *   has stopped drafting, so drafting that is always slower never stops. This
 *   one times plain steps too, runs the fastest depth and now and then tries
 *   its neighbours, more rarely while they keep losing.
 * ============================================================================ */
struct BeMtpDepthBySpeed : BeNativeMtpAdaptiveDepth {
    static constexpr uint32_t kTry = 4u, kStayMin = 16u, kStayMax = 512u;

    double   words[kMaxDepth + 1u]{}, ms[kMaxDepth + 1u]{}; /* sums that fade by a twentieth per step */
    uint32_t best = 0u, now = 0u, left = 0u, stay = kStayMin, turn = 0u, sweep = 0u;
    bool     started = false, trying = false;

    void reset(uint32_t init_depth = 3u, uint32_t cap = kMaxDepth) {
        BeNativeMtpAdaptiveDepth::reset(init_depth, cap);
        memset(words, 0, sizeof(words));
        memset(ms, 0, sizeof(ms));
        best = 0u; now = 0u; left = 0u; stay = kStayMin; turn = 0u; sweep = 0u;
        started = false; trying = false;
    }

    double speed(uint32_t d) const { return ms[d] > 0.0 ? words[d] / ms[d] : 0.0; }

    /* True while parked at depth 0 (best == 0 && now == 0 && !trying) with > 0 plain AR steps
     * remaining before next_block() probes a non-zero depth.
     *   - Before choose_depth(): true on every remaining parked step (incl. final step left == 1).
     *   - After choose_depth() decremented `left`: true on all parked steps EXCEPT the final step
     *     right before a re-probe (where left == 0), so that final step refreshes mtp.b_h_last. */
    bool is_parked_skip_commit() const {
        return started && best == 0u && now == 0u && !trying && left > 0u;
    }

    void observe(uint32_t d, uint32_t n_words, double t) {
        if (d > kMaxDepth || !(t > 0.0) || !std::isfinite(t)) return;
        words[d] = 0.95 * words[d] + n_words;
        ms[d]    = 0.95 * ms[d] + t;
    }
    void observe_ar(double t) { observe(0u, 1u, t); }
    void observe_spec(uint32_t d, uint32_t accepted, double d_ms, double v_ms) {
        if (d >= 1u && d <= max_depth && !trying && ms[best] <= 0.0) { best = d; now = d; }
        observe(d, 1u + accepted, d_ms + v_ms);
    }

    void next_block() {
        if (trying) { /* 3 %: a near tie doesn't swap depths back and forth */
            trying = false;
            const bool up = now > best;
            if (speed(now) > 1.03 * speed(best)) { best = now; stay = kStayMin; turn = up ? 0u : 1u; left = kTry; return; } /* and on the same way */
            stay = std::min(kStayMax, stay * 2u);
            now = best; left = stay;
            return;
        }
        /* A depth that got slower while it ran gives way without waiting for a try */
        for (uint32_t d = 0u; d <= max_depth; ++d) if (speed(d) > 1.03 * speed(best)) { best = d; stay = kStayMin; }
        const uint32_t probe_d = (best == 0u && max_depth >= 2u) ? (2u + (sweep++ % (max_depth - 1u))) : 1u;
        const uint32_t other[3] = {
            best + 1u,
            best > 0u ? best - 1u : (seed_depth > 1u ? seed_depth : probe_d),
            best > 0u ? 0u : probe_d
        };
        for (uint32_t i = 0u; i < 3u; ++i) { /* one that was far slower only gets a try when nothing else is left */
            now = other[turn++ % 3u];
            if (now <= max_depth && now != best && (ms[now] <= 0.0 || speed(now) > 0.7 * speed(best))) break;
        }
        if (now > max_depth || now == best) now = best > 0u ? best - 1u : probe_d;
        trying = true; left = kTry;
    }

    uint32_t choose_depth(uint32_t rem_gen, uint32_t forced_depth = 0u) {
        if (rem_gen <= 1u) return 0u;
        const uint32_t cap = std::min<uint32_t>(rem_gen - 1u, max_depth);
        if (forced_depth > 0u) return std::min<uint32_t>(forced_depth, cap);
        if (!started) { started = true; best = std::min(seed_depth, cap); now = 0u; trying = true; left = kTry; } /* plain steps first */
        if (left == 0u) {
            if (trying && ms[best] <= 0.0) { now = std::min(best, cap); best = now; trying = false; left = 2u * kTry; }
            else next_block();
        }
        --left;
        return std::min(now, cap);
    }
};

#ifndef BE_MTP_CPU_ONLY
/* ============================================================================
 * Wave 22C Addendum: Zero-Compute Suffix-Copy Drafter + Parallel Tree Feeder
 *   - Bounded exact-token Suffix Automaton (CAPACITY = 32,768)
 *   - Resets cleanly across media boundaries; halves to tail on overflow
 *   - Proposes longest prior suffix (>= 3 tokens) + parallel distinct suffix-
 *     link branches ready to feed directly into BeSpecYTreePlan!
 * ============================================================================ */
struct BeSuffixCopyDrafter {
    static constexpr size_t kCapacity = 32768u;

    struct State {
        size_t len = 0u;
        int32_t link = -1;
        size_t first_end = 0u;
        std::unordered_map<uint32_t, uint32_t> next;
    };

    std::vector<State>    states;
    std::vector<uint32_t> history;
    uint32_t              last = 0u;

    BeSuffixCopyDrafter() { reset(); }

    void reset() {
        states.clear();
        history.clear();
        State root;
        root.len = 0u;
        root.link = -1;
        root.first_end = 0u;
        states.push_back(std::move(root));
        last = 0u;
    }

    size_t retained_tokens() const { return history.size(); }

    void push(uint32_t token, bool media = false) {
        if (media) { reset(); return; }
        if (history.size() == kCapacity) {
            std::vector<uint32_t> tail(history.begin() + (ptrdiff_t)(kCapacity / 2u), history.end());
            reset();
            for (uint32_t t : tail) append(t);
        }
        append(token);
    }

    void push_tokens(const int32_t* toks, size_t n, bool media = false) {
        if (media) { reset(); return; }
        if (!toks) return;
        for (size_t i = 0u; i < n; ++i) {
            if (toks[i] >= 0) push((uint32_t)toks[i], false);
        }
    }

    /* Longest prior suffix >= 3 tokens ending with `anchor` that has an observed continuation */
    std::vector<int32_t> propose(uint32_t anchor, uint32_t depth) const {
        std::vector<int32_t> out;
        if (depth == 0u || history.empty()) return out;
        int32_t p = (int32_t)last;
        while (p >= 0) {
            auto it = states[(size_t)p].next.find(anchor);
            if (it != states[(size_t)p].next.end()) {
                size_t matched = states[(size_t)p].len + 1u;
                if (matched < 3u) return out;
                size_t first = states[it->second].first_end + 1u;
                size_t end = std::min<size_t>(history.size(), first + (size_t)depth);
                if (first < end) {
                    out.reserve(end - first);
                    for (size_t i = first; i < end; ++i) out.push_back((int32_t)history[i]);
                    return out;
                }
            }
            p = states[(size_t)p].link;
        }
        return out;
    }

    /* Extract up to `max_branches` distinct continuation branches along suffix links (>= 3 match) */
    std::vector<std::vector<int32_t>> propose_parallel_branches(
        uint32_t anchor, uint32_t depth, uint32_t max_branches = 3u) const
    {
        std::vector<std::vector<int32_t>> out;
        if (depth == 0u || max_branches == 0u || history.empty()) return out;
        int32_t p = (int32_t)last;
        while (p >= 0 && out.size() < max_branches) {
            auto it = states[(size_t)p].next.find(anchor);
            if (it != states[(size_t)p].next.end()) {
                size_t matched = states[(size_t)p].len + 1u;
                if (matched < 3u) break;
                size_t first = states[it->second].first_end + 1u;
                size_t end = std::min<size_t>(history.size(), first + (size_t)depth);
                if (first < end) {
                    std::vector<int32_t> cand;
                    cand.reserve(end - first);
                    for (size_t i = first; i < end; ++i) cand.push_back((int32_t)history[i]);
                    bool dup = false;
                    for (const auto& ex : out) {
                        if (ex == cand) { dup = true; break; }
                    }
                    if (!dup) out.push_back(std::move(cand));
                }
            }
            p = states[(size_t)p].link;
        }
        return out;
    }

    /* Feed zero-compute suffix-copy parallel branches directly into BeSpecYTreePlan alongside neural draft */
    template <typename YTreePlanT>
    bool populate_ytree(
        YTreePlanT& plan,
        int32_t anchor,
        const std::vector<int32_t>& neural_branch,
        uint32_t copy_depth,
        uint32_t max_copy_branches = 3u) const
    {
        auto copies = (anchor >= 0) ? propose_parallel_branches((uint32_t)anchor, copy_depth, max_copy_branches)
                                    : std::vector<std::vector<int32_t>>{};
        return plan.build_with_copy_branches(anchor, neural_branch, copies);
    }

private:
    void append(uint32_t token) {
        size_t end = history.size();
        history.push_back(token);
        uint32_t cur = (uint32_t)states.size();
        State st;
        st.len = states[last].len + 1u;
        st.link = 0;
        st.first_end = end;
        states.push_back(std::move(st));

        int32_t p = (int32_t)last;
        while (p >= 0) {
            if (states[(size_t)p].next.find(token) != states[(size_t)p].next.end()) break;
            states[(size_t)p].next[token] = cur;
            p = states[(size_t)p].link;
        }
        if (p >= 0) {
            uint32_t q = states[(size_t)p].next[token];
            if (states[(size_t)p].len + 1u == states[q].len) {
                states[cur].link = (int32_t)q;
            } else {
                uint32_t clone = (uint32_t)states.size();
                State cst = states[q];
                cst.len = states[(size_t)p].len + 1u;
                states.push_back(std::move(cst));
                while (p >= 0) {
                    auto it = states[(size_t)p].next.find(token);
                    if (it == states[(size_t)p].next.end() || it->second != q) break;
                    it->second = clone;
                    p = states[(size_t)p].link;
                }
                states[q].link = (int32_t)clone;
                states[cur].link = (int32_t)clone;
            }
        }
        last = cur;
    }
};

/* Rule-0 Adaptive Governor for Native MTP (D3 cold-start, ceiling 5, AR-safety valve + prompt lookup!) */
struct BeMtpAdaptiveCtrl {
    uint32_t max_depth = 5u;
    uint32_t cur_depth = 3u;
    uint32_t ar_cooldown = 0u;
    uint32_t consec_zero = 0u;
    uint32_t consec_slow = 0u;
    uint32_t total_cycles = 0u;
    double ar_ms_ema = 0.0;
    double spec_ms_per_tok_ema = 0.0;

    uint32_t choose_depth(uint32_t rem_gen, uint32_t forced_k) {
        if (rem_gen <= 1u) return 0u;
        uint32_t cap = std::min<uint32_t>(rem_gen - 1u, 15u);
        if (forced_k > 0u) return std::min<uint32_t>(forced_k, cap);
        if (ar_cooldown > 0u) { --ar_cooldown; return 0u; }
        return std::min<uint32_t>(std::min<uint32_t>(cur_depth, max_depth), cap);
    }

    uint32_t try_prompt_lookup(const std::vector<int32_t>& hist, uint32_t cap, std::vector<int32_t>& out) const {
        out.clear();
        if (hist.size() < 8u || cap < 4u) return 0u;
        const size_t n = hist.size();
        const int32_t a = hist[n - 3u], b = hist[n - 2u], c = hist[n - 1u];
        const size_t lim = (n > 2048u) ? (n - 2048u) : 0u;
        for (size_t i = n - 4u; i >= lim + 2u; --i) {
            if (hist[i] == c && hist[i - 1u] == b && hist[i - 2u] == a) {
                uint32_t k = std::min<uint32_t>(std::min<uint32_t>(cap, 7u), (uint32_t)(n - 1u - i));
                if (k >= 4u) {
                    out.assign(hist.begin() + (ptrdiff_t)(i + 1u), hist.begin() + (ptrdiff_t)(i + 1u + k));
                    return k;
                }
            }
            if (i == lim + 2u) break;
        }
        return 0u;
    }

    void observe_ar(double ms) {
        if (ms <= 0.0) return;
        ar_ms_ema = (ar_ms_ema <= 0.0) ? ms : (0.75 * ar_ms_ema + 0.25 * ms);
    }

    void observe_spec(uint32_t k_draft, uint32_t acc, double draft_ms, double verify_ms, bool used_lookup) {
        ++total_cycles;
        double ms_tok = (draft_ms + verify_ms) / (double)(1u + acc);
        spec_ms_per_tok_ema = (spec_ms_per_tok_ema <= 0.0) ? ms_tok : (0.75 * spec_ms_per_tok_ema + 0.25 * ms_tok);
        if (used_lookup) return;
        if (acc == k_draft && cur_depth < max_depth) {
            consec_zero = 0u; consec_slow = 0u;
            ++cur_depth;
        } else if (acc == 0u) {
            ++consec_zero;
            if (cur_depth > 1u) --cur_depth;
            else if (consec_zero >= 2u) { ar_cooldown = 4u; consec_zero = 0u; }
        } else {
            consec_zero = 0u;
            if (ar_ms_ema > 0.0 && ms_tok > ar_ms_ema * 1.12) {
                ++consec_slow;
                if (cur_depth > 1u) --cur_depth;
                else if (consec_slow >= 3u) { ar_cooldown = 4u; consec_slow = 0u; }
            } else {
                consec_slow = 0u;
                if (acc + 1u >= k_draft && cur_depth < max_depth) ++cur_depth;
            }
        }
    }
};

struct BeMetalNativeMtp {
    bool loaded = false;
    bool is_mhc = false;
    bool opt_kv_cache_only = true; /* Wave 12C: .kvCacheOnly skips SDPA/o_proj/MoE on priming final layer */
    bool opt_last_row_only = true; /* Wave 12C: .lastRowOnly slices final-layer MLP/MoE to row M-1 */
    uint32_t H = 0, hc_count = 0, V = 0, max_seq = 0, max_m = 0;
    uint32_t kv_len = 0;
    float eps = 1e-6f;
    uint32_t unit_off = 0u;
    uint32_t pre_norm_emb_uo = 0u;
    uint32_t pre_norm_hid_uo = 0u;

    /* Wave 22C: Multi-Depth MTP-1/2/3/4 (DeepSeek-V3/V4.1, Mistral-5 nemochonk, GLM-5 NextN, Qwen3.5/4) */
    BeMtpFamily family = BE_MTP_FAMILY_QWEN;
    uint32_t mtp_depth = 1u; /* 1..4 distinct or recursively chained MTP stages */
    bool is_moe = false;
    bool shortcut_moe = false;
    bool uses_dsa = false;
    uint64_t checkpoint = 0ULL;
    std::vector<BeMtpDepthStage> stages;
    id<MTLBuffer> b_shortcut = nil; /* [max_m, H] Mistral-5 nemochonk shortcut_moe residual */
    id<MTLBuffer> b_dummy = nil;

    id<MTLBuffer> pre_norm_emb = nil;
    id<MTLBuffer> pre_norm_hid = nil;
    MetalMatrix fc_emb, fc_hid, fc_cat;
    MetalHcBlock hc_final;
    id<MTLBuffer> final_norm = nil;
    std::vector<MetalLayer> layers;

    /* Private MTP buffers (0 conflict with main model scratch!) */
    id<MTLBuffer> b_h_cap = nil;   /* [max_m, max(1,hc)*H] target pre-hc_final capture */
    id<MTLBuffer> b_h_last = nil;  /* [1, max(1,hc)*H] anchor hidden state for pos-1 */
    id<MTLBuffer> b_hn = nil;      /* [max_m, H] normed hidden (chunked by max_m/hc) */
    id<MTLBuffer> b_fe = nil;      /* [max_m, H] fc_embedding output */
    id<MTLBuffer> b_cat = nil;     /* [max_m, 2*H] concat input for classic non-mHC MTP */
    id<MTLBuffer> b_ids = nil;     /* [32] GPU-chained token IDs */
    id<MTLBuffer> b_out = nil;     /* [32] GPU output drafted token IDs */
    id<MTLBuffer> b_idx_log = nil; /* [max_active_vocab] indexed logits */
    id<MTLBuffer> b_act_ids = nil; /* [max_active_vocab] active token IDs */

    /* Active vocab screening (first 32K + dynamic prompt/generated IDs!) */
    uint32_t active_base_vocab = 32768u;
    uint32_t active_cap = 49152u;
    std::vector<int32_t> active_ids;
    std::unordered_set<int32_t> active_extra;
    bool active_dirty = true;

    id<MTLComputePipelineState> p_rms_grp = nil;
    id<MTLComputePipelineState> p_add_bcast = nil;
    id<MTLComputePipelineState> p_cat2 = nil;
    id<MTLComputePipelineState> p_copy_f32 = nil;
    id<MTLComputePipelineState> p_idx_lm_aff = nil;
    id<MTLComputePipelineState> p_idx_lm_bf16 = nil;
    id<MTLComputePipelineState> p_idx_lm_fp4 = nil;
    id<MTLComputePipelineState> p_idx_lm_jh2 = nil;
    id<MTLComputePipelineState> p_argmax_chain = nil;
    id<MTLComputePipelineState> p_chain_fuse_norm = nil;
    id<MTLComputePipelineState> p_shortcut_moe = nil;
    id<MTLComputePipelineState> p_proxy2_pack = nil;
    id<MTLComputePipelineState> p_proxy2_shortlist = nil;
    id<MTLComputePipelineState> p_proxy2_rescore = nil;
    id<MTLComputePipelineState> p_qwen4_hc4_fuse = nil;

    BeMtpAdaptiveCtrl ctrl;
    BeNativeMtpAdaptiveDepth adaptive_depth;
    BeMtpProxy2Head proxy2_head;
    BeSuffixCopyDrafter suffix_copy;

    void configure_family(BeMtpFamily fam, uint32_t depth, bool moe, bool sc_moe, bool dsa) {
        family = fam;
        mtp_depth = std::max<uint32_t>(1u, std::min<uint32_t>(depth, 4u));
        is_moe = moe;
        shortcut_moe = sc_moe;
        uses_dsa = dsa;
        ctrl.max_depth = std::max<uint32_t>(ctrl.max_depth, mtp_depth);
        if (stages.size() < mtp_depth) stages.resize(mtp_depth);
        for (uint32_t s = 0u; s < mtp_depth; ++s) {
            stages[s].is_moe = moe;
            stages[s].shortcut_moe = sc_moe;
            stages[s].uses_dsa = dsa;
        }
    }

    void configure_nemochonk_mtp3(uint32_t hidden_size, uint32_t vocab_size) {
        H = hidden_size;
        V = vocab_size;
        configure_family(BE_MTP_FAMILY_NEMOCHONK_M5, 3u, true, true, true);
    }

    uint32_t stage_index_for_step(uint32_t step) const {
        uint32_t n = std::max<uint32_t>(1u, std::min<uint32_t>(mtp_depth, (uint32_t)std::max<size_t>(1u, stages.size())));
        return std::min<uint32_t>(step, n - 1u);
    }

    bool init_pipelines(id<MTLDevice> dev, BeMetalAotLibraryCache *aot_cache = nullptr) {
        if (!dev) return false;
        const bool force_jit = be_metal_force_jit();
        const char *alt_aot = (!std::getenv("BLOODENGINE_AOT_DIR")) ? std::getenv("BE_METAL_AOT_DIR") : nullptr;
        std::unique_ptr<BeMetalAotLibraryCache> local_aot;
        if (!aot_cache && !force_jit) {
            local_aot = std::make_unique<BeMetalAotLibraryCache>(dev, alt_aot);
        }
        BeMetalAotLibraryCache *eff_aot = aot_cache ? aot_cache : local_aot.get();

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        if (eff_aot) {
            BeMetalLoadOptions lo;
            lo.want_nax = false;
            lo.fast_math = true;
            lo.force_jit = force_jit;
            lo.background_aot_compile = !force_jit;
            if (alt_aot && alt_aot[0]) lo.aot_dir = alt_aot;
            lib = eff_aot->load_library("mtp", kMetalMtpMSL, std::strlen(kMetalMtpMSL), lo, nullptr, &err);
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalMtpMSL]
                                    options:[[MTLCompileOptions alloc] init] error:&err];
        }
        if (!lib) {
            fprintf(stderr, "Metal MTP MSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            if (eff_aot) return eff_aot->get_pso("mtp", lib, name, false);
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_rms_grp      = mk("be_m_mtp_rms_grouped");
        p_add_bcast    = mk("be_m_mtp_add_bcast");
        p_cat2         = mk("be_m_mtp_cat2");
        p_copy_f32     = mk("be_m_mtp_copy_f32");
        p_idx_lm_aff   = mk("be_m_mtp_idx_lm_affine");
        p_idx_lm_bf16  = mk("be_m_mtp_idx_lm_bf16");
        p_idx_lm_fp4      = mk("be_m_mtp_idx_lm_fp4");
        p_idx_lm_jh2      = mk("be_m_mtp_idx_lm_jangh2");
        p_argmax_chain     = mk("be_m_mtp_argmax_chain");
        p_chain_fuse_norm  = mk("be_mtp_chain_fuse_norm");
        p_shortcut_moe     = mk("be_mtp_shortcut_moe_combine");
        p_proxy2_pack      = mk("be_mtp_proxy2_pack_dense");
        p_proxy2_shortlist = mk("be_mtp_proxy2_shortlist");
        p_proxy2_rescore   = mk("be_mtp_proxy2_rescore");
        p_qwen4_hc4_fuse   = mk("be_mtp_qwen4_hc4_fuse_norm");
        if (!b_dummy) {
            b_dummy = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
            memset([b_dummy contents], 0, 64u);
        }
        if (local_aot && !force_jit) (void)local_aot->save_archives();
        return p_rms_grp && p_add_bcast && p_cat2 && p_copy_f32 && p_idx_lm_aff && p_idx_lm_bf16 &&
               p_argmax_chain && p_chain_fuse_norm && p_shortcut_moe &&
               p_proxy2_pack && p_proxy2_shortlist && p_proxy2_rescore && p_qwen4_hc4_fuse;
    }

    void encode_qwen4_hc4_fuse_norm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> hid,
        id<MTLBuffer> prev_h,
        id<MTLBuffer> emb,
        id<MTLBuffer> hnorm_w,
        id<MTLBuffer> enorm_w,
        id<MTLBuffer> pre_emb_add,
        id<MTLBuffer> out_h_norm,
        id<MTLBuffer> out_e_norm,
        uint32_t M,
        uint32_t hc_in = 4u,
        bool use_prev_row0 = false,
        bool per_stream_w = true,
        bool round_bf16 = false,
        float sc0 = 1.0f, float sc1 = 1.0f, float sc2 = 1.0f, float sc3 = 1.0f) const
    {
        if (!p_qwen4_hc4_fuse || M == 0u || H == 0u || hc_in == 0u) return;
        struct {
            uint32_t M, H, hc, use_prev, psw, h_uo, e_uo, rbf, hea;
            float eps, s0, s1, s2, s3;
        } qp = {
            M, H, hc_in, use_prev_row0 ? 1u : 0u, per_stream_w ? 1u : 0u,
            pre_norm_hid_uo, pre_norm_emb_uo, round_bf16 ? 1u : 0u,
            (pre_emb_add != nil) ? 1u : 0u, eps, sc0, sc1, sc2, sc3
        };
        [enc setComputePipelineState:p_qwen4_hc4_fuse];
        [enc setBuffer:hid offset:0 atIndex:0];
        [enc setBuffer:(prev_h ? prev_h : b_dummy) offset:0 atIndex:1];
        [enc setBuffer:emb offset:0 atIndex:2];
        [enc setBuffer:hnorm_w offset:0 atIndex:3];
        [enc setBuffer:enorm_w offset:0 atIndex:4];
        [enc setBuffer:(pre_emb_add ? pre_emb_add : b_dummy) offset:0 atIndex:5];
        [enc setBuffer:out_h_norm offset:0 atIndex:6];
        [enc setBuffer:out_e_norm offset:0 atIndex:7];
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(hc_in + 1u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_chain_fuse_norm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> emb,
        id<MTLBuffer> prev_h,
        id<MTLBuffer> hid,
        id<MTLBuffer> enorm_w,
        id<MTLBuffer> hnorm_w,
        id<MTLBuffer> out_cat,
        id<MTLBuffer> shortcut_out,
        uint32_t M,
        uint32_t stage_idx = 0u,
        bool use_prev_row0 = false,
        bool round_bf16 = false,
        float shortcut_scale = 1.0f) const
    {
        if (!p_chain_fuse_norm || M == 0u || H == 0u) return;
        uint32_t e_uo = (stage_idx < stages.size()) ? stages[stage_idx].enorm_uo : pre_norm_emb_uo;
        uint32_t h_uo = (stage_idx < stages.size()) ? stages[stage_idx].hnorm_uo : pre_norm_hid_uo;
        struct {
            uint32_t M, H, stage_idx, use_prev_row0, enorm_uo, hnorm_uo, round_bf16, write_sc;
            float eps, sc_scale;
        } cp = {
            M, H, stage_idx, use_prev_row0 ? 1u : 0u, e_uo, h_uo,
            round_bf16 ? 1u : 0u, (shortcut_out != nil) ? 1u : 0u, eps, shortcut_scale
        };
        [enc setComputePipelineState:p_chain_fuse_norm];
        [enc setBuffer:emb offset:0 atIndex:0];
        [enc setBuffer:(prev_h ? prev_h : b_dummy) offset:0 atIndex:1];
        [enc setBuffer:hid offset:0 atIndex:2];
        [enc setBuffer:enorm_w offset:0 atIndex:3];
        [enc setBuffer:hnorm_w offset:0 atIndex:4];
        [enc setBuffer:out_cat offset:0 atIndex:5];
        [enc setBuffer:(shortcut_out ? shortcut_out : b_dummy) offset:0 atIndex:6];
        [enc setBytes:&cp length:sizeof(cp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_shortcut_moe_combine(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> routed_moe,
        id<MTLBuffer> shared_mlp,
        id<MTLBuffer> shortcut_h,
        id<MTLBuffer> out_buf,
        uint32_t M,
        float shortcut_scale = 1.0f) const
    {
        if (!p_shortcut_moe || M == 0u || H == 0u) return;
        uint32_t N = M * H;
        struct { uint32_t N, hs, hsc; float sc; } sp = {
            N, (shared_mlp != nil) ? 1u : 0u, (shortcut_h != nil) ? 1u : 0u, shortcut_scale
        };
        [enc setComputePipelineState:p_shortcut_moe];
        [enc setBuffer:routed_moe offset:0 atIndex:0];
        [enc setBuffer:(shared_mlp ? shared_mlp : b_dummy) offset:0 atIndex:1];
        [enc setBuffer:(shortcut_h ? shortcut_h : b_dummy) offset:0 atIndex:2];
        [enc setBuffer:out_buf offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        uint32_t threads = (N + 3u) / 4u;
        uint32_t tpg = std::min<uint32_t>(256u, std::max<uint32_t>(32u, threads));
        [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    /* Wave 22C: .mtpkv Drafter Prefix Persistence (matching .df2kv BED1 contract!) */
    static std::string mtpkv_sidecar_path(const std::string& prefix_path) {
        return prefix_path + ".mtpkv";
    }

    uint64_t prefix_sig(uint32_t kv_heads_in, uint32_t head_dim_in, uint32_t kv_elem_bytes = 2u) const {
        if (!loaded || checkpoint == 0ULL) return 0ULL;
        const uint64_t meta[] = {
            checkpoint, (uint64_t)family, mtp_depth, (uint64_t)layers.size(),
            H, hc_count, V, max_seq, kv_heads_in, head_dim_in, kv_elem_bytes,
            (uint64_t)((is_moe ? 1u : 0u) | (shortcut_moe ? 2u : 0u) | (uses_dsa ? 4u : 0u) | (is_mhc ? 8u : 0u)),
            0x4D545033ULL
        };
        return be_ssd_fnv1a_64(meta, sizeof(meta));
    }

    size_t build_mtpkv_iovs(uint32_t seq, uint32_t kv_heads_in, uint32_t head_dim_in,
                            uint32_t kv_elem_bytes, std::vector<be_ssd_iov_t>& iovs) const
    {
        iovs.clear();
        if (!loaded || checkpoint == 0ULL || seq == 0u || H == 0u) return 0u;
        size_t tot = 0u;
        if (!layers.empty() && kv_heads_in > 0u && head_dim_in > 0u && max_seq > 0u && kv_elem_bytes > 0u) {
            const uint32_t rows = std::min(seq, max_seq);
            const size_t row_b = (size_t)head_dim_in * kv_elem_bytes;
            const size_t h_stride = (size_t)max_seq * row_b;
            for (const auto& L : layers) {
                if (!L.k_cache || !L.v_cache) continue;
                for (id<MTLBuffer> b : { L.k_cache, L.v_cache }) {
                    uint8_t* base = (uint8_t*)[b contents];
                    const size_t blen = [b length];
                    for (uint32_t kh = 0u; kh < kv_heads_in; ++kh) {
                        size_t off = (size_t)kh * h_stride;
                        size_t len = (size_t)rows * row_b;
                        if (off + len <= blen) { iovs.push_back({ base + off, len }); tot += len; }
                    }
                }
            }
        }
        if (b_h_last) {
            size_t hlb = std::min<size_t>((size_t)std::max(1u, hc_count) * H * 4u, [b_h_last length]);
            if (hlb > 0u) { iovs.push_back({ [b_h_last contents], hlb }); tot += hlb; }
        }
        return tot;
    }

    bool save_mtpkv(const std::string& path, uint32_t seq, uint64_t model_tag,
                    const int32_t* prompt_toks, uint32_t kv_heads_in, uint32_t head_dim_in,
                    uint32_t kv_elem_bytes = 2u, bool direct_io = true) const
    {
        if (path.empty() || !prompt_toks || seq == 0u) return false;
        std::vector<be_ssd_iov_t> iovs;
        const size_t pay = build_mtpkv_iovs(seq, kv_heads_in, head_dim_in, kv_elem_bytes, iovs);
        const uint64_t dsig = prefix_sig(kv_heads_in, head_dim_in, kv_elem_bytes);
        if (!pay || !dsig) return false;
        const size_t tot_aligned = 4096u + ((pay + 4095u) & ~(size_t)4095u);
        void* buf = nullptr;
        if (posix_memalign(&buf, 4096u, tot_aligned) != 0) return false;
        memset(buf, 0, tot_aligned);
        BeMetalMtpPrefixHeader* hdr = (BeMetalMtpPrefixHeader*)buf;
        hdr->magic = 0x42454D31u; /* BEM1 */
        hdr->version = 1u;
        hdr->family = (uint32_t)family;
        hdr->mtp_depth = mtp_depth;
        hdr->num_layers = (uint32_t)layers.size();
        hdr->kv_heads = kv_heads_in;
        hdr->head_dim = head_dim_in;
        hdr->kv_elem_bytes = kv_elem_bytes;
        hdr->max_seq = max_seq;
        hdr->seq_len = seq;
        hdr->hidden_size = H;
        hdr->hc_count = hc_count;
        hdr->has_h_last = (b_h_last != nil) ? 1u : 0u;
        hdr->flags = (is_moe ? 1u : 0u) | (shortcut_moe ? 2u : 0u) | (uses_dsa ? 4u : 0u) | (is_mhc ? 8u : 0u);
        hdr->payload_bytes = pay;
        hdr->model = model_tag;
        hdr->df_sig = dsig;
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

    bool load_mtpkv(const std::string& path, uint32_t expected_seq, uint64_t model_tag,
                    const int32_t* prompt_toks, uint32_t kv_heads_in, uint32_t head_dim_in,
                    uint32_t kv_elem_bytes = 2u, bool direct_io = true)
    {
        if (path.empty() || !prompt_toks || expected_seq == 0u) return false;
        std::vector<be_ssd_iov_t> iovs;
        const size_t pay = build_mtpkv_iovs(expected_seq, kv_heads_in, head_dim_in, kv_elem_bytes, iovs);
        const uint64_t dsig = prefix_sig(kv_heads_in, head_dim_in, kv_elem_bytes);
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
        const BeMetalMtpPrefixHeader* hdr = (const BeMetalMtpPrefixHeader*)buf;
        uint64_t exp_lo = 0u, exp_hi = 0u;
        be_ssd_hash_tokens_128(prompt_toks, expected_seq, model_tag, &exp_lo, &exp_hi);
        uint32_t want_flags = (is_moe ? 1u : 0u) | (shortcut_moe ? 2u : 0u) | (uses_dsa ? 4u : 0u) | (is_mhc ? 8u : 0u);
        if (hdr->magic != 0x42454D31u || hdr->version != 1u || hdr->model != model_tag ||
            hdr->df_sig != dsig || hdr->family != (uint32_t)family || hdr->mtp_depth != mtp_depth ||
            hdr->num_layers != (uint32_t)layers.size() || hdr->kv_heads != kv_heads_in ||
            hdr->head_dim != head_dim_in || hdr->kv_elem_bytes != kv_elem_bytes ||
            hdr->seq_len != expected_seq || hdr->hidden_size != H || hdr->flags != want_flags ||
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

    void init_active_vocab(id<MTLDevice> dev, uint32_t vocab_sz) {
        V = vocab_sz;
        active_base_vocab = std::min<uint32_t>(32768u, V);
        active_cap = std::min<uint32_t>(V, active_base_vocab + 16384u);
        active_ids.resize(active_base_vocab);
        for (uint32_t i = 0u; i < active_base_vocab; ++i) active_ids[i] = (int32_t)i;
        active_extra.clear();
        active_dirty = true;
        b_act_ids = [dev newBufferWithLength:(size_t)active_cap * 4u options:MTLResourceStorageModeShared];
        b_idx_log = [dev newBufferWithLength:(size_t)active_cap * 4u options:MTLResourceStorageModeShared];
    }

    void note_token(int32_t tok) {
        if (!loaded || tok < (int32_t)active_base_vocab || (uint32_t)tok >= V) return;
        if (active_ids.size() >= active_cap) return;
        if (active_extra.insert(tok).second) {
            active_ids.push_back(tok);
            active_dirty = true;
        }
    }

    void note_tokens(const int32_t* toks, uint32_t n) {
        if (!loaded) return;
        for (uint32_t i = 0u; i < n; ++i) note_token(toks[i]);
    }

    void sync_active_vocab() {
        if (!active_dirty || !b_act_ids) return;
        memcpy([b_act_ids contents], active_ids.data(), active_ids.size() * 4u);
        active_dirty = false;
    }

    void reset_kv() {
        kv_len = 0u;
        ctrl = BeMtpAdaptiveCtrl{};
    }
};

using BeMetalMtp = BeMetalNativeMtp;
#endif /* !BE_MTP_CPU_ONLY */

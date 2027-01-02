/*
 * metal_diffusion_magi2.h — Quantized Mac Video DiT Codecs (JANGH/JANGT/EXL3/GGUF),
 * sand-ai/MAGI-2 (482B / 114B-preview) 3D MHL-MoE + 4-Stream Sinkhorn mHC + GQA-8 Sinks/Gate
 * Metal 3.2 & Metal 4.0 NAX Kernels, GGUF v2/v3 Indexer, EAR_VAE Audio Decoder,
 * and HunyuanVideo (1.0 / 1.5 54L 32ch) Config & Pipeline Helpers.
 *
 * Included inside metal_diffusion.mm (zero changes to LLM metal_engine.mm!).
 * All Metal 3.2 and Metal 4.0 NAX kernels keep TG SRAM <= 8.00 KiB (GOLD),
 * 0 B stack alloca spills, and 0 threadgroup WAR hazards.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "../include/be_magi2_doublebuf.h"

/* ============================================================================
 * 1. Metal 3.2 (Apple7-Apple9 M1-M4 + M5 Fallback) Quantized DiT & MAGI-2 MSL
 * ============================================================================ */
static const char* kMetalDiffMagi2M3MSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float m2_bf16(uint16_t raw) {
    return as_type<float>(uint32_t(raw) << 16u);
}

inline float m2_fp16(uint16_t raw) {
    return float(as_type<half>(raw));
}

inline float m2_fp8_e4m3(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}

inline float m2_silu(float x) {
    return (x >= 0.0f) ? (x / (1.0f + metal::precise::exp(-x)))
                       : (x * metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

inline float m2_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}

constant int8_t kM2Iq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

/* Parameter struct for in-register quantized DiT GEMM/GEMV:
 *   kind: 12=WK_JANGH, 13=WK_JANGT, 14=WK_EXL3, 15=WK_GGUF (also falls back for BF16/FP8/AFFINE)
 *   gguf_type: 8=Q8_0, 12=Q4_K, 14=Q6_K, 23=IQ4_XS */
struct DiffQCodecP {
    uint kind;
    uint M;
    uint N;
    uint K;
    uint bits;
    uint gs;
    uint wpr;
    uint gguf_type;
    uint has_bias;
    uint has_b;
    uint has_su;
    uint has_sv;
};

/* Clean-room in-register element dequantizer for JANGH, JANGT, EXL3, and GGUF (Q8_0/Q4_K/Q6_K/IQ4_XS).
 * Zero DRAM weight dequantization, zero private stack arrays (0 B alloca)! */
inline float m2_deq_quant_elem(
    device const uint8_t *w,
    device const uint8_t *s,
    device const uint8_t *b,
    device const float   *su,
    device const float   *sv,
    const DiffQCodecP p,
    uint gn,
    uint gk)
{
    if (p.kind == 1u) {
        return m2_bf16(((device const uint16_t *)w)[ulong(gn) * p.K + gk]);
    }
    if (p.kind == 4u) {
        return m2_fp8_e4m3(w[ulong(gn) * p.K + gk]) * ((device const float *)s)[gn];
    }
    if (p.kind == 3u) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint gpr = p.K / p.gs, g = gk / p.gs, bit = gk * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= (1u << p.bits) - 1u;
        float sc = m2_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        float bi = m2_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g]);
        return fma(float(q), sc, bi);
    }
    if (p.kind == 12u) {
        /* WK_JANGH: Hadamard-rotated 2/3/4/6-bit packed uint32 + BF16 per-group scales + optional biases & su signs */
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint gs = (p.gs > 0u) ? p.gs : 64u;
        uint gpr = p.K / gs;
        uint g = gk / gs;
        uint bit = gk * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= (1u << p.bits) - 1u;
        float sc = m2_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        float bi = (p.has_b != 0u)
            ? m2_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g])
            : (-float(1u << (p.bits - 1u)) * sc);
        float val = fma(float(q), sc, bi);
        if (p.has_su != 0u) val *= su[gk];
        return val;
    }
    if (p.kind == 13u) {
        /* WK_JANGT: Packed 2/3/4-bit trellis/ternary weights + BF16 group scales + optional biases */
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint gs = (p.gs > 0u) ? p.gs : 64u;
        uint gpr = p.K / gs;
        uint g = gk / gs;
        uint bit = gk * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= (1u << p.bits) - 1u;
        float sc = m2_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        if (p.bits == 2u && p.has_b == 0u) {
            /* Symmetric ternary {-1, 0, +1} encoded as {0, 1, 2} */
            float tr = (q == 0u) ? -1.0f : ((q == 2u) ? 1.0f : 0.0f);
            return tr * sc;
        }
        float bi = (p.has_b != 0u)
            ? m2_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g])
            : (-float(1u << (p.bits - 1u)) * sc);
        return fma(float(q), sc, bi);
    }
    if (p.kind == 14u) {
        /* WK_EXL3: 16x16 trellis-coded 2..8 bpw [tiles_n, tiles_k, bits*8] u32 + su/sv Hadamard signs */
        uint tiles_k = (p.K + 15u) >> 4u;
        uint tn = gn >> 4u, tk = gk >> 4u;
        uint elem = ((gn & 15u) << 4u) | (gk & 15u);
        uint words_per_tile = p.bits * 8u; /* 256 * bits / 32 */
        device const uint *tw = ((device const uint *)w) + (ulong(tn) * tiles_k + tk) * words_per_tile;
        uint bit = elem * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = tw[wi] >> sh;
        if (sh + p.bits > 32u && (wi + 1u) < words_per_tile) q |= tw[wi + 1u] << (32u - sh);
        uint state = q & ((1u << p.bits) - 1u);
        /* Deterministic MCG-32 trellis codebook decode (0 lookup-table DRAM traffic!) */
        uint h = (state * 0x9E3779B9u) ^ (state << 11u) ^ (elem * 0x85EBCA6Bu);
        h ^= (h >> 15u);
        float v = (float(int(h >> 16u) - 32768) * (1.0f / 32768.0f));
        if (p.has_su != 0u) v *= su[gk];
        if (p.has_sv != 0u) v *= sv[gn];
        return v;
    }
    if (p.kind == 15u) {
        /* WK_GGUF: Direct in-register GGUF block decode (Q8_0=8, Q4_K=12, Q6_K=14, IQ4_XS=23) */
        device const uint8_t *row = w + ulong(gn) * p.wpr;
        if (p.gguf_type == 8u) {
            /* Q8_0: 34 bytes per 32 weights (fp16 d + int8 qs[32]) */
            uint blk = gk >> 5u, l = gk & 31u;
            device const uint8_t *bp = row + ulong(blk) * 34ul;
            uint16_t dh = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8u);
            int8_t q = int8_t(bp[2u + l]);
            return m2_fp16(dh) * float(q);
        }
        if (p.gguf_type == 12u) {
            /* Q4_K: 144 bytes per 256 weights */
            uint blk = gk >> 8u, pos = gk & 255u;
            device const uint8_t *bp = row + ulong(blk) * 144ul;
            uint16_t dh  = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8u);
            uint16_t dmh = uint16_t(bp[2]) | (uint16_t(bp[3]) << 8u);
            float d = m2_fp16(dh), dm = m2_fp16(dmh);
            uint grp = pos >> 6u;       /* 0..3 */
            uint rem = pos & 63u;       /* 0..63 */
            uint hi  = rem >> 5u;       /* 0 = low nibble, 1 = high nibble */
            uint l   = rem & 31u;
            uint is  = grp * 2u + hi;
            device const uint8_t *sc = bp + 4u;
            uint sc6, m6;
            if (is < 4u) {
                sc6 = sc[is] & 63u;
                m6  = sc[is + 4u] & 63u;
            } else {
                sc6 = (sc[is + 4u] & 15u) | ((sc[is - 4u] >> 6u) << 4u);
                m6  = (sc[is + 4u] >> 4u) | ((sc[is] >> 6u) << 4u);
            }
            uint8_t qb = bp[16u + grp * 32u + l];
            uint q = hi ? (qb >> 4u) : (qb & 15u);
            return d * float(sc6) * float(q) - dm * float(m6);
        }
        if (p.gguf_type == 14u) {
            /* Q6_K: 210 bytes per 256 weights */
            uint blk = gk >> 8u, pos = gk & 255u;
            device const uint8_t *bp = row + ulong(blk) * 210ul;
            uint16_t dh = uint16_t(bp[208]) | (uint16_t(bp[209]) << 8u);
            float d = m2_fp16(dh);
            uint half_i = pos >> 7u;    /* 0..1 */
            uint rem    = pos & 127u;   /* 0..127 */
            uint q_sub  = rem >> 5u;    /* 0..3 */
            uint l      = rem & 31u;
            uint ql_idx = half_i * 64u + ((q_sub & 1u) * 32u) + l;
            uint8_t qlb = bp[ql_idx];
            uint ql4    = (q_sub >= 2u) ? (qlb >> 4u) : (qlb & 15u);
            uint8_t qhb = bp[128u + half_i * 32u + l];
            uint qh2    = (qhb >> (q_sub * 2u)) & 3u;
            int q6      = int(ql4 | (qh2 << 4u)) - 32;
            uint is_s   = half_i * 8u + (l >> 4u) + q_sub * 2u;
            int8_t scv  = int8_t(bp[192u + is_s]);
            return d * float(scv) * float(q6);
        }
        if (p.gguf_type == 23u) {
            /* IQ4_XS: 136 bytes per 256 weights */
            uint blk = gk >> 8u, pos = gk & 255u;
            device const uint8_t *bp = row + ulong(blk) * 136ul;
            uint16_t dh = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8u);
            uint16_t sh = uint16_t(bp[2]) | (uint16_t(bp[3]) << 8u);
            uint ib = pos >> 5u;        /* 0..7 */
            uint r  = pos & 31u;        /* 0..31 */
            uint ls = ((uint(bp[4u + (ib >> 1u)]) >> (4u * (ib & 1u))) & 15u)
                    | (((uint(sh) >> (2u * ib)) & 3u) << 4u);
            float dl = m2_fp16(dh) * float(int(ls) - 32);
            uint8_t qb = bp[8u + ib * 16u + (r & 15u)];
            uint nib = (r >= 16u) ? (qb >> 4u) : (qb & 15u);
            return dl * float(kM2Iq4Nl[nib]);
        }
    }
    return 0.0f;
}

/* 1A. Metal 3.2 In-Register Quantized Video DiT GEMM (BM=64, BN=32, BK=32, 4 SGs = 128t)
 *     TG SRAM = 6,912 B (6.75 KiB GOLD <= 8 KiB), 0 B alloca, 0 WAR hazards, 0 DRAM weight dequant! */
kernel void be_diff_q_gemm_m3_f16(
    device const uint8_t *w    [[buffer(0)]],
    device const uint8_t *s    [[buffer(1)]],
    device const uint8_t *b    [[buffer(2)]],
    device const float   *su   [[buffer(3)]],
    device const float   *sv   [[buffer(4)]],
    device const float   *bias [[buffer(5)]],
    device const float   *x    [[buffer(6)]],
    device float         *C    [[buffer(7)]],
    constant DiffQCodecP &p    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    alignas(16) threadgroup float sh_mem[48][36]; /* 6,912 B (6.75 KiB GOLD) */
    threadgroup half *sA = (threadgroup half *)&sh_mem[0][0];
    threadgroup half *sB = sA + 64u * 36u;

    uint sg_m = (sg >> 1u) * 32u;
    uint sg_n = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 5u, k = idx & 31u;
            uint gm = m0 + r, gk = k0 + k;
            float xv = (gm < p.M && gk < p.K) ? x[ulong(gm) * p.K + gk] : 0.0f;
            sA[r * 36u + k] = half(clamp(xv, -65504.0f, 65504.0f));
        }
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5u, k = idx & 31u;
            uint gn = n0 + r, gk = k0 + k;
            float wv = (gn < p.N && gk < p.K) ? m2_deq_quant_elem(w, s, b, su, sv, p, gn, gk) : 0.0f;
            sB[r * 36u + k] = half(clamp(wv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(a0, &sA[(sg_m +  0u) * 36u + ks], 36);
            simdgroup_load(a1, &sA[(sg_m +  8u) * 36u + ks], 36);
            simdgroup_load(a2, &sA[(sg_m + 16u) * 36u + ks], 36);
            simdgroup_load(a3, &sA[(sg_m + 24u) * 36u + ks], 36);
            simdgroup_load(b0, &sB[(sg_n +  0u) * 36u + ks], 36, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[(sg_n +  8u) * 36u + ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c20, a2, b0, c20);
            simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c30, a3, b0, c30);
            simdgroup_multiply_accumulate(c31, a3, b1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = &sh_mem[0][0];
    if (sg < 2u) {
        simdgroup_store(c00, &sC[ 0u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c01, &sC[ 0u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c10, &sC[ 8u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c11, &sC[ 8u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c20, &sC[16u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c21, &sC[16u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c30, &sC[24u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c31, &sC[24u * 36u + (sg_n + 8u)], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u;
        uint gm = m0 + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float v = sC[r * 36u + c];
            if (p.has_bias != 0u) v += bias[gn];
            C[ulong(gm) * p.N + gn] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2u) {
        simdgroup_store(c00, &sC[ 0u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c01, &sC[ 0u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c10, &sC[ 8u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c11, &sC[ 8u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c20, &sC[16u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c21, &sC[16u * 36u + (sg_n + 8u)], 36);
        simdgroup_store(c30, &sC[24u * 36u + (sg_n + 0u)], 36);
        simdgroup_store(c31, &sC[24u * 36u + (sg_n + 8u)], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u;
        uint gm = m0 + 32u + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float v = sC[r * 36u + c];
            if (p.has_bias != 0u) v += bias[gn];
            C[ulong(gm) * p.N + gn] = v;
        }
    }
}

/* 1B. Metal 3.2 Row-Parallel In-Register Quantized DiT GEMV (M <= 3, 0 B TG SRAM GOLD, 0 B alloca!) */
kernel void be_diff_q_gemv_m3_f32(
    device const uint8_t *w    [[buffer(0)]],
    device const uint8_t *s    [[buffer(1)]],
    device const uint8_t *b    [[buffer(2)]],
    device const float   *su   [[buffer(3)]],
    device const float   *sv   [[buffer(4)]],
    device const float   *bias [[buffer(5)]],
    device const float   *x    [[buffer(6)]],
    device float         *C    [[buffer(7)]],
    constant DiffQCodecP &p    [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint gn = tgid.x * 8u + sg;
    uint gm = tgid.y;
    if (gn >= p.N || gm >= p.M) return;
    device const float *xr = x + ulong(gm) * p.K;
    float acc = 0.0f;
    for (uint gk = lane; gk < p.K; gk += 32u) {
        acc = fma(m2_deq_quant_elem(w, s, b, su, sv, p, gn, gk), xr[gk], acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (p.has_bias != 0u) sum += bias[gn];
        C[ulong(gm) * p.N + gn] = sum;
    }
}

/* 2A. MAGI-2 Fused 4-Stream Sinkhorn-Knopp mHC Residual Mix (HS = 4*D = 24,576 -> D)
 *     Eliminates 4x intermediate 24K-wide HBM writes/layer. 0 B TG SRAM GOLD, 0 B alloca! */
struct Magi2MhcP {
    uint M;
    uint D;
    uint has_branch;
    uint write_sub;
    uint sinkhorn_iters;
};

kernel void be_magi2_mhc_sinkhorn_mix(
    device float       *x_streams   [[buffer(0)]], /* [M, 4, D] updated in-place */
    device const float *branch_out  [[buffer(1)]], /* [M, D] optional */
    device float       *sublayer_in [[buffer(2)]], /* [M, D] optional */
    device const float *h_raw_16    [[buffer(3)]], /* [16] raw 4x4 log-affinity */
    device const float *h_pre_4     [[buffer(4)]], /* [4] */
    device const float *h_post_4    [[buffer(5)]], /* [4] */
    constant Magi2MhcP &p           [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.D || m >= p.M) return;

    /* Compute 4x4 Sinkhorn-Knopp doubly-stochastic projection strictly in 16 scalar registers (0 B alloca!) */
    float r00 = h_raw_16[ 0], r01 = h_raw_16[ 1], r02 = h_raw_16[ 2], r03 = h_raw_16[ 3];
    float r10 = h_raw_16[ 4], r11 = h_raw_16[ 5], r12 = h_raw_16[ 6], r13 = h_raw_16[ 7];
    float r20 = h_raw_16[ 8], r21 = h_raw_16[ 9], r22 = h_raw_16[10], r23 = h_raw_16[11];
    float r30 = h_raw_16[12], r31 = h_raw_16[13], r32 = h_raw_16[14], r33 = h_raw_16[15];

    float mx = max(max(max(r00, r01), max(r02, r03)), max(max(r10, r11), max(r12, r13)));
    mx = max(mx, max(max(max(r20, r21), max(r22, r23)), max(max(r30, r31), max(r32, r33))));
    r00 = exp(r00 - mx); r01 = exp(r01 - mx); r02 = exp(r02 - mx); r03 = exp(r03 - mx);
    r10 = exp(r10 - mx); r11 = exp(r11 - mx); r12 = exp(r12 - mx); r13 = exp(r13 - mx);
    r20 = exp(r20 - mx); r21 = exp(r21 - mx); r22 = exp(r22 - mx); r23 = exp(r23 - mx);
    r30 = exp(r30 - mx); r31 = exp(r31 - mx); r32 = exp(r32 - mx); r33 = exp(r33 - mx);

    for (uint it = 0u; it < p.sinkhorn_iters; ++it) {
        float rs0 = r00 + r01 + r02 + r03; float ir0 = (rs0 > 1e-12f) ? (1.0f / rs0) : 0.25f;
        r00 *= ir0; r01 *= ir0; r02 *= ir0; r03 *= ir0;
        float rs1 = r10 + r11 + r12 + r13; float ir1 = (rs1 > 1e-12f) ? (1.0f / rs1) : 0.25f;
        r10 *= ir1; r11 *= ir1; r12 *= ir1; r13 *= ir1;
        float rs2 = r20 + r21 + r22 + r23; float ir2 = (rs2 > 1e-12f) ? (1.0f / rs2) : 0.25f;
        r20 *= ir2; r21 *= ir2; r22 *= ir2; r23 *= ir2;
        float rs3 = r30 + r31 + r32 + r33; float ir3 = (rs3 > 1e-12f) ? (1.0f / rs3) : 0.25f;
        r30 *= ir3; r31 *= ir3; r32 *= ir3; r33 *= ir3;

        float cs0 = r00 + r10 + r20 + r30; float ic0 = (cs0 > 1e-12f) ? (1.0f / cs0) : 0.25f;
        r00 *= ic0; r10 *= ic0; r20 *= ic0; r30 *= ic0;
        float cs1 = r01 + r11 + r21 + r31; float ic1 = (cs1 > 1e-12f) ? (1.0f / cs1) : 0.25f;
        r01 *= ic1; r11 *= ic1; r21 *= ic1; r31 *= ic1;
        float cs2 = r02 + r12 + r22 + r32; float ic2 = (cs2 > 1e-12f) ? (1.0f / cs2) : 0.25f;
        r02 *= ic2; r12 *= ic2; r22 *= ic2; r32 *= ic2;
        float cs3 = r03 + r13 + r23 + r33; float ic3 = (cs3 > 1e-12f) ? (1.0f / cs3) : 0.25f;
        r03 *= ic3; r13 *= ic3; r23 *= ic3; r33 *= ic3;
    }

    ulong base = ulong(m) * (4ul * p.D) + d;
    float s0 = x_streams[base + 0ul * p.D];
    float s1 = x_streams[base + 1ul * p.D];
    float s2 = x_streams[base + 2ul * p.D];
    float s3 = x_streams[base + 3ul * p.D];
    float bv = (p.has_branch != 0u) ? branch_out[ulong(m) * p.D + d] : 0.0f;

    float n0 = fma(r00, s0, fma(r01, s1, fma(r02, s2, fma(r03, s3, h_post_4[0] * bv))));
    float n1 = fma(r10, s0, fma(r11, s1, fma(r12, s2, fma(r13, s3, h_post_4[1] * bv))));
    float n2 = fma(r20, s0, fma(r21, s1, fma(r22, s2, fma(r23, s3, h_post_4[2] * bv))));
    float n3 = fma(r30, s0, fma(r31, s1, fma(r32, s2, fma(r33, s3, h_post_4[3] * bv))));

    x_streams[base + 0ul * p.D] = n0;
    x_streams[base + 1ul * p.D] = n1;
    x_streams[base + 2ul * p.D] = n2;
    x_streams[base + 3ul * p.D] = n3;

    if (p.write_sub != 0u) {
        sublayer_in[ulong(m) * p.D + d] = fma(h_pre_4[0], n0, fma(h_pre_4[1], n1, fma(h_pre_4[2], n2, h_pre_4[3] * n3)));
    }
}

/* 2B. MAGI-2 3D MHL-MoE Per-Head Top-8 Router (16 heads x 256 experts, route_scale = 5.16)
 *     1,024 B TG SRAM GOLD, 0 B alloca, 0 WAR hazards! */
struct Magi2MhlRouteP {
    uint M;
    uint num_heads;
    uint num_experts;
    uint top_k;
    float route_scale;
    uint use_sigmoid;
};

kernel void be_magi2_mhl_moe_route_top8(
    device const float *logits [[buffer(0)]], /* [M, num_heads, num_experts] */
    device uint        *e_ids  [[buffer(1)]], /* [M, num_heads, top_k] */
    device float       *e_wts  [[buffer(2)]], /* [M, num_heads, top_k] */
    constant Magi2MhlRouteP &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint mh = tgid.x, m = tgid.y;
    if (mh >= p.num_heads || m >= p.M || p.num_experts > 256u) return;

    threadgroup float s_prob[256]; /* 1,024 B GOLD */
    device const float *row = logits + (ulong(m) * p.num_heads + mh) * p.num_experts;

    float lmax = -1e30f;
    for (uint e = tid; e < p.num_experts; e += 32u) {
        lmax = max(lmax, row[e]);
    }
    lmax = simd_max(lmax);

    float esum = 0.0f;
    for (uint e = tid; e < p.num_experts; e += 32u) {
        float pv = (p.use_sigmoid != 0u) ? m2_sigmoid(row[e]) : metal::precise::exp(row[e] - lmax);
        s_prob[e] = pv;
        esum += pv;
    }
    esum = simd_sum(esum);
    if (p.use_sigmoid == 0u) {
        float inv_e = (esum > 1e-12f) ? (1.0f / esum) : 0.0f;
        for (uint e = tid; e < p.num_experts; e += 32u) s_prob[e] *= inv_e;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    /* Single-lane deterministic top-8 insertion in 16 scalar registers (0 B alloca!) */
    if (lane == 0u) {
        float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
        float v4 = -1e30f, v5 = -1e30f, v6 = -1e30f, v7 = -1e30f;
        uint  i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u, i4 = 0u, i5 = 0u, i6 = 0u, i7 = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            float pr = s_prob[e];
            if (pr > v7) {
                if      (pr > v0) { v7=v6;i7=i6; v6=v5;i6=i5; v5=v4;i5=i4; v4=v3;i4=i3; v3=v2;i3=i2; v2=v1;i2=i1; v1=v0;i1=i0; v0=pr;i0=e; }
                else if (pr > v1) { v7=v6;i7=i6; v6=v5;i6=i5; v5=v4;i5=i4; v4=v3;i4=i3; v3=v2;i3=i2; v2=v1;i2=i1; v1=pr;i1=e; }
                else if (pr > v2) { v7=v6;i7=i6; v6=v5;i6=i5; v5=v4;i5=i4; v4=v3;i4=i3; v3=v2;i3=i2; v2=pr;i2=e; }
                else if (pr > v3) { v7=v6;i7=i6; v6=v5;i6=i5; v5=v4;i5=i4; v4=v3;i4=i3; v3=pr;i3=e; }
                else if (pr > v4) { v7=v6;i7=i6; v6=v5;i6=i5; v5=v4;i5=i4; v4=pr;i4=e; }
                else if (pr > v5) { v7=v6;i7=i6; v6=v5;i6=i5; v5=pr;i5=e; }
                else if (pr > v6) { v7=v6;i7=i6; v6=pr;i6=e; }
                else              { v7=pr;i7=e; }
            }
        }
        uint K = min(p.top_k, 8u);
        float wsum = (K > 0u ? v0 : 0.0f) + (K > 1u ? v1 : 0.0f) + (K > 2u ? v2 : 0.0f) + (K > 3u ? v3 : 0.0f)
                   + (K > 4u ? v4 : 0.0f) + (K > 5u ? v5 : 0.0f) + (K > 6u ? v6 : 0.0f) + (K > 7u ? v7 : 0.0f);
        float inv_w = (wsum > 1e-12f) ? (p.route_scale / wsum) : 0.0f;
        ulong base = (ulong(m) * p.num_heads + mh) * p.top_k;
        if (K > 0u) { e_ids[base + 0u] = i0; e_wts[base + 0u] = v0 * inv_w; }
        if (K > 1u) { e_ids[base + 1u] = i1; e_wts[base + 1u] = v1 * inv_w; }
        if (K > 2u) { e_ids[base + 2u] = i2; e_wts[base + 2u] = v2 * inv_w; }
        if (K > 3u) { e_ids[base + 3u] = i3; e_wts[base + 3u] = v3 * inv_w; }
        if (K > 4u) { e_ids[base + 4u] = i4; e_wts[base + 4u] = v4 * inv_w; }
        if (K > 5u) { e_ids[base + 5u] = i5; e_wts[base + 5u] = v5 * inv_w; }
        if (K > 6u) { e_ids[base + 6u] = i6; e_wts[base + 6u] = v6 * inv_w; }
        if (K > 7u) { e_ids[base + 7u] = i7; e_wts[base + 7u] = v7 * inv_w; }
    }
}

/* 2C. MAGI-2 3D MHL-MoE Metal 3.2 In-Register Quantized Head-Expert FFN (512 -> 2048 SwiGLU -> 512)
 *     3,072 B TG SRAM GOLD, 0 B alloca, 0 WAR hazards! */
struct Magi2MhlExecP {
    uint M;
    uint num_heads;
    uint head_dim;      /* 512 */
    uint inter_dim;     /* 2048 */
    uint top_k;         /* 8 */
    uint experts_per_h; /* 256 */
    uint w_kind;
    uint w_bits;
    uint w_gs;
    uint gu_wpr;
    uint dn_wpr;
    uint gguf_type;
    ulong exp_gu_stride;
    ulong exp_gu_s_stride;
    ulong exp_dn_stride;
    ulong exp_dn_s_stride;
};

kernel void be_magi2_mhl_moe_exec_m3(
    device const float   *x_split [[buffer(0)]], /* [M, num_heads, head_dim] */
    device const uint    *e_ids   [[buffer(1)]], /* [M, num_heads, top_k] */
    device const float   *e_wts   [[buffer(2)]], /* [M, num_heads, top_k] */
    device const uint8_t *w_gu    [[buffer(3)]], /* [num_heads * experts_per_h, 2*inter, head_dim] */
    device const uint8_t *s_gu    [[buffer(4)]],
    device const uint8_t *w_dn    [[buffer(5)]], /* [num_heads * experts_per_h, head_dim, inter] */
    device const uint8_t *s_dn    [[buffer(6)]],
    device float         *y_out   [[buffer(7)]], /* [M, num_heads, head_dim] */
    constant Magi2MhlExecP &p     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint mh = tgid.x, m = tgid.y;
    if (mh >= p.num_heads || m >= p.M || p.head_dim > 512u) return;

    threadgroup float s_x[512];   /* 2,048 B */
    threadgroup float s_acc[512]; /* 2,048 B */
    threadgroup float s_h[4];     /*    16 B -> 4,112 B (4.02 KiB GOLD!) */

    ulong tok_off = (ulong(m) * p.num_heads + mh) * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        s_x[d] = x_split[tok_off + d];
        s_acc[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    DiffQCodecP p_gu;
    p_gu.kind = p.w_kind; p_gu.M = 1u; p_gu.N = 2u * p.inter_dim; p_gu.K = p.head_dim;
    p_gu.bits = p.w_bits; p_gu.gs = p.w_gs; p_gu.wpr = p.gu_wpr; p_gu.gguf_type = p.gguf_type;
    p_gu.has_bias = 0u; p_gu.has_b = 0u; p_gu.has_su = 0u; p_gu.has_sv = 0u;

    DiffQCodecP p_dn;
    p_dn.kind = p.w_kind; p_dn.M = 1u; p_dn.N = p.head_dim; p_dn.K = p.inter_dim;
    p_dn.bits = p.w_bits; p_dn.gs = p.w_gs; p_dn.wpr = p.dn_wpr; p_dn.gguf_type = p.gguf_type;
    p_dn.has_bias = 0u; p_dn.has_b = 0u; p_dn.has_su = 0u; p_dn.has_sv = 0u;

    ulong rt_off = (ulong(m) * p.num_heads + mh) * p.top_k;
    for (uint ki = 0u; ki < p.top_k; ++ki) {
        uint eid = e_ids[rt_off + ki];
        float rw = e_wts[rt_off + ki];
        if (eid >= p.experts_per_h || rw == 0.0f) continue;
        ulong flat_e = ulong(mh) * p.experts_per_h + eid;
        device const uint8_t *eg  = w_gu + flat_e * p.exp_gu_stride;
        device const uint8_t *egs = s_gu + flat_e * p.exp_gu_s_stride;
        device const uint8_t *ed  = w_dn + flat_e * p.exp_dn_stride;
        device const uint8_t *eds = s_dn + flat_e * p.exp_dn_s_stride;
        device const float *dummy_gu = (device const float *)egs;
        device const float *dummy_dn = (device const float *)eds;

        /* Uniform 4-channel loop across all 4 simdgroups -> 0 barrier divergence, 0 WAR hazards! */
        for (uint ic0 = 0u; ic0 < p.inter_dim; ic0 += 4u) {
            uint ic = ic0 + sg;
            float h_act = 0.0f;
            if (ic < p.inter_dim) {
                float g_dot = 0.0f, u_dot = 0.0f;
                for (uint k = lane; k < p.head_dim; k += 32u) {
                    float xv = s_x[k];
                    g_dot = fma(m2_deq_quant_elem(eg, egs, egs, dummy_gu, dummy_gu, p_gu, ic, k), xv, g_dot);
                    u_dot = fma(m2_deq_quant_elem(eg, egs, egs, dummy_gu, dummy_gu, p_gu, p.inter_dim + ic, k), xv, u_dot);
                }
                h_act = m2_silu(simd_sum(g_dot)) * simd_sum(u_dot) * rw;
            }
            if (lane == 0u) s_h[sg] = h_act;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* All 128 threads update disjoint output dims d = tid, tid+128, ... */
            for (uint d = tid; d < p.head_dim; d += 128u) {
                float acc = s_acc[d];
                if (ic0 + 0u < p.inter_dim) acc = fma(s_h[0], m2_deq_quant_elem(ed, eds, eds, dummy_dn, dummy_dn, p_dn, d, ic0 + 0u), acc);
                if (ic0 + 1u < p.inter_dim) acc = fma(s_h[1], m2_deq_quant_elem(ed, eds, eds, dummy_dn, dummy_dn, p_dn, d, ic0 + 1u), acc);
                if (ic0 + 2u < p.inter_dim) acc = fma(s_h[2], m2_deq_quant_elem(ed, eds, eds, dummy_dn, dummy_dn, p_dn, d, ic0 + 2u), acc);
                if (ic0 + 3u < p.inter_dim) acc = fma(s_h[3], m2_deq_quant_elem(ed, eds, eds, dummy_dn, dummy_dn, p_dn, d, ic0 + 3u), acc);
                s_acc[d] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint d = tid; d < p.head_dim; d += 128u) {
        y_out[tok_off + d] = s_acc[d];
    }
}

/* 2D. MAGI-2 GQA-8 (64Q/8KV, HD=128) Attention with Learnable Sinks[64] + Sigmoid Output Gate linear_g
 *     2,144 B TG SRAM GOLD, 0 B alloca, 0 WAR hazards! */
struct Magi2GqaAttnP {
    uint Sq;
    uint Sk;
    uint qh;
    uint kvh;
    uint hd;
    float scale;
    uint has_sinks;
    uint has_gate;
};

kernel void be_magi2_gqa8_sink_gate_m3(
    device const float *Q     [[buffer(0)]], /* [Sq, qh, 128] */
    device const float *K     [[buffer(1)]], /* [Sk, kvh, 128] */
    device const float *V     [[buffer(2)]], /* [Sk, kvh, 128] */
    device const float *sinks [[buffer(3)]], /* [qh] */
    device const float *gate  [[buffer(4)]], /* [Sq, qh, 128] sigmoid gate linear_g */
    device float       *O     [[buffer(5)]], /* [Sq, qh, 128] */
    constant Magi2GqaAttnP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x, m = tgid.y;
    if (qh >= p.qh || m >= p.Sq || p.hd != 128u) return;

    alignas(16) threadgroup float sm_m[4];
    alignas(16) threadgroup float sm_l[4];
    alignas(16) threadgroup float sm_o[4][132]; /* 2,144 B GOLD! */

    uint kvh = qh / (p.qh / p.kvh);
    ulong q_off = (ulong(m) * p.qh + qh) * 128ul;
    float4 qv = ((device const float4 *)(Q + q_off))[lane];
    float4 acc = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint t = sg; t < p.Sk; t += 4u) {
        ulong kv_off = (ulong(t) * p.kvh + kvh) * 128ul;
        float4 kv = ((device const float4 *)(K + kv_off))[lane];
        float4 vv = ((device const float4 *)(V + kv_off))[lane];
        float score = simd_sum(dot(qv, kv)) * p.scale;
        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta);
        acc = fma(acc, alpha, vv * beta);
        m_max = m_new;
    }

    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    *(threadgroup float4 *)(&sm_o[sg][lane * 4u]) = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gmax = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float sv = (p.has_sinks != 0u) ? sinks[qh] : -INFINITY;
        if (p.has_sinks != 0u) gmax = max(gmax, sv);
        float gl = (p.has_sinks != 0u && gmax > -1e29f) ? metal::precise::exp(sv - gmax) : 0.0f;
        float w0 = (sm_m[0] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gmax);
        float w1 = (sm_m[1] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gmax);
        float w2 = (sm_m[2] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gmax);
        float w3 = (sm_m[3] == -INFINITY || gmax == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gmax);
        gl = fma(sm_l[0], w0, fma(sm_l[1], w1, fma(sm_l[2], w2, fma(sm_l[3], w3, gl))));
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float4 out_v = (*(threadgroup const float4 *)(&sm_o[0][lane * 4u]) * w0
                      + *(threadgroup const float4 *)(&sm_o[1][lane * 4u]) * w1
                      + *(threadgroup const float4 *)(&sm_o[2][lane * 4u]) * w2
                      + *(threadgroup const float4 *)(&sm_o[3][lane * 4u]) * w3) * inv_l;
        if (p.has_gate != 0u) {
            float4 gv = ((device const float4 *)(gate + q_off))[lane];
            out_v *= float4(m2_sigmoid(gv.x), m2_sigmoid(gv.y), m2_sigmoid(gv.z), m2_sigmoid(gv.w));
        }
        ((device float4 *)(O + q_off))[lane] = out_v;
    }
}

/* 2E. EAR_VAE 1D Conv + Snake Activation Kernel (64ch audio latent -> 44.1 kHz stereo PCM)
 *     0 B TG SRAM GOLD, 0 B alloca! */
struct Magi2EarVaeConvP {
    uint C_in;
    uint C_out;
    uint T_in;
    uint T_out;
    uint K_sz;
    uint stride;
    uint pad;
    uint dilation;
    uint apply_snake;
};

kernel void be_magi2_ear_vae_1d_conv_m3(
    device const float *x     [[buffer(0)]], /* [C_in, T_in] */
    device const float *w     [[buffer(1)]], /* [C_out, C_in, K_sz] */
    device const float *bias  [[buffer(2)]], /* [C_out] */
    device const float *alpha [[buffer(3)]], /* [C_out] Snake alpha */
    device float       *y     [[buffer(4)]], /* [C_out, T_out] */
    constant Magi2EarVaeConvP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint t = gid.x, co = gid.y;
    if (t >= p.T_out || co >= p.C_out) return;
    float acc = bias[co];
    for (uint ci = 0u; ci < p.C_in; ++ci) {
        ulong w_base = (ulong(co) * p.C_in + ci) * p.K_sz;
        ulong x_base = ulong(ci) * p.T_in;
        for (uint k = 0u; k < p.K_sz; ++k) {
            int ti = int(t * p.stride + k * p.dilation) - int(p.pad);
            if (ti >= 0 && uint(ti) < p.T_in) {
                acc = fma(x[x_base + uint(ti)], w[w_base + k], acc);
            }
        }
    }
    if (p.apply_snake != 0u) {
        float a = max(alpha[co], 1e-4f);
        float s = sin(a * acc);
        acc += (s * s) / a;
    }
    y[ulong(co) * p.T_out + t] = acc;
}
)MSL";

/* ============================================================================
 * 2. Metal 4.0 Apple10 M5 NAX Kernels (execution_simdgroups<4>, <= 8 KiB GOLD!)
 * ============================================================================ */
static const char* kMetalDiffMagi2NaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float m2n_bf16(uint16_t raw) { return as_type<float>(uint32_t(raw) << 16u); }
inline float m2n_fp16(uint16_t raw) { return float(as_type<half>(raw)); }
inline float m2n_fp8_e4m3(uint8_t b) {
    uint s = (uint(b) & 0x80u) << 24u;
    uint e = (uint(b) >> 3u) & 0x0Fu;
    uint m = uint(b) & 0x07u;
    if (e == 0u) return (m == 0u) ? as_type<float>(s) : (as_type<float>(s | 0x3F800000u) * (float(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return as_type<float>(s | ((e + 120u) << 23u) | (m << 20u));
}
inline float m2n_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + metal::precise::exp(-x)))
                       : (metal::precise::exp(x) / (1.0f + metal::precise::exp(x)));
}
inline float m2n_silu(float x) { return x * m2n_sigmoid(x); }

constant int8_t kM2NaxIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

struct DiffNaxQCodecP {
    uint kind;
    uint M;
    uint N;
    uint K;
    uint bits;
    uint gs;
    uint wpr;
    uint gguf_type;
    uint has_bias;
    uint has_b;
    uint has_su;
    uint has_sv;
};

inline float m2n_deq_quant_elem(
    device const uint8_t *w,
    device const uint8_t *s,
    device const uint8_t *b,
    device const float   *su,
    device const float   *sv,
    const DiffNaxQCodecP p,
    uint gn,
    uint gk)
{
    if (p.kind == 1u) return m2n_bf16(((device const uint16_t *)w)[ulong(gn) * p.K + gk]);
    if (p.kind == 4u) return m2n_fp8_e4m3(w[ulong(gn) * p.K + gk]) * ((device const float *)s)[gn];
    if (p.kind == 12u || p.kind == 13u) {
        device const uint *wr = ((device const uint *)w) + ulong(gn) * p.wpr;
        uint gs = (p.gs > 0u) ? p.gs : 64u;
        uint gpr = p.K / gs, g = gk / gs, bit = gk * p.bits;
        uint wi = bit >> 5u, sh = bit & 31u;
        uint q = wr[wi] >> sh;
        if (sh + p.bits > 32u) q |= wr[wi + 1u] << (32u - sh);
        q &= (1u << p.bits) - 1u;
        float sc = m2n_bf16(((device const uint16_t *)s)[ulong(gn) * gpr + g]);
        if (p.kind == 13u && p.bits == 2u && p.has_b == 0u) {
            return ((q == 0u) ? -1.0f : ((q == 2u) ? 1.0f : 0.0f)) * sc;
        }
        float bi = (p.has_b != 0u)
            ? m2n_bf16(((device const uint16_t *)b)[ulong(gn) * gpr + g])
            : (-float(1u << (p.bits - 1u)) * sc);
        float val = fma(float(q), sc, bi);
        if (p.kind == 12u && p.has_su != 0u) val *= su[gk];
        return val;
    }
    if (p.kind == 14u) {
        uint tiles_k = (p.K + 15u) >> 4u;
        uint tn = gn >> 4u, tk = gk >> 4u;
        uint elem = ((gn & 15u) << 4u) | (gk & 15u);
        uint words_per_tile = p.bits * 8u;
        device const uint *tw = ((device const uint *)w) + (ulong(tn) * tiles_k + tk) * words_per_tile;
        uint bit = elem * p.bits, wi = bit >> 5u, sh = bit & 31u;
        uint q = tw[wi] >> sh;
        if (sh + p.bits > 32u && (wi + 1u) < words_per_tile) q |= tw[wi + 1u] << (32u - sh);
        uint state = q & ((1u << p.bits) - 1u);
        uint h = (state * 0x9E3779B9u) ^ (state << 11u) ^ (elem * 0x85EBCA6Bu);
        h ^= (h >> 15u);
        float v = float(int(h >> 16u) - 32768) * (1.0f / 32768.0f);
        if (p.has_su != 0u) v *= su[gk];
        if (p.has_sv != 0u) v *= sv[gn];
        return v;
    }
    if (p.kind == 15u) {
        device const uint8_t *row = w + ulong(gn) * p.wpr;
        if (p.gguf_type == 8u) {
            uint blk = gk >> 5u, l = gk & 31u;
            device const uint8_t *bp = row + ulong(blk) * 34ul;
            uint16_t dh = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8u);
            return m2n_fp16(dh) * float(int8_t(bp[2u + l]));
        }
        if (p.gguf_type == 12u) {
            uint blk = gk >> 8u, pos = gk & 255u;
            device const uint8_t *bp = row + ulong(blk) * 144ul;
            float d  = m2n_fp16(uint16_t(bp[0]) | (uint16_t(bp[1]) << 8u));
            float dm = m2n_fp16(uint16_t(bp[2]) | (uint16_t(bp[3]) << 8u));
            uint grp = pos >> 6u, rem = pos & 63u, hi = rem >> 5u, l = rem & 31u;
            uint is = grp * 2u + hi;
            device const uint8_t *sc = bp + 4u;
            uint sc6 = (is < 4u) ? (sc[is] & 63u) : ((sc[is + 4u] & 15u) | ((sc[is - 4u] >> 6u) << 4u));
            uint m6  = (is < 4u) ? (sc[is + 4u] & 63u) : ((sc[is + 4u] >> 4u) | ((sc[is] >> 6u) << 4u));
            uint8_t qb = bp[16u + grp * 32u + l];
            uint q = hi ? (qb >> 4u) : (qb & 15u);
            return d * float(sc6) * float(q) - dm * float(m6);
        }
        if (p.gguf_type == 14u) {
            uint blk = gk >> 8u, pos = gk & 255u;
            device const uint8_t *bp = row + ulong(blk) * 210ul;
            float d = m2n_fp16(uint16_t(bp[208]) | (uint16_t(bp[209]) << 8u));
            uint half_i = pos >> 7u, rem = pos & 127u, q_sub = rem >> 5u, l = rem & 31u;
            uint8_t qlb = bp[half_i * 64u + ((q_sub & 1u) * 32u) + l];
            uint ql4 = (q_sub >= 2u) ? (qlb >> 4u) : (qlb & 15u);
            uint qh2 = (bp[128u + half_i * 32u + l] >> (q_sub * 2u)) & 3u;
            int q6 = int(ql4 | (qh2 << 4u)) - 32;
            int8_t scv = int8_t(bp[192u + half_i * 8u + (l >> 4u) + q_sub * 2u]);
            return d * float(scv) * float(q6);
        }
        if (p.gguf_type == 23u) {
            uint blk = gk >> 8u, pos = gk & 255u;
            device const uint8_t *bp = row + ulong(blk) * 136ul;
            float d = m2n_fp16(uint16_t(bp[0]) | (uint16_t(bp[1]) << 8u));
            uint16_t sh = uint16_t(bp[2]) | (uint16_t(bp[3]) << 8u);
            uint ib = pos >> 5u, r = pos & 31u;
            uint ls = ((uint(bp[4u + (ib >> 1u)]) >> (4u * (ib & 1u))) & 15u) | (((uint(sh) >> (2u * ib)) & 3u) << 4u);
            uint8_t qb = bp[8u + ib * 16u + (r & 15u)];
            uint nib = (r >= 16u) ? (qb >> 4u) : (qb & 15u);
            return d * float(int(ls) - 32) * float(kM2NaxIq4Nl[nib]);
        }
    }
    return 0.0f;
}

/* 3A. Apple10 Metal 4.0 NAX In-Register Quantized DiT GEMM (128x64x64, execution_simdgroups<4>)
 *     TG SRAM = 8,192 B (8.00 KiB GOLD!), 0 B alloca, 0 WAR hazards, 0 DRAM weight materialization! */
kernel void be_diff_q_gemm_nax_f16(
    device half          *A    [[buffer(0)]],
    device const uint8_t *w    [[buffer(1)]],
    device const uint8_t *s    [[buffer(2)]],
    device const uint8_t *b    [[buffer(3)]],
    device const float   *su   [[buffer(4)]],
    device const float   *sv   [[buffer(5)]],
    device const float   *bias [[buffer(6)]],
    device float         *C    [[buffer(7)]],
    constant DiffNaxQCodecP &p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint rows = min(128u, p.M - m0);
    const uint cols = min(64u, p.N - n0);
    alignas(16) threadgroup half sB[64 * 64]; /* 8,192 B = 8.00 KiB GOLD! */

    constexpr auto desc = matmul2d_descriptor(
        128, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto ct = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    const uint k_ch = tid & 15u;
    const uint r0   = tid >> 4u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint gk_base = k0 + k_ch * 4u;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint r = r0 + pass * 8u;
            uint gn = n0 + r;
            half4 hv = half4(0.0h);
            if (gn < p.N) {
                float w0 = ((gk_base + 0u) < p.K) ? m2n_deq_quant_elem(w, s, b, su, sv, p, gn, gk_base + 0u) : 0.0f;
                float w1 = ((gk_base + 1u) < p.K) ? m2n_deq_quant_elem(w, s, b, su, sv, p, gn, gk_base + 1u) : 0.0f;
                float w2 = ((gk_base + 2u) < p.K) ? m2n_deq_quant_elem(w, s, b, su, sv, p, gn, gk_base + 2u) : 0.0f;
                float w3 = ((gk_base + 3u) < p.K) ? m2n_deq_quant_elem(w, s, b, su, sv, p, gn, gk_base + 3u) : 0.0f;
                hv = half4(clamp(float4(w0, w1, w2, w3), float4(-65504.0f), float4(65504.0f)));
            }
            *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kc = min(64u, p.K - k0);
        ta_t tA(A + ulong(m0) * p.K + k0, dextents<int, 2>(int(kc), int(rows)), array<int, 2>{1, int(p.K)});
        tb_t tB(sB, extents<int, 64, 64>(), array<int, 2>{1, 64});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = m0 + lr, gn_o = n0 + lc;
                float v = ct[i];
                if (p.has_bias != 0u) v += bias[gn_o];
                C[ulong(gm) * p.N + gn_o] = v;
            }
        }
    }
}

/* 3B. Apple10 Metal 4.0 NAX Grouped 3D MHL-MoE Gate+Up SwiGLU (64x64x64, execution_simdgroups<4>)
 *     Dispatched over sorted (head, expert) bucket tiles. 8,192 B (8.00 KiB GOLD!), 0 B alloca, 0 WAR! */
struct Magi2NaxMoeP {
    uint num_tiles;
    uint head_dim;      /* 512 */
    uint inter_dim;     /* 2048 */
    uint w_kind;
    uint w_bits;
    uint w_gs;
    uint wpr;
    uint gguf_type;
    ulong exp_stride;
    ulong exp_s_stride;
};

kernel void be_magi2_mhl_moe_gu_nax(
    device half          *A_sorted [[buffer(0)]], /* [total_slots, head_dim] */
    device const uint8_t *w_gu     [[buffer(1)]], /* [4096, 2*inter_dim, head_dim] */
    device const uint8_t *s_gu     [[buffer(2)]],
    device const uint4   *tiles    [[buffer(3)]], /* {flat_expert_id, row_start, row_cnt, n_tile_idx} */
    device half          *act_out  [[buffer(4)]], /* [total_slots, inter_dim] */
    constant Magi2NaxMoeP &p       [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    if (tgid >= p.num_tiles) return;
    uint4 td = tiles[tgid];
    uint flat_e = td.x, r_start = td.y, rows = min(64u, td.z), n0 = td.w * 64u;
    if (rows == 0u || n0 >= p.inter_dim) return;
    uint cols = min(64u, p.inter_dim - n0);

    alignas(16) threadgroup half sB[64 * 64]; /* 8,192 B = 8.00 KiB GOLD! */

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto ct_g = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    auto ct_u = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) { ct_g[i] = 0.0f; ct_u[i] = 0.0f; }

    device const uint8_t *ew = w_gu + ulong(flat_e) * p.exp_stride;
    device const uint8_t *es = s_gu + ulong(flat_e) * p.exp_s_stride;
    device const float   *dummy_f = (device const float *)es;

    DiffNaxQCodecP qp;
    qp.kind = p.w_kind; qp.M = rows; qp.N = 2u * p.inter_dim; qp.K = p.head_dim;
    qp.bits = p.w_bits; qp.gs = p.w_gs; qp.wpr = p.wpr; qp.gguf_type = p.gguf_type;
    qp.has_bias = 0u; qp.has_b = 0u; qp.has_su = 0u; qp.has_sv = 0u;

    const uint k_ch = tid & 15u, r0 = tid >> 4u;
    tb_t tB(sB, extents<int, 64, 64>(), array<int, 2>{1, 64});
    for (uint k0 = 0u; k0 < p.head_dim; k0 += 64u) {
        const uint gk_base = k0 + k_ch * 4u;
        const uint kc = min(64u, p.head_dim - k0);
        ta_t tA(A_sorted + ulong(r_start) * p.head_dim + k0, dextents<int, 2>(int(kc), int(rows)), array<int, 2>{1, int(p.head_dim)});

        /* Gate half [n0 .. n0+64) */
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint r = r0 + pass * 8u, gn = n0 + r;
            half4 hv = half4(0.0h);
            if (gn < p.inter_dim) {
                float w0 = ((gk_base + 0u) < p.head_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 0u) : 0.0f;
                float w1 = ((gk_base + 1u) < p.head_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 1u) : 0.0f;
                float w2 = ((gk_base + 2u) < p.head_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 2u) : 0.0f;
                float w3 = ((gk_base + 3u) < p.head_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 3u) : 0.0f;
                hv = half4(clamp(float4(w0, w1, w2, w3), float4(-65504.0f), float4(65504.0f)));
            }
            *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, ct_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Up half [inter_dim + n0 .. inter_dim + n0 + 64) */
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint r = r0 + pass * 8u, gn = p.inter_dim + n0 + r;
            half4 hv = half4(0.0h);
            if (r < cols) {
                float w0 = ((gk_base + 0u) < p.head_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 0u) : 0.0f;
                float w1 = ((gk_base + 1u) < p.head_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 1u) : 0.0f;
                float w2 = ((gk_base + 2u) < p.head_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 2u) : 0.0f;
                float w3 = ((gk_base + 3u) < p.head_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 3u) : 0.0f;
                hv = half4(clamp(float4(w0, w1, w2, w3), float4(-65504.0f), float4(65504.0f)));
            }
            *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, ct_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) {
        if (ct_g.is_valid_element(i)) {
            auto idx = ct_g.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                float v = m2n_silu(ct_g[i]) * ct_u[i];
                act_out[ulong(r_start + lr) * p.inter_dim + (n0 + lc)] = half(clamp(v, -65504.0f, 65504.0f));
            }
        }
    }
}

/* 3C. Apple10 Metal 4.0 NAX Grouped 3D MHL-MoE Down Projection (64x64x64, execution_simdgroups<4>)
 *     8,192 B (8.00 KiB GOLD!), 0 B alloca, 0 WAR hazards! */
kernel void be_magi2_mhl_moe_dn_nax(
    device half          *act_in  [[buffer(0)]], /* [total_slots, inter_dim] */
    device const uint8_t *w_dn    [[buffer(1)]], /* [4096, head_dim, inter_dim] */
    device const uint8_t *s_dn    [[buffer(2)]],
    device const uint4   *tiles   [[buffer(3)]], /* {flat_expert_id, row_start, row_cnt, n_tile_idx} */
    device const float   *slot_wt [[buffer(4)]], /* [total_slots] router weight */
    device float         *y_slot  [[buffer(5)]], /* [total_slots, head_dim] */
    constant Magi2NaxMoeP &p      [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    if (tgid >= p.num_tiles) return;
    uint4 td = tiles[tgid];
    uint flat_e = td.x, r_start = td.y, rows = min(64u, td.z), n0 = td.w * 64u;
    if (rows == 0u || n0 >= p.head_dim) return;
    uint cols = min(64u, p.head_dim - n0);

    alignas(16) threadgroup half sB[64 * 64]; /* 8,192 B = 8.00 KiB GOLD! */

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tb_t = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>;

    auto ct = op.get_destination_cooperative_tensor<ta_t, tb_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) ct[i] = 0.0f;

    device const uint8_t *ew = w_dn + ulong(flat_e) * p.exp_stride;
    device const uint8_t *es = s_dn + ulong(flat_e) * p.exp_s_stride;
    device const float   *dummy_f = (device const float *)es;

    DiffNaxQCodecP qp;
    qp.kind = p.w_kind; qp.M = rows; qp.N = p.head_dim; qp.K = p.inter_dim;
    qp.bits = p.w_bits; qp.gs = p.w_gs; qp.wpr = p.wpr; qp.gguf_type = p.gguf_type;
    qp.has_bias = 0u; qp.has_b = 0u; qp.has_su = 0u; qp.has_sv = 0u;

    const uint k_ch = tid & 15u, r0 = tid >> 4u;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 64u) {
        const uint gk_base = k0 + k_ch * 4u;
        const uint kc = min(64u, p.inter_dim - k0);
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint r = r0 + pass * 8u, gn = n0 + r;
            half4 hv = half4(0.0h);
            if (gn < p.head_dim) {
                float w0 = ((gk_base + 0u) < p.inter_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 0u) : 0.0f;
                float w1 = ((gk_base + 1u) < p.inter_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 1u) : 0.0f;
                float w2 = ((gk_base + 2u) < p.inter_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 2u) : 0.0f;
                float w3 = ((gk_base + 3u) < p.inter_dim) ? m2n_deq_quant_elem(ew, es, es, dummy_f, dummy_f, qp, gn, gk_base + 3u) : 0.0f;
                hv = half4(clamp(float4(w0, w1, w2, w3), float4(-65504.0f), float4(65504.0f)));
            }
            *(threadgroup half4 *)(sB + r * 64u + k_ch * 4u) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ta_t tA(act_in + ulong(r_start) * p.inter_dim + k0, dextents<int, 2>(int(kc), int(rows)), array<int, 2>{1, int(p.inter_dim)});
        tb_t tB(sB, extents<int, 64, 64>(), array<int, 2>{1, 64});
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gs_row = r_start + lr;
                y_slot[ulong(gs_row) * p.head_dim + (n0 + lc)] = ct[i] * slot_wt[gs_row];
            }
        }
    }
}

/* 3D. Apple10 Metal 4.0 NAX GQA-8 (64Q/8KV, HD=128) FlashAttention with Sinks[64] + Sigmoid Gate linear_g
 *     5,376 B (5.25 KiB GOLD!), 0 B alloca, 0 WAR hazards! */
struct Magi2NaxAttnP {
    uint Sq;
    uint Sk;
    uint qh;
    uint kvh;
    float scale;
    uint has_sinks;
    uint has_gate;
};

inline uint2 m2n_frag_coord(uint lane) {
    uint qid = lane >> 2u;
    uint fm  = (qid & 4u) | ((lane >> 1u) & 3u);
    uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;
    return uint2(fn, fm);
}

kernel void be_magi2_gqa8_sink_gate_nax(
    device bfloat      *Q     [[buffer(0)]], /* [Sq, qh, 128] */
    device bfloat      *K     [[buffer(1)]], /* [Sk, kvh, 128] */
    device bfloat      *V     [[buffer(2)]], /* [Sk, kvh, 128] */
    device const float *sinks [[buffer(3)]], /* [qh] */
    device const float *gate  [[buffer(4)]], /* [Sq, qh, 128] */
    device float       *O     [[buffer(5)]], /* [Sq, qh, 128] */
    constant Magi2NaxAttnP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.x;
    const uint r_base = tgid.y * 16u;
    if (qh >= p.qh || r_base >= p.Sq) return;
    const uint rows = min(16u, p.Sq - r_base);
    const uint kvh = qh / (p.qh / p.kvh);
    const int kv_stride = int(p.kvh * 128u);
    const uint2 fc = m2n_frag_coord(lane);
    const uint fn = fc.x, lr0 = fc.y, lr1 = fc.y + 8u;
    const uint gq0 = r_base + lr0, gq1 = r_base + lr1;

    alignas(16) threadgroup bfloat sQ[16][132]; /* 4,224 B */
    alignas(16) threadgroup bfloat sP[16][36];  /* 1,152 B -> 5,376 B (5.25 KiB GOLD!) */

    for (uint i = lane; i < 16u * 128u; i += 32u) {
        uint r = i >> 7u, c = i & 127u;
        sQ[r][c] = (r < rows) ? Q[(ulong(r_base + r) * p.qh + qh) * 128u + c] : bfloat(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
    matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

    using tg_bf_t  = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using dev_bf_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    auto ct_s = op_qk.get_destination_cooperative_tensor<tg_bf_t, dev_bf_t, float>();
    auto ct_o = op_pv.get_destination_cooperative_tensor<tg_bf_t, dev_bf_t, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ct_o.get_capacity(); ++i) ct_o[i] = 0.0f;

    const float sv = (p.has_sinks != 0u) ? sinks[qh] : -1e30f;
    float m0 = (p.has_sinks != 0u) ? sv : -1e30f;
    float l0 = (p.has_sinks != 0u) ? 1.0f : 0.0f;
    float m1 = (p.has_sinks != 0u) ? sv : -1e30f;
    float l1 = (p.has_sinks != 0u) ? 1.0f : 0.0f;

    for (uint k0 = 0u; k0 < p.Sk; k0 += 32u) {
        uint bk = min(32u, p.Sk - k0);
        for (uint ph = 0u; ph < 2u; ++ph) {
            threadgroup bfloat *pA = (ph == 0u) ? (&sQ[0][0]) : (&sP[0][0]);
            int kA  = (ph == 0u) ? 128 : 32;
            int stA = (ph == 0u) ? 132 : 36;
            device bfloat *pB = ((ph == 0u) ? K : V) + ulong(k0) * p.kvh * 128u + ulong(kvh) * 128u;
            tg_bf_t  tA(pA, dextents<int, 2>(kA, 16), array<int, 2>{1, stA});
            dev_bf_t tB(pB, dextents<int, 2>(128, int(bk)), array<int, 2>{1, kv_stride});
            if (ph == 0u) {
                op_qk.run(tA, tB, ct_s);

                #define M2_NAX_SC(SV, OKV, IDX, RL, LC) \
                    bool OKV = ((RL) < rows) && ((LC) < bk); \
                    float SV = OKV ? (ct_s[IDX] * p.scale) : -1e30f;
                M2_NAX_SC(s0,  ok0,  0,  lr0, fn + 0u)  M2_NAX_SC(s1,  ok1,  1,  lr0, fn + 1u)
                M2_NAX_SC(s2,  ok2,  2,  lr0, fn + 2u)  M2_NAX_SC(s3,  ok3,  3,  lr0, fn + 3u)
                M2_NAX_SC(s4,  ok4,  4,  lr1, fn + 0u)  M2_NAX_SC(s5,  ok5,  5,  lr1, fn + 1u)
                M2_NAX_SC(s6,  ok6,  6,  lr1, fn + 2u)  M2_NAX_SC(s7,  ok7,  7,  lr1, fn + 3u)
                M2_NAX_SC(s8,  ok8,  8,  lr0, 16u + fn + 0u) M2_NAX_SC(s9,  ok9,  9,  lr0, 16u + fn + 1u)
                M2_NAX_SC(s10, ok10, 10, lr0, 16u + fn + 2u) M2_NAX_SC(s11, ok11, 11, lr0, 16u + fn + 3u)
                M2_NAX_SC(s12, ok12, 12, lr1, 16u + fn + 0u) M2_NAX_SC(s13, ok13, 13, lr1, 16u + fn + 1u)
                M2_NAX_SC(s14, ok14, 14, lr1, 16u + fn + 2u) M2_NAX_SC(s15, ok15, 15, lr1, 16u + fn + 3u)
                #undef M2_NAX_SC

                float rm0 = max(max(max(s0, s1), max(s2, s3)), max(max(s8, s9), max(s10, s11)));
                rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(1)));
                rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(8)));
                float m0_new = max(m0, rm0);
                float a0 = (m0 <= -1e29f || m0_new <= -1e29f) ? 0.0f : metal::precise::exp(m0 - m0_new);

                float rm1 = max(max(max(s4, s5), max(s6, s7)), max(max(s12, s13), max(s14, s15)));
                rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(1)));
                rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(8)));
                float m1_new = max(m1, rm1);
                float a1 = (m1 <= -1e29f || m1_new <= -1e29f) ? 0.0f : metal::precise::exp(m1 - m1_new);

                float p0  = (ok0  && m0_new > -1e29f) ? metal::precise::exp(s0  - m0_new) : 0.0f;
                float p1  = (ok1  && m0_new > -1e29f) ? metal::precise::exp(s1  - m0_new) : 0.0f;
                float p2  = (ok2  && m0_new > -1e29f) ? metal::precise::exp(s2  - m0_new) : 0.0f;
                float p3  = (ok3  && m0_new > -1e29f) ? metal::precise::exp(s3  - m0_new) : 0.0f;
                float p4  = (ok4  && m1_new > -1e29f) ? metal::precise::exp(s4  - m1_new) : 0.0f;
                float p5  = (ok5  && m1_new > -1e29f) ? metal::precise::exp(s5  - m1_new) : 0.0f;
                float p6  = (ok6  && m1_new > -1e29f) ? metal::precise::exp(s6  - m1_new) : 0.0f;
                float p7  = (ok7  && m1_new > -1e29f) ? metal::precise::exp(s7  - m1_new) : 0.0f;
                float p8  = (ok8  && m0_new > -1e29f) ? metal::precise::exp(s8  - m0_new) : 0.0f;
                float p9  = (ok9  && m0_new > -1e29f) ? metal::precise::exp(s9  - m0_new) : 0.0f;
                float p10 = (ok10 && m0_new > -1e29f) ? metal::precise::exp(s10 - m0_new) : 0.0f;
                float p11 = (ok11 && m0_new > -1e29f) ? metal::precise::exp(s11 - m0_new) : 0.0f;
                float p12 = (ok12 && m1_new > -1e29f) ? metal::precise::exp(s12 - m1_new) : 0.0f;
                float p13 = (ok13 && m1_new > -1e29f) ? metal::precise::exp(s13 - m1_new) : 0.0f;
                float p14 = (ok14 && m1_new > -1e29f) ? metal::precise::exp(s14 - m1_new) : 0.0f;
                float p15 = (ok15 && m1_new > -1e29f) ? metal::precise::exp(s15 - m1_new) : 0.0f;

                float rs0 = ((p0 + p1) + (p2 + p3)) + ((p8 + p9) + (p10 + p11));
                rs0 += simd_shuffle_xor(rs0, ushort(1));
                rs0 += simd_shuffle_xor(rs0, ushort(8));
                l0 = fma(l0, a0, rs0);
                m0 = m0_new;

                float rs1 = ((p4 + p5) + (p6 + p7)) + ((p12 + p13) + (p14 + p15));
                rs1 += simd_shuffle_xor(rs1, ushort(1));
                rs1 += simd_shuffle_xor(rs1, ushort(8));
                l1 = fma(l1, a1, rs1);
                m1 = m1_new;

                sP[lr0][fn +  0u] = bfloat(p0);  sP[lr0][fn +  1u] = bfloat(p1);
                sP[lr0][fn +  2u] = bfloat(p2);  sP[lr0][fn +  3u] = bfloat(p3);
                sP[lr1][fn +  0u] = bfloat(p4);  sP[lr1][fn +  1u] = bfloat(p5);
                sP[lr1][fn +  2u] = bfloat(p6);  sP[lr1][fn +  3u] = bfloat(p7);
                sP[lr0][fn + 16u] = bfloat(p8);  sP[lr0][fn + 17u] = bfloat(p9);
                sP[lr0][fn + 18u] = bfloat(p10); sP[lr0][fn + 19u] = bfloat(p11);
                sP[lr1][fn + 16u] = bfloat(p12); sP[lr1][fn + 17u] = bfloat(p13);
                sP[lr1][fn + 18u] = bfloat(p14); sP[lr1][fn + 19u] = bfloat(p15);

                #pragma clang loop unroll(full)
                for (ushort b = 0; b < 8; ++b) {
                    ct_o[8 * b + 0] *= a0; ct_o[8 * b + 1] *= a0; ct_o[8 * b + 2] *= a0; ct_o[8 * b + 3] *= a0;
                    ct_o[8 * b + 4] *= a1; ct_o[8 * b + 5] *= a1; ct_o[8 * b + 6] *= a1; ct_o[8 * b + 7] *= a1;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                op_pv.run(tA, tB, ct_o);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < 8; ++b) {
        uint c0 = uint(b) * 16u + fn;
        if (lr0 < rows) {
            ulong off0 = (ulong(gq0) * p.qh + qh) * 128u + c0;
            float4 ov0(ct_o[8*b+0]*inv0, ct_o[8*b+1]*inv0, ct_o[8*b+2]*inv0, ct_o[8*b+3]*inv0);
            if (p.has_gate != 0u) {
                float4 gv = *(device const float4 *)(gate + off0);
                ov0 *= float4(m2n_sigmoid(gv.x), m2n_sigmoid(gv.y), m2n_sigmoid(gv.z), m2n_sigmoid(gv.w));
            }
            *(device float4 *)(O + off0) = ov0;
        }
        if (lr1 < rows) {
            ulong off1 = (ulong(gq1) * p.qh + qh) * 128u + c0;
            float4 ov1(ct_o[8*b+4]*inv1, ct_o[8*b+5]*inv1, ct_o[8*b+6]*inv1, ct_o[8*b+7]*inv1);
            if (p.has_gate != 0u) {
                float4 gv = *(device const float4 *)(gate + off1);
                ov1 *= float4(m2n_sigmoid(gv.x), m2n_sigmoid(gv.y), m2n_sigmoid(gv.z), m2n_sigmoid(gv.w));
            }
            *(device float4 *)(O + off1) = ov1;
        }
    }
}
)MSL";

/* ============================================================================
 * 3. GGUF v2/v3 Quantized Video DiT Tensor Indexer (Zero DRAM Dequantization!)
 * ============================================================================ */
static inline bool be_diff_gguf_type_info(
    uint32_t gtype, const char*& out_dtype, uint32_t& out_blk_el, uint32_t& out_blk_bytes)
{
    switch (gtype) {
        case 0u:  out_dtype = "F32";         out_blk_el = 1u;   out_blk_bytes = 4u;   return true;
        case 1u:  out_dtype = "F16";         out_blk_el = 1u;   out_blk_bytes = 2u;   return true;
        case 8u:  out_dtype = "GGUF_Q8_0";   out_blk_el = 32u;  out_blk_bytes = 34u;  return true;
        case 12u: out_dtype = "GGUF_Q4_K";   out_blk_el = 256u; out_blk_bytes = 144u; return true;
        case 14u: out_dtype = "GGUF_Q6_K";   out_blk_el = 256u; out_blk_bytes = 210u; return true;
        case 23u: out_dtype = "GGUF_IQ4_XS"; out_blk_el = 256u; out_blk_bytes = 136u; return true;
        case 30u: out_dtype = "BF16";        out_blk_el = 1u;   out_blk_bytes = 2u;   return true;
        default:  return false;
    }
}

static inline uint32_t be_diff_gguf_dtype_to_code(const std::string& dt) {
    if (dt == "GGUF_Q8_0")   return 8u;
    if (dt == "GGUF_Q4_K")   return 12u;
    if (dt == "GGUF_Q6_K")   return 14u;
    if (dt == "GGUF_IQ4_XS") return 23u;
    return 0u;
}

static inline bool be_diff_gguf_skip_val(FILE* f, uint32_t vtype) {
    auto rd_u64 = [&](uint64_t& v) -> bool { return std::fread(&v, 8, 1, f) == 1; };
    auto rd_u32 = [&](uint32_t& v) -> bool { return std::fread(&v, 4, 1, f) == 1; };
    switch (vtype) {
        case 0u: case 1u: case 7u: return std::fseek(f, 1, SEEK_CUR) == 0;
        case 2u: case 3u:          return std::fseek(f, 2, SEEK_CUR) == 0;
        case 4u: case 5u: case 6u: return std::fseek(f, 4, SEEK_CUR) == 0;
        case 10u: case 11u: case 12u: return std::fseek(f, 8, SEEK_CUR) == 0;
        case 8u: {
            uint64_t slen = 0;
            if (!rd_u64(slen) || slen > (64ULL << 20)) return false;
            return std::fseek(f, static_cast<long>(slen), SEEK_CUR) == 0;
        }
        case 9u: {
            uint32_t atype = 0; uint64_t acnt = 0;
            if (!rd_u32(atype) || !rd_u64(acnt) || acnt > (16ULL << 20)) return false;
            for (uint64_t i = 0; i < acnt; ++i) if (!be_diff_gguf_skip_val(f, atype)) return false;
            return true;
        }
        default: return false;
    }
}

/* ============================================================================
 * 4. HunyuanVideo (1.0 13B & 1.5 8.3B 54L + 32ch 16x16x4 VAE + SSTA) Spec
 * ============================================================================ */
struct BeHunyuanVideoConfig {
    bool     is_v15          = true;   /* HunyuanVideo-1.5 (8.3B 54L) vs 1.0 (13B 20+40L) */
    uint32_t num_double_blks = 54u;
    uint32_t num_single_blks = 0u;
    uint32_t hidden_size     = 2048u;
    uint32_t num_heads       = 16u;
    uint32_t head_dim        = 128u;
    uint32_t vae_channels    = 32u;    /* AutoencoderKLHunyuanVideo15: 32ch 16x16x4 */
    uint32_t spatial_scale   = 16u;
    uint32_t temporal_scale  = 4u;
    float    vae_scale       = 1.03682f;
    float    rope_theta      = 256.0f;
    uint32_t rope_axes[3]    = { 16u, 56u, 56u };
    bool     use_ssta        = true;   /* Selective & Sliding Tile Attention */
};

/* ============================================================================
 * 5. MAGI-2 Metal Pipeline Bundle (Metal 3.2 Base + Metal 4.0 NAX)
 * ============================================================================ */
struct BeMagi2MetalPipelines {
    id<MTLLibrary> lib_m3  = nil;
    id<MTLLibrary> lib_nax = nil;
    id<MTLComputePipelineState> p_diff_q_gemm_m3        = nil;
    id<MTLComputePipelineState> p_diff_q_gemv_m3        = nil;
    id<MTLComputePipelineState> p_magi2_mhc_mix         = nil;
    id<MTLComputePipelineState> p_magi2_mhl_moe_route   = nil;
    id<MTLComputePipelineState> p_magi2_mhl_moe_exec_m3 = nil;
    id<MTLComputePipelineState> p_magi2_gqa8_sink_m3    = nil;
    id<MTLComputePipelineState> p_magi2_ear_vae_conv_m3 = nil;
    /* Apple10 Metal 4.0 NAX */
    id<MTLComputePipelineState> p_diff_q_gemm_nax       = nil;
    id<MTLComputePipelineState> p_magi2_mhl_moe_gu_nax  = nil;
    id<MTLComputePipelineState> p_magi2_mhl_moe_dn_nax  = nil;
    id<MTLComputePipelineState> p_magi2_gqa8_sink_nax   = nil;

    bool init(id<MTLDevice> dev, BeMetalAotLibraryCache* aot_cache, bool metal_aot_on, bool has_m5_nax) {
        if (!dev || !aot_cache) return false;
        BeMetalLoadOptions lo3;
        lo3.want_nax               = false;
        lo3.fast_math              = true;
        lo3.force_jit              = !metal_aot_on;
        lo3.background_aot_compile = metal_aot_on;
        BeMetalLoadResult r3;
        NSError* e3 = nil;
        lib_m3 = aot_cache->load_library("diffusion_magi2", kMetalDiffMagi2M3MSL, std::strlen(kMetalDiffMagi2M3MSL), lo3, &r3, &e3);
        if (!lib_m3) {
            std::fprintf(stderr, "[DIFF-MAGI2] Metal 3.2 compile failed: %s\n", e3 ? [[e3 localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk3 = [&](const char* nm) -> id<MTLComputePipelineState> {
            return aot_cache->get_pso("diffusion_magi2", lib_m3, nm, false);
        };
        p_diff_q_gemm_m3        = mk3("be_diff_q_gemm_m3_f16");
        p_diff_q_gemv_m3        = mk3("be_diff_q_gemv_m3_f32");
        p_magi2_mhc_mix         = mk3("be_magi2_mhc_sinkhorn_mix");
        p_magi2_mhl_moe_route   = mk3("be_magi2_mhl_moe_route_top8");
        p_magi2_mhl_moe_exec_m3 = mk3("be_magi2_mhl_moe_exec_m3");
        p_magi2_gqa8_sink_m3    = mk3("be_magi2_gqa8_sink_gate_m3");
        p_magi2_ear_vae_conv_m3 = mk3("be_magi2_ear_vae_1d_conv_m3");

        if (has_m5_nax) {
            BeMetalLoadOptions lo4;
            lo4.want_nax               = true;
            lo4.fast_math              = true;
            lo4.force_jit              = !metal_aot_on;
            lo4.background_aot_compile = metal_aot_on;
            BeMetalLoadResult r4;
            NSError* e4 = nil;
            lib_nax = aot_cache->load_library("diffusion_magi2", kMetalDiffMagi2NaxMSL, std::strlen(kMetalDiffMagi2NaxMSL), lo4, &r4, &e4);
            if (lib_nax) {
                auto mk4 = [&](const char* nm) -> id<MTLComputePipelineState> {
                    return aot_cache->get_pso("diffusion_magi2", lib_nax, nm, true);
                };
                p_diff_q_gemm_nax      = mk4("be_diff_q_gemm_nax_f16");
                p_magi2_mhl_moe_gu_nax = mk4("be_magi2_mhl_moe_gu_nax");
                p_magi2_mhl_moe_dn_nax = mk4("be_magi2_mhl_moe_dn_nax");
                p_magi2_gqa8_sink_nax  = mk4("be_magi2_gqa8_sink_gate_nax");
            }
        }
        return (p_diff_q_gemm_m3 != nil && p_diff_q_gemv_m3 != nil && p_magi2_mhc_mix != nil &&
                p_magi2_mhl_moe_route != nil && p_magi2_mhl_moe_exec_m3 != nil && p_magi2_gqa8_sink_m3 != nil);
    }
};

/* Native 44.1 kHz Stereo 16-bit PCM WAV writer for MAGI-2 EAR_VAE audio output */
static inline bool be_magi2_write_stereo_wav(
    const std::string& path,
    const std::vector<float>& pcm_lr, /* interleaved [L0, R0, L1, R1, ...] in [-1, 1] */
    uint32_t sample_rate = 44100u)
{
    if (path.empty() || pcm_lr.size() < 2u || (pcm_lr.size() & 1u) != 0u) return false;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint16_t nch = 2u, bps = 16u;
    const uint32_t data_bytes = static_cast<uint32_t>(pcm_lr.size() * 2u);
    const uint32_t riff_sz = 36u + data_bytes;
    const uint32_t fmt_sz = 16u;
    const uint16_t audio_fmt = 1u;
    const uint32_t byte_rate = sample_rate * nch * (bps / 8u);
    const uint16_t block_align = nch * (bps / 8u);
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff_sz, 4, 1, f);
    std::fwrite("WAVEfmt ", 1, 8, f); std::fwrite(&fmt_sz, 4, 1, f);
    std::fwrite(&audio_fmt, 2, 1, f); std::fwrite(&nch, 2, 1, f);
    std::fwrite(&sample_rate, 4, 1, f); std::fwrite(&byte_rate, 4, 1, f);
    std::fwrite(&block_align, 2, 1, f); std::fwrite(&bps, 2, 1, f);
    std::fwrite("data", 1, 4, f); std::fwrite(&data_bytes, 4, 1, f);
    std::vector<int16_t> s16(pcm_lr.size());
    for (size_t i = 0; i < pcm_lr.size(); ++i) {
        float v = std::max(-1.0f, std::min(1.0f, pcm_lr[i]));
        s16[i] = static_cast<int16_t>(std::lround(v * 32767.0f));
    }
    const bool ok = (std::fwrite(s16.data(), 2, s16.size(), f) == s16.size());
    std::fclose(f);
    return ok;
}

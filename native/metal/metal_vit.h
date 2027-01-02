#pragma once
/*
 * metal_vit.h — Native Apple Silicon Metal Vision-Language ViT Encoder (M1-M5 Universal).
 *
 * Clean-room Metal 3 (`simdgroup_half8x8 -> float8x8`, <= 8 KiB TG SRAM, 0 B alloca)
 * single-CommandBuffer ViT encoder supporting Qwen3.5-VL / Qwen3-VL (`vision_tower.*`):
 *   - 3D Patch Embed (`[1024, tp, ps, ps, 3]` -> linear GEMM in merge order)
 *   - Bilinear `pos_embed` grid interpolation (`48x48` -> arbitrary `(grid_h, grid_w)`)
 *   - 2D Vision Rotary Embeddings (`row` + `col` half-dim frequencies, `theta = 10000`)
 *   - 24-Layer ViT (LayerNorm, QKV + 2D RoPE, Bidirectional FlashAttention HD=64, GELU-tanh MLP)
 *   - Spatial 2x2 PatchMerger (`norm -> [N/4, 4096] -> fc1 + GELU -> fc2 -> [N/4, H_llm]`)
 *   - Zero-copy GPU scatter into LLM `b_x` at `image_token_id` + 64-bit `media_hash` for
 *     prefix-cache isolation across distinct images and 0-ULP multi-turn cache hits on the same image.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const char* kMetalVitMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float vt_bf16(uint16_t raw) { return as_type<float>(uint32_t(raw) << 16u); }
inline float vt_gelu_tanh(float x) {
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + metal::precise::tanh(0.7978845608f * (x + 0.044715f * x3)));
}
inline float vt_gelu_exact(float x) {
    /* Fast high-precision erf approximation matching GELU() to <1.5e-7 */
    float ax = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_v = 1.0f - poly * metal::precise::exp(-ax * ax);
    if (x < 0.0f) erf_v = -erf_v;
    return 0.5f * x * (1.0f + erf_v);
}

/* 1. Fused LayerNorm & RMSNorm [M, D] (0 B alloca, <= 64 B TG SRAM, 1024 MaxT) */
struct VitLnP { uint M; uint D; float eps; uint has_bias; };
kernel void be_vit_layernorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant VitLnP &p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm_m[8], sm_v[8];
    device const float *xr = x + ulong(m) * p.D;
    device float *yr = y + ulong(m) * p.D;
    float s1 = 0.0f, s2 = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float v = xr[d];
        s1 += v; s2 = fma(v, v, s2);
    }
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    if (lane == 0u) { sm_m[sg] = s1; sm_v[sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tm = simd_sum((lane < 8u) ? sm_m[lane] : 0.0f) / float(p.D);
        float tv = simd_sum((lane < 8u) ? sm_v[lane] : 0.0f) / float(p.D) - tm * tm;
        if (lane == 0u) { sm_m[0] = tm; sm_v[0] = rsqrt(max(tv, 0.0f) + p.eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm_m[0], inv = sm_v[0];
    for (uint d = tid; d < p.D; d += 256u) {
        float bv = (p.has_bias != 0u) ? b[d] : 0.0f;
        yr[d] = fma((xr[d] - mean) * inv, w[d], bv);
    }
}

struct VitRmsP { uint M; uint D; float eps; };
kernel void be_vit_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant VitRmsP &p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm_v[8];
    device const float *xr = x + ulong(m) * p.D;
    device float *yr = y + ulong(m) * p.D;
    float s2 = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float v = xr[d];
        s2 = fma(v, v, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sm_v[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = simd_sum((lane < 8u) ? sm_v[lane] : 0.0f) / float(p.D);
        if (lane == 0u) sm_v[0] = rsqrt(max(tv, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm_v[0];
    for (uint d = tid; d < p.D; d += 256u) {
        yr[d] = xr[d] * inv * w[d];
    }
}

/* 2. Universal M1-M5 BF16 Tiled GEMM (BM=32, BN=64, BK=32, 6,912 B <= 8 KiB TG SRAM, 0 B alloca!)
 *    act_mode: 0=none, 1=gelu_tanh, 2=gelu_exact, 3=add_residual(y += out) */
struct VitGemmP { uint M; uint N; uint K; uint has_bias; uint act_mode; };
kernel void be_vit_linear_bf16_h8x8(
    device const float *x [[buffer(0)]],        /* [M, K] */
    device const uint16_t *w [[buffer(1)]],     /* [N, K] BF16 */
    device const float *bias [[buffer(2)]],     /* [N] */
    device float *y [[buffer(3)]],              /* [M, N] */
    constant VitGemmP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[32 * 36] __attribute__((aligned(16))); /* 2,304 B */
    threadgroup half sW[64 * 36] __attribute__((aligned(16))); /* 4,608 B -> Total 6,912 B <= 8 KiB! */
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    uint sg_m = sg >> 1u, sg_n = sg & 1u;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        /* 32-lane row-coalesced loads into sX[32][36] and sW[64][36] -> 0 bank conflicts! */
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5u, k = idx & 31u;
            uint gm = m0 + r, gk = k0 + k;
            float xv = (gm < p.M && gk < p.K) ? x[ulong(gm) * p.K + gk] : 0.0f;
            sX[r * 36u + k] = half(clamp(xv, -65504.0f, 65504.0f));
        }
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint r = idx >> 5u, k = idx & 31u;
            uint gn = n0 + r, gk = k0 + k;
            float wv = (gn < p.N && gk < p.K) ? vt_bf16(w[ulong(gn) * p.K + gk]) : 0.0f;
            sW[r * 36u + k] = half(clamp(wv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, sX + (sg_m * 16u + 0u) * 36u + ks, 36u);
            simdgroup_load(ma1, sX + (sg_m * 16u + 8u) * 36u + ks, 36u);
            simdgroup_load(mb0, sW + (sg_n * 32u + 0u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb1, sW + (sg_n * 32u + 8u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb2, sW + (sg_n * 32u + 16u) * 36u + ks, 36u, ulong2(0), true);
            simdgroup_load(mb3, sW + (sg_n * 32u + 24u) * 36u + ks, 36u, ulong2(0), true);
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
    #define VT_ST(ACC, OM, ON) do { \
        simdgroup_store((ACC), sEdge + sg * 64u, 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint e = lane; e < 64u; e += 32u) { \
            uint r = e >> 3u, c = e & 7u; \
            uint gm = (OM) + r, gc = (ON) + c; \
            if (gm < p.M && gc < p.N) { \
                float val = sEdge[sg * 64u + e]; \
                if (p.has_bias != 0u) val += bias[gc]; \
                if (p.act_mode == 1u) val = vt_gelu_tanh(val); \
                else if (p.act_mode == 2u) val = vt_gelu_exact(val); \
                ulong oi = ulong(gm) * p.N + gc; \
                if (p.act_mode == 3u) y[oi] += val; \
                else                  y[oi]  = val; \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    VT_ST(c00, om0, on0 + 0u);  VT_ST(c01, om0, on0 + 8u);
    VT_ST(c02, om0, on0 + 16u); VT_ST(c03, om0, on0 + 24u);
    VT_ST(c10, om1, on0 + 0u);  VT_ST(c11, om1, on0 + 8u);
    VT_ST(c12, om1, on0 + 16u); VT_ST(c13, om1, on0 + 24u);
    #undef VT_ST
}

/* 3. Split QKV [N, 3*D] -> Q, K, V [N, H, HD] + apply 2D Vision Rotary Embeddings (rotate-half)! */
struct VitRopeP { uint N; uint H; uint HD; };
kernel void be_vit_qkv_rope2d(
    device const float *qkv [[buffer(0)]],   /* [N, 3 * H * HD] */
    device const float *cos_t [[buffer(1)]], /* [N, HD/2] */
    device const float *sin_t [[buffer(2)]], /* [N, HD/2] */
    device float *q_out [[buffer(3)]],       /* [N, H, HD] */
    device float *k_out [[buffer(4)]],       /* [N, H, HD] */
    device float *v_out [[buffer(5)]],       /* [N, H, HD] */
    constant VitRopeP &p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x, h = gid.y, n = gid.z;
    uint half_d = p.HD >> 1u;
    if (d >= half_d || h >= p.H || n >= p.N) return;
    uint D = p.H * p.HD;
    ulong src_base = ulong(n) * 3u * D + ulong(h) * p.HD;
    ulong dst_base = (ulong(n) * p.H + h) * p.HD;
    float c = cos_t[ulong(n) * half_d + d];
    float s = sin_t[ulong(n) * half_d + d];
    float q0 = qkv[src_base + d],           q1 = qkv[src_base + half_d + d];
    float k0 = qkv[src_base + D + d],       k1 = qkv[src_base + D + half_d + d];
    q_out[dst_base + d]          = q0 * c - q1 * s;
    q_out[dst_base + half_d + d] = q1 * c + q0 * s;
    k_out[dst_base + d]          = k0 * c - k1 * s;
    k_out[dst_base + half_d + d] = k1 * c + k0 * s;
    v_out[dst_base + d]          = qkv[src_base + 2u * D + d];
    v_out[dst_base + half_d + d] = qkv[src_base + 2u * D + half_d + d];
}

/* 4. Universal M1-M5 Bidirectional ViT FlashAttention (HD == 64, BM=16, BK=32, 7,680 B <= 8 KiB TG SRAM, 0 B alloca!) */
struct VitAttnP { uint N; uint H; uint HD; float scale; uint d_out_base; };
kernel void be_vit_flash_attn_d64_h8x8(
    device const float *Q [[buffer(0)]],   /* [N, H, 64] */
    device const float *K [[buffer(1)]],   /* [N, H, 64] */
    device const float *V [[buffer(2)]],   /* [N, H, 64] */
    device float *O [[buffer(3)]],         /* [N, H, 64] */
    constant VitAttnP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[32 * 68] __attribute__((aligned(16))); /* 4,352 B (aliases sS[512] + sDiag[128] and sOut[512]) */
    threadgroup half sQ[16 * 68] __attribute__((aligned(16)));  /* 2,176 B */
    threadgroup half sP[16 * 36] __attribute__((aligned(16)));  /* 1,152 B -> Total 7,680 B <= 8 KiB! */
    uint q0 = tgid.x * 16u, h = tgid.y;
    if (q0 >= p.N || h >= p.H) return;

    /* Load Q[q0..q0+15, h, 0..63] ONCE into sQ (32-lane row-coalesced -> 0 bank conflicts!) */
    for (uint idx = tid; idx < 1024u; idx += 256u) {
        uint qr = idx >> 6u, qc = idx & 63u;
        float qv = (q0 + qr < p.N) ? Q[(ulong(q0 + qr) * p.H + h) * 64u + qc] : 0.0f;
        sQ[qr * 68u + qc] = half(clamp(qv, -65504.0f, 65504.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0(0.0f), o1(0.0f);
    float m_max0 = -INFINITY, l_sum0 = 0.0f;
    float m_max1 = -INFINITY, l_sum1 = 0.0f;

    uint sg_m = sg >> 2u, sg_c = sg & 3u;

    for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
        /* Load K[k0..k0+31, h, 0..63] into sKV (32-lane row-coalesced -> 0 bank conflicts!) */
        for (uint idx = tid; idx < 2048u; idx += 256u) {
            uint kr = idx >> 6u, kc = idx & 63u;
            float kv = (k0 + kr < p.N) ? K[(ulong(k0 + kr) * p.H + h) * 64u + kc] : 0.0f;
            sKV[kr * 68u + kc] = half(clamp(kv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sc_acc(0.0f);
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 mq, mk;
            simdgroup_load(mq, sQ + (sg_m * 8u) * 68u + ks, 68u);
            simdgroup_load(mk, sKV + (sg_c * 8u) * 68u + ks, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(sc_acc, mq, mk, sc_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float *sS = (threadgroup float *)sKV;   /* [16][36] = 576 floats (2,304 B) */
        threadgroup float *sDiag = sS + 576u;               /* 128 floats (512 B) -> 2,816 B <= 4,352 B */
        simdgroup_store(sc_acc, sS + (sg_m * 8u) * 36u + sg_c * 8u, 36u);
        if (tid < 128u) sDiag[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kpos = k0 + lane;
        #define VT_SM(ROW_OFF, MMAX, LSUM, DIAG_OFF) do { \
            float score = sS[(ROW_OFF) * 36u + lane] * p.scale; \
            bool valid = (q0 + (ROW_OFF) < p.N) && (kpos < p.N); \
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
        VT_SM(sg,      m_max0, l_sum0, 0u);
        VT_SM(sg + 8u, m_max1, l_sum1, 64u);
        #undef VT_SM
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 m_alp0, m_alp1, m_tmp;
        simdgroup_load(m_alp0, sDiag, 8u);
        simdgroup_load(m_alp1, sDiag + 64u, 8u);
        simdgroup_multiply(m_tmp, m_alp0, o0); o0 = m_tmp;
        simdgroup_multiply(m_tmp, m_alp1, o1); o1 = m_tmp;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Load V[k0..k0+31, h, 0..63] into sKV (32-lane row-coalesced -> 0 bank conflicts!) */
        for (uint idx = tid; idx < 2048u; idx += 256u) {
            uint kr = idx >> 6u, kc = idx & 63u;
            float vv = (k0 + kr < p.N) ? V[(ulong(k0 + kr) * p.H + h) * 64u + kc] : 0.0f;
            sKV[kr * 68u + kc] = half(clamp(vv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 mp0, mp1, mv;
            simdgroup_load(mv,  sKV + ks * 68u + sg * 8u, 68u);
            simdgroup_load(mp0, sP + ks, 36u);
            simdgroup_load(mp1, sP + 8u * 36u + ks, 36u);
            simdgroup_multiply_accumulate(o0, mp0, mv, o0);
            simdgroup_multiply_accumulate(o1, mp1, mv, o1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

    simdgroup_multiply(m_out, m_inv0, o0);
    simdgroup_store(m_out, sOut + sg * 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64u; e += 32u) {
        uint r = e >> 3u, c = e & 7u;
        if (q0 + r < p.N) O[(ulong(q0 + r) * p.H + h) * 64u + sg * 8u + c] = sOut[sg * 64u + e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_multiply(m_out, m_inv1, o1);
    simdgroup_store(m_out, sOut + sg * 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64u; e += 32u) {
        uint r = e >> 3u, c = e & 7u;
        if (q0 + 8u + r < p.N) O[(ulong(q0 + 8u + r) * p.H + h) * 64u + sg * 8u + c] = sOut[sg * 64u + e];
    }
}

/* 4b. General Bidirectional ViT FlashAttention for arbitrary HD (incl. HD=72 SigLIP & HD > 128 via d_out_base slicing; 2,112 B <= 8 KiB GOLD, 0 B alloca, MaxT=1024!) */
kernel void be_vit_flash_attn_gen(
    device const float *Q [[buffer(0)]],   /* [N, H, HD] */
    device const float *K [[buffer(1)]],   /* [N, H, HD] */
    device const float *V [[buffer(2)]],   /* [N, H, HD] */
    device float *O [[buffer(3)]],         /* [N, H, HD] */
    constant VitAttnP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sKV[8][132] __attribute__((aligned(16))); /* 2,112 B <= 8 KiB GOLD! */
    uint q_idx = tgid.x * 4u + sg;
    uint h = tgid.y;
    if (h >= p.H || p.N == 0u || p.d_out_base >= p.HD) return;
    bool q_ok = (q_idx < p.N);
    uint out_cd = min(128u, p.HD - p.d_out_base);
    uint od0 = lane, od1 = lane + 32u, od2 = lane + 64u, od3 = lane + 96u;
    bool oh0 = (od0 < out_cd), oh1 = (od1 < out_cd), oh2 = (od2 < out_cd), oh3 = (od3 < out_cd);
    ulong qb = (ulong(min(q_idx, p.N - 1u)) * p.H + h) * p.HD;
    float pq0 = (q_ok && p.HD <= 128u && lane < p.HD)        ? Q[qb + lane]        : 0.0f;
    float pq1 = (q_ok && p.HD <= 128u && lane + 32u < p.HD)  ? Q[qb + lane + 32u]  : 0.0f;
    float pq2 = (q_ok && p.HD <= 128u && lane + 64u < p.HD)  ? Q[qb + lane + 64u]  : 0.0f;
    float pq3 = (q_ok && p.HD <= 128u && lane + 96u < p.HD)  ? Q[qb + lane + 96u]  : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;

    for (uint k0 = 0u; k0 < p.N; k0 += 8u) {
        uint bk = min(8u, p.N - k0);
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;

        for (uint db = 0u; db < p.HD; db += 128u) {
            uint cd = min(128u, p.HD - db);
            for (uint r = 0u; r < bk; ++r) {
                if (tid < cd) {
                    float kv = K[(ulong(k0 + r) * p.H + h) * p.HD + db + tid];
                    sKV[r][tid] = half(clamp(kv, -65504.0f, 65504.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool h0 = (lane < cd), h1 = (lane + 32u < cd), h2 = (lane + 64u < cd), h3 = (lane + 96u < cd);
            float q0 = (p.HD <= 128u) ? pq0 : ((q_ok && h0) ? Q[qb + db + lane]       : 0.0f);
            float q1 = (p.HD <= 128u) ? pq1 : ((q_ok && h1) ? Q[qb + db + lane + 32u] : 0.0f);
            float q2 = (p.HD <= 128u) ? pq2 : ((q_ok && h2) ? Q[qb + db + lane + 64u] : 0.0f);
            float q3 = (p.HD <= 128u) ? pq3 : ((q_ok && h3) ? Q[qb + db + lane + 96u] : 0.0f);
            #define VT_GEN_SC(R, OUT_SC) do { \
                if ((R) < bk && q_ok) { \
                    float dp = 0.0f; \
                    if (h0) dp = fma(q0, float(sKV[(R)][lane]), dp); \
                    if (h1) dp = fma(q1, float(sKV[(R)][lane + 32u]), dp); \
                    if (h2) dp = fma(q2, float(sKV[(R)][lane + 64u]), dp); \
                    if (h3) dp = fma(q3, float(sKV[(R)][lane + 96u]), dp); \
                    (OUT_SC) += simd_sum(dp); \
                } \
            } while (0)
            VT_GEN_SC(0u, sc0); VT_GEN_SC(1u, sc1); VT_GEN_SC(2u, sc2); VT_GEN_SC(3u, sc3);
            VT_GEN_SC(4u, sc4); VT_GEN_SC(5u, sc5); VT_GEN_SC(6u, sc6); VT_GEN_SC(7u, sc7);
            #undef VT_GEN_SC
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        sc0 = (0u < bk && q_ok) ? (sc0 * p.scale) : -INFINITY;
        sc1 = (1u < bk && q_ok) ? (sc1 * p.scale) : -INFINITY;
        sc2 = (2u < bk && q_ok) ? (sc2 * p.scale) : -INFINITY;
        sc3 = (3u < bk && q_ok) ? (sc3 * p.scale) : -INFINITY;
        sc4 = (4u < bk && q_ok) ? (sc4 * p.scale) : -INFINITY;
        sc5 = (5u < bk && q_ok) ? (sc5 * p.scale) : -INFINITY;
        sc6 = (6u < bk && q_ok) ? (sc6 * p.scale) : -INFINITY;
        sc7 = (7u < bk && q_ok) ? (sc7 * p.scale) : -INFINITY;

        for (uint r = 0u; r < bk; ++r) {
            if (tid < out_cd) {
                float vv = V[(ulong(k0 + r) * p.H + h) * p.HD + p.d_out_base + tid];
                sKV[r][tid] = half(clamp(vv, -65504.0f, 65504.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_ok) {
            float bmax = max(max(max(sc0, sc1), max(sc2, sc3)), max(max(sc4, sc5), max(sc6, sc7)));
            float nm = max(m_max, bmax);
            float alp = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - nm);
            l_sum *= alp; a0 *= alp; a1 *= alp; a2 *= alp; a3 *= alp;
            #define VT_GEN_ACC(R, SCV) do { \
                if ((R) < bk) { \
                    float pv = metal::precise::exp((SCV) - nm); \
                    l_sum += pv; \
                    if (oh0) a0 = fma(pv, float(sKV[(R)][od0]), a0); \
                    if (oh1) a1 = fma(pv, float(sKV[(R)][od1]), a1); \
                    if (oh2) a2 = fma(pv, float(sKV[(R)][od2]), a2); \
                    if (oh3) a3 = fma(pv, float(sKV[(R)][od3]), a3); \
                } \
            } while (0)
            VT_GEN_ACC(0u, sc0); VT_GEN_ACC(1u, sc1); VT_GEN_ACC(2u, sc2); VT_GEN_ACC(3u, sc3);
            VT_GEN_ACC(4u, sc4); VT_GEN_ACC(5u, sc5); VT_GEN_ACC(6u, sc6); VT_GEN_ACC(7u, sc7);
            #undef VT_GEN_ACC
            m_max = nm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_ok) {
        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        if (oh0) O[qb + p.d_out_base + od0] = a0 * inv;
        if (oh1) O[qb + p.d_out_base + od1] = a1 * inv;
        if (oh2) O[qb + p.d_out_base + od2] = a2 * inv;
        if (oh3) O[qb + p.d_out_base + od3] = a3 * inv;
    }
}

/* 5. Zero-Copy GPU Visual Token Scatter into LLM b_x [M, H_llm] at matching image_token_id positions! */
struct VitScatterP { uint M; uint H; uint vis_start; uint vis_count; int32_t img_tok_id; };
kernel void be_vit_scatter_emb(
    device const int32_t *toks [[buffer(0)]],    /* [M] */
    device const float *vis_emb [[buffer(1)]],   /* [vis_tot, H] */
    device float *b_x [[buffer(2)]],             /* [M, H] */
    constant VitScatterP &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.H || m >= p.M) return;
    if (toks[m] != p.img_tok_id) return;
    /* Count how many image tokens appeared in toks[0..m-1] (M <= 512, tiny uniform scan!) */
    uint vi = p.vis_start;
    for (uint j = 0u; j < m; ++j) if (toks[j] == p.img_tok_id) ++vi;
    if (vi < p.vis_count) {
        b_x[ulong(m) * p.H + d] = vis_emb[ulong(vi) * p.H + d];
    }
}

/* 6. Gemma-4 GeGLU elementwise multiply (`y[i] = gelu_tanh(gate[i]) * up[i]`) & residual add */
struct VitElemP { uint N; };
kernel void be_vit_geglu_mul(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant VitElemP &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.N) return;
    out[gid] = vt_gelu_tanh(gate[gid]) * up[gid];
}

kernel void be_vit_add_residual(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant VitElemP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.N) return;
    dst[gid] += src[gid];
}
)MSL";

struct MetalVitBlock {
    id<MTLBuffer> norm1_w = nil, norm1_b = nil;
    id<MTLBuffer> post_attn_norm_w = nil, post_attn_norm_b = nil;
    id<MTLBuffer> qkv_w = nil,   qkv_b = nil;
    id<MTLBuffer> proj_w = nil,  proj_b = nil;
    id<MTLBuffer> norm2_w = nil, norm2_b = nil;
    id<MTLBuffer> post_ffn_norm_w = nil, post_ffn_norm_b = nil;
    id<MTLBuffer> fc1_w = nil,   fc1_b = nil;
    id<MTLBuffer> up_w = nil,    up_b = nil; /* Optional GeGLU up_proj (Gemma-4 vision) */
    id<MTLBuffer> fc2_w = nil,   fc2_b = nil;
    bool norm1_is_rms = false, norm2_is_rms = false;
    bool post_attn_is_rms = true, post_ffn_is_rms = true;
    bool is_geglu = false;
};

struct BeMetalVitEncoder {
    bool loaded = false;
    bool is_siglip = false;
    bool is_gemma4_vit = false;
    bool pos_table_is_factorized_2d = false;
    bool patch_is_chw = false;
    bool use_rope2d = true;
    bool merger_post_concat_norm = false;
    bool has_post_ln = false;
    bool post_ln_is_rms = false;
    bool merger_norm_is_rms = false;
    bool has_two_layer_merger = true;
    uint32_t depth = 0, hidden = 0, inter = 0, num_heads = 0, head_dim = 0;
    uint32_t patch_size = 16, temp_patch = 2, merge_size = 2, out_hidden = 0;
    uint32_t num_pos_emb = 2304, grid_side = 48, pos_table_dim = 0;
    float ln_eps = 1e-6f;
    float rms_eps = 1e-6f;
    int32_t image_token_id = 248056;
    uint32_t cur_vis_tokens = 0;
    uint32_t cur_vis_cursor = 0;
    uint64_t cur_media_hash = 0;

    id<MTLBuffer> patch_w = nil, patch_b = nil;
    std::vector<float> pos_embed_f32; /* [num_pos_emb, hidden] or factorized [2, pos_table_dim, hidden] */
    std::vector<MetalVitBlock> blocks;
    id<MTLBuffer> post_ln_w = nil, post_ln_b = nil;
    id<MTLBuffer> merger_norm_w = nil, merger_norm_b = nil;
    id<MTLBuffer> merger_fc1_w = nil,  merger_fc1_b = nil;
    id<MTLBuffer> merger_fc2_w = nil,  merger_fc2_b = nil;
    id<MTLBuffer> b_vis_emb = nil; /* [cur_vis_tokens, out_hidden] GPU VRAM embeddings! */

    id<MTLComputePipelineState> p_ln = nil;
    id<MTLComputePipelineState> p_rms = nil;
    id<MTLComputePipelineState> p_gemm = nil;
    id<MTLComputePipelineState> p_qkv_rope = nil;
    id<MTLComputePipelineState> p_attn_d64 = nil;
    id<MTLComputePipelineState> p_attn_gen = nil;
    id<MTLComputePipelineState> p_scatter = nil;
    id<MTLComputePipelineState> p_geglu = nil;
    id<MTLComputePipelineState> p_add_res = nil;

    static uint64_t fnv1a_mix(uint64_t h, const void* data, size_t len) {
        const uint8_t* p = (const uint8_t*)data;
        for (size_t i = 0; i < len; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
        return h;
    }

    bool init_pipelines(id<MTLDevice> dev) {
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalVitMSL]
                                               options:[[MTLCompileOptions alloc] init]
                                                 error:&err];
        if (!lib) {
            fprintf(stderr, "kMetalVitMSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            return fn ? [dev newComputePipelineStateWithFunction:fn error:nil] : nil;
        };
        p_ln       = mk("be_vit_layernorm");
        p_rms      = mk("be_vit_rmsnorm");
        p_gemm     = mk("be_vit_linear_bf16_h8x8");
        p_qkv_rope = mk("be_vit_qkv_rope2d");
        p_attn_d64 = mk("be_vit_flash_attn_d64_h8x8");
        p_attn_gen = mk("be_vit_flash_attn_gen");
        p_scatter  = mk("be_vit_scatter_emb");
        p_geglu    = mk("be_vit_geglu_mul");
        p_add_res  = mk("be_vit_add_residual");
        return (p_ln && p_rms && p_gemm && p_qkv_rope && p_attn_d64 && p_attn_gen && p_scatter && p_geglu && p_add_res);
    }

    template <typename TensorMap, typename LoadBufFn, typename LoadVecFn, typename ElemFn>
    bool load_qwen35_vit(
        id<MTLDevice> dev, const TensorMap& ts,
        uint32_t v_depth, uint32_t v_hidden, uint32_t v_inter, uint32_t v_heads,
        uint32_t v_ps, uint32_t v_tp, uint32_t v_merge, uint32_t v_out_h,
        uint32_t v_npos, int32_t v_img_tok,
        LoadBufFn&& load_bf16_raw, LoadVecFn&& load_f32_vec, ElemFn&& read_f32_host,
        uint64_t& tot_bytes,
        float v_ln_eps = 0.0f)
    {
        std::string vp;
        std::string patch_w_key;
        std::string patch_b_key;
        bool siglip_arch = false;
        bool gemma4_arch = false;
        const char* pfx_cands[] = {
            "vision_tower.vision_model",
            "vision_tower",
            "model.vision_tower.vision_model",
            "model.vision_tower",
            "vision_encoder",
            "vision_model",
            "visual",
            "model.visual",
            "vpm"
        };
        for (const char* cand : pfx_cands) {
            std::string c(cand);
            if (ts.count(c + ".patch_embed.proj.weight")) {
                vp = c;
                patch_w_key = c + ".patch_embed.proj.weight";
                patch_b_key = c + ".patch_embed.proj.bias";
                siglip_arch = false;
                break;
            }
            if (ts.count(c + ".patch_embedder.input_proj.weight") ||
                ts.count(c + ".patch_embedder.input_proj.linear.weight")) {
                vp = c;
                const bool clip_p = ts.count(c + ".patch_embedder.input_proj.linear.weight") != 0u;
                patch_w_key = clip_p ? (c + ".patch_embedder.input_proj.linear.weight")
                                     : (c + ".patch_embedder.input_proj.weight");
                patch_b_key = clip_p ? (c + ".patch_embedder.input_proj.linear.bias")
                                     : (c + ".patch_embedder.input_proj.bias");
                siglip_arch = true;
                gemma4_arch = true;
                break;
            }
            if (ts.count(c + ".embeddings.patch_embedding.weight")) {
                vp = c;
                patch_w_key = c + ".embeddings.patch_embedding.weight";
                patch_b_key = c + ".embeddings.patch_embedding.bias";
                siglip_arch = true;
                break;
            }
        }
        if (vp.empty() || v_depth == 0u || v_hidden == 0u || v_heads == 0u) return false;
        if (!init_pipelines(dev)) return false;

        /* Resolve HF/MLX linear weights supporting both standard `*.weight` and Gemma-4 `ClippableLinear` (`*.linear.weight`). */
        auto resolve_lin_w = [&](const std::string& base) -> id<MTLBuffer> {
            if (ts.count(base + ".linear.weight")) return load_bf16_raw(base + ".linear.weight");
            if (ts.count(base + ".weight"))        return load_bf16_raw(base + ".weight");
            return nil;
        };
        auto resolve_lin_b = [&](const std::string& base) -> id<MTLBuffer> {
            if (ts.count(base + ".linear.bias")) return load_f32_vec(base + ".linear.bias");
            if (ts.count(base + ".bias"))        return load_f32_vec(base + ".bias");
            return nil;
        };
        auto has_lin = [&](const std::string& base) -> bool {
            return ts.count(base + ".linear.weight") != 0u || ts.count(base + ".weight") != 0u;
        };

        is_siglip = siglip_arch;
        is_gemma4_vit = gemma4_arch;
        pos_table_is_factorized_2d = false;
        pos_table_dim = 0u;
        use_rope2d = !is_siglip || is_gemma4_vit;
        ln_eps  = (v_ln_eps > 0.0f) ? v_ln_eps : (is_siglip ? 1e-5f : 1e-6f);
        rms_eps = (v_ln_eps > 0.0f) ? v_ln_eps : 1e-6f;
        depth = v_depth; hidden = v_hidden; inter = v_inter; num_heads = v_heads;
        head_dim = hidden / num_heads;
        patch_size = v_ps;
        temp_patch = is_siglip ? 1u : v_tp;
        merge_size = v_merge;
        out_hidden = v_out_h;
        num_pos_emb = v_npos;
        image_token_id = v_img_tok;

        /* Auto-detect CHW ([D, 3, ...]) vs HWC ([D, ..., 3]) and 2D vs 3D temp_patch directly from patch weight shape! */
        patch_is_chw = is_siglip && !is_gemma4_vit;
        auto pit = ts.find(patch_w_key);
        if (pit != ts.end()) {
            const auto& psh = pit->second.shape;
            if (psh.size() >= 3u && psh[1] == 3u) patch_is_chw = true;
            else if (!psh.empty() && psh.back() == 3u) patch_is_chw = false;
            if (psh.size() == 2u || psh.size() == 4u) temp_patch = 1u;
            else if (psh.size() == 5u) {
                uint32_t det_tp = (uint32_t)(patch_is_chw ? psh[2] : psh[1]);
                if (det_tp > 0u) temp_patch = det_tp;
            }
        }

        if (is_siglip) {
            patch_w = load_bf16_raw(patch_w_key);
            patch_b = ts.count(patch_b_key) ? load_f32_vec(patch_b_key) : nil;
            if (!patch_w) return false;
            std::string pos_key;
            if (ts.count(vp + ".patch_embedder.position_embedding_table")) {
                pos_key = vp + ".patch_embedder.position_embedding_table";
            } else if (ts.count(vp + ".patch_embedder.position_embedding_table.weight")) {
                pos_key = vp + ".patch_embedder.position_embedding_table.weight";
            } else if (ts.count(vp + ".position_embedding_table")) {
                pos_key = vp + ".position_embedding_table";
            } else if (ts.count(vp + ".embeddings.position_embedding.weight")) {
                pos_key = vp + ".embeddings.position_embedding.weight";
            }
            if (!pos_key.empty()) {
                read_f32_host(pos_key, pos_embed_f32);
                auto posit = ts.find(pos_key);
                if (posit != ts.end() && posit->second.shape.size() == 3u && posit->second.shape[0] == 2u && hidden > 0u) {
                    /* Gemma-4 factorized 2D position_embedding_table [2, max_pos_dim, hidden] */
                    pos_table_is_factorized_2d = true;
                    pos_table_dim = (uint32_t)posit->second.shape[1];
                    grid_side = pos_table_dim;
                } else if (hidden > 0u && pos_embed_f32.size() >= hidden) {
                    num_pos_emb = (uint32_t)(pos_embed_f32.size() / hidden);
                    grid_side = (uint32_t)std::lround(std::sqrt((double)num_pos_emb));
                }
            } else {
                grid_side = (uint32_t)std::lround(std::sqrt((double)num_pos_emb));
            }
            auto cat3_buf = [&](id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c) -> id<MTLBuffer> {
                if (!a || !b || !c) return nil;
                size_t la = [a length], lb = [b length], lc = [c length];
                id<MTLBuffer> out = [dev newBufferWithLength:(la + lb + lc) options:MTLResourceStorageModeShared];
                if (!out) return nil;
                uint8_t* dst = (uint8_t*)[out contents];
                memcpy(dst,           [a contents], la);
                memcpy(dst + la,      [b contents], lb);
                memcpy(dst + la + lb, [c contents], lc);
                return out;
            };
            std::string layer_prefix = ts.count(vp + ".encoder.layers.0.self_attn.q_proj.linear.weight")
                || ts.count(vp + ".encoder.layers.0.self_attn.q_proj.weight")
                ? (vp + ".encoder.layers.") : (vp + ".layers.");
            blocks.resize(depth);
            for (uint32_t li = 0u; li < depth; ++li) {
                std::string bp = layer_prefix + std::to_string(li);
                auto& b = blocks[li];
                if (ts.count(bp + ".input_layernorm.weight")) {
                    b.norm1_w = load_f32_vec(bp + ".input_layernorm.weight");
                    b.norm1_b = load_f32_vec(bp + ".input_layernorm.bias");
                    b.norm1_is_rms = (b.norm1_w != nil && b.norm1_b == nil);
                } else {
                    bool rms1 = ts.count(bp + ".rms_norm1.weight") != 0u;
                    b.norm1_w = rms1 ? load_f32_vec(bp + ".rms_norm1.weight") : load_f32_vec(bp + ".layer_norm1.weight");
                    b.norm1_b = rms1 ? nil : load_f32_vec(bp + ".layer_norm1.bias");
                    b.norm1_is_rms = rms1 || (b.norm1_w != nil && b.norm1_b == nil);
                }
                if (ts.count(bp + ".post_attention_layernorm.weight")) {
                    b.post_attn_norm_w = load_f32_vec(bp + ".post_attention_layernorm.weight");
                    b.post_attn_norm_b = load_f32_vec(bp + ".post_attention_layernorm.bias");
                    b.post_attn_is_rms = (b.post_attn_norm_b == nil);
                }
                id<MTLBuffer> qw = resolve_lin_w(bp + ".self_attn.q_proj");
                id<MTLBuffer> kw = resolve_lin_w(bp + ".self_attn.k_proj");
                id<MTLBuffer> vw = resolve_lin_w(bp + ".self_attn.v_proj");
                b.qkv_w = cat3_buf(qw, kw, vw);
                id<MTLBuffer> qb = resolve_lin_b(bp + ".self_attn.q_proj");
                id<MTLBuffer> kb = resolve_lin_b(bp + ".self_attn.k_proj");
                id<MTLBuffer> vb = resolve_lin_b(bp + ".self_attn.v_proj");
                b.qkv_b = (qb && kb && vb) ? cat3_buf(qb, kb, vb) : nil;
                std::string o_base = has_lin(bp + ".self_attn.o_proj") ? (bp + ".self_attn.o_proj") : (bp + ".self_attn.out_proj");
                b.proj_w = resolve_lin_w(o_base);
                b.proj_b = resolve_lin_b(o_base);
                if (ts.count(bp + ".pre_feedforward_layernorm.weight")) {
                    b.norm2_w = load_f32_vec(bp + ".pre_feedforward_layernorm.weight");
                    b.norm2_b = load_f32_vec(bp + ".pre_feedforward_layernorm.bias");
                    b.norm2_is_rms = (b.norm2_w != nil && b.norm2_b == nil);
                } else {
                    bool rms2 = ts.count(bp + ".rms_norm2.weight") != 0u;
                    b.norm2_w = rms2 ? load_f32_vec(bp + ".rms_norm2.weight") : load_f32_vec(bp + ".layer_norm2.weight");
                    b.norm2_b = rms2 ? nil : load_f32_vec(bp + ".layer_norm2.bias");
                    b.norm2_is_rms = rms2 || (b.norm2_w != nil && b.norm2_b == nil);
                }
                if (ts.count(bp + ".post_feedforward_layernorm.weight")) {
                    b.post_ffn_norm_w = load_f32_vec(bp + ".post_feedforward_layernorm.weight");
                    b.post_ffn_norm_b = load_f32_vec(bp + ".post_feedforward_layernorm.bias");
                    b.post_ffn_is_rms = (b.post_ffn_norm_b == nil);
                }
                if (has_lin(bp + ".mlp.gate_proj") && has_lin(bp + ".mlp.up_proj") && has_lin(bp + ".mlp.down_proj")) {
                    b.is_geglu = true;
                    b.fc1_w = resolve_lin_w(bp + ".mlp.gate_proj");
                    b.fc1_b = resolve_lin_b(bp + ".mlp.gate_proj");
                    b.up_w  = resolve_lin_w(bp + ".mlp.up_proj");
                    b.up_b  = resolve_lin_b(bp + ".mlp.up_proj");
                    b.fc2_w = resolve_lin_w(bp + ".mlp.down_proj");
                    b.fc2_b = resolve_lin_b(bp + ".mlp.down_proj");
                } else {
                    b.is_geglu = false;
                    b.fc1_w = resolve_lin_w(bp + ".mlp.fc1");
                    b.fc1_b = resolve_lin_b(bp + ".mlp.fc1");
                    b.fc2_w = resolve_lin_w(bp + ".mlp.fc2");
                    b.fc2_b = resolve_lin_b(bp + ".mlp.fc2");
                }
                if (!b.norm1_w || !b.norm2_w || !b.qkv_w || !b.proj_w || !b.fc1_w || !b.fc2_w || (b.is_geglu && !b.up_w)) {
                    return false;
                }
            }
            if (ts.count(vp + ".post_layernorm.weight")) {
                post_ln_w = load_f32_vec(vp + ".post_layernorm.weight");
                post_ln_b = load_f32_vec(vp + ".post_layernorm.bias");
                has_post_ln = (post_ln_w != nil);
                post_ln_is_rms = (post_ln_w != nil && post_ln_b == nil);
            } else if (ts.count(vp + ".std_bias") == 0u && ts.count(vp + ".norm.weight")) {
                post_ln_w = load_f32_vec(vp + ".norm.weight");
                post_ln_b = load_f32_vec(vp + ".norm.bias");
                has_post_ln = (post_ln_w != nil);
                post_ln_is_rms = (post_ln_w != nil && post_ln_b == nil);
            }
            if (has_lin("embed_vision.embedding_projection") || has_lin("model.embed_vision.embedding_projection")) {
                std::string ep = has_lin("embed_vision.embedding_projection") ? "embed_vision" : "model.embed_vision";
                merger_post_concat_norm = false;
                has_two_layer_merger = false;
                merge_size = 1u;
                merger_norm_w = load_f32_vec(ep + ".embedding_pre_projection_norm.weight");
                merger_norm_b = load_f32_vec(ep + ".embedding_pre_projection_norm.bias");
                merger_norm_is_rms = (merger_norm_w != nil && merger_norm_b == nil);
                merger_fc1_w = resolve_lin_w(ep + ".embedding_projection");
                merger_fc1_b = resolve_lin_b(ep + ".embedding_projection");
                if (!merger_fc1_w) return false;
            } else if (ts.count("merger.mlp.0.linear_1.weight") && ts.count("merger.mlp.0.linear_2.weight")) {
                merger_post_concat_norm = true;
                has_two_layer_merger = true;
                merger_norm_w = load_f32_vec("merger.mlp.0.pre_norm.weight");
                merger_norm_b = load_f32_vec("merger.mlp.0.pre_norm.bias");
                merger_norm_is_rms = (merger_norm_w != nil && merger_norm_b == nil);
                merger_fc1_w  = load_bf16_raw("merger.mlp.0.linear_1.weight");
                merger_fc1_b  = load_f32_vec("merger.mlp.0.linear_1.bias");
                merger_fc2_w  = load_bf16_raw("merger.mlp.0.linear_2.weight");
                merger_fc2_b  = load_f32_vec("merger.mlp.0.linear_2.bias");
                if (!merger_fc1_w || !merger_fc2_w) return false;
            } else if (ts.count("multi_modal_projector.linear_1.weight") && ts.count("multi_modal_projector.linear_2.weight")) {
                merger_post_concat_norm = true;
                has_two_layer_merger = true;
                merger_fc1_w = load_bf16_raw("multi_modal_projector.linear_1.weight");
                merger_fc1_b = load_f32_vec("multi_modal_projector.linear_1.bias");
                merger_fc2_w = load_bf16_raw("multi_modal_projector.linear_2.weight");
                merger_fc2_b = load_f32_vec("multi_modal_projector.linear_2.bias");
                if (!merger_fc1_w || !merger_fc2_w) return false;
            } else if (ts.count("multi_modal_projector.mm_input_projection_weight")) {
                merger_post_concat_norm = false;
                has_two_layer_merger = false;
                merge_size = 1u;
                merger_norm_w = load_f32_vec("multi_modal_projector.mm_soft_emb_norm.weight");
                merger_norm_b = load_f32_vec("multi_modal_projector.mm_soft_emb_norm.bias");
                merger_norm_is_rms = (merger_norm_w != nil && merger_norm_b == nil);
                merger_fc1_w  = load_bf16_raw("multi_modal_projector.mm_input_projection_weight");
                if (!merger_fc1_w) return false;
            } else if (ts.count("resampler.kv_proj.weight") || ts.count("resampler.proj.weight") || ts.count("resampler.proj")) {
                /* MiniCPM-V/o resampler projector fallback (1-layer linear projection into LLM hidden space) */
                merger_post_concat_norm = false;
                has_two_layer_merger = false;
                merge_size = 1u;
                merger_norm_w = load_f32_vec("resampler.ln_kv.weight");
                merger_norm_b = load_f32_vec("resampler.ln_kv.bias");
                merger_norm_is_rms = (merger_norm_w != nil && merger_norm_b == nil);
                merger_fc1_w  = ts.count("resampler.kv_proj.weight") ? load_bf16_raw("resampler.kv_proj.weight")
                              : (ts.count("resampler.proj.weight") ? load_bf16_raw("resampler.proj.weight")
                                                                   : load_bf16_raw("resampler.proj"));
                merger_fc1_b  = load_f32_vec("resampler.kv_proj.bias");
                if (!merger_fc1_w) return false;
            } else {
                return false;
            }
            (void)tot_bytes;
            loaded = true;
            return true;
        }

        grid_side = (uint32_t)std::lround(std::sqrt((double)num_pos_emb));
        patch_w = load_bf16_raw(vp + ".patch_embed.proj.weight");
        patch_b = load_f32_vec(vp + ".patch_embed.proj.bias");
        if (!patch_w) return false;
        if (ts.count(vp + ".pos_embed.weight")) {
            read_f32_host(vp + ".pos_embed.weight", pos_embed_f32);
        }
        blocks.resize(depth);
        for (uint32_t li = 0u; li < depth; ++li) {
            std::string bp = vp + ".blocks." + std::to_string(li);
            auto& b = blocks[li];
            std::string n1p = ts.count(bp + ".norm1.weight") ? (bp + ".norm1") : (bp + ".ln_1");
            std::string n2p = ts.count(bp + ".norm2.weight") ? (bp + ".norm2") : (bp + ".ln_2");
            b.norm1_w = load_f32_vec(n1p + ".weight");
            b.norm1_b = load_f32_vec(n1p + ".bias");
            b.norm1_is_rms = (b.norm1_w != nil && b.norm1_b == nil);
            b.qkv_w   = load_bf16_raw(bp + ".attn.qkv.weight");
            b.qkv_b   = load_f32_vec(bp + ".attn.qkv.bias");
            b.proj_w  = load_bf16_raw(bp + ".attn.proj.weight");
            b.proj_b  = load_f32_vec(bp + ".attn.proj.bias");
            b.norm2_w = load_f32_vec(n2p + ".weight");
            b.norm2_b = load_f32_vec(n2p + ".bias");
            b.norm2_is_rms = (b.norm2_w != nil && b.norm2_b == nil);
            std::string fc1p = ts.count(bp + ".mlp.linear_fc1.weight") ? (bp + ".mlp.linear_fc1") : (bp + ".mlp.fc1");
            std::string fc2p = ts.count(bp + ".mlp.linear_fc2.weight") ? (bp + ".mlp.linear_fc2") : (bp + ".mlp.fc2");
            b.fc1_w   = load_bf16_raw(fc1p + ".weight");
            b.fc1_b   = load_f32_vec(fc1p + ".bias");
            b.fc2_w   = load_bf16_raw(fc2p + ".weight");
            b.fc2_b   = load_f32_vec(fc2p + ".bias");
            if (!b.norm1_w || !b.norm2_w || !b.qkv_w || !b.proj_w || !b.fc1_w || !b.fc2_w) return false;
        }
        std::string mnp = ts.count(vp + ".merger.norm.weight") ? (vp + ".merger.norm") : (vp + ".merger.ln_q");
        merger_norm_w = load_f32_vec(mnp + ".weight");
        merger_norm_b = load_f32_vec(mnp + ".bias");
        merger_norm_is_rms = (merger_norm_w != nil && merger_norm_b == nil);
        std::string m1p = ts.count(vp + ".merger.linear_fc1.weight") ? (vp + ".merger.linear_fc1") : (vp + ".merger.mlp.0");
        std::string m2p = ts.count(vp + ".merger.linear_fc2.weight") ? (vp + ".merger.linear_fc2") : (vp + ".merger.mlp.2");
        merger_fc1_w  = load_bf16_raw(m1p + ".weight");
        merger_fc1_b  = load_f32_vec(m1p + ".bias");
        merger_fc2_w  = load_bf16_raw(m2p + ".weight");
        merger_fc2_b  = load_f32_vec(m2p + ".bias");
        if (!merger_fc1_w || !merger_fc2_w) return false;
        (void)tot_bytes;
        loaded = true;
        return true;
    }

    /* Encode RGB image [H_img, W_img, 3] (uint8) -> b_vis_emb [vis_tokens, out_hidden] in 1 single Metal CB! */
    bool encode_image_rgb(
        id<MTLDevice> dev, id<MTLCommandQueue> queue,
        const uint8_t* rgb, uint32_t H_img, uint32_t W_img,
        double& out_ms, float& out_mean, float& out_std)
    {
        if (!loaded || !rgb || H_img == 0u || W_img == 0u) return false;
        auto t0 = std::chrono::steady_clock::now();

        const uint32_t align = patch_size * merge_size;
        const uint32_t H_al = std::max(align, (H_img / align) * align);
        const uint32_t W_al = std::max(align, (W_img / align) * align);
        const uint32_t gh = H_al / patch_size;
        const uint32_t gw = W_al / patch_size;
        const uint32_t n_patches = gh * gw;
        const uint32_t vis_toks = n_patches / (merge_size * merge_size);
        const uint32_t patch_dim = temp_patch * patch_size * patch_size * 3u;

        /* 1. Extract patches in spatial merge order + normalize [-1, 1] (auto-detected CHW vs HWC!) */
        std::vector<float> patch_in((size_t)n_patches * patch_dim, 0.0f);
        size_t pi = 0u;
        for (uint32_t bh = 0u; bh < gh / merge_size; ++bh) {
            for (uint32_t bw = 0u; bw < gw / merge_size; ++bw) {
                for (uint32_t mh = 0u; mh < merge_size; ++mh) {
                    for (uint32_t mw = 0u; mw < merge_size; ++mw) {
                        uint32_t py0 = (bh * merge_size + mh) * patch_size;
                        uint32_t px0 = (bw * merge_size + mw) * patch_size;
                        float* dst = patch_in.data() + pi * patch_dim;
                        size_t off = 0u;
                        if (patch_is_chw) {
                            for (uint32_t ch = 0u; ch < 3u; ++ch) {
                                for (uint32_t tp = 0u; tp < temp_patch; ++tp) {
                                    for (uint32_t dy = 0u; dy < patch_size; ++dy) {
                                        uint32_t sy = std::min(H_img - 1u, (py0 + dy) * H_img / H_al);
                                        for (uint32_t dx = 0u; dx < patch_size; ++dx) {
                                            uint32_t sx = std::min(W_img - 1u, (px0 + dx) * W_img / W_al);
                                            const uint8_t* px = rgb + ((size_t)sy * W_img + sx) * 3u;
                                            dst[off++] = ((float)px[ch] / 255.0f - 0.5f) * 2.0f;
                                        }
                                    }
                                }
                            }
                        } else {
                            for (uint32_t tp = 0u; tp < temp_patch; ++tp) {
                                for (uint32_t dy = 0u; dy < patch_size; ++dy) {
                                    uint32_t sy = std::min(H_img - 1u, (py0 + dy) * H_img / H_al);
                                    for (uint32_t dx = 0u; dx < patch_size; ++dx) {
                                        uint32_t sx = std::min(W_img - 1u, (px0 + dx) * W_img / W_al);
                                        const uint8_t* px = rgb + ((size_t)sy * W_img + sx) * 3u;
                                        dst[off++] = ((float)px[0] / 255.0f - 0.5f) * 2.0f;
                                        dst[off++] = ((float)px[1] / 255.0f - 0.5f) * 2.0f;
                                        dst[off++] = ((float)px[2] / 255.0f - 0.5f) * 2.0f;
                                    }
                                }
                            }
                        }
                        ++pi;
                    }
                }
            }
        }

        /* 2. Exact bilinear pos_embed interpolation + 2D Vision RoPE cos/sin (identity cos=1, sin=0 for SigLIP) */
        std::vector<float> pos_add((size_t)n_patches * hidden, 0.0f);
        const uint32_t half_d = head_dim >> 1u;
        const uint32_t quarter_d = half_d >> 1u;
        std::vector<float> inv_freq(quarter_d);
        for (uint32_t i = 0u; i < quarter_d; ++i) {
            inv_freq[i] = 1.0f / powf(10000.0f, (float)(2u * i) / (float)half_d);
        }
        std::vector<float> cos_t((size_t)n_patches * half_d, 1.0f), sin_t((size_t)n_patches * half_d, 0.0f);
        pi = 0u;
        for (uint32_t bh = 0u; bh < gh / merge_size; ++bh) {
            for (uint32_t bw = 0u; bw < gw / merge_size; ++bw) {
                for (uint32_t mh = 0u; mh < merge_size; ++mh) {
                    for (uint32_t mw = 0u; mw < merge_size; ++mw) {
                        uint32_t r = bh * merge_size + mh;
                        uint32_t c = bw * merge_size + mw;
                        if (use_rope2d) {
                            for (uint32_t i = 0u; i < quarter_d; ++i) {
                                float ah = (float)r * inv_freq[i];
                                float aw = (float)c * inv_freq[i];
                                cos_t[pi * half_d + i]             = cosf(ah);
                                sin_t[pi * half_d + i]             = sinf(ah);
                                cos_t[pi * half_d + quarter_d + i] = cosf(aw);
                                sin_t[pi * half_d + quarter_d + i] = sinf(aw);
                            }
                        }
                        if (pos_table_is_factorized_2d && pos_table_dim > 0u &&
                            pos_embed_f32.size() >= (size_t)2u * pos_table_dim * hidden) {
                            /* Gemma-4 factorized 2D position_embedding_table: table[0][col] + table[1][row] */
                            const uint32_t ci = std::min(c, pos_table_dim - 1u);
                            const uint32_t ri = std::min(r, pos_table_dim - 1u);
                            const float* px_tbl = pos_embed_f32.data() + (size_t)ci * hidden;
                            const float* py_tbl = pos_embed_f32.data() + ((size_t)pos_table_dim + ri) * hidden;
                            float* dst = pos_add.data() + pi * hidden;
                            for (uint32_t d = 0u; d < hidden; ++d) {
                                dst[d] = px_tbl[d] + py_tbl[d];
                            }
                        } else if (pos_embed_f32.size() >= (size_t)grid_side * grid_side * hidden && grid_side > 1u) {
                            float hf = (gh > 1u) ? ((float)r * (float)(grid_side - 1u) / (float)(gh - 1u)) : 0.0f;
                            float wf = (gw > 1u) ? ((float)c * (float)(grid_side - 1u) / (float)(gw - 1u)) : 0.0f;
                            uint32_t h0 = (uint32_t)floorf(hf), h1 = std::min(grid_side - 1u, h0 + 1u);
                            uint32_t w0 = (uint32_t)floorf(wf), w1 = std::min(grid_side - 1u, w0 + 1u);
                            float dh = hf - (float)h0, dw = wf - (float)w0;
                            float w00 = (1.0f - dh) * (1.0f - dw), w01 = (1.0f - dh) * dw;
                            float w10 = dh * (1.0f - dw),          w11 = dh * dw;
                            const float* p00 = pos_embed_f32.data() + ((size_t)h0 * grid_side + w0) * hidden;
                            const float* p01 = pos_embed_f32.data() + ((size_t)h0 * grid_side + w1) * hidden;
                            const float* p10 = pos_embed_f32.data() + ((size_t)h1 * grid_side + w0) * hidden;
                            const float* p11 = pos_embed_f32.data() + ((size_t)h1 * grid_side + w1) * hidden;
                            float* dst = pos_add.data() + pi * hidden;
                            for (uint32_t d = 0u; d < hidden; ++d) {
                                dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
                            }
                        }
                        ++pi;
                    }
                }
            }
        }

        /* 3. Allocate ViT scratch + output buffers inside an autoreleasepool so all per-image temporary
         *    MTLBuffers (~350 MiB at 1024x1024) and command buffers are reclaimed immediately on return. */
        b_vis_emb = nil;
        @autoreleasepool {
        const uint32_t merge_dim = hidden * merge_size * merge_size;
        id<MTLBuffer> b_patch = [dev newBufferWithBytes:patch_in.data() length:patch_in.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x     = [dev newBufferWithBytes:pos_add.data()  length:pos_add.size() * 4  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_norm  = [dev newBufferWithLength:(size_t)n_patches * hidden * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_qkv   = [dev newBufferWithLength:(size_t)n_patches * 3u * hidden * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_q     = [dev newBufferWithLength:(size_t)n_patches * hidden * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_k     = [dev newBufferWithLength:(size_t)n_patches * hidden * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_v     = [dev newBufferWithLength:(size_t)n_patches * hidden * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_ao    = [dev newBufferWithLength:(size_t)n_patches * hidden * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_mlp   = [dev newBufferWithLength:(size_t)n_patches * std::max(inter, merge_dim) * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_mlp2  = [dev newBufferWithLength:(size_t)n_patches * std::max(inter, merge_dim) * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_cos   = [dev newBufferWithBytes:cos_t.data() length:cos_t.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sin   = [dev newBufferWithBytes:sin_t.data() length:sin_t.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dum   = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        b_vis_emb = [dev newBufferWithLength:(size_t)vis_toks * out_hidden * 4 options:MTLResourceStorageModeShared];
        /* Release CPU staging vectors once uploaded into b_patch/b_x/b_cos/b_sin. */
        { std::vector<float>().swap(patch_in); std::vector<float>().swap(pos_add); std::vector<float>().swap(cos_t); std::vector<float>().swap(sin_t); }

        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        auto enc_gemm = [&](id<MTLBuffer> xbuf, id<MTLBuffer> wbuf, id<MTLBuffer> bbuf, id<MTLBuffer> ybuf,
                            uint32_t M, uint32_t N, uint32_t K, uint32_t act_mode) {
            struct { uint32_t M, N, K, hb, act; } gp = { M, N, K, bbuf ? 1u : 0u, act_mode };
            [enc setComputePipelineState:p_gemm];
            [enc setBuffer:xbuf offset:0 atIndex:0]; [enc setBuffer:wbuf offset:0 atIndex:1];
            [enc setBuffer:(bbuf ? bbuf : b_dum) offset:0 atIndex:2]; [enc setBuffer:ybuf offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto enc_norm = [&](id<MTLBuffer> xbuf, id<MTLBuffer> wbuf, id<MTLBuffer> bbuf, id<MTLBuffer> ybuf,
                            uint32_t M, uint32_t D, bool is_rms) {
            if (is_rms) {
                struct { uint32_t M, D; float eps; } rmp = { M, D, rms_eps };
                [enc setComputePipelineState:p_rms];
                [enc setBuffer:xbuf offset:0 atIndex:0]; [enc setBuffer:wbuf offset:0 atIndex:1];
                [enc setBuffer:ybuf offset:0 atIndex:2]; [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                struct { uint32_t M, D; float eps; uint32_t hb; } lnp = { M, D, ln_eps, bbuf ? 1u : 0u };
                [enc setComputePipelineState:p_ln];
                [enc setBuffer:xbuf offset:0 atIndex:0]; [enc setBuffer:wbuf offset:0 atIndex:1];
                [enc setBuffer:(bbuf ? bbuf : b_dum) offset:0 atIndex:2]; [enc setBuffer:ybuf offset:0 atIndex:3];
                [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };

        /* Patch embed (+ pos_add already preloaded in b_x via act_mode=3!) */
        enc_gemm(b_patch, patch_w, patch_b, b_x, n_patches, hidden, patch_dim, 3u);

        for (uint32_t li = 0u; li < depth; ++li) {
            const auto& blk = blocks[li];
            enc_norm(b_x, blk.norm1_w, blk.norm1_b, b_norm, n_patches, hidden, blk.norm1_is_rms);

            enc_gemm(b_norm, blk.qkv_w, blk.qkv_b, b_qkv, n_patches, 3u * hidden, hidden, 0u);

            struct { uint32_t N, H, HD; } rp = { n_patches, num_heads, head_dim };
            [enc setComputePipelineState:p_qkv_rope];
            [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_cos offset:0 atIndex:1]; [enc setBuffer:b_sin offset:0 atIndex:2];
            [enc setBuffer:b_q offset:0 atIndex:3];   [enc setBuffer:b_k offset:0 atIndex:4];   [enc setBuffer:b_v offset:0 atIndex:5];
            [enc setBytes:&rp length:sizeof(rp) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(half_d, num_heads, n_patches) threadsPerThreadgroup:MTLSizeMake(std::min(32u, std::max(1u, half_d)), 1, 1)];

            if (head_dim == 64u) {
                struct { uint32_t N, H, HD; float scale; uint32_t db; } ap = { n_patches, num_heads, head_dim, 1.0f / sqrtf((float)head_dim), 0u };
                [enc setComputePipelineState:p_attn_d64];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_ao offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_patches + 15u) / 16u, num_heads, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:p_attn_gen];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_ao offset:0 atIndex:3];
                for (uint32_t d_off = 0u; d_off < head_dim; d_off += 128u) {
                    struct { uint32_t N, H, HD; float scale; uint32_t db; } ap = { n_patches, num_heads, head_dim, 1.0f / sqrtf((float)head_dim), d_off };
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((n_patches + 3u) / 4u, num_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }

            if (blk.post_attn_norm_w) {
                enc_gemm(b_ao, blk.proj_w, blk.proj_b, b_norm, n_patches, hidden, hidden, 0u);
                enc_norm(b_norm, blk.post_attn_norm_w, blk.post_attn_norm_b, b_ao, n_patches, hidden, blk.post_attn_is_rms);
                struct { uint32_t N; } ep = { n_patches * hidden };
                [enc setComputePipelineState:p_add_res];
                [enc setBuffer:b_ao offset:0 atIndex:0]; [enc setBuffer:b_x offset:0 atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(ep.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                enc_gemm(b_ao, blk.proj_w, blk.proj_b, b_x, n_patches, hidden, hidden, 3u);
            }

            enc_norm(b_x, blk.norm2_w, blk.norm2_b, b_norm, n_patches, hidden, blk.norm2_is_rms);

            if (blk.is_geglu && blk.up_w) {
                enc_gemm(b_norm, blk.fc1_w, blk.fc1_b, b_mlp,  n_patches, inter, hidden, 0u);
                enc_gemm(b_norm, blk.up_w,  blk.up_b,  b_mlp2, n_patches, inter, hidden, 0u);
                struct { uint32_t N; } gp_mul = { n_patches * inter };
                [enc setComputePipelineState:p_geglu];
                [enc setBuffer:b_mlp offset:0 atIndex:0]; [enc setBuffer:b_mlp2 offset:0 atIndex:1];
                [enc setBuffer:b_mlp offset:0 atIndex:2]; [enc setBytes:&gp_mul length:sizeof(gp_mul) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(gp_mul.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                enc_gemm(b_norm, blk.fc1_w, blk.fc1_b, b_mlp, n_patches, inter, hidden, 1u);
            }
            if (blk.post_ffn_norm_w) {
                enc_gemm(b_mlp, blk.fc2_w, blk.fc2_b, b_norm, n_patches, hidden, inter, 0u);
                enc_norm(b_norm, blk.post_ffn_norm_w, blk.post_ffn_norm_b, b_ao, n_patches, hidden, blk.post_ffn_is_rms);
                struct { uint32_t N; } ep = { n_patches * hidden };
                [enc setComputePipelineState:p_add_res];
                [enc setBuffer:b_ao offset:0 atIndex:0]; [enc setBuffer:b_x offset:0 atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(ep.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                enc_gemm(b_mlp, blk.fc2_w, blk.fc2_b, b_x, n_patches, hidden, inter, 3u);
            }
        }

        /* Optional SigLIP post_layernorm before Merger */
        id<MTLBuffer> merge_in = b_x;
        if (has_post_ln && post_ln_w) {
            enc_norm(b_x, post_ln_w, post_ln_b, b_norm, n_patches, hidden, post_ln_is_rms);
            merge_in = b_norm;
        }

        /* Spatial Merger / Projector */
        if (merger_norm_w) {
            if (merger_post_concat_norm) {
                /* Post-2x2-concat LayerNorm/RMSNorm [vis_toks, merge_dim] */
                enc_norm(merge_in, merger_norm_w, merger_norm_b, b_x, vis_toks, merge_dim, merger_norm_is_rms);
                merge_in = b_x;
            } else {
                enc_norm(merge_in, merger_norm_w, merger_norm_b, b_norm, n_patches, hidden, merger_norm_is_rms);
                merge_in = b_norm;
            }
        }
        if (has_two_layer_merger && merger_fc2_w) {
            enc_gemm(merge_in, merger_fc1_w, merger_fc1_b, b_mlp, vis_toks, merge_dim, merge_dim, 2u);
            enc_gemm(b_mlp,    merger_fc2_w, merger_fc2_b, b_vis_emb, vis_toks, out_hidden, merge_dim, 0u);
        } else {
            enc_gemm(merge_in, merger_fc1_w, merger_fc1_b, b_vis_emb, vis_toks, out_hidden, merge_dim, 0u);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        } /* @autoreleasepool: immediately reclaim per-image ViT scratch buffers */
        out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        cur_vis_tokens = vis_toks;
        const float* vp = (const float*)[b_vis_emb contents];
        const size_t n_el = (size_t)vis_toks * out_hidden;
        double sum = 0.0, sum2 = 0.0;
        size_t finite_n = 0u;
        for (size_t i = 0u; i < n_el; ++i) {
            if (std::isfinite(vp[i])) { ++finite_n; sum += vp[i]; sum2 += (double)vp[i] * vp[i]; }
        }
        out_mean = (finite_n > 0u) ? (float)(sum / (double)finite_n) : 0.0f;
        out_std  = (finite_n > 0u) ? (float)sqrt(std::max(0.0, sum2 / (double)finite_n - (double)out_mean * out_mean)) : 0.0f;

        /* Strong 64-bit media digest over pixels + dimensions + merged visual embeddings for prefix-cache isolation! */
        uint64_t mh = 14695981039346656037ULL;
        uint32_t dims[3] = { H_img, W_img, vis_toks };
        mh = fnv1a_mix(mh, dims, sizeof(dims));
        mh = fnv1a_mix(mh, rgb, (size_t)H_img * W_img * 3u);
        mh = fnv1a_mix(mh, vp, std::min<size_t>(n_el * 4u, 65536u));
        cur_media_hash = mh ? mh : 1ULL;
        return (finite_n == n_el);
    }
};

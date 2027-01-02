/*
 * metal_audio.mm — Native Apple Silicon Metal Universal STT / ASR Engine
 *                  (Parakeet-TDT 0.6B v3 + OpenAI Whisper + Moonshine Variable-Length).
 *
 * Accelerators:
 *   - Apple M5+ Metal 4.0 NAX (be_a_nax_f16_64x128 58 TFLOPS) with fused bias + SiLU/GELU + residual epilogue
 *     and group-wise symmetric INT8 (gs=64/32) / affine Q4 (gs=64/32) dequant -> FP16 NAX (zero outlier collapse)
 *   - Apple M1-M4 Metal 3.2 simdgroup_half8x8 32x32 GEMM (5.0 KiB aliased GOLD TG SRAM, 0 BC, 0 B alloca)
 *   - Full-BW M=1..4 FP16, Group-Wise INT8 (gs=64/32), and Affine Q4 GEMV for Whisper & Moonshine decoding
 *   - Dual-target AOT .metallib + persistent MTLBinaryArchive PSO cache (< 5 ms warm startup)
 *   - 100% GPU-resident Conv1D (Whisper/Moonshine), fused Tanh+GroupNorm1 (Moonshine),
 *     interleaved Partial RoPE (Moonshine), RelPosMHA (Parakeet), and Cached Cross/Causal SDPA
 *
 * Build on macOS:
 *   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -I../common \
 *     -framework Metal -framework Foundation -framework Accelerate \
 *     native/metal/metal_audio.mm -o /tmp/be_metal_audio
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#define ACCELERATE_NEW_LAPACK 1
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>
#include "../include/be_metal_aot.h"
#include "../common/be_parakeet_common.h"

#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <sys/resource.h>
#include <unistd.h>
#include <unordered_set>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ============================================================================
 * 1. Metal 3.2 Universal Kernels (Apple7 M1 -> Apple10 M5)
 * ============================================================================ */
static const char* kMetalAudioMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float silu_f(float x) { return x / (1.0f + metal::precise::exp(-x)); }
inline float sig_f(float x)  { return 1.0f / (1.0f + metal::precise::exp(-x)); }
inline float gelu_f(float x) {
    /* Exact erf-based GELU (Abramowitz & Stegun 7.1.26, <1.5e-7 error) */
    float ax = fabs(x * 0.7071067811865475f);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    float e = (x < 0.0f ? -1.0f : 1.0f) * (1.0f - p * metal::precise::exp(-ax * ax));
    return 0.5f * x * (1.0f + e);
}
inline float apply_act(float x, uint act) {
    if (act == 1u) return silu_f(x);
    if (act == 2u) return gelu_f(x);
    if (act == 3u) return metal::precise::tanh(clamp(x, -15.0f, 15.0f));
    return x;
}

/* ---------- Parakeet 8x Depthwise-Separable Conv2D Subsampling ---------- */
struct Conv2dP { uint T_in; uint W_in; uint C_in; uint T_out; uint W_out; uint C_out; uint dw; uint do_relu; };
kernel void be_a_conv2d_k3s2(
    device const float *inp [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Conv2dP &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint co = gid.x, wo = gid.y, to = gid.z;
    if (co >= p.C_out || wo >= p.W_out || to >= p.T_out) return;
    int ti0 = int(to * 2u) - 1;
    int wi0 = int(wo * 2u) - 1;
    float acc = b[co];
    if (p.dw != 0u) {
        device const float *wc = w + ulong(co) * 9u;
        for (int kt = 0; kt < 3; ++kt) {
            int ti = ti0 + kt;
            if (ti < 0 || uint(ti) >= p.T_in) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int wi = wi0 + kw;
                if (wi < 0 || uint(wi) >= p.W_in) continue;
                acc = fma(inp[(ulong(ti) * p.W_in + uint(wi)) * p.C_in + co], wc[kt * 3 + kw], acc);
            }
        }
    } else {
        device const float *wc = w + ulong(co) * 9u * p.C_in;
        for (int kt = 0; kt < 3; ++kt) {
            int ti = ti0 + kt;
            if (ti < 0 || uint(ti) >= p.T_in) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int wi = wi0 + kw;
                if (wi < 0 || uint(wi) >= p.W_in) continue;
                device const float *in_px = inp + (ulong(ti) * p.W_in + uint(wi)) * p.C_in;
                device const float *w_px = wc + ulong(kt * 3 + kw) * p.C_in;
                for (uint ci = 0; ci < p.C_in; ++ci) acc = fma(in_px[ci], w_px[ci], acc);
            }
        }
    }
    if (p.do_relu != 0u && acc < 0.0f) acc = 0.0f;
    out[(ulong(to) * p.W_out + wo) * p.C_out + co] = acc;
}

struct Pw2dP { uint T; uint W; uint C; uint transpose_cm; };
kernel void be_a_pw2d_relu(
    device const float *inp [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Pw2dP &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint co = gid.x, wi = gid.y, ti = gid.z;
    if (co >= p.C || wi >= p.W || ti >= p.T) return;
    device const float *in_px = inp + (ulong(ti) * p.W + wi) * p.C;
    device const float *wr = w + ulong(co) * p.C;
    float acc = b[co];
    for (uint ci = 0; ci < p.C; ++ci) acc = fma(in_px[ci], wr[ci], acc);
    if (acc < 0.0f) acc = 0.0f;
    if (p.transpose_cm != 0u) {
        out[ulong(ti) * (p.C * p.W) + ulong(co) * p.W + wi] = acc;
    } else {
        out[(ulong(ti) * p.W + wi) * p.C + co] = acc;
    }
}

/* ---------- Generic 1D Im2Col for Whisper & Moonshine Conv1D ----------
 * Input: [T_in, C_in] -> Output col: [T_out, C_in * K] matching weight [C_out, C_in, K] */
struct Im2Col1dP { uint T_in; uint C_in; uint T_out; uint K; uint stride; uint pad; };
kernel void be_a_im2col_1d(
    device const float *inp [[buffer(0)]],
    device float *col [[buffer(1)]],
    constant Im2Col1dP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint ck = p.C_in * p.K;
    uint tot = p.T_out * ck;
    if (idx >= tot) return;
    uint to = idx / ck;
    uint rem = idx - to * ck;
    uint ci = rem / p.K;
    uint kk = rem - ci * p.K;
    int ti = int(to * p.stride + kk) - int(p.pad);
    float v = (ti >= 0 && uint(ti) < p.T_in) ? inp[ulong(ti) * p.C_in + ci] : 0.0f;
    col[idx] = v;
}

/* ---------- Metal 3.2 32x32 simdgroup_half8x8 GEMM (5.0 KiB aliased GOLD TG SRAM, 0 BC, 0 B alloca) ---------- */
struct LinP { uint M; uint N; uint K; uint has_bias; uint act; float res_scale; };
kernel void be_a_linear_f16_sg(
    device const half *w [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant LinP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u, n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    /* 5,120 B (5.0 KiB <= 8 KiB GOLD 4 TG/c, 0 bank conflicts): sA[32*40] + sB[32*40] half aliased with sC[32*36] float */
    alignas(16) threadgroup float sh_mem[32][40];
    threadgroup half  *sA = (threadgroup half *)&sh_mem[0][0];
    threadgroup half  *sB = sA + 32u * 40u;

    uint sg_r = (sg >> 1u) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5u, c = idx & 31u;
            uint gm = m0 + r, gn = n0 + r, gk = k0 + c;
            sA[r * 40u + c] = (gm < p.M && gk < p.K) ? half(clamp(x[ulong(gm) * p.K + gk], -65504.0f, 65504.0f)) : half(0);
            sB[r * 40u + c] = (gn < p.N && gk < p.K) ? w[ulong(gn) * p.K + gk] : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[(sg_r + 0u) * 40u + kk], 40);
            simdgroup_load(a1, &sA[(sg_r + 8u) * 40u + kk], 40);
            simdgroup_load(b0, &sB[(sg_c + 0u) * 40u + kk], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[(sg_c + 8u) * 40u + kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sC = &sh_mem[0][0];
    simdgroup_store(c00, &sC[(sg_r + 0u) * 36u + (sg_c + 0u)], 36);
    simdgroup_store(c01, &sC[(sg_r + 0u) * 36u + (sg_c + 8u)], 36);
    simdgroup_store(c10, &sC[(sg_r + 8u) * 36u + (sg_c + 0u)], 36);
    simdgroup_store(c11, &sC[(sg_r + 8u) * 36u + (sg_c + 8u)], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5u, c = idx & 31u;
        uint gm = m0 + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float s = sC[r * 36u + c] + ((p.has_bias != 0u) ? b[gn] : 0.0f);
            s = apply_act(s, p.act);
            if (p.res_scale > 0.0f) y[ulong(gm) * p.N + gn] += p.res_scale * s;
            else y[ulong(gm) * p.N + gn] = s;
        }
    }
}

/* ---------- Full-Bandwidth M=1..4 FP16 GEMV (4 SGs x 2 rows = 8 rows/TG) ---------- */
kernel void be_a_gemv_f16(
    device const half *w [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant LinP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint n = tgid.x * 8u + sg * 2u;
    if (m >= p.M || n >= p.N) return;
    device const float *xm = x + ulong(m) * p.K;
    device const half *w0 = w + ulong(n) * p.K;
    device const half *w1 = (n + 1u < p.N) ? (w + ulong(n + 1u) * p.K) : w0;
    float a0 = 0.0f, a1 = 0.0f;
    uint k4 = p.K & ~3u;
    for (uint k = lane * 4u; k < k4; k += 128u) {
        float4 xv = *(device const float4 *)(xm + k);
        float4 v0 = float4(*(device const half4 *)(w0 + k));
        float4 v1 = float4(*(device const half4 *)(w1 + k));
        a0 += dot(xv, v0);
        a1 += dot(xv, v1);
    }
    for (uint k = k4 + lane; k < p.K; k += 32u) {
        float xv = xm[k];
        a0 = fma(xv, float(w0[k]), a0);
        a1 = fma(xv, float(w1[k]), a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        float s0 = apply_act(a0 + ((p.has_bias != 0u) ? b[n] : 0.0f), p.act);
        if (p.res_scale > 0.0f) y[ulong(m) * p.N + n] += p.res_scale * s0;
        else y[ulong(m) * p.N + n] = s0;
        if (n + 1u < p.N) {
            float s1 = apply_act(a1 + ((p.has_bias != 0u) ? b[n + 1u] : 0.0f), p.act);
            if (p.res_scale > 0.0f) y[ulong(m) * p.N + n + 1u] += p.res_scale * s1;
            else y[ulong(m) * p.N + n + 1u] = s1;
        }
    }
}

/* ---------- LayerNorm (supports optional bias via has_bias) ---------- */
struct LnP { uint M; uint D; float eps; uint has_bias; };
kernel void be_a_layernorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant LnP &p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm0[8], sm1[8];
    device const float *xm = x + ulong(m) * p.D;
    device float *ym = y + ulong(m) * p.D;
    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) s1 += xm[i];
    s1 = simd_sum(s1);
    if (lane == 0u) sm0[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
        if (lane == 0u) sm0[0] = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm0[0], s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) { float d = xm[i] - mean; s2 = fma(d, d, s2); }
    s2 = simd_sum(s2);
    if (lane == 0u) sm1[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0u) sm1[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm1[0];
    for (uint i = tid; i < p.D; i += 256u) {
        float bv = (p.has_bias != 0u) ? b[i] : 0.0f;
        ym[i] = fma((xm[i] - mean) * inv, w[i], bv);
    }
}

/* ---------- GPU-Resident Moonshine GroupNorm(1, D) over ALL [T * D] elements ---------- */
struct Gn1P { uint T; uint D; float eps; };
kernel void be_a_gn1_stats(
    device const float *x [[buffer(0)]],
    device float *stats [[buffer(1)]], /* [0]=mean, [1]=inv_std */
    constant Gn1P &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint N = p.T * p.D;
    threadgroup float sm0[8], sm1[8];
    float s1 = 0.0f;
    for (uint i = tid; i < N; i += 256u) s1 += x[i];
    s1 = simd_sum(s1);
    if (lane == 0u) sm0[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
        if (lane == 0u) sm0[0] = tot / float(max(N, 1u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm0[0], s2 = 0.0f;
    for (uint i = tid; i < N; i += 256u) { float d = x[i] - mean; s2 = fma(d, d, s2); }
    s2 = simd_sum(s2);
    if (lane == 0u) sm1[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0u) {
            stats[0] = mean;
            stats[1] = rsqrt(tot / float(max(N, 1u)) + p.eps);
        }
    }
}

kernel void be_a_gn1_apply(
    device float *x [[buffer(0)]],
    device const float *stats [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *b [[buffer(3)]],
    constant Gn1P &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    uint N = p.T * p.D;
    if (idx >= N) return;
    uint c = idx % p.D;
    x[idx] = fma((x[idx] - stats[0]) * stats[1], w[c], b[c]);
}

/* ---------- Vector Add & Embed+Pos ---------- */
kernel void be_a_add_inplace(
    device float *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx < n) dst[idx] += src[idx];
}

struct EmbPosP { uint tok; uint pos; uint D; uint has_pos; float scale; };
kernel void be_a_embed_pos(
    device const half *emb [[buffer(0)]],
    device const float *pos_emb [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant EmbPosP &p [[buffer(3)]],
    uint d [[thread_position_in_grid]])
{
    if (d >= p.D) return;
    float v = float(emb[ulong(p.tok) * p.D + d]) * p.scale;
    if (p.has_pos != 0u) v += pos_emb[ulong(p.pos) * p.D + d];
    out[d] = v;
}

/* ---------- Moonshine Interleaved Partial RoPE ---------- */
struct RopeP { uint T; uint H; uint Hd; uint rot_dim; uint pos_off; float theta; };
kernel void be_a_partial_rope(
    device float *x [[buffer(0)]],
    constant RopeP &p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint pair = gid.x, h = gid.y, t = gid.z;
    uint half_rot = p.rot_dim >> 1u;
    if (pair >= half_rot || h >= p.H || t >= p.T) return;
    float inv_f = pow(p.theta, -float(2u * pair) / float(p.rot_dim));
    float ang = float(p.pos_off + t) * inv_f;
    float c = cos(ang), s = sin(ang);
    ulong base = (ulong(t) * p.H + h) * p.Hd + 2u * pair;
    float x0 = x[base], x1 = x[base + 1u];
    x[base]      = x0 * c - x1 * s;
    x[base + 1u] = x0 * s + x1 * c;
}

/* ---------- Moonshine Decoder SwiGLU: fc1 -> (val [0..I-1], gate [I..2I-1]) -> silu(gate)*val ---------- */
struct SwigluP { uint M; uint I; };
kernel void be_a_swiglu_val_gate(
    device const float *inp [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant SwigluP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.M * p.I;
    if (idx >= tot) return;
    uint m = idx / p.I, i = idx - m * p.I;
    ulong base = ulong(m) * (2u * p.I);
    out[idx] = inp[base + i] * silu_f(inp[base + p.I + i]);
}

/* ---------- General Bidirectional / Causal / Cross-Attention SDPA (Hd <= 128) ---------- */
struct SdpaP { uint Sq; uint Sk; uint Hq; uint Hkv; uint Hd; float scale; uint causal; uint q_pos_off; };
kernel void be_a_sdpa_general(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant SdpaP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y;
    if (h >= p.Hq || tq >= p.Sq) return;
    uint kvh = h / (p.Hq / p.Hkv);
    uint Dq = p.Hq * p.Hd, Dkv = p.Hkv * p.Hd;
    device const float *qh = q + ulong(tq) * Dq + h * p.Hd;
    /* Up to Hd=128 -> 4 registers per lane, 0 B alloca! */
    float q0 = (lane        < p.Hd) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u]  : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;
    uint k_lim = p.causal ? min(p.Sk, p.q_pos_off + tq + 1u) : p.Sk;
    for (uint tk = 0u; tk < k_lim; ++tk) {
        device const float *kh = k + ulong(tk) * Dkv + kvh * p.Hd;
        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, kh[lane],       dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, kh[lane + 32u], dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, kh[lane + 64u], dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, kh[lane + 96u], dot);
        float sc = simd_sum(dot) * p.scale;
        float m_new = max(m_max, sc);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(sc - m_new);
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + ulong(tk) * Dkv + kvh * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
        m_max = m_new;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *oh = out + ulong(tq) * Dq + h * p.Hd;
    if (lane        < p.Hd) oh[lane]       = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u] = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u] = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u] = a3 * inv;
}

/* ---------- 8-Simdgroup Split-K Decode SDPA (Sq=1, long Sk like Whisper 1500 cross-attn; 4,224 B <= 8 KiB GOLD, 0 BC!) ---------- */
kernel void be_a_sdpa_decode(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant SdpaP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x, tq = tgid.y;
    if (h >= p.Hq || tq >= p.Sq) return;
    uint kvh = h / (p.Hq / p.Hkv);
    uint Dq = p.Hq * p.Hd, Dkv = p.Hkv * p.Hd;
    device const float *qh = q + ulong(tq) * Dq + h * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u]  : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;
    uint k_lim = p.causal ? min(p.Sk, p.q_pos_off + tq + 1u) : p.Sk;
    for (uint tk = sg; tk < k_lim; tk += 8u) {
        device const float *kh = k + ulong(tk) * Dkv + kvh * p.Hd;
        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, kh[lane],       dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, kh[lane + 32u], dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, kh[lane + 64u], dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, kh[lane + 96u], dot);
        float sc = simd_sum(dot) * p.scale;
        float m_new = max(m_max, sc);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(sc - m_new);
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + ulong(tk) * Dkv + kvh * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
        m_max = m_new;
    }
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[8][132];
    if (lane == 0u) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    if (lane        < p.Hd) sm_o[sg][lane]       = a0;
    if (lane + 32u  < p.Hd) sm_o[sg][lane + 32u] = a1;
    if (lane + 64u  < p.Hd) sm_o[sg][lane + 64u] = a2;
    if (lane + 96u  < p.Hd) sm_o[sg][lane + 96u] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, sm_m[s]);
        float gl = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_l[s] > 0.0f && gm != -INFINITY) {
                float w = metal::precise::exp(sm_m[s] - gm);
                gl = fma(sm_l[s], w, gl);
                if (lane        < p.Hd) o0 = fma(sm_o[s][lane],       w, o0);
                if (lane + 32u  < p.Hd) o1 = fma(sm_o[s][lane + 32u], w, o1);
                if (lane + 64u  < p.Hd) o2 = fma(sm_o[s][lane + 64u], w, o2);
                if (lane + 96u  < p.Hd) o3 = fma(sm_o[s][lane + 96u], w, o3);
            }
        }
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device float *oh = out + ulong(tq) * Dq + h * p.Hd;
        if (lane        < p.Hd) oh[lane]       = o0 * inv;
        if (lane + 32u  < p.Hd) oh[lane + 32u] = o1 * inv;
        if (lane + 64u  < p.Hd) oh[lane + 64u] = o2 * inv;
        if (lane + 96u  < p.Hd) oh[lane + 96u] = o3 * inv;
    }
}

/* ---------- Tiled Metal 3.2 simdgroup_half8x8 FlashAttention Hd<=64 (BM=16, BN=32, 5.56 KiB GOLD TG SRAM) ----------
 * Register-Q + Register-O + Aliased sKV/sS/sOut = 5,696 B (<= 8 KiB GOLD 4 TG/c, 0 BC, 0 B alloca)! */
kernel void be_a_flash_sdpa_d64(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant SdpaP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x, q0 = tgid.y * 16u;
    uint hd = p.Hd;
    if (h >= p.Hq || q0 >= p.Sq || hd == 0u || hd > 64u) return;
    uint kvh = h / (p.Hq / p.Hkv);
    uint Dq = p.Hq * hd, Dkv = p.Hkv * hd;
    uint rows = min(16u, p.Sq - q0);

    /* 5,696 B total (5.56 KiB <= 8 KiB GOLD 4 TG/c, 0 BC, 0 B alloca):
     * sh_kv[32*34] float (4,352 B) aliases sKV[32*68] half (4,352 B), sS[16*36] float (2,304 B), & sOut[16*68] float (4,352 B)! */
    alignas(16) threadgroup float sh_kv[32 * 34];
    alignas(16) threadgroup half  sP[16 * 36];             /* 1,152 B */
    threadgroup float sM[16], sL[16], sA[16];  /*   192 B */
    threadgroup half  *sKV = (threadgroup half *)&sh_kv[0];
    threadgroup float *sS  = &sh_kv[0];

    for (uint i = tid; i < 16u * 64u; i += 64u) {
        uint r = i >> 6u, d = i & 63u;
        float qv = (r < rows && d < hd) ? q[ulong(q0 + r) * Dq + h * hd + d] : 0.0f;
        sKV[r * 68u + d] = half(clamp(qv * p.scale, -65504.0f, 65504.0f));
    }
    if (tid < 16u) { sM[tid] = -INFINITY; sL[tid] = 0.0f; sA[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Hold Q tile in registers (8 simdgroup_half8x8 per SG -> saves 2,176 B TG SRAM!) */
    uint r0 = sg * 8u;
    simdgroup_half8x8 q0f, q1f, q2f, q3f, q4f, q5f, q6f, q7f;
    simdgroup_load(q0f, &sKV[r0 * 68u +  0u], 68);
    simdgroup_load(q1f, &sKV[r0 * 68u +  8u], 68);
    simdgroup_load(q2f, &sKV[r0 * 68u + 16u], 68);
    simdgroup_load(q3f, &sKV[r0 * 68u + 24u], 68);
    simdgroup_load(q4f, &sKV[r0 * 68u + 32u], 68);
    simdgroup_load(q5f, &sKV[r0 * 68u + 40u], 68);
    simdgroup_load(q6f, &sKV[r0 * 68u + 48u], 68);
    simdgroup_load(q7f, &sKV[r0 * 68u + 56u], 68);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 2 simdgroups: sg 0 handles rows 0..7, sg 1 handles rows 8..15; 8 output tiles of 8x8 -> 64 dims! */
    simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k_lim = p.causal ? min(p.Sk, p.q_pos_off + q0 + rows) : p.Sk;
    for (uint k0 = 0u; k0 < k_lim; k0 += 32u) {
        uint bk = min(32u, k_lim - k0);
        for (uint i = tid; i < 32u * 64u; i += 64u) {
            uint r = i >> 6u, d = i & 63u;
            float kv = (r < bk && d < hd) ? k[ulong(k0 + r) * Dkv + kvh * hd + d] : 0.0f;
            sKV[r * 68u + d] = half(clamp(kv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* QK^T: [8, 64] x [32, 64]^T -> 4 tiles of [8, 8] per SG */
        simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #define A_FA64_QK(QF, OFF) do { \
            simdgroup_half8x8 kb0, kb1, kb2, kb3; \
            simdgroup_load(kb0, &sKV[ 0u * 68u + (OFF)], 68, ulong2(0, 0), true); \
            simdgroup_load(kb1, &sKV[ 8u * 68u + (OFF)], 68, ulong2(0, 0), true); \
            simdgroup_load(kb2, &sKV[16u * 68u + (OFF)], 68, ulong2(0, 0), true); \
            simdgroup_load(kb3, &sKV[24u * 68u + (OFF)], 68, ulong2(0, 0), true); \
            simdgroup_multiply_accumulate(c0, (QF), kb0, c0); \
            simdgroup_multiply_accumulate(c1, (QF), kb1, c1); \
            simdgroup_multiply_accumulate(c2, (QF), kb2, c2); \
            simdgroup_multiply_accumulate(c3, (QF), kb3, c3); \
        } while (0)
        A_FA64_QK(q0f,  0u); A_FA64_QK(q1f,  8u); A_FA64_QK(q2f, 16u); A_FA64_QK(q3f, 24u);
        A_FA64_QK(q4f, 32u); A_FA64_QK(q5f, 40u); A_FA64_QK(q6f, 48u); A_FA64_QK(q7f, 56u);
        #undef A_FA64_QK
        /* K tile in sKV is now dead -> barrier before aliasing sS onto sh_kv! */
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(c0, &sS[r0 * 36u +  0u], 36);
        simdgroup_store(c1, &sS[r0 * 36u +  8u], 36);
        simdgroup_store(c2, &sS[r0 * 36u + 16u], 36);
        simdgroup_store(c3, &sS[r0 * 36u + 24u], 36);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        /* Online Softmax across each SG's 8 rows */
        for (uint rr = 0u; rr < 8u; ++rr) {
            uint r = r0 + rr;
            if (r < rows) {
                uint gk = k0 + lane;
                bool ok = (lane < bk) && (!p.causal || gk <= (p.q_pos_off + q0 + r));
                float sv = ok ? sS[r * 36u + lane] : -INFINITY;
                float rmax = simd_max(sv);
                float mo = sM[r], mn = max(mo, rmax);
                float a = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : metal::precise::exp(mo - mn);
                float pv = (ok && mn != -INFINITY) ? metal::precise::exp(sv - mn) : 0.0f;
                float rsum = simd_sum(pv);
                if (lane == 0u) { sL[r] = fma(sL[r], a, rsum); sM[r] = mn; sA[r] = a; }
                sP[r * 36u + lane] = half(pv);
            } else {
                sP[r * 36u + lane] = half(0);
            }
        }
        /* Rescale accumulators via aliased sS scratch (each SG owns its disjoint 8 rows!) */
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(o0, &sS[r0 * 36u +  0u], 36); simdgroup_store(o1, &sS[r0 * 36u +  8u], 36);
        simdgroup_store(o2, &sS[r0 * 36u + 16u], 36); simdgroup_store(o3, &sS[r0 * 36u + 24u], 36);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = 0u; rr < 8u; ++rr) { float a = sA[r0 + rr]; sS[(r0 + rr) * 36u + lane] *= a; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(o0, &sS[r0 * 36u +  0u], 36); simdgroup_load(o1, &sS[r0 * 36u +  8u], 36);
        simdgroup_load(o2, &sS[r0 * 36u + 16u], 36); simdgroup_load(o3, &sS[r0 * 36u + 24u], 36);
        simdgroup_store(o4, &sS[r0 * 36u +  0u], 36); simdgroup_store(o5, &sS[r0 * 36u +  8u], 36);
        simdgroup_store(o6, &sS[r0 * 36u + 16u], 36); simdgroup_store(o7, &sS[r0 * 36u + 24u], 36);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = 0u; rr < 8u; ++rr) { float a = sA[r0 + rr]; sS[(r0 + rr) * 36u + lane] *= a; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(o4, &sS[r0 * 36u +  0u], 36); simdgroup_load(o5, &sS[r0 * 36u +  8u], 36);
        simdgroup_load(o6, &sS[r0 * 36u + 16u], 36); simdgroup_load(o7, &sS[r0 * 36u + 24u], 36);
        /* Barrier before reusing sh_kv as sKV for V tile! */
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 32u * 64u; i += 64u) {
            uint r = i >> 6u, d = i & 63u;
            float vv = (r < bk && d < hd) ? v[ulong(k0 + r) * Dkv + kvh * hd + d] : 0.0f;
            sKV[r * 68u + d] = half(clamp(vv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 pa, vb0, vb1, vb2, vb3, vb4, vb5, vb6, vb7;
            simdgroup_load(pa,  &sP[r0 * 36u + kk], 36);
            simdgroup_load(vb0, &sKV[kk * 68u +  0u], 68); simdgroup_load(vb1, &sKV[kk * 68u +  8u], 68);
            simdgroup_load(vb2, &sKV[kk * 68u + 16u], 68); simdgroup_load(vb3, &sKV[kk * 68u + 24u], 68);
            simdgroup_load(vb4, &sKV[kk * 68u + 32u], 68); simdgroup_load(vb5, &sKV[kk * 68u + 40u], 68);
            simdgroup_load(vb6, &sKV[kk * 68u + 48u], 68); simdgroup_load(vb7, &sKV[kk * 68u + 56u], 68);
            simdgroup_multiply_accumulate(o0, pa, vb0, o0); simdgroup_multiply_accumulate(o1, pa, vb1, o1);
            simdgroup_multiply_accumulate(o2, pa, vb2, o2); simdgroup_multiply_accumulate(o3, pa, vb3, o3);
            simdgroup_multiply_accumulate(o4, pa, vb4, o4); simdgroup_multiply_accumulate(o5, pa, vb5, o5);
            simdgroup_multiply_accumulate(o6, pa, vb6, o6); simdgroup_multiply_accumulate(o7, pa, vb7, o7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Single-pass 64-col epilogue via aliased sh_kv (sOut[16*68] float = 4,352 B)! */
    threadgroup float *sOut = &sh_kv[0];
    simdgroup_store(o0, &sOut[r0 * 68u +  0u], 68); simdgroup_store(o1, &sOut[r0 * 68u +  8u], 68);
    simdgroup_store(o2, &sOut[r0 * 68u + 16u], 68); simdgroup_store(o3, &sOut[r0 * 68u + 24u], 68);
    simdgroup_store(o4, &sOut[r0 * 68u + 32u], 68); simdgroup_store(o5, &sOut[r0 * 68u + 40u], 68);
    simdgroup_store(o6, &sOut[r0 * 68u + 48u], 68); simdgroup_store(o7, &sOut[r0 * 68u + 56u], 68);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint r = r0 + rr;
        if (r < rows) {
            float inv = (sL[r] > 0.0f) ? (1.0f / sL[r]) : 0.0f;
            device float *op = out + ulong(q0 + r) * Dq + h * hd;
            if (lane       < hd) op[lane]       = sOut[r * 68u + lane]       * inv;
            if (lane + 32u < hd) op[lane + 32u] = sOut[r * 68u + lane + 32u] * inv;
        }
    }
}

/* ---------- Parakeet Zero-Copy RelPosMHA ---------- */
struct RelAttP { uint T; uint H; uint Hd; float scale; };
kernel void be_a_relpos_sdpa(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *r [[buffer(3)]],
    device const float *bu [[buffer(4)]],
    device const float *bv [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant RelAttP &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y;
    if (h >= p.H || tq >= p.T) return;
    uint D = p.H * p.Hd;
    device const float *qh = q + ulong(tq) * D + h * p.Hd;
    device const float *buh = bu + h * p.Hd, *bvh = bv + h * p.Hd;
    float qu0 = qh[lane] + buh[lane],             qu1 = qh[32u + lane] + buh[32u + lane];
    float qu2 = qh[64u + lane] + buh[64u + lane], qu3 = qh[96u + lane] + buh[96u + lane];
    float qv0 = qh[lane] + bvh[lane],             qv1 = qh[32u + lane] + bvh[32u + lane];
    float qv2 = qh[64u + lane] + bvh[64u + lane], qv3 = qh[96u + lane] + bvh[96u + lane];

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;
    for (uint tk = 0; tk < p.T; ++tk) {
        uint irel = (p.T - 1u) - tq + tk;
        device const float *kh = k + ulong(tk) * D + h * p.Hd;
        device const float *rh = r + ulong(irel) * D + h * p.Hd;
        float dot = qu0 * kh[lane] + qu1 * kh[32u + lane] + qu2 * kh[64u + lane] + qu3 * kh[96u + lane]
                  + qv0 * rh[lane] + qv1 * rh[32u + lane] + qv2 * rh[64u + lane] + qv3 * rh[96u + lane];
        float sc = simd_sum(dot) * p.scale;
        float m_new = max(m_max, sc);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(sc - m_new);
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + ulong(tk) * D + h * p.Hd;
        a0 = fma(a0, alpha, beta * vh[lane]);
        a1 = fma(a1, alpha, beta * vh[32u + lane]);
        a2 = fma(a2, alpha, beta * vh[64u + lane]);
        a3 = fma(a3, alpha, beta * vh[96u + lane]);
        m_max = m_new;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *oh = out + ulong(tq) * D + h * p.Hd;
    oh[lane] = a0 * inv;        oh[32u + lane] = a1 * inv;
    oh[64u + lane] = a2 * inv;  oh[96u + lane] = a3 * inv;
}

struct GluP { uint T; uint D; };
kernel void be_a_glu(
    device const float *pw1 [[buffer(0)]], device float *out [[buffer(1)]],
    constant GluP &p [[buffer(2)]], uint idx [[thread_position_in_grid]])
{
    uint tot = p.T * p.D;
    if (idx >= tot) return;
    uint t = idx / p.D, d = idx % p.D;
    ulong base = ulong(t) * (2u * p.D);
    out[idx] = pw1[base + d] * sig_f(pw1[base + p.D + d]);
}

struct DwBnP { uint T; uint D; uint K; };
kernel void be_a_dwconv_bn_silu(
    device const float *inp [[buffer(0)]],
    device const float *dw_w [[buffer(1)]],
    device const float *bn_scale [[buffer(2)]],
    device const float *bn_shift [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant DwBnP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, t = gid.y;
    if (d >= p.D || t >= p.T) return;
    int pad = int(p.K >> 1u);
    device const float *wd = dw_w + ulong(d) * p.K;
    float acc = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        int ti = int(t) + int(k) - pad;
        if (ti >= 0 && uint(ti) < p.T) acc = fma(inp[ulong(ti) * p.D + d], wd[k], acc);
    }
    out[ulong(t) * p.D + d] = silu_f(fma(acc, bn_scale[d], bn_shift[d]));
}

/* ---------- Full-Bandwidth M=1..4 Group-Wise Symmetric INT8 GEMV (gs=64/32, 4 SGs x 2 rows = 8 rows/TG, 0 B alloca) ---------- */
struct Q4LinP { uint M; uint N; uint K; uint gs; uint has_bias; uint act; float res_scale; };
kernel void be_a_gemv_i8(
    device const int8_t *w [[buffer(0)]],
    device const float *w_sc [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Q4LinP &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint n = tgid.x * 8u + sg * 2u;
    if (m >= p.M || n >= p.N) return;
    uint n1 = (n + 1u < p.N) ? (n + 1u) : n;
    uint gs_shift = ctz(p.gs);
    uint ng = p.K >> gs_shift;
    device const float *xm = x + ulong(m) * p.K;
    device const int8_t *w0 = w + ulong(n) * p.K;
    device const int8_t *w1 = w + ulong(n1) * p.K;
    device const float *s0 = w_sc + ulong(n) * ng;
    device const float *s1 = w_sc + ulong(n1) * ng;
    float a0 = 0.0f, a1 = 0.0f;
    uint k4 = p.K & ~3u;
    for (uint k = lane * 4u; k < k4; k += 128u) {
        uint g = k >> gs_shift;
        float4 xv = *(device const float4 *)(xm + k);
        float4 v0 = float4(*(device const char4 *)(w0 + k));
        float4 v1 = float4(*(device const char4 *)(w1 + k));
        a0 = fma(dot(xv, v0), s0[g], a0);
        a1 = fma(dot(xv, v1), s1[g], a1);
    }
    for (uint k = k4 + lane; k < p.K; k += 32u) {
        uint g = k >> gs_shift;
        float xv = xm[k];
        a0 = fma(xv * float(w0[k]), s0[g], a0);
        a1 = fma(xv * float(w1[k]), s1[g], a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        float o0 = apply_act(a0 + ((p.has_bias != 0u) ? b[n] : 0.0f), p.act);
        if (p.res_scale > 0.0f) y[ulong(m) * p.N + n] += p.res_scale * o0;
        else y[ulong(m) * p.N + n] = o0;
        if (n + 1u < p.N) {
            float o1 = apply_act(a1 + ((p.has_bias != 0u) ? b[n + 1u] : 0.0f), p.act);
            if (p.res_scale > 0.0f) y[ulong(m) * p.N + n + 1u] += p.res_scale * o1;
            else y[ulong(m) * p.N + n + 1u] = o1;
        }
    }
}

/* ---------- Full-Bandwidth M=1..4 Affine Q4 GEMV (gs=32 or 64, 8 nibbles/u32, 0 B alloca) ---------- */
kernel void be_a_gemv_q4(
    device const uint *w_q4 [[buffer(0)]],
    device const half *sc [[buffer(1)]],
    device const half *bi [[buffer(2)]],
    device const float *b [[buffer(3)]],
    device const float *x [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Q4LinP &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint n = tgid.x * 8u + sg * 2u;
    if (m >= p.M || n >= p.N) return;
    uint kw = p.K >> 3u;
    uint ng = p.K / p.gs;
    uint n1 = (n + 1u < p.N) ? (n + 1u) : n;
    device const float *xm = x + ulong(m) * p.K;
    device const uint *w0 = w_q4 + ulong(n) * kw;
    device const uint *w1 = w_q4 + ulong(n1) * kw;
    device const half *s0 = sc + ulong(n) * ng, *b0 = bi + ulong(n) * ng;
    device const half *s1 = sc + ulong(n1) * ng, *b1 = bi + ulong(n1) * ng;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint wi = lane; wi < kw; wi += 32u) {
        uint k = wi << 3u;
        uint g = k / p.gs;
        float sc0 = float(s0[g]), bi0 = float(b0[g]);
        float sc1 = float(s1[g]), bi1 = float(b1[g]);
        uint pk0 = w0[wi], pk1 = w1[wi];
        float4 xv0 = *(device const float4 *)(xm + k);
        float4 xv1 = *(device const float4 *)(xm + k + 4u);
        float4 d0_lo = fma(float4(float(pk0 & 15u), float((pk0 >> 4u) & 15u), float((pk0 >> 8u) & 15u), float((pk0 >> 12u) & 15u)), sc0, bi0);
        float4 d0_hi = fma(float4(float((pk0 >> 16u) & 15u), float((pk0 >> 20u) & 15u), float((pk0 >> 24u) & 15u), float((pk0 >> 28u) & 15u)), sc0, bi0);
        float4 d1_lo = fma(float4(float(pk1 & 15u), float((pk1 >> 4u) & 15u), float((pk1 >> 8u) & 15u), float((pk1 >> 12u) & 15u)), sc1, bi1);
        float4 d1_hi = fma(float4(float((pk1 >> 16u) & 15u), float((pk1 >> 20u) & 15u), float((pk1 >> 24u) & 15u), float((pk1 >> 28u) & 15u)), sc1, bi1);
        a0 += dot(xv0, d0_lo) + dot(xv1, d0_hi);
        a1 += dot(xv0, d1_lo) + dot(xv1, d1_hi);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        float o0 = apply_act(a0 + ((p.has_bias != 0u) ? b[n] : 0.0f), p.act);
        if (p.res_scale > 0.0f) y[ulong(m) * p.N + n] += p.res_scale * o0;
        else y[ulong(m) * p.N + n] = o0;
        if (n + 1u < p.N) {
            float o1 = apply_act(a1 + ((p.has_bias != 0u) ? b[n + 1u] : 0.0f), p.act);
            if (p.res_scale > 0.0f) y[ulong(m) * p.N + n + 1u] += p.res_scale * o1;
            else y[ulong(m) * p.N + n + 1u] = o1;
        }
    }
}

/* ---------- GPU Q4 & INT8 Weight Dequant -> FP16 Scratch for M5 NAX / M3 Encoder GEMM ---------- */
struct DeqP { uint N; uint K; uint gs; };
kernel void be_a_dequant_q4_to_f16(
    device const uint *w_q4 [[buffer(0)]],
    device const half *sc [[buffer(1)]],
    device const half *bi [[buffer(2)]],
    device half *dst [[buffer(3)]],
    constant DeqP &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    uint kw = p.K >> 3u;
    uint tot = p.N * kw;
    if (idx >= tot) return;
    uint row = idx / kw;
    uint wi  = idx - row * kw;
    uint k   = wi << 3u;
    uint ng  = p.K / p.gs;
    uint g   = k / p.gs;
    float s  = float(sc[ulong(row) * ng + g]);
    float b  = float(bi[ulong(row) * ng + g]);
    uint pk  = w_q4[idx];
    device half *out = dst + ulong(row) * p.K + k;
    out[0] = half(clamp(fma(float(pk & 15u), s, b), -65504.0f, 65504.0f));
    out[1] = half(clamp(fma(float((pk >> 4u) & 15u), s, b), -65504.0f, 65504.0f));
    out[2] = half(clamp(fma(float((pk >> 8u) & 15u), s, b), -65504.0f, 65504.0f));
    out[3] = half(clamp(fma(float((pk >> 12u) & 15u), s, b), -65504.0f, 65504.0f));
    out[4] = half(clamp(fma(float((pk >> 16u) & 15u), s, b), -65504.0f, 65504.0f));
    out[5] = half(clamp(fma(float((pk >> 20u) & 15u), s, b), -65504.0f, 65504.0f));
    out[6] = half(clamp(fma(float((pk >> 24u) & 15u), s, b), -65504.0f, 65504.0f));
    out[7] = half(clamp(fma(float((pk >> 28u) & 15u), s, b), -65504.0f, 65504.0f));
}

kernel void be_a_dequant_i8_to_f16(
    device const int8_t *w_i8 [[buffer(0)]],
    device const float *w_sc [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant DeqP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint k4 = p.K >> 2u;
    uint tot = p.N * k4;
    if (idx >= tot) return;
    uint row = idx / k4;
    uint c4  = (idx - row * k4) << 2u;
    uint gs_shift = ctz(p.gs);
    uint ng = p.K >> gs_shift;
    uint g  = c4 >> gs_shift;
    float s = w_sc[ulong(row) * ng + g];
    char4 qv = *(device const char4 *)(w_i8 + ulong(row) * p.K + c4);
    *(device half4 *)(dst + ulong(row) * p.K + c4) = half4(clamp(float4(qv) * s, float4(-65504.0f), float4(65504.0f)));
}

/* ---------- Batched Multi-Window Parallel Audio Encoder Kernels (B_win <= 4, GOLD, 0 BC, 0 B alloca) ---------- */
struct Im2Col1dBatchP { uint B; uint T_in; uint C_in; uint T_out; uint K; uint stride; uint pad; };
kernel void be_a_im2col_1d_batched(
    device const float *inp [[buffer(0)]], /* [B, T_in, C_in] */
    device float *col [[buffer(1)]],       /* [B * T_out, C_in * K] */
    constant Im2Col1dBatchP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint ck = p.C_in * p.K;
    uint per_b = p.T_out * ck;
    uint tot = p.B * per_b;
    if (idx >= tot) return;
    uint bi = idx / per_b;
    uint r0 = idx - bi * per_b;
    uint to = r0 / ck;
    uint rem = r0 - to * ck;
    uint ci = rem / p.K;
    uint kk = rem - ci * p.K;
    int ti = int(to * p.stride + kk) - int(p.pad);
    float v = (ti >= 0 && uint(ti) < p.T_in) ? inp[(ulong(bi) * p.T_in + uint(ti)) * p.C_in + ci] : 0.0f;
    col[idx] = v;
}

struct AddPosBatchP { uint B; uint S; uint D; };
kernel void be_a_add_pos_batched(
    device float *dst [[buffer(0)]],
    device const float *pos [[buffer(1)]],
    constant AddPosBatchP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint per_b = p.S * p.D;
    uint tot = p.B * per_b;
    if (idx >= tot) return;
    uint bi = idx / per_b;
    uint rem = idx - bi * per_b;
    dst[idx] += pos[rem];
}

struct SdpaBatchP { uint B; uint Sq; uint Sk; uint Hq; uint Hkv; uint Hd; float scale; uint causal; uint q_pos_off; };
kernel void be_a_sdpa_batched(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant SdpaBatchP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y, bi = tgid.z;
    if (h >= p.Hq || tq >= p.Sq || bi >= p.B) return;
    uint kvh = h / (p.Hq / p.Hkv);
    uint Dq = p.Hq * p.Hd, Dkv = p.Hkv * p.Hd;
    ulong qb_off = ulong(bi) * p.Sq * Dq;
    ulong kvb_off = ulong(bi) * p.Sk * Dkv;
    device const float *qh = q + qb_off + ulong(tq) * Dq + h * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]        : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u]  : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u]  : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u]  : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;
    uint k_lim = p.causal ? min(p.Sk, p.q_pos_off + tq + 1u) : p.Sk;
    for (uint tk = 0u; tk < k_lim; ++tk) {
        device const float *kh = k + kvb_off + ulong(tk) * Dkv + kvh * p.Hd;
        float dot = 0.0f;
        if (lane        < p.Hd) dot = fma(q0, kh[lane],       dot);
        if (lane + 32u  < p.Hd) dot = fma(q1, kh[lane + 32u], dot);
        if (lane + 64u  < p.Hd) dot = fma(q2, kh[lane + 64u], dot);
        if (lane + 96u  < p.Hd) dot = fma(q3, kh[lane + 96u], dot);
        float sc = simd_sum(dot) * p.scale;
        float m_new = max(m_max, sc);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(sc - m_new);
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + kvb_off + ulong(tk) * Dkv + kvh * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
        m_max = m_new;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *oh = out + qb_off + ulong(tq) * Dq + h * p.Hd;
    if (lane        < p.Hd) oh[lane]       = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u] = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u] = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u] = a3 * inv;
}

/* ---------- Batched Multi-Window FlashAttention Hd<=64 (5,696 B GOLD TG SRAM, 0 BC, 0 B alloca) ---------- */
kernel void be_a_flash_sdpa_d64_batched(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant SdpaBatchP &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x, q0 = tgid.y * 16u, bi = tgid.z;
    uint hd = p.Hd;
    if (h >= p.Hq || q0 >= p.Sq || bi >= p.B || hd == 0u || hd > 64u) return;
    uint kvh = h / (p.Hq / p.Hkv);
    uint Dq = p.Hq * hd, Dkv = p.Hkv * hd;
    uint rows = min(16u, p.Sq - q0);
    device const float *q_b = q + ulong(bi) * p.Sq * Dq;
    device const float *k_b = k + ulong(bi) * p.Sk * Dkv;
    device const float *v_b = v + ulong(bi) * p.Sk * Dkv;
    device float *o_b       = out + ulong(bi) * p.Sq * Dq;

    alignas(16) threadgroup float sh_kv[32 * 34];
    alignas(16) threadgroup half  sP[16 * 36];
    threadgroup float sM[16], sL[16], sA[16];
    threadgroup half  *sKV = (threadgroup half *)&sh_kv[0];
    threadgroup float *sS  = &sh_kv[0];

    for (uint i = tid; i < 16u * 64u; i += 64u) {
        uint r = i >> 6u, d = i & 63u;
        float qv = (r < rows && d < hd) ? q_b[ulong(q0 + r) * Dq + h * hd + d] : 0.0f;
        sKV[r * 68u + d] = half(clamp(qv * p.scale, -65504.0f, 65504.0f));
    }
    if (tid < 16u) { sM[tid] = -INFINITY; sL[tid] = 0.0f; sA[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = sg * 8u;
    simdgroup_half8x8 q0f, q1f, q2f, q3f, q4f, q5f, q6f, q7f;
    simdgroup_load(q0f, &sKV[r0 * 68u +  0u], 68);
    simdgroup_load(q1f, &sKV[r0 * 68u +  8u], 68);
    simdgroup_load(q2f, &sKV[r0 * 68u + 16u], 68);
    simdgroup_load(q3f, &sKV[r0 * 68u + 24u], 68);
    simdgroup_load(q4f, &sKV[r0 * 68u + 32u], 68);
    simdgroup_load(q5f, &sKV[r0 * 68u + 40u], 68);
    simdgroup_load(q6f, &sKV[r0 * 68u + 48u], 68);
    simdgroup_load(q7f, &sKV[r0 * 68u + 56u], 68);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k_lim = p.causal ? min(p.Sk, p.q_pos_off + q0 + rows) : p.Sk;
    for (uint k0 = 0u; k0 < k_lim; k0 += 32u) {
        uint bk = min(32u, k_lim - k0);
        for (uint i = tid; i < 32u * 64u; i += 64u) {
            uint r = i >> 6u, d = i & 63u;
            float kv = (r < bk && d < hd) ? k_b[ulong(k0 + r) * Dkv + kvh * hd + d] : 0.0f;
            sKV[r * 68u + d] = half(clamp(kv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #define A_FA64B_QK(QF, OFF) do { \
            simdgroup_half8x8 kb0, kb1, kb2, kb3; \
            simdgroup_load(kb0, &sKV[ 0u * 68u + (OFF)], 68, ulong2(0, 0), true); \
            simdgroup_load(kb1, &sKV[ 8u * 68u + (OFF)], 68, ulong2(0, 0), true); \
            simdgroup_load(kb2, &sKV[16u * 68u + (OFF)], 68, ulong2(0, 0), true); \
            simdgroup_load(kb3, &sKV[24u * 68u + (OFF)], 68, ulong2(0, 0), true); \
            simdgroup_multiply_accumulate(c0, (QF), kb0, c0); \
            simdgroup_multiply_accumulate(c1, (QF), kb1, c1); \
            simdgroup_multiply_accumulate(c2, (QF), kb2, c2); \
            simdgroup_multiply_accumulate(c3, (QF), kb3, c3); \
        } while (0)
        A_FA64B_QK(q0f,  0u); A_FA64B_QK(q1f,  8u); A_FA64B_QK(q2f, 16u); A_FA64B_QK(q3f, 24u);
        A_FA64B_QK(q4f, 32u); A_FA64B_QK(q5f, 40u); A_FA64B_QK(q6f, 48u); A_FA64B_QK(q7f, 56u);
        #undef A_FA64B_QK
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(c0, &sS[r0 * 36u +  0u], 36);
        simdgroup_store(c1, &sS[r0 * 36u +  8u], 36);
        simdgroup_store(c2, &sS[r0 * 36u + 16u], 36);
        simdgroup_store(c3, &sS[r0 * 36u + 24u], 36);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0u; rr < 8u; ++rr) {
            uint r = r0 + rr;
            if (r < rows) {
                uint gk = k0 + lane;
                bool ok = (lane < bk) && (!p.causal || gk <= (p.q_pos_off + q0 + r));
                float sv = ok ? sS[r * 36u + lane] : -INFINITY;
                float rmax = simd_max(sv);
                float mo = sM[r], mn = max(mo, rmax);
                float a = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : metal::precise::exp(mo - mn);
                float pv = (ok && mn != -INFINITY) ? metal::precise::exp(sv - mn) : 0.0f;
                float rsum = simd_sum(pv);
                if (lane == 0u) { sL[r] = fma(sL[r], a, rsum); sM[r] = mn; sA[r] = a; }
                sP[r * 36u + lane] = half(pv);
            } else {
                sP[r * 36u + lane] = half(0);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(o0, &sS[r0 * 36u +  0u], 36); simdgroup_store(o1, &sS[r0 * 36u +  8u], 36);
        simdgroup_store(o2, &sS[r0 * 36u + 16u], 36); simdgroup_store(o3, &sS[r0 * 36u + 24u], 36);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = 0u; rr < 8u; ++rr) { float a = sA[r0 + rr]; sS[(r0 + rr) * 36u + lane] *= a; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(o0, &sS[r0 * 36u +  0u], 36); simdgroup_load(o1, &sS[r0 * 36u +  8u], 36);
        simdgroup_load(o2, &sS[r0 * 36u + 16u], 36); simdgroup_load(o3, &sS[r0 * 36u + 24u], 36);
        simdgroup_store(o4, &sS[r0 * 36u +  0u], 36); simdgroup_store(o5, &sS[r0 * 36u +  8u], 36);
        simdgroup_store(o6, &sS[r0 * 36u + 16u], 36); simdgroup_store(o7, &sS[r0 * 36u + 24u], 36);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rr = 0u; rr < 8u; ++rr) { float a = sA[r0 + rr]; sS[(r0 + rr) * 36u + lane] *= a; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(o4, &sS[r0 * 36u +  0u], 36); simdgroup_load(o5, &sS[r0 * 36u +  8u], 36);
        simdgroup_load(o6, &sS[r0 * 36u + 16u], 36); simdgroup_load(o7, &sS[r0 * 36u + 24u], 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 32u * 64u; i += 64u) {
            uint r = i >> 6u, d = i & 63u;
            float vv = (r < bk && d < hd) ? v_b[ulong(k0 + r) * Dkv + kvh * hd + d] : 0.0f;
            sKV[r * 68u + d] = half(clamp(vv, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 pa, vb0, vb1, vb2, vb3, vb4, vb5, vb6, vb7;
            simdgroup_load(pa,  &sP[r0 * 36u + kk], 36);
            simdgroup_load(vb0, &sKV[kk * 68u +  0u], 68); simdgroup_load(vb1, &sKV[kk * 68u +  8u], 68);
            simdgroup_load(vb2, &sKV[kk * 68u + 16u], 68); simdgroup_load(vb3, &sKV[kk * 68u + 24u], 68);
            simdgroup_load(vb4, &sKV[kk * 68u + 32u], 68); simdgroup_load(vb5, &sKV[kk * 68u + 40u], 68);
            simdgroup_load(vb6, &sKV[kk * 68u + 48u], 68); simdgroup_load(vb7, &sKV[kk * 68u + 56u], 68);
            simdgroup_multiply_accumulate(o0, pa, vb0, o0); simdgroup_multiply_accumulate(o1, pa, vb1, o1);
            simdgroup_multiply_accumulate(o2, pa, vb2, o2); simdgroup_multiply_accumulate(o3, pa, vb3, o3);
            simdgroup_multiply_accumulate(o4, pa, vb4, o4); simdgroup_multiply_accumulate(o5, pa, vb5, o5);
            simdgroup_multiply_accumulate(o6, pa, vb6, o6); simdgroup_multiply_accumulate(o7, pa, vb7, o7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sOut = &sh_kv[0];
    simdgroup_store(o0, &sOut[r0 * 68u +  0u], 68); simdgroup_store(o1, &sOut[r0 * 68u +  8u], 68);
    simdgroup_store(o2, &sOut[r0 * 68u + 16u], 68); simdgroup_store(o3, &sOut[r0 * 68u + 24u], 68);
    simdgroup_store(o4, &sOut[r0 * 68u + 32u], 68); simdgroup_store(o5, &sOut[r0 * 68u + 40u], 68);
    simdgroup_store(o6, &sOut[r0 * 68u + 48u], 68); simdgroup_store(o7, &sOut[r0 * 68u + 56u], 68);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint r = r0 + rr;
        if (r < rows) {
            float inv = (sL[r] > 0.0f) ? (1.0f / sL[r]) : 0.0f;
            device float *op = o_b + ulong(q0 + r) * Dq + h * hd;
            if (lane       < hd) op[lane]       = sOut[r * 68u + lane]       * inv;
            if (lane + 32u < hd) op[lane + 32u] = sOut[r * 68u + lane + 32u] * inv;
        }
    }
}

/* ---------- Batched Per-Window Moonshine GroupNorm(1, D) & Partial RoPE (GOLD, 0 BC, 0 B alloca) ---------- */
struct Gn1BatchP { uint B; uint T; uint D; float eps; };
kernel void be_a_gn1_stats_batched(
    device const float *x [[buffer(0)]],
    device float *stats [[buffer(1)]], /* [B * 2]: mean, inv_std per window */
    constant Gn1BatchP &p [[buffer(2)]],
    uint bi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (bi >= p.B) return;
    uint N = p.T * p.D;
    device const float *xb = x + ulong(bi) * N;
    threadgroup float sm0[8], sm1[8];
    float s1 = 0.0f;
    for (uint i = tid; i < N; i += 256u) s1 += xb[i];
    s1 = simd_sum(s1);
    if (lane == 0u) sm0[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
        if (lane == 0u) sm0[0] = tot / float(max(N, 1u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm0[0], s2 = 0.0f;
    for (uint i = tid; i < N; i += 256u) { float d = xb[i] - mean; s2 = fma(d, d, s2); }
    s2 = simd_sum(s2);
    if (lane == 0u) sm1[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0u) {
            stats[bi * 2u]      = mean;
            stats[bi * 2u + 1u] = rsqrt(tot / float(max(N, 1u)) + p.eps);
        }
    }
}

kernel void be_a_gn1_apply_batched(
    device float *x [[buffer(0)]],
    device const float *stats [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *b [[buffer(3)]],
    constant Gn1BatchP &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    uint per_b = p.T * p.D;
    uint tot = p.B * per_b;
    if (idx >= tot) return;
    uint bi = idx / per_b;
    uint rem = idx - bi * per_b;
    uint c = rem % p.D;
    x[idx] = fma((x[idx] - stats[bi * 2u]) * stats[bi * 2u + 1u], w[c], b[c]);
}

struct RopeBatchP { uint B; uint T; uint H; uint Hd; uint rot_dim; uint pos_off; float theta; };
kernel void be_a_partial_rope_batched(
    device float *x [[buffer(0)]],
    constant RopeBatchP &p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint pair = gid.x, h = gid.y, bt = gid.z;
    uint half_rot = p.rot_dim >> 1u;
    if (pair >= half_rot || h >= p.H || bt >= p.B * p.T) return;
    uint bi = bt / p.T;
    uint t  = bt - bi * p.T;
    float inv_f = pow(p.theta, -float(2u * pair) / float(p.rot_dim));
    float ang = float(p.pos_off + t) * inv_f;
    float c = cos(ang), s = sin(ang);
    ulong base = (ulong(bt) * p.H + h) * p.Hd + 2u * pair;
    float x0 = x[base], x1 = x[base + 1u];
    x[base]      = x0 * c - x1 * s;
    x[base + 1u] = x0 * s + x1 * c;
}

/* ---------- Batched Parakeet Conv2D, PW2D, RelPosSDPA & DwConv+BN+SiLU (0 B TG SRAM GOLD, 0 BC, 0 B alloca) ---------- */
struct Conv2dBatchP { uint B; uint T_in; uint W_in; uint C_in; uint T_out; uint W_out; uint C_out; uint dw; uint do_relu; };
kernel void be_a_conv2d_k3s2_batched(
    device const float *inp [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Conv2dBatchP &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint co = gid.x, wo = gid.y, bto = gid.z;
    if (co >= p.C_out || wo >= p.W_out || bto >= p.B * p.T_out) return;
    uint bi = bto / p.T_out;
    uint to = bto - bi * p.T_out;
    int ti0 = int(to * 2u) - 1;
    int wi0 = int(wo * 2u) - 1;
    device const float *inp_b = inp + ulong(bi) * p.T_in * p.W_in * p.C_in;
    float acc = b[co];
    if (p.dw != 0u) {
        device const float *wc = w + ulong(co) * 9u;
        for (int kt = 0; kt < 3; ++kt) {
            int ti = ti0 + kt;
            if (ti < 0 || uint(ti) >= p.T_in) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int wi = wi0 + kw;
                if (wi < 0 || uint(wi) >= p.W_in) continue;
                acc = fma(inp_b[(ulong(ti) * p.W_in + uint(wi)) * p.C_in + co], wc[kt * 3 + kw], acc);
            }
        }
    } else {
        device const float *wc = w + ulong(co) * 9u * p.C_in;
        for (int kt = 0; kt < 3; ++kt) {
            int ti = ti0 + kt;
            if (ti < 0 || uint(ti) >= p.T_in) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int wi = wi0 + kw;
                if (wi < 0 || uint(wi) >= p.W_in) continue;
                device const float *in_px = inp_b + (ulong(ti) * p.W_in + uint(wi)) * p.C_in;
                device const float *w_px = wc + ulong(kt * 3 + kw) * p.C_in;
                for (uint ci = 0; ci < p.C_in; ++ci) acc = fma(in_px[ci], w_px[ci], acc);
            }
        }
    }
    if (p.do_relu != 0u && acc < 0.0f) acc = 0.0f;
    out[(ulong(bto) * p.W_out + wo) * p.C_out + co] = acc;
}

struct RelAttBatchP { uint B; uint T; uint H; uint Hd; float scale; };
kernel void be_a_relpos_sdpa_batched(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *r [[buffer(3)]],
    device const float *bu [[buffer(4)]],
    device const float *bv [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant RelAttBatchP &p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y, bi = tgid.z;
    if (h >= p.H || tq >= p.T || bi >= p.B) return;
    uint D = p.H * p.Hd;
    ulong boff = ulong(bi) * p.T * D;
    device const float *qh = q + boff + ulong(tq) * D + h * p.Hd;
    device const float *buh = bu + h * p.Hd, *bvh = bv + h * p.Hd;
    float qu0 = qh[lane] + buh[lane],             qu1 = qh[32u + lane] + buh[32u + lane];
    float qu2 = qh[64u + lane] + buh[64u + lane], qu3 = qh[96u + lane] + buh[96u + lane];
    float qv0 = qh[lane] + bvh[lane],             qv1 = qh[32u + lane] + bvh[32u + lane];
    float qv2 = qh[64u + lane] + bvh[64u + lane], qv3 = qh[96u + lane] + bvh[96u + lane];

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;
    for (uint tk = 0; tk < p.T; ++tk) {
        uint irel = (p.T - 1u) - tq + tk;
        device const float *kh = k + boff + ulong(tk) * D + h * p.Hd;
        device const float *rh = r + ulong(irel) * D + h * p.Hd;
        float dot = qu0 * kh[lane] + qu1 * kh[32u + lane] + qu2 * kh[64u + lane] + qu3 * kh[96u + lane]
                  + qv0 * rh[lane] + qv1 * rh[32u + lane] + qv2 * rh[64u + lane] + qv3 * rh[96u + lane];
        float sc = simd_sum(dot) * p.scale;
        float m_new = max(m_max, sc);
        float alpha = (m_max == -INFINITY) ? 0.0f : metal::precise::exp(m_max - m_new);
        float beta  = metal::precise::exp(sc - m_new);
        l_sum = fma(l_sum, alpha, beta);
        device const float *vh = v + boff + ulong(tk) * D + h * p.Hd;
        a0 = fma(a0, alpha, beta * vh[lane]);
        a1 = fma(a1, alpha, beta * vh[32u + lane]);
        a2 = fma(a2, alpha, beta * vh[64u + lane]);
        a3 = fma(a3, alpha, beta * vh[96u + lane]);
        m_max = m_new;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *oh = out + boff + ulong(tq) * D + h * p.Hd;
    oh[lane] = a0 * inv;        oh[32u + lane] = a1 * inv;
    oh[64u + lane] = a2 * inv;  oh[96u + lane] = a3 * inv;
}

struct DwBnBatchP { uint B; uint T; uint D; uint K; };
kernel void be_a_dwconv_bn_silu_batched(
    device const float *inp [[buffer(0)]],
    device const float *dw_w [[buffer(1)]],
    device const float *bn_scale [[buffer(2)]],
    device const float *bn_shift [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant DwBnBatchP &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, bt = gid.y;
    if (d >= p.D || bt >= p.B * p.T) return;
    uint bi = bt / p.T;
    uint t  = bt - bi * p.T;
    int pad = int(p.K >> 1u);
    device const float *wd = dw_w + ulong(d) * p.K;
    device const float *in_b = inp + ulong(bi) * p.T * p.D;
    float acc = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        int ti = int(t) + int(k) - pad;
        if (ti >= 0 && uint(ti) < p.T) acc = fma(in_b[ulong(ti) * p.D + d], wd[k], acc);
    }
    out[ulong(bt) * p.D + d] = silu_f(fma(acc, bn_scale[d], bn_shift[d]));
}
)MSL";

/* ============================================================================
 * 2. Metal 4.0 M5 NAX Kernels (58 TFLOPS FP16, Fused Epilogue)
 * ============================================================================ */
static const char* kMetalAudioNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float nax_silu(float x) { return x / (1.0f + metal::precise::exp(-x)); }
inline float nax_gelu(float x) {
    float ax = fabs(x * 0.7071067811865475f);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    float e = (x < 0.0f ? -1.0f : 1.0f) * (1.0f - p * metal::precise::exp(-ax * ax));
    return 0.5f * x * (1.0f + e);
}
inline float nax_act(float x, uint act) {
    if (act == 1u) return nax_silu(x);
    if (act == 2u) return nax_gelu(x);
    if (act == 3u) return metal::precise::tanh(clamp(x, -15.0f, 15.0f));
    return x;
}

kernel void be_a_nax_f32_to_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint i4 = idx << 2u;
    if (i4 + 3u < n) {
        float4 v = clamp(*(device const float4 *)(src + i4), float4(-65504.0f), float4(65504.0f));
        *(device half4 *)(dst + i4) = half4(v);
    } else {
        for (uint j = 0u; j < 4u && (i4 + j) < n; ++j) dst[i4 + j] = half(clamp(src[i4 + j], -65504.0f, 65504.0f));
    }
}

struct NaxLinP { uint M; uint N; uint K; uint has_bias; uint act; float res_scale; };
kernel void be_a_nax_f16_64x128(
    device half *A [[buffer(0)]],
    device half *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant NaxLinP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint y_col = tgid.x * 128u, y_row = tgid.y * 64u;
    if (y_row >= p.M || y_col >= p.N) return;
    uint rows = min(64u, p.M - y_row);
    uint cols = min(128u, p.N - y_col);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using dev_h_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    dev_h_t tA(A + ulong(y_row) * p.K, dextents<int, 2>(int(p.K), int(rows)), array<int, 2>{1, int(p.K)});
    dev_h_t tB(B + ulong(y_col) * p.K, dextents<int, 2>(int(p.K), int(cols)), array<int, 2>{1, int(p.K)});
    auto ct = op.get_destination_cooperative_tensor<dev_h_t, dev_h_t, float>();
    op.run(tA, tB, ct);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            auto idx = ct.get_multidimensional_index(i);
            uint lr = uint(idx[1]), lc = uint(idx[0]);
            if (lr < rows && lc < cols) {
                uint gm = y_row + lr, gn = y_col + lc;
                float v = ct[i] + ((p.has_bias != 0u) ? bias[gn] : 0.0f);
                v = nax_act(v, p.act);
                if (p.res_scale > 0.0f) C[ulong(gm) * p.N + gn] += p.res_scale * v;
                else C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}
)MSL";

/* ============================================================================
 * 3. Unified Metal Audio Context (M5 NAX + M1-M4 Metal 3.2 + GEMV + AOT)
 * ============================================================================ */
static void be_audio_install_process_guards() {
    std::signal(SIGPIPE, SIG_IGN);
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        rlim_t target = 65536;
        if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < target) target = rl.rlim_max;
        if (rl.rlim_cur < target) {
            struct rlimit next = rl;
            next.rlim_cur = target;
            if (setrlimit(RLIMIT_NOFILE, &next) != 0) {
                rlim_t fallback = (rlim_t)10240;
#ifdef OPEN_MAX
                if ((rlim_t)OPEN_MAX > fallback) fallback = (rlim_t)OPEN_MAX;
#endif
                if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < fallback) fallback = rl.rlim_max;
                if (rl.rlim_cur < fallback) {
                    next.rlim_cur = fallback;
                    (void)setrlimit(RLIMIT_NOFILE, &next);
                }
            }
        }
    }
}

struct BeAudioLatencyGuard {
    id<NSObject> tok = nil;
    BeAudioLatencyGuard() {
        tok = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)
                              reason:@"BloodEngine Metal Audio Inference"];
    }
    ~BeAudioLatencyGuard() {
        if (tok) [[NSProcessInfo processInfo] endActivity:tok];
    }
    BeAudioLatencyGuard(const BeAudioLatencyGuard&) = delete;
    BeAudioLatencyGuard& operator=(const BeAudioLatencyGuard&) = delete;
};

static inline bool be_audio_wait_cb(id<MTLCommandBuffer> cb, const char* tag = "audio") {
    if (!cb) {
        fprintf(stderr, "[AUDIO-METAL] nil command buffer for '%s'\n", tag ? tag : "cb");
        return false;
    }
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError* err = [cb error];
        fprintf(stderr, "[AUDIO-METAL] command buffer '%s' failed (status=%ld): %s\n",
                tag ? tag : "cb", (long)[cb status],
                err ? [[err localizedDescription] UTF8String] : "unknown GPU/watchdog error");
        return false;
    }
    return true;
}

enum AudioQuantMode : uint32_t { AQ_F16 = 0u, AQ_INT8 = 1u, AQ_Q4 = 2u };

static const char* audio_quant_name(AudioQuantMode qm) {
    if (qm == AQ_INT8) return "int8";
    if (qm == AQ_Q4)   return "q4";
    return "f16";
}

struct AudioLin {
    id<MTLBuffer> w_f16 = nil;
    id<MTLBuffer> w_i8  = nil;
    id<MTLBuffer> w_sc  = nil;
    id<MTLBuffer> w_q4  = nil;
    id<MTLBuffer> q4_sc = nil;
    id<MTLBuffer> q4_bi = nil;
    id<MTLBuffer> bias  = nil;
    uint32_t N = 0, K = 0, i8_gs = 64u, q4_gs = 64u;
};

struct MtlAudioCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil, lib4 = nil;
    std::unique_ptr<BeMetalAotLibraryCache> aot_cache;
    BeMetalLoadResult base_lib_res;
    BeMetalLoadResult nax_lib_res;
    double shader_load_ms = 0.0;
    bool metal_aot_enabled = true;
    bool has_nax = false;
    AudioQuantMode qmode = AQ_F16;
    id<MTLComputePipelineState> p_c2d, p_pw2, p_im2c1d, p_lin, p_gemv, p_gemv_i8, p_gemv_q4, p_deq_q4, p_deq_i8, p_ln;
    id<MTLComputePipelineState> p_gn1_st, p_gn1_ap, p_add, p_embp, p_rope, p_swiglu;
    id<MTLComputePipelineState> p_sdpa, p_sdpa_dec, p_flash64, p_relatt, p_glu, p_dwbn;
    id<MTLComputePipelineState> p_im2c1d_b = nil, p_add_pos_b = nil, p_sdpa_b = nil, p_flash64_b = nil;
    id<MTLComputePipelineState> p_gn1_st_b = nil, p_gn1_ap_b = nil, p_rope_b = nil;
    id<MTLComputePipelineState> p_c2d_b = nil, p_relatt_b = nil, p_dwbn_b = nil;
    id<MTLComputePipelineState> p_nax_f2h = nil, p_nax_f16 = nil;
    id<MTLBuffer> dummy = nil;
    id<MTLBuffer> b_nax_xh = nil, b_deq_w = nil;
    size_t nax_x_cap = 0, deq_w_cap = 0;

    void print_aot_telemetry() const {
        BeMetalAotStats st = aot_cache ? aot_cache->stats() : BeMetalAotStats{};
        printf("METAL_AOT engine=audio enabled=%d nax=%d tier=%s nax_tier=%s shader_load_ms=%.2f lib_ms=%.2f pso_ms=%.2f aot_hits=%llu archive_hits=%llu pso_misses=%llu jit=%llu\n",
               metal_aot_enabled ? 1 : 0, has_nax ? 1 : 0,
               be_metal_load_tier_name(base_lib_res.tier),
               has_nax ? be_metal_load_tier_name(nax_lib_res.tier) : "none",
               shader_load_ms,
               (double)st.library_load_us / 1000.0,
               (double)st.pso_build_us / 1000.0,
               (unsigned long long)st.aot_hits,
               (unsigned long long)st.archive_hits,
               (unsigned long long)st.pso_misses,
               (unsigned long long)st.jit_fallbacks);
    }

    bool init(AudioQuantMode qm, bool metal_aot_on = true) {
        qmode = qm;
        metal_aot_enabled = metal_aot_on && !be_metal_force_jit();
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = [dev newCommandQueue];
        if (!queue) return false;
        aot_cache = std::make_unique<BeMetalAotLibraryCache>(dev);

        auto t_sh0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        BeMetalLoadOptions lo;
        lo.want_nax               = false;
        lo.fast_math              = true;
        lo.force_jit              = !metal_aot_on;
        lo.background_aot_compile = metal_aot_on;
        lib = aot_cache->load_library("audio", kMetalAudioMSL, std::strlen(kMetalAudioMSL), lo, &base_lib_res, &err);
        if (!lib) {
            fprintf(stderr, "Audio MSL compile error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto mk = [&](const char* n) -> id<MTLComputePipelineState> {
            return aot_cache->get_pso("audio", lib, n, false);
        };
        p_c2d     = mk("be_a_conv2d_k3s2");
        p_pw2     = mk("be_a_pw2d_relu");
        p_im2c1d  = mk("be_a_im2col_1d");
        p_lin     = mk("be_a_linear_f16_sg");
        p_gemv    = mk("be_a_gemv_f16");
        p_gemv_i8 = mk("be_a_gemv_i8");
        p_gemv_q4 = mk("be_a_gemv_q4");
        p_deq_q4  = mk("be_a_dequant_q4_to_f16");
        p_deq_i8  = mk("be_a_dequant_i8_to_f16");
        p_ln      = mk("be_a_layernorm");
        p_gn1_st  = mk("be_a_gn1_stats");
        p_gn1_ap  = mk("be_a_gn1_apply");
        p_add     = mk("be_a_add_inplace");
        p_embp    = mk("be_a_embed_pos");
        p_rope    = mk("be_a_partial_rope");
        p_swiglu  = mk("be_a_swiglu_val_gate");
        p_sdpa      = mk("be_a_sdpa_general");
        p_sdpa_dec  = mk("be_a_sdpa_decode");
        p_flash64   = mk("be_a_flash_sdpa_d64");
        p_relatt    = mk("be_a_relpos_sdpa");
        p_glu       = mk("be_a_glu");
        p_dwbn      = mk("be_a_dwconv_bn_silu");
        p_im2c1d_b  = mk("be_a_im2col_1d_batched");
        p_add_pos_b = mk("be_a_add_pos_batched");
        p_sdpa_b    = mk("be_a_sdpa_batched");
        p_flash64_b = mk("be_a_flash_sdpa_d64_batched");
        p_gn1_st_b  = mk("be_a_gn1_stats_batched");
        p_gn1_ap_b  = mk("be_a_gn1_apply_batched");
        p_rope_b    = mk("be_a_partial_rope_batched");
        p_c2d_b     = mk("be_a_conv2d_k3s2_batched");
        p_relatt_b  = mk("be_a_relpos_sdpa_batched");
        p_dwbn_b    = mk("be_a_dwconv_bn_silu_batched");
        dummy       = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (!dummy) return false;
        memset([dummy contents], 0, 64);

        has_nax = be_metal_device_supports_nax(dev);
        if (has_nax) {
            BeMetalLoadOptions lo4;
            lo4.want_nax               = true;
            lo4.fast_math              = true;
            lo4.force_jit              = !metal_aot_on;
            lo4.background_aot_compile = metal_aot_on;
            NSError* e4 = nil;
            lib4 = aot_cache->load_library("audio", kMetalAudioNaxMSL, std::strlen(kMetalAudioNaxMSL), lo4, &nax_lib_res, &e4);
            if (lib4) {
                auto mk4 = [&](const char* n) -> id<MTLComputePipelineState> {
                    return aot_cache->get_pso("audio", lib4, n, true);
                };
                p_nax_f2h = mk4("be_a_nax_f32_to_f16");
                p_nax_f16 = mk4("be_a_nax_f16_64x128");
                if (!p_nax_f2h || !p_nax_f16) has_nax = false;
            } else {
                fprintf(stderr, "[AUDIO-NAX] Metal 4.0 compile failed: %s\n", e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                has_nax = false;
            }
        }
        shader_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sh0).count();
        if (metal_aot_enabled) (void)aot_cache->save_archives();
        bool ok = (p_lin != nil && p_gemv != nil && p_gemv_i8 != nil && p_gemv_q4 != nil && p_deq_q4 != nil && p_deq_i8 != nil &&
                   p_im2c1d_b != nil && p_add_pos_b != nil && p_sdpa_b != nil && p_flash64_b != nil &&
                   p_gn1_st_b != nil && p_gn1_ap_b != nil && p_rope_b != nil && p_c2d_b != nil && p_relatt_b != nil && p_dwbn_b != nil);
        if (ok) print_aot_telemetry();
        return ok;
    }

    bool ensure_nax_x(size_t elems) {
        if (elems > nax_x_cap) {
            id<MTLBuffer> nb = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            if (!nb) return false;
            b_nax_xh = nb;
            nax_x_cap = elems;
        }
        return (b_nax_xh != nil);
    }

    bool ensure_deq_w(size_t elems) {
        if (elems > deq_w_cap) {
            id<MTLBuffer> nb = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            if (!nb) return false;
            b_deq_w = nb;
            deq_w_cap = elems;
        }
        return (b_deq_w != nil);
    }

    AudioLin make_lin(const std::vector<float>& w, const std::vector<float>* bias, uint32_t N, uint32_t K,
                      uint64_t& wt_bytes, bool keep_f16_for_emb = false)
    {
        AudioLin L;
        L.N = N; L.K = K;
        if (N == 0u || K == 0u || w.size() < (size_t)N * K) return L;
        bool quantized = false;
        if (qmode == AQ_Q4 && !keep_f16_for_emb && K >= 32u && (K & 31u) == 0u) {
            uint32_t gs = ((K & 63u) == 0u) ? 64u : 32u;
            uint32_t ng = K / gs, kw = K >> 3u;
            L.q4_gs = gs;
            L.w_q4  = [dev newBufferWithLength:(size_t)N * kw * 4 options:MTLResourceStorageModeShared];
            L.q4_sc = [dev newBufferWithLength:(size_t)N * ng * 2 options:MTLResourceStorageModeShared];
            L.q4_bi = [dev newBufferWithLength:(size_t)N * ng * 2 options:MTLResourceStorageModeShared];
            if (!L.w_q4 || !L.q4_sc || !L.q4_bi) {
                L.w_q4 = nil; L.q4_sc = nil; L.q4_bi = nil;
                return L;
            }
            uint32_t* qp = (uint32_t*)[L.w_q4 contents];
            __fp16* sp = (__fp16*)[L.q4_sc contents];
            __fp16* bp = (__fp16*)[L.q4_bi contents];
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = w.data() + (size_t)r * K;
                for (uint32_t g = 0; g < ng; ++g) {
                    const float* grp = row + (size_t)g * gs;
                    float mn = grp[0], mx = grp[0];
                    for (uint32_t i = 1; i < gs; ++i) { mn = std::min(mn, grp[i]); mx = std::max(mx, grp[i]); }
                    float s = (mx > mn) ? ((mx - mn) / 15.0f) : 1e-6f;
                    __fp16 hs = (__fp16)s, hb = (__fp16)mn;
                    float fs = (float)hs, fb = (float)hb;
                    if (fs <= 0.0f) fs = 1e-6f;
                    sp[(size_t)r * ng + g] = hs;
                    bp[(size_t)r * ng + g] = hb;
                    float inv = 1.0f / fs;
                    for (uint32_t w8 = 0; w8 < gs; w8 += 8u) {
                        uint32_t pack = 0u;
                        for (uint32_t b = 0; b < 8u; ++b) {
                            int q = (int)lroundf((grp[w8 + b] - fb) * inv);
                            uint32_t uq = (uint32_t)std::max(0, std::min(15, q));
                            pack |= (uq << (b * 4u));
                        }
                        qp[(size_t)r * kw + ((g * gs + w8) >> 3u)] = pack;
                    }
                }
            }
            wt_bytes += (size_t)N * kw * 4 + (size_t)N * ng * 4;
            quantized = true;
        } else if (qmode == AQ_INT8 && !keep_f16_for_emb && K >= 32u && (K & 31u) == 0u) {
            uint32_t gs = ((K & 63u) == 0u) ? 64u : 32u;
            uint32_t ng = K / gs;
            L.i8_gs = gs;
            L.w_i8 = [dev newBufferWithLength:(size_t)N * K options:MTLResourceStorageModeShared];
            L.w_sc = [dev newBufferWithLength:(size_t)N * ng * 4 options:MTLResourceStorageModeShared];
            if (!L.w_i8 || !L.w_sc) {
                L.w_i8 = nil; L.w_sc = nil;
                return L;
            }
            int8_t* qi = (int8_t*)[L.w_i8 contents];
            float* sc = (float*)[L.w_sc contents];
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = w.data() + (size_t)r * K;
                for (uint32_t g = 0; g < ng; ++g) {
                    const float* grp = row + (size_t)g * gs;
                    float am = 0.0f;
                    for (uint32_t c = 0; c < gs; ++c) am = std::max(am, fabsf(grp[c]));
                    float s = (am > 0.0f) ? (am / 127.0f) : 0.0f;
                    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    sc[(size_t)r * ng + g] = s;
                    int8_t* qg = qi + (size_t)r * K + (size_t)g * gs;
                    for (uint32_t c = 0; c < gs; ++c) {
                        int q = (int)lroundf(grp[c] * inv);
                        qg[c] = (int8_t)std::max(-127, std::min(127, q));
                    }
                }
            }
            wt_bytes += (size_t)N * K + (size_t)N * ng * 4;
            quantized = true;
        }
        if (!quantized || keep_f16_for_emb) {
            L.w_f16 = [dev newBufferWithLength:(size_t)N * K * 2 options:MTLResourceStorageModeShared];
            if (!L.w_f16) return L;
            __fp16* dh = (__fp16*)[L.w_f16 contents];
            for (size_t i = 0; i < (size_t)N * K; ++i) {
                float v = w[i];
                if (v > 65504.0f) v = 65504.0f; else if (v < -65504.0f) v = -65504.0f;
                dh[i] = (__fp16)v;
            }
            wt_bytes += (size_t)N * K * 2;
        }
        if (bias && !bias->empty()) {
            L.bias = [dev newBufferWithBytes:bias->data() length:bias->size() * 4 options:MTLResourceStorageModeShared];
            wt_bytes += bias->size() * 4;
        }
        return L;
    }

    void enc_lin(id<MTLComputeCommandEncoder> enc, const AudioLin& L, id<MTLBuffer> xb, size_t xoff,
                 id<MTLBuffer> yb, size_t yoff, uint32_t M, uint32_t act = 0u, float rsc = 0.0f)
    {
        struct { uint32_t M, N, K, hb, act; float rsc; } lp = { M, L.N, L.K, L.bias ? 1u : 0u, act, rsc };
        if (M <= 4u) {
            if (L.w_q4) {
                struct { uint32_t M, N, K, gs, hb, act; float rsc; } qp = { M, L.N, L.K, L.q4_gs, L.bias ? 1u : 0u, act, rsc };
                [enc setComputePipelineState:p_gemv_q4];
                [enc setBuffer:L.w_q4 offset:0 atIndex:0]; [enc setBuffer:L.q4_sc offset:0 atIndex:1];
                [enc setBuffer:L.q4_bi offset:0 atIndex:2]; [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:3];
                [enc setBuffer:xb offset:xoff atIndex:4]; [enc setBuffer:yb offset:yoff atIndex:5];
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((L.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (L.w_i8) {
                struct { uint32_t M, N, K, gs, hb, act; float rsc; } ip = { M, L.N, L.K, L.i8_gs, L.bias ? 1u : 0u, act, rsc };
                [enc setComputePipelineState:p_gemv_i8];
                [enc setBuffer:L.w_i8 offset:0 atIndex:0]; [enc setBuffer:L.w_sc offset:0 atIndex:1];
                [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:2];
                [enc setBuffer:xb offset:xoff atIndex:3]; [enc setBuffer:yb offset:yoff atIndex:4];
                [enc setBytes:&ip length:sizeof(ip) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((L.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            [enc setComputePipelineState:p_gemv];
            [enc setBuffer:L.w_f16 offset:0 atIndex:0];
            [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:1];
            [enc setBuffer:xb offset:xoff atIndex:2];
            [enc setBuffer:yb offset:yoff atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((L.N + 7u) / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        /* Unpack group-wise Q4 or INT8 (gs=64/32) weights to FP16 scratch for M5 NAX FP16 (58 TFLOPS) or Metal 3 SG GEMM */
        id<MTLBuffer> w_half = L.w_f16;
        if (!w_half && L.w_q4) {
            if (!ensure_deq_w((size_t)L.N * L.K)) return;
            struct { uint32_t N, K, gs; } dp = { L.N, L.K, L.q4_gs };
            [enc setComputePipelineState:p_deq_q4];
            [enc setBuffer:L.w_q4 offset:0 atIndex:0]; [enc setBuffer:L.q4_sc offset:0 atIndex:1];
            [enc setBuffer:L.q4_bi offset:0 atIndex:2]; [enc setBuffer:b_deq_w offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake((size_t)L.N * (L.K >> 3u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            w_half = b_deq_w;
        } else if (!w_half && L.w_i8) {
            if (!ensure_deq_w((size_t)L.N * L.K)) return;
            struct { uint32_t N, K, gs; } dp = { L.N, L.K, L.i8_gs };
            [enc setComputePipelineState:p_deq_i8];
            [enc setBuffer:L.w_i8 offset:0 atIndex:0]; [enc setBuffer:L.w_sc offset:0 atIndex:1];
            [enc setBuffer:b_deq_w offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake((size_t)L.N * (L.K >> 2u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            w_half = b_deq_w;
        }
        if (!w_half) return;
        if (has_nax && M >= 32u && L.N >= 32u && L.K >= 64u && (L.K & 15u) == 0u && ensure_nax_x((size_t)M * L.K)) {
            uint32_t nx = M * L.K;
            [enc setComputePipelineState:p_nax_f2h];
            [enc setBuffer:xb offset:xoff atIndex:0];
            [enc setBuffer:b_nax_xh offset:0 atIndex:1];
            [enc setBytes:&nx length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nx + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_nax_f16];
            [enc setBuffer:b_nax_xh offset:0 atIndex:0];
            [enc setBuffer:w_half offset:0 atIndex:1];
            [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:2];
            [enc setBuffer:yb offset:yoff atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((L.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:p_lin];
        [enc setBuffer:w_half offset:0 atIndex:0];
        [enc setBuffer:(L.bias ? L.bias : dummy) offset:0 atIndex:1];
        [enc setBuffer:xb offset:xoff atIndex:2];
        [enc setBuffer:yb offset:yoff atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((L.N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_ln(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, id<MTLBuffer> wb, id<MTLBuffer> bb,
                id<MTLBuffer> yb, uint32_t M, uint32_t D, float eps = 1e-5f)
    {
        struct { uint32_t M, D; float eps; uint32_t hb; } p = { M, D, eps, bb ? 1u : 0u };
        [enc setComputePipelineState:p_ln];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:(bb ? bb : dummy) offset:0 atIndex:2];
        [enc setBuffer:yb offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
};

/* ============================================================================
 * 4. Multi-Channel (1..16 ch) WAV/PCM Ingestion (Int16/24/32 + IEEE F32/F64 -> 16 kHz Mono),
 *    JSON Config Helpers, Whisper 400-pt Slaney Mel, & BPE/SPM Tokenizers
 * ============================================================================ */
static bool be_audio_ingest_pcm_to_mono_16k(
    const uint8_t* data_ptr, size_t data_bytes,
    uint16_t audio_fmt, uint16_t channels, uint16_t bits_per_sample, uint32_t sample_rate,
    BeWavAudio& out)
{
    if (!data_ptr || data_bytes == 0 || channels == 0 || channels > 16u || sample_rate == 0) return false;
    uint32_t bytes_per_sample = bits_per_sample / 8u;
    if (bytes_per_sample == 0u || (bits_per_sample % 8u) != 0u) return false;
    size_t frame_bytes = (size_t)bytes_per_sample * (size_t)channels;
    size_t frames = data_bytes / frame_bytes;
    if (frames == 0) return false;

    std::vector<float> mono(frames, 0.0f);
    const double inv_ch = 1.0 / (double)channels;
    if (audio_fmt == 1u && bits_per_sample == 8u) {
        for (size_t i = 0; i < frames; ++i) {
            double s = 0.0;
            const uint8_t* fp = data_ptr + i * frame_bytes;
            for (uint16_t c = 0; c < channels; ++c) {
                s += ((double)fp[c] - 128.0) * (1.0 / 128.0);
            }
            mono[i] = (float)(s * inv_ch);
        }
    } else if (audio_fmt == 1u && bits_per_sample == 16u) {
        for (size_t i = 0; i < frames; ++i) {
            double s = 0.0;
            const uint8_t* fp = data_ptr + i * frame_bytes;
            for (uint16_t c = 0; c < channels; ++c) {
                int16_t v = 0; memcpy(&v, fp + (size_t)c * 2u, 2);
                s += (double)v * (1.0 / 32768.0);
            }
            mono[i] = (float)(s * inv_ch);
        }
    } else if (audio_fmt == 1u && bits_per_sample == 24u) {
        for (size_t i = 0; i < frames; ++i) {
            double s = 0.0;
            const uint8_t* fp = data_ptr + i * frame_bytes;
            for (uint16_t c = 0; c < channels; ++c) {
                const uint8_t* p = fp + (size_t)c * 3u;
                int32_t v = (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u));
                if (v & 0x00800000) v |= (int32_t)0xFF000000u; /* sign-extend 24-bit LE */
                s += (double)v * (1.0 / 8388608.0);
            }
            mono[i] = (float)(s * inv_ch);
        }
    } else if (audio_fmt == 1u && bits_per_sample == 32u) {
        for (size_t i = 0; i < frames; ++i) {
            double s = 0.0;
            const uint8_t* fp = data_ptr + i * frame_bytes;
            for (uint16_t c = 0; c < channels; ++c) {
                int32_t v = 0; memcpy(&v, fp + (size_t)c * 4u, 4);
                s += (double)v * (1.0 / 2147483648.0);
            }
            mono[i] = (float)(s * inv_ch);
        }
    } else if (audio_fmt == 3u && bits_per_sample == 32u) {
        for (size_t i = 0; i < frames; ++i) {
            double s = 0.0;
            const uint8_t* fp = data_ptr + i * frame_bytes;
            for (uint16_t c = 0; c < channels; ++c) {
                float v = 0.0f; memcpy(&v, fp + (size_t)c * 4u, 4);
                if (std::isfinite(v)) s += (double)v;
            }
            mono[i] = (float)(s * inv_ch);
        }
    } else if (audio_fmt == 3u && bits_per_sample == 64u) {
        for (size_t i = 0; i < frames; ++i) {
            double s = 0.0;
            const uint8_t* fp = data_ptr + i * frame_bytes;
            for (uint16_t c = 0; c < channels; ++c) {
                double v = 0.0; memcpy(&v, fp + (size_t)c * 8u, 8);
                if (std::isfinite(v)) s += v;
            }
            mono[i] = (float)(s * inv_ch);
        }
    } else {
        return false;
    }

    if (sample_rate != 16000u && mono.size() > 1u) {
        double ratio = 16000.0 / (double)sample_rate;
        size_t n_out = std::max<size_t>(1u, (size_t)llround((double)mono.size() * ratio));
        std::vector<float> res(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            double src = (double)i / ratio;
            size_t i0 = std::min((size_t)src, mono.size() - 1u);
            size_t i1 = std::min(i0 + 1u, mono.size() - 1u);
            double f = src - (double)i0;
            res[i] = (float)((double)mono[i0] * (1.0 - f) + (double)mono[i1] * f);
        }
        mono.swap(res);
    }
    out.sample_rate = 16000u;
    out.pcm.swap(mono);
    return !out.pcm.empty();
}

static bool be_audio_parse_wav_bytes_16k(const uint8_t* buf, size_t len, BeWavAudio& out) {
    if (!buf || len < 44u) return false;
    if (memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8, "WAVE", 4) != 0) return false;
    uint16_t audio_fmt = 1u, channels = 1u, bits_per_sample = 16u;
    uint32_t sr = 16000u;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_bytes = 0u;
    size_t pos = 12u;
    while (pos + 8u <= len) {
        uint32_t csz = 0u;
        memcpy(&csz, buf + pos + 4u, 4);
        const uint8_t* cid = buf + pos;
        pos += 8u;
        if (pos + csz > len) csz = (uint32_t)(len - pos);
        if (memcmp(cid, "fmt ", 4) == 0 && csz >= 16u) {
            memcpy(&audio_fmt, buf + pos, 2);
            memcpy(&channels, buf + pos + 2u, 2);
            memcpy(&sr, buf + pos + 4u, 4);
            memcpy(&bits_per_sample, buf + pos + 14u, 2);
            if (audio_fmt == 0xFFFEu && csz >= 40u) {
                uint16_t sub_fmt = 0u;
                memcpy(&sub_fmt, buf + pos + 24u, 2);
                audio_fmt = sub_fmt;
            }
        } else if (memcmp(cid, "data", 4) == 0) {
            data_ptr = buf + pos;
            data_bytes = csz;
            break;
        }
        pos += csz + (csz & 1u);
    }
    return be_audio_ingest_pcm_to_mono_16k(data_ptr, data_bytes, audio_fmt, channels, bits_per_sample, sr, out);
}

static bool be_audio_load_wav_16k_multich(const std::string& path, BeWavAudio& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 44) { fclose(f); return false; }
    std::vector<uint8_t> buf((size_t)sz);
    bool rd = (fread(buf.data(), 1, buf.size(), f) == buf.size());
    fclose(f);
    return rd && be_audio_parse_wav_bytes_16k(buf.data(), buf.size(), out);
}

/* Full-featured RIFF/WAVE reference audio decoder (PCM 8/16/24/32 + IEEE F32/F64 + 0xFFFE,
 * preserving stereo or downmixing to mono, arbitrary target sample-rate resampling). */
struct BeRefWavAudio {
    uint32_t sample_rate = 0u;
    uint32_t channels    = 0u;
    std::vector<float> pcm; /* interleaved [frames * channels] */
};

static bool be_audio_decode_riff_wave_ref(
    const uint8_t* buf, size_t len, uint32_t target_sr, bool want_stereo, BeRefWavAudio& out)
{
    out = BeRefWavAudio{};
    if (!buf || len < 44u) return false;
    if (memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8, "WAVE", 4) != 0) return false;
    uint16_t audio_fmt = 0u, channels = 0u, bits_per_sample = 0u;
    uint32_t sr = 0u;
    bool got_fmt = false;
    const uint8_t* data_ptr = nullptr;
    size_t data_bytes = 0u;
    size_t pos = 12u;
    while (pos + 8u <= len) {
        uint32_t csz = 0u;
        memcpy(&csz, buf + pos + 4u, 4);
        const uint8_t* cid = buf + pos;
        pos += 8u;
        size_t avail = std::min<size_t>(csz, len - pos);
        if (memcmp(cid, "fmt ", 4) == 0 && avail >= 16u) {
            memcpy(&audio_fmt, buf + pos, 2);
            memcpy(&channels, buf + pos + 2u, 2);
            memcpy(&sr, buf + pos + 4u, 4);
            memcpy(&bits_per_sample, buf + pos + 14u, 2);
            if (audio_fmt == 0xFFFEu && avail >= 40u) {
                uint16_t sub_fmt = 0u;
                memcpy(&sub_fmt, buf + pos + 24u, 2);
                audio_fmt = sub_fmt;
            }
            got_fmt = true;
        } else if (memcmp(cid, "data", 4) == 0) {
            data_ptr = buf + pos;
            data_bytes = avail;
            break;
        }
        size_t adv = (size_t)csz + ((size_t)csz & 1u);
        if (adv > len - pos) break;
        pos += adv;
    }
    if (!got_fmt || !data_ptr || data_bytes == 0u || channels == 0u || channels > 16u || sr == 0u || sr > 384000u) return false;
    if (bits_per_sample == 0u || (bits_per_sample & 7u) != 0u) return false;
    uint32_t bps = bits_per_sample / 8u;
    size_t frame_bytes = (size_t)bps * (size_t)channels;
    size_t frames = data_bytes / frame_bytes;
    if (frames == 0u) return false;

    auto rd = [&](const uint8_t* p, float& v) -> bool {
        if (audio_fmt == 1u && bits_per_sample == 8u)  { v = ((float)p[0] - 128.0f) * (1.0f / 128.0f); return true; }
        if (audio_fmt == 1u && bits_per_sample == 16u) { int16_t s = 0; memcpy(&s, p, 2); v = (float)s * (1.0f / 32768.0f); return true; }
        if (audio_fmt == 1u && bits_per_sample == 24u) {
            int32_t s = (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u));
            if (s & 0x00800000) s |= (int32_t)0xFF000000u;
            v = (float)((double)s * (1.0 / 8388608.0)); return true;
        }
        if (audio_fmt == 1u && bits_per_sample == 32u) { int32_t s = 0; memcpy(&s, p, 4); v = (float)((double)s * (1.0 / 2147483648.0)); return true; }
        if (audio_fmt == 3u && bits_per_sample == 32u) { float s = 0.0f; memcpy(&s, p, 4); v = std::isfinite(s) ? s : 0.0f; return true; }
        if (audio_fmt == 3u && bits_per_sample == 64u) { double s = 0.0; memcpy(&s, p, 8); v = std::isfinite(s) ? (float)s : 0.0f; return true; }
        return false;
    };
    float probe = 0.0f;
    if (!rd(data_ptr, probe)) return false;

    const uint32_t out_ch = want_stereo ? 2u : 1u;
    std::vector<float> dec(frames * out_ch, 0.0f);
    for (size_t i = 0; i < frames; ++i) {
        const uint8_t* fp = data_ptr + i * frame_bytes;
        if (!want_stereo) {
            double acc = 0.0;
            for (uint32_t c = 0; c < channels; ++c) { float s = 0.0f; (void)rd(fp + (size_t)c * bps, s); acc += s; }
            dec[i] = (float)(acc / (double)channels);
        } else if (channels == 1u) {
            float s = 0.0f; (void)rd(fp, s); dec[i * 2u] = s; dec[i * 2u + 1u] = s;
        } else if (channels == 2u) {
            float l = 0.0f, r = 0.0f; (void)rd(fp, l); (void)rd(fp + bps, r); dec[i * 2u] = l; dec[i * 2u + 1u] = r;
        } else {
            double al = 0.0, ar = 0.0; uint32_t nl = 0u, nr = 0u;
            for (uint32_t c = 0; c < channels; ++c) {
                float s = 0.0f; (void)rd(fp + (size_t)c * bps, s);
                if ((c & 1u) == 0u) { al += s; ++nl; } else { ar += s; ++nr; }
            }
            dec[i * 2u] = nl ? (float)(al / nl) : 0.0f;
            dec[i * 2u + 1u] = nr ? (float)(ar / nr) : dec[i * 2u];
        }
    }
    const uint32_t eff_sr = (target_sr > 0u) ? target_sr : sr;
    if (eff_sr != sr && frames > 1u) {
        double ratio = (double)eff_sr / (double)sr;
        size_t n_out = std::max<size_t>(1u, (size_t)llround((double)frames * ratio));
        std::vector<float> res(n_out * out_ch, 0.0f);
        for (size_t i = 0; i < n_out; ++i) {
            double src = (double)i / ratio;
            size_t i0 = std::min<size_t>((size_t)src, frames - 1u);
            size_t i1 = std::min<size_t>(i0 + 1u, frames - 1u);
            double f = src - (double)i0;
            for (uint32_t c = 0; c < out_ch; ++c)
                res[i * out_ch + c] = (float)(dec[i0 * out_ch + c] * (1.0 - f) + dec[i1 * out_ch + c] * f);
        }
        dec.swap(res);
    }
    out.sample_rate = eff_sr;
    out.channels = out_ch;
    out.pcm.swap(dec);
    return !out.pcm.empty();
}

static bool be_audio_load_ref_wav(const std::string& path, uint32_t target_sr, bool want_stereo, BeRefWavAudio& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 44 || sz > (256L << 20)) { fclose(f); return false; }
    std::vector<uint8_t> buf((size_t)sz);
    bool rd = (fread(buf.data(), 1, buf.size(), f) == buf.size());
    fclose(f);
    return rd && be_audio_decode_riff_wave_ref(buf.data(), buf.size(), target_sr, want_stereo, out);
}

static std::string read_file_str(const std::string& p) {
    std::ifstream ifs(p);
    if (!ifs.is_open()) return "";
    std::stringstream ss; ss << ifs.rdbuf();
    return ss.str();
}

static int64_t json_int(const std::string& s, const std::string& key, int64_t def) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return def;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos) return def;
    ++pos;
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    if (pos >= s.size() || (s[pos] != '-' && (s[pos] < '0' || s[pos] > '9'))) return def;
    return strtoll(s.c_str() + pos, nullptr, 10);
}

static double json_float(const std::string& s, const std::string& key, double def) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return def;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos) return def;
    ++pos;
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    if (pos >= s.size()) return def;
    return strtod(s.c_str() + pos, nullptr);
}

static std::string json_str(const std::string& s, const std::string& key, const std::string& def = "") {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return def;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos) return def;
    size_t q1 = s.find('"', pos + 1);
    if (q1 == std::string::npos) return def;
    size_t q2 = s.find('"', q1 + 1);
    if (q2 == std::string::npos) return def;
    return s.substr(q1 + 1, q2 - q1 - 1);
}

/* Lightweight vocab map loader from vocab.json or tokenizer.json */
static std::unordered_map<uint32_t, std::string> load_json_vocab(const std::string& model_dir) {
    std::unordered_map<uint32_t, std::string> id2tok;
    auto parse_obj = [&](const std::string& txt, size_t start) {
        size_t pos = start;
        while (pos < txt.size() && txt[pos] != '{') ++pos;
        if (pos >= txt.size()) return;
        ++pos;
        while (pos < txt.size()) {
            while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t' || txt[pos] == ',')) ++pos;
            if (pos >= txt.size() || txt[pos] == '}') break;
            if (txt[pos] != '"') { ++pos; continue; }
            ++pos;
            std::string tok;
            while (pos < txt.size() && txt[pos] != '"') {
                if (txt[pos] == '\\' && pos + 1 < txt.size()) {
                    ++pos;
                    if (txt[pos] == 'u' && pos + 4 < txt.size()) {
                        unsigned int cp = (unsigned int)strtoul(txt.substr(pos + 1, 4).c_str(), nullptr, 16);
                        if (cp < 0x80u) tok.push_back((char)cp);
                        else if (cp < 0x800u) {
                            tok.push_back((char)(0xC0u | (cp >> 6u)));
                            tok.push_back((char)(0x80u | (cp & 0x3Fu)));
                        } else {
                            tok.push_back((char)(0xE0u | (cp >> 12u)));
                            tok.push_back((char)(0x80u | ((cp >> 6u) & 0x3Fu)));
                            tok.push_back((char)(0x80u | (cp & 0x3Fu)));
                        }
                        pos += 4;
                    } else if (txt[pos] == 'n') tok.push_back('\n');
                    else if (txt[pos] == 't') tok.push_back('\t');
                    else if (txt[pos] == 'r') tok.push_back('\r');
                    else tok.push_back(txt[pos]);
                } else {
                    tok.push_back(txt[pos]);
                }
                ++pos;
            }
            if (pos < txt.size()) ++pos;
            while (pos < txt.size() && txt[pos] != ':') ++pos;
            if (pos < txt.size()) ++pos;
            while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\t')) ++pos;
            if (pos < txt.size() && txt[pos] >= '0' && txt[pos] <= '9') {
                char* endp = nullptr;
                unsigned long id = strtoul(txt.c_str() + pos, &endp, 10);
                id2tok[(uint32_t)id] = tok;
                pos = (size_t)(endp - txt.c_str());
            }
        }
    };
    std::string vj = read_file_str(model_dir + "/vocab.json");
    if (!vj.empty()) parse_obj(vj, 0);
    if (id2tok.empty()) {
        std::string tj = read_file_str(model_dir + "/tokenizer.json");
        size_t vp = tj.find("\"vocab\"");
        if (vp != std::string::npos) parse_obj(tj, vp + 7);
    }
    return id2tok;
}

static std::string gpt2_bpe_decode(const std::unordered_map<uint32_t, std::string>& id2tok, const std::vector<uint32_t>& ids) {
    /* Build GPT-2 unicode codepoint -> byte table */
    static std::unordered_map<uint32_t, uint8_t> cp2b;
    if (cp2b.empty()) {
        std::vector<uint8_t> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back((uint8_t)b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back((uint8_t)b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back((uint8_t)b);
        std::vector<uint32_t> cs(bs.begin(), bs.end());
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), (uint8_t)b) == bs.end()) {
                bs.push_back((uint8_t)b);
                cs.push_back(256u + n++);
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) cp2b[cs[i]] = bs[i];
    }
    std::string out;
    for (uint32_t id : ids) {
        auto it = id2tok.find(id);
        if (it == id2tok.end()) continue;
        const std::string& p = it->second;
        if (p.size() >= 4 && p[0] == '<' && p[1] == '|' && p[p.size()-2] == '|' && p.back() == '>') continue;
        size_t i = 0;
        while (i < p.size()) {
            uint8_t c0 = (uint8_t)p[i];
            uint32_t cp = 0;
            size_t adv = 1;
            if ((c0 & 0x80u) == 0u) { cp = c0; }
            else if ((c0 & 0xE0u) == 0xC0u && i + 1 < p.size()) { cp = ((c0 & 0x1Fu) << 6u) | ((uint8_t)p[i+1] & 0x3Fu); adv = 2; }
            else if ((c0 & 0xF0u) == 0xE0u && i + 2 < p.size()) { cp = ((c0 & 0x0Fu) << 12u) | (((uint8_t)p[i+1] & 0x3Fu) << 6u) | ((uint8_t)p[i+2] & 0x3Fu); adv = 3; }
            auto bit = cp2b.find(cp);
            if (bit != cp2b.end()) out.push_back((char)bit->second);
            else out.append(p, i, adv);
            i += adv;
        }
    }
    size_t f = out.find_first_not_of(" \t\r\n");
    return (f == std::string::npos) ? "" : out.substr(f);
}

/* Exact OpenAI Whisper 400-pt DFT (16 x 25 mixed-radix) + Slaney 80/128-bin Mel Spectrogram [3000, n_mels] */
static void be_whisper_mel(const std::vector<float>& pcm, uint32_t n_mels, std::vector<float>& out_mel) {
    constexpr uint32_t N_SAMPLES = 480000u, HOP = 160u, FRAMES = 3000u, N_BINS = 201u;
    std::vector<float> pad_pcm(N_SAMPLES, 0.0f);
    size_t copy_n = std::min<size_t>(pcm.size(), N_SAMPLES);
    memcpy(pad_pcm.data(), pcm.data(), copy_n * sizeof(float));

    /* Precompute 400-pt periodic Hann window, 16x25 DFT twiddles, and Slaney filterbank */
    double win[400];
    for (uint32_t i = 0; i < 400u; ++i) win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / 400.0);

    auto hz2mel = [](double hz) { return (hz < 1000.0) ? (3.0 * hz / 200.0) : (15.0 + 27.0 * log(hz / 1000.0) / log(6.4)); };
    auto mel2hz = [](double m)  { return (m < 15.0) ? (200.0 * m / 3.0) : (1000.0 * pow(6.4, (m - 15.0) / 27.0)); };
    double mmax = hz2mel(8000.0);
    std::vector<double> edges(n_mels + 2u);
    for (uint32_t i = 0; i < n_mels + 2u; ++i) edges[i] = mel2hz(mmax * (double)i / (double)(n_mels + 1u));
    std::vector<float> fb((size_t)n_mels * N_BINS, 0.0f);
    for (uint32_t b = 0; b < n_mels; ++b) {
        double lo = edges[b], mid = edges[b + 1], hi = edges[b + 2], norm = 2.0 / (hi - lo);
        for (uint32_t k = 0; k < N_BINS; ++k) {
            double f = 16000.0 * (double)k / 400.0;
            double tri = std::max(0.0, std::min((f - lo) / (mid - lo), (hi - f) / (hi - mid)));
            fb[(size_t)b * N_BINS + k] = (float)(tri * norm);
        }
    }

    double w25r[25][25], w25i[25][25], w400r[25][16], w400i[25][16], w16r[8], w16i[8];
    for (int k = 0; k < 25; ++k) for (int n = 0; n < 25; ++n) {
        double a = -2.0 * M_PI * (k * n) / 25.0; w25r[k][n] = cos(a); w25i[k][n] = sin(a);
    }
    for (int n1 = 0; n1 < 25; ++n1) for (int k2 = 0; k2 < 16; ++k2) {
        double a = -2.0 * M_PI * (n1 * k2) / 400.0; w400r[n1][k2] = cos(a); w400i[n1][k2] = sin(a);
    }
    for (int k = 0; k < 8; ++k) {
        double a = -2.0 * M_PI * k / 16.0; w16r[k] = cos(a); w16i[k] = sin(a);
    }
    static constexpr int BITREV16[16] = {0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15};

    std::vector<float> pow_mat((size_t)FRAMES * N_BINS);
    double xr[400], midr[400], midi[400], lr[16], li[16];
    for (uint32_t f = 0; f < FRAMES; ++f) {
        int center = (int)(f * HOP);
        for (int j = 0; j < 400; ++j) {
            int at = center + j - 200;
            int idx = (at < 0) ? -at : ((at >= (int)N_SAMPLES) ? (2 * (int)N_SAMPLES - 2 - at) : at);
            idx = std::max(0, std::min((int)N_SAMPLES - 1, idx));
            xr[j] = (double)pad_pcm[idx] * win[j];
        }
        for (int n1 = 0; n1 < 25; ++n1) {
            for (int i = 0; i < 16; ++i) { lr[i] = xr[BITREV16[i] * 25 + n1]; li[i] = 0.0; }
            for (int half = 1; half < 16; half <<= 1) {
                int step = half << 1, stride = 8 / half;
                for (int st = 0; st < 16; st += step) {
                    for (int k = 0; k < half; ++k) {
                        double wr = w16r[k * stride], wi = w16i[k * stride];
                        double ur = lr[st + k], ui = li[st + k];
                        double vr = lr[st + k + half], vi = li[st + k + half];
                        double tr = wr * vr - wi * vi, ti = wr * vi + wi * vr;
                        lr[st + k] = ur + tr; li[st + k] = ui + ti;
                        lr[st + k + half] = ur - tr; li[st + k + half] = ui - ti;
                    }
                }
            }
            for (int k2 = 0; k2 < 16; ++k2) {
                double ar = lr[k2], ai = li[k2], wr = w400r[n1][k2], wi = w400i[n1][k2];
                midr[k2 * 25 + n1] = ar * wr - ai * wi;
                midi[k2 * 25 + n1] = ar * wi + ai * wr;
            }
        }
        float* prow = pow_mat.data() + (size_t)f * N_BINS;
        for (int k = 0; k < (int)N_BINS; ++k) {
            int k1 = k >> 4, k2 = k & 15;
            double sr = 0.0, si = 0.0;
            const double *mr = &midr[k2 * 25], *mi = &midi[k2 * 25];
            const double *wr = w25r[k1], *wi = w25i[k1];
            for (int n1 = 0; n1 < 25; ++n1) {
                sr += mr[n1] * wr[n1] - mi[n1] * wi[n1];
                si += mr[n1] * wi[n1] + mi[n1] * wr[n1];
            }
            prow[k] = (float)(sr * sr + si * si);
        }
    }
    /* AMX-accelerated BLAS sgemm: [3000, 201] x [n_mels, 201]^T -> [3000, n_mels] */
    out_mel.resize((size_t)FRAMES * n_mels);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)FRAMES, (int)n_mels, (int)N_BINS,
                1.0f, pow_mat.data(), (int)N_BINS, fb.data(), (int)N_BINS,
                0.0f, out_mel.data(), (int)n_mels);
    float mx = -1e30f;
    for (float& v : out_mel) { v = log10f(std::max(v, 1e-10f)); if (v > mx) mx = v; }
    float fl = mx - 8.0f;
    for (float& v : out_mel) v = (std::max(v, fl) + 4.0f) * 0.25f;
}

/* ============================================================================
 * 5. Architecture 1: Parakeet-TDT 0.6B v3 (M5 NAX + AMX BLAS TDT Decoder)
 * ============================================================================ */
struct MtlConfLayer {
    id<MTLBuffer> nff1_w, nff1_b, natt_w, natt_b, bu, bv, nconv_w, nconv_b, dw_w, bn_sc, bn_sh, nff2_w, nff2_b, nout_w, nout_b;
    AudioLin ff1_w1, ff1_w2, q_w, k_w, v_w, pos_w, o_w, pw1_w, pw2_w, ff2_w1, ff2_w2;
};

struct TdtTimedToken { uint32_t id; uint32_t frame; uint32_t dur; };

static std::vector<TdtTimedToken> fast_tdt_decode_blas_timed(const BeParakeetTdtDecoder& tdt, const float* enc_proj, uint32_t valid_rows) {
    const uint32_t H = tdt.pred_h, JH = tdt.joint_h, JOUT = tdt.joint_out;
    std::vector<float> h0(H, 0.0f), c0(H, 0.0f), h1(H, 0.0f), c1(H, 0.0f);
    std::vector<float> pred_proj(JH, 0.0f), inp(H, 0.0f), gates(4u * H, 0.0f), logits(JOUT, 0.0f);

    auto lstm_blas = [&](int l, const float* x, float* h, float* c) {
        memcpy(gates.data(), tdt.bias[l].data(), 4u * H * 4);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)(4u * H), (int)H, 1.0f, tdt.wx[l].data(), (int)H, x, 1, 1.0f, gates.data(), 1);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)(4u * H), (int)H, 1.0f, tdt.wh[l].data(), (int)H, h, 1, 1.0f, gates.data(), 1);
        for (uint32_t j = 0; j < H; ++j) {
            float gi = 1.0f / (1.0f + expf(-gates[j]));
            float gf = 1.0f / (1.0f + expf(-gates[H + j]));
            float gg = tanhf(gates[2u * H + j]);
            float go = 1.0f / (1.0f + expf(-gates[3u * H + j]));
            c[j] = gf * c[j] + gi * gg;
            h[j] = go * tanhf(c[j]);
        }
    };
    auto step_pred = [&](int32_t tok_id) {
        if (tok_id >= 0 && (uint32_t)tok_id < tdt.vocab_size) memcpy(inp.data(), &tdt.embed[(size_t)tok_id * H], H * 4);
        else memset(inp.data(), 0, H * 4);
        lstm_blas(0, inp.data(), h0.data(), c0.data());
        lstm_blas(1, h0.data(), h1.data(), c1.data());
        memcpy(pred_proj.data(), tdt.pred_b.data(), JH * 4);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)JH, (int)H, 1.0f, tdt.pred_w.data(), (int)H, h1.data(), 1, 1.0f, pred_proj.data(), 1);
    };
    step_pred(-1);

    std::vector<TdtTimedToken> tokens;
    std::vector<float> jh(JH);
    const uint32_t n_tok = tdt.vocab_size + 1u, n_dur = JOUT - n_tok;
    uint32_t t = 0, sym_on_t = 0;
    while (t < valid_rows) {
        const float* et = enc_proj + (size_t)t * JH;
        for (uint32_t j = 0; j < JH; ++j) { float s = et[j] + pred_proj[j]; jh[j] = (s > 0.0f) ? s : 0.0f; }
        memcpy(logits.data(), tdt.jout_b.data(), JOUT * 4);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)JOUT, (int)JH, 1.0f, tdt.jout_w.data(), (int)JH, jh.data(), 1, 1.0f, logits.data(), 1);
        uint32_t best_tok = tdt.blank_id; float best_tv = -1e30f;
        for (uint32_t k = 0; k < n_tok; ++k) if (logits[k] > best_tv) { best_tv = logits[k]; best_tok = k; }
        uint32_t best_dur = 1u; float best_dv = -1e30f;
        for (uint32_t d = 0; d < n_dur; ++d) if (logits[n_tok + d] > best_dv) { best_dv = logits[n_tok + d]; best_dur = d; }
        if (best_tok == tdt.blank_id) {
            t += std::max(1u, best_dur); sym_on_t = 0;
        } else {
            tokens.push_back({ best_tok, t, std::max(1u, best_dur) });
            step_pred((int32_t)best_tok);
            if (best_dur > 0u) { t += best_dur; sym_on_t = 0; }
            else if (++sym_on_t >= 10u) { ++t; sym_on_t = 0; }
        }
    }
    return tokens;
}

struct AudioRunOpts {
    bool profile_ms = false;
    bool use_vad = false;
    uint32_t vad_min_silence_ms = 2000u;
    uint32_t batch_windows = 4u;
    std::string timestamps_fmt; /* "", "json", or "tsv" */
};

struct AudioWindowSpan {
    size_t offset = 0u;
    size_t count = 0u;
    uint64_t t_start_ms = 0u;
    uint64_t t_end_ms = 0u;
};

static inline AudioWindowSpan make_audio_window_span(size_t offset, size_t count) {
    AudioWindowSpan s;
    s.offset = offset;
    s.count = count;
    s.t_start_ms = ((uint64_t)offset * 1000ULL) / 16000ULL;
    s.t_end_ms   = ((uint64_t)(offset + count) * 1000ULL) / 16000ULL;
    return s;
}

static std::vector<AudioWindowSpan> be_plan_audio_windows(
    size_t total_samples, size_t threshold_samples, size_t window_samples, size_t stride_samples = 0u)
{
    std::vector<AudioWindowSpan> spans;
    if (total_samples == 0u || total_samples <= threshold_samples || window_samples == 0u) {
        spans.push_back(make_audio_window_span(0u, total_samples));
        return spans;
    }
    size_t stride = (stride_samples > 0u && stride_samples <= window_samples) ? stride_samples : window_samples;
    for (size_t off = 0u; off < total_samples; off += stride) {
        size_t cnt = std::min(window_samples, total_samples - off);
        spans.push_back(make_audio_window_span(off, cnt));
        if (off + cnt >= total_samples) break;
    }
    return spans;
}

/* ---------- Fast C++/NEON Energy + Spectral-Flatness VAD Chunking (skips >2.0s silence) ---------- */
static void be_audio_vad_frame_stats_neon(const float* pcm, size_t n, float& rms_out, float& sfm_out) {
    if (!pcm || n == 0u) { rms_out = 0.0f; sfm_out = 1.0f; return; }
    float sum_sq = 0.0f;
    size_t i = 0u;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        float32x4_t v0 = vld1q_f32(pcm + i);
        float32x4_t v1 = vld1q_f32(pcm + i + 4u);
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
    }
    sum_sq = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < n; ++i) sum_sq += pcm[i] * pcm[i];
    rms_out = sqrtf(sum_sq / (float)n);

    /* 64-pt Radix-2 FFT Welch-averaged power spectrum over frame -> Spectral Flatness Measure (k=1..31, 250..7750 Hz) */
    static const struct VadFft64 {
        float hann[64];
        float wr[32], wi[32];
        int bitrev[64];
        VadFft64() {
            for (int j = 0; j < 64; ++j) {
                hann[j] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)j / 64.0f);
                int r = 0, x = j;
                for (int b = 0; b < 6; ++b) { r = (r << 1) | (x & 1); x >>= 1; }
                bitrev[j] = r;
            }
            for (int k = 0; k < 32; ++k) {
                float a = -2.0f * (float)M_PI * (float)k / 64.0f;
                wr[k] = cosf(a); wi[k] = sinf(a);
            }
        }
    } kFft;

    float psd[32];
    memset(psd, 0, sizeof(psd));
    const size_t n_blocks = std::max<size_t>(1u, std::min<size_t>(4u, n / 64u));
    const size_t step = (n >= 64u && n_blocks > 1u) ? ((n - 64u) / (n_blocks - 1u)) : 0u;
    float xr[64], xi[64];
    for (size_t blk = 0u; blk < n_blocks; ++blk) {
        size_t off = blk * step;
        for (int j = 0; j < 64; ++j) {
            int src_i = kFft.bitrev[j];
            float v = (off + (size_t)src_i < n) ? pcm[off + (size_t)src_i] : 0.0f;
            xr[j] = v * kFft.hann[src_i];
            xi[j] = 0.0f;
        }
        for (int half = 1; half < 64; half <<= 1) {
            int stp = half << 1, tw_stride = 32 / half;
            for (int st = 0; st < 64; st += stp) {
                for (int k = 0; k < half; ++k) {
                    float tr = kFft.wr[k * tw_stride] * xr[st + k + half] - kFft.wi[k * tw_stride] * xi[st + k + half];
                    float ti = kFft.wr[k * tw_stride] * xi[st + k + half] + kFft.wi[k * tw_stride] * xr[st + k + half];
                    xr[st + k + half] = xr[st + k] - tr;
                    xi[st + k + half] = xi[st + k] - ti;
                    xr[st + k] += tr;
                    xi[st + k] += ti;
                }
            }
        }
        for (int k = 1; k < 32; ++k) psd[k] += xr[k] * xr[k] + xi[k] * xi[k];
    }
    double log_sum = 0.0, lin_sum = 0.0;
    constexpr double kEps = 1e-12;
    for (int k = 1; k < 32; ++k) {
        double p = (double)psd[k] / (double)n_blocks;
        log_sum += log(p + kEps);
        lin_sum += p;
    }
    double geom = exp(log_sum / 31.0);
    double arith = lin_sum / 31.0 + kEps;
    sfm_out = (float)std::max(0.0, std::min(1.0, geom / arith));
}

static std::vector<AudioWindowSpan> be_vad_plan_windows(
    const std::vector<float>& pcm,
    size_t window_samples,
    size_t stride_samples,
    uint32_t min_silence_ms = 2000u,
    uint64_t* skipped_ms_out = nullptr,
    float energy_thresh = 0.008f,
    float sfm_thresh = 0.62f,
    float high_energy_override = 0.12f)
{
    if (skipped_ms_out) *skipped_ms_out = 0u;
    if (pcm.empty()) return {};
    constexpr size_t kFrameSamps = 320u; /* 20 ms @ 16 kHz */
    const size_t n_frames = (pcm.size() + kFrameSamps - 1u) / kFrameSamps;
    std::vector<uint8_t> raw_act(n_frames, 0u);
    for (size_t f = 0u; f < n_frames; ++f) {
        size_t off = f * kFrameSamps;
        size_t cnt = std::min(kFrameSamps, pcm.size() - off);
        float rms = 0.0f, sfm = 1.0f;
        be_audio_vad_frame_stats_neon(pcm.data() + off, cnt, rms, sfm);
        if (rms >= energy_thresh && (sfm <= sfm_thresh || rms >= high_energy_override)) {
            raw_act[f] = 1u;
        }
    }
    /* 200 ms (10-frame) pre/post hangover padding so speech edges are never clipped */
    constexpr size_t kHang = 10u;
    std::vector<uint8_t> act(n_frames, 0u);
    for (size_t f = 0u; f < n_frames; ++f) {
        if (!raw_act[f]) continue;
        size_t lo = (f > kHang) ? (f - kHang) : 0u;
        size_t hi = std::min(n_frames, f + kHang + 1u);
        for (size_t j = lo; j < hi; ++j) act[j] = 1u;
    }
    /* Merge speech islands separated by silence <= min_silence_ms (only skip gaps > 2.0s!) */
    const size_t min_sil_frames = std::max<size_t>(1u, (size_t)min_silence_ms / 20u);
    std::vector<std::pair<size_t, size_t>> islands;
    size_t fi = 0u;
    while (fi < n_frames) {
        while (fi < n_frames && !act[fi]) ++fi;
        if (fi >= n_frames) break;
        size_t beg = fi;
        while (fi < n_frames && act[fi]) ++fi;
        size_t end = fi;
        if (!islands.empty() && (beg - islands.back().second) <= min_sil_frames) {
            islands.back().second = end;
        } else {
            islands.push_back({ beg, end });
        }
    }
    std::vector<AudioWindowSpan> out;
    uint64_t kept_samps = 0u;
    for (const auto& isl : islands) {
        size_t s0 = isl.first * kFrameSamps;
        size_t s1 = std::min(pcm.size(), isl.second * kFrameSamps);
        if (s1 <= s0) continue;
        size_t seg_len = s1 - s0;
        kept_samps += seg_len;
        auto sub = be_plan_audio_windows(seg_len, window_samples, window_samples, stride_samples);
        for (const auto& sw : sub) {
            out.push_back(make_audio_window_span(s0 + sw.offset, sw.count));
        }
    }
    if (skipped_ms_out) {
        size_t skip_samps = (pcm.size() > kept_samps) ? (pcm.size() - (size_t)kept_samps) : 0u;
        *skipped_ms_out = ((uint64_t)skip_samps * 1000ULL) / 16000ULL;
    }
    return out;
}

/* ---------- Structured Segment & Word-Level Timestamp Metadata (JSON / TSV) ---------- */
struct AudioWordTimestamp {
    std::string word;
    uint64_t start_ms = 0u;
    uint64_t end_ms = 0u;
};

struct AudioSegmentTimestamp {
    uint64_t start_ms = 0u;
    uint64_t end_ms = 0u;
    std::string text;
    std::vector<AudioWordTimestamp> words;
};

static std::string be_audio_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 0x20u) out.push_back((char)c);
    }
    return out;
}

static AudioSegmentTimestamp be_audio_build_segment_ts(const std::string& seg_text, uint64_t start_ms, uint64_t end_ms) {
    AudioSegmentTimestamp seg;
    seg.start_ms = start_ms;
    seg.end_ms = std::max(start_ms, end_ms);
    seg.text = seg_text;
    std::vector<std::string> words;
    size_t i = 0u;
    while (i < seg_text.size()) {
        while (i < seg_text.size() && (seg_text[i] == ' ' || seg_text[i] == '\t' || seg_text[i] == '\r' || seg_text[i] == '\n')) ++i;
        if (i >= seg_text.size()) break;
        size_t j = i;
        while (j < seg_text.size() && seg_text[j] != ' ' && seg_text[j] != '\t' && seg_text[j] != '\r' && seg_text[j] != '\n') ++j;
        words.push_back(seg_text.substr(i, j - i));
        i = j;
    }
    if (words.empty()) return seg;
    size_t tot_chars = 0u;
    for (const auto& w : words) tot_chars += std::max<size_t>(1u, w.size());
    uint64_t dur = seg.end_ms - seg.start_ms;
    size_t acc_c = 0u;
    for (size_t wi = 0u; wi < words.size(); ++wi) {
        size_t wc = std::max<size_t>(1u, words[wi].size());
        uint64_t ws = seg.start_ms + (dur * acc_c) / tot_chars;
        acc_c += wc;
        uint64_t we = (wi + 1u == words.size()) ? seg.end_ms : (seg.start_ms + (dur * acc_c) / tot_chars);
        if (we < ws) we = ws;
        seg.words.push_back({ words[wi], ws, we });
    }
    return seg;
}

static AudioSegmentTimestamp be_audio_build_tdt_segment_ts(
    const std::vector<std::string>& vocab,
    const std::vector<TdtTimedToken>& timed_toks,
    uint64_t win_start_ms,
    uint64_t win_end_ms)
{
    AudioSegmentTimestamp seg;
    seg.start_ms = win_start_ms;
    seg.end_ms = std::max(win_start_ms, win_end_ms);
    if (timed_toks.empty()) return seg;
    std::vector<uint32_t> ids;
    ids.reserve(timed_toks.size());
    for (const auto& tt : timed_toks) ids.push_back(tt.id);
    seg.text = be_parakeet_detokenize(vocab, ids);
    const std::string sp = "\xE2\x96\x81";
    std::string cur_w;
    uint64_t cur_s = win_start_ms, cur_e = win_start_ms;
    bool in_w = false;
    auto flush_w = [&]() {
        if (!in_w || cur_w.empty()) return;
        seg.words.push_back({ cur_w, cur_s, std::max(cur_s, cur_e) });
        cur_w.clear();
        in_w = false;
    };
    for (const auto& tt : timed_toks) {
        if (tt.id >= vocab.size()) continue;
        std::string piece = vocab[tt.id];
        if (piece.empty() || piece == "<blk>" || piece == "<unk>" || piece == "<pad>") continue;
        uint64_t ts = win_start_ms + (uint64_t)tt.frame * 80ULL;
        uint64_t te = std::min(seg.end_ms, win_start_ms + (uint64_t)(tt.frame + tt.dur) * 80ULL);
        bool starts_new = (piece.rfind(sp, 0) == 0 || piece[0] == ' ');
        if (piece.rfind(sp, 0) == 0) piece = piece.substr(sp.size());
        else if (!piece.empty() && piece[0] == ' ') piece = piece.substr(1);
        if (piece.empty()) continue;
        if (starts_new || !in_w) {
            flush_w();
            cur_w = piece; cur_s = ts; cur_e = te; in_w = true;
        } else {
            cur_w += piece; cur_e = std::max(cur_e, te);
        }
    }
    flush_w();
    if (!seg.words.empty()) {
        seg.start_ms = seg.words.front().start_ms;
        seg.end_ms   = std::max(seg.start_ms, seg.words.back().end_ms);
    }
    return seg;
}

static std::string be_audio_format_timestamps_json(const std::vector<AudioSegmentTimestamp>& segs) {
    std::ostringstream oss;
    oss << "{\"segments\":[";
    for (size_t i = 0u; i < segs.size(); ++i) {
        const auto& s = segs[i];
        if (i > 0u) oss << ",";
        oss << "{\"start_ms\":" << s.start_ms << ",\"end_ms\":" << s.end_ms
            << ",\"text\":\"" << be_audio_json_escape(s.text) << "\",\"words\":[";
        for (size_t j = 0u; j < s.words.size(); ++j) {
            if (j > 0u) oss << ",";
            oss << "{\"word\":\"" << be_audio_json_escape(s.words[j].word)
                << "\",\"start_ms\":" << s.words[j].start_ms
                << ",\"end_ms\":" << s.words[j].end_ms << "}";
        }
        oss << "]}";
    }
    oss << "]}";
    return oss.str();
}

static std::string be_audio_format_timestamps_tsv(const std::vector<AudioSegmentTimestamp>& segs) {
    std::ostringstream oss;
    oss << "type\tstart_ms\tend_ms\ttext\n";
    for (const auto& s : segs) {
        oss << "SEG\t" << s.start_ms << "\t" << s.end_ms << "\t" << s.text << "\n";
        for (const auto& w : s.words) {
            oss << "WORD\t" << w.start_ms << "\t" << w.end_ms << "\t" << w.word << "\n";
        }
    }
    return oss.str();
}

static void be_audio_emit_timestamps(const std::string& fmt, const std::vector<AudioSegmentTimestamp>& segs) {
    if (fmt.empty()) return;
    if (fmt == "tsv") {
        printf("TIMESTAMPS_TSV_BEGIN\n%sTIMESTAMPS_TSV_END\n", be_audio_format_timestamps_tsv(segs).c_str());
    } else {
        printf("TIMESTAMPS_JSON=%s\n", be_audio_format_timestamps_json(segs).c_str());
    }
}

static std::string normalize_overlap_word(const std::string& w) {
    std::string out;
    out.reserve(w.size());
    for (unsigned char c : w) {
        if (c >= 'A' && c <= 'Z') out.push_back((char)(c - 'A' + 'a'));
        else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0x80u) out.push_back((char)c);
    }
    return out;
}

static std::string dedup_overlap_words(const std::string& prev, const std::string& next, size_t max_overlap_words = 12u) {
    auto split_ws = [](const std::string& s) {
        std::vector<std::string> toks;
        size_t i = 0u;
        while (i < s.size()) {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
            if (i >= s.size()) break;
            size_t j = i;
            while (j < s.size() && s[j] != ' ' && s[j] != '\t' && s[j] != '\r' && s[j] != '\n') ++j;
            toks.push_back(s.substr(i, j - i));
            i = j;
        }
        return toks;
    };
    auto join_ws = [](const std::vector<std::string>& a, size_t a_end,
                      const std::vector<std::string>& b, size_t b_start) {
        std::string out;
        for (size_t i = 0u; i < a_end; ++i) {
            if (!out.empty()) out.push_back(' ');
            out += a[i];
        }
        for (size_t i = b_start; i < b.size(); ++i) {
            if (!out.empty()) out.push_back(' ');
            out += b[i];
        }
        return out;
    };

    auto pw = split_ws(prev);
    auto nw = split_ws(next);
    if (pw.empty()) return join_ws(nw, nw.size(), {}, 0u);
    if (nw.empty()) return join_ws(pw, pw.size(), {}, 0u);

    std::vector<std::string> pn(pw.size()), nn(nw.size());
    for (size_t i = 0u; i < pw.size(); ++i) pn[i] = normalize_overlap_word(pw[i]);
    for (size_t i = 0u; i < nw.size(); ++i) nn[i] = normalize_overlap_word(nw[i]);

    const size_t max_k = std::min({ pw.size(), nw.size(), max_overlap_words });
    /* Tier 1: Exact case/punctuation-insensitive suffix(prev) == prefix(next), longest first */
    for (size_t k = max_k; k >= 1u; --k) {
        bool match = true;
        for (size_t i = 0u; i < k; ++i) {
            const std::string& a = pn[pw.size() - k + i];
            const std::string& b = nn[i];
            if (a.empty() || a != b) { match = false; break; }
        }
        if (match) return join_ws(pw, pw.size(), nw, k);
    }
    /* Tier 2: Recover 1 truncated trailing word at end of prev (k >= 2 overlap immediately before it) */
    if (pw.size() >= 3u && nw.size() >= 2u) {
        const size_t max_k2 = std::min({ pw.size() - 1u, nw.size(), max_overlap_words });
        for (size_t k = max_k2; k >= 2u; --k) {
            bool match = true;
            for (size_t i = 0u; i < k; ++i) {
                const std::string& a = pn[pw.size() - 1u - k + i];
                const std::string& b = nn[i];
                if (a.empty() || a != b) { match = false; break; }
            }
            if (match) return join_ws(pw, pw.size() - 1u, nw, k);
        }
    }
    /* Tier 3: Recover 1 truncated leading word at start of next (k >= 2 overlap immediately after it) */
    if (pw.size() >= 2u && nw.size() >= 3u) {
        const size_t max_k3 = std::min({ pw.size(), nw.size() - 1u, max_overlap_words });
        for (size_t k = max_k3; k >= 2u; --k) {
            bool match = true;
            for (size_t i = 0u; i < k; ++i) {
                const std::string& a = pn[pw.size() - k + i];
                const std::string& b = nn[1u + i];
                if (a.empty() || a != b) { match = false; break; }
            }
            if (match) return join_ws(pw, pw.size(), nw, 1u + k);
        }
    }
    return join_ws(pw, pw.size(), nw, 0u);
}

static void append_dedup_tokens(std::vector<uint32_t>& dst, const std::vector<uint32_t>& src, size_t max_ov = 32u) {
    if (src.empty()) return;
    if (dst.empty()) { dst.insert(dst.end(), src.begin(), src.end()); return; }
    size_t max_k = std::min({ dst.size(), src.size(), max_ov });
    size_t skip = 0u;
    for (size_t k = max_k; k >= 1u; --k) {
        bool eq = true;
        for (size_t i = 0u; i < k; ++i) {
            if (dst[dst.size() - k + i] != src[i]) { eq = false; break; }
        }
        if (eq) { skip = k; break; }
    }
    dst.insert(dst.end(), src.begin() + (ptrdiff_t)skip, src.end());
}

static uint32_t be_moonshine_max_dec(double audio_sec) {
    double scaled = (audio_sec > 0.0) ? (audio_sec * 8.0) : 0.0;
    uint32_t est = (scaled >= 2048.0) ? 2048u : ((uint32_t)scaled + 32u);
    return std::max(192u, std::min(2048u, est));
}

struct BeAudioMultiSafetensors {
    std::vector<std::unique_ptr<BeAudioSafetensors>> shards;
    std::unordered_map<std::string, size_t> key_to_shard;

    bool add_file(const std::string& path, size_t& out_idx) {
        auto st = std::make_unique<BeAudioSafetensors>();
        if (!st->open(path)) return false;
        out_idx = shards.size();
        for (const auto& kv : st->map) key_to_shard[kv.first] = out_idx;
        shards.push_back(std::move(st));
        return true;
    }

    bool open_dir(const std::string& model_dir) {
        shards.clear();
        key_to_shard.clear();
        size_t idx = 0;
        if (add_file(model_dir + "/model.safetensors", idx)) return true;

        std::ifstream ifs(model_dir + "/model.safetensors.index.json");
        if (ifs) {
            std::stringstream ss; ss << ifs.rdbuf();
            std::string js = ss.str();
            size_t wm = js.find("\"weight_map\"");
            if (wm != std::string::npos) {
                size_t b0 = js.find('{', wm);
                if (b0 != std::string::npos) {
                    std::unordered_map<std::string, size_t> file_to_idx;
                    size_t p = b0 + 1u;
                    auto rd_q = [&](std::string& out) -> bool {
                        while (p < js.size() && js[p] != '"' && js[p] != '}') ++p;
                        if (p >= js.size() || js[p] == '}') return false;
                        ++p;
                        out.clear();
                        while (p < js.size() && js[p] != '"') {
                            if (js[p] == '\\' && p + 1u < js.size()) ++p;
                            out.push_back(js[p++]);
                        }
                        if (p < js.size() && js[p] == '"') ++p;
                        return true;
                    };
                    while (p < js.size()) {
                        std::string tname, sfile;
                        if (!rd_q(tname)) break;
                        size_t col = js.find(':', p);
                        if (col == std::string::npos) break;
                        p = col + 1u;
                        if (!rd_q(sfile)) break;
                        auto fit = file_to_idx.find(sfile);
                        size_t sidx = 0;
                        if (fit == file_to_idx.end()) {
                            auto st = std::make_unique<BeAudioSafetensors>();
                            if (!st->open(model_dir + "/" + sfile)) return false;
                            sidx = shards.size();
                            file_to_idx[sfile] = sidx;
                            shards.push_back(std::move(st));
                        } else {
                            sidx = fit->second;
                        }
                        key_to_shard[tname] = sidx;
                    }
                }
            }
            if (!key_to_shard.empty()) return true;
        }
        return add_file(model_dir, idx);
    }

    bool has(const std::string& name) const { return key_to_shard.count(name) != 0u; }

    bool read_f32(const std::string& name, std::vector<float>& out) const {
        auto it = key_to_shard.find(name);
        if (it == key_to_shard.end()) return false;
        return shards[it->second]->read_f32(name, out);
    }
};

static bool load_parakeet_tdt_multi(BeParakeetTdtDecoder& d, const BeAudioMultiSafetensors& st) {
    if (st.shards.size() == 1u) return d.load(*st.shards[0]);
    if (!st.read_f32("decoder.prediction.embed.weight", d.embed)) return false;
    if (!st.read_f32("joint.pred.weight", d.pred_w) || !st.read_f32("joint.pred.bias", d.pred_b)) return false;
    if (!st.read_f32("joint.joint_net.2.weight", d.jout_w) || !st.read_f32("joint.joint_net.2.bias", d.jout_b)) return false;
    d.joint_h = (uint32_t)d.pred_b.size();
    d.pred_h = (d.joint_h > 0u) ? (uint32_t)(d.pred_w.size() / d.joint_h) : 0u;
    d.vocab_size = (d.pred_h > 0u) ? (uint32_t)(d.embed.size() / d.pred_h) : 0u;
    d.joint_out = (uint32_t)d.jout_b.size();
    d.blank_id = (d.vocab_size > 0u) ? (d.vocab_size - 1u) : 0u;
    for (int l = 0; l < 2; ++l) {
        std::string p = "decoder.prediction.dec_rnn.lstm.";
        std::string sfx = std::to_string(l);
        std::vector<float> bi, bh;
        if (!st.read_f32(p + "weight_ih_l" + sfx, d.wx[l])) return false;
        if (!st.read_f32(p + "weight_hh_l" + sfx, d.wh[l])) return false;
        if (!st.read_f32(p + "bias_ih_l" + sfx, bi)) return false;
        if (!st.read_f32(p + "bias_hh_l" + sfx, bh)) return false;
        d.bias[l].resize(bi.size());
        for (size_t i = 0; i < bi.size(); ++i) d.bias[l][i] = bi[i] + bh[i];
    }
    return d.vocab_size > 0u && d.pred_h > 0u && d.joint_h > 0u && d.joint_out > d.vocab_size;
}

static int run_parakeet(MtlAudioCtx& ctx, const std::string& model_dir, const std::string& wav_path, const AudioRunOpts& opts) {
    auto t_ld0 = std::chrono::steady_clock::now();
    BeAudioMultiSafetensors st;
    if (!st.open_dir(model_dir)) { fprintf(stderr, "Cannot open model safetensors in %s\n", model_dir.c_str()); return 1; }
    uint64_t wt_bytes = 0;
    bool load_err = false;
    auto up_f32_opt = [&](const std::string& name) -> id<MTLBuffer> {
        std::vector<float> v;
        if (!st.read_f32(name, v)) return nil;
        wt_bytes += v.size() * 4;
        return [ctx.dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
    };
    auto up_f32 = [&](const std::string& name) -> id<MTLBuffer> {
        id<MTLBuffer> b = up_f32_opt(name);
        if (!b) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); load_err = true; }
        return b;
    };
    auto up_lin = [&](const std::string& wname, const std::string& bname, uint32_t N, uint32_t K) -> AudioLin {
        std::vector<float> w, b;
        if (!st.read_f32(wname, w)) { fprintf(stderr, "Missing tensor: %s\n", wname.c_str()); load_err = true; return AudioLin{}; }
        bool hb = !bname.empty() && st.read_f32(bname, b);
        return ctx.make_lin(w, hb ? &b : nullptr, N, K, wt_bytes);
    };

    const uint32_t L = 24, D = 1024, FF = 4096, H = 8, Hd = 128, K_conv = 9, JD = 640;
    id<MTLBuffer> c0_w = up_f32("encoder.pre_encode.conv.0.weight"), c0_b = up_f32_opt("encoder.pre_encode.conv.0.bias");
    id<MTLBuffer> c2_w = up_f32("encoder.pre_encode.conv.2.weight"), c2_b = up_f32_opt("encoder.pre_encode.conv.2.bias");
    id<MTLBuffer> c3_w = up_f32("encoder.pre_encode.conv.3.weight"), c3_b = up_f32_opt("encoder.pre_encode.conv.3.bias");
    id<MTLBuffer> c5_w = up_f32("encoder.pre_encode.conv.5.weight"), c5_b = up_f32_opt("encoder.pre_encode.conv.5.bias");
    id<MTLBuffer> c6_w = up_f32("encoder.pre_encode.conv.6.weight"), c6_b = up_f32_opt("encoder.pre_encode.conv.6.bias");
    if (!c0_b) c0_b = ctx.dummy;
    if (!c2_b) c2_b = ctx.dummy;
    if (!c3_b) c3_b = ctx.dummy;
    if (!c5_b) c5_b = ctx.dummy;
    if (!c6_b) c6_b = ctx.dummy;
    AudioLin sub_l  = up_lin("encoder.pre_encode.out.weight", "encoder.pre_encode.out.bias", D, 4096u);
    AudioLin jenc_l = up_lin("joint.enc.weight", "joint.enc.bias", JD, D);

    std::vector<MtlConfLayer> layers(L);
    for (uint32_t i = 0; i < L; ++i) {
        std::string lp = "encoder.layers." + std::to_string(i);
        auto& ly = layers[i];
        ly.nff1_w = up_f32(lp + ".norm_feed_forward1.weight"); ly.nff1_b = up_f32_opt(lp + ".norm_feed_forward1.bias");
        ly.ff1_w1 = up_lin(lp + ".feed_forward1.linear1.weight", lp + ".feed_forward1.linear1.bias", FF, D);
        ly.ff1_w2 = up_lin(lp + ".feed_forward1.linear2.weight", lp + ".feed_forward1.linear2.bias", D, FF);
        ly.natt_w = up_f32(lp + ".norm_self_att.weight"); ly.natt_b = up_f32_opt(lp + ".norm_self_att.bias");
        ly.q_w    = up_lin(lp + ".self_attn.linear_q.weight", lp + ".self_attn.linear_q.bias", D, D);
        ly.k_w    = up_lin(lp + ".self_attn.linear_k.weight", lp + ".self_attn.linear_k.bias", D, D);
        ly.v_w    = up_lin(lp + ".self_attn.linear_v.weight", lp + ".self_attn.linear_v.bias", D, D);
        ly.pos_w  = up_lin(lp + ".self_attn.linear_pos.weight", lp + ".self_attn.linear_pos.bias", D, D);
        ly.o_w    = up_lin(lp + ".self_attn.linear_out.weight", lp + ".self_attn.linear_out.bias", D, D);
        ly.bu     = up_f32(lp + ".self_attn.pos_bias_u"); ly.bv = up_f32(lp + ".self_attn.pos_bias_v");
        ly.nconv_w = up_f32(lp + ".norm_conv.weight"); ly.nconv_b = up_f32_opt(lp + ".norm_conv.bias");
        ly.pw1_w  = up_lin(lp + ".conv.pointwise_conv1.weight", lp + ".conv.pointwise_conv1.bias", 2u * D, D);
        ly.dw_w   = up_f32(lp + ".conv.depthwise_conv.weight");
        ly.pw2_w  = up_lin(lp + ".conv.pointwise_conv2.weight", lp + ".conv.pointwise_conv2.bias", D, D);
        std::vector<float> bnw(D, 1.0f), bnb(D, 0.0f), bnm(D, 0.0f), bnv(D, 1.0f), sc(D), sh(D);
        st.read_f32(lp + ".conv.batch_norm.weight", bnw); st.read_f32(lp + ".conv.batch_norm.bias", bnb);
        st.read_f32(lp + ".conv.batch_norm.running_mean", bnm); st.read_f32(lp + ".conv.batch_norm.running_var", bnv);
        if (bnw.size() < D || bnb.size() < D || bnm.size() < D || bnv.size() < D) {
            fprintf(stderr, "Missing batch_norm stats on %s\n", lp.c_str());
            load_err = true;
            break;
        }
        for (uint32_t d = 0; d < D; ++d) { float inv = 1.0f / sqrtf(bnv[d] + 1e-5f); sc[d] = bnw[d] * inv; sh[d] = bnb[d] - bnm[d] * sc[d]; }
        ly.bn_sc = [ctx.dev newBufferWithBytes:sc.data() length:D * 4 options:MTLResourceStorageModeShared];
        ly.bn_sh = [ctx.dev newBufferWithBytes:sh.data() length:D * 4 options:MTLResourceStorageModeShared];
        ly.nff2_w = up_f32(lp + ".norm_feed_forward2.weight"); ly.nff2_b = up_f32_opt(lp + ".norm_feed_forward2.bias");
        ly.ff2_w1 = up_lin(lp + ".feed_forward2.linear1.weight", lp + ".feed_forward2.linear1.bias", FF, D);
        ly.ff2_w2 = up_lin(lp + ".feed_forward2.linear2.weight", lp + ".feed_forward2.linear2.bias", D, FF);
        ly.nout_w = up_f32(lp + ".norm_out.weight"); ly.nout_b = up_f32_opt(lp + ".norm_out.bias");
    }
    if (load_err) return 1;
    BeParakeetTdtDecoder tdt;
    if (!load_parakeet_tdt_multi(tdt, st)) { fprintf(stderr, "Failed loading TDT decoder\n"); return 1; }
    auto vocab = be_parakeet_load_vocab(model_dir);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();

    BeWavAudio wav;
    if (!be_audio_load_wav_16k_multich(wav_path, wav)) { fprintf(stderr, "Failed loading WAV %s\n", wav_path.c_str()); return 1; }
    double audio_sec = (double)wav.pcm.size() / 16000.0;

    /* Chunk recordings > 60s (960,000 samples) into 30s windows (or VAD speech windows) and batch up to B_win<=4 in ONE GPU pass */
    uint64_t vad_skipped_ms = 0u;
    auto wins = opts.use_vad
        ? be_vad_plan_windows(wav.pcm, 480000u, 480000u, opts.vad_min_silence_ms, &vad_skipped_ms)
        : be_plan_audio_windows(wav.pcm.size(), 960000u, 480000u);
    const uint32_t max_bw = std::max(1u, std::min(4u, opts.batch_windows));
    double mel_ms = 0.0, gpu_enc_ms = 0.0, dec_ms = 0.0;
    std::vector<uint32_t> tok_ids;
    std::vector<AudioSegmentTimestamp> segments;

    size_t wi = 0u;
    while (wi < wins.size()) {
        @autoreleasepool {
            struct WinMel {
                size_t win_idx;
                uint32_t T_mel, T_valid, valid_sub;
                std::vector<float> mel;
            };
            std::vector<WinMel> batch;
            auto t_mel0 = std::chrono::steady_clock::now();
            while (wi < wins.size() && batch.size() < max_bw) {
                if (wins[wi].count == 0u) { ++wi; continue; }
                std::vector<float> sub_pcm;
                const std::vector<float>* pcm_ref = &wav.pcm;
                if (wins.size() > 1u || wins[wi].offset != 0u || wins[wi].count != wav.pcm.size()) {
                    sub_pcm.assign(wav.pcm.begin() + wins[wi].offset, wav.pcm.begin() + wins[wi].offset + wins[wi].count);
                    pcm_ref = &sub_pcm;
                }
                uint32_t tm = 0u, tv = 0u;
                std::vector<float> m;
                be_parakeet_slaney_mel128(*pcm_ref, tm, tv, m);
                uint32_t t1 = (tm + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = (t2 + 1u) / 2u;
                uint32_t vs = (tv > 0u) ? ((tv - 1u) / 8u + 1u) : t3;
                if (vs > t3) vs = t3;
                if (vs == 0u) { ++wi; continue; }
                if (!batch.empty() && (tm != batch[0].T_mel || vs != batch[0].valid_sub)) break;
                batch.push_back({ wi, tm, tv, vs, std::move(m) });
                ++wi;
            }
            mel_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mel0).count();
            if (batch.empty()) continue;

            const uint32_t bw = (uint32_t)batch.size();
            const uint32_t T_mel = batch[0].T_mel;
            const uint32_t valid_sub = batch[0].valid_sub;
            const uint32_t T1 = (T_mel + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
            const uint32_t T_rel = 2u * valid_sub - 1u;
            const uint32_t B_valid = bw * valid_sub;

            std::vector<float> mel_cat((size_t)bw * T_mel * 128u);
            for (uint32_t b = 0; b < bw; ++b) {
                memcpy(mel_cat.data() + (size_t)b * T_mel * 128u, batch[b].mel.data(), (size_t)T_mel * 128u * 4u);
            }
            std::vector<float> pos_emb((size_t)T_rel * D);
            for (uint32_t r = 0; r < T_rel; ++r) {
                float pos = (float)((int)valid_sub - 1 - (int)r);
                for (uint32_t p = 0; p < (D >> 1u); ++p) {
                    float inv_f = powf(10000.0f, -float(2u * p) / float(D));
                    pos_emb[(size_t)r * D + 2u * p]      = sinf(pos * inv_f);
                    pos_emb[(size_t)r * D + 2u * p + 1u] = cosf(pos * inv_f);
                }
            }

            id<MTLBuffer> b_mel  = [ctx.dev newBufferWithBytes:mel_cat.data() length:mel_cat.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pos  = [ctx.dev newBufferWithBytes:pos_emb.data() length:pos_emb.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_s1   = [ctx.dev newBufferWithLength:(size_t)bw * T1 * 64u * 256u * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_s2   = [ctx.dev newBufferWithLength:(size_t)bw * T1 * 64u * 256u * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_x    = [ctx.dev newBufferWithLength:(size_t)bw * T3 * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_norm = [ctx.dev newBufferWithLength:(size_t)bw * T3 * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ff   = [ctx.dev newBufferWithLength:(size_t)bw * T3 * FF * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q    = [ctx.dev newBufferWithLength:(size_t)bw * T3 * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_k    = [ctx.dev newBufferWithLength:(size_t)bw * T3 * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_v    = [ctx.dev newBufferWithLength:(size_t)bw * T3 * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r    = [ctx.dev newBufferWithLength:(size_t)T_rel * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_att  = [ctx.dev newBufferWithLength:(size_t)bw * T3 * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_jenc = [ctx.dev newBufferWithLength:(size_t)B_valid * JD * 4 options:MTLResourceStorageModeShared];

            auto run_gpu_enc = [&]() {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                auto enc_c2d = [&](id<MTLBuffer> inb, id<MTLBuffer> wb, id<MTLBuffer> bb, id<MTLBuffer> outb,
                                   uint32_t ti, uint32_t wi_d, uint32_t ci, uint32_t to, uint32_t wo, uint32_t co, uint32_t dw, uint32_t rl) {
                    if (bw == 1u) {
                        struct { uint32_t ti, wi, ci, to, wo, co, dw, rl; } cp = { ti, wi_d, ci, to, wo, co, dw, rl };
                        [enc setComputePipelineState:ctx.p_c2d];
                        [enc setBuffer:inb offset:0 atIndex:0]; [enc setBuffer:wb offset:0 atIndex:1];
                        [enc setBuffer:bb offset:0 atIndex:2];  [enc setBuffer:outb offset:0 atIndex:3];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(co, wo, to) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    } else {
                        struct { uint32_t B, ti, wi, ci, to, wo, co, dw, rl; } cp = { bw, ti, wi_d, ci, to, wo, co, dw, rl };
                        [enc setComputePipelineState:ctx.p_c2d_b];
                        [enc setBuffer:inb offset:0 atIndex:0]; [enc setBuffer:wb offset:0 atIndex:1];
                        [enc setBuffer:bb offset:0 atIndex:2];  [enc setBuffer:outb offset:0 atIndex:3];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(co, wo, bw * to) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                };
                auto enc_pw2 = [&](id<MTLBuffer> inb, id<MTLBuffer> wb, id<MTLBuffer> bb, id<MTLBuffer> outb, uint32_t T, uint32_t W, uint32_t tr) {
                    struct { uint32_t T, W, C, tr; } pp = { bw * T, W, 256u, tr };
                    [enc setComputePipelineState:ctx.p_pw2];
                    [enc setBuffer:inb offset:0 atIndex:0]; [enc setBuffer:wb offset:0 atIndex:1];
                    [enc setBuffer:bb offset:0 atIndex:2];  [enc setBuffer:outb offset:0 atIndex:3];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(256, W, bw * T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                };

                enc_c2d(b_mel, c0_w, c0_b, b_s1, T_mel, 128u, 1u, T1, 64u, 256u, 0u, 1u);
                enc_c2d(b_s1,  c2_w, c2_b, b_s2, T1, 64u, 256u, T2, 32u, 256u, 1u, 0u);
                enc_pw2(b_s2,  c3_w, c3_b, b_s1, T2, 32u, 0u);
                enc_c2d(b_s1,  c5_w, c5_b, b_s2, T2, 32u, 256u, T3, 16u, 256u, 1u, 0u);
                enc_pw2(b_s2,  c6_w, c6_b, b_s1, T3, 16u, 1u);
                if (bw == 1u || valid_sub == T3) {
                    ctx.enc_lin(enc, sub_l, b_s1, 0, b_x, 0, B_valid);
                } else {
                    for (uint32_t b = 0; b < bw; ++b) {
                        ctx.enc_lin(enc, sub_l, b_s1, (size_t)b * T3 * 4096u * 4u, b_x, (size_t)b * valid_sub * D * 4u, valid_sub);
                    }
                }

                id<MTLBuffer> cur_x = b_x, cur_n = b_norm;
                for (uint32_t li = 0; li < L; ++li) {
                    const auto& ly = layers[li];
                    ctx.enc_ln(enc, cur_x, ly.nff1_w, ly.nff1_b, cur_n, B_valid, D);
                    ctx.enc_lin(enc, ly.ff1_w1, cur_n, 0, b_ff, 0, B_valid, 1u, 0.0f);
                    ctx.enc_lin(enc, ly.ff1_w2, b_ff,  0, cur_x, 0, B_valid, 0u, 0.5f);

                    ctx.enc_ln(enc, cur_x, ly.natt_w, ly.natt_b, cur_n, B_valid, D);
                    ctx.enc_lin(enc, ly.q_w,   cur_n, 0, b_q, 0, B_valid);
                    ctx.enc_lin(enc, ly.k_w,   cur_n, 0, b_k, 0, B_valid);
                    ctx.enc_lin(enc, ly.v_w,   cur_n, 0, b_v, 0, B_valid);
                    ctx.enc_lin(enc, ly.pos_w, b_pos, 0, b_r, 0, T_rel);
                    if (bw == 1u) {
                        struct { uint32_t T, H, Hd; float sc; } ap = { valid_sub, H, Hd, 1.0f / sqrtf((float)Hd) };
                        [enc setComputePipelineState:ctx.p_relatt];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                        [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                        [enc setBuffer:ly.bu offset:0 atIndex:4]; [enc setBuffer:ly.bv offset:0 atIndex:5];
                        [enc setBuffer:b_att offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(H, valid_sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        struct { uint32_t B, T, H, Hd; float sc; } ap = { bw, valid_sub, H, Hd, 1.0f / sqrtf((float)Hd) };
                        [enc setComputePipelineState:ctx.p_relatt_b];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
                        [enc setBuffer:b_v offset:0 atIndex:2]; [enc setBuffer:b_r offset:0 atIndex:3];
                        [enc setBuffer:ly.bu offset:0 atIndex:4]; [enc setBuffer:ly.bv offset:0 atIndex:5];
                        [enc setBuffer:b_att offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(H, valid_sub, bw) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    ctx.enc_lin(enc, ly.o_w, b_att, 0, cur_x, 0, B_valid, 0u, 1.0f);

                    ctx.enc_ln(enc, cur_x, ly.nconv_w, ly.nconv_b, cur_n, B_valid, D);
                    ctx.enc_lin(enc, ly.pw1_w, cur_n, 0, b_ff, 0, B_valid);
                    struct { uint32_t T, D; } gp = { B_valid, D };
                    [enc setComputePipelineState:ctx.p_glu];
                    [enc setBuffer:b_ff offset:0 atIndex:0]; [enc setBuffer:b_q offset:0 atIndex:1]; [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(B_valid * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (bw == 1u) {
                        struct { uint32_t T, D, K; } dp = { valid_sub, D, K_conv };
                        [enc setComputePipelineState:ctx.p_dwbn];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.dw_w offset:0 atIndex:1];
                        [enc setBuffer:ly.bn_sc offset:0 atIndex:2]; [enc setBuffer:ly.bn_sh offset:0 atIndex:3];
                        [enc setBuffer:b_att offset:0 atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(D, valid_sub, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    } else {
                        struct { uint32_t B, T, D, K; } dp = { bw, valid_sub, D, K_conv };
                        [enc setComputePipelineState:ctx.p_dwbn_b];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:ly.dw_w offset:0 atIndex:1];
                        [enc setBuffer:ly.bn_sc offset:0 atIndex:2]; [enc setBuffer:ly.bn_sh offset:0 atIndex:3];
                        [enc setBuffer:b_att offset:0 atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(D, B_valid, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    }
                    ctx.enc_lin(enc, ly.pw2_w, b_att, 0, cur_x, 0, B_valid, 0u, 1.0f);

                    ctx.enc_ln(enc, cur_x, ly.nff2_w, ly.nff2_b, cur_n, B_valid, D);
                    ctx.enc_lin(enc, ly.ff2_w1, cur_n, 0, b_ff, 0, B_valid, 1u, 0.0f);
                    ctx.enc_lin(enc, ly.ff2_w2, b_ff,  0, cur_x, 0, B_valid, 0u, 0.5f);
                    ctx.enc_ln(enc, cur_x, ly.nout_w, ly.nout_b, cur_n, B_valid, D);
                    std::swap(cur_x, cur_n);
                }
                ctx.enc_lin(enc, jenc_l, cur_x, 0, b_jenc, 0, B_valid);
                [enc endEncoding]; [cb commit];
                return be_audio_wait_cb(cb, "parakeet_enc");
            };

            if (opts.profile_ms && batch[0].win_idx == 0u && !run_gpu_enc()) return 1; /* warm up GPU clocks & caches */
            auto t_enc0 = std::chrono::steady_clock::now();
            if (!run_gpu_enc()) return 1;
            gpu_enc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

            auto t_dec0 = std::chrono::steady_clock::now();
            const float* jenc_all = (const float*)[b_jenc contents];
            for (uint32_t b = 0; b < bw; ++b) {
                auto timed = fast_tdt_decode_blas_timed(tdt, jenc_all + (size_t)b * valid_sub * JD, valid_sub);
                for (const auto& tt : timed) tok_ids.push_back(tt.id);
                if (!opts.timestamps_fmt.empty() && !timed.empty()) {
                    const auto& ws = wins[batch[b].win_idx];
                    segments.push_back(be_audio_build_tdt_segment_ts(vocab, timed, ws.t_start_ms, ws.t_end_ms));
                }
            }
            dec_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        }
    }
    double tot_ms = mel_ms + gpu_enc_ms + dec_ms;
    std::string text = be_parakeet_detokenize(vocab, tok_ids);

    printf("METAL_PARAKEET_TDT device=%s nax=%d q=%s bwin=%u vad=%d vad_skip_ms=%llu wt=%.2fGB load=%.1fms audio=%.2fs mel=%.2fms enc=%.2fms tdt=%.2fms total=%.2fms rtfx=%.1fx toks=%zu\n",
           [[ctx.dev name] UTF8String], ctx.has_nax ? 1 : 0, audio_quant_name(ctx.qmode), max_bw,
           opts.use_vad ? 1 : 0, (unsigned long long)vad_skipped_ms,
           (double)wt_bytes / (1024.0 * 1024.0 * 1024.0), load_ms, audio_sec,
           mel_ms, gpu_enc_ms, dec_ms, tot_ms, (tot_ms > 0.0 ? (audio_sec * 1000.0 / tot_ms) : 0.0), tok_ids.size());
    printf("AUDIO_TOKENS=");
    for (size_t i = 0; i < tok_ids.size(); ++i) printf("%s%u", i ? "," : "", tok_ids[i]);
    printf("\nTRANSCRIPT=%s\n", text.c_str());
    be_audio_emit_timestamps(opts.timestamps_fmt, segments);
    return 0;
}

/* ============================================================================
 * 6. Architecture 2: Native Metal OpenAI Whisper (tiny..large-v3-turbo)
 * ============================================================================ */
struct WhisperEncL { id<MTLBuffer> ln1w, ln1b, ln2w, ln2b; AudioLin q, k, v, o, fc1, fc2; };
struct WhisperDecL {
    id<MTLBuffer> ln1w, ln1b, ln2w, ln2b, ln3w, ln3b;
    AudioLin sq, sk, sv, so, cq, ck, cv, co, fc1, fc2;
};

static int run_whisper(MtlAudioCtx& ctx, const std::string& model_dir, const std::string& wav_path, const AudioRunOpts& opts) {
    auto t_ld0 = std::chrono::steady_clock::now();
    std::string cfg = read_file_str(model_dir + "/config.json");
    uint32_t D       = (uint32_t)json_int(cfg, "d_model", 384);
    uint32_t n_mels  = (uint32_t)json_int(cfg, "num_mel_bins", 80);
    uint32_t L_enc   = (uint32_t)json_int(cfg, "encoder_layers", 4);
    uint32_t L_dec   = (uint32_t)json_int(cfg, "decoder_layers", 4);
    uint32_t H_enc   = (uint32_t)json_int(cfg, "encoder_attention_heads", 6);
    uint32_t H_dec   = (uint32_t)json_int(cfg, "decoder_attention_heads", 6);
    uint32_t FF_enc  = (uint32_t)json_int(cfg, "encoder_ffn_dim", D * 4u);
    uint32_t FF_dec  = (uint32_t)json_int(cfg, "decoder_ffn_dim", D * 4u);
    uint32_t V       = (uint32_t)json_int(cfg, "vocab_size", 51865);
    uint32_t S_enc   = (uint32_t)json_int(cfg, "max_source_positions", 1500);
    uint32_t S_dec   = (uint32_t)json_int(cfg, "max_target_positions", 448);
    uint32_t Hd      = D / H_enc;

    BeAudioMultiSafetensors st;
    if (!st.open_dir(model_dir)) { fprintf(stderr, "Whisper: cannot open model safetensors in %s\n", model_dir.c_str()); return 1; }
    std::string pfx = (st.has("model.encoder.conv1.weight") ? "model." : "");
    uint64_t wt_bytes = 0;
    bool load_err = false;

    auto up_f32_opt = [&](const std::string& n) -> id<MTLBuffer> {
        std::vector<float> v;
        if (!st.read_f32(n, v)) return nil;
        wt_bytes += v.size() * 4;
        return [ctx.dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
    };
    auto up_f32 = [&](const std::string& n) -> id<MTLBuffer> {
        id<MTLBuffer> b = up_f32_opt(n);
        if (!b) { fprintf(stderr, "Whisper missing: %s\n", n.c_str()); load_err = true; }
        return b;
    };
    auto up_lin = [&](const std::string& pre, uint32_t N, uint32_t K, bool keep_f16 = false) -> AudioLin {
        std::vector<float> w, b;
        if (!st.read_f32(pre + ".weight", w)) { fprintf(stderr, "Whisper missing: %s.weight\n", pre.c_str()); load_err = true; return AudioLin{}; }
        bool hb = st.read_f32(pre + ".bias", b);
        return ctx.make_lin(w, hb ? &b : nullptr, N, K, wt_bytes, keep_f16);
    };

    AudioLin conv1 = up_lin(pfx + "encoder.conv1", D, n_mels * 3u);
    AudioLin conv2 = up_lin(pfx + "encoder.conv2", D, D * 3u);
    id<MTLBuffer> enc_pos = up_f32(pfx + "encoder.embed_positions.weight");
    id<MTLBuffer> enc_lnw = up_f32(pfx + "encoder.layer_norm.weight");
    id<MTLBuffer> enc_lnb = up_f32_opt(pfx + "encoder.layer_norm.bias");

    std::vector<WhisperEncL> el(L_enc);
    for (uint32_t i = 0; i < L_enc; ++i) {
        std::string lp = pfx + "encoder.layers." + std::to_string(i);
        el[i].ln1w = up_f32(lp + ".self_attn_layer_norm.weight"); el[i].ln1b = up_f32_opt(lp + ".self_attn_layer_norm.bias");
        el[i].q    = up_lin(lp + ".self_attn.q_proj", D, D);      el[i].k = up_lin(lp + ".self_attn.k_proj", D, D);
        el[i].v    = up_lin(lp + ".self_attn.v_proj", D, D);      el[i].o = up_lin(lp + ".self_attn.out_proj", D, D);
        el[i].ln2w = up_f32(lp + ".final_layer_norm.weight");     el[i].ln2b = up_f32_opt(lp + ".final_layer_norm.bias");
        el[i].fc1  = up_lin(lp + ".fc1", FF_enc, D);              el[i].fc2  = up_lin(lp + ".fc2", D, FF_enc);
    }

    AudioLin emb_l = st.has(pfx + "decoder.embed_tokens.weight") ? up_lin(pfx + "decoder.embed_tokens", V, D, true)
                                                                 : up_lin("proj_out", V, D, true);
    AudioLin out_l = st.has("proj_out.weight") ? up_lin("proj_out", V, D, true)
                   : (st.has(pfx + "proj_out.weight") ? up_lin(pfx + "proj_out", V, D, true) : emb_l);
    id<MTLBuffer> dec_pos = up_f32(pfx + "decoder.embed_positions.weight");
    id<MTLBuffer> dec_lnw = up_f32(pfx + "decoder.layer_norm.weight");
    id<MTLBuffer> dec_lnb = up_f32_opt(pfx + "decoder.layer_norm.bias");

    std::vector<WhisperDecL> dl(L_dec);
    for (uint32_t i = 0; i < L_dec; ++i) {
        std::string lp = pfx + "decoder.layers." + std::to_string(i);
        dl[i].ln1w = up_f32(lp + ".self_attn_layer_norm.weight");    dl[i].ln1b = up_f32_opt(lp + ".self_attn_layer_norm.bias");
        dl[i].sq   = up_lin(lp + ".self_attn.q_proj", D, D);         dl[i].sk   = up_lin(lp + ".self_attn.k_proj", D, D);
        dl[i].sv   = up_lin(lp + ".self_attn.v_proj", D, D);         dl[i].so   = up_lin(lp + ".self_attn.out_proj", D, D);
        dl[i].ln2w = up_f32(lp + ".encoder_attn_layer_norm.weight"); dl[i].ln2b = up_f32_opt(lp + ".encoder_attn_layer_norm.bias");
        dl[i].cq   = up_lin(lp + ".encoder_attn.q_proj", D, D);      dl[i].ck   = up_lin(lp + ".encoder_attn.k_proj", D, D);
        dl[i].cv   = up_lin(lp + ".encoder_attn.v_proj", D, D);      dl[i].co   = up_lin(lp + ".encoder_attn.out_proj", D, D);
        dl[i].ln3w = up_f32(lp + ".final_layer_norm.weight");        dl[i].ln3b = up_f32_opt(lp + ".final_layer_norm.bias");
        dl[i].fc1  = up_lin(lp + ".fc1", FF_dec, D);                 dl[i].fc2  = up_lin(lp + ".fc2", D, FF_dec);
    }
    if (load_err) return 1;
    auto id2tok = load_json_vocab(model_dir);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();

    BeWavAudio wav;
    if (!be_audio_load_wav_16k_multich(wav_path, wav)) { fprintf(stderr, "Whisper: failed loading WAV\n"); return 1; }
    double audio_sec = (double)wav.pcm.size() / 16000.0;

    /* Overlapped 30.0s window / 28.0s stride (2.0s overlap) for audio > 30s (or NEON VAD windows skipping >2.0s silence!) */
    uint64_t vad_skipped_ms = 0u;
    auto wins = opts.use_vad
        ? be_vad_plan_windows(wav.pcm, 480000u, 448000u, opts.vad_min_silence_ms, &vad_skipped_ms)
        : be_plan_audio_windows(wav.pcm.size(), 480000u, 480000u, 448000u);
    const uint32_t max_bw = std::max(1u, std::min<uint32_t>(4u, std::min<uint32_t>(opts.batch_windows, std::max<uint32_t>(1u, (uint32_t)wins.size()))));

    /* Allocate Batched Multi-Window Encoder + Cross-KV + Self-KV + Decoder scratch once across all windows */
    id<MTLBuffer> b_mel  = [ctx.dev newBufferWithLength:(size_t)max_bw * n_mels * 3000u * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_col  = [ctx.dev newBufferWithLength:(size_t)max_bw * 3000u * std::max(n_mels, D) * 3u * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_c1   = [ctx.dev newBufferWithLength:(size_t)max_bw * 3000u * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_enc  = [ctx.dev newBufferWithLength:(size_t)max_bw * S_enc * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_en   = [ctx.dev newBufferWithLength:(size_t)max_bw * S_enc * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_eq   = [ctx.dev newBufferWithLength:(size_t)max_bw * S_enc * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ek   = [ctx.dev newBufferWithLength:(size_t)max_bw * S_enc * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ev   = [ctx.dev newBufferWithLength:(size_t)max_bw * S_enc * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_eatt = [ctx.dev newBufferWithLength:(size_t)max_bw * S_enc * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_eff  = [ctx.dev newBufferWithLength:(size_t)max_bw * S_enc * FF_enc * 4 options:MTLResourceStorageModeShared];

    std::vector<id<MTLBuffer>> cross_k(L_dec), cross_v(L_dec), self_k(L_dec), self_v(L_dec);
    for (uint32_t i = 0; i < L_dec; ++i) {
        cross_k[i] = [ctx.dev newBufferWithLength:(size_t)max_bw * S_enc * D * 4 options:MTLResourceStorageModeShared];
        cross_v[i] = [ctx.dev newBufferWithLength:(size_t)max_bw * S_enc * D * 4 options:MTLResourceStorageModeShared];
        self_k[i]  = [ctx.dev newBufferWithLength:(size_t)S_dec * D * 4 options:MTLResourceStorageModeShared];
        self_v[i]  = [ctx.dev newBufferWithLength:(size_t)S_dec * D * 4 options:MTLResourceStorageModeShared];
    }

    auto run_enc_batch = [&](uint32_t bw) {
        const uint32_t M_c1 = bw * 3000u;
        const uint32_t M_enc = bw * S_enc;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        /* conv1(n_mels->D, k=3, s=1, p=1) + GELU across bw windows in parallel */
        struct { uint32_t B, ti, ci, to, K, s, pad; } c1p = { bw, 3000u, n_mels, 3000u, 3u, 1u, 1u };
        [enc setComputePipelineState:ctx.p_im2c1d_b];
        [enc setBuffer:b_mel offset:0 atIndex:0]; [enc setBuffer:b_col offset:0 atIndex:1]; [enc setBytes:&c1p length:sizeof(c1p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((size_t)bw * 3000u * n_mels * 3u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ctx.enc_lin(enc, conv1, b_col, 0, b_c1, 0, M_c1, 2u, 0.0f);
        /* conv2(D->D, k=3, s=2, p=1) + GELU across bw windows in parallel */
        struct { uint32_t B, ti, ci, to, K, s, pad; } c2p = { bw, 3000u, D, S_enc, 3u, 2u, 1u };
        [enc setComputePipelineState:ctx.p_im2c1d_b];
        [enc setBuffer:b_c1 offset:0 atIndex:0]; [enc setBuffer:b_col offset:0 atIndex:1]; [enc setBytes:&c2p length:sizeof(c2p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((size_t)bw * S_enc * D * 3u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ctx.enc_lin(enc, conv2, b_col, 0, b_enc, 0, M_enc, 2u, 0.0f);
        /* + enc_pos broadcast across all bw windows */
        struct { uint32_t B, S, D; } app = { bw, S_enc, D };
        [enc setComputePipelineState:ctx.p_add_pos_b];
        [enc setBuffer:b_enc offset:0 atIndex:0]; [enc setBuffer:enc_pos offset:0 atIndex:1]; [enc setBytes:&app length:sizeof(app) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((size_t)M_enc * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (uint32_t i = 0; i < L_enc; ++i) {
            ctx.enc_ln(enc, b_enc, el[i].ln1w, el[i].ln1b, b_en, M_enc, D);
            ctx.enc_lin(enc, el[i].q, b_en, 0, b_eq, 0, M_enc);
            ctx.enc_lin(enc, el[i].k, b_en, 0, b_ek, 0, M_enc);
            ctx.enc_lin(enc, el[i].v, b_en, 0, b_ev, 0, M_enc);
            struct { uint32_t B, Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp = {
                bw, S_enc, S_enc, H_enc, H_enc, Hd, 1.0f / sqrtf((float)Hd), 0u, 0u
            };
            if (Hd <= 64u && S_enc >= 32u && ctx.p_flash64_b) {
                [enc setComputePipelineState:ctx.p_flash64_b];
                [enc setBuffer:b_eq offset:0 atIndex:0]; [enc setBuffer:b_ek offset:0 atIndex:1];
                [enc setBuffer:b_ev offset:0 atIndex:2]; [enc setBuffer:b_eatt offset:0 atIndex:3]; [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H_enc, (S_enc + 15u) / 16u, bw) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:ctx.p_sdpa_b];
                [enc setBuffer:b_eq offset:0 atIndex:0]; [enc setBuffer:b_ek offset:0 atIndex:1];
                [enc setBuffer:b_ev offset:0 atIndex:2]; [enc setBuffer:b_eatt offset:0 atIndex:3]; [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H_enc, S_enc, bw) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            ctx.enc_lin(enc, el[i].o, b_eatt, 0, b_enc, 0, M_enc, 0u, 1.0f);

            ctx.enc_ln(enc, b_enc, el[i].ln2w, el[i].ln2b, b_en, M_enc, D);
            ctx.enc_lin(enc, el[i].fc1, b_en,  0, b_eff, 0, M_enc, 2u, 0.0f);
            ctx.enc_lin(enc, el[i].fc2, b_eff, 0, b_enc, 0, M_enc, 0u, 1.0f);
        }
        ctx.enc_ln(enc, b_enc, enc_lnw, enc_lnb, b_en, M_enc, D);
        /* Precompute ALL decoder cross-attention K/V for ALL bw windows in ONE CB! */
        for (uint32_t i = 0; i < L_dec; ++i) {
            ctx.enc_lin(enc, dl[i].ck, b_en, 0, cross_k[i], 0, M_enc);
            ctx.enc_lin(enc, dl[i].cv, b_en, 0, cross_v[i], 0, M_enc);
        }
        [enc endEncoding]; [cb commit];
        return be_audio_wait_cb(cb, "whisper_enc");
    };

    bool multi = (V >= 51865u);
    uint32_t eot = multi ? 50257u : 50256u;
    uint32_t sot = multi ? 50258u : 50257u;
    std::vector<uint32_t> prompt_toks;
    if (multi) {
        uint32_t num_langs = (V > 51766u) ? std::min<uint32_t>(V - 51766u, 100u) : 99u;
        prompt_toks = { sot, sot + 1u /* <|en|> */, sot + 2u + num_langs /* <|transcribe|> */, sot + 6u + num_langs /* <|notimestamps|> */ };
    } else {
        prompt_toks = { sot, 50362u /* <|notimestamps|> */ };
    }

    id<MTLBuffer> b_dx  = [ctx.dev newBufferWithLength:D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dn  = [ctx.dev newBufferWithLength:D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dq  = [ctx.dev newBufferWithLength:D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_da  = [ctx.dev newBufferWithLength:D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dff = [ctx.dev newBufferWithLength:FF_dec * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_log = [ctx.dev newBufferWithLength:V * 4 options:MTLResourceStorageModeShared];

    if (!b_dx || !b_dn || !b_dq || !b_da || !b_dff || !b_log) {
        fprintf(stderr, "[AUDIO-METAL] failed to allocate Whisper decoder buffers\n");
        return 1;
    }

    double mel_ms = 0.0, enc_ms = 0.0, dec_ms = 0.0;
    std::vector<uint32_t> gen_toks;
    std::string text;
    std::vector<AudioSegmentTimestamp> segments;
    std::vector<float> mel;

    for (size_t wi0 = 0u; wi0 < wins.size(); wi0 += max_bw) {
        @autoreleasepool {
            const uint32_t bw = (uint32_t)std::min<size_t>(max_bw, wins.size() - wi0);
            float* mel_dst = (float*)[b_mel contents];
            const size_t mel_per_win = (size_t)3000u * n_mels;
            auto t_mel0 = std::chrono::steady_clock::now();
            for (uint32_t b = 0; b < bw; ++b) {
                const auto& ws = wins[wi0 + b];
                std::vector<float> sub_pcm;
                const std::vector<float>* pcm_ref = &wav.pcm;
                if (wins.size() > 1u || ws.offset != 0u || ws.count != wav.pcm.size()) {
                    sub_pcm.assign(wav.pcm.begin() + ws.offset, wav.pcm.begin() + ws.offset + ws.count);
                    pcm_ref = &sub_pcm;
                }
                be_whisper_mel(*pcm_ref, n_mels, mel);
                memcpy(mel_dst + (size_t)b * mel_per_win, mel.data(), mel_per_win * 4u);
            }
            mel_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mel0).count();

            if (opts.profile_ms && wi0 == 0u && !run_enc_batch(bw)) return 1;
            auto t_enc0 = std::chrono::steady_clock::now();
            if (!run_enc_batch(bw)) return 1;
            enc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

            /* Autoregressive Decoder per window using its batched cross-KV slice, preserving exact seam deduplication */
            for (uint32_t b = 0; b < bw; ++b) {
                const size_t xkv_byte_off = (size_t)b * S_enc * D * 4u;
                auto t_dec0 = std::chrono::steady_clock::now();
                std::vector<uint32_t> win_toks;
                uint32_t pos = 0;
                uint32_t max_steps = S_dec;
                for (uint32_t step = 0; step < max_steps; ++step) {
                    uint32_t tok = (step < prompt_toks.size()) ? prompt_toks[step] : win_toks.back();
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    struct { uint32_t tok, pos, D, hp; float sc; } ep = { tok, pos, D, 1u, 1.0f };
                    [enc setComputePipelineState:ctx.p_embp];
                    [enc setBuffer:emb_l.w_f16 offset:0 atIndex:0]; [enc setBuffer:dec_pos offset:0 atIndex:1];
                    [enc setBuffer:b_dx offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    size_t kv_off = (size_t)pos * D * 4;
                    for (uint32_t i = 0; i < L_dec; ++i) {
                        ctx.enc_ln(enc, b_dx, dl[i].ln1w, dl[i].ln1b, b_dn, 1u, D);
                        ctx.enc_lin(enc, dl[i].sq, b_dn, 0, b_dq, 0, 1u);
                        ctx.enc_lin(enc, dl[i].sk, b_dn, 0, self_k[i], kv_off, 1u);
                        ctx.enc_lin(enc, dl[i].sv, b_dn, 0, self_v[i], kv_off, 1u);
                        struct { uint32_t Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp1 = { 1u, pos + 1u, H_dec, H_dec, Hd, 1.0f / sqrtf((float)Hd), 0u, 0u };
                        [enc setComputePipelineState:ctx.p_sdpa];
                        [enc setBuffer:b_dq offset:0 atIndex:0]; [enc setBuffer:self_k[i] offset:0 atIndex:1];
                        [enc setBuffer:self_v[i] offset:0 atIndex:2]; [enc setBuffer:b_da offset:0 atIndex:3]; [enc setBytes:&sp1 length:sizeof(sp1) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(H_dec, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        ctx.enc_lin(enc, dl[i].so, b_da, 0, b_dx, 0, 1u, 0u, 1.0f);

                        ctx.enc_ln(enc, b_dx, dl[i].ln2w, dl[i].ln2b, b_dn, 1u, D);
                        ctx.enc_lin(enc, dl[i].cq, b_dn, 0, b_dq, 0, 1u);
                        struct { uint32_t Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp2 = { 1u, S_enc, H_dec, H_dec, Hd, 1.0f / sqrtf((float)Hd), 0u, 0u };
                        [enc setComputePipelineState:(ctx.p_sdpa_dec ? ctx.p_sdpa_dec : ctx.p_sdpa)];
                        [enc setBuffer:b_dq offset:0 atIndex:0]; [enc setBuffer:cross_k[i] offset:xkv_byte_off atIndex:1];
                        [enc setBuffer:cross_v[i] offset:xkv_byte_off atIndex:2]; [enc setBuffer:b_da offset:0 atIndex:3]; [enc setBytes:&sp2 length:sizeof(sp2) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(H_dec, 1, 1) threadsPerThreadgroup:MTLSizeMake(ctx.p_sdpa_dec ? 256 : 32, 1, 1)];
                        ctx.enc_lin(enc, dl[i].co, b_da, 0, b_dx, 0, 1u, 0u, 1.0f);

                        ctx.enc_ln(enc, b_dx, dl[i].ln3w, dl[i].ln3b, b_dn, 1u, D);
                        ctx.enc_lin(enc, dl[i].fc1, b_dn,  0, b_dff, 0, 1u, 2u, 0.0f);
                        ctx.enc_lin(enc, dl[i].fc2, b_dff, 0, b_dx,  0, 1u, 0u, 1.0f);
                    }
                    bool need_logit = (step + 1u >= prompt_toks.size());
                    if (need_logit) {
                        ctx.enc_ln(enc, b_dx, dec_lnw, dec_lnb, b_dn, 1u, D);
                        ctx.enc_lin(enc, out_l, b_dn, 0, b_log, 0, 1u);
                    }
                    [enc endEncoding]; [cb commit];
                    if (!be_audio_wait_cb(cb, "whisper_dec")) return 1;
                    ++pos;
                    if (need_logit) {
                        const float* lg = (const float*)[b_log contents];
                        uint32_t best = 0; float bv = -1e30f;
                        for (uint32_t v = 0; v < V; ++v) {
                            if (v > eot && v >= sot) continue; /* suppress special/timestamp tokens after prompt */
                            if (lg[v] > bv) { bv = lg[v]; best = v; }
                        }
                        if (best == eot) break;
                        win_toks.push_back(best);
                    }
                }
                dec_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
                std::string win_text = gpt2_bpe_decode(id2tok, win_toks);
                if (wins.size() == 1u) {
                    gen_toks = std::move(win_toks);
                    text = win_text;
                } else {
                    append_dedup_tokens(gen_toks, win_toks);
                    text = dedup_overlap_words(text, win_text, 12u);
                }
                if (!opts.timestamps_fmt.empty() && !win_text.empty()) {
                    const auto& ws = wins[wi0 + b];
                    segments.push_back(be_audio_build_segment_ts(win_text, ws.t_start_ms, ws.t_end_ms));
                }
            }
        }
    }
    double tot_ms = mel_ms + enc_ms + dec_ms;

    printf("METAL_WHISPER device=%s nax=%d q=%s bwin=%u vad=%d vad_skip_ms=%llu d=%u mels=%u L=%u+%u wt=%.2fGB load=%.1fms audio=%.2fs mel=%.2fms enc=%.2fms dec=%.2fms total=%.2fms rtfx=%.1fx toks=%zu\n",
           [[ctx.dev name] UTF8String], ctx.has_nax ? 1 : 0, audio_quant_name(ctx.qmode), max_bw,
           opts.use_vad ? 1 : 0, (unsigned long long)vad_skipped_ms, D, n_mels, L_enc, L_dec,
           (double)wt_bytes / (1024.0 * 1024.0 * 1024.0), load_ms, audio_sec,
           mel_ms, enc_ms, dec_ms, tot_ms, (tot_ms > 0.0 ? (audio_sec * 1000.0 / tot_ms) : 0.0), gen_toks.size());
    printf("AUDIO_TOKENS=");
    for (size_t i = 0; i < gen_toks.size(); ++i) printf("%s%u", i ? "," : "", gen_toks[i]);
    printf("\nTRANSCRIPT=%s\n", text.c_str());
    be_audio_emit_timestamps(opts.timestamps_fmt, segments);
    return 0;
}

/* ============================================================================
 * 7. Architecture 3: Native Metal Moonshine Variable-Length Raw-PCM STT
 * ============================================================================ */
struct MoonEncL { id<MTLBuffer> ln1w, ln1b, ln2w, ln2b; AudioLin q, k, v, o, fc1, fc2; };
struct MoonDecL {
    id<MTLBuffer> ln1w, ln1b, ln2w, ln2b, ln3w, ln3b;
    AudioLin sq, sk, sv, so, cq, ck, cv, co, fc1, fc2;
};

static int run_moonshine(MtlAudioCtx& ctx, const std::string& model_dir, const std::string& wav_path, const AudioRunOpts& opts) {
    auto t_ld0 = std::chrono::steady_clock::now();
    std::string cfg = read_file_str(model_dir + "/config.json");
    uint32_t D      = (uint32_t)json_int(cfg, "hidden_size", 288);
    uint32_t FF     = (uint32_t)json_int(cfg, "intermediate_size", D * 4u);
    uint32_t L_enc  = (uint32_t)json_int(cfg, "encoder_num_hidden_layers", 6);
    uint32_t L_dec  = (uint32_t)json_int(cfg, "decoder_num_hidden_layers", 6);
    uint32_t H      = (uint32_t)json_int(cfg, "encoder_num_attention_heads", 8);
    uint32_t V      = (uint32_t)json_int(cfg, "vocab_size", 32768);
    uint32_t bos    = (uint32_t)json_int(cfg, "decoder_start_token_id", json_int(cfg, "bos_token_id", 1));
    uint32_t eos    = (uint32_t)json_int(cfg, "eos_token_id", 2);
    float prf       = (float)json_float(cfg, "partial_rotary_factor", 0.9);
    float theta     = (float)json_float(cfg, "rope_theta", 10000.0);
    uint32_t Hd     = D / H;
    uint32_t rot_d  = (uint32_t)floorf((float)Hd * prf) & ~1u;
    if (rot_d > Hd) rot_d = Hd & ~1u;

    BeAudioMultiSafetensors st;
    if (!st.open_dir(model_dir)) { fprintf(stderr, "Moonshine: cannot open model safetensors in %s\n", model_dir.c_str()); return 1; }
    std::string pfx = (st.has("model.encoder.conv1.weight") ? "model." : "");
    uint64_t wt_bytes = 0;
    bool load_err = false;

    auto up_f32_opt = [&](const std::string& n) -> id<MTLBuffer> {
        std::vector<float> v;
        if (!st.read_f32(n, v)) return nil;
        wt_bytes += v.size() * 4;
        return [ctx.dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
    };
    auto up_f32 = [&](const std::string& n) -> id<MTLBuffer> {
        id<MTLBuffer> b = up_f32_opt(n);
        if (!b) { fprintf(stderr, "Moonshine missing: %s\n", n.c_str()); load_err = true; }
        return b;
    };
    auto up_lin = [&](const std::string& pre, uint32_t N, uint32_t K, bool keep_f16 = false) -> AudioLin {
        std::vector<float> w, b;
        if (!st.read_f32(pre + ".weight", w)) { fprintf(stderr, "Moonshine missing: %s.weight\n", pre.c_str()); load_err = true; return AudioLin{}; }
        bool hb = st.read_f32(pre + ".bias", b);
        return ctx.make_lin(w, hb ? &b : nullptr, N, K, wt_bytes, keep_f16);
    };

    AudioLin conv1 = up_lin(pfx + "encoder.conv1", D, 127u);
    id<MTLBuffer> gnw = up_f32(pfx + "encoder.groupnorm.weight");
    id<MTLBuffer> gnb = up_f32_opt(pfx + "encoder.groupnorm.bias");
    if (!gnb) { std::vector<float> z(D, 0.0f); gnb = [ctx.dev newBufferWithBytes:z.data() length:D * 4 options:MTLResourceStorageModeShared]; }
    AudioLin conv2 = up_lin(pfx + "encoder.conv2", 2u * D, D * 7u);
    AudioLin conv3 = up_lin(pfx + "encoder.conv3", D, 2u * D * 3u);
    id<MTLBuffer> enc_lnw = up_f32(pfx + "encoder.layer_norm.weight"), enc_lnb = up_f32_opt(pfx + "encoder.layer_norm.bias");

    std::vector<MoonEncL> el(L_enc);
    for (uint32_t i = 0; i < L_enc; ++i) {
        std::string lp = pfx + "encoder.layers." + std::to_string(i);
        el[i].ln1w = up_f32(lp + ".input_layernorm.weight"); el[i].ln1b = up_f32_opt(lp + ".input_layernorm.bias");
        el[i].q = up_lin(lp + ".self_attn.q_proj", D, D);    el[i].k = up_lin(lp + ".self_attn.k_proj", D, D);
        el[i].v = up_lin(lp + ".self_attn.v_proj", D, D);    el[i].o = up_lin(lp + ".self_attn.o_proj", D, D);
        el[i].ln2w = up_f32(lp + ".post_attention_layernorm.weight"); el[i].ln2b = up_f32_opt(lp + ".post_attention_layernorm.bias");
        el[i].fc1 = up_lin(lp + ".mlp.fc1", FF, D);          el[i].fc2 = up_lin(lp + ".mlp.fc2", D, FF);
    }

    AudioLin emb_l = up_lin(pfx + "decoder.embed_tokens", V, D, true);
    AudioLin out_l = st.has("proj_out.weight") ? up_lin("proj_out", V, D, false)
                   : (st.has("lm_head.weight") ? up_lin("lm_head", V, D, false) : emb_l);
    id<MTLBuffer> dec_lnw = up_f32(pfx + "decoder.norm.weight"), dec_lnb = up_f32_opt(pfx + "decoder.norm.bias");

    std::vector<MoonDecL> dl(L_dec);
    for (uint32_t i = 0; i < L_dec; ++i) {
        std::string lp = pfx + "decoder.layers." + std::to_string(i);
        dl[i].ln1w = up_f32(lp + ".input_layernorm.weight");          dl[i].ln1b = up_f32_opt(lp + ".input_layernorm.bias");
        dl[i].sq   = up_lin(lp + ".self_attn.q_proj", D, D);          dl[i].sk   = up_lin(lp + ".self_attn.k_proj", D, D);
        dl[i].sv   = up_lin(lp + ".self_attn.v_proj", D, D);          dl[i].so   = up_lin(lp + ".self_attn.o_proj", D, D);
        dl[i].ln2w = up_f32(lp + ".post_attention_layernorm.weight"); dl[i].ln2b = up_f32_opt(lp + ".post_attention_layernorm.bias");
        dl[i].cq   = up_lin(lp + ".encoder_attn.q_proj", D, D);       dl[i].ck   = up_lin(lp + ".encoder_attn.k_proj", D, D);
        dl[i].cv   = up_lin(lp + ".encoder_attn.v_proj", D, D);       dl[i].co   = up_lin(lp + ".encoder_attn.o_proj", D, D);
        dl[i].ln3w = up_f32(lp + ".final_layernorm.weight");          dl[i].ln3b = up_f32_opt(lp + ".final_layernorm.bias");
        dl[i].fc1  = up_lin(lp + ".mlp.fc1", 2u * FF, D);             dl[i].fc2  = up_lin(lp + ".mlp.fc2", D, FF);
    }
    if (load_err) return 1;
    auto id2tok = load_json_vocab(model_dir);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();

    BeWavAudio wav;
    if (!be_audio_load_wav_16k_multich(wav_path, wav)) { fprintf(stderr, "Moonshine: failed loading WAV\n"); return 1; }
    if (wav.pcm.size() < 895u) wav.pcm.resize(895u, 0.0f);
    double audio_sec = (double)wav.pcm.size() / 16000.0;

    /* Overlapped 30.0s window / 28.0s stride (2.0s overlap) for audio > 30s (or NEON VAD skipping >2.0s silence!) */
    uint64_t vad_skipped_ms = 0u;
    auto wins = opts.use_vad
        ? be_vad_plan_windows(wav.pcm, 480000u, 448000u, opts.vad_min_silence_ms, &vad_skipped_ms)
        : be_plan_audio_windows(wav.pcm.size(), 480000u, 480000u, 448000u);
    const uint32_t max_bw = std::max(1u, std::min<uint32_t>(4u, std::min<uint32_t>(opts.batch_windows, std::max<uint32_t>(1u, (uint32_t)wins.size()))));
    uint32_t max_N_pcm = 895u;
    for (const auto& w : wins) max_N_pcm = std::max<uint32_t>(max_N_pcm, (uint32_t)w.count);
    uint32_t max_T1 = (max_N_pcm - 127u) / 64u + 1u;
    uint32_t max_T2 = (max_T1 - 7u) / 3u + 1u;
    uint32_t max_T3 = (max_T2 - 3u) / 2u + 1u;
    uint32_t max_dec_cap = be_moonshine_max_dec((double)max_N_pcm / 16000.0);

    id<MTLBuffer> b_pcm  = [ctx.dev newBufferWithLength:(size_t)max_bw * max_N_pcm * 4 options:MTLResourceStorageModeShared];
    size_t max_col = std::max<size_t>({ (size_t)max_T1 * 127u, (size_t)max_T2 * D * 7u, (size_t)max_T3 * 2u * D * 3u });
    id<MTLBuffer> b_col  = [ctx.dev newBufferWithLength:(size_t)max_bw * max_col * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_c1   = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T1 * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_gnst = [ctx.dev newBufferWithLength:(size_t)max_bw * 16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_c2   = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T2 * 2u * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_enc  = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T3 * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_en   = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T3 * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_eq   = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T3 * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ek   = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T3 * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ev   = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T3 * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_eatt = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T3 * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_eff  = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T3 * FF * 4 options:MTLResourceStorageModeShared];

    std::vector<id<MTLBuffer>> cross_k(L_dec), cross_v(L_dec), self_k(L_dec), self_v(L_dec);
    for (uint32_t i = 0; i < L_dec; ++i) {
        cross_k[i] = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T3 * D * 4 options:MTLResourceStorageModeShared];
        cross_v[i] = [ctx.dev newBufferWithLength:(size_t)max_bw * max_T3 * D * 4 options:MTLResourceStorageModeShared];
        self_k[i]  = [ctx.dev newBufferWithLength:(size_t)max_dec_cap * D * 4 options:MTLResourceStorageModeShared];
        self_v[i]  = [ctx.dev newBufferWithLength:(size_t)max_dec_cap * D * 4 options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> b_dx   = [ctx.dev newBufferWithLength:D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dn   = [ctx.dev newBufferWithLength:D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dq   = [ctx.dev newBufferWithLength:D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_da   = [ctx.dev newBufferWithLength:D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dff2 = [ctx.dev newBufferWithLength:2u * FF * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dff  = [ctx.dev newBufferWithLength:FF * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_log  = [ctx.dev newBufferWithLength:V * 4 options:MTLResourceStorageModeShared];

    auto decode_sp_tokens = [&](const std::vector<uint32_t>& toks) -> std::string {
        std::string out;
        const std::string sp = "\xE2\x96\x81";
        for (uint32_t id : toks) {
            auto it = id2tok.find(id);
            if (it == id2tok.end()) continue;
            std::string p = it->second;
            size_t q = 0;
            while ((q = p.find(sp, q)) != std::string::npos) { p.replace(q, sp.size(), " "); q += 1; }
            out += p;
        }
        size_t f = out.find_first_not_of(' ');
        return (f != std::string::npos) ? out.substr(f) : std::string();
    };

    double enc_ms = 0.0, dec_ms = 0.0;
    uint32_t total_T3 = 0u;
    std::vector<uint32_t> gen_toks;
    std::string text;
    std::vector<AudioSegmentTimestamp> segments;

    size_t wi = 0u;
    while (wi < wins.size()) {
        @autoreleasepool {
            uint32_t N_pcm = std::max<uint32_t>(895u, (uint32_t)wins[wi].count);
            uint32_t bw = 1u;
            while (bw < max_bw && wi + bw < wins.size()) {
                uint32_t n_next = std::max<uint32_t>(895u, (uint32_t)wins[wi + bw].count);
                if (n_next != N_pcm) break;
                ++bw;
            }
            uint32_t T1 = (N_pcm - 127u) / 64u + 1u;
            uint32_t T2 = (T1 - 7u) / 3u + 1u;
            uint32_t T3 = (T2 - 3u) / 2u + 1u;
            uint32_t max_dec = std::min(max_dec_cap, be_moonshine_max_dec((double)N_pcm / 16000.0));
            total_T3 += bw * T3;

            float* pcm_dst = (float*)[b_pcm contents];
            for (uint32_t b = 0; b < bw; ++b) {
                const auto& ws = wins[wi + b];
                float* slot = pcm_dst + (size_t)b * N_pcm;
                memcpy(slot, wav.pcm.data() + ws.offset, ws.count * 4u);
                if (ws.count < N_pcm) memset(slot + ws.count, 0, (N_pcm - ws.count) * 4u);
            }

            auto run_enc_batch = [&]() {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                /* 100% GPU Batched 3-Stage Raw-PCM Stem across bw windows in ONE CB! */
                struct { uint32_t B, ti, ci, to, K, s, pad; } c1p = { bw, N_pcm, 1u, T1, 127u, 64u, 0u };
                [enc setComputePipelineState:ctx.p_im2c1d_b];
                [enc setBuffer:b_pcm offset:0 atIndex:0]; [enc setBuffer:b_col offset:0 atIndex:1]; [enc setBytes:&c1p length:sizeof(c1p) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((size_t)bw * T1 * 127u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.enc_lin(enc, conv1, b_col, 0, b_c1, 0, bw * T1, 3u /* tanh */, 0.0f);

                struct { uint32_t B, T, D; float eps; } gnp = { bw, T1, D, 1e-5f };
                [enc setComputePipelineState:ctx.p_gn1_st_b];
                [enc setBuffer:b_c1 offset:0 atIndex:0]; [enc setBuffer:b_gnst offset:0 atIndex:1]; [enc setBytes:&gnp length:sizeof(gnp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(bw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:ctx.p_gn1_ap_b];
                [enc setBuffer:b_c1 offset:0 atIndex:0]; [enc setBuffer:b_gnst offset:0 atIndex:1];
                [enc setBuffer:gnw offset:0 atIndex:2]; [enc setBuffer:gnb offset:0 atIndex:3]; [enc setBytes:&gnp length:sizeof(gnp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake((size_t)bw * T1 * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                struct { uint32_t B, ti, ci, to, K, s, pad; } c2p = { bw, T1, D, T2, 7u, 3u, 0u };
                [enc setComputePipelineState:ctx.p_im2c1d_b];
                [enc setBuffer:b_c1 offset:0 atIndex:0]; [enc setBuffer:b_col offset:0 atIndex:1]; [enc setBytes:&c2p length:sizeof(c2p) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((size_t)bw * T2 * D * 7u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.enc_lin(enc, conv2, b_col, 0, b_c2, 0, bw * T2, 2u /* GELU */, 0.0f);

                struct { uint32_t B, ti, ci, to, K, s, pad; } c3p = { bw, T2, 2u * D, T3, 3u, 2u, 0u };
                [enc setComputePipelineState:ctx.p_im2c1d_b];
                [enc setBuffer:b_c2 offset:0 atIndex:0]; [enc setBuffer:b_col offset:0 atIndex:1]; [enc setBytes:&c3p length:sizeof(c3p) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((size_t)bw * T3 * 2u * D * 3u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ctx.enc_lin(enc, conv3, b_col, 0, b_enc, 0, bw * T3, 2u /* GELU */, 0.0f);

                for (uint32_t i = 0; i < L_enc; ++i) {
                    ctx.enc_ln(enc, b_enc, el[i].ln1w, el[i].ln1b, b_en, bw * T3, D);
                    ctx.enc_lin(enc, el[i].q, b_en, 0, b_eq, 0, bw * T3);
                    ctx.enc_lin(enc, el[i].k, b_en, 0, b_ek, 0, bw * T3);
                    ctx.enc_lin(enc, el[i].v, b_en, 0, b_ev, 0, bw * T3);
                    struct { uint32_t B, T, H, Hd, rd, off; float th; } rp = { bw, T3, H, Hd, rot_d, 0u, theta };
                    [enc setComputePipelineState:ctx.p_rope_b];
                    [enc setBuffer:b_eq offset:0 atIndex:0]; [enc setBytes:&rp length:sizeof(rp) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(rot_d >> 1u, H, bw * T3) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
                    [enc setBuffer:b_ek offset:0 atIndex:0]; [enc setBytes:&rp length:sizeof(rp) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(rot_d >> 1u, H, bw * T3) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];

                    struct { uint32_t B, Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp = {
                        bw, T3, T3, H, H, Hd, 1.0f / sqrtf((float)Hd), 0u, 0u
                    };
                    if (Hd <= 64u && T3 >= 32u && ctx.p_flash64_b) {
                        [enc setComputePipelineState:ctx.p_flash64_b];
                        [enc setBuffer:b_eq offset:0 atIndex:0]; [enc setBuffer:b_ek offset:0 atIndex:1];
                        [enc setBuffer:b_ev offset:0 atIndex:2]; [enc setBuffer:b_eatt offset:0 atIndex:3]; [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(H, (T3 + 15u) / 16u, bw) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [enc setComputePipelineState:ctx.p_sdpa_b];
                        [enc setBuffer:b_eq offset:0 atIndex:0]; [enc setBuffer:b_ek offset:0 atIndex:1];
                        [enc setBuffer:b_ev offset:0 atIndex:2]; [enc setBuffer:b_eatt offset:0 atIndex:3]; [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(H, T3, bw) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    ctx.enc_lin(enc, el[i].o, b_eatt, 0, b_enc, 0, bw * T3, 0u, 1.0f);

                    ctx.enc_ln(enc, b_enc, el[i].ln2w, el[i].ln2b, b_en, bw * T3, D);
                    ctx.enc_lin(enc, el[i].fc1, b_en,  0, b_eff, 0, bw * T3, 2u, 0.0f);
                    ctx.enc_lin(enc, el[i].fc2, b_eff, 0, b_enc, 0, bw * T3, 0u, 1.0f);
                }
                ctx.enc_ln(enc, b_enc, enc_lnw, enc_lnb, b_en, bw * T3, D);
                for (uint32_t i = 0; i < L_dec; ++i) {
                    ctx.enc_lin(enc, dl[i].ck, b_en, 0, cross_k[i], 0, bw * T3);
                    ctx.enc_lin(enc, dl[i].cv, b_en, 0, cross_v[i], 0, bw * T3);
                }
                [enc endEncoding]; [cb commit];
                return be_audio_wait_cb(cb, "moonshine_enc");
            };

            if (opts.profile_ms && wi == 0u && !run_enc_batch()) return 1;
            auto t_enc0 = std::chrono::steady_clock::now();
            if (!run_enc_batch()) return 1;
            enc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

            for (uint32_t b = 0; b < bw; ++b) {
                const size_t xkv_byte_off = (size_t)b * T3 * D * 4u;
                auto t_dec0 = std::chrono::steady_clock::now();
                std::vector<uint32_t> win_toks;
                uint32_t cur_tok = bos;
                for (uint32_t pos = 0; pos < max_dec; ++pos) {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    struct { uint32_t tok, pos, D, hp; float sc; } ep = { cur_tok, pos, D, 0u, 1.0f };
                    [enc setComputePipelineState:ctx.p_embp];
                    [enc setBuffer:emb_l.w_f16 offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1];
                    [enc setBuffer:b_dx offset:0 atIndex:2]; [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    size_t kv_off = (size_t)pos * D * 4;
                    for (uint32_t i = 0; i < L_dec; ++i) {
                        ctx.enc_ln(enc, b_dx, dl[i].ln1w, dl[i].ln1b, b_dn, 1u, D);
                        ctx.enc_lin(enc, dl[i].sq, b_dn, 0, b_dq, 0, 1u);
                        ctx.enc_lin(enc, dl[i].sk, b_dn, 0, self_k[i], kv_off, 1u);
                        ctx.enc_lin(enc, dl[i].sv, b_dn, 0, self_v[i], kv_off, 1u);
                        struct { uint32_t T, H, Hd, rd, off; float th; } rp = { 1u, H, Hd, rot_d, pos, theta };
                        [enc setComputePipelineState:ctx.p_rope];
                        [enc setBuffer:b_dq offset:0 atIndex:0]; [enc setBytes:&rp length:sizeof(rp) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(rot_d >> 1u, H, 1) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
                        [enc setBuffer:self_k[i] offset:kv_off atIndex:0]; [enc setBytes:&rp length:sizeof(rp) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(rot_d >> 1u, H, 1) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];

                        struct { uint32_t Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp1 = { 1u, pos + 1u, H, H, Hd, 1.0f / sqrtf((float)Hd), 0u, 0u };
                        [enc setComputePipelineState:ctx.p_sdpa];
                        [enc setBuffer:b_dq offset:0 atIndex:0]; [enc setBuffer:self_k[i] offset:0 atIndex:1];
                        [enc setBuffer:self_v[i] offset:0 atIndex:2]; [enc setBuffer:b_da offset:0 atIndex:3]; [enc setBytes:&sp1 length:sizeof(sp1) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        ctx.enc_lin(enc, dl[i].so, b_da, 0, b_dx, 0, 1u, 0u, 1.0f);

                        ctx.enc_ln(enc, b_dx, dl[i].ln2w, dl[i].ln2b, b_dn, 1u, D);
                        ctx.enc_lin(enc, dl[i].cq, b_dn, 0, b_dq, 0, 1u);
                        struct { uint32_t Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp2 = { 1u, T3, H, H, Hd, 1.0f / sqrtf((float)Hd), 0u, 0u };
                        [enc setComputePipelineState:((T3 >= 64u && ctx.p_sdpa_dec) ? ctx.p_sdpa_dec : ctx.p_sdpa)];
                        [enc setBuffer:b_dq offset:0 atIndex:0]; [enc setBuffer:cross_k[i] offset:xkv_byte_off atIndex:1];
                        [enc setBuffer:cross_v[i] offset:xkv_byte_off atIndex:2]; [enc setBuffer:b_da offset:0 atIndex:3]; [enc setBytes:&sp2 length:sizeof(sp2) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake((T3 >= 64u && ctx.p_sdpa_dec) ? 256 : 32, 1, 1)];
                        ctx.enc_lin(enc, dl[i].co, b_da, 0, b_dx, 0, 1u, 0u, 1.0f);

                        ctx.enc_ln(enc, b_dx, dl[i].ln3w, dl[i].ln3b, b_dn, 1u, D);
                        ctx.enc_lin(enc, dl[i].fc1, b_dn, 0, b_dff2, 0, 1u);
                        struct { uint32_t M, I; } swp = { 1u, FF };
                        [enc setComputePipelineState:ctx.p_swiglu];
                        [enc setBuffer:b_dff2 offset:0 atIndex:0]; [enc setBuffer:b_dff offset:0 atIndex:1]; [enc setBytes:&swp length:sizeof(swp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(FF, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ctx.enc_lin(enc, dl[i].fc2, b_dff, 0, b_dx, 0, 1u, 0u, 1.0f);
                    }
                    ctx.enc_ln(enc, b_dx, dec_lnw, dec_lnb, b_dn, 1u, D);
                    ctx.enc_lin(enc, out_l, b_dn, 0, b_log, 0, 1u);
                    [enc endEncoding]; [cb commit];
                    if (!be_audio_wait_cb(cb, "moonshine_dec")) return 1;

                    const float* lg = (const float*)[b_log contents];
                    uint32_t best = 0; float bv = -1e30f;
                    for (uint32_t v = 0; v < V; ++v) if (lg[v] > bv) { bv = lg[v]; best = v; }
                    if (best == eos) break;
                    win_toks.push_back(best);
                    cur_tok = best;
                }
                dec_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
                std::string win_text = decode_sp_tokens(win_toks);
                if (wins.size() == 1u) {
                    gen_toks = std::move(win_toks);
                    text = win_text;
                } else {
                    append_dedup_tokens(gen_toks, win_toks);
                    text = dedup_overlap_words(text, win_text, 12u);
                }
                if (!opts.timestamps_fmt.empty() && !win_text.empty()) {
                    const auto& ws = wins[wi + b];
                    segments.push_back(be_audio_build_segment_ts(win_text, ws.t_start_ms, ws.t_end_ms));
                }
            }
            wi += bw;
        }
    }
    double tot_ms = enc_ms + dec_ms;

    printf("METAL_MOONSHINE device=%s nax=%d q=%s bwin=%u vad=%d vad_skip_ms=%llu d=%u L=%u+%u T3=%u wt=%.2fGB load=%.1fms audio=%.2fs enc=%.2fms dec=%.2fms total=%.2fms rtfx=%.1fx toks=%zu\n",
           [[ctx.dev name] UTF8String], ctx.has_nax ? 1 : 0, audio_quant_name(ctx.qmode), max_bw,
           opts.use_vad ? 1 : 0, (unsigned long long)vad_skipped_ms, D, L_enc, L_dec, total_T3,
           (double)wt_bytes / (1024.0 * 1024.0 * 1024.0), load_ms, audio_sec,
           enc_ms, dec_ms, tot_ms, (tot_ms > 0.0 ? (audio_sec * 1000.0 / tot_ms) : 0.0), gen_toks.size());
    printf("AUDIO_TOKENS=");
    for (size_t i = 0; i < gen_toks.size(); ++i) printf("%s%u", i ? "," : "", gen_toks[i]);
    printf("\nTRANSCRIPT=%s\n", text.c_str());
    be_audio_emit_timestamps(opts.timestamps_fmt, segments);
    return 0;
}

/* ============================================================================
 * 8. Main + Comprehensive M5 NAX / Metal 3 Selftest
 * ============================================================================ */
int main(int argc, char** argv) {
    be_audio_install_process_guards();
    @autoreleasepool {
        std::string model_dir, wav_path, ref_audio_path, arch = "auto", quant = "f16";
        AudioRunOpts run_opts;
        bool selftest = false, direct_io = true, metal_aot_on = true, turbo_mode = false;
        auto parse_bool_str = [](const std::string& v) -> bool {
            return (v != "0" && v != "off" && v != "OFF" && v != "false" && v != "FALSE" && v != "no");
        };
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") {
                printf("BloodEngine Metal Universal Audio/STT Engine (Parakeet-TDT + Whisper + Moonshine)\n"
                       "Usage: %s [--selftest] [--arch auto|parakeet|whisper|moonshine] [--quant f16|int8|q4] --model <dir> --wav <audio.wav>\n"
                       "  --batch-windows <1..4> Parallel multi-window encoder batch size (default 4)\n"
                       "  --vad                  Fast NEON Energy + Spectral-Flatness VAD skipping >2.0s silence\n"
                       "  --vad-min-silence-ms N Minimum silence duration in ms to skip under --vad (default 2000)\n"
                       "  --timestamps [json|tsv] Emit structured segment & word [start_ms..end_ms] metadata\n"
                       "  --direct-io <on|off>   Zero-page-cache F_NOCACHE loading (default on)\n"
                       "  --metal-aot <on|off>   AOT .metallib + MTLBinaryArchive shader cache (default on)\n"
                       "  --profile-ms           Warmup + per-stage GPU timing\n", argv[0]);
                return 0;
            }
            else if (a == "--selftest") selftest = true;
            else if (a == "--arch" && i + 1 < argc) arch = argv[++i];
            else if (a == "--quant" && i + 1 < argc) quant = argv[++i];
            else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
            else if (a == "--wav" && i + 1 < argc) wav_path = argv[++i];
            else if (a == "--ref-audio" && i + 1 < argc) ref_audio_path = argv[++i];
            else if (a == "--turbo" || a == "--minimax-h3-turbo") turbo_mode = true;
            else if (a.rfind("--turbo=", 0) == 0) turbo_mode = parse_bool_str(a.substr(8));
            else if (a == "--batch-windows" && i + 1 < argc) run_opts.batch_windows = std::max(1u, std::min(4u, (uint32_t)atoi(argv[++i])));
            else if (a == "--vad") run_opts.use_vad = true;
            else if (a == "--vad-min-silence-ms" && i + 1 < argc) run_opts.vad_min_silence_ms = (uint32_t)atoi(argv[++i]);
            else if (a == "--timestamps") {
                if (i + 1 < argc && (strcmp(argv[i + 1], "json") == 0 || strcmp(argv[i + 1], "tsv") == 0)) {
                    run_opts.timestamps_fmt = argv[++i];
                } else {
                    run_opts.timestamps_fmt = "json";
                }
            }
            else if (a.rfind("--timestamps=", 0) == 0) run_opts.timestamps_fmt = a.substr(13);
            else if ((a == "--direct-io" || a == "--dio") && i + 1 < argc) direct_io = parse_bool_str(argv[++i]);
            else if (a == "--metal-aot" && i + 1 < argc) metal_aot_on = parse_bool_str(argv[++i]);
            else if (a.rfind("--metal-aot=", 0) == 0) metal_aot_on = parse_bool_str(a.substr(12));
            else if (a == "--profile-ms" || a == "--profile") run_opts.profile_ms = true;
        }
        (void)direct_io; (void)turbo_mode;
        if (!ref_audio_path.empty()) {
            BeRefWavAudio ref_wav;
            if (!be_audio_load_ref_wav(ref_audio_path, 44100u, true, ref_wav)) {
                fprintf(stderr, "Failed to decode --ref-audio WAV '%s'\n", ref_audio_path.c_str());
                return 2;
            }
            if (wav_path.empty()) wav_path = ref_audio_path;
        }
        if (!selftest && (model_dir.empty() || wav_path.empty())) {
            fprintf(stderr, "Usage: %s [--selftest] [--arch auto|parakeet|whisper|moonshine] --model <dir> --wav <16khz.wav>\n", argv[0]);
            return 2;
        }

        AudioQuantMode qm = AQ_F16;
        if (quant == "f16" || quant == "fp16") qm = AQ_F16;
        else if (quant == "int8") qm = AQ_INT8;
        else if (quant == "q4") qm = AQ_Q4;
        else { fprintf(stderr, "Unsupported --quant '%s' (expected f16|int8|q4)\n", quant.c_str()); return 2; }

        BeAudioLatencyGuard latency_guard;
        (void)latency_guard;

        MtlAudioCtx ctx;
        if (!ctx.init(qm, metal_aot_on)) { fprintf(stderr, "Metal Audio init failed\n"); return 1; }

        if (selftest) {
            bool cb_ok = true;
            auto run_lin_check = [&](uint32_t M, uint32_t N, uint32_t K, double& gemm_e, double& gemv_e) {
                std::vector<float> hw(N * K), hb(N), hx(M * K);
                for (uint32_t i = 0; i < N * K; ++i) hw[i] = sinf((float)i * 0.13f) * 0.5f;
                for (uint32_t i = 0; i < N; ++i)     hb[i] = cosf((float)i * 0.21f) * 0.25f;
                for (uint32_t i = 0; i < M * K; ++i) hx[i] = cosf((float)i * 0.07f) * 0.5f;
                uint64_t wb = 0;
                AudioLin L = ctx.make_lin(hw, &hb, N, K, wb);
                id<MTLBuffer> bx = [ctx.dev newBufferWithBytes:hx.data() length:M * K * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [ctx.dev newBufferWithLength:M * N * 4 options:MTLResourceStorageModeShared];
                if (!bx || !by) { cb_ok = false; gemm_e = 1.0; gemv_e = 1.0; return; }
                float* hy = (float*)[by contents];
                for (uint32_t i = 0; i < M * N; ++i) hy[i] = 0.2f;
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ctx.enc_lin(enc, L, bx, 0, by, 0, M, 1u, 0.5f);
                [enc endEncoding]; [cb commit];
                if (!be_audio_wait_cb(cb, "selftest_gemm")) { cb_ok = false; gemm_e = 1.0; gemv_e = 1.0; return; }
                gemm_e = 0.0;
                for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                    double acc = hb[n];
                    for (uint32_t k = 0; k < K; ++k) acc += (double)(__fp16)hw[n * K + k] * (double)hx[m * K + k];
                    double ref = 0.2 + 0.5 * (acc / (1.0 + exp(-acc)));
                    gemm_e = std::max(gemm_e, fabs((double)hy[m * N + n] - ref));
                }
                id<MTLBuffer> by1 = [ctx.dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
                if (!by1) { cb_ok = false; gemv_e = 1.0; return; }
                float* hy1 = (float*)[by1 contents];
                for (uint32_t i = 0; i < N; ++i) hy1[i] = 0.0f;
                id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                ctx.enc_lin(enc2, L, bx, 0, by1, 0, 1u, 2u /* GELU */, 0.0f);
                [enc2 endEncoding]; [cb2 commit];
                if (!be_audio_wait_cb(cb2, "selftest_gemv")) { cb_ok = false; gemv_e = 1.0; return; }
                gemv_e = 0.0;
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = hb[n];
                    for (uint32_t k = 0; k < K; ++k) acc += (double)(__fp16)hw[n * K + k] * (double)hx[k];
                    double ref = 0.5 * acc * (1.0 + erf(acc / sqrt(2.0)));
                    gemv_e = std::max(gemv_e, fabs((double)hy1[n] - ref));
                }
            };
            double gemm_err = 0.0, gemv_err = 0.0, moon_gemm_err = 0.0, moon_gemv_err = 0.0;
            run_lin_check(75u, 64u, 128u, gemm_err, gemv_err);      /* Whisper gs=64 */
            run_lin_check(48u, 64u, 288u, moon_gemm_err, moon_gemv_err); /* Moonshine D=288 gs=32 */

            /* Group-wise gs=64 outlier-channel invariance check (proves quiet group survives 100x outlier in group 0) */
            double outlier_err = 0.0;
            {
                const uint32_t Mo = 64u, No = 64u, Ko = 128u;
                std::vector<float> hw(No * Ko, 0.0f), hx(Mo * Ko, 0.0f);
                for (uint32_t n = 0; n < No; ++n) {
                    hw[n * Ko + 0u] = 100.0f; /* huge outlier in group 0 */
                    for (uint32_t k = 64u; k < Ko; ++k) hw[n * Ko + k] = sinf((float)(n * 13u + k) * 0.17f) * 0.02f;
                }
                for (uint32_t m = 0; m < Mo; ++m)
                    for (uint32_t k = 64u; k < Ko; ++k) hx[m * Ko + k] = cosf((float)(m * 7u + k) * 0.11f) * 0.5f;
                uint64_t wb = 0;
                AudioLin Lo = ctx.make_lin(hw, nullptr, No, Ko, wb);
                id<MTLBuffer> bx = [ctx.dev newBufferWithBytes:hx.data() length:Mo * Ko * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [ctx.dev newBufferWithLength:Mo * No * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> by1 = [ctx.dev newBufferWithLength:No * 4 options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cbo = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enco = [cbo computeCommandEncoder];
                ctx.enc_lin(enco, Lo, bx, 0, by, 0, Mo, 0u, 0.0f);
                ctx.enc_lin(enco, Lo, bx, 0, by1, 0, 1u, 0u, 0.0f);
                [enco endEncoding]; [cbo commit];
                if (!be_audio_wait_cb(cbo, "selftest_outlier")) cb_ok = false;
                const float* hy = (const float*)[by contents];
                const float* hy1 = (const float*)[by1 contents];
                for (uint32_t m = 0; m < Mo; ++m) for (uint32_t n = 0; n < No; ++n) {
                    double ref = 0.0;
                    for (uint32_t k = 64u; k < Ko; ++k) ref += (double)hw[n * Ko + k] * (double)hx[m * Ko + k];
                    outlier_err = std::max(outlier_err, fabs((double)hy[m * No + n] - ref));
                    if (m == 0u) outlier_err = std::max(outlier_err, fabs((double)hy1[n] - ref));
                }
            }

            /* Multi-channel N-ch (1..16 ch) WAV/PCM ingestion tests: Int16, Int24, Int32(EXTENSIBLE), Float32(48k->16k) */
            auto build_wav = [](uint16_t fmt, uint16_t ch, uint16_t bps, uint32_t sr, const std::vector<uint8_t>& raw, bool extensible) {
                std::vector<uint8_t> w;
                auto p4 = [&](uint32_t v) { uint8_t b[4]; memcpy(b, &v, 4); w.insert(w.end(), b, b + 4); };
                auto p2 = [&](uint16_t v) { uint8_t b[2]; memcpy(b, &v, 2); w.insert(w.end(), b, b + 2); };
                auto ps = [&](const char* s) { w.insert(w.end(), (const uint8_t*)s, (const uint8_t*)s + 4); };
                uint32_t fmt_sz = extensible ? 40u : 16u;
                uint32_t data_sz = (uint32_t)raw.size();
                ps("RIFF"); p4(4u + 8u + fmt_sz + 8u + data_sz); ps("WAVE");
                ps("fmt "); p4(fmt_sz);
                p2(extensible ? (uint16_t)0xFFFEu : fmt);
                p2(ch); p4(sr); p4(sr * ch * (bps / 8u)); p2(ch * (bps / 8u)); p2(bps);
                if (extensible) {
                    p2(22u); p2(bps); p4(0u); p2(fmt);
                    for (int i = 0; i < 14; ++i) w.push_back(0u);
                }
                ps("data"); p4(data_sz);
                w.insert(w.end(), raw.begin(), raw.end());
                return w;
            };
            double pcm_err = 0.0;
            bool pcm_ok = true;
            /* A: 1-ch Int16 @ 16kHz */
            {
                std::vector<uint8_t> raw(160u * 2u);
                for (uint32_t i = 0; i < 160u; ++i) {
                    int16_t v = (int16_t)lround(sin(2.0 * M_PI * i / 40.0) * 16384.0);
                    memcpy(&raw[i * 2u], &v, 2);
                }
                BeWavAudio out;
                auto wb = build_wav(1u, 1u, 16u, 16000u, raw, false);
                if (!be_audio_parse_wav_bytes_16k(wb.data(), wb.size(), out) || out.pcm.size() != 160u) pcm_ok = false;
                else for (uint32_t i = 0; i < 160u; ++i) pcm_err = std::max(pcm_err, fabs((double)out.pcm[i] - sin(2.0 * M_PI * i / 40.0) * 0.5));
            }
            /* B: 2-ch Int24 @ 16kHz */
            {
                std::vector<uint8_t> raw(128u * 2u * 3u);
                for (uint32_t i = 0; i < 128u; ++i) {
                    double s0 = 0.25 + 0.5 * sin(2.0 * M_PI * i / 32.0);
                    double s1 = 0.25 - 0.5 * sin(2.0 * M_PI * i / 32.0);
                    int32_t q0 = (int32_t)llround(s0 * 8388608.0), q1 = (int32_t)llround(s1 * 8388608.0);
                    uint8_t* p = &raw[i * 6u];
                    p[0] = (uint8_t)(q0 & 0xFF); p[1] = (uint8_t)((q0 >> 8) & 0xFF); p[2] = (uint8_t)((q0 >> 16) & 0xFF);
                    p[3] = (uint8_t)(q1 & 0xFF); p[4] = (uint8_t)((q1 >> 8) & 0xFF); p[5] = (uint8_t)((q1 >> 16) & 0xFF);
                }
                BeWavAudio out;
                auto wb = build_wav(1u, 2u, 24u, 16000u, raw, false);
                if (!be_audio_parse_wav_bytes_16k(wb.data(), wb.size(), out) || out.pcm.size() != 128u) pcm_ok = false;
                else for (float v : out.pcm) pcm_err = std::max(pcm_err, fabs((double)v - 0.25));
            }
            /* C: 6-ch Int32 WAVE_FORMAT_EXTENSIBLE (0xFFFE) @ 16kHz */
            {
                std::vector<uint8_t> raw(96u * 6u * 4u);
                for (uint32_t i = 0; i < 96u; ++i) for (uint32_t c = 0; c < 6u; ++c) {
                    double val = 0.1 * (double)(c + 1u); /* exact mean = 0.35 */
                    int32_t q = (int32_t)llround(val * 2147483648.0);
                    memcpy(&raw[(i * 6u + c) * 4u], &q, 4);
                }
                BeWavAudio out;
                auto wb = build_wav(1u, 6u, 32u, 16000u, raw, true);
                if (!be_audio_parse_wav_bytes_16k(wb.data(), wb.size(), out) || out.pcm.size() != 96u) pcm_ok = false;
                else for (float v : out.pcm) pcm_err = std::max(pcm_err, fabs((double)v - 0.35));
            }
            /* D: 16-ch Float32 IEEE (fmt=3) @ 48 kHz -> 16 kHz mono resample */
            {
                const uint32_t n48 = 480u;
                std::vector<uint8_t> raw(n48 * 16u * 4u);
                for (uint32_t i = 0; i < n48; ++i) {
                    double target = 0.4 * cos(2.0 * M_PI * 100.0 * (double)i / 48000.0);
                    for (uint32_t c = 0; c < 16u; ++c) {
                        float v = (float)(target + ((c & 1u) ? 0.15 : -0.15));
                        memcpy(&raw[(i * 16u + c) * 4u], &v, 4);
                    }
                }
                BeWavAudio out;
                auto wb = build_wav(3u, 16u, 32u, 48000u, raw, false);
                if (!be_audio_parse_wav_bytes_16k(wb.data(), wb.size(), out) || out.pcm.size() != 160u) pcm_ok = false;
                else for (uint32_t i = 0; i < 160u; ++i) {
                    double ref = 0.4 * cos(2.0 * M_PI * 100.0 * (double)(i * 3u) / 48000.0);
                    pcm_err = std::max(pcm_err, fabs((double)out.pcm[i] - ref));
                }
            }
            /* E: Reject invalid channel counts (0 and 17) cleanly + PCM-8 & Stereo RIFF/WAVE Reference Decoder */
            {
                BeWavAudio bad;
                std::vector<uint8_t> dummy_pcm(64, 0);
                if (be_audio_ingest_pcm_to_mono_16k(dummy_pcm.data(), dummy_pcm.size(), 3u, 0u, 32u, 16000u, bad)) pcm_ok = false;
                if (be_audio_ingest_pcm_to_mono_16k(dummy_pcm.data(), dummy_pcm.size(), 3u, 17u, 32u, 16000u, bad)) pcm_ok = false;

                std::vector<uint8_t> raw8(128u);
                for (uint32_t i = 0; i < 128u; ++i) raw8[i] = (uint8_t)((i & 1u) ? 192u : 64u); /* +0.5 / -0.5 */
                BeWavAudio out8;
                auto wb8 = build_wav(1u, 1u, 8u, 16000u, raw8, false);
                if (!be_audio_parse_wav_bytes_16k(wb8.data(), wb8.size(), out8) || out8.pcm.size() != 128u) pcm_ok = false;
                else for (uint32_t i = 0; i < 128u; ++i) pcm_err = std::max(pcm_err, fabs((double)out8.pcm[i] - ((i & 1u) ? 0.5 : -0.5)));

                std::vector<uint8_t> raw_st(160u * 2u * 4u);
                for (uint32_t i = 0; i < 160u; ++i) {
                    float l = 0.35f, r = -0.25f;
                    memcpy(&raw_st[(i * 2u + 0u) * 4u], &l, 4);
                    memcpy(&raw_st[(i * 2u + 1u) * 4u], &r, 4);
                }
                BeRefWavAudio ref_st;
                auto wbst = build_wav(3u, 2u, 32u, 48000u, raw_st, true);
                if (!be_audio_decode_riff_wave_ref(wbst.data(), wbst.size(), 44100u, true, ref_st) ||
                    ref_st.channels != 2u || ref_st.sample_rate != 44100u || ref_st.pcm.size() < 200u) pcm_ok = false;
                else for (size_t i = 0; i + 1u < ref_st.pcm.size(); i += 2u) {
                    pcm_err = std::max(pcm_err, fabs((double)ref_st.pcm[i] - 0.35));
                    pcm_err = std::max(pcm_err, fabs((double)ref_st.pcm[i + 1u] + 0.25));
                }
            }

            /* FlashAttention D=64 GOLD kernel parity check (bidirectional & causal vs exact FP32 be_a_sdpa_general) */
            double flash64_err = 0.0;
            {
                const uint32_t Sq = 69u, Sk = 67u, Hq = 4u, Hkv = 2u, Hd = 64u;
                std::vector<float> hq(Sq * Hq * Hd), hk(Sk * Hkv * Hd), hv(Sk * Hkv * Hd);
                for (size_t i = 0; i < hq.size(); ++i) hq[i] = sinf((float)i * 0.11f) * 0.45f;
                for (size_t i = 0; i < hk.size(); ++i) {
                    hk[i] = cosf((float)i * 0.09f) * 0.45f;
                    hv[i] = sinf((float)i * 0.05f + 0.3f) * 0.45f;
                }
                id<MTLBuffer> bq = [ctx.dev newBufferWithBytes:hq.data() length:hq.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bk = [ctx.dev newBufferWithBytes:hk.data() length:hk.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bv = [ctx.dev newBufferWithBytes:hv.data() length:hv.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo_f = [ctx.dev newBufferWithLength:hq.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo_r = [ctx.dev newBufferWithLength:hq.size() * 4 options:MTLResourceStorageModeShared];
                for (uint32_t causal = 0u; causal <= 1u; ++causal) {
                    struct { uint32_t Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp = {
                        Sq, Sk, Hq, Hkv, Hd, 1.0f / sqrtf((float)Hd), causal, 0u
                    };
                    id<MTLCommandBuffer> cbf = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> encf = [cbf computeCommandEncoder];
                    [encf setComputePipelineState:ctx.p_flash64];
                    [encf setBuffer:bq offset:0 atIndex:0]; [encf setBuffer:bk offset:0 atIndex:1];
                    [encf setBuffer:bv offset:0 atIndex:2]; [encf setBuffer:bo_f offset:0 atIndex:3];
                    [encf setBytes:&sp length:sizeof(sp) atIndex:4];
                    [encf dispatchThreadgroups:MTLSizeMake(Hq, (Sq + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [encf setComputePipelineState:ctx.p_sdpa];
                    [encf setBuffer:bq offset:0 atIndex:0]; [encf setBuffer:bk offset:0 atIndex:1];
                    [encf setBuffer:bv offset:0 atIndex:2]; [encf setBuffer:bo_r offset:0 atIndex:3];
                    [encf setBytes:&sp length:sizeof(sp) atIndex:4];
                    [encf dispatchThreadgroups:MTLSizeMake(Hq, Sq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [encf endEncoding]; [cbf commit];
                    if (!be_audio_wait_cb(cbf, "selftest_flash64")) cb_ok = false;
                    const float* of = (const float*)[bo_f contents];
                    const float* or_ = (const float*)[bo_r contents];
                    for (size_t i = 0; i < hq.size(); ++i) {
                        flash64_err = std::max(flash64_err, fabs((double)of[i] - (double)or_[i]));
                    }
                }
            }

            /* Moonshine Hd=52 batched FlashAttention parity check (p_flash64_b vs scalar p_sdpa_b) */
            double flash52_err = 0.0, flash52_causal_err = 0.0;
            if (ctx.p_flash64_b && ctx.p_sdpa_b) {
                const uint32_t B52 = 3u, Sq = 69u, Sk = 67u, Hq = 8u, Hkv = 8u, Hd = 52u;
                std::vector<float> hq((size_t)B52 * Sq * Hq * Hd), hk((size_t)B52 * Sk * Hkv * Hd), hv((size_t)B52 * Sk * Hkv * Hd);
                for (size_t i = 0; i < hq.size(); ++i) hq[i] = sinf((float)i * 0.073f + 0.1f) * 0.45f;
                for (size_t i = 0; i < hk.size(); ++i) {
                    hk[i] = cosf((float)i * 0.061f - 0.2f) * 0.45f;
                    hv[i] = sinf((float)i * 0.047f + 0.4f) * 0.45f;
                }
                id<MTLBuffer> bq = [ctx.dev newBufferWithBytes:hq.data() length:hq.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bk = [ctx.dev newBufferWithBytes:hk.data() length:hk.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bv = [ctx.dev newBufferWithBytes:hv.data() length:hv.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo_f = [ctx.dev newBufferWithLength:hq.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo_r = [ctx.dev newBufferWithLength:hq.size() * 4 options:MTLResourceStorageModeShared];
                for (uint32_t causal = 0u; causal <= 1u; ++causal) {
                    struct { uint32_t B, Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp = {
                        B52, Sq, Sk, Hq, Hkv, Hd, 1.0f / sqrtf((float)Hd), causal, 0u
                    };
                    id<MTLCommandBuffer> cbf = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> encf = [cbf computeCommandEncoder];
                    [encf setComputePipelineState:ctx.p_flash64_b];
                    [encf setBuffer:bq offset:0 atIndex:0]; [encf setBuffer:bk offset:0 atIndex:1];
                    [encf setBuffer:bv offset:0 atIndex:2]; [encf setBuffer:bo_f offset:0 atIndex:3];
                    [encf setBytes:&sp length:sizeof(sp) atIndex:4];
                    [encf dispatchThreadgroups:MTLSizeMake(Hq, (Sq + 15u) / 16u, B52) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [encf setComputePipelineState:ctx.p_sdpa_b];
                    [encf setBuffer:bq offset:0 atIndex:0]; [encf setBuffer:bk offset:0 atIndex:1];
                    [encf setBuffer:bv offset:0 atIndex:2]; [encf setBuffer:bo_r offset:0 atIndex:3];
                    [encf setBytes:&sp length:sizeof(sp) atIndex:4];
                    [encf dispatchThreadgroups:MTLSizeMake(Hq, Sq, B52) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [encf endEncoding]; [cbf commit];
                    if (!be_audio_wait_cb(cbf, "selftest_flash52")) cb_ok = false;
                    const float* of = (const float*)[bo_f contents];
                    const float* or_ = (const float*)[bo_r contents];
                    double& dst_err = (causal == 0u) ? flash52_err : flash52_causal_err;
                    for (size_t i = 0; i < hq.size(); ++i) {
                        dst_err = std::max(dst_err, fabs((double)of[i] - (double)or_[i]));
                    }
                }
            }

            /* Split-K 0-BC be_a_sdpa_decode parity vs exact FP32 be_a_sdpa_general (Hd=64 & Hd=128) */
            double sdpa_dec_err = 0.0;
            if (ctx.p_sdpa_dec) {
                for (uint32_t Hd_t : { 64u, 128u }) {
                    const uint32_t Sq = 1u, Sk = 373u, Hq = 6u, Hkv = 6u;
                    std::vector<float> hq(Sq * Hq * Hd_t), hk(Sk * Hkv * Hd_t), hv(Sk * Hkv * Hd_t);
                    for (size_t i = 0; i < hq.size(); ++i) hq[i] = sinf((float)i * 0.13f) * 0.45f;
                    for (size_t i = 0; i < hk.size(); ++i) {
                        hk[i] = cosf((float)i * 0.07f) * 0.45f;
                        hv[i] = sinf((float)i * 0.05f + 0.2f) * 0.45f;
                    }
                    id<MTLBuffer> bq = [ctx.dev newBufferWithBytes:hq.data() length:hq.size() * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bk = [ctx.dev newBufferWithBytes:hk.data() length:hk.size() * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bv = [ctx.dev newBufferWithBytes:hv.data() length:hv.size() * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bo_d = [ctx.dev newBufferWithLength:hq.size() * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bo_r = [ctx.dev newBufferWithLength:hq.size() * 4 options:MTLResourceStorageModeShared];
                    struct { uint32_t Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp = {
                        Sq, Sk, Hq, Hkv, Hd_t, 1.0f / sqrtf((float)Hd_t), 0u, 0u
                    };
                    id<MTLCommandBuffer> cbd = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoder];
                    [encd setComputePipelineState:ctx.p_sdpa_dec];
                    [encd setBuffer:bq offset:0 atIndex:0]; [encd setBuffer:bk offset:0 atIndex:1];
                    [encd setBuffer:bv offset:0 atIndex:2]; [encd setBuffer:bo_d offset:0 atIndex:3];
                    [encd setBytes:&sp length:sizeof(sp) atIndex:4];
                    [encd dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [encd setComputePipelineState:ctx.p_sdpa];
                    [encd setBuffer:bq offset:0 atIndex:0]; [encd setBuffer:bk offset:0 atIndex:1];
                    [encd setBuffer:bv offset:0 atIndex:2]; [encd setBuffer:bo_r offset:0 atIndex:3];
                    [encd setBytes:&sp length:sizeof(sp) atIndex:4];
                    [encd dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [encd endEncoding]; [cbd commit];
                    if (!be_audio_wait_cb(cbd, "selftest_sdpa_dec")) cb_ok = false;
                    const float* od = (const float*)[bo_d contents];
                    const float* or_ = (const float*)[bo_r contents];
                    for (size_t i = 0; i < hq.size(); ++i) sdpa_dec_err = std::max(sdpa_dec_err, fabs((double)od[i] - (double)or_[i]));
                }
            }

            /* 45s Whisper windowing, >60s Parakeet windowing, Moonshine dynamic cap & multi-shard index check */
            bool win_ok = true;
            {
                auto w_short = be_plan_audio_windows(480000u, 480000u, 480000u); /* 30s -> single pass */
                auto w_45s   = be_plan_audio_windows(720000u, 480000u, 480000u); /* 45s -> 30s + 15s */
                auto p_60s   = be_plan_audio_windows(960000u, 960000u, 480000u); /* 60s -> single pass */
                auto p_75s   = be_plan_audio_windows(1200000u, 960000u, 480000u); /* 75s -> 30s + 30s + 15s */
                if (w_short.size() != 1u || w_short[0].offset != 0u || w_short[0].count != 480000u) win_ok = false;
                if (w_45s.size() != 2u || w_45s[0].offset != 0u || w_45s[0].count != 480000u ||
                    w_45s[1].offset != 480000u || w_45s[1].count != 240000u) win_ok = false;
                if (p_60s.size() != 1u || p_60s[0].count != 960000u) win_ok = false;
                if (p_75s.size() != 3u || p_75s[0].count != 480000u || p_75s[1].count != 480000u || p_75s[2].count != 240000u) win_ok = false;

                /* Verify Whisper mel runs identically on both 45s windows */
                std::vector<float> pcm45(720000u, 0.0f), mel_w0, mel_w1;
                for (size_t i = 0; i < pcm45.size(); i += 160u) pcm45[i] = 0.25f * sinf((float)i * 0.01f);
                std::vector<float> sub0(pcm45.begin(), pcm45.begin() + w_45s[0].count);
                std::vector<float> sub1(pcm45.begin() + w_45s[1].offset, pcm45.begin() + w_45s[1].offset + w_45s[1].count);
                be_whisper_mel(sub0, 80u, mel_w0);
                be_whisper_mel(sub1, 80u, mel_w1);
                if (mel_w0.size() != 80u * 3000u || mel_w1.size() != 80u * 3000u) win_ok = false;

                /* Overlapped 28.0s stride / 30.0s window (2.0s = 32,000-sample overlap) for Whisper & Moonshine >30s */
                auto ov_30s = be_plan_audio_windows(480000u,  480000u, 480000u, 448000u); /* 30s -> 1 window */
                auto ov_52s = be_plan_audio_windows(832000u,  480000u, 480000u, 448000u); /* 52s -> [0..30s], [28..52s] */
                auto ov_58s = be_plan_audio_windows(928000u,  480000u, 480000u, 448000u); /* 58s -> [0..30s], [28..58s] */
                auto ov_68s = be_plan_audio_windows(1088000u, 480000u, 480000u, 448000u); /* 68s -> [0..30s], [28..58s], [56..68s] */
                if (ov_30s.size() != 1u || ov_30s[0].offset != 0u || ov_30s[0].count != 480000u) win_ok = false;
                if (ov_52s.size() != 2u ||
                    ov_52s[0].offset != 0u      || ov_52s[0].count != 480000u ||
                    ov_52s[1].offset != 448000u || ov_52s[1].count != 384000u ||
                    (ov_52s[0].offset + ov_52s[0].count - ov_52s[1].offset) != 32000u) win_ok = false;
                if (ov_58s.size() != 2u ||
                    ov_58s[0].offset != 0u      || ov_58s[0].count != 480000u ||
                    ov_58s[1].offset != 448000u || ov_58s[1].count != 480000u) win_ok = false;
                if (ov_68s.size() != 3u ||
                    ov_68s[0].offset != 0u      || ov_68s[0].count != 480000u ||
                    ov_68s[1].offset != 448000u || ov_68s[1].count != 480000u ||
                    ov_68s[2].offset != 896000u || ov_68s[2].count != 192000u ||
                    (ov_68s[0].offset + ov_68s[0].count - ov_68s[1].offset) != 32000u ||
                    (ov_68s[1].offset + ov_68s[1].count - ov_68s[2].offset) != 32000u) win_ok = false;

                /* Word-boundary overlap deduplication checks (case/punct-insensitive, up to 12 words, truncated word recovery) */
                if (dedup_overlap_words("The quick brown fox jumps over the lazy dog.",
                                        "Over the lazy dog, and then runs away!") !=
                    "The quick brown fox jumps over the lazy dog. and then runs away!") win_ok = false;
                if (dedup_overlap_words("Hello world", "World! How are you?") !=
                    "Hello world How are you?") win_ok = false;
                if (dedup_overlap_words("First sentence ends here.", "Second sentence starts now.") !=
                    "First sentence ends here. Second sentence starts now.") win_ok = false;
                if (dedup_overlap_words("jumps over the lazy do", "over the lazy dog quickly") !=
                    "jumps over the lazy dog quickly") win_ok = false;
                if (dedup_overlap_words("one two three four five six seven eight nine ten eleven twelve",
                                        "One, two three four five six seven eight nine ten eleven twelve thirteen") !=
                    "one two three four five six seven eight nine ten eleven twelve thirteen") win_ok = false;
                if (dedup_overlap_words("", "Leading window text") != "Leading window text") win_ok = false;
                if (dedup_overlap_words("Trailing window text", "") != "Trailing window text") win_ok = false;

                /* Moonshine dynamic decode cap */
                if (be_moonshine_max_dec(5.0) != 192u) win_ok = false;
                if (be_moonshine_max_dec(45.0) != 392u) win_ok = false;
                if (be_moonshine_max_dec(120.0) != 992u) win_ok = false;
                if (be_moonshine_max_dec(400.0) != 2048u) win_ok = false;

                /* Multi-shard model.safetensors.index.json check */
                char tdir_tpl[] = "/tmp/be_audio_st_XXXXXX";
                char* tdir = mkdtemp(tdir_tpl);
                if (tdir) {
                    auto write_1t_st = [](const std::string& p, const char* tname, float v0, float v1) {
                        std::string hdr = std::string("{\"") + tname + "\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
                        while (hdr.size() % 8u != 0u) hdr.push_back(' ');
                        uint64_t hlen = hdr.size();
                        float vals[2] = { v0, v1 };
                        FILE* f = fopen(p.c_str(), "wb");
                        if (f) { fwrite(&hlen, 8, 1, f); fwrite(hdr.data(), 1, hlen, f); fwrite(vals, 4, 2, f); fclose(f); }
                    };
                    std::string d(tdir);
                    write_1t_st(d + "/model-00001-of-00002.safetensors", "enc.w", 1.25f, -2.5f);
                    write_1t_st(d + "/model-00002-of-00002.safetensors", "dec.w", 3.75f, 0.5f);
                    {
                        FILE* jf = fopen((d + "/model.safetensors.index.json").c_str(), "wb");
                        const char* jtxt = "{\"weight_map\":{\"enc.w\":\"model-00001-of-00002.safetensors\",\"dec.w\":\"model-00002-of-00002.safetensors\"}}";
                        if (jf) { fwrite(jtxt, 1, strlen(jtxt), jf); fclose(jf); }
                    }
                    BeAudioMultiSafetensors mst;
                    std::vector<float> va, vb;
                    if (!mst.open_dir(d) || !mst.read_f32("enc.w", va) || !mst.read_f32("dec.w", vb) ||
                        va.size() != 2u || vb.size() != 2u || va[0] != 1.25f || vb[0] != 3.75f) {
                        win_ok = false;
                    }
                    unlink((d + "/model-00001-of-00002.safetensors").c_str());
                    unlink((d + "/model-00002-of-00002.safetensors").c_str());
                    unlink((d + "/model.safetensors.index.json").c_str());
                    rmdir(d.c_str());
                } else {
                    win_ok = false;
                }
            }

            /* Wave 21D: Batched Multi-Window (B_win=4) vs Serial Window 0-ULP/<1e-4 Parity + ABBA Speedup + NEON VAD + Timestamps */
            double batch4_err = 0.0, batch4_abba_x = 1.0, batch4_rtfx = 0.0;
            bool batch4_ok = true, vad_ok = true, ts_ok = true;
            {
                const uint32_t Bw = 4u, Tm = 256u, F = 80u, Se = 128u, De = 384u, He = 6u, Hde = 64u, FFe = 1536u, Le = 4u;
                auto mk_v = [](size_t n, float fr, float ph) {
                    std::vector<float> v(n);
                    for (size_t i = 0; i < n; ++i) v[i] = sinf((float)(i & 1023u) * fr + ph) * 0.14f;
                    return v;
                };
                uint64_t bwb = 0;
                AudioLin lc1 = ctx.make_lin(mk_v((size_t)De * F * 3u, 0.07f, 0.1f), nullptr, De, F * 3u, bwb);
                AudioLin lc2 = ctx.make_lin(mk_v((size_t)De * De * 3u, 0.05f, 0.2f), nullptr, De, De * 3u, bwb);
                std::vector<float> pos_v = mk_v((size_t)Se * De, 0.03f, 0.3f);
                id<MTLBuffer> b_epos = [ctx.dev newBufferWithBytes:pos_v.data() length:pos_v.size()*4 options:MTLResourceStorageModeShared];
                struct MiniEncL { AudioLin q, k, v, o, f1, f2; id<MTLBuffer> lw1, lb1, lw2, lb2; };
                std::vector<MiniEncL> mls(Le);
                std::vector<float> ones(De, 1.0f), zeros(De, 0.0f);
                for (uint32_t l = 0; l < Le; ++l) {
                    float ph = 0.25f * (float)(l + 1u);
                    mls[l].q  = ctx.make_lin(mk_v((size_t)De * De, 0.06f, ph + 0.1f), nullptr, De, De, bwb);
                    mls[l].k  = ctx.make_lin(mk_v((size_t)De * De, 0.08f, ph + 0.2f), nullptr, De, De, bwb);
                    mls[l].v  = ctx.make_lin(mk_v((size_t)De * De, 0.09f, ph + 0.3f), nullptr, De, De, bwb);
                    mls[l].o  = ctx.make_lin(mk_v((size_t)De * De, 0.04f, ph + 0.4f), nullptr, De, De, bwb);
                    mls[l].f1 = ctx.make_lin(mk_v((size_t)FFe * De, 0.03f, ph + 0.5f), nullptr, FFe, De, bwb);
                    mls[l].f2 = ctx.make_lin(mk_v((size_t)De * FFe, 0.05f, ph + 0.6f), nullptr, De, FFe, bwb);
                    mls[l].lw1 = [ctx.dev newBufferWithBytes:ones.data() length:De*4 options:MTLResourceStorageModeShared];
                    mls[l].lb1 = [ctx.dev newBufferWithBytes:zeros.data() length:De*4 options:MTLResourceStorageModeShared];
                    mls[l].lw2 = [ctx.dev newBufferWithBytes:ones.data() length:De*4 options:MTLResourceStorageModeShared];
                    mls[l].lb2 = [ctx.dev newBufferWithBytes:zeros.data() length:De*4 options:MTLResourceStorageModeShared];
                }
                std::vector<float> mel4((size_t)Bw * Tm * F);
                for (uint32_t b = 0; b < Bw; ++b)
                    for (size_t i = 0; i < (size_t)Tm * F; ++i)
                        mel4[(size_t)b * Tm * F + i] = sinf((float)i * (0.013f + 0.004f * (float)b) + (float)b) * 0.4f;

                id<MTLBuffer> bm4   = [ctx.dev newBufferWithBytes:mel4.data() length:mel4.size()*4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bcol  = [ctx.dev newBufferWithLength:(size_t)Bw * Tm * De * 3u * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bc1   = [ctx.dev newBufferWithLength:(size_t)Bw * Tm * De * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> benc  = [ctx.dev newBufferWithLength:(size_t)Bw * Se * De * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> ben   = [ctx.dev newBufferWithLength:(size_t)Bw * Se * De * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> beq   = [ctx.dev newBufferWithLength:(size_t)Bw * Se * De * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bek   = [ctx.dev newBufferWithLength:(size_t)Bw * Se * De * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bev   = [ctx.dev newBufferWithLength:(size_t)Bw * Se * De * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> batt  = [ctx.dev newBufferWithLength:(size_t)Bw * Se * De * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bff   = [ctx.dev newBufferWithLength:(size_t)Bw * Se * FFe * 4 options:MTLResourceStorageModeShared];

                auto run_serial4 = [&](std::vector<float>* out_save) -> double {
                    auto t0 = std::chrono::steady_clock::now();
                    for (uint32_t b = 0; b < Bw; ++b) {
                        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        size_t moff = (size_t)b * Tm * F * 4u;
                        struct { uint32_t ti, ci, to, K, s, pad; } c1p = { Tm, F, Tm, 3u, 1u, 1u };
                        [enc setComputePipelineState:ctx.p_im2c1d];
                        [enc setBuffer:bm4 offset:moff atIndex:0]; [enc setBuffer:bcol offset:0 atIndex:1]; [enc setBytes:&c1p length:sizeof(c1p) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(Tm * F * 3u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ctx.enc_lin(enc, lc1, bcol, 0, bc1, 0, Tm, 2u, 0.0f);
                        struct { uint32_t ti, ci, to, K, s, pad; } c2p = { Tm, De, Se, 3u, 2u, 1u };
                        [enc setComputePipelineState:ctx.p_im2c1d];
                        [enc setBuffer:bc1 offset:0 atIndex:0]; [enc setBuffer:bcol offset:0 atIndex:1]; [enc setBytes:&c2p length:sizeof(c2p) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(Se * De * 3u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ctx.enc_lin(enc, lc2, bcol, 0, benc, 0, Se, 2u, 0.0f);
                        uint32_t te = Se * De;
                        [enc setComputePipelineState:ctx.p_add];
                        [enc setBuffer:benc offset:0 atIndex:0]; [enc setBuffer:b_epos offset:0 atIndex:1]; [enc setBytes:&te length:4 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(te, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        for (uint32_t l = 0; l < Le; ++l) {
                            ctx.enc_ln(enc, benc, mls[l].lw1, mls[l].lb1, ben, Se, De);
                            ctx.enc_lin(enc, mls[l].q, ben, 0, beq, 0, Se);
                            ctx.enc_lin(enc, mls[l].k, ben, 0, bek, 0, Se);
                            ctx.enc_lin(enc, mls[l].v, ben, 0, bev, 0, Se);
                            struct { uint32_t Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp = { Se, Se, He, He, Hde, 1.0f / sqrtf((float)Hde), 0u, 0u };
                            [enc setComputePipelineState:ctx.p_flash64];
                            [enc setBuffer:beq offset:0 atIndex:0]; [enc setBuffer:bek offset:0 atIndex:1];
                            [enc setBuffer:bev offset:0 atIndex:2]; [enc setBuffer:batt offset:0 atIndex:3]; [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(He, (Se + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            ctx.enc_lin(enc, mls[l].o, batt, 0, benc, 0, Se, 0u, 1.0f);
                            ctx.enc_ln(enc, benc, mls[l].lw2, mls[l].lb2, ben, Se, De);
                            ctx.enc_lin(enc, mls[l].f1, ben, 0, bff, 0, Se, 2u, 0.0f);
                            ctx.enc_lin(enc, mls[l].f2, bff, 0, benc, 0, Se, 0u, 1.0f);
                        }
                        [enc endEncoding]; [cb commit];
                        if (!be_audio_wait_cb(cb, "selftest_serial4")) cb_ok = false;
                        if (out_save) {
                            const float* p = (const float*)[benc contents];
                            memcpy(out_save->data() + (size_t)b * Se * De, p, (size_t)Se * De * 4u);
                        }
                    }
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };

                auto run_batched4 = [&](std::vector<float>* out_save) -> double {
                    auto t0 = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    struct { uint32_t B, ti, ci, to, K, s, pad; } c1p = { Bw, Tm, F, Tm, 3u, 1u, 1u };
                    [enc setComputePipelineState:ctx.p_im2c1d_b];
                    [enc setBuffer:bm4 offset:0 atIndex:0]; [enc setBuffer:bcol offset:0 atIndex:1]; [enc setBytes:&c1p length:sizeof(c1p) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((size_t)Bw * Tm * F * 3u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.enc_lin(enc, lc1, bcol, 0, bc1, 0, Bw * Tm, 2u, 0.0f);
                    struct { uint32_t B, ti, ci, to, K, s, pad; } c2p = { Bw, Tm, De, Se, 3u, 2u, 1u };
                    [enc setComputePipelineState:ctx.p_im2c1d_b];
                    [enc setBuffer:bc1 offset:0 atIndex:0]; [enc setBuffer:bcol offset:0 atIndex:1]; [enc setBytes:&c2p length:sizeof(c2p) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((size_t)Bw * Se * De * 3u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ctx.enc_lin(enc, lc2, bcol, 0, benc, 0, Bw * Se, 2u, 0.0f);
                    struct { uint32_t B, S, D; } app = { Bw, Se, De };
                    [enc setComputePipelineState:ctx.p_add_pos_b];
                    [enc setBuffer:benc offset:0 atIndex:0]; [enc setBuffer:b_epos offset:0 atIndex:1]; [enc setBytes:&app length:sizeof(app) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((size_t)Bw * Se * De, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    for (uint32_t l = 0; l < Le; ++l) {
                        ctx.enc_ln(enc, benc, mls[l].lw1, mls[l].lb1, ben, Bw * Se, De);
                        ctx.enc_lin(enc, mls[l].q, ben, 0, beq, 0, Bw * Se);
                        ctx.enc_lin(enc, mls[l].k, ben, 0, bek, 0, Bw * Se);
                        ctx.enc_lin(enc, mls[l].v, ben, 0, bev, 0, Bw * Se);
                        struct { uint32_t B, Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp = { Bw, Se, Se, He, He, Hde, 1.0f / sqrtf((float)Hde), 0u, 0u };
                        [enc setComputePipelineState:ctx.p_flash64_b];
                        [enc setBuffer:beq offset:0 atIndex:0]; [enc setBuffer:bek offset:0 atIndex:1];
                        [enc setBuffer:bev offset:0 atIndex:2]; [enc setBuffer:batt offset:0 atIndex:3]; [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(He, (Se + 15u) / 16u, Bw) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        ctx.enc_lin(enc, mls[l].o, batt, 0, benc, 0, Bw * Se, 0u, 1.0f);
                        ctx.enc_ln(enc, benc, mls[l].lw2, mls[l].lb2, ben, Bw * Se, De);
                        ctx.enc_lin(enc, mls[l].f1, ben, 0, bff, 0, Bw * Se, 2u, 0.0f);
                        ctx.enc_lin(enc, mls[l].f2, bff, 0, benc, 0, Bw * Se, 0u, 1.0f);
                    }
                    [enc endEncoding]; [cb commit];
                    if (!be_audio_wait_cb(cb, "selftest_batched4")) cb_ok = false;
                    if (out_save) {
                        const float* p = (const float*)[benc contents];
                        memcpy(out_save->data(), p, (size_t)Bw * Se * De * 4u);
                    }
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };

                std::vector<float> out_s((size_t)Bw * Se * De), out_b((size_t)Bw * Se * De);
                (void)run_serial4(&out_s);
                (void)run_batched4(&out_b);
                for (size_t i = 0; i < out_s.size(); ++i) {
                    if (!std::isfinite(out_b[i])) batch4_ok = false;
                    batch4_err = std::max(batch4_err, fabs((double)out_s[i] - (double)out_b[i]));
                }

                /* Also verify Moonshine batched GN1 + Partial RoPE + SDPA and Parakeet batched RelPosSDPA + DwConv parity */
                {
                    const uint32_t Tm2 = 32u, Dm2 = 128u, Hm2 = 4u, Hdm2 = 32u, rotm = 28u;
                    std::vector<float> mx((size_t)Bw * Tm2 * Dm2), mw(Dm2, 1.1f), mb(Dm2, -0.05f);
                    for (size_t i = 0; i < mx.size(); ++i) mx[i] = sinf((float)i * 0.07f) * 0.8f;
                    id<MTLBuffer> bmx_s = [ctx.dev newBufferWithBytes:mx.data() length:mx.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bmx_b = [ctx.dev newBufferWithBytes:mx.data() length:mx.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bmw   = [ctx.dev newBufferWithBytes:mw.data() length:mw.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bmb   = [ctx.dev newBufferWithBytes:mb.data() length:mb.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bgst  = [ctx.dev newBufferWithLength:Bw * 16 options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> cbm = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> em = [cbm computeCommandEncoder];
                    for (uint32_t b = 0; b < Bw; ++b) {
                        size_t boff = (size_t)b * Tm2 * Dm2 * 4u;
                        struct { uint32_t T, D; float eps; } gp = { Tm2, Dm2, 1e-5f };
                        [em setComputePipelineState:ctx.p_gn1_st];
                        [em setBuffer:bmx_s offset:boff atIndex:0]; [em setBuffer:bgst offset:0 atIndex:1]; [em setBytes:&gp length:sizeof(gp) atIndex:2];
                        [em dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [em setComputePipelineState:ctx.p_gn1_ap];
                        [em setBuffer:bmx_s offset:boff atIndex:0]; [em setBuffer:bgst offset:0 atIndex:1];
                        [em setBuffer:bmw offset:0 atIndex:2]; [em setBuffer:bmb offset:0 atIndex:3]; [em setBytes:&gp length:sizeof(gp) atIndex:4];
                        [em dispatchThreads:MTLSizeMake(Tm2 * Dm2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        struct { uint32_t T, H, Hd, rd, off; float th; } rp = { Tm2, Hm2, Hdm2, rotm, 0u, 10000.0f };
                        [em setComputePipelineState:ctx.p_rope];
                        [em setBuffer:bmx_s offset:boff atIndex:0]; [em setBytes:&rp length:sizeof(rp) atIndex:1];
                        [em dispatchThreads:MTLSizeMake(rotm >> 1u, Hm2, Tm2) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
                    }
                    struct { uint32_t B, T, D; float eps; } gpb = { Bw, Tm2, Dm2, 1e-5f };
                    [em setComputePipelineState:ctx.p_gn1_st_b];
                    [em setBuffer:bmx_b offset:0 atIndex:0]; [em setBuffer:bgst offset:0 atIndex:1]; [em setBytes:&gpb length:sizeof(gpb) atIndex:2];
                    [em dispatchThreadgroups:MTLSizeMake(Bw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [em setComputePipelineState:ctx.p_gn1_ap_b];
                    [em setBuffer:bmx_b offset:0 atIndex:0]; [em setBuffer:bgst offset:0 atIndex:1];
                    [em setBuffer:bmw offset:0 atIndex:2]; [em setBuffer:bmb offset:0 atIndex:3]; [em setBytes:&gpb length:sizeof(gpb) atIndex:4];
                    [em dispatchThreads:MTLSizeMake((size_t)Bw * Tm2 * Dm2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    struct { uint32_t B, T, H, Hd, rd, off; float th; } rpb = { Bw, Tm2, Hm2, Hdm2, rotm, 0u, 10000.0f };
                    [em setComputePipelineState:ctx.p_rope_b];
                    [em setBuffer:bmx_b offset:0 atIndex:0]; [em setBytes:&rpb length:sizeof(rpb) atIndex:1];
                    [em dispatchThreads:MTLSizeMake(rotm >> 1u, Hm2, Bw * Tm2) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
                    [em endEncoding]; [cbm commit];
                    if (!be_audio_wait_cb(cbm, "selftest_moon_batch")) cb_ok = false;
                    const float* ps = (const float*)[bmx_s contents];
                    const float* pb = (const float*)[bmx_b contents];
                    for (size_t i = 0; i < mx.size(); ++i) batch4_err = std::max(batch4_err, fabs((double)ps[i] - (double)pb[i]));

                    /* Also verify Parakeet batched Conv2d(k3s2) + RelPosSDPA + DwConvBnSiLU + generic SDPA_batched vs serial! */
                    const uint32_t Tp = 16u, Wp = 16u, Cip = 4u, Cop = 8u, To_p = (Tp + 1u) / 2u, Wo_p = (Wp + 1u) / 2u;
                    std::vector<float> c2_in((size_t)Bw * Tp * Wp * Cip), c2_w((size_t)Cop * Cip * 9u), c2_b(Cop, 0.03f);
                    for (size_t i = 0; i < c2_in.size(); ++i) c2_in[i] = sinf((float)i * 0.09f) * 0.6f;
                    for (size_t i = 0; i < c2_w.size(); ++i) c2_w[i] = cosf((float)i * 0.11f) * 0.25f;
                    id<MTLBuffer> bc2i = [ctx.dev newBufferWithBytes:c2_in.data() length:c2_in.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bc2w = [ctx.dev newBufferWithBytes:c2_w.data() length:c2_w.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bc2b = [ctx.dev newBufferWithBytes:c2_b.data() length:c2_b.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bc2s = [ctx.dev newBufferWithLength:(size_t)Bw * To_p * Wo_p * Cop * 4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bc2o = [ctx.dev newBufferWithLength:(size_t)Bw * To_p * Wo_p * Cop * 4 options:MTLResourceStorageModeShared];

                    const uint32_t Tr = 16u, Hr = 4u, Hdr = 128u, Dr = Hr * Hdr, Trel = 2u * Tr - 1u, Kr = 9u;
                    std::vector<float> rq((size_t)Bw * Tr * Dr), rk((size_t)Bw * Tr * Dr), rv((size_t)Bw * Tr * Dr), rr((size_t)Trel * Dr);
                    std::vector<float> rbu(Dr, 0.05f), rbv(Dr, -0.04f), dww((size_t)Dr * Kr, 0.1f), bsc(Dr, 1.05f), bsh(Dr, -0.02f);
                    for (size_t i = 0; i < rq.size(); ++i) { rq[i] = sinf((float)i * 0.05f); rk[i] = cosf((float)i * 0.04f); rv[i] = sinf((float)i * 0.03f + 0.5f); }
                    for (size_t i = 0; i < rr.size(); ++i) rr[i] = cosf((float)i * 0.02f) * 0.5f;
                    id<MTLBuffer> brq  = [ctx.dev newBufferWithBytes:rq.data() length:rq.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> brk  = [ctx.dev newBufferWithBytes:rk.data() length:rk.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> brv  = [ctx.dev newBufferWithBytes:rv.data() length:rv.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> brr  = [ctx.dev newBufferWithBytes:rr.data() length:rr.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bbu  = [ctx.dev newBufferWithBytes:rbu.data() length:rbu.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bbv  = [ctx.dev newBufferWithBytes:rbv.data() length:rbv.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bdww = [ctx.dev newBufferWithBytes:dww.data() length:dww.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bbsc = [ctx.dev newBufferWithBytes:bsc.data() length:bsc.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bbsh = [ctx.dev newBufferWithBytes:bsh.data() length:bsh.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bros = [ctx.dev newBufferWithLength:rq.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> brob = [ctx.dev newBufferWithLength:rq.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bdws = [ctx.dev newBufferWithLength:rq.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bdwb = [ctx.dev newBufferWithLength:rq.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bsds = [ctx.dev newBufferWithLength:rq.size()*4 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bsdb = [ctx.dev newBufferWithLength:rq.size()*4 options:MTLResourceStorageModeShared];

                    id<MTLCommandBuffer> cbp = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> ep = [cbp computeCommandEncoder];
                    for (uint32_t b = 0; b < Bw; ++b) {
                        size_t c2io = (size_t)b * Tp * Wp * Cip * 4u, c2oo = (size_t)b * To_p * Wo_p * Cop * 4u;
                        struct { uint32_t ti, wi, ci, to, wo, co, dw, rl; } cp = { Tp, Wp, Cip, To_p, Wo_p, Cop, 0u, 1u };
                        [ep setComputePipelineState:ctx.p_c2d];
                        [ep setBuffer:bc2i offset:c2io atIndex:0]; [ep setBuffer:bc2w offset:0 atIndex:1];
                        [ep setBuffer:bc2b offset:0 atIndex:2]; [ep setBuffer:bc2s offset:c2oo atIndex:3]; [ep setBytes:&cp length:sizeof(cp) atIndex:4];
                        [ep dispatchThreads:MTLSizeMake(Cop, Wo_p, To_p) threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];

                        size_t roff = (size_t)b * Tr * Dr * 4u;
                        struct { uint32_t T, H, Hd; float sc; } rp = { Tr, Hr, Hdr, 1.0f / sqrtf((float)Hdr) };
                        [ep setComputePipelineState:ctx.p_relatt];
                        [ep setBuffer:brq offset:roff atIndex:0]; [ep setBuffer:brk offset:roff atIndex:1];
                        [ep setBuffer:brv offset:roff atIndex:2]; [ep setBuffer:brr offset:0 atIndex:3];
                        [ep setBuffer:bbu offset:0 atIndex:4]; [ep setBuffer:bbv offset:0 atIndex:5];
                        [ep setBuffer:bros offset:roff atIndex:6]; [ep setBytes:&rp length:sizeof(rp) atIndex:7];
                        [ep dispatchThreadgroups:MTLSizeMake(Hr, Tr, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        struct { uint32_t T, D, K; } dp = { Tr, Dr, Kr };
                        [ep setComputePipelineState:ctx.p_dwbn];
                        [ep setBuffer:brq offset:roff atIndex:0]; [ep setBuffer:bdww offset:0 atIndex:1];
                        [ep setBuffer:bbsc offset:0 atIndex:2]; [ep setBuffer:bbsh offset:0 atIndex:3];
                        [ep setBuffer:bdws offset:roff atIndex:4]; [ep setBytes:&dp length:sizeof(dp) atIndex:5];
                        [ep dispatchThreads:MTLSizeMake(Dr, Tr, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                        struct { uint32_t Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } sp = { Tr, Tr, Hr, Hr, Hdr, 1.0f / sqrtf((float)Hdr), 0u, 0u };
                        [ep setComputePipelineState:ctx.p_sdpa];
                        [ep setBuffer:brq offset:roff atIndex:0]; [ep setBuffer:brk offset:roff atIndex:1];
                        [ep setBuffer:brv offset:roff atIndex:2]; [ep setBuffer:bsds offset:roff atIndex:3]; [ep setBytes:&sp length:sizeof(sp) atIndex:4];
                        [ep dispatchThreadgroups:MTLSizeMake(Hr, Tr, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    {
                        struct { uint32_t B, ti, wi, ci, to, wo, co, dw, rl; } cpb = { Bw, Tp, Wp, Cip, To_p, Wo_p, Cop, 0u, 1u };
                        [ep setComputePipelineState:ctx.p_c2d_b];
                        [ep setBuffer:bc2i offset:0 atIndex:0]; [ep setBuffer:bc2w offset:0 atIndex:1];
                        [ep setBuffer:bc2b offset:0 atIndex:2]; [ep setBuffer:bc2o offset:0 atIndex:3]; [ep setBytes:&cpb length:sizeof(cpb) atIndex:4];
                        [ep dispatchThreads:MTLSizeMake(Cop, Wo_p, Bw * To_p) threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];

                        struct { uint32_t B, T, H, Hd; float sc; } rpb = { Bw, Tr, Hr, Hdr, 1.0f / sqrtf((float)Hdr) };
                        [ep setComputePipelineState:ctx.p_relatt_b];
                        [ep setBuffer:brq offset:0 atIndex:0]; [ep setBuffer:brk offset:0 atIndex:1];
                        [ep setBuffer:brv offset:0 atIndex:2]; [ep setBuffer:brr offset:0 atIndex:3];
                        [ep setBuffer:bbu offset:0 atIndex:4]; [ep setBuffer:bbv offset:0 atIndex:5];
                        [ep setBuffer:brob offset:0 atIndex:6]; [ep setBytes:&rpb length:sizeof(rpb) atIndex:7];
                        [ep dispatchThreadgroups:MTLSizeMake(Hr, Tr, Bw) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        struct { uint32_t B, T, D, K; } dpb = { Bw, Tr, Dr, Kr };
                        [ep setComputePipelineState:ctx.p_dwbn_b];
                        [ep setBuffer:brq offset:0 atIndex:0]; [ep setBuffer:bdww offset:0 atIndex:1];
                        [ep setBuffer:bbsc offset:0 atIndex:2]; [ep setBuffer:bbsh offset:0 atIndex:3];
                        [ep setBuffer:bdwb offset:0 atIndex:4]; [ep setBytes:&dpb length:sizeof(dpb) atIndex:5];
                        [ep dispatchThreads:MTLSizeMake(Dr, Bw * Tr, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                        struct { uint32_t B, Sq, Sk, Hq, Hkv, Hd; float sc; uint32_t cm, qoff; } spb = { Bw, Tr, Tr, Hr, Hr, Hdr, 1.0f / sqrtf((float)Hdr), 0u, 0u };
                        [ep setComputePipelineState:ctx.p_sdpa_b];
                        [ep setBuffer:brq offset:0 atIndex:0]; [ep setBuffer:brk offset:0 atIndex:1];
                        [ep setBuffer:brv offset:0 atIndex:2]; [ep setBuffer:bsdb offset:0 atIndex:3]; [ep setBytes:&spb length:sizeof(spb) atIndex:4];
                        [ep dispatchThreadgroups:MTLSizeMake(Hr, Tr, Bw) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [ep endEncoding]; [cbp commit];
                    if (!be_audio_wait_cb(cbp, "selftest_para_batch")) cb_ok = false;
                    const float *p_c2s = (const float*)[bc2s contents], *p_c2b = (const float*)[bc2o contents];
                    for (size_t i = 0; i < (size_t)Bw * To_p * Wo_p * Cop; ++i) batch4_err = std::max(batch4_err, fabs((double)p_c2s[i] - (double)p_c2b[i]));
                    const float *p_ros = (const float*)[bros contents], *p_rob = (const float*)[brob contents];
                    const float *p_dws = (const float*)[bdws contents], *p_dwb = (const float*)[bdwb contents];
                    const float *p_sds = (const float*)[bsds contents], *p_sdb = (const float*)[bsdb contents];
                    for (size_t i = 0; i < rq.size(); ++i) {
                        batch4_err = std::max(batch4_err, fabs((double)p_ros[i] - (double)p_rob[i]));
                        batch4_err = std::max(batch4_err, fabs((double)p_dws[i] - (double)p_dwb[i]));
                        batch4_err = std::max(batch4_err, fabs((double)p_sds[i] - (double)p_sdb[i]));
                    }
                }

                /* Palindromic ABBA Speedup Benchmark: 4x serial encoder CBs vs 1 batched (B_win=4) encoder CB */
                std::vector<double> ser_ms, bat_ms;
                for (int rd = 0; rd < 3; ++rd) {
                    ser_ms.push_back(run_serial4(nullptr));  /* A */
                    bat_ms.push_back(run_batched4(nullptr)); /* B */
                    bat_ms.push_back(run_batched4(nullptr)); /* B */
                    ser_ms.push_back(run_serial4(nullptr));  /* A */
                }
                std::sort(ser_ms.begin(), ser_ms.end());
                std::sort(bat_ms.begin(), bat_ms.end());
                double med_ser = ser_ms[ser_ms.size() / 2];
                double med_bat = bat_ms[bat_ms.size() / 2];
                batch4_abba_x = (med_bat > 0.0) ? (med_ser / med_bat) : 1.0;
                /* 4 windows * 2.56s (Tm=256 frames @ 10 ms/frame) = 10.24s audio encoded in med_bat ms */
                batch4_rtfx = (med_bat > 0.0) ? (10240.0 / med_bat) : 0.0;
                if (!(batch4_err < 1e-4) || !(batch4_abba_x > 1.05)) batch4_ok = false;

                /* NEON Energy + Spectral-Flatness VAD Silence-Skip & Global Timestamp Offset Test */
                const size_t sr = 16000u;
                std::vector<float> vad_pcm(10u * sr, 0.0f);
                /* Speech island 0: [0.0s .. 1.5s] harmonic speech-like signal (low SFM, high energy) */
                for (size_t i = 0u; i < (size_t)(1.5 * sr); ++i) {
                    double t = (double)i / (double)sr;
                    vad_pcm[i] = (float)(0.25 * sin(2.0 * M_PI * 440.0 * t) + 0.15 * sin(2.0 * M_PI * 880.0 * t));
                }
                /* Gap 0: [1.5s .. 5.5s] = 4.0s pure silence (>2.0s -> MUST be skipped!) */
                /* Speech island 1: [5.5s .. 7.0s] harmonic speech-like signal */
                for (size_t i = (size_t)(5.5 * sr); i < (size_t)(7.0 * sr); ++i) {
                    double t = (double)i / (double)sr;
                    vad_pcm[i] = (float)(0.22 * sin(2.0 * M_PI * 300.0 * t) + 0.14 * sin(2.0 * M_PI * 600.0 * t) + 0.10 * sin(2.0 * M_PI * 1200.0 * t));
                }
                /* Gap 1: [7.0s .. 10.0s] = 3.0s broadband white noise (high SFM > 0.65, low-mid RMS ~ 0.018 -> MUST be skipped!) */
                uint32_t lcg = 0x12345678u;
                for (size_t i = (size_t)(7.0 * sr); i < 10u * sr; ++i) {
                    lcg = lcg * 1664525u + 1013904223u;
                    float u = ((float)(lcg >> 8u) / 16777216.0f) * 2.0f - 1.0f;
                    vad_pcm[i] = u * 0.03f; /* RMS ~ 0.017 > energy_thresh(0.008), rejected by high SFM! */
                }
                uint64_t skip_ms = 0u;
                auto vad_wins = be_vad_plan_windows(vad_pcm, 480000u, 448000u, 2000u, &skip_ms);
                if (vad_wins.size() != 2u || skip_ms < 5000u ||
                    vad_wins[0].t_start_ms > 100u || vad_wins[0].t_end_ms < 1400u || vad_wins[0].t_end_ms > 1900u ||
                    vad_wins[1].t_start_ms < 5200u || vad_wins[1].t_start_ms > 5600u ||
                    vad_wins[1].t_end_ms < 6900u || vad_wins[1].t_end_ms > 7400u) {
                    vad_ok = false;
                }
                /* Pure silence buffer (>2s) must yield 0 active windows */
                std::vector<float> pure_sil(4u * sr, 0.0f);
                uint64_t sil_skip = 0u;
                auto sil_wins = be_vad_plan_windows(pure_sil, 480000u, 448000u, 2000u, &sil_skip);
                if (!sil_wins.empty() || sil_skip != 4000u) vad_ok = false;

                /* Structured JSON & TSV Timestamp Emission Check */
                std::vector<AudioSegmentTimestamp> test_segs;
                test_segs.push_back(be_audio_build_segment_ts("Hello world", vad_wins.size() > 0 ? vad_wins[0].t_start_ms : 0u, vad_wins.size() > 0 ? vad_wins[0].t_end_ms : 1500u));
                test_segs.push_back(be_audio_build_segment_ts("Second island test", vad_wins.size() > 1 ? vad_wins[1].t_start_ms : 5500u, vad_wins.size() > 1 ? vad_wins[1].t_end_ms : 7000u));
                std::string j_ts = be_audio_format_timestamps_json(test_segs);
                std::string t_ts = be_audio_format_timestamps_tsv(test_segs);
                if (j_ts.find("\"segments\":[") == std::string::npos ||
                    j_ts.find("\"word\":\"Hello\"") == std::string::npos ||
                    j_ts.find("\"start_ms\":") == std::string::npos ||
                    t_ts.find("SEG\t") == std::string::npos ||
                    t_ts.find("WORD\t") == std::string::npos ||
                    test_segs[1].words.size() != 3u ||
                    test_segs[1].words[0].start_ms < 5200u ||
                    test_segs[1].words[2].end_ms != test_segs[1].end_ms) {
                    ts_ok = false;
                }
            }

            double lim_m = (qm == AQ_Q4) ? 0.18 : ((qm == AQ_INT8) ? 2e-2 : 5e-3);
            double lim_v = (qm == AQ_Q4) ? 0.35 : ((qm == AQ_INT8) ? 2e-2 : 5e-3);
            double lim_o = (qm == AQ_Q4) ? 1e-2 : ((qm == AQ_INT8) ? 1e-3 : 5e-4);
            bool ok = (cb_ok && gemm_err < lim_m && gemv_err < lim_v && moon_gemm_err < lim_m * 1.5 &&
                       moon_gemv_err < lim_v * 1.5 && outlier_err < lim_o && flash64_err < 3e-3 &&
                       flash52_err < 1e-4 && flash52_causal_err < 3e-3 && sdpa_dec_err < 1e-5 &&
                       win_ok && pcm_ok && pcm_err < 1e-4 && batch4_ok && vad_ok && ts_ok);
            printf("METAL_AUDIO_SELFTEST nax=%d q=%s gemm_err=%.3e gemv_gelu_err=%.3e moon_gemm_err=%.3e moon_gemv_err=%.3e "
                   "outlier_err=%.3e flash64_err=%.3e flash52_err=%.3e flash52_causal_err=%.3e sdpa_dec_err=%.3e win_ok=%d pcm_multich_err=%.3e pcm_ok=%d "
                   "batch4_err=%.3e batch4_abba_x=%.2fx batch4_rtfx=%.0fx batch4_ok=%d vad_ok=%d ts_ok=%d PASS=%d\n",
                   ctx.has_nax ? 1 : 0, audio_quant_name(ctx.qmode),
                   gemm_err, gemv_err, moon_gemm_err, moon_gemv_err, outlier_err, flash64_err, flash52_err, flash52_causal_err, sdpa_dec_err,
                   win_ok ? 1 : 0, pcm_err, pcm_ok ? 1 : 0,
                   batch4_err, batch4_abba_x, batch4_rtfx, batch4_ok ? 1 : 0, vad_ok ? 1 : 0, ts_ok ? 1 : 0, ok ? 1 : 0);
            return ok ? 0 : 1;
        }

        if (arch == "auto") {
            std::string cfg = read_file_str(model_dir + "/config.json");
            std::string mt = json_str(cfg, "model_type", "");
            if (mt == "whisper") arch = "whisper";
            else if (mt == "moonshine") arch = "moonshine";
            else arch = "parakeet";
        }
        if (arch == "parakeet")  return run_parakeet(ctx, model_dir, wav_path, run_opts);
        if (arch == "whisper")   return run_whisper(ctx, model_dir, wav_path, run_opts);
        if (arch == "moonshine") return run_moonshine(ctx, model_dir, wav_path, run_opts);
        fprintf(stderr, "Unknown --arch %s\n", arch.c_str());
        return 2;
    }
}

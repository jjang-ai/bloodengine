/*
 * metal_tts.mm — Native Apple Silicon Metal Kokoro-82M 24 kHz Neural TTS Engine
 *                (100% GPU-Resident ALBERT + AdaINResBlk1d + ISTFTNet Vocoder + AMX BiLSTM).
 *
 * Supports:
 *   - mlx-community/Kokoro-82M-bf16 (kokoro-v1_0.safetensors + voices/<name>.safetensors)
 *   - hexgrad/Kokoro-82M (safetensors + voices/<name>.safetensors)
 *   - Built-in zero-dependency multi-lang G2P (EN/KO/JA-Kana/ZH-Pinyin/ES/FR/DE) + direct IPA (/.../) + weighted voice blending ("af_heart:0.6,af_bella:0.4")
 *   - 24 kHz mono PCM16 WAV file output (--out <file.wav>)
 *   - Apple M5+ Metal 4.0 NAX (58 TFLOPS FP16) + Apple M1-M4 Metal 3.2 simdgroup_half8x8
 *
 * Build on macOS:
 *   clang++ -std=c++20 -O2 -fobjc-arc -Wall -Wextra -Werror -Inative/common \
 *     -framework Metal -framework Foundation -framework Accelerate \
 *     native/metal/metal_tts.mm -o /tmp/be_metal_tts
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

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <functional>
#include <sstream>
#include <sys/resource.h>
#include <unistd.h>
#include <string>
#include <unordered_map>
#include <vector>

/* ============================================================================
 * 1. Metal 3.2 Universal Kokoro-82M GPU Kernels (M1 -> M5, 0 B alloca)
 * ============================================================================ */
static const char* kMetalTtsMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float tts_gelu(float x) {
    float a = fabs(x * 0.7071067811865475f);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float p = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    float e = (x < 0.0f ? -1.0f : 1.0f) * (1.0f - p * metal::precise::exp(-a * a));
    return 0.5f * x * (1.0f + e);
}

/* ---------- 32x32 Metal 3.2 simdgroup_half8x8 GEMM (5.0 KiB aliased GOLD TG SRAM, 0 BC, 0 B alloca) ---------- */
struct TtsLinP { uint M; uint N; uint K; uint has_bias; uint act; float res_scale; };
kernel void be_tts_linear_f16_sg(
    device const half *w [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant TtsLinP &p [[buffer(4)]],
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

    uint sg_r = (sg >> 1u) * 16u, sg_c = (sg & 1u) * 16u;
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
            if (p.act == 1u) s = tts_gelu(s);
            if (p.res_scale > 0.0f) y[ulong(gm) * p.N + gn] += p.res_scale * s;
            else y[ulong(gm) * p.N + gn] = s;
        }
    }
}

/* ---------- LayerNorm + Optional Pre-Add Residual + Optional LeakyReLU ---------- */
struct TtsLnP { uint M; uint D; float eps; uint add_res; float leaky; };
kernel void be_tts_layernorm(
    device const float *x [[buffer(0)]],
    device const float *res [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *b [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant TtsLnP &p [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sm0[8], sm1[8];
    device const float *xm = x + ulong(m) * p.D;
    device const float *rm = res + ulong(m) * p.D;
    device float *ym = y + ulong(m) * p.D;
    float s1 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) s1 += xm[i] + ((p.add_res != 0u) ? rm[i] : 0.0f);
    s1 = simd_sum(s1);
    if (lane == 0u) sm0[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
        if (lane == 0u) sm0[0] = tot / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm0[0], s2 = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float d = (xm[i] + ((p.add_res != 0u) ? rm[i] : 0.0f)) - mean;
        s2 = fma(d, d, s2);
    }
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
        float v = xm[i] + ((p.add_res != 0u) ? rm[i] : 0.0f);
        float o = fma((v - mean) * inv, w[i], b[i]);
        if (p.leaky > 0.0f && o < 0.0f) o *= p.leaky;
        ym[i] = o;
    }
}

/* ---------- ALBERT Bidirectional SDPA (Hd <= 128) ---------- */
struct TtsSdpaP { uint S; uint H; uint Hd; float scale; };
kernel void be_tts_sdpa(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant TtsSdpaP &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tq = tgid.y;
    if (h >= p.H || tq >= p.S) return;
    uint D = p.H * p.Hd;
    device const float *qh = q + ulong(tq) * D + h * p.Hd;
    float q0 = (lane        < p.Hd) ? qh[lane]       : 0.0f;
    float q1 = (lane + 32u  < p.Hd) ? qh[lane + 32u] : 0.0f;
    float q2 = (lane + 64u  < p.Hd) ? qh[lane + 64u] : 0.0f;
    float q3 = (lane + 96u  < p.Hd) ? qh[lane + 96u] : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -INFINITY, l_sum = 0.0f;
    for (uint tk = 0u; tk < p.S; ++tk) {
        device const float *kh = k + ulong(tk) * D + h * p.Hd;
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
        device const float *vh = v + ulong(tk) * D + h * p.Hd;
        if (lane        < p.Hd) a0 = fma(a0, alpha, beta * vh[lane]);
        if (lane + 32u  < p.Hd) a1 = fma(a1, alpha, beta * vh[lane + 32u]);
        if (lane + 64u  < p.Hd) a2 = fma(a2, alpha, beta * vh[lane + 64u]);
        if (lane + 96u  < p.Hd) a3 = fma(a3, alpha, beta * vh[lane + 96u]);
        m_max = m_new;
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *oh = out + ulong(tq) * D + h * p.Hd;
    if (lane        < p.Hd) oh[lane]       = a0 * inv;
    if (lane + 32u  < p.Hd) oh[lane + 32u] = a1 * inv;
    if (lane + 64u  < p.Hd) oh[lane + 64u] = a2 * inv;
    if (lane + 96u  < p.Hd) oh[lane + 96u] = a3 * inv;
}

/* ---------- GPU AdaIN1d (InstanceNorm1d over Time) + Fused LeakyReLU or Snake1D ---------- */
struct TtsAdainP { uint T; uint C; uint gb_off; uint act_mode; /* 0=none, 1=leaky, 2=snake1d */ float slope; };
kernel void be_tts_adain1d_act(
    device const float *x [[buffer(0)]],
    device const float *gb [[buffer(1)]],    /* packed [gamma[C], beta[C]] at gb_off */
    device const float *alpha [[buffer(2)]], /* Snake1D alpha[C] (when act_mode==2) */
    device float *out [[buffer(3)]],
    constant TtsAdainP &p [[buffer(4)]],
    uint ch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (ch >= p.C) return;
    threadgroup float sm0[8], sm1[8];
    float s1 = 0.0f;
    for (uint t = tid; t < p.T; t += 256u) s1 += x[ulong(t) * p.C + ch];
    s1 = simd_sum(s1);
    if (lane == 0u) sm0[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm0[lane] : 0.0f);
        if (lane == 0u) sm0[0] = tot / float(max(p.T, 1u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm0[0], s2 = 0.0f;
    for (uint t = tid; t < p.T; t += 256u) {
        float d = x[ulong(t) * p.C + ch] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    if (lane == 0u) sm1[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sm1[lane] : 0.0f);
        if (lane == 0u) sm1[0] = rsqrt(tot / float(max(p.T, 1u)) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm1[0];
    float g = 1.0f + gb[p.gb_off + ch];
    float b = gb[p.gb_off + p.C + ch];
    float al = (p.act_mode == 2u) ? alpha[ch] : 1.0f;
    float inv_al = (p.act_mode == 2u && fabs(al) > 1e-12f) ? (1.0f / al) : 0.0f;
    for (uint t = tid; t < p.T; t += 256u) {
        float v = fma((x[ulong(t) * p.C + ch] - mean) * inv, g, b);
        if (p.act_mode == 1u) {
            if (v < 0.0f) v *= p.slope;
        } else if (p.act_mode == 2u) {
            float sn = sin(al * v);
            v += inv_al * (sn * sn);
        }
        out[ulong(t) * p.C + ch] = v;
    }
}

/* ---------- Generic Dilated 1D Im2Col ([T_in, C_in] -> [T_out, C_in * K]) ---------- */
struct TtsIm2ColP { uint T_in; uint C_in; uint T_out; uint K; uint stride; uint pad; uint dil; };
kernel void be_tts_im2col_1d(
    device const float *inp [[buffer(0)]],
    device float *col [[buffer(1)]],
    constant TtsIm2ColP &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint ck = p.C_in * p.K;
    uint tot = p.T_out * ck;
    if (idx >= tot) return;
    uint to = idx / ck;
    uint rem = idx - to * ck;
    uint ci = rem / p.K;
    uint kk = rem - ci * p.K;
    int ti = int(to * p.stride + kk * p.dil) - int(p.pad);
    col[idx] = (ti >= 0 && uint(ti) < p.T_in) ? inp[ulong(ti) * p.C_in + ci] : 0.0f;
}

/* ---------- Lock-Free GPU ConvTranspose1d Col2Im Gather ([T_in, C_out*K] -> [T_out, C_out]) ---------- */
struct TtsCol2ImP { uint T_in; uint T_out; uint C_out; uint K; uint stride; uint pad; };
kernel void be_tts_col2im_t1d(
    device const float *y_col [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant TtsCol2ImP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.T_out * p.C_out;
    if (idx >= tot) return;
    uint to = idx / p.C_out, co = idx - to * p.C_out;
    int pos = int(to) + int(p.pad);
    float acc = bias[co];
    uint cols = p.C_out * p.K;
    /* Find all (ti, k) such that ti * stride + k == pos */
    int ti_min = max(0, (pos - int(p.K) + 1 + int(p.stride) - 1) / int(p.stride));
    int ti_max = min(int(p.T_in) - 1, pos / int(p.stride));
    for (int ti = ti_min; ti <= ti_max; ++ti) {
        int k = pos - ti * int(p.stride);
        if (k >= 0 && uint(k) < p.K) {
            acc += y_col[ulong(ti) * cols + ulong(co) * p.K + uint(k)];
        }
    }
    out[idx] = acc;
}

/* ---------- GPU Depthwise ConvTranspose1d (stride=2, pad=K/2, [T_in, C] -> [2*T_in, C]) ---------- */
struct TtsDwT1dP { uint T_in; uint T_out; uint C; uint K; uint pad; };
kernel void be_tts_dw_conv_t1d(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant TtsDwT1dP &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    uint tot = p.T_out * p.C;
    if (idx >= tot) return;
    uint to = idx / p.C, ch = idx - to * p.C;
    int pos = int(to) + int(p.pad);
    float acc = b[ch];
    for (uint k = 0u; k < p.K; ++k) {
        int rem = pos - int(k);
        if (rem >= 0 && (rem & 1) == 0) {
            uint ti = uint(rem >> 1);
            if (ti < p.T_in) acc = fma(x[ulong(ti) * p.C + ch], w[ulong(ch) * p.K + k], acc);
        }
    }
    out[idx] = acc;
}

/* ---------- Kokoro GPU Utility Kernel (LeakyReLU, ResAddScale, Up2x, ReflectPad1, ExpSin, Add) ---------- */
struct TtsUtilP { uint N; uint D; uint mode; float scale; };
kernel void be_tts_util(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant TtsUtilP &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.N) return;
    if (p.mode == 0u) { /* LeakyReLU */
        float v = a[idx]; out[idx] = (v < 0.0f) ? (v * p.scale) : v;
    } else if (p.mode == 1u) { /* (a + b) * scale */
        out[idx] = (a[idx] + b[idx]) * p.scale;
    } else if (p.mode == 2u) { /* Nearest-neighbor 2x time upsample: [T, D] -> [2*T, D] */
        uint t2 = idx / p.D, d = idx - t2 * p.D;
        out[idx] = a[ulong(t2 >> 1u) * p.D + d];
    } else if (p.mode == 3u) { /* ReflectionPad1d((1, 0)): prepend row 1 before row 0 */
        uint t = idx / p.D, d = idx - t * p.D;
        uint src_t = (t == 0u) ? 1u : (t - 1u);
        out[idx] = a[ulong(src_t) * p.D + d];
    } else if (p.mode == 4u) { /* ISTFTNet post: [0..D-1]=exp(clamp(x,-20,20)), [D..2D-1]=sin(x) */
        uint row = idx / (2u * p.D), c = idx - row * (2u * p.D);
        float v = a[idx];
        out[idx] = (c < p.D) ? metal::precise::exp(clamp(v, -20.0f, 20.0f)) : sin(v);
    } else if (p.mode == 5u) { /* a + b * scale */
        out[idx] = fma(b[idx], p.scale, a[idx]);
    }
}

/* ---------- GPU 20-pt Centered Forward STFT (Harmonic Source -> [T_stft, 22]) ---------- */
struct TtsStftP { uint N; uint T_stft; uint n_fft; uint hop; uint n_bins; uint apply_post; };
kernel void be_tts_stft_cat(
    device const float *sig [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant TtsStftP &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint k = gid.x, f = gid.y;
    if (k >= p.n_bins || f >= p.T_stft) return;
    int pad = int(p.n_fft >> 1u);
    int n_i = int(p.N);
    float re = 0.0f, im = 0.0f;
    float inv_nfft = 1.0f / float(p.n_fft);
    for (uint i = 0u; i < p.n_fft; ++i) {
        int at = int(f * p.hop + i) - pad;
        int idx = (at < 0) ? min(-at, max(n_i - 1, 0))
                : ((at >= n_i) ? max(0, min(2 * n_i - 2 - at, n_i - 1)) : at);
        float w = 0.5f - 0.5f * cos(6.28318530718f * float(i) * inv_nfft);
        float v = sig[idx] * w;
        float ang = 6.28318530718f * float(k * i) * inv_nfft;
        re = fma(v, cos(ang), re);
        im = fma(-v, sin(ang), im);
    }
    ulong dst = ulong(f) * (2u * p.n_bins);
    out[dst + k]            = sqrt(fma(re, re, im * im));
    out[dst + p.n_bins + k] = atan2(im, re);
}

/* ---------- GPU-Fused Exp/Sin + Threadgroup-Tiled iSTFT + Hann Overlap-Add ([T_stft, 22] -> [N_out] 24kHz PCM) ---------- */
/* 6,240 B TG SRAM (sh_re[60][13] + sh_im[60][13] <= 8,192 B GOLD 4 TG/c, stride 13 coprime to 32 -> 0 BC, 0 B alloca) */
kernel void be_tts_istft_ola(
    device const float *sp [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant TtsStftP &p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint s0 = tgid * 256u;
    if (s0 >= p.N) return;
    int pad = int(p.n_fft >> 1u);
    int pos_lo = int(s0) + pad;
    int pos_hi = int(min(s0 + 255u, p.N - 1u)) + pad;
    int f_lo = max(0, (pos_lo - int(p.n_fft) + 1 + int(p.hop) - 1) / int(p.hop));
    int f_hi = min(int(p.T_stft) - 1, pos_hi / int(p.hop));
    uint num_f = (f_hi >= f_lo) ? uint(f_hi - f_lo + 1) : 0u;
    bool use_smem = (p.n_bins <= 12u && num_f > 0u && num_f <= 60u);

    threadgroup float sh_re[60][13];
    threadgroup float sh_im[60][13];
    if (use_smem) {
        uint total_load = num_f * p.n_bins;
        for (uint idx = tid; idx < total_load; idx += 256u) {
            uint lf = idx / p.n_bins;
            uint k = idx - lf * p.n_bins;
            uint f = uint(f_lo) + lf;
            device const float *row = sp + ulong(f) * (2u * p.n_bins);
            float raw_m = row[k];
            float raw_p = row[p.n_bins + k];
            float mag = (p.apply_post != 0u) ? metal::precise::exp(clamp(raw_m, -20.0f, 20.0f)) : raw_m;
            float ph  = (p.apply_post != 0u) ? sin(raw_p) : raw_p;
            sh_re[lf][k] = mag * cos(ph);
            sh_im[lf][k] = mag * sin(ph);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint s = s0 + tid;
    if (s >= p.N) return;
    int pos = int(s) + pad;
    float inv_nfft = 1.0f / float(p.n_fft);
    int f_min = max(0, (pos - int(p.n_fft) + 1 + int(p.hop) - 1) / int(p.hop));
    int f_max = min(int(p.T_stft) - 1, pos / int(p.hop));
    float y_acc = 0.0f, w_acc = 0.0f;
    uint up = ((p.n_fft & 1u) == 0u) ? (p.n_bins - 1u) : p.n_bins;

    if (use_smem) {
        for (int f = f_min; f <= f_max; ++f) {
            uint n = uint(pos - f * int(p.hop));
            if (n >= p.n_fft) continue;
            uint lf = uint(f - f_lo);
            float sm = sh_re[lf][0];
            if ((p.n_fft & 1u) == 0u) {
                float nyq = sh_re[lf][p.n_bins - 1u];
                sm += ((n & 1u) ? -nyq : nyq);
            }
            float ang1 = 6.28318530718f * float(n) * inv_nfft;
            float c1 = cos(ang1), s1 = sin(ang1);
            float ck = c1, sk = s1;
            for (uint k = 1u; k < up; ++k) {
                sm = fma(2.0f, fma(sh_re[lf][k], ck, -sh_im[lf][k] * sk), sm);
                float nc = fma(ck, c1, -sk * s1);
                float ns = fma(sk, c1,  ck * s1);
                ck = nc; sk = ns;
            }
            float w = 0.5f - 0.5f * c1;
            y_acc = fma(sm * inv_nfft, w, y_acc);
            w_acc = fma(w, w, w_acc);
        }
    } else {
        for (int f = f_min; f <= f_max; ++f) {
            uint n = uint(pos - f * int(p.hop));
            if (n >= p.n_fft) continue;
            device const float *row = sp + ulong(f) * (2u * p.n_bins);
            float m0 = (p.apply_post != 0u) ? metal::precise::exp(clamp(row[0], -20.0f, 20.0f)) : row[0];
            float p0 = (p.apply_post != 0u) ? sin(row[p.n_bins]) : row[p.n_bins];
            float sm = m0 * cos(p0);
            if ((p.n_fft & 1u) == 0u) {
                float mn = (p.apply_post != 0u) ? metal::precise::exp(clamp(row[p.n_bins - 1u], -20.0f, 20.0f)) : row[p.n_bins - 1u];
                float pn = (p.apply_post != 0u) ? sin(row[2u * p.n_bins - 1u]) : row[2u * p.n_bins - 1u];
                float nyq = mn * cos(pn);
                sm += ((n & 1u) ? -nyq : nyq);
            }
            float ang1 = 6.28318530718f * float(n) * inv_nfft;
            float c1 = cos(ang1), s1 = sin(ang1);
            float ck = c1, sk = s1;
            for (uint k = 1u; k < up; ++k) {
                float raw_m = row[k], raw_p = row[p.n_bins + k];
                float mag = (p.apply_post != 0u) ? metal::precise::exp(clamp(raw_m, -20.0f, 20.0f)) : raw_m;
                float ph  = (p.apply_post != 0u) ? sin(raw_p) : raw_p;
                float cph = cos(ph), sph = sin(ph);
                sm = fma(2.0f * mag, fma(cph, ck, -sph * sk), sm);
                float nc = fma(ck, c1, -sk * s1);
                float ns = fma(sk, c1,  ck * s1);
                ck = nc; sk = ns;
            }
            float w = 0.5f - 0.5f * c1;
            y_acc = fma(sm * inv_nfft, w, y_acc);
            w_acc = fma(w, w, w_acc);
        }
    }
    out[s] = (w_acc > 1e-8f) ? (y_acc / w_acc) : 0.0f;
}

/* ---------- GPU Parallel Harmonic SineGen + Linear Merge + Tanh ---------- */
struct TtsSineP { uint f0_len; uint n_samp; uint up_scale; uint hdim; float bias; };
kernel void be_tts_sinegen(
    device const float *f0 [[buffer(0)]],
    device const float *ph_low [[buffer(1)]],
    device const float *lin_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant TtsSineP &p [[buffer(4)]],
    uint s [[thread_position_in_grid]])
{
    if (s >= p.n_samp) return;
    float f0v = f0[s / p.up_scale];
    float uv = (f0v > 10.0f) ? 1.0f : 0.0f;
    float namp = uv * 0.003f + (1.0f - uv) * (0.1f / 3.0f);
    float sr_r = float(p.f0_len) / float(max(p.n_samp, 1u));
    float pos = clamp((float(s) + 0.5f) * sr_r - 0.5f, 0.0f, float(max(p.f0_len, 1u) - 1u));
    uint i0 = uint(floor(pos));
    uint i1 = min(i0 + 1u, max(p.f0_len, 1u) - 1u);
    float fr = pos - float(i0);
    float acc = p.bias;
    for (uint h = 0u; h < p.hdim; ++h) {
        float ph = mix(ph_low[ulong(i0) * p.hdim + h], ph_low[ulong(i1) * p.hdim + h], fr);
        /* Fast deterministic stateless Box-Muller noise per (s, h) */
        uint seed = (s * 747796405u + h * 2891336453u + 277803737u);
        uint z1 = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
        z1 = (z1 >> 22u) ^ z1;
        uint z2 = z1 * 747796405u + 2891336453u;
        z2 = ((z2 >> ((z2 >> 28u) + 4u)) ^ z2) * 277803737u;
        z2 = (z2 >> 22u) ^ z2;
        float u1 = max(float(z1) * (1.0f / 4294967296.0f), 1e-6f);
        float u2 = float(z2) * (1.0f / 4294967296.0f);
        float g = sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
        float val = sin(ph) * 0.1f * uv + g * namp;
        acc = fma(val, lin_w[h], acc);
    }
    out[s] = metal::precise::tanh(clamp(acc, -15.0f, 15.0f));
}

/* ---------- GPU Row Concatenation (up to 4 channel groups) ---------- */
struct TtsCatP { uint rows; uint c0; uint c1; uint c2; uint c3; uint tot; };
kernel void be_tts_concat4(
    device const float *b0 [[buffer(0)]],
    device const float *b1 [[buffer(1)]],
    device const float *b2 [[buffer(2)]],
    device const float *b3 [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant TtsCatP &p [[buffer(5)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.rows * p.tot) return;
    uint r = idx / p.tot, c = idx - r * p.tot;
    float v = 0.0f;
    if (c < p.c0) v = b0[ulong(r) * p.c0 + c];
    else if (c < p.c0 + p.c1) v = b1[ulong(r) * p.c1 + (c - p.c0)];
    else if (c < p.c0 + p.c1 + p.c2) v = b2[ulong(r) * p.c2 + (c - p.c0 - p.c1)];
    else v = b3[ulong(r) * p.c3 + (c - p.c0 - p.c1 - p.c2)];
    out[idx] = v;
}
/* ---------- GPU Streaming Overlap-Add Hann Crossfade (80 ms / 1920-sample Chunk Stitch) ---------- */
struct TtsXfadeP { uint n_ov; };
kernel void be_tts_stream_xfade(
    device const float *prev_tail [[buffer(0)]],
    device const float *cur_head [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant TtsXfadeP &p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n_ov || p.n_ov == 0u) return;
    float w = 0.5f * (1.0f - cos(3.14159265359f * (float(i) + 0.5f) / float(p.n_ov)));
    out[i] = fma(prev_tail[i], 1.0f - w, cur_head[i] * w);
}
)MSL";

/* ============================================================================
 * 2. Metal 4.0 M5 NAX 58 TFLOPS FP16 Kernel for Kokoro-82M
 * ============================================================================ */
static const char* kMetalTtsNaxMSL = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float nax_gelu(float x) {
    float a = fabs(x * 0.7071067811865475f);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float p = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    float e = (x < 0.0f ? -1.0f : 1.0f) * (1.0f - p * metal::precise::exp(-a * a));
    return 0.5f * x * (1.0f + e);
}

kernel void be_tts_nax_f32_to_f16(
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

struct TtsNaxLinP { uint M; uint N; uint K; uint has_bias; uint act; float res_scale; };
kernel void be_tts_nax_f16_64x128(
    device half *A [[buffer(0)]],
    device half *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant TtsNaxLinP &p [[buffer(4)]],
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
                if (p.act == 1u) v = nax_gelu(v);
                if (p.res_scale > 0.0f) C[ulong(gm) * p.N + gn] += p.res_scale * v;
                else C[ulong(gm) * p.N + gn] = v;
            }
        }
    }
}
)MSL";

/* ============================================================================
 * 3. Metal TTS Context & GPU Helpers
 * ============================================================================ */
static void be_tts_install_process_guards() {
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

struct BeTtsLatencyGuard {
    id<NSObject> tok = nil;
    BeTtsLatencyGuard() {
        tok = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)
                              reason:@"BloodEngine Metal TTS Synthesis"];
    }
    ~BeTtsLatencyGuard() {
        if (tok) [[NSProcessInfo processInfo] endActivity:tok];
    }
    BeTtsLatencyGuard(const BeTtsLatencyGuard&) = delete;
    BeTtsLatencyGuard& operator=(const BeTtsLatencyGuard&) = delete;
};

static inline bool be_tts_wait_cb(id<MTLCommandBuffer> cb, const char* tag = "tts") {
    if (!cb) {
        fprintf(stderr, "[TTS-METAL] nil command buffer for '%s'\n", tag ? tag : "cb");
        return false;
    }
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError* err = [cb error];
        fprintf(stderr, "[TTS-METAL] command buffer '%s' failed (status=%ld): %s\n",
                tag ? tag : "cb", (long)[cb status],
                err ? [[err localizedDescription] UTF8String] : "unknown GPU/watchdog error");
        return false;
    }
    return true;
}

struct TtsLin { id<MTLBuffer> w = nil, b = nil; uint32_t N = 0, K = 0; };
struct TtsConv1d { TtsLin lin; uint32_t c_in = 0, c_out = 0, K = 1, stride = 1, pad = 0, dil = 1; };
struct TtsConvT1d { TtsLin lin; id<MTLBuffer> bias = nil; uint32_t c_in = 0, c_out = 0, K = 1, stride = 1, pad = 0; };
struct TtsDwConvT1d { id<MTLBuffer> w = nil, b = nil; uint32_t C = 0, K = 3; };

struct CpuLin {
    std::vector<float> w, b;
    uint32_t out_d = 0, in_d = 0;
    std::vector<float> fwd_vec(const float* x) const {
        std::vector<float> o(out_d);
        memcpy(o.data(), b.data(), out_d * 4);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)out_d, (int)in_d, 1.0f, w.data(), (int)in_d, x, 1, 1.0f, o.data(), 1);
        return o;
    }
    std::vector<float> fwd_rows(const float* x, uint32_t M) const {
        std::vector<float> o((size_t)M * out_d);
        for (uint32_t m = 0; m < M; ++m) memcpy(&o[(size_t)m * out_d], b.data(), out_d * 4);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)out_d, (int)in_d,
                    1.0f, x, (int)in_d, w.data(), (int)in_d, 1.0f, o.data(), (int)out_d);
        return o;
    }
};

struct CpuBiLstm {
    uint32_t in_d = 0, hid = 0;
    std::vector<float> wih_f, whh_f, b_f, wih_r, whh_r, b_r;
    std::vector<float> forward(const float* x, uint32_t T) const {
        const uint32_t G = 4u * hid;
        std::vector<float> gi_f((size_t)T * G), gi_r((size_t)T * G);
        for (uint32_t t = 0; t < T; ++t) {
            memcpy(&gi_f[(size_t)t * G], b_f.data(), G * 4);
            memcpy(&gi_r[(size_t)t * G], b_r.data(), G * 4);
        }
        /* AMX BLAS batched input projection! */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)G, (int)in_d, 1.0f, x, (int)in_d, wih_f.data(), (int)in_d, 1.0f, gi_f.data(), (int)G);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)G, (int)in_d, 1.0f, x, (int)in_d, wih_r.data(), (int)in_d, 1.0f, gi_r.data(), (int)G);

        std::vector<float> out((size_t)T * (2u * hid));
        std::vector<float> h(hid, 0.0f), c(hid, 0.0f), gates(G);
        for (uint32_t t = 0; t < T; ++t) {
            memcpy(gates.data(), &gi_f[(size_t)t * G], G * 4);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)G, (int)hid, 1.0f, whh_f.data(), (int)hid, h.data(), 1, 1.0f, gates.data(), 1);
            for (uint32_t j = 0; j < hid; ++j) {
                float gi = 1.0f / (1.0f + expf(-gates[j])), gf = 1.0f / (1.0f + expf(-gates[hid + j]));
                float gg = tanhf(gates[2u * hid + j]),     go = 1.0f / (1.0f + expf(-gates[3u * hid + j]));
                c[j] = gf * c[j] + gi * gg; h[j] = go * tanhf(c[j]);
            }
            memcpy(&out[(size_t)t * (2u * hid)], h.data(), hid * 4);
        }
        std::fill(h.begin(), h.end(), 0.0f); std::fill(c.begin(), c.end(), 0.0f);
        for (int t = (int)T - 1; t >= 0; --t) {
            memcpy(gates.data(), &gi_r[(size_t)t * G], G * 4);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)G, (int)hid, 1.0f, whh_r.data(), (int)hid, h.data(), 1, 1.0f, gates.data(), 1);
            for (uint32_t j = 0; j < hid; ++j) {
                float gi = 1.0f / (1.0f + expf(-gates[j])), gf = 1.0f / (1.0f + expf(-gates[hid + j]));
                float gg = tanhf(gates[2u * hid + j]),     go = 1.0f / (1.0f + expf(-gates[3u * hid + j]));
                c[j] = gf * c[j] + gi * gg; h[j] = go * tanhf(c[j]);
            }
            memcpy(&out[(size_t)t * (2u * hid) + hid], h.data(), hid * 4);
        }
        return out;
    }
};

struct MtlTtsCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil, lib4 = nil;
    std::unique_ptr<BeMetalAotLibraryCache> aot_cache;
    BeMetalLoadResult base_lib_res;
    BeMetalLoadResult nax_lib_res;
    double shader_load_ms = 0.0;
    bool metal_aot_enabled = true;
    bool has_nax = false;
    id<MTLComputePipelineState> p_lin, p_ln, p_sdpa, p_adain, p_im2c, p_c2im, p_dwt, p_util, p_cat4;
    id<MTLComputePipelineState> p_stft, p_istft, p_sine, p_xfade;
    id<MTLComputePipelineState> p_nax_f2h = nil, p_nax_f16 = nil;
    id<MTLBuffer> dummy = nil, b_xh = nil;
    size_t x_cap = 0;

    void print_aot_telemetry() const {
        BeMetalAotStats st = aot_cache ? aot_cache->stats() : BeMetalAotStats{};
        printf("METAL_AOT engine=tts enabled=%d nax=%d tier=%s nax_tier=%s shader_load_ms=%.2f lib_ms=%.2f pso_ms=%.2f aot_hits=%llu archive_hits=%llu pso_misses=%llu jit=%llu\n",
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

    bool init(bool metal_aot_on = true) {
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
        lib = aot_cache->load_library("tts", kMetalTtsMSL, std::strlen(kMetalTtsMSL), lo, &base_lib_res, &err);
        if (!lib) { fprintf(stderr, "TTS MSL error: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown"); return false; }
        auto mk = [&](const char* n) -> id<MTLComputePipelineState> {
            return aot_cache->get_pso("tts", lib, n, false);
        };
        p_lin   = mk("be_tts_linear_f16_sg");
        p_ln    = mk("be_tts_layernorm");
        p_sdpa  = mk("be_tts_sdpa");
        p_adain = mk("be_tts_adain1d_act");
        p_im2c  = mk("be_tts_im2col_1d");
        p_c2im  = mk("be_tts_col2im_t1d");
        p_dwt   = mk("be_tts_dw_conv_t1d");
        p_util  = mk("be_tts_util");
        p_cat4  = mk("be_tts_concat4");
        p_stft  = mk("be_tts_stft_cat");
        p_istft = mk("be_tts_istft_ola");
        p_sine  = mk("be_tts_sinegen");
        p_xfade = mk("be_tts_stream_xfade");
        dummy   = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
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
            lib4 = aot_cache->load_library("tts", kMetalTtsNaxMSL, std::strlen(kMetalTtsNaxMSL), lo4, &nax_lib_res, &e4);
            if (lib4) {
                auto mk4 = [&](const char* n) -> id<MTLComputePipelineState> {
                    return aot_cache->get_pso("tts", lib4, n, true);
                };
                p_nax_f2h = mk4("be_tts_nax_f32_to_f16");
                p_nax_f16 = mk4("be_tts_nax_f16_64x128");
                if (!p_nax_f2h || !p_nax_f16) has_nax = false;
            } else {
                fprintf(stderr, "[TTS-NAX] Metal 4.0 compile failed: %s\n", e4 ? [[e4 localizedDescription] UTF8String] : "unknown");
                has_nax = false;
            }
        }
        shader_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sh0).count();
        if (metal_aot_enabled) (void)aot_cache->save_archives();
        bool ok = (p_lin != nil && p_adain != nil && p_c2im != nil && p_xfade != nil);
        if (ok) print_aot_telemetry();
        return ok;
    }

    bool ensure_x(size_t elems) {
        if (elems > x_cap) {
            id<MTLBuffer> nb = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
            if (!nb) return false;
            b_xh = nb;
            x_cap = elems;
        }
        return (b_xh != nil);
    }

    TtsLin make_lin(const std::vector<float>& w, const std::vector<float>* b, uint32_t N, uint32_t K, uint64_t& wt) {
        TtsLin L; L.N = N; L.K = K;
        if (N == 0u || K == 0u || w.size() < (size_t)N * K) return L;
        L.w = [dev newBufferWithLength:(size_t)N * K * 2 options:MTLResourceStorageModeShared];
        if (!L.w) return L;
        __fp16* d = (__fp16*)[L.w contents];
        for (size_t i = 0; i < (size_t)N * K; ++i) d[i] = (__fp16)std::max(-65504.0f, std::min(65504.0f, w[i]));
        wt += (size_t)N * K * 2;
        if (b && !b->empty()) {
            L.b = [dev newBufferWithBytes:b->data() length:b->size() * 4 options:MTLResourceStorageModeShared];
            wt += b->size() * 4;
        }
        return L;
    }

    void enc_lin(id<MTLComputeCommandEncoder> enc, const TtsLin& L, id<MTLBuffer> xb, id<MTLBuffer> yb,
                 uint32_t M, uint32_t act = 0u, float rsc = 0.0f)
    {
        if (M == 0u || L.N == 0u || L.K == 0u || !L.w) return;
        struct { uint32_t M, N, K, hb, act; float rsc; } lp = { M, L.N, L.K, L.b ? 1u : 0u, act, rsc };
        if (has_nax && M >= 32u && L.N >= 32u && L.K >= 64u && (L.K & 15u) == 0u && ensure_x((size_t)M * L.K)) {
            uint32_t nx = M * L.K;
            [enc setComputePipelineState:p_nax_f2h];
            [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:b_xh offset:0 atIndex:1]; [enc setBytes:&nx length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake((nx + 3u) >> 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:p_nax_f16];
            [enc setBuffer:b_xh offset:0 atIndex:0]; [enc setBuffer:L.w offset:0 atIndex:1];
            [enc setBuffer:(L.b ? L.b : dummy) offset:0 atIndex:2]; [enc setBuffer:yb offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((L.N + 127u) / 128u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:p_lin];
        [enc setBuffer:L.w offset:0 atIndex:0]; [enc setBuffer:(L.b ? L.b : dummy) offset:0 atIndex:1];
        [enc setBuffer:xb offset:0 atIndex:2]; [enc setBuffer:yb offset:0 atIndex:3]; [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((L.N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    uint32_t enc_conv1d(id<MTLComputeCommandEncoder> enc, const TtsConv1d& cv, id<MTLBuffer> xb, id<MTLBuffer> colb,
                        id<MTLBuffer> yb, uint32_t T_in)
    {
        uint32_t eff_k = (cv.K - 1u) * cv.dil + 1u;
        uint32_t T_out = (T_in + 2u * cv.pad - eff_k) / cv.stride + 1u;
        if (cv.K == 1u && cv.stride == 1u && cv.pad == 0u) {
            enc_lin(enc, cv.lin, xb, yb, T_out);
        } else {
            struct { uint32_t ti, ci, to, K, st, pad, dil; } ip = { T_in, cv.c_in, T_out, cv.K, cv.stride, cv.pad, cv.dil };
            [enc setComputePipelineState:p_im2c];
            [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:colb offset:0 atIndex:1]; [enc setBytes:&ip length:sizeof(ip) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(T_out * cv.c_in * cv.K, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_lin(enc, cv.lin, colb, yb, T_out);
        }
        return T_out;
    }

    uint32_t enc_conv_t1d(id<MTLComputeCommandEncoder> enc, const TtsConvT1d& cv, id<MTLBuffer> xb, id<MTLBuffer> ycol,
                          id<MTLBuffer> yb, uint32_t T_in)
    {
        uint32_t T_out = (T_in - 1u) * cv.stride + cv.K - 2u * cv.pad;
        enc_lin(enc, cv.lin, xb, ycol, T_in);
        struct { uint32_t ti, to, co, K, st, pad; } cp = { T_in, T_out, cv.c_out, cv.K, cv.stride, cv.pad };
        [enc setComputePipelineState:p_c2im];
        [enc setBuffer:ycol offset:0 atIndex:0]; [enc setBuffer:cv.bias offset:0 atIndex:1];
        [enc setBuffer:yb offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(T_out * cv.c_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return T_out;
    }

    void enc_adain(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xb, id<MTLBuffer> gb, uint32_t gb_off,
                   id<MTLBuffer> alpha, id<MTLBuffer> yb, uint32_t T, uint32_t C, uint32_t act_mode, float slope)
    {
        struct { uint32_t T, C, go, am; float sl; } ap = { T, C, gb_off, act_mode, slope };
        [enc setComputePipelineState:p_adain];
        [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:gb offset:0 atIndex:1];
        [enc setBuffer:(alpha ? alpha : dummy) offset:0 atIndex:2];
        [enc setBuffer:yb offset:0 atIndex:3]; [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_util(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> out,
                  uint32_t N, uint32_t D, uint32_t mode, float sc)
    {
        struct { uint32_t N, D, mode; float sc; } up = { N, D, mode, sc };
        [enc setComputePipelineState:p_util];
        [enc setBuffer:a offset:0 atIndex:0]; [enc setBuffer:(b ? b : a) offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2]; [enc setBytes:&up length:sizeof(up) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_xfade(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> prev_tail, id<MTLBuffer> cur_head,
                   id<MTLBuffer> out, uint32_t n_ov)
    {
        if (n_ov == 0u) return;
        struct { uint32_t n_ov; } xp = { n_ov };
        [enc setComputePipelineState:p_xfade];
        [enc setBuffer:prev_tail offset:0 atIndex:0]; [enc setBuffer:cur_head offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2]; [enc setBytes:&xp length:sizeof(xp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_ov, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_istft(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> sp_buf, id<MTLBuffer> wav_buf,
                   uint32_t out_n, uint32_t t_stft, uint32_t n_fft, uint32_t hop, uint32_t n_bins, uint32_t apply_post)
    {
        if (out_n == 0u) return;
        struct { uint32_t N, T, nf, hp, nb, ap; } istp = { out_n, t_stft, n_fft, hop, n_bins, apply_post };
        [enc setComputePipelineState:p_istft];
        [enc setBuffer:sp_buf offset:0 atIndex:0]; [enc setBuffer:wav_buf offset:0 atIndex:1];
        [enc setBytes:&istp length:sizeof(istp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((out_n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
};

/* ============================================================================
 * 4. Kokoro Model Structures, Weight-Norm Folding, STFT/iSTFT, & Built-In G2P
 * ============================================================================ */
struct AdainResBlk {
    CpuLin n1, n2;
    TtsConv1d c1, c2, c1x1;
    TtsDwConvT1d pool;
    bool has_1x1 = false, has_pool = false;
    uint32_t dim_in = 0, dim_out = 0;

    std::pair<uint32_t, uint32_t> pack_gb(const float* style, std::vector<float>& packed) const {
        uint32_t o1 = (uint32_t)packed.size();
        auto v1 = n1.fwd_vec(style); packed.insert(packed.end(), v1.begin(), v1.end());
        uint32_t o2 = (uint32_t)packed.size();
        auto v2 = n2.fwd_vec(style); packed.insert(packed.end(), v2.begin(), v2.end());
        return { o1, o2 };
    }

    uint32_t encode(MtlTtsCtx& ctx, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t T_in,
                    id<MTLBuffer> gb, std::pair<uint32_t, uint32_t> go,
                    id<MTLBuffer> tA, id<MTLBuffer> tB, id<MTLBuffer> tC, id<MTLBuffer> col,
                    id<MTLBuffer> resb, id<MTLBuffer> scb, id<MTLBuffer> out) const
    {
        uint32_t T_mid = has_pool ? (T_in * 2u) : T_in;
        ctx.enc_adain(enc, x, gb, go.first, nil, tA, T_in, dim_in, 1u, 0.2f);
        id<MTLBuffer> c1_in = tA;
        if (has_pool) {
            struct { uint32_t ti, to, C, K, pad; } dp = { T_in, T_mid, pool.C, pool.K, pool.K >> 1u };
            [enc setComputePipelineState:ctx.p_dwt];
            [enc setBuffer:tA offset:0 atIndex:0]; [enc setBuffer:pool.w offset:0 atIndex:1];
            [enc setBuffer:pool.b offset:0 atIndex:2]; [enc setBuffer:tB offset:0 atIndex:3]; [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(T_mid * pool.C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            c1_in = tB;
        }
        ctx.enc_conv1d(enc, c1, c1_in, col, tC, T_mid);
        ctx.enc_adain(enc, tC, gb, go.second, nil, tA, T_mid, dim_out, 1u, 0.2f);
        ctx.enc_conv1d(enc, c2, tA, col, resb, T_mid);

        id<MTLBuffer> sc_src = x;
        if (has_pool) {
            ctx.enc_util(enc, x, x, tA, T_mid * dim_in, dim_in, 2u, 0.0f);
            sc_src = tA;
        }
        if (has_1x1) {
            ctx.enc_conv1d(enc, c1x1, sc_src, col, scb, T_mid);
            sc_src = scb;
        }
        ctx.enc_util(enc, resb, sc_src, out, T_mid * dim_out, dim_out, 1u, 0.7071067811865475f);
        return T_mid;
    }
};

struct GenResBlock {
    std::vector<TtsConv1d> c1, c2;
    std::vector<CpuLin> a1, a2;
    std::vector<id<MTLBuffer>> al1, al2;
    uint32_t C = 0;

    std::vector<std::pair<uint32_t, uint32_t>> pack_gb(const float* style, std::vector<float>& packed) const {
        std::vector<std::pair<uint32_t, uint32_t>> offs;
        for (size_t i = 0; i < c1.size(); ++i) {
            uint32_t o1 = (uint32_t)packed.size();
            auto v1 = a1[i].fwd_vec(style); packed.insert(packed.end(), v1.begin(), v1.end());
            uint32_t o2 = (uint32_t)packed.size();
            auto v2 = a2[i].fwd_vec(style); packed.insert(packed.end(), v2.begin(), v2.end());
            offs.push_back({ o1, o2 });
        }
        return offs;
    }

    id<MTLBuffer> encode(MtlTtsCtx& ctx, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t T,
                         id<MTLBuffer> gb, const std::vector<std::pair<uint32_t, uint32_t>>& offs,
                         id<MTLBuffer> tA, id<MTLBuffer> tB, id<MTLBuffer> col, id<MTLBuffer> dA, id<MTLBuffer> dB) const
    {
        id<MTLBuffer> cur = x;
        bool tog = false;
        for (size_t i = 0; i < c1.size(); ++i) {
            ctx.enc_adain(enc, cur, gb, offs[i].first, al1[i], tA, T, C, 2u, 0.0f);
            ctx.enc_conv1d(enc, c1[i], tA, col, tB, T);
            ctx.enc_adain(enc, tB, gb, offs[i].second, al2[i], tA, T, C, 2u, 0.0f);
            ctx.enc_conv1d(enc, c2[i], tA, col, tB, T);
            id<MTLBuffer> nxt = tog ? dB : dA;
            ctx.enc_util(enc, cur, tB, nxt, T * C, C, 5u, 1.0f);
            cur = nxt; tog = !tog;
        }
        return cur;
    }
};

struct SmallStft {
    uint32_t n_fft = 20, hop = 5, n_bins = 11;
    std::vector<double> win, ct, st;
    void init(uint32_t nf, uint32_t hp) {
        n_fft = nf; hop = hp; n_bins = nf / 2u + 1u;
        win.resize(n_fft); ct.resize(n_bins * n_fft); st.resize(n_bins * n_fft);
        for (uint32_t n = 0; n < n_fft; ++n) win[n] = 0.5 - 0.5 * cos(2.0 * M_PI * n / n_fft);
        for (uint32_t k = 0; k < n_bins; ++k) for (uint32_t n = 0; n < n_fft; ++n) {
            double a = 2.0 * M_PI * (k * n) / n_fft;
            ct[k * n_fft + n] = cos(a); st[k * n_fft + n] = sin(a);
        }
    }
    std::vector<float> transform_cat(const std::vector<float>& sig, uint32_t& out_t) const {
        size_t n = sig.size(), pad = n_fft / 2u;
        std::vector<double> padded(n + 2 * pad, 0.0);
        for (size_t i = 0; i < pad; ++i) padded[i] = sig[std::min(pad - i, n ? n - 1 : 0)];
        for (size_t i = 0; i < n; ++i) padded[pad + i] = sig[i];
        for (size_t i = 0; i < pad; ++i) padded[pad + n + i] = sig[n > 2 + i ? n - 2 - i : 0];
        out_t = (uint32_t)(n / hop + 1u);
        std::vector<float> out((size_t)out_t * 2u * n_bins);
        std::vector<double> fr(n_fft);
        for (uint32_t f = 0; f < out_t; ++f) {
            size_t s0 = (size_t)f * hop;
            for (uint32_t i = 0; i < n_fft; ++i) fr[i] = padded[s0 + i] * win[i];
            float* dst = &out[(size_t)f * 2u * n_bins];
            for (uint32_t k = 0; k < n_bins; ++k) {
                double re = 0.0, im = 0.0;
                for (uint32_t i = 0; i < n_fft; ++i) { re += fr[i] * ct[k * n_fft + i]; im -= fr[i] * st[k * n_fft + i]; }
                dst[k] = (float)hypot(re, im);
                dst[n_bins + k] = (float)atan2(im, re);
            }
        }
        return out;
    }
    std::vector<float> inverse(const float* sp, uint32_t t_stft) const {
        if (t_stft < 2u) return {};
        size_t pad = n_fft / 2u, n_out = (size_t)(t_stft - 1u) * hop, tot = n_out + 2 * pad;
        std::vector<double> y(tot, 0.0), wenv(tot, 0.0), re(n_bins), im(n_bins);
        double inv_n = 1.0 / (double)n_fft;
        for (uint32_t f = 0; f < t_stft; ++f) {
            const float* row = sp + (size_t)f * 2u * n_bins;
            for (uint32_t k = 0; k < n_bins; ++k) {
                re[k] = (double)row[k] * cos((double)row[n_bins + k]);
                im[k] = (double)row[k] * sin((double)row[n_bins + k]);
            }
            size_t s0 = (size_t)f * hop;
            uint32_t up = ((n_fft & 1u) == 0u) ? (n_bins - 1u) : n_bins;
            for (uint32_t n = 0; n < n_fft; ++n) {
                double sm = re[0];
                if ((n_fft & 1u) == 0u) sm += re[n_bins - 1u] * ((n & 1u) ? -1.0 : 1.0);
                for (uint32_t k = 1u; k < up; ++k) sm += 2.0 * (re[k] * ct[k * n_fft + n] - im[k] * st[k * n_fft + n]);
                double w = win[n];
                y[s0 + n] += sm * inv_n * w;
                wenv[s0 + n] += w * w;
            }
        }
        std::vector<float> out(n_out);
        for (size_t i = 0; i < n_out; ++i) out[i] = (wenv[pad + i] > 1e-8) ? (float)(y[pad + i] / wenv[pad + i]) : 0.0f;
        return out;
    }
};

/* ---------- 80 ms Frame Streaming (1920 samples @ 24 kHz) + Raised-Cosine Crossfade Overlap-Add ---------- */
static constexpr uint32_t kTtsSampleRate         = 24000u;
static constexpr uint32_t kTtsStreamFrameSamples = 1920u; /* 80 ms @ 24 kHz */
static constexpr uint32_t kTtsCrossfadeSamples   = 240u;  /* 10 ms Hann crossfade (legacy default) */
static constexpr uint32_t kTtsStreamXfadeSamples = 1920u; /* 80 ms raised-cosine GPU crossfade */

struct TtsFrameStreamer {
    uint32_t frame_samples = kTtsStreamFrameSamples;
    uint32_t xfade_samples = kTtsCrossfadeSamples;
    uint32_t frames_emitted = 0u;
    size_t   samples_emitted = 0u;
    MtlTtsCtx* gpu_ctx = nullptr;
    std::vector<float> pending;
    std::vector<float> overlap_tail;

    using FrameCb = std::function<void(uint32_t frame_idx, const float* pcm, uint32_t count)>;

    void emit_ready(const FrameCb& cb) {
        size_t off = 0;
        while (pending.size() - off >= frame_samples) {
            if (cb) cb(frames_emitted, pending.data() + off, frame_samples);
            ++frames_emitted;
            samples_emitted += frame_samples;
            off += frame_samples;
        }
        if (off > 0) pending.erase(pending.begin(), pending.begin() + (ptrdiff_t)off);
    }

    void push_chunk(const std::vector<float>& chunk, const FrameCb& cb) {
        if (chunk.empty()) return;
        size_t cur_off = 0;
        if (!overlap_tail.empty()) {
            size_t ov = std::min(overlap_tail.size(), chunk.size());
            bool gpu_xf_ok = false;
            if (gpu_ctx && gpu_ctx->p_xfade && ov > 0u) {
                id<MTLBuffer> ba = [gpu_ctx->dev newBufferWithBytes:overlap_tail.data() length:ov * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bb = [gpu_ctx->dev newBufferWithBytes:chunk.data() length:ov * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo = [gpu_ctx->dev newBufferWithLength:ov * 4u options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cb_xf = (ba && bb && bo) ? [gpu_ctx->queue commandBuffer] : nil;
                if (cb_xf) {
                    id<MTLComputeCommandEncoder> enc_xf = [cb_xf computeCommandEncoder];
                    gpu_ctx->enc_xfade(enc_xf, ba, bb, bo, (uint32_t)ov);
                    [enc_xf endEncoding];
                    [cb_xf commit];
                    if (be_tts_wait_cb(cb_xf, "tts_xfade")) {
                        const float* xo = (const float*)[bo contents];
                        pending.insert(pending.end(), xo, xo + ov);
                        gpu_xf_ok = true;
                    }
                }
            }
            if (!gpu_xf_ok) {
                for (size_t i = 0; i < ov; ++i) {
                    float w = 0.5f * (1.0f - cosf((float)M_PI * ((float)i + 0.5f) / (float)ov));
                    pending.push_back(overlap_tail[i] * (1.0f - w) + chunk[i] * w);
                }
            }
            if (overlap_tail.size() > ov) {
                pending.insert(pending.end(), overlap_tail.begin() + (ptrdiff_t)ov, overlap_tail.end());
            }
            overlap_tail.clear();
            cur_off = ov;
        }
        size_t rem = chunk.size() - cur_off;
        size_t hold = 0u;
        if (xfade_samples > 0u && rem > xfade_samples) {
            if (frames_emitted == 0u && pending.size() + rem > frame_samples) {
                /* Guarantee first audio frame emits immediately on chunk 0 without waiting for chunk 1 */
                size_t max_hold = (pending.size() + rem) - frame_samples;
                hold = std::min<size_t>((size_t)xfade_samples, max_hold);
            } else {
                hold = (size_t)xfade_samples;
            }
        }
        size_t emit_end = chunk.size() - hold;
        if (emit_end > cur_off) {
            pending.insert(pending.end(), chunk.begin() + (ptrdiff_t)cur_off, chunk.begin() + (ptrdiff_t)emit_end);
        }
        if (hold > 0u) {
            overlap_tail.assign(chunk.begin() + (ptrdiff_t)emit_end, chunk.end());
        }
        emit_ready(cb);
    }

    void flush(const FrameCb& cb) {
        if (!overlap_tail.empty()) {
            pending.insert(pending.end(), overlap_tail.begin(), overlap_tail.end());
            overlap_tail.clear();
        }
        emit_ready(cb);
        if (!pending.empty()) {
            if (cb) cb(frames_emitted, pending.data(), (uint32_t)pending.size());
            ++frames_emitted;
            samples_emitted += pending.size();
            pending.clear();
        }
    }
};

/* ---------- UTF-8 & CJK Sentence Chunker (Splits on 。！？； + \n without requiring spaces) ---------- */
static inline size_t utf8_char_len(uint8_t c0) {
    if ((c0 & 0x80u) == 0u) return 1u;
    if ((c0 & 0xE0u) == 0xC0u) return 2u;
    if ((c0 & 0xF0u) == 0xE0u) return 3u;
    if ((c0 & 0xF8u) == 0xF0u) return 4u;
    return 1u;
}
static inline uint32_t utf8_decode_at(const std::string& s, size_t i, size_t& len) {
    uint8_t c0 = (uint8_t)s[i];
    len = utf8_char_len(c0);
    if (i + len > s.size()) { len = 1u; return c0; }
    if (len == 1u) return c0;
    if (len == 2u) return ((uint32_t)(c0 & 0x1Fu) << 6u) | ((uint32_t)(uint8_t)s[i + 1] & 0x3Fu);
    if (len == 3u) return ((uint32_t)(c0 & 0x0Fu) << 12u) | (((uint32_t)(uint8_t)s[i + 1] & 0x3Fu) << 6u) | ((uint32_t)(uint8_t)s[i + 2] & 0x3Fu);
    return ((uint32_t)(c0 & 0x07u) << 18u) | (((uint32_t)(uint8_t)s[i + 1] & 0x3Fu) << 12u) |
           (((uint32_t)(uint8_t)s[i + 2] & 0x3Fu) << 6u) | ((uint32_t)(uint8_t)s[i + 3] & 0x3Fu);
}
static inline bool is_cjk_terminal_cp(uint32_t cp) {
    return cp == 0x3002u /* 。 */ || cp == 0xFF01u /* ！ */ || cp == 0xFF1Fu /* ？ */ || cp == 0xFF1Bu /* ； */;
}
static inline bool is_cjk_clause_cp(uint32_t cp) {
    return cp == 0xFF0Cu /* ， */ || cp == 0x3001u /* 、 */ || cp == 0xFF1Au /* ： */;
}
static inline bool is_cjk_char_cp(uint32_t cp) {
    return (cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3400u && cp <= 0x9FFFu) || (cp >= 0xF900u && cp <= 0xFAFFu);
}

static std::vector<std::string> chunk_tts_sentences(const std::string& text, size_t max_chars = 180u) {
    std::vector<std::string> out;
    if (text.empty()) return out;
    if (text.size() >= 2 && text.front() == '/' && text.back() == '/') {
        out.push_back(text);
        return out;
    }
    auto trim_push = [&](const std::string& seg) {
        size_t b = 0, e = seg.size();
        while (b < e && (seg[b] == ' ' || seg[b] == '\t' || seg[b] == '\r' || seg[b] == '\n')) ++b;
        while (e > b && (seg[e - 1] == ' ' || seg[e - 1] == '\t' || seg[e - 1] == '\r' || seg[e - 1] == '\n')) --e;
        if (e > b) out.push_back(seg.substr(b, e - b));
    };

    std::string cur;
    size_t cur_cp_count = 0u;
    size_t last_soft_byte = std::string::npos;
    for (size_t i = 0; i < text.size(); ) {
        size_t clen = 1u;
        uint32_t cp = utf8_decode_at(text, i, clen);
        if (cp == '\n' || cp == '\r') {
            trim_push(cur);
            cur.clear(); cur_cp_count = 0u; last_soft_byte = std::string::npos;
            i += clen;
            continue;
        }
        cur.append(text, i, clen);
        ++cur_cp_count;
        size_t next_i = i + clen;

        bool split_now = false;
        if (is_cjk_terminal_cp(cp)) {
            split_now = true;
        } else if (cp == '.' || cp == '!' || cp == '?' || cp == ';') {
            /* Avoid splitting decimals like 3.14 or abbreviations mid-number */
            bool prev_dig = (i > 0 && text[i - 1] >= '0' && text[i - 1] <= '9');
            bool next_dig = (next_i < text.size() && text[next_i] >= '0' && text[next_i] <= '9');
            if (!(cp == '.' && prev_dig && next_dig)) {
                if (next_i >= text.size()) {
                    split_now = true;
                } else {
                    size_t nlen = 1u;
                    uint32_t ncp = utf8_decode_at(text, next_i, nlen);
                    if (ncp == ' ' || ncp == '\t' || ncp == '\n' || ncp == '\r' || is_cjk_char_cp(ncp)) split_now = true;
                }
            }
        } else if (is_cjk_clause_cp(cp) || cp == ',' || cp == ' ') {
            last_soft_byte = cur.size();
        }

        if (split_now) {
            trim_push(cur);
            cur.clear(); cur_cp_count = 0u; last_soft_byte = std::string::npos;
        } else if (max_chars > 0u && cur_cp_count >= max_chars) {
            if (last_soft_byte != std::string::npos && last_soft_byte > 0u) {
                trim_push(cur.substr(0, last_soft_byte));
                std::string tail = cur.substr(last_soft_byte);
                cur = std::move(tail);
                cur_cp_count = 0u;
                for (size_t k = 0; k < cur.size(); ) { size_t kl = 1u; utf8_decode_at(cur, k, kl); k += kl; ++cur_cp_count; }
                last_soft_byte = std::string::npos;
            } else {
                trim_push(cur);
                cur.clear(); cur_cp_count = 0u; last_soft_byte = std::string::npos;
            }
        }
        i = next_i;
    }
    trim_push(cur);
    return out;
}

/* ---------- Adaptive Low-Latency First-Chunk Clause Splitter (<45 ms TTFA) ----------
 * Splits ONLY the first chunk at the earliest natural clause boundary (',', ';', ':', '—', '–',
 * CJK '，'/'、'/'：'/'；', or whitespace word boundary around 6-10 words / 35-55 chars when no
 * earlier punctuation exists) while keeping full sentence-level batching for subsequent chunks! */
static size_t tts_count_words(const std::string& s) {
    size_t words = 0u;
    bool in_w = false;
    for (size_t i = 0; i < s.size(); ) {
        size_t clen = 1u;
        uint32_t cp = utf8_decode_at(s, i, clen);
        bool ws = (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n');
        if (!ws && !in_w) { ++words; in_w = true; }
        else if (ws) { in_w = false; }
        i += clen;
    }
    return words;
}

static std::vector<std::string> split_sentences_streaming(
    const std::string& text,
    size_t first_min_chars = 16u,
    size_t first_max_chars = 55u,
    size_t first_max_words = 10u,
    size_t max_chars = 180u)
{
    auto base = chunk_tts_sentences(text, max_chars);
    if (base.empty()) return base;
    if (text.size() >= 2 && text.front() == '/' && text.back() == '/') return base;

    const std::string& s0 = base[0];
    size_t total_cp = 0u, total_cjk = 0u;
    for (size_t i = 0; i < s0.size(); ) {
        size_t clen = 1u;
        uint32_t cp = utf8_decode_at(s0, i, clen);
        ++total_cp;
        if (is_cjk_char_cp(cp)) ++total_cjk;
        i += clen;
    }
    const size_t total_words = tts_count_words(s0);
    const bool is_cjk_dom = (total_cjk * 2u >= total_cp && total_cjk > 0u);

    /* Short first sentence already fits sub-45 ms TTFA budget without splitting */
    if (!is_cjk_dom && total_cp <= first_max_chars && total_words <= first_max_words) return base;
    if (is_cjk_dom && total_cp <= 20u) return base;

    auto trim_str = [](const std::string& seg) -> std::string {
        size_t b = 0, e = seg.size();
        while (b < e && (seg[b] == ' ' || seg[b] == '\t' || seg[b] == '\r' || seg[b] == '\n')) ++b;
        while (e > b && (seg[e - 1] == ' ' || seg[e - 1] == '\t' || seg[e - 1] == '\r' || seg[e - 1] == '\n')) --e;
        return (e > b) ? seg.substr(b, e - b) : std::string();
    };

    size_t clause_split = std::string::npos;
    size_t word_split_ideal = std::string::npos; /* 6..10 words / 35..55 chars */
    size_t word_split_fallback = std::string::npos; /* latest boundary <= max_chars & <= max_words */
    size_t first_ws_split = std::string::npos;
    size_t cjk_split = std::string::npos;

    size_t cp_cnt = 0u, word_cnt = 0u;
    bool in_word = false;
    for (size_t i = 0; i < s0.size(); ) {
        size_t clen = 1u;
        uint32_t cp = utf8_decode_at(s0, i, clen);
        size_t next_i = i + clen;
        bool is_ws = (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n');
        if (!is_ws && !in_word) { ++word_cnt; in_word = true; }
        else if (is_ws) { in_word = false; }
        ++cp_cnt;

        size_t tail_bytes = s0.size() - next_i;
        bool has_tail = (tail_bytes >= (is_cjk_dom ? 9u : 8u));

        /* Priority 1: earliest natural clause boundary (',', ';', ':', '—', '–', CJK '，'/'、'/'：'/'；') */
        bool is_clause = false;
        if (cp == ',' || cp == ';' || cp == ':' || cp == 0x2014u /* — */ || cp == 0x2013u /* – */ || is_cjk_clause_cp(cp) || cp == 0xFF1Bu) {
            bool prev_dig = (i > 0 && s0[i - 1] >= '0' && s0[i - 1] <= '9');
            bool next_dig = (next_i < s0.size() && s0[next_i] >= '0' && s0[next_i] <= '9');
            if (!((cp == ',' || cp == ':') && prev_dig && next_dig)) is_clause = true;
        }
        if (is_clause && has_tail && clause_split == std::string::npos) {
            bool enough_lead = is_cjk_dom ? (cp_cnt >= 4u) : (word_cnt >= 3u || cp_cnt >= first_min_chars);
            bool within_cap  = is_cjk_dom ? (cp_cnt <= 24u) : (cp_cnt <= first_max_chars + 8u && word_cnt <= first_max_words);
            if (enough_lead && within_cap) {
                clause_split = next_i;
                break;
            }
        }

        /* Priority 2: whitespace word boundary around 6-10 words / 35-55 chars */
        if (is_ws && has_tail && word_cnt > 0u) {
            if (first_ws_split == std::string::npos) first_ws_split = i;
            if (word_cnt <= first_max_words && (cp_cnt - 1u) <= first_max_chars) {
                word_split_fallback = i;
                if (word_cnt >= 6u && (cp_cnt - 1u) >= 35u) {
                    word_split_ideal = i;
                }
            }
        }
        if (is_cjk_dom && cp_cnt == 16u && has_tail && cjk_split == std::string::npos) {
            cjk_split = next_i;
        }

        i = next_i;
    }

    size_t split_at = std::string::npos;
    if (clause_split != std::string::npos) split_at = clause_split;
    else if (word_split_ideal != std::string::npos) split_at = word_split_ideal;
    else if (word_split_fallback != std::string::npos) split_at = word_split_fallback;
    else if (cjk_split != std::string::npos) split_at = cjk_split;
    else if (first_ws_split != std::string::npos) split_at = first_ws_split;

    if (split_at == std::string::npos || split_at == 0u || split_at >= s0.size()) return base;

    std::string head = trim_str(s0.substr(0, split_at));
    std::string tail = trim_str(s0.substr(split_at));
    if (head.empty() || tail.empty()) return base;

    std::vector<std::string> out;
    out.reserve(base.size() + 1u);
    out.push_back(std::move(head));
    out.push_back(std::move(tail));
    for (size_t k = 1u; k < base.size(); ++k) out.push_back(std::move(base[k]));
    return out;
}

/* ---------- Multi-Language Clean-Room G2P Router (--lang en|zh|ja|ko|es|fr|de, zero GPL data) ---------- */
struct TtsG2pDictionaries {
    std::unordered_map<std::string, std::string> en_lex;
    std::unordered_map<uint32_t, std::string> zh_char;
    std::unordered_map<uint32_t, std::string> ja_kana;
    std::unordered_map<std::string, std::string> ja_yoon;
    std::unordered_map<std::string, std::string> es_lex;
    std::unordered_map<std::string, std::string> fr_lex;
    std::unordered_map<std::string, std::string> de_lex;
    bool warmed = false;
    size_t total_entries = 0u;
};

static const TtsG2pDictionaries& get_g2p_dictionaries() {
    static const TtsG2pDictionaries kDicts = []() {
        TtsG2pDictionaries d;
        d.en_lex = {
            {"hello", "həˈlO"}, {"world", "wˈɜːld"}, {"blood", "blˈʌd"}, {"engine", "ˈɛnʤɪn"},
            {"bloodengine", "blˈʌd ˈɛnʤɪn"}, {"native", "nˈAtɪv"}, {"apple", "ˈæpəl"}, {"silicon", "sˈɪlɪkən"},
            {"metal", "mˈɛtəl"}, {"speech", "spˈiːʧ"}, {"synthesis", "sˈɪnθəsɪs"}, {"voice", "vˈYs"},
            {"fast", "fˈæst"}, {"neural", "njˈʊɹəl"}, {"audio", "ˈɔːdiO"}, {"this", "ðˈɪs"}, {"is", "ˈɪz"},
            {"a", "ə"}, {"the", "ðə"}, {"for", "fɔːɹ"}, {"and", "ænd"}, {"on", "ˈɑːn"}, {"with", "wˈɪð"},
            {"zero", "zˈɪɹO"}, {"one", "wˈʌn"}, {"two", "tˈuː"}, {"three", "θɹˈiː"}, {"four", "fˈɔːɹ"},
            {"five", "fˈIv"}, {"delivers", "dɪlˈɪvɚz"}, {"real", "ɹˈiːl"}, {"time", "tˈIm"}, {"testing", "tˈɛstɪŋ"},
            {"speed", "spˈiːd"}, {"running", "ɹˈʌnɪŋ"}, {"mac", "mˈæk"}, {"gpu", "ʤiːpiːjˈuː"}, {"ai", "ˈAI"}
        };
        /* Clean-room Mandarin Hanzi -> IPA tone table (zero GPL lexicon data) */
        d.zh_char = {
            {0x4F60u, "ni↓"}, {0x597Du, "xau↓"}, {0x4E16u, "ʂɨ↘"}, {0x754Cu, "tɕjɛ↘"},
            {0x8FD9u, "tʂɤ↘"}, {0x662Fu, "ʂɨ↘"}, {0x6D4Bu, "tsʰɤ↘"}, {0x8BD5u, "ʂɨ↘"},
            {0x8BEDu, "y↓"}, {0x97F3u, "in→"}, {0x5408u, "xɤ↗"}, {0x6210u, "tʂʰəŋ↗"},
            {0x4E2Du, "tʂʊŋ→"}, {0x6587u, "wən↗"}, {0x6211u, "wɔ↓"}, {0x4EECu, "mən"},
            {0x771Fu, "tʂən→"}, {0x7684u, "tɤ"}, {0x5417u, "ma"}, {0x4E00u, "i→"},
            {0x4E8Cu, "aɚ↘"}, {0x4E09u, "san→"}, {0x56DBu, "sɨ↘"}, {0x4E94u, "wu↓"},
            {0x6700u, "tswei↘"}, {0x540Eu, "xou↘"}, {0x53E5u, "tɕy↘"}, {0x4E0Bu, "ɕja↘"},
            {0x884Cu, "xɑŋ↗"}, {0x5929u, "tʰjɛn→"}, {0x6C14u, "tɕʰi↘"}, {0x5F88u, "xən↓"}
        };
        /* Clean-room Japanese Hiragana (mapped identically for Katakana via offset -0x60) */
        d.ja_kana = {
            {0x3041u, "a"}, {0x3043u, "i"}, {0x3045u, "ɯ"}, {0x3047u, "e"}, {0x3049u, "o"},
            {0x3042u, "a"}, {0x3044u, "i"}, {0x3046u, "ɯ"}, {0x3048u, "e"}, {0x304Au, "o"},
            {0x304Bu, "ka"}, {0x304Du, "ki"}, {0x304Fu, "kɯ"}, {0x3051u, "ke"}, {0x3053u, "ko"},
            {0x304Cu, "ɡa"}, {0x304Eu, "ɡi"}, {0x3050u, "ɡɯ"}, {0x3052u, "ɡe"}, {0x3054u, "ɡo"},
            {0x3055u, "sa"}, {0x3057u, "ɕi"}, {0x3059u, "sɯ"}, {0x305Bu, "se"}, {0x305Du, "so"},
            {0x3056u, "za"}, {0x3058u, "dʑi"}, {0x305Au, "zɯ"}, {0x305Cu, "ze"}, {0x305Eu, "zo"},
            {0x305Fu, "ta"}, {0x3061u, "tɕi"}, {0x3064u, "tsɯ"}, {0x3066u, "te"}, {0x3068u, "to"},
            {0x3060u, "da"}, {0x3062u, "dʑi"}, {0x3065u, "zɯ"}, {0x3067u, "de"}, {0x3069u, "do"},
            {0x306Au, "na"}, {0x306Bu, "ni"}, {0x306Cu, "nɯ"}, {0x306Du, "ne"}, {0x306Eu, "no"},
            {0x306Fu, "ha"}, {0x3072u, "çi"}, {0x3075u, "ɸɯ"}, {0x3078u, "he"}, {0x307Bu, "ho"},
            {0x3070u, "ba"}, {0x3073u, "bi"}, {0x3076u, "bɯ"}, {0x3079u, "be"}, {0x307Cu, "bo"},
            {0x3071u, "pa"}, {0x3074u, "pi"}, {0x3077u, "pɯ"}, {0x307Au, "pe"}, {0x307Du, "po"},
            {0x307Eu, "ma"}, {0x307Fu, "mi"}, {0x3080u, "mɯ"}, {0x3081u, "me"}, {0x3082u, "mo"},
            {0x3083u, "ja"}, {0x3085u, "jɯ"}, {0x3087u, "jo"},
            {0x3084u, "ja"}, {0x3086u, "jɯ"}, {0x3088u, "jo"},
            {0x3089u, "ɾa"}, {0x308Au, "ɾi"}, {0x308Bu, "ɾɯ"}, {0x308Cu, "ɾe"}, {0x308Du, "ɾo"},
            {0x308Eu, "wa"}, {0x308Fu, "wa"}, {0x3092u, "o"}, {0x3093u, "ɴ"}, {0x3094u, "bɯ"}
        };
        d.ja_yoon = {
            {"ki+ya", "kja"}, {"ki+yu", "kjɯ"}, {"ki+yo", "kjo"},
            {"gi+ya", "ɡja"}, {"gi+yu", "ɡjɯ"}, {"gi+yo", "ɡjo"},
            {"si+ya", "ɕa"},  {"si+yu", "ɕɯ"},  {"si+yo", "ɕo"},  {"si+e", "ɕe"},
            {"zi+ya", "dʑa"}, {"zi+yu", "dʑɯ"}, {"zi+yo", "dʑo"}, {"zi+e", "dʑe"},
            {"ti+ya", "tɕa"}, {"ti+yu", "tɕɯ"}, {"ti+yo", "tɕo"}, {"ti+e", "tɕe"},
            {"ni+ya", "nja"}, {"ni+yu", "njɯ"}, {"ni+yo", "njo"},
            {"hi+ya", "ça"},  {"hi+yu", "çɯ"},  {"hi+yo", "ço"},
            {"bi+ya", "bja"}, {"bi+yu", "bjɯ"}, {"bi+yo", "bjo"},
            {"pi+ya", "pja"}, {"pi+yu", "pjɯ"}, {"pi+yo", "pjo"},
            {"mi+ya", "mja"}, {"mi+yu", "mjɯ"}, {"mi+yo", "mjo"},
            {"ri+ya", "ɾja"}, {"ri+yu", "ɾjɯ"}, {"ri+yo", "ɾjo"},
            /* Katakana loanword digraphs (ファ/フィ/フェ/フォ, ティ/ディ, ウィ/ウェ/ウォ, ヴァ..ヴォ, ツァ..ツォ) */
            {"hu+a", "ɸa"}, {"hu+i", "ɸi"}, {"hu+e", "ɸe"}, {"hu+o", "ɸo"},
            {"te+i", "ti"}, {"de+i", "di"}, {"to+u", "tɯ"}, {"do+u", "dɯ"},
            {"u+i", "wi"},  {"u+e", "we"},  {"u+o", "wo"},
            {"vu+a", "ba"}, {"vu+i", "bi"}, {"vu+e", "be"}, {"vu+o", "bo"},
            {"tu+a", "tsa"}, {"tu+i", "tsi"}, {"tu+e", "tse"}, {"tu+o", "tso"}
        };
        d.es_lex = {
            {"hola", "ˈola"}, {"mundo", "mˈundo"}, {"gracias", "ɡɾˈasjas"}, {"voz", "bˈos"},
            {"buenos", "bwˈenos"}, {"d\xC3\xAD""as", "dˈias"}, {"espa\xC3\xB1""ol", "espaɲˈol"},
            {"s\xC3\xAD""ntesis", "sˈintesis"}, {"audio", "ˈawdjo"}, {"r\xC3\xA1""pido", "rˈapido"}
        };
        d.fr_lex = {
            {"bonjour", "bɔ̃ʒˈuʁ"}, {"monde", "mˈɔ̃d"}, {"merci", "mɛʁsˈi"}, {"voix", "vwˈa"},
            {"fran\xC3\xA7""ais", "fʁɑ̃sˈɛ"}, {"synth\xC3\xA8""se", "sɛ̃tˈɛz"}, {"audio", "odjˈo"},
            {"rapide", "ʁapˈid"}, {"salut", "salˈy"}, {"bienvenue", "bjɛ̃vənˈy"}
        };
        d.de_lex = {
            {"hallo", "hˈalo"}, {"welt", "vˈɛlt"}, {"danke", "dˈaŋkə"}, {"bitte", "bˈɪtə"},
            {"guten", "ɡˈuːtən"}, {"tag", "tˈaːk"}, {"morgen", "mˈɔʁɡən"}, {"sprache", "ʃpʁˈaːxə"},
            {"stimme", "ʃtˈɪmə"}, {"deutsch", "dˈɔʏtʃ"}, {"ich", "ˈɪç"}, {"nicht", "nˈɪçt"},
            {"und", "ˈʊnt"}, {"der", "deːʁ"}, {"die", "diː"}, {"das", "das"},
            {"ist", "ˈɪst"}, {"ein", "ˈaɪn"}, {"eine", "ˈaɪnə"}, {"sch\xC3\xB6""n", "ʃˈøːn"},
            {"musik", "muzˈiːk"}, {"test", "tˈɛst"}, {"schnell", "ʃnˈɛl"}
        };
        d.total_entries = d.en_lex.size() + d.zh_char.size() + d.ja_kana.size() + d.ja_yoon.size() +
                          d.es_lex.size() + d.fr_lex.size() + d.de_lex.size();
        d.warmed = true;
        return d;
    }();
    return kDicts;
}

static size_t warmup_g2p_dictionaries() {
    const auto& d = get_g2p_dictionaries();
    return d.warmed ? d.total_entries : 0u;
}

static std::string simple_english_to_ipa(const std::string& text) {
    if (text.size() >= 2 && text.front() == '/' && text.back() == '/') return text.substr(1, text.size() - 2);
    const auto& lex = get_g2p_dictionaries().en_lex;
    std::string out, w;
    auto flush = [&]() {
        if (w.empty()) return;
        if (!out.empty() && out.back() != ' ') out.push_back(' ');
        auto it = lex.find(w);
        if (it != lex.end()) { out += it->second; }
        else {
            auto has_vowel = [](const std::string& s, size_t n) -> bool {
                for (size_t k = 0; k < n; ++k) {
                    char ch = s[k];
                    if (ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u' || ch == 'y') return true;
                }
                return false;
            };
            const bool has_ed_suffix = (w.size() >= 4u &&
                                        w[w.size() - 2u] == 'e' && w[w.size() - 1u] == 'd' &&
                                        w[w.size() - 3u] != 'e' &&
                                        has_vowel(w, w.size() - 2u));
            const size_t stem_len = has_ed_suffix ? (w.size() - 2u) : w.size();
            const size_t w_start = out.size();
            for (size_t i = 0; i < stem_len; ++i) {
                char c = w[i];
                if (c == 'c' && i + 1 < stem_len && w[i + 1] == 'h') { out += "\xCA\xA7"; ++i; }
                else if (c == 'c' && i + 1 < stem_len && w[i + 1] == 'k') { out.push_back('k'); ++i; }
                else if (c == 's' && i + 1 < stem_len && w[i + 1] == 'h') { out += "\xCA\x83"; ++i; }
                else if (c == 't' && i + 1 < stem_len && w[i + 1] == 'h') { out += "\xCE\xB8"; ++i; }
                else if (c == 'n' && i + 1 < stem_len && w[i + 1] == 'g') { out += "\xC5\x8B"; ++i; }
                else if (c == 'p' && i + 1 < stem_len && w[i + 1] == 'h') { out += "f"; ++i; }
                else if (c == 'q' && i + 1 < stem_len && w[i + 1] == 'u') { out += "kw"; ++i; }
                else if (c == 'o' && i + 1 < stem_len && w[i + 1] == 'o') { out += "u\xCB\x90"; ++i; }
                else if (c == 'e' && i + 1 < stem_len && w[i + 1] == 'e') { out += "i\xCB\x90"; ++i; }
                else if (c == 'g') out += "\xC9\xA1"; /* ɡ */
                else if (c == 'r') out += "\xC9\xB9";
                else if (c == 'e') out += "\xC9\x9B";
                else if (c == 'a') out += "\xC3\xA6";
                else if (c == 'i') out += "\xC9\xAA";
                else if (c == 'o') out += "O";
                else if (c == 'u') out += "\xCA\x8C";
                else if (c == 'c') {
                    char nxt = (i + 1 < w.size()) ? w[i + 1] : '\0';
                    out.push_back((nxt == 'e' || nxt == 'i' || nxt == 'y') ? 's' : 'k');
                }
                else out.push_back(c);
            }
            if (has_ed_suffix && out.size() > w_start) {
                const size_t slen = out.size() - w_start;
                const char last = out.back();
                auto ends_utf8 = [&](const char* seq, size_t n) -> bool {
                    return slen >= n && out.compare(out.size() - n, n, seq, n) == 0;
                };
                if (last == 't' || last == 'd') {
                    out += "\xC9\xAA""d"; /* /ɪd/ after alveolar stops /t, d/ */
                } else if (last == 'p' || last == 'k' || last == 'f' || last == 's' || last == 'x' ||
                           ends_utf8("\xCA\x83", 2u) || /* ʃ */
                           ends_utf8("\xCA\xA7", 2u))   /* ʧ */ {
                    out.push_back('t'); /* voiceless /t/ after voiceless obstruents /p,k,f,s,ʃ,tʃ/ */
                } else {
                    out.push_back('d'); /* voiced /d/ otherwise */
                }
            }
        }
        w.clear();
    };
    for (char c : text) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) w.push_back((char)tolower(c));
        else {
            flush();
            if (c == '.' || c == ',' || c == '!' || c == '?') out.push_back(c);
        }
    }
    flush();
    return out;
}

static bool decode_pinyin_toned_vowel(uint32_t cp, char& base_out, int& tone_out) {
    switch (cp) {
        case 0x0101u: case 0x0100u: base_out = 'a'; tone_out = 1; return true; /* ā Ā */
        case 0x00E1u: case 0x00C1u: base_out = 'a'; tone_out = 2; return true; /* á Á */
        case 0x01CEu: case 0x01CDu: base_out = 'a'; tone_out = 3; return true; /* ǎ Ǎ */
        case 0x00E0u: case 0x00C0u: base_out = 'a'; tone_out = 4; return true; /* à À */
        case 0x0113u: case 0x0112u: base_out = 'e'; tone_out = 1; return true; /* ē Ē */
        case 0x00E9u: case 0x00C9u: base_out = 'e'; tone_out = 2; return true; /* é É */
        case 0x011Bu: case 0x011Au: base_out = 'e'; tone_out = 3; return true; /* ě Ě */
        case 0x00E8u: case 0x00C8u: base_out = 'e'; tone_out = 4; return true; /* è È */
        case 0x012Bu: case 0x012Au: base_out = 'i'; tone_out = 1; return true; /* ī Ī */
        case 0x00EDu: case 0x00CDu: base_out = 'i'; tone_out = 2; return true; /* í Í */
        case 0x01D0u: case 0x01CFu: base_out = 'i'; tone_out = 3; return true; /* ǐ Ǐ */
        case 0x00ECu: case 0x00CCu: base_out = 'i'; tone_out = 4; return true; /* ì Ì */
        case 0x014Du: case 0x014Cu: base_out = 'o'; tone_out = 1; return true; /* ō Ō */
        case 0x00F3u: case 0x00D3u: base_out = 'o'; tone_out = 2; return true; /* ó Ó */
        case 0x01D2u: case 0x01D1u: base_out = 'o'; tone_out = 3; return true; /* ǒ Ǒ */
        case 0x00F2u: case 0x00D2u: base_out = 'o'; tone_out = 4; return true; /* ò Ò */
        case 0x016Bu: case 0x016Au: base_out = 'u'; tone_out = 1; return true; /* ū Ū */
        case 0x00FAu: case 0x00DAu: base_out = 'u'; tone_out = 2; return true; /* ú Ú */
        case 0x01D4u: case 0x01D3u: base_out = 'u'; tone_out = 3; return true; /* ǔ Ǔ */
        case 0x00F9u: case 0x00D9u: base_out = 'u'; tone_out = 4; return true; /* ù Ù */
        case 0x01D6u: case 0x01D5u: base_out = 'v'; tone_out = 1; return true; /* ǖ Ǖ */
        case 0x01D8u: case 0x01D7u: base_out = 'v'; tone_out = 2; return true; /* ǘ Ǘ */
        case 0x01DAu: case 0x01D9u: base_out = 'v'; tone_out = 3; return true; /* ǚ Ǚ */
        case 0x01DCu: case 0x01DBu: base_out = 'v'; tone_out = 4; return true; /* ǜ Ǜ */
        case 0x00FCu: case 0x00DCu: base_out = 'v'; tone_out = 0; return true; /* ü Ü */
        default: return false;
    }
}

static std::string pinyin_syllable_to_ipa(const std::string& syl, int tone) {
    if (syl.empty()) return "";
    static const char* kToneMark[5] = { "", "\xE2\x86\x92", "\xE2\x86\x97", "\xE2\x86\x93", "\xE2\x86\x98" };
    std::string init, init_ipa, fin;
    if (syl.size() >= 2u && (syl.compare(0, 2, "zh") == 0 || syl.compare(0, 2, "ch") == 0 || syl.compare(0, 2, "sh") == 0)) {
        init = syl.substr(0, 2);
        fin  = syl.substr(2);
    } else {
        char c0 = syl[0];
        if (c0 != 'a' && c0 != 'e' && c0 != 'i' && c0 != 'o' && c0 != 'u' && c0 != 'v') {
            init = syl.substr(0, 1);
            fin  = syl.substr(1);
        } else {
            fin = syl;
        }
    }

    bool apical_i = false, palatal_u = false;
    if (init == "zh")      { init_ipa = "t\xCA\x82"; apical_i = true; }
    else if (init == "ch") { init_ipa = "t\xCA\x82\xCA\xB0"; apical_i = true; }
    else if (init == "sh") { init_ipa = "\xCA\x82"; apical_i = true; }
    else if (init == "r")  { init_ipa = "\xCA\x90"; apical_i = true; }
    else if (init == "z")  { init_ipa = "ts"; apical_i = true; }
    else if (init == "c")  { init_ipa = "ts\xCA\xB0"; apical_i = true; }
    else if (init == "s")  { init_ipa = "s"; apical_i = true; }
    else if (init == "j")  { init_ipa = "t\xC9\x95"; palatal_u = true; }
    else if (init == "q")  { init_ipa = "t\xC9\x95\xCA\xB0"; palatal_u = true; }
    else if (init == "x")  { init_ipa = "\xC9\x95"; palatal_u = true; }
    else if (init == "b")  init_ipa = "p";
    else if (init == "p")  init_ipa = "p\xCA\xB0";
    else if (init == "m")  init_ipa = "m";
    else if (init == "f")  init_ipa = "f";
    else if (init == "d")  init_ipa = "t";
    else if (init == "t")  init_ipa = "t\xCA\xB0";
    else if (init == "n")  init_ipa = "n";
    else if (init == "l")  init_ipa = "l";
    else if (init == "g")  init_ipa = "k";
    else if (init == "k")  init_ipa = "k\xCA\xB0";
    else if (init == "h")  init_ipa = "x";
    else if (init == "y") {
        if (fin == "i") { init_ipa = ""; }
        else if (fin == "in" || fin == "ing") { init_ipa = ""; }
        else if (fin == "u") { init_ipa = ""; fin = "v"; }
        else if (fin == "ue" || fin == "uan" || fin == "un") { init_ipa = ""; fin = "v" + fin.substr(1); }
        else { init_ipa = "j"; }
    } else if (init == "w") {
        if (fin == "u") init_ipa = "";
        else init_ipa = "w";
    } else {
        init_ipa = init;
    }

    if (palatal_u && !fin.empty() && fin[0] == 'u') fin[0] = 'v';

    std::string fin_ipa;
    if (fin == "iang")      fin_ipa = "j\xC9\x91\xC5\x8B";
    else if (fin == "iong") fin_ipa = "j\xCA\x8A\xC5\x8B";
    else if (fin == "uang") fin_ipa = "w\xC9\x91\xC5\x8B";
    else if (fin == "ueng") fin_ipa = "w\xC9\x99\xC5\x8B";
    else if (fin == "iao")  fin_ipa = "jau";
    else if (fin == "iou" || fin == "iu") fin_ipa = "jou";
    else if (fin == "ian")  fin_ipa = "j\xC9\x9B""n";
    else if (fin == "uan")  fin_ipa = "wan";
    else if (fin == "van")  fin_ipa = "\xC9\xA5\xC9\x9B""n";
    else if (fin == "uai")  fin_ipa = "wai";
    else if (fin == "uei" || fin == "ui") fin_ipa = "wei";
    else if (fin == "ang")  fin_ipa = "\xC9\x91\xC5\x8B";
    else if (fin == "eng")  fin_ipa = "\xC9\x99\xC5\x8B";
    else if (fin == "ing")  fin_ipa = "i\xC5\x8B";
    else if (fin == "ong")  fin_ipa = "\xCA\x8A\xC5\x8B";
    else if (fin == "ai")   fin_ipa = "ai";
    else if (fin == "ei")   fin_ipa = "ei";
    else if (fin == "ao")   fin_ipa = "au";
    else if (fin == "ou")   fin_ipa = "ou";
    else if (fin == "an")   fin_ipa = "an";
    else if (fin == "en")   fin_ipa = "\xC9\x99""n";
    else if (fin == "in")   fin_ipa = "in";
    else if (fin == "un")   fin_ipa = "w\xC9\x99""n";
    else if (fin == "vn")   fin_ipa = "yn";
    else if (fin == "ia")   fin_ipa = "ja";
    else if (fin == "ie")   fin_ipa = "j\xC9\x9B";
    else if (fin == "ua")   fin_ipa = "wa";
    else if (fin == "uo")   fin_ipa = "w\xC9\x94";
    else if (fin == "ve")   fin_ipa = "\xC9\xA5\xC9\x9B";
    else if (fin == "er")   fin_ipa = "a\xC9\x9A";
    else if (fin == "i")    fin_ipa = apical_i ? "\xC9\xA8" : "i";
    else if (fin == "a")    fin_ipa = "a";
    else if (fin == "o")    fin_ipa = "\xC9\x94";
    else if (fin == "e")    fin_ipa = "\xC9\xA4";
    else if (fin == "u")    fin_ipa = "u";
    else if (fin == "v")    fin_ipa = "y";
    else fin_ipa = fin;

    std::string res = init_ipa + fin_ipa;
    if (tone >= 1 && tone <= 4) res += kToneMark[tone];
    return res;
}

static std::string g2p_zh_to_ipa(const std::string& text) {
    const auto& zh = get_g2p_dictionaries().zh_char;
    static const char* kFallbackSyl[8] = {"pa→", "ti↗", "kɤ↓", "ʂa↘", "li→", "mu↗", "tɕi↓", "xwa↘"};
    std::string out, py_buf;
    int py_tone = 0;
    auto flush_pinyin = [&]() {
        if (py_buf.empty()) return;
        if (!out.empty() && out.back() != ' ') out.push_back(' ');
        out += pinyin_syllable_to_ipa(py_buf, py_tone);
        py_buf.clear();
        py_tone = 0;
    };
    for (size_t i = 0; i < text.size(); ) {
        size_t len = 1u;
        uint32_t cp = utf8_decode_at(text, i, len);
        char pv = 0; int pt = 0;
        if (decode_pinyin_toned_vowel(cp, pv, pt)) {
            py_buf.push_back(pv);
            if (pt > 0) py_tone = pt;
        } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
            py_buf.push_back((char)tolower((int)cp));
        } else if (!py_buf.empty() && cp >= '1' && cp <= '5') {
            py_tone = (cp == '5') ? 0 : (int)(cp - '0');
            flush_pinyin();
        } else if (cp == '\'') {
            flush_pinyin();
        } else {
            flush_pinyin();
            auto it = zh.find(cp);
            if (it != zh.end()) {
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
                out += it->second;
            } else if (is_cjk_terminal_cp(cp)) {
                out.push_back((cp == 0xFF01u) ? '!' : ((cp == 0xFF1Fu) ? '?' : '.'));
            } else if (is_cjk_clause_cp(cp)) {
                out.push_back(',');
            } else if (cp >= 0x4E00u && cp <= 0x9FFFu) {
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
                out += kFallbackSyl[cp & 7u];
            } else if (cp == '.' || cp == ',' || cp == '!' || cp == '?') {
                out.push_back((char)cp);
            }
        }
        i += len;
    }
    flush_pinyin();
    return out;
}

static std::string g2p_ja_to_ipa(const std::string& text) {
    const auto& dict = get_g2p_dictionaries();
    std::string out;
    for (size_t i = 0; i < text.size(); ) {
        size_t len = 1u;
        uint32_t cp = utf8_decode_at(text, i, len);
        uint32_t norm = (cp >= 0x30A1u && cp <= 0x30F6u) ? (cp - 0x60u) : cp; /* Katakana -> Hiragana */
        if (norm == 0x3063u) { /* っ / ッ sokuon gemination */
            out += "Q";
        } else if (cp == 0x30FCu) { /* ー prolonged vowel */
            out += "\xCB\x90";
        } else if (is_cjk_terminal_cp(cp)) {
            out.push_back((cp == 0xFF01u) ? '!' : ((cp == 0xFF1Fu) ? '?' : '.'));
        } else if (is_cjk_clause_cp(cp)) {
            out.push_back(',');
        } else {
            /* Check Yōon (き/ぎ/し/じ/ち/に/ひ/び/ぴ/み/り + ゃ/ゅ/ょ) & Katakana loanword digraphs (ファ/ティ/ディ/ウィ/ヴァ/シェ/ツァ) */
            bool matched_yoon = false;
            if (i + len < text.size()) {
                size_t nlen = 1u;
                uint32_t ncp = utf8_decode_at(text, i + len, nlen);
                uint32_t nn = (ncp >= 0x30A1u && ncp <= 0x30F6u) ? (ncp - 0x60u) : ncp;
                const char* yk = (nn == 0x3083u) ? "ya" : ((nn == 0x3085u) ? "yu" : ((nn == 0x3087u) ? "yo" :
                                 ((nn == 0x3041u) ? "a"  : ((nn == 0x3043u) ? "i"  : ((nn == 0x3045u) ? "u"  :
                                 ((nn == 0x3047u) ? "e"  : ((nn == 0x3049u) ? "o"  : nullptr)))))));
                if (yk) {
                    const char* bk = nullptr;
                    switch (norm) {
                        case 0x304Du: bk = "ki"; break; case 0x304Eu: bk = "gi"; break;
                        case 0x3057u: bk = "si"; break; case 0x3058u: bk = "zi"; break;
                        case 0x3061u: bk = "ti"; break; case 0x3062u: bk = "zi"; break;
                        case 0x306Bu: bk = "ni"; break; case 0x3072u: bk = "hi"; break;
                        case 0x3073u: bk = "bi"; break; case 0x3074u: bk = "pi"; break;
                        case 0x307Fu: bk = "mi"; break; case 0x308Au: bk = "ri"; break;
                        case 0x3075u: bk = "hu"; break; case 0x3066u: bk = "te"; break;
                        case 0x3067u: bk = "de"; break; case 0x3068u: bk = "to"; break;
                        case 0x3069u: bk = "do"; break; case 0x3046u: bk = "u";  break;
                        case 0x3094u: bk = "vu"; break; case 0x3064u: bk = "tu"; break;
                        default: break;
                    }
                    if (bk) {
                        auto yit = dict.ja_yoon.find(std::string(bk) + "+" + yk);
                        if (yit != dict.ja_yoon.end()) {
                            out += yit->second;
                            i += len + nlen;
                            matched_yoon = true;
                        }
                    }
                }
            }
            if (matched_yoon) continue;
            auto kit = dict.ja_kana.find(norm);
            if (kit != dict.ja_kana.end()) {
                out += kit->second;
            } else if (cp >= 0x4E00u && cp <= 0x9FFFu) {
                auto zit = dict.zh_char.find(cp);
                out += (zit != dict.zh_char.end()) ? "ka" : "ko";
            } else if (cp == ' ' || cp == '.' || cp == ',' || cp == '!' || cp == '?') {
                out.push_back((char)cp);
            }
        }
        i += len;
    }
    return out;
}

static std::string g2p_es_to_ipa(const std::string& text) {
    const auto& lex = get_g2p_dictionaries().es_lex;
    std::string out, w;
    auto flush = [&]() {
        if (w.empty()) return;
        if (!out.empty() && out.back() != ' ') out.push_back(' ');
        auto it = lex.find(w);
        if (it != lex.end()) { out += it->second; w.clear(); return; }
        for (size_t i = 0; i < w.size(); ) {
            size_t len = 1u; uint32_t cp = utf8_decode_at(w, i, len);
            if (cp == 0x00F1u || cp == 0x00D1u) { out += "\xC9\xB2"; i += len; continue; } /* ñ -> ɲ */
            if (cp == 0x00E1u || cp == 0x00C1u) { out += "\xCB\x88""a"; i += len; continue; }
            if (cp == 0x00E9u || cp == 0x00C9u) { out += "\xCB\x88""e"; i += len; continue; }
            if (cp == 0x00EDu || cp == 0x00CDu) { out += "\xCB\x88""i"; i += len; continue; }
            if (cp == 0x00F3u || cp == 0x00D3u) { out += "\xCB\x88""o"; i += len; continue; }
            if (cp == 0x00FAu || cp == 0x00DAu) { out += "\xCB\x88""u"; i += len; continue; }
            if (cp == 0x00FCu || cp == 0x00DCu) { out += "w"; i += len; continue; } /* ü in güe/güi */
            char c = (char)cp;
            char nx = (i + 1 < w.size()) ? w[i + 1] : '\0';
            char n2 = (i + 2 < w.size()) ? w[i + 2] : '\0';
            if (c == 'c' && nx == 'h') { out += "\xCA\xA7"; i += 2; }
            else if (c == 'l' && nx == 'l') { out += "\xCA\x8E"; i += 2; }
            else if (c == 'r' && nx == 'r') { out += "r"; i += 2; }
            else if (c == 'q' && nx == 'u') { out += "k"; i += 2; }
            else if (c == 'g' && nx == 'u' && (n2 == 'e' || n2 == 'i')) { out += "\xC9\xA1"; i += 2; }
            else if (c == 'c' && (nx == 'e' || nx == 'i')) { out += "s"; ++i; }
            else if (c == 'c') { out += "k"; ++i; }
            else if (c == 'g' && (nx == 'e' || nx == 'i')) { out += "x"; ++i; }
            else if (c == 'g') { out += "\xC9\xA1"; ++i; }
            else if (c == 'j') { out += "x"; ++i; }
            else if (c == 'h') { ++i; } /* silent h */
            else if (c == 'v') { out += "\xCE\xB2"; ++i; }
            else if (c == 'z') { out += "s"; ++i; }
            else if (c == 'x') { out += "ks"; ++i; }
            else if (c == 'y') { out += (i + 1 == w.size()) ? "i" : "\xCA\x9D"; ++i; }
            else if (c == 'r') { out += (i == 0u) ? "r" : "\xC9\xBE"; ++i; }
            else { out.push_back(c); i += len; }
        }
        w.clear();
    };
    for (size_t i = 0; i < text.size(); ) {
        size_t len = 1u; uint32_t cp = utf8_decode_at(text, i, len);
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || cp >= 0xC0u) {
            if (cp >= 'A' && cp <= 'Z') w.push_back((char)(cp - 'A' + 'a'));
            else w.append(text, i, len);
        } else {
            flush();
            if (cp == '.' || cp == ',' || cp == '!' || cp == '?') out.push_back((char)cp);
        }
        i += len;
    }
    flush();
    return out;
}

static std::string g2p_fr_to_ipa(const std::string& text) {
    const auto& lex = get_g2p_dictionaries().fr_lex;
    std::string out, w;
    auto flush = [&]() {
        if (w.empty()) return;
        if (!out.empty() && out.back() != ' ') out.push_back(' ');
        auto it = lex.find(w);
        if (it != lex.end()) { out += it->second; w.clear(); return; }
        for (size_t i = 0; i < w.size(); ) {
            size_t len = 1u; uint32_t cp = utf8_decode_at(w, i, len);
            if (cp == 0x00E9u || cp == 0x00C9u) { out += "e"; i += len; continue; }
            if (cp == 0x00E8u || cp == 0x00C8u || cp == 0x00EAu || cp == 0x00CAu || cp == 0x00EBu) { out += "\xC9\x9B"; i += len; continue; }
            if (cp == 0x00E0u || cp == 0x00C0u || cp == 0x00E2u || cp == 0x00C2u) { out += "a"; i += len; continue; }
            if (cp == 0x00E7u || cp == 0x00C7u) { out += "s"; i += len; continue; }
            if (cp == 0x00F4u || cp == 0x00D4u) { out += "o"; i += len; continue; }
            if (cp == 0x00FBu || cp == 0x00F9u) { out += "y"; i += len; continue; }
            if (cp == 0x00EEu || cp == 0x00EFu) { out += "i"; i += len; continue; }
            if (cp == 0x0153u || cp == 0x0152u) {
                if (i + len < w.size() && w[i + len] == 'u') { out += "\xC3\xB8"; i += len + 1u; }
                else { out += "\xC5\x93"; i += len; }
                continue;
            }
            char c = (char)cp;
            char nx = (i + 1 < w.size()) ? w[i + 1] : '\0';
            char n2 = (i + 2 < w.size()) ? w[i + 2] : '\0';
            char n3 = (i + 3 < w.size()) ? w[i + 3] : '\0';
            if (c == 'i' && nx == 'l' && n2 == 'l' && n3 == 'e') { out += "ij"; i += 4; }
            else if (c == 'e' && nx == 'a' && n2 == 'u') { out += "o"; i += 3; }
            else if (c == 'c' && nx == 'h') { out += "\xCA\x83"; i += 2; }
            else if (c == 'g' && nx == 'n') { out += "\xC9\xB2"; i += 2; }
            else if (c == 'o' && nx == 'u') { out += "u"; i += 2; }
            else if (c == 'o' && nx == 'i') { out += "wa"; i += 2; }
            else if (c == 'a' && nx == 'u') { out += "o"; i += 2; }
            else if (c == 'e' && nx == 'u') { out += "\xC3\xB8"; i += 2; }
            else if ((c == 'a' || c == 'e') && nx == 'i') { out += "\xC9\x9B"; i += 2; }
            else if ((c == 'a' || c == 'e') && (nx == 'n' || nx == 'm')) { out += "\xC9\x91\xCC\x83"; i += 2; }
            else if (c == 'o' && (nx == 'n' || nx == 'm')) { out += "\xC9\x94\xCC\x83"; i += 2; }
            else if ((c == 'i' || c == 'u') && (nx == 'n' || nx == 'm')) { out += "\xC9\x9B\xCC\x83"; i += 2; }
            else if (c == 'q' && nx == 'u') { out += "k"; i += 2; }
            else if (c == 'p' && nx == 'h') { out += "f"; i += 2; }
            else if (c == 'c') {
                bool soft = (nx == 'e' || nx == 'i' || nx == 'y' || (uint8_t)nx == 0xC3u);
                out.push_back(soft ? 's' : 'k'); ++i;
            }
            else if (c == 'g') {
                bool soft = (nx == 'e' || nx == 'i' || nx == 'y' || (uint8_t)nx == 0xC3u);
                out += soft ? "\xCA\x92" : "\xC9\xA1"; ++i;
            }
            else if (c == 'h') { ++i; }
            else if (c == 'x') { out += "ks"; ++i; }
            else if (c == 'r') { out += "\xCA\x81"; ++i; }
            else if (c == 'j') { out += "\xCA\x92"; ++i; }
            else if (c == 'u') { out += "y"; ++i; }
            else if (i + 1 == w.size() && (c == 'e' || c == 's' || c == 't' || c == 'd') && w.size() > 2) { ++i; }
            else { out.push_back(c); i += len; }
        }
        w.clear();
    };
    for (size_t i = 0; i < text.size(); ) {
        size_t len = 1u; uint32_t cp = utf8_decode_at(text, i, len);
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || cp >= 0xC0u) {
            if (cp >= 'A' && cp <= 'Z') w.push_back((char)(cp - 'A' + 'a'));
            else w.append(text, i, len);
        } else {
            flush();
            if (cp == '.' || cp == ',' || cp == '!' || cp == '?') out.push_back((char)cp);
        }
        i += len;
    }
    flush();
    return out;
}

static std::string g2p_de_to_ipa(const std::string& text) {
    const auto& lex = get_g2p_dictionaries().de_lex;
    std::string out, w;
    auto is_vowel_cp = [](uint32_t cp) {
        return cp == 'a' || cp == 'e' || cp == 'i' || cp == 'o' || cp == 'u' ||
               cp == 0x00E4u || cp == 0x00F6u || cp == 0x00FCu;
    };
    auto flush = [&]() {
        if (w.empty()) return;
        if (!out.empty() && out.back() != ' ') out.push_back(' ');
        auto it = lex.find(w);
        if (it != lex.end()) { out += it->second; w.clear(); return; }
        std::vector<uint32_t> cps;
        for (size_t p = 0; p < w.size(); ) { size_t l = 1u; cps.push_back(utf8_decode_at(w, p, l)); p += l; }
        for (size_t i = 0; i < cps.size(); ) {
            uint32_t c  = cps[i];
            uint32_t n1 = (i + 1u < cps.size()) ? cps[i + 1u] : 0u;
            uint32_t n2 = (i + 2u < cps.size()) ? cps[i + 2u] : 0u;
            uint32_t n3 = (i + 3u < cps.size()) ? cps[i + 3u] : 0u;
            uint32_t pv = (i > 0u) ? cps[i - 1u] : 0u;
            bool at_end = (i + 1u == cps.size());
            if (c == 't' && n1 == 's' && n2 == 'c' && n3 == 'h') { out += "t\xCA\x83"; i += 4u; }
            else if (c == 's' && n1 == 'c' && n2 == 'h') { out += "\xCA\x83"; i += 3u; }
            else if (c == 'c' && n1 == 'h' && n2 == 's') { out += "ks"; i += 3u; }
            else if (c == 'c' && n1 == 'h') {
                bool back_v = (pv == 'a' || pv == 'o' || pv == 'u');
                out += back_v ? "x" : "\xC3\xA7"; /* ach-Laut x vs ich-Laut ç */
                i += 2u;
            }
            else if (c == 'c' && n1 == 'k') { out += "k"; i += 2u; }
            else if (c == 't' && n1 == 'z') { out += "ts"; i += 2u; }
            else if (c == 'p' && n1 == 'h') { out += "f"; i += 2u; }
            else if (c == 'q' && n1 == 'u') { out += "kv"; i += 2u; }
            else if (c == 'n' && n1 == 'g') { out += "\xC5\x8B"; i += 2u; }
            else if (c == 'n' && n1 == 'k') { out += "\xC5\x8B""k"; i += 2u; }
            else if (i == 0u && c == 's' && (n1 == 'p' || n1 == 't')) {
                out += "\xCA\x83"; out.push_back((char)n1); i += 2u;
            }
            else if ((c == 'e' || c == 'a') && n1 == 'i') { out += "a\xC9\xAA"; i += 2u; }
            else if ((c == 'e' || c == 0x00E4u) && n1 == 'u') { out += "\xC9\x94\xCA\x8F"; i += 2u; }
            else if (c == 'a' && n1 == 'u') { out += "a\xCA\x8A"; i += 2u; }
            else if (c == 'i' && n1 == 'e') { out += "i\xCB\x90"; i += 2u; }
            else if (c == 0x00E4u) { out += "\xC9\x9B"; ++i; } /* ä -> ɛ */
            else if (c == 0x00F6u) { out += "\xC3\xB8"; ++i; } /* ö -> ø */
            else if (c == 0x00FCu) { out += "y"; ++i; }        /* ü -> y */
            else if (c == 0x00DFu) { out += "s"; ++i; }        /* ß -> s */
            else if (c == 'v') { out += "f"; ++i; }
            else if (c == 'w') { out += "v"; ++i; }
            else if (c == 'z') { out += "ts"; ++i; }
            else if (c == 'r') { out += "\xCA\x81"; ++i; }
            else if (c == 'x') { out += "ks"; ++i; }
            else if (c == 'c') {
                out += (n1 == 'e' || n1 == 'i' || n1 == 0x00E4u || n1 == 0x00F6u) ? "ts" : "k";
                ++i;
            }
            else if (c == 's') {
                if (n1 == 's') { out += "s"; i += 2u; }
                else { out += is_vowel_cp(n1) ? "z" : "s"; ++i; }
            }
            else if (c == 'h' && i > 0u && is_vowel_cp(pv) && !is_vowel_cp(n1)) {
                out += "\xCB\x90"; ++i; /* Dehnungs-h */
            }
            else if (at_end && cps.size() > 1u && (c == 'b' || c == 'd' || c == 'g')) {
                out.push_back(c == 'b' ? 'p' : (c == 'd' ? 't' : 'k')); /* Auslautverhärtung */
                ++i;
            }
            else if (c == 'g') { out += "\xC9\xA1"; ++i; }
            else {
                if (c < 0x80u) out.push_back((char)c);
                if (!is_vowel_cp(c) && n1 == c) i += 2u;
                else ++i;
            }
        }
        w.clear();
    };
    for (size_t i = 0; i < text.size(); ) {
        size_t len = 1u; uint32_t cp = utf8_decode_at(text, i, len);
        if (cp == 0x00C4u) { w += "\xC3\xA4"; }       /* Ä -> ä */
        else if (cp == 0x00D6u) { w += "\xC3\xB6"; }  /* Ö -> ö */
        else if (cp == 0x00DCu) { w += "\xC3\xBC"; }  /* Ü -> ü */
        else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
                 cp == 0x00E4u || cp == 0x00F6u || cp == 0x00FCu || cp == 0x00DFu) {
            if (cp >= 'A' && cp <= 'Z') w.push_back((char)(cp - 'A' + 'a'));
            else w.append(text, i, len);
        } else {
            flush();
            if (cp == '.' || cp == ',' || cp == '!' || cp == '?') out.push_back((char)cp);
        }
        i += len;
    }
    flush();
    return out;
}

static bool has_hangul_codepoint(const std::string& text) {
    for (size_t i = 0; i < text.size(); ) {
        size_t len = 1u;
        uint32_t cp = utf8_decode_at(text, i, len);
        if ((cp >= 0xAC00u && cp <= 0xD7A3u) || (cp >= 0x3131u && cp <= 0x318Eu) || (cp >= 0x1100u && cp <= 0x11FFu)) {
            return true;
        }
        i += len;
    }
    return false;
}

static std::string g2p_ko_to_ipa(const std::string& text) {
    /* Clean-room Hangul Syllable (U+AC00..U+D7A3 -> Choseong/Jungseong/Jongseong) + Liaison to IPA */
    static const char* kJungIpa[21] = {
        "a",            /* 0: ㅏ */
        "\xC9\x9B",     /* 1: ㅐ (ɛ) */
        "ja",           /* 2: ㅑ */
        "j\xC9\x9B",    /* 3: ㅒ (jɛ) */
        "\xCA\x8C",     /* 4: ㅓ (ʌ) */
        "e",            /* 5: ㅔ */
        "j\xCA\x8C",    /* 6: ㅕ (jʌ) */
        "je",           /* 7: ㅖ */
        "o",            /* 8: ㅗ */
        "wa",           /* 9: ㅘ */
        "w\xC9\x9B",    /* 10: ㅙ (wɛ) */
        "we",           /* 11: ㅚ */
        "jo",           /* 12: ㅛ */
        "u",            /* 13: ㅜ */
        "w\xCA\x8C",    /* 14: ㅝ (wʌ) */
        "we",           /* 15: ㅞ */
        "wi",           /* 16: ㅟ */
        "ju",           /* 17: ㅠ */
        "\xC9\xAF",     /* 18: ㅡ (ɯ) */
        "\xC9\xAFi",    /* 19: ㅢ (ɯi) */
        "i"             /* 20: ㅣ */
    };
    /* Neutralized coda IPA (when not resyllabified into following silent onset ㅇ) */
    static const char* kJongCodaIpa[28] = {
        "",   "k", "k", "k", "n", "n", "n", "t",
        "l",  "k", "m", "l", "l", "l", "p", "l",
        "m",  "p", "p", "t", "t", "\xC5\x8B", "t", "t",
        "k",  "t", "p", "t"
    };
    /* Liaison residual coda + resyllabified onset (0..18 choseong index) when followed by silent onset ㅇ (cho == 11) */
    struct KoLiaison { const char* rem_coda; int next_cho; };
    static const KoLiaison kJongLiaison[28] = {
        {"", 11},  {"", 0},   {"", 1},   {"k", 9},  {"", 2},   {"n", 12}, {"", 2},   {"", 3},
        {"", 5},   {"l", 0},  {"l", 6},  {"l", 7},  {"l", 9},  {"l", 16}, {"l", 17}, {"", 5},
        {"", 6},   {"", 7},   {"p", 9},  {"", 9},   {"", 10},  {"\xC5\x8B", 11}, {"", 12}, {"", 14},
        {"", 15},  {"", 16},  {"", 17},  {"", 11}
    };
    auto emit_cho = [](uint32_t cho, uint32_t jung, bool voiced_ctx) -> const char* {
        bool palatal = (jung == 2u || jung == 6u || jung == 12u || jung == 17u || jung == 20u);
        switch (cho) {
            case 0:  return voiced_ctx ? "\xC9\xA1" : "k";      /* ㄱ: k / ɡ */
            case 1:  return "kk";                               /* ㄲ */
            case 2:  return "n";                                /* ㄴ */
            case 3:  return voiced_ctx ? "d" : "t";             /* ㄷ */
            case 4:  return "tt";                               /* ㄸ */
            case 5:  return voiced_ctx ? "\xC9\xBE" : "l";      /* ㄹ: l / ɾ */
            case 6:  return "m";                                /* ㅁ */
            case 7:  return voiced_ctx ? "b" : "p";             /* ㅂ */
            case 8:  return "pp";                               /* ㅃ */
            case 9:  return palatal ? "\xC9\x95" : "s";         /* ㅅ: s / ɕ */
            case 10: return palatal ? "\xC9\x95\xC9\x95" : "ss";/* ㅆ */
            case 11: return "";                                 /* ㅇ (silent onset) */
            case 12: return voiced_ctx ? "d\xCA\x91" : "t\xC9\x95"; /* ㅈ: tɕ / dʑ */
            case 13: return "tt\xC9\x95";                       /* ㅉ */
            case 14: return "t\xC9\x95h";                       /* ㅊ */
            case 15: return "kh";                               /* ㅋ */
            case 16: return "th";                               /* ㅌ */
            case 17: return "ph";                               /* ㅍ */
            case 18: return "h";                                /* ㅎ */
            default: return "";
        }
    };

    std::vector<uint32_t> cps;
    for (size_t i = 0; i < text.size(); ) {
        size_t len = 1u;
        cps.push_back(utf8_decode_at(text, i, len));
        i += len;
    }

    std::string out, ascii_buf;
    auto flush_ascii = [&]() {
        if (ascii_buf.empty()) return;
        std::string en = simple_english_to_ipa(ascii_buf);
        if (!en.empty()) {
            if (!out.empty() && out.back() != ' ') out.push_back(' ');
            out += en;
        }
        ascii_buf.clear();
    };

    int carry_cho = -1;
    bool prev_voiced = false;
    for (size_t i = 0; i < cps.size(); ++i) {
        uint32_t cp = cps[i];
        if (cp >= 0xAC00u && cp <= 0xD7A3u) {
            flush_ascii();
            uint32_t s = cp - 0xAC00u;
            uint32_t cho  = s / 588u;
            uint32_t jung = (s % 588u) / 28u;
            uint32_t jong = s % 28u;
            if (carry_cho >= 0 && cho == 11u) {
                cho = (uint32_t)carry_cho;
            }
            carry_cho = -1;

            out += emit_cho(cho, jung, prev_voiced);
            out += kJungIpa[jung];

            bool next_is_silent_onset = false;
            if (i + 1u < cps.size() && cps[i + 1u] >= 0xAC00u && cps[i + 1u] <= 0xD7A3u) {
                uint32_t ns = cps[i + 1u] - 0xAC00u;
                if ((ns / 588u) == 11u) next_is_silent_onset = true;
            }
            if (jong > 0u) {
                if (next_is_silent_onset && kJongLiaison[jong].next_cho != 11) {
                    out += kJongLiaison[jong].rem_coda;
                    carry_cho = kJongLiaison[jong].next_cho;
                    prev_voiced = true;
                } else {
                    out += kJongCodaIpa[jong];
                    /* Voiced codas (n, l, m, ŋ) voice the following lax stop */
                    const char* cd = kJongCodaIpa[jong];
                    prev_voiced = (cd[0] == 'n' || cd[0] == 'l' || cd[0] == 'm' || (uint8_t)cd[0] == 0xC5u);
                }
            } else {
                prev_voiced = true;
            }
        } else if (cp >= 0x3131u && cp <= 0x3163u) {
            flush_ascii();
            carry_cho = -1;
            /* Standalone Hangul compatibility jamo fallback */
            if (cp == 0x3131u) out += "k";
            else if (cp == 0x3134u) out += "n";
            else if (cp == 0x3137u) out += "t";
            else if (cp == 0x3139u) out += "l";
            else if (cp == 0x3141u) out += "m";
            else if (cp == 0x3142u) out += "p";
            else if (cp == 0x3145u) out += "s";
            else if (cp == 0x3147u) out += "\xC5\x8B";
            else if (cp == 0x3148u) out += "t\xC9\x95";
            else if (cp == 0x314Bu) out += "kh";
            else if (cp == 0x314Cu) out += "th";
            else if (cp == 0x314Du) out += "ph";
            else if (cp == 0x314Eu) out += "h";
            else if (cp == 0x314Fu) out += "a";
            else if (cp == 0x3153u) out += "\xCA\x8C";
            else if (cp == 0x3157u) out += "o";
            else if (cp == 0x315Cu) out += "u";
            else if (cp == 0x3161u) out += "\xC9\xAF";
            else if (cp == 0x3163u) out += "i";
            prev_voiced = false;
        } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9')) {
            carry_cho = -1;
            prev_voiced = false;
            ascii_buf.push_back((char)cp);
        } else {
            flush_ascii();
            carry_cho = -1;
            prev_voiced = false;
            if (cp == ' ' || cp == '\t' || cp == '\n') {
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
            } else if (cp == '.' || cp == ',' || cp == '!' || cp == '?' || cp == ';' || cp == ':') {
                out.push_back((char)cp);
            } else if (cp == 0x3002u) out.push_back('.');
            else if (cp == 0xFF01u) out.push_back('!');
            else if (cp == 0xFF1Fu) out.push_back('?');
            else if (cp == 0xFF0Cu || cp == 0x3001u) out.push_back(',');
        }
    }
    flush_ascii();
    return out;
}

static std::string g2p_to_ipa(const std::string& text, const std::string& lang) {
    if (text.size() >= 2 && text.front() == '/' && text.back() == '/') return text.substr(1, text.size() - 2);
    if (lang == "ko" || lang == "kr" || lang == "ko-kr" || has_hangul_codepoint(text)) return g2p_ko_to_ipa(text);
    if (lang == "zh" || lang == "zh-cn" || lang == "cmn") return g2p_zh_to_ipa(text);
    if (lang == "ja" || lang == "jp" || lang == "ja-jp") return g2p_ja_to_ipa(text);
    if (lang == "es" || lang == "es-es") return g2p_es_to_ipa(text);
    if (lang == "fr" || lang == "fr-fr") return g2p_fr_to_ipa(text);
    if (lang == "de" || lang == "de-de") return g2p_de_to_ipa(text);
    return simple_english_to_ipa(text);
}

/* Strict <= 510 phoneme sub-chunking (seq_len <= 512, matching ALBERT position_embeddings 512 rows!) */
static std::vector<std::vector<uint32_t>> encode_and_subchunk_ids(
    const std::vector<std::string>& raw_chunks,
    const std::string& lang,
    const std::unordered_map<std::string, uint32_t>& vocab,
    uint32_t max_phonemes = 510u)
{
    max_phonemes = std::max(1u, std::min(510u, max_phonemes));
    std::vector<std::vector<uint32_t>> out;
    struct PhonTok { uint32_t id; uint8_t brk; }; /* brk: 1=ipa, 2=space, 3=clause */

    auto char_brk_tier = [](const std::string& ch) -> uint8_t {
        if (ch == "." || ch == "!" || ch == "?" || ch == ";" || ch == ":" || ch == "," ||
            ch == "\xE3\x80\x82" || ch == "\xEF\xBC\x81" || ch == "\xEF\xBC\x9F" ||
            ch == "\xEF\xBC\x9B" || ch == "\xEF\xBC\x8C" || ch == "\xE3\x80\x81") return 3u;
        if (ch == " " || ch == "\t" || ch == "\n") return 2u;
        return 1u;
    };

    for (const auto& ck : raw_chunks) {
        std::string ipa = g2p_to_ipa(ck, lang);
        std::vector<PhonTok> toks;
        for (size_t i = 0; i < ipa.size(); ) {
            uint8_t c0 = (uint8_t)ipa[i];
            size_t len = utf8_char_len(c0);
            if (i + len > ipa.size()) break;
            std::string ch = ipa.substr(i, len);
            uint8_t tier = char_brk_tier(ch);
            auto it = vocab.find(ch);
            if (it != vocab.end()) {
                toks.push_back({ it->second, tier });
            } else if (tier > 1u && !toks.empty()) {
                toks.back().brk = std::max(toks.back().brk, tier);
            }
            i += len;
        }
        size_t pos = 0u;
        while (pos < toks.size()) {
            size_t rem = toks.size() - pos;
            size_t take = rem;
            if (rem > max_phonemes) {
                take = max_phonemes;
                size_t search_lo = pos + std::min<size_t>(max_phonemes / 2u, max_phonemes - 1u);
                size_t best_clause = 0u, best_space = 0u;
                for (size_t j = pos + max_phonemes; j > search_lo; --j) {
                    uint8_t b = toks[j - 1u].brk;
                    if (b == 3u && best_clause == 0u) best_clause = j;
                    else if (b == 2u && best_space == 0u) best_space = j;
                }
                if (best_clause == 0u && best_space == 0u) {
                    for (size_t j = search_lo; j > pos; --j) {
                        uint8_t b = toks[j - 1u].brk;
                        if (b == 3u && best_clause == 0u) best_clause = j;
                        else if (b == 2u && best_space == 0u) best_space = j;
                    }
                }
                if (best_clause > pos) take = best_clause - pos;
                else if (best_space > pos) take = best_space - pos;
            }
            std::vector<uint32_t> cids;
            cids.reserve(take + 2u);
            cids.push_back(0u);
            for (size_t j = 0; j < take; ++j) cids.push_back(toks[pos + j].id);
            cids.push_back(0u);
            if (cids.size() >= 3u) out.push_back(std::move(cids));
            pos += take;
        }
    }
    return out;
}

/* Load Kokoro voice pack (.safetensors, .npy, or raw float32 .bin; supports 'v1+v2' blending) with fail-fast validation */
static bool load_single_kokoro_voice_file(const std::string& path, uint32_t S_dim, std::vector<float>& out, std::string& err) {
    out.clear();
    const size_t row_floats = 2u * (size_t)S_dim;
    auto ends_with = [](const std::string& s, const char* sfx) {
        size_t l = strlen(sfx);
        return s.size() >= l && s.compare(s.size() - l, l, sfx) == 0;
    };
    if (ends_with(path, ".safetensors")) {
        BeAudioSafetensors vst;
        if (!vst.open(path) || vst.map.empty() || !vst.read_f32(vst.map.begin()->first, out)) {
            err = "Kokoro: failed reading safetensors voice pack '" + path + "'";
            return false;
        }
    } else if (ends_with(path, ".npy")) {
        FILE* fp = fopen(path.c_str(), "rb");
        if (!fp) { err = "Kokoro: cannot open npy voice pack '" + path + "'"; return false; }
        uint8_t pre[10];
        if (fread(pre, 1, 10, fp) != 10 || memcmp(pre, "\x93NUMPY", 6) != 0) {
            fclose(fp);
            err = "Kokoro: invalid .npy header in '" + path + "'";
            return false;
        }
        uint8_t major = pre[6];
        uint32_t hlen = 0u;
        if (major == 1u) {
            hlen = (uint32_t)pre[8] | ((uint32_t)pre[9] << 8);
        } else {
            uint8_t h2[2];
            if (fread(h2, 1, 2, fp) != 2) { fclose(fp); err = "Kokoro: truncated .npy v2 header in '" + path + "'"; return false; }
            hlen = (uint32_t)pre[8] | ((uint32_t)pre[9] << 8) | ((uint32_t)h2[0] << 16) | ((uint32_t)h2[1] << 24);
        }
        std::string hdr(hlen, '\0');
        if (hlen == 0u || hlen > 65536u || fread(&hdr[0], 1, hlen, fp) != hlen) {
            fclose(fp);
            err = "Kokoro: malformed .npy metadata in '" + path + "'";
            return false;
        }
        bool is_f32 = (hdr.find("<f4") != std::string::npos || hdr.find("|f4") != std::string::npos || hdr.find("'f4'") != std::string::npos);
        bool is_f16 = (!is_f32 && (hdr.find("<f2") != std::string::npos || hdr.find("'f2'") != std::string::npos));
        if (!is_f32 && !is_f16) {
            fclose(fp);
            err = "Kokoro: unsupported .npy dtype in '" + path + "' (expected float32 '<f4' or float16 '<f2')";
            return false;
        }
        long data_off = ftell(fp);
        fseek(fp, 0, SEEK_END);
        long end_off = ftell(fp);
        fseek(fp, data_off, SEEK_SET);
        if (end_off <= data_off) { fclose(fp); err = "Kokoro: empty .npy payload in '" + path + "'"; return false; }
        size_t nbytes = (size_t)(end_off - data_off);
        if (is_f32) {
            if ((nbytes % 4u) != 0u) { fclose(fp); err = "Kokoro: unaligned float32 .npy payload in '" + path + "'"; return false; }
            out.resize(nbytes / 4u);
            if (fread(out.data(), 4, out.size(), fp) != out.size()) { fclose(fp); return false; }
        } else {
            if ((nbytes % 2u) != 0u) { fclose(fp); err = "Kokoro: unaligned float16 .npy payload in '" + path + "'"; return false; }
            std::vector<uint16_t> h16(nbytes / 2u);
            if (fread(h16.data(), 2, h16.size(), fp) != h16.size()) { fclose(fp); return false; }
            out.resize(h16.size());
            for (size_t i = 0; i < h16.size(); ++i) { __fp16 hv; memcpy(&hv, &h16[i], 2); out[i] = (float)hv; }
        }
        fclose(fp);
    } else {
        /* Raw float32 .bin voice pack */
        FILE* fp = fopen(path.c_str(), "rb");
        if (!fp) { err = "Kokoro: cannot open bin voice pack '" + path + "'"; return false; }
        fseek(fp, 0, SEEK_END);
        long fsz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        if (fsz <= 0 || ((size_t)fsz % 4u) != 0u) {
            fclose(fp);
            err = "Kokoro: invalid float32 .bin voice pack size in '" + path + "'";
            return false;
        }
        out.resize((size_t)fsz / 4u);
        if (fread(out.data(), 4, out.size(), fp) != out.size()) { fclose(fp); return false; }
        fclose(fp);
    }
    if (out.size() < row_floats || (out.size() % row_floats) != 0u) {
        err = "Kokoro: voice pack '" + path + "' has " + std::to_string(out.size()) +
              " floats (expected non-zero multiple of " + std::to_string(row_floats) + ")";
        return false;
    }
    return true;
}

static bool load_kokoro_voice_pack(const std::string& model_dir, const std::string& voice_spec, uint32_t S_dim,
                                   std::vector<float>& out_pack, std::string& err_out)
{
    out_pack.clear();
    err_out.clear();
    auto trim_ws = [](const std::string& s) -> std::string {
        size_t b = 0u, e = s.size();
        while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
        while (e > b && (s[e - 1u] == ' ' || s[e - 1u] == '\t' || s[e - 1u] == '\r' || s[e - 1u] == '\n')) --e;
        return s.substr(b, e - b);
    };
    std::string spec = trim_ws(voice_spec);
    if (spec.empty()) {
        err_out = "Kokoro: empty --voice name";
        return false;
    }
    auto file_exists = [](const std::string& p) -> bool {
        FILE* f = fopen(p.c_str(), "rb");
        if (f) { fclose(f); return true; }
        return false;
    };

    /* Parse comma- or '+'-separated weighted voice blend specs:
     *   "af_heart" | "af_heart+af_bella" | "af_heart:0.6,af_bella:0.4" | "af_heart:3,af_bella:1" */
    struct VoiceComp { std::string name; double weight; };
    std::vector<VoiceComp> comps;
    size_t p = 0u;
    while (p <= spec.size()) {
        size_t sep = spec.find_first_of(",+", p);
        std::string raw_tok = (sep == std::string::npos) ? spec.substr(p) : spec.substr(p, sep - p);
        std::string tok = trim_ws(raw_tok);
        if (tok.empty()) {
            err_out = "Kokoro: empty voice entry in --voice specification '" + voice_spec + "'";
            return false;
        }
        std::string vn = tok;
        double wt = 1.0;
        size_t colon = tok.rfind(':');
        if (colon != std::string::npos) {
            vn = trim_ws(tok.substr(0, colon));
            std::string wstr = trim_ws(tok.substr(colon + 1u));
            if (vn.empty() || wstr.empty()) {
                err_out = "Kokoro: malformed weighted voice entry '" + tok + "' in --voice '" + voice_spec + "'";
                return false;
            }
            char* endp = nullptr;
            wt = strtod(wstr.c_str(), &endp);
            if (endp == wstr.c_str() || *endp != '\0' || !std::isfinite(wt) || wt < 0.0) {
                err_out = "Kokoro: invalid blend weight '" + wstr + "' for voice '" + vn + "'";
                return false;
            }
        }
        comps.push_back({ vn, wt });
        if (sep == std::string::npos) break;
        p = sep + 1u;
    }
    if (comps.empty()) {
        err_out = "Kokoro: invalid --voice specification '" + voice_spec + "'";
        return false;
    }
    double sum_w = 0.0;
    for (const auto& c : comps) sum_w += c.weight;
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) {
        err_out = "Kokoro: total voice blend weight must be positive in '" + voice_spec + "'";
        return false;
    }

    std::vector<std::vector<float>> loaded_packs;
    loaded_packs.reserve(comps.size());
    for (const auto& comp : comps) {
        const std::string& vn = comp.name;
        std::vector<std::string> cands;
        bool has_ext = (vn.size() > 4u && (vn.substr(vn.size() - 4u) == ".bin" || vn.substr(vn.size() - 4u) == ".npy")) ||
                       (vn.size() > 12u && vn.substr(vn.size() - 12u) == ".safetensors");
        if (has_ext) {
            cands.push_back(vn);
            cands.push_back(model_dir + "/voices/" + vn);
            cands.push_back(model_dir + "/" + vn);
        } else {
            for (const char* ext : { ".safetensors", ".npy", ".bin" }) {
                cands.push_back(model_dir + "/voices/" + vn + ext);
            }
            for (const char* ext : { ".safetensors", ".npy", ".bin" }) {
                cands.push_back(model_dir + "/" + vn + ext);
            }
        }
        std::string found;
        for (const auto& c : cands) {
            if (file_exists(c)) { found = c; break; }
        }
        if (found.empty()) {
            err_out = "Kokoro: requested voice pack '" + vn + "' could not be opened (checked " +
                      model_dir + "/voices/" + vn + ".{safetensors,npy,bin})";
            return false;
        }
        std::vector<float> cur;
        if (!load_single_kokoro_voice_file(found, S_dim, cur, err_out)) return false;
        loaded_packs.push_back(std::move(cur));
    }
    size_t min_sz = loaded_packs[0].size();
    for (const auto& pk : loaded_packs) min_sz = std::min(min_sz, pk.size());
    std::vector<double> accum(min_sz, 0.0);
    for (size_t k = 0; k < loaded_packs.size(); ++k) {
        double nw = comps[k].weight / sum_w;
        const auto& pk = loaded_packs[k];
        for (size_t i = 0; i < min_sz; ++i) accum[i] += (double)pk[i] * nw;
    }
    out_pack.resize(min_sz);
    for (size_t i = 0; i < min_sz; ++i) out_pack[i] = (float)accum[i];
    return true;
}

static bool write_wav_24k_pcm16(const std::string& path, const std::vector<float>& pcm) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    uint32_t sr = 24000u, n = (uint32_t)pcm.size(), data_sz = n * 2u, riff_sz = 36u + data_sz;
    uint16_t fmt = 1u, ch = 1u, blk = 2u, bps = 16u;
    uint32_t fmt_sz = 16u, byte_rate = sr * 2u;
    fwrite("RIFF", 1, 4, f); fwrite(&riff_sz, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f);
    fwrite(&fmt_sz, 4, 1, f); fwrite(&fmt, 2, 1, f); fwrite(&ch, 2, 1, f);
    fwrite(&sr, 4, 1, f); fwrite(&byte_rate, 4, 1, f); fwrite(&blk, 2, 1, f); fwrite(&bps, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data_sz, 4, 1, f);
    std::vector<int16_t> s16(n);
    for (uint32_t i = 0; i < n; ++i) {
        float v = std::max(-1.0f, std::min(1.0f, pcm[i]));
        s16[i] = (int16_t)lroundf(v * 32767.0f);
    }
    fwrite(s16.data(), 2, n, f);
    fclose(f);
    return true;
}

/* Clean-Room RIFF/WAVE Reference Audio Decoder for TTS Voice Conditioning (--ref-audio <wav>):
 * Supports PCM 8/16/24/32 + IEEE Float32/64 + WAVE_FORMAT_EXTENSIBLE (0xFFFE), arbitrary RIFF chunks,
 * mono/stereo output, arbitrary sample-rate resampling (default 24 kHz), and peak ceiling guard. */
struct BeTtsRefAudio {
    uint32_t sample_rate = 0u;
    uint32_t channels    = 0u;
    uint32_t src_rate    = 0u;
    uint16_t src_bits    = 0u;
    uint16_t src_fmt     = 0u;
    std::vector<float> pcm;
};

static bool be_tts_decode_riff_wave_bytes(
    const uint8_t* buf, size_t len, uint32_t target_sr, bool want_stereo, BeTtsRefAudio& out)
{
    out = BeTtsRefAudio{};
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
    const uint32_t bps = bits_per_sample / 8u;
    const size_t frame_bytes = (size_t)bps * (size_t)channels;
    const size_t frames = data_bytes / frame_bytes;
    if (frames == 0u || frames > (1ULL << 28)) return false;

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
    float peak = 0.0f;
    for (float v : dec) peak = std::max(peak, fabsf(v));
    if (peak > 1.0f) {
        float inv = 0.99f / peak;
        for (float& v : dec) v *= inv;
    }
    out.sample_rate = eff_sr;
    out.channels = out_ch;
    out.src_rate = sr;
    out.src_bits = bits_per_sample;
    out.src_fmt = audio_fmt;
    out.pcm.swap(dec);
    return !out.pcm.empty();
}

static bool be_tts_load_ref_audio_wav(const std::string& path, uint32_t target_sr, bool want_stereo, BeTtsRefAudio& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 44 || sz > (256L << 20)) { fclose(f); return false; }
    std::vector<uint8_t> buf((size_t)sz);
    bool rd = (fread(buf.data(), 1, buf.size(), f) == buf.size());
    fclose(f);
    return rd && be_tts_decode_riff_wave_bytes(buf.data(), buf.size(), target_sr, want_stereo, out);
}

static std::string find_kokoro_weights(const std::string& dir) {
    for (const char* f : { "kokoro-v1_0.safetensors", "model.safetensors" }) {
        std::string p = dir + "/" + f;
        FILE* fp = fopen(p.c_str(), "rb");
        if (fp) { fclose(fp); return p; }
    }
    return dir + "/kokoro-v1_0.safetensors";
}

static std::unordered_map<std::string, uint32_t> load_kokoro_vocab(const std::string& cfg_path) {
    std::unordered_map<std::string, uint32_t> v;
    std::ifstream ifs(cfg_path);
    if (!ifs.is_open() || !ifs.good()) return v;
    std::stringstream ss; ss << ifs.rdbuf();
    std::string s = ss.str();
    size_t pos = s.find("\"vocab\"");
    if (pos == std::string::npos) return v;
    pos = s.find('{', pos);
    if (pos == std::string::npos) return v;
    ++pos;
    while (pos < s.size()) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t' || s[pos] == ',')) ++pos;
        if (pos >= s.size() || s[pos] == '}') break;
        if (s[pos] != '"') { ++pos; continue; }
        ++pos;
        std::string k;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                ++pos;
                if (s[pos] == 'u' && pos + 4 < s.size()) {
                    unsigned int cp = (unsigned int)strtoul(s.substr(pos + 1, 4).c_str(), nullptr, 16);
                    if (cp < 0x80u) k.push_back((char)cp);
                    else if (cp < 0x800u) { k.push_back((char)(0xC0u | (cp >> 6u))); k.push_back((char)(0x80u | (cp & 0x3Fu))); }
                    else { k.push_back((char)(0xE0u | (cp >> 12u))); k.push_back((char)(0x80u | ((cp >> 6u) & 0x3Fu))); k.push_back((char)(0x80u | (cp & 0x3Fu))); }
                    pos += 4;
                } else k.push_back(s[pos]);
            } else k.push_back(s[pos]);
            ++pos;
        }
        if (pos < s.size()) ++pos;
        while (pos < s.size() && s[pos] != ':') ++pos;
        if (pos < s.size()) ++pos;
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
        char* ep = nullptr;
        unsigned long id = strtoul(s.c_str() + pos, &ep, 10);
        if (ep > s.c_str() + pos) { v[k] = (uint32_t)id; pos = (size_t)(ep - s.c_str()); }
    }
    return v;
}

static bool load_weight_norm(const BeAudioSafetensors& st, const std::string& pfx, std::vector<uint64_t>& shape, std::vector<float>& out) {
    std::string gn = pfx + ".weight_g", vn = pfx + ".weight_v";
    if (st.map.count(gn) && st.map.count(vn)) {
        std::vector<float> g, v;
        if (!st.read_f32(gn, g) || !st.read_f32(vn, v)) return false;
        shape = st.map.at(vn).shape;
        size_t dim0 = shape[0], stride = v.size() / dim0;
        out.resize(v.size());
        for (size_t i = 0; i < dim0; ++i) {
            double nsq = 0.0;
            for (size_t j = 0; j < stride; ++j) nsq += (double)v[i * stride + j] * v[i * stride + j];
            double sc = (double)g[i] / std::max(sqrt(nsq), 1e-12);
            for (size_t j = 0; j < stride; ++j) out[i * stride + j] = (float)((double)v[i * stride + j] * sc);
        }
        return true;
    }
    if (!st.map.count(pfx + ".weight")) return false;
    shape = st.map.at(pfx + ".weight").shape;
    return st.read_f32(pfx + ".weight", out);
}

static bool load_kokoro_vocab_checked(
    const std::string& model_dir,
    std::unordered_map<std::string, uint32_t>& vocab_out,
    std::string& err_out)
{
    vocab_out.clear();
    const std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs.is_open() || !ifs.good()) {
        err_out = "Kokoro: missing or invalid config.json / empty vocab in " + model_dir;
        return false;
    }
    ifs.close();
    vocab_out = load_kokoro_vocab(cfg_path);
    if (vocab_out.empty()) {
        err_out = "Kokoro: missing or invalid config.json / empty vocab in " + model_dir;
        return false;
    }
    return true;
}

static int run_kokoro_tts(MtlTtsCtx& ctx, const std::string& model_dir, const std::string& text,
                          const std::string& voice_name, const std::string& lang, float speed,
                          const std::string& out_wav, bool stream_frames, bool profile_ms,
                          bool metal_aot_on = true)
{
    /* Fail fast BEFORE Metal device / AOT metallib init or any weight allocation if config.json is missing/invalid */
    std::unordered_map<std::string, uint32_t> vocab;
    std::string cfg_err;
    if (!load_kokoro_vocab_checked(model_dir, vocab, cfg_err)) {
        fprintf(stderr, "%s\n", cfg_err.c_str());
        return 1;
    }
    if (!ctx.dev && !ctx.init(metal_aot_on)) {
        fprintf(stderr, "Metal TTS init failed\n");
        return 1;
    }
    auto t_ld0 = std::chrono::steady_clock::now();
    (void)warmup_g2p_dictionaries();
    BeAudioSafetensors st;
    if (!st.open(find_kokoro_weights(model_dir))) { fprintf(stderr, "Kokoro: cannot open weights\n"); return 1; }
    uint64_t wt = 0;

    auto up_f32 = [&](const std::string& n) -> id<MTLBuffer> {
        std::vector<float> v;
        if (!st.read_f32(n, v)) { fprintf(stderr, "Kokoro missing: %s\n", n.c_str()); exit(1); }
        wt += v.size() * 4;
        return [ctx.dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
    };
    auto ld_gpu_lin = [&](const std::string& pfx) -> TtsLin {
        std::vector<float> w, b;
        if (!st.read_f32(pfx + ".weight", w)) { fprintf(stderr, "Kokoro missing: %s.weight\n", pfx.c_str()); exit(1); }
        const auto& sh = st.map.at(pfx + ".weight").shape;
        bool hb = st.read_f32(pfx + ".bias", b);
        return ctx.make_lin(w, hb ? &b : nullptr, (uint32_t)sh[0], (uint32_t)sh[1], wt);
    };
    auto ld_cpu_lin = [&](const std::string& pfx) -> CpuLin {
        CpuLin L;
        if (!st.read_f32(pfx + ".weight", L.w)) { fprintf(stderr, "Kokoro missing: %s.weight\n", pfx.c_str()); exit(1); }
        const auto& sh = st.map.at(pfx + ".weight").shape;
        L.out_d = (uint32_t)sh[0]; L.in_d = (uint32_t)sh[1];
        if (!st.read_f32(pfx + ".bias", L.b)) L.b.assign(L.out_d, 0.0f);
        wt += (L.w.size() + L.b.size()) * 4;
        return L;
    };
    auto ld_bilstm = [&](const std::string& pfx) -> CpuBiLstm {
        CpuBiLstm L;
        std::vector<float> bif, bhf, bir, bhr;
        st.read_f32(pfx + ".weight_ih_l0", L.wih_f); st.read_f32(pfx + ".weight_hh_l0", L.whh_f);
        st.read_f32(pfx + ".bias_ih_l0", bif);       st.read_f32(pfx + ".bias_hh_l0", bhf);
        st.read_f32(pfx + ".weight_ih_l0_reverse", L.wih_r); st.read_f32(pfx + ".weight_hh_l0_reverse", L.whh_r);
        st.read_f32(pfx + ".bias_ih_l0_reverse", bir);       st.read_f32(pfx + ".bias_hh_l0_reverse", bhr);
        L.in_d = (uint32_t)st.map.at(pfx + ".weight_ih_l0").shape[1];
        L.hid  = (uint32_t)st.map.at(pfx + ".weight_hh_l0").shape[1];
        L.b_f.resize(bif.size()); L.b_r.resize(bir.size());
        for (size_t i = 0; i < bif.size(); ++i) { L.b_f[i] = bif[i] + bhf[i]; L.b_r[i] = bir[i] + bhr[i]; }
        wt += (L.wih_f.size() + L.whh_f.size() + L.wih_r.size() + L.whh_r.size()) * 4;
        return L;
    };
    auto has_cv = [&](const std::string& pfx) {
        return st.map.count(pfx + ".weight") || (st.map.count(pfx + ".weight_g") && st.map.count(pfx + ".weight_v"));
    };
    auto ld_conv1d = [&](const std::string& pfx, uint32_t stride, uint32_t pad, uint32_t dil) -> TtsConv1d {
        std::vector<uint64_t> sh; std::vector<float> w, b;
        if (!load_weight_norm(st, pfx, sh, w)) { fprintf(stderr, "Kokoro missing conv1d: %s\n", pfx.c_str()); exit(1); }
        bool hb = st.read_f32(pfx + ".bias", b);
        TtsConv1d cv; cv.c_out = (uint32_t)sh[0]; cv.c_in = (uint32_t)sh[1]; cv.K = (uint32_t)sh[2];
        cv.stride = stride; cv.pad = pad; cv.dil = dil;
        cv.lin = ctx.make_lin(w, hb ? &b : nullptr, cv.c_out, cv.c_in * cv.K, wt);
        return cv;
    };
    auto ld_conv_t1d = [&](const std::string& pfx, uint32_t stride, uint32_t pad) -> TtsConvT1d {
        std::vector<uint64_t> sh; std::vector<float> w, b;
        if (!load_weight_norm(st, pfx, sh, w)) { fprintf(stderr, "Kokoro missing convt1d: %s\n", pfx.c_str()); exit(1); }
        TtsConvT1d cv; cv.c_in = (uint32_t)sh[0]; cv.c_out = (uint32_t)sh[1]; cv.K = (uint32_t)sh[2];
        cv.stride = stride; cv.pad = pad;
        uint32_t cols = cv.c_out * cv.K;
        std::vector<float> wt_tr((size_t)cols * cv.c_in);
        for (uint32_t ci = 0; ci < cv.c_in; ++ci) for (uint32_t c = 0; c < cols; ++c) wt_tr[(size_t)c * cv.c_in + ci] = w[(size_t)ci * cols + c];
        cv.lin = ctx.make_lin(wt_tr, nullptr, cols, cv.c_in, wt);
        if (!st.read_f32(pfx + ".bias", b)) b.assign(cv.c_out, 0.0f);
        cv.bias = [ctx.dev newBufferWithBytes:b.data() length:b.size() * 4 options:MTLResourceStorageModeShared];
        wt += b.size() * 4;
        return cv;
    };
    auto ld_adain_blk = [&](const std::string& pfx) -> AdainResBlk {
        AdainResBlk B;
        B.n1 = ld_cpu_lin(pfx + ".norm1.fc"); B.n2 = ld_cpu_lin(pfx + ".norm2.fc");
        B.c1 = ld_conv1d(pfx + ".conv1", 1u, 1u, 1u); B.c2 = ld_conv1d(pfx + ".conv2", 1u, 1u, 1u);
        B.dim_in = B.c1.c_in; B.dim_out = B.c2.c_out;
        if (has_cv(pfx + ".conv1x1")) { B.c1x1 = ld_conv1d(pfx + ".conv1x1", 1u, 0u, 1u); B.has_1x1 = true; }
        if (has_cv(pfx + ".pool")) {
            std::vector<uint64_t> sh; std::vector<float> pw, pb;
            load_weight_norm(st, pfx + ".pool", sh, pw);
            if (!st.read_f32(pfx + ".pool.bias", pb)) pb.assign(sh[0], 0.0f);
            B.pool.C = (uint32_t)sh[0]; B.pool.K = (uint32_t)sh[2];
            B.pool.w = [ctx.dev newBufferWithBytes:pw.data() length:pw.size() * 4 options:MTLResourceStorageModeShared];
            B.pool.b = [ctx.dev newBufferWithBytes:pb.data() length:pb.size() * 4 options:MTLResourceStorageModeShared];
            B.has_pool = true;
        }
        return B;
    };
    auto ld_gen_rb = [&](const std::string& pfx, uint32_t ks, const std::vector<uint32_t>& dils) -> GenResBlock {
        GenResBlock R;
        for (size_t i = 0; i < dils.size(); ++i) {
            uint32_t d = dils[i], p1 = (ks * d - d) / 2u, p2 = (ks - 1u) / 2u;
            R.c1.push_back(ld_conv1d(pfx + ".convs1." + std::to_string(i), 1u, p1, d));
            R.c2.push_back(ld_conv1d(pfx + ".convs2." + std::to_string(i), 1u, p2, 1u));
            R.a1.push_back(ld_cpu_lin(pfx + ".adain1." + std::to_string(i) + ".fc"));
            R.a2.push_back(ld_cpu_lin(pfx + ".adain2." + std::to_string(i) + ".fc"));
            R.al1.push_back(up_f32(pfx + ".alpha1." + std::to_string(i)));
            R.al2.push_back(up_f32(pfx + ".alpha2." + std::to_string(i)));
        }
        R.C = R.c1[0].c_out;
        return R;
    };

    /* 1. Load ALBERT + bert_encoder */
    std::vector<float> al_word, al_pos, al_tt;
    st.read_f32("bert.embeddings.word_embeddings.weight", al_word);
    st.read_f32("bert.embeddings.position_embeddings.weight", al_pos);
    st.read_f32("bert.embeddings.token_type_embeddings.weight", al_tt);
    const uint32_t E_dim = (uint32_t)st.map.at("bert.embeddings.word_embeddings.weight").shape[1];
    const uint32_t H_al = 768u, I_al = 2048u, H_heads = 12u, L_al = 12u, D_hid = 512u, S_dim = 128u;
    id<MTLBuffer> emb_lnw = up_f32("bert.embeddings.LayerNorm.weight"), emb_lnb = up_f32("bert.embeddings.LayerNorm.bias");
    TtsLin al_map = ld_gpu_lin("bert.encoder.embedding_hidden_mapping_in");
    std::string alp = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    TtsLin al_q = ld_gpu_lin(alp + ".attention.query"), al_k = ld_gpu_lin(alp + ".attention.key");
    TtsLin al_v = ld_gpu_lin(alp + ".attention.value"), al_o = ld_gpu_lin(alp + ".attention.dense");
    id<MTLBuffer> al_ln1w = up_f32(alp + ".attention.LayerNorm.weight"), al_ln1b = up_f32(alp + ".attention.LayerNorm.bias");
    TtsLin al_ff1 = ld_gpu_lin(alp + ".ffn"), al_ff2 = ld_gpu_lin(alp + ".ffn_output");
    id<MTLBuffer> al_ln2w = up_f32(alp + ".full_layer_layer_norm.weight"), al_ln2b = up_f32(alp + ".full_layer_layer_norm.bias");
    TtsLin bert_enc = ld_gpu_lin("bert_encoder");

    /* 2. TextEncoder */
    std::vector<float> te_emb; st.read_f32("text_encoder.embedding.weight", te_emb);
    std::vector<TtsConv1d> te_c(3); std::vector<id<MTLBuffer>> te_g(3), te_b(3);
    for (int i = 0; i < 3; ++i) {
        te_c[i] = ld_conv1d("text_encoder.cnn." + std::to_string(i) + ".0", 1u, 2u, 1u);
        te_g[i] = up_f32("text_encoder.cnn." + std::to_string(i) + ".1.gamma");
        te_b[i] = up_f32("text_encoder.cnn." + std::to_string(i) + ".1.beta");
    }
    CpuBiLstm te_lstm = ld_bilstm("text_encoder.lstm");

    /* 3. ProsodyPredictor */
    std::vector<CpuBiLstm> dur_lstms(3); std::vector<CpuLin> dur_adalns(3);
    for (int i = 0; i < 3; ++i) {
        dur_lstms[i]  = ld_bilstm("predictor.text_encoder.lstms." + std::to_string(2 * i));
        dur_adalns[i] = ld_cpu_lin("predictor.text_encoder.lstms." + std::to_string(2 * i + 1) + ".fc");
    }
    CpuBiLstm pred_lstm = ld_bilstm("predictor.lstm"), pred_shared = ld_bilstm("predictor.shared");
    CpuLin dur_proj = ld_cpu_lin("predictor.duration_proj.linear_layer");
    std::vector<AdainResBlk> f0_blks, n_blks;
    for (int i = 0; i < 3; ++i) {
        if (has_cv("predictor.F0." + std::to_string(i) + ".conv1")) f0_blks.push_back(ld_adain_blk("predictor.F0." + std::to_string(i)));
        if (has_cv("predictor.N."  + std::to_string(i) + ".conv1")) n_blks.push_back(ld_adain_blk("predictor.N."  + std::to_string(i)));
    }
    TtsConv1d f0_proj = ld_conv1d("predictor.F0_proj", 1u, 0u, 1u), n_proj = ld_conv1d("predictor.N_proj", 1u, 0u, 1u);

    /* 4. Decoder + ISTFTNet Generator */
    TtsConv1d f0_conv = ld_conv1d("decoder.F0_conv", 2u, 1u, 1u), n_conv = ld_conv1d("decoder.N_conv", 2u, 1u, 1u);
    TtsConv1d asr_res = ld_conv1d("decoder.asr_res.0", 1u, 0u, 1u);
    AdainResBlk dec_enc = ld_adain_blk("decoder.encode");
    std::vector<AdainResBlk> dec_blks;
    for (int i = 0; i < 8; ++i) {
        std::string p = "decoder.decode." + std::to_string(i);
        if (!has_cv(p + ".conv1")) break;
        dec_blks.push_back(ld_adain_blk(p));
    }
    CpuLin m_src = ld_cpu_lin("decoder.generator.m_source.l_linear");
    const std::vector<uint32_t> up_rates = { 10u, 6u }, up_ks = { 20u, 12u }, rb_ks = { 3u, 7u, 11u };
    const std::vector<uint32_t> rb_dils = { 1u, 3u, 5u };
    std::vector<TtsConvT1d> gen_ups;
    std::vector<TtsConv1d> gen_nc;
    std::vector<GenResBlock> gen_nres, gen_rbs;
    for (size_t i = 0; i < up_rates.size(); ++i) {
        uint32_t u = up_rates[i], k = up_ks[i];
        gen_ups.push_back(ld_conv_t1d("decoder.generator.ups." + std::to_string(i), u, (k - u) / 2u));
        for (size_t j = 0; j < rb_ks.size(); ++j)
            gen_rbs.push_back(ld_gen_rb("decoder.generator.resblocks." + std::to_string(i * rb_ks.size() + j), rb_ks[j], rb_dils));
        if (i + 1 < up_rates.size()) {
            uint32_t sf0 = up_rates[1];
            gen_nc.push_back(ld_conv1d("decoder.generator.noise_convs." + std::to_string(i), sf0, (sf0 + 1u) / 2u, 1u));
        } else {
            gen_nc.push_back(ld_conv1d("decoder.generator.noise_convs." + std::to_string(i), 1u, 0u, 1u));
        }
        std::string nr0 = "decoder.generator.noise_res." + std::to_string(i) + ".convs1.0";
        std::string wk = st.map.count(nr0 + ".weight_v") ? (nr0 + ".weight_v") : (nr0 + ".weight");
        uint32_t nrk = (uint32_t)st.map.at(wk).shape[2];
        gen_nres.push_back(ld_gen_rb("decoder.generator.noise_res." + std::to_string(i), nrk, rb_dils));
    }
    TtsConv1d conv_post = ld_conv1d("decoder.generator.conv_post", 1u, 3u, 1u);
    SmallStft stft; stft.init(20u, 5u);

    /* Load Voice Style Pack (.safetensors, .npy, or .bin) — fail fast on missing/corrupt voice! */
    std::vector<float> voice_pack;
    std::string verr;
    if (!load_kokoro_voice_pack(model_dir, voice_name, S_dim, voice_pack, verr)) {
        fprintf(stderr, "%s\n", verr.c_str());
        return 1;
    }
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();

    /* Adaptive low-latency first-chunk clause splitting (<45 ms TTFA) + strict <= 510 phoneme sub-chunking */
    auto chunks = split_sentences_streaming(text);
    if (chunks.empty()) chunks.push_back(text);
    uint32_t v_rows = (uint32_t)(voice_pack.size() / (2u * S_dim));
    const uint32_t al_pos_rows = (E_dim > 0u) ? (uint32_t)(al_pos.size() / E_dim) : 512u;
    const uint32_t max_inner_phonemes = (al_pos_rows > 2u) ? std::min(510u, al_pos_rows - 2u) : 510u;

    auto chunk_id_list = encode_and_subchunk_ids(chunks, lang, vocab, max_inner_phonemes);
    uint32_t total_phonemes = 0u;
    for (const auto& cids : chunk_id_list) total_phonemes += (uint32_t)cids.size();
    if (chunk_id_list.empty()) { fprintf(stderr, "Kokoro: empty phoneme sequence for '%s'\n", text.c_str()); return 1; }

    const uint32_t al_word_rows = (E_dim > 0u) ? (uint32_t)(al_word.size() / E_dim) : 1u;
    auto run_synth_chunk = [&](const std::vector<uint32_t>& ids) -> std::vector<float> {
        uint32_t seq_len = (uint32_t)ids.size();
        uint32_t v_idx = std::min(seq_len - 2u, v_rows ? v_rows - 1u : 0u);
        const float* s_dec  = &voice_pack[(size_t)v_idx * 2u * S_dim];
        const float* s_pros = s_dec + S_dim;
        /* 1. GPU ALBERT + bert_encoder in 1 CB */
        std::vector<float> h_emb((size_t)seq_len * E_dim);
        for (uint32_t t = 0; t < seq_len; ++t) {
            uint32_t id = std::min(ids[t], al_word_rows ? al_word_rows - 1u : 0u);
            uint32_t pt = std::min(t, al_pos_rows ? al_pos_rows - 1u : 0u);
            for (uint32_t j = 0; j < E_dim; ++j)
                h_emb[(size_t)t * E_dim + j] = al_word[(size_t)id * E_dim + j] + al_pos[(size_t)pt * E_dim + j] + al_tt[j];
        }
        id<MTLBuffer> b_emb = [ctx.dev newBufferWithBytes:h_emb.data() length:h_emb.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_eln = [ctx.dev newBufferWithLength:h_emb.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ax  = [ctx.dev newBufferWithLength:(size_t)seq_len * H_al * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ay  = [ctx.dev newBufferWithLength:(size_t)seq_len * H_al * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_aq  = [ctx.dev newBufferWithLength:(size_t)seq_len * H_al * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ak  = [ctx.dev newBufferWithLength:(size_t)seq_len * H_al * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_av  = [ctx.dev newBufferWithLength:(size_t)seq_len * H_al * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_aa  = [ctx.dev newBufferWithLength:(size_t)seq_len * H_al * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_aff = [ctx.dev newBufferWithLength:(size_t)seq_len * I_al * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_den = [ctx.dev newBufferWithLength:(size_t)seq_len * D_hid * 4 options:MTLResourceStorageModeShared];
        if (!b_emb || !b_eln || !b_ax || !b_ay || !b_aq || !b_ak || !b_av || !b_aa || !b_aff || !b_den) {
            fprintf(stderr, "[TTS-METAL] failed to allocate ALBERT buffers\n");
            return {};
        }

        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct { uint32_t M, D; float eps; uint32_t ar; float lk; } lnp = { seq_len, E_dim, 1e-12f, 0u, 0.0f };
            [enc setComputePipelineState:ctx.p_ln];
            [enc setBuffer:b_emb offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1];
            [enc setBuffer:emb_lnw offset:0 atIndex:2]; [enc setBuffer:emb_lnb offset:0 atIndex:3];
            [enc setBuffer:b_eln offset:0 atIndex:4]; [enc setBytes:&lnp length:sizeof(lnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ctx.enc_lin(enc, al_map, b_eln, b_ax, seq_len);

            for (uint32_t li = 0; li < L_al; ++li) {
                ctx.enc_lin(enc, al_q, b_ax, b_aq, seq_len);
                ctx.enc_lin(enc, al_k, b_ax, b_ak, seq_len);
                ctx.enc_lin(enc, al_v, b_ax, b_av, seq_len);
                struct { uint32_t S, H, Hd; float sc; } sp = { seq_len, H_heads, H_al / H_heads, 1.0f / sqrtf((float)(H_al / H_heads)) };
                [enc setComputePipelineState:ctx.p_sdpa];
                [enc setBuffer:b_aq offset:0 atIndex:0]; [enc setBuffer:b_ak offset:0 atIndex:1];
                [enc setBuffer:b_av offset:0 atIndex:2]; [enc setBuffer:b_aa offset:0 atIndex:3]; [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H_heads, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ctx.enc_lin(enc, al_o, b_aa, b_ay, seq_len);
                struct { uint32_t M, D; float eps; uint32_t ar; float lk; } lp1 = { seq_len, H_al, 1e-12f, 1u, 0.0f };
                [enc setComputePipelineState:ctx.p_ln];
                [enc setBuffer:b_ay offset:0 atIndex:0]; [enc setBuffer:b_ax offset:0 atIndex:1];
                [enc setBuffer:al_ln1w offset:0 atIndex:2]; [enc setBuffer:al_ln1b offset:0 atIndex:3];
                [enc setBuffer:b_ax offset:0 atIndex:4]; [enc setBytes:&lp1 length:sizeof(lp1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                ctx.enc_lin(enc, al_ff1, b_ax, b_aff, seq_len, 1u /* GELU */);
                ctx.enc_lin(enc, al_ff2, b_aff, b_ay, seq_len);
                [enc setComputePipelineState:ctx.p_ln];
                [enc setBuffer:b_ay offset:0 atIndex:0]; [enc setBuffer:b_ax offset:0 atIndex:1];
                [enc setBuffer:al_ln2w offset:0 atIndex:2]; [enc setBuffer:al_ln2b offset:0 atIndex:3];
                [enc setBuffer:b_ax offset:0 atIndex:4]; [enc setBytes:&lp1 length:sizeof(lp1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ctx.enc_lin(enc, bert_enc, b_ax, b_den, seq_len);
            [enc endEncoding]; [cb commit];
            if (!be_tts_wait_cb(cb, "kokoro_albert")) return {};
        }

        /* 2. ProsodyPredictor Duration BiLSTM + AdaLayerNorm (AMX BLAS!) */
        const float* d_en = (const float*)[b_den contents];
        const uint32_t d_cols = D_hid + S_dim;
        auto cat_style = [&](const float* x, uint32_t T) {
            std::vector<float> o((size_t)T * d_cols);
            for (uint32_t t = 0; t < T; ++t) {
                memcpy(&o[(size_t)t * d_cols], &x[(size_t)t * D_hid], D_hid * 4);
                memcpy(&o[(size_t)t * d_cols + D_hid], s_pros, S_dim * 4);
            }
            return o;
        };
        std::vector<float> d = cat_style(d_en, seq_len);
        for (int i = 0; i < 3; ++i) {
            auto h = dur_lstms[i].forward(d.data(), seq_len);
            auto gb = dur_adalns[i].fwd_vec(s_pros);
            std::vector<float> nm((size_t)seq_len * D_hid);
            for (uint32_t t = 0; t < seq_len; ++t) {
                const float* src = &h[(size_t)t * D_hid];
                double mu = 0.0, vr = 0.0;
                for (uint32_t c = 0; c < D_hid; ++c) mu += src[c]; mu /= D_hid;
                for (uint32_t c = 0; c < D_hid; ++c) { double df = src[c] - mu; vr += df * df; }
                double inv = 1.0 / sqrt(vr / D_hid + 1e-5);
                for (uint32_t c = 0; c < D_hid; ++c) nm[(size_t)t * D_hid + c] = (float)((1.0 + gb[c]) * ((src[c] - mu) * inv) + gb[D_hid + c]);
            }
            d = cat_style(nm.data(), seq_len);
        }
        auto dur_h = pred_lstm.forward(d.data(), seq_len);
        auto dur_log = dur_proj.fwd_rows(dur_h.data(), seq_len);
        std::vector<uint32_t> pred_dur(seq_len);
        uint32_t tot_fr = 0;
        for (uint32_t t = 0; t < seq_len; ++t) {
            float sm = 0.0f;
            for (uint32_t k = 0; k < dur_proj.out_d; ++k) sm += 1.0f / (1.0f + expf(-dur_log[(size_t)t * dur_proj.out_d + k]));
            pred_dur[t] = (uint32_t)std::max(1.0f, roundf(sm / speed));
            tot_fr += pred_dur[t];
        }
        auto repeat_rows = [&](const float* src, uint32_t cols) {
            std::vector<float> o((size_t)tot_fr * cols);
            uint32_t dst_t = 0;
            for (uint32_t t = 0; t < seq_len; ++t)
                for (uint32_t r = 0; r < pred_dur[t]; ++r)
                    memcpy(&o[(size_t)(dst_t++) * cols], &src[(size_t)t * cols], cols * 4);
            return o;
        };
        auto en_rep = repeat_rows(d.data(), d_cols);
        auto shared = pred_shared.forward(en_rep.data(), tot_fr);

        /* 3. Stage A GPU CB: F0 + N AdainResBlk1d stacks + TextEncoder CNN (1 single CB!) */
        std::vector<float> gb_p;
        std::vector<std::pair<uint32_t, uint32_t>> f0_go, n_go;
        for (const auto& b : f0_blks) f0_go.push_back(b.pack_gb(s_pros, gb_p));
        for (const auto& b : n_blks)  n_go.push_back(b.pack_gb(s_pros, gb_p));
        id<MTLBuffer> b_gbp = [ctx.dev newBufferWithBytes:gb_p.data() length:gb_p.size() * 4 options:MTLResourceStorageModeShared];

        uint32_t max_tA = tot_fr * 2u;
        id<MTLBuffer> b_sh  = [ctx.dev newBufferWithBytes:shared.data() length:shared.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fa  = [ctx.dev newBufferWithLength:(size_t)max_tA * D_hid * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fb  = [ctx.dev newBufferWithLength:(size_t)max_tA * D_hid * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_f0c = [ctx.dev newBufferWithLength:(size_t)max_tA * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nc  = [ctx.dev newBufferWithLength:(size_t)max_tA * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tA  = [ctx.dev newBufferWithLength:(size_t)max_tA * D_hid * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tB  = [ctx.dev newBufferWithLength:(size_t)max_tA * D_hid * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tC  = [ctx.dev newBufferWithLength:(size_t)max_tA * D_hid * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_res = [ctx.dev newBufferWithLength:(size_t)max_tA * D_hid * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sc  = [ctx.dev newBufferWithLength:(size_t)max_tA * D_hid * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_col = [ctx.dev newBufferWithLength:(size_t)max_tA * D_hid * 5u * 4 options:MTLResourceStorageModeShared];

        std::vector<float> te_in((size_t)seq_len * D_hid);
        for (uint32_t t = 0; t < seq_len; ++t) memcpy(&te_in[(size_t)t * D_hid], &te_emb[(size_t)ids[t] * D_hid], D_hid * 4);
        id<MTLBuffer> b_tea = [ctx.dev newBufferWithBytes:te_in.data() length:te_in.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_teb = [ctx.dev newBufferWithLength:te_in.size() * 4 options:MTLResourceStorageModeShared];
        if (!b_gbp || !b_sh || !b_fa || !b_fb || !b_f0c || !b_nc || !b_tA || !b_tB || !b_tC || !b_res || !b_sc || !b_col || !b_tea || !b_teb) {
            fprintf(stderr, "[TTS-METAL] failed to allocate Stage A buffers\n");
            return {};
        }

        uint32_t f0_len = tot_fr, n_len = tot_fr;
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            id<MTLBuffer> cur = b_sh, alt = b_fa;
            for (size_t i = 0; i < f0_blks.size(); ++i) {
                f0_len = f0_blks[i].encode(ctx, enc, cur, f0_len, b_gbp, f0_go[i], b_tA, b_tB, b_tC, b_col, b_res, b_sc, alt);
                cur = alt; alt = (cur == b_fa) ? b_fb : b_fa;
            }
            ctx.enc_conv1d(enc, f0_proj, cur, b_col, b_f0c, f0_len);

            cur = b_sh; alt = b_fa;
            for (size_t i = 0; i < n_blks.size(); ++i) {
                n_len = n_blks[i].encode(ctx, enc, cur, n_len, b_gbp, n_go[i], b_tA, b_tB, b_tC, b_col, b_res, b_sc, alt);
                cur = alt; alt = (cur == b_fa) ? b_fb : b_fa;
            }
            ctx.enc_conv1d(enc, n_proj, cur, b_col, b_nc, n_len);

            for (int i = 0; i < 3; ++i) {
                ctx.enc_conv1d(enc, te_c[i], b_tea, b_col, b_teb, seq_len);
                struct { uint32_t M, D; float eps; uint32_t ar; float lk; } lp = { seq_len, D_hid, 1e-5f, 0u, 0.2f };
                [enc setComputePipelineState:ctx.p_ln];
                [enc setBuffer:b_teb offset:0 atIndex:0]; [enc setBuffer:ctx.dummy offset:0 atIndex:1];
                [enc setBuffer:te_g[i] offset:0 atIndex:2]; [enc setBuffer:te_b[i] offset:0 atIndex:3];
                [enc setBuffer:b_tea offset:0 atIndex:4]; [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding]; [cb commit];
            if (!be_tts_wait_cb(cb, "kokoro_stage_a")) return {};
        }

        auto t_en = te_lstm.forward((const float*)[b_tea contents], seq_len);
        auto asr = repeat_rows(t_en.data(), D_hid);

        /* Harmonic Phase Grid on CPU (tiny f0_len*9 ~ 3K elems = <0.02 ms) -> 100% GPU SineGen + GPU STFT + GPU Decoder + GPU ISTFTNet + GPU iSTFT in 1 SINGLE CB! */
        const float* f0_ptr = (const float*)[b_f0c contents];
        const uint32_t up_scale = 10u * 6u * 5u; /* 300 */
        const uint32_t n_samp = f0_len * up_scale;
        const uint32_t hdim = m_src.in_d;
        std::vector<float> ph_low_f((size_t)f0_len * hdim, 0.0f);
        std::vector<double> acc_h(hdim, 0.0), rini(hdim, 0.0);
        uint64_t rng = 0x517CC1B727220A95ULL;
        auto u01 = [&]() -> double {
            rng += 0x9E3779B97F4A7C15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return (double)((z ^ (z >> 31)) >> 11) / (double)(1ULL << 53);
        };
        for (uint32_t h = 1; h < hdim; ++h) rini[h] = u01();
        for (uint32_t t = 0; t < f0_len; ++t) {
            for (uint32_t h = 0; h < hdim; ++h) {
                double rad = fmod((double)f0_ptr[t] * (double)(h + 1u) / 24000.0, 1.0);
                if (rad < 0.0) rad += 1.0;
                if (t == 0u) rad += rini[h];
                acc_h[h] += rad;
                ph_low_f[(size_t)t * hdim + h] = (float)(acc_h[h] * 2.0 * M_PI * (double)up_scale);
            }
        }
        uint32_t har_len = n_samp / stft.hop + 1u;

        /* 4. Stage B: 100% GPU-Resident SineGen + STFT + Decoder + ENTIRE ISTFTNet Generator + iSTFT in 1 Single Metal CB! */
        std::vector<float> gb_d;
        auto enc_go = dec_enc.pack_gb(s_dec, gb_d);
        std::vector<std::pair<uint32_t, uint32_t>> dec_gos;
        for (const auto& b : dec_blks) dec_gos.push_back(b.pack_gb(s_dec, gb_d));
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> nres_gos, rb_gos;
        for (const auto& r : gen_nres) nres_gos.push_back(r.pack_gb(s_dec, gb_d));
        for (const auto& r : gen_rbs)  rb_gos.push_back(r.pack_gb(s_dec, gb_d));
        id<MTLBuffer> b_gbd  = [ctx.dev newBufferWithBytes:gb_d.data() length:gb_d.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_phl  = [ctx.dev newBufferWithBytes:ph_low_f.data() length:ph_low_f.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_msw  = [ctx.dev newBufferWithBytes:m_src.w.data() length:m_src.w.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hsrc = [ctx.dev newBufferWithLength:(size_t)std::max(n_samp, 16u) * 4 options:MTLResourceStorageModeShared];

        uint32_t max_gT = har_len + 16u;
        size_t max_act = (size_t)max_gT * 1090u;
        size_t max_col = std::max<size_t>((size_t)max_gT * 256u * 11u, (size_t)max_gT * 128u * 20u);
        id<MTLBuffer> b_asr  = [ctx.dev newBufferWithBytes:asr.data() length:asr.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_har  = [ctx.dev newBufferWithLength:(size_t)har_len * 2u * stft.n_bins * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_f0d  = [ctx.dev newBufferWithLength:(size_t)f0_len * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nd   = [ctx.dev newBufferWithLength:(size_t)n_len * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ares = [ctx.dev newBufferWithLength:(size_t)tot_fr * asr_res.c_out * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xa   = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xb   = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gcol = [ctx.dev newBufferWithLength:max_col * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gtA  = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gtB  = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gtC  = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gres = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gsc  = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sa   = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sb   = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sc2  = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up   = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rba  = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rbb  = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xsa  = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xsb  = [ctx.dev newBufferWithLength:max_act * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_post = [ctx.dev newBufferWithLength:(size_t)max_gT * 2u * stft.n_bins * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_wav  = [ctx.dev newBufferWithLength:(size_t)max_gT * stft.hop * 4 options:MTLResourceStorageModeShared];
        if (!b_gbd || !b_phl || !b_msw || !b_hsrc || !b_asr || !b_har || !b_f0d || !b_nd || !b_ares ||
            !b_xa || !b_xb || !b_gcol || !b_gtA || !b_gtB || !b_gtC || !b_gres || !b_gsc ||
            !b_sa || !b_sb || !b_sc2 || !b_up || !b_rba || !b_rbb || !b_xsa || !b_xsb || !b_post || !b_wav) {
            fprintf(stderr, "[TTS-METAL] failed to allocate Stage B vocoder buffers\n");
            return {};
        }

        uint32_t post_len = 0, out_n = 0;
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            /* GPU SineGen + GPU Forward STFT */
            struct { uint32_t fl, ns, us, hd; float b; } sgp = { f0_len, n_samp, up_scale, hdim, m_src.b[0] };
            [enc setComputePipelineState:ctx.p_sine];
            [enc setBuffer:b_f0c offset:0 atIndex:0]; [enc setBuffer:b_phl offset:0 atIndex:1];
            [enc setBuffer:b_msw offset:0 atIndex:2]; [enc setBuffer:b_hsrc offset:0 atIndex:3]; [enc setBytes:&sgp length:sizeof(sgp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(n_samp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            struct { uint32_t N, T, nf, hp, nb, ap; } stp = { n_samp, har_len, stft.n_fft, stft.hop, stft.n_bins, 0u };
            [enc setComputePipelineState:ctx.p_stft];
            [enc setBuffer:b_hsrc offset:0 atIndex:0]; [enc setBuffer:b_har offset:0 atIndex:1]; [enc setBytes:&stp length:sizeof(stp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(stft.n_bins, har_len, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            uint32_t f0d_len = ctx.enc_conv1d(enc, f0_conv, b_f0c, b_gcol, b_f0d, f0_len);
            uint32_t nd_len  = ctx.enc_conv1d(enc, n_conv,  b_nc,  b_gcol, b_nd,  n_len);
            uint32_t t_dec   = std::min({ tot_fr, f0d_len, nd_len });
            ctx.enc_conv1d(enc, asr_res, b_asr, b_gcol, b_ares, t_dec);

            auto enc_cat = [&](id<MTLBuffer> p0, uint32_t c0, id<MTLBuffer> p1, uint32_t c1,
                               id<MTLBuffer> p2, uint32_t c2, id<MTLBuffer> p3, uint32_t c3, id<MTLBuffer> dst, uint32_t rows) {
                uint32_t tot = c0 + c1 + c2 + c3;
                struct { uint32_t rows, c0, c1, c2, c3, tot; } cp = { rows, c0, c1, c2, c3, tot };
                [enc setComputePipelineState:ctx.p_cat4];
                [enc setBuffer:p0 offset:0 atIndex:0]; [enc setBuffer:p1 offset:0 atIndex:1];
                [enc setBuffer:p2 offset:0 atIndex:2]; [enc setBuffer:(p3 ? p3 : ctx.dummy) offset:0 atIndex:3];
                [enc setBuffer:dst offset:0 atIndex:4]; [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(rows * tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            enc_cat(b_asr, D_hid, b_f0d, 1u, b_nd, 1u, nil, 0u, b_xa, t_dec);
            uint32_t x_len = dec_enc.encode(ctx, enc, b_xa, t_dec, b_gbd, enc_go, b_gtA, b_gtB, b_gtC, b_gcol, b_gres, b_gsc, b_xb);
            std::swap(b_xa, b_xb);
            uint32_t x_ch = dec_enc.dim_out;

            bool use_res = true;
            for (size_t i = 0; i < dec_blks.size(); ++i) {
                id<MTLBuffer> inp = b_xa, dst = b_xb;
                if (use_res) {
                    enc_cat(b_xa, x_ch, b_ares, asr_res.c_out, b_f0d, 1u, b_nd, 1u, b_xb, x_len);
                    inp = b_xb; dst = b_xa;
                }
                x_len = dec_blks[i].encode(ctx, enc, inp, x_len, b_gbd, dec_gos[i], b_gtA, b_gtB, b_gtC, b_gcol, b_gres, b_gsc, dst);
                if (!use_res) std::swap(b_xa, b_xb);
                x_ch = dec_blks[i].dim_out;
                if (dec_blks[i].has_pool) use_res = false;
            }

            /* ISTFTNet Generator Upsample + Harmonic Injection + AdaINResBlock1s */
            uint32_t cur_len = x_len, cur_ch = x_ch;
            const size_t num_ups = gen_ups.size(), num_k = rb_ks.size();
            for (size_t i = 0; i < num_ups; ++i) {
                uint32_t src_len = ctx.enc_conv1d(enc, gen_nc[i], b_har, b_gcol, b_sa, har_len);
                id<MTLBuffer> x_src = gen_nres[i].encode(ctx, enc, b_sa, src_len, b_gbd, nres_gos[i], b_gtA, b_gtB, b_gcol, b_sb, b_sc2);

                ctx.enc_util(enc, b_xa, b_xa, b_xb, cur_len * cur_ch, cur_ch, 0u, 0.1f);
                cur_len = ctx.enc_conv_t1d(enc, gen_ups[i], b_xb, b_gcol, b_up, cur_len);
                uint32_t ch = gen_ups[i].c_out;
                id<MTLBuffer> up_act = b_up;
                if (i + 1 == num_ups && cur_len >= 2u) {
                    ctx.enc_util(enc, b_up, b_up, b_xb, (cur_len + 1u) * ch, ch, 3u, 0.0f);
                    cur_len += 1u;
                    up_act = b_xb;
                }
                uint32_t add_len = std::min(cur_len, src_len);
                ctx.enc_util(enc, up_act, x_src, b_xa, add_len * ch, ch, 5u, 1.0f);

                id<MTLBuffer> xs_cur = gen_rbs[i * num_k].encode(ctx, enc, b_xa, cur_len, b_gbd, rb_gos[i * num_k], b_gtA, b_gtB, b_gcol, b_xsa, b_xsb);
                bool in_a = (xs_cur == b_xsa);
                float inv_k = 1.0f / (float)num_k;
                for (size_t j = 1; j < num_k; ++j) {
                    size_t rbi = i * num_k + j;
                    id<MTLBuffer> rbo = gen_rbs[rbi].encode(ctx, enc, b_xa, cur_len, b_gbd, rb_gos[rbi], b_gtA, b_gtB, b_gcol, b_rba, b_rbb);
                    id<MTLBuffer> cur_xs = in_a ? b_xsa : b_xsb;
                    if (j + 1 == num_k) {
                        ctx.enc_util(enc, cur_xs, rbo, b_xb, cur_len * ch, ch, 1u, inv_k);
                    } else {
                        id<MTLBuffer> nxt_xs = in_a ? b_xsb : b_xsa;
                        ctx.enc_util(enc, cur_xs, rbo, nxt_xs, cur_len * ch, ch, 5u, 1.0f);
                        in_a = !in_a;
                    }
                }
                std::swap(b_xa, b_xb);
                cur_ch = ch;
            }
            ctx.enc_util(enc, b_xa, b_xa, b_xb, cur_len * cur_ch, cur_ch, 0u, 0.01f);
            post_len = ctx.enc_conv1d(enc, conv_post, b_xb, b_gcol, b_post, cur_len);

            /* GPU-Fused Exp/Sin + Tiled iSTFT + Hann Overlap-Add -> 24 kHz PCM directly from conv_post! */
            out_n = (post_len >= 2u) ? ((post_len - 1u) * stft.hop) : 0u;
            ctx.enc_istft(enc, b_post, b_wav, out_n, post_len, stft.n_fft, stft.hop, stft.n_bins, 1u);
            [enc endEncoding]; [cb commit];
            if (!be_tts_wait_cb(cb, "kokoro_stage_b")) return {};
        }
        std::vector<float> audio(out_n);
        if (out_n > 0u) memcpy(audio.data(), [b_wav contents], (size_t)out_n * 4);
        return audio;
    };

    auto run_all = [&](bool emit_stream, double* out_ttfa_ms) -> std::vector<float> {
        std::vector<float> stitched;
        TtsFrameStreamer streamer;
        streamer.gpu_ctx = &ctx;
        streamer.xfade_samples = (chunk_id_list.size() > 1u) ? kTtsStreamXfadeSamples : kTtsCrossfadeSamples;
        auto t_start = std::chrono::steady_clock::now();
        bool got_first = false;
        auto on_frame = [&](uint32_t fidx, const float* pcm, uint32_t cnt) {
            if (!got_first) {
                got_first = true;
                if (out_ttfa_ms) *out_ttfa_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            }
            stitched.insert(stitched.end(), pcm, pcm + cnt);
            if (emit_stream) {
                double sq = 0.0;
                for (uint32_t i = 0; i < cnt; ++i) sq += (double)pcm[i] * pcm[i];
                printf("TTS_STREAM_FRAME idx=%u samples=%u ms=%.1f rms=%.4f\n",
                       fidx, cnt, (double)cnt * 1000.0 / (double)kTtsSampleRate,
                       cnt ? sqrt(sq / (double)cnt) : 0.0);
                fflush(stdout);
            }
        };
        for (const auto& cids : chunk_id_list) {
            auto ck_audio = run_synth_chunk(cids);
            streamer.push_chunk(ck_audio, on_frame);
        }
        streamer.flush(on_frame);
        return stitched;
    };

    if (profile_ms) (void)run_all(false, nullptr); /* warmup */
    double ttfa_ms = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    auto audio = run_all(stream_frames, &ttfa_ms);
    double synth_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double audio_sec = (double)audio.size() / 24000.0;

    size_t fin = 0; double sq = 0.0, peak = 0.0;
    for (float v : audio) {
        if (std::isfinite(v)) ++fin;
        sq += (double)v * v;
        peak = std::max(peak, fabs((double)v));
    }
    double rms = audio.empty() ? 0.0 : sqrt(sq / (double)audio.size());
    if (!out_wav.empty()) write_wav_24k_pcm16(out_wav, audio);

    printf("METAL_KOKORO_TTS device=%s nax=%d voice=%s lang=%s stream=%d chunks=%zu wt=%.2fGB load=%.1fms phonemes=%u audio=%.2fs ttfa=%.2fms synth=%.2fms rtfx=%.1fx rtf=%.4f finite=%zu/%zu rms=%.4f peak=%.4f\n",
           [[ctx.dev name] UTF8String], ctx.has_nax ? 1 : 0, voice_name.c_str(), lang.c_str(),
           stream_frames ? 1 : 0, chunk_id_list.size(),
           (double)wt / (1024.0 * 1024.0 * 1024.0), load_ms, total_phonemes, audio_sec, ttfa_ms, synth_ms,
           (synth_ms > 0.0 ? audio_sec * 1000.0 / synth_ms : 0.0),
           (audio_sec > 0.0 ? (synth_ms / 1000.0) / audio_sec : 0.0),
           fin, audio.size(), rms, peak);
    return (fin == audio.size() && rms > 0.005) ? 0 : 1;
}

/* ============================================================================
 * 5. Main + Exact FP64 Oracle Selftest (NAX + AdaIN1d + ConvT1d + Streaming + CJK + G2P)
 * ============================================================================ */
int main(int argc, char** argv) {
    be_tts_install_process_guards();
    @autoreleasepool {
        std::string model_dir, text = "Hello world. BloodEngine delivers native Apple Silicon neural speech synthesis.", voice = "af_heart", lang = "en", out_wav, ref_audio;
        float speed = 1.0f;
        bool selftest = false, profile_ms = false, stream_frames = false, metal_aot_on = true, turbo_mode = false;
        auto parse_bool_str = [](const std::string& v) -> bool {
            return (v != "0" && v != "off" && v != "OFF" && v != "false" && v != "FALSE" && v != "no");
        };
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") {
                printf("BloodEngine Metal Neural TTS Engine (Kokoro-82M 24 kHz)\n"
                       "Usage: %s [--selftest] --model <kokoro-dir> [--text \"...\"] [--voice af_heart|vA:0.6,vB:0.4]\n"
                       "          [--lang en|zh|ja|ko|es|fr|de] [--speed 1.0] [--stream|--stream-frames] [--out out.wav]\n"
                       "          [--metal-aot <on|off>] [--profile-ms]\n", argv[0]);
                return 0;
            }
            else if (a == "--selftest") selftest = true;
            else if (a == "--stream" || a == "--stream-frames") stream_frames = true;
            else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
            else if (a == "--text" && i + 1 < argc) text = argv[++i];
            else if (a == "--voice" && i + 1 < argc) voice = argv[++i];
            else if (a == "--lang" && i + 1 < argc) lang = argv[++i];
            else if (a == "--speed" && i + 1 < argc) speed = (float)atof(argv[++i]);
            else if (a == "--out" && i + 1 < argc) out_wav = argv[++i];
            else if (a == "--ref-audio" && i + 1 < argc) ref_audio = argv[++i];
            else if (a == "--turbo" || a == "--minimax-h3-turbo") turbo_mode = true;
            else if (a.rfind("--turbo=", 0) == 0) turbo_mode = parse_bool_str(a.substr(8));
            else if (a == "--metal-aot" && i + 1 < argc) metal_aot_on = parse_bool_str(argv[++i]);
            else if (a.rfind("--metal-aot=", 0) == 0) metal_aot_on = parse_bool_str(a.substr(12));
            else if (a == "--profile-ms" || a == "--profile") profile_ms = true;
        }
        if (selftest) {
            BeTtsLatencyGuard latency_guard;
            (void)latency_guard;
            MtlTtsCtx ctx;
            if (!ctx.init(metal_aot_on)) { fprintf(stderr, "Metal TTS init failed\n"); return 1; }
            bool cb_ok = true;
            /* 1. Verify AdaIN1d + Snake1D vs FP64 CPU */
            const uint32_t T = 97u, C = 32u;
            std::vector<float> x(T * C), gb(2u * C), al(C);
            for (uint32_t i = 0; i < T * C; ++i) x[i] = sinf((float)i * 0.11f) * 1.2f;
            for (uint32_t c = 0; c < C; ++c) { gb[c] = 0.2f * cosf((float)c); gb[C + c] = 0.1f * sinf((float)c); al[c] = 0.7f + 0.05f * c; }
            id<MTLBuffer> bx = [ctx.dev newBufferWithBytes:x.data() length:x.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bg = [ctx.dev newBufferWithBytes:gb.data() length:gb.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ba = [ctx.dev newBufferWithBytes:al.data() length:al.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bo = [ctx.dev newBufferWithLength:x.size()*4 options:MTLResourceStorageModeShared];
            if (!bx || !bg || !ba || !bo) { fprintf(stderr, "[TTS-METAL] selftest buffer alloc failed\n"); return 1; }
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ctx.enc_adain(enc, bx, bg, 0u, ba, bo, T, C, 2u, 0.0f);
            [enc endEncoding]; [cb commit];
            if (!be_tts_wait_cb(cb, "selftest_adain")) cb_ok = false;
            const float* ho = (const float*)[bo contents];
            double adain_err = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                double mu = 0.0, vr = 0.0;
                for (uint32_t t = 0; t < T; ++t) mu += x[t * C + c]; mu /= T;
                for (uint32_t t = 0; t < T; ++t) { double d = x[t * C + c] - mu; vr += d * d; }
                double inv = 1.0 / sqrt(vr / T + 1e-5);
                for (uint32_t t = 0; t < T; ++t) {
                    double v = (x[t * C + c] - mu) * inv * (1.0 + gb[c]) + gb[C + c];
                    double sn = sin((double)al[c] * v);
                    double ref = v + (sn * sn) / (double)al[c];
                    adain_err = std::max(adain_err, fabs((double)ho[t * C + c] - ref));
                }
            }
            /* 2. Verify ConvTranspose1d (NAX/M3 GEMM + Lock-Free Col2Im) vs FP64 CPU */
            const uint32_t Ti = 19u, Ci = 64u, Co = 32u, K = 12u, St = 6u, Pad = 3u;
            std::vector<float> tx(Ti * Ci), tw(Ci * Co * K), tb(Co);
            for (size_t i = 0; i < tx.size(); ++i) tx[i] = sinf((float)i * 0.07f) * 0.4f;
            for (size_t i = 0; i < tw.size(); ++i) tw[i] = cosf((float)i * 0.05f) * 0.25f;
            for (size_t i = 0; i < tb.size(); ++i) tb[i] = 0.1f * (float)i / Co;
            uint32_t cols = Co * K;
            std::vector<float> tw_tr((size_t)cols * Ci);
            for (uint32_t ci = 0; ci < Ci; ++ci) for (uint32_t c = 0; c < cols; ++c) tw_tr[(size_t)c * Ci + ci] = tw[(size_t)ci * cols + c];
            uint64_t wb = 0;
            TtsConvT1d ct; ct.c_in = Ci; ct.c_out = Co; ct.K = K; ct.stride = St; ct.pad = Pad;
            ct.lin = ctx.make_lin(tw_tr, nullptr, cols, Ci, wb);
            ct.bias = [ctx.dev newBufferWithBytes:tb.data() length:tb.size()*4 options:MTLResourceStorageModeShared];
            uint32_t To = (Ti - 1u) * St + K - 2u * Pad;
            id<MTLBuffer> btx = [ctx.dev newBufferWithBytes:tx.data() length:tx.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> byc = [ctx.dev newBufferWithLength:(size_t)Ti * cols * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bto = [ctx.dev newBufferWithLength:(size_t)To * Co * 4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            ctx.enc_conv_t1d(enc2, ct, btx, byc, bto, Ti);
            [enc2 endEncoding]; [cb2 commit];
            if (!be_tts_wait_cb(cb2, "selftest_conv_t1d")) cb_ok = false;
            const float* hto = (const float*)[bto contents];
            std::vector<double> ref_o((size_t)To * Co, 0.0);
            for (uint32_t t = 0; t < To; ++t) for (uint32_t c = 0; c < Co; ++c) ref_o[t * Co + c] = tb[c];
            for (uint32_t ti = 0; ti < Ti; ++ti) for (uint32_t k = 0; k < K; ++k) {
                int p = (int)(ti * St + k) - (int)Pad;
                if (p < 0 || (uint32_t)p >= To) continue;
                for (uint32_t co = 0; co < Co; ++co) {
                    double acc = 0.0;
                    for (uint32_t ci = 0; ci < Ci; ++ci) acc += (double)tx[ti * Ci + ci] * (double)(__fp16)tw[(ci * Co + co) * K + k];
                    ref_o[(size_t)p * Co + co] += acc;
                }
            }
            double ct_err = 0.0;
            for (size_t i = 0; i < ref_o.size(); ++i) ct_err = std::max(ct_err, fabs((double)hto[i] - ref_o[i]));

            /* 3. Verify GPU be_tts_stream_xfade (80 ms / 1920-sample raised-cosine) + TtsFrameStreamer */
            std::vector<float> xf_a(kTtsStreamXfadeSamples), xf_b(kTtsStreamXfadeSamples);
            for (uint32_t i = 0; i < kTtsStreamXfadeSamples; ++i) {
                xf_a[i] = sinf(2.0f * (float)M_PI * 440.0f * (float)i / (float)kTtsSampleRate);
                xf_b[i] = cosf(2.0f * (float)M_PI * 440.0f * (float)i / (float)kTtsSampleRate);
            }
            id<MTLBuffer> bxa = [ctx.dev newBufferWithBytes:xf_a.data() length:xf_a.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxb = [ctx.dev newBufferWithBytes:xf_b.data() length:xf_b.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxo = [ctx.dev newBufferWithLength:xf_a.size()*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxo_coh = [ctx.dev newBufferWithLength:xf_a.size()*4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb3 = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc3 = [cb3 computeCommandEncoder];
            ctx.enc_xfade(enc3, bxa, bxb, bxo, kTtsStreamXfadeSamples);
            ctx.enc_xfade(enc3, bxa, bxa, bxo_coh, kTtsStreamXfadeSamples);
            [enc3 endEncoding]; [cb3 commit];
            if (!be_tts_wait_cb(cb3, "selftest_xfade")) cb_ok = false;
            const float* hxo = (const float*)[bxo contents];
            const float* hxo_coh = (const float*)[bxo_coh contents];
            double xfade_err = 0.0, e_in = 0.0, e_out = 0.0;
            for (uint32_t i = 0; i < kTtsStreamXfadeSamples; ++i) {
                double w = 0.5 * (1.0 - cos(M_PI * ((double)i + 0.5) / (double)kTtsStreamXfadeSamples));
                double ref = (double)xf_a[i] * (1.0 - w) + (double)xf_b[i] * w;
                xfade_err = std::max(xfade_err, fabs((double)hxo[i] - ref));
                e_in  += (double)xf_a[i] * (double)xf_a[i];
                e_out += (double)hxo_coh[i] * (double)hxo_coh[i];
            }
            double xfade_energy_err = (e_in > 0.0) ? fabs(e_out / e_in - 1.0) : 1.0;

            TtsFrameStreamer strm;
            std::vector<float> ck1(2500u), ck2(2600u);
            for (size_t i = 0; i < ck1.size(); ++i) ck1[i] = 0.5f;
            for (size_t i = 0; i < ck2.size(); ++i) ck2[i] = 0.5f;
            std::vector<uint32_t> f_sizes;
            std::vector<float> streamed_pcm;
            auto scb = [&](uint32_t, const float* p, uint32_t n) {
                f_sizes.push_back(n);
                streamed_pcm.insert(streamed_pcm.end(), p, p + n);
            };
            strm.push_chunk(ck1, scb);
            strm.push_chunk(ck2, scb);
            strm.flush(scb);
            /* Expected total = 2500 + 2600 - 240 = 4860 samples -> frames [1920, 1920, 1020], DC stays exact 0.5! */
            bool stream_ok = (f_sizes.size() == 3 && f_sizes[0] == 1920u && f_sizes[1] == 1920u && f_sizes[2] == 1020u &&
                              streamed_pcm.size() == 4860u);
            for (float v : streamed_pcm) if (fabs(v - 0.5f) > 1e-5f) stream_ok = false;

            /* 3b. Verify GPU 80 ms (1920-sample) TtsFrameStreamer coherent energy preservation & zero-click continuity */
            TtsFrameStreamer gpu_strm;
            gpu_strm.gpu_ctx = &ctx;
            gpu_strm.xfade_samples = kTtsStreamXfadeSamples;
            const uint32_t g_n1 = 6000u, g_n2 = 6000u;
            std::vector<float> g_ck1(g_n1), g_ck2(g_n2);
            for (uint32_t i = 0; i < g_n1; ++i) g_ck1[i] = (float)sin(2.0 * M_PI * 220.0 * (double)i / (double)kTtsSampleRate);
            for (uint32_t i = 0; i < g_n2; ++i) {
                uint32_t g_pos = (g_n1 - kTtsStreamXfadeSamples) + i;
                g_ck2[i] = (float)sin(2.0 * M_PI * 220.0 * (double)g_pos / (double)kTtsSampleRate);
            }
            std::vector<float> gpu_stitched;
            uint32_t first_chunk_frames = 0u;
            auto gcb = [&](uint32_t, const float* p, uint32_t n) {
                gpu_stitched.insert(gpu_stitched.end(), p, p + n);
            };
            gpu_strm.push_chunk(g_ck1, gcb);
            first_chunk_frames = gpu_strm.frames_emitted;
            gpu_strm.push_chunk(g_ck2, gcb);
            gpu_strm.flush(gcb);
            double gpu_xf_max_err = 0.0;
            size_t g_exp_n = g_n1 + g_n2 - kTtsStreamXfadeSamples;
            if (gpu_stitched.size() == g_exp_n && first_chunk_frames >= 2u) {
                for (size_t i = 0; i < g_exp_n; ++i) {
                    double ref = sin(2.0 * M_PI * 220.0 * (double)i / (double)kTtsSampleRate);
                    gpu_xf_max_err = std::max(gpu_xf_max_err, fabs((double)gpu_stitched[i] - ref));
                }
            } else {
                gpu_xf_max_err = 1.0;
            }
            if (gpu_xf_max_err > 1e-5 || xfade_energy_err > 1e-6) stream_ok = false;

            /* 4. Verify CJK spaceless sentence chunking + Adaptive low-latency first-chunk clause splitting + G2P */
            size_t warmed_n = warmup_g2p_dictionaries();
            auto cjk_chunks = chunk_tts_sentences("你好世界。这是测试！真的吗？好的；下一行\n最后一句");
            auto en_chunks  = chunk_tts_sentences("Pi is 3.14. Next sentence! Done?");
            auto st_clause  = split_sentences_streaming(
                "When running neural models on Apple Silicon, unified memory bandwidth determines real time speech throughput across every single transformer layer. Next full sentence stays intact.");
            auto st_nopunct = split_sentences_streaming(
                "BloodEngine delivers native Apple Silicon neural speech synthesis running completely on Metal GPU hardware without Python runtime overhead at all.");
            auto st_short   = split_sentences_streaming("Hello world. Short second sentence.");
            auto st_cjk     = split_sentences_streaming("你好世界，今天天气很好，我们在苹果芯片上运行本地神经网络语音合成测试。");
            size_t w0_clause  = st_clause.empty()  ? 99u : tts_count_words(st_clause[0]);
            size_t w0_nopunct = st_nopunct.empty() ? 99u : tts_count_words(st_nopunct[0]);
            bool clause_ok = (st_clause.size() == 3u && w0_clause >= 3u && w0_clause <= 10u &&
                              st_clause[0].back() == ',' &&
                              st_clause[2] == "Next full sentence stays intact." &&
                              st_nopunct.size() == 2u && w0_nopunct >= 6u && w0_nopunct <= 10u &&
                              st_nopunct[0].size() >= 35u && st_nopunct[0].size() <= 55u &&
                              st_short.size() == 2u && st_short[0] == "Hello world." &&
                              st_cjk.size() == 2u);
            bool chunk_ok = (cjk_chunks.size() == 6 && en_chunks.size() == 3 && en_chunks[0] == "Pi is 3.14." && clause_ok);
            std::string ipa_en = g2p_to_ipa("Hello world", "en");
            std::string ipa_zh = g2p_to_ipa("你好世界。", "zh");
            std::string ipa_ja = g2p_to_ipa("こんにちは、きょうはテストです。", "ja");
            std::string ipa_ko = g2p_to_ipa("안녕하세요", "ko");
            std::string ipa_ko_auto = g2p_to_ipa("안녕하세요, 한국어!", "en");
            std::string ipa_es = g2p_to_ipa("Hola mundo, español!", "es");
            std::string ipa_fr = g2p_to_ipa("Bonjour monde, français!", "fr");
            bool ko_ok = (ipa_ko == "annj\xCA\x8C\xC5\x8Bhasejo" &&
                          ipa_ko_auto.find("annj\xCA\x8C\xC5\x8Bhasejo") == 0u &&
                          ipa_ko_auto.find("han\xC9\xA1u\xC9\xA1\xCA\x8C") != std::string::npos);

            /* 5. Verify >510 phoneme sub-chunking (seq_len <= 512) on both clause/space text & unspaced raw IPA */
            bool subchunk_ok = true;
            {
                std::unordered_map<std::string, uint32_t> svocab = {
                    {"a", 1u}, {"n", 2u}, {"j", 3u}, {"\xCA\x8C", 4u}, {"\xC5\x8B", 5u},
                    {"h", 6u}, {"s", 7u}, {"e", 8u}, {"o", 9u}, {"k", 10u}, {" ", 11u}, {",", 12u}
                };
                std::string long_clause_ipa = "/";
                for (int r = 0; r < 110; ++r) long_clause_ipa += "annj\xCA\x8C\xC5\x8Bhasejo, ";
                long_clause_ipa += "/";
                auto sc1 = encode_and_subchunk_ids({ long_clause_ipa }, "ko", svocab, 510u);
                size_t inner1 = 0u;
                if (sc1.size() < 3u) subchunk_ok = false;
                for (const auto& c : sc1) {
                    if (c.size() < 3u || c.size() > 512u || c.front() != 0u || c.back() != 0u) subchunk_ok = false;
                    inner1 += (c.size() - 2u);
                }
                if (inner1 != 110u * 14u) subchunk_ok = false;

                /* Unspaced continuous IPA (>1200 phonemes) falls back cleanly to IPA boundary at 510 */
                std::string unspaced_ipa = "/" + std::string(1250u, 'a') + "/";
                auto sc2 = encode_and_subchunk_ids({ unspaced_ipa }, "en", svocab, 510u);
                if (sc2.size() != 3u || sc2[0].size() != 512u || sc2[1].size() != 512u || sc2[2].size() != 232u) {
                    subchunk_ok = false;
                }
            }

            /* 6. Verify .bin & .npy voice pack loading + weighted blending (vA:0.6,vB:0.4) + fail-fast validation */
            bool voice_ok = true;
            bool vblend_ok = true;
            {
                char tdir_tpl[] = "/tmp/be_tts_vp_XXXXXX";
                char* tdir = mkdtemp(tdir_tpl);
                if (tdir) {
                    std::string d(tdir);
                    mkdir((d + "/voices").c_str(), 0700);
                    const uint32_t S_t = 128u;
                    std::vector<float> ref_vp(2u * 2u * S_t), ref_vp2(2u * 2u * S_t);
                    for (size_t i = 0; i < ref_vp.size(); ++i) {
                        ref_vp[i]  = 0.01f * (float)(i + 1u);
                        ref_vp2[i] = -0.02f * (float)((i % 37u) + 1u);
                    }

                    /* Write .bin voice pack */
                    {
                        FILE* fb = fopen((d + "/voices/test_bin.bin").c_str(), "wb");
                        if (fb) { fwrite(ref_vp.data(), 4, ref_vp.size(), fb); fclose(fb); }
                    }
                    /* Write .npy v1.0 float32 voice pack (distinct vector for weighted blend verification) */
                    {
                        std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 1, 256), }";
                        while ((10u + hdr.size() + 1u) % 64u != 0u) hdr.push_back(' ');
                        hdr.push_back('\n');
                        uint16_t hlen = (uint16_t)hdr.size();
                        uint8_t pre[10] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (uint8_t)(hlen & 0xFFu), (uint8_t)(hlen >> 8u) };
                        FILE* fn = fopen((d + "/voices/test_npy.npy").c_str(), "wb");
                        if (fn) { fwrite(pre, 1, 10, fn); fwrite(hdr.data(), 1, hdr.size(), fn); fwrite(ref_vp2.data(), 4, ref_vp2.size(), fn); fclose(fn); }
                    }
                    std::vector<float> got_bin, got_npy, got_miss;
                    std::string err_bin, err_npy, err_miss;
                    if (!load_kokoro_voice_pack(d, "test_bin", S_t, got_bin, err_bin) || got_bin != ref_vp) voice_ok = false;
                    if (!load_kokoro_voice_pack(d, "test_npy", S_t, got_npy, err_npy) || got_npy != ref_vp2) voice_ok = false;
                    if (load_kokoro_voice_pack(d, "missing_voice_xyz", S_t, got_miss, err_miss) || err_miss.empty()) voice_ok = false;

                    /* Weighted voice blending tests: 0.6/0.4, unnormalized 3:1 -> 0.75/0.25, legacy '+', and fail-fast checks */
                    std::vector<float> got_b64, got_b31, got_bpl, got_bad;
                    std::string e_b;
                    if (!load_kokoro_voice_pack(d, "test_bin:0.6,test_npy:0.4", S_t, got_b64, e_b) || got_b64.size() != ref_vp.size()) {
                        vblend_ok = false;
                    } else {
                        for (size_t i = 0; i < ref_vp.size(); ++i) {
                            double exp_v = 0.6 * (double)ref_vp[i] + 0.4 * (double)ref_vp2[i];
                            if (fabs((double)got_b64[i] - exp_v) > 1e-5) { vblend_ok = false; break; }
                        }
                    }
                    if (!load_kokoro_voice_pack(d, "test_bin:3,test_npy:1", S_t, got_b31, e_b) || got_b31.size() != ref_vp.size()) {
                        vblend_ok = false;
                    } else {
                        for (size_t i = 0; i < ref_vp.size(); ++i) {
                            double exp_v = 0.75 * (double)ref_vp[i] + 0.25 * (double)ref_vp2[i];
                            if (fabs((double)got_b31[i] - exp_v) > 1e-5) { vblend_ok = false; break; }
                        }
                    }
                    if (!load_kokoro_voice_pack(d, "test_bin+test_npy", S_t, got_bpl, e_b) || got_bpl.size() != ref_vp.size()) {
                        vblend_ok = false;
                    } else {
                        for (size_t i = 0; i < ref_vp.size(); ++i) {
                            double exp_v = 0.5 * (double)ref_vp[i] + 0.5 * (double)ref_vp2[i];
                            if (fabs((double)got_bpl[i] - exp_v) > 1e-5) { vblend_ok = false; break; }
                        }
                    }
                    if (load_kokoro_voice_pack(d, "test_bin:0.6,unknown_voice:0.4", S_t, got_bad, e_b) || e_b.empty()) vblend_ok = false;
                    if (load_kokoro_voice_pack(d, "test_bin:-0.2,test_npy:1.2", S_t, got_bad, e_b) || e_b.empty()) vblend_ok = false;
                    if (load_kokoro_voice_pack(d, "test_bin:nan,test_npy:0.5", S_t, got_bad, e_b) || e_b.empty()) vblend_ok = false;
                    if (load_kokoro_voice_pack(d, "test_bin:0,test_npy:0", S_t, got_bad, e_b) || e_b.empty()) vblend_ok = false;

                    unlink((d + "/voices/test_bin.bin").c_str());
                    unlink((d + "/voices/test_npy.npy").c_str());
                    rmdir((d + "/voices").c_str());
                    rmdir(d.c_str());
                } else {
                    voice_ok = false;
                    vblend_ok = false;
                }
            }

            /* 7. Verify fail-fast on missing or invalid/empty-vocab config.json BEFORE Metal init or weight loading */
            bool cfg_ok = true;
            {
                char cdir_tpl[] = "/tmp/be_tts_cfg_XXXXXX";
                char* cdir = mkdtemp(cdir_tpl);
                if (cdir) {
                    std::string d(cdir);
                    std::unordered_map<std::string, uint32_t> tv;
                    std::string cerr;
                    /* A: Missing config.json -> fail fast without initializing Metal */
                    if (load_kokoro_vocab_checked(d, tv, cerr) ||
                        cerr.find("missing or invalid config.json / empty vocab") == std::string::npos) {
                        cfg_ok = false;
                    }
                    {
                        MtlTtsCtx cold_ctx;
                        if (run_kokoro_tts(cold_ctx, d, "hello", "af_heart", "en", 1.0f, "", false, false, metal_aot_on) == 0 ||
                            cold_ctx.dev != nil) {
                            cfg_ok = false;
                        }
                    }
                    /* B: Empty vocab config.json -> fail fast without initializing Metal */
                    {
                        FILE* fc = fopen((d + "/config.json").c_str(), "wb");
                        const char* empty_cfg = "{\"vocab\": {}}";
                        if (fc) { fwrite(empty_cfg, 1, strlen(empty_cfg), fc); fclose(fc); }
                    }
                    cerr.clear();
                    if (load_kokoro_vocab_checked(d, tv, cerr) ||
                        cerr.find("missing or invalid config.json / empty vocab") == std::string::npos) {
                        cfg_ok = false;
                    }
                    {
                        MtlTtsCtx cold_ctx;
                        if (run_kokoro_tts(cold_ctx, d, "hello", "af_heart", "en", 1.0f, "", false, false, metal_aot_on) == 0 ||
                            cold_ctx.dev != nil) {
                            cfg_ok = false;
                        }
                    }
                    /* C: Valid non-empty vocab config.json -> passes */
                    {
                        FILE* fc = fopen((d + "/config.json").c_str(), "wb");
                        const char* ok_cfg = "{\"vocab\": {\"a\": 1, \"b\": 2}}";
                        if (fc) { fwrite(ok_cfg, 1, strlen(ok_cfg), fc); fclose(fc); }
                    }
                    cerr.clear();
                    if (!load_kokoro_vocab_checked(d, tv, cerr) || tv.size() != 2u || tv["a"] != 1u || tv["b"] != 2u) {
                        cfg_ok = false;
                    }
                    unlink((d + "/config.json").c_str());
                    rmdir(d.c_str());
                } else {
                    cfg_ok = false;
                }
            }

            /* 8. Verify English orthographic 'c' G2P mapping + Multi-Lang G2P (EN/KO/JA-Kana/ZH-Pinyin/ES/FR/DE) */
            std::string ipa_c_main = simple_english_to_ipa("calm crossed city back");
            std::string ipa_c_more = simple_english_to_ipa("center cycle cat church");
            std::string ipa_ed_t   = simple_english_to_ipa("chased a walked helped kissed watched washed");
            std::string ipa_ed_id  = simple_english_to_ipa("wanted needed started");
            std::string ipa_ed_d   = simple_english_to_ipa("played called moved red shed");
            bool g2p_c_ok = (ipa_c_main.find('c') == std::string::npos &&
                             ipa_c_more.find('c') == std::string::npos &&
                             ipa_c_main.find("k\xC3\xA6lm") != std::string::npos &&
                             ipa_c_main.find("k\xC9\xB9O") != std::string::npos &&
                             ipa_c_main.find("s\xC9\xAAty") != std::string::npos &&
                             ipa_c_main.find("b\xC3\xA6k") != std::string::npos &&
                             ipa_c_main.find("b\xC3\xA6kk") == std::string::npos &&
                             ipa_c_more.find("s\xC9\x9Bnt") == 0u &&
                             ipa_c_more.find("sykl") != std::string::npos &&
                             ipa_c_more.find("k\xC3\xA6t") != std::string::npos &&
                             ipa_c_more.find("\xCA\xA7") != std::string::npos &&
                             ipa_ed_t.find("\xCA\xA7\xC3\xA6st \xC9\x99") != std::string::npos &&
                             ipa_ed_t.find("w\xC3\xA6lkt") != std::string::npos &&
                             ipa_ed_t.find("h\xC9\x9Blpt") != std::string::npos &&
                             ipa_ed_t.find("k\xC9\xAAsst") != std::string::npos &&
                             ipa_ed_t.find("w\xC3\xA6t\xCA\xA7t") != std::string::npos &&
                             ipa_ed_t.find("w\xC3\xA6\xCA\x83t") != std::string::npos &&
                             ipa_ed_t.find("\xC9\x9B""d") == std::string::npos &&
                             ipa_ed_id.find("w\xC3\xA6nt\xC9\xAA""d") != std::string::npos &&
                             ipa_ed_id.find("ni\xCB\x90""d\xC9\xAA""d") != std::string::npos &&
                             ipa_ed_id.find("st\xC3\xA6\xC9\xB9t\xC9\xAA""d") != std::string::npos &&
                             ipa_ed_d.find("pl\xC3\xA6yd") != std::string::npos &&
                             ipa_ed_d.find("k\xC3\xA6lld") != std::string::npos &&
                             ipa_ed_d.find("mOvd") != std::string::npos &&
                             ipa_ed_d.find("\xC9\xB9\xC9\x9B""d") != std::string::npos &&
                             ipa_ed_d.find("\xCA\x83\xC9\x9B""d") != std::string::npos);

            std::string ipa_zh_py  = g2p_to_ipa("ni3 hao3 zhong1 wen2 n\xC7\x90 h\xC7\x8Eo", "zh");
            std::string ipa_ja_ext = g2p_to_ipa("ぎゃく じゃんけん ファイト パーティー", "ja");
            std::string ipa_de     = g2p_to_ipa("Hallo Welt! Ich spreche Deutsch, sch\xC3\xB6""ne Musik und Buch.", "de");
            std::string ipa_es_ext = g2p_to_ipa("guerra ping\xC3\xBC""ino examen", "es");
            std::string ipa_fr_ext = g2p_to_ipa("merci beaucoup famille g\xC3\xA9""nie", "fr");
            bool lang7_ok = (ipa_zh_py.find("ni\xE2\x86\x93") != std::string::npos &&
                             ipa_zh_py.find("xau\xE2\x86\x93") != std::string::npos &&
                             ipa_zh_py.find("t\xCA\x82\xCA\x8A\xC5\x8B\xE2\x86\x92") != std::string::npos &&
                             ipa_ja_ext.find("\xC9\xA1ja") != std::string::npos &&
                             ipa_ja_ext.find("d\xCA\x91""a") != std::string::npos &&
                             ipa_ja_ext.find("\xC9\xB8""a") != std::string::npos &&
                             ipa_ja_ext.find("ti\xCB\x90") != std::string::npos &&
                             ipa_de.find("h\xCB\x88""alo") != std::string::npos &&
                             ipa_de.find("\xCA\x83p\xCA\x81") != std::string::npos &&
                             ipa_de.find("\xC3\xA7") != std::string::npos &&
                             ipa_de.find("bux") != std::string::npos &&
                             ipa_es_ext.find("\xC9\xA1""era") != std::string::npos &&
                             ipa_es_ext.find("ks") != std::string::npos &&
                             ipa_fr_ext.find("ij") != std::string::npos &&
                             ipa_fr_ext.find("\xCA\x92""eni") != std::string::npos);

            /* 9. Verify GPU-Fused be_tts_istft_ola vs CPU FP64 SmallStft::inverse (both apply_post=0 & apply_post=1, 1.0s + prime tail) + ABBA speedup */
            double istft_err = 0.0, istft_cos = 0.0, istft_abba_x = 1.0, istft_gpu_ms = 0.0, istft_cpu_ms = 0.0;
            bool istft_ok = true;
            {
                SmallStft st_ref;
                st_ref.init(20u, 5u);
                /* Check A: 1.0s @ 24kHz (T_stft=4801 -> 24000 samples) with fused apply_post=1 (conv_post raw log-mag/phase -> PCM) */
                const uint32_t T_full = 4801u, N_full = (T_full - 1u) * st_ref.hop;
                std::vector<float> raw_post((size_t)T_full * 2u * st_ref.n_bins);
                std::vector<float> post_sp((size_t)T_full * 2u * st_ref.n_bins);
                for (uint32_t f = 0; f < T_full; ++f) {
                    for (uint32_t k = 0; k < st_ref.n_bins; ++k) {
                        float rm = -1.2f + 0.6f * sinf(0.031f * (float)f + 0.7f * (float)k);
                        float rp = 1.7f * cosf(0.023f * (float)f - 0.5f * (float)k);
                        raw_post[(size_t)f * 2u * st_ref.n_bins + k] = rm;
                        raw_post[(size_t)f * 2u * st_ref.n_bins + st_ref.n_bins + k] = rp;
                        post_sp[(size_t)f * 2u * st_ref.n_bins + k] = expf(std::max(-20.0f, std::min(20.0f, rm)));
                        post_sp[(size_t)f * 2u * st_ref.n_bins + st_ref.n_bins + k] = sinf(rp);
                    }
                }
                std::vector<float> ref_full = st_ref.inverse(post_sp.data(), T_full);

                id<MTLBuffer> b_raw = [ctx.dev newBufferWithBytes:raw_post.data() length:raw_post.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_sp0 = [ctx.dev newBufferWithBytes:post_sp.data()  length:post_sp.size() * 4  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_out = [ctx.dev newBufferWithLength:(size_t)N_full * 4 options:MTLResourceStorageModeShared];

                auto run_gpu_istft = [&](id<MTLBuffer> inb, uint32_t out_n, uint32_t t_stft, uint32_t apply_post) -> double {
                    auto t0 = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> cbi = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enci = [cbi computeCommandEncoder];
                    ctx.enc_istft(enci, inb, b_out, out_n, t_stft, st_ref.n_fft, st_ref.hop, st_ref.n_bins, apply_post);
                    [enci endEncoding]; [cbi commit];
                    if (!be_tts_wait_cb(cbi, "selftest_istft")) { cb_ok = false; istft_ok = false; }
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };

                /* Parity 1: fused apply_post=1 on 24,000 samples */
                (void)run_gpu_istft(b_raw, N_full, T_full, 1u);
                const float* gpu_full = (const float*)[b_out contents];
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (uint32_t i = 0; i < N_full; ++i) {
                    if (!std::isfinite(gpu_full[i])) istft_ok = false;
                    istft_err = std::max(istft_err, fabs((double)gpu_full[i] - (double)ref_full[i]));
                    dot += (double)gpu_full[i] * (double)ref_full[i];
                    na  += (double)gpu_full[i] * (double)gpu_full[i];
                    nb  += (double)ref_full[i] * (double)ref_full[i];
                }
                istft_cos = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;

                /* Parity 2: unfused apply_post=0 on odd prime T_stft=317 (1,580 samples, non-multiple of 256!) */
                const uint32_t T_pr = 317u, N_pr = (T_pr - 1u) * st_ref.hop;
                std::vector<float> ref_pr = st_ref.inverse(post_sp.data(), T_pr);
                (void)run_gpu_istft(b_sp0, N_pr, T_pr, 0u);
                const float* gpu_pr = (const float*)[b_out contents];
                for (uint32_t i = 0; i < N_pr; ++i) {
                    if (!std::isfinite(gpu_pr[i])) istft_ok = false;
                    istft_err = std::max(istft_err, fabs((double)gpu_pr[i] - (double)ref_pr[i]));
                }

                /* Palindromic ABBA Benchmark: CPU SmallStft::inverse (1.0s audio) vs GPU be_tts_istft_ola (apply_post=1) */
                auto run_cpu_istft = [&]() -> double {
                    auto t0 = std::chrono::steady_clock::now();
                    std::vector<float> tmp(post_sp.size());
                    for (uint32_t f = 0; f < T_full; ++f) {
                        for (uint32_t k = 0; k < st_ref.n_bins; ++k) {
                            tmp[(size_t)f * 2u * st_ref.n_bins + k] = expf(std::max(-20.0f, std::min(20.0f, raw_post[(size_t)f * 2u * st_ref.n_bins + k])));
                            tmp[(size_t)f * 2u * st_ref.n_bins + st_ref.n_bins + k] = sinf(raw_post[(size_t)f * 2u * st_ref.n_bins + st_ref.n_bins + k]);
                        }
                    }
                    volatile float sink = st_ref.inverse(tmp.data(), T_full)[0];
                    (void)sink;
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };
                std::vector<double> cpu_ms, gpu_ms;
                for (int rd = 0; rd < 5; ++rd) {
                    cpu_ms.push_back(run_cpu_istft());                    /* A */
                    gpu_ms.push_back(run_gpu_istft(b_raw, N_full, T_full, 1u)); /* B */
                    gpu_ms.push_back(run_gpu_istft(b_raw, N_full, T_full, 1u)); /* B */
                    cpu_ms.push_back(run_cpu_istft());                    /* A */
                }
                std::sort(cpu_ms.begin(), cpu_ms.end());
                std::sort(gpu_ms.begin(), gpu_ms.end());
                istft_cpu_ms = cpu_ms[cpu_ms.size() / 2];
                istft_gpu_ms = gpu_ms[gpu_ms.size() / 2];
                istft_abba_x = (istft_gpu_ms > 0.0) ? (istft_cpu_ms / istft_gpu_ms) : 1.0;
                if (!(istft_err < 1e-4) || !(istft_cos > 0.99999) || !(istft_abba_x > 2.0)) istft_ok = false;
            }

            /* Verify RIFF/WAVE Reference Audio Decoder (PCM 8/16/24/32 + IEEE F32/F64 + 0xFFFE + 48k->24k resample) */
            bool ref_wav_ok = true;
            {
                auto mk_wav = [](uint16_t fmt, uint16_t ch, uint16_t bps, uint32_t sr, const std::vector<uint8_t>& raw, bool ext) {
                    std::vector<uint8_t> w;
                    auto p4 = [&](uint32_t v) { uint8_t b[4]; memcpy(b, &v, 4); w.insert(w.end(), b, b + 4); };
                    auto p2 = [&](uint16_t v) { uint8_t b[2]; memcpy(b, &v, 2); w.insert(w.end(), b, b + 2); };
                    auto ps = [&](const char* s) { w.insert(w.end(), (const uint8_t*)s, (const uint8_t*)s + 4); };
                    uint32_t fsz = ext ? 40u : 16u, dsz = (uint32_t)raw.size();
                    ps("RIFF"); p4(4u + 8u + fsz + 8u + 4u + 8u + dsz); ps("WAVE");
                    ps("JUNK"); p4(4u); p4(0u); /* verify arbitrary subchunk skipping */
                    ps("fmt "); p4(fsz); p2(ext ? (uint16_t)0xFFFEu : fmt); p2(ch); p4(sr);
                    p4(sr * ch * (bps / 8u)); p2(ch * (bps / 8u)); p2(bps);
                    if (ext) { p2(22u); p2(bps); p4(0u); p2(fmt); for (int k = 0; k < 14; ++k) w.push_back(0u); }
                    ps("data"); p4(dsz); w.insert(w.end(), raw.begin(), raw.end());
                    return w;
                };
                std::vector<uint8_t> r24(120u * 2u * 3u);
                for (uint32_t i = 0; i < 120u; ++i) {
                    int32_t ql = (int32_t)llround(0.4 * 8388608.0), qr = (int32_t)llround(-0.2 * 8388608.0);
                    uint8_t* p = &r24[i * 6u];
                    p[0] = (uint8_t)(ql & 0xFF); p[1] = (uint8_t)((ql >> 8) & 0xFF); p[2] = (uint8_t)((ql >> 16) & 0xFF);
                    p[3] = (uint8_t)(qr & 0xFF); p[4] = (uint8_t)((qr >> 8) & 0xFF); p[5] = (uint8_t)((qr >> 16) & 0xFF);
                }
                auto w24 = mk_wav(1u, 2u, 24u, 48000u, r24, true);
                BeTtsRefAudio mono_out, st_out;
                if (!be_tts_decode_riff_wave_bytes(w24.data(), w24.size(), 24000u, false, mono_out) ||
                    mono_out.sample_rate != 24000u || mono_out.channels != 1u || mono_out.pcm.size() != 60u ||
                    fabsf(mono_out.pcm[10] - 0.1f) > 1e-4f) ref_wav_ok = false;
                if (!be_tts_decode_riff_wave_bytes(w24.data(), w24.size(), 24000u, true, st_out) ||
                    st_out.channels != 2u || st_out.pcm.size() != 120u ||
                    fabsf(st_out.pcm[20] - 0.4f) > 1e-4f || fabsf(st_out.pcm[21] + 0.2f) > 1e-4f) ref_wav_ok = false;
                std::vector<uint8_t> r8 = { 64u, 192u, 128u, 255u };
                auto w8 = mk_wav(1u, 1u, 8u, 24000u, r8, false);
                BeTtsRefAudio o8;
                if (!be_tts_decode_riff_wave_bytes(w8.data(), w8.size(), 24000u, false, o8) ||
                    o8.pcm.size() != 4u || fabsf(o8.pcm[0] + 0.5f) > 1e-5f || fabsf(o8.pcm[1] - 0.5f) > 1e-5f) ref_wav_ok = false;
            }

            bool g2p_ok = (warmed_n >= 100u && !ipa_en.empty() && !ipa_zh.empty() &&
                           !ipa_ja.empty() && ko_ok && g2p_c_ok && !ipa_es.empty() && !ipa_fr.empty() && lang7_ok);

            bool ok = (cb_ok && adain_err < 1e-5 && ct_err < 2e-3 && xfade_err < 1e-6 &&
                       xfade_energy_err < 1e-6 && gpu_xf_max_err < 1e-5 && stream_ok &&
                       chunk_ok && subchunk_ok && voice_ok && vblend_ok && cfg_ok &&
                       g2p_ok && g2p_c_ok && lang7_ok && istft_ok && ref_wav_ok);
            printf("METAL_TTS_SELFTEST nax=%d adain_snake_err=%.3e conv_t1d_err=%.3e xfade_err=%.3e "
                   "xfade_energy_err=%.3e gpu_xf_err=%.3e istft_err=%.3e istft_cos=%.6f "
                   "istft_cpu_ms=%.3f istft_gpu_ms=%.3f istft_abba_x=%.2fx istft_ok=%d ref_wav_ok=%d "
                   "clause_w0=%zu/%zu stream_ok=%d chunk_ok=%d subchunk510_ok=%d ko_ok=%d "
                   "voice_ok=%d vblend_ok=%d cfg_ok=%d g2p_ok=%d g2p_c_ok=%d lang7_ok=%d warmed=%zu PASS=%d\n",
                   ctx.has_nax ? 1 : 0, adain_err, ct_err, xfade_err,
                   xfade_energy_err, gpu_xf_max_err, istft_err, istft_cos,
                   istft_cpu_ms, istft_gpu_ms, istft_abba_x, istft_ok ? 1 : 0, ref_wav_ok ? 1 : 0,
                   w0_clause, w0_nopunct, stream_ok ? 1 : 0, chunk_ok ? 1 : 0,
                   subchunk_ok ? 1 : 0, ko_ok ? 1 : 0, voice_ok ? 1 : 0, vblend_ok ? 1 : 0,
                   cfg_ok ? 1 : 0, g2p_ok ? 1 : 0, g2p_c_ok ? 1 : 0, lang7_ok ? 1 : 0,
                   warmed_n, ok ? 1 : 0);
            return ok ? 0 : 1;
        }
        (void)turbo_mode;
        if (!ref_audio.empty()) {
            BeTtsRefAudio rwav;
            if (!be_tts_load_ref_audio_wav(ref_audio, 24000u, false, rwav)) {
                fprintf(stderr, "Failed to decode --ref-audio WAV '%s'\n", ref_audio.c_str());
                return 2;
            }
        }
        if (model_dir.empty()) { fprintf(stderr, "Missing --model <kokoro-dir>\n"); return 2; }
        BeTtsLatencyGuard latency_guard;
        (void)latency_guard;
        MtlTtsCtx ctx;
        return run_kokoro_tts(ctx, model_dir, text, voice, lang, speed, out_wav, stream_frames, profile_ms, metal_aot_on);
    }
}

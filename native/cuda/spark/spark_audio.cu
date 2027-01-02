/*
 * spark_audio.cu — Native CUDA Parakeet-TDT 0.6B v3 FastConformer-TDT Speech/Audio ASR Engine.
 *
 * Implements:
 *   - 16 kHz Slaney 128-bin pre-emphasized log-mel frontend (be_parakeet_common.h)
 *   - Zero-spill CUDA 8x Depthwise-Separable Conv2D Subsampling (OHWI k=3 s=2 + Pointwise 1x1)
 *   - Zero-spill CUDA 24-Layer FastConformer Encoder (Macaron 0.5x FFN, Transformer-XL RelPosMHA
 *     with zero-copy idx_rel = (T-1) - t_q + t_k, GLU + 9-tap Depthwise Conv1D + BatchNorm1d + SiLU)
 *   - GPU joint.enc projection + 2-Layer 640-dim LSTM + TDT Duration-Skip Greedy Transducer Decoder
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "../common/be_parakeet_common.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <dlfcn.h>
#include "be_quant_math.cuh"
#include <chrono>
#include <unordered_map>

namespace bloodengine::spark::audio {

using bloodengine::cuda_math::be_launch_pdl;
using bloodengine::cuda_math::load_u4_l1_noalloc;

static inline bool audio_pdl_enabled(const cudaDeviceProp& prop) {
    if (const char* no_pdl = std::getenv("BE_NO_PDL"); no_pdl != nullptr && no_pdl[0] != '\0' && no_pdl[0] != '0') {
        return false;
    }
    if (const char* env = std::getenv("BE_AUDIO_PDL"); env != nullptr && env[0] != '\0') {
        return (env[0] != '0') && (prop.major >= 9);
    }
    return prop.major >= 12;
}

__device__ __forceinline__ float4 audio_ld_f4_stream(const float* base, size_t idx4) {
    const uint4 u = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(base), idx4);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                       __uint_as_float(u.z), __uint_as_float(u.w));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ float silu_d(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sig_d(float x)  { return 1.0f / (1.0f + expf(-x)); }

static __global__ __launch_bounds__(128, 4) void k_a_conv2d_k3s2(
    const float* __restrict__ inp, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t T_in, uint32_t W_in, uint32_t C_in,
    uint32_t T_out, uint32_t W_out, uint32_t C_out,
    uint32_t dw, uint32_t do_relu)
{
    BE_PDL_ENTRY();
    const uint32_t co = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t wo = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t to = blockIdx.z;
    if (co < C_out && wo < W_out && to < T_out) {
        const int ti0 = static_cast<int>(to * 2u) - 1;
        const int wi0 = static_cast<int>(wo * 2u) - 1;
        float acc = b[co];
        if (dw != 0u) {
            const float* wc = w + static_cast<size_t>(co) * 9u;
            for (int kt = 0; kt < 3; ++kt) {
                int ti = ti0 + kt;
                if (ti < 0 || static_cast<uint32_t>(ti) >= T_in) continue;
                for (int kw = 0; kw < 3; ++kw) {
                    int wi = wi0 + kw;
                    if (wi < 0 || static_cast<uint32_t>(wi) >= W_in) continue;
                    acc = fmaf(inp[(static_cast<size_t>(ti) * W_in + static_cast<uint32_t>(wi)) * C_in + co], wc[kt * 3 + kw], acc);
                }
            }
        } else {
            const float* wc = w + static_cast<size_t>(co) * 9u * C_in;
            for (int kt = 0; kt < 3; ++kt) {
                int ti = ti0 + kt;
                if (ti < 0 || static_cast<uint32_t>(ti) >= T_in) continue;
                for (int kw = 0; kw < 3; ++kw) {
                    int wi = wi0 + kw;
                    if (wi < 0 || static_cast<uint32_t>(wi) >= W_in) continue;
                    const float* in_px = inp + (static_cast<size_t>(ti) * W_in + static_cast<uint32_t>(wi)) * C_in;
                    const float* w_px  = wc + static_cast<size_t>(kt * 3 + kw) * C_in;
                    for (uint32_t ci = 0; ci < C_in; ++ci) acc = fmaf(in_px[ci], w_px[ci], acc);
                }
            }
        }
        if (do_relu != 0u && acc < 0.0f) acc = 0.0f;
        out[(static_cast<size_t>(to) * W_out + wo) * C_out + co] = acc;
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_a_pw2d_relu(
    const float* __restrict__ inp, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t T, uint32_t W, uint32_t C, uint32_t transpose_cm)
{
    BE_PDL_ENTRY();
    const uint32_t co = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t wi = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t ti = blockIdx.z;
    if (co < C && wi < W && ti < T) {
        const float* in_px = inp + (static_cast<size_t>(ti) * W + wi) * C;
        const float* wr = w + static_cast<size_t>(co) * C;
        float acc = b[co];
        const bool vec4 = ((C & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(in_px) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
        if (vec4) {
            const uint32_t c4_end = C >> 2u;
            for (uint32_t c4 = 0u; c4 < c4_end; ++c4) {
                const float4 iv = audio_ld_f4_stream(in_px, c4);
                const float4 wv = audio_ld_f4_stream(wr, c4);
                acc = fmaf(iv.x, wv.x, fmaf(iv.y, wv.y, fmaf(iv.z, wv.z, fmaf(iv.w, wv.w, acc))));
            }
        } else {
            for (uint32_t ci = 0; ci < C; ++ci) acc = fmaf(in_px[ci], wr[ci], acc);
        }
        if (acc < 0.0f) acc = 0.0f;
        if (transpose_cm != 0u) out[static_cast<size_t>(ti) * (C * W) + static_cast<size_t>(co) * W + wi] = acc;
        else out[(static_cast<size_t>(ti) * W + wi) * C + co] = acc;
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4) void k_a_linear_f32(
    const float* __restrict__ w, const float* __restrict__ b,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act, float res_scale)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m0 = blockIdx.y * 8u;
    if (row < N && m0 < M) {
        const uint32_t m_max = M - 1u, K4 = K >> 2u;
        const float* __restrict__ w_row = w + static_cast<size_t>(row) * K;
        const float* __restrict__ x0 = x + static_cast<size_t>(m0 + 0u < m_max ? m0 + 0u : m_max) * K;
        const float* __restrict__ x1 = x + static_cast<size_t>(m0 + 1u < m_max ? m0 + 1u : m_max) * K;
        const float* __restrict__ x2 = x + static_cast<size_t>(m0 + 2u < m_max ? m0 + 2u : m_max) * K;
        const float* __restrict__ x3 = x + static_cast<size_t>(m0 + 3u < m_max ? m0 + 3u : m_max) * K;
        const float* __restrict__ x4 = x + static_cast<size_t>(m0 + 4u < m_max ? m0 + 4u : m_max) * K;
        const float* __restrict__ x5 = x + static_cast<size_t>(m0 + 5u < m_max ? m0 + 5u : m_max) * K;
        const float* __restrict__ x6 = x + static_cast<size_t>(m0 + 6u < m_max ? m0 + 6u : m_max) * K;
        const float* __restrict__ x7 = x + static_cast<size_t>(m0 + 7u < m_max ? m0 + 7u : m_max) * K;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint32_t c4 = lane; c4 < K4; c4 += 32u) {
            const float4 wv = audio_ld_f4_stream(w_row, c4);
            const float4 v0 = audio_ld_f4_stream(x0, c4); a0 = fmaf(wv.x, v0.x, fmaf(wv.y, v0.y, fmaf(wv.z, v0.z, fmaf(wv.w, v0.w, a0))));
            const float4 v1 = audio_ld_f4_stream(x1, c4); a1 = fmaf(wv.x, v1.x, fmaf(wv.y, v1.y, fmaf(wv.z, v1.z, fmaf(wv.w, v1.w, a1))));
            const float4 v2 = audio_ld_f4_stream(x2, c4); a2 = fmaf(wv.x, v2.x, fmaf(wv.y, v2.y, fmaf(wv.z, v2.z, fmaf(wv.w, v2.w, a2))));
            const float4 v3 = audio_ld_f4_stream(x3, c4); a3 = fmaf(wv.x, v3.x, fmaf(wv.y, v3.y, fmaf(wv.z, v3.z, fmaf(wv.w, v3.w, a3))));
            const float4 v4 = audio_ld_f4_stream(x4, c4); a4 = fmaf(wv.x, v4.x, fmaf(wv.y, v4.y, fmaf(wv.z, v4.z, fmaf(wv.w, v4.w, a4))));
            const float4 v5 = audio_ld_f4_stream(x5, c4); a5 = fmaf(wv.x, v5.x, fmaf(wv.y, v5.y, fmaf(wv.z, v5.z, fmaf(wv.w, v5.w, a5))));
            const float4 v6 = audio_ld_f4_stream(x6, c4); a6 = fmaf(wv.x, v6.x, fmaf(wv.y, v6.y, fmaf(wv.z, v6.z, fmaf(wv.w, v6.w, a6))));
            const float4 v7 = audio_ld_f4_stream(x7, c4); a7 = fmaf(wv.x, v7.x, fmaf(wv.y, v7.y, fmaf(wv.z, v7.z, fmaf(wv.w, v7.w, a7))));
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
        a4 = warp_sum(a4); a5 = warp_sum(a5); a6 = warp_sum(a6); a7 = warp_sum(a7);
        if (lane == 0u) {
            const float bias = b ? b[row] : 0.0f;
            auto emit = [&](uint32_t u, float s_in) {
                if (m0 + u < M) {
                    float s = s_in + bias;
                    if (act == 1u) s = silu_d(s);
                    if (res_scale > 0.0f) y[static_cast<size_t>(m0 + u) * N + row] += res_scale * s;
                    else y[static_cast<size_t>(m0 + u) * N + row] = s;
                }
            };
            emit(0u, a0); emit(1u, a1); emit(2u, a2); emit(3u, a3);
            emit(4u, a4); emit(5u, a5); emit(6u, a6); emit(7u, a7);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_layernorm(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    __shared__ float sm0[8], sm1[8];
    if (m < M) {
        const float* xm = x + static_cast<size_t>(m) * D;
        float* ym = y + static_cast<size_t>(m) * D;
        const bool vec4 = (x != y) && ((D & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(ym) & 15ULL) == 0ULL);
        const uint32_t d4 = D >> 2u;
        float s1 = 0.0f;
        if (vec4) {
            for (uint32_t i = tid; i < d4; i += 256u) {
                const float4 v = audio_ld_f4_stream(xm, i);
                s1 += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (uint32_t i = tid; i < D; i += 256u) s1 += xm[i];
        }
        s1 = warp_sum(s1);
        if (lane == 0u) sm0[warp] = s1;
        __syncthreads();
        if (warp == 0u) {
            float t = warp_sum((lane < 8u) ? sm0[lane] : 0.0f);
            if (lane == 0u) sm0[0] = t / static_cast<float>(D);
        }
        __syncthreads();
        const float mean = sm0[0];
        float s2 = 0.0f;
        if (vec4) {
            for (uint32_t i = tid; i < d4; i += 256u) {
                const float4 v = audio_ld_f4_stream(xm, i);
                const float r0 = v.x - mean, r1 = v.y - mean, r2 = v.z - mean, r3 = v.w - mean;
                s2 = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3, s2))));
            }
        } else {
            for (uint32_t i = tid; i < D; i += 256u) { float d = xm[i] - mean; s2 = fmaf(d, d, s2); }
        }
        s2 = warp_sum(s2);
        if (lane == 0u) sm1[warp] = s2;
        __syncthreads();
        if (warp == 0u) {
            float t = warp_sum((lane < 8u) ? sm1[lane] : 0.0f);
            if (lane == 0u) sm1[0] = rsqrtf(t / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = sm1[0];
        if (vec4) {
            float4* ym4 = reinterpret_cast<float4*>(ym);
            for (uint32_t i = tid; i < d4; i += 256u) {
                const float4 xv = audio_ld_f4_stream(xm, i);
                const float4 wv = audio_ld_f4_stream(w, i);
                const float4 bv = audio_ld_f4_stream(b, i);
                ym4[i] = make_float4(
                    fmaf((xv.x - mean) * inv, wv.x, bv.x),
                    fmaf((xv.y - mean) * inv, wv.y, bv.y),
                    fmaf((xv.z - mean) * inv, wv.z, bv.z),
                    fmaf((xv.w - mean) * inv, wv.w, bv.w));
            }
        } else {
            for (uint32_t i = tid; i < D; i += 256u) ym[i] = fmaf((xm[i] - mean) * inv, w[i], b[i]);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(32, 8) void k_a_relpos_sdpa(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ r,
    const float* __restrict__ bu, const float* __restrict__ bv,
    float* __restrict__ out,
    uint32_t T, uint32_t H, uint32_t Hd, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x, tq = blockIdx.y, lane = threadIdx.x & 31u;
    if (h < H && tq < T) {
        const uint32_t D = H * Hd;
        const float* qh = q + static_cast<size_t>(tq) * D + h * Hd;
        const float* buh = bu + h * Hd, *bvh = bv + h * Hd;
        const float qu0 = qh[lane] + buh[lane],             qu1 = qh[32u + lane] + buh[32u + lane];
        const float qu2 = qh[64u + lane] + buh[64u + lane], qu3 = qh[96u + lane] + buh[96u + lane];
        const float qv0 = qh[lane] + bvh[lane],             qv1 = qh[32u + lane] + bvh[32u + lane];
        const float qv2 = qh[64u + lane] + bvh[64u + lane], qv3 = qh[96u + lane] + bvh[96u + lane];

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float m_max = -1e30f, l_sum = 0.0f;
        for (uint32_t tk = 0; tk < T; ++tk) {
            const uint32_t irel = (T - 1u) - tq + tk;
            const float* kh = k + static_cast<size_t>(tk) * D + h * Hd;
            const float* rh = r + static_cast<size_t>(irel) * D + h * Hd;
            float dot = qu0 * kh[lane] + qu1 * kh[32u + lane] + qu2 * kh[64u + lane] + qu3 * kh[96u + lane]
                      + qv0 * rh[lane] + qv1 * rh[32u + lane] + qv2 * rh[64u + lane] + qv3 * rh[96u + lane];
            float sc = warp_sum(dot) * scale;
            float m_new = fmaxf(m_max, sc);
            float alpha = (tk == 0u) ? 0.0f : expf(m_max - m_new);
            float beta  = expf(sc - m_new);
            l_sum = fmaf(l_sum, alpha, beta);
            const float* vh = v + static_cast<size_t>(tk) * D + h * Hd;
            a0 = fmaf(a0, alpha, beta * vh[lane]);
            a1 = fmaf(a1, alpha, beta * vh[32u + lane]);
            a2 = fmaf(a2, alpha, beta * vh[64u + lane]);
            a3 = fmaf(a3, alpha, beta * vh[96u + lane]);
            m_max = m_new;
        }
        const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float* oh = out + static_cast<size_t>(tq) * D + h * Hd;
        oh[lane] = a0 * inv;        oh[32u + lane] = a1 * inv;
        oh[64u + lane] = a2 * inv;  oh[96u + lane] = a3 * inv;
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_glu(
    const float* __restrict__ pw1, float* __restrict__ out, uint32_t T, uint32_t D)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(T) * D;
    if (idx < tot) {
        const uint32_t t = static_cast<uint32_t>(idx / D);
        const uint32_t d = static_cast<uint32_t>(idx - static_cast<size_t>(t) * D);
        const size_t base = static_cast<size_t>(t) * (2u * D);
        out[idx] = pw1[base + d] * sig_d(pw1[base + D + d]);
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_dwconv_bn_silu(
    const float* __restrict__ inp, const float* __restrict__ dw_w,
    const float* __restrict__ bn_sc, const float* __restrict__ bn_sh,
    float* __restrict__ out, uint32_t T, uint32_t D, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d < D && t < T) {
        const int pad = static_cast<int>(K >> 1u);
        const float* wd = dw_w + static_cast<size_t>(d) * K;
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            int ti = static_cast<int>(t) + static_cast<int>(k) - pad;
            if (ti >= 0 && static_cast<uint32_t>(ti) < T) acc = fmaf(inp[static_cast<size_t>(ti) * D + d], wd[k], acc);
        }
        out[static_cast<size_t>(t) * D + d] = silu_d(fmaf(acc, bn_sc[d], bn_sh[d]));
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((n & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL);
    if (vec4) {
        const size_t n4 = n >> 2u;
        uint2* dst2 = reinterpret_cast<uint2*>(dst);
        for (size_t i = tid; i < n4; i += stride) {
            const float4 v = audio_ld_f4_stream(src, i);
            uint2 out2;
            out2.x = bloodengine::cuda_math::pack_bf16x2_u32(v.x, v.y);
            out2.y = bloodengine::cuda_math::pack_bf16x2_u32(v.z, v.w);
            dst2[i] = out2;
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = bloodengine::cuda_math::f32_to_bf16_rn_exact(src[i]);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        dst[i] = bloodengine::cuda_math::bf16_to_f32_exact(src[i]);
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_a_bias_silu_f32(
    float* __restrict__ y, const float* __restrict__ b, uint32_t M, uint32_t N, uint32_t act)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t tot = static_cast<size_t>(M) * N;
    const bool vec4 = ((N & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL) &&
                      (!b || ((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0ULL));
    if (vec4) {
        const uint32_t n4 = N >> 2u;
        const size_t tot4 = static_cast<size_t>(M) * n4;
        float4* y4 = reinterpret_cast<float4*>(y);
        for (size_t i = tid; i < tot4; i += stride) {
            float4 v = y4[i];
            if (b) {
                const uint32_t c4 = static_cast<uint32_t>(i % n4);
                const float4 bv = audio_ld_f4_stream(b, c4);
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            if (act == 1u) {
                v.x = silu_d(v.x); v.y = silu_d(v.y); v.z = silu_d(v.z); v.w = silu_d(v.w);
            }
            y4[i] = v;
        }
    } else {
        for (size_t i = tid; i < tot; i += stride) {
            float v = y[i] + (b ? __ldg(&b[i % N]) : 0.0f);
            if (act == 1u) v = silu_d(v);
            y[i] = v;
        }
    }
    BE_PDL_TAIL();
}

/* Dynamic cuBLASLt loader so be_audio_cli runs Blackwell BF16 Tensor-Core GEMMs without extra CMake link flags. */
struct AudioCublasLt {
    using fn_create_t    = cublasStatus_t (*)(cublasLtHandle_t*);
    using fn_destroy_t   = cublasStatus_t (*)(cublasLtHandle_t);
    using fn_md_create_t = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
    using fn_md_dest_t   = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using fn_md_set_t    = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
    using fn_ml_create_t = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
    using fn_ml_dest_t   = cublasStatus_t (*)(cublasLtMatrixLayout_t);
    using fn_pr_create_t = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using fn_pr_dest_t   = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using fn_pr_set_t    = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
    using fn_heur_t      = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                                              cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                              cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
    using fn_matmul_t    = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
                                              const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t,
                                              const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
                                              const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

    struct AudioLtAlgoKey {
        uint32_t m_bucket;
        uint32_t n;
        uint32_t k;
        uint32_t dtype_tag; /* encodes (A,B,C dtype) + M alignment class */
        bool operator==(const AudioLtAlgoKey& o) const noexcept {
            return m_bucket == o.m_bucket && n == o.n && k == o.k && dtype_tag == o.dtype_tag;
        }
    };
    struct AudioLtAlgoKeyHash {
        size_t operator()(const AudioLtAlgoKey& x) const noexcept {
            uint64_t h = static_cast<uint64_t>(x.m_bucket) * 0x9E3779B97F4A7C15ULL;
            h ^= static_cast<uint64_t>(x.n) * 0xBF58476D1CE4E5B9ULL;
            h ^= static_cast<uint64_t>(x.k) * 0x94D049BB133111EBULL;
            h ^= static_cast<uint64_t>(x.dtype_tag) * 0xD6E8FEB86659FD93ULL;
            return static_cast<size_t>(h ^ (h >> 30u));
        }
    };
    struct AudioLtLayoutKey {
        uint32_t dtype;
        uint32_t rows;
        uint32_t cols;
        uint32_t ld;
        bool operator==(const AudioLtLayoutKey& o) const noexcept {
            return dtype == o.dtype && rows == o.rows && cols == o.cols && ld == o.ld;
        }
    };
    struct AudioLtLayoutKeyHash {
        size_t operator()(const AudioLtLayoutKey& x) const noexcept {
            uint64_t h = static_cast<uint64_t>(x.dtype) * 0x9E3779B97F4A7C15ULL;
            h ^= (static_cast<uint64_t>(x.rows) << 32u) | static_cast<uint64_t>(x.cols);
            h ^= static_cast<uint64_t>(x.ld) * 0x94D049BB133111EBULL;
            return static_cast<size_t>(h ^ (h >> 29u));
        }
    };
    struct AudioLtAlgoEntry {
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };

    static inline uint32_t lt_m_bucket(uint32_t M) noexcept {
        if (M <= 16u)   return 16u;
        if (M <= 32u)   return 32u;
        if (M <= 64u)   return 64u;
        if (M <= 128u)  return 128u;
        if (M <= 256u)  return 256u;
        if (M <= 512u)  return 512u;
        if (M <= 1024u) return 1024u;
        if (M <= 2048u) return 2048u;
        if (M <= 4096u) return 4096u;
        return (M + 4095u) & ~4095u;
    }

    static inline uint32_t lt_m_align_class(uint32_t M) noexcept {
        if ((M & 7u) == 0u) return 8u;
        if ((M & 3u) == 0u) return 4u;
        if ((M & 1u) == 0u) return 2u;
        return 1u;
    }

    void* dl = nullptr;
    cublasLtHandle_t handle = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 32ULL << 20;
    bool ok = false;
    cublasLtMatmulDesc_t       cached_op   = nullptr;
    cublasLtMatmulPreference_t cached_pref = nullptr;
    mutable std::unordered_map<AudioLtAlgoKey, AudioLtAlgoEntry, AudioLtAlgoKeyHash>        algo_cache;
    mutable std::unordered_map<AudioLtLayoutKey, cublasLtMatrixLayout_t, AudioLtLayoutKeyHash> layout_cache;
    mutable uint64_t cache_hits   = 0ULL;
    mutable uint64_t cache_misses = 0ULL;

    fn_create_t    p_create    = nullptr;
    fn_destroy_t   p_destroy   = nullptr;
    fn_md_create_t p_md_create = nullptr;
    fn_md_dest_t   p_md_dest   = nullptr;
    fn_md_set_t    p_md_set    = nullptr;
    fn_ml_create_t p_ml_create = nullptr;
    fn_ml_dest_t   p_ml_dest   = nullptr;
    fn_pr_create_t p_pr_create = nullptr;
    fn_pr_dest_t   p_pr_dest   = nullptr;
    fn_pr_set_t    p_pr_set    = nullptr;
    fn_heur_t      p_heur      = nullptr;
    fn_matmul_t    p_matmul    = nullptr;

    cublasLtMatrixLayout_t get_or_create_layout(cudaDataType_t dtype, uint32_t rows, uint32_t cols, uint32_t ld) const {
        const AudioLtLayoutKey lk{static_cast<uint32_t>(dtype), rows, cols, ld};
        auto it = layout_cache.find(lk);
        if (it != layout_cache.end()) return it->second;
        if (layout_cache.size() >= 256u) {
            for (auto& kv : layout_cache) {
                if (kv.second && p_ml_dest) p_ml_dest(kv.second);
            }
            layout_cache.clear();
        }
        cublasLtMatrixLayout_t desc = nullptr;
        if (p_ml_create(&desc, dtype, rows, cols, ld) != CUBLAS_STATUS_SUCCESS || !desc) return nullptr;
        layout_cache.emplace(lk, desc);
        return desc;
    }

    void init() {
        if (const char* dis = std::getenv("BE_AUDIO_NO_CUBLASLT"); dis != nullptr && dis[0] != '\0' && dis[0] != '0') {
            return;
        }
        static const char* kCandidates[] = {
            "libcublasLt.so",
            "libcublasLt.so.13",
            "libcublasLt.so.12",
            "/usr/local/cuda/lib64/libcublasLt.so",
            "/usr/local/cuda/targets/sbsa-linux/lib/libcublasLt.so",
        };
        for (const char* name : kCandidates) {
            dl = dlopen(name, RTLD_LAZY);
            if (dl) break;
        }
        if (!dl) return;
        p_create    = reinterpret_cast<fn_create_t>(dlsym(dl, "cublasLtCreate"));
        p_destroy   = reinterpret_cast<fn_destroy_t>(dlsym(dl, "cublasLtDestroy"));
        p_md_create = reinterpret_cast<fn_md_create_t>(dlsym(dl, "cublasLtMatmulDescCreate"));
        p_md_dest   = reinterpret_cast<fn_md_dest_t>(dlsym(dl, "cublasLtMatmulDescDestroy"));
        p_md_set    = reinterpret_cast<fn_md_set_t>(dlsym(dl, "cublasLtMatmulDescSetAttribute"));
        p_ml_create = reinterpret_cast<fn_ml_create_t>(dlsym(dl, "cublasLtMatrixLayoutCreate"));
        p_ml_dest   = reinterpret_cast<fn_ml_dest_t>(dlsym(dl, "cublasLtMatrixLayoutDestroy"));
        p_pr_create = reinterpret_cast<fn_pr_create_t>(dlsym(dl, "cublasLtMatmulPreferenceCreate"));
        p_pr_dest   = reinterpret_cast<fn_pr_dest_t>(dlsym(dl, "cublasLtMatmulPreferenceDestroy"));
        p_pr_set    = reinterpret_cast<fn_pr_set_t>(dlsym(dl, "cublasLtMatmulPreferenceSetAttribute"));
        p_heur      = reinterpret_cast<fn_heur_t>(dlsym(dl, "cublasLtMatmulAlgoGetHeuristic"));
        p_matmul    = reinterpret_cast<fn_matmul_t>(dlsym(dl, "cublasLtMatmul"));
        if (!p_create || !p_destroy || !p_md_create || !p_md_dest || !p_md_set ||
            !p_ml_create || !p_ml_dest || !p_pr_create || !p_pr_dest || !p_pr_set ||
            !p_heur || !p_matmul) {
            return;
        }
        if (p_create(&handle) != CUBLAS_STATUS_SUCCESS) return;
        if (cudaMalloc(&ws, ws_bytes) != cudaSuccess) {
            ws = nullptr;
            ws_bytes = 0;
        }
        cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
        if (p_md_create(&cached_op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS || !cached_op) return;
        p_md_set(cached_op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        p_md_set(cached_op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
        if (p_pr_create(&cached_pref) != CUBLAS_STATUS_SUCCESS || !cached_pref) return;
        p_pr_set(cached_pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        ok = true;
    }

    ~AudioCublasLt() {
        for (auto& kv : layout_cache) {
            if (kv.second && p_ml_dest) p_ml_dest(kv.second);
        }
        layout_cache.clear();
        algo_cache.clear();
        if (cached_pref && p_pr_dest) p_pr_dest(cached_pref);
        if (cached_op && p_md_dest)   p_md_dest(cached_op);
        if (ws) cudaFree(ws);
        if (handle && p_destroy) p_destroy(handle);
        if (dl) dlclose(dl);
    }

    bool matmul_bf16_f32(
        const __nv_bfloat16* w_nk, const __nv_bfloat16* x_mk, float* y_mn,
        uint32_t M, uint32_t N, uint32_t K, float alpha, float beta, cudaStream_t stream) const
    {
        if (!ok || !cached_op || !cached_pref || M == 0u || N == 0u || K == 0u) return false;
        cublasLtMatrixLayout_t a_desc = get_or_create_layout(CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayout_t b_desc = get_or_create_layout(CUDA_R_16BF, K, M, K);
        cublasLtMatrixLayout_t c_desc = get_or_create_layout(CUDA_R_32F,  N, M, N);
        if (!a_desc || !b_desc || !c_desc) return false;

        constexpr uint32_t kDtypeBf16F32 = 1u;
        const AudioLtAlgoKey akey{
            lt_m_bucket(M), N, K, (kDtypeBf16F32 << 4u) | lt_m_align_class(M)
        };
        auto it = algo_cache.find(akey);
        bool found = (it != algo_cache.end() && it->second.valid);
        cublasLtMatmulAlgo_t algo{};
        if (found) {
            algo = it->second.algo;
            ++cache_hits;
        } else {
            ++cache_misses;
            cublasLtMatmulHeuristicResult_t heur{};
            int ret_cnt = 0;
            const cublasStatus_t hst = p_heur(handle, cached_op, a_desc, b_desc, c_desc, c_desc,
                                              cached_pref, 1, &heur, &ret_cnt);
            if (hst != CUBLAS_STATUS_SUCCESS || ret_cnt <= 0) return false;
            algo = heur.algo;
            if (algo_cache.size() >= 256u) algo_cache.clear();
            algo_cache[akey] = AudioLtAlgoEntry{algo, true};
        }

        cublasStatus_t st = p_matmul(handle, cached_op, &alpha, w_nk, a_desc, x_mk, b_desc, &beta,
                                     y_mn, c_desc, y_mn, c_desc, &algo, ws, ws_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS && found) {
            cublasLtMatmulHeuristicResult_t heur{};
            int ret_cnt = 0;
            if (p_heur(handle, cached_op, a_desc, b_desc, c_desc, c_desc,
                       cached_pref, 1, &heur, &ret_cnt) == CUBLAS_STATUS_SUCCESS && ret_cnt > 0) {
                algo_cache[akey] = AudioLtAlgoEntry{heur.algo, true};
                st = p_matmul(handle, cached_op, &alpha, w_nk, a_desc, x_mk, b_desc, &beta,
                              y_mn, c_desc, y_mn, c_desc, &heur.algo, ws, ws_bytes, stream);
            }
        }
        return (st == CUBLAS_STATUS_SUCCESS);
    }
};

struct AudioLinWeight {
    const __nv_bfloat16* d_bf16 = nullptr;
    const float*         d_f32  = nullptr;
};

} // namespace bloodengine::spark::audio

struct CudaConfLayer {
    float *nff1_w, *nff1_b;
    bloodengine::spark::audio::AudioLinWeight ff1_w1, ff1_w2;
    float *natt_w, *natt_b;
    bloodengine::spark::audio::AudioLinWeight q_w, k_w, v_w, pos_w, o_w;
    float *bu, *bv;
    float *nconv_w, *nconv_b;
    bloodengine::spark::audio::AudioLinWeight pw1_w, pw2_w;
    float *dw_w, *bn_sc, *bn_sh;
    float *nff2_w, *nff2_b;
    bloodengine::spark::audio::AudioLinWeight ff2_w1, ff2_w2;
    float *nout_w, *nout_b;
};

#ifndef BE_AUDIO_NO_MAIN
int main(int argc, char** argv) {
    using namespace bloodengine::spark::audio;
    std::string model_dir, wav_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--wav" && i + 1 < argc) wav_path = argv[++i];
    }
    if (model_dir.empty() || wav_path.empty()) {
        fprintf(stderr, "Usage: %s --model <parakeet-dir> --wav <16khz.wav>\n", argv[0]);
        return 2;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    const bool audio_pdl_on = audio_pdl_enabled(prop);
    const cudaStream_t stream = nullptr;
    AudioCublasLt lt;
    lt.init();

    auto t_ld0 = std::chrono::steady_clock::now();
    BeAudioSafetensors st;
    if (!st.open(model_dir + "/model.safetensors")) { fprintf(stderr, "Cannot open model.safetensors\n"); return 1; }
    uint64_t wt_bytes = 0;
    std::vector<void*> allocs;
    auto up_f32 = [&](const std::string& name) -> float* {
        std::vector<float> v;
        if (!st.read_f32(name, v)) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
        float* d = nullptr;
        cudaMalloc(&d, v.size() * 4);
        cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        allocs.push_back(d);
        wt_bytes += v.size() * 4;
        return d;
    };
    auto up_lin = [&](const std::string& name) -> AudioLinWeight {
        std::vector<float> v;
        if (!st.read_f32(name, v)) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
        AudioLinWeight w{};
        if (lt.ok) {
            std::vector<__nv_bfloat16> bf(v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                bf[i] = bloodengine::cuda_math::f32_to_bf16_rn_exact(v[i]);
            }
            __nv_bfloat16* d = nullptr;
            cudaMalloc(&d, bf.size() * sizeof(__nv_bfloat16));
            cudaMemcpy(d, bf.data(), bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
            allocs.push_back(d);
            wt_bytes += bf.size() * sizeof(__nv_bfloat16);
            w.d_bf16 = d;
        } else {
            float* d = nullptr;
            cudaMalloc(&d, v.size() * 4);
            cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
            allocs.push_back(d);
            wt_bytes += v.size() * 4;
            w.d_f32 = d;
        }
        return w;
    };

    float *c0_w = up_f32("encoder.pre_encode.conv.0.weight"), *c0_b = up_f32("encoder.pre_encode.conv.0.bias");
    float *c2_w = up_f32("encoder.pre_encode.conv.2.weight"), *c2_b = up_f32("encoder.pre_encode.conv.2.bias");
    float *c3_w = up_f32("encoder.pre_encode.conv.3.weight"), *c3_b = up_f32("encoder.pre_encode.conv.3.bias");
    float *c5_w = up_f32("encoder.pre_encode.conv.5.weight"), *c5_b = up_f32("encoder.pre_encode.conv.5.bias");
    float *c6_w = up_f32("encoder.pre_encode.conv.6.weight"), *c6_b = up_f32("encoder.pre_encode.conv.6.bias");
    AudioLinWeight sub_w = up_lin("encoder.pre_encode.out.weight");
    float *sub_b = up_f32("encoder.pre_encode.out.bias");
    AudioLinWeight jenc_w = up_lin("joint.enc.weight");
    float *jenc_b = up_f32("joint.enc.bias");

    const uint32_t L = 24, D = 1024, FF = 4096, H = 8, Hd = 128, K_conv = 9, JD = 640;
    std::vector<CudaConfLayer> layers(L);
    for (uint32_t i = 0; i < L; ++i) {
        std::string lp = "encoder.layers." + std::to_string(i);
        auto& ly = layers[i];
        ly.nff1_w = up_f32(lp + ".norm_feed_forward1.weight"); ly.nff1_b = up_f32(lp + ".norm_feed_forward1.bias");
        ly.ff1_w1 = up_lin(lp + ".feed_forward1.linear1.weight"); ly.ff1_w2 = up_lin(lp + ".feed_forward1.linear2.weight");
        ly.natt_w = up_f32(lp + ".norm_self_att.weight"); ly.natt_b = up_f32(lp + ".norm_self_att.bias");
        ly.q_w = up_lin(lp + ".self_attn.linear_q.weight"); ly.k_w = up_lin(lp + ".self_attn.linear_k.weight");
        ly.v_w = up_lin(lp + ".self_attn.linear_v.weight"); ly.pos_w = up_lin(lp + ".self_attn.linear_pos.weight");
        ly.o_w = up_lin(lp + ".self_attn.linear_out.weight");
        ly.bu = up_f32(lp + ".self_attn.pos_bias_u"); ly.bv = up_f32(lp + ".self_attn.pos_bias_v");
        ly.nconv_w = up_f32(lp + ".norm_conv.weight"); ly.nconv_b = up_f32(lp + ".norm_conv.bias");
        ly.pw1_w = up_lin(lp + ".conv.pointwise_conv1.weight"); ly.dw_w = up_f32(lp + ".conv.depthwise_conv.weight");
        ly.pw2_w = up_lin(lp + ".conv.pointwise_conv2.weight");

        std::vector<float> bnw, bnb, bnm, bnv, sc(D), sh(D);
        st.read_f32(lp + ".conv.batch_norm.weight", bnw); st.read_f32(lp + ".conv.batch_norm.bias", bnb);
        st.read_f32(lp + ".conv.batch_norm.running_mean", bnm); st.read_f32(lp + ".conv.batch_norm.running_var", bnv);
        for (uint32_t d = 0; d < D; ++d) {
            float inv = 1.0f / sqrtf(bnv[d] + 1e-5f);
            sc[d] = bnw[d] * inv;
            sh[d] = bnb[d] - bnm[d] * sc[d];
        }
        cudaMalloc(&ly.bn_sc, D * 4); cudaMemcpy(ly.bn_sc, sc.data(), D * 4, cudaMemcpyHostToDevice); allocs.push_back(ly.bn_sc);
        cudaMalloc(&ly.bn_sh, D * 4); cudaMemcpy(ly.bn_sh, sh.data(), D * 4, cudaMemcpyHostToDevice); allocs.push_back(ly.bn_sh);

        ly.nff2_w = up_f32(lp + ".norm_feed_forward2.weight"); ly.nff2_b = up_f32(lp + ".norm_feed_forward2.bias");
        ly.ff2_w1 = up_lin(lp + ".feed_forward2.linear1.weight"); ly.ff2_w2 = up_lin(lp + ".feed_forward2.linear2.weight");
        ly.nout_w = up_f32(lp + ".norm_out.weight"); ly.nout_b = up_f32(lp + ".norm_out.bias");
    }
    BeParakeetTdtDecoder tdt;
    if (!tdt.load(st)) { fprintf(stderr, "Failed loading TDT decoder\n"); return 1; }
    auto vocab = be_parakeet_load_vocab(model_dir);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();

    BeWavAudio wav;
    if (!be_load_wav_16k(wav_path, wav)) { fprintf(stderr, "Failed loading WAV %s\n", wav_path.c_str()); return 1; }
    double audio_sec = static_cast<double>(wav.pcm.size()) / 16000.0;

    auto t_run0 = std::chrono::steady_clock::now();
    uint32_t T_mel = 0, T_valid = 0;
    std::vector<float> mel;
    be_parakeet_slaney_mel128(wav.pcm, T_mel, T_valid, mel);

    uint32_t T1 = (T_mel + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    uint32_t valid_sub = (T_valid > 0u) ? ((T_valid - 1u) / 8u + 1u) : T3;
    if (valid_sub > T3) valid_sub = T3;
    uint32_t T_rel = 2u * valid_sub - 1u;

    std::vector<float> pos_emb(static_cast<size_t>(T_rel) * D);
    for (uint32_t r = 0; r < T_rel; ++r) {
        float pos = static_cast<float>(static_cast<int>(valid_sub) - 1 - static_cast<int>(r));
        for (uint32_t p = 0; p < (D >> 1u); ++p) {
            float inv_f = powf(10000.0f, -static_cast<float>(2u * p) / static_cast<float>(D));
            pos_emb[static_cast<size_t>(r) * D + 2u * p]      = sinf(pos * inv_f);
            pos_emb[static_cast<size_t>(r) * D + 2u * p + 1u] = cosf(pos * inv_f);
        }
    }

    auto d_alloc = [&](size_t bytes) -> float* {
        float* p = nullptr; cudaMalloc(&p, bytes); allocs.push_back(p); return p;
    };
    float *d_mel = d_alloc(mel.size() * 4), *d_pos = d_alloc(pos_emb.size() * 4);
    cudaMemcpy(d_mel, mel.data(), mel.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, pos_emb.data(), pos_emb.size() * 4, cudaMemcpyHostToDevice);
    float *d_s1 = d_alloc(static_cast<size_t>(T1) * 64u * 256u * 4);
    float *d_s2 = d_alloc(static_cast<size_t>(T1) * 64u * 256u * 4);
    float *d_x = d_alloc(static_cast<size_t>(T3) * D * 4), *d_norm = d_alloc(static_cast<size_t>(T3) * D * 4);
    float *d_ff = d_alloc(static_cast<size_t>(T3) * FF * 4);
    float *d_q = d_alloc(static_cast<size_t>(T3) * D * 4), *d_k = d_alloc(static_cast<size_t>(T3) * D * 4);
    float *d_v = d_alloc(static_cast<size_t>(T3) * D * 4), *d_r = d_alloc(static_cast<size_t>(T_rel) * D * 4);
    float *d_att = d_alloc(static_cast<size_t>(T3) * D * 4);
    float *d_jenc = d_alloc(static_cast<size_t>(valid_sub) * JD * 4);

    const size_t x_bf16_elems = std::max(static_cast<size_t>(T3) * FF, static_cast<size_t>(T_rel) * D);
    __nv_bfloat16* d_x_bf16 = nullptr;
    __nv_bfloat16* d_pos_bf16 = nullptr;
    float* d_w_fallback = nullptr;
    if (lt.ok) {
        cudaMalloc(&d_x_bf16, x_bf16_elems * sizeof(__nv_bfloat16));
        allocs.push_back(d_x_bf16);
        cudaMalloc(&d_pos_bf16, static_cast<size_t>(T_rel) * D * sizeof(__nv_bfloat16));
        allocs.push_back(d_pos_bf16);
    }

    auto to_bf16 = [&](const float* src, __nv_bfloat16* dst, size_t n) {
        const size_t work = ((n & 3u) == 0u) ? (n >> 2u) : n;
        be_launch_pdl(stream, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                      audio_pdl_on, k_a_f32_to_bf16, src, dst, n);
    };
    if (lt.ok) {
        to_bf16(d_pos, d_pos_bf16, static_cast<size_t>(T_rel) * D);
    }

    auto run_c2d = [&](const float* inb, const float* wb, const float* bb, float* outb,
                       uint32_t ti, uint32_t wi, uint32_t ci, uint32_t to, uint32_t wo, uint32_t co, uint32_t dw, uint32_t rl) {
        dim3 blk(32u, 4u, 1u);
        dim3 grd((co + 31u) / 32u, (wo + 3u) / 4u, to);
        be_launch_pdl(stream, grd, blk, 0, audio_pdl_on, k_a_conv2d_k3s2,
                      inb, wb, bb, outb, ti, wi, ci, to, wo, co, dw, rl);
    };
    auto run_pw2 = [&](const float* inb, const float* wb, const float* bb, float* outb, uint32_t T, uint32_t W, uint32_t tr) {
        dim3 blk(32u, 4u, 1u);
        dim3 grd(256u / 32u, (W + 3u) / 4u, T);
        be_launch_pdl(stream, grd, blk, 0, audio_pdl_on, k_a_pw2d_relu,
                      inb, wb, bb, outb, T, W, 256u, tr);
    };
    auto run_lin_bf16_in = [&](const AudioLinWeight& w, const float* bb, const float* xb_f32,
                               const __nv_bfloat16* xb_bf16, float* yb,
                               uint32_t M, uint32_t N, uint32_t K, uint32_t act, float rsc) {
        const bool can_lt = lt.ok && w.d_bf16 != nullptr && M >= 4u && ((K & 7u) == 0u) && ((N & 3u) == 0u) &&
                            !(rsc > 0.0f && (bb != nullptr || act != 0u));
        if (can_lt) {
            const __nv_bfloat16* x_in = xb_bf16;
            if (!x_in) {
                to_bf16(xb_f32, d_x_bf16, static_cast<size_t>(M) * K);
                x_in = d_x_bf16;
            }
            const float alpha = (rsc > 0.0f) ? rsc : 1.0f;
            const float beta  = (rsc > 0.0f) ? 1.0f : 0.0f;
            if (lt.matmul_bf16_f32(w.d_bf16, x_in, yb, M, N, K, alpha, beta, stream)) {
                if (bb != nullptr || act != 0u) {
                    const size_t tot = static_cast<size_t>(M) * N;
                    const size_t work = ((N & 3u) == 0u) ? (tot >> 2u) : tot;
                    be_launch_pdl(stream, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                                  audio_pdl_on, k_a_bias_silu_f32, yb, bb, M, N, act);
                }
                return;
            }
        }
        const float* wf = w.d_f32;
        if (!wf && w.d_bf16 != nullptr) {
            if (!d_w_fallback) {
                cudaMalloc(&d_w_fallback, static_cast<size_t>(FF) * D * sizeof(float));
                allocs.push_back(d_w_fallback);
            }
            const size_t wn = static_cast<size_t>(N) * K;
            be_launch_pdl(stream, dim3(static_cast<uint32_t>((wn + 255ULL) / 256ULL)), dim3(256u), 0,
                          audio_pdl_on, k_a_bf16_to_f32, w.d_bf16, d_w_fallback, wn);
            wf = d_w_fallback;
        }
        be_launch_pdl(stream, dim3((N + 3u) / 4u, (M + 7u) / 8u, 1u), dim3(128u), 0, audio_pdl_on,
                      k_a_linear_f32, wf, bb, xb_f32, yb, M, N, K, act, rsc);
    };
    auto run_lin = [&](const AudioLinWeight& w, const float* bb, const float* xb, float* yb,
                       uint32_t M, uint32_t N, uint32_t K, uint32_t act, float rsc) {
        run_lin_bf16_in(w, bb, xb, nullptr, yb, M, N, K, act, rsc);
    };
    auto run_ln = [&](const float* xb, const float* wb, const float* bb, float* yb, uint32_t M) {
        be_launch_pdl(stream, dim3(M), dim3(256u), 0, audio_pdl_on,
                      k_a_layernorm, xb, wb, bb, yb, M, D, 1e-5f);
    };

    run_c2d(d_mel, c0_w, c0_b, d_s1, T_mel, 128u, 1u, T1, 64u, 256u, 0u, 1u);
    run_c2d(d_s1,  c2_w, c2_b, d_s2, T1, 64u, 256u, T2, 32u, 256u, 1u, 0u);
    run_pw2(d_s2,  c3_w, c3_b, d_s1, T2, 32u, 0u);
    run_c2d(d_s1,  c5_w, c5_b, d_s2, T2, 32u, 256u, T3, 16u, 256u, 1u, 0u);
    run_pw2(d_s2,  c6_w, c6_b, d_s1, T3, 16u, 1u);
    run_lin(sub_w, sub_b, d_s1, d_x, valid_sub, D, 4096u, 0u, 0.0f);

    for (uint32_t li = 0; li < L; ++li) {
        const auto& ly = layers[li];
        run_ln(d_x, ly.nff1_w, ly.nff1_b, d_norm, valid_sub);
        run_lin(ly.ff1_w1, nullptr, d_norm, d_ff, valid_sub, FF, D, 1u, 0.0f);
        run_lin(ly.ff1_w2, nullptr, d_ff,   d_x,  valid_sub, D, FF, 0u, 0.5f);

        run_ln(d_x, ly.natt_w, ly.natt_b, d_norm, valid_sub);
        const __nv_bfloat16* norm_bf16 = nullptr;
        if (lt.ok && valid_sub >= 4u) {
            to_bf16(d_norm, d_x_bf16, static_cast<size_t>(valid_sub) * D);
            norm_bf16 = d_x_bf16;
        }
        run_lin_bf16_in(ly.q_w,   nullptr, d_norm, norm_bf16,  d_q, valid_sub, D, D, 0u, 0.0f);
        run_lin_bf16_in(ly.k_w,   nullptr, d_norm, norm_bf16,  d_k, valid_sub, D, D, 0u, 0.0f);
        run_lin_bf16_in(ly.v_w,   nullptr, d_norm, norm_bf16,  d_v, valid_sub, D, D, 0u, 0.0f);
        run_lin_bf16_in(ly.pos_w, nullptr, d_pos,  d_pos_bf16, d_r, T_rel,     D, D, 0u, 0.0f);
        be_launch_pdl(stream, dim3(H, valid_sub, 1u), dim3(32u), 0, audio_pdl_on, k_a_relpos_sdpa,
                      static_cast<const float*>(d_q), static_cast<const float*>(d_k),
                      static_cast<const float*>(d_v), static_cast<const float*>(d_r),
                      static_cast<const float*>(ly.bu), static_cast<const float*>(ly.bv),
                      d_att, valid_sub, H, Hd, 1.0f / sqrtf(static_cast<float>(Hd)));
        run_lin(ly.o_w, nullptr, d_att, d_x, valid_sub, D, D, 0u, 1.0f);

        run_ln(d_x, ly.nconv_w, ly.nconv_b, d_norm, valid_sub);
        run_lin(ly.pw1_w, nullptr, d_norm, d_ff, valid_sub, 2u * D, D, 0u, 0.0f);
        be_launch_pdl(stream, dim3(static_cast<uint32_t>((static_cast<size_t>(valid_sub) * D + 255ULL) / 256ULL)),
                      dim3(256u), 0, audio_pdl_on, k_a_glu,
                      static_cast<const float*>(d_ff), d_q, valid_sub, D);
        be_launch_pdl(stream, dim3((D + 255u) / 256u, valid_sub, 1u), dim3(256u), 0, audio_pdl_on,
                      k_a_dwconv_bn_silu, static_cast<const float*>(d_q),
                      static_cast<const float*>(ly.dw_w), static_cast<const float*>(ly.bn_sc),
                      static_cast<const float*>(ly.bn_sh), d_att, valid_sub, D, K_conv);
        run_lin(ly.pw2_w, nullptr, d_att, d_x, valid_sub, D, D, 0u, 1.0f);

        run_ln(d_x, ly.nff2_w, ly.nff2_b, d_norm, valid_sub);
        run_lin(ly.ff2_w1, nullptr, d_norm, d_ff, valid_sub, FF, D, 1u, 0.0f);
        run_lin(ly.ff2_w2, nullptr, d_ff,   d_x,  valid_sub, D, FF, 0u, 0.5f);
        run_ln(d_x, ly.nout_w, ly.nout_b, d_norm, valid_sub);
        std::swap(d_x, d_norm);
    }

    run_lin(jenc_w, jenc_b, d_x, d_jenc, valid_sub, JD, D, 0u, 0.0f);
    cudaDeviceSynchronize();
    double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run0).count();

    auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<float> h_jenc(static_cast<size_t>(valid_sub) * JD);
    cudaMemcpy(h_jenc.data(), d_jenc, h_jenc.size() * 4, cudaMemcpyDeviceToHost);
    auto tok_ids = tdt.decode(h_jenc.data(), valid_sub);
    double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    double tot_ms = enc_ms + dec_ms;
    std::string text = be_parakeet_detokenize(vocab, tok_ids);

    printf("CUDA_PARAKEET_TDT device=%s wt=%.2fGB load=%.1fms audio=%.2fs mel=%u sub=%u enc=%.2fms tdt=%.2fms total=%.2fms rtfx=%.1fx toks=%zu\n",
           prop.name, static_cast<double>(wt_bytes) / (1024.0 * 1024.0 * 1024.0), load_ms,
           audio_sec, T_valid, valid_sub, enc_ms, dec_ms, tot_ms,
           (tot_ms > 0.0 ? (audio_sec * 1000.0 / tot_ms) : 0.0), tok_ids.size());
    printf("AUDIO_TOKENS=");
    for (size_t i = 0; i < tok_ids.size(); ++i) printf("%s%u", i ? "," : "", tok_ids[i]);
    printf("\nTRANSCRIPT=%s\n", text.c_str());

    for (void* p : allocs) cudaFree(p);
    return 0;
}
#endif /* BE_AUDIO_NO_MAIN */

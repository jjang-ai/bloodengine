/*
 * spark_fp8_int8_prefill.cuh — GB10 (sm_121a) Roofline Row-Scaled FP8 E4M3 cuBLASLt Prefill,
 *                              L2-Persisting Async Side-Stream Weight Unpackers (All Codecs + GGUF),
 *                              Blackwell Tensor-Core Multi-Query Prefill FlashAttention (HD=64/128/256),
 *                              0-ULP Multi-SM Shared-KV Split-KV Decode/Verify SDPA,
 *                              and Fused Sublayer Norm / SwiGLU Super-Megakernels.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace bloodengine::spark::prefill {

using namespace bloodengine::cuda_math;

#ifndef BE_PDL_TAIL
#define BE_PDL_TAIL() do {} while (0)
#endif

struct PfPdlGuard {
    __device__ __forceinline__ PfPdlGuard()  { BE_PDL_ENTRY(); }
    __device__ __forceinline__ ~PfPdlGuard() { BE_PDL_TAIL(); }
};

/* ============================================================================
 * 1. Hardware PTX Helpers (0 Spills, 0 Local Mem, 0 Odd-UR LDGSTS)
 * ============================================================================ */

static __device__ __forceinline__ float pf_warp_max(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

static __device__ __forceinline__ float pf_warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

static __device__ __forceinline__ int pf_warp_sum_i32(int v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

static __device__ __forceinline__ float pf_block_max_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = pf_warp_max(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float m = (lane < 8) ? sm[lane] : 0.0f;
    m = pf_warp_max(m);
    __syncthreads();
    return m;
}

static __device__ __forceinline__ float pf_block_sum_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = pf_warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float s = (lane < 8) ? sm[lane] : 0.0f;
    s = pf_warp_sum(s);
    __syncthreads();
    return s;
}

static __device__ __forceinline__ uint8_t pf_f32_to_e4m3_u8(float v) {
    __nv_fp8_e4m3 f(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&f);
}

static __device__ __forceinline__ uint32_t pf_pack4_fp8(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(lo) : "f"(a), "f"(b));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(hi) : "f"(c), "f"(d));
    return lo | (hi << 16);
#else
    return static_cast<uint32_t>(pf_f32_to_e4m3_u8(a))
         | (static_cast<uint32_t>(pf_f32_to_e4m3_u8(b)) << 8)
         | (static_cast<uint32_t>(pf_f32_to_e4m3_u8(c)) << 16)
         | (static_cast<uint32_t>(pf_f32_to_e4m3_u8(d)) << 24);
#endif
}

static __device__ __forceinline__ float2 pf_e4m3x2_to_f32x2(uint32_t u16) {
    /* BOS-safe unpack directly to IEEE float2 via be_quant_math.cuh (zero __half2 intermediate). */
    return fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(u16));
}

static __device__ __forceinline__ uint4 pf_ld_stream_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    r = *reinterpret_cast<const uint4*>(p);
#endif
    return r;
}

static __device__ __forceinline__ void pf_st_cs_u4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

static __device__ __forceinline__ uint32_t pf_pack_bf16_pair(float a, float b) {
    return pack_bf16x2_u32(a, b);
}

static __device__ __forceinline__ float pf_warp_fwht32(float v, int lane) {
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float partner = __shfl_xor_sync(0xffffffffu, v, mask);
        v = (lane & mask) ? (partner - v) : (v + partner);
    }
    return v * 0.1767766952966369f;
}

static __device__ __forceinline__ float pf_mlp_act_eval(float g, float u, uint32_t act_kind, float limit) {
    if (act_kind == 1u) {
        /* GeGLU (tanh approx matching Gemma-2/3) */
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + tanhf(inner)) * u;
    }
    if (act_kind == 2u && limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + exp2f(-g * 1.4426950408889634f))) * u;
}

static __device__ __forceinline__ float pf_jangh_codebook_f32(uint32_t q, uint32_t bits) {
    float alpha = 0.0f, beta = 0.0f;
    be_jangh_cubic_params(bits, &alpha, &beta);
    const float center = 0.5f * static_cast<float>((1u << bits) - 1u);
    const float u = static_cast<float>(q) - center;
    return u * fmaf(beta, u * u, alpha);
}

static __device__ __forceinline__ void pf_bf12_unpack8_f32(
    uint32_t w0, uint32_t w1, uint32_t w2, float (&vals)[8])
{
    vals[0] = unpack_bf12_to_f32(w0);
    vals[1] = unpack_bf12_to_f32(w0 >> 12);
    vals[2] = unpack_bf12_to_f32((w0 >> 24) | ((w1 & 0xFu) << 8));
    vals[3] = unpack_bf12_to_f32(w1 >> 4);
    vals[4] = unpack_bf12_to_f32(w1 >> 16);
    vals[5] = unpack_bf12_to_f32((w1 >> 28) | ((w2 & 0xFFu) << 4));
    vals[6] = unpack_bf12_to_f32(w2 >> 8);
    vals[7] = unpack_bf12_to_f32(w2 >> 20);
}

/* ============================================================================
 * 2. Super-Megakernel Activation Quantizers & Fused Norm / SwiGLU Epilogues
 * ============================================================================ */

/* F32 -> Row-Scaled FP8 E4M3 (+ optional inline FWHT-32 for JANGH2, zero-pads [M..M_pad)) */
__global__ __launch_bounds__(256, 4) void k_fp8pf_f32_to_row_fp8_pad(
    const float*   __restrict__ x,
    __nv_fp8_e4m3* __restrict__ x_fp8,
    float*         __restrict__ s_x,
    uint32_t M, uint32_t M_pad, uint32_t K, uint32_t apply_h32)
{
    PfPdlGuard pdl_guard;
    const uint32_t row = blockIdx.x;
    if (row >= M_pad) return;
    uint8_t* dst = reinterpret_cast<uint8_t*>(x_fp8) + static_cast<size_t>(row) * K;

    if (row >= M) {
        if (threadIdx.x == 0) s_x[row] = 1.0f;
        const uint32_t k8 = K >> 3u;
        for (uint32_t i = threadIdx.x; i < k8; i += 256u) {
            *reinterpret_cast<uint2*>(dst + i * 8u) = make_uint2(0u, 0u);
        }
        for (uint32_t i = (k8 << 3u) + threadIdx.x; i < K; i += 256u) dst[i] = 0u;
        return;
    }

    const float* xr = x + static_cast<size_t>(row) * K;
    if (apply_h32 && (K & 31u) == 0u) {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const uint32_t n_blk = K >> 5u;
        float amax = 0.0f;
        for (uint32_t b = wid; b < n_blk; b += 8u) {
            float v = pf_warp_fwht32(xr[(b << 5u) + lane], lane);
            amax = fmaxf(amax, fabsf(v));
        }
        const float row_amax = pf_block_max_256(amax);
        const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) s_x[row] = sc;

        for (uint32_t b = wid; b < n_blk; b += 8u) {
            const uint32_t d = (b << 5u) + lane;
            float v = pf_warp_fwht32(xr[d], lane) * inv_s;
            uint32_t q0 = static_cast<uint32_t>(pf_f32_to_e4m3_u8(v));
            uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
            uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
            uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
            if ((lane & 3) == 0) *reinterpret_cast<uint32_t*>(dst + d) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        return;
    }

    float amax = 0.0f;
    const uint32_t k4 = K >> 2u;
    for (uint32_t i = threadIdx.x; i < k4; i += 256u) {
        const float4 v = reinterpret_cast<const float4*>(xr)[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (uint32_t i = (k4 << 2u) + threadIdx.x; i < K; i += 256u) amax = fmaxf(amax, fabsf(xr[i]));

    const float row_amax = pf_block_max_256(amax);
    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) s_x[row] = sc;

    for (uint32_t i = threadIdx.x; i < k4; i += 256u) {
        const float4 v = reinterpret_cast<const float4*>(xr)[i];
        reinterpret_cast<uint32_t*>(dst)[i] = pf_pack4_fp8(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
    }
    for (uint32_t i = (k4 << 2u) + threadIdx.x; i < K; i += 256u) {
        dst[i] = pf_f32_to_e4m3_u8(xr[i] * inv_s);
    }
}

/* Super-Megakernel: RMSNorm(x, w) -> optional d_norm F32 + direct Row-Scaled FP8 (+ optional H32) */
__global__ __launch_bounds__(256, 3) void k_mega_rmsnorm_quant_fp8(
    const float*   __restrict__ x,
    const float*   __restrict__ w,
    float*         __restrict__ out_norm_f32, /* nullable when downstream only reads FP8! */
    __nv_fp8_e4m3* __restrict__ out_x_fp8,
    float*         __restrict__ out_s_x,
    uint32_t M, uint32_t M_pad, uint32_t D, float eps, uint32_t unit_offset, uint32_t apply_h32)
{
    PfPdlGuard pdl_guard;
    const uint32_t row = blockIdx.x;
    if (row >= M_pad) return;
    uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * D;

    if (row >= M) {
        if (threadIdx.x == 0) out_s_x[row] = 1.0f;
        const uint32_t d8 = D >> 3u;
        for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
            *reinterpret_cast<uint2*>(dst + i * 8u) = make_uint2(0u, 0u);
        }
        return;
    }

    extern __shared__ float s_norm[];
    const bool use_smem = (D <= 8192u);
    const float* xr = x + static_cast<size_t>(row) * D;
    float* nr = out_norm_f32 ? (out_norm_f32 + static_cast<size_t>(row) * D) : nullptr;

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += 256u) {
        float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(pf_block_sum_256(sq) / static_cast<float>(D) + eps);
    const float w_add = unit_offset ? 1.0f : 0.0f;

    float amax = 0.0f;
    if (apply_h32 && (D & 31u) == 0u) {
        const int wid = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const uint32_t n_blk = D >> 5u;
        for (uint32_t b = wid; b < n_blk; b += 8u) {
            const uint32_t d = (b << 5u) + lane;
            const float wn = w ? (w[d] + w_add) : 1.0f;
            const float nv = xr[d] * inv * wn;
            if (nr) nr[d] = nv;
            const float hv = pf_warp_fwht32(nv, lane);
            if (use_smem) s_norm[d] = hv;
            amax = fmaxf(amax, fabsf(hv));
        }
        const float row_amax = pf_block_max_256(amax);
        const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) out_s_x[row] = sc;
        if (use_smem) {
            const uint32_t d4 = D >> 2u;
            for (uint32_t i = threadIdx.x; i < d4; i += 256u) {
                const float4 v = reinterpret_cast<const float4*>(s_norm)[i];
                reinterpret_cast<uint32_t*>(dst)[i] = pf_pack4_fp8(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
            }
        } else {
            for (uint32_t b = wid; b < n_blk; b += 8u) {
                const uint32_t d = (b << 5u) + lane;
                const float wn = w ? (w[d] + w_add) : 1.0f;
                const float hv = pf_warp_fwht32(xr[d] * inv * wn, lane) * inv_s;
                uint32_t q0 = static_cast<uint32_t>(pf_f32_to_e4m3_u8(hv));
                uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
                uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
                uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
                if ((lane & 3) == 0) *reinterpret_cast<uint32_t*>(dst + d) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
        return;
    }

    for (uint32_t i = threadIdx.x; i < D; i += 256u) {
        const float wn = w ? (w[i] + w_add) : 1.0f;
        const float nv = xr[i] * inv * wn;
        if (nr) nr[i] = nv;
        if (use_smem) s_norm[i] = nv;
        amax = fmaxf(amax, fabsf(nv));
    }
    const float row_amax = pf_block_max_256(amax);
    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) out_s_x[row] = sc;

    if (use_smem) {
        const uint32_t d4 = D >> 2u;
        for (uint32_t i = threadIdx.x; i < d4; i += 256u) {
            const float4 v = reinterpret_cast<const float4*>(s_norm)[i];
            reinterpret_cast<uint32_t*>(dst)[i] = pf_pack4_fp8(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += 256u) {
            const float wn = w ? (w[i] + w_add) : 1.0f;
            dst[i] = pf_f32_to_e4m3_u8((xr[i] * inv * wn) * inv_s);
        }
    }
}

/* BF16 -> Row-Scaled FP8 E4M3 (+ optional inline FWHT-32 for JANGH2, zero-pads [M..M_pad)) */
__global__ __launch_bounds__(256, 4) void k_fp8pf_bf16_to_row_fp8_pad(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3*       __restrict__ x_fp8,
    float*               __restrict__ s_x,
    uint32_t M, uint32_t M_pad, uint32_t K, uint32_t apply_h32)
{
    PfPdlGuard pdl_guard;
    const uint32_t row = blockIdx.x;
    if (row >= M_pad) return;
    uint8_t* dst = reinterpret_cast<uint8_t*>(x_fp8) + static_cast<size_t>(row) * K;
    const uint32_t k8 = K >> 3u;

    if (row >= M) {
        if (threadIdx.x == 0) s_x[row] = 1.0f;
        for (uint32_t i = threadIdx.x; i < k8; i += 256u) {
            *reinterpret_cast<uint2*>(dst + i * 8u) = make_uint2(0u, 0u);
        }
        return;
    }

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    if (apply_h32 && (K & 31u) == 0u) {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const uint32_t n_blk = K >> 5u;
        float amax = 0.0f;
        for (uint32_t b = wid; b < n_blk; b += 8u) {
            const float v = pf_warp_fwht32(__bfloat162float(xr[(b << 5u) + lane]), lane);
            amax = fmaxf(amax, fabsf(v));
        }
        const float row_amax = pf_block_max_256(amax);
        const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) s_x[row] = sc;

        for (uint32_t b = wid; b < n_blk; b += 8u) {
            const uint32_t d = (b << 5u) + lane;
            const float v = pf_warp_fwht32(__bfloat162float(xr[d]), lane) * inv_s;
            uint32_t q0 = static_cast<uint32_t>(pf_f32_to_e4m3_u8(v));
            uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
            uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
            uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
            if ((lane & 3) == 0) *reinterpret_cast<uint32_t*>(dst + d) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        return;
    }

    float amax = 0.0f;
    for (uint32_t i = threadIdx.x; i < k8; i += 256u) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xr + i * 8u);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(b2[j].x)), fabsf(__bfloat162float(b2[j].y))));
        }
    }
    const float row_amax = pf_block_max_256(amax);
    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) s_x[row] = sc;

    for (uint32_t i = threadIdx.x; i < k8; i += 256u) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xr + i * 8u);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint2 out8;
        out8.x = pf_pack4_fp8(
            __bfloat162float(b2[0].x) * inv_s, __bfloat162float(b2[0].y) * inv_s,
            __bfloat162float(b2[1].x) * inv_s, __bfloat162float(b2[1].y) * inv_s);
        out8.y = pf_pack4_fp8(
            __bfloat162float(b2[2].x) * inv_s, __bfloat162float(b2[2].y) * inv_s,
            __bfloat162float(b2[3].x) * inv_s, __bfloat162float(b2[3].y) * inv_s);
        *reinterpret_cast<uint2*>(dst + i * 8u) = out8;
    }
}

/* Rescale raw BF16 cuBLASLt output [M_pad, N] -> BF16 [M, N] (128-bit vectorized, 2x less DRAM than F32!) */
__global__ __launch_bounds__(256, 4) void k_fp8pf_rescale_to_bf16(
    const __nv_bfloat16* __restrict__ c_in,
    const float*         __restrict__ s_x,
    const float*         __restrict__ s_w,
    const float*         __restrict__ bias,
    __nv_bfloat16*       __restrict__ out_bf16,
    uint32_t M, uint32_t N, float out_mult)
{
    PfPdlGuard pdl_guard;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t n8 = N >> 3u;
    const size_t tot8 = static_cast<size_t>(M) * n8;
    if (idx >= tot8) return;
    const uint32_t row = static_cast<uint32_t>(idx / n8);
    const uint32_t c8  = static_cast<uint32_t>(idx - static_cast<size_t>(row) * n8);
    const float sx = s_x[row] * out_mult;
    float o[8];
    unpack_bf16x8_u4(reinterpret_cast<const uint4*>(c_in)[idx], o);
    const float4 sw0 = __ldg(&reinterpret_cast<const float4*>(s_w)[c8 * 2u]);
    const float4 sw1 = __ldg(&reinterpret_cast<const float4*>(s_w)[c8 * 2u + 1u]);
    o[0] *= sx * sw0.x; o[1] *= sx * sw0.y; o[2] *= sx * sw0.z; o[3] *= sx * sw0.w;
    o[4] *= sx * sw1.x; o[5] *= sx * sw1.y; o[6] *= sx * sw1.z; o[7] *= sx * sw1.w;
    if (bias) {
        const float4 b0 = __ldg(&reinterpret_cast<const float4*>(bias)[c8 * 2u]);
        const float4 b1 = __ldg(&reinterpret_cast<const float4*>(bias)[c8 * 2u + 1u]);
        o[0] += b0.x * out_mult; o[1] += b0.y * out_mult; o[2] += b0.z * out_mult; o[3] += b0.w * out_mult;
        o[4] += b1.x * out_mult; o[5] += b1.y * out_mult; o[6] += b1.z * out_mult; o[7] += b1.w * out_mult;
    }
    reinterpret_cast<uint4*>(out_bf16)[idx] = pack_bf16x8_u4(o);
}

/* Rescale raw BF16 cuBLASLt output [M_pad, N] -> F32 [M, N] (+ optional bias, mult, softcap) */
__global__ __launch_bounds__(256, 4) void k_fp8pf_rescale_to_f32(
    const __nv_bfloat16* __restrict__ c_in,
    const float*         __restrict__ s_x,
    const float*         __restrict__ s_w,
    const float*         __restrict__ bias,
    float*               __restrict__ out_f32,
    uint32_t M, uint32_t N, float out_mult, float softcap)
{
    PfPdlGuard pdl_guard;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t n2 = N >> 1u;
    if ((N & 1u) == 0u) {
        const size_t tot2 = static_cast<size_t>(M) * n2;
        if (idx >= tot2) return;
        const uint32_t row = static_cast<uint32_t>(idx / n2);
        const uint32_t c2  = static_cast<uint32_t>(idx - static_cast<size_t>(row) * n2) * 2u;
        const float sx = s_x[row] * out_mult;
        const __nv_bfloat162 cv = reinterpret_cast<const __nv_bfloat162*>(c_in)[idx];
        float v0 = __bfloat162float(cv.x) * sx * s_w[c2];
        float v1 = __bfloat162float(cv.y) * sx * s_w[c2 + 1u];
        if (bias) {
            v0 += bias[c2] * out_mult;
            v1 += bias[c2 + 1u] * out_mult;
        }
        if (softcap > 0.0f) {
            v0 = softcap * tanhf(v0 / softcap);
            v1 = softcap * tanhf(v1 / softcap);
        }
        float* dst = out_f32 + static_cast<size_t>(row) * N + c2;
        dst[0] = v0;
        dst[1] = v1;
    } else {
        const size_t tot = static_cast<size_t>(M) * N;
        if (idx >= tot) return;
        const uint32_t row = static_cast<uint32_t>(idx / N);
        const uint32_t col = static_cast<uint32_t>(idx - static_cast<size_t>(row) * N);
        float v = __bfloat162float(c_in[idx]) * s_x[row] * s_w[col] * out_mult;
        if (bias) v += bias[col] * out_mult;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        out_f32[idx] = v;
    }
}

/* Super-Megakernel: Vectorized 128-bit FP8 Rescale + Optional Post-Sublayer Sandwich Norm + Residual Add
 *                   (FP32 or 2x-lighter BF16 prefill residual!) + Optional Next-Sublayer Pre-RMSNorm
 *                   -> Optional F32 + Direct Row-FP8 (+ H32)! Uses BF16 SMEM (13.3 KiB -> 4 CTAs/SM!). */
template <bool X_BF16>
__global__ __launch_bounds__(256, 4) void k_mega_fp8_rescale_residual_norm_to_fp8(
    const __nv_bfloat16* __restrict__ c_in,          /* [M_pad, D] */
    const float*         __restrict__ s_x_in,        /* [M_pad] */
    const float*         __restrict__ s_w,           /* [D] */
    const float*         __restrict__ bias,          /* [D] nullable */
    void*                __restrict__ x_res_raw,     /* [M, D] FP32 or BF16 updated in-place */
    const float*         __restrict__ post_w,        /* [D] nullable (Sandwich post_attn / post_ff norm) */
    const float*         __restrict__ next_w,        /* [D] nullable (next sublayer pre-norm) */
    float*               __restrict__ out_norm_f32,  /* [M, D] nullable */
    __nv_fp8_e4m3*       __restrict__ out_x_fp8,     /* [M_pad, D] when write_fp8 != 0 */
    float*               __restrict__ out_s_x,       /* [M_pad]    when write_fp8 != 0 */
    uint32_t M, uint32_t M_pad, uint32_t D,
    float residual_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32, uint32_t write_fp8)
{
    PfPdlGuard pdl_guard;
    const uint32_t row = blockIdx.x;
    if (row >= M_pad) return;

    if (row >= M) {
        if (write_fp8) {
            if (threadIdx.x == 0) out_s_x[row] = 1.0f;
            uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * D;
            const uint32_t d8 = D >> 3u;
            for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                *reinterpret_cast<uint2*>(dst + i * 8u) = make_uint2(0u, 0u);
            }
        }
        return;
    }

    extern __shared__ __align__(16) uint16_t s_bf[]; /* D BF16s (13.3 KiB for D=6656 -> 4 CTAs/SM!) */
    const uint32_t d8 = D >> 3u;
    const uint4* cr4 = reinterpret_cast<const uint4*>(c_in + static_cast<size_t>(row) * D);
    float*    xr_f32 = reinterpret_cast<float*>(x_res_raw)    + static_cast<size_t>(row) * D;
    uint16_t* xr_bf  = reinterpret_cast<uint16_t*>(x_res_raw) + static_cast<size_t>(row) * D;
    const float sx = s_x_in[row];
    const float w_add = unit_offset ? 1.0f : 0.0f;

    float sq_x = 0.0f;
    if (post_w) {
        float sq_o = 0.0f;
        for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
            float o[8];
            unpack_bf16x8_u4(pf_ld_stream_u4(&cr4[i]), o);
            const float4 sw0 = __ldg(&reinterpret_cast<const float4*>(s_w)[i * 2u]);
            const float4 sw1 = __ldg(&reinterpret_cast<const float4*>(s_w)[i * 2u + 1u]);
            o[0] *= sx * sw0.x; o[1] *= sx * sw0.y; o[2] *= sx * sw0.z; o[3] *= sx * sw0.w;
            o[4] *= sx * sw1.x; o[5] *= sx * sw1.y; o[6] *= sx * sw1.z; o[7] *= sx * sw1.w;
            if (bias) {
                const float4 b0 = __ldg(&reinterpret_cast<const float4*>(bias)[i * 2u]);
                const float4 b1 = __ldg(&reinterpret_cast<const float4*>(bias)[i * 2u + 1u]);
                o[0] += b0.x; o[1] += b0.y; o[2] += b0.z; o[3] += b0.w;
                o[4] += b1.x; o[5] += b1.y; o[6] += b1.z; o[7] += b1.w;
            }
            reinterpret_cast<uint4*>(s_bf)[i] = pack_bf16x8_u4(o);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sq_o = fmaf(o[k], o[k], sq_o);
        }
        const float inv_o = rsqrtf(pf_block_sum_256(sq_o) / static_cast<float>(D) + post_eps);
        for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
            float br[8], xf[8];
            unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_bf)[i], br);
            const float4 pw0 = __ldg(&reinterpret_cast<const float4*>(post_w)[i * 2u]);
            const float4 pw1 = __ldg(&reinterpret_cast<const float4*>(post_w)[i * 2u + 1u]);
            if constexpr (X_BF16) {
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(xr_bf)[i], xf);
            } else {
                const float4 x0 = reinterpret_cast<const float4*>(xr_f32)[i * 2u];
                const float4 x1 = reinterpret_cast<const float4*>(xr_f32)[i * 2u + 1u];
                xf[0] = x0.x; xf[1] = x0.y; xf[2] = x0.z; xf[3] = x0.w;
                xf[4] = x1.x; xf[5] = x1.y; xf[6] = x1.z; xf[7] = x1.w;
            }
            xf[0] += residual_mult * (br[0] * inv_o * (pw0.x + w_add));
            xf[1] += residual_mult * (br[1] * inv_o * (pw0.y + w_add));
            xf[2] += residual_mult * (br[2] * inv_o * (pw0.z + w_add));
            xf[3] += residual_mult * (br[3] * inv_o * (pw0.w + w_add));
            xf[4] += residual_mult * (br[4] * inv_o * (pw1.x + w_add));
            xf[5] += residual_mult * (br[5] * inv_o * (pw1.y + w_add));
            xf[6] += residual_mult * (br[6] * inv_o * (pw1.z + w_add));
            xf[7] += residual_mult * (br[7] * inv_o * (pw1.w + w_add));
            const uint4 pb = pack_bf16x8_u4(xf);
            if constexpr (X_BF16) {
                reinterpret_cast<uint4*>(xr_bf)[i] = pb;
                unpack_bf16x8_u4(pb, xf);
            } else {
                reinterpret_cast<float4*>(xr_f32)[i * 2u]      = make_float4(xf[0], xf[1], xf[2], xf[3]);
                reinterpret_cast<float4*>(xr_f32)[i * 2u + 1u] = make_float4(xf[4], xf[5], xf[6], xf[7]);
            }
            if (next_w) {
                reinterpret_cast<uint4*>(s_bf)[i] = pb;
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq_x = fmaf(xf[k], xf[k], sq_x);
            }
        }
    } else {
        /* Direct 1-pass fused Rescale + ResidualAdd (zero intermediate SMEM bounce!) */
        for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
            float o[8], xf[8];
            unpack_bf16x8_u4(pf_ld_stream_u4(&cr4[i]), o);
            const float4 sw0 = __ldg(&reinterpret_cast<const float4*>(s_w)[i * 2u]);
            const float4 sw1 = __ldg(&reinterpret_cast<const float4*>(s_w)[i * 2u + 1u]);
            o[0] *= sx * sw0.x; o[1] *= sx * sw0.y; o[2] *= sx * sw0.z; o[3] *= sx * sw0.w;
            o[4] *= sx * sw1.x; o[5] *= sx * sw1.y; o[6] *= sx * sw1.z; o[7] *= sx * sw1.w;
            if (bias) {
                const float4 b0 = __ldg(&reinterpret_cast<const float4*>(bias)[i * 2u]);
                const float4 b1 = __ldg(&reinterpret_cast<const float4*>(bias)[i * 2u + 1u]);
                o[0] += b0.x; o[1] += b0.y; o[2] += b0.z; o[3] += b0.w;
                o[4] += b1.x; o[5] += b1.y; o[6] += b1.z; o[7] += b1.w;
            }
            if constexpr (X_BF16) {
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(xr_bf)[i], xf);
            } else {
                const float4 x0 = reinterpret_cast<const float4*>(xr_f32)[i * 2u];
                const float4 x1 = reinterpret_cast<const float4*>(xr_f32)[i * 2u + 1u];
                xf[0] = x0.x; xf[1] = x0.y; xf[2] = x0.z; xf[3] = x0.w;
                xf[4] = x1.x; xf[5] = x1.y; xf[6] = x1.z; xf[7] = x1.w;
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) xf[k] = fmaf(residual_mult, o[k], xf[k]);
            const uint4 pb = pack_bf16x8_u4(xf);
            if constexpr (X_BF16) {
                reinterpret_cast<uint4*>(xr_bf)[i] = pb;
                unpack_bf16x8_u4(pb, xf);
            } else {
                reinterpret_cast<float4*>(xr_f32)[i * 2u]      = make_float4(xf[0], xf[1], xf[2], xf[3]);
                reinterpret_cast<float4*>(xr_f32)[i * 2u + 1u] = make_float4(xf[4], xf[5], xf[6], xf[7]);
            }
            if (next_w) {
                reinterpret_cast<uint4*>(s_bf)[i] = pb;
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq_x = fmaf(xf[k], xf[k], sq_x);
            }
        }
    }
    if (!next_w) return;

    const float inv_x = rsqrtf(pf_block_sum_256(sq_x) / static_cast<float>(D) + next_eps);
    float* nr = out_norm_f32 ? (out_norm_f32 + static_cast<size_t>(row) * D) : nullptr;

    if (!write_fp8) {
        if (!nr) return;
        for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
            float xf[8];
            unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_bf)[i], xf);
            const float4 nw0 = __ldg(&reinterpret_cast<const float4*>(next_w)[i * 2u]);
            const float4 nw1 = __ldg(&reinterpret_cast<const float4*>(next_w)[i * 2u + 1u]);
            reinterpret_cast<float4*>(nr)[i * 2u] = make_float4(
                xf[0] * inv_x * (nw0.x + w_add), xf[1] * inv_x * (nw0.y + w_add),
                xf[2] * inv_x * (nw0.z + w_add), xf[3] * inv_x * (nw0.w + w_add));
            reinterpret_cast<float4*>(nr)[i * 2u + 1u] = make_float4(
                xf[4] * inv_x * (nw1.x + w_add), xf[5] * inv_x * (nw1.y + w_add),
                xf[6] * inv_x * (nw1.z + w_add), xf[7] * inv_x * (nw1.w + w_add));
        }
        return;
    }

    uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * D;
    float amax = 0.0f;
    if (next_h32 && (D & 31u) == 0u) {
        const int wid = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const uint32_t n_blk = D >> 5u;
        for (uint32_t b = wid; b < n_blk; b += 8u) {
            const uint32_t d = (b << 5u) + lane;
            const float xc = __uint_as_float(static_cast<uint32_t>(s_bf[d]) << 16);
            const float nv = xc * inv_x * (__ldg(&next_w[d]) + w_add);
            if (nr) nr[d] = nv;
            const float hv = pf_warp_fwht32(nv, lane);
            s_bf[d] = f32_to_bf16_bits_rn(hv);
            amax = fmaxf(amax, fabsf(hv));
        }
        const float row_amax = pf_block_max_256(amax);
        const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) out_s_x[row] = sc;
        if ((D & 15u) == 0u) {
            const uint32_t d16 = D >> 4u;
            for (uint32_t i = threadIdx.x; i < d16; i += 256u) {
                float h0[8], h1[8];
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_bf)[i * 2u],      h0);
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_bf)[i * 2u + 1u], h1);
                uint4 q16;
                q16.x = pf_pack4_fp8(h0[0] * inv_s, h0[1] * inv_s, h0[2] * inv_s, h0[3] * inv_s);
                q16.y = pf_pack4_fp8(h0[4] * inv_s, h0[5] * inv_s, h0[6] * inv_s, h0[7] * inv_s);
                q16.z = pf_pack4_fp8(h1[0] * inv_s, h1[1] * inv_s, h1[2] * inv_s, h1[3] * inv_s);
                q16.w = pf_pack4_fp8(h1[4] * inv_s, h1[5] * inv_s, h1[6] * inv_s, h1[7] * inv_s);
                *reinterpret_cast<uint4*>(dst + static_cast<size_t>(i) * 16u) = q16;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                float hv[8];
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_bf)[i], hv);
                uint2 q8;
                q8.x = pf_pack4_fp8(hv[0] * inv_s, hv[1] * inv_s, hv[2] * inv_s, hv[3] * inv_s);
                q8.y = pf_pack4_fp8(hv[4] * inv_s, hv[5] * inv_s, hv[6] * inv_s, hv[7] * inv_s);
                *reinterpret_cast<uint2*>(dst + static_cast<size_t>(i) * 8u) = q8;
            }
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
            float xf[8];
            unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_bf)[i], xf);
            const float4 nw0 = __ldg(&reinterpret_cast<const float4*>(next_w)[i * 2u]);
            const float4 nw1 = __ldg(&reinterpret_cast<const float4*>(next_w)[i * 2u + 1u]);
            float nf[8] = {
                xf[0] * inv_x * (nw0.x + w_add), xf[1] * inv_x * (nw0.y + w_add),
                xf[2] * inv_x * (nw0.z + w_add), xf[3] * inv_x * (nw0.w + w_add),
                xf[4] * inv_x * (nw1.x + w_add), xf[5] * inv_x * (nw1.y + w_add),
                xf[6] * inv_x * (nw1.z + w_add), xf[7] * inv_x * (nw1.w + w_add)
            };
            if (nr) {
                reinterpret_cast<float4*>(nr)[i * 2u]      = make_float4(nf[0], nf[1], nf[2], nf[3]);
                reinterpret_cast<float4*>(nr)[i * 2u + 1u] = make_float4(nf[4], nf[5], nf[6], nf[7]);
            }
            reinterpret_cast<uint4*>(s_bf)[i] = pack_bf16x8_u4(nf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(nf[k]));
        }
        const float row_amax = pf_block_max_256(amax);
        const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) out_s_x[row] = sc;
        if ((D & 15u) == 0u) {
            const uint32_t d16 = D >> 4u;
            for (uint32_t i = threadIdx.x; i < d16; i += 256u) {
                float n0[8], n1[8];
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_bf)[i * 2u],      n0);
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_bf)[i * 2u + 1u], n1);
                uint4 q16;
                q16.x = pf_pack4_fp8(n0[0] * inv_s, n0[1] * inv_s, n0[2] * inv_s, n0[3] * inv_s);
                q16.y = pf_pack4_fp8(n0[4] * inv_s, n0[5] * inv_s, n0[6] * inv_s, n0[7] * inv_s);
                q16.z = pf_pack4_fp8(n1[0] * inv_s, n1[1] * inv_s, n1[2] * inv_s, n1[3] * inv_s);
                q16.w = pf_pack4_fp8(n1[4] * inv_s, n1[5] * inv_s, n1[6] * inv_s, n1[7] * inv_s);
                *reinterpret_cast<uint4*>(dst + static_cast<size_t>(i) * 16u) = q16;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < d8; i += 256u) {
                float nf[8];
                unpack_bf16x8_u4(reinterpret_cast<const uint4*>(s_bf)[i], nf);
                uint2 q8;
                q8.x = pf_pack4_fp8(nf[0] * inv_s, nf[1] * inv_s, nf[2] * inv_s, nf[3] * inv_s);
                q8.y = pf_pack4_fp8(nf[4] * inv_s, nf[5] * inv_s, nf[6] * inv_s, nf[7] * inv_s);
                *reinterpret_cast<uint2*>(dst + static_cast<size_t>(i) * 8u) = q8;
            }
        }
    }
}

/* Super-Megakernel: Fused Gate + Up Rescale + SwiGLU/GeGLU/ClampedSwiGLU (+ H32) -> Direct Row-FP8!
 * Zero d_gate, zero d_up, zero d_act FP32 DRAM round-trip! */
__global__ __launch_bounds__(256, 2) void k_mega_fp8_swiglu_to_row_fp8(
    const __nv_bfloat16* __restrict__ cg,
    const __nv_bfloat16* __restrict__ cu,
    const float*         __restrict__ s_x_in,
    const float*         __restrict__ sw_g,
    const float*         __restrict__ sw_u,
    __nv_fp8_e4m3*       __restrict__ out_x_fp8,
    float*               __restrict__ out_s_x,
    uint32_t M, uint32_t M_pad, uint32_t N,
    uint32_t mlp_act, float limit, uint32_t apply_h32)
{
    PfPdlGuard pdl_guard;
    const uint32_t row = blockIdx.x;
    if (row >= M_pad) return;
    uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * N;

    if (row >= M) {
        if (threadIdx.x == 0) out_s_x[row] = 1.0f;
        const uint32_t n8 = N >> 3u;
        for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
            *reinterpret_cast<uint2*>(dst + i * 8u) = make_uint2(0u, 0u);
        }
        return;
    }

    extern __shared__ __align__(16) __nv_bfloat16 s_act[];
    const __nv_bfloat16* cgr = cg + static_cast<size_t>(row) * N;
    const __nv_bfloat16* cur = cu + static_cast<size_t>(row) * N;
    const float sx = s_x_in[row];
    const bool use_smem = (N <= 24576u);

    if (apply_h32 && (N & 31u) == 0u) {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const uint32_t n_blk = N >> 5u;
        float amax = 0.0f;
        for (uint32_t b = wid; b < n_blk; b += 8u) {
            const uint32_t d = (b << 5u) + lane;
            const float gv = __bfloat162float(cgr[d]) * sx * __ldg(&sw_g[d]);
            const float uv = __bfloat162float(cur[d]) * sx * __ldg(&sw_u[d]);
            const float av = pf_warp_fwht32(pf_mlp_act_eval(gv, uv, mlp_act, limit), lane);
            const __nv_bfloat16 bf = __float2bfloat16_rn(av);
            if (use_smem) s_act[d] = bf;
            amax = fmaxf(amax, fabsf(__bfloat162float(bf)));
        }
        const float row_amax = pf_block_max_256(amax);
        const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) out_s_x[row] = sc;

        if (use_smem) {
            if ((N & 15u) == 0u) {
                const uint32_t n16 = N >> 4u;
                for (uint32_t i = threadIdx.x; i < n16; i += 256u) {
                    const uint4 sv0 = *reinterpret_cast<const uint4*>(&s_act[i * 16u]);
                    const uint4 sv1 = *reinterpret_cast<const uint4*>(&s_act[i * 16u + 8u]);
                    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
                    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
                    uint4 out16;
                    out16.x = pf_pack4_fp8(
                        __bfloat162float(b0[0].x) * inv_s, __bfloat162float(b0[0].y) * inv_s,
                        __bfloat162float(b0[1].x) * inv_s, __bfloat162float(b0[1].y) * inv_s);
                    out16.y = pf_pack4_fp8(
                        __bfloat162float(b0[2].x) * inv_s, __bfloat162float(b0[2].y) * inv_s,
                        __bfloat162float(b0[3].x) * inv_s, __bfloat162float(b0[3].y) * inv_s);
                    out16.z = pf_pack4_fp8(
                        __bfloat162float(b1[0].x) * inv_s, __bfloat162float(b1[0].y) * inv_s,
                        __bfloat162float(b1[1].x) * inv_s, __bfloat162float(b1[1].y) * inv_s);
                    out16.w = pf_pack4_fp8(
                        __bfloat162float(b1[2].x) * inv_s, __bfloat162float(b1[2].y) * inv_s,
                        __bfloat162float(b1[3].x) * inv_s, __bfloat162float(b1[3].y) * inv_s);
                    *reinterpret_cast<uint4*>(dst + static_cast<size_t>(i) * 16u) = out16;
                }
            } else {
                const uint32_t n8 = N >> 3u;
                for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
                    const uint4 sv = *reinterpret_cast<const uint4*>(&s_act[i * 8u]);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
                    uint2 out8;
                    out8.x = pf_pack4_fp8(
                        __bfloat162float(b2[0].x) * inv_s, __bfloat162float(b2[0].y) * inv_s,
                        __bfloat162float(b2[1].x) * inv_s, __bfloat162float(b2[1].y) * inv_s);
                    out8.y = pf_pack4_fp8(
                        __bfloat162float(b2[2].x) * inv_s, __bfloat162float(b2[2].y) * inv_s,
                        __bfloat162float(b2[3].x) * inv_s, __bfloat162float(b2[3].y) * inv_s);
                    *reinterpret_cast<uint2*>(dst + i * 8u) = out8;
                }
            }
        } else {
            for (uint32_t b = wid; b < n_blk; b += 8u) {
                const uint32_t d = (b << 5u) + lane;
                const float gv = __bfloat162float(cgr[d]) * sx * __ldg(&sw_g[d]);
                const float uv = __bfloat162float(cur[d]) * sx * __ldg(&sw_u[d]);
                const float av = pf_warp_fwht32(pf_mlp_act_eval(gv, uv, mlp_act, limit), lane) * inv_s;
                uint32_t q0 = static_cast<uint32_t>(pf_f32_to_e4m3_u8(av));
                uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
                uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
                uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
                if ((lane & 3) == 0) *reinterpret_cast<uint32_t*>(dst + d) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
        }
        return;
    }

    const uint32_t n8 = N >> 3u;
    float amax = 0.0f;
    for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
        const uint4 gr = pf_ld_stream_u4(cgr + i * 8u);
        const uint4 ur = pf_ld_stream_u4(cur + i * 8u);
        const float4 sg0 = __ldg(reinterpret_cast<const float4*>(sw_g + i * 8u));
        const float4 sg1 = __ldg(reinterpret_cast<const float4*>(sw_g + i * 8u + 4u));
        const float4 su0 = __ldg(reinterpret_cast<const float4*>(sw_u + i * 8u));
        const float4 su1 = __ldg(reinterpret_cast<const float4*>(sw_u + i * 8u + 4u));
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gr);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&ur);
        const float sg[8] = { sg0.x, sg0.y, sg0.z, sg0.w, sg1.x, sg1.y, sg1.z, sg1.w };
        const float su[8] = { su0.x, su0.y, su0.z, su0.w, su1.x, su1.y, su1.z, su1.w };
        uint4 act_u4;
        __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&act_u4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv0 = __bfloat162float(g2[j].x) * sx * sg[2 * j];
            float uv0 = __bfloat162float(u2[j].x) * sx * su[2 * j];
            float gv1 = __bfloat162float(g2[j].y) * sx * sg[2 * j + 1];
            float uv1 = __bfloat162float(u2[j].y) * sx * su[2 * j + 1];
            __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                pf_mlp_act_eval(gv0, uv0, mlp_act, limit),
                pf_mlp_act_eval(gv1, uv1, mlp_act, limit));
            a2[j] = bf2;
            amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(bf2.x)), fabsf(__bfloat162float(bf2.y))));
        }
        if (use_smem) *reinterpret_cast<uint4*>(&s_act[i * 8u]) = act_u4;
    }
    const float row_amax = pf_block_max_256(amax);
    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) out_s_x[row] = sc;

    if (use_smem) {
        if ((N & 15u) == 0u) {
            const uint32_t n16 = N >> 4u;
            for (uint32_t i = threadIdx.x; i < n16; i += 256u) {
                const uint4 sv0 = *reinterpret_cast<const uint4*>(&s_act[i * 16u]);
                const uint4 sv1 = *reinterpret_cast<const uint4*>(&s_act[i * 16u + 8u]);
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
                uint4 out16;
                out16.x = pf_pack4_fp8(
                    __bfloat162float(b0[0].x) * inv_s, __bfloat162float(b0[0].y) * inv_s,
                    __bfloat162float(b0[1].x) * inv_s, __bfloat162float(b0[1].y) * inv_s);
                out16.y = pf_pack4_fp8(
                    __bfloat162float(b0[2].x) * inv_s, __bfloat162float(b0[2].y) * inv_s,
                    __bfloat162float(b0[3].x) * inv_s, __bfloat162float(b0[3].y) * inv_s);
                out16.z = pf_pack4_fp8(
                    __bfloat162float(b1[0].x) * inv_s, __bfloat162float(b1[0].y) * inv_s,
                    __bfloat162float(b1[1].x) * inv_s, __bfloat162float(b1[1].y) * inv_s);
                out16.w = pf_pack4_fp8(
                    __bfloat162float(b1[2].x) * inv_s, __bfloat162float(b1[2].y) * inv_s,
                    __bfloat162float(b1[3].x) * inv_s, __bfloat162float(b1[3].y) * inv_s);
                *reinterpret_cast<uint4*>(dst + static_cast<size_t>(i) * 16u) = out16;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
                const uint4 sv = *reinterpret_cast<const uint4*>(&s_act[i * 8u]);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
                uint2 out8;
                out8.x = pf_pack4_fp8(
                    __bfloat162float(b2[0].x) * inv_s, __bfloat162float(b2[0].y) * inv_s,
                    __bfloat162float(b2[1].x) * inv_s, __bfloat162float(b2[1].y) * inv_s);
                out8.y = pf_pack4_fp8(
                    __bfloat162float(b2[2].x) * inv_s, __bfloat162float(b2[2].y) * inv_s,
                    __bfloat162float(b2[3].x) * inv_s, __bfloat162float(b2[3].y) * inv_s);
                *reinterpret_cast<uint2*>(dst + i * 8u) = out8;
            }
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
            const uint4 gr = pf_ld_stream_u4(cgr + i * 8u);
            const uint4 ur = pf_ld_stream_u4(cur + i * 8u);
            const float4 sg0 = __ldg(reinterpret_cast<const float4*>(sw_g + i * 8u));
            const float4 sg1 = __ldg(reinterpret_cast<const float4*>(sw_g + i * 8u + 4u));
            const float4 su0 = __ldg(reinterpret_cast<const float4*>(sw_u + i * 8u));
            const float4 su1 = __ldg(reinterpret_cast<const float4*>(sw_u + i * 8u + 4u));
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gr);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&ur);
            const float sg[8] = { sg0.x, sg0.y, sg0.z, sg0.w, sg1.x, sg1.y, sg1.z, sg1.w };
            const float su[8] = { su0.x, su0.y, su0.z, su0.w, su1.x, su1.y, su1.z, su1.w };
            float av[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gv0 = __bfloat162float(g2[j].x) * sx * sg[2 * j];
                float uv0 = __bfloat162float(u2[j].x) * sx * su[2 * j];
                float gv1 = __bfloat162float(g2[j].y) * sx * sg[2 * j + 1];
                float uv1 = __bfloat162float(u2[j].y) * sx * su[2 * j + 1];
                av[2 * j]     = pf_mlp_act_eval(gv0, uv0, mlp_act, limit) * inv_s;
                av[2 * j + 1] = pf_mlp_act_eval(gv1, uv1, mlp_act, limit) * inv_s;
            }
            uint2 out8;
            out8.x = pf_pack4_fp8(av[0], av[1], av[2], av[3]);
            out8.y = pf_pack4_fp8(av[4], av[5], av[6], av[7]);
            *reinterpret_cast<uint2*>(dst + i * 8u) = out8;
        }
    }
}

/* ============================================================================
 * 3. All-Codec GPU Weight -> Row-Scaled FP8 E4M3 Unpackers (Async deq_stream)
 * ============================================================================ */

/* 3a. Load-time precomputation of per-row FP8 scale (skips Pass-1 scale/bias scan in dequant!) */
template <uint32_t BITS>
__global__ __launch_bounds__(256, 4) void k_fp8pf_compute_affine_row_sw(
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    float*               __restrict__ out_sw,
    uint32_t N, uint32_t sb_stride)
{
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= N) return;
    const __nv_bfloat16* sr = scales + static_cast<size_t>(wid) * sb_stride;
    const __nv_bfloat16* br = biases + static_cast<size_t>(wid) * sb_stride;
    constexpr float kMaxQ = static_cast<float>((1u << BITS) - 1u);
    float amax = 0.0f;
    for (uint32_t g = lane; g < sb_stride; g += 32u) {
        const float sc = __bfloat162float(__ldg(&sr[g]));
        const float bi = __bfloat162float(__ldg(&br[g]));
        amax = fmaxf(amax, fmaxf(fabsf(bi), fabsf(fmaf(kMaxQ, sc, bi))));
    }
    const float row_amax = pf_warp_max(amax);
    if (lane == 0u) out_sw[wid] = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
}

/* 3a. JANG / MLX Affine (1..8-bit) -> Row-FP8 (128B streaming loads, zero-Pass-1 with precomp_sw!) */
template <uint32_t BITS>
__global__ __launch_bounds__(256, 4) void k_fp8pf_dequant_affine(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const float*         __restrict__ precomp_sw,
    __nv_fp8_e4m3*       __restrict__ w_fp8,
    float*               __restrict__ s_w,
    uint32_t N_tile, uint32_t K, uint32_t row_words, uint32_t group_size)
{
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= N_tile) return;

    const uint32_t sb_stride = K / group_size;
    const uint32_t* wr = w + static_cast<size_t>(wid) * row_words;
    const __nv_bfloat16* sr = scales + static_cast<size_t>(wid) * sb_stride;
    const __nv_bfloat16* br = biases + static_cast<size_t>(wid) * sb_stride;
    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(wid) * K;

    float sw = 1.0f, inv_sw = 0.0f;
    if (precomp_sw != nullptr) {
        sw = __ldg(&precomp_sw[wid]);
        inv_sw = (sw > 1e-12f) ? (1.0f / sw) : 0.0f;
    } else {
        constexpr float kMaxQ = static_cast<float>((1u << BITS) - 1u);
        float amax = 0.0f;
        for (uint32_t g = lane; g < sb_stride; g += 32u) {
            const float sc = __bfloat162float(__ldg(&sr[g]));
            const float bi = __bfloat162float(__ldg(&br[g]));
            amax = fmaxf(amax, fmaxf(fabsf(bi), fabsf(fmaf(kMaxQ, sc, bi))));
        }
        const float row_amax = pf_warp_max(amax);
        sw     = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        inv_sw = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    }
    if (lane == 0u) s_w[wid] = sw;

    const uint32_t k_chunks = K >> 4u;
    constexpr uint32_t kMask = (1u << BITS) - 1u;

    if constexpr (BITS == 6u) {
        __shared__ __align__(16) uint32_t s_buf[8][96];
        const uint32_t warp_in_cta = threadIdx.x >> 5u;
        for (uint32_t c0 = 0u; c0 < k_chunks; c0 += 32u) {
            const uint32_t wbase = c0 * 3u;
            const uint32_t rem_chunks = min(32u, k_chunks - c0);
            const uint32_t rem_words  = rem_chunks * 3u;
            if (rem_words == 96u && ((reinterpret_cast<uintptr_t>(wr + wbase) & 15ULL) == 0ULL)) {
                if (lane < 24u) {
                    *reinterpret_cast<uint4*>(&s_buf[warp_in_cta][lane * 4u]) = pf_ld_stream_u4(wr + wbase + lane * 4u);
                }
            } else {
                if (lane < rem_words)        s_buf[warp_in_cta][lane]        = __ldg(&wr[wbase + lane]);
                if (lane + 32u < rem_words)  s_buf[warp_in_cta][lane + 32u]  = __ldg(&wr[wbase + lane + 32u]);
                if (lane + 64u < rem_words)  s_buf[warp_in_cta][lane + 64u]  = __ldg(&wr[wbase + lane + 64u]);
            }
            __syncwarp();
            const uint32_t c = c0 + lane;
            if (c < k_chunks) {
                const uint32_t w0 = s_buf[warp_in_cta][lane * 3u + 0u];
                const uint32_t w1 = s_buf[warp_in_cta][lane * 3u + 1u];
                const uint32_t w2 = s_buf[warp_in_cta][lane * 3u + 2u];
                const uint32_t g  = (c * 16u) / group_size;
                const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
                const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
                uint4 out16;
                out16.x = pf_pack4_fp8(
                    fmaf(static_cast<float>(w0 & 63u), sc, bi),
                    fmaf(static_cast<float>((w0 >> 6) & 63u), sc, bi),
                    fmaf(static_cast<float>((w0 >> 12) & 63u), sc, bi),
                    fmaf(static_cast<float>((w0 >> 18) & 63u), sc, bi));
                out16.y = pf_pack4_fp8(
                    fmaf(static_cast<float>((w0 >> 24) & 63u), sc, bi),
                    fmaf(static_cast<float>(((w0 >> 30) | (w1 << 2)) & 63u), sc, bi),
                    fmaf(static_cast<float>((w1 >> 4) & 63u), sc, bi),
                    fmaf(static_cast<float>((w1 >> 10) & 63u), sc, bi));
                out16.z = pf_pack4_fp8(
                    fmaf(static_cast<float>((w1 >> 16) & 63u), sc, bi),
                    fmaf(static_cast<float>((w1 >> 22) & 63u), sc, bi),
                    fmaf(static_cast<float>(((w1 >> 28) | (w2 << 4)) & 63u), sc, bi),
                    fmaf(static_cast<float>((w2 >> 2) & 63u), sc, bi));
                out16.w = pf_pack4_fp8(
                    fmaf(static_cast<float>((w2 >> 8) & 63u), sc, bi),
                    fmaf(static_cast<float>((w2 >> 14) & 63u), sc, bi),
                    fmaf(static_cast<float>((w2 >> 20) & 63u), sc, bi),
                    fmaf(static_cast<float>((w2 >> 26) & 63u), sc, bi));
                *reinterpret_cast<uint4*>(dst + static_cast<size_t>(c) * 16u) = out16;
            }
            __syncwarp();
        }
    } else if constexpr (BITS == 8u) {
        for (uint32_t c = lane; c < k_chunks; c += 32u) {
            const uint4 raw = pf_ld_stream_u4(wr + static_cast<size_t>(c) * 4u);
            const uint32_t g = (c * 16u) / group_size;
            const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
            const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
            auto cvt4 = [&](uint32_t wv) -> uint32_t {
                return pf_pack4_fp8(
                    fmaf(static_cast<float>(wv & 255u), sc, bi),
                    fmaf(static_cast<float>((wv >> 8) & 255u), sc, bi),
                    fmaf(static_cast<float>((wv >> 16) & 255u), sc, bi),
                    fmaf(static_cast<float>((wv >> 24) & 255u), sc, bi));
            };
            *reinterpret_cast<uint4*>(dst + static_cast<size_t>(c) * 16u) = make_uint4(cvt4(raw.x), cvt4(raw.y), cvt4(raw.z), cvt4(raw.w));
        }
    } else if constexpr (BITS == 4u) {
        const bool fast32 = ((K & 31u) == 0u) && ((group_size & 31u) == 0u) &&
                            ((row_words & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
        if (fast32) {
            const uint32_t k32 = K >> 5u;
            auto shfl_u4 = [](uint4 v, int src) -> uint4 {
                return make_uint4(
                    __shfl_sync(0xffffffffu, v.x, src),
                    __shfl_sync(0xffffffffu, v.y, src),
                    __shfl_sync(0xffffffffu, v.z, src),
                    __shfl_sync(0xffffffffu, v.w, src));
            };
            const uint32_t k32_full = k32 & ~31u;
            for (uint32_t c0 = 0u; c0 < k32_full; c0 += 32u) {
                const uint32_t c = c0 + lane;
                const uint4 raw = pf_ld_stream_u4(wr + static_cast<size_t>(c) * 4u);
                const uint32_t g = (c * 32u) / group_size;
                const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
                const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
                auto cvt4 = [&](uint32_t wv) -> uint32_t {
                    return pf_pack4_fp8(
                        fmaf(static_cast<float>(wv & 15u), sc, bi),
                        fmaf(static_cast<float>((wv >> 4) & 15u), sc, bi),
                        fmaf(static_cast<float>((wv >> 8) & 15u), sc, bi),
                        fmaf(static_cast<float>((wv >> 12) & 15u), sc, bi));
                };
                const uint4 o0 = make_uint4(cvt4(raw.x), cvt4(raw.x >> 16), cvt4(raw.y), cvt4(raw.y >> 16));
                const uint4 o1 = make_uint4(cvt4(raw.z), cvt4(raw.z >> 16), cvt4(raw.w), cvt4(raw.w >> 16));
                /* Warp-coalesced 512B unit-stride stores (zero 32B sector holes!) */
                const int src0 = static_cast<int>(lane >> 1u);
                const int src1 = static_cast<int>(16u + (lane >> 1u));
                const uint4 a0 = shfl_u4(o0, src0);
                const uint4 b0 = shfl_u4(o1, src0);
                const uint4 a1 = shfl_u4(o0, src1);
                const uint4 b1 = shfl_u4(o1, src1);
                const uint4 w0 = ((lane & 1u) == 0u) ? a0 : b0;
                const uint4 w1 = ((lane & 1u) == 0u) ? a1 : b1;
                const size_t base = static_cast<size_t>(c0) * 32u + static_cast<size_t>(lane) * 16u;
                *reinterpret_cast<uint4*>(dst + base)        = w0;
                *reinterpret_cast<uint4*>(dst + base + 512u) = w1;
            }
            if (k32_full < k32) {
                const uint32_t c = k32_full + lane;
                uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = make_uint4(0u, 0u, 0u, 0u);
                if (c < k32) {
                    const uint4 raw = pf_ld_stream_u4(wr + static_cast<size_t>(c) * 4u);
                    const uint32_t g = (c * 32u) / group_size;
                    const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
                    const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
                    auto cvt4 = [&](uint32_t wv) -> uint32_t {
                        return pf_pack4_fp8(
                            fmaf(static_cast<float>(wv & 15u), sc, bi),
                            fmaf(static_cast<float>((wv >> 4) & 15u), sc, bi),
                            fmaf(static_cast<float>((wv >> 8) & 15u), sc, bi),
                            fmaf(static_cast<float>((wv >> 12) & 15u), sc, bi));
                    };
                    o0 = make_uint4(cvt4(raw.x), cvt4(raw.x >> 16), cvt4(raw.y), cvt4(raw.y >> 16));
                    o1 = make_uint4(cvt4(raw.z), cvt4(raw.z >> 16), cvt4(raw.w), cvt4(raw.w >> 16));
                }
                const uint32_t rem = k32 - k32_full;
                const int src0 = static_cast<int>(lane >> 1u);
                const int src1 = static_cast<int>(16u + (lane >> 1u));
                const uint4 a0 = shfl_u4(o0, src0);
                const uint4 b0 = shfl_u4(o1, src0);
                const uint4 a1 = shfl_u4(o0, src1);
                const uint4 b1 = shfl_u4(o1, src1);
                const size_t base = static_cast<size_t>(k32_full) * 32u + static_cast<size_t>(lane) * 16u;
                if (lane < rem * 2u) {
                    *reinterpret_cast<uint4*>(dst + base) = ((lane & 1u) == 0u) ? a0 : b0;
                }
                if (rem > 16u && lane < (rem - 16u) * 2u) {
                    *reinterpret_cast<uint4*>(dst + base + 512u) = ((lane & 1u) == 0u) ? a1 : b1;
                }
            }
        } else {
            for (uint32_t c = lane; c < k_chunks; c += 32u) {
                const uint2 raw = *reinterpret_cast<const uint2*>(wr + static_cast<size_t>(c) * 2u);
                const uint32_t g = (c * 16u) / group_size;
                const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
                const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
                auto cvt4 = [&](uint32_t wv) -> uint32_t {
                    return pf_pack4_fp8(
                        fmaf(static_cast<float>(wv & 15u), sc, bi),
                        fmaf(static_cast<float>((wv >> 4) & 15u), sc, bi),
                        fmaf(static_cast<float>((wv >> 8) & 15u), sc, bi),
                        fmaf(static_cast<float>((wv >> 12) & 15u), sc, bi));
                };
                pf_st_cs_u4(dst + static_cast<size_t>(c) * 16u, make_uint4(cvt4(raw.x), cvt4(raw.x >> 16), cvt4(raw.y), cvt4(raw.y >> 16)));
            }
        }
    } else if constexpr (BITS == 2u) {
        const bool fast64 = ((K & 63u) == 0u) && ((group_size & 63u) == 0u) &&
                            ((row_words & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
        if (fast64) {
            const uint32_t k64 = K >> 6u;
            for (uint32_t c = lane; c < k64; c += 32u) {
                const uint4 raw = pf_ld_stream_u4(wr + static_cast<size_t>(c) * 4u);
                const uint32_t g = (c * 64u) / group_size;
                const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
                const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
                auto cvt4 = [&](uint32_t wv) -> uint32_t {
                    return pf_pack4_fp8(
                        fmaf(static_cast<float>(wv & 3u), sc, bi),
                        fmaf(static_cast<float>((wv >> 2) & 3u), sc, bi),
                        fmaf(static_cast<float>((wv >> 4) & 3u), sc, bi),
                        fmaf(static_cast<float>((wv >> 6) & 3u), sc, bi));
                };
                auto store16 = [&](uint32_t wv, size_t off) {
                    pf_st_cs_u4(dst + off, make_uint4(cvt4(wv), cvt4(wv >> 8), cvt4(wv >> 16), cvt4(wv >> 24)));
                };
                const size_t base = static_cast<size_t>(c) * 64u;
                store16(raw.x, base + 0u);  store16(raw.y, base + 16u);
                store16(raw.z, base + 32u); store16(raw.w, base + 48u);
            }
        } else {
            for (uint32_t c = lane; c < k_chunks; c += 32u) {
                const uint32_t raw = __ldg(&wr[c]);
                const uint32_t g = (c * 16u) / group_size;
                const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
                const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
                auto cvt4 = [&](uint32_t wv) -> uint32_t {
                    return pf_pack4_fp8(
                        fmaf(static_cast<float>(wv & 3u), sc, bi),
                        fmaf(static_cast<float>((wv >> 2) & 3u), sc, bi),
                        fmaf(static_cast<float>((wv >> 4) & 3u), sc, bi),
                        fmaf(static_cast<float>((wv >> 6) & 3u), sc, bi));
                };
                pf_st_cs_u4(dst + static_cast<size_t>(c) * 16u, make_uint4(cvt4(raw), cvt4(raw >> 8), cvt4(raw >> 16), cvt4(raw >> 24)));
            }
        }
    } else if constexpr (BITS == 1u) {
        for (uint32_t c = lane; c < k_chunks; c += 32u) {
            const uint32_t g = (c * 16u) / group_size;
            const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
            const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
            const uint32_t wi = c >> 1u;
            const uint32_t sh = (c & 1u) << 4u;
            const uint32_t raw = (wi < row_words) ? (__ldg(&wr[wi]) >> sh) : 0u;
            auto cvt4 = [&](uint32_t wv) -> uint32_t {
                return pf_pack4_fp8(
                    fmaf(static_cast<float>( wv       & 1u), sc, bi),
                    fmaf(static_cast<float>((wv >> 1) & 1u), sc, bi),
                    fmaf(static_cast<float>((wv >> 2) & 1u), sc, bi),
                    fmaf(static_cast<float>((wv >> 3) & 1u), sc, bi));
            };
            pf_st_cs_u4(dst + static_cast<size_t>(c) * 16u,
                        make_uint4(cvt4(raw), cvt4(raw >> 4), cvt4(raw >> 8), cvt4(raw >> 12)));
        }
    } else {
        for (uint32_t c = lane; c < k_chunks; c += 32u) {
            const uint32_t g = (c * 16u) / group_size;
            const float sc = __bfloat162float(__ldg(&sr[g])) * inv_sw;
            const float bi = __bfloat162float(__ldg(&br[g])) * inv_sw;
            const uint32_t bit0 = c * 16u * BITS;
            const uint32_t wi = bit0 >> 5u;
            const uint32_t sh = bit0 & 31u;
            const uint32_t w0 = (wi < row_words)      ? __ldg(&wr[wi])      : 0u;
            const uint32_t w1 = (wi + 1u < row_words) ? __ldg(&wr[wi + 1u]) : 0u;
            const uint32_t w2 = (wi + 2u < row_words) ? __ldg(&wr[wi + 2u]) : 0u;
            const uint32_t w3 = (wi + 3u < row_words) ? __ldg(&wr[wi + 3u]) : 0u;
            uint32_t outw[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float fv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b = sh + static_cast<uint32_t>(q * 4 + j) * BITS;
                    uint32_t code;
                    if (b < 32u) {
                        code = w0 >> b;
                        if (b + BITS > 32u) code |= w1 << (32u - b);
                    } else if (b < 64u) {
                        const uint32_t b2 = b - 32u;
                        code = w1 >> b2;
                        if (b2 + BITS > 32u) code |= w2 << (32u - b2);
                    } else if (b < 96u) {
                        const uint32_t b3 = b - 64u;
                        code = w2 >> b3;
                        if (b3 + BITS > 32u) code |= w3 << (32u - b3);
                    } else {
                        code = w3 >> (b - 96u);
                    }
                    fv[j] = fmaf(static_cast<float>(code & kMask), sc, bi);
                }
                outw[q] = pf_pack4_fp8(fv[0], fv[1], fv[2], fv[3]);
            }
            pf_st_cs_u4(dst + static_cast<size_t>(c) * 16u, make_uint4(outw[0], outw[1], outw[2], outw[3]));
        }
    }
}

/* 3b. Zero-ALU Single-PRMT JANGH2 2-bit & General JANGH OddCubic -> Row-FP8 */
__global__ __launch_bounds__(256, 4) void k_fp8pf_dequant_jangh(
    const uint32_t* __restrict__ w,
    const __half*   __restrict__ scales,
    __nv_fp8_e4m3*  __restrict__ w_fp8,
    float*          __restrict__ s_w,
    uint32_t N_tile, uint32_t K, uint32_t bits, uint32_t row_words)
{
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= N_tile) return;

    const uint32_t* wr = w + static_cast<size_t>(wid) * row_words;
    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(wid) * K;
    const float row_sc = __half2float(__ldg(&scales[wid]));

    if (bits == 2u && (K & 15u) == 0u) {
        constexpr float kJangh2Fp8Scale = 1.51044375f / 3.75f;
        if (lane == 0u) s_w[wid] = row_sc * kJangh2Fp8Scale;
        constexpr uint32_t kLut = 0x4739B9C7u;
        auto map4 = [&](uint32_t b8) -> uint32_t {
            const uint32_t sel = (b8 & 3u) | (((b8 >> 2) & 3u) << 4) | (((b8 >> 4) & 3u) << 8) | (((b8 >> 6) & 3u) << 12);
            return __byte_perm(kLut, 0u, sel);
        };
        const bool fast64 = ((K & 63u) == 0u) && ((row_words & 3u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL);
        if (fast64) {
            const uint32_t k64 = K >> 6u;
            for (uint32_t c = lane; c < k64; c += 32u) {
                const uint4 raw = pf_ld_stream_u4(wr + static_cast<size_t>(c) * 4u);
                const size_t base = static_cast<size_t>(c) * 64u;
                pf_st_cs_u4(dst + base + 0u,  make_uint4(map4(raw.x), map4(raw.x >> 8), map4(raw.x >> 16), map4(raw.x >> 24)));
                pf_st_cs_u4(dst + base + 16u, make_uint4(map4(raw.y), map4(raw.y >> 8), map4(raw.y >> 16), map4(raw.y >> 24)));
                pf_st_cs_u4(dst + base + 32u, make_uint4(map4(raw.z), map4(raw.z >> 8), map4(raw.z >> 16), map4(raw.z >> 24)));
                pf_st_cs_u4(dst + base + 48u, make_uint4(map4(raw.w), map4(raw.w >> 8), map4(raw.w >> 16), map4(raw.w >> 24)));
            }
        } else {
            const uint32_t n_words = K >> 4u;
            for (uint32_t c = lane; c < n_words; c += 32u) {
                const uint32_t word = __ldg(&wr[c]);
                pf_st_cs_u4(dst + static_cast<size_t>(c) * 16u,
                            make_uint4(map4(word), map4(word >> 8), map4(word >> 16), map4(word >> 24)));
            }
        }
        return;
    }

    const float max_cb = fabsf(pf_jangh_codebook_f32((1u << bits) - 1u, bits));
    const float abs_rs = fabsf(row_sc);
    const float sw = (abs_rs * max_cb > 1e-12f) ? (abs_rs * max_cb * (1.0f / 448.0f)) : 1.0f;
    const float inv_cb = (max_cb > 1e-12f) ? (((row_sc < 0.0f) ? -448.0f : 448.0f) / max_cb) : 0.0f;
    if (lane == 0u) s_w[wid] = sw;

    const uint32_t mask = (1u << bits) - 1u;
    const uint32_t k4 = K >> 2u;
    for (uint32_t c = lane; c < k4; c += 32u) {
        float fv[4];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            uint32_t bit = (c * 4u + j) * bits;
            uint32_t wi  = bit >> 5u, sh = bit & 31u;
            uint32_t q   = __ldg(&wr[wi]) >> sh;
            if (sh + bits > 32u && wi + 1u < row_words) q |= __ldg(&wr[wi + 1u]) << (32u - sh);
            fv[j] = pf_jangh_codebook_f32(q & mask, bits) * inv_cb;
        }
        reinterpret_cast<uint32_t*>(dst)[c] = pf_pack4_fp8(fv[0], fv[1], fv[2], fv[3]);
    }
}

/* 3c. Dense BF16 / F16 / F32 & Compact BF12 (12-bit lossy, incl. EXL3 decoded matrices) -> Row-FP8 */
__global__ __launch_bounds__(256, 4) void k_fp8pf_dequant_dense(
    const void*    __restrict__ w,
    __nv_fp8_e4m3* __restrict__ w_fp8,
    float*         __restrict__ s_w,
    uint32_t N_tile, uint32_t K, uint32_t dtype) /* 0=F32, 1=BF16, 2=F16, 3=BF12 */
{
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= N_tile) return;
    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(wid) * K;

    if (dtype == 3u) {
        const uint32_t gpr = K >> 3u;
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(w) + static_cast<size_t>(wid) * gpr * 3u;
        float amax = 0.0f;
        for (uint32_t g = lane; g < gpr; g += 32u) {
            float vals[8];
            pf_bf12_unpack8_f32(wr[g * 3u], wr[g * 3u + 1u], wr[g * 3u + 2u], vals);
            #pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(vals[j]));
        }
        const float row_amax = pf_warp_max(amax);
        const float sw     = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_sw = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (lane == 0u) s_w[wid] = sw;
        for (uint32_t g = lane; g < gpr; g += 32u) {
            float vals[8];
            pf_bf12_unpack8_f32(wr[g * 3u], wr[g * 3u + 1u], wr[g * 3u + 2u], vals);
            uint2 out8;
            out8.x = pf_pack4_fp8(vals[0] * inv_sw, vals[1] * inv_sw, vals[2] * inv_sw, vals[3] * inv_sw);
            out8.y = pf_pack4_fp8(vals[4] * inv_sw, vals[5] * inv_sw, vals[6] * inv_sw, vals[7] * inv_sw);
            *reinterpret_cast<uint2*>(dst + static_cast<size_t>(g) * 8u) = out8;
        }
        return;
    }

    auto load_elem = [&](uint32_t col) -> float {
        const size_t idx = static_cast<size_t>(wid) * K + col;
        if (dtype == 0u) return reinterpret_cast<const float*>(w)[idx];
        if (dtype == 1u) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w)[idx]);
        return __half2float(reinterpret_cast<const __half*>(w)[idx]);
    };

    float amax = 0.0f;
    if (dtype == 1u && (K & 7u) == 0u) {
        const uint4* wr8 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(w) + static_cast<size_t>(wid) * K);
        const uint32_t k8 = K >> 3u;
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 raw = pf_ld_stream_u4(wr8 + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(b2[j].x)), fabsf(__bfloat162float(b2[j].y))));
            }
        }
        const float row_amax = pf_warp_max(amax);
        const float sw     = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
        const float inv_sw = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
        if (lane == 0u) s_w[wid] = sw;
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 raw = pf_ld_stream_u4(wr8 + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint2 out8;
            out8.x = pf_pack4_fp8(
                __bfloat162float(b2[0].x) * inv_sw, __bfloat162float(b2[0].y) * inv_sw,
                __bfloat162float(b2[1].x) * inv_sw, __bfloat162float(b2[1].y) * inv_sw);
            out8.y = pf_pack4_fp8(
                __bfloat162float(b2[2].x) * inv_sw, __bfloat162float(b2[2].y) * inv_sw,
                __bfloat162float(b2[3].x) * inv_sw, __bfloat162float(b2[3].y) * inv_sw);
            *reinterpret_cast<uint2*>(dst + static_cast<size_t>(i) * 8u) = out8;
        }
        return;
    }

    for (uint32_t c = lane; c < K; c += 32u) amax = fmaxf(amax, fabsf(load_elem(c)));
    const float row_amax = pf_warp_max(amax);
    const float sw     = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_sw = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (lane == 0u) s_w[wid] = sw;
    const uint32_t k4 = K >> 2u;
    for (uint32_t c = lane; c < k4; c += 32u) {
        const uint32_t b = c * 4u;
        reinterpret_cast<uint32_t*>(dst)[c] = pf_pack4_fp8(
            load_elem(b) * inv_sw, load_elem(b + 1u) * inv_sw,
            load_elem(b + 2u) * inv_sw, load_elem(b + 3u) * inv_sw);
    }
}

/* 3d. Block-FP8, MXFP8, NVFP4 / MXFP4 (MAT_FP4_MICRO), & NF4 -> Row-FP8 */
__global__ __launch_bounds__(256, 4) void k_fp8pf_dequant_block_fp8(
    const uint8_t* __restrict__ w,
    const float*   __restrict__ sc,
    __nv_fp8_e4m3* __restrict__ w_fp8,
    float*         __restrict__ s_w,
    uint32_t N_tile, uint32_t K, uint32_t blk_n, uint32_t blk_k, uint32_t n0)
{
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= N_tile) return;

    const uint32_t r_abs = n0 + wid;
    const uint32_t sk_cols = (K + blk_k - 1u) / blk_k;
    const float* sr = sc + static_cast<size_t>(r_abs / blk_n) * sk_cols;
    const uint8_t* wr = w + static_cast<size_t>(wid) * K;
    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(wid) * K;

    if (sk_cols == 1u) {
        /* Per-row or single-K-block FP8: ZERO rescaling needed, direct copy + scale! */
        if (lane == 0u) s_w[wid] = __ldg(&sr[0]);
        const uint32_t k16 = K >> 4u;
        for (uint32_t c = lane; c < k16; c += 32u) {
            pf_st_cs_u4(dst + static_cast<size_t>(c) * 16u, pf_ld_stream_u4(wr + static_cast<size_t>(c) * 16u));
        }
        return;
    }

    float max_sc = 0.0f;
    for (uint32_t g = lane; g < sk_cols; g += 32u) max_sc = fmaxf(max_sc, fabsf(__ldg(&sr[g])));
    max_sc = pf_warp_max(max_sc);
    const float sw     = (max_sc > 1e-12f) ? max_sc : 1.0f;
    const float inv_sw = (max_sc > 1e-12f) ? (1.0f / max_sc) : 0.0f;
    if (lane == 0u) s_w[wid] = sw;

    const uint32_t k4 = K >> 2u;
    for (uint32_t c = lane; c < k4; c += 32u) {
        const uint32_t col = c * 4u;
        const float mult = __ldg(&sr[col / blk_k]) * inv_sw;
        const uint32_t raw = reinterpret_cast<const uint32_t*>(wr)[c];
        const float2 p0 = pf_e4m3x2_to_f32x2(raw & 0xFFFFu);
        const float2 p1 = pf_e4m3x2_to_f32x2(raw >> 16u);
        reinterpret_cast<uint32_t*>(dst)[c] = pf_pack4_fp8(p0.x * mult, p0.y * mult, p1.x * mult, p1.y * mult);
    }
}

__global__ __launch_bounds__(256, 4) void k_fp8pf_dequant_mxfp8(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sc_u8,
    __nv_fp8_e4m3* __restrict__ w_fp8,
    float*         __restrict__ s_w,
    uint32_t N_tile, uint32_t K)
{
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= N_tile) return;

    const uint32_t k_blk = K >> 5u;
    const uint8_t* wr = w + static_cast<size_t>(wid) * K;
    const uint8_t* sr = sc_u8 + static_cast<size_t>(wid) * k_blk;
    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(wid) * K;

    float max_sc = 0.0f;
    for (uint32_t b = lane; b < k_blk; b += 32u) max_sc = fmaxf(max_sc, decode_ue8m0_f32(__ldg(&sr[b])));
    max_sc = pf_warp_max(max_sc);
    const float sw     = (max_sc > 1e-12f) ? max_sc : 1.0f;
    const float inv_sw = (max_sc > 1e-12f) ? (1.0f / max_sc) : 0.0f;
    if (lane == 0u) s_w[wid] = sw;

    const uint32_t k4 = K >> 2u;
    for (uint32_t c = lane; c < k4; c += 32u) {
        const float mult = decode_ue8m0_f32(__ldg(&sr[c >> 3u])) * inv_sw;
        const uint32_t raw = reinterpret_cast<const uint32_t*>(wr)[c];
        const float2 p0 = pf_e4m3x2_to_f32x2(raw & 0xFFFFu);
        const float2 p1 = pf_e4m3x2_to_f32x2(raw >> 16u);
        reinterpret_cast<uint32_t*>(dst)[c] = pf_pack4_fp8(p0.x * mult, p0.y * mult, p1.x * mult, p1.y * mult);
    }
}

__global__ __launch_bounds__(256, 4) void k_fp8pf_dequant_fp4_micro(
    const uint32_t* __restrict__ w,
    const uint8_t*  __restrict__ sc,
    __nv_fp8_e4m3*  __restrict__ w_fp8,
    float*          __restrict__ s_w,
    uint32_t N_tile, uint32_t K, uint32_t is_nvfp4, float global_mult)
{
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= N_tile) return;

    const uint32_t gsh = is_nvfp4 ? 4u : 5u;
    const uint32_t gpr = K >> gsh;
    const uint32_t wpr = K >> 3u;
    const uint32_t* wr = w + static_cast<size_t>(wid) * wpr;
    const uint8_t*  sr = sc + static_cast<size_t>(wid) * gpr;
    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(wid) * K;

    float max_sc = 0.0f;
    for (uint32_t g = lane; g < gpr; g += 32u) {
        const uint8_t sb = __ldg(&sr[g]);
        const float sf = is_nvfp4 ? fp8_e4m3_to_f32(sb) : decode_ue8m0_f32(sb);
        max_sc = fmaxf(max_sc, fabsf(sf));
    }
    max_sc = pf_warp_max(max_sc) * 6.0f * fabsf(global_mult);
    const float sw     = (max_sc > 1e-12f) ? (max_sc * (1.0f / 448.0f)) : 1.0f;
    const float inv_sw = (max_sc > 1e-12f) ? ((448.0f * global_mult) / max_sc) : 0.0f;
    if (lane == 0u) s_w[wid] = sw;

    for (uint32_t wi = lane; wi < wpr; wi += 32u) {
        const uint32_t packed = __ldg(&wr[wi]);
        const uint8_t sb = __ldg(&sr[(wi * 8u) >> gsh]);
        const float sf = (is_nvfp4 ? fp8_e4m3_to_f32(sb) : decode_ue8m0_f32(sb)) * inv_sw;
        float fv[8];
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) fv[j] = decode_e2m1_f32((packed >> (j * 4u)) & 15u) * sf;
        uint2 out8;
        out8.x = pf_pack4_fp8(fv[0], fv[1], fv[2], fv[3]);
        out8.y = pf_pack4_fp8(fv[4], fv[5], fv[6], fv[7]);
        *reinterpret_cast<uint2*>(dst + static_cast<size_t>(wi) * 8u) = out8;
    }
}

__global__ __launch_bounds__(256, 4) void k_fp8pf_dequant_nf4(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const float*         __restrict__ lut16,
    __nv_fp8_e4m3*       __restrict__ w_fp8,
    float*               __restrict__ s_w,
    uint32_t N_tile, uint32_t K, uint32_t gs)
{
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= N_tile) return;

    const uint32_t gpr = K / gs;
    const uint32_t wpr = K >> 3u;
    const uint32_t* wr = w + static_cast<size_t>(wid) * wpr;
    const __nv_bfloat16* sr = sc + static_cast<size_t>(wid) * gpr;
    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(wid) * K;

    float max_sc = 0.0f;
    for (uint32_t g = lane; g < gpr; g += 32u) max_sc = fmaxf(max_sc, fabsf(__bfloat162float(__ldg(&sr[g]))));
    max_sc = pf_warp_max(max_sc);
    const float sw     = (max_sc > 1e-12f) ? (max_sc * (1.0f / 448.0f)) : 1.0f;
    const float inv_sw = (max_sc > 1e-12f) ? (448.0f / max_sc) : 0.0f;
    if (lane == 0u) s_w[wid] = sw;

    for (uint32_t wi = lane; wi < wpr; wi += 32u) {
        const uint32_t packed = __ldg(&wr[wi]);
        const float sf = __bfloat162float(__ldg(&sr[(wi * 8u) / gs])) * inv_sw;
        float fv[8];
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) fv[j] = __ldg(&lut16[(packed >> (j * 4u)) & 15u]) * sf;
        uint2 out8;
        out8.x = pf_pack4_fp8(fv[0], fv[1], fv[2], fv[3]);
        out8.y = pf_pack4_fp8(fv[4], fv[5], fv[6], fv[7]);
        *reinterpret_cast<uint2*>(dst + static_cast<size_t>(wi) * 8u) = out8;
    }
}

/* 3e. ALL Native GGUF Codecs (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, & GGUF_EXT) -> Row-FP8! */
__global__ __launch_bounds__(256, 3) void k_fp8pf_dequant_gguf(
    const uint8_t*   __restrict__ w_raw,
    const BeIqGrids* __restrict__ grids,
    __nv_fp8_e4m3*   __restrict__ w_fp8,
    float*           __restrict__ s_w,
    uint32_t N_tile, uint32_t K, uint32_t mat_kind, uint32_t ext_type, uint32_t ext_qk, uint32_t ext_bbytes)
{
    static constexpr int8_t kIq4Nl[16] = { -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113 };
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= N_tile) return;

    uint8_t* dst = reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(wid) * K;

    /* Helper decoding 1 element at column `col` (used in coalesced 4-elem vector chunks across 32 lanes!) */
    auto eval_col = [&](uint32_t col) -> float {
        if (mat_kind == MAT_GGUF_Q4_0) {
            const uint32_t bpr = K >> 5u, bi = col >> 5u, li = col & 31u;
            const EngGgufQ40* bk = reinterpret_cast<const EngGgufQ40*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d; __half dh = *reinterpret_cast<const __half*>(&du);
            uint8_t qb = bk->qs[li & 15u];
            int q = static_cast<int>((li < 16u) ? (qb & 15u) : (qb >> 4u)) - 8;
            return static_cast<float>(q) * __half2float(dh);
        }
        if (mat_kind == MAT_GGUF_Q4_1) {
            const uint32_t bpr = K >> 5u, bi = col >> 5u, li = col & 31u;
            const EngGgufQ41* bk = reinterpret_cast<const EngGgufQ41*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d, mu = bk->m;
            float sc = __half2float(*reinterpret_cast<const __half*>(&du));
            float mn = __half2float(*reinterpret_cast<const __half*>(&mu));
            uint8_t qb = bk->qs[li & 15u];
            uint32_t q = (li < 16u) ? (qb & 15u) : (qb >> 4u);
            return static_cast<float>(q) * sc + mn;
        }
        if (mat_kind == MAT_GGUF_Q5_0) {
            const uint32_t bpr = K >> 5u, bi = col >> 5u, li = col & 31u;
            const EngGgufQ50* bk = reinterpret_cast<const EngGgufQ50*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d; float sc = __half2float(*reinterpret_cast<const __half*>(&du));
            uint32_t qh = 0; memcpy(&qh, bk->qh, 4);
            uint8_t qb = bk->qs[li & 15u];
            uint32_t q = ((li < 16u) ? (qb & 15u) : (qb >> 4u)) | (((qh >> li) & 1u) << 4u);
            return static_cast<float>(static_cast<int>(q) - 16) * sc;
        }
        if (mat_kind == MAT_GGUF_Q5_1) {
            const uint32_t bpr = K >> 5u, bi = col >> 5u, li = col & 31u;
            const EngGgufQ51* bk = reinterpret_cast<const EngGgufQ51*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d, mu = bk->m;
            float sc = __half2float(*reinterpret_cast<const __half*>(&du));
            float mn = __half2float(*reinterpret_cast<const __half*>(&mu));
            uint32_t qh = 0; memcpy(&qh, bk->qh, 4);
            uint8_t qb = bk->qs[li & 15u];
            uint32_t q = ((li < 16u) ? (qb & 15u) : (qb >> 4u)) | (((qh >> li) & 1u) << 4u);
            return static_cast<float>(q) * sc + mn;
        }
        if (mat_kind == MAT_GGUF_Q8_0) {
            const uint32_t bpr = K >> 5u, bi = col >> 5u, li = col & 31u;
            const EngGgufQ80* bk = reinterpret_cast<const EngGgufQ80*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d;
            return static_cast<float>(bk->qs[li]) * __half2float(*reinterpret_cast<const __half*>(&du));
        }
        if (mat_kind == MAT_GGUF_IQ4_NL) {
            const uint32_t bpr = K >> 5u, bi = col >> 5u, li = col & 31u;
            const EngGgufIQ4NL* bk = reinterpret_cast<const EngGgufIQ4NL*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d;
            uint8_t qb = bk->qs[li & 15u];
            uint32_t q = (li < 16u) ? (qb & 15u) : (qb >> 4u);
            return static_cast<float>(kIq4Nl[q]) * __half2float(*reinterpret_cast<const __half*>(&du));
        }
        if (mat_kind == MAT_GGUF_Q2_K) {
            const uint32_t bpr = K >> 8u, bi = col >> 8u, rem = col & 255u;
            const EngGgufQ2K* bk = reinterpret_cast<const EngGgufQ2K*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d, dmu = bk->dmin;
            float d = __half2float(*reinterpret_cast<const __half*>(&du));
            float dmin = __half2float(*reinterpret_cast<const __half*>(&dmu));
            uint32_t g = rem >> 7u, s = (rem >> 5u) & 3u, l = rem & 31u;
            uint8_t scb = bk->scales[g * 8u + s * 2u + (l >> 4u)];
            uint32_t q = (bk->qs[g * 32u + l] >> (2u * s)) & 3u;
            return d * static_cast<float>(scb & 15u) * static_cast<float>(q) - dmin * static_cast<float>(scb >> 4u);
        }
        if (mat_kind == MAT_GGUF_Q3_K) {
            const uint32_t bpr = K >> 8u, bi = col >> 8u, rem = col & 255u;
            const EngGgufQ3K* bk = reinterpret_cast<const EngGgufQ3K*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d; float d = __half2float(*reinterpret_cast<const __half*>(&du));
            uint32_t g = rem >> 7u, s = (rem >> 5u) & 3u, l = rem & 31u;
            uint32_t is = g * 8u + s * 2u + (l >> 4u);
            uint32_t low4 = (is < 8u) ? (bk->scales[is] & 15u) : ((bk->scales[is - 8u] >> 4u) & 15u);
            uint32_t hi2  = (bk->scales[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
            int32_t sc = static_cast<int32_t>(low4 | (hi2 << 4u)) - 32;
            int32_t q  = static_cast<int32_t>(((bk->qs[g * 32u + l] >> (2u * s)) & 3u) | (((bk->hmask[l] >> (4u * g + s)) & 1u) << 2u)) - 4;
            return d * static_cast<float>(sc * q);
        }
        if (mat_kind == MAT_GGUF_Q4_K) {
            const uint32_t bpr = K >> 8u, bi = col >> 8u, rem = col & 255u;
            const EngGgufQ4K* bk = reinterpret_cast<const EngGgufQ4K*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d, dmu = bk->dmin;
            float d = __half2float(*reinterpret_cast<const __half*>(&du));
            float dmin = __half2float(*reinterpret_cast<const __half*>(&dmu));
            uint32_t grp = rem >> 6u, hi = (rem >> 5u) & 1u, l = rem & 31u;
            uint32_t is = grp * 2u + hi;
            uint8_t sc, mn;
            if (is < 4u) { sc = bk->scales[is] & 63u; mn = bk->scales[is + 4u] & 63u; }
            else {
                sc = (bk->scales[is + 4u] & 15u) | ((bk->scales[is - 4u] >> 6u) << 4u);
                mn = (bk->scales[is + 4u] >> 4u) | ((bk->scales[is] >> 6u) << 4u);
            }
            uint8_t qb = bk->qs[grp * 32u + l];
            uint32_t q = hi ? (qb >> 4u) : (qb & 15u);
            return d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
        }
        if (mat_kind == MAT_GGUF_Q5_K) {
            const uint32_t bpr = K >> 8u, bi = col >> 8u, rem = col & 255u;
            const EngGgufQ5K* bk = reinterpret_cast<const EngGgufQ5K*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d, dmu = bk->dmin;
            float d = __half2float(*reinterpret_cast<const __half*>(&du));
            float dmin = __half2float(*reinterpret_cast<const __half*>(&dmu));
            uint32_t grp = rem >> 6u, hi = (rem >> 5u) & 1u, l = rem & 31u;
            uint32_t is = grp * 2u + hi;
            uint8_t sc, mn;
            if (is < 4u) { sc = bk->scales[is] & 63u; mn = bk->scales[is + 4u] & 63u; }
            else {
                sc = (bk->scales[is + 4u] & 15u) | ((bk->scales[is - 4u] >> 6u) << 4u);
                mn = (bk->scales[is + 4u] >> 4u) | ((bk->scales[is] >> 6u) << 4u);
            }
            uint8_t qb = bk->qs[grp * 32u + l];
            uint32_t q = (hi ? (qb >> 4u) : (qb & 15u)) + (((bk->qh[l] >> is) & 1u) ? 16u : 0u);
            return d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
        }
        if (mat_kind == MAT_GGUF_Q6_K) {
            const uint32_t bpr = K >> 8u, bi = col >> 8u, rem = col & 255u;
            const EngGgufQ6K* bk = reinterpret_cast<const EngGgufQ6K*>(w_raw) + static_cast<size_t>(wid) * bpr + bi;
            uint16_t du = bk->d; float d = __half2float(*reinterpret_cast<const __half*>(&du));
            uint32_t h = rem >> 7u, sub = (rem >> 5u) & 3u, l = rem & 31u;
            const uint8_t* qlh = bk->ql + h * 64u;
            const uint8_t* qhh = bk->qh + h * 32u;
            const int8_t*  sch = bk->scales + h * 8u;
            uint8_t qlb = qlh[l + ((sub & 1u) ? 32u : 0u)];
            uint32_t lo4 = (sub >= 2u) ? (qlb >> 4u) : (qlb & 15u);
            uint32_t hi2 = (qhh[l] >> (2u * sub)) & 3u;
            int q = static_cast<int>(lo4 | (hi2 << 4u)) - 32;
            return d * static_cast<float>(sch[(l >> 4u) + sub * 2u]) * static_cast<float>(q);
        }
        /* MAT_GGUF_EXT */
        if (grids && ext_qk > 0u) {
            const uint32_t bpr = K / ext_qk, bi = col / ext_qk, li = col - bi * ext_qk;
            const uint8_t* blk = w_raw + (static_cast<size_t>(wid) * bpr + bi) * ext_bbytes;
            return be_dequant_gguf_ext_elem(ext_type, blk, li, grids);
        }
        return 0.0f;
    };

    float amax = 0.0f;
    for (uint32_t c = lane; c < K; c += 32u) amax = fmaxf(amax, fabsf(eval_col(c)));
    const float row_amax = pf_warp_max(amax);
    const float sw     = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_sw = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (lane == 0u) s_w[wid] = sw;

    const uint32_t k4 = K >> 2u;
    for (uint32_t c = lane; c < k4; c += 32u) {
        const uint32_t b = c * 4u;
        reinterpret_cast<uint32_t*>(dst)[c] = pf_pack4_fp8(
            eval_col(b) * inv_sw, eval_col(b + 1u) * inv_sw,
            eval_col(b + 2u) * inv_sw, eval_col(b + 3u) * inv_sw);
    }
}

/* ============================================================================
 * 4. Super-Megakernel Attention Pipeline:
 *    4a. 1-Kernel Fused QK-Norm + RoPE + FP8/BF16 KV Quantize & Scatter
 *    4b. Blackwell Tensor-Core Multi-Query Prefill FlashAttention (HD=64/128/256)
 *    4c. 0-ULP Multi-SM Shared-KV Split-KV Decode & SpecDec Verify SDPA
 * ============================================================================ */

/* Rows of different chats in one launch. */
struct PfAttnRows {
    uint32_t pos[16];
    uint32_t slot[16];
    float    theta[16];
};

/* 4a. Fuses SplitQGate + Q-RMSNorm + K-RMSNorm + RoPE(Q,K) + KV Cache Append (FP8 E4M3 or BF16)!
 *     Grid: dim3(num_q_heads + num_kv_heads, M), Block: 32 threads (1 warp per head-token!) */
__device__ __forceinline__ void mega_qknorm_rope_kv_append_block(
    uint32_t row_blk,
    float*               __restrict__ d_q,         /* [M, QH, HD] (or unused when fused_q_gate!=0 reads d_qgate) */
    const float*         __restrict__ d_qgate,     /* [M, QH, 2, HD] when fused_q_gate!=0 */
    float*               __restrict__ d_agate,     /* [M, QH, HD] written when fused_q_gate!=0 */
    const float*         __restrict__ d_k,         /* [M, KVH, HD] */
    const float*         __restrict__ d_v,         /* [M, KVH, HD] */
    __nv_bfloat16*       __restrict__ d_q_bf16,    /* [M, QH, HD] optional BF16 Q for TC FlashAttention */
    const float*         __restrict__ d_q_norm,    /* [HD] nullable */
    const float*         __restrict__ d_k_norm,    /* [HD] nullable */
    const float*         __restrict__ d_inv_freq,  /* [rdim/2] nullable */
    void*                __restrict__ k_cache,
    float*               __restrict__ k_scale,
    void*                __restrict__ v_cache,
    float*               __restrict__ v_scale,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t rope_dim,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t slot, uint32_t kv_mode,
    float rms_eps, uint32_t unit_offset, uint32_t apply_rope,
    float rope_theta, float rope_scale, float rope_mscale)
{
    const uint32_t h_idx = blockIdx.x;
    const uint32_t m     = row_blk;
    const uint32_t lane  = threadIdx.x;
    if (m >= M || h_idx >= num_q_heads + num_kv_heads || head_dim > 256u) return;

    const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const float w_add  = unit_offset ? 1.0f : 0.0f;
    const uint32_t half_r = rope_dim >> 1u;

    /* Each lane holds up to 8 elements (covers HD <= 256!) */
    float vals[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const uint32_t gph = head_dim >> 5u;

    if (h_idx < num_q_heads) {
        const uint32_t qh = h_idx;
        const size_t q_base = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
        if (d_qgate) {
            const size_t src_base = (static_cast<size_t>(m) * num_q_heads + qh) * (2u * head_dim);
            #pragma unroll
            for (uint32_t g = 0; g < 8u; ++g) {
                if (g < gph) {
                    const uint32_t d = g * 32u + lane;
                    vals[g] = d_qgate[src_base + d];
                    if (d_agate) d_agate[q_base + d] = d_qgate[src_base + head_dim + d];
                }
            }
        } else {
            #pragma unroll
            for (uint32_t g = 0; g < 8u; ++g) {
                if (g < gph) vals[g] = d_q[q_base + g * 32u + lane];
            }
        }

        if (d_q_norm) {
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t g = 0; g < 8u; ++g) if (g < gph) sq = fmaf(vals[g], vals[g], sq);
            const float inv = rsqrtf(pf_warp_sum(sq) / static_cast<float>(head_dim) + rms_eps);
            #pragma unroll
            for (uint32_t g = 0; g < 8u; ++g) {
                if (g < gph) vals[g] = vals[g] * inv * (d_q_norm[g * 32u + lane] + w_add);
            }
        }

        /* Write normalized Q to shared memory for arbitrary half-split RoPE pairing */
        __shared__ float s_vec[256];
        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) {
            if (g < gph) s_vec[g * 32u + lane] = vals[g];
        }
        __syncwarp();

        if (apply_rope && half_r > 0u) {
            const float log2_th = (rope_theta > 0.0f) ? log2f(rope_theta) : 0.0f;
            for (uint32_t i = lane; i < half_r; i += 32u) {
                const float inv_f = d_inv_freq
                    ? __ldg(&d_inv_freq[i])
                    : exp2f((-static_cast<float>(2u * i) / static_cast<float>(rope_dim)) * log2_th);
                const float ang = (static_cast<float>(pos) / rope_scale) * inv_f;
                float s, c;
                be_sincosf_zerostack(ang, &s, &c);
                c *= rope_mscale; s *= rope_mscale;
                const float x0 = s_vec[i];
                const float x1 = s_vec[i + half_r];
                s_vec[i]          = x0 * c - x1 * s;
                s_vec[i + half_r] = x1 * c + x0 * s;
            }
            __syncwarp();
        }

        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) {
            if (g < gph) {
                const uint32_t d = g * 32u + lane;
                const float qf = s_vec[d];
                d_q[q_base + d] = qf;
                if (d_q_bf16) d_q_bf16[q_base + d] = __float2bfloat16_rn(qf);
            }
        }
        return;
    }

    /* KV head: K-RMSNorm + K-RoPE + (K, V) Direct KV Cache Store! */
    const uint32_t kvh = h_idx - num_q_heads;
    const size_t kv_src = (static_cast<size_t>(m) * num_kv_heads + kvh) * head_dim;
    #pragma unroll
    for (uint32_t g = 0; g < 8u; ++g) {
        if (g < gph) vals[g] = d_k[kv_src + g * 32u + lane];
    }

    if (d_k_norm) {
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) if (g < gph) sq = fmaf(vals[g], vals[g], sq);
        const float inv = rsqrtf(pf_warp_sum(sq) / static_cast<float>(head_dim) + rms_eps);
        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) {
            if (g < gph) vals[g] = vals[g] * inv * (d_k_norm[g * 32u + lane] + w_add);
        }
    }

    __shared__ float s_kvec[256];
    #pragma unroll
    for (uint32_t g = 0; g < 8u; ++g) {
        if (g < gph) s_kvec[g * 32u + lane] = vals[g];
    }
    __syncwarp();

    if (apply_rope && half_r > 0u) {
        const float log2_th = (rope_theta > 0.0f) ? log2f(rope_theta) : 0.0f;
        for (uint32_t i = lane; i < half_r; i += 32u) {
            const float inv_f = d_inv_freq
                ? __ldg(&d_inv_freq[i])
                : exp2f((-static_cast<float>(2u * i) / static_cast<float>(rope_dim)) * log2_th);
            const float ang = (static_cast<float>(pos) / rope_scale) * inv_f;
            float s, c;
            be_sincosf_zerostack(ang, &s, &c);
            c *= rope_mscale; s *= rope_mscale;
            const float x0 = s_kvec[i];
            const float x1 = s_kvec[i + half_r];
            s_kvec[i]          = x0 * c - x1 * s;
            s_kvec[i + half_r] = x1 * c + x0 * s;
        }
        __syncwarp();
    }

    if (pos >= max_seq) return;
    const size_t dst_head = (static_cast<size_t>(slot) * max_seq + pos) * num_kv_heads + kvh;

    if (kv_mode == 0u) { /* BE_KV_FP8_DEFAULT */
        uint8_t* kc = reinterpret_cast<uint8_t*>(k_cache) + dst_head * head_dim;
        uint8_t* vc = reinterpret_cast<uint8_t*>(v_cache) + dst_head * head_dim;
        float*   ks = k_scale + dst_head * gph;
        float*   vs = v_scale + dst_head * gph;
        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) {
            if (g < gph) {
                const uint32_t d = g * 32u + lane;
                const float kv = s_kvec[d];
                const float kamax = pf_warp_max(fabsf(kv));
                const float ksc   = (kamax > 0.0f) ? (kamax * (1.0f / 448.0f)) : 1.0f;
                const float kinv  = (kamax > 0.0f) ? (448.0f / kamax) : 0.0f;
                kc[d] = pf_f32_to_e4m3_u8(kv * kinv);
                if (lane == 0u) ks[g] = ksc;

                const float vv = d_v[kv_src + d];
                const float vamax = pf_warp_max(fabsf(vv));
                const float vsc   = (vamax > 0.0f) ? (vamax * (1.0f / 448.0f)) : 1.0f;
                const float vinv  = (vamax > 0.0f) ? (448.0f / vamax) : 0.0f;
                vc[d] = pf_f32_to_e4m3_u8(vv * vinv);
                if (lane == 0u) vs[g] = vsc;
            }
        }
    } else if (kv_mode == 1u) { /* BE_KV_BF16 */
        __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(k_cache) + dst_head * head_dim;
        __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(v_cache) + dst_head * head_dim;
        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) {
            if (g < gph) {
                const uint32_t d = g * 32u + lane;
                kc[d] = __float2bfloat16_rn(s_kvec[d]);
                vc[d] = __float2bfloat16_rn(d_v[kv_src + d]);
            }
        }
    } else if (kv_mode == 2u) { /* BE_KV_TQ4 */
        uint32_t* kc = reinterpret_cast<uint32_t*>(k_cache) + dst_head * gph * 4u;
        uint32_t* vc = reinterpret_cast<uint32_t*>(v_cache) + dst_head * gph * 4u;
        float*    ks = k_scale + dst_head * gph;
        float*    vs = v_scale + dst_head * gph;
        const uint32_t sub = lane & 7u;
        auto pack_tq4 = [&](float raw, uint32_t* dst_w, float* dst_s) {
            float xr = warp_fwht32(raw, lane);
            float amax = pf_warp_max(fabsf(xr));
            float sc  = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
            float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int qi = __float2int_rn(fminf(fmaxf(xr * inv, -7.0f), 7.0f));
            uint32_t nib  = static_cast<uint32_t>(qi + 8) & 15u;
            uint32_t word = nib << (sub * 4u);
            word |= __shfl_xor_sync(0xffffffffu, word, 1);
            word |= __shfl_xor_sync(0xffffffffu, word, 2);
            word |= __shfl_xor_sync(0xffffffffu, word, 4);
            if (sub == 0u) dst_w[lane >> 3u] = word;
            if (lane == 0u) *dst_s = sc;
        };
        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) {
            if (g < gph) {
                const uint32_t d = g * 32u + lane;
                pack_tq4(s_kvec[d],        kc + g * 4u, ks + g);
                pack_tq4(d_v[kv_src + d],  vc + g * 4u, vs + g);
            }
        }
    }
}

__global__ __launch_bounds__(32, 8) void k_mega_qknorm_rope_kv_append(
    float*               __restrict__ d_q,         /* [M, QH, HD] (or unused when fused_q_gate!=0 reads d_qgate) */
    const float*         __restrict__ d_qgate,     /* [M, QH, 2, HD] when fused_q_gate!=0 */
    float*               __restrict__ d_agate,     /* [M, QH, HD] written when fused_q_gate!=0 */
    const float*         __restrict__ d_k,         /* [M, KVH, HD] */
    const float*         __restrict__ d_v,         /* [M, KVH, HD] */
    __nv_bfloat16*       __restrict__ d_q_bf16,    /* [M, QH, HD] optional BF16 Q for TC FlashAttention */
    const float*         __restrict__ d_q_norm,    /* [HD] nullable */
    const float*         __restrict__ d_k_norm,    /* [HD] nullable */
    const float*         __restrict__ d_inv_freq,  /* [rdim/2] nullable */
    void*                __restrict__ k_cache,
    float*               __restrict__ k_scale,
    void*                __restrict__ v_cache,
    float*               __restrict__ v_scale,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t rope_dim,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t slot, uint32_t kv_mode,
    float rms_eps, uint32_t unit_offset, uint32_t apply_rope,
    float rope_theta, float rope_scale, float rope_mscale)
{
    PfPdlGuard pdl_guard;
    mega_qknorm_rope_kv_append_block(
        blockIdx.y, d_q, d_qgate, d_agate, d_k, d_v, d_q_bf16, d_q_norm, d_k_norm, d_inv_freq, k_cache, k_scale, v_cache, v_scale, M, num_q_heads, num_kv_heads, head_dim, rope_dim, start_pos, d_start_pos, max_seq, slot, kv_mode, rms_eps, unit_offset, apply_rope, rope_theta, rope_scale, rope_mscale);
}

/* One launch for several chats: each row has its own position and slot, and the sums of a lone chat's row. */
__global__ __launch_bounds__(32, 8) void k_mega_qknorm_rope_kv_append_rows(
    float* __restrict__ d_q,
    const float* __restrict__ d_k,
    const float* __restrict__ d_v,
    const float* __restrict__ d_q_norm,
    const float* __restrict__ d_k_norm,
    const float* __restrict__ d_inv_freq,
    void* __restrict__ k_cache,
    float* __restrict__ k_scale,
    void* __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t max_seq,
    uint32_t kv_mode,
    float rms_eps,
    uint32_t unit_offset,
    uint32_t apply_rope,
    float rope_scale,
    float rope_mscale,
    uint32_t B, const __grid_constant__ PfAttnRows rows)
{
    PfPdlGuard pdl_guard;
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    mega_qknorm_rope_kv_append_block(
        0u, d_q + static_cast<size_t>(b) * num_q_heads * head_dim, nullptr, nullptr, d_k + static_cast<size_t>(b) * num_kv_heads * head_dim, d_v + static_cast<size_t>(b) * num_kv_heads * head_dim, nullptr, d_q_norm, d_k_norm, d_inv_freq, k_cache, k_scale, v_cache, v_scale, 1u, num_q_heads, num_kv_heads, head_dim, rope_dim, rows.pos[b], nullptr, max_seq, rows.slot[b], kv_mode, rms_eps, unit_offset, apply_rope, rows.theta[b], rope_scale, rope_mscale);
}

/* 4b. Blackwell BF16 Tensor Core Multi-Query Prefill FlashAttention (mma.sync.aligned.m16n8k16)
 *     Supports BOTH FP8_E4M3 KV (cooperative SMEM dequant -> 64x reuse!) & BF16 KV,
 *     HD in {64, 128, 256}, ANY GQA ratio, SWA window, softcap, and inline sigmoid(agate)! */
static __device__ __forceinline__ void pf_ldmatrix_x4(uint32_t (&r)[4], const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

static __device__ __forceinline__ void pf_ldmatrix_x4_trans(uint32_t (&r)[4], const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

static __device__ __forceinline__ void pf_mma_bf16_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

template <int HD_T, bool FP8_KV>
__global__ __launch_bounds__(128, (HD_T <= 128 ? 2 : 1)) void k_spark_tc_flash_prefill(
    const __nv_bfloat16* __restrict__ q,        /* [M, QH, HD_T] */
    const void*          __restrict__ k_cache,  /* FP8 uint8_t or BF16 [slot*max_seq + pos, KVH, HD_T] */
    const float*         __restrict__ k_scale,  /* [slot*max_seq + pos, KVH, HD_T/32] when FP8_KV */
    const void*          __restrict__ v_cache,
    const float*         __restrict__ v_scale,
    const float*         __restrict__ agate,    /* [M, QH, HD_T] F32 nullable */
    float*               __restrict__ out_f32,  /* [M, QH, HD_T] F32 */
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t start_pos, uint32_t max_seq, uint32_t slot,
    float attn_scale, float softcap, uint32_t window)
{
    /* Each CTA (128 threads = 4 warps) processes:
     *   - 16 query tokens [m_cta .. m_cta + 15]
     *   - Up to 4 Q-heads sharing the SAME KV head `kvh`!
     * Each warp `w` (0..3) computes 16 query tokens x 1 Q-head `qh = qh_base + w`
     * using `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`!
     * All 4 warps share the 32-key (or 16-key for HD=256) SMEM K/V tile -> 64x KV reuse! */
    constexpr int BKV    = (HD_T <= 128) ? 32 : 16;
    constexpr int K_STEPS = HD_T / 16;
    constexpr int N_PAIRS = HD_T / 16;
    constexpr int KP_CNT  = BKV / 16;
    constexpr int KN_CNT  = BKV / 8;
    /* Bank-free +8 BF16 padding (16 bytes) eliminates all ldmatrix bank conflicts for ANY HD_T! */
    constexpr int S_STRIDE = HD_T + 8;

    __shared__ __align__(16) __nv_bfloat16 s_k[BKV][S_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_v[BKV][S_STRIDE];

    const uint32_t m_cta   = (gridDim.x - 1u - blockIdx.x) * 16u; /* Reverse causal order kills tail wave! */
    const uint32_t hg_idx  = blockIdx.y;
    const uint32_t gqa     = num_q_heads / num_kv_heads;
    const uint32_t h_tiles = (gqa + 3u) >> 2u;
    const uint32_t kvh     = hg_idx / h_tiles;
    const uint32_t h_sub   = (hg_idx - kvh * h_tiles) * 4u;

    if (m_cta >= M || kvh >= num_kv_heads) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; /* 0..7 -> rows r0 = m_cta + g, r1 = m_cta + g + 8 */
    const int t    = lane & 3;  /* 0..3 */
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    const uint32_t qh_off   = h_sub + static_cast<uint32_t>(warp);
    const bool     valid_qh = (qh_off < gqa);
    const uint32_t qh       = kvh * gqa + (valid_qh ? qh_off : 0u);

    const uint32_t r0  = m_cta + static_cast<uint32_t>(g);
    const uint32_t r1  = r0 + 8u;
    const bool     vr0 = valid_qh && (r0 < M);
    const bool     vr1 = valid_qh && (r1 < M);

    const int q_pos0 = static_cast<int>(start_pos + r0);
    const int q_pos1 = static_cast<int>(start_pos + r1);
    const int k_hi0  = q_pos0 + 1;
    const int k_hi1  = q_pos1 + 1;
    const int k_lo0  = (window > 0u) ? max(0, k_hi0 - static_cast<int>(window)) : 0;
    const int k_lo1  = (window > 0u) ? max(0, k_hi1 - static_cast<int>(window)) : 0;

    const int cta_k_lo = (window > 0u) ? max(0, static_cast<int>(start_pos + m_cta) + 1 - static_cast<int>(window)) : 0;
    const int cta_k_hi = static_cast<int>(start_pos + min(M - 1u, m_cta + 15u)) + 1;

    const float q_mult = (softcap > 0.0f) ? 1.0f : attn_scale;

    /* Pre-load Q[16, HD_T] * q_mult into registers for HD_T <= 128; for HD_T == 256 stream per ks! */
    uint32_t q_reg[(HD_T <= 128) ? K_STEPS : 1][4];
    const __nv_bfloat16* qp0 = q + (static_cast<size_t>(vr0 ? r0 : 0u) * num_q_heads + qh) * HD_T;
    const __nv_bfloat16* qp1 = q + (static_cast<size_t>(vr1 ? r1 : 0u) * num_q_heads + qh) * HD_T;
    if constexpr (HD_T <= 128) {
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int c0 = ks * 16 + 2 * t;
            const int c1 = c0 + 8;
            q_reg[ks][0] = vr0 ? pf_pack_bf16_pair(__bfloat162float(qp0[c0]) * q_mult, __bfloat162float(qp0[c0 + 1]) * q_mult) : 0u;
            q_reg[ks][1] = vr1 ? pf_pack_bf16_pair(__bfloat162float(qp1[c0]) * q_mult, __bfloat162float(qp1[c0 + 1]) * q_mult) : 0u;
            q_reg[ks][2] = vr0 ? pf_pack_bf16_pair(__bfloat162float(qp0[c1]) * q_mult, __bfloat162float(qp0[c1 + 1]) * q_mult) : 0u;
            q_reg[ks][3] = vr1 ? pf_pack_bf16_pair(__bfloat162float(qp1[c1]) * q_mult, __bfloat162float(qp1[c1 + 1]) * q_mult) : 0u;
        }
    }

    float o[N_PAIRS * 2][4];
    #pragma unroll
    for (int nt = 0; nt < N_PAIRS * 2; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const size_t slot_off = static_cast<size_t>(slot) * max_seq;
    constexpr int CHUNKS8 = HD_T / 8;
    constexpr int GPH     = HD_T / 32;

    for (int kt0 = cta_k_lo; kt0 < cta_k_hi; kt0 += BKV) {
        const int t_cnt = min(BKV, cta_k_hi - kt0);

        /* Cooperative 128-thread load (+ FP8 dequant when FP8_KV) into bank-free s_k & s_v */
        for (int idx = tid; idx < BKV * CHUNKS8; idx += 128) {
            const int kr = idx / CHUNKS8;
            const int c8 = idx - kr * CHUNKS8;
            uint4 kv_u4 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv_u4 = make_uint4(0u, 0u, 0u, 0u);
            if (kr < t_cnt) {
                const uint32_t kp = static_cast<uint32_t>(kt0 + kr);
                if (kp < max_seq) {
                    const size_t kv_h = (slot_off + kp) * num_kv_heads + kvh;
                    if constexpr (FP8_KV) {
                        const uint2 kr8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(k_cache) + kv_h * HD_T)[c8];
                        const uint2 vr8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(v_cache) + kv_h * HD_T)[c8];
                        const float ksc = __ldg(&k_scale[kv_h * GPH + (c8 >> 2)]);
                        const float vsc = __ldg(&v_scale[kv_h * GPH + (c8 >> 2)]);
                        const float2 kf0 = pf_e4m3x2_to_f32x2(kr8.x & 0xFFFFu);
                        const float2 kf1 = pf_e4m3x2_to_f32x2(kr8.x >> 16u);
                        const float2 kf2 = pf_e4m3x2_to_f32x2(kr8.y & 0xFFFFu);
                        const float2 kf3 = pf_e4m3x2_to_f32x2(kr8.y >> 16u);
                        kv_u4.x = pf_pack_bf16_pair(kf0.x * ksc, kf0.y * ksc);
                        kv_u4.y = pf_pack_bf16_pair(kf1.x * ksc, kf1.y * ksc);
                        kv_u4.z = pf_pack_bf16_pair(kf2.x * ksc, kf2.y * ksc);
                        kv_u4.w = pf_pack_bf16_pair(kf3.x * ksc, kf3.y * ksc);

                        const float2 vf0 = pf_e4m3x2_to_f32x2(vr8.x & 0xFFFFu);
                        const float2 vf1 = pf_e4m3x2_to_f32x2(vr8.x >> 16u);
                        const float2 vf2 = pf_e4m3x2_to_f32x2(vr8.y & 0xFFFFu);
                        const float2 vf3 = pf_e4m3x2_to_f32x2(vr8.y >> 16u);
                        vv_u4.x = pf_pack_bf16_pair(vf0.x * vsc, vf0.y * vsc);
                        vv_u4.y = pf_pack_bf16_pair(vf1.x * vsc, vf1.y * vsc);
                        vv_u4.z = pf_pack_bf16_pair(vf2.x * vsc, vf2.y * vsc);
                        vv_u4.w = pf_pack_bf16_pair(vf3.x * vsc, vf3.y * vsc);
                    } else {
                        kv_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_cache) + kv_h * HD_T)[c8];
                        vv_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_cache) + kv_h * HD_T)[c8];
                    }
                }
            }
            *reinterpret_cast<uint4*>(&s_k[kr][c8 * 8]) = kv_u4;
            *reinterpret_cast<uint4*>(&s_v[kr][c8 * 8]) = vv_u4;
        }
        __syncthreads();

        const bool lane_active = (vr0 && kt0 < k_hi0 && kt0 + t_cnt > k_lo0) || (vr1 && kt0 < k_hi1 && kt0 + t_cnt > k_lo1);
        if (valid_qh && __any_sync(0xffffffffu, lane_active)) {
            float sc[KN_CNT][4];
            #pragma unroll
            for (int kn = 0; kn < KN_CNT; ++kn) {
                sc[kn][0] = 0.0f; sc[kn][1] = 0.0f; sc[kn][2] = 0.0f; sc[kn][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                uint32_t qa[4];
                if constexpr (HD_T <= 128) {
                    qa[0] = q_reg[ks][0]; qa[1] = q_reg[ks][1]; qa[2] = q_reg[ks][2]; qa[3] = q_reg[ks][3];
                } else {
                    const int c0 = ks * 16 + 2 * t;
                    const int c1 = c0 + 8;
                    qa[0] = vr0 ? pf_pack_bf16_pair(__bfloat162float(qp0[c0]) * q_mult, __bfloat162float(qp0[c0 + 1]) * q_mult) : 0u;
                    qa[1] = vr1 ? pf_pack_bf16_pair(__bfloat162float(qp1[c0]) * q_mult, __bfloat162float(qp1[c0 + 1]) * q_mult) : 0u;
                    qa[2] = vr0 ? pf_pack_bf16_pair(__bfloat162float(qp0[c1]) * q_mult, __bfloat162float(qp0[c1 + 1]) * q_mult) : 0u;
                    qa[3] = vr1 ? pf_pack_bf16_pair(__bfloat162float(qp1[c1]) * q_mult, __bfloat162float(qp1[c1 + 1]) * q_mult) : 0u;
                }
                #pragma unroll
                for (int kp = 0; kp < KP_CNT; ++kp) {
                    const int rc  = kp * 16 + (lmat >> 1) * 8 + lrow;
                    const int cc8 = ks * 2 + (lmat & 1);
                    uint32_t b[4];
                    pf_ldmatrix_x4(b, &s_k[rc][cc8 * 8]);
                    pf_mma_bf16_m16n8k16(sc[kp * 2 + 0], qa, b[0], b[1]);
                    pf_mma_bf16_m16n8k16(sc[kp * 2 + 1], qa, b[2], b[3]);
                }
            }

            if (softcap > 0.0f) {
                #pragma unroll
                for (int kn = 0; kn < KN_CNT; ++kn) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) sc[kn][j] = softcap * tanhf((sc[kn][j] * attn_scale) / softcap);
                }
            }

            float tm0 = -1e30f, tm1 = -1e30f;
            #pragma unroll
            for (int kn = 0; kn < KN_CNT; ++kn) {
                const int kp0 = kt0 + kn * 8 + 2 * t;
                const int kp1 = kp0 + 1;
                if (!vr0 || kp0 < k_lo0 || kp0 >= k_hi0) sc[kn][0] = -1e30f;
                if (!vr0 || kp1 < k_lo0 || kp1 >= k_hi0) sc[kn][1] = -1e30f;
                if (!vr1 || kp0 < k_lo1 || kp0 >= k_hi1) sc[kn][2] = -1e30f;
                if (!vr1 || kp1 < k_lo1 || kp1 >= k_hi1) sc[kn][3] = -1e30f;
                tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float nm0 = fmaxf(m0, tm0);
            const float nm1 = fmaxf(m1, tm1);
            const float al0 = (nm0 > -1e29f) ? expf(m0 - nm0) : 0.0f;
            const float al1 = (nm1 > -1e29f) ? expf(m1 - nm1) : 0.0f;

            #pragma unroll
            for (int nt = 0; nt < N_PAIRS * 2; ++nt) {
                o[nt][0] *= al0; o[nt][1] *= al0;
                o[nt][2] *= al1; o[nt][3] *= al1;
            }

            float tl0 = 0.0f, tl1 = 0.0f;
            uint32_t p_a[KP_CNT][4];
            #pragma unroll
            for (int kp = 0; kp < KP_CNT; ++kp) {
                const float p00 = (sc[kp * 2 + 0][0] > -1e29f) ? expf(sc[kp * 2 + 0][0] - nm0) : 0.0f;
                const float p01 = (sc[kp * 2 + 0][1] > -1e29f) ? expf(sc[kp * 2 + 0][1] - nm0) : 0.0f;
                const float p02 = (sc[kp * 2 + 0][2] > -1e29f) ? expf(sc[kp * 2 + 0][2] - nm1) : 0.0f;
                const float p03 = (sc[kp * 2 + 0][3] > -1e29f) ? expf(sc[kp * 2 + 0][3] - nm1) : 0.0f;
                const float p10 = (sc[kp * 2 + 1][0] > -1e29f) ? expf(sc[kp * 2 + 1][0] - nm0) : 0.0f;
                const float p11 = (sc[kp * 2 + 1][1] > -1e29f) ? expf(sc[kp * 2 + 1][1] - nm0) : 0.0f;
                const float p12 = (sc[kp * 2 + 1][2] > -1e29f) ? expf(sc[kp * 2 + 1][2] - nm1) : 0.0f;
                const float p13 = (sc[kp * 2 + 1][3] > -1e29f) ? expf(sc[kp * 2 + 1][3] - nm1) : 0.0f;
                tl0 += (p00 + p01) + (p10 + p11);
                tl1 += (p02 + p03) + (p12 + p13);
                p_a[kp][0] = pf_pack_bf16_pair(p00, p01);
                p_a[kp][1] = pf_pack_bf16_pair(p02, p03);
                p_a[kp][2] = pf_pack_bf16_pair(p10, p11);
                p_a[kp][3] = pf_pack_bf16_pair(p12, p13);
            }
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
            l0 = l0 * al0 + tl0;
            l1 = l1 * al1 + tl1;
            m0 = nm0;
            m1 = nm1;

            #pragma unroll
            for (int kp = 0; kp < KP_CNT; ++kp) {
                #pragma unroll
                for (int np = 0; np < N_PAIRS; ++np) {
                    const int rv  = kp * 16 + (lmat & 1) * 8 + lrow;
                    const int cv8 = np * 2 + (lmat >> 1);
                    uint32_t b[4];
                    pf_ldmatrix_x4_trans(b, &s_v[rv][cv8 * 8]);
                    pf_mma_bf16_m16n8k16(o[np * 2 + 0], p_a[kp], b[0], b[1]);
                    pf_mma_bf16_m16n8k16(o[np * 2 + 1], p_a[kp], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    if (!valid_qh) return;
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const size_t ob0 = (static_cast<size_t>(vr0 ? r0 : 0u) * num_q_heads + qh) * HD_T;
    const size_t ob1 = (static_cast<size_t>(vr1 ? r1 : 0u) * num_q_heads + qh) * HD_T;
    #pragma unroll
    for (int nt = 0; nt < N_PAIRS * 2; ++nt) {
        const int d0 = nt * 8 + 2 * t;
        if (vr0) {
            float v0 = o[nt][0] * inv0, v1 = o[nt][1] * inv0;
            if (agate) {
                v0 /= (1.0f + expf(-agate[ob0 + d0]));
                v1 /= (1.0f + expf(-agate[ob0 + d0 + 1]));
            }
            out_f32[ob0 + d0]     = v0;
            out_f32[ob0 + d0 + 1] = v1;
        }
        if (vr1) {
            float v2 = o[nt][2] * inv1, v3 = o[nt][3] * inv1;
            if (agate) {
                v2 /= (1.0f + expf(-agate[ob1 + d0]));
                v3 /= (1.0f + expf(-agate[ob1 + d0 + 1]));
            }
            out_f32[ob1 + d0]     = v2;
            out_f32[ob1 + d0 + 1] = v3;
        }
    }
}

/* 4a-bf16. 8-Warp/CTA All-BF16 Fused SplitQGate + QK-Norm + RoPE + FP8/BF16 KV Append (HD == 128)!
 *          Zero dead FP32 d_q write, 2x lighter BF16 Q/K/V/AGate, 4 CTAs/SM occupancy! */
__global__ __launch_bounds__(256, 4) void k_mega_qknorm_rope_kv_append_bf16_d128(
    __nv_bfloat16*       __restrict__ d_q,         /* [M, QH, 128] updated in-place */
    const __nv_bfloat16* __restrict__ d_qgate,     /* [M, QH, 2, 128] nullable */
    __nv_bfloat16*       __restrict__ d_agate,     /* [M, QH, 128] written when d_qgate!=nullptr */
    const __nv_bfloat16* __restrict__ d_k,         /* [M, KVH, 128] */
    const __nv_bfloat16* __restrict__ d_v,         /* [M, KVH, 128] */
    const float*         __restrict__ d_q_norm,    /* [128] nullable */
    const float*         __restrict__ d_k_norm,    /* [128] nullable */
    const float*         __restrict__ d_inv_freq,  /* [rdim/2] nullable */
    void*                __restrict__ k_cache,
    float*               __restrict__ k_scale,
    void*                __restrict__ v_cache,
    float*               __restrict__ v_scale,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t rope_dim,
    uint32_t start_pos, uint32_t max_seq, uint32_t slot, uint32_t kv_mode,
    float rms_eps, uint32_t unit_offset, uint32_t apply_rope,
    float rope_theta, float rope_scale, float rope_mscale)
{
    PfPdlGuard pdl_guard;
    const uint32_t tot_h = num_q_heads + num_kv_heads;
    const uint32_t wid   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t warp  = threadIdx.x >> 5u;
    if (wid >= M * tot_h) return;

    const uint32_t m     = wid / tot_h;
    const uint32_t h_idx = wid - m * tot_h;
    const uint32_t pos   = start_pos + m;
    const float    w_add = unit_offset ? 1.0f : 0.0f;
    const uint32_t half_r = rope_dim >> 1u;

    __shared__ float s_vec[8][132];
    float* sv = s_vec[warp];

    if (h_idx < num_q_heads) {
        const size_t q_base = (static_cast<size_t>(m) * num_q_heads + h_idx) * 128u;
        float vals[4];
        if (d_qgate) {
            const size_t src_base = (static_cast<size_t>(m) * num_q_heads + h_idx) * 256u;
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t d = g * 32u + lane;
                vals[g] = __bfloat162float(d_qgate[src_base + d]);
                if (d_agate) d_agate[q_base + d] = d_qgate[src_base + 128u + d];
            }
        } else {
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) vals[g] = __bfloat162float(d_q[q_base + g * 32u + lane]);
        }
        if (d_q_norm) {
            float sq = fmaf(vals[0], vals[0], fmaf(vals[1], vals[1], fmaf(vals[2], vals[2], vals[3] * vals[3])));
            const float inv = rsqrtf(pf_warp_sum(sq) * (1.0f / 128.0f) + rms_eps);
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) vals[g] = vals[g] * inv * (__ldg(&d_q_norm[g * 32u + lane]) + w_add);
        }
        if (apply_rope && half_r > 0u) {
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) sv[g * 32u + lane] = vals[g];
            __syncwarp();
            const float log2_th = (!d_inv_freq && rope_theta > 0.0f) ? log2f(rope_theta) : 0.0f;
            for (uint32_t i = lane; i < half_r; i += 32u) {
                const float inv_f = d_inv_freq
                    ? __ldg(&d_inv_freq[i])
                    : exp2f((-static_cast<float>(2u * i) / static_cast<float>(rope_dim)) * log2_th);
                const float ang = (static_cast<float>(pos) / rope_scale) * inv_f;
                float s, c;
                be_sincosf_zerostack(ang, &s, &c);
                c *= rope_mscale; s *= rope_mscale;
                const float x0 = sv[i], x1 = sv[i + half_r];
                sv[i]          = x0 * c - x1 * s;
                sv[i + half_r] = x1 * c + x0 * s;
            }
            __syncwarp();
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) d_q[q_base + g * 32u + lane] = __float2bfloat16_rn(sv[g * 32u + lane]);
        } else {
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) d_q[q_base + g * 32u + lane] = __float2bfloat16_rn(vals[g]);
        }
        return;
    }

    const uint32_t kvh = h_idx - num_q_heads;
    const size_t kv_src = (static_cast<size_t>(m) * num_kv_heads + kvh) * 128u;
    float vals[4];
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) vals[g] = __bfloat162float(d_k[kv_src + g * 32u + lane]);
    if (d_k_norm) {
        float sq = fmaf(vals[0], vals[0], fmaf(vals[1], vals[1], fmaf(vals[2], vals[2], vals[3] * vals[3])));
        const float inv = rsqrtf(pf_warp_sum(sq) * (1.0f / 128.0f) + rms_eps);
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) vals[g] = vals[g] * inv * (__ldg(&d_k_norm[g * 32u + lane]) + w_add);
    }
    if (apply_rope && half_r > 0u) {
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) sv[g * 32u + lane] = vals[g];
        __syncwarp();
        const float log2_th = (!d_inv_freq && rope_theta > 0.0f) ? log2f(rope_theta) : 0.0f;
        for (uint32_t i = lane; i < half_r; i += 32u) {
            const float inv_f = d_inv_freq
                ? __ldg(&d_inv_freq[i])
                : exp2f((-static_cast<float>(2u * i) / static_cast<float>(rope_dim)) * log2_th);
            const float ang = (static_cast<float>(pos) / rope_scale) * inv_f;
            float s, c;
            be_sincosf_zerostack(ang, &s, &c);
            c *= rope_mscale; s *= rope_mscale;
            const float x0 = sv[i], x1 = sv[i + half_r];
            sv[i]          = x0 * c - x1 * s;
            sv[i + half_r] = x1 * c + x0 * s;
        }
        __syncwarp();
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) vals[g] = sv[g * 32u + lane];
    }

    if (pos >= max_seq) return;
    const size_t dst_head = (static_cast<size_t>(slot) * max_seq + pos) * num_kv_heads + kvh;
    if (kv_mode == 0u) {
        uint8_t* kc = reinterpret_cast<uint8_t*>(k_cache) + dst_head * 128u;
        uint8_t* vc = reinterpret_cast<uint8_t*>(v_cache) + dst_head * 128u;
        float*   ks = k_scale + dst_head * 4u;
        float*   vs = v_scale + dst_head * 4u;
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t d = g * 32u + lane;
            const float kv = vals[g];
            const float kamax = pf_warp_max(fabsf(kv));
            const float ksc   = (kamax > 0.0f) ? (kamax * (1.0f / 448.0f)) : 1.0f;
            const float kinv  = (kamax > 0.0f) ? (448.0f / kamax) : 0.0f;
            kc[d] = pf_f32_to_e4m3_u8(kv * kinv);
            if (lane == 0u) ks[g] = ksc;

            const float vv = __bfloat162float(d_v[kv_src + d]);
            const float vamax = pf_warp_max(fabsf(vv));
            const float vsc   = (vamax > 0.0f) ? (vamax * (1.0f / 448.0f)) : 1.0f;
            const float vinv  = (vamax > 0.0f) ? (448.0f / vamax) : 0.0f;
            vc[d] = pf_f32_to_e4m3_u8(vv * vinv);
            if (lane == 0u) vs[g] = vsc;
        }
    } else if (kv_mode == 1u) {
        __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(k_cache) + dst_head * 128u;
        __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(v_cache) + dst_head * 128u;
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t d = g * 32u + lane;
            kc[d] = __float2bfloat16_rn(vals[g]);
            vc[d] = d_v[kv_src + d];
        }
    }
}

/* 4a-fused. 8-Warp/CTA Fused QKV[+AGate] Rescale + Split + QK-Norm + RoPE + FP8/BF16 KV Append (HD == 128)!
 *           Consumes ONE concatenated FP8 GEMM output c_qkva [M_pad, N_tot] directly (zero d_k/d_v DRAM write,
 *           zero k_fp8pf_rescale_to_bf16 launches, single-exit PDL, 4 CTAs/SM occupancy!). */
__global__ __launch_bounds__(256, 4) void k_mega_qkv_split_qknorm_rope_kv_append_bf16_d128(
    const __nv_bfloat16* __restrict__ c_qkva,      /* [M_pad, N_tot] */
    const float*         __restrict__ s_x,         /* [M_pad] */
    const float*         __restrict__ s_w,         /* [N_tot] */
    const float*         __restrict__ q_bias,      /* [N_q] nullable */
    const float*         __restrict__ k_bias,      /* [N_k] nullable */
    const float*         __restrict__ v_bias,      /* [N_v] nullable */
    const float*         __restrict__ ag_bias,     /* [N_ag] nullable */
    __nv_bfloat16*       __restrict__ d_q_out,     /* [M, QH, 128] */
    __nv_bfloat16*       __restrict__ d_ag_out,    /* [M, QH, 128] nullable */
    const float*         __restrict__ d_q_norm,    /* [128] nullable */
    const float*         __restrict__ d_k_norm,    /* [128] nullable */
    const float*         __restrict__ d_inv_freq,  /* [rdim/2] nullable */
    void*                __restrict__ k_cache,
    float*               __restrict__ k_scale,
    void*                __restrict__ v_cache,
    float*               __restrict__ v_scale,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t rope_dim,
    uint32_t N_q, uint32_t N_k, uint32_t N_v, uint32_t N_tot,
    uint32_t fused_q_gate, uint32_t has_sep_agate,
    uint32_t start_pos, uint32_t max_seq, uint32_t slot, uint32_t kv_mode,
    float rms_eps, uint32_t unit_offset, uint32_t apply_rope,
    float rope_theta, float rope_scale, float rope_mscale)
{
    BE_PDL_ENTRY();
    __shared__ float s_vec[8][132];
    const uint32_t tot_h = num_q_heads + num_kv_heads;
    const uint32_t wid   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t warp  = threadIdx.x >> 5u;

    if (wid < M * tot_h) {
        const uint32_t m      = wid / tot_h;
        const uint32_t h_idx  = wid - m * tot_h;
        const uint32_t pos    = start_pos + m;
        const float    sx     = __ldg(&s_x[m]);
        const float    w_add  = unit_offset ? 1.0f : 0.0f;
        const uint32_t half_r = rope_dim >> 1u;
        const __nv_bfloat16* c_row = c_qkva + static_cast<size_t>(m) * N_tot;
        float* sv = s_vec[warp];

        if (h_idx < num_q_heads) {
            const size_t q_base = (static_cast<size_t>(m) * num_q_heads + h_idx) * 128u;
            float vals[4];
            if (fused_q_gate != 0u) {
                const uint32_t col0 = h_idx * 256u;
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t d = g * 32u + lane;
                    const uint32_t cq = col0 + d;
                    float qv = __bfloat162float(c_row[cq]) * sx * __ldg(&s_w[cq]);
                    if (q_bias) qv += __ldg(&q_bias[cq]);
                    vals[g] = qv;
                    if (d_ag_out) {
                        const uint32_t ca = col0 + 128u + d;
                        float av = __bfloat162float(c_row[ca]) * sx * __ldg(&s_w[ca]);
                        if (q_bias) av += __ldg(&q_bias[ca]);
                        d_ag_out[q_base + d] = __float2bfloat16_rn(av);
                    }
                }
            } else {
                const uint32_t col0 = h_idx * 128u;
                const uint32_t ag_off = N_q + N_k + N_v;
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t d = g * 32u + lane;
                    const uint32_t cq = col0 + d;
                    float qv = __bfloat162float(c_row[cq]) * sx * __ldg(&s_w[cq]);
                    if (q_bias) qv += __ldg(&q_bias[cq]);
                    vals[g] = qv;
                    if (has_sep_agate != 0u && d_ag_out) {
                        const uint32_t ca = ag_off + col0 + d;
                        float av = __bfloat162float(c_row[ca]) * sx * __ldg(&s_w[ca]);
                        if (ag_bias) av += __ldg(&ag_bias[col0 + d]);
                        d_ag_out[q_base + d] = __float2bfloat16_rn(av);
                    }
                }
            }
            if (d_q_norm) {
                const float sq = fmaf(vals[0], vals[0], fmaf(vals[1], vals[1], fmaf(vals[2], vals[2], vals[3] * vals[3])));
                const float inv = rsqrtf(pf_warp_sum(sq) * (1.0f / 128.0f) + rms_eps);
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) vals[g] = vals[g] * inv * (__ldg(&d_q_norm[g * 32u + lane]) + w_add);
            }
            if (apply_rope && half_r > 0u) {
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) sv[g * 32u + lane] = vals[g];
                __syncwarp();
                const float log2_th = (!d_inv_freq && rope_theta > 0.0f) ? log2f(rope_theta) : 0.0f;
                for (uint32_t i = lane; i < half_r; i += 32u) {
                    const float inv_f = d_inv_freq
                        ? __ldg(&d_inv_freq[i])
                        : exp2f((-static_cast<float>(2u * i) / static_cast<float>(rope_dim)) * log2_th);
                    const float ang = (static_cast<float>(pos) / rope_scale) * inv_f;
                    float s, c;
                    be_sincosf_zerostack(ang, &s, &c);
                    c *= rope_mscale; s *= rope_mscale;
                    const float x0 = sv[i], x1 = sv[i + half_r];
                    sv[i]          = x0 * c - x1 * s;
                    sv[i + half_r] = x1 * c + x0 * s;
                }
                __syncwarp();
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) d_q_out[q_base + g * 32u + lane] = __float2bfloat16_rn(sv[g * 32u + lane]);
            } else {
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) d_q_out[q_base + g * 32u + lane] = __float2bfloat16_rn(vals[g]);
            }
        } else {
            const uint32_t kvh    = h_idx - num_q_heads;
            const uint32_t k_col0 = N_q + kvh * 128u;
            const uint32_t v_col0 = N_q + N_k + kvh * 128u;
            float vals[4];
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t d = g * 32u + lane;
                const uint32_t ck = k_col0 + d;
                float kv = __bfloat162float(c_row[ck]) * sx * __ldg(&s_w[ck]);
                if (k_bias) kv += __ldg(&k_bias[kvh * 128u + d]);
                vals[g] = kv;
            }
            if (d_k_norm) {
                const float sq = fmaf(vals[0], vals[0], fmaf(vals[1], vals[1], fmaf(vals[2], vals[2], vals[3] * vals[3])));
                const float inv = rsqrtf(pf_warp_sum(sq) * (1.0f / 128.0f) + rms_eps);
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) vals[g] = vals[g] * inv * (__ldg(&d_k_norm[g * 32u + lane]) + w_add);
            }
            if (apply_rope && half_r > 0u) {
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) sv[g * 32u + lane] = vals[g];
                __syncwarp();
                const float log2_th = (!d_inv_freq && rope_theta > 0.0f) ? log2f(rope_theta) : 0.0f;
                for (uint32_t i = lane; i < half_r; i += 32u) {
                    const float inv_f = d_inv_freq
                        ? __ldg(&d_inv_freq[i])
                        : exp2f((-static_cast<float>(2u * i) / static_cast<float>(rope_dim)) * log2_th);
                    const float ang = (static_cast<float>(pos) / rope_scale) * inv_f;
                    float s, c;
                    be_sincosf_zerostack(ang, &s, &c);
                    c *= rope_mscale; s *= rope_mscale;
                    const float x0 = sv[i], x1 = sv[i + half_r];
                    sv[i]          = x0 * c - x1 * s;
                    sv[i + half_r] = x1 * c + x0 * s;
                }
                __syncwarp();
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) vals[g] = sv[g * 32u + lane];
            }
            if (pos < max_seq) {
                const size_t dst_head = (static_cast<size_t>(slot) * max_seq + pos) * num_kv_heads + kvh;
                if (kv_mode == 0u) {
                    uint8_t* kc = reinterpret_cast<uint8_t*>(k_cache) + dst_head * 128u;
                    uint8_t* vc = reinterpret_cast<uint8_t*>(v_cache) + dst_head * 128u;
                    float*   ks = k_scale + dst_head * 4u;
                    float*   vs = v_scale + dst_head * 4u;
                    #pragma unroll
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        const uint32_t d = g * 32u + lane;
                        const float kv = vals[g];
                        const float kamax = pf_warp_max(fabsf(kv));
                        const float ksc   = (kamax > 0.0f) ? (kamax * (1.0f / 448.0f)) : 1.0f;
                        const float kinv  = (kamax > 0.0f) ? (448.0f / kamax) : 0.0f;
                        kc[d] = pf_f32_to_e4m3_u8(kv * kinv);
                        if (lane == 0u) ks[g] = ksc;

                        const uint32_t cv = v_col0 + d;
                        float vv = __bfloat162float(c_row[cv]) * sx * __ldg(&s_w[cv]);
                        if (v_bias) vv += __ldg(&v_bias[kvh * 128u + d]);
                        const float vamax = pf_warp_max(fabsf(vv));
                        const float vsc   = (vamax > 0.0f) ? (vamax * (1.0f / 448.0f)) : 1.0f;
                        const float vinv  = (vamax > 0.0f) ? (448.0f / vamax) : 0.0f;
                        vc[d] = pf_f32_to_e4m3_u8(vv * vinv);
                        if (lane == 0u) vs[g] = vsc;
                    }
                } else if (kv_mode == 1u) {
                    __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(k_cache) + dst_head * 128u;
                    __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(v_cache) + dst_head * 128u;
                    #pragma unroll
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        const uint32_t d = g * 32u + lane;
                        const uint32_t cv = v_col0 + d;
                        float vv = __bfloat162float(c_row[cv]) * sx * __ldg(&s_w[cv]);
                        if (v_bias) vv += __ldg(&v_bias[kvh * 128u + d]);
                        kc[d] = __float2bfloat16_rn(vals[g]);
                        vc[d] = __float2bfloat16_rn(vv);
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* 4b-2. 2-CTA/SM XOR-Swizzled GQA-16 / GQA-8 Blackwell BF16 Tensor Core Prefill FlashAttention (HD == 128)!
 *       - __launch_bounds__(128, 2): 4 warps/CTA x 2 resident CTAs/SM hides 100% of KV load & barrier latency!
 *       - XOR-swizzled 16 KiB SMEM (`s_k[32][128] + s_v[32][128]`) = 0.0% bank conflicts!
 *       - OUT_MODE: 0 = FP32 out, 1 = BF16 out (2x lighter!), 2 = Direct Row-FP8 (+ d_sx) when kv_heads == 1! */
static __device__ __forceinline__ uint32_t pf_swz128(uint32_t row, uint32_t c8) {
    return (c8 ^ (row & 7u)) << 3u;
}

static __device__ __forceinline__ uint32_t pf_pack2_fp8_lo16(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t lo;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(lo) : "f"(a), "f"(b));
    return lo;
#else
    return static_cast<uint32_t>(pf_f32_to_e4m3_u8(a)) | (static_cast<uint32_t>(pf_f32_to_e4m3_u8(b)) << 8);
#endif
}

template <int GQA_PACK, bool FP8_KV, bool AGATE_BF16, int OUT_MODE>
__global__ __launch_bounds__(256, 2) void k_gqa_tc_flash_prefill_d128(
    const __nv_bfloat16* __restrict__ q,        /* [M, QH, 128] */
    const void*          __restrict__ k_cache,
    const float*         __restrict__ k_scale,
    const void*          __restrict__ v_cache,
    const float*         __restrict__ v_scale,
    const void*          __restrict__ agate_raw,/* [M, QH, 128] F32 or BF16 nullable */
    void*                __restrict__ out_raw,  /* [M, QH, 128] F32 / BF16 / FP8 E4M3 */
    float*               __restrict__ out_sx,   /* [M] when OUT_MODE == 2 */
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t start_pos, uint32_t max_seq, uint32_t slot,
    float attn_scale, float softcap, uint32_t window)
{
    BE_PDL_ENTRY();
    constexpr int HD_T = 128;
    constexpr int BKV = 32;
    constexpr int K_STEPS = 8;
    constexpr int N_PAIRS = 8;
    constexpr int KP_CNT = 2;
    constexpr int KN_CNT = 4;
    constexpr int CTA_WARPS    = 8;
    constexpr int TOK_PER_WARP = (GQA_PACK == 16) ? 1 : 2;
    constexpr int TOK_PER_CTA  = CTA_WARPS * TOK_PER_WARP;
    constexpr float kLog2E     = 1.4426950408889634f;

    /* 40 KiB SMEM (+1 KiB driver = 41 KiB x 2 = 82 KiB <= 99 KiB GB10 SMEM!) -> 2 CTAs/SM = 16/48 warps/SM
     * and 2x fewer K/V global loads & FP8->BF16 dequants vs 4-warp CTAs, <= 128 regs & 0 spills! */
    __shared__ __align__(16) __nv_bfloat16 s_q[CTA_WARPS][16][128]; /* 32,768 B: per-warp scaled Q (XOR-swizzled) */
    __shared__ __align__(16) __nv_bfloat16 s_kv[BKV][128];          /*  8,192 B: shared K then V tile (XOR-swizzled) */

    const uint32_t m_cta   = (gridDim.x - 1u - blockIdx.x) * static_cast<uint32_t>(TOK_PER_CTA);
    const uint32_t hg_idx  = blockIdx.y;
    const uint32_t gqa     = num_q_heads / num_kv_heads;
    const uint32_t h_tiles = gqa / static_cast<uint32_t>(GQA_PACK);
    const uint32_t kvh     = hg_idx / h_tiles;
    const uint32_t h_sub   = (hg_idx - kvh * h_tiles) * static_cast<uint32_t>(GQA_PACK);
    if (m_cta < M && kvh < num_kv_heads) {

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint32_t r0 = m_cta + static_cast<uint32_t>(warp * TOK_PER_WARP);
    const uint32_t r1 = (GQA_PACK == 16) ? r0 : (r0 + 1u);
    const bool vr0 = (r0 < M);
    const bool vr1 = (r1 < M);

    /* Load & prescale Q into XOR-swizzled s_q[warp][16][128] once (frees 32 regs for 2x occupancy!). */
    {
        const float q_mult = (softcap > 0.0f) ? 1.0f : (attn_scale * kLog2E);
        #pragma unroll 1
        for (int idx = lane; idx < 256; idx += 32) {
            const uint32_t qr   = static_cast<uint32_t>(idx >> 4);
            const uint32_t c8   = static_cast<uint32_t>(idx & 15);
            const bool     hi   = (qr >= 8u);
            const bool     vrow = hi ? vr1 : vr0;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (vrow) {
                const uint32_t tok = hi ? r1 : r0;
                const uint32_t qh  = kvh * gqa + h_sub + ((GQA_PACK == 16) ? qr : (qr & 7u));
                const uint4 raw = __ldg(&reinterpret_cast<const uint4*>(
                    q + (static_cast<size_t>(tok) * num_q_heads + qh) * HD_T)[c8]);
                auto scale_pair = [&](uint32_t u) -> uint32_t {
                    const float a = __uint_as_float((u & 0xFFFFu) << 16u);
                    const float b = __uint_as_float(u & 0xFFFF0000u);
                    return pf_pack_bf16_pair(a * q_mult, b * q_mult);
                };
                qv.x = scale_pair(raw.x);
                qv.y = scale_pair(raw.y);
                qv.z = scale_pair(raw.z);
                qv.w = scale_pair(raw.w);
            }
            *reinterpret_cast<uint4*>(&s_q[warp][qr][pf_swz128(qr, c8)]) = qv;
        }
        __syncwarp();
    }

    const int k_hi0    = static_cast<int>(start_pos + r0) + 1;
    const int k_hi1    = static_cast<int>(start_pos + r1) + 1;
    const int k_lo0    = (window > 0u) ? max(0, k_hi0 - static_cast<int>(window)) : 0;
    const int k_lo1    = (window > 0u) ? max(0, k_hi1 - static_cast<int>(window)) : 0;
    const int cta_k_lo = (window > 0u) ? max(0, static_cast<int>(start_pos + m_cta) + 1 - static_cast<int>(window)) : 0;
    const int cta_k_hi = static_cast<int>(start_pos + min(M - 1u, m_cta + static_cast<uint32_t>(TOK_PER_CTA - 1))) + 1;

    float o[N_PAIRS * 2][4];
    #pragma unroll
    for (int nt = 0; nt < N_PAIRS * 2; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const size_t slot_off = static_cast<size_t>(slot) * max_seq;
    constexpr int GPH     = 4;

    auto load_kv_tile = [&](const void* cache, const float* scale_p, int kt0, int t_cnt) {
        #pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const uint32_t idx = static_cast<uint32_t>(tid + iter * 256);
            const uint32_t kr  = idx >> 4u;
            const uint32_t c8  = idx & 15u;
            uint4 u4 = make_uint4(0u, 0u, 0u, 0u);
            if (static_cast<int>(kr) < t_cnt) {
                const uint32_t kp = static_cast<uint32_t>(kt0) + kr;
                if (kp < max_seq) {
                    const size_t kv_h = (slot_off + kp) * num_kv_heads + kvh;
                    if constexpr (FP8_KV) {
                        const uint2 r8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(cache) + kv_h * HD_T)[c8];
                        const float sc = __ldg(&scale_p[kv_h * GPH + (c8 >> 2u)]);
                        const float2 f0 = pf_e4m3x2_to_f32x2(r8.x & 0xFFFFu);
                        const float2 f1 = pf_e4m3x2_to_f32x2(r8.x >> 16u);
                        const float2 f2 = pf_e4m3x2_to_f32x2(r8.y & 0xFFFFu);
                        const float2 f3 = pf_e4m3x2_to_f32x2(r8.y >> 16u);
                        u4.x = pf_pack_bf16_pair(f0.x * sc, f0.y * sc);
                        u4.y = pf_pack_bf16_pair(f1.x * sc, f1.y * sc);
                        u4.z = pf_pack_bf16_pair(f2.x * sc, f2.y * sc);
                        u4.w = pf_pack_bf16_pair(f3.x * sc, f3.y * sc);
                    } else {
                        u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(cache) + kv_h * HD_T)[c8];
                    }
                }
            }
            *reinterpret_cast<uint4*>(&s_kv[kr][pf_swz128(kr, c8)]) = u4;
        }
    };

    for (int kt0 = cta_k_lo; kt0 < cta_k_hi; kt0 += BKV) {
        const int t_cnt = min(BKV, cta_k_hi - kt0);

        /* Phase 1: Load K tile -> s_kv[32][128], compute Q@K^T + online softmax -> p_a[2][4] */
        load_kv_tile(k_cache, k_scale, kt0, t_cnt);
        __syncthreads();

        const bool warp_active = (vr0 && kt0 < k_hi0 && kt0 + t_cnt > k_lo0) || (vr1 && kt0 < k_hi1 && kt0 + t_cnt > k_lo1);
        uint32_t p_a[KP_CNT][4];
        if (warp_active) {
            const int t    = lane & 3;
            const int lrow = lane & 7;
            const int lmat = lane >> 3;
            float sc[KN_CNT][4];
            #pragma unroll
            for (int kn = 0; kn < KN_CNT; ++kn) {
                sc[kn][0] = 0.0f; sc[kn][1] = 0.0f; sc[kn][2] = 0.0f; sc[kn][3] = 0.0f;
            }
            #pragma unroll 1
            for (int ks = 0; ks < K_STEPS; ++ks) {
                uint32_t qa[4];
                const uint32_t aq_row = static_cast<uint32_t>(lane & 15);
                const uint32_t aq_c8  = static_cast<uint32_t>(ks * 2 + (lane >> 4));
                pf_ldmatrix_x4(qa, &s_q[warp][aq_row][pf_swz128(aq_row, aq_c8)]);
                #pragma unroll
                for (int kp = 0; kp < KP_CNT; ++kp) {
                    const uint32_t rc  = static_cast<uint32_t>(kp * 16 + (lmat >> 1) * 8 + lrow);
                    const uint32_t cc8 = static_cast<uint32_t>(ks * 2 + (lmat & 1));
                    uint32_t b[4];
                    pf_ldmatrix_x4(b, &s_kv[rc][pf_swz128(rc, cc8)]);
                    pf_mma_bf16_m16n8k16(sc[kp * 2 + 0], qa, b[0], b[1]);
                    pf_mma_bf16_m16n8k16(sc[kp * 2 + 1], qa, b[2], b[3]);
                }
            }

            if (softcap > 0.0f) {
                const float sc_inv = attn_scale / softcap;
                const float sc_l2  = softcap * kLog2E;
                #pragma unroll
                for (int kn = 0; kn < KN_CNT; ++kn) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) sc[kn][j] = sc_l2 * tanhf(sc[kn][j] * sc_inv);
                }
            }

            const bool full_interior = vr0 && vr1 && (kt0 >= k_lo0) && (kt0 >= k_lo1) && (kt0 + BKV <= k_hi0) && (kt0 + BKV <= k_hi1);
            float tm0 = -1e30f, tm1 = -1e30f;
            if (full_interior) {
                #pragma unroll
                for (int kn = 0; kn < KN_CNT; ++kn) {
                    tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
                }
            } else {
                #pragma unroll
                for (int kn = 0; kn < KN_CNT; ++kn) {
                    const int kp0 = kt0 + kn * 8 + 2 * t;
                    const int kp1 = kp0 + 1;
                    if (!vr0 || kp0 < k_lo0 || kp0 >= k_hi0) sc[kn][0] = -1e30f;
                    if (!vr0 || kp1 < k_lo0 || kp1 >= k_hi0) sc[kn][1] = -1e30f;
                    if (!vr1 || kp0 < k_lo1 || kp0 >= k_hi1) sc[kn][2] = -1e30f;
                    if (!vr1 || kp1 < k_lo1 || kp1 >= k_hi1) sc[kn][3] = -1e30f;
                    tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
                }
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float nm0 = fmaxf(m0, tm0);
            const float nm1 = fmaxf(m1, tm1);
            const float al0 = (nm0 > -1e29f) ? exp2f(m0 - nm0) : 0.0f;
            const float al1 = (nm1 > -1e29f) ? exp2f(m1 - nm1) : 0.0f;

            #pragma unroll
            for (int nt = 0; nt < N_PAIRS * 2; ++nt) {
                o[nt][0] *= al0; o[nt][1] *= al0;
                o[nt][2] *= al1; o[nt][3] *= al1;
            }

            float tl0 = 0.0f, tl1 = 0.0f;
            if (full_interior) {
                #pragma unroll
                for (int kp = 0; kp < KP_CNT; ++kp) {
                    const float p00 = exp2f(sc[kp * 2 + 0][0] - nm0);
                    const float p01 = exp2f(sc[kp * 2 + 0][1] - nm0);
                    const float p02 = exp2f(sc[kp * 2 + 0][2] - nm1);
                    const float p03 = exp2f(sc[kp * 2 + 0][3] - nm1);
                    const float p10 = exp2f(sc[kp * 2 + 1][0] - nm0);
                    const float p11 = exp2f(sc[kp * 2 + 1][1] - nm0);
                    const float p12 = exp2f(sc[kp * 2 + 1][2] - nm1);
                    const float p13 = exp2f(sc[kp * 2 + 1][3] - nm1);
                    tl0 += (p00 + p01) + (p10 + p11);
                    tl1 += (p02 + p03) + (p12 + p13);
                    p_a[kp][0] = pf_pack_bf16_pair(p00, p01);
                    p_a[kp][1] = pf_pack_bf16_pair(p02, p03);
                    p_a[kp][2] = pf_pack_bf16_pair(p10, p11);
                    p_a[kp][3] = pf_pack_bf16_pair(p12, p13);
                }
            } else {
                #pragma unroll
                for (int kp = 0; kp < KP_CNT; ++kp) {
                    const float p00 = (sc[kp * 2 + 0][0] > -1e29f) ? exp2f(sc[kp * 2 + 0][0] - nm0) : 0.0f;
                    const float p01 = (sc[kp * 2 + 0][1] > -1e29f) ? exp2f(sc[kp * 2 + 0][1] - nm0) : 0.0f;
                    const float p02 = (sc[kp * 2 + 0][2] > -1e29f) ? exp2f(sc[kp * 2 + 0][2] - nm1) : 0.0f;
                    const float p03 = (sc[kp * 2 + 0][3] > -1e29f) ? exp2f(sc[kp * 2 + 0][3] - nm1) : 0.0f;
                    const float p10 = (sc[kp * 2 + 1][0] > -1e29f) ? exp2f(sc[kp * 2 + 1][0] - nm0) : 0.0f;
                    const float p11 = (sc[kp * 2 + 1][1] > -1e29f) ? exp2f(sc[kp * 2 + 1][1] - nm0) : 0.0f;
                    const float p12 = (sc[kp * 2 + 1][2] > -1e29f) ? exp2f(sc[kp * 2 + 1][2] - nm1) : 0.0f;
                    const float p13 = (sc[kp * 2 + 1][3] > -1e29f) ? exp2f(sc[kp * 2 + 1][3] - nm1) : 0.0f;
                    tl0 += (p00 + p01) + (p10 + p11);
                    tl1 += (p02 + p03) + (p12 + p13);
                    p_a[kp][0] = pf_pack_bf16_pair(p00, p01);
                    p_a[kp][1] = pf_pack_bf16_pair(p02, p03);
                    p_a[kp][2] = pf_pack_bf16_pair(p10, p11);
                    p_a[kp][3] = pf_pack_bf16_pair(p12, p13);
                }
            }
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
            l0 = l0 * al0 + tl0;
            l1 = l1 * al1 + tl1;
            m0 = nm0;
            m1 = nm1;
        }
        __syncthreads();

        /* Phase 2: Load V tile -> s_kv[32][128], accumulate o += P@V */
        load_kv_tile(v_cache, v_scale, kt0, t_cnt);
        __syncthreads();

        if (warp_active) {
            const int lrow = lane & 7;
            const int lmat = lane >> 3;
            #pragma unroll
            for (int kp = 0; kp < KP_CNT; ++kp) {
                #pragma unroll
                for (int np = 0; np < N_PAIRS; ++np) {
                    const uint32_t rv  = static_cast<uint32_t>(kp * 16 + (lmat & 1) * 8 + lrow);
                    const uint32_t cv8 = static_cast<uint32_t>(np * 2 + (lmat >> 1));
                    uint32_t b[4];
                    pf_ldmatrix_x4_trans(b, &s_kv[rv][pf_swz128(rv, cv8)]);
                    pf_mma_bf16_m16n8k16(o[np * 2 + 0], p_a[kp], b[0], b[1]);
                    pf_mma_bf16_m16n8k16(o[np * 2 + 1], p_a[kp], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    const int g        = lane >> 2;
    const int t        = lane & 3;
    const uint32_t qh0 = kvh * gqa + h_sub + static_cast<uint32_t>(g);
    const uint32_t qh1 = (GQA_PACK == 16) ? (qh0 + 8u) : qh0;
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const size_t ob0 = (static_cast<size_t>(vr0 ? r0 : 0u) * num_q_heads + qh0) * HD_T;
    const size_t ob1 = (static_cast<size_t>(vr1 ? r1 : 0u) * num_q_heads + qh1) * HD_T;

    if constexpr (OUT_MODE == 2) {
        /* Direct Row-Scaled FP8 E4M3 Output (zero d_attn DRAM bounce + zero quant launch for kv_heads == 1!) */
        float amax0 = 0.0f, amax1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_PAIRS * 2; ++nt) {
            const int d0 = nt * 8 + 2 * t;
            if (vr0) {
                float v0 = o[nt][0] * inv0, v1 = o[nt][1] * inv0;
                if (agate_raw) {
                    float a0, a1;
                    if constexpr (AGATE_BF16) {
                        const __nv_bfloat162 ag = *reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(agate_raw) + ob0 + d0);
                        a0 = __bfloat162float(ag.x); a1 = __bfloat162float(ag.y);
                    } else {
                        const float* ap = reinterpret_cast<const float*>(agate_raw) + ob0 + d0;
                        a0 = ap[0]; a1 = ap[1];
                    }
                    v0 /= (1.0f + exp2f(-a0 * kLog2E));
                    v1 /= (1.0f + exp2f(-a1 * kLog2E));
                }
                o[nt][0] = v0; o[nt][1] = v1;
                amax0 = fmaxf(amax0, fmaxf(fabsf(v0), fabsf(v1)));
            }
            if (vr1) {
                float v2 = o[nt][2] * inv1, v3 = o[nt][3] * inv1;
                if (agate_raw) {
                    float a2, a3;
                    if constexpr (AGATE_BF16) {
                        const __nv_bfloat162 ag = *reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(agate_raw) + ob1 + d0);
                        a2 = __bfloat162float(ag.x); a3 = __bfloat162float(ag.y);
                    } else {
                        const float* ap = reinterpret_cast<const float*>(agate_raw) + ob1 + d0;
                        a2 = ap[0]; a3 = ap[1];
                    }
                    v2 /= (1.0f + exp2f(-a2 * kLog2E));
                    v3 /= (1.0f + exp2f(-a3 * kLog2E));
                }
                o[nt][2] = v2; o[nt][3] = v3;
                if constexpr (GQA_PACK == 16) amax0 = fmaxf(amax0, fmaxf(fabsf(v2), fabsf(v3)));
                else                          amax1 = fmaxf(amax1, fmaxf(fabsf(v2), fabsf(v3)));
            }
        }
        float inv_s0 = 0.0f, inv_s1 = 0.0f;
        if constexpr (GQA_PACK == 16) {
            const float rm0 = pf_warp_max(amax0);
            const float sc0 = (rm0 > 1e-12f) ? (rm0 * (1.0f / 448.0f)) : 1.0f;
            inv_s0 = (rm0 > 1e-12f) ? (448.0f / rm0) : 0.0f;
            inv_s1 = inv_s0;
            if (lane == 0 && vr0) out_sx[r0] = sc0;
        } else {
            const float rm0 = pf_warp_max(amax0);
            const float rm1 = pf_warp_max(amax1);
            const float sc0 = (rm0 > 1e-12f) ? (rm0 * (1.0f / 448.0f)) : 1.0f;
            const float sc1 = (rm1 > 1e-12f) ? (rm1 * (1.0f / 448.0f)) : 1.0f;
            inv_s0 = (rm0 > 1e-12f) ? (448.0f / rm0) : 0.0f;
            inv_s1 = (rm1 > 1e-12f) ? (448.0f / rm1) : 0.0f;
            if (lane == 0 && vr0) out_sx[r0] = sc0;
            if (lane == 0 && vr1) out_sx[r1] = sc1;
        }
        uint8_t* out_u8 = reinterpret_cast<uint8_t*>(out_raw);
        #pragma unroll
        for (int nt = 0; nt < N_PAIRS * 2; ++nt) {
            const int d0 = nt * 8 + 2 * t;
            const uint32_t q0 = pf_pack2_fp8_lo16(o[nt][0] * inv_s0, o[nt][1] * inv_s0);
            const uint32_t q0p = __shfl_xor_sync(0xffffffffu, q0, 1);
            if (vr0 && ((t & 1) == 0)) *reinterpret_cast<uint32_t*>(out_u8 + ob0 + d0) = q0 | (q0p << 16);
            const uint32_t q1 = pf_pack2_fp8_lo16(o[nt][2] * inv_s1, o[nt][3] * inv_s1);
            const uint32_t q1p = __shfl_xor_sync(0xffffffffu, q1, 1);
            if (vr1 && ((t & 1) == 0)) *reinterpret_cast<uint32_t*>(out_u8 + ob1 + d0) = q1 | (q1p << 16);
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < N_PAIRS * 2; ++nt) {
            const int d0 = nt * 8 + 2 * t;
            if (vr0) {
                float v0 = o[nt][0] * inv0, v1 = o[nt][1] * inv0;
                if (agate_raw) {
                    float a0, a1;
                    if constexpr (AGATE_BF16) {
                        const __nv_bfloat162 ag = *reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(agate_raw) + ob0 + d0);
                        a0 = __bfloat162float(ag.x); a1 = __bfloat162float(ag.y);
                    } else {
                        const float* ap = reinterpret_cast<const float*>(agate_raw) + ob0 + d0;
                        a0 = ap[0]; a1 = ap[1];
                    }
                    v0 /= (1.0f + exp2f(-a0 * kLog2E));
                    v1 /= (1.0f + exp2f(-a1 * kLog2E));
                }
                if constexpr (OUT_MODE == 1) {
                    *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(out_raw) + ob0 + d0) = pf_pack_bf16_pair(v0, v1);
                } else {
                    float* op = reinterpret_cast<float*>(out_raw) + ob0 + d0;
                    op[0] = v0; op[1] = v1;
                }
            }
            if (vr1) {
                float v2 = o[nt][2] * inv1, v3 = o[nt][3] * inv1;
                if (agate_raw) {
                    float a2, a3;
                    if constexpr (AGATE_BF16) {
                        const __nv_bfloat162 ag = *reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(agate_raw) + ob1 + d0);
                        a2 = __bfloat162float(ag.x); a3 = __bfloat162float(ag.y);
                    } else {
                        const float* ap = reinterpret_cast<const float*>(agate_raw) + ob1 + d0;
                        a2 = ap[0]; a3 = ap[1];
                    }
                    v2 /= (1.0f + exp2f(-a2 * kLog2E));
                    v3 /= (1.0f + exp2f(-a3 * kLog2E));
                }
                if constexpr (OUT_MODE == 1) {
                    *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(out_raw) + ob1 + d0) = pf_pack_bf16_pair(v2, v3);
                } else {
                    float* op = reinterpret_cast<float*>(out_raw) + ob1 + d0;
                    op[0] = v2; op[1] = v3;
                }
            }
        }
    }
    }
    BE_PDL_TAIL();
}

/* 4c-fast. Vectorized 64-CTA Shared-KV Split-KV Decode & SpecDec Verify SDPA for HD == 128!
 *          - 17.5 KiB SMEM (s_k[16][132] + s_v[16][132] + s_sc[8][2][16]) -> 3-4 CTAs/SM!
 *          - Zero-loop 256-thread vectorized uint2 (8B FP8) / uint4 (16B BF16) KV load + hw cvt.rn.f16x2.e4m3x2!
 *          - Block-16 parallel warp exp2f online softmax (16x fewer exp calls, 16x fewer acc rescales!)
 *          - 100% CUDA-Graph safe & 0-ULP M-invariant (M=1 == M=2..16)! */
template <bool FP8_KV>
__device__ __forceinline__ void mega_sdpa_splitkv_part_d128_block(
    uint32_t row_blk,
    const float* __restrict__ q,
    const void*  __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void*  __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float*       __restrict__ split_buf,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t slot,
    float attn_scale, float softcap, uint32_t window, uint32_t num_splits)
{
    constexpr int BKV = 16;
    constexpr float kLog2E = 1.4426950408889634f;
    __shared__ __align__(16) float s_k[BKV][132];
    __shared__ __align__(16) float s_v[BKV][132];
    __shared__ float s_sc[8][2][16];

    const uint32_t sp     = blockIdx.x;
    const uint32_t hg_idx = blockIdx.y;
    const uint32_t m      = row_blk;
    if (sp >= num_splits || m >= M) return;

    const uint32_t gqa     = num_q_heads / num_kv_heads;
    const uint32_t h_tiles = (gqa + 15u) >> 4u;
    const uint32_t kvh     = hg_idx / h_tiles;
    const uint32_t h_base  = (hg_idx - kvh * h_tiles) * 16u;
    if (kvh >= num_kv_heads) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t q_pos   = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t seq_len = min(q_pos + 1u, max_seq);
    const uint32_t t0      = (window > 0u && seq_len > window) ? (seq_len - window) : 0u;
    const uint32_t span    = seq_len - t0;
    const uint32_t chunk   = ((span + num_splits - 1u) / num_splits + 15u) & ~15u;
    const uint32_t s_lo    = t0 + sp * chunk;
    const uint32_t s_hi    = min(seq_len, s_lo + chunk);

    const bool has_h0 = (h_base + warp < gqa);
    const bool has_h1 = (h_base + warp + 8u < gqa);
    const uint32_t qh0 = kvh * gqa + h_base + warp;
    const uint32_t qh1 = qh0 + 8u;

    float q0[4] = {0, 0, 0, 0}, q1[4] = {0, 0, 0, 0};
    float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    if (s_lo < s_hi) {
        if (has_h0) {
            const float* qp0 = q + (static_cast<size_t>(m) * num_q_heads + qh0) * 128u;
            q0[0] = qp0[lane]; q0[1] = qp0[32u + lane]; q0[2] = qp0[64u + lane]; q0[3] = qp0[96u + lane];
        }
        if (has_h1) {
            const float* qp1 = q + (static_cast<size_t>(m) * num_q_heads + qh1) * 128u;
            q1[0] = qp1[lane]; q1[1] = qp1[32u + lane]; q1[2] = qp1[64u + lane]; q1[3] = qp1[96u + lane];
        }

        const size_t slot_off = static_cast<size_t>(slot) * max_seq;
        const uint32_t ld_kr = tid >> 4u; /* 0..15 */
        const uint32_t ld_c8 = tid & 15u; /* 0..15 (x8 elems = 128!) */

        for (uint32_t kt0 = s_lo; kt0 < s_hi; kt0 += BKV) {
            const uint32_t t_cnt = min(static_cast<uint32_t>(BKV), s_hi - kt0);
            float4 k_lo4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), k_hi4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v_lo4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), v_hi4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (ld_kr < t_cnt) {
                const size_t kv_h = (slot_off + kt0 + ld_kr) * num_kv_heads + kvh;
                if constexpr (FP8_KV) {
                    const uint2 kr8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(k_cache) + kv_h * 128u)[ld_c8];
                    const uint2 vr8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(v_cache) + kv_h * 128u)[ld_c8];
                    const float ksc = __ldg(&k_scale[kv_h * 4u + (ld_c8 >> 2u)]);
                    const float vsc = __ldg(&v_scale[kv_h * 4u + (ld_c8 >> 2u)]);
                    const float2 kf0 = pf_e4m3x2_to_f32x2(kr8.x & 0xFFFFu);
                    const float2 kf1 = pf_e4m3x2_to_f32x2(kr8.x >> 16u);
                    const float2 kf2 = pf_e4m3x2_to_f32x2(kr8.y & 0xFFFFu);
                    const float2 kf3 = pf_e4m3x2_to_f32x2(kr8.y >> 16u);
                    k_lo4 = make_float4(kf0.x * ksc, kf0.y * ksc, kf1.x * ksc, kf1.y * ksc);
                    k_hi4 = make_float4(kf2.x * ksc, kf2.y * ksc, kf3.x * ksc, kf3.y * ksc);
                    const float2 vf0 = pf_e4m3x2_to_f32x2(vr8.x & 0xFFFFu);
                    const float2 vf1 = pf_e4m3x2_to_f32x2(vr8.x >> 16u);
                    const float2 vf2 = pf_e4m3x2_to_f32x2(vr8.y & 0xFFFFu);
                    const float2 vf3 = pf_e4m3x2_to_f32x2(vr8.y >> 16u);
                    v_lo4 = make_float4(vf0.x * vsc, vf0.y * vsc, vf1.x * vsc, vf1.y * vsc);
                    v_hi4 = make_float4(vf2.x * vsc, vf2.y * vsc, vf3.x * vsc, vf3.y * vsc);
                } else {
                    const uint4 kv16 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_cache) + kv_h * 128u)[ld_c8];
                    const uint4 vv16 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_cache) + kv_h * 128u)[ld_c8];
                    k_lo4 = make_float4(__uint_as_float(kv16.x << 16), __uint_as_float(kv16.x & 0xFFFF0000u),
                                        __uint_as_float(kv16.y << 16), __uint_as_float(kv16.y & 0xFFFF0000u));
                    k_hi4 = make_float4(__uint_as_float(kv16.z << 16), __uint_as_float(kv16.z & 0xFFFF0000u),
                                        __uint_as_float(kv16.w << 16), __uint_as_float(kv16.w & 0xFFFF0000u));
                    v_lo4 = make_float4(__uint_as_float(vv16.x << 16), __uint_as_float(vv16.x & 0xFFFF0000u),
                                        __uint_as_float(vv16.y << 16), __uint_as_float(vv16.y & 0xFFFF0000u));
                    v_hi4 = make_float4(__uint_as_float(vv16.z << 16), __uint_as_float(vv16.z & 0xFFFF0000u),
                                        __uint_as_float(vv16.w << 16), __uint_as_float(vv16.w & 0xFFFF0000u));
                }
            }
            *reinterpret_cast<float4*>(&s_k[ld_kr][ld_c8 * 8u])      = k_lo4;
            *reinterpret_cast<float4*>(&s_k[ld_kr][ld_c8 * 8u + 4u]) = k_hi4;
            *reinterpret_cast<float4*>(&s_v[ld_kr][ld_c8 * 8u])      = v_lo4;
            *reinterpret_cast<float4*>(&s_v[ld_kr][ld_c8 * 8u + 4u]) = v_hi4;
            __syncthreads();

            if (has_h0) {
                for (uint32_t kr = 0u; kr < t_cnt; ++kr) {
                    float dot0 = fmaf(q0[0], s_k[kr][lane],
                                 fmaf(q0[1], s_k[kr][32u + lane],
                                 fmaf(q0[2], s_k[kr][64u + lane],
                                      q0[3] * s_k[kr][96u + lane])));
                    float sc0 = pf_warp_sum(dot0) * attn_scale;
                    if (softcap > 0.0f) sc0 = softcap * tanhf(sc0 / softcap);
                    if (lane == 0u) s_sc[warp][0][kr] = sc0;
                }
                __syncwarp();
                const float sc_l = (lane < t_cnt) ? s_sc[warp][0][lane] : -1e30f;
                float tm0 = sc_l;
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 4));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 8));
                tm0 = __shfl_sync(0xffffffffu, tm0, 0);
                const float nm0 = fmaxf(m0, tm0);
                const float al0 = (m0 <= -1e29f) ? 0.0f : exp2f((m0 - nm0) * kLog2E);
                const float p_l = (lane < t_cnt) ? exp2f((sc_l - nm0) * kLog2E) : 0.0f;
                if (lane < 16u) s_sc[warp][0][lane] = p_l;
                float tl0 = (lane < 16u) ? p_l : 0.0f;
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 4);
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 8);
                tl0 = __shfl_sync(0xffffffffu, tl0, 0);
                l0 = l0 * al0 + tl0;
                m0 = nm0;
                a0[0] *= al0; a0[1] *= al0; a0[2] *= al0; a0[3] *= al0;
                __syncwarp();
                for (uint32_t kr = 0u; kr < t_cnt; ++kr) {
                    const float pv = s_sc[warp][0][kr];
                    a0[0] = fmaf(pv, s_v[kr][lane],       a0[0]);
                    a0[1] = fmaf(pv, s_v[kr][32u + lane], a0[1]);
                    a0[2] = fmaf(pv, s_v[kr][64u + lane], a0[2]);
                    a0[3] = fmaf(pv, s_v[kr][96u + lane], a0[3]);
                }
            }
            if (has_h1) {
                for (uint32_t kr = 0u; kr < t_cnt; ++kr) {
                    float dot1 = fmaf(q1[0], s_k[kr][lane],
                                 fmaf(q1[1], s_k[kr][32u + lane],
                                 fmaf(q1[2], s_k[kr][64u + lane],
                                      q1[3] * s_k[kr][96u + lane])));
                    float sc1 = pf_warp_sum(dot1) * attn_scale;
                    if (softcap > 0.0f) sc1 = softcap * tanhf(sc1 / softcap);
                    if (lane == 0u) s_sc[warp][1][kr] = sc1;
                }
                __syncwarp();
                const float sc_l = (lane < t_cnt) ? s_sc[warp][1][lane] : -1e30f;
                float tm1 = sc_l;
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 4));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 8));
                tm1 = __shfl_sync(0xffffffffu, tm1, 0);
                const float nm1 = fmaxf(m1, tm1);
                const float al1 = (m1 <= -1e29f) ? 0.0f : exp2f((m1 - nm1) * kLog2E);
                const float p_l = (lane < t_cnt) ? exp2f((sc_l - nm1) * kLog2E) : 0.0f;
                if (lane < 16u) s_sc[warp][1][lane] = p_l;
                float tl1 = (lane < 16u) ? p_l : 0.0f;
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 4);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 8);
                tl1 = __shfl_sync(0xffffffffu, tl1, 0);
                l1 = l1 * al1 + tl1;
                m1 = nm1;
                a1[0] *= al1; a1[1] *= al1; a1[2] *= al1; a1[3] *= al1;
                __syncwarp();
                for (uint32_t kr = 0u; kr < t_cnt; ++kr) {
                    const float pv = s_sc[warp][1][kr];
                    a1[0] = fmaf(pv, s_v[kr][lane],       a1[0]);
                    a1[1] = fmaf(pv, s_v[kr][32u + lane], a1[1]);
                    a1[2] = fmaf(pv, s_v[kr][64u + lane], a1[2]);
                    a1[3] = fmaf(pv, s_v[kr][96u + lane], a1[3]);
                }
            }
            __syncthreads();
        }
    }

    constexpr uint32_t rec_stride = 130u;
    if (has_h0) {
        float* dst0 = split_buf + ((static_cast<size_t>(m) * num_q_heads + qh0) * num_splits + sp) * rec_stride;
        if (lane == 0u) { dst0[0] = m0; dst0[1] = l0; }
        dst0[2u + lane] = a0[0]; dst0[34u + lane] = a0[1]; dst0[66u + lane] = a0[2]; dst0[98u + lane] = a0[3];
    }
    if (has_h1) {
        float* dst1 = split_buf + ((static_cast<size_t>(m) * num_q_heads + qh1) * num_splits + sp) * rec_stride;
        if (lane == 0u) { dst1[0] = m1; dst1[1] = l1; }
        dst1[2u + lane] = a1[0]; dst1[34u + lane] = a1[1]; dst1[66u + lane] = a1[2]; dst1[98u + lane] = a1[3];
    }
}

template <bool FP8_KV>
__global__ __launch_bounds__(256, 3) void k_mega_sdpa_splitkv_part_d128(
    const float* __restrict__ q,
    const void*  __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void*  __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float*       __restrict__ split_buf,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t slot,
    float attn_scale, float softcap, uint32_t window, uint32_t num_splits)
{
    PfPdlGuard pdl_guard;
    mega_sdpa_splitkv_part_d128_block<FP8_KV>(
        blockIdx.z, q, k_cache, k_scale, v_cache, v_scale, split_buf, M, num_q_heads, num_kv_heads, start_pos, d_start_pos, max_seq, slot, attn_scale, softcap, window, num_splits);
}

/* One launch for several chats: each row has its own position and slot, and the sums of a lone chat's row. */
template <bool FP8_KV>
__global__ __launch_bounds__(256, 3) void k_mega_sdpa_splitkv_part_d128_rows(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float* __restrict__ split_buf,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t max_seq,
    float attn_scale,
    float softcap,
    uint32_t window,
    uint32_t num_splits,
    uint32_t B, const __grid_constant__ PfAttnRows rows)
{
    PfPdlGuard pdl_guard;
    const uint32_t b = blockIdx.z;
    if (b >= B) return;
    mega_sdpa_splitkv_part_d128_block<FP8_KV>(
        0u, q + static_cast<size_t>(b) * num_q_heads * 128u, k_cache, k_scale, v_cache, v_scale, split_buf + static_cast<size_t>(b) * num_q_heads * num_splits * (2u + 128u), 1u, num_q_heads, num_kv_heads, rows.pos[b], nullptr, max_seq, rows.slot[b], attn_scale, softcap, window, num_splits);
}

/* 4b2. Tensor-core SDPA for 1 to 16 rows, 16 query heads per K/V head, HD 128.
 *      Four rows and 16 heads (64 queries) share one read of a part of the K/V cache. k_mega_sdpa_splitkv_part_d128
 *      reads it once per row. Same split_buf records, so k_mega_sdpa_splitkv_merge finishes both.
 *      A tile starts at an absolute position that is a multiple of 4, and the part length depends only on the tile,
 *      so a row gives the same bits alone and in a wider check, also when a CUDA graph is replayed. Queries, K, V and
 *      weights are BF16 with FP32 sums, as in k_gqa_tc_flash_prefill_d128, so the sums differ slightly from the
 *      FP32 kernel's. Grid: (num_splits, K/V heads * (GQA / 16), (M + 6) / 4). */
template <bool FP8_KV>
__device__ __forceinline__ void tc_sdpa_tiles_part_d128_block(
    uint32_t row_blk,
    const float* __restrict__ q,
    const void*  __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void*  __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float*       __restrict__ split_buf,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t slot,
    float attn_scale, float softcap, uint32_t window, uint32_t num_splits)
{
    constexpr int BKV = 32;
    constexpr float kLog2E = 1.4426950408889634f;
    __shared__ __align__(16) __nv_bfloat16 s_k[BKV][128];
    __shared__ __align__(16) __nv_bfloat16 s_v[BKV][128];

    const uint32_t sp      = blockIdx.x;
    const uint32_t gqa     = num_q_heads / num_kv_heads;
    const uint32_t h_tiles = gqa >> 4u;
    const uint32_t kvh     = blockIdx.y / h_tiles;
    const uint32_t h_base  = (blockIdx.y - kvh * h_tiles) * 16u;
    if (sp >= num_splits || kvh >= num_kv_heads) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lrow = lane & 7;
    const int lmat = lane >> 3;

    const int pos0 = d_start_pos ? *d_start_pos : static_cast<int>(start_pos);
    const int row0 = static_cast<int>(row_blk) * 4 - (pos0 & 3); /* pos0 + row0 is a multiple of 4 */
    if (row0 >= static_cast<int>(M)) return;
    const int row = row0 + warp;
    const bool ok = row >= 0 && row < static_cast<int>(M);

    const int win  = static_cast<int>(window);
    const int tile = pos0 + row0;
    const int q_hi = min(pos0 + row + 1, static_cast<int>(max_seq));
    const int q_lo = (win > 0) ? max(0, pos0 + row + 1 - win) : 0;
    const int t_lo = (win > 0) ? max(0, tile + 1 - win) : 0;
    const int t_hi = min(pos0 + min(static_cast<int>(M), row0 + 4), static_cast<int>(max_seq));
    /* From the full tile, not from the rows present: the parts of a row must not move with M. */
    const int per  = (tile + 4 - t_lo + static_cast<int>(num_splits) - 1) / static_cast<int>(num_splits);
    const int part = max(128, (per + BKV - 1) & ~(BKV - 1));
    const int s_lo = t_lo + static_cast<int>(sp) * part;
    const int s_hi = min(t_hi, s_lo + part);

    const uint32_t qh0 = kvh * gqa + h_base + static_cast<uint32_t>(g);
    const uint32_t qh1 = qh0 + 8u;

    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    if (s_lo < s_hi) {
        const float q_mult = (softcap > 0.0f) ? 1.0f : (attn_scale * kLog2E);
        const size_t qr = static_cast<size_t>(ok ? row : 0) * num_q_heads;
        const float* qp0 = q + (qr + qh0) * 128u;
        const float* qp1 = q + (qr + qh1) * 128u;
        uint32_t q_reg[8][4];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 16 + 2 * t;
            const int c1 = c0 + 8;
            q_reg[ks][0] = ok ? pf_pack_bf16_pair(qp0[c0] * q_mult, qp0[c0 + 1] * q_mult) : 0u;
            q_reg[ks][1] = ok ? pf_pack_bf16_pair(qp1[c0] * q_mult, qp1[c0 + 1] * q_mult) : 0u;
            q_reg[ks][2] = ok ? pf_pack_bf16_pair(qp0[c1] * q_mult, qp0[c1 + 1] * q_mult) : 0u;
            q_reg[ks][3] = ok ? pf_pack_bf16_pair(qp1[c1] * q_mult, qp1[c1 + 1] * q_mult) : 0u;
        }

        const size_t slot_off = static_cast<size_t>(slot) * max_seq;
        for (int kt0 = s_lo; kt0 < s_hi; kt0 += BKV) {
            const int t_cnt = min(BKV, s_hi - kt0);
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const uint32_t idx = static_cast<uint32_t>(tid + iter * 128);
                const uint32_t kr  = idx >> 4u;
                const uint32_t c8  = idx & 15u;
                uint4 ku = make_uint4(0u, 0u, 0u, 0u);
                uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                if (static_cast<int>(kr) < t_cnt) {
                    const size_t kv_h = (slot_off + static_cast<size_t>(kt0) + kr) * num_kv_heads + kvh;
                    if constexpr (FP8_KV) {
                        const uint2 k8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(k_cache) + kv_h * 128u)[c8];
                        const uint2 v8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(v_cache) + kv_h * 128u)[c8];
                        const float ksc = __ldg(&k_scale[kv_h * 4u + (c8 >> 2u)]);
                        const float vsc = __ldg(&v_scale[kv_h * 4u + (c8 >> 2u)]);
                        const float2 k0 = pf_e4m3x2_to_f32x2(k8.x & 0xFFFFu), k1 = pf_e4m3x2_to_f32x2(k8.x >> 16u);
                        const float2 k2 = pf_e4m3x2_to_f32x2(k8.y & 0xFFFFu), k3 = pf_e4m3x2_to_f32x2(k8.y >> 16u);
                        ku = make_uint4(pf_pack_bf16_pair(k0.x * ksc, k0.y * ksc), pf_pack_bf16_pair(k1.x * ksc, k1.y * ksc),
                                        pf_pack_bf16_pair(k2.x * ksc, k2.y * ksc), pf_pack_bf16_pair(k3.x * ksc, k3.y * ksc));
                        const float2 v0 = pf_e4m3x2_to_f32x2(v8.x & 0xFFFFu), v1 = pf_e4m3x2_to_f32x2(v8.x >> 16u);
                        const float2 v2 = pf_e4m3x2_to_f32x2(v8.y & 0xFFFFu), v3 = pf_e4m3x2_to_f32x2(v8.y >> 16u);
                        vu = make_uint4(pf_pack_bf16_pair(v0.x * vsc, v0.y * vsc), pf_pack_bf16_pair(v1.x * vsc, v1.y * vsc),
                                        pf_pack_bf16_pair(v2.x * vsc, v2.y * vsc), pf_pack_bf16_pair(v3.x * vsc, v3.y * vsc));
                    } else {
                        ku = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_cache) + kv_h * 128u)[c8];
                        vu = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_cache) + kv_h * 128u)[c8];
                    }
                }
                const uint32_t dst = pf_swz128(kr, c8);
                *reinterpret_cast<uint4*>(&s_k[kr][dst]) = ku;
                *reinterpret_cast<uint4*>(&s_v[kr][dst]) = vu;
            }
            __syncthreads();

            if (ok && kt0 < q_hi && kt0 + t_cnt > q_lo) {
                float sc[4][4];
                #pragma unroll
                for (int kn = 0; kn < 4; ++kn) { sc[kn][0] = 0.0f; sc[kn][1] = 0.0f; sc[kn][2] = 0.0f; sc[kn][3] = 0.0f; }
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    #pragma unroll
                    for (int kp = 0; kp < 2; ++kp) {
                        const uint32_t rc  = static_cast<uint32_t>(kp * 16 + (lmat >> 1) * 8 + lrow);
                        const uint32_t cc8 = static_cast<uint32_t>(ks * 2 + (lmat & 1));
                        uint32_t b[4];
                        pf_ldmatrix_x4(b, &s_k[rc][pf_swz128(rc, cc8)]);
                        pf_mma_bf16_m16n8k16(sc[kp * 2 + 0], q_reg[ks], b[0], b[1]);
                        pf_mma_bf16_m16n8k16(sc[kp * 2 + 1], q_reg[ks], b[2], b[3]);
                    }
                }
                if (softcap > 0.0f) {
                    const float sc_inv = attn_scale / softcap;
                    const float sc_l2  = softcap * kLog2E;
                    #pragma unroll
                    for (int kn = 0; kn < 4; ++kn) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) sc[kn][j] = sc_l2 * tanhf(sc[kn][j] * sc_inv);
                    }
                }

                const int lo = max(q_lo, kt0), hi = min(q_hi, kt0 + t_cnt);
                float tm0 = -1e30f, tm1 = -1e30f;
                #pragma unroll
                for (int kn = 0; kn < 4; ++kn) {
                    const int kp0 = kt0 + kn * 8 + 2 * t;
                    if (kp0 < lo || kp0 >= hi)         { sc[kn][0] = -1e30f; sc[kn][2] = -1e30f; }
                    if (kp0 + 1 < lo || kp0 + 1 >= hi) { sc[kn][1] = -1e30f; sc[kn][3] = -1e30f; }
                    tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

                const float nm0 = fmaxf(m0, tm0);
                const float nm1 = fmaxf(m1, tm1);
                const float al0 = (m0 > -1e29f) ? exp2f(m0 - nm0) : 0.0f;
                const float al1 = (m1 > -1e29f) ? exp2f(m1 - nm1) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o[nt][0] *= al0; o[nt][1] *= al0;
                    o[nt][2] *= al1; o[nt][3] *= al1;
                }

                float tl0 = 0.0f, tl1 = 0.0f;
                uint32_t p_a[2][4];
                #pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    float p[2][4];
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float x = sc[kp * 2 + i][j];
                            p[i][j] = (x > -1e29f) ? exp2f(x - (j < 2 ? nm0 : nm1)) : 0.0f;
                        }
                    }
                    tl0 += (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
                    tl1 += (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
                    p_a[kp][0] = pf_pack_bf16_pair(p[0][0], p[0][1]);
                    p_a[kp][1] = pf_pack_bf16_pair(p[0][2], p[0][3]);
                    p_a[kp][2] = pf_pack_bf16_pair(p[1][0], p[1][1]);
                    p_a[kp][3] = pf_pack_bf16_pair(p[1][2], p[1][3]);
                }
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
                l0 = l0 * al0 + tl0;
                l1 = l1 * al1 + tl1;
                m0 = nm0;
                m1 = nm1;

                #pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    #pragma unroll
                    for (int np = 0; np < 8; ++np) {
                        const uint32_t rv  = static_cast<uint32_t>(kp * 16 + (lmat & 1) * 8 + lrow);
                        const uint32_t cv8 = static_cast<uint32_t>(np * 2 + (lmat >> 1));
                        uint32_t b[4];
                        pf_ldmatrix_x4_trans(b, &s_v[rv][pf_swz128(rv, cv8)]);
                        pf_mma_bf16_m16n8k16(o[np * 2 + 0], p_a[kp], b[0], b[1]);
                        pf_mma_bf16_m16n8k16(o[np * 2 + 1], p_a[kp], b[2], b[3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (ok) {
        constexpr uint32_t rec_stride = 130u;
        const size_t w0 = static_cast<size_t>(row) * num_q_heads + qh0;
        float* d0 = split_buf + (w0 * num_splits + sp) * rec_stride;
        float* d1 = split_buf + ((w0 + 8u) * num_splits + sp) * rec_stride;
        if (t == 0) { /* the merge works in natural logs */
            d0[0] = (m0 > -1e29f) ? m0 / kLog2E : m0; d0[1] = l0;
            d1[0] = (m1 > -1e29f) ? m1 / kLog2E : m1; d1[1] = l1;
        }
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = 2 + nt * 8 + 2 * t;
            d0[c] = o[nt][0]; d0[c + 1] = o[nt][1];
            d1[c] = o[nt][2]; d1[c + 1] = o[nt][3];
        }
    }
}

template <bool FP8_KV>
__global__ __launch_bounds__(128, 2) void k_tc_sdpa_tiles_part_d128(
    const float* __restrict__ q,
    const void*  __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void*  __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float*       __restrict__ split_buf,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t slot,
    float attn_scale, float softcap, uint32_t window, uint32_t num_splits)
{
    PfPdlGuard pdl_guard;
    tc_sdpa_tiles_part_d128_block<FP8_KV>(
        blockIdx.z, q, k_cache, k_scale, v_cache, v_scale, split_buf, M, num_q_heads, num_kv_heads, start_pos, d_start_pos, max_seq, slot, attn_scale, softcap, window, num_splits);
}

/* One launch for several chats: each row has its own position and slot, and the sums of a lone chat's row. */
template <bool FP8_KV>
__global__ __launch_bounds__(128, 2) void k_tc_sdpa_tiles_part_d128_rows(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float* __restrict__ split_buf,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t max_seq,
    float attn_scale,
    float softcap,
    uint32_t window,
    uint32_t num_splits,
    uint32_t B, const __grid_constant__ PfAttnRows rows)
{
    PfPdlGuard pdl_guard;
    const uint32_t b = blockIdx.z;
    if (b >= B) return;
    tc_sdpa_tiles_part_d128_block<FP8_KV>(
        0u, q + static_cast<size_t>(b) * num_q_heads * 128u, k_cache, k_scale, v_cache, v_scale, split_buf + static_cast<size_t>(b) * num_q_heads * num_splits * (2u + 128u), 1u, num_q_heads, num_kv_heads, rows.pos[b], nullptr, max_seq, rows.slot[b], attn_scale, softcap, window, num_splits);
}

/* 4c. 0-ULP Multi-SM Shared-KV Split-KV Decode & SpecDec Verify SDPA (M = 1..16)!
 *     Each CTA (256 threads = 8 warps) processes 1 query token `m`, 1 KV-head `kvh`
 *     (up to 16 Q-heads in 1 CTA!), and 1 deterministic KV split `sp in [0..num_splits)`.
 *     100% CUDA-Graph safe AND mathematically 0-ULP M-invariant (M=1 == M=2..16)! */
template <bool FP8_KV>
__device__ __forceinline__ void mega_sdpa_splitkv_part_block(
    uint32_t row_blk,
    const float* __restrict__ q,
    const void*  __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void*  __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float*       __restrict__ split_buf, /* [(m * QH + qh) * num_splits + sp] * (2 + HD) */
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t slot,
    float attn_scale, float softcap, uint32_t window, uint32_t num_splits)
{
    if (head_dim > 256u) return;
    constexpr int BKV = 16;
    __shared__ __align__(16) float s_k[BKV][260]; /* bank-free up to HD=256 (33.2 KiB total SMEM) */
    __shared__ __align__(16) float s_v[BKV][260];

    const uint32_t sp     = blockIdx.x;
    const uint32_t hg_idx = blockIdx.y;
    const uint32_t m      = row_blk;
    if (sp >= num_splits || m >= M) return;

    const uint32_t gqa     = num_q_heads / num_kv_heads;
    const uint32_t h_tiles = (gqa + 15u) >> 4u; /* up to 16 Q-heads per CTA (2 per warp x 8 warps)! */
    const uint32_t kvh     = hg_idx / h_tiles;
    const uint32_t h_base  = (hg_idx - kvh * h_tiles) * 16u;
    if (kvh >= num_kv_heads) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gph  = head_dim >> 5u;

    const uint32_t q_pos   = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t seq_len = min(q_pos + 1u, max_seq);
    const uint32_t t0      = (window > 0u && seq_len > window) ? (seq_len - window) : 0u;
    const uint32_t span    = seq_len - t0;
    const uint32_t chunk   = ((span + num_splits - 1u) / num_splits + 15u) & ~15u;
    const uint32_t s_lo    = t0 + sp * chunk;
    const uint32_t s_hi    = min(seq_len, s_lo + chunk);

    const bool has_h0 = (h_base + warp < gqa);
    const bool has_h1 = (h_base + warp + 8u < gqa);
    const uint32_t qh0 = kvh * gqa + h_base + warp;
    const uint32_t qh1 = qh0 + 8u;

    float q0[8] = {0}, q1[8] = {0};
    float a0[8] = {0}, a1[8] = {0};
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    if (s_lo < s_hi) {
        if (has_h0) {
            const float* qp0 = q + (static_cast<size_t>(m) * num_q_heads + qh0) * head_dim;
            #pragma unroll
            for (uint32_t g = 0; g < 8u; ++g) if (g < gph) q0[g] = qp0[g * 32u + lane];
        }
        if (has_h1) {
            const float* qp1 = q + (static_cast<size_t>(m) * num_q_heads + qh1) * head_dim;
            #pragma unroll
            for (uint32_t g = 0; g < 8u; ++g) if (g < gph) q1[g] = qp1[g * 32u + lane];
        }

        const size_t slot_off = static_cast<size_t>(slot) * max_seq;
        const uint32_t tot_elems = BKV * head_dim;

        for (uint32_t kt0 = s_lo; kt0 < s_hi; kt0 += BKV) {
            const uint32_t t_cnt = min(static_cast<uint32_t>(BKV), s_hi - kt0);
            /* All 256 threads cooperatively load + dequant 16 keys of K & V into SMEM! */
            for (uint32_t idx = tid; idx < tot_elems; idx += 256u) {
                const uint32_t kr  = idx / head_dim;
                const uint32_t col = idx - kr * head_dim;
                float kv_f = 0.0f, vv_f = 0.0f;
                if (kr < t_cnt) {
                    const size_t kv_h = (slot_off + kt0 + kr) * num_kv_heads + kvh;
                    if constexpr (FP8_KV) {
                        const size_t eb = kv_h * head_dim + col;
                        const size_t sb = kv_h * gph + (col >> 5u);
                        kv_f = fp8_e4m3_to_f32(__ldg(&reinterpret_cast<const uint8_t*>(k_cache)[eb])) * __ldg(&k_scale[sb]);
                        vv_f = fp8_e4m3_to_f32(__ldg(&reinterpret_cast<const uint8_t*>(v_cache)[eb])) * __ldg(&v_scale[sb]);
                    } else {
                        const size_t eb = kv_h * head_dim + col;
                        kv_f = __bfloat162float(__ldg(&reinterpret_cast<const __nv_bfloat16*>(k_cache)[eb]));
                        vv_f = __bfloat162float(__ldg(&reinterpret_cast<const __nv_bfloat16*>(v_cache)[eb]));
                    }
                }
                s_k[kr][col] = kv_f;
                s_v[kr][col] = vv_f;
            }
            __syncthreads();

            for (uint32_t kr = 0; kr < t_cnt; ++kr) {
                if (has_h0) {
                    float dot0 = 0.0f;
                    #pragma unroll
                    for (uint32_t g = 0; g < 8u; ++g) if (g < gph) dot0 = fmaf(q0[g], s_k[kr][g * 32u + lane], dot0);
                    float sc0 = pf_warp_sum(dot0) * attn_scale;
                    if (softcap > 0.0f) sc0 = softcap * tanhf(sc0 / softcap);
                    const float nm0 = fmaxf(m0, sc0);
                    const float al0 = (m0 <= -1e29f) ? 0.0f : expf(m0 - nm0);
                    const float be0 = expf(sc0 - nm0);
                    l0 = l0 * al0 + be0;
                    #pragma unroll
                    for (uint32_t g = 0; g < 8u; ++g) if (g < gph) a0[g] = a0[g] * al0 + be0 * s_v[kr][g * 32u + lane];
                    m0 = nm0;
                }
                if (has_h1) {
                    float dot1 = 0.0f;
                    #pragma unroll
                    for (uint32_t g = 0; g < 8u; ++g) if (g < gph) dot1 = fmaf(q1[g], s_k[kr][g * 32u + lane], dot1);
                    float sc1 = pf_warp_sum(dot1) * attn_scale;
                    if (softcap > 0.0f) sc1 = softcap * tanhf(sc1 / softcap);
                    const float nm1 = fmaxf(m1, sc1);
                    const float al1 = (m1 <= -1e29f) ? 0.0f : expf(m1 - nm1);
                    const float be1 = expf(sc1 - nm1);
                    l1 = l1 * al1 + be1;
                    #pragma unroll
                    for (uint32_t g = 0; g < 8u; ++g) if (g < gph) a1[g] = a1[g] * al1 + be1 * s_v[kr][g * 32u + lane];
                    m1 = nm1;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t rec_stride = 2u + head_dim;
    if (has_h0) {
        float* dst0 = split_buf + ((static_cast<size_t>(m) * num_q_heads + qh0) * num_splits + sp) * rec_stride;
        if (lane == 0u) { dst0[0] = m0; dst0[1] = l0; }
        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) if (g < gph) dst0[2u + g * 32u + lane] = a0[g];
    }
    if (has_h1) {
        float* dst1 = split_buf + ((static_cast<size_t>(m) * num_q_heads + qh1) * num_splits + sp) * rec_stride;
        if (lane == 0u) { dst1[0] = m1; dst1[1] = l1; }
        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) if (g < gph) dst1[2u + g * 32u + lane] = a1[g];
    }
}

template <bool FP8_KV>
__global__ __launch_bounds__(256, 2) void k_mega_sdpa_splitkv_part(
    const float* __restrict__ q,
    const void*  __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void*  __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float*       __restrict__ split_buf, /* [(m * QH + qh) * num_splits + sp] * (2 + HD) */
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t slot,
    float attn_scale, float softcap, uint32_t window, uint32_t num_splits)
{
    PfPdlGuard pdl_guard;
    mega_sdpa_splitkv_part_block<FP8_KV>(
        blockIdx.z, q, k_cache, k_scale, v_cache, v_scale, split_buf, M, num_q_heads, num_kv_heads, head_dim, start_pos, d_start_pos, max_seq, slot, attn_scale, softcap, window, num_splits);
}

/* One launch for several chats: each row has its own position and slot, and the sums of a lone chat's row. */
template <bool FP8_KV>
__global__ __launch_bounds__(256, 2) void k_mega_sdpa_splitkv_part_rows(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float* __restrict__ split_buf,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    float attn_scale,
    float softcap,
    uint32_t window,
    uint32_t num_splits,
    uint32_t B, const __grid_constant__ PfAttnRows rows)
{
    PfPdlGuard pdl_guard;
    const uint32_t b = blockIdx.z;
    if (b >= B) return;
    mega_sdpa_splitkv_part_block<FP8_KV>(
        0u, q + static_cast<size_t>(b) * num_q_heads * head_dim, k_cache, k_scale, v_cache, v_scale, split_buf + static_cast<size_t>(b) * num_q_heads * num_splits * (2u + head_dim), 1u, num_q_heads, num_kv_heads, head_dim, rows.pos[b], nullptr, max_seq, rows.slot[b], attn_scale, softcap, window, num_splits);
}

/* Deterministic Split-KV LSE Merge + Inline Sigmoid Gate + Optional Direct Q8-g64 Quantization
 * (1 warp per (m, qh), 8 warps/CTA; exact 0-ULP match to k_dp4a_quant_f32_to_q8_g64!) */
__global__ __launch_bounds__(256, 4) void k_mega_sdpa_splitkv_merge(
    const float* __restrict__ split_buf,
    const float* __restrict__ agate,
    float*       __restrict__ out_f32,
    uint32_t M, uint32_t num_q_heads, uint32_t head_dim, uint32_t num_splits,
    int8_t*      __restrict__ out_q8   = nullptr,
    float*       __restrict__ out_xsc  = nullptr,
    float*       __restrict__ out_xsum = nullptr)
{
    PfPdlGuard pdl_guard;
    const uint32_t wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid < M * num_q_heads && head_dim <= 256u) {
        const uint32_t gph = head_dim >> 5u;
        const uint32_t rec_stride = 2u + head_dim;
        const float* base = split_buf + static_cast<size_t>(wid) * num_splits * rec_stride;

        float m_max = -1e30f;
        for (uint32_t s = 0; s < num_splits; ++s) {
            m_max = fmaxf(m_max, base[s * rec_stride + 0u]);
        }

        float l_tot = 0.0f;
        float acc[8] = {0};
        if (m_max > -1e29f) {
            for (uint32_t s = 0; s < num_splits; ++s) {
                const float* sp = base + s * rec_stride;
                const float ms = sp[0], ls = sp[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float w = expf(ms - m_max);
                l_tot += ls * w;
                #pragma unroll
                for (uint32_t g = 0; g < 8u; ++g) {
                    if (g < gph) acc[g] = fmaf(sp[2u + g * 32u + lane], w, acc[g]);
                }
            }
        }

        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const size_t out_off = static_cast<size_t>(wid) * head_dim;
        float* op = out_f32 ? (out_f32 + out_off) : nullptr;
        const float* gp = agate ? (agate + out_off) : nullptr;
        float vals[8];
        #pragma unroll
        for (uint32_t g = 0; g < 8u; ++g) {
            if (g < gph) {
                const uint32_t d = g * 32u + lane;
                float v = acc[g] * inv_l;
                if (gp) v /= (1.0f + expf(-gp[d]));
                vals[g] = v;
                if (op) op[d] = v;
            } else {
                vals[g] = 0.0f;
            }
        }

#if defined(__CUDA_ARCH__)
        if (out_q8 != nullptr && out_xsc != nullptr && out_xsum != nullptr && (head_dim & 63u) == 0u) {
            const uint32_t g64_per_h = head_dim >> 6u;
            const size_t   g64_base  = static_cast<size_t>(wid) * g64_per_h;
            int32_t* xq_base = reinterpret_cast<int32_t*>(out_q8) + g64_base * 16ULL;
            const uint32_t sh = (lane & 3u) << 3u;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                if (p < g64_per_h) {
                    const float v0 = vals[p * 2u];
                    const float v1 = vals[p * 2u + 1u];
                    const float amax = pf_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
                    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    const int q0 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v0 * inv_sc, -127.0f), 127.0f)) : 0;
                    const int q1 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v1 * inv_sc, -127.0f), 127.0f)) : 0;
                    const int sum_q = pf_warp_sum_i32(q0 + q1);

                    uint32_t p0 = (static_cast<uint32_t>(q0) & 0xFFu) << sh;
                    p0 |= __shfl_xor_sync(0xffffffffu, p0, 1);
                    p0 |= __shfl_xor_sync(0xffffffffu, p0, 2);
                    uint32_t p1 = (static_cast<uint32_t>(q1) & 0xFFu) << sh;
                    p1 |= __shfl_xor_sync(0xffffffffu, p1, 1);
                    p1 |= __shfl_xor_sync(0xffffffffu, p1, 2);

                    if ((lane & 3u) == 0u) {
                        const uint32_t widx = lane >> 2u;
                        int32_t* xq_g = xq_base + static_cast<size_t>(p) * 16ULL;
                        xq_g[widx]      = static_cast<int32_t>(p0);
                        xq_g[8u + widx] = static_cast<int32_t>(p1);
                    }
                    if (lane == 0u) {
                        out_xsc[g64_base + p]  = sc;
                        out_xsum[g64_base + p] = sc * static_cast<float>(sum_q);
                    }
                }
            }
        }
#endif
    }
}

/* ============================================================================
 * 4d. 100% GPU-Resident Zero-Sync Expert-Grouped Tensor Core MoE Prefill (M > 16)
 *     Covers MAT_BF16, MAT_BF12, MAT_JANG_AFFINE (2..8b), MAT_BLOCK_FP8, & MAT_FP4_MICRO (NVFP4/MXFP4)
 * ============================================================================ */

struct SparkMoeTile16 {
    int32_t expert_id;
    int32_t pair_start;
    int32_t pair_cnt;
    int32_t pad;
};

/* Batched parallel Top-K router over [M, E <= 512] logits (softmax, sigmoid+bias, or pre-bias L1 Hy4.1!) */
__global__ __launch_bounds__(256, 3) void k_fp8pf_moe_topk_batch(
    const float* __restrict__ logits,       /* [M, E] */
    const float* __restrict__ expert_bias,  /* [E] nullable */
    int32_t*     __restrict__ out_ids,      /* [M, top_k] */
    float*       __restrict__ out_w,        /* [M, top_k] */
    uint32_t M, uint32_t E, uint32_t top_k,
    uint32_t use_sigmoid, uint32_t norm_topk, uint32_t pre_bias_l1, float route_scale, MoeGroups groups)
{
    PfPdlGuard pdl_guard;
    const uint32_t m = blockIdx.x;
    if (m >= M || E > 512u) return;

    __shared__ float   s_prob[512];
    __shared__ float   s_score[512];
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float* lr = logits + static_cast<size_t>(m) * E;

    if (use_sigmoid) {
        float l1_part = 0.0f;
        for (uint32_t i = tid; i < E; i += 256u) {
            const float p = 1.0f / (1.0f + expf(-lr[i]));
            s_prob[i] = p;
            l1_part += p;
        }
        const float tot_l1 = pf_block_sum_256(l1_part);
        const float pre_sc = pre_bias_l1 ? (route_scale / (tot_l1 + 1e-20f)) : 1.0f;
        for (uint32_t i = tid; i < E; i += 256u) {
            const float ps = s_prob[i] * pre_sc;
            s_prob[i]  = ps;
            s_score[i] = ps + (expert_bias ? expert_bias[i] : 0.0f);
        }
    } else {
        float mx = -1e30f;
        for (uint32_t i = tid; i < E; i += 256u) mx = fmaxf(mx, lr[i]);
        const float row_mx = pf_block_max_256(mx);
        float esum = 0.0f;
        for (uint32_t i = tid; i < E; i += 256u) {
            const float ev = expf(lr[i] - row_mx);
            s_prob[i] = ev;
            esum += ev;
        }
        const float inv_s = 1.0f / (pf_block_sum_256(esum) + 1e-20f);
        for (uint32_t i = tid; i < E; i += 256u) {
            const float p = s_prob[i] * inv_s;
            s_prob[i]  = p;
            s_score[i] = p + (expert_bias ? expert_bias[i] : 0.0f);
        }
    }
    __syncthreads();
    if (groups.count != 0u) {
        if (warp == 0u) moe_keep_best_groups(s_score, E, groups);
        __syncthreads();
    }

    int32_t* dst_i = out_ids + static_cast<size_t>(m) * top_k;
    float*   dst_w = out_w   + static_cast<size_t>(m) * top_k;
    __shared__ float s_chosen_sum;
    if (tid == 0u) s_chosen_sum = 0.0f;
    __syncthreads();

    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = -1e30f;
        int32_t bi = 0x7fffffff;
        for (uint32_t i = tid; i < E; i += 256u) {
            const float sc = s_score[i];
            if (sc > bv || (sc == bv && static_cast<int32_t>(i) < bi)) {
                bv = sc;
                bi = static_cast<int32_t>(i);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? s_wv[lane] : -1e30f;
            int32_t wi = (lane < 8u) ? s_wi[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0u) {
                const int32_t win = (wi >= 0 && static_cast<uint32_t>(wi) < E) ? wi : 0;
                dst_i[k] = win;
                const float pw = s_prob[win];
                dst_w[k] = pw;
                s_chosen_sum += pw;
                s_score[win] = -1e30f;
            }
        }
        __syncthreads();
    }

    if (tid == 0u && !pre_bias_l1) {
        if (norm_topk) {
            const float inv = (s_chosen_sum > 0.0f) ? (route_scale / s_chosen_sum) : 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) dst_w[k] *= inv;
        } else if (route_scale != 1.0f) {
            for (uint32_t k = 0u; k < top_k; ++k) dst_w[k] *= route_scale;
        }
    }
}

/* 1-CTA Zero-Sync GPU Expert Grouping + 16-Pair Tile Worklist Builder */
__global__ __launch_bounds__(256, 2) void k_fp8pf_moe_build_tiles(
    const int32_t*  __restrict__ route_ids,     /* [M * top_k] */
    int32_t*        __restrict__ sorted_pairs,  /* [M * top_k] */
    SparkMoeTile16* __restrict__ tiles,         /* [max_tiles] */
    uint32_t*       __restrict__ out_num_tiles, /* [1] */
    uint32_t total_pairs, uint32_t E)
{
    PfPdlGuard pdl_guard;
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_cur[512];
    __shared__ uint32_t s_tile_off[512];

    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < 512u; e += 256u) s_cnt[e] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < total_pairs; p += 256u) {
        const int32_t eid = route_ids[p];
        if (eid >= 0 && static_cast<uint32_t>(eid) < E && eid < 512) {
            atomicAdd(&s_cnt[eid], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u, tacc = 0u;
        for (uint32_t e = 0u; e < E && e < 512u; ++e) {
            const uint32_t c = s_cnt[e];
            s_off[e]      = acc;
            s_cur[e]      = acc;
            s_tile_off[e] = tacc;
            acc  += c;
            tacc += (c + 15u) >> 4u;
        }
        *out_num_tiles = tacc;
    }
    __syncthreads();

    /* Deterministic ascending pair scatter when tid==0 for small pairs, or parallel atomic scatter
     * (note: Gate+Up and Down write to `sorted_pairs[idx]`, NOT atomicAdd to output, so permutation
     *  inside an expert's 16-row tile is 100% deterministic per pair!) */
    for (uint32_t p = tid; p < total_pairs; p += 256u) {
        const int32_t eid = route_ids[p];
        if (eid >= 0 && static_cast<uint32_t>(eid) < E && eid < 512) {
            const uint32_t pos = atomicAdd(&s_cur[eid], 1u);
            sorted_pairs[pos] = static_cast<int32_t>(p);
        }
    }
    for (uint32_t e = tid; e < E && e < 512u; e += 256u) {
        const uint32_t c = s_cnt[e];
        const uint32_t nt = (c + 15u) >> 4u;
        const uint32_t p0 = s_off[e];
        const uint32_t t0 = s_tile_off[e];
        for (uint32_t t = 0u; t < nt; ++t) {
            const uint32_t ps = p0 + t * 16u;
            const uint32_t pc = min(16u, c - t * 16u);
            tiles[t0 + t] = SparkMoeTile16{ static_cast<int32_t>(e), static_cast<int32_t>(ps), static_cast<int32_t>(pc), 0 };
        }
    }
}

/* Helper: unpack 8 elements of an expert matrix row `(eid, row)` at column `k0 + sub4 * 8` (K multiple of 32) -> FP8x8 + 32-elem sub-warp scale! */
static __device__ __forceinline__ void pf_unpack_expert_row32_to_fp8(
    uint32_t mat_kind, uint32_t eid, uint32_t row, uint32_t N, uint32_t K,
    uint32_t k0, uint32_t sub4, /* 0..3 -> 4 threads cooperate on 32 cols! */
    const void* const* d_ptr_arr,
    const void* d_3d_q, const void* d_3d_s, const void* d_3d_b, const float* d_3d_gmult,
    uint32_t bits, uint32_t gs, uint32_t wpr,
    uint8_t* dst_smem_row, float* dst_smem_sw)
{
    const uint32_t col = k0 + sub4 * 8u;
    if (row >= N || col >= K) {
        *reinterpret_cast<uint2*>(dst_smem_row + sub4 * 8u) = make_uint2(0u, 0u);
        if (sub4 == 0u) *dst_smem_sw = 1.0f;
        return;
    }

    /* Fast direct copy for Block-FP8 when blk_k >= 32! */
    if (mat_kind == MAT_BLOCK_FP8 && gs >= 32u) {
        const uint32_t blk_n = (bits > 0u) ? bits : 1u;
        const uint32_t sk_cols = (K + gs - 1u) / gs;
        const uint32_t sn_rows = (N + blk_n - 1u) / blk_n;
        const uint8_t* wr = reinterpret_cast<const uint8_t*>(d_3d_q) + (static_cast<size_t>(eid) * N + row) * K + col;
        const float*   sr = reinterpret_cast<const float*>(d_3d_s)   + (static_cast<size_t>(eid) * sn_rows + (row / blk_n)) * sk_cols;
        *reinterpret_cast<uint2*>(dst_smem_row + sub4 * 8u) = *reinterpret_cast<const uint2*>(wr);
        if (sub4 == 0u) *dst_smem_sw = __ldg(&sr[k0 / gs]);
        return;
    }

    float wv[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (mat_kind == MAT_BF16) {
        const __nv_bfloat16* base = d_ptr_arr
            ? reinterpret_cast<const __nv_bfloat16*>(d_ptr_arr[eid])
            : (reinterpret_cast<const __nv_bfloat16*>(d_3d_q) + static_cast<size_t>(eid) * N * K);
        const uint4 raw = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(base + static_cast<size_t>(row) * K + col), 0ULL);
        unpack_bf16x8_u4(raw, wv);
    } else if (mat_kind == MAT_BF12) {
        const uint32_t gpr = K >> 3u;
        const uint32_t* base = d_ptr_arr
            ? reinterpret_cast<const uint32_t*>(d_ptr_arr[eid])
            : (reinterpret_cast<const uint32_t*>(d_3d_q) + static_cast<size_t>(eid) * N * gpr * 3u);
        const uint32_t* wr = base + (static_cast<size_t>(row) * gpr + (col >> 3u)) * 3u;
        pf_bf12_unpack8_f32(wr[0], wr[1], wr[2], wv);
    } else if (mat_kind == MAT_JANG_AFFINE) {
        const uint32_t gpr = K / gs;
        const size_t erow = static_cast<size_t>(eid) * N + row;
        const uint32_t*      wr = reinterpret_cast<const uint32_t*>(d_3d_q)      + erow * wpr;
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(d_3d_s) + erow * gpr;
        const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(d_3d_b) + erow * gpr;
        const float sc = __bfloat162float(__ldg(&sr[col / gs]));
        const float bi = __bfloat162float(__ldg(&br[col / gs]));
        if (bits == 4u) {
            const uint32_t word = load_u32_l1_noalloc(wr, col >> 3u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = fmaf(static_cast<float>((word >> (j * 4)) & 15u), sc, bi);
        } else if (bits == 8u) {
            const uint2 w2 = load_u2_l1_noalloc(reinterpret_cast<const uint2*>(wr), col >> 3u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) wv[j]     = fmaf(static_cast<float>((w2.x >> (j * 8)) & 255u), sc, bi);
            #pragma unroll
            for (int j = 0; j < 4; ++j) wv[4 + j] = fmaf(static_cast<float>((w2.y >> (j * 8)) & 255u), sc, bi);
        } else {
            const uint32_t mask = (1u << bits) - 1u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t b0 = (col + j) * bits, wi = b0 >> 5u, sh = b0 & 31u;
                uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
                if (sh + bits > 32u && wi + 1u < wpr) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
                wv[j] = fmaf(static_cast<float>(q & mask), sc, bi);
            }
        }
    } else if (mat_kind == MAT_FP4_MICRO) {
        const uint32_t gsh = bits ? 4u : 5u;
        const uint32_t gpr = K >> gsh;
        const size_t erow  = static_cast<size_t>(eid) * N + row;
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(d_3d_q) + erow * (K >> 3u);
        const uint8_t*  sr = reinterpret_cast<const uint8_t*>(d_3d_s)  + erow * gpr;
        const uint32_t word = load_u32_l1_noalloc(wr, col >> 3u);
        const uint8_t  sb   = __ldg(&sr[col >> gsh]);
        const float    gm   = d_3d_gmult ? __ldg(&d_3d_gmult[eid]) : 1.0f;
        const float    sc   = (bits ? fp8_e4m3_to_f32(sb) : decode_ue8m0_f32(sb)) * gm;
        #pragma unroll
        for (int j = 0; j < 8; ++j) wv[j] = decode_e2m1_f32((word >> (j * 4)) & 15u) * sc;
    }

    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(wv[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float sw     = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_sw = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    uint2 q8;
    q8.x = pf_pack4_fp8(wv[0] * inv_sw, wv[1] * inv_sw, wv[2] * inv_sw, wv[3] * inv_sw);
    q8.y = pf_pack4_fp8(wv[4] * inv_sw, wv[5] * inv_sw, wv[6] * inv_sw, wv[7] * inv_sw);
    *reinterpret_cast<uint2*>(dst_smem_row + sub4 * 8u) = q8;
    if (sub4 == 0u) *dst_smem_sw = sw;
}

/* Expert-Grouped FP8 E4M3 Tensor Core (`mma.m16n8k32.e4m3`) Fused Gate + Up + SwiGLU (BM=16, BN=32, BK=32) */
__global__ __launch_bounds__(128, 3) void k_fp8pf_moe_tc_gu_swiglu_e4m3(
    const __nv_fp8_e4m3* __restrict__ x_fp8,       /* [M_pad, H] */
    const float*         __restrict__ s_x,         /* [M_pad] */
    const int32_t*       __restrict__ sorted_pairs,/* [M * top_k] */
    const SparkMoeTile16* __restrict__ tiles,
    const uint32_t*      __restrict__ d_num_tiles,
    const void* const*   __restrict__ d_exp_gate_w,
    const void* const*   __restrict__ d_exp_up_w,
    const void*          __restrict__ d_gate_q, const void* __restrict__ d_gate_s, const void* __restrict__ d_gate_b, const float* __restrict__ d_gate_gm,
    const void*          __restrict__ d_up_q,   const void* __restrict__ d_up_s,   const void* __restrict__ d_up_b,   const float* __restrict__ d_up_gm,
    float*               __restrict__ mid_out_f32, /* [M * top_k, inter_loc] */
    uint32_t top_k, uint32_t inter_loc, uint32_t H,
    uint32_t mat_kind, uint32_t bits, uint32_t gs, uint32_t gu_wpr,
    uint32_t mlp_act, float limit)
{
    PfPdlGuard pdl_guard;
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;

    // Rows are written 8 bytes at a time, so each must start on an 8-byte boundary.
    __shared__ __align__(16) uint8_t sA[16][40];
    __shared__ __align__(16) uint8_t sBG[32][40];
    __shared__ __align__(16) uint8_t sBU[32][40];
    __shared__ float sSBG[32];
    __shared__ float sSBU[32];
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_pair[16];
    __shared__ float   s_sx[16];

    const SparkMoeTile16 tl = tiles[tile_idx];
    const uint32_t eid  = static_cast<uint32_t>(tl.expert_id);
    const uint32_t pcnt = static_cast<uint32_t>(tl.pair_cnt);
    const uint32_t bn   = blockIdx.x * 32u;
    if (bn >= inter_loc) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u; /* 0..3 -> 8 N-cols/warp = 1 m16n8k32 MMA for Gate + 1 for Up! */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u; /* 0..7 */
    const uint32_t t    = lane & 3u;  /* 0..3 */

    if (tid < 16u) {
        if (tid < pcnt) {
            const int32_t pidx = sorted_pairs[tl.pair_start + static_cast<int32_t>(tid)];
            const int32_t tok  = pidx / static_cast<int32_t>(top_k);
            s_pair[tid] = pidx;
            s_tok[tid]  = tok;
            s_sx[tid]   = s_x[tok];
        } else {
            s_pair[tid] = -1;
            s_tok[tid]  = 0;
            s_sx[tid]   = 0.0f;
        }
    }
    __syncthreads();

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
    const uint32_t brow = tid >> 2u; /* 0..31 */
    const uint32_t sub4 = tid & 3u;  /* 0..3 */
    const uint8_t* x_u8 = reinterpret_cast<const uint8_t*>(x_fp8);

    for (uint32_t k0 = 0u; k0 < H; k0 += 32u) {
        if (tid < 64u) {
            const uint32_t ar = tid >> 2u;       /* 0..15 */
            const uint32_t ac = (tid & 3u) * 8u; /* 0..24 */
            uint2 xv = make_uint2(0u, 0u);
            if (ar < pcnt) {
                xv = *reinterpret_cast<const uint2*>(x_u8 + static_cast<size_t>(s_tok[ar]) * H + k0 + ac);
            }
            *reinterpret_cast<uint2*>(&sA[ar][ac]) = xv;
        }
        pf_unpack_expert_row32_to_fp8(
            mat_kind, eid, bn + brow, inter_loc, H, k0, sub4,
            d_exp_gate_w, d_gate_q, d_gate_s, d_gate_b, d_gate_gm, bits, gs, gu_wpr,
            sBG[brow], &sSBG[brow]);
        pf_unpack_expert_row32_to_fp8(
            mat_kind, eid, bn + brow, inter_loc, H, k0, sub4,
            d_exp_up_w, d_up_q, d_up_s, d_up_b, d_up_gm, bits, gs, gu_wpr,
            sBU[brow], &sSBU[brow]);
        __syncthreads();

        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[g][t * 4u]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[g + 8u][t * 4u]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[g][t * 4u + 16u]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[g + 8u][t * 4u + 16u]);

        const uint32_t rn  = warp * 8u + g;
        const uint32_t c0  = warp * 8u + t * 2u;
        const uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&sBG[rn][t * 4u]);
        const uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&sBG[rn][t * 4u + 16u]);
        const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&sBU[rn][t * 4u]);
        const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&sBU[rn][t * 4u + 16u]);

        float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
        float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
        mma_m16n8k32_e4m3(tg0, tg1, tg2, tg3, a0, a1, a2, a3, bg0, bg1);
        mma_m16n8k32_e4m3(tu0, tu1, tu2, tu3, a0, a1, a2, a3, bu0, bu1);

        const float sbg0 = sSBG[c0], sbg1 = sSBG[c0 + 1u];
        const float sbu0 = sSBU[c0], sbu1 = sSBU[c0 + 1u];
        cg0 = fmaf(tg0, sbg0, cg0); cg1 = fmaf(tg1, sbg1, cg1);
        cg2 = fmaf(tg2, sbg0, cg2); cg3 = fmaf(tg3, sbg1, cg3);
        cu0 = fmaf(tu0, sbu0, cu0); cu1 = fmaf(tu1, sbu1, cu1);
        cu2 = fmaf(tu2, sbu0, cu2); cu3 = fmaf(tu3, sbu1, cu3);
        __syncthreads();
    }

    const uint32_t col0 = bn + warp * 8u + t * 2u;
    const uint32_t col1 = col0 + 1u;
    const float sx0 = s_sx[g], sx1 = s_sx[g + 8u];
    if (g < pcnt) {
        const size_t base = static_cast<size_t>(s_pair[g]) * inter_loc;
        if (col0 < inter_loc) mid_out_f32[base + col0] = pf_mlp_act_eval(cg0 * sx0, cu0 * sx0, mlp_act, limit);
        if (col1 < inter_loc) mid_out_f32[base + col1] = pf_mlp_act_eval(cg1 * sx0, cu1 * sx0, mlp_act, limit);
    }
    if (g + 8u < pcnt) {
        const size_t base = static_cast<size_t>(s_pair[g + 8u]) * inter_loc;
        if (col0 < inter_loc) mid_out_f32[base + col0] = pf_mlp_act_eval(cg2 * sx1, cu2 * sx1, mlp_act, limit);
        if (col1 < inter_loc) mid_out_f32[base + col1] = pf_mlp_act_eval(cg3 * sx1, cu3 * sx1, mlp_act, limit);
    }
}

/* Expert-Grouped FP8 E4M3 Tensor Core (`mma.m16n8k32.e4m3`) Weighted Down Projection -> `pair_out [M * top_k, out_dim]` */
__global__ __launch_bounds__(128, 3) void k_fp8pf_moe_tc_down_e4m3(
    const __nv_fp8_e4m3* __restrict__ mid_fp8,     /* [M * top_k, inter_loc] */
    const float*         __restrict__ s_mid,       /* [M * top_k] */
    const float*         __restrict__ route_w,     /* [M * top_k] */
    const int32_t*       __restrict__ sorted_pairs,/* [M * top_k] */
    const SparkMoeTile16* __restrict__ tiles,
    const uint32_t*      __restrict__ d_num_tiles,
    const void* const*   __restrict__ d_exp_down_w,
    const void*          __restrict__ d_down_q, const void* __restrict__ d_down_s, const void* __restrict__ d_down_b, const float* __restrict__ d_down_gm,
    float*               __restrict__ pair_out,    /* [M * top_k, out_dim] */
    uint32_t out_dim, uint32_t inter_loc,
    uint32_t mat_kind, uint32_t bits, uint32_t gs, uint32_t dn_wpr)
{
    PfPdlGuard pdl_guard;
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;

    __shared__ __align__(16) uint8_t sA[16][40];
    __shared__ __align__(16) uint8_t sBD[32][40];
    __shared__ float sSBD[32];
    __shared__ int32_t s_pair[16];
    __shared__ float   s_scale[16];

    const SparkMoeTile16 tl = tiles[tile_idx];
    const uint32_t eid  = static_cast<uint32_t>(tl.expert_id);
    const uint32_t pcnt = static_cast<uint32_t>(tl.pair_cnt);
    const uint32_t bn   = blockIdx.x * 32u;
    if (bn >= out_dim) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;

    if (tid < 16u) {
        if (tid < pcnt) {
            const int32_t pidx = sorted_pairs[tl.pair_start + static_cast<int32_t>(tid)];
            s_pair[tid]  = pidx;
            s_scale[tid] = s_mid[pidx] * route_w[pidx];
        } else {
            s_pair[tid]  = -1;
            s_scale[tid] = 0.0f;
        }
    }
    __syncthreads();

    float cd0 = 0.0f, cd1 = 0.0f, cd2 = 0.0f, cd3 = 0.0f;
    const uint32_t brow = tid >> 2u;
    const uint32_t sub4 = tid & 3u;
    const uint8_t* m_u8 = reinterpret_cast<const uint8_t*>(mid_fp8);

    for (uint32_t k0 = 0u; k0 < inter_loc; k0 += 32u) {
        if (tid < 64u) {
            const uint32_t ar = tid >> 2u;
            const uint32_t ac = (tid & 3u) * 8u;
            uint2 mv = make_uint2(0u, 0u);
            if (ar < pcnt) {
                mv = *reinterpret_cast<const uint2*>(m_u8 + static_cast<size_t>(s_pair[ar]) * inter_loc + k0 + ac);
            }
            *reinterpret_cast<uint2*>(&sA[ar][ac]) = mv;
        }
        pf_unpack_expert_row32_to_fp8(
            mat_kind, eid, bn + brow, out_dim, inter_loc, k0, sub4,
            d_exp_down_w, d_down_q, d_down_s, d_down_b, d_down_gm, bits, gs, dn_wpr,
            sBD[brow], &sSBD[brow]);
        __syncthreads();

        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[g][t * 4u]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[g + 8u][t * 4u]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[g][t * 4u + 16u]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[g + 8u][t * 4u + 16u]);

        const uint32_t rn  = warp * 8u + g;
        const uint32_t c0  = warp * 8u + t * 2u;
        const uint32_t bd0 = *reinterpret_cast<const uint32_t*>(&sBD[rn][t * 4u]);
        const uint32_t bd1 = *reinterpret_cast<const uint32_t*>(&sBD[rn][t * 4u + 16u]);

        float td0 = 0.0f, td1 = 0.0f, td2 = 0.0f, td3 = 0.0f;
        mma_m16n8k32_e4m3(td0, td1, td2, td3, a0, a1, a2, a3, bd0, bd1);
        const float sbd0 = sSBD[c0], sbd1 = sSBD[c0 + 1u];
        cd0 = fmaf(td0, sbd0, cd0); cd1 = fmaf(td1, sbd1, cd1);
        cd2 = fmaf(td2, sbd0, cd2); cd3 = fmaf(td3, sbd1, cd3);
        __syncthreads();
    }

    const uint32_t col0 = bn + warp * 8u + t * 2u;
    const uint32_t col1 = col0 + 1u;
    const float sc0 = s_scale[g], sc1 = s_scale[g + 8u];
    if (g < pcnt) {
        const size_t base = static_cast<size_t>(s_pair[g]) * out_dim;
        if (col0 < out_dim) pair_out[base + col0] = cd0 * sc0;
        if (col1 < out_dim) pair_out[base + col1] = cd1 * sc0;
    }
    if (g + 8u < pcnt) {
        const size_t base = static_cast<size_t>(s_pair[g + 8u]) * out_dim;
        if (col0 < out_dim) pair_out[base + col0] = cd2 * sc1;
        if (col1 < out_dim) pair_out[base + col1] = cd3 * sc1;
    }
}

/* Deterministic Fixed-Order `k = 0 .. top_k - 1` Pair Combine -> `out_f32 [M, out_dim]` */
__global__ __launch_bounds__(256, 4) void k_fp8pf_moe_combine_pairs(
    const float* __restrict__ pair_out, /* [M, top_k, out_dim] */
    float*       __restrict__ out_f32,  /* [M, out_dim] */
    uint32_t M, uint32_t top_k, uint32_t out_dim)
{
    PfPdlGuard pdl_guard;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * out_dim;
    if (idx >= tot) return;
    const uint32_t m   = static_cast<uint32_t>(idx / out_dim);
    const uint32_t col = static_cast<uint32_t>(idx - static_cast<size_t>(m) * out_dim);
    const float* base  = pair_out + static_cast<size_t>(m) * top_k * out_dim + col;
    float sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) sum += base[static_cast<size_t>(k) * out_dim];
    out_f32[idx] = sum;
}

/* Fallback raw FP8 dot kernel if cuBLASLt ever rejects an exotic shape */
__global__ __launch_bounds__(256, 3) void k_fp8pf_row_fallback(
    const __nv_fp8_e4m3* __restrict__ x,
    const __nv_fp8_e4m3* __restrict__ w,
    __nv_bfloat16*       __restrict__ out_c,
    uint32_t M_pad, uint32_t nc, uint32_t N_ldc, uint32_t K)
{
    const size_t wid  = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= static_cast<size_t>(M_pad) * nc) return;
    const uint32_t m = static_cast<uint32_t>(wid / nc);
    const uint32_t r = static_cast<uint32_t>(wid - static_cast<size_t>(m) * nc);
    const uint8_t* xr = reinterpret_cast<const uint8_t*>(x) + static_cast<size_t>(m) * K;
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(r) * K;
    float sum = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        sum = fmaf(fp8_e4m3_to_f32(xr[k]), fp8_e4m3_to_f32(wr[k]), sum);
    }
    sum = pf_warp_sum(sum);
    if (lane == 0u) out_c[static_cast<size_t>(m) * N_ldc + r] = __float2bfloat16_rn(sum);
}

/* ============================================================================
 * 5. Persistent Row-Scaled FP8 E4M3 cuBLASLt Engine with L2-Persisting
 *    Double-Buffered Async Side-Stream (`deq_stream`) Weight Dequant!
 * ============================================================================ */

struct SparkLtPlanKey {
    uint32_t M_pad;
    uint32_t nc;
    uint32_t N_ldc;
    uint32_t K;
    bool operator==(const SparkLtPlanKey& o) const noexcept {
        return M_pad == o.M_pad && nc == o.nc && N_ldc == o.N_ldc && K == o.K;
    }
};

struct SparkLtPlanKeyHash {
    size_t operator()(const SparkLtPlanKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.M_pad) * 0x9E3779B97F4A7C15ULL)
                   ^ (static_cast<uint64_t>(k.nc)    * 0xBF58476D1CE4E5B9ULL)
                   ^ (static_cast<uint64_t>(k.N_ldc) * 0x94D049BB133111EBULL)
                   ^ static_cast<uint64_t>(k.K);
        return static_cast<size_t>(h ^ (h >> 30));
    }
};

struct SparkLtPlan {
    cublasLtMatmulDesc_t   op = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    bool valid = false;
};

struct SparkFp8PrefillEngine {
    bool tune_plans = true;
    cublasLtHandle_t lt = nullptr;
    cudaStream_t     deq_stream = nullptr;
    cudaEvent_t      ev_deq_done[2] = { nullptr, nullptr };
    cudaEvent_t      ev_w_done[2]   = { nullptr, nullptr };
    cudaEvent_t      ev_sw_done[3]  = { nullptr, nullptr, nullptr };
    void*            d_ws = nullptr;
    size_t           ws_bytes = 32ULL << 20;

    /* Contiguous 2-slot L2-persisting FP8 weight tile arena (`2 * cap_tile_bytes <= 21 MiB <= 24 MiB GB10 L2!`) */
    __nv_fp8_e4m3*   d_w_arena = nullptr;
    __nv_fp8_e4m3*   d_w_fp8[2] = { nullptr, nullptr };
    size_t           cap_tile_bytes = 0;
    bool             l2_persisting_set = false;

    float*           d_sw[3] = { nullptr, nullptr, nullptr };
    size_t           cap_n = 0;

    __nv_fp8_e4m3*   d_x_fp8 = nullptr;
    size_t           cap_x = 0;
    float*           d_sx = nullptr;
    float*           d_sx_alt = nullptr;
    size_t           cap_m = 0;

    __nv_bfloat16*   d_c0 = nullptr;
    __nv_bfloat16*   d_c1 = nullptr;
    size_t           cap_c = 0;

    __nv_bfloat16*   d_q_bf16 = nullptr;
    size_t           cap_q_bf16 = 0;
    float*           d_split_buf = nullptr;
    size_t           cap_split_floats = 0;

    /* GPU-Grouped MoE Prefill scratch */
    float*           d_moe_logits_pf = nullptr;
    size_t           cap_moe_logits = 0;
    int32_t*         d_moe_ids_pf = nullptr;
    float*           d_moe_w_pf = nullptr;
    int32_t*         d_moe_sorted_pairs = nullptr;
    size_t           cap_moe_pairs = 0;
    SparkMoeTile16*  d_moe_tiles = nullptr;
    size_t           cap_moe_tiles = 0;
    uint32_t*        d_moe_num_tiles = nullptr;
    float*           d_moe_mid_f32 = nullptr;
    __nv_fp8_e4m3*   d_moe_mid_fp8 = nullptr;
    size_t           cap_moe_mid = 0;
    float*           d_moe_mid_sx = nullptr;
    float*           d_moe_pair_out = nullptr;
    size_t           cap_moe_pout = 0;

    /* Pre-quantized activation tracking */
    const float*     last_x_tag = nullptr;
    uint32_t         last_x_M = 0, last_x_K = 0;
    bool             last_x_h32 = false;

    /* 2-Slot Async Prefetch Cache on `deq_stream` (allows o_proj + gate_proj BOTH prefetched during FlashAttn!) */
    struct SparkQkvaPrefetch {
        const BeMatrix* wq  = nullptr;
        const BeMatrix* wk  = nullptr;
        const BeMatrix* wv  = nullptr;
        const BeMatrix* wag = nullptr;
    };
    const void*      pref_slot_ptr[2]     = { nullptr, nullptr };
    uint32_t         pref_slot_n0[2]      = { 0u, 0u };
    uint32_t         pref_slot_nc[2]      = { 0u, 0u };
    int              pref_slot_sw[2]      = { -1, -1 };
    bool             pref_slot_is_qkva[2] = { false, false };
    int              last_used_w_slot     = 0;

    void clear_pref_cache() {
        for (int i = 0; i < 2; ++i) {
            pref_slot_ptr[i]     = nullptr;
            pref_slot_n0[i]      = 0u;
            pref_slot_nc[i]      = 0u;
            pref_slot_sw[i]      = -1;
            pref_slot_is_qkva[i] = false;
        }
    }
    int find_pref_slot(const void* ptr, uint32_t n0, uint32_t nc, bool is_qkva) const {
        if (!ptr) return -1;
        for (int i = 0; i < 2; ++i) {
            if (pref_slot_ptr[i] == ptr && pref_slot_n0[i] == n0 && pref_slot_nc[i] == nc &&
                pref_slot_is_qkva[i] == is_qkva && pref_slot_sw[i] >= 0) {
                return i;
            }
        }
        return -1;
    }

    /* Optional TP RoCEv2 handle for Rank-0 cuBLASLt heuristic consensus + fused c0 MXFP8 AllReduce */
    void*            roce_comm = nullptr;
    uint32_t         tp_rank = 0;
    uint32_t         tp_world_size = 1;
    int32_t        (*roce_bcast_fn)(void*, void*) = nullptr;
    int32_t        (*roce_c0_mxfp8_fn)(
        void*, const void*, const float*, const float*, const float*,
        float*, const float*, const float*, float*, void*, float*,
        uint32_t, uint32_t, uint32_t, float, float, float, uint32_t, uint32_t, void*) = nullptr;
    int32_t        (*roce_c0_mxfp8_bf16x_fn)(
        void*, const void*, const float*, const float*, const float*,
        void*, const float*, const float*, float*, void*, float*,
        uint32_t, uint32_t, uint32_t, float, float, float, uint32_t, uint32_t, void*) = nullptr;

    struct SparkLtAlgoBucketKey {
        uint32_t m_bucket, nc, n_ldc, K;
        bool operator==(const SparkLtAlgoBucketKey& o) const {
            return m_bucket == o.m_bucket && nc == o.nc && n_ldc == o.n_ldc && K == o.K;
        }
    };
    struct SparkLtAlgoBucketKeyHash {
        size_t operator()(const SparkLtAlgoBucketKey& k) const {
            size_t h = std::hash<uint32_t>{}(k.m_bucket);
            h ^= std::hash<uint32_t>{}(k.nc)    + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(k.n_ldc) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(k.K)     + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };
    static inline uint32_t fp8_lt_m_bucket(uint32_t M) {
        if (M <= 16u)   return 16u;
        if (M <= 32u)   return 32u;
        if (M <= 64u)   return 64u;
        if (M <= 128u)  return 128u;
        if (M <= 256u)  return 256u;
        if (M <= 512u)  return 512u;
        if (M <= 2048u) return 2048u;
        return (M + 255u) & ~255u;
    }
    std::unordered_map<SparkLtPlanKey, SparkLtPlan, SparkLtPlanKeyHash> plans;
    std::unordered_map<SparkLtAlgoBucketKey, cublasLtMatmulAlgo_t, SparkLtAlgoBucketKeyHash> lt_algo_cache;
    bool smem_configured = false;
    bool alloc_ok = true;

    bool lookup_algo(uint32_t M_pad, uint32_t nc, uint32_t N_ldc, uint32_t K, cublasLtMatmulAlgo_t& out_algo) const {
        const SparkLtAlgoBucketKey bk{ fp8_lt_m_bucket(M_pad), nc, N_ldc, K };
        auto it = lt_algo_cache.find(bk);
        if (it == lt_algo_cache.end()) return false;
        out_algo = it->second;
        return true;
    }
    void store_algo(uint32_t M_pad, uint32_t nc, uint32_t N_ldc, uint32_t K, const cublasLtMatmulAlgo_t& algo) {
        const SparkLtAlgoBucketKey bk{ fp8_lt_m_bucket(M_pad), nc, N_ldc, K };
        lt_algo_cache[bk] = algo;
    }

    /* A tuning call may fail without harm, but its error stays pending, and the next launch helper that checks
     * cudaGetLastError() after its first kernel would take it for its own and skip the kernels that follow. */
    static bool fp8_pf_debug_enabled() {
        const char* dbg = std::getenv("BE_DEBUG");
        return (dbg != nullptr && dbg[0] == '1' && dbg[1] == '\0');
    }

    static bool optional_call(cudaError_t rc, const char* what) {
        if (rc == cudaSuccess) return true;
        fprintf(stderr, "[fp8_pf] %s not available: %s\n", what, cudaGetErrorString(rc));
        (void)cudaGetLastError();
        return false;
    }

    static bool optional_call_silent(cudaError_t rc, const char* what) {
        if (rc == cudaSuccess) return true;
        if (fp8_pf_debug_enabled()) {
            fprintf(stderr, "[fp8_pf] %s not available: %s\n", what, cudaGetErrorString(rc));
        }
        (void)cudaGetLastError();
        return false;
    }

    /* Clamps persisting L2 request to hardware max_l2 & max_win; returns 0 when unavailable (max_l2 <= 0). */
    static size_t choose_persisting_l2_bytes(size_t requested_bytes, int max_l2, int max_win) {
        if (requested_bytes == 0u || max_l2 <= 0) return 0u;
        if (max_l2 < (4 << 20)) return 0u;
        size_t persist_b = std::min<size_t>(requested_bytes, static_cast<size_t>(max_l2));
        if (max_win > 0) persist_b = std::min<size_t>(persist_b, static_cast<size_t>(max_win));
        return persist_b;
    }

    void init_once() {
        if (lt) return;
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) { alloc_ok = false; return; }
        if (!smem_configured) {
            optional_call(cudaFuncSetAttribute(k_mega_fp8_swiglu_to_row_fp8, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536), "64 KiB swiglu shared memory");
            optional_call(cudaFuncSetAttribute(k_mega_rmsnorm_quant_fp8, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536), "64 KiB norm shared memory");
            smem_configured = true;
        }
        int lo_prio = 0, hi_prio = 0;
        if (cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio) == cudaSuccess && lo_prio != hi_prio) {
            cudaStreamCreateWithPriority(&deq_stream, cudaStreamNonBlocking, lo_prio);
        } else {
            cudaStreamCreateWithFlags(&deq_stream, cudaStreamNonBlocking);
        }
        for (int i = 0; i < 2; ++i) {
            cudaEventCreateWithFlags(&ev_deq_done[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev_w_done[i],   cudaEventDisableTiming);
            optional_call(cudaEventRecord(ev_deq_done[i], 0), "event");
            optional_call(cudaEventRecord(ev_w_done[i],   0), "event");
        }
        for (int i = 0; i < 3; ++i) {
            cudaEventCreateWithFlags(&ev_sw_done[i], cudaEventDisableTiming);
            optional_call(cudaEventRecord(ev_sw_done[i], 0), "event");
        }
        if (cudaMalloc(&d_ws, ws_bytes) != cudaSuccess) alloc_ok = false;
    }

    void destroy() {
        if (deq_stream) cudaStreamSynchronize(deq_stream);
        for (auto& kv : plans) {
            if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
            if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
            if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
            if (kv.second.op) cublasLtMatmulDescDestroy(kv.second.op);
        }
        plans.clear();
        lt_algo_cache.clear();
        if (d_w_arena)   { cudaFree(d_w_arena);   d_w_arena = nullptr; d_w_fp8[0] = d_w_fp8[1] = nullptr; }
        for (int i = 0; i < 3; ++i) if (d_sw[i]) { cudaFree(d_sw[i]); d_sw[i] = nullptr; }
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_x_fp8); cf(d_sx); cf(d_sx_alt); cf(d_c0); cf(d_c1);
        cf(d_q_bf16); cf(d_split_buf); cf(d_ws);
        cf(d_moe_logits_pf); cf(d_moe_ids_pf); cf(d_moe_w_pf); cf(d_moe_sorted_pairs);
        cf(d_moe_tiles); cf(d_moe_num_tiles); cf(d_moe_mid_f32); cf(d_moe_mid_fp8);
        cf(d_moe_mid_sx); cf(d_moe_pair_out);
        cap_tile_bytes = cap_n = cap_x = cap_m = cap_c = cap_q_bf16 = cap_split_floats = 0;
        cap_moe_logits = cap_moe_pairs = cap_moe_tiles = cap_moe_mid = cap_moe_pout = 0;
        for (int i = 0; i < 2; ++i) {
            if (ev_deq_done[i]) { cudaEventDestroy(ev_deq_done[i]); ev_deq_done[i] = nullptr; }
            if (ev_w_done[i])   { cudaEventDestroy(ev_w_done[i]);   ev_w_done[i] = nullptr; }
        }
        for (int i = 0; i < 3; ++i) {
            if (ev_sw_done[i])  { cudaEventDestroy(ev_sw_done[i]);  ev_sw_done[i] = nullptr; }
        }
        if (deq_stream) { cudaStreamDestroy(deq_stream); deq_stream = nullptr; }
        if (lt)         { cublasLtDestroy(lt);           lt = nullptr; }
    }

    /* Choose full-matrix tile up to 136 MiB (overridable via BE_FP8_TILE_MB for L2-resident A/B sweeps),
     * tiling only giant >136 MiB vocab LM heads; double-buffered async deq_stream overlaps next matrix! */
    static inline uint32_t choose_tile_n(uint32_t N, uint32_t K) {
        static const size_t kTargetTileBytes = []() -> size_t {
            if (const char* ev = std::getenv("BE_FP8_TILE_MB"); ev && ev[0]) {
                const long mb = std::strtol(ev, nullptr, 10);
                if (mb >= 4 && mb <= 512) return static_cast<size_t>(mb) << 20u;
            }
            return 142606336ULL; /* 136 MiB: 1 full tile for 19968x6656 (132.9 MiB)! */
        }();
        if (static_cast<size_t>(N) * K <= kTargetTileBytes) return N;
        uint32_t max_rows = static_cast<uint32_t>(kTargetTileBytes / std::max(K, 1u));
        uint32_t nt = max_rows & ~255u;
        if (nt < 256u) nt = max_rows & ~63u;
        if (nt < 64u)  nt = max_rows & ~15u;
        if (nt < 16u)  nt = 16u;
        return std::min(nt, N);
    }

    void bind_l2_persisting(cudaStream_t main_stream) {
        if (l2_persisting_set || !d_x_fp8 || cap_x == 0) return;
        l2_persisting_set = true;
        /* Opt-in only via BE_L2_PERSIST=1: on GB10 24 MiB L2, pinning d_x_fp8 with missProp=Streaming
         * evicts weight tiles and decode activations from L2; normal LRU policy is strictly faster. */
        const char* penv = std::getenv("BE_L2_PERSIST");
        if (!penv || penv[0] != '1') return;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            dev = 0;
        }
        int max_l2 = 0, max_win = 0;
        if (!optional_call_silent(cudaDeviceGetAttribute(&max_l2, cudaDevAttrMaxPersistingL2CacheSize, dev), "max persisting L2") ||
            max_l2 <= 0) {
            if (max_l2 <= 0 && fp8_pf_debug_enabled()) {
                fprintf(stderr, "[fp8_pf] persisting L2 unsupported on dev %d (max_l2=%d); skipping\n", dev, max_l2);
            }
            return;
        }
        if (cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            max_win = 0;
        }
        const size_t persist_b = choose_persisting_l2_bytes(cap_x, max_l2, max_win);
        if (persist_b == 0u) return;
        if (optional_call_silent(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_b), "persisting L2")) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = d_x_fp8;
            attr.accessPolicyWindow.num_bytes = persist_b;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
            optional_call_silent(cudaStreamSetAttribute(main_stream, cudaStreamAttributeAccessPolicyWindow, &attr), "persisting L2 window");
        }
    }

    bool ensure(uint32_t M_pad, uint32_t N, uint32_t K, cudaStream_t main_stream) {
        init_once();
        if (!alloc_ok) return false;
        const uint32_t nt = choose_tile_n(N, K);
        const size_t need_tile = std::max<size_t>(static_cast<size_t>(nt) * K, 10485760ULL);
        if (need_tile > cap_tile_bytes) {
            cudaStreamSynchronize(deq_stream);
            cudaStreamSynchronize(main_stream);
            if (d_w_arena) cudaFree(d_w_arena);
            d_w_arena = nullptr;
            if (cudaMalloc(&d_w_arena, 2ULL * need_tile) != cudaSuccess) { alloc_ok = false; cap_tile_bytes = 0; return false; }
            cap_tile_bytes = need_tile;
            d_w_fp8[0] = d_w_arena;
            d_w_fp8[1] = d_w_arena + cap_tile_bytes;
            clear_pref_cache();
            l2_persisting_set = false;
        }
        bind_l2_persisting(main_stream);

        if (N > cap_n) {
            cudaStreamSynchronize(deq_stream);
            cudaStreamSynchronize(main_stream);
            for (int i = 0; i < 3; ++i) { if (d_sw[i]) cudaFree(d_sw[i]); d_sw[i] = nullptr; }
            const size_t want_n = std::max<size_t>(N, 262272ULL);
            for (int i = 0; i < 3; ++i) {
                if (cudaMalloc(&d_sw[i], want_n * sizeof(float)) != cudaSuccess) { alloc_ok = false; cap_n = 0; return false; }
            }
            cap_n = want_n;
            clear_pref_cache();
        }
        const size_t nx = static_cast<size_t>(M_pad) * K;
        if (nx > cap_x) {
            const size_t new_cap = std::max<size_t>(nx, 4096ULL * 19968ULL);
            __nv_fp8_e4m3* grown = nullptr;
            if (cudaMalloc(&grown, new_cap) != cudaSuccess) { alloc_ok = false; return false; }
            if (d_x_fp8 && last_x_tag && cap_x > 0) {
                /* Wait for all work on main_stream AND finish D2D copy BEFORE freeing old d_x_fp8 (zero async UAF!) */
                cudaMemcpyAsync(grown, d_x_fp8, cap_x, cudaMemcpyDeviceToDevice, main_stream);
                cudaStreamSynchronize(main_stream);
            }
            if (d_x_fp8) cudaFree(d_x_fp8);
            d_x_fp8 = grown;
            cap_x = new_cap;
            l2_persisting_set = false;
        }
        bind_l2_persisting(main_stream);
        if (M_pad > cap_m) {
            cudaStreamSynchronize(main_stream);
            if (d_sx) cudaFree(d_sx);
            if (d_sx_alt) cudaFree(d_sx_alt);
            d_sx = d_sx_alt = nullptr;
            const size_t want_m = std::max<size_t>(M_pad, 4096ULL);
            if (cudaMalloc(&d_sx,     want_m * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_sx_alt, want_m * sizeof(float)) != cudaSuccess) {
                alloc_ok = false; cap_m = 0; return false;
            }
            cap_m = want_m;
            last_x_tag = nullptr;
        }
        const size_t nc = static_cast<size_t>(M_pad) * N;
        if (nc > cap_c) {
            cudaStreamSynchronize(main_stream);
            if (d_c0) cudaFree(d_c0);
            if (d_c1) cudaFree(d_c1);
            d_c0 = d_c1 = nullptr;
            const size_t want_c = std::max<size_t>(nc, 4096ULL * 19968ULL);
            if (cudaMalloc(&d_c0, want_c * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMalloc(&d_c1, want_c * sizeof(__nv_bfloat16)) != cudaSuccess) {
                alloc_ok = false; cap_c = 0; return false;
            }
            cap_c = want_c;
        }
        return true;
    }

    __nv_bfloat16* ensure_q_bf16(size_t elems) {
        if (elems > cap_q_bf16) {
            if (d_q_bf16) cudaFree(d_q_bf16);
            d_q_bf16 = nullptr;
            const size_t want = std::max<size_t>(elems, 4096ULL * 4096ULL);
            if (cudaMalloc(&d_q_bf16, want * sizeof(__nv_bfloat16)) != cudaSuccess) { cap_q_bf16 = 0; return nullptr; }
            cap_q_bf16 = want;
        }
        return d_q_bf16;
    }

    float* ensure_split_buf(size_t floats) {
        if (floats > cap_split_floats) {
            if (d_split_buf) cudaFree(d_split_buf);
            d_split_buf = nullptr;
            const size_t want = std::max<size_t>(floats, 16ULL * 64ULL * 24ULL * 258ULL);
            if (cudaMalloc(&d_split_buf, want * sizeof(float)) != cudaSuccess) { cap_split_floats = 0; return nullptr; }
            cap_split_floats = want;
        }
        return d_split_buf;
    }

    bool ensure_moe_scratch(uint32_t M, uint32_t E, uint32_t top_k, uint32_t inter_loc, uint32_t out_dim, cudaStream_t stream) {
        const size_t need_log   = static_cast<size_t>(M) * E;
        const size_t need_pairs = static_cast<size_t>(M) * top_k;
        const size_t need_tiles = ((need_pairs + 15ULL) >> 4ULL) + E + 16ULL;
        const size_t need_mid   = ((need_pairs + 15ULL) & ~15ULL) * inter_loc;
        const size_t need_pout  = need_pairs * out_dim;

        if (!d_moe_num_tiles) {
            if (cudaMalloc(&d_moe_num_tiles, sizeof(uint32_t)) != cudaSuccess) return false;
        }
        if (need_log > cap_moe_logits) {
            cudaStreamSynchronize(stream);
            if (d_moe_logits_pf) cudaFree(d_moe_logits_pf);
            d_moe_logits_pf = nullptr;
            const size_t w = std::max<size_t>(need_log, 2048ULL * 512ULL);
            if (cudaMalloc(&d_moe_logits_pf, w * sizeof(float)) != cudaSuccess) { cap_moe_logits = 0; return false; }
            cap_moe_logits = w;
        }
        if (need_pairs > cap_moe_pairs) {
            cudaStreamSynchronize(stream);
            if (d_moe_ids_pf)       cudaFree(d_moe_ids_pf);
            if (d_moe_w_pf)         cudaFree(d_moe_w_pf);
            if (d_moe_sorted_pairs) cudaFree(d_moe_sorted_pairs);
            if (d_moe_mid_sx)       cudaFree(d_moe_mid_sx);
            d_moe_ids_pf = d_moe_sorted_pairs = nullptr;
            d_moe_w_pf = d_moe_mid_sx = nullptr;
            const size_t w = std::max<size_t>((need_pairs + 15ULL) & ~15ULL, 2048ULL * 16ULL);
            if (cudaMalloc(&d_moe_ids_pf,       w * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_moe_w_pf,         w * sizeof(float))   != cudaSuccess ||
                cudaMalloc(&d_moe_sorted_pairs, w * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_moe_mid_sx,       w * sizeof(float))   != cudaSuccess) {
                cap_moe_pairs = 0; return false;
            }
            cap_moe_pairs = w;
        }
        if (need_tiles > cap_moe_tiles) {
            cudaStreamSynchronize(stream);
            if (d_moe_tiles) cudaFree(d_moe_tiles);
            d_moe_tiles = nullptr;
            const size_t w = std::max<size_t>(need_tiles, 4624ULL);
            if (cudaMalloc(&d_moe_tiles, w * sizeof(SparkMoeTile16)) != cudaSuccess) { cap_moe_tiles = 0; return false; }
            cap_moe_tiles = w;
        }
        if (need_mid > cap_moe_mid) {
            cudaStreamSynchronize(stream);
            if (d_moe_mid_f32) cudaFree(d_moe_mid_f32);
            if (d_moe_mid_fp8) cudaFree(d_moe_mid_fp8);
            d_moe_mid_f32 = nullptr; d_moe_mid_fp8 = nullptr;
            const size_t w = std::max<size_t>(need_mid, 8192ULL * 1792ULL);
            if (cudaMalloc(&d_moe_mid_f32, w * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_moe_mid_fp8, w * sizeof(__nv_fp8_e4m3)) != cudaSuccess) {
                cap_moe_mid = 0; return false;
            }
            cap_moe_mid = w;
        }
        if (need_pout > cap_moe_pout) {
            cudaStreamSynchronize(stream);
            if (d_moe_pair_out) cudaFree(d_moe_pair_out);
            d_moe_pair_out = nullptr;
            const size_t w = std::max<size_t>(need_pout, 8192ULL * 2048ULL);
            if (cudaMalloc(&d_moe_pair_out, w * sizeof(float)) != cudaSuccess) { cap_moe_pout = 0; return false; }
            cap_moe_pout = w;
        }
        return true;
    }

    void invalidate_x_cache() {
        last_x_tag = nullptr;
    }

    /* Pre-allocate FP8 scratch (under BeFastPageGuard!) and pre-tune canonical (M_pad, N, K) cuBLASLt plans at load
     * so the very first Cold Prefill pays 0 ms autotune/cudaMalloc overhead! */
    void prewarm_shape(uint32_t M_pad, uint32_t N, uint32_t K, cudaStream_t stream) {
        if (M_pad < 64u || (N & 15u) != 0u || (K & 15u) != 0u) return;
        if (!ensure(M_pad, N, K, stream)) return;
        const uint32_t n_tile = choose_tile_n(N, K);
        for (uint32_t n0 = 0; n0 < N; n0 += n_tile) {
            const uint32_t nc = std::min(n_tile, N - n0);
            (void)get_plan(M_pad, nc, N, K, d_w_fp8[0], d_x_fp8, d_c0 + n0, stream);
        }
        invalidate_x_cache();
    }

    const SparkLtPlan* get_plan(
        uint32_t M_pad, uint32_t nc, uint32_t N_ldc, uint32_t K,
        const __nv_fp8_e4m3* tune_w = nullptr, const __nv_fp8_e4m3* tune_x = nullptr,
        __nv_bfloat16* tune_c = nullptr, cudaStream_t tune_stream = nullptr)
    {
        if ((nc & 15u) != 0u || (K & 15u) != 0u || (N_ldc & 15u) != 0u) return nullptr;
        const SparkLtPlanKey key{ M_pad, nc, N_ldc, K };
        auto it = plans.find(key);
        if (it != plans.end()) return it->second.valid ? &it->second : nullptr;

        SparkLtPlan p;
        cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA));
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB));
        static const bool use_fast_accum = []() {
            const char* v = std::getenv("BE_FP8_NO_FAST_ACCUM");
            return !(v && v[0] == '1');
        }();
        const int8_t fast_accum = use_fast_accum ? 1 : 0;
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
        cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_8F_E4M3, K,  nc,    K);
        cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_8F_E4M3, K,  M_pad, K);
        cublasLtMatrixLayoutCreate(&p.lC, CUDA_R_16BF,    nc, M_pad, N_ldc);

        cublasLtMatmulAlgo_t cached_algo{};
        cublasLtMatmulHeuristicResult_t chk_cached{};
        /* With tune_plans off every size keeps its own first routine: one borrowed from the first size of its bucket
         * would depend on the order of the requests. */
        const bool found = tune_plans && lookup_algo(M_pad, nc, N_ldc, K, cached_algo) &&
                           (cublasLtMatmulAlgoCheck(lt, p.op, p.lA, p.lB, p.lC, p.lC, &cached_algo, &chk_cached) == CUBLAS_STATUS_SUCCESS);
        if (found) {
            p.algo  = cached_algo;
            p.valid = true;
            auto ins = plans.emplace(key, p);
            return ins.first->second.valid ? &ins.first->second : nullptr;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        if (!use_fast_accum) {
            uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        }
        cublasLtMatmulHeuristicResult_t hr[32]{};
        cublasLtMatmulAlgo_t valid_algos[32]{};
        int ret = 0, n_valid = 0;
        if (!found && cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.lA, p.lB, p.lC, p.lC, pref, 32, hr, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
            for (int hi = 0; hi < ret; ++hi) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(lt, p.op, p.lA, p.lB, p.lC, p.lC, &hr[hi].algo, &chk) == CUBLAS_STATUS_SUCCESS) {
                    valid_algos[n_valid++] = hr[hi].algo;
                }
            }
        }
        cublasLtMatmulPreferenceDestroy(pref);

        if (n_valid > 0) {
            int32_t best_idx = 0;
            const bool do_tune = tune_plans && (n_valid > 1) && (M_pad >= 64u) && tune_w && tune_x && tune_c && tune_stream;
            if (do_tune) {
                /* Each rank tunes its own local (M, N, K) on tune_stream without touching the
                 * live async RoCEv2 ring (avoids seq corruption when TP>1 GPU AllReduces are
                 * in flight on e->stream and supports uneven TP=3 head/shard dimensions). */
                const int probe_cnt = std::min(n_valid, 24);
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                cudaEventCreate(&ev0); cudaEventCreate(&ev1);
                const float alpha = 1.0f, beta = 0.0f;
                float best_ms = 1e30f;
                for (int hi = 0; hi < probe_cnt; ++hi) {
                    if (cublasLtMatmul(lt, p.op, &alpha, tune_w, p.lA, tune_x, p.lB, &beta,
                                       tune_c, p.lC, tune_c, p.lC, &valid_algos[hi], d_ws, ws_bytes, tune_stream) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    cudaEventRecord(ev0, tune_stream);
                    for (int rep = 0; rep < 3; ++rep) {
                        cublasLtMatmul(lt, p.op, &alpha, tune_w, p.lA, tune_x, p.lB, &beta,
                                       tune_c, p.lC, tune_c, p.lC, &valid_algos[hi], d_ws, ws_bytes, tune_stream);
                    }
                    cudaEventRecord(ev1, tune_stream);
                    cudaEventSynchronize(ev1);
                    float ms = 1e30f;
                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
                        best_ms = ms;
                        best_idx = hi;
                    }
                }
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            }
            p.algo  = valid_algos[best_idx];
            p.valid = true;
            store_algo(M_pad, nc, N_ldc, K, p.algo);
        }
        auto ins = plans.emplace(key, p);
        return ins.first->second.valid ? &ins.first->second : nullptr;
    }

    /* BE_PREFILL_FP8=0: passes of 17 rows or more multiply by the BF16 values through cuBLASLt, not by FP8 copies.
     * Off by default. Slower, but the answer behind a prompt is the model's own; formats the BF16 path can't take keep FP8. */
    static bool prefill_in_bf16() {
        static const bool on = [] {
            const char* v = std::getenv("BE_PREFILL_FP8");
            return v && std::strcmp(v, "0") == 0;
        }();
        return on;
    }

    static bool matrix_fp8_eligible(const BeMatrix& w) {
        if (w.kind == MAT_NONE || w.kind == MAT_JANGT) return false;
        if (prefill_in_bf16() && (w.K & 7u) == 0u && (w.N & 7u) == 0u &&
            (w.kind == MAT_BF16 || w.kind == MAT_BF12 || w.kind == MAT_JANG_AFFINE || w.kind == MAT_JANGH2 || w.kind == MAT_MXFP8 ||
             w.kind == MAT_BLOCK_FP8 || w.kind == MAT_FP4_MICRO || w.kind == MAT_NF4)) return false;
        if ((w.K & 15u) != 0u || (w.N & 15u) != 0u) return false;
        if (w.d_signs != nullptr && w.had_block >= 64u) return false;
        if ((w.kind == MAT_GGUF_Q2_K || w.kind == MAT_GGUF_Q3_K || w.kind == MAT_GGUF_Q4_K ||
             w.kind == MAT_GGUF_Q5_K || w.kind == MAT_GGUF_Q6_K) && (w.K & 255u) != 0u) return false;
        if ((w.kind == MAT_GGUF_Q4_0 || w.kind == MAT_GGUF_Q4_1 || w.kind == MAT_GGUF_Q5_0 ||
             w.kind == MAT_GGUF_Q5_1 || w.kind == MAT_GGUF_Q8_0 || w.kind == MAT_GGUF_IQ4_NL) && (w.K & 31u) != 0u) return false;
        if (w.kind == MAT_GGUF_EXT && (w.gs == 0u || (w.K % w.gs) != 0u)) return false;
        if (w.kind == MAT_JANG_AFFINE && (w.bits < 1u || w.bits > 8u || w.gs == 0u || (w.K % w.gs) != 0u || w.wpr == 0u)) return false;
        if (w.kind == MAT_EXL3 && ((w.K & 127u) != 0u || (w.exl3_n_pad & 127u) != 0u || w.N > w.exl3_n_pad || w.bits < 2u || w.bits > 16u)) return false;
        return true;
    }

    static void precompute_affine_sw(BeMatrix& w, cudaStream_t s) {
        if (w.d_fp8_sw || w.N == 0u || w.K == 0u) return;
        if (w.kind == MAT_EXL3) {
            if ((w.K & 127u) != 0u || (w.exl3_n_pad & 127u) != 0u || w.N > w.exl3_n_pad || w.bits < 2u || w.bits > 16u) return;
            if (cudaMalloc(&w.d_fp8_sw, static_cast<size_t>(w.N) * sizeof(float)) != cudaSuccess) {
                w.d_fp8_sw = nullptr;
                return;
            }
            if (bloodengine::spark::exl3::launch_exl3_precompute_sw(
                    reinterpret_cast<const uint16_t*>(w.d_w),
                    w.d_exl3_su, w.d_exl3_sv, w.d_fp8_sw,
                    w.exl3_n_pad, w.K, w.N, w.bits, w.exl3_variant, s, true) != cudaSuccess) {
                cudaFree(w.d_fp8_sw);
                w.d_fp8_sw = nullptr;
            }
            return;
        }
        if (w.kind != MAT_JANG_AFFINE || w.gs == 0u || w.bits < 1u || w.bits > 8u || (w.K % w.gs) != 0u) return;
        if (cudaMalloc(&w.d_fp8_sw, static_cast<size_t>(w.N) * sizeof(float)) != cudaSuccess) {
            w.d_fp8_sw = nullptr;
            return;
        }
        const unsigned grid = static_cast<unsigned>((w.N + 7u) >> 3u);
        const uint32_t gpr  = w.K / w.gs;
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(w.d_s);
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(w.d_b);
        switch (w.bits) {
            case 1: k_fp8pf_compute_affine_row_sw<1><<<grid, 256, 0, s>>>(sp, bp, w.d_fp8_sw, w.N, gpr); break;
            case 2: k_fp8pf_compute_affine_row_sw<2><<<grid, 256, 0, s>>>(sp, bp, w.d_fp8_sw, w.N, gpr); break;
            case 3: k_fp8pf_compute_affine_row_sw<3><<<grid, 256, 0, s>>>(sp, bp, w.d_fp8_sw, w.N, gpr); break;
            case 4: k_fp8pf_compute_affine_row_sw<4><<<grid, 256, 0, s>>>(sp, bp, w.d_fp8_sw, w.N, gpr); break;
            case 5: k_fp8pf_compute_affine_row_sw<5><<<grid, 256, 0, s>>>(sp, bp, w.d_fp8_sw, w.N, gpr); break;
            case 6: k_fp8pf_compute_affine_row_sw<6><<<grid, 256, 0, s>>>(sp, bp, w.d_fp8_sw, w.N, gpr); break;
            case 7: k_fp8pf_compute_affine_row_sw<7><<<grid, 256, 0, s>>>(sp, bp, w.d_fp8_sw, w.N, gpr); break;
            case 8: k_fp8pf_compute_affine_row_sw<8><<<grid, 256, 0, s>>>(sp, bp, w.d_fp8_sw, w.N, gpr); break;
            default: cudaFree(w.d_fp8_sw); w.d_fp8_sw = nullptr; break;
        }
    }

    void dequant_tile_on_stream_dst(
        const BeMatrix& w, const BeIqGrids* d_iq_grids,
        uint32_t n0, uint32_t nc, __nv_fp8_e4m3* dst_w, float* dst_sw, cudaStream_t s)
    {
        const unsigned grid = static_cast<unsigned>((nc + 7u) >> 3u);

        switch (w.kind) {
            case MAT_JANG_AFFINE: {
                const uint32_t gpr = w.K / w.gs;
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * w.wpr;
                const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(w.d_s) + static_cast<size_t>(n0) * gpr;
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(w.d_b) + static_cast<size_t>(n0) * gpr;
                const float* psw = w.d_fp8_sw ? (w.d_fp8_sw + n0) : nullptr;
                switch (w.bits) {
                    case 1: k_fp8pf_dequant_affine<1><<<grid, 256, 0, s>>>(wp, sp, bp, psw, dst_w, dst_sw, nc, w.K, w.wpr, w.gs); break;
                    case 2: k_fp8pf_dequant_affine<2><<<grid, 256, 0, s>>>(wp, sp, bp, psw, dst_w, dst_sw, nc, w.K, w.wpr, w.gs); break;
                    case 3: k_fp8pf_dequant_affine<3><<<grid, 256, 0, s>>>(wp, sp, bp, psw, dst_w, dst_sw, nc, w.K, w.wpr, w.gs); break;
                    case 4: k_fp8pf_dequant_affine<4><<<grid, 256, 0, s>>>(wp, sp, bp, psw, dst_w, dst_sw, nc, w.K, w.wpr, w.gs); break;
                    case 5: k_fp8pf_dequant_affine<5><<<grid, 256, 0, s>>>(wp, sp, bp, psw, dst_w, dst_sw, nc, w.K, w.wpr, w.gs); break;
                    case 6: k_fp8pf_dequant_affine<6><<<grid, 256, 0, s>>>(wp, sp, bp, psw, dst_w, dst_sw, nc, w.K, w.wpr, w.gs); break;
                    case 7: k_fp8pf_dequant_affine<7><<<grid, 256, 0, s>>>(wp, sp, bp, psw, dst_w, dst_sw, nc, w.K, w.wpr, w.gs); break;
                    case 8: k_fp8pf_dequant_affine<8><<<grid, 256, 0, s>>>(wp, sp, bp, psw, dst_w, dst_sw, nc, w.K, w.wpr, w.gs); break;
                    default: break;
                }
                break;
            }
            case MAT_JANGH2:
                k_fp8pf_dequant_jangh<<<grid, 256, 0, s>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * w.wpr,
                    reinterpret_cast<const __half*>(w.d_s) + n0,
                    dst_w, dst_sw, nc, w.K, w.bits, w.wpr);
                break;
            case MAT_F32:
                k_fp8pf_dequant_dense<<<grid, 256, 0, s>>>(
                    reinterpret_cast<const float*>(w.d_w) + static_cast<size_t>(n0) * w.K, dst_w, dst_sw, nc, w.K, 0u);
                break;
            case MAT_BF16:
                k_fp8pf_dequant_dense<<<grid, 256, 0, s>>>(
                    reinterpret_cast<const __nv_bfloat16*>(w.d_w) + static_cast<size_t>(n0) * w.K, dst_w, dst_sw, nc, w.K, 1u);
                break;
            case MAT_F16:
                k_fp8pf_dequant_dense<<<grid, 256, 0, s>>>(
                    reinterpret_cast<const __half*>(w.d_w) + static_cast<size_t>(n0) * w.K, dst_w, dst_sw, nc, w.K, 2u);
                break;
            case MAT_BF12:
                k_fp8pf_dequant_dense<<<grid, 256, 0, s>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * (w.K >> 3u) * 3u, dst_w, dst_sw, nc, w.K, 3u);
                break;
            case MAT_BLOCK_FP8:
                k_fp8pf_dequant_block_fp8<<<grid, 256, 0, s>>>(
                    reinterpret_cast<const uint8_t*>(w.d_w) + static_cast<size_t>(n0) * w.K,
                    reinterpret_cast<const float*>(w.d_s),
                    dst_w, dst_sw, nc, w.K, w.bits, w.gs, n0);
                break;
            case MAT_MXFP8:
                k_fp8pf_dequant_mxfp8<<<grid, 256, 0, s>>>(
                    reinterpret_cast<const uint8_t*>(w.d_w) + static_cast<size_t>(n0) * w.K,
                    reinterpret_cast<const uint8_t*>(w.d_s) + static_cast<size_t>(n0) * (w.K >> 5u),
                    dst_w, dst_sw, nc, w.K);
                break;
            case MAT_FP4_MICRO: {
                const uint32_t gsh = w.bits ? 4u : 5u;
                k_fp8pf_dequant_fp4_micro<<<grid, 256, 0, s>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * (w.K >> 3u),
                    reinterpret_cast<const uint8_t*>(w.d_s) + static_cast<size_t>(n0) * (w.K >> gsh),
                    dst_w, dst_sw, nc, w.K, w.bits, w.global_mult);
                break;
            }
            case MAT_NF4:
                k_fp8pf_dequant_nf4<<<grid, 256, 0, s>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * (w.K >> 3u),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_s) + static_cast<size_t>(n0) * (w.K / w.gs),
                    reinterpret_cast<const float*>(w.d_b),
                    dst_w, dst_sw, nc, w.K, w.gs);
                break;
            case MAT_EXL3:
                bloodengine::spark::exl3::launch_exl3_dequant_to_fp8(
                    reinterpret_cast<const uint16_t*>(w.d_w),
                    w.d_exl3_su, w.d_exl3_sv,
                    dst_w, dst_sw,
                    w.exl3_n_pad, w.K, n0, nc,
                    w.bits, w.exl3_variant, s, true, w.d_fp8_sw);
                break;
            default: {
                /* All GGUF types */
                size_t row_bytes = 0;
                switch (w.kind) {
                    case MAT_GGUF_Q4_0:   row_bytes = (w.K >> 5u) * sizeof(EngGgufQ40); break;
                    case MAT_GGUF_Q4_1:   row_bytes = (w.K >> 5u) * sizeof(EngGgufQ41); break;
                    case MAT_GGUF_Q5_0:   row_bytes = (w.K >> 5u) * sizeof(EngGgufQ50); break;
                    case MAT_GGUF_Q5_1:   row_bytes = (w.K >> 5u) * sizeof(EngGgufQ51); break;
                    case MAT_GGUF_Q8_0:   row_bytes = (w.K >> 5u) * sizeof(EngGgufQ80); break;
                    case MAT_GGUF_IQ4_NL: row_bytes = (w.K >> 5u) * sizeof(EngGgufIQ4NL); break;
                    case MAT_GGUF_Q2_K:   row_bytes = (w.K >> 8u) * sizeof(EngGgufQ2K); break;
                    case MAT_GGUF_Q3_K:   row_bytes = (w.K >> 8u) * sizeof(EngGgufQ3K); break;
                    case MAT_GGUF_Q4_K:   row_bytes = (w.K >> 8u) * sizeof(EngGgufQ4K); break;
                    case MAT_GGUF_Q5_K:   row_bytes = (w.K >> 8u) * sizeof(EngGgufQ5K); break;
                    case MAT_GGUF_Q6_K:   row_bytes = (w.K >> 8u) * sizeof(EngGgufQ6K); break;
                    case MAT_GGUF_EXT:    row_bytes = (w.gs > 0u) ? (static_cast<size_t>(w.K / w.gs) * w.wpr) : 0ULL; break;
                    default: break;
                }
                if (row_bytes > 0) {
                    k_fp8pf_dequant_gguf<<<grid, 256, 0, s>>>(
                        reinterpret_cast<const uint8_t*>(w.d_w) + static_cast<size_t>(n0) * row_bytes,
                        d_iq_grids, dst_w, dst_sw, nc, w.K, w.kind, w.bits, w.gs, w.wpr);
                }
                break;
            }
        }
    }

    void dequant_tile_on_stream(
        const BeMatrix& w, const BeIqGrids* d_iq_grids,
        uint32_t n0, uint32_t nc, int w_slot, int sw_slot, cudaStream_t s)
    {
        dequant_tile_on_stream_dst(w, d_iq_grids, n0, nc, d_w_fp8[w_slot], d_sw[sw_slot] + n0, s);
    }

    void launch_async_tile(
        const BeMatrix& w, const BeIqGrids* d_iq_grids,
        uint32_t n0, uint32_t nc, int w_slot, int sw_slot, bool wait_sw)
    {
        cudaStreamWaitEvent(deq_stream, ev_w_done[w_slot], 0);
        if (wait_sw) cudaStreamWaitEvent(deq_stream, ev_sw_done[sw_slot], 0);
        dequant_tile_on_stream(w, d_iq_grids, n0, nc, w_slot, sw_slot, deq_stream);
        cudaEventRecord(ev_deq_done[w_slot], deq_stream);
    }

    void prefetch_qkva_into_slot(
        const BeMatrix& wq, const BeMatrix& wk, const BeMatrix& wv, const BeMatrix* wag,
        const BeIqGrids* d_iq_grids, int w_slot, int sw_slot)
    {
        const uint32_t N_ag  = wag ? wag->N : 0u;
        const uint32_t N_tot = wq.N + wk.N + wv.N + N_ag;
        if (static_cast<size_t>(N_tot) * wq.K > cap_tile_bytes || N_tot > cap_n) return;
        cudaStreamWaitEvent(deq_stream, ev_w_done[w_slot], 0);
        cudaStreamWaitEvent(deq_stream, ev_sw_done[sw_slot], 0);
        __nv_fp8_e4m3* bw = d_w_fp8[w_slot];
        float*         bs = d_sw[sw_slot];
        size_t row_off = 0u;
        dequant_tile_on_stream_dst(wq, d_iq_grids, 0u, wq.N, bw + row_off * wq.K, bs + row_off, deq_stream);
        row_off += wq.N;
        dequant_tile_on_stream_dst(wk, d_iq_grids, 0u, wk.N, bw + row_off * wq.K, bs + row_off, deq_stream);
        row_off += wk.N;
        dequant_tile_on_stream_dst(wv, d_iq_grids, 0u, wv.N, bw + row_off * wq.K, bs + row_off, deq_stream);
        row_off += wv.N;
        if (wag && N_ag > 0u) {
            dequant_tile_on_stream_dst(*wag, d_iq_grids, 0u, wag->N, bw + row_off * wq.K, bs + row_off, deq_stream);
        }
        cudaEventRecord(ev_deq_done[w_slot], deq_stream);
        pref_slot_ptr[w_slot]     = wq.d_w;
        pref_slot_n0[w_slot]      = 0u;
        pref_slot_nc[w_slot]      = N_tot;
        pref_slot_sw[w_slot]      = sw_slot;
        pref_slot_is_qkva[w_slot] = true;
    }

    /* Single-GEMM Fused [Q, K, V, (AGate)] FP8 Prefill into d_c0 [M_pad, N_tot]!
     * Eliminates 3 cuBLASLt launches (incl. slow small-N K/V kernels), 3 d_x_fp8 DRAM reloads,
     * and ALL 4 k_fp8pf_rescale_to_bf16 launches, while async-prefetching BOTH o_proj AND
     * (optionally) gate_proj onto deq_stream during FlashAttention! */
    bool fused_qkva_raw_into_c(
        const BeMatrix& wq, const BeMatrix& wk, const BeMatrix& wv, const BeMatrix* wag,
        const BeIqGrids* d_iq_grids,
        const float* x_tag, uint32_t M,
        const BeMatrix* next_o_w,
        const BeMatrix* next_gate_w,
        int& out_sw_slot, uint32_t& out_N_tot,
        cudaStream_t stream, uint64_t& launches, uint32_t min_m = 17u)
    {
        if (M < min_m || !alloc_ok) return false;
        if (!matrix_fp8_eligible(wq) || !matrix_fp8_eligible(wk) || !matrix_fp8_eligible(wv)) return false;
        if (wag && !matrix_fp8_eligible(*wag)) return false;
        const uint32_t K = wq.K;
        if (wk.K != K || wv.K != K || (wag && wag->K != K)) return false;
        const bool need_h32 = (wq.kind == MAT_JANGH2 && wq.had_block == 32u);
        if ((wk.kind == MAT_JANGH2 && wk.had_block == 32u) != need_h32) return false;
        if ((wv.kind == MAT_JANGH2 && wv.had_block == 32u) != need_h32) return false;
        if (wag && (wag->kind == MAT_JANGH2 && wag->had_block == 32u) != need_h32) return false;

        const uint32_t N_ag  = wag ? wag->N : 0u;
        const uint32_t N_tot = wq.N + wk.N + wv.N + N_ag;
        if ((N_tot & 15u) != 0u || (K & 15u) != 0u) return false;
        if (choose_tile_n(N_tot, K) < N_tot) return false; /* must fit in 1 full tile (<= 136 MiB) */

        const uint32_t M_pad = (M + 15u) & ~15u;
        uint32_t max_n = N_tot;
        uint32_t max_k = K;
        if (next_o_w)    { max_n = std::max(max_n, next_o_w->N);    max_k = std::max(max_k, next_o_w->K); }
        if (next_gate_w) { max_n = std::max(max_n, next_gate_w->N); max_k = std::max(max_k, next_gate_w->K); }
        if (!ensure(M_pad, max_n, max_k, stream)) return false;

        prepare_x(x_tag, M, M_pad, K, need_h32, stream, launches, false);

        int cur_w_slot = find_pref_slot(wq.d_w, 0u, N_tot, true);
        int sw_slot    = 0;
        if (cur_w_slot >= 0) {
            sw_slot = pref_slot_sw[cur_w_slot];
            pref_slot_ptr[cur_w_slot] = nullptr;
        } else {
            cur_w_slot = 0;
            sw_slot    = 0;
            prefetch_qkva_into_slot(wq, wk, wv, wag, d_iq_grids, cur_w_slot, sw_slot);
            pref_slot_ptr[cur_w_slot] = nullptr;
            launches += wag ? 4u : 3u;
        }

        const int nxt_w_slot  = cur_w_slot ^ 1;
        const int nxt_sw_slot = (sw_slot + 1) % 3;
        const int gat_sw_slot = (sw_slot + 2) % 3;

        cudaStreamWaitEvent(stream, ev_deq_done[cur_w_slot], 0);

        const float alpha = 1.0f, beta = 0.0f;
        const SparkLtPlan* plan = get_plan(M_pad, N_tot, N_tot, K, d_w_fp8[cur_w_slot], d_x_fp8, d_c0, stream);
        if (!plan || cublasLtMatmul(
                lt, plan->op, &alpha,
                d_w_fp8[cur_w_slot], plan->lA,
                d_x_fp8,             plan->lB,
                &beta,
                d_c0,                plan->lC,
                d_c0,                plan->lC,
                &plan->algo, d_ws, ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
            const size_t nwarps = static_cast<size_t>(M_pad) * N_tot;
            k_fp8pf_row_fallback<<<static_cast<unsigned>((nwarps + 7ULL) >> 3ULL), 256, 0, stream>>>(
                d_x_fp8, d_w_fp8[cur_w_slot], d_c0, M_pad, N_tot, N_tot, K);
        }
        cudaEventRecord(ev_w_done[cur_w_slot], stream);
        last_used_w_slot = cur_w_slot;
        launches += 1u;

        /* Enqueue next o_proj + gate_proj dequant AFTER QKVA GEMM so low-prio deq_stream never preempts main_stream! */
        if (next_o_w && matrix_fp8_eligible(*next_o_w)) {
            const uint32_t p_nt = choose_tile_n(next_o_w->N, next_o_w->K);
            const uint32_t p_nc = std::min(p_nt, next_o_w->N);
            if (p_nc * static_cast<size_t>(next_o_w->K) <= cap_tile_bytes && next_o_w->N <= cap_n) {
                launch_async_tile(*next_o_w, d_iq_grids, 0u, p_nc, nxt_w_slot, nxt_sw_slot, /*wait_sw=*/true);
                pref_slot_ptr[nxt_w_slot]     = next_o_w->d_w;
                pref_slot_n0[nxt_w_slot]      = 0u;
                pref_slot_nc[nxt_w_slot]      = p_nc;
                pref_slot_sw[nxt_w_slot]      = nxt_sw_slot;
                pref_slot_is_qkva[nxt_w_slot] = false;
            }
        }
        if (next_gate_w && matrix_fp8_eligible(*next_gate_w) &&
            next_o_w && (choose_tile_n(next_o_w->N, next_o_w->K) >= next_o_w->N)) {
            const uint32_t g_nt = choose_tile_n(next_gate_w->N, next_gate_w->K);
            const uint32_t g_nc = std::min(g_nt, next_gate_w->N);
            if (g_nc * static_cast<size_t>(next_gate_w->K) <= cap_tile_bytes && next_gate_w->N <= cap_n) {
                launch_async_tile(*next_gate_w, d_iq_grids, 0u, g_nc, cur_w_slot, gat_sw_slot, /*wait_sw=*/true);
                pref_slot_ptr[cur_w_slot]     = next_gate_w->d_w;
                pref_slot_n0[cur_w_slot]      = 0u;
                pref_slot_nc[cur_w_slot]      = g_nc;
                pref_slot_sw[cur_w_slot]      = gat_sw_slot;
                pref_slot_is_qkva[cur_w_slot] = false;
            }
        }

        out_sw_slot = sw_slot;
        out_N_tot   = N_tot;
        return true;
    }

    void prepare_x(const float* d_x, uint32_t M, uint32_t M_pad, uint32_t K, bool need_h32, cudaStream_t stream, uint64_t& launches, bool in_is_bf16 = false) {
        if (last_x_tag == d_x && last_x_M == M && last_x_K == K && last_x_h32 == need_h32) return;
        if (in_is_bf16 && (K & 7u) == 0u) {
            k_fp8pf_bf16_to_row_fp8_pad<<<M_pad, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(d_x), d_x_fp8, d_sx, M, M_pad, K, need_h32 ? 1u : 0u);
        } else {
            k_fp8pf_f32_to_row_fp8_pad<<<M_pad, 256, 0, stream>>>(d_x, d_x_fp8, d_sx, M, M_pad, K, need_h32 ? 1u : 0u);
        }
        launches++;
        last_x_tag = d_x;
        last_x_M   = M;
        last_x_K   = K;
        last_x_h32 = need_h32;
    }

    /* Run L2-tiled double-buffered async FP8 cuBLASLt into `out_c [M_pad, w.N]` + optional prefetch of next matrix's Tile 0
     * (or concatenated next-layer QKVA)! Strictly gated on `M >= min_m` (default `17u` = `M > 16u`, 0-ULP SpecDec invariant!). */
    bool run_raw_into_c(
        const BeMatrix& w, const BeIqGrids* d_iq_grids,
        const float* x_tag, uint32_t M, uint32_t M_pad,
        __nv_bfloat16* out_c, int sw_slot,
        const BeMatrix* next_w, int next_sw_slot,
        cudaStream_t stream, uint64_t& launches, uint32_t min_m = 17u, bool in_is_bf16 = false,
        const SparkQkvaPrefetch* next_qkva = nullptr)
    {
        if (!matrix_fp8_eligible(w) || M < min_m || !alloc_ok) return false;
        const uint32_t n_tile = choose_tile_n(w.N, w.K);
        if ((w.N & 15u) != 0u || (w.K & 15u) != 0u) return false;

        const bool need_h32 = (w.kind == MAT_JANGH2 && w.had_block == 32u);
        prepare_x(x_tag, M, M_pad, w.K, need_h32, stream, launches, in_is_bf16);

        const uint32_t t0_nc = std::min(n_tile, w.N);
        int cur_w_slot = find_pref_slot(w.d_w, 0u, t0_nc, false);
        if (cur_w_slot >= 0 && pref_slot_sw[cur_w_slot] == sw_slot) {
            pref_slot_ptr[cur_w_slot] = nullptr;
        } else {
            cur_w_slot = (find_pref_slot(next_w ? next_w->d_w : nullptr, 0u, next_w ? std::min(choose_tile_n(next_w->N, next_w->K), next_w->N) : 0u, false) == 0) ? 1 : 0;
            launch_async_tile(w, d_iq_grids, 0u, t0_nc, cur_w_slot, sw_slot, /*wait_sw=*/true);
            pref_slot_ptr[cur_w_slot] = nullptr;
        }

        const float alpha = 1.0f, beta = 0.0f;
        for (uint32_t n0 = 0; n0 < w.N; n0 += n_tile) {
            const uint32_t nc  = std::min(n_tile, w.N - n0);
            const int nxt_slot = cur_w_slot ^ 1;
            const bool has_more_tiles = (n0 + n_tile < w.N);

            cudaStreamWaitEvent(stream, ev_deq_done[cur_w_slot], 0);

            const SparkLtPlan* plan = get_plan(M_pad, nc, w.N, w.K, d_w_fp8[cur_w_slot], d_x_fp8, out_c + n0, stream);
            if (!plan || cublasLtMatmul(
                    lt, plan->op, &alpha,
                    d_w_fp8[cur_w_slot], plan->lA,
                    d_x_fp8,             plan->lB,
                    &beta,
                    out_c + n0,          plan->lC,
                    out_c + n0,          plan->lC,
                    &plan->algo, d_ws, ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
                const size_t nwarps = static_cast<size_t>(M_pad) * nc;
                k_fp8pf_row_fallback<<<static_cast<unsigned>((nwarps + 7ULL) >> 3ULL), 256, 0, stream>>>(
                    d_x_fp8, d_w_fp8[cur_w_slot], out_c + n0, M_pad, nc, w.N, w.K);
            }
            cudaEventRecord(ev_w_done[cur_w_slot], stream);
            last_used_w_slot = cur_w_slot;

            /* Queue next tile/matrix dequant AFTER cublasLtMatmul so low-prio deq_stream never preempts main_stream! */
            if (has_more_tiles) {
                const uint32_t nxt_n0 = n0 + n_tile;
                const uint32_t nxt_nc = std::min(n_tile, w.N - nxt_n0);
                launch_async_tile(w, d_iq_grids, nxt_n0, nxt_nc, nxt_slot, sw_slot, /*wait_sw=*/false);
                pref_slot_ptr[nxt_slot] = nullptr;
            } else if (next_qkva && next_qkva->wq && next_qkva->wk && next_qkva->wv && next_sw_slot >= 0) {
                const uint32_t qk_n = next_qkva->wq->N + next_qkva->wk->N + next_qkva->wv->N + (next_qkva->wag ? next_qkva->wag->N : 0u);
                if (static_cast<size_t>(qk_n) * next_qkva->wq->K <= cap_tile_bytes && qk_n <= cap_n) {
                    if (!(pref_slot_ptr[nxt_slot] == next_qkva->wq->d_w && pref_slot_is_qkva[nxt_slot] && pref_slot_nc[nxt_slot] == qk_n)) {
                        prefetch_qkva_into_slot(*next_qkva->wq, *next_qkva->wk, *next_qkva->wv, next_qkva->wag, d_iq_grids, nxt_slot, next_sw_slot);
                    }
                }
            } else if (next_w && matrix_fp8_eligible(*next_w) && next_sw_slot >= 0) {
                const uint32_t p_nt = choose_tile_n(next_w->N, next_w->K);
                const uint32_t p_nc = std::min(p_nt, next_w->N);
                if (p_nc * static_cast<size_t>(next_w->K) <= cap_tile_bytes && next_w->N <= cap_n) {
                    /* Skip redundant dequant if next_w is ALREADY prefetched in nxt_slot (e.g. gate_proj during FlashAttn)! */
                    if (!(pref_slot_ptr[nxt_slot] == next_w->d_w && !pref_slot_is_qkva[nxt_slot] &&
                          pref_slot_n0[nxt_slot] == 0u && pref_slot_nc[nxt_slot] == p_nc)) {
                        launch_async_tile(*next_w, d_iq_grids, 0u, p_nc, nxt_slot, next_sw_slot, /*wait_sw=*/true);
                        pref_slot_ptr[nxt_slot]     = next_w->d_w;
                        pref_slot_n0[nxt_slot]      = 0u;
                        pref_slot_nc[nxt_slot]      = p_nc;
                        pref_slot_sw[nxt_slot]      = next_sw_slot;
                        pref_slot_is_qkva[nxt_slot] = false;
                    }
                }
            }
            launches += 2u; /* 1 dequant on deq_stream + 1 cublasLtMatmul on stream */
            cur_w_slot = nxt_slot;
        }
        return true;
    }

    /* 2x-Lighter BF16 FP8 Linear -> BF16 output (for Q/K/V/AGate prefill!) */
    bool linear_bf16(
        const BeMatrix& w, const BeIqGrids* d_iq_grids,
        const float* d_x, __nv_bfloat16* d_y_bf16, uint32_t M,
        bool add_bias, float out_mult,
        const BeMatrix* next_prefetch_w,
        cudaStream_t stream, uint64_t& launches, uint32_t min_m = 17u)
    {
        if (!matrix_fp8_eligible(w) || M < min_m || (w.N & 7u) != 0u) return false;
        const uint32_t M_pad = (M + 15u) & ~15u;
        const uint32_t max_n = next_prefetch_w ? std::max(w.N, next_prefetch_w->N) : w.N;
        const uint32_t max_k = next_prefetch_w ? std::max(w.K, next_prefetch_w->K) : w.K;
        if (!ensure(M_pad, max_n, max_k, stream)) return false;

        const uint32_t t0_nc = std::min(choose_tile_n(w.N, w.K), w.N);
        const int pslot = find_pref_slot(w.d_w, 0u, t0_nc, false);
        const int sw_slot = (pslot >= 0) ? pref_slot_sw[pslot] : 0;
        const int nxt_sw  = (sw_slot + 1) % 3;
        if (!run_raw_into_c(w, d_iq_grids, d_x, M, M_pad, d_c0, sw_slot, next_prefetch_w, nxt_sw, stream, launches, min_m)) {
            return false;
        }
        const size_t tot8 = static_cast<size_t>(M) * (w.N >> 3u);
        k_fp8pf_rescale_to_bf16<<<static_cast<unsigned>((tot8 + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_c0, d_sx, d_sw[sw_slot], add_bias ? w.d_bias : nullptr, d_y_bf16, M, w.N, out_mult);
        cudaEventRecord(ev_sw_done[sw_slot], stream);
        launches++;
        return true;
    }

    /* Standard FP8 Linear -> F32 output (+ optional bias, mult, softcap) */
    bool linear_f32(
        const BeMatrix& w, const BeIqGrids* d_iq_grids,
        const float* d_x, float* d_y, uint32_t M,
        bool add_bias, float out_mult, float softcap,
        const BeMatrix* next_prefetch_w,
        cudaStream_t stream, uint64_t& launches, uint32_t min_m = 17u)
    {
        if (!matrix_fp8_eligible(w) || M < min_m) return false;
        const uint32_t M_pad = (M + 15u) & ~15u;
        const uint32_t max_n = next_prefetch_w ? std::max(w.N, next_prefetch_w->N) : w.N;
        const uint32_t max_k = next_prefetch_w ? std::max(w.K, next_prefetch_w->K) : w.K;
        if (!ensure(M_pad, max_n, max_k, stream)) return false;

        const uint32_t t0_nc = std::min(choose_tile_n(w.N, w.K), w.N);
        const int pslot = find_pref_slot(w.d_w, 0u, t0_nc, false);
        const int sw_slot = (pslot >= 0) ? pref_slot_sw[pslot] : 0;
        const int nxt_sw  = (sw_slot + 1) % 3;
        if (!run_raw_into_c(w, d_iq_grids, d_x, M, M_pad, d_c0, sw_slot, next_prefetch_w, nxt_sw, stream, launches, min_m)) {
            return false;
        }
        const size_t tot = ((w.N & 1u) == 0u) ? (static_cast<size_t>(M) * (w.N >> 1u)) : (static_cast<size_t>(M) * w.N);
        k_fp8pf_rescale_to_f32<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_c0, d_sx, d_sw[sw_slot], add_bias ? w.d_bias : nullptr, d_y, M, w.N, out_mult, softcap);
        cudaEventRecord(ev_sw_done[sw_slot], stream);
        launches++;
        return true;
    }

    /* Super-Megakernel: FP8 Linear (o_proj / down_proj) + Post-Sublayer Sandwich/Residual Add (FP32 or BF16!) + Next Pre-RMSNorm -> Direct Row-FP8! */
    bool linear_residual_norm(
        const BeMatrix& w, const BeIqGrids* d_iq_grids,
        const float* d_in, void* d_x_res,
        const float* d_post_norm_w, const float* d_next_norm_w,
        float* d_out_norm_f32, /* nullable when next sublayer only reads FP8! */
        const float* next_tag_ptr,
        uint32_t M, float residual_mult, float post_eps, float next_eps,
        bool unit_offset, bool next_is_h32, bool write_fp8,
        const BeMatrix* next_prefetch_w,
        cudaStream_t stream, uint64_t& launches, bool x_is_bf16 = false, bool in_is_bf16 = false,
        const SparkQkvaPrefetch* next_qkva = nullptr)
    {
        if (!matrix_fp8_eligible(w) || M <= 16u || w.N > 8192u) return false;
        const uint32_t M_pad = (M + 15u) & ~15u;
        uint32_t max_n = next_prefetch_w ? std::max(w.N, next_prefetch_w->N) : w.N;
        uint32_t max_k = next_prefetch_w ? std::max(w.K, next_prefetch_w->K) : w.K;
        if (next_qkva && next_qkva->wq && next_qkva->wk && next_qkva->wv) {
            const uint32_t qkn = next_qkva->wq->N + next_qkva->wk->N + next_qkva->wv->N + (next_qkva->wag ? next_qkva->wag->N : 0u);
            max_n = std::max(max_n, qkn);
            max_k = std::max(max_k, next_qkva->wq->K);
        }
        if (!ensure(M_pad, max_n, max_k, stream)) return false;

        const uint32_t t0_nc = std::min(choose_tile_n(w.N, w.K), w.N);
        const int pslot = find_pref_slot(w.d_w, 0u, t0_nc, false);
        const int sw_slot = (pslot >= 0) ? pref_slot_sw[pslot] : 0;
        const int nxt_sw  = (sw_slot + 1) % 3;
        if (!run_raw_into_c(w, d_iq_grids, d_in, M, M_pad, d_c0, sw_slot, next_prefetch_w, nxt_sw, stream, launches, 17u, in_is_bf16, next_qkva)) {
            return false;
        }

        const bool do_fp8 = write_fp8 && (d_next_norm_w != nullptr);
        const size_t smem = static_cast<size_t>(w.N) * sizeof(uint16_t);
        if (x_is_bf16) {
            k_mega_fp8_rescale_residual_norm_to_fp8<true><<<do_fp8 ? M_pad : M, 256, smem, stream>>>(
                d_c0, d_sx, d_sw[sw_slot], w.d_bias,
                d_x_res, d_post_norm_w, d_next_norm_w,
                d_out_norm_f32, d_x_fp8, d_sx_alt,
                M, M_pad, w.N, residual_mult, post_eps, next_eps,
                unit_offset ? 1u : 0u, next_is_h32 ? 1u : 0u, do_fp8 ? 1u : 0u);
        } else {
            k_mega_fp8_rescale_residual_norm_to_fp8<false><<<do_fp8 ? M_pad : M, 256, smem, stream>>>(
                d_c0, d_sx, d_sw[sw_slot], w.d_bias,
                d_x_res, d_post_norm_w, d_next_norm_w,
                d_out_norm_f32, d_x_fp8, d_sx_alt,
                M, M_pad, w.N, residual_mult, post_eps, next_eps,
                unit_offset ? 1u : 0u, next_is_h32 ? 1u : 0u, do_fp8 ? 1u : 0u);
        }
        cudaEventRecord(ev_sw_done[sw_slot], stream);
        launches++;

        if (do_fp8 && next_tag_ptr) {
            std::swap(d_sx, d_sx_alt);
            last_x_tag = next_tag_ptr;
            last_x_M   = M;
            last_x_K   = w.N;
            last_x_h32 = next_is_h32;
        } else {
            last_x_tag = nullptr;
        }
        return true;
    }

    /* Super-Megakernel (TP > 1 Prefill):
     *   FP8 Linear (o_proj / down_proj) into BF16 d_c0 (with async prefetch of next_prefetch_w on deq_stream
     *   overlapping the RoCE wire!) -> Direct Block-32 UE8M0 MXFP8-wire RoCE AllReduce + ResidualAdd (FP32 or BF16!)
     *   + Next Pre-RMSNorm -> Direct Row-FP8 (ZERO d_o/d_down F32 bounce, ZERO d_norm F32 bounce)! */
    bool linear_roce_residual_norm(
        const BeMatrix& w, const BeIqGrids* d_iq_grids,
        const float* d_in, void* d_x_res,
        const float* d_post_norm_w, const float* d_next_norm_w,
        float* d_out_norm_f32, /* pass nullptr when next sublayer consumes FP8 directly! */
        const float* next_tag_ptr,
        uint32_t M, float residual_mult, float post_eps, float next_eps,
        bool unit_offset, bool next_is_h32, bool write_fp8,
        const BeMatrix* next_prefetch_w,
        cudaStream_t stream, uint64_t& launches, bool x_is_bf16 = false, bool in_is_bf16 = false,
        const SparkQkvaPrefetch* next_qkva = nullptr)
    {
        if (!roce_comm || tp_world_size <= 1u) return false;
        if (x_is_bf16 ? !roce_c0_mxfp8_bf16x_fn : !roce_c0_mxfp8_fn) return false;
        if (!matrix_fp8_eligible(w) || M <= 16u || (w.N & 31u) != 0u) return false;
        const uint32_t M_pad = (M + 15u) & ~15u;
        uint32_t max_n = next_prefetch_w ? std::max(w.N, next_prefetch_w->N) : w.N;
        uint32_t max_k = next_prefetch_w ? std::max(w.K, next_prefetch_w->K) : w.K;
        if (next_qkva && next_qkva->wq && next_qkva->wk && next_qkva->wv) {
            const uint32_t qkn = next_qkva->wq->N + next_qkva->wk->N + next_qkva->wv->N + (next_qkva->wag ? next_qkva->wag->N : 0u);
            max_n = std::max(max_n, qkn);
            max_k = std::max(max_k, next_qkva->wq->K);
        }
        if (!ensure(M_pad, max_n, max_k, stream)) return false;

        const uint32_t t0_nc = std::min(choose_tile_n(w.N, w.K), w.N);
        const int pslot = find_pref_slot(w.d_w, 0u, t0_nc, false);
        const int sw_slot = (pslot >= 0) ? pref_slot_sw[pslot] : 0;
        const int nxt_sw  = (sw_slot + 1) % 3;
        if (!run_raw_into_c(w, d_iq_grids, d_in, M, M_pad, d_c0, sw_slot, next_prefetch_w, nxt_sw, stream, launches, 17u, in_is_bf16, next_qkva)) {
            return false;
        }

        const bool do_fp8 = write_fp8 && (d_next_norm_w != nullptr);
        const int32_t rc = x_is_bf16
            ? roce_c0_mxfp8_bf16x_fn(
                roce_comm, d_c0, d_sx, d_sw[sw_slot], w.d_bias,
                d_x_res, d_post_norm_w, d_next_norm_w,
                d_out_norm_f32,
                do_fp8 ? static_cast<void*>(d_x_fp8) : nullptr,
                do_fp8 ? d_sx_alt : nullptr,
                M, do_fp8 ? M_pad : M, w.N,
                residual_mult, post_eps, next_eps,
                unit_offset ? 1u : 0u, next_is_h32 ? 1u : 0u, stream)
            : roce_c0_mxfp8_fn(
                roce_comm, d_c0, d_sx, d_sw[sw_slot], w.d_bias,
                reinterpret_cast<float*>(d_x_res), d_post_norm_w, d_next_norm_w,
                d_out_norm_f32,
                do_fp8 ? static_cast<void*>(d_x_fp8) : nullptr,
                do_fp8 ? d_sx_alt : nullptr,
                M, do_fp8 ? M_pad : M, w.N,
                residual_mult, post_eps, next_eps,
                unit_offset ? 1u : 0u, next_is_h32 ? 1u : 0u, stream);
        cudaEventRecord(ev_sw_done[sw_slot], stream);
        launches++;
        if (rc != 0) {
            last_x_tag = nullptr;
            return false;
        }

        if (do_fp8 && next_tag_ptr) {
            std::swap(d_sx, d_sx_alt);
            last_x_tag = next_tag_ptr;
            last_x_M   = M;
            last_x_K   = w.N;
            last_x_h32 = next_is_h32;
        } else {
            last_x_tag = nullptr;
        }
        return true;
    }

    /* Super-Megakernel: Overlapped Gate + Up + Fused SwiGLU -> Direct Row-FP8 (+ prefetch down_proj Tile 0!) */
    bool fused_gate_up_swiglu(
        const BeMatrix& wg, const BeMatrix& wu, const BeIqGrids* d_iq_grids,
        const float* d_in, const float* out_act_tag,
        uint32_t M, uint32_t mlp_act, float limit, bool next_down_is_h32,
        const BeMatrix* next_down_w,
        cudaStream_t stream, uint64_t& launches)
    {
        if (!matrix_fp8_eligible(wg) || !matrix_fp8_eligible(wu) || M <= 16u) return false;
        if (wg.N != wu.N || wg.K != wu.K || (wg.N & 15u) != 0u || wg.d_bias || wu.d_bias) return false;
        const bool need_h32 = (wg.kind == MAT_JANGH2 && wg.had_block == 32u);
        if ((wu.kind == MAT_JANGH2 && wu.had_block == 32u) != need_h32) return false;

        const uint32_t M_pad = (M + 15u) & ~15u;
        const uint32_t max_n = next_down_w ? std::max(wg.N, next_down_w->N) : wg.N;
        const uint32_t max_k = next_down_w ? std::max({ wg.K, wg.N, next_down_w->K }) : std::max(wg.K, wg.N);
        if (!ensure(M_pad, max_n, max_k, stream)) return false;

        const uint32_t g0_nc = std::min(choose_tile_n(wg.N, wg.K), wg.N);
        const int g_pslot   = find_pref_slot(wg.d_w, 0u, g0_nc, false);
        const int g_sw      = (g_pslot >= 0) ? pref_slot_sw[g_pslot] : 0;
        const int u_sw      = (g_sw + 1) % 3;
        const int d_sw_slot = (g_sw + 2) % 3; /* distinct scale slot so g_sw & u_sw stay intact for SwiGLU! */

        if (!run_raw_into_c(wg, d_iq_grids, d_in, M, M_pad, d_c0, g_sw, &wu, u_sw, stream, launches)) return false;
        if (!run_raw_into_c(wu, d_iq_grids, d_in, M, M_pad, d_c1, u_sw, next_down_w, d_sw_slot, stream, launches)) return false;

        const size_t swiglu_smem = (wg.N <= 24576u) ? (static_cast<size_t>(wg.N) * sizeof(__nv_bfloat16)) : 0ULL;
        k_mega_fp8_swiglu_to_row_fp8<<<M_pad, 256, swiglu_smem, stream>>>(
            d_c0, d_c1, d_sx, d_sw[g_sw], d_sw[u_sw],
            d_x_fp8, d_sx_alt, M, M_pad, wg.N, mlp_act, limit, next_down_is_h32 ? 1u : 0u);
        std::swap(d_sx, d_sx_alt);
        cudaEventRecord(ev_sw_done[g_sw], stream);
        cudaEventRecord(ev_sw_done[u_sw], stream);
        launches++;

        last_x_tag = out_act_tag;
        last_x_M   = M;
        last_x_K   = wg.N;
        last_x_h32 = next_down_is_h32;
        return true;
    }

    /* 100% GPU-Resident Zero-Sync Expert-Grouped FP8 Tensor Core MoE Prefill (M > 16)!
     * Accepts optional pre-computed `(d_pre_ids, d_pre_w)` (e.g. ZAYA EDA router or Hy4.1 router). */
    bool grouped_moe_prefill(
        uint32_t M, uint32_t E, uint32_t top_k, uint32_t in_dim, uint32_t inter_loc, uint32_t out_dim,
        const float* d_in_f32, float* d_out_f32,
        const float* d_router_logits, const float* d_expert_bias,
        const int32_t* d_pre_ids, const float* d_pre_w,
        uint32_t use_sigmoid, uint32_t norm_topk, uint32_t pre_bias_l1, float route_scale, MoeGroups groups,
        uint32_t exp_kind, uint32_t bits, uint32_t gs, uint32_t gu_wpr, uint32_t dn_wpr,
        const void* const* d_exp_gate_w, const void* const* d_exp_up_w, const void* const* d_exp_down_w,
        const void* d_gate_q, const void* d_gate_s, const void* d_gate_b, const float* d_gate_gm,
        const void* d_up_q,   const void* d_up_s,   const void* d_up_b,   const float* d_up_gm,
        const void* d_down_q, const void* d_down_s, const void* d_down_b, const float* d_down_gm,
        uint32_t mlp_act, float limit,
        cudaStream_t stream, uint64_t& launches)
    {
        if (M <= 16u || E == 0u || E > 512u || top_k == 0u || top_k > 32u) return false;
        if ((in_dim & 31u) != 0u || (inter_loc & 31u) != 0u || (out_dim & 7u) != 0u) return false;
        if (exp_kind != MAT_BF16 && exp_kind != MAT_BF12 && exp_kind != MAT_JANG_AFFINE &&
            exp_kind != MAT_BLOCK_FP8 && exp_kind != MAT_FP4_MICRO) return false;

        const uint32_t M_pad = (M + 15u) & ~15u;
        if (!ensure(M_pad, std::max(inter_loc, out_dim), std::max(in_dim, inter_loc), stream)) return false;
        if (!ensure_moe_scratch(M, E, top_k, inter_loc, out_dim, stream)) return false;

        prepare_x(d_in_f32, M, M_pad, in_dim, /*need_h32=*/false, stream, launches);

        const int32_t* ids_ptr = d_pre_ids;
        const float*   w_ptr   = d_pre_w;
        if (!ids_ptr || !w_ptr) {
            if (!d_router_logits) return false;
            k_fp8pf_moe_topk_batch<<<M, 256, 0, stream>>>(
                d_router_logits, d_expert_bias, d_moe_ids_pf, d_moe_w_pf,
                M, E, top_k, use_sigmoid, norm_topk, pre_bias_l1, route_scale, groups);
            launches++;
            ids_ptr = d_moe_ids_pf;
            w_ptr   = d_moe_w_pf;
        }

        const uint32_t tot_pairs = M * top_k;
        const uint32_t max_tiles = ((tot_pairs + 15u) >> 4u) + E;
        k_fp8pf_moe_build_tiles<<<1, 256, 0, stream>>>(
            ids_ptr, d_moe_sorted_pairs, d_moe_tiles, d_moe_num_tiles, tot_pairs, E);
        launches++;

        k_fp8pf_moe_tc_gu_swiglu_e4m3<<<dim3((inter_loc + 31u) >> 5u, max_tiles), 128, 0, stream>>>(
            d_x_fp8, d_sx, d_moe_sorted_pairs, d_moe_tiles, d_moe_num_tiles,
            d_exp_gate_w, d_exp_up_w,
            d_gate_q, d_gate_s, d_gate_b, d_gate_gm,
            d_up_q,   d_up_s,   d_up_b,   d_up_gm,
            d_moe_mid_f32, top_k, inter_loc, in_dim,
            exp_kind, bits, gs, gu_wpr, mlp_act, limit);
        launches++;

        const uint32_t pairs_pad = (tot_pairs + 15u) & ~15u;
        k_fp8pf_f32_to_row_fp8_pad<<<pairs_pad, 256, 0, stream>>>(
            d_moe_mid_f32, d_moe_mid_fp8, d_moe_mid_sx, tot_pairs, pairs_pad, inter_loc, 0u);
        launches++;

        k_fp8pf_moe_tc_down_e4m3<<<dim3((out_dim + 31u) >> 5u, max_tiles), 128, 0, stream>>>(
            d_moe_mid_fp8, d_moe_mid_sx, w_ptr, d_moe_sorted_pairs, d_moe_tiles, d_moe_num_tiles,
            d_exp_down_w,
            d_down_q, d_down_s, d_down_b, d_down_gm,
            d_moe_pair_out, out_dim, inter_loc,
            exp_kind, bits, gs, dn_wpr);
        launches++;

        const size_t tot_out = static_cast<size_t>(M) * out_dim;
        k_fp8pf_moe_combine_pairs<<<static_cast<unsigned>((tot_out + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_moe_pair_out, d_out_f32, M, top_k, out_dim);
        launches++;
        last_x_tag = nullptr;
        return true;
    }
};

/* Law-7 0-ULP INT8 W8A16 / W8A8 SpecDec Verify Kernel (`M=1..16`, `LDG.128` L1::no_allocate, `__dp4a`) */
__global__ __launch_bounds__(256, 2) void k_fast_int8_verify_i8(
    const int8_t* __restrict__ w_i8,
    const float*  __restrict__ w_sc, /* [N] per-channel scale */
    const int8_t* __restrict__ x_q8, /* [M, K] quantized int8 activations */
    const float*  __restrict__ x_sc, /* [M] per-row activation scale */
    float*        __restrict__ y,    /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * 8u;
    if (row >= N || m0 >= M || (K & 15u) != 0u) return;

    const uint32_t m_cnt  = min(8u, M - m0);
    const uint32_t k_vec4 = K >> 4u; /* 16 int8 = 1 uint4 = 4 int32 */
    const uint4* wr4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(row) * K);
    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint32_t vi = lane; vi < k_vec4; vi += 32u) {
        uint4 wv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w)
            : "l"(wr4 + vi));
#else
        wv = __ldg(wr4 + vi);
#endif
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u < m_cnt) {
                const uint4* xr4 = reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(m0 + u) * K);
                const uint4 xv   = __ldg(xr4 + vi);
                int32_t d = __dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), acc[u]);
                d = __dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), d);
                d = __dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), d);
                acc[u] = __dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), d);
            }
        }
    }
    const float wsc = __ldg(&w_sc[row]);
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        if (u < m_cnt) {
            int32_t s = acc[u];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0u) {
                y[static_cast<size_t>(m0 + u) * N + row] = static_cast<float>(s) * wsc * __ldg(&x_sc[m0 + u]);
            }
        }
    }
}

inline cudaError_t launch_fast_int8_verify_i8(
    const int8_t* w_i8, const float* w_sc, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 15u) != 0u || !w_i8 || !w_sc || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    return bloodengine::cuda_math::be_launch_pdl(
        stream, dim3((N + 7u) >> 3u, (M + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
        k_fast_int8_verify_i8, w_i8, w_sc, x_q8, x_sc, y, M, N, K);
}

} // namespace bloodengine::spark::prefill

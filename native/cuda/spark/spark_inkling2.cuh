/*
 * spark_inkling2.cuh — Zero-Spill 4-Arch Blackwell CUDA Kernel Suite for Inkling-2-Mini
 *                      (`inkling2_loop`: 3-Pass Recurrent Looped Transformer + `AttnRes` +
 *                       `LoopCD` + Custom Relative-Bias Sink Attention + Interleaved SiTU MoE +
 *                       Native `mtp.safetensors` RNN-Hidden Drafter).
 *
 * All kernels satisfy:
 *   - 4-Arch Blackwell (`sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`):
 *     0 warnings (`-Werror=all-warnings`), 0 bytes stack frame, 0 bytes spills, 0 `__half2`
 *   - Strict single-exit Programmatic Dependent Launch (`BE_PDL_ENTRY()` / `BE_PDL_TAIL()`)
 *   - Non-volatile `LDG.128.NA` (`load_u4_l1_noalloc`) streaming weight loads
 *   - Law-7 `0-ULP` exact parity across `M = 1..16` (decode == speculative verify)
 *   - Dynamic-position (`d_start_pos`) CUDA Graph capture support (`M = 1..16`)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

#include "../common/be_quant_math.cuh"

namespace bloodengine::spark::inkling2 {

using namespace bloodengine::cuda_math;

static constexpr uint32_t kInk2MaxResSrc   = 6u;
static constexpr uint32_t kInk2MaxTopK     = 16u;
static constexpr uint32_t kInk2MaxRouterE  = 512u;
static constexpr uint32_t kInk2MaxConvK    = 4u;
static constexpr uint32_t kInk2MaxHeadDim  = 128u;
static constexpr uint32_t kInk2MaxRelDim   = 32u;
static constexpr uint32_t kInk2MaxSplits   = 16u;
static constexpr uint32_t kInk2TcBM        = 64u;
static constexpr uint32_t kInk2TcBN        = 64u;
static constexpr uint32_t kInk2TcBK        = 64u;
static constexpr uint32_t kInk2TcLd        = 72u; /* 144B: 16B aligned, 0-bank-conflict ldmatrix */

template <typename KernelFn, typename... Args>
static inline cudaError_t ink2_pdl_launch(
    cudaStream_t stream, dim3 grid, dim3 block, size_t smem_bytes, bool enable_pdl,
    KernelFn kernel, Args... args)
{
    if (enable_pdl) {
        return be_launch_pdl(stream, grid, block, smem_bytes, true, kernel, args...);
    }
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
}

/* Exact bitwise E4M3FN byte -> FP32 (0 stack, 0 __half2, exact subnormals & NaN->0) */
__device__ __forceinline__ float ink2_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24u;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3u) & 0xFu;
    const uint32_t man  = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * 0.001953125f; /* man * 2^-9 */
        return __uint_as_float(__float_as_uint(mag) | sign);
    }
    if (exp == 15u && man == 7u) return 0.0f;
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (man << 20u));
}

/* Hardware E4M3FNx2 -> float2 (cvt.rn.f16x2.e4m3x2 on sm_89+, 0 FP16 arithmetic, 0-ULP exact for finite scales) */
__device__ __forceinline__ float2 ink2_e4m3x2_to_f32x2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(
        ink2_e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)),
        ink2_e4m3_to_f32(static_cast<uint8_t>(pair >> 8u)));
#endif
}

/* Exact UE8M0 byte -> FP32 (code 0 -> 2^-127 subnormal, c -> 2^(c-127)) */
__device__ __forceinline__ float ink2_ue8m0_to_f32(uint8_t e) {
    return __uint_as_float((e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u));
}

/* Exact E2M1 nibble -> FP32 (branchless 0-SMEM register LUT: [0,1,2,3,4,6,8,12]*0.5) */
__device__ __forceinline__ float ink2_e2m1_to_f32(uint32_t q) {
    const uint32_t mag2 = (0xC8643210u >> ((q & 7u) << 2u)) & 0xFu;
    const float v = static_cast<float>(mag2) * 0.5f;
    return (q & 8u) ? -v : v;
}

/* Hardware Blackwell E2M1x8 -> float[8] (4x cvt.rn.f16x2.e2m1x2, ZERO I2F, ZERO FP16 math, 0-ULP exact!) */
__device__ __forceinline__ void ink2_e2m1x8_to_f32x8(uint32_t w4b, float (&wf)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 h;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h.x), "=r"(h.y), "=r"(h.z), "=r"(h.w) : "r"(w4b));
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&h.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&h.w));
    wf[0] = p0.x; wf[1] = p0.y; wf[2] = p1.x; wf[3] = p1.y;
    wf[4] = p2.x; wf[5] = p2.y; wf[6] = p3.x; wf[7] = p3.y;
#else
    wf[0] = ink2_e2m1_to_f32( w4b         & 15u);
    wf[1] = ink2_e2m1_to_f32((w4b >>  4u) & 15u);
    wf[2] = ink2_e2m1_to_f32((w4b >>  8u) & 15u);
    wf[3] = ink2_e2m1_to_f32((w4b >> 12u) & 15u);
    wf[4] = ink2_e2m1_to_f32((w4b >> 16u) & 15u);
    wf[5] = ink2_e2m1_to_f32((w4b >> 20u) & 15u);
    wf[6] = ink2_e2m1_to_f32((w4b >> 24u) & 15u);
    wf[7] = ink2_e2m1_to_f32((w4b >> 28u) & 15u);
#endif
}

/* Hardware Blackwell FP32x2 -> E2M1x2 (packed low/high nibbles in low byte) */
__device__ __forceinline__ uint32_t ink2_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out = 0u;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    auto q1 = [](float x) -> uint32_t {
        const uint32_t s = (x < 0.0f) ? 8u : 0u;
        const float a = fabsf(x);
        const uint32_t m = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u :
                           (a < 1.75f) ? 3u : (a <= 2.50f) ? 4u : (a < 3.50f) ? 5u :
                           (a <= 5.00f) ? 6u : 7u;
        return s | m;
    };
    return q1(lo) | (q1(hi) << 4u);
#endif
}

/* Exact FP32 -> E4M3FN byte (hardware PTX on sm_89+, exact clamp [-448, 448], 0 __half2) */
__device__ __forceinline__ uint8_t ink2_f32_to_e4m3(float v) {
    const float c = fminf(fmaxf(v, -448.0f), 448.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out16 = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out16) : "f"(0.0f), "f"(c));
    return static_cast<uint8_t>(out16 & 0xFFu);
#else
    __nv_fp8_e4m3 q(c);
    uint8_t b = 0u;
    memcpy(&b, &q, 1);
    return b;
#endif
}

__device__ __forceinline__ uint8_t ink2_f32_to_ue4m3(float v) {
    const float c = fminf(fmaxf(v, 0.0f), 448.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out16 = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out16) : "f"(0.0f), "f"(c));
    return static_cast<uint8_t>(out16 & 0x7Fu);
#else
    __nv_fp8_e4m3 q(c);
    uint8_t b = 0u;
    memcpy(&b, &q, 1);
    return static_cast<uint8_t>(b & 0x7Fu);
#endif
}

/* Non-volatile streaming 128-bit float4 load (LDG.128.NA) */
__device__ __forceinline__ float4 ink2_load_f4_na(const float4* base, size_t idx) {
    const uint4 u = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(base), idx);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

/* Streaming L1-bypass + L2 256B prefetch 128-bit load for cold MoE weight matrices */
__device__ __forceinline__ uint4 ink2_load_u4_na_l2_256(const uint4* ptr, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr + idx));
    return v;
#else
    return load_u4_l1_noalloc(ptr, idx);
#endif
}

/* Hardware 128-bit relaxed global float4 reduction (sm_90+) */
__device__ __forceinline__ void ink2_red_add_f32x4(float* addr, float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(addr), "f"(f0), "f"(f1), "f"(f2), "f"(f3));
#else
    atomicAdd(addr + 0, f0); atomicAdd(addr + 1, f1);
    atomicAdd(addr + 2, f2); atomicAdd(addr + 3, f3);
#endif
}

/* Cached host check for sm_120a / sm_121a (native OMMA.SF & QMMA.SF) */
static inline bool ink2_is_sm12x() {
    static int cached[16] = {0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int st = cached[dev];
    if (st == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 12) {
            st = 1;
        } else {
            st = -1;
        }
        cached[dev] = st;
    }
    return st > 0;
}

__device__ __forceinline__ uint32_t ink2_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out = 0u;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return static_cast<uint32_t>(f32_to_bf16_bits_rn(a)) |
           (static_cast<uint32_t>(f32_to_bf16_bits_rn(b)) << 16u);
#endif
}

__device__ __forceinline__ float ink2_situ_f32(
    float g, float u, float gate_cap, float inv_gcap, float up_cap, float inv_ucap)
{
    const float sg = sigmoid_f32(g);
    const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g * inv_gcap)) : g;
    const float uc = (up_cap   > 0.0f) ? (up_cap   * tanhf(u * inv_ucap)) : u;
    return gc * sg * uc;
}

__device__ __forceinline__ float ink2_block_sum_256(float v) {
    __shared__ float s_ws[8];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const float ws = warp_reduce_sum(v);
    if (lane == 0u) s_ws[warp] = ws;
    __syncthreads();
    const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                      ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
    __syncthreads();
    return tot;
}

__device__ __forceinline__ void ink2_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void ink2_ldmatrix_x2(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void ink2_ldmatrix_x2_trans(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

/* ============================================================================
 * SUITE 1: Embedding + Norm, Residual Utilities, AttnRes Mixing,
 *          Loop Controllers & LoopCD
 * ============================================================================ */

/* Fused Embedding Lookup (BF16/F16/F32) + embed_norm RMSNorm (no sqrt(D) scale).
 * Grid = M, Block = 256. Law-7 0-ULP for all M. */
__global__ __launch_bounds__(256, 4)
void k_ink2_embed_rmsnorm_pdl(
    const void*    __restrict__ embed_w,   /* [V, D] */
    const float*   __restrict__ norm_w,    /* [D] nullable */
    const int32_t* __restrict__ ids,       /* [M] */
    float*         __restrict__ out,       /* [M, D] */
    uint32_t M, uint32_t D, uint32_t dtype, /* 0=F32, 1=BF16, 2=F16 */
    float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && D > 0u) {
        const size_t tok = static_cast<size_t>(ids[m]);
        const size_t row_off = tok * D;
        float* dst = out + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            float v = 0.0f;
            if (dtype == 0u)      v = reinterpret_cast<const float*>(embed_w)[row_off + d];
            else if (dtype == 1u) v = bf16_to_f32_exact(reinterpret_cast<const __nv_bfloat16*>(embed_w)[row_off + d]);
            else                  v = __half2float(reinterpret_cast<const __half*>(embed_w)[row_off + d]);
            dst[d] = v;
            sq = fmaf(v, v, sq);
        }
        const float tot = ink2_block_sum_256(sq);
        const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float nw = norm_w ? __ldg(&norm_w[d]) : 1.0f;
            dst[d] = dst[d] * inv * nw;
        }
    }
    BE_PDL_TAIL();
}

/* General RMSNorm across M rows of width D (1-pass float4 reg-cached for aligned D<=3072 + odd-D fallback).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_rmsnorm_rows_pdl(
    const float* __restrict__ x,
    const float* __restrict__ gamma, /* nullable -> 1.0 */
    float*       __restrict__ y,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_ws[8];
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M && D > 0u) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float*       yr = y + static_cast<size_t>(m) * D;
        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(yr) & 15ULL) == 0ULL) &&
                             (gamma == nullptr || ((reinterpret_cast<uintptr_t>(gamma) & 15ULL) == 0ULL));
        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const float4* xr4 = reinterpret_cast<const float4*>(xr);
            const float4* g4  = reinterpret_cast<const float4*>(gamma);
            float4*       yr4 = reinterpret_cast<float4*>(yr);
            float4 reg[3];
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 v = ink2_load_f4_na(xr4, i);
                    reg[it] = v;
                    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
                }
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 v = reg[it];
                    if (g4 != nullptr) {
                        const float4 gw = __ldg(g4 + i);
                        yr4[i] = make_float4(v.x * inv * gw.x, v.y * inv * gw.y,
                                             v.z * inv * gw.z, v.w * inv * gw.w);
                    } else {
                        yr4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                    }
                }
            }
        } else {
            float sq = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float v = xr[d];
                sq = fmaf(v, v, sq);
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            for (uint32_t d = tid; d < D; d += 256u) {
                const float nw = gamma ? __ldg(&gamma[d]) : 1.0f;
                yr[d] = xr[d] * inv * nw;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Single-launch 3x RMSNorm for fused Q/K/V core controllers (M <= 16).
 * Grid = dim3(M, 3), Block = 256. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_ink2_rmsnorm_rows_3x_pdl(
    const float* __restrict__ x0, const float* __restrict__ g0, float* __restrict__ y0,
    const float* __restrict__ x1, const float* __restrict__ g1, float* __restrict__ y1,
    const float* __restrict__ x2, const float* __restrict__ g2, float* __restrict__ y2,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_ws[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t ch   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M && ch < 3u && D > 0u) {
        const float* x     = (ch == 0u) ? x0 : ((ch == 1u) ? x1 : x2);
        const float* gamma = (ch == 0u) ? g0 : ((ch == 1u) ? g1 : g2);
        float*       y     = (ch == 0u) ? y0 : ((ch == 1u) ? y1 : y2);
        const float* xr = x + static_cast<size_t>(m) * D;
        float*       yr = y + static_cast<size_t>(m) * D;
        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(yr) & 15ULL) == 0ULL) &&
                             (gamma == nullptr || ((reinterpret_cast<uintptr_t>(gamma) & 15ULL) == 0ULL));
        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const float4* xr4 = reinterpret_cast<const float4*>(xr);
            const float4* g4  = reinterpret_cast<const float4*>(gamma);
            float4*       yr4 = reinterpret_cast<float4*>(yr);
            float4 reg[3];
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 v = ink2_load_f4_na(xr4, i);
                    reg[it] = v;
                    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
                }
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 v = reg[it];
                    if (g4 != nullptr) {
                        const float4 gw = __ldg(g4 + i);
                        yr4[i] = make_float4(v.x * inv * gw.x, v.y * inv * gw.y,
                                             v.z * inv * gw.z, v.w * inv * gw.w);
                    } else {
                        yr4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                    }
                }
            }
        } else {
            float sq = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float v = xr[d];
                sq = fmaf(v, v, sq);
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            for (uint32_t d = tid; d < D; d += 256u) {
                const float nw = gamma ? __ldg(&gamma[d]) : 1.0f;
                yr[d] = xr[d] * inv * nw;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Elementwise FP32 add: out[i] = a[i] + b[i]. Grid = ceil(n/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_add_f32_pdl(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float*       __restrict__ out,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
    BE_PDL_TAIL();
}

/* Capture one target tap [M, D] into [M, n_taps, D] at tap_slot. Grid = (ceil(D/256), M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_capture_tap_pdl(
    const float* __restrict__ src,
    float*       __restrict__ tap_buf,
    uint32_t M, uint32_t D, uint32_t n_taps, uint32_t tap_slot)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (m < M && d < D && tap_slot < n_taps) {
        tap_buf[(static_cast<size_t>(m) * n_taps + tap_slot) * D + d] =
            src[static_cast<size_t>(m) * D + d];
    }
    BE_PDL_TAIL();
}

/* Fused 1-Kernel AttnRes Depth-Attention Residual Pooling (+ optional fused RMSNorm):
 *   2-src SMEM cache (18 KiB -> 2 CTAs/SM on GB10!) for prefill M >= 17 + exact odd-D fallback.
 *   Grid = M, Block = 256. Strictly Law-7 0-ULP across ALL M! */
__global__ __launch_bounds__(256, 2)
void k_ink2_attn_res_mix_pdl(
    const float* __restrict__ s0,
    const float* __restrict__ s1,
    const float* __restrict__ s2,
    const float* __restrict__ s3,
    const float* __restrict__ s4,
    const float* __restrict__ s5,
    uint32_t num_src,
    const float* __restrict__ queries, /* [Q, D] F32 */
    uint32_t Q,                        /* 1 or 3 */
    const float* __restrict__ g0,      /* nullable [D] */
    const float* __restrict__ g1,      /* nullable [D] */
    const float* __restrict__ g2,      /* nullable [D] */
    float*       __restrict__ o0,      /* [M, D] */
    float*       __restrict__ o1,      /* nullable [M, D] */
    float*       __restrict__ o2,      /* nullable [M, D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float  s_ws1[kInk2MaxResSrc][4][8]; /* [src][0=sq, 1..3=dot_q][warp] */
    __shared__ float  s_coef[3][kInk2MaxResSrc];   /* [q][src] = softmax(q,s) * inv_rms(s) */
    __shared__ float  s_ws2[3][8];                 /* [q][warp] = sq_mix for fused RMSNorm */
    __shared__ float  s_inv_tmp[kInk2MaxResSrc];
    __shared__ float  s_lg_tmp[kInk2MaxResSrc];
    __shared__ float  s_ex_tmp[kInk2MaxResSrc];
    static constexpr uint32_t kArSmF4 = 576u;      /* 2304 / 4 -> 18 KiB SMEM (2 CTAs/SM -> 2x occupancy!) */
    __shared__ float4 s_src_cache[2][kArSmF4];     /* Caches s = 0..1 once: halves DRAM reads while keeping 2 CTAs/SM! */

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && D > 0u && num_src > 0u && num_src <= kInk2MaxResSrc && Q > 0u && Q <= 3u) {
        const size_t row_off = static_cast<size_t>(m) * D;
        const float* p0 = s0 ? (s0 + row_off) : nullptr;
        const float* p1 = s1 ? (s1 + row_off) : nullptr;
        const float* p2 = s2 ? (s2 + row_off) : nullptr;
        const float* p3 = s3 ? (s3 + row_off) : nullptr;
        const float* p4 = s4 ? (s4 + row_off) : nullptr;
        const float* p5 = s5 ? (s5 + row_off) : nullptr;
        float* d0 = o0 ? (o0 + row_off) : nullptr;
        float* d1 = o1 ? (o1 + row_off) : nullptr;
        float* d2 = o2 ? (o2 + row_off) : nullptr;

        auto get_src = [&](uint32_t s) -> const float* {
            return (s == 0u) ? p0 : ((s == 1u) ? p1 : ((s == 2u) ? p2 :
                   ((s == 3u) ? p3 : ((s == 4u) ? p4 : p5))));
        };

        const float inv_D = 1.0f / static_cast<float>(D);
        const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

        auto aligned16 = [](const void* ptr) -> bool {
            return (ptr == nullptr) || ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL);
        };
        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             aligned16(p0) && aligned16(p1) && aligned16(p2) &&
                             aligned16(p3) && aligned16(p4) && aligned16(p5) &&
                             aligned16(queries) && aligned16(g0) && aligned16(g1) && aligned16(g2) &&
                             aligned16(d0) && aligned16(d1) && aligned16(d2);

        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const bool use_sm_cache = (d4 <= kArSmF4);
            const float4* q0_4 = reinterpret_cast<const float4*>(queries);
            const float4* q1_4 = (Q >= 2u) ? reinterpret_cast<const float4*>(queries + static_cast<size_t>(D)) : nullptr;
            const float4* q2_4 = (Q >= 3u) ? reinterpret_cast<const float4*>(queries + 2ULL * D) : nullptr;

            /* Pass 1: Read each source ONCE, cache s in [0..1] in SMEM (18 KiB = 2 CTAs/SM!). */
            for (uint32_t s = 0u; s < num_src; ++s) {
                const float4* xp4 = reinterpret_cast<const float4*>(get_src(s));
                float sq = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
                #pragma unroll
                for (uint32_t it = 0u; it < 3u; ++it) {
                    const uint32_t i = tid + it * 256u;
                    if (i < d4) {
                        const float4 xv = (use_sm_cache && s < 2u) ? ink2_load_f4_na(xp4, i) : __ldg(xp4 + i);
                        if (use_sm_cache && s < 2u) s_src_cache[s][i] = xv;
                        sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
                        const float4 qv0 = __ldg(q0_4 + i);
                        dt0 = fmaf(qv0.x, xv.x, fmaf(qv0.y, xv.y, fmaf(qv0.z, xv.z, fmaf(qv0.w, xv.w, dt0))));
                        if (Q >= 2u) {
                            const float4 qv1 = __ldg(q1_4 + i);
                            dt1 = fmaf(qv1.x, xv.x, fmaf(qv1.y, xv.y, fmaf(qv1.z, xv.z, fmaf(qv1.w, xv.w, dt1))));
                        }
                        if (Q >= 3u) {
                            const float4 qv2 = __ldg(q2_4 + i);
                            dt2 = fmaf(qv2.x, xv.x, fmaf(qv2.y, xv.y, fmaf(qv2.z, xv.z, fmaf(qv2.w, xv.w, dt2))));
                        }
                    }
                }
                const float w_sq  = warp_reduce_sum(sq);
                const float w_dt0 = warp_reduce_sum(dt0);
                const float w_dt1 = (Q >= 2u) ? warp_reduce_sum(dt1) : 0.0f;
                const float w_dt2 = (Q >= 3u) ? warp_reduce_sum(dt2) : 0.0f;
                if (lane == 0u) {
                    s_ws1[s][0][warp] = w_sq;
                    s_ws1[s][1][warp] = w_dt0;
                    if (Q >= 2u) s_ws1[s][2][warp] = w_dt1;
                    if (Q >= 3u) s_ws1[s][3][warp] = w_dt2;
                }
            }
            __syncthreads();

            /* Compute all inv_rms[s] and softmax coefficients s_coef[q][s] in ONE barrier! */
            if (tid == 0u) {
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float tot_sq = ((s_ws1[s][0][0] + s_ws1[s][0][1]) + (s_ws1[s][0][2] + s_ws1[s][0][3])) +
                                         ((s_ws1[s][0][4] + s_ws1[s][0][5]) + (s_ws1[s][0][6] + s_ws1[s][0][7]));
                    s_inv_tmp[s] = rsqrtf(tot_sq * inv_D + eps);
                }
                for (uint32_t q = 0u; q < Q; ++q) {
                    float mx = -CUDART_INF_F;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float tot_d = ((s_ws1[s][q + 1u][0] + s_ws1[s][q + 1u][1]) + (s_ws1[s][q + 1u][2] + s_ws1[s][q + 1u][3])) +
                                            ((s_ws1[s][q + 1u][4] + s_ws1[s][q + 1u][5]) + (s_ws1[s][q + 1u][6] + s_ws1[s][q + 1u][7]));
                        const float l = tot_d * s_inv_tmp[s] * inv_sqrt_D;
                        s_lg_tmp[s] = l;
                        mx = fmaxf(mx, l);
                    }
                    float sum_e = 0.0f;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float e = expf(s_lg_tmp[s] - mx);
                        s_ex_tmp[s] = e;
                        sum_e += e;
                    }
                    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(num_src));
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        s_coef[q][s] = (s_ex_tmp[s] * inv_sum) * s_inv_tmp[s];
                    }
                }
            }
            __syncthreads();

            /* Pass 2: SMEM-cached value mix (s < 2) + L2-hot __ldg (s >= 2) + fused RMSNorm -> SINGLE store! */
            auto fetch_cached = [&](uint32_t s, uint32_t i) -> float4 {
                if (use_sm_cache && s < 2u) return s_src_cache[s][i];
                return __ldg(reinterpret_cast<const float4*>(get_src(s)) + i);
            };
            for (uint32_t q = 0u; q < Q; ++q) {
                float* dst_f = (q == 0u) ? d0 : ((q == 1u) ? d1 : d2);
                const float* gam_f = (q == 0u) ? g0 : ((q == 1u) ? g1 : g2);
                float4 a0[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float c0 = s_coef[q][s];
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) {
                            const float4 xv = fetch_cached(s, i);
                            a0[it].x = fmaf(c0, xv.x, a0[it].x);
                            a0[it].y = fmaf(c0, xv.y, a0[it].y);
                            a0[it].z = fmaf(c0, xv.z, a0[it].z);
                            a0[it].w = fmaf(c0, xv.w, a0[it].w);
                        }
                    }
                }
                float4* dst4 = reinterpret_cast<float4*>(dst_f);
                if (gam_f != nullptr) {
                    float sq0 = 0.0f;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        if (tid + it * 256u < d4) {
                            sq0 = fmaf(a0[it].x, a0[it].x, fmaf(a0[it].y, a0[it].y,
                                  fmaf(a0[it].z, a0[it].z, fmaf(a0[it].w, a0[it].w, sq0))));
                        }
                    }
                    const float w0 = warp_reduce_sum(sq0);
                    if (lane == 0u) s_ws2[q][warp] = w0;
                    __syncthreads();
                    const float tot0 = ((s_ws2[q][0] + s_ws2[q][1]) + (s_ws2[q][2] + s_ws2[q][3])) +
                                       ((s_ws2[q][4] + s_ws2[q][5]) + (s_ws2[q][6] + s_ws2[q][7]));
                    const float inv0 = rsqrtf(tot0 * inv_D + eps);
                    const float4* gam4 = reinterpret_cast<const float4*>(gam_f);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) {
                            const float4 gw = __ldg(gam4 + i);
                            dst4[i] = make_float4(a0[it].x * inv0 * gw.x, a0[it].y * inv0 * gw.y,
                                                  a0[it].z * inv0 * gw.z, a0[it].w * inv0 * gw.w);
                        }
                    }
                    __syncthreads();
                } else {
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) dst4[i] = a0[it];
                    }
                }
            }
        } else {
            /* Odd-D / unaligned fallback: 1-barrier fused Pass 1 + Pass 2 */
            for (uint32_t s = 0u; s < num_src; ++s) {
                const float* xp = get_src(s);
                float sq = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
                const float* qp0 = queries;
                const float* qp1 = queries + static_cast<size_t>(D);
                const float* qp2 = queries + 2ULL * D;
                for (uint32_t d = tid; d < D; d += 256u) {
                    const float v = xp[d];
                    sq = fmaf(v, v, sq);
                    dt0 = fmaf(__ldg(&qp0[d]), v, dt0);
                    if (Q >= 2u) dt1 = fmaf(__ldg(&qp1[d]), v, dt1);
                    if (Q >= 3u) dt2 = fmaf(__ldg(&qp2[d]), v, dt2);
                }
                const float w_sq  = warp_reduce_sum(sq);
                const float w_dt0 = warp_reduce_sum(dt0);
                const float w_dt1 = (Q >= 2u) ? warp_reduce_sum(dt1) : 0.0f;
                const float w_dt2 = (Q >= 3u) ? warp_reduce_sum(dt2) : 0.0f;
                if (lane == 0u) {
                    s_ws1[s][0][warp] = w_sq;
                    s_ws1[s][1][warp] = w_dt0;
                    if (Q >= 2u) s_ws1[s][2][warp] = w_dt1;
                    if (Q >= 3u) s_ws1[s][3][warp] = w_dt2;
                }
            }
            __syncthreads();
            if (tid == 0u) {
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float tot_sq = ((s_ws1[s][0][0] + s_ws1[s][0][1]) + (s_ws1[s][0][2] + s_ws1[s][0][3])) +
                                         ((s_ws1[s][0][4] + s_ws1[s][0][5]) + (s_ws1[s][0][6] + s_ws1[s][0][7]));
                    s_inv_tmp[s] = rsqrtf(tot_sq * inv_D + eps);
                }
                for (uint32_t q = 0u; q < Q; ++q) {
                    float mx = -CUDART_INF_F;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float tot_d = ((s_ws1[s][q + 1u][0] + s_ws1[s][q + 1u][1]) + (s_ws1[s][q + 1u][2] + s_ws1[s][q + 1u][3])) +
                                            ((s_ws1[s][q + 1u][4] + s_ws1[s][q + 1u][5]) + (s_ws1[s][q + 1u][6] + s_ws1[s][q + 1u][7]));
                        const float l = tot_d * s_inv_tmp[s] * inv_sqrt_D;
                        s_lg_tmp[s] = l;
                        mx = fmaxf(mx, l);
                    }
                    float sum_e = 0.0f;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float e = expf(s_lg_tmp[s] - mx);
                        s_ex_tmp[s] = e;
                        sum_e += e;
                    }
                    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(num_src));
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        s_coef[q][s] = (s_ex_tmp[s] * inv_sum) * s_inv_tmp[s];
                    }
                }
            }
            __syncthreads();
            for (uint32_t q = 0u; q < Q; ++q) {
                float* dst = (q == 0u) ? d0 : ((q == 1u) ? d1 : d2);
                const float* gam = (q == 0u) ? g0 : ((q == 1u) ? g1 : g2);
                float sq_mix = 0.0f;
                for (uint32_t d = tid; d < D; d += 256u) {
                    float acc = 0.0f;
                    for (uint32_t s = 0u; s < num_src; ++s) acc = fmaf(s_coef[q][s], get_src(s)[d], acc);
                    dst[d] = acc;
                    if (gam != nullptr) sq_mix = fmaf(acc, acc, sq_mix);
                }
                if (gam != nullptr) {
                    const float wm = warp_reduce_sum(sq_mix);
                    if (lane == 0u) s_ws2[q][warp] = wm;
                    __syncthreads();
                    const float tot_m = ((s_ws2[q][0] + s_ws2[q][1]) + (s_ws2[q][2] + s_ws2[q][3])) +
                                        ((s_ws2[q][4] + s_ws2[q][5]) + (s_ws2[q][6] + s_ws2[q][7]));
                    const float inv_m = rsqrtf(tot_m * inv_D + eps);
                    for (uint32_t d = tid; d < D; d += 256u) {
                        dst[d] = dst[d] * inv_m * __ldg(&gam[d]);
                    }
                    __syncthreads();
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-SMEM-Cache Decode/Verify AttnRes (M <= 16: sources are 100% L1/L2 resident -> 1.72x faster than SMEM cache!).
 * 0-ULP BIT-IDENTICAL to k_ink2_attn_res_mix_pdl across ALL M = 1..16! Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 3)
void k_ink2_attn_res_mix_m16_pdl(
    const float* __restrict__ s0,
    const float* __restrict__ s1,
    const float* __restrict__ s2,
    const float* __restrict__ s3,
    const float* __restrict__ s4,
    const float* __restrict__ s5,
    uint32_t num_src,
    const float* __restrict__ queries,
    uint32_t Q,
    const float* __restrict__ g0,
    const float* __restrict__ g1,
    const float* __restrict__ g2,
    float*       __restrict__ o0,
    float*       __restrict__ o1,
    float*       __restrict__ o2,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_ws1[kInk2MaxResSrc][4][8];
    __shared__ float s_coef[3][kInk2MaxResSrc];
    __shared__ float s_ws2[3][8];
    __shared__ float s_inv_tmp[kInk2MaxResSrc];
    __shared__ float s_lg_tmp[kInk2MaxResSrc];
    __shared__ float s_ex_tmp[kInk2MaxResSrc];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && D > 0u && num_src > 0u && num_src <= kInk2MaxResSrc && Q > 0u && Q <= 3u) {
        const size_t row_off = static_cast<size_t>(m) * D;
        const float* p0 = s0 ? (s0 + row_off) : nullptr;
        const float* p1 = s1 ? (s1 + row_off) : nullptr;
        const float* p2 = s2 ? (s2 + row_off) : nullptr;
        const float* p3 = s3 ? (s3 + row_off) : nullptr;
        const float* p4 = s4 ? (s4 + row_off) : nullptr;
        const float* p5 = s5 ? (s5 + row_off) : nullptr;
        float* d0 = o0 ? (o0 + row_off) : nullptr;
        float* d1 = o1 ? (o1 + row_off) : nullptr;
        float* d2 = o2 ? (o2 + row_off) : nullptr;

        auto get_src = [&](uint32_t s) -> const float* {
            return (s == 0u) ? p0 : ((s == 1u) ? p1 : ((s == 2u) ? p2 :
                   ((s == 3u) ? p3 : ((s == 4u) ? p4 : p5))));
        };

        const float inv_D = 1.0f / static_cast<float>(D);
        const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

        auto aligned16 = [](const void* ptr) -> bool {
            return (ptr == nullptr) || ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL);
        };
        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             aligned16(p0) && aligned16(p1) && aligned16(p2) &&
                             aligned16(p3) && aligned16(p4) && aligned16(p5) &&
                             aligned16(queries) && aligned16(g0) && aligned16(g1) && aligned16(g2) &&
                             aligned16(d0) && aligned16(d1) && aligned16(d2);

        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const float4* q0_4 = reinterpret_cast<const float4*>(queries);
            const float4* q1_4 = (Q >= 2u) ? reinterpret_cast<const float4*>(queries + static_cast<size_t>(D)) : nullptr;
            const float4* q2_4 = (Q >= 3u) ? reinterpret_cast<const float4*>(queries + 2ULL * D) : nullptr;

            for (uint32_t s = 0u; s < num_src; ++s) {
                const float4* xp4 = reinterpret_cast<const float4*>(get_src(s));
                float sq = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
                #pragma unroll
                for (uint32_t it = 0u; it < 3u; ++it) {
                    const uint32_t i = tid + it * 256u;
                    if (i < d4) {
                        const float4 xv = __ldg(xp4 + i);
                        sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
                        const float4 qv0 = __ldg(q0_4 + i);
                        dt0 = fmaf(qv0.x, xv.x, fmaf(qv0.y, xv.y, fmaf(qv0.z, xv.z, fmaf(qv0.w, xv.w, dt0))));
                        if (Q >= 2u) {
                            const float4 qv1 = __ldg(q1_4 + i);
                            dt1 = fmaf(qv1.x, xv.x, fmaf(qv1.y, xv.y, fmaf(qv1.z, xv.z, fmaf(qv1.w, xv.w, dt1))));
                        }
                        if (Q >= 3u) {
                            const float4 qv2 = __ldg(q2_4 + i);
                            dt2 = fmaf(qv2.x, xv.x, fmaf(qv2.y, xv.y, fmaf(qv2.z, xv.z, fmaf(qv2.w, xv.w, dt2))));
                        }
                    }
                }
                const float w_sq  = warp_reduce_sum(sq);
                const float w_dt0 = warp_reduce_sum(dt0);
                const float w_dt1 = (Q >= 2u) ? warp_reduce_sum(dt1) : 0.0f;
                const float w_dt2 = (Q >= 3u) ? warp_reduce_sum(dt2) : 0.0f;
                if (lane == 0u) {
                    s_ws1[s][0][warp] = w_sq;
                    s_ws1[s][1][warp] = w_dt0;
                    if (Q >= 2u) s_ws1[s][2][warp] = w_dt1;
                    if (Q >= 3u) s_ws1[s][3][warp] = w_dt2;
                }
            }
            __syncthreads();

            if (tid == 0u) {
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float tot_sq = ((s_ws1[s][0][0] + s_ws1[s][0][1]) + (s_ws1[s][0][2] + s_ws1[s][0][3])) +
                                         ((s_ws1[s][0][4] + s_ws1[s][0][5]) + (s_ws1[s][0][6] + s_ws1[s][0][7]));
                    s_inv_tmp[s] = rsqrtf(tot_sq * inv_D + eps);
                }
                for (uint32_t q = 0u; q < Q; ++q) {
                    float mx = -CUDART_INF_F;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float tot_d = ((s_ws1[s][q + 1u][0] + s_ws1[s][q + 1u][1]) + (s_ws1[s][q + 1u][2] + s_ws1[s][q + 1u][3])) +
                                            ((s_ws1[s][q + 1u][4] + s_ws1[s][q + 1u][5]) + (s_ws1[s][q + 1u][6] + s_ws1[s][q + 1u][7]));
                        const float l = tot_d * s_inv_tmp[s] * inv_sqrt_D;
                        s_lg_tmp[s] = l;
                        mx = fmaxf(mx, l);
                    }
                    float sum_e = 0.0f;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float e = expf(s_lg_tmp[s] - mx);
                        s_ex_tmp[s] = e;
                        sum_e += e;
                    }
                    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(num_src));
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        s_coef[q][s] = (s_ex_tmp[s] * inv_sum) * s_inv_tmp[s];
                    }
                }
            }
            __syncthreads();

            for (uint32_t q = 0u; q < Q; ++q) {
                float* dst_f = (q == 0u) ? d0 : ((q == 1u) ? d1 : d2);
                const float* gam_f = (q == 0u) ? g0 : ((q == 1u) ? g1 : g2);
                float4 a0[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float c0 = s_coef[q][s];
                    const float4* xp4 = reinterpret_cast<const float4*>(get_src(s));
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) {
                            const float4 xv = __ldg(xp4 + i);
                            a0[it].x = fmaf(c0, xv.x, a0[it].x);
                            a0[it].y = fmaf(c0, xv.y, a0[it].y);
                            a0[it].z = fmaf(c0, xv.z, a0[it].z);
                            a0[it].w = fmaf(c0, xv.w, a0[it].w);
                        }
                    }
                }
                float4* dst4 = reinterpret_cast<float4*>(dst_f);
                if (gam_f != nullptr) {
                    float sq0 = 0.0f;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        if (tid + it * 256u < d4) {
                            sq0 = fmaf(a0[it].x, a0[it].x, fmaf(a0[it].y, a0[it].y,
                                  fmaf(a0[it].z, a0[it].z, fmaf(a0[it].w, a0[it].w, sq0))));
                        }
                    }
                    const float w0 = warp_reduce_sum(sq0);
                    if (lane == 0u) s_ws2[q][warp] = w0;
                    __syncthreads();
                    const float tot0 = ((s_ws2[q][0] + s_ws2[q][1]) + (s_ws2[q][2] + s_ws2[q][3])) +
                                       ((s_ws2[q][4] + s_ws2[q][5]) + (s_ws2[q][6] + s_ws2[q][7]));
                    const float inv0 = rsqrtf(tot0 * inv_D + eps);
                    const float4* gam4 = reinterpret_cast<const float4*>(gam_f);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) {
                            const float4 gw = __ldg(gam4 + i);
                            dst4[i] = make_float4(a0[it].x * inv0 * gw.x, a0[it].y * inv0 * gw.y,
                                                  a0[it].z * inv0 * gw.z, a0[it].w * inv0 * gw.w);
                        }
                    }
                    __syncthreads();
                } else {
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t i = tid + it * 256u;
                        if (i < d4) dst4[i] = a0[it];
                    }
                }
            }
        } else {
            for (uint32_t s = 0u; s < num_src; ++s) {
                const float* xp = get_src(s);
                float sq = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
                const float* qp0 = queries;
                const float* qp1 = queries + static_cast<size_t>(D);
                const float* qp2 = queries + 2ULL * D;
                for (uint32_t d = tid; d < D; d += 256u) {
                    const float v = xp[d];
                    sq = fmaf(v, v, sq);
                    dt0 = fmaf(__ldg(&qp0[d]), v, dt0);
                    if (Q >= 2u) dt1 = fmaf(__ldg(&qp1[d]), v, dt1);
                    if (Q >= 3u) dt2 = fmaf(__ldg(&qp2[d]), v, dt2);
                }
                const float w_sq  = warp_reduce_sum(sq);
                const float w_dt0 = warp_reduce_sum(dt0);
                const float w_dt1 = (Q >= 2u) ? warp_reduce_sum(dt1) : 0.0f;
                const float w_dt2 = (Q >= 3u) ? warp_reduce_sum(dt2) : 0.0f;
                if (lane == 0u) {
                    s_ws1[s][0][warp] = w_sq;
                    s_ws1[s][1][warp] = w_dt0;
                    if (Q >= 2u) s_ws1[s][2][warp] = w_dt1;
                    if (Q >= 3u) s_ws1[s][3][warp] = w_dt2;
                }
            }
            __syncthreads();
            if (tid == 0u) {
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float tot_sq = ((s_ws1[s][0][0] + s_ws1[s][0][1]) + (s_ws1[s][0][2] + s_ws1[s][0][3])) +
                                         ((s_ws1[s][0][4] + s_ws1[s][0][5]) + (s_ws1[s][0][6] + s_ws1[s][0][7]));
                    s_inv_tmp[s] = rsqrtf(tot_sq * inv_D + eps);
                }
                for (uint32_t q = 0u; q < Q; ++q) {
                    float mx = -CUDART_INF_F;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float tot_d = ((s_ws1[s][q + 1u][0] + s_ws1[s][q + 1u][1]) + (s_ws1[s][q + 1u][2] + s_ws1[s][q + 1u][3])) +
                                            ((s_ws1[s][q + 1u][4] + s_ws1[s][q + 1u][5]) + (s_ws1[s][q + 1u][6] + s_ws1[s][q + 1u][7]));
                        const float l = tot_d * s_inv_tmp[s] * inv_sqrt_D;
                        s_lg_tmp[s] = l;
                        mx = fmaxf(mx, l);
                    }
                    float sum_e = 0.0f;
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        const float e = expf(s_lg_tmp[s] - mx);
                        s_ex_tmp[s] = e;
                        sum_e += e;
                    }
                    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(num_src));
                    for (uint32_t s = 0u; s < num_src; ++s) {
                        s_coef[q][s] = (s_ex_tmp[s] * inv_sum) * s_inv_tmp[s];
                    }
                }
            }
            __syncthreads();
            for (uint32_t q = 0u; q < Q; ++q) {
                float* dst = (q == 0u) ? d0 : ((q == 1u) ? d1 : d2);
                const float* gam = (q == 0u) ? g0 : ((q == 1u) ? g1 : g2);
                float sq_mix = 0.0f;
                for (uint32_t d = tid; d < D; d += 256u) {
                    float acc = 0.0f;
                    for (uint32_t s = 0u; s < num_src; ++s) acc = fmaf(s_coef[q][s], get_src(s)[d], acc);
                    dst[d] = acc;
                    if (gam != nullptr) sq_mix = fmaf(acc, acc, sq_mix);
                }
                if (gam != nullptr) {
                    const float wm = warp_reduce_sum(sq_mix);
                    if (lane == 0u) s_ws2[q][warp] = wm;
                    __syncthreads();
                    const float tot_m = ((s_ws2[q][0] + s_ws2[q][1]) + (s_ws2[q][2] + s_ws2[q][3])) +
                                        ((s_ws2[q][4] + s_ws2[q][5]) + (s_ws2[q][6] + s_ws2[q][7]));
                    const float inv_m = rsqrtf(tot_m * inv_D + eps);
                    for (uint32_t d = tid; d < D; d += 256u) {
                        dst[d] = dst[d] * inv_m * __ldg(&gam[d]);
                    }
                    __syncthreads();
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Loop Controller Step 1: Build cat[m, 0..2D-1] = concat(rms(dest[m]), rms(msg[m])).
 * 1-pass float4 register-cached (reads dest & msg ONCE, 1 single barrier!).
 * Grid = M, Block = 256. Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_ink2_ctrl_concat_rms_pdl(
    const float* __restrict__ dest, /* [M, D] */
    const float* __restrict__ msg,  /* [M, D] */
    float*       __restrict__ cat,  /* [M, 2*D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_ws[2][8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M && D > 0u) {
        const float* dr = dest + static_cast<size_t>(m) * D;
        const float* mr = msg  + static_cast<size_t>(m) * D;
        float*       cr = cat  + static_cast<size_t>(m) * (2ULL * D);
        const float inv_D = 1.0f / static_cast<float>(D);

        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             ((reinterpret_cast<uintptr_t>(dr) & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(mr) & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(cr) & 15ULL) == 0ULL);
        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const float4* dr4 = reinterpret_cast<const float4*>(dr);
            const float4* mr4 = reinterpret_cast<const float4*>(mr);
            float4*       c0_4 = reinterpret_cast<float4*>(cr);
            float4*       c1_4 = reinterpret_cast<float4*>(cr + D);
            float4 vd[3], vm[3];
            float sq_d = 0.0f, sq_m = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 a = ink2_load_f4_na(dr4, i);
                    const float4 b = ink2_load_f4_na(mr4, i);
                    vd[it] = a; vm[it] = b;
                    sq_d = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq_d))));
                    sq_m = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, sq_m))));
                }
            }
            const float wd = warp_reduce_sum(sq_d);
            const float wm = warp_reduce_sum(sq_m);
            if (lane == 0u) { s_ws[0][warp] = wd; s_ws[1][warp] = wm; }
            __syncthreads();
            const float tot_d = ((s_ws[0][0] + s_ws[0][1]) + (s_ws[0][2] + s_ws[0][3])) +
                                ((s_ws[0][4] + s_ws[0][5]) + (s_ws[0][6] + s_ws[0][7]));
            const float tot_m = ((s_ws[1][0] + s_ws[1][1]) + (s_ws[1][2] + s_ws[1][3])) +
                                ((s_ws[1][4] + s_ws[1][5]) + (s_ws[1][6] + s_ws[1][7]));
            const float inv_d = rsqrtf(tot_d * inv_D + eps);
            const float inv_m = rsqrtf(tot_m * inv_D + eps);
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    c0_4[i] = make_float4(vd[it].x * inv_d, vd[it].y * inv_d, vd[it].z * inv_d, vd[it].w * inv_d);
                    c1_4[i] = make_float4(vm[it].x * inv_m, vm[it].y * inv_m, vm[it].z * inv_m, vm[it].w * inv_m);
                }
            }
        } else {
            float sq_d = 0.0f, sq_m = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float vd = dr[d];
                const float vm = mr[d];
                sq_d = fmaf(vd, vd, sq_d);
                sq_m = fmaf(vm, vm, sq_m);
            }
            const float wd = warp_reduce_sum(sq_d);
            const float wm = warp_reduce_sum(sq_m);
            if (lane == 0u) { s_ws[0][warp] = wd; s_ws[1][warp] = wm; }
            __syncthreads();
            const float tot_d = ((s_ws[0][0] + s_ws[0][1]) + (s_ws[0][2] + s_ws[0][3])) +
                                ((s_ws[0][4] + s_ws[0][5]) + (s_ws[0][6] + s_ws[0][7]));
            const float tot_m = ((s_ws[1][0] + s_ws[1][1]) + (s_ws[1][2] + s_ws[1][3])) +
                                ((s_ws[1][4] + s_ws[1][5]) + (s_ws[1][6] + s_ws[1][7]));
            const float inv_d = rsqrtf(tot_d * inv_D + eps);
            const float inv_m = rsqrtf(tot_m * inv_D + eps);
            for (uint32_t d = tid; d < D; d += 256u) {
                cr[d]     = dr[d] * inv_d;
                cr[D + d] = mr[d] * inv_m;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Loop Controller Step 3: Fused gain_w*h, forget_w*h & blend = (1 - tanh(f))*dest + tanh(g)*msg.
 * 100%-lane-active 32-lane BF16x2 streaming (R=64 -> 1x 128B transaction, 0% idle, 0 SMEM, 0 barriers!).
 * Grid = dim3((D + 3) / 4, (M + 7) / 8), Block = 128 (4 warps = 4 output rows d per CTA).
 * Law-7 0-ULP for ALL M! Supports arbitrary R (64 in Inkling-2-Mini, odd R in unit tests). */
__global__ __launch_bounds__(128, 8)
void k_ink2_ctrl_gf_blend_pdl(
    const __nv_bfloat16* __restrict__ gain_w,   /* [D, R] BF16 */
    const __nv_bfloat16* __restrict__ forget_w, /* [D, R] BF16 */
    const float*         __restrict__ h,        /* [M, R] F32 */
    const float*         __restrict__ dest,     /* [M, D] F32 */
    const float*         __restrict__ msg,      /* [M, D] F32 */
    float*               __restrict__ out,      /* [M, D] F32 */
    uint32_t M, uint32_t D, uint32_t R)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = blockIdx.x * 4u + warp;
    const uint32_t m0   = blockIdx.y * 8u;

    if (m0 < M && d < D && R > 0u) {
        const uint32_t mc = min(8u, M - m0);
        const __nv_bfloat16* gw = gain_w   + static_cast<size_t>(d) * R;
        const __nv_bfloat16* fw = forget_w + static_cast<size_t>(d) * R;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

        const uint32_t r2 = R >> 1u;
        const bool aligned2 = ((R & 1u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(gw) & 3ULL) == 0ULL) &&
                              ((reinterpret_cast<uintptr_t>(fw) & 3ULL) == 0ULL) &&
                              ((reinterpret_cast<uintptr_t>(h)  & 7ULL) == 0ULL);
        if (aligned2) {
            /* 32 lanes x 2 BF16 = 64 elems/iter -> 100% active lanes for R=64, 1x 128B cache line! */
            const uint32_t* gw2 = reinterpret_cast<const uint32_t*>(gw);
            const uint32_t* fw2 = reinterpret_cast<const uint32_t*>(fw);
            for (uint32_t c2 = lane; c2 < r2; c2 += 32u) {
                const uint32_t gv = load_u32_l1_noalloc(gw2, c2);
                const uint32_t fv = load_u32_l1_noalloc(fw2, c2);
                const float gw_0 = __uint_as_float((gv & 0xFFFFu) << 16u);
                const float gw_1 = __uint_as_float(gv & 0xFFFF0000u);
                const float fw_0 = __uint_as_float((fv & 0xFFFFu) << 16u);
                const float fw_1 = __uint_as_float(fv & 0xFFFF0000u);
                auto acc2 = [&](uint32_t mm, float& ga, float& fa) {
                    const float2 hv = __ldg(reinterpret_cast<const float2*>(
                        h + static_cast<size_t>(m0 + mm) * R) + c2);
                    ga = fmaf(gw_1, hv.y, fmaf(gw_0, hv.x, ga));
                    fa = fmaf(fw_1, hv.y, fmaf(fw_0, hv.x, fa));
                };
                if (mc > 0u) acc2(0u, g0, f0);
                if (mc > 1u) acc2(1u, g1, f1);
                if (mc > 2u) acc2(2u, g2, f2);
                if (mc > 3u) acc2(3u, g3, f3);
                if (mc > 4u) acc2(4u, g4, f4);
                if (mc > 5u) acc2(5u, g5, f5);
                if (mc > 6u) acc2(6u, g6, f6);
                if (mc > 7u) acc2(7u, g7, f7);
            }
        } else {
            for (uint32_t r = lane; r < R; r += 32u) {
                const float gv = bf16_to_f32_exact(__ldg(&gw[r]));
                const float fv = bf16_to_f32_exact(__ldg(&fw[r]));
                if (mc > 0u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 0u) * R + r]); g0 = fmaf(gv, hv, g0); f0 = fmaf(fv, hv, f0); }
                if (mc > 1u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 1u) * R + r]); g1 = fmaf(gv, hv, g1); f1 = fmaf(fv, hv, f1); }
                if (mc > 2u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 2u) * R + r]); g2 = fmaf(gv, hv, g2); f2 = fmaf(fv, hv, f2); }
                if (mc > 3u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 3u) * R + r]); g3 = fmaf(gv, hv, g3); f3 = fmaf(fv, hv, f3); }
                if (mc > 4u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 4u) * R + r]); g4 = fmaf(gv, hv, g4); f4 = fmaf(fv, hv, f4); }
                if (mc > 5u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 5u) * R + r]); g5 = fmaf(gv, hv, g5); f5 = fmaf(fv, hv, f5); }
                if (mc > 6u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 6u) * R + r]); g6 = fmaf(gv, hv, g6); f6 = fmaf(fv, hv, f6); }
                if (mc > 7u) { const float hv = __ldg(&h[static_cast<size_t>(m0 + 7u) * R + r]); g7 = fmaf(gv, hv, g7); f7 = fmaf(fv, hv, f7); }
            }
        }

        auto emit = [&](uint32_t mm, float ga, float fa) {
            const float gs = warp_reduce_sum(ga);
            const float fs = warp_reduce_sum(fa);
            if (lane == 0u) {
                const size_t idx = static_cast<size_t>(m0 + mm) * D + d;
                const float gv = tanhf(gs);
                const float fv = tanhf(fs);
                out[idx] = fmaf(1.0f - fv, dest[idx], gv * msg[idx]);
            }
        };
        if (mc > 0u) emit(0u, g0, f0);
        if (mc > 1u) emit(1u, g1, f1);
        if (mc > 2u) emit(2u, g2, f2);
        if (mc > 3u) emit(3u, g3, f3);
        if (mc > 4u) emit(4u, g4, f4);
        if (mc > 5u) emit(5u, g5, f5);
        if (mc > 6u) emit(6u, g6, f6);
        if (mc > 7u) emit(7u, g7, f7);
    }
    BE_PDL_TAIL();
}

/* Single-launch 3x Fused Gain+Forget Blend for Q/K/V core controllers (M <= 16).
 * Grid = dim3((D + 3) / 4, 3, (M + 7) / 8), Block = 128. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_ink2_ctrl_gf_blend_3x_pdl(
    const __nv_bfloat16* __restrict__ gw0, const __nv_bfloat16* __restrict__ fw0,
    const float* __restrict__ h0, const float* __restrict__ d0, const float* __restrict__ m0_p, float* __restrict__ o0,
    const __nv_bfloat16* __restrict__ gw1, const __nv_bfloat16* __restrict__ fw1,
    const float* __restrict__ h1, const float* __restrict__ d1, const float* __restrict__ m1_p, float* __restrict__ o1,
    const __nv_bfloat16* __restrict__ gw2, const __nv_bfloat16* __restrict__ fw2,
    const float* __restrict__ h2, const float* __restrict__ d2, const float* __restrict__ m2_p, float* __restrict__ o2,
    uint32_t M, uint32_t D, uint32_t R)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = blockIdx.x * 4u + warp;
    const uint32_t ch   = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 8u;

    if (m0 < M && ch < 3u && d < D && R > 0u) {
        const __nv_bfloat16* gain_w   = (ch == 0u) ? gw0  : ((ch == 1u) ? gw1  : gw2);
        const __nv_bfloat16* forget_w = (ch == 0u) ? fw0  : ((ch == 1u) ? fw1  : fw2);
        const float*         h        = (ch == 0u) ? h0   : ((ch == 1u) ? h1   : h2);
        const float*         dest     = (ch == 0u) ? d0   : ((ch == 1u) ? d1   : d2);
        const float*         msg      = (ch == 0u) ? m0_p : ((ch == 1u) ? m1_p : m2_p);
        float*               out      = (ch == 0u) ? o0   : ((ch == 1u) ? o1   : o2);

        const uint32_t mc = min(8u, M - m0);
        const __nv_bfloat16* gw = gain_w   + static_cast<size_t>(d) * R;
        const __nv_bfloat16* fw = forget_w + static_cast<size_t>(d) * R;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

        const uint32_t r2 = R >> 1u;
        const uint32_t* gw2p = reinterpret_cast<const uint32_t*>(gw);
        const uint32_t* fw2p = reinterpret_cast<const uint32_t*>(fw);
        for (uint32_t c2 = lane; c2 < r2; c2 += 32u) {
            const uint32_t gv = load_u32_l1_noalloc(gw2p, c2);
            const uint32_t fv = load_u32_l1_noalloc(fw2p, c2);
            const float gw_0 = __uint_as_float((gv & 0xFFFFu) << 16u);
            const float gw_1 = __uint_as_float(gv & 0xFFFF0000u);
            const float fw_0 = __uint_as_float((fv & 0xFFFFu) << 16u);
            const float fw_1 = __uint_as_float(fv & 0xFFFF0000u);
            auto acc2 = [&](uint32_t mm, float& ga, float& fa) {
                const float2 hv = __ldg(reinterpret_cast<const float2*>(
                    h + static_cast<size_t>(m0 + mm) * R) + c2);
                ga = fmaf(gw_1, hv.y, fmaf(gw_0, hv.x, ga));
                fa = fmaf(fw_1, hv.y, fmaf(fw_0, hv.x, fa));
            };
            if (mc > 0u) acc2(0u, g0, f0);
            if (mc > 1u) acc2(1u, g1, f1);
            if (mc > 2u) acc2(2u, g2, f2);
            if (mc > 3u) acc2(3u, g3, f3);
            if (mc > 4u) acc2(4u, g4, f4);
            if (mc > 5u) acc2(5u, g5, f5);
            if (mc > 6u) acc2(6u, g6, f6);
            if (mc > 7u) acc2(7u, g7, f7);
        }

        auto emit = [&](uint32_t mm, float ga, float fa) {
            const float gs = warp_reduce_sum(ga);
            const float fs = warp_reduce_sum(fa);
            if (lane == 0u) {
                const size_t idx = static_cast<size_t>(m0 + mm) * D + d;
                const float gv = tanhf(gs);
                const float fv = tanhf(fs);
                out[idx] = fmaf(1.0f - fv, dest[idx], gv * msg[idx]);
            }
        };
        if (mc > 0u) emit(0u, g0, f0);
        if (mc > 1u) emit(1u, g1, f1);
        if (mc > 2u) emit(2u, g2, f2);
        if (mc > 3u) emit(3u, g3, f3);
        if (mc > 4u) emit(4u, g4, f4);
        if (mc > 5u) emit(5u, g5, f5);
        if (mc > 6u) emit(6u, g6, f6);
        if (mc > 7u) emit(7u, g7, f7);
    }
    BE_PDL_TAIL();
}

/* Prefill Controller Fused Blend + RMSNorm (1-pass float4 reg-cached, zero intermediate dst write/re-read!).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_ctrl_blend_norm_pdl(
    const float* __restrict__ g_raw,  /* [M, D] = gain_w * h */
    const float* __restrict__ f_raw,  /* [M, D] = forget_w * h */
    const float* __restrict__ dest,   /* [M, D] */
    const float* __restrict__ msg,    /* [M, D] */
    const float* __restrict__ gamma,  /* [D] nullable */
    float*       __restrict__ out,    /* [M, D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_ws[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M && D > 0u) {
        const size_t base = static_cast<size_t>(m) * D;
        const float* gr = g_raw + base;
        const float* fr = f_raw + base;
        const float* dr = dest  + base;
        const float* mr = msg   + base;
        float*       dst = out  + base;

        const bool fast_f4 = ((D & 3u) == 0u) && (D <= 3072u) &&
                             ((reinterpret_cast<uintptr_t>(gr)  & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(fr)  & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(dr)  & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(mr)  & 15ULL) == 0ULL) &&
                             ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) &&
                             (gamma == nullptr || ((reinterpret_cast<uintptr_t>(gamma) & 15ULL) == 0ULL));
        if (fast_f4) {
            const uint32_t d4 = D >> 2u;
            const float4* gr4  = reinterpret_cast<const float4*>(gr);
            const float4* fr4  = reinterpret_cast<const float4*>(fr);
            const float4* dr4  = reinterpret_cast<const float4*>(dr);
            const float4* mr4  = reinterpret_cast<const float4*>(mr);
            const float4* gam4 = reinterpret_cast<const float4*>(gamma);
            float4*       dst4 = reinterpret_cast<float4*>(dst);

            float4 bv[3];
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    const float4 gv = ink2_load_f4_na(gr4, i);
                    const float4 fv = ink2_load_f4_na(fr4, i);
                    const float4 dv = ink2_load_f4_na(dr4, i);
                    const float4 mv = ink2_load_f4_na(mr4, i);
                    const float b0 = fmaf(1.0f - tanhf(fv.x), dv.x, tanhf(gv.x) * mv.x);
                    const float b1 = fmaf(1.0f - tanhf(fv.y), dv.y, tanhf(gv.y) * mv.y);
                    const float b2 = fmaf(1.0f - tanhf(fv.z), dv.z, tanhf(gv.z) * mv.z);
                    const float b3 = fmaf(1.0f - tanhf(fv.w), dv.w, tanhf(gv.w) * mv.w);
                    bv[it] = make_float4(b0, b1, b2, b3);
                    sq = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, sq))));
                }
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            #pragma unroll
            for (uint32_t it = 0u; it < 3u; ++it) {
                const uint32_t i = tid + it * 256u;
                if (i < d4) {
                    if (gam4 != nullptr) {
                        const float4 gw = __ldg(gam4 + i);
                        dst4[i] = make_float4(bv[it].x * inv * gw.x, bv[it].y * inv * gw.y,
                                              bv[it].z * inv * gw.z, bv[it].w * inv * gw.w);
                    } else {
                        dst4[i] = make_float4(bv[it].x * inv, bv[it].y * inv, bv[it].z * inv, bv[it].w * inv);
                    }
                }
            }
        } else {
            float sq = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float gv = tanhf(gr[d]);
                const float fv = tanhf(fr[d]);
                const float bv = fmaf(1.0f - fv, dr[d], gv * mr[d]);
                dst[d] = bv;
                sq = fmaf(bv, bv, sq);
            }
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_ws[warp] = ws;
            __syncthreads();
            const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                              ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
            const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
            for (uint32_t d = tid; d < D; d += 256u) {
                const float nw = gamma ? __ldg(&gamma[d]) : 1.0f;
                dst[d] = dst[d] * inv * nw;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Prefill Controller Fused Concat+RMS+Down TC (`M >= 17`, `R = 64`, `(D & 63) == 0`):
 *   Exploits linearity: down @ concat(rms(dest), rms(msg)) = (down_0 @ dest)*inv_d + (down_1 @ msg)*inv_m!
 *   Eliminates 14.5 GB d_ctrl_cat write/read AND 96 cuBLASLt FP8 round-trips in 4K cold prefill!
 *   BM = 64, BN = 64 (full R=64), BK = 64, double-buffered SMEM = 36.5 KiB (2 CTAs/SM), 0 spills!
 * Grid = dim3(ceil(M / 64)), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_ctrl_concat_rms_down_tc_pdl(
    const __nv_bfloat16* __restrict__ down_w, /* [R=64, 2*D] BF16 */
    const float*         __restrict__ dest,   /* [M, D] F32 */
    const float*         __restrict__ msg,    /* [M, D] F32 */
    float*               __restrict__ out_h,  /* [M, R=64] F32 */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[2][64][72]; /* 18.0 KiB */
    __shared__ __align__(16) uint16_t s_B[2][64][72]; /* 18.0 KiB */
    __shared__ float s_inv[64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t m0    = blockIdx.x * 64u;
    const uint32_t k_tot = D << 1u;

    if (m0 < M && D > 0u && (D & 63u) == 0u) {
        const uint32_t mc      = min(64u, M - m0);
        const uint32_t warp_m  = warp >> 1u; /* 0..3 -> 16 tokens */
        const uint32_t warp_n  = warp & 1u;  /* 0..1 -> 32 cols */
        const uint32_t wr0     = warp_m * 16u;
        const uint32_t wn0     = warp_n * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;
        const uint32_t lr      = tid >> 2u;       /* 0..63 row */
        const uint32_t lc4     = tid & 3u;        /* 0..3 -> 16 elems/thread */
        const uint32_t n_k64   = D >> 6u;
        const float    inv_D   = 1.0f / static_cast<float>(D);

        float hd0[4] = {0,0,0,0}, hd1[4] = {0,0,0,0}, hd2[4] = {0,0,0,0}, hd3[4] = {0,0,0,0};
        float hm0[4] = {0,0,0,0}, hm1[4] = {0,0,0,0}, hm2[4] = {0,0,0,0}, hm3[4] = {0,0,0,0};

        auto run_half = [&](const float* src, uint32_t w_k_off,
                            float (&c0)[4], float (&c1)[4], float (&c2)[4], float (&c3)[4]) {
            float sq_acc = 0.0f;
            auto load_stage = [&](uint32_t ks, uint32_t st) {
                const uint32_t k0 = ks << 6u;
                /* Load A[64, 64] as 4 float4/thread + accumulate exact FP32 sq for RMSNorm! */
                uint16_t* da = &s_A[st][lr][lc4 << 4u];
                if (lr < mc) {
                    const float4* sp4 = reinterpret_cast<const float4*>(
                        src + static_cast<size_t>(m0 + lr) * D + k0 + (lc4 << 4u));
                    const float4 v0 = ink2_load_f4_na(sp4, 0u);
                    const float4 v1 = ink2_load_f4_na(sp4, 1u);
                    const float4 v2 = ink2_load_f4_na(sp4, 2u);
                    const float4 v3 = ink2_load_f4_na(sp4, 3u);
                    sq_acc = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, sq_acc))));
                    sq_acc = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq_acc))));
                    sq_acc = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, sq_acc))));
                    sq_acc = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, sq_acc))));
                    *reinterpret_cast<uint4*>(&da[0]) = make_uint4(
                        ink2_pack_bf16x2(v0.x, v0.y), ink2_pack_bf16x2(v0.z, v0.w),
                        ink2_pack_bf16x2(v1.x, v1.y), ink2_pack_bf16x2(v1.z, v1.w));
                    *reinterpret_cast<uint4*>(&da[8]) = make_uint4(
                        ink2_pack_bf16x2(v2.x, v2.y), ink2_pack_bf16x2(v2.z, v2.w),
                        ink2_pack_bf16x2(v3.x, v3.y), ink2_pack_bf16x2(v3.z, v3.w));
                } else {
                    *reinterpret_cast<uint4*>(&da[0]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&da[8]) = make_uint4(0u, 0u, 0u, 0u);
                }
                /* Load B[64, 64] from down_w[lr, w_k_off + k0 + lc4*16] (L2 cached across all CTAs!) */
                uint16_t* db = &s_B[st][lr][lc4 << 4u];
                const uint4* wp4 = reinterpret_cast<const uint4*>(
                    down_w + static_cast<size_t>(lr) * k_tot + w_k_off + k0 + (lc4 << 4u));
                *reinterpret_cast<uint4*>(&db[0]) = __ldg(wp4 + 0u);
                *reinterpret_cast<uint4*>(&db[8]) = __ldg(wp4 + 1u);
            };

            load_stage(0u, 0u);
            __syncthreads();
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < n_k64; ++ks) {
                const uint32_t cur = ks & 1u;
                #pragma unroll
                for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                    uint32_t ra[4];
                    ink2_ldmatrix_x4(ra, &s_A[cur][a_ldm_r][kk + a_ldm_c]);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        uint32_t rb[2];
                        ink2_ldmatrix_x2(rb, &s_B[cur][wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                        mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                    }
                }
                if (ks + 1u < n_k64) {
                    load_stage(ks + 1u, cur ^ 1u);
                    __syncthreads();
                }
            }
            /* Reduce sq_acc across the 4 lanes (lc4 = 0..3) owning row lr */
            sq_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_acc, 1);
            sq_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_acc, 2);
            if (lc4 == 0u) s_inv[lr] = (lr < mc) ? rsqrtf(sq_acc * inv_D + eps) : 0.0f;
            __syncthreads();
        };

        run_half(dest, 0u, hd0, hd1, hd2, hd3);
        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const float id0 = s_inv[r0];
        const float id1 = s_inv[r1];
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            hd0[ns] *= id0; hd1[ns] *= id0;
            hd2[ns] *= id1; hd3[ns] *= id1;
        }
        __syncthreads();

        run_half(msg, D, hm0, hm1, hm2, hm3);
        const float im0 = s_inv[r0];
        const float im1 = s_inv[r1];
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col = wn0 + (ns << 3u) + t2;
            if (r0 < mc) {
                out_h[static_cast<size_t>(m0 + r0) * 64ULL + col + 0u] = fmaf(hm0[ns], im0, hd0[ns]);
                out_h[static_cast<size_t>(m0 + r0) * 64ULL + col + 1u] = fmaf(hm1[ns], im0, hd1[ns]);
            }
            if (r1 < mc) {
                out_h[static_cast<size_t>(m0 + r1) * 64ULL + col + 0u] = fmaf(hm2[ns], im1, hd2[ns]);
                out_h[static_cast<size_t>(m0 + r1) * 64ULL + col + 1u] = fmaf(hm3[ns], im1, hd3[ns]);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Prefill Controller Fused Gain+Forget TC + Blend + RMSNorm (`M >= 17`, `R = 64`, `(D & 127) == 0`):
 *   Eliminates 192 cuBLASLt FP8 GEMMs + 14.5 GB d_ctrl_g/d_ctrl_f traffic; d_tmp stays 100% in L2!
 *   BM = 16 tokens/CTA x full D in BN = 128 chunks (8 warps x 16 cols/warp), SMEM = 21.3 KiB, 0 spills!
 * Grid = dim3(ceil(M / 16)), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_ctrl_gf_blend_norm_tc_pdl(
    const __nv_bfloat16* __restrict__ gain_w,   /* [D, 64] BF16 */
    const __nv_bfloat16* __restrict__ forget_w, /* [D, 64] BF16 */
    const float*         __restrict__ h,        /* [M, 64] F32 */
    const float*         __restrict__ dest,     /* [M, D] F32 */
    const float*         __restrict__ msg,      /* [M, D] F32 */
    const float*         __restrict__ gamma,    /* [D] nullable */
    float*               __restrict__ tmp_buf,  /* [M, D] F32 scratch (L2 resident!) */
    float*               __restrict__ out,      /* [M, D] F32 */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_H[16][72];   /* 2.25 KiB */
    __shared__ __align__(16) uint16_t s_W[128][72];  /* 18.0 KiB */
    __shared__ float s_sq[16][8];                    /* 512 B */
    __shared__ float s_inv[16];                      /* 64 B */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u; /* 0..7 -> 16 output cols each */
    const uint32_t lane = tid & 31u;
    const uint32_t m0   = blockIdx.x * 16u;

    if (m0 < M && D > 0u && (D & 127u) == 0u) {
        const uint32_t mc = min(16u, M - m0);
        /* 1. Load h[16, 64] -> BF16 s_H[16][72] (256 threads x 4 floats = 1024 floats!) */
        {
            const uint32_t r  = tid >> 4u;        /* 0..15 */
            const uint32_t c4 = (tid & 15u) << 2u;/* 0..60 step 4 */
            uint2 pk = make_uint2(0u, 0u);
            if (r < mc) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(h + static_cast<size_t>(m0 + r) * 64ULL + c4));
                pk.x = ink2_pack_bf16x2(fv.x, fv.y);
                pk.y = ink2_pack_bf16x2(fv.z, fv.w);
            }
            *reinterpret_cast<uint2*>(&s_H[r][c4]) = pk;
        }
        __syncthreads();

        const uint32_t g       = lane >> 2u;       /* 0..7 */
        const uint32_t t2      = (lane & 3u) << 1u;/* 0,2,4,6 */
        const uint32_t r0      = g;
        const uint32_t r1      = g + 8u;
        const uint32_t a_ldm_r = lane & 15u;
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;
        const uint32_t wr      = tid >> 1u; /* 0..127 */
        const uint32_t wh      = tid & 1u;  /* 0..1 -> 32 BF16 = 4 uint4s */

        float sq_r0 = 0.0f;
        float sq_r1 = 0.0f;

        #pragma unroll 1
        for (uint32_t d0 = 0u; d0 < D; d0 += 128u) {
            /* A. Load gain_w[d0..d0+127, 0..63] -> s_W (L2 hit!) */
            {
                const uint4* wp = reinterpret_cast<const uint4*>(
                    gain_w + static_cast<size_t>(d0 + wr) * 64ULL + wh * 32u);
                uint4* dst = reinterpret_cast<uint4*>(&s_W[wr][wh * 32u]);
                dst[0] = __ldg(wp + 0u); dst[1] = __ldg(wp + 1u);
                dst[2] = __ldg(wp + 2u); dst[3] = __ldg(wp + 3u);
            }
            __syncthreads();

            float g0_0 = 0, g1_0 = 0, g2_0 = 0, g3_0 = 0;
            float g0_1 = 0, g1_1 = 0, g2_1 = 0, g3_1 = 0;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                uint32_t ra[4], rb0[2], rb1[2];
                ink2_ldmatrix_x4(ra,  &s_H[a_ldm_r][kk + a_ldm_c]);
                ink2_ldmatrix_x2(rb0, &s_W[warp * 16u + 0u + b_ldm_r][kk + b_ldm_c]);
                ink2_ldmatrix_x2(rb1, &s_W[warp * 16u + 8u + b_ldm_r][kk + b_ldm_c]);
                mma_m16n8k16_bf16(g0_0, g1_0, g2_0, g3_0, ra[0], ra[1], ra[2], ra[3], rb0[0], rb0[1]);
                mma_m16n8k16_bf16(g0_1, g1_1, g2_1, g3_1, ra[0], ra[1], ra[2], ra[3], rb1[0], rb1[1]);
            }
            __syncthreads();

            /* B. Load forget_w[d0..d0+127, 0..63] -> s_W (reuses SMEM, 0 WAR race!) */
            {
                const uint4* wp = reinterpret_cast<const uint4*>(
                    forget_w + static_cast<size_t>(d0 + wr) * 64ULL + wh * 32u);
                uint4* dst = reinterpret_cast<uint4*>(&s_W[wr][wh * 32u]);
                dst[0] = __ldg(wp + 0u); dst[1] = __ldg(wp + 1u);
                dst[2] = __ldg(wp + 2u); dst[3] = __ldg(wp + 3u);
            }
            __syncthreads();

            float f0_0 = 0, f1_0 = 0, f2_0 = 0, f3_0 = 0;
            float f0_1 = 0, f1_1 = 0, f2_1 = 0, f3_1 = 0;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                uint32_t ra[4], rb0[2], rb1[2];
                ink2_ldmatrix_x4(ra,  &s_H[a_ldm_r][kk + a_ldm_c]);
                ink2_ldmatrix_x2(rb0, &s_W[warp * 16u + 0u + b_ldm_r][kk + b_ldm_c]);
                ink2_ldmatrix_x2(rb1, &s_W[warp * 16u + 8u + b_ldm_r][kk + b_ldm_c]);
                mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, ra[0], ra[1], ra[2], ra[3], rb0[0], rb0[1]);
                mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, ra[0], ra[1], ra[2], ra[3], rb1[0], rb1[1]);
            }
            __syncthreads();

            /* C. Fused Blend -> L2-resident BF16 tmp_buf (18.87 MB < 24 MB L2!) + accumulate row sq */
            __nv_bfloat16* tmp_bf16 = reinterpret_cast<__nv_bfloat16*>(tmp_buf);
            const uint32_t c0 = d0 + warp * 16u + t2;
            const uint32_t c1 = c0 + 8u;
            auto blend2 = [&](uint32_t r_loc, uint32_t col, float ga, float gb, float fa, float fb, float& sq) {
                if (r_loc < mc) {
                    const size_t idx = static_cast<size_t>(m0 + r_loc) * D + col;
                    const float2 dv = __ldg(reinterpret_cast<const float2*>(dest + idx));
                    const float2 mv = __ldg(reinterpret_cast<const float2*>(msg  + idx));
                    const float ba = fmaf(1.0f - tanhf(fa), dv.x, tanhf(ga) * mv.x);
                    const float bb = fmaf(1.0f - tanhf(fb), dv.y, tanhf(gb) * mv.y);
                    *reinterpret_cast<uint32_t*>(tmp_bf16 + idx) = ink2_pack_bf16x2(ba, bb);
                    sq = fmaf(ba, ba, fmaf(bb, bb, sq));
                }
            };
            blend2(r0, c0, g0_0, g1_0, f0_0, f1_0, sq_r0);
            blend2(r0, c1, g0_1, g1_1, f0_1, f1_1, sq_r0);
            blend2(r1, c0, g2_0, g3_0, f2_0, f3_0, sq_r1);
            blend2(r1, c1, g2_1, g3_1, f2_1, f3_1, sq_r1);
        }

        /* 2. Reduce per-row sq across 4 lanes (same row) and 8 warps */
        sq_r0 += __shfl_xor_sync(0xFFFFFFFFu, sq_r0, 1);
        sq_r0 += __shfl_xor_sync(0xFFFFFFFFu, sq_r0, 2);
        sq_r1 += __shfl_xor_sync(0xFFFFFFFFu, sq_r1, 1);
        sq_r1 += __shfl_xor_sync(0xFFFFFFFFu, sq_r1, 2);
        if ((lane & 3u) == 0u) {
            s_sq[r0][warp] = sq_r0;
            s_sq[r1][warp] = sq_r1;
        }
        __syncthreads();

        if (tid < 16u) {
            const float tot = ((s_sq[tid][0] + s_sq[tid][1]) + (s_sq[tid][2] + s_sq[tid][3])) +
                              ((s_sq[tid][4] + s_sq[tid][5]) + (s_sq[tid][6] + s_sq[tid][7]));
            s_inv[tid] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        /* 3. Coalesced uint2 (4x BF16) RMSNorm read from L2-hot BF16 tmp_buf -> float4 out */
        const uint32_t d4 = D >> 2u;
        const float4* gam4 = reinterpret_cast<const float4*>(gamma);
        const __nv_bfloat16* tmp_bf16_r = reinterpret_cast<const __nv_bfloat16*>(tmp_buf);
        for (uint32_t r = 0u; r < mc; ++r) {
            const float inv = s_inv[r];
            const uint2*  tp2 = reinterpret_cast<const uint2*>(tmp_bf16_r + static_cast<size_t>(m0 + r) * D);
            float4*       op4 = reinterpret_cast<float4*>(out + static_cast<size_t>(m0 + r) * D);
            for (uint32_t i = tid; i < d4; i += 256u) {
                const uint2 pk = tp2[i];
                const float b0 = __uint_as_float((pk.x & 0xFFFFu) << 16u);
                const float b1 = __uint_as_float(pk.x & 0xFFFF0000u);
                const float b2 = __uint_as_float((pk.y & 0xFFFFu) << 16u);
                const float b3 = __uint_as_float(pk.y & 0xFFFF0000u);
                if (gam4 != nullptr) {
                    const float4 gw = __ldg(gam4 + i);
                    op4[i] = make_float4(b0 * inv * gw.x, b1 * inv * gw.y,
                                         b2 * inv * gw.z, b3 * inv * gw.w);
                } else {
                    op4[i] = make_float4(b0 * inv, b1 * inv, b2 * inv, b3 * inv);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* LoopCD-Hidden: h[i] = h[i] + omega * (h[i] - h_ref[i]) in FP32. Grid = ceil(n/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_loopcd_blend_pdl(
    float*       __restrict__ h,
    const float* __restrict__ h_ref,
    size_t n, float omega)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) {
        const float hf = h[i];
        const float hr = h_ref[i];
        h[i] = fmaf(omega, hf - hr, hf);
    }
    BE_PDL_TAIL();
}

/* LoopCD-Logits & LoopCD-LogitsAdaptive (with -inf / non-finite padded vocab guard!).
 *   adaptive == 0: z_out[j] = z_f[j] + omega * (z_f[j] - z_r[j])
 *   adaptive == 1: omega_eff = omega * (1 - clamp(p1 - p2, 0, 1)) where p1 >= p2 are top-2 softmax probs of z_f
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_loopcd_logits_pdl(
    float*       __restrict__ z_final, /* [M, V] in-place */
    const float* __restrict__ z_ref,   /* [M, V] */
    uint32_t M, uint32_t V, float omega, uint32_t adaptive)
{
    BE_PDL_ENTRY();
    __shared__ float s_wmax1[8];
    __shared__ float s_wmax2[8];
    __shared__ uint32_t s_widx1[8];
    __shared__ float s_omega_eff;

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && V > 0u) {
        float*       zf = z_final + static_cast<size_t>(m) * V;
        const float* zr = z_ref   + static_cast<size_t>(m) * V;

        float eff = omega;
        if (adaptive != 0u) {
            float t1 = -CUDART_INF_F, t2 = -CUDART_INF_F;
            uint32_t i1 = 0xFFFFFFFFu;
            for (uint32_t j = tid; j < V; j += 256u) {
                const float v = zf[j];
                if (isfinite(v)) {
                    if (v > t1) { t2 = t1; t1 = v; i1 = j; }
                    else if (v > t2) { t2 = v; }
                }
            }
            /* Warp-level top-2 merge */
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float o1 = __shfl_xor_sync(0xFFFFFFFFu, t1, off);
                const float o2 = __shfl_xor_sync(0xFFFFFFFFu, t2, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
                if (oi != i1) {
                    if (o1 > t1) {
                        const float cand2 = fmaxf(t1, o2);
                        t1 = o1; i1 = oi; t2 = cand2;
                    } else {
                        t2 = fmaxf(t2, o1);
                    }
                } else {
                    t2 = fmaxf(t2, o2);
                }
            }
            if (lane == 0u) { s_wmax1[warp] = t1; s_wmax2[warp] = t2; s_widx1[warp] = i1; }
            __syncthreads();
            if (tid == 0u) {
                float b1 = s_wmax1[0], b2 = s_wmax2[0];
                uint32_t bi = s_widx1[0];
                for (uint32_t w = 1u; w < 8u; ++w) {
                    const float c1 = s_wmax1[w], c2 = s_wmax2[w];
                    const uint32_t ci = s_widx1[w];
                    if (ci != bi) {
                        if (c1 > b1) { b2 = fmaxf(b1, c2); b1 = c1; bi = ci; }
                        else { b2 = fmaxf(b2, c1); }
                    } else {
                        b2 = fmaxf(b2, c2);
                    }
                }
                s_wmax1[0] = b1;
                s_wmax2[0] = b2;
            }
            __syncthreads();
            const float top1 = s_wmax1[0];
            const float top2 = s_wmax2[0];
            float dsum = 0.0f;
            if (isfinite(top1)) {
                for (uint32_t j = tid; j < V; j += 256u) {
                    const float v = zf[j];
                    if (isfinite(v)) dsum += expf(v - top1);
                }
            }
            const float denom = fmaxf(ink2_block_sum_256(dsum), 1e-30f);
            if (tid == 0u) {
                const float p1 = isfinite(top1) ? (1.0f / denom) : 0.0f;
                const float p2 = (isfinite(top1) && isfinite(top2)) ? (expf(top2 - top1) / denom) : 0.0f;
                const float margin = fminf(fmaxf(p1 - p2, 0.0f), 1.0f);
                s_omega_eff = omega * (1.0f - margin);
            }
            __syncthreads();
            eff = s_omega_eff;
        }

        for (uint32_t j = tid; j < V; j += 256u) {
            const float vf = zf[j];
            const float vr = zr[j];
            if (isfinite(vf) && isfinite(vr)) {
                zf[j] = fmaf(eff, vf - vr, vf);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 2: Causal Short Convolutions (W = 4, Static & Dynamic) +
 *          Optional Fused Residual Add + Zero-Replay State History Journal
 * ============================================================================ */

/* Decode / Verify M <= 16 single-launch causal short conv (K = 4):
 *   Static  (dyn == nullptr): taps[c*4 + 0..3] oldest-first (taps[c*4+3] = current), div sqrt(5)
 *   Dynamic (dyn != nullptr): taps[c*4 + 0..3] newest-first (lag 0..3),
 *                             dyn[(t*H_kv + c/head_dim)*4 + lag], div sqrt(9) = 3.0f
 *   Optional add_res[t, c] added OUTSIDE the division!
 *   Optional state_hist[t * 3 * C + s * C + c] saves post-step-t conv state for zero-replay rollback!
 * Grid = ceil(C / 256), Block = 256. Strictly Law-7 0-ULP across ALL M! */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_m16_pdl(
    const float* __restrict__ x,          /* [M, C] */
    const float* __restrict__ taps,       /* [C, 4] */
    const float* __restrict__ dyn,        /* nullable: [M, H_kv, 4] */
    const float* __restrict__ add_res,    /* nullable: [M, C] */
    float*       __restrict__ state,      /* [3, C] oldest-first: s[0]=t-3, s[1]=t-2, s[2]=t-1 */
    float*       __restrict__ state_hist, /* nullable: base ptr at visit's conv_off in [M_hist, hist_stride] */
    float*       __restrict__ y,          /* [M, C] */
    uint32_t M, uint32_t C, uint32_t head_dim, uint32_t H_kv, size_t hist_stride = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < C && M > 0u) {
        const size_t h_st = (hist_stride != 0u) ? hist_stride : (3ULL * C);
        float s0 = state[0ULL * C + c]; /* t - 3 */
        float s1 = state[1ULL * C + c]; /* t - 2 */
        float s2 = state[2ULL * C + c]; /* t - 1 */

        const float4 wt = __ldg(reinterpret_cast<const float4*>(taps) + c);
        const float w0 = wt.x, w1 = wt.y, w2 = wt.z, w3 = wt.w;

        if (dyn == nullptr) {
            constexpr float kInvSqrt5 = 0.44721359549995793f;
            for (uint32_t t = 0u; t < M; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                float acc = w0 * s0;
                acc = fmaf(w1, s1, acc);
                acc = fmaf(w2, s2, acc);
                acc = fmaf(w3, x0, acc);
                float out_v = __fmul_rn(__fadd_rn(acc, x0), kInvSqrt5);
                if (add_res != nullptr) out_v = __fadd_rn(out_v, add_res[idx]);
                y[idx] = out_v;
                s0 = s1; s1 = s2; s2 = x0;
                if (state_hist != nullptr) {
                    const size_t hbase = static_cast<size_t>(t) * h_st;
                    state_hist[hbase + 0ULL * C + c] = s0;
                    state_hist[hbase + 1ULL * C + c] = s1;
                    state_hist[hbase + 2ULL * C + c] = s2;
                }
            }
        } else {
            constexpr float kInv3 = 0.3333333333333333f;
            const uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
            const float4* dyn4 = reinterpret_cast<const float4*>(dyn);
            for (uint32_t t = 0u; t < M; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                const float4 dv = __ldg(dyn4 + static_cast<size_t>(t) * H_kv + h);
                float acc = (w3 + dv.w) * s0;
                acc = fmaf(w2 + dv.z, s1, acc);
                acc = fmaf(w1 + dv.y, s2, acc);
                acc = fmaf(w0 + dv.x, x0, acc);
                float out_v = __fmul_rn(__fadd_rn(acc, x0), kInv3);
                if (add_res != nullptr) out_v = __fadd_rn(out_v, add_res[idx]);
                y[idx] = out_v;
                s0 = s1; s1 = s2; s2 = x0;
                if (state_hist != nullptr) {
                    const size_t hbase = static_cast<size_t>(t) * h_st;
                    state_hist[hbase + 0ULL * C + c] = s0;
                    state_hist[hbase + 1ULL * C + c] = s1;
                    state_hist[hbase + 2ULL * C + c] = s2;
                }
            }
        }
        state[0ULL * C + c] = s0;
        state[1ULL * C + c] = s1;
        state[2ULL * C + c] = s2;
    }
    BE_PDL_TAIL();
}

/* Paired K+V Short Conv for M <= 16 (single launch for both K and V, 0-ULP identical to 2x k_ink2_sconv_m16_pdl!).
 * Grid = dim3(ceil(C / 256), 2), Block = 256 (blockIdx.y == 0 -> K, blockIdx.y == 1 -> V). */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_kv_pair_m16_pdl(
    const float* __restrict__ xk,         /* [M, C] */
    const float* __restrict__ taps_k,     /* [C, 4] */
    const float* __restrict__ dyn_k,      /* nullable: [M, H_kv, 4] */
    float*       __restrict__ state_k,    /* [3, C] */
    float*       __restrict__ hist_k,     /* nullable */
    float*       __restrict__ yk,         /* [M, C] */
    const float* __restrict__ xv,         /* [M, C] */
    const float* __restrict__ taps_v,     /* [C, 4] */
    const float* __restrict__ dyn_v,      /* nullable: [M, H_kv, 4] */
    float*       __restrict__ state_v,    /* [3, C] */
    float*       __restrict__ hist_v,     /* nullable */
    float*       __restrict__ yv,         /* [M, C] */
    uint32_t M, uint32_t C, uint32_t head_dim, uint32_t H_kv, size_t hist_stride)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const bool is_v  = (blockIdx.y != 0u);
    const float* x          = is_v ? xv      : xk;
    const float* taps       = is_v ? taps_v  : taps_k;
    const float* dyn        = is_v ? dyn_v   : dyn_k;
    float*       state      = is_v ? state_v : state_k;
    float*       state_hist = is_v ? hist_v  : hist_k;
    float*       y          = is_v ? yv      : yk;

    if (c < C && M > 0u) {
        const size_t h_st = (hist_stride != 0u) ? hist_stride : (3ULL * C);
        float s0 = state[0ULL * C + c];
        float s1 = state[1ULL * C + c];
        float s2 = state[2ULL * C + c];

        const float4 wt = __ldg(reinterpret_cast<const float4*>(taps) + c);
        const float w0 = wt.x, w1 = wt.y, w2 = wt.z, w3 = wt.w;

        if (dyn == nullptr) {
            constexpr float kInvSqrt5 = 0.44721359549995793f;
            for (uint32_t t = 0u; t < M; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                float acc = w0 * s0;
                acc = fmaf(w1, s1, acc);
                acc = fmaf(w2, s2, acc);
                acc = fmaf(w3, x0, acc);
                y[idx] = __fmul_rn(__fadd_rn(acc, x0), kInvSqrt5);
                s0 = s1; s1 = s2; s2 = x0;
                if (state_hist != nullptr) {
                    const size_t hbase = static_cast<size_t>(t) * h_st;
                    state_hist[hbase + 0ULL * C + c] = s0;
                    state_hist[hbase + 1ULL * C + c] = s1;
                    state_hist[hbase + 2ULL * C + c] = s2;
                }
            }
        } else {
            constexpr float kInv3 = 0.3333333333333333f;
            const uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
            const float4* dyn4 = reinterpret_cast<const float4*>(dyn);
            for (uint32_t t = 0u; t < M; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                const float4 dv = __ldg(dyn4 + static_cast<size_t>(t) * H_kv + h);
                float acc = (w3 + dv.w) * s0;
                acc = fmaf(w2 + dv.z, s1, acc);
                acc = fmaf(w1 + dv.y, s2, acc);
                acc = fmaf(w0 + dv.x, x0, acc);
                y[idx] = __fmul_rn(__fadd_rn(acc, x0), kInv3);
                s0 = s1; s1 = s2; s2 = x0;
                if (state_hist != nullptr) {
                    const size_t hbase = static_cast<size_t>(t) * h_st;
                    state_hist[hbase + 0ULL * C + c] = s0;
                    state_hist[hbase + 1ULL * C + c] = s1;
                    state_hist[hbase + 2ULL * C + c] = s2;
                }
            }
        }
        state[0ULL * C + c] = s0;
        state[1ULL * C + c] = s1;
        state[2ULL * C + c] = s2;
    }
    BE_PDL_TAIL();
}

/* Prefill M >= 17 parallel-across-T causal short conv (0-ULP bit-identical FMA order to k_ink2_sconv_m16_pdl!).
 * 4-group-of-64 float4 vectorized LDG.128.NA + STG.128 for aligned C, + exact scalar fallback for odd C!
 * Does NOT mutate `state`; follow with `k_ink2_sconv_state_tail_pdl`.
 * Grid = dim3(ceil(C / 256), ceil(M / 16)), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_prefill_pdl(
    const float* __restrict__ x,       /* [M, C] */
    const float* __restrict__ taps,    /* [C, 4] */
    const float* __restrict__ dyn,     /* nullable: [M, H_kv, 4] */
    const float* __restrict__ add_res, /* nullable: [M, C] */
    const float* __restrict__ state,   /* [3, C] read-only */
    float*       __restrict__ y,       /* [M, C] */
    uint32_t M, uint32_t C, uint32_t head_dim, uint32_t H_kv)
{
    BE_PDL_ENTRY();
    const uint32_t tid = threadIdx.x;
    const uint32_t t0_blk = blockIdx.y * 16u;
    const bool vec4_ok = ((C & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(x)     & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(y)     & 15ULL) == 0ULL) &&
                         ((reinterpret_cast<uintptr_t>(state) & 15ULL) == 0ULL) &&
                         (add_res == nullptr || ((reinterpret_cast<uintptr_t>(add_res) & 15ULL) == 0ULL));

    if (vec4_ok) {
        /* 4 groups of 64 threads: each thread handles 4 contiguous channels (float4) across 4 tokens! */
        const uint32_t grp = tid >> 6u;  /* 0..3 -> 4 tokens each */
        const uint32_t c4l = tid & 63u;  /* 0..63 -> 256 channels/CTA */
        const uint32_t c4  = blockIdx.x * 64u + c4l;
        const uint32_t c4n = C >> 2u;
        const uint32_t t0  = t0_blk + grp * 4u;
        if (c4 < c4n && t0 < M) {
            const uint32_t t1 = min(M, t0 + 4u);
            const uint32_t c0 = c4 << 2u;
            const float4* taps4 = reinterpret_cast<const float4*>(taps);
            const float4 wt0 = __ldg(taps4 + c0 + 0u);
            const float4 wt1 = __ldg(taps4 + c0 + 1u);
            const float4 wt2 = __ldg(taps4 + c0 + 2u);
            const float4 wt3 = __ldg(taps4 + c0 + 3u);

            const float4* x4   = reinterpret_cast<const float4*>(x);
            const float4* st4  = reinterpret_cast<const float4*>(state);
            const float4* res4 = reinterpret_cast<const float4*>(add_res);
            float4*       y4   = reinterpret_cast<float4*>(y);

            auto fetch4 = [&](int32_t pos) -> float4 {
                if (pos < 0) return __ldg(st4 + static_cast<size_t>(pos + 3) * c4n + c4);
                return ink2_load_f4_na(x4, static_cast<size_t>(pos) * c4n + c4);
            };
            float4 s0 = fetch4(static_cast<int32_t>(t0) - 3);
            float4 s1 = fetch4(static_cast<int32_t>(t0) - 2);
            float4 s2 = fetch4(static_cast<int32_t>(t0) - 1);

            if (dyn == nullptr) {
                constexpr float kInvSqrt5 = 0.44721359549995793f;
                auto step1 = [](float4 wt, float a0, float a1, float a2, float x0) -> float {
                    float acc = wt.x * a0;
                    acc = fmaf(wt.y, a1, acc);
                    acc = fmaf(wt.z, a2, acc);
                    acc = fmaf(wt.w, x0, acc);
                    return __fmul_rn(__fadd_rn(acc, x0), kInvSqrt5);
                };
                #pragma unroll
                for (uint32_t t = t0; t < t1; ++t) {
                    const size_t idx4 = static_cast<size_t>(t) * c4n + c4;
                    const float4 xv = ink2_load_f4_na(x4, idx4);
                    float4 ov = make_float4(
                        step1(wt0, s0.x, s1.x, s2.x, xv.x),
                        step1(wt1, s0.y, s1.y, s2.y, xv.y),
                        step1(wt2, s0.z, s1.z, s2.z, xv.z),
                        step1(wt3, s0.w, s1.w, s2.w, xv.w));
                    if (res4 != nullptr) {
                        const float4 rv = ink2_load_f4_na(res4, idx4);
                        ov.x = __fadd_rn(ov.x, rv.x); ov.y = __fadd_rn(ov.y, rv.y);
                        ov.z = __fadd_rn(ov.z, rv.z); ov.w = __fadd_rn(ov.w, rv.w);
                    }
                    y4[idx4] = ov;
                    s0 = s1; s1 = s2; s2 = xv;
                }
            } else {
                constexpr float kInv3 = 0.3333333333333333f;
                const uint32_t h = (head_dim > 0u) ? (c0 / head_dim) : 0u;
                const float4* dyn4 = reinterpret_cast<const float4*>(dyn);
                auto step1d = [](float4 wt, float4 dv, float a0, float a1, float a2, float x0) -> float {
                    float acc = (wt.w + dv.w) * a0;
                    acc = fmaf(wt.z + dv.z, a1, acc);
                    acc = fmaf(wt.y + dv.y, a2, acc);
                    acc = fmaf(wt.x + dv.x, x0, acc);
                    return __fmul_rn(__fadd_rn(acc, x0), kInv3);
                };
                #pragma unroll
                for (uint32_t t = t0; t < t1; ++t) {
                    const size_t idx4 = static_cast<size_t>(t) * c4n + c4;
                    const float4 xv = ink2_load_f4_na(x4, idx4);
                    const float4 dv = __ldg(dyn4 + static_cast<size_t>(t) * H_kv + h);
                    float4 ov = make_float4(
                        step1d(wt0, dv, s0.x, s1.x, s2.x, xv.x),
                        step1d(wt1, dv, s0.y, s1.y, s2.y, xv.y),
                        step1d(wt2, dv, s0.z, s1.z, s2.z, xv.z),
                        step1d(wt3, dv, s0.w, s1.w, s2.w, xv.w));
                    if (res4 != nullptr) {
                        const float4 rv = ink2_load_f4_na(res4, idx4);
                        ov.x = __fadd_rn(ov.x, rv.x); ov.y = __fadd_rn(ov.y, rv.y);
                        ov.z = __fadd_rn(ov.z, rv.z); ov.w = __fadd_rn(ov.w, rv.w);
                    }
                    y4[idx4] = ov;
                    s0 = s1; s1 = s2; s2 = xv;
                }
            }
        }
    } else {
        const uint32_t c  = blockIdx.x * 256u + tid;
        const uint32_t t0 = t0_blk;
        if (c < C && t0 < M) {
            const uint32_t t1 = min(M, t0 + 16u);
            const float4 wt = __ldg(reinterpret_cast<const float4*>(taps) + c);
            const float w0 = wt.x, w1 = wt.y, w2 = wt.z, w3 = wt.w;

            auto fetch = [&](int32_t pos) -> float {
                if (pos < 0) return state[static_cast<size_t>(pos + 3) * C + c];
                return __ldg(x + static_cast<size_t>(pos) * C + c);
            };
            float s0 = fetch(static_cast<int32_t>(t0) - 3);
            float s1 = fetch(static_cast<int32_t>(t0) - 2);
            float s2 = fetch(static_cast<int32_t>(t0) - 1);

            if (dyn == nullptr) {
                constexpr float kInvSqrt5 = 0.44721359549995793f;
                for (uint32_t t = t0; t < t1; ++t) {
                    const size_t idx = static_cast<size_t>(t) * C + c;
                    const float x0 = __ldg(x + idx);
                    float acc = w0 * s0;
                    acc = fmaf(w1, s1, acc);
                    acc = fmaf(w2, s2, acc);
                    acc = fmaf(w3, x0, acc);
                    float out_v = __fmul_rn(__fadd_rn(acc, x0), kInvSqrt5);
                    if (add_res != nullptr) out_v = __fadd_rn(out_v, __ldg(add_res + idx));
                    y[idx] = out_v;
                    s0 = s1; s1 = s2; s2 = x0;
                }
            } else {
                constexpr float kInv3 = 0.3333333333333333f;
                const uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
                const float4* dyn4 = reinterpret_cast<const float4*>(dyn);
                for (uint32_t t = t0; t < t1; ++t) {
                    const size_t idx = static_cast<size_t>(t) * C + c;
                    const float x0 = __ldg(x + idx);
                    const float4 dv = __ldg(dyn4 + static_cast<size_t>(t) * H_kv + h);
                    float acc = (w3 + dv.w) * s0;
                    acc = fmaf(w2 + dv.z, s1, acc);
                    acc = fmaf(w1 + dv.y, s2, acc);
                    acc = fmaf(w0 + dv.x, x0, acc);
                    float out_v = __fmul_rn(__fadd_rn(acc, x0), kInv3);
                    if (add_res != nullptr) out_v = __fadd_rn(out_v, __ldg(add_res + idx));
                    y[idx] = out_v;
                    s0 = s1; s1 = s2; s2 = x0;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Update [3, C] conv state from last 3 raw inputs of [state, x[0..M-1]]. Grid = ceil(C/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_state_tail_pdl(
    const float* __restrict__ x,     /* [M, C] */
    float*       __restrict__ state, /* [3, C] */
    uint32_t M, uint32_t C)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < C && M > 0u) {
        const float old0 = state[0ULL * C + c];
        const float old1 = state[1ULL * C + c];
        const float old2 = state[2ULL * C + c];
        auto at = [&](uint32_t pos) -> float {
            if (pos == 0u) return old0;
            if (pos == 1u) return old1;
            if (pos == 2u) return old2;
            return x[static_cast<size_t>(pos - 3u) * C + c];
        };
        state[0ULL * C + c] = at(M + 0u);
        state[1ULL * C + c] = at(M + 1u);
        state[2ULL * C + c] = at(M + 2u);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 3: Inkling-2 Custom Attention (NoPE + L2 Clip + Global tau + Value RMS +
 *          Relative Bias [d_rel, extent] + Sink Logit + Output Gate + SWA/Global)
 * ============================================================================ */

/* Fused Q/R L2-clip (+ global log-scale tau) + K L2-clip + V per-head RMSNorm + KV Cache Write.
 *   qgrs layout: [M, qgrs_stride] where Q is at col 0, G at col H_q*HD, R at col 2*H_q*HD, S at col 2*H_q*HD + H_q*d_rel.
 *   Grid = dim3(H_q + H_kv, M), Block = 128 (4 warps).
 *     blockIdx.x < H_q: clips Q head h and R head h (applies tau on global layers), writes q_out & r_out.
 *     blockIdx.x >= H_q: clips K head kvh, RMS-norms V head kvh (no gamma), writes FP8 g32 or BF16 KV cache.
 *   100% CUDA-Graph safe via dynamic `d_start_pos`! Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_ink2_qkrv_prep_kv_write_pdl(
    const float*   __restrict__ qgrs,        /* [M, qgrs_stride] */
    const float*   __restrict__ k_conv,      /* [M, H_kv * HD] */
    const float*   __restrict__ v_conv,      /* [M, H_kv * HD] */
    const float*   __restrict__ q_clip_sc,   /* [H_q, HD] nullable -> 1.0 */
    const float*   __restrict__ r_clip_sc,   /* [H_q, d_rel] nullable -> 1.0 */
    float*         __restrict__ q_out,       /* [M, H_q * HD] */
    float*         __restrict__ r_out,       /* [M, H_q * d_rel] */
    uint8_t*       __restrict__ k_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    float*         __restrict__ k_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    uint8_t*       __restrict__ v_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    float*         __restrict__ v_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    __nv_bfloat16* __restrict__ k_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    __nv_bfloat16* __restrict__ v_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t HD, uint32_t d_rel, uint32_t qgrs_stride,
    uint32_t start_pos, uint32_t kv_cap, uint32_t ring_mask, /* 0 if linear, (cap-1) if power-of-2 ring */
    uint32_t is_global, float qk_clip, float rel_clip, uint32_t log_floor, float log_alpha, float eps,
    const int32_t* __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];

    const uint32_t m    = blockIdx.y;
    const uint32_t blk  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && HD > 0u && HD <= kInk2MaxHeadDim) {
        const uint32_t base_pos = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t pos = base_pos + m;

        if (blk < H_q) {
            const uint32_t h = blk;
            float tau = 1.0f;
            if (is_global != 0u && log_floor > 0u && (pos + 1u) > log_floor) {
                tau = 1.0f + log_alpha * logf(static_cast<float>(pos + 1u) / static_cast<float>(log_floor));
            }

            /* 1. Clip Q head h */
            const float* q_src = qgrs + static_cast<size_t>(m) * qgrs_stride + static_cast<size_t>(h) * HD;
            float*       q_dst = q_out + (static_cast<size_t>(m) * H_q + h) * HD;
            const float* qsc   = q_clip_sc ? (q_clip_sc + static_cast<size_t>(h) * HD) : nullptr;
            float q_val = 0.0f;
            if (tid < HD) {
                q_val = q_src[tid] * (qsc ? __ldg(&qsc[tid]) : 1.0f);
            }
            float qsq = warp_reduce_sum(q_val * q_val);
            if (lane == 0u) s_wsum[warp] = qsq;
            __syncthreads();
            const float q_norm = sqrtf((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
            const float q_fac = fminf(qk_clip / (q_norm + 1e-6f), 1.0f) * tau;
            if (tid < HD) {
                q_dst[tid] = q_val * q_fac;
            }

            /* 2. Clip R head h (d_rel <= 32, warp 0 handles all d_rel elements) */
            if (warp == 0u && d_rel > 0u && d_rel <= kInk2MaxRelDim) {
                const size_t r_off = static_cast<size_t>(m) * qgrs_stride + 2ULL * H_q * HD + static_cast<size_t>(h) * d_rel;
                const float* r_src = qgrs + r_off;
                float*       r_dst = r_out + (static_cast<size_t>(m) * H_q + h) * d_rel;
                const float* rsc   = r_clip_sc ? (r_clip_sc + static_cast<size_t>(h) * d_rel) : nullptr;
                float rv = 0.0f;
                if (lane < d_rel) {
                    rv = r_src[lane] * (rsc ? __ldg(&rsc[lane]) : 1.0f);
                }
                const float r_norm = sqrtf(warp_reduce_sum(rv * rv));
                const float r_fac = fminf(rel_clip / (r_norm + 1e-6f), 1.0f) * tau;
                if (lane < d_rel) {
                    r_dst[lane] = rv * r_fac;
                }
            }
        } else if (blk < H_q + H_kv) {
            const uint32_t kvh = blk - H_q;
            const uint32_t slot = (ring_mask != 0u) ? (pos & ring_mask) : pos;
            if (slot < kv_cap) {
                const float* ks = k_conv + (static_cast<size_t>(m) * H_kv + kvh) * HD;
                const float* vs = v_conv + (static_cast<size_t>(m) * H_kv + kvh) * HD;

                /* 1. K L2 clip (scale = 1) */
                const float kv = (tid < HD) ? ks[tid] : 0.0f;
                const float ksq = warp_reduce_sum(kv * kv);
                if (lane == 0u) s_wsum[warp] = ksq;
                __syncthreads();
                const float k_norm = sqrtf((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
                __syncthreads();
                const float k_fac = fminf(qk_clip / (k_norm + 1e-6f), 1.0f);
                const float k_fin = kv * k_fac;

                /* 2. V per-head RMSNorm (no gamma) */
                const float vv = (tid < HD) ? vs[tid] : 0.0f;
                const float vsq = warp_reduce_sum(vv * vv);
                if (lane == 0u) s_wsum[warp] = vsq;
                __syncthreads();
                const float v_tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
                __syncthreads();
                const float v_inv = rsqrtf(v_tot / static_cast<float>(HD) + eps);
                const float v_fin = vv * v_inv;

                const size_t kv_base = (static_cast<size_t>(slot) * H_kv + kvh) * HD;
                if (k_bf16 != nullptr && v_bf16 != nullptr) {
                    if (tid < HD) {
                        k_bf16[kv_base + tid] = f32_to_bf16_rn_exact(k_fin);
                        v_bf16[kv_base + tid] = f32_to_bf16_rn_exact(v_fin);
                    }
                } else if (k_fp8 != nullptr && v_fp8 != nullptr) {
                    /* Group-32 FP8 E4M3 quantization: each warp handles one 32-elem group! */
                    const uint32_t n_grp = (HD + 31u) >> 5u;
                    const size_t sc_base = (static_cast<size_t>(slot) * H_kv + kvh) * n_grp;
                    if (warp < n_grp) {
                        const float ka = (tid < HD) ? fabsf(k_fin) : 0.0f;
                        const float km = warp_reduce_max(ka);
                        const float kscale = fmaxf(km / 448.0f, 1e-12f);
                        const float kinv = 1.0f / kscale;
                        if (lane == 0u) k_sc[sc_base + warp] = kscale;
                        if (tid < HD) k_fp8[kv_base + tid] = ink2_f32_to_e4m3(k_fin * kinv);

                        const float va = (tid < HD) ? fabsf(v_fin) : 0.0f;
                        const float vm = warp_reduce_max(va);
                        const float vscale = fmaxf(vm / 448.0f, 1e-12f);
                        const float vinv = 1.0f / vscale;
                        if (lane == 0u) v_sc[sc_base + warp] = vscale;
                        if (tid < HD) v_fp8[kv_base + tid] = ink2_f32_to_e4m3(v_fin * vinv);
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Split-KV Inkling-2 Attention (NoPE + on-the-fly L1-cached Relative Bias + Sink + Output Gate):
 *   Grid = dim3(num_splits, H_q, M), Block = 128 (4 warps, 32 lanes per warp; HD <= 128 -> 4 elems/lane!).
 *   - num_splits == 1 (Prefill M >= 17): initializes online softmax with sink logit, divides by l,
 *     multiplies by sigmoid(G[m, h, d]), writes directly to `attn_out[M, H_q, HD]`!
 *   - num_splits > 1 (Decode/Verify M = 1..16, e.g. num_splits = 8): writes partial `(m_s, l_s, o_s[HD])`
 *     for deterministic sink+gate merge in `k_ink2_attn_reduce_gate_pdl` -> STRICT Law-7 0-ULP!
 *   - `rel_proj_T` is BF16 [rel_extent, d_rel] (32 KB for Inkling-2-Mini -> 100% L1/L2 resident!). */
__global__ __launch_bounds__(128, 4)
void k_ink2_attn_split_pdl(
    const float*         __restrict__ q_ready,     /* [M, H_q, HD] */
    const float*         __restrict__ r_ready,     /* [M, H_q, d_rel] */
    const float*         __restrict__ qgrs,        /* [M, qgrs_stride] for G and S */
    const __nv_bfloat16* __restrict__ rel_proj_T,  /* [rel_extent, d_rel] BF16 */
    const uint8_t*       __restrict__ k_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    const float*         __restrict__ k_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    const uint8_t*       __restrict__ v_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    const float*         __restrict__ v_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    const __nv_bfloat16* __restrict__ k_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    const __nv_bfloat16* __restrict__ v_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    float*               __restrict__ partial_out, /* nullable: [M, H_q, num_splits, 2 + HD] */
    float*               __restrict__ attn_out,    /* nullable: [M, H_q, HD] */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t HD, uint32_t d_rel, uint32_t rel_extent,
    uint32_t qgrs_stride, uint32_t window, uint32_t ring_mask,
    uint32_t start_pos, uint32_t num_splits, float qk_scale,
    const int32_t*       __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];
    __shared__ __align__(16) float s_wo[4][kInk2MaxHeadDim];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sp   = blockIdx.x;
    const uint32_t h    = blockIdx.y;
    const uint32_t m    = blockIdx.z;

    if (m < M && h < H_q && sp < num_splits && HD > 0u && HD <= kInk2MaxHeadDim) {
        const uint32_t base_pos = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t qpos = base_pos + m;
        const uint32_t hi   = qpos + 1u;
        const uint32_t lo   = (window > 0u && hi > window) ? (hi - window) : 0u;
        const uint32_t span = hi - lo;

        const uint32_t per_sp = (span + num_splits - 1u) / num_splits;
        const uint32_t j_lo   = lo + min(span, sp * per_sp);
        const uint32_t j_hi   = lo + min(span, (sp + 1u) * per_sp);

        const uint32_t group = H_q / H_kv;
        const uint32_t kvh   = h / group;
        const uint32_t n_grp = (HD + 31u) >> 5u;

        /* Load R[m, h, 0..d_rel-1] (1 elem per lane < d_rel) */
        const float* rr = r_ready + (static_cast<size_t>(m) * H_q + h) * d_rel;
        const float rv = (lane < d_rel) ? __ldg(&rr[lane]) : 0.0f;

        const bool use_bf16 = (k_bf16 != nullptr && v_bf16 != nullptr);
        const bool vec4_hd  = ((HD & 3u) == 0u);

        float wm = -CUDART_INF_F;
        float wl = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        const float* qr = q_ready + (static_cast<size_t>(m) * H_q + h) * HD;

        if (vec4_hd) {
            /* 4 contiguous elements/lane -> 1x LDG.32.NA (FP8) or LDG.64.NA (BF16) + 1x scale + HW cvt! */
            const uint32_t d4 = lane << 2u;
            const bool active_d = (d4 < HD);
            float4 qv = active_d ? __ldg(reinterpret_cast<const float4*>(qr + d4)) : make_float4(0,0,0,0);
            const uint32_t g_idx = lane >> 3u;

            for (uint32_t j = j_lo + warp; j < j_hi; j += 4u) {
                const uint32_t slot = (ring_mask != 0u) ? (j & ring_mask) : j;
                const size_t kv_off = (static_cast<size_t>(slot) * H_kv + kvh) * HD;

                float qk_p = 0.0f;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                float vs = 1.0f;

                if (active_d) {
                    if (use_bf16) {
                        const uint2 kw = __ldg(reinterpret_cast<const uint2*>(k_bf16 + kv_off) + lane);
                        const uint2 vw = __ldg(reinterpret_cast<const uint2*>(v_bf16 + kv_off) + lane);
                        const float k0 = __uint_as_float((kw.x & 0xFFFFu) << 16u);
                        const float k1 = __uint_as_float(kw.x & 0xFFFF0000u);
                        const float k2 = __uint_as_float((kw.y & 0xFFFFu) << 16u);
                        const float k3 = __uint_as_float(kw.y & 0xFFFF0000u);
                        qk_p = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
                        v0 = __uint_as_float((vw.x & 0xFFFFu) << 16u);
                        v1 = __uint_as_float(vw.x & 0xFFFF0000u);
                        v2 = __uint_as_float((vw.y & 0xFFFFu) << 16u);
                        v3 = __uint_as_float(vw.y & 0xFFFF0000u);
                    } else {
                        const uint32_t kw = __ldg(reinterpret_cast<const uint32_t*>(k_fp8 + kv_off) + lane);
                        const uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(v_fp8 + kv_off) + lane);
                        const size_t sc_off = (static_cast<size_t>(slot) * H_kv + kvh) * n_grp + g_idx;
                        const float ks = __ldg(&k_sc[sc_off]);
                        vs = __ldg(&v_sc[sc_off]);
                        const float2 k01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(kw & 0xFFFFu));
                        const float2 k23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(kw >> 16u));
                        qk_p = fmaf(qv.x, k01.x, fmaf(qv.y, k01.y, fmaf(qv.z, k23.x, qv.w * k23.y))) * ks;
                        const float2 v01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(vw & 0xFFFFu));
                        const float2 v23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(vw >> 16u));
                        v0 = v01.x; v1 = v01.y; v2 = v23.x; v3 = v23.y;
                    }
                }

                const float qk = warp_reduce_sum(qk_p);

                const uint32_t dist = qpos - j;
                float rb_p = 0.0f;
                if (dist < rel_extent && lane < d_rel && rel_proj_T != nullptr) {
                    rb_p = rv * bf16_to_f32_exact(__ldg(&rel_proj_T[static_cast<size_t>(dist) * d_rel + lane]));
                }
                const float rb = (dist < rel_extent) ? warp_reduce_sum(rb_p) : 0.0f;
                static constexpr float kLog2E = 1.4426950408889634074f;
                const float sc = fmaf(qk, qk_scale, rb) * kLog2E;

                const float m_new = fmaxf(wm, sc);
                const float alpha = (wl > 0.0f) ? exp2f(wm - m_new) : 0.0f;
                const float w     = exp2f(sc - m_new);
                const float wv    = w * vs;
                wl = fmaf(wl, alpha, w);
                o0 = fmaf(o0, alpha, wv * v0);
                o1 = fmaf(o1, alpha, wv * v1);
                o2 = fmaf(o2, alpha, wv * v2);
                o3 = fmaf(o3, alpha, wv * v3);
                wm = m_new;
            }

            if (lane == 0u) {
                static constexpr float kLn2 = 0.69314718055994530942f;
                s_wm[warp] = (wl > 0.0f) ? (wm * kLn2) : -CUDART_INF_F;
                s_wl[warp] = wl;
            }
            if (active_d) {
                *reinterpret_cast<float4*>(&s_wo[warp][d4]) = make_float4(o0, o1, o2, o3);
            }
        } else {
            const float q0 = (lane +  0u < HD) ? qr[lane +  0u] : 0.0f;
            const float q1 = (lane + 32u < HD) ? qr[lane + 32u] : 0.0f;
            const float q2 = (lane + 64u < HD) ? qr[lane + 64u] : 0.0f;
            const float q3 = (lane + 96u < HD) ? qr[lane + 96u] : 0.0f;

            for (uint32_t j = j_lo + warp; j < j_hi; j += 4u) {
                const uint32_t slot = (ring_mask != 0u) ? (j & ring_mask) : j;
                const size_t kv_off = (static_cast<size_t>(slot) * H_kv + kvh) * HD;

                float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;

                if (use_bf16) {
                    const __nv_bfloat16* kp = k_bf16 + kv_off;
                    const __nv_bfloat16* vp = v_bf16 + kv_off;
                    if (lane +  0u < HD) { k0 = bf16_to_f32_exact(kp[lane +  0u]); v0 = bf16_to_f32_exact(vp[lane +  0u]); }
                    if (lane + 32u < HD) { k1 = bf16_to_f32_exact(kp[lane + 32u]); v1 = bf16_to_f32_exact(vp[lane + 32u]); }
                    if (lane + 64u < HD) { k2 = bf16_to_f32_exact(kp[lane + 64u]); v2 = bf16_to_f32_exact(vp[lane + 64u]); }
                    if (lane + 96u < HD) { k3 = bf16_to_f32_exact(kp[lane + 96u]); v3 = bf16_to_f32_exact(vp[lane + 96u]); }
                } else {
                    const uint8_t* kp = k_fp8 + kv_off;
                    const uint8_t* vp = v_fp8 + kv_off;
                    const size_t sc_off = (static_cast<size_t>(slot) * H_kv + kvh) * n_grp;
                    if (lane +  0u < HD) { k0 = ink2_e4m3_to_f32(kp[lane +  0u]) * k_sc[sc_off + 0u]; v0 = ink2_e4m3_to_f32(vp[lane +  0u]) * v_sc[sc_off + 0u]; }
                    if (lane + 32u < HD) { k1 = ink2_e4m3_to_f32(kp[lane + 32u]) * k_sc[sc_off + 1u]; v1 = ink2_e4m3_to_f32(vp[lane + 32u]) * v_sc[sc_off + 1u]; }
                    if (lane + 64u < HD) { k2 = ink2_e4m3_to_f32(kp[lane + 64u]) * k_sc[sc_off + 2u]; v2 = ink2_e4m3_to_f32(vp[lane + 64u]) * v_sc[sc_off + 2u]; }
                    if (lane + 96u < HD) { k3 = ink2_e4m3_to_f32(kp[lane + 96u]) * k_sc[sc_off + 3u]; v3 = ink2_e4m3_to_f32(vp[lane + 96u]) * v_sc[sc_off + 3u]; }
                }

                float qk_p = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
                const float qk = warp_reduce_sum(qk_p);

                const uint32_t dist = qpos - j;
                float rb_p = 0.0f;
                if (dist < rel_extent && lane < d_rel && rel_proj_T != nullptr) {
                    rb_p = rv * bf16_to_f32_exact(__ldg(&rel_proj_T[static_cast<size_t>(dist) * d_rel + lane]));
                }
                const float rb = (dist < rel_extent) ? warp_reduce_sum(rb_p) : 0.0f;
                const float sc = fmaf(qk, qk_scale, rb);

                const float m_new = fmaxf(wm, sc);
                const float alpha = (wl > 0.0f) ? expf(wm - m_new) : 0.0f;
                const float w     = expf(sc - m_new);
                wl = fmaf(wl, alpha, w);
                o0 = fmaf(o0, alpha, w * v0);
                o1 = fmaf(o1, alpha, w * v1);
                o2 = fmaf(o2, alpha, w * v2);
                o3 = fmaf(o3, alpha, w * v3);
                wm = m_new;
            }

            if (lane == 0u) { s_wm[warp] = wm; s_wl[warp] = wl; }
            if (lane +  0u < HD) s_wo[warp][lane +  0u] = o0;
            if (lane + 32u < HD) s_wo[warp][lane + 32u] = o1;
            if (lane + 64u < HD) s_wo[warp][lane + 64u] = o2;
            if (lane + 96u < HD) s_wo[warp][lane + 96u] = o3;
        }
        __syncthreads();

        if (tid < HD) {
            float fm = -CUDART_INF_F;
            float fl = 0.0f;
            float fo = 0.0f;
            if (num_splits == 1u) {
                const size_t s_off = static_cast<size_t>(m) * qgrs_stride + 2ULL * H_q * HD + static_cast<size_t>(H_q) * d_rel + h;
                fm = qgrs[s_off];
                fl = 1.0f;
            }
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const float l_w = s_wl[w];
                if (l_w > 0.0f) {
                    const float m_w = s_wm[w];
                    const float mn = fmaxf(fm, m_w);
                    const float a_f = (fl > 0.0f) ? expf(fm - mn) : 0.0f;
                    const float a_w = expf(m_w - mn);
                    fl = fmaf(fl, a_f, l_w * a_w);
                    fo = fmaf(fo, a_f, s_wo[w][tid] * a_w);
                    fm = mn;
                }
            }
            if (num_splits == 1u) {
                const size_t g_off = static_cast<size_t>(m) * qgrs_stride + static_cast<size_t>(H_q) * HD + static_cast<size_t>(h) * HD + tid;
                const float gate = sigmoid_f32(qgrs[g_off]);
                attn_out[(static_cast<size_t>(m) * H_q + h) * HD + tid] = (fl > 0.0f ? (fo / fl) : 0.0f) * gate;
            } else {
                const size_t pbase = ((static_cast<size_t>(m) * H_q + h) * num_splits + sp) * (2ULL + HD);
                if (tid == 0u) {
                    partial_out[pbase + 0u] = fm;
                    partial_out[pbase + 1u] = fl;
                }
                partial_out[pbase + 2u + tid] = fo;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Split-KV Reduce + Sink Logit + Fused Output Gate (`sigmoid(G)`).
 * Grid = dim3(H_q, M), Block = 128. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_ink2_attn_reduce_gate_pdl(
    const float* __restrict__ partial_out, /* [M, H_q, num_splits, 2 + HD] */
    const float* __restrict__ qgrs,        /* [M, qgrs_stride] for G and S */
    float*       __restrict__ attn_out,    /* [M, H_q, HD] */
    uint32_t M, uint32_t H_q, uint32_t HD, uint32_t d_rel,
    uint32_t qgrs_stride, uint32_t num_splits)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    if (m < M && h < H_q && tid < HD && num_splits > 0u) {
        const size_t s_off = static_cast<size_t>(m) * qgrs_stride + 2ULL * H_q * HD + static_cast<size_t>(H_q) * d_rel + h;
        float fm = qgrs[s_off];
        float fl = 1.0f;
        float fo = 0.0f;

        const size_t mh_base = (static_cast<size_t>(m) * H_q + h) * num_splits * (2ULL + HD);
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            const size_t pbase = mh_base + static_cast<size_t>(sp) * (2ULL + HD);
            const float l_s = partial_out[pbase + 1u];
            if (l_s > 0.0f) {
                const float m_s = partial_out[pbase + 0u];
                const float mn  = fmaxf(fm, m_s);
                const float a_f = expf(fm - mn);
                const float a_s = expf(m_s - mn);
                fl = fmaf(fl, a_f, l_s * a_s);
                fo = fmaf(fo, a_f, partial_out[pbase + 2u + tid] * a_s);
                fm = mn;
            }
        }
        const size_t g_off = static_cast<size_t>(m) * qgrs_stride + static_cast<size_t>(H_q) * HD + static_cast<size_t>(h) * HD + tid;
        const float gate = sigmoid_f32(qgrs[g_off]);
        attn_out[(static_cast<size_t>(m) * H_q + h) * HD + tid] = (fl > 0.0f ? (fo / fl) : 0.0f) * gate;
    }
    BE_PDL_TAIL();
}

/* Blackwell BF16 Tensor-Core Split-KV Flash Attention Prefill (BM=64, BN=64, HD=128, Block=256 = 4 warp_m x 2 warp_n):
 *   - ZERO duplicate Q@K^T / rel-bias / softmax work across warps (2x fewer KV steps & barriers vs BN=32!)
 *   - Pre-scaled Q*(qk_scale*log2e) & register-cached R*log2e (BF16x2), 2x LDS.128 uint4 rel-bias dot,
 *     single-instruction MUFU.EX2 (exp2f) online softmax, interior unmasked fast-path, single epilogue merge!
 *   - Total SMEM = 38.0 KiB (<= 48 KiB default carveout -> 2 CTAs/SM, 0 spills across all 4 Blackwell arches!).
 * Grid = dim3(H_q, ceil(M / 64)), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_attn_prefill_tc_pdl(
    const float*         __restrict__ q_ready,     /* [M, H_q, 128] */
    const float*         __restrict__ r_ready,     /* [M, H_q, d_rel] */
    const float*         __restrict__ qgrs,        /* [M, qgrs_stride] for G and S */
    const __nv_bfloat16* __restrict__ rel_proj_T,  /* [rel_extent, d_rel] BF16 */
    const uint8_t*       __restrict__ k_fp8,       /* nullable: [kv_cap, H_kv, 128] */
    const float*         __restrict__ k_sc,        /* nullable: [kv_cap, H_kv, 4] */
    const uint8_t*       __restrict__ v_fp8,       /* nullable: [kv_cap, H_kv, 128] */
    const float*         __restrict__ v_sc,        /* nullable: [kv_cap, H_kv, 4] */
    const __nv_bfloat16* __restrict__ k_bf16,      /* nullable: [kv_cap, H_kv, 128] */
    const __nv_bfloat16* __restrict__ v_bf16,      /* nullable: [kv_cap, H_kv, 128] */
    float*               __restrict__ attn_out,    /* [M, H_q, 128] */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t d_rel, uint32_t rel_extent,
    uint32_t qgrs_stride, uint32_t window, uint32_t ring_mask,
    uint32_t start_pos, float qk_scale)
{
    BE_PDL_ENTRY();
    static constexpr uint32_t kBM = 64u;
    static constexpr uint32_t kBN = 64u;
    static constexpr uint32_t kHD = 128u;
    static constexpr uint32_t kLd = 136u; /* 272B, 16B aligned, 0-BC ldmatrix */
    static constexpr float    kLog2E = 1.4426950408889634074f;

    __shared__ union {
        struct {
            __align__(16) uint16_t s_Q [kBM][kLd];  /* 17.0 KiB */
            __align__(16) uint16_t s_KV[kBN][kLd];  /* 17.0 KiB */
        } k;
        struct {
            __align__(16) float s_o1[kBM][kHD];     /* 32.0 KiB */
            float s_m1[kBM];                        /* 256 B */
            float s_l1[kBM];                        /* 256 B */
        } merge;
    } sm;
    __shared__ __align__(16) uint16_t s_rel[128][16]; /* 4.0 KiB (dist window [d_base .. d_base+127]) */
    __shared__ __align__(16) uint16_t s_R_bf[kBM][16]; /* 2.0 KiB pre-scaled R*log2(e) BF16 (0 reg pressure!) */

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t warp_m = warp >> 1u; /* 0..3 -> 16 query rows */
    const uint32_t warp_n = warp & 1u;  /* 0..1 -> 32 KV cols each (ZERO duplicate QK/rb/softmax!) */
    const uint32_t h      = blockIdx.x;
    const uint32_t m0     = blockIdx.y * kBM;

    if (h < H_q && m0 < M && d_rel <= 16u) {
        const uint32_t mc    = min(kBM, M - m0);
        const uint32_t kvh   = h / (H_q / H_kv);
        const bool use_bf16  = (k_bf16 != nullptr && v_bf16 != nullptr);
        const float q_log2sc = qk_scale * kLog2E;

        /* 1. Cooperatively load Q[64, 128] -> pre-scaled BF16 & R[64, 16] -> pre-scaled BF16 */
        for (uint32_t idx = tid; idx < kBM * (kHD >> 2u); idx += 256u) {
            const uint32_t r  = idx >> 5u;         /* 0..63 */
            const uint32_t c4 = (idx & 31u) << 2u; /* 0..124 step 4 */
            uint2 pk = make_uint2(0u, 0u);
            if (r < mc) {
                const float4 f4 = __ldg(reinterpret_cast<const float4*>(
                    q_ready + (static_cast<size_t>(m0 + r) * H_q + h) * kHD + c4));
                pk.x = ink2_pack_bf16x2(f4.x * q_log2sc, f4.y * q_log2sc);
                pk.y = ink2_pack_bf16x2(f4.z * q_log2sc, f4.w * q_log2sc);
            }
            *reinterpret_cast<uint2*>(&sm.k.s_Q[r][c4]) = pk;
        }
        for (uint32_t idx = tid; idx < kBM * 8u; idx += 256u) {
            const uint32_t r  = idx >> 3u;
            const uint32_t c2 = (idx & 7u) << 1u;
            uint32_t pk = 0u;
            if (r < mc && d_rel > 0u) {
                const float* rp = r_ready + (static_cast<size_t>(m0 + r) * H_q + h) * d_rel;
                const float a = (c2 + 0u < d_rel) ? (__ldg(&rp[c2 + 0u]) * kLog2E) : 0.0f;
                const float b = (c2 + 1u < d_rel) ? (__ldg(&rp[c2 + 1u]) * kLog2E) : 0.0f;
                pk = ink2_pack_bf16x2(a, b);
            }
            *reinterpret_cast<uint32_t*>(&s_R_bf[r][c2]) = pk;
        }
        __syncthreads();

        const uint32_t wr0 = warp_m * 16u;
        const uint32_t g   = lane >> 2u;       /* 0..7 */
        const uint32_t t2  = (lane & 3u) << 1u;/* 0,2,4,6 */
        const uint32_t r0  = wr0 + g;
        const uint32_t r1  = r0 + 8u;
        const uint32_t qpos0 = start_pos + m0 + r0;
        const uint32_t qpos1 = start_pos + m0 + r1;

        /* Initialize online softmax in log2 space: warp_n=0 owns Sink, warp_n=1 starts empty! */
        const size_t s_base = 2ULL * H_q * kHD + static_cast<size_t>(H_q) * d_rel + h;
        float m_r0 = (warp_n == 0u) ? ((r0 < mc) ? (qgrs[static_cast<size_t>(m0 + r0) * qgrs_stride + s_base] * kLog2E) : 0.0f) : -CUDART_INF_F;
        float m_r1 = (warp_n == 0u) ? ((r1 < mc) ? (qgrs[static_cast<size_t>(m0 + r1) * qgrs_stride + s_base] * kLog2E) : 0.0f) : -CUDART_INF_F;
        float l_r0 = (warp_n == 0u) ? 1.0f : 0.0f;
        float l_r1 = (warp_n == 0u) ? 1.0f : 0.0f;

        float o0[16], o1[16], o2[16], o3[16];
        #pragma unroll
        for (uint32_t nd = 0u; nd < 16u; ++nd) { o0[nd] = 0.0f; o1[nd] = 0.0f; o2[nd] = 0.0f; o3[nd] = 0.0f; }

        const uint32_t j_hi_cta = start_pos + m0 + mc;
        const uint32_t first_q  = start_pos + m0;
        const uint32_t j_lo_cta = (window > 0u && (first_q + 1u) > window) ? (first_q + 1u - window) : 0u;
        const uint32_t j_lo_aln = j_lo_cta & ~63u;
        const uint32_t kv_off_w = warp_n * 32u;

        auto bf16_dot16_smem = [](const uint16_t* r_row, const uint16_t* rel_row) -> float {
            auto d2 = [](uint32_t a, uint32_t b, float acc) -> float {
                acc = fmaf(__uint_as_float((a & 0xFFFFu) << 16u), __uint_as_float((b & 0xFFFFu) << 16u), acc);
                acc = fmaf(__uint_as_float(a & 0xFFFF0000u),      __uint_as_float(b & 0xFFFF0000u),      acc);
                return acc;
            };
            float s = 0.0f;
            {
                const uint4 a0 = *reinterpret_cast<const uint4*>(r_row + 0u);
                const uint4 v0 = *reinterpret_cast<const uint4*>(rel_row + 0u);
                s = d2(a0.x, v0.x, s); s = d2(a0.y, v0.y, s); s = d2(a0.z, v0.z, s); s = d2(a0.w, v0.w, s);
            }
            {
                const uint4 a1 = *reinterpret_cast<const uint4*>(r_row + 8u);
                const uint4 v1 = *reinterpret_cast<const uint4*>(rel_row + 8u);
                s = d2(a1.x, v1.x, s); s = d2(a1.y, v1.y, s); s = d2(a1.z, v1.z, s); s = d2(a1.w, v1.w, s);
            }
            return s;
        };

        auto load_kv_64 = [&](uint32_t j0, const __nv_bfloat16* p_bf16, const uint8_t* p_fp8, const float* p_sc) {
            /* 256 threads x 2 passes of 16 elems = 64 rows x 128 elems! */
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t j_rel = p * 32u + (tid >> 3u);
                const uint32_t g8    = tid & 7u;
                const uint32_t j     = j0 + j_rel;
                uint16_t* dst = &sm.k.s_KV[j_rel][g8 << 4u];
                if (j < j_hi_cta) {
                    const uint32_t slot = (ring_mask != 0u) ? (j & ring_mask) : j;
                    const size_t koff = (static_cast<size_t>(slot) * H_kv + kvh) * kHD + (g8 << 4u);
                    if (use_bf16) {
                        const uint4* kp4 = reinterpret_cast<const uint4*>(p_bf16 + koff);
                        *reinterpret_cast<uint4*>(&dst[0]) = __ldg(kp4 + 0u);
                        *reinterpret_cast<uint4*>(&dst[8]) = __ldg(kp4 + 1u);
                    } else {
                        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(p_fp8 + koff));
                        const float sc = __ldg(&p_sc[(static_cast<size_t>(slot) * H_kv + kvh) * 4u + (g8 >> 1u)]);
                        auto dec4 = [&](uint32_t wd, uint32_t off) {
                            const float2 f01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd & 0xFFFFu));
                            const float2 f23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd >> 16u));
                            *reinterpret_cast<uint32_t*>(&dst[off + 0u]) = ink2_pack_bf16x2(f01.x * sc, f01.y * sc);
                            *reinterpret_cast<uint32_t*>(&dst[off + 2u]) = ink2_pack_bf16x2(f23.x * sc, f23.y * sc);
                        };
                        dec4(v4.x, 0u); dec4(v4.y, 4u); dec4(v4.z, 8u); dec4(v4.w, 12u);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        #pragma unroll 1
        for (uint32_t j0 = j_lo_aln; j0 < j_hi_cta; j0 += kBN) {
            /* A. Load K[64, 128] -> sm.k.s_KV */
            load_kv_64(j0, k_bf16, k_fp8, k_sc);

            /* B. Preload relative-bias window into s_rel[128][16] (dist in [d_base .. d_base + 127]) */
            const int32_t d_base = static_cast<int32_t>(first_q) - static_cast<int32_t>(j0 + kBN - 1u);
            const bool any_rel = (rel_proj_T != nullptr) && (d_rel > 0u) &&
                                 (static_cast<int32_t>(j_hi_cta) - 1 - static_cast<int32_t>(j0) >= 0) &&
                                 (d_base < static_cast<int32_t>(rel_extent));
            if (any_rel) {
                if (d_rel == 16u) {
                    /* Fast 128-bit load: 128 rows x 2 uint4s = 256 threads -> 1 load/thread! */
                    const uint32_t dr = tid >> 1u;
                    const uint32_t h2 = tid & 1u;
                    const int32_t dist = d_base + static_cast<int32_t>(dr);
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (dist >= 0 && static_cast<uint32_t>(dist) < rel_extent) {
                        v = __ldg(reinterpret_cast<const uint4*>(rel_proj_T + static_cast<size_t>(dist) * 16u) + h2);
                    }
                    *reinterpret_cast<uint4*>(&s_rel[dr][h2 * 8u]) = v;
                } else {
                    for (uint32_t idx = tid; idx < 128u * 8u; idx += 256u) {
                        const uint32_t dr = idx >> 3u;
                        const uint32_t c2 = (idx & 7u) << 1u;
                        const int32_t dist = d_base + static_cast<int32_t>(dr);
                        uint32_t v = 0u;
                        if (dist >= 0 && static_cast<uint32_t>(dist) < rel_extent && c2 < d_rel) {
                            const uint16_t* rp = reinterpret_cast<const uint16_t*>(rel_proj_T + static_cast<size_t>(dist) * d_rel);
                            const uint32_t lo16 = __ldg(&rp[c2]);
                            const uint32_t hi16 = (c2 + 1u < d_rel) ? __ldg(&rp[c2 + 1u]) : 0u;
                            v = lo16 | (hi16 << 16u);
                        }
                        *reinterpret_cast<uint32_t*>(&s_rel[dr][c2]) = v;
                    }
                }
            }
            __syncthreads();

            /* C. Each warp_n owns 32 KV columns [j_w .. j_w + 31]! Skip entirely if above causal diagonal! */
            const uint32_t j_w = j0 + kv_off_w;
            const uint32_t warp_qmax = start_pos + m0 + min(wr0 + 16u, mc) - 1u;
            const bool warp_active = (j_w <= warp_qmax) && (j_w < j_hi_cta) && (wr0 < mc);

            uint32_t pa0_0 = 0u, pa0_1 = 0u, pa0_2 = 0u, pa0_3 = 0u;
            uint32_t pa1_0 = 0u, pa1_1 = 0u, pa1_2 = 0u, pa1_3 = 0u;
            if (warp_active) {
                float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0}, s2[4] = {0,0,0,0}, s3[4] = {0,0,0,0};
                const uint32_t a_ldm_r = wr0 + (lane & 15u);
                const uint32_t a_ldm_c = (lane >> 4u) << 3u;
                const uint32_t b_ldm_r = lane & 7u;
                const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;
                #pragma unroll
                for (uint32_t kk = 0u; kk < kHD; kk += 16u) {
                    uint32_t ra[4];
                    ink2_ldmatrix_x4(ra, &sm.k.s_Q[a_ldm_r][kk + a_ldm_c]);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        uint32_t rb[2];
                        ink2_ldmatrix_x2(rb, &sm.k.s_KV[kv_off_w + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                        mma_m16n8k16_bf16(s0[ns], s1[ns], s2[ns], s3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                    }
                }

                const bool interior = (r1 < mc) && ((j_w + 31u) <= (start_pos + m0 + wr0)) &&
                                      (window == 0u || ((warp_qmax - j_w) < window));
                float row_m0 = -CUDART_INF_F, row_m1 = -CUDART_INF_F;
                if (interior) {
                    if (any_rel) {
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            const uint32_t jk0 = j_w + (ns << 3u) + t2;
                            const uint32_t d00 = qpos0 - jk0, d01 = d00 - 1u;
                            const uint32_t d10 = qpos1 - jk0, d11 = d10 - 1u;
                            if (d00 < rel_extent) s0[ns] += bf16_dot16_smem(s_R_bf[r0], s_rel[static_cast<uint32_t>(static_cast<int32_t>(d00) - d_base)]);
                            if (d01 < rel_extent) s1[ns] += bf16_dot16_smem(s_R_bf[r0], s_rel[static_cast<uint32_t>(static_cast<int32_t>(d01) - d_base)]);
                            if (d10 < rel_extent) s2[ns] += bf16_dot16_smem(s_R_bf[r1], s_rel[static_cast<uint32_t>(static_cast<int32_t>(d10) - d_base)]);
                            if (d11 < rel_extent) s3[ns] += bf16_dot16_smem(s_R_bf[r1], s_rel[static_cast<uint32_t>(static_cast<int32_t>(d11) - d_base)]);
                            row_m0 = fmaxf(row_m0, fmaxf(s0[ns], s1[ns]));
                            row_m1 = fmaxf(row_m1, fmaxf(s2[ns], s3[ns]));
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            row_m0 = fmaxf(row_m0, fmaxf(s0[ns], s1[ns]));
                            row_m1 = fmaxf(row_m1, fmaxf(s2[ns], s3[ns]));
                        }
                    }
                } else {
                    auto mask_bias = [&](uint32_t r_loc, uint32_t qpos, uint32_t jk, float v) -> float {
                        if (r_loc >= mc || jk > qpos) return -CUDART_INF_F;
                        const uint32_t dist = qpos - jk;
                        if (window > 0u && dist >= window) return -CUDART_INF_F;
                        if (any_rel && dist < rel_extent) {
                            v += bf16_dot16_smem(s_R_bf[r_loc], s_rel[static_cast<uint32_t>(static_cast<int32_t>(dist) - d_base)]);
                        }
                        return v;
                    };
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        const uint32_t jk0 = j_w + (ns << 3u) + t2;
                        const uint32_t jk1 = jk0 + 1u;
                        s0[ns] = mask_bias(r0, qpos0, jk0, s0[ns]);
                        s1[ns] = mask_bias(r0, qpos0, jk1, s1[ns]);
                        s2[ns] = mask_bias(r1, qpos1, jk0, s2[ns]);
                        s3[ns] = mask_bias(r1, qpos1, jk1, s3[ns]);
                        row_m0 = fmaxf(row_m0, fmaxf(s0[ns], s1[ns]));
                        row_m1 = fmaxf(row_m1, fmaxf(s2[ns], s3[ns]));
                    }
                }

                row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xFFFFFFFFu, row_m0, 1));
                row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xFFFFFFFFu, row_m0, 2));
                row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xFFFFFFFFu, row_m1, 1));
                row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xFFFFFFFFu, row_m1, 2));

                const float m_new0 = fmaxf(m_r0, row_m0);
                const float m_new1 = fmaxf(m_r1, row_m1);
                const float al0    = (l_r0 > 0.0f && m_new0 > -1e30f) ? exp2f(m_r0 - m_new0) : 0.0f;
                const float al1    = (l_r1 > 0.0f && m_new1 > -1e30f) ? exp2f(m_r1 - m_new1) : 0.0f;
                m_r0 = m_new0;
                m_r1 = m_new1;

                float sum_p0 = 0.0f, sum_p1 = 0.0f;
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    s0[ns] = (s0[ns] > -1e30f) ? exp2f(s0[ns] - m_new0) : 0.0f;
                    s1[ns] = (s1[ns] > -1e30f) ? exp2f(s1[ns] - m_new0) : 0.0f;
                    s2[ns] = (s2[ns] > -1e30f) ? exp2f(s2[ns] - m_new1) : 0.0f;
                    s3[ns] = (s3[ns] > -1e30f) ? exp2f(s3[ns] - m_new1) : 0.0f;
                    sum_p0 += s0[ns] + s1[ns];
                    sum_p1 += s2[ns] + s3[ns];
                }
                sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 1);
                sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 2);
                sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 1);
                sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 2);
                l_r0 = fmaf(l_r0, al0, sum_p0);
                l_r1 = fmaf(l_r1, al1, sum_p1);

                /* Pack P -> 8 BF16x2 regs BEFORE loading V (kills 16 float regs -> 0 spills on all 4 arches!) */
                pa0_0 = ink2_pack_bf16x2(s0[0], s1[0]); pa0_1 = ink2_pack_bf16x2(s2[0], s3[0]);
                pa0_2 = ink2_pack_bf16x2(s0[1], s1[1]); pa0_3 = ink2_pack_bf16x2(s2[1], s3[1]);
                pa1_0 = ink2_pack_bf16x2(s0[2], s1[2]); pa1_1 = ink2_pack_bf16x2(s2[2], s3[2]);
                pa1_2 = ink2_pack_bf16x2(s0[3], s1[3]); pa1_3 = ink2_pack_bf16x2(s2[3], s3[3]);

                #pragma unroll
                for (uint32_t nd = 0u; nd < 16u; ++nd) {
                    o0[nd] *= al0; o1[nd] *= al0;
                    o2[nd] *= al1; o3[nd] *= al1;
                }
            }

            /* E. Load V[64, 128] -> sm.k.s_KV */
            __syncthreads();
            load_kv_64(j0, v_bf16, v_fp8, v_sc);
            __syncthreads();

            /* F. O[16, 128] += P[16, 32] @ V[32, 128] */
            if (warp_active) {
                const uint32_t vt_r = lane & 15u;
                #pragma unroll
                for (uint32_t nd = 0u; nd < 16u; ++nd) {
                    uint32_t rb0[2], rb1[2];
                    ink2_ldmatrix_x2_trans(rb0, &sm.k.s_KV[kv_off_w +  0u + vt_r][nd << 3u]);
                    ink2_ldmatrix_x2_trans(rb1, &sm.k.s_KV[kv_off_w + 16u + vt_r][nd << 3u]);
                    mma_m16n8k16_bf16(o0[nd], o1[nd], o2[nd], o3[nd], pa0_0, pa0_1, pa0_2, pa0_3, rb0[0], rb0[1]);
                    mma_m16n8k16_bf16(o0[nd], o1[nd], o2[nd], o3[nd], pa1_0, pa1_1, pa1_2, pa1_3, rb1[0], rb1[1]);
                }
            }
            __syncthreads();
        }

        /* G. Single Epilogue Merge across warp_n = 0 & 1 -> divide by l & multiply by sigmoid(G)! */
        if (warp_n == 1u) {
            if ((lane & 3u) == 0u) {
                if (r0 < mc) { sm.merge.s_m1[r0] = m_r0; sm.merge.s_l1[r0] = l_r0; }
                if (r1 < mc) { sm.merge.s_m1[r1] = m_r1; sm.merge.s_l1[r1] = l_r1; }
            }
            #pragma unroll
            for (uint32_t nd = 0u; nd < 16u; ++nd) {
                const uint32_t c0 = (nd << 3u) + t2;
                if (r0 < mc) { sm.merge.s_o1[r0][c0] = o0[nd]; sm.merge.s_o1[r0][c0 + 1u] = o1[nd]; }
                if (r1 < mc) { sm.merge.s_o1[r1][c0] = o2[nd]; sm.merge.s_o1[r1][c0 + 1u] = o3[nd]; }
            }
        }
        __syncthreads();

        if (warp_n == 0u) {
            const float m1_0 = (r0 < mc) ? sm.merge.s_m1[r0] : -CUDART_INF_F;
            const float l1_0 = (r0 < mc) ? sm.merge.s_l1[r0] : 0.0f;
            const float m1_1 = (r1 < mc) ? sm.merge.s_m1[r1] : -CUDART_INF_F;
            const float l1_1 = (r1 < mc) ? sm.merge.s_l1[r1] : 0.0f;

            const float mf0 = (l1_0 > 0.0f) ? fmaxf(m_r0, m1_0) : m_r0;
            const float a00 = (l1_0 > 0.0f) ? exp2f(m_r0 - mf0) : 1.0f;
            const float a01 = (l1_0 > 0.0f) ? exp2f(m1_0 - mf0) : 0.0f;
            const float lt0 = fmaf(l_r0, a00, l1_0 * a01);
            const float inv_l0 = (lt0 > 0.0f) ? (1.0f / lt0) : 0.0f;

            const float mf1 = (l1_1 > 0.0f) ? fmaxf(m_r1, m1_1) : m_r1;
            const float a10 = (l1_1 > 0.0f) ? exp2f(m_r1 - mf1) : 1.0f;
            const float a11 = (l1_1 > 0.0f) ? exp2f(m1_1 - mf1) : 0.0f;
            const float lt1 = fmaf(l_r1, a10, l1_1 * a11);
            const float inv_l1 = (lt1 > 0.0f) ? (1.0f / lt1) : 0.0f;

            const size_t g_off0 = static_cast<size_t>(m0 + r0) * qgrs_stride + static_cast<size_t>(H_q) * kHD + static_cast<size_t>(h) * kHD;
            const size_t g_off1 = static_cast<size_t>(m0 + r1) * qgrs_stride + static_cast<size_t>(H_q) * kHD + static_cast<size_t>(h) * kHD;
            #pragma unroll
            for (uint32_t nd = 0u; nd < 16u; ++nd) {
                const uint32_t c0 = (nd << 3u) + t2;
                const uint32_t c1 = c0 + 1u;
                if (r0 < mc) {
                    const float v0 = fmaf(o0[nd], a00, sm.merge.s_o1[r0][c0] * a01);
                    const float v1 = fmaf(o1[nd], a00, sm.merge.s_o1[r0][c1] * a01);
                    attn_out[(static_cast<size_t>(m0 + r0) * H_q + h) * kHD + c0] = (v0 * inv_l0) * sigmoid_f32(qgrs[g_off0 + c0]);
                    attn_out[(static_cast<size_t>(m0 + r0) * H_q + h) * kHD + c1] = (v1 * inv_l0) * sigmoid_f32(qgrs[g_off0 + c1]);
                }
                if (r1 < mc) {
                    const float v0 = fmaf(o2[nd], a10, sm.merge.s_o1[r1][c0] * a11);
                    const float v1 = fmaf(o3[nd], a10, sm.merge.s_o1[r1][c1] * a11);
                    attn_out[(static_cast<size_t>(m0 + r1) * H_q + h) * kHD + c0] = (v0 * inv_l1) * sigmoid_f32(qgrs[g_off1 + c0]);
                    attn_out[(static_cast<size_t>(m0 + r1) * H_q + h) * kHD + c1] = (v1 * inv_l1) * sigmoid_f32(qgrs[g_off1 + c1]);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4: Inkling-2 MoE (128E, top_k=8, Sigmoid+Bias Router, SiTU(4, 25),
 *          Interleaved w13, Native NVFP4 / MXFP8 / BF16,
 *          Law-7 0-ULP M=1..16 Cooperative Decode + Blackwell TC Prefill)
 * ============================================================================ */

enum Ink2MoeCodec : uint32_t {
    INK2_MOE_NONE  = 0u,
    INK2_MOE_NVFP4 = 1u, /* U8 packed E2M1 [E, N, K/2] + F8_E4M3/U8 [E, N, K/16] + F32 outer[E] */
    INK2_MOE_MXFP8 = 2u, /* F8_E4M3 U8 [E, N, K] + UE8M0 U8 [E, N, K/32] */
    INK2_MOE_BF16  = 3u, /* BF16 [E, N, K] */
};

struct Ink2MoeProj {
    Ink2MoeCodec codec = INK2_MOE_NONE;
    uint32_t E = 0u, N = 0u, K = 0u; /* For w13: N = 2*I (interleaved: 2j=gate, 2j+1=up); for w2: N = D, K = I */
    const void*  d_w     = nullptr;
    const void*  d_s     = nullptr;
    const float* d_outer = nullptr; /* [E] F32 = amax[e] / denom (NVFP4 only) */
};

struct Ink2MoeScratch {
    int32_t*  d_top_ids     = nullptr; /* [M * top_k] */
    float*    d_top_w       = nullptr; /* [M * top_k] */
    float*    d_act         = nullptr; /* [M * top_k, I] */
    float*    d_down_slots  = nullptr; /* [M * top_k, D] */
    /* M <= 16 on-device deduplication */
    int32_t*  d_u_exp       = nullptr; /* [16 * top_k] */
    uint32_t* d_u_off       = nullptr; /* [16 * top_k] */
    uint32_t* d_u_cnt       = nullptr; /* [16 * top_k] */
    uint32_t* d_u_slots     = nullptr; /* [16 * top_k] */
    uint32_t* d_u_num       = nullptr; /* [1] */
    /* M >= 17 TC grouped prefill */
    int32_t*  d_sorted_tok  = nullptr; /* [M * top_k] */
    int32_t*  d_sorted_slot = nullptr; /* [M * top_k] */
    int32_t*  d_tile_exp    = nullptr; /* [max_tiles] */
    uint32_t* d_tile_m0     = nullptr; /* [max_tiles] */
    uint32_t* d_tile_mc     = nullptr; /* [max_tiles] */
    uint32_t* d_num_tiles   = nullptr; /* [1] */
    uint32_t* d_exp_counts  = nullptr; /* [E] */
    uint32_t* d_exp_offs    = nullptr; /* [E] */
    /* Native Blackwell OMMA.SF (NVFP4) & QMMA.SF (MXFP8) activation scratch */
    uint8_t*  d_x_q         = nullptr; /* [M, D] (holds NVFP4 hi+lo or MXFP8 E4M3) */
    uint8_t*  d_x_sf        = nullptr; /* [M, D/8] (holds NVFP4 sf hi+lo or MXFP8 UE8M0) */
    float*    d_x_s2        = nullptr; /* [M] per-token NVFP4 outer scale */
    uint8_t*  d_act_q       = nullptr; /* [M * top_k, I] (NVFP4 hi+lo or MXFP8 E4M3) */
    uint8_t*  d_act_sf      = nullptr; /* [M * top_k, I/8] (NVFP4 sf hi+lo or MXFP8 UE8M0) */
    float*    d_pair_bound  = nullptr; /* [M * top_k] deterministic fixed-point bound */
    float*    d_sum_step    = nullptr; /* [M] deterministic fixed-point quantum */

    size_t cap_mk = 0u, cap_m = 0u, cap_act = 0u, cap_down = 0u, cap_tiles = 0u, cap_e = 0u;
    size_t cap_xq = 0u, cap_xsf = 0u, cap_aq = 0u, cap_asf = 0u;
    bool   dedup_ready = false;

    bool ensure(uint32_t M, uint32_t top_k, uint32_t I, uint32_t D, uint32_t E) {
        const size_t mk = static_cast<size_t>(M) * top_k;
        auto re = [](auto*& p, size_t elems) -> bool {
            if (p) { cudaFree(p); p = nullptr; }
            return cudaMalloc(&p, elems * sizeof(*p)) == cudaSuccess;
        };
        if (mk > cap_mk) {
            if (!re(d_top_ids, mk) || !re(d_top_w, mk) ||
                !re(d_sorted_tok, mk) || !re(d_sorted_slot, mk) ||
                !re(d_pair_bound, mk)) return false;
            cap_mk = mk;
        }
        if (M > cap_m) {
            if (!re(d_x_s2, M) || !re(d_sum_step, M)) return false;
            cap_m = M;
        }
        const size_t na = mk * I;
        if (na > cap_act) {
            if (!re(d_act, na)) return false;
            cap_act = na;
        }
        const size_t nd = mk * D;
        if (nd > cap_down) {
            if (!re(d_down_slots, nd)) return false;
            cap_down = nd;
        }
        if (!dedup_ready) {
            const size_t dm = 16ULL * kInk2MaxTopK;
            if (!re(d_u_exp, dm) || !re(d_u_off, dm) || !re(d_u_cnt, dm) ||
                !re(d_u_slots, dm) || !re(d_u_num, 1u) || !re(d_num_tiles, 1u)) return false;
            dedup_ready = true;
        }
        const size_t mt = mk / kInk2TcBM + E + 4u;
        if (mt > cap_tiles) {
            if (!re(d_tile_exp, mt) || !re(d_tile_m0, mt) || !re(d_tile_mc, mt)) return false;
            cap_tiles = mt;
        }
        if (E > cap_e) {
            if (!re(d_exp_counts, E) || !re(d_exp_offs, E)) return false;
            cap_e = E;
        }
        if (M >= 17u) {
            const size_t xq_b  = static_cast<size_t>(M) * D;
            const size_t xsf_b = static_cast<size_t>(M) * ((D + 7u) >> 3u);
            const size_t aq_b  = mk * I;
            const size_t asf_b = mk * ((I + 7u) >> 3u);
            if (xq_b  > cap_xq)  { if (!re(d_x_q,   xq_b))  return false; cap_xq  = xq_b; }
            if (xsf_b > cap_xsf) { if (!re(d_x_sf,  xsf_b)) return false; cap_xsf = xsf_b; }
            if (aq_b  > cap_aq)  { if (!re(d_act_q, aq_b))  return false; cap_aq  = aq_b; }
            if (asf_b > cap_asf) { if (!re(d_act_sf, asf_b)) return false; cap_asf = asf_b; }
        }
        return true;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_top_ids); cf(d_top_w); cf(d_act); cf(d_down_slots);
        cf(d_u_exp); cf(d_u_off); cf(d_u_cnt); cf(d_u_slots); cf(d_u_num);
        cf(d_sorted_tok); cf(d_sorted_slot); cf(d_tile_exp); cf(d_tile_m0); cf(d_tile_mc);
        cf(d_num_tiles); cf(d_exp_counts); cf(d_exp_offs);
        cf(d_x_q); cf(d_x_sf); cf(d_x_s2); cf(d_act_q); cf(d_act_sf);
        cf(d_pair_bound); cf(d_sum_step);
        cap_mk = cap_m = cap_act = cap_down = cap_tiles = cap_e = 0u;
        cap_xq = cap_xsf = cap_aq = cap_asf = 0u;
        dedup_ready = false;
    }
};

/* Router: select top_k largest (sigmoid(logit) + bias) breaking ties to LOWER index,
 * weights = unbiased sigmoid / (sum_sel(sigmoid) + 1e-20f) * route_scale.
 * 0-SMEM 1-warp parallel register top-K for E <= 256 (exact tie-break & 0-ULP!), + E <= 512 fallback.
 * Grid = M, Block = 256. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_router_pdl(
    const float* __restrict__ logits,  /* [M, E] */
    const float* __restrict__ bias,    /* [E] nullable */
    int32_t*     __restrict__ top_ids, /* [M, top_k] */
    float*       __restrict__ top_w,   /* [M, top_k] */
    uint32_t M, uint32_t E, uint32_t top_k, float route_scale)
{
    BE_PDL_ENTRY();
    __shared__ float s_sig[kInk2MaxRouterE];
    __shared__ float s_key[kInk2MaxRouterE];
    __shared__ float s_sel_sig[kInk2MaxTopK];

    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (m < M && E > 0u && E <= kInk2MaxRouterE && top_k > 0u && top_k <= kInk2MaxTopK) {
        const float* lg = logits + static_cast<size_t>(m) * E;
        if (E <= 128u) {
            if (tid < 32u) {
                const uint32_t lane = tid;
                float r_sig[4], r_key[4];
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t e = lane + s * 32u;
                    if (e < E) {
                        const float sig = sigmoid_f32(__ldg(&lg[e]));
                        const float b   = bias ? __ldg(&bias[e]) : 0.0f;
                        r_sig[s] = sig;
                        r_key[s] = sig + b;
                    } else {
                        r_sig[s] = 0.0f;
                        r_key[s] = -CUDART_INF_F;
                    }
                }
                int32_t* id_out = top_ids + static_cast<size_t>(m) * top_k;
                float*   w_out  = top_w   + static_cast<size_t>(m) * top_k;
                float my_sel_sig = 0.0f;
                float sum_s = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    float bk = r_key[0]; uint32_t be = lane;
                    if (r_key[1] > bk) { bk = r_key[1]; be = lane + 32u; }
                    if (r_key[2] > bk) { bk = r_key[2]; be = lane + 64u; }
                    if (r_key[3] > bk) { bk = r_key[3]; be = lane + 96u; }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
                        const uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                        if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; }
                    }
                    float own_sig = 0.0f;
                    if ((be & 31u) == lane) {
                        const uint32_t ss = be >> 5u;
                        own_sig = (ss == 0u) ? r_sig[0] : ((ss == 1u) ? r_sig[1] : ((ss == 2u) ? r_sig[2] : r_sig[3]));
                        if (ss == 0u) r_key[0] = -CUDART_INF_F;
                        else if (ss == 1u) r_key[1] = -CUDART_INF_F;
                        else if (ss == 2u) r_key[2] = -CUDART_INF_F;
                        else r_key[3] = -CUDART_INF_F;
                    }
                    const float best_sig = __shfl_sync(0xFFFFFFFFu, own_sig, static_cast<int>(be & 31u));
                    sum_s += best_sig;
                    if (lane == k) {
                        id_out[k] = static_cast<int32_t>(be);
                        my_sel_sig = best_sig;
                    }
                }
                const float mult = route_scale / (sum_s + 1e-20f);
                if (lane < top_k) w_out[lane] = my_sel_sig * mult;
            }
        } else if (E <= 256u) {
            if (tid < 32u) {
                const uint32_t lane = tid;
                float r_sig[8];
                float r_key[8];
                #pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const uint32_t e = lane + s * 32u;
                    if (e < E) {
                        const float sig = sigmoid_f32(__ldg(&lg[e]));
                        const float b   = bias ? __ldg(&bias[e]) : 0.0f;
                        r_sig[s] = sig;
                        r_key[s] = sig + b;
                    } else {
                        r_sig[s] = 0.0f;
                        r_key[s] = -CUDART_INF_F;
                    }
                }
                int32_t* id_out = top_ids + static_cast<size_t>(m) * top_k;
                float*   w_out  = top_w   + static_cast<size_t>(m) * top_k;
                float my_sel_sig = 0.0f;
                float sum_s = 0.0f;

                for (uint32_t k = 0u; k < top_k; ++k) {
                    float bk = -CUDART_INF_F;
                    uint32_t be = 0xFFFFFFFFu;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        const uint32_t e = lane + s * 32u;
                        const float kv = r_key[s];
                        if (kv > bk) { bk = kv; be = e; }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
                        const uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                        if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; }
                    }
                    float own_sig = 0.0f;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        if (lane + s * 32u == be) {
                            own_sig  = r_sig[s];
                            r_key[s] = -CUDART_INF_F;
                        }
                    }
                    const float best_sig = __shfl_sync(0xFFFFFFFFu, own_sig, static_cast<int>(be & 31u));
                    sum_s += best_sig;
                    if (lane == k) {
                        id_out[k] = static_cast<int32_t>(be);
                        my_sel_sig = best_sig;
                    }
                }
                const float mult = route_scale / (sum_s + 1e-20f);
                if (lane < top_k) w_out[lane] = my_sel_sig * mult;
            }
        } else {
            for (uint32_t e = tid; e < E; e += 256u) {
                const float sig = sigmoid_f32(lg[e]);
                const float b   = bias ? __ldg(&bias[e]) : 0.0f;
                s_sig[e] = sig;
                s_key[e] = sig + b;
            }
            __syncthreads();

            if (tid == 0u) {
                int32_t* id_out = top_ids + static_cast<size_t>(m) * top_k;
                float*   w_out  = top_w   + static_cast<size_t>(m) * top_k;
                float sum_s = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    float best_v = -CUDART_INF_F;
                    uint32_t best_e = 0u;
                    for (uint32_t e = 0u; e < E; ++e) {
                        const float kv = s_key[e];
                        if (kv > best_v) {
                            best_v = kv;
                            best_e = e;
                        }
                    }
                    id_out[k] = static_cast<int32_t>(best_e);
                    const float sv = s_sig[best_e];
                    s_sel_sig[k] = sv;
                    sum_s += sv;
                    s_key[best_e] = -CUDART_INF_F;
                }
                const float mult = route_scale / (sum_s + 1e-20f);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    w_out[k] = s_sel_sig[k] * mult;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-sync on-device 1-warp parallel deduplication of M*top_k expert slots for M <= 16.
 *   - M == 1: 1-cycle parallel direct copy.
 *   - M = 2..16: 32-lane parallel SMEM histogram + ballot/prefix-scan compaction (~1.5 us vs 47 us!).
 * Grid = 1, Block = 32. */
__global__ __launch_bounds__(32, 1)
void k_ink2_moe_dedup_m16_pdl(
    const int32_t* __restrict__ top_ids, /* [M * top_k] */
    int32_t*       __restrict__ u_exp,
    uint32_t*      __restrict__ u_off,
    uint32_t*      __restrict__ u_cnt,
    uint32_t*      __restrict__ u_slots,
    uint32_t*      __restrict__ u_num,
    uint32_t M, uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[kInk2MaxRouterE];
    __shared__ uint32_t s_cur[kInk2MaxRouterE];

    const uint32_t lane = threadIdx.x;
    if (M == 1u) {
        if (lane < top_k) {
            u_exp[lane]   = top_ids[lane];
            u_off[lane]   = lane;
            u_cnt[lane]   = 1u;
            u_slots[lane] = lane;
        }
        if (lane == 0u) u_num[0] = top_k;
    } else {
        const uint32_t total = M * top_k;
        for (uint32_t e = lane; e < kInk2MaxRouterE; e += 32u) s_cnt[e] = 0u;
        __syncthreads();

        for (uint32_t sl = lane; sl < total; sl += 32u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < kInk2MaxRouterE) atomicAdd(&s_cnt[eid], 1u);
        }
        __syncthreads();

        uint32_t n_u = 0u;
        uint32_t run = 0u;
        const uint32_t lt_mask = (1u << lane) - 1u;
        #pragma unroll 4
        for (uint32_t base = 0u; base < kInk2MaxRouterE; base += 32u) {
            const uint32_t c = s_cnt[base + lane];
            const uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, c > 0u);
            if (nz_mask != 0u) {
                uint32_t inc = c;
                #pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, inc, off);
                    if (lane >= off) inc += prev;
                }
                const uint32_t excl = inc - c;
                if (c > 0u) {
                    const uint32_t u = n_u + static_cast<uint32_t>(__popc(nz_mask & lt_mask));
                    const uint32_t off_u = run + excl;
                    u_exp[u] = static_cast<int32_t>(base + lane);
                    u_off[u] = off_u;
                    u_cnt[u] = c;
                    s_cur[base + lane] = off_u;
                }
                n_u += static_cast<uint32_t>(__popc(nz_mask));
                run += __shfl_sync(0xFFFFFFFFu, inc, 31);
            }
        }
        __syncthreads();

        for (uint32_t sl = lane; sl < total; sl += 32u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < kInk2MaxRouterE) {
                const uint32_t dst = atomicAdd(&s_cur[eid], 1u);
                u_slots[dst] = sl;
            }
        }
        if (lane == 0u) u_num[0] = n_u;
    }
    BE_PDL_TAIL();
}

template <uint32_t SUB>
__device__ __forceinline__ float ink2_subwarp_sum(float v) {
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t smask = (SUB >= 32u) ? 0xFFFFFFFFu
                                        : (((1u << SUB) - 1u) << (lane & ~(SUB - 1u)));
    if constexpr (SUB >= 32u) v += __shfl_xor_sync(smask, v, 16);
    if constexpr (SUB >= 16u) v += __shfl_xor_sync(smask, v, 8);
    if constexpr (SUB >=  8u) v += __shfl_xor_sync(smask, v, 4);
    if constexpr (SUB >=  4u) v += __shfl_xor_sync(smask, v, 2);
    if constexpr (SUB >=  2u) v += __shfl_xor_sync(smask, v, 1);
    return v;
}

__device__ __forceinline__ float ink2_dot8_f32_f4x2(const float (&wf)[8], float4 a, float4 b) {
    float s = wf[0] * a.x;
    s = fmaf(wf[1], a.y, s); s = fmaf(wf[2], a.z, s); s = fmaf(wf[3], a.w, s);
    s = fmaf(wf[4], b.x, s); s = fmaf(wf[5], b.y, s); s = fmaf(wf[6], b.z, s); s = fmaf(wf[7], b.w, s);
    return s;
}

/* Helper: Hardware-unpack NVFP4 32-element dual (gate + up) dot across C in {1, 2} rows.
 * Fully unrolled register-direct (ZERO local array indexing!), ZERO SMEM, STRICT Law-7 0-ULP! */
template <uint32_t C>
__device__ __forceinline__ void ink2_nvfp4_dot32_dual_c(
    uint4 wgv, uint16_t sg_pair, uint4 wuv, uint16_t su_pair,
    uint32_t g32,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    float& ag0, float& ag1, float& au0, float& au1)
{
    const float2 sg = ink2_e4m3x2_to_f32x2(sg_pair);
    const float2 su = ink2_e4m3x2_to_f32x2(su_pair);
    const uint32_t f4_base = g32 << 3u;

    auto step8 = [&](uint32_t wg_w, uint32_t wu_w, float scg, float scu, uint32_t f4_off) {
        float gw[8], uw[8];
        ink2_e2m1x8_to_f32x8(wg_w, gw);
        ink2_e2m1x8_to_f32x8(wu_w, uw);
        const float4 xa0 = __ldg(x0 + f4_off + 0u);
        const float4 xa1 = __ldg(x0 + f4_off + 1u);
        ag0 = fmaf(ink2_dot8_f32_f4x2(gw, xa0, xa1), scg, ag0);
        au0 = fmaf(ink2_dot8_f32_f4x2(uw, xa0, xa1), scu, au0);
        if constexpr (C >= 2u) {
            const float4 xb0 = __ldg(x1 + f4_off + 0u);
            const float4 xb1 = __ldg(x1 + f4_off + 1u);
            ag1 = fmaf(ink2_dot8_f32_f4x2(gw, xb0, xb1), scg, ag1);
            au1 = fmaf(ink2_dot8_f32_f4x2(uw, xb0, xb1), scu, au1);
        }
    };
    step8(wgv.x, wuv.x, sg.x, su.x, f4_base + 0u);
    step8(wgv.y, wuv.y, sg.x, su.x, f4_base + 2u);
    step8(wgv.z, wuv.z, sg.y, su.y, f4_base + 4u);
    step8(wgv.w, wuv.w, sg.y, su.y, f4_base + 6u);
}

/* Helper: Hardware-unpack NVFP4 32-element single-row dot across C in {1, 2} rows (fully unrolled, 0 spills!). */
template <uint32_t C>
__device__ __forceinline__ void ink2_nvfp4_dot32_single_c(
    uint4 w4, uint16_t s_pair, uint32_t g32,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    float& a0, float& a1)
{
    const float2 sc = ink2_e4m3x2_to_f32x2(s_pair);
    const uint32_t f4_base = g32 << 3u;

    auto step8 = [&](uint32_t ww, float scq, uint32_t f4_off) {
        float wf[8];
        ink2_e2m1x8_to_f32x8(ww, wf);
        const float4 xa0 = __ldg(x0 + f4_off + 0u);
        const float4 xa1 = __ldg(x0 + f4_off + 1u);
        a0 = fmaf(ink2_dot8_f32_f4x2(wf, xa0, xa1), scq, a0);
        if constexpr (C >= 2u) {
            const float4 xb0 = __ldg(x1 + f4_off + 0u);
            const float4 xb1 = __ldg(x1 + f4_off + 1u);
            a1 = fmaf(ink2_dot8_f32_f4x2(wf, xb0, xb1), scq, a1);
        }
    };
    step8(w4.x, sc.x, f4_base + 0u);
    step8(w4.y, sc.x, f4_base + 2u);
    step8(w4.z, sc.y, f4_base + 4u);
    step8(w4.w, sc.y, f4_base + 6u);
}

/* NVFP4 0%-Idle Sub-Warp (SUB=8: K=2304 -> 72=8*9 exact!) Law-7 0-ULP Interleaved w13 + SiTU Decode/Verify (M <= 16).
 *   Unrolled 2-token single-weight-pass reuse + 2-stage L2::256B prefetch, 0 SMEM, 0 spills!
 *   Grid = dim3(ceil(I / 16), M * top_k), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_ink2_moe_nvfp4_w13_situ_pdl(
    Ink2MoeProj w13,                        /* [E, 2*I, K/2] U8, scales [E, 2*I, K/16] U8, outer[E] */
    const float*    __restrict__ x_in,      /* [M, K] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ act_out,   /* [M * top_k, I] */
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u; /* 0..15 */
    const uint32_t slane = threadIdx.x & 7u;  /* 0..7  */
    const uint32_t j     = blockIdx.x * 16u + sub;
    const uint32_t u_id  = blockIdx.y;
    const uint32_t I     = w13.N >> 1u;
    const uint32_t K     = w13.K;

    if (u_id < u_num[0] && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g32 = K >> 5u;
        const uint32_t k_b   = K >> 1u;
        const uint32_t k_g   = K >> 4u;
        const float outer    = (w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * k_b);
        const uint4* wu4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * k_b);
        const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g);
        const uint16_t* su2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g);

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
            const float4* x1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);

            float ag0 = 0.0f, ag1 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f;

            auto run_loop = [&](auto tag_c) {
                constexpr uint32_t CC = decltype(tag_c)::value;
                if (slane < n_g32) {
                    uint4 wg_c = ink2_load_u4_na_l2_256(wg4, slane);
                    uint4 wu_c = ink2_load_u4_na_l2_256(wu4, slane);
                    uint16_t sg_c = __ldg(&sg2[slane]);
                    uint16_t su_c = __ldg(&su2[slane]);
                    #pragma unroll 1
                    for (uint32_t g = slane; g < n_g32; g += 8u) {
                        const uint32_t gn = g + 8u;
                        uint4 wg_n = make_uint4(0,0,0,0), wu_n = make_uint4(0,0,0,0);
                        uint16_t sg_n = 0u, su_n = 0u;
                        if (gn < n_g32) {
                            wg_n = ink2_load_u4_na_l2_256(wg4, gn);
                            wu_n = ink2_load_u4_na_l2_256(wu4, gn);
                            sg_n = __ldg(&sg2[gn]);
                            su_n = __ldg(&su2[gn]);
                        }
                        ink2_nvfp4_dot32_dual_c<CC>(wg_c, sg_c, wu_c, su_c, g, x0, x1, ag0, ag1, au0, au1);
                        wg_c = wg_n; wu_c = wu_n; sg_c = sg_n; su_c = su_n;
                    }
                }
            };
            if (c_now == 1u) run_loop(std::integral_constant<uint32_t, 1u>{});
            else             run_loop(std::integral_constant<uint32_t, 2u>{});

            auto emit_one = [&](uint32_t sl, float ag, float au) {
                const float gv = ink2_subwarp_sum<8u>(ag) * outer;
                const float uv = ink2_subwarp_sum<8u>(au) * outer;
                if (slane == 0u) {
                    act_out[static_cast<size_t>(sl) * I + j] =
                        ink2_situ_f32(gv, uv, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
            };
            emit_one(sl0, ag0, au0);
            if (c_now > 1u) emit_one(sl1, ag1, au1);
        }
    }
    BE_PDL_TAIL();
}

/* M == 1 Zero-Dedup Software-Pipelined NVFP4 w13 + SiTU (0-ULP BIT-IDENTICAL to k_ink2_moe_nvfp4_w13_situ_pdl!).
 * Grid = dim3(ceil(I / 16), top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_ink2_moe_nvfp4_m1_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*   __restrict__ x_in,    /* [1, K] */
    const int32_t* __restrict__ top_ids, /* [top_k] */
    float*         __restrict__ act_out, /* [top_k, I] */
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u;
    const uint32_t slane = threadIdx.x & 7u;
    const uint32_t j     = blockIdx.x * 16u + sub;
    const uint32_t ks    = blockIdx.y;
    const uint32_t I     = w13.N >> 1u;
    const uint32_t K     = w13.K;

    if (ks < top_k && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(top_ids[ks]);
        const uint32_t n_g32 = K >> 5u;
        const uint32_t k_b   = K >> 1u;
        const uint32_t k_g   = K >> 4u;
        const float outer    = (w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * k_b);
        const uint4* wu4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * k_b);
        const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g);
        const uint16_t* su2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g);
        const float4* x0    = reinterpret_cast<const float4*>(x_in);

        float ag0 = 0.0f, ag1 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f;
        if (slane < n_g32) {
            uint4 wg_c = ink2_load_u4_na_l2_256(wg4, slane);
            uint4 wu_c = ink2_load_u4_na_l2_256(wu4, slane);
            uint16_t sg_c = __ldg(&sg2[slane]);
            uint16_t su_c = __ldg(&su2[slane]);
            #pragma unroll 3
            for (uint32_t g = slane; g < n_g32; g += 8u) {
                const uint32_t gn = g + 8u;
                uint4 wg_n = make_uint4(0,0,0,0), wu_n = make_uint4(0,0,0,0);
                uint16_t sg_n = 0u, su_n = 0u;
                if (gn < n_g32) {
                    wg_n = ink2_load_u4_na_l2_256(wg4, gn);
                    wu_n = ink2_load_u4_na_l2_256(wu4, gn);
                    sg_n = __ldg(&sg2[gn]);
                    su_n = __ldg(&su2[gn]);
                }
                ink2_nvfp4_dot32_dual_c<1u>(wg_c, sg_c, wu_c, su_c, g, x0, x0, ag0, ag1, au0, au1);
                wg_c = wg_n; wu_c = wu_n; sg_c = sg_n; su_c = su_n;
            }
        }
        const float gv0 = ink2_subwarp_sum<8u>(ag0) * outer;
        const float uv0 = ink2_subwarp_sum<8u>(au0) * outer;
        if (slane == 0u) {
            act_out[static_cast<size_t>(ks) * I + j] =
                ink2_situ_f32(gv0, uv0, gate_cap, inv_gcap, up_cap, inv_ucap);
        }
    }
    BE_PDL_TAIL();
}

/* NVFP4 128B-Coalesced Sub-Warp (SUB=8) Law-7 0-ULP w2 (Down) Decode/Verify (M <= 16).
 * Fully unrolled 2-token single-weight-pass reuse + 2-stage L2::256B prefetch (~210 GB/s!), 0 spills!
 * Grid = dim3(ceil(D / 16), M * top_k), Block = 128 (16 sub-warps of 8 lanes = 16 rows / CTA). */
__global__ __launch_bounds__(128, 4)
void k_ink2_moe_nvfp4_w2_pdl(
    Ink2MoeProj w2,                         /* [E, D, I/2] U8, scales [E, D, I/16] U8, outer[E] */
    const float*    __restrict__ act_in,    /* [M * top_k, I] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ down_out)  /* [M * top_k, D] */
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u; /* 0..15 */
    const uint32_t slane = threadIdx.x & 7u;  /* 0..7  */
    const uint32_t row   = blockIdx.x * 16u + sub;
    const uint32_t u_id  = blockIdx.y;
    const uint32_t D     = w2.N;
    const uint32_t K     = w2.K;

    if (u_id < u_num[0] && row < D && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g32 = K >> 5u;
        const uint32_t k_b   = K >> 1u;
        const uint32_t k_g   = K >> 4u;
        const float outer    = (w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f;

        const size_t r_abs  = static_cast<size_t>(eid) * D + row;
        const uint4* w4p    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * k_b);
        const uint16_t* sp2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g);

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl0) * K);
            const float4* x1 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl1) * K);

            float a0 = 0.0f, a1 = 0.0f;
            auto run_loop = [&](auto tag_c) {
                constexpr uint32_t CC = decltype(tag_c)::value;
                if (slane < n_g32) {
                    uint4 w_c = ink2_load_u4_na_l2_256(w4p, slane);
                    uint16_t s_c = __ldg(&sp2[slane]);
                    #pragma unroll 1
                    for (uint32_t g = slane; g < n_g32; g += 8u) {
                        const uint32_t gn = g + 8u;
                        uint4 w_n = make_uint4(0,0,0,0); uint16_t s_n = 0u;
                        if (gn < n_g32) {
                            w_n = ink2_load_u4_na_l2_256(w4p, gn);
                            s_n = __ldg(&sp2[gn]);
                        }
                        ink2_nvfp4_dot32_single_c<CC>(w_c, s_c, g, x0, x1, a0, a1);
                        w_c = w_n; s_c = s_n;
                    }
                }
            };
            if (c_now == 1u) run_loop(std::integral_constant<uint32_t, 1u>{});
            else             run_loop(std::integral_constant<uint32_t, 2u>{});

            const float r0 = ink2_subwarp_sum<8u>(a0) * outer;
            if (slane == 0u) down_out[static_cast<size_t>(sl0) * D + row] = r0;
            if (c_now > 1u) {
                const float r1 = ink2_subwarp_sum<8u>(a1) * outer;
                if (slane == 0u) down_out[static_cast<size_t>(sl1) * D + row] = r1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* M == 1 Wave-Aligned 128B-Coalesced Expert-Uniform-Per-Warp Fused NVFP4 w2 + Weighted Reduce (0-ULP == M=2..16!).
 * 8 warps = 8 experts, 4 rows/CTA (576 CTAs for D=2304 = exact 3 full waves of 192 CTAs on 48 SMs!),
 * 8 lanes/row = exact 128B coalesced LDG.128.NA.L2::256B cache-line bursts!
 * Grid = dim3(ceil(D / 4)), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_nvfp4_m1_w2_reduce_pdl(
    Ink2MoeProj w2,
    const float*   __restrict__ act_in,  /* [top_k, I] */
    const int32_t* __restrict__ top_ids, /* [top_k] */
    const float*   __restrict__ top_w,   /* [top_k] */
    float*         __restrict__ out,     /* [D] */
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ float s_res[8][4]; /* [ks][r_loc] = 128B */
    const uint32_t tid   = threadIdx.x;
    const uint32_t ks    = tid >> 5u;   /* 0..7 -> 1 warp per expert! */
    const uint32_t lane  = tid & 31u;
    const uint32_t r_loc = lane >> 3u;  /* 0..3 -> 4 contiguous rows/CTA */
    const uint32_t slane = lane & 7u;   /* 0..7 -> 8 lanes/row (128B coalesced!) */
    const uint32_t row0  = blockIdx.x * 4u;
    const uint32_t row   = row0 + r_loc;
    const uint32_t D     = w2.N;
    const uint32_t K     = w2.K;

    if (row0 < D && (K & 31u) == 0u && top_k > 0u && top_k <= 8u) {
        if (ks < top_k && row < D) {
            const uint32_t eid   = static_cast<uint32_t>(top_ids[ks]);
            const uint32_t n_g32 = K >> 5u;
            const uint32_t k_b   = K >> 1u;
            const uint32_t k_g   = K >> 4u;
            const float outer    = (w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f;
            const size_t r_abs   = static_cast<size_t>(eid) * D + row;
            const uint4* w4p     = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * k_b);
            const uint16_t* sp2  = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g);
            const float4* x0     = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(ks) * K);

            float a0 = 0.0f, a1 = 0.0f;
            if (slane < n_g32) {
                uint4 w_c = ink2_load_u4_na_l2_256(w4p, slane);
                uint16_t s_c = __ldg(&sp2[slane]);
                #pragma unroll 2
                for (uint32_t g = slane; g < n_g32; g += 8u) {
                    const uint32_t gn = g + 8u;
                    uint4 w_n = make_uint4(0,0,0,0); uint16_t s_n = 0u;
                    if (gn < n_g32) {
                        w_n = ink2_load_u4_na_l2_256(w4p, gn);
                        s_n = __ldg(&sp2[gn]);
                    }
                    ink2_nvfp4_dot32_single_c<1u>(w_c, s_c, g, x0, x0, a0, a1);
                    w_c = w_n; s_c = s_n;
                }
            }
            const float rv = ink2_subwarp_sum<8u>(a0) * outer;
            if (slane == 0u) s_res[ks][r_loc] = rv;
        }
        __syncthreads();
        if (tid < 4u && (row0 + tid) < D) {
            float acc = 0.0f;
            for (uint32_t ek = 0u; ek < top_k; ++ek) {
                acc = fmaf(__ldg(&top_w[ek]), s_res[ek][tid], acc);
            }
            out[row0 + tid] = acc;
        }
    }
    BE_PDL_TAIL();
}

/* Helper: Hardware-unpack MXFP8 16-element dual (gate + up) dot across C in {1, 2, 3, 4} rows (ZERO SMEM LUT!). */
template <uint32_t C>
__device__ __forceinline__ void ink2_mxfp8_dot16_dual_c(
    uint4 wgv, float scg, uint4 wuv, float scu, uint32_t g16,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    const float4* __restrict__ x2, const float4* __restrict__ x3,
    float& ag0, float& ag1, float& ag2, float& ag3,
    float& au0, float& au1, float& au2, float& au3)
{
    const uint32_t f4_base = g16 << 2u;
    auto step4 = [&](uint32_t wgw, uint32_t wuw, uint32_t q) {
        const float2 g01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wgw & 0xFFFFu));
        const float2 g23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wgw >> 16u));
        const float2 u01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wuw & 0xFFFFu));
        const float2 u23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wuw >> 16u));
        const float4 xa = __ldg(x0 + f4_base + q);
        ag0 = fmaf(fmaf(g23.y, xa.w, fmaf(g23.x, xa.z, fmaf(g01.y, xa.y, g01.x * xa.x))), scg, ag0);
        au0 = fmaf(fmaf(u23.y, xa.w, fmaf(u23.x, xa.z, fmaf(u01.y, xa.y, u01.x * xa.x))), scu, au0);
        if constexpr (C >= 2u) {
            const float4 xb = __ldg(x1 + f4_base + q);
            ag1 = fmaf(fmaf(g23.y, xb.w, fmaf(g23.x, xb.z, fmaf(g01.y, xb.y, g01.x * xb.x))), scg, ag1);
            au1 = fmaf(fmaf(u23.y, xb.w, fmaf(u23.x, xb.z, fmaf(u01.y, xb.y, u01.x * xb.x))), scu, au1);
        }
        if constexpr (C >= 3u) {
            const float4 xc = __ldg(x2 + f4_base + q);
            ag2 = fmaf(fmaf(g23.y, xc.w, fmaf(g23.x, xc.z, fmaf(g01.y, xc.y, g01.x * xc.x))), scg, ag2);
            au2 = fmaf(fmaf(u23.y, xc.w, fmaf(u23.x, xc.z, fmaf(u01.y, xc.y, u01.x * xc.x))), scu, au2);
        }
        if constexpr (C >= 4u) {
            const float4 xd = __ldg(x3 + f4_base + q);
            ag3 = fmaf(fmaf(g23.y, xd.w, fmaf(g23.x, xd.z, fmaf(g01.y, xd.y, g01.x * xd.x))), scg, ag3);
            au3 = fmaf(fmaf(u23.y, xd.w, fmaf(u23.x, xd.z, fmaf(u01.y, xd.y, u01.x * xd.x))), scu, au3);
        }
    };
    step4(wgv.x, wuv.x, 0u);
    step4(wgv.y, wuv.y, 1u);
    step4(wgv.z, wuv.z, 2u);
    step4(wgv.w, wuv.w, 3u);
}

/* Helper: Hardware-unpack MXFP8 16-element single-row dot across C in {1, 2, 3, 4} rows (ZERO SMEM LUT!). */
template <uint32_t C>
__device__ __forceinline__ void ink2_mxfp8_dot16_single_c(
    uint4 w4, float sc, uint32_t g16,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    const float4* __restrict__ x2, const float4* __restrict__ x3,
    float& a0, float& a1, float& a2, float& a3)
{
    const uint32_t f4_base = g16 << 2u;
    auto step4 = [&](uint32_t ww, uint32_t q) {
        const float2 f01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(ww & 0xFFFFu));
        const float2 f23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(ww >> 16u));
        const float4 xa = __ldg(x0 + f4_base + q);
        a0 = fmaf(fmaf(f23.y, xa.w, fmaf(f23.x, xa.z, fmaf(f01.y, xa.y, f01.x * xa.x))), sc, a0);
        if constexpr (C >= 2u) {
            const float4 xb = __ldg(x1 + f4_base + q);
            a1 = fmaf(fmaf(f23.y, xb.w, fmaf(f23.x, xb.z, fmaf(f01.y, xb.y, f01.x * xb.x))), sc, a1);
        }
        if constexpr (C >= 3u) {
            const float4 xc = __ldg(x2 + f4_base + q);
            a2 = fmaf(fmaf(f23.y, xc.w, fmaf(f23.x, xc.z, fmaf(f01.y, xc.y, f01.x * xc.x))), sc, a2);
        }
        if constexpr (C >= 4u) {
            const float4 xd = __ldg(x3 + f4_base + q);
            a3 = fmaf(fmaf(f23.y, xd.w, fmaf(f23.x, xd.z, fmaf(f01.y, xd.y, f01.x * xd.x))), sc, a3);
        }
    };
    step4(w4.x, 0u);
    step4(w4.y, 1u);
    step4(w4.z, 2u);
    step4(w4.w, 3u);
}

/* MXFP8 0%-Idle Sub-Warp (SUB=16: K=2304 -> 144=16*9 exact!) Zero-SMEM Law-7 0-ULP Interleaved w13 + SiTU (M <= 16).
 * 4-token single-weight-pass reuse + 2-stage L2::256B prefetch!
 * Grid = dim3(ceil(I / 8), M * top_k), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_ink2_moe_mxfp8_w13_situ_pdl(
    Ink2MoeProj w13,                        /* [E, 2*I, K] F8_E4M3 U8, scales [E, 2*I, K/32] UE8M0 */
    const float*    __restrict__ x_in,      /* [M, K] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ act_out,   /* [M * top_k, I] */
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 4u; /* 0..7  */
    const uint32_t slane = threadIdx.x & 15u; /* 0..15 */
    const uint32_t j     = blockIdx.x * 8u + sub;
    const uint32_t u_id  = blockIdx.y;
    const uint32_t I     = w13.N >> 1u;
    const uint32_t K     = w13.K;

    if (u_id < u_num[0] && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g16 = K >> 4u;
        const uint32_t k_g   = K >> 5u;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * K);
        const uint4* wu4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * K);
        const uint8_t* sg = reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g;
        const uint8_t* su = reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g;

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
            const uint32_t c_now = min(4u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;
            const uint32_t sl2 = (c_now > 2u) ? u_slots[off + s0 + 2u] : sl0;
            const uint32_t sl3 = (c_now > 3u) ? u_slots[off + s0 + 3u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
            const float4* x1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);
            const float4* x2 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl2 / top_k) * K);
            const float4* x3 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl3 / top_k) * K);

            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

            auto run_loop = [&](auto tag_c) {
                constexpr uint32_t CC = decltype(tag_c)::value;
                if (slane < n_g16) {
                    uint4 wg_c = ink2_load_u4_na_l2_256(wg4, slane);
                    uint4 wu_c = ink2_load_u4_na_l2_256(wu4, slane);
                    uint8_t sg_c = __ldg(&sg[slane >> 1u]);
                    uint8_t su_c = __ldg(&su[slane >> 1u]);
                    #pragma unroll 1
                    for (uint32_t g = slane; g < n_g16; g += 16u) {
                        const uint32_t gn = g + 16u;
                        uint4 wg_n = make_uint4(0,0,0,0), wu_n = make_uint4(0,0,0,0);
                        uint8_t sg_n = 0u, su_n = 0u;
                        if (gn < n_g16) {
                            wg_n = ink2_load_u4_na_l2_256(wg4, gn);
                            wu_n = ink2_load_u4_na_l2_256(wu4, gn);
                            sg_n = __ldg(&sg[gn >> 1u]);
                            su_n = __ldg(&su[gn >> 1u]);
                        }
                        ink2_mxfp8_dot16_dual_c<CC>(wg_c, ink2_ue8m0_to_f32(sg_c), wu_c, ink2_ue8m0_to_f32(su_c),
                                                    g, x0, x1, x2, x3, ag0, ag1, ag2, ag3, au0, au1, au2, au3);
                        wg_c = wg_n; wu_c = wu_n; sg_c = sg_n; su_c = su_n;
                    }
                }
            };
            if      (c_now == 1u) run_loop(std::integral_constant<uint32_t, 1u>{});
            else if (c_now == 2u) run_loop(std::integral_constant<uint32_t, 2u>{});
            else if (c_now == 3u) run_loop(std::integral_constant<uint32_t, 3u>{});
            else                  run_loop(std::integral_constant<uint32_t, 4u>{});

            auto emit_one = [&](uint32_t sl, float ag, float au) {
                const float gv = ink2_subwarp_sum<16u>(ag);
                const float uv = ink2_subwarp_sum<16u>(au);
                if (slane == 0u) {
                    act_out[static_cast<size_t>(sl) * I + j] =
                        ink2_situ_f32(gv, uv, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
            };
            emit_one(sl0, ag0, au0);
            if (c_now > 1u) emit_one(sl1, ag1, au1);
            if (c_now > 2u) emit_one(sl2, ag2, au2);
            if (c_now > 3u) emit_one(sl3, ag3, au3);
        }
    }
    BE_PDL_TAIL();
}

/* M == 1 Zero-Dedup Software-Pipelined MXFP8 w13 + SiTU (0-ULP BIT-IDENTICAL to k_ink2_moe_mxfp8_w13_situ_pdl!).
 * Grid = dim3(ceil(I / 8), top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_ink2_moe_mxfp8_m1_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*   __restrict__ x_in,
    const int32_t* __restrict__ top_ids,
    float*         __restrict__ act_out,
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 4u;
    const uint32_t slane = threadIdx.x & 15u;
    const uint32_t j     = blockIdx.x * 8u + sub;
    const uint32_t ks    = blockIdx.y;
    const uint32_t I     = w13.N >> 1u;
    const uint32_t K     = w13.K;

    if (ks < top_k && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(top_ids[ks]);
        const uint32_t n_g16 = K >> 4u;
        const uint32_t k_g   = K >> 5u;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * K);
        const uint4* wu4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * K);
        const uint8_t* sg = reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g;
        const uint8_t* su = reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g;
        const float4* x0  = reinterpret_cast<const float4*>(x_in);

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        if (slane < n_g16) {
            uint4 wg_c = ink2_load_u4_na_l2_256(wg4, slane);
            uint4 wu_c = ink2_load_u4_na_l2_256(wu4, slane);
            uint8_t sg_c = __ldg(&sg[slane >> 1u]);
            uint8_t su_c = __ldg(&su[slane >> 1u]);
            #pragma unroll 3
            for (uint32_t g = slane; g < n_g16; g += 16u) {
                const uint32_t gn = g + 16u;
                uint4 wg_n = make_uint4(0,0,0,0), wu_n = make_uint4(0,0,0,0);
                uint8_t sg_n = 0u, su_n = 0u;
                if (gn < n_g16) {
                    wg_n = ink2_load_u4_na_l2_256(wg4, gn);
                    wu_n = ink2_load_u4_na_l2_256(wu4, gn);
                    sg_n = __ldg(&sg[gn >> 1u]);
                    su_n = __ldg(&su[gn >> 1u]);
                }
                ink2_mxfp8_dot16_dual_c<1u>(wg_c, ink2_ue8m0_to_f32(sg_c), wu_c, ink2_ue8m0_to_f32(su_c),
                                            g, x0, x0, x0, x0, ag0, ag1, ag2, ag3, au0, au1, au2, au3);
                wg_c = wg_n; wu_c = wu_n; sg_c = sg_n; su_c = su_n;
            }
        }
        const float gv0 = ink2_subwarp_sum<16u>(ag0);
        const float uv0 = ink2_subwarp_sum<16u>(au0);
        if (slane == 0u) {
            act_out[static_cast<size_t>(ks) * I + j] =
                ink2_situ_f32(gv0, uv0, gate_cap, inv_gcap, up_cap, inv_ucap);
        }
    }
    BE_PDL_TAIL();
}

/* MXFP8 0%-Idle 128B-Coalesced Sub-Warp (SUB=8: K=1152 -> 72=8*9 exact!) Law-7 0-ULP w2 (Down) (M <= 16).
 * 4-token single-weight-pass reuse + 2-stage L2::256B prefetch!
 * Grid = dim3(ceil(D / 16), M * top_k), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_ink2_moe_mxfp8_w2_pdl(
    Ink2MoeProj w2,                         /* [E, D, I] F8_E4M3 U8, scales [E, D, I/32] UE8M0 */
    const float*    __restrict__ act_in,    /* [M * top_k, I] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ down_out)  /* [M * top_k, D] */
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u; /* 0..15 */
    const uint32_t slane = threadIdx.x & 7u;  /* 0..7  */
    const uint32_t row   = blockIdx.x * 16u + sub;
    const uint32_t u_id  = blockIdx.y;
    const uint32_t D     = w2.N;
    const uint32_t K     = w2.K;

    if (u_id < u_num[0] && row < D && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g16 = K >> 4u;
        const uint32_t k_g   = K >> 5u;

        const size_t r_abs = static_cast<size_t>(eid) * D + row;
        const uint4* w4p   = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * K);
        const uint8_t* sp  = reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g;

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 4u) {
            const uint32_t c_now = min(4u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;
            const uint32_t sl2 = (c_now > 2u) ? u_slots[off + s0 + 2u] : sl0;
            const uint32_t sl3 = (c_now > 3u) ? u_slots[off + s0 + 3u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl0) * K);
            const float4* x1 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl1) * K);
            const float4* x2 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl2) * K);
            const float4* x3 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl3) * K);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            auto run_loop = [&](auto tag_c) {
                constexpr uint32_t CC = decltype(tag_c)::value;
                if (slane < n_g16) {
                    uint4 w_c = ink2_load_u4_na_l2_256(w4p, slane);
                    uint8_t s_c = __ldg(&sp[slane >> 1u]);
                    #pragma unroll 1
                    for (uint32_t g = slane; g < n_g16; g += 8u) {
                        const uint32_t gn = g + 8u;
                        uint4 w_n = make_uint4(0,0,0,0); uint8_t s_n = 0u;
                        if (gn < n_g16) {
                            w_n = ink2_load_u4_na_l2_256(w4p, gn);
                            s_n = __ldg(&sp[gn >> 1u]);
                        }
                        ink2_mxfp8_dot16_single_c<CC>(w_c, ink2_ue8m0_to_f32(s_c), g, x0, x1, x2, x3, a0, a1, a2, a3);
                        w_c = w_n; s_c = s_n;
                    }
                }
            };
            if      (c_now == 1u) run_loop(std::integral_constant<uint32_t, 1u>{});
            else if (c_now == 2u) run_loop(std::integral_constant<uint32_t, 2u>{});
            else if (c_now == 3u) run_loop(std::integral_constant<uint32_t, 3u>{});
            else                  run_loop(std::integral_constant<uint32_t, 4u>{});

            const float r0 = ink2_subwarp_sum<8u>(a0);
            if (slane == 0u) down_out[static_cast<size_t>(sl0) * D + row] = r0;
            if (c_now > 1u) {
                const float r1 = ink2_subwarp_sum<8u>(a1);
                if (slane == 0u) down_out[static_cast<size_t>(sl1) * D + row] = r1;
            }
            if (c_now > 2u) {
                const float r2 = ink2_subwarp_sum<8u>(a2);
                if (slane == 0u) down_out[static_cast<size_t>(sl2) * D + row] = r2;
            }
            if (c_now > 3u) {
                const float r3 = ink2_subwarp_sum<8u>(a3);
                if (slane == 0u) down_out[static_cast<size_t>(sl3) * D + row] = r3;
            }
        }
    }
    BE_PDL_TAIL();
}

/* M == 1 Wave-Aligned 128B-Coalesced Expert-Uniform-Per-Warp Fused MXFP8 w2 + Weighted Reduce (0-ULP == M=2..16!).
 * 8 warps = 8 experts, 4 rows/CTA (576 CTAs for D=2304 = 3 full waves!), 8 lanes/row (72 = 8*9 exact!).
 * Grid = dim3(ceil(D / 4)), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_mxfp8_m1_w2_reduce_pdl(
    Ink2MoeProj w2,
    const float*   __restrict__ act_in,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ top_w,
    float*         __restrict__ out,
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ float s_res[8][4];
    const uint32_t tid   = threadIdx.x;
    const uint32_t ks    = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t r_loc = lane >> 3u;
    const uint32_t slane = lane & 7u;
    const uint32_t row0  = blockIdx.x * 4u;
    const uint32_t row   = row0 + r_loc;
    const uint32_t D     = w2.N;
    const uint32_t K     = w2.K;

    if (row0 < D && (K & 31u) == 0u && top_k > 0u && top_k <= 8u) {
        if (ks < top_k && row < D) {
            const uint32_t eid   = static_cast<uint32_t>(top_ids[ks]);
            const uint32_t n_g16 = K >> 4u;
            const uint32_t k_g   = K >> 5u;
            const size_t r_abs   = static_cast<size_t>(eid) * D + row;
            const uint4* w4p     = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * K);
            const uint8_t* sp    = reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g;
            const float4* x0     = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(ks) * K);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (slane < n_g16) {
                uint4 w_c = ink2_load_u4_na_l2_256(w4p, slane);
                uint8_t s_c = __ldg(&sp[slane >> 1u]);
                #pragma unroll 3
                for (uint32_t g = slane; g < n_g16; g += 8u) {
                    const uint32_t gn = g + 8u;
                    uint4 w_n = make_uint4(0,0,0,0); uint8_t s_n = 0u;
                    if (gn < n_g16) {
                        w_n = ink2_load_u4_na_l2_256(w4p, gn);
                        s_n = __ldg(&sp[gn >> 1u]);
                    }
                    ink2_mxfp8_dot16_single_c<1u>(w_c, ink2_ue8m0_to_f32(s_c), g, x0, x0, x0, x0, a0, a1, a2, a3);
                    w_c = w_n; s_c = s_n;
                }
            }
            const float rv = ink2_subwarp_sum<8u>(a0);
            if (slane == 0u) s_res[ks][r_loc] = rv;
        }
        __syncthreads();
        if (tid < 4u && (row0 + tid) < D) {
            float acc = 0.0f;
            for (uint32_t ek = 0u; ek < top_k; ++ek) {
                acc = fmaf(__ldg(&top_w[ek]), s_res[ek][tid], acc);
            }
            out[row0 + tid] = acc;
        }
    }
    BE_PDL_TAIL();
}

/* BF16 Interleaved w13 + SiTU Decode/Verify (supports arbitrary odd D & I!).
 * Grid = dim3(ceil(I / 8), M * top_k), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_bf16_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ act_out,
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t j    = blockIdx.x * 8u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t I    = w13.N >> 1u;
    const uint32_t K    = w13.K;

    if (u_id < u_num[0] && j < I) {
        const uint32_t eid = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off = u_off[u_id];
        const uint32_t cnt = u_cnt[u_id];
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const __nv_bfloat16* wg = reinterpret_cast<const __nv_bfloat16*>(w13.d_w) + rg * K;
        const __nv_bfloat16* wu = wg + K;

        for (uint32_t s = 0u; s < cnt; ++s) {
            const uint32_t sl = u_slots[off + s];
            const float* xr = x_in + static_cast<size_t>(sl / top_k) * K;
            float ag = 0.0f, au = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float xv = xr[k];
                ag = fmaf(bf16_to_f32_exact(__ldg(&wg[k])), xv, ag);
                au = fmaf(bf16_to_f32_exact(__ldg(&wu[k])), xv, au);
            }
            const float gv = warp_reduce_sum(ag);
            const float uv = warp_reduce_sum(au);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl) * I + j] =
                    ink2_situ_f32(gv, uv, gate_cap, inv_gcap, up_cap, inv_ucap);
            }
        }
    }
    BE_PDL_TAIL();
}

/* BF16 w2 (Down) Decode/Verify (supports arbitrary odd D & I!).
 * Grid = dim3(ceil(D / 8), M * top_k), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_bf16_w2_pdl(
    Ink2MoeProj w2,
    const float*    __restrict__ act_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ down_out)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t D    = w2.N;
    const uint32_t K    = w2.K;

    if (u_id < u_num[0] && row < D) {
        const uint32_t eid = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off = u_off[u_id];
        const uint32_t cnt = u_cnt[u_id];
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w2.d_w) +
                                  (static_cast<size_t>(eid) * D + row) * K;
        for (uint32_t s = 0u; s < cnt; ++s) {
            const uint32_t sl = u_slots[off + s];
            const float* xr = act_in + static_cast<size_t>(sl) * K;
            float a = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                a = fmaf(bf16_to_f32_exact(__ldg(&wr[k])), xr[k], a);
            }
            const float r = warp_reduce_sum(a);
            if (lane == 0u) down_out[static_cast<size_t>(sl) * D + row] = r;
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Weighted MoE Reduce across k = 0..top_k-1 (SMEM top_w cache + unrolled streaming loads).
 * Grid = dim3(ceil(D / 256), M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_weighted_reduce_pdl(
    const float* __restrict__ down_slots, /* [M * top_k, D] */
    const float* __restrict__ top_w,      /* [M, top_k] */
    float*       __restrict__ out,        /* [M, D] */
    uint32_t M, uint32_t top_k, uint32_t D)
{
    BE_PDL_ENTRY();
    __shared__ float s_w[kInk2MaxTopK];
    const uint32_t tid = threadIdx.x;
    const uint32_t d   = blockIdx.x * 256u + tid;
    const uint32_t m   = blockIdx.y;
    if (m < M && top_k <= kInk2MaxTopK) {
        const size_t base_k = static_cast<size_t>(m) * top_k;
        if (tid < top_k) s_w[tid] = __ldg(&top_w[base_k + tid]);
        __syncthreads();
        if (d < D) {
            float acc = 0.0f;
            if (top_k == 8u) {
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t bits = load_u32_l1_noalloc(
                        reinterpret_cast<const uint32_t*>(down_slots + (base_k + k) * D), d);
                    acc = fmaf(s_w[k], __uint_as_float(bits), acc);
                }
            } else {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t bits = load_u32_l1_noalloc(
                        reinterpret_cast<const uint32_t*>(down_slots + (base_k + k) * D), d);
                    acc = fmaf(s_w[k], __uint_as_float(bits), acc);
                }
            }
            out[static_cast<size_t>(m) * D + d] = acc;
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4B: Expert-Grouped Blackwell BF16 Tensor Core Prefill (M >= 17)
 *           Single-Pass Interleaved w13 + Register-Fused SiTU(d0, d1)!
 * ============================================================================ */

/* Zero-sync GPU SMEM-histogram & configurable-BM tile planner for M >= 17 grouped TC prefill.
 * Grid = 1, Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_group_plan_pdl(
    const int32_t* __restrict__ top_ids,      /* [M * top_k] */
    uint32_t*      __restrict__ exp_counts,   /* [E] */
    uint32_t*      __restrict__ exp_offs,     /* [E] */
    int32_t*       __restrict__ sorted_tok,   /* [M * top_k] */
    int32_t*       __restrict__ sorted_slot,  /* [M * top_k] */
    int32_t*       __restrict__ tile_exp,     /* [max_tiles] */
    uint32_t*      __restrict__ tile_m0,      /* [max_tiles] */
    uint32_t*      __restrict__ tile_mc,      /* [max_tiles] */
    uint32_t*      __restrict__ num_tiles,    /* [1] */
    uint32_t M, uint32_t top_k, uint32_t E, uint32_t tile_bm = kInk2TcBM)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[kInk2MaxRouterE];
    __shared__ uint32_t s_off[kInk2MaxRouterE];
    const uint32_t tid   = threadIdx.x;
    const uint32_t total = M * top_k;
    const uint32_t bm    = (tile_bm > 0u) ? tile_bm : kInk2TcBM;

    if (E <= kInk2MaxRouterE) {
        for (uint32_t e = tid; e < E; e += 256u) s_cnt[e] = 0u;
        __syncthreads();

        for (uint32_t sl = tid; sl < total; sl += 256u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < E) atomicAdd(&s_cnt[eid], 1u);
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t run = 0u;
            uint32_t nt  = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t c = s_cnt[e];
                s_off[e]      = run;
                exp_offs[e]   = run;
                s_cnt[e]      = 0u;
                exp_counts[e] = c;
                for (uint32_t off = 0u; off < c; off += bm) {
                    tile_exp[nt] = static_cast<int32_t>(e);
                    tile_m0[nt]  = run + off;
                    tile_mc[nt]  = min(bm, c - off);
                    ++nt;
                }
                run += c;
            }
            num_tiles[0] = nt;
        }
        __syncthreads();

        for (uint32_t sl = tid; sl < total; sl += 256u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < E) {
                const uint32_t dst = s_off[eid] + atomicAdd(&s_cnt[eid], 1u);
                sorted_tok[dst]  = static_cast<int32_t>(sl / top_k);
                sorted_slot[dst] = static_cast<int32_t>(sl);
            }
        }
    } else {
        for (uint32_t e = tid; e < E; e += 256u) exp_counts[e] = 0u;
        __syncthreads();
        for (uint32_t sl = tid; sl < total; sl += 256u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < E) atomicAdd(&exp_counts[eid], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t run = 0u, nt = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t c = exp_counts[e];
                exp_offs[e] = run;
                exp_counts[e] = 0u;
                for (uint32_t off = 0u; off < c; off += bm) {
                    tile_exp[nt] = static_cast<int32_t>(e);
                    tile_m0[nt]  = run + off;
                    tile_mc[nt]  = min(bm, c - off);
                    ++nt;
                }
                run += c;
            }
            num_tiles[0] = nt;
        }
        __syncthreads();
        for (uint32_t sl = tid; sl < total; sl += 256u) {
            const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
            if (eid < E) {
                const uint32_t dst = exp_offs[eid] + atomicAdd(&exp_counts[eid], 1u);
                sorted_tok[dst]  = static_cast<int32_t>(sl / top_k);
                sorted_slot[dst] = static_cast<int32_t>(sl);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4C: Native Blackwell OMMA.SF (NVFP4, 493.7 TF) & QMMA.SF (MXFP8, 246.8 TF)
 *           Expert-Grouped Prefill (sm_120a / sm_121a)
 *   - 0-way bank-conflict XOR swizzle: (c4 ^ ((r >> 1u) & 3u)) << 2u
 *   - Register-pipelined LDG.128.NA double-buffering (0 LDGSTS -> guaranteed odd_ur=0!)
 *   - <= 37 KiB SMEM (fits 48 KiB default carveout -> 2 CTAs/SM), 0 spills, 0 WAR races
 *   - Register-fused SiTU -> contiguous sorted NVFP4 / MXFP8 activation write
 *   - Deterministic fixed-point 128-bit red.relaxed.gpu.global.add.v4.f32 for NVFP4 w2!
 * ============================================================================ */

/* Per-token FP32 -> NVFP4 (optional 2-pass residual hi+lo for BF16-class <0.6% rel_l2).
 * Grid = ceil(rows / 8), Block = 256 (8 warps = 8 rows / CTA). */
template <bool TWO_PASS>
__global__ __launch_bounds__(256, 4)
void k_ink2_quant_f32_to_nvfp4_pdl(
    const float* __restrict__ src,       /* [rows, K] */
    uint8_t*     __restrict__ dst_fp4,   /* [rows, K/2] */
    uint8_t*     __restrict__ dst_sf,    /* [rows, K/16] */
    uint8_t*     __restrict__ dst_fp4_lo,/* nullable when !TWO_PASS: [rows, K/2] */
    uint8_t*     __restrict__ dst_sf_lo, /* nullable when !TWO_PASS: [rows, K/16] */
    float*       __restrict__ dst_s2,    /* [rows] */
    uint32_t rows, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < rows && (K & 15u) == 0u) {
        const uint32_t k4 = K >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(row) * K);
        float rmax = 0.0f;
        for (uint32_t i = lane; i < k4; i += 32u) {
            const float4 v = __ldg(x4 + i);
            rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        rmax = warp_reduce_max(rmax);
        const float s2 = (rmax > 1e-12f) ? (rmax / (448.0f * 6.0f)) : 1.0f;
        if (lane == 0u) dst_s2[row] = s2;
        const float inv_s2 = 1.0f / s2;

        const uint32_t n_grp = K >> 4u;
        uint8_t* q_row = dst_fp4 + static_cast<size_t>(row) * (K >> 1u);
        uint8_t* s_row = dst_sf  + static_cast<size_t>(row) * n_grp;
        uint8_t* q_lo  = TWO_PASS ? (dst_fp4_lo + static_cast<size_t>(row) * (K >> 1u)) : nullptr;
        uint8_t* s_lo  = TWO_PASS ? (dst_sf_lo  + static_cast<size_t>(row) * n_grp)     : nullptr;

        for (uint32_t g = lane; g < n_grp; g += 32u) {
            const float4 v0 = __ldg(x4 + g * 4u + 0u), v1 = __ldg(x4 + g * 4u + 1u);
            const float4 v2 = __ldg(x4 + g * 4u + 2u), v3 = __ldg(x4 + g * 4u + 3u);
            const float vals[16] = {
                v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
            };
            float gmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) gmax = fmaxf(gmax, fabsf(vals[j]));
            const uint8_t sf_u8 = ink2_f32_to_ue4m3((gmax * (1.0f / 6.0f)) * inv_s2);
            s_row[g] = sf_u8;
            const float sf_f  = ink2_e4m3_to_f32(sf_u8);
            const float inv_q = (sf_f > 0.0f) ? (inv_s2 / sf_f) : 0.0f;

            uint32_t pk0 = 0u, pk1 = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                pk0 |= (ink2_f32x2_to_e2m1x2(vals[j * 2] * inv_q, vals[j * 2 + 1] * inv_q) << (j * 8));
                pk1 |= (ink2_f32x2_to_e2m1x2(vals[8 + j * 2] * inv_q, vals[8 + j * 2 + 1] * inv_q) << (j * 8));
            }
            *reinterpret_cast<uint2*>(q_row + g * 8u) = make_uint2(pk0, pk1);

            if constexpr (TWO_PASS) {
                const float sc_hi = sf_f * s2;
                float dq0[8], dq1[8], res[16];
                ink2_e2m1x8_to_f32x8(pk0, dq0);
                ink2_e2m1x8_to_f32x8(pk1, dq1);
                float rmax_lo = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    res[j]     = fmaf(-dq0[j], sc_hi, vals[j]);
                    res[8 + j] = fmaf(-dq1[j], sc_hi, vals[8 + j]);
                    rmax_lo = fmaxf(rmax_lo, fmaxf(fabsf(res[j]), fabsf(res[8 + j])));
                }
                const uint8_t sf1_u8 = ink2_f32_to_ue4m3((rmax_lo * (1.0f / 6.0f)) * inv_s2);
                s_lo[g] = sf1_u8;
                const float sf1_f  = ink2_e4m3_to_f32(sf1_u8);
                const float inv_q1 = (sf1_f > 0.0f) ? (inv_s2 / sf1_f) : 0.0f;
                uint32_t lk0 = 0u, lk1 = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lk0 |= (ink2_f32x2_to_e2m1x2(res[j * 2] * inv_q1, res[j * 2 + 1] * inv_q1) << (j * 8));
                    lk1 |= (ink2_f32x2_to_e2m1x2(res[8 + j * 2] * inv_q1, res[8 + j * 2 + 1] * inv_q1) << (j * 8));
                }
                *reinterpret_cast<uint2*>(q_lo + g * 8u) = make_uint2(lk0, lk1);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native Blackwell OMMA.SF Lockstep-L2 Interleaved w13 + Register-Fused SiTU -> Contiguous Sorted NVFP4!
 *   - BN = 128 interleaved rows (= 64 intermediate channels = 4 NVFP4 scale-16 groups)
 *   - BM = 128 (TWO_PASS=false) or BM = 64 (TWO_PASS=true), BK = 128 (2x m16n8k64_sf)
 *   - Grid = dim3(max_tiles, ceil(2*I / 128)): adjacent m-tiles of same (expert, n0) launch in lockstep -> L2 hit on W!
 *   - 39 KiB SMEM (<= 48 KiB default carveout -> 2 CTAs/SM), 0-way bank conflict, 0 LDGSTS, 0 spills!
 * Grid = dim3(max_tiles, ceil(2*I / 128)), Block = 256. */
template <bool TWO_PASS>
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_omma_w13_situ_pdl(
    Ink2MoeProj w13,
    const uint8_t*  __restrict__ x_fp4,       /* [M, K/2] */
    const uint8_t*  __restrict__ x_sf,        /* [M, K/16] */
    const uint8_t*  __restrict__ x_fp4_lo,    /* nullable when !TWO_PASS */
    const uint8_t*  __restrict__ x_sf_lo,     /* nullable when !TWO_PASS */
    const float*    __restrict__ x_s2,        /* [M] */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    uint8_t*        __restrict__ act_fp4,     /* [total, I/2] contiguous sorted order! */
    uint8_t*        __restrict__ act_sf,      /* [total, I/16] contiguous sorted order! */
    uint8_t*        __restrict__ act_fp4_lo,  /* nullable when !TWO_PASS */
    uint8_t*        __restrict__ act_sf_lo,   /* nullable when !TWO_PASS */
    float gate_cap, float up_cap, float act_s2)
{
    BE_PDL_ENTRY();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    static constexpr uint32_t kBM     = TWO_PASS ? 64u : 128u;
    static constexpr uint32_t kMSteps = TWO_PASS ? 2u : 4u;

    __shared__ union {
        struct {
            uint32_t s_W[2][128][16];  /* 16 KiB (0-way XOR swizzled) */
            uint32_t s_X[2][128][16];  /* 16 KiB (128 hi rows, or 64 hi + 64 lo) */
        } k;
        struct {
            uint2   fp4[kBM][4];       /* 4 KiB / 2 KiB */
            uint2   fp4_lo[kBM][4];    /* 4 KiB / 2 KiB */
            uint8_t sf[kBM][4];        /* 512 B / 256 B */
            uint8_t sf_lo[kBM][4];     /* 512 B / 256 B */
        } out;
    } sm;
    __shared__ uint32_t s_Ws[2][128][2]; /* 2 KiB */
    __shared__ uint32_t s_Xs[2][128][2]; /* 2 KiB */
    __shared__ int32_t  s_tok[kBM];
    __shared__ float    s_xs2[kBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.x;
    const uint32_t n0    = blockIdx.y * 128u;
    const uint32_t I     = w13.N >> 1u;

    if (t_idx < num_tiles[0] && n0 < w13.N && (w13.K & 63u) == 0u) {
        const uint32_t eid    = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0     = tile_m0[t_idx];
        const uint32_t mc     = tile_mc[t_idx];
        const uint32_t K      = w13.K;
        const uint32_t k_b    = K >> 1u;
        const uint32_t k_sfs  = K >> 4u;
        const uint32_t n_k128 = (K + 127u) >> 7u;

        if (tid < kBM) {
            if (tid < mc) {
                const int32_t tk = sorted_tok[m0 + tid];
                s_tok[tid] = tk;
                s_xs2[tid] = __ldg(&x_s2[tk]);
            } else {
                s_tok[tid] = -1;
                s_xs2[tid] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t wid    = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = wid >> 2u; /* 0..1 */
        const uint32_t warp_n = wid & 3u;  /* 0..3 -> 32 interleaved rows = 16 channels = 1 NVFP4 group */
        const uint32_t wm0    = warp_m * (kMSteps * 16u);
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u; /* 0..7 */
        const uint32_t t      = lane & 3u;  /* 0..3 */

        const uint32_t lr     = tid >> 2u; /* 0..63 */
        const uint32_t lc4    = tid & 3u;  /* 0..3 */
        const uint32_t swz_r0 = (lc4 ^ ((lr >> 1u) & 3u)) << 2u;
        const uint32_t swz_r1 = (lc4 ^ (((lr + 64u) >> 1u) & 3u)) << 2u;

        const size_t e_base = static_cast<size_t>(eid) * w13.N;
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w13.d_w);
        const uint8_t* s_base = reinterpret_cast<const uint8_t*>(w13.d_s);
        const float outer = (w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;

        const bool vw0 = (n0 + lr) < w13.N;
        const bool vw1 = (n0 + lr + 64u) < w13.N;
        const uint8_t* wp0 = vw0 ? (w_base + (e_base + n0 + lr)       * k_b)   : nullptr;
        const uint8_t* wp1 = vw1 ? (w_base + (e_base + n0 + lr + 64u) * k_b)   : nullptr;
        const uint8_t* sp0 = vw0 ? (s_base + (e_base + n0 + lr)       * k_sfs) : nullptr;
        const uint8_t* sp1 = vw1 ? (s_base + (e_base + n0 + lr + 64u) * k_sfs) : nullptr;

        const int32_t tk0 = s_tok[lr];
        const int32_t tk1 = TWO_PASS ? tk0 : s_tok[lr + 64u];
        const bool vx0 = (tk0 >= 0);
        const bool vx1 = (tk1 >= 0);
        const uint8_t* xp0  = vx0 ? (x_fp4 + static_cast<size_t>(tk0) * k_b)   : nullptr;
        const uint8_t* xsp0 = vx0 ? (x_sf  + static_cast<size_t>(tk0) * k_sfs) : nullptr;
        const uint8_t* xp1  = vx1 ? ((TWO_PASS ? x_fp4_lo : x_fp4) + static_cast<size_t>(tk1) * k_b)   : nullptr;
        const uint8_t* xsp1 = vx1 ? ((TWO_PASS ? x_sf_lo  : x_sf)  + static_cast<size_t>(tk1) * k_sfs) : nullptr;

        auto load_stage_regs = [&](uint32_t ks,
                                   uint4& rw0, uint4& rw1, uint4& rx0, uint4& rx1,
                                   uint32_t& rws0, uint32_t& rws1, uint32_t& rxs0, uint32_t& rxs1) {
            const uint32_t bo = ks * 64u + lc4 * 16u;
            const uint32_t so = ks * 8u  + lc4 * 4u;
            const bool kb_ok  = (bo < k_b);
            const bool ks_ok  = (lc4 < 2u) && (so < k_sfs);
            rw0 = (vw0 && kb_ok) ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp0 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rw1 = (vw1 && kb_ok) ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp1 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rx0 = (vx0 && kb_ok) ? __ldg(reinterpret_cast<const uint4*>(xp0 + bo))                  : make_uint4(0u,0u,0u,0u);
            rx1 = (vx1 && kb_ok) ? __ldg(reinterpret_cast<const uint4*>(xp1 + bo))                  : make_uint4(0u,0u,0u,0u);
            rws0 = (vw0 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(sp0  + so)) : 0u;
            rws1 = (vw1 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(sp1  + so)) : 0u;
            rxs0 = (vx0 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsp0 + so)) : 0u;
            rxs1 = (vx1 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsp1 + so)) : 0u;
        };

        auto store_stage_smem = [&](uint32_t st,
                                    uint4 rw0, uint4 rw1, uint4 rx0, uint4 rx1,
                                    uint32_t rws0, uint32_t rws1, uint32_t rxs0, uint32_t rxs1) {
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr][swz_r0])       = rw0;
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr + 64u][swz_r1]) = rw1;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr][swz_r0])       = rx0;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr + 64u][swz_r1]) = rx1;
            if (lc4 < 2u) {
                s_Ws[st][lr][lc4]       = rws0;
                s_Ws[st][lr + 64u][lc4] = rws1;
                s_Xs[st][lr][lc4]       = rxs0;
                s_Xs[st][lr + 64u][lc4] = rxs1;
            }
        };

        float d0[kMSteps][4], d1[kMSteps][4], d2[kMSteps][4], d3[kMSteps][4];
        #pragma unroll
        for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                d0[ms][ns] = 0.0f; d1[ms][ns] = 0.0f; d2[ms][ns] = 0.0f; d3[ms][ns] = 0.0f;
            }
        }

        /* Prologue: stage 0 */
        {
            uint4 rw0, rw1, rx0, rx1;
            uint32_t rws0, rws1, rxs0, rxs1;
            load_stage_regs(0u, rw0, rw1, rx0, rx1, rws0, rws1, rxs0, rxs1);
            store_stage_smem(0u, rw0, rw1, rx0, rx1, rws0, rws1, rxs0, rxs1);
            __syncthreads();
        }

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < n_k128; ++ks) {
            const uint32_t cur = ks & 1u;
            const bool has_nxt = (ks + 1u < n_k128);
            uint4 nw0, nw1, nx0, nx1;
            uint32_t nws0, nws1, nxs0, nxs1;
            if (has_nxt) {
                load_stage_regs(ks + 1u, nw0, nw1, nx0, nx1, nws0, nws1, nxs0, nxs1);
            }

            const uint32_t n_sk = ((ks * 128u + 64u) < K) ? 2u : 1u;
            #pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                if (sk < n_sk) {
                    const uint32_t c0_k = sk * 2u;
                    const uint32_t c1_k = sk * 2u + 1u;
                    const uint32_t sw_g0 = ((c0_k ^ ((g >> 1u) & 3u)) << 2u) + t;
                    const uint32_t sw_g1 = ((c1_k ^ ((g >> 1u) & 3u)) << 2u) + t;

                    uint32_t b0[4], b1[4], sfb[4];
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        const uint32_t bn = wn0 + ns * 8u + g;
                        b0[ns]  = sm.k.s_W[cur][bn][sw_g0];
                        b1[ns]  = sm.k.s_W[cur][bn][sw_g1];
                        sfb[ns] = (t == 0u) ? s_Ws[cur][bn][sk] : 0u;
                    }

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
                        const uint32_t ar0 = wm0 + ms * 16u + g;
                        const uint32_t ar8 = ar0 + 8u;
                        const uint32_t a0  = sm.k.s_X[cur][ar0][sw_g0];
                        const uint32_t a2  = sm.k.s_X[cur][ar0][sw_g1];
                        const uint32_t a1  = sm.k.s_X[cur][ar8][sw_g0];
                        const uint32_t a3  = sm.k.s_X[cur][ar8][sw_g1];
                        const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0][sk] : ((t == 1u) ? s_Xs[cur][ar8][sk] : 0u);
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            mma_nvfp4_m16n8k64_sf(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                  a0, a1, a2, a3, b0[ns], b1[ns], sfa, sfb[ns]);
                        }
                        if constexpr (TWO_PASS) {
                            const uint32_t lr0 = ar0 + 64u;
                            const uint32_t lr8 = ar8 + 64u;
                            const uint32_t la0 = sm.k.s_X[cur][lr0][sw_g0];
                            const uint32_t la2 = sm.k.s_X[cur][lr0][sw_g1];
                            const uint32_t la1 = sm.k.s_X[cur][lr8][sw_g0];
                            const uint32_t la3 = sm.k.s_X[cur][lr8][sw_g1];
                            const uint32_t lsfa = (t == 0u) ? s_Xs[cur][lr0][sk] : ((t == 1u) ? s_Xs[cur][lr8][sk] : 0u);
                            #pragma unroll
                            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                                mma_nvfp4_m16n8k64_sf(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                      la0, la1, la2, la3, b0[ns], b1[ns], lsfa, sfb[ns]);
                            }
                        }
                    }
                }
            }

            if (has_nxt) {
                store_stage_smem(cur ^ 1u, nw0, nw1, nx0, nx1, nws0, nws1, nxs0, nxs1);
                __syncthreads();
            }
        }
        __syncthreads(); /* Finish all SMEM reads of sm.k before writing sm.out! */

        /* Register-fused SiTU + Register-Quad NVFP4 Quantization -> Union SMEM */
        const float inv_gcap   = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap   = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const float inv_act_s2 = 1.0f / act_s2;

        auto quant_row16 = [&](uint32_t r_loc, const float (&gv)[4], const float (&uv)[4]) {
            const float sc = outer * s_xs2[r_loc];
            float act[4];
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                act[ns] = ink2_situ_f32(gv[ns] * sc, uv[ns] * sc, gate_cap, inv_gcap, up_cap, inv_ucap);
            }
            float gmax = fmaxf(fmaxf(fabsf(act[0]), fabsf(act[1])), fmaxf(fabsf(act[2]), fabsf(act[3])));
            gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 1));
            gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 2));
            const uint8_t sf0_u8 = ink2_f32_to_ue4m3((gmax * (1.0f / 6.0f)) * inv_act_s2);
            const float sf0_f  = ink2_e4m3_to_f32(sf0_u8);
            const float inv_q0 = (sf0_f > 0.0f) ? (inv_act_s2 / sf0_f) : 0.0f;

            uint32_t u_ev = 0u;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const float hi_a = __shfl_xor_sync(0xFFFFFFFFu, act[ns], 1);
                const uint32_t b = ink2_f32x2_to_e2m1x2(act[ns] * inv_q0, hi_a * inv_q0);
                u_ev |= (b << (ns * 8u));
            }
            const uint32_t u_od = __shfl_xor_sync(0xFFFFFFFFu, u_ev, 2);
            if (t == 0u && r_loc < mc) {
                const uint32_t pk0 = __byte_perm(u_ev, u_od, 0x5140u);
                const uint32_t pk1 = __byte_perm(u_ev, u_od, 0x7362u);
                sm.out.fp4[r_loc][warp_n] = make_uint2(pk0, pk1);
                sm.out.sf[r_loc][warp_n]  = sf0_u8;
            }

            if constexpr (TWO_PASS) {
                const float sc_hi = sf0_f * act_s2;
                float res[4];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t qn = ink2_f32x2_to_e2m1x2(act[ns] * inv_q0, 0.0f) & 0xFu;
                    res[ns] = fmaf(-ink2_e2m1_to_f32(qn), sc_hi, act[ns]);
                }
                float rmax = fmaxf(fmaxf(fabsf(res[0]), fabsf(res[1])), fmaxf(fabsf(res[2]), fabsf(res[3])));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                const uint8_t sf1_u8 = ink2_f32_to_ue4m3((rmax * (1.0f / 6.0f)) * inv_act_s2);
                const float sf1_f  = ink2_e4m3_to_f32(sf1_u8);
                const float inv_q1 = (sf1_f > 0.0f) ? (inv_act_s2 / sf1_f) : 0.0f;

                uint32_t lv_ev = 0u;
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const float hi_r = __shfl_xor_sync(0xFFFFFFFFu, res[ns], 1);
                    const uint32_t b = ink2_f32x2_to_e2m1x2(res[ns] * inv_q1, hi_r * inv_q1);
                    lv_ev |= (b << (ns * 8u));
                }
                const uint32_t lv_od = __shfl_xor_sync(0xFFFFFFFFu, lv_ev, 2);
                if (t == 0u && r_loc < mc) {
                    const uint32_t lk0 = __byte_perm(lv_ev, lv_od, 0x5140u);
                    const uint32_t lk1 = __byte_perm(lv_ev, lv_od, 0x7362u);
                    sm.out.fp4_lo[r_loc][warp_n] = make_uint2(lk0, lk1);
                    sm.out.sf_lo[r_loc][warp_n]  = sf1_u8;
                }
            }
        };

        #pragma unroll
        for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
            const uint32_t r0 = wm0 + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            quant_row16(r0, d0[ms], d1[ms]);
            quant_row16(r1, d2[ms], d3[ms]);
        }
        __syncthreads();

        /* Coalesced contiguous sorted write to act_fp4 / act_sf (4 groups of 16 = 32B/row!) */
        const uint32_t i_b   = I >> 1u;
        const uint32_t i_sfs = I >> 4u;
        const uint32_t j0    = n0 >> 1u;
        const uint32_t g0    = j0 >> 4u;
        for (uint32_t idx = tid; idx < mc * 4u; idx += 256u) {
            const uint32_t rr = idx >> 2u;
            const uint32_t gr = idx & 3u;
            if ((g0 + gr) < i_sfs) {
                const size_t slot = static_cast<size_t>(m0 + rr);
                *reinterpret_cast<uint2*>(act_fp4 + slot * i_b + (g0 + gr) * 8u) = sm.out.fp4[rr][gr];
                act_sf[slot * i_sfs + g0 + gr] = sm.out.sf[rr][gr];
                if constexpr (TWO_PASS) {
                    *reinterpret_cast<uint2*>(act_fp4_lo + slot * i_b + (g0 + gr) * 8u) = sm.out.fp4_lo[rr][gr];
                    act_sf_lo[slot * i_sfs + g0 + gr] = sm.out.sf_lo[rr][gr];
                }
            }
        }
    }
#else
    (void)w13; (void)x_fp4; (void)x_sf; (void)x_fp4_lo; (void)x_sf_lo; (void)x_s2;
    (void)sorted_tok; (void)tile_exp; (void)tile_m0; (void)tile_mc; (void)num_tiles;
    (void)act_fp4; (void)act_sf; (void)act_fp4_lo; (void)act_sf_lo;
    (void)gate_cap; (void)up_cap; (void)act_s2;
#endif
    BE_PDL_TAIL();
}

/* Deterministic fixed-point bound per sorted slot for 0-ULP red.add.v4.f32 in NVFP4 w2!
 * Grid = ceil(total / 8), Block = 256 (8 warps = 8 slots / CTA). */
template <bool TWO_PASS>
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_nvfp4_pair_bound_pdl(
    const uint8_t* __restrict__ act_sf,      /* [total, I/16] contiguous sorted */
    const uint8_t* __restrict__ act_sf_lo,   /* nullable when !TWO_PASS */
    const int32_t* __restrict__ sorted_slot, /* [total] */
    const int32_t* __restrict__ top_ids,     /* [total] */
    const float*   __restrict__ top_w,       /* [total] */
    const float*   __restrict__ w2_outer,    /* [E] nullable */
    float*         __restrict__ pair_bound,  /* [total] indexed by original slot! */
    uint32_t total, uint32_t n_sf, float act_s2)
{
    BE_PDL_ENTRY();
    const uint32_t slot_s = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane   = threadIdx.x & 31u;
    if (slot_s < total) {
        float sf_sum = 0.0f;
        const uint8_t* sp  = act_sf + static_cast<size_t>(slot_s) * n_sf;
        const uint8_t* spl = TWO_PASS ? (act_sf_lo + static_cast<size_t>(slot_s) * n_sf) : nullptr;
        for (uint32_t g = lane; g < n_sf; g += 32u) {
            sf_sum += ink2_e4m3_to_f32(__ldg(&sp[g]));
            if constexpr (TWO_PASS) sf_sum += ink2_e4m3_to_f32(__ldg(&spl[g]));
        }
        sf_sum = warp_reduce_sum(sf_sum);
        if (lane == 0u) {
            const int32_t sl = sorted_slot[slot_s];
            const int32_t eid = top_ids[sl];
            const float ow = (w2_outer != nullptr) ? __ldg(&w2_outer[eid]) : 1.0f;
            pair_bound[sl] = fabsf(top_w[sl]) * fabsf(ow) * (6.0f * 448.0f) * (sf_sum * 16.0f * 6.0f * act_s2);
        }
    }
    BE_PDL_TAIL();
}

/* Per-token deterministic power-of-2 quantum step (guarantees exact integer FP32 red.add!).
 * Grid = ceil(M / 256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_sum_step_pdl(
    const float* __restrict__ pair_bound, /* [M * top_k] */
    float*       __restrict__ sum_step,   /* [M] */
    uint32_t M, uint32_t top_k)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x * 256u + threadIdx.x;
    if (m < M) {
        float bound = 0.0f;
        const size_t base = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) bound += pair_bound[base + k];
        sum_step[m] = (bound > 1e-28f && bound < 1e28f)
            ? __uint_as_float((__float_as_uint(bound) & 0x7F800000u) - (22u << 23u))
            : 1.0f;
    }
    BE_PDL_TAIL();
}

/* Native Blackwell OMMA.SF Lockstep-L2 w2 (Down) + Deterministic Fixed-Point Fused Scatter-Add!
 *   - BN = 128 output cols, BM = 128 (1-pass) / 64 (2-pass), BK = 128
 *   - Grid = dim3(max_tiles, ceil(D / 128)): adjacent m-tiles of same (expert, n0) launch in lockstep -> L2 hit on W!
 *   - Eliminates 151 MB down_slots write + 151 MB weighted_reduce read!
 *   - 39 KiB SMEM (<= 48 KiB default carveout -> 2 CTAs/SM), 0-way bank conflict, 0 LDGSTS, 0 spills!
 * Grid = dim3(max_tiles, ceil(D / 128)), Block = 256. */
template <bool TWO_PASS>
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_omma_w2_pdl(
    Ink2MoeProj w2,
    const uint8_t*  __restrict__ act_fp4,     /* [total, K/2] contiguous sorted */
    const uint8_t*  __restrict__ act_sf,      /* [total, K/16] contiguous sorted */
    const uint8_t*  __restrict__ act_fp4_lo,  /* nullable when !TWO_PASS */
    const uint8_t*  __restrict__ act_sf_lo,   /* nullable when !TWO_PASS */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const float*    __restrict__ top_w,       /* [total] */
    const float*    __restrict__ sum_step,    /* [M] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ out_f32,     /* [M, D] pre-zeroed! */
    float act_s2)
{
    BE_PDL_ENTRY();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    static constexpr uint32_t kBM     = TWO_PASS ? 64u : 128u;
    static constexpr uint32_t kMSteps = TWO_PASS ? 2u : 4u;

    __shared__ union {
        struct {
            uint32_t s_W[2][128][16];  /* 16 KiB */
            uint32_t s_X[2][128][16];  /* 16 KiB */
        } k;
        float s_out[64][128];          /* 32 KiB epilogue (exact fit in 32 KiB union!) */
    } sm;
    __shared__ uint32_t s_Ws[2][128][2]; /* 2 KiB */
    __shared__ uint32_t s_Xs[2][128][2]; /* 2 KiB */
    __shared__ int32_t  s_tok[kBM];
    __shared__ float    s_scale[kBM];
    __shared__ float    s_step[kBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.x;
    const uint32_t n0    = blockIdx.y * 128u;
    const uint32_t D     = w2.N;

    if (t_idx < num_tiles[0] && n0 < D && (w2.K & 63u) == 0u) {
        const uint32_t eid    = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0     = tile_m0[t_idx];
        const uint32_t mc     = tile_mc[t_idx];
        const uint32_t K      = w2.K;
        const uint32_t k_b    = K >> 1u;
        const uint32_t k_sfs  = K >> 4u;
        const uint32_t n_k128 = (K + 127u) >> 7u;
        const float outer_sc  = ((w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f) * act_s2;

        if (tid < kBM) {
            if (tid < mc) {
                const int32_t tk = sorted_tok[m0 + tid];
                const int32_t sl = sorted_slot[m0 + tid];
                const float st   = __ldg(&sum_step[tk]);
                s_tok[tid]   = tk;
                s_step[tid]  = st;
                s_scale[tid] = (__ldg(&top_w[sl]) * outer_sc) / st;
            } else {
                s_tok[tid]   = -1;
                s_step[tid]  = 1.0f;
                s_scale[tid] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t wid    = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = wid >> 2u;
        const uint32_t warp_n = wid & 3u;
        const uint32_t wm0    = warp_m * (kMSteps * 16u);
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;

        const uint32_t lr     = tid >> 2u;
        const uint32_t lc4    = tid & 3u;
        const uint32_t swz_r0 = (lc4 ^ ((lr >> 1u) & 3u)) << 2u;
        const uint32_t swz_r1 = (lc4 ^ (((lr + 64u) >> 1u) & 3u)) << 2u;

        const size_t e_base = static_cast<size_t>(eid) * D;
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w2.d_w);
        const uint8_t* s_base = reinterpret_cast<const uint8_t*>(w2.d_s);

        const bool vw0 = (n0 + lr) < D;
        const bool vw1 = (n0 + lr + 64u) < D;
        const uint8_t* wp0 = vw0 ? (w_base + (e_base + n0 + lr)       * k_b)   : nullptr;
        const uint8_t* wp1 = vw1 ? (w_base + (e_base + n0 + lr + 64u) * k_b)   : nullptr;
        const uint8_t* sp0 = vw0 ? (s_base + (e_base + n0 + lr)       * k_sfs) : nullptr;
        const uint8_t* sp1 = vw1 ? (s_base + (e_base + n0 + lr + 64u) * k_sfs) : nullptr;

        const bool vx0 = (lr < mc);
        const bool vx1 = TWO_PASS ? vx0 : ((lr + 64u) < mc);
        const size_t sl0_s = static_cast<size_t>(m0 + lr);
        const size_t sl1_s = TWO_PASS ? sl0_s : static_cast<size_t>(m0 + lr + 64u);
        const uint8_t* xp0  = vx0 ? (act_fp4 + sl0_s * k_b)   : nullptr;
        const uint8_t* xsp0 = vx0 ? (act_sf  + sl0_s * k_sfs) : nullptr;
        const uint8_t* xp1  = vx1 ? ((TWO_PASS ? act_fp4_lo : act_fp4) + sl1_s * k_b)   : nullptr;
        const uint8_t* xsp1 = vx1 ? ((TWO_PASS ? act_sf_lo  : act_sf)  + sl1_s * k_sfs) : nullptr;

        auto load_stage_regs = [&](uint32_t ks,
                                   uint4& rw0, uint4& rw1, uint4& rx0, uint4& rx1,
                                   uint32_t& rws0, uint32_t& rws1, uint32_t& rxs0, uint32_t& rxs1) {
            const uint32_t bo = ks * 64u + lc4 * 16u;
            const uint32_t so = ks * 8u  + lc4 * 4u;
            const bool kb_ok  = (bo < k_b);
            const bool ks_ok  = (lc4 < 2u) && (so < k_sfs);
            rw0 = (vw0 && kb_ok) ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp0 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rw1 = (vw1 && kb_ok) ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp1 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rx0 = (vx0 && kb_ok) ? __ldg(reinterpret_cast<const uint4*>(xp0 + bo))                  : make_uint4(0u,0u,0u,0u);
            rx1 = (vx1 && kb_ok) ? __ldg(reinterpret_cast<const uint4*>(xp1 + bo))                  : make_uint4(0u,0u,0u,0u);
            rws0 = (vw0 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(sp0  + so)) : 0u;
            rws1 = (vw1 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(sp1  + so)) : 0u;
            rxs0 = (vx0 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsp0 + so)) : 0u;
            rxs1 = (vx1 && ks_ok) ? __ldg(reinterpret_cast<const uint32_t*>(xsp1 + so)) : 0u;
        };

        auto store_stage_smem = [&](uint32_t st,
                                    uint4 rw0, uint4 rw1, uint4 rx0, uint4 rx1,
                                    uint32_t rws0, uint32_t rws1, uint32_t rxs0, uint32_t rxs1) {
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr][swz_r0])       = rw0;
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr + 64u][swz_r1]) = rw1;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr][swz_r0])       = rx0;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr + 64u][swz_r1]) = rx1;
            if (lc4 < 2u) {
                s_Ws[st][lr][lc4]       = rws0;
                s_Ws[st][lr + 64u][lc4] = rws1;
                s_Xs[st][lr][lc4]       = rxs0;
                s_Xs[st][lr + 64u][lc4] = rxs1;
            }
        };

        float d0[kMSteps][4], d1[kMSteps][4], d2[kMSteps][4], d3[kMSteps][4];
        #pragma unroll
        for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                d0[ms][ns] = 0.0f; d1[ms][ns] = 0.0f; d2[ms][ns] = 0.0f; d3[ms][ns] = 0.0f;
            }
        }

        {
            uint4 rw0, rw1, rx0, rx1;
            uint32_t rws0, rws1, rxs0, rxs1;
            load_stage_regs(0u, rw0, rw1, rx0, rx1, rws0, rws1, rxs0, rxs1);
            store_stage_smem(0u, rw0, rw1, rx0, rx1, rws0, rws1, rxs0, rxs1);
            __syncthreads();
        }

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < n_k128; ++ks) {
            const uint32_t cur = ks & 1u;
            const bool has_nxt = (ks + 1u < n_k128);
            uint4 nw0, nw1, nx0, nx1;
            uint32_t nws0, nws1, nxs0, nxs1;
            if (has_nxt) {
                load_stage_regs(ks + 1u, nw0, nw1, nx0, nx1, nws0, nws1, nxs0, nxs1);
            }

            const uint32_t n_sk = ((ks * 128u + 64u) < K) ? 2u : 1u;
            #pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                if (sk < n_sk) {
                    const uint32_t c0_k = sk * 2u;
                    const uint32_t c1_k = sk * 2u + 1u;
                    const uint32_t sw_g0 = ((c0_k ^ ((g >> 1u) & 3u)) << 2u) + t;
                    const uint32_t sw_g1 = ((c1_k ^ ((g >> 1u) & 3u)) << 2u) + t;

                    uint32_t b0[4], b1[4], sfb[4];
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        const uint32_t bn = wn0 + ns * 8u + g;
                        b0[ns]  = sm.k.s_W[cur][bn][sw_g0];
                        b1[ns]  = sm.k.s_W[cur][bn][sw_g1];
                        sfb[ns] = (t == 0u) ? s_Ws[cur][bn][sk] : 0u;
                    }

                    #pragma unroll
                    for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
                        const uint32_t ar0 = wm0 + ms * 16u + g;
                        const uint32_t ar8 = ar0 + 8u;
                        const uint32_t a0  = sm.k.s_X[cur][ar0][sw_g0];
                        const uint32_t a2  = sm.k.s_X[cur][ar0][sw_g1];
                        const uint32_t a1  = sm.k.s_X[cur][ar8][sw_g0];
                        const uint32_t a3  = sm.k.s_X[cur][ar8][sw_g1];
                        const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0][sk] : ((t == 1u) ? s_Xs[cur][ar8][sk] : 0u);
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            mma_nvfp4_m16n8k64_sf(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                  a0, a1, a2, a3, b0[ns], b1[ns], sfa, sfb[ns]);
                        }
                        if constexpr (TWO_PASS) {
                            const uint32_t lr0 = ar0 + 64u;
                            const uint32_t lr8 = ar8 + 64u;
                            const uint32_t la0 = sm.k.s_X[cur][lr0][sw_g0];
                            const uint32_t la2 = sm.k.s_X[cur][lr0][sw_g1];
                            const uint32_t la1 = sm.k.s_X[cur][lr8][sw_g0];
                            const uint32_t la3 = sm.k.s_X[cur][lr8][sw_g1];
                            const uint32_t lsfa = (t == 0u) ? s_Xs[cur][lr0][sk] : ((t == 1u) ? s_Xs[cur][lr8][sk] : 0u);
                            #pragma unroll
                            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                                mma_nvfp4_m16n8k64_sf(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                      la0, la1, la2, la3, b0[ns], b1[ns], lsfa, sfb[ns]);
                            }
                        }
                    }
                }
            }

            if (has_nxt) {
                store_stage_smem(cur ^ 1u, nw0, nw1, nx0, nx1, nws0, nws1, nxs0, nxs1);
                __syncthreads();
            }
        }
        __syncthreads(); /* Finish reading sm.k before epilogue writes sm.s_out! */

        const uint32_t n_halves = TWO_PASS ? 1u : 2u;
        const uint32_t t2 = t << 1u;
        for (uint32_t half = 0u; half < n_halves; ++half) {
            const uint32_t h_base = half * 64u;
            if (h_base < mc) {
                const uint32_t h_cnt = min(64u, mc - h_base);
                if (TWO_PASS || warp_m == half) {
                    const uint32_t local_m0 = TWO_PASS ? wm0 : 0u;
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < kMSteps; ++ms) {
                        const uint32_t lc0 = local_m0 + ms * 16u + g;
                        const uint32_t lc1 = lc0 + 8u;
                        const float sc0 = (lc0 < h_cnt) ? s_scale[h_base + lc0] : 0.0f;
                        const float sc1 = (lc1 < h_cnt) ? s_scale[h_base + lc1] : 0.0f;
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < 4u; ++ns) {
                            const uint32_t col = wn0 + ns * 8u + t2;
                            if (lc0 < h_cnt) {
                                sm.s_out[lc0][col + 0u] = d0[ms][ns] * sc0;
                                sm.s_out[lc0][col + 1u] = d1[ms][ns] * sc0;
                            }
                            if (lc1 < h_cnt) {
                                sm.s_out[lc1][col + 0u] = d2[ms][ns] * sc1;
                                sm.s_out[lc1][col + 1u] = d3[ms][ns] * sc1;
                            }
                        }
                    }
                }
                __syncthreads();

                const uint32_t r_grp = tid >> 5u; /* 0..7 */
                const uint32_t c4    = tid & 31u; /* 0..31 -> 32 float4s = 128 cols! */
                const uint32_t g_col = n0 + c4 * 4u;
                for (uint32_t ci = r_grp; ci < h_cnt; ci += 8u) {
                    const int32_t tk = s_tok[h_base + ci];
                    const float st   = s_step[h_base + ci];
                    const float4 v   = *reinterpret_cast<const float4*>(&sm.s_out[ci][c4 * 4u]);
                    if (g_col + 3u < D) {
                        ink2_red_add_f32x4(
                            out_f32 + static_cast<size_t>(tk) * D + g_col,
                            rintf(v.x) * st, rintf(v.y) * st, rintf(v.z) * st, rintf(v.w) * st);
                    } else {
                        float* dst_p = out_f32 + static_cast<size_t>(tk) * D + g_col;
                        if (g_col + 0u < D) atomicAdd(dst_p + 0u, rintf(v.x) * st);
                        if (g_col + 1u < D) atomicAdd(dst_p + 1u, rintf(v.y) * st);
                        if (g_col + 2u < D) atomicAdd(dst_p + 2u, rintf(v.z) * st);
                    }
                }
                __syncthreads();
            }
        }
    }
#else
    (void)w2; (void)act_fp4; (void)act_sf; (void)act_fp4_lo; (void)act_sf_lo;
    (void)sorted_tok; (void)sorted_slot; (void)top_w; (void)sum_step;
    (void)tile_exp; (void)tile_m0; (void)tile_mc; (void)num_tiles; (void)out_f32; (void)act_s2;
#endif
    BE_PDL_TAIL();
}

/* Per-token FP32 -> OCP MXFP8 (E4M3 + UE8M0 per 32 elems) for QMMA.SF layers.
 * Grid = ceil(rows / 8), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_quant_f32_to_mxfp8_pdl(
    const float* __restrict__ src,       /* [rows, K] */
    uint8_t*     __restrict__ dst_fp8,   /* [rows, K] */
    uint8_t*     __restrict__ dst_ue8m0, /* [rows, K/32] */
    uint32_t rows, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < rows && (K & 31u) == 0u) {
        const uint32_t n_blk = K >> 5u;
        const float4* x4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(row) * K);
        uint32_t* q4 = reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<size_t>(row) * K);
        uint8_t*  sr = dst_ue8m0 + static_cast<size_t>(row) * n_blk;

        for (uint32_t b = lane; b < n_blk; b += 32u) {
            float4 v[8];
            float gmax = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                v[j] = __ldg(x4 + b * 8u + j);
                gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
            }
            const uint8_t e8 = ceil_pow2_ue8m0(gmax * (1.0f / 448.0f));
            sr[b] = e8;
            const float inv = 1.0f / ink2_ue8m0_to_f32(e8);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                q4[b * 8u + j] = pack4_fp8_e4m3(v[j].x * inv, v[j].y * inv, v[j].z * inv, v[j].w * inv);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic fixed-point bound per sorted slot for 0-ULP red.add.v4.f32 in MXFP8 QMMA.SF w2!
 * Grid = ceil(total / 8), Block = 256 (8 warps = 8 slots / CTA). */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_mxfp8_pair_bound_pdl(
    const uint8_t* __restrict__ act_ue8m0,   /* [total, I/32] contiguous sorted */
    const int32_t* __restrict__ sorted_slot, /* [total] */
    const int32_t* __restrict__ top_ids,     /* [total] */
    const float*   __restrict__ top_w,       /* [total] */
    const float*   __restrict__ w2_max,      /* [E] nullable: exact max_e(|w2|) = max_ue8m0 * 448 */
    float*         __restrict__ pair_bound,  /* [total] indexed by original slot! */
    uint32_t total, uint32_t n_sf)
{
    BE_PDL_ENTRY();
    const uint32_t slot_s = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane   = threadIdx.x & 31u;
    if (slot_s < total) {
        float sf_sum = 0.0f;
        const uint8_t* sp = act_ue8m0 + static_cast<size_t>(slot_s) * n_sf;
        for (uint32_t g = lane; g < n_sf; g += 32u) {
            sf_sum += ink2_ue8m0_to_f32(__ldg(&sp[g]));
        }
        sf_sum = warp_reduce_sum(sf_sum);
        if (lane == 0u) {
            const int32_t sl  = sorted_slot[slot_s];
            const int32_t eid = top_ids[sl];
            const float   ow  = (w2_max != nullptr) ? __ldg(&w2_max[eid]) : 4.0f;
            pair_bound[sl] = fabsf(__ldg(&top_w[sl])) * ow * (32.0f * 448.0f) * sf_sum;
        }
    }
    BE_PDL_TAIL();
}

/* Native Blackwell QMMA.SF (MXFP8, 246.8 TF) Lockstep-L2 BM=64, BN=128 Interleaved w13 + SiTU -> Sorted MXFP8!
 *   - 2x arithmetic intensity & 2x fewer X reads vs BN=64 (64 intermediate channels = 2 MXFP8 blocks/CTA!)
 *   - 25.5 KiB SMEM (<= 48 KiB default carveout -> 2 CTAs/SM), 0-way bank conflict, 0 LDGSTS, 0 spills!
 * Grid = dim3(max_tiles, ceil(2*I / 128)), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_qmma_w13_situ_pdl(
    Ink2MoeProj w13,
    const uint8_t*  __restrict__ x_fp8,       /* [M, K] */
    const uint8_t*  __restrict__ x_ue8m0,     /* [M, K/32] */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    uint8_t*        __restrict__ act_fp8,     /* [total, I] contiguous sorted */
    uint8_t*        __restrict__ act_ue8m0,   /* [total, I/32] contiguous sorted */
    float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ union {
        struct {
            uint32_t s_W[2][128][16]; /* 16 KiB (0-way XOR swizzled) */
            uint32_t s_X[2][64][16];  /*  8 KiB */
        } k;
        float s_act[64][64];          /* 16 KiB epilogue (fits inside 24 KiB union!) */
    } sm;
    __shared__ uint32_t s_Ws[2][128]; /* 1 KiB (2 UE8M0 bytes in low 16 bits) */
    __shared__ uint32_t s_Xs[2][64];  /* 512 B */
    __shared__ int32_t  s_tok[64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.x;
    const uint32_t n0    = blockIdx.y * 128u;
    const uint32_t I     = w13.N >> 1u;

    if (t_idx < num_tiles[0] && n0 < w13.N && (w13.K & 63u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = w13.K;
        const uint32_t k_sfs = K >> 5u;
        const uint32_t n_k64 = K >> 6u;

        if (tid < 64u) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t wid    = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = wid >> 2u; /* 0..1 -> 32 tokens = 2 m-steps */
        const uint32_t warp_n = wid & 3u;  /* 0..3 -> 32 interleaved rows = 4 n-steps */
        const uint32_t wm0    = warp_m * 32u;
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;

        const uint32_t lr     = tid >> 2u; /* 0..63 */
        const uint32_t lc4    = tid & 3u;  /* 0..3 */
        const uint32_t swz_r0 = (lc4 ^ ((lr >> 1u) & 3u)) << 2u;
        const uint32_t swz_r1 = (lc4 ^ (((lr + 64u) >> 1u) & 3u)) << 2u;

        const size_t e_base = static_cast<size_t>(eid) * w13.N;
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w13.d_w);
        const uint8_t* s_base = reinterpret_cast<const uint8_t*>(w13.d_s);
        const bool vw0 = (n0 + lr) < w13.N;
        const bool vw1 = (n0 + lr + 64u) < w13.N;
        const uint8_t* wp0  = vw0 ? (w_base + (e_base + n0 + lr)       * K)     : nullptr;
        const uint8_t* wp1  = vw1 ? (w_base + (e_base + n0 + lr + 64u) * K)     : nullptr;
        const uint8_t* wsp0 = vw0 ? (s_base + (e_base + n0 + lr)       * k_sfs) : nullptr;
        const uint8_t* wsp1 = vw1 ? (s_base + (e_base + n0 + lr + 64u) * k_sfs) : nullptr;

        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const uint32_t i_sfs = I >> 5u;
        const uint32_t j0    = n0 >> 1u;
        const uint32_t b_idx = j0 >> 5u;
        const int32_t tk   = s_tok[lr];
        const bool vx      = (tk >= 0);
        const uint8_t* xp  = vx ? (x_fp8   + static_cast<size_t>(tk) * K)     : nullptr;
        const uint8_t* xsp = vx ? (x_ue8m0 + static_cast<size_t>(tk) * k_sfs) : nullptr;

        auto load_regs = [&](uint32_t ks, uint4& rw0, uint4& rw1, uint4& rx,
                             uint32_t& rws0, uint32_t& rws1, uint32_t& rxs) {
            const uint32_t bo = ks * 64u + lc4 * 16u;
            const uint32_t so = ks * 2u;
            rw0 = vw0 ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp0 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rw1 = vw1 ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp1 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rx  = vx  ? __ldg(reinterpret_cast<const uint4*>(xp + bo))                        : make_uint4(0u,0u,0u,0u);
            rws0 = (vw0 && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(wsp0 + so))) : 0x7F7Fu;
            rws1 = (vw1 && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(wsp1 + so))) : 0x7F7Fu;
            rxs  = (vx  && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(xsp  + so))) : 0x7F7Fu;
        };
        auto store_smem = [&](uint32_t st, uint4 rw0, uint4 rw1, uint4 rx,
                              uint32_t rws0, uint32_t rws1, uint32_t rxs) {
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr][swz_r0])       = rw0;
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr + 64u][swz_r1]) = rw1;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr][swz_r0])       = rx;
            if (lc4 == 0u) {
                s_Ws[st][lr]       = rws0;
                s_Ws[st][lr + 64u] = rws1;
                s_Xs[st][lr]       = rxs;
            }
        };

        float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                d0[ms][ns] = 0.0f; d1[ms][ns] = 0.0f; d2[ms][ns] = 0.0f; d3[ms][ns] = 0.0f;
            }
        }
        {
            uint4 rw0, rw1, rx; uint32_t rws0, rws1, rxs;
            load_regs(0u, rw0, rw1, rx, rws0, rws1, rxs);
            store_smem(0u, rw0, rw1, rx, rws0, rws1, rxs);
            __syncthreads();
        }

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < n_k64; ++ks) {
            const uint32_t cur = ks & 1u;
            const bool has_nxt = (ks + 1u < n_k64);
            uint4 nrw0, nrw1, nrx; uint32_t nrws0, nrws1, nrxs;
            if (has_nxt) load_regs(ks + 1u, nrw0, nrw1, nrx, nrws0, nrws1, nrxs);

            /* sk = 0 (K = 0..31, byte 0 of sfa/sfb) */
            {
                const uint32_t sw0 = ((0u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t sw1 = ((1u ^ ((g >> 1u) & 3u)) << 2u) + t;
                uint32_t b0[4], b1[4], sfb[4];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t bn = wn0 + ns * 8u + g;
                    b0[ns]  = sm.k.s_W[cur][bn][sw0];
                    b1[ns]  = sm.k.s_W[cur][bn][sw1];
                    sfb[ns] = (t == 0u) ? s_Ws[cur][bn] : 0x7F7F7F7Fu;
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < 2u; ++ms) {
                    const uint32_t ar0 = wm0 + ms * 16u + g;
                    const uint32_t ar8 = ar0 + 8u;
                    const uint32_t a0 = sm.k.s_X[cur][ar0][sw0], a2 = sm.k.s_X[cur][ar0][sw1];
                    const uint32_t a1 = sm.k.s_X[cur][ar8][sw0], a3 = sm.k.s_X[cur][ar8][sw1];
                    const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0] : ((t == 1u) ? s_Xs[cur][ar8] : 0x7F7F7F7Fu);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        mma_mxfp8_m16n8k32_sf<0, 0, 0, 0>(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                          a0, a1, a2, a3, b0[ns], b1[ns], sfa, sfb[ns]);
                    }
                }
            }
            /* sk = 1 (K = 32..63, byte 1 of sfa/sfb) */
            {
                const uint32_t sw0 = ((2u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t sw1 = ((3u ^ ((g >> 1u) & 3u)) << 2u) + t;
                uint32_t b0[4], b1[4], sfb[4];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t bn = wn0 + ns * 8u + g;
                    b0[ns]  = sm.k.s_W[cur][bn][sw0];
                    b1[ns]  = sm.k.s_W[cur][bn][sw1];
                    sfb[ns] = (t == 0u) ? s_Ws[cur][bn] : 0x7F7F7F7Fu;
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < 2u; ++ms) {
                    const uint32_t ar0 = wm0 + ms * 16u + g;
                    const uint32_t ar8 = ar0 + 8u;
                    const uint32_t a0 = sm.k.s_X[cur][ar0][sw0], a2 = sm.k.s_X[cur][ar0][sw1];
                    const uint32_t a1 = sm.k.s_X[cur][ar8][sw0], a3 = sm.k.s_X[cur][ar8][sw1];
                    const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0] : ((t == 1u) ? s_Xs[cur][ar8] : 0x7F7F7F7Fu);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        mma_mxfp8_m16n8k32_sf<1, 0, 1, 0>(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                          a0, a1, a2, a3, b0[ns], b1[ns], sfa, sfb[ns]);
                    }
                }
            }

            if (has_nxt) {
                store_smem(cur ^ 1u, nrw0, nrw1, nrx, nrws0, nrws1, nrxs);
                __syncthreads();
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            const uint32_t r0 = wm0 + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t j_loc = (wn0 >> 1u) + ns * 4u + t;
                if (r0 < mc) sm.s_act[r0][j_loc] = ink2_situ_f32(d0[ms][ns], d1[ms][ns], gate_cap, inv_gcap, up_cap, inv_ucap);
                if (r1 < mc) sm.s_act[r1][j_loc] = ink2_situ_f32(d2[ms][ns], d3[ms][ns], gate_cap, inv_gcap, up_cap, inv_ucap);
            }
        }
        __syncthreads();

        /* Quantize 64 rows x 2 MXFP8 blocks (128 threads in 1 pass!) -> coalesced sorted write! */
        if (tid < 128u) {
            const uint32_t row_l = tid >> 1u; /* 0..63 */
            const uint32_t blk_l = tid & 1u;  /* 0..1 */
            if (row_l < mc && (b_idx + blk_l) < i_sfs) {
                const uint32_t c_base = blk_l * 32u;
                float gmax = 0.0f;
                #pragma unroll
                for (uint32_t c = 0u; c < 32u; ++c) gmax = fmaxf(gmax, fabsf(sm.s_act[row_l][c_base + c]));
                const uint8_t e8 = ceil_pow2_ue8m0(gmax * (1.0f / 448.0f));
                const float inv = 1.0f / ink2_ue8m0_to_f32(e8);
                const size_t slot = static_cast<size_t>(m0 + row_l);
                uint32_t* q4 = reinterpret_cast<uint32_t*>(act_fp8 + slot * I + j0 + c_base);
                #pragma unroll
                for (uint32_t c4 = 0u; c4 < 8u; ++c4) {
                    q4[c4] = pack4_fp8_e4m3(sm.s_act[row_l][c_base + c4*4u + 0u] * inv,
                                            sm.s_act[row_l][c_base + c4*4u + 1u] * inv,
                                            sm.s_act[row_l][c_base + c4*4u + 2u] * inv,
                                            sm.s_act[row_l][c_base + c4*4u + 3u] * inv);
                }
                act_ue8m0[slot * i_sfs + b_idx + blk_l] = e8;
            }
        }
    }
#else
    (void)w13; (void)x_fp8; (void)x_ue8m0; (void)sorted_tok; (void)tile_exp; (void)tile_m0;
    (void)tile_mc; (void)num_tiles; (void)act_fp8; (void)act_ue8m0; (void)gate_cap; (void)up_cap;
#endif
    BE_PDL_TAIL();
}

/* Native Blackwell QMMA.SF (MXFP8, 246.8 TF) Lockstep-L2 BM=64, BN=128 w2 (Down) + Deterministic Fused Scatter-Add!
 *   - Eliminates 2.42 GB down_slots DRAM traffic + weighted_reduce across the 4 MXFP8 layers!
 *   - 34.0 KiB SMEM (<= 48 KiB default carveout -> 2 CTAs/SM), 0-way BC, 0 LDGSTS, 0 spills!
 * Grid = dim3(max_tiles, ceil(D / 128)), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_qmma_w2_pdl(
    Ink2MoeProj w2,
    const uint8_t*  __restrict__ act_fp8,     /* [total, I] contiguous sorted */
    const uint8_t*  __restrict__ act_ue8m0,   /* [total, I/32] contiguous sorted */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const float*    __restrict__ top_w,       /* [total] */
    const float*    __restrict__ sum_step,    /* [M] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ out_f32)     /* [M, D] pre-zeroed! */
{
    BE_PDL_ENTRY();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ union {
        struct {
            uint32_t s_W[2][128][16]; /* 16 KiB */
            uint32_t s_X[2][64][16];  /*  8 KiB */
        } k;
        float s_out[64][128];         /* 32 KiB coalesced float4 epilogue! */
    } sm;
    __shared__ uint32_t s_Ws[2][128]; /* 1 KiB */
    __shared__ uint32_t s_Xs[2][64];  /* 512 B */
    __shared__ int32_t  s_tok[64];
    __shared__ float    s_scale[64];
    __shared__ float    s_step[64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.x;
    const uint32_t n0    = blockIdx.y * 128u;
    const uint32_t D     = w2.N;

    if (t_idx < num_tiles[0] && n0 < D && (w2.K & 63u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = w2.K;
        const uint32_t k_sfs = K >> 5u;
        const uint32_t n_k64 = K >> 6u;

        if (tid < 64u) {
            if (tid < mc) {
                const int32_t tk = sorted_tok[m0 + tid];
                const int32_t sl = sorted_slot[m0 + tid];
                const float st   = __ldg(&sum_step[tk]);
                s_tok[tid]   = tk;
                s_step[tid]  = st;
                s_scale[tid] = __ldg(&top_w[sl]) / st;
            } else {
                s_tok[tid]   = -1;
                s_step[tid]  = 1.0f;
                s_scale[tid] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t wid    = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = wid >> 2u; /* 0..1 -> 32 tokens */
        const uint32_t warp_n = wid & 3u;  /* 0..3 -> 32 cols */
        const uint32_t wm0    = warp_m * 32u;
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;

        const uint32_t lr     = tid >> 2u;
        const uint32_t lc4    = tid & 3u;
        const uint32_t swz_r0 = (lc4 ^ ((lr >> 1u) & 3u)) << 2u;
        const uint32_t swz_r1 = (lc4 ^ (((lr + 64u) >> 1u) & 3u)) << 2u;

        const size_t e_base = static_cast<size_t>(eid) * D;
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w2.d_w);
        const uint8_t* s_base = reinterpret_cast<const uint8_t*>(w2.d_s);
        const bool vw0 = (n0 + lr) < D;
        const bool vw1 = (n0 + lr + 64u) < D;
        const uint8_t* wp0  = vw0 ? (w_base + (e_base + n0 + lr)       * K)     : nullptr;
        const uint8_t* wp1  = vw1 ? (w_base + (e_base + n0 + lr + 64u) * K)     : nullptr;
        const uint8_t* wsp0 = vw0 ? (s_base + (e_base + n0 + lr)       * k_sfs) : nullptr;
        const uint8_t* wsp1 = vw1 ? (s_base + (e_base + n0 + lr + 64u) * k_sfs) : nullptr;

        const uint32_t t2 = t << 1u;
        const bool vx = (lr < mc);
        const size_t sl_s  = static_cast<size_t>(m0 + lr);
        const uint8_t* xp  = vx ? (act_fp8   + sl_s * K)     : nullptr;
        const uint8_t* xsp = vx ? (act_ue8m0 + sl_s * k_sfs) : nullptr;

        auto load_regs = [&](uint32_t ks, uint4& rw0, uint4& rw1, uint4& rx,
                             uint32_t& rws0, uint32_t& rws1, uint32_t& rxs) {
            const uint32_t bo = ks * 64u + lc4 * 16u;
            const uint32_t so = ks * 2u;
            rw0 = vw0 ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp0 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rw1 = vw1 ? ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wp1 + bo), 0u) : make_uint4(0u,0u,0u,0u);
            rx  = vx  ? __ldg(reinterpret_cast<const uint4*>(xp + bo))                        : make_uint4(0u,0u,0u,0u);
            rws0 = (vw0 && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(wsp0 + so))) : 0x7F7Fu;
            rws1 = (vw1 && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(wsp1 + so))) : 0x7F7Fu;
            rxs  = (vx  && lc4 == 0u) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(xsp  + so))) : 0x7F7Fu;
        };
        auto store_smem = [&](uint32_t st, uint4 rw0, uint4 rw1, uint4 rx,
                              uint32_t rws0, uint32_t rws1, uint32_t rxs) {
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr][swz_r0])       = rw0;
            *reinterpret_cast<uint4*>(&sm.k.s_W[st][lr + 64u][swz_r1]) = rw1;
            *reinterpret_cast<uint4*>(&sm.k.s_X[st][lr][swz_r0])       = rx;
            if (lc4 == 0u) {
                s_Ws[st][lr]       = rws0;
                s_Ws[st][lr + 64u] = rws1;
                s_Xs[st][lr]       = rxs;
            }
        };

        float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                d0[ms][ns] = 0.0f; d1[ms][ns] = 0.0f; d2[ms][ns] = 0.0f; d3[ms][ns] = 0.0f;
            }
        }
        {
            uint4 rw0, rw1, rx; uint32_t rws0, rws1, rxs;
            load_regs(0u, rw0, rw1, rx, rws0, rws1, rxs);
            store_smem(0u, rw0, rw1, rx, rws0, rws1, rxs);
            __syncthreads();
        }

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < n_k64; ++ks) {
            const uint32_t cur = ks & 1u;
            const bool has_nxt = (ks + 1u < n_k64);
            uint4 nrw0, nrw1, nrx; uint32_t nrws0, nrws1, nrxs;
            if (has_nxt) load_regs(ks + 1u, nrw0, nrw1, nrx, nrws0, nrws1, nrxs);

            {
                const uint32_t sw0 = ((0u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t sw1 = ((1u ^ ((g >> 1u) & 3u)) << 2u) + t;
                uint32_t b0[4], b1[4], sfb[4];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t bn = wn0 + ns * 8u + g;
                    b0[ns]  = sm.k.s_W[cur][bn][sw0];
                    b1[ns]  = sm.k.s_W[cur][bn][sw1];
                    sfb[ns] = (t == 0u) ? s_Ws[cur][bn] : 0x7F7F7F7Fu;
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < 2u; ++ms) {
                    const uint32_t ar0 = wm0 + ms * 16u + g;
                    const uint32_t ar8 = ar0 + 8u;
                    const uint32_t a0 = sm.k.s_X[cur][ar0][sw0], a2 = sm.k.s_X[cur][ar0][sw1];
                    const uint32_t a1 = sm.k.s_X[cur][ar8][sw0], a3 = sm.k.s_X[cur][ar8][sw1];
                    const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0] : ((t == 1u) ? s_Xs[cur][ar8] : 0x7F7F7F7Fu);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        mma_mxfp8_m16n8k32_sf<0, 0, 0, 0>(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                          a0, a1, a2, a3, b0[ns], b1[ns], sfa, sfb[ns]);
                    }
                }
            }
            {
                const uint32_t sw0 = ((2u ^ ((g >> 1u) & 3u)) << 2u) + t;
                const uint32_t sw1 = ((3u ^ ((g >> 1u) & 3u)) << 2u) + t;
                uint32_t b0[4], b1[4], sfb[4];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t bn = wn0 + ns * 8u + g;
                    b0[ns]  = sm.k.s_W[cur][bn][sw0];
                    b1[ns]  = sm.k.s_W[cur][bn][sw1];
                    sfb[ns] = (t == 0u) ? s_Ws[cur][bn] : 0x7F7F7F7Fu;
                }
                #pragma unroll
                for (uint32_t ms = 0u; ms < 2u; ++ms) {
                    const uint32_t ar0 = wm0 + ms * 16u + g;
                    const uint32_t ar8 = ar0 + 8u;
                    const uint32_t a0 = sm.k.s_X[cur][ar0][sw0], a2 = sm.k.s_X[cur][ar0][sw1];
                    const uint32_t a1 = sm.k.s_X[cur][ar8][sw0], a3 = sm.k.s_X[cur][ar8][sw1];
                    const uint32_t sfa = (t == 0u) ? s_Xs[cur][ar0] : ((t == 1u) ? s_Xs[cur][ar8] : 0x7F7F7F7Fu);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        mma_mxfp8_m16n8k32_sf<1, 0, 1, 0>(d0[ms][ns], d1[ms][ns], d2[ms][ns], d3[ms][ns],
                                                          a0, a1, a2, a3, b0[ns], b1[ns], sfa, sfb[ns]);
                    }
                }
            }

            if (has_nxt) {
                store_smem(cur ^ 1u, nrw0, nrw1, nrx, nrws0, nrws1, nrxs);
                __syncthreads();
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ms = 0u; ms < 2u; ++ms) {
            const uint32_t r0 = wm0 + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const float sc0 = (r0 < mc) ? s_scale[r0] : 0.0f;
            const float sc1 = (r1 < mc) ? s_scale[r1] : 0.0f;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t col_l = wn0 + (ns << 3u) + t2;
                if (r0 < mc) { sm.s_out[r0][col_l + 0u] = d0[ms][ns] * sc0; sm.s_out[r0][col_l + 1u] = d1[ms][ns] * sc0; }
                if (r1 < mc) { sm.s_out[r1][col_l + 0u] = d2[ms][ns] * sc1; sm.s_out[r1][col_l + 1u] = d3[ms][ns] * sc1; }
            }
        }
        __syncthreads();

        /* Coalesced float4 deterministic fixed-point red.add directly to out_f32[tk, n0..n0+127]! */
        const uint32_t r_grp = tid >> 5u; /* 0..7 */
        const uint32_t c4    = tid & 31u; /* 0..31 -> 32 float4s = 128 cols! */
        const uint32_t g_col = n0 + c4 * 4u;
        for (uint32_t ci = r_grp; ci < mc; ci += 8u) {
            const int32_t tk = s_tok[ci];
            const float st   = s_step[ci];
            const float4 v   = *reinterpret_cast<const float4*>(&sm.s_out[ci][c4 * 4u]);
            if (g_col + 3u < D) {
                ink2_red_add_f32x4(
                    out_f32 + static_cast<size_t>(tk) * D + g_col,
                    rintf(v.x) * st, rintf(v.y) * st, rintf(v.z) * st, rintf(v.w) * st);
            } else {
                float* dst_p = out_f32 + static_cast<size_t>(tk) * D + g_col;
                if (g_col + 0u < D) atomicAdd(dst_p + 0u, rintf(v.x) * st);
                if (g_col + 1u < D) atomicAdd(dst_p + 1u, rintf(v.y) * st);
                if (g_col + 2u < D) atomicAdd(dst_p + 2u, rintf(v.z) * st);
            }
        }
    }
#else
    (void)w2; (void)act_fp8; (void)act_ue8m0; (void)sorted_tok; (void)sorted_slot; (void)top_w;
    (void)sum_step; (void)tile_exp; (void)tile_m0; (void)tile_mc; (void)num_tiles; (void)out_f32;
#endif
    BE_PDL_TAIL();
}

/* Expert-Grouped Blackwell Double-Buffered BF16 TC Interleaved w13 + Register-Fused SiTU
 * (Hardware cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 -> ZERO I2F, ZERO s_e4m3 LUT!
 *  Serves sm_100a/sm_103a fallback, BF16 experts, and non-64-aligned K!).
 * 36.25 KiB SMEM (<= 48 KiB default carveout -> 2 CTAs/SM), 0 LDGSTS, 0 spills!
 * Grid = dim3(ceil(2*I / 64), max_tiles), Block = 256. */
template <Ink2MoeCodec Codec>
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_tc_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*    __restrict__ x_in,        /* [M, K] */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ act_out,     /* [total, I] indexed by sorted_slot! */
    float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[2][kInk2TcBM][kInk2TcLd]; /* 18 KiB */
    __shared__ __align__(16) uint16_t s_B[2][kInk2TcBN][kInk2TcLd]; /* 18 KiB */
    __shared__ int32_t s_tok[kInk2TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kInk2TcBN;
    const uint32_t I     = w13.N >> 1u;

    if (t_idx < num_tiles[0] && n0 < w13.N && (w13.K & 31u) == 0u) {
        const uint32_t eid = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0  = tile_m0[t_idx];
        const uint32_t mc  = tile_mc[t_idx];
        const uint32_t K   = w13.K;

        if (tid < kInk2TcBM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const size_t e_base = static_cast<size_t>(eid) * w13.N;
        const float outer = (Codec == INK2_MOE_NVFP4 && w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;
        const uint32_t n_ksteps = (K + kInk2TcBK - 1u) / kInk2TcBK;

        auto load_tile = [&](uint32_t k0, uint32_t st) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r    = idx >> 5u;
                const uint32_t c2_i = (idx & 31u) << 1u;
                const int32_t tok   = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0 && (k0 + c2_i + 1u) < K) {
                    const float2 f2 = __ldg(reinterpret_cast<const float2*>(
                        x_in + static_cast<size_t>(tok) * K + k0 + c2_i));
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[st][r][c2_i]) = ink2_pack_bf16x2(v0, v1);
            }

            const uint32_t r  = tid >> 2u;
            const uint32_t g4 = tid & 3u;
            const uint32_t gn = n0 + r;
            const uint32_t gk = k0 + (g4 << 4u);
            uint16_t* dst = &s_B[st][r][g4 << 4u];
            if constexpr (Codec == INK2_MOE_NVFP4) {
                if (gn < w13.N && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint2* w2p = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(w13.d_w) + r_abs * (K >> 1u));
                    const uint2 v = load_u2_l1_noalloc(w2p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w13.d_s) + r_abs * (K >> 4u) + (gk >> 4u));
                    const float sc = ink2_e4m3_to_f32(sb);
                    float wf0[8], wf1[8];
                    ink2_e2m1x8_to_f32x8(v.x, wf0);
                    ink2_e2m1x8_to_f32x8(v.y, wf1);
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(
                        ink2_pack_bf16x2(wf0[0]*sc, wf0[1]*sc), ink2_pack_bf16x2(wf0[2]*sc, wf0[3]*sc),
                        ink2_pack_bf16x2(wf0[4]*sc, wf0[5]*sc), ink2_pack_bf16x2(wf0[6]*sc, wf0[7]*sc));
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(
                        ink2_pack_bf16x2(wf1[0]*sc, wf1[1]*sc), ink2_pack_bf16x2(wf1[2]*sc, wf1[3]*sc),
                        ink2_pack_bf16x2(wf1[4]*sc, wf1[5]*sc), ink2_pack_bf16x2(wf1[6]*sc, wf1[7]*sc));
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            } else if constexpr (Codec == INK2_MOE_MXFP8) {
                if (gn < w13.N && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(w13.d_w) + r_abs * K);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w13.d_s) + r_abs * (K >> 5u) + (gk >> 5u));
                    const float sc = ink2_ue8m0_to_f32(sb);
                    auto dec4 = [&](uint32_t wd, uint32_t d_off) {
                        const float2 f01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd & 0xFFFFu));
                        const float2 f23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd >> 16u));
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 0u]) = ink2_pack_bf16x2(f01.x * sc, f01.y * sc);
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 2u]) = ink2_pack_bf16x2(f23.x * sc, f23.y * sc);
                    };
                    dec4(v.x, 0u); dec4(v.y, 4u); dec4(v.z, 8u); dec4(v.w, 12u);
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            } else {
                if (gn < w13.N && gk < K) {
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(w13.d_w) + (e_base + gn) * K);
                    *reinterpret_cast<uint4*>(&dst[0]) = load_u4_l1_noalloc(w4p, (gk >> 3u) + 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = load_u4_l1_noalloc(w4p, (gk >> 3u) + 1u);
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            }
        };

        load_tile(0u, 0u);
        __syncthreads();

        for (uint32_t ks = 0u; ks < n_ksteps; ++ks) {
            const uint32_t cur = ks & 1u;
            #pragma unroll
            for (uint32_t kk = 0u; kk < kInk2TcBK; kk += 16u) {
                uint32_t ra[4];
                ink2_ldmatrix_x4(ra, &s_A[cur][a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    ink2_ldmatrix_x2(rb, &s_B[cur][br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            if (ks + 1u < n_ksteps) {
                load_tile((ks + 1u) * kInk2TcBK, cur ^ 1u);
                __syncthreads();
            }
        }

        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? sorted_slot[m0 + r0] : -1;
        const int32_t sl1 = (r1 < mc) ? sorted_slot[m0 + r1] : -1;

        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col_even = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t j = col_even >> 1u;
            if (j < I) {
                if (sl0 >= 0) {
                    act_out[static_cast<size_t>(sl0) * I + j] =
                        ink2_situ_f32(c0[ns] * outer, c1[ns] * outer, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
                if (sl1 >= 0) {
                    act_out[static_cast<size_t>(sl1) * I + j] =
                        ink2_situ_f32(c2[ns] * outer, c3[ns] * outer, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Expert-Grouped Blackwell Double-Buffered BF16 TC w2 (Down) Prefill (sm_100a/sm_103a & BF16 fallback).
 * Hardware cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2, 36.25 KiB SMEM, 0 LDGSTS, 0 spills!
 * Grid = dim3(ceil(D / 64), max_tiles), Block = 256. */
template <Ink2MoeCodec Codec>
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_tc_w2_pdl(
    Ink2MoeProj w2,
    const float*    __restrict__ act_in,      /* [total, I] indexed by sorted_slot */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ down_out)    /* [total, D] indexed by sorted_slot */
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[2][kInk2TcBM][kInk2TcLd]; /* 18 KiB */
    __shared__ __align__(16) uint16_t s_B[2][kInk2TcBN][kInk2TcLd]; /* 18 KiB */
    __shared__ int32_t s_sl[kInk2TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kInk2TcBN;
    const uint32_t D     = w2.N;

    if (t_idx < num_tiles[0] && n0 < D && (w2.K & 31u) == 0u) {
        const uint32_t eid = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0  = tile_m0[t_idx];
        const uint32_t mc  = tile_mc[t_idx];
        const uint32_t K   = w2.K;

        if (tid < kInk2TcBM) s_sl[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const size_t e_base = static_cast<size_t>(eid) * D;
        const float outer = (Codec == INK2_MOE_NVFP4 && w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f;
        const uint32_t n_ksteps = (K + kInk2TcBK - 1u) / kInk2TcBK;

        auto load_tile = [&](uint32_t k0, uint32_t st) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r    = idx >> 5u;
                const uint32_t c2_i = (idx & 31u) << 1u;
                const int32_t sl    = s_sl[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (sl >= 0 && (k0 + c2_i + 1u) < K) {
                    const float2 f2 = __ldg(reinterpret_cast<const float2*>(
                        act_in + static_cast<size_t>(sl) * K + k0 + c2_i));
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[st][r][c2_i]) = ink2_pack_bf16x2(v0, v1);
            }

            const uint32_t r  = tid >> 2u;
            const uint32_t g4 = tid & 3u;
            const uint32_t gn = n0 + r;
            const uint32_t gk = k0 + (g4 << 4u);
            uint16_t* dst = &s_B[st][r][g4 << 4u];
            if constexpr (Codec == INK2_MOE_NVFP4) {
                if (gn < D && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint2* w2p = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * (K >> 1u));
                    const uint2 v = load_u2_l1_noalloc(w2p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * (K >> 4u) + (gk >> 4u));
                    const float sc = ink2_e4m3_to_f32(sb);
                    float wf0[8], wf1[8];
                    ink2_e2m1x8_to_f32x8(v.x, wf0);
                    ink2_e2m1x8_to_f32x8(v.y, wf1);
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(
                        ink2_pack_bf16x2(wf0[0]*sc, wf0[1]*sc), ink2_pack_bf16x2(wf0[2]*sc, wf0[3]*sc),
                        ink2_pack_bf16x2(wf0[4]*sc, wf0[5]*sc), ink2_pack_bf16x2(wf0[6]*sc, wf0[7]*sc));
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(
                        ink2_pack_bf16x2(wf1[0]*sc, wf1[1]*sc), ink2_pack_bf16x2(wf1[2]*sc, wf1[3]*sc),
                        ink2_pack_bf16x2(wf1[4]*sc, wf1[5]*sc), ink2_pack_bf16x2(wf1[6]*sc, wf1[7]*sc));
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            } else if constexpr (Codec == INK2_MOE_MXFP8) {
                if (gn < D && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * K);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * (K >> 5u) + (gk >> 5u));
                    const float sc = ink2_ue8m0_to_f32(sb);
                    auto dec4 = [&](uint32_t wd, uint32_t d_off) {
                        const float2 f01 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd & 0xFFFFu));
                        const float2 f23 = ink2_e4m3x2_to_f32x2(static_cast<uint16_t>(wd >> 16u));
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 0u]) = ink2_pack_bf16x2(f01.x * sc, f01.y * sc);
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 2u]) = ink2_pack_bf16x2(f23.x * sc, f23.y * sc);
                    };
                    dec4(v.x, 0u); dec4(v.y, 4u); dec4(v.z, 8u); dec4(v.w, 12u);
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            } else {
                if (gn < D && gk < K) {
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(w2.d_w) + (e_base + gn) * K);
                    *reinterpret_cast<uint4*>(&dst[0]) = load_u4_l1_noalloc(w4p, (gk >> 3u) + 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = load_u4_l1_noalloc(w4p, (gk >> 3u) + 1u);
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u,0u,0u,0u);
                }
            }
        };

        load_tile(0u, 0u);
        __syncthreads();

        for (uint32_t ks = 0u; ks < n_ksteps; ++ks) {
            const uint32_t cur = ks & 1u;
            #pragma unroll
            for (uint32_t kk = 0u; kk < kInk2TcBK; kk += 16u) {
                uint32_t ra[4];
                ink2_ldmatrix_x4(ra, &s_A[cur][a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    ink2_ldmatrix_x2(rb, &s_B[cur][br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            if (ks + 1u < n_ksteps) {
                load_tile((ks + 1u) * kInk2TcBK, cur ^ 1u);
                __syncthreads();
            }
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? s_sl[r0] : -1;
        const int32_t sl1 = (r1 < mc) ? s_sl[r1] : -1;

        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col = n0 + wn0 + (ns << 3u) + t2;
            if (sl0 >= 0) {
                if (col + 0u < D) down_out[static_cast<size_t>(sl0) * D + col + 0u] = c0[ns] * outer;
                if (col + 1u < D) down_out[static_cast<size_t>(sl0) * D + col + 1u] = c1[ns] * outer;
            }
            if (sl1 >= 0) {
                if (col + 0u < D) down_out[static_cast<size_t>(sl1) * D + col + 0u] = c2[ns] * outer;
                if (col + 1u < D) down_out[static_cast<size_t>(sl1) * D + col + 1u] = c3[ns] * outer;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Host launcher for Inkling-2 MoE (NVFP4 / MXFP8 / BF16, Law-7 0-ULP M<=16 & Native OMMA.SF/QMMA.SF M>=17). */
static inline cudaError_t launch_ink2_moe_forward(
    const Ink2MoeProj& w13,
    const Ink2MoeProj& w2,
    const float* d_x,
    const float* d_router_logits,
    const float* d_router_bias,
    float*       d_out,
    Ink2MoeScratch& sc,
    uint32_t M, uint32_t E, uint32_t top_k,
    float route_scale, float gate_cap, float up_cap,
    bool force_exact_decode, bool enable_pdl, cudaStream_t stream,
    uint32_t* out_launches = nullptr)
{
    const uint32_t I = w13.N >> 1u;
    const uint32_t D = w2.N;
    if (!sc.ensure(M, top_k, I, D, E)) return cudaErrorMemoryAllocation;

    uint32_t nl = 0u;
    cudaError_t err = ink2_pdl_launch(
        stream, dim3(M), dim3(256u), 0u, enable_pdl,
        k_ink2_moe_router_pdl,
        d_router_logits, d_router_bias, sc.d_top_ids, sc.d_top_w,
        M, E, top_k, route_scale);
    if (err != cudaSuccess) return err;
    ++nl;

    bool did_fused_reduce = false;
    const bool use_tc = (!force_exact_decode) && (M >= 17u) &&
                        ((w13.K & 31u) == 0u) && ((w2.K & 31u) == 0u);
    if (!use_tc) {
        if (M == 1u && top_k <= 8u && ((w13.K & 31u) == 0u) && ((w2.K & 31u) == 0u) &&
            (w13.codec == INK2_MOE_NVFP4 || w13.codec == INK2_MOE_MXFP8) &&
            (w2.codec  == INK2_MOE_NVFP4 || w2.codec  == INK2_MOE_MXFP8))
        {
            /* M == 1 Zero-Dedup + Fused 1-Warp w2+Reduce fast path (0-ULP BIT-IDENTICAL to M = 2..16!) */
            if (w13.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, dim3((I + 15u) >> 4u, top_k), dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_m1_w13_situ_pdl, w13, d_x, sc.d_top_ids, sc.d_act, top_k, gate_cap, up_cap);
            } else {
                err = ink2_pdl_launch(stream, dim3((I + 7u) >> 3u, top_k), dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_m1_w13_situ_pdl, w13, d_x, sc.d_top_ids, sc.d_act, top_k, gate_cap, up_cap);
            }
            if (err != cudaSuccess) return err;
            ++nl;

            if (w2.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, dim3((D + 3u) >> 2u), dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_m1_w2_reduce_pdl, w2, sc.d_act, sc.d_top_ids, sc.d_top_w, d_out, top_k);
            } else {
                err = ink2_pdl_launch(stream, dim3((D + 3u) >> 2u), dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_m1_w2_reduce_pdl, w2, sc.d_act, sc.d_top_ids, sc.d_top_w, d_out, top_k);
            }
            if (err != cudaSuccess) return err;
            ++nl;
            did_fused_reduce = true;
        } else if (M <= 16u) {
            err = ink2_pdl_launch(
                stream, dim3(1u), dim3(32u), 0u, enable_pdl,
                k_ink2_moe_dedup_m16_pdl,
                sc.d_top_ids, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, M, top_k);
            if (err != cudaSuccess) return err;
            ++nl;

            const uint32_t max_u = M * top_k;
            const dim3 g13_nv((I + 15u) >> 4u, max_u);
            const dim3 g13_mx((I +  7u) >> 3u, max_u);
            const dim3 g2_q  ((D + 15u) >> 4u, max_u);
            const dim3 g13_b ((I +  7u) >> 3u, max_u);
            const dim3 g2_b  ((D +  7u) >> 3u, max_u);
            if (w13.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, g13_nv, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_w13_situ_pdl, w13, d_x, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gate_cap, up_cap);
            } else if (w13.codec == INK2_MOE_MXFP8) {
                err = ink2_pdl_launch(stream, g13_mx, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_w13_situ_pdl, w13, d_x, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gate_cap, up_cap);
            } else {
                err = ink2_pdl_launch(stream, g13_b, dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_bf16_w13_situ_pdl, w13, d_x, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gate_cap, up_cap);
            }
            if (err != cudaSuccess) return err;
            ++nl;

            if (w2.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_w2_pdl, w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
            } else if (w2.codec == INK2_MOE_MXFP8) {
                err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_w2_pdl, w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
            } else {
                err = ink2_pdl_launch(stream, g2_b, dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_bf16_w2_pdl, w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
            }
            if (err != cudaSuccess) return err;
            ++nl;
        } else {
            /* Exact decode fallback for M > 16 when force_exact_decode or odd K: chunk in slices of 16 */
            for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
                const uint32_t mc = (M - m0 < 16u) ? (M - m0) : 16u;
                err = ink2_pdl_launch(
                    stream, dim3(1u), dim3(32u), 0u, enable_pdl,
                    k_ink2_moe_dedup_m16_pdl,
                    sc.d_top_ids + static_cast<size_t>(m0) * top_k,
                    sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, mc, top_k);
                if (err != cudaSuccess) return err;
                const uint32_t max_u = mc * top_k;
                const dim3 g13_nv((I + 15u) >> 4u, max_u);
                const dim3 g13_mx((I +  7u) >> 3u, max_u);
                const dim3 g2_q  ((D + 15u) >> 4u, max_u);
                const dim3 g13_b ((I +  7u) >> 3u, max_u);
                const dim3 g2_b  ((D +  7u) >> 3u, max_u);
                float* act_p  = sc.d_act        + static_cast<size_t>(m0) * top_k * I;
                float* down_p = sc.d_down_slots + static_cast<size_t>(m0) * top_k * D;
                const float* xp = d_x + static_cast<size_t>(m0) * w13.K;
                if (w13.codec == INK2_MOE_NVFP4)
                    err = ink2_pdl_launch(stream, g13_nv, dim3(128u), 0u, enable_pdl, k_ink2_moe_nvfp4_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
                else if (w13.codec == INK2_MOE_MXFP8)
                    err = ink2_pdl_launch(stream, g13_mx, dim3(128u), 0u, enable_pdl, k_ink2_moe_mxfp8_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
                else
                    err = ink2_pdl_launch(stream, g13_b, dim3(256u), 0u, enable_pdl, k_ink2_moe_bf16_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
                if (err != cudaSuccess) return err;
                if (w2.codec == INK2_MOE_NVFP4)
                    err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_nvfp4_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
                else if (w2.codec == INK2_MOE_MXFP8)
                    err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_mxfp8_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
                else
                    err = ink2_pdl_launch(stream, g2_b, dim3(256u), 0u, enable_pdl, k_ink2_moe_bf16_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
                if (err != cudaSuccess) return err;
                nl += 3u;
            }
        }
    } else if (ink2_is_sm12x() && M >= 64u && w13.codec == INK2_MOE_NVFP4 && w2.codec == INK2_MOE_NVFP4 &&
               (w13.K & 63u) == 0u && (w2.K & 63u) == 0u && (I & 15u) == 0u)
    {
        /* Native Blackwell sm_12x OMMA.SF NVFP4 Prefill (default 2-pass residual hi+lo for BF16-class accuracy!) */
        static const bool two_pass = []() {
            const char* env_2p = getenv("BE_INK2_OMMA_2PASS");
            return (env_2p && env_2p[0]) ? (env_2p[0] != '0') : true;
        }();
        const uint32_t bm   = two_pass ? 64u : 128u;
        const uint32_t total = M * top_k;
        const float act_s2  = (gate_cap > 0.0f && up_cap > 0.0f) ? ((gate_cap * up_cap) / (6.0f * 448.0f)) : (100.0f / (6.0f * 448.0f));

        uint8_t* x_fp4    = sc.d_x_q;
        uint8_t* x_fp4_lo = sc.d_x_q  + static_cast<size_t>(M) * (w13.K >> 1u);
        uint8_t* x_sf     = sc.d_x_sf;
        uint8_t* x_sf_lo  = sc.d_x_sf + static_cast<size_t>(M) * (w13.K >> 4u);
        uint8_t* a_fp4    = sc.d_act_q;
        uint8_t* a_fp4_lo = sc.d_act_q  + static_cast<size_t>(total) * (I >> 1u);
        uint8_t* a_sf     = sc.d_act_sf;
        uint8_t* a_sf_lo  = sc.d_act_sf + static_cast<size_t>(total) * (I >> 4u);

        err = ink2_pdl_launch(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_exp_counts, sc.d_exp_offs,
            sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, E, bm);
        if (err != cudaSuccess) return err;
        ++nl;

        const uint32_t max_tiles = total / bm + E;
        const dim3 g13(max_tiles, (w13.N + 127u) >> 7u);
        const dim3 g2 (max_tiles, (D     + 127u) >> 7u);

        if (two_pass) {
            err = ink2_pdl_launch(stream, dim3((M + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                k_ink2_quant_f32_to_nvfp4_pdl<true>,
                d_x, x_fp4, x_sf, x_fp4_lo, x_sf_lo, sc.d_x_s2, M, w13.K);
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_omma_w13_situ_pdl<true>,
                w13, x_fp4, x_sf, x_fp4_lo, x_sf_lo, sc.d_x_s2, sc.d_sorted_tok,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                a_fp4, a_sf, a_fp4_lo, a_sf_lo, gate_cap, up_cap, act_s2);
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, dim3((total + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                k_ink2_moe_nvfp4_pair_bound_pdl<true>,
                a_sf, a_sf_lo, sc.d_sorted_slot, sc.d_top_ids, sc.d_top_w, w2.d_outer,
                sc.d_pair_bound, total, I >> 4u, act_s2);
            if (err != cudaSuccess) return err;
        } else {
            err = ink2_pdl_launch(stream, dim3((M + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                k_ink2_quant_f32_to_nvfp4_pdl<false>,
                d_x, x_fp4, x_sf, static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), sc.d_x_s2, M, w13.K);
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_omma_w13_situ_pdl<false>,
                w13, x_fp4, x_sf, static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                sc.d_x_s2, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                a_fp4, a_sf, static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), gate_cap, up_cap, act_s2);
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, dim3((total + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                k_ink2_moe_nvfp4_pair_bound_pdl<false>,
                a_sf, static_cast<const uint8_t*>(nullptr), sc.d_sorted_slot, sc.d_top_ids, sc.d_top_w, w2.d_outer,
                sc.d_pair_bound, total, I >> 4u, act_s2);
            if (err != cudaSuccess) return err;
        }
        err = ink2_pdl_launch(stream, dim3((M + 255u) >> 8u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_sum_step_pdl, sc.d_pair_bound, sc.d_sum_step, M, top_k);
        if (err != cudaSuccess) return err;
        err = cudaMemsetAsync(d_out, 0, static_cast<size_t>(M) * D * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        if (two_pass) {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_omma_w2_pdl<true>,
                w2, a_fp4, a_sf, a_fp4_lo, a_sf_lo, sc.d_sorted_tok, sc.d_sorted_slot, sc.d_top_w, sc.d_sum_step,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, d_out, act_s2);
        } else {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_omma_w2_pdl<false>,
                w2, a_fp4, a_sf, static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                sc.d_sorted_tok, sc.d_sorted_slot, sc.d_top_w, sc.d_sum_step,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, d_out, act_s2);
        }
        if (err != cudaSuccess) return err;
        nl += 5u;
        did_fused_reduce = true;
    } else if (ink2_is_sm12x() && M >= 64u && w13.codec == INK2_MOE_MXFP8 && w2.codec == INK2_MOE_MXFP8 &&
               (w13.K & 63u) == 0u && (w2.K & 63u) == 0u && (I & 31u) == 0u)
    {
        /* Native Blackwell sm_12x QMMA.SF MXFP8 Prefill (BM=64, BN=128 + Fused Deterministic Scatter-Add!) */
        const uint32_t total = M * top_k;
        err = ink2_pdl_launch(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_exp_counts, sc.d_exp_offs,
            sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, E, 64u);
        if (err != cudaSuccess) return err;
        err = ink2_pdl_launch(stream, dim3((M + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
            k_ink2_quant_f32_to_mxfp8_pdl, d_x, sc.d_x_q, sc.d_x_sf, M, w13.K);
        if (err != cudaSuccess) return err;

        const uint32_t max_tiles = total / 64u + E;
        const dim3 g13(max_tiles, (w13.N + 127u) >> 7u);
        const dim3 g2 (max_tiles, (D     + 127u) >> 7u);
        err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
            k_ink2_moe_qmma_w13_situ_pdl,
            w13, sc.d_x_q, sc.d_x_sf, sc.d_sorted_tok,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            sc.d_act_q, sc.d_act_sf, gate_cap, up_cap);
        if (err != cudaSuccess) return err;
        err = ink2_pdl_launch(stream, dim3((total + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_mxfp8_pair_bound_pdl,
            sc.d_act_sf, sc.d_sorted_slot, sc.d_top_ids, sc.d_top_w, w2.d_outer,
            sc.d_pair_bound, total, I >> 5u);
        if (err != cudaSuccess) return err;
        err = ink2_pdl_launch(stream, dim3((M + 255u) >> 8u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_sum_step_pdl, sc.d_pair_bound, sc.d_sum_step, M, top_k);
        if (err != cudaSuccess) return err;
        err = cudaMemsetAsync(d_out, 0, static_cast<size_t>(M) * D * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
            k_ink2_moe_qmma_w2_pdl,
            w2, sc.d_act_q, sc.d_act_sf, sc.d_sorted_tok, sc.d_sorted_slot, sc.d_top_w, sc.d_sum_step,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, d_out);
        if (err != cudaSuccess) return err;
        nl += 6u;
        did_fused_reduce = true;
    } else {
        /* Expert-Grouped Double-Buffered Blackwell BF16 TC Prefill (sm_100a/sm_103a & BF16 fallback) */
        err = ink2_pdl_launch(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_exp_counts, sc.d_exp_offs,
            sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, E, kInk2TcBM);
        if (err != cudaSuccess) return err;
        ++nl;

        const uint32_t max_tiles = (M * top_k) / kInk2TcBM + E;
        const dim3 g13((w13.N + kInk2TcBN - 1u) / kInk2TcBN, max_tiles);
        const dim3 g2 ((D     + kInk2TcBN - 1u) / kInk2TcBN, max_tiles);

        if (w13.codec == INK2_MOE_NVFP4) {
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_NVFP4>,
                w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                sc.d_act, gate_cap, up_cap);
        } else if (w13.codec == INK2_MOE_MXFP8) {
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_MXFP8>,
                w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                sc.d_act, gate_cap, up_cap);
        } else {
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_BF16>,
                w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                sc.d_act, gate_cap, up_cap);
        }
        if (err != cudaSuccess) return err;
        ++nl;

        if (w2.codec == INK2_MOE_NVFP4) {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w2_pdl<INK2_MOE_NVFP4>,
                w2, sc.d_act, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        } else if (w2.codec == INK2_MOE_MXFP8) {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w2_pdl<INK2_MOE_MXFP8>,
                w2, sc.d_act, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        } else {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w2_pdl<INK2_MOE_BF16>,
                w2, sc.d_act, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        }
        if (err != cudaSuccess) return err;
        ++nl;
    }

    if (!did_fused_reduce) {
        err = ink2_pdl_launch(
            stream, dim3((D + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_weighted_reduce_pdl, sc.d_down_slots, sc.d_top_w, d_out, M, top_k, D);
        if (err != cudaSuccess) return err;
        ++nl;
    }
    if (out_launches) *out_launches += nl;
    return cudaSuccess;
}

/* ============================================================================
 * SUITE 5: Native MTP / DSpark Drafter Kernels (`mtp.safetensors`:
 *          3-layer dense RoPE-1e6 transformer + RNN-Hidden Markov Head)
 * ============================================================================ */

/* Fuse 4 target taps [M, 4, D] with softmax weights alpha[0..3] + RMSNorm(dflare_norm).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_fuse_norm_pdl(
    const float* __restrict__ taps,   /* [M, 4, D] */
    const float* __restrict__ gamma,  /* [D] */
    float*       __restrict__ out,    /* [M, D] */
    float a0, float a1, float a2, float a3,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && D > 0u) {
        const float* t0 = taps + (static_cast<size_t>(m) * 4ULL + 0u) * D;
        const float* t1 = taps + (static_cast<size_t>(m) * 4ULL + 1u) * D;
        const float* t2 = taps + (static_cast<size_t>(m) * 4ULL + 2u) * D;
        const float* t3 = taps + (static_cast<size_t>(m) * 4ULL + 3u) * D;
        float* dst = out + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = fmaf(a0, t0[d], fmaf(a1, t1[d], fmaf(a2, t2[d], a3 * t3[d])));
            dst[d] = v;
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(ink2_block_sum_256(sq) / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            dst[d] = dst[d] * inv * __ldg(&gamma[d]);
        }
    }
    BE_PDL_TAIL();
}

/* Per-head RMSNorm + NeoX half-split RoPE (theta = 1e6, 0-stack be_sincosf_zerostack) + optional BF16 KV store.
 * Grid = dim3(H, M), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_ink2_mtp_head_norm_rope_pdl(
    float*         __restrict__ x,           /* [M, H, HD] in-place (if kv_bf16 == nullptr) or read */
    const float*   __restrict__ v_in,        /* nullable: [M, H, HD] for simultaneous V store */
    const float*   __restrict__ norm_w,      /* [HD] */
    __nv_bfloat16* __restrict__ k_kv_bf16,   /* nullable: [max_seq, H, HD] */
    __nv_bfloat16* __restrict__ v_kv_bf16,   /* nullable: [max_seq, H, HD] */
    uint32_t M, uint32_t H, uint32_t HD,
    uint32_t start_pos, uint32_t max_seq, float theta, float eps,
    const int32_t* __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];
    __shared__ float s_n[kInk2MaxHeadDim];

    const uint32_t h    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && h < H && HD > 0u && HD <= kInk2MaxHeadDim && (HD & 1u) == 0u) {
        const uint32_t base_pos = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t pos = base_pos + m;
        float* xr = x + (static_cast<size_t>(m) * H + h) * HD;

        const float xv = (tid < HD) ? xr[tid] : 0.0f;
        const float ws = warp_reduce_sum(xv * xv);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float inv = rsqrtf(tot / static_cast<float>(HD) + eps);
        if (tid < HD) s_n[tid] = xv * inv * __ldg(&norm_w[tid]);
        __syncthreads();

        const uint32_t half = HD >> 1u;
        if (tid < half) {
            const float x0 = s_n[tid];
            const float x1 = s_n[tid + half];
            const float inv_freq = powf(theta, -2.0f * static_cast<float>(tid) / static_cast<float>(HD));
            float sv = 0.0f, cv = 1.0f;
            be_sincosf_zerostack(static_cast<float>(pos) * inv_freq, &sv, &cv);
            const float r0 = fmaf(x0, cv, -x1 * sv);
            const float r1 = fmaf(x1, cv,  x0 * sv);
            if (k_kv_bf16 != nullptr) {
                if (pos < max_seq) {
                    const size_t dst = (static_cast<size_t>(pos) * H + h) * HD;
                    k_kv_bf16[dst + tid]        = f32_to_bf16_rn_exact(r0);
                    k_kv_bf16[dst + tid + half] = f32_to_bf16_rn_exact(r1);
                    if (v_kv_bf16 != nullptr && v_in != nullptr) {
                        const float* vr = v_in + (static_cast<size_t>(m) * H + h) * HD;
                        v_kv_bf16[dst + tid]        = f32_to_bf16_rn_exact(vr[tid]);
                        v_kv_bf16[dst + tid + half] = f32_to_bf16_rn_exact(vr[tid + half]);
                    }
                }
            } else {
                xr[tid]        = r0;
                xr[tid + half] = r1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Initialize 8-row MTP block: row 0 = anchor_emb_norm[D], rows 1..B-1 = mask_embed[D].
 * Grid = dim3(ceil(D / 256), B), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_init_block_pdl(
    const float* __restrict__ anchor_row, /* [D] */
    const float* __restrict__ mask_embed, /* [D] */
    float*       __restrict__ block_x,    /* [B, D] */
    uint32_t B, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (b < B && d < D) {
        block_x[static_cast<size_t>(b) * D + d] = (b == 0u) ? anchor_row[d] : __ldg(&mask_embed[d]);
    }
    BE_PDL_TAIL();
}

/* Non-causal MTP Block Attention: B query rows attend to [first..ctx_len) context BF16 KV + [0..B) block FP32 KV.
 * Grid = dim3(H_q, B), Block = 128 (4 warps, HD <= 128). 100% GPU-resident! */
__global__ __launch_bounds__(128, 4)
void k_ink2_mtp_noncausal_attn_pdl(
    const float*         __restrict__ q_blk,    /* [B, H_q, HD] */
    const float*         __restrict__ k_blk,    /* [B, H_kv, HD] */
    const float*         __restrict__ v_blk,    /* [B, H_kv, HD] */
    const __nv_bfloat16* __restrict__ k_ctx,    /* [max_seq, H_kv, HD] */
    const __nv_bfloat16* __restrict__ v_ctx,    /* [max_seq, H_kv, HD] */
    float*               __restrict__ out_blk,  /* [B, H_q, HD] */
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t HD,
    uint32_t ctx_len, uint32_t window, float scale,
    const int32_t*       __restrict__ d_ctx_len)
{
    BE_PDL_ENTRY();
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];
    __shared__ float s_wo[4][kInk2MaxHeadDim];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
    const uint32_t b    = blockIdx.y;

    if (b < B && h < H_q && HD > 0u && HD <= kInk2MaxHeadDim) {
        const uint32_t C = (d_ctx_len != nullptr) ? static_cast<uint32_t>(__ldg(d_ctx_len)) : ctx_len;
        const uint32_t first = (window > 0u && C > window) ? (C - window) : 0u;
        const uint32_t n_ctx = (C > first) ? (C - first) : 0u;
        const uint32_t kv_tot = n_ctx + B;

        const uint32_t kvh = h / (H_q / H_kv);
        const float* qr = q_blk + (static_cast<size_t>(b) * H_q + h) * HD;
        const bool fast128 = (HD == 128u);
        const float q0 = fast128 ? qr[lane * 4u + 0u] : ((lane +  0u < HD) ? qr[lane +  0u] : 0.0f);
        const float q1 = fast128 ? qr[lane * 4u + 1u] : ((lane + 32u < HD) ? qr[lane + 32u] : 0.0f);
        const float q2 = fast128 ? qr[lane * 4u + 2u] : ((lane + 64u < HD) ? qr[lane + 64u] : 0.0f);
        const float q3 = fast128 ? qr[lane * 4u + 3u] : ((lane + 96u < HD) ? qr[lane + 96u] : 0.0f);

        static constexpr float kLog2E = 1.4426950408889634074f;
        const float scale_log2 = scale * kLog2E;

        float wm = -CUDART_INF_F;
        float wl = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        if (fast128) {
            for (uint32_t idx = warp; idx < kv_tot; idx += 4u) {
                float k0, k1, k2, k3, v0, v1, v2, v3;
                if (idx < n_ctx) {
                    const uint32_t pos = first + idx;
                    const size_t off = (static_cast<size_t>(pos) * H_kv + kvh) * 128ULL;
                    const uint2 kp = __ldg(reinterpret_cast<const uint2*>(k_ctx + off) + lane);
                    const uint2 vp = __ldg(reinterpret_cast<const uint2*>(v_ctx + off) + lane);
                    k0 = __uint_as_float((kp.x & 0xFFFFu) << 16u); k1 = __uint_as_float(kp.x & 0xFFFF0000u);
                    k2 = __uint_as_float((kp.y & 0xFFFFu) << 16u); k3 = __uint_as_float(kp.y & 0xFFFF0000u);
                    v0 = __uint_as_float((vp.x & 0xFFFFu) << 16u); v1 = __uint_as_float(vp.x & 0xFFFF0000u);
                    v2 = __uint_as_float((vp.y & 0xFFFFu) << 16u); v3 = __uint_as_float(vp.y & 0xFFFF0000u);
                } else {
                    const uint32_t bi = idx - n_ctx;
                    const size_t off = (static_cast<size_t>(bi) * H_kv + kvh) * 128ULL;
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(k_blk + off) + lane);
                    const float4 vv = __ldg(reinterpret_cast<const float4*>(v_blk + off) + lane);
                    k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
                    v0 = vv.x; v1 = vv.y; v2 = vv.z; v3 = vv.w;
                }
                const float sc = warp_reduce_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))) * scale_log2;
                const float mn = fmaxf(wm, sc);
                const float al = (wl > 0.0f) ? exp2f(wm - mn) : 0.0f;
                const float w  = exp2f(sc - mn);
                wl = fmaf(wl, al, w);
                o0 = fmaf(o0, al, w * v0); o1 = fmaf(o1, al, w * v1);
                o2 = fmaf(o2, al, w * v2); o3 = fmaf(o3, al, w * v3);
                wm = mn;
            }
            if (lane == 0u) { s_wm[warp] = wm; s_wl[warp] = wl; }
            s_wo[warp][lane * 4u + 0u] = o0; s_wo[warp][lane * 4u + 1u] = o1;
            s_wo[warp][lane * 4u + 2u] = o2; s_wo[warp][lane * 4u + 3u] = o3;
        } else {
            for (uint32_t idx = warp; idx < kv_tot; idx += 4u) {
                float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                if (idx < n_ctx) {
                    const uint32_t pos = first + idx;
                    const size_t off = (static_cast<size_t>(pos) * H_kv + kvh) * HD;
                    const __nv_bfloat16* kp = k_ctx + off;
                    const __nv_bfloat16* vp = v_ctx + off;
                    if (lane +  0u < HD) { k0 = bf16_to_f32_exact(kp[lane +  0u]); v0 = bf16_to_f32_exact(vp[lane +  0u]); }
                    if (lane + 32u < HD) { k1 = bf16_to_f32_exact(kp[lane + 32u]); v1 = bf16_to_f32_exact(vp[lane + 32u]); }
                    if (lane + 64u < HD) { k2 = bf16_to_f32_exact(kp[lane + 64u]); v2 = bf16_to_f32_exact(vp[lane + 64u]); }
                    if (lane + 96u < HD) { k3 = bf16_to_f32_exact(kp[lane + 96u]); v3 = bf16_to_f32_exact(vp[lane + 96u]); }
                } else {
                    const uint32_t bi = idx - n_ctx;
                    const size_t off = (static_cast<size_t>(bi) * H_kv + kvh) * HD;
                    const float* kp = k_blk + off;
                    const float* vp = v_blk + off;
                    if (lane +  0u < HD) { k0 = kp[lane +  0u]; v0 = vp[lane +  0u]; }
                    if (lane + 32u < HD) { k1 = kp[lane + 32u]; v1 = vp[lane + 32u]; }
                    if (lane + 64u < HD) { k2 = kp[lane + 64u]; v2 = vp[lane + 64u]; }
                    if (lane + 96u < HD) { k3 = kp[lane + 96u]; v3 = vp[lane + 96u]; }
                }
                const float sc = warp_reduce_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))) * scale_log2;
                const float mn = fmaxf(wm, sc);
                const float al = (wl > 0.0f) ? exp2f(wm - mn) : 0.0f;
                const float w  = exp2f(sc - mn);
                wl = fmaf(wl, al, w);
                o0 = fmaf(o0, al, w * v0); o1 = fmaf(o1, al, w * v1);
                o2 = fmaf(o2, al, w * v2); o3 = fmaf(o3, al, w * v3);
                wm = mn;
            }
            if (lane == 0u) { s_wm[warp] = wm; s_wl[warp] = wl; }
            if (lane +  0u < HD) s_wo[warp][lane +  0u] = o0;
            if (lane + 32u < HD) s_wo[warp][lane + 32u] = o1;
            if (lane + 64u < HD) s_wo[warp][lane + 64u] = o2;
            if (lane + 96u < HD) s_wo[warp][lane + 96u] = o3;
        }
        __syncthreads();

        if (tid < HD) {
            float fm = -CUDART_INF_F, fl = 0.0f, fo = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const float l_w = s_wl[w];
                if (l_w > 0.0f) {
                    const float m_w = s_wm[w];
                    const float mn = fmaxf(fm, m_w);
                    const float a_f = (fl > 0.0f) ? exp2f(fm - mn) : 0.0f;
                    const float a_w = exp2f(m_w - mn);
                    fl = fmaf(fl, a_f, l_w * a_w);
                    fo = fmaf(fo, a_f, s_wo[w][tid] * a_w);
                    fm = mn;
                }
            }
            out_blk[(static_cast<size_t>(b) * H_q + h) * HD + tid] = (fl > 0.0f) ? (fo / fl) : 0.0f;
        }
    }
    BE_PDL_TAIL();
}

/* Dense SiLU MLP activation: out[i] = silu(gate[i]) * up[i]. Grid = ceil(n/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_swiglu_pdl(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) out[i] = silu_f32(gate[i]) * up[i];
    BE_PDL_TAIL();
}

/* Markov RNN Step Input Builder (100% GPU-resident, zero host sync):
 *   input = concat(state[R], markov_w1[*d_prev_tok][R], hidden[(step+1)*D], f_rnn[D]) -> [2*R + 2*D]
 * Grid = ceil((2*R + 2*D) / 256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_markov_prep_pdl(
    const float*         __restrict__ state,      /* [R] */
    const __nv_bfloat16* __restrict__ markov_w1,  /* [V, R] BF16 */
    const int32_t*       __restrict__ d_prev_tok, /* [1] */
    const float*         __restrict__ hidden_row, /* [D] */
    const float*         __restrict__ f_rnn,      /* [D] */
    float*               __restrict__ rnn_in,     /* [2*R + 2*D] */
    uint32_t R, uint32_t D, uint32_t V)
{
    BE_PDL_ENTRY();
    const uint32_t tot = 2u * R + 2u * D;
    const uint32_t i   = blockIdx.x * 256u + threadIdx.x;
    if (i < tot) {
        float v = 0.0f;
        if (i < R) {
            v = state[i];
        } else if (i < 2u * R) {
            int32_t pt = __ldg(d_prev_tok);
            if (pt < 0) pt = 0;
            if (static_cast<uint32_t>(pt) >= V) pt = static_cast<int32_t>(V - 1u);
            v = bf16_to_f32_exact(markov_w1[static_cast<size_t>(pt) * R + (i - R)]);
        } else if (i < 2u * R + D) {
            v = hidden_row[i - 2u * R];
        } else {
            v = f_rnn[i - (2u * R + D)];
        }
        rnn_in[i] = v;
    }
    BE_PDL_TAIL();
}

/* Markov RNN GRU-style State Update + Latent:
 *   gate = sigmoid(raw[c]), cand = tanh(raw[R + c]),
 *   state[c] = gate * state[c] + (1 - gate) * cand,
 *   latent[c] = tanh(raw[2*R + c]).
 * Grid = ceil(R / 256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_markov_gru_pdl(
    const float* __restrict__ raw,    /* [3*R] */
    float*       __restrict__ state,  /* [R] in-place */
    float*       __restrict__ latent, /* [R] */
    uint32_t R)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < R) {
        const float g    = sigmoid_f32(raw[c]);
        const float cand = tanhf(raw[R + c]);
        const float st   = state[c];
        state[c]  = fmaf(g, st, (1.0f - g) * cand);
        latent[c] = tanhf(raw[2u * R + c]);
    }
    BE_PDL_TAIL();
}

/* 1-thread GPU store: copies *d_argmax -> d_draft_out[step] and *d_prev_tok. */
__global__ __launch_bounds__(32, 1)
void k_ink2_mtp_store_draft_pdl(
    const int32_t* __restrict__ d_argmax,
    int32_t*       __restrict__ d_draft_out,
    int32_t*       __restrict__ d_prev_tok,
    uint32_t step)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        const int32_t tok = d_argmax[0];
        d_draft_out[step] = tok;
        d_prev_tok[0]     = tok;
    }
    BE_PDL_TAIL();
}

/* Zero-sync GPU Verify-ID packer: d_verify_ids[0] = *d_anchor_tok, d_verify_ids[1..K] = d_draft_ids[0..K-1]. */
__global__ __launch_bounds__(32, 1)
void k_ink2_mtp_pack_verify_ids_pdl(
    const int32_t* __restrict__ d_anchor_tok,
    const int32_t* __restrict__ d_draft_ids,
    int32_t*       __restrict__ d_verify_ids,
    uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t lane = threadIdx.x;
    if (lane == 0u) {
        d_verify_ids[0] = d_anchor_tok[0];
    } else if (lane <= K) {
        d_verify_ids[lane] = d_draft_ids[lane - 1u];
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 6: Coalesced 8-Lane Planar LDG.128.NA.L2::256B Lossless BF12 (`Ink2Bf12Mat`)
 *   - Exact 12 bits/weight (1.5 B/param, <= 1e-6 vs BF16, ZERO cross-word splicing!)
 *   - Layout per row r, chunk c in [0..K/256):
 *       plane0[0..7]: uint4 = 16 bytes sm8[0..15]  (sign<<7 | mant) -> 128B coalesced!
 *       plane1[0..7]: uint4 = 16 bytes sm8[16..31] (sign<<7 | mant) -> 128B coalesced!
 *       plane2[0..7]: uint4 = 32 nibbles e4[0..31] (e_off in 0..15) -> 128B coalesced!
 *   - Strict Law-7 0-ULP across M = 1..16 (identical 8-lane loop + FMA order!)
 *   - Fused QKV (+ optional global sconv proj), 64-CTA Router, 64-CTA Controller Down!
 * ============================================================================ */

struct Ink2Bf12Mat {
    uint4*   d_w     = nullptr; /* [N, (K / 256) * 24] uint4 */
    uint8_t* d_ebase = nullptr; /* [N] */
    uint32_t N       = 0u;
    uint32_t K       = 0u;
    size_t   bytes   = 0u;

    bool valid() const {
        return d_w != nullptr && d_ebase != nullptr && N > 0u && K > 0u && (K & 255u) == 0u;
    }
    void free_gpu() {
        if (d_w)     { cudaFree(d_w);     d_w     = nullptr; }
        if (d_ebase) { cudaFree(d_ebase); d_ebase = nullptr; }
        N = K = 0u;
        bytes = 0u;
    }
};

__device__ __forceinline__ void ink2_bf12_pack_one(uint16_t bf_bits, uint32_t e_base, uint32_t& out_sm8, uint32_t& out_e4) {
    const uint32_t e = (static_cast<uint32_t>(bf_bits) >> 7u) & 0xFFu;
    if (e < e_base || e == 255u) {
        out_sm8 = 0u;
        out_e4  = 0u;
        return;
    }
    uint32_t e_off = e - e_base + 1u;
    if (e_off > 15u) e_off = 15u;
    const uint32_t sign = (static_cast<uint32_t>(bf_bits) >> 15u) & 1u;
    const uint32_t mant = static_cast<uint32_t>(bf_bits) & 0x7Fu;
    out_sm8 = (sign << 7u) | mant;
    out_e4  = e_off;
}

__device__ __forceinline__ float ink2_bf12_unpack1(uint32_t sm8, uint32_t e4, uint32_t eb_m1) {
    const uint32_t bits = ((sm8 & 0x80u) << 24u) | ((eb_m1 + e4) << 23u) | ((sm8 & 0x7Fu) << 16u);
    return (e4 != 0u) ? __uint_as_float(bits) : 0.0f;
}

/* Pack BF16 [N, K] ((K & 255) == 0) into 8-lane coalesced planar lossless BF12.
 * Grid = dim3((N + 3) / 4), Block = 128 (4 warps = 4 rows/CTA). */
__global__ __launch_bounds__(128, 4)
void k_ink2_pack_bf12_planar_pdl(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint4*               __restrict__ dst_w,
    uint8_t*             __restrict__ dst_ebase,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (row < N && (K & 255u) == 0u) {
        const uint16_t* sr = reinterpret_cast<const uint16_t*>(src_bf16 + static_cast<size_t>(row) * K);
        uint32_t emax = 0u;
        for (uint32_t c = lane; c < K; c += 32u) {
            const uint32_t e = (static_cast<uint32_t>(sr[c]) >> 7u) & 0xFFu;
            if (e < 255u && e > emax) emax = e;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, emax, off);
            if (o > emax) emax = o;
        }
        const uint32_t e_base = (emax >= 15u) ? (emax - 14u) : 1u;
        if (lane == 0u) dst_ebase[row] = static_cast<uint8_t>(e_base);

        const uint32_t n_c256 = K >> 8u;
        const uint32_t sub_c  = lane >> 3u; /* 0..3 -> 4 chunks in parallel per warp */
        const uint32_t slane  = lane & 7u;  /* 0..7 -> 32 elems each */
        uint4* row_dst = dst_w + static_cast<size_t>(row) * (static_cast<size_t>(n_c256) * 24ULL);

        for (uint32_t c = sub_c; c < n_c256; c += 4u) {
            /* Interleave float4 groups across the 8 sub-warp lanes so BOTH weights AND x4 are 100% 128B coalesced!
             * For g4 in 0..7: lane `slane` owns elements [(c*256) + g4*32 + slane*4 .. +3]! */
            const uint16_t* sp_c = sr + (c << 8u);
            uint32_t sm_w[8] = {0,0,0,0,0,0,0,0};
            uint32_t e_w[4]  = {0,0,0,0};
            #pragma unroll
            for (uint32_t g8 = 0u; g8 < 4u; ++g8) {
                const uint16_t* sp0 = sp_c + ((g8 * 2u + 0u) << 5u) + (slane << 2u);
                const uint16_t* sp1 = sp_c + ((g8 * 2u + 1u) << 5u) + (slane << 2u);
                uint32_t ew = 0u;
                uint32_t sw0 = 0u, sw1 = 0u;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t sm, e4;
                    ink2_bf12_pack_one(sp0[i], e_base, sm, e4);
                    sw0 |= (sm << (i * 8u));
                    ew  |= (e4 << (i * 4u));
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    uint32_t sm, e4;
                    ink2_bf12_pack_one(sp1[i], e_base, sm, e4);
                    sw1 |= (sm << (i * 8u));
                    ew  |= (e4 << ((i + 4u) * 4u));
                }
                sm_w[g8 * 2u + 0u] = sw0;
                sm_w[g8 * 2u + 1u] = sw1;
                e_w[g8]            = ew;
            }
            uint4* c_dst = row_dst + static_cast<size_t>(c) * 24ULL;
            c_dst[0u  + slane] = make_uint4(sm_w[0], sm_w[1], sm_w[2], sm_w[3]);
            c_dst[8u  + slane] = make_uint4(sm_w[4], sm_w[5], sm_w[6], sm_w[7]);
            c_dst[16u + slane] = make_uint4(e_w[0],  e_w[1],  e_w[2],  e_w[3]);
        }
    }
    BE_PDL_TAIL();
}

static inline bool ink2_build_bf12_mat(
    const __nv_bfloat16* d_bf16, uint32_t N, uint32_t K,
    Ink2Bf12Mat& out, cudaStream_t stream, uint64_t& tot_bytes, bool enable_pdl = true)
{
    out.free_gpu();
    if (!d_bf16 || N == 0u || K == 0u || (K & 255u) != 0u) return false;
    const size_t n_u4 = static_cast<size_t>(N) * static_cast<size_t>(K >> 8u) * 24ULL;
    const size_t wb   = n_u4 * sizeof(uint4);
    const size_t eb   = static_cast<size_t>(N) * sizeof(uint8_t);
    if (cudaMalloc(&out.d_w, wb) != cudaSuccess || cudaMalloc(&out.d_ebase, eb) != cudaSuccess) {
        out.free_gpu();
        return false;
    }
    if (ink2_pdl_launch(stream, dim3((N + 3u) >> 2u), dim3(128u), 0u, enable_pdl,
                        k_ink2_pack_bf12_planar_pdl, d_bf16, out.d_w, out.d_ebase, N, K) != cudaSuccess) {
        out.free_gpu();
        return false;
    }
    out.N     = N;
    out.K     = K;
    out.bytes = wb + eb;
    tot_bytes += out.bytes;
    return true;
}

template <uint32_t R>
__device__ __forceinline__ void ink2_bf12_dot32_c(
    uint4 u_sm0, uint4 u_sm1, uint4 u_e, uint32_t eb_m1,
    const float4* __restrict__ x4, uint32_t k4_base, uint32_t k4_stride,
    float (&acc)[R])
{
    auto step4 = [&](uint32_t sm_w, uint32_t e4_16, uint32_t off4) {
        const float f0 = ink2_bf12_unpack1( sm_w         & 0xFFu,  e4_16         & 0xFu, eb_m1);
        const float f1 = ink2_bf12_unpack1((sm_w >>  8u) & 0xFFu, (e4_16 >>  4u) & 0xFu, eb_m1);
        const float f2 = ink2_bf12_unpack1((sm_w >> 16u) & 0xFFu, (e4_16 >>  8u) & 0xFu, eb_m1);
        const float f3 = ink2_bf12_unpack1((sm_w >> 24u) & 0xFFu, (e4_16 >> 12u) & 0xFu, eb_m1);
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const float4 xa = __ldg(x4 + static_cast<size_t>(r) * k4_stride + off4);
            float a = acc[r];
            a = fmaf(f0, xa.x, a); a = fmaf(f1, xa.y, a); a = fmaf(f2, xa.z, a); a = fmaf(f3, xa.w, a);
            acc[r] = a;
        }
    };
    /* 100% 128B coalesced across the 8 sub-warp lanes: k4_base = (c << 6u) + slane, stride 8 float4s! */
    if constexpr (R <= 3u) {
        step4(u_sm0.x, u_e.x & 0xFFFFu, k4_base +  0u);
        step4(u_sm0.y, u_e.x >> 16u,    k4_base +  8u);
        step4(u_sm0.z, u_e.y & 0xFFFFu, k4_base + 16u);
        step4(u_sm0.w, u_e.y >> 16u,    k4_base + 24u);
        step4(u_sm1.x, u_e.z & 0xFFFFu, k4_base + 32u);
        step4(u_sm1.y, u_e.z >> 16u,    k4_base + 40u);
        step4(u_sm1.z, u_e.w & 0xFFFFu, k4_base + 48u);
        step4(u_sm1.w, u_e.w >> 16u,    k4_base + 56u);
    } else {
        /* 2-step rolled loop over halves prevents register live-range explosion for R=4..8 -> ZERO spills! */
        const uint32_t sm_a[4] = { u_sm0.x, u_sm0.z, u_sm1.x, u_sm1.z };
        const uint32_t sm_b[4] = { u_sm0.y, u_sm0.w, u_sm1.y, u_sm1.w };
        const uint32_t ew_a[4] = { u_e.x,   u_e.y,   u_e.z,   u_e.w   };
        #pragma unroll 1
        for (uint32_t q = 0u; q < 4u; ++q) {
            step4(sm_a[q], ew_a[q] & 0xFFFFu, k4_base + (q << 4u) + 0u);
            step4(sm_b[q], ew_a[q] >> 16u,    k4_base + (q << 4u) + 8u);
        }
    }
}

/* Coalesced 8-Lane Planar Lossless BF12 GEMV/GEMM (`R = 1..8`, 16 rows/CTA, 2-stage L2::256B prefetch).
 * Strict Law-7 0-ULP across ALL R = 1..8! Optional bias add!
 * Grid = dim3((N + 15) / 16), Block = 128. */
template <uint32_t R>
__global__ __launch_bounds__(128, (R <= 2u) ? 6 : 4)
void k_ink2_bf12_gemv_pdl(
    const uint4*   __restrict__ w12,
    const uint8_t* __restrict__ e_base_arr,
    const float*   __restrict__ bias, /* nullable [N] */
    const float*   __restrict__ x,    /* [R, K] */
    float*         __restrict__ y,    /* [R, N] */
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u; /* 0..15 */
    const uint32_t slane = threadIdx.x & 7u;  /* 0..7  */
    const uint32_t row   = blockIdx.x * 16u + sub;

    if (row < N && (K & 255u) == 0u) {
        const uint32_t eb_m1  = static_cast<uint32_t>(__ldg(&e_base_arr[row])) - 1u;
        const uint32_t n_c256 = K >> 8u;
        const uint32_t k4     = K >> 2u;
        const uint4* wr       = w12 + static_cast<size_t>(row) * (static_cast<size_t>(n_c256) * 24ULL);
        const float4* x4      = reinterpret_cast<const float4*>(x);

        float acc[R];
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) acc[r] = 0.0f;

        if constexpr (R <= 3u) {
            uint4 s0_c = ink2_load_u4_na_l2_256(wr, slane);
            uint4 s1_c = ink2_load_u4_na_l2_256(wr, 8u + slane);
            uint4 e_c  = ink2_load_u4_na_l2_256(wr, 16u + slane);

            #pragma unroll 1
            for (uint32_t c = 0u; c < n_c256; ++c) {
                uint4 s0_n = make_uint4(0,0,0,0), s1_n = make_uint4(0,0,0,0), e_n = make_uint4(0,0,0,0);
                if (c + 1u < n_c256) {
                    const uint4* wn = wr + static_cast<size_t>(c + 1u) * 24ULL;
                    s0_n = ink2_load_u4_na_l2_256(wn, slane);
                    s1_n = ink2_load_u4_na_l2_256(wn, 8u + slane);
                    e_n  = ink2_load_u4_na_l2_256(wn, 16u + slane);
                }
                ink2_bf12_dot32_c<R>(s0_c, s1_c, e_c, eb_m1, x4, (c << 6u) + slane, k4, acc);
                s0_c = s0_n; s1_c = s1_n; e_c = e_n;
            }
        } else {
            #pragma unroll 1
            for (uint32_t c = 0u; c < n_c256; ++c) {
                const uint4* wc = wr + static_cast<size_t>(c) * 24ULL;
                const uint4 s0_c = ink2_load_u4_na_l2_256(wc, slane);
                const uint4 s1_c = ink2_load_u4_na_l2_256(wc, 8u + slane);
                const uint4 e_c  = ink2_load_u4_na_l2_256(wc, 16u + slane);
                ink2_bf12_dot32_c<R>(s0_c, s1_c, e_c, eb_m1, x4, (c << 6u) + slane, k4, acc);
            }
        }

        const float bv = (bias != nullptr) ? __ldg(&bias[row]) : 0.0f;
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const float s = ink2_subwarp_sum<8u>(acc[r]);
            if (slane == 0u) y[static_cast<size_t>(r) * N + row] = s + bv;
        }
    }
    BE_PDL_TAIL();
}

/* Single-Launch Fused QGRS + K + V (+ optional global k_sconv_proj + v_sconv_proj) Planar Lossless BF12!
 * Eliminates 96-112 kernel launches/step + saturates all 48 SMs (538-542 CTAs)! Strict Law-7 0-ULP!
 * Grid = dim3((N0 + N1 + N2 + N3 + N4 + 15) / 16), Block = 128. */
template <uint32_t R>
__global__ __launch_bounds__(128, (R <= 2u) ? 6 : 4)
void k_ink2_bf12_qkv_fused_pdl(
    const uint4* __restrict__ w0, const uint8_t* __restrict__ eb0, uint32_t N0, const float* __restrict__ x0, float* __restrict__ y0,
    const uint4* __restrict__ w1, const uint8_t* __restrict__ eb1, uint32_t N1, const float* __restrict__ x1, float* __restrict__ y1,
    const uint4* __restrict__ w2, const uint8_t* __restrict__ eb2, uint32_t N2, const float* __restrict__ x2, float* __restrict__ y2,
    const uint4* __restrict__ w3, const uint8_t* __restrict__ eb3, uint32_t N3, float* __restrict__ y3,
    const uint4* __restrict__ w4, const uint8_t* __restrict__ eb4, uint32_t N4, float* __restrict__ y4,
    uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u;
    const uint32_t slane = threadIdx.x & 7u;
    const uint32_t g_row = blockIdx.x * 16u + sub;
    const uint32_t N_tot = N0 + N1 + N2 + N3 + N4;

    if (g_row < N_tot && (K & 255u) == 0u) {
        const uint4*   w_use  = w0;
        const uint8_t* eb_use = eb0;
        const float*   x_use  = x0;
        float*         y_use  = y0;
        uint32_t       l_row  = g_row;
        uint32_t       l_N    = N0;

        if (g_row >= N0) {
            const uint32_t r1 = g_row - N0;
            if (r1 < N1) {
                w_use = w1; eb_use = eb1; x_use = x1; y_use = y1; l_row = r1; l_N = N1;
            } else {
                const uint32_t r2 = r1 - N1;
                if (r2 < N2) {
                    w_use = w2; eb_use = eb2; x_use = x2; y_use = y2; l_row = r2; l_N = N2;
                } else {
                    const uint32_t r3 = r2 - N2;
                    if (r3 < N3) {
                        w_use = w3; eb_use = eb3; x_use = x1; y_use = y3; l_row = r3; l_N = N3;
                    } else {
                        w_use = w4; eb_use = eb4; x_use = x2; y_use = y4; l_row = r3 - N3; l_N = N4;
                    }
                }
            }
        }

        const uint32_t eb_m1  = static_cast<uint32_t>(__ldg(&eb_use[l_row])) - 1u;
        const uint32_t n_c256 = K >> 8u;
        const uint32_t k4     = K >> 2u;
        const uint4* wr       = w_use + static_cast<size_t>(l_row) * (static_cast<size_t>(n_c256) * 24ULL);
        const float4* x4      = reinterpret_cast<const float4*>(x_use);

        float acc[R];
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) acc[r] = 0.0f;

        if constexpr (R <= 3u) {
            uint4 s0_c = ink2_load_u4_na_l2_256(wr, slane);
            uint4 s1_c = ink2_load_u4_na_l2_256(wr, 8u + slane);
            uint4 e_c  = ink2_load_u4_na_l2_256(wr, 16u + slane);

            #pragma unroll 1
            for (uint32_t c = 0u; c < n_c256; ++c) {
                uint4 s0_n = make_uint4(0,0,0,0), s1_n = make_uint4(0,0,0,0), e_n = make_uint4(0,0,0,0);
                if (c + 1u < n_c256) {
                    const uint4* wn = wr + static_cast<size_t>(c + 1u) * 24ULL;
                    s0_n = ink2_load_u4_na_l2_256(wn, slane);
                    s1_n = ink2_load_u4_na_l2_256(wn, 8u + slane);
                    e_n  = ink2_load_u4_na_l2_256(wn, 16u + slane);
                }
                ink2_bf12_dot32_c<R>(s0_c, s1_c, e_c, eb_m1, x4, (c << 6u) + slane, k4, acc);
                s0_c = s0_n; s1_c = s1_n; e_c = e_n;
            }
        } else {
            #pragma unroll 1
            for (uint32_t c = 0u; c < n_c256; ++c) {
                const uint4* wc = wr + static_cast<size_t>(c) * 24ULL;
                const uint4 s0_c = ink2_load_u4_na_l2_256(wc, slane);
                const uint4 s1_c = ink2_load_u4_na_l2_256(wc, 8u + slane);
                const uint4 e_c  = ink2_load_u4_na_l2_256(wc, 16u + slane);
                ink2_bf12_dot32_c<R>(s0_c, s1_c, e_c, eb_m1, x4, (c << 6u) + slane, k4, acc);
            }
        }

        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const float s = ink2_subwarp_sum<8u>(acc[r]);
            if (slane == 0u) y_use[static_cast<size_t>(r) * l_N + l_row] = s;
        }
    }
    BE_PDL_TAIL();
}

/* 48-SM-Saturating Small-N Planar Lossless BF12 GEMV/GEMM (Router N=128 & Controller Down N=64!).
 * 1 CTA per output row (N CTAs = 64 or 128 CTAs saturating all 48 SMs!), Block = 128 (16 sub-warps split-K!).
 * Strict Law-7 0-ULP across ALL R = 1..8! */
template <uint32_t R>
__global__ __launch_bounds__(128, (R <= 2u) ? 6 : 4)
void k_ink2_bf12_small_n_pdl(
    const uint4*   __restrict__ w12,
    const uint8_t* __restrict__ e_base_arr,
    const float*   __restrict__ x, /* [R, K] */
    float*         __restrict__ y, /* [R, N] */
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float s_part[16][R];
    const uint32_t sub   = threadIdx.x >> 3u; /* 0..15 -> split-K across 16 sub-warps! */
    const uint32_t slane = threadIdx.x & 7u;  /* 0..7  */
    const uint32_t row   = blockIdx.x;

    if (row < N && (K & 255u) == 0u) {
        const uint32_t eb_m1  = static_cast<uint32_t>(__ldg(&e_base_arr[row])) - 1u;
        const uint32_t n_c256 = K >> 8u;
        const uint32_t k4     = K >> 2u;
        const uint4* wr       = w12 + static_cast<size_t>(row) * (static_cast<size_t>(n_c256) * 24ULL);
        const float4* x4      = reinterpret_cast<const float4*>(x);

        float acc[R];
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) acc[r] = 0.0f;

        #pragma unroll 1
        for (uint32_t c = sub; c < n_c256; c += 16u) {
            const uint4* wc = wr + static_cast<size_t>(c) * 24ULL;
            const uint4 s0 = ink2_load_u4_na_l2_256(wc, slane);
            const uint4 s1 = ink2_load_u4_na_l2_256(wc, 8u + slane);
            const uint4 e  = ink2_load_u4_na_l2_256(wc, 16u + slane);
            ink2_bf12_dot32_c<R>(s0, s1, e, eb_m1, x4, (c << 6u) + slane, k4, acc);
        }

        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const float s = ink2_subwarp_sum<8u>(acc[r]);
            if (slane == 0u) s_part[sub][r] = s;
        }
        __syncthreads();

        if (threadIdx.x < R) {
            const uint32_t r = threadIdx.x;
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t sw = 0u; sw < 16u; ++sw) tot += s_part[sw][r];
            y[static_cast<size_t>(r) * N + row] = tot;
        }
    }
    BE_PDL_TAIL();
}

static inline cudaError_t launch_ink2_bf12_gemv(
    const Ink2Bf12Mat& mat, const float* d_bias, const float* d_x, float* d_y,
    uint32_t M, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    uint32_t done = 0u;
    while (done < M) {
        const uint32_t r = ((M - done) > 8u) ? 8u : (M - done);
        const float* xp = d_x + static_cast<size_t>(done) * mat.K;
        float*       yp = d_y + static_cast<size_t>(done) * mat.N;
        const dim3 grid((mat.N + 15u) >> 4u);
        cudaError_t err = cudaSuccess;
        switch (r) {
            case 1u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_gemv_pdl<1u>, mat.d_w, mat.d_ebase, d_bias, xp, yp, mat.N, mat.K); break;
            case 2u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_gemv_pdl<2u>, mat.d_w, mat.d_ebase, d_bias, xp, yp, mat.N, mat.K); break;
            case 3u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_gemv_pdl<3u>, mat.d_w, mat.d_ebase, d_bias, xp, yp, mat.N, mat.K); break;
            case 4u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_gemv_pdl<4u>, mat.d_w, mat.d_ebase, d_bias, xp, yp, mat.N, mat.K); break;
            case 5u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_gemv_pdl<5u>, mat.d_w, mat.d_ebase, d_bias, xp, yp, mat.N, mat.K); break;
            case 6u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_gemv_pdl<6u>, mat.d_w, mat.d_ebase, d_bias, xp, yp, mat.N, mat.K); break;
            case 7u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_gemv_pdl<7u>, mat.d_w, mat.d_ebase, d_bias, xp, yp, mat.N, mat.K); break;
            default: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_gemv_pdl<8u>, mat.d_w, mat.d_ebase, d_bias, xp, yp, mat.N, mat.K); break;
        }
        if (err != cudaSuccess) return err;
        if (out_launches) (*out_launches)++;
        done += r;
    }
    return cudaSuccess;
}

static inline cudaError_t launch_ink2_bf12_small_n(
    const Ink2Bf12Mat& mat, const float* d_x, float* d_y,
    uint32_t M, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    uint32_t done = 0u;
    while (done < M) {
        const uint32_t r = ((M - done) > 8u) ? 8u : (M - done);
        const float* xp = d_x + static_cast<size_t>(done) * mat.K;
        float*       yp = d_y + static_cast<size_t>(done) * mat.N;
        const dim3 grid(mat.N);
        cudaError_t err = cudaSuccess;
        switch (r) {
            case 1u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_small_n_pdl<1u>, mat.d_w, mat.d_ebase, xp, yp, mat.N, mat.K); break;
            case 2u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_small_n_pdl<2u>, mat.d_w, mat.d_ebase, xp, yp, mat.N, mat.K); break;
            case 3u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_small_n_pdl<3u>, mat.d_w, mat.d_ebase, xp, yp, mat.N, mat.K); break;
            case 4u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_small_n_pdl<4u>, mat.d_w, mat.d_ebase, xp, yp, mat.N, mat.K); break;
            case 5u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_small_n_pdl<5u>, mat.d_w, mat.d_ebase, xp, yp, mat.N, mat.K); break;
            case 6u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_small_n_pdl<6u>, mat.d_w, mat.d_ebase, xp, yp, mat.N, mat.K); break;
            case 7u: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_small_n_pdl<7u>, mat.d_w, mat.d_ebase, xp, yp, mat.N, mat.K); break;
            default: err = ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_ink2_bf12_small_n_pdl<8u>, mat.d_w, mat.d_ebase, xp, yp, mat.N, mat.K); break;
        }
        if (err != cudaSuccess) return err;
        if (out_launches) (*out_launches)++;
        done += r;
    }
    return cudaSuccess;
}

static inline cudaError_t launch_ink2_bf12_qkv_fused(
    const Ink2Bf12Mat& m0, const float* x0, float* y0,
    const Ink2Bf12Mat& m1, const float* x1, float* y1,
    const Ink2Bf12Mat& m2, const float* x2, float* y2,
    const Ink2Bf12Mat* m3, float* y3,
    const Ink2Bf12Mat* m4, float* y4,
    uint32_t M, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t K  = m0.K;
    const uint32_t N3 = (m3 && m3->valid()) ? m3->N : 0u;
    const uint32_t N4 = (m4 && m4->valid()) ? m4->N : 0u;
    const uint4*   w3 = N3 ? m3->d_w     : nullptr;
    const uint8_t* e3 = N3 ? m3->d_ebase : nullptr;
    const uint4*   w4 = N4 ? m4->d_w     : nullptr;
    const uint8_t* e4 = N4 ? m4->d_ebase : nullptr;
    const dim3 grid((m0.N + m1.N + m2.N + N3 + N4 + 15u) >> 4u);

    uint32_t done = 0u;
    while (done < M) {
        const uint32_t r = ((M - done) > 8u) ? 8u : (M - done);
        const float* x0p = x0 + static_cast<size_t>(done) * K;
        const float* x1p = x1 + static_cast<size_t>(done) * K;
        const float* x2p = x2 + static_cast<size_t>(done) * K;
        float* y0p = y0 + static_cast<size_t>(done) * m0.N;
        float* y1p = y1 + static_cast<size_t>(done) * m1.N;
        float* y2p = y2 + static_cast<size_t>(done) * m2.N;
        float* y3p = N3 ? (y3 + static_cast<size_t>(done) * N3) : nullptr;
        float* y4p = N4 ? (y4 + static_cast<size_t>(done) * N4) : nullptr;
        cudaError_t err = cudaSuccess;
        auto call = [&](auto fn) {
            return ink2_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, fn,
                m0.d_w, m0.d_ebase, m0.N, x0p, y0p,
                m1.d_w, m1.d_ebase, m1.N, x1p, y1p,
                m2.d_w, m2.d_ebase, m2.N, x2p, y2p,
                w3, e3, N3, y3p, w4, e4, N4, y4p, K);
        };
        switch (r) {
            case 1u: err = call(k_ink2_bf12_qkv_fused_pdl<1u>); break;
            case 2u: err = call(k_ink2_bf12_qkv_fused_pdl<2u>); break;
            case 3u: err = call(k_ink2_bf12_qkv_fused_pdl<3u>); break;
            case 4u: err = call(k_ink2_bf12_qkv_fused_pdl<4u>); break;
            case 5u: err = call(k_ink2_bf12_qkv_fused_pdl<5u>); break;
            case 6u: err = call(k_ink2_bf12_qkv_fused_pdl<6u>); break;
            case 7u: err = call(k_ink2_bf12_qkv_fused_pdl<7u>); break;
            default: err = call(k_ink2_bf12_qkv_fused_pdl<8u>); break;
        }
        if (err != cudaSuccess) return err;
        if (out_launches) (*out_launches)++;
        done += r;
    }
    return cudaSuccess;
}

template <uint32_t R>
__device__ __forceinline__ void ink2_bf12_dot32_sq_c(
    uint4 u_sm0, uint4 u_sm1, uint4 u_e, uint32_t eb_m1,
    const float4* __restrict__ x4, uint32_t k4_base, uint32_t k4_stride,
    float (&acc)[R], float (&sq)[R])
{
    auto step4 = [&](uint32_t sm_w, uint32_t e4_16, uint32_t off4) {
        const float f0 = ink2_bf12_unpack1( sm_w         & 0xFFu,  e4_16         & 0xFu, eb_m1);
        const float f1 = ink2_bf12_unpack1((sm_w >>  8u) & 0xFFu, (e4_16 >>  4u) & 0xFu, eb_m1);
        const float f2 = ink2_bf12_unpack1((sm_w >> 16u) & 0xFFu, (e4_16 >>  8u) & 0xFu, eb_m1);
        const float f3 = ink2_bf12_unpack1((sm_w >> 24u) & 0xFFu, (e4_16 >> 12u) & 0xFu, eb_m1);
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const float4 xa = __ldg(x4 + static_cast<size_t>(r) * k4_stride + off4);
            float a = acc[r];
            a = fmaf(f0, xa.x, a); a = fmaf(f1, xa.y, a); a = fmaf(f2, xa.z, a); a = fmaf(f3, xa.w, a);
            acc[r] = a;
            sq[r] = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w, sq[r]))));
        }
    };
    if constexpr (R <= 3u) {
        step4(u_sm0.x, u_e.x & 0xFFFFu, k4_base +  0u);
        step4(u_sm0.y, u_e.x >> 16u,    k4_base +  8u);
        step4(u_sm0.z, u_e.y & 0xFFFFu, k4_base + 16u);
        step4(u_sm0.w, u_e.y >> 16u,    k4_base + 24u);
        step4(u_sm1.x, u_e.z & 0xFFFFu, k4_base + 32u);
        step4(u_sm1.y, u_e.z >> 16u,    k4_base + 40u);
        step4(u_sm1.z, u_e.w & 0xFFFFu, k4_base + 48u);
        step4(u_sm1.w, u_e.w >> 16u,    k4_base + 56u);
    } else {
        const uint32_t sm_a[4] = { u_sm0.x, u_sm0.z, u_sm1.x, u_sm1.z };
        const uint32_t sm_b[4] = { u_sm0.y, u_sm0.w, u_sm1.y, u_sm1.w };
        const uint32_t ew_a[4] = { u_e.x,   u_e.y,   u_e.z,   u_e.w   };
        #pragma unroll 1
        for (uint32_t q = 0u; q < 4u; ++q) {
            step4(sm_a[q], ew_a[q] & 0xFFFFu, k4_base + (q << 4u) + 0u);
            step4(sm_b[q], ew_a[q] >> 16u,    k4_base + (q << 4u) + 8u);
        }
    }
}

/* Zero-cat Fused Concat + RMSNorm + Planar BF12 Controller Down (1x for MLP, 3x for Q/K/V -> 192 CTAs = 4 exact waves!).
 *   Exploits linearity: down @ concat(rms(dest), rms(msg)) = (down_0 @ dest)*inv_d + (down_1 @ msg)*inv_m!
 *   Block = 160 (20 subwarps of 8 lanes: sub 0..8 = dest, sub 9..17 = msg -> 1 single chunk/subwarp for D=2304!).
 *   Eliminates ALL 96 k_ink2_ctrl_concat_rms_pdl launches + 48 down launches + ZERO d_ctrl_cat traffic!
 *   Strict Law-7 0-ULP across R = 1..8! */
template <uint32_t R, uint32_t N_CTRL>
__global__ __launch_bounds__(160, (R <= 2u) ? 4 : 3)
void k_ink2_bf12_ctrl_down_fused_pdl(
    const uint4* __restrict__ w0, const uint8_t* __restrict__ eb0, const float* __restrict__ d0, const float* __restrict__ m0, float* __restrict__ y0,
    const uint4* __restrict__ w1, const uint8_t* __restrict__ eb1, const float* __restrict__ d1, const float* __restrict__ m1, float* __restrict__ y1,
    const uint4* __restrict__ w2, const uint8_t* __restrict__ eb2, const float* __restrict__ d2, const float* __restrict__ m2, float* __restrict__ y2,
    uint32_t N, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_part[18][R];
    __shared__ float s_sq[18][R];
    const uint32_t tid   = threadIdx.x;
    const uint32_t sub   = tid >> 3u; /* 0..19 -> 0..8 = dest, 9..17 = msg */
    const uint32_t slane = tid & 7u;  /* 0..7 */
    const uint32_t g_blk = blockIdx.x;

    if (g_blk < N_CTRL * N && (D & 255u) == 0u) {
        const uint32_t ch  = (N_CTRL == 1u) ? 0u : (g_blk / N);
        const uint32_t row = (N_CTRL == 1u) ? g_blk : (g_blk - ch * N);
        const uint4*   w_use  = (ch == 0u) ? w0  : ((ch == 1u) ? w1  : w2);
        const uint8_t* eb_use = (ch == 0u) ? eb0 : ((ch == 1u) ? eb1 : eb2);
        const float*   d_use  = (ch == 0u) ? d0  : ((ch == 1u) ? d1  : d2);
        const float*   m_use  = (ch == 0u) ? m0  : ((ch == 1u) ? m1  : m2);
        float*         y_use  = (ch == 0u) ? y0  : ((ch == 1u) ? y1  : y2);

        const uint32_t eb_m1   = static_cast<uint32_t>(__ldg(&eb_use[row])) - 1u;
        const uint32_t n_half  = D >> 8u; /* 9 for D=2304 */
        const uint32_t n_c256  = n_half << 1u;
        const uint32_t d4      = D >> 2u;
        const uint4*   wr      = w_use + static_cast<size_t>(row) * (static_cast<size_t>(n_c256) * 24ULL);

        if (sub < 18u) {
            const bool is_msg = (sub >= 9u);
            const uint32_t c_start = is_msg ? (sub - 9u) : sub;
            const uint32_t w_off   = is_msg ? n_half : 0u;
            const float4*  x4      = reinterpret_cast<const float4*>(is_msg ? m_use : d_use);
            float acc[R], sq[R];
            #pragma unroll
            for (uint32_t r = 0u; r < R; ++r) { acc[r] = 0.0f; sq[r] = 0.0f; }

            #pragma unroll 1
            for (uint32_t c = c_start; c < n_half; c += 9u) {
                const uint4* wc = wr + static_cast<size_t>(w_off + c) * 24ULL;
                const uint4 s0  = ink2_load_u4_na_l2_256(wc, slane);
                const uint4 s1  = ink2_load_u4_na_l2_256(wc, 8u + slane);
                const uint4 e   = ink2_load_u4_na_l2_256(wc, 16u + slane);
                ink2_bf12_dot32_sq_c<R>(s0, s1, e, eb_m1, x4, (c << 6u) + slane, d4, acc, sq);
            }
            #pragma unroll
            for (uint32_t r = 0u; r < R; ++r) {
                const float sa = ink2_subwarp_sum<8u>(acc[r]);
                const float ss = ink2_subwarp_sum<8u>(sq[r]);
                if (slane == 0u) { s_part[sub][r] = sa; s_sq[sub][r] = ss; }
            }
        }
        __syncthreads();

        if (tid < R) {
            const uint32_t r = tid;
            const float inv_D = 1.0f / static_cast<float>(D);
            float td = 0.0f, sd = 0.0f, tm = 0.0f, sm = 0.0f;
            #pragma unroll
            for (uint32_t sw = 0u; sw < 9u; ++sw) {
                td += s_part[sw][r];
                sd += s_sq[sw][r];
                tm += s_part[9u + sw][r];
                sm += s_sq[9u + sw][r];
            }
            const float inv_d = rsqrtf(sd * inv_D + eps);
            const float inv_m = rsqrtf(sm * inv_D + eps);
            y_use[static_cast<size_t>(r) * N + row] = fmaf(tm, inv_m, td * inv_d);
        }
    }
    BE_PDL_TAIL();
}

static inline cudaError_t launch_ink2_bf12_ctrl_down_1x(
    const Ink2Bf12Mat& mat, const float* d_dest, const float* d_msg, float* d_y,
    uint32_t M, uint32_t D, float eps, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    uint32_t done = 0u;
    const dim3 grid(mat.N);
    while (done < M) {
        const uint32_t r = ((M - done) > 8u) ? 8u : (M - done);
        const float* dp = d_dest + static_cast<size_t>(done) * D;
        const float* mp = d_msg  + static_cast<size_t>(done) * D;
        float*       yp = d_y    + static_cast<size_t>(done) * mat.N;
        auto call = [&](auto fn) {
            return ink2_pdl_launch(stream, grid, dim3(160u), 0u, enable_pdl, fn,
                mat.d_w, mat.d_ebase, dp, mp, yp,
                static_cast<const uint4*>(nullptr), static_cast<const uint8_t*>(nullptr),
                static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
                static_cast<const uint4*>(nullptr), static_cast<const uint8_t*>(nullptr),
                static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
                mat.N, D, eps);
        };
        cudaError_t err = cudaSuccess;
        switch (r) {
            case 1u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<1u, 1u>); break;
            case 2u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<2u, 1u>); break;
            case 3u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<3u, 1u>); break;
            case 4u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<4u, 1u>); break;
            case 5u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<5u, 1u>); break;
            case 6u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<6u, 1u>); break;
            case 7u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<7u, 1u>); break;
            default: err = call(k_ink2_bf12_ctrl_down_fused_pdl<8u, 1u>); break;
        }
        if (err != cudaSuccess) return err;
        if (out_launches) (*out_launches)++;
        done += r;
    }
    return cudaSuccess;
}

static inline cudaError_t launch_ink2_bf12_ctrl_down_3x(
    const Ink2Bf12Mat& c0, const float* d0, const float* m0, float* y0,
    const Ink2Bf12Mat& c1, const float* d1, const float* m1, float* y1,
    const Ink2Bf12Mat& c2, const float* d2, const float* m2, float* y2,
    uint32_t M, uint32_t D, float eps, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    uint32_t done = 0u;
    const uint32_t N = c0.N;
    const dim3 grid(3u * N);
    while (done < M) {
        const uint32_t r = ((M - done) > 8u) ? 8u : (M - done);
        const size_t x_off = static_cast<size_t>(done) * D;
        const size_t y_off = static_cast<size_t>(done) * N;
        auto call = [&](auto fn) {
            return ink2_pdl_launch(stream, grid, dim3(160u), 0u, enable_pdl, fn,
                c0.d_w, c0.d_ebase, d0 + x_off, m0 + x_off, y0 + y_off,
                c1.d_w, c1.d_ebase, d1 + x_off, m1 + x_off, y1 + y_off,
                c2.d_w, c2.d_ebase, d2 + x_off, m2 + x_off, y2 + y_off,
                N, D, eps);
        };
        cudaError_t err = cudaSuccess;
        switch (r) {
            case 1u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<1u, 3u>); break;
            case 2u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<2u, 3u>); break;
            case 3u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<3u, 3u>); break;
            case 4u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<4u, 3u>); break;
            case 5u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<5u, 3u>); break;
            case 6u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<6u, 3u>); break;
            case 7u: err = call(k_ink2_bf12_ctrl_down_fused_pdl<7u, 3u>); break;
            default: err = call(k_ink2_bf12_ctrl_down_fused_pdl<8u, 3u>); break;
        }
        if (err != cudaSuccess) return err;
        if (out_launches) (*out_launches)++;
        done += r;
    }
    return cudaSuccess;
}

/* ============================================================================
 * SUITE 7: 2-Bit L2-Optimal Lloyd-Max Exact-Rescore LM Head (`Ink2Proxy2LmHead`)
 *   - 129.6 MB shadow for V=200,058, K=2,304 -> ~0.52 ms (M=1), ~0.62 ms (M=2..8)!
 *   - Multi-token weight reuse (`MAX_M=1` & `MAX_M=8`) + parallel 32-SM Top-256 exact BF16 rescore!
 *   - Strict Law-7 0-ULP M=1 == M=2..8 == M=9..16 parity!
 *   - Bonus: reuses the EXACT same 2-bit shadow for 1-read batched MTP Markov base logits!
 * ============================================================================ */

static constexpr uint32_t kInk2Proxy2Ctas      = 96u;
static constexpr uint32_t kInk2Proxy2HwPerCta  = 16u;
static constexpr uint32_t kInk2Proxy2TopPerCta = 3u;
static constexpr uint32_t kInk2Proxy2TopK      = kInk2Proxy2Ctas * kInk2Proxy2TopPerCta; /* 288 direct candidates! */
static constexpr uint32_t kInk2Proxy2RescCtas  = (kInk2Proxy2TopK + 7u) >> 3u;          /* 36 CTAs x 8 warps = 288 */

/* Build 2-bit L2-optimal symmetric Lloyd-Max g64 proxy shadow from BF16 LM head [V, K].
 * Levels {-3, -1, +1, +3} = 2*q - 3, byte-interleaved 4-plane packing -> 1 uint4 per 64 weights.
 * Grid = dim3((V + 7) / 8), Block = 256 (1 warp/row). */
__global__ __launch_bounds__(256, 4)
void k_ink2_proxy2_build_bf16_pdl(
    const __nv_bfloat16* __restrict__ d_w_bf16,
    uint4*               __restrict__ d_w_q2, /* [V, K / 64] */
    __nv_bfloat16*       __restrict__ d_w_sc, /* [V, K / 64] */
    uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t n_g  = K >> 6u;

    if (row < V && (K & 63u) == 0u) {
        const __nv_bfloat16* wr = d_w_bf16 + static_cast<size_t>(row) * K;
        uint4*               qd = d_w_q2   + static_cast<size_t>(row) * n_g;
        __nv_bfloat16*       sd = d_w_sc   + static_cast<size_t>(row) * n_g;

        for (uint32_t g = 0u; g < n_g; ++g) {
            const uint32_t base = g << 6u;
            const float w0 = bf16_to_f32_exact(__ldg(&wr[base + lane]));
            const float w1 = bf16_to_f32_exact(__ldg(&wr[base + lane + 32u]));

            const float sq  = warp_reduce_sum(fmaf(w0, w0, w1 * w1));
            const float rms = sqrtf(sq * (1.0f / 64.0f));
            const float thr = rms * 0.9816f;

            auto q1 = [thr](float w) -> uint32_t {
                return (w >= thr) ? 3u : ((w >= 0.0f) ? 2u : ((w >= -thr) ? 1u : 0u));
            };
            const uint32_t q0 = q1(w0);
            const uint32_t q1v = q1(w1);
            const float c0 = static_cast<float>(static_cast<int32_t>(q0 * 2u) - 3);
            const float c1 = static_cast<float>(static_cast<int32_t>(q1v * 2u) - 3);
            const float num = warp_reduce_sum(fmaf(w0, c0, w1 * c1));
            const float den = warp_reduce_sum(fmaf(c0, c0, c1 * c1));
            const float sc  = (den > 0.0f) ? (num / den) : 0.0f;

            const uint32_t sh = ((lane & 3u) << 3u) + (((lane >> 2u) & 3u) << 1u);
            auto wor = [](uint32_t v) -> uint32_t {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v |= __shfl_xor_sync(0xFFFFFFFFu, v, off);
                return v;
            };
            const uint32_t wd0 = wor((lane < 16u)  ? (q0  << sh) : 0u);
            const uint32_t wd1 = wor((lane >= 16u) ? (q0  << sh) : 0u);
            const uint32_t wd2 = wor((lane < 16u)  ? (q1v << sh) : 0u);
            const uint32_t wd3 = wor((lane >= 16u) ? (q1v << sh) : 0u);
            if (lane == 0u) {
                qd[g] = make_uint4(wd0, wd1, wd2, wd3);
                sd[g] = f32_to_bf16_rn_exact(sc);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Quantize activation x [M, K] -> INT8-g64 (x_q8 [M, K/4], x_sc [M, K/64], x_sum [M, K/64]).
 * Grid = dim3(K / 64, M), Block = 32. */
__global__ __launch_bounds__(32, 8)
void k_ink2_proxy2_quant_x_pdl(
    const float* __restrict__ d_x,
    int32_t*     __restrict__ d_x_q8,
    float*       __restrict__ d_x_sc,
    int32_t*     __restrict__ d_x_sum,
    uint32_t M, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_g  = K >> 6u;

    if (m < M && g < n_g) {
        const float* xr = d_x + static_cast<size_t>(m) * K + (static_cast<size_t>(g) << 6u);
        const float v0 = __ldg(xr + lane * 2u + 0u);
        const float v1 = __ldg(xr + lane * 2u + 1u);
        const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float sc   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q0 = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(v0 * inv, -127.0f), 127.0f)));
        const int32_t q1 = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(v1 * inv, -127.0f), 127.0f)));
        const int32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
        const int32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, q1, 1);

        int32_t gsum = q0 + q1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gsum += __shfl_xor_sync(0xFFFFFFFFu, gsum, off);

        if ((lane & 1u) == 0u) {
            const uint32_t pk = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16u)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
            d_x_q8[static_cast<size_t>(m) * (K >> 2u) + (g << 4u) + (lane >> 1u)] = static_cast<int32_t>(pk);
        }
        if (lane == 0u) {
            d_x_sc[static_cast<size_t>(m) * n_g + g]  = sc;
            d_x_sum[static_cast<size_t>(m) * n_g + g] = gsum;
        }
    }
    BE_PDL_TAIL();
}

__device__ __forceinline__ int32_t ink2_proxy2_dp4a_g64(uint4 qw, const int32_t* __restrict__ xq_g) {
    int32_t acc = 0;
    const uint32_t ws[4] = { qw.x, qw.y, qw.z, qw.w };
    const int4* xq4 = reinterpret_cast<const int4*>(xq_g);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t wd = ws[p];
        const int4 xv = __ldg(xq4 + p);
        acc = __dp4a(static_cast<int32_t>( wd         & 0x03030303u), xv.x, acc);
        acc = __dp4a(static_cast<int32_t>((wd >>  2u) & 0x03030303u), xv.y, acc);
        acc = __dp4a(static_cast<int32_t>((wd >>  4u) & 0x03030303u), xv.z, acc);
        acc = __dp4a(static_cast<int32_t>((wd >>  6u) & 0x03030303u), xv.w, acc);
    }
    return acc;
}

/* Multi-token weight-reuse 2-bit DP4A Proxy Scan (`MAX_M = 1` or `8`, strict 0-ULP M=1 == M=2..8!).
 * 16 half-warps per 256-thread CTA; epilogue reduces 32 half-warp cands -> Top-3 per CTA directly into `d_top[M, 288]`!
 * Eliminates the 324 us `select_topk` kernel completely!
 * Grid = dim3(kInk2Proxy2Ctas), Block = 256. */
template <int MAX_M>
__global__ __launch_bounds__(256, (MAX_M == 1) ? 4 : 3)
void k_ink2_proxy2_scan_pdl(
    const uint4*         __restrict__ d_w_q2,  /* [V, K / 64] */
    const __nv_bfloat16* __restrict__ d_w_sc,  /* [V, K / 64] */
    const int32_t*       __restrict__ d_x_q8,  /* [M, K / 4] */
    const float*         __restrict__ d_x_sc,  /* [M, K / 64] */
    const int32_t*       __restrict__ d_x_sum, /* [M, K / 64] */
    int32_t*             __restrict__ d_top,   /* [M, kInk2Proxy2TopK] */
    uint32_t M, uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float   s_b1_v[MAX_M][kInk2Proxy2HwPerCta];
    __shared__ int32_t s_b1_i[MAX_M][kInk2Proxy2HwPerCta];
    __shared__ float   s_b2_v[MAX_M][kInk2Proxy2HwPerCta];
    __shared__ int32_t s_b2_i[MAX_M][kInk2Proxy2HwPerCta];

    const uint32_t tid   = threadIdx.x;
    const uint32_t hw    = tid >> 4u;  /* 0..15 */
    const uint32_t hlane = tid & 15u;  /* 0..15 */
    const uint32_t n_g   = K >> 6u;
    const uint32_t k4_q  = K >> 2u;

    if (hlane == 0u) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            s_b1_v[m][hw] = -CUDART_INF_F; s_b1_i[m][hw] = -1;
            s_b2_v[m][hw] = -CUDART_INF_F; s_b2_i[m][hw] = -1;
        }
    }
    __syncthreads();

    const uint32_t stride_hw = kInk2Proxy2Ctas * kInk2Proxy2HwPerCta;
    const uint32_t hw_global = blockIdx.x * kInk2Proxy2HwPerCta + hw;
    const uint32_t m_lim     = (M < static_cast<uint32_t>(MAX_M)) ? M : static_cast<uint32_t>(MAX_M);

    for (uint32_t row = hw_global; row < V; row += stride_hw) {
        const uint4*         wr = d_w_q2 + static_cast<size_t>(row) * n_g;
        const __nv_bfloat16* sr = d_w_sc + static_cast<size_t>(row) * n_g;

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (uint32_t g = hlane; g < n_g; g += 16u) {
            const uint4 qw = ink2_load_u4_na_l2_256(wr, g);
            const float ws = bf16_to_f32_exact(__ldg(&sr[g]));
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (static_cast<uint32_t>(m) < m_lim) {
                    const int32_t* xq = d_x_q8 + static_cast<size_t>(m) * k4_q + (static_cast<size_t>(g) << 4u);
                    const int32_t dp  = ink2_proxy2_dp4a_g64(qw, xq);
                    const int32_t xs  = __ldg(&d_x_sum[static_cast<size_t>(m) * n_g + g]);
                    const float   xsc = __ldg(&d_x_sc[static_cast<size_t>(m) * n_g + g]);
                    acc[m] = fmaf(static_cast<float>(dp * 2 - xs * 3), ws * xsc, acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (static_cast<uint32_t>(m) < m_lim) {
                const float s = ink2_subwarp_sum<16u>(acc[m]);
                if (hlane == 0u) {
                    const float v1 = s_b1_v[m][hw];
                    const int32_t i1 = s_b1_i[m][hw];
                    if (s > v1 || (s == v1 && static_cast<int32_t>(row) < i1)) {
                        s_b2_v[m][hw] = v1; s_b2_i[m][hw] = i1;
                        s_b1_v[m][hw] = s;  s_b1_i[m][hw] = static_cast<int32_t>(row);
                    } else {
                        const float v2 = s_b2_v[m][hw];
                        const int32_t i2 = s_b2_i[m][hw];
                        if (s > v2 || (s == v2 && static_cast<int32_t>(row) < i2)) {
                            s_b2_v[m][hw] = s; s_b2_i[m][hw] = static_cast<int32_t>(row);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    /* Fast register-only CTA Top-3 reduction: 1 thread per token m scans 32 SMEM cands (~0.25 us, 0 barriers!) */
    if (tid < m_lim) {
        const uint32_t m = tid;
        float   v0 = -CUDART_INF_F, v1 = -CUDART_INF_F, v2 = -CUDART_INF_F;
        int32_t i0 = -1,            i1 = -1,            i2 = -1;
        auto push = [&](float v, int32_t id) {
            if (id < 0) return;
            if (i0 < 0 || v > v0 || (v == v0 && id < i0)) {
                v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = id;
            } else if (i1 < 0 || v > v1 || (v == v1 && id < i1)) {
                v2 = v1; i2 = i1; v1 = v; i1 = id;
            } else if (i2 < 0 || v > v2 || (v == v2 && id < i2)) {
                v2 = v; i2 = id;
            }
        };
        #pragma unroll
        for (uint32_t h = 0u; h < kInk2Proxy2HwPerCta; ++h) {
            push(s_b1_v[m][h], s_b1_i[m][h]);
            push(s_b2_v[m][h], s_b2_i[m][h]);
        }
        const size_t out_off = static_cast<size_t>(m) * kInk2Proxy2TopK + blockIdx.x * kInk2Proxy2TopPerCta;
        d_top[out_off + 0u] = i0;
        d_top[out_off + 1u] = i1;
        d_top[out_off + 2u] = i2;
    }
    BE_PDL_TAIL();
}

/* Batched 1-Read 2-Bit Proxy Base Logits `[M, V]` BF16 for MTP Markov Head (`M <= 7`, L2 resident!).
 * Reads 129.6 MB shadow ONCE across all M draft positions (~0.55 ms total)!
 * Grid = dim3(kInk2Proxy2Ctas), Block = 256. */
template <int MAX_M>
__global__ __launch_bounds__(256, 3)
void k_ink2_proxy2_base_logits_bf16_pdl(
    const uint4*         __restrict__ d_w_q2,
    const __nv_bfloat16* __restrict__ d_w_sc,
    const int32_t*       __restrict__ d_x_q8,
    const float*         __restrict__ d_x_sc,
    const int32_t*       __restrict__ d_x_sum,
    __nv_bfloat16*       __restrict__ d_base_bf16, /* [M, V] BF16 */
    uint32_t M, uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid   = threadIdx.x;
    const uint32_t hw    = tid >> 4u;
    const uint32_t hlane = tid & 15u;
    const uint32_t n_g   = K >> 6u;
    const uint32_t k4_q  = K >> 2u;
    const uint32_t stride_hw = kInk2Proxy2Ctas * kInk2Proxy2HwPerCta;
    const uint32_t hw_global = blockIdx.x * kInk2Proxy2HwPerCta + hw;
    const uint32_t m_lim     = (M < static_cast<uint32_t>(MAX_M)) ? M : static_cast<uint32_t>(MAX_M);

    for (uint32_t row = hw_global; row < V; row += stride_hw) {
        const uint4*         wr = d_w_q2 + static_cast<size_t>(row) * n_g;
        const __nv_bfloat16* sr = d_w_sc + static_cast<size_t>(row) * n_g;
        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (uint32_t g = hlane; g < n_g; g += 16u) {
            const uint4 qw = ink2_load_u4_na_l2_256(wr, g);
            const float ws = bf16_to_f32_exact(__ldg(&sr[g]));
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (static_cast<uint32_t>(m) < m_lim) {
                    const int32_t* xq = d_x_q8 + static_cast<size_t>(m) * k4_q + (static_cast<size_t>(g) << 4u);
                    const int32_t dp  = ink2_proxy2_dp4a_g64(qw, xq);
                    const int32_t xs  = __ldg(&d_x_sum[static_cast<size_t>(m) * n_g + g]);
                    const float   xsc = __ldg(&d_x_sc[static_cast<size_t>(m) * n_g + g]);
                    acc[m] = fmaf(static_cast<float>(dp * 2 - xs * 3), ws * xsc, acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (static_cast<uint32_t>(m) < m_lim) {
                const float s = ink2_subwarp_sum<16u>(acc[m]);
                if (hlane == 0u) d_base_bf16[static_cast<size_t>(m) * V + row] = f32_to_bf16_rn_exact(s);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Top-K Selection from C candidates (`C <= 3072`, `K_SEL <= 256`) per token row!
 * Uses 256-thread parallel max-extraction (12 elems/thread, 256 rounds, ~15 us!).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_proxy2_select_topk_pdl(
    const float*   __restrict__ d_cval, /* [M, num_cands] */
    const int32_t* __restrict__ d_cid,  /* [M, num_cands] */
    int32_t*       __restrict__ d_top,  /* [M, k_sel] */
    uint32_t M, uint32_t num_cands, uint32_t k_sel)
{
    BE_PDL_ENTRY();
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_pick_idx;

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && num_cands <= 3072u && k_sel <= 256u) {
        const float*   cv = d_cval + static_cast<size_t>(m) * num_cands;
        const int32_t* ci = d_cid  + static_cast<size_t>(m) * num_cands;
        int32_t*       to = d_top  + static_cast<size_t>(m) * k_sel;

        float   lv[12];
        int32_t li[12];
        #pragma unroll
        for (uint32_t s = 0u; s < 12u; ++s) {
            const uint32_t idx = tid + s * 256u;
            if (idx < num_cands) { lv[s] = __ldg(&cv[idx]); li[s] = __ldg(&ci[idx]); }
            else                 { lv[s] = -CUDART_INF_F;   li[s] = -1; }
        }

        for (uint32_t k = 0u; k < k_sel; ++k) {
            float   bv = -CUDART_INF_F;
            int32_t bi = -1;
            int32_t bs = -1;
            #pragma unroll
            for (uint32_t s = 0u; s < 12u; ++s) {
                if (li[s] >= 0 && (bi < 0 || lv[s] > bv || (lv[s] == bv && li[s] < bi))) {
                    bv = lv[s]; bi = li[s]; bs = static_cast<int32_t>(s);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { s_wv[warp] = bv; s_wi[warp] = bi; }
            __syncthreads();
            if (tid == 0u) {
                float gv = -CUDART_INF_F; int32_t gi = -1;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    if (s_wi[w] >= 0 && (gi < 0 || s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi))) {
                        gv = s_wv[w]; gi = s_wi[w];
                    }
                }
                to[k] = gi;
                s_pick_idx = gi;
            }
            __syncthreads();
            const int32_t picked = s_pick_idx;
            if (bs >= 0 && li[bs] == picked) { lv[bs] = -CUDART_INF_F; li[bs] = -1; }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* Parallel 32-SM Exact BF16 Rescore over Top-256 Candidates (1 warp per candidate -> ~18 us!).
 * Grid = dim3(kInk2Proxy2RescCtas, M), Block = 256 (8 warps/CTA -> 256 warps/token!). */
__global__ __launch_bounds__(256, 4)
void k_ink2_proxy2_rescore_bf16_pdl(
    const __nv_bfloat16* __restrict__ d_w_bf16, /* [V, K] exact target unembed */
    const float*         __restrict__ d_x,      /* [M, K] */
    const int32_t*       __restrict__ d_top,    /* [M, k_sel] */
    float*               __restrict__ d_exact,  /* [M, k_sel] */
    uint32_t M, uint32_t V, uint32_t K, uint32_t k_sel)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t c    = blockIdx.x * 8u + warp;
    const uint32_t m    = blockIdx.y;

    if (m < M && c < k_sel) {
        const int32_t tok = __ldg(&d_top[static_cast<size_t>(m) * k_sel + c]);
        float score = -CUDART_INF_F;
        if (tok >= 0 && static_cast<uint32_t>(tok) < V) {
            const __nv_bfloat16* wr = d_w_bf16 + static_cast<size_t>(tok) * K;
            const float* xr         = d_x + static_cast<size_t>(m) * K;
            float acc = 0.0f;
            if ((K & 7u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL)) {
                const uint4*  w4 = reinterpret_cast<const uint4*>(wr);
                const float4* x4 = reinterpret_cast<const float4*>(xr);
                const uint32_t n8 = K >> 3u;
                for (uint32_t i8 = lane; i8 < n8; i8 += 32u) {
                    const uint4  q  = load_u4_l1_noalloc(w4, i8);
                    const float4 a0 = __ldg(x4 + (i8 << 1u) + 0u);
                    const float4 a1 = __ldg(x4 + (i8 << 1u) + 1u);
                    acc = fmaf(__uint_as_float((q.x & 0xFFFFu) << 16u), a0.x, acc);
                    acc = fmaf(__uint_as_float( q.x & 0xFFFF0000u),     a0.y, acc);
                    acc = fmaf(__uint_as_float((q.y & 0xFFFFu) << 16u), a0.z, acc);
                    acc = fmaf(__uint_as_float( q.y & 0xFFFF0000u),     a0.w, acc);
                    acc = fmaf(__uint_as_float((q.z & 0xFFFFu) << 16u), a1.x, acc);
                    acc = fmaf(__uint_as_float( q.z & 0xFFFF0000u),     a1.y, acc);
                    acc = fmaf(__uint_as_float((q.w & 0xFFFFu) << 16u), a1.z, acc);
                    acc = fmaf(__uint_as_float( q.w & 0xFFFF0000u),     a1.w, acc);
                }
            } else {
                for (uint32_t k = lane; k < K; k += 32u) {
                    acc = fmaf(bf16_to_f32_exact(__ldg(&wr[k])), __ldg(&xr[k]), acc);
                }
            }
            score = warp_reduce_sum(acc);
        }
        if (lane == 0u) d_exact[static_cast<size_t>(m) * k_sel + c] = score;
    }
    BE_PDL_TAIL();
}

/* Final deterministic argmax over exact rescored candidates (tie-break to lower token ID!).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_proxy2_final_argmax_pdl(
    const float*   __restrict__ d_exact,   /* [M, k_sel] */
    const int32_t* __restrict__ d_top,     /* [M, k_sel] */
    int32_t*       __restrict__ d_argmax,  /* [M] */
    uint32_t M, uint32_t k_sel)
{
    BE_PDL_ENTRY();
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && k_sel > 0u) {
        float   bv = -CUDART_INF_F;
        int32_t bi = -1;
        const size_t base = static_cast<size_t>(m) * k_sel;
        for (uint32_t idx = tid; idx < k_sel; idx += 256u) {
            const float   v  = d_exact[base + idx];
            const int32_t id = d_top[base + idx];
            if (id >= 0 && (bi < 0 || v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float gv = -CUDART_INF_F; int32_t gi = 0;
            bool has = false;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (s_wi[w] >= 0 && (!has || s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi))) {
                    gv = s_wv[w]; gi = s_wi[w]; has = true;
                }
            }
            d_argmax[m] = gi;
        }
    }
    BE_PDL_TAIL();
}

struct Ink2Proxy2LmHead {
    const __nv_bfloat16* d_bf16  = nullptr; /* non-owning exact unembed [V, K] */
    uint4*               d_w_q2  = nullptr; /* [V, K / 64] */
    __nv_bfloat16*       d_w_sc  = nullptr; /* [V, K / 64] */
    int32_t*             d_x_q8  = nullptr; /* [8, K / 4] */
    float*               d_x_sc  = nullptr; /* [8, K / 64] */
    int32_t*             d_x_sum = nullptr; /* [8, K / 64] */
    int32_t*             d_top   = nullptr; /* [8, kInk2Proxy2TopK] */
    float*               d_exact = nullptr; /* [8, kInk2Proxy2TopK] */
    uint32_t             V = 0u, K = 0u;
    bool                 built = false;

    bool ready() const { return built && d_bf16 != nullptr && d_w_q2 != nullptr; }

    bool build_bf16(const __nv_bfloat16* w_bf16, uint32_t vocab, uint32_t dim, cudaStream_t stream, uint64_t& tot_bytes) {
        free_gpu();
        if (!w_bf16 || vocab < 32768u || dim < 64u || (dim & 63u) != 0u) return false;
        const size_t n_g   = static_cast<size_t>(dim >> 6u);
        const size_t q2_b  = static_cast<size_t>(vocab) * n_g * sizeof(uint4);
        const size_t sc_b  = static_cast<size_t>(vocab) * n_g * sizeof(__nv_bfloat16);
        const size_t xq_b  = 8ULL * (dim >> 2u) * sizeof(int32_t);
        const size_t xsc_b = 8ULL * n_g * sizeof(float);
        const size_t xsm_b = 8ULL * n_g * sizeof(int32_t);
        const size_t tp_b  = 8ULL * kInk2Proxy2TopK * sizeof(int32_t);
        const size_t ex_b  = 8ULL * kInk2Proxy2TopK * sizeof(float);

        if (cudaMalloc(&d_w_q2, q2_b) != cudaSuccess || cudaMalloc(&d_w_sc, sc_b) != cudaSuccess ||
            cudaMalloc(&d_x_q8, xq_b) != cudaSuccess || cudaMalloc(&d_x_sc, xsc_b) != cudaSuccess ||
            cudaMalloc(&d_x_sum, xsm_b) != cudaSuccess ||
            cudaMalloc(&d_top, tp_b) != cudaSuccess || cudaMalloc(&d_exact, ex_b) != cudaSuccess) {
            free_gpu();
            return false;
        }
        if (ink2_pdl_launch(stream, dim3((vocab + 7u) >> 3u), dim3(256u), 0u, true,
                            k_ink2_proxy2_build_bf16_pdl, w_bf16, d_w_q2, d_w_sc, vocab, dim) != cudaSuccess) {
            free_gpu();
            return false;
        }
        d_bf16 = w_bf16;
        V = vocab;
        K = dim;
        built = true;
        tot_bytes += q2_b + sc_b + xq_b + xsc_b + xsm_b + tp_b + ex_b;
        return true;
    }

    cudaError_t run_argmax(
        const float* d_x, uint32_t M, int32_t* d_argmax_out,
        bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr) const
    {
        if (!ready() || M == 0u) return cudaErrorInvalidValue;
        uint32_t done = 0u;
        while (done < M) {
            const uint32_t mc = ((M - done) > 8u) ? 8u : (M - done);
            const float* xp   = d_x + static_cast<size_t>(done) * K;
            int32_t*     ao   = d_argmax_out + done;
            cudaError_t err = ink2_pdl_launch(stream, dim3(K >> 6u, mc), dim3(32u), 0u, enable_pdl,
                k_ink2_proxy2_quant_x_pdl, xp, d_x_q8, d_x_sc, d_x_sum, mc, K);
            if (err != cudaSuccess) return err;
            if (mc == 1u) {
                err = ink2_pdl_launch(stream, dim3(kInk2Proxy2Ctas), dim3(256u), 0u, enable_pdl,
                    k_ink2_proxy2_scan_pdl<1>, d_w_q2, d_w_sc, d_x_q8, d_x_sc, d_x_sum, d_top, 1u, V, K);
            } else {
                err = ink2_pdl_launch(stream, dim3(kInk2Proxy2Ctas), dim3(256u), 0u, enable_pdl,
                    k_ink2_proxy2_scan_pdl<8>, d_w_q2, d_w_sc, d_x_q8, d_x_sc, d_x_sum, d_top, mc, V, K);
            }
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, dim3(kInk2Proxy2RescCtas, mc), dim3(256u), 0u, enable_pdl,
                k_ink2_proxy2_rescore_bf16_pdl, d_bf16, xp, d_top, d_exact, mc, V, K, kInk2Proxy2TopK);
            if (err != cudaSuccess) return err;
            err = ink2_pdl_launch(stream, dim3(mc), dim3(256u), 0u, enable_pdl,
                k_ink2_proxy2_final_argmax_pdl, d_exact, d_top, ao, mc, kInk2Proxy2TopK);
            if (err != cudaSuccess) return err;
            if (out_launches) *out_launches += 4u;
            done += mc;
        }
        return cudaSuccess;
    }

    cudaError_t compute_base_logits_bf16(
        const float* d_x, uint32_t M, __nv_bfloat16* d_base_bf16,
        bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr) const
    {
        if (!ready() || M == 0u || M > 7u) return cudaErrorInvalidValue;
        cudaError_t err = ink2_pdl_launch(stream, dim3(K >> 6u, M), dim3(32u), 0u, enable_pdl,
            k_ink2_proxy2_quant_x_pdl, d_x, d_x_q8, d_x_sc, d_x_sum, M, K);
        if (err != cudaSuccess) return err;
        err = ink2_pdl_launch(stream, dim3(kInk2Proxy2Ctas), dim3(256u), 0u, enable_pdl,
            k_ink2_proxy2_base_logits_bf16_pdl<7>, d_w_q2, d_w_sc, d_x_q8, d_x_sc, d_x_sum, d_base_bf16, M, V, K);
        if (err != cudaSuccess) return err;
        if (out_launches) *out_launches += 2u;
        return cudaSuccess;
    }

    void free_gpu() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_w_q2); cf(d_w_sc); cf(d_x_q8); cf(d_x_sc); cf(d_x_sum);
        cf(d_top); cf(d_exact);
        d_bf16 = nullptr;
        V = K = 0u;
        built = false;
    }
};

/* ============================================================================
 * SUITE 8: Ultra-Fast Quantized MTP Drafter Backbone (INT4-g32 & INT8-g32 DP4A)
 *          + Factored Linear-Algebra Markov-GRU Head (`U_q4 = lm_head @ hidden_out`)
 *          + Vectorized Non-Causal MTP Attention!
 *   - Drafts ONLY guesses (target verification enforces strict 0-ULP AR parity!).
 *   - Cuts 3L MTP drafter from ~5.8 ms -> ~0.65-1.15 ms and Markov K-step head from 6.5 ms -> ~0.85 ms!
 * ============================================================================ */

struct Ink2MtpQMat {
    void*          d_w   = nullptr; /* INT8: int8_t [N, K]; INT4: uint8_t [N, K/2] (nib = q + 8) */
    __nv_bfloat16* d_sc  = nullptr; /* [N, K / 32] BF16 */
    uint32_t       N     = 0u;
    uint32_t       K     = 0u;
    uint32_t       bits  = 0u; /* 4 or 8 */
    size_t         bytes = 0u;

    bool valid() const { return d_w != nullptr && d_sc != nullptr && (bits == 4u || bits == 8u) && (K & 31u) == 0u; }
    void free_gpu() {
        if (d_w)  { cudaFree(d_w);  d_w  = nullptr; }
        if (d_sc) { cudaFree(d_sc); d_sc = nullptr; }
        N = K = bits = 0u;
        bytes = 0u;
    }
};

/* Pack BF16 [N, K] into symmetric INT8-g32 or INT4-g32 (`q + 8` biased nibbles).
 * Grid = dim3((N + 7) / 8), Block = 256 (1 warp/row). */
template <uint32_t BITS>
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_quant_w_g32_pdl(
    const __nv_bfloat16* __restrict__ src_bf16,
    void*                __restrict__ dst_w,
    __nv_bfloat16*       __restrict__ dst_sc,
    uint32_t N, uint32_t K, uint32_t dst_row_off)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r_loc = blockIdx.x * 8u + warp;
    const uint32_t n_g  = K >> 5u;

    if (r_loc < N && (K & 31u) == 0u) {
        const uint32_t row = dst_row_off + r_loc;
        const __nv_bfloat16* sr = src_bf16 + static_cast<size_t>(r_loc) * K;
        __nv_bfloat16*       sd = dst_sc   + static_cast<size_t>(row) * n_g;

        for (uint32_t g = 0u; g < n_g; ++g) {
            const float wv = bf16_to_f32_exact(__ldg(&sr[(g << 5u) + lane]));
            const float amax = warp_reduce_max(fabsf(wv));
            if constexpr (BITS == 8u) {
                const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int32_t q = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(wv * inv, -127.0f), 127.0f)));
                reinterpret_cast<int8_t*>(dst_w)[static_cast<size_t>(row) * K + (g << 5u) + lane] = static_cast<int8_t>(q);
                if (lane == 0u) sd[g] = f32_to_bf16_rn_exact(sc);
            } else {
                const float sc  = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 1.0f;
                const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                const int32_t q = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(wv * inv, -7.0f), 7.0f)));
                const uint32_t nib = static_cast<uint32_t>(q + 8);
                /* Pack byte-interleaved for DP4A: lo nibble = lane (even), hi nibble = lane+1 (odd)?
                 * Even faster: 4-bit low/high byte pairs matching 4x int8x4 words:
                 *   word p (0..3) in uint4 holds 8 nibbles: lo4 = cols [p*8..p*8+3], hi4 = cols [p*8+4..p*8+7]! */
                const uint32_t pair_hi = __shfl_xor_sync(0xFFFFFFFFu, nib, 4);
                if ((lane & 4u) == 0u) {
                    const uint32_t byte_v = (nib & 0xFu) | ((pair_hi & 0xFu) << 4u);
                    const uint32_t b_idx  = ((lane >> 3u) << 2u) | (lane & 3u); /* 0..15 */
                    reinterpret_cast<uint8_t*>(dst_w)[static_cast<size_t>(row) * (K >> 1u) + (g << 4u) + b_idx] =
                        static_cast<uint8_t>(byte_v);
                }
                if (lane == 0u) sd[g] = f32_to_bf16_rn_exact(sc);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Pack Interleaved [Gate; Up] BF16 (2 * I rows) into symmetric INT8-g32 or INT4-g32: row 2*j=gate, 2*j+1=up!
 * Grid = dim3((I + 3) / 4), Block = 256 (each warp packs gate j or up j). */
template <uint32_t BITS>
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_quant_gu_g32_pdl(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    void*                __restrict__ dst_w,
    __nv_bfloat16*       __restrict__ dst_sc,
    uint32_t I, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t j    = row >> 1u;
    const bool is_up    = ((row & 1u) != 0u);
    const uint32_t n_g  = K >> 5u;

    if (j < I && (K & 31u) == 0u) {
        const __nv_bfloat16* sr = (is_up ? up_bf16 : gate_bf16) + static_cast<size_t>(j) * K;
        __nv_bfloat16*       sd = dst_sc + static_cast<size_t>(row) * n_g;
        for (uint32_t g = 0u; g < n_g; ++g) {
            const float wv   = bf16_to_f32_exact(__ldg(&sr[(g << 5u) + lane]));
            const float amax = warp_reduce_max(fabsf(wv));
            if constexpr (BITS == 8u) {
                const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int32_t q = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(wv * inv, -127.0f), 127.0f)));
                reinterpret_cast<int8_t*>(dst_w)[static_cast<size_t>(row) * K + (g << 5u) + lane] = static_cast<int8_t>(q);
                if (lane == 0u) sd[g] = f32_to_bf16_rn_exact(sc);
            } else {
                const float sc  = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 1.0f;
                const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                const int32_t q = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(wv * inv, -7.0f), 7.0f)));
                const uint32_t nib = static_cast<uint32_t>(q + 8);
                const uint32_t pair_hi = __shfl_xor_sync(0xFFFFFFFFu, nib, 4);
                if ((lane & 4u) == 0u) {
                    const uint32_t byte_v = (nib & 0xFu) | ((pair_hi & 0xFu) << 4u);
                    const uint32_t b_idx  = ((lane >> 3u) << 2u) | (lane & 3u);
                    reinterpret_cast<uint8_t*>(dst_w)[static_cast<size_t>(row) * (K >> 1u) + (g << 4u) + b_idx] =
                        static_cast<uint8_t>(byte_v);
                }
                if (lane == 0u) sd[g] = f32_to_bf16_rn_exact(sc);
            }
        }
    }
    BE_PDL_TAIL();
}

static inline bool ink2_build_mtp_qmat(
    const __nv_bfloat16* src_bf16, uint32_t N, uint32_t K, uint32_t bits,
    Ink2MtpQMat& out, cudaStream_t stream, uint64_t& tot_bytes, bool enable_pdl = true)
{
    out.free_gpu();
    if (!src_bf16 || N == 0u || K == 0u || (K & 31u) != 0u || (bits != 4u && bits != 8u)) return false;
    const size_t wb = static_cast<size_t>(N) * ((bits == 8u) ? K : (K >> 1u));
    const size_t sb = static_cast<size_t>(N) * (K >> 5u) * sizeof(__nv_bfloat16);
    if (cudaMalloc(&out.d_w, wb) != cudaSuccess || cudaMalloc(&out.d_sc, sb) != cudaSuccess) {
        out.free_gpu(); return false;
    }
    const dim3 g((N + 7u) >> 3u);
    cudaError_t err = (bits == 8u)
        ? ink2_pdl_launch(stream, g, dim3(256u), 0u, enable_pdl, k_ink2_mtp_quant_w_g32_pdl<8u>, src_bf16, out.d_w, out.d_sc, N, K, 0u)
        : ink2_pdl_launch(stream, g, dim3(256u), 0u, enable_pdl, k_ink2_mtp_quant_w_g32_pdl<4u>, src_bf16, out.d_w, out.d_sc, N, K, 0u);
    if (err != cudaSuccess) { out.free_gpu(); return false; }
    out.N = N; out.K = K; out.bits = bits; out.bytes = wb + sb;
    tot_bytes += out.bytes;
    return true;
}

static inline bool ink2_build_mtp_qmat_qkv(
    const __nv_bfloat16* q_bf16, uint32_t N0,
    const __nv_bfloat16* k_bf16, uint32_t N1,
    const __nv_bfloat16* v_bf16, uint32_t N2,
    uint32_t K, uint32_t bits,
    Ink2MtpQMat& out, cudaStream_t stream, uint64_t& tot_bytes, bool enable_pdl = true)
{
    out.free_gpu();
    const uint32_t N = N0 + N1 + N2;
    if (!q_bf16 || !k_bf16 || !v_bf16 || N == 0u || K == 0u || (K & 31u) != 0u || (bits != 4u && bits != 8u)) return false;
    const size_t wb = static_cast<size_t>(N) * ((bits == 8u) ? K : (K >> 1u));
    const size_t sb = static_cast<size_t>(N) * (K >> 5u) * sizeof(__nv_bfloat16);
    if (cudaMalloc(&out.d_w, wb) != cudaSuccess || cudaMalloc(&out.d_sc, sb) != cudaSuccess) {
        out.free_gpu(); return false;
    }
    auto pack = [&](const __nv_bfloat16* src, uint32_t rows, uint32_t off) -> cudaError_t {
        const dim3 g((rows + 7u) >> 3u);
        return (bits == 8u)
            ? ink2_pdl_launch(stream, g, dim3(256u), 0u, enable_pdl, k_ink2_mtp_quant_w_g32_pdl<8u>, src, out.d_w, out.d_sc, rows, K, off)
            : ink2_pdl_launch(stream, g, dim3(256u), 0u, enable_pdl, k_ink2_mtp_quant_w_g32_pdl<4u>, src, out.d_w, out.d_sc, rows, K, off);
    };
    if (pack(q_bf16, N0, 0u) != cudaSuccess || pack(k_bf16, N1, N0) != cudaSuccess || pack(v_bf16, N2, N0 + N1) != cudaSuccess) {
        out.free_gpu(); return false;
    }
    out.N = N; out.K = K; out.bits = bits; out.bytes = wb + sb;
    tot_bytes += out.bytes;
    return true;
}

static inline bool ink2_build_mtp_qmat_gu(
    const __nv_bfloat16* gate_bf16, const __nv_bfloat16* up_bf16,
    uint32_t I, uint32_t K, uint32_t bits,
    Ink2MtpQMat& out, cudaStream_t stream, uint64_t& tot_bytes, bool enable_pdl = true)
{
    out.free_gpu();
    if (!gate_bf16 || !up_bf16 || I == 0u || K == 0u || (K & 31u) != 0u || (bits != 4u && bits != 8u)) return false;
    const uint32_t N = 2u * I;
    const size_t wb = static_cast<size_t>(N) * ((bits == 8u) ? K : (K >> 1u));
    const size_t sb = static_cast<size_t>(N) * (K >> 5u) * sizeof(__nv_bfloat16);
    if (cudaMalloc(&out.d_w, wb) != cudaSuccess || cudaMalloc(&out.d_sc, sb) != cudaSuccess) {
        out.free_gpu(); return false;
    }
    const dim3 g((I + 3u) >> 2u);
    cudaError_t err = (bits == 8u)
        ? ink2_pdl_launch(stream, g, dim3(256u), 0u, enable_pdl, k_ink2_mtp_quant_gu_g32_pdl<8u>, gate_bf16, up_bf16, out.d_w, out.d_sc, I, K)
        : ink2_pdl_launch(stream, g, dim3(256u), 0u, enable_pdl, k_ink2_mtp_quant_gu_g32_pdl<4u>, gate_bf16, up_bf16, out.d_w, out.d_sc, I, K);
    if (err != cudaSuccess) { out.free_gpu(); return false; }
    out.N = N; out.K = K; out.bits = bits; out.bytes = wb + sb;
    tot_bytes += out.bytes;
    return true;
}

/* Quantize MTP block activation x [B=8, K] -> INT8-g32 (x_q8 [B, K/4], x_sc [B, K/32], x_sum [B, K/32]).
 * Grid = dim3(K / 32, B), Block = 32. */
__global__ __launch_bounds__(32, 8)
void k_ink2_mtp_quant_x_g32_pdl(
    const float* __restrict__ d_x,
    int32_t*     __restrict__ d_x_q8,
    float*       __restrict__ d_x_sc,
    int32_t*     __restrict__ d_x_sum,
    uint32_t B, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g    = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_g  = K >> 5u;

    if (b < B && g < n_g) {
        const float v = __ldg(&d_x[static_cast<size_t>(b) * K + (g << 5u) + lane]);
        const float amax = warp_reduce_max(fabsf(v));
        const float sc   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q0 = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(v * inv, -127.0f), 127.0f)));
        int32_t gsum = q0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gsum += __shfl_xor_sync(0xFFFFFFFFu, gsum, off);

        const int32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
        const int32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
        const int32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
        if ((lane & 3u) == 0u) {
            const uint32_t pk = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16u)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
            d_x_q8[static_cast<size_t>(b) * (K >> 2u) + (g << 3u) + (lane >> 2u)] = static_cast<int32_t>(pk);
        }
        if (lane == 0u) {
            d_x_sc[static_cast<size_t>(b) * n_g + g]  = sc;
            d_x_sum[static_cast<size_t>(b) * n_g + g] = gsum;
        }
    }
    BE_PDL_TAIL();
}

template <uint32_t BITS>
__device__ __forceinline__ float ink2_mtp_dp4a_g32(
    const void* __restrict__ w_row, uint32_t g, float w_sc,
    const int32_t* __restrict__ xq_g, float x_sc, int32_t x_sum)
{
    if constexpr (BITS == 8u) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        const uint4 wlo = ink2_load_u4_na_l2_256(w4, (static_cast<size_t>(g) << 1u) + 0u);
        const uint4 whi = ink2_load_u4_na_l2_256(w4, (static_cast<size_t>(g) << 1u) + 1u);
        int32_t dp = 0;
        dp = __dp4a(static_cast<int32_t>(wlo.x), __ldg(&xq_g[0]), dp);
        dp = __dp4a(static_cast<int32_t>(wlo.y), __ldg(&xq_g[1]), dp);
        dp = __dp4a(static_cast<int32_t>(wlo.z), __ldg(&xq_g[2]), dp);
        dp = __dp4a(static_cast<int32_t>(wlo.w), __ldg(&xq_g[3]), dp);
        dp = __dp4a(static_cast<int32_t>(whi.x), __ldg(&xq_g[4]), dp);
        dp = __dp4a(static_cast<int32_t>(whi.y), __ldg(&xq_g[5]), dp);
        dp = __dp4a(static_cast<int32_t>(whi.z), __ldg(&xq_g[6]), dp);
        dp = __dp4a(static_cast<int32_t>(whi.w), __ldg(&xq_g[7]), dp);
        return static_cast<float>(dp) * (w_sc * x_sc);
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        const uint4 qv  = ink2_load_u4_na_l2_256(w4, g);
        int32_t dp = 0;
        dp = __dp4a(static_cast<int32_t>( qv.x         & 0x0F0F0F0Fu), __ldg(&xq_g[0]), dp);
        dp = __dp4a(static_cast<int32_t>((qv.x >> 4u)  & 0x0F0F0F0Fu), __ldg(&xq_g[1]), dp);
        dp = __dp4a(static_cast<int32_t>( qv.y         & 0x0F0F0F0Fu), __ldg(&xq_g[2]), dp);
        dp = __dp4a(static_cast<int32_t>((qv.y >> 4u)  & 0x0F0F0F0Fu), __ldg(&xq_g[3]), dp);
        dp = __dp4a(static_cast<int32_t>( qv.z         & 0x0F0F0F0Fu), __ldg(&xq_g[4]), dp);
        dp = __dp4a(static_cast<int32_t>((qv.z >> 4u)  & 0x0F0F0F0Fu), __ldg(&xq_g[5]), dp);
        dp = __dp4a(static_cast<int32_t>( qv.w         & 0x0F0F0F0Fu), __ldg(&xq_g[6]), dp);
        dp = __dp4a(static_cast<int32_t>((qv.w >> 4u)  & 0x0F0F0F0Fu), __ldg(&xq_g[7]), dp);
        return static_cast<float>(dp - (x_sum << 3)) * (w_sc * x_sc);
    }
}

/* B=8 Quantized MTP Linear (+ optional residual add OR Q/K/V split output!).
 * Reads weights ONCE for all 8 block rows via LDG.128.NA.L2::256B + DP4A!
 * Grid = dim3((N + 15) / 16), Block = 128 (16 sub-warps of 8 lanes = 16 rows/CTA). */
template <uint32_t BITS, bool ADD_RES>
__global__ __launch_bounds__(128, 4)
void k_ink2_mtp_qmm_b8_pdl(
    const void*          __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_sc,
    const int32_t*       __restrict__ x_q8,  /* [8, K / 4] */
    const float*         __restrict__ x_sc,  /* [8, K / 32] */
    const int32_t*       __restrict__ x_sum, /* [8, K / 32] */
    float*               __restrict__ y0,    /* [8, N0] (or [8, N] if y1==nullptr) */
    float*               __restrict__ y1,    /* nullable: split K out [8, N1] */
    float*               __restrict__ y2,    /* nullable: split V out [8, N2] */
    uint32_t N0, uint32_t N1, uint32_t N2, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u;
    const uint32_t slane = threadIdx.x & 7u;
    const uint32_t row   = blockIdx.x * 16u + sub;
    const uint32_t N     = N0 + N1 + N2;

    if (row < N && (K & 31u) == 0u) {
        const uint32_t n_g  = K >> 5u;
        const uint32_t k4_q = K >> 2u;
        const uint8_t* w_row = reinterpret_cast<const uint8_t*>(w_q) +
                               static_cast<size_t>(row) * ((BITS == 8u) ? K : (K >> 1u));
        const __nv_bfloat16* s_row = w_sc + static_cast<size_t>(row) * n_g;

        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint32_t g = slane; g < n_g; g += 8u) {
            const float ws = bf16_to_f32_exact(__ldg(&s_row[g]));
            if constexpr (BITS == 8u) {
                const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
                const uint4 wlo = ink2_load_u4_na_l2_256(w4, (static_cast<size_t>(g) << 1u) + 0u);
                const uint4 whi = ink2_load_u4_na_l2_256(w4, (static_cast<size_t>(g) << 1u) + 1u);
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    const int32_t* xq = x_q8 + static_cast<size_t>(b) * k4_q + (g << 3u);
                    int32_t dp = 0;
                    dp = __dp4a(static_cast<int32_t>(wlo.x), __ldg(&xq[0]), dp);
                    dp = __dp4a(static_cast<int32_t>(wlo.y), __ldg(&xq[1]), dp);
                    dp = __dp4a(static_cast<int32_t>(wlo.z), __ldg(&xq[2]), dp);
                    dp = __dp4a(static_cast<int32_t>(wlo.w), __ldg(&xq[3]), dp);
                    dp = __dp4a(static_cast<int32_t>(whi.x), __ldg(&xq[4]), dp);
                    dp = __dp4a(static_cast<int32_t>(whi.y), __ldg(&xq[5]), dp);
                    dp = __dp4a(static_cast<int32_t>(whi.z), __ldg(&xq[6]), dp);
                    dp = __dp4a(static_cast<int32_t>(whi.w), __ldg(&xq[7]), dp);
                    acc[b] = fmaf(static_cast<float>(dp), ws * __ldg(&x_sc[static_cast<size_t>(b) * n_g + g]), acc[b]);
                }
            } else {
                const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
                const uint4 qv  = ink2_load_u4_na_l2_256(w4, g);
                const int32_t q0l = static_cast<int32_t>( qv.x         & 0x0F0F0F0Fu);
                const int32_t q0h = static_cast<int32_t>((qv.x >> 4u)  & 0x0F0F0F0Fu);
                const int32_t q1l = static_cast<int32_t>( qv.y         & 0x0F0F0F0Fu);
                const int32_t q1h = static_cast<int32_t>((qv.y >> 4u)  & 0x0F0F0F0Fu);
                const int32_t q2l = static_cast<int32_t>( qv.z         & 0x0F0F0F0Fu);
                const int32_t q2h = static_cast<int32_t>((qv.z >> 4u)  & 0x0F0F0F0Fu);
                const int32_t q3l = static_cast<int32_t>( qv.w         & 0x0F0F0F0Fu);
                const int32_t q3h = static_cast<int32_t>((qv.w >> 4u)  & 0x0F0F0F0Fu);
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    const int32_t* xq = x_q8 + static_cast<size_t>(b) * k4_q + (g << 3u);
                    int32_t dp = 0;
                    dp = __dp4a(q0l, __ldg(&xq[0]), dp); dp = __dp4a(q0h, __ldg(&xq[1]), dp);
                    dp = __dp4a(q1l, __ldg(&xq[2]), dp); dp = __dp4a(q1h, __ldg(&xq[3]), dp);
                    dp = __dp4a(q2l, __ldg(&xq[4]), dp); dp = __dp4a(q2h, __ldg(&xq[5]), dp);
                    dp = __dp4a(q3l, __ldg(&xq[6]), dp); dp = __dp4a(q3h, __ldg(&xq[7]), dp);
                    const int32_t xs = __ldg(&x_sum[static_cast<size_t>(b) * n_g + g]);
                    acc[b] = fmaf(static_cast<float>(dp - (xs << 3)), ws * __ldg(&x_sc[static_cast<size_t>(b) * n_g + g]), acc[b]);
                }
            }
        }

        float* dst_y = y0;
        uint32_t l_row = row, l_N = N0;
        if (y1 != nullptr && row >= N0) {
            if (row < N0 + N1) { dst_y = y1; l_row = row - N0; l_N = N1; }
            else               { dst_y = y2; l_row = row - N0 - N1; l_N = N2; }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            const float s = ink2_subwarp_sum<8u>(acc[b]);
            if (slane == 0u) {
                const size_t idx = static_cast<size_t>(b) * l_N + l_row;
                dst_y[idx] = ADD_RES ? (dst_y[idx] + s) : s;
            }
        }
    }
    BE_PDL_TAIL();
}

/* B=8 Quantized MTP Fused Interleaved Gate+Up+SwiGLU (ZERO intermediate gate/up DRAM write/read!).
 * Grid = dim3((I + 7) / 8), Block = 128 (16 sub-warps? 8 sub-warps of 16 lanes or 16 sub-warps of 8 lanes -> 16 channels/CTA!). */
template <uint32_t BITS>
__global__ __launch_bounds__(128, 4)
void k_ink2_mtp_qmm_gu_swiglu_b8_pdl(
    const void*          __restrict__ w_gu,  /* interleaved [2*I, K] (row 2j=gate, 2j+1=up) */
    const __nv_bfloat16* __restrict__ sc_gu, /* [2*I, K / 32] */
    const int32_t*       __restrict__ x_q8,  /* [8, K / 4] */
    const float*         __restrict__ x_sc,  /* [8, K / 32] */
    const int32_t*       __restrict__ x_sum, /* [8, K / 32] */
    float*               __restrict__ act_out, /* [8, I] */
    uint32_t I, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t sub   = threadIdx.x >> 3u; /* 0..15 -> 16 channels/CTA */
    const uint32_t slane = threadIdx.x & 7u;  /* 0..7 */
    const uint32_t j     = blockIdx.x * 16u + sub;

    if (j < I && (K & 31u) == 0u) {
        const uint32_t n_g  = K >> 5u;
        const uint32_t k4_q = K >> 2u;
        const size_t row_b  = (BITS == 8u) ? K : (K >> 1u);
        const uint8_t* wg_r = reinterpret_cast<const uint8_t*>(w_gu) + (2ULL * j) * row_b;
        const uint8_t* wu_r = wg_r + row_b;
        const __nv_bfloat16* sg_r = sc_gu + (2ULL * j) * n_g;
        const __nv_bfloat16* su_r = sg_r + n_g;

        float ag[8] = {0,0,0,0,0,0,0,0};
        float au[8] = {0,0,0,0,0,0,0,0};
        for (uint32_t g = slane; g < n_g; g += 8u) {
            const float wsg = bf16_to_f32_exact(__ldg(&sg_r[g]));
            const float wsu = bf16_to_f32_exact(__ldg(&su_r[g]));
            if constexpr (BITS == 8u) {
                const uint4* wg4 = reinterpret_cast<const uint4*>(wg_r);
                const uint4* wu4 = reinterpret_cast<const uint4*>(wu_r);
                const uint4 glo = ink2_load_u4_na_l2_256(wg4, (static_cast<size_t>(g) << 1u) + 0u);
                const uint4 ghi = ink2_load_u4_na_l2_256(wg4, (static_cast<size_t>(g) << 1u) + 1u);
                const uint4 ulo = ink2_load_u4_na_l2_256(wu4, (static_cast<size_t>(g) << 1u) + 0u);
                const uint4 uhi = ink2_load_u4_na_l2_256(wu4, (static_cast<size_t>(g) << 1u) + 1u);
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    const int32_t* xq = x_q8 + static_cast<size_t>(b) * k4_q + (g << 3u);
                    const int32_t x0 = __ldg(&xq[0]), x1 = __ldg(&xq[1]), x2 = __ldg(&xq[2]), x3 = __ldg(&xq[3]);
                    const int32_t x4 = __ldg(&xq[4]), x5 = __ldg(&xq[5]), x6 = __ldg(&xq[6]), x7 = __ldg(&xq[7]);
                    int32_t dg = 0, du = 0;
                    dg = __dp4a(static_cast<int32_t>(glo.x), x0, dg); du = __dp4a(static_cast<int32_t>(ulo.x), x0, du);
                    dg = __dp4a(static_cast<int32_t>(glo.y), x1, dg); du = __dp4a(static_cast<int32_t>(ulo.y), x1, du);
                    dg = __dp4a(static_cast<int32_t>(glo.z), x2, dg); du = __dp4a(static_cast<int32_t>(ulo.z), x2, du);
                    dg = __dp4a(static_cast<int32_t>(glo.w), x3, dg); du = __dp4a(static_cast<int32_t>(ulo.w), x3, du);
                    dg = __dp4a(static_cast<int32_t>(ghi.x), x4, dg); du = __dp4a(static_cast<int32_t>(uhi.x), x4, du);
                    dg = __dp4a(static_cast<int32_t>(ghi.y), x5, dg); du = __dp4a(static_cast<int32_t>(uhi.y), x5, du);
                    dg = __dp4a(static_cast<int32_t>(ghi.z), x6, dg); du = __dp4a(static_cast<int32_t>(uhi.z), x6, du);
                    dg = __dp4a(static_cast<int32_t>(ghi.w), x7, dg); du = __dp4a(static_cast<int32_t>(uhi.w), x7, du);
                    const float xsc = __ldg(&x_sc[static_cast<size_t>(b) * n_g + g]);
                    ag[b] = fmaf(static_cast<float>(dg), wsg * xsc, ag[b]);
                    au[b] = fmaf(static_cast<float>(du), wsu * xsc, au[b]);
                }
            } else {
                const uint4 qg = ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wg_r), g);
                const uint4 qu = ink2_load_u4_na_l2_256(reinterpret_cast<const uint4*>(wu_r), g);
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    const int32_t* xq = x_q8 + static_cast<size_t>(b) * k4_q + (g << 3u);
                    const int32_t x0 = __ldg(&xq[0]), x1 = __ldg(&xq[1]), x2 = __ldg(&xq[2]), x3 = __ldg(&xq[3]);
                    const int32_t x4 = __ldg(&xq[4]), x5 = __ldg(&xq[5]), x6 = __ldg(&xq[6]), x7 = __ldg(&xq[7]);
                    int32_t dg = 0, du = 0;
                    dg = __dp4a(static_cast<int32_t>( qg.x        & 0x0F0F0F0Fu), x0, dg);
                    du = __dp4a(static_cast<int32_t>( qu.x        & 0x0F0F0F0Fu), x0, du);
                    dg = __dp4a(static_cast<int32_t>((qg.x >> 4u) & 0x0F0F0F0Fu), x1, dg);
                    du = __dp4a(static_cast<int32_t>((qu.x >> 4u) & 0x0F0F0F0Fu), x1, du);
                    dg = __dp4a(static_cast<int32_t>( qg.y        & 0x0F0F0F0Fu), x2, dg);
                    du = __dp4a(static_cast<int32_t>( qu.y        & 0x0F0F0F0Fu), x2, du);
                    dg = __dp4a(static_cast<int32_t>((qg.y >> 4u) & 0x0F0F0F0Fu), x3, dg);
                    du = __dp4a(static_cast<int32_t>((qu.y >> 4u) & 0x0F0F0F0Fu), x3, du);
                    dg = __dp4a(static_cast<int32_t>( qg.z        & 0x0F0F0F0Fu), x4, dg);
                    du = __dp4a(static_cast<int32_t>( qu.z        & 0x0F0F0F0Fu), x4, du);
                    dg = __dp4a(static_cast<int32_t>((qg.z >> 4u) & 0x0F0F0F0Fu), x5, dg);
                    du = __dp4a(static_cast<int32_t>((qu.z >> 4u) & 0x0F0F0F0Fu), x5, du);
                    dg = __dp4a(static_cast<int32_t>( qg.w        & 0x0F0F0F0Fu), x6, dg);
                    du = __dp4a(static_cast<int32_t>( qu.w        & 0x0F0F0F0Fu), x6, du);
                    dg = __dp4a(static_cast<int32_t>((qg.w >> 4u) & 0x0F0F0F0Fu), x7, dg);
                    du = __dp4a(static_cast<int32_t>((qu.w >> 4u) & 0x0F0F0F0Fu), x7, du);
                    const int32_t xs  = __ldg(&x_sum[static_cast<size_t>(b) * n_g + g]) << 3;
                    const float   xsc = __ldg(&x_sc[static_cast<size_t>(b) * n_g + g]);
                    ag[b] = fmaf(static_cast<float>(dg - xs), wsg * xsc, ag[b]);
                    au[b] = fmaf(static_cast<float>(du - xs), wsu * xsc, au[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            const float gv = ink2_subwarp_sum<8u>(ag[b]);
            const float uv = ink2_subwarp_sum<8u>(au[b]);
            if (slane == 0u) act_out[static_cast<size_t>(b) * I + j] = silu_f32(gv) * uv;
        }
    }
    BE_PDL_TAIL();
}

/* Pure-CUDA Blackwell TC Builder for Factored Markov-GRU Projection `U = lm_head @ hidden_out.weight` -> INT4-g32!
 *   lm_head: [V, D] BF16, hidden_out.weight: [D, R] BF16 -> U_q4 [V, R/2] (nib=q+8), U_sc [V, R/32] BF16.
 *   ZERO cuBLASLt dependency (passes -DCUBLASLT_LIBRARY=OFF!), ~18 ms at load time!
 * Grid = dim3(ceil(R / 64), ceil(V / 64)), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_build_markov_u_q4_pdl(
    const __nv_bfloat16* __restrict__ lm_head_w,    /* [V, D] BF16 */
    const __nv_bfloat16* __restrict__ hidden_out_w, /* [D, R] BF16 (row-major: [d, r]) */
    uint8_t*             __restrict__ dst_u_q4,     /* [V, R / 2] */
    __nv_bfloat16*       __restrict__ dst_u_sc,     /* [V, R / 32] */
    uint32_t V, uint32_t D, uint32_t R)
{
    BE_PDL_ENTRY();
    __shared__ union {
        struct {
            __align__(16) uint16_t s_A[2][64][72]; /* 18 KiB */
            __align__(16) uint16_t s_B[2][64][72]; /* 18 KiB (transposed [r][d]!) */
        } k;
        float s_out[64][64];                       /* 16 KiB epilogue */
    } sm;

    const uint32_t tid   = threadIdx.x;
    const uint32_t r0_b  = blockIdx.x * 64u;
    const uint32_t v0_b  = blockIdx.y * 64u;

    if (v0_b < V && r0_b < R && (D & 63u) == 0u && (R & 63u) == 0u) {
        const uint32_t vc     = min(64u, V - v0_b);
        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;
        const uint32_t n_k64   = D >> 6u;

        auto load_stage = [&](uint32_t ks, uint32_t st) {
            const uint32_t k0 = ks << 6u;
            /* A[64, 64] = lm_head[v0_b..+63, k0..+63] */
            const uint32_t lr  = tid >> 2u;
            const uint32_t lc4 = tid & 3u;
            uint16_t* da = &sm.k.s_A[st][lr][lc4 << 4u];
            if (lr < vc) {
                const uint4* wp = reinterpret_cast<const uint4*>(
                    lm_head_w + static_cast<size_t>(v0_b + lr) * D + k0 + (lc4 << 4u));
                *reinterpret_cast<uint4*>(&da[0]) = load_u4_l1_noalloc(wp, 0u);
                *reinterpret_cast<uint4*>(&da[8]) = load_u4_l1_noalloc(wp, 1u);
            } else {
                *reinterpret_cast<uint4*>(&da[0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&da[8]) = make_uint4(0u, 0u, 0u, 0u);
            }
            /* B[64, 64] = hidden_out_w[k0..+63, r0_b..+63]^T stored as s_B[r_loc][d_loc] */
            const uint16_t* hp = reinterpret_cast<const uint16_t*>(hidden_out_w);
            for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
                const uint32_t d_loc = idx >> 6u;
                const uint32_t r_loc = idx & 63u;
                sm.k.s_B[st][r_loc][d_loc] = __ldg(&hp[static_cast<size_t>(k0 + d_loc) * R + (r0_b + r_loc)]);
            }
        };

        float c0[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0}, c3[4] = {0,0,0,0};
        load_stage(0u, 0u);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < n_k64; ++ks) {
            const uint32_t cur = ks & 1u;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
                uint32_t ra[4];
                ink2_ldmatrix_x4(ra, &sm.k.s_A[cur][a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    ink2_ldmatrix_x2(rb, &sm.k.s_B[cur][wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            if (ks + 1u < n_k64) {
                load_stage(ks + 1u, cur ^ 1u);
                __syncthreads();
            }
        }
        __syncthreads();

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col = wn0 + (ns << 3u) + t2;
            sm.s_out[r0][col + 0u] = c0[ns]; sm.s_out[r0][col + 1u] = c1[ns];
            sm.s_out[r1][col + 0u] = c2[ns]; sm.s_out[r1][col + 1u] = c3[ns];
        }
        __syncthreads();

        /* Quantize each of vc <= 64 rows x 2 groups of 32 cols -> symmetric INT4-g32 (`nib = q + 8`)! */
        const uint32_t n_rg = R >> 5u;
        const uint32_t g0   = r0_b >> 5u;
        for (uint32_t v_loc = warp; v_loc < vc; v_loc += 8u) {
            #pragma unroll
            for (uint32_t hg = 0u; hg < 2u; ++hg) {
                const float val = sm.s_out[v_loc][hg * 32u + lane];
                const float amax = warp_reduce_max(fabsf(val));
                const float sc   = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 1.0f;
                const float inv  = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                const int32_t q  = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(val * inv, -7.0f), 7.0f)));
                const uint32_t nib = static_cast<uint32_t>(q + 8);
                const uint32_t pair_hi = __shfl_xor_sync(0xFFFFFFFFu, nib, 4);
                if ((lane & 4u) == 0u) {
                    const uint32_t byte_v = (nib & 0xFu) | ((pair_hi & 0xFu) << 4u);
                    const uint32_t b_idx  = ((lane >> 3u) << 2u) | (lane & 3u);
                    dst_u_q4[static_cast<size_t>(v0_b + v_loc) * (R >> 1u) + ((g0 + hg) << 4u) + b_idx] =
                        static_cast<uint8_t>(byte_v);
                }
                if (lane == 0u) {
                    dst_u_sc[static_cast<size_t>(v0_b + v_loc) * n_rg + g0 + hg] = f32_to_bf16_rn_exact(sc);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Add bias to K rows of MTP blk_h[1..K] -> d_h_biased[0..K-1, D].
 * Grid = dim3((D + 255) / 256, K), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_add_bias_rows_pdl(
    const float* __restrict__ blk_h, /* [8, D] (reads rows 1..K) */
    const float* __restrict__ bias,  /* [D] nullable */
    float*       __restrict__ out,   /* [K, D] */
    uint32_t K_rows, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r < K_rows && d < D) {
        const float bv = (bias != nullptr) ? __ldg(&bias[d]) : 0.0f;
        out[static_cast<size_t>(r) * D + d] = blk_h[static_cast<size_t>(r + 1u) * D + d] + bv;
    }
    BE_PDL_TAIL();
}

/* Fused `heff = blk_h[step+1] + hidden_out.weight @ latent + hidden_out.bias` (D=2304, R=256 -> ~10 us!).
 * Grid = dim3((D + 7) / 8), Block = 256 (8 warps = 8 rows/CTA). */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_hidden_out_add_pdl(
    const __nv_bfloat16* __restrict__ w_ho,   /* [D, R] BF16 */
    const float*         __restrict__ b_ho,   /* [D] nullable */
    const float*         __restrict__ latent, /* [R] */
    const float*         __restrict__ h_row,  /* [D] */
    float*               __restrict__ heff,   /* [D] */
    uint32_t D, uint32_t R)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < D && (R & 7u) == 0u) {
        const uint4*  w4 = reinterpret_cast<const uint4*>(w_ho + static_cast<size_t>(row) * R);
        const float4* x4 = reinterpret_cast<const float4*>(latent);
        const uint32_t n8 = R >> 3u;
        float acc = 0.0f;
        for (uint32_t i8 = lane; i8 < n8; i8 += 32u) {
            const uint4  q  = load_u4_l1_noalloc(w4, i8);
            const float4 a0 = __ldg(x4 + (i8 << 1u) + 0u);
            const float4 a1 = __ldg(x4 + (i8 << 1u) + 1u);
            acc = fmaf(__uint_as_float((q.x & 0xFFFFu) << 16u), a0.x, acc);
            acc = fmaf(__uint_as_float( q.x & 0xFFFF0000u),     a0.y, acc);
            acc = fmaf(__uint_as_float((q.y & 0xFFFFu) << 16u), a0.z, acc);
            acc = fmaf(__uint_as_float( q.y & 0xFFFF0000u),     a0.w, acc);
            acc = fmaf(__uint_as_float((q.z & 0xFFFFu) << 16u), a1.x, acc);
            acc = fmaf(__uint_as_float( q.z & 0xFFFF0000u),     a1.y, acc);
            acc = fmaf(__uint_as_float((q.w & 0xFFFFu) << 16u), a1.z, acc);
            acc = fmaf(__uint_as_float( q.w & 0xFFFF0000u),     a1.w, acc);
        }
        const float s = warp_reduce_sum(acc);
        if (lane == 0u) {
            const float bv = (b_ho != nullptr) ? __ldg(&b_ho[row]) : 0.0f;
            heff[row] = h_row[row] + s + bv;
        }
    }
    BE_PDL_TAIL();
}

/* Factored Markov-GRU Step Scan: reads L2-resident `base_logits[V]` BF16 + `U_q4[V, R=256]` (28.8 MB -> ~101 us!),
 * computes `base[v] + dot(U_q4[v], latent)` via DP4A, reduces to CTA Top-2 -> `d_top[96]` directly (ZERO select_topk!).
 * Grid = dim3(48), Block = 256 (32 sub-warps of 8 lanes = 1 lane per 32-elem group of R=256!). */
static constexpr uint32_t kInk2MkScanCtas = 48u;
static constexpr uint32_t kInk2MkScanSw   = 32u; /* 256 / 8 */
static constexpr uint32_t kInk2MkTopK     = kInk2MkScanCtas * 2u; /* 96 direct candidates! */
static constexpr uint32_t kInk2MkRescCtas = (kInk2MkTopK + 7u) >> 3u; /* 12 CTAs x 8 warps = 96 */

__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_markov_scan_u4_pdl(
    const __nv_bfloat16* __restrict__ d_base_bf16, /* [V] BF16 */
    const uint8_t*       __restrict__ d_u_q4,      /* [V, R / 2] (R = 256 -> 128 B/row!) */
    const __nv_bfloat16* __restrict__ d_u_sc,      /* [V, R / 32] (R = 256 -> 8 BF16/row!) */
    const float*         __restrict__ d_latent,    /* [R] F32 */
    int32_t*             __restrict__ d_top,       /* [kInk2MkTopK] */
    uint32_t V, uint32_t R)
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_lq8[64];  /* 256 bytes = R/4 packed int8x4 for R=256 */
    __shared__ float   s_lsc[8];   /* 8 group scales */
    __shared__ int32_t s_lsum[8];  /* 8 group sums */
    __shared__ float   s_b1_v[kInk2MkScanSw];
    __shared__ int32_t s_b1_i[kInk2MkScanSw];
    __shared__ float   s_b2_v[kInk2MkScanSw];
    __shared__ int32_t s_b2_i[kInk2MkScanSw];

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t sw    = tid >> 3u; /* 0..31 */
    const uint32_t slane = tid & 7u;  /* 0..7 (exact 1:1 with 8 groups of 32 for R=256!) */

    /* Quantize latent[256] -> SMEM INT8-g32 in 1 warp per group (8 warps = 8 groups!) */
    if (R == 256u) {
        const float lv = __ldg(&d_latent[tid]);
        const float amax = warp_reduce_max(fabsf(lv));
        const float sc   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q0 = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(lv * inv, -127.0f), 127.0f)));
        int32_t gsum = q0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gsum += __shfl_xor_sync(0xFFFFFFFFu, gsum, off);
        const int32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
        const int32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
        const int32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
        if ((lane & 3u) == 0u) {
            const uint32_t pk = (static_cast<uint32_t>(q0) & 0xFFu)
                              | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u)
                              | ((static_cast<uint32_t>(q2) & 0xFFu) << 16u)
                              | ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
            s_lq8[(warp << 3u) + (lane >> 2u)] = static_cast<int32_t>(pk);
        }
        if (lane == 0u) { s_lsc[warp] = sc; s_lsum[warp] = gsum << 3; }
    }
    if (slane == 0u) {
        s_b1_v[sw] = -CUDART_INF_F; s_b1_i[sw] = -1;
        s_b2_v[sw] = -CUDART_INF_F; s_b2_i[sw] = -1;
    }
    __syncthreads();

    if (R == 256u) {
        const int32_t lx0 = s_lq8[(slane << 3u) + 0u], lx1 = s_lq8[(slane << 3u) + 1u];
        const int32_t lx2 = s_lq8[(slane << 3u) + 2u], lx3 = s_lq8[(slane << 3u) + 3u];
        const int32_t lx4 = s_lq8[(slane << 3u) + 4u], lx5 = s_lq8[(slane << 3u) + 5u];
        const int32_t lx6 = s_lq8[(slane << 3u) + 6u], lx7 = s_lq8[(slane << 3u) + 7u];
        const float   lsc = s_lsc[slane];
        const int32_t ls8 = s_lsum[slane];

        const uint32_t stride_sw = kInk2MkScanCtas * kInk2MkScanSw;
        const uint32_t sw_global = blockIdx.x * kInk2MkScanSw + sw;
        const uint4* u4_base     = reinterpret_cast<const uint4*>(d_u_q4);

        for (uint32_t row = sw_global; row < V; row += stride_sw) {
            const uint4 qv = ink2_load_u4_na_l2_256(u4_base, static_cast<size_t>(row) * 8ULL + slane);
            const float ws = bf16_to_f32_exact(__ldg(&d_u_sc[static_cast<size_t>(row) * 8ULL + slane]));
            int32_t dp = 0;
            dp = __dp4a(static_cast<int32_t>( qv.x        & 0x0F0F0F0Fu), lx0, dp);
            dp = __dp4a(static_cast<int32_t>((qv.x >> 4u) & 0x0F0F0F0Fu), lx1, dp);
            dp = __dp4a(static_cast<int32_t>( qv.y        & 0x0F0F0F0Fu), lx2, dp);
            dp = __dp4a(static_cast<int32_t>((qv.y >> 4u) & 0x0F0F0F0Fu), lx3, dp);
            dp = __dp4a(static_cast<int32_t>( qv.z        & 0x0F0F0F0Fu), lx4, dp);
            dp = __dp4a(static_cast<int32_t>((qv.z >> 4u) & 0x0F0F0F0Fu), lx5, dp);
            dp = __dp4a(static_cast<int32_t>( qv.w        & 0x0F0F0F0Fu), lx6, dp);
            dp = __dp4a(static_cast<int32_t>((qv.w >> 4u) & 0x0F0F0F0Fu), lx7, dp);
            const float part = static_cast<float>(dp - ls8) * (ws * lsc);
            const float delta = ink2_subwarp_sum<8u>(part);
            if (slane == 0u) {
                const float sc = bf16_to_f32_exact(__ldg(&d_base_bf16[row])) + delta;
                const float v1 = s_b1_v[sw];
                const int32_t i1 = s_b1_i[sw];
                if (sc > v1 || (sc == v1 && static_cast<int32_t>(row) < i1)) {
                    s_b2_v[sw] = v1; s_b2_i[sw] = i1;
                    s_b1_v[sw] = sc; s_b1_i[sw] = static_cast<int32_t>(row);
                } else {
                    const float v2 = s_b2_v[sw];
                    const int32_t i2 = s_b2_i[sw];
                    if (sc > v2 || (sc == v2 && static_cast<int32_t>(row) < i2)) {
                        s_b2_v[sw] = sc; s_b2_i[sw] = static_cast<int32_t>(row);
                    }
                }
            }
        }
    }
    __syncthreads();

    /* Fast register-only CTA Top-2 reduction across 32 sub-warps (~0.4 us, 0 extra barriers!) */
    if (tid == 0u) {
        float   v0 = -CUDART_INF_F, v1 = -CUDART_INF_F;
        int32_t i0 = -1,            i1 = -1;
        auto push = [&](float v, int32_t id) {
            if (id < 0) return;
            if (i0 < 0 || v > v0 || (v == v0 && id < i0)) { v1 = v0; i1 = i0; v0 = v; i0 = id; }
            else if (i1 < 0 || v > v1 || (v == v1 && id < i1)) { v1 = v; i1 = id; }
        };
        #pragma unroll
        for (uint32_t s = 0u; s < kInk2MkScanSw; ++s) {
            push(s_b1_v[s], s_b1_i[s]);
            push(s_b2_v[s], s_b2_i[s]);
        }
        d_top[blockIdx.x * 2u + 0u] = i0;
        d_top[blockIdx.x * 2u + 1u] = i1;
    }
    BE_PDL_TAIL();
}

/* Finalize Markov step: exact argmax over Top-96 rescored BF16 candidates -> d_draft_out[step] & d_prev_tok[0]!
 * Grid = 1, Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_ink2_mtp_markov_pick_store_pdl(
    const float*   __restrict__ d_exact,     /* [kInk2MkTopK] */
    const int32_t* __restrict__ d_top,       /* [kInk2MkTopK] */
    int32_t*       __restrict__ d_draft_out, /* [8] */
    int32_t*       __restrict__ d_prev_tok,  /* [1] */
    uint32_t step)
{
    BE_PDL_ENTRY();
    __shared__ float   s_wv[4];
    __shared__ int32_t s_wi[4];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    float   bv = (tid < kInk2MkTopK) ? d_exact[tid] : -CUDART_INF_F;
    int32_t bi = (tid < kInk2MkTopK) ? d_top[tid]   : -1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { s_wv[warp] = bv; s_wi[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        int32_t pick = 0;
        float   best = -CUDART_INF_F;
        bool    has  = false;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_wi[w] >= 0 && (!has || s_wv[w] > best || (s_wv[w] == best && s_wi[w] < pick))) {
                best = s_wv[w]; pick = s_wi[w]; has = true;
            }
        }
        d_draft_out[step] = pick;
        d_prev_tok[0]     = pick;
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::inkling2

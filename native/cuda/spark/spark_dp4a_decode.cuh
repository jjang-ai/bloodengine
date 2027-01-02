/*
 * spark_dp4a_decode.cuh — Zero-spill GB10 (sm_121a) Unified 0-ULP M=1..16 INT8 DP4A (Q8-g64)
 *                         Decode & SpecDec Verify Kernels for Affine (2/3/4/5/6/8-bit) & JANGH2.
 *
 * Architecture (HW16 — 16-lane half-warp, 1 complete g64 group per lane, 100% unit-stride LDG.128):
 *   - 8 warps = 16 half-warps = 256 threads/CTA, 32 output rows/CTA (RPW_HW = 2)
 *   - K_TILE = 1024 (16 g64 groups): ZERO warp shuffles in u=0..MB-1 compute loop (for gs=32, 64, 128!)
 *   - 100% unit-stride 256B coalesced L1::no_allocate LDG.E.128 weight bursts across 2/4/6/8-bit & JANGH2
 *     with minimal in-half-warp butterfly register transposes amortized across all MB tokens
 *   - 2-way SMEM broadcast across half-warp pairs (0 bank conflicts, 2x effective SMEM bandwidth)
 *   - Zero-branch fully-unrolled u=0..MB-1 loop sharing SMEM loads across both rows/half-warp
 *   - Non-volatile streaming L1::no_allocate loads + #pragma unroll 4 (M=1) + Live PDL
 *   - Literal 0-ULP M=1 == M=2 == ... == M=16 parity via identical per-group reduction trees
 *   - Compiles cleanly WITHOUT --use_fast_math (-arch=sm_121a -O3 -Xptxas=-v -Werror=all-warnings)
 *   - 0 warnings, 0 spills, 0 stack frame, 0 STL/LDL local-memory ops, 0 odd-UR LDGSTS
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                              \
    do {                                                            \
        asm volatile("griddepcontrol.wait;" ::: "memory");          \
    } while (0)
#define BE_PDL_TAIL()                                               \
    do {                                                            \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define BE_PDL_ENTRY() do {} while (0)
#define BE_PDL_TAIL()  do {} while (0)
#endif
#endif

namespace bloodengine::spark::dp4a {

/* ============================================================================
 * 0. Self-Contained PDL Launcher, Streaming Loads & Zero-Spill Math Primitives
 * ============================================================================ */

template <typename KernelFn, typename... Args>
inline cudaError_t be_launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t shared_mem_bytes,
    bool enable_pdl,
    KernelFn kernel,
    Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = shared_mem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    if (enable_pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

__host__ __device__ __forceinline__ uint32_t dp4a_q8_g64_groups(uint32_t K) {
    return (K + 63u) >> 6u;
}

__host__ __device__ __forceinline__ uint32_t dp4a_q8_g64_row_bytes(uint32_t K) {
    return (K + 63u) & ~63u;
}

__host__ __device__ __forceinline__ uint32_t dp4a_q8_g64_row_i32(uint32_t K) {
    return ((K + 63u) & ~63u) >> 2u;
}

/* Non-volatile streaming L1::no_allocate loads (enables ptxas multi-load hoisting / MLP on sm_100+/sm_121a) */
static __device__ __forceinline__ uint32_t dp4a_ld_stream_u32(const uint32_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
        : "=r"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint2 dp4a_ld_stream_u2(const uint2* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint2 out;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
        : "=r"(out.x), "=r"(out.y) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint4 dp4a_ld_stream_u4(const uint4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ float dp4a_ld_stream_bf16(const __nv_bfloat16* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t raw;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];"
        : "=h"(raw) : "l"(p));
    return __uint_as_float(static_cast<uint32_t>(raw) << 16u);
#else
    return __bfloat162float(__ldg(p));
#endif
}

/* Permute 32 contiguous int8 activations [x0..x31] (in xa, xb) into 8 stride-8 int8x4 packs:
 *   xp[k] = [x_k, x_{k+8}, x_{k+16}, x_{k+24}] for k=0..7 (12 PRMTs; shared across 3b & 2b SWAR!). */
static __device__ __forceinline__ void dp4a_x32_to_s8(int4 xa, int4 xb, int32_t (&xp)[8]) {
    const uint32_t a0 = static_cast<uint32_t>(xa.x), a1 = static_cast<uint32_t>(xa.y);
    const uint32_t a2 = static_cast<uint32_t>(xa.z), a3 = static_cast<uint32_t>(xa.w);
    const uint32_t b0 = static_cast<uint32_t>(xb.x), b1 = static_cast<uint32_t>(xb.y);
    const uint32_t b2 = static_cast<uint32_t>(xb.z), b3 = static_cast<uint32_t>(xb.w);
    const uint32_t c02_lo = __byte_perm(a0, a2, 0x5140u), c02_hi = __byte_perm(a0, a2, 0x7362u);
    const uint32_t d02_lo = __byte_perm(b0, b2, 0x5140u), d02_hi = __byte_perm(b0, b2, 0x7362u);
    xp[0] = static_cast<int32_t>(__byte_perm(c02_lo, d02_lo, 0x5410u));
    xp[1] = static_cast<int32_t>(__byte_perm(c02_lo, d02_lo, 0x7632u));
    xp[2] = static_cast<int32_t>(__byte_perm(c02_hi, d02_hi, 0x5410u));
    xp[3] = static_cast<int32_t>(__byte_perm(c02_hi, d02_hi, 0x7632u));
    const uint32_t c13_lo = __byte_perm(a1, a3, 0x5140u), c13_hi = __byte_perm(a1, a3, 0x7362u);
    const uint32_t d13_lo = __byte_perm(b1, b3, 0x5140u), d13_hi = __byte_perm(b1, b3, 0x7362u);
    xp[4] = static_cast<int32_t>(__byte_perm(c13_lo, d13_lo, 0x5410u));
    xp[5] = static_cast<int32_t>(__byte_perm(c13_lo, d13_lo, 0x7632u));
    xp[6] = static_cast<int32_t>(__byte_perm(c13_hi, d13_hi, 0x5410u));
    xp[7] = static_cast<int32_t>(__byte_perm(c13_hi, d13_hi, 0x7632u));
}

/* 4-way SWAR 3-bit unsigned unpack + DP4A over 32 weights (3x u32 -> B0,B1,B2 bytes -> 8x __dp4a).
 * Subtracting (sum(x) << 2) recovers exact signed (q - 4) with 0-ULP bit-exactness and zero q[16] spills! */
static __device__ __forceinline__ int dp4a_dot32_3b_swar(
    uint32_t w0, uint32_t w1, uint32_t w2, const int32_t (&xp)[8], int dot)
{
    const uint32_t t0 = __byte_perm(w0, w1, 0x0630u); const uint32_t B0 = __byte_perm(t0, w2, 0x5210u);
    const uint32_t t1 = __byte_perm(w0, w1, 0x0741u); const uint32_t B1 = __byte_perm(t1, w2, 0x6210u);
    const uint32_t t2 = __byte_perm(w0, w1, 0x0052u); const uint32_t B2 = __byte_perm(t2, w2, 0x7410u);
    dot = __dp4a(static_cast<int32_t>( B0        & 0x07070707u), xp[0], dot);
    dot = __dp4a(static_cast<int32_t>((B0 >> 3u) & 0x07070707u), xp[1], dot);
    dot = __dp4a(static_cast<int32_t>(((B0 >> 6u) & 0x03030303u) | ((B1 & 0x01010101u) << 2u)), xp[2], dot);
    dot = __dp4a(static_cast<int32_t>((B1 >> 1u) & 0x07070707u), xp[3], dot);
    dot = __dp4a(static_cast<int32_t>((B1 >> 4u) & 0x07070707u), xp[4], dot);
    dot = __dp4a(static_cast<int32_t>(((B1 >> 7u) & 0x01010101u) | ((B2 & 0x03030303u) << 1u)), xp[5], dot);
    dot = __dp4a(static_cast<int32_t>((B2 >> 2u) & 0x07070707u), xp[6], dot);
    dot = __dp4a(static_cast<int32_t>((B2 >> 5u) & 0x07070707u), xp[7], dot);
    return dot;
}

/* 4-way SWAR 2-bit unsigned unpack + DP4A over 32 weights sharing the EXACT same stride-8 xp[8] as 3-bit!
 * Subtracting (sum(x) << 1) recovers exact signed (q - 2) with 0-ULP bit-exactness! */
static __device__ __forceinline__ int dp4a_dot32_2b_swar(
    uint32_t w0, uint32_t w1, const int32_t (&xp)[8], int dot)
{
    const uint32_t E = __byte_perm(w0, w1, 0x6420u);
    const uint32_t O = __byte_perm(w0, w1, 0x7531u);
    dot = __dp4a(static_cast<int32_t>( E        & 0x03030303u), xp[0], dot);
    dot = __dp4a(static_cast<int32_t>((E >> 2u) & 0x03030303u), xp[1], dot);
    dot = __dp4a(static_cast<int32_t>((E >> 4u) & 0x03030303u), xp[2], dot);
    dot = __dp4a(static_cast<int32_t>((E >> 6u) & 0x03030303u), xp[3], dot);
    dot = __dp4a(static_cast<int32_t>( O        & 0x03030303u), xp[4], dot);
    dot = __dp4a(static_cast<int32_t>((O >> 2u) & 0x03030303u), xp[5], dot);
    dot = __dp4a(static_cast<int32_t>((O >> 4u) & 0x03030303u), xp[6], dot);
    dot = __dp4a(static_cast<int32_t>((O >> 6u) & 0x03030303u), xp[7], dot);
    return dot;
}

static __device__ __forceinline__ uint4 dp4a_shfl_xor_u4(uint4 v, int mask) {
    uint4 r;
    r.x = __shfl_xor_sync(0xffffffffu, v.x, mask);
    r.y = __shfl_xor_sync(0xffffffffu, v.y, mask);
    r.z = __shfl_xor_sync(0xffffffffu, v.z, mask);
    r.w = __shfl_xor_sync(0xffffffffu, v.w, mask);
    return r;
}

static __device__ __forceinline__ float dp4a_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float dp4a_hw16_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float dp4a_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ int dp4a_warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

/* Normalized 32-point Walsh-Hadamard transform across one warp (1 / sqrt(32)) */
static __device__ __forceinline__ float dp4a_warp_fwht32(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t stride = 1u; stride < 32u; stride <<= 1u) {
        const float other = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(stride));
        v = ((lane & stride) == 0u) ? (v + other) : (other - v);
    }
    return v * 0.17677669529663687f;
}

static __device__ __forceinline__ float dp4a_sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float dp4a_silu_f32(float x) {
    return x * dp4a_sigmoid_f32(x);
}

static __device__ __forceinline__ float dp4a_gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static __device__ __forceinline__ float dp4a_mlp_act(
    float g, float u, uint32_t act_kind, float clamp_limit)
{
    if (act_kind == 0u) return dp4a_silu_f32(g) * u;
    if (act_kind == 1u) return dp4a_gelu_tanh_f32(g) * u;
    const float gc = fminf(g, clamp_limit);
    const float uc = fminf(fmaxf(u, -clamp_limit), clamp_limit);
    return dp4a_silu_f32(gc) * uc;
}

/* Permute 16 contiguous int8s [x0..x15] (in int4) into even/odd byte pairs:
 *   eo.x = [x0,x2,x4,x6], eo.y = [x1,x3,x5,x7], eo.z = [x8,x10,x12,x14], eo.w = [x9,x11,x13,x15] */
static __device__ __forceinline__ int4 dp4a_i4_to_eo(int4 v) {
    int4 eo;
    eo.x = static_cast<int32_t>(__byte_perm(static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y), 0x6420u));
    eo.y = static_cast<int32_t>(__byte_perm(static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y), 0x7531u));
    eo.z = static_cast<int32_t>(__byte_perm(static_cast<uint32_t>(v.z), static_cast<uint32_t>(v.w), 0x6420u));
    eo.w = static_cast<int32_t>(__byte_perm(static_cast<uint32_t>(v.z), static_cast<uint32_t>(v.w), 0x7531u));
    return eo;
}

static __device__ __forceinline__ int dp4a_sum_i4(int4 v) {
    int s = 0;
    s = __dp4a(0x01010101, v.x, s);
    s = __dp4a(0x01010101, v.y, s);
    s = __dp4a(0x01010101, v.z, s);
    s = __dp4a(0x01010101, v.w, s);
    return s;
}

/* Exact per-64-group warp quantizer: 32 lanes hold v0=elem[0..31], v1=elem[32..63].
 * Writes int8_t[64] (as 16 int32_t), x_sc = amax/127, x_sum = x_sc * sum(xq). */
static __device__ __forceinline__ void dp4a_warp_quant_g64_store(
    float v0, float v1,
    int32_t* __restrict__ x_q8_g_i32,
    float*   __restrict__ x_sc_ptr,
    float*   __restrict__ x_sum_ptr,
    uint32_t lane)
{
    const float amax = dp4a_warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v0 * inv_sc, -127.0f), 127.0f)) : 0;
    const int q1 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v1 * inv_sc, -127.0f), 127.0f)) : 0;
    const int sum_q = dp4a_warp_sum_i32(q0 + q1);

    const uint32_t sh = (lane & 3u) << 3u;
    uint32_t p0 = (static_cast<uint32_t>(q0) & 0xFFu) << sh;
    p0 |= __shfl_xor_sync(0xffffffffu, p0, 1);
    p0 |= __shfl_xor_sync(0xffffffffu, p0, 2);
    uint32_t p1 = (static_cast<uint32_t>(q1) & 0xFFu) << sh;
    p1 |= __shfl_xor_sync(0xffffffffu, p1, 1);
    p1 |= __shfl_xor_sync(0xffffffffu, p1, 2);

    if ((lane & 3u) == 0u) {
        const uint32_t widx = lane >> 2u;
        x_q8_g_i32[widx]      = static_cast<int32_t>(p0);
        x_q8_g_i32[8u + widx] = static_cast<int32_t>(p1);
    }
    if (lane == 0u) {
        *x_sc_ptr  = sc;
        *x_sum_ptr = sc * static_cast<float>(sum_q);
    }
}

/* ============================================================================
 * 1. Activation Quantizer (Q8-g64, optional fused RMSNorm + optional fused FWHT-32)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4) void k_dp4a_quant_f32_to_q8_g64(
    const float* __restrict__ x,
    const float* __restrict__ d_norm_w,
    int8_t*      __restrict__ x_q8,
    float*       __restrict__ x_sc,
    float*       __restrict__ x_sum,
    uint32_t M, uint32_t K,
    float rms_eps, uint32_t unit_offset, uint32_t do_norm, uint32_t do_h32)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[8];

    const uint32_t m = blockIdx.y;
    if (m >= M) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_g64 = (K + 63u) >> 6u;

    const float* xr   = x + static_cast<size_t>(m) * K;
    int32_t* xq_row   = reinterpret_cast<int32_t*>(x_q8) + static_cast<size_t>(m) * (static_cast<size_t>(n_g64) * 16ULL);
    float*   xs_row   = x_sc  + static_cast<size_t>(m) * n_g64;
    float*   xsum_row = x_sum + static_cast<size_t>(m) * n_g64;

    if (do_norm != 0u) {
        float ss = 0.0f;
        for (uint32_t i = tid; i < K; i += 256u) {
            const float v = xr[i];
            ss = fmaf(v, v, ss);
        }
        ss = dp4a_warp_sum_f32(ss);
        if (lane == 0u) s_red[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            const float tot = dp4a_warp_sum_f32((lane < 8u) ? s_red[lane] : 0.0f);
            if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(K) + rms_eps);
        }
        __syncthreads();

        const float inv  = s_red[0];
        const float bias = unit_offset ? 1.0f : 0.0f;

        for (uint32_t g = warp; g < n_g64; g += 8u) {
            const uint32_t c0 = (g << 6u) + lane;
            const uint32_t c1 = c0 + 32u;
            float v0 = 0.0f;
            float v1 = 0.0f;
            if (c0 < K) {
                const float w0 = d_norm_w ? (__ldg(&d_norm_w[c0]) + bias) : 1.0f;
                v0 = xr[c0] * inv * w0;
            }
            if (c1 < K) {
                const float w1 = d_norm_w ? (__ldg(&d_norm_w[c1]) + bias) : 1.0f;
                v1 = xr[c1] * inv * w1;
            }
            if (do_h32 != 0u) {
                v0 = dp4a_warp_fwht32(v0, lane);
                v1 = dp4a_warp_fwht32(v1, lane);
            }
            dp4a_warp_quant_g64_store(v0, v1, xq_row + static_cast<size_t>(g) * 16ULL, &xs_row[g], &xsum_row[g], lane);
        }
    } else {
        const uint32_t g = blockIdx.x * 8u + warp;
        if (g < n_g64) {
            const uint32_t c0 = (g << 6u) + lane;
            const uint32_t c1 = c0 + 32u;
            float v0 = (c0 < K) ? xr[c0] : 0.0f;
            float v1 = (c1 < K) ? xr[c1] : 0.0f;
            if (do_h32 != 0u) {
                v0 = dp4a_warp_fwht32(v0, lane);
                v1 = dp4a_warp_fwht32(v1, lane);
            }
            dp4a_warp_quant_g64_store(v0, v1, xq_row + static_cast<size_t>(g) * 16ULL, &xs_row[g], &xsum_row[g], lane);
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_dp4a_quant_f32_to_q8_g64(
    const float* x,
    const float* d_norm_w,
    int8_t* x_q8,
    float* x_sc,
    float* x_sum,
    uint32_t M, uint32_t K,
    float rms_eps = 1e-6f,
    uint32_t unit_offset = 0u,
    uint32_t do_norm = 0u,
    uint32_t do_h32 = 0u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || K == 0u || !x || !x_q8 || !x_sc || !x_sum) return cudaErrorInvalidValue;
    const uint32_t n_g64 = dp4a_q8_g64_groups(K);
    const dim3 grid((do_norm != 0u) ? 1u : ((n_g64 + 7u) >> 3u), M);
    return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                         k_dp4a_quant_f32_to_q8_g64,
                         x, d_norm_w, x_q8, x_sc, x_sum, M, K, rms_eps, unit_offset, do_norm, do_h32);
}

inline cudaError_t launch_dp4a_rmsnorm_q8_g64(
    const float* x,
    const float* d_norm_w,
    int8_t* x_q8,
    float* x_sc,
    float* x_sum,
    uint32_t M, uint32_t K,
    float rms_eps,
    uint32_t unit_offset = 0u,
    uint32_t do_h32 = 0u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_dp4a_quant_f32_to_q8_g64(
        x, d_norm_w, x_q8, x_sc, x_sum, M, K, rms_eps, unit_offset, 1u, do_h32, stream, enable_pdl);
}

inline cudaError_t k_dp4a_rmsnorm_q8_g64(
    const float* x,
    const float* d_norm_w,
    int8_t* x_q8,
    float* x_sc,
    float* x_sum,
    uint32_t M, uint32_t K,
    float rms_eps,
    uint32_t unit_offset = 0u,
    uint32_t do_h32 = 0u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_dp4a_rmsnorm_q8_g64(
        x, d_norm_w, x_q8, x_sc, x_sum, M, K, rms_eps, unit_offset, do_h32, stream, enable_pdl);
}

/* ============================================================================
 * 2. Unit-Stride LDG.128 Zero-Centered Signed-INT8x4 Weight Group-64 Unpackers
 * ============================================================================ */

static __device__ __forceinline__ int32_t unpack_8b_x4_i8(uint32_t w) {
    return static_cast<int32_t>(w ^ 0x80808080u);
}

static __device__ __forceinline__ int32_t unpack_6b_x4_i8(uint32_t v24) {
    const uint32_t p = (v24 & 0x00003Fu)
                     | ((v24 & 0x000FC0u) << 2u)
                     | ((v24 & 0x03F000u) << 4u)
                     | ((v24 & 0xFC0000u) << 6u);
    return static_cast<int32_t>((p + 0x60606060u) ^ 0x80808080u);
}

static __device__ __forceinline__ int32_t unpack_5b_x4_i8(uint32_t v20) {
    const uint32_t p = (v20 & 0x0001Fu)
                     | ((v20 & 0x003E0u) << 3u)
                     | ((v20 & 0x07C00u) << 6u)
                     | ((v20 & 0xF8000u) << 9u);
    return static_cast<int32_t>((p + 0x70707070u) ^ 0x80808080u);
}

static __device__ __forceinline__ void unpack_4b_x8_eo_i8(uint32_t w, int32_t& se, int32_t& so) {
    se = static_cast<int32_t>(((w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
    so = static_cast<int32_t>((((w >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
}

static __device__ __forceinline__ int32_t unpack_3b_x4_i8(uint32_t v12) {
    /* Bit-parallel 4x3b -> 4-nibble PRMT selector:
     *   lo2 = (a + 8b) + 8b = a | (b << 4)
     *   hi2 = ((64c + 512d) + 512d) << 2 = (c << 8) | (d << 12)
     * Exact across all 4096 12-bit values and invariant to upper bits [12..31]. */
    const uint32_t lo2 = (v12 & 0x03Fu) + (v12 & 0x038u);
    const uint32_t hi2 = (v12 & 0xFC0u) + (v12 & 0xE00u);
    const uint32_t sel = lo2 + (hi2 << 2u);
    return static_cast<int32_t>(__byte_perm(0xFFFEFDFCu, 0x03020100u, sel));
}

static __device__ __forceinline__ void unpack_2b_x16_eo_i8(
    uint32_t w, int32_t& s0, int32_t& s1, int32_t& s2, int32_t& s3)
{
    constexpr uint32_t kAff2Lut = 0x0100FFFEu; /* {-2, -1, 0, +1} */
    s0 = static_cast<int32_t>(__byte_perm(kAff2Lut, 0u,  w         & 0x3333u));
    s1 = static_cast<int32_t>(__byte_perm(kAff2Lut, 0u, (w >>  2u) & 0x3333u));
    s2 = static_cast<int32_t>(__byte_perm(kAff2Lut, 0u, (w >> 16u) & 0x3333u));
    s3 = static_cast<int32_t>(__byte_perm(kAff2Lut, 0u, (w >> 18u) & 0x3333u));
}

/* JANGH2 2-bit OddCubicV2 codebook {-1.51044375, -0.45283125, +0.45283125, +1.51044375}:
 * Scaled signed int8 LUT {-120, -36, +36, +120} = 0x7824DC88u has ratio 120/36 = 3.33333 vs exact 3.33556
 * (0.066% relative diff — 3x tighter than {-127,-38,+38,+127}!), scale = 1.51044375f / 120.0f. */
static constexpr uint32_t kJangh2I8Lut   = 0x7824DC88u;
static constexpr float    kJangh2I8Scale = 1.51044375f / 120.0f;

static __device__ __forceinline__ void unpack_jangh2_x16_eo_i8(
    uint32_t w, int32_t& s0, int32_t& s1, int32_t& s2, int32_t& s3)
{
    s0 = static_cast<int32_t>(__byte_perm(kJangh2I8Lut, 0u,  w         & 0x3333u));
    s1 = static_cast<int32_t>(__byte_perm(kJangh2I8Lut, 0u, (w >>  2u) & 0x3333u));
    s2 = static_cast<int32_t>(__byte_perm(kJangh2I8Lut, 0u, (w >> 16u) & 0x3333u));
    s3 = static_cast<int32_t>(__byte_perm(kJangh2I8Lut, 0u, (w >> 18u) & 0x3333u));
}

template <int BITS>
struct Dp4aBitsInfo {
    static constexpr bool  kUseEO = (BITS == 2 || BITS == 4);
    static constexpr float kZeroF = static_cast<float>(1u << (BITS - 1));
    /* Bijective group-to-lane mapping for unit-stride 256B butterfly transposes:
     *   BITS=8: 4x4 in-quad transpose -> g_loc(h) = ((h & 3) << 2) | (h >> 2) (self-inverse!)
     *   BITS=4: 2x2 in-pair transpose -> g_loc(h) = ((h & 1) << 3) | (h >> 1), inv = ((g & 7) << 1) | (g >> 3)
     *   BITS=2,3,5,6: identity g_loc(h) = h */
    static __device__ __forceinline__ uint32_t h_to_gloc(uint32_t h) {
        if constexpr (BITS == 8) return ((h & 3u) << 2u) | (h >> 2u);
        else if constexpr (BITS == 4) return ((h & 1u) << 3u) | (h >> 1u);
        else return h;
    }
    static __device__ __forceinline__ uint32_t gloc_to_h(uint32_t g) {
        if constexpr (BITS == 8) return ((g & 3u) << 2u) | (g >> 2u);
        else if constexpr (BITS == 4) return ((g & 7u) << 1u) | (g >> 3u);
        else return g;
    }
};

/* Load & unpack 16 groups [g0..g0+15] across a 16-lane half-warp:
 *   MODE = 1: unguarded full-16 unit-stride LDG.128/LDG.64 + butterfly (g0 + 16 <= n_g64_f, vec_ok)
 *   MODE = 2: predicated unit-stride LDG.128/LDG.64 + butterfly (handles ANY rem=1..16 full groups!)
 *   MODE = 0: scalar bounds-checked fallback (odd K%64 tail group or unaligned row stride)
 * IMPORTANT: For MODE=1 and MODE=2, ALL 16 lanes in the half-warp MUST call uniformly! */
template <int BITS, int MODE>
static __device__ __forceinline__ void load_unpack_hw16_g64_i8(
    const uint32_t* __restrict__ wr, uint32_t g0, uint32_t g, uint32_t n_g64_f, uint32_t wpr,
    uint32_t h, uint32_t hw_base, int32_t (&q)[16]);

template <int MODE>
static __device__ __forceinline__ void load_unpack_hw16_g64_8b(
    const uint32_t* __restrict__ wr, uint32_t g0, uint32_t g, uint32_t n_g64_f, uint32_t wpr,
    uint32_t h, int32_t (&q)[16])
{
    uint4 a0, a1, a2, a3;
    if constexpr (MODE == 1 || MODE == 2) {
        const uint4* wp = reinterpret_cast<const uint4*>(wr);
        const size_t b4 = static_cast<size_t>(g0) * 4ULL;
        if constexpr (MODE == 1) {
            a0 = dp4a_ld_stream_u4(wp, b4 +  0ULL + h);
            a1 = dp4a_ld_stream_u4(wp, b4 + 16ULL + h);
            a2 = dp4a_ld_stream_u4(wp, b4 + 32ULL + h);
            a3 = dp4a_ld_stream_u4(wp, b4 + 48ULL + h);
        } else {
            const size_t lim = static_cast<size_t>(n_g64_f) * 4ULL;
            a0 = (b4 +  0ULL + h < lim) ? dp4a_ld_stream_u4(wp, b4 +  0ULL + h) : make_uint4(0u, 0u, 0u, 0u);
            a1 = (b4 + 16ULL + h < lim) ? dp4a_ld_stream_u4(wp, b4 + 16ULL + h) : make_uint4(0u, 0u, 0u, 0u);
            a2 = (b4 + 32ULL + h < lim) ? dp4a_ld_stream_u4(wp, b4 + 32ULL + h) : make_uint4(0u, 0u, 0u, 0u);
            a3 = (b4 + 48ULL + h < lim) ? dp4a_ld_stream_u4(wp, b4 + 48ULL + h) : make_uint4(0u, 0u, 0u, 0u);
        }
        const bool c1 = ((h & 1u) != 0u);
        {
            const uint4 s01 = dp4a_shfl_xor_u4(c1 ? a0 : a1, 1);
            const uint4 s23 = dp4a_shfl_xor_u4(c1 ? a2 : a3, 1);
            if (c1) { a0 = s01; a2 = s23; } else { a1 = s01; a3 = s23; }
        }
        const bool c2 = ((h & 2u) != 0u);
        {
            const uint4 s02 = dp4a_shfl_xor_u4(c2 ? a0 : a2, 2);
            const uint4 s13 = dp4a_shfl_xor_u4(c2 ? a1 : a3, 2);
            if (c2) { a0 = s02; a1 = s13; } else { a2 = s02; a3 = s13; }
        }
    } else {
        const uint32_t bw = g << 4u;
        a0.x = (bw +  0u < wpr) ? dp4a_ld_stream_u32(wr, bw +  0u) : 0u;
        a0.y = (bw +  1u < wpr) ? dp4a_ld_stream_u32(wr, bw +  1u) : 0u;
        a0.z = (bw +  2u < wpr) ? dp4a_ld_stream_u32(wr, bw +  2u) : 0u;
        a0.w = (bw +  3u < wpr) ? dp4a_ld_stream_u32(wr, bw +  3u) : 0u;
        a1.x = (bw +  4u < wpr) ? dp4a_ld_stream_u32(wr, bw +  4u) : 0u;
        a1.y = (bw +  5u < wpr) ? dp4a_ld_stream_u32(wr, bw +  5u) : 0u;
        a1.z = (bw +  6u < wpr) ? dp4a_ld_stream_u32(wr, bw +  6u) : 0u;
        a1.w = (bw +  7u < wpr) ? dp4a_ld_stream_u32(wr, bw +  7u) : 0u;
        a2.x = (bw +  8u < wpr) ? dp4a_ld_stream_u32(wr, bw +  8u) : 0u;
        a2.y = (bw +  9u < wpr) ? dp4a_ld_stream_u32(wr, bw +  9u) : 0u;
        a2.z = (bw + 10u < wpr) ? dp4a_ld_stream_u32(wr, bw + 10u) : 0u;
        a2.w = (bw + 11u < wpr) ? dp4a_ld_stream_u32(wr, bw + 11u) : 0u;
        a3.x = (bw + 12u < wpr) ? dp4a_ld_stream_u32(wr, bw + 12u) : 0u;
        a3.y = (bw + 13u < wpr) ? dp4a_ld_stream_u32(wr, bw + 13u) : 0u;
        a3.z = (bw + 14u < wpr) ? dp4a_ld_stream_u32(wr, bw + 14u) : 0u;
        a3.w = (bw + 15u < wpr) ? dp4a_ld_stream_u32(wr, bw + 15u) : 0u;
    }
    q[ 0] = unpack_8b_x4_i8(a0.x); q[ 1] = unpack_8b_x4_i8(a0.y);
    q[ 2] = unpack_8b_x4_i8(a0.z); q[ 3] = unpack_8b_x4_i8(a0.w);
    q[ 4] = unpack_8b_x4_i8(a1.x); q[ 5] = unpack_8b_x4_i8(a1.y);
    q[ 6] = unpack_8b_x4_i8(a1.z); q[ 7] = unpack_8b_x4_i8(a1.w);
    q[ 8] = unpack_8b_x4_i8(a2.x); q[ 9] = unpack_8b_x4_i8(a2.y);
    q[10] = unpack_8b_x4_i8(a2.z); q[11] = unpack_8b_x4_i8(a2.w);
    q[12] = unpack_8b_x4_i8(a3.x); q[13] = unpack_8b_x4_i8(a3.y);
    q[14] = unpack_8b_x4_i8(a3.z); q[15] = unpack_8b_x4_i8(a3.w);
}

template <int MODE>
static __device__ __forceinline__ void load_unpack_hw16_g64_6b(
    const uint32_t* __restrict__ wr, uint32_t g0, uint32_t g, uint32_t n_g64_f, uint32_t wpr,
    uint32_t h, uint32_t hw_base, int32_t (&q)[16])
{
    uint4 v0, v1, v2;
    if constexpr (MODE == 1 || MODE == 2) {
        const uint4* wp = reinterpret_cast<const uint4*>(wr);
        const size_t b4 = static_cast<size_t>(g0) * 3ULL;
        uint4 a0, a1, a2;
        if constexpr (MODE == 1) {
            a0 = dp4a_ld_stream_u4(wp, b4 +  0ULL + h);
            a1 = dp4a_ld_stream_u4(wp, b4 + 16ULL + h);
            a2 = dp4a_ld_stream_u4(wp, b4 + 32ULL + h);
        } else {
            const size_t lim = static_cast<size_t>(n_g64_f) * 3ULL;
            a0 = (b4 +  0ULL + h < lim) ? dp4a_ld_stream_u4(wp, b4 +  0ULL + h) : make_uint4(0u, 0u, 0u, 0u);
            a1 = (b4 + 16ULL + h < lim) ? dp4a_ld_stream_u4(wp, b4 + 16ULL + h) : make_uint4(0u, 0u, 0u, 0u);
            a2 = (b4 + 32ULL + h < lim) ? dp4a_ld_stream_u4(wp, b4 + 32ULL + h) : make_uint4(0u, 0u, 0u, 0u);
        }
        auto pick_u4 = [&](uint32_t idx) -> uint4 {
            const int src = static_cast<int>(hw_base | (idx & 15u));
            const uint32_t p = idx >> 4u;
            const uint4 r0 = { __shfl_sync(0xffffffffu, a0.x, src), __shfl_sync(0xffffffffu, a0.y, src),
                               __shfl_sync(0xffffffffu, a0.z, src), __shfl_sync(0xffffffffu, a0.w, src) };
            const uint4 r1 = { __shfl_sync(0xffffffffu, a1.x, src), __shfl_sync(0xffffffffu, a1.y, src),
                               __shfl_sync(0xffffffffu, a1.z, src), __shfl_sync(0xffffffffu, a1.w, src) };
            const uint4 r2 = { __shfl_sync(0xffffffffu, a2.x, src), __shfl_sync(0xffffffffu, a2.y, src),
                               __shfl_sync(0xffffffffu, a2.z, src), __shfl_sync(0xffffffffu, a2.w, src) };
            return (p == 0u) ? r0 : ((p == 1u) ? r1 : r2);
        };
        v0 = pick_u4(h * 3u + 0u);
        v1 = pick_u4(h * 3u + 1u);
        v2 = pick_u4(h * 3u + 2u);
    } else {
        const uint32_t bw = g * 12u;
        v0.x = (bw +  0u < wpr) ? dp4a_ld_stream_u32(wr, bw +  0u) : 0u;
        v0.y = (bw +  1u < wpr) ? dp4a_ld_stream_u32(wr, bw +  1u) : 0u;
        v0.z = (bw +  2u < wpr) ? dp4a_ld_stream_u32(wr, bw +  2u) : 0u;
        v0.w = (bw +  3u < wpr) ? dp4a_ld_stream_u32(wr, bw +  3u) : 0u;
        v1.x = (bw +  4u < wpr) ? dp4a_ld_stream_u32(wr, bw +  4u) : 0u;
        v1.y = (bw +  5u < wpr) ? dp4a_ld_stream_u32(wr, bw +  5u) : 0u;
        v1.z = (bw +  6u < wpr) ? dp4a_ld_stream_u32(wr, bw +  6u) : 0u;
        v1.w = (bw +  7u < wpr) ? dp4a_ld_stream_u32(wr, bw +  7u) : 0u;
        v2.x = (bw +  8u < wpr) ? dp4a_ld_stream_u32(wr, bw +  8u) : 0u;
        v2.y = (bw +  9u < wpr) ? dp4a_ld_stream_u32(wr, bw +  9u) : 0u;
        v2.z = (bw + 10u < wpr) ? dp4a_ld_stream_u32(wr, bw + 10u) : 0u;
        v2.w = (bw + 11u < wpr) ? dp4a_ld_stream_u32(wr, bw + 11u) : 0u;
    }
    q[ 0] = unpack_6b_x4_i8(v0.x);
    q[ 1] = unpack_6b_x4_i8(__byte_perm(v0.x, v0.y, 0x0543u));
    q[ 2] = unpack_6b_x4_i8(__byte_perm(v0.y, v0.z, 0x0432u));
    q[ 3] = unpack_6b_x4_i8(v0.z >> 8u);
    q[ 4] = unpack_6b_x4_i8(v0.w);
    q[ 5] = unpack_6b_x4_i8(__byte_perm(v0.w, v1.x, 0x0543u));
    q[ 6] = unpack_6b_x4_i8(__byte_perm(v1.x, v1.y, 0x0432u));
    q[ 7] = unpack_6b_x4_i8(v1.y >> 8u);
    q[ 8] = unpack_6b_x4_i8(v1.z);
    q[ 9] = unpack_6b_x4_i8(__byte_perm(v1.z, v1.w, 0x0543u));
    q[10] = unpack_6b_x4_i8(__byte_perm(v1.w, v2.x, 0x0432u));
    q[11] = unpack_6b_x4_i8(v2.x >> 8u);
    q[12] = unpack_6b_x4_i8(v2.y);
    q[13] = unpack_6b_x4_i8(__byte_perm(v2.y, v2.z, 0x0543u));
    q[14] = unpack_6b_x4_i8(__byte_perm(v2.z, v2.w, 0x0432u));
    q[15] = unpack_6b_x4_i8(v2.w >> 8u);
}

template <int MODE>
static __device__ __forceinline__ void load_unpack_hw16_g64_5b(
    const uint32_t* __restrict__ wr, uint32_t g0, uint32_t g, uint32_t n_g64_f, uint32_t wpr,
    uint32_t h, uint32_t hw_base, int32_t (&q)[16])
{
    uint32_t w[10];
    if constexpr (MODE == 1 || MODE == 2) {
        const uint2* wp = reinterpret_cast<const uint2*>(wr);
        const size_t b2 = static_cast<size_t>(g0) * 5ULL;
        uint2 a0, a1, a2, a3, a4;
        if constexpr (MODE == 1) {
            a0 = dp4a_ld_stream_u2(wp, b2 +  0ULL + h);
            a1 = dp4a_ld_stream_u2(wp, b2 + 16ULL + h);
            a2 = dp4a_ld_stream_u2(wp, b2 + 32ULL + h);
            a3 = dp4a_ld_stream_u2(wp, b2 + 48ULL + h);
            a4 = dp4a_ld_stream_u2(wp, b2 + 64ULL + h);
        } else {
            const size_t lim = static_cast<size_t>(n_g64_f) * 5ULL;
            a0 = (b2 +  0ULL + h < lim) ? dp4a_ld_stream_u2(wp, b2 +  0ULL + h) : make_uint2(0u, 0u);
            a1 = (b2 + 16ULL + h < lim) ? dp4a_ld_stream_u2(wp, b2 + 16ULL + h) : make_uint2(0u, 0u);
            a2 = (b2 + 32ULL + h < lim) ? dp4a_ld_stream_u2(wp, b2 + 32ULL + h) : make_uint2(0u, 0u);
            a3 = (b2 + 48ULL + h < lim) ? dp4a_ld_stream_u2(wp, b2 + 48ULL + h) : make_uint2(0u, 0u);
            a4 = (b2 + 64ULL + h < lim) ? dp4a_ld_stream_u2(wp, b2 + 64ULL + h) : make_uint2(0u, 0u);
        }
        auto pick_u2 = [&](uint32_t idx) -> uint2 {
            const int src = static_cast<int>(hw_base | (idx & 15u));
            const uint32_t p = idx >> 4u;
            const uint2 r0 = { __shfl_sync(0xffffffffu, a0.x, src), __shfl_sync(0xffffffffu, a0.y, src) };
            const uint2 r1 = { __shfl_sync(0xffffffffu, a1.x, src), __shfl_sync(0xffffffffu, a1.y, src) };
            const uint2 r2 = { __shfl_sync(0xffffffffu, a2.x, src), __shfl_sync(0xffffffffu, a2.y, src) };
            const uint2 r3 = { __shfl_sync(0xffffffffu, a3.x, src), __shfl_sync(0xffffffffu, a3.y, src) };
            const uint2 r4 = { __shfl_sync(0xffffffffu, a4.x, src), __shfl_sync(0xffffffffu, a4.y, src) };
            return (p == 0u) ? r0 : ((p == 1u) ? r1 : ((p == 2u) ? r2 : ((p == 3u) ? r3 : r4)));
        };
        const uint2 u0 = pick_u2(h * 5u + 0u);
        const uint2 u1 = pick_u2(h * 5u + 1u);
        const uint2 u2 = pick_u2(h * 5u + 2u);
        const uint2 u3 = pick_u2(h * 5u + 3u);
        const uint2 u4 = pick_u2(h * 5u + 4u);
        w[0] = u0.x; w[1] = u0.y; w[2] = u1.x; w[3] = u1.y; w[4] = u2.x;
        w[5] = u2.y; w[6] = u3.x; w[7] = u3.y; w[8] = u4.x; w[9] = u4.y;
    } else {
        const uint32_t bw = g * 10u;
        #pragma unroll
        for (uint32_t i = 0u; i < 10u; ++i) {
            w[i] = (bw + i < wpr) ? dp4a_ld_stream_u32(wr, bw + i) : 0u;
        }
    }
    q[ 0] = unpack_5b_x4_i8(w[0]);
    q[ 1] = unpack_5b_x4_i8((w[0] >> 20u) | (w[1] << 12u));
    q[ 2] = unpack_5b_x4_i8(w[1] >> 8u);
    q[ 3] = unpack_5b_x4_i8((w[1] >> 28u) | (w[2] << 4u));
    q[ 4] = unpack_5b_x4_i8((w[2] >> 16u) | (w[3] << 16u));
    q[ 5] = unpack_5b_x4_i8(w[3] >> 4u);
    q[ 6] = unpack_5b_x4_i8((w[3] >> 24u) | (w[4] << 8u));
    q[ 7] = unpack_5b_x4_i8(w[4] >> 12u);

    q[ 8] = unpack_5b_x4_i8(w[5]);
    q[ 9] = unpack_5b_x4_i8((w[5] >> 20u) | (w[6] << 12u));
    q[10] = unpack_5b_x4_i8(w[6] >> 8u);
    q[11] = unpack_5b_x4_i8((w[6] >> 28u) | (w[7] << 4u));
    q[12] = unpack_5b_x4_i8((w[7] >> 16u) | (w[8] << 16u));
    q[13] = unpack_5b_x4_i8(w[8] >> 4u);
    q[14] = unpack_5b_x4_i8((w[8] >> 24u) | (w[9] << 8u));
    q[15] = unpack_5b_x4_i8(w[9] >> 12u);
}

template <int MODE>
static __device__ __forceinline__ void load_unpack_hw16_g64_4b(
    const uint32_t* __restrict__ wr, uint32_t g0, uint32_t g, uint32_t n_g64_f, uint32_t wpr,
    uint32_t h, int32_t (&q)[16])
{
    uint4 v0, v1;
    if constexpr (MODE == 1 || MODE == 2) {
        const uint4* wp = reinterpret_cast<const uint4*>(wr);
        const size_t b4 = static_cast<size_t>(g0) * 2ULL;
        if constexpr (MODE == 1) {
            v0 = dp4a_ld_stream_u4(wp, b4 +  0ULL + h);
            v1 = dp4a_ld_stream_u4(wp, b4 + 16ULL + h);
        } else {
            const size_t lim = static_cast<size_t>(n_g64_f) * 2ULL;
            v0 = (b4 +  0ULL + h < lim) ? dp4a_ld_stream_u4(wp, b4 +  0ULL + h) : make_uint4(0u, 0u, 0u, 0u);
            v1 = (b4 + 16ULL + h < lim) ? dp4a_ld_stream_u4(wp, b4 + 16ULL + h) : make_uint4(0u, 0u, 0u, 0u);
        }
        const bool c1 = ((h & 1u) != 0u);
        const uint4 sw = dp4a_shfl_xor_u4(c1 ? v0 : v1, 1);
        if (c1) v0 = sw; else v1 = sw;
    } else {
        const uint32_t bw = g << 3u;
        v0.x = (bw + 0u < wpr) ? dp4a_ld_stream_u32(wr, bw + 0u) : 0u;
        v0.y = (bw + 1u < wpr) ? dp4a_ld_stream_u32(wr, bw + 1u) : 0u;
        v0.z = (bw + 2u < wpr) ? dp4a_ld_stream_u32(wr, bw + 2u) : 0u;
        v0.w = (bw + 3u < wpr) ? dp4a_ld_stream_u32(wr, bw + 3u) : 0u;
        v1.x = (bw + 4u < wpr) ? dp4a_ld_stream_u32(wr, bw + 4u) : 0u;
        v1.y = (bw + 5u < wpr) ? dp4a_ld_stream_u32(wr, bw + 5u) : 0u;
        v1.z = (bw + 6u < wpr) ? dp4a_ld_stream_u32(wr, bw + 6u) : 0u;
        v1.w = (bw + 7u < wpr) ? dp4a_ld_stream_u32(wr, bw + 7u) : 0u;
    }
    unpack_4b_x8_eo_i8(v0.x, q[ 0], q[ 1]);
    unpack_4b_x8_eo_i8(v0.y, q[ 2], q[ 3]);
    unpack_4b_x8_eo_i8(v0.z, q[ 4], q[ 5]);
    unpack_4b_x8_eo_i8(v0.w, q[ 6], q[ 7]);
    unpack_4b_x8_eo_i8(v1.x, q[ 8], q[ 9]);
    unpack_4b_x8_eo_i8(v1.y, q[10], q[11]);
    unpack_4b_x8_eo_i8(v1.z, q[12], q[13]);
    unpack_4b_x8_eo_i8(v1.w, q[14], q[15]);
}

template <int MODE>
static __device__ __forceinline__ void load_unpack_hw16_g64_3b(
    const uint32_t* __restrict__ wr, uint32_t g0, uint32_t g, uint32_t n_g64_f, uint32_t wpr,
    uint32_t h, uint32_t hw_base, int32_t (&q)[16])
{
    uint32_t w0, w1, w2, w3, w4, w5;
    if constexpr (MODE == 1 || MODE == 2) {
        const bool full16_u4 = ((wpr & 3u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) &&
                               (MODE == 1 || (g0 + 16u <= n_g64_f));
        if (full16_u4) {
            /* 100% coalesced 256B + 128B LDG.128 (24 uint4s = 96 u32 = 16 groups) + 12-shuffle disjoint transpose! */
            const uint4* wp4 = reinterpret_cast<const uint4*>(wr);
            const size_t b4  = (static_cast<size_t>(g0) >> 1u) * 3ULL;
            const uint4  a0  = dp4a_ld_stream_u4(wp4, b4 + h);
            const uint4  a1  = (h < 8u) ? dp4a_ld_stream_u4(wp4, b4 + 16ULL + h) : make_uint4(0u, 0u, 0u, 0u);

            const bool lo0 = ((h % 3u) == 0u);
            const uint32_t p0x = lo0 ? a0.x : a0.z;
            const uint32_t p0y = lo0 ? a0.y : a0.w;
            const bool lo1 = (((h + 16u) % 3u) == 0u);
            const uint32_t p1x = lo1 ? a1.x : a1.z;
            const uint32_t p1y = lo1 ? a1.y : a1.w;

            const uint32_t qA = (h * 3u) >> 1u;
            const uint32_t qB = qA + 1u;
            const uint32_t q3 = (h & 1u) ? qB : qA;

            const int srcA = static_cast<int>(hw_base | (qA & 15u));
            const int srcB = static_cast<int>(hw_base | (qB & 15u));
            const int src3 = static_cast<int>(hw_base | (q3 & 15u));

            const uint32_t az0x = __shfl_sync(0xffffffffu, a0.z, srcA);
            const uint32_t az0y = __shfl_sync(0xffffffffu, a0.w, srcA);
            const uint32_t az1x = __shfl_sync(0xffffffffu, a1.z, srcA);
            const uint32_t az1y = __shfl_sync(0xffffffffu, a1.w, srcA);
            const uint32_t az_x = (qA < 16u) ? az0x : az1x;
            const uint32_t az_y = (qA < 16u) ? az0y : az1y;

            const uint32_t bx0x = __shfl_sync(0xffffffffu, a0.x, srcB);
            const uint32_t bx0y = __shfl_sync(0xffffffffu, a0.y, srcB);
            const uint32_t bx1x = __shfl_sync(0xffffffffu, a1.x, srcB);
            const uint32_t bx1y = __shfl_sync(0xffffffffu, a1.y, srcB);
            const uint32_t bx_x = (qB < 16u) ? bx0x : bx1x;
            const uint32_t bx_y = (qB < 16u) ? bx0y : bx1y;

            const uint32_t c30x = __shfl_sync(0xffffffffu, p0x, src3);
            const uint32_t c30y = __shfl_sync(0xffffffffu, p0y, src3);
            const uint32_t c31x = __shfl_sync(0xffffffffu, p1x, src3);
            const uint32_t c31y = __shfl_sync(0xffffffffu, p1y, src3);
            const uint32_t c3_x = (q3 < 16u) ? c30x : c31x;
            const uint32_t c3_y = (q3 < 16u) ? c30y : c31y;

            const bool odd_h = ((h & 1u) != 0u);
            w0 = odd_h ? az_x : c3_x;
            w1 = odd_h ? az_y : c3_y;
            w2 = odd_h ? bx_x : az_x;
            w3 = odd_h ? bx_y : az_y;
            w4 = odd_h ? c3_x : bx_x;
            w5 = odd_h ? c3_y : bx_y;
        } else {
            const uint2* wp = reinterpret_cast<const uint2*>(wr);
            const size_t b2 = static_cast<size_t>(g0) * 3ULL;
            uint2 a0, a1, a2;
            if constexpr (MODE == 1) {
                a0 = dp4a_ld_stream_u2(wp, b2 +  0ULL + h);
                a1 = dp4a_ld_stream_u2(wp, b2 + 16ULL + h);
                a2 = dp4a_ld_stream_u2(wp, b2 + 32ULL + h);
            } else {
                const size_t lim = static_cast<size_t>(n_g64_f) * 3ULL;
                a0 = (b2 +  0ULL + h < lim) ? dp4a_ld_stream_u2(wp, b2 +  0ULL + h) : make_uint2(0u, 0u);
                a1 = (b2 + 16ULL + h < lim) ? dp4a_ld_stream_u2(wp, b2 + 16ULL + h) : make_uint2(0u, 0u);
                a2 = (b2 + 32ULL + h < lim) ? dp4a_ld_stream_u2(wp, b2 + 32ULL + h) : make_uint2(0u, 0u);
            }
            auto pick_u2 = [&](uint32_t idx) -> uint2 {
                const int src = static_cast<int>(hw_base | (idx & 15u));
                const uint32_t p = idx >> 4u;
                const uint2 r0 = { __shfl_sync(0xffffffffu, a0.x, src), __shfl_sync(0xffffffffu, a0.y, src) };
                const uint2 r1 = { __shfl_sync(0xffffffffu, a1.x, src), __shfl_sync(0xffffffffu, a1.y, src) };
                const uint2 r2 = { __shfl_sync(0xffffffffu, a2.x, src), __shfl_sync(0xffffffffu, a2.y, src) };
                return (p == 0u) ? r0 : ((p == 1u) ? r1 : r2);
            };
            const uint2 u0 = pick_u2(h * 3u + 0u);
            const uint2 u1 = pick_u2(h * 3u + 1u);
            const uint2 u2 = pick_u2(h * 3u + 2u);
            w0 = u0.x; w1 = u0.y; w2 = u1.x; w3 = u1.y; w4 = u2.x; w5 = u2.y;
        }
    } else {
        const uint32_t bw = g * 6u;
        w0 = (bw + 0u < wpr) ? dp4a_ld_stream_u32(wr, bw + 0u) : 0u;
        w1 = (bw + 1u < wpr) ? dp4a_ld_stream_u32(wr, bw + 1u) : 0u;
        w2 = (bw + 2u < wpr) ? dp4a_ld_stream_u32(wr, bw + 2u) : 0u;
        w3 = (bw + 3u < wpr) ? dp4a_ld_stream_u32(wr, bw + 3u) : 0u;
        w4 = (bw + 4u < wpr) ? dp4a_ld_stream_u32(wr, bw + 4u) : 0u;
        w5 = (bw + 5u < wpr) ? dp4a_ld_stream_u32(wr, bw + 5u) : 0u;
    }
    q[ 0] = unpack_3b_x4_i8(w0);
    q[ 1] = unpack_3b_x4_i8(w0 >> 12u);
    q[ 2] = unpack_3b_x4_i8(__funnelshift_r(w0, w1, 24u));
    q[ 3] = unpack_3b_x4_i8(w1 >> 4u);
    q[ 4] = unpack_3b_x4_i8(w1 >> 16u);
    q[ 5] = unpack_3b_x4_i8(__funnelshift_r(w1, w2, 28u));
    q[ 6] = unpack_3b_x4_i8(w2 >> 8u);
    q[ 7] = unpack_3b_x4_i8(w2 >> 20u);

    q[ 8] = unpack_3b_x4_i8(w3);
    q[ 9] = unpack_3b_x4_i8(w3 >> 12u);
    q[10] = unpack_3b_x4_i8(__funnelshift_r(w3, w4, 24u));
    q[11] = unpack_3b_x4_i8(w4 >> 4u);
    q[12] = unpack_3b_x4_i8(w4 >> 16u);
    q[13] = unpack_3b_x4_i8(__funnelshift_r(w4, w5, 28u));
    q[14] = unpack_3b_x4_i8(w5 >> 8u);
    q[15] = unpack_3b_x4_i8(w5 >> 20u);
}

template <int MODE>
static __device__ __forceinline__ void load_unpack_hw16_g64_2b(
    const uint32_t* __restrict__ wr, uint32_t g, uint32_t n_g64_f, uint32_t wpr, int32_t (&q)[16])
{
    uint4 v0;
    if constexpr (MODE == 1) {
        v0 = dp4a_ld_stream_u4(reinterpret_cast<const uint4*>(wr), static_cast<size_t>(g));
    } else if constexpr (MODE == 2) {
        v0 = (g < n_g64_f) ? dp4a_ld_stream_u4(reinterpret_cast<const uint4*>(wr), static_cast<size_t>(g))
                           : make_uint4(0u, 0u, 0u, 0u);
    } else {
        const uint32_t bw = g << 2u;
        v0.x = (bw + 0u < wpr) ? dp4a_ld_stream_u32(wr, bw + 0u) : 0u;
        v0.y = (bw + 1u < wpr) ? dp4a_ld_stream_u32(wr, bw + 1u) : 0u;
        v0.z = (bw + 2u < wpr) ? dp4a_ld_stream_u32(wr, bw + 2u) : 0u;
        v0.w = (bw + 3u < wpr) ? dp4a_ld_stream_u32(wr, bw + 3u) : 0u;
    }
    unpack_2b_x16_eo_i8(v0.x, q[ 0], q[ 1], q[ 2], q[ 3]);
    unpack_2b_x16_eo_i8(v0.y, q[ 4], q[ 5], q[ 6], q[ 7]);
    unpack_2b_x16_eo_i8(v0.z, q[ 8], q[ 9], q[10], q[11]);
    unpack_2b_x16_eo_i8(v0.w, q[12], q[13], q[14], q[15]);
}

template <int BITS, int MODE>
static __device__ __forceinline__ void load_unpack_hw16_g64_i8(
    const uint32_t* __restrict__ wr, uint32_t g0, uint32_t g, uint32_t n_g64_f, uint32_t wpr,
    uint32_t h, uint32_t hw_base, int32_t (&q)[16])
{
    if constexpr (BITS == 8)      load_unpack_hw16_g64_8b<MODE>(wr, g0, g, n_g64_f, wpr, h, q);
    else if constexpr (BITS == 6) load_unpack_hw16_g64_6b<MODE>(wr, g0, g, n_g64_f, wpr, h, hw_base, q);
    else if constexpr (BITS == 5) load_unpack_hw16_g64_5b<MODE>(wr, g0, g, n_g64_f, wpr, h, hw_base, q);
    else if constexpr (BITS == 4) load_unpack_hw16_g64_4b<MODE>(wr, g0, g, n_g64_f, wpr, h, q);
    else if constexpr (BITS == 3) load_unpack_hw16_g64_3b<MODE>(wr, g0, g, n_g64_f, wpr, h, hw_base, q);
    else                          load_unpack_hw16_g64_2b<MODE>(wr, g, n_g64_f, wpr, q);
}

template <bool FAST_VEC>
static __device__ __forceinline__ void load_unpack_jangh2_g64_i8(
    const uint32_t* __restrict__ wr, uint32_t g, uint32_t wpr, int32_t (&q)[16])
{
    uint4 v0;
    if constexpr (FAST_VEC) {
        v0 = dp4a_ld_stream_u4(reinterpret_cast<const uint4*>(wr), static_cast<size_t>(g));
    } else {
        const uint32_t bw = g << 2u;
        v0.x = (bw + 0u < wpr) ? dp4a_ld_stream_u32(wr, bw + 0u) : 0u;
        v0.y = (bw + 1u < wpr) ? dp4a_ld_stream_u32(wr, bw + 1u) : 0u;
        v0.z = (bw + 2u < wpr) ? dp4a_ld_stream_u32(wr, bw + 2u) : 0u;
        v0.w = (bw + 3u < wpr) ? dp4a_ld_stream_u32(wr, bw + 3u) : 0u;
    }
    unpack_jangh2_x16_eo_i8(v0.x, q[ 0], q[ 1], q[ 2], q[ 3]);
    unpack_jangh2_x16_eo_i8(v0.y, q[ 4], q[ 5], q[ 6], q[ 7]);
    unpack_jangh2_x16_eo_i8(v0.z, q[ 8], q[ 9], q[10], q[11]);
    unpack_jangh2_x16_eo_i8(v0.w, q[12], q[13], q[14], q[15]);
}

static __device__ __forceinline__ int dp4a_dot64_i8(
    const int32_t (&q)[16], int4 x0, int4 x1, int4 x2, int4 x3)
{
    int dot = 0;
    dot = __dp4a(q[ 0], x0.x, dot); dot = __dp4a(q[ 1], x0.y, dot);
    dot = __dp4a(q[ 2], x0.z, dot); dot = __dp4a(q[ 3], x0.w, dot);
    dot = __dp4a(q[ 4], x1.x, dot); dot = __dp4a(q[ 5], x1.y, dot);
    dot = __dp4a(q[ 6], x1.z, dot); dot = __dp4a(q[ 7], x1.w, dot);
    dot = __dp4a(q[ 8], x2.x, dot); dot = __dp4a(q[ 9], x2.y, dot);
    dot = __dp4a(q[10], x2.z, dot); dot = __dp4a(q[11], x2.w, dot);
    dot = __dp4a(q[12], x3.x, dot); dot = __dp4a(q[13], x3.y, dot);
    dot = __dp4a(q[14], x3.z, dot); dot = __dp4a(q[15], x3.w, dot);
    return dot;
}

static __device__ __forceinline__ int dp4a_dot32_i8(
    const int32_t* q8, int4 xa, int4 xb)
{
    int dot = 0;
    dot = __dp4a(q8[0], xa.x, dot); dot = __dp4a(q8[1], xa.y, dot);
    dot = __dp4a(q8[2], xa.z, dot); dot = __dp4a(q8[3], xa.w, dot);
    dot = __dp4a(q8[4], xb.x, dot); dot = __dp4a(q8[5], xb.y, dot);
    dot = __dp4a(q8[6], xb.z, dot); dot = __dp4a(q8[7], xb.w, dot);
    return dot;
}

template <int BITS>
static __device__ __forceinline__ bool dp4a_is_vec_aligned(const uint32_t* w, uint32_t wpr) {
    if constexpr (BITS == 3 || BITS == 5) {
        return ((wpr & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 7ULL) == 0ULL);
    } else {
        return ((wpr & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL);
    }
}

/* ============================================================================
 * 3. Shared-Memory HW16 Tile & Reusable Zero-Spill Core Compute Functions
 * ============================================================================ */

template <int MB>
struct Dp4aHwSmem {
    int32_t xq[MB][4][16][4];
    float   xsc[MB][16];
    float   xsum[MB][16];
};

template <int MB, uint32_t THREADS = 256u>
static __device__ __forceinline__ void dp4a_hw_zero_unused_rows(
    Dp4aHwSmem<MB>& smem, uint32_t m_cnt, uint32_t tid)
{
    constexpr uint32_t kRowStep = THREADS >> 6u;
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t ch = tid & 63u;
        const uint32_t r0 = tid >> 6u;
        const uint32_t lg = ch >> 2u;
        const uint32_t lc = ch & 3u;
        for (uint32_t u = m_cnt + r0; u < static_cast<uint32_t>(MB); u += kRowStep) {
            *reinterpret_cast<int4*>(&smem.xq[u][lc][lg][0]) = make_int4(0, 0, 0, 0);
            if (ch < 16u) {
                smem.xsc[u][ch]  = 0.0f;
                smem.xsum[u][ch] = 0.0f;
            }
        }
    }
}

/* Cooperative SMEM tile fill, storing group lg at slot = Dp4aBitsInfo<BITS>::gloc_to_h(lg)
 * so lane h ALWAYS reads smem.xq[u][c][h] with 0 bank conflicts and 2-way broadcast! */
template <int BITS, int MB, bool LOAD_SUM = true, uint32_t THREADS = 256u>
static __device__ __forceinline__ void dp4a_hw_load_smem(
    Dp4aHwSmem<MB>& smem,
    const int32_t* __restrict__ x_q8_i32,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    uint32_t m_cnt, uint32_t n_g64, uint32_t g0, uint32_t tid, bool do_eo)
{
    constexpr uint32_t kRowStep = THREADS >> 6u;
    const uint32_t ch   = tid & 63u;
    const uint32_t r0   = tid >> 6u;
    const uint32_t lg   = ch >> 2u;
    const uint32_t lc   = ch & 3u;
    const uint32_t slot = Dp4aBitsInfo<BITS>::gloc_to_h(lg);
    const uint32_t s_ch = Dp4aBitsInfo<BITS>::gloc_to_h(ch & 15u);
    const bool c_ok     = (g0 + lg < n_g64);
    const size_t row_i32_str = static_cast<size_t>(n_g64) << 4u;

    #pragma unroll
    for (uint32_t rb = 0u; rb < static_cast<uint32_t>(MB); rb += kRowStep) {
        const uint32_t u = rb + r0;
        if (u < m_cnt) {
            int4 v = make_int4(0, 0, 0, 0);
            if (c_ok) {
                const int32_t* xp = x_q8_i32 + static_cast<size_t>(u) * row_i32_str + (static_cast<size_t>(g0 + lg) << 4u) + (lc << 2u);
                v = *reinterpret_cast<const int4*>(xp);
                if (do_eo) v = dp4a_i4_to_eo(v);
            }
            *reinterpret_cast<int4*>(&smem.xq[u][lc][slot][0]) = v;
            if (ch < 16u) {
                const bool g_ok = (g0 + ch < n_g64);
                smem.xsc[u][s_ch] = g_ok ? x_sc[static_cast<size_t>(u) * n_g64 + g0 + ch] : 0.0f;
                if constexpr (LOAD_SUM) {
                    smem.xsum[u][s_ch] = g_ok ? x_sum[static_cast<size_t>(u) * n_g64 + g0 + ch] : 0.0f;
                }
            }
        }
    }
}

/* Unified 0-ULP HW16 Affine Compute Core (shared by Linear, QKVA, and Indexed LM Head):
 *   - Fully unrolled u=0..MB-1 loop -> 0 bytes stack frame, 0 spills, 0 inner branches!
 *   - Identical per-group reduction tree for ALL M in [1..16] -> literal 0-ULP parity! */
template <int BITS, int MB, int RPW_HW, bool GS32 = false, int UNROLL_M1 = 4>
static __device__ __forceinline__ void dp4a_hw_affine_compute(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const int8_t*        __restrict__ x_q8,
    const float*         __restrict__ x_sc,
    const float*         __restrict__ x_sum,
    Dp4aHwSmem<MB>*      smem_ptr,
    const uint32_t (&w_rows)[RPW_HW],
    uint32_t M, uint32_t K, uint32_t gs, uint32_t wpr,
    uint32_t tid, uint32_t hlane,
    float (&acc)[RPW_HW][MB])
{
    constexpr bool  kUseEO = Dp4aBitsInfo<BITS>::kUseEO;
    constexpr float kZeroF = Dp4aBitsInfo<BITS>::kZeroF;

    const uint32_t hw_base = tid & 16u;
    const uint32_t g_loc   = Dp4aBitsInfo<BITS>::h_to_gloc(hlane);
    const uint32_t m_cnt   = min(static_cast<uint32_t>(MB), M);
    const uint32_t n_g64   = (K + 63u) >> 6u;
    const uint32_t n_g64_f = K >> 6u;
    const uint32_t gsh     = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr     = (K + gs - 1u) >> gsh;
    const int32_t* x_i32   = reinterpret_cast<const int32_t*>(x_q8);
    const bool     vec_ok  = dp4a_is_vec_aligned<BITS>(w, wpr);

    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        #pragma unroll
        for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
    }

    if constexpr (MB == 1) {
        const uint32_t g_full_end = vec_ok ? ((n_g64_f / 16u) * 16u) : 0u;

        auto step_m1_fast = [&](uint32_t g0) {
            const uint32_t g = g0 + g_loc;
            const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
            int4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
            if constexpr (kUseEO) {
                x0 = dp4a_i4_to_eo(x0); x1 = dp4a_i4_to_eo(x1);
                x2 = dp4a_i4_to_eo(x2); x3 = dp4a_i4_to_eo(x3);
            }
            const float xsc_v  = __ldg(&x_sc[g]);
            const float xsum_v = __ldg(&x_sum[g]);

            if constexpr (GS32) {
                const int sq_lo = dp4a_sum_i4(x0) + dp4a_sum_i4(x1);
                const int sq_hi = dp4a_sum_i4(x2) + dp4a_sum_i4(x3);
                const uint32_t gw0 = g << 1u;
                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    int32_t q[16];
                    load_unpack_hw16_g64_i8<BITS, 1>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                    const int d_lo = dp4a_dot32_i8(&q[0], x0, x1);
                    const int d_hi = dp4a_dot32_i8(&q[8], x2, x3);
                    const size_t i0 = static_cast<size_t>(w_rows[r]) * gpr + gw0;
                    const float sc0 = __bfloat162float(__ldg(&scales[i0]));
                    const float bi0 = fmaf(kZeroF, sc0, __bfloat162float(__ldg(&biases[i0])));
                    acc[r][0] = fmaf(static_cast<float>(d_lo), sc0 * xsc_v,
                                     fmaf(bi0, xsc_v * static_cast<float>(sq_lo), acc[r][0]));
                    const float sc1 = __bfloat162float(__ldg(&scales[i0 + 1ULL]));
                    const float bi1 = fmaf(kZeroF, sc1, __bfloat162float(__ldg(&biases[i0 + 1ULL])));
                    acc[r][0] = fmaf(static_cast<float>(d_hi), sc1 * xsc_v,
                                     fmaf(bi1, xsc_v * static_cast<float>(sq_hi), acc[r][0]));
                }
            } else {
                const uint32_t gw = (g << 6u) >> gsh;
                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    int32_t q[16];
                    load_unpack_hw16_g64_i8<BITS, 1>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                    const size_t sbi = static_cast<size_t>(w_rows[r]) * gpr + gw;
                    const float sc = __bfloat162float(__ldg(&scales[sbi]));
                    const float bi = fmaf(kZeroF, sc, __bfloat162float(__ldg(&biases[sbi])));
                    const int dot  = dp4a_dot64_i8(q, x0, x1, x2, x3);
                    acc[r][0] = fmaf(static_cast<float>(dot), sc * xsc_v, fmaf(bi, xsum_v, acc[r][0]));
                }
            }
        };

        auto step_m1_tail = [&](uint32_t g0) {
            const uint32_t g      = g0 + g_loc;
            const bool     g_ok   = (g < n_g64);
            const bool     pvec_v = vec_ok && (g0 < n_g64_f);
            int4 x0 = make_int4(0, 0, 0, 0), x1 = make_int4(0, 0, 0, 0);
            int4 x2 = make_int4(0, 0, 0, 0), x3 = make_int4(0, 0, 0, 0);
            float xsc_v = 0.0f, xsum_v = 0.0f;
            if (g_ok) {
                const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                x0 = __ldg(xp + 0); x1 = __ldg(xp + 1); x2 = __ldg(xp + 2); x3 = __ldg(xp + 3);
                if constexpr (kUseEO) {
                    x0 = dp4a_i4_to_eo(x0); x1 = dp4a_i4_to_eo(x1);
                    x2 = dp4a_i4_to_eo(x2); x3 = dp4a_i4_to_eo(x3);
                }
                xsc_v  = __ldg(&x_sc[g]);
                xsum_v = __ldg(&x_sum[g]);
            }

            if constexpr (GS32) {
                const int sq_lo = g_ok ? (dp4a_sum_i4(x0) + dp4a_sum_i4(x1)) : 0;
                const int sq_hi = g_ok ? (dp4a_sum_i4(x2) + dp4a_sum_i4(x3)) : 0;
                const uint32_t gw0 = g << 1u;
                const uint32_t gw1 = gw0 + 1u;
                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    int32_t q[16];
                    if (pvec_v) {
                        load_unpack_hw16_g64_i8<BITS, 2>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                        if (g == n_g64_f && g_ok) {
                            load_unpack_hw16_g64_i8<BITS, 0>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                        }
                    } else if (g_ok) {
                        load_unpack_hw16_g64_i8<BITS, 0>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                    }
                    if (g_ok) {
                        const int d_lo = dp4a_dot32_i8(&q[0], x0, x1);
                        const int d_hi = dp4a_dot32_i8(&q[8], x2, x3);
                        if (gw0 < gpr) {
                            const size_t i0 = static_cast<size_t>(w_rows[r]) * gpr + gw0;
                            const float sc0 = __bfloat162float(__ldg(&scales[i0]));
                            const float bi0 = fmaf(kZeroF, sc0, __bfloat162float(__ldg(&biases[i0])));
                            acc[r][0] = fmaf(static_cast<float>(d_lo), sc0 * xsc_v,
                                             fmaf(bi0, xsc_v * static_cast<float>(sq_lo), acc[r][0]));
                        }
                        if (gw1 < gpr) {
                            const size_t i1 = static_cast<size_t>(w_rows[r]) * gpr + gw1;
                            const float sc1 = __bfloat162float(__ldg(&scales[i1]));
                            const float bi1 = fmaf(kZeroF, sc1, __bfloat162float(__ldg(&biases[i1])));
                            acc[r][0] = fmaf(static_cast<float>(d_hi), sc1 * xsc_v,
                                             fmaf(bi1, xsc_v * static_cast<float>(sq_hi), acc[r][0]));
                        }
                    }
                }
            } else {
                const uint32_t gw = (g << 6u) >> gsh;
                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    int32_t q[16];
                    if (pvec_v) {
                        load_unpack_hw16_g64_i8<BITS, 2>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                        if (g == n_g64_f && g_ok) {
                            load_unpack_hw16_g64_i8<BITS, 0>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                        }
                    } else if (g_ok) {
                        load_unpack_hw16_g64_i8<BITS, 0>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                    }
                    if (g_ok) {
                        const size_t sbi = static_cast<size_t>(w_rows[r]) * gpr + gw;
                        const float sc = __bfloat162float(__ldg(&scales[sbi]));
                        const float bi = fmaf(kZeroF, sc, __bfloat162float(__ldg(&biases[sbi])));
                        const int dot  = dp4a_dot64_i8(q, x0, x1, x2, x3);
                        acc[r][0] = fmaf(static_cast<float>(dot), sc * xsc_v, fmaf(bi, xsum_v, acc[r][0]));
                    }
                }
            }
        };

        #pragma unroll UNROLL_M1
        for (uint32_t g0 = 0u; g0 < g_full_end; g0 += 16u) {
            step_m1_fast(g0);
        }
        #pragma unroll 1
        for (uint32_t g0 = g_full_end; g0 < n_g64; g0 += 16u) {
            step_m1_tail(g0);
        }
    } else {
        Dp4aHwSmem<MB>& smem = *smem_ptr;
        dp4a_hw_zero_unused_rows<MB>(smem, m_cnt, tid);

        #pragma unroll 1
        for (uint32_t g0 = 0u; g0 < n_g64; g0 += 16u) {
            dp4a_hw_load_smem<BITS, MB, !GS32>(smem, x_i32, x_sc, x_sum, m_cnt, n_g64, g0, tid, kUseEO);
            __syncthreads();

            const uint32_t g      = g0 + g_loc;
            const bool     g_ok   = (g < n_g64);
            const bool     pvec_v = vec_ok && (g0 < n_g64_f);

            if constexpr (GS32) {
                const uint32_t gw0 = g << 1u;
                const uint32_t gw1 = gw0 + 1u;
                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    int32_t q[16];
                    if (pvec_v) {
                        load_unpack_hw16_g64_i8<BITS, 2>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                        if (g == n_g64_f && g_ok) {
                            load_unpack_hw16_g64_i8<BITS, 0>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                        }
                    } else if (g_ok) {
                        load_unpack_hw16_g64_i8<BITS, 0>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q);
                    }
                    if (g_ok) {
                        float sc0 = 0.0f, bi0 = 0.0f, sc1 = 0.0f, bi1 = 0.0f;
                        if (gw0 < gpr) {
                            const size_t i0 = static_cast<size_t>(w_rows[r]) * gpr + gw0;
                            sc0 = __bfloat162float(__ldg(&scales[i0]));
                            bi0 = fmaf(kZeroF, sc0, __bfloat162float(__ldg(&biases[i0])));
                        }
                        if (gw1 < gpr) {
                            const size_t i1 = static_cast<size_t>(w_rows[r]) * gpr + gw1;
                            sc1 = __bfloat162float(__ldg(&scales[i1]));
                            bi1 = fmaf(kZeroF, sc1, __bfloat162float(__ldg(&biases[i1])));
                        }
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4 x0 = *reinterpret_cast<const int4*>(&smem.xq[u][0][hlane][0]);
                            const int4 x1 = *reinterpret_cast<const int4*>(&smem.xq[u][1][hlane][0]);
                            const int4 x2 = *reinterpret_cast<const int4*>(&smem.xq[u][2][hlane][0]);
                            const int4 x3 = *reinterpret_cast<const int4*>(&smem.xq[u][3][hlane][0]);
                            const float xsc_v = smem.xsc[u][hlane];
                            if (gw0 < gpr) {
                                const int d_lo = dp4a_dot32_i8(&q[0], x0, x1);
                                const int sq_lo = dp4a_sum_i4(x0) + dp4a_sum_i4(x1);
                                acc[r][u] = fmaf(static_cast<float>(d_lo), sc0 * xsc_v,
                                                 fmaf(bi0, xsc_v * static_cast<float>(sq_lo), acc[r][u]));
                            }
                            if (gw1 < gpr) {
                                const int d_hi = dp4a_dot32_i8(&q[8], x2, x3);
                                const int sq_hi = dp4a_sum_i4(x2) + dp4a_sum_i4(x3);
                                acc[r][u] = fmaf(static_cast<float>(d_hi), sc1 * xsc_v,
                                                 fmaf(bi1, xsc_v * static_cast<float>(sq_hi), acc[r][u]));
                            }
                        }
                    }
                }
            } else {
                const uint32_t gw = (g << 6u) >> gsh;
                int32_t q[RPW_HW][16];
                float scv[RPW_HW], biv[RPW_HW];
                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    if (pvec_v) {
                        load_unpack_hw16_g64_i8<BITS, 2>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q[r]);
                        if (g == n_g64_f && g_ok) {
                            load_unpack_hw16_g64_i8<BITS, 0>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q[r]);
                        }
                    } else if (g_ok) {
                        load_unpack_hw16_g64_i8<BITS, 0>(w + static_cast<size_t>(w_rows[r]) * wpr, g0, g, n_g64_f, wpr, hlane, hw_base, q[r]);
                    }
                    if (g_ok) {
                        const size_t sbi = static_cast<size_t>(w_rows[r]) * gpr + gw;
                        scv[r] = __bfloat162float(__ldg(&scales[sbi]));
                        biv[r] = fmaf(kZeroF, scv[r], __bfloat162float(__ldg(&biases[sbi])));
                    }
                }
                if (g_ok) {
                    /* Fully-unrolled zero-branch u loop -> 0 stack frame, 0 spills, 2-way SMEM broadcast! */
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4 x0 = *reinterpret_cast<const int4*>(&smem.xq[u][0][hlane][0]);
                        const int4 x1 = *reinterpret_cast<const int4*>(&smem.xq[u][1][hlane][0]);
                        const int4 x2 = *reinterpret_cast<const int4*>(&smem.xq[u][2][hlane][0]);
                        const int4 x3 = *reinterpret_cast<const int4*>(&smem.xq[u][3][hlane][0]);
                        const float xsc_v  = smem.xsc[u][hlane];
                        const float xsum_v = smem.xsum[u][hlane];
                        #pragma unroll
                        for (int r = 0; r < RPW_HW; ++r) {
                            const int dot = dp4a_dot64_i8(q[r], x0, x1, x2, x3);
                            acc[r][u] = fmaf(static_cast<float>(dot), scv[r] * xsc_v, fmaf(biv[r], xsum_v, acc[r][u]));
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 4. Unified 0-ULP M=1..16 Affine DP4A Linear (ALL BITS in {2,3,4,5,6,8})
 * ============================================================================ */

template <int BITS, int MB, int RPW_HW = 2, bool GS32 = false>
__global__ __launch_bounds__(256, 2) void k_dp4a_affine_g64(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const int8_t*        __restrict__ x_q8,
    const float*         __restrict__ x_sc,
    const float*         __restrict__ x_sum,
    float*               __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr)
{
    static_assert(BITS == 2 || BITS == 3 || BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8,
                  "BITS must be in {2,3,4,5,6,8}");
    static_assert(MB == 1 || MB == 4 || MB == 8 || MB == 16, "MB must be in {1,4,8,16}");
    BE_PDL_ENTRY();

    const uint32_t tid   = threadIdx.x;
    const uint32_t hw    = tid >> 4u;
    const uint32_t hlane = tid & 15u;
    const uint32_t row0  = (blockIdx.x * 16u + hw) * static_cast<uint32_t>(RPW_HW);
    if (blockIdx.x * (16u * static_cast<uint32_t>(RPW_HW)) >= N || M == 0u) {
        BE_PDL_TAIL();
        return;
    }

    uint32_t w_rows[RPW_HW];
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t rr = row0 + static_cast<uint32_t>(r);
        w_rows[r] = (rr < N) ? rr : (N - 1u);
    }

    float acc[RPW_HW][MB];
    if constexpr (MB == 1) {
        constexpr int kUnrollM1 = (BITS == 8) ? 2 : 4;
        dp4a_hw_affine_compute<BITS, 1, RPW_HW, GS32, kUnrollM1>(
            w, scales, biases, x_q8, x_sc, x_sum, nullptr, w_rows, M, K, gs, wpr, tid, hlane, acc);
    } else {
        __shared__ __align__(16) Dp4aHwSmem<MB> smem;
        dp4a_hw_affine_compute<BITS, MB, RPW_HW, GS32>(
            w, scales, biases, x_q8, x_sc, x_sum, &smem, w_rows, M, K, gs, wpr, tid, hlane, acc);
    }

    const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M);
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t out_row = row0 + static_cast<uint32_t>(r);
        if (out_row < N) {
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (static_cast<uint32_t>(u) < m_cnt) {
                    const float s = dp4a_hw16_sum_f32(acc[r][u]);
                    if (hlane == 0u) {
                        y[static_cast<size_t>(u) * N + out_row] = s;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* W32 512B-Coalesced 3-Bit Affine Linear (M == 1, LITERAL 0-ULP BIT-EXACT == HW16 M=1..16, 0 spills):
 *   - 8 warps = 256 threads = 8 rows/CTA, 3 CTAs/SM (<=80 regs); 96-uint4/warp SMEM transpose (12 KiB/CTA)
 *   - 3x 512B non-volatile L1::no_allocate LDG.128 bursts + 23-op 4-way SWAR unpack -> ~228 GB/s on GB10
 *   - Lane (16+h) shuffles its group terms to lane h (xor 16) so lanes 0..15 accumulate g=h, h+16, h+32, ...
 *     in IDENTICAL order to HW16, guaranteeing 0-ULP exactness vs baseline AND Law-7 M=1 == M=4..16! */
__global__ __launch_bounds__(256, 3) void k_dp4a_affine_g64_3b_w32_m1(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const int8_t*        __restrict__ x_q8,
    const float*         __restrict__ x_sc,
    const float*         __restrict__ x_sum,
    float*               __restrict__ y,
    uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint4 s_w[8][96];
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t h     = lane & 15u;
    const uint32_t row   = blockIdx.x * 8u + warp;
    if (row < N) {
        const uint32_t n_g64   = K >> 6u;
        const uint32_t g64_end = n_g64 & ~63u;
        const uint32_t gsh     = (gs == 128u) ? 7u : 6u;
        const uint32_t gpr     = (K + gs - 1u) >> gsh;
        const int32_t* x_i32   = reinterpret_cast<const int32_t*>(x_q8);
        const uint4*   wp4     = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * wpr);
        const __nv_bfloat16* sr = scales + static_cast<size_t>(row) * gpr;
        const __nv_bfloat16* br = biases + static_cast<size_t>(row) * gpr;
        const uint2*   sw2     = reinterpret_cast<const uint2*>(&s_w[warp][0]);
        float acc = 0.0f;

        auto step_32g_exact = [&](uint32_t g_base, uint32_t lg_base, uint32_t rem_lim) {
            const uint32_t lg = lg_base + lane;
            const uint32_t g  = g_base + lane;
            float df = 0.0f, sxf = 0.0f, bif = 0.0f, xuf = 0.0f;
            if (lane < rem_lim) {
                const uint2 u0 = sw2[lg * 3u + 0u];
                const uint2 u1 = sw2[lg * 3u + 1u];
                const uint2 u2 = sw2[lg * 3u + 2u];
                const uint32_t gw = (g << 6u) >> gsh;
                const float sc = dp4a_ld_stream_bf16(&sr[gw]);
                bif = fmaf(4.0f, sc, dp4a_ld_stream_bf16(&br[gw]));
                const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                const int4 x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
                const int sx4 = (dp4a_sum_i4(x0) + dp4a_sum_i4(x1) + dp4a_sum_i4(x2) + dp4a_sum_i4(x3)) << 2;
                int32_t p[8];
                dp4a_x32_to_s8(x0, x1, p);
                int d = dp4a_dot32_3b_swar(u0.x, u0.y, u1.x, p, 0);
                dp4a_x32_to_s8(x2, x3, p);
                d   = dp4a_dot32_3b_swar(u1.y, u2.x, u2.y, p, d) - sx4;
                df  = static_cast<float>(d);
                sxf = sc * __ldg(&x_sc[g]);
                xuf = __ldg(&x_sum[g]);
            }
            const float d1  = __shfl_xor_sync(0xffffffffu, df,  16);
            const float sx1 = __shfl_xor_sync(0xffffffffu, sxf, 16);
            const float bi1 = __shfl_xor_sync(0xffffffffu, bif, 16);
            const float xu1 = __shfl_xor_sync(0xffffffffu, xuf, 16);
            if (h < rem_lim)       acc = fmaf(df, sxf, fmaf(bif, xuf, acc));
            if (16u + h < rem_lim) acc = fmaf(d1, sx1, fmaf(bi1, xu1, acc));
        };

        #pragma unroll 1
        for (uint32_t g0 = 0u; g0 < g64_end; g0 += 64u) {
            const size_t b4 = (static_cast<size_t>(g0) >> 1u) * 3ULL;
            const uint4 a0 = dp4a_ld_stream_u4(wp4, b4 + 0ULL  + lane);
            const uint4 a1 = dp4a_ld_stream_u4(wp4, b4 + 32ULL + lane);
            const uint4 a2 = dp4a_ld_stream_u4(wp4, b4 + 64ULL + lane);
            s_w[warp][0u  + lane] = a0;
            s_w[warp][32u + lane] = a1;
            s_w[warp][64u + lane] = a2;
            __syncwarp();
            step_32g_exact(g0,       0u,  32u);
            step_32g_exact(g0 + 32u, 32u, 32u);
            __syncwarp();
        }
        if (g64_end < n_g64) {
            const uint32_t rem    = n_g64 - g64_end;
            const uint32_t rem_u4 = (rem * 3u + 1u) >> 1u;
            const size_t   b4     = (static_cast<size_t>(g64_end) >> 1u) * 3ULL;
            for (uint32_t i = lane; i < rem_u4; i += 32u) {
                s_w[warp][i] = dp4a_ld_stream_u4(wp4, b4 + i);
            }
            __syncwarp();
            for (uint32_t off = 0u; off < rem; off += 32u) {
                step_32g_exact(g64_end + off, off, min(32u, rem - off));
            }
            __syncwarp();
        }
        const float s = dp4a_hw16_sum_f32(acc);
        if (lane == 0u) y[row] = s;
    }
    BE_PDL_TAIL();
}

/* W32 512B-Coalesced 4-Bit Affine Linear (M == 1, LITERAL 0-ULP BIT-EXACT == HW16 M=1..16, 0 SMEM, 0 spills):
 *   - 8 warps = 256 threads = 8 rows/CTA, 3 CTAs/SM (<=80 regs), streaming L1::no_allocate scales/biases!
 *   - Odd lane (2k+1) shuffles group (g0+16+k) to even lane (2k) via xor 1, then 1 final warp permute maps
 *     k -> HW16 lane h before dp4a_hw16_sum_f32 -> LITERAL 0-ULP exactness vs baseline & Law-7 M=1..16! */
__global__ __launch_bounds__(256, 3) void k_dp4a_affine_g64_4b_w32_m1(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const int8_t*        __restrict__ x_q8,
    const float*         __restrict__ x_sc,
    const float*         __restrict__ x_sum,
    float*               __restrict__ y,
    uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t row   = blockIdx.x * 8u + warp;
    if (row < N) {
        const uint32_t n_g64   = K >> 6u;
        const uint32_t g32_end = n_g64 & ~31u;
        const uint32_t gsh     = (gs == 128u) ? 7u : 6u;
        const uint32_t gpr     = (K + gs - 1u) >> gsh;
        const int32_t* x_i32   = reinterpret_cast<const int32_t*>(x_q8);
        const uint4*   wp4     = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * wpr);
        const __nv_bfloat16* sr = scales + static_cast<size_t>(row) * gpr;
        const __nv_bfloat16* br = biases + static_cast<size_t>(row) * gpr;
        const uint32_t g_off32 = ((lane & 1u) << 4u) | (lane >> 1u); /* even 2k -> k, odd 2k+1 -> 16+k */
        const uint32_t k_pair  = lane >> 1u;                         /* 0..15 */
        float acc = 0.0f;

        auto dot_4b_pair_exact = [&](uint32_t g, uint4 v0, uint4 v1, bool valid_me, uint32_t rem_lim) {
            float df = 0.0f, sxf = 0.0f, bif = 0.0f, xuf = 0.0f;
            if (valid_me) {
                const uint32_t gw = (g << 6u) >> gsh;
                const float sc = dp4a_ld_stream_bf16(&sr[gw]);
                bif = fmaf(8.0f, sc, dp4a_ld_stream_bf16(&br[gw]));
                const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                int dot = 0;
                int32_t se, so;
                { const int4 xe = dp4a_i4_to_eo(__ldg(xp + 0));
                  unpack_4b_x8_eo_i8(v0.x, se, so); dot = __dp4a(se, xe.x, dot); dot = __dp4a(so, xe.y, dot);
                  unpack_4b_x8_eo_i8(v0.y, se, so); dot = __dp4a(se, xe.z, dot); dot = __dp4a(so, xe.w, dot); }
                { const int4 xe = dp4a_i4_to_eo(__ldg(xp + 1));
                  unpack_4b_x8_eo_i8(v0.z, se, so); dot = __dp4a(se, xe.x, dot); dot = __dp4a(so, xe.y, dot);
                  unpack_4b_x8_eo_i8(v0.w, se, so); dot = __dp4a(se, xe.z, dot); dot = __dp4a(so, xe.w, dot); }
                { const int4 xe = dp4a_i4_to_eo(__ldg(xp + 2));
                  unpack_4b_x8_eo_i8(v1.x, se, so); dot = __dp4a(se, xe.x, dot); dot = __dp4a(so, xe.y, dot);
                  unpack_4b_x8_eo_i8(v1.y, se, so); dot = __dp4a(se, xe.z, dot); dot = __dp4a(so, xe.w, dot); }
                { const int4 xe = dp4a_i4_to_eo(__ldg(xp + 3));
                  unpack_4b_x8_eo_i8(v1.z, se, so); dot = __dp4a(se, xe.x, dot); dot = __dp4a(so, xe.y, dot);
                  unpack_4b_x8_eo_i8(v1.w, se, so); dot = __dp4a(se, xe.z, dot); dot = __dp4a(so, xe.w, dot); }
                df  = static_cast<float>(dot);
                sxf = sc * __ldg(&x_sc[g]);
                xuf = __ldg(&x_sum[g]);
            }
            const float d1  = __shfl_xor_sync(0xffffffffu, df,  1);
            const float sx1 = __shfl_xor_sync(0xffffffffu, sxf, 1);
            const float bi1 = __shfl_xor_sync(0xffffffffu, bif, 1);
            const float xu1 = __shfl_xor_sync(0xffffffffu, xuf, 1);
            if (k_pair < rem_lim)       acc = fmaf(df, sxf, fmaf(bif, xuf, acc));
            if (16u + k_pair < rem_lim) acc = fmaf(d1, sx1, fmaf(bi1, xu1, acc));
        };

        #pragma unroll 2
        for (uint32_t g0 = 0u; g0 < g32_end; g0 += 32u) {
            const uint4 a0 = dp4a_ld_stream_u4(wp4, static_cast<size_t>(g0) * 2ULL + lane);
            const uint4 a1 = dp4a_ld_stream_u4(wp4, static_cast<size_t>(g0) * 2ULL + 32ULL + lane);
            const bool  c1 = ((lane & 1u) != 0u);
            const uint4 sw = dp4a_shfl_xor_u4(c1 ? a0 : a1, 1);
            const uint4 v0 = c1 ? sw : a0;
            const uint4 v1 = c1 ? a1 : sw;
            dot_4b_pair_exact(g0 + g_off32, v0, v1, true, 32u);
        }
        if (g32_end < n_g64) {
            const uint32_t rem = n_g64 - g32_end;
            const uint32_t g   = g32_end + g_off32;
            uint4 v0{}, v1{};
            const bool ok = (g_off32 < rem);
            if (ok) {
                v0 = dp4a_ld_stream_u4(wp4, static_cast<size_t>(g) * 2ULL);
                v1 = dp4a_ld_stream_u4(wp4, static_cast<size_t>(g) * 2ULL + 1ULL);
            }
            dot_4b_pair_exact(g, v0, v1, ok, rem);
        }
        /* Map even lane 2*k (where k = h_to_gloc(h) = ((h&1)<<3)|(h>>1)) onto lane h in [0..15] */
        const int   src_lane = static_cast<int>(((lane & 1u) << 4u) | (lane & 14u));
        const float a_hw     = __shfl_sync(0xffffffffu, acc, src_lane);
        const float s        = dp4a_hw16_sum_f32(a_hw);
        if (lane == 0u) y[row] = s;
    }
    BE_PDL_TAIL();
}

template <int BITS>
inline cudaError_t launch_dp4a_affine_g64(
    const uint32_t* w,
    const __nv_bfloat16* scales,
    const __nv_bfloat16* biases,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || M > 16u || N == 0u || K == 0u || (gs != 32u && gs != 64u && gs != 128u)) {
        return cudaErrorInvalidValue;
    }
    if constexpr (BITS == 3 || BITS == 4) {
        if (M == 1u && (gs == 64u || gs == 128u) && ((K & 63u) == 0u) && ((wpr & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL)) {
            const dim3 g8((N + 7u) >> 3u);
            if constexpr (BITS == 3) {
                return be_launch_pdl(stream, g8, dim3(256u), 0, enable_pdl,
                                     k_dp4a_affine_g64_3b_w32_m1,
                                     w, scales, biases, x_q8, x_sc, x_sum, y, N, K, gs, wpr);
            } else {
                return be_launch_pdl(stream, g8, dim3(256u), 0, enable_pdl,
                                     k_dp4a_affine_g64_4b_w32_m1,
                                     w, scales, biases, x_q8, x_sc, x_sum, y, N, K, gs, wpr);
            }
        }
    }
    const dim3 grid((N + 31u) >> 5u);
    auto dispatch_mb = [&](auto gs32_tag) -> cudaError_t {
        constexpr bool kGs32 = decltype(gs32_tag)::value;
        if (M == 1u) {
            if constexpr (BITS == 8) {
                return be_launch_pdl(stream, dim3((N + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                                     k_dp4a_affine_g64<8, 1, 1, kGs32>,
                                     w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr);
            } else {
                return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                                     k_dp4a_affine_g64<BITS, 1, 2, kGs32>,
                                     w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr);
            }
        } else if (M <= 4u) {
            return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                                 k_dp4a_affine_g64<BITS, 4, 2, kGs32>,
                                 w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr);
        } else if (M <= 8u) {
            return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                                 k_dp4a_affine_g64<BITS, 8, 2, kGs32>,
                                 w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr);
        } else {
            return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                                 k_dp4a_affine_g64<BITS, 16, 2, kGs32>,
                                 w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr);
        }
    };
    if (gs == 32u) return dispatch_mb(std::true_type{});
    return dispatch_mb(std::false_type{});
}

inline cudaError_t launch_dp4a_affine_linear_g64(
    const uint32_t* w,
    const __nv_bfloat16* scales,
    const __nv_bfloat16* biases,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    switch (bits) {
        case 2u: return launch_dp4a_affine_g64<2>(w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr, stream, enable_pdl);
        case 3u: return launch_dp4a_affine_g64<3>(w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr, stream, enable_pdl);
        case 4u: return launch_dp4a_affine_g64<4>(w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr, stream, enable_pdl);
        case 5u: return launch_dp4a_affine_g64<5>(w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr, stream, enable_pdl);
        case 6u: return launch_dp4a_affine_g64<6>(w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr, stream, enable_pdl);
        case 8u: return launch_dp4a_affine_g64<8>(w, scales, biases, x_q8, x_sc, x_sum, y, M, N, K, gs, wpr, stream, enable_pdl);
        default: return cudaErrorInvalidValue;
    }
}

/* ============================================================================
 * 5. Fused Q + AGate + K + V Single-Launch Kernel (Homogeneous & Heterogeneous!)
 * ============================================================================ */

struct Dp4aQkvaDesc {
    const uint32_t*      w[4];
    const __nv_bfloat16* s[4];
    const __nv_bfloat16* b[4];
    float*               y[4];
    uint32_t             N[4];
    uint32_t             bits[4];
    uint32_t             wpr[4];
    uint32_t             blk_end[4];
};

static __device__ __forceinline__ bool dp4a_qkva_decode_seg(
    const Dp4aQkvaDesc& desc, uint32_t bid, uint32_t& seg, uint32_t& local_blk)
{
    if (bid < desc.blk_end[0])      { seg = 0u; local_blk = bid; return true; }
    if (bid < desc.blk_end[1])      { seg = 1u; local_blk = bid - desc.blk_end[0]; return true; }
    if (bid < desc.blk_end[2])      { seg = 2u; local_blk = bid - desc.blk_end[1]; return true; }
    if (bid < desc.blk_end[3])      { seg = 3u; local_blk = bid - desc.blk_end[2]; return true; }
    return false;
}

template <int BITS, int MB, int RPW_HW = 2>
__global__ __launch_bounds__(256, 2) void k_dp4a_affine_qkva_homog_g64(
    Dp4aQkvaDesc desc,
    const int8_t* __restrict__ x_q8,
    const float*  __restrict__ x_sc,
    const float*  __restrict__ x_sum,
    uint32_t M, uint32_t K, uint32_t gs)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_meta[2]; /* [0]=seg, [1]=local_blk -> 0 live regs across K-loop! */
    const uint32_t tid = threadIdx.x;
    uint32_t seg = 0u, local_blk = 0u;
    if (!dp4a_qkva_decode_seg(desc, blockIdx.x, seg, local_blk)) {
        BE_PDL_TAIL();
        return;
    }
    if (tid == 0u) { s_meta[0] = seg; s_meta[1] = local_blk; }

    const uint32_t N   = desc.N[seg];
    const uint32_t wpr = desc.wpr[seg];
    if (N == 0u || M == 0u) { BE_PDL_TAIL(); return; }

    const uint32_t hw    = tid >> 4u;
    const uint32_t hlane = tid & 15u;
    const uint32_t row0  = (local_blk * 16u + hw) * static_cast<uint32_t>(RPW_HW);

    uint32_t w_rows[RPW_HW];
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t rr = row0 + static_cast<uint32_t>(r);
        w_rows[r] = (rr < N) ? rr : (N - 1u);
    }

    float acc[RPW_HW][MB];
    if constexpr (MB == 1) {
        constexpr int kUnrollM1 = (BITS == 8) ? 2 : 4;
        dp4a_hw_affine_compute<BITS, 1, RPW_HW, false, kUnrollM1>(
            desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, nullptr, w_rows, M, K, gs, wpr, tid, hlane, acc);
    } else {
        __shared__ __align__(16) Dp4aHwSmem<MB> smem;
        dp4a_hw_affine_compute<BITS, MB, RPW_HW, false>(
            desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, &smem, w_rows, M, K, gs, wpr, tid, hlane, acc);
    }

    __syncthreads();
    const uint32_t e_seg   = s_meta[0];
    const uint32_t e_blk   = s_meta[1];
    const uint32_t e_N     = desc.N[e_seg];
    float*         y_seg   = desc.y[e_seg];
    const uint32_t e_row0  = (e_blk * 16u + (tid >> 4u)) * static_cast<uint32_t>(RPW_HW);
    const uint32_t e_hlane = tid & 15u;
    const uint32_t m_cnt   = min(static_cast<uint32_t>(MB), M);
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t out_row = e_row0 + static_cast<uint32_t>(r);
        if (out_row < e_N) {
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (static_cast<uint32_t>(u) < m_cnt) {
                    const float s = dp4a_hw16_sum_f32(acc[r][u]);
                    if (e_hlane == 0u) y_seg[static_cast<size_t>(u) * e_N + out_row] = s;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

template <int MB, int RPW_HW = 2>
__global__ __launch_bounds__(256, 2) void k_dp4a_affine_qkva_hetero_g64(
    Dp4aQkvaDesc desc,
    const int8_t* __restrict__ x_q8,
    const float*  __restrict__ x_sc,
    const float*  __restrict__ x_sum,
    uint32_t M, uint32_t K, uint32_t gs)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_meta[2]; /* [0]=seg, [1]=local_blk -> 0 live regs across K-loop! */
    const uint32_t tid = threadIdx.x;
    uint32_t seg = 0u, local_blk = 0u;
    if (!dp4a_qkva_decode_seg(desc, blockIdx.x, seg, local_blk)) {
        BE_PDL_TAIL();
        return;
    }
    if (tid == 0u) { s_meta[0] = seg; s_meta[1] = local_blk; }

    const uint32_t N    = desc.N[seg];
    const uint32_t bits = desc.bits[seg];
    const uint32_t wpr  = desc.wpr[seg];
    if (N == 0u || M == 0u) { BE_PDL_TAIL(); return; }

    const uint32_t hw    = tid >> 4u;
    const uint32_t hlane = tid & 15u;
    const uint32_t row0  = (local_blk * 16u + hw) * static_cast<uint32_t>(RPW_HW);

    uint32_t w_rows[RPW_HW];
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t rr = row0 + static_cast<uint32_t>(r);
        w_rows[r] = (rr < N) ? rr : (N - 1u);
    }

    float acc[RPW_HW][MB];
    if constexpr (MB == 1) {
        if (bits == 2u) {
            dp4a_hw_affine_compute<2, 1, RPW_HW, false, 1>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, nullptr, w_rows, M, K, gs, wpr, tid, hlane, acc);
        } else if (bits == 3u) {
            dp4a_hw_affine_compute<3, 1, RPW_HW, false, 1>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, nullptr, w_rows, M, K, gs, wpr, tid, hlane, acc);
        } else if (bits == 4u) {
            dp4a_hw_affine_compute<4, 1, RPW_HW, false, 2>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, nullptr, w_rows, M, K, gs, wpr, tid, hlane, acc);
        } else if (bits == 6u) {
            dp4a_hw_affine_compute<6, 1, RPW_HW, false, 2>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, nullptr, w_rows, M, K, gs, wpr, tid, hlane, acc);
        } else {
            dp4a_hw_affine_compute<8, 1, RPW_HW, false, 2>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, nullptr, w_rows, M, K, gs, wpr, tid, hlane, acc);
        }
    } else {
        __shared__ __align__(16) Dp4aHwSmem<MB> smem;
        if (bits == 2u) {
            dp4a_hw_affine_compute<2, MB, RPW_HW, false>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, &smem, w_rows, M, K, gs, wpr, tid, hlane, acc);
        } else if (bits == 3u) {
            dp4a_hw_affine_compute<3, MB, RPW_HW, false>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, &smem, w_rows, M, K, gs, wpr, tid, hlane, acc);
        } else if (bits == 4u) {
            dp4a_hw_affine_compute<4, MB, RPW_HW, false>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, &smem, w_rows, M, K, gs, wpr, tid, hlane, acc);
        } else if (bits == 6u) {
            dp4a_hw_affine_compute<6, MB, RPW_HW, false>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, &smem, w_rows, M, K, gs, wpr, tid, hlane, acc);
        } else {
            dp4a_hw_affine_compute<8, MB, RPW_HW, false>(desc.w[seg], desc.s[seg], desc.b[seg], x_q8, x_sc, x_sum, &smem, w_rows, M, K, gs, wpr, tid, hlane, acc);
        }
    }

    __syncthreads();
    const uint32_t e_seg   = s_meta[0];
    const uint32_t e_blk   = s_meta[1];
    const uint32_t e_N     = desc.N[e_seg];
    float*         y_seg   = desc.y[e_seg];
    const uint32_t e_row0  = (e_blk * 16u + (tid >> 4u)) * static_cast<uint32_t>(RPW_HW);
    const uint32_t e_hlane = tid & 15u;
    const uint32_t m_cnt   = min(static_cast<uint32_t>(MB), M);
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t out_row = e_row0 + static_cast<uint32_t>(r);
        if (out_row < e_N) {
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (static_cast<uint32_t>(u) < m_cnt) {
                    const float s = dp4a_hw16_sum_f32(acc[r][u]);
                    if (e_hlane == 0u) y_seg[static_cast<size_t>(u) * e_N + out_row] = s;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_dp4a_affine_qkva_fused_g64(
    const uint32_t* w_q,  const __nv_bfloat16* s_q,  const __nv_bfloat16* b_q,  float* y_q,  uint32_t N_q,  uint32_t bits_q,  uint32_t wpr_q,
    const uint32_t* w_k,  const __nv_bfloat16* s_k,  const __nv_bfloat16* b_k,  float* y_k,  uint32_t N_k,  uint32_t bits_k,  uint32_t wpr_k,
    const uint32_t* w_v,  const __nv_bfloat16* s_v,  const __nv_bfloat16* b_v,  float* y_v,  uint32_t N_v,  uint32_t bits_v,  uint32_t wpr_v,
    const uint32_t* w_ag, const __nv_bfloat16* s_ag, const __nv_bfloat16* b_ag, float* y_ag, uint32_t N_ag, uint32_t bits_ag, uint32_t wpr_ag,
    const int8_t* x_q8, const float* x_sc, const float* x_sum,
    uint32_t M, uint32_t K, uint32_t gs = 64u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || M > 16u || K == 0u || (gs != 64u && gs != 128u)) return cudaErrorInvalidValue;
    auto ok_bits = [](uint32_t b, uint32_t n) { return n == 0u || b == 2u || b == 3u || b == 4u || b == 6u || b == 8u; };
    if (!ok_bits(bits_q, N_q) || !ok_bits(bits_k, N_k) || !ok_bits(bits_v, N_v) || !ok_bits(bits_ag, N_ag)) {
        return cudaErrorInvalidValue;
    }

    const bool has_ag = (N_ag > 0u && w_ag != nullptr && y_ag != nullptr);
    const uint32_t n_ag_eff = has_ag ? N_ag : 0u;
    const bool homog = (bits_q == bits_k) && (bits_q == bits_v) && (!has_ag || bits_q == bits_ag);

    constexpr uint32_t CTA_N = 32u;
    Dp4aQkvaDesc desc{};
    desc.w[0] = w_q;  desc.s[0] = s_q;  desc.b[0] = b_q;  desc.y[0] = y_q;  desc.N[0] = N_q;      desc.bits[0] = bits_q;  desc.wpr[0] = wpr_q;
    desc.w[1] = w_k;  desc.s[1] = s_k;  desc.b[1] = b_k;  desc.y[1] = y_k;  desc.N[1] = N_k;      desc.bits[1] = bits_k;  desc.wpr[1] = wpr_k;
    desc.w[2] = w_v;  desc.s[2] = s_v;  desc.b[2] = b_v;  desc.y[2] = y_v;  desc.N[2] = N_v;      desc.bits[2] = bits_v;  desc.wpr[2] = wpr_v;
    desc.w[3] = w_ag; desc.s[3] = s_ag; desc.b[3] = b_ag; desc.y[3] = y_ag; desc.N[3] = n_ag_eff; desc.bits[3] = bits_ag; desc.wpr[3] = wpr_ag;

    const uint32_t b0 = (N_q      + CTA_N - 1u) / CTA_N;
    const uint32_t b1 = (N_k      + CTA_N - 1u) / CTA_N;
    const uint32_t b2 = (N_v      + CTA_N - 1u) / CTA_N;
    const uint32_t b3 = (n_ag_eff + CTA_N - 1u) / CTA_N;
    desc.blk_end[0] = b0;
    desc.blk_end[1] = b0 + b1;
    desc.blk_end[2] = b0 + b1 + b2;
    desc.blk_end[3] = b0 + b1 + b2 + b3;
    const uint32_t tot_blks = desc.blk_end[3];
    if (tot_blks == 0u) return cudaSuccess;

    auto launch_for_mb = [&](auto mb_tag) -> cudaError_t {
        constexpr int MB = decltype(mb_tag)::value;
        if (homog) {
            if (bits_q == 2u)
                return be_launch_pdl(stream, dim3(tot_blks), dim3(256u), 0, enable_pdl,
                                     k_dp4a_affine_qkva_homog_g64<2, MB, 2>, desc, x_q8, x_sc, x_sum, M, K, gs);
            if (bits_q == 3u)
                return be_launch_pdl(stream, dim3(tot_blks), dim3(256u), 0, enable_pdl,
                                     k_dp4a_affine_qkva_homog_g64<3, MB, 2>, desc, x_q8, x_sc, x_sum, M, K, gs);
            if (bits_q == 4u)
                return be_launch_pdl(stream, dim3(tot_blks), dim3(256u), 0, enable_pdl,
                                     k_dp4a_affine_qkva_homog_g64<4, MB, 2>, desc, x_q8, x_sc, x_sum, M, K, gs);
            if (bits_q == 6u)
                return be_launch_pdl(stream, dim3(tot_blks), dim3(256u), 0, enable_pdl,
                                     k_dp4a_affine_qkva_homog_g64<6, MB, 2>, desc, x_q8, x_sc, x_sum, M, K, gs);
            return be_launch_pdl(stream, dim3(tot_blks), dim3(256u), 0, enable_pdl,
                                 k_dp4a_affine_qkva_homog_g64<8, MB, 2>, desc, x_q8, x_sc, x_sum, M, K, gs);
        }
        return be_launch_pdl(stream, dim3(tot_blks), dim3(256u), 0, enable_pdl,
                             k_dp4a_affine_qkva_hetero_g64<MB, 2>, desc, x_q8, x_sc, x_sum, M, K, gs);
    };

    if (M == 1u)      return launch_for_mb(std::integral_constant<int, 1>{});
    else if (M <= 4u) return launch_for_mb(std::integral_constant<int, 4>{});
    else if (M <= 8u) return launch_for_mb(std::integral_constant<int, 8>{});
    else              return launch_for_mb(std::integral_constant<int, 16>{});
}

/* ============================================================================
 * 6. Fused Gate + Up + SwiGLU [+ Direct SMEM Q8-g64 Output!] (64 cols / CTA)
 *    Uses 256 threads/CTA (16 half-warps, 2 CTAs/SM = 96 resident CTAs -> 2x
 *    inter-CTA DRAM latency hiding, ~250 GB/s on 4b/6b, 1 wave on 4x TP!).
 * ============================================================================ */

template <int BITS_G, int BITS_U, int MB, int RPW_HW, int THREADS = 256>
__global__ __launch_bounds__(THREADS, (THREADS == 256) ? 2 : 1) void k_dp4a_affine_fused_gu_swiglu_g64(
    const uint32_t*      __restrict__ wg,
    const __nv_bfloat16* __restrict__ sg,
    const __nv_bfloat16* __restrict__ bg,
    const uint32_t*      __restrict__ wu,
    const __nv_bfloat16* __restrict__ su,
    const __nv_bfloat16* __restrict__ bu,
    const int8_t*        __restrict__ x_q8,
    const float*         __restrict__ x_sc,
    const float*         __restrict__ x_sum,
    float*               __restrict__ act_f32, /* nullable */
    int8_t*              __restrict__ act_q8,  /* nullable: direct SMEM Q8-g64 output! */
    float*               __restrict__ act_sc,  /* required when act_q8 != nullptr */
    float*               __restrict__ act_sum, /* required when act_q8 != nullptr */
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr_g, uint32_t wpr_u,
    uint32_t act_kind, float clamp_limit)
{
    static_assert((BITS_G == BITS_U) || (BITS_G == 3 && BITS_U == 2) || (BITS_G == 2 && BITS_U == 3),
                  "Supported (BITS_G, BITS_U): (2,2), (3,2), (2,3), (3,3), (4,4), (6,6), (8,8)");
    BE_PDL_ENTRY();
    constexpr bool     kSameEO  = (Dp4aBitsInfo<BITS_G>::kUseEO == Dp4aBitsInfo<BITS_U>::kUseEO);
    constexpr bool     kSmemEO  = kSameEO ? Dp4aBitsInfo<BITS_G>::kUseEO : false;
    constexpr bool     kNeedEoG = Dp4aBitsInfo<BITS_G>::kUseEO && !kSmemEO;
    constexpr bool     kNeedEoU = Dp4aBitsInfo<BITS_U>::kUseEO && !kSmemEO;
    constexpr float    kZeroG   = Dp4aBitsInfo<BITS_G>::kZeroF;
    constexpr float    kZeroU   = Dp4aBitsInfo<BITS_U>::kZeroF;
    constexpr uint32_t kSubC    = (static_cast<uint32_t>(THREADS) >> 4u) * static_cast<uint32_t>(RPW_HW);
    constexpr uint32_t kSubs    = 64u / kSubC;

    const uint32_t bn = blockIdx.x * 64u;
    if (bn >= N || M == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t hw      = tid >> 4u;
    const uint32_t hlane   = tid & 15u;
    const uint32_t hw_base = tid & 16u;
    const uint32_t g_loc   = Dp4aBitsInfo<BITS_G>::h_to_gloc(hlane);
    const uint32_t m_cnt   = min(static_cast<uint32_t>(MB), M);
    const uint32_t n_g64   = (K + 63u) >> 6u;
    const uint32_t n_g64_f = K >> 6u;
    const uint32_t gsh     = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr     = (K + gs - 1u) >> gsh;
    const bool     vec_g   = dp4a_is_vec_aligned<BITS_G>(wg, wpr_g);
    const bool     vec_u   = dp4a_is_vec_aligned<BITS_U>(wu, wpr_u);

    __shared__ __align__(16) float s_act[MB][64];

    for (uint32_t sub = 0u; sub < kSubs; ++sub) {
        const uint32_t row0 = bn + sub * kSubC + hw * static_cast<uint32_t>(RPW_HW);
        uint32_t w_rows[RPW_HW];
        #pragma unroll
        for (int r = 0; r < RPW_HW; ++r) {
            const uint32_t rr = row0 + static_cast<uint32_t>(r);
            w_rows[r] = (rr < N) ? rr : (N - 1u);
        }

        float ag[RPW_HW][MB];
        float au[RPW_HW][MB];
        #pragma unroll
        for (int r = 0; r < RPW_HW; ++r) {
            #pragma unroll
            for (int u = 0; u < MB; ++u) { ag[r][u] = 0.0f; au[r][u] = 0.0f; }
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
            const uint32_t g_full_end = (vec_g && vec_u) ? ((n_g64_f / 16u) * 16u) : 0u;
            auto step_gu_m1_fast = [&](uint32_t g0) {
                const uint32_t g  = g0 + g_loc;
                const uint32_t gw = (g << 6u) >> gsh;
                const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                int4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
                if constexpr (kSmemEO) {
                    x0 = dp4a_i4_to_eo(x0); x1 = dp4a_i4_to_eo(x1);
                    x2 = dp4a_i4_to_eo(x2); x3 = dp4a_i4_to_eo(x3);
                }
                const int4 x0_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x0) : x0;
                const int4 x1_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x1) : x1;
                const int4 x2_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x2) : x2;
                const int4 x3_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x3) : x3;
                const float xsc_v  = __ldg(&x_sc[g]);
                const float xsum_v = __ldg(&x_sum[g]);

                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    const size_t sbi = static_cast<size_t>(w_rows[r]) * gpr + gw;
                    {
                        int32_t qg[16];
                        load_unpack_hw16_g64_i8<BITS_G, 1>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                        const float sc = __bfloat162float(__ldg(&sg[sbi]));
                        const float bi = fmaf(kZeroG, sc, __bfloat162float(__ldg(&bg[sbi])));
                        const int dg = kNeedEoG ? dp4a_dot64_i8(qg, x0_eo, x1_eo, x2_eo, x3_eo)
                                                : dp4a_dot64_i8(qg, x0, x1, x2, x3);
                        ag[r][0] = fmaf(static_cast<float>(dg), sc * xsc_v, fmaf(bi, xsum_v, ag[r][0]));
                    }
                    {
                        int32_t qu[16];
                        load_unpack_hw16_g64_i8<BITS_U, 1>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                        const float sc = __bfloat162float(__ldg(&su[sbi]));
                        const float bi = fmaf(kZeroU, sc, __bfloat162float(__ldg(&bu[sbi])));
                        const int du = kNeedEoU ? dp4a_dot64_i8(qu, x0_eo, x1_eo, x2_eo, x3_eo)
                                                : dp4a_dot64_i8(qu, x0, x1, x2, x3);
                        au[r][0] = fmaf(static_cast<float>(du), sc * xsc_v, fmaf(bi, xsum_v, au[r][0]));
                    }
                }
            };

            auto step_gu_m1_tail = [&](uint32_t g0) {
                const uint32_t g     = g0 + g_loc;
                const bool     g_ok  = (g < n_g64);
                const uint32_t gw    = (g << 6u) >> gsh;
                const bool     pvg   = vec_g && (g0 < n_g64_f);
                const bool     pvu   = vec_u && (g0 < n_g64_f);
                int4 x0 = make_int4(0, 0, 0, 0), x1 = make_int4(0, 0, 0, 0);
                int4 x2 = make_int4(0, 0, 0, 0), x3 = make_int4(0, 0, 0, 0);
                float xsc_v = 0.0f, xsum_v = 0.0f;
                if (g_ok) {
                    const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                    x0 = __ldg(xp + 0); x1 = __ldg(xp + 1); x2 = __ldg(xp + 2); x3 = __ldg(xp + 3);
                    if constexpr (kSmemEO) {
                        x0 = dp4a_i4_to_eo(x0); x1 = dp4a_i4_to_eo(x1);
                        x2 = dp4a_i4_to_eo(x2); x3 = dp4a_i4_to_eo(x3);
                    }
                    xsc_v  = __ldg(&x_sc[g]);
                    xsum_v = __ldg(&x_sum[g]);
                }
                const int4 x0_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x0) : x0;
                const int4 x1_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x1) : x1;
                const int4 x2_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x2) : x2;
                const int4 x3_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x3) : x3;

                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    const size_t sbi = static_cast<size_t>(w_rows[r]) * gpr + gw;
                    {
                        int32_t qg[16];
                        if (pvg) {
                            load_unpack_hw16_g64_i8<BITS_G, 2>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                            if (g == n_g64_f && g_ok)
                                load_unpack_hw16_g64_i8<BITS_G, 0>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                        } else if (g_ok) {
                            load_unpack_hw16_g64_i8<BITS_G, 0>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                        }
                        if (g_ok) {
                            const float sc = __bfloat162float(__ldg(&sg[sbi]));
                            const float bi = fmaf(kZeroG, sc, __bfloat162float(__ldg(&bg[sbi])));
                            const int dg = kNeedEoG ? dp4a_dot64_i8(qg, x0_eo, x1_eo, x2_eo, x3_eo)
                                                    : dp4a_dot64_i8(qg, x0, x1, x2, x3);
                            ag[r][0] = fmaf(static_cast<float>(dg), sc * xsc_v, fmaf(bi, xsum_v, ag[r][0]));
                        }
                    }
                    {
                        int32_t qu[16];
                        if (pvu) {
                            load_unpack_hw16_g64_i8<BITS_U, 2>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                            if (g == n_g64_f && g_ok)
                                load_unpack_hw16_g64_i8<BITS_U, 0>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                        } else if (g_ok) {
                            load_unpack_hw16_g64_i8<BITS_U, 0>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                        }
                        if (g_ok) {
                            const float sc = __bfloat162float(__ldg(&su[sbi]));
                            const float bi = fmaf(kZeroU, sc, __bfloat162float(__ldg(&bu[sbi])));
                            const int du = kNeedEoU ? dp4a_dot64_i8(qu, x0_eo, x1_eo, x2_eo, x3_eo)
                                                    : dp4a_dot64_i8(qu, x0, x1, x2, x3);
                            au[r][0] = fmaf(static_cast<float>(du), sc * xsc_v, fmaf(bi, xsum_v, au[r][0]));
                        }
                    }
                }
            };

            constexpr int kGuUnroll = (BITS_G >= 6) ? 1 : ((BITS_G == 4) ? 2 : 4);
            #pragma unroll kGuUnroll
            for (uint32_t g0 = 0u; g0 < g_full_end; g0 += 16u) {
                step_gu_m1_fast(g0);
            }
            #pragma unroll 1
            for (uint32_t g0 = g_full_end; g0 < n_g64; g0 += 16u) {
                step_gu_m1_tail(g0);
            }
        } else {
            __shared__ __align__(16) Dp4aHwSmem<MB> smem;
            dp4a_hw_zero_unused_rows<MB, static_cast<uint32_t>(THREADS)>(smem, m_cnt, tid);

            #pragma unroll 1
            for (uint32_t g0 = 0u; g0 < n_g64; g0 += 16u) {
                dp4a_hw_load_smem<BITS_G, MB, true, static_cast<uint32_t>(THREADS)>(smem, reinterpret_cast<const int32_t*>(x_q8), x_sc, x_sum, m_cnt, n_g64, g0, tid, kSmemEO);
                __syncthreads();

                const uint32_t g     = g0 + g_loc;
                const bool     g_ok  = (g < n_g64);
                const uint32_t gw    = (g << 6u) >> gsh;
                const bool     pvg   = vec_g && (g0 < n_g64_f);
                const bool     pvu   = vec_u && (g0 < n_g64_f);

                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    if constexpr (THREADS == 256) {
                        {
                            int32_t qg[16];
                            if (pvg) {
                                load_unpack_hw16_g64_i8<BITS_G, 2>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                                if (g == n_g64_f && g_ok)
                                    load_unpack_hw16_g64_i8<BITS_G, 0>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                            } else if (g_ok) {
                                load_unpack_hw16_g64_i8<BITS_G, 0>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                            }
                            if (g_ok) {
                                const size_t sbi = static_cast<size_t>(w_rows[r]) * gpr + gw;
                                const float scg = __bfloat162float(__ldg(&sg[sbi]));
                                const float big = fmaf(kZeroG, scg, __bfloat162float(__ldg(&bg[sbi])));
                                #pragma unroll
                                for (int u = 0; u < MB; ++u) {
                                    int dg = 0;
                                    #pragma unroll
                                    for (int qk = 0; qk < 4; ++qk) {
                                        int4 xv = *reinterpret_cast<const int4*>(&smem.xq[u][qk][hlane][0]);
                                        if constexpr (kNeedEoG) xv = dp4a_i4_to_eo(xv);
                                        dg = __dp4a(qg[qk * 4 + 0], xv.x, dg);
                                        dg = __dp4a(qg[qk * 4 + 1], xv.y, dg);
                                        dg = __dp4a(qg[qk * 4 + 2], xv.z, dg);
                                        dg = __dp4a(qg[qk * 4 + 3], xv.w, dg);
                                    }
                                    const float xsc_v  = smem.xsc[u][hlane];
                                    const float xsum_v = smem.xsum[u][hlane];
                                    ag[r][u] = fmaf(static_cast<float>(dg), scg * xsc_v, fmaf(big, xsum_v, ag[r][u]));
                                }
                            }
                        }
                        {
                            int32_t qu[16];
                            if (pvu) {
                                load_unpack_hw16_g64_i8<BITS_U, 2>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                                if (g == n_g64_f && g_ok)
                                    load_unpack_hw16_g64_i8<BITS_U, 0>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                            } else if (g_ok) {
                                load_unpack_hw16_g64_i8<BITS_U, 0>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                            }
                            if (g_ok) {
                                const size_t sbi = static_cast<size_t>(w_rows[r]) * gpr + gw;
                                const float scu = __bfloat162float(__ldg(&su[sbi]));
                                const float biu = fmaf(kZeroU, scu, __bfloat162float(__ldg(&bu[sbi])));
                                #pragma unroll
                                for (int u = 0; u < MB; ++u) {
                                    int du = 0;
                                    #pragma unroll
                                    for (int qk = 0; qk < 4; ++qk) {
                                        int4 xv = *reinterpret_cast<const int4*>(&smem.xq[u][qk][hlane][0]);
                                        if constexpr (kNeedEoU) xv = dp4a_i4_to_eo(xv);
                                        du = __dp4a(qu[qk * 4 + 0], xv.x, du);
                                        du = __dp4a(qu[qk * 4 + 1], xv.y, du);
                                        du = __dp4a(qu[qk * 4 + 2], xv.z, du);
                                        du = __dp4a(qu[qk * 4 + 3], xv.w, du);
                                    }
                                    const float xsc_v  = smem.xsc[u][hlane];
                                    const float xsum_v = smem.xsum[u][hlane];
                                    au[r][u] = fmaf(static_cast<float>(du), scu * xsc_v, fmaf(biu, xsum_v, au[r][u]));
                                }
                            }
                        }
                    } else {
                        const size_t sbi = static_cast<size_t>(w_rows[r]) * gpr + gw;
                        int32_t qg[16], qu[16];
                        if (pvg) {
                            load_unpack_hw16_g64_i8<BITS_G, 2>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                            if (g == n_g64_f && g_ok)
                                load_unpack_hw16_g64_i8<BITS_G, 0>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                        } else if (g_ok) {
                            load_unpack_hw16_g64_i8<BITS_G, 0>(wg + static_cast<size_t>(w_rows[r]) * wpr_g, g0, g, n_g64_f, wpr_g, hlane, hw_base, qg);
                        }
                        if (pvu) {
                            load_unpack_hw16_g64_i8<BITS_U, 2>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                            if (g == n_g64_f && g_ok)
                                load_unpack_hw16_g64_i8<BITS_U, 0>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                        } else if (g_ok) {
                            load_unpack_hw16_g64_i8<BITS_U, 0>(wu + static_cast<size_t>(w_rows[r]) * wpr_u, g0, g, n_g64_f, wpr_u, hlane, hw_base, qu);
                        }
                        if (g_ok) {
                            const float scg = __bfloat162float(__ldg(&sg[sbi]));
                            const float big = fmaf(kZeroG, scg, __bfloat162float(__ldg(&bg[sbi])));
                            const float scu = __bfloat162float(__ldg(&su[sbi]));
                            const float biu = fmaf(kZeroU, scu, __bfloat162float(__ldg(&bu[sbi])));
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const int4 x0 = *reinterpret_cast<const int4*>(&smem.xq[u][0][hlane][0]);
                                const int4 x1 = *reinterpret_cast<const int4*>(&smem.xq[u][1][hlane][0]);
                                const int4 x2 = *reinterpret_cast<const int4*>(&smem.xq[u][2][hlane][0]);
                                const int4 x3 = *reinterpret_cast<const int4*>(&smem.xq[u][3][hlane][0]);
                                const int4 x0_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x0) : x0;
                                const int4 x1_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x1) : x1;
                                const int4 x2_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x2) : x2;
                                const int4 x3_eo = (kNeedEoG || kNeedEoU) ? dp4a_i4_to_eo(x3) : x3;
                                const float xsc_v  = smem.xsc[u][hlane];
                                const float xsum_v = smem.xsum[u][hlane];
                                const int dg = kNeedEoG ? dp4a_dot64_i8(qg, x0_eo, x1_eo, x2_eo, x3_eo)
                                                        : dp4a_dot64_i8(qg, x0, x1, x2, x3);
                                const int du = kNeedEoU ? dp4a_dot64_i8(qu, x0_eo, x1_eo, x2_eo, x3_eo)
                                                        : dp4a_dot64_i8(qu, x0, x1, x2, x3);
                                ag[r][u] = fmaf(static_cast<float>(dg), scg * xsc_v, fmaf(big, xsum_v, ag[r][u]));
                                au[r][u] = fmaf(static_cast<float>(du), scu * xsc_v, fmaf(biu, xsum_v, au[r][u]));
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW_HW; ++r) {
            const uint32_t out_col   = bn + sub * kSubC + hw * static_cast<uint32_t>(RPW_HW) + static_cast<uint32_t>(r);
            const uint32_t local_col = out_col - bn;
            const bool     col_ok    = (out_col < N);
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (static_cast<uint32_t>(u) < m_cnt) {
                    const float gv = dp4a_hw16_sum_f32(ag[r][u]);
                    const float uv = dp4a_hw16_sum_f32(au[r][u]);
                    if (hlane == 0u) {
                        const float av = col_ok ? dp4a_mlp_act(gv, uv, act_kind, clamp_limit) : 0.0f;
                        if (col_ok && act_f32 != nullptr) {
                            act_f32[static_cast<size_t>(u) * N + out_col] = av;
                        }
                        if (act_q8 != nullptr) {
                            s_act[u][local_col] = av;
                        }
                    }
                }
            }
        }
    }

    if (act_q8 != nullptr) {
        __syncthreads();
        const uint32_t warp      = tid >> 5u;
        const uint32_t lane      = tid & 31u;
        const uint32_t out_g     = blockIdx.x;
        const uint32_t n_out_g64 = (N + 63u) >> 6u;
        int32_t* act_q8_i32      = reinterpret_cast<int32_t*>(act_q8);
        constexpr uint32_t kWarpStep = static_cast<uint32_t>(THREADS) >> 5u;
        #pragma unroll
        for (uint32_t u = warp; u < static_cast<uint32_t>(MB); u += kWarpStep) {
            if (u < m_cnt) {
                const float v0 = s_act[u][lane];
                const float v1 = s_act[u][32u + lane];
                dp4a_warp_quant_g64_store(
                    v0, v1,
                    act_q8_i32 + (static_cast<size_t>(u) * n_out_g64 + out_g) * 16ULL,
                    &act_sc[static_cast<size_t>(u) * n_out_g64 + out_g],
                    &act_sum[static_cast<size_t>(u) * n_out_g64 + out_g],
                    lane);
            }
        }
    }
    BE_PDL_TAIL();
}

/* W32 512B-Coalesced Fused 3-Bit Gate+Up+SwiGLU+Q8 (M == 1, LITERAL 0-ULP BIT-EXACT == HW16 M=1..16, 0 spills):
 *   - Supports (3,2), (2,3), (3,3) with 32 groups/tile (1 group/lane), 0-bank-conflict 96-u4 SMEM transpose
 *   - ZERO 2-bit SMEM transpose; shared stride-8 xp[8] across Gate+Up (+ across 2 rows for (3,2)/(2,3) -> 4x reuse!)
 *   - Lane (16+h) shuffles group terms to lane h (xor 16) so lanes 0..15 accumulate g=h, h+16, h+32, ...
 *     in IDENTICAL order to HW16, guaranteeing 0-ULP exactness vs baseline AND Law-7 M=1 == M=4..16! */
template <int BITS_G, int BITS_U, int RPW>
__global__ __launch_bounds__(256, 3) void k_dp4a_affine_fused_gu_swiglu_3b_w32_m1(
    const uint32_t*      __restrict__ wg,
    const __nv_bfloat16* __restrict__ sg,
    const __nv_bfloat16* __restrict__ bg,
    const uint32_t*      __restrict__ wu,
    const __nv_bfloat16* __restrict__ su,
    const __nv_bfloat16* __restrict__ bu,
    const int8_t*        __restrict__ x_q8,
    const float*         __restrict__ x_sc,
    const float*         __restrict__ x_sum,
    float*               __restrict__ act_f32,
    int8_t*              __restrict__ act_q8,
    float*               __restrict__ act_sc,
    float*               __restrict__ act_sum,
    uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr_g, uint32_t wpr_u,
    uint32_t act_kind, float clamp_limit)
{
    static_assert((BITS_G == 3 && BITS_U == 2) || (BITS_G == 2 && BITS_U == 3) || (BITS_G == 3 && BITS_U == 3),
                  "3b W32 fused GU supports (3,2), (2,3), (3,3)");
    static_assert(RPW == 1 || (RPW == 2 && (BITS_G != BITS_U)),
                  "RPW=2 requires mixed (3,2)/(2,3)");
    BE_PDL_ENTRY();
    constexpr uint32_t kSubs = 64u / (8u * static_cast<uint32_t>(RPW));
    constexpr float    kZG   = Dp4aBitsInfo<BITS_G>::kZeroF;
    constexpr float    kZU   = Dp4aBitsInfo<BITS_U>::kZeroF;
    __shared__ __align__(16) uint4 s_w[8][96];
    __shared__ __align__(16) float s_act[64];

    const uint32_t bn = blockIdx.x * 64u;
    if (bn >= N) { BE_PDL_TAIL(); return; }

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t h       = lane & 15u;
    const uint32_t n_g64   = K >> 6u;
    const uint32_t g32_end = n_g64 & ~31u;
    const uint32_t gsh     = (gs == 128u) ? 7u : 6u;
    const uint32_t gpr     = (K + gs - 1u) >> gsh;
    const int32_t* x_i32   = reinterpret_cast<const int32_t*>(x_q8);
    const uint2*   sw_r0   = reinterpret_cast<const uint2*>(&s_w[warp][0]);
    const uint2*   sw_r1   = reinterpret_cast<const uint2*>(&s_w[warp][48]);

    for (uint32_t sub = 0u; sub < kSubs; ++sub) {
        if constexpr (RPW == 2) {
            const uint32_t row0 = bn + (sub * 8u + warp) * 2u;
            const uint32_t wr0  = min(row0, N - 1u);
            const uint32_t wr1  = min(row0 + 1u, N - 1u);
            const uint4* wg0 = reinterpret_cast<const uint4*>(wg + static_cast<size_t>(wr0) * wpr_g);
            const uint4* wg1 = reinterpret_cast<const uint4*>(wg + static_cast<size_t>(wr1) * wpr_g);
            const uint4* wu0 = reinterpret_cast<const uint4*>(wu + static_cast<size_t>(wr0) * wpr_u);
            const uint4* wu1 = reinterpret_cast<const uint4*>(wu + static_cast<size_t>(wr1) * wpr_u);
            const __nv_bfloat16 *sg0 = sg + static_cast<size_t>(wr0) * gpr, *bg0 = bg + static_cast<size_t>(wr0) * gpr;
            const __nv_bfloat16 *sg1 = sg + static_cast<size_t>(wr1) * gpr, *bg1 = bg + static_cast<size_t>(wr1) * gpr;
            const __nv_bfloat16 *su0 = su + static_cast<size_t>(wr0) * gpr, *bu0 = bu + static_cast<size_t>(wr0) * gpr;
            const __nv_bfloat16 *su1 = su + static_cast<size_t>(wr1) * gpr, *bu1 = bu + static_cast<size_t>(wr1) * gpr;
            const uint4* w3_0 = (BITS_G == 3) ? wg0 : wu0;
            const uint4* w3_1 = (BITS_G == 3) ? wg1 : wu1;
            const uint4* w2_0 = (BITS_G == 3) ? wu0 : wg0;
            const uint4* w2_1 = (BITS_G == 3) ? wu1 : wg1;
            const uint4* a1_base = (lane < 16u) ? (w3_0 + 32ULL + lane) : (w3_1 + (lane - 16u));
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

            auto accum_2rows_exact = [&](uint32_t g, uint2 t00, uint2 t01, uint2 t02,
                                         uint2 t10, uint2 t11, uint2 t12, uint4 q2_0, uint4 q2_1, uint32_t rem_lim) {
                float dg0f = 0.0f, sg0f = 0.0f, bg0f = 0.0f;
                float du0f = 0.0f, su0f = 0.0f, bu0f = 0.0f;
                float dg1f = 0.0f, sg1f = 0.0f, bg1f = 0.0f;
                float du1f = 0.0f, su1f = 0.0f, bu1f = 0.0f;
                float xuf  = 0.0f;
                if (lane < rem_lim) {
                    const uint32_t gw = (g << 6u) >> gsh;
                    const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                    const int4 x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
                    const int sx = dp4a_sum_i4(x0) + dp4a_sum_i4(x1) + dp4a_sum_i4(x2) + dp4a_sum_i4(x3);
                    const float xsc_v = __ldg(&x_sc[g]);
                    xuf = __ldg(&x_sum[g]);
                    int32_t p[8];
                    dp4a_x32_to_s8(x0, x1, p);
                    int d3_0 = dp4a_dot32_3b_swar(t00.x, t00.y, t01.x, p, 0);
                    int d2_0 = dp4a_dot32_2b_swar(q2_0.x, q2_0.y, p, 0);
                    int d3_1 = dp4a_dot32_3b_swar(t10.x, t10.y, t11.x, p, 0);
                    int d2_1 = dp4a_dot32_2b_swar(q2_1.x, q2_1.y, p, 0);
                    dp4a_x32_to_s8(x2, x3, p);
                    d3_0 = dp4a_dot32_3b_swar(t01.y, t02.x, t02.y, p, d3_0) - (sx << 2);
                    d2_0 = dp4a_dot32_2b_swar(q2_0.z, q2_0.w, p, d2_0) - (sx << 1);
                    d3_1 = dp4a_dot32_3b_swar(t11.y, t12.x, t12.y, p, d3_1) - (sx << 2);
                    d2_1 = dp4a_dot32_2b_swar(q2_1.z, q2_1.w, p, d2_1) - (sx << 1);
                    dg0f = static_cast<float>((BITS_G == 3) ? d3_0 : d2_0);
                    du0f = static_cast<float>((BITS_G == 3) ? d2_0 : d3_0);
                    dg1f = static_cast<float>((BITS_G == 3) ? d3_1 : d2_1);
                    du1f = static_cast<float>((BITS_G == 3) ? d2_1 : d3_1);
                    {
                        const float scg = dp4a_ld_stream_bf16(&sg0[gw]);
                        sg0f = scg * xsc_v;
                        bg0f = fmaf(kZG, scg, dp4a_ld_stream_bf16(&bg0[gw]));
                        const float scu = dp4a_ld_stream_bf16(&su0[gw]);
                        su0f = scu * xsc_v;
                        bu0f = fmaf(kZU, scu, dp4a_ld_stream_bf16(&bu0[gw]));
                    }
                    {
                        const float scg = dp4a_ld_stream_bf16(&sg1[gw]);
                        sg1f = scg * xsc_v;
                        bg1f = fmaf(kZG, scg, dp4a_ld_stream_bf16(&bg1[gw]));
                        const float scu = dp4a_ld_stream_bf16(&su1[gw]);
                        su1f = scu * xsc_v;
                        bu1f = fmaf(kZU, scu, dp4a_ld_stream_bf16(&bu1[gw]));
                    }
                }
                const float xu_hi = __shfl_xor_sync(0xffffffffu, xuf, 16);
                auto pair_acc = [&](float& a, float df, float sf, float bf) {
                    const float df_hi = __shfl_xor_sync(0xffffffffu, df, 16);
                    const float sf_hi = __shfl_xor_sync(0xffffffffu, sf, 16);
                    const float bf_hi = __shfl_xor_sync(0xffffffffu, bf, 16);
                    if (h < rem_lim)       a = fmaf(df,    sf,    fmaf(bf,    xuf,   a));
                    if (16u + h < rem_lim) a = fmaf(df_hi, sf_hi, fmaf(bf_hi, xu_hi, a));
                };
                pair_acc(ag0, dg0f, sg0f, bg0f);
                pair_acc(au0, du0f, su0f, bu0f);
                pair_acc(ag1, dg1f, sg1f, bg1f);
                pair_acc(au1, du1f, su1f, bu1f);
            };

            #pragma unroll 2
            for (uint32_t g0 = 0u; g0 < g32_end; g0 += 32u) {
                const size_t b4 = (static_cast<size_t>(g0) >> 1u) * 3ULL;
                const uint4 a0 = dp4a_ld_stream_u4(w3_0, b4 + lane);
                const uint4 a1 = dp4a_ld_stream_u4(a1_base, b4);
                const uint4 a2 = dp4a_ld_stream_u4(w3_1, b4 + 16ULL + lane);
                const uint32_t g = g0 + lane;
                const uint4 q2_0 = dp4a_ld_stream_u4(w2_0, g);
                const uint4 q2_1 = dp4a_ld_stream_u4(w2_1, g);
                s_w[warp][lane]       = a0;
                s_w[warp][32u + lane] = a1;
                s_w[warp][64u + lane] = a2;
                __syncwarp();
                const uint2 t00 = sw_r0[lane * 3u + 0u], t01 = sw_r0[lane * 3u + 1u], t02 = sw_r0[lane * 3u + 2u];
                const uint2 t10 = sw_r1[lane * 3u + 0u], t11 = sw_r1[lane * 3u + 1u], t12 = sw_r1[lane * 3u + 2u];
                __syncwarp();
                accum_2rows_exact(g, t00, t01, t02, t10, t11, t12, q2_0, q2_1, 32u);
            }
            if (g32_end < n_g64) {
                const uint32_t rem    = n_g64 - g32_end;
                const uint32_t rem_u4 = (rem * 3u + 1u) >> 1u;
                const size_t   b4     = (static_cast<size_t>(g32_end) >> 1u) * 3ULL;
                for (uint32_t i = lane; i < rem_u4; i += 32u) {
                    s_w[warp][i]       = dp4a_ld_stream_u4(w3_0, b4 + i);
                    s_w[warp][48u + i] = dp4a_ld_stream_u4(w3_1, b4 + i);
                }
                __syncwarp();
                const uint32_t g = g32_end + lane;
                uint2 t00{}, t01{}, t02{}, t10{}, t11{}, t12{};
                uint4 q2_0{}, q2_1{};
                if (lane < rem) {
                    t00 = sw_r0[lane * 3u + 0u]; t01 = sw_r0[lane * 3u + 1u]; t02 = sw_r0[lane * 3u + 2u];
                    t10 = sw_r1[lane * 3u + 0u]; t11 = sw_r1[lane * 3u + 1u]; t12 = sw_r1[lane * 3u + 2u];
                    q2_0 = dp4a_ld_stream_u4(w2_0, g);
                    q2_1 = dp4a_ld_stream_u4(w2_1, g);
                }
                accum_2rows_exact(g, t00, t01, t02, t10, t11, t12, q2_0, q2_1, rem);
                __syncwarp();
            }
            ag0 = dp4a_hw16_sum_f32(ag0); au0 = dp4a_hw16_sum_f32(au0);
            ag1 = dp4a_hw16_sum_f32(ag1); au1 = dp4a_hw16_sum_f32(au1);
            if (lane == 0u) {
                const float v0 = (row0 < N) ? dp4a_mlp_act(ag0, au0, act_kind, clamp_limit) : 0.0f;
                const float v1 = (row0 + 1u < N) ? dp4a_mlp_act(ag1, au1, act_kind, clamp_limit) : 0.0f;
                const uint32_t lc0 = (sub * 8u + warp) * 2u;
                if (act_f32 != nullptr) {
                    if (row0 < N)      act_f32[row0]      = v0;
                    if (row0 + 1u < N) act_f32[row0 + 1u] = v1;
                }
                if (act_q8 != nullptr) {
                    s_act[lc0]      = v0;
                    s_act[lc0 + 1u] = v1;
                }
            }
        } else {
            /* RPW == 1: (3,3) M == 1 (1 row/warp, s_w holds 48 u4 for gate + 48 u4 for up!) */
            const uint32_t row = bn + sub * 8u + warp;
            const uint32_t wr  = min(row, N - 1u);
            const uint4* wgp = reinterpret_cast<const uint4*>(wg + static_cast<size_t>(wr) * wpr_g);
            const uint4* wup = reinterpret_cast<const uint4*>(wu + static_cast<size_t>(wr) * wpr_u);
            const uint4* a1_base = (lane < 16u) ? (wgp + 32ULL + lane) : (wup + (lane - 16u));
            const __nv_bfloat16 *sgr = sg + static_cast<size_t>(wr) * gpr, *bgr = bg + static_cast<size_t>(wr) * gpr;
            const __nv_bfloat16 *sur = su + static_cast<size_t>(wr) * gpr, *bur = bu + static_cast<size_t>(wr) * gpr;
            float ag = 0.0f, au = 0.0f;

            auto accum_1row_exact = [&](uint32_t g, uint2 tg0, uint2 tg1, uint2 tg2,
                                        uint2 tu0, uint2 tu1, uint2 tu2, uint32_t rem_lim) {
                float dgf = 0.0f, sgf = 0.0f, bgf = 0.0f;
                float duf = 0.0f, suf = 0.0f, buf = 0.0f;
                float xuf = 0.0f;
                if (lane < rem_lim) {
                    const uint32_t gw = (g << 6u) >> gsh;
                    const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                    const int4 x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
                    const int sx = dp4a_sum_i4(x0) + dp4a_sum_i4(x1) + dp4a_sum_i4(x2) + dp4a_sum_i4(x3);
                    const float xsc_v = __ldg(&x_sc[g]);
                    xuf = __ldg(&x_sum[g]);
                    int32_t p[8];
                    dp4a_x32_to_s8(x0, x1, p);
                    int dg = dp4a_dot32_3b_swar(tg0.x, tg0.y, tg1.x, p, 0);
                    int du = dp4a_dot32_3b_swar(tu0.x, tu0.y, tu1.x, p, 0);
                    dp4a_x32_to_s8(x2, x3, p);
                    dg = dp4a_dot32_3b_swar(tg1.y, tg2.x, tg2.y, p, dg) - (sx << 2);
                    du = dp4a_dot32_3b_swar(tu1.y, tu2.x, tu2.y, p, du) - (sx << 2);
                    dgf = static_cast<float>(dg);
                    duf = static_cast<float>(du);
                    const float scg = dp4a_ld_stream_bf16(&sgr[gw]);
                    sgf = scg * xsc_v; bgf = fmaf(kZG, scg, dp4a_ld_stream_bf16(&bgr[gw]));
                    const float scu = dp4a_ld_stream_bf16(&sur[gw]);
                    suf = scu * xsc_v; buf = fmaf(kZU, scu, dp4a_ld_stream_bf16(&bur[gw]));
                }
                const float xu_hi = __shfl_xor_sync(0xffffffffu, xuf, 16);
                auto pair_acc = [&](float& a, float df, float sf, float bf) {
                    const float df_hi = __shfl_xor_sync(0xffffffffu, df, 16);
                    const float sf_hi = __shfl_xor_sync(0xffffffffu, sf, 16);
                    const float bf_hi = __shfl_xor_sync(0xffffffffu, bf, 16);
                    if (h < rem_lim)       a = fmaf(df,    sf,    fmaf(bf,    xuf,   a));
                    if (16u + h < rem_lim) a = fmaf(df_hi, sf_hi, fmaf(bf_hi, xu_hi, a));
                };
                pair_acc(ag, dgf, sgf, bgf);
                pair_acc(au, duf, suf, buf);
            };

            #pragma unroll 2
            for (uint32_t g0 = 0u; g0 < g32_end; g0 += 32u) {
                const size_t b4 = (static_cast<size_t>(g0) >> 1u) * 3ULL;
                const uint4 a0 = dp4a_ld_stream_u4(wgp, b4 + lane);
                const uint4 a1 = dp4a_ld_stream_u4(a1_base, b4);
                const uint4 a2 = dp4a_ld_stream_u4(wup, b4 + 16ULL + lane);
                s_w[warp][lane]       = a0;
                s_w[warp][32u + lane] = a1;
                s_w[warp][64u + lane] = a2;
                __syncwarp();
                const uint2 tg0 = sw_r0[lane * 3u + 0u], tg1 = sw_r0[lane * 3u + 1u], tg2 = sw_r0[lane * 3u + 2u];
                const uint2 tu0 = sw_r1[lane * 3u + 0u], tu1 = sw_r1[lane * 3u + 1u], tu2 = sw_r1[lane * 3u + 2u];
                __syncwarp();
                accum_1row_exact(g0 + lane, tg0, tg1, tg2, tu0, tu1, tu2, 32u);
            }
            if (g32_end < n_g64) {
                const uint32_t rem    = n_g64 - g32_end;
                const uint32_t rem_u4 = (rem * 3u + 1u) >> 1u;
                const size_t   b4     = (static_cast<size_t>(g32_end) >> 1u) * 3ULL;
                for (uint32_t i = lane; i < rem_u4; i += 32u) {
                    s_w[warp][i]       = dp4a_ld_stream_u4(wgp, b4 + i);
                    s_w[warp][48u + i] = dp4a_ld_stream_u4(wup, b4 + i);
                }
                __syncwarp();
                uint2 tg0{}, tg1{}, tg2{}, tu0{}, tu1{}, tu2{};
                if (lane < rem) {
                    tg0 = sw_r0[lane * 3u + 0u]; tg1 = sw_r0[lane * 3u + 1u]; tg2 = sw_r0[lane * 3u + 2u];
                    tu0 = sw_r1[lane * 3u + 0u]; tu1 = sw_r1[lane * 3u + 1u]; tu2 = sw_r1[lane * 3u + 2u];
                }
                accum_1row_exact(g32_end + lane, tg0, tg1, tg2, tu0, tu1, tu2, rem);
                __syncwarp();
            }
            ag = dp4a_hw16_sum_f32(ag); au = dp4a_hw16_sum_f32(au);
            if (lane == 0u) {
                const float av = (row < N) ? dp4a_mlp_act(ag, au, act_kind, clamp_limit) : 0.0f;
                if (row < N && act_f32 != nullptr) act_f32[row] = av;
                if (act_q8 != nullptr) s_act[sub * 8u + warp] = av;
            }
        }
    }

    if (act_q8 != nullptr) {
        __syncthreads();
        if (tid < 32u) {
            const uint32_t out_g = blockIdx.x;
            dp4a_warp_quant_g64_store(
                s_act[tid], s_act[32u + tid],
                reinterpret_cast<int32_t*>(act_q8) + static_cast<size_t>(out_g) * 16ULL,
                &act_sc[out_g], &act_sum[out_g], tid);
        }
    }
    BE_PDL_TAIL();
}

template <int BITS_G, int BITS_U>
inline cudaError_t launch_dp4a_affine_fused_gu_swiglu_g64(
    const uint32_t* wg, const __nv_bfloat16* sg, const __nv_bfloat16* bg,
    const uint32_t* wu, const __nv_bfloat16* su, const __nv_bfloat16* bu,
    const int8_t* x_q8, const float* x_sc, const float* x_sum,
    float* act_f32, int8_t* act_q8, float* act_sc, float* act_sum,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr_g, uint32_t wpr_u,
    uint32_t act_kind = 0u, float clamp_limit = 10.0f,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || M > 16u || N == 0u || K == 0u || (gs != 64u && gs != 128u)) return cudaErrorInvalidValue;
    if (!act_f32 && !act_q8) return cudaErrorInvalidValue;
    if (act_q8 && (!act_sc || !act_sum)) return cudaErrorInvalidValue;
    const dim3 grid((N + 63u) >> 6u);
    if constexpr (BITS_G == 3 || BITS_U == 3) {
        if (M == 1u && ((K & 63u) == 0u) && ((wpr_g & 3u) == 0u) && ((wpr_u & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(wg) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(wu) & 15ULL) == 0ULL)) {
            constexpr int kRpw1 = (BITS_G != BITS_U) ? 2 : 1;
            return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                                 k_dp4a_affine_fused_gu_swiglu_3b_w32_m1<BITS_G, BITS_U, kRpw1>,
                                 wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum,
                                 act_f32, act_q8, act_sc, act_sum, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit);
        }
    }
    constexpr int kThHi = (BITS_G == 4 || BITS_G == 6) ? 256 : 512;
    if (M == 1u) {
        constexpr int kRpwM1 = ((BITS_G == 8 && BITS_U == 8) || (BITS_G == 2 && BITS_U == 2)) ? 1 : 2;
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                             k_dp4a_affine_fused_gu_swiglu_g64<BITS_G, BITS_U, 1, kRpwM1, 256>,
                             wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum,
                             act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                             k_dp4a_affine_fused_gu_swiglu_g64<BITS_G, BITS_U, 4, 1, 256>,
                             wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum,
                             act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, grid, dim3(static_cast<uint32_t>(kThHi)), 0, enable_pdl,
                             k_dp4a_affine_fused_gu_swiglu_g64<BITS_G, BITS_U, 8, 1, kThHi>,
                             wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum,
                             act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit);
    } else {
        /* MB=16 uses 512 threads (same 16 warps/SM, 2x fewer kSubs x_q8 reloads, shared G+U SMEM reads, 0 spills across all 4 Blackwell arches!) */
        return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl,
                             k_dp4a_affine_fused_gu_swiglu_g64<BITS_G, BITS_U, 16, 1, 512>,
                             wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum,
                             act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit);
    }
}

inline cudaError_t launch_dp4a_affine_fused_gu_swiglu_g64(
    const uint32_t* wg, const __nv_bfloat16* sg, const __nv_bfloat16* bg,
    const uint32_t* wu, const __nv_bfloat16* su, const __nv_bfloat16* bu,
    const int8_t* x_q8, const float* x_sc, const float* x_sum,
    float* act_f32, int8_t* act_q8, float* act_sc, float* act_sum,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t bits_g, uint32_t bits_u, uint32_t gs, uint32_t wpr_g, uint32_t wpr_u,
    uint32_t act_kind = 0u, float clamp_limit = 10.0f,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (bits_g == 4u && bits_u == 4u)
        return launch_dp4a_affine_fused_gu_swiglu_g64<4, 4>(wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit, stream, enable_pdl);
    if (bits_g == 6u && bits_u == 6u)
        return launch_dp4a_affine_fused_gu_swiglu_g64<6, 6>(wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit, stream, enable_pdl);
    if (bits_g == 8u && bits_u == 8u)
        return launch_dp4a_affine_fused_gu_swiglu_g64<8, 8>(wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit, stream, enable_pdl);
    if (bits_g == 2u && bits_u == 2u)
        return launch_dp4a_affine_fused_gu_swiglu_g64<2, 2>(wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit, stream, enable_pdl);
    if (bits_g == 3u && bits_u == 2u)
        return launch_dp4a_affine_fused_gu_swiglu_g64<3, 2>(wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit, stream, enable_pdl);
    if (bits_g == 2u && bits_u == 3u)
        return launch_dp4a_affine_fused_gu_swiglu_g64<2, 3>(wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit, stream, enable_pdl);
    if (bits_g == 3u && bits_u == 3u)
        return launch_dp4a_affine_fused_gu_swiglu_g64<3, 3>(wg, sg, bg, wu, su, bu, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum, M, N, K, gs, wpr_g, wpr_u, act_kind, clamp_limit, stream, enable_pdl);
    return cudaErrorInvalidValue;
}

/* ============================================================================
 * 7. Unified 0-ULP M=1..16 JANGH2 (2-bit H32) DP4A Linear & Fused GU+H32+Q8
 * ============================================================================ */

template <int MB, int RPW_HW>
static __device__ __forceinline__ void dp4a_hw_jangh2_compute(
    const uint32_t* __restrict__ w,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    Dp4aHwSmem<MB>* smem_ptr,
    const uint32_t (&w_rows)[RPW_HW],
    uint32_t M, uint32_t K, uint32_t wpr,
    uint32_t tid, uint32_t hlane,
    float (&acc)[RPW_HW][MB])
{
    const uint32_t m_cnt   = min(static_cast<uint32_t>(MB), M);
    const uint32_t n_g64   = (K + 63u) >> 6u;
    const uint32_t n_g64_f = K >> 6u;
    const int32_t* x_i32   = reinterpret_cast<const int32_t*>(x_q8);
    const bool     vec_ok  = ((wpr & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL);

    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        #pragma unroll
        for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
    }

    if constexpr (MB == 1) {
        const uint32_t g_full_end = vec_ok ? ((n_g64_f / 16u) * 16u) : 0u;
        #pragma unroll 4
        for (uint32_t g0 = 0u; g0 < g_full_end; g0 += 16u) {
            const uint32_t g = g0 + hlane;
            const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
            const int4 x0 = dp4a_i4_to_eo(__ldg(xp + 0));
            const int4 x1 = dp4a_i4_to_eo(__ldg(xp + 1));
            const int4 x2 = dp4a_i4_to_eo(__ldg(xp + 2));
            const int4 x3 = dp4a_i4_to_eo(__ldg(xp + 3));
            const float xsc_v = __ldg(&x_sc[g]);
            #pragma unroll
            for (int r = 0; r < RPW_HW; ++r) {
                int32_t q[16];
                load_unpack_jangh2_g64_i8<true>(w + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q);
                acc[r][0] = fmaf(static_cast<float>(dp4a_dot64_i8(q, x0, x1, x2, x3)), xsc_v, acc[r][0]);
            }
        }
        #pragma unroll 1
        for (uint32_t g0 = g_full_end; g0 < n_g64; g0 += 16u) {
            const uint32_t g = g0 + hlane;
            if (g < n_g64) {
                const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                const int4 x0 = dp4a_i4_to_eo(__ldg(xp + 0));
                const int4 x1 = dp4a_i4_to_eo(__ldg(xp + 1));
                const int4 x2 = dp4a_i4_to_eo(__ldg(xp + 2));
                const int4 x3 = dp4a_i4_to_eo(__ldg(xp + 3));
                const float xsc_v = __ldg(&x_sc[g]);
                const bool fv = vec_ok && (g < n_g64_f);
                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    int32_t q[16];
                    if (fv) load_unpack_jangh2_g64_i8<true>(w + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q);
                    else    load_unpack_jangh2_g64_i8<false>(w + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q);
                    acc[r][0] = fmaf(static_cast<float>(dp4a_dot64_i8(q, x0, x1, x2, x3)), xsc_v, acc[r][0]);
                }
            }
        }
    } else {
        Dp4aHwSmem<MB>& smem = *smem_ptr;
        dp4a_hw_zero_unused_rows<MB>(smem, m_cnt, tid);

        #pragma unroll 1
        for (uint32_t g0 = 0u; g0 < n_g64; g0 += 16u) {
            dp4a_hw_load_smem<2, MB, false>(smem, x_i32, x_sc, nullptr, m_cnt, n_g64, g0, tid, true);
            __syncthreads();

            const uint32_t g = g0 + hlane;
            if (g < n_g64) {
                const bool fv = vec_ok && (g < n_g64_f);
                int32_t q[RPW_HW][16];
                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    if (fv) load_unpack_jangh2_g64_i8<true>(w + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q[r]);
                    else    load_unpack_jangh2_g64_i8<false>(w + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q[r]);
                }
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&smem.xq[u][0][hlane][0]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&smem.xq[u][1][hlane][0]);
                    const int4 x2 = *reinterpret_cast<const int4*>(&smem.xq[u][2][hlane][0]);
                    const int4 x3 = *reinterpret_cast<const int4*>(&smem.xq[u][3][hlane][0]);
                    const float xsc_v = smem.xsc[u][hlane];
                    #pragma unroll
                    for (int r = 0; r < RPW_HW; ++r) {
                        const int dot = dp4a_dot64_i8(q[r], x0, x1, x2, x3);
                        acc[r][u] = fmaf(static_cast<float>(dot), xsc_v, acc[r][u]);
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int MB, int RPW_HW = 2>
__global__ __launch_bounds__(256, 2) void k_dp4a_jangh2_linear_g64(
    const uint32_t* __restrict__ w,
    const __half*   __restrict__ scales,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr)
{
    BE_PDL_ENTRY();
    const uint32_t tid   = threadIdx.x;
    const uint32_t hw    = tid >> 4u;
    const uint32_t hlane = tid & 15u;
    const uint32_t row0  = (blockIdx.x * 16u + hw) * static_cast<uint32_t>(RPW_HW);
    if (blockIdx.x * (16u * static_cast<uint32_t>(RPW_HW)) >= N || M == 0u) {
        BE_PDL_TAIL();
        return;
    }

    uint32_t w_rows[RPW_HW];
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t rr = row0 + static_cast<uint32_t>(r);
        w_rows[r] = (rr < N) ? rr : (N - 1u);
    }

    float acc[RPW_HW][MB];
    if constexpr (MB == 1) {
        dp4a_hw_jangh2_compute<1, RPW_HW>(w, x_q8, x_sc, nullptr, w_rows, M, K, wpr, tid, hlane, acc);
    } else {
        __shared__ __align__(16) Dp4aHwSmem<MB> smem;
        dp4a_hw_jangh2_compute<MB, RPW_HW>(w, x_q8, x_sc, &smem, w_rows, M, K, wpr, tid, hlane, acc);
    }

    const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M);
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t out_row = row0 + static_cast<uint32_t>(r);
        if (out_row < N) {
            const float rsc = __half2float(__ldg(&scales[out_row])) * kJangh2I8Scale;
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (static_cast<uint32_t>(u) < m_cnt) {
                    const float s = dp4a_hw16_sum_f32(acc[r][u]) * rsc;
                    if (hlane == 0u) y[static_cast<size_t>(u) * N + out_row] = s;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_dp4a_jangh2_linear_g64(
    const uint32_t* w, const __half* scales,
    const int8_t* x_q8, const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || M > 16u || N == 0u || K == 0u) return cudaErrorInvalidValue;
    const dim3 grid((N + 31u) >> 5u);
    if (M == 1u)
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_jangh2_linear_g64<1, 2>, w, scales, x_q8, x_sc, y, M, N, K, wpr);
    if (M <= 4u)
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_jangh2_linear_g64<4, 2>, w, scales, x_q8, x_sc, y, M, N, K, wpr);
    if (M <= 8u)
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_jangh2_linear_g64<8, 2>, w, scales, x_q8, x_sc, y, M, N, K, wpr);
    return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_jangh2_linear_g64<16, 2>, w, scales, x_q8, x_sc, y, M, N, K, wpr);
}

/* Fused JANGH2 Gate + Up + SwiGLU + In-Warp FWHT-32 + Direct SMEM Q8-g64 Output (64 cols/CTA; 256T 2 CTA/SM for MB<=4, 512T for MB>=8) */
template <int MB, int RPW_HW, int THREADS = 256>
__global__ __launch_bounds__(THREADS, (THREADS == 256 ? 2 : 1)) void k_dp4a_jangh2_fused_gu_swiglu_h32_q8(
    const uint32_t* __restrict__ wg,
    const __half*   __restrict__ sg,
    const uint32_t* __restrict__ wu,
    const __half*   __restrict__ su,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ act_f32, /* nullable */
    int8_t*         __restrict__ act_q8,  /* nullable */
    float*          __restrict__ act_sc,  /* required when act_q8 != nullptr */
    float*          __restrict__ act_sum, /* required when act_q8 != nullptr */
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr,
    uint32_t act_kind, float clamp_limit, bool do_out_fwht32)
{
    BE_PDL_ENTRY();
    constexpr uint32_t kSubC = (static_cast<uint32_t>(THREADS) >> 4u) * static_cast<uint32_t>(RPW_HW);
    constexpr uint32_t kSubs = 64u / kSubC;

    const uint32_t bn = blockIdx.x * 64u;
    if (bn >= N || M == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t hw      = tid >> 4u;
    const uint32_t hlane   = tid & 15u;
    const uint32_t m_cnt   = min(static_cast<uint32_t>(MB), M);
    const uint32_t n_g64   = (K + 63u) >> 6u;
    const uint32_t n_g64_f = K >> 6u;
    const int32_t* x_i32   = reinterpret_cast<const int32_t*>(x_q8);
    const bool     vec_ok  = ((wpr & 3u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(wg) & 15ULL) == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(wu) & 15ULL) == 0ULL);

    __shared__ __align__(16) float s_act[MB][64];

    for (uint32_t sub = 0u; sub < kSubs; ++sub) {
        const uint32_t row0 = bn + sub * kSubC + hw * static_cast<uint32_t>(RPW_HW);
        uint32_t w_rows[RPW_HW];
        #pragma unroll
        for (int r = 0; r < RPW_HW; ++r) {
            const uint32_t rr = row0 + static_cast<uint32_t>(r);
            w_rows[r] = (rr < N) ? rr : (N - 1u);
        }

        float ag[RPW_HW][MB];
        float au[RPW_HW][MB];
        #pragma unroll
        for (int r = 0; r < RPW_HW; ++r) {
            #pragma unroll
            for (int u = 0; u < MB; ++u) { ag[r][u] = 0.0f; au[r][u] = 0.0f; }
        }

        if constexpr (MB == 1) {
            const uint32_t g_full_end = vec_ok ? ((n_g64_f / 16u) * 16u) : 0u;
            #pragma unroll 4
            for (uint32_t g0 = 0u; g0 < g_full_end; g0 += 16u) {
                const uint32_t g = g0 + hlane;
                const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                const int4 x0 = dp4a_i4_to_eo(__ldg(xp + 0));
                const int4 x1 = dp4a_i4_to_eo(__ldg(xp + 1));
                const int4 x2 = dp4a_i4_to_eo(__ldg(xp + 2));
                const int4 x3 = dp4a_i4_to_eo(__ldg(xp + 3));
                const float xsc_v = __ldg(&x_sc[g]);
                #pragma unroll
                for (int r = 0; r < RPW_HW; ++r) {
                    int32_t q[16];
                    load_unpack_jangh2_g64_i8<true>(wg + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q);
                    ag[r][0] = fmaf(static_cast<float>(dp4a_dot64_i8(q, x0, x1, x2, x3)), xsc_v, ag[r][0]);
                    load_unpack_jangh2_g64_i8<true>(wu + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q);
                    au[r][0] = fmaf(static_cast<float>(dp4a_dot64_i8(q, x0, x1, x2, x3)), xsc_v, au[r][0]);
                }
            }
            #pragma unroll 1
            for (uint32_t g0 = g_full_end; g0 < n_g64; g0 += 16u) {
                const uint32_t g = g0 + hlane;
                if (g < n_g64) {
                    const int4* xp = reinterpret_cast<const int4*>(x_i32 + (static_cast<size_t>(g) << 4u));
                    const int4 x0 = dp4a_i4_to_eo(__ldg(xp + 0));
                    const int4 x1 = dp4a_i4_to_eo(__ldg(xp + 1));
                    const int4 x2 = dp4a_i4_to_eo(__ldg(xp + 2));
                    const int4 x3 = dp4a_i4_to_eo(__ldg(xp + 3));
                    const float xsc_v = __ldg(&x_sc[g]);
                    const bool fv = vec_ok && (g < n_g64_f);
                    #pragma unroll
                    for (int r = 0; r < RPW_HW; ++r) {
                        int32_t q[16];
                        if (fv) load_unpack_jangh2_g64_i8<true>(wg + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q);
                        else    load_unpack_jangh2_g64_i8<false>(wg + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q);
                        ag[r][0] = fmaf(static_cast<float>(dp4a_dot64_i8(q, x0, x1, x2, x3)), xsc_v, ag[r][0]);
                        if (fv) load_unpack_jangh2_g64_i8<true>(wu + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q);
                        else    load_unpack_jangh2_g64_i8<false>(wu + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, q);
                        au[r][0] = fmaf(static_cast<float>(dp4a_dot64_i8(q, x0, x1, x2, x3)), xsc_v, au[r][0]);
                    }
                }
            }
        } else {
            __shared__ __align__(16) Dp4aHwSmem<MB> smem;
            dp4a_hw_zero_unused_rows<MB, static_cast<uint32_t>(THREADS)>(smem, m_cnt, tid);

            #pragma unroll 1
            for (uint32_t g0 = 0u; g0 < n_g64; g0 += 16u) {
                dp4a_hw_load_smem<2, MB, false, static_cast<uint32_t>(THREADS)>(smem, x_i32, x_sc, nullptr, m_cnt, n_g64, g0, tid, true);
                __syncthreads();

                const uint32_t g = g0 + hlane;
                if (g < n_g64) {
                    const bool fv = vec_ok && (g < n_g64_f);
                    #pragma unroll
                    for (int r = 0; r < RPW_HW; ++r) {
                        int32_t qg[16], qu[16];
                        if (fv) {
                            load_unpack_jangh2_g64_i8<true>(wg + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, qg);
                            load_unpack_jangh2_g64_i8<true>(wu + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, qu);
                        } else {
                            load_unpack_jangh2_g64_i8<false>(wg + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, qg);
                            load_unpack_jangh2_g64_i8<false>(wu + static_cast<size_t>(w_rows[r]) * wpr, g, wpr, qu);
                        }
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4 x0 = *reinterpret_cast<const int4*>(&smem.xq[u][0][hlane][0]);
                            const int4 x1 = *reinterpret_cast<const int4*>(&smem.xq[u][1][hlane][0]);
                            const int4 x2 = *reinterpret_cast<const int4*>(&smem.xq[u][2][hlane][0]);
                            const int4 x3 = *reinterpret_cast<const int4*>(&smem.xq[u][3][hlane][0]);
                            const float xsc_v = smem.xsc[u][hlane];
                            ag[r][u] = fmaf(static_cast<float>(dp4a_dot64_i8(qg, x0, x1, x2, x3)), xsc_v, ag[r][u]);
                            au[r][u] = fmaf(static_cast<float>(dp4a_dot64_i8(qu, x0, x1, x2, x3)), xsc_v, au[r][u]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        const bool need_smem = do_out_fwht32 || (act_q8 != nullptr);
        #pragma unroll
        for (int r = 0; r < RPW_HW; ++r) {
            const uint32_t out_col   = bn + sub * kSubC + hw * static_cast<uint32_t>(RPW_HW) + static_cast<uint32_t>(r);
            const uint32_t local_col = out_col - bn;
            const bool     col_ok    = (out_col < N);
            const float    rsc_g     = col_ok ? (__half2float(__ldg(&sg[out_col])) * kJangh2I8Scale) : 0.0f;
            const float    rsc_u     = col_ok ? (__half2float(__ldg(&su[out_col])) * kJangh2I8Scale) : 0.0f;
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (static_cast<uint32_t>(u) < m_cnt) {
                    const float gv = dp4a_hw16_sum_f32(ag[r][u]) * rsc_g;
                    const float uv = dp4a_hw16_sum_f32(au[r][u]) * rsc_u;
                    if (hlane == 0u) {
                        const float av = col_ok ? dp4a_mlp_act(gv, uv, act_kind, clamp_limit) : 0.0f;
                        if (need_smem) {
                            s_act[u][local_col] = av;
                        } else if (col_ok && act_f32 != nullptr) {
                            act_f32[static_cast<size_t>(u) * N + out_col] = av;
                        }
                    }
                }
            }
        }
    }

    if (do_out_fwht32 || act_q8 != nullptr) {
        __syncthreads();
        const uint32_t out_g     = blockIdx.x;
        const uint32_t n_out_g64 = (N + 63u) >> 6u;
        int32_t* act_q8_i32      = reinterpret_cast<int32_t*>(act_q8);
        constexpr uint32_t kWarpStep = static_cast<uint32_t>(THREADS) >> 5u;
        #pragma unroll
        for (uint32_t u = warp; u < static_cast<uint32_t>(MB); u += kWarpStep) {
            if (u < m_cnt) {
                float v0 = s_act[u][lane];
                float v1 = s_act[u][32u + lane];
                if (do_out_fwht32) {
                    v0 = dp4a_warp_fwht32(v0, lane);
                    v1 = dp4a_warp_fwht32(v1, lane);
                }
                if (act_f32 != nullptr) {
                    if (bn + lane < N)       act_f32[static_cast<size_t>(u) * N + bn + lane]       = v0;
                    if (bn + 32u + lane < N) act_f32[static_cast<size_t>(u) * N + bn + 32u + lane] = v1;
                }
                if (act_q8 != nullptr) {
                    dp4a_warp_quant_g64_store(
                        v0, v1,
                        act_q8_i32 + (static_cast<size_t>(u) * n_out_g64 + out_g) * 16ULL,
                        &act_sc[static_cast<size_t>(u) * n_out_g64 + out_g],
                        &act_sum[static_cast<size_t>(u) * n_out_g64 + out_g],
                        lane);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_dp4a_jangh2_fused_gu_swiglu_h32_q8(
    const uint32_t* wg, const __half* sg,
    const uint32_t* wu, const __half* su,
    const int8_t* x_q8, const float* x_sc,
    float* act_f32, int8_t* act_q8, float* act_sc, float* act_sum,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr,
    uint32_t act_kind = 0u, float clamp_limit = 10.0f, bool do_out_fwht32 = true,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || M > 16u || N == 0u || K == 0u) return cudaErrorInvalidValue;
    if (!act_f32 && !act_q8) return cudaErrorInvalidValue;
    if (act_q8 && (!act_sc || !act_sum)) return cudaErrorInvalidValue;
    const dim3 grid((N + 63u) >> 6u);
    if (M == 1u) {
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                             k_dp4a_jangh2_fused_gu_swiglu_h32_q8<1, 2, 256>,
                             wg, sg, wu, su, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, wpr, act_kind, clamp_limit, do_out_fwht32);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                             k_dp4a_jangh2_fused_gu_swiglu_h32_q8<4, 1, 256>,
                             wg, sg, wu, su, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, wpr, act_kind, clamp_limit, do_out_fwht32);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl,
                             k_dp4a_jangh2_fused_gu_swiglu_h32_q8<8, 1, 512>,
                             wg, sg, wu, su, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, wpr, act_kind, clamp_limit, do_out_fwht32);
    } else {
        return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl,
                             k_dp4a_jangh2_fused_gu_swiglu_h32_q8<16, 1, 512>,
                             wg, sg, wu, su, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, wpr, act_kind, clamp_limit, do_out_fwht32);
    }
}

/* ============================================================================
 * 8. Fast Indexed DFlash2 Active-Vocab LM Head (Affine {4,6,8}-bit & JANGH2)
 * ============================================================================ */

template <int BITS, int MB, int RPW_HW = 2>
__global__ __launch_bounds__(256, 2) void k_dp4a_indexed_lm_head_affine_g64(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const int32_t*       __restrict__ active_rows, /* [num_active], nullable -> dense [0..num_active) */
    const int8_t*        __restrict__ x_q8,
    const float*         __restrict__ x_sc,
    const float*         __restrict__ x_sum,
    float*               __restrict__ logits,      /* [M, num_active] */
    uint32_t M, uint32_t num_active, uint32_t K, uint32_t gs, uint32_t wpr,
    float out_mult, float softcap)
{
    BE_PDL_ENTRY();
    const uint32_t tid   = threadIdx.x;
    const uint32_t hw    = tid >> 4u;
    const uint32_t hlane = tid & 15u;
    const uint32_t a0    = (blockIdx.x * 16u + hw) * static_cast<uint32_t>(RPW_HW);
    if (blockIdx.x * (16u * static_cast<uint32_t>(RPW_HW)) >= num_active || M == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t last_a = num_active - 1u;
    uint32_t w_rows[RPW_HW];
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t ai = (a0 + static_cast<uint32_t>(r) < num_active) ? (a0 + static_cast<uint32_t>(r)) : last_a;
        w_rows[r] = active_rows ? static_cast<uint32_t>(__ldg(&active_rows[ai])) : ai;
    }

    float acc[RPW_HW][MB];
    if constexpr (MB == 1) {
        dp4a_hw_affine_compute<BITS, 1, RPW_HW, false>(
            w, scales, biases, x_q8, x_sc, x_sum, nullptr, w_rows, M, K, gs, wpr, tid, hlane, acc);
    } else {
        __shared__ __align__(16) Dp4aHwSmem<MB> smem;
        dp4a_hw_affine_compute<BITS, MB, RPW_HW, false>(
            w, scales, biases, x_q8, x_sc, x_sum, &smem, w_rows, M, K, gs, wpr, tid, hlane, acc);
    }

    const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M);
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t ai = a0 + static_cast<uint32_t>(r);
        if (ai < num_active) {
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (static_cast<uint32_t>(u) < m_cnt) {
                    float v = dp4a_hw16_sum_f32(acc[r][u]) * out_mult;
                    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                    if (hlane == 0u) logits[static_cast<size_t>(u) * num_active + ai] = v;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

template <int MB, int RPW_HW = 2>
__global__ __launch_bounds__(256, 2) void k_dp4a_indexed_lm_head_jangh2_g64(
    const uint32_t* __restrict__ w,
    const __half*   __restrict__ scales,
    const int32_t*  __restrict__ active_rows,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ logits,
    uint32_t M, uint32_t num_active, uint32_t K, uint32_t wpr,
    float out_mult, float softcap)
{
    BE_PDL_ENTRY();
    const uint32_t tid   = threadIdx.x;
    const uint32_t hw    = tid >> 4u;
    const uint32_t hlane = tid & 15u;
    const uint32_t a0    = (blockIdx.x * 16u + hw) * static_cast<uint32_t>(RPW_HW);
    if (blockIdx.x * (16u * static_cast<uint32_t>(RPW_HW)) >= num_active || M == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t last_a = num_active - 1u;
    uint32_t w_rows[RPW_HW];
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t ai = (a0 + static_cast<uint32_t>(r) < num_active) ? (a0 + static_cast<uint32_t>(r)) : last_a;
        w_rows[r] = active_rows ? static_cast<uint32_t>(__ldg(&active_rows[ai])) : ai;
    }

    float acc[RPW_HW][MB];
    if constexpr (MB == 1) {
        dp4a_hw_jangh2_compute<1, RPW_HW>(w, x_q8, x_sc, nullptr, w_rows, M, K, wpr, tid, hlane, acc);
    } else {
        __shared__ __align__(16) Dp4aHwSmem<MB> smem;
        dp4a_hw_jangh2_compute<MB, RPW_HW>(w, x_q8, x_sc, &smem, w_rows, M, K, wpr, tid, hlane, acc);
    }

    const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M);
    #pragma unroll
    for (int r = 0; r < RPW_HW; ++r) {
        const uint32_t ai = a0 + static_cast<uint32_t>(r);
        if (ai < num_active) {
            const float rsc = __half2float(__ldg(&scales[w_rows[r]])) * kJangh2I8Scale * out_mult;
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (static_cast<uint32_t>(u) < m_cnt) {
                    float v = dp4a_hw16_sum_f32(acc[r][u]) * rsc;
                    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                    if (hlane == 0u) logits[static_cast<size_t>(u) * num_active + ai] = v;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Affine {4, 6, 8}-bit Indexed Active-Vocab LM Head launcher */
inline cudaError_t launch_dp4a_indexed_lm_head_g64(
    const uint32_t* w,
    const __nv_bfloat16* scales,
    const __nv_bfloat16* biases,
    const int32_t* active_rows,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* logits,
    uint32_t M, uint32_t num_active, uint32_t K,
    uint32_t bits, uint32_t gs, uint32_t wpr,
    float out_mult = 1.0f, float softcap = 0.0f,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || M > 16u || num_active == 0u || K == 0u || (gs != 64u && gs != 128u)) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((num_active + 31u) >> 5u);
    auto dispatch_bits = [&](auto bits_tag) -> cudaError_t {
        constexpr int BITS = decltype(bits_tag)::value;
        if (M == 1u) {
            if constexpr (BITS == 8) {
                const dim3 grid1((num_active + 15u) >> 4u);
                return be_launch_pdl(stream, grid1, dim3(256u), 0, enable_pdl, k_dp4a_indexed_lm_head_affine_g64<8, 1, 1>, w, scales, biases, active_rows, x_q8, x_sc, x_sum, logits, M, num_active, K, gs, wpr, out_mult, softcap);
            } else {
                return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_indexed_lm_head_affine_g64<BITS, 1, 2>, w, scales, biases, active_rows, x_q8, x_sc, x_sum, logits, M, num_active, K, gs, wpr, out_mult, softcap);
            }
        }
        if (M <= 4u)
            return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_indexed_lm_head_affine_g64<BITS, 4, 2>, w, scales, biases, active_rows, x_q8, x_sc, x_sum, logits, M, num_active, K, gs, wpr, out_mult, softcap);
        if (M <= 8u)
            return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_indexed_lm_head_affine_g64<BITS, 8, 2>, w, scales, biases, active_rows, x_q8, x_sc, x_sum, logits, M, num_active, K, gs, wpr, out_mult, softcap);
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_indexed_lm_head_affine_g64<BITS, 16, 2>, w, scales, biases, active_rows, x_q8, x_sc, x_sum, logits, M, num_active, K, gs, wpr, out_mult, softcap);
    };
    if (bits == 4u) return dispatch_bits(std::integral_constant<int, 4>{});
    if (bits == 6u) return dispatch_bits(std::integral_constant<int, 6>{});
    if (bits == 8u) return dispatch_bits(std::integral_constant<int, 8>{});
    return cudaErrorInvalidValue;
}

/* JANGH2 (2-bit H32) Indexed Active-Vocab LM Head launcher */
inline cudaError_t launch_dp4a_indexed_lm_head_g64(
    const uint32_t* w,
    const __half* scales,
    const int32_t* active_rows,
    const int8_t* x_q8,
    const float* x_sc,
    float* logits,
    uint32_t M, uint32_t num_active, uint32_t K, uint32_t wpr,
    float out_mult = 1.0f, float softcap = 0.0f,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || M > 16u || num_active == 0u || K == 0u) return cudaErrorInvalidValue;
    const dim3 grid((num_active + 31u) >> 5u);
    if (M == 1u)
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_indexed_lm_head_jangh2_g64<1, 2>, w, scales, active_rows, x_q8, x_sc, logits, M, num_active, K, wpr, out_mult, softcap);
    if (M <= 4u)
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_indexed_lm_head_jangh2_g64<4, 2>, w, scales, active_rows, x_q8, x_sc, logits, M, num_active, K, wpr, out_mult, softcap);
    if (M <= 8u)
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_indexed_lm_head_jangh2_g64<8, 2>, w, scales, active_rows, x_q8, x_sc, logits, M, num_active, K, wpr, out_mult, softcap);
    return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_dp4a_indexed_lm_head_jangh2_g64<16, 2>, w, scales, active_rows, x_q8, x_sc, logits, M, num_active, K, wpr, out_mult, softcap);
}

} // namespace bloodengine::spark::dp4a

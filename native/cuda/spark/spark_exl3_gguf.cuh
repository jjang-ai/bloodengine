/*
 * spark_exl3_gguf.cuh — Clean-room, self-contained GB10 (sm_121a) CUDA kernels for:
 *   1. Native Compressed GPU EXL3 (`namespace bloodengine::spark::exl3`):
 *        - Register-only bit-exact QTIP / MCG / MUL1 codebook decode (0 LUT DRAM)
 *        - 7-stage FWHT-128 + pre/post diagonal sign/scale (`launch_exl3_fwht128_scale`)
 *          with full padded-dim support (`D_out < D_pad` / `D_in < D_pad`, e.g. lm_head 202048 < 202112)
 *        - Native compressed Trellis MatVec / MatMul for M=1..16+ (`launch_exl3_trellis_gemv`)
 *          with literal 0-ULP invariance across M=1 == M=4 == M=8 == M=16 == M>16
 *        - Superblock 128x128 GPU EXL3 -> BF16 (`launch_exl3_decode_tile_bf16`) and
 *          zero-scratch 2-pass GPU EXL3 -> Row-FP8 E4M3 (`launch_exl3_dequant_to_fp8`)
 *   2. High-Speed M=1..16+ Quantized-Activation DP4A GGUF Decode (`namespace bloodengine::spark::gguf_dp4a`):
 *        - Q8-g32 activation quantizer (`launch_gguf_quant_x_q8_g32`)
 *        - Single-weight-pass 0-ULP M=1..16+ DP4A kernels for Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
 *          IQ3_S, IQ4_XS, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, and MXFP4
 *        - Fused Gate + Up + SwiGLU/GeGLU + direct SMEM Q8-g32 output for Q4_K and Q6_K
 *
 * Compilation & Safety Contract:
 *   - Compiles cleanly WITHOUT `--use_fast_math` under `-gencode arch=compute_121a,code=sm_121a -O3 -Werror=all-warnings`
 *   - 0 warnings, 0 bytes stack frame, 0 bytes register spills, 0 STL/LDL local-mem ops, 0 odd-UR LDGSTS
 *   - Zero `I2F` in EXL3 trellis codebook decode (IEEE-754 magic-bias `__dp4a(..., 0x4B000000u)` + `fmaf`)
 *   - Zero `__half2` arithmetic anywhere in the file (100% FP32 activations; BOS-spike immune)
 *   - Strict single-exit Programmatic Dependent Launch (`BE_PDL_ENTRY()` / `BE_PDL_TAIL()` + `be_launch_pdl`)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(__CUDACC__) && (defined(BE_HAS_CUBLASLT) || __has_include(<cublasLt.h>))
#include <cublasLt.h>
#define BE_EXL3_HAS_CUBLASLT 1
#else
#define BE_EXL3_HAS_CUBLASLT 0
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                                  \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
    } while (0)
#define BE_PDL_TAIL()                                                   \
    do {                                                                \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define BE_PDL_ENTRY() do {} while (0)
#define BE_PDL_TAIL()  do {} while (0)
#endif
#endif

namespace bloodengine::spark::exl3_gguf_detail {

template <typename KernelFn, typename... Args>
inline cudaError_t launch_pdl_impl(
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

/* Non-volatile streaming L1::no_allocate loads (enables ptxas multi-load hoisting on sm_100+/sm_121a) */
static __device__ __forceinline__ uint16_t ld_stream_u16(const uint16_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t out;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];"
        : "=h"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
        : "=r"(out) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint2 ld_stream_u2(const uint2* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint2 out;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
        : "=r"(out.x), "=r"(out.y) : "l"(base + idx));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint4 ld_stream_u4(const uint4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint4 ld_stream_u4_l256(const uint4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

/* Streaming 16B load safe for 2-byte aligned GGUF blocks (Q4_0 / Q8_0 / IQ4_NL / Q6_K) */
static __device__ __forceinline__ uint4 ld_stream_u4_align2(const void* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if ((addr & 15ULL) == 0ULL) {
        return ld_stream_u4(reinterpret_cast<const uint4*>(p), 0);
    }
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(addr & ~3ULL);
    const uint32_t w0 = ld_stream_u32(p4, 0);
    const uint32_t w1 = ld_stream_u32(p4, 1);
    const uint32_t w2 = ld_stream_u32(p4, 2);
    const uint32_t w3 = ld_stream_u32(p4, 3);
    if ((addr & 3ULL) == 0ULL) {
        return make_uint4(w0, w1, w2, w3);
    }
    const uint32_t w4 = ld_stream_u32(p4, 4);
    return make_uint4(
        __byte_perm(w0, w1, 0x5432u),
        __byte_perm(w1, w2, 0x5432u),
        __byte_perm(w2, w3, 0x5432u),
        __byte_perm(w3, w4, 0x5432u));
}

/* Read 16B from 2B-aligned byte offset inside a uint32_t SMEM buffer (0 global loads!) */
static __device__ __forceinline__ uint4 smem_read_u4_align2(const uint32_t* s_u32, uint32_t byte_off) {
    const uint32_t wi = byte_off >> 2u;
    const uint32_t w0 = s_u32[wi + 0u];
    const uint32_t w1 = s_u32[wi + 1u];
    const uint32_t w2 = s_u32[wi + 2u];
    const uint32_t w3 = s_u32[wi + 3u];
    if ((byte_off & 2u) == 0u) {
        return make_uint4(w0, w1, w2, w3);
    }
    const uint32_t w4 = s_u32[wi + 4u];
    return make_uint4(
        __byte_perm(w0, w1, 0x5432u),
        __byte_perm(w1, w2, 0x5432u),
        __byte_perm(w2, w3, 0x5432u),
        __byte_perm(w3, w4, 0x5432u));
}

/* Read 16B from arbitrary 1B-aligned byte offset inside a uint32_t SMEM buffer (for 17B MXFP4) */
static __device__ __forceinline__ uint4 smem_read_u4_align1(const uint32_t* s_u32, uint32_t byte_off) {
    const uint32_t wi = byte_off >> 2u;
    const uint32_t sh = (byte_off & 3u) << 3u;
    const uint32_t w0 = s_u32[wi + 0u];
    const uint32_t w1 = s_u32[wi + 1u];
    const uint32_t w2 = s_u32[wi + 2u];
    const uint32_t w3 = s_u32[wi + 3u];
    if (sh == 0u) {
        return make_uint4(w0, w1, w2, w3);
    }
    const uint32_t w4 = s_u32[wi + 4u];
    return make_uint4(
        __funnelshift_r(w0, w1, sh),
        __funnelshift_r(w1, w2, sh),
        __funnelshift_r(w2, w3, sh),
        __funnelshift_r(w3, w4, sh));
}

/* Read 8B from arbitrary 1B-aligned byte offset inside a uint32_t SMEM buffer (for 25B MXFP6 e2m3) */
static __device__ __forceinline__ uint2 smem_read_u2_align1(const uint32_t* s_u32, uint32_t byte_off) {
    const uint32_t wi = byte_off >> 2u;
    const uint32_t sh = (byte_off & 3u) << 3u;
    const uint32_t w0 = s_u32[wi + 0u];
    const uint32_t w1 = s_u32[wi + 1u];
    if (sh == 0u) {
        return make_uint2(w0, w1);
    }
    const uint32_t w2 = s_u32[wi + 2u];
    return make_uint2(
        __funnelshift_r(w0, w1, sh),
        __funnelshift_r(w1, w2, sh));
}

static __device__ __forceinline__ uint32_t smem_read_u32_align2(const uint32_t* s_u32, uint32_t byte_off) {
    const uint32_t wi = byte_off >> 2u;
    const uint32_t w0 = s_u32[wi];
    if ((byte_off & 2u) == 0u) return w0;
    return __byte_perm(w0, s_u32[wi + 1u], 0x5432u);
}

static __device__ __forceinline__ uint16_t smem_read_u16_align2(const uint32_t* s_u32, uint32_t byte_off) {
    const uint32_t w = s_u32[byte_off >> 2u];
    return static_cast<uint16_t>((byte_off & 2u) ? (w >> 16u) : (w & 0xFFFFu));
}

static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

static __device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ uint32_t f32_to_fp8_e4m3_u32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(r) : "f"(v), "f"(0.0f));
    return r & 0xFFu;
#else
    __nv_fp8_e4m3 f(fminf(fmaxf(v, -448.0f), 448.0f));
    uint8_t u = 0;
    memcpy(&u, &f, 1);
    return static_cast<uint32_t>(u);
#endif
}

static __device__ __forceinline__ uint32_t pack4_fp8_e4m3(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(lo) : "f"(a), "f"(b));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(hi) : "f"(c), "f"(d));
    return lo | (hi << 16u);
#else
    return f32_to_fp8_e4m3_u32(a)
         | (f32_to_fp8_e4m3_u32(b) << 8u)
         | (f32_to_fp8_e4m3_u32(c) << 16u)
         | (f32_to_fp8_e4m3_u32(d) << 24u);
#endif
}

static __device__ __forceinline__ float sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

static __device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static __device__ __forceinline__ float eval_mlp_act(
    float g, float u, uint32_t act_kind, float clamp_limit)
{
    if (act_kind == 0u) return silu_f32(g) * u;
    if (act_kind == 1u) return gelu_tanh_f32(g) * u;
    const float gc = fminf(g, clamp_limit);
    const float uc = fminf(fmaxf(u, -clamp_limit), clamp_limit);
    return silu_f32(gc) * uc;
}

} // namespace bloodengine::spark::exl3_gguf_detail

/* ============================================================================
 * SUBSYSTEM 1: Native Compressed GPU EXL3 (`namespace bloodengine::spark::exl3`)
 * ============================================================================ */

namespace bloodengine::spark::exl3 {

using namespace bloodengine::spark::exl3_gguf_detail;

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
    return launch_pdl_impl(stream, grid, block, shared_mem_bytes, enable_pdl, kernel, args...);
}

/* ----------------------------------------------------------------------------
 * 1.1 Pure-Register Bit-Exact EXL3 Codebook Decode (ZERO LUT DRAM, ZERO I2F, ZERO __half2!)
 *     Matches host EXL3 codebook definition bit-for-bit across all 65,536 states:
 *       variant 0 = QTIP: p = x * 89226354u + 64248484u
 *       variant 1 = MCG:  p = x * 0xcbac1fedu
 *       variant 2 = MUL1: p = x * 0x83dcd12du, s = sum_bytes(p) in [0, 1020],
 *                         fp16((1024 + s) * fp16(0x1eee) + fp16(0xc931))
 *
 *     Zero-I2F MUL1 identity (exact IEEE-754 algebra, 0/65536 bit diffs in FP32 and FP16):
 *       biased_bits = __dp4a(p, 0x01010101u, 0x4B000000u) == (0x4B000000u | s)
 *       __uint_as_float(biased_bits) == (float)(8388608 + s) with 0 I2F instructions!
 *       (8388608 + s) * (887 / 2^17) - (3633373 / 64)
 *         == (1024 + s) * (887 / 2^17) - (1329 / 128)
 *         == (1024 + s) * fp16(0x1eee) + fp16(0xc931)
 *       Both 887/2^17 = 0.00676727294921875f (0x3bddc000) and -3633373/64 = -56771.453125f
 *       (0xc75dc374) are exact FP32 constants and the exact value fits in <= 19 significand bits.
 * ---------------------------------------------------------------------------- */
static __device__ __forceinline__ float exl3_decode_pair_fp16_sum_f32(uint32_t h) {
    /* Stored codebook fp16 pair strictly in (-2, +2); decode to FP32 before summing (zero __half2). */
    const float f0 = fp16_bits_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
    const float f1 = fp16_bits_to_f32(static_cast<uint16_t>(h >> 16u));
    return __half2float(__float2half_rn(f0 + f1));
}

static __device__ __forceinline__ float exl3_decode_mul1_f32(uint32_t x) {
    const uint32_t p = x * 0x83dcd12du;
    const uint32_t biased_bits = __dp4a(p, 0x01010101u, 0x4B000000u);
    const float v = fmaf(__uint_as_float(biased_bits), 0.00676727294921875f, -56771.453125f);
    return __half2float(__float2half_rn(v));
}

static __device__ __forceinline__ void exl3_decode_mul1_pair_f32(
    uint16_t st0, uint16_t st1, float& w0, float& w1)
{
    const uint32_t b0 = __dp4a(static_cast<uint32_t>(st0) * 0x83dcd12du, 0x01010101u, 0x4B000000u);
    const uint32_t b1 = __dp4a(static_cast<uint32_t>(st1) * 0x83dcd12du, 0x01010101u, 0x4B000000u);
    const float v0 = fmaf(__uint_as_float(b0), 0.00676727294921875f, -56771.453125f);
    const float v1 = fmaf(__uint_as_float(b1), 0.00676727294921875f, -56771.453125f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pk;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(pk) : "f"(v0), "f"(v1));
    w0 = fp16_bits_to_f32(static_cast<uint16_t>(pk & 0xFFFFu));
    w1 = fp16_bits_to_f32(static_cast<uint16_t>(pk >> 16u));
#else
    w0 = __half2float(__float2half_rn(v0));
    w1 = __half2float(__float2half_rn(v1));
#endif
}

__device__ __forceinline__ float exl3_decode_codebook(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant <= 1u) {
        const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
        const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        return exl3_decode_pair_fp16_sum_f32(h);
    } else {
        return exl3_decode_mul1_f32(x);
    }
}

template <uint32_t VARIANT>
static __device__ __forceinline__ float exl3_decode_codebook_t(uint16_t state) {
    const uint32_t x = static_cast<uint32_t>(state);
    if constexpr (VARIANT == 0u) {
        const uint32_t h = ((x * 89226354u + 64248484u) & 0x8fff8fffu) ^ 0x3b603b60u;
        return exl3_decode_pair_fp16_sum_f32(h);
    } else if constexpr (VARIANT == 1u) {
        const uint32_t h = ((x * 0xcbac1fedu) & 0x8fff8fffu) ^ 0x3b603b60u;
        return exl3_decode_pair_fp16_sum_f32(h);
    } else {
        return exl3_decode_mul1_f32(x);
    }
}

/* ----------------------------------------------------------------------------
 * 1.2 7-Stage Unnormalized FWHT-128 + Pre/Post Diagonal Scale
 *     - scale_before == true:  out = H_128(x * scale) * extra_mul
 *     - scale_before == false: out = H_128(x) * scale * extra_mul
 *     Supports padded trellis dims (e.g. lm_head N_out=202048 < N_pad=202112):
 *       H_128 runs across all D_pad (multiple of 128) elements;
 *       reads d < D_in (zero-padded for d >= D_in) and writes only d < D_out with stride D_out.
 *     128 threads/CTA (4 warps) per 128-elem block, 5 in-warp shfl_xor + 2 SMEM stages (512B).
 * ---------------------------------------------------------------------------- */
__global__ __launch_bounds__(128, 8) void k_exl3_fwht128_scale(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float*       __restrict__ out,
    uint32_t M, uint32_t D_pad, uint32_t D_in, uint32_t D_out,
    float extra_mul, uint32_t scale_before)
{
    BE_PDL_ENTRY();
    __shared__ float s_buf[128];

    const uint32_t blk  = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = (blk << 7u) + tid;

    if (m < M && (blk << 7u) < D_pad) {
        float v = (d < D_in && d < D_pad) ? x[static_cast<size_t>(m) * D_in + d] : 0.0f;
        if (scale_before != 0u && scale != nullptr && d < D_in && d < D_pad) {
            v *= __ldg(&scale[d]);
        }

        /* Stages 0..4: 5 in-warp butterfly stages (strides 1, 2, 4, 8, 16) */
        #pragma unroll
        for (uint32_t st = 1u; st < 32u; st <<= 1u) {
            const float partner = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(st));
            v = ((lane & st) == 0u) ? (v + partner) : (partner - v);
        }

        /* Stages 5..6: 2 cross-warp stages in 512B SMEM with 1 sync & 0 bank conflicts */
        s_buf[tid] = v;
        __syncthreads();

        const float x0 = s_buf[lane];
        const float x1 = s_buf[32u + lane];
        const float x2 = s_buf[64u + lane];
        const float x3 = s_buf[96u + lane];
        const float a  = ((warp & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
        const float b  = ((warp & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
        v = ((warp & 2u) != 0u) ? (a - b) : (a + b);

        if (d < D_out && d < D_pad) {
            if (scale_before != 0u) {
                v *= extra_mul;
            } else {
                const float sc = scale ? __ldg(&scale[d]) : 1.0f;
                v *= sc * extra_mul;
            }
            out[static_cast<size_t>(m) * D_out + d] = v;
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_exl3_fwht128_scale(
    const float* x,
    const float* scale,
    float* out,
    uint32_t M, uint32_t D_pad,
    float extra_mul,
    bool scale_before,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true,
    uint32_t D_out = 0u,
    uint32_t D_in  = 0u)
{
    if (M == 0u || D_pad == 0u || (D_pad & 127u) != 0u || !x || !out) return cudaErrorInvalidValue;
    const uint32_t d_in  = (D_in  == 0u) ? D_pad : D_in;
    const uint32_t d_out = (D_out == 0u) ? D_pad : D_out;
    if (d_in > D_pad || d_out > D_pad) return cudaErrorInvalidValue;
    const dim3 grid(D_pad >> 7u, M);
    return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl,
                         k_exl3_fwht128_scale,
                         x, scale, out, M, D_pad, d_in, d_out, extra_mul, scale_before ? 1u : 0u);
}

/* ----------------------------------------------------------------------------
 * 1.3 Native Compressed GPU EXL3 Trellis GEMV / GEMM (M = 1..16+, Literal 0-ULP!)
 *
 *   - MB == 1: 128 threads/CTA (1 tn tile x 4 K-warps), #pragma unroll 4 -> ~260 GB/s on GB10!
 *   - MB > 1:  512 threads/CTA (4 adjacent tn tiles x 4 K-warps/tile), vectorized float4 SMEM
 *              staging of 16 tk-tiles (256 floats/row -> 4x fewer barriers & 4x less x_h L2 traffic!).
 *   - Exact identical 4-warp K-split and reduction order across MB in {1,4,8,16} -> literal 0-ULP!
 * ---------------------------------------------------------------------------- */

template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_codebook_pair(
    uint16_t st0, uint16_t st1, float& w0, float& w1)
{
    if constexpr (VARIANT == 2u) {
        exl3_decode_mul1_pair_f32(st0, st1, w0, w1);
    } else {
        w0 = exl3_decode_codebook_t<VARIANT>(st0);
        w1 = exl3_decode_codebook_t<VARIANT>(st1);
    }
}

/* Compile-time single/dual-window 8-state trellis extractor (0 runtime selects, minimal SMEM/SHF!).
 * For BITS2_SPEC in {3, 4}: ALL 8 states fit inside ONE 32-bit window `win0` (2 SMEM loads, 1 SHF)!
 * For BITS2_SPEC in {5, 6, 7}: ALL 8 states fit inside `(win0, win1)` (3 SMEM loads, 2 SHF + const SHF)! */
template <uint32_t BITS2_SPEC>
static __device__ __forceinline__ void exl3_extract_states8_from_smem(
    const uint32_t* __restrict__ st_p,
    uint32_t wi0, uint32_t wi1, uint32_t wi2, uint32_t wi3,
    uint32_t bit0,
    uint16_t (&st)[8])
{
    const uint32_t w0   = st_p[wi0];
    const uint32_t w1   = st_p[wi1];
    const uint32_t win0 = __funnelshift_l(w1, w0, bit0);
    if constexpr (BITS2_SPEC <= 4u) {
        (void)wi2; (void)wi3;
        constexpr uint32_t d0 = ((1u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d1 = ((2u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d2 = ((3u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d3 = ((4u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d4 = ((5u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d5 = ((6u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d6 = ((7u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        constexpr uint32_t d7 = ((8u * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
        st[0] = static_cast<uint16_t>(win0 >> (16u - d0));
        st[1] = static_cast<uint16_t>(win0 >> (16u - d1));
        st[2] = static_cast<uint16_t>(win0 >> (16u - d2));
        st[3] = static_cast<uint16_t>(win0 >> (16u - d3));
        st[4] = static_cast<uint16_t>(win0 >> (16u - d4));
        st[5] = static_cast<uint16_t>(win0 >> (16u - d5));
        st[6] = static_cast<uint16_t>(win0 >> (16u - d6));
        st[7] = static_cast<uint16_t>(win0 >> (16u - d7));
    } else {
        const uint32_t w2   = st_p[wi2];
        const uint32_t win1 = __funnelshift_l(w2, w1, bit0);
        const uint32_t win2 = (BITS2_SPEC > 12u) ? __funnelshift_l(st_p[wi3], w2, bit0) : 0u;
        auto pick = [&](auto j_tag) -> uint16_t {
            constexpr uint32_t j = decltype(j_tag)::value;
            constexpr uint32_t d = (((j + 1u) * BITS2_SPEC) >> 1u) - (BITS2_SPEC >> 1u);
            if constexpr (d <= 16u)      return static_cast<uint16_t>(win0 >> (16u - d));
            else if constexpr (d < 32u)  return static_cast<uint16_t>(__funnelshift_l(win1, win0, d) >> 16u);
            else if constexpr (d <= 48u) return static_cast<uint16_t>(win1 >> (48u - d));
            else                         return static_cast<uint16_t>(__funnelshift_l(win2, win1, d - 32u) >> 16u);
        };
        st[0] = pick(std::integral_constant<uint32_t, 0u>{});
        st[1] = pick(std::integral_constant<uint32_t, 1u>{});
        st[2] = pick(std::integral_constant<uint32_t, 2u>{});
        st[3] = pick(std::integral_constant<uint32_t, 3u>{});
        st[4] = pick(std::integral_constant<uint32_t, 4u>{});
        st[5] = pick(std::integral_constant<uint32_t, 5u>{});
        st[6] = pick(std::integral_constant<uint32_t, 6u>{});
        st[7] = pick(std::integral_constant<uint32_t, 7u>{});
    }
}

template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_lane8_bits8_word(
    uint32_t w_curr,
    uint32_t lane,
    float (&w)[8],
    const float* __restrict__ = nullptr)
{
    const uint32_t w_prev = __shfl_sync(0xffffffffu, w_curr, static_cast<int>((lane - 1u) & 31u));
    const uint16_t s0 = static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 20u) >> 16u);
    const uint16_t s1 = static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 24u) >> 16u);
    const uint16_t s2 = static_cast<uint16_t>(__funnelshift_l(w_curr, w_prev, 28u) >> 16u);
    const uint16_t s3 = static_cast<uint16_t>(w_curr >> 16u);
    const uint16_t s4 = static_cast<uint16_t>((w_curr >> 12u) & 0xFFFFu);
    const uint16_t s5 = static_cast<uint16_t>((w_curr >>  8u) & 0xFFFFu);
    const uint16_t s6 = static_cast<uint16_t>((w_curr >>  4u) & 0xFFFFu);
    const uint16_t s7 = static_cast<uint16_t>(w_curr & 0xFFFFu);
    exl3_decode_codebook_pair<VARIANT>(s0, s1, w[0], w[1]);
    exl3_decode_codebook_pair<VARIANT>(s2, s3, w[2], w[3]);
    exl3_decode_codebook_pair<VARIANT>(s4, s5, w[4], w[5]);
    exl3_decode_codebook_pair<VARIANT>(s6, s7, w[6], w[7]);
}

template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_lane8_bits8(
    const uint32_t* __restrict__ tile_u32,
    uint32_t lane,
    float (&w)[8],
    const float* __restrict__ = nullptr)
{
    exl3_decode_lane8_bits8_word<VARIANT>(ld_stream_u32(tile_u32, lane), lane, w);
}

/* Zero-SMEM register-shuffle path for any bits2 in 2..8 (n_u32 <= 32, incl. 3.5bpw bits2=7!) */
template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_lane8_le8(
    const uint32_t* __restrict__ tile_u32,
    uint32_t lane,
    uint32_t bits2,
    float (&w)[8])
{
    const uint32_t n_u32     = bits2 << 2u; /* 8..32 */
    const uint32_t ring_bits = bits2 << 7u; /* 128 * bits2 */
    const uint32_t w_reg     = (lane < n_u32) ? ld_stream_u32(tile_u32, lane) : 0u;

    const uint32_t i_base = lane << 3u;
    const uint32_t end0   = ((i_base + 1u) * bits2) >> 1u;
    const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
    const uint32_t wi0    = start0 >> 5u;
    const uint32_t bit0   = start0 & 31u;
    const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
    const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;

    const uint32_t w0 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi0));
    const uint32_t w1 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi1));
    const uint32_t w2 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi2));

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t end_j = ((i_base + j + 1u) * bits2) >> 1u;
        const uint32_t rel   = bit0 + (end_j - end0);
        const uint32_t hi    = (rel < 32u) ? w0 : w1;
        const uint32_t lo    = (rel < 32u) ? w1 : w2;
        const uint32_t sh    = rel & 31u;
        const uint16_t st    = static_cast<uint16_t>(__funnelshift_l(lo, hi, sh) >> 16u);
        w[j] = exl3_decode_codebook_t<VARIANT>(st);
    }
}

template <uint32_t VARIANT, uint32_t BITS2>
static __device__ __forceinline__ void exl3_decode_lane8_const_le8(
    const uint32_t* __restrict__ tile_u32,
    uint32_t lane,
    float (&w)[8],
    const float* __restrict__ s_mul1 = nullptr)
{
    static_assert(BITS2 >= 2u && BITS2 <= 8u, "BITS2 must be in [2,8]");
    constexpr uint32_t n_u32     = BITS2 << 2u; /* 8..32 */
    constexpr uint32_t ring_bits = BITS2 << 7u; /* 128 * BITS2 */
    const uint32_t w_reg = (lane < n_u32) ? ld_stream_u32(tile_u32, lane) : 0u;

    const uint32_t i_base = lane << 3u;
    const uint32_t end0   = ((i_base + 1u) * BITS2) >> 1u;
    const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
    const uint32_t wi0    = start0 >> 5u;
    const uint32_t bit0   = start0 & 31u;
    const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
    const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;

    const uint32_t w0 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi0));
    const uint32_t w1 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi1));
    const uint32_t w2 = __shfl_sync(0xffffffffu, w_reg, static_cast<int>(wi2));

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t end_j = ((i_base + j + 1u) * BITS2) >> 1u;
        const uint32_t rel   = bit0 + (end_j - end0);
        const uint32_t hi    = (rel < 32u) ? w0 : w1;
        const uint32_t lo    = (rel < 32u) ? w1 : w2;
        const uint32_t sh    = rel & 31u;
        const uint16_t st    = static_cast<uint16_t>(__funnelshift_l(lo, hi, sh) >> 16u);
        w[j] = exl3_decode_codebook_t<VARIANT>(st);
    }
}

/* Zero-SMEM, zero-__syncwarp() 2-register shuffle decoder for 9 <= BITS2 <= 16 (e.g. 6.0 bpw & 8.0 bpw!) */
template <uint32_t VARIANT, uint32_t BITS2>
static __device__ __forceinline__ void exl3_decode_lane8_const_2reg(
    const uint32_t* __restrict__ tile_u32,
    uint32_t lane,
    float (&w)[8],
    const float* __restrict__ = nullptr)
{
    static_assert(BITS2 >= 9u && BITS2 <= 16u, "BITS2 must be in [9,16]");
    constexpr uint32_t n_u32     = BITS2 << 2u; /* 36..64 */
    constexpr uint32_t ring_bits = BITS2 << 7u; /* 128 * BITS2 */
    const uint32_t w_lo = ld_stream_u32(tile_u32, lane);
    const uint32_t w_hi = (lane + 32u < n_u32) ? ld_stream_u32(tile_u32, lane + 32u) : 0u;

    const uint32_t i_base = lane << 3u;
    const uint32_t end0   = ((i_base + 1u) * BITS2) >> 1u;
    const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
    const uint32_t wi0    = start0 >> 5u;
    const uint32_t bit0   = start0 & 31u;
    const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
    const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
    const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

    auto fetch = [&](uint32_t wi) -> uint32_t {
        const uint32_t a = __shfl_sync(0xffffffffu, w_lo, static_cast<int>(wi & 31u));
        const uint32_t b = __shfl_sync(0xffffffffu, w_hi, static_cast<int>(wi & 31u));
        return (wi < 32u) ? a : b;
    };
    const uint32_t w0 = fetch(wi0);
    const uint32_t w1 = fetch(wi1);
    const uint32_t w2 = fetch(wi2);
    const uint32_t w3 = fetch(wi3);

    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t end_j = ((i_base + j + 1u) * BITS2) >> 1u;
        const uint32_t rel   = bit0 + (end_j - end0);
        const uint32_t widx  = rel >> 5u;
        const uint32_t hi    = (widx == 0u) ? w0 : ((widx == 1u) ? w1 : w2);
        const uint32_t lo    = (widx == 0u) ? w1 : ((widx == 1u) ? w2 : w3);
        const uint32_t sh    = rel & 31u;
        const uint16_t st    = static_cast<uint16_t>(__funnelshift_l(lo, hi, sh) >> 16u);
        w[j] = exl3_decode_codebook_t<VARIANT>(st);
    }
}

template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_lane8_generic(
    const uint16_t* __restrict__ tile_u16,
    uint32_t*       __restrict__ s_ring, /* 65 uint32s private to this warp */
    uint32_t lane,
    uint32_t bits2,
    float (&w)[8])
{
    if (bits2 <= 8u && ((reinterpret_cast<uintptr_t>(tile_u16) & 3ULL) == 0ULL)) {
        exl3_decode_lane8_le8<VARIANT>(reinterpret_cast<const uint32_t*>(tile_u16), lane, bits2, w);
        return;
    }
    const uint32_t n_u32 = bits2 << 2u; /* 8..64 */
    const uint32_t ring_bits = bits2 << 7u; /* 128 * bits2 */
    const bool vec16_ok = ((reinterpret_cast<uintptr_t>(tile_u16) & 15ULL) == 0ULL);
    if (vec16_ok) {
        if (lane < bits2) {
            const uint4 v = ld_stream_u4(reinterpret_cast<const uint4*>(tile_u16), lane);
            const uint32_t o = lane << 2u;
            s_ring[o + 0u] = v.x;
            s_ring[o + 1u] = v.y;
            s_ring[o + 2u] = v.z;
            s_ring[o + 3u] = v.w;
        }
    } else if ((reinterpret_cast<uintptr_t>(tile_u16) & 3ULL) == 0ULL) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(tile_u16);
        for (uint32_t i = lane; i < n_u32; i += 32u) {
            s_ring[i] = ld_stream_u32(p32, i);
        }
    } else {
        for (uint32_t i = lane; i < n_u32; i += 32u) {
            const uint32_t lo = static_cast<uint32_t>(ld_stream_u16(tile_u16, (i << 1u) + 0u));
            const uint32_t hi = static_cast<uint32_t>(ld_stream_u16(tile_u16, (i << 1u) + 1u));
            s_ring[i] = lo | (hi << 16u);
        }
    }
    __syncwarp();
    if (lane == 0u) s_ring[n_u32] = s_ring[0];
    __syncwarp();

    const uint32_t i_base = lane << 3u;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t end = ((i_base + j + 1u) * bits2) >> 1u;
        const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
        const uint32_t wi  = start >> 5u;
        const uint32_t bit = start & 31u;
        const uint32_t hi  = s_ring[wi];
        const uint32_t lo  = s_ring[wi + 1u];
        const uint16_t st  = static_cast<uint16_t>(__funnelshift_l(lo, hi, bit) >> 16u);
        w[j] = exl3_decode_codebook_t<VARIANT>(st);
    }
    __syncwarp();
}

/* M == 1 Ultra-High-BW Kernel (128 threads = 4 K-warps x multi-tn 100%-LDG.128.NA + L2::256B!).
 * - BITS2_SPEC == 0: 1-tn generic fallback for arbitrary bits2 in [2..16] or non-16B-aligned pointers.
 * - BITS2_SPEC in {3, 4, 5, 6, 7, 8, 12, 16}: software-pipelined contiguous LDG.128.NA + L2::256B
 *   across adjacent tn tiles (TN_CTA=8 for b3/b4, TN_CTA=6 for b5, TN_CTA=4 for b6/b7/b8/b12/b16) ->
 *   saturates GB10 LPDDR5X (~220-255 GB/s across 1.5..8.0 bpw) with literal 0-ULP invariance! */
template <uint32_t BITS2_SPEC>
struct Exl3M1Cfg {
    static constexpr uint32_t kTnCta =
        (BITS2_SPEC == 0u) ? 1u :
        (BITS2_SPEC == 3u || BITS2_SPEC == 4u) ? 8u :
        (BITS2_SPEC == 5u) ? 6u : 4u;
    static constexpr int kMinBlocks =
        (BITS2_SPEC == 3u || BITS2_SPEC == 4u || BITS2_SPEC == 5u ||
         BITS2_SPEC == 6u || BITS2_SPEC == 7u || BITS2_SPEC == 8u) ? 6 : 4;
    static constexpr bool kUseL256 =
        (BITS2_SPEC == 3u || BITS2_SPEC == 5u || BITS2_SPEC == 8u);
};

template <uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(128, Exl3M1Cfg<BITS2_SPEC>::kMinBlocks) void k_exl3_trellis_gemv_m1(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ x_h,
    float*          __restrict__ y_h,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K, uint32_t bits2)
{
    BE_PDL_ENTRY();
    constexpr uint32_t TN_CTA   = Exl3M1Cfg<BITS2_SPEC>::kTnCta;
    constexpr bool     USE_L256 = Exl3M1Cfg<BITS2_SPEC>::kUseL256;
    const uint32_t tn_base = blockIdx.x * TN_CTA;
    const uint32_t m0      = blockIdx.y;
    const uint32_t tk      = K >> 4u;
    const uint32_t tn      = N_pad >> 4u;

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ float    s_red[4][17];
        __shared__ uint32_t s_ring[4][65];
        if ((tn_base << 4u) < N_out && tn_base < tn && m0 < M) {
            const uint32_t tid   = threadIdx.x;
            const uint32_t warp  = tid >> 5u;
            const uint32_t lane  = tid & 31u;
            const uint32_t words = bits2 << 3u;
            const uint32_t k_off = (lane & 3u) << 1u;
            const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
            const uint16_t* base_trel = trellis + static_cast<size_t>(tn_base) * words;
            const float* xm = x_h + static_cast<size_t>(m0) * K;
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll 2
            for (uint32_t tk_idx = warp; tk_idx < tk; tk_idx += 4u) {
                float w[8];
                exl3_decode_lane8_generic<VARIANT>(
                    base_trel + static_cast<size_t>(tk_idx) * tile_stride_u16, s_ring[warp], lane, bits2, w);
                const uint32_t kb = (tk_idx << 4u) + k_off;
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                acc0 = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0))));
                acc1 = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1))));
            }
            const uint32_t tc0 = lane >> 2u;
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
            if ((lane & 3u) == 0u) {
                s_red[warp][tc0]      = acc0;
                s_red[warp][tc0 + 8u] = acc1;
            }
            __syncthreads();
            if (tid < 16u) {
                const uint32_t n_col = (tn_base << 4u) + tid;
                if (n_col < N_out) {
                    y_h[static_cast<size_t>(m0) * N_out + n_col] =
                        ((s_red[0][tid] + s_red[1][tid]) + s_red[2][tid]) + s_red[3][tid];
                }
            }
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = TN_CTA * n_u32;
        constexpr uint32_t max_u4    = TN_CTA * BITS2_SPEC;
        __shared__ __align__(16) uint32_t s_tile[4][slab_u32];
        __shared__ float s_red[TN_CTA][4][17];
        (void)bits2;

        if ((tn_base << 4u) < N_out && tn_base < tn && m0 < M) {
            const uint32_t tid   = threadIdx.x;
            const uint32_t warp  = tid >> 5u;
            const uint32_t lane  = tid & 31u;
            const uint32_t k_off = (lane & 3u) << 1u;
            const uint32_t n_tn  = min(TN_CTA, tn - tn_base);
            const uint32_t n_u4  = n_tn * BITS2_SPEC;
            const bool full_tn   = (n_tn == TN_CTA);
            const uint4* base_u4 = reinterpret_cast<const uint4*>(
                trellis + static_cast<size_t>(tn_base) * (BITS2_SPEC << 3u));
            const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;
            const float* xm = x_h + static_cast<size_t>(m0) * K;
            float a0[TN_CTA], a1[TN_CTA];
            #pragma unroll
            for (uint32_t t = 0u; t < TN_CTA; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

            const uint32_t i_base = lane << 3u;
            const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
            const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
            const uint32_t wi0    = start0 >> 5u;
            const uint32_t bit0   = start0 & 31u;
            const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
            const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
            const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

            auto ld_u4_sel = [&](const uint4* p, size_t idx) -> uint4 {
                if constexpr (USE_L256) return ld_stream_u4_l256(p, idx);
                else                    return ld_stream_u4(p, idx);
            };
            auto ld_slab = [&](uint32_t tki, uint4& va, uint4& vb) {
                const uint4* p = base_u4 + static_cast<size_t>(tki) * stride_u4;
                if constexpr (max_u4 == 32u) {
                    va = (full_tn || lane < n_u4) ? ld_u4_sel(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    va = (lane < n_u4) ? ld_u4_sel(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                }
                if constexpr (max_u4 > 32u) {
                    vb = (lane + 32u < n_u4) ? ld_u4_sel(p, lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
                }
            };

            auto decode_t = [&](uint32_t t, float2 xa, float2 xb) {
                float w[8];
                if constexpr (BITS2_SPEC == 8u) {
                    exl3_decode_lane8_bits8_word<VARIANT>(s_tile[warp][(t << 5u) + lane], lane, w);
                } else {
                    uint16_t st[8];
                    exl3_extract_states8_from_smem<BITS2_SPEC>(&s_tile[warp][t * n_u32], wi0, wi1, wi2, wi3, bit0, st);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; j += 2u) {
                        exl3_decode_codebook_pair<VARIANT>(st[j], st[j + 1u], w[j], w[j + 1u]);
                    }
                }
                a0[t] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[t]))));
                a1[t] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[t]))));
            };

            auto proc_slab = [&](uint4 va, uint4 vb, uint32_t tki) {
                if constexpr (max_u4 == 32u) {
                    *reinterpret_cast<uint4*>(&s_tile[warp][lane << 2u]) = va;
                } else {
                    if (lane < max_u4) *reinterpret_cast<uint4*>(&s_tile[warp][lane << 2u]) = va;
                }
                if constexpr (max_u4 > 32u) {
                    if (lane + 32u < max_u4) *reinterpret_cast<uint4*>(&s_tile[warp][(lane + 32u) << 2u]) = vb;
                }
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + (tki << 4u) + k_off));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + (tki << 4u) + k_off + 8u));
                __syncwarp();
                #pragma unroll
                for (uint32_t t = 0u; t < TN_CTA; ++t) decode_t(t, xa, xb);
                __syncwarp();
            };

            if (warp < tk) {
                uint4 va_cur{}, vb_cur{};
                ld_slab(warp, va_cur, vb_cur);
                for (uint32_t tk_idx = warp; tk_idx < tk; tk_idx += 4u) {
                    uint4 va_nxt{}, vb_nxt{};
                    if (tk_idx + 4u < tk) ld_slab(tk_idx + 4u, va_nxt, vb_nxt);
                    proc_slab(va_cur, vb_cur, tk_idx);
                    va_cur = va_nxt; vb_cur = vb_nxt;
                }
            }

            const uint32_t tc0 = lane >> 2u;
            #pragma unroll
            for (uint32_t t = 0u; t < TN_CTA; ++t) {
                a0[t] += __shfl_xor_sync(0xffffffffu, a0[t], 1);
                a0[t] += __shfl_xor_sync(0xffffffffu, a0[t], 2);
                a1[t] += __shfl_xor_sync(0xffffffffu, a1[t], 1);
                a1[t] += __shfl_xor_sync(0xffffffffu, a1[t], 2);
                if ((lane & 3u) == 0u) {
                    s_red[t][warp][tc0]      = a0[t];
                    s_red[t][warp][tc0 + 8u] = a1[t];
                }
            }
            __syncthreads();
            if (tid < TN_CTA * 16u) {
                const uint32_t t     = tid >> 4u;
                const uint32_t tc    = tid & 15u;
                const uint32_t n_col = ((tn_base + t) << 4u) + tc;
                if (t < n_tn && n_col < N_out) {
                    y_h[static_cast<size_t>(m0) * N_out + n_col] =
                        ((s_red[t][0][tc] + s_red[t][1][tc]) + s_red[t][2][tc]) + s_red[t][3][tc];
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* M > 1 Multi-Row Kernel (MB in {4, 8, 16}, 4 adjacent tn tiles = 64 output cols/CTA, 512t = 16 warps).
 * - For BITS2_SPEC in {4, 6, 7, 8, 12, 16}: software-pipelined 100%-LDG.128.NA + L2::256B across
 *   all 16 warps (warp (tn_grp, kw) stages 4 contiguous tn tiles for step=tn_grp while prefetching
 *   the next 16-tk chunk into registers -> overlaps DRAM latency with FMA compute!).
 * - For BITS2_SPEC == 0: generic fallback for arbitrary bits2 or non-16B-aligned pointers.
 * - Preserves the EXACT 4-warp K-split and reduction order of M=1 -> literal 0-ULP! */
template <int MB, uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(512, ((BITS2_SPEC == 8u) || ((BITS2_SPEC >= 3u && BITS2_SPEC <= 6u) && MB == 4)) ? 2 : 1)
void k_exl3_trellis_gemv_mb(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ x_h,
    float*          __restrict__ y_h,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K, uint32_t bits2)
{
    static_assert(MB == 4 || MB == 8 || MB == 16, "MB must be in {4,8,16}");
    BE_PDL_ENTRY();

    const uint32_t tn_base = blockIdx.x << 2u; /* 4 adjacent tn tiles = 64 output cols/CTA */
    const uint32_t m0      = blockIdx.y * static_cast<uint32_t>(MB);
    const uint32_t tk      = K >> 4u;
    const uint32_t tn      = N_pad >> 4u;

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ __align__(16) union {
            float x[MB][16][16];
            float red[4][4][MB][16];
        } s_buf;
        __shared__ uint32_t s_ring[16][65];

        if ((tn_base << 4u) < N_out && tn_base < tn && m0 < M) {
            const uint32_t tid    = threadIdx.x;
            const uint32_t warp   = tid >> 5u;
            const uint32_t tn_grp = warp >> 2u;
            const uint32_t kw     = warp & 3u;
            const uint32_t lane   = tid & 31u;
            const uint32_t words  = bits2 << 3u;
            const uint32_t m_cnt  = min(static_cast<uint32_t>(MB), M - m0);
            const uint32_t k_off  = (lane & 3u) << 1u;
            const size_t   tile_stride_u16 = static_cast<size_t>(tn) * words;
            const uint32_t tni0   = tn_base + tn_grp;
            const bool     ok0    = (tni0 < tn) && ((tni0 << 4u) < N_out);
            const uint16_t* base_trel = trellis + static_cast<size_t>(ok0 ? tni0 : (tn - 1u)) * words;

            float acc0[MB], acc1[MB];
            #pragma unroll
            for (int u = 0; u < MB; ++u) { acc0[u] = 0.0f; acc1[u] = 0.0f; }

            const uint32_t f4_idx = tid & 63u;
            const uint32_t r_off  = tid >> 6u;
            const uint32_t s_tk   = f4_idx >> 2u;
            const uint32_t s_c4   = (f4_idx & 3u) << 2u;

            if (m_cnt < static_cast<uint32_t>(MB)) {
                for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 8u) {
                    const uint32_t u = ub + r_off;
                    if (u < static_cast<uint32_t>(MB)) {
                        *reinterpret_cast<float4*>(&s_buf.x[u][s_tk][s_c4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }

            for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                const bool k_ok = (g_k < K);
                for (uint32_t ub = 0u; ub < m_cnt; ub += 8u) {
                    const uint32_t u = ub + r_off;
                    if (u < m_cnt) {
                        float4 v4 = k_ok
                            ? __ldg(reinterpret_cast<const float4*>(x_h + static_cast<size_t>(m0 + u) * K + g_k))
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4*>(&s_buf.x[u][s_tk][s_c4]) = v4;
                    }
                }
                __syncthreads();

                if (ok0) {
                    #pragma unroll
                    for (uint32_t step = 0u; step < 4u; ++step) {
                        const uint32_t loc_tk = (step << 2u) + kw;
                        const uint32_t tk_idx = tk0 + loc_tk;
                        if (tk_idx < tk) {
                            float w[8];
                            exl3_decode_lane8_generic<VARIANT>(
                                base_trel + static_cast<size_t>(tk_idx) * tile_stride_u16, s_ring[warp], lane, bits2, w);
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float2 xa = *reinterpret_cast<const float2*>(&s_buf.x[u][loc_tk][k_off]);
                                const float2 xb = *reinterpret_cast<const float2*>(&s_buf.x[u][loc_tk][k_off + 8u]);
                                acc0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[u]))));
                                acc1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[u]))));
                            }
                        }
                    }
                }
                __syncthreads();
            }

            const uint32_t tc0 = lane >> 2u;
            if (ok0) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 1);
                    acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 2);
                    acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 1);
                    acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 2);
                    if ((lane & 3u) == 0u) {
                        s_buf.red[tn_grp][kw][u][tc0]      = acc0[u];
                        s_buf.red[tn_grp][kw][u][tc0 + 8u] = acc1[u];
                    }
                }
            }
            __syncthreads();

            const uint32_t tot_out = 4u * static_cast<uint32_t>(MB) * 16u;
            for (uint32_t idx = tid; idx < tot_out; idx += 512u) {
                const uint32_t tc    = idx & 15u;
                const uint32_t tmp   = idx >> 4u;
                const uint32_t u     = tmp % static_cast<uint32_t>(MB);
                const uint32_t tl    = tmp / static_cast<uint32_t>(MB);
                const uint32_t tni   = tn_base + tl;
                const uint32_t n_col = (tni << 4u) + tc;
                if (u < m_cnt && tni < tn && n_col < N_out) {
                    y_h[static_cast<size_t>(m0 + u) * N_out + n_col] =
                        ((s_buf.red[tl][0][u][tc] + s_buf.red[tl][1][u][tc])
                         + s_buf.red[tl][2][u][tc]) + s_buf.red[tl][3][u][tc];
                }
            }
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = 4u * n_u32;
        (void)bits2;

        __shared__ __align__(16) union {
            struct {
                float    x[MB][16][16];
                uint32_t t[4][4][slab_u32];
            } stage;
            float red[4][4][MB][16];
        } s_buf;

        if ((tn_base << 4u) < N_out && tn_base < tn && m0 < M) {
            const uint32_t tid    = threadIdx.x;
            const uint32_t warp   = tid >> 5u;
            const uint32_t tn_grp = warp >> 2u;
            const uint32_t kw     = warp & 3u;
            const uint32_t lane   = tid & 31u;
            const uint32_t m_cnt  = min(static_cast<uint32_t>(MB), M - m0);
            const uint32_t k_off  = (lane & 3u) << 1u;
            const uint32_t n_tn   = min(4u, tn - tn_base);
            const uint32_t n_u4   = n_tn * BITS2_SPEC;
            const uint4* base_u4  = reinterpret_cast<const uint4*>(
                trellis + static_cast<size_t>(tn_base) * (BITS2_SPEC << 3u));
            const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;

            float acc0[MB], acc1[MB];
            #pragma unroll
            for (int u = 0; u < MB; ++u) { acc0[u] = 0.0f; acc1[u] = 0.0f; }

            const uint32_t f4_idx = tid & 63u;
            const uint32_t r_off  = tid >> 6u;
            const uint32_t s_tk   = f4_idx >> 2u;
            const uint32_t s_c4   = (f4_idx & 3u) << 2u;

            if (m_cnt < static_cast<uint32_t>(MB)) {
                for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 8u) {
                    const uint32_t u = ub + r_off;
                    if (u < static_cast<uint32_t>(MB)) {
                        *reinterpret_cast<float4*>(&s_buf.stage.x[u][s_tk][s_c4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }

            auto ld_u4_mb = [&](const uint4* p, size_t idx) -> uint4 {
                if constexpr (BITS2_SPEC == 8u) return ld_stream_u4_l256(p, idx);
                else                            return ld_stream_u4(p, idx);
            };
            auto ld_t = [&](uint32_t tk_base, uint4& va, uint4& vb) {
                const uint32_t ld_tk = tk_base + (tn_grp << 2u) + kw;
                if (ld_tk < tk) {
                    const uint4* p = base_u4 + static_cast<size_t>(ld_tk) * stride_u4;
                    va = (lane < n_u4) ? ld_u4_mb(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (4u * BITS2_SPEC > 32u) {
                        vb = (lane + 32u < n_u4) ? ld_u4_mb(p, lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            uint4 va_cur{}, vb_cur{};
            ld_t(0u, va_cur, vb_cur);

            for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                const uint32_t ld_tk = tk0 + (tn_grp << 2u) + kw;
                if (ld_tk < tk) {
                    if (lane < n_u4) {
                        *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][lane << 2u]) = va_cur;
                    }
                    if constexpr (4u * BITS2_SPEC > 32u) {
                        if (lane + 32u < n_u4) {
                            *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][(lane + 32u) << 2u]) = vb_cur;
                        }
                    }
                }
                const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                const bool k_ok = (g_k < K);
                for (uint32_t ub = 0u; ub < m_cnt; ub += 8u) {
                    const uint32_t u = ub + r_off;
                    if (u < m_cnt) {
                        float4 v4 = k_ok
                            ? __ldg(reinterpret_cast<const float4*>(x_h + static_cast<size_t>(m0 + u) * K + g_k))
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4*>(&s_buf.stage.x[u][s_tk][s_c4]) = v4;
                    }
                }
                __syncthreads();

                uint4 va_nxt{}, vb_nxt{};
                if (tk0 + 16u < tk) ld_t(tk0 + 16u, va_nxt, vb_nxt);

                if (tn_grp < n_tn && ((tn_base + tn_grp) << 4u) < N_out) {
                    const uint32_t i_base = lane << 3u;
                    const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
                    const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
                    const uint32_t wi0    = start0 >> 5u;
                    const uint32_t bit0   = start0 & 31u;
                    const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
                    const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
                    const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;
                    auto do_step = [&](uint32_t step) {
                        const uint32_t loc_tk = (step << 2u) + kw;
                        if (tk0 + loc_tk < tk) {
                            float w[8];
                            if constexpr (BITS2_SPEC == 8u) {
                                const uint32_t wc = s_buf.stage.t[step][kw][(tn_grp << 5u) + lane];
                                exl3_decode_lane8_bits8_word<VARIANT>(wc, lane, w);
                            } else {
                                uint16_t st[8];
                                exl3_extract_states8_from_smem<BITS2_SPEC>(
                                    &s_buf.stage.t[step][kw][tn_grp * n_u32], wi0, wi1, wi2, wi3, bit0, st);
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; j += 2u) {
                                    exl3_decode_codebook_pair<VARIANT>(st[j], st[j + 1u], w[j], w[j + 1u]);
                                }
                            }
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                                const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                                acc0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[u]))));
                                acc1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[u]))));
                            }
                        }
                    };
                    if constexpr (MB >= 8 && BITS2_SPEC == 8u) {
                        #pragma unroll 1
                        for (uint32_t step = 0u; step < 4u; ++step) do_step(step);
                    } else {
                        #pragma unroll
                        for (uint32_t step = 0u; step < 4u; ++step) do_step(step);
                    }
                }
                va_cur = va_nxt; vb_cur = vb_nxt;
                __syncthreads();
            }

            const uint32_t tc0 = lane >> 2u;
            if (tn_grp < n_tn && ((tn_base + tn_grp) << 4u) < N_out) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 1);
                    acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 2);
                    acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 1);
                    acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 2);
                    if ((lane & 3u) == 0u) {
                        s_buf.red[tn_grp][kw][u][tc0]      = acc0[u];
                        s_buf.red[tn_grp][kw][u][tc0 + 8u] = acc1[u];
                    }
                }
            }
            __syncthreads();

            const uint32_t tot_out = 4u * static_cast<uint32_t>(MB) * 16u;
            for (uint32_t idx = tid; idx < tot_out; idx += 512u) {
                const uint32_t tc    = idx & 15u;
                const uint32_t tmp   = idx >> 4u;
                const uint32_t u     = tmp % static_cast<uint32_t>(MB);
                const uint32_t tl    = tmp / static_cast<uint32_t>(MB);
                const uint32_t tni   = tn_base + tl;
                const uint32_t n_col = (tni << 4u) + tc;
                if (u < m_cnt && tni < tn && n_col < N_out) {
                    y_h[static_cast<size_t>(m0 + u) * N_out + n_col] =
                        ((s_buf.red[tl][0][u][tc] + s_buf.red[tl][1][u][tc])
                         + s_buf.red[tl][2][u][tc]) + s_buf.red[tl][3][u][tc];
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_exl3_trellis_gemv(
    const uint16_t* trellis,
    const float* x_h,
    float* y_h,
    uint32_t M, uint32_t N_pad, uint32_t K,
    uint32_t bits2, uint32_t variant,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true,
    uint32_t N_out = 0u)
{
    if (M == 0u || N_pad == 0u || K == 0u || (N_pad & 15u) != 0u || (K & 15u) != 0u) return cudaErrorInvalidValue;
    if (bits2 < 2u || bits2 > 16u || variant > 2u || !trellis || !x_h || !y_h) return cudaErrorInvalidValue;
    const uint32_t n_out = (N_out == 0u) ? N_pad : N_out;
    if (n_out > N_pad) return cudaErrorInvalidValue;

    const uint32_t tn_grid  = (n_out + 15u) >> 4u;
    const bool     aligned16 = ((reinterpret_cast<uintptr_t>(trellis) & 15ULL) == 0ULL);

    if (M == 1u) {
        auto launch_m1 = [&](auto b2_tag) -> cudaError_t {
            constexpr uint32_t B2     = decltype(b2_tag)::value;
            constexpr uint32_t TN_CTA = Exl3M1Cfg<B2>::kTnCta;
            const dim3 grid((tn_grid + TN_CTA - 1u) / TN_CTA, 1u);
            if (variant == 0u) return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl, k_exl3_trellis_gemv_m1<0u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
            if (variant == 1u) return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl, k_exl3_trellis_gemv_m1<1u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
            return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl, k_exl3_trellis_gemv_m1<2u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
        };
        if (aligned16) {
            if (bits2 == 8u)  return launch_m1(std::integral_constant<uint32_t, 8u>{});
            if (bits2 == 6u)  return launch_m1(std::integral_constant<uint32_t, 6u>{});
            if (bits2 == 7u)  return launch_m1(std::integral_constant<uint32_t, 7u>{});
            if (bits2 == 5u)  return launch_m1(std::integral_constant<uint32_t, 5u>{});
            if (bits2 == 4u)  return launch_m1(std::integral_constant<uint32_t, 4u>{});
            if (bits2 == 3u)  return launch_m1(std::integral_constant<uint32_t, 3u>{});
            if (bits2 == 12u) return launch_m1(std::integral_constant<uint32_t, 12u>{});
            if (bits2 == 16u) return launch_m1(std::integral_constant<uint32_t, 16u>{});
        }
        return launch_m1(std::integral_constant<uint32_t, 0u>{});
    }

    auto dispatch_mb_b2 = [&](auto mb_tag, auto b2_tag) -> cudaError_t {
        constexpr int      MB = decltype(mb_tag)::value;
        constexpr uint32_t B2 = decltype(b2_tag)::value;
        const dim3 grid((tn_grid + 3u) >> 2u, (M + static_cast<uint32_t>(MB) - 1u) / static_cast<uint32_t>(MB));
        if (variant == 0u) return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl, k_exl3_trellis_gemv_mb<MB, 0u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
        if (variant == 1u) return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl, k_exl3_trellis_gemv_mb<MB, 1u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
        return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl, k_exl3_trellis_gemv_mb<MB, 2u, B2>, trellis, x_h, y_h, M, N_pad, n_out, K, bits2);
    };
    auto dispatch_mb = [&](auto mb_tag) -> cudaError_t {
        if (aligned16) {
            if (bits2 == 8u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 8u>{});
            if (bits2 == 6u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 6u>{});
            if (bits2 == 7u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 7u>{});
            if (bits2 == 5u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 5u>{});
            if (bits2 == 4u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 4u>{});
            if (bits2 == 3u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 3u>{});
            if (bits2 == 12u) return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 12u>{});
            if (bits2 == 16u) return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 16u>{});
        }
        return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 0u>{});
    };

    if (M <= 4u)      return dispatch_mb(std::integral_constant<int, 4>{});
    else if (M <= 8u) return dispatch_mb(std::integral_constant<int, 8>{});
    else              return dispatch_mb(std::integral_constant<int, 16>{});
}

/* ----------------------------------------------------------------------------
 * 1.4 GPU EXL3 Superblock 128x128 Decoder (BF16 Tile + Zero-Scratch Row-FP8!)
 *     512 threads/CTA (16 warps) for 2x SM occupancy on 68.6 KiB dynamic SMEM,
 *     0 bank conflicts across decode, column FWHT, row FWHT, AND output stores!
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ void exl3_warp_fwht128_strided32(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane)
{
    #pragma unroll
    for (uint32_t st = 1u; st < 32u; st <<= 1u) {
        const bool hi = ((lane & st) != 0u);
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(st));
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(st));
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(st));
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(st));
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    const float a0 = v0 + v1, b0 = v0 - v1;
    const float a1 = v2 + v3, b1 = v2 - v3;
    v0 = a0 + a1;
    v1 = b0 + b1;
    v2 = a0 - a1;
    v3 = b0 - b1;
}

template <uint32_t VARIANT>
static __device__ __forceinline__ void exl3_decode_superblock_128x128_smem(
    const uint16_t* __restrict__ trellis,
    float*          __restrict__ s_blk,  /* [128 * 129] floats */
    uint32_t*       __restrict__ s_ring, /* [16 * 65] uint32s */
    uint32_t bk, uint32_t bn, uint32_t tn, uint32_t bits2)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u; /* 0..15 */
    const uint32_t lane  = tid & 31u;
    const uint32_t words = bits2 << 3u;
    uint32_t* my_ring    = s_ring + warp * 65u;

    /* Step 1: 8 warps (256T) decode 64 subtiles (8 subtiles per warp) */
    const uint32_t tr_base = (lane & 3u) << 1u;
    const uint32_t tc0     = lane >> 2u;
    const uint32_t tc1     = tc0 + 8u;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(trellis) & 3ULL) == 0ULL);

    for (uint32_t st = warp; st < 64u; st += 8u) {
        const uint32_t sk = st >> 3u;
        const uint32_t sn = st & 7u;
        const size_t tile_idx = static_cast<size_t>(bk * 8u + sk) * tn + (bn * 8u + sn);
        const uint16_t* pk = trellis + tile_idx * words;
        float w[8];
        if (aligned4 && bits2 == 8u) {
            exl3_decode_lane8_bits8<VARIANT>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 3u) {
            exl3_decode_lane8_const_le8<VARIANT, 3u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 4u) {
            exl3_decode_lane8_const_le8<VARIANT, 4u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 5u) {
            exl3_decode_lane8_const_le8<VARIANT, 5u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 6u) {
            exl3_decode_lane8_const_le8<VARIANT, 6u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 7u) {
            exl3_decode_lane8_const_le8<VARIANT, 7u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 12u) {
            exl3_decode_lane8_const_2reg<VARIANT, 12u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else if (aligned4 && bits2 == 16u) {
            exl3_decode_lane8_const_2reg<VARIANT, 16u>(reinterpret_cast<const uint32_t*>(pk), lane, w);
        } else {
            exl3_decode_lane8_generic<VARIANT>(pk, my_ring, lane, bits2, w);
        }
        const uint32_t r0 = sk * 16u + tr_base;
        const uint32_t c0 = sn * 16u + tc0;
        const uint32_t c1 = sn * 16u + tc1;
        s_blk[(r0 + 0u) * 129u + c0] = w[0];
        s_blk[(r0 + 1u) * 129u + c0] = w[1];
        s_blk[(r0 + 8u) * 129u + c0] = w[2];
        s_blk[(r0 + 9u) * 129u + c0] = w[3];
        s_blk[(r0 + 0u) * 129u + c1] = w[4];
        s_blk[(r0 + 1u) * 129u + c1] = w[5];
        s_blk[(r0 + 8u) * 129u + c1] = w[6];
        s_blk[(r0 + 9u) * 129u + c1] = w[7];
    }
    __syncthreads();

    /* Step 2: Column-wise FWHT-128 (8 warps x 16 cols, 0 bank conflicts!) */
    for (uint32_t nl = warp; nl < 128u; nl += 8u) {
        float v0 = s_blk[(lane +  0u) * 129u + nl];
        float v1 = s_blk[(lane + 32u) * 129u + nl];
        float v2 = s_blk[(lane + 64u) * 129u + nl];
        float v3 = s_blk[(lane + 96u) * 129u + nl];
        exl3_warp_fwht128_strided32(v0, v1, v2, v3, lane);
        s_blk[(lane +  0u) * 129u + nl] = v0;
        s_blk[(lane + 32u) * 129u + nl] = v1;
        s_blk[(lane + 64u) * 129u + nl] = v2;
        s_blk[(lane + 96u) * 129u + nl] = v3;
    }
    __syncthreads();

    /* Step 3: Row-wise FWHT-128 (8 warps x 16 rows, 0 bank conflicts!) */
    for (uint32_t kl = warp; kl < 128u; kl += 8u) {
        float* row = s_blk + kl * 129u;
        float v0 = row[lane +  0u];
        float v1 = row[lane + 32u];
        float v2 = row[lane + 64u];
        float v3 = row[lane + 96u];
        exl3_warp_fwht128_strided32(v0, v1, v2, v3, lane);
        row[lane +  0u] = v0;
        row[lane + 32u] = v1;
        row[lane + 64u] = v2;
        row[lane + 96u] = v3;
    }
    __syncthreads();
}

static constexpr size_t kExl3SuperblockSmemBytes = (128u * 129u + 8u * 65u) * sizeof(uint32_t); /* 68,128 bytes */

template <uint32_t VARIANT>
__global__ __launch_bounds__(256, 2) void k_exl3_decode_tile_bf16(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ su,
    const float*    __restrict__ sv,
    __nv_bfloat16*  __restrict__ dst_bf16,
    uint32_t N, uint32_t K, uint32_t n_off, uint32_t n_cnt, uint32_t bits2)
{
    BE_PDL_ENTRY();
    extern __shared__ uint32_t s_dyn[];
    float*    s_blk  = reinterpret_cast<float*>(s_dyn);
    uint32_t* s_ring = s_dyn + 128u * 129u;

    const uint32_t bn = (n_off >> 7u) + blockIdx.x;
    const uint32_t bk = blockIdx.y;
    const uint32_t n0 = bn << 7u;
    const uint32_t k0 = bk << 7u;
    if (n0 < N && k0 < K) {
        exl3_decode_superblock_128x128_smem<VARIANT>(trellis, s_blk, s_ring, bk, bn, N >> 4u, bits2);

        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const float su0 = su ? __ldg(&su[k0 + lane +  0u]) : 1.0f;
        const float su1 = su ? __ldg(&su[k0 + lane + 32u]) : 1.0f;
        const float su2 = su ? __ldg(&su[k0 + lane + 64u]) : 1.0f;
        const float su3 = su ? __ldg(&su[k0 + lane + 96u]) : 1.0f;

        /* 0-bank-conflict SMEM reads at lane + {0,32,64,96} + coalesced 64B BF16 stores! */
        for (uint32_t nl = warp; nl < 128u; nl += 8u) {
            const uint32_t gn = n0 + nl;
            if (gn >= n_off && gn < n_off + n_cnt) {
                const float sv_v = (sv ? __ldg(&sv[gn]) : 1.0f) * (1.0f / 128.0f);
                __nv_bfloat16* drow = dst_bf16 + static_cast<size_t>(gn - n_off) * K + k0;
                drow[lane +  0u] = __float2bfloat16_rn(s_blk[(lane +  0u) * 129u + nl] * su0 * sv_v);
                drow[lane + 32u] = __float2bfloat16_rn(s_blk[(lane + 32u) * 129u + nl] * su1 * sv_v);
                drow[lane + 64u] = __float2bfloat16_rn(s_blk[(lane + 64u) * 129u + nl] * su2 * sv_v);
                drow[lane + 96u] = __float2bfloat16_rn(s_blk[(lane + 96u) * 129u + nl] * su3 * sv_v);
            }
        }
    }
    BE_PDL_TAIL();
}

template <uint32_t VARIANT>
__global__ __launch_bounds__(256, 2) void k_exl3_fp8_pass1_amax(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ su,
    const float*    __restrict__ sv,
    float*          __restrict__ row_amax,
    uint32_t N, uint32_t K, uint32_t n_off, uint32_t n_cnt, uint32_t bits2)
{
    BE_PDL_ENTRY();
    extern __shared__ uint32_t s_dyn[];
    float*    s_blk  = reinterpret_cast<float*>(s_dyn);
    uint32_t* s_ring = s_dyn + 128u * 129u;

    const uint32_t bn = (n_off >> 7u) + blockIdx.x;
    const uint32_t bk = blockIdx.y;
    const uint32_t n0 = bn << 7u;
    const uint32_t k0 = bk << 7u;
    if (n0 < N && k0 < K) {
        exl3_decode_superblock_128x128_smem<VARIANT>(trellis, s_blk, s_ring, bk, bn, N >> 4u, bits2);

        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const float su0 = su ? __ldg(&su[k0 + lane +  0u]) : 1.0f;
        const float su1 = su ? __ldg(&su[k0 + lane + 32u]) : 1.0f;
        const float su2 = su ? __ldg(&su[k0 + lane + 64u]) : 1.0f;
        const float su3 = su ? __ldg(&su[k0 + lane + 96u]) : 1.0f;

        for (uint32_t nl = warp; nl < 128u; nl += 8u) {
            const uint32_t gn = n0 + nl;
            if (gn >= n_off && gn < n_off + n_cnt) {
                const float sv_v = (sv ? __ldg(&sv[gn]) : 1.0f) * (1.0f / 128.0f);
                const float a0 = fabsf(s_blk[(lane +  0u) * 129u + nl] * su0 * sv_v);
                const float a1 = fabsf(s_blk[(lane + 32u) * 129u + nl] * su1 * sv_v);
                const float a2 = fabsf(s_blk[(lane + 64u) * 129u + nl] * su2 * sv_v);
                const float a3 = fabsf(s_blk[(lane + 96u) * 129u + nl] * su3 * sv_v);
                const float mx = warp_max_f32(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
                if (lane == 0u && mx > 0.0f) {
                    atomicMax(reinterpret_cast<uint32_t*>(&row_amax[gn - n_off]), __float_as_uint(mx));
                }
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_exl3_fp8_finalize_sw(
    float* __restrict__ sw, uint32_t n_cnt)
{
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n_cnt) {
        const float amax = sw[i];
        sw[i] = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    }
    BE_PDL_TAIL();
}

template <uint32_t VARIANT>
__global__ __launch_bounds__(256, 2) void k_exl3_fp8_pass2_quant(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ su,
    const float*    __restrict__ sv,
    const float*    __restrict__ sw,
    __nv_fp8_e4m3*  __restrict__ w_fp8,
    uint32_t N, uint32_t K, uint32_t n_off, uint32_t n_cnt, uint32_t bits2)
{
    BE_PDL_ENTRY();
    extern __shared__ uint32_t s_dyn[];
    float*    s_blk  = reinterpret_cast<float*>(s_dyn);
    uint32_t* s_ring = s_dyn + 128u * 129u;

    const uint32_t bn = (n_off >> 7u) + blockIdx.x;
    const uint32_t bk = blockIdx.y;
    const uint32_t n0 = bn << 7u;
    const uint32_t k0 = bk << 7u;
    if (n0 < N && k0 < K) {
        exl3_decode_superblock_128x128_smem<VARIANT>(trellis, s_blk, s_ring, bk, bn, N >> 4u, bits2);

        const uint32_t warp = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const float su0 = su ? __ldg(&su[k0 + lane +  0u]) : 1.0f;
        const float su1 = su ? __ldg(&su[k0 + lane + 32u]) : 1.0f;
        const float su2 = su ? __ldg(&su[k0 + lane + 64u]) : 1.0f;
        const float su3 = su ? __ldg(&su[k0 + lane + 96u]) : 1.0f;

        auto pack_warp32_bytes = [&](uint32_t b, uint32_t* dst_u32) {
            const uint32_t sh = (lane & 3u) << 3u;
            uint32_t p = b << sh;
            p |= __shfl_xor_sync(0xffffffffu, p, 1);
            p |= __shfl_xor_sync(0xffffffffu, p, 2);
            if ((lane & 3u) == 0u) dst_u32[lane >> 2u] = p;
        };

        for (uint32_t nl = warp; nl < 128u; nl += 8u) {
            const uint32_t gn = n0 + nl;
            if (gn >= n_off && gn < n_off + n_cnt) {
                const float sc     = __ldg(&sw[gn - n_off]);
                const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                const float factor = (sv ? __ldg(&sv[gn]) : 1.0f) * (1.0f / 128.0f) * inv_sc;
                uint32_t* drow = reinterpret_cast<uint32_t*>(
                    reinterpret_cast<uint8_t*>(w_fp8) + static_cast<size_t>(gn - n_off) * K + k0);
                pack_warp32_bytes(f32_to_fp8_e4m3_u32(s_blk[(lane +  0u) * 129u + nl] * su0 * factor), drow +  0u);
                pack_warp32_bytes(f32_to_fp8_e4m3_u32(s_blk[(lane + 32u) * 129u + nl] * su1 * factor), drow +  8u);
                pack_warp32_bytes(f32_to_fp8_e4m3_u32(s_blk[(lane + 64u) * 129u + nl] * su2 * factor), drow + 16u);
                pack_warp32_bytes(f32_to_fp8_e4m3_u32(s_blk[(lane + 96u) * 129u + nl] * su3 * factor), drow + 24u);
            }
        }
    }
    BE_PDL_TAIL();
}

template <typename KernelFn>
inline cudaError_t exl3_set_dyn_smem_once(KernelFn fn) {
    return cudaFuncSetAttribute(
        reinterpret_cast<const void*>(fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kExl3SuperblockSmemBytes));
}

inline cudaError_t launch_exl3_decode_tile_bf16(
    const uint16_t* trellis,
    const float* su,
    const float* sv,
    __nv_bfloat16* dst_bf16,
    uint32_t N, uint32_t K,
    uint32_t n_off, uint32_t n_cnt,
    uint32_t bits2, uint32_t variant,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (N == 0u || K == 0u || (N & 127u) != 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    if (n_cnt == 0u || n_off + n_cnt > N || bits2 < 2u || bits2 > 16u || variant > 2u) return cudaErrorInvalidValue;
    if (!trellis || !dst_bf16) return cudaErrorInvalidValue;

    const uint32_t bn_start = n_off >> 7u;
    const uint32_t bn_end   = (n_off + n_cnt + 127u) >> 7u;
    const dim3 grid(bn_end - bn_start, K >> 7u);

    auto launch_v = [&](auto var_tag) -> cudaError_t {
        constexpr uint32_t V = decltype(var_tag)::value;
        static bool attr_set = false;
        if (!attr_set) {
            cudaError_t err = exl3_set_dyn_smem_once(k_exl3_decode_tile_bf16<V>);
            if (err != cudaSuccess) return err;
            attr_set = true;
        }
        return be_launch_pdl(stream, grid, dim3(256u), kExl3SuperblockSmemBytes, enable_pdl,
                             k_exl3_decode_tile_bf16<V>,
                             trellis, su, sv, dst_bf16, N, K, n_off, n_cnt, bits2);
    };

    if (variant == 0u) return launch_v(std::integral_constant<uint32_t, 0u>{});
    if (variant == 1u) return launch_v(std::integral_constant<uint32_t, 1u>{});
    return launch_v(std::integral_constant<uint32_t, 2u>{});
}

inline cudaError_t launch_exl3_precompute_sw(
    const uint16_t* trellis,
    const float* su,
    const float* sv,
    float* sw_out,
    uint32_t N, uint32_t K,
    uint32_t n_cnt,
    uint32_t bits2, uint32_t variant,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (N == 0u || K == 0u || (N & 127u) != 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    if (n_cnt == 0u || n_cnt > N || bits2 < 2u || bits2 > 16u || variant > 2u) return cudaErrorInvalidValue;
    if (!trellis || !sw_out) return cudaErrorInvalidValue;

    const dim3 grid((n_cnt + 127u) >> 7u, K >> 7u);
    cudaError_t err = cudaMemsetAsync(sw_out, 0, static_cast<size_t>(n_cnt) * sizeof(float), stream);
    if (err != cudaSuccess) return err;

    auto run_v = [&](auto var_tag) -> cudaError_t {
        constexpr uint32_t V = decltype(var_tag)::value;
        static bool attr_set = false;
        if (!attr_set) {
            cudaError_t e1 = exl3_set_dyn_smem_once(k_exl3_fp8_pass1_amax<V>);
            if (e1 != cudaSuccess) return e1;
            attr_set = true;
        }
        cudaError_t e = be_launch_pdl(stream, grid, dim3(256u), kExl3SuperblockSmemBytes, enable_pdl,
                                      k_exl3_fp8_pass1_amax<V>,
                                      trellis, su, sv, sw_out, N, K, 0u, n_cnt, bits2);
        if (e != cudaSuccess) return e;
        return be_launch_pdl(stream, dim3((n_cnt + 255u) >> 8u), dim3(256u), 0, enable_pdl,
                             k_exl3_fp8_finalize_sw, sw_out, n_cnt);
    };
    if (variant == 0u) return run_v(std::integral_constant<uint32_t, 0u>{});
    if (variant == 1u) return run_v(std::integral_constant<uint32_t, 1u>{});
    return run_v(std::integral_constant<uint32_t, 2u>{});
}

inline cudaError_t launch_exl3_dequant_to_fp8(
    const uint16_t* trellis,
    const float* su,
    const float* sv,
    __nv_fp8_e4m3* w_fp8,
    float* sw,
    uint32_t N, uint32_t K,
    uint32_t n_off, uint32_t n_cnt,
    uint32_t bits2, uint32_t variant,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true,
    const float* precomputed_sw = nullptr)
{
    if (N == 0u || K == 0u || (N & 127u) != 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    if (n_cnt == 0u || n_off + n_cnt > N || bits2 < 2u || bits2 > 16u || variant > 2u) return cudaErrorInvalidValue;
    if (!trellis || !w_fp8 || !sw) return cudaErrorInvalidValue;

    const uint32_t bn_start = n_off >> 7u;
    const uint32_t bn_end   = (n_off + n_cnt + 127u) >> 7u;
    const dim3 grid(bn_end - bn_start, K >> 7u);

    if (precomputed_sw) {
        cudaError_t err = cudaMemcpyAsync(sw, precomputed_sw + n_off, static_cast<size_t>(n_cnt) * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return err;
        auto run_p2 = [&](auto var_tag) -> cudaError_t {
            constexpr uint32_t V = decltype(var_tag)::value;
            static bool attr_set = false;
            if (!attr_set) {
                cudaError_t e2 = exl3_set_dyn_smem_once(k_exl3_fp8_pass2_quant<V>);
                if (e2 != cudaSuccess) return e2;
                attr_set = true;
            }
            return be_launch_pdl(stream, grid, dim3(256u), kExl3SuperblockSmemBytes, enable_pdl,
                                 k_exl3_fp8_pass2_quant<V>,
                                 trellis, su, sv, sw, w_fp8, N, K, n_off, n_cnt, bits2);
        };
        if (variant == 0u) return run_p2(std::integral_constant<uint32_t, 0u>{});
        if (variant == 1u) return run_p2(std::integral_constant<uint32_t, 1u>{});
        return run_p2(std::integral_constant<uint32_t, 2u>{});
    }

    cudaError_t err = cudaMemsetAsync(sw, 0, static_cast<size_t>(n_cnt) * sizeof(float), stream);
    if (err != cudaSuccess) return err;

    auto run_v = [&](auto var_tag) -> cudaError_t {
        constexpr uint32_t V = decltype(var_tag)::value;
        static bool attr_set = false;
        if (!attr_set) {
            cudaError_t e1 = exl3_set_dyn_smem_once(k_exl3_fp8_pass1_amax<V>);
            if (e1 != cudaSuccess) return e1;
            cudaError_t e2 = exl3_set_dyn_smem_once(k_exl3_fp8_pass2_quant<V>);
            if (e2 != cudaSuccess) return e2;
            attr_set = true;
        }
        cudaError_t e = be_launch_pdl(stream, grid, dim3(256u), kExl3SuperblockSmemBytes, enable_pdl,
                                      k_exl3_fp8_pass1_amax<V>,
                                      trellis, su, sv, sw, N, K, n_off, n_cnt, bits2);
        if (e != cudaSuccess) return e;
        e = be_launch_pdl(stream, dim3((n_cnt + 255u) >> 8u), dim3(256u), 0, enable_pdl,
                          k_exl3_fp8_finalize_sw, sw, n_cnt);
        if (e != cudaSuccess) return e;
        return be_launch_pdl(stream, grid, dim3(256u), kExl3SuperblockSmemBytes, enable_pdl,
                             k_exl3_fp8_pass2_quant<V>,
                             trellis, su, sv, sw, w_fp8, N, K, n_off, n_cnt, bits2);
    };

    if (variant == 0u) return run_v(std::integral_constant<uint32_t, 0u>{});
    if (variant == 1u) return run_v(std::integral_constant<uint32_t, 1u>{});
    return run_v(std::integral_constant<uint32_t, 2u>{});
}

/* ----------------------------------------------------------------------------
 * 1.5 Fused EXL3 Gate + Up + SwiGLU/GeGLU (`launch_exl3_fused_gu_swiglu`, M=1..16+ Law-7 0-ULP!)
 *     - Consumes a SINGLE already-FWHT-128-rotated activation `x_rot` across BOTH `gate` & `up`
 *       trellis matrices in ONE kernel launch (2x less x_rot traffic, 5 launches -> 1 launch!).
 *     - Performs exact 7-stage output FWHT-128 + `sv_g`/`sv_u` scale IN-CTA SMEM (0 DRAM bounce!)
 *       + computes `silu(gate) * up` (optional `clamp_lim`, e.g. 10.0f for DS4.1/Hy4.1/Ling3.3!).
 *     - Optional fused `su_down` + FWHT-128 into `out_rot` when `out_rot != nullptr`.
 *     - Literal 0-ULP match with separate `trellis_gemv` x2 + `fwht128_scale` x2 + activation,
 *       and literal 0-ULP Law-7 batch invariance across M = 1..16+!
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ float exl3_eval_act(
    float g, float u, uint32_t act_kind, float clamp_lim)
{
    if (act_kind == 1u) return gelu_tanh_f32(g) * u;
    if (act_kind == 3u) {
        float s = silu_f32(g);
        if (clamp_lim > 0.0f) {
            s = fminf(s, clamp_lim);
            u = fminf(fmaxf(u, -clamp_lim), clamp_lim);
        }
        return s * u;
    }
    if (act_kind == 2u || clamp_lim > 0.0f) {
        if (clamp_lim > 0.0f) {
            g = fminf(g, clamp_lim);
            u = fminf(fmaxf(u, -clamp_lim), clamp_lim);
        }
    }
    return silu_f32(g) * u;
}

static __device__ __forceinline__ float exl3_fwht128_warp_stage(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t st = 1u; st < 32u; st <<= 1u) {
        const float partner = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(st));
        v = ((lane & st) == 0u) ? (v + partner) : (partner - v);
    }
    return v;
}

static __device__ __forceinline__ float exl3_fwht128_cross_stage(const float* s_buf128, uint32_t ltid) {
    const uint32_t lw   = ltid >> 5u;
    const uint32_t lane = ltid & 31u;
    const float x0 = s_buf128[lane];
    const float x1 = s_buf128[32u + lane];
    const float x2 = s_buf128[64u + lane];
    const float x3 = s_buf128[96u + lane];
    const float a  = ((lw & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
    const float b  = ((lw & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
    return ((lw & 2u) != 0u) ? (a - b) : (a + b);
}

template <uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(256, (BITS2_SPEC == 8u) ? 3 : 2)
void k_exl3_fused_gu_swiglu_m1(
    const uint16_t* __restrict__ trellis_g,
    const float*    __restrict__ sv_g,
    const uint16_t* __restrict__ trellis_u,
    const float*    __restrict__ sv_u,
    const float*    __restrict__ x_rot,
    float*          __restrict__ out,
    const float*    __restrict__ su_down,
    float*          __restrict__ out_rot,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K,
    uint32_t bits2, uint32_t act_kind, float clamp_lim, uint32_t apply_out_fwht)
{
    BE_PDL_ENTRY();
    const uint32_t tn_base = blockIdx.x << 3u; /* 8 tn tiles = 128 cols = 1 FWHT-128 block */
    const uint32_t m0      = blockIdx.y;
    const uint32_t tk      = K >> 4u;
    const uint32_t tn      = N_pad >> 4u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u; /* 0..7 */
    const uint32_t tg      = warp >> 2u; /* 0: tiles 0..3, 1: tiles 4..7 */
    const uint32_t kw      = warp & 3u;  /* 0..3 exact 4-warp K-split */
    const uint32_t lane    = tid & 31u;
    const uint32_t k_off   = (lane & 3u) << 1u;

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ __align__(16) union {
            uint32_t ring[8][65];
            struct {
                float red_g[8][4][17];
                float red_u[8][4][17];
            } r;
            float fwht[2][128];
        } s_mem;

        if (m0 < M && tn_base < tn) {
            const uint32_t words = bits2 << 3u;
            const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
            const float* xm = x_rot + static_cast<size_t>(m0) * K;
            float ag0[4], ag1[4], au0[4], au1[4];
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) { ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f; }

            for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                const uint32_t kb = (tk_idx << 4u) + k_off;
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                const size_t row_off = static_cast<size_t>(tk_idx) * tile_stride_u16
                                     + static_cast<size_t>(tn_base + (tg << 2u)) * words;
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    float wg[8], wu[8];
                    exl3_decode_lane8_generic<VARIANT>(
                        trellis_g + row_off + static_cast<size_t>(t) * words, s_mem.ring[warp], lane, bits2, wg);
                    ag0[t] = fmaf(wg[0], xa.x, fmaf(wg[1], xa.y, fmaf(wg[2], xb.x, fmaf(wg[3], xb.y, ag0[t]))));
                    ag1[t] = fmaf(wg[4], xa.x, fmaf(wg[5], xa.y, fmaf(wg[6], xb.x, fmaf(wg[7], xb.y, ag1[t]))));
                    exl3_decode_lane8_generic<VARIANT>(
                        trellis_u + row_off + static_cast<size_t>(t) * words, s_mem.ring[warp], lane, bits2, wu);
                    au0[t] = fmaf(wu[0], xa.x, fmaf(wu[1], xa.y, fmaf(wu[2], xb.x, fmaf(wu[3], xb.y, au0[t]))));
                    au1[t] = fmaf(wu[4], xa.x, fmaf(wu[5], xa.y, fmaf(wu[6], xb.x, fmaf(wu[7], xb.y, au1[t]))));
                }
            }
            __syncthreads();
            const uint32_t tc0 = lane >> 2u;
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t tl = (tg << 2u) + t;
                ag0[t] += __shfl_xor_sync(0xffffffffu, ag0[t], 1); ag0[t] += __shfl_xor_sync(0xffffffffu, ag0[t], 2);
                ag1[t] += __shfl_xor_sync(0xffffffffu, ag1[t], 1); ag1[t] += __shfl_xor_sync(0xffffffffu, ag1[t], 2);
                au0[t] += __shfl_xor_sync(0xffffffffu, au0[t], 1); au0[t] += __shfl_xor_sync(0xffffffffu, au0[t], 2);
                au1[t] += __shfl_xor_sync(0xffffffffu, au1[t], 1); au1[t] += __shfl_xor_sync(0xffffffffu, au1[t], 2);
                if ((lane & 3u) == 0u) {
                    s_mem.r.red_g[tl][kw][tc0]      = ag0[t];
                    s_mem.r.red_g[tl][kw][tc0 + 8u] = ag1[t];
                    s_mem.r.red_u[tl][kw][tc0]      = au0[t];
                    s_mem.r.red_u[tl][kw][tc0 + 8u] = au1[t];
                }
            }
            __syncthreads();

            const uint32_t grp  = tid >> 7u; /* 0 = gate, 1 = up */
            const uint32_t ltid = tid & 127u;
            const uint32_t tl   = ltid >> 4u;
            const uint32_t tc   = ltid & 15u;
            float val = (grp == 0u)
                ? (((s_mem.r.red_g[tl][0][tc] + s_mem.r.red_g[tl][1][tc]) + s_mem.r.red_g[tl][2][tc]) + s_mem.r.red_g[tl][3][tc])
                : (((s_mem.r.red_u[tl][0][tc] + s_mem.r.red_u[tl][1][tc]) + s_mem.r.red_u[tl][2][tc]) + s_mem.r.red_u[tl][3][tc]);
            __syncthreads();

            if (apply_out_fwht != 0u) {
                s_mem.fwht[grp][ltid] = exl3_fwht128_warp_stage(val, lane);
                __syncthreads();
                val = exl3_fwht128_cross_stage(s_mem.fwht[grp], ltid);
                __syncthreads();
            }
            if (grp == 1u) s_mem.fwht[1][ltid] = val;
            __syncthreads();

            const uint32_t d = (tn_base << 4u) + ltid;
            float act = 0.0f;
            if (grp == 0u) {
                const float extra = (apply_out_fwht != 0u) ? (1.0f / 128.0f) : 1.0f;
                const float sc_g  = (sv_g && d < N_out) ? __ldg(&sv_g[d]) : 1.0f;
                const float sc_u  = (sv_u && d < N_out) ? __ldg(&sv_u[d]) : 1.0f;
                const float gv    = val * (sc_g * extra);
                const float uv    = s_mem.fwht[1][ltid] * (sc_u * extra);
                act = exl3_eval_act(gv, uv, act_kind, clamp_lim);
                if (d < N_out && out != nullptr) {
                    out[static_cast<size_t>(m0) * N_out + d] = act;
                }
            }
            if (out_rot != nullptr) {
                float rv = (grp == 0u && d < N_out) ? (act * (su_down ? __ldg(&su_down[d]) : 1.0f)) : 0.0f;
                if (grp == 0u) s_mem.fwht[0][ltid] = exl3_fwht128_warp_stage(rv, lane);
                __syncthreads();
                if (grp == 0u) {
                    out_rot[static_cast<size_t>(m0) * N_pad + d] = exl3_fwht128_cross_stage(s_mem.fwht[0], ltid);
                }
            }
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = 4u * n_u32;
        constexpr uint32_t max_u4    = 4u * BITS2_SPEC;
        constexpr bool     USE_L256  = (BITS2_SPEC == 3u || BITS2_SPEC == 5u || BITS2_SPEC == 8u);
        (void)bits2;

        __shared__ __align__(16) union {
            uint32_t tile[8][slab_u32];
            struct {
                float red_g[8][4][17];
                float red_u[8][4][17];
            } r;
            float fwht[2][128];
        } s_mem;

        if (m0 < M && tn_base < tn) {
            const uint4* base_g = reinterpret_cast<const uint4*>(
                trellis_g + static_cast<size_t>(tn_base + (tg << 2u)) * (BITS2_SPEC << 3u));
            const uint4* base_u = reinterpret_cast<const uint4*>(
                trellis_u + static_cast<size_t>(tn_base + (tg << 2u)) * (BITS2_SPEC << 3u));
            const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;
            const float* xm = x_rot + static_cast<size_t>(m0) * K;
            float ag0[4], ag1[4], au0[4], au1[4];
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) { ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f; }

            const uint32_t i_base = lane << 3u;
            const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
            const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
            const uint32_t wi0    = start0 >> 5u;
            const uint32_t bit0   = start0 & 31u;
            const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
            const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
            const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

            auto ld_u4_sel = [&](const uint4* p, size_t idx) -> uint4 {
                if constexpr (USE_L256) return ld_stream_u4_l256(p, idx);
                else                    return ld_stream_u4(p, idx);
            };
            auto ld_slab = [&](const uint4* base_ptr, uint32_t tki, uint4& va, uint4& vb) {
                const uint4* p = base_ptr + static_cast<size_t>(tki) * stride_u4;
                if constexpr (max_u4 == 32u) {
                    va = ld_u4_sel(p, lane);
                } else {
                    va = (lane < max_u4) ? ld_u4_sel(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                }
                if constexpr (max_u4 > 32u) {
                    vb = (lane + 32u < max_u4) ? ld_u4_sel(p, lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
                }
            };
            auto stage_and_dot = [&](uint4 va, uint4 vb, float2 xa, float2 xb, float (&a0)[4], float (&a1)[4]) {
                if constexpr (max_u4 == 32u) {
                    *reinterpret_cast<uint4*>(&s_mem.tile[warp][lane << 2u]) = va;
                } else {
                    if (lane < max_u4) *reinterpret_cast<uint4*>(&s_mem.tile[warp][lane << 2u]) = va;
                }
                if constexpr (max_u4 > 32u) {
                    if (lane + 32u < max_u4) *reinterpret_cast<uint4*>(&s_mem.tile[warp][(lane + 32u) << 2u]) = vb;
                }
                __syncwarp();
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    float w[8];
                    if constexpr (BITS2_SPEC == 8u) {
                        exl3_decode_lane8_bits8_word<VARIANT>(s_mem.tile[warp][(t << 5u) + lane], lane, w);
                    } else {
                        uint16_t st[8];
                        exl3_extract_states8_from_smem<BITS2_SPEC>(
                            &s_mem.tile[warp][t * n_u32], wi0, wi1, wi2, wi3, bit0, st);
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; j += 2u) {
                            exl3_decode_codebook_pair<VARIANT>(st[j], st[j + 1u], w[j], w[j + 1u]);
                        }
                    }
                    a0[t] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[t]))));
                    a1[t] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[t]))));
                }
                __syncwarp();
            };

            if (kw < tk) {
                uint4 va_g{}, vb_g{};
                ld_slab(base_g, kw, va_g, vb_g);
                for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                    uint4 va_u{}, vb_u{};
                    ld_slab(base_u, tk_idx, va_u, vb_u);
                    const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + (tk_idx << 4u) + k_off));
                    const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + (tk_idx << 4u) + k_off + 8u));
                    stage_and_dot(va_g, vb_g, xa, xb, ag0, ag1);
                    uint4 va_gn{}, vb_gn{};
                    if (tk_idx + 4u < tk) ld_slab(base_g, tk_idx + 4u, va_gn, vb_gn);
                    stage_and_dot(va_u, vb_u, xa, xb, au0, au1);
                    va_g = va_gn; vb_g = vb_gn;
                }
            }
            __syncthreads();

            const uint32_t tc0 = lane >> 2u;
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t tl = (tg << 2u) + t;
                ag0[t] += __shfl_xor_sync(0xffffffffu, ag0[t], 1); ag0[t] += __shfl_xor_sync(0xffffffffu, ag0[t], 2);
                ag1[t] += __shfl_xor_sync(0xffffffffu, ag1[t], 1); ag1[t] += __shfl_xor_sync(0xffffffffu, ag1[t], 2);
                au0[t] += __shfl_xor_sync(0xffffffffu, au0[t], 1); au0[t] += __shfl_xor_sync(0xffffffffu, au0[t], 2);
                au1[t] += __shfl_xor_sync(0xffffffffu, au1[t], 1); au1[t] += __shfl_xor_sync(0xffffffffu, au1[t], 2);
                if ((lane & 3u) == 0u) {
                    s_mem.r.red_g[tl][kw][tc0]      = ag0[t];
                    s_mem.r.red_g[tl][kw][tc0 + 8u] = ag1[t];
                    s_mem.r.red_u[tl][kw][tc0]      = au0[t];
                    s_mem.r.red_u[tl][kw][tc0 + 8u] = au1[t];
                }
            }
            __syncthreads();

            const uint32_t grp  = tid >> 7u; /* 0 = gate, 1 = up */
            const uint32_t ltid = tid & 127u;
            const uint32_t tl   = ltid >> 4u;
            const uint32_t tc   = ltid & 15u;
            float val = (grp == 0u)
                ? (((s_mem.r.red_g[tl][0][tc] + s_mem.r.red_g[tl][1][tc]) + s_mem.r.red_g[tl][2][tc]) + s_mem.r.red_g[tl][3][tc])
                : (((s_mem.r.red_u[tl][0][tc] + s_mem.r.red_u[tl][1][tc]) + s_mem.r.red_u[tl][2][tc]) + s_mem.r.red_u[tl][3][tc]);
            __syncthreads();

            if (apply_out_fwht != 0u) {
                s_mem.fwht[grp][ltid] = exl3_fwht128_warp_stage(val, lane);
                __syncthreads();
                val = exl3_fwht128_cross_stage(s_mem.fwht[grp], ltid);
                __syncthreads();
            }
            if (grp == 1u) s_mem.fwht[1][ltid] = val;
            __syncthreads();

            const uint32_t d = (tn_base << 4u) + ltid;
            float act = 0.0f;
            if (grp == 0u) {
                const float extra = (apply_out_fwht != 0u) ? (1.0f / 128.0f) : 1.0f;
                const float sc_g  = (sv_g && d < N_out) ? __ldg(&sv_g[d]) : 1.0f;
                const float sc_u  = (sv_u && d < N_out) ? __ldg(&sv_u[d]) : 1.0f;
                const float gv    = val * (sc_g * extra);
                const float uv    = s_mem.fwht[1][ltid] * (sc_u * extra);
                act = exl3_eval_act(gv, uv, act_kind, clamp_lim);
                if (d < N_out && out != nullptr) {
                    out[static_cast<size_t>(m0) * N_out + d] = act;
                }
            }
            if (out_rot != nullptr) {
                float rv = (grp == 0u && d < N_out) ? (act * (su_down ? __ldg(&su_down[d]) : 1.0f)) : 0.0f;
                if (grp == 0u) s_mem.fwht[0][ltid] = exl3_fwht128_warp_stage(rv, lane);
                __syncthreads();
                if (grp == 0u) {
                    out_rot[static_cast<size_t>(m0) * N_pad + d] = exl3_fwht128_cross_stage(s_mem.fwht[0], ltid);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* M > 1 Fused EXL3 Gate+Up+SwiGLU (MB in {4, 8}, 512 threads = 4 tn_grp x 4 kw, zero spills across all 4 arches!) */
template <int MB, uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(512, ((MB == 4 && BITS2_SPEC >= 3u && BITS2_SPEC <= 8u) || (MB == 8 && BITS2_SPEC == 8u)) ? 2 : 1)
void k_exl3_fused_gu_swiglu_mb(
    const uint16_t* __restrict__ trellis_g,
    const float*    __restrict__ sv_g,
    const uint16_t* __restrict__ trellis_u,
    const float*    __restrict__ sv_u,
    const float*    __restrict__ x_rot,
    float*          __restrict__ out,
    const float*    __restrict__ su_down,
    float*          __restrict__ out_rot,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K,
    uint32_t bits2, uint32_t act_kind, float clamp_lim, uint32_t apply_out_fwht)
{
    static_assert(MB == 4 || MB == 8, "MB must be in {4, 8}");
    BE_PDL_ENTRY();
    const uint32_t tn_base = blockIdx.x << 3u; /* 8 tn tiles = 128 cols */
    const uint32_t m0      = blockIdx.y * static_cast<uint32_t>(MB);
    const uint32_t tk      = K >> 4u;
    const uint32_t tn      = N_pad >> 4u;

    __shared__ __align__(16) float s_yh_g[MB][128];
    __shared__ __align__(16) float s_yh_u[MB][128];

    if constexpr (BITS2_SPEC == 0u) {
        __shared__ __align__(16) union {
            struct {
                float    x[MB][16][16];
                uint32_t ring[16][65];
            } stage;
            struct {
                float red_g[4][4][MB][16];
                float red_u[4][4][MB][16];
            } r;
            float fwht[4][128];
        } s_buf;

        if (m0 < M && tn_base < tn) {
            const uint32_t tid    = threadIdx.x;
            const uint32_t warp   = tid >> 5u;
            const uint32_t tn_grp = warp >> 2u;
            const uint32_t kw     = warp & 3u;
            const uint32_t lane   = tid & 31u;
            const uint32_t words  = bits2 << 3u;
            const uint32_t m_cnt  = min(static_cast<uint32_t>(MB), M - m0);
            const uint32_t k_off  = (lane & 3u) << 1u;
            const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
            const uint32_t f4_idx = tid & 63u;
            const uint32_t r_off  = tid >> 6u;
            const uint32_t s_tk   = f4_idx >> 2u;
            const uint32_t s_c4   = (f4_idx & 3u) << 2u;

            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t tni = tn_base + (half << 2u) + tn_grp;
                const uint16_t* bg = trellis_g + static_cast<size_t>(tni) * words;
                const uint16_t* bu = trellis_u + static_cast<size_t>(tni) * words;
                float ag0[MB], ag1[MB], au0[MB], au1[MB];
                #pragma unroll
                for (int u = 0; u < MB; ++u) { ag0[u] = 0.0f; ag1[u] = 0.0f; au0[u] = 0.0f; au1[u] = 0.0f; }

                if (m_cnt < static_cast<uint32_t>(MB)) {
                    for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 8u) {
                        const uint32_t u = ub + r_off;
                        if (u < static_cast<uint32_t>(MB)) {
                            *reinterpret_cast<float4*>(&s_buf.stage.x[u][s_tk][s_c4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                }
                for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                    const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                    const bool k_ok = (g_k < K);
                    for (uint32_t ub = 0u; ub < m_cnt; ub += 8u) {
                        const uint32_t u = ub + r_off;
                        if (u < m_cnt) {
                            float4 v4 = k_ok
                                ? __ldg(reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(m0 + u) * K + g_k))
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            *reinterpret_cast<float4*>(&s_buf.stage.x[u][s_tk][s_c4]) = v4;
                        }
                    }
                    __syncthreads();
                    #pragma unroll 1
                    for (uint32_t step = 0u; step < 4u; ++step) {
                        const uint32_t loc_tk = (step << 2u) + kw;
                        const uint32_t tk_idx = tk0 + loc_tk;
                        if (tk_idx < tk) {
                            float wg[8], wu[8];
                            exl3_decode_lane8_generic<VARIANT>(
                                bg + static_cast<size_t>(tk_idx) * tile_stride_u16, s_buf.stage.ring[warp], lane, bits2, wg);
                            exl3_decode_lane8_generic<VARIANT>(
                                bu + static_cast<size_t>(tk_idx) * tile_stride_u16, s_buf.stage.ring[warp], lane, bits2, wu);
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                                const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                                ag0[u] = fmaf(wg[0], xa.x, fmaf(wg[1], xa.y, fmaf(wg[2], xb.x, fmaf(wg[3], xb.y, ag0[u]))));
                                ag1[u] = fmaf(wg[4], xa.x, fmaf(wg[5], xa.y, fmaf(wg[6], xb.x, fmaf(wg[7], xb.y, ag1[u]))));
                                au0[u] = fmaf(wu[0], xa.x, fmaf(wu[1], xa.y, fmaf(wu[2], xb.x, fmaf(wu[3], xb.y, au0[u]))));
                                au1[u] = fmaf(wu[4], xa.x, fmaf(wu[5], xa.y, fmaf(wu[6], xb.x, fmaf(wu[7], xb.y, au1[u]))));
                            }
                        }
                    }
                    __syncthreads();
                }

                const uint32_t tc0 = lane >> 2u;
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    ag0[u] += __shfl_xor_sync(0xffffffffu, ag0[u], 1); ag0[u] += __shfl_xor_sync(0xffffffffu, ag0[u], 2);
                    ag1[u] += __shfl_xor_sync(0xffffffffu, ag1[u], 1); ag1[u] += __shfl_xor_sync(0xffffffffu, ag1[u], 2);
                    au0[u] += __shfl_xor_sync(0xffffffffu, au0[u], 1); au0[u] += __shfl_xor_sync(0xffffffffu, au0[u], 2);
                    au1[u] += __shfl_xor_sync(0xffffffffu, au1[u], 1); au1[u] += __shfl_xor_sync(0xffffffffu, au1[u], 2);
                    if ((lane & 3u) == 0u) {
                        s_buf.r.red_g[tn_grp][kw][u][tc0]      = ag0[u];
                        s_buf.r.red_g[tn_grp][kw][u][tc0 + 8u] = ag1[u];
                        s_buf.r.red_u[tn_grp][kw][u][tc0]      = au0[u];
                        s_buf.r.red_u[tn_grp][kw][u][tc0 + 8u] = au1[u];
                    }
                }
                __syncthreads();

                const uint32_t tot_half = 4u * static_cast<uint32_t>(MB) * 16u;
                for (uint32_t idx = tid; idx < tot_half; idx += 512u) {
                    const uint32_t tc  = idx & 15u;
                    const uint32_t tmp = idx >> 4u;
                    const uint32_t u   = tmp % static_cast<uint32_t>(MB);
                    const uint32_t tl  = tmp / static_cast<uint32_t>(MB);
                    const uint32_t col = ((half << 2u) + tl) * 16u + tc;
                    s_yh_g[u][col] = ((s_buf.r.red_g[tl][0][u][tc] + s_buf.r.red_g[tl][1][u][tc])
                                    + s_buf.r.red_g[tl][2][u][tc]) + s_buf.r.red_g[tl][3][u][tc];
                    s_yh_u[u][col] = ((s_buf.r.red_u[tl][0][u][tc] + s_buf.r.red_u[tl][1][u][tc])
                                    + s_buf.r.red_u[tl][2][u][tc]) + s_buf.r.red_u[tl][3][u][tc];
                }
                __syncthreads();
            }

            const uint32_t grp  = tid >> 7u; /* 0..3: (0=u0 gate, 1=u0 up, 2=u1 gate, 3=u1 up) */
            const uint32_t ltid = tid & 127u;
            const uint32_t d    = (tn_base << 4u) + ltid;
            const float extra   = (apply_out_fwht != 0u) ? (1.0f / 128.0f) : 1.0f;
            const float sc_g    = (sv_g && d < N_out) ? __ldg(&sv_g[d]) : 1.0f;
            const float sc_u    = (sv_u && d < N_out) ? __ldg(&sv_u[d]) : 1.0f;
            const float su_v    = (out_rot != nullptr && su_down != nullptr && d < N_out) ? __ldg(&su_down[d]) : 1.0f;

            for (uint32_t ub = 0u; ub < static_cast<uint32_t>(MB); ub += 2u) {
                const uint32_t u     = ub + (grp >> 1u);
                const bool     is_up = ((grp & 1u) != 0u);
                float val = is_up ? s_yh_u[u][ltid] : s_yh_g[u][ltid];
                if (apply_out_fwht != 0u) {
                    s_buf.fwht[grp][ltid] = exl3_fwht128_warp_stage(val, lane);
                    __syncthreads();
                    val = exl3_fwht128_cross_stage(s_buf.fwht[grp], ltid);
                    __syncthreads();
                }
                if (is_up) s_buf.fwht[grp][ltid] = val;
                __syncthreads();

                float act = 0.0f;
                if (!is_up && u < m_cnt) {
                    const float gv = val * (sc_g * extra);
                    const float uv = s_buf.fwht[grp + 1u][ltid] * (sc_u * extra);
                    act = exl3_eval_act(gv, uv, act_kind, clamp_lim);
                    if (d < N_out && out != nullptr) {
                        out[static_cast<size_t>(m0 + u) * N_out + d] = act;
                    }
                }
                if (out_rot != nullptr) {
                    const float rv = (!is_up && u < m_cnt && d < N_out) ? (act * su_v) : 0.0f;
                    if (!is_up) s_buf.fwht[grp][ltid] = exl3_fwht128_warp_stage(rv, lane);
                    __syncthreads();
                    if (!is_up && u < m_cnt) {
                        out_rot[static_cast<size_t>(m0 + u) * N_pad + d] = exl3_fwht128_cross_stage(s_buf.fwht[grp], ltid);
                    }
                    __syncthreads();
                } else {
                    __syncthreads();
                }
            }
        }
    } else {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        constexpr uint32_t slab_u32  = 4u * n_u32;
        constexpr uint32_t max_u4    = 4u * BITS2_SPEC;
        constexpr bool     USE_L256  = (BITS2_SPEC == 3u || BITS2_SPEC == 5u || BITS2_SPEC == 8u);
        (void)bits2;

        __shared__ __align__(16) union {
            struct {
                float    x[MB][16][16];
                uint32_t t[4][4][slab_u32];
            } stage;
            float red[4][4][MB][16];
            float fwht[4][128];
        } s_buf;

        if (m0 < M && tn_base < tn) {
            const uint32_t tid    = threadIdx.x;
            const uint32_t warp   = tid >> 5u;
            const uint32_t tn_grp = warp >> 2u;
            const uint32_t kw     = warp & 3u;
            const uint32_t lane   = tid & 31u;
            const uint32_t m_cnt  = min(static_cast<uint32_t>(MB), M - m0);
            const uint32_t k_off  = (lane & 3u) << 1u;
            const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;
            const uint32_t f4_idx = tid & 63u;
            const uint32_t r_off  = tid >> 6u;
            const uint32_t s_tk   = f4_idx >> 2u;
            const uint32_t s_c4   = (f4_idx & 3u) << 2u;

            const uint32_t i_base = lane << 3u;
            const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
            const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
            const uint32_t wi0    = start0 >> 5u;
            const uint32_t bit0   = start0 & 31u;
            const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
            const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
            const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;

            auto ld_u4_mb = [&](const uint4* p, size_t idx) -> uint4 {
                if constexpr (USE_L256) return ld_stream_u4_l256(p, idx);
                else                    return ld_stream_u4(p, idx);
            };
            auto ld_t16_reg = [&](const uint4* base_ptr, uint32_t tk0, uint4& va, uint4& vb) {
                const uint32_t ld_tk = tk0 + (tn_grp << 2u) + kw;
                if (ld_tk < tk) {
                    const uint4* p = base_ptr + static_cast<size_t>(ld_tk) * stride_u4;
                    if constexpr (max_u4 == 32u) {
                        va = ld_u4_mb(p, lane);
                    } else {
                        va = (lane < max_u4) ? ld_u4_mb(p, lane) : make_uint4(0u, 0u, 0u, 0u);
                    }
                    if constexpr (max_u4 > 32u) {
                        vb = (lane + 32u < max_u4) ? ld_u4_mb(p, lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto run_one_matrix = [&](const uint4* base_ptr, uint32_t half, float (&dst_yh)[MB][128]) {
                /* Single live accumulator set (16 regs for MB=8 instead of 32!) -> 2 CTAs/SM occupancy! */
                float a0[MB], a1[MB];
                #pragma unroll
                for (int u = 0; u < MB; ++u) { a0[u] = 0.0f; a1[u] = 0.0f; }

                if (m_cnt < static_cast<uint32_t>(MB)) {
                    for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 8u) {
                        const uint32_t u = ub + r_off;
                        if (u < static_cast<uint32_t>(MB)) {
                            *reinterpret_cast<float4*>(&s_buf.stage.x[u][s_tk][s_c4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                }
                uint4 va_cur{}, vb_cur{};
                ld_t16_reg(base_ptr, 0u, va_cur, vb_cur);

                for (uint32_t tk0 = 0u; tk0 < tk; tk0 += 16u) {
                    const uint32_t g_k = (tk0 << 4u) + (f4_idx << 2u);
                    const bool k_ok = (g_k < K);
                    for (uint32_t ub = 0u; ub < m_cnt; ub += 8u) {
                        const uint32_t u = ub + r_off;
                        if (u < m_cnt) {
                            float4 v4 = k_ok
                                ? __ldg(reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(m0 + u) * K + g_k))
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            *reinterpret_cast<float4*>(&s_buf.stage.x[u][s_tk][s_c4]) = v4;
                        }
                    }
                    if constexpr (max_u4 == 32u) {
                        *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][lane << 2u]) = va_cur;
                    } else {
                        if (lane < max_u4) *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][lane << 2u]) = va_cur;
                    }
                    if constexpr (max_u4 > 32u) {
                        if (lane + 32u < max_u4) *reinterpret_cast<uint4*>(&s_buf.stage.t[tn_grp][kw][(lane + 32u) << 2u]) = vb_cur;
                    }
                    __syncthreads();

                    uint4 va_nxt{}, vb_nxt{};
                    if (tk0 + 16u < tk) ld_t16_reg(base_ptr, tk0 + 16u, va_nxt, vb_nxt);

                    #pragma unroll 1
                    for (uint32_t step = 0u; step < 4u; ++step) {
                        const uint32_t loc_tk = (step << 2u) + kw;
                        if (tk0 + loc_tk < tk) {
                            float w[8];
                            if constexpr (BITS2_SPEC == 8u) {
                                const uint32_t wc = s_buf.stage.t[step][kw][(tn_grp << 5u) + lane];
                                exl3_decode_lane8_bits8_word<VARIANT>(wc, lane, w);
                            } else {
                                uint16_t st[8];
                                exl3_extract_states8_from_smem<BITS2_SPEC>(
                                    &s_buf.stage.t[step][kw][tn_grp * n_u32], wi0, wi1, wi2, wi3, bit0, st);
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; j += 2u) {
                                    exl3_decode_codebook_pair<VARIANT>(st[j], st[j + 1u], w[j], w[j + 1u]);
                                }
                            }
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float2 xa = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off]);
                                const float2 xb = *reinterpret_cast<const float2*>(&s_buf.stage.x[u][loc_tk][k_off + 8u]);
                                a0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[u]))));
                                a1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[u]))));
                            }
                        }
                    }
                    va_cur = va_nxt; vb_cur = vb_nxt;
                    __syncthreads();
                }

                const uint32_t tc0 = lane >> 2u;
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    a0[u] += __shfl_xor_sync(0xffffffffu, a0[u], 1); a0[u] += __shfl_xor_sync(0xffffffffu, a0[u], 2);
                    a1[u] += __shfl_xor_sync(0xffffffffu, a1[u], 1); a1[u] += __shfl_xor_sync(0xffffffffu, a1[u], 2);
                    if ((lane & 3u) == 0u) {
                        s_buf.red[tn_grp][kw][u][tc0]      = a0[u];
                        s_buf.red[tn_grp][kw][u][tc0 + 8u] = a1[u];
                    }
                }
                __syncthreads();

                const uint32_t tot_half = 4u * static_cast<uint32_t>(MB) * 16u;
                for (uint32_t idx = tid; idx < tot_half; idx += 512u) {
                    const uint32_t tc  = idx & 15u;
                    const uint32_t tmp = idx >> 4u;
                    const uint32_t u   = tmp % static_cast<uint32_t>(MB);
                    const uint32_t tl  = tmp / static_cast<uint32_t>(MB);
                    const uint32_t col = ((half << 2u) + tl) * 16u + tc;
                    dst_yh[u][col] = ((s_buf.red[tl][0][u][tc] + s_buf.red[tl][1][u][tc])
                                    + s_buf.red[tl][2][u][tc]) + s_buf.red[tl][3][u][tc];
                }
                __syncthreads();
            };

            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t h_tn = tn_base + (half << 2u);
                const uint4* base_g = reinterpret_cast<const uint4*>(
                    trellis_g + static_cast<size_t>(h_tn) * (BITS2_SPEC << 3u));
                const uint4* base_u = reinterpret_cast<const uint4*>(
                    trellis_u + static_cast<size_t>(h_tn) * (BITS2_SPEC << 3u));
                run_one_matrix(base_g, half, s_yh_g);
                run_one_matrix(base_u, half, s_yh_u);
            }

            const uint32_t grp  = tid >> 7u;
            const uint32_t ltid = tid & 127u;
            const uint32_t d    = (tn_base << 4u) + ltid;
            const float extra   = (apply_out_fwht != 0u) ? (1.0f / 128.0f) : 1.0f;
            const float sc_g    = (sv_g && d < N_out) ? __ldg(&sv_g[d]) : 1.0f;
            const float sc_u    = (sv_u && d < N_out) ? __ldg(&sv_u[d]) : 1.0f;
            const float su_v    = (out_rot != nullptr && su_down != nullptr && d < N_out) ? __ldg(&su_down[d]) : 1.0f;

            for (uint32_t ub = 0u; ub < static_cast<uint32_t>(MB); ub += 2u) {
                const uint32_t u     = ub + (grp >> 1u);
                const bool     is_up = ((grp & 1u) != 0u);
                float val = is_up ? s_yh_u[u][ltid] : s_yh_g[u][ltid];
                if (apply_out_fwht != 0u) {
                    s_buf.fwht[grp][ltid] = exl3_fwht128_warp_stage(val, lane);
                    __syncthreads();
                    val = exl3_fwht128_cross_stage(s_buf.fwht[grp], ltid);
                    __syncthreads();
                }
                if (is_up) s_buf.fwht[grp][ltid] = val;
                __syncthreads();

                float act = 0.0f;
                if (!is_up && u < m_cnt) {
                    const float gv = val * (sc_g * extra);
                    const float uv = s_buf.fwht[grp + 1u][ltid] * (sc_u * extra);
                    act = exl3_eval_act(gv, uv, act_kind, clamp_lim);
                    if (d < N_out && out != nullptr) {
                        out[static_cast<size_t>(m0 + u) * N_out + d] = act;
                    }
                }
                if (out_rot != nullptr) {
                    const float rv = (!is_up && u < m_cnt && d < N_out) ? (act * su_v) : 0.0f;
                    if (!is_up) s_buf.fwht[grp][ltid] = exl3_fwht128_warp_stage(rv, lane);
                    __syncthreads();
                    if (!is_up && u < m_cnt) {
                        out_rot[static_cast<size_t>(m0 + u) * N_pad + d] = exl3_fwht128_cross_stage(s_buf.fwht[grp], ltid);
                    }
                    __syncthreads();
                } else {
                    __syncthreads();
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_exl3_fused_gu_swiglu(
    const uint16_t* trellis_g,
    const float*    sv_g,
    const uint16_t* trellis_u,
    const float*    sv_u,
    const float*    x_rot,
    float*          out,
    uint32_t M, uint32_t N_pad, uint32_t K,
    uint32_t bits2, uint32_t variant,
    uint32_t act_kind = 0u,
    float clamp_lim = 0.0f,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true,
    uint32_t N_out = 0u,
    const float* su_down = nullptr,
    float* out_rot = nullptr,
    bool apply_out_fwht = true)
{
    if (M == 0u || N_pad == 0u || K == 0u || (N_pad & 127u) != 0u || (K & 15u) != 0u) return cudaErrorInvalidValue;
    if (bits2 < 2u || bits2 > 16u || variant > 2u || !trellis_g || !trellis_u || !x_rot) return cudaErrorInvalidValue;
    if (!out && !out_rot) return cudaErrorInvalidValue;
    const uint32_t n_out = (N_out == 0u) ? N_pad : N_out;
    if (n_out > N_pad) return cudaErrorInvalidValue;

    const uint32_t n_blk128  = N_pad >> 7u;
    const uint32_t fwht_flag = apply_out_fwht ? 1u : 0u;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(trellis_g) & 15ULL) == 0ULL)
                        && ((reinterpret_cast<uintptr_t>(trellis_u) & 15ULL) == 0ULL);

    if (M == 1u) {
        auto launch_m1 = [&](auto b2_tag) -> cudaError_t {
            constexpr uint32_t B2 = decltype(b2_tag)::value;
            const dim3 grid(n_blk128, 1u);
            if (variant == 0u) return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_exl3_fused_gu_swiglu_m1<0u, B2>, trellis_g, sv_g, trellis_u, sv_u, x_rot, out, su_down, out_rot, M, N_pad, n_out, K, bits2, act_kind, clamp_lim, fwht_flag);
            if (variant == 1u) return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_exl3_fused_gu_swiglu_m1<1u, B2>, trellis_g, sv_g, trellis_u, sv_u, x_rot, out, su_down, out_rot, M, N_pad, n_out, K, bits2, act_kind, clamp_lim, fwht_flag);
            return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl, k_exl3_fused_gu_swiglu_m1<2u, B2>, trellis_g, sv_g, trellis_u, sv_u, x_rot, out, su_down, out_rot, M, N_pad, n_out, K, bits2, act_kind, clamp_lim, fwht_flag);
        };
        if (aligned16) {
            if (bits2 == 8u)  return launch_m1(std::integral_constant<uint32_t, 8u>{});
            if (bits2 == 6u)  return launch_m1(std::integral_constant<uint32_t, 6u>{});
            if (bits2 == 7u)  return launch_m1(std::integral_constant<uint32_t, 7u>{});
            if (bits2 == 5u)  return launch_m1(std::integral_constant<uint32_t, 5u>{});
            if (bits2 == 4u)  return launch_m1(std::integral_constant<uint32_t, 4u>{});
            if (bits2 == 3u)  return launch_m1(std::integral_constant<uint32_t, 3u>{});
            if (bits2 == 12u) return launch_m1(std::integral_constant<uint32_t, 12u>{});
            if (bits2 == 16u) return launch_m1(std::integral_constant<uint32_t, 16u>{});
        }
        return launch_m1(std::integral_constant<uint32_t, 0u>{});
    }

    auto dispatch_mb_b2 = [&](auto mb_tag, auto b2_tag) -> cudaError_t {
        constexpr int      MB = decltype(mb_tag)::value;
        constexpr uint32_t B2 = decltype(b2_tag)::value;
        const dim3 grid(n_blk128, (M + static_cast<uint32_t>(MB) - 1u) / static_cast<uint32_t>(MB));
        if (variant == 0u) return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl, k_exl3_fused_gu_swiglu_mb<MB, 0u, B2>, trellis_g, sv_g, trellis_u, sv_u, x_rot, out, su_down, out_rot, M, N_pad, n_out, K, bits2, act_kind, clamp_lim, fwht_flag);
        if (variant == 1u) return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl, k_exl3_fused_gu_swiglu_mb<MB, 1u, B2>, trellis_g, sv_g, trellis_u, sv_u, x_rot, out, su_down, out_rot, M, N_pad, n_out, K, bits2, act_kind, clamp_lim, fwht_flag);
        return be_launch_pdl(stream, grid, dim3(512u), 0, enable_pdl, k_exl3_fused_gu_swiglu_mb<MB, 2u, B2>, trellis_g, sv_g, trellis_u, sv_u, x_rot, out, su_down, out_rot, M, N_pad, n_out, K, bits2, act_kind, clamp_lim, fwht_flag);
    };
    auto dispatch_mb = [&](auto mb_tag) -> cudaError_t {
        if (aligned16) {
            if (bits2 == 8u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 8u>{});
            if (bits2 == 6u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 6u>{});
            if (bits2 == 7u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 7u>{});
            if (bits2 == 5u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 5u>{});
            if (bits2 == 4u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 4u>{});
            if (bits2 == 3u)  return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 3u>{});
            if (bits2 == 12u) return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 12u>{});
            if (bits2 == 16u) return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 16u>{});
        }
        return dispatch_mb_b2(mb_tag, std::integral_constant<uint32_t, 0u>{});
    };

    if (M <= 4u) return dispatch_mb(std::integral_constant<int, 4>{});
    return dispatch_mb(std::integral_constant<int, 8>{});
}

/* ----------------------------------------------------------------------------
 * 1.6 Zero-VRAM-Expansion L2-Tiled EXL3 -> BF16 / MXFP8 Tensor-Core Prefill
 *     - Dequantizes L2-sized N-stripes (<= 8 MiB weight tile, total scratch <= 16 MiB!)
 *       directly into cublasLt BF16 or 1-Pass Blackwell MXFP8 (VEC32_UE8M0) Tensor Core GEMM!
 *     - ZERO full-matrix `d_fp8_sw` VRAM blowup across 70B-422B models!
 *     - Full support for M >= 16, odd M (e.g. 137), and odd N_out (e.g. 317 < N_pad)!
 * ---------------------------------------------------------------------------- */

enum Exl3PrefillMode : uint32_t {
    EXL3_PREFILL_BF16  = 0u,
    EXL3_PREFILL_MXFP8 = 1u,
    EXL3_PREFILL_AUTO  = 2u,
};

static __host__ __device__ __forceinline__ size_t exl3_swz128x4_offset(
    uint32_t r, uint32_t kb, uint32_t k_blk_pad)
{
    const size_t bm  = static_cast<size_t>(r >> 7u);
    const size_t bk  = static_cast<size_t>(kb >> 2u);
    const size_t kb4 = static_cast<size_t>(k_blk_pad >> 2u);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31u) * 16ULL +
           static_cast<size_t>((r >> 5u) & 3u) * 4ULL +
           static_cast<size_t>(kb & 3u);
}

static __device__ __forceinline__ uint8_t exl3_amax_to_ue8m0(float amax, float& inv_sc) {
    if (amax <= 0.0f) {
        inv_sc = 0.0f;
        return 127u;
    }
    const float raw = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(raw);
    int e = static_cast<int>((bits >> 23u) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) ++e;
    if (e < 1) e = 1;
    if (e > 253) e = 253;
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - e) << 23u);
    return static_cast<uint8_t>(e);
}

/* 1-Pass EXL3 128x128 Superblock -> OCP MXFP8 (F8_E4M3 + 128x4 swizzled UE8M0 scales) */
template <uint32_t VARIANT>
__global__ __launch_bounds__(256, 2) void k_exl3_decode_tile_mxfp8(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ su,
    const float*    __restrict__ sv,
    uint8_t*        __restrict__ w_fp8,
    uint8_t*        __restrict__ w_sc_swz,
    uint32_t N_pad, uint32_t K, uint32_t n_off, uint32_t n_cnt, uint32_t n_stripe_pad, uint32_t bits2)
{
    BE_PDL_ENTRY();
    extern __shared__ uint32_t s_dyn[];
    float*    s_blk  = reinterpret_cast<float*>(s_dyn);
    uint32_t* s_ring = s_dyn + 128u * 129u;

    const uint32_t bn = (n_off >> 7u) + blockIdx.x;
    const uint32_t bk = blockIdx.y;
    const uint32_t n0 = bn << 7u;
    const uint32_t k0 = bk << 7u;
    if (n0 < N_pad && k0 < K) {
        exl3_decode_superblock_128x128_smem<VARIANT>(trellis, s_blk, s_ring, bk, bn, N_pad >> 4u, bits2);

        const uint32_t warp  = threadIdx.x >> 5u;
        const uint32_t lane  = threadIdx.x & 31u;
        const uint32_t k_blk = K >> 5u;
        const float su0 = su ? __ldg(&su[k0 + lane +  0u]) : 1.0f;
        const float su1 = su ? __ldg(&su[k0 + lane + 32u]) : 1.0f;
        const float su2 = su ? __ldg(&su[k0 + lane + 64u]) : 1.0f;
        const float su3 = su ? __ldg(&su[k0 + lane + 96u]) : 1.0f;

        auto quant_g32 = [&](float v, uint32_t* dst_u32, uint32_t r_loc, uint32_t kb) {
            const float amax = warp_max_f32(fabsf(v));
            float inv_sc = 0.0f;
            const uint8_t e = exl3_amax_to_ue8m0(amax, inv_sc);
            const uint32_t b = f32_to_fp8_e4m3_u32(v * inv_sc);
            const uint32_t sh = (lane & 3u) << 3u;
            uint32_t p = b << sh;
            p |= __shfl_xor_sync(0xffffffffu, p, 1);
            p |= __shfl_xor_sync(0xffffffffu, p, 2);
            if ((lane & 3u) == 0u) dst_u32[lane >> 2u] = p;
            if (lane == 0u) w_sc_swz[exl3_swz128x4_offset(r_loc, kb, k_blk)] = e;
        };

        for (uint32_t nl = warp; nl < 128u; nl += 8u) {
            const uint32_t gn    = n0 + nl;
            const uint32_t r_loc = gn - n_off;
            if (r_loc < n_stripe_pad) {
                uint32_t* drow = reinterpret_cast<uint32_t*>(
                    w_fp8 + static_cast<size_t>(r_loc) * K + k0);
                if (r_loc < n_cnt) {
                    const float sv_v = (sv ? __ldg(&sv[gn]) : 1.0f) * (1.0f / 128.0f);
                    quant_g32(s_blk[(lane +  0u) * 129u + nl] * su0 * sv_v, drow +  0u, r_loc, (bk << 2u) + 0u);
                    quant_g32(s_blk[(lane + 32u) * 129u + nl] * su1 * sv_v, drow +  8u, r_loc, (bk << 2u) + 1u);
                    quant_g32(s_blk[(lane + 64u) * 129u + nl] * su2 * sv_v, drow + 16u, r_loc, (bk << 2u) + 2u);
                    quant_g32(s_blk[(lane + 96u) * 129u + nl] * su3 * sv_v, drow + 24u, r_loc, (bk << 2u) + 3u);
                } else {
                    if ((lane & 3u) == 0u) {
                        drow[(lane >> 2u) +  0u] = 0u;
                        drow[(lane >> 2u) +  8u] = 0u;
                        drow[(lane >> 2u) + 16u] = 0u;
                        drow[(lane >> 2u) + 24u] = 0u;
                    }
                    if (lane == 0u) {
                        w_sc_swz[exl3_swz128x4_offset(r_loc, (bk << 2u) + 0u, k_blk)] = 127u;
                        w_sc_swz[exl3_swz128x4_offset(r_loc, (bk << 2u) + 1u, k_blk)] = 127u;
                        w_sc_swz[exl3_swz128x4_offset(r_loc, (bk << 2u) + 2u, k_blk)] = 127u;
                        w_sc_swz[exl3_swz128x4_offset(r_loc, (bk << 2u) + 3u, k_blk)] = 127u;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_exl3_f32_to_bf16(
    const float*   __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n_elems)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n_elems) {
        dst[i] = __float2bfloat16_rn(__ldg(&src[i]));
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_exl3_quant_x_f32_to_mxfp8(
    const float* __restrict__ x_f32,
    uint8_t*     __restrict__ x_fp8,
    uint8_t*     __restrict__ x_sc_swz,
    uint32_t M_cur, uint32_t M_pad128, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t m     = blockIdx.y;
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t k_blk = K >> 5u;
    const uint32_t kb    = blockIdx.x * 8u + warp;

    if (m < M_pad128 && kb < k_blk) {
        uint32_t* d_u32 = reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(m) * K + (kb << 5u));
        if (m < M_cur) {
            const float v = __ldg(&x_f32[static_cast<size_t>(m) * K + (kb << 5u) + lane]);
            const float amax = warp_max_f32(fabsf(v));
            float inv_sc = 0.0f;
            const uint8_t e = exl3_amax_to_ue8m0(amax, inv_sc);
            const uint32_t b = f32_to_fp8_e4m3_u32(v * inv_sc);
            const uint32_t sh = (lane & 3u) << 3u;
            uint32_t p = b << sh;
            p |= __shfl_xor_sync(0xffffffffu, p, 1);
            p |= __shfl_xor_sync(0xffffffffu, p, 2);
            if ((lane & 3u) == 0u) d_u32[lane >> 2u] = p;
            if (lane == 0u) x_sc_swz[exl3_swz128x4_offset(m, kb, k_blk)] = e;
        } else {
            if ((lane & 3u) == 0u) d_u32[lane >> 2u] = 0u;
            if (lane == 0u) x_sc_swz[exl3_swz128x4_offset(m, kb, k_blk)] = 127u;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_exl3_copy_bf16_tile_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst,
    uint32_t M_cur, uint32_t nc_cur, uint32_t src_ld, uint32_t dst_ld)
{
    BE_PDL_ENTRY();
    const uint32_t c4 = (blockIdx.x * 256u + threadIdx.x) << 2u;
    const uint32_t m  = blockIdx.y;
    if (m < M_cur && c4 < nc_cur) {
        const __nv_bfloat16* srow = src + static_cast<size_t>(m) * src_ld + c4;
        float* drow = dst + static_cast<size_t>(m) * dst_ld + c4;
        if (c4 + 4u <= nc_cur && ((reinterpret_cast<uintptr_t>(srow) & 7ULL) == 0ULL)
                              && ((reinterpret_cast<uintptr_t>(drow) & 15ULL) == 0ULL)) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(srow));
            auto bf16_to_f = [](uint16_t b) -> float {
                return __uint_as_float(static_cast<uint32_t>(b) << 16u);
            };
            *reinterpret_cast<float4*>(drow) = make_float4(
                bf16_to_f(static_cast<uint16_t>(raw.x & 0xFFFFu)),
                bf16_to_f(static_cast<uint16_t>(raw.x >> 16u)),
                bf16_to_f(static_cast<uint16_t>(raw.y & 0xFFFFu)),
                bf16_to_f(static_cast<uint16_t>(raw.y >> 16u)));
        } else {
            for (uint32_t i = 0u; i < 4u && c4 + i < nc_cur; ++i) {
                drow[i] = __bfloat162float(__ldg(&srow[i]));
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_exl3_copy_f32_tile_to_f32(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    uint32_t M_cur, uint32_t nc_cur, uint32_t src_ld, uint32_t dst_ld)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m < M_cur && c < nc_cur) {
        dst[static_cast<size_t>(m) * dst_ld + c] = __ldg(&src[static_cast<size_t>(m) * src_ld + c]);
    }
    BE_PDL_TAIL();
}

struct Exl3TiledPrefillScratch {
    static constexpr size_t kMaxTotalScratchBytes  = 16ULL << 20; /* Hard 16 MiB total cap */
    static constexpr size_t kDefaultWeightTileCap  =  8ULL << 20; /* 8 MiB L2-hot weight stripe */
    static constexpr size_t kDefaultXTileCap       =  3ULL << 20; /* 3 MiB activation chunk */
    static constexpr size_t kDefaultCTileCap       =  3ULL << 20; /* 3 MiB BF16/unpad output tile */
    static constexpr size_t kDefaultScaleCap       = 512ULL << 10; /* 512 KiB MXFP8 scales */
    static constexpr size_t kDefaultLtWsCap        =  1ULL << 20; /* 1 MiB cublasLt workspace */

    void*    d_w_tile   = nullptr; size_t cap_w_tile = 0u;
    uint8_t* d_w_sc_swz = nullptr; size_t cap_w_sc   = 0u;
    void*    d_x_tile   = nullptr; size_t cap_x_tile = 0u;
    uint8_t* d_x_sc_swz = nullptr; size_t cap_x_sc   = 0u;
    void*    d_c_tile   = nullptr; size_t cap_c_tile = 0u;
    void*    d_lt_ws    = nullptr; size_t cap_lt_ws  = 0u;

#if BE_EXL3_HAS_CUBLASLT
    static constexpr uint32_t kLtCacheCap = 32u;
    struct LtAlgoCacheEntry {
        uint32_t is_mxfp8 = 0u;
        uint32_t n = 0u, m = 0u, k = 0u, ldc = 0u;
        bool     valid = false;
        cublasLtMatmulHeuristicResult_t hr{};
    };
    LtAlgoCacheEntry lt_cache[kLtCacheCap]{};
    uint32_t         lt_cache_next = 0u;

    bool lookup_algo(uint32_t is_mx, uint32_t n, uint32_t m, uint32_t k, uint32_t ldc,
                     cublasLtMatmulHeuristicResult_t& out_hr) const {
        for (uint32_t i = 0u; i < kLtCacheCap; ++i) {
            if (lt_cache[i].valid && lt_cache[i].is_mxfp8 == is_mx &&
                lt_cache[i].n == n && lt_cache[i].m == m &&
                lt_cache[i].k == k && lt_cache[i].ldc == ldc) {
                out_hr = lt_cache[i].hr;
                return true;
            }
        }
        return false;
    }

    void store_algo(uint32_t is_mx, uint32_t n, uint32_t m, uint32_t k, uint32_t ldc,
                    const cublasLtMatmulHeuristicResult_t& hr) {
        const uint32_t slot = lt_cache_next % kLtCacheCap;
        lt_cache_next = (slot + 1u) % kLtCacheCap;
        lt_cache[slot].is_mxfp8 = is_mx;
        lt_cache[slot].n = n;
        lt_cache[slot].m = m;
        lt_cache[slot].k = k;
        lt_cache[slot].ldc = ldc;
        lt_cache[slot].hr = hr;
        lt_cache[slot].valid = true;
    }
#endif

    size_t total_allocated_bytes() const {
        return cap_w_tile + cap_w_sc + cap_x_tile + cap_x_sc + cap_c_tile + cap_lt_ws;
    }

    cudaError_t ensure(
        size_t need_w, size_t need_wsc, size_t need_x, size_t need_xsc, size_t need_c, size_t need_ws)
    {
        auto grow = [](void*& p, size_t& cap, size_t need) -> cudaError_t {
            if (need <= cap) return cudaSuccess;
            if (p) { cudaFree(p); p = nullptr; cap = 0u; }
            cudaError_t e = cudaMalloc(&p, need);
            if (e == cudaSuccess) cap = need;
            return e;
        };
        auto grow_u8 = [](uint8_t*& p, size_t& cap, size_t need) -> cudaError_t {
            if (need <= cap) return cudaSuccess;
            if (p) { cudaFree(p); p = nullptr; cap = 0u; }
            cudaError_t e = cudaMalloc(&p, need);
            if (e == cudaSuccess) cap = need;
            return e;
        };
        cudaError_t e = grow(d_w_tile, cap_w_tile, need_w); if (e != cudaSuccess) return e;
        if (need_wsc > 0u) { e = grow_u8(d_w_sc_swz, cap_w_sc, need_wsc); if (e != cudaSuccess) return e; }
        e = grow(d_x_tile, cap_x_tile, need_x); if (e != cudaSuccess) return e;
        if (need_xsc > 0u) { e = grow_u8(d_x_sc_swz, cap_x_sc, need_xsc); if (e != cudaSuccess) return e; }
        if (need_c > 0u) { e = grow(d_c_tile, cap_c_tile, need_c); if (e != cudaSuccess) return e; }
        if (need_ws > 0u) { e = grow(d_lt_ws, cap_lt_ws, need_ws); if (e != cudaSuccess) return e; }
        return cudaSuccess;
    }

    void free_gpu() {
        if (d_w_tile)   { cudaFree(d_w_tile);   d_w_tile   = nullptr; cap_w_tile = 0u; }
        if (d_w_sc_swz) { cudaFree(d_w_sc_swz); d_w_sc_swz = nullptr; cap_w_sc   = 0u; }
        if (d_x_tile)   { cudaFree(d_x_tile);   d_x_tile   = nullptr; cap_x_tile = 0u; }
        if (d_x_sc_swz) { cudaFree(d_x_sc_swz); d_x_sc_swz = nullptr; cap_x_sc   = 0u; }
        if (d_c_tile)   { cudaFree(d_c_tile);   d_c_tile   = nullptr; cap_c_tile = 0u; }
        if (d_lt_ws)    { cudaFree(d_lt_ws);    d_lt_ws    = nullptr; cap_lt_ws  = 0u; }
    }
};

#if BE_EXL3_HAS_CUBLASLT
template <typename = void>
inline cudaError_t launch_exl3_tiled_tc_prefill(
    cublasLtHandle_t lt_handle,
    Exl3TiledPrefillScratch& sc,
    const uint16_t* trellis,
    const float*    su,
    const float*    sv,
    const float*    x_f32,
    float*          y_f32,
    uint32_t M, uint32_t N_pad, uint32_t K,
    uint32_t bits2, uint32_t variant,
    Exl3PrefillMode mode = EXL3_PREFILL_AUTO,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true,
    uint32_t N_out = 0u,
    size_t max_weight_tile_bytes = Exl3TiledPrefillScratch::kDefaultWeightTileCap)
{
    if (!lt_handle || !trellis || !x_f32 || !y_f32) return cudaErrorInvalidValue;
    if (M == 0u || N_pad == 0u || K == 0u || (N_pad & 127u) != 0u || (K & 127u) != 0u) return cudaErrorInvalidValue;
    if (bits2 < 2u || bits2 > 16u || variant > 2u) return cudaErrorInvalidValue;
    const uint32_t n_out = (N_out == 0u) ? N_pad : N_out;
    if (n_out > N_pad) return cudaErrorInvalidValue;

    const bool use_mxfp8 = (mode == EXL3_PREFILL_MXFP8) || (mode == EXL3_PREFILL_AUTO && M >= 256u);
    const size_t w_cap = (max_weight_tile_bytes > Exl3TiledPrefillScratch::kDefaultWeightTileCap)
        ? Exl3TiledPrefillScratch::kDefaultWeightTileCap
        : ((max_weight_tile_bytes < static_cast<size_t>(128u) * K * 2u)
               ? (static_cast<size_t>(128u) * K * 2u) : max_weight_tile_bytes);

    if (use_mxfp8) {
        /* Hard <= 16 MiB total scratch budget (w + w_sc + x + x_sc + c + ws <= 16 MiB):
         * Allow up to 8.5 MiB for x+x_sc so M=2048, K=4096 (8.25 MiB) stays 100% resident
         * and BOTH x and W are processed strictly ONCE across all stripes! */
        const uint32_t k_blk     = K >> 5u;
        const uint32_t m_pad_all = (M + 127u) & ~127u;
        const uint32_t n_pad_out = (n_out + 127u) & ~127u;
        const size_t   full_x_b  = static_cast<size_t>(m_pad_all) * (static_cast<size_t>(K) + k_blk);
        const bool     x_all_in  = (full_x_b <= (8704ULL << 10));
        const size_t   w_budget  = x_all_in
            ? ((w_cap < (4352ULL << 10)) ? w_cap : (4352ULL << 10))
            : ((w_cap < (6ULL << 20)) ? w_cap : (6ULL << 20));
        const size_t   x_budget  = x_all_in ? (8704ULL << 10) : (4ULL << 20);
        const size_t   c_budget  = 2ULL << 20;
        const size_t   need_ws   = Exl3TiledPrefillScratch::kDefaultLtWsCap;

        uint32_t n_stripe = static_cast<uint32_t>((w_budget / (static_cast<size_t>(K) + k_blk)) & ~127ULL);
        const uint32_t n_c_lim = static_cast<uint32_t>((c_budget / (128ULL * sizeof(__nv_bfloat16))) & ~127ULL);
        if (n_c_lim >= 128u && n_stripe > n_c_lim) n_stripe = n_c_lim;
        if (n_stripe < 128u) n_stripe = 128u;
        if (n_stripe > n_pad_out) n_stripe = n_pad_out;

        uint32_t m_chunk = x_all_in
            ? m_pad_all
            : static_cast<uint32_t>((x_budget / (static_cast<size_t>(K) + k_blk)) & ~127ULL);
        if (m_chunk < 128u) m_chunk = 128u;
        if (m_chunk > m_pad_all) m_chunk = m_pad_all;

        uint32_t m_sub_max = static_cast<uint32_t>((c_budget / (static_cast<size_t>(n_stripe) * sizeof(__nv_bfloat16))) & ~127ULL);
        if (m_sub_max < 128u) m_sub_max = 128u;
        if (m_sub_max > m_chunk) m_sub_max = m_chunk;

        const size_t need_w   = static_cast<size_t>(n_stripe) * K;
        const size_t need_wsc = static_cast<size_t>(n_stripe) * k_blk;
        const size_t need_x   = static_cast<size_t>(m_chunk) * K;
        const size_t need_xsc = static_cast<size_t>(m_chunk) * k_blk;
        const size_t need_c   = static_cast<size_t>(m_sub_max) * n_stripe * sizeof(__nv_bfloat16);
        cudaError_t err = sc.ensure(need_w, need_wsc, need_x, need_xsc, need_c, need_ws);
        if (err != cudaSuccess) return err;

        auto launch_decode_mx = [&](uint32_t n_off, uint32_t nc_cur, uint32_t nc_pad128) -> cudaError_t {
            const dim3 grid(nc_pad128 >> 7u, K >> 7u);
            auto run_v = [&](auto var_tag) -> cudaError_t {
                constexpr uint32_t V = decltype(var_tag)::value;
                static bool attr_set = false;
                if (!attr_set) {
                    cudaError_t e = exl3_set_dyn_smem_once(k_exl3_decode_tile_mxfp8<V>);
                    if (e != cudaSuccess) return e;
                    attr_set = true;
                }
                return be_launch_pdl(stream, grid, dim3(256u), kExl3SuperblockSmemBytes, enable_pdl,
                                     k_exl3_decode_tile_mxfp8<V>,
                                     trellis, su, sv,
                                     static_cast<uint8_t*>(sc.d_w_tile), sc.d_w_sc_swz,
                                     N_pad, K, n_off, nc_cur, nc_pad128, bits2);
            };
            if (variant == 0u) return run_v(std::integral_constant<uint32_t, 0u>{});
            if (variant == 1u) return run_v(std::integral_constant<uint32_t, 1u>{});
            return run_v(std::integral_constant<uint32_t, 2u>{});
        };

        /* Persistent cuBLASLt heuristic cache lives in `sc.lt_cache[]` across calls! */
        auto run_lt_mxfp8 = [&](uint32_t nc_pad128, uint32_t ms_pad128,
                                const uint8_t* x_ptr, const uint8_t* xsc_ptr) -> cudaError_t {
            cublasLtMatmulDesc_t opDesc = nullptr;
            cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
            if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
                return cudaErrorUnknown;
            }
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
            const void* a_sc_p = sc.d_w_sc_swz;
            const void* b_sc_p = xsc_ptr;
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_p, sizeof(a_sc_p));
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_p, sizeof(b_sc_p));

            cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, nc_pad128, K);
            cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, ms_pad128, K);
            cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    nc_pad128, ms_pad128, nc_pad128);

            cublasLtMatmulHeuristicResult_t hr{};
            bool ok_algo = sc.lookup_algo(1u, nc_pad128, ms_pad128, K, nc_pad128, hr);
            if (!ok_algo) {
                cublasLtMatmulPreference_t pref = nullptr;
                cublasLtMatmulPreferenceCreate(&pref);
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &need_ws, sizeof(need_ws));
                int ret = 0;
                const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                    lt_handle, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &hr, &ret);
                cublasLtMatmulPreferenceDestroy(pref);
                ok_algo = (hst == CUBLAS_STATUS_SUCCESS && ret > 0);
                if (ok_algo) {
                    sc.store_algo(1u, nc_pad128, ms_pad128, K, nc_pad128, hr);
                }
            }

            const float alpha = 1.0f, beta = 0.0f;
            const cublasStatus_t st = ok_algo
                ? cublasLtMatmul(lt_handle, opDesc, &alpha,
                                 sc.d_w_tile, aDesc, x_ptr, bDesc, &beta,
                                 sc.d_c_tile, cDesc, sc.d_c_tile, cDesc,
                                 &hr.algo, sc.d_lt_ws, need_ws, stream)
                : CUBLAS_STATUS_NOT_SUPPORTED;
            cublasLtMatrixLayoutDestroy(cDesc);
            cublasLtMatrixLayoutDestroy(bDesc);
            cublasLtMatrixLayoutDestroy(aDesc);
            cublasLtMatmulDescDestroy(opDesc);
            return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
        };

        for (uint32_t m_off = 0u; m_off < M; m_off += m_chunk) {
            const uint32_t m_cur    = (M - m_off < m_chunk) ? (M - m_off) : m_chunk;
            const uint32_t m_pad128 = (m_cur + 127u) & ~127u;
            err = be_launch_pdl(stream, dim3((k_blk + 7u) >> 3u, m_pad128), dim3(256u), 0, enable_pdl,
                                k_exl3_quant_x_f32_to_mxfp8,
                                x_f32 + static_cast<size_t>(m_off) * K,
                                static_cast<uint8_t*>(sc.d_x_tile), sc.d_x_sc_swz,
                                m_cur, m_pad128, K);
            if (err != cudaSuccess) return err;

            for (uint32_t n_off = 0u; n_off < n_out; n_off += n_stripe) {
                const uint32_t nc_cur    = (n_out - n_off < n_stripe) ? (n_out - n_off) : n_stripe;
                const uint32_t nc_pad128 = (nc_cur + 127u) & ~127u;
                err = launch_decode_mx(n_off, nc_cur, nc_pad128);
                if (err != cudaSuccess) return err;

                for (uint32_t ms_off = 0u; ms_off < m_cur; ms_off += m_sub_max) {
                    const uint32_t ms_cur    = (m_cur - ms_off < m_sub_max) ? (m_cur - ms_off) : m_sub_max;
                    const uint32_t ms_pad128 = (ms_cur + 127u) & ~127u;
                    const uint8_t* x_sub     = static_cast<const uint8_t*>(sc.d_x_tile) + static_cast<size_t>(ms_off) * K;
                    const uint8_t* xsc_sub   = sc.d_x_sc_swz + static_cast<size_t>(ms_off >> 7u) * (k_blk >> 2u) * 512ULL;
                    err = run_lt_mxfp8(nc_pad128, ms_pad128, x_sub, xsc_sub);
                    if (err != cudaSuccess) return err;

                    err = be_launch_pdl(stream, dim3((nc_cur + 1023u) >> 10u, ms_cur), dim3(256u), 0, enable_pdl,
                                        k_exl3_copy_bf16_tile_to_f32,
                                        static_cast<const __nv_bfloat16*>(sc.d_c_tile),
                                        y_f32 + static_cast<size_t>(m_off + ms_off) * n_out + n_off,
                                        ms_cur, nc_cur, nc_pad128, n_out);
                    if (err != cudaSuccess) return err;
                }
            }
        }
        return cudaSuccess;
    }

    /* BF16 L2-Tiled Tensor-Core Mode (1-Pass EXL3 -> BF16 <= 8 MiB tile -> cublasLt BF16xBF16->FP32!) */
    const bool direct_out = ((n_out & 7u) == 0u);
    const size_t x_cap_bf = direct_out ? (6ULL << 20) : (3ULL << 20);
    const size_t c_cap_bf = direct_out ? 0ULL : (3ULL << 20);
    const size_t w_cap_bf = (w_cap <= (8ULL << 20)) ? w_cap : (8ULL << 20);

    uint32_t n_stripe = static_cast<uint32_t>((w_cap_bf / (static_cast<size_t>(K) * sizeof(__nv_bfloat16))) & ~127ULL);
    if (!direct_out) {
        const uint32_t n_c_lim = static_cast<uint32_t>((c_cap_bf / (16ULL * sizeof(float))) & ~127ULL);
        if (n_c_lim >= 128u && n_stripe > n_c_lim) n_stripe = n_c_lim;
    }
    if (n_stripe < 128u) n_stripe = 128u;
    if (n_stripe > N_pad) n_stripe = N_pad;

    uint32_t m_chunk = static_cast<uint32_t>(x_cap_bf / (static_cast<size_t>(K) * sizeof(__nv_bfloat16)));
    if (m_chunk < 16u) m_chunk = 16u;
    if (m_chunk > M) m_chunk = M;
    if (!direct_out) {
        const uint32_t m_c_lim = static_cast<uint32_t>(c_cap_bf / (static_cast<size_t>(n_stripe) * sizeof(float)));
        if (m_c_lim >= 16u && m_chunk > m_c_lim) m_chunk = m_c_lim;
    }

    const size_t need_w  = static_cast<size_t>(n_stripe) * K * sizeof(__nv_bfloat16);
    const size_t need_x  = static_cast<size_t>(m_chunk) * K * sizeof(__nv_bfloat16);
    const size_t need_c  = direct_out ? 0u : (static_cast<size_t>(m_chunk) * n_stripe * sizeof(float));
    const size_t need_ws = Exl3TiledPrefillScratch::kDefaultLtWsCap;
    cudaError_t err = sc.ensure(need_w, 0u, need_x, 0u, need_c, need_ws);
    if (err != cudaSuccess) return err;

    for (uint32_t m_off = 0u; m_off < M; m_off += m_chunk) {
        const uint32_t m_cur = (M - m_off < m_chunk) ? (M - m_off) : m_chunk;
        const size_t x_elems = static_cast<size_t>(m_cur) * K;
        err = be_launch_pdl(stream, dim3(static_cast<uint32_t>((x_elems + 255ULL) >> 8u)), dim3(256u), 0, enable_pdl,
                            k_exl3_f32_to_bf16,
                            x_f32 + static_cast<size_t>(m_off) * K,
                            static_cast<__nv_bfloat16*>(sc.d_x_tile), x_elems);
        if (err != cudaSuccess) return err;

        for (uint32_t n_off = 0u; n_off < n_out; n_off += n_stripe) {
            const uint32_t nc_cur = (n_out - n_off < n_stripe) ? (n_out - n_off) : n_stripe;
            const uint32_t nc_eff = direct_out ? nc_cur : ((nc_cur + 7u) & ~7u);
            err = launch_exl3_decode_tile_bf16(
                trellis, su, sv, static_cast<__nv_bfloat16*>(sc.d_w_tile),
                N_pad, K, n_off, nc_cur, bits2, variant, stream, enable_pdl);
            if (err != cudaSuccess) return err;
            if (nc_eff > nc_cur) {
                err = cudaMemsetAsync(
                    static_cast<__nv_bfloat16*>(sc.d_w_tile) + static_cast<size_t>(nc_cur) * K,
                    0, static_cast<size_t>(nc_eff - nc_cur) * K * sizeof(__nv_bfloat16), stream);
                if (err != cudaSuccess) return err;
            }

            cublasLtMatmulDesc_t opDesc = nullptr;
            cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
            if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
                return cudaErrorUnknown;
            }
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

            const uint32_t ldc = direct_out ? n_out : nc_eff;
            float* c_ptr = direct_out
                ? (y_f32 + static_cast<size_t>(m_off) * n_out + n_off)
                : static_cast<float*>(sc.d_c_tile);

            cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, nc_eff, K);
            cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, m_cur,  K);
            cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F,  nc_eff, m_cur, ldc);

            cublasLtMatmulHeuristicResult_t hr{};
            bool ok_algo = sc.lookup_algo(0u, nc_eff, m_cur, K, ldc, hr);
            if (!ok_algo) {
                cublasLtMatmulPreference_t pref = nullptr;
                cublasLtMatmulPreferenceCreate(&pref);
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &need_ws, sizeof(need_ws));
                int ret = 0;
                const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                    lt_handle, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &hr, &ret);
                cublasLtMatmulPreferenceDestroy(pref);
                ok_algo = (hst == CUBLAS_STATUS_SUCCESS && ret > 0);
                if (ok_algo) {
                    sc.store_algo(0u, nc_eff, m_cur, K, ldc, hr);
                }
            }

            const float alpha = 1.0f, beta = 0.0f;
            const cublasStatus_t st = ok_algo
                ? cublasLtMatmul(lt_handle, opDesc, &alpha,
                                 sc.d_w_tile, aDesc, sc.d_x_tile, bDesc, &beta,
                                 c_ptr, cDesc, c_ptr, cDesc,
                                 &hr.algo, sc.d_lt_ws, need_ws, stream)
                : cublasLtMatmul(lt_handle, opDesc, &alpha,
                                 sc.d_w_tile, aDesc, sc.d_x_tile, bDesc, &beta,
                                 c_ptr, cDesc, c_ptr, cDesc,
                                 nullptr, sc.d_lt_ws, need_ws, stream);
            cublasLtMatrixLayoutDestroy(cDesc);
            cublasLtMatrixLayoutDestroy(bDesc);
            cublasLtMatrixLayoutDestroy(aDesc);
            cublasLtMatmulDescDestroy(opDesc);
            if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;

            if (!direct_out) {
                err = be_launch_pdl(stream, dim3((nc_cur + 255u) >> 8u, m_cur), dim3(256u), 0, enable_pdl,
                                    k_exl3_copy_f32_tile_to_f32,
                                    static_cast<const float*>(sc.d_c_tile),
                                    y_f32 + static_cast<size_t>(m_off) * n_out + n_off,
                                    m_cur, nc_cur, nc_eff, n_out);
                if (err != cudaSuccess) return err;
            }
        }
    }
    return cudaSuccess;
}
#endif /* BE_EXL3_HAS_CUBLASLT */

} // namespace bloodengine::spark::exl3

/* ============================================================================
 * SUBSYSTEM 2: High-Speed M=1..16+ DP4A GGUF Decode (`namespace bloodengine::spark::gguf_dp4a`)
 * ============================================================================ */

namespace bloodengine::spark::gguf_dp4a {

using namespace bloodengine::spark::exl3_gguf_detail;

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
    return launch_pdl_impl(stream, grid, block, shared_mem_bytes, enable_pdl, kernel, args...);
}

/* Self-contained GGUF block layouts (byte-identical to spark_engine_kernels.cuh::EngGguf* & be_gguf_iq_grids.h) */
struct GgufQ40   { uint16_t d; uint8_t qs[16]; };
struct GgufQ41   { uint16_t d; uint16_t m; uint8_t qs[16]; };
struct GgufQ50   { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct GgufQ51   { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; };
struct GgufQ80   { uint16_t d; int8_t  qs[32]; };
struct GgufQ81   { uint16_t d; uint16_t s; int8_t qs[32]; };
struct GgufIQ4NL { uint16_t d; uint8_t qs[16]; };
struct GgufMXFP4 { uint8_t  e; uint8_t qs[16]; };
struct GgufQ2K   { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };
struct GgufQ3K   { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct GgufIQ3S  { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
struct GgufIQ4XS { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct GgufQ4K    { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct GgufQ5K    { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct GgufQ6K    { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct GgufQ8K    { float d; int8_t qs[256]; int16_t bsums[16]; };
struct GgufIQ3XXS { uint16_t d; uint8_t qs[96]; };
struct GgufIQ2XXS { uint16_t d; uint16_t qs[32]; };
struct GgufIQ2XS  { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
struct GgufIQ2S   { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };
struct GgufIQ1S   { uint16_t d; uint8_t qs[32]; uint16_t qh[8]; };
struct GgufIQ1M   { uint8_t qs[32]; uint8_t qh[16]; uint16_t scales[4]; };
struct GgufTQ10   { uint8_t qs[48]; uint8_t qh[4]; uint16_t d; };
struct GgufTQ20   { uint8_t qs[64]; uint16_t d; };
struct GgufQ10    { uint16_t d; uint8_t qs[16]; };
struct Mxfp6E2m3Block {
    uint8_t e;       /* 1B OCP UE8M0 scale: 2^(e - 127) (0xFF -> 0.0f guard) */
    uint8_t lo4[16]; /* 16B low-4b nibbles: lo4[i] low nib = elem i [3:0], hi nib = elem i+16 [3:0] */
    uint8_t hi2[8];  /* 8B high-2b crumbs: hi2[j] [1:0]=j, [3:2]=j+8, [5:4]=j+16, [7:6]=j+24 bits [5:4] */
};

static_assert(sizeof(GgufQ40)        ==  18, "GgufQ40 must be 18 bytes");
static_assert(sizeof(GgufQ41)        ==  20, "GgufQ41 must be 20 bytes");
static_assert(sizeof(GgufQ50)        ==  22, "GgufQ50 must be 22 bytes");
static_assert(sizeof(GgufQ51)        ==  24, "GgufQ51 must be 24 bytes");
static_assert(sizeof(GgufQ80)        ==  34, "GgufQ80 must be 34 bytes");
static_assert(sizeof(GgufQ81)        ==  36, "GgufQ81 must be 36 bytes");
static_assert(sizeof(GgufIQ4NL)      ==  18, "GgufIQ4NL must be 18 bytes");
static_assert(sizeof(GgufMXFP4)      ==  17, "GgufMXFP4 must be 17 bytes");
static_assert(sizeof(GgufQ2K)        ==  84, "GgufQ2K must be 84 bytes");
static_assert(sizeof(GgufQ3K)        == 110, "GgufQ3K must be 110 bytes");
static_assert(sizeof(GgufIQ3S)       == 110, "GgufIQ3S must be 110 bytes");
static_assert(sizeof(GgufIQ4XS)      == 136, "GgufIQ4XS must be 136 bytes");
static_assert(sizeof(GgufQ4K)        == 144, "GgufQ4K must be 144 bytes");
static_assert(sizeof(GgufQ5K)        == 176, "GgufQ5K must be 176 bytes");
static_assert(sizeof(GgufQ6K)        == 210, "GgufQ6K must be 210 bytes");
static_assert(sizeof(GgufQ8K)        == 292, "GgufQ8K must be 292 bytes");
static_assert(sizeof(GgufIQ3XXS)     ==  98, "GgufIQ3XXS must be 98 bytes");
static_assert(sizeof(GgufIQ2XXS)     ==  66, "GgufIQ2XXS must be 66 bytes");
static_assert(sizeof(GgufIQ2XS)      ==  74, "GgufIQ2XS must be 74 bytes");
static_assert(sizeof(GgufIQ2S)       ==  82, "GgufIQ2S must be 82 bytes");
static_assert(sizeof(GgufIQ1S)       ==  50, "GgufIQ1S must be 50 bytes");
static_assert(sizeof(GgufIQ1M)       ==  56, "GgufIQ1M must be 56 bytes");
static_assert(sizeof(GgufTQ10)       ==  54, "GgufTQ10 must be 54 bytes");
static_assert(sizeof(GgufTQ20)       ==  66, "GgufTQ20 must be 66 bytes");
static_assert(sizeof(GgufQ10)        ==  18, "GgufQ10 must be 18 bytes");
static_assert(sizeof(Mxfp6E2m3Block) ==  25, "Mxfp6E2m3Block must be 25 bytes (6.25 bpw)");

__host__ __device__ __forceinline__ uint32_t gguf_q8_g32_groups(uint32_t K) {
    return (K + 31u) >> 5u;
}

__host__ __device__ __forceinline__ uint32_t gguf_q8_g32_row_bytes(uint32_t K) {
    return (K + 31u) & ~31u;
}

/* ----------------------------------------------------------------------------
 * 2.0 Activation Quantizer: F32 [M, K] -> Q8-g32 (x_q8, x_sc, x_sum)
 * ---------------------------------------------------------------------------- */
static __device__ __forceinline__ void gguf_warp_quant_g32_store(
    float v,
    int32_t* __restrict__ x_q8_g_i32,
    float*   __restrict__ x_sc_ptr,
    float*   __restrict__ x_sum_ptr,
    uint32_t lane)
{
    const float amax   = warp_max_f32(fabsf(v));
    const float sc     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int   q      = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_sc, -127.0f), 127.0f)) : 0;
    const int   sum_q  = warp_sum_i32(q);

    const uint32_t sh = (lane & 3u) << 3u;
    uint32_t p = (static_cast<uint32_t>(q) & 0xFFu) << sh;
    p |= __shfl_xor_sync(0xffffffffu, p, 1);
    p |= __shfl_xor_sync(0xffffffffu, p, 2);

    if ((lane & 3u) == 0u) {
        x_q8_g_i32[lane >> 2u] = static_cast<int32_t>(p);
    }
    if (lane == 0u) {
        *x_sc_ptr  = sc;
        *x_sum_ptr = sc * static_cast<float>(sum_q);
    }
}

__global__ __launch_bounds__(256, 4) void k_gguf_quant_x_q8_g32(
    const float* __restrict__ x_f32,
    int8_t*      __restrict__ x_q8,
    float*       __restrict__ x_sc,
    float*       __restrict__ x_sum,
    uint32_t M, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t m     = blockIdx.y;
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n_g32 = (K + 31u) >> 5u;
    const uint32_t g     = blockIdx.x * 8u + warp;

    if (m < M && g < n_g32) {
        const uint32_t c = (g << 5u) + lane;
        const float v = (c < K) ? x_f32[static_cast<size_t>(m) * K + c] : 0.0f;
        int32_t* xq_row = reinterpret_cast<int32_t*>(x_q8) + (static_cast<size_t>(m) * n_g32 + g) * 8ULL;
        gguf_warp_quant_g32_store(
            v, xq_row,
            &x_sc[static_cast<size_t>(m) * n_g32 + g],
            &x_sum[static_cast<size_t>(m) * n_g32 + g],
            lane);
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_quant_x_q8_g32(
    const float* x_f32,
    int8_t* x_q8,
    float* x_sc,
    float* x_sum,
    uint32_t M, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || K == 0u || !x_f32 || !x_q8 || !x_sc || !x_sum) return cudaErrorInvalidValue;
    const uint32_t n_g32 = gguf_q8_g32_groups(K);
    const dim3 grid((n_g32 + 7u) >> 3u, M);
    return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
                         k_gguf_quant_x_q8_g32, x_f32, x_q8, x_sc, x_sum, M, K);
}

/* ----------------------------------------------------------------------------
 * Shared DP4A Helpers & Vectorized int4 Bank-Conflict-Free SMEM Staging
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ int gguf_dp4a_4(
    int32_t q0, int32_t q1, int32_t q2, int32_t q3, int4 x)
{
    int d = 0;
    d = __dp4a(q0, x.x, d);
    d = __dp4a(q1, x.y, d);
    d = __dp4a(q2, x.z, d);
    d = __dp4a(q3, x.w, d);
    return d;
}

static __device__ __forceinline__ void gguf_k45_unpack_scales(
    uint4 hdr, uint32_t grp, uint32_t half,
    float& sc0, float& sc1, float& mn0_eff, float& mn1_eff)
{
    const float d    = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16u));

    const uint32_t sc_lo4 = hdr.y & 0x3F3F3F3Fu;
    const uint32_t mn_lo4 = hdr.z & 0x3F3F3F3Fu;
    const uint32_t sc_hi4 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2u) & 0x30303030u);
    const uint32_t mn_hi4 = ((hdr.w >> 4u) & 0x0F0F0F0Fu) | ((hdr.z >> 2u) & 0x30303030u);

    const uint32_t sc_w = (grp < 2u) ? sc_lo4 : sc_hi4;
    const uint32_t mn_w = (grp < 2u) ? mn_lo4 : mn_hi4;
    const uint32_t sh   = (grp & 1u) << 4u;
    const uint32_t s0   = (sc_w >> sh) & 0xFFu;
    const uint32_t s1   = (sc_w >> (sh + 8u)) & 0xFFu;
    const uint32_t m0   = (mn_w >> sh) & 0xFFu;
    const uint32_t m1   = (mn_w >> (sh + 8u)) & 0xFFu;

    sc0 = d * static_cast<float>(s0);
    sc1 = d * static_cast<float>(s1);
    const float neg_mask = (half == 0u) ? -dmin : 0.0f;
    mn0_eff = neg_mask * static_cast<float>(m0);
    mn1_eff = neg_mask * static_cast<float>(m1);
}

/* Pure-register PRMT+LOP3 IQ4_NL 4-nibble LUT lookup (ZERO memory LUT access!) */
static __device__ __forceinline__ int32_t gguf_iq4nl_lut4(uint32_t nib4_in_bytes) {
    constexpr uint32_t kL0 = 0xBFAD9881u; /* -127, -104, -83, -65 */
    constexpr uint32_t kL1 = 0xF6EADDCFu; /*  -49,  -35, -22, -10 */
    constexpr uint32_t kL2 = 0x26190D01u; /*    1,   13,  25,  38 */
    constexpr uint32_t kL3 = 0x71594535u; /*   53,   69,  89, 113 */
    uint32_t t = nib4_in_bytes & 0x07070707u;
    t |= (t >> 4u);
    const uint32_t sel = __byte_perm(t, 0u, 0x7720u);
    const uint32_t lo8 = __byte_perm(kL0, kL1, sel);
    const uint32_t hi8 = __byte_perm(kL2, kL3, sel);
    const uint32_t hi_mask = ((nib4_in_bytes & 0x08080808u) >> 3u) * 0xFFu;
    return static_cast<int32_t>((lo8 & ~hi_mask) | (hi8 & hi_mask));
}

/* Pure-register PRMT+LOP3 OCP MXFP4 (2x E2M1 integer LUT: {0,1,2,3,4,6,8,12} & negatives) */
static __device__ __forceinline__ int32_t gguf_mxfp4_lut4(uint32_t nib4_in_bytes) {
    constexpr uint32_t kL0 = 0x03020100u; /*  0,  1,  2,   3 */
    constexpr uint32_t kL1 = 0x0C080604u; /*  4,  6,  8,  12 */
    constexpr uint32_t kL2 = 0xFDFEFF00u; /*  0, -1, -2,  -3 */
    constexpr uint32_t kL3 = 0xF4F8FAFCu; /* -4, -6, -8, -12 */
    uint32_t t = nib4_in_bytes & 0x07070707u;
    t |= (t >> 4u);
    const uint32_t sel = __byte_perm(t, 0u, 0x7720u);
    const uint32_t lo8 = __byte_perm(kL0, kL1, sel);
    const uint32_t hi8 = __byte_perm(kL2, kL3, sel);
    const uint32_t hi_mask = ((nib4_in_bytes & 0x08080808u) >> 3u) * 0xFFu;
    return static_cast<int32_t>((lo8 & ~hi_mask) | (hi8 & hi_mask));
}

/* Expand 4 high bits (b0..b3 in nib4) into bit-4 (0x10) of 4 bytes in 2 instructions (Q5_0 / Q5_1) */
static __device__ __forceinline__ uint32_t gguf_expand_4bits_to_b4(uint32_t nib4) {
    return ((nib4 & 0x0Fu) * 0x02040810u) & 0x10101010u;
}

/* Apply 4 sign bits (1 = negate, 0 = keep) to 4 non-zero odd magnitudes {1..15} packed in uint32 (IQ3_S) */
static __device__ __forceinline__ int32_t gguf_iq3s_apply_signs(uint32_t mag4, uint32_t sn4) {
    const uint32_t m_bit = ((sn4 & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m_neg = m_bit * 0xFFu;
    return static_cast<int32_t>((mag4 ^ m_neg) + m_bit);
}

/* Standard IQ3_S 512-entry magnitude lattice table (bit-exact with be_gguf_iq_grids.h::iq3s) */
[[maybe_unused]] static __device__ __constant__ uint32_t kGgufIq3sGrid[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

template <int MB>
struct GgufK45Smem {
    int32_t xq_lo[MB][16][8]; /* even g32 -> 0 LDS.128 bank conflicts */
    int32_t xq_hi[MB][16][8]; /* odd  g32 -> 0 LDS.128 bank conflicts */
    float   xsc[MB][32];
    float   xsum[MB][32];
};

template <int MB>
static __device__ __forceinline__ void gguf_k45_zero_unused(
    GgufK45Smem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t i4_idx = tid & 63u;
        const uint32_t r_off  = tid >> 6u; /* 0..3 */
        const uint32_t lg     = i4_idx >> 1u;
        const uint32_t lh     = (i4_idx & 1u) << 2u;
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 4u) {
            const uint32_t u = ub + r_off;
            if (u < static_cast<uint32_t>(MB)) {
                if ((lg & 1u) != 0u) *reinterpret_cast<int4*>(&sm.xq_hi[u][lg >> 1u][lh]) = make_int4(0, 0, 0, 0);
                else                 *reinterpret_cast<int4*>(&sm.xq_lo[u][lg >> 1u][lh]) = make_int4(0, 0, 0, 0);
                if (lh == 0u) { sm.xsc[u][lg] = 0.0f; sm.xsum[u][lg] = 0.0f; }
            }
        }
    }
}

/* Vectorized 128-bit int4 cooperative SMEM load: 256 threads load 4 rows simultaneously! */
template <int MB>
static __device__ __forceinline__ void gguf_k45_load_smem(
    GgufK45Smem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g32_0, uint32_t tid)
{
    const uint32_t i4_idx = tid & 63u;    /* 0..63 int4 within 32 g32 groups */
    const uint32_t r_off  = tid >> 6u;    /* 0..3 rows in parallel */
    const uint32_t lg     = i4_idx >> 1u; /* 0..31 */
    const uint32_t lh     = (i4_idx & 1u) << 2u; /* 0 or 4 */
    const uint32_t gg     = g32_0 + lg;
    const bool     ok     = (gg < n_g32);
    const uint32_t pair   = lg >> 1u;
    const bool     is_hi  = ((lg & 1u) != 0u);

    for (uint32_t ub = 0u; ub < m_cnt; ub += 4u) {
        const uint32_t u = ub + r_off;
        if (u < m_cnt) {
            const size_t r_g = static_cast<size_t>(m0 + u) * n_g32 + gg;
            const int4 xv = ok
                ? __ldg(reinterpret_cast<const int4*>(x_i32 + r_g * 8ULL + lh))
                : make_int4(0, 0, 0, 0);
            if (is_hi) *reinterpret_cast<int4*>(&sm.xq_hi[u][pair][lh]) = xv;
            else       *reinterpret_cast<int4*>(&sm.xq_lo[u][pair][lh]) = xv;
            if (lh == 0u) {
                sm.xsc[u][lg]  = ok ? __ldg(&x_sc[r_g])  : 0.0f;
                sm.xsum[u][lg] = ok ? __ldg(&x_sum[r_g]) : 0.0f;
            }
        }
    }
}

template <int MB>
struct GgufK6Smem {
    int32_t xq_a[MB][16][8]; /* (g32 & 2) == 0 */
    int32_t xq_b[MB][16][8]; /* (g32 & 2) != 0 */
    float   xsc[MB][32];
};

template <int MB>
static __device__ __forceinline__ void gguf_k6_zero_unused(
    GgufK6Smem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t i4_idx = tid & 63u;
        const uint32_t r_off  = tid >> 6u;
        const uint32_t lg     = i4_idx >> 1u;
        const uint32_t lh     = (i4_idx & 1u) << 2u;
        const uint32_t slot   = ((lg >> 2u) << 1u) | (lg & 1u);
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 4u) {
            const uint32_t u = ub + r_off;
            if (u < static_cast<uint32_t>(MB)) {
                if ((lg & 2u) != 0u) *reinterpret_cast<int4*>(&sm.xq_b[u][slot][lh]) = make_int4(0, 0, 0, 0);
                else                 *reinterpret_cast<int4*>(&sm.xq_a[u][slot][lh]) = make_int4(0, 0, 0, 0);
                if (lh == 0u) sm.xsc[u][lg] = 0.0f;
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_k6_load_smem(
    GgufK6Smem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g32_0, uint32_t tid)
{
    const uint32_t i4_idx = tid & 63u;
    const uint32_t r_off  = tid >> 6u;
    const uint32_t lg     = i4_idx >> 1u;
    const uint32_t lh     = (i4_idx & 1u) << 2u;
    const uint32_t gg     = g32_0 + lg;
    const bool     ok     = (gg < n_g32);
    const uint32_t slot   = ((lg >> 2u) << 1u) | (lg & 1u);
    const bool     is_b   = ((lg & 2u) != 0u);

    for (uint32_t ub = 0u; ub < m_cnt; ub += 4u) {
        const uint32_t u = ub + r_off;
        if (u < m_cnt) {
            const size_t r_g = static_cast<size_t>(m0 + u) * n_g32 + gg;
            const int4 xv = ok
                ? __ldg(reinterpret_cast<const int4*>(x_i32 + r_g * 8ULL + lh))
                : make_int4(0, 0, 0, 0);
            if (is_b) *reinterpret_cast<int4*>(&sm.xq_b[u][slot][lh]) = xv;
            else      *reinterpret_cast<int4*>(&sm.xq_a[u][slot][lh]) = xv;
            if (lh == 0u) sm.xsc[u][lg] = ok ? __ldg(&x_sc[r_g]) : 0.0f;
        }
    }
}

template <int MB>
struct GgufB32Smem {
    int32_t xq_lo[MB][32][4];
    int32_t xq_hi[MB][32][4];
    float   xsc[MB][32];
};

template <int MB>
struct GgufB32MinSmem {
    int32_t xq_lo[MB][32][4];
    int32_t xq_hi[MB][32][4];
    float   xsc[MB][32];
    float   xsum[MB][32];
};

template <int MB>
static __device__ __forceinline__ void gguf_b32_min_zero_unused(
    GgufB32MinSmem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t i4_idx = tid & 63u;
        const uint32_t r_off  = tid >> 6u;
        const uint32_t lg     = i4_idx >> 1u;
        const bool     is_hi  = ((i4_idx & 1u) != 0u);
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 4u) {
            const uint32_t u = ub + r_off;
            if (u < static_cast<uint32_t>(MB)) {
                if (is_hi) *reinterpret_cast<int4*>(&sm.xq_hi[u][lg][0]) = make_int4(0, 0, 0, 0);
                else       *reinterpret_cast<int4*>(&sm.xq_lo[u][lg][0]) = make_int4(0, 0, 0, 0);
                if (!is_hi) { sm.xsc[u][lg] = 0.0f; sm.xsum[u][lg] = 0.0f; }
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_b32_min_load_smem(
    GgufB32MinSmem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g32_0, uint32_t tid)
{
    const uint32_t i4_idx = tid & 63u;
    const uint32_t r_off  = tid >> 6u;
    const uint32_t lg     = i4_idx >> 1u;
    const uint32_t lh     = (i4_idx & 1u) << 2u;
    const uint32_t gg     = g32_0 + lg;
    const bool     ok     = (gg < n_g32);

    for (uint32_t ub = 0u; ub < m_cnt; ub += 4u) {
        const uint32_t u = ub + r_off;
        if (u < m_cnt) {
            const size_t r_g = static_cast<size_t>(m0 + u) * n_g32 + gg;
            const int4 xv = ok
                ? __ldg(reinterpret_cast<const int4*>(x_i32 + r_g * 8ULL + lh))
                : make_int4(0, 0, 0, 0);
            if (lh == 0u) {
                *reinterpret_cast<int4*>(&sm.xq_lo[u][lg][0]) = xv;
                sm.xsc[u][lg]  = ok ? __ldg(&x_sc[r_g])  : 0.0f;
                sm.xsum[u][lg] = ok ? __ldg(&x_sum[r_g]) : 0.0f;
            } else {
                *reinterpret_cast<int4*>(&sm.xq_hi[u][lg][0]) = xv;
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_b32_zero_unused(
    GgufB32Smem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t i4_idx = tid & 63u;
        const uint32_t r_off  = tid >> 6u;
        const uint32_t lg     = i4_idx >> 1u;
        const bool     is_hi  = ((i4_idx & 1u) != 0u);
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 4u) {
            const uint32_t u = ub + r_off;
            if (u < static_cast<uint32_t>(MB)) {
                if (is_hi) *reinterpret_cast<int4*>(&sm.xq_hi[u][lg][0]) = make_int4(0, 0, 0, 0);
                else       *reinterpret_cast<int4*>(&sm.xq_lo[u][lg][0]) = make_int4(0, 0, 0, 0);
                if (!is_hi) sm.xsc[u][lg] = 0.0f;
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_b32_load_smem(
    GgufB32Smem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g32_0, uint32_t tid)
{
    const uint32_t i4_idx = tid & 63u;
    const uint32_t r_off  = tid >> 6u;
    const uint32_t lg     = i4_idx >> 1u;
    const uint32_t lh     = (i4_idx & 1u) << 2u;
    const uint32_t gg     = g32_0 + lg;
    const bool     ok     = (gg < n_g32);

    for (uint32_t ub = 0u; ub < m_cnt; ub += 4u) {
        const uint32_t u = ub + r_off;
        if (u < m_cnt) {
            const size_t r_g = static_cast<size_t>(m0 + u) * n_g32 + gg;
            const int4 xv = ok
                ? __ldg(reinterpret_cast<const int4*>(x_i32 + r_g * 8ULL + lh))
                : make_int4(0, 0, 0, 0);
            if (lh == 0u) {
                *reinterpret_cast<int4*>(&sm.xq_lo[u][lg][0]) = xv;
                sm.xsc[u][lg] = ok ? __ldg(&x_sc[r_g]) : 0.0f;
            } else {
                *reinterpret_cast<int4*>(&sm.xq_hi[u][lg][0]) = xv;
            }
        }
    }
}

/* Coalesced 128-bit streaming load of 4 consecutive Q4_K blocks (576B = 36 uint4s) into
 * warp-private SMEM (152 uint32s = 608B, 16B aligned). Eliminates split-sector hdr+qs L2 overfetch
 * and handles both 16B-aligned and arbitrary 2B-aligned GGUF pointers in one fast path! */
static __device__ __forceinline__ uint32_t gguf_q4_k_stage4_smem(
    const GgufQ4K* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf) /* 152 uint32s (608B, 16B aligned) private to this warp */
{
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + b0);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (always even) */
    const uint32_t  n_u4   = (lead_b + n_blks * 144u + 15u) >> 4u;  /* <= 37 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = ld_stream_u4(src4, lane);
    }
    if (lane + 32u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 32u) << 2u]) = ld_stream_u4(src4, lane + 32u);
    }
    __syncwarp();
    return lead_b;
}

/* Coalesced 128-bit streaming load of 4 consecutive Q5_K blocks (704B = 44 uint4s) into
 * warp-private SMEM (184 uint32s = 736B, 16B aligned). */
static __device__ __forceinline__ uint32_t gguf_q5_k_stage4_smem(
    const GgufQ5K* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf) /* 184 uint32s (736B, 16B aligned) private to this warp */
{
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + b0);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (always even) */
    const uint32_t  n_u4   = (lead_b + n_blks * 176u + 15u) >> 4u;  /* <= 45 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = ld_stream_u4(src4, lane);
    }
    if (lane + 32u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 32u) << 2u]) = ld_stream_u4(src4, lane + 32u);
    }
    __syncwarp();
    return lead_b;
}

/* Coalesced 128-bit streaming load of 4 consecutive Q6_K blocks (840B) into warp-private SMEM
 * (224 uint32s = 896B). Eliminates ALL 2-byte unaligned loads & separate scales/d DRAM reads! */
static __device__ __forceinline__ uint32_t gguf_q6_k_stage4_smem(
    const GgufQ6K* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf) /* 224 uint32s private to this warp */
{
    const uint32_t n_blks  = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + b0);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (always even) */
    const uint32_t  n_u4   = (lead_b + n_blks * 210u + 15u) >> 4u;  /* <= 54 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        const uint4 v = ld_stream_u4(src4, lane);
        const uint32_t o = lane << 2u;
        s_buf[o + 0u] = v.x;
        s_buf[o + 1u] = v.y;
        s_buf[o + 2u] = v.z;
        s_buf[o + 3u] = v.w;
    }
    if (lane + 32u < n_u4) {
        const uint4 v = ld_stream_u4(src4, lane + 32u);
        const uint32_t o = (lane + 32u) << 2u;
        s_buf[o + 0u] = v.x;
        s_buf[o + 1u] = v.y;
        s_buf[o + 2u] = v.z;
        s_buf[o + 3u] = v.w;
    }
    __syncwarp();
    return lead_b;
}

/* ----------------------------------------------------------------------------
 * 2.1 Q4_K DP4A Kernel (M = 1..16+, Coalesced 128-bit Warp Staging, Literal 0-ULP!)
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ void gguf_q4_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w,
    uint32_t s, uint32_t grp, uint32_t half,
    int32_t (&ql)[4], int32_t (&qh)[4],
    float& sc0, float& sc1, float& mn0_eff, float& mn1_eff)
{
    const uint32_t blk_off = lead_b + blk_in_w * 144u;
    uint4 hdr, qs4;
    if (lead_b == 0u) {
        const uint4* b4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(s_buf) + blk_off);
        hdr = b4[0];
        qs4 = b4[1u + s];
    } else {
        hdr = smem_read_u4_align2(s_buf, blk_off);
        qs4 = smem_read_u4_align2(s_buf, blk_off + 16u + (s << 4u));
    }
    gguf_k45_unpack_scales(hdr, grp, half, sc0, sc1, mn0_eff, mn1_eff);
    ql[0] = static_cast<int32_t>(qs4.x & 0x0F0F0F0Fu);
    ql[1] = static_cast<int32_t>(qs4.y & 0x0F0F0F0Fu);
    ql[2] = static_cast<int32_t>(qs4.z & 0x0F0F0F0Fu);
    ql[3] = static_cast<int32_t>(qs4.w & 0x0F0F0F0Fu);
    qh[0] = static_cast<int32_t>((qs4.x >> 4u) & 0x0F0F0F0Fu);
    qh[1] = static_cast<int32_t>((qs4.y >> 4u) & 0x0F0F0F0Fu);
    qh[2] = static_cast<int32_t>((qs4.z >> 4u) & 0x0F0F0F0Fu);
    qh[3] = static_cast<int32_t>((qs4.w >> 4u) & 0x0F0F0F0Fu);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q4_k(
    const GgufQ4K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t s        = lane & 7u;
    const uint32_t grp      = s >> 1u;
    const uint32_t half     = s & 1u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q4[8][152]; /* 4,864B warp-private 128-bit coalesced staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const GgufQ4K* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            const float*   x_sum_m0 = x_sum + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc_lo = 0.0f, xsc_hi = 0.0f, xsum_lo = 0.0f, xsum_hi = 0.0f;
                if (b_ok) {
                    const uint32_t g32_lo = (b << 3u) + (grp << 1u);
                    const uint32_t g32_hi = g32_lo + 1u;
                    x_lo    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (half << 2u)));
                    x_hi    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (half << 2u)));
                    xsc_lo  = __ldg(&x_sc_m0[g32_lo]);
                    xsc_hi  = __ldg(&x_sc_m0[g32_hi]);
                    xsum_lo = __ldg(&x_sum_m0[g32_lo]);
                    xsum_hi = __ldg(&x_sum_m0[g32_hi]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q4_k_stage4_smem(wr[r], b0, bpr, lane, s_q4[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1, mn0_eff, mn1_eff;
                        gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, ql, qh, sc0, sc1, mn0_eff, mn1_eff);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        acc[r][0] = fmaf(static_cast<float>(dot_lo), sc0 * xsc_lo,
                                    fmaf(static_cast<float>(dot_hi), sc1 * xsc_hi,
                                    fmaf(mn0_eff, xsum_lo, fmaf(mn1_eff, xsum_hi, acc[r][0]))));
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufK45Smem<MB> sm;
            gguf_k45_zero_unused<MB>(sm, m_cnt, tid);
            const uint32_t pair_loc = (blk_in_w << 2u) + grp;
            const uint32_t g32_lo_l = pair_loc << 1u;
            const uint32_t g32_hi_l = g32_lo_l + 1u;
            const uint32_t h_off    = half << 2u;

            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_k45_load_smem<MB>(sm, x_i32, x_sc, x_sum, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float sc0[RPW], sc1[RPW], mn0_eff[RPW], mn1_eff[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q4_k_stage4_smem(wr[r], b0, bpr, lane, s_q4[warp]);
                    if (b_ok) {
                        gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half,
                                                   ql[r], qh[r], sc0[r], sc1[r], mn0_eff[r], mn1_eff[r]);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][pair_loc][h_off]);
                        const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][pair_loc][h_off]);
                        const float xsc_lo  = sm.xsc[u][g32_lo_l];
                        const float xsc_hi  = sm.xsc[u][g32_hi_l];
                        const float xsum_lo = sm.xsum[u][g32_lo_l];
                        const float xsum_hi = sm.xsum[u][g32_hi_l];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            const int dot_lo = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            const int dot_hi = gguf_dp4a_4(qh[r][0], qh[r][1], qh[r][2], qh[r][3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(dot_lo), sc0[r] * xsc_lo,
                                        fmaf(static_cast<float>(dot_hi), sc1[r] * xsc_hi,
                                        fmaf(mn0_eff[r], xsum_lo, fmaf(mn1_eff[r], xsum_hi, acc[r][u]))));
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q4_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !x_sum || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ4K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q4_k<1, 4>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q4_k<4, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q4_k<8, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q4_k<16, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.2 Q5_K DP4A Kernel (M = 1..16+, Coalesced 128-bit Warp Staging, Literal 0-ULP!)
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ void gguf_q5_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w,
    uint32_t s, uint32_t grp, uint32_t half,
    int32_t (&ql)[4], int32_t (&qh)[4],
    float& sc0, float& sc1, float& mn0_eff, float& mn1_eff)
{
    const uint32_t blk_off = lead_b + blk_in_w * 176u;
    uint4 hdr, qh4, qs4;
    if (lead_b == 0u) {
        const uint4* b4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(s_buf) + blk_off);
        hdr = b4[0];
        qh4 = b4[1u + half];
        qs4 = b4[3u + s];
    } else {
        hdr = smem_read_u4_align2(s_buf, blk_off);
        qh4 = smem_read_u4_align2(s_buf, blk_off + 16u + (half << 4u));
        qs4 = smem_read_u4_align2(s_buf, blk_off + 48u + (s << 4u));
    }
    gguf_k45_unpack_scales(hdr, grp, half, sc0, sc1, mn0_eff, mn1_eff);
    const uint32_t sh_lo = grp << 1u;
    const uint32_t sh_hi = sh_lo + 1u;
    ql[0] = static_cast<int32_t>((qs4.x & 0x0F0F0F0Fu) | (((qh4.x >> sh_lo) & 0x01010101u) << 4u));
    ql[1] = static_cast<int32_t>((qs4.y & 0x0F0F0F0Fu) | (((qh4.y >> sh_lo) & 0x01010101u) << 4u));
    ql[2] = static_cast<int32_t>((qs4.z & 0x0F0F0F0Fu) | (((qh4.z >> sh_lo) & 0x01010101u) << 4u));
    ql[3] = static_cast<int32_t>((qs4.w & 0x0F0F0F0Fu) | (((qh4.w >> sh_lo) & 0x01010101u) << 4u));
    qh[0] = static_cast<int32_t>(((qs4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> sh_hi) & 0x01010101u) << 4u));
    qh[1] = static_cast<int32_t>(((qs4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> sh_hi) & 0x01010101u) << 4u));
    qh[2] = static_cast<int32_t>(((qs4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> sh_hi) & 0x01010101u) << 4u));
    qh[3] = static_cast<int32_t>(((qs4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> sh_hi) & 0x01010101u) << 4u));
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q5_k(
    const GgufQ5K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t s        = lane & 7u;
    const uint32_t grp      = s >> 1u;
    const uint32_t half     = s & 1u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q5[8][184]; /* 5,888B warp-private 128-bit coalesced staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const GgufQ5K* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            const float*   x_sum_m0 = x_sum + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc_lo = 0.0f, xsc_hi = 0.0f, xsum_lo = 0.0f, xsum_hi = 0.0f;
                if (b_ok) {
                    const uint32_t g32_lo = (b << 3u) + (grp << 1u);
                    const uint32_t g32_hi = g32_lo + 1u;
                    x_lo    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (half << 2u)));
                    x_hi    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (half << 2u)));
                    xsc_lo  = __ldg(&x_sc_m0[g32_lo]);
                    xsc_hi  = __ldg(&x_sc_m0[g32_hi]);
                    xsum_lo = __ldg(&x_sum_m0[g32_lo]);
                    xsum_hi = __ldg(&x_sum_m0[g32_hi]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q5_k_stage4_smem(wr[r], b0, bpr, lane, s_q5[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1, mn0_eff, mn1_eff;
                        gguf_q5_k_unpack_from_smem(s_q5[warp], lead, blk_in_w, s, grp, half, ql, qh, sc0, sc1, mn0_eff, mn1_eff);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        acc[r][0] = fmaf(static_cast<float>(dot_lo), sc0 * xsc_lo,
                                    fmaf(static_cast<float>(dot_hi), sc1 * xsc_hi,
                                    fmaf(mn0_eff, xsum_lo, fmaf(mn1_eff, xsum_hi, acc[r][0]))));
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufK45Smem<MB> sm;
            gguf_k45_zero_unused<MB>(sm, m_cnt, tid);
            const uint32_t pair_loc = (blk_in_w << 2u) + grp;
            const uint32_t g32_lo_l = pair_loc << 1u;
            const uint32_t g32_hi_l = g32_lo_l + 1u;
            const uint32_t h_off    = half << 2u;

            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_k45_load_smem<MB>(sm, x_i32, x_sc, x_sum, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float sc0[RPW], sc1[RPW], mn0_eff[RPW], mn1_eff[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q5_k_stage4_smem(wr[r], b0, bpr, lane, s_q5[warp]);
                    if (b_ok) {
                        gguf_q5_k_unpack_from_smem(s_q5[warp], lead, blk_in_w, s, grp, half,
                                                   ql[r], qh[r], sc0[r], sc1[r], mn0_eff[r], mn1_eff[r]);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][pair_loc][h_off]);
                        const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][pair_loc][h_off]);
                        const float xsc_lo  = sm.xsc[u][g32_lo_l];
                        const float xsc_hi  = sm.xsc[u][g32_hi_l];
                        const float xsum_lo = sm.xsum[u][g32_lo_l];
                        const float xsum_hi = sm.xsum[u][g32_hi_l];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            const int dot_lo = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            const int dot_hi = gguf_dp4a_4(qh[r][0], qh[r][1], qh[r][2], qh[r][3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(dot_lo), sc0[r] * xsc_lo,
                                        fmaf(static_cast<float>(dot_hi), sc1[r] * xsc_hi,
                                        fmaf(mn0_eff[r], xsum_lo, fmaf(mn1_eff[r], xsum_hi, acc[r][u]))));
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q5_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !x_sum || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ5K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q5_k<1, 4>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q5_k<4, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q5_k<8, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q5_k<16, 2>, wk, x_q8, x_sc, x_sum, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.3 Q6_K DP4A Kernel (M = 1..16+, Coalesced 128-bit Warp Staging, Literal 0-ULP!)
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ void gguf_q6_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t blk_byte_off,
    uint32_t s, uint32_t h, uint32_t pair, uint32_t is,
    int32_t (&ql)[4], int32_t (&qh)[4], float& sc0, float& sc1)
{
    const uint4 ql4 = smem_read_u4_align2(s_buf, blk_byte_off + (s << 4u));
    const uint4 qh4 = smem_read_u4_align2(s_buf, blk_byte_off + 128u + (h << 5u) + (is << 4u));
    const uint8_t* sb = reinterpret_cast<const uint8_t*>(s_buf) + blk_byte_off;
    uint16_t d_bits = 0u;
    memcpy(&d_bits, sb + 208u, 2);
    const float d = fp16_bits_to_f32(d_bits);
    const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(sb + 192u);
    sc0 = d * static_cast<float>(sc_ptr[(h << 3u) + (pair << 1u) + is]);
    sc1 = d * static_cast<float>(sc_ptr[(h << 3u) + ((pair + 2u) << 1u) + is]);

    const uint32_t sh_lo = pair << 1u;
    const uint32_t sh_hi = sh_lo + 4u;
    auto unpack6_lo = [&](uint32_t wl, uint32_t wh) -> int32_t {
        const uint32_t u = (wl & 0x0F0F0F0Fu) | (((wh >> sh_lo) & 0x03030303u) << 4u);
        return static_cast<int32_t>((u + 0x60606060u) ^ 0x80808080u);
    };
    auto unpack6_hi = [&](uint32_t wl, uint32_t wh) -> int32_t {
        const uint32_t u = ((wl >> 4u) & 0x0F0F0F0Fu) | (((wh >> sh_hi) & 0x03030303u) << 4u);
        return static_cast<int32_t>((u + 0x60606060u) ^ 0x80808080u);
    };
    ql[0] = unpack6_lo(ql4.x, qh4.x); ql[1] = unpack6_lo(ql4.y, qh4.y);
    ql[2] = unpack6_lo(ql4.z, qh4.z); ql[3] = unpack6_lo(ql4.w, qh4.w);
    qh[0] = unpack6_hi(ql4.x, qh4.x); qh[1] = unpack6_hi(ql4.y, qh4.y);
    qh[2] = unpack6_hi(ql4.z, qh4.z); qh[3] = unpack6_hi(ql4.w, qh4.w);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB <= 4 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q6_k(
    const GgufQ6K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t s        = lane & 7u;
    const uint32_t h        = s >> 2u;
    const uint32_t pair     = (s >> 1u) & 1u;
    const uint32_t is       = s & 1u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q6[8][224]; /* 7,168B warp-private 128-bit coalesced staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const GgufQ6K* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc_lo = 0.0f, xsc_hi = 0.0f;
                if (b_ok) {
                    const uint32_t g32_lo = (b << 3u) + (h << 2u) + pair;
                    const uint32_t g32_hi = g32_lo + 2u;
                    x_lo   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (is << 2u)));
                    x_hi   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (is << 2u)));
                    xsc_lo = __ldg(&x_sc_m0[g32_lo]);
                    xsc_hi = __ldg(&x_sc_m0[g32_hi]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q6_k_stage4_smem(wr[r], b0, bpr, lane, s_q6[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1;
                        gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, ql, qh, sc0, sc1);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        acc[r][0] = fmaf(static_cast<float>(dot_lo), sc0 * xsc_lo,
                                    fmaf(static_cast<float>(dot_hi), sc1 * xsc_hi, acc[r][0]));
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufK6Smem<MB> sm;
            gguf_k6_zero_unused<MB>(sm, m_cnt, tid);
            const uint32_t slot     = (blk_in_w << 2u) + (h << 1u) + pair;
            const uint32_t g32_lo_l = (blk_in_w << 3u) + (h << 2u) + pair;
            const uint32_t g32_hi_l = g32_lo_l + 2u;
            const uint32_t is_off   = is << 2u;

            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_k6_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float sc0[RPW], sc1[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q6_k_stage4_smem(wr[r], b0, bpr, lane, s_q6[warp]);
                    if (b_ok) {
                        gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, ql[r], qh[r], sc0[r], sc1[r]);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_a[u][slot][is_off]);
                        const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_b[u][slot][is_off]);
                        const float xsc_lo = sm.xsc[u][g32_lo_l];
                        const float xsc_hi = sm.xsc[u][g32_hi_l];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            const int dot_lo = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            const int dot_hi = gguf_dp4a_4(qh[r][0], qh[r][1], qh[r][2], qh[r][3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(dot_lo), sc0[r] * xsc_lo,
                                        fmaf(static_cast<float>(dot_hi), sc1[r] * xsc_hi, acc[r][u]));
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q6_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ6K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q6_k<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q6_k<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q6_k<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q6_k<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.4 Block-32 GGUF DP4A Kernels:
 *     Q4_0 (18B), Q4_1 (20B), Q5_0 (22B), Q5_1 (24B), Q8_0 (34B), IQ4_NL (18B), MXFP4 (17B)
 *     1 lane = 1 block of 32 elements -> 1 warp = 32 blocks (1024 K-elems)/step!
 *     100% coalesced LDG.128.NA + L2::256B warp-private SMEM staging (handles arbitrary +1B/+2B
 *     unaligned pointers, incl. 17B MXFP4!), shared-X across RPW={4,2}, literal 0-ULP M=1..16+!
 * ---------------------------------------------------------------------------- */

enum GgufB32Kind : uint32_t {
    GGUF_B32_Q4_0   = 0u,
    GGUF_B32_Q8_0   = 1u,
    GGUF_B32_IQ4_NL = 2u,
    GGUF_B32_Q4_1   = 3u,
    GGUF_B32_Q5_0   = 4u,
    GGUF_B32_Q5_1   = 5u,
    GGUF_B32_MXFP4  = 6u,
    GGUF_B32_Q8_1   = 7u,
};

template <uint32_t KIND>
struct GgufB32Traits {
    static constexpr size_t kBlkBytes =
        (KIND == GGUF_B32_Q4_0)   ? sizeof(GgufQ40)   :
        (KIND == GGUF_B32_Q4_1)   ? sizeof(GgufQ41)   :
        (KIND == GGUF_B32_Q5_0)   ? sizeof(GgufQ50)   :
        (KIND == GGUF_B32_Q5_1)   ? sizeof(GgufQ51)   :
        (KIND == GGUF_B32_Q8_0)   ? sizeof(GgufQ80)   :
        (KIND == GGUF_B32_Q8_1)   ? sizeof(GgufQ81)   :
        (KIND == GGUF_B32_IQ4_NL) ? sizeof(GgufIQ4NL) : sizeof(GgufMXFP4);
    static constexpr bool kHasMin = (KIND == GGUF_B32_Q4_1 || KIND == GGUF_B32_Q5_1);
    static constexpr uint32_t kMaxStageU4 = (15u + 32u * static_cast<uint32_t>(kBlkBytes) + 15u) >> 4u;
    static constexpr uint32_t kStageU32   = (kMaxStageU4 + 1u) << 2u; /* +4 u32 margin for unaligned tail */
};

template <size_t BLK_BYTES>
static __device__ __forceinline__ uint32_t gguf_b32_stage32_smem(
    const uint8_t* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf)
{
    const uint32_t  n_blks = min(32u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + static_cast<size_t>(b0) * BLK_BYTES);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..15 */
    const uint32_t  n_u4   = (lead_b + n_blks * static_cast<uint32_t>(BLK_BYTES) + 15u) >> 4u;
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = ld_stream_u4_l256(src4, lane);
    }
    if (lane + 32u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 32u) << 2u]) = ld_stream_u4_l256(src4, lane + 32u);
    }
    if constexpr (BLK_BYTES > 30u) {
        if (lane + 64u < n_u4) {
            *reinterpret_cast<uint4*>(&s_buf[(lane + 64u) << 2u]) = ld_stream_u4_l256(src4, lane + 64u);
        }
    }
    __syncwarp();
    return lead_b;
}

template <uint32_t KIND>
static __device__ __forceinline__ void gguf_b32_unpack_smem(
    const uint32_t* __restrict__ s_buf, uint32_t lead_b, uint32_t lane,
    int32_t (&ql)[4], int32_t (&qh)[4], float& d, float& m_val)
{
    constexpr uint32_t kBlkBytes = static_cast<uint32_t>(GgufB32Traits<KIND>::kBlkBytes);
    const uint32_t off = lead_b + lane * kBlkBytes;
    m_val = 0.0f;

    if constexpr (KIND == GGUF_B32_Q4_0) {
        d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, off));
        const uint4 qs4 = smem_read_u4_align2(s_buf, off + 2u);
        ql[0] = static_cast<int32_t>(((qs4.x & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        ql[1] = static_cast<int32_t>(((qs4.y & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        ql[2] = static_cast<int32_t>(((qs4.z & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        ql[3] = static_cast<int32_t>(((qs4.w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        qh[0] = static_cast<int32_t>((((qs4.x >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        qh[1] = static_cast<int32_t>((((qs4.y >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        qh[2] = static_cast<int32_t>((((qs4.z >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        qh[3] = static_cast<int32_t>((((qs4.w >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
    } else if constexpr (KIND == GGUF_B32_Q4_1) {
        const uint32_t dm = smem_read_u32_align2(s_buf, off);
        d     = fp16_bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        m_val = fp16_bits_to_f32(static_cast<uint16_t>(dm >> 16u));
        const uint4 qs4 = smem_read_u4_align2(s_buf, off + 4u);
        ql[0] = static_cast<int32_t>(qs4.x & 0x0F0F0F0Fu);
        ql[1] = static_cast<int32_t>(qs4.y & 0x0F0F0F0Fu);
        ql[2] = static_cast<int32_t>(qs4.z & 0x0F0F0F0Fu);
        ql[3] = static_cast<int32_t>(qs4.w & 0x0F0F0F0Fu);
        qh[0] = static_cast<int32_t>((qs4.x >> 4u) & 0x0F0F0F0Fu);
        qh[1] = static_cast<int32_t>((qs4.y >> 4u) & 0x0F0F0F0Fu);
        qh[2] = static_cast<int32_t>((qs4.z >> 4u) & 0x0F0F0F0Fu);
        qh[3] = static_cast<int32_t>((qs4.w >> 4u) & 0x0F0F0F0Fu);
    } else if constexpr (KIND == GGUF_B32_Q5_0) {
        d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, off));
        const uint32_t qh_bits = smem_read_u32_align2(s_buf, off + 2u);
        const uint4    qs4     = smem_read_u4_align2(s_buf, off + 6u);
        auto upk5s = [](uint32_t nib4, uint32_t hb4) -> int32_t {
            const uint32_t u = nib4 | gguf_expand_4bits_to_b4(hb4);
            return static_cast<int32_t>((u + 0x70707070u) ^ 0x80808080u);
        };
        ql[0] = upk5s(qs4.x & 0x0F0F0F0Fu, qh_bits >>  0u);
        ql[1] = upk5s(qs4.y & 0x0F0F0F0Fu, qh_bits >>  4u);
        ql[2] = upk5s(qs4.z & 0x0F0F0F0Fu, qh_bits >>  8u);
        ql[3] = upk5s(qs4.w & 0x0F0F0F0Fu, qh_bits >> 12u);
        qh[0] = upk5s((qs4.x >> 4u) & 0x0F0F0F0Fu, qh_bits >> 16u);
        qh[1] = upk5s((qs4.y >> 4u) & 0x0F0F0F0Fu, qh_bits >> 20u);
        qh[2] = upk5s((qs4.z >> 4u) & 0x0F0F0F0Fu, qh_bits >> 24u);
        qh[3] = upk5s((qs4.w >> 4u) & 0x0F0F0F0Fu, qh_bits >> 28u);
    } else if constexpr (KIND == GGUF_B32_Q5_1) {
        const uint32_t dm = smem_read_u32_align2(s_buf, off);
        d     = fp16_bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        m_val = fp16_bits_to_f32(static_cast<uint16_t>(dm >> 16u));
        const uint32_t qh_bits = smem_read_u32_align2(s_buf, off + 4u);
        const uint4    qs4     = smem_read_u4_align2(s_buf, off + 8u);
        ql[0] = static_cast<int32_t>((qs4.x & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >>  0u));
        ql[1] = static_cast<int32_t>((qs4.y & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >>  4u));
        ql[2] = static_cast<int32_t>((qs4.z & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >>  8u));
        ql[3] = static_cast<int32_t>((qs4.w & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 12u));
        qh[0] = static_cast<int32_t>(((qs4.x >> 4u) & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 16u));
        qh[1] = static_cast<int32_t>(((qs4.y >> 4u) & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 20u));
        qh[2] = static_cast<int32_t>(((qs4.z >> 4u) & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 24u));
        qh[3] = static_cast<int32_t>(((qs4.w >> 4u) & 0x0F0F0F0Fu) | gguf_expand_4bits_to_b4(qh_bits >> 28u));
    } else if constexpr (KIND == GGUF_B32_Q8_0) {
        d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, off));
        const uint4 qlo = smem_read_u4_align2(s_buf, off + 2u);
        const uint4 qhi = smem_read_u4_align2(s_buf, off + 18u);
        ql[0] = static_cast<int32_t>(qlo.x); ql[1] = static_cast<int32_t>(qlo.y);
        ql[2] = static_cast<int32_t>(qlo.z); ql[3] = static_cast<int32_t>(qlo.w);
        qh[0] = static_cast<int32_t>(qhi.x); qh[1] = static_cast<int32_t>(qhi.y);
        qh[2] = static_cast<int32_t>(qhi.z); qh[3] = static_cast<int32_t>(qhi.w);
    } else if constexpr (KIND == GGUF_B32_Q8_1) {
        d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, off));
        const uint4 qlo = smem_read_u4_align2(s_buf, off + 4u);
        const uint4 qhi = smem_read_u4_align2(s_buf, off + 20u);
        ql[0] = static_cast<int32_t>(qlo.x); ql[1] = static_cast<int32_t>(qlo.y);
        ql[2] = static_cast<int32_t>(qlo.z); ql[3] = static_cast<int32_t>(qlo.w);
        qh[0] = static_cast<int32_t>(qhi.x); qh[1] = static_cast<int32_t>(qhi.y);
        qh[2] = static_cast<int32_t>(qhi.z); qh[3] = static_cast<int32_t>(qhi.w);
    } else if constexpr (KIND == GGUF_B32_IQ4_NL) {
        d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, off));
        const uint4 qs4 = smem_read_u4_align2(s_buf, off + 2u);
        ql[0] = gguf_iq4nl_lut4(qs4.x);
        ql[1] = gguf_iq4nl_lut4(qs4.y);
        ql[2] = gguf_iq4nl_lut4(qs4.z);
        ql[3] = gguf_iq4nl_lut4(qs4.w);
        qh[0] = gguf_iq4nl_lut4(qs4.x >> 4u);
        qh[1] = gguf_iq4nl_lut4(qs4.y >> 4u);
        qh[2] = gguf_iq4nl_lut4(qs4.z >> 4u);
        qh[3] = gguf_iq4nl_lut4(qs4.w >> 4u);
    } else {
        /* GGUF_B32_MXFP4 (17B: uint8 e + 16B packed E2M1 nibbles -> exact 2x E2M1 LUT * e8m0_half) */
        const uint32_t e  = (s_buf[off >> 2u] >> ((off & 3u) << 3u)) & 0xFFu;
        const uint32_t db = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23u);
        d = __uint_as_float(db);
        const uint4 qs4 = smem_read_u4_align1(s_buf, off + 1u);
        ql[0] = gguf_mxfp4_lut4(qs4.x);
        ql[1] = gguf_mxfp4_lut4(qs4.y);
        ql[2] = gguf_mxfp4_lut4(qs4.z);
        ql[3] = gguf_mxfp4_lut4(qs4.w);
        qh[0] = gguf_mxfp4_lut4(qs4.x >> 4u);
        qh[1] = gguf_mxfp4_lut4(qs4.y >> 4u);
        qh[2] = gguf_mxfp4_lut4(qs4.z >> 4u);
        qh[3] = gguf_mxfp4_lut4(qs4.w >> 4u);
    }
}

template <uint32_t KIND, int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_b32(
    const uint8_t* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    constexpr size_t   kBlkBytes = GgufB32Traits<KIND>::kBlkBytes;
    constexpr bool     kHasMin   = GgufB32Traits<KIND>::kHasMin;
    constexpr uint32_t kStageU32 = GgufB32Traits<KIND>::kStageU32;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_stage[8][kStageU32];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr * kBlkBytes;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * bpr * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * bpr;
            const float*   x_sum_m0 = kHasMin ? (x_sum + static_cast<size_t>(m0) * bpr) : nullptr;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 32u) {
                const uint32_t b = b0 + lane;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f, xsum = 0.0f;
                if (b_ok) {
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(b) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(b) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[b]);
                    if constexpr (kHasMin) xsum = __ldg(&x_sum_m0[b]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b32_stage32_smem<kBlkBytes>(wr[r], b0, bpr, lane, s_stage[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float d, mv;
                        gguf_b32_unpack_smem<KIND>(s_stage[warp], lead, lane, ql, qh, d, mv);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        if constexpr (kHasMin) {
                            acc[r][0] = fmaf(static_cast<float>(dot), d * xsc, fmaf(mv, xsum, acc[r][0]));
                        } else {
                            acc[r][0] = fmaf(static_cast<float>(dot), d * xsc, acc[r][0]);
                        }
                    }
                    __syncwarp();
                }
            }
        } else if constexpr (kHasMin) {
            __shared__ __align__(16) GgufB32MinSmem<MB> sm;
            gguf_b32_min_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 32u) {
                gguf_b32_min_load_smem<MB>(sm, x_i32, x_sc, x_sum, m0, m_cnt, bpr, b0, tid);
                __syncthreads();
                const uint32_t b = b0 + lane;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float d[RPW], mv[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b32_stage32_smem<kBlkBytes>(wr[r], b0, bpr, lane, s_stage[warp]);
                    if (b_ok) gguf_b32_unpack_smem<KIND>(s_stage[warp], lead, lane, ql[r], qh[r], d[r], mv[r]);
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                        const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                        const float xsc  = sm.xsc[u][lane];
                        const float xsum = sm.xsum[u][lane];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            int dot = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            dot = __dp4a(qh[r][0], x_hi.x, dot);
                            dot = __dp4a(qh[r][1], x_hi.y, dot);
                            dot = __dp4a(qh[r][2], x_hi.z, dot);
                            dot = __dp4a(qh[r][3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), d[r] * xsc, fmaf(mv[r], xsum, acc[r][u]));
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 32u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, bpr, b0, tid);
                __syncthreads();
                const uint32_t b = b0 + lane;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float d[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b32_stage32_smem<kBlkBytes>(wr[r], b0, bpr, lane, s_stage[warp]);
                    if (b_ok) {
                        float mv_unused;
                        gguf_b32_unpack_smem<KIND>(s_stage[warp], lead, lane, ql[r], qh[r], d[r], mv_unused);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                        const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                        const float xsc  = sm.xsc[u][lane];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            int dot = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            dot = __dp4a(qh[r][0], x_hi.x, dot);
                            dot = __dp4a(qh[r][1], x_hi.y, dot);
                            dot = __dp4a(qh[r][2], x_hi.z, dot);
                            dot = __dp4a(qh[r][3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), d[r] * xsc, acc[r][u]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

template <uint32_t KIND>
inline cudaError_t launch_gguf_dp4a_b32_impl(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream,
    bool enable_pdl)
{
    if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    if constexpr (GgufB32Traits<KIND>::kHasMin) {
        if (!x_sum) return cudaErrorInvalidValue;
    }
    const auto* wb = reinterpret_cast<const uint8_t*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_b32<KIND, 1, 4>, wb, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_b32<KIND, 4, 2>, wb, x_q8, x_sc, x_sum, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_b32<KIND, 8, 2>, wb, x_q8, x_sc, x_sum, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_b32<KIND, 16, 2>, wb, x_q8, x_sc, x_sum, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.4b Dense NVFP4 (E2M1, FP8 E4M3 scale per 16 values, one factor per matrix) and MXFP4 (UE8M0 scale per 32) from
 *      safetensors. Weights and scales lie apart: w [N, K/8] u32, scales [N, K/16] or [N, K/32] bytes.
 *      Twice an E2M1 value is a whole number up to 12, so the DP4A sums are exact. Input: Q8-g32, as for GGUF.
 * ---------------------------------------------------------------------------- */
static __device__ __forceinline__ void fp4_unpack8_i8(uint32_t w8, int32_t& lo, int32_t& hi)
{
    const uint32_t even = static_cast<uint32_t>(gguf_mxfp4_lut4(w8));       /* values 0, 2, 4, 6 */
    const uint32_t odd  = static_cast<uint32_t>(gguf_mxfp4_lut4(w8 >> 4u)); /* values 1, 3, 5, 7 */
    lo = static_cast<int32_t>(__byte_perm(even, odd, 0x5140u));
    hi = static_cast<int32_t>(__byte_perm(even, odd, 0x7362u));
}

/* 32 weights of one row as 2x integers and the two half scales of their groups of 16. */
template <bool NVFP4>
static __device__ __forceinline__ void fp4_load32(
    const uint32_t* __restrict__ wr, const uint8_t* __restrict__ sr, uint32_t b, float half_mult,
    int32_t (&ql)[4], int32_t (&qh)[4], float& d0, float& d1)
{
    const uint4 v = ld_stream_u4_l256(reinterpret_cast<const uint4*>(wr), b);
    fp4_unpack8_i8(v.x, ql[0], ql[1]);
    fp4_unpack8_i8(v.y, ql[2], ql[3]);
    fp4_unpack8_i8(v.z, qh[0], qh[1]);
    fp4_unpack8_i8(v.w, qh[2], qh[3]);
    if constexpr (NVFP4) {
        const uint32_t s2 = __ldg(reinterpret_cast<const uint16_t*>(sr) + b);
        d0 = ::bloodengine::cuda_math::fp8_e4m3_to_f32(static_cast<uint8_t>(s2 & 0xFFu)) * half_mult;
        d1 = ::bloodengine::cuda_math::fp8_e4m3_to_f32(static_cast<uint8_t>(s2 >> 8u)) * half_mult;
    } else {
        d0 = d1 = ::bloodengine::cuda_math::decode_ue8m0_f32(__ldg(sr + b)) * half_mult;
    }
}

template <bool NVFP4, int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_fp4_micro_dp4a(
    const uint32_t* __restrict__ w,
    const uint8_t*  __restrict__ scales,
    float half_mult,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N) {
        const uint32_t bpr   = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const uint32_t* wr[RPW];
        const uint8_t*  sr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = min(row0 + static_cast<uint32_t>(r), N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr * 4u;
            sr[r] = scales + static_cast<size_t>(rr) * bpr * (NVFP4 ? 2u : 1u);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        const auto add = [](const int32_t (&ql)[4], const int32_t (&qh)[4], float d0, float d1,
                            const int4& x_lo, const int4& x_hi, float xsc, float a) {
            const int lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
            const int hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
            return fmaf(static_cast<float>(hi), d1 * xsc, fmaf(static_cast<float>(lo), d0 * xsc, a));
        };

        if constexpr (MB == 1) {
            for (uint32_t b = lane; b < bpr; b += 32u) {
                const int4  x_lo = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(b) * 8ULL));
                const int4  x_hi = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(b) * 8ULL + 4ULL));
                const float xsc  = __ldg(&x_sc[b]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    int32_t ql[4], qh[4];
                    float d0, d1;
                    fp4_load32<NVFP4>(wr[r], sr[r], b, half_mult, ql, qh, d0, d1);
                    acc[r][0] = add(ql, qh, d0, d1, x_lo, x_hi, xsc, acc[r][0]);
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 32u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, 0u, m_cnt, bpr, b0, tid);
                __syncthreads();
                const uint32_t b = b0 + lane;
                if (b < bpr) {
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        int32_t ql[4], qh[4];
                        float d0, d1;
                        fp4_load32<NVFP4>(wr[r], sr[r], b, half_mult, ql, qh, d0, d1);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            acc[r][u] = add(ql, qh, d0, d1, x_lo, x_hi, sm.xsc[u][lane], acc[r][u]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(u) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* y [M, N] = x [M, K] * w^T for 1 to 16 rows; x comes from launch_gguf_quant_x_q8_g32. K must be a multiple of 32. */
inline cudaError_t launch_fp4_micro_dp4a(
    const uint32_t* w, const uint8_t* scales, bool nvfp4, float global_mult,
    const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || M > 16u || N == 0u || K == 0u || (K & 31u) != 0u || !w || !scales || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const float half_mult = nvfp4 ? 0.5f * global_mult : 0.5f;
    const auto  go = [&](auto kernel, uint32_t rows) {
        return be_launch_pdl(stream, dim3((N + rows - 1u) / rows), dim3(256u), 0, enable_pdl,
                             kernel, w, scales, half_mult, x_q8, x_sc, y, M, N, K);
    };
    if (M == 1u) return nvfp4 ? go(k_fp4_micro_dp4a<true, 1, 4>, 32u)  : go(k_fp4_micro_dp4a<false, 1, 4>, 32u);
    if (M <= 4u) return nvfp4 ? go(k_fp4_micro_dp4a<true, 4, 2>, 16u)  : go(k_fp4_micro_dp4a<false, 4, 2>, 16u);
    if (M <= 8u) return nvfp4 ? go(k_fp4_micro_dp4a<true, 8, 2>, 16u)  : go(k_fp4_micro_dp4a<false, 8, 2>, 16u);
    return nvfp4 ? go(k_fp4_micro_dp4a<true, 16, 2>, 16u) : go(k_fp4_micro_dp4a<false, 16, 2>, 16u);
}

inline cudaError_t launch_gguf_dp4a_q4_0(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    (void)x_sum;
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q4_0>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_q4_1(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q4_1>(w, x_q8, x_sc, x_sum, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_q5_0(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q5_0>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_q5_1(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q5_1>(w, x_q8, x_sc, x_sum, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_q8_0(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q8_0>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_q8_1(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_Q8_1>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_iq4_nl(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_IQ4_NL>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

inline cudaError_t launch_gguf_dp4a_mxfp4(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    return launch_gguf_dp4a_b32_impl<GGUF_B32_MXFP4>(w, x_q8, x_sc, nullptr, y, M, N, K, stream, enable_pdl);
}

/* ----------------------------------------------------------------------------
 * 2.4a Block-256 GGUF Q2_K (84B), Q3_K (110B), & IQ3_S (110B) DP4A Kernels
 *      1 warp = 4 consecutive superblocks (32 g32 groups = 1024 K-elems/step)
 *      100% coalesced 1-shot LDG.128.NA + L2::256B warp staging (<= 29 uint4s/warp!),
 *      pure register math, Law-7 0-ULP M=1..16+, safe for +2B unaligned weight pointers!
 * ---------------------------------------------------------------------------- */

template <size_t BLK_BYTES>
static __device__ __forceinline__ uint4 gguf_b256_prefetch4_u4(
    const uint8_t* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t& lead_b)
{
    static_assert(BLK_BYTES <= 120u, "4 blocks must fit in 32 uint4s (<=512B)");
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + static_cast<size_t>(b0) * BLK_BYTES);
    const uintptr_t base_a = raw_a & ~15ULL;
    lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (even) */
    const uint32_t  n_u4   = (lead_b + n_blks * static_cast<uint32_t>(BLK_BYTES) + 15u) >> 4u; /* <= 29 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);
    if (lane < n_u4) {
        if constexpr (BLK_BYTES == 84u) return ld_stream_u4_l256(src4, lane);
        else                            return ld_stream_u4(src4, lane);
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

template <size_t BLK_BYTES>
static __device__ __forceinline__ uint32_t gguf_b256_stage4_smem_1shot(
    const uint8_t* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf)
{
    uint32_t lead_b = 0u;
    const uint4 v = gguf_b256_prefetch4_u4<BLK_BYTES>(row_ptr, b0, bpr, lane, lead_b);
    constexpr uint32_t kMaxU4 = (14u + 4u * static_cast<uint32_t>(BLK_BYTES) + 15u) >> 4u;
    if (lane < kMaxU4) *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = v;
    __syncwarp();
    return lead_b;
}

template <int MB>
struct GgufQ2KSmem {
    int32_t xq_lo[MB][32][4];
    int32_t xq_hi[MB][32][4];
    float   xsc[MB][32];
    int32_t xsum_lo[MB][32];
    int32_t xsum_hi[MB][32];
};

template <int MB>
static __device__ __forceinline__ void gguf_q2k_zero_unused(
    GgufQ2KSmem<MB>& sm, uint32_t m_cnt, uint32_t tid)
{
    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t g = tid & 31u;
        const uint32_t r = tid >> 5u;
        for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 8u) {
            const uint32_t u = ub + r;
            if (u < static_cast<uint32_t>(MB)) {
                *reinterpret_cast<int4*>(&sm.xq_lo[u][g][0]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sm.xq_hi[u][g][0]) = make_int4(0, 0, 0, 0);
                sm.xsc[u][g]     = 0.0f;
                sm.xsum_lo[u][g] = 0;
                sm.xsum_hi[u][g] = 0;
            }
        }
    }
}

template <int MB>
static __device__ __forceinline__ void gguf_q2k_load_smem(
    GgufQ2KSmem<MB>& sm,
    const int32_t* __restrict__ x_i32,
    const float*   __restrict__ x_sc,
    uint32_t m0, uint32_t m_cnt, uint32_t n_g32, uint32_t g0, uint32_t tid)
{
    const uint32_t g_loc = tid & 31u;
    const uint32_t r     = tid >> 5u;
    const uint32_t g     = g0 + g_loc;
    const bool     g_ok  = (g < n_g32);
    for (uint32_t ub = 0u; ub < m_cnt; ub += 8u) {
        const uint32_t u = ub + r;
        if (u < m_cnt) {
            if (g_ok) {
                const size_t base = (static_cast<size_t>(m0 + u) * n_g32 + g) * 8ULL;
                const int4 xl = __ldg(reinterpret_cast<const int4*>(x_i32 + base));
                const int4 xh = __ldg(reinterpret_cast<const int4*>(x_i32 + base + 4ULL));
                *reinterpret_cast<int4*>(&sm.xq_lo[u][g_loc][0]) = xl;
                *reinterpret_cast<int4*>(&sm.xq_hi[u][g_loc][0]) = xh;
                sm.xsc[u][g_loc]     = __ldg(&x_sc[static_cast<size_t>(m0 + u) * n_g32 + g]);
                sm.xsum_lo[u][g_loc] = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, xl);
                sm.xsum_hi[u][g_loc] = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, xh);
            } else {
                *reinterpret_cast<int4*>(&sm.xq_lo[u][g_loc][0]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sm.xq_hi[u][g_loc][0]) = make_int4(0, 0, 0, 0);
                sm.xsc[u][g_loc]     = 0.0f;
                sm.xsum_lo[u][g_loc] = 0;
                sm.xsum_hi[u][g_loc] = 0;
            }
        }
    }
}

/* --- Q2_K (84B) --- */
static __device__ __forceinline__ void gguf_q2_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g32_in_blk,
    int32_t (&ql)[4], int32_t (&qh)[4],
    uint32_t& sc_pair, float& d, float& dmin)
{
    const uint32_t blk_off = lead_b + blk_in_w * 84u;
    const uint32_t half128 = g32_in_blk >> 2u; /* 0 or 1 */
    const uint32_t s       = g32_in_blk & 3u;  /* 0..3 */
    const uint32_t sh_q    = s << 1u;          /* 0, 2, 4, 6 */
    const uint32_t sb0     = (half128 << 3u) + (s << 1u);

    sc_pair = static_cast<uint32_t>(smem_read_u16_align2(s_buf, blk_off + sb0));
    const uint32_t dm = smem_read_u32_align2(s_buf, blk_off + 80u);
    d    = fp16_bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
    dmin = fp16_bits_to_f32(static_cast<uint16_t>(dm >> 16u));

    const uint4 q_lo4 = smem_read_u4_align2(s_buf, blk_off + 16u + (half128 << 5u));
    const uint4 q_hi4 = smem_read_u4_align2(s_buf, blk_off + 32u + (half128 << 5u));
    ql[0] = static_cast<int32_t>((q_lo4.x >> sh_q) & 0x03030303u);
    ql[1] = static_cast<int32_t>((q_lo4.y >> sh_q) & 0x03030303u);
    ql[2] = static_cast<int32_t>((q_lo4.z >> sh_q) & 0x03030303u);
    ql[3] = static_cast<int32_t>((q_lo4.w >> sh_q) & 0x03030303u);
    qh[0] = static_cast<int32_t>((q_hi4.x >> sh_q) & 0x03030303u);
    qh[1] = static_cast<int32_t>((q_hi4.y >> sh_q) & 0x03030303u);
    qh[2] = static_cast<int32_t>((q_hi4.z >> sh_q) & 0x03030303u);
    qh[3] = static_cast<int32_t>((q_hi4.w >> sh_q) & 0x03030303u);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q2_k(
    const GgufQ2K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t blk_in_w   = lane >> 3u;
    const uint32_t g32_in_blk = lane & 7u;
    const uint32_t row0       = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0         = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q2[8][96]; /* 3,072B warp-private 128-bit staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufQ2K);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b      = b0 + blk_in_w;
                const bool     b_ok   = (b < bpr);
                const uint32_t n_blks = min(4u, bpr - b0);
                uint4 v[RPW];
                uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(wr[r] + static_cast<size_t>(b0) * sizeof(GgufQ2K));
                    const uintptr_t base_a = raw_a & ~15ULL;
                    lead[r] = static_cast<uint32_t>(raw_a - base_a);
                    const uint32_t n_u4 = (lead[r] + n_blks * static_cast<uint32_t>(sizeof(GgufQ2K)) + 15u) >> 4u;
                    v[r] = (lane < n_u4)
                        ? ld_stream_u4_l256(reinterpret_cast<const uint4*>(base_a), lane)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                int sum_x_lo = 0, sum_x_hi = 0;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g32_in_blk;
                    x_lo     = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi     = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc      = __ldg(&x_sc_m0[g32]);
                    sum_x_lo = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, x_lo);
                    sum_x_hi = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, x_hi);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 24u) *reinterpret_cast<uint4*>(&s_q2[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        uint32_t sc_pair;
                        float d, dmin;
                        gguf_q2_k_unpack_from_smem(s_q2[warp], lead[r], blk_in_w, g32_in_blk, ql, qh, sc_pair, d, dmin);
                        const uint32_t sc0 = sc_pair & 0xFFu;
                        const uint32_t sc1 = sc_pair >> 8u;
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        const int q_term = static_cast<int>(sc0 & 15u) * dot_lo + static_cast<int>(sc1 & 15u) * dot_hi;
                        const int m_term = static_cast<int>(sc0 >> 4u) * sum_x_lo + static_cast<int>(sc1 >> 4u) * sum_x_hi;
                        acc[r][0] = fmaf(static_cast<float>(q_term), d * xsc,
                                    fmaf(static_cast<float>(m_term), -dmin * xsc, acc[r][0]));
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufQ2KSmem<MB> sm;
            gguf_q2k_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_q2k_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW];
                uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    v[r] = gguf_b256_prefetch4_u4<sizeof(GgufQ2K)>(wr[r], b0, bpr, lane, lead[r]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 24u) *reinterpret_cast<uint4*>(&s_q2[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        uint32_t sc_pair;
                        float d, dmin;
                        gguf_q2_k_unpack_from_smem(s_q2[warp], lead[r], blk_in_w, g32_in_blk, ql, qh, sc_pair, d, dmin);
                        const uint32_t sc0 = sc_pair & 0xFFu;
                        const uint32_t sc1 = sc_pair >> 8u;
                        const int s0  = static_cast<int>(sc0 & 15u);
                        const int s1  = static_cast<int>(sc1 & 15u);
                        const int ms0 = static_cast<int>(sc0 >> 4u);
                        const int ms1 = static_cast<int>(sc1 >> 4u);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            const int q_term = s0 * gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)
                                             + s1 * gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                            const int m_term = ms0 * sm.xsum_lo[u][lane] + ms1 * sm.xsum_hi[u][lane];
                            acc[r][u] = fmaf(static_cast<float>(q_term), d * xsc,
                                        fmaf(static_cast<float>(m_term), -dmin * xsc, acc[r][u]));
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q2_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ2K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q2_k<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q2_k<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q2_k<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q2_k<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

inline cudaError_t launch_gguf_dp4a_q2_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    (void)x_sum;
    return launch_gguf_dp4a_q2_k(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
}

/* --- Q3_K (110B) --- */
static __device__ __forceinline__ void gguf_q3_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g32_in_blk,
    int32_t (&ql)[4], int32_t (&qh)[4],
    int32_t& sc0, int32_t& sc1, float& d)
{
    const uint32_t blk_off = lead_b + blk_in_w * 110u;
    const uint32_t half128 = g32_in_blk >> 2u; /* 0 or 1 */
    const uint32_t s       = g32_in_blk & 3u;  /* 0..3 */
    const uint32_t sh_q    = s << 1u;          /* 0, 2, 4, 6 */
    const uint32_t hm_bit  = g32_in_blk;       /* 4 * half128 + s in 0..7 */

    const uint4 hm_lo = smem_read_u4_align2(s_buf, blk_off + 0u);
    const uint4 hm_hi = smem_read_u4_align2(s_buf, blk_off + 16u);
    const uint4 qs_lo = smem_read_u4_align2(s_buf, blk_off + 32u + (half128 << 5u));
    const uint4 qs_hi = smem_read_u4_align2(s_buf, blk_off + 48u + (half128 << 5u));

    auto upk3 = [&](uint32_t wq, uint32_t wh) -> int32_t {
        const uint32_t u = ((wq >> sh_q) & 0x03030303u) | (((wh >> hm_bit) & 0x01010101u) << 2u);
        return static_cast<int32_t>((u + 0x7C7C7C7Cu) ^ 0x80808080u);
    };
    ql[0] = upk3(qs_lo.x, hm_lo.x); ql[1] = upk3(qs_lo.y, hm_lo.y);
    ql[2] = upk3(qs_lo.z, hm_lo.z); ql[3] = upk3(qs_lo.w, hm_lo.w);
    qh[0] = upk3(qs_hi.x, hm_hi.x); qh[1] = upk3(qs_hi.y, hm_hi.y);
    qh[2] = upk3(qs_hi.z, hm_hi.z); qh[3] = upk3(qs_hi.w, hm_hi.w);

    const uint32_t sc_w0 = smem_read_u32_align2(s_buf, blk_off + 96u);
    const uint32_t sc_w1 = smem_read_u32_align2(s_buf, blk_off + 100u);
    const uint32_t sc_w2 = smem_read_u32_align2(s_buf, blk_off + 104u);
    d = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off + 108u));

    const uint32_t is0     = g32_in_blk << 1u;
    const uint32_t q_idx   = (is0 >> 2u) & 1u;
    const uint32_t sub2    = is0 & 2u;
    const uint32_t lo_word = (q_idx == 0u) ? sc_w0 : sc_w1;
    const uint32_t lo_pair = lo_word >> (sub2 << 3u);
    const uint32_t low4_0  = (half128 ? (lo_pair >> 4u)  : lo_pair) & 0x0Fu;
    const uint32_t low4_1  = (half128 ? (lo_pair >> 12u) : (lo_pair >> 8u)) & 0x0Fu;

    const uint32_t hi_sh   = (is0 >> 2u) << 1u;
    const uint32_t hi_pair = sc_w2 >> (sub2 << 3u);
    const uint32_t hi2_0   = (hi_pair >> hi_sh) & 0x03u;
    const uint32_t hi2_1   = (hi_pair >> (8u + hi_sh)) & 0x03u;

    sc0 = static_cast<int32_t>(low4_0 | (hi2_0 << 4u)) - 32;
    sc1 = static_cast<int32_t>(low4_1 | (hi2_1 << 4u)) - 32;
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q3_k(
    const GgufQ3K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t blk_in_w   = lane >> 3u;
    const uint32_t g32_in_blk = lane & 7u;
    const uint32_t row0       = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0         = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q3[8][124]; /* 3,968B warp-private 128-bit staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufQ3K);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g32_in_blk;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b256_stage4_smem_1shot<sizeof(GgufQ3K)>(wr[r], b0, bpr, lane, s_q3[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        int32_t sc0, sc1;
                        float d;
                        gguf_q3_k_unpack_from_smem(s_q3[warp], lead, blk_in_w, g32_in_blk, ql, qh, sc0, sc1, d);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        const int total  = sc0 * dot_lo + sc1 * dot_hi;
                        acc[r][0] = fmaf(static_cast<float>(total), d * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW];
                uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    v[r] = gguf_b256_prefetch4_u4<sizeof(GgufQ3K)>(wr[r], b0, bpr, lane, lead[r]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 30u) *reinterpret_cast<uint4*>(&s_q3[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        int32_t sc0, sc1;
                        float d;
                        gguf_q3_k_unpack_from_smem(s_q3[warp], lead[r], blk_in_w, g32_in_blk, ql, qh, sc0, sc1, d);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            const int total  = sc0 * gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)
                                             + sc1 * gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(total), d * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q3_k(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufQ3K*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q3_k<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q3_k<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q3_k<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_q3_k<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

/* --- IQ3_S (110B, exact 512-entry lattice grid staged in 2 KiB SMEM -> zero LDC replay!) --- */
static __device__ __forceinline__ void gguf_iq3_s_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    const uint32_t* __restrict__ s_grid,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& sc)
{
    const uint32_t blk_off = lead_b + blk_in_w * 110u;
    const float    d       = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off));
    const uint32_t qs_w0   = smem_read_u32_align2(s_buf, blk_off + 2u + (g << 3u));
    const uint32_t qs_w1   = smem_read_u32_align2(s_buf, blk_off + 6u + (g << 3u));
    const uint32_t qh_off  = blk_off + 66u + g;
    const uint32_t qh_b    = (s_buf[qh_off >> 2u] >> ((qh_off & 3u) << 3u)) & 0xFFu;
    const uint32_t sgns    = smem_read_u32_align2(s_buf, blk_off + 74u + (g << 2u));
    const uint32_t sc_off  = blk_off + 106u + (g >> 1u);
    const uint32_t sc_b    = (s_buf[sc_off >> 2u] >> ((sc_off & 3u) << 3u)) & 0xFFu;
    const uint32_t sc_n    = (g & 1u) ? (sc_b >> 4u) : (sc_b & 0x0Fu);
    sc = d * static_cast<float>(1u + (sc_n << 1u));

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t idx_l = ((qs_w0 >> (k << 3u)) & 0xFFu) | (((qh_b >> k) & 1u) << 8u);
        const uint32_t idx_h = ((qs_w1 >> (k << 3u)) & 0xFFu) | (((qh_b >> (k + 4u)) & 1u) << 8u);
        ql[k] = gguf_iq3s_apply_signs(s_grid[idx_l], sgns >> (k << 2u));
        qh[k] = gguf_iq3s_apply_signs(s_grid[idx_h], sgns >> ((k + 4u) << 2u));
    }
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq3_s(
    const GgufIQ3S* __restrict__ w,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_grid[512];    /* 2,048B lattice table in SMEM (0 LDC replay) */
    __shared__ __align__(16) uint32_t s_iq3[8][124];  /* 3,968B warp-private 128-bit staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        s_grid[tid]        = kGgufIq3sGrid[tid];
        s_grid[tid + 256u] = kGgufIq3sGrid[tid + 256u];
        __syncthreads();

        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufIQ3S);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b256_stage4_smem_1shot<sizeof(GgufIQ3S)>(wr[r], b0, bpr, lane, s_iq3[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc;
                        gguf_iq3_s_unpack_from_smem(s_iq3[warp], s_grid, lead, blk_in_w, g, ql, qh, sc);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW];
                uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    v[r] = gguf_b256_prefetch4_u4<sizeof(GgufIQ3S)>(wr[r], b0, bpr, lane, lead[r]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 30u) *reinterpret_cast<uint4*>(&s_iq3[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc;
                        gguf_iq3_s_unpack_from_smem(s_iq3[warp], s_grid, lead[r], blk_in_w, g, ql, qh, sc);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            dot = __dp4a(qh[0], x_hi.x, dot);
                            dot = __dp4a(qh[1], x_hi.y, dot);
                            dot = __dp4a(qh[2], x_hi.z, dot);
                            dot = __dp4a(qh[3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq3_s(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufIQ3S*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq3_s<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq3_s<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq3_s<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq3_s<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.4b Block-256 GGUF IQ4_XS (136B) DP4A Kernel (M = 1..16+, Coalesced 128-bit Staging, 0-ULP!)
 *      1 warp = 4 consecutive IQ4_XS blocks (4 x 8 = 32 sub-blocks of 32 elems = 1024 K/step)
 *      Uses pure-register PRMT+LOP3 `gguf_iq4nl_lut4` (ZERO LUT DRAM, ZERO spills, ZERO __half2!)
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ uint32_t gguf_iq4_xs_stage4_smem(
    const GgufIQ4XS* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf) /* 144 uint32s (576B, 16B aligned) private to this warp */
{
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + b0);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (always even) */
    const uint32_t  n_u4   = (lead_b + n_blks * 136u + 15u) >> 4u;  /* <= 35 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = ld_stream_u4(src4, lane);
    }
    if (lane + 32u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 32u) << 2u]) = ld_stream_u4(src4, lane + 32u);
    }
    __syncwarp();
    return lead_b;
}

static __device__ __forceinline__ void gguf_iq4_xs_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& sc)
{
    const uint32_t blk_off = lead_b + blk_in_w * 136u;
    const uint32_t wi = blk_off >> 2u;
    uint32_t h0, h1;
    if ((blk_off & 2u) == 0u) {
        h0 = s_buf[wi + 0u];
        h1 = s_buf[wi + 1u];
    } else {
        const uint32_t w0 = s_buf[wi + 0u];
        const uint32_t w1 = s_buf[wi + 1u];
        const uint32_t w2 = s_buf[wi + 2u];
        h0 = __byte_perm(w0, w1, 0x5432u);
        h1 = __byte_perm(w1, w2, 0x5432u);
    }
    const float    d     = fp16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
    const uint32_t sh    = h0 >> 16u;
    const uint32_t sc_lo = (h1 >> (g << 2u)) & 0x0Fu;
    const uint32_t sc_hi = (sh >> (g << 1u)) & 0x03u;
    sc = d * static_cast<float>(static_cast<int>(sc_lo | (sc_hi << 4u)) - 32);

    const uint4 qs4 = smem_read_u4_align2(s_buf, blk_off + 8u + (g << 4u));
    ql[0] = gguf_iq4nl_lut4(qs4.x & 0x0F0F0F0Fu);
    ql[1] = gguf_iq4nl_lut4(qs4.y & 0x0F0F0F0Fu);
    ql[2] = gguf_iq4nl_lut4(qs4.z & 0x0F0F0F0Fu);
    ql[3] = gguf_iq4nl_lut4(qs4.w & 0x0F0F0F0Fu);
    qh[0] = gguf_iq4nl_lut4((qs4.x >> 4u) & 0x0F0F0F0Fu);
    qh[1] = gguf_iq4nl_lut4((qs4.y >> 4u) & 0x0F0F0F0Fu);
    qh[2] = gguf_iq4nl_lut4((qs4.z >> 4u) & 0x0F0F0F0Fu);
    qh[3] = gguf_iq4nl_lut4((qs4.w >> 4u) & 0x0F0F0F0Fu);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq4_xs(
    const GgufIQ4XS* __restrict__ w,
    const int8_t*    __restrict__ x_q8,
    const float*     __restrict__ x_sc,
    float*           __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_iq4[8][144]; /* 4,608B warp-private 128-bit coalesced staging */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const GgufIQ4XS* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_iq4_xs_stage4_smem(wr[r], b0, bpr, lane, s_iq4[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float sc;
                        gguf_iq4_xs_unpack_from_smem(s_iq4[warp], lead, blk_in_w, g, ql, qh, sc);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float sc[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_iq4_xs_stage4_smem(wr[r], b0, bpr, lane, s_iq4[warp]);
                    if (b_ok) {
                        gguf_iq4_xs_unpack_from_smem(s_iq4[warp], lead, blk_in_w, g, ql[r], qh[r], sc[r]);
                    }
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                        const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                        const float xsc = sm.xsc[u][lane];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            int dot = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            dot = __dp4a(qh[r][0], x_hi.x, dot);
                            dot = __dp4a(qh[r][1], x_hi.y, dot);
                            dot = __dp4a(qh[r][2], x_hi.z, dot);
                            dot = __dp4a(qh[r][3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), sc[r] * xsc, acc[r][u]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq4_xs(
    const void* w,
    const int8_t* x_q8,
    const float* x_sc,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) {
        return cudaErrorInvalidValue;
    }
    const auto* wk = reinterpret_cast<const GgufIQ4XS*>(w);
    if (M == 1u) {
        return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq4_xs<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq4_xs<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq4_xs<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    } else {
        return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_iq4_xs<16, 2>, wk, x_q8, x_sc, y, M, N, K);
    }
}

/* ----------------------------------------------------------------------------
 * 2.5 Fused Gate + Up + SwiGLU/GeGLU + Direct SMEM Q8-g32 Output (Q4_K & Q6_K)
 *     32 output cols / CTA = 1 complete Q8-g32 group -> ZERO intermediate DRAM bounce!
 *     Shares x SMEM reads across Gate & Up in ONE u-loop -> 2x less SMEM traffic!
 *     Literal 0-ULP across M = 1..16+!
 * ---------------------------------------------------------------------------- */

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB <= 4 ? 2 : 1)) void k_gguf_dp4a_fused_gu_swiglu_q4_k(
    const GgufQ4K* __restrict__ wg,
    const GgufQ4K* __restrict__ wu,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,
    float*         __restrict__ act_f32,
    int8_t*        __restrict__ act_q8,
    float*         __restrict__ act_sc,
    float*         __restrict__ act_sum,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t act_kind, float clamp_limit)
{
    static_assert(RPW == 1 || RPW == 2 || RPW == 4, "RPW must divide 4");
    BE_PDL_ENTRY();
    constexpr uint32_t kSubC = 8u * static_cast<uint32_t>(RPW);
    constexpr uint32_t kSubs = 32u / kSubC;

    const uint32_t bn = blockIdx.x << 5u;
    const uint32_t m0 = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) float    s_act[MB][32];
    __shared__ __align__(16) uint32_t s_q4[8][152];

    if (bn < N && m0 < M) {
        const uint32_t tid      = threadIdx.x;
        const uint32_t warp     = tid >> 5u;
        const uint32_t lane     = tid & 31u;
        const uint32_t blk_in_w = lane >> 3u;
        const uint32_t s        = lane & 7u;
        const uint32_t grp      = s >> 1u;
        const uint32_t half     = s & 1u;
        const uint32_t bpr      = K >> 8u;
        const uint32_t n_g32    = K >> 5u;
        const uint32_t m_cnt    = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32    = reinterpret_cast<const int32_t*>(x_q8);

        for (uint32_t sub = 0u; sub < kSubs; ++sub) {
            const uint32_t row0 = bn + sub * kSubC + warp * static_cast<uint32_t>(RPW);
            const GgufQ4K* wgr[RPW];
            const GgufQ4K* wur[RPW];
            float ag[RPW][MB];
            float au[RPW][MB];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
                wgr[r] = wg + static_cast<size_t>(rr) * bpr;
                wur[r] = wu + static_cast<size_t>(rr) * bpr;
                #pragma unroll
                for (int u = 0; u < MB; ++u) { ag[r][u] = 0.0f; au[r][u] = 0.0f; }
            }

            if constexpr (MB == 1) {
                const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
                const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
                const float*   x_sum_m0 = x_sum + static_cast<size_t>(m0) * n_g32;
                for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                    const uint32_t b = b0 + blk_in_w;
                    const bool b_ok = (b < bpr);
                    int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                    float xsc_lo = 0.0f, xsc_hi = 0.0f, xsum_lo = 0.0f, xsum_hi = 0.0f;
                    if (b_ok) {
                        const uint32_t g32_lo = (b << 3u) + (grp << 1u);
                        const uint32_t g32_hi = g32_lo + 1u;
                        x_lo    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (half << 2u)));
                        x_hi    = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (half << 2u)));
                        xsc_lo  = __ldg(&x_sc_m0[g32_lo]);
                        xsc_hi  = __ldg(&x_sc_m0[g32_hi]);
                        xsum_lo = __ldg(&x_sum_m0[g32_lo]);
                        xsum_hi = __ldg(&x_sum_m0[g32_hi]);
                    }
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1, mn0, mn1;
                        uint32_t lead = gguf_q4_k_stage4_smem(wgr[r], b0, bpr, lane, s_q4[warp]);
                        if (b_ok) {
                            gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, ql, qh, sc0, sc1, mn0, mn1);
                            ag[r][0] = fmaf(static_cast<float>(gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)), sc0 * xsc_lo,
                                       fmaf(static_cast<float>(gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi)), sc1 * xsc_hi,
                                       fmaf(mn0, xsum_lo, fmaf(mn1, xsum_hi, ag[r][0]))));
                        }
                        __syncwarp();
                        lead = gguf_q4_k_stage4_smem(wur[r], b0, bpr, lane, s_q4[warp]);
                        if (b_ok) {
                            gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, ql, qh, sc0, sc1, mn0, mn1);
                            au[r][0] = fmaf(static_cast<float>(gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)), sc0 * xsc_lo,
                                       fmaf(static_cast<float>(gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi)), sc1 * xsc_hi,
                                       fmaf(mn0, xsum_lo, fmaf(mn1, xsum_hi, au[r][0]))));
                        }
                        __syncwarp();
                    }
                }
            } else {
                __shared__ __align__(16) GgufK45Smem<MB> sm;
                gguf_k45_zero_unused<MB>(sm, m_cnt, tid);
                const uint32_t pair_loc = (blk_in_w << 2u) + grp;
                const uint32_t g32_lo_l = pair_loc << 1u;
                const uint32_t g32_hi_l = g32_lo_l + 1u;
                const uint32_t h_off    = half << 2u;

                for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                    gguf_k45_load_smem<MB>(sm, x_i32, x_sc, x_sum, m0, m_cnt, n_g32, b0 << 3u, tid);
                    __syncthreads();
                    const uint32_t b = b0 + blk_in_w;
                    const bool b_ok = (b < bpr);
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        int32_t qlg[4], qhg[4], qlu[4], qhu[4];
                        float sc0g, sc1g, mn0g, mn1g, sc0u, sc1u, mn0u, mn1u;
                        uint32_t lead = gguf_q4_k_stage4_smem(wgr[r], b0, bpr, lane, s_q4[warp]);
                        if (b_ok) gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, qlg, qhg, sc0g, sc1g, mn0g, mn1g);
                        __syncwarp();
                        lead = gguf_q4_k_stage4_smem(wur[r], b0, bpr, lane, s_q4[warp]);
                        if (b_ok) gguf_q4_k_unpack_from_smem(s_q4[warp], lead, blk_in_w, s, grp, half, qlu, qhu, sc0u, sc1u, mn0u, mn1u);
                        __syncwarp();
                        if (b_ok) {
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][pair_loc][h_off]);
                                const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][pair_loc][h_off]);
                                const float xsc_lo  = sm.xsc[u][g32_lo_l];
                                const float xsc_hi  = sm.xsc[u][g32_hi_l];
                                const float xsum_lo = sm.xsum[u][g32_lo_l];
                                const float xsum_hi = sm.xsum[u][g32_hi_l];
                                ag[r][u] = fmaf(static_cast<float>(gguf_dp4a_4(qlg[0], qlg[1], qlg[2], qlg[3], x_lo)), sc0g * xsc_lo,
                                           fmaf(static_cast<float>(gguf_dp4a_4(qhg[0], qhg[1], qhg[2], qhg[3], x_hi)), sc1g * xsc_hi,
                                           fmaf(mn0g, xsum_lo, fmaf(mn1g, xsum_hi, ag[r][u]))));
                                au[r][u] = fmaf(static_cast<float>(gguf_dp4a_4(qlu[0], qlu[1], qlu[2], qlu[3], x_lo)), sc0u * xsc_lo,
                                           fmaf(static_cast<float>(gguf_dp4a_4(qhu[0], qhu[1], qhu[2], qhu[3], x_hi)), sc1u * xsc_hi,
                                           fmaf(mn0u, xsum_lo, fmaf(mn1u, xsum_hi, au[r][u]))));
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t out_col   = row0 + static_cast<uint32_t>(r);
                const uint32_t local_col = out_col - bn;
                const bool     col_ok    = (out_col < N);
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float gv = warp_sum_f32(ag[r][u]);
                        const float uv = warp_sum_f32(au[r][u]);
                        if (lane == 0u) {
                            const float av = col_ok ? eval_mlp_act(gv, uv, act_kind, clamp_limit) : 0.0f;
                            if (act_q8 != nullptr) {
                                s_act[u][local_col] = av;
                            } else if (col_ok && act_f32 != nullptr) {
                                act_f32[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_col] = av;
                            }
                        }
                    }
                }
            }
        }

        if (act_q8 != nullptr) {
            __syncthreads();
            const uint32_t out_g     = blockIdx.x;
            const uint32_t n_out_g32 = (N + 31u) >> 5u;
            int32_t* act_q8_i32      = reinterpret_cast<int32_t*>(act_q8);
            for (uint32_t u = warp; u < m_cnt; u += 8u) {
                const float v = s_act[u][lane];
                if (act_f32 != nullptr && bn + lane < N) {
                    act_f32[static_cast<size_t>(m0 + u) * N + bn + lane] = v;
                }
                const size_t dst_g = static_cast<size_t>(m0 + u) * n_out_g32 + out_g;
                gguf_warp_quant_g32_store(v, act_q8_i32 + dst_g * 8ULL, &act_sc[dst_g], &act_sum[dst_g], lane);
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_fused_gu_swiglu_q4_k(
    const void* wg,
    const void* wu,
    const int8_t* x_q8,
    const float* x_sc,
    const float* x_sum,
    float* act_f32,
    int8_t* act_q8,
    float* act_sc,
    float* act_sum,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t act_kind = 0u,
    float clamp_limit = 10.0f,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !wg || !wu || !x_q8 || !x_sc || !x_sum) {
        return cudaErrorInvalidValue;
    }
    if (!act_f32 && !act_q8) return cudaErrorInvalidValue;
    if (act_q8 && (!act_sc || !act_sum)) return cudaErrorInvalidValue;

    const auto* wgk = reinterpret_cast<const GgufQ4K*>(wg);
    const auto* wuk = reinterpret_cast<const GgufQ4K*>(wu);
    const uint32_t gx = (N + 31u) >> 5u;

    if (M == 1u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q4_k<1, 2>,
                             wgk, wuk, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q4_k<4, 2>,
                             wgk, wuk, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q4_k<8, 1>,
                             wgk, wuk, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else {
        return be_launch_pdl(stream, dim3(gx, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q4_k<16, 1>,
                             wgk, wuk, x_q8, x_sc, x_sum, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    }
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB <= 4 ? 2 : 1)) void k_gguf_dp4a_fused_gu_swiglu_q6_k(
    const GgufQ6K* __restrict__ wg,
    const GgufQ6K* __restrict__ wu,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ act_f32,
    int8_t*        __restrict__ act_q8,
    float*         __restrict__ act_sc,
    float*         __restrict__ act_sum,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t act_kind, float clamp_limit)
{
    static_assert(RPW == 1 || RPW == 2 || RPW == 4, "RPW must divide 4");
    BE_PDL_ENTRY();
    constexpr uint32_t kSubC = 8u * static_cast<uint32_t>(RPW);
    constexpr uint32_t kSubs = 32u / kSubC;

    const uint32_t bn = blockIdx.x << 5u;
    const uint32_t m0 = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) float    s_act[MB][32];
    __shared__ __align__(16) uint32_t s_q6[8][224];

    if (bn < N && m0 < M) {
        const uint32_t tid      = threadIdx.x;
        const uint32_t warp     = tid >> 5u;
        const uint32_t lane     = tid & 31u;
        const uint32_t blk_in_w = lane >> 3u;
        const uint32_t s        = lane & 7u;
        const uint32_t h        = s >> 2u;
        const uint32_t pair     = (s >> 1u) & 1u;
        const uint32_t is       = s & 1u;
        const uint32_t bpr      = K >> 8u;
        const uint32_t n_g32    = K >> 5u;
        const uint32_t m_cnt    = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32    = reinterpret_cast<const int32_t*>(x_q8);

        for (uint32_t sub = 0u; sub < kSubs; ++sub) {
            const uint32_t row0 = bn + sub * kSubC + warp * static_cast<uint32_t>(RPW);
            const GgufQ6K* wgr[RPW];
            const GgufQ6K* wur[RPW];
            float ag[RPW][MB];
            float au[RPW][MB];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
                wgr[r] = wg + static_cast<size_t>(rr) * bpr;
                wur[r] = wu + static_cast<size_t>(rr) * bpr;
                #pragma unroll
                for (int u = 0; u < MB; ++u) { ag[r][u] = 0.0f; au[r][u] = 0.0f; }
            }

            if constexpr (MB == 1) {
                const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
                const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
                for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                    const uint32_t b = b0 + blk_in_w;
                    const bool b_ok = (b < bpr);
                    int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                    float xsc_lo = 0.0f, xsc_hi = 0.0f;
                    if (b_ok) {
                        const uint32_t g32_lo = (b << 3u) + (h << 2u) + pair;
                        const uint32_t g32_hi = g32_lo + 2u;
                        x_lo   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_lo) * 8ULL + (is << 2u)));
                        x_hi   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32_hi) * 8ULL + (is << 2u)));
                        xsc_lo = __ldg(&x_sc_m0[g32_lo]);
                        xsc_hi = __ldg(&x_sc_m0[g32_hi]);
                    }
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        int32_t ql[4], qh[4];
                        float sc0, sc1;
                        uint32_t lead = gguf_q6_k_stage4_smem(wgr[r], b0, bpr, lane, s_q6[warp]);
                        if (b_ok) {
                            gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, ql, qh, sc0, sc1);
                            ag[r][0] = fmaf(static_cast<float>(gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)), sc0 * xsc_lo,
                                       fmaf(static_cast<float>(gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi)), sc1 * xsc_hi, ag[r][0]));
                        }
                        __syncwarp();
                        lead = gguf_q6_k_stage4_smem(wur[r], b0, bpr, lane, s_q6[warp]);
                        if (b_ok) {
                            gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, ql, qh, sc0, sc1);
                            au[r][0] = fmaf(static_cast<float>(gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo)), sc0 * xsc_lo,
                                       fmaf(static_cast<float>(gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi)), sc1 * xsc_hi, au[r][0]));
                        }
                        __syncwarp();
                    }
                }
            } else {
                __shared__ __align__(16) GgufK6Smem<MB> sm;
                gguf_k6_zero_unused<MB>(sm, m_cnt, tid);
                const uint32_t slot     = (blk_in_w << 2u) + (h << 1u) + pair;
                const uint32_t g32_lo_l = (blk_in_w << 3u) + (h << 2u) + pair;
                const uint32_t g32_hi_l = g32_lo_l + 2u;
                const uint32_t is_off   = is << 2u;

                for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                    gguf_k6_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                    __syncthreads();
                    const uint32_t b = b0 + blk_in_w;
                    const bool b_ok = (b < bpr);
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        int32_t qlg[4], qhg[4], qlu[4], qhu[4];
                        float sc0g, sc1g, sc0u, sc1u;
                        uint32_t lead = gguf_q6_k_stage4_smem(wgr[r], b0, bpr, lane, s_q6[warp]);
                        if (b_ok) gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, qlg, qhg, sc0g, sc1g);
                        __syncwarp();
                        lead = gguf_q6_k_stage4_smem(wur[r], b0, bpr, lane, s_q6[warp]);
                        if (b_ok) gguf_q6_k_unpack_from_smem(s_q6[warp], lead + blk_in_w * 210u, s, h, pair, is, qlu, qhu, sc0u, sc1u);
                        __syncwarp();
                        if (b_ok) {
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const int4 x_lo = *reinterpret_cast<const int4*>(&sm.xq_a[u][slot][is_off]);
                                const int4 x_hi = *reinterpret_cast<const int4*>(&sm.xq_b[u][slot][is_off]);
                                const float xsc_lo = sm.xsc[u][g32_lo_l];
                                const float xsc_hi = sm.xsc[u][g32_hi_l];
                                ag[r][u] = fmaf(static_cast<float>(gguf_dp4a_4(qlg[0], qlg[1], qlg[2], qlg[3], x_lo)), sc0g * xsc_lo,
                                           fmaf(static_cast<float>(gguf_dp4a_4(qhg[0], qhg[1], qhg[2], qhg[3], x_hi)), sc1g * xsc_hi, ag[r][u]));
                                au[r][u] = fmaf(static_cast<float>(gguf_dp4a_4(qlu[0], qlu[1], qlu[2], qlu[3], x_lo)), sc0u * xsc_lo,
                                           fmaf(static_cast<float>(gguf_dp4a_4(qhu[0], qhu[1], qhu[2], qhu[3], x_hi)), sc1u * xsc_hi, au[r][u]));
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t out_col   = row0 + static_cast<uint32_t>(r);
                const uint32_t local_col = out_col - bn;
                const bool     col_ok    = (out_col < N);
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float gv = warp_sum_f32(ag[r][u]);
                        const float uv = warp_sum_f32(au[r][u]);
                        if (lane == 0u) {
                            const float av = col_ok ? eval_mlp_act(gv, uv, act_kind, clamp_limit) : 0.0f;
                            if (act_q8 != nullptr) {
                                s_act[u][local_col] = av;
                            } else if (col_ok && act_f32 != nullptr) {
                                act_f32[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_col] = av;
                            }
                        }
                    }
                }
            }
        }

        if (act_q8 != nullptr) {
            __syncthreads();
            const uint32_t out_g     = blockIdx.x;
            const uint32_t n_out_g32 = (N + 31u) >> 5u;
            int32_t* act_q8_i32      = reinterpret_cast<int32_t*>(act_q8);
            for (uint32_t u = warp; u < m_cnt; u += 8u) {
                const float v = s_act[u][lane];
                if (act_f32 != nullptr && bn + lane < N) {
                    act_f32[static_cast<size_t>(m0 + u) * N + bn + lane] = v;
                }
                const size_t dst_g = static_cast<size_t>(m0 + u) * n_out_g32 + out_g;
                gguf_warp_quant_g32_store(v, act_q8_i32 + dst_g * 8ULL, &act_sc[dst_g], &act_sum[dst_g], lane);
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_fused_gu_swiglu_q6_k(
    const void* wg,
    const void* wu,
    const int8_t* x_q8,
    const float* x_sc,
    float* act_f32,
    int8_t* act_q8,
    float* act_sc,
    float* act_sum,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t act_kind = 0u,
    float clamp_limit = 10.0f,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !wg || !wu || !x_q8 || !x_sc) {
        return cudaErrorInvalidValue;
    }
    if (!act_f32 && !act_q8) return cudaErrorInvalidValue;
    if (act_q8 && (!act_sc || !act_sum)) return cudaErrorInvalidValue;

    const auto* wgk = reinterpret_cast<const GgufQ6K*>(wg);
    const auto* wuk = reinterpret_cast<const GgufQ6K*>(wu);
    const uint32_t gx = (N + 31u) >> 5u;

    if (M == 1u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q6_k<1, 2>,
                             wgk, wuk, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else if (M <= 4u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q6_k<4, 2>,
                             wgk, wuk, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else if (M <= 8u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q6_k<8, 1>,
                             wgk, wuk, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    } else {
        return be_launch_pdl(stream, dim3(gx, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                             k_gguf_dp4a_fused_gu_swiglu_q6_k<16, 1>,
                             wgk, wuk, x_q8, x_sc, act_f32, act_q8, act_sc, act_sum,
                             M, N, K, act_kind, clamp_limit);
    }
}

/* ----------------------------------------------------------------------------
 * 2.6 Remaining Ultra-Low-Bit & High-Precision Block-256 GGUF DP4A Codecs:
 *     Q8_K (292B), IQ3_XXS (98B), IQ2_XXS (66B), IQ2_XS (74B), IQ2_S (82B),
 *     IQ1_S (50B), IQ1_M (56B)
 *     - 100% coalesced LDG.128.NA + L2::256B warp staging, +2B-unaligned safe
 *     - Literal 0-ULP Law-7 across M=1..16+, strict PDL, 0 spills across all 4 arches!
 * ---------------------------------------------------------------------------- */

static __device__ __forceinline__ uint32_t gguf_ksigns_iq2(uint32_t v7) {
    return v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7u);
}

static __device__ __forceinline__ void gguf_iq1s_unpack16(uint16_t p, int32_t& q_lo, int32_t& q_hi) {
    const uint32_t p32 = static_cast<uint32_t>(p);
    const uint32_t pl  = ((p32 & 0x000Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t nl  = (((p32 >> 4u) & 0x000Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t ph  = (((p32 >> 8u) & 0x000Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t nh  = (((p32 >> 12u) & 0x000Fu) * 0x00204081u) & 0x01010101u;
    q_lo = static_cast<int32_t>(pl | (nl * 0xFFu));
    q_hi = static_cast<int32_t>(ph | (nh * 0xFFu));
}

[[maybe_unused]] static __device__ __constant__ uint32_t kGgufIq3xxsGrid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

[[maybe_unused]] static __device__ __constant__ uint64_t kGgufIq2xxsGrid[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL, 0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL, 0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL, 0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL, 0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL, 0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL, 0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL, 0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL, 0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL, 0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL, 0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL,
};

[[maybe_unused]] static __device__ __constant__ uint64_t kGgufIq2xsGrid[512] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192bULL,
    0x0808080808192b19ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192bULL,
    0x0808080819082b19ULL, 0x0808080819190808ULL, 0x080808081919082bULL, 0x0808080819191919ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x080808082b080808ULL,
    0x080808082b08082bULL, 0x080808082b081919ULL, 0x080808082b082b08ULL, 0x080808082b190819ULL,
    0x080808082b191908ULL, 0x080808082b192b19ULL, 0x080808082b2b0808ULL, 0x0808081908080819ULL,
    0x0808081908081908ULL, 0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL,
    0x080808190819082bULL, 0x0808081908191919ULL, 0x0808081908192b08ULL, 0x0808081908192b2bULL,
    0x08080819082b0819ULL, 0x08080819082b1908ULL, 0x0808081919080808ULL, 0x080808191908082bULL,
    0x0808081919081919ULL, 0x0808081919082b08ULL, 0x0808081919190819ULL, 0x0808081919191908ULL,
    0x08080819192b0808ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL, 0x080808192b081908ULL,
    0x080808192b190808ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b08081919ULL,
    0x0808082b08082b08ULL, 0x0808082b08190819ULL, 0x0808082b08191908ULL, 0x0808082b082b0808ULL,
    0x0808082b19080819ULL, 0x0808082b19081908ULL, 0x0808082b19190808ULL, 0x0808082b19191919ULL,
    0x0808082b2b080808ULL, 0x0808082b2b082b2bULL, 0x0808190808080819ULL, 0x0808190808081908ULL,
    0x080819080808192bULL, 0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL,
    0x0808190808191919ULL, 0x0808190808192b08ULL, 0x08081908082b0819ULL, 0x08081908082b1908ULL,
    0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL, 0x0808190819082b08ULL,
    0x0808190819190819ULL, 0x0808190819191908ULL, 0x080819081919192bULL, 0x08081908192b0808ULL,
    0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL, 0x0808191908080808ULL,
    0x080819190808082bULL, 0x0808191908081919ULL, 0x0808191908082b08ULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x08081919082b0808ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x0808191919190808ULL, 0x08081919192b0819ULL, 0x080819192b080808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b08190808ULL, 0x0808192b082b192bULL, 0x0808192b19080808ULL,
    0x0808192b1908082bULL, 0x0808192b2b081908ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808082b2bULL, 0x08082b0808190819ULL,
    0x08082b0808191908ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b0819192b08ULL, 0x08082b082b080808ULL,
    0x08082b082b2b0808ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL, 0x08082b1908081908ULL,
    0x08082b1908190808ULL, 0x08082b1919080808ULL, 0x08082b192b080819ULL, 0x08082b192b082b19ULL,
    0x08082b2b08080808ULL, 0x08082b2b082b0808ULL, 0x08082b2b082b2b08ULL, 0x08082b2b2b19192bULL,
    0x08082b2b2b2b0808ULL, 0x0819080808080819ULL, 0x0819080808081908ULL, 0x081908080808192bULL,
    0x0819080808082b19ULL, 0x0819080808190808ULL, 0x081908080819082bULL, 0x0819080808191919ULL,
    0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL, 0x0819080819080808ULL,
    0x081908081908082bULL, 0x0819080819081919ULL, 0x0819080819082b08ULL, 0x0819080819190819ULL,
    0x0819080819191908ULL, 0x08190808192b0808ULL, 0x08190808192b2b2bULL, 0x081908082b080819ULL,
    0x081908082b081908ULL, 0x081908082b190808ULL, 0x0819081908080808ULL, 0x081908190808082bULL,
    0x0819081908081919ULL, 0x0819081908082b08ULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x08190819082b0808ULL, 0x0819081919080819ULL, 0x0819081919081908ULL, 0x0819081919190808ULL,
    0x081908192b080808ULL, 0x081908192b191908ULL, 0x081908192b19192bULL, 0x0819082b08080819ULL,
    0x0819082b08081908ULL, 0x0819082b0808192bULL, 0x0819082b08190808ULL, 0x0819082b19080808ULL,
    0x0819082b192b0808ULL, 0x0819190808080808ULL, 0x081919080808082bULL, 0x0819190808081919ULL,
    0x0819190808082b08ULL, 0x0819190808190819ULL, 0x0819190808191908ULL, 0x08191908082b0808ULL,
    0x0819190819080819ULL, 0x0819190819081908ULL, 0x0819190819082b19ULL, 0x0819190819190808ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x0819191908080819ULL, 0x0819191908081908ULL,
    0x0819191908190808ULL, 0x0819191919080808ULL, 0x0819192b08080808ULL, 0x0819192b08191908ULL,
    0x0819192b19082b19ULL, 0x08192b0808080819ULL, 0x08192b0808081908ULL, 0x08192b0808190808ULL,
    0x08192b080819082bULL, 0x08192b0819080808ULL, 0x08192b0819191908ULL, 0x08192b082b08192bULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b19192b192bULL, 0x08192b2b19190819ULL,
    0x08192b2b2b2b2b19ULL, 0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL,
    0x082b080808082b08ULL, 0x082b080808082b2bULL, 0x082b080808190819ULL, 0x082b080808191908ULL,
    0x082b0808082b0808ULL, 0x082b080819080819ULL, 0x082b080819081908ULL, 0x082b080819190808ULL,
    0x082b08082b080808ULL, 0x082b08082b2b0808ULL, 0x082b081908080819ULL, 0x082b081908081908ULL,
    0x082b081908190808ULL, 0x082b081919080808ULL, 0x082b081919082b08ULL, 0x082b0819192b1919ULL,
    0x082b082b08080808ULL, 0x082b082b082b082bULL, 0x082b082b2b080808ULL, 0x082b082b2b2b2b08ULL,
    0x082b190808080819ULL, 0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b1908082b2b19ULL,
    0x082b190819080808ULL, 0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b19191919082bULL,
    0x082b19192b192b19ULL, 0x082b192b08080819ULL, 0x082b192b08192b2bULL, 0x082b192b2b2b192bULL,
    0x082b2b0808080808ULL, 0x082b2b0808082b08ULL, 0x082b2b0808082b2bULL, 0x082b2b08082b0808ULL,
    0x082b2b0819191919ULL, 0x082b2b082b082b08ULL, 0x082b2b082b2b082bULL, 0x082b2b19192b2b08ULL,
    0x082b2b192b190808ULL, 0x082b2b2b08082b08ULL, 0x082b2b2b082b0808ULL, 0x082b2b2b2b08082bULL,
    0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL, 0x1908080808081908ULL,
    0x190808080808192bULL, 0x1908080808082b19ULL, 0x1908080808190808ULL, 0x190808080819082bULL,
    0x1908080808191919ULL, 0x1908080808192b08ULL, 0x19080808082b0819ULL, 0x19080808082b1908ULL,
    0x1908080819080808ULL, 0x190808081908082bULL, 0x1908080819081919ULL, 0x1908080819082b08ULL,
    0x1908080819082b2bULL, 0x1908080819190819ULL, 0x1908080819191908ULL, 0x19080808192b0808ULL,
    0x19080808192b1919ULL, 0x190808082b080819ULL, 0x190808082b081908ULL, 0x190808082b190808ULL,
    0x1908081908080808ULL, 0x190808190808082bULL, 0x1908081908081919ULL, 0x1908081908082b08ULL,
    0x1908081908190819ULL, 0x1908081908191908ULL, 0x19080819082b0808ULL, 0x1908081919080819ULL,
    0x1908081919081908ULL, 0x1908081919190808ULL, 0x190808192b080808ULL, 0x190808192b081919ULL,
    0x190808192b2b082bULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL, 0x1908082b08190808ULL,
    0x1908082b0819082bULL, 0x1908082b082b2b19ULL, 0x1908082b19080808ULL, 0x1908190808080808ULL,
    0x190819080808082bULL, 0x1908190808081919ULL, 0x1908190808082b08ULL, 0x1908190808190819ULL,
    0x1908190808191908ULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL, 0x1908190819080819ULL,
    0x1908190819081908ULL, 0x1908190819190808ULL, 0x190819082b080808ULL, 0x190819082b191908ULL,
    0x1908191908080819ULL, 0x1908191908081908ULL, 0x1908191908190808ULL, 0x19081919082b1908ULL,
    0x1908191919080808ULL, 0x190819192b192b2bULL, 0x1908192b08080808ULL, 0x1908192b08082b2bULL,
    0x1908192b19081908ULL, 0x1908192b19190808ULL, 0x19082b0808080819ULL, 0x19082b0808081908ULL,
    0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL, 0x19082b0819191908ULL,
    0x19082b08192b082bULL, 0x19082b1908080808ULL, 0x19082b1908190819ULL, 0x19082b1919081908ULL,
    0x19082b1919190808ULL, 0x19082b19192b2b19ULL, 0x19082b2b08081908ULL, 0x1919080808080808ULL,
    0x191908080808082bULL, 0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL,
    0x1919080808191908ULL, 0x19190808082b0808ULL, 0x19190808082b2b08ULL, 0x1919080819080819ULL,
    0x1919080819081908ULL, 0x1919080819190808ULL, 0x191908082b080808ULL, 0x1919081908080819ULL,
    0x1919081908081908ULL, 0x1919081908190808ULL, 0x1919081908191919ULL, 0x1919081919080808ULL,
    0x191908191908082bULL, 0x1919082b08080808ULL, 0x1919082b19081908ULL, 0x1919082b2b2b2b2bULL,
    0x1919190808080819ULL, 0x1919190808081908ULL, 0x1919190808190808ULL, 0x19191908082b0819ULL,
    0x1919190819080808ULL, 0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b2b0819ULL,
    0x1919191908080808ULL, 0x1919191908082b08ULL, 0x191919192b080808ULL, 0x191919192b082b08ULL,
    0x1919192b082b0819ULL, 0x1919192b192b2b08ULL, 0x1919192b2b2b0819ULL, 0x19192b0808080808ULL,
    0x19192b0808191908ULL, 0x19192b0819080819ULL, 0x19192b0819190808ULL, 0x19192b082b192b19ULL,
    0x19192b1908192b2bULL, 0x19192b1919080808ULL, 0x19192b191908082bULL, 0x19192b2b2b081919ULL,
    0x192b080808080819ULL, 0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL,
    0x192b080819191908ULL, 0x192b0808192b082bULL, 0x192b08082b08192bULL, 0x192b08082b2b2b19ULL,
    0x192b081908080808ULL, 0x192b082b082b1908ULL, 0x192b082b19082b2bULL, 0x192b082b2b19082bULL,
    0x192b190808080808ULL, 0x192b19080819192bULL, 0x192b191908190808ULL, 0x192b191919080808ULL,
    0x192b191919081919ULL, 0x192b19192b2b1908ULL, 0x192b2b0808080819ULL, 0x192b2b08192b2b2bULL,
    0x192b2b19082b1919ULL, 0x192b2b2b0808192bULL, 0x192b2b2b19191908ULL, 0x192b2b2b192b082bULL,
    0x2b08080808080808ULL, 0x2b0808080808082bULL, 0x2b08080808081919ULL, 0x2b08080808082b08ULL,
    0x2b08080808190819ULL, 0x2b08080808191908ULL, 0x2b080808082b0808ULL, 0x2b080808082b2b2bULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL, 0x2b0808082b080808ULL,
    0x2b0808082b08082bULL, 0x2b0808082b2b2b08ULL, 0x2b0808082b2b2b2bULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b0808190808192bULL, 0x2b08081908190808ULL, 0x2b08081919080808ULL,
    0x2b08081919190819ULL, 0x2b08081919192b19ULL, 0x2b08082b08080808ULL, 0x2b08082b082b0808ULL,
    0x2b08082b2b080808ULL, 0x2b08082b2b08082bULL, 0x2b08082b2b2b0808ULL, 0x2b08082b2b2b2b08ULL,
    0x2b08190808080819ULL, 0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190819080808ULL, 0x2b081908192b0808ULL, 0x2b0819082b082b19ULL,
    0x2b08191908080808ULL, 0x2b08191919081908ULL, 0x2b0819192b2b1919ULL, 0x2b08192b08192b08ULL,
    0x2b08192b192b2b2bULL, 0x2b082b0808080808ULL, 0x2b082b0808082b08ULL, 0x2b082b08082b1919ULL,
    0x2b082b0819192b2bULL, 0x2b082b082b080808ULL, 0x2b082b082b08082bULL, 0x2b082b082b2b2b08ULL,
    0x2b082b190808192bULL, 0x2b082b2b082b082bULL, 0x2b082b2b2b080808ULL, 0x2b082b2b2b082b08ULL,
    0x2b082b2b2b19192bULL, 0x2b082b2b2b2b2b08ULL, 0x2b19080808080819ULL, 0x2b19080808081908ULL,
    0x2b19080808190808ULL, 0x2b19080819080808ULL, 0x2b1908081919192bULL, 0x2b1908082b081908ULL,
    0x2b19081908080808ULL, 0x2b190819082b082bULL, 0x2b190819192b1908ULL, 0x2b19082b1919192bULL,
    0x2b19082b2b082b19ULL, 0x2b19190808080808ULL, 0x2b19190808081919ULL, 0x2b19190819081908ULL,
    0x2b19190819190808ULL, 0x2b19190819192b08ULL, 0x2b191919082b2b19ULL, 0x2b1919192b190808ULL,
    0x2b1919192b19082bULL, 0x2b19192b19080819ULL, 0x2b192b0819190819ULL, 0x2b192b082b2b192bULL,
    0x2b192b1919082b19ULL, 0x2b192b2b08191919ULL, 0x2b192b2b192b0808ULL, 0x2b2b080808080808ULL,
    0x2b2b08080808082bULL, 0x2b2b080808082b08ULL, 0x2b2b080808082b2bULL, 0x2b2b0808082b0808ULL,
    0x2b2b0808082b2b2bULL, 0x2b2b08082b2b0808ULL, 0x2b2b081919190819ULL, 0x2b2b081919192b19ULL,
    0x2b2b08192b2b192bULL, 0x2b2b082b08080808ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b08ULL,
    0x2b2b082b082b2b2bULL, 0x2b2b082b2b080808ULL, 0x2b2b082b2b2b0808ULL, 0x2b2b190819080808ULL,
    0x2b2b19082b191919ULL, 0x2b2b192b192b1919ULL, 0x2b2b192b2b192b08ULL, 0x2b2b2b0808082b2bULL,
    0x2b2b2b08082b0808ULL, 0x2b2b2b08082b082bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b0808ULL,
    0x2b2b2b082b2b2b08ULL, 0x2b2b2b1908081908ULL, 0x2b2b2b192b081908ULL, 0x2b2b2b192b08192bULL,
    0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b082b2b2bULL, 0x2b2b2b2b2b190819ULL, 0x2b2b2b2b2b2b2b2bULL,
};

[[maybe_unused]] static __device__ __constant__ uint64_t kGgufIq2sGrid[1024] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192bULL,
    0x0808080808192b19ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192bULL,
    0x0808080819082b19ULL, 0x0808080819190808ULL, 0x080808081919082bULL, 0x0808080819191919ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x08080808192b192bULL,
    0x08080808192b2b19ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b081919ULL,
    0x080808082b082b08ULL, 0x080808082b190819ULL, 0x080808082b191908ULL, 0x080808082b2b0808ULL,
    0x080808082b2b1919ULL, 0x080808082b2b2b2bULL, 0x0808081908080819ULL, 0x0808081908081908ULL,
    0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL, 0x080808190819082bULL,
    0x0808081908191919ULL, 0x0808081908192b08ULL, 0x08080819082b0819ULL, 0x08080819082b1908ULL,
    0x0808081919080808ULL, 0x080808191908082bULL, 0x0808081919081919ULL, 0x0808081919082b08ULL,
    0x0808081919190819ULL, 0x0808081919191908ULL, 0x080808191919192bULL, 0x0808081919192b19ULL,
    0x08080819192b0808ULL, 0x08080819192b1919ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL,
    0x080808192b081908ULL, 0x080808192b190808ULL, 0x080808192b19082bULL, 0x080808192b191919ULL,
    0x080808192b2b0819ULL, 0x080808192b2b1908ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL,
    0x0808082b08081919ULL, 0x0808082b08082b08ULL, 0x0808082b08190819ULL, 0x0808082b08191908ULL,
    0x0808082b082b0808ULL, 0x0808082b082b2b2bULL, 0x0808082b19080819ULL, 0x0808082b19081908ULL,
    0x0808082b1908192bULL, 0x0808082b19082b19ULL, 0x0808082b19190808ULL, 0x0808082b19191919ULL,
    0x0808082b2b080808ULL, 0x0808082b2b081919ULL, 0x0808082b2b082b2bULL, 0x0808082b2b191908ULL,
    0x0808082b2b2b082bULL, 0x0808190808080819ULL, 0x0808190808081908ULL, 0x080819080808192bULL,
    0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL, 0x0808190808191919ULL,
    0x0808190808192b08ULL, 0x08081908082b0819ULL, 0x08081908082b1908ULL, 0x08081908082b192bULL,
    0x08081908082b2b19ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL,
    0x0808190819082b08ULL, 0x0808190819082b2bULL, 0x0808190819190819ULL, 0x0808190819191908ULL,
    0x080819081919192bULL, 0x0808190819192b19ULL, 0x08081908192b0808ULL, 0x08081908192b082bULL,
    0x08081908192b1919ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b08192bULL,
    0x080819082b082b19ULL, 0x080819082b190808ULL, 0x080819082b191919ULL, 0x080819082b192b08ULL,
    0x080819082b2b0819ULL, 0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL,
    0x0808191908081919ULL, 0x0808191908082b08ULL, 0x0808191908082b2bULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x080819190819192bULL, 0x0808191908192b19ULL, 0x08081919082b0808ULL,
    0x08081919082b1919ULL, 0x08081919082b2b08ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x080819191908192bULL, 0x0808191919082b19ULL, 0x0808191919190808ULL, 0x080819191919082bULL,
    0x0808191919191919ULL, 0x0808191919192b08ULL, 0x08081919192b0819ULL, 0x08081919192b1908ULL,
    0x080819192b080808ULL, 0x080819192b08082bULL, 0x080819192b081919ULL, 0x080819192b082b08ULL,
    0x080819192b190819ULL, 0x080819192b191908ULL, 0x080819192b2b0808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b0808192bULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL,
    0x0808192b08191919ULL, 0x0808192b19080808ULL, 0x0808192b19081919ULL, 0x0808192b19082b08ULL,
    0x0808192b19190819ULL, 0x0808192b19191908ULL, 0x0808192b192b0808ULL, 0x0808192b2b080819ULL,
    0x0808192b2b081908ULL, 0x0808192b2b190808ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808190819ULL, 0x08082b0808191908ULL,
    0x08082b080819192bULL, 0x08082b0808192b19ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL,
    0x08082b08082b2b2bULL, 0x08082b0819080819ULL, 0x08082b0819081908ULL, 0x08082b081908192bULL,
    0x08082b0819082b19ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b0819191919ULL,
    0x08082b0819192b08ULL, 0x08082b08192b0819ULL, 0x08082b08192b1908ULL, 0x08082b082b080808ULL,
    0x08082b082b081919ULL, 0x08082b082b191908ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL,
    0x08082b1908081908ULL, 0x08082b1908190808ULL, 0x08082b190819082bULL, 0x08082b1908191919ULL,
    0x08082b1908192b08ULL, 0x08082b19082b0819ULL, 0x08082b1919080808ULL, 0x08082b1919081919ULL,
    0x08082b1919082b08ULL, 0x08082b1919190819ULL, 0x08082b1919191908ULL, 0x08082b19192b0808ULL,
    0x08082b192b080819ULL, 0x08082b192b190808ULL, 0x08082b2b08080808ULL, 0x08082b2b08190819ULL,
    0x08082b2b08191908ULL, 0x08082b2b082b082bULL, 0x08082b2b082b2b08ULL, 0x08082b2b082b2b2bULL,
    0x08082b2b19190808ULL, 0x08082b2b2b192b19ULL, 0x0819080808080819ULL, 0x0819080808081908ULL,
    0x081908080808192bULL, 0x0819080808082b19ULL, 0x0819080808190808ULL, 0x081908080819082bULL,
    0x0819080808191919ULL, 0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL,
    0x08190808082b192bULL, 0x0819080819080808ULL, 0x081908081908082bULL, 0x0819080819081919ULL,
    0x0819080819082b08ULL, 0x0819080819190819ULL, 0x0819080819191908ULL, 0x081908081919192bULL,
    0x0819080819192b19ULL, 0x08190808192b0808ULL, 0x08190808192b082bULL, 0x08190808192b1919ULL,
    0x08190808192b2b08ULL, 0x081908082b080819ULL, 0x081908082b081908ULL, 0x081908082b08192bULL,
    0x081908082b190808ULL, 0x081908082b191919ULL, 0x081908082b192b08ULL, 0x081908082b2b0819ULL,
    0x081908082b2b1908ULL, 0x0819081908080808ULL, 0x081908190808082bULL, 0x0819081908081919ULL,
    0x0819081908082b08ULL, 0x0819081908082b2bULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x081908190819192bULL, 0x0819081908192b19ULL, 0x08190819082b0808ULL, 0x08190819082b082bULL,
    0x08190819082b1919ULL, 0x08190819082b2b08ULL, 0x0819081919080819ULL, 0x0819081919081908ULL,
    0x081908191908192bULL, 0x0819081919082b19ULL, 0x0819081919190808ULL, 0x081908191919082bULL,
    0x0819081919191919ULL, 0x0819081919192b08ULL, 0x08190819192b0819ULL, 0x08190819192b1908ULL,
    0x081908192b080808ULL, 0x081908192b08082bULL, 0x081908192b081919ULL, 0x081908192b082b08ULL,
    0x081908192b190819ULL, 0x081908192b191908ULL, 0x0819082b08080819ULL, 0x0819082b08081908ULL,
    0x0819082b08082b19ULL, 0x0819082b08190808ULL, 0x0819082b08191919ULL, 0x0819082b082b0819ULL,
    0x0819082b082b1908ULL, 0x0819082b19080808ULL, 0x0819082b19081919ULL, 0x0819082b19190819ULL,
    0x0819082b19191908ULL, 0x0819082b2b080819ULL, 0x0819082b2b081908ULL, 0x0819082b2b190808ULL,
    0x0819190808080808ULL, 0x081919080808082bULL, 0x0819190808081919ULL, 0x0819190808082b08ULL,
    0x0819190808190819ULL, 0x0819190808191908ULL, 0x081919080819192bULL, 0x0819190808192b19ULL,
    0x08191908082b0808ULL, 0x08191908082b1919ULL, 0x08191908082b2b08ULL, 0x0819190819080819ULL,
    0x0819190819081908ULL, 0x081919081908192bULL, 0x0819190819082b19ULL, 0x0819190819190808ULL,
    0x081919081919082bULL, 0x0819190819191919ULL, 0x0819190819192b08ULL, 0x08191908192b0819ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x081919082b08082bULL, 0x081919082b081919ULL,
    0x081919082b082b08ULL, 0x081919082b190819ULL, 0x081919082b191908ULL, 0x081919082b2b0808ULL,
    0x0819191908080819ULL, 0x0819191908081908ULL, 0x081919190808192bULL, 0x0819191908082b19ULL,
    0x0819191908190808ULL, 0x081919190819082bULL, 0x0819191908191919ULL, 0x0819191908192b08ULL,
    0x08191919082b0819ULL, 0x08191919082b1908ULL, 0x0819191919080808ULL, 0x081919191908082bULL,
    0x0819191919081919ULL, 0x0819191919082b08ULL, 0x0819191919190819ULL, 0x0819191919191908ULL,
    0x08191919192b0808ULL, 0x081919192b080819ULL, 0x081919192b081908ULL, 0x081919192b190808ULL,
    0x0819192b08080808ULL, 0x0819192b08081919ULL, 0x0819192b08082b08ULL, 0x0819192b08190819ULL,
    0x0819192b08191908ULL, 0x0819192b082b0808ULL, 0x0819192b19080819ULL, 0x0819192b19081908ULL,
    0x0819192b19190808ULL, 0x0819192b2b080808ULL, 0x0819192b2b2b2b2bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b080808192bULL, 0x08192b0808082b19ULL, 0x08192b0808190808ULL,
    0x08192b0808191919ULL, 0x08192b0808192b08ULL, 0x08192b08082b0819ULL, 0x08192b0819080808ULL,
    0x08192b081908082bULL, 0x08192b0819081919ULL, 0x08192b0819082b08ULL, 0x08192b0819190819ULL,
    0x08192b0819191908ULL, 0x08192b08192b0808ULL, 0x08192b082b080819ULL, 0x08192b082b081908ULL,
    0x08192b1908080808ULL, 0x08192b190808082bULL, 0x08192b1908081919ULL, 0x08192b1908082b08ULL,
    0x08192b1908190819ULL, 0x08192b1908191908ULL, 0x08192b19082b0808ULL, 0x08192b1919080819ULL,
    0x08192b1919081908ULL, 0x08192b1919190808ULL, 0x08192b19192b2b19ULL, 0x08192b192b2b082bULL,
    0x08192b2b08081908ULL, 0x08192b2b08190808ULL, 0x08192b2b19080808ULL, 0x08192b2b1919192bULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL, 0x082b080808082b08ULL,
    0x082b080808190819ULL, 0x082b080808191908ULL, 0x082b08080819192bULL, 0x082b080808192b19ULL,
    0x082b0808082b0808ULL, 0x082b0808082b1919ULL, 0x082b0808082b2b2bULL, 0x082b080819080819ULL,
    0x082b080819081908ULL, 0x082b080819190808ULL, 0x082b08081919082bULL, 0x082b080819191919ULL,
    0x082b0808192b1908ULL, 0x082b08082b080808ULL, 0x082b08082b082b2bULL, 0x082b08082b191908ULL,
    0x082b08082b2b2b2bULL, 0x082b081908080819ULL, 0x082b081908081908ULL, 0x082b081908190808ULL,
    0x082b08190819082bULL, 0x082b081908191919ULL, 0x082b0819082b0819ULL, 0x082b081919080808ULL,
    0x082b08191908082bULL, 0x082b081919081919ULL, 0x082b081919190819ULL, 0x082b081919191908ULL,
    0x082b0819192b0808ULL, 0x082b08192b080819ULL, 0x082b08192b081908ULL, 0x082b08192b190808ULL,
    0x082b082b08080808ULL, 0x082b082b08082b2bULL, 0x082b082b082b082bULL, 0x082b082b082b2b08ULL,
    0x082b082b082b2b2bULL, 0x082b082b19081908ULL, 0x082b082b19190808ULL, 0x082b082b2b082b08ULL,
    0x082b082b2b082b2bULL, 0x082b082b2b2b2b08ULL, 0x082b190808080819ULL, 0x082b190808081908ULL,
    0x082b19080808192bULL, 0x082b190808082b19ULL, 0x082b190808190808ULL, 0x082b190808191919ULL,
    0x082b190808192b08ULL, 0x082b1908082b0819ULL, 0x082b1908082b1908ULL, 0x082b190819080808ULL,
    0x082b19081908082bULL, 0x082b190819081919ULL, 0x082b190819082b08ULL, 0x082b190819190819ULL,
    0x082b190819191908ULL, 0x082b1908192b0808ULL, 0x082b19082b080819ULL, 0x082b19082b081908ULL,
    0x082b19082b190808ULL, 0x082b191908080808ULL, 0x082b191908081919ULL, 0x082b191908082b08ULL,
    0x082b191908190819ULL, 0x082b191908191908ULL, 0x082b1919082b0808ULL, 0x082b191919080819ULL,
    0x082b191919081908ULL, 0x082b191919190808ULL, 0x082b1919192b192bULL, 0x082b19192b080808ULL,
    0x082b192b08080819ULL, 0x082b192b08081908ULL, 0x082b192b08190808ULL, 0x082b192b19080808ULL,
    0x082b192b19192b19ULL, 0x082b2b0808080808ULL, 0x082b2b0808081919ULL, 0x082b2b0808190819ULL,
    0x082b2b0808191908ULL, 0x082b2b0819080819ULL, 0x082b2b0819081908ULL, 0x082b2b0819190808ULL,
    0x082b2b082b082b2bULL, 0x082b2b082b2b2b2bULL, 0x082b2b1908080819ULL, 0x082b2b1908081908ULL,
    0x082b2b1908190808ULL, 0x082b2b192b191919ULL, 0x082b2b2b08082b2bULL, 0x082b2b2b082b082bULL,
    0x082b2b2b192b1908ULL, 0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL,
    0x1908080808081908ULL, 0x190808080808192bULL, 0x1908080808082b19ULL, 0x1908080808190808ULL,
    0x190808080819082bULL, 0x1908080808191919ULL, 0x1908080808192b08ULL, 0x1908080808192b2bULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x19080808082b192bULL, 0x1908080819080808ULL,
    0x190808081908082bULL, 0x1908080819081919ULL, 0x1908080819082b08ULL, 0x1908080819082b2bULL,
    0x1908080819190819ULL, 0x1908080819191908ULL, 0x190808081919192bULL, 0x1908080819192b19ULL,
    0x19080808192b0808ULL, 0x19080808192b082bULL, 0x19080808192b1919ULL, 0x190808082b080819ULL,
    0x190808082b081908ULL, 0x190808082b190808ULL, 0x190808082b191919ULL, 0x190808082b192b08ULL,
    0x190808082b2b0819ULL, 0x190808082b2b1908ULL, 0x1908081908080808ULL, 0x190808190808082bULL,
    0x1908081908081919ULL, 0x1908081908082b08ULL, 0x1908081908190819ULL, 0x1908081908191908ULL,
    0x190808190819192bULL, 0x1908081908192b19ULL, 0x19080819082b0808ULL, 0x19080819082b082bULL,
    0x19080819082b1919ULL, 0x1908081919080819ULL, 0x1908081919081908ULL, 0x190808191908192bULL,
    0x1908081919082b19ULL, 0x1908081919190808ULL, 0x190808191919082bULL, 0x1908081919191919ULL,
    0x1908081919192b08ULL, 0x19080819192b0819ULL, 0x19080819192b1908ULL, 0x190808192b080808ULL,
    0x190808192b08082bULL, 0x190808192b081919ULL, 0x190808192b082b08ULL, 0x190808192b190819ULL,
    0x190808192b191908ULL, 0x190808192b2b0808ULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL,
    0x1908082b08190808ULL, 0x1908082b0819082bULL, 0x1908082b08191919ULL, 0x1908082b08192b08ULL,
    0x1908082b082b1908ULL, 0x1908082b19080808ULL, 0x1908082b19081919ULL, 0x1908082b19082b08ULL,
    0x1908082b19190819ULL, 0x1908082b19191908ULL, 0x1908082b192b0808ULL, 0x1908082b2b080819ULL,
    0x1908082b2b081908ULL, 0x1908190808080808ULL, 0x190819080808082bULL, 0x1908190808081919ULL,
    0x1908190808082b08ULL, 0x1908190808082b2bULL, 0x1908190808190819ULL, 0x1908190808191908ULL,
    0x190819080819192bULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL, 0x19081908082b082bULL,
    0x19081908082b1919ULL, 0x19081908082b2b08ULL, 0x1908190819080819ULL, 0x1908190819081908ULL,
    0x190819081908192bULL, 0x1908190819082b19ULL, 0x1908190819190808ULL, 0x190819081919082bULL,
    0x1908190819191919ULL, 0x1908190819192b08ULL, 0x19081908192b0819ULL, 0x19081908192b1908ULL,
    0x190819082b080808ULL, 0x190819082b08082bULL, 0x190819082b081919ULL, 0x190819082b082b08ULL,
    0x190819082b190819ULL, 0x190819082b191908ULL, 0x190819082b2b0808ULL, 0x1908191908080819ULL,
    0x1908191908081908ULL, 0x190819190808192bULL, 0x1908191908082b19ULL, 0x1908191908190808ULL,
    0x190819190819082bULL, 0x1908191908191919ULL, 0x1908191908192b08ULL, 0x19081919082b0819ULL,
    0x19081919082b1908ULL, 0x1908191919080808ULL, 0x190819191908082bULL, 0x1908191919081919ULL,
    0x1908191919082b08ULL, 0x1908191919190819ULL, 0x1908191919191908ULL, 0x19081919192b0808ULL,
    0x19081919192b2b2bULL, 0x190819192b080819ULL, 0x190819192b081908ULL, 0x190819192b190808ULL,
    0x1908192b08080808ULL, 0x1908192b0808082bULL, 0x1908192b08081919ULL, 0x1908192b08082b08ULL,
    0x1908192b08190819ULL, 0x1908192b08191908ULL, 0x1908192b082b0808ULL, 0x1908192b19080819ULL,
    0x1908192b19081908ULL, 0x1908192b19190808ULL, 0x1908192b2b080808ULL, 0x1908192b2b2b1919ULL,
    0x19082b0808080819ULL, 0x19082b0808081908ULL, 0x19082b0808082b19ULL, 0x19082b0808190808ULL,
    0x19082b080819082bULL, 0x19082b0808191919ULL, 0x19082b0808192b08ULL, 0x19082b08082b0819ULL,
    0x19082b08082b1908ULL, 0x19082b0819080808ULL, 0x19082b081908082bULL, 0x19082b0819081919ULL,
    0x19082b0819082b08ULL, 0x19082b0819190819ULL, 0x19082b0819191908ULL, 0x19082b08192b0808ULL,
    0x19082b082b081908ULL, 0x19082b082b190808ULL, 0x19082b1908080808ULL, 0x19082b190808082bULL,
    0x19082b1908081919ULL, 0x19082b1908082b08ULL, 0x19082b1908190819ULL, 0x19082b1908191908ULL,
    0x19082b19082b0808ULL, 0x19082b1919080819ULL, 0x19082b1919081908ULL, 0x19082b1919190808ULL,
    0x19082b192b080808ULL, 0x19082b192b19192bULL, 0x19082b2b08080819ULL, 0x19082b2b08081908ULL,
    0x19082b2b08190808ULL, 0x19082b2b19080808ULL, 0x1919080808080808ULL, 0x191908080808082bULL,
    0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL, 0x1919080808191908ULL,
    0x191908080819192bULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x19190808082b082bULL,
    0x19190808082b1919ULL, 0x19190808082b2b08ULL, 0x1919080819080819ULL, 0x1919080819081908ULL,
    0x191908081908192bULL, 0x1919080819082b19ULL, 0x1919080819190808ULL, 0x191908081919082bULL,
    0x1919080819191919ULL, 0x1919080819192b08ULL, 0x19190808192b0819ULL, 0x19190808192b1908ULL,
    0x191908082b080808ULL, 0x191908082b08082bULL, 0x191908082b081919ULL, 0x191908082b082b08ULL,
    0x191908082b190819ULL, 0x191908082b191908ULL, 0x1919081908080819ULL, 0x1919081908081908ULL,
    0x191908190808192bULL, 0x1919081908082b19ULL, 0x1919081908190808ULL, 0x191908190819082bULL,
    0x1919081908191919ULL, 0x1919081908192b08ULL, 0x19190819082b0819ULL, 0x19190819082b1908ULL,
    0x1919081919080808ULL, 0x191908191908082bULL, 0x1919081919081919ULL, 0x1919081919082b08ULL,
    0x1919081919190819ULL, 0x1919081919191908ULL, 0x19190819192b0808ULL, 0x191908192b080819ULL,
    0x191908192b081908ULL, 0x191908192b190808ULL, 0x1919082b08080808ULL, 0x1919082b08081919ULL,
    0x1919082b08082b08ULL, 0x1919082b08190819ULL, 0x1919082b08191908ULL, 0x1919082b082b0808ULL,
    0x1919082b19080819ULL, 0x1919082b19081908ULL, 0x1919082b19190808ULL, 0x1919082b192b2b19ULL,
    0x1919082b2b080808ULL, 0x1919190808080819ULL, 0x1919190808081908ULL, 0x191919080808192bULL,
    0x1919190808082b19ULL, 0x1919190808190808ULL, 0x191919080819082bULL, 0x1919190808191919ULL,
    0x1919190808192b08ULL, 0x19191908082b0819ULL, 0x19191908082b1908ULL, 0x1919190819080808ULL,
    0x191919081908082bULL, 0x1919190819081919ULL, 0x1919190819082b08ULL, 0x1919190819190819ULL,
    0x1919190819191908ULL, 0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b081908ULL,
    0x191919082b190808ULL, 0x1919191908080808ULL, 0x191919190808082bULL, 0x1919191908081919ULL,
    0x1919191908082b08ULL, 0x1919191908190819ULL, 0x1919191908191908ULL, 0x19191919082b0808ULL,
    0x1919191919080819ULL, 0x1919191919081908ULL, 0x1919191919190808ULL, 0x191919192b080808ULL,
    0x1919192b08080819ULL, 0x1919192b08081908ULL, 0x1919192b08190808ULL, 0x1919192b082b192bULL,
    0x1919192b19080808ULL, 0x19192b0808080808ULL, 0x19192b080808082bULL, 0x19192b0808081919ULL,
    0x19192b0808082b08ULL, 0x19192b0808190819ULL, 0x19192b0808191908ULL, 0x19192b08082b0808ULL,
    0x19192b0819080819ULL, 0x19192b0819081908ULL, 0x19192b0819190808ULL, 0x19192b0819192b2bULL,
    0x19192b082b080808ULL, 0x19192b1908080819ULL, 0x19192b1908081908ULL, 0x19192b1908190808ULL,
    0x19192b1919080808ULL, 0x19192b2b08080808ULL, 0x19192b2b08192b19ULL, 0x19192b2b2b081919ULL,
    0x19192b2b2b2b2b08ULL, 0x192b080808080819ULL, 0x192b080808081908ULL, 0x192b08080808192bULL,
    0x192b080808190808ULL, 0x192b08080819082bULL, 0x192b080808191919ULL, 0x192b080808192b08ULL,
    0x192b0808082b0819ULL, 0x192b0808082b1908ULL, 0x192b080819080808ULL, 0x192b080819081919ULL,
    0x192b080819082b08ULL, 0x192b080819190819ULL, 0x192b080819191908ULL, 0x192b0808192b0808ULL,
    0x192b08082b081908ULL, 0x192b08082b190808ULL, 0x192b081908080808ULL, 0x192b08190808082bULL,
    0x192b081908081919ULL, 0x192b081908082b08ULL, 0x192b081908190819ULL, 0x192b081908191908ULL,
    0x192b0819082b0808ULL, 0x192b081919080819ULL, 0x192b081919081908ULL, 0x192b081919190808ULL,
    0x192b08192b080808ULL, 0x192b08192b192b19ULL, 0x192b082b08081908ULL, 0x192b082b08190808ULL,
    0x192b082b19080808ULL, 0x192b082b1919192bULL, 0x192b082b2b2b0819ULL, 0x192b190808080808ULL,
    0x192b190808081919ULL, 0x192b190808082b08ULL, 0x192b190808190819ULL, 0x192b190808191908ULL,
    0x192b1908082b0808ULL, 0x192b190819080819ULL, 0x192b190819081908ULL, 0x192b190819190808ULL,
    0x192b19082b080808ULL, 0x192b191908080819ULL, 0x192b191908081908ULL, 0x192b191908190808ULL,
    0x192b191919080808ULL, 0x192b191919082b2bULL, 0x192b1919192b2b08ULL, 0x192b19192b19082bULL,
    0x192b192b08080808ULL, 0x192b192b2b191908ULL, 0x192b2b0808080819ULL, 0x192b2b0808081908ULL,
    0x192b2b0808190808ULL, 0x192b2b08192b1919ULL, 0x192b2b082b192b08ULL, 0x192b2b1908080808ULL,
    0x192b2b19082b2b2bULL, 0x192b2b2b1908082bULL, 0x192b2b2b2b2b0819ULL, 0x2b08080808080808ULL,
    0x2b0808080808082bULL, 0x2b08080808081919ULL, 0x2b08080808082b08ULL, 0x2b08080808190819ULL,
    0x2b08080808191908ULL, 0x2b08080808192b19ULL, 0x2b080808082b0808ULL, 0x2b080808082b1919ULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL, 0x2b0808081919082bULL,
    0x2b08080819191919ULL, 0x2b08080819192b08ULL, 0x2b080808192b0819ULL, 0x2b0808082b080808ULL,
    0x2b0808082b081919ULL, 0x2b0808082b190819ULL, 0x2b0808082b191908ULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b08081908082b19ULL, 0x2b08081908190808ULL, 0x2b0808190819082bULL,
    0x2b08081908191919ULL, 0x2b08081908192b08ULL, 0x2b080819082b0819ULL, 0x2b080819082b1908ULL,
    0x2b08081919080808ULL, 0x2b0808191908082bULL, 0x2b08081919081919ULL, 0x2b08081919082b08ULL,
    0x2b08081919190819ULL, 0x2b08081919191908ULL, 0x2b0808192b080819ULL, 0x2b0808192b081908ULL,
    0x2b0808192b190808ULL, 0x2b0808192b2b2b19ULL, 0x2b08082b08080808ULL, 0x2b08082b08081919ULL,
    0x2b08082b08082b2bULL, 0x2b08082b08190819ULL, 0x2b08082b08191908ULL, 0x2b08082b19080819ULL,
    0x2b08082b19081908ULL, 0x2b08082b19190808ULL, 0x2b08190808080819ULL, 0x2b08190808081908ULL,
    0x2b0819080808192bULL, 0x2b08190808082b19ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190808192b08ULL, 0x2b081908082b0819ULL, 0x2b08190819080808ULL,
    0x2b0819081908082bULL, 0x2b08190819081919ULL, 0x2b08190819082b08ULL, 0x2b08190819190819ULL,
    0x2b08190819191908ULL, 0x2b081908192b0808ULL, 0x2b0819082b080819ULL, 0x2b0819082b081908ULL,
    0x2b0819082b190808ULL, 0x2b08191908080808ULL, 0x2b0819190808082bULL, 0x2b08191908081919ULL,
    0x2b08191908082b08ULL, 0x2b08191908190819ULL, 0x2b08191908191908ULL, 0x2b081919082b0808ULL,
    0x2b08191919080819ULL, 0x2b08191919081908ULL, 0x2b08191919190808ULL, 0x2b0819192b080808ULL,
    0x2b0819192b082b2bULL, 0x2b08192b08080819ULL, 0x2b08192b08081908ULL, 0x2b08192b08190808ULL,
    0x2b08192b082b2b19ULL, 0x2b08192b19080808ULL, 0x2b082b0808080808ULL, 0x2b082b0808081919ULL,
    0x2b082b0808190819ULL, 0x2b082b0808191908ULL, 0x2b082b0819080819ULL, 0x2b082b0819081908ULL,
    0x2b082b0819190808ULL, 0x2b082b082b2b082bULL, 0x2b082b1908080819ULL, 0x2b082b1908081908ULL,
    0x2b082b1919080808ULL, 0x2b082b19192b1919ULL, 0x2b082b2b082b082bULL, 0x2b082b2b19192b08ULL,
    0x2b082b2b19192b2bULL, 0x2b082b2b2b08082bULL, 0x2b082b2b2b2b082bULL, 0x2b19080808080819ULL,
    0x2b19080808081908ULL, 0x2b19080808082b19ULL, 0x2b19080808190808ULL, 0x2b1908080819082bULL,
    0x2b19080808191919ULL, 0x2b19080808192b08ULL, 0x2b190808082b1908ULL, 0x2b19080819080808ULL,
    0x2b1908081908082bULL, 0x2b19080819081919ULL, 0x2b19080819082b08ULL, 0x2b19080819190819ULL,
    0x2b19080819191908ULL, 0x2b190808192b0808ULL, 0x2b1908082b080819ULL, 0x2b1908082b081908ULL,
    0x2b1908082b190808ULL, 0x2b19081908080808ULL, 0x2b19081908081919ULL, 0x2b19081908190819ULL,
    0x2b19081908191908ULL, 0x2b19081919080819ULL, 0x2b19081919081908ULL, 0x2b19081919190808ULL,
    0x2b19081919192b2bULL, 0x2b19082b08080819ULL, 0x2b19082b08081908ULL, 0x2b19082b08190808ULL,
    0x2b19082b19080808ULL, 0x2b19082b2b2b192bULL, 0x2b19190808080808ULL, 0x2b1919080808082bULL,
    0x2b19190808081919ULL, 0x2b19190808082b08ULL, 0x2b19190808190819ULL, 0x2b19190808191908ULL,
    0x2b191908082b0808ULL, 0x2b19190819080819ULL, 0x2b19190819081908ULL, 0x2b19190819190808ULL,
    0x2b1919082b080808ULL, 0x2b1919082b19192bULL, 0x2b19191908080819ULL, 0x2b19191908081908ULL,
    0x2b19191908190808ULL, 0x2b19191919080808ULL, 0x2b1919192b192b08ULL, 0x2b1919192b2b0819ULL,
    0x2b19192b08080808ULL, 0x2b19192b1908192bULL, 0x2b19192b192b1908ULL, 0x2b192b0808080819ULL,
    0x2b192b0808081908ULL, 0x2b192b0808190808ULL, 0x2b192b08082b192bULL, 0x2b192b0819080808ULL,
    0x2b192b082b2b2b19ULL, 0x2b192b1908080808ULL, 0x2b192b1919082b19ULL, 0x2b192b191919082bULL,
    0x2b192b2b2b190808ULL, 0x2b2b080808080808ULL, 0x2b2b080808081919ULL, 0x2b2b080808082b2bULL,
    0x2b2b080808191908ULL, 0x2b2b0808082b082bULL, 0x2b2b0808082b2b2bULL, 0x2b2b080819080819ULL,
    0x2b2b080819081908ULL, 0x2b2b080819190808ULL, 0x2b2b08082b2b082bULL, 0x2b2b08082b2b2b2bULL,
    0x2b2b081919080808ULL, 0x2b2b0819192b1919ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b2bULL,
    0x2b2b082b082b082bULL, 0x2b2b082b082b2b08ULL, 0x2b2b082b082b2b2bULL, 0x2b2b082b2b08082bULL,
    0x2b2b082b2b082b08ULL, 0x2b2b082b2b082b2bULL, 0x2b2b082b2b2b2b08ULL, 0x2b2b190808080819ULL,
    0x2b2b190808081908ULL, 0x2b2b190808190808ULL, 0x2b2b190819080808ULL, 0x2b2b19082b082b19ULL,
    0x2b2b19082b2b1908ULL, 0x2b2b191908080808ULL, 0x2b2b191908192b19ULL, 0x2b2b192b19190819ULL,
    0x2b2b2b0808082b2bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b082bULL, 0x2b2b2b1919191908ULL,
    0x2b2b2b192b08192bULL, 0x2b2b2b2b08082b08ULL, 0x2b2b2b2b08082b2bULL, 0x2b2b2b2b082b0808ULL,
    0x2b2b2b2b082b082bULL, 0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b2b082b08ULL, 0x2b2b2b2b2b2b2b2bULL,
};

[[maybe_unused]] static __device__ __constant__ uint16_t kGgufIq1sGrid16[2048] = {
    0xf0f0u, 0xf0e1u, 0xf0c0u, 0xf0d2u, 0xf0c3u, 0xf0a0u, 0xf080u, 0xf0b4u, 0xf0a5u, 0xf096u, 0xf087u, 0xf040u,
    0xf020u, 0xf010u, 0xf001u, 0xf004u, 0xf078u, 0xf069u, 0xf05au, 0xf04bu, 0xf008u, 0xf03cu, 0xf02du, 0xf01eu,
    0xf00fu, 0xe0d0u, 0xe0c0u, 0xe0a0u, 0xe090u, 0xe081u, 0xe082u, 0xe083u, 0xe084u, 0xe060u, 0xe041u, 0xe042u,
    0xe021u, 0xe000u, 0xe003u, 0xe024u, 0xe014u, 0xe005u, 0xe016u, 0xe048u, 0xe028u, 0xe018u, 0xe009u, 0xe00cu,
    0xe1f0u, 0xe1e1u, 0xe1d2u, 0xe1c3u, 0xe180u, 0xe1b4u, 0xe1a5u, 0xe196u, 0xe187u, 0xe140u, 0xe120u, 0xe102u,
    0xe114u, 0xe106u, 0xe178u, 0xe169u, 0xe15au, 0xe14bu, 0xe128u, 0xe108u, 0xe10au, 0xe13cu, 0xe12du, 0xe11eu,
    0xe10fu, 0xd0a0u, 0xd090u, 0xd081u, 0xd084u, 0xd060u, 0xd042u, 0xd000u, 0xd003u, 0xd014u, 0xd004u, 0xd028u,
    0xd00au, 0xd00cu, 0xc0e0u, 0xc0d0u, 0xc0c0u, 0xc0c1u, 0xc080u, 0xc092u, 0xc083u, 0xc086u, 0xc070u, 0xc040u,
    0xc043u, 0xc030u, 0xc020u, 0xc010u, 0xc000u, 0xc001u, 0xc002u, 0xc034u, 0xc025u, 0xc004u, 0xc016u, 0xc007u,
    0xc068u, 0xc028u, 0xc008u, 0xc01au, 0xc00bu, 0xc02cu, 0xc01cu, 0xc00cu, 0xc00du, 0xc00eu, 0xc190u, 0xc182u,
    0xc160u, 0xc150u, 0xc130u, 0xc121u, 0xc100u, 0xc112u, 0xc134u, 0xc124u, 0xc105u, 0xc106u, 0xc148u, 0xc128u,
    0xc118u, 0xc10au, 0xd2f0u, 0xd2e1u, 0xd2d2u, 0xd2c3u, 0xd280u, 0xd2b4u, 0xd2a5u, 0xd296u, 0xd287u, 0xd240u,
    0xd220u, 0xd201u, 0xd204u, 0xd278u, 0xd269u, 0xd25au, 0xd24bu, 0xd208u, 0xd23cu, 0xd22du, 0xd21eu, 0xd20fu,
    0xc2c0u, 0xc2a0u, 0xc290u, 0xc282u, 0xc294u, 0xc284u, 0xc260u, 0xc230u, 0xc220u, 0xc200u, 0xc224u, 0xc214u,
    0xc206u, 0xc228u, 0xc218u, 0xc209u, 0xc20au, 0xc20cu, 0xc3f0u, 0xc3e1u, 0xc3d2u, 0xc3c3u, 0xc380u, 0xc3b4u,
    0xc3a5u, 0xc396u, 0xc387u, 0xc340u, 0xc320u, 0xc302u, 0xc324u, 0xc304u, 0xc378u, 0xc369u, 0xc348u, 0xc35au,
    0xc34bu, 0xc308u, 0xc33cu, 0xc32du, 0xc31eu, 0xc30fu, 0xb0b0u, 0xb0a0u, 0xb090u, 0xb082u, 0xb094u, 0xb084u,
    0xb060u, 0xb050u, 0xb030u, 0xb000u, 0xb012u, 0xb024u, 0xb014u, 0xb004u, 0xb006u, 0xb028u, 0xb018u, 0xb009u,
    0xb02cu, 0xb00cu, 0xa0e0u, 0xa0d0u, 0xa0c1u, 0xa0c2u, 0xa0b0u, 0xa0a1u, 0xa080u, 0xa092u, 0xa0a4u, 0xa094u,
    0xa086u, 0xa040u, 0xa043u, 0xa030u, 0xa020u, 0xa021u, 0xa010u, 0xa000u, 0xa001u, 0xa002u, 0xa034u, 0xa004u,
    0xa058u, 0xa029u, 0xa008u, 0xa02cu, 0xa01cu, 0xa1a0u, 0xa190u, 0xa181u, 0xa184u, 0xa170u, 0xa141u, 0xa142u,
    0xa121u, 0xa100u, 0xa112u, 0xa103u, 0xa114u, 0xa105u, 0xa148u, 0xa128u, 0xa118u, 0xa109u, 0xa10cu, 0x90e0u,
    0x90c1u, 0x90c2u, 0x9090u, 0x9080u, 0x9092u, 0x9082u, 0x90a4u, 0x9085u, 0x9060u, 0x9040u, 0x9041u, 0x9052u,
    0x9043u, 0x9020u, 0x9010u, 0x9000u, 0x9001u, 0x9002u, 0x9025u, 0x9004u, 0x9016u, 0x9058u, 0x904au, 0x9038u,
    0x9018u, 0x9008u, 0x901au, 0x900au, 0x900bu, 0x902cu, 0x901cu, 0x900cu, 0x900eu, 0x80e1u, 0x80c0u, 0x80c3u,
    0x80a0u, 0x8090u, 0x8080u, 0x8081u, 0x8082u, 0x80b4u, 0x80a5u, 0x8084u, 0x8096u, 0x8087u, 0x8060u, 0x8050u,
    0x8040u, 0x8041u, 0x8020u, 0x8021u, 0x8010u, 0x8000u, 0x8001u, 0x8002u, 0x8003u, 0x8024u, 0x8014u, 0x8004u,
    0x8005u, 0x8006u, 0x8078u, 0x8069u, 0x8058u, 0x8048u, 0x805au, 0x804bu, 0x8038u, 0x8028u, 0x8018u, 0x8008u,
    0x8009u, 0x800au, 0x800bu, 0x803cu, 0x802du, 0x800cu, 0x81e0u, 0x81d0u, 0x81c0u, 0x81c1u, 0x8180u, 0x8181u,
    0x8192u, 0x8183u, 0x81a4u, 0x8185u, 0x8170u, 0x8161u, 0x8150u, 0x8140u, 0x8152u, 0x8143u, 0x8120u, 0x8100u,
    0x8101u, 0x8112u, 0x8102u, 0x8124u, 0x8114u, 0x8104u, 0x8116u, 0x8106u, 0x8107u, 0x8149u, 0x814bu, 0x8129u,
    0x8108u, 0x811cu, 0x810eu, 0x92a0u, 0x9281u, 0x9284u, 0x9260u, 0x9250u, 0x9241u, 0x9242u, 0x9230u, 0x9200u,
    0x9212u, 0x9203u, 0x9234u, 0x9224u, 0x9214u, 0x9205u, 0x9206u, 0x9248u, 0x9228u, 0x9218u, 0x920cu, 0x82b0u,
    0x82a1u, 0x8280u, 0x8283u, 0x82a4u, 0x8284u, 0x8261u, 0x8250u, 0x8240u, 0x8252u, 0x8220u, 0x8210u, 0x8200u,
    0x8201u, 0x8202u, 0x8203u, 0x8234u, 0x8204u, 0x8207u, 0x824au, 0x8228u, 0x8229u, 0x8208u, 0x821au, 0x822cu,
    0x820du, 0x820eu, 0x83c2u, 0x8381u, 0x8394u, 0x8385u, 0x8350u, 0x8341u, 0x8342u, 0x8330u, 0x8321u, 0x8300u,
    0x8312u, 0x8324u, 0x8305u, 0x8306u, 0x8348u, 0x8328u, 0x8309u, 0x830bu, 0xb4f0u, 0xb4e1u, 0xb4d2u, 0xb4c3u,
    0xb480u, 0xb4b4u, 0xb4a5u, 0xb484u, 0xb496u, 0xb487u, 0xb440u, 0xb420u, 0xb402u, 0xb424u, 0xb404u, 0xb478u,
    0xb469u, 0xb45au, 0xb44bu, 0xb408u, 0xb43cu, 0xb42du, 0xb40cu, 0xb41eu, 0xb40fu, 0xa4c0u, 0xa4a0u, 0xa490u,
    0xa482u, 0xa484u, 0xa461u, 0xa450u, 0xa442u, 0xa400u, 0xa412u, 0xa403u, 0xa424u, 0xa414u, 0xa404u, 0xa405u,
    0xa448u, 0xa438u, 0xa409u, 0xa40au, 0xa40cu, 0xa5e0u, 0xa5d2u, 0xa5c3u, 0xa5a0u, 0xa580u, 0xa5b4u, 0xa5a5u,
    0xa596u, 0xa587u, 0xa540u, 0xa520u, 0xa501u, 0xa502u, 0xa504u, 0xa568u, 0xa55au, 0xa54bu, 0xa528u, 0xa508u,
    0xa53cu, 0xa52du, 0xa51eu, 0xa50fu, 0x94c0u, 0x9490u, 0x9481u, 0x9482u, 0x9484u, 0x9450u, 0x9440u, 0x9441u,
    0x9442u, 0x9421u, 0x9400u, 0x9412u, 0x9403u, 0x9405u, 0x9448u, 0x9428u, 0x9418u, 0x940au, 0x942cu, 0x940cu,
    0x84c2u, 0x8480u, 0x84a4u, 0x8486u, 0x8470u, 0x8440u, 0x8452u, 0x8420u, 0x8410u, 0x8400u, 0x8402u, 0x8425u,
    0x8404u, 0x8416u, 0x844au, 0x8438u, 0x8418u, 0x8408u, 0x841au, 0x840bu, 0x842cu, 0x841cu, 0x840du, 0x840eu,
    0x85c0u, 0x85b0u, 0x85a1u, 0x8582u, 0x8584u, 0x8560u, 0x8542u, 0x8500u, 0x8534u, 0x8524u, 0x8506u, 0x8558u,
    0x8549u, 0x8538u, 0x850bu, 0x96f0u, 0x96e1u, 0x96d2u, 0x96c3u, 0x9680u, 0x96b4u, 0x96a5u, 0x9696u, 0x9687u,
    0x9640u, 0x9620u, 0x9610u, 0x9604u, 0x9678u, 0x9669u, 0x965au, 0x964bu, 0x963cu, 0x962du, 0x961eu, 0x960fu,
    0x86c2u, 0x86a0u, 0x8690u, 0x8682u, 0x8684u, 0x8641u, 0x8642u, 0x8621u, 0x8600u, 0x8624u, 0x8614u, 0x8605u,
    0x8606u, 0x8648u, 0x8638u, 0x8609u, 0x860au, 0x861cu, 0x860cu, 0x87f0u, 0x87e1u, 0x87d2u, 0x87c3u, 0x87b4u,
    0x87a5u, 0x8796u, 0x8787u, 0x8740u, 0x8720u, 0x8701u, 0x8702u, 0x8704u, 0x8778u, 0x8769u, 0x875au, 0x874bu,
    0x8708u, 0x873cu, 0x872du, 0x871eu, 0x870fu, 0x70c0u, 0x70a0u, 0x7081u, 0x7084u, 0x7042u, 0x7021u, 0x7000u,
    0x7012u, 0x7003u, 0x7024u, 0x7014u, 0x7005u, 0x7018u, 0x700au, 0x702cu, 0x700du, 0x60f0u, 0x60e0u, 0x60d0u,
    0x60c1u, 0x60c2u, 0x60a1u, 0x6080u, 0x6081u, 0x6092u, 0x6083u, 0x60a4u, 0x6085u, 0x6086u, 0x6040u, 0x6052u,
    0x6043u, 0x6020u, 0x6010u, 0x6000u, 0x6001u, 0x6002u, 0x6003u, 0x6004u, 0x6016u, 0x6007u, 0x6068u, 0x6058u,
    0x6049u, 0x6038u, 0x6029u, 0x6008u, 0x603cu, 0x602cu, 0x602du, 0x61c0u, 0x61a0u, 0x6190u, 0x6181u, 0x6184u,
    0x6160u, 0x6121u, 0x6100u, 0x6103u, 0x6114u, 0x6106u, 0x614au, 0x6118u, 0x610cu, 0x50e0u, 0x5080u, 0x5082u,
    0x5086u, 0x5040u, 0x5052u, 0x5043u, 0x5020u, 0x5010u, 0x5000u, 0x5001u, 0x5024u, 0x5025u, 0x5004u, 0x5016u,
    0x5007u, 0x5068u, 0x5049u, 0x504au, 0x5038u, 0x5029u, 0x5008u, 0x503cu, 0x502cu, 0x500eu, 0x40e0u, 0x40e1u,
    0x40c0u, 0x40c3u, 0x40a0u, 0x4090u, 0x4080u, 0x4081u, 0x4082u, 0x40b4u, 0x4084u, 0x4087u, 0x4060u, 0x4050u,
    0x4040u, 0x4041u, 0x4042u, 0x4030u, 0x4020u, 0x4010u, 0x4000u, 0x4001u, 0x4012u, 0x4002u, 0x4024u, 0x4014u,
    0x4004u, 0x4005u, 0x4006u, 0x4069u, 0x4058u, 0x4048u, 0x405au, 0x4028u, 0x4018u, 0x4008u, 0x4009u, 0x400au,
    0x400bu, 0x400cu, 0x401eu, 0x400fu, 0x41e0u, 0x41c0u, 0x41c2u, 0x4190u, 0x4180u, 0x4192u, 0x4183u, 0x41a4u,
    0x4194u, 0x4186u, 0x4170u, 0x4161u, 0x4140u, 0x4152u, 0x4130u, 0x4120u, 0x4121u, 0x4100u, 0x4101u, 0x4102u,
    0x4125u, 0x4104u, 0x4116u, 0x4168u, 0x4148u, 0x414bu, 0x4118u, 0x4108u, 0x412cu, 0x411cu, 0x410du, 0x52c0u,
    0x52a0u, 0x5280u, 0x5283u, 0x5284u, 0x5261u, 0x5242u, 0x5230u, 0x5200u, 0x5212u, 0x5224u, 0x5214u, 0x5205u,
    0x5206u, 0x5248u, 0x5228u, 0x5218u, 0x5209u, 0x520au, 0x520cu, 0x42e0u, 0x42c0u, 0x42c1u, 0x42c3u, 0x42b0u,
    0x4290u, 0x4280u, 0x4292u, 0x42a4u, 0x4294u, 0x4285u, 0x4270u, 0x4240u, 0x4243u, 0x4220u, 0x4221u, 0x4210u,
    0x4200u, 0x4201u, 0x4202u, 0x4234u, 0x4225u, 0x4204u, 0x4205u, 0x4207u, 0x4249u, 0x424au, 0x4229u, 0x4208u,
    0x4209u, 0x421au, 0x422cu, 0x421cu, 0x420du, 0x420eu, 0x4381u, 0x4350u, 0x4341u, 0x4342u, 0x4300u, 0x4312u,
    0x4303u, 0x4314u, 0x4306u, 0x4318u, 0x430cu, 0x30e0u, 0x30d0u, 0x30c0u, 0x30c1u, 0x30c2u, 0x30a1u, 0x3080u,
    0x3083u, 0x30a4u, 0x3094u, 0x3086u, 0x3070u, 0x3040u, 0x3052u, 0x3020u, 0x3010u, 0x3000u, 0x3001u, 0x3002u,
    0x3004u, 0x3016u, 0x3049u, 0x304au, 0x3008u, 0x301au, 0x303cu, 0x302cu, 0x300du, 0x300eu, 0x20c0u, 0x20d2u,
    0x20c2u, 0x20c3u, 0x20a0u, 0x2090u, 0x2080u, 0x2081u, 0x2092u, 0x2082u, 0x20b4u, 0x2084u, 0x2085u, 0x2096u,
    0x2087u, 0x2060u, 0x2050u, 0x2040u, 0x2041u, 0x2042u, 0x2030u, 0x2020u, 0x2021u, 0x2010u, 0x2000u, 0x2001u,
    0x2012u, 0x2002u, 0x2003u, 0x2024u, 0x2014u, 0x2004u, 0x2005u, 0x2006u, 0x2069u, 0x2048u, 0x2028u, 0x2018u,
    0x2008u, 0x2009u, 0x200au, 0x203cu, 0x200cu, 0x200fu, 0x21e0u, 0x21c1u, 0x21a1u, 0x2180u, 0x2183u, 0x21a4u,
    0x2194u, 0x2161u, 0x2140u, 0x2143u, 0x2120u, 0x2110u, 0x2100u, 0x2101u, 0x2102u, 0x2125u, 0x2104u, 0x2148u,
    0x2138u, 0x2129u, 0x2108u, 0x210au, 0x210bu, 0x211cu, 0x10d0u, 0x10c0u, 0x10a0u, 0x1090u, 0x1080u, 0x1081u,
    0x1092u, 0x1082u, 0x10a4u, 0x1084u, 0x1096u, 0x1087u, 0x1060u, 0x1050u, 0x1040u, 0x1041u, 0x1042u, 0x1043u,
    0x1030u, 0x1020u, 0x1010u, 0x1000u, 0x1001u, 0x1012u, 0x1002u, 0x1003u, 0x1024u, 0x1025u, 0x1014u, 0x1004u,
    0x1005u, 0x1006u, 0x1078u, 0x105au, 0x104bu, 0x1028u, 0x1018u, 0x1008u, 0x1009u, 0x100au, 0x102cu, 0x101cu,
    0x100cu, 0x100fu, 0x00e0u, 0x00e1u, 0x00d0u, 0x00c0u, 0x00c1u, 0x00c2u, 0x00b0u, 0x00a0u, 0x00a1u, 0x0090u,
    0x0080u, 0x0081u, 0x0082u, 0x0083u, 0x00a4u, 0x0094u, 0x0084u, 0x0085u, 0x0086u, 0x0070u, 0x0060u, 0x0061u,
    0x0050u, 0x0040u, 0x0041u, 0x0052u, 0x0042u, 0x0030u, 0x0020u, 0x0021u, 0x0010u, 0x0000u, 0x0001u, 0x0012u,
    0x0002u, 0x0003u, 0x0034u, 0x0024u, 0x0014u, 0x0004u, 0x0005u, 0x0016u, 0x0006u, 0x0007u, 0x0068u, 0x0058u,
    0x0048u, 0x004au, 0x004bu, 0x0038u, 0x0028u, 0x0018u, 0x0008u, 0x0009u, 0x001au, 0x000au, 0x002cu, 0x001cu,
    0x000cu, 0x000du, 0x000eu, 0x01f0u, 0x01e0u, 0x01e1u, 0x01d0u, 0x01c1u, 0x01d2u, 0x01c2u, 0x01a0u, 0x0190u,
    0x0180u, 0x0192u, 0x0182u, 0x01b4u, 0x01a4u, 0x01a5u, 0x0194u, 0x0184u, 0x0185u, 0x0196u, 0x0186u, 0x0160u,
    0x0140u, 0x0141u, 0x0152u, 0x0142u, 0x0143u, 0x0130u, 0x0120u, 0x0121u, 0x0110u, 0x0100u, 0x0101u, 0x0112u,
    0x0102u, 0x0103u, 0x0124u, 0x0114u, 0x0104u, 0x0106u, 0x0169u, 0x0148u, 0x0149u, 0x015au, 0x014au, 0x014bu,
    0x0128u, 0x0108u, 0x010bu, 0x012du, 0x010cu, 0x010du, 0x011eu, 0x010eu, 0x12d0u, 0x12c0u, 0x12c1u, 0x12c2u,
    0x12b0u, 0x1280u, 0x1292u, 0x12a4u, 0x1287u, 0x1240u, 0x1252u, 0x1243u, 0x1220u, 0x1210u, 0x1200u, 0x1201u,
    0x1212u, 0x1202u, 0x1234u, 0x1225u, 0x1214u, 0x1204u, 0x1269u, 0x124au, 0x1238u, 0x1229u, 0x1208u, 0x121au,
    0x122cu, 0x120eu, 0x02e0u, 0x02e1u, 0x02c0u, 0x02c3u, 0x02a0u, 0x0290u, 0x0280u, 0x0281u, 0x0282u, 0x0284u,
    0x0260u, 0x0250u, 0x0240u, 0x0241u, 0x0242u, 0x0230u, 0x0220u, 0x0221u, 0x0210u, 0x0200u, 0x0201u, 0x0212u,
    0x0202u, 0x0203u, 0x0224u, 0x0214u, 0x0204u, 0x0205u, 0x0206u, 0x0268u, 0x0248u, 0x024au, 0x0228u, 0x0218u,
    0x0208u, 0x0209u, 0x021au, 0x020au, 0x020cu, 0x03d0u, 0x03d2u, 0x0380u, 0x0383u, 0x03b4u, 0x0384u, 0x0385u,
    0x0386u, 0x0340u, 0x0352u, 0x0342u, 0x0320u, 0x0300u, 0x0301u, 0x0312u, 0x0302u, 0x0325u, 0x0304u, 0x0316u,
    0x0307u, 0x0368u, 0x034bu, 0x0329u, 0x0308u, 0x0309u, 0x031au, 0x030bu, 0x032cu, 0x34c0u, 0x3490u, 0x3481u,
    0x3482u, 0x3484u, 0x3450u, 0x3430u, 0x3400u, 0x3401u, 0x3412u, 0x3403u, 0x3424u, 0x3414u, 0x3405u, 0x3406u,
    0x3468u, 0x3409u, 0x340cu, 0x24e0u, 0x24d0u, 0x24c1u, 0x24c2u, 0x24a1u, 0x2480u, 0x24a4u, 0x24a5u, 0x2485u,
    0x2486u, 0x2440u, 0x2442u, 0x2420u, 0x2400u, 0x2401u, 0x2402u, 0x2404u, 0x2405u, 0x2407u, 0x2458u, 0x244bu,
    0x2429u, 0x2408u, 0x242cu, 0x240du, 0x240eu, 0x25a0u, 0x2581u, 0x2582u, 0x2570u, 0x2560u, 0x2541u, 0x2500u,
    0x2501u, 0x2512u, 0x2534u, 0x2548u, 0x2528u, 0x2509u, 0x250cu, 0x14a0u, 0x14a1u, 0x1480u, 0x1481u, 0x1483u,
    0x14a4u, 0x1485u, 0x1486u, 0x1470u, 0x1461u, 0x1440u, 0x1452u, 0x1443u, 0x1420u, 0x1410u, 0x1400u, 0x1401u,
    0x1402u, 0x1403u, 0x1434u, 0x1425u, 0x1404u, 0x1458u, 0x1448u, 0x144au, 0x1438u, 0x1429u, 0x1418u, 0x1408u,
    0x1409u, 0x141au, 0x140bu, 0x142cu, 0x141cu, 0x140eu, 0x04c0u, 0x04d2u, 0x04c3u, 0x04a0u, 0x0480u, 0x0481u,
    0x0482u, 0x0450u, 0x0440u, 0x0441u, 0x0442u, 0x0430u, 0x0420u, 0x0410u, 0x0400u, 0x0401u, 0x0402u, 0x0424u,
    0x0414u, 0x0404u, 0x0405u, 0x0406u, 0x0449u, 0x044au, 0x044bu, 0x0428u, 0x0408u, 0x0409u, 0x040au, 0x040bu,
    0x042du, 0x040cu, 0x040du, 0x041eu, 0x05e1u, 0x05c2u, 0x0580u, 0x05b4u, 0x0585u, 0x0596u, 0x0586u, 0x0570u,
    0x0540u, 0x0552u, 0x0543u, 0x0520u, 0x0510u, 0x0500u, 0x0501u, 0x0512u, 0x0503u, 0x0534u, 0x0504u, 0x0516u,
    0x0578u, 0x0569u, 0x0548u, 0x054bu, 0x0518u, 0x0509u, 0x051au, 0x050au, 0x053cu, 0x051cu, 0x050du, 0x050fu,
    0x1681u, 0x1682u, 0x1684u, 0x1660u, 0x1621u, 0x1600u, 0x1603u, 0x1624u, 0x1606u, 0x1648u, 0x1628u, 0x161au,
    0x160du, 0x06e0u, 0x06d0u, 0x06b0u, 0x0680u, 0x06a4u, 0x0694u, 0x0685u, 0x0686u, 0x0670u, 0x0660u, 0x0640u,
    0x0641u, 0x0652u, 0x0620u, 0x0610u, 0x0600u, 0x0601u, 0x0602u, 0x0634u, 0x0604u, 0x0607u, 0x0669u, 0x0658u,
    0x064bu, 0x0608u, 0x062cu, 0x061cu, 0x060cu, 0x060eu, 0x07a0u, 0x0781u, 0x0792u, 0x0760u, 0x0750u, 0x0742u,
    0x0730u, 0x0700u, 0x0712u, 0x0703u, 0x0714u, 0x0704u, 0x0706u, 0x0749u, 0x0718u, 0x071au, 0x070bu, 0x070du,
    0x78f0u, 0x78e1u, 0x78d2u, 0x78c3u, 0x78b4u, 0x78a5u, 0x7896u, 0x7887u, 0x7840u, 0x7830u, 0x7820u, 0x7810u,
    0x7801u, 0x7802u, 0x7804u, 0x7878u, 0x7869u, 0x785au, 0x784bu, 0x7808u, 0x783cu, 0x782du, 0x781eu, 0x780fu,
    0x68c0u, 0x68a0u, 0x6890u, 0x6881u, 0x6882u, 0x6884u, 0x6860u, 0x6850u, 0x6842u, 0x6830u, 0x6821u, 0x6800u,
    0x6801u, 0x6812u, 0x6802u, 0x6814u, 0x6805u, 0x6806u, 0x6848u, 0x684au, 0x6818u, 0x6809u, 0x680au, 0x680cu,
    0x69f0u, 0x69e1u, 0x69d2u, 0x69c3u, 0x6980u, 0x69b4u, 0x69a5u, 0x6996u, 0x6987u, 0x6920u, 0x6910u, 0x6902u,
    0x6904u, 0x6978u, 0x6969u, 0x695au, 0x694bu, 0x6908u, 0x693cu, 0x692du, 0x691eu, 0x690fu, 0x5890u, 0x5882u,
    0x5860u, 0x5850u, 0x5820u, 0x5800u, 0x5803u, 0x5824u, 0x5814u, 0x5806u, 0x5818u, 0x580au, 0x48e0u, 0x48c2u,
    0x48a1u, 0x4880u, 0x4883u, 0x4885u, 0x4886u, 0x4870u, 0x4860u, 0x4840u, 0x4852u, 0x4820u, 0x4810u, 0x4800u,
    0x4801u, 0x4802u, 0x4803u, 0x4804u, 0x4805u, 0x4816u, 0x4807u, 0x4868u, 0x4858u, 0x4849u, 0x484au, 0x4838u,
    0x4829u, 0x4808u, 0x481au, 0x480du, 0x49a0u, 0x4981u, 0x4982u, 0x4984u, 0x4960u, 0x4950u, 0x4942u, 0x4943u,
    0x4930u, 0x4900u, 0x4902u, 0x4903u, 0x4924u, 0x4905u, 0x4907u, 0x4948u, 0x4928u, 0x490bu, 0x491cu, 0x5af0u,
    0x5ae1u, 0x5ad2u, 0x5ac3u, 0x5a80u, 0x5ab4u, 0x5aa5u, 0x5a96u, 0x5a87u, 0x5a60u, 0x5a40u, 0x5a20u, 0x5a10u,
    0x5a02u, 0x5a04u, 0x5a06u, 0x5a78u, 0x5a69u, 0x5a5au, 0x5a4bu, 0x5a08u, 0x5a3cu, 0x5a2du, 0x5a1eu, 0x5a0fu,
    0x4ac0u, 0x4ac1u, 0x4aa0u, 0x4a90u, 0x4a81u, 0x4a84u, 0x4a60u, 0x4a50u, 0x4a41u, 0x4a42u, 0x4a30u, 0x4a21u,
    0x4a00u, 0x4a03u, 0x4a24u, 0x4a14u, 0x4a48u, 0x4a09u, 0x4a0au, 0x4a0cu, 0x4bf0u, 0x4be1u, 0x4bd2u, 0x4bc3u,
    0x4b80u, 0x4bb4u, 0x4ba5u, 0x4b96u, 0x4b87u, 0x4b40u, 0x4b20u, 0x4b10u, 0x4b01u, 0x4b78u, 0x4b69u, 0x4b5au,
    0x4b4bu, 0x4b08u, 0x4b3cu, 0x4b2du, 0x4b1eu, 0x4b0fu, 0x38c0u, 0x38a0u, 0x3881u, 0x3892u, 0x3882u, 0x3884u,
    0x3860u, 0x3841u, 0x3842u, 0x3800u, 0x3812u, 0x3803u, 0x3806u, 0x3807u, 0x3848u, 0x3828u, 0x3818u, 0x3809u,
    0x380au, 0x380cu, 0x28e0u, 0x28d0u, 0x28c1u, 0x28c2u, 0x28b0u, 0x2880u, 0x2892u, 0x2883u, 0x28a4u, 0x2894u,
    0x2885u, 0x2886u, 0x2870u, 0x2840u, 0x2830u, 0x2820u, 0x2810u, 0x2800u, 0x2801u, 0x2802u, 0x2825u, 0x2804u,
    0x2858u, 0x2849u, 0x2829u, 0x2808u, 0x281au, 0x282cu, 0x281cu, 0x280du, 0x280eu, 0x29c0u, 0x29a0u, 0x2990u,
    0x2982u, 0x2984u, 0x2950u, 0x2941u, 0x2942u, 0x2930u, 0x2921u, 0x2900u, 0x2912u, 0x2905u, 0x2906u, 0x2948u,
    0x2918u, 0x2909u, 0x290eu, 0x18e0u, 0x18d0u, 0x18c1u, 0x18b0u, 0x1880u, 0x1892u, 0x1885u, 0x1870u, 0x1843u,
    0x1820u, 0x1810u, 0x1800u, 0x1801u, 0x1812u, 0x1802u, 0x1834u, 0x1824u, 0x1825u, 0x1804u, 0x1858u, 0x1849u,
    0x1829u, 0x1818u, 0x1808u, 0x181au, 0x182cu, 0x180eu, 0x08f0u, 0x08c0u, 0x08d2u, 0x08c3u, 0x08b0u, 0x08a0u,
    0x0890u, 0x0880u, 0x0881u, 0x0882u, 0x08a4u, 0x0884u, 0x0886u, 0x0887u, 0x0860u, 0x0850u, 0x0840u, 0x0841u,
    0x0842u, 0x0830u, 0x0820u, 0x0821u, 0x0810u, 0x0800u, 0x0801u, 0x0812u, 0x0802u, 0x0803u, 0x0824u, 0x0814u,
    0x0804u, 0x0805u, 0x0806u, 0x0868u, 0x0848u, 0x085au, 0x0828u, 0x0829u, 0x0818u, 0x0808u, 0x0809u, 0x080au,
    0x080bu, 0x083cu, 0x082du, 0x080cu, 0x081eu, 0x080fu, 0x09e0u, 0x09d0u, 0x09b0u, 0x0980u, 0x0982u, 0x09b4u,
    0x0985u, 0x0986u, 0x0940u, 0x0952u, 0x0942u, 0x0920u, 0x0921u, 0x0900u, 0x0901u, 0x0902u, 0x0904u, 0x0916u,
    0x0969u, 0x0958u, 0x094au, 0x094bu, 0x0929u, 0x0918u, 0x0908u, 0x091cu, 0x090du, 0x090eu, 0x1ac0u, 0x1a81u,
    0x1a82u, 0x1a84u, 0x1a60u, 0x1a41u, 0x1a30u, 0x1a21u, 0x1a00u, 0x1a01u, 0x1a03u, 0x1a14u, 0x1a04u, 0x1a48u,
    0x1a28u, 0x1a09u, 0x1a0au, 0x1a0cu, 0x0ad0u, 0x0ac1u, 0x0ac2u, 0x0ab0u, 0x0aa1u, 0x0a80u, 0x0a92u, 0x0a83u,
    0x0ab4u, 0x0aa4u, 0x0a94u, 0x0a85u, 0x0a70u, 0x0a61u, 0x0a40u, 0x0a52u, 0x0a43u, 0x0a20u, 0x0a10u, 0x0a00u,
    0x0a01u, 0x0a02u, 0x0a25u, 0x0a04u, 0x0a05u, 0x0a07u, 0x0a68u, 0x0a58u, 0x0a38u, 0x0a29u, 0x0a08u, 0x0a0bu,
    0x0a2cu, 0x0a0du, 0x0bc0u, 0x0b80u, 0x0b84u, 0x0b50u, 0x0b41u, 0x0b42u, 0x0b30u, 0x0b00u, 0x0b12u, 0x0b24u,
    0x0b48u, 0x0b28u, 0x0b18u, 0x0b08u, 0x0b09u, 0x3cf0u, 0x3ce1u, 0x3cd2u, 0x3cc3u, 0x3c80u, 0x3cb4u, 0x3ca5u,
    0x3c96u, 0x3c87u, 0x3c40u, 0x3c20u, 0x3c10u, 0x3c01u, 0x3c02u, 0x3c78u, 0x3c69u, 0x3c5au, 0x3c4bu, 0x3c08u,
    0x3c3cu, 0x3c2du, 0x3c1eu, 0x3c0fu, 0x2cc0u, 0x2cc2u, 0x2ca0u, 0x2c90u, 0x2c81u, 0x2c82u, 0x2c83u, 0x2c41u,
    0x2c42u, 0x2c20u, 0x2c00u, 0x2c12u, 0x2c03u, 0x2c24u, 0x2c14u, 0x2c48u, 0x2c38u, 0x2c29u, 0x2c09u, 0x2c0au,
    0x2de1u, 0x2dd2u, 0x2dc3u, 0x2db0u, 0x2d82u, 0x2da5u, 0x2d96u, 0x2d87u, 0x2d40u, 0x2d20u, 0x2d01u, 0x2d02u,
    0x2d04u, 0x2d78u, 0x2d69u, 0x2d5au, 0x2d4bu, 0x2d08u, 0x2d3cu, 0x2d2du, 0x2d1eu, 0x2d0fu, 0x1c82u, 0x1c84u,
    0x1c60u, 0x1c50u, 0x1c30u, 0x1c10u, 0x1c00u, 0x1c12u, 0x1c03u, 0x1c24u, 0x1c04u, 0x1c05u, 0x1c16u, 0x1c06u,
    0x1c48u, 0x0cc1u, 0x0cc2u, 0x0cb0u, 0x0ca1u, 0x0c80u, 0x0c92u, 0x0c85u, 0x0c86u, 0x0c61u, 0x0c40u, 0x0c20u,
    0x0c10u, 0x0c00u, 0x0c01u, 0x0c02u, 0x0c04u, 0x0c07u, 0x0c68u, 0x0c58u, 0x0c48u, 0x0c49u, 0x0c4au, 0x0c29u,
    0x0c08u, 0x0c1au, 0x0dc0u, 0x0da0u, 0x0d81u, 0x0d83u, 0x0da4u, 0x0d84u, 0x0d50u, 0x0d41u, 0x0d43u, 0x0d21u,
    0x0d00u, 0x0d01u, 0x0d12u, 0x0d34u, 0x0d25u, 0x0d49u, 0x0d38u, 0x0d08u, 0x0d09u, 0x0d0au, 0x0d2cu, 0x0d1cu,
    0x0d0du, 0x1ef0u, 0x1ee1u, 0x1ed2u, 0x1ec3u, 0x1eb4u, 0x1ea5u, 0x1e96u, 0x1e87u, 0x1e20u, 0x1e10u, 0x1e01u,
    0x1e02u, 0x1e78u, 0x1e69u, 0x1e5au, 0x1e4bu, 0x1e08u, 0x1e3cu, 0x1e2du, 0x1e1eu, 0x1e0fu, 0x0ec0u, 0x0e90u,
    0x0e82u, 0x0ea4u, 0x0e84u, 0x0e60u, 0x0e30u, 0x0e00u, 0x0e03u, 0x0e24u, 0x0e05u, 0x0e06u, 0x0e38u, 0x0e09u,
    0x0ff0u, 0x0fe1u, 0x0fd2u, 0x0fc3u, 0x0fb4u, 0x0fa5u, 0x0f96u, 0x0f87u, 0x0f20u, 0x0f10u, 0x0f01u, 0x0f78u,
    0x0f69u, 0x0f5au, 0x0f4bu, 0x0f08u, 0x0f3cu, 0x0f2du, 0x0f1eu, 0x0f0fu,
};

/* --- 2.6a Q8_K (292B / 256 elems: float d + int8 qs[256] + int16 bsums[16]) --- */
static __device__ __forceinline__ uint32_t gguf_q8_k_stage4_smem(
    const GgufQ8K* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t* __restrict__ s_buf) /* 304 uint32s (1,216B, 16B aligned) */
{
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + b0);
    const uintptr_t base_a = raw_a & ~15ULL;
    const uint32_t  lead_b = static_cast<uint32_t>(raw_a - base_a); /* 0..14 (even) */
    const uint32_t  n_u4   = (lead_b + n_blks * 292u + 15u) >> 4u;  /* <= 74 */
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);

    if (lane < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[lane << 2u]) = ld_stream_u4_l256(src4, lane);
    }
    if (lane + 32u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 32u) << 2u]) = ld_stream_u4_l256(src4, lane + 32u);
    }
    if (lane + 64u < n_u4) {
        *reinterpret_cast<uint4*>(&s_buf[(lane + 64u) << 2u]) = ld_stream_u4_l256(src4, lane + 64u);
    }
    __syncwarp();
    return lead_b;
}

static __device__ __forceinline__ void gguf_q8_k_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& d)
{
    const uint32_t blk_off = lead_b + blk_in_w * 292u;
    d = __uint_as_float(smem_read_u32_align2(s_buf, blk_off));
    const uint4 qlo = smem_read_u4_align2(s_buf, blk_off + 4u + (g << 5u));
    const uint4 qhi = smem_read_u4_align2(s_buf, blk_off + 20u + (g << 5u));
    ql[0] = static_cast<int32_t>(qlo.x); ql[1] = static_cast<int32_t>(qlo.y);
    ql[2] = static_cast<int32_t>(qlo.z); ql[3] = static_cast<int32_t>(qlo.w);
    qh[0] = static_cast<int32_t>(qhi.x); qh[1] = static_cast<int32_t>(qhi.y);
    qh[2] = static_cast<int32_t>(qhi.z); qh[3] = static_cast<int32_t>(qhi.w);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q8_k(
    const GgufQ8K* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q8k[8][304];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);

        const GgufQ8K* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w + static_cast<size_t>(rr) * bpr;
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q8_k_stage4_smem(wr[r], b0, bpr, lane, s_q8k[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4];
                        float d;
                        gguf_q8_k_unpack_from_smem(s_q8k[warp], lead, blk_in_w, g, ql, qh, d);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), d * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int32_t ql[RPW][4], qh[RPW][4];
                float d[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_q8_k_stage4_smem(wr[r], b0, bpr, lane, s_q8k[warp]);
                    if (b_ok) gguf_q8_k_unpack_from_smem(s_q8k[warp], lead, blk_in_w, g, ql[r], qh[r], d[r]);
                    __syncwarp();
                }
                if (b_ok) {
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                        const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                        const float xsc  = sm.xsc[u][lane];
                        #pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            int dot = gguf_dp4a_4(ql[r][0], ql[r][1], ql[r][2], ql[r][3], x_lo);
                            dot = __dp4a(qh[r][0], x_hi.x, dot);
                            dot = __dp4a(qh[r][1], x_hi.y, dot);
                            dot = __dp4a(qh[r][2], x_hi.z, dot);
                            dot = __dp4a(qh[r][3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), d[r] * xsc, acc[r][u]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q8_k(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufQ8K*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_q8_k<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_q8_k<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_q8_k<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_q8_k<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* Shared 1-shot L2::256B prefetch helper for 50B..98B ultra-low-bit IQ superblocks (4 blocks <= 26 uint4s) */
template <size_t BLK_BYTES>
static __device__ __forceinline__ uint4 gguf_iq_prefetch4_l256(
    const uint8_t* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t& lead_b)
{
    static_assert(BLK_BYTES <= 112u, "4 blocks must fit in 32 uint4s");
    const uint32_t  n_blks = min(4u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + static_cast<size_t>(b0) * BLK_BYTES);
    const uintptr_t base_a = raw_a & ~15ULL;
    lead_b = static_cast<uint32_t>(raw_a - base_a);
    const uint32_t  n_u4   = (lead_b + n_blks * static_cast<uint32_t>(BLK_BYTES) + 15u) >> 4u;
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);
    return (lane < n_u4) ? ld_stream_u4_l256(src4, lane) : make_uint4(0u, 0u, 0u, 0u);
}

/* --- 2.6b IQ3_XXS (98B / 256 elems, 1 KiB SMEM grid) --- */
static __device__ __forceinline__ void gguf_iq3_xxs_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    const uint32_t* __restrict__ s_grid,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& sc)
{
    const uint32_t blk_off = lead_b + blk_in_w * 98u;
    const float    d       = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off));
    const uint32_t idx_w0  = smem_read_u32_align2(s_buf, blk_off + 2u + (g << 3u));
    const uint32_t idx_w1  = smem_read_u32_align2(s_buf, blk_off + 6u + (g << 3u));
    const uint32_t aux     = smem_read_u32_align2(s_buf, blk_off + 66u + (g << 2u));
    const uint32_t ls      = aux >> 28u;
    sc = d * (0.25f * static_cast<float>((ls << 1u) + 1u));

    const uint32_t sg0 = gguf_ksigns_iq2((aux >>  0u) & 127u);
    const uint32_t sg1 = gguf_ksigns_iq2((aux >>  7u) & 127u);
    const uint32_t sg2 = gguf_ksigns_iq2((aux >> 14u) & 127u);
    const uint32_t sg3 = gguf_ksigns_iq2((aux >> 21u) & 127u);
    ql[0] = gguf_iq3s_apply_signs(s_grid[(idx_w0 >>  0u) & 0xFFu], sg0);
    ql[1] = gguf_iq3s_apply_signs(s_grid[(idx_w0 >>  8u) & 0xFFu], sg0 >> 4u);
    ql[2] = gguf_iq3s_apply_signs(s_grid[(idx_w0 >> 16u) & 0xFFu], sg1);
    ql[3] = gguf_iq3s_apply_signs(s_grid[(idx_w0 >> 24u) & 0xFFu], sg1 >> 4u);
    qh[0] = gguf_iq3s_apply_signs(s_grid[(idx_w1 >>  0u) & 0xFFu], sg2);
    qh[1] = gguf_iq3s_apply_signs(s_grid[(idx_w1 >>  8u) & 0xFFu], sg2 >> 4u);
    qh[2] = gguf_iq3s_apply_signs(s_grid[(idx_w1 >> 16u) & 0xFFu], sg3);
    qh[3] = gguf_iq3s_apply_signs(s_grid[(idx_w1 >> 24u) & 0xFFu], sg3 >> 4u);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq3_xxs(
    const GgufIQ3XXS* __restrict__ w,
    const int8_t*     __restrict__ x_q8,
    const float*      __restrict__ x_sc,
    float*            __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_grid[256];
    __shared__ __align__(16) uint32_t s_iq[8][108];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        s_grid[tid] = kGgufIq3xxsGrid[tid];
        __syncthreads();

        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufIQ3XXS);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ3XXS)>(wr[r], b0, bpr, lane, lead[r]);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 27u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float sc;
                        gguf_iq3_xxs_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, sc);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ3XXS)>(wr[r], b0, bpr, lane, lead[r]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 27u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float sc;
                        gguf_iq3_xxs_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, sc);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                            dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq3_xxs(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufIQ3XXS*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq3_xxs<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq3_xxs<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq3_xxs<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq3_xxs<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* --- 2.6c IQ2_XXS (66B / 256 elems, 2 KiB SMEM grid) --- */
static __device__ __forceinline__ void gguf_iq2_xxs_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    const uint64_t* __restrict__ s_grid,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& sc)
{
    const uint32_t blk_off = lead_b + blk_in_w * 66u;
    const float    d       = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off));
    const uint32_t idx_w   = smem_read_u32_align2(s_buf, blk_off + 2u + (g << 3u));
    const uint32_t aux     = smem_read_u32_align2(s_buf, blk_off + 6u + (g << 3u));
    const uint32_t ls      = aux >> 28u;
    sc = d * (0.125f * static_cast<float>((ls << 1u) + 1u));

    const uint64_t g0 = s_grid[(idx_w >>  0u) & 0xFFu];
    const uint64_t g1 = s_grid[(idx_w >>  8u) & 0xFFu];
    const uint64_t g2 = s_grid[(idx_w >> 16u) & 0xFFu];
    const uint64_t g3 = s_grid[(idx_w >> 24u) & 0xFFu];
    const uint32_t sg0 = gguf_ksigns_iq2((aux >>  0u) & 127u);
    const uint32_t sg1 = gguf_ksigns_iq2((aux >>  7u) & 127u);
    const uint32_t sg2 = gguf_ksigns_iq2((aux >> 14u) & 127u);
    const uint32_t sg3 = gguf_ksigns_iq2((aux >> 21u) & 127u);
    ql[0] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g0),       sg0);
    ql[1] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g0 >> 32u), sg0 >> 4u);
    ql[2] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g1),       sg1);
    ql[3] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g1 >> 32u), sg1 >> 4u);
    qh[0] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g2),       sg2);
    qh[1] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g2 >> 32u), sg2 >> 4u);
    qh[2] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g3),       sg3);
    qh[3] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g3 >> 32u), sg3 >> 4u);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq2_xxs(
    const GgufIQ2XXS* __restrict__ w,
    const int8_t*     __restrict__ x_q8,
    const float*      __restrict__ x_sc,
    float*            __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint64_t s_grid[256];
    __shared__ __align__(16) uint32_t s_iq[8][76];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        s_grid[tid] = kGgufIq2xxsGrid[tid];
        __syncthreads();

        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufIQ2XXS);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ2XXS)>(wr[r], b0, bpr, lane, lead[r]);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 19u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float sc;
                        gguf_iq2_xxs_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, sc);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ2XXS)>(wr[r], b0, bpr, lane, lead[r]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 19u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float sc;
                        gguf_iq2_xxs_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, sc);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                            dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), sc * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq2_xxs(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufIQ2XXS*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_xxs<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_xxs<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_xxs<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_xxs<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* --- 2.6d IQ2_XS (74B / 256 elems, 4 KiB SMEM grid) --- */
static __device__ __forceinline__ void gguf_iq2_xs_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    const uint64_t* __restrict__ s_grid,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4],
    int32_t& s0, int32_t& s1, float& d_eff)
{
    const uint32_t blk_off = lead_b + blk_in_w * 74u;
    d_eff = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off)) * 0.125f;
    const uint32_t q_lo = smem_read_u32_align2(s_buf, blk_off + 2u + (g << 3u));
    const uint32_t q_hi = smem_read_u32_align2(s_buf, blk_off + 6u + (g << 3u));
    const uint32_t sc_off = blk_off + 66u + g;
    const uint32_t sc_b   = (s_buf[sc_off >> 2u] >> ((sc_off & 3u) << 3u)) & 0xFFu;
    s0 = static_cast<int32_t>(((sc_b & 15u) << 1u) + 1u);
    s1 = static_cast<int32_t>(((sc_b >> 4u) << 1u) + 1u);

    const uint32_t w0 = q_lo & 0xFFFFu, w1 = q_lo >> 16u;
    const uint32_t w2 = q_hi & 0xFFFFu, w3 = q_hi >> 16u;
    const uint64_t g0 = s_grid[w0 & 511u], g1 = s_grid[w1 & 511u];
    const uint64_t g2 = s_grid[w2 & 511u], g3 = s_grid[w3 & 511u];
    const uint32_t sg0 = gguf_ksigns_iq2(w0 >> 9u);
    const uint32_t sg1 = gguf_ksigns_iq2(w1 >> 9u);
    const uint32_t sg2 = gguf_ksigns_iq2(w2 >> 9u);
    const uint32_t sg3 = gguf_ksigns_iq2(w3 >> 9u);
    ql[0] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g0),       sg0);
    ql[1] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g0 >> 32u), sg0 >> 4u);
    ql[2] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g1),       sg1);
    ql[3] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g1 >> 32u), sg1 >> 4u);
    qh[0] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g2),       sg2);
    qh[1] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g2 >> 32u), sg2 >> 4u);
    qh[2] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g3),       sg3);
    qh[3] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g3 >> 32u), sg3 >> 4u);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq2_xs(
    const GgufIQ2XS* __restrict__ w,
    const int8_t*    __restrict__ x_q8,
    const float*     __restrict__ x_sc,
    float*           __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint64_t s_grid[512];
    __shared__ __align__(16) uint32_t s_iq[8][84];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        s_grid[tid]        = kGgufIq2xsGrid[tid];
        s_grid[tid + 256u] = kGgufIq2xsGrid[tid + 256u];
        __syncthreads();

        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufIQ2XS);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ2XS)>(wr[r], b0, bpr, lane, lead[r]);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 21u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4], s0, s1; float d_eff;
                        gguf_iq2_xs_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, s0, s1, d_eff);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        acc[r][0] = fmaf(static_cast<float>(s0 * dot_lo + s1 * dot_hi), d_eff * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ2XS)>(wr[r], b0, bpr, lane, lead[r]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 21u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4], s0, s1; float d_eff;
                        gguf_iq2_xs_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, s0, s1, d_eff);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(s0 * dot_lo + s1 * dot_hi), d_eff * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq2_xs(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufIQ2XS*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_xs<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_xs<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_xs<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_xs<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* --- 2.6e IQ2_S (82B / 256 elems, 8 KiB SMEM grid) --- */
static __device__ __forceinline__ void gguf_iq2_s_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    const uint64_t* __restrict__ s_grid,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4],
    int32_t& s0, int32_t& s1, float& d_eff)
{
    const uint32_t blk_off = lead_b + blk_in_w * 82u;
    d_eff = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off)) * 0.125f;
    const uint32_t idx_w   = smem_read_u32_align2(s_buf, blk_off + 2u + (g << 2u));
    const uint32_t signs_w = smem_read_u32_align2(s_buf, blk_off + 34u + (g << 2u));
    const uint32_t qh_off  = blk_off + 66u + g;
    const uint32_t qh_b    = (s_buf[qh_off >> 2u] >> ((qh_off & 3u) << 3u)) & 0xFFu;
    const uint32_t sc_off  = blk_off + 74u + g;
    const uint32_t sc_b    = (s_buf[sc_off >> 2u] >> ((sc_off & 3u) << 3u)) & 0xFFu;
    s0 = static_cast<int32_t>(((sc_b & 15u) << 1u) + 1u);
    s1 = static_cast<int32_t>(((sc_b >> 4u) << 1u) + 1u);

    const uint64_t g0 = s_grid[((idx_w >>  0u) & 0xFFu) | (((qh_b >> 0u) & 3u) << 8u)];
    const uint64_t g1 = s_grid[((idx_w >>  8u) & 0xFFu) | (((qh_b >> 2u) & 3u) << 8u)];
    const uint64_t g2 = s_grid[((idx_w >> 16u) & 0xFFu) | (((qh_b >> 4u) & 3u) << 8u)];
    const uint64_t g3 = s_grid[((idx_w >> 24u) & 0xFFu) | (((qh_b >> 6u) & 3u) << 8u)];
    ql[0] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g0),       signs_w >>  0u);
    ql[1] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g0 >> 32u), signs_w >>  4u);
    ql[2] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g1),       signs_w >>  8u);
    ql[3] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g1 >> 32u), signs_w >> 12u);
    qh[0] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g2),       signs_w >> 16u);
    qh[1] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g2 >> 32u), signs_w >> 20u);
    qh[2] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g3),       signs_w >> 24u);
    qh[3] = gguf_iq3s_apply_signs(static_cast<uint32_t>(g3 >> 32u), signs_w >> 28u);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq2_s(
    const GgufIQ2S* __restrict__ w,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint64_t s_grid[1024];
    __shared__ __align__(16) uint32_t s_iq[8][92];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        s_grid[tid]        = kGgufIq2sGrid[tid];
        s_grid[tid + 256u] = kGgufIq2sGrid[tid + 256u];
        s_grid[tid + 512u] = kGgufIq2sGrid[tid + 512u];
        s_grid[tid + 768u] = kGgufIq2sGrid[tid + 768u];
        __syncthreads();

        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufIQ2S);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ2S)>(wr[r], b0, bpr, lane, lead[r]);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 23u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4], s0, s1; float d_eff;
                        gguf_iq2_s_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, s0, s1, d_eff);
                        const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                        acc[r][0] = fmaf(static_cast<float>(s0 * dot_lo + s1 * dot_hi), d_eff * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ2S)>(wr[r], b0, bpr, lane, lead[r]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 23u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4], s0, s1; float d_eff;
                        gguf_iq2_s_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, s0, s1, d_eff);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            const int dot_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            const int dot_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                            acc[r][u] = fmaf(static_cast<float>(s0 * dot_lo + s1 * dot_hi), d_eff * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq2_s(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufIQ2S*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_s<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_s<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_s<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq2_s<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* --- 2.6f IQ1_S (50B / 256 elems, 4 KiB 16-bit packed trit SMEM grid!) --- */
static __device__ __forceinline__ void gguf_iq1_s_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    const uint16_t* __restrict__ s_grid16,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4],
    int32_t& sc_int, bool& neg_delta, float& d_eff)
{
    const uint32_t blk_off = lead_b + blk_in_w * 50u;
    d_eff = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off)) * 0.125f;
    const uint32_t idx_w = smem_read_u32_align2(s_buf, blk_off + 2u + (g << 2u));
    const uint32_t qh_w  = static_cast<uint32_t>(smem_read_u16_align2(s_buf, blk_off + 34u + (g << 1u)));
    sc_int    = static_cast<int32_t>((((qh_w >> 12u) & 7u) << 1u) + 1u);
    neg_delta = ((qh_w & 0x8000u) != 0u);

    gguf_iq1s_unpack16(s_grid16[((idx_w >>  0u) & 0xFFu) | (((qh_w >> 0u) & 7u) << 8u)], ql[0], ql[1]);
    gguf_iq1s_unpack16(s_grid16[((idx_w >>  8u) & 0xFFu) | (((qh_w >> 3u) & 7u) << 8u)], ql[2], ql[3]);
    gguf_iq1s_unpack16(s_grid16[((idx_w >> 16u) & 0xFFu) | (((qh_w >> 6u) & 7u) << 8u)], qh[0], qh[1]);
    gguf_iq1s_unpack16(s_grid16[((idx_w >> 24u) & 0xFFu) | (((qh_w >> 9u) & 7u) << 8u)], qh[2], qh[3]);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq1_s(
    const GgufIQ1S* __restrict__ w,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint16_t s_grid[2048];
    __shared__ __align__(16) uint32_t s_iq[8][60];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        reinterpret_cast<uint4*>(s_grid)[tid] = reinterpret_cast<const uint4*>(kGgufIq1sGrid16)[tid];
        __syncthreads();

        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufIQ1S);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ1S)>(wr[r], b0, bpr, lane, lead[r]);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                int sum_xq = 0;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi   = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc    = __ldg(&x_sc_m0[g32]);
                    sum_xq = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, x_lo)
                           + gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, x_hi);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 15u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4], sc_int; bool neg_d; float d_eff;
                        gguf_iq1_s_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, sc_int, neg_d, d_eff);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                        const int total = sc_int * ((dot << 3) + (neg_d ? -sum_xq : sum_xq));
                        acc[r][0] = fmaf(static_cast<float>(total), d_eff * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ1S)>(wr[r], b0, bpr, lane, lead[r]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 15u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4], sc_int; bool neg_d; float d_eff;
                        gguf_iq1_s_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, sc_int, neg_d, d_eff);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            const int sum_xq = gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, x_lo)
                                             + gguf_dp4a_4(0x01010101, 0x01010101, 0x01010101, 0x01010101, x_hi);
                            int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                            dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                            const int total = sc_int * ((dot << 3) + (neg_d ? -sum_xq : sum_xq));
                            acc[r][u] = fmaf(static_cast<float>(total), d_eff * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq1_s(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufIQ1S*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq1_s<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq1_s<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq1_s<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq1_s<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* --- 2.6g IQ1_M (56B / 256 elems, 4 KiB 16-bit packed trit SMEM grid!) --- */
static __device__ __forceinline__ void gguf_iq1_m_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    const uint16_t* __restrict__ s_grid16,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4],
    int32_t& s0, int32_t& s1, uint32_t& dmask4, float& d_eff)
{
    const uint32_t blk_off = lead_b + blk_in_w * 56u;
    const uint32_t sw01    = smem_read_u32_align2(s_buf, blk_off + 48u);
    const uint32_t sw23    = smem_read_u32_align2(s_buf, blk_off + 52u);
    const uint32_t u0 = sw01 & 0xFFFFu, u1 = sw01 >> 16u;
    const uint32_t u2 = sw23 & 0xFFFFu, u3 = sw23 >> 16u;
    const uint16_t dbits = static_cast<uint16_t>(
        (u0 >> 12u) | ((u1 >> 8u) & 0x00F0u) | ((u2 >> 4u) & 0x0F00u) | (u3 & 0xF000u));
    d_eff = fp16_bits_to_f32(dbits) * 0.125f;

    const uint32_t sw_g = static_cast<uint32_t>(smem_read_u16_align2(s_buf, blk_off + 48u + ((g >> 1u) << 1u)));
    const uint32_t sh_s = 6u * (g & 1u);
    s0 = static_cast<int32_t>((((sw_g >> sh_s) & 7u) << 1u) + 1u);
    s1 = static_cast<int32_t>((((sw_g >> (sh_s + 3u)) & 7u) << 1u) + 1u);

    const uint32_t idx_w = smem_read_u32_align2(s_buf, blk_off + (g << 2u));
    const uint32_t qh_w  = static_cast<uint32_t>(smem_read_u16_align2(s_buf, blk_off + 32u + (g << 1u)));
    dmask4 = ((qh_w >> 3u) & 1u) | (((qh_w >> 6u) & 2u)) | (((qh_w >> 9u) & 4u)) | (((qh_w >> 12u) & 8u));

    gguf_iq1s_unpack16(s_grid16[((idx_w >>  0u) & 0xFFu) | (((qh_w >>  0u) & 7u) << 8u)], ql[0], ql[1]);
    gguf_iq1s_unpack16(s_grid16[((idx_w >>  8u) & 0xFFu) | (((qh_w >>  4u) & 7u) << 8u)], ql[2], ql[3]);
    gguf_iq1s_unpack16(s_grid16[((idx_w >> 16u) & 0xFFu) | (((qh_w >>  8u) & 7u) << 8u)], qh[0], qh[1]);
    gguf_iq1s_unpack16(s_grid16[((idx_w >> 24u) & 0xFFu) | (((qh_w >> 12u) & 7u) << 8u)], qh[2], qh[3]);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_iq1_m(
    const GgufIQ1M* __restrict__ w,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint16_t s_grid[2048];
    __shared__ __align__(16) uint32_t s_iq[8][68];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        reinterpret_cast<uint4*>(s_grid)[tid] = reinterpret_cast<const uint4*>(kGgufIq1sGrid16)[tid];
        __syncthreads();

        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufIQ1M);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ1M)>(wr[r], b0, bpr, lane, lead[r]);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                int sm0 = 0, sm1 = 0, sm2 = 0, sm3 = 0;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                    sm0  = __dp4a(0x01010101, x_lo.x, 0) + __dp4a(0x01010101, x_lo.y, 0);
                    sm1  = __dp4a(0x01010101, x_lo.z, 0) + __dp4a(0x01010101, x_lo.w, 0);
                    sm2  = __dp4a(0x01010101, x_hi.x, 0) + __dp4a(0x01010101, x_hi.y, 0);
                    sm3  = __dp4a(0x01010101, x_hi.z, 0) + __dp4a(0x01010101, x_hi.w, 0);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 17u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4], s0, s1; uint32_t dm; float d_eff;
                        gguf_iq1_m_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, s0, s1, dm, d_eff);
                        const int d_lo = (gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo) << 3)
                                       + ((dm & 1u) ? -sm0 : sm0) + ((dm & 2u) ? -sm1 : sm1);
                        const int d_hi = (gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi) << 3)
                                       + ((dm & 4u) ? -sm2 : sm2) + ((dm & 8u) ? -sm3 : sm3);
                        acc[r][0] = fmaf(static_cast<float>(s0 * d_lo + s1 * d_hi), d_eff * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufIQ1M)>(wr[r], b0, bpr, lane, lead[r]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 17u) *reinterpret_cast<uint4*>(&s_iq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4], s0, s1; uint32_t dm; float d_eff;
                        gguf_iq1_m_unpack_from_smem(s_iq[warp], s_grid, lead[r], blk_in_w, g, ql, qh, s0, s1, dm, d_eff);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            const int sm0 = __dp4a(0x01010101, x_lo.x, 0) + __dp4a(0x01010101, x_lo.y, 0);
                            const int sm1 = __dp4a(0x01010101, x_lo.z, 0) + __dp4a(0x01010101, x_lo.w, 0);
                            const int sm2 = __dp4a(0x01010101, x_hi.x, 0) + __dp4a(0x01010101, x_hi.y, 0);
                            const int sm3 = __dp4a(0x01010101, x_hi.z, 0) + __dp4a(0x01010101, x_hi.w, 0);
                            const int d_lo = (gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo) << 3)
                                           + ((dm & 1u) ? -sm0 : sm0) + ((dm & 2u) ? -sm1 : sm1);
                            const int d_hi = (gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi) << 3)
                                           + ((dm & 4u) ? -sm2 : sm2) + ((dm & 8u) ? -sm3 : sm3);
                            acc[r][u] = fmaf(static_cast<float>(s0 * d_lo + s1 * d_hi), d_eff * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_iq1_m(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufIQ1M*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq1_m<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq1_m<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq1_m<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_iq1_m<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* IQ1_MX (56B / 256 elems, GGUF gtype=29 extended dynamic-scale IQ1_M wire format) */
inline cudaError_t launch_gguf_dp4a_iq1_mx(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    return launch_gguf_dp4a_iq1_m(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
}

/* --- 2.6h TQ1_0 (54B / 256 elems, base-3 packed ternary {-1,0,+1}, 128-bit .nc.L1::no_allocate!) --- */
static __device__ __forceinline__ int32_t gguf_tq1_0_unpack4(uint32_t w4, uint32_t p3) {
    const uint32_t t0 = (((((w4        & 0xFFu) * p3) & 0xFFu) * 3u) >> 8u) - 1u;
    const uint32_t t1 = ((((((w4 >>  8) & 0xFFu) * p3) & 0xFFu) * 3u) >> 8u) - 1u;
    const uint32_t t2 = ((((((w4 >> 16) & 0xFFu) * p3) & 0xFFu) * 3u) >> 8u) - 1u;
    const uint32_t t3 = ((((((w4 >> 24) & 0xFFu) * p3) & 0xFFu) * 3u) >> 8u) - 1u;
    return static_cast<int32_t>(
        (t0 & 0xFFu) | ((t1 & 0xFFu) << 8u) | ((t2 & 0xFFu) << 16u) | ((t3 & 0xFFu) << 24u));
}

static __device__ __forceinline__ void gguf_tq1_0_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& d_val)
{
    const uint32_t blk_off = lead_b + blk_in_w * 54u;
    d_val = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off + 52u));
    if (g < 5u) {
        const uint32_t p3 = (g == 0u) ? 1u : ((g == 1u) ? 3u : ((g == 2u) ? 9u : ((g == 3u) ? 27u : 81u)));
        const uint4 wlo = smem_read_u4_align2(s_buf, blk_off + 0u);
        const uint4 whi = smem_read_u4_align2(s_buf, blk_off + 16u);
        ql[0] = gguf_tq1_0_unpack4(wlo.x, p3); ql[1] = gguf_tq1_0_unpack4(wlo.y, p3);
        ql[2] = gguf_tq1_0_unpack4(wlo.z, p3); ql[3] = gguf_tq1_0_unpack4(wlo.w, p3);
        qh[0] = gguf_tq1_0_unpack4(whi.x, p3); qh[1] = gguf_tq1_0_unpack4(whi.y, p3);
        qh[2] = gguf_tq1_0_unpack4(whi.z, p3); qh[3] = gguf_tq1_0_unpack4(whi.w, p3);
    } else if (g == 5u) {
        const uint4 w16 = smem_read_u4_align2(s_buf, blk_off + 32u);
        ql[0] = gguf_tq1_0_unpack4(w16.x, 1u); ql[1] = gguf_tq1_0_unpack4(w16.y, 1u);
        ql[2] = gguf_tq1_0_unpack4(w16.z, 1u); ql[3] = gguf_tq1_0_unpack4(w16.w, 1u);
        qh[0] = gguf_tq1_0_unpack4(w16.x, 3u); qh[1] = gguf_tq1_0_unpack4(w16.y, 3u);
        qh[2] = gguf_tq1_0_unpack4(w16.z, 3u); qh[3] = gguf_tq1_0_unpack4(w16.w, 3u);
    } else if (g == 6u) {
        const uint4 w16 = smem_read_u4_align2(s_buf, blk_off + 32u);
        ql[0] = gguf_tq1_0_unpack4(w16.x, 9u);  ql[1] = gguf_tq1_0_unpack4(w16.y, 9u);
        ql[2] = gguf_tq1_0_unpack4(w16.z, 9u);  ql[3] = gguf_tq1_0_unpack4(w16.w, 9u);
        qh[0] = gguf_tq1_0_unpack4(w16.x, 27u); qh[1] = gguf_tq1_0_unpack4(w16.y, 27u);
        qh[2] = gguf_tq1_0_unpack4(w16.z, 27u); qh[3] = gguf_tq1_0_unpack4(w16.w, 27u);
    } else {
        const uint4 w16 = smem_read_u4_align2(s_buf, blk_off + 32u);
        const uint32_t qh4 = smem_read_u32_align2(s_buf, blk_off + 48u);
        ql[0] = gguf_tq1_0_unpack4(w16.x, 81u); ql[1] = gguf_tq1_0_unpack4(w16.y, 81u);
        ql[2] = gguf_tq1_0_unpack4(w16.z, 81u); ql[3] = gguf_tq1_0_unpack4(w16.w, 81u);
        qh[0] = gguf_tq1_0_unpack4(qh4, 1u);    qh[1] = gguf_tq1_0_unpack4(qh4, 3u);
        qh[2] = gguf_tq1_0_unpack4(qh4, 9u);    qh[3] = gguf_tq1_0_unpack4(qh4, 27u);
    }
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_tq1_0(
    const GgufTQ10* __restrict__ w,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_tq[8][64];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufTQ10);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufTQ10)>(wr[r], b0, bpr, lane, lead[r]);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 16u) *reinterpret_cast<uint4*>(&s_tq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float d_val;
                        gguf_tq1_0_unpack_from_smem(s_tq[warp], lead[r], blk_in_w, g, ql, qh, d_val);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), d_val * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufTQ10)>(wr[r], b0, bpr, lane, lead[r]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 16u) *reinterpret_cast<uint4*>(&s_tq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float d_val;
                        gguf_tq1_0_unpack_from_smem(s_tq[warp], lead[r], blk_in_w, g, ql, qh, d_val);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            dot = __dp4a(qh[0], x_hi.x, dot);
                            dot = __dp4a(qh[1], x_hi.y, dot);
                            dot = __dp4a(qh[2], x_hi.z, dot);
                            dot = __dp4a(qh[3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), d_val * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_tq1_0(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufTQ10*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_tq1_0<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_tq1_0<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_tq1_0<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_tq1_0<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* --- 2.6i TQ2_0 (66B / 256 elems, 2-bit packed ternary (q-1)*d, 128-bit .nc.L1::no_allocate!) --- */
static __device__ __forceinline__ int32_t gguf_tq2_0_unpack4(uint32_t w4, uint32_t sh) {
    const uint32_t u = (w4 >> sh) & 0x03030303u;
    return static_cast<int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
}

static __device__ __forceinline__ void gguf_tq2_0_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& d_val)
{
    const uint32_t blk_off = lead_b + blk_in_w * 66u;
    d_val = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off + 64u));
    const uint32_t q_base = (g >= 4u) ? 32u : 0u;
    const uint32_t sh     = (g & 3u) << 1u;
    const uint4 wlo = smem_read_u4_align2(s_buf, blk_off + q_base + 0u);
    const uint4 whi = smem_read_u4_align2(s_buf, blk_off + q_base + 16u);
    ql[0] = gguf_tq2_0_unpack4(wlo.x, sh); ql[1] = gguf_tq2_0_unpack4(wlo.y, sh);
    ql[2] = gguf_tq2_0_unpack4(wlo.z, sh); ql[3] = gguf_tq2_0_unpack4(wlo.w, sh);
    qh[0] = gguf_tq2_0_unpack4(whi.x, sh); qh[1] = gguf_tq2_0_unpack4(whi.y, sh);
    qh[2] = gguf_tq2_0_unpack4(whi.z, sh); qh[3] = gguf_tq2_0_unpack4(whi.w, sh);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_tq2_0(
    const GgufTQ20* __restrict__ w,
    const int8_t*   __restrict__ x_q8,
    const float*    __restrict__ x_sc,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_tq[8][76];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 8u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufTQ20);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufTQ20)>(wr[r], b0, bpr, lane, lead[r]);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 3u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 19u) *reinterpret_cast<uint4*>(&s_tq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float d_val;
                        gguf_tq2_0_unpack_from_smem(s_tq[warp], lead[r], blk_in_w, g, ql, qh, d_val);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), d_val * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 3u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_iq_prefetch4_l256<sizeof(GgufTQ20)>(wr[r], b0, bpr, lane, lead[r]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 19u) *reinterpret_cast<uint4*>(&s_tq[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float d_val;
                        gguf_tq2_0_unpack_from_smem(s_tq[warp], lead[r], blk_in_w, g, ql, qh, d_val);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            dot = __dp4a(qh[0], x_hi.x, dot);
                            dot = __dp4a(qh[1], x_hi.y, dot);
                            dot = __dp4a(qh[2], x_hi.z, dot);
                            dot = __dp4a(qh[3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), d_val * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_tq2_0(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 255u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufTQ20*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_tq2_0<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_tq2_0<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_tq2_0<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_tq2_0<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* --- 2.6j Q1_0 (18B / 128 elems, 1-bit binary {-d, +d}, 8 blocks/warp = 1024 elems/step, 128-bit .nc.L1::no_allocate!) --- */
static __device__ __forceinline__ int32_t gguf_q1_0_unpack4(uint32_t b4) {
    const uint32_t u = ((b4 & 1u) << 1u) | ((b4 & 2u) << 8u) |
                       ((b4 & 4u) << 15u) | ((b4 & 8u) << 22u);
    return static_cast<int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
}

static __device__ __forceinline__ uint4 gguf_q1_0_prefetch8_l256(
    const uint8_t* __restrict__ row_ptr,
    uint32_t b0, uint32_t bpr, uint32_t lane,
    uint32_t& lead_b)
{
    const uint32_t  n_blks = min(8u, bpr - b0);
    const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(row_ptr + static_cast<size_t>(b0) * sizeof(GgufQ10));
    const uintptr_t base_a = raw_a & ~15ULL;
    lead_b = static_cast<uint32_t>(raw_a - base_a);
    const uint32_t  n_u4   = (lead_b + n_blks * static_cast<uint32_t>(sizeof(GgufQ10)) + 15u) >> 4u;
    const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);
    return (lane < n_u4) ? ld_stream_u4_l256(src4, lane) : make_uint4(0u, 0u, 0u, 0u);
}

static __device__ __forceinline__ void gguf_q1_0_unpack_from_smem(
    const uint32_t* __restrict__ s_buf,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t g,
    int32_t (&ql)[4], int32_t (&qh)[4], float& d_val)
{
    const uint32_t blk_off = lead_b + blk_in_w * 18u;
    d_val = fp16_bits_to_f32(smem_read_u16_align2(s_buf, blk_off));
    const uint32_t bits32 = smem_read_u32_align2(s_buf, blk_off + 2u + (g << 2u));
    ql[0] = gguf_q1_0_unpack4(bits32 >>  0u);
    ql[1] = gguf_q1_0_unpack4(bits32 >>  4u);
    ql[2] = gguf_q1_0_unpack4(bits32 >>  8u);
    ql[3] = gguf_q1_0_unpack4(bits32 >> 12u);
    qh[0] = gguf_q1_0_unpack4(bits32 >> 16u);
    qh[1] = gguf_q1_0_unpack4(bits32 >> 20u);
    qh[2] = gguf_q1_0_unpack4(bits32 >> 24u);
    qh[3] = gguf_q1_0_unpack4(bits32 >> 28u);
}

template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 3 : (MB <= 8 ? 2 : 1))) void k_gguf_dp4a_q1_0(
    const GgufQ10* __restrict__ w,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 2u; /* 0..7 blocks per warp */
    const uint32_t g        = lane & 3u;  /* 0..3 groups of 32 per 128-elem block */
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) uint32_t s_q1[8][48];

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        const uint32_t bpr   = K >> 7u;
        const uint32_t n_g32 = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(GgufQ10);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        if constexpr (MB == 1) {
            const int32_t* x_i32_m0 = x_i32 + static_cast<size_t>(m0) * n_g32 * 8ULL;
            const float*   x_sc_m0  = x_sc  + static_cast<size_t>(m0) * n_g32;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 8u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_q1_0_prefetch8_l256(wr[r], b0, bpr, lane, lead[r]);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    const uint32_t g32 = (b << 2u) + g;
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32_m0 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_sc_m0[g32]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 11u) *reinterpret_cast<uint4*>(&s_q1[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float d_val;
                        gguf_q1_0_unpack_from_smem(s_q1[warp], lead[r], blk_in_w, g, ql, qh, d_val);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot);
                        dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot);
                        dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r][0] = fmaf(static_cast<float>(dot), d_val * xsc, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            __shared__ __align__(16) GgufB32Smem<MB> sm;
            gguf_b32_zero_unused<MB>(sm, m_cnt, tid);
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 8u) {
                gguf_b32_load_smem<MB>(sm, x_i32, x_sc, m0, m_cnt, n_g32, b0 << 2u, tid);
                __syncthreads();
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = gguf_q1_0_prefetch8_l256(wr[r], b0, bpr, lane, lead[r]);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 11u) *reinterpret_cast<uint4*>(&s_q1[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float d_val;
                        gguf_q1_0_unpack_from_smem(s_q1[warp], lead[r], blk_in_w, g, ql, qh, d_val);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const int4  x_lo = *reinterpret_cast<const int4*>(&sm.xq_lo[u][lane][0]);
                            const int4  x_hi = *reinterpret_cast<const int4*>(&sm.xq_hi[u][lane][0]);
                            const float xsc  = sm.xsc[u][lane];
                            int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            dot = __dp4a(qh[0], x_hi.x, dot);
                            dot = __dp4a(qh[1], x_hi.y, dot);
                            dot = __dp4a(qh[2], x_hi.z, dot);
                            dot = __dp4a(qh[3], x_hi.w, dot);
                            acc[r][u] = fmaf(static_cast<float>(dot), d_val * xsc, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_gguf_dp4a_q1_0(
    const void* w, const int8_t* x_q8, const float* x_sc, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 127u) != 0u || !w || !x_q8 || !x_sc || !y) return cudaErrorInvalidValue;
    const auto* wk = reinterpret_cast<const GgufQ10*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_q1_0<1, 4>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_q1_0<4, 2>, wk, x_q8, x_sc, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_q1_0<8, 2>, wk, x_q8, x_sc, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_gguf_dp4a_q1_0<16, 2>, wk, x_q8, x_sc, y, M, N, K);
}

/* ----------------------------------------------------------------------------
 * 2.7 Native sm_121a OCP MXFP6 e2m3 (6.25 bpw, 4+2 Split Bit-Plane) Decode GEMV
 *     - 32-elem block = 1B UE8M0 scale + 16B lo4 nibbles + 8B hi2 crumbs = 25B (6.25 bpw)
 *     - Exact OCP E2M3 64-level values (sign + 2b exp bias=1 + 3b mantissa: 0..7.5)
 *     - Exact FP32 activations (0 activation quant noise -> >= 10x lower L2 error vs MXFP4!)
 *     - 100% coalesced LDG.128.NA + L2::256B, +1B/+2B-unaligned safe, M=1..16+ Law-7 0-ULP!
 * ---------------------------------------------------------------------------- */

__host__ __device__ __forceinline__ float mxfp6_e2m3_code_to_f32(uint32_t q) {
    const uint32_t e = (q >> 3u) & 3u;
    const uint32_t m = q & 7u;
    const float mag = (e == 0u)
        ? (static_cast<float>(m) * 0.125f)
        : (static_cast<float>(8u + m) * static_cast<float>(1u << (e - 1u)) * 0.125f);
    return ((q & 32u) != 0u) ? -mag : mag;
}

__host__ __device__ __forceinline__ float mxfp6_ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return 0.0f;
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

inline void mxfp6_e2m3_quantize_block_host(const float* src32, Mxfp6E2m3Block* dst) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(src32[i]);
        if (a > amax) amax = a;
    }
    uint8_t e_byte = 127u;
    float inv_sc = 1.0f;
    if (amax == 0.0f) {
        e_byte = 0u;
        inv_sc = 0.0f;
    } else {
        const float raw = amax / 7.5f;
        uint32_t bits = 0u;
        std::memcpy(&bits, &raw, 4);
        int e = static_cast<int>((bits >> 23u) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) ++e;
        if (e < 0) e = 0;
        if (e > 254) e = 254;
        e_byte = static_cast<uint8_t>(e);
        inv_sc = 1.0f / mxfp6_ue8m0_to_f32(e_byte);
    }
    dst->e = e_byte;
    uint8_t q[32];
    for (int i = 0; i < 32; ++i) {
        const float v = src32[i] * inv_sc;
        const uint32_t sbit = (v < 0.0f) ? 32u : 0u;
        const float av = std::fabs(v);
        uint32_t best_c = 0u;
        float best_d = 1e30f;
        for (uint32_t c = 0u; c < 32u; ++c) {
            const float d = std::fabs(av - mxfp6_e2m3_code_to_f32(c));
            if (d < best_d) { best_d = d; best_c = c; }
        }
        q[i] = static_cast<uint8_t>(sbit | best_c);
    }
    for (int i = 0; i < 16; ++i) {
        dst->lo4[i] = static_cast<uint8_t>((q[i] & 0x0Fu) | ((q[i + 16] & 0x0Fu) << 4u));
    }
    for (int j = 0; j < 8; ++j) {
        dst->hi2[j] = static_cast<uint8_t>(
            ((q[j]      >> 4u) & 3u)
          | (((q[j + 8]  >> 4u) & 3u) << 2u)
          | (((q[j + 16] >> 4u) & 3u) << 4u)
          | (((q[j + 24] >> 4u) & 3u) << 6u));
    }
}

inline void mxfp6_e2m3_dequant_block_host(const Mxfp6E2m3Block* src, float* dst32) {
    const float sc = mxfp6_ue8m0_to_f32(src->e);
    for (int i = 0; i < 32; ++i) {
        const uint32_t lo = (i < 16) ? (src->lo4[i] & 0x0Fu) : (src->lo4[i - 16] >> 4u);
        const uint32_t hi = (src->hi2[i & 7] >> ((i >> 3) << 1)) & 3u;
        dst32[i] = mxfp6_e2m3_code_to_f32(lo | (hi << 4u)) * sc;
    }
}

static __device__ __forceinline__ void mxfp6_e2m3_unpack8_from_smem(
    const uint32_t* __restrict__ s_buf,
    const float*    __restrict__ s_lut,
    uint32_t lead_b, uint32_t blk_in_w, uint32_t sub,
    float (&w)[8], float& d)
{
    const uint32_t blk_off = lead_b + blk_in_w * 25u;
    const uint8_t  eb      = static_cast<uint8_t>((s_buf[blk_off >> 2u] >> ((blk_off & 3u) << 3u)) & 0xFFu);
    d = mxfp6_ue8m0_to_f32(eb);

    const uint2 lo_w  = smem_read_u2_align1(s_buf, blk_off + 1u + ((sub & 1u) << 3u));
    const uint2 hi_w  = smem_read_u2_align1(s_buf, blk_off + 17u);
    const uint32_t lo_sh = (sub & 2u) << 1u; /* 0 for sub=0,1; 4 for sub=2,3 */
    const uint32_t hi_sh = sub << 1u;        /* 0, 2, 4, 6 */
    const uint32_t q0 = ((lo_w.x >> lo_sh) & 0x0F0F0F0Fu) | (((hi_w.x >> hi_sh) & 0x03030303u) << 4u);
    const uint32_t q1 = ((lo_w.y >> lo_sh) & 0x0F0F0F0Fu) | (((hi_w.y >> hi_sh) & 0x03030303u) << 4u);

    w[0] = s_lut[(q0 >>  0u) & 63u];
    w[1] = s_lut[(q0 >>  8u) & 63u];
    w[2] = s_lut[(q0 >> 16u) & 63u];
    w[3] = s_lut[(q0 >> 24u) & 63u];
    w[4] = s_lut[(q1 >>  0u) & 63u];
    w[5] = s_lut[(q1 >>  8u) & 63u];
    w[6] = s_lut[(q1 >> 16u) & 63u];
    w[7] = s_lut[(q1 >> 24u) & 63u];
}

/* 16-block (400B = 26-lane coalesced LDG.128.NA.L2::256B burst!) MXFP6 e2m3 GEMV (0-ULP Law-7 M=1..16+) */
template <int MB, int RPW>
__global__ __launch_bounds__(256, (MB == 1 ? 4 : 2)) void k_mxfp6_e2m3_gemv(
    const Mxfp6E2m3Block* __restrict__ w,
    const float*          __restrict__ x,
    float*                __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 2u; /* 0..7 blocks per 8-block half-step */
    const uint32_t sub      = lane & 3u;  /* 0..3 -> 8 consecutive elements */
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0       = blockIdx.y * static_cast<uint32_t>(MB);
    __shared__ __align__(16) float    s_lut[64];
    __shared__ __align__(16) uint32_t s_stage[8][108]; /* 16 * 25 + 15 = 415B <= 26 uint4s = 104 u32 */

    if (blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N && m0 < M) {
        if (tid < 64u) s_lut[tid] = mxfp6_e2m3_code_to_f32(tid);
        __syncthreads();

        const uint32_t bpr   = K >> 5u;
        const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
        const auto*    w_u8  = reinterpret_cast<const uint8_t*>(w);

        const uint8_t* wr[RPW];
        float acc[RPW][MB];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
            wr[r] = w_u8 + static_cast<size_t>(rr) * bpr * sizeof(Mxfp6E2m3Block);
            #pragma unroll
            for (int u = 0; u < MB; ++u) acc[r][u] = 0.0f;
        }

        auto prefetch16 = [&](const uint8_t* rp, uint32_t b0, uint32_t& lead_b) -> uint4 {
            const uint32_t  n_blks = min(16u, bpr - b0);
            const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(rp + static_cast<size_t>(b0) * 25ULL);
            const uintptr_t base_a = raw_a & ~15ULL;
            lead_b = static_cast<uint32_t>(raw_a - base_a);
            const uint32_t  n_u4   = (lead_b + n_blks * 25u + 15u) >> 4u; /* <= 26 */
            const uint4*    src4   = reinterpret_cast<const uint4*>(base_a);
            return (lane < n_u4) ? ld_stream_u4_l256(src4, lane) : make_uint4(0u, 0u, 0u, 0u);
        };

        if constexpr (MB == 1) {
            const float* xm0 = x + static_cast<size_t>(m0) * K;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 16u) {
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = prefetch16(wr[r], b0, lead[r]);
                const uint32_t ba = b0 + blk_in_w;
                const uint32_t bb = b0 + 8u + blk_in_w;
                const bool ok_a = (ba < bpr);
                const bool ok_b = (bb < bpr);
                float4 xa0 = make_float4(0,0,0,0), xa1 = make_float4(0,0,0,0);
                float4 xb0 = make_float4(0,0,0,0), xb1 = make_float4(0,0,0,0);
                if (ok_a) {
                    const uint32_t kb = (ba << 5u) + (sub << 3u);
                    xa0 = __ldg(reinterpret_cast<const float4*>(xm0 + kb));
                    xa1 = __ldg(reinterpret_cast<const float4*>(xm0 + kb + 4u));
                }
                if (ok_b) {
                    const uint32_t kb = (bb << 5u) + (sub << 3u);
                    xb0 = __ldg(reinterpret_cast<const float4*>(xm0 + kb));
                    xb1 = __ldg(reinterpret_cast<const float4*>(xm0 + kb + 4u));
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 27u) *reinterpret_cast<uint4*>(&s_stage[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (ok_a) {
                        float wv[8], d;
                        mxfp6_e2m3_unpack8_from_smem(s_stage[warp], s_lut, lead[r], blk_in_w, sub, wv, d);
                        float dot = fmaf(wv[0], xa0.x, fmaf(wv[1], xa0.y, fmaf(wv[2], xa0.z, wv[3] * xa0.w)));
                        dot = fmaf(wv[4], xa1.x, fmaf(wv[5], xa1.y, fmaf(wv[6], xa1.z, fmaf(wv[7], xa1.w, dot))));
                        acc[r][0] = fmaf(dot, d, acc[r][0]);
                    }
                    if (ok_b) {
                        float wv[8], d;
                        mxfp6_e2m3_unpack8_from_smem(s_stage[warp], s_lut, lead[r], 8u + blk_in_w, sub, wv, d);
                        float dot = fmaf(wv[0], xb0.x, fmaf(wv[1], xb0.y, fmaf(wv[2], xb0.z, wv[3] * xb0.w)));
                        dot = fmaf(wv[4], xb1.x, fmaf(wv[5], xb1.y, fmaf(wv[6], xb1.z, fmaf(wv[7], xb1.w, dot))));
                        acc[r][0] = fmaf(dot, d, acc[r][0]);
                    }
                    __syncwarp();
                }
            }
        } else {
            /* 16-block (16x36 bank-conflict-free padded!) x staging -> 0 SMEM bank conflicts, 0-ULP Law-7! */
            __shared__ __align__(16) float s_x[MB][16][36];
            const uint32_t f4_i  = tid & 127u;    /* 128 float4s = 16 blocks x 8 float4s */
            const uint32_t f4_b  = f4_i >> 3u;    /* block 0..15 */
            const uint32_t f4_c  = (f4_i & 7u) << 2u; /* elem 0,4,8..28 */
            const uint32_t r_off = tid >> 7u;     /* 2 rows loaded per step across 256 threads */
            if (m_cnt < static_cast<uint32_t>(MB)) {
                for (uint32_t ub = m_cnt; ub < static_cast<uint32_t>(MB); ub += 2u) {
                    const uint32_t u = ub + r_off;
                    if (u < static_cast<uint32_t>(MB)) {
                        *reinterpret_cast<float4*>(&s_x[u][f4_b][f4_c]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
            const uint32_t x_sub = sub << 3u;
            for (uint32_t b0 = 0u; b0 < bpr; b0 += 16u) {
                uint4 v[RPW]; uint32_t lead[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) v[r] = prefetch16(wr[r], b0, lead[r]);

                const uint32_t gk = (b0 << 5u) + (f4_i << 2u);
                const bool k_ok = (gk < K);
                for (uint32_t ub = 0u; ub < m_cnt; ub += 2u) {
                    const uint32_t u = ub + r_off;
                    if (u < m_cnt) {
                        *reinterpret_cast<float4*>(&s_x[u][f4_b][f4_c]) = k_ok
                            ? __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + u) * K + gk))
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
                __syncthreads();

                const bool ok_a = (b0 + blk_in_w < bpr);
                const bool ok_b = (b0 + 8u + blk_in_w < bpr);
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (lane < 27u) *reinterpret_cast<uint4*>(&s_stage[warp][lane << 2u]) = v[r];
                    __syncwarp();
                    if (ok_a) {
                        float wv[8], d;
                        mxfp6_e2m3_unpack8_from_smem(s_stage[warp], s_lut, lead[r], blk_in_w, sub, wv, d);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const float4 xa = *reinterpret_cast<const float4*>(&s_x[u][blk_in_w][x_sub]);
                            const float4 xb = *reinterpret_cast<const float4*>(&s_x[u][blk_in_w][x_sub + 4u]);
                            float dot = fmaf(wv[0], xa.x, fmaf(wv[1], xa.y, fmaf(wv[2], xa.z, wv[3] * xa.w)));
                            dot = fmaf(wv[4], xb.x, fmaf(wv[5], xb.y, fmaf(wv[6], xb.z, fmaf(wv[7], xb.w, dot))));
                            acc[r][u] = fmaf(dot, d, acc[r][u]);
                        }
                    }
                    if (ok_b) {
                        float wv[8], d;
                        mxfp6_e2m3_unpack8_from_smem(s_stage[warp], s_lut, lead[r], 8u + blk_in_w, sub, wv, d);
                        #pragma unroll
                        for (int u = 0; u < MB; ++u) {
                            const float4 xa = *reinterpret_cast<const float4*>(&s_x[u][8u + blk_in_w][x_sub]);
                            const float4 xb = *reinterpret_cast<const float4*>(&s_x[u][8u + blk_in_w][x_sub + 4u]);
                            float dot = fmaf(wv[0], xa.x, fmaf(wv[1], xa.y, fmaf(wv[2], xa.z, wv[3] * xa.w)));
                            dot = fmaf(wv[4], xb.x, fmaf(wv[5], xb.y, fmaf(wv[6], xb.z, fmaf(wv[7], xb.w, dot))));
                            acc[r][u] = fmaf(dot, d, acc[r][u]);
                        }
                    }
                    __syncwarp();
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t out_row = row0 + static_cast<uint32_t>(r);
            if (out_row < N) {
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (static_cast<uint32_t>(u) < m_cnt) {
                        const float sum = warp_sum_f32(acc[r][u]);
                        if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + out_row] = sum;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_mxfp6_e2m3_gemv(
    const void* w,
    const float* x,
    float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u || !w || !x || !y) return cudaErrorInvalidValue;
    const auto* wm = reinterpret_cast<const Mxfp6E2m3Block*>(w);
    if (M == 1u)       return be_launch_pdl(stream, dim3((N + 31u) >> 5u, 1u), dim3(256u), 0, enable_pdl, k_mxfp6_e2m3_gemv<1, 4>, wm, x, y, M, N, K);
    else if (M <= 4u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_mxfp6_e2m3_gemv<4, 2>, wm, x, y, M, N, K);
    else if (M <= 8u)  return be_launch_pdl(stream, dim3((N + 15u) >> 4u, 1u), dim3(256u), 0, enable_pdl, k_mxfp6_e2m3_gemv<8, 2>, wm, x, y, M, N, K);
    else               return be_launch_pdl(stream, dim3((N + 15u) >> 4u, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl, k_mxfp6_e2m3_gemv<16, 2>, wm, x, y, M, N, K);
}

/* Law-7 0-ULP SpecDec Verify Dispatchers for GGUF Core (Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/IQ4_XS)
 * and GGUF Ext (Q2_K/Q3_K/IQ1_M/IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/TQ1_0/TQ2_0/Q1_0)
 * + Strata NVMe Extended GGUF Slot Descriptor (`BE_EXP_CODEC_GGUF_EXT`). */
inline cudaError_t launch_gguf_core_verify_mb(
    uint32_t gguf_kind, const void* w,
    const int8_t* x_q8, const float* x_sc, const float* x_sum, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || M > 16u) return cudaErrorInvalidValue;
    switch (gguf_kind) {
        case 12u: return launch_gguf_dp4a_q4_k(w, x_q8, x_sc, x_sum, y, M, N, K, stream, enable_pdl);
        case 13u: return launch_gguf_dp4a_q5_k(w, x_q8, x_sc, x_sum, y, M, N, K, stream, enable_pdl);
        case 14u: return launch_gguf_dp4a_q6_k(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 8u:  return launch_gguf_dp4a_q8_0(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 2u:  return launch_gguf_dp4a_q4_0(w, x_q8, x_sc, x_sum, y, M, N, K, stream, enable_pdl);
        case 23u: return launch_gguf_dp4a_iq4_xs(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 20u: return launch_gguf_dp4a_iq4_nl(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        default:  return cudaErrorInvalidValue;
    }
}

inline cudaError_t launch_gguf_ext_verify_mb(
    uint32_t gguf_kind, const void* w, const BeIqGrids* iq_grids,
    const int8_t* x_q8, const float* x_sc, const float* x_sum, float* y,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    (void)iq_grids;
    if (M == 0u || M > 16u) return cudaErrorInvalidValue;
    switch (gguf_kind) {
        case 10u: return launch_gguf_dp4a_q2_k(w, x_q8, x_sc, x_sum, y, M, N, K, stream, enable_pdl);
        case 11u: return launch_gguf_dp4a_q3_k(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 16u: return launch_gguf_dp4a_iq2_xxs(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 17u: return launch_gguf_dp4a_iq2_xs(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 18u: return launch_gguf_dp4a_iq3_xxs(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 19u: return launch_gguf_dp4a_iq1_s(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 21u: return launch_gguf_dp4a_iq3_s(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 22u: return launch_gguf_dp4a_iq2_s(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 29u: return launch_gguf_dp4a_iq1_m(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 34u: return launch_gguf_dp4a_tq1_0(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 35u: return launch_gguf_dp4a_tq2_0(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        case 40u: return launch_gguf_dp4a_q1_0(w, x_q8, x_sc, y, M, N, K, stream, enable_pdl);
        default:  return cudaErrorInvalidValue;
    }
}

inline constexpr size_t strata_iq_gguf_ext_slot_bytes(uint32_t N, uint32_t K, uint32_t blk_elems, uint32_t blk_bytes) noexcept {
    const size_t bpr = (blk_elems > 0u) ? ((static_cast<size_t>(K) + blk_elems - 1ULL) / blk_elems) : 0ULL;
    const size_t raw = static_cast<size_t>(N) * bpr * blk_bytes;
    return (raw + 255ULL) & ~255ULL;
}

} // namespace bloodengine::spark::gguf_dp4a

/* ============================================================================
 * SUBSYSTEM 3 (Wave 26C): Zero-Sync Native 3D GGUF MoE Engine
 *   - Supports ALL 17 production GGUF MoE codecs (Q4_K..IQ1_M, Q4_0..MXFP4)
 *   - M=1..16: 0-sync GPU-routed DP4A (Law-7 0-ULP, CUDA-Graph safe!)
 *   - M>=17:   0-sync GPU-planned Grouped BF16 Tensor-Core Prefill (mma.m16n8k16)
 *   - 0 warnings, 0 B stack frame, 0 B register spills across sm_100a..sm_121a!
 * ============================================================================ */
namespace bloodengine::spark::gguf_moe {

using namespace bloodengine::spark::exl3_gguf_detail;
using namespace bloodengine::spark::gguf_dp4a;

enum GgufMoeCodecId : uint32_t {
    GMOE_NONE    = 0u,
    GMOE_Q4_K    = 1u,
    GMOE_Q5_K    = 2u,
    GMOE_Q6_K    = 3u,
    GMOE_Q2_K    = 4u,
    GMOE_Q3_K    = 5u,
    GMOE_IQ4_XS  = 6u,
    GMOE_IQ3_S   = 7u,
    GMOE_IQ3_XXS = 8u,
    GMOE_IQ2_S   = 9u,
    GMOE_IQ2_XS  = 10u,
    GMOE_IQ2_XXS = 11u,
    GMOE_IQ1_S   = 12u,
    GMOE_IQ1_M   = 13u,
    GMOE_Q4_0    = 14u,
    GMOE_Q8_0    = 15u,
    GMOE_IQ4_NL  = 16u,
    GMOE_MXFP4   = 17u,
};

struct GgufMoeProj {
    const uint8_t* d_w          = nullptr; /* contiguous [E_loc, N, row_bytes] */
    size_t         expert_bytes = 0u;
    uint32_t       E_loc        = 0u;
    uint32_t       N            = 0u;
    uint32_t       K            = 0u;
    uint32_t       codec        = GMOE_NONE;
    const uint8_t* const* d_tab = nullptr; /* optional [E_loc] address of each expert; replaces d_w + e * expert_bytes */
};

struct GgufMoeScratch {
    float*    d_gate        = nullptr; size_t cap_gate = 0u;
    float*    d_up          = nullptr; size_t cap_up   = 0u;
    float*    d_act_f32     = nullptr; size_t cap_act  = 0u;
    float*    d_down_slots  = nullptr; size_t cap_dn   = 0u;
    int8_t*   d_act_q8      = nullptr; size_t cap_aq8  = 0u;
    float*    d_act_sc      = nullptr; size_t cap_asc  = 0u;
    float*    d_act_sum     = nullptr; size_t cap_asum = 0u;
    int32_t*  d_sorted_tok  = nullptr;
    int32_t*  d_sorted_slot = nullptr; size_t cap_sort = 0u;
    int32_t*  d_tile_exp    = nullptr;
    uint32_t* d_tile_m0     = nullptr;
    uint32_t* d_tile_mc     = nullptr; size_t cap_tile = 0u;
    uint32_t* d_num_tiles   = nullptr;

    bool ensure(uint32_t M, uint32_t top_k, uint32_t I, uint32_t H, uint32_t E_loc) {
        const size_t slots = static_cast<size_t>(M) * top_k;
        auto grow_f = [](float*& p, size_t& c, size_t n) -> bool {
            if (n <= c && p) return true;
            if (p) { cudaFree(p); p = nullptr; c = 0u; }
            if (cudaMalloc(&p, std::max<size_t>(n, 1u) * sizeof(float)) != cudaSuccess) return false;
            c = n; return true;
        };
        auto grow_i8 = [](int8_t*& p, size_t& c, size_t n) -> bool {
            if (n <= c && p) return true;
            if (p) { cudaFree(p); p = nullptr; c = 0u; }
            if (cudaMalloc(&p, std::max<size_t>(n, 1u)) != cudaSuccess) return false;
            c = n; return true;
        };
        if (!grow_f(d_gate,       cap_gate, slots * I)) return false;
        if (!grow_f(d_up,         cap_up,   slots * I)) return false;
        if (!grow_f(d_act_f32,    cap_act,  slots * I)) return false;
        if (!grow_f(d_down_slots, cap_dn,   slots * H)) return false;
        const size_t n_g32 = slots * ((I + 31u) >> 5u);
        if (!grow_i8(d_act_q8,  cap_aq8,  n_g32 * 32ULL)) return false;
        if (!grow_f(d_act_sc,   cap_asc,  n_g32)) return false;
        if (!grow_f(d_act_sum,  cap_asum, n_g32)) return false;
        if (slots > cap_sort) {
            if (d_sorted_tok)  cudaFree(d_sorted_tok);
            if (d_sorted_slot) cudaFree(d_sorted_slot);
            d_sorted_tok = d_sorted_slot = nullptr; cap_sort = 0u;
            if (cudaMalloc(&d_sorted_tok,  slots * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_sorted_slot, slots * sizeof(int32_t)) != cudaSuccess) return false;
            cap_sort = slots;
        }
        const size_t max_tiles = (slots >> 6u) + E_loc + 8u;
        if (max_tiles > cap_tile) {
            if (d_tile_exp) cudaFree(d_tile_exp);
            if (d_tile_m0)  cudaFree(d_tile_m0);
            if (d_tile_mc)  cudaFree(d_tile_mc);
            d_tile_exp = nullptr; d_tile_m0 = d_tile_mc = nullptr; cap_tile = 0u;
            if (cudaMalloc(&d_tile_exp, max_tiles * sizeof(int32_t))  != cudaSuccess ||
                cudaMalloc(&d_tile_m0,  max_tiles * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_tile_mc,  max_tiles * sizeof(uint32_t)) != cudaSuccess) return false;
            cap_tile = max_tiles;
        }
        if (!d_num_tiles && cudaMalloc(&d_num_tiles, sizeof(uint32_t)) != cudaSuccess) return false;
        return true;
    }

    void free_gpu() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_gate); cf(d_up); cf(d_act_f32); cf(d_down_slots);
        cf(d_act_q8); cf(d_act_sc); cf(d_act_sum);
        cf(d_sorted_tok); cf(d_sorted_slot);
        cf(d_tile_exp); cf(d_tile_m0); cf(d_tile_mc); cf(d_num_tiles);
        cap_gate = cap_up = cap_act = cap_dn = cap_aq8 = cap_asc = cap_asum = cap_sort = cap_tile = 0u;
    }
};

__device__ __forceinline__ uint32_t gmoe_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out = 0u;
    memcpy(&out, &v, 4u);
    return out;
}

__device__ __forceinline__ void gmoe_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void gmoe_ldmatrix_x2(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void gmoe_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void gmoe_store_i8x4_bf16(
    uint16_t* dst, int32_t q4, float sc, float bias)
{
    const float f0 = fmaf(static_cast<float>(static_cast<int8_t>( q4        & 0xFF)), sc, bias);
    const float f1 = fmaf(static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFF)), sc, bias);
    const float f2 = fmaf(static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFF)), sc, bias);
    const float f3 = fmaf(static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFF)), sc, bias);
    *reinterpret_cast<uint32_t*>(dst + 0u) = gmoe_pack_bf16x2(f0, f1);
    *reinterpret_cast<uint32_t*>(dst + 2u) = gmoe_pack_bf16x2(f2, f3);
}

__device__ __forceinline__ void gmoe_store_u8x4_bf16(
    uint16_t* dst, int32_t q4, float sc, float bias)
{
    const uint32_t u = static_cast<uint32_t>(q4);
    const float f0 = fmaf(static_cast<float>( u         & 0xFFu), sc, bias);
    const float f1 = fmaf(static_cast<float>((u >>  8u) & 0xFFu), sc, bias);
    const float f2 = fmaf(static_cast<float>((u >> 16u) & 0xFFu), sc, bias);
    const float f3 = fmaf(static_cast<float>((u >> 24u) & 0xFFu), sc, bias);
    *reinterpret_cast<uint32_t*>(dst + 0u) = gmoe_pack_bf16x2(f0, f1);
    *reinterpret_cast<uint32_t*>(dst + 2u) = gmoe_pack_bf16x2(f2, f3);
}

template <uint32_t CODEC>
struct GmoeCodecTraits {
    static constexpr uint32_t kBlkBytes =
        (CODEC == GMOE_Q4_K)    ? 144u :
        (CODEC == GMOE_Q5_K)    ? 176u :
        (CODEC == GMOE_Q6_K)    ? 210u :
        (CODEC == GMOE_Q2_K)    ?  84u :
        (CODEC == GMOE_Q3_K)    ? 110u :
        (CODEC == GMOE_IQ4_XS)  ? 136u :
        (CODEC == GMOE_IQ3_S)   ? 110u :
        (CODEC == GMOE_IQ3_XXS) ?  98u :
        (CODEC == GMOE_IQ2_S)   ?  82u :
        (CODEC == GMOE_IQ2_XS)  ?  74u :
        (CODEC == GMOE_IQ2_XXS) ?  66u :
        (CODEC == GMOE_IQ1_S)   ?  50u :
        (CODEC == GMOE_IQ1_M)   ?  56u :
        (CODEC == GMOE_Q4_0)    ?  18u :
        (CODEC == GMOE_Q8_0)    ?  34u :
        (CODEC == GMOE_IQ4_NL)  ?  18u : 17u;
    static constexpr uint32_t kStage4Words = (((4u * kBlkBytes + 31u) >> 4u) << 2u) + 4u;
    static constexpr uint32_t kStage1Words = (((kBlkBytes + 31u) >> 4u) << 2u) + 4u;
    static constexpr uint32_t kStage4U4    = (4u * kBlkBytes + 30u) >> 4u;
};

template <uint32_t CODEC> struct GmoeGridSmem { uint32_t dummy[1]; };
template <> struct GmoeGridSmem<GMOE_IQ3_S>   { uint32_t g[512];  };
template <> struct GmoeGridSmem<GMOE_IQ3_XXS> { uint32_t g[256];  };
template <> struct GmoeGridSmem<GMOE_IQ2_S>   { uint64_t g[1024]; };
template <> struct GmoeGridSmem<GMOE_IQ2_XS>  { uint64_t g[512];  };
template <> struct GmoeGridSmem<GMOE_IQ2_XXS> { uint64_t g[256];  };
template <> struct GmoeGridSmem<GMOE_IQ1_S>   { uint16_t g[2048]; };
template <> struct GmoeGridSmem<GMOE_IQ1_M>   { uint16_t g[2048]; };

template <uint32_t CODEC, uint32_t NTHREADS>
static __device__ __forceinline__ void gmoe_load_grid(GmoeGridSmem<CODEC>& sm, uint32_t tid) {
    if constexpr (CODEC == GMOE_IQ3_S) {
        for (uint32_t i = tid; i < 512u; i += NTHREADS) sm.g[i] = kGgufIq3sGrid[i];
    } else if constexpr (CODEC == GMOE_IQ3_XXS) {
        for (uint32_t i = tid; i < 256u; i += NTHREADS) sm.g[i] = kGgufIq3xxsGrid[i];
    } else if constexpr (CODEC == GMOE_IQ2_S) {
        for (uint32_t i = tid; i < 1024u; i += NTHREADS) sm.g[i] = kGgufIq2sGrid[i];
    } else if constexpr (CODEC == GMOE_IQ2_XS) {
        for (uint32_t i = tid; i < 512u; i += NTHREADS) sm.g[i] = kGgufIq2xsGrid[i];
    } else if constexpr (CODEC == GMOE_IQ2_XXS) {
        for (uint32_t i = tid; i < 256u; i += NTHREADS) sm.g[i] = kGgufIq2xxsGrid[i];
    } else if constexpr (CODEC == GMOE_IQ1_S || CODEC == GMOE_IQ1_M) {
        for (uint32_t i = tid; i < 256u; i += NTHREADS) {
            reinterpret_cast<uint4*>(sm.g)[i] = reinterpret_cast<const uint4*>(kGgufIq1sGrid16)[i];
        }
    }
    __syncthreads();
}

/* --- 3.1 M=1..16 Zero-Sync GPU-Routed DP4A MoE Kernels (Block-256 & Block-32, Law-7 0-ULP!) --- */
template <uint32_t CODEC, int RPW>
__global__ __launch_bounds__(256, 3) void k_gmoe_dp4a_b256_pdl(
    const uint8_t* __restrict__ w_base,
    size_t         expert_bytes,
    const uint8_t* const* __restrict__ w_tab, /* nullable */
    const int32_t* __restrict__ top_ids, /* [M * top_k] */
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    const float*   __restrict__ x_sum,   /* nullable for non-min codecs */
    float*         __restrict__ y_slots, /* [M * top_k, N] */
    uint32_t M, uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t ep_start, uint32_t ep_end, uint32_t x_is_slot)
{
    BE_PDL_ENTRY();
    constexpr uint32_t kBlkBytes = GmoeCodecTraits<CODEC>::kBlkBytes;
    constexpr uint32_t kWds      = GmoeCodecTraits<CODEC>::kStage4Words;
    constexpr uint32_t kU4Lim    = GmoeCodecTraits<CODEC>::kStage4U4;

    __shared__ __align__(16) GmoeGridSmem<CODEC> s_grid;
    __shared__ __align__(16) uint32_t s_buf[8][kWds];

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t blk_in_w = lane >> 3u;
    const uint32_t g        = lane & 7u;
    const uint32_t row0     = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t slot     = blockIdx.y;
    const uint32_t n_slots  = M * top_k;

    if (slot < n_slots && blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N) {
        const int32_t eid = top_ids[slot];
        if (eid < static_cast<int32_t>(ep_start) || eid >= static_cast<int32_t>(ep_end)) {
            if (lane == 0u) {
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t out_r = row0 + static_cast<uint32_t>(r);
                    if (out_r < N) y_slots[static_cast<size_t>(slot) * N + out_r] = 0.0f;
                }
            }
        } else {
            gmoe_load_grid<CODEC, 256u>(s_grid, tid);
            const uint32_t le    = static_cast<uint32_t>(eid) - ep_start;
            const uint32_t x_idx = x_is_slot ? slot : (slot / top_k);
            const uint32_t bpr   = K >> 8u;
            const uint32_t n_g32 = K >> 5u;
            const uint8_t* w_exp = w_tab ? w_tab[le] : w_base + static_cast<size_t>(le) * expert_bytes;
            const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8) + static_cast<size_t>(x_idx) * n_g32 * 8ULL;
            const float*   x_scm = x_sc  + static_cast<size_t>(x_idx) * n_g32;
            const float*   x_smm = x_sum ? (x_sum + static_cast<size_t>(x_idx) * n_g32) : nullptr;

            const uint8_t* wr[RPW];
            float acc[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
                wr[r] = w_exp + static_cast<size_t>(rr) * bpr * kBlkBytes;
                acc[r] = 0.0f;
            }

            for (uint32_t b0 = 0u; b0 < bpr; b0 += 4u) {
                const uint32_t b = b0 + blk_in_w;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc_lo = 0.0f, xsc_hi = 0.0f, xsum_lo = 0.0f, xsum_hi = 0.0f;
                int sm0 = 0, sm1 = 0, sm2 = 0, sm3 = 0;

                if constexpr (CODEC == GMOE_Q4_K || CODEC == GMOE_Q5_K) {
                    const uint32_t grp  = g >> 1u;
                    const uint32_t half = g & 1u;
                    if (b_ok) {
                        const uint32_t g32_lo = (b << 3u) + (grp << 1u);
                        const uint32_t g32_hi = g32_lo + 1u;
                        x_lo    = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(g32_lo) * 8ULL + (half << 2u)));
                        x_hi    = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(g32_hi) * 8ULL + (half << 2u)));
                        xsc_lo  = __ldg(&x_scm[g32_lo]);
                        xsc_hi  = __ldg(&x_scm[g32_hi]);
                        xsum_lo = x_smm ? __ldg(&x_smm[g32_lo]) : 0.0f;
                        xsum_hi = x_smm ? __ldg(&x_smm[g32_hi]) : 0.0f;
                    }
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        uint32_t lead = 0u;
                        if constexpr (CODEC == GMOE_Q4_K) {
                            lead = gguf_q4_k_stage4_smem(reinterpret_cast<const GgufQ4K*>(wr[r]), b0, bpr, lane, s_buf[warp]);
                        } else {
                            lead = gguf_q5_k_stage4_smem(reinterpret_cast<const GgufQ5K*>(wr[r]), b0, bpr, lane, s_buf[warp]);
                        }
                        if (b_ok) {
                            int32_t ql[4], qh[4]; float sc0, sc1, mn0, mn1;
                            if constexpr (CODEC == GMOE_Q4_K) {
                                gguf_q4_k_unpack_from_smem(s_buf[warp], lead, blk_in_w, g, grp, half, ql, qh, sc0, sc1, mn0, mn1);
                            } else {
                                gguf_q5_k_unpack_from_smem(s_buf[warp], lead, blk_in_w, g, grp, half, ql, qh, sc0, sc1, mn0, mn1);
                            }
                            const int dlo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            const int dhi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                            acc[r] = fmaf(sc0 * xsc_lo, static_cast<float>(dlo), fmaf(mn0, xsum_lo, acc[r]));
                            acc[r] = fmaf(sc1 * xsc_hi, static_cast<float>(dhi), fmaf(mn1, xsum_hi, acc[r]));
                        }
                        __syncwarp();
                    }
                } else if constexpr (CODEC == GMOE_Q6_K) {
                    const uint32_t h = g >> 2u, pair = (g >> 1u) & 1u, is = g & 1u;
                    if (b_ok) {
                        const uint32_t g32_lo = (b << 3u) + (h << 2u) + pair;
                        const uint32_t g32_hi = g32_lo + 2u;
                        x_lo   = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(g32_lo) * 8ULL + (is << 2u)));
                        x_hi   = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(g32_hi) * 8ULL + (is << 2u)));
                        xsc_lo = __ldg(&x_scm[g32_lo]);
                        xsc_hi = __ldg(&x_scm[g32_hi]);
                    }
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        const uint32_t lead = gguf_q6_k_stage4_smem(reinterpret_cast<const GgufQ6K*>(wr[r]), b0, bpr, lane, s_buf[warp]);
                        if (b_ok) {
                            int32_t ql[4], qh[4]; float sc0, sc1;
                            gguf_q6_k_unpack_from_smem(s_buf[warp], lead + blk_in_w * 210u, g, h, pair, is, ql, qh, sc0, sc1);
                            const int dlo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                            const int dhi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                            acc[r] = fmaf(sc0 * xsc_lo, static_cast<float>(dlo), acc[r]);
                            acc[r] = fmaf(sc1 * xsc_hi, static_cast<float>(dhi), acc[r]);
                        }
                        __syncwarp();
                    }
                } else {
                    /* All g32-contiguous 256-elem codecs: Q2_K, Q3_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S/XS/XXS, IQ1_S/M */
                    if (b_ok) {
                        const uint32_t g32 = (b << 3u) + g;
                        x_lo   = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(g32) * 8ULL));
                        x_hi   = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(g32) * 8ULL + 4ULL));
                        xsc_lo = __ldg(&x_scm[g32]);
                        if constexpr (CODEC == GMOE_Q2_K || CODEC == GMOE_IQ1_S || CODEC == GMOE_IQ1_M) {
                            sm0 = __dp4a(0x01010101, x_lo.x, 0) + __dp4a(0x01010101, x_lo.y, 0);
                            sm1 = __dp4a(0x01010101, x_lo.z, 0) + __dp4a(0x01010101, x_lo.w, 0);
                            sm2 = __dp4a(0x01010101, x_hi.x, 0) + __dp4a(0x01010101, x_hi.y, 0);
                            sm3 = __dp4a(0x01010101, x_hi.z, 0) + __dp4a(0x01010101, x_hi.w, 0);
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        uint32_t lead = 0u;
                        if constexpr (CODEC == GMOE_IQ4_XS) {
                            lead = gguf_iq4_xs_stage4_smem(reinterpret_cast<const GgufIQ4XS*>(wr[r]), b0, bpr, lane, s_buf[warp]);
                        } else if constexpr (CODEC == GMOE_Q2_K || CODEC == GMOE_Q3_K || CODEC == GMOE_IQ3_S) {
                            lead = gguf_b256_stage4_smem_1shot<kBlkBytes>(wr[r], b0, bpr, lane, s_buf[warp]);
                        } else {
                            const uint4 v = gguf_iq_prefetch4_l256<kBlkBytes>(wr[r], b0, bpr, lane, lead);
                            if (lane < kU4Lim) *reinterpret_cast<uint4*>(&s_buf[warp][lane << 2u]) = v;
                            __syncwarp();
                        }
                        if (b_ok) {
                            int32_t ql[4], qh[4];
                            if constexpr (CODEC == GMOE_Q2_K) {
                                uint32_t sp; float d, dmin;
                                gguf_q2_k_unpack_from_smem(s_buf[warp], lead, blk_in_w, g, ql, qh, sp, d, dmin);
                                const int d_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                                const int d_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                                const int s0 = static_cast<int>(sp & 15u),        m0 = static_cast<int>((sp >> 4u)  & 15u);
                                const int s1 = static_cast<int>((sp >> 8u) & 15u), m1 = static_cast<int>((sp >> 12u) & 15u);
                                acc[r] = fmaf(d * xsc_lo, static_cast<float>(s0 * d_lo + s1 * d_hi),
                                              fmaf(-dmin * xsc_lo, static_cast<float>(m0 * (sm0 + sm1) + m1 * (sm2 + sm3)), acc[r]));
                            } else if constexpr (CODEC == GMOE_Q3_K) {
                                int32_t s0, s1; float d;
                                gguf_q3_k_unpack_from_smem(s_buf[warp], lead, blk_in_w, g, ql, qh, s0, s1, d);
                                const int d_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                                const int d_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                                acc[r] = fmaf(d * xsc_lo, static_cast<float>(s0 * d_lo + s1 * d_hi), acc[r]);
                            } else if constexpr (CODEC == GMOE_IQ4_XS) {
                                float sc;
                                gguf_iq4_xs_unpack_from_smem(s_buf[warp], lead, blk_in_w, g, ql, qh, sc);
                                int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                                dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                                dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                                acc[r] = fmaf(static_cast<float>(dot), sc * xsc_lo, acc[r]);
                            } else if constexpr (CODEC == GMOE_IQ3_S) {
                                float sc;
                                gguf_iq3_s_unpack_from_smem(s_buf[warp], s_grid.g, lead, blk_in_w, g, ql, qh, sc);
                                int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                                dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                                dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                                acc[r] = fmaf(static_cast<float>(dot), sc * xsc_lo, acc[r]);
                            } else if constexpr (CODEC == GMOE_IQ3_XXS) {
                                float sc;
                                gguf_iq3_xxs_unpack_from_smem(s_buf[warp], s_grid.g, lead, blk_in_w, g, ql, qh, sc);
                                int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                                dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                                dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                                acc[r] = fmaf(static_cast<float>(dot), sc * xsc_lo, acc[r]);
                            } else if constexpr (CODEC == GMOE_IQ2_XXS) {
                                float sc;
                                gguf_iq2_xxs_unpack_from_smem(s_buf[warp], s_grid.g, lead, blk_in_w, g, ql, qh, sc);
                                int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                                dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                                dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                                acc[r] = fmaf(static_cast<float>(dot), sc * xsc_lo, acc[r]);
                            } else if constexpr (CODEC == GMOE_IQ2_XS || CODEC == GMOE_IQ2_S) {
                                int32_t s0, s1; float d_eff;
                                if constexpr (CODEC == GMOE_IQ2_XS) {
                                    gguf_iq2_xs_unpack_from_smem(s_buf[warp], s_grid.g, lead, blk_in_w, g, ql, qh, s0, s1, d_eff);
                                } else {
                                    gguf_iq2_s_unpack_from_smem(s_buf[warp], s_grid.g, lead, blk_in_w, g, ql, qh, s0, s1, d_eff);
                                }
                                const int d_lo = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                                const int d_hi = gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi);
                                acc[r] = fmaf(static_cast<float>(s0 * d_lo + s1 * d_hi), d_eff * xsc_lo, acc[r]);
                            } else if constexpr (CODEC == GMOE_IQ1_S) {
                                int32_t sc_int; bool neg_d; float d_eff;
                                gguf_iq1_s_unpack_from_smem(s_buf[warp], s_grid.g, lead, blk_in_w, g, ql, qh, sc_int, neg_d, d_eff);
                                int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                                dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                                dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                                const int ssum = (sm0 + sm1) + (sm2 + sm3);
                                const int tot = (dot << 3) + (neg_d ? -ssum : ssum);
                                acc[r] = fmaf(static_cast<float>(sc_int * tot), d_eff * xsc_lo, acc[r]);
                            } else if constexpr (CODEC == GMOE_IQ1_M) {
                                int32_t s0, s1; uint32_t dm; float d_eff;
                                gguf_iq1_m_unpack_from_smem(s_buf[warp], s_grid.g, lead, blk_in_w, g, ql, qh, s0, s1, dm, d_eff);
                                const int d_lo = (gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo) << 3)
                                               + ((dm & 1u) ? -sm0 : sm0) + ((dm & 2u) ? -sm1 : sm1);
                                const int d_hi = (gguf_dp4a_4(qh[0], qh[1], qh[2], qh[3], x_hi) << 3)
                                               + ((dm & 4u) ? -sm2 : sm2) + ((dm & 8u) ? -sm3 : sm3);
                                acc[r] = fmaf(static_cast<float>(s0 * d_lo + s1 * d_hi), d_eff * xsc_lo, acc[r]);
                            }
                        }
                        __syncwarp();
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t out_r = row0 + static_cast<uint32_t>(r);
                if (out_r < N) {
                    const float sum = warp_sum_f32(acc[r]);
                    if (lane == 0u) y_slots[static_cast<size_t>(slot) * N + out_r] = sum;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

template <uint32_t B32_KIND, int RPW>
__global__ __launch_bounds__(256, 3) void k_gmoe_dp4a_b32_pdl(
    const uint8_t* __restrict__ w_base,
    size_t         expert_bytes,
    const uint8_t* const* __restrict__ w_tab, /* nullable */
    const int32_t* __restrict__ top_ids,
    const int8_t*  __restrict__ x_q8,
    const float*   __restrict__ x_sc,
    float*         __restrict__ y_slots,
    uint32_t M, uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t ep_start, uint32_t ep_end, uint32_t x_is_slot)
{
    BE_PDL_ENTRY();
    constexpr size_t kBlkBytes = GgufB32Traits<B32_KIND>::kBlkBytes;
    constexpr size_t kSmemW    = GgufB32Traits<B32_KIND>::kStageU32;
    __shared__ __align__(16) uint32_t s_stage[8][kSmemW];

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t row0    = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t slot    = blockIdx.y;
    const uint32_t n_slots = M * top_k;

    if (slot < n_slots && blockIdx.x * (8u * static_cast<uint32_t>(RPW)) < N) {
        const int32_t eid = top_ids[slot];
        if (eid < static_cast<int32_t>(ep_start) || eid >= static_cast<int32_t>(ep_end)) {
            if (lane == 0u) {
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t out_r = row0 + static_cast<uint32_t>(r);
                    if (out_r < N) y_slots[static_cast<size_t>(slot) * N + out_r] = 0.0f;
                }
            }
        } else {
            const uint32_t le    = static_cast<uint32_t>(eid) - ep_start;
            const uint32_t x_idx = x_is_slot ? slot : (slot / top_k);
            const uint32_t bpr   = K >> 5u;
            const uint8_t* w_exp = w_tab ? w_tab[le] : w_base + static_cast<size_t>(le) * expert_bytes;
            const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_q8) + static_cast<size_t>(x_idx) * bpr * 8ULL;
            const float*   x_scm = x_sc + static_cast<size_t>(x_idx) * bpr;

            const uint8_t* wr[RPW];
            float acc[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t rr = (row0 + static_cast<uint32_t>(r) < N) ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
                wr[r] = w_exp + static_cast<size_t>(rr) * bpr * kBlkBytes;
                acc[r] = 0.0f;
            }

            for (uint32_t b0 = 0u; b0 < bpr; b0 += 32u) {
                const uint32_t b = b0 + lane;
                const bool b_ok = (b < bpr);
                int4 x_lo = make_int4(0, 0, 0, 0), x_hi = make_int4(0, 0, 0, 0);
                float xsc = 0.0f;
                if (b_ok) {
                    x_lo = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(b) * 8ULL));
                    x_hi = __ldg(reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(b) * 8ULL + 4ULL));
                    xsc  = __ldg(&x_scm[b]);
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t lead = gguf_b32_stage32_smem<kBlkBytes>(wr[r], b0, bpr, lane, s_stage[warp]);
                    if (b_ok) {
                        int32_t ql[4], qh[4]; float d, mv;
                        gguf_b32_unpack_smem<B32_KIND>(s_stage[warp], lead, lane, ql, qh, d, mv);
                        int dot = gguf_dp4a_4(ql[0], ql[1], ql[2], ql[3], x_lo);
                        dot = __dp4a(qh[0], x_hi.x, dot); dot = __dp4a(qh[1], x_hi.y, dot);
                        dot = __dp4a(qh[2], x_hi.z, dot); dot = __dp4a(qh[3], x_hi.w, dot);
                        acc[r] = fmaf(static_cast<float>(dot), d * xsc, acc[r]);
                    }
                    __syncwarp();
                }
            }

            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t out_r = row0 + static_cast<uint32_t>(r);
                if (out_r < N) {
                    const float sum = warp_sum_f32(acc[r]);
                    if (lane == 0u) y_slots[static_cast<size_t>(slot) * N + out_r] = sum;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused SwiGLU + Direct Q8-g32 Quantization for M=1..16 GGUF MoE (0 intermediate FP32 bounce!)
 * Grid = dim3(I / 32, M * top_k), Block = 32. */
__global__ __launch_bounds__(32, 8) void k_gmoe_swiglu_q8_pdl(
    const float* __restrict__ gate,    /* [slots, I] */
    const float* __restrict__ up,      /* [slots, I] */
    int8_t*      __restrict__ act_q8,  /* [slots, I] */
    float*       __restrict__ act_sc,  /* [slots, I / 32] */
    float*       __restrict__ act_sum, /* [slots, I / 32] */
    uint32_t n_slots, uint32_t I)
{
    BE_PDL_ENTRY();
    const uint32_t g32  = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_g  = I >> 5u;

    if (slot < n_slots && g32 < n_g) {
        const size_t idx = static_cast<size_t>(slot) * I + (g32 << 5u) + lane;
        const float gv = gate[idx];
        const float uv = up[idx];
        const float sig = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv))) : (expf(gv) / (1.0f + expf(gv)));
        const float v = (gv * sig) * uv;

        float amax = fabsf(v);
        float sum  = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        }
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        act_q8[idx] = static_cast<int8_t>(q);
        if (lane == 0u) {
            const size_t gi = static_cast<size_t>(slot) * n_g + g32;
            act_sc[gi]  = sc;
            act_sum[gi] = sum;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_gmoe_swiglu_f32_pdl(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    size_t n)
{
    BE_PDL_ENTRY();
    if ((n & 3ULL) == 0ULL) {
        const size_t i4 = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        if (i4 < (n >> 2u)) {
            const float4 g = __ldg(reinterpret_cast<const float4*>(gate) + i4);
            const float4 u = __ldg(reinterpret_cast<const float4*>(up)   + i4);
            auto act = [](float gv, float uv) -> float {
                const float s = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv))) : (expf(gv) / (1.0f + expf(gv)));
                return (gv * s) * uv;
            };
            reinterpret_cast<float4*>(out)[i4] = make_float4(
                act(g.x, u.x), act(g.y, u.y), act(g.z, u.z), act(g.w, u.w));
        }
    } else {
        const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
        if (i < n) {
            const float g = gate[i];
            const float s = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
            out[i] = (g * s) * up[i];
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_gmoe_weighted_reduce_pdl(
    const float*   __restrict__ down_slots, /* [M * top_k, H] */
    const int32_t* __restrict__ top_ids,    /* [M * top_k] */
    const float*   __restrict__ top_w,      /* [M * top_k] */
    float*         __restrict__ out,        /* [M, H] */
    uint32_t M, uint32_t top_k, uint32_t H, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m < M) {
        const size_t base = static_cast<size_t>(m) * top_k;
        if ((H & 3u) == 0u) {
            const uint32_t d4 = blockIdx.x * 256u + threadIdx.x;
            const uint32_t H4 = H >> 2u;
            if (d4 < H4) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4* ds4 = reinterpret_cast<const float4*>(down_slots);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t eid = __ldg(&top_ids[base + k]);
                    if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                        const float w = __ldg(&top_w[base + k]);
                        const float4 v = __ldg(ds4 + (base + k) * H4 + d4);
                        acc.x = fmaf(w, v.x, acc.x);
                        acc.y = fmaf(w, v.y, acc.y);
                        acc.z = fmaf(w, v.z, acc.z);
                        acc.w = fmaf(w, v.w, acc.w);
                    }
                }
                reinterpret_cast<float4*>(out)[static_cast<size_t>(m) * H4 + d4] = acc;
            }
        } else {
            const uint32_t d = blockIdx.x * 256u + threadIdx.x;
            if (d < H) {
                float acc = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t eid = top_ids[base + k];
                    if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                        acc = fmaf(top_w[base + k], down_slots[(base + k) * H + d], acc);
                    }
                }
                out[static_cast<size_t>(m) * H + d] = acc;
            }
        }
    }
    BE_PDL_TAIL();
}

/* --- 3.2 M>=17 Zero-Sync GPU Group Plan + Grouped BF16 Tensor-Core GGUF MoE Prefill --- */
__global__ __launch_bounds__(256, 2) void k_gmoe_group_plan_pdl(
    const int32_t* __restrict__ top_ids,
    int32_t*       __restrict__ sorted_tok,
    int32_t*       __restrict__ sorted_slot,
    int32_t*       __restrict__ tile_exp,
    uint32_t*      __restrict__ tile_m0,
    uint32_t*      __restrict__ tile_mc,
    uint32_t*      __restrict__ num_tiles,
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t E_loc, uint32_t max_tiles)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_cur[512];

    const uint32_t tid     = threadIdx.x;
    const uint32_t n_slots = M * top_k;
    const uint32_t ep_end  = ep_start + E_loc;

    if (E_loc > 0u && E_loc <= 512u) {
        for (uint32_t e = tid; e < E_loc; e += 256u) s_cnt[e] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < n_slots; i += 256u) {
            const int32_t eid = top_ids[i];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                atomicAdd(&s_cnt[static_cast<uint32_t>(eid) - ep_start], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t run = 0u, nt = 0u;
            for (uint32_t e = 0u; e < E_loc; ++e) {
                const uint32_t c = s_cnt[e];
                s_cur[e] = run;
                for (uint32_t m0 = 0u; m0 < c; m0 += 64u) {
                    if (nt < max_tiles) {
                        tile_exp[nt] = static_cast<int32_t>(e);
                        tile_m0[nt]  = run + m0;
                        tile_mc[nt]  = (c - m0 < 64u) ? (c - m0) : 64u;
                        ++nt;
                    }
                }
                run += c;
            }
            num_tiles[0] = nt;
        }
        __syncthreads();

        for (uint32_t i = tid; i < n_slots; i += 256u) {
            const int32_t eid = top_ids[i];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                const uint32_t dst = atomicAdd(&s_cur[static_cast<uint32_t>(eid) - ep_start], 1u);
                sorted_tok[dst]  = static_cast<int32_t>(i / top_k);
                sorted_slot[dst] = static_cast<int32_t>(i);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Vectorized BF16-slot weighted reduce for M>=17 GGUF MoE Prefill (2x lower DRAM bandwidth!) */
__global__ __launch_bounds__(256, 4) void k_gmoe_weighted_reduce_bf16_pdl(
    const __nv_bfloat16* __restrict__ down_slots, /* [M * top_k, H] BF16 */
    const int32_t*       __restrict__ top_ids,    /* [M * top_k] */
    const float*         __restrict__ top_w,      /* [M * top_k] */
    float*               __restrict__ out,        /* [M, H] FP32 */
    uint32_t M, uint32_t top_k, uint32_t H, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m < M) {
        const size_t base = static_cast<size_t>(m) * top_k;
        if ((H & 7u) == 0u) {
            const uint32_t d8 = blockIdx.x * 256u + threadIdx.x;
            const uint32_t H8 = H >> 3u;
            if (d8 < H8) {
                float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const uint4* ds8 = reinterpret_cast<const uint4*>(down_slots);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t eid = __ldg(&top_ids[base + k]);
                    if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                        const float w = __ldg(&top_w[base + k]);
                        const uint4 v = __ldg(ds8 + (base + k) * H8 + d8);
                        a0.x = fmaf(w, __uint_as_float(v.x << 16u),        a0.x);
                        a0.y = fmaf(w, __uint_as_float(v.x & 0xFFFF0000u), a0.y);
                        a0.z = fmaf(w, __uint_as_float(v.y << 16u),        a0.z);
                        a0.w = fmaf(w, __uint_as_float(v.y & 0xFFFF0000u), a0.w);
                        a1.x = fmaf(w, __uint_as_float(v.z << 16u),        a1.x);
                        a1.y = fmaf(w, __uint_as_float(v.z & 0xFFFF0000u), a1.y);
                        a1.z = fmaf(w, __uint_as_float(v.w << 16u),        a1.z);
                        a1.w = fmaf(w, __uint_as_float(v.w & 0xFFFF0000u), a1.w);
                    }
                }
                float4* out4 = reinterpret_cast<float4*>(out + static_cast<size_t>(m) * H);
                out4[(d8 << 1u) + 0u] = a0;
                out4[(d8 << 1u) + 1u] = a1;
            }
        } else {
            const uint32_t d = blockIdx.x * 256u + threadIdx.x;
            if (d < H) {
                float acc = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t eid = top_ids[base + k];
                    if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                        acc = fmaf(top_w[base + k], __bfloat162float(down_slots[(base + k) * H + d]), acc);
                    }
                }
                out[static_cast<size_t>(m) * H + d] = acc;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Helper: unpack 1 row x 32 BF16 weights for sub-block g of any Block-256 GGUF codec */
template <uint32_t CODEC>
static __device__ __forceinline__ void gmoe_unpack_row_g_bf16(
    const uint32_t* __restrict__ s_blk_row,
    const GmoeGridSmem<CODEC>& s_grid,
    uint32_t lead, uint32_t g, uint16_t* __restrict__ dst_b)
{
    if constexpr (CODEC == GMOE_Q4_K || CODEC == GMOE_Q5_K) {
        const uint32_t grp = g >> 1u, is_hi = g & 1u;
        int32_t ql0[4], qh0[4], ql1[4], qh1[4];
        float sc0, sc1, mn0, mn1, dummy0, dummy1;
        if constexpr (CODEC == GMOE_Q4_K) {
            gguf_q4_k_unpack_from_smem(s_blk_row, lead, 0u, grp << 1u,        grp, 0u, ql0, qh0, sc0, sc1, mn0, mn1);
            gguf_q4_k_unpack_from_smem(s_blk_row, lead, 0u, (grp << 1u) + 1u, grp, 1u, ql1, qh1, sc0, sc1, dummy0, dummy1);
        } else {
            gguf_q5_k_unpack_from_smem(s_blk_row, lead, 0u, grp << 1u,        grp, 0u, ql0, qh0, sc0, sc1, mn0, mn1);
            gguf_q5_k_unpack_from_smem(s_blk_row, lead, 0u, (grp << 1u) + 1u, grp, 1u, ql1, qh1, sc0, sc1, dummy0, dummy1);
        }
        const float sc = is_hi ? sc1 : sc0;
        const float mn = is_hi ? mn1 : mn0;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            gmoe_store_u8x4_bf16(dst_b + (k << 2u),       is_hi ? qh0[k] : ql0[k], sc, mn);
            gmoe_store_u8x4_bf16(dst_b + 16u + (k << 2u), is_hi ? qh1[k] : ql1[k], sc, mn);
        }
    } else if constexpr (CODEC == GMOE_Q6_K) {
        const uint32_t h = g >> 2u, is_hi = (g >> 1u) & 1u, pair = g & 1u;
        const uint32_t s0 = (h << 2u) + (pair << 1u);
        int32_t ql0[4], qh0[4], ql1[4], qh1[4];
        float sc0a, sc1a, sc0b, sc1b;
        gguf_q6_k_unpack_from_smem(s_blk_row, lead, s0,      h, pair, 0u, ql0, qh0, sc0a, sc1a);
        gguf_q6_k_unpack_from_smem(s_blk_row, lead, s0 + 1u, h, pair, 1u, ql1, qh1, sc0b, sc1b);
        const float sca = is_hi ? sc1a : sc0a;
        const float scb = is_hi ? sc1b : sc0b;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            gmoe_store_i8x4_bf16(dst_b + (k << 2u),       is_hi ? qh0[k] : ql0[k], sca, 0.0f);
            gmoe_store_i8x4_bf16(dst_b + 16u + (k << 2u), is_hi ? qh1[k] : ql1[k], scb, 0.0f);
        }
    } else if constexpr (CODEC == GMOE_Q2_K) {
        int32_t ql[4], qh[4]; uint32_t sp; float d, dmin;
        gguf_q2_k_unpack_from_smem(s_blk_row, lead, 0u, g, ql, qh, sp, d, dmin);
        const float sc0 = d * static_cast<float>(sp & 15u);
        const float mn0 = -dmin * static_cast<float>((sp >> 4u) & 15u);
        const float sc1 = d * static_cast<float>((sp >> 8u) & 15u);
        const float mn1 = -dmin * static_cast<float>((sp >> 12u) & 15u);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            gmoe_store_u8x4_bf16(dst_b + (k << 2u),       ql[k], sc0, mn0);
            gmoe_store_u8x4_bf16(dst_b + 16u + (k << 2u), qh[k], sc1, mn1);
        }
    } else if constexpr (CODEC == GMOE_Q3_K) {
        int32_t s0, s1; float d; int32_t ql[4], qh[4];
        gguf_q3_k_unpack_from_smem(s_blk_row, lead, 0u, g, ql, qh, s0, s1, d);
        const float sc0 = d * static_cast<float>(s0), sc1 = d * static_cast<float>(s1);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            gmoe_store_i8x4_bf16(dst_b + (k << 2u),       ql[k], sc0, 0.0f);
            gmoe_store_i8x4_bf16(dst_b + 16u + (k << 2u), qh[k], sc1, 0.0f);
        }
    } else if constexpr (CODEC == GMOE_IQ4_XS || CODEC == GMOE_IQ3_S ||
                         CODEC == GMOE_IQ3_XXS || CODEC == GMOE_IQ2_XXS) {
        int32_t ql[4], qh[4]; float sc = 0.0f;
        if constexpr (CODEC == GMOE_IQ4_XS)       gguf_iq4_xs_unpack_from_smem(s_blk_row, lead, 0u, g, ql, qh, sc);
        else if constexpr (CODEC == GMOE_IQ3_S)   gguf_iq3_s_unpack_from_smem(s_blk_row, s_grid.g, lead, 0u, g, ql, qh, sc);
        else if constexpr (CODEC == GMOE_IQ3_XXS) gguf_iq3_xxs_unpack_from_smem(s_blk_row, s_grid.g, lead, 0u, g, ql, qh, sc);
        else                                      gguf_iq2_xxs_unpack_from_smem(s_blk_row, s_grid.g, lead, 0u, g, ql, qh, sc);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            gmoe_store_i8x4_bf16(dst_b + (k << 2u),       ql[k], sc, 0.0f);
            gmoe_store_i8x4_bf16(dst_b + 16u + (k << 2u), qh[k], sc, 0.0f);
        }
    } else if constexpr (CODEC == GMOE_IQ2_XS || CODEC == GMOE_IQ2_S) {
        int32_t ql[4], qh[4], s0, s1; float d_eff;
        if constexpr (CODEC == GMOE_IQ2_XS) gguf_iq2_xs_unpack_from_smem(s_blk_row, s_grid.g, lead, 0u, g, ql, qh, s0, s1, d_eff);
        else                                gguf_iq2_s_unpack_from_smem(s_blk_row, s_grid.g, lead, 0u, g, ql, qh, s0, s1, d_eff);
        const float sc0 = d_eff * static_cast<float>(s0), sc1 = d_eff * static_cast<float>(s1);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            gmoe_store_i8x4_bf16(dst_b + (k << 2u),       ql[k], sc0, 0.0f);
            gmoe_store_i8x4_bf16(dst_b + 16u + (k << 2u), qh[k], sc1, 0.0f);
        }
    } else if constexpr (CODEC == GMOE_IQ1_S) {
        int32_t ql[4], qh[4], sc_int; bool neg_d; float d_eff;
        gguf_iq1_s_unpack_from_smem(s_blk_row, s_grid.g, lead, 0u, g, ql, qh, sc_int, neg_d, d_eff);
        const float sc = 8.0f * static_cast<float>(sc_int) * d_eff;
        const float bs = (neg_d ? -1.0f : 1.0f) * static_cast<float>(sc_int) * d_eff;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            gmoe_store_i8x4_bf16(dst_b + (k << 2u),       ql[k], sc, bs);
            gmoe_store_i8x4_bf16(dst_b + 16u + (k << 2u), qh[k], sc, bs);
        }
    } else if constexpr (CODEC == GMOE_IQ1_M) {
        int32_t ql[4], qh[4], s0, s1; uint32_t dm; float d_eff;
        gguf_iq1_m_unpack_from_smem(s_blk_row, s_grid.g, lead, 0u, g, ql, qh, s0, s1, dm, d_eff);
        const float sc0 = 8.0f * static_cast<float>(s0) * d_eff;
        const float sc1 = 8.0f * static_cast<float>(s1) * d_eff;
        const float b0 = ((dm & 1u) ? -1.0f : 1.0f) * static_cast<float>(s0) * d_eff;
        const float b1 = ((dm & 2u) ? -1.0f : 1.0f) * static_cast<float>(s0) * d_eff;
        const float b2 = ((dm & 4u) ? -1.0f : 1.0f) * static_cast<float>(s1) * d_eff;
        const float b3 = ((dm & 8u) ? -1.0f : 1.0f) * static_cast<float>(s1) * d_eff;
        gmoe_store_i8x4_bf16(dst_b +  0u, ql[0], sc0, b0); gmoe_store_i8x4_bf16(dst_b +  4u, ql[1], sc0, b0);
        gmoe_store_i8x4_bf16(dst_b +  8u, ql[2], sc0, b1); gmoe_store_i8x4_bf16(dst_b + 12u, ql[3], sc0, b1);
        gmoe_store_i8x4_bf16(dst_b + 16u, qh[0], sc1, b2); gmoe_store_i8x4_bf16(dst_b + 20u, qh[1], sc1, b2);
        gmoe_store_i8x4_bf16(dst_b + 24u, qh[2], sc1, b3); gmoe_store_i8x4_bf16(dst_b + 28u, qh[3], sc1, b3);
    }
}

/* High-Occupancy 8-Warp Fused Gate+Up+SwiGLU -> BF16 Grouped TC Kernel (`BM=64, BN=64, BK=32`):
 *   - 256 threads (4x2 warps over 64x64, each warp owns 16x32 = 1x4 MMAs -> high occupancy!)
 *   - Overlaps `gate` unpack (t0..63), `up` unpack (t64..127), & `s_A` load (t128..255) behind 1 barrier!
 *   - Shares `s_A` & `ra` across Gate+Up, eliminates `d_gate`/`d_up` DRAM bounce & `k_gmoe_swiglu_f32_pdl`! */
template <uint32_t CODEC>
__global__ __launch_bounds__(256, 2) void k_gmoe_tc_b256_gu_swiglu_bf16_pdl(
    const uint8_t*  __restrict__ wg_base,
    size_t          gate_expert_bytes,
    const uint8_t*  __restrict__ wu_base,
    size_t          up_expert_bytes,
    const uint8_t* const* __restrict__ wg_tab, /* nullable */
    const uint8_t* const* __restrict__ wu_tab, /* nullable */
    const float*    __restrict__ x_in,       /* [M, K] FP32 */
    const int32_t*  __restrict__ sorted_tok, /* [n_slots] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    __nv_bfloat16*  __restrict__ act_bf16,   /* [n_slots, N] BF16 (sorted order!) */
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    constexpr uint32_t kBlkBytes = GmoeCodecTraits<CODEC>::kBlkBytes;
    constexpr uint32_t kBlkWds   = GmoeCodecTraits<CODEC>::kStage1Words;
    constexpr uint32_t kBlkU4    = (kBlkBytes + 30u) >> 4u;

    __shared__ __align__(16) GmoeGridSmem<CODEC> s_grid;
    __shared__ __align__(16) uint32_t s_blkg[64][kBlkWds];
    __shared__ __align__(16) uint32_t s_blku[64][kBlkWds];
    __shared__ uint8_t  s_leadg[64];
    __shared__ uint8_t  s_leadu[64];
    __shared__ __align__(16) uint16_t s_A[64][40];
    __shared__ __align__(16) uint16_t s_Bg[64][40];
    __shared__ __align__(16) uint16_t s_Bu[64][40];
    __shared__ int32_t  s_xidx[64];

    const uint32_t tile_id = blockIdx.y;
    const uint32_t n0      = blockIdx.x * 64u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u; /* 0..7 */
    const uint32_t lane    = tid & 31u;

    if (tile_id < num_tiles[0] && n0 < N) {
        gmoe_load_grid<CODEC, 256u>(s_grid, tid);

        const uint32_t le  = static_cast<uint32_t>(tile_exp[tile_id]);
        const uint32_t m0  = tile_m0[tile_id];
        const uint32_t mc  = tile_mc[tile_id];
        const uint32_t bpr = K >> 8u;
        const uint8_t* wg_exp = wg_tab ? wg_tab[le] : wg_base + static_cast<size_t>(le) * gate_expert_bytes;
        const uint8_t* wu_exp = wu_tab ? wu_tab[le] : wu_base + static_cast<size_t>(le) * up_expert_bytes;

        if (tid < 64u) {
            s_xidx[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        }
        __syncthreads();

        float cg0[4] = {0,0,0,0}, cg1[4] = {0,0,0,0}, cg2[4] = {0,0,0,0}, cg3[4] = {0,0,0,0};
        float cu0[4] = {0,0,0,0}, cu1[4] = {0,0,0,0}, cu2[4] = {0,0,0,0}, cu3[4] = {0,0,0,0};

        const uint32_t wm  = (warp >> 1u) * 16u; /* 0, 16, 32, 48 */
        const uint32_t wn  = (warp &  1u) * 32u; /* 0 or 32 */
        const uint32_t a_r = lane & 15u, a_h = (lane >> 4u) << 3u;
        const uint32_t b_r = lane & 7u,  b_c = ((lane >> 3u) & 1u) << 3u;
        const uint32_t gg  = lane >> 2u, t2  = (lane & 3u) << 1u;

        for (uint32_t sb = 0u; sb < bpr; ++sb) {
            /* 1. 8 warps cooperatively stage 64 rows of gate + 64 rows of up in parallel! */
            for (uint32_t rb = 0u; rb < 64u; rb += 8u) {
                const uint32_t r  = rb + warp;
                const uint32_t rr = (n0 + r < N) ? (n0 + r) : (N - 1u);
                const uintptr_t rg_a  = reinterpret_cast<uintptr_t>(wg_exp + (static_cast<size_t>(rr) * bpr + sb) * kBlkBytes);
                const uintptr_t bg_a  = rg_a & ~15ULL;
                const uint32_t  lg    = static_cast<uint32_t>(rg_a - bg_a);
                const uint32_t  ng_u4 = (lg + kBlkBytes + 15u) >> 4u;
                if (lane == 0u) s_leadg[r] = static_cast<uint8_t>(lg);
                if (lane < kBlkU4 && lane < ng_u4) {
                    *reinterpret_cast<uint4*>(&s_blkg[r][lane << 2u]) =
                        ld_stream_u4_l256(reinterpret_cast<const uint4*>(bg_a), lane);
                }
                const uintptr_t ru_a  = reinterpret_cast<uintptr_t>(wu_exp + (static_cast<size_t>(rr) * bpr + sb) * kBlkBytes);
                const uintptr_t bu_a  = ru_a & ~15ULL;
                const uint32_t  lu    = static_cast<uint32_t>(ru_a - bu_a);
                const uint32_t  nu_u4 = (lu + kBlkBytes + 15u) >> 4u;
                if (lane == 0u) s_leadu[r] = static_cast<uint8_t>(lu);
                if (lane < kBlkU4 && lane < nu_u4) {
                    *reinterpret_cast<uint4*>(&s_blku[r][lane << 2u]) =
                        ld_stream_u4_l256(reinterpret_cast<const uint4*>(bu_a), lane);
                }
            }
            __syncthreads();

            /* 2. Iterate 8 sub-blocks of BK=32 with 3-way concurrent Gate-unpack + Up-unpack + X-load! */
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t k_base = (sb << 8u) + (g << 5u);
                if (tid < 64u) {
                    uint16_t* dst = s_Bg[tid];
                    if (n0 + tid >= N) {
                        #pragma unroll
                        for (uint32_t u = 0u; u < 4u; ++u) *reinterpret_cast<uint4*>(dst + (u << 3u)) = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        gmoe_unpack_row_g_bf16<CODEC>(s_blkg[tid], s_grid, static_cast<uint32_t>(s_leadg[tid]), g, dst);
                    }
                } else if (tid < 128u) {
                    const uint32_t r = tid - 64u;
                    uint16_t* dst = s_Bu[r];
                    if (n0 + r >= N) {
                        #pragma unroll
                        for (uint32_t u = 0u; u < 4u; ++u) *reinterpret_cast<uint4*>(dst + (u << 3u)) = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        gmoe_unpack_row_g_bf16<CODEC>(s_blku[r], s_grid, static_cast<uint32_t>(s_leadu[r]), g, dst);
                    }
                } else {
                    const uint32_t lt   = tid - 128u; /* 0..127 -> 2 rows of 32 per 4 threads */
                    const uint32_t a_r0 = lt >> 2u;   /* 0..31 */
                    const uint32_t a_c8 = (lt & 3u) << 3u;
                    #pragma unroll
                    for (uint32_t rh = 0u; rh < 2u; ++rh) {
                        const uint32_t a_row = rh * 32u + a_r0;
                        const int32_t xi = s_xidx[a_row];
                        if (xi >= 0) {
                            const float* xp = x_in + static_cast<size_t>(xi) * K + k_base + a_c8;
                            const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                            const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4u));
                            *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 0u]) = gmoe_pack_bf16x2(v0.x, v0.y);
                            *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 2u]) = gmoe_pack_bf16x2(v0.z, v0.w);
                            *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 4u]) = gmoe_pack_bf16x2(v1.x, v1.y);
                            *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 6u]) = gmoe_pack_bf16x2(v1.z, v1.w);
                        } else {
                            *reinterpret_cast<uint4*>(&s_A[a_row][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                __syncthreads();

                #pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    uint32_t ra[4];
                    gmoe_ldmatrix_x4(ra, &s_A[wm + a_r][ks * 16u + a_h]);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        uint32_t rbg[2], rbu[2];
                        gmoe_ldmatrix_x2(rbg, &s_Bg[wn + ns * 8u + b_r][ks * 16u + b_c]);
                        gmoe_ldmatrix_x2(rbu, &s_Bu[wn + ns * 8u + b_r][ks * 16u + b_c]);
                        gmoe_mma_m16n8k16_bf16(cg0[ns], cg1[ns], cg2[ns], cg3[ns],
                                               ra[0], ra[1], ra[2], ra[3], rbg[0], rbg[1]);
                        gmoe_mma_m16n8k16_bf16(cu0[ns], cu1[ns], cu2[ns], cu3[ns],
                                               ra[0], ra[1], ra[2], ra[3], rbu[0], rbu[1]);
                    }
                }
                __syncthreads();
            }
        }

        /* 3. Fused SwiGLU epilogue -> BF16 (direct sorted order, zero d_gate/d_up DRAM write!) */
        auto swiglu = [](float gv, float uv) -> float {
            const float s = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv))) : (expf(gv) / (1.0f + expf(gv)));
            return (gv * s) * uv;
        };
        const uint32_t lm0 = wm + gg;
        const uint32_t lm1 = lm0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t gc = n0 + wn + ns * 8u + t2;
            if (lm0 < mc) {
                __nv_bfloat16* yr = act_bf16 + static_cast<size_t>(m0 + lm0) * N;
                if (gc + 1u < N) {
                    const uint32_t pk = gmoe_pack_bf16x2(swiglu(cg0[ns], cu0[ns]), swiglu(cg1[ns], cu1[ns]));
                    *reinterpret_cast<uint32_t*>(yr + gc) = pk;
                } else if (gc < N) {
                    yr[gc] = __float2bfloat16_rn(swiglu(cg0[ns], cu0[ns]));
                }
            }
            if (lm1 < mc) {
                __nv_bfloat16* yr = act_bf16 + static_cast<size_t>(m0 + lm1) * N;
                if (gc + 1u < N) {
                    const uint32_t pk = gmoe_pack_bf16x2(swiglu(cg2[ns], cu2[ns]), swiglu(cg3[ns], cu3[ns]));
                    *reinterpret_cast<uint32_t*>(yr + gc) = pk;
                } else if (gc < N) {
                    yr[gc] = __float2bfloat16_rn(swiglu(cg2[ns], cu2[ns]));
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* High-Occupancy 8-Warp Grouped BF16 Tensor-Core GGUF MoE Prefill (Block-256 Codecs, BM=64, BN=64, BK=32):
 *   - 256 threads (4x2 warps -> ONLY 16 accumulators/thread -> 3 blocks/SM = 768 threads/SM!)
 *   - Supports both FP32/BF16 input (`x_bf16 != nullptr` skips FP32->BF16 pack!) & FP32/BF16 output! */
template <uint32_t CODEC>
__global__ __launch_bounds__(256, 2) void k_gmoe_tc_b256_pdl(
    const uint8_t*       __restrict__ w_base,
    size_t               expert_bytes,
    const uint8_t* const* __restrict__ w_tab, /* nullable */
    const float*         __restrict__ x_f32,       /* nullable if x_bf16 != nullptr */
    const __nv_bfloat16* __restrict__ x_bf16,      /* nullable */
    const int32_t*       __restrict__ sorted_tok,  /* [n_slots] */
    const int32_t*       __restrict__ sorted_slot, /* [n_slots] */
    const int32_t*       __restrict__ tile_exp,
    const uint32_t*      __restrict__ tile_m0,
    const uint32_t*      __restrict__ tile_mc,
    const uint32_t*      __restrict__ num_tiles,
    float*               __restrict__ y_f32,       /* nullable if y_bf16 != nullptr */
    __nv_bfloat16*       __restrict__ y_bf16,      /* nullable */
    uint32_t N, uint32_t K, uint32_t x_is_slot, uint32_t y_by_sorted_slot)
{
    BE_PDL_ENTRY();
    constexpr uint32_t kBlkBytes = GmoeCodecTraits<CODEC>::kBlkBytes;
    constexpr uint32_t kBlkWds   = GmoeCodecTraits<CODEC>::kStage1Words;
    constexpr uint32_t kBlkU4    = (kBlkBytes + 30u) >> 4u;

    __shared__ __align__(16) GmoeGridSmem<CODEC> s_grid;
    __shared__ __align__(16) uint32_t s_blk[64][kBlkWds];
    __shared__ uint8_t  s_lead[64];
    __shared__ __align__(16) uint16_t s_A[64][40];
    __shared__ __align__(16) uint16_t s_B[64][40];
    __shared__ int32_t  s_xidx[64];

    const uint32_t tile_id = blockIdx.y;
    const uint32_t n0      = blockIdx.x * 64u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    if (tile_id < num_tiles[0] && n0 < N) {
        gmoe_load_grid<CODEC, 256u>(s_grid, tid);

        const uint32_t le  = static_cast<uint32_t>(tile_exp[tile_id]);
        const uint32_t m0  = tile_m0[tile_id];
        const uint32_t mc  = tile_mc[tile_id];
        const uint32_t bpr = K >> 8u;
        const uint8_t* w_exp = w_tab ? w_tab[le] : w_base + static_cast<size_t>(le) * expert_bytes;

        if (tid < 64u) {
            if (tid < mc) {
                s_xidx[tid] = x_is_slot ? static_cast<int32_t>(m0 + tid) : sorted_tok[m0 + tid];
            } else {
                s_xidx[tid] = -1;
            }
        }
        __syncthreads();

        float c0[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0}, c3[4] = {0,0,0,0};

        const uint32_t wm  = (warp >> 1u) * 16u; /* 0, 16, 32, 48 */
        const uint32_t wn  = (warp &  1u) * 32u; /* 0 or 32 */
        const uint32_t a_r = lane & 15u, a_h = (lane >> 4u) << 3u;
        const uint32_t b_r = lane & 7u,  b_c = ((lane >> 3u) & 1u) << 3u;
        const uint32_t gg  = lane >> 2u, t2  = (lane & 3u) << 1u;
        const bool use_xbf = (x_bf16 != nullptr);

        for (uint32_t sb = 0u; sb < bpr; ++sb) {
            /* 1. 8 warps cooperatively stage 64 rows x 1 superblock into s_blk[64][kBlkWds] */
            for (uint32_t rb = 0u; rb < 64u; rb += 8u) {
                const uint32_t r  = rb + warp;
                const uint32_t rr = (n0 + r < N) ? (n0 + r) : (N - 1u);
                const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(w_exp + (static_cast<size_t>(rr) * bpr + sb) * kBlkBytes);
                const uintptr_t base_a = raw_a & ~15ULL;
                const uint32_t  lead   = static_cast<uint32_t>(raw_a - base_a);
                const uint32_t  n_u4   = (lead + kBlkBytes + 15u) >> 4u;
                if (lane == 0u) s_lead[r] = static_cast<uint8_t>(lead);
                if (lane < kBlkU4 && lane < n_u4) {
                    *reinterpret_cast<uint4*>(&s_blk[r][lane << 2u]) =
                        ld_stream_u4_l256(reinterpret_cast<const uint4*>(base_a), lane);
                }
            }
            __syncthreads();

            /* 2. Iterate 8 sub-blocks of BK=32: overlap weight unpack (t0..63) + X load (t128..255)! */
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t k_base = (sb << 8u) + (g << 5u);
                if (tid < 64u) {
                    uint16_t* dst_b = s_B[tid];
                    if (n0 + tid >= N) {
                        #pragma unroll
                        for (uint32_t u = 0u; u < 4u; ++u) *reinterpret_cast<uint4*>(dst_b + (u << 3u)) = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        gmoe_unpack_row_g_bf16<CODEC>(s_blk[tid], s_grid, static_cast<uint32_t>(s_lead[tid]), g, dst_b);
                    }
                } else if (tid >= 128u) {
                    const uint32_t lt   = tid - 128u;
                    const uint32_t a_r0 = lt >> 2u;
                    const uint32_t a_c8 = (lt & 3u) << 3u;
                    #pragma unroll
                    for (uint32_t rh = 0u; rh < 2u; ++rh) {
                        const uint32_t a_row = rh * 32u + a_r0;
                        const int32_t  xi    = s_xidx[a_row];
                        if (xi >= 0) {
                            if (use_xbf) {
                                *reinterpret_cast<uint4*>(&s_A[a_row][a_c8]) =
                                    __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(xi) * K + k_base + a_c8));
                            } else {
                                const float* xp = x_f32 + static_cast<size_t>(xi) * K + k_base + a_c8;
                                const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                                const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4u));
                                *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 0u]) = gmoe_pack_bf16x2(v0.x, v0.y);
                                *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 2u]) = gmoe_pack_bf16x2(v0.z, v0.w);
                                *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 4u]) = gmoe_pack_bf16x2(v1.x, v1.y);
                                *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 6u]) = gmoe_pack_bf16x2(v1.z, v1.w);
                            }
                        } else {
                            *reinterpret_cast<uint4*>(&s_A[a_row][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                __syncthreads();

                #pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    uint32_t ra[4];
                    gmoe_ldmatrix_x4(ra, &s_A[wm + a_r][ks * 16u + a_h]);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        uint32_t rb[2];
                        gmoe_ldmatrix_x2(rb, &s_B[wn + ns * 8u + b_r][ks * 16u + b_c]);
                        gmoe_mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns],
                                               ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                    }
                }
                __syncthreads();
            }
        }

        /* 3. Epilogue store (BF16 or FP32) */
        const uint32_t lm0 = wm + gg;
        const uint32_t lm1 = lm0 + 8u;
        const int32_t out_row0 = (lm0 < mc) ? (y_by_sorted_slot ? sorted_slot[m0 + lm0] : static_cast<int32_t>(m0 + lm0)) : -1;
        const int32_t out_row1 = (lm1 < mc) ? (y_by_sorted_slot ? sorted_slot[m0 + lm1] : static_cast<int32_t>(m0 + lm1)) : -1;
        if (y_bf16 != nullptr) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t gc = n0 + wn + ns * 8u + t2;
                if (out_row0 >= 0) {
                    __nv_bfloat16* yr = y_bf16 + static_cast<size_t>(out_row0) * N;
                    if (gc + 1u < N) *reinterpret_cast<uint32_t*>(yr + gc) = gmoe_pack_bf16x2(c0[ns], c1[ns]);
                    else if (gc < N) yr[gc] = __float2bfloat16_rn(c0[ns]);
                }
                if (out_row1 >= 0) {
                    __nv_bfloat16* yr = y_bf16 + static_cast<size_t>(out_row1) * N;
                    if (gc + 1u < N) *reinterpret_cast<uint32_t*>(yr + gc) = gmoe_pack_bf16x2(c2[ns], c3[ns]);
                    else if (gc < N) yr[gc] = __float2bfloat16_rn(c2[ns]);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t gc = n0 + wn + ns * 8u + t2;
                if (out_row0 >= 0) {
                    float* yr = y_f32 + static_cast<size_t>(out_row0) * N;
                    if (gc + 0u < N) yr[gc + 0u] = c0[ns];
                    if (gc + 1u < N) yr[gc + 1u] = c1[ns];
                }
                if (out_row1 >= 0) {
                    float* yr = y_f32 + static_cast<size_t>(out_row1) * N;
                    if (gc + 0u < N) yr[gc + 0u] = c2[ns];
                    if (gc + 1u < N) yr[gc + 1u] = c3[ns];
                }
            }
        }
    }
    BE_PDL_TAIL();
}

template <uint32_t B32_KIND>
__global__ __launch_bounds__(128, 2) void k_gmoe_tc_b32_pdl(
    const uint8_t*       __restrict__ w_base,
    size_t               expert_bytes,
    const uint8_t* const* __restrict__ w_tab, /* nullable */
    const float*         __restrict__ x_f32,
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t*       __restrict__ sorted_tok,
    const int32_t*       __restrict__ sorted_slot,
    const int32_t*       __restrict__ tile_exp,
    const uint32_t*      __restrict__ tile_m0,
    const uint32_t*      __restrict__ tile_mc,
    const uint32_t*      __restrict__ num_tiles,
    float*               __restrict__ y_f32,
    __nv_bfloat16*       __restrict__ y_bf16,
    uint32_t N, uint32_t K, uint32_t x_is_slot, uint32_t y_by_sorted_slot)
{
    BE_PDL_ENTRY();
    constexpr size_t   kBlkBytes = GgufB32Traits<B32_KIND>::kBlkBytes;
    constexpr uint32_t kBlkWds   = static_cast<uint32_t>((((kBlkBytes + 31u) >> 4u) << 2u) + 4u);
    constexpr uint32_t kBlkU4    = static_cast<uint32_t>((kBlkBytes + 30u) >> 4u);

    __shared__ __align__(16) uint32_t s_blk[64][kBlkWds];
    __shared__ uint8_t  s_lead[64];
    __shared__ __align__(16) uint16_t s_A[64][40];
    __shared__ __align__(16) uint16_t s_B[64][40];
    __shared__ int32_t  s_xidx[64];

    const uint32_t tile_id = blockIdx.y;
    const uint32_t n0      = blockIdx.x * 64u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    if (tile_id < num_tiles[0] && n0 < N) {
        const uint32_t le  = static_cast<uint32_t>(tile_exp[tile_id]);
        const uint32_t m0  = tile_m0[tile_id];
        const uint32_t mc  = tile_mc[tile_id];
        const uint32_t bpr = K >> 5u;
        const uint8_t* w_exp = w_tab ? w_tab[le] : w_base + static_cast<size_t>(le) * expert_bytes;
        const bool use_xbf = (x_bf16 != nullptr);

        if (tid < 64u) {
            s_xidx[tid] = (tid < mc) ? (x_is_slot ? static_cast<int32_t>(m0 + tid) : sorted_tok[m0 + tid]) : -1;
        }
        __syncthreads();

        float c0[2][4] = {{0,0,0,0},{0,0,0,0}}, c1[2][4] = {{0,0,0,0},{0,0,0,0}};
        float c2[2][4] = {{0,0,0,0},{0,0,0,0}}, c3[2][4] = {{0,0,0,0},{0,0,0,0}};
        const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 32u;
        const uint32_t a_r = lane & 15u, a_h = (lane >> 4u) << 3u;
        const uint32_t b_r = lane & 7u,  b_c = ((lane >> 3u) & 1u) << 3u;
        const uint32_t gg  = lane >> 2u, t2  = (lane & 3u) << 1u;

        for (uint32_t g = 0u; g < bpr; ++g) {
            const uint32_t k_base = g << 5u;
            const uint32_t a_r0 = tid >> 2u, a_c8 = (tid & 3u) << 3u;
            #pragma unroll
            for (uint32_t rh = 0u; rh < 2u; ++rh) {
                const uint32_t a_row = rh * 32u + a_r0;
                const int32_t xi = s_xidx[a_row];
                if (xi >= 0) {
                    if (use_xbf) {
                        *reinterpret_cast<uint4*>(&s_A[a_row][a_c8]) =
                            __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(xi) * K + k_base + a_c8));
                    } else {
                        const float* xp = x_f32 + static_cast<size_t>(xi) * K + k_base + a_c8;
                        const float4 v0 = __ldg(reinterpret_cast<const float4*>(xp));
                        const float4 v1 = __ldg(reinterpret_cast<const float4*>(xp + 4u));
                        *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 0u]) = gmoe_pack_bf16x2(v0.x, v0.y);
                        *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 2u]) = gmoe_pack_bf16x2(v0.z, v0.w);
                        *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 4u]) = gmoe_pack_bf16x2(v1.x, v1.y);
                        *reinterpret_cast<uint32_t*>(&s_A[a_row][a_c8 + 6u]) = gmoe_pack_bf16x2(v1.z, v1.w);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_A[a_row][a_c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            for (uint32_t rb = 0u; rb < 64u; rb += 4u) {
                const uint32_t r = rb + warp;
                const uint32_t rr = (n0 + r < N) ? (n0 + r) : (N - 1u);
                const uintptr_t raw_a  = reinterpret_cast<uintptr_t>(w_exp + (static_cast<size_t>(rr) * bpr + g) * kBlkBytes);
                const uintptr_t base_a = raw_a & ~15ULL;
                const uint32_t  lead   = static_cast<uint32_t>(raw_a - base_a);
                const uint32_t  n_u4   = (lead + static_cast<uint32_t>(kBlkBytes) + 15u) >> 4u;
                if (lane == 0u) s_lead[r] = static_cast<uint8_t>(lead);
                if (lane < kBlkU4 && lane < n_u4) {
                    *reinterpret_cast<uint4*>(&s_blk[r][lane << 2u]) =
                        ld_stream_u4_l256(reinterpret_cast<const uint4*>(base_a), lane);
                }
            }
            __syncthreads();

            if (tid < 64u) {
                uint16_t* dst_b = s_B[tid];
                if (n0 + tid >= N) {
                    #pragma unroll
                    for (uint32_t u = 0u; u < 4u; ++u) *reinterpret_cast<uint4*>(dst_b + (u << 3u)) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    int32_t ql[4], qh[4]; float d, mv;
                    gguf_b32_unpack_smem<B32_KIND>(s_blk[tid], static_cast<uint32_t>(s_lead[tid]), 0u, ql, qh, d, mv);
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        gmoe_store_i8x4_bf16(dst_b + (k << 2u),       ql[k], d, mv);
                        gmoe_store_i8x4_bf16(dst_b + 16u + (k << 2u), qh[k], d, mv);
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t ra0[4], ra1[4];
                gmoe_ldmatrix_x4(ra0, &s_A[wm +  0u + a_r][ks * 16u + a_h]);
                gmoe_ldmatrix_x4(ra1, &s_A[wm + 16u + a_r][ks * 16u + a_h]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    gmoe_ldmatrix_x2(rb, &s_B[wn + ns * 8u + b_r][ks * 16u + b_c]);
                    gmoe_mma_m16n8k16_bf16(c0[0][ns], c1[0][ns], c2[0][ns], c3[0][ns],
                                           ra0[0], ra0[1], ra0[2], ra0[3], rb[0], rb[1]);
                    gmoe_mma_m16n8k16_bf16(c0[1][ns], c1[1][ns], c2[1][ns], c3[1][ns],
                                           ra1[0], ra1[1], ra1[2], ra1[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
            const uint32_t lm0 = wm + mt * 16u + gg, lm1 = lm0 + 8u;
            const int32_t out_row0 = (lm0 < mc) ? (y_by_sorted_slot ? sorted_slot[m0 + lm0] : static_cast<int32_t>(m0 + lm0)) : -1;
            const int32_t out_row1 = (lm1 < mc) ? (y_by_sorted_slot ? sorted_slot[m0 + lm1] : static_cast<int32_t>(m0 + lm1)) : -1;
            if (y_bf16 != nullptr) {
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t gc = n0 + wn + ns * 8u + t2;
                    if (out_row0 >= 0) {
                        __nv_bfloat16* yr = y_bf16 + static_cast<size_t>(out_row0) * N;
                        if (gc + 1u < N) *reinterpret_cast<uint32_t*>(yr + gc) = gmoe_pack_bf16x2(c0[mt][ns], c1[mt][ns]);
                        else if (gc < N) yr[gc] = __float2bfloat16_rn(c0[mt][ns]);
                    }
                    if (out_row1 >= 0) {
                        __nv_bfloat16* yr = y_bf16 + static_cast<size_t>(out_row1) * N;
                        if (gc + 1u < N) *reinterpret_cast<uint32_t*>(yr + gc) = gmoe_pack_bf16x2(c2[mt][ns], c3[mt][ns]);
                        else if (gc < N) yr[gc] = __float2bfloat16_rn(c2[mt][ns]);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const uint32_t gc = n0 + wn + ns * 8u + t2;
                    if (out_row0 >= 0) {
                        float* yr = y_f32 + static_cast<size_t>(out_row0) * N;
                        if (gc + 0u < N) yr[gc + 0u] = c0[mt][ns];
                        if (gc + 1u < N) yr[gc + 1u] = c1[mt][ns];
                    }
                    if (out_row1 >= 0) {
                        float* yr = y_f32 + static_cast<size_t>(out_row1) * N;
                        if (gc + 0u < N) yr[gc + 0u] = c2[mt][ns];
                        if (gc + 1u < N) yr[gc + 1u] = c3[mt][ns];
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

static inline cudaError_t dispatch_gmoe_dp4a_proj(
    const GgufMoeProj& p,
    const int32_t* d_top_ids,
    const int8_t* d_xq8, const float* d_xsc, const float* d_xsum,
    float* d_y_slots, uint32_t M, uint32_t top_k,
    uint32_t ep_start, uint32_t ep_end, uint32_t x_is_slot,
    bool enable_pdl, cudaStream_t stream)
{
    const uint32_t n_slots = M * top_k;
    auto go256 = [&](auto tag, auto rpw_tag) -> cudaError_t {
        constexpr uint32_t C = decltype(tag)::value;
        constexpr int R = decltype(rpw_tag)::value;
        const dim3 grid((p.N + static_cast<uint32_t>(8 * R) - 1u) / static_cast<uint32_t>(8 * R), n_slots);
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
            k_gmoe_dp4a_b256_pdl<C, R>,
            p.d_w, p.expert_bytes, p.d_tab, d_top_ids, d_xq8, d_xsc, d_xsum, d_y_slots,
            M, top_k, p.N, p.K, ep_start, ep_end, x_is_slot);
    };
    auto go32 = [&](auto tag) -> cudaError_t {
        constexpr uint32_t K32 = decltype(tag)::value;
        const dim3 grid((p.N + 31u) >> 5u, n_slots);
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
            k_gmoe_dp4a_b32_pdl<K32, 4>,
            p.d_w, p.expert_bytes, p.d_tab, d_top_ids, d_xq8, d_xsc, d_y_slots,
            M, top_k, p.N, p.K, ep_start, ep_end, x_is_slot);
    };
    switch (p.codec) {
        case GMOE_Q4_K:    return go256(std::integral_constant<uint32_t, GMOE_Q4_K>{},    std::integral_constant<int, 2>{});
        case GMOE_Q5_K:    return go256(std::integral_constant<uint32_t, GMOE_Q5_K>{},    std::integral_constant<int, 2>{});
        case GMOE_Q6_K:    return go256(std::integral_constant<uint32_t, GMOE_Q6_K>{},    std::integral_constant<int, 2>{});
        case GMOE_Q2_K:    return go256(std::integral_constant<uint32_t, GMOE_Q2_K>{},    std::integral_constant<int, 4>{});
        case GMOE_Q3_K:    return go256(std::integral_constant<uint32_t, GMOE_Q3_K>{},    std::integral_constant<int, 4>{});
        case GMOE_IQ4_XS:  return go256(std::integral_constant<uint32_t, GMOE_IQ4_XS>{},  std::integral_constant<int, 4>{});
        case GMOE_IQ3_S:   return go256(std::integral_constant<uint32_t, GMOE_IQ3_S>{},   std::integral_constant<int, 4>{});
        case GMOE_IQ3_XXS: return go256(std::integral_constant<uint32_t, GMOE_IQ3_XXS>{}, std::integral_constant<int, 4>{});
        case GMOE_IQ2_S:   return go256(std::integral_constant<uint32_t, GMOE_IQ2_S>{},   std::integral_constant<int, 4>{});
        case GMOE_IQ2_XS:  return go256(std::integral_constant<uint32_t, GMOE_IQ2_XS>{},  std::integral_constant<int, 4>{});
        case GMOE_IQ2_XXS: return go256(std::integral_constant<uint32_t, GMOE_IQ2_XXS>{}, std::integral_constant<int, 4>{});
        case GMOE_IQ1_S:   return go256(std::integral_constant<uint32_t, GMOE_IQ1_S>{},   std::integral_constant<int, 4>{});
        case GMOE_IQ1_M:   return go256(std::integral_constant<uint32_t, GMOE_IQ1_M>{},   std::integral_constant<int, 4>{});
        case GMOE_Q4_0:    return go32(std::integral_constant<uint32_t, GGUF_B32_Q4_0>{});
        case GMOE_Q8_0:    return go32(std::integral_constant<uint32_t, GGUF_B32_Q8_0>{});
        case GMOE_IQ4_NL:  return go32(std::integral_constant<uint32_t, GGUF_B32_IQ4_NL>{});
        case GMOE_MXFP4:   return go32(std::integral_constant<uint32_t, GGUF_B32_MXFP4>{});
        default: return cudaErrorInvalidValue;
    }
}

static inline cudaError_t dispatch_gmoe_tc_gu_swiglu_bf16(
    const GgufMoeProj& gate,
    const GgufMoeProj& up,
    const float* d_x_in,
    const GgufMoeScratch& sc,
    __nv_bfloat16* d_act_bf16,
    uint32_t max_tiles, bool enable_pdl, cudaStream_t stream)
{
    if (gate.codec != up.codec || gate.N != up.N || gate.K != up.K) return cudaErrorNotSupported;
    const dim3 grid((gate.N + 63u) >> 6u, max_tiles);
    auto go = [&](auto tag) -> cudaError_t {
        constexpr uint32_t C = decltype(tag)::value;
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
            k_gmoe_tc_b256_gu_swiglu_bf16_pdl<C>,
            gate.d_w, gate.expert_bytes, up.d_w, up.expert_bytes, gate.d_tab, up.d_tab,
            d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            d_act_bf16, gate.N, gate.K);
    };
    switch (gate.codec) {
        case GMOE_Q4_K:    return go(std::integral_constant<uint32_t, GMOE_Q4_K>{});
        case GMOE_Q5_K:    return go(std::integral_constant<uint32_t, GMOE_Q5_K>{});
        case GMOE_Q2_K:    return go(std::integral_constant<uint32_t, GMOE_Q2_K>{});
        case GMOE_Q3_K:    return go(std::integral_constant<uint32_t, GMOE_Q3_K>{});
        case GMOE_IQ4_XS:  return go(std::integral_constant<uint32_t, GMOE_IQ4_XS>{});
        case GMOE_IQ3_S:   return go(std::integral_constant<uint32_t, GMOE_IQ3_S>{});
        case GMOE_IQ3_XXS: return go(std::integral_constant<uint32_t, GMOE_IQ3_XXS>{});
        case GMOE_IQ2_S:   return go(std::integral_constant<uint32_t, GMOE_IQ2_S>{});
        case GMOE_IQ2_XS:  return go(std::integral_constant<uint32_t, GMOE_IQ2_XS>{});
        case GMOE_IQ2_XXS: return go(std::integral_constant<uint32_t, GMOE_IQ2_XXS>{});
        case GMOE_IQ1_S:   return go(std::integral_constant<uint32_t, GMOE_IQ1_S>{});
        case GMOE_IQ1_M:   return go(std::integral_constant<uint32_t, GMOE_IQ1_M>{});
        default: return cudaErrorNotSupported;
    }
}

static inline cudaError_t dispatch_gmoe_tc_proj(
    const GgufMoeProj& p,
    const float* d_x_f32,
    const __nv_bfloat16* d_x_bf16,
    const GgufMoeScratch& sc,
    float* d_y_f32,
    __nv_bfloat16* d_y_bf16,
    uint32_t max_tiles, uint32_t x_is_slot, uint32_t y_by_sorted_slot,
    bool enable_pdl, cudaStream_t stream)
{
    const dim3 grid((p.N + 63u) >> 6u, max_tiles);
    auto go256 = [&](auto tag) -> cudaError_t {
        constexpr uint32_t C = decltype(tag)::value;
        return be_launch_pdl(stream, grid, dim3(256u), 0, enable_pdl,
            k_gmoe_tc_b256_pdl<C>,
            p.d_w, p.expert_bytes, p.d_tab, d_x_f32, d_x_bf16, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            d_y_f32, d_y_bf16, p.N, p.K, x_is_slot, y_by_sorted_slot);
    };
    auto go32 = [&](auto tag) -> cudaError_t {
        constexpr uint32_t K32 = decltype(tag)::value;
        return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl,
            k_gmoe_tc_b32_pdl<K32>,
            p.d_w, p.expert_bytes, p.d_tab, d_x_f32, d_x_bf16, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            d_y_f32, d_y_bf16, p.N, p.K, x_is_slot, y_by_sorted_slot);
    };
    switch (p.codec) {
        case GMOE_Q4_K:    return go256(std::integral_constant<uint32_t, GMOE_Q4_K>{});
        case GMOE_Q5_K:    return go256(std::integral_constant<uint32_t, GMOE_Q5_K>{});
        case GMOE_Q6_K:    return go256(std::integral_constant<uint32_t, GMOE_Q6_K>{});
        case GMOE_Q2_K:    return go256(std::integral_constant<uint32_t, GMOE_Q2_K>{});
        case GMOE_Q3_K:    return go256(std::integral_constant<uint32_t, GMOE_Q3_K>{});
        case GMOE_IQ4_XS:  return go256(std::integral_constant<uint32_t, GMOE_IQ4_XS>{});
        case GMOE_IQ3_S:   return go256(std::integral_constant<uint32_t, GMOE_IQ3_S>{});
        case GMOE_IQ3_XXS: return go256(std::integral_constant<uint32_t, GMOE_IQ3_XXS>{});
        case GMOE_IQ2_S:   return go256(std::integral_constant<uint32_t, GMOE_IQ2_S>{});
        case GMOE_IQ2_XS:  return go256(std::integral_constant<uint32_t, GMOE_IQ2_XS>{});
        case GMOE_IQ2_XXS: return go256(std::integral_constant<uint32_t, GMOE_IQ2_XXS>{});
        case GMOE_IQ1_S:   return go256(std::integral_constant<uint32_t, GMOE_IQ1_S>{});
        case GMOE_IQ1_M:   return go256(std::integral_constant<uint32_t, GMOE_IQ1_M>{});
        case GMOE_Q4_0:    return go32(std::integral_constant<uint32_t, GGUF_B32_Q4_0>{});
        case GMOE_Q8_0:    return go32(std::integral_constant<uint32_t, GGUF_B32_Q8_0>{});
        case GMOE_IQ4_NL:  return go32(std::integral_constant<uint32_t, GGUF_B32_IQ4_NL>{});
        case GMOE_MXFP4:   return go32(std::integral_constant<uint32_t, GGUF_B32_MXFP4>{});
        default: return cudaErrorInvalidValue;
    }
}

/* Unified Zero-Sync GGUF 3D MoE Forward:
 *   - M <= 16 (or force_dp4a): Zero-sync GPU-routed DP4A (Law-7 0-ULP, CUDA-Graph safe!)
 *   - M >= 17: Zero-sync GPU-planned Fused Gate+Up+SwiGLU -> BF16 -> Down(BF16) -> Reduce! */
static inline cudaError_t launch_gguf_moe_forward(
    const GgufMoeProj& gate,
    const GgufMoeProj& up,
    const GgufMoeProj& down,
    const float*   d_x,
    const int32_t* d_top_ids,
    const float*   d_top_w,
    int8_t*        d_xq8,
    float*         d_xsc,
    float*         d_xsum,
    float*         d_y_out,
    GgufMoeScratch& sc,
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t ep_end,
    bool force_dp4a, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t I = gate.N, H = down.N, E_loc = gate.E_loc;
    if (M == 0u || top_k == 0u || E_loc == 0u) return cudaErrorInvalidValue;
    if (!sc.ensure(M, top_k, I, H, E_loc)) return cudaErrorMemoryAllocation;

    uint32_t launches = 0u;
    cudaError_t err = cudaSuccess;
    if (M <= 16u || force_dp4a || E_loc > 512u) {
        err = launch_gguf_quant_x_q8_g32(d_x, d_xq8, d_xsc, d_xsum, M, H, stream, enable_pdl);
        if (err != cudaSuccess) return err;
        err = dispatch_gmoe_dp4a_proj(gate, d_top_ids, d_xq8, d_xsc, d_xsum, sc.d_gate,
                                      M, top_k, ep_start, ep_end, 0u, enable_pdl, stream);
        if (err != cudaSuccess) return err;
        err = dispatch_gmoe_dp4a_proj(up, d_top_ids, d_xq8, d_xsc, d_xsum, sc.d_up,
                                      M, top_k, ep_start, ep_end, 0u, enable_pdl, stream);
        if (err != cudaSuccess) return err;
        err = be_launch_pdl(stream, dim3(I >> 5u, M * top_k), dim3(32u), 0, enable_pdl,
                            k_gmoe_swiglu_q8_pdl, sc.d_gate, sc.d_up,
                            sc.d_act_q8, sc.d_act_sc, sc.d_act_sum, M * top_k, I);
        if (err != cudaSuccess) return err;
        err = dispatch_gmoe_dp4a_proj(down, d_top_ids, sc.d_act_q8, sc.d_act_sc, sc.d_act_sum, sc.d_down_slots,
                                      M, top_k, ep_start, ep_end, 1u, enable_pdl, stream);
        if (err != cudaSuccess) return err;
        const uint32_t red_gx = ((H & 3u) == 0u) ? (((H >> 2u) + 255u) >> 8u) : ((H + 255u) >> 8u);
        err = be_launch_pdl(stream, dim3(red_gx, M), dim3(256u), 0, enable_pdl,
                            k_gmoe_weighted_reduce_pdl, sc.d_down_slots, d_top_ids, d_top_w, d_y_out,
                            M, top_k, H, ep_start, ep_end);
        if (err != cudaSuccess) return err;
        launches = 6u;
    } else {
        const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tile);
        err = be_launch_pdl(stream, dim3(1u), dim3(256u), 0, enable_pdl,
                            k_gmoe_group_plan_pdl, d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
                            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                            M, top_k, ep_start, E_loc, max_tiles);
        if (err != cudaSuccess) return err;
        __nv_bfloat16* d_act_bf16  = reinterpret_cast<__nv_bfloat16*>(sc.d_act_f32);
        __nv_bfloat16* d_down_bf16 = reinterpret_cast<__nv_bfloat16*>(sc.d_down_slots);
        err = dispatch_gmoe_tc_gu_swiglu_bf16(gate, up, d_x, sc, d_act_bf16, max_tiles, enable_pdl, stream);
        if (err == cudaSuccess) {
            err = dispatch_gmoe_tc_proj(down, nullptr, d_act_bf16, sc, nullptr, d_down_bf16,
                                        max_tiles, 1u, 1u, enable_pdl, stream);
            if (err != cudaSuccess) return err;
            launches = 4u;
        } else if (err == cudaErrorNotSupported) {
            err = dispatch_gmoe_tc_proj(gate, d_x, nullptr, sc, sc.d_gate, nullptr, max_tiles, 0u, 0u, enable_pdl, stream);
            if (err != cudaSuccess) return err;
            err = dispatch_gmoe_tc_proj(up,   d_x, nullptr, sc, sc.d_up,   nullptr, max_tiles, 0u, 0u, enable_pdl, stream);
            if (err != cudaSuccess) return err;
            const size_t n_act = static_cast<size_t>(M) * top_k * I;
            const unsigned act_gx = ((n_act & 3ULL) == 0ULL)
                ? static_cast<unsigned>(((n_act >> 2u) + 255ULL) >> 8u)
                : static_cast<unsigned>((n_act + 255ULL) >> 8u);
            err = be_launch_pdl(stream, dim3(act_gx), dim3(256u), 0, enable_pdl,
                                k_gmoe_swiglu_f32_pdl, sc.d_gate, sc.d_up, sc.d_act_f32, n_act);
            if (err != cudaSuccess) return err;
            err = dispatch_gmoe_tc_proj(down, sc.d_act_f32, nullptr, sc, nullptr, d_down_bf16,
                                        max_tiles, 1u, 1u, enable_pdl, stream);
            if (err != cudaSuccess) return err;
            launches = 6u;
        } else {
            return err;
        }
        const uint32_t red_gx = ((H & 7u) == 0u) ? (((H >> 3u) + 255u) >> 8u) : ((H + 255u) >> 8u);
        err = be_launch_pdl(stream, dim3(red_gx, M), dim3(256u), 0, enable_pdl,
                            k_gmoe_weighted_reduce_bf16_pdl, d_down_bf16, d_top_ids, d_top_w, d_y_out,
                            M, top_k, H, ep_start, ep_end);
        if (err != cudaSuccess) return err;
    }
    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

} // namespace bloodengine::spark::gguf_moe

/* ============================================================================
 * SUBSYSTEM 4: Zero-Sync GPU-Planned Fused EXL3 MoE TC Prefill (`namespace bloodengine::spark::exl3_moe`)
 *
 *   Eliminates per-expert host loops, host syncs, 128x128 weight FWHTs, and BF16 weight DRAM bounces!
 *   Key mathematical identity:
 *     (X * su * H_128) * W_codebook^T * H_128 * sv / 128 == X * W_eff^T
 *   Key hardware identity:
 *     EXL3 16x16 lane-decode layout `(tr=(lane&3)*2, tc0=lane>>2, tc1=tc0+8)` is 100% IDENTICAL
 *     to two `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32` B-fragments directly in registers (0 weight SMEM)!
 *   Total per-layer launches for M>=17 EXL3 MoE Prefill: ONLY 4 (plan -> fused GU+SwiGLU+FWHT -> Down+FWHT -> reduce)!
 * ============================================================================ */

namespace bloodengine::spark::exl3_moe {

using namespace bloodengine::spark::exl3_gguf_detail;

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
    return launch_pdl_impl(stream, grid, block, shared_mem_bytes, enable_pdl, kernel, args...);
}

struct Exl3MoeProj {
    const uint16_t* d_w            = nullptr; /* [E_loc, K_pad/16, N_pad/16, 8*bits2] */
    const float*    d_su           = nullptr; /* [K_in] or [E_loc, K_in] */
    const float*    d_sv           = nullptr; /* [E_loc, N_out] */
    size_t          expert_u16     = 0u;      /* uint16_t stride per expert */
    uint32_t        E_loc          = 0u;
    uint32_t        N_out          = 0u;
    uint32_t        N_pad          = 0u;
    uint32_t        K_in           = 0u;
    uint32_t        K_pad          = 0u;
    uint32_t        bits2          = 0u;
    uint32_t        variant        = 2u;      /* 0=QTIP, 1=MCG, 2=MUL1 */
    uint32_t        su_per_expert  = 1u;
};

template <uint32_t BITS2_SPEC>
struct Exl3MoeRingSmem {
    uint32_t dummy;
    __device__ __forceinline__ uint32_t* warp_ptr(uint32_t) { return &dummy; }
};

template <>
struct Exl3MoeRingSmem<0u> {
    uint32_t ring[8][65];
    __device__ __forceinline__ uint32_t* warp_ptr(uint32_t warp) { return ring[warp]; }
};

template <uint32_t VARIANT, uint32_t BITS2_SPEC>
static __device__ __forceinline__ void exl3_moe_decode_tile16(
    const uint16_t* __restrict__ tile_u16,
    uint32_t*       __restrict__ my_ring,
    uint32_t lane, uint32_t bits2, float (&w)[8])
{
    if constexpr (BITS2_SPEC == 8u) {
        (void)my_ring; (void)bits2;
        exl3::exl3_decode_lane8_bits8<VARIANT>(reinterpret_cast<const uint32_t*>(tile_u16), lane, w);
    } else if constexpr (BITS2_SPEC >= 2u && BITS2_SPEC <= 7u) {
        (void)my_ring; (void)bits2;
        exl3::exl3_decode_lane8_const_le8<VARIANT, BITS2_SPEC>(reinterpret_cast<const uint32_t*>(tile_u16), lane, w);
    } else if constexpr (BITS2_SPEC >= 9u && BITS2_SPEC <= 16u) {
        (void)my_ring; (void)bits2;
        exl3::exl3_decode_lane8_const_2reg<VARIANT, BITS2_SPEC>(reinterpret_cast<const uint32_t*>(tile_u16), lane, w);
    } else {
        if (bits2 <= 8u && ((reinterpret_cast<uintptr_t>(tile_u16) & 3ULL) == 0ULL)) {
            exl3::exl3_decode_lane8_le8<VARIANT>(reinterpret_cast<const uint32_t*>(tile_u16), lane, bits2, w);
        } else {
            exl3::exl3_decode_lane8_generic<VARIANT>(tile_u16, my_ring, lane, bits2, w);
        }
    }
}

/* Kernel 1: Fused EXL3 Gate + Up + Post-FWHT-128 + SwiGLU + Pre-Down(su_down + FWHT-128) -> BF16!
 *   - BM=64, BN=128 (1 Hadamard-128 block), BK=128 (8 tk steps per sync), Block=256 (8 warps)
 *   - Zero weight SMEM (EXL3 lane decode maps 1:1 to mma.sync.m16n8k16 B-fragments in registers!)
 *   - Zero d_xhad / d_gate / d_up DRAM traffic; outputs Hadamard-ready act_had_bf16[slots, N_pad]! */
template <uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(256, 2) void k_exl3_moe_tc_gu_swiglu_fwht_pdl(
    const uint16_t* __restrict__ g_w,
    const float*    __restrict__ g_su,
    const float*    __restrict__ g_sv,
    size_t          g_es,
    uint32_t        g_bits2,
    uint32_t        g_su_pe,
    const uint16_t* __restrict__ u_w,
    const float*    __restrict__ u_su,
    const float*    __restrict__ u_sv,
    size_t          u_es,
    uint32_t        u_bits2,
    uint32_t        u_su_pe,
    const float*    __restrict__ d_su,
    uint32_t        d_su_pe,
    const float*    __restrict__ x_f32,       /* [M, K_in] */
    const int32_t*  __restrict__ sorted_tok,  /* [n_slots] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    __nv_bfloat16*  __restrict__ act_had_bf16, /* [n_slots, N_pad] sorted order */
    uint32_t N_out, uint32_t N_pad, uint32_t K_in, uint32_t K_pad,
    uint32_t act_kind, float clamp_limit)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        uint16_t s_A[64][136];
        float    s_ep[16][129];
    } s_u;
    __shared__ __align__(16) uint16_t s_gate[64][128];
    __shared__ int32_t s_tok[64];
    __shared__ Exl3MoeRingSmem<BITS2_SPEC> s_ring;

    const uint32_t tile_id = blockIdx.y;
    const uint32_t n0      = blockIdx.x << 7u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    if (tile_id < num_tiles[0] && n0 < N_pad) {
        const uint32_t le   = static_cast<uint32_t>(tile_exp[tile_id]);
        const uint32_t m0   = tile_m0[tile_id];
        const uint32_t mc   = tile_mc[tile_id];
        const uint32_t tn   = N_pad >> 4u;
        const uint32_t tn_w = (n0 >> 4u) + warp;
        const uint32_t a_r  = lane & 15u;
        const uint32_t a_h  = (lane >> 4u) << 3u;
        const uint32_t gg   = lane >> 2u;
        const uint32_t t2   = (lane & 3u) << 1u;

        if (tid < 64u) {
            s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        }
        __syncthreads();

        auto run_gemm = [&](const uint16_t* w_exp, const float* su_ptr, uint32_t b2,
                            float (&c0)[4], float (&c1)[4], float (&c2)[4], float (&c3)[4],
                            float (&d0)[4], float (&d1)[4], float (&d2)[4], float (&d3)[4]) {
            const uint32_t words = b2 << 3u;
            const size_t tk_stride = static_cast<size_t>(tn) * words;
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                c0[mi] = 0.0f; c1[mi] = 0.0f; c2[mi] = 0.0f; c3[mi] = 0.0f;
                d0[mi] = 0.0f; d1[mi] = 0.0f; d2[mi] = 0.0f; d3[mi] = 0.0f;
            }
            for (uint32_t k0 = 0u; k0 < K_pad; k0 += 128u) {
                const uint32_t c_k0 = k0 + lane;
                const float su0 = (c_k0 +  0u < K_in) ? (su_ptr ? __ldg(&su_ptr[c_k0 +  0u]) : 1.0f) : 0.0f;
                const float su1 = (c_k0 + 32u < K_in) ? (su_ptr ? __ldg(&su_ptr[c_k0 + 32u]) : 1.0f) : 0.0f;
                const float su2 = (c_k0 + 64u < K_in) ? (su_ptr ? __ldg(&su_ptr[c_k0 + 64u]) : 1.0f) : 0.0f;
                const float su3 = (c_k0 + 96u < K_in) ? (su_ptr ? __ldg(&su_ptr[c_k0 + 96u]) : 1.0f) : 0.0f;

                for (uint32_t rb = 0u; rb < 64u; rb += 8u) {
                    const uint32_t r   = rb + warp;
                    const int32_t  tok = s_tok[r];
                    if (tok >= 0) {
                        const float* xr = x_f32 + static_cast<size_t>(tok) * K_in;
                        float v0 = (c_k0 +  0u < K_in) ? (__ldg(&xr[c_k0 +  0u]) * su0) : 0.0f;
                        float v1 = (c_k0 + 32u < K_in) ? (__ldg(&xr[c_k0 + 32u]) * su1) : 0.0f;
                        float v2 = (c_k0 + 64u < K_in) ? (__ldg(&xr[c_k0 + 64u]) * su2) : 0.0f;
                        float v3 = (c_k0 + 96u < K_in) ? (__ldg(&xr[c_k0 + 96u]) * su3) : 0.0f;
                        exl3::exl3_warp_fwht128_strided32(v0, v1, v2, v3, lane);
                        s_u.s_A[r][lane +  0u] = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
                        s_u.s_A[r][lane + 32u] = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
                        s_u.s_A[r][lane + 64u] = __bfloat16_as_ushort(__float2bfloat16_rn(v2));
                        s_u.s_A[r][lane + 96u] = __bfloat16_as_ushort(__float2bfloat16_rn(v3));
                    } else {
                        s_u.s_A[r][lane +  0u] = 0u;
                        s_u.s_A[r][lane + 32u] = 0u;
                        s_u.s_A[r][lane + 64u] = 0u;
                        s_u.s_A[r][lane + 96u] = 0u;
                    }
                }
                __syncthreads();

                const uint32_t tk_base = k0 >> 4u;
                const uint16_t* w_col = w_exp + static_cast<size_t>(tn_w) * words;
                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint16_t* tile_p = w_col + static_cast<size_t>(tk_base + ks) * tk_stride;
                    float wv[8];
                    exl3_moe_decode_tile16<VARIANT, BITS2_SPEC>(tile_p, s_ring.warp_ptr(warp), lane, b2, wv);
                    const uint32_t b0_0 = gguf_moe::gmoe_pack_bf16x2(wv[0], wv[1]);
                    const uint32_t b1_0 = gguf_moe::gmoe_pack_bf16x2(wv[2], wv[3]);
                    const uint32_t b0_1 = gguf_moe::gmoe_pack_bf16x2(wv[4], wv[5]);
                    const uint32_t b1_1 = gguf_moe::gmoe_pack_bf16x2(wv[6], wv[7]);

                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        uint32_t ra[4];
                        gguf_moe::gmoe_ldmatrix_x4(ra, &s_u.s_A[mi * 16u + a_r][ks * 16u + a_h]);
                        gguf_moe::gmoe_mma_m16n8k16_bf16(c0[mi], c1[mi], c2[mi], c3[mi],
                                                         ra[0], ra[1], ra[2], ra[3], b0_0, b1_0);
                        gguf_moe::gmoe_mma_m16n8k16_bf16(d0[mi], d1[mi], d2[mi], d3[mi],
                                                         ra[0], ra[1], ra[2], ra[3], b0_1, b1_1);
                    }
                }
                __syncthreads();
            }
        };

        float c0[4], c1[4], c2[4], c3[4];
        float d0[4], d1[4], d2[4], d3[4];

        /* Pass 1: Gate GEMM -> Post-FWHT-128 * g_sv / 128 -> s_gate[64][128] BF16 */
        const uint16_t* gw_e  = g_w + static_cast<size_t>(le) * g_es;
        const float*    gsu_e = g_su ? (g_su + (g_su_pe ? static_cast<size_t>(le) * K_in : 0u)) : nullptr;
        const float*    gsv_e = g_sv ? (g_sv + static_cast<size_t>(le) * N_out) : nullptr;
        run_gemm(gw_e, gsu_e, (BITS2_SPEC > 0u) ? BITS2_SPEC : g_bits2, c0, c1, c2, c3, d0, d1, d2, d3);

        const uint32_t gn0 = n0 + lane;
        const float gsv0 = (gn0 +  0u < N_out) ? ((gsv_e ? __ldg(&gsv_e[gn0 +  0u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float gsv1 = (gn0 + 32u < N_out) ? ((gsv_e ? __ldg(&gsv_e[gn0 + 32u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float gsv2 = (gn0 + 64u < N_out) ? ((gsv_e ? __ldg(&gsv_e[gn0 + 64u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float gsv3 = (gn0 + 96u < N_out) ? ((gsv_e ? __ldg(&gsv_e[gn0 + 96u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;

        #pragma unroll
        for (uint32_t mi = 0u; mi < 4u; ++mi) {
            const uint32_t wcol = warp << 4u;
            s_u.s_ep[gg     ][wcol + t2 +  0u] = c0[mi];
            s_u.s_ep[gg     ][wcol + t2 +  1u] = c1[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  0u] = c2[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  1u] = c3[mi];
            s_u.s_ep[gg     ][wcol + t2 +  8u] = d0[mi];
            s_u.s_ep[gg     ][wcol + t2 +  9u] = d1[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  8u] = d2[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  9u] = d3[mi];
            __syncthreads();

            #pragma unroll
            for (uint32_t rh = 0u; rh < 2u; ++rh) {
                const uint32_t r_sub = warp + (rh << 3u);
                const uint32_t r_loc = mi * 16u + r_sub;
                if (r_loc < mc) {
                    float v0 = s_u.s_ep[r_sub][lane +  0u];
                    float v1 = s_u.s_ep[r_sub][lane + 32u];
                    float v2 = s_u.s_ep[r_sub][lane + 64u];
                    float v3 = s_u.s_ep[r_sub][lane + 96u];
                    exl3::exl3_warp_fwht128_strided32(v0, v1, v2, v3, lane);
                    s_gate[r_loc][lane +  0u] = __bfloat16_as_ushort(__float2bfloat16_rn(v0 * gsv0));
                    s_gate[r_loc][lane + 32u] = __bfloat16_as_ushort(__float2bfloat16_rn(v1 * gsv1));
                    s_gate[r_loc][lane + 64u] = __bfloat16_as_ushort(__float2bfloat16_rn(v2 * gsv2));
                    s_gate[r_loc][lane + 96u] = __bfloat16_as_ushort(__float2bfloat16_rn(v3 * gsv3));
                }
            }
            __syncthreads();
        }

        /* Pass 2: Up GEMM -> Post-FWHT-128 * u_sv / 128 -> SwiGLU(g, u) * d_su -> FWHT-128 -> act_had_bf16 */
        const uint16_t* uw_e  = u_w + static_cast<size_t>(le) * u_es;
        const float*    usu_e = u_su ? (u_su + (u_su_pe ? static_cast<size_t>(le) * K_in : 0u)) : nullptr;
        const float*    usv_e = u_sv ? (u_sv + static_cast<size_t>(le) * N_out) : nullptr;
        const float*    dsu_e = d_su ? (d_su + (d_su_pe ? static_cast<size_t>(le) * N_out : 0u)) : nullptr;
        run_gemm(uw_e, usu_e, (BITS2_SPEC > 0u) ? BITS2_SPEC : u_bits2, c0, c1, c2, c3, d0, d1, d2, d3);

        const float usv0 = (gn0 +  0u < N_out) ? ((usv_e ? __ldg(&usv_e[gn0 +  0u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float usv1 = (gn0 + 32u < N_out) ? ((usv_e ? __ldg(&usv_e[gn0 + 32u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float usv2 = (gn0 + 64u < N_out) ? ((usv_e ? __ldg(&usv_e[gn0 + 64u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float usv3 = (gn0 + 96u < N_out) ? ((usv_e ? __ldg(&usv_e[gn0 + 96u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float dsu0 = (gn0 +  0u < N_out) ? (dsu_e ? __ldg(&dsu_e[gn0 +  0u]) : 1.0f) : 0.0f;
        const float dsu1 = (gn0 + 32u < N_out) ? (dsu_e ? __ldg(&dsu_e[gn0 + 32u]) : 1.0f) : 0.0f;
        const float dsu2 = (gn0 + 64u < N_out) ? (dsu_e ? __ldg(&dsu_e[gn0 + 64u]) : 1.0f) : 0.0f;
        const float dsu3 = (gn0 + 96u < N_out) ? (dsu_e ? __ldg(&dsu_e[gn0 + 96u]) : 1.0f) : 0.0f;

        #pragma unroll
        for (uint32_t mi = 0u; mi < 4u; ++mi) {
            const uint32_t wcol = warp << 4u;
            s_u.s_ep[gg     ][wcol + t2 +  0u] = c0[mi];
            s_u.s_ep[gg     ][wcol + t2 +  1u] = c1[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  0u] = c2[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  1u] = c3[mi];
            s_u.s_ep[gg     ][wcol + t2 +  8u] = d0[mi];
            s_u.s_ep[gg     ][wcol + t2 +  9u] = d1[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  8u] = d2[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  9u] = d3[mi];
            __syncthreads();

            #pragma unroll
            for (uint32_t rh = 0u; rh < 2u; ++rh) {
                const uint32_t r_sub = warp + (rh << 3u);
                const uint32_t r_loc = mi * 16u + r_sub;
                if (r_loc < mc) {
                    float u0 = s_u.s_ep[r_sub][lane +  0u];
                    float u1 = s_u.s_ep[r_sub][lane + 32u];
                    float u2 = s_u.s_ep[r_sub][lane + 64u];
                    float u3 = s_u.s_ep[r_sub][lane + 96u];
                    exl3::exl3_warp_fwht128_strided32(u0, u1, u2, u3, lane);
                    const float gv0 = __bfloat162float(__ushort_as_bfloat16(s_gate[r_loc][lane +  0u]));
                    const float gv1 = __bfloat162float(__ushort_as_bfloat16(s_gate[r_loc][lane + 32u]));
                    const float gv2 = __bfloat162float(__ushort_as_bfloat16(s_gate[r_loc][lane + 64u]));
                    const float gv3 = __bfloat162float(__ushort_as_bfloat16(s_gate[r_loc][lane + 96u]));
                    float a0 = eval_mlp_act(gv0, u0 * usv0, act_kind, clamp_limit) * dsu0;
                    float a1 = eval_mlp_act(gv1, u1 * usv1, act_kind, clamp_limit) * dsu1;
                    float a2 = eval_mlp_act(gv2, u2 * usv2, act_kind, clamp_limit) * dsu2;
                    float a3 = eval_mlp_act(gv3, u3 * usv3, act_kind, clamp_limit) * dsu3;
                    exl3::exl3_warp_fwht128_strided32(a0, a1, a2, a3, lane);
                    __nv_bfloat16* dst = act_had_bf16 + static_cast<size_t>(m0 + r_loc) * N_pad + gn0;
                    dst[ 0u] = __float2bfloat16_rn(a0);
                    dst[32u] = __float2bfloat16_rn(a1);
                    dst[64u] = __float2bfloat16_rn(a2);
                    dst[96u] = __float2bfloat16_rn(a3);
                }
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* Kernel 2: EXL3 MoE Down TC GEMM + Post-FWHT-128 * sv_down / 128 -> BF16 down_slots (scattered by sorted_slot)!
 *   - Consumes pre-Hadamard `act_had_bf16` directly via vectorized uint4 SMEM loads (ONLY 17.5 KiB SMEM -> 4 blocks/SM!) */
template <uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(256, 2) void k_exl3_moe_tc_down_fwht_pdl(
    const uint16_t*      __restrict__ d_w,
    const float*         __restrict__ d_sv,
    size_t               d_es,
    uint32_t             d_bits2,
    const __nv_bfloat16* __restrict__ act_had_bf16,    /* [n_slots, K_pad] sorted order */
    const int32_t*       __restrict__ sorted_slot,     /* [n_slots] */
    const int32_t*       __restrict__ tile_exp,
    const uint32_t*      __restrict__ tile_m0,
    const uint32_t*      __restrict__ tile_mc,
    const uint32_t*      __restrict__ num_tiles,
    __nv_bfloat16*       __restrict__ down_slots_bf16, /* [n_slots, N_out] original slot order */
    uint32_t N_out, uint32_t N_pad, uint32_t K_pad)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        uint16_t s_A[64][136];
        float    s_ep[16][129];
    } s_u;
    __shared__ int32_t s_slot[64];
    __shared__ Exl3MoeRingSmem<BITS2_SPEC> s_ring;

    const uint32_t tile_id = blockIdx.y;
    const uint32_t n0      = blockIdx.x << 7u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    if (tile_id < num_tiles[0] && n0 < N_pad) {
        const uint32_t le     = static_cast<uint32_t>(tile_exp[tile_id]);
        const uint32_t m0     = tile_m0[tile_id];
        const uint32_t mc     = tile_mc[tile_id];
        const uint32_t tn     = N_pad >> 4u;
        const uint32_t tn_w   = (n0 >> 4u) + warp;
        const uint32_t b2     = (BITS2_SPEC > 0u) ? BITS2_SPEC : d_bits2;
        const uint32_t words  = b2 << 3u;
        const size_t tk_str   = static_cast<size_t>(tn) * words;
        const uint16_t* w_col = d_w + static_cast<size_t>(le) * d_es + static_cast<size_t>(tn_w) * words;
        const uint32_t a_r    = lane & 15u;
        const uint32_t a_h    = (lane >> 4u) << 3u;
        const uint32_t gg     = lane >> 2u;
        const uint32_t t2     = (lane & 3u) << 1u;
        const uint32_t sub_r  = lane >> 4u;
        const uint32_t sub_c  = (lane & 15u) << 3u;

        if (tid < 64u) {
            s_slot[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
        }
        __syncthreads();

        float c0[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0}, c3[4] = {0,0,0,0};
        float d0[4] = {0,0,0,0}, d1[4] = {0,0,0,0}, d2[4] = {0,0,0,0}, d3[4] = {0,0,0,0};

        for (uint32_t k0 = 0u; k0 < K_pad; k0 += 128u) {
            #pragma unroll
            for (uint32_t rb = 0u; rb < 64u; rb += 16u) {
                const uint32_t r = rb + (warp << 1u) + sub_r;
                if (r < mc) {
                    *reinterpret_cast<uint4*>(&s_u.s_A[r][sub_c]) =
                        __ldg(reinterpret_cast<const uint4*>(
                            act_had_bf16 + static_cast<size_t>(m0 + r) * K_pad + k0 + sub_c));
                } else {
                    *reinterpret_cast<uint4*>(&s_u.s_A[r][sub_c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            const uint32_t tk_base = k0 >> 4u;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint16_t* tile_p = w_col + static_cast<size_t>(tk_base + ks) * tk_str;
                float wv[8];
                exl3_moe_decode_tile16<VARIANT, BITS2_SPEC>(tile_p, s_ring.warp_ptr(warp), lane, b2, wv);
                const uint32_t b0_0 = gguf_moe::gmoe_pack_bf16x2(wv[0], wv[1]);
                const uint32_t b1_0 = gguf_moe::gmoe_pack_bf16x2(wv[2], wv[3]);
                const uint32_t b0_1 = gguf_moe::gmoe_pack_bf16x2(wv[4], wv[5]);
                const uint32_t b1_1 = gguf_moe::gmoe_pack_bf16x2(wv[6], wv[7]);

                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    uint32_t ra[4];
                    gguf_moe::gmoe_ldmatrix_x4(ra, &s_u.s_A[mi * 16u + a_r][ks * 16u + a_h]);
                    gguf_moe::gmoe_mma_m16n8k16_bf16(c0[mi], c1[mi], c2[mi], c3[mi],
                                                     ra[0], ra[1], ra[2], ra[3], b0_0, b1_0);
                    gguf_moe::gmoe_mma_m16n8k16_bf16(d0[mi], d1[mi], d2[mi], d3[mi],
                                                     ra[0], ra[1], ra[2], ra[3], b0_1, b1_1);
                }
            }
            __syncthreads();
        }

        const float* dsv_e = d_sv ? (d_sv + static_cast<size_t>(le) * N_out) : nullptr;
        const uint32_t gn0 = n0 + lane;
        const float sv0 = (gn0 +  0u < N_out) ? ((dsv_e ? __ldg(&dsv_e[gn0 +  0u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float sv1 = (gn0 + 32u < N_out) ? ((dsv_e ? __ldg(&dsv_e[gn0 + 32u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float sv2 = (gn0 + 64u < N_out) ? ((dsv_e ? __ldg(&dsv_e[gn0 + 64u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;
        const float sv3 = (gn0 + 96u < N_out) ? ((dsv_e ? __ldg(&dsv_e[gn0 + 96u]) : 1.0f) * (1.0f / 128.0f)) : 0.0f;

        #pragma unroll
        for (uint32_t mi = 0u; mi < 4u; ++mi) {
            const uint32_t wcol = warp << 4u;
            s_u.s_ep[gg     ][wcol + t2 +  0u] = c0[mi];
            s_u.s_ep[gg     ][wcol + t2 +  1u] = c1[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  0u] = c2[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  1u] = c3[mi];
            s_u.s_ep[gg     ][wcol + t2 +  8u] = d0[mi];
            s_u.s_ep[gg     ][wcol + t2 +  9u] = d1[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  8u] = d2[mi];
            s_u.s_ep[gg + 8u][wcol + t2 +  9u] = d3[mi];
            __syncthreads();

            #pragma unroll
            for (uint32_t rh = 0u; rh < 2u; ++rh) {
                const uint32_t r_sub = warp + (rh << 3u);
                const uint32_t r_loc = mi * 16u + r_sub;
                const int32_t  slot  = (r_loc < mc) ? s_slot[r_loc] : -1;
                if (slot >= 0) {
                    float v0 = s_u.s_ep[r_sub][lane +  0u];
                    float v1 = s_u.s_ep[r_sub][lane + 32u];
                    float v2 = s_u.s_ep[r_sub][lane + 64u];
                    float v3 = s_u.s_ep[r_sub][lane + 96u];
                    exl3::exl3_warp_fwht128_strided32(v0, v1, v2, v3, lane);
                    __nv_bfloat16* dst = down_slots_bf16 + static_cast<size_t>(slot) * N_out;
                    if (gn0 +  0u < N_out) dst[gn0 +  0u] = __float2bfloat16_rn(v0 * sv0);
                    if (gn0 + 32u < N_out) dst[gn0 + 32u] = __float2bfloat16_rn(v1 * sv1);
                    if (gn0 + 64u < N_out) dst[gn0 + 64u] = __float2bfloat16_rn(v2 * sv2);
                    if (gn0 + 96u < N_out) dst[gn0 + 96u] = __float2bfloat16_rn(v3 * sv3);
                }
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_exl3_moe_prefill_tc(
    const Exl3MoeProj& gate,
    const Exl3MoeProj& up,
    const Exl3MoeProj& down,
    const float*   d_x,
    const int32_t* d_top_ids,
    const float*   d_top_w,
    float*         d_y_out,
    gguf_moe::GgufMoeScratch& sc,
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t ep_end,
    uint32_t act_kind, float clamp_limit,
    bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t E_loc = gate.E_loc;
    const uint32_t H     = down.N_out;
    const uint32_t I_pad = gate.N_pad;
    if (M == 0u || top_k == 0u || E_loc == 0u || E_loc > 512u) return cudaErrorInvalidValue;
    if ((gate.K_pad & 127u) != 0u || (I_pad & 127u) != 0u ||
        (down.K_pad & 127u) != 0u || (down.N_pad & 127u) != 0u ||
        down.K_pad != I_pad) {
        return cudaErrorInvalidValue;
    }
    if (!sc.ensure(M, top_k, (gate.N_out > I_pad) ? gate.N_out : I_pad, H, E_loc)) {
        return cudaErrorMemoryAllocation;
    }

    const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tile);
    cudaError_t err = be_launch_pdl(
        stream, dim3(1u), dim3(256u), 0, enable_pdl,
        gguf_moe::k_gmoe_group_plan_pdl,
        d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
        sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
        M, top_k, ep_start, E_loc, max_tiles);
    if (err != cudaSuccess) return err;

    __nv_bfloat16* d_act_had = reinterpret_cast<__nv_bfloat16*>(sc.d_act_f32);
    __nv_bfloat16* d_dn_bf16 = reinterpret_cast<__nv_bfloat16*>(sc.d_down_slots);

    const dim3 gu_grid(I_pad >> 7u, max_tiles);
    auto run_gu = [&](auto var_tag, auto b2_tag) -> cudaError_t {
        constexpr uint32_t V  = decltype(var_tag)::value;
        constexpr uint32_t B2 = decltype(b2_tag)::value;
        return be_launch_pdl(
            stream, gu_grid, dim3(256u), 0, enable_pdl,
            k_exl3_moe_tc_gu_swiglu_fwht_pdl<V, B2>,
            gate.d_w, gate.d_su, gate.d_sv, gate.expert_u16, gate.bits2, gate.su_per_expert,
            up.d_w,   up.d_su,   up.d_sv,   up.expert_u16,   up.bits2,   up.su_per_expert,
            down.d_su, down.su_per_expert,
            d_x, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            d_act_had, gate.N_out, I_pad, gate.K_in, gate.K_pad, act_kind, clamp_limit);
    };
    if (gate.variant == 2u && up.variant == 2u && gate.bits2 == up.bits2) {
        switch (gate.bits2) {
            case 3u: err = run_gu(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 3u>{}); break;
            case 4u: err = run_gu(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 4u>{}); break;
            case 5u: err = run_gu(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 5u>{}); break;
            case 6u: err = run_gu(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 6u>{}); break;
            case 7u: err = run_gu(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 7u>{}); break;
            case 8u: err = run_gu(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 8u>{}); break;
            default: err = run_gu(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 0u>{}); break;
        }
    } else if (gate.variant == 1u && up.variant == 1u) {
        err = run_gu(std::integral_constant<uint32_t, 1u>{}, std::integral_constant<uint32_t, 0u>{});
    } else if (gate.variant == 0u && up.variant == 0u) {
        err = run_gu(std::integral_constant<uint32_t, 0u>{}, std::integral_constant<uint32_t, 0u>{});
    } else {
        return cudaErrorNotSupported;
    }
    if (err != cudaSuccess) return err;

    const dim3 dn_grid(down.N_pad >> 7u, max_tiles);
    auto run_dn = [&](auto var_tag, auto b2_tag) -> cudaError_t {
        constexpr uint32_t V  = decltype(var_tag)::value;
        constexpr uint32_t B2 = decltype(b2_tag)::value;
        return be_launch_pdl(
            stream, dn_grid, dim3(256u), 0, enable_pdl,
            k_exl3_moe_tc_down_fwht_pdl<V, B2>,
            down.d_w, down.d_sv, down.expert_u16, down.bits2,
            d_act_had, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            d_dn_bf16, down.N_out, down.N_pad, down.K_pad);
    };
    if (down.variant == 2u) {
        switch (down.bits2) {
            case 3u: err = run_dn(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 3u>{}); break;
            case 4u: err = run_dn(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 4u>{}); break;
            case 5u: err = run_dn(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 5u>{}); break;
            case 6u: err = run_dn(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 6u>{}); break;
            case 7u: err = run_dn(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 7u>{}); break;
            case 8u: err = run_dn(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 8u>{}); break;
            default: err = run_dn(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 0u>{}); break;
        }
    } else if (down.variant == 1u) {
        err = run_dn(std::integral_constant<uint32_t, 1u>{}, std::integral_constant<uint32_t, 0u>{});
    } else {
        err = run_dn(std::integral_constant<uint32_t, 0u>{}, std::integral_constant<uint32_t, 0u>{});
    }
    if (err != cudaSuccess) return err;

    const uint32_t red_gx = ((H & 7u) == 0u) ? (((H >> 3u) + 255u) >> 8u) : ((H + 255u) >> 8u);
    err = be_launch_pdl(
        stream, dim3(red_gx, M), dim3(256u), 0, enable_pdl,
        gguf_moe::k_gmoe_weighted_reduce_bf16_pdl,
        d_dn_bf16, d_top_ids, d_top_w, d_y_out, M, top_k, H, ep_start, ep_end);
    if (err != cudaSuccess) return err;

    if (out_launches) *out_launches = 4u;
    return cudaSuccess;
}

} // namespace bloodengine::spark::exl3_moe

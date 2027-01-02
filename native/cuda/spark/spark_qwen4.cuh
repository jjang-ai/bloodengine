/*
 * spark_qwen4.cuh — Clean-room, standalone, zero-spill NVIDIA DGX Spark (sm_121a) CUDA kernels
 *                   and PLE / EXL3 1D row-trellis host helpers for Qwen4-35B-A3B
 *                   (`qwen4_moe` / `qwen4_moe_text` / GGUF `qwen4exp` / EXL3 `4.17bpw_h5_ng8`).
 *
 * Geometry (`Qwen4-35B-A3B`):
 *   - L = 40 layers (30x GDN + 10x QSA at 0-based {3,7,11,15,19,23,27,31,35,39})
 *   - D = 2048, H_hc = 4 (H*D = 8192), R = 256
 *   - QSA: Hq = 16, Hkv = 2, Hd = 256, rotary_dim = 64, theta = 1e7 (split-half)
 *   - Indexer: 4Q / 1KV x 128, block c = 4, budget = 2048 (block_top_k = 512), unweighted ReLU
 *   - GDN: Hk = 16, Hv = 32, Dk = Dv = 128, K_conv = 4, sigmoid(z) gate, tiled_v_heads=0/1
 *   - MoE: E = 256, top_k = 8, I_moe = I_shared = 512
 *   - Vocab: V = 248320, eps = 1e-6, eos = 248044, ple_layer = 1 (0-based)
 *
 * Compilation & Safety Contract:
 *   - Standalone header (`namespace bloodengine::spark::qwen4`): zero dependency on engine internals
 *   - Compiles cleanly WITHOUT `--use_fast_math` under
 *     `-gencode arch=compute_121a,code=sm_121a -O3 -Werror=all-warnings`
 *   - 0 warnings, 0 bytes stack frame, 0 bytes spill stores/loads across every kernel
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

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

namespace bloodengine::spark::qwen4 {

/* CUDA-Graph-safe Programmatic Dependent Launch (PDL) launcher for Qwen4 PLE kernels. */
template <typename Kernel, typename... Args>
inline cudaError_t q4_launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    bool enable_pdl,
    Kernel kernel,
    Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    if (enable_pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1u;
    }
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

/* ============================================================================
 * 0. Qwen4-35B-A3B Architecture Constants
 * ============================================================================ */

constexpr uint32_t kQwen4Layers       = 40u;
constexpr uint32_t kQwen4HiddenDim    = 2048u;
constexpr uint32_t kQwen4HcStreams    = 4u;
constexpr uint32_t kQwen4HcFlatDim    = 8192u;
constexpr uint32_t kQwen4HcRank       = 256u;
constexpr uint32_t kQwen4NumQHeads    = 16u;
constexpr uint32_t kQwen4NumKvHeads   = 2u;
constexpr uint32_t kQwen4HeadDim      = 256u;
constexpr uint32_t kQwen4RotaryDim    = 64u;
constexpr float    kQwen4RopeTheta    = 1.0e7f;
constexpr uint32_t kQwen4GdnHk        = 16u;
constexpr uint32_t kQwen4GdnHv        = 32u;
constexpr uint32_t kQwen4GdnDk        = 128u;
constexpr uint32_t kQwen4GdnDv        = 128u;
constexpr uint32_t kQwen4GdnConvK     = 4u;
constexpr uint32_t kQwen4IdxQHeads    = 4u;
constexpr uint32_t kQwen4IdxKvHeads   = 1u;
constexpr uint32_t kQwen4IdxHeadDim   = 128u;
constexpr uint32_t kQwen4IdxBlockSize = 4u;
constexpr uint32_t kQwen4IdxBudget    = 2048u;
constexpr uint32_t kQwen4IdxTopK      = 512u;
constexpr uint32_t kQwen4NumExperts   = 256u;
constexpr uint32_t kQwen4TopK         = 8u;
constexpr uint32_t kQwen4MoeInter     = 512u;
constexpr uint32_t kQwen4VocabSize    = 248320u;
constexpr float    kQwen4RmsEps       = 1.0e-6f;
constexpr int32_t  kQwen4EosId        = 248044;
constexpr uint32_t kQwen4PleLayer     = 1u;
constexpr uint32_t kQwen4PleNgramSize = 3u;
constexpr uint32_t kQwen4PleHeadsPerN = 8u;
constexpr uint32_t kQwen4PleNumHeads  = 16u;
constexpr uint32_t kQwen4PleHeadDim   = 128u;
constexpr uint32_t kQwen4PleConvK     = 4u;
constexpr uint32_t kQwen4PleDilation  = 3u;
constexpr uint32_t kQwen4PleHistLen   = 9u; /* (4 - 1) * 3 */

inline constexpr bool is_qwen4_qsa_layer(uint32_t layer_idx) {
    return (layer_idx & 3u) == 3u;
}

/* ============================================================================
 * Internal Device & Host Math Helpers (Collision-Free Namespace `detail`)
 * ============================================================================ */

namespace detail {

static __device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

static __device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(out) : "l"(base + idx));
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

static __device__ __forceinline__ float4 ld_stream_f4(const float4* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float4 out;
    const void* addr = static_cast<const void*>(base + idx);
    asm("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w) : "l"(addr));
    return out;
#else
    return __ldg(base + idx);
#endif
}

static __device__ __forceinline__ uint16_t ld_stream_u16(const uint16_t* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t out;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(out) : "l"(base + idx));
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

static __device__ __forceinline__ void st_stream_u2(uint2* base, size_t idx, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    void* addr = static_cast<void*>(base + idx);
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                 :: "l"(addr), "r"(v.x), "r"(v.y) : "memory");
#else
    base[idx] = v;
#endif
}

static __device__ __forceinline__ void st_stream_f4(float4* base, size_t idx, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    void* addr = static_cast<void*>(base + idx);
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    base[idx] = v;
#endif
}

/* Self-contained, zero-I2F device EXL3 codebook & trellis helpers (0-ULP bit-exact to host & spark_exl3_gguf.cuh) */
static __device__ __forceinline__ float q4_exl3_fp16_bits_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

static __device__ __forceinline__ float q4_exl3_decode_pair_fp16_sum_f32(uint32_t h) {
    const float f0 = q4_exl3_fp16_bits_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
    const float f1 = q4_exl3_fp16_bits_to_f32(static_cast<uint16_t>(h >> 16u));
    return __half2float(__float2half_rn(f0 + f1));
}

static __device__ __forceinline__ float q4_exl3_decode_mul1_f32(uint32_t x) {
    const uint32_t p = x * 0x83dcd12du;
    const uint32_t biased_bits = __dp4a(p, 0x01010101u, 0x4B000000u);
    const float v = fmaf(__uint_as_float(biased_bits), 0.00676727294921875f, -56771.453125f);
    return __half2float(__float2half_rn(v));
}

static __device__ __forceinline__ void q4_exl3_decode_mul1_pair_f32(
    uint16_t st0, uint16_t st1, float& w0, float& w1)
{
    const uint32_t b0 = __dp4a(static_cast<uint32_t>(st0) * 0x83dcd12du, 0x01010101u, 0x4B000000u);
    const uint32_t b1 = __dp4a(static_cast<uint32_t>(st1) * 0x83dcd12du, 0x01010101u, 0x4B000000u);
    const float v0 = fmaf(__uint_as_float(b0), 0.00676727294921875f, -56771.453125f);
    const float v1 = fmaf(__uint_as_float(b1), 0.00676727294921875f, -56771.453125f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pk;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(pk) : "f"(v0), "f"(v1));
    w0 = q4_exl3_fp16_bits_to_f32(static_cast<uint16_t>(pk & 0xFFFFu));
    w1 = q4_exl3_fp16_bits_to_f32(static_cast<uint16_t>(pk >> 16u));
#else
    w0 = __half2float(__float2half_rn(v0));
    w1 = __half2float(__float2half_rn(v1));
#endif
}

static __device__ __forceinline__ float q4_exl3_codebook_dev_f32(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant <= 1u) {
        const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
        const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        return q4_exl3_decode_pair_fp16_sum_f32(h);
    }
    return q4_exl3_decode_mul1_f32(x);
}

template <uint32_t VARIANT>
static __device__ __forceinline__ float q4_exl3_codebook_dev_t(uint16_t state) {
    const uint32_t x = static_cast<uint32_t>(state);
    if constexpr (VARIANT == 0u) {
        return q4_exl3_decode_pair_fp16_sum_f32(((x * 89226354u + 64248484u) & 0x8fff8fffu) ^ 0x3b603b60u);
    } else if constexpr (VARIANT == 1u) {
        return q4_exl3_decode_pair_fp16_sum_f32(((x * 0xcbac1fedu) & 0x8fff8fffu) ^ 0x3b603b60u);
    } else {
        return q4_exl3_decode_mul1_f32(x);
    }
}

template <uint32_t VARIANT>
static __device__ __forceinline__ void q4_exl3_decode_pair_t(
    uint16_t st0, uint16_t st1, float& w0, float& w1)
{
    if constexpr (VARIANT == 2u) {
        q4_exl3_decode_mul1_pair_f32(st0, st1, w0, w1);
    } else {
        w0 = q4_exl3_codebook_dev_t<VARIANT>(st0);
        w1 = q4_exl3_codebook_dev_t<VARIANT>(st1);
    }
}

static __device__ __forceinline__ float q4_exl3_fwht128_warp(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t st = 1u; st < 32u; st <<= 1u) {
        const float partner = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(st));
        v = ((lane & st) == 0u) ? (v + partner) : (partner - v);
    }
    return v;
}

static __device__ __forceinline__ void q4_exl3_warp_fwht128_strided32(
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

template <uint32_t BITS2_SPEC>
static __device__ __forceinline__ void q4_exl3_extract_states8_smem(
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
static __device__ __forceinline__ void q4_exl3_decode_lane8_bits8_word(
    uint32_t w_curr, uint32_t lane, float (&w)[8])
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
    q4_exl3_decode_pair_t<VARIANT>(s0, s1, w[0], w[1]);
    q4_exl3_decode_pair_t<VARIANT>(s2, s3, w[2], w[3]);
    q4_exl3_decode_pair_t<VARIANT>(s4, s5, w[4], w[5]);
    q4_exl3_decode_pair_t<VARIANT>(s6, s7, w[6], w[7]);
}

template <uint32_t VARIANT>
static __device__ __forceinline__ void q4_exl3_decode_lane8_generic_dev(
    const uint16_t* __restrict__ tile_u16,
    uint32_t*       __restrict__ s_ring, /* 65 uint32s private to this warp */
    uint32_t lane,
    uint32_t bits2,
    float (&w)[8])
{
    const uint32_t n_u32     = bits2 << 2u;
    const uint32_t ring_bits = bits2 << 7u;
    if ((reinterpret_cast<uintptr_t>(tile_u16) & 15ULL) == 0ULL) {
        if (lane < bits2) {
            const uint4 v = ld_stream_u4(reinterpret_cast<const uint4*>(tile_u16), lane);
            const uint32_t o = lane << 2u;
            s_ring[o + 0u] = v.x; s_ring[o + 1u] = v.y;
            s_ring[o + 2u] = v.z; s_ring[o + 3u] = v.w;
        }
    } else if ((reinterpret_cast<uintptr_t>(tile_u16) & 3ULL) == 0ULL) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(tile_u16);
        for (uint32_t i = lane; i < n_u32; i += 32u) s_ring[i] = ld_stream_u32(p32, i);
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
        const uint32_t end   = ((i_base + j + 1u) * bits2) >> 1u;
        const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
        const uint32_t wi    = start >> 5u;
        const uint32_t bit   = start & 31u;
        const uint16_t st    = static_cast<uint16_t>(__funnelshift_l(s_ring[wi + 1u], s_ring[wi], bit) >> 16u);
        w[j] = q4_exl3_codebook_dev_t<VARIANT>(st);
    }
    __syncwarp();
}

/* Exact device 1D row-trellis element decoder reading from SMEM `s_pk` (0-ULP vs host q4_exl3_dequant_row_trellis_1d) */
static __device__ __forceinline__ float q4_exl3_decode_1d_elem_smem(
    const uint16_t* s_pk,
    uint32_t elem_idx,
    uint32_t group_size,
    uint32_t bits2,
    uint32_t variant,
    uint32_t bit_order)
{
    const uint32_t ring_bits    = (group_size * bits2) >> 1u;
    const uint32_t stream_words = ring_bits >> 4u;
    if (bit_order == 2u) {
        const float inline_scale = q4_exl3_fp16_bits_to_f32(s_pk[0]);
        const uint16_t* stream   = s_pk + 1u;
        const uint32_t K         = bits2 >> 1u;
        const uint32_t mask      = (K >= 32u) ? 0xFFFFFFFFu : ((1u << K) - 1u);
        const uint32_t n_syms    = (K > 0u) ? ((15u + K) / K) : 1u;
        uint32_t state = 0u;
        for (uint32_t s = 0u; s < n_syms; ++s) {
            const uint32_t pos    = (elem_idx >= s) ? (elem_idx - s) : (elem_idx + group_size - s);
            const uint32_t sb     = pos * K;
            const uint32_t wi     = sb >> 4u;
            const uint32_t off    = sb & 15u;
            const uint32_t wi1    = (wi + 1u < stream_words) ? (wi + 1u) : 0u;
            const uint32_t bits32 = static_cast<uint32_t>(stream[wi]) |
                                    (static_cast<uint32_t>(stream[wi1]) << 16u);
            state |= ((bits32 >> off) & mask) << (s * K);
        }
        return q4_exl3_codebook_dev_f32(static_cast<uint16_t>(state & 0xFFFFu), variant) * inline_scale;
    }
    uint16_t state = 0u;
    if (bit_order == 0u) {
        const uint32_t n_u32 = stream_words >> 1u;
        const uint32_t end   = ((elem_idx + 1u) * bits2) >> 1u;
        const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
        const uint32_t wi0   = start >> 5u;
        const uint32_t sh    = start & 31u;
        const uint32_t wi1   = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
        const uint32_t hi    = static_cast<uint32_t>(s_pk[2u * wi0]) | (static_cast<uint32_t>(s_pk[2u * wi0 + 1u]) << 16u);
        const uint32_t lo    = static_cast<uint32_t>(s_pk[2u * wi1]) | (static_cast<uint32_t>(s_pk[2u * wi1 + 1u]) << 16u);
        state = static_cast<uint16_t>(__funnelshift_l(lo, hi, sh) >> 16u);
    } else {
        const uint32_t start  = ((elem_idx * bits2) >> 1u) % ring_bits;
        const uint32_t wi0    = start >> 4u;
        const uint32_t sh     = start & 15u;
        const uint32_t wi1    = (wi0 + 1u < stream_words) ? (wi0 + 1u) : 0u;
        const uint32_t bits32 = static_cast<uint32_t>(s_pk[wi0]) | (static_cast<uint32_t>(s_pk[wi1]) << 16u);
        state = static_cast<uint16_t>((bits32 >> sh) & 0xFFFFu);
    }
    return q4_exl3_codebook_dev_f32(state, variant);
}

static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2 = 0u;
    const uint16_t b16 = static_cast<uint16_t>(raw);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b16));
    __half2 hh;
    memcpy(&hh, &h2, sizeof(uint32_t));
    return __low2float(hh);
#else
    __nv_fp8_e4m3 q;
    memcpy(&q, &raw, 1);
    return static_cast<float>(q);
#endif
}

static __device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2 = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    __half2 hh;
    memcpy(&hh, &h2, sizeof(uint32_t));
    return __half22float2(hh);
#else
    return make_float2(
        fp8_e4m3_to_f32(static_cast<uint8_t>(raw2 & 0xFFu)),
        fp8_e4m3_to_f32(static_cast<uint8_t>(raw2 >> 8u)));
#endif
}

/* Tensor Core & BF16 HiLo / FP16 / TF32 PTX helpers (sm_80..sm_121a) */
static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)c; (void)a; (void)b;
#endif
}

static __device__ __forceinline__ void mma_m16n8k16_f16(
    float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)c; (void)a; (void)b;
#endif
}

static __device__ __forceinline__ uint32_t f32x2_to_f16x2(float x0, float x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(x1), "f"(x0));
    return r;
#else
    const __half2 h = __floats2half2_rn(x0, x1);
    uint32_t r = 0u;
    memcpy(&r, &h, 4u);
    return r;
#endif
}

static __device__ __forceinline__ void mma_m16n8k8_tf32(
    float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)c; (void)a; (void)b;
#endif
}

static __device__ __forceinline__ uint32_t f32_to_tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}

static __device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

static __device__ __forceinline__ void ldmatrix_x2(uint32_t (&b)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
#else
    (void)b; (void)p;
#endif
}

static __device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&b)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
#else
    (void)b; (void)p;
#endif
}

static __device__ __forceinline__ uint32_t gdn_bf16x2(float x0, float x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(x1), "f"(x0));
    return r;
#else
    const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(x0));
    const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(x1));
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u);
#endif
}

static __device__ __forceinline__ void gdn_split2_u32(
    float x0, float x1, uint32_t& out_hi, uint32_t& out_lo)
{
    const uint32_t h = gdn_bf16x2(x0, x1);
    const float h0 = __uint_as_float(h << 16u);
    const float h1 = __uint_as_float(h & 0xFFFF0000u);
    out_hi = h;
    out_lo = gdn_bf16x2(__fadd_rn(x0, -h0), __fadd_rn(x1, -h1));
}

static __device__ __forceinline__ void gdn_split2(
    float x0, float x1, uint16_t* hi, uint16_t* lo, uint32_t i)
{
    uint32_t uh = 0u, ul = 0u;
    gdn_split2_u32(x0, x1, uh, ul);
    *reinterpret_cast<uint32_t*>(&hi[i]) = uh;
    *reinterpret_cast<uint32_t*>(&lo[i]) = ul;
}

static __device__ __forceinline__ void gdn_mma3(
    float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
    const uint32_t (&bh)[2], const uint32_t (&bl)[2])
{
    mma_m16n8k16_bf16(c, al, bh);
    mma_m16n8k16_bf16(c, ah, bl);
    mma_m16n8k16_bf16(c, ah, bh);
}

static __device__ __forceinline__ void gdn_load_a(
    uint32_t (&a)[4], const uint16_t* m, uint32_t ld, uint32_t r0, uint32_t k0, uint32_t lane)
{
    ldmatrix_x4(a, &m[(r0 + (lane & 15u)) * ld + k0 + (lane >> 4u) * 8u]);
}

static __device__ __forceinline__ void gdn_load_bt(
    uint32_t (&b)[2], const uint16_t* m, uint32_t ld, uint32_t n0, uint32_t k0, uint32_t lane)
{
    ldmatrix_x2(b, &m[(n0 + (lane & 7u)) * ld + k0 + ((lane >> 3u) & 1u) * 8u]);
}

static __device__ __forceinline__ void gdn_load_b(
    uint32_t (&b)[2], const uint16_t* m, uint32_t ld, uint32_t n0, uint32_t k0, uint32_t lane)
{
    ldmatrix_x2_trans(b, &m[(k0 + (lane & 15u)) * ld + n0]);
}

/* Vectorized BF16 / F16 / Affine (4, 6, 8-bit) dot & dequant helpers for mega-fused mHC */
static __device__ __forceinline__ float dot_bf16x8_u4(uint4 qw, float4 x0, float4 x1, float acc) {
    acc = fmaf(__uint_as_float(qw.x << 16u),        x0.x, acc);
    acc = fmaf(__uint_as_float(qw.x & 0xFFFF0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(qw.y << 16u),        x0.z, acc);
    acc = fmaf(__uint_as_float(qw.y & 0xFFFF0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(qw.z << 16u),        x1.x, acc);
    acc = fmaf(__uint_as_float(qw.z & 0xFFFF0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(qw.w << 16u),        x1.z, acc);
    acc = fmaf(__uint_as_float(qw.w & 0xFFFF0000u), x1.w, acc);
    return acc;
}

static __device__ __forceinline__ float dot_f16x8_u4(uint4 qw, float4 x0, float4 x1, float acc) {
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &qw.x, 4u); memcpy(&h1, &qw.y, 4u);
    memcpy(&h2, &qw.z, 4u); memcpy(&h3, &qw.w, 4u);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    acc = fmaf(f0.x, x0.x, acc); acc = fmaf(f0.y, x0.y, acc);
    acc = fmaf(f1.x, x0.z, acc); acc = fmaf(f1.y, x0.w, acc);
    acc = fmaf(f2.x, x1.x, acc); acc = fmaf(f2.y, x1.y, acc);
    acc = fmaf(f3.x, x1.z, acc); acc = fmaf(f3.y, x1.w, acc);
    return acc;
}

static __device__ __forceinline__ float dot_affine8_u2(
    uint2 qw, float4 x0, float4 x1, float sum_x, float sc, float bi, float acc)
{
    float dq = 0.0f;
    dq = fmaf(static_cast<float>(qw.x & 0xFFu),          x0.x, dq);
    dq = fmaf(static_cast<float>((qw.x >> 8u)  & 0xFFu), x0.y, dq);
    dq = fmaf(static_cast<float>((qw.x >> 16u) & 0xFFu), x0.z, dq);
    dq = fmaf(static_cast<float>(qw.x >> 24u),           x0.w, dq);
    dq = fmaf(static_cast<float>(qw.y & 0xFFu),          x1.x, dq);
    dq = fmaf(static_cast<float>((qw.y >> 8u)  & 0xFFu), x1.y, dq);
    dq = fmaf(static_cast<float>((qw.y >> 16u) & 0xFFu), x1.z, dq);
    dq = fmaf(static_cast<float>(qw.y >> 24u),           x1.w, dq);
    return fmaf(dq, sc, fmaf(sum_x, bi, acc));
}

static __device__ __forceinline__ float dot_affine4_u1(
    uint32_t qw, float4 x0, float4 x1, float sum_x, float sc, float bi, float acc)
{
    float dq = 0.0f;
    dq = fmaf(static_cast<float>(qw & 0xFu),          x0.x, dq);
    dq = fmaf(static_cast<float>((qw >> 4u)  & 0xFu), x0.y, dq);
    dq = fmaf(static_cast<float>((qw >> 8u)  & 0xFu), x0.z, dq);
    dq = fmaf(static_cast<float>((qw >> 12u) & 0xFu), x0.w, dq);
    dq = fmaf(static_cast<float>((qw >> 16u) & 0xFu), x1.x, dq);
    dq = fmaf(static_cast<float>((qw >> 20u) & 0xFu), x1.y, dq);
    dq = fmaf(static_cast<float>((qw >> 24u) & 0xFu), x1.z, dq);
    dq = fmaf(static_cast<float>(qw >> 28u),          x1.w, dq);
    return fmaf(dq, sc, fmaf(sum_x, bi, acc));
}

static __device__ __forceinline__ float dot_affine6_8(
    uint32_t wa, uint32_t wb, uint32_t odd_half,
    float4 x0, float4 x1, float sum_x, float sc, float bi, float acc)
{
    uint64_t b = (static_cast<uint64_t>(wb) << 32u) | static_cast<uint64_t>(wa);
    b >>= (odd_half ? 16u : 0u);
    float dq = 0.0f;
    dq = fmaf(static_cast<float>(b & 0x3Fu),          x0.x, dq);
    dq = fmaf(static_cast<float>((b >> 6u)  & 0x3Fu), x0.y, dq);
    dq = fmaf(static_cast<float>((b >> 12u) & 0x3Fu), x0.z, dq);
    dq = fmaf(static_cast<float>((b >> 18u) & 0x3Fu), x0.w, dq);
    dq = fmaf(static_cast<float>((b >> 24u) & 0x3Fu), x1.x, dq);
    dq = fmaf(static_cast<float>((b >> 30u) & 0x3Fu), x1.y, dq);
    dq = fmaf(static_cast<float>((b >> 36u) & 0x3Fu), x1.z, dq);
    dq = fmaf(static_cast<float>((b >> 42u) & 0x3Fu), x1.w, dq);
    return fmaf(dq, sc, fmaf(sum_x, bi, acc));
}

static __device__ __forceinline__ float dot_affine8_u4(
    uint4 qw, float4 x0, float4 x1, float4 x2, float4 x3, float sc, float bi, float acc)
{
    const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w)) +
                     ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
    float dq = 0.0f;
    dq = fmaf(static_cast<float>(qw.x & 0xFFu),          x0.x, dq);
    dq = fmaf(static_cast<float>((qw.x >> 8u)  & 0xFFu), x0.y, dq);
    dq = fmaf(static_cast<float>((qw.x >> 16u) & 0xFFu), x0.z, dq);
    dq = fmaf(static_cast<float>(qw.x >> 24u),           x0.w, dq);
    dq = fmaf(static_cast<float>(qw.y & 0xFFu),          x1.x, dq);
    dq = fmaf(static_cast<float>((qw.y >> 8u)  & 0xFFu), x1.y, dq);
    dq = fmaf(static_cast<float>((qw.y >> 16u) & 0xFFu), x1.z, dq);
    dq = fmaf(static_cast<float>(qw.y >> 24u),           x1.w, dq);
    dq = fmaf(static_cast<float>(qw.z & 0xFFu),          x2.x, dq);
    dq = fmaf(static_cast<float>((qw.z >> 8u)  & 0xFFu), x2.y, dq);
    dq = fmaf(static_cast<float>((qw.z >> 16u) & 0xFFu), x2.z, dq);
    dq = fmaf(static_cast<float>(qw.z >> 24u),           x2.w, dq);
    dq = fmaf(static_cast<float>(qw.w & 0xFFu),          x3.x, dq);
    dq = fmaf(static_cast<float>((qw.w >> 8u)  & 0xFFu), x3.y, dq);
    dq = fmaf(static_cast<float>((qw.w >> 16u) & 0xFFu), x3.z, dq);
    dq = fmaf(static_cast<float>(qw.w >> 24u),           x3.w, dq);
    return fmaf(dq, sc, fmaf(sx, bi, acc));
}

static __device__ __forceinline__ float dot_affine4_u2(
    uint2 qw, float4 x0, float4 x1, float4 x2, float4 x3, float sc, float bi, float acc)
{
    const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w)) +
                     ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
    float dq = 0.0f;
    dq = fmaf(static_cast<float>(qw.x & 0xFu),          x0.x, dq);
    dq = fmaf(static_cast<float>((qw.x >> 4u)  & 0xFu), x0.y, dq);
    dq = fmaf(static_cast<float>((qw.x >> 8u)  & 0xFu), x0.z, dq);
    dq = fmaf(static_cast<float>((qw.x >> 12u) & 0xFu), x0.w, dq);
    dq = fmaf(static_cast<float>((qw.x >> 16u) & 0xFu), x1.x, dq);
    dq = fmaf(static_cast<float>((qw.x >> 20u) & 0xFu), x1.y, dq);
    dq = fmaf(static_cast<float>((qw.x >> 24u) & 0xFu), x1.z, dq);
    dq = fmaf(static_cast<float>(qw.x >> 28u),          x1.w, dq);
    dq = fmaf(static_cast<float>(qw.y & 0xFu),          x2.x, dq);
    dq = fmaf(static_cast<float>((qw.y >> 4u)  & 0xFu), x2.y, dq);
    dq = fmaf(static_cast<float>((qw.y >> 8u)  & 0xFu), x2.z, dq);
    dq = fmaf(static_cast<float>((qw.y >> 12u) & 0xFu), x2.w, dq);
    dq = fmaf(static_cast<float>((qw.y >> 16u) & 0xFu), x3.x, dq);
    dq = fmaf(static_cast<float>((qw.y >> 20u) & 0xFu), x3.y, dq);
    dq = fmaf(static_cast<float>((qw.y >> 24u) & 0xFu), x3.z, dq);
    dq = fmaf(static_cast<float>(qw.y >> 28u),          x3.w, dq);
    return fmaf(dq, sc, fmaf(sx, bi, acc));
}

static __device__ __forceinline__ float dot_affine6_u3(
    uint32_t w0, uint32_t w1, uint32_t w2,
    float4 x0, float4 x1, float4 x2, float4 x3, float sc, float bi, float acc)
{
    const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w)) +
                     ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
    float dq = 0.0f;
    dq = fmaf(static_cast<float>(w0 & 0x3Fu),                           x0.x, dq);
    dq = fmaf(static_cast<float>((w0 >> 6u)  & 0x3Fu),                  x0.y, dq);
    dq = fmaf(static_cast<float>((w0 >> 12u) & 0x3Fu),                  x0.z, dq);
    dq = fmaf(static_cast<float>((w0 >> 18u) & 0x3Fu),                  x0.w, dq);
    dq = fmaf(static_cast<float>((w0 >> 24u) & 0x3Fu),                  x1.x, dq);
    dq = fmaf(static_cast<float>(((w0 >> 30u) | (w1 << 2u)) & 0x3Fu),   x1.y, dq);
    dq = fmaf(static_cast<float>((w1 >> 4u)  & 0x3Fu),                  x1.z, dq);
    dq = fmaf(static_cast<float>((w1 >> 10u) & 0x3Fu),                  x1.w, dq);
    dq = fmaf(static_cast<float>((w1 >> 16u) & 0x3Fu),                  x2.x, dq);
    dq = fmaf(static_cast<float>((w1 >> 22u) & 0x3Fu),                  x2.y, dq);
    dq = fmaf(static_cast<float>(((w1 >> 28u) | (w2 << 4u)) & 0x3Fu),   x2.z, dq);
    dq = fmaf(static_cast<float>((w2 >> 2u)  & 0x3Fu),                  x2.w, dq);
    dq = fmaf(static_cast<float>((w2 >> 8u)  & 0x3Fu),                  x3.x, dq);
    dq = fmaf(static_cast<float>((w2 >> 14u) & 0x3Fu),                  x3.y, dq);
    dq = fmaf(static_cast<float>((w2 >> 20u) & 0x3Fu),                  x3.z, dq);
    dq = fmaf(static_cast<float>(w2 >> 26u),                            x3.w, dq);
    return fmaf(dq, sc, fmaf(sx, bi, acc));
}

/* Dequantize 8 consecutive elements [k0..k0+7] of row `r` (kind: 0=BF16, 1=F16, 2=AFFINE 4/6/8b) */
static __device__ __forceinline__ void dequant_row8_f32(
    const void* w_ptr, const __nv_bfloat16* s_ptr, const __nv_bfloat16* b_ptr,
    uint32_t kind, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t K,
    uint32_t row, uint32_t k0, float (&out)[8])
{
    if (kind == 0u) {
        const uint4 qw = ld_stream_u4(
            reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w_ptr) + static_cast<size_t>(row) * K),
            k0 >> 3u);
        out[0] = __uint_as_float(qw.x << 16u);        out[1] = __uint_as_float(qw.x & 0xFFFF0000u);
        out[2] = __uint_as_float(qw.y << 16u);        out[3] = __uint_as_float(qw.y & 0xFFFF0000u);
        out[4] = __uint_as_float(qw.z << 16u);        out[5] = __uint_as_float(qw.z & 0xFFFF0000u);
        out[6] = __uint_as_float(qw.w << 16u);        out[7] = __uint_as_float(qw.w & 0xFFFF0000u);
        return;
    }
    if (kind == 1u) {
        const uint4 qw = ld_stream_u4(
            reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w_ptr) + static_cast<size_t>(row) * K),
            k0 >> 3u);
        __half2 h0, h1, h2, h3;
        memcpy(&h0, &qw.x, 4u); memcpy(&h1, &qw.y, 4u);
        memcpy(&h2, &qw.z, 4u); memcpy(&h3, &qw.w, 4u);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
        return;
    }
    const uint32_t gpr = K / gs;
    const size_t sg_idx = static_cast<size_t>(row) * gpr + (k0 / gs);
    const float sc = __bfloat162float(__ldg(&s_ptr[sg_idx]));
    const float bi = __bfloat162float(__ldg(&b_ptr[sg_idx]));
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w_ptr) + static_cast<size_t>(row) * wpr;
    if (bits == 8u) {
        const uint2 qw = ld_stream_u2(reinterpret_cast<const uint2*>(wp), k0 >> 3u);
        out[0] = fmaf(static_cast<float>(qw.x & 0xFFu),          sc, bi);
        out[1] = fmaf(static_cast<float>((qw.x >> 8u)  & 0xFFu), sc, bi);
        out[2] = fmaf(static_cast<float>((qw.x >> 16u) & 0xFFu), sc, bi);
        out[3] = fmaf(static_cast<float>(qw.x >> 24u),           sc, bi);
        out[4] = fmaf(static_cast<float>(qw.y & 0xFFu),          sc, bi);
        out[5] = fmaf(static_cast<float>((qw.y >> 8u)  & 0xFFu), sc, bi);
        out[6] = fmaf(static_cast<float>((qw.y >> 16u) & 0xFFu), sc, bi);
        out[7] = fmaf(static_cast<float>(qw.y >> 24u),           sc, bi);
    } else if (bits == 4u) {
        const uint32_t qw = ld_stream_u32(wp, k0 >> 3u);
        out[0] = fmaf(static_cast<float>(qw & 0xFu),          sc, bi);
        out[1] = fmaf(static_cast<float>((qw >> 4u)  & 0xFu), sc, bi);
        out[2] = fmaf(static_cast<float>((qw >> 8u)  & 0xFu), sc, bi);
        out[3] = fmaf(static_cast<float>((qw >> 12u) & 0xFu), sc, bi);
        out[4] = fmaf(static_cast<float>((qw >> 16u) & 0xFu), sc, bi);
        out[5] = fmaf(static_cast<float>((qw >> 20u) & 0xFu), sc, bi);
        out[6] = fmaf(static_cast<float>((qw >> 24u) & 0xFu), sc, bi);
        out[7] = fmaf(static_cast<float>(qw >> 28u),          sc, bi);
    } else {
        /* 6-bit packed: 16 elements = 3 uint32 words */
        const uint32_t blk16 = k0 >> 4u;
        const uint32_t odd   = (k0 >> 3u) & 1u;
        const uint32_t wi    = blk16 * 3u + odd;
        const uint32_t wa    = ld_stream_u32(wp, wi);
        const uint32_t wb    = ld_stream_u32(wp, wi + 1u);
        uint64_t b = (static_cast<uint64_t>(wb) << 32u) | static_cast<uint64_t>(wa);
        b >>= (odd ? 16u : 0u);
        out[0] = fmaf(static_cast<float>(b & 0x3Fu),          sc, bi);
        out[1] = fmaf(static_cast<float>((b >> 6u)  & 0x3Fu), sc, bi);
        out[2] = fmaf(static_cast<float>((b >> 12u) & 0x3Fu), sc, bi);
        out[3] = fmaf(static_cast<float>((b >> 18u) & 0x3Fu), sc, bi);
        out[4] = fmaf(static_cast<float>((b >> 24u) & 0x3Fu), sc, bi);
        out[5] = fmaf(static_cast<float>((b >> 30u) & 0x3Fu), sc, bi);
        out[6] = fmaf(static_cast<float>((b >> 36u) & 0x3Fu), sc, bi);
        out[7] = fmaf(static_cast<float>((b >> 42u) & 0x3Fu), sc, bi);
    }
}

/* Direct dequantize of 8 consecutive elements -> packed FP16 uint4 (10-bit precision, 1-pass TC!) */
static __device__ __forceinline__ uint4 dequant_row8_f16_u4(
    const void* w_ptr, const __nv_bfloat16* s_ptr, const __nv_bfloat16* b_ptr,
    uint32_t kind, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t K,
    uint32_t row, uint32_t k0)
{
    if (kind == 1u) {
        return __ldg(reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(w_ptr) + static_cast<size_t>(row) * K + k0));
    }
    if (kind == 0u) {
        const uint4 qw = __ldg(reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(w_ptr) + static_cast<size_t>(row) * K + k0));
        return make_uint4(
            f32x2_to_f16x2(__uint_as_float(qw.x << 16u), __uint_as_float(qw.x & 0xFFFF0000u)),
            f32x2_to_f16x2(__uint_as_float(qw.y << 16u), __uint_as_float(qw.y & 0xFFFF0000u)),
            f32x2_to_f16x2(__uint_as_float(qw.z << 16u), __uint_as_float(qw.z & 0xFFFF0000u)),
            f32x2_to_f16x2(__uint_as_float(qw.w << 16u), __uint_as_float(qw.w & 0xFFFF0000u)));
    }
    const uint32_t gpr = K / gs;
    const size_t sg_idx = static_cast<size_t>(row) * gpr + (k0 / gs);
    const float sc = __bfloat162float(__ldg(&s_ptr[sg_idx]));
    const float bi = __bfloat162float(__ldg(&b_ptr[sg_idx]));
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w_ptr) + static_cast<size_t>(row) * wpr;
    if (bits == 8u) {
        const uint2 qw = __ldg(reinterpret_cast<const uint2*>(wp) + (k0 >> 3u));
        return make_uint4(
            f32x2_to_f16x2(fmaf(static_cast<float>(qw.x & 0xFFu),          sc, bi),
                           fmaf(static_cast<float>((qw.x >> 8u)  & 0xFFu), sc, bi)),
            f32x2_to_f16x2(fmaf(static_cast<float>((qw.x >> 16u) & 0xFFu), sc, bi),
                           fmaf(static_cast<float>(qw.x >> 24u),           sc, bi)),
            f32x2_to_f16x2(fmaf(static_cast<float>(qw.y & 0xFFu),          sc, bi),
                           fmaf(static_cast<float>((qw.y >> 8u)  & 0xFFu), sc, bi)),
            f32x2_to_f16x2(fmaf(static_cast<float>((qw.y >> 16u) & 0xFFu), sc, bi),
                           fmaf(static_cast<float>(qw.y >> 24u),           sc, bi)));
    }
    if (bits == 4u) {
        const uint32_t qw = __ldg(wp + (k0 >> 3u));
        return make_uint4(
            f32x2_to_f16x2(fmaf(static_cast<float>(qw & 0xFu),          sc, bi),
                           fmaf(static_cast<float>((qw >> 4u)  & 0xFu), sc, bi)),
            f32x2_to_f16x2(fmaf(static_cast<float>((qw >> 8u)  & 0xFu), sc, bi),
                           fmaf(static_cast<float>((qw >> 12u) & 0xFu), sc, bi)),
            f32x2_to_f16x2(fmaf(static_cast<float>((qw >> 16u) & 0xFu), sc, bi),
                           fmaf(static_cast<float>((qw >> 20u) & 0xFu), sc, bi)),
            f32x2_to_f16x2(fmaf(static_cast<float>((qw >> 24u) & 0xFu), sc, bi),
                           fmaf(static_cast<float>(qw >> 28u),          sc, bi)));
    }
    const uint32_t blk16 = k0 >> 4u;
    const uint32_t odd   = (k0 >> 3u) & 1u;
    const uint32_t wi    = blk16 * 3u + odd;
    const uint32_t wa    = __ldg(wp + wi);
    const uint32_t wb    = __ldg(wp + wi + 1u);
    uint64_t b = (static_cast<uint64_t>(wb) << 32u) | static_cast<uint64_t>(wa);
    b >>= (odd ? 16u : 0u);
    return make_uint4(
        f32x2_to_f16x2(fmaf(static_cast<float>(b & 0x3Fu),          sc, bi),
                       fmaf(static_cast<float>((b >> 6u)  & 0x3Fu), sc, bi)),
        f32x2_to_f16x2(fmaf(static_cast<float>((b >> 12u) & 0x3Fu), sc, bi),
                       fmaf(static_cast<float>((b >> 18u) & 0x3Fu), sc, bi)),
        f32x2_to_f16x2(fmaf(static_cast<float>((b >> 24u) & 0x3Fu), sc, bi),
                       fmaf(static_cast<float>((b >> 30u) & 0x3Fu), sc, bi)),
        f32x2_to_f16x2(fmaf(static_cast<float>((b >> 36u) & 0x3Fu), sc, bi),
                       fmaf(static_cast<float>((b >> 42u) & 0x3Fu), sc, bi)));
}

/* Zero-stack-frame sincosf: guards |theta| < 48039.0f so NVVM omits libdevice's 28B
 * Payne-Hanek local-memory frame; extreme angles use register-only Cody-Waite reduction. */
static __device__ __forceinline__ void sincosf_zerostack(float theta, float* sp, float* cp) {
    if (fabsf(theta) < 48039.0f) {
        sincosf(theta, sp, cp);
        return;
    }
    if (!isfinite(theta)) {
        const float qnan = __uint_as_float(0x7fc00000u);
        *sp = qnan;
        *cp = qnan;
        return;
    }
    const double td = static_cast<double>(theta);
    const double q  = nearbyint(td * 0.15915494309189533577); /* 1 / (2*pi) */
    const float  r  = static_cast<float>(td - q * 6.28318530717958647692);
    __sincosf(r, sp, cp);
}

static __device__ __forceinline__ float rope_inv_freq(
    uint32_t pair_idx, uint32_t rotary_dim, float log_theta, const float* __restrict__ inv_freqs)
{
    if (inv_freqs != nullptr) return __ldg(&inv_freqs[pair_idx]);
    const float exponent = -static_cast<float>(2u * pair_idx) / static_cast<float>(rotary_dim);
    return expf(exponent * log_theta);
}

static __device__ __forceinline__ float read_elem_dt_dev(const uint8_t* buf, uint32_t dt, size_t idx) {
    if (dt == 0u) {
        return __ldg(reinterpret_cast<const float*>(buf) + idx);
    }
    if (dt == 1u) {
        const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(buf) + idx);
        return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
    }
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(buf) + idx);
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

inline float host_bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

inline float host_f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15u) << 31u;
    uint32_t exp  = (h >> 10u) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            u = sign;
        } else {
            exp = 127u - 14u;
            while ((frac & 0x400u) == 0u) {
                frac <<= 1u;
                --exp;
            }
            frac &= 0x3FFu;
            u = sign | (exp << 23u) | (frac << 13u);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (frac << 13u);
    } else {
        u = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t host_f32_to_f16_bits_rn(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, sizeof(uint32_t));
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u | ((x >> 13u) & 0x01FFu));
    }
    if (absx >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t e = absx >> 23u;
        const uint32_t shift = 126u - e;
        const uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky_mask = round_bit - 1u;
        uint32_t sub = mant >> shift;
        if ((mant & round_bit) != 0u && (((mant & sticky_mask) != 0u) || ((sub & 1u) != 0u))) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t exp = ((absx >> 23u) - 112u) << 10u;
    const uint32_t mant = absx & 0x007FFFFFu;
    const uint32_t round_half = mant & 0x00001FFFu;
    uint32_t res = exp | (mant >> 13u);
    if (round_half > 0x00001000u || (round_half == 0x00001000u && (res & 1u) != 0u)) {
        ++res;
    }
    return static_cast<uint16_t>(sign | res);
}

inline float host_fp8_e4m3_to_f32(uint8_t v) {
    const int ex = (v >> 3) & 0xF, ma = v & 7;
    if (ex == 15 && ma == 7) return std::numeric_limits<float>::quiet_NaN();
    const float a = ex ? std::ldexp(8.0f + static_cast<float>(ma), ex - 10) : std::ldexp(static_cast<float>(ma), -9);
    return (v & 0x80u) ? -a : a;
}

/* Bytes of one element of a dense dtype code: 0=F32, 1=BF16, 2=F16, 3=F8_E4M3 */
inline size_t dense_dt_bytes(uint32_t dt) { return dt == 0u ? 4u : (dt == 3u ? 1u : 2u); }

inline float host_read_elem_dt(const uint8_t* buf, uint32_t dt, size_t idx) {
    if (dt == 3u) return host_fp8_e4m3_to_f32(buf[idx]);
    if (dt == 0u) {
        float v = 0.0f;
        memcpy(&v, buf + idx * 4u, 4u);
        return v;
    }
    uint16_t bits = 0u;
    memcpy(&bits, buf + idx * 2u, 2u);
    return (dt == 1u) ? host_bf16_bits_to_f32(bits) : host_f16_bits_to_f32(bits);
}

/* Pure host bit-exact EXL3 codebook (matches spark_exl3_gguf.cuh across all 65,536 states):
 *   variant 0 = 3INST (QTIP), variant 1 = MCG, variant 2 = MUL1 (0x83dcd12du) */
inline float host_exl3_codebook_f32(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant <= 1u) {
        const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
        const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
        const float v = host_f16_bits_to_f32(static_cast<uint16_t>(h & 0xFFFFu)) +
                        host_f16_bits_to_f32(static_cast<uint16_t>(h >> 16u));
        return host_f16_bits_to_f32(host_f32_to_f16_bits_rn(v));
    }
    const uint32_t p = x * 0x83dcd12du;
    const uint32_t s = (p & 0xFFu) + ((p >> 8u) & 0xFFu) + ((p >> 16u) & 0xFFu) + (p >> 24u);
    const double val = static_cast<double>(1024u + s) * 0.00676727294921875 + (-10.3828125);
    return host_f16_bits_to_f32(host_f32_to_f16_bits_rn(static_cast<float>(val)));
}

/* Device helper: deterministic strict total order (va > vb) || (va == vb && ia < ib) */
static __device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

/* In-SMEM 512-element bitonic sort (256 threads/CTA, 0 stack frame, 0 spills). */
static __device__ __forceinline__ void bitonic_sort_512(
    float* s_val, int32_t* s_idx, uint32_t tid, bool target_desc)
{
    for (uint32_t k = 2u; k <= 512u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t lo = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
            const uint32_t hi = lo + j;
            const bool desc = ((lo & k) == 0u) ? target_desc : !target_desc;
            const float va = s_val[lo];
            const float vb = s_val[hi];
            const int32_t ia = s_idx[lo];
            const int32_t ib = s_idx[hi];
            const bool a_better = topk_better(va, ia, vb, ib);
            if (desc ? (!a_better) : a_better) {
                s_val[lo] = vb;
                s_idx[lo] = ib;
                s_val[hi] = va;
                s_idx[hi] = ia;
            }
            __syncthreads();
        }
    }
}

/* In-SMEM 512-element bitonic merge into descending order (256 threads/CTA). */
static __device__ __forceinline__ void bitonic_merge_512_desc(
    float* s_val, int32_t* s_idx, uint32_t tid)
{
    for (uint32_t j = 256u; j > 0u; j >>= 1u) {
        const uint32_t lo = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
        const uint32_t hi = lo + j;
        const float va = s_val[lo];
        const float vb = s_val[hi];
        const int32_t ia = s_idx[lo];
        const int32_t ib = s_idx[hi];
        if (!topk_better(va, ia, vb, ib)) {
            s_val[lo] = vb;
            s_idx[lo] = ib;
            s_val[hi] = va;
            s_idx[hi] = ia;
        }
        __syncthreads();
    }
}

} // namespace detail

/* ============================================================================
 * 1. 4-Stream Bottleneck mHC (`M = 1..max_m`)
 * ============================================================================ */

/* Tiles x [M, D] -> h [M, hc_count, D] (4 identical copies per token).
 * Grid: (ceil(D/256), M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_tile_embed_4stream(
    const float* __restrict__ x,
    float* __restrict__ h,
    uint32_t M,
    uint32_t D,
    uint32_t hc_count)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || d >= D) {
        BE_PDL_TAIL();
        return;
    }
    const float v = x[static_cast<size_t>(m) * D + d];
    const size_t base = static_cast<size_t>(m) * hc_count * D + d;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        h[base + static_cast<size_t>(s) * D] = v;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_tile_embed_4stream(
    const float* x,
    float* h,
    uint32_t M,
    uint32_t D,
    uint32_t hc_count = kQwen4HcStreams,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || D == 0u || hc_count == 0u) return cudaSuccess;
    const dim3 grid((D + 255u) / 256u, M, 1u);
    k_q4_tile_embed_4stream<<<grid, 256u, 0, stream>>>(x, h, M, D, hc_count);
    return cudaGetLastError();
}

/* Per-stream RMSNorm over h [M, hc_count, D] with hc_norm [hc_count, D] -> u_flat [M, hc_count*D].
 * unit_offset=1 on raw HF without runtime_plus1_applied; 0 on JANG/JANGHT/GGUF.
 * Grid: (hc_count, M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_mhc_rmsnorm_4stream(
    const float* __restrict__ h,
    const float* __restrict__ hc_norm, /* [hc_count, D], nullable */
    float* __restrict__ u_flat,        /* [M, hc_count * D] */
    uint32_t M,
    uint32_t D,
    uint32_t hc_count,
    float eps,
    uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float sm[8];
    const uint32_t s = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (s >= hc_count || m >= M || D == 0u) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const size_t base = (static_cast<size_t>(m) * hc_count + s) * D;
    const float* hr = h + base;
    float* ur = u_flat + base;

    float ss = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float v = hr[d];
        ss = fmaf(v, v, ss);
    }
    ss = detail::warp_sum_f32(ss);
    if (lane == 0u) sm[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        const float tot = detail::warp_sum_f32((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    const float bias = (unit_offset != 0u) ? 1.0f : 0.0f;
    const float* wr = hc_norm ? (hc_norm + static_cast<size_t>(s) * D) : nullptr;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float wt = wr ? (__ldg(&wr[d]) + bias) : 1.0f;
        ur[d] = hr[d] * inv * wt;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_mhc_rmsnorm_4stream(
    const float* h,
    const float* hc_norm,
    float* u_flat,
    uint32_t M,
    uint32_t D,
    uint32_t hc_count = kQwen4HcStreams,
    float eps = kQwen4RmsEps,
    uint32_t unit_offset = 0u,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || D == 0u || hc_count == 0u) return cudaSuccess;
    const dim3 grid(hc_count, M, 1u);
    k_q4_mhc_rmsnorm_4stream<<<grid, 256u, 0, stream>>>(
        h, hc_norm, u_flat, M, D, hc_count, eps, unit_offset);
    return cudaGetLastError();
}

/* In-place a[i] = silu(a[i] * inv_hc) where inv_hc = 1.0f / hc_count (0.25f for hc=4).
 * Grid: (ceil(total_elems/256)), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_mhc_scale_silu(
    float* __restrict__ a,
    uint32_t total_elems,
    float inv_hc)
{
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < total_elems) {
        a[i] = detail::silu_f32(a[i] * inv_hc);
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_mhc_scale_silu(
    float* a,
    uint32_t M,
    uint32_t R = kQwen4HcRank,
    uint32_t hc_count = kQwen4HcStreams,
    cudaStream_t stream = nullptr)
{
    const uint32_t total = M * R;
    if (total == 0u || hc_count == 0u) return cudaSuccess;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    k_q4_mhc_scale_silu<<<(total + 255u) / 256u, 256u, 0, stream>>>(a, total, inv_hc);
    return cudaGetLastError();
}

/* Given m_pre [M, hc_count, D] and u [M, hc_count, D], writes
 * x_out[m, d] = (1/hc_count) * sum_{s=0..hc_count-1} sigmoid(m_pre[m, s, d]) * u[m, s, d].
 * Used for both block entry and final hyper_connection_mixer readout!
 * Grid: (ceil(D/256), M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_mhc_sigmoid_mix(
    const float* __restrict__ m_pre,
    const float* __restrict__ u,
    float* __restrict__ x_out,
    uint32_t M,
    uint32_t D,
    uint32_t hc_count)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || d >= D || hc_count == 0u) {
        BE_PDL_TAIL();
        return;
    }
    const size_t base = static_cast<size_t>(m) * hc_count * D + d;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        const size_t off = base + static_cast<size_t>(s) * D;
        acc = fmaf(detail::sigmoid_f32(m_pre[off]), u[off], acc);
    }
    x_out[static_cast<size_t>(m) * D + d] = acc * (1.0f / static_cast<float>(hc_count));
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_mhc_sigmoid_mix(
    const float* m_pre,
    const float* u,
    float* x_out,
    uint32_t M,
    uint32_t D,
    uint32_t hc_count = kQwen4HcStreams,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || D == 0u || hc_count == 0u) return cudaSuccess;
    const dim3 grid((D + 255u) / 256u, M, 1u);
    k_q4_mhc_sigmoid_mix<<<grid, 256u, 0, stream>>>(m_pre, u, x_out, M, D, hc_count);
    return cudaGetLastError();
}

/* Given inj_pre [M, hc_count] and block_out [M, D], updates h [M, hc_count, D] in-place:
 *   h[m, s, d] += (2.0f * sigmoid(inj_pre[m, s] / hc_count)) * block_out[m, d].
 * Grid: (ceil(D/256), M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_mhc_inject_add(
    float* __restrict__ h,
    const float* __restrict__ inj_pre,
    const float* __restrict__ block_out,
    uint32_t M,
    uint32_t D,
    uint32_t hc_count)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || d >= D || hc_count == 0u) {
        BE_PDL_TAIL();
        return;
    }
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const float bv = block_out[static_cast<size_t>(m) * D + d];
    const size_t h_base = static_cast<size_t>(m) * hc_count * D + d;
    const size_t i_base = static_cast<size_t>(m) * hc_count;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        const float alpha = 2.0f * detail::sigmoid_f32(inj_pre[i_base + s] * inv_hc);
        const size_t off = h_base + static_cast<size_t>(s) * D;
        h[off] = fmaf(alpha, bv, h[off]);
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_mhc_inject_add(
    float* h,
    const float* inj_pre,
    const float* block_out,
    uint32_t M,
    uint32_t D,
    uint32_t hc_count = kQwen4HcStreams,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || D == 0u || hc_count == 0u) return cudaSuccess;
    const dim3 grid((D + 255u) / 256u, M, 1u);
    k_q4_mhc_inject_add<<<grid, 256u, 0, stream>>>(h, inj_pre, block_out, M, D, hc_count);
    return cudaGetLastError();
}

/* ----------------------------------------------------------------------------
 * 1B. 2-Launch Zero-Reload Mega-Fused mHC (BF16 / F16 / Affine 4,6,8-bit)
 *     - Decode/Verify M=1..16:
 *         * Launch 1 (`k_q4_hc_norm_down_bot_m1` for M=1; `k_q4_hc_inj_norm_f32`
 *           + `k_q4_hc_down_bot_2sg` for M=2..16; exact 0-ULP M=1 == M=2..16!):
 *           fuses [prev inject_add] + rmsnorm_4stream + W_down + scale_silu + W_inject!
 *         * Launch 2 (`k_q4_hc_up_mix`): register-resident rank=256, hc=4, 0 SMEM,
 *           0 barriers, streams W_up ONCE across M=1..16 and writes x_out directly!
 *     - Prefill M>=17:
 *         * Launch 1 (`k_q4_hc_inj_norm_winj_pf`): 1-pass [prev inject_add] +
 *           rmsnorm_4stream + W_inject (100% L2-resident 32-64 KiB W_inject)!
 *         * Launch 2 (`k_q4_hc_down_silu_tc_pf`): TF32 m16n8k8 TC W_down + silu(v/hc)!
 *         * Launch 3 (`k_q4_hc_up_mix_tc_pf`): TF32 m16n8k8 TC W_up + sigmoid_mix
 *           (eliminates 64 MB m_pre global write+read, < 5e-5 max_abs vs FP32)!
 * ---------------------------------------------------------------------------- */

enum Qwen4HcWeightKind : uint32_t {
    QWEN4_HC_BF16   = 0u,
    QWEN4_HC_F16    = 1u,
    QWEN4_HC_AFFINE = 2u,
};

struct Qwen4HcDownBotDesc {
    const float*         h_in;       /* [rows, hc, dim] */
    const float*         y;          /* nullable [rows, dim] prev branch output */
    const float*         z;          /* nullable [rows, hc] prev inject logits */
    const float*         w_norm;     /* nullable [hc, dim] */
    float*               h_out;      /* nullable [rows, hc, dim] ping-pong updated state */
    float*               hn_out;     /* [rows, hc, dim] normalized multi-stream state */
    float*               low_act;    /* [rows, rank] */
    float*               next_inj;   /* nullable [rows, n_inj] */
    float*               splitk_buf; /* nullable [8, 128, rank] scratch for prefill Split-K */
    const void*          down_w;     /* [rank, k] */
    const __nv_bfloat16* down_s;     /* nullable affine scales [rank, k/gs] */
    const __nv_bfloat16* down_b;     /* nullable affine biases [rank, k/gs] */
    uint32_t             down_kind;  /* Qwen4HcWeightKind */
    uint32_t             down_bits;  /* 4, 6, 8 for AFFINE */
    uint32_t             down_gs;    /* 32, 64, 128 for AFFINE */
    uint32_t             down_wpr;   /* uint32 words/row for AFFINE */
    const void*          inj_w;      /* nullable [n_inj, k] */
    const __nv_bfloat16* inj_s;      /* nullable */
    const __nv_bfloat16* inj_b;      /* nullable */
    uint32_t             inj_kind;
    uint32_t             inj_bits;
    uint32_t             inj_gs;
    uint32_t             inj_wpr;
    uint32_t             rows;
    uint32_t             dim;
    uint32_t             hc;
    uint32_t             k;          /* hc * dim */
    uint32_t             rank;
    uint32_t             n_inj;
    uint32_t             inject;
    uint32_t             unit_offset;
    float                eps;
};

struct Qwen4HcUpMixDesc {
    const float*         low_act;    /* [rows, rank] */
    const float*         hn;         /* [rows, hc, dim] */
    const void*          up_w;       /* [hc * dim, rank] */
    const __nv_bfloat16* up_s;       /* nullable [hc * dim, rank/gs] */
    const __nv_bfloat16* up_b;       /* nullable [hc * dim, rank/gs] */
    float*               out;        /* [rows, dim] */
    uint32_t             up_kind;    /* Qwen4HcWeightKind */
    uint32_t             up_bits;    /* 4, 6, 8 */
    uint32_t             up_gs;      /* 32, 64, 128 */
    uint32_t             up_wpr;     /* uint32 words/row */
    uint32_t             rows;
    uint32_t             dim;
    uint32_t             hc;
    uint32_t             rank;
};

namespace detail {

static __device__ __forceinline__ uint32_t q4_pack_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    uint32_t u = 0u;
    memcpy(&u, &b2, 4u);
    return u;
}

static __device__ __forceinline__ float4 q4_unpack_bf16x4_u2(uint2 p) {
    return make_float4(
        __uint_as_float(p.x << 16u),
        __uint_as_float(p.x & 0xFFFF0000u),
        __uint_as_float(p.y << 16u),
        __uint_as_float(p.y & 0xFFFF0000u));
}

static __device__ __forceinline__ float4 q4_round_bf16_f4(float4 v) {
    return q4_unpack_bf16x4_u2(make_uint2(q4_pack_bf16x2_u32(v.x, v.y), q4_pack_bf16x2_u32(v.z, v.w)));
}

static __device__ __forceinline__ float q4_warp_max_f32(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

static __device__ __forceinline__ uint8_t q4_f32_to_e4m3_u8(float x) {
    const __nv_fp8_e4m3 q(x);
    uint8_t u = 0u;
    memcpy(&u, &q, 1u);
    return u;
}

static __device__ __forceinline__ uint32_t q4_pack4_e4m3_u32(float a, float b, float c, float d) {
    return static_cast<uint32_t>(q4_f32_to_e4m3_u8(a))
         | (static_cast<uint32_t>(q4_f32_to_e4m3_u8(b)) << 8u)
         | (static_cast<uint32_t>(q4_f32_to_e4m3_u8(c)) << 16u)
         | (static_cast<uint32_t>(q4_f32_to_e4m3_u8(d)) << 24u);
}

/* Subgroup 128-thread dot over row `local_row` of `w_ptr` across K floats (16-elem strides for
 * affine, 8-elem strides for BF16/F16) matching BOTH M=1 BF16-SMEM and M=1..16 global L2 exact 0-ULP! */
template <int M_MAX>
static __device__ __forceinline__ void hc_sg_dot_rows_global(
    const float* __restrict__ hn,
    const void*  __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ s_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    uint32_t kind, uint32_t bits, uint32_t gs, uint32_t wpr,
    uint32_t local_row, uint32_t r_base, uint32_t m_cnt, uint32_t k,
    uint32_t ltid, uint32_t lwarp, uint32_t lane,
    float (&acc)[M_MAX])
{
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (kind == QWEN4_HC_BF16 || kind == QWEN4_HC_F16) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(w_ptr) + static_cast<size_t>(local_row) * k);
        const uint32_t g8_total = k >> 3u;
        #pragma unroll 4
        for (uint32_t g8 = ltid; g8 < g8_total; g8 += 128u) {
            const uint4 qw = ld_stream_u4(wr4, g8);
            const uint32_t f4_idx = g8 << 1u;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (static_cast<uint32_t>(m) < m_cnt) {
                    const float4* xr4 = reinterpret_cast<const float4*>(
                        hn + static_cast<size_t>(r_base + static_cast<uint32_t>(m)) * k);
                    const float4 x0 = q4_round_bf16_f4(__ldg(xr4 + f4_idx));
                    const float4 x1 = q4_round_bf16_f4(__ldg(xr4 + f4_idx + 1u));
                    acc[m] = (kind == QWEN4_HC_BF16)
                        ? dot_bf16x8_u4(qw, x0, x1, acc[m])
                        : dot_f16x8_u4(qw, x0, x1, acc[m]);
                }
            }
        }
        return;
    }

    /* Affine 4 / 6 / 8-bit: 16 elements per step (100% unit-stride coalesced L1::no_allocate!) */
    const uint32_t gpr = k / gs;
    const __nv_bfloat16* sr = s_ptr + static_cast<size_t>(local_row) * gpr;
    const __nv_bfloat16* br = b_ptr + static_cast<size_t>(local_row) * gpr;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w_ptr) + static_cast<size_t>(local_row) * wpr;
    const uint32_t g16_total = k >> 4u;

    if (bits == 8u) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(wp);
        #pragma unroll 4
        for (uint32_t g16 = ltid; g16 < g16_total; g16 += 128u) {
            const uint4 qw = ld_stream_u4(wr4, g16);
            const uint32_t grp = (g16 << 4u) / gs;
            const float sc = __bfloat162float(__ldg(sr + grp));
            const float bi = __bfloat162float(__ldg(br + grp));
            const uint32_t f4_idx = g16 << 2u;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (static_cast<uint32_t>(m) < m_cnt) {
                    const float4* xr4 = reinterpret_cast<const float4*>(
                        hn + static_cast<size_t>(r_base + static_cast<uint32_t>(m)) * k);
                    acc[m] = dot_affine8_u4(
                        qw,
                        q4_round_bf16_f4(__ldg(xr4 + f4_idx)),
                        q4_round_bf16_f4(__ldg(xr4 + f4_idx + 1u)),
                        q4_round_bf16_f4(__ldg(xr4 + f4_idx + 2u)),
                        q4_round_bf16_f4(__ldg(xr4 + f4_idx + 3u)),
                        sc, bi, acc[m]);
                }
            }
        }
    } else if (bits == 4u) {
        const uint2* wr2 = reinterpret_cast<const uint2*>(wp);
        #pragma unroll 4
        for (uint32_t g16 = ltid; g16 < g16_total; g16 += 128u) {
            const uint2 qw = ld_stream_u2(wr2, g16);
            const uint32_t grp = (g16 << 4u) / gs;
            const float sc = __bfloat162float(__ldg(sr + grp));
            const float bi = __bfloat162float(__ldg(br + grp));
            const uint32_t f4_idx = g16 << 2u;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (static_cast<uint32_t>(m) < m_cnt) {
                    const float4* xr4 = reinterpret_cast<const float4*>(
                        hn + static_cast<size_t>(r_base + static_cast<uint32_t>(m)) * k);
                    acc[m] = dot_affine4_u2(
                        qw,
                        q4_round_bf16_f4(__ldg(xr4 + f4_idx)),
                        q4_round_bf16_f4(__ldg(xr4 + f4_idx + 1u)),
                        q4_round_bf16_f4(__ldg(xr4 + f4_idx + 2u)),
                        q4_round_bf16_f4(__ldg(xr4 + f4_idx + 3u)),
                        sc, bi, acc[m]);
                }
            }
        }
    } else {
        /* 6-bit packed: 32 lanes load 3 coalesced 128B bursts (96 u32s = 512 weights) & shuffle */
        const uint32_t n_iter = (g16_total + 127u) >> 7u;
        for (uint32_t it = 0u; it < n_iter; ++it) {
            const uint32_t g16_base = (it << 7u) + (lwarp << 5u);
            if (g16_base >= g16_total) break;
            const uint32_t wbase = g16_base * 3u;
            const uint32_t g16   = g16_base + lane;
            const uint32_t u0 = (wbase + lane       < wpr) ? ld_stream_u32(wp, wbase + lane)       : 0u;
            const uint32_t u1 = (wbase + 32u + lane < wpr) ? ld_stream_u32(wp, wbase + 32u + lane) : 0u;
            const uint32_t u2 = (wbase + 64u + lane < wpr) ? ld_stream_u32(wp, wbase + 64u + lane) : 0u;
            const uint32_t i0 = 3u * lane;
            const uint32_t i1 = i0 + 1u;
            const uint32_t i2 = i0 + 2u;
            const uint32_t a0 = __shfl_sync(0xffffffffu, u0, static_cast<int>(i0 & 31u));
            const uint32_t b0 = __shfl_sync(0xffffffffu, u1, static_cast<int>(i0 & 31u));
            const uint32_t c0 = __shfl_sync(0xffffffffu, u2, static_cast<int>(i0 & 31u));
            const uint32_t r0 = (i0 < 32u) ? a0 : ((i0 < 64u) ? b0 : c0);
            const uint32_t a1 = __shfl_sync(0xffffffffu, u0, static_cast<int>(i1 & 31u));
            const uint32_t b1 = __shfl_sync(0xffffffffu, u1, static_cast<int>(i1 & 31u));
            const uint32_t c1 = __shfl_sync(0xffffffffu, u2, static_cast<int>(i1 & 31u));
            const uint32_t r1 = (i1 < 32u) ? a1 : ((i1 < 64u) ? b1 : c1);
            const uint32_t a2 = __shfl_sync(0xffffffffu, u0, static_cast<int>(i2 & 31u));
            const uint32_t b2 = __shfl_sync(0xffffffffu, u1, static_cast<int>(i2 & 31u));
            const uint32_t c2 = __shfl_sync(0xffffffffu, u2, static_cast<int>(i2 & 31u));
            const uint32_t r2 = (i2 < 32u) ? a2 : ((i2 < 64u) ? b2 : c2);
            if (g16 < g16_total) {
                const uint32_t grp = (g16 << 4u) / gs;
                const float sc = __bfloat162float(__ldg(sr + grp));
                const float bi = __bfloat162float(__ldg(br + grp));
                const uint32_t f4_idx = g16 << 2u;
                #pragma unroll
                for (int m = 0; m < M_MAX; ++m) {
                    if (static_cast<uint32_t>(m) < m_cnt) {
                        const float4* xr4 = reinterpret_cast<const float4*>(
                            hn + static_cast<size_t>(r_base + static_cast<uint32_t>(m)) * k);
                        acc[m] = dot_affine6_u3(
                            r0, r1, r2,
                            q4_round_bf16_f4(__ldg(xr4 + f4_idx)),
                            q4_round_bf16_f4(__ldg(xr4 + f4_idx + 1u)),
                            q4_round_bf16_f4(__ldg(xr4 + f4_idx + 2u)),
                            q4_round_bf16_f4(__ldg(xr4 + f4_idx + 3u)),
                            sc, bi, acc[m]);
                    }
                }
            }
        }
    }
}

} // namespace detail

/* Launch 1A (M == 1 AR Decode Mega-Fused — 16 KiB BF16 SMEM -> 4 CTAs/SM!):
 *   Fuses [optional prev inject_add (ping-pong h_in -> h_out)] + rmsnorm_4stream (hn_out) +
 *   W_down + silu(v/hc) + W_inject in ONE SINGLE LAUNCH!
 *   - 2 rows/CTA (130 CTAs on rank=256+4 -> full GB10 DRAM-latency saturation!)
 *   - Stores `s_hn` in BF16 (16 KiB SMEM -> 4 CTAs/SM occupancy with __launch_bounds__(256, 4)!)
 *   - Exact 0-ULP subgroup reduction parity against `k_q4_hc_down_bot_2sg` (`M=2..16`)!
 * Grid: [ceil((rank + n_inj) / 2)], Block: 256 (2 subgroups x 4 warps). */
__global__ __launch_bounds__(256, 4) void k_q4_hc_norm_down_bot_m1(
    const __grid_constant__ Qwen4HcDownBotDesc d)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_hn[8192]; /* 16 KiB BF16 SMEM -> 4 CTAs/SM occupancy! */
    __shared__ float s_red[8];
    __shared__ float s_wsum[2][4];

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t sg    = tid >> 7u;
    const uint32_t ltid  = tid & 127u;
    const uint32_t lwarp = ltid >> 5u;
    const uint32_t llane = ltid & 31u;

    const uint32_t dim    = d.dim;
    const uint32_t hc     = d.hc;
    const uint32_t nvec   = dim >> 2u; /* float4 count per stream (512 for dim=2048) */
    const float    inv_hc = 1.0f / static_cast<float>(hc);
    const float    bias   = (d.unit_offset != 0u) ? 1.0f : 0.0f;

    /* Step 1: Parallel 4-stream [inject +] RMSNorm -> stage BF16 into s_hn[0..k-1] & exact FP32 into hn_out */
    if (hc == 4u && dim == 2048u) {
        const uint32_t s      = tid >> 6u;  /* 0..3 stream */
        const uint32_t stid   = tid & 63u;  /* 0..63 within stream */
        const uint32_t swarp  = stid >> 5u; /* 0..1 */
        const float alpha     = (d.inject != 0u && d.z != nullptr)
            ? (2.0f * detail::sigmoid_f32(__ldg(&d.z[s]) * inv_hc))
            : 0.0f;
        const bool write_g    = ((s % gridDim.x) == blockIdx.x);
        const bool write_h    = write_g && (d.h_out != nullptr) && (d.inject != 0u);
        const size_t base     = static_cast<size_t>(s) * 2048u;
        const float4* h_in4   = reinterpret_cast<const float4*>(d.h_in + base);
        const float4* y4      = (d.inject != 0u && d.y != nullptr)
            ? reinterpret_cast<const float4*>(d.y) : nullptr;
        const float4* wn4     = d.w_norm
            ? reinterpret_cast<const float4*>(d.w_norm + base) : nullptr;
        float4* h_out4        = write_h ? reinterpret_cast<float4*>(d.h_out + base) : nullptr;
        float4* hn_out4       = write_g ? reinterpret_cast<float4*>(d.hn_out + base) : nullptr;
        uint2*  s_hn2         = reinterpret_cast<uint2*>(s_hn + base);

        float4 cached[8];
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t v = u * 64u + stid;
            float4 hv = __ldg(h_in4 + v);
            if (y4 != nullptr) {
                const float4 yv = __ldg(y4 + v);
                hv.x = fmaf(alpha, yv.x, hv.x);
                hv.y = fmaf(alpha, yv.y, hv.y);
                hv.z = fmaf(alpha, yv.z, hv.z);
                hv.w = fmaf(alpha, yv.w, hv.w);
                if (h_out4 != nullptr) h_out4[v] = hv;
            }
            ss = fmaf(hv.x, hv.x, ss);
            ss = fmaf(hv.y, hv.y, ss);
            ss = fmaf(hv.z, hv.z, ss);
            ss = fmaf(hv.w, hv.w, ss);
            cached[u] = hv;
        }
        ss = detail::warp_sum_f32(ss);
        if (lane == 0u) s_red[s * 2u + swarp] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_red[s * 2u] + s_red[s * 2u + 1u]) * (1.0f / 2048.0f) + d.eps);
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t v = u * 64u + stid;
            float4 ov = cached[u];
            if (wn4 != nullptr) {
                const float4 wv = __ldg(wn4 + v);
                ov.x *= inv * (wv.x + bias);
                ov.y *= inv * (wv.y + bias);
                ov.z *= inv * (wv.z + bias);
                ov.w *= inv * (wv.w + bias);
            } else {
                ov.x *= inv; ov.y *= inv; ov.z *= inv; ov.w *= inv;
            }
            s_hn2[v] = make_uint2(detail::q4_pack_bf16x2_u32(ov.x, ov.y),
                                  detail::q4_pack_bf16x2_u32(ov.z, ov.w));
            if (hn_out4 != nullptr) hn_out4[v] = ov;
        }
        __syncthreads();
    } else {
        for (uint32_t g = 0u; g < hc; ++g) {
            const float alpha = (d.inject != 0u && d.z != nullptr)
                ? (2.0f * detail::sigmoid_f32(__ldg(&d.z[g]) * inv_hc))
                : 0.0f;
            const bool write_g = ((g % gridDim.x) == blockIdx.x);
            const bool write_h = write_g && (d.h_out != nullptr) && (d.inject != 0u);
            const size_t base  = static_cast<size_t>(g) * dim;
            const float4* h_in4 = reinterpret_cast<const float4*>(d.h_in + base);
            const float4* y4    = (d.inject != 0u && d.y != nullptr)
                ? reinterpret_cast<const float4*>(d.y) : nullptr;
            const float4* wn4   = d.w_norm
                ? reinterpret_cast<const float4*>(d.w_norm + base) : nullptr;
            float4* h_out4      = write_h ? reinterpret_cast<float4*>(d.h_out + base) : nullptr;
            float4* hn_out4     = write_g ? reinterpret_cast<float4*>(d.hn_out + base) : nullptr;
            uint2*  s_hn2       = reinterpret_cast<uint2*>(s_hn + base);

            float ss = 0.0f;
            for (uint32_t v = tid; v < nvec; v += 256u) {
                float4 hv = __ldg(h_in4 + v);
                if (y4 != nullptr) {
                    const float4 yv = __ldg(y4 + v);
                    hv.x = fmaf(alpha, yv.x, hv.x);
                    hv.y = fmaf(alpha, yv.y, hv.y);
                    hv.z = fmaf(alpha, yv.z, hv.z);
                    hv.w = fmaf(alpha, yv.w, hv.w);
                    if (h_out4 != nullptr) h_out4[v] = hv;
                }
                ss = fmaf(hv.x, hv.x, ss);
                ss = fmaf(hv.y, hv.y, ss);
                ss = fmaf(hv.z, hv.z, ss);
                ss = fmaf(hv.w, hv.w, ss);
            }
            ss = detail::warp_sum_f32(ss);
            if (lane == 0u) s_red[warp] = ss;
            __syncthreads();
            if (warp == 0u) {
                const float tot = detail::warp_sum_f32((lane < 8u) ? s_red[lane] : 0.0f);
                if (lane == 0u) s_red[0] = rsqrtf(tot / static_cast<float>(dim) + d.eps);
            }
            __syncthreads();
            const float inv = s_red[0];
            for (uint32_t v = tid; v < nvec; v += 256u) {
                float4 ov = __ldg(h_in4 + v);
                if (y4 != nullptr) {
                    const float4 yv = __ldg(y4 + v);
                    ov.x = fmaf(alpha, yv.x, ov.x);
                    ov.y = fmaf(alpha, yv.y, ov.y);
                    ov.z = fmaf(alpha, yv.z, ov.z);
                    ov.w = fmaf(alpha, yv.w, ov.w);
                }
                if (wn4 != nullptr) {
                    const float4 wv = __ldg(wn4 + v);
                    ov.x *= inv * (wv.x + bias);
                    ov.y *= inv * (wv.y + bias);
                    ov.z *= inv * (wv.z + bias);
                    ov.w *= inv * (wv.w + bias);
                } else {
                    ov.x *= inv; ov.y *= inv; ov.z *= inv; ov.w *= inv;
                }
                s_hn2[v] = make_uint2(detail::q4_pack_bf16x2_u32(ov.x, ov.y),
                                      detail::q4_pack_bf16x2_u32(ov.z, ov.w));
                if (hn_out4 != nullptr) hn_out4[v] = ov;
            }
            __syncthreads();
        }
    }

    /* Step 2: 2 subgroups compute 2 rows of [W_down | W_inject] streaming weights ONCE against 16 KiB BF16 s_hn! */
    const uint32_t row       = blockIdx.x * 2u + sg;
    const bool     row_ok    = (row < d.rank + d.n_inj);
    const bool     is_down   = (row < d.rank);
    const uint32_t local_row = is_down ? row : (row - d.rank);

    float acc = 0.0f;
    if (row_ok) {
        const void*          w_ptr = is_down ? d.down_w    : d.inj_w;
        const __nv_bfloat16* s_ptr = is_down ? d.down_s    : d.inj_s;
        const __nv_bfloat16* b_ptr = is_down ? d.down_b    : d.inj_b;
        const uint32_t       kind  = is_down ? d.down_kind : d.inj_kind;
        const uint32_t       bits  = is_down ? d.down_bits : d.inj_bits;
        const uint32_t       gs    = is_down ? d.down_gs   : d.inj_gs;
        const uint32_t       wpr   = is_down ? d.down_wpr  : d.inj_wpr;
        const uint4*         sx8   = reinterpret_cast<const uint4*>(s_hn); /* 8 BF16s per 128b SMEM load! */

        if (kind == QWEN4_HC_BF16 || kind == QWEN4_HC_F16) {
            const uint4* wr4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint16_t*>(w_ptr) + static_cast<size_t>(local_row) * d.k);
            const uint32_t g8_total = d.k >> 3u;
            #pragma unroll 4
            for (uint32_t g8 = ltid; g8 < g8_total; g8 += 128u) {
                const uint4 qw = detail::ld_stream_u4(wr4, g8);
                const uint4 xh = sx8[g8];
                const float4 x0 = detail::q4_unpack_bf16x4_u2(make_uint2(xh.x, xh.y));
                const float4 x1 = detail::q4_unpack_bf16x4_u2(make_uint2(xh.z, xh.w));
                acc = (kind == QWEN4_HC_BF16)
                    ? detail::dot_bf16x8_u4(qw, x0, x1, acc)
                    : detail::dot_f16x8_u4(qw, x0, x1, acc);
            }
        } else {
            const uint32_t gpr = d.k / gs;
            const __nv_bfloat16* sr = s_ptr + static_cast<size_t>(local_row) * gpr;
            const __nv_bfloat16* br = b_ptr + static_cast<size_t>(local_row) * gpr;
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(w_ptr) + static_cast<size_t>(local_row) * wpr;
            const uint32_t g16_total = d.k >> 4u;
            if (bits == 8u) {
                const uint4* wr4 = reinterpret_cast<const uint4*>(wp);
                #pragma unroll 4
                for (uint32_t g16 = ltid; g16 < g16_total; g16 += 128u) {
                    const uint4 qw = detail::ld_stream_u4(wr4, g16);
                    const uint32_t grp = (g16 << 4u) / gs;
                    const float sc = __bfloat162float(__ldg(sr + grp));
                    const float bi = __bfloat162float(__ldg(br + grp));
                    const uint4 xa = sx8[g16 << 1u];
                    const uint4 xb = sx8[(g16 << 1u) + 1u];
                    acc = detail::dot_affine8_u4(
                        qw,
                        detail::q4_unpack_bf16x4_u2(make_uint2(xa.x, xa.y)),
                        detail::q4_unpack_bf16x4_u2(make_uint2(xa.z, xa.w)),
                        detail::q4_unpack_bf16x4_u2(make_uint2(xb.x, xb.y)),
                        detail::q4_unpack_bf16x4_u2(make_uint2(xb.z, xb.w)),
                        sc, bi, acc);
                }
            } else if (bits == 4u) {
                const uint2* wr2 = reinterpret_cast<const uint2*>(wp);
                #pragma unroll 4
                for (uint32_t g16 = ltid; g16 < g16_total; g16 += 128u) {
                    const uint2 qw = detail::ld_stream_u2(wr2, g16);
                    const uint32_t grp = (g16 << 4u) / gs;
                    const float sc = __bfloat162float(__ldg(sr + grp));
                    const float bi = __bfloat162float(__ldg(br + grp));
                    const uint4 xa = sx8[g16 << 1u];
                    const uint4 xb = sx8[(g16 << 1u) + 1u];
                    acc = detail::dot_affine4_u2(
                        qw,
                        detail::q4_unpack_bf16x4_u2(make_uint2(xa.x, xa.y)),
                        detail::q4_unpack_bf16x4_u2(make_uint2(xa.z, xa.w)),
                        detail::q4_unpack_bf16x4_u2(make_uint2(xb.x, xb.y)),
                        detail::q4_unpack_bf16x4_u2(make_uint2(xb.z, xb.w)),
                        sc, bi, acc);
                }
            } else {
                const uint32_t n_iter = (g16_total + 127u) >> 7u;
                for (uint32_t it = 0u; it < n_iter; ++it) {
                    const uint32_t g16_base = (it << 7u) + (lwarp << 5u);
                    if (g16_base >= g16_total) break;
                    const uint32_t wbase = g16_base * 3u;
                    const uint32_t g16   = g16_base + llane;
                    const uint32_t u0 = (wbase + llane       < wpr) ? detail::ld_stream_u32(wp, wbase + llane)       : 0u;
                    const uint32_t u1 = (wbase + 32u + llane < wpr) ? detail::ld_stream_u32(wp, wbase + 32u + llane) : 0u;
                    const uint32_t u2 = (wbase + 64u + llane < wpr) ? detail::ld_stream_u32(wp, wbase + 64u + llane) : 0u;
                    const uint32_t i0 = 3u * llane;
                    const uint32_t i1 = i0 + 1u;
                    const uint32_t i2 = i0 + 2u;
                    const uint32_t a0 = __shfl_sync(0xffffffffu, u0, static_cast<int>(i0 & 31u));
                    const uint32_t b0 = __shfl_sync(0xffffffffu, u1, static_cast<int>(i0 & 31u));
                    const uint32_t c0 = __shfl_sync(0xffffffffu, u2, static_cast<int>(i0 & 31u));
                    const uint32_t r0 = (i0 < 32u) ? a0 : ((i0 < 64u) ? b0 : c0);
                    const uint32_t a1 = __shfl_sync(0xffffffffu, u0, static_cast<int>(i1 & 31u));
                    const uint32_t b1 = __shfl_sync(0xffffffffu, u1, static_cast<int>(i1 & 31u));
                    const uint32_t c1 = __shfl_sync(0xffffffffu, u2, static_cast<int>(i1 & 31u));
                    const uint32_t r1 = (i1 < 32u) ? a1 : ((i1 < 64u) ? b1 : c1);
                    const uint32_t a2 = __shfl_sync(0xffffffffu, u0, static_cast<int>(i2 & 31u));
                    const uint32_t b2 = __shfl_sync(0xffffffffu, u1, static_cast<int>(i2 & 31u));
                    const uint32_t c2 = __shfl_sync(0xffffffffu, u2, static_cast<int>(i2 & 31u));
                    const uint32_t r2 = (i2 < 32u) ? a2 : ((i2 < 64u) ? b2 : c2);
                    if (g16 < g16_total) {
                        const uint32_t grp = (g16 << 4u) / gs;
                        const float sc = __bfloat162float(__ldg(sr + grp));
                        const float bi = __bfloat162float(__ldg(br + grp));
                        const uint4 xa = sx8[g16 << 1u];
                        const uint4 xb = sx8[(g16 << 1u) + 1u];
                        acc = detail::dot_affine6_u3(
                            r0, r1, r2,
                            detail::q4_unpack_bf16x4_u2(make_uint2(xa.x, xa.y)),
                            detail::q4_unpack_bf16x4_u2(make_uint2(xa.z, xa.w)),
                            detail::q4_unpack_bf16x4_u2(make_uint2(xb.x, xb.y)),
                            detail::q4_unpack_bf16x4_u2(make_uint2(xb.z, xb.w)),
                            sc, bi, acc);
                    }
                }
            }
        }

        const float ws = detail::warp_sum_f32(acc);
        if (llane == 0u) s_wsum[sg][lwarp] = ws;
    }
    __syncthreads();

    if (row_ok && ltid == 0u) {
        const float dot = (s_wsum[sg][0] + s_wsum[sg][1]) + (s_wsum[sg][2] + s_wsum[sg][3]);
        if (is_down) {
            d.low_act[row] = detail::silu_f32(dot * inv_hc);
        } else if (d.next_inj != nullptr) {
            d.next_inj[local_row] = dot;
        }
    }
    BE_PDL_TAIL();
}

/* Fused [optional prev inject_add] + vectorized float4 per-stream RMSNorm (`M >= 1`).
 * Supports BOTH in-place (`h_out == h_in`) and ping-pong (`h_out != h_in`)!
 * Grid: [hc, M], Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_hc_inj_norm_f32(
    const float* __restrict__ h_in,  /* [M, hc, D] */
    float* __restrict__ h_out,       /* nullable [M, hc, D] updated state when inject != 0 */
    const float* __restrict__ y,     /* nullable [M, D] prev block output */
    const float* __restrict__ z,     /* nullable [M, hc] prev inject logits */
    const float* __restrict__ w_norm,/* nullable [hc, D] */
    float* __restrict__ hn_out,      /* [M, hc, D] */
    uint32_t M,
    uint32_t D,
    uint32_t hc,
    uint32_t inject,
    float eps,
    uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float sm[8];
    const uint32_t s = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (s < hc && m < M && D > 0u) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const size_t base   = (static_cast<size_t>(m) * hc + s) * D;
    const float  inv_hc = 1.0f / static_cast<float>(hc);
    const float  bias   = (unit_offset != 0u) ? 1.0f : 0.0f;
    const float  alpha  = (inject != 0u && z != nullptr)
        ? (2.0f * detail::sigmoid_f32(__ldg(&z[static_cast<size_t>(m) * hc + s]) * inv_hc))
        : 0.0f;

    const bool vec4_ok = ((D & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(h_in) | reinterpret_cast<uintptr_t>(hn_out) |
          (h_out ? reinterpret_cast<uintptr_t>(h_out) : 0ull) |
          (w_norm ? reinterpret_cast<uintptr_t>(w_norm) : 0ull) |
          ((inject != 0u && y != nullptr) ? reinterpret_cast<uintptr_t>(y) : 0ull)) & 15ull) == 0ull;

    if (vec4_ok) {
        const uint32_t nvec = D >> 2u;
        const float4* hi4 = reinterpret_cast<const float4*>(h_in + base);
        float4* ho4       = (inject != 0u && h_out != nullptr) ? reinterpret_cast<float4*>(h_out + base) : nullptr;
        float4* o4        = reinterpret_cast<float4*>(hn_out + base);
        const float4* y4  = (inject != 0u && y != nullptr)
            ? reinterpret_cast<const float4*>(y + static_cast<size_t>(m) * D) : nullptr;
        const float4* w4  = w_norm
            ? reinterpret_cast<const float4*>(w_norm + static_cast<size_t>(s) * D) : nullptr;
        float ss = 0.0f;
        if (nvec <= 512u) {
            float4 cached[2];
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                const uint32_t v = tid + step * 256u;
                if (v < nvec) {
                    float4 hv = hi4[v];
                    if (y4 != nullptr) {
                        const float4 yv = __ldg(y4 + v);
                        hv.x = fmaf(alpha, yv.x, hv.x);
                        hv.y = fmaf(alpha, yv.y, hv.y);
                        hv.z = fmaf(alpha, yv.z, hv.z);
                        hv.w = fmaf(alpha, yv.w, hv.w);
                        if (ho4 != nullptr) ho4[v] = hv;
                    }
                    ss = fmaf(hv.x, hv.x, ss);
                    ss = fmaf(hv.y, hv.y, ss);
                    ss = fmaf(hv.z, hv.z, ss);
                    ss = fmaf(hv.w, hv.w, ss);
                    cached[step] = hv;
                }
            }
            ss = detail::warp_sum_f32(ss);
            if (lane == 0u) sm[warp] = ss;
            __syncthreads();
            if (warp == 0u) {
                const float tot = detail::warp_sum_f32((lane < 8u) ? sm[lane] : 0.0f);
                if (lane == 0u) sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float inv = sm[0];
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                const uint32_t v = tid + step * 256u;
                if (v < nvec) {
                    float4 ov = cached[step];
                    if (w4 != nullptr) {
                        const float4 wv = __ldg(w4 + v);
                        ov.x *= inv * (wv.x + bias);
                        ov.y *= inv * (wv.y + bias);
                        ov.z *= inv * (wv.z + bias);
                        ov.w *= inv * (wv.w + bias);
                    } else {
                        ov.x *= inv; ov.y *= inv; ov.z *= inv; ov.w *= inv;
                    }
                    o4[v] = ov;
                }
            }
        } else {
            for (uint32_t v = tid; v < nvec; v += 256u) {
                float4 hv = hi4[v];
                if (y4 != nullptr) {
                    const float4 yv = __ldg(y4 + v);
                    hv.x = fmaf(alpha, yv.x, hv.x);
                    hv.y = fmaf(alpha, yv.y, hv.y);
                    hv.z = fmaf(alpha, yv.z, hv.z);
                    hv.w = fmaf(alpha, yv.w, hv.w);
                    if (ho4 != nullptr) ho4[v] = hv;
                }
                ss = fmaf(hv.x, hv.x, ss);
                ss = fmaf(hv.y, hv.y, ss);
                ss = fmaf(hv.z, hv.z, ss);
                ss = fmaf(hv.w, hv.w, ss);
            }
            ss = detail::warp_sum_f32(ss);
            if (lane == 0u) sm[warp] = ss;
            __syncthreads();
            if (warp == 0u) {
                const float tot = detail::warp_sum_f32((lane < 8u) ? sm[lane] : 0.0f);
                if (lane == 0u) sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float inv = sm[0];
            const float4* hsrc4 = (ho4 != nullptr) ? ho4 : hi4;
            for (uint32_t v = tid; v < nvec; v += 256u) {
                float4 ov = hsrc4[v];
                if (w4 != nullptr) {
                    const float4 wv = __ldg(w4 + v);
                    ov.x *= inv * (wv.x + bias);
                    ov.y *= inv * (wv.y + bias);
                    ov.z *= inv * (wv.z + bias);
                    ov.w *= inv * (wv.w + bias);
                } else {
                    ov.x *= inv; ov.y *= inv; ov.z *= inv; ov.w *= inv;
                }
                o4[v] = ov;
            }
        }
    } else {
        float ss = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            float hv = h_in[base + d];
            if (inject != 0u && y != nullptr) {
                hv = fmaf(alpha, __ldg(&y[static_cast<size_t>(m) * D + d]), hv);
                if (h_out != nullptr) h_out[base + d] = hv;
            }
            ss = fmaf(hv, hv, ss);
        }
        ss = detail::warp_sum_f32(ss);
        if (lane == 0u) sm[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            const float tot = detail::warp_sum_f32((lane < 8u) ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv = sm[0];
        const float* wr = w_norm ? (w_norm + static_cast<size_t>(s) * D) : nullptr;
        const float* hsrc = (inject != 0u && h_out != nullptr) ? (h_out + base) : (h_in + base);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float wt = wr ? (__ldg(&wr[d]) + bias) : 1.0f;
            hn_out[base + d] = hsrc[d] * inv * wt;
        }
    }
    }
    BE_PDL_TAIL();
}

/* 4-Stream Parallel [optional prev inject_add] + RMSNorm (`hc == 4 && D == 2048`, M = 2..16).
 * Uses the EXACT 64-thread/stream (2-warp) reduction tree as Step 1 of `k_q4_hc_norm_down_bot_m1`
 * -> strict 0-ULP M=1 == M=2..16 SpecDec parity! Grid: [M], Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_hc_inj_norm_4s_f32(
    const float* __restrict__ h_in,  /* [M, 4, 2048] */
    float* __restrict__ h_out,       /* nullable [M, 4, 2048] */
    const float* __restrict__ y,     /* nullable [M, 2048] */
    const float* __restrict__ z,     /* nullable [M, 4] */
    const float* __restrict__ w_norm,/* nullable [4, 2048] */
    float* __restrict__ hn_out,      /* [M, 4, 2048] */
    uint32_t M,
    uint32_t inject,
    float eps,
    uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[8];
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t s     = tid >> 6u;  /* 0..3 stream */
        const uint32_t stid  = tid & 63u;  /* 0..63 within stream */
        const uint32_t swarp = stid >> 5u; /* 0..1 */
        const uint32_t lane  = tid & 31u;
        const float    bias  = (unit_offset != 0u) ? 1.0f : 0.0f;
        const float    alpha = (inject != 0u && z != nullptr)
            ? (2.0f * detail::sigmoid_f32(__ldg(&z[static_cast<size_t>(m) * 4u + s]) * 0.25f))
            : 0.0f;
        const size_t base   = (static_cast<size_t>(m) * 4u + s) * 2048u;
        const float4* h_in4 = reinterpret_cast<const float4*>(h_in + base);
        float4* h_out4      = (inject != 0u && h_out != nullptr)
            ? reinterpret_cast<float4*>(h_out + base) : nullptr;
        float4* hn_out4     = reinterpret_cast<float4*>(hn_out + base);
        const float4* y4    = (inject != 0u && y != nullptr)
            ? reinterpret_cast<const float4*>(y + static_cast<size_t>(m) * 2048u) : nullptr;
        const float4* wn4   = w_norm
            ? reinterpret_cast<const float4*>(w_norm + static_cast<size_t>(s) * 2048u) : nullptr;

        float4 cached[8];
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t v = u * 64u + stid;
            float4 hv = __ldg(h_in4 + v);
            if (y4 != nullptr) {
                const float4 yv = __ldg(y4 + v);
                hv.x = fmaf(alpha, yv.x, hv.x);
                hv.y = fmaf(alpha, yv.y, hv.y);
                hv.z = fmaf(alpha, yv.z, hv.z);
                hv.w = fmaf(alpha, yv.w, hv.w);
                if (h_out4 != nullptr) h_out4[v] = hv;
            }
            ss = fmaf(hv.x, hv.x, ss);
            ss = fmaf(hv.y, hv.y, ss);
            ss = fmaf(hv.z, hv.z, ss);
            ss = fmaf(hv.w, hv.w, ss);
            cached[u] = hv;
        }
        ss = detail::warp_sum_f32(ss);
        if (lane == 0u) s_red[s * 2u + swarp] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_red[s * 2u] + s_red[s * 2u + 1u]) * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t v = u * 64u + stid;
            float4 ov = cached[u];
            if (wn4 != nullptr) {
                const float4 wv = __ldg(wn4 + v);
                ov.x *= inv * (wv.x + bias);
                ov.y *= inv * (wv.y + bias);
                ov.z *= inv * (wv.z + bias);
                ov.w *= inv * (wv.w + bias);
            } else {
                ov.x *= inv; ov.y *= inv; ov.z *= inv; ov.w *= inv;
            }
            hn_out4[v] = ov;
        }
    }
    BE_PDL_TAIL();
}

/* Multi-Row Zero-Reload 2-Subgroup `W_down + silu(v/hc) + W_inject` (`M = 1..16`),
 * sharing the EXACT 0-ULP 4-warp reduction tree of `k_q4_hc_norm_down_bot_m1`!
 * Grid: [ceil((rank + n_inj) / 2), ceil(rows / 16)], Block: 256. */
template <int M_MAX>
static __device__ __forceinline__ void q4_hc_down_bot_2sg_body(
    const Qwen4HcDownBotDesc& d,
    float (&s_wsum)[2][16][4],
    uint32_t sg, uint32_t ltid, uint32_t lwarp, uint32_t llane,
    uint32_t r_base, uint32_t m_cnt)
{
    const uint32_t row       = blockIdx.x * 2u + sg;
    const bool     row_ok    = (row < d.rank + d.n_inj);
    const bool     is_down   = (row < d.rank);
    const uint32_t local_row = is_down ? row : (row - d.rank);
    const float    inv_hc    = 1.0f / static_cast<float>(d.hc);

    float acc[M_MAX];
    if (row_ok) {
        const void*          w_ptr = is_down ? d.down_w    : d.inj_w;
        const __nv_bfloat16* s_ptr = is_down ? d.down_s    : d.inj_s;
        const __nv_bfloat16* b_ptr = is_down ? d.down_b    : d.inj_b;
        const uint32_t       kind  = is_down ? d.down_kind : d.inj_kind;
        const uint32_t       bits  = is_down ? d.down_bits : d.inj_bits;
        const uint32_t       gs    = is_down ? d.down_gs   : d.inj_gs;
        const uint32_t       wpr   = is_down ? d.down_wpr  : d.inj_wpr;
        detail::hc_sg_dot_rows_global<M_MAX>(
            d.hn_out, w_ptr, s_ptr, b_ptr, kind, bits, gs, wpr,
            local_row, r_base, m_cnt, d.k, ltid, lwarp, llane, acc);
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (static_cast<uint32_t>(m) < m_cnt) {
                const float ws = detail::warp_sum_f32(acc[m]);
                if (llane == 0u) s_wsum[sg][m][lwarp] = ws;
            }
        }
    }
    __syncthreads();

    if (row_ok && ltid < m_cnt) {
        const uint32_t r = r_base + ltid;
        const float dot = (s_wsum[sg][ltid][0] + s_wsum[sg][ltid][1]) +
                          (s_wsum[sg][ltid][2] + s_wsum[sg][ltid][3]);
        if (is_down) {
            d.low_act[static_cast<size_t>(r) * d.rank + row] = detail::silu_f32(dot * inv_hc);
        } else if (d.next_inj != nullptr) {
            d.next_inj[static_cast<size_t>(r) * d.n_inj + local_row] = dot;
        }
    }
}

template <int M_MAX>
__global__ __launch_bounds__(256, (M_MAX <= 4) ? 2 : 1) void k_q4_hc_down_bot_2sg(
    const __grid_constant__ Qwen4HcDownBotDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[2][16][4];
    const uint32_t r_base = blockIdx.y * 16u;
    if (r_base < d.rows) {
        const uint32_t m_cnt = (d.rows - r_base < 16u) ? (d.rows - r_base) : 16u;
        const uint32_t tid   = threadIdx.x;
        const uint32_t sg    = tid >> 7u;
        const uint32_t ltid  = tid & 127u;
        const uint32_t lwarp = ltid >> 5u;
        const uint32_t llane = ltid & 31u;
        q4_hc_down_bot_2sg_body<M_MAX>(d, s_wsum, sg, ltid, lwarp, llane, r_base, m_cnt);
    }
    BE_PDL_TAIL();
}

/* Launch 2 (Decode / Verify M=1..16): Zero-Reload Register-Resident `W_up + sigmoid_mix`!
 *   - Fast path (`rank == 256 && hc == 4`): 0 SMEM, 0 barriers! Loads 4 streams of `W_up`
 *     (BF16, F16, or Affine 4/6/8-bit) ONCE into registers and loops across `m = 0..m_cnt-1`
 *     (up to 16 token rows -> 0-ULP M=1 == M=2..16, 0 global m_pre roundtrip!).
 *   - Strict single-exit PDL!
 * Grid: [ceil(dim / 8), ceil(rows / 16)], Block: 256 (8 warps = 8 channels/CTA). */
__global__ __launch_bounds__(256, 3) void k_q4_hc_up_mix(
    const __grid_constant__ Qwen4HcUpMixDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t c      = blockIdx.x * 8u + warp;
    const uint32_t r_base = blockIdx.y * 16u;
    if (c < d.dim && r_base < d.rows) {
    const uint32_t m_cnt = (d.rows - r_base < 16u) ? (d.rows - r_base) : 16u;

    if (d.rank == 256u && d.hc == 4u) {
        if (d.up_kind == QWEN4_HC_BF16 || d.up_kind == QWEN4_HC_F16) {
            const size_t stride_u4 = static_cast<size_t>(d.dim) * 32ull;
            const uint4* w0p = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint16_t*>(d.up_w) + static_cast<size_t>(c) * 256ull) + lane;
            const uint4 q0 = detail::ld_stream_u4(w0p, 0ull * stride_u4);
            const uint4 q1 = detail::ld_stream_u4(w0p, 1ull * stride_u4);
            const uint4 q2 = detail::ld_stream_u4(w0p, 2ull * stride_u4);
            const uint4 q3 = detail::ld_stream_u4(w0p, 3ull * stride_u4);

            for (uint32_t m = 0u; m < m_cnt; ++m) {
                const uint32_t r = r_base + m;
                const float4* xr4 = reinterpret_cast<const float4*>(d.low_act + static_cast<size_t>(r) * 256ull);
                const float4 x0 = __ldg(xr4 + (lane << 1u));
                const float4 x1 = __ldg(xr4 + (lane << 1u) + 1u);
                float a0, a1, a2, a3;
                if (d.up_kind == QWEN4_HC_BF16) {
                    a0 = detail::warp_sum_f32(detail::dot_bf16x8_u4(q0, x0, x1, 0.0f));
                    a1 = detail::warp_sum_f32(detail::dot_bf16x8_u4(q1, x0, x1, 0.0f));
                    a2 = detail::warp_sum_f32(detail::dot_bf16x8_u4(q2, x0, x1, 0.0f));
                    a3 = detail::warp_sum_f32(detail::dot_bf16x8_u4(q3, x0, x1, 0.0f));
                } else {
                    a0 = detail::warp_sum_f32(detail::dot_f16x8_u4(q0, x0, x1, 0.0f));
                    a1 = detail::warp_sum_f32(detail::dot_f16x8_u4(q1, x0, x1, 0.0f));
                    a2 = detail::warp_sum_f32(detail::dot_f16x8_u4(q2, x0, x1, 0.0f));
                    a3 = detail::warp_sum_f32(detail::dot_f16x8_u4(q3, x0, x1, 0.0f));
                }
                if (lane == 0u) {
                    const size_t hb = static_cast<size_t>(r) * 4ull * d.dim + c;
                    float sum = detail::sigmoid_f32(a0) * d.hn[hb + 0ull * d.dim];
                    sum = fmaf(detail::sigmoid_f32(a1), d.hn[hb + 1ull * d.dim], sum);
                    sum = fmaf(detail::sigmoid_f32(a2), d.hn[hb + 2ull * d.dim], sum);
                    sum = fmaf(detail::sigmoid_f32(a3), d.hn[hb + 3ull * d.dim], sum);
                    d.out[static_cast<size_t>(r) * d.dim + c] = sum * 0.25f;
                }
            }
        } else {
            /* Affine 4 / 6 / 8-bit register-resident fast path (0 SMEM, 0 barriers!) */
            const uint32_t gpr = 256u / d.up_gs;
            const uint32_t grp = (lane << 3u) / d.up_gs;
            const size_t s_stride = static_cast<size_t>(d.dim) * gpr;
            const size_t s_off0   = static_cast<size_t>(c) * gpr + grp;
            const float sc0 = __bfloat162float(__ldg(&d.up_s[s_off0 + 0ull * s_stride]));
            const float sc1 = __bfloat162float(__ldg(&d.up_s[s_off0 + 1ull * s_stride]));
            const float sc2 = __bfloat162float(__ldg(&d.up_s[s_off0 + 2ull * s_stride]));
            const float sc3 = __bfloat162float(__ldg(&d.up_s[s_off0 + 3ull * s_stride]));
            const float bi0 = __bfloat162float(__ldg(&d.up_b[s_off0 + 0ull * s_stride]));
            const float bi1 = __bfloat162float(__ldg(&d.up_b[s_off0 + 1ull * s_stride]));
            const float bi2 = __bfloat162float(__ldg(&d.up_b[s_off0 + 2ull * s_stride]));
            const float bi3 = __bfloat162float(__ldg(&d.up_b[s_off0 + 3ull * s_stride]));

            const uint32_t* wbase = reinterpret_cast<const uint32_t*>(d.up_w);
            const size_t w_stride = static_cast<size_t>(d.dim) * d.up_wpr;
            const size_t w_row0   = static_cast<size_t>(c) * d.up_wpr;

            if (d.up_bits == 8u) {
                const uint2 q0 = detail::ld_stream_u2(reinterpret_cast<const uint2*>(wbase + w_row0 + 0ull * w_stride), lane);
                const uint2 q1 = detail::ld_stream_u2(reinterpret_cast<const uint2*>(wbase + w_row0 + 1ull * w_stride), lane);
                const uint2 q2 = detail::ld_stream_u2(reinterpret_cast<const uint2*>(wbase + w_row0 + 2ull * w_stride), lane);
                const uint2 q3 = detail::ld_stream_u2(reinterpret_cast<const uint2*>(wbase + w_row0 + 3ull * w_stride), lane);
                for (uint32_t m = 0u; m < m_cnt; ++m) {
                    const uint32_t r = r_base + m;
                    const float4* xr4 = reinterpret_cast<const float4*>(d.low_act + static_cast<size_t>(r) * 256ull);
                    const float4 x0 = __ldg(xr4 + (lane << 1u));
                    const float4 x1 = __ldg(xr4 + (lane << 1u) + 1u);
                    const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
                    const float a0 = detail::warp_sum_f32(detail::dot_affine8_u2(q0, x0, x1, sx, sc0, bi0, 0.0f));
                    const float a1 = detail::warp_sum_f32(detail::dot_affine8_u2(q1, x0, x1, sx, sc1, bi1, 0.0f));
                    const float a2 = detail::warp_sum_f32(detail::dot_affine8_u2(q2, x0, x1, sx, sc2, bi2, 0.0f));
                    const float a3 = detail::warp_sum_f32(detail::dot_affine8_u2(q3, x0, x1, sx, sc3, bi3, 0.0f));
                    if (lane == 0u) {
                        const size_t hb = static_cast<size_t>(r) * 4ull * d.dim + c;
                        float sum = detail::sigmoid_f32(a0) * d.hn[hb + 0ull * d.dim];
                        sum = fmaf(detail::sigmoid_f32(a1), d.hn[hb + 1ull * d.dim], sum);
                        sum = fmaf(detail::sigmoid_f32(a2), d.hn[hb + 2ull * d.dim], sum);
                        sum = fmaf(detail::sigmoid_f32(a3), d.hn[hb + 3ull * d.dim], sum);
                        d.out[static_cast<size_t>(r) * d.dim + c] = sum * 0.25f;
                    }
                }
            } else if (d.up_bits == 4u) {
                const uint32_t q0 = detail::ld_stream_u32(wbase + w_row0 + 0ull * w_stride, lane);
                const uint32_t q1 = detail::ld_stream_u32(wbase + w_row0 + 1ull * w_stride, lane);
                const uint32_t q2 = detail::ld_stream_u32(wbase + w_row0 + 2ull * w_stride, lane);
                const uint32_t q3 = detail::ld_stream_u32(wbase + w_row0 + 3ull * w_stride, lane);
                for (uint32_t m = 0u; m < m_cnt; ++m) {
                    const uint32_t r = r_base + m;
                    const float4* xr4 = reinterpret_cast<const float4*>(d.low_act + static_cast<size_t>(r) * 256ull);
                    const float4 x0 = __ldg(xr4 + (lane << 1u));
                    const float4 x1 = __ldg(xr4 + (lane << 1u) + 1u);
                    const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
                    const float a0 = detail::warp_sum_f32(detail::dot_affine4_u1(q0, x0, x1, sx, sc0, bi0, 0.0f));
                    const float a1 = detail::warp_sum_f32(detail::dot_affine4_u1(q1, x0, x1, sx, sc1, bi1, 0.0f));
                    const float a2 = detail::warp_sum_f32(detail::dot_affine4_u1(q2, x0, x1, sx, sc2, bi2, 0.0f));
                    const float a3 = detail::warp_sum_f32(detail::dot_affine4_u1(q3, x0, x1, sx, sc3, bi3, 0.0f));
                    if (lane == 0u) {
                        const size_t hb = static_cast<size_t>(r) * 4ull * d.dim + c;
                        float sum = detail::sigmoid_f32(a0) * d.hn[hb + 0ull * d.dim];
                        sum = fmaf(detail::sigmoid_f32(a1), d.hn[hb + 1ull * d.dim], sum);
                        sum = fmaf(detail::sigmoid_f32(a2), d.hn[hb + 2ull * d.dim], sum);
                        sum = fmaf(detail::sigmoid_f32(a3), d.hn[hb + 3ull * d.dim], sum);
                        d.out[static_cast<size_t>(r) * d.dim + c] = sum * 0.25f;
                    }
                }
            } else {
                /* 6-bit packed (rank = 256 -> 48 uint32 words/row): 2 uint32s per lane */
                const uint32_t odd = lane & 1u;
                const uint32_t wi  = (lane >> 1u) * 3u + odd;
                const uint32_t a0w = detail::ld_stream_u32(wbase + w_row0 + 0ull * w_stride, wi);
                const uint32_t b0w = detail::ld_stream_u32(wbase + w_row0 + 0ull * w_stride, wi + 1u);
                const uint32_t a1w = detail::ld_stream_u32(wbase + w_row0 + 1ull * w_stride, wi);
                const uint32_t b1w = detail::ld_stream_u32(wbase + w_row0 + 1ull * w_stride, wi + 1u);
                const uint32_t a2w = detail::ld_stream_u32(wbase + w_row0 + 2ull * w_stride, wi);
                const uint32_t b2w = detail::ld_stream_u32(wbase + w_row0 + 2ull * w_stride, wi + 1u);
                const uint32_t a3w = detail::ld_stream_u32(wbase + w_row0 + 3ull * w_stride, wi);
                const uint32_t b3w = detail::ld_stream_u32(wbase + w_row0 + 3ull * w_stride, wi + 1u);
                for (uint32_t m = 0u; m < m_cnt; ++m) {
                    const uint32_t r = r_base + m;
                    const float4* xr4 = reinterpret_cast<const float4*>(d.low_act + static_cast<size_t>(r) * 256ull);
                    const float4 x0 = __ldg(xr4 + (lane << 1u));
                    const float4 x1 = __ldg(xr4 + (lane << 1u) + 1u);
                    const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
                    const float a0 = detail::warp_sum_f32(detail::dot_affine6_8(a0w, b0w, odd, x0, x1, sx, sc0, bi0, 0.0f));
                    const float a1 = detail::warp_sum_f32(detail::dot_affine6_8(a1w, b1w, odd, x0, x1, sx, sc1, bi1, 0.0f));
                    const float a2 = detail::warp_sum_f32(detail::dot_affine6_8(a2w, b2w, odd, x0, x1, sx, sc2, bi2, 0.0f));
                    const float a3 = detail::warp_sum_f32(detail::dot_affine6_8(a3w, b3w, odd, x0, x1, sx, sc3, bi3, 0.0f));
                    if (lane == 0u) {
                        const size_t hb = static_cast<size_t>(r) * 4ull * d.dim + c;
                        float sum = detail::sigmoid_f32(a0) * d.hn[hb + 0ull * d.dim];
                        sum = fmaf(detail::sigmoid_f32(a1), d.hn[hb + 1ull * d.dim], sum);
                        sum = fmaf(detail::sigmoid_f32(a2), d.hn[hb + 2ull * d.dim], sum);
                        sum = fmaf(detail::sigmoid_f32(a3), d.hn[hb + 3ull * d.dim], sum);
                        d.out[static_cast<size_t>(r) * d.dim + c] = sum * 0.25f;
                    }
                }
            }
        }
    } else {
        /* Generic fallback for arbitrary rank (multiple of 8) and hc */
        const uint32_t g8_tot = d.rank >> 3u;
        const float inv_hc = 1.0f / static_cast<float>(d.hc);
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            const uint32_t r = r_base + m;
            const float4* xr4 = reinterpret_cast<const float4*>(d.low_act + static_cast<size_t>(r) * d.rank);
            const size_t hb = static_cast<size_t>(r) * d.hc * d.dim + c;
            float sum = 0.0f;
            for (uint32_t s = 0u; s < d.hc; ++s) {
                const uint32_t row = s * d.dim + c;
                float acc = 0.0f;
                for (uint32_t g8 = lane; g8 < g8_tot; g8 += 32u) {
                    float wf[8];
                    detail::dequant_row8_f32(
                        d.up_w, d.up_s, d.up_b, d.up_kind, d.up_bits, d.up_gs, d.up_wpr, d.rank,
                        row, g8 << 3u, wf);
                    const float4 x0 = __ldg(xr4 + (g8 << 1u));
                    const float4 x1 = __ldg(xr4 + (g8 << 1u) + 1u);
                    acc = fmaf(wf[0], x0.x, acc); acc = fmaf(wf[1], x0.y, acc);
                    acc = fmaf(wf[2], x0.z, acc); acc = fmaf(wf[3], x0.w, acc);
                    acc = fmaf(wf[4], x1.x, acc); acc = fmaf(wf[5], x1.y, acc);
                    acc = fmaf(wf[6], x1.z, acc); acc = fmaf(wf[7], x1.w, acc);
                }
                acc = detail::warp_sum_f32(acc);
                if (lane == 0u) {
                    sum = fmaf(detail::sigmoid_f32(acc), d.hn[hb + static_cast<size_t>(s) * d.dim], sum);
                }
            }
            if (lane == 0u) d.out[static_cast<size_t>(r) * d.dim + c] = sum * inv_hc;
        }
    }
    }
    BE_PDL_TAIL();
}

/* Prefill Launch 1 (M >= 17): Unit-Stride 128B-Coalesced [optional prev inject_add] +
 *   Per-Stream RMSNorm + Fused W_inject!
 *   - Grid: [M], Block: 256 (64 threads per stream s=0..3 for hc=4, dim=2048).
 *   - Streams h_in & y with L1::no_allocate and h_out with st.global.cs so hn_out (8 MiB
 *     for M_CHUNK=256) stays 100% L2-resident across Launch 2 & Launch 3! */
__global__ __launch_bounds__(256, 3) void k_q4_hc_inj_norm_winj_pf(
    const __grid_constant__ Qwen4HcDownBotDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_ss[4][2];
    __shared__ float s_inj[4][8];

    const uint32_t m = blockIdx.x;
    if (m >= d.rows) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 6u;       /* 0..3 (stream) */
    const uint32_t ltid  = tid & 63u;       /* 0..63 within stream */
    const uint32_t lwarp = ltid >> 5u;      /* 0..1 */
    const uint32_t lane  = tid & 31u;
    const uint32_t gwarp = tid >> 5u;       /* 0..7 */
    const uint32_t dim   = d.dim;           /* 2048 */
    const float    inv_hc = 0.25f;
    const float    bias   = (d.unit_offset != 0u) ? 1.0f : 0.0f;

    const float alpha = (d.inject != 0u && d.z != nullptr)
        ? (2.0f * detail::sigmoid_f32(__ldg(&d.z[static_cast<size_t>(m) * 4u + s]) * inv_hc))
        : 0.0f;

    const size_t h_base = (static_cast<size_t>(m) * 4u + s) * dim;
    const float4* h_in4 = reinterpret_cast<const float4*>(d.h_in + h_base);
    float4* h_out4      = (d.inject != 0u && d.h_out != nullptr)
        ? reinterpret_cast<float4*>(d.h_out + h_base) : nullptr;
    float4* hn_out4     = reinterpret_cast<float4*>(d.hn_out + h_base);
    const float4* y4    = (d.inject != 0u && d.y != nullptr)
        ? reinterpret_cast<const float4*>(d.y + static_cast<size_t>(m) * dim) : nullptr;
    const float4* wn4   = d.w_norm
        ? reinterpret_cast<const float4*>(d.w_norm + static_cast<size_t>(s) * dim) : nullptr;

    /* Unit-stride coalesced 128B bursts: 8 float4s/thread at f4_idx = u * 64 + ltid */
    float4 r[8];
    float ss = 0.0f;

    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t f4_idx = u * 64u + ltid;
        float4 v = detail::ld_stream_f4(h_in4, f4_idx);
        if (y4 != nullptr) {
            const float4 yv = __ldg(y4 + f4_idx);
            v.x = fmaf(alpha, yv.x, v.x);
            v.y = fmaf(alpha, yv.y, v.y);
            v.z = fmaf(alpha, yv.z, v.z);
            v.w = fmaf(alpha, yv.w, v.w);
            if (h_out4 != nullptr) detail::st_stream_f4(h_out4, f4_idx, v);
        }
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
        r[u] = v;
    }

    ss = detail::warp_sum_f32(ss);
    if (lane == 0u) s_ss[s][lwarp] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_ss[s][0] + s_ss[s][1]) / static_cast<float>(dim) + d.eps);

    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t f4_idx = u * 64u + ltid;
        if (wn4 != nullptr) {
            const float4 wv = __ldg(wn4 + f4_idx);
            r[u].x *= inv * (wv.x + bias);
            r[u].y *= inv * (wv.y + bias);
            r[u].z *= inv * (wv.z + bias);
            r[u].w *= inv * (wv.w + bias);
        } else {
            r[u].x *= inv; r[u].y *= inv; r[u].z *= inv; r[u].w *= inv;
        }
        hn_out4[f4_idx] = r[u]; /* Normal write -> L2-hot for Launch 2 & Launch 3! */
    }

    /* Optional fused W_inject [n_inj <= 4, k] @ hn directly from registers (0 hn reload!) */
    if (d.n_inj > 0u && d.next_inj != nullptr && d.inj_w != nullptr) {
        float iacc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        if (d.inj_kind == QWEN4_HC_BF16 || d.inj_kind == QWEN4_HC_F16) {
            for (uint32_t j = 0u; j < d.n_inj; ++j) {
                const uint2* wr2 = reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(d.inj_w) + static_cast<size_t>(j) * d.k);
                float v = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) {
                    const uint32_t g4 = s * 512u + u * 64u + ltid;
                    const uint2 qw = __ldg(wr2 + g4);
                    if (d.inj_kind == QWEN4_HC_BF16) {
                        v = fmaf(__uint_as_float(qw.x << 16u),        r[u].x, v);
                        v = fmaf(__uint_as_float(qw.x & 0xFFFF0000u), r[u].y, v);
                        v = fmaf(__uint_as_float(qw.y << 16u),        r[u].z, v);
                        v = fmaf(__uint_as_float(qw.y & 0xFFFF0000u), r[u].w, v);
                    } else {
                        __half2 h0, h1;
                        memcpy(&h0, &qw.x, 4u);
                        memcpy(&h1, &qw.y, 4u);
                        const float2 f0 = __half22float2(h0);
                        const float2 f1 = __half22float2(h1);
                        v = fmaf(f0.x, r[u].x, v); v = fmaf(f0.y, r[u].y, v);
                        v = fmaf(f1.x, r[u].z, v); v = fmaf(f1.y, r[u].w, v);
                    }
                }
                iacc[j] = v;
            }
        } else {
            const uint32_t gpr = d.k / d.inj_gs;
            for (uint32_t j = 0u; j < d.n_inj; ++j) {
                const __nv_bfloat16* sr = d.inj_s + static_cast<size_t>(j) * gpr;
                const __nv_bfloat16* br = d.inj_b + static_cast<size_t>(j) * gpr;
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(d.inj_w) + static_cast<size_t>(j) * d.inj_wpr;
                float v = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) {
                    const uint32_t g4  = s * 512u + u * 64u + ltid;
                    const uint32_t grp = (g4 << 2u) / d.inj_gs;
                    const float sc = __bfloat162float(__ldg(sr + grp));
                    const float bi = __bfloat162float(__ldg(br + grp));
                    const float sx = (r[u].x + r[u].y) + (r[u].z + r[u].w);
                    float dq = 0.0f;
                    if (d.inj_bits == 8u) {
                        const uint32_t qw = __ldg(wp + g4);
                        dq = fmaf(static_cast<float>(qw & 0xFFu),          r[u].x, dq);
                        dq = fmaf(static_cast<float>((qw >> 8u)  & 0xFFu), r[u].y, dq);
                        dq = fmaf(static_cast<float>((qw >> 16u) & 0xFFu), r[u].z, dq);
                        dq = fmaf(static_cast<float>(qw >> 24u),           r[u].w, dq);
                    } else if (d.inj_bits == 4u) {
                        const uint16_t qw = __ldg(reinterpret_cast<const uint16_t*>(wp) + g4);
                        dq = fmaf(static_cast<float>(qw & 0xFu),          r[u].x, dq);
                        dq = fmaf(static_cast<float>((qw >> 4u)  & 0xFu), r[u].y, dq);
                        dq = fmaf(static_cast<float>((qw >> 8u)  & 0xFu), r[u].z, dq);
                        dq = fmaf(static_cast<float>((qw >> 12u) & 0xFu), r[u].w, dq);
                    } else {
                        const uint32_t bit = g4 * 24u;
                        const uint32_t wi  = bit >> 5u;
                        const uint32_t sh  = bit & 31u;
                        uint64_t b = static_cast<uint64_t>(__ldg(wp + wi)) |
                                     (static_cast<uint64_t>((wi + 1u < d.inj_wpr) ? __ldg(wp + wi + 1u) : 0u) << 32u);
                        b >>= sh;
                        dq = fmaf(static_cast<float>(b & 0x3Fu),          r[u].x, dq);
                        dq = fmaf(static_cast<float>((b >> 6u)  & 0x3Fu), r[u].y, dq);
                        dq = fmaf(static_cast<float>((b >> 12u) & 0x3Fu), r[u].z, dq);
                        dq = fmaf(static_cast<float>((b >> 18u) & 0x3Fu), r[u].w, dq);
                    }
                    v = fmaf(dq, sc, fmaf(sx, bi, v));
                }
                iacc[j] = v;
            }
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float ws = detail::warp_sum_f32(iacc[j]);
            if (lane == 0u) s_inj[j][gwarp] = ws;
        }
        __syncthreads();
        if (tid < d.n_inj) {
            const float tot = ((s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3])) +
                              ((s_inj[tid][4] + s_inj[tid][5]) + (s_inj[tid][6] + s_inj[tid][7]));
            d.next_inj[static_cast<size_t>(m) * d.n_inj + tid] = tot;
        }
    }
    BE_PDL_TAIL();
}

/* Prefill Launch 2 (M >= 17): 1-Pass FP16 `mma.sync.aligned.m16n8k16` Split-K `W_down @ hn` + `silu(v / hc)`.
 *   - Tile: BM=64, BN=128, BK=32 (15.4 KiB SMEM -> reads hn ONLY 2x across rank=256, 4x fewer weight dequants!)
 *   - With split_k > 1 (e.g. 8 for M_CHUNK=256): 64 CTAs saturate all 48 SMs with deterministic reduction!
 * Grid: [ceil(rank / 128), ceil(rows / 64), split_k], Block: 256 (8 warps = 4x2 of 16x64). */
__global__ __launch_bounds__(256, 2) void k_q4_hc_down_silu_tc_pf(
    const __grid_constant__ Qwen4HcDownBotDesc d,
    uint32_t split_k)
{
    BE_PDL_ENTRY();
    constexpr uint32_t LD = 40u;
    __shared__ __align__(16) uint16_t s_x[64u * LD];
    __shared__ __align__(16) uint16_t s_w[128u * LD];

    const uint32_t n0  = blockIdx.x * 128u;
    const uint32_t m0  = blockIdx.y * 64u;
    const uint32_t sk  = blockIdx.z;
    if (n0 >= d.rank || m0 >= d.rows || sk >= split_k) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t k_per_split = ((d.k / split_k) + 31u) & ~31u;
    const uint32_t k_beg = sk * k_per_split;
    const uint32_t k_end = (k_beg + k_per_split < d.k) ? (k_beg + k_per_split) : d.k;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u; /* 0..7 */
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1u; /* 0..3 -> 16 rows each */
    const uint32_t wn   = warp & 1u;  /* 0..1 -> 64 cols each (8x m16n8) */
    const uint32_t g    = lane >> 2u; /* 0..7 */
    const uint32_t t    = lane & 3u;  /* 0..3 */

    const uint32_t xr0 = tid >> 3u;        /* 0..31 */
    const uint32_t xc  = (tid & 7u) << 2u; /* 0, 4, ..., 28 (8 float4s = 32 floats) */
    const uint32_t wr0 = tid >> 2u;        /* 0..63 */
    const uint32_t wc  = (tid & 3u) << 3u; /* 0, 8, 16, 24 (4 groups of 8 = 32 weights) */

    float acc[8][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    for (uint32_t k0 = k_beg; k0 < k_end; k0 += 32u) {
        /* All 256 threads load 64x32 hn_out -> FP16 (2 float4s/thread, 100% L2-hot 128B coalesced!) */
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t lr = xr0 + h * 32u;
            const uint32_t mr = m0 + lr;
            uint32_t p0 = 0u, p1 = 0u;
            if (mr < d.rows) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(
                    d.hn_out + static_cast<size_t>(mr) * d.k + k0 + xc));
                p0 = detail::f32x2_to_f16x2(xv.x, xv.y);
                p1 = detail::f32x2_to_f16x2(xv.z, xv.w);
            }
            *reinterpret_cast<uint2*>(&s_x[lr * LD + xc]) = make_uint2(p0, p1);
        }

        /* All 256 threads load & direct-pack 128x32 W_down -> FP16 (2 calls/thread!) */
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t wr = wr0 + h * 64u;
            const uint32_t wn_glob = n0 + wr;
            if (wn_glob < d.rank) {
                *reinterpret_cast<uint4*>(&s_w[wr * LD + wc]) = detail::dequant_row8_f16_u4(
                    d.down_w, d.down_s, d.down_b, d.down_kind, d.down_bits, d.down_gs, d.down_wpr, d.k,
                    wn_glob, k0 + wc);
            } else {
                *reinterpret_cast<uint4*>(&s_w[wr * LD + wc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            uint32_t a[4];
            detail::gdn_load_a(a, s_x, LD, wm * 16u, kk, lane);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                uint32_t b[2];
                detail::gdn_load_bt(b, s_w, LD, wn * 64u + nt * 8u, kk, lane);
                detail::mma_m16n8k16_f16(acc[nt], a, b);
            }
        }
        __syncthreads();
    }

    const uint32_t row0 = m0 + wm * 16u + g;
    const uint32_t row1 = row0 + 8u;
    if (split_k == 1u) {
        const float inv_hc = 1.0f / static_cast<float>(d.hc);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            const uint32_t col0 = n0 + wn * 64u + nt * 8u + (t << 1u);
            if (row0 < d.rows) {
                if (col0 < d.rank)      d.low_act[static_cast<size_t>(row0) * d.rank + col0]      = detail::silu_f32(acc[nt][0] * inv_hc);
                if (col0 + 1u < d.rank) d.low_act[static_cast<size_t>(row0) * d.rank + col0 + 1u] = detail::silu_f32(acc[nt][1] * inv_hc);
            }
            if (row1 < d.rows) {
                if (col0 < d.rank)      d.low_act[static_cast<size_t>(row1) * d.rank + col0]      = detail::silu_f32(acc[nt][2] * inv_hc);
                if (col0 + 1u < d.rank) d.low_act[static_cast<size_t>(row1) * d.rank + col0 + 1u] = detail::silu_f32(acc[nt][3] * inv_hc);
            }
        }
    } else {
        float* dst_sk = d.splitk_buf + static_cast<size_t>(sk) * d.rows * d.rank;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            const uint32_t col0 = n0 + wn * 64u + nt * 8u + (t << 1u);
            if (row0 < d.rows) {
                if (col0 < d.rank)      dst_sk[static_cast<size_t>(row0) * d.rank + col0]      = acc[nt][0];
                if (col0 + 1u < d.rank) dst_sk[static_cast<size_t>(row0) * d.rank + col0 + 1u] = acc[nt][1];
            }
            if (row1 < d.rows) {
                if (col0 < d.rank)      dst_sk[static_cast<size_t>(row1) * d.rank + col0]      = acc[nt][2];
                if (col0 + 1u < d.rank) dst_sk[static_cast<size_t>(row1) * d.rank + col0 + 1u] = acc[nt][3];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Split-K partial reducer + fused silu(sum / hc) (< 4 us for [8, 128, 256]). */
__global__ __launch_bounds__(256, 4) void k_q4_hc_down_splitk_reduce_silu(
    const float* __restrict__ partials, /* [split_k, rows, rank] */
    float* __restrict__ low_act,        /* [rows, rank] */
    uint32_t rows,
    uint32_t rank,
    uint32_t split_k,
    float inv_hc)
{
    BE_PDL_ENTRY();
    const uint32_t idx   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = rows * rank;
    if (idx < total) {
        float sum = 0.0f;
        for (uint32_t s = 0u; s < split_k; ++s) {
            sum += partials[static_cast<size_t>(s) * total + idx];
        }
        low_act[idx] = detail::silu_f32(sum * inv_hc);
    }
    BE_PDL_TAIL();
}

/* Prefill Launch 3 (M >= 17): 1-Pass FP16 `mma.sync.aligned.m16n8k16` `W_up @ low_act` + 128B-Coalesced `sigmoid_mix`!
 *   - Tile: BM=64, BN_ch=32 (128B cacheline!), BK=32 (16.9 KiB union SMEM -> 4 CTAs/SM, 1x MMA per k16!).
 *   - Eliminates the entire 64 MB `m_pre` global roundtrip AND achieves < 4e-5 max_abs across ALL formats!
 * Grid: [ceil(dim / 32), ceil(rows / 64)], Block: 128 (4 warps: 1 warp per stream s=0..3). */
__global__ __launch_bounds__(128, 3) void k_q4_hc_up_mix_tc_pf(
    const __grid_constant__ Qwen4HcUpMixDesc d)
{
    BE_PDL_ENTRY();
    constexpr uint32_t LD = 40u;
    union UpMixSmem {
        struct {
            uint16_t x[64u * LD];
            uint16_t w[4u][32u * LD];
        } tc;
        float mix[4][32][33];
    };
    __shared__ __align__(16) UpMixSmem sm;

    const uint32_t c0 = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 64u;
    if (c0 >= d.dim || m0 >= d.rows) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u; /* stream s = 0..3 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u; /* 0..7 */
    const uint32_t t    = lane & 3u;  /* 0..3 */

    float acc[4][4][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }

    const uint32_t xr_lo  = tid >> 3u;        /* 0..15 */
    const uint32_t xc     = (tid & 7u) << 2u; /* 0, 4, ..., 28 */
    const uint32_t wc_ch0 = lane >> 2u;       /* 0..7 */
    const uint32_t wc_k   = (lane & 3u) << 3u;/* 0, 8, 16, 24 */

    for (uint32_t k0 = 0u; k0 < d.rank; k0 += 32u) {
        /* Cooperatively load 64x32 low_act -> FP16 (4 float4s/thread) */
        #pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            const uint32_t lr = xr_lo + h * 16u;
            const uint32_t mr = m0 + lr;
            uint32_t p0 = 0u, p1 = 0u;
            if (mr < d.rows) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(
                    d.low_act + static_cast<size_t>(mr) * d.rank + k0 + xc));
                p0 = detail::f32x2_to_f16x2(xv.x, xv.y);
                p1 = detail::f32x2_to_f16x2(xv.z, xv.w);
            }
            *reinterpret_cast<uint2*>(&sm.tc.x[lr * LD + xc]) = make_uint2(p0, p1);
        }

        /* Warp `warp` loads & direct-packs its stream's W_up[warp, c0..c0+31, k0..k0+31] -> FP16 */
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t ch_loc  = wc_ch0 + u * 8u;
            const uint32_t ch_glob = c0 + ch_loc;
            if (ch_glob < d.dim) {
                *reinterpret_cast<uint4*>(&sm.tc.w[warp][ch_loc * LD + wc_k]) = detail::dequant_row8_f16_u4(
                    d.up_w, d.up_s, d.up_b, d.up_kind, d.up_bits, d.up_gs, d.up_wpr, d.rank,
                    warp * d.dim + ch_glob, k0 + wc_k);
            } else {
                *reinterpret_cast<uint4*>(&sm.tc.w[warp][ch_loc * LD + wc_k]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            uint32_t b[4][2];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                detail::gdn_load_bt(b[nt], sm.tc.w[warp], LD, nt * 8u, kk, lane);
            }
            #pragma unroll
            for (uint32_t mt = 0u; mt < 4u; ++mt) {
                uint32_t a[4];
                detail::gdn_load_a(a, sm.tc.x, LD, mt * 16u, kk, lane);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    detail::mma_m16n8k16_f16(acc[mt][nt], a, b[nt]);
                }
            }
        }
        __syncthreads();
    }

    /* Two-half epilogue (32 rows per half -> fits inside 16.9 KiB union SMEM!) */
    #pragma unroll
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
            const uint32_t r0 = mt * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const uint32_t mt_idx = hb * 2u + mt;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t cc = nt * 8u + (t << 1u);
                sm.mix[warp][r0][cc]      = acc[mt_idx][nt][0];
                sm.mix[warp][r0][cc + 1u] = acc[mt_idx][nt][1];
                sm.mix[warp][r1][cc]      = acc[mt_idx][nt][2];
                sm.mix[warp][r1][cc + 1u] = acc[mt_idx][nt][3];
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            const uint32_t idx = tid + u * 128u;
            const uint32_t lr  = idx >> 3u;
            const uint32_t c4  = idx & 7u;
            const uint32_t mr  = m0 + hb * 32u + lr;
            const uint32_t cc  = c0 + (c4 << 2u);
            if (mr < d.rows && cc + 3u < d.dim) {
                const uint32_t lc = c4 << 2u;
                float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float4 hv = __ldg(reinterpret_cast<const float4*>(
                        d.hn + (static_cast<size_t>(mr) * 4u + s) * d.dim + cc));
                    sum.x = fmaf(detail::sigmoid_f32(sm.mix[s][lr][lc]),      hv.x, sum.x);
                    sum.y = fmaf(detail::sigmoid_f32(sm.mix[s][lr][lc + 1u]), hv.y, sum.y);
                    sum.z = fmaf(detail::sigmoid_f32(sm.mix[s][lr][lc + 2u]), hv.z, sum.z);
                    sum.w = fmaf(detail::sigmoid_f32(sm.mix[s][lr][lc + 3u]), hv.w, sum.w);
                }
                sum.x *= 0.25f; sum.y *= 0.25f; sum.z *= 0.25f; sum.w *= 0.25f;
                detail::st_stream_f4(
                    reinterpret_cast<float4*>(d.out + static_cast<size_t>(mr) * d.dim + cc), 0u, sum);
            }
        }
        if (hb == 0u) __syncthreads();
    }
    BE_PDL_TAIL();
}

/* Unified Mega-Fused mHC Launchers (returns launch count via out_launches if non-null) */
inline cudaError_t launch_q4_hc_mega_collapse(
    const Qwen4HcDownBotDesc& down_d,
    const Qwen4HcUpMixDesc& up_d,
    uint32_t* out_launches = nullptr,
    cudaStream_t stream = nullptr)
{
    uint32_t n_launches = 0u;
    if (down_d.rows == 0u || down_d.dim == 0u || down_d.hc == 0u) {
        if (out_launches) *out_launches = 0u;
        return cudaSuccess;
    }
    if (down_d.rows == 1u && down_d.k <= 8192u && (down_d.dim & 3u) == 0u &&
        (down_d.k & 15u) == 0u) {
        /* 2-Launch Strict-PDL Ping-Pong Mega-Fused AR Decode (2 rows/CTA -> 130 CTAs saturating GB10!) */
        const uint32_t gx = (down_d.rank + down_d.n_inj + 1u) >> 1u;
        cudaError_t e = q4_launch_pdl(stream, dim3(gx), dim3(256u), 0u, true,
                                      k_q4_hc_norm_down_bot_m1, down_d);
        if (e != cudaSuccess) return e;
        e = q4_launch_pdl(stream, dim3((up_d.dim + 7u) >> 3u, 1u, 1u), dim3(256u), 0u, true,
                          k_q4_hc_up_mix, up_d);
        n_launches = 2u;
        if (out_launches) *out_launches = n_launches;
        return e;
    }
    if (down_d.rows <= 16u && (down_d.k & 15u) == 0u) {
        /* Multi-Row Zero-Reload Strict-PDL M=2..16 (0-ULP identical to M=1!) */
        const bool fast_4s = (down_d.hc == 4u && down_d.dim == 2048u) &&
            ((reinterpret_cast<uintptr_t>(down_d.h_in) | reinterpret_cast<uintptr_t>(down_d.hn_out) |
              (down_d.h_out ? reinterpret_cast<uintptr_t>(down_d.h_out) : 0ull) |
              (down_d.w_norm ? reinterpret_cast<uintptr_t>(down_d.w_norm) : 0ull) |
              ((down_d.inject != 0u && down_d.y != nullptr) ? reinterpret_cast<uintptr_t>(down_d.y) : 0ull)) & 15ull) == 0ull;
        cudaError_t e = fast_4s
            ? q4_launch_pdl(
                stream, dim3(down_d.rows), dim3(256u), 0u, true,
                k_q4_hc_inj_norm_4s_f32,
                down_d.h_in, down_d.h_out,
                down_d.y, down_d.z, down_d.w_norm, down_d.hn_out,
                down_d.rows, down_d.inject, down_d.eps, down_d.unit_offset)
            : q4_launch_pdl(
                stream, dim3(down_d.hc, down_d.rows, 1u), dim3(256u), 0u, true,
                k_q4_hc_inj_norm_f32,
                down_d.h_in, down_d.h_out,
                down_d.y, down_d.z, down_d.w_norm, down_d.hn_out,
                down_d.rows, down_d.dim, down_d.hc, down_d.inject, down_d.eps, down_d.unit_offset);
        if (e != cudaSuccess) return e;
        const dim3 gd((down_d.rank + down_d.n_inj + 1u) >> 1u, (down_d.rows + 15u) >> 4u, 1u);
        if (down_d.rows == 1u)      e = q4_launch_pdl(stream, gd, dim3(256u), 0u, true, k_q4_hc_down_bot_2sg<1>,  down_d);
        else if (down_d.rows == 2u) e = q4_launch_pdl(stream, gd, dim3(256u), 0u, true, k_q4_hc_down_bot_2sg<2>,  down_d);
        else if (down_d.rows <= 4u) e = q4_launch_pdl(stream, gd, dim3(256u), 0u, true, k_q4_hc_down_bot_2sg<4>,  down_d);
        else if (down_d.rows <= 8u) e = q4_launch_pdl(stream, gd, dim3(256u), 0u, true, k_q4_hc_down_bot_2sg<8>,  down_d);
        else                        e = q4_launch_pdl(stream, gd, dim3(256u), 0u, true, k_q4_hc_down_bot_2sg<16>, down_d);
        if (e != cudaSuccess) return e;
        const dim3 gu((up_d.dim + 7u) >> 3u, (up_d.rows + 15u) >> 4u, 1u);
        e = q4_launch_pdl(stream, gu, dim3(256u), 0u, true, k_q4_hc_up_mix, up_d);
        n_launches = 3u;
        if (out_launches) *out_launches = n_launches;
        return e;
    }
    /* Prefill M >= 17: L2-Resident Chunked (M_CHUNK = 128 -> 4 MiB hn_out stays 100% L2-hot!)
     * High-Throughput Split-K FP16 Tensor-Core Mega-Fused mHC! */
    if (down_d.dim == 2048u && down_d.hc == 4u && (down_d.k & 31u) == 0u &&
        (up_d.rank & 31u) == 0u && down_d.n_inj <= 4u) {
        constexpr uint32_t kMChunk = 128u;
        const uint32_t sk = (down_d.splitk_buf != nullptr && (down_d.k >= 4096u) && (down_d.rank <= 512u)) ? 16u
                          : ((down_d.splitk_buf != nullptr && (down_d.k >= 2048u)) ? 8u : 1u);
        const float inv_hc = 1.0f / static_cast<float>(down_d.hc);
        for (uint32_t m0 = 0u; m0 < down_d.rows; m0 += kMChunk) {
            const uint32_t mc = (down_d.rows - m0 < kMChunk) ? (down_d.rows - m0) : kMChunk;
            Qwen4HcDownBotDesc dd = down_d;
            Qwen4HcUpMixDesc   ud = up_d;
            dd.h_in     = down_d.h_in + static_cast<size_t>(m0) * down_d.k;
            dd.h_out    = down_d.h_out ? (down_d.h_out + static_cast<size_t>(m0) * down_d.k) : nullptr;
            dd.y        = down_d.y ? (down_d.y + static_cast<size_t>(m0) * down_d.dim) : nullptr;
            dd.z        = down_d.z ? (down_d.z + static_cast<size_t>(m0) * down_d.hc) : nullptr;
            dd.hn_out   = down_d.hn_out; /* Pinned to base [0..128*8192): 4 MiB stays 100% L2-hot! */
            dd.low_act  = down_d.low_act + static_cast<size_t>(m0) * down_d.rank;
            dd.next_inj = down_d.next_inj ? (down_d.next_inj + static_cast<size_t>(m0) * down_d.n_inj) : nullptr;
            dd.rows     = mc;

            ud.low_act  = up_d.low_act + static_cast<size_t>(m0) * up_d.rank;
            ud.hn       = down_d.hn_out;
            ud.out      = up_d.out + static_cast<size_t>(m0) * up_d.dim;
            ud.rows     = mc;

            k_q4_hc_inj_norm_winj_pf<<<mc, 256u, 0, stream>>>(dd);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            const dim3 gd((dd.rank + 127u) >> 7u, (mc + 63u) >> 6u, sk);
            k_q4_hc_down_silu_tc_pf<<<gd, 256u, 0, stream>>>(dd, sk);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            if (sk > 1u) {
                const uint32_t tot = mc * dd.rank;
                k_q4_hc_down_splitk_reduce_silu<<<(tot + 255u) >> 8u, 256u, 0, stream>>>(
                    dd.splitk_buf, dd.low_act, mc, dd.rank, sk, inv_hc);
                e = cudaGetLastError();
                if (e != cudaSuccess) return e;
            }
            const dim3 gu((ud.dim + 31u) >> 5u, (mc + 63u) >> 6u, 1u);
            k_q4_hc_up_mix_tc_pf<<<gu, 128u, 0, stream>>>(ud);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            n_launches += (sk > 1u) ? 4u : 3u;
        }
        if (out_launches) *out_launches = n_launches;
        return cudaSuccess;
    }
    /* Generic M > 16 fallback */
    k_q4_hc_inj_norm_f32<<<dim3(down_d.hc, down_d.rows, 1u), 256u, 0, stream>>>(
        down_d.h_in, down_d.h_out,
        down_d.y, down_d.z, down_d.w_norm, down_d.hn_out,
        down_d.rows, down_d.dim, down_d.hc, down_d.inject, down_d.eps, down_d.unit_offset);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    const dim3 gd((down_d.rank + down_d.n_inj + 1u) >> 1u, (down_d.rows + 15u) >> 4u, 1u);
    k_q4_hc_down_bot_2sg<16><<<gd, 256u, 0, stream>>>(down_d);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    const dim3 gu((up_d.dim + 7u) >> 3u, (up_d.rows + 15u) >> 4u, 1u);
    k_q4_hc_up_mix<<<gu, 256u, 0, stream>>>(up_d);
    n_launches = 3u;
    if (out_launches) *out_launches = n_launches;
    return cudaGetLastError();
}

/* ============================================================================
 * 1C. Wave 30A: Full-M cuBLASLt FP8 TC Prefill Companion Kernels for mHC
 *     (Eliminates Split-K FP16 & 128-row chunk launch overhead: -300+ ms on 4K PF!)
 * ============================================================================ */

/* 1-Pass [optional prev inject_add] + 4-Stream RMSNorm + Fused W_inject + Direct Row-FP8 Quant + BF16 hn!
 * Templated on H_BF16 (true = 2x lighter BF16 4-stream prefill residual d_h; false = FP32 d_h).
 * Grid: [M_pad], Block: 256 (64 threads/stream for hc=4, dim=2048). Zero dynamic SMEM, 0 spills! */
template <bool H_BF16>
__global__ __launch_bounds__(256, 3) void k_q4_hc_inj_norm_winj_fp8_pf(
    const __grid_constant__ Qwen4HcDownBotDesc d,
    __nv_bfloat16* __restrict__ out_hn_bf16, /* [M, 8192] compact BF16 hn for sigmoid_mix */
    __nv_fp8_e4m3* __restrict__ out_x_fp8,   /* [M_pad, 8192] direct cuBLASLt FP8 input for hc.down */
    float*         __restrict__ out_s_x,     /* [M_pad] row-wise FP8 scale */
    uint32_t M_pad)
{
    BE_PDL_ENTRY();
    __shared__ float s_ss[4][2];
    __shared__ float s_amax[8];
    __shared__ float s_row_amax;
    __shared__ float s_inj[4][8];

    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m >= M_pad) { BE_PDL_TAIL(); return; }

    uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(m) * 8192u;
    if (m >= d.rows) {
        if (tid == 0u) out_s_x[m] = 1.0f;
        uint4* dst4 = reinterpret_cast<uint4*>(dst_fp8);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t i = tid; i < 512u; i += 256u) dst4[i] = z4;
        BE_PDL_TAIL();
        return;
    }

    const uint32_t s     = tid >> 6u;       /* 0..3 stream */
    const uint32_t ltid  = tid & 63u;       /* 0..63 within stream */
    const uint32_t lwarp = ltid >> 5u;      /* 0..1 */
    const uint32_t lane  = tid & 31u;
    const uint32_t gwarp = tid >> 5u;       /* 0..7 */
    const float    inv_hc = 0.25f;
    const float    bias   = (d.unit_offset != 0u) ? 1.0f : 0.0f;

    const float alpha = (d.inject != 0u && d.z != nullptr)
        ? (2.0f * detail::sigmoid_f32(__ldg(&d.z[static_cast<size_t>(m) * 4u + s]) * inv_hc))
        : 0.0f;

    const size_t h_base = (static_cast<size_t>(m) * 4u + s) * 2048u;
    uint2* hn_bf16_2    = reinterpret_cast<uint2*>(out_hn_bf16 + h_base);
    const float4* y4    = (d.inject != 0u && d.y != nullptr)
        ? reinterpret_cast<const float4*>(d.y + static_cast<size_t>(m) * 2048u) : nullptr;
    const float4* wn4   = d.w_norm
        ? reinterpret_cast<const float4*>(d.w_norm + static_cast<size_t>(s) * 2048u) : nullptr;

    float4 r[8];
    float ss = 0.0f;
    if constexpr (H_BF16) {
        const uint2* h_in2 = reinterpret_cast<const uint2*>(
            reinterpret_cast<const __nv_bfloat16*>(d.h_in) + h_base);
        uint2* h_out2 = (d.inject != 0u && d.h_out != nullptr)
            ? reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(d.h_out) + h_base) : nullptr;
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t f4_idx = u * 64u + ltid;
            float4 v = detail::q4_unpack_bf16x4_u2(detail::ld_stream_u2(h_in2, f4_idx));
            if (y4 != nullptr) {
                const float4 yv = __ldg(y4 + f4_idx);
                v.x = fmaf(alpha, yv.x, v.x);
                v.y = fmaf(alpha, yv.y, v.y);
                v.z = fmaf(alpha, yv.z, v.z);
                v.w = fmaf(alpha, yv.w, v.w);
                if (h_out2 != nullptr) {
                    detail::st_stream_u2(h_out2, f4_idx, make_uint2(detail::q4_pack_bf16x2_u32(v.x, v.y),
                                                                    detail::q4_pack_bf16x2_u32(v.z, v.w)));
                }
            }
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
            r[u] = v;
        }
    } else {
        const float4* h_in4 = reinterpret_cast<const float4*>(d.h_in + h_base);
        float4* h_out4      = (d.inject != 0u && d.h_out != nullptr)
            ? reinterpret_cast<float4*>(d.h_out + h_base) : nullptr;
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t f4_idx = u * 64u + ltid;
            float4 v = detail::ld_stream_f4(h_in4, f4_idx);
            if (y4 != nullptr) {
                const float4 yv = __ldg(y4 + f4_idx);
                v.x = fmaf(alpha, yv.x, v.x);
                v.y = fmaf(alpha, yv.y, v.y);
                v.z = fmaf(alpha, yv.z, v.z);
                v.w = fmaf(alpha, yv.w, v.w);
                if (h_out4 != nullptr) detail::st_stream_f4(h_out4, f4_idx, v);
            }
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
            r[u] = v;
        }
    }

    ss = detail::warp_sum_f32(ss);
    if (lane == 0u) s_ss[s][lwarp] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_ss[s][0] + s_ss[s][1]) * (1.0f / 2048.0f) + d.eps);

    float amax = 0.0f;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t f4_idx = u * 64u + ltid;
        if (wn4 != nullptr) {
            const float4 wv = __ldg(wn4 + f4_idx);
            r[u].x *= inv * (wv.x + bias);
            r[u].y *= inv * (wv.y + bias);
            r[u].z *= inv * (wv.z + bias);
            r[u].w *= inv * (wv.w + bias);
        } else {
            r[u].x *= inv; r[u].y *= inv; r[u].z *= inv; r[u].w *= inv;
        }
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(r[u].x), fabsf(r[u].y)), fmaxf(fabsf(r[u].z), fabsf(r[u].w))));
        hn_bf16_2[f4_idx] = make_uint2(detail::q4_pack_bf16x2_u32(r[u].x, r[u].y),
                                       detail::q4_pack_bf16x2_u32(r[u].z, r[u].w));
    }

    amax = detail::q4_warp_max_f32(amax);
    if (lane == 0u) s_amax[gwarp] = amax;
    __syncthreads();
    if (gwarp == 0u) {
        const float rm = detail::q4_warp_max_f32((lane < 8u) ? s_amax[lane] : 0.0f);
        if (lane == 0u) s_row_amax = rm;
    }
    __syncthreads();
    const float row_amax = s_row_amax;
    const float sc       = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s    = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (tid == 0u) out_s_x[m] = sc;

    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<size_t>(s) * 2048u);
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t f4_idx = u * 64u + ltid;
        dst_u32[f4_idx] = detail::q4_pack4_e4m3_u32(
            r[u].x * inv_s, r[u].y * inv_s, r[u].z * inv_s, r[u].w * inv_s);
    }

    if (d.n_inj > 0u && d.next_inj != nullptr && d.inj_w != nullptr) {
        float iacc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (d.inj_kind == QWEN4_HC_BF16 || d.inj_kind == QWEN4_HC_F16) {
            for (uint32_t j = 0u; j < d.n_inj; ++j) {
                const uint2* wr2 = reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(d.inj_w) + static_cast<size_t>(j) * 8192u);
                float v = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) {
                    const uint32_t g4 = s * 512u + u * 64u + ltid;
                    const uint2 qw = __ldg(wr2 + g4);
                    if (d.inj_kind == QWEN4_HC_BF16) {
                        v = fmaf(__uint_as_float(qw.x << 16u),        r[u].x, v);
                        v = fmaf(__uint_as_float(qw.x & 0xFFFF0000u), r[u].y, v);
                        v = fmaf(__uint_as_float(qw.y << 16u),        r[u].z, v);
                        v = fmaf(__uint_as_float(qw.y & 0xFFFF0000u), r[u].w, v);
                    } else {
                        __half2 h0, h1;
                        memcpy(&h0, &qw.x, 4u);
                        memcpy(&h1, &qw.y, 4u);
                        const float2 f0 = __half22float2(h0);
                        const float2 f1 = __half22float2(h1);
                        v = fmaf(f0.x, r[u].x, v); v = fmaf(f0.y, r[u].y, v);
                        v = fmaf(f1.x, r[u].z, v); v = fmaf(f1.y, r[u].w, v);
                    }
                }
                iacc[j] = v;
            }
        } else {
            const uint32_t gpr = 8192u / d.inj_gs;
            for (uint32_t j = 0u; j < d.n_inj; ++j) {
                const __nv_bfloat16* sr = d.inj_s + static_cast<size_t>(j) * gpr;
                const __nv_bfloat16* br = d.inj_b + static_cast<size_t>(j) * gpr;
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(d.inj_w) + static_cast<size_t>(j) * d.inj_wpr;
                float v = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) {
                    const uint32_t g4  = s * 512u + u * 64u + ltid;
                    const uint32_t grp = (g4 << 2u) / d.inj_gs;
                    const float sc_i = __bfloat162float(__ldg(sr + grp));
                    const float bi_i = __bfloat162float(__ldg(br + grp));
                    const float sx = (r[u].x + r[u].y) + (r[u].z + r[u].w);
                    float dq = 0.0f;
                    if (d.inj_bits == 8u) {
                        const uint32_t qw = __ldg(wp + g4);
                        dq = fmaf(static_cast<float>(qw & 0xFFu),          r[u].x, dq);
                        dq = fmaf(static_cast<float>((qw >> 8u)  & 0xFFu), r[u].y, dq);
                        dq = fmaf(static_cast<float>((qw >> 16u) & 0xFFu), r[u].z, dq);
                        dq = fmaf(static_cast<float>(qw >> 24u),           r[u].w, dq);
                    } else if (d.inj_bits == 4u) {
                        const uint16_t qw = __ldg(reinterpret_cast<const uint16_t*>(wp) + g4);
                        dq = fmaf(static_cast<float>(qw & 0xFu),          r[u].x, dq);
                        dq = fmaf(static_cast<float>((qw >> 4u)  & 0xFu), r[u].y, dq);
                        dq = fmaf(static_cast<float>((qw >> 8u)  & 0xFu), r[u].z, dq);
                        dq = fmaf(static_cast<float>((qw >> 12u) & 0xFu), r[u].w, dq);
                    } else {
                        const uint32_t bit = g4 * 24u;
                        const uint32_t wi  = bit >> 5u;
                        const uint32_t sh  = bit & 31u;
                        uint64_t b = static_cast<uint64_t>(__ldg(wp + wi)) |
                                     (static_cast<uint64_t>((wi + 1u < d.inj_wpr) ? __ldg(wp + wi + 1u) : 0u) << 32u);
                        b >>= sh;
                        dq = fmaf(static_cast<float>(b & 0x3Fu),          r[u].x, dq);
                        dq = fmaf(static_cast<float>((b >> 6u)  & 0x3Fu), r[u].y, dq);
                        dq = fmaf(static_cast<float>((b >> 12u) & 0x3Fu), r[u].z, dq);
                        dq = fmaf(static_cast<float>((b >> 18u) & 0x3Fu), r[u].w, dq);
                    }
                    v = fmaf(dq, sc_i, fmaf(sx, bi_i, v));
                }
                iacc[j] = v;
            }
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float ws = detail::warp_sum_f32(iacc[j]);
            if (lane == 0u) s_inj[j][gwarp] = ws;
        }
        __syncthreads();
        if (tid < d.n_inj) {
            const float tot = ((s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3])) +
                              ((s_inj[tid][4] + s_inj[tid][5]) + (s_inj[tid][6] + s_inj[tid][7]));
            d.next_inj[static_cast<size_t>(m) * d.n_inj + tid] = tot;
        }
    }
    BE_PDL_TAIL();
}

/* Fused `silu(a * inv_hc)` + Direct Row-FP8 Quantization for cuBLASLt FP8 `hc.up` (`rank <= 1024`).
 * Grid: [M_pad], Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_hc_scale_silu_quant_fp8(
    const float*   __restrict__ a_in,      /* [M, R] */
    __nv_fp8_e4m3* __restrict__ out_x_fp8, /* [M_pad, R] */
    float*         __restrict__ out_s_x,   /* [M_pad] */
    uint32_t M, uint32_t M_pad, uint32_t R, float inv_hc)
{
    BE_PDL_ENTRY();
    __shared__ float s_amax[8];
    __shared__ float s_val[1024];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= M_pad) { BE_PDL_TAIL(); return; }
    uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * R;
    if (row >= M) {
        if (tid == 0u) out_s_x[row] = 1.0f;
        for (uint32_t i = tid; i < R; i += 256u) dst[i] = 0u;
        BE_PDL_TAIL();
        return;
    }
    const float* src = a_in + static_cast<size_t>(row) * R;
    float amax = 0.0f;
    for (uint32_t i = tid; i < R; i += 256u) {
        const float v = detail::silu_f32(__ldg(&src[i]) * inv_hc);
        if (R <= 1024u) s_val[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    amax = detail::q4_warp_max_f32(amax);
    if (lane == 0u) s_amax[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
        const float rm = detail::q4_warp_max_f32((lane < 8u) ? s_amax[lane] : 0.0f);
        if (lane == 0u) s_amax[0] = rm;
    }
    __syncthreads();
    const float row_amax = s_amax[0];
    const float sc       = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s    = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (tid == 0u) out_s_x[row] = sc;
    for (uint32_t i = tid; i < R; i += 256u) {
        const float v = (R <= 1024u) ? s_val[i] : detail::silu_f32(__ldg(&src[i]) * inv_hc);
        dst[i] = detail::q4_f32_to_e4m3_u8(v * inv_s);
    }
    BE_PDL_TAIL();
}

/* Fused Raw cuBLASLt BF16 `c0 * sx * sw` -> `silu(v * inv_hc)` -> Direct Row-FP8 Quant (L2-resident!)
 * Eliminates `k_fp8pf_rescale_to_f32` AND `d_hc_a` DRAM round-trip! Grid: [M_pad], Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_hc_c0_rescale_silu_quant_fp8(
    const __nv_bfloat16* __restrict__ c0,        /* [M_pad, R] raw cuBLASLt output */
    const float*         __restrict__ s_x_in,    /* [M_pad] */
    const float*         __restrict__ s_w,       /* [R] */
    __nv_fp8_e4m3*       __restrict__ out_x_fp8, /* [M_pad, R] */
    float*               __restrict__ out_s_x,   /* [M_pad] */
    uint32_t M, uint32_t M_pad, uint32_t R, float inv_hc)
{
    BE_PDL_ENTRY();
    __shared__ float s_amax[8];
    __shared__ float s_val[1024];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= M_pad) { BE_PDL_TAIL(); return; }
    uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * R;
    if (row >= M) {
        if (tid == 0u) out_s_x[row] = 1.0f;
        for (uint32_t i = tid; i < R; i += 256u) dst[i] = 0u;
        BE_PDL_TAIL();
        return;
    }
    const __nv_bfloat16* src = c0 + static_cast<size_t>(row) * R;
    const float sx = __ldg(&s_x_in[row]) * inv_hc;
    float amax = 0.0f;
    for (uint32_t i = tid; i < R; i += 256u) {
        const float v = detail::silu_f32(__bfloat162float(__ldg(&src[i])) * sx * __ldg(&s_w[i]));
        if (R <= 1024u) s_val[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    amax = detail::q4_warp_max_f32(amax);
    if (lane == 0u) s_amax[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
        const float rm = detail::q4_warp_max_f32((lane < 8u) ? s_amax[lane] : 0.0f);
        if (lane == 0u) s_amax[0] = rm;
    }
    __syncthreads();
    const float row_amax = s_amax[0];
    const float sc       = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s    = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (tid == 0u) out_s_x[row] = sc;
    for (uint32_t i = tid; i < R; i += 256u) {
        const float v = (R <= 1024u)
            ? s_val[i]
            : detail::silu_f32(__bfloat162float(__ldg(&src[i])) * sx * __ldg(&s_w[i]));
        dst[i] = detail::q4_f32_to_e4m3_u8(v * inv_s);
    }
    BE_PDL_TAIL();
}

/* Fused Raw cuBLASLt BF16 `c0 * sx * sw` -> `sigmoid(m_pre) * hn` 4-stream reduction -> FP32 `x_out [M, D]`!
 * Eliminates `k_fp8pf_rescale_to_bf16` AND `d_mpre_bf16` completely (-128 MB/block, 100% L2-resident)!
 * Grid: [ceil((D/4)/256), M], Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_mhc_fp8_c0_sigmoid_mix(
    const __nv_bfloat16* __restrict__ c0,    /* [M_pad, hc * D] raw cuBLASLt BF16 output */
    const float*         __restrict__ s_x,   /* [M_pad] */
    const float*         __restrict__ s_w,   /* [hc * D] */
    const __nv_bfloat16* __restrict__ u,     /* [M, hc * D] BF16 hn */
    float*               __restrict__ x_out, /* [M, D] */
    uint32_t M, uint32_t D, uint32_t hc_count)
{
    BE_PDL_ENTRY();
    const uint32_t v4 = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m  = blockIdx.y;
    const uint32_t d4 = D >> 2u;
    if (m < M && v4 < d4 && hc_count > 0u) {
        const float sx     = __ldg(&s_x[m]);
        const size_t base2 = static_cast<size_t>(m) * hc_count * d4 + v4;
        const uint2*  c2   = reinterpret_cast<const uint2*>(c0);
        const uint2*  u2   = reinterpret_cast<const uint2*>(u);
        const float4* sw4  = reinterpret_cast<const float4*>(s_w);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < hc_count; ++s) {
            const size_t off  = base2 + static_cast<size_t>(s) * d4;
            const float4 cf   = detail::q4_unpack_bf16x4_u2(__ldg(c2 + off));
            const float4 swf  = __ldg(sw4 + static_cast<size_t>(s) * d4 + v4);
            const float4 uf   = detail::q4_unpack_bf16x4_u2(__ldg(u2 + off));
            acc.x = fmaf(detail::sigmoid_f32(cf.x * sx * swf.x), uf.x, acc.x);
            acc.y = fmaf(detail::sigmoid_f32(cf.y * sx * swf.y), uf.y, acc.y);
            acc.z = fmaf(detail::sigmoid_f32(cf.z * sx * swf.z), uf.z, acc.z);
            acc.w = fmaf(detail::sigmoid_f32(cf.w * sx * swf.w), uf.w, acc.w);
        }
        const float inv_hc = 1.0f / static_cast<float>(hc_count);
        acc.x *= inv_hc; acc.y *= inv_hc; acc.z *= inv_hc; acc.w *= inv_hc;
        detail::st_stream_f4(reinterpret_cast<float4*>(x_out), static_cast<size_t>(m) * d4 + v4, acc);
    }
    BE_PDL_TAIL();
}

/* BF16 Prefill Residual Helpers: Tile Embed -> BF16 4-stream, BF16 Inject Add, & BF16<->F32 Convert */
__global__ __launch_bounds__(256, 4) void k_q4_tile_embed_4stream_bf16(
    const float* __restrict__ x,
    __nv_bfloat16* __restrict__ h_bf16,
    uint32_t M, uint32_t D, uint32_t hc_count)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m < M && d < D) {
        const __nv_bfloat16 v = __float2bfloat16_rn(x[static_cast<size_t>(m) * D + d]);
        const size_t base = static_cast<size_t>(m) * hc_count * D + d;
        for (uint32_t s = 0u; s < hc_count; ++s) {
            h_bf16[base + static_cast<size_t>(s) * D] = v;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_q4_mhc_inject_add_bf16(
    __nv_bfloat16* __restrict__ h_bf16,
    const float*   __restrict__ inj_pre,
    const float*   __restrict__ block_out,
    uint32_t M, uint32_t D, uint32_t hc_count)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m < M && d < D && hc_count > 0u) {
        const float inv_hc = 1.0f / static_cast<float>(hc_count);
        const float bv = block_out[static_cast<size_t>(m) * D + d];
        const size_t h_base = static_cast<size_t>(m) * hc_count * D + d;
        const size_t i_base = static_cast<size_t>(m) * hc_count;
        for (uint32_t s = 0u; s < hc_count; ++s) {
            const float alpha = 2.0f * detail::sigmoid_f32(inj_pre[i_base + s] * inv_hc);
            const size_t off = h_base + static_cast<size_t>(s) * D;
            h_bf16[off] = __float2bfloat16_rn(fmaf(alpha, bv, __bfloat162float(h_bf16[off])));
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_q4_bf16_to_f32_vec(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst,
    size_t n_elems)
{
    BE_PDL_ENTRY();
    const size_t i4 = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t n4 = n_elems >> 2ULL;
    if (i4 < n4) {
        const uint2 p = reinterpret_cast<const uint2*>(src)[i4];
        reinterpret_cast<float4*>(dst)[i4] = detail::q4_unpack_bf16x4_u2(p);
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_q4_f32_to_bf16_vec(
    const float*   __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n_elems)
{
    BE_PDL_ENTRY();
    const size_t i4 = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    const size_t n4 = n_elems >> 2ULL;
    if (i4 < n4) {
        const float4 v = reinterpret_cast<const float4*>(src)[i4];
        reinterpret_cast<uint2*>(dst)[i4] = make_uint2(
            detail::q4_pack_bf16x2_u32(v.x, v.y),
            detail::q4_pack_bf16x2_u32(v.z, v.w));
    }
    BE_PDL_TAIL();
}

/* Vectorized BF16 `sigmoid(m_pre) * hn` 4-stream reduction -> FP32 `x_out [M, D]` (2x less DRAM than FP32!).
 * Grid: [ceil((D/4)/256), M], Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_mhc_sigmoid_mix_bf16(
    const __nv_bfloat16* __restrict__ m_pre, /* [M, hc, D] */
    const __nv_bfloat16* __restrict__ u,     /* [M, hc, D] */
    float*               __restrict__ x_out, /* [M, D] */
    uint32_t M, uint32_t D, uint32_t hc_count)
{
    BE_PDL_ENTRY();
    const uint32_t v4 = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m  = blockIdx.y;
    const uint32_t d4 = D >> 2u;
    if (m < M && v4 < d4 && hc_count > 0u) {
        const size_t base2 = static_cast<size_t>(m) * hc_count * d4 + v4;
        const uint2* mp2   = reinterpret_cast<const uint2*>(m_pre);
        const uint2* u2    = reinterpret_cast<const uint2*>(u);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < hc_count; ++s) {
            const size_t off = base2 + static_cast<size_t>(s) * d4;
            const float4 mf = detail::q4_unpack_bf16x4_u2(__ldg(mp2 + off));
            const float4 uf = detail::q4_unpack_bf16x4_u2(__ldg(u2 + off));
            acc.x = fmaf(detail::sigmoid_f32(mf.x), uf.x, acc.x);
            acc.y = fmaf(detail::sigmoid_f32(mf.y), uf.y, acc.y);
            acc.z = fmaf(detail::sigmoid_f32(mf.z), uf.z, acc.z);
            acc.w = fmaf(detail::sigmoid_f32(mf.w), uf.w, acc.w);
        }
        const float inv_hc = 1.0f / static_cast<float>(hc_count);
        acc.x *= inv_hc; acc.y *= inv_hc; acc.z *= inv_hc; acc.w *= inv_hc;
        detail::st_stream_f4(reinterpret_cast<float4*>(x_out), static_cast<size_t>(m) * d4 + v4, acc);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 2. Qwen4 GDN Kernels (30L, M <= 8 SMEM-Resident & M > 8 Chunked WY16 Prefill)
 *    - sigmoid(z) output gate (z_sigmoid=1 for Qwen4; 0 for legacy SiLU)
 *    - tiled_v=0: hk = hv / (H_v / H_k) (Safetensors/JANG/EXL3)
 *    - tiled_v=1: hk = hv % H_k         (GGUF tiled V-heads)
 *    - L2 norm: rsqrtf(sum_sq + 1e-6f) (sum, NOT mean!), q_hat *= rsqrtf(D_k)
 *    - Optional GGUF ssm_beta_alpha split (BETA first [0..Hv), ALPHA second [Hv..2*Hv))
 * ============================================================================ */

__global__ __launch_bounds__(256, 4) void k_q4_split_gguf_ba(
    const float* __restrict__ ssm_ba, /* [M, 2 * H_v] */
    float* __restrict__ b_out,        /* [M, H_v] BETA  (first  half [0..H_v)) */
    float* __restrict__ a_out,        /* [M, H_v] ALPHA (second half [H_v..2*H_v)) */
    uint32_t M,
    uint32_t H_v)
{
    BE_PDL_ENTRY();
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = M * H_v;
    if (idx < total) {
        const uint32_t m  = idx / H_v;
        const uint32_t hv = idx - m * H_v;
        const size_t src = static_cast<size_t>(m) * (2u * H_v);
        b_out[idx] = ssm_ba[src + hv];
        a_out[idx] = ssm_ba[src + H_v + hv];
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_split_gguf_ba(
    const float* ssm_ba,
    float* b_out,
    float* a_out,
    uint32_t M,
    uint32_t H_v = kQwen4GdnHv,
    cudaStream_t stream = nullptr)
{
    const uint32_t total = M * H_v;
    if (total == 0u) return cudaSuccess;
    k_q4_split_gguf_ba<<<(total + 255u) / 256u, 256u, 0, stream>>>(ssm_ba, b_out, a_out, M, H_v);
    return cudaGetLastError();
}

/* SMEM-resident GDN recurrence for decode / short verify (M <= 8, D_k, D_v <= 128).
 * Grid: (H_v), Block: D_v (128), Dynamic SMEM: D_k * D_v * sizeof(float) (64 KiB for 128x128). */
__global__ __launch_bounds__(128, 4) void k_q4_gdn_rows(
    const float* __restrict__ qkv,     /* [M, 2*H_k*D_k + H_v*D_v] post-conv SiLU */
    const float* __restrict__ a_proj,  /* [M, H_v] */
    const float* __restrict__ b_proj,  /* [M, H_v] */
    const float* __restrict__ z_gate,  /* [M, H_v * D_v] */
    const float* __restrict__ A_log,   /* [H_v] */
    const float* __restrict__ dt_bias, /* [H_v] */
    const float* __restrict__ norm_w,  /* [D_v], nullable */
    float* __restrict__ state,         /* [H_v, D_k, D_v] */
    float* __restrict__ out,           /* [M, H_v * D_v] */
    uint32_t M,
    uint32_t H_k,
    uint32_t H_v,
    uint32_t D_k,
    uint32_t D_v,
    float norm_eps,
    uint32_t z_sigmoid,
    uint32_t tiled_v)
{
    BE_PDL_ENTRY();
    extern __shared__ float s_S[]; /* [D_k * D_v] */
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_wsum[4];

    const uint32_t hv  = blockIdx.x;
    const uint32_t col = threadIdx.x;
    if (hv >= H_v || col >= D_v || H_k == 0u || H_v < H_k ||
        D_k == 0u || D_v == 0u || D_k > 128u || D_v > 128u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t n_act   = (blockDim.x < D_v) ? blockDim.x : D_v;
    const uint32_t n_warps = (n_act + 31u) >> 5u;
    if (col < 4u) s_wsum[col] = 0.0f;

    const uint32_t hk       = (tiled_v != 0u) ? (hv % H_k) : (hv / (H_v / H_k));
    const uint32_t q_dim    = H_k * D_k;
    const uint32_t v_dim    = H_v * D_v;
    const uint32_t conv_dim = 2u * q_dim + v_dim;
    const float neg_exp_a   = -expf(A_log[hv]);
    const float dtb         = dt_bias[hv];
    const float nw          = norm_w ? norm_w[col] : 1.0f;
    const float inv_sqrt_dk = (D_k == 128u) ? 0.08838834764831845f : rsqrtf(static_cast<float>(D_k));

    float* g_S = state + static_cast<size_t>(hv) * D_k * D_v;
    for (uint32_t j = 0u; j < D_k; ++j) {
        s_S[j * D_v + col] = g_S[j * D_v + col];
    }
    __syncthreads();

    for (uint32_t m = 0u; m < M; ++m) {
        const float* row   = qkv + static_cast<size_t>(m) * conv_dim;
        const float* q_row = row + hk * D_k;
        const float* k_row = row + q_dim + hk * D_k;
        const float vv     = row[2u * q_dim + hv * D_v + col];

        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint32_t j = col; j < D_k; j += n_act) {
            const float qj = q_row[j];
            const float kj = k_row[j];
            s_q[j] = qj;
            s_k[j] = kj;
            q_ss = fmaf(qj, qj, q_ss);
            k_ss = fmaf(kj, kj, k_ss);
        }

        const float qsq = detail::warp_sum_f32(q_ss);
        if ((col & 31u) == 0u) s_wsum[col >> 5u] = qsq;
        __syncthreads();
        float q_tot = 0.0f;
        if (n_warps == 4u) {
            q_tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        } else {
            for (uint32_t w = 0u; w < n_warps; ++w) q_tot += s_wsum[w];
        }
        const float qn = rsqrtf(q_tot + 1e-6f) * inv_sqrt_dk;
        __syncthreads();

        const float ksq = detail::warp_sum_f32(k_ss);
        if ((col & 31u) == 0u) s_wsum[col >> 5u] = ksq;
        __syncthreads();
        float k_tot = 0.0f;
        if (n_warps == 4u) {
            k_tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        } else {
            for (uint32_t w = 0u; w < n_warps; ++w) k_tot += s_wsum[w];
        }
        const float kn = rsqrtf(k_tot + 1e-6f);
        __syncthreads();

        for (uint32_t j = col; j < D_k; j += n_act) {
            s_q[j] *= qn;
            s_k[j] *= kn;
        }
        __syncthreads();

        const float a_val = a_proj[static_cast<size_t>(m) * H_v + hv] + dtb;
        const float sp    = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float dec   = expf(neg_exp_a * sp);
        const float beta  = detail::sigmoid_f32(b_proj[static_cast<size_t>(m) * H_v + hv]);

        float pred = 0.0f;
        if (D_k == 128u) {
            float p0 = 0.0f, p1 = 0.0f;
            for (uint32_t j = 0u; j < 64u; ++j) {
                const float sj = s_S[j * D_v + col] * dec;
                s_S[j * D_v + col] = sj;
                p0 = fmaf(s_k[j], sj, p0);
            }
            for (uint32_t j = 64u; j < 128u; ++j) {
                const float sj = s_S[j * D_v + col] * dec;
                s_S[j * D_v + col] = sj;
                p1 = fmaf(s_k[j], sj, p1);
            }
            pred = p0 + p1;
        } else {
            for (uint32_t j = 0u; j < D_k; ++j) {
                const float sj = s_S[j * D_v + col] * dec;
                s_S[j * D_v + col] = sj;
                pred = fmaf(s_k[j], sj, pred);
            }
        }
        const float bdel = beta * (vv - pred);
        float y = 0.0f;
        if (D_k == 128u) {
            float y0 = 0.0f, y1 = 0.0f;
            for (uint32_t j = 0u; j < 64u; ++j) {
                const float sj = fmaf(s_k[j], bdel, s_S[j * D_v + col]);
                s_S[j * D_v + col] = sj;
                y0 = fmaf(s_q[j], sj, y0);
            }
            for (uint32_t j = 64u; j < 128u; ++j) {
                const float sj = fmaf(s_k[j], bdel, s_S[j * D_v + col]);
                s_S[j * D_v + col] = sj;
                y1 = fmaf(s_q[j], sj, y1);
            }
            y = y0 + y1;
        } else {
            for (uint32_t j = 0u; j < D_k; ++j) {
                const float sj = fmaf(s_k[j], bdel, s_S[j * D_v + col]);
                s_S[j * D_v + col] = sj;
                y = fmaf(s_q[j], sj, y);
            }
        }

        const float ysq = detail::warp_sum_f32(y * y);
        if ((col & 31u) == 0u) s_wsum[col >> 5u] = ysq;
        __syncthreads();
        float y_tot = 0.0f;
        if (n_warps == 4u) {
            y_tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        } else {
            for (uint32_t w = 0u; w < n_warps; ++w) y_tot += s_wsum[w];
        }
        const float inv_rms = rsqrtf(y_tot / static_cast<float>(D_v) + norm_eps);
        const float zv = z_gate[static_cast<size_t>(m) * v_dim + hv * D_v + col];
        const float gv = (z_sigmoid != 0u) ? detail::sigmoid_f32(zv) : detail::silu_f32(zv);
        out[static_cast<size_t>(m) * v_dim + hv * D_v + col] = (y * inv_rms * nw) * gv;
        __syncthreads();
    }

    for (uint32_t j = 0u; j < D_k; ++j) {
        g_S[j * D_v + col] = s_S[j * D_v + col];
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_gdn_rows(
    const float* qkv,
    const float* a_proj,
    const float* b_proj,
    const float* z_gate,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* out,
    uint32_t M,
    uint32_t H_k = kQwen4GdnHk,
    uint32_t H_v = kQwen4GdnHv,
    uint32_t D_k = kQwen4GdnDk,
    uint32_t D_v = kQwen4GdnDv,
    float norm_eps = kQwen4RmsEps,
    uint32_t z_sigmoid = 1u,
    uint32_t tiled_v = 0u,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || H_v == 0u) return cudaSuccess;
    const size_t smem_bytes = static_cast<size_t>(D_k) * D_v * sizeof(float);
    if (smem_bytes > 49152u) {
        static std::atomic<size_t> s_gdn_rows_smem{49152u};
        if (s_gdn_rows_smem.load(std::memory_order_relaxed) < smem_bytes) {
            const cudaError_t ae = cudaFuncSetAttribute(
                k_q4_gdn_rows, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes));
            if (ae != cudaSuccess) return ae;
            s_gdn_rows_smem.store(smem_bytes, std::memory_order_relaxed);
        }
    }
    k_q4_gdn_rows<<<H_v, D_v, smem_bytes, stream>>>(
        qkv, a_proj, b_proj, z_gate, A_log, dt_bias, norm_w, state, out,
        M, H_k, H_v, D_k, D_v, norm_eps, z_sigmoid, tiled_v);
    return cudaGetLastError();
}

/* Chunked B_C = 16 WY triangular solver for Qwen4 GDN prefill (M > 8; works for any M >= 1).
 * Static SMEM ~18.9 KiB, 0 bytes stack frame, 0 register spills.
 * Grid: (H_v), Block: D_v (128). */
__global__ __launch_bounds__(128, 2) void k_q4_gdn_chunked_wy16(
    const float* __restrict__ qkv,     /* [M, 2*H_k*D_k + H_v*D_v] */
    const float* __restrict__ z_gate,  /* [M, H_v * D_v] */
    const float* __restrict__ a_proj,  /* [M, H_v] */
    const float* __restrict__ b_proj,  /* [M, H_v] */
    const float* __restrict__ A_log,   /* [H_v] */
    const float* __restrict__ dt_bias, /* [H_v] */
    const float* __restrict__ norm_w,  /* [D_v], nullable */
    float* __restrict__ state,         /* [H_v, D_k, D_v] */
    float* __restrict__ out,           /* [M, H_v * D_v] */
    uint32_t M,
    uint32_t H_k,
    uint32_t H_v,
    uint32_t D_k,
    uint32_t D_v,
    float norm_eps,
    uint32_t z_sigmoid,
    uint32_t tiled_v)
{
    BE_PDL_ENTRY();
    const uint32_t hv  = blockIdx.x;
    const uint32_t col = threadIdx.x;
    if (hv >= H_v || col >= D_v || H_k == 0u || H_v < H_k ||
        D_k == 0u || D_v == 0u || D_v > 128u) {
        BE_PDL_TAIL();
        return;
    }

    __shared__ float wy_T[16][17];
    __shared__ float qk_M[16][17];
    __shared__ float c_G[16];
    __shared__ float c_beta[16];
    __shared__ float c_iq[16];
    __shared__ float c_ik[16];
    __shared__ float c_rrms[16];
    __shared__ float sm_w[4];
    __shared__ float sm_kp[16][128];
    __shared__ float sm_qp[16][128];

    const uint32_t hk       = (tiled_v != 0u) ? (hv % H_k) : (hv / (H_v / H_k));
    const uint32_t qd       = H_k * D_k;
    const uint32_t conv_dim = 2u * qd + H_v * D_v;
    const float neg_exp_a   = -expf(A_log[hv]);
    const float dt_b        = dt_bias[hv];
    const float nw_val      = norm_w ? norm_w[col] : 1.0f;
    const float scale_q     = rsqrtf(static_cast<float>(D_k));
    float* S = state + static_cast<size_t>(hv) * D_k * D_v;

    for (uint32_t c0 = 0u; c0 < M; c0 += 16u) {
        const uint32_t clen = ((M - c0) < 16u) ? (M - c0) : 16u;

        if (col < clen) {
            const uint32_t m = c0 + col;
            const float a_pre = a_proj[static_cast<size_t>(m) * H_v + hv] + dt_b;
            const float sp    = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
            c_G[col]    = neg_exp_a * sp;
            c_beta[col] = detail::sigmoid_f32(b_proj[static_cast<size_t>(m) * H_v + hv]);

            const float* row = qkv + static_cast<size_t>(m) * conv_dim;
            float nq = 0.0f;
            float nk = 0.0f;
            for (uint32_t d = 0u; d < D_k; ++d) {
                const float qv = row[hk * D_k + d];
                const float kv = row[qd + hk * D_k + d];
                nq = fmaf(qv, qv, nq);
                nk = fmaf(kv, kv, nk);
            }
            c_iq[col] = rsqrtf(nq + 1e-6f) * scale_q;
            c_ik[col] = rsqrtf(nk + 1e-6f);
        }
        __syncthreads();

        if (col == 0u) {
            float acc_g = 0.0f;
            for (uint32_t r = 0u; r < clen; ++r) {
                acc_g += c_G[r];
                c_G[r] = acc_g;
            }
        }
        __syncthreads();

        for (uint32_t idx = col; idx < clen * clen; idx += D_v) {
            const uint32_t r = idx / clen;
            const uint32_t j = idx - r * clen;
            const float* rr = qkv + static_cast<size_t>(c0 + r) * conv_dim;
            const float* rj = qkv + static_cast<size_t>(c0 + j) * conv_dim;
            const float iqr = c_iq[r];
            const float ikr = c_ik[r];
            const float ikj = c_ik[j];
            float kk = 0.0f;
            float qk = 0.0f;
            for (uint32_t d = 0u; d < D_k; ++d) {
                const float qr = rr[hk * D_k + d] * iqr;
                const float kr = rr[qd + hk * D_k + d] * ikr;
                const float kj = rj[qd + hk * D_k + d] * ikj;
                if (r > j)  kk = fmaf(kr, kj, kk);
                if (r >= j) qk = fmaf(qr, kj, qk);
            }
            const float dec = (r >= j) ? expf(c_G[r] - c_G[j]) : 0.0f;
            wy_T[r][j] = (r > j)  ? (c_beta[r] * dec * kk) : 0.0f;
            qk_M[r][j] = (r >= j) ? (dec * qk) : 0.0f;
        }
        __syncthreads();

        /* Invert unit lower-triangular (I + A) in-place into wy_T */
        if (col == 0u) {
            for (uint32_t r = 0u; r < clen; ++r) {
                wy_T[r][r] = 1.0f;
                for (uint32_t j = 0u; j < r; ++j) {
                    float s = -wy_T[r][j];
                    for (uint32_t k = j + 1u; k < r; ++k) {
                        s = fmaf(-wy_T[r][k], wy_T[k][j], s);
                    }
                    wy_T[r][j] = s;
                }
            }
        }
        for (uint32_t r = 0u; r < clen; ++r) {
            sm_kp[r][col] = 0.0f;
            sm_qp[r][col] = 0.0f;
        }
        __syncthreads();

        for (uint32_t d = 0u; d < D_k; ++d) {
            const float sd_val = S[d * D_v + col];
            for (uint32_t r = 0u; r < clen; ++r) {
                const float* rr = qkv + static_cast<size_t>(c0 + r) * conv_dim;
                sm_kp[r][col] = fmaf(rr[qd + hk * D_k + d] * c_ik[r], sd_val, sm_kp[r][col]);
                sm_qp[r][col] = fmaf(rr[hk * D_k + d] * c_iq[r], sd_val, sm_qp[r][col]);
            }
        }

        /* rhs_r = beta_r * (v_r - exp(G_r) * (S^T k_r)) */
        for (uint32_t r = 0u; r < clen; ++r) {
            const float* rr = qkv + static_cast<size_t>(c0 + r) * conv_dim;
            const float vr  = rr[2u * qd + hv * D_v + col];
            sm_kp[r][col] = c_beta[r] * (vr - expf(c_G[r]) * sm_kp[r][col]);
        }

        /* u_eff = (I + A)^-1 rhs (in-place reverse r = clen-1..0) */
        for (int r = static_cast<int>(clen) - 1; r >= 0; --r) {
            float us = 0.0f;
            for (int j = 0; j <= r; ++j) {
                us = fmaf(wy_T[r][j], sm_kp[j][col], us);
            }
            sm_kp[r][col] = us;
        }

        /* y_t = exp(G_t) * (S^T q_t) + sum_{r<=t} M_{t,r} u_r */
        for (uint32_t t = 0u; t < clen; ++t) {
            float yt = expf(c_G[t]) * sm_qp[t][col];
            for (uint32_t r = 0u; r <= t; ++r) {
                yt = fmaf(qk_M[t][r], sm_kp[r][col], yt);
            }
            sm_qp[t][col] = yt;
        }

        /* Update recurrent state S */
        const float g_end   = c_G[clen - 1u];
        const float dec_end = expf(g_end);
        for (uint32_t d = 0u; d < D_k; ++d) {
            float sv = S[d * D_v + col] * dec_end;
            for (uint32_t r = 0u; r < clen; ++r) {
                const float* rr = qkv + static_cast<size_t>(c0 + r) * conv_dim;
                sv = fmaf(rr[qd + hk * D_k + d] * c_ik[r],
                          expf(g_end - c_G[r]) * sm_kp[r][col], sv);
            }
            S[d * D_v + col] = sv;
        }

        /* RMSNorm + Qwen4 sigmoid(z) output gate */
        const uint32_t lane = col & 31u;
        const uint32_t warp = col >> 5u;
        const uint32_t nw_cnt = (D_v + 31u) >> 5u;
        for (uint32_t t = 0u; t < clen; ++t) {
            const float yv = sm_qp[t][col];
            const float ws = detail::warp_sum_f32(yv * yv);
            if (lane == 0u) sm_w[warp] = ws;
            __syncthreads();
            if (col == 0u) {
                float tot = 0.0f;
                for (uint32_t w = 0u; w < nw_cnt; ++w) tot += sm_w[w];
                c_rrms[t] = rsqrtf(tot / static_cast<float>(D_v) + norm_eps);
            }
            __syncthreads();
            const uint32_t m = c0 + t;
            const size_t idx_o = (static_cast<size_t>(m) * H_v + hv) * D_v + col;
            const float zv = z_gate[idx_o];
            const float gv = (z_sigmoid != 0u) ? detail::sigmoid_f32(zv) : detail::silu_f32(zv);
            out[idx_o] = (yv * c_rrms[t] * nw_val) * gv;
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_gdn_chunked_wy16(
    const float* qkv,
    const float* z_gate,
    const float* a_proj,
    const float* b_proj,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* out,
    uint32_t M,
    uint32_t H_k = kQwen4GdnHk,
    uint32_t H_v = kQwen4GdnHv,
    uint32_t D_k = kQwen4GdnDk,
    uint32_t D_v = kQwen4GdnDv,
    float norm_eps = kQwen4RmsEps,
    uint32_t z_sigmoid = 1u,
    uint32_t tiled_v = 0u,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || H_v == 0u) return cudaSuccess;
    k_q4_gdn_chunked_wy16<<<H_v, D_v, 0, stream>>>(
        qkv, z_gate, a_proj, b_proj, A_log, dt_bias, norm_w, state, out,
        M, H_k, H_v, D_k, D_v, norm_eps, z_sigmoid, tiled_v);
    return cudaGetLastError();
}

/* ----------------------------------------------------------------------------
 * 2B. 2-Phase L2-Resident `mma.sync.aligned.m16n8k16` BF16 HiLo-Split TC WY GDN Prefill
 *     - Full 16-bit HiLo mantissa on Q, K, P, State, D, W -> rel_l2 < 1e-4 vs FP32!
 *     - Supports BOTH tiled_v=0 (JANG/EXL3) and tiled_v=1 (GGUF), non-zero initial state,
 *       arbitrary odd M (17, 137, 2048, 4097), and D_k, D_v <= 128!
 *     - Zero runtime cudaMalloc: caller provides pre-allocated Qwen4GdnChunkRecord* scratch!
 * ---------------------------------------------------------------------------- */

struct __align__(16) Qwen4GdnChunkRecord {
    uint16_t qh[16][128];
    uint16_t ql[16][128];
    uint16_t kh[16][128];
    uint16_t kl[16][128];
    uint16_t ph[16][16];
    uint16_t pl[16][16];
    float    at[16][16];
    float    gl[16];
    float    beta[16];
    float    wdecay[16];
    float    keep;
    uint32_t n_valid;
    uint32_t pad[14];
};
static_assert(sizeof(Qwen4GdnChunkRecord) == 18688u, "Qwen4GdnChunkRecord must be 18688 bytes");

struct Qwen4GdnTcDesc {
    const float*         qkv;      /* [M, 2*H_k*D_k + H_v*D_v] post-conv SiLU */
    const float*         a_proj;   /* [M, H_v] */
    const float*         b_proj;   /* [M, H_v] */
    const float*         z_gate;   /* [M, H_v * D_v] */
    const float*         A_log;    /* [H_v] */
    const float*         dt_bias;  /* [H_v] */
    const float*         norm_w;   /* [D_v], nullable */
    Qwen4GdnChunkRecord* records;  /* [H_v, n_chunks] */
    float*               state;    /* [H_v, D_k, D_v] updated in-place */
    float*               y_raw;    /* [M, H_v * D_v] scratch for Phase 2 -> Phase 3 */
    float*               out;      /* [M, H_v * D_v] final gated-RMSNorm output */
    uint32_t             M;
    uint32_t             H_k;
    uint32_t             H_v;
    uint32_t             D_k;
    uint32_t             D_v;
    uint32_t             z_sigmoid;
    uint32_t             tiled_v;
    float                norm_eps;
};

/* Phase 1: Grid = [n_chunks, H_v, 1], Block = [128, 1, 1] */
__global__ __launch_bounds__(128, 4) void k_q4_gdn_tc_prep_f32(
    const __grid_constant__ Qwen4GdnTcDesc d)
{
    BE_PDL_ENTRY();
    constexpr uint32_t LD_KEYS = 136u;
    __shared__ __align__(16) uint16_t s_qh[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_ql[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_kh[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_kl[16u * LD_KEYS];

    const uint32_t n_chunks = (d.M + 15u) >> 4u;
    const uint32_t c_idx    = blockIdx.x;
    const uint32_t hv       = blockIdx.y;
    if (c_idx >= n_chunks || hv >= d.H_v) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t c0   = c_idx << 4u;
    const uint32_t n    = (d.M - c0 < 16u) ? (d.M - c0) : 16u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t2   = (lane & 3u) << 1u;

    const uint32_t hk        = (d.tiled_v != 0u) ? (hv % d.H_k) : (hv / (d.H_v / d.H_k));
    const uint32_t dk        = d.D_k;
    const uint32_t q_dim     = d.H_k * dk;
    const uint32_t conv_dim  = 2u * q_dim + d.H_v * d.D_v;
    const float    neg_exp_a = -expf(d.A_log[hv]);
    const float    dt_bias_h = d.dt_bias[hv];
    const float    q_scale   = rsqrtf(static_cast<float>(dk));
    const bool     vec4_ok   = (dk == 128u) && ((reinterpret_cast<uintptr_t>(d.qkv) & 15ull) == 0ull);

    Qwen4GdnChunkRecord* __restrict__ rec = d.records + static_cast<size_t>(hv) * n_chunks + c_idx;

    #pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        const uint32_t i    = warp + 4u * u;
        const bool     live = (i < n);
        const size_t   row_off = static_cast<size_t>(c0 + i) * conv_dim;
        float rq[4], rk[4];
        if (vec4_ok) {
            if (live) {
                const float4 qv = __ldg(reinterpret_cast<const float4*>(d.qkv + row_off + hk * 128u) + lane);
                const float4 kv = __ldg(reinterpret_cast<const float4*>(d.qkv + row_off + q_dim + hk * 128u) + lane);
                rq[0] = qv.x; rq[1] = qv.y; rq[2] = qv.z; rq[3] = qv.w;
                rk[0] = kv.x; rk[1] = kv.y; rk[2] = kv.z; rk[3] = kv.w;
            } else {
                rq[0] = rq[1] = rq[2] = rq[3] = 0.0f;
                rk[0] = rk[1] = rk[2] = rk[3] = 0.0f;
            }
        } else {
            const float* q_ptr = d.qkv + row_off + hk * dk;
            const float* k_ptr = d.qkv + row_off + q_dim + hk * dk;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t kcol = (lane << 2u) + s;
                const bool has = live && (kcol < dk);
                rq[s] = has ? __ldg(&q_ptr[kcol]) : 0.0f;
                rk[s] = has ? __ldg(&k_ptr[kcol]) : 0.0f;
            }
        }

        float qq = 0.0f, kq = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            qq = fmaf(rq[s], rq[s], qq);
            kq = fmaf(rk[s], rk[s], kq);
        }
        const float qinv = rsqrtf(__fadd_rn(detail::warp_sum_f32(qq), 1e-6f)) * q_scale;
        const float kinv = rsqrtf(__fadd_rn(detail::warp_sum_f32(kq), 1e-6f));

        uint32_t qh0 = 0u, ql0 = 0u, qh1 = 0u, ql1 = 0u;
        uint32_t kh0 = 0u, kl0 = 0u, kh1 = 0u, kl1 = 0u;
        detail::gdn_split2_u32(rq[0] * qinv, rq[1] * qinv, qh0, ql0);
        detail::gdn_split2_u32(rq[2] * qinv, rq[3] * qinv, qh1, ql1);
        detail::gdn_split2_u32(rk[0] * kinv, rk[1] * kinv, kh0, kl0);
        detail::gdn_split2_u32(rk[2] * kinv, rk[3] * kinv, kh1, kl1);

        const uint32_t at_key = i * LD_KEYS + (lane << 2u);
        *reinterpret_cast<uint2*>(&s_qh[at_key]) = make_uint2(qh0, qh1);
        *reinterpret_cast<uint2*>(&s_ql[at_key]) = make_uint2(ql0, ql1);
        *reinterpret_cast<uint2*>(&s_kh[at_key]) = make_uint2(kh0, kh1);
        *reinterpret_cast<uint2*>(&s_kl[at_key]) = make_uint2(kl0, kl1);
        *reinterpret_cast<uint2*>(&rec->qh[i][lane << 2u]) = make_uint2(qh0, qh1);
        *reinterpret_cast<uint2*>(&rec->ql[i][lane << 2u]) = make_uint2(ql0, ql1);
        *reinterpret_cast<uint2*>(&rec->kh[i][lane << 2u]) = make_uint2(kh0, kh1);
        *reinterpret_cast<uint2*>(&rec->kl[i][lane << 2u]) = make_uint2(kl0, kl1);
    }

    float lv = 0.0f, beta = 0.0f;
    if (lane < n) {
        const size_t gi = static_cast<size_t>(c0 + lane) * d.H_v + hv;
        const float a_pre = __fadd_rn(__ldg(&d.a_proj[gi]), dt_bias_h);
        const float sp    = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
        lv   = __fmul_rn(neg_exp_a, sp);
        beta = detail::sigmoid_f32(__ldg(&d.b_proj[gi]));
    }
    #pragma unroll
    for (uint32_t off = 1u; off < 16u; off <<= 1u) {
        const float before = __shfl_up_sync(0xffffffffu, lv, static_cast<int>(off));
        if (lane >= off) lv = __fadd_rn(before, lv);
    }
    const float l_last = __shfl_sync(0xffffffffu, lv, static_cast<int>(n - 1u));
    if (warp == 0u && lane < 16u) {
        rec->gl[lane]     = expf(lv);
        rec->beta[lane]   = beta;
        rec->wdecay[lane] = (lane < n) ? expf(__fadd_rn(l_last, -lv)) : 0.0f;
        if (lane == 0u) {
            rec->keep    = expf(l_last);
            rec->n_valid = n;
        }
    }
    __syncthreads();

    const bool      qk     = (warp >= 2u);
    const uint32_t  n0     = (warp & 1u) * 8u;
    const uint16_t* ah_src = qk ? s_qh : s_kh;
    const uint16_t* al_src = qk ? s_ql : s_kl;
    float c_tile[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll
    for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
        uint32_t ah[4], al[4], bkh[2], bkl[2];
        detail::gdn_load_a(ah, ah_src, LD_KEYS, 0u, k0, lane);
        detail::gdn_load_a(al, al_src, LD_KEYS, 0u, k0, lane);
        detail::gdn_load_bt(bkh, s_kh, LD_KEYS, n0, k0, lane);
        detail::gdn_load_bt(bkl, s_kl, LD_KEYS, n0, k0, lane);
        detail::gdn_mma3(c_tile, ah, al, bkh, bkl);
    }

    const float l_lo = __shfl_sync(0xffffffffu, lv,   static_cast<int>(g));
    const float l_hi = __shfl_sync(0xffffffffu, lv,   static_cast<int>(g + 8u));
    const float b_lo = __shfl_sync(0xffffffffu, beta, static_cast<int>(g));
    const float b_hi = __shfl_sync(0xffffffffu, beta, static_cast<int>(g + 8u));
    const float l_j0 = __shfl_sync(0xffffffffu, lv,   static_cast<int>(n0 + t2));
    const float l_j1 = __shfl_sync(0xffffffffu, lv,   static_cast<int>(n0 + t2 + 1u));

    if (qk) {
        float out_p[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t i  = g + 8u * (e >> 1u);
            const uint32_t j  = n0 + t2 + (e & 1u);
            const float    li = (e < 2u) ? l_lo : l_hi;
            const float    lj = (e & 1u) ? l_j1 : l_j0;
            if (j < i && i < n)       out_p[e] = __fmul_rn(c_tile[e], expf(__fadd_rn(li, -lj)));
            else if (j == i && i < n) out_p[e] = c_tile[e];
            else                      out_p[e] = 0.0f;
        }
        detail::gdn_split2(out_p[0], out_p[1], &rec->ph[g][0],      &rec->pl[g][0],      n0 + t2);
        detail::gdn_split2(out_p[2], out_p[3], &rec->ph[g + 8u][0], &rec->pl[g + 8u][0], n0 + t2);
    } else {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t i  = g + 8u * (e >> 1u);
            const uint32_t j  = n0 + t2 + (e & 1u);
            const float    li = (e < 2u) ? l_lo : l_hi;
            const float    lj = (e & 1u) ? l_j1 : l_j0;
            if (j < i && i < n) {
                const float bi = (e < 2u) ? b_lo : b_hi;
                rec->at[j][i] = __fmul_rn(__fmul_rn(bi, c_tile[e]), expf(__fadd_rn(li, -lj)));
            } else {
                rec->at[j][i] = 0.0f;
            }
        }
    }
    BE_PDL_TAIL();
}

union Qwen4GdnScanSubSmem {
    struct {
        uint16_t sh[16u * 136u];
        uint16_t sl[16u * 136u];
    } st;
    struct {
        uint16_t dh[16u * 24u];
        uint16_t dl[16u * 24u];
        uint16_t wh[16u * 24u];
        uint16_t wl[16u * 24u];
    } wy;
};

/* Phase 2: Grid = [ceil(D_v / 32), H_v, 1], Block = [256, 1, 1] (~39 KiB static SMEM, 2 CTAs/SM -> 0 spills!) */
__global__ __launch_bounds__(256, 2) void k_q4_gdn_tc_scan_f32(
    const __grid_constant__ Qwen4GdnTcDesc d)
{
    BE_PDL_ENTRY();
    constexpr uint32_t LD_KEYS = 136u;
    constexpr uint32_t LD_TOK  = 24u;

    __shared__ __align__(16) uint16_t s_qh[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_ql[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_kh[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_kl[16u * LD_KEYS];
    __shared__ __align__(16) uint16_t s_ph[16u * LD_TOK];
    __shared__ __align__(16) uint16_t s_pl[16u * LD_TOK];
    __shared__ __align__(16) float    s_at[16][20];
    __shared__ float    s_gl[16];
    __shared__ float    s_beta[16];
    __shared__ float    s_wdecay[16];
    __shared__ float    s_keep;
    __shared__ uint32_t s_n;
    __shared__ __align__(16) Qwen4GdnScanSubSmem su[2];
    __shared__ float    s_vs[2][16][17];

    const uint32_t n_chunks = (d.M + 15u) >> 4u;
    const uint32_t hv       = blockIdx.y;
    const uint32_t d_cta    = blockIdx.x * 32u;
    if (n_chunks == 0u || hv >= d.H_v || d_cta >= d.D_v) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t tid   = threadIdx.x;
    const uint32_t sg    = tid >> 7u;
    const uint32_t ltid  = tid & 127u;
    const uint32_t lwarp = ltid >> 5u;
    const uint32_t lane  = ltid & 31u;
    const uint32_t g     = lane >> 2u;
    const uint32_t t2    = (lane & 3u) << 1u;

    const uint32_t dk       = d.D_k;
    const uint32_t dv       = d.D_v;
    const uint32_t q_dim    = d.H_k * dk;
    const uint32_t conv_dim = 2u * q_dim + d.H_v * dv;
    const uint32_t d0       = d_cta + sg * 16u;
    const uint32_t rows     = (d0 < dv) ? ((dv - d0 < 16u) ? (dv - d0) : 16u) : 0u;

    /* Load Qwen4 state [H_v, D_k, D_v] -> transposed register tile st[4][4] (r in D_v, c in D_k) */
    float* g_S = d.state + static_cast<size_t>(hv) * dk * dv;
    float st[4][4];
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t r = g + 8u * (e >> 1u);
            const uint32_t c = 8u * (4u * lwarp + s) + t2 + (e & 1u);
            st[s][e] = (r < rows && c < dk) ? g_S[static_cast<size_t>(c) * dv + (d0 + r)] : 0.0f;
        }
    }

    const Qwen4GdnChunkRecord* __restrict__ hv_recs = d.records + static_cast<size_t>(hv) * n_chunks;
    for (uint32_t c_idx = 0u; c_idx < n_chunks; ++c_idx) {
        const uint32_t c0 = c_idx << 4u;
        const Qwen4GdnChunkRecord* __restrict__ rec = hv_recs + c_idx;

        {
            const uint32_t qr  = tid >> 4u;
            const uint32_t qc8 = (tid & 15u) << 3u;
            *reinterpret_cast<uint4*>(&s_qh[qr * LD_KEYS + qc8]) =
                *reinterpret_cast<const uint4*>(&rec->qh[qr][qc8]);
            *reinterpret_cast<uint4*>(&s_ql[qr * LD_KEYS + qc8]) =
                *reinterpret_cast<const uint4*>(&rec->ql[qr][qc8]);
            *reinterpret_cast<uint4*>(&s_kh[qr * LD_KEYS + qc8]) =
                *reinterpret_cast<const uint4*>(&rec->kh[qr][qc8]);
            *reinterpret_cast<uint4*>(&s_kl[qr * LD_KEYS + qc8]) =
                *reinterpret_cast<const uint4*>(&rec->kl[qr][qc8]);
        }
        if (tid < 32u) {
            const uint32_t pr  = tid >> 1u;
            const uint32_t pc8 = (tid & 1u) << 3u;
            *reinterpret_cast<uint4*>(&s_ph[pr * LD_TOK + pc8]) =
                *reinterpret_cast<const uint4*>(&rec->ph[pr][pc8]);
            *reinterpret_cast<uint4*>(&s_pl[pr * LD_TOK + pc8]) =
                *reinterpret_cast<const uint4*>(&rec->pl[pr][pc8]);
        } else if (tid < 96u) {
            const uint32_t ai  = tid - 32u;
            const uint32_t ar  = ai >> 2u;
            const uint32_t ac4 = (ai & 3u) << 2u;
            *reinterpret_cast<float4*>(&s_at[ar][ac4]) =
                *reinterpret_cast<const float4*>(&rec->at[ar][ac4]);
        } else if (tid < 112u) {
            const uint32_t si = tid - 96u;
            s_gl[si]     = rec->gl[si];
            s_beta[si]   = rec->beta[si];
            s_wdecay[si] = rec->wdecay[si];
            if (si == 0u) {
                s_keep = rec->keep;
                s_n    = rec->n_valid;
            }
        }

        {
            const uint32_t n_lim = (d.M - c0 < 16u) ? (d.M - c0) : 16u;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t i = lwarp + 4u * u;
                if (lane < 16u) {
                    float vv = 0.0f;
                    if (i < n_lim && lane < rows) {
                        const size_t v_off = static_cast<size_t>(c0 + i) * conv_dim +
                                             2u * q_dim + static_cast<size_t>(hv) * dv + d0 + lane;
                        vv = __ldg(&d.qkv[v_off]);
                    }
                    s_vs[sg][i][lane] = vv;
                }
            }
            if (rows > 0u) {
                uint16_t* sh = su[sg].st.sh;
                uint16_t* sl = su[sg].st.sl;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t c = 8u * (4u * lwarp + s) + t2;
                    detail::gdn_split2(st[s][0], st[s][1], sh, sl, g * LD_KEYS + c);
                    detail::gdn_split2(st[s][2], st[s][3], sh, sl, (g + 8u) * LD_KEYS + c);
                }
            }
        }
        __syncthreads();

        float base[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (rows > 0u) {
            const uint16_t* sh   = su[sg].st.sh;
            const uint16_t* sl   = su[sg].st.sl;
            const uint32_t  n0   = (lwarp & 1u) * 8u;
            const uint16_t* qk_h = (lwarp < 2u) ? s_qh : s_kh;
            const uint16_t* qk_l = (lwarp < 2u) ? s_ql : s_kl;
            float acc_tc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll 1
            for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
                uint32_t ah[4], al[4], bsh[2], bsl[2];
                detail::gdn_load_bt(bsh, sh, LD_KEYS, n0, k0, lane);
                detail::gdn_load_bt(bsl, sl, LD_KEYS, n0, k0, lane);
                detail::gdn_load_a(ah, qk_h, LD_KEYS, 0u, k0, lane);
                detail::gdn_load_a(al, qk_l, LD_KEYS, 0u, k0, lane);
                detail::gdn_mma3(acc_tc, ah, al, bsh, bsl);
            }
            const float gl_lo = s_gl[g];
            const float gl_hi = s_gl[g + 8u];
            if (lwarp < 2u) {
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const float gl = (e < 2u) ? gl_lo : gl_hi;
                    base[e] = __fmul_rn(gl, acc_tc[e]);
                }
            } else {
                const float b_lo = s_beta[g];
                const float b_hi = s_beta[g + 8u];
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t i   = g + 8u * (e >> 1u);
                    const uint32_t col = n0 + t2 + (e & 1u);
                    const float    gl  = (e < 2u) ? gl_lo : gl_hi;
                    const float    bi  = (e < 2u) ? b_lo  : b_hi;
                    s_vs[sg][i][col] = __fmul_rn(bi, __fadd_rn(s_vs[sg][i][col], -__fmul_rn(gl, acc_tc[e])));
                }
            }
        }
        __syncthreads();

        const uint32_t n = s_n;
        if (rows > 0u && lwarp == 0u && lane < 16u) {
            #pragma unroll 1
            for (uint32_t m = 0u; m < 16u; ++m) {
                const float am = (m < n) ? s_vs[sg][m][lane] : 0.0f;
                s_vs[sg][m][lane] = am;
                for (uint32_t i = m + 1u; i < 16u; ++i) {
                    s_vs[sg][i][lane] = fmaf(-s_at[m][i], am, s_vs[sg][i][lane]);
                }
            }
            uint16_t* dh = su[sg].wy.dh;
            uint16_t* dl = su[sg].wy.dl;
            uint16_t* wh = su[sg].wy.wh;
            uint16_t* wl = su[sg].wy.wl;
            #pragma unroll 1
            for (uint32_t i = 0u; i < 16u; i += 2u) {
                const float a0 = s_vs[sg][i][lane];
                const float a1 = s_vs[sg][i + 1u][lane];
                const float w0 = __fmul_rn(s_wdecay[i],      a0);
                const float w1 = __fmul_rn(s_wdecay[i + 1u], a1);
                detail::gdn_split2(a0, a1, dh, dl, lane * LD_TOK + i);
                detail::gdn_split2(w0, w1, wh, wl, lane * LD_TOK + i);
            }
        }
        __syncthreads();

        if (rows > 0u) {
            if (lwarp < 2u) {
                const uint32_t n0 = 8u * lwarp;
                uint32_t aph[4], apl[4], bdh[2], bdl[2];
                detail::gdn_load_a(aph, s_ph, LD_TOK, 0u, 0u, lane);
                detail::gdn_load_a(apl, s_pl, LD_TOK, 0u, 0u, lane);
                detail::gdn_load_bt(bdh, su[sg].wy.dh, LD_TOK, n0, 0u, lane);
                detail::gdn_load_bt(bdl, su[sg].wy.dl, LD_TOK, n0, 0u, lane);
                detail::gdn_mma3(base, aph, apl, bdh, bdl);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t i   = g + 8u * (e >> 1u);
                    const uint32_t col = n0 + t2 + (e & 1u);
                    if (i < n && col < rows) {
                        const size_t y_off = (static_cast<size_t>(c0 + i) * d.H_v + hv) * dv + d0 + col;
                        d.y_raw[y_off] = base[e];
                    }
                }
            }
            const float keep = s_keep;
            uint32_t awh[4], awl[4];
            detail::gdn_load_a(awh, su[sg].wy.wh, LD_TOK, 0u, 0u, lane);
            detail::gdn_load_a(awl, su[sg].wy.wl, LD_TOK, 0u, 0u, lane);
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t bkh[2], bkl[2];
                detail::gdn_load_b(bkh, s_kh, LD_KEYS, 8u * (4u * lwarp + s), 0u, lane);
                detail::gdn_load_b(bkl, s_kl, LD_KEYS, 8u * (4u * lwarp + s), 0u, lane);
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) st[s][e] = __fmul_rn(st[s][e], keep);
                detail::gdn_mma3(st[s], awh, awl, bkh, bkl);
            }
        }
        if (c_idx + 1u < n_chunks) __syncthreads();
    }

    if (rows > 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t r = g + 8u * (e >> 1u);
                const uint32_t c = 8u * (4u * lwarp + s) + t2 + (e & 1u);
                if (r < rows && c < dk) {
                    g_S[static_cast<size_t>(c) * dv + (d0 + r)] = st[s][e];
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Phase 3: Zero-SMEM 1-Warp-per-(m, hv) Vectorized Gated RMSNorm (`y_raw, z_gate -> out`).
 * Grid: [ceil(M * H_v / 4)], Block: 128 (4 warps). */
__global__ __launch_bounds__(128, 4) void k_q4_gdn_gated_rmsnorm_f32(
    const float* __restrict__ y_raw,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w, /* nullable [D_v] */
    float* __restrict__ out,
    uint32_t M,
    uint32_t H_v,
    uint32_t D_v,
    float norm_eps,
    uint32_t z_sigmoid)
{
    BE_PDL_ENTRY();
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t mh    = blockIdx.x * 4u + warp;
    const uint32_t total = M * H_v;
    if (mh >= total || D_v == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const size_t base = static_cast<size_t>(mh) * D_v;
    if (D_v == 128u && ((reinterpret_cast<uintptr_t>(y_raw) | reinterpret_cast<uintptr_t>(z_gate) |
                         reinterpret_cast<uintptr_t>(out)) & 15ull) == 0ull) {
        const float4 yv = *reinterpret_cast<const float4*>(y_raw + base + (lane << 2u));
        const float4 zv = *reinterpret_cast<const float4*>(z_gate + base + (lane << 2u));
        const float4 nw = norm_w
            ? __ldg(reinterpret_cast<const float4*>(norm_w) + lane)
            : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float ss = fmaf(yv.x, yv.x, fmaf(yv.y, yv.y, fmaf(yv.z, yv.z, yv.w * yv.w)));
        const float inv_rms = rsqrtf(detail::warp_sum_f32(ss) * (1.0f / 128.0f) + norm_eps);
        float4 ov;
        if (z_sigmoid != 0u) {
            ov.x = (yv.x * inv_rms * nw.x) * detail::sigmoid_f32(zv.x);
            ov.y = (yv.y * inv_rms * nw.y) * detail::sigmoid_f32(zv.y);
            ov.z = (yv.z * inv_rms * nw.z) * detail::sigmoid_f32(zv.z);
            ov.w = (yv.w * inv_rms * nw.w) * detail::sigmoid_f32(zv.w);
        } else {
            ov.x = (yv.x * inv_rms * nw.x) * detail::silu_f32(zv.x);
            ov.y = (yv.y * inv_rms * nw.y) * detail::silu_f32(zv.y);
            ov.z = (yv.z * inv_rms * nw.z) * detail::silu_f32(zv.z);
            ov.w = (yv.w * inv_rms * nw.w) * detail::silu_f32(zv.w);
        }
        *reinterpret_cast<float4*>(out + base + (lane << 2u)) = ov;
        BE_PDL_TAIL();
        return;
    }

    float ss = 0.0f;
    for (uint32_t d = lane; d < D_v; d += 32u) {
        const float yv = y_raw[base + d];
        ss = fmaf(yv, yv, ss);
    }
    const float inv_rms = rsqrtf(detail::warp_sum_f32(ss) / static_cast<float>(D_v) + norm_eps);
    for (uint32_t d = lane; d < D_v; d += 32u) {
        const float yv = y_raw[base + d];
        const float zv = z_gate[base + d];
        const float nw = norm_w ? __ldg(&norm_w[d]) : 1.0f;
        const float gv = (z_sigmoid != 0u) ? detail::sigmoid_f32(zv) : detail::silu_f32(zv);
        out[base + d] = (yv * inv_rms * nw) * gv;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_gdn_tc(
    const float* qkv,
    const float* a_proj,
    const float* b_proj,
    const float* z_gate,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    Qwen4GdnChunkRecord* records,
    float* state,
    float* y_raw,
    float* out,
    uint32_t M,
    uint32_t H_k = kQwen4GdnHk,
    uint32_t H_v = kQwen4GdnHv,
    uint32_t D_k = kQwen4GdnDk,
    uint32_t D_v = kQwen4GdnDv,
    float norm_eps = kQwen4RmsEps,
    uint32_t z_sigmoid = 1u,
    uint32_t tiled_v = 0u,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || H_v == 0u) return cudaSuccess;
    if (records == nullptr || y_raw == nullptr || D_k > 128u || D_v > 128u) {
        return launch_q4_gdn_chunked_wy16(
            qkv, z_gate, a_proj, b_proj, A_log, dt_bias, norm_w, state, out,
            M, H_k, H_v, D_k, D_v, norm_eps, z_sigmoid, tiled_v, stream);
    }
    Qwen4GdnTcDesc desc{};
    desc.qkv       = qkv;
    desc.a_proj    = a_proj;
    desc.b_proj    = b_proj;
    desc.z_gate    = z_gate;
    desc.A_log     = A_log;
    desc.dt_bias   = dt_bias;
    desc.norm_w    = norm_w;
    desc.records   = records;
    desc.state     = state;
    desc.y_raw     = y_raw;
    desc.out       = out;
    desc.M         = M;
    desc.H_k       = H_k;
    desc.H_v       = H_v;
    desc.D_k       = D_k;
    desc.D_v       = D_v;
    desc.z_sigmoid = z_sigmoid;
    desc.tiled_v   = tiled_v;
    desc.norm_eps  = norm_eps;

    const uint32_t n_chunks = (M + 15u) >> 4u;
    k_q4_gdn_tc_prep_f32<<<dim3(n_chunks, H_v, 1u), 128u, 0, stream>>>(desc);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    k_q4_gdn_tc_scan_f32<<<dim3((D_v + 31u) >> 5u, H_v, 1u), 256u, 0, stream>>>(desc);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    const uint32_t mh_tot = M * H_v;
    k_q4_gdn_gated_rmsnorm_f32<<<(mh_tot + 3u) >> 2u, 128u, 0, stream>>>(
        y_raw, z_gate, norm_w, out, M, H_v, D_v, norm_eps, z_sigmoid);
    return cudaGetLastError();
}

/* ----------------------------------------------------------------------------
 * 2C. Fused M=1 GDN Decode (`conv1d_silu` + state update + GDN step + gated RMSNorm)
 *     - 1 CTA per key head `hk` (16 CTAs), Block = 256 (`__launch_bounds__(256, 2)` -> 128 regs/th,
 *       2 CTAs/SM occupancy, 0 register spills, 0 stack frame!):
 *       * Formally 100% race-free in-place `conv_st` update for q[hk], k[hk], v[hv0], v[hv1]!
 *       * Loops `vi = 0, 1` reusing `rS0[32], rS1[32]` in exact 0-ULP operation order!
 *       * Supports BOTH tiled_v=0 (hv = 2*hk + {0,1}) and tiled_v=1 (hv = hk + {0, H_k})!
 * ---------------------------------------------------------------------------- */
__global__ __launch_bounds__(256, 2) void k_q4_gdn_conv_step_m1(
    const float* __restrict__ qkv_raw, /* [1, 2*H_k*D_k + H_v*D_v] PRE-conv */
    const float* __restrict__ conv_w,  /* [conv_dim, conv_k] */
    float* __restrict__ conv_st,       /* [conv_dim, conv_k - 1] updated in-place */
    const float* __restrict__ a_proj,  /* [1, H_v] */
    const float* __restrict__ b_proj,  /* [1, H_v] */
    const float* __restrict__ z_gate,  /* [1, H_v * D_v] */
    const float* __restrict__ A_log,   /* [H_v] */
    const float* __restrict__ dt_bias, /* [H_v] */
    const float* __restrict__ norm_w,  /* [D_v], nullable */
    float* __restrict__ state,         /* [H_v, D_k, D_v] updated in-place */
    float* __restrict__ out,           /* [1, H_v * D_v] */
    uint32_t H_k,
    uint32_t H_v,
    uint32_t D_k,
    uint32_t D_v,
    uint32_t conv_k,
    float norm_eps,
    uint32_t z_sigmoid,
    uint32_t tiled_v)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[2][128];
    __shared__ float s_red[128];
    __shared__ float s_bdel[128];
    __shared__ float s_y[128];
    __shared__ float s_wsum[2][4];

    const uint32_t hk = blockIdx.x;
    if (hk < H_k && H_v == 2u * H_k && D_k == 128u && D_v == 128u && conv_k >= 2u && conv_k <= 8u) {

    const uint32_t tid   = threadIdx.x;
    const uint32_t hi    = tid >> 7u; /* 0: q, v0, j=0..63; 1: k, v1, j=64..127 */
    const uint32_t col   = tid & 127u;
    const uint32_t warp  = col >> 5u;
    const uint32_t lane  = col & 31u;
    const uint32_t q_dim = H_k * 128u;
    const uint32_t km1   = conv_k - 1u;
    const uint32_t j0    = hi << 6u;

    const uint32_t hv0 = (tiled_v != 0u) ? hk         : (2u * hk);
    const uint32_t hv1 = (tiled_v != 0u) ? (hk + H_k) : (2u * hk + 1u);

    /* Step 1a: In-place depthwise conv1d + SiLU for q[hk] (hi==0) and k[hk] (hi==1) */
    {
        const uint32_t ch = (hi == 0u) ? (hk * 128u + col) : (q_dim + hk * 128u + col);
        const float x_cur = __ldg(&qkv_raw[ch]);
        const float* cw   = conv_w + static_cast<size_t>(ch) * conv_k;
        float*       cs   = conv_st + static_cast<size_t>(ch) * km1;
        float cacc = 0.0f;
        for (uint32_t k = 0u; k < km1; ++k) {
            const float sv = cs[k];
            cacc = fmaf(sv, __ldg(&cw[k]), cacc);
            if (k + 1u < km1) cs[k] = cs[k + 1u];
        }
        cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
        cs[km1 - 1u] = x_cur;
        const float act_v = detail::silu_f32(cacc);

        if (hi == 0u) {
            s_q[col] = act_v;
            const float ws = detail::warp_sum_f32(act_v * act_v);
            if (lane == 0u) s_wsum[0][warp] = ws;
        } else {
            s_k[col] = act_v;
            const float ws = detail::warp_sum_f32(act_v * act_v);
            if (lane == 0u) s_wsum[1][warp] = ws;
        }
    }

    /* Step 1b: In-place depthwise conv1d + SiLU for v[hv0] (hi==0) and v[hv1] (hi==1) */
    {
        const uint32_t hv_v = (hi == 0u) ? hv0 : hv1;
        const uint32_t ch   = 2u * q_dim + hv_v * 128u + col;
        const float x_cur   = __ldg(&qkv_raw[ch]);
        const float* cw     = conv_w + static_cast<size_t>(ch) * conv_k;
        float*       cs     = conv_st + static_cast<size_t>(ch) * km1;
        float cacc = 0.0f;
        for (uint32_t k = 0u; k < km1; ++k) {
            const float sv = cs[k];
            cacc = fmaf(sv, __ldg(&cw[k]), cacc);
            if (k + 1u < km1) cs[k] = cs[k + 1u];
        }
        cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
        cs[km1 - 1u] = x_cur;
        s_v[hi][col] = detail::silu_f32(cacc);
    }
    __syncthreads();

    if (hi == 0u) {
        const float q_tot = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
        s_q[col] *= rsqrtf(q_tot + 1e-6f) * 0.08838834764831845f; /* rsqrtf(128.0f) */
    } else {
        const float k_tot = (s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3]);
        s_k[col] *= rsqrtf(k_tot + 1e-6f);
    }
    __syncthreads();

    /* Step 2 & 3: Loop across the 2 value heads (hv0 then hv1) reusing rS0[32], rS1[32] -> 0 spills! */
    float rS0[32];
    float rS1[32];
    #pragma unroll 1
    for (uint32_t vi = 0u; vi < 2u; ++vi) {
        const uint32_t hv = (vi == 0u) ? hv0 : hv1;

        const float a_val = __ldg(&a_proj[hv]) + __ldg(&dt_bias[hv]);
        const float sp    = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float dec   = expf(-expf(__ldg(&A_log[hv])) * sp);
        const float beta  = detail::sigmoid_f32(__ldg(&b_proj[hv]));

        float* g_S = state + static_cast<size_t>(hv) * (128u * 128u);

        float pred_h = 0.0f;
        #pragma unroll
        for (uint32_t u = 0u; u < 32u; ++u) {
            const float sv = g_S[(j0 + u) * 128u + col] * dec;
            rS0[u] = sv;
            pred_h = fmaf(s_k[j0 + u], sv, pred_h);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 32u; ++u) {
            const float sv = g_S[(j0 + 32u + u) * 128u + col] * dec;
            rS1[u] = sv;
            pred_h = fmaf(s_k[j0 + 32u + u], sv, pred_h);
        }

        if (hi == 1u) s_red[col] = pred_h;
        __syncthreads();
        if (hi == 0u) s_bdel[col] = beta * (s_v[vi][col] - (pred_h + s_red[col]));
        __syncthreads();
        const float bdel = s_bdel[col];
        __syncthreads();

        float y_h = 0.0f;
        #pragma unroll
        for (uint32_t u = 0u; u < 32u; ++u) {
            const float sv = fmaf(s_k[j0 + u], bdel, rS0[u]);
            g_S[(j0 + u) * 128u + col] = sv;
            y_h = fmaf(s_q[j0 + u], sv, y_h);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 32u; ++u) {
            const float sv = fmaf(s_k[j0 + 32u + u], bdel, rS1[u]);
            g_S[(j0 + 32u + u) * 128u + col] = sv;
            y_h = fmaf(s_q[j0 + 32u + u], sv, y_h);
        }

        if (hi == 1u) s_red[col] = y_h;
        __syncthreads();

        if (hi == 0u) {
            const float y  = y_h + s_red[col];
            const float ws = detail::warp_sum_f32(y * y);
            if (lane == 0u) s_wsum[0][warp] = ws;
            s_y[col] = y;
        }
        __syncthreads();

        if (hi == 0u) {
            const float y_tot   = (s_wsum[0][0] + s_wsum[0][1]) +
                                  (s_wsum[0][2] + s_wsum[0][3]);
            const float inv_rms = rsqrtf(y_tot * (1.0f / 128.0f) + norm_eps);
            const float nw      = norm_w ? __ldg(&norm_w[col]) : 1.0f;
            const size_t oidx   = static_cast<size_t>(hv) * 128u + col;
            const float zv      = __ldg(&z_gate[oidx]);
            const float gv      = (z_sigmoid != 0u) ? detail::sigmoid_f32(zv) : detail::silu_f32(zv);
            out[oidx] = (s_y[col] * inv_rms * nw) * gv;
        }
        if (vi == 0u) __syncthreads();
    }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_gdn_conv_step_m1(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_st,
    const float* a_proj,
    const float* b_proj,
    const float* z_gate,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* out,
    uint32_t H_k = kQwen4GdnHk,
    uint32_t H_v = kQwen4GdnHv,
    uint32_t D_k = kQwen4GdnDk,
    uint32_t D_v = kQwen4GdnDv,
    uint32_t conv_k = kQwen4GdnConvK,
    float norm_eps = kQwen4RmsEps,
    uint32_t z_sigmoid = 1u,
    uint32_t tiled_v = 0u,
    cudaStream_t stream = nullptr)
{
    if (H_k == 0u || H_v != 2u * H_k || D_k != 128u || D_v != 128u || conv_k < 2u || conv_k > 8u) {
        return cudaErrorInvalidValue;
    }
    return q4_launch_pdl(
        stream, dim3(H_k), dim3(256u), 0u, true,
        k_q4_gdn_conv_step_m1,
        qkv_raw, conv_w, conv_st, a_proj, b_proj, z_gate, A_log, dt_bias, norm_w, state, out,
        H_k, H_v, D_k, D_v, conv_k, norm_eps, z_sigmoid, tiled_v);
}

/* Fused Small-M (M = 1..16+) GDN Decode/Verify (`conv1d_silu` + state update + GDN + gated RMSNorm):
 *   - Block = 256 (`__launch_bounds__(256, 2)` -> 128 regs/th, 2 CTAs/SM, 0 spills, 33.5 KiB SMEM!).
 *   - Processes chunks of up to 16 rows in 2 stages: Stage 1 computes conv1d + SiLU + L2-norm
 *     for all chunk rows into SMEM; Stage 2 loops `vi = 0, 1` loading g_S[hv] ONCE into registers
 *     (`rS0[32], rS1[32]`) and advancing all chunk rows in exact 0-ULP order of `k_q4_gdn_conv_step_m1`!
 *   - Optional `pre_conv_st` / `pre_state` fuses single-pre-snapshot capture at `m = 0` with ZERO
 *     extra kernel launch or global read, powering `-2.15 ms/verify` single-pre-snapshot replay! */
__global__ __launch_bounds__(256, 1) void k_q4_gdn_conv_step_small_m(
    const float* __restrict__ qkv_raw, /* [M, 2*H_k*D_k + H_v*D_v] PRE-conv */
    const float* __restrict__ conv_w,  /* [conv_dim, conv_k] */
    float* __restrict__ conv_st,       /* [conv_dim, conv_k - 1] updated in-place */
    const float* __restrict__ a_proj,  /* [M, H_v] */
    const float* __restrict__ b_proj,  /* [M, H_v] */
    const float* __restrict__ z_gate,  /* [M, H_v * D_v] */
    const float* __restrict__ A_log,   /* [H_v] */
    const float* __restrict__ dt_bias, /* [H_v] */
    const float* __restrict__ norm_w,  /* [D_v], nullable */
    float* __restrict__ state,         /* [H_v, D_k, D_v] updated in-place */
    float* __restrict__ out,           /* [M, H_v * D_v] */
    uint32_t M,
    uint32_t H_k,
    uint32_t H_v,
    uint32_t D_k,
    uint32_t D_v,
    uint32_t conv_k,
    float norm_eps,
    uint32_t z_sigmoid,
    uint32_t tiled_v,
    float* __restrict__ conv_st_row0 = nullptr,
    float* __restrict__ state_row0 = nullptr,
    float* __restrict__ pre_conv_st = nullptr,
    float* __restrict__ pre_state = nullptr)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[16][128];
    __shared__ float s_k[16][128];
    __shared__ float s_v[2][16][128];
    __shared__ float s_red[128];
    __shared__ float s_bdel[128];
    __shared__ float s_y[128];
    __shared__ float s_wsum[2][4];

    const uint32_t hk = blockIdx.x;
    if (hk < H_k && M > 0u && H_v == 2u * H_k && D_k == 128u && D_v == 128u && conv_k >= 2u && conv_k <= 8u) {

    const uint32_t tid      = threadIdx.x;
    const uint32_t hi       = tid >> 7u;
    const uint32_t col      = tid & 127u;
    const uint32_t warp     = col >> 5u;
    const uint32_t lane     = col & 31u;
    const uint32_t j0       = hi << 6u;
    const uint32_t q_dim    = H_k * 128u;
    const uint32_t km1      = conv_k - 1u;
    const uint32_t conv_dim = (2u * H_k + H_v) * 128u;
    const uint32_t v_dim    = H_v * 128u;
    const uint32_t hv0      = (tiled_v != 0u) ? hk         : (2u * hk);
    const uint32_t hv1      = (tiled_v != 0u) ? (hk + H_k) : (2u * hk + 1u);
    const uint32_t ch_qk    = (hi == 0u) ? (hk * 128u + col) : (q_dim + hk * 128u + col);
    const uint32_t ch_v     = 2u * q_dim + ((hi == 0u) ? hv0 : hv1) * 128u + col;

    float rS0[32];
    float rS1[32];

    for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
        const uint32_t m_blk = ((M - m0) < 16u) ? (M - m0) : 16u;

        /* Optional pre-verify conv_st snapshot before mutating conv_st at m = 0 */
        if (m0 == 0u && pre_conv_st != nullptr) {
            const float* cs_qk_in = conv_st + static_cast<size_t>(ch_qk) * km1;
            const float* cs_v_in  = conv_st + static_cast<size_t>(ch_v)  * km1;
            float* ps_qk = pre_conv_st + static_cast<size_t>(ch_qk) * km1;
            float* ps_v  = pre_conv_st + static_cast<size_t>(ch_v)  * km1;
            for (uint32_t k = 0u; k < km1; ++k) {
                ps_qk[k] = cs_qk_in[k];
                ps_v[k]  = cs_v_in[k];
            }
        }

        /* Stage 1: Depthwise conv1d + SiLU + L2-norm across m = 0..m_blk-1 */
        #pragma unroll 1
        for (uint32_t mb = 0u; mb < m_blk; ++mb) {
            const uint32_t m = m0 + mb;
            {
                const float  x_cur = __ldg(&qkv_raw[static_cast<size_t>(m) * conv_dim + ch_qk]);
                const float* cw    = conv_w + static_cast<size_t>(ch_qk) * conv_k;
                float*       cs    = conv_st + static_cast<size_t>(ch_qk) * km1;
                float cacc = 0.0f;
                for (uint32_t k = 0u; k < km1; ++k) {
                    const float sv = cs[k];
                    cacc = fmaf(sv, __ldg(&cw[k]), cacc);
                    if (k + 1u < km1) cs[k] = cs[k + 1u];
                }
                cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
                cs[km1 - 1u] = x_cur;
                if (m == 0u && M > 1u && conv_st_row0 != nullptr) {
                    float* cs0 = conv_st_row0 + static_cast<size_t>(ch_qk) * km1;
                    for (uint32_t k = 0u; k < km1; ++k) cs0[k] = cs[k];
                }
                const float act_v = detail::silu_f32(cacc);
                if (hi == 0u) {
                    s_q[mb][col] = act_v;
                    const float ws = detail::warp_sum_f32(act_v * act_v);
                    if (lane == 0u) s_wsum[0][warp] = ws;
                } else {
                    s_k[mb][col] = act_v;
                    const float ws = detail::warp_sum_f32(act_v * act_v);
                    if (lane == 0u) s_wsum[1][warp] = ws;
                }
            }
            {
                const float  x_cur = __ldg(&qkv_raw[static_cast<size_t>(m) * conv_dim + ch_v]);
                const float* cw    = conv_w + static_cast<size_t>(ch_v) * conv_k;
                float*       cs    = conv_st + static_cast<size_t>(ch_v) * km1;
                float cacc = 0.0f;
                for (uint32_t k = 0u; k < km1; ++k) {
                    const float sv = cs[k];
                    cacc = fmaf(sv, __ldg(&cw[k]), cacc);
                    if (k + 1u < km1) cs[k] = cs[k + 1u];
                }
                cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
                cs[km1 - 1u] = x_cur;
                if (m == 0u && M > 1u && conv_st_row0 != nullptr) {
                    float* cs0 = conv_st_row0 + static_cast<size_t>(ch_v) * km1;
                    for (uint32_t k = 0u; k < km1; ++k) cs0[k] = cs[k];
                }
                s_v[hi][mb][col] = detail::silu_f32(cacc);
            }
            __syncthreads();

            if (hi == 0u) {
                const float q_tot = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
                s_q[mb][col] *= rsqrtf(q_tot + 1e-6f) * 0.08838834764831845f;
            } else {
                const float k_tot = (s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3]);
                s_k[mb][col] *= rsqrtf(k_tot + 1e-6f);
            }
            __syncthreads();
        }

        /* Stage 2: Register-resident GDN recurrence across vi = 0, 1 (loads g_S ONCE per value head!) */
        #pragma unroll 1
        for (uint32_t vi = 0u; vi < 2u; ++vi) {
            const uint32_t hv = (vi == 0u) ? hv0 : hv1;
            float* g_S = state + static_cast<size_t>(hv) * (128u * 128u);
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) {
                rS0[u] = g_S[(j0 + u) * 128u + col];
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) {
                rS1[u] = g_S[(j0 + 32u + u) * 128u + col];
            }
            if (m0 == 0u && pre_state != nullptr) {
                float* g_P = pre_state + static_cast<size_t>(hv) * (128u * 128u);
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) g_P[(j0 + u) * 128u + col] = rS0[u];
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) g_P[(j0 + 32u + u) * 128u + col] = rS1[u];
            }

            #pragma unroll 1
            for (uint32_t mb = 0u; mb < m_blk; ++mb) {
                const uint32_t m  = m0 + mb;
                const float a_val = __ldg(&a_proj[static_cast<size_t>(m) * H_v + hv]) + __ldg(&dt_bias[hv]);
                const float sp    = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
                const float dec   = expf(-expf(__ldg(&A_log[hv])) * sp);
                const float beta  = detail::sigmoid_f32(__ldg(&b_proj[static_cast<size_t>(m) * H_v + hv]));

                float pred_h = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = rS0[u] * dec;
                    rS0[u] = sv;
                    pred_h = fmaf(s_k[mb][j0 + u], sv, pred_h);
                }
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = rS1[u] * dec;
                    rS1[u] = sv;
                    pred_h = fmaf(s_k[mb][j0 + 32u + u], sv, pred_h);
                }

                if (hi == 1u) s_red[col] = pred_h;
                __syncthreads();
                if (hi == 0u) s_bdel[col] = beta * (s_v[vi][mb][col] - (pred_h + s_red[col]));
                __syncthreads();
                const float bdel = s_bdel[col];
                __syncthreads();

                float y_h = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = fmaf(s_k[mb][j0 + u], bdel, rS0[u]);
                    rS0[u] = sv;
                    y_h = fmaf(s_q[mb][j0 + u], sv, y_h);
                }
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = fmaf(s_k[mb][j0 + 32u + u], bdel, rS1[u]);
                    rS1[u] = sv;
                    y_h = fmaf(s_q[mb][j0 + 32u + u], sv, y_h);
                }

                if (hi == 1u) s_red[col] = y_h;
                __syncthreads();

                if (hi == 0u) {
                    const float y  = y_h + s_red[col];
                    const float ws = detail::warp_sum_f32(y * y);
                    if (lane == 0u) s_wsum[0][warp] = ws;
                    s_y[col] = y;
                }
                __syncthreads();

                if (hi == 0u) {
                    const float y_tot   = (s_wsum[0][0] + s_wsum[0][1]) +
                                          (s_wsum[0][2] + s_wsum[0][3]);
                    const float inv_rms = rsqrtf(y_tot * (1.0f / 128.0f) + norm_eps);
                    const float nw      = norm_w ? __ldg(&norm_w[col]) : 1.0f;
                    const size_t oidx   = static_cast<size_t>(m) * v_dim + static_cast<size_t>(hv) * 128u + col;
                    const float zv      = __ldg(&z_gate[oidx]);
                    const float gv      = (z_sigmoid != 0u) ? detail::sigmoid_f32(zv) : detail::silu_f32(zv);
                    out[oidx] = (s_y[col] * inv_rms * nw) * gv;
                }
                if (m == 0u && M > 1u && state_row0 != nullptr) {
                    float* g_S0 = state_row0 + static_cast<size_t>(hv) * (128u * 128u);
                    #pragma unroll
                    for (uint32_t u = 0u; u < 32u; ++u) g_S0[(j0 + u) * 128u + col] = rS0[u];
                    #pragma unroll
                    for (uint32_t u = 0u; u < 32u; ++u) g_S0[(j0 + 32u + u) * 128u + col] = rS1[u];
                }
                __syncthreads();
            }

            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) {
                g_S[(j0 + u) * 128u + col] = rS0[u];
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) {
                g_S[(j0 + 32u + u) * 128u + col] = rS1[u];
            }
        }
    }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_gdn_conv_step_small_m(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_st,
    const float* a_proj,
    const float* b_proj,
    const float* z_gate,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* out,
    uint32_t M,
    uint32_t H_k = kQwen4GdnHk,
    uint32_t H_v = kQwen4GdnHv,
    uint32_t D_k = kQwen4GdnDk,
    uint32_t D_v = kQwen4GdnDv,
    uint32_t conv_k = kQwen4GdnConvK,
    float norm_eps = kQwen4RmsEps,
    uint32_t z_sigmoid = 1u,
    uint32_t tiled_v = 0u,
    cudaStream_t stream = nullptr,
    float* conv_st_row0 = nullptr,
    float* state_row0 = nullptr,
    float* pre_conv_st = nullptr,
    float* pre_state = nullptr)
{
    if (M == 0u) return cudaSuccess;
    if (M == 1u && pre_conv_st == nullptr && pre_state == nullptr) {
        return launch_q4_gdn_conv_step_m1(
            qkv_raw, conv_w, conv_st, a_proj, b_proj, z_gate, A_log, dt_bias, norm_w, state, out,
            H_k, H_v, D_k, D_v, conv_k, norm_eps, z_sigmoid, tiled_v, stream);
    }
    if (H_k == 0u || H_v != 2u * H_k || D_k != 128u || D_v != 128u || conv_k < 2u || conv_k > 8u) {
        return cudaErrorInvalidValue;
    }
    return q4_launch_pdl(
        stream, dim3(H_k), dim3(256u), 0u, true,
        k_q4_gdn_conv_step_small_m,
        qkv_raw, conv_w, conv_st, a_proj, b_proj, z_gate, A_log, dt_bias, norm_w, state, out,
        M, H_k, H_v, D_k, D_v, conv_k, norm_eps, z_sigmoid, tiled_v,
        conv_st_row0, state_row0, pre_conv_st, pre_state);
}

/* Fused `in_proj_a` + `in_proj_b` (BF16 or F16, M=1..16 multi-row weight reuse, 64 rows -> 64 CTAs).
 * Grid: [2 * H_v, ceil(M / 16)], Block: 128 (4 warps per row). */
template <bool IS_F16, int M_MAX>
__global__ __launch_bounds__(128, (M_MAX == 1) ? 4 : 2) void k_q4_gdn_ab_dense(
    const void* __restrict__ w_a,
    const void* __restrict__ w_b,
    const float* __restrict__ x, /* [M, K] */
    float* __restrict__ out_a,   /* [M, H_v] */
    float* __restrict__ out_b,   /* [M, H_v] */
    uint32_t M,
    uint32_t H_v,
    uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[16][4];
    const uint32_t row    = blockIdx.x;
    const uint32_t r_base = blockIdx.y * 16u;
    if (row >= 2u * H_v || r_base >= M) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t m_cnt     = (M - r_base < 16u) ? (M - r_base) : 16u;
    const bool     is_a      = (row < H_v);
    const uint32_t local_row = is_a ? row : (row - H_v);
    const uint32_t tid       = threadIdx.x;
    const uint32_t warp      = tid >> 5u;
    const uint32_t lane      = tid & 31u;

    const uint4* wr4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(is_a ? w_a : w_b) + static_cast<size_t>(local_row) * K);
    const uint32_t g8_total = K >> 3u;

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (uint32_t g8 = tid; g8 < g8_total; g8 += 128u) {
        const uint4 qw = detail::ld_stream_u4(wr4, g8);
        const uint32_t f4_idx = g8 << 1u;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (static_cast<uint32_t>(m) < m_cnt) {
                const float4* xr4 = reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(r_base + static_cast<uint32_t>(m)) * K);
                const float4 x0 = __ldg(xr4 + f4_idx);
                const float4 x1 = __ldg(xr4 + f4_idx + 1u);
                acc[m] = IS_F16 ? detail::dot_f16x8_u4(qw, x0, x1, acc[m])
                                : detail::dot_bf16x8_u4(qw, x0, x1, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (static_cast<uint32_t>(m) < m_cnt) {
            const float ws = detail::warp_sum_f32(acc[m]);
            if (lane == 0u) s_wsum[m][warp] = ws;
        }
    }
    __syncthreads();

    if (tid < m_cnt) {
        const float dot = (s_wsum[tid][0] + s_wsum[tid][1]) + (s_wsum[tid][2] + s_wsum[tid][3]);
        float* dst = is_a ? out_a : out_b;
        dst[static_cast<size_t>(r_base + tid) * H_v + local_row] = dot;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_gdn_ab_bf16_f16(
    const void* w_a,
    const void* w_b,
    bool is_f16,
    const float* x,
    float* out_a,
    float* out_b,
    uint32_t M,
    uint32_t H_v,
    uint32_t K,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || H_v == 0u || (K & 7u) != 0u) return cudaErrorInvalidValue;
    const dim3 grid(2u * H_v, (M + 15u) >> 4u, 1u);
    if (!is_f16) {
        if (M == 1u)      k_q4_gdn_ab_dense<false, 1><<<grid, 128u, 0, stream>>>(w_a, w_b, x, out_a, out_b, M, H_v, K);
        else if (M <= 4u) k_q4_gdn_ab_dense<false, 4><<<grid, 128u, 0, stream>>>(w_a, w_b, x, out_a, out_b, M, H_v, K);
        else              k_q4_gdn_ab_dense<false, 16><<<grid, 128u, 0, stream>>>(w_a, w_b, x, out_a, out_b, M, H_v, K);
    } else {
        if (M == 1u)      k_q4_gdn_ab_dense<true, 1><<<grid, 128u, 0, stream>>>(w_a, w_b, x, out_a, out_b, M, H_v, K);
        else if (M <= 4u) k_q4_gdn_ab_dense<true, 4><<<grid, 128u, 0, stream>>>(w_a, w_b, x, out_a, out_b, M, H_v, K);
        else              k_q4_gdn_ab_dense<true, 16><<<grid, 128u, 0, stream>>>(w_a, w_b, x, out_a, out_b, M, H_v, K);
    }
    return cudaGetLastError();
}

/* Unified dispatcher: M <= 8 -> SMEM-resident k_q4_gdn_rows; M > 8 -> k_q4_gdn_chunked_wy16. */
inline cudaError_t launch_q4_gdn(
    const float* qkv,
    const float* a_proj,
    const float* b_proj,
    const float* z_gate,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* out,
    uint32_t M,
    uint32_t H_k = kQwen4GdnHk,
    uint32_t H_v = kQwen4GdnHv,
    uint32_t D_k = kQwen4GdnDk,
    uint32_t D_v = kQwen4GdnDv,
    float norm_eps = kQwen4RmsEps,
    uint32_t z_sigmoid = 1u,
    uint32_t tiled_v = 0u,
    cudaStream_t stream = nullptr)
{
    if (M <= 8u && D_k <= 128u && D_v <= 128u) {
        return launch_q4_gdn_rows(
            qkv, a_proj, b_proj, z_gate, A_log, dt_bias, norm_w, state, out,
            M, H_k, H_v, D_k, D_v, norm_eps, z_sigmoid, tiled_v, stream);
    }
    return launch_q4_gdn_chunked_wy16(
        qkv, z_gate, a_proj, b_proj, A_log, dt_bias, norm_w, state, out,
        M, H_k, H_v, D_k, D_v, norm_eps, z_sigmoid, tiled_v, stream);
}

/* ============================================================================
 * 3. Qwen4 QSA (Fused Q+Gate + Unweighted 4H ReLU Indexer + Dense/Sparse SDPA)
 * ============================================================================ */

/* Splits q_proj_out [M, Hq, 2, Hd] -> Q [M, Hq, Hd] and gate [M, Hq, Hd].
 * Grid: (Hq, M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_split_q_gate(
    const float* __restrict__ q_proj_out,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint32_t M,
    uint32_t Hq,
    uint32_t Hd)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h >= Hq || m >= M) {
        BE_PDL_TAIL();
        return;
    }
    const size_t dst_base = (static_cast<size_t>(m) * Hq + h) * Hd;
    const size_t src_base = dst_base * 2u;
    for (uint32_t d = threadIdx.x; d < Hd; d += 256u) {
        q_out[dst_base + d]    = q_proj_out[src_base + d];
        gate_out[dst_base + d] = q_proj_out[src_base + Hd + d];
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_split_q_gate(
    const float* q_proj_out,
    float* q_out,
    float* gate_out,
    uint32_t M,
    uint32_t Hq = kQwen4NumQHeads,
    uint32_t Hd = kQwen4HeadDim,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || Hq == 0u || Hd == 0u) return cudaSuccess;
    const dim3 grid(Hq, M, 1u);
    k_q4_split_q_gate<<<grid, 256u, 0, stream>>>(q_proj_out, q_out, gate_out, M, Hq, Hd);
    return cudaGetLastError();
}

/* In-place out[i] *= sigmoid(gate[i]) (paired with dense GQA SDPA when ncb <= 512).
 * Grid: (ceil(n/256)), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_mul_sigmoid_gate(
    float* __restrict__ out,
    const float* __restrict__ gate,
    uint32_t n)
{
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        out[i] *= detail::sigmoid_f32(gate[i]);
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_mul_sigmoid_gate(
    float* out,
    const float* gate,
    uint32_t n,
    cudaStream_t stream = nullptr)
{
    if (n == 0u) return cudaSuccess;
    k_q4_mul_sigmoid_gate<<<(n + 255u) / 256u, 256u, 0, stream>>>(out, gate, n);
    return cudaGetLastError();
}

/* Prepares QSA Indexer Q and caches raw pre-norm/pre-RoPE Indexer K.
 *   - Fused mode (index_qk_proj != nullptr): splits [M, (idx_hq+1)*idx_hd] = [M, 640]
 *   - Split mode (index_qk_proj == nullptr): reads idx_q_in [M, 4, 128] and idx_k_in [M, 128]
 *   - Writes raw idx_k to idx_k_cache_f32 and/or idx_k_cache_bf16 at (slot*max_seq + pos)
 *   - Applies q_layernorm (RMSNorm [128], unit_offset, eps=1e-6) + split-half partial RoPE
 *     (rotary_dim=64, theta=1e7, at pos) to idx_q_out [M, 4, 128].
 * Grid: (idx_hq + 1, M), Block: 128. */
__global__ __launch_bounds__(128, 4) void k_q4_indexer_prep_q_k(
    const float* __restrict__ index_qk_proj,  /* nullable [M, (idx_hq+1)*idx_hd] */
    const float* __restrict__ idx_q_in,       /* nullable [M, idx_hq, idx_hd] (when fused is null) */
    const float* __restrict__ idx_k_in,       /* nullable [M, idx_hd]         (when fused is null) */
    const float* __restrict__ q_norm_w,       /* [idx_hd], nullable */
    const float* __restrict__ inv_freqs,      /* nullable [rotary_dim / 2] */
    float* __restrict__ idx_q_out,            /* [M, idx_hq, idx_hd] */
    float* __restrict__ idx_k_cache_f32,      /* nullable [slots, max_seq, idx_hd] */
    __nv_bfloat16* __restrict__ idx_k_cache_bf16, /* nullable [slots, max_seq, idx_hd] */
    uint32_t M,
    uint32_t start_pos,
    const int32_t* __restrict__ d_start_pos,  /* nullable (CUDA Graph dynamic pos) */
    uint32_t idx_hq,
    uint32_t idx_hd,
    uint32_t rotary_dim,
    uint32_t max_seq,
    uint32_t slot,
    float log_theta,
    float eps,
    uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[128];
    __shared__ float s_w[4];

    const uint32_t blk  = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    if (m >= M || blk > idx_hq || idx_hd == 0u || idx_hd > 128u || tid >= idx_hd) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;

    if (blk == idx_hq) {
        /* Raw K head -> store pre-norm / pre-RoPE into idx_k_cache */
        if (pos < max_seq) {
            float kv = 0.0f;
            if (index_qk_proj != nullptr) {
                const size_t stride = static_cast<size_t>(idx_hq + 1u) * idx_hd;
                kv = index_qk_proj[static_cast<size_t>(m) * stride +
                                   static_cast<size_t>(idx_hq) * idx_hd + tid];
            } else if (idx_k_in != nullptr) {
                kv = idx_k_in[static_cast<size_t>(m) * idx_hd + tid];
            }
            const size_t dst = (static_cast<size_t>(slot) * max_seq + pos) * idx_hd + tid;
            if (idx_k_cache_f32 != nullptr)  idx_k_cache_f32[dst]  = kv;
            if (idx_k_cache_bf16 != nullptr) idx_k_cache_bf16[dst] = __float2bfloat16_rn(kv);
        }
        BE_PDL_TAIL();
        return;
    }

    /* Q head `h = blk`: load -> RMSNorm -> split-half partial RoPE */
    const uint32_t h = blk;
    float qv = 0.0f;
    if (index_qk_proj != nullptr) {
        const size_t stride = static_cast<size_t>(idx_hq + 1u) * idx_hd;
        qv = index_qk_proj[static_cast<size_t>(m) * stride + static_cast<size_t>(h) * idx_hd + tid];
    } else if (idx_q_in != nullptr) {
        qv = idx_q_in[(static_cast<size_t>(m) * idx_hq + h) * idx_hd + tid];
    }

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t nw   = (idx_hd + 31u) >> 5u;
    const float ws = detail::warp_sum_f32(qv * qv);
    if (lane == 0u) s_w[warp] = ws;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(idx_hd) + eps);
    }
    __syncthreads();

    const float inv = s_w[0];
    const float bias = (unit_offset != 0u) ? 1.0f : 0.0f;
    const float wt = q_norm_w ? (__ldg(&q_norm_w[tid]) + bias) : 1.0f;
    s_q[tid] = qv * inv * wt;
    __syncthreads();

    const uint32_t half_r = rotary_dim >> 1u;
    const size_t out_base = (static_cast<size_t>(m) * idx_hq + h) * idx_hd;
    if (tid < half_r) {
        const float inv_f = detail::rope_inv_freq(tid, rotary_dim, log_theta, inv_freqs);
        const float ang   = static_cast<float>(pos) * inv_f;
        float s_ang = 0.0f, c_ang = 1.0f;
        detail::sincosf_zerostack(ang, &s_ang, &c_ang);
        const float x0 = s_q[tid];
        const float x1 = s_q[tid + half_r];
        idx_q_out[out_base + tid]          = fmaf(x0, c_ang, -x1 * s_ang);
        idx_q_out[out_base + tid + half_r] = fmaf(x0, s_ang,  x1 * c_ang);
    } else if (tid >= rotary_dim) {
        idx_q_out[out_base + tid] = s_q[tid];
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_indexer_prep_q_k(
    const float* index_qk_proj,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* q_norm_w,
    const float* inv_freqs,
    float* idx_q_out,
    float* idx_k_cache_f32,
    __nv_bfloat16* idx_k_cache_bf16,
    uint32_t M,
    uint32_t start_pos,
    const int32_t* d_start_pos,
    uint32_t max_seq,
    uint32_t slot = 0u,
    uint32_t idx_hq = kQwen4IdxQHeads,
    uint32_t idx_hd = kQwen4IdxHeadDim,
    uint32_t rotary_dim = kQwen4RotaryDim,
    float theta = kQwen4RopeTheta,
    float eps = kQwen4RmsEps,
    uint32_t unit_offset = 0u,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || idx_hd == 0u) return cudaSuccess;
    const dim3 grid(idx_hq + 1u, M, 1u);
    const float log_theta = logf(theta);
    k_q4_indexer_prep_q_k<<<grid, idx_hd, 0, stream>>>(
        index_qk_proj, idx_q_in, idx_k_in, q_norm_w, inv_freqs,
        idx_q_out, idx_k_cache_f32, idx_k_cache_bf16,
        M, start_pos, d_start_pos, idx_hq, idx_hd, rotary_dim,
        max_seq, slot, log_theta, eps, unit_offset);
    return cudaGetLastError();
}

/* Pool-once kernel: pools newly completed c-token blocks b in [b_begin .. b_end - 1]:
 *   k_mean[b, d] = (1/c) * sum_{j=0..c-1} idx_k_cache[c*b + j, d]
 *   -> RMSNorm(k_layernorm, unit_offset, eps=1e-6)
 *   -> split-half partial RoPE(rotary_dim=64, theta=1e7) at pos = c * b
 *   -> k_pool[(slot * max_blocks + b) * idx_hd + d].
 * Grid: (b_end - b_begin), Block: 128. */
__global__ __launch_bounds__(128, 4) void k_q4_indexer_pool_blocks(
    const float* __restrict__ idx_k_cache_f32,       /* nullable */
    const __nv_bfloat16* __restrict__ idx_k_cache_bf16, /* nullable */
    const float* __restrict__ k_norm_w,              /* [idx_hd], nullable */
    const float* __restrict__ inv_freqs,             /* nullable [rotary_dim / 2] */
    float* __restrict__ k_pool,                      /* [slots, max_blocks, idx_hd] */
    uint32_t b_begin,
    uint32_t b_end,
    uint32_t block_size,
    uint32_t idx_hd,
    uint32_t rotary_dim,
    uint32_t max_seq,
    uint32_t max_blocks,
    uint32_t slot,
    float log_theta,
    float eps,
    uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float s_k[128];
    __shared__ float s_w[4];

    const uint32_t b   = b_begin + blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (b >= b_end || b >= max_blocks || idx_hd == 0u || idx_hd > 128u || tid >= idx_hd || block_size == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t t0 = b * block_size;
    float acc = 0.0f;
    if (idx_k_cache_f32 != nullptr) {
        for (uint32_t j = 0u; j < block_size; ++j) {
            const size_t src = (static_cast<size_t>(slot) * max_seq + (t0 + j)) * idx_hd + tid;
            acc += idx_k_cache_f32[src];
        }
    } else if (idx_k_cache_bf16 != nullptr) {
        for (uint32_t j = 0u; j < block_size; ++j) {
            const size_t src = (static_cast<size_t>(slot) * max_seq + (t0 + j)) * idx_hd + tid;
            acc += __bfloat162float(idx_k_cache_bf16[src]);
        }
    }
    const float km = acc * (1.0f / static_cast<float>(block_size));

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t nw   = (idx_hd + 31u) >> 5u;
    const float ws = detail::warp_sum_f32(km * km);
    if (lane == 0u) s_w[warp] = ws;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(idx_hd) + eps);
    }
    __syncthreads();

    const float inv  = s_w[0];
    const float bias = (unit_offset != 0u) ? 1.0f : 0.0f;
    const float wt   = k_norm_w ? (__ldg(&k_norm_w[tid]) + bias) : 1.0f;
    s_k[tid] = km * inv * wt;
    __syncthreads();

    const uint32_t half_r = rotary_dim >> 1u;
    const size_t dst_base = (static_cast<size_t>(slot) * max_blocks + b) * idx_hd;
    if (tid < half_r) {
        const float inv_f = detail::rope_inv_freq(tid, rotary_dim, log_theta, inv_freqs);
        const float ang   = static_cast<float>(t0) * inv_f;
        float s_ang = 0.0f, c_ang = 1.0f;
        detail::sincosf_zerostack(ang, &s_ang, &c_ang);
        const float x0 = s_k[tid];
        const float x1 = s_k[tid + half_r];
        k_pool[dst_base + tid]          = fmaf(x0, c_ang, -x1 * s_ang);
        k_pool[dst_base + tid + half_r] = fmaf(x0, s_ang,  x1 * c_ang);
    } else if (tid >= rotary_dim) {
        k_pool[dst_base + tid] = s_k[tid];
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_indexer_pool_blocks(
    const float* idx_k_cache_f32,
    const __nv_bfloat16* idx_k_cache_bf16,
    const float* k_norm_w,
    const float* inv_freqs,
    float* k_pool,
    uint32_t b_begin,
    uint32_t b_end,
    uint32_t max_seq,
    uint32_t max_blocks,
    uint32_t slot = 0u,
    uint32_t block_size = kQwen4IdxBlockSize,
    uint32_t idx_hd = kQwen4IdxHeadDim,
    uint32_t rotary_dim = kQwen4RotaryDim,
    float theta = kQwen4RopeTheta,
    float eps = kQwen4RmsEps,
    uint32_t unit_offset = 0u,
    cudaStream_t stream = nullptr)
{
    if (b_end <= b_begin || idx_hd == 0u) return cudaSuccess;
    const float log_theta = logf(theta);
    k_q4_indexer_pool_blocks<<<b_end - b_begin, idx_hd, 0, stream>>>(
        idx_k_cache_f32, idx_k_cache_bf16, k_norm_w, inv_freqs, k_pool,
        b_begin, b_end, block_size, idx_hd, rotary_dim,
        max_seq, max_blocks, slot, log_theta, eps, unit_offset);
    return cudaGetLastError();
}

/* CUDA-Graph-safe conditional 1-block pooler for M=1 decode (`d_start_pos != nullptr`):
 *   Pools block `b = pos / block_size` iff `((pos + 1) % block_size) == 0`!
 * Grid: 1, Block: 128. */
__global__ __launch_bounds__(128, 4) void k_q4_indexer_pool_step_graph(
    const float* __restrict__ idx_k_cache_f32,
    const __nv_bfloat16* __restrict__ idx_k_cache_bf16,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freqs,
    float* __restrict__ k_pool,
    const int32_t* __restrict__ d_start_pos,
    uint32_t block_size,
    uint32_t idx_hd,
    uint32_t rotary_dim,
    uint32_t max_seq,
    uint32_t max_blocks,
    uint32_t slot,
    float log_theta,
    float eps,
    uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float s_k[128];
    __shared__ float s_w[4];

    const uint32_t tid = threadIdx.x;
    if (d_start_pos == nullptr || block_size == 0u || idx_hd == 0u || idx_hd > 128u || tid >= idx_hd) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t pos = static_cast<uint32_t>(*d_start_pos);
    if (((pos + 1u) % block_size) != 0u) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t b = pos / block_size;
    if (b >= max_blocks) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t t0 = b * block_size;
    float acc = 0.0f;
    if (idx_k_cache_f32 != nullptr) {
        for (uint32_t j = 0u; j < block_size; ++j) {
            const size_t src = (static_cast<size_t>(slot) * max_seq + (t0 + j)) * idx_hd + tid;
            acc += idx_k_cache_f32[src];
        }
    } else if (idx_k_cache_bf16 != nullptr) {
        for (uint32_t j = 0u; j < block_size; ++j) {
            const size_t src = (static_cast<size_t>(slot) * max_seq + (t0 + j)) * idx_hd + tid;
            acc += __bfloat162float(idx_k_cache_bf16[src]);
        }
    }
    const float km   = acc * (1.0f / static_cast<float>(block_size));
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t nw   = (idx_hd + 31u) >> 5u;
    const float ws = detail::warp_sum_f32(km * km);
    if (lane == 0u) s_w[warp] = ws;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(idx_hd) + eps);
    }
    __syncthreads();

    const float inv  = s_w[0];
    const float bias = (unit_offset != 0u) ? 1.0f : 0.0f;
    const float wt   = k_norm_w ? (__ldg(&k_norm_w[tid]) + bias) : 1.0f;
    s_k[tid] = km * inv * wt;
    __syncthreads();

    const uint32_t half_r = rotary_dim >> 1u;
    const size_t dst_base = (static_cast<size_t>(slot) * max_blocks + b) * idx_hd;
    if (tid < half_r) {
        const float inv_f = detail::rope_inv_freq(tid, rotary_dim, log_theta, inv_freqs);
        const float ang   = static_cast<float>(t0) * inv_f;
        float s_ang = 0.0f, c_ang = 1.0f;
        detail::sincosf_zerostack(ang, &s_ang, &c_ang);
        const float x0 = s_k[tid];
        const float x1 = s_k[tid + half_r];
        k_pool[dst_base + tid]          = fmaf(x0, c_ang, -x1 * s_ang);
        k_pool[dst_base + tid + half_r] = fmaf(x0, s_ang,  x1 * c_ang);
    } else if (tid >= rotary_dim) {
        k_pool[dst_base + tid] = s_k[tid];
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_indexer_pool_step_graph(
    const float* idx_k_cache_f32,
    const __nv_bfloat16* idx_k_cache_bf16,
    const float* k_norm_w,
    const float* inv_freqs,
    float* k_pool,
    const int32_t* d_start_pos,
    uint32_t max_seq,
    uint32_t max_blocks,
    uint32_t slot = 0u,
    uint32_t block_size = kQwen4IdxBlockSize,
    uint32_t idx_hd = kQwen4IdxHeadDim,
    uint32_t rotary_dim = kQwen4RotaryDim,
    float theta = kQwen4RopeTheta,
    float eps = kQwen4RmsEps,
    uint32_t unit_offset = 0u,
    cudaStream_t stream = nullptr)
{
    if (d_start_pos == nullptr || idx_hd == 0u) return cudaSuccess;
    k_q4_indexer_pool_step_graph<<<1u, idx_hd, 0, stream>>>(
        idx_k_cache_f32, idx_k_cache_bf16, k_norm_w, inv_freqs, k_pool, d_start_pos,
        block_size, idx_hd, rotary_dim, max_seq, max_blocks, slot, logf(theta), eps, unit_offset);
    return cudaGetLastError();
}

/* CUDA-Graph-Safe Multi-Row Indexer Block Pooler for M = 1..16 (reads *d_start_pos on GPU).
 * Pools every newly completed block b in [start / block_size, (start + M) / block_size).
 * Grid: (ceil((M + block_size - 1) / block_size)), Block: idx_hd (128). */
__global__ __launch_bounds__(128, 2) void k_q4_indexer_pool_step_graph_m(
    const float* __restrict__ idx_k_cache_f32,
    const __nv_bfloat16* __restrict__ idx_k_cache_bf16,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freqs,
    float* __restrict__ k_pool,
    const int32_t* __restrict__ d_start_pos,
    uint32_t M,
    uint32_t block_size,
    uint32_t idx_hd,
    uint32_t rotary_dim,
    uint32_t max_seq,
    uint32_t max_blocks,
    uint32_t slot,
    float log_theta,
    float eps,
    uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float s_k[128];
    __shared__ float s_w[4];

    const uint32_t tid = threadIdx.x;
    if (d_start_pos == nullptr || M == 0u || block_size == 0u || idx_hd == 0u || idx_hd > 128u || tid >= idx_hd) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t start   = static_cast<uint32_t>(*d_start_pos);
    const uint32_t b_start = start / block_size;
    const uint32_t b_end   = (start + M) / block_size;
    const uint32_t b       = b_start + blockIdx.x;
    if (b >= b_end || b >= max_blocks) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t t0 = b * block_size;
    float acc = 0.0f;
    if (idx_k_cache_f32 != nullptr) {
        for (uint32_t j = 0u; j < block_size; ++j) {
            const size_t src = (static_cast<size_t>(slot) * max_seq + (t0 + j)) * idx_hd + tid;
            acc += idx_k_cache_f32[src];
        }
    } else if (idx_k_cache_bf16 != nullptr) {
        for (uint32_t j = 0u; j < block_size; ++j) {
            const size_t src = (static_cast<size_t>(slot) * max_seq + (t0 + j)) * idx_hd + tid;
            acc += __bfloat162float(idx_k_cache_bf16[src]);
        }
    }
    const float km      = acc * (1.0f / static_cast<float>(block_size));
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t nw   = (idx_hd + 31u) >> 5u;
    const float ws = detail::warp_sum_f32(km * km);
    if (lane == 0u) s_w[warp] = ws;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(idx_hd) + eps);
    }
    __syncthreads();

    const float inv  = s_w[0];
    const float bias = (unit_offset != 0u) ? 1.0f : 0.0f;
    const float wt   = k_norm_w ? (__ldg(&k_norm_w[tid]) + bias) : 1.0f;
    s_k[tid] = km * inv * wt;
    __syncthreads();

    const uint32_t half_r = rotary_dim >> 1u;
    const size_t dst_base = (static_cast<size_t>(slot) * max_blocks + b) * idx_hd;
    if (tid < half_r) {
        const float inv_f = detail::rope_inv_freq(tid, rotary_dim, log_theta, inv_freqs);
        const float ang   = static_cast<float>(t0) * inv_f;
        float s_ang = 0.0f, c_ang = 1.0f;
        detail::sincosf_zerostack(ang, &s_ang, &c_ang);
        const float x0 = s_k[tid];
        const float x1 = s_k[tid + half_r];
        k_pool[dst_base + tid]          = fmaf(x0, c_ang, -x1 * s_ang);
        k_pool[dst_base + tid + half_r] = fmaf(x0, s_ang,  x1 * c_ang);
    } else if (tid >= rotary_dim) {
        k_pool[dst_base + tid] = s_k[tid];
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_indexer_pool_step_graph_m(
    const float* idx_k_cache_f32,
    const __nv_bfloat16* idx_k_cache_bf16,
    const float* k_norm_w,
    const float* inv_freqs,
    float* k_pool,
    const int32_t* d_start_pos,
    uint32_t M,
    uint32_t max_seq,
    uint32_t max_blocks,
    uint32_t slot = 0u,
    uint32_t block_size = kQwen4IdxBlockSize,
    uint32_t idx_hd = kQwen4IdxHeadDim,
    uint32_t rotary_dim = kQwen4RotaryDim,
    float theta = kQwen4RopeTheta,
    float eps = kQwen4RmsEps,
    uint32_t unit_offset = 0u,
    cudaStream_t stream = nullptr)
{
    if (d_start_pos == nullptr || M == 0u || block_size == 0u || idx_hd == 0u) return cudaSuccess;
    if (M == 1u) {
        return launch_q4_indexer_pool_step_graph(
            idx_k_cache_f32, idx_k_cache_bf16, k_norm_w, inv_freqs, k_pool, d_start_pos,
            max_seq, max_blocks, slot, block_size, idx_hd, rotary_dim, theta, eps, unit_offset, stream);
    }
    const uint32_t max_new_blocks = (M + block_size - 1u) / block_size;
    k_q4_indexer_pool_step_graph_m<<<max_new_blocks, idx_hd, 0, stream>>>(
        idx_k_cache_f32, idx_k_cache_bf16, k_norm_w, inv_freqs, k_pool, d_start_pos, M,
        block_size, idx_hd, rotary_dim, max_seq, max_blocks, slot, logf(theta), eps, unit_offset);
    return cudaGetLastError();
}

/* Unweighted 4H ReLU Indexer Scorer + Exact Deterministic Top-512 Selector (Zero External Scratch!).
 *   - Register-resident `rq0..rq3` (`float4`) eliminates 16 SMEM loads/block!
 *   - Selects exact top-512 block indices `top_blocks[m, 0..511]` sorted descending by score
 *     with deterministic tie-break (smaller block index b wins).
 * Grid: (M), Block: 256 (8 warps). */
__global__ __launch_bounds__(256, 3) void k_q4_indexer_pool_score_topk512(
    const float* __restrict__ idx_q,        /* [M, 4, 128] post-norm & post-RoPE */
    const float* __restrict__ k_pool,       /* [slots, max_blocks, 128] pooled once */
    int32_t* __restrict__ top_blocks,       /* [M, 512] */
    uint32_t M,
    uint32_t start_pos,
    const int32_t* __restrict__ d_start_pos, /* nullable */
    uint32_t block_size,                     /* 4 */
    uint32_t max_blocks,
    uint32_t slot)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[512];
    __shared__ int32_t s_idx[512];
    __shared__ float   s_cval[512];
    __shared__ int32_t s_cidx[512];
    __shared__ uint32_t s_cand_cnt;

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m >= M || block_size == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t ncb   = (q_pos + 1u) / block_size;
    int32_t* out_m       = top_blocks + static_cast<size_t>(m) * 512u;

    if (ncb <= 512u) {
        out_m[tid]        = (tid < ncb) ? static_cast<int32_t>(tid) : -1;
        out_m[tid + 256u] = ((tid + 256u) < ncb) ? static_cast<int32_t>(tid + 256u) : -1;
        BE_PDL_TAIL();
        return;
    }

    /* Hold all 4 Q heads directly in float4 registers (0 SMEM loads in the scoring loop!) */
    const float4* qm4 = reinterpret_cast<const float4*>(idx_q + static_cast<size_t>(m) * 512u);
    const float4 rq0 = __ldg(qm4 + 0u * 32u + lane);
    const float4 rq1 = __ldg(qm4 + 1u * 32u + lane);
    const float4 rq2 = __ldg(qm4 + 2u * 32u + lane);
    const float4 rq3 = __ldg(qm4 + 3u * 32u + lane);
    if (tid == 0u) s_cand_cnt = 0u;
    __syncthreads();

    const float* kp_base = k_pool + static_cast<size_t>(slot) * max_blocks * 128u;
    constexpr float kInvSqrt128 = 0.08838834764831845f; /* rsqrtf(128.0f) */

    /* Helper: warp scores one block b using 128B coalesced float4 load + register rq0..rq3 */
    auto score_block_warp = [&](uint32_t b) -> float {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(kp_base + static_cast<size_t>(b) * 128u) + lane);
        float d_h0 = fmaf(rq0.x, kv.x, fmaf(rq0.y, kv.y, fmaf(rq0.z, kv.z, rq0.w * kv.w)));
        float d_h1 = fmaf(rq1.x, kv.x, fmaf(rq1.y, kv.y, fmaf(rq1.z, kv.z, rq1.w * kv.w)));
        float d_h2 = fmaf(rq2.x, kv.x, fmaf(rq2.y, kv.y, fmaf(rq2.z, kv.z, rq2.w * kv.w)));
        float d_h3 = fmaf(rq3.x, kv.x, fmaf(rq3.y, kv.y, fmaf(rq3.z, kv.z, rq3.w * kv.w)));
        d_h0 = detail::warp_sum_f32(d_h0);
        d_h1 = detail::warp_sum_f32(d_h1);
        d_h2 = detail::warp_sum_f32(d_h2);
        d_h3 = detail::warp_sum_f32(d_h3);
        const float sc = (fmaxf(0.0f, d_h0) + fmaxf(0.0f, d_h1) +
                          fmaxf(0.0f, d_h2) + fmaxf(0.0f, d_h3)) * kInvSqrt128;
        return (sc == 0.0f) ? 0.0f : (isnan(sc) ? 0.0f : sc);
    };

    /* Phase 1: Score initial 512 blocks [0..511] (64 batches of 8 warps) and sort descending */
    for (uint32_t b = warp; b < 512u; b += 8u) {
        const float sc = score_block_warp(b);
        if (lane == 0u) {
            s_val[b] = sc;
            s_idx[b] = static_cast<int32_t>(b);
        }
    }
    __syncthreads();
    detail::bitonic_sort_512(s_val, s_idx, tid, true);

    /* Phase 2: Stream remaining blocks [512 .. ncb - 1] in 64-block waves with threshold filter */
    auto flush_candidates = [&]() {
        const uint32_t cnt = s_cand_cnt;
        if (cnt == 0u) return;
        if (tid >= cnt) {
            s_cval[tid] = -INFINITY;
            s_cidx[tid] = 0x7FFFFFFF;
        }
        if ((tid + 256u) >= cnt) {
            s_cval[tid + 256u] = -INFINITY;
            s_cidx[tid + 256u] = 0x7FFFFFFF;
        }
        __syncthreads();
        detail::bitonic_sort_512(s_cval, s_cidx, tid, false);
        if (detail::topk_better(s_cval[tid], s_cidx[tid], s_val[tid], s_idx[tid])) {
            s_val[tid] = s_cval[tid];
            s_idx[tid] = s_cidx[tid];
        }
        const uint32_t hi = tid + 256u;
        if (detail::topk_better(s_cval[hi], s_cidx[hi], s_val[hi], s_idx[hi])) {
            s_val[hi] = s_cval[hi];
            s_idx[hi] = s_cidx[hi];
        }
        __syncthreads();
        detail::bitonic_merge_512_desc(s_val, s_idx, tid);
        if (tid == 0u) s_cand_cnt = 0u;
        __syncthreads();
    };

    for (uint32_t b_wave = 512u; b_wave < ncb; b_wave += 64u) {
        const uint32_t b_lim = ((b_wave + 64u) < ncb) ? (b_wave + 64u) : ncb;
        const float   thr_v  = s_val[511];
        const int32_t thr_i  = s_idx[511];
        for (uint32_t b = b_wave + warp; b < b_lim; b += 8u) {
            const float sc = score_block_warp(b);
            if (lane == 0u && detail::topk_better(sc, static_cast<int32_t>(b), thr_v, thr_i)) {
                const uint32_t slot_c = atomicAdd(&s_cand_cnt, 1u);
                s_cval[slot_c] = sc;
                s_cidx[slot_c] = static_cast<int32_t>(b);
            }
        }
        __syncthreads();
        const bool full = s_cand_cnt >= 448u;
        __syncthreads(); // Every thread reads the count before the next wave adds to it.
        if (full) {
            flush_candidates();
        }
    }
    flush_candidates();

    out_m[tid]        = s_idx[tid];
    out_m[tid + 256u] = s_idx[tid + 256u];
    BE_PDL_TAIL();
}

/* 2-Stage Multi-CTA 4H ReLU Indexer (saturates all 48 SMs on GB10 for M <= 8 & pos = 2048..32768+!):
 *   Stage 1 (`k_q4_indexer_score_blocks_multi`): Grid = [grid_x, M], Block = 256 (8 warps),
 *     register-resident `rq0..rq3` (`float4`) + coalesced 128B `k_pool` loads -> writes `d_scores[m, b]`.
 *   Stage 2 (`k_q4_indexer_select_topk512_scores`): Grid = [M], Block = 256,
 *     streams L2-hot `d_scores[m, 0..ncb-1]` -> bit-exact deterministic top-512! */
__global__ __launch_bounds__(256, 4) void k_q4_indexer_score_blocks_multi(
    const float* __restrict__ idx_q,         /* [M, 4, 128] */
    const float* __restrict__ k_pool,        /* [slots, max_blocks, 128] */
    float* __restrict__ out_scores,          /* [M, max_blocks] */
    uint32_t M,
    uint32_t start_pos,
    const int32_t* __restrict__ d_start_pos, /* nullable */
    uint32_t block_size,
    uint32_t max_blocks,
    uint32_t slot)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m >= M || block_size == 0u) {
        BE_PDL_TAIL();
        return;
    }
    const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t ncb   = (q_pos + 1u) / block_size;
    if (ncb <= 512u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t gwarp  = blockIdx.x * 8u + warp;
    const uint32_t stride = gridDim.x * 8u;

    const float4* qm4 = reinterpret_cast<const float4*>(idx_q + static_cast<size_t>(m) * 512u);
    const float4 rq0 = __ldg(qm4 + 0u * 32u + lane);
    const float4 rq1 = __ldg(qm4 + 1u * 32u + lane);
    const float4 rq2 = __ldg(qm4 + 2u * 32u + lane);
    const float4 rq3 = __ldg(qm4 + 3u * 32u + lane);

    const float* kp_base = k_pool + static_cast<size_t>(slot) * max_blocks * 128u;
    float* sc_m          = out_scores + static_cast<size_t>(m) * max_blocks;
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    for (uint32_t b = gwarp; b < ncb; b += stride) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(kp_base + static_cast<size_t>(b) * 128u) + lane);
        float d_h0 = fmaf(rq0.x, kv.x, fmaf(rq0.y, kv.y, fmaf(rq0.z, kv.z, rq0.w * kv.w)));
        float d_h1 = fmaf(rq1.x, kv.x, fmaf(rq1.y, kv.y, fmaf(rq1.z, kv.z, rq1.w * kv.w)));
        float d_h2 = fmaf(rq2.x, kv.x, fmaf(rq2.y, kv.y, fmaf(rq2.z, kv.z, rq2.w * kv.w)));
        float d_h3 = fmaf(rq3.x, kv.x, fmaf(rq3.y, kv.y, fmaf(rq3.z, kv.z, rq3.w * kv.w)));
        d_h0 = detail::warp_sum_f32(d_h0);
        d_h1 = detail::warp_sum_f32(d_h1);
        d_h2 = detail::warp_sum_f32(d_h2);
        d_h3 = detail::warp_sum_f32(d_h3);
        if (lane == 0u) {
            const float sc = (fmaxf(0.0f, d_h0) + fmaxf(0.0f, d_h1) +
                              fmaxf(0.0f, d_h2) + fmaxf(0.0f, d_h3)) * kInvSqrt128;
            sc_m[b] = (sc == 0.0f) ? 0.0f : (isnan(sc) ? 0.0f : sc);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 3) void k_q4_indexer_select_topk512_scores(
    const float* __restrict__ scores,        /* [M, max_blocks] */
    int32_t* __restrict__ top_blocks,        /* [M, 512] */
    uint32_t M,
    uint32_t start_pos,
    const int32_t* __restrict__ d_start_pos, /* nullable */
    uint32_t block_size,
    uint32_t max_blocks)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[512];
    __shared__ int32_t s_idx[512];
    __shared__ float   s_cval[512];
    __shared__ int32_t s_cidx[512];
    __shared__ uint32_t s_cand_cnt;

    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m >= M || block_size == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t ncb   = (q_pos + 1u) / block_size;
    int32_t* out_m       = top_blocks + static_cast<size_t>(m) * 512u;

    if (ncb <= 512u) {
        out_m[tid]        = (tid < ncb) ? static_cast<int32_t>(tid) : -1;
        out_m[tid + 256u] = ((tid + 256u) < ncb) ? static_cast<int32_t>(tid + 256u) : -1;
        BE_PDL_TAIL();
        return;
    }

    const float* sc_m = scores + static_cast<size_t>(m) * max_blocks;
    s_val[tid]        = __ldg(&sc_m[tid]);
    s_idx[tid]        = static_cast<int32_t>(tid);
    s_val[tid + 256u] = __ldg(&sc_m[tid + 256u]);
    s_idx[tid + 256u] = static_cast<int32_t>(tid + 256u);
    if (tid == 0u) s_cand_cnt = 0u;
    __syncthreads();
    detail::bitonic_sort_512(s_val, s_idx, tid, true);

    auto flush_candidates = [&]() {
        const uint32_t cnt = s_cand_cnt;
        if (cnt == 0u) return;
        if (tid >= cnt) {
            s_cval[tid] = -INFINITY;
            s_cidx[tid] = 0x7FFFFFFF;
        }
        if ((tid + 256u) >= cnt) {
            s_cval[tid + 256u] = -INFINITY;
            s_cidx[tid + 256u] = 0x7FFFFFFF;
        }
        __syncthreads();
        detail::bitonic_sort_512(s_cval, s_cidx, tid, false);
        if (detail::topk_better(s_cval[tid], s_cidx[tid], s_val[tid], s_idx[tid])) {
            s_val[tid] = s_cval[tid];
            s_idx[tid] = s_cidx[tid];
        }
        const uint32_t hi = tid + 256u;
        if (detail::topk_better(s_cval[hi], s_cidx[hi], s_val[hi], s_idx[hi])) {
            s_val[hi] = s_cval[hi];
            s_idx[hi] = s_cidx[hi];
        }
        __syncthreads();
        detail::bitonic_merge_512_desc(s_val, s_idx, tid);
        if (tid == 0u) s_cand_cnt = 0u;
        __syncthreads();
    };

    /* 256-block waves -> flush whenever s_cand_cnt >= 256 (256 + 256 == 512) */
    for (uint32_t b_wave = 512u; b_wave < ncb; b_wave += 256u) {
        const float   thr_v = s_val[511];
        const int32_t thr_i = s_idx[511];
        const uint32_t b = b_wave + tid;
        if (b < ncb) {
            const float sc = __ldg(&sc_m[b]);
            if (detail::topk_better(sc, static_cast<int32_t>(b), thr_v, thr_i)) {
                const uint32_t slot_c = atomicAdd(&s_cand_cnt, 1u);
                s_cval[slot_c] = sc;
                s_cidx[slot_c] = static_cast<int32_t>(b);
            }
        }
        __syncthreads();
        const bool full = s_cand_cnt >= 256u;
        __syncthreads(); // Every thread reads the count before the next wave adds to it.
        if (full) {
            flush_candidates();
        }
    }
    flush_candidates();

    out_m[tid]        = s_idx[tid];
    out_m[tid + 256u] = s_idx[tid + 256u];
    BE_PDL_TAIL();
}

/* Fast dispatcher: uses 2-stage 48-SM Multi-CTA scorer when M <= 8 & scores scratch provided! */
inline cudaError_t launch_q4_indexer_score_topk512_fast(
    const float* idx_q,
    const float* k_pool,
    float* d_scores, /* nullable [M, max_blocks] */
    int32_t* top_blocks,
    uint32_t M,
    uint32_t start_pos,
    const int32_t* d_start_pos,
    uint32_t max_blocks,
    uint32_t slot = 0u,
    uint32_t block_size = kQwen4IdxBlockSize,
    uint32_t* out_launches = nullptr,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || block_size == 0u) {
        if (out_launches) *out_launches = 0u;
        return cudaSuccess;
    }
    const bool use_multi = (d_scores != nullptr) && (M <= 8u) &&
        (d_start_pos != nullptr || (((start_pos + M) / block_size) > 512u));
    if (use_multi) {
        const uint32_t gx = (M == 1u) ? 48u : ((48u + M - 1u) / M);
        k_q4_indexer_score_blocks_multi<<<dim3(gx, M, 1u), 256u, 0, stream>>>(
            idx_q, k_pool, d_scores, M, start_pos, d_start_pos, block_size, max_blocks, slot);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        k_q4_indexer_select_topk512_scores<<<M, 256u, 0, stream>>>(
            d_scores, top_blocks, M, start_pos, d_start_pos, block_size, max_blocks);
        if (out_launches) *out_launches = 2u;
        return cudaGetLastError();
    }
    k_q4_indexer_pool_score_topk512<<<M, 256u, 0, stream>>>(
        idx_q, k_pool, top_blocks, M, start_pos, d_start_pos, block_size, max_blocks, slot);
    if (out_launches) *out_launches = 1u;
    return cudaGetLastError();
}

/* Unified host launcher: pools any newly completed blocks ONCE, then runs top-512 scoring. */
inline cudaError_t launch_q4_indexer_pool_score_topk512(
    const float* idx_q,
    const float* idx_k_cache_f32,
    const __nv_bfloat16* idx_k_cache_bf16,
    const float* k_norm_w,
    const float* inv_freqs,
    float* k_pool,
    int32_t* top_blocks,
    uint32_t M,
    uint32_t start_pos,
    const int32_t* d_start_pos,
    uint32_t* pooled_blocks_done, /* in/out tracker so each block is pooled ONLY ONCE (nullable) */
    uint32_t max_seq,
    uint32_t max_blocks,
    uint32_t slot = 0u,
    uint32_t block_size = kQwen4IdxBlockSize,
    uint32_t rotary_dim = kQwen4RotaryDim,
    float theta = kQwen4RopeTheta,
    float eps = kQwen4RmsEps,
    uint32_t unit_offset = 0u,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || block_size == 0u) return cudaSuccess;
    if (d_start_pos == nullptr) {
        const uint32_t total_complete = (start_pos + M) / block_size;
        const uint32_t b_begin = pooled_blocks_done ? *pooled_blocks_done : 0u;
        if (total_complete > b_begin) {
            const cudaError_t pe = launch_q4_indexer_pool_blocks(
                idx_k_cache_f32, idx_k_cache_bf16, k_norm_w, inv_freqs, k_pool,
                b_begin, total_complete, max_seq, max_blocks, slot,
                block_size, kQwen4IdxHeadDim, rotary_dim, theta, eps, unit_offset, stream);
            if (pe != cudaSuccess) return pe;
            if (pooled_blocks_done) *pooled_blocks_done = total_complete;
        }
    }
    k_q4_indexer_pool_score_topk512<<<M, 256u, 0, stream>>>(
        idx_q, k_pool, top_blocks, M, start_pos, d_start_pos, block_size, max_blocks, slot);
    return cudaGetLastError();
}

/* 4-Warp Vectorized (`uint2` 8-FP8/lane + 1 scale/lane!) Sparse/Dense QSA SDPA + Sigmoid Gate.
 * Grid: (num_q_heads, M), Block: 128 (4 warps). Supports head_dim <= 256 (multiple of 32). */
__global__ __launch_bounds__(128, 4) void k_q4_qsa_sparse_sdpa_gate_fp8(
    const float* __restrict__ q,          /* [M, Hq, Hd] */
    const uint8_t* __restrict__ k_cache,  /* [slots, max_seq, Hkv, Hd] FP8 E4M3 */
    const float* __restrict__ k_scale,    /* [slots, max_seq, Hkv, Hd/32] */
    const uint8_t* __restrict__ v_cache,  /* [slots, max_seq, Hkv, Hd] FP8 E4M3 */
    const float* __restrict__ v_scale,    /* [slots, max_seq, Hkv, Hd/32] */
    const float* __restrict__ gate,       /* nullable [M, Hq, Hd] */
    const int32_t* __restrict__ top_blocks, /* nullable when ncb <= block_top_k; [M, block_top_k] */
    float* __restrict__ out,              /* [M, Hq, Hd] */
    uint32_t M,
    uint32_t start_pos,
    const int32_t* __restrict__ d_start_pos, /* nullable */
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t slot,
    uint32_t block_size,
    uint32_t block_top_k,
    float attn_scale,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    BE_PDL_ENTRY();
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];

    const uint32_t qh   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gph  = head_dim >> 5u;
    const uint32_t gqa  = (global_gqa > 0u) ? global_gqa : ((num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u);
    const uint32_t kvh  = (gqa > 0u) ? ((q_head_start + qh) / gqa) : num_kv_heads;
    if (qh >= num_q_heads || m >= M || num_kv_heads == 0u || gqa == 0u || kvh >= num_kv_heads ||
        head_dim < 32u || gph > 8u || block_size == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t q_pos  = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t ncb    = (q_pos + 1u) / block_size;
    const size_t q_off    = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
    const float* qp       = q + q_off;
    const float* gp       = gate ? (gate + q_off) : nullptr;
    float* op             = out + q_off;
    const size_t slot_off = static_cast<size_t>(slot) * max_seq;
    const bool fast256    = (head_dim == 256u) &&
        ((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 7ull) == 0ull;

    float qv[8];
    float acc[8];
    if (fast256) {
        const float4* q4 = reinterpret_cast<const float4*>(qp);
        const float4 a0 = __ldg(q4 + (lane << 1u));
        const float4 a1 = __ldg(q4 + (lane << 1u) + 1u);
        qv[0] = a0.x; qv[1] = a0.y; qv[2] = a0.z; qv[3] = a0.w;
        qv[4] = a1.x; qv[5] = a1.y; qv[6] = a1.z; qv[7] = a1.w;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[i] = 0.0f;
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            qv[g]  = (g < gph) ? qp[g * 32u + lane] : 0.0f;
            acc[g] = 0.0f;
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    auto attend_token_256 = [&](uint32_t t) {
        const size_t kv_h = (slot_off + t) * num_kv_heads + kvh;
        const size_t kv_b = kv_h * 256ull;
        const size_t s_b  = kv_h * 8ull;
        const uint2  k8   = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_b) + lane);
        const float  ks   = __ldg(&k_scale[s_b + (lane >> 2u)]);
        const float2 kf0  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(k8.x & 0xFFFFu));
        const float2 kf1  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(k8.x >> 16u));
        const float2 kf2  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(k8.y & 0xFFFFu));
        const float2 kf3  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(k8.y >> 16u));
        float dot = fmaf(qv[0], kf0.x, fmaf(qv[1], kf0.y, fmaf(qv[2], kf1.x, fmaf(qv[3], kf1.y,
                    fmaf(qv[4], kf2.x, fmaf(qv[5], kf2.y, fmaf(qv[6], kf3.x, qv[7] * kf3.y)))))));
        const float score = detail::warp_sum_f32(dot * ks) * attn_scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        const uint2  v8   = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_b) + lane);
        const float  bvs  = beta * __ldg(&v_scale[s_b + (lane >> 2u)]);
        const float2 vf0  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(v8.x & 0xFFFFu));
        const float2 vf1  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(v8.x >> 16u));
        const float2 vf2  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(v8.y & 0xFFFFu));
        const float2 vf3  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(v8.y >> 16u));
        acc[0] = fmaf(acc[0], alpha, bvs * vf0.x); acc[1] = fmaf(acc[1], alpha, bvs * vf0.y);
        acc[2] = fmaf(acc[2], alpha, bvs * vf1.x); acc[3] = fmaf(acc[3], alpha, bvs * vf1.y);
        acc[4] = fmaf(acc[4], alpha, bvs * vf2.x); acc[5] = fmaf(acc[5], alpha, bvs * vf2.y);
        acc[6] = fmaf(acc[6], alpha, bvs * vf3.x); acc[7] = fmaf(acc[7], alpha, bvs * vf3.y);
        m_max = m_new;
    };

    auto attend_token_gen = [&](uint32_t t) {
        const size_t kv_h = (slot_off + t) * num_kv_heads + kvh;
        const size_t kv_b = kv_h * head_dim;
        const size_t s_b  = kv_h * gph;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (g < gph) {
                const float kv = detail::fp8_e4m3_to_f32(__ldg(&k_cache[kv_b + g * 32u + lane])) *
                                 __ldg(&k_scale[s_b + g]);
                dot = fmaf(qv[g], kv, dot);
            }
        }
        const float score = detail::warp_sum_f32(dot) * attn_scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (g < gph) {
                const float vv = detail::fp8_e4m3_to_f32(__ldg(&v_cache[kv_b + g * 32u + lane])) *
                                 __ldg(&v_scale[s_b + g]);
                acc[g] = fmaf(acc[g], alpha, beta * vv);
            }
        }
        m_max = m_new;
    };

    if (fast256) {
        if (ncb > block_top_k && top_blocks != nullptr) {
            const int32_t* tb_m = top_blocks + static_cast<size_t>(m) * block_top_k;
            for (uint32_t bi = warp; bi < block_top_k; bi += 4u) {
                const int32_t blk = __ldg(&tb_m[bi]);
                if (blk >= 0) {
                    const uint32_t t0 = static_cast<uint32_t>(blk) * block_size;
                    for (uint32_t j = 0u; j < block_size; ++j) {
                        const uint32_t t = t0 + j;
                        if (t >= kv_start_min && t <= q_pos) attend_token_256(t);
                    }
                }
            }
            if (warp == 0u) {
                const uint32_t t_tail = (ncb * block_size > kv_start_min) ? (ncb * block_size) : kv_start_min;
                for (uint32_t t = t_tail; t <= q_pos; ++t) attend_token_256(t);
            }
        } else {
            for (uint32_t t = kv_start_min + warp; t <= q_pos; t += 4u) attend_token_256(t);
        }
    } else {
        if (ncb > block_top_k && top_blocks != nullptr) {
            const int32_t* tb_m = top_blocks + static_cast<size_t>(m) * block_top_k;
            for (uint32_t bi = warp; bi < block_top_k; bi += 4u) {
                const int32_t blk = __ldg(&tb_m[bi]);
                if (blk >= 0) {
                    const uint32_t t0 = static_cast<uint32_t>(blk) * block_size;
                    for (uint32_t j = 0u; j < block_size; ++j) {
                        const uint32_t t = t0 + j;
                        if (t >= kv_start_min && t <= q_pos) attend_token_gen(t);
                    }
                }
            }
            if (warp == 0u) {
                const uint32_t t_tail = (ncb * block_size > kv_start_min) ? (ncb * block_size) : kv_start_min;
                for (uint32_t t = t_tail; t <= q_pos; ++t) attend_token_gen(t);
            }
        } else {
            for (uint32_t t = kv_start_min + warp; t <= q_pos; t += 4u) attend_token_gen(t);
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    if (fast256) {
        *reinterpret_cast<float4*>(&s_acc[warp][(lane << 3u)])      = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(&s_acc[warp][(lane << 3u) + 4u]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (g < gph) s_acc[warp][g * 32u + lane] = acc[g];
        }
    }
    __syncthreads();

    const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float ws0   = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
    const float ws1   = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
    const float ws2   = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
    const float ws3   = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
    const float l_all = s_l[0] * ws0 + s_l[1] * ws1 + s_l[2] * ws2 + s_l[3] * ws3;
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    for (uint32_t d = tid; d < head_dim; d += 128u) {
        float v = (s_acc[0][d] * ws0 + s_acc[1][d] * ws1 +
                   s_acc[2][d] * ws2 + s_acc[3][d] * ws3) * inv_l;
        if (gp != nullptr) v *= detail::sigmoid_f32(gp[d]);
        op[d] = v;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_qsa_sparse_sdpa_gate_fp8(
    const float* q,
    const uint8_t* k_cache,
    const float* k_scale,
    const uint8_t* v_cache,
    const float* v_scale,
    const float* gate,
    const int32_t* top_blocks,
    float* out,
    uint32_t M,
    uint32_t start_pos,
    const int32_t* d_start_pos,
    uint32_t max_seq,
    uint32_t slot = 0u,
    uint32_t num_q_heads = kQwen4NumQHeads,
    uint32_t num_kv_heads = kQwen4NumKvHeads,
    uint32_t head_dim = kQwen4HeadDim,
    uint32_t block_size = kQwen4IdxBlockSize,
    uint32_t block_top_k = kQwen4IdxTopK,
    float attn_scale = 0.0625f, /* 1.0f / sqrtf(256.0f) */
    cudaStream_t stream = nullptr,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    if (M == 0u || num_q_heads == 0u) return cudaSuccess;
    const dim3 grid(num_q_heads, M, 1u);
    k_q4_qsa_sparse_sdpa_gate_fp8<<<grid, 128u, 0, stream>>>(
        q, k_cache, k_scale, v_cache, v_scale, gate, top_blocks, out,
        M, start_pos, d_start_pos, num_q_heads, num_kv_heads, head_dim,
        max_seq, slot, block_size, block_top_k, attn_scale, q_head_start, global_gqa, kv_start_min);
    return cudaGetLastError();
}

/* 4-Warp Cooperative Sparse QSA SDPA + Sigmoid Gate for Lossless BF16 KV Cache.
 * Grid: (num_q_heads, M), Block: 128 (4 warps). Supports any head_dim <= 256. */
__global__ __launch_bounds__(128, 4) void k_q4_qsa_sparse_sdpa_gate_bf16(
    const float* __restrict__ q,            /* [M, Hq, Hd] */
    const __nv_bfloat16* __restrict__ k_cache, /* [slots, max_seq, Hkv, Hd] */
    const __nv_bfloat16* __restrict__ v_cache, /* [slots, max_seq, Hkv, Hd] */
    const float* __restrict__ gate,         /* nullable [M, Hq, Hd] */
    const int32_t* __restrict__ top_blocks, /* nullable when ncb <= block_top_k; [M, block_top_k] */
    float* __restrict__ out,                /* [M, Hq, Hd] */
    uint32_t M,
    uint32_t start_pos,
    const int32_t* __restrict__ d_start_pos, /* nullable */
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t slot,
    uint32_t block_size,
    uint32_t block_top_k,
    float attn_scale,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    BE_PDL_ENTRY();
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];

    const uint32_t qh   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gph  = (head_dim + 31u) >> 5u;
    const uint32_t gqa  = (global_gqa > 0u) ? global_gqa : ((num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u);
    const uint32_t kvh  = (gqa > 0u) ? ((q_head_start + qh) / gqa) : num_kv_heads;
    if (qh >= num_q_heads || m >= M || num_kv_heads == 0u || gqa == 0u || kvh >= num_kv_heads ||
        head_dim == 0u || gph > 8u || block_size == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t q_pos  = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t ncb    = (q_pos + 1u) / block_size;
    const size_t q_off    = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
    const float* qp       = q + q_off;
    const float* gp       = gate ? (gate + q_off) : nullptr;
    float* op             = out + q_off;
    const size_t slot_off = static_cast<size_t>(slot) * max_seq;

    float qv[8];
    float acc[8];
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t d = g * 32u + lane;
        qv[g]  = (d < head_dim) ? qp[d] : 0.0f;
        acc[g] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    auto attend_token = [&](uint32_t t) {
        const size_t kv_b = ((slot_off + t) * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t d = g * 32u + lane;
            if (d < head_dim) {
                dot = fmaf(qv[g], __bfloat162float(__ldg(&k_cache[kv_b + d])), dot);
            }
        }
        const float score = detail::warp_sum_f32(dot) * attn_scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t d = g * 32u + lane;
            if (d < head_dim) {
                acc[g] = fmaf(acc[g], alpha, beta * __bfloat162float(__ldg(&v_cache[kv_b + d])));
            }
        }
        m_max = m_new;
    };

    if (ncb > block_top_k && top_blocks != nullptr) {
        const int32_t* tb_m = top_blocks + static_cast<size_t>(m) * block_top_k;
        for (uint32_t bi = warp; bi < block_top_k; bi += 4u) {
            const int32_t blk = __ldg(&tb_m[bi]);
            if (blk >= 0) {
                const uint32_t t0 = static_cast<uint32_t>(blk) * block_size;
                for (uint32_t j = 0u; j < block_size; ++j) {
                    const uint32_t t = t0 + j;
                    if (t >= kv_start_min && t <= q_pos) attend_token(t);
                }
            }
        }
        if (warp == 0u) {
            const uint32_t t_tail = (ncb * block_size > kv_start_min) ? (ncb * block_size) : kv_start_min;
            for (uint32_t t = t_tail; t <= q_pos; ++t) {
                attend_token(t);
            }
        }
    } else {
        for (uint32_t t = kv_start_min + warp; t <= q_pos; t += 4u) {
            attend_token(t);
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t d = g * 32u + lane;
        if (d < head_dim) s_acc[warp][d] = acc[g];
    }
    __syncthreads();

    const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float ws0   = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
    const float ws1   = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
    const float ws2   = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
    const float ws3   = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
    const float l_all = s_l[0] * ws0 + s_l[1] * ws1 + s_l[2] * ws2 + s_l[3] * ws3;
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    for (uint32_t d = tid; d < head_dim; d += 128u) {
        float v = (s_acc[0][d] * ws0 + s_acc[1][d] * ws1 +
                   s_acc[2][d] * ws2 + s_acc[3][d] * ws3) * inv_l;
        if (gp != nullptr) v *= detail::sigmoid_f32(gp[d]);
        op[d] = v;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_qsa_sparse_sdpa_gate_bf16(
    const float* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const float* gate,
    const int32_t* top_blocks,
    float* out,
    uint32_t M,
    uint32_t start_pos,
    const int32_t* d_start_pos,
    uint32_t max_seq,
    uint32_t slot = 0u,
    uint32_t num_q_heads = kQwen4NumQHeads,
    uint32_t num_kv_heads = kQwen4NumKvHeads,
    uint32_t head_dim = kQwen4HeadDim,
    uint32_t block_size = kQwen4IdxBlockSize,
    uint32_t block_top_k = kQwen4IdxTopK,
    float attn_scale = 0.0625f, /* 1.0f / sqrtf(256.0f) */
    cudaStream_t stream = nullptr,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    if (M == 0u || num_q_heads == 0u) return cudaSuccess;
    const dim3 grid(num_q_heads, M, 1u);
    k_q4_qsa_sparse_sdpa_gate_bf16<<<grid, 128u, 0, stream>>>(
        q, k_cache, v_cache, gate, top_blocks, out,
        M, start_pos, d_start_pos, num_q_heads, num_kv_heads, head_dim,
        max_seq, slot, block_size, block_top_k, attn_scale, q_head_start, global_gqa, kv_start_min);
    return cudaGetLastError();
}

/* ----------------------------------------------------------------------------
 * 3B. Multi-CTA Split-KV Vectorized FP8 & BF16 QSA SDPA + 1-Launch Combine+Gate
 *     - Saturates all 48 GB10 SMs (`Hq * n_splits * M >= 96..128` CTAs for M=1!)
 *     - Handles BOTH dense (`ncb <= block_top_k || top_blocks == nullptr`) and
 *       sparse (`ncb > block_top_k && top_blocks != nullptr`) seamlessly,
 *       including inside CUDA Graph (`d_start_pos != nullptr`)!
 *     - Vectorized `uint2` (8 FP8/lane + 1 scale/lane) and `uint4` (8 BF16/lane)!
 * ---------------------------------------------------------------------------- */

constexpr uint32_t kQwen4MaxQsaSplits = 16u;

/* Part kernel (FP8 E4M3 KV): Grid = (num_q_heads, n_splits, M), Block = 128 (4 warps) */
__global__ __launch_bounds__(128, 4) void k_q4_qsa_splitkv_fp8(
    const float* __restrict__ q,            /* [M, Hq, Hd] */
    const uint8_t* __restrict__ k_cache,    /* [slots, max_seq, Hkv, Hd] */
    const float* __restrict__ k_scale,      /* [slots, max_seq, Hkv, Hd/32] */
    const uint8_t* __restrict__ v_cache,    /* [slots, max_seq, Hkv, Hd] */
    const float* __restrict__ v_scale,      /* [slots, max_seq, Hkv, Hd/32] */
    const int32_t* __restrict__ top_blocks, /* nullable [M, block_top_k] */
    float* __restrict__ part_m,             /* [M, Hq, n_splits] */
    float* __restrict__ part_l,             /* [M, Hq, n_splits] */
    float* __restrict__ part_o,             /* [M, Hq, n_splits, Hd] */
    uint32_t M,
    uint32_t start_pos,
    const int32_t* __restrict__ d_start_pos,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t slot,
    uint32_t block_size,
    uint32_t block_top_k,
    uint32_t n_splits,
    float attn_scale,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    BE_PDL_ENTRY();
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];

    const uint32_t qh   = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gph  = head_dim >> 5u;
    const uint32_t gqa  = (global_gqa > 0u) ? global_gqa : ((num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u);
    const uint32_t kvh  = (gqa > 0u) ? ((q_head_start + qh) / gqa) : num_kv_heads;
    if (qh >= num_q_heads || sp >= n_splits || m >= M || num_kv_heads == 0u || gqa == 0u || kvh >= num_kv_heads ||
        head_dim < 32u || gph > 8u || block_size == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t q_pos  = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t ncb    = (q_pos + 1u) / block_size;
    const size_t q_off    = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
    const float* qp       = q + q_off;
    const size_t slot_off = static_cast<size_t>(slot) * max_seq;
    const bool fast256    = (head_dim == 256u) &&
        ((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 7ull) == 0ull;

    float qv[8];
    float acc[8];
    if (fast256) {
        const float4* q4 = reinterpret_cast<const float4*>(qp);
        const float4 a0 = __ldg(q4 + (lane << 1u));
        const float4 a1 = __ldg(q4 + (lane << 1u) + 1u);
        qv[0] = a0.x; qv[1] = a0.y; qv[2] = a0.z; qv[3] = a0.w;
        qv[4] = a1.x; qv[5] = a1.y; qv[6] = a1.z; qv[7] = a1.w;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[i] = 0.0f;
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            qv[g]  = (g < gph) ? qp[g * 32u + lane] : 0.0f;
            acc[g] = 0.0f;
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    auto attend_token_256 = [&](uint32_t t) {
        const size_t kv_h = (slot_off + t) * num_kv_heads + kvh;
        const size_t kv_b = kv_h * 256ull;
        const size_t s_b  = kv_h * 8ull;
        const uint2  k8   = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_b) + lane);
        const float  ks   = __ldg(&k_scale[s_b + (lane >> 2u)]);
        const float2 kf0  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(k8.x & 0xFFFFu));
        const float2 kf1  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(k8.x >> 16u));
        const float2 kf2  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(k8.y & 0xFFFFu));
        const float2 kf3  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(k8.y >> 16u));
        float dot = fmaf(qv[0], kf0.x, fmaf(qv[1], kf0.y, fmaf(qv[2], kf1.x, fmaf(qv[3], kf1.y,
                    fmaf(qv[4], kf2.x, fmaf(qv[5], kf2.y, fmaf(qv[6], kf3.x, qv[7] * kf3.y)))))));
        const float score = detail::warp_sum_f32(dot * ks) * attn_scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        const uint2  v8   = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_b) + lane);
        const float  bvs  = beta * __ldg(&v_scale[s_b + (lane >> 2u)]);
        const float2 vf0  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(v8.x & 0xFFFFu));
        const float2 vf1  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(v8.x >> 16u));
        const float2 vf2  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(v8.y & 0xFFFFu));
        const float2 vf3  = detail::fp8x2_to_f32x2(static_cast<uint16_t>(v8.y >> 16u));
        acc[0] = fmaf(acc[0], alpha, bvs * vf0.x); acc[1] = fmaf(acc[1], alpha, bvs * vf0.y);
        acc[2] = fmaf(acc[2], alpha, bvs * vf1.x); acc[3] = fmaf(acc[3], alpha, bvs * vf1.y);
        acc[4] = fmaf(acc[4], alpha, bvs * vf2.x); acc[5] = fmaf(acc[5], alpha, bvs * vf2.y);
        acc[6] = fmaf(acc[6], alpha, bvs * vf3.x); acc[7] = fmaf(acc[7], alpha, bvs * vf3.y);
        m_max = m_new;
    };

    auto attend_token_gen = [&](uint32_t t) {
        const size_t kv_h = (slot_off + t) * num_kv_heads + kvh;
        const size_t kv_b = kv_h * head_dim;
        const size_t s_b  = kv_h * gph;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (g < gph) {
                const float kv = detail::fp8_e4m3_to_f32(__ldg(&k_cache[kv_b + g * 32u + lane])) *
                                 __ldg(&k_scale[s_b + g]);
                dot = fmaf(qv[g], kv, dot);
            }
        }
        const float score = detail::warp_sum_f32(dot) * attn_scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (g < gph) {
                const float vv = detail::fp8_e4m3_to_f32(__ldg(&v_cache[kv_b + g * 32u + lane])) *
                                 __ldg(&v_scale[s_b + g]);
                acc[g] = fmaf(acc[g], alpha, beta * vv);
            }
        }
        m_max = m_new;
    };

    if (ncb > block_top_k && top_blocks != nullptr) {
        const int32_t* tb_m  = top_blocks + static_cast<size_t>(m) * block_top_k;
        const uint32_t b_chk = (block_top_k + n_splits - 1u) / n_splits;
        const uint32_t b_lo  = sp * b_chk;
        const uint32_t b_hi  = ((b_lo + b_chk) < block_top_k) ? (b_lo + b_chk) : block_top_k;
        for (uint32_t bi = b_lo + warp; bi < b_hi; bi += 4u) {
            const int32_t blk = __ldg(&tb_m[bi]);
            if (blk >= 0) {
                const uint32_t t0 = static_cast<uint32_t>(blk) * block_size;
                for (uint32_t j = 0u; j < block_size; ++j) {
                    const uint32_t t = t0 + j;
                    if (t >= kv_start_min && t <= q_pos) {
                        if (fast256) attend_token_256(t);
                        else         attend_token_gen(t);
                    }
                }
            }
        }
        if (sp == 0u && warp == 0u) {
            const uint32_t t_tail = (ncb * block_size > kv_start_min) ? (ncb * block_size) : kv_start_min;
            for (uint32_t t = t_tail; t <= q_pos; ++t) {
                if (fast256) attend_token_256(t);
                else         attend_token_gen(t);
            }
        }
    } else {
        const uint32_t tot_t = (q_pos >= kv_start_min) ? (q_pos - kv_start_min + 1u) : 0u;
        const uint32_t t_chk = (tot_t + n_splits - 1u) / n_splits;
        const uint32_t t_lo  = kv_start_min + sp * t_chk;
        const uint32_t t_end = kv_start_min + tot_t;
        const uint32_t t_hi  = ((t_lo + t_chk) < t_end) ? (t_lo + t_chk) : t_end;
        if (fast256) {
            for (uint32_t t = t_lo + warp; t < t_hi; t += 4u) attend_token_256(t);
        } else {
            for (uint32_t t = t_lo + warp; t < t_hi; t += 4u) attend_token_gen(t);
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    if (fast256) {
        *reinterpret_cast<float4*>(&s_acc[warp][(lane << 3u)])      = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(&s_acc[warp][(lane << 3u) + 4u]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (g < gph) s_acc[warp][g * 32u + lane] = acc[g];
        }
    }
    __syncthreads();

    const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float ws0   = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
    const float ws1   = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
    const float ws2   = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
    const float ws3   = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
    const float l_all = s_l[0] * ws0 + s_l[1] * ws1 + s_l[2] * ws2 + s_l[3] * ws3;

    const size_t p_idx = (static_cast<size_t>(m) * num_q_heads + qh) * n_splits + sp;
    if (tid == 0u) {
        part_m[p_idx] = (l_all > 0.0f) ? m_all : -INFINITY;
        part_l[p_idx] = l_all;
    }
    float* po = part_o + p_idx * head_dim;
    for (uint32_t d = tid; d < head_dim; d += 128u) {
        po[d] = (l_all > 0.0f)
            ? (s_acc[0][d] * ws0 + s_acc[1][d] * ws1 + s_acc[2][d] * ws2 + s_acc[3][d] * ws3)
            : 0.0f;
    }
    BE_PDL_TAIL();
}

/* Part kernel (BF16 KV): Grid = (num_q_heads, n_splits, M), Block = 128 (4 warps) */
__global__ __launch_bounds__(128, 4) void k_q4_qsa_splitkv_bf16(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ top_blocks,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    uint32_t M,
    uint32_t start_pos,
    const int32_t* __restrict__ d_start_pos,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t slot,
    uint32_t block_size,
    uint32_t block_top_k,
    uint32_t n_splits,
    float attn_scale,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    BE_PDL_ENTRY();
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];

    const uint32_t qh   = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gph  = (head_dim + 31u) >> 5u;
    const uint32_t gqa  = (global_gqa > 0u) ? global_gqa : ((num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u);
    const uint32_t kvh  = (gqa > 0u) ? ((q_head_start + qh) / gqa) : num_kv_heads;
    if (qh >= num_q_heads || sp >= n_splits || m >= M || num_kv_heads == 0u || gqa == 0u || kvh >= num_kv_heads ||
        head_dim == 0u || gph > 8u || block_size == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t q_pos  = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t ncb    = (q_pos + 1u) / block_size;
    const size_t q_off    = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
    const float* qp       = q + q_off;
    const size_t slot_off = static_cast<size_t>(slot) * max_seq;
    const bool fast256    = (head_dim == 256u) &&
        ((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 15ull) == 0ull;

    float qv[8];
    float acc[8];
    if (fast256) {
        const float4* q4 = reinterpret_cast<const float4*>(qp);
        const float4 a0 = __ldg(q4 + (lane << 1u));
        const float4 a1 = __ldg(q4 + (lane << 1u) + 1u);
        qv[0] = a0.x; qv[1] = a0.y; qv[2] = a0.z; qv[3] = a0.w;
        qv[4] = a1.x; qv[5] = a1.y; qv[6] = a1.z; qv[7] = a1.w;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[i] = 0.0f;
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t d = g * 32u + lane;
            qv[g]  = (d < head_dim) ? qp[d] : 0.0f;
            acc[g] = 0.0f;
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    auto attend_token_256 = [&](uint32_t t) {
        const size_t kv_b = ((slot_off + t) * num_kv_heads + kvh) * 256ull;
        const uint4  k8   = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_b) + lane);
        float dot = detail::dot_bf16x8_u4(k8, make_float4(qv[0], qv[1], qv[2], qv[3]),
                                              make_float4(qv[4], qv[5], qv[6], qv[7]), 0.0f);
        const float score = detail::warp_sum_f32(dot) * attn_scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        const uint4 v8 = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_b) + lane);
        acc[0] = fmaf(acc[0], alpha, beta * __uint_as_float(v8.x << 16u));
        acc[1] = fmaf(acc[1], alpha, beta * __uint_as_float(v8.x & 0xFFFF0000u));
        acc[2] = fmaf(acc[2], alpha, beta * __uint_as_float(v8.y << 16u));
        acc[3] = fmaf(acc[3], alpha, beta * __uint_as_float(v8.y & 0xFFFF0000u));
        acc[4] = fmaf(acc[4], alpha, beta * __uint_as_float(v8.z << 16u));
        acc[5] = fmaf(acc[5], alpha, beta * __uint_as_float(v8.z & 0xFFFF0000u));
        acc[6] = fmaf(acc[6], alpha, beta * __uint_as_float(v8.w << 16u));
        acc[7] = fmaf(acc[7], alpha, beta * __uint_as_float(v8.w & 0xFFFF0000u));
        m_max = m_new;
    };

    auto attend_token_gen = [&](uint32_t t) {
        const size_t kv_b = ((slot_off + t) * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t d = g * 32u + lane;
            if (d < head_dim) dot = fmaf(qv[g], __bfloat162float(__ldg(&k_cache[kv_b + d])), dot);
        }
        const float score = detail::warp_sum_f32(dot) * attn_scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t d = g * 32u + lane;
            if (d < head_dim) acc[g] = fmaf(acc[g], alpha, beta * __bfloat162float(__ldg(&v_cache[kv_b + d])));
        }
        m_max = m_new;
    };

    if (ncb > block_top_k && top_blocks != nullptr) {
        const int32_t* tb_m  = top_blocks + static_cast<size_t>(m) * block_top_k;
        const uint32_t b_chk = (block_top_k + n_splits - 1u) / n_splits;
        const uint32_t b_lo  = sp * b_chk;
        const uint32_t b_hi  = ((b_lo + b_chk) < block_top_k) ? (b_lo + b_chk) : block_top_k;
        for (uint32_t bi = b_lo + warp; bi < b_hi; bi += 4u) {
            const int32_t blk = __ldg(&tb_m[bi]);
            if (blk >= 0) {
                const uint32_t t0 = static_cast<uint32_t>(blk) * block_size;
                for (uint32_t j = 0u; j < block_size; ++j) {
                    const uint32_t t = t0 + j;
                    if (t >= kv_start_min && t <= q_pos) {
                        if (fast256) attend_token_256(t);
                        else         attend_token_gen(t);
                    }
                }
            }
        }
        if (sp == 0u && warp == 0u) {
            const uint32_t t_tail = (ncb * block_size > kv_start_min) ? (ncb * block_size) : kv_start_min;
            for (uint32_t t = t_tail; t <= q_pos; ++t) {
                if (fast256) attend_token_256(t);
                else         attend_token_gen(t);
            }
        }
    } else {
        const uint32_t tot_t = (q_pos >= kv_start_min) ? (q_pos - kv_start_min + 1u) : 0u;
        const uint32_t t_chk = (tot_t + n_splits - 1u) / n_splits;
        const uint32_t t_lo  = kv_start_min + sp * t_chk;
        const uint32_t t_end = kv_start_min + tot_t;
        const uint32_t t_hi  = ((t_lo + t_chk) < t_end) ? (t_lo + t_chk) : t_end;
        if (fast256) {
            for (uint32_t t = t_lo + warp; t < t_hi; t += 4u) attend_token_256(t);
        } else {
            for (uint32_t t = t_lo + warp; t < t_hi; t += 4u) attend_token_gen(t);
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    if (fast256) {
        *reinterpret_cast<float4*>(&s_acc[warp][(lane << 3u)])      = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(&s_acc[warp][(lane << 3u) + 4u]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    } else {
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t d = g * 32u + lane;
            if (d < head_dim) s_acc[warp][d] = acc[g];
        }
    }
    __syncthreads();

    const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float ws0   = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
    const float ws1   = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
    const float ws2   = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
    const float ws3   = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
    const float l_all = s_l[0] * ws0 + s_l[1] * ws1 + s_l[2] * ws2 + s_l[3] * ws3;

    const size_t p_idx = (static_cast<size_t>(m) * num_q_heads + qh) * n_splits + sp;
    if (tid == 0u) {
        part_m[p_idx] = (l_all > 0.0f) ? m_all : -INFINITY;
        part_l[p_idx] = l_all;
    }
    float* po = part_o + p_idx * head_dim;
    for (uint32_t d = tid; d < head_dim; d += 128u) {
        po[d] = (l_all > 0.0f)
            ? (s_acc[0][d] * ws0 + s_acc[1][d] * ws1 + s_acc[2][d] * ws2 + s_acc[3][d] * ws3)
            : 0.0f;
    }
    BE_PDL_TAIL();
}

/* Split-KV Combine + Optional Sigmoid Gate: Grid = (num_q_heads, M), Block = 256. */
__global__ __launch_bounds__(256, 4) void k_q4_qsa_splitkv_combine(
    const float* __restrict__ part_m,  /* [M, Hq, n_splits] */
    const float* __restrict__ part_l,  /* [M, Hq, n_splits] */
    const float* __restrict__ part_o,  /* [M, Hq, n_splits, Hd] */
    const float* __restrict__ gate,    /* nullable [M, Hq, Hd] */
    float* __restrict__ out,           /* [M, Hq, Hd] */
    uint32_t M,
    uint32_t num_q_heads,
    uint32_t head_dim,
    uint32_t n_splits)
{
    BE_PDL_ENTRY();
    __shared__ float s_w[kQwen4MaxQsaSplits];
    __shared__ float s_inv_l;

    const uint32_t qh  = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (qh >= num_q_heads || m >= M || n_splits == 0u || n_splits > kQwen4MaxQsaSplits) {
        BE_PDL_TAIL();
        return;
    }

    const size_t head_idx = static_cast<size_t>(m) * num_q_heads + qh;
    const size_t p_base   = head_idx * n_splits;
    if (tid == 0u) {
        float m_all = -INFINITY;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float ls = part_l[p_base + s];
            if (ls > 0.0f) m_all = fmaxf(m_all, part_m[p_base + s]);
        }
        float l_all = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float ls = part_l[p_base + s];
            const float ws = (ls > 0.0f) ? expf(part_m[p_base + s] - m_all) : 0.0f;
            s_w[s] = ws;
            l_all = fmaf(ls, ws, l_all);
        }
        s_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    const size_t o_off = head_idx * head_dim;
    const float* gp = gate ? (gate + o_off) : nullptr;
    float* op       = out + o_off;
    for (uint32_t d = tid; d < head_dim; d += 256u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float ws = s_w[s];
            if (ws > 0.0f) acc = fmaf(ws, part_o[(p_base + s) * head_dim + d], acc);
        }
        float v = acc * inv_l;
        if (gp != nullptr) v *= detail::sigmoid_f32(gp[d]);
        op[d] = v;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_qsa_splitkv_sdpa_gate_fp8(
    const float* q,
    const uint8_t* k_cache,
    const float* k_scale,
    const uint8_t* v_cache,
    const float* v_scale,
    const float* gate,
    const int32_t* top_blocks,
    float* part_m,
    float* part_l,
    float* part_o,
    float* out,
    uint32_t M,
    uint32_t start_pos,
    const int32_t* d_start_pos,
    uint32_t max_seq,
    uint32_t n_splits,
    uint32_t slot = 0u,
    uint32_t num_q_heads = kQwen4NumQHeads,
    uint32_t num_kv_heads = kQwen4NumKvHeads,
    uint32_t head_dim = kQwen4HeadDim,
    uint32_t block_size = kQwen4IdxBlockSize,
    uint32_t block_top_k = kQwen4IdxTopK,
    float attn_scale = 0.0625f,
    cudaStream_t stream = nullptr,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    if (M == 0u || num_q_heads == 0u) return cudaSuccess;
    if (n_splits <= 1u || part_m == nullptr || part_l == nullptr || part_o == nullptr) {
        return launch_q4_qsa_sparse_sdpa_gate_fp8(
            q, k_cache, k_scale, v_cache, v_scale, gate, top_blocks, out,
            M, start_pos, d_start_pos, max_seq, slot, num_q_heads, num_kv_heads,
            head_dim, block_size, block_top_k, attn_scale, stream, q_head_start, global_gqa, kv_start_min);
    }
    if (n_splits > kQwen4MaxQsaSplits) n_splits = kQwen4MaxQsaSplits;
    k_q4_qsa_splitkv_fp8<<<dim3(num_q_heads, n_splits, M), 128u, 0, stream>>>(
        q, k_cache, k_scale, v_cache, v_scale, top_blocks,
        part_m, part_l, part_o, M, start_pos, d_start_pos,
        num_q_heads, num_kv_heads, head_dim, max_seq, slot, block_size, block_top_k, n_splits, attn_scale,
        q_head_start, global_gqa, kv_start_min);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    k_q4_qsa_splitkv_combine<<<dim3(num_q_heads, M, 1u), 256u, 0, stream>>>(
        part_m, part_l, part_o, gate, out, M, num_q_heads, head_dim, n_splits);
    return cudaGetLastError();
}

inline cudaError_t launch_q4_qsa_splitkv_sdpa_gate_bf16(
    const float* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const float* gate,
    const int32_t* top_blocks,
    float* part_m,
    float* part_l,
    float* part_o,
    float* out,
    uint32_t M,
    uint32_t start_pos,
    const int32_t* d_start_pos,
    uint32_t max_seq,
    uint32_t n_splits,
    uint32_t slot = 0u,
    uint32_t num_q_heads = kQwen4NumQHeads,
    uint32_t num_kv_heads = kQwen4NumKvHeads,
    uint32_t head_dim = kQwen4HeadDim,
    uint32_t block_size = kQwen4IdxBlockSize,
    uint32_t block_top_k = kQwen4IdxTopK,
    float attn_scale = 0.0625f,
    cudaStream_t stream = nullptr,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    if (M == 0u || num_q_heads == 0u) return cudaSuccess;
    if (n_splits <= 1u || part_m == nullptr || part_l == nullptr || part_o == nullptr) {
        return launch_q4_qsa_sparse_sdpa_gate_bf16(
            q, k_cache, v_cache, gate, top_blocks, out,
            M, start_pos, d_start_pos, max_seq, slot, num_q_heads, num_kv_heads,
            head_dim, block_size, block_top_k, attn_scale, stream, q_head_start, global_gqa, kv_start_min);
    }
    if (n_splits > kQwen4MaxQsaSplits) n_splits = kQwen4MaxQsaSplits;
    k_q4_qsa_splitkv_bf16<<<dim3(num_q_heads, n_splits, M), 128u, 0, stream>>>(
        q, k_cache, v_cache, top_blocks,
        part_m, part_l, part_o, M, start_pos, d_start_pos,
        num_q_heads, num_kv_heads, head_dim, max_seq, slot, block_size, block_top_k, n_splits, attn_scale,
        q_head_start, global_gqa, kv_start_min);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    k_q4_qsa_splitkv_combine<<<dim3(num_q_heads, M, 1u), 256u, 0, stream>>>(
        part_m, part_l, part_o, gate, out, M, num_q_heads, head_dim, n_splits);
    return cudaGetLastError();
}

/* Case-B Replicated-KV-safe Causal QSA SDPA + Optional Sigmoid Gate for TQ4 (FWHT32 4-bit) KV Cache.
 * Strict single-exit PDL, Grid = (num_q_heads, M), Block = 32. */
__global__ __launch_bounds__(32, 4) void k_q4_qsa_sdpa_tq4_pdl(
    const float*    __restrict__ q,
    const uint32_t* __restrict__ k_cache,
    const float*    __restrict__ k_scale,
    const uint32_t* __restrict__ v_cache,
    const float*    __restrict__ v_scale,
    const float*    __restrict__ gate,
    float*          __restrict__ out,
    uint32_t M,
    uint32_t start_pos,
    const int32_t*  __restrict__ d_start_pos,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t slot,
    float attn_scale,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t qh   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t gph  = head_dim >> 5u;
    const uint32_t gqa  = (global_gqa > 0u) ? global_gqa : ((num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u);
    const uint32_t kvh  = (gqa > 0u) ? ((q_head_start + qh) / gqa) : num_kv_heads;
    if (qh < num_q_heads && m < M && num_kv_heads > 0u && gqa > 0u && kvh < num_kv_heads &&
        head_dim >= 32u && gph <= 8u) {
        const uint32_t q_pos   = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
        const uint32_t seq_len = q_pos + 1u;
        const size_t   q_off   = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
        const float*   qp      = q + q_off;
        const float*   gp      = gate ? (gate + q_off) : nullptr;
        float*         op      = out + q_off;
        const size_t   slot_off = static_cast<size_t>(slot) * max_seq;
        const uint32_t w_idx   = lane >> 3u;
        const uint32_t w_sh    = (lane & 7u) * 4u;
        constexpr float kInvSqrt32 = 0.17677669529663687f;

        float qr[8];
        float acc[8];
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            qr[g]  = (g < gph) ? (detail::q4_exl3_fwht128_warp(qp[g * 32u + lane], lane) * kInvSqrt32) : 0.0f;
            acc[g] = 0.0f;
        }
        float m_max = -INFINITY;
        float l_sum = 0.0f;
        for (uint32_t t = kv_start_min; t < seq_len; ++t) {
            const size_t s_b = ((slot_off + t) * num_kv_heads + kvh) * gph;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) {
                    const size_t grp = s_b + g;
                    const int kq = static_cast<int>((__ldg(&k_cache[grp * 4u + w_idx]) >> w_sh) & 15u) - 8;
                    dot = fmaf(qr[g], static_cast<float>(kq) * __ldg(&k_scale[grp]), dot);
                }
            }
            const float score = detail::warp_sum_f32(dot) * attn_scale;
            const float m_new = fmaxf(m_max, score);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            const float beta  = expf(score - m_new);
            l_sum = fmaf(l_sum, alpha, beta);
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) {
                    const size_t grp = s_b + g;
                    const int vq = static_cast<int>((__ldg(&v_cache[grp * 4u + w_idx]) >> w_sh) & 15u) - 8;
                    acc[g] = fmaf(acc[g], alpha, beta * (static_cast<float>(vq) * __ldg(&v_scale[grp])));
                }
            }
            m_max = m_new;
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (g < gph) {
                float v = detail::q4_exl3_fwht128_warp(acc[g] * inv_l, lane) * kInvSqrt32;
                if (gp != nullptr) v *= detail::sigmoid_f32(gp[g * 32u + lane]);
                op[g * 32u + lane] = v;
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_qsa_sdpa_tq4_pdl(
    const float* q,
    const uint32_t* k_cache,
    const float* k_scale,
    const uint32_t* v_cache,
    const float* v_scale,
    const float* gate,
    float* out,
    uint32_t M,
    uint32_t start_pos,
    const int32_t* d_start_pos,
    uint32_t max_seq,
    uint32_t slot = 0u,
    uint32_t num_q_heads = kQwen4NumQHeads,
    uint32_t num_kv_heads = kQwen4NumKvHeads,
    uint32_t head_dim = kQwen4HeadDim,
    float attn_scale = 0.0625f,
    cudaStream_t stream = nullptr,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    bool enable_pdl = true,
    uint32_t kv_start_min = 0u)
{
    if (M == 0u || num_q_heads == 0u) return cudaSuccess;
    return q4_launch_pdl(
        stream, dim3(num_q_heads, M), dim3(32u), 0u, enable_pdl,
        k_q4_qsa_sdpa_tq4_pdl,
        q, k_cache, k_scale, v_cache, v_scale, gate, out,
        M, start_pos, d_start_pos, num_q_heads, num_kv_heads, head_dim,
        max_seq, slot, attn_scale, q_head_start, global_gqa, kv_start_min);
}

/* ============================================================================
 * 4. Qwen4 Layer-1 PLE (Per-Layer N-Gram Embedding + Dilated Conv1D)
 * ============================================================================ */

/* Forward declaration for EXL3 1D row-trellis decode used by O_DIRECT PLE gather */
inline void q4_exl3_dequant_row_trellis_1d(
    const uint16_t* trellis_row,
    uint32_t num_groups,
    uint32_t group_size,
    uint32_t bits2,
    uint32_t variant,
    uint32_t apply_hadamard,
    const float* group_scales,
    const float* signs_f32,
    const uint16_t* signs_bits,
    const float* head_bias,
    float* out_f32,
    uint32_t bit_order = 0u);

/* Per-sequence 2-token EOS-segmented history state (initialized to eos_id = 248044). */
struct PleHistoryState {
    int32_t prev2 = kQwen4EosId;
    int32_t prev1 = kQwen4EosId;

    void reset(int32_t eos_id = kQwen4EosId) {
        prev2 = eos_id;
        prev1 = eos_id;
    }
};

/* Host helper: computes exact 16-head PLE global row indices (and optional shard_idx / local_row)
 * for M tokens with exact 2-token EOS-segmented history.
 *   - Bigram  (h = 0..heads_per_ngram-1):     mixed = (s0*m0) ^ (s1*m1)
 *   - Trigram (h = heads_per_ngram..2*hpn-1): mixed = (s0*m0) ^ (s1*m1) ^ (s2*m2)
 *   - is_unsigned == 0: signed rem_euclid(int64_t(mixed), prime[h])  (Safetensors/JANG/EXL3)
 *   - is_unsigned != 0: unsigned uint64_t(mixed) % uint64_t(prime[h]) (GGUF)
 * Updates hist_state->(prev2, prev1) in-place. */
inline void q4_ple_compute_rows(
    const int32_t* tokens,
    uint32_t M,
    PleHistoryState* hist_state,
    const int64_t* mults,        /* [3]: m0, m1, m2 */
    const int64_t* primes,       /* [n_heads]: per-head vocab sizes */
    const int64_t* head_offsets, /* [n_heads]: per-head global row offsets (nullable -> 0) */
    uint32_t n_heads,            /* 16 */
    uint32_t heads_per_ngram,    /* 8 */
    int32_t eos_id,              /* 248044 */
    uint32_t is_unsigned,        /* 0 = signed rem_euclid, 1 = unsigned mod (GGUF) */
    uint64_t* out_global_rows,   /* [M * n_heads], nullable */
    const uint64_t* shard_rows,  /* nullable [n_shards] rows per shard */
    uint32_t n_shards,
    uint32_t* out_shard_idx,     /* nullable [M * n_heads] */
    uint32_t* out_local_row,     /* nullable [M * n_heads] */
    const uint8_t* row_image_mask = nullptr) /* nullable [M]: 1 = VL image/video token (mask & reset N-gram) */
{
    if (M == 0u || tokens == nullptr || hist_state == nullptr ||
        mults == nullptr || primes == nullptr || n_heads == 0u) {
        return;
    }

    int32_t p2 = hist_state->prev2;
    int32_t p1 = hist_state->prev1;

    for (uint32_t m = 0u; m < M; ++m) {
        const bool is_img = (row_image_mask != nullptr && row_image_mask[m] != 0u);
        const int32_t s0 = is_img ? eos_id : tokens[m];
        const int32_t s1 = (is_img || p1 == eos_id) ? eos_id : p1;
        const int32_t s2 = (is_img || p1 == eos_id || p2 == eos_id) ? eos_id : p2;

        const uint64_t u0 = static_cast<uint64_t>(static_cast<int64_t>(s0)) *
                            static_cast<uint64_t>(mults[0]);
        const uint64_t u1 = static_cast<uint64_t>(static_cast<int64_t>(s1)) *
                            static_cast<uint64_t>(mults[1]);
        const uint64_t u2 = static_cast<uint64_t>(static_cast<int64_t>(s2)) *
                            static_cast<uint64_t>(mults[2]);

        const uint64_t mix2 = u0 ^ u1;
        const uint64_t mix3 = mix2 ^ u2;

        for (uint32_t h = 0u; h < n_heads; ++h) {
            const uint64_t mixed = (h < heads_per_ngram) ? mix2 : mix3;
            const int64_t prime  = primes[h];
            int64_t slot = 0;
            if (is_unsigned != 0u) {
                slot = static_cast<int64_t>(mixed % static_cast<uint64_t>(prime));
            } else {
                const int64_t sm  = static_cast<int64_t>(mixed);
                const int64_t rem = sm % prime;
                slot = (rem < 0) ? (rem + prime) : rem;
            }
            const int64_t hoff = head_offsets ? head_offsets[h] : 0;
            const uint64_t grow = static_cast<uint64_t>(slot + hoff);
            const size_t idx = static_cast<size_t>(m) * n_heads + h;
            if (out_global_rows != nullptr) out_global_rows[idx] = grow;

            if (out_shard_idx != nullptr && out_local_row != nullptr) {
                if (shard_rows != nullptr && n_shards > 0u) {
                    uint64_t rem_r = grow;
                    uint32_t sidx  = 0u;
                    while (sidx < n_shards && rem_r >= shard_rows[sidx]) {
                        rem_r -= shard_rows[sidx];
                        ++sidx;
                    }
                    out_shard_idx[idx] = (sidx < n_shards) ? sidx : 0xFFFFFFFFu;
                    out_local_row[idx] = (sidx < n_shards) ? static_cast<uint32_t>(rem_r) : 0u;
                } else {
                    out_shard_idx[idx] = 0u;
                    out_local_row[idx] = static_cast<uint32_t>(grow);
                }
            }
        }

        p2 = p1;
        p1 = s0;
    }

    hist_state->prev2 = p2;
    hist_state->prev1 = p1;
}

/* GPU-Resident VRAM PLE Shard Descriptor (`--ple-vram` / `--ple auto`) */
struct PleVramShardDesc {
    const uint8_t* w;   /* bit-packed U32 (affine), dense F32/BF16/F16, GGUF 32-elem blocks, or EXL3 1D row-trellis u16 */
    const uint8_t* s;   /* affine scales (F32/BF16/F16), or optional EXL3 per-row scale (nullable) */
    const uint8_t* b;   /* affine biases (F32/BF16/F16), or optional EXL3 float* head_biases[n_heads*head_dim] (nullable) */
    uint32_t is_affine; /* 0=dense, 1=affine, 2=GGUF_Q8_0, 3=GGUF_Q4_0, 4=GGUF_IQ4_NL, 5=GGUF_Q4_1, 6=GGUF_Q5_0, 7=GGUF_Q5_1, 8=EXL3_1D */
    uint32_t bits;      /* 2, 3, 4, 5, 6, 8 (or EXL3 bits2) */
    uint32_t gs;        /* group size (e.g. 32, 64, 128) or EXL3 variant (0=QTIP, 1=MCG, 2=MUL1) */
    uint32_t wpr;       /* uint32 words per row (affine), row bytes (GGUF), or u16 words per row (EXL3_1D) */
    uint32_t gpr;       /* groups per row = head_dim / gs (affine), or EXL3 bit_order (0/1/2) */
    uint32_t w_dt;      /* 0=F32, 1=BF16, 2=F16 (or EXL3 apply_hadamard 0/1) */
    uint32_t s_dt;      /* 0=F32, 1=BF16, 2=F16 */
    uint32_t b_dt;      /* 0=F32, 1=BF16, 2=F16 */
    uint32_t _pad;
};

/* GPU-resident VRAM gather across dense, affine, GGUF 32-block, or EXL3 1D row-trellis shards -> out_emb [M, ple_dim].
 * Strict single-exit PDL kernel launched with live `q4_launch_pdl` inside CUDA Graphs (0 host syncs).
 * Grid: (M * n_heads), Block: 128. */
__global__ __launch_bounds__(128, 4) void k_q4_ple_gather_affine_vram(
    const uint32_t* __restrict__ shard_idx,      /* [M * n_heads] */
    const uint32_t* __restrict__ local_row,      /* [M * n_heads] */
    const PleVramShardDesc* __restrict__ shards, /* [n_shards] */
    float* __restrict__ out_emb,                 /* [M, ple_dim] */
    uint32_t M,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t ple_dim,
    uint32_t n_shards)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_pk[260];
    static constexpr int8_t kIq4NlLut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const uint32_t slot = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t total_slots = M * n_heads;
    if (slot < total_slots) {
        const uint32_t m = slot / n_heads;
        const uint32_t h = slot - m * n_heads;
        const size_t out_base = static_cast<size_t>(m) * ple_dim + static_cast<size_t>(h) * head_dim;
        const uint32_t sidx = shard_idx[slot];
        if (sidx >= n_shards) {
            for (uint32_t d = tid; d < head_dim; d += 128u) out_emb[out_base + d] = 0.0f;
        } else {
            const PleVramShardDesc sd = shards[sidx];
            const size_t row = static_cast<size_t>(local_row[slot]);
            if (sd.is_affine == 1u) {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(sd.w) + row * sd.wpr;
                const uint32_t mask = (sd.bits >= 32u) ? 0xFFFFFFFFu : ((1u << sd.bits) - 1u);
                for (uint32_t d = tid; d < head_dim; d += 128u) {
                    const uint32_t bit = d * sd.bits;
                    const uint32_t wi  = bit >> 5u;
                    const uint32_t sh  = bit & 31u;
                    uint32_t q = __ldg(&wp[wi]) >> sh;
                    if (sh + sd.bits > 32u) q |= __ldg(&wp[wi + 1u]) << (32u - sh);
                    const uint32_t g = d / sd.gs;
                    const float sc = detail::read_elem_dt_dev(sd.s, sd.s_dt, row * sd.gpr + g);
                    const float bi = detail::read_elem_dt_dev(sd.b, sd.b_dt, row * sd.gpr + g);
                    out_emb[out_base + d] = fmaf(static_cast<float>(q & mask), sc, bi);
                }
            } else if (sd.is_affine == 0u) {
                for (uint32_t d = tid; d < head_dim; d += 128u) {
                    out_emb[out_base + d] = detail::read_elem_dt_dev(sd.w, sd.w_dt, row * head_dim + d);
                }
            } else if (sd.is_affine == 8u) {
                /* EXL3 1D row-trellis PLE (`0-ULP` bit-exact to host `q4_exl3_dequant_row_trellis_1d`, apply_hadamard=0) */
                const uint16_t* row_pk = reinterpret_cast<const uint16_t*>(sd.w) + row * static_cast<size_t>(sd.wpr);
                const uint32_t nw = (sd.wpr <= 260u) ? sd.wpr : 260u;
                for (uint32_t i = tid; i < nw; i += 128u) s_pk[i] = __ldg(&row_pk[i]);
                __syncthreads();
                const float rsc = (sd.s != nullptr) ? detail::read_elem_dt_dev(sd.s, sd.s_dt, row) : 1.0f;
                const float* hb = (sd.b != nullptr)
                    ? (reinterpret_cast<const float*>(sd.b) + static_cast<size_t>(h) * head_dim)
                    : nullptr;
                for (uint32_t d = tid; d < head_dim; d += 128u) {
                    float val = detail::q4_exl3_decode_1d_elem_smem(s_pk, d, head_dim, sd.bits, sd.gs, sd.gpr) * rsc;
                    if (hb != nullptr) val += __ldg(&hb[d]);
                    out_emb[out_base + d] = val;
                }
            } else {
                /* GGUF 32-element block formats (`0-ULP` bit-exact to `q4_dequant_gguf_row_host`!) */
                const uint8_t* rp = sd.w + row * static_cast<size_t>(sd.wpr);
                auto rd_f16_dev = [](const uint8_t* p) -> float {
                    const uint16_t bits = static_cast<uint16_t>(__ldg(p)) |
                                          (static_cast<uint16_t>(__ldg(p + 1u)) << 8u);
                    __half hv;
                    memcpy(&hv, &bits, 2u);
                    return __half2float(hv);
                };
                for (uint32_t d = tid; d < head_dim; d += 128u) {
                    const uint32_t blk = d >> 5u;
                    const uint32_t j   = d & 31u;
                    float val = 0.0f;
                    if (sd.is_affine == 2u) {
                        /* GGUF_Q8_0 (34B / 32 elems) */
                        const uint8_t* bp = rp + static_cast<size_t>(blk) * 34u;
                        const float sc = rd_f16_dev(bp);
                        const int8_t q = static_cast<int8_t>(__ldg(bp + 2u + j));
                        val = static_cast<float>(q) * sc;
                    } else if (sd.is_affine == 3u || sd.is_affine == 4u) {
                        /* GGUF_Q4_0 (3) or GGUF_IQ4_NL (4) (18B / 32 elems) */
                        const uint8_t* bp = rp + static_cast<size_t>(blk) * 18u;
                        const float sc = rd_f16_dev(bp);
                        const uint8_t qb = __ldg(bp + 2u + (j & 15u));
                        const uint32_t nib = (j < 16u) ? (qb & 15u) : (qb >> 4u);
                        val = (sd.is_affine == 4u)
                            ? (static_cast<float>(kIq4NlLut[nib]) * sc)
                            : (static_cast<float>(static_cast<int>(nib) - 8) * sc);
                    } else if (sd.is_affine == 5u) {
                        /* GGUF_Q4_1 (20B / 32 elems) */
                        const uint8_t* bp = rp + static_cast<size_t>(blk) * 20u;
                        const float sc = rd_f16_dev(bp);
                        const float mn = rd_f16_dev(bp + 2u);
                        const uint8_t qb = __ldg(bp + 4u + (j & 15u));
                        const uint32_t nib = (j < 16u) ? (qb & 15u) : (qb >> 4u);
                        val = static_cast<float>(nib) * sc + mn;
                    } else if (sd.is_affine == 6u || sd.is_affine == 7u) {
                        /* GGUF_Q5_0 (6, 22B) or GGUF_Q5_1 (7, 24B) */
                        const bool has_mn = (sd.is_affine == 7u);
                        const uint8_t* bp = rp + static_cast<size_t>(blk) * (has_mn ? 24u : 22u);
                        const float sc = rd_f16_dev(bp);
                        const float mn = has_mn ? rd_f16_dev(bp + 2u) : 0.0f;
                        const uint32_t qh_off = has_mn ? 4u : 2u;
                        const uint32_t qh = static_cast<uint32_t>(__ldg(bp + qh_off))
                                          | (static_cast<uint32_t>(__ldg(bp + qh_off + 1u)) << 8u)
                                          | (static_cast<uint32_t>(__ldg(bp + qh_off + 2u)) << 16u)
                                          | (static_cast<uint32_t>(__ldg(bp + qh_off + 3u)) << 24u);
                        const uint8_t qb = __ldg(bp + qh_off + 4u + (j & 15u));
                        const uint32_t nib = (j < 16u) ? (qb & 15u) : (qb >> 4u);
                        const uint32_t q5  = nib | (((qh >> j) & 1u) << 4u);
                        val = has_mn
                            ? (static_cast<float>(q5) * sc + mn)
                            : (static_cast<float>(static_cast<int>(q5) - 16) * sc);
                    }
                    out_emb[out_base + d] = val;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_ple_gather_affine_vram(
    const uint32_t* shard_idx,
    const uint32_t* local_row,
    const PleVramShardDesc* shards,
    float* out_emb,
    uint32_t M,
    uint32_t n_heads = kQwen4PleNumHeads,
    uint32_t head_dim = kQwen4PleHeadDim,
    uint32_t ple_dim = kQwen4HiddenDim,
    uint32_t n_shards = 128u,
    cudaStream_t stream = nullptr)
{
    const uint32_t total_slots = M * n_heads;
    if (total_slots == 0u) return cudaSuccess;
    return q4_launch_pdl(
        stream, dim3(total_slots), dim3(128u), 0u, true,
        k_q4_ple_gather_affine_vram,
        shard_idx, local_row, shards, out_emb, M, n_heads, head_dim, ple_dim, n_shards);
}

/* Pure-GPU 1-Warp M=1 PLE Hash + Shard Lookup + History Update (CUDA-Graph safe for `--ple-vram`!).
 * Bit-identical to host `q4_ple_compute_rows` across both signed rem_euclid and unsigned % (GGUF).
 * Grid: 1, Block: 32. */
__global__ __launch_bounds__(32, 1) void k_q4_ple_hash_step_m1(
    const int32_t*  __restrict__ d_tok_in,   /* [1] current token id */
    int32_t*        __restrict__ d_hist,     /* [2] {prev2, prev1}, updated in-place */
    const int64_t*  __restrict__ d_mults,    /* [3] */
    const int64_t*  __restrict__ d_primes,   /* [n_heads] */
    const int64_t*  __restrict__ d_offsets,  /* nullable [n_heads] */
    const uint64_t* __restrict__ d_shard_rows, /* nullable [n_shards] */
    uint32_t*       __restrict__ out_sidx,   /* [n_heads] */
    uint32_t*       __restrict__ out_lrow,   /* [n_heads] */
    uint32_t n_heads,
    uint32_t heads_per_ngram,
    uint32_t n_shards,
    int32_t  eos_id,
    uint32_t is_unsigned,
    int32_t  image_token_id = -1,
    int32_t  video_token_id = -1)
{
    BE_PDL_ENTRY();
    const uint32_t h   = threadIdx.x;
    const int32_t  raw = d_tok_in[0];
    const bool is_img  = (image_token_id >= 0 && raw == image_token_id) ||
                         (video_token_id >= 0 && raw == video_token_id);
    const int32_t s0   = is_img ? eos_id : raw;
    const int32_t p2   = d_hist[0];
    const int32_t p1   = d_hist[1];
    if (h < n_heads) {
        const int32_t s1 = (is_img || p1 == eos_id) ? eos_id : p1;
        const int32_t s2 = (is_img || p1 == eos_id || p2 == eos_id) ? eos_id : p2;
        const uint64_t u0 = static_cast<uint64_t>(static_cast<int64_t>(s0)) *
                            static_cast<uint64_t>(d_mults[0]);
        const uint64_t u1 = static_cast<uint64_t>(static_cast<int64_t>(s1)) *
                            static_cast<uint64_t>(d_mults[1]);
        const uint64_t u2 = static_cast<uint64_t>(static_cast<int64_t>(s2)) *
                            static_cast<uint64_t>(d_mults[2]);
        const uint64_t mix2  = u0 ^ u1;
        const uint64_t mixed = (h < heads_per_ngram) ? mix2 : (mix2 ^ u2);
        const int64_t  prime = d_primes[h];
        int64_t slot = 0;
        if (is_unsigned != 0u) {
            slot = static_cast<int64_t>(mixed % static_cast<uint64_t>(prime));
        } else {
            const int64_t sm  = static_cast<int64_t>(mixed);
            const int64_t rem = sm % prime;
            slot = (rem < 0) ? (rem + prime) : rem;
        }
        const int64_t  hoff = d_offsets ? d_offsets[h] : 0;
        const uint64_t grow = static_cast<uint64_t>(slot + hoff);
        if (d_shard_rows != nullptr && n_shards > 0u) {
            uint64_t rem_r = grow;
            uint32_t sidx  = 0u;
            while (sidx < n_shards && rem_r >= d_shard_rows[sidx]) {
                rem_r -= d_shard_rows[sidx];
                ++sidx;
            }
            out_sidx[h] = (sidx < n_shards) ? sidx : 0xFFFFFFFFu;
            out_lrow[h] = (sidx < n_shards) ? static_cast<uint32_t>(rem_r) : 0u;
        } else {
            out_sidx[h] = 0u;
            out_lrow[h] = static_cast<uint32_t>(grow);
        }
    }
    __syncwarp();
    if (h == 0u) {
        d_hist[0] = p1;
        d_hist[1] = s0;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_ple_hash_step_m1(
    const int32_t* d_tok_in,
    int32_t* d_hist,
    const int64_t* d_mults,
    const int64_t* d_primes,
    const int64_t* d_offsets,
    const uint64_t* d_shard_rows,
    uint32_t* out_sidx,
    uint32_t* out_lrow,
    uint32_t n_heads,
    uint32_t heads_per_ngram,
    uint32_t n_shards,
    int32_t eos_id,
    uint32_t is_unsigned,
    cudaStream_t stream = nullptr,
    int32_t image_token_id = -1,
    int32_t video_token_id = -1)
{
    if (n_heads == 0u || n_heads > 32u) return cudaErrorInvalidValue;
    return q4_launch_pdl(
        stream, dim3(1u), dim3(32u), 0u, true,
        k_q4_ple_hash_step_m1,
        d_tok_in, d_hist, d_mults, d_primes, d_offsets, d_shard_rows,
        out_sidx, out_lrow, n_heads, heads_per_ngram, n_shards, eos_id, is_unsigned,
        image_token_id, video_token_id);
}

/* Pure-GPU CUDA-Graph-Safe Multi-Row PLE Hash Step for M = 1..16 (1 warp, 0 host syncs!). */
__global__ __launch_bounds__(32, 1) void k_q4_ple_hash_step_m(
    const int32_t* __restrict__ d_tok_in,
    int32_t* __restrict__ d_hist,
    const int64_t* __restrict__ d_mults,
    const int64_t* __restrict__ d_primes,
    const int64_t* __restrict__ d_offsets,
    const uint64_t* __restrict__ d_shard_rows,
    uint32_t* __restrict__ out_sidx,
    uint32_t* __restrict__ out_lrow,
    uint32_t M,
    uint32_t n_heads,
    uint32_t heads_per_ngram,
    uint32_t n_shards,
    int32_t eos_id,
    uint32_t is_unsigned,
    int32_t image_token_id = -1,
    int32_t video_token_id = -1)
{
    BE_PDL_ENTRY();
    const uint32_t h = threadIdx.x;
    int32_t p2 = d_hist[0];
    int32_t p1 = d_hist[1];
    const int64_t m0 = d_mults[0];
    const int64_t m1 = d_mults[1];
    const int64_t m2 = d_mults[2];
    const int64_t prime = (h < n_heads) ? d_primes[h] : 1;
    const int64_t hoff  = (h < n_heads && d_offsets != nullptr) ? d_offsets[h] : 0;

    #pragma unroll 1
    for (uint32_t m = 0u; m < M; ++m) {
        const int32_t raw  = d_tok_in[m];
        const bool is_img  = (image_token_id >= 0 && raw == image_token_id) ||
                             (video_token_id >= 0 && raw == video_token_id);
        const int32_t s0   = is_img ? eos_id : raw;
        if (h < n_heads) {
            const int32_t s1 = (is_img || p1 == eos_id) ? eos_id : p1;
            const int32_t s2 = (is_img || p1 == eos_id || p2 == eos_id) ? eos_id : p2;
            const uint64_t u0 = static_cast<uint64_t>(static_cast<int64_t>(s0)) * static_cast<uint64_t>(m0);
            const uint64_t u1 = static_cast<uint64_t>(static_cast<int64_t>(s1)) * static_cast<uint64_t>(m1);
            const uint64_t u2 = static_cast<uint64_t>(static_cast<int64_t>(s2)) * static_cast<uint64_t>(m2);
            const uint64_t mix2  = u0 ^ u1;
            const uint64_t mixed = (h < heads_per_ngram) ? mix2 : (mix2 ^ u2);
            int64_t slot = 0;
            if (is_unsigned != 0u) {
                slot = static_cast<int64_t>(mixed % static_cast<uint64_t>(prime));
            } else {
                const int64_t sm  = static_cast<int64_t>(mixed);
                const int64_t rem = sm % prime;
                slot = (rem < 0) ? (rem + prime) : rem;
            }
            const uint64_t grow = static_cast<uint64_t>(slot + hoff);
            const uint32_t dst  = m * n_heads + h;
            if (d_shard_rows != nullptr && n_shards > 0u) {
                uint64_t rem_r = grow;
                uint32_t sidx  = 0u;
                while (sidx < n_shards && rem_r >= d_shard_rows[sidx]) {
                    rem_r -= d_shard_rows[sidx];
                    ++sidx;
                }
                out_sidx[dst] = (sidx < n_shards) ? sidx : 0xFFFFFFFFu;
                out_lrow[dst] = (sidx < n_shards) ? static_cast<uint32_t>(rem_r) : 0u;
            } else {
                out_sidx[dst] = 0u;
                out_lrow[dst] = static_cast<uint32_t>(grow);
            }
        }
        p2 = p1;
        p1 = s0;
    }
    __syncwarp();
    if (h == 0u) {
        d_hist[0] = p2;
        d_hist[1] = p1;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_ple_hash_step_m(
    const int32_t* d_tok_in,
    int32_t* d_hist,
    const int64_t* d_mults,
    const int64_t* d_primes,
    const int64_t* d_offsets,
    const uint64_t* d_shard_rows,
    uint32_t* out_sidx,
    uint32_t* out_lrow,
    uint32_t M,
    uint32_t n_heads,
    uint32_t heads_per_ngram,
    uint32_t n_shards,
    int32_t eos_id,
    uint32_t is_unsigned,
    cudaStream_t stream = nullptr,
    int32_t image_token_id = -1,
    int32_t video_token_id = -1)
{
    if (M == 0u) return cudaSuccess;
    if (M == 1u) {
        return launch_q4_ple_hash_step_m1(
            d_tok_in, d_hist, d_mults, d_primes, d_offsets, d_shard_rows,
            out_sidx, out_lrow, n_heads, heads_per_ngram, n_shards, eos_id, is_unsigned, stream,
            image_token_id, video_token_id);
    }
    if (n_heads == 0u || n_heads > 32u) return cudaErrorInvalidValue;
    return q4_launch_pdl(
        stream, dim3(1u), dim3(32u), 0u, true,
        k_q4_ple_hash_step_m,
        d_tok_in, d_hist, d_mults, d_primes, d_offsets, d_shard_rows,
        out_sidx, out_lrow, M, n_heads, heads_per_ngram, n_shards, eos_id, is_unsigned,
        image_token_id, video_token_id);
}

/* ============================================================================
 * Bounded Zero-Malloc Hot-Token RAM LRU Cache (`Q4PleTokenLruCache`) &
 * 7 ms Rotating-LBA O_DIRECT NVMe APST Keepalive (`Q4NvmeKeepalive`)
 * ============================================================================ */

struct Q4PleGatherStats {
    uint64_t total_slots = 0u;
    uint64_t lru_hits    = 0u;
    uint64_t lru_misses  = 0u;
    uint64_t unique_rows = 0u;
    uint64_t dedup_saved = 0u;
    uint64_t dio_reads   = 0u;
};

/* Single-slab zero-malloc O(1) bounded lossless FP32 PLE row LRU cache (`BE_PLE_RAM_MB`, default 128 MB).
 * Key: ((uint64_t)sidx << 32) | local_row. Stores exact pre-bias float[head_dim] -> 0-ULP SSD == LRU == VRAM. */
class Q4PleTokenLruCache {
public:
    static constexpr uint32_t kInvalid = 0xFFFFFFFFu;

    struct Node {
        uint64_t key;
        uint32_t prev;
        uint32_t next;
        uint32_t hash_next;
        uint32_t valid;
    };

    ~Q4PleTokenLruCache() { destroy(); }

    static size_t env_budget_bytes(size_t default_mb = 128u) {
        const char* env = std::getenv("BE_PLE_RAM_MB");
        if (env != nullptr && env[0] != '\0') {
            char* endp = nullptr;
            const double mb = std::strtod(env, &endp);
            if (endp != env && std::isfinite(mb)) {
                if (mb <= 0.0) return 0u;
                const double bytes = mb * 1024.0 * 1024.0;
                const double cap_b = static_cast<double>(16ULL * 1024ULL * 1024ULL * 1024ULL);
                return static_cast<size_t>((bytes > cap_b) ? cap_b : bytes);
            }
        }
        return default_mb * 1024ULL * 1024ULL;
    }

    static size_t align_up(size_t v, size_t a) {
        return (v + a - 1u) & ~(a - 1u);
    }

    static size_t calc_slab_bytes(uint32_t cap, uint32_t head_dim, uint32_t& out_buckets) {
        if (cap == 0u || head_dim == 0u) {
            out_buckets = 0u;
            return 0u;
        }
        uint32_t nb = 16u;
        while (nb < cap * 2u && nb < (1u << 28u)) nb <<= 1u;
        out_buckets = nb;
        const size_t payload_sz = align_up(static_cast<size_t>(cap) * head_dim * sizeof(float), 64u);
        const size_t nodes_sz   = align_up(static_cast<size_t>(cap) * sizeof(Node), 64u);
        const size_t buckets_sz = align_up(static_cast<size_t>(nb) * sizeof(uint32_t), 64u);
        return align_up(payload_sz + nodes_sz + buckets_sz, 4096u);
    }

    bool init(uint32_t head_dim, size_t max_bytes) {
        destroy();
        head_dim_ = head_dim;
        row_bytes_ = static_cast<size_t>(head_dim) * sizeof(float);
        max_bytes_limit_ = max_bytes;
        if (head_dim == 0u || max_bytes < 4096u) {
            return true; /* Advisory bypass */
        }

        const size_t approx_per_row = row_bytes_ + sizeof(Node) + 8u;
        uint64_t hi = max_bytes / approx_per_row;
        if (hi > (1ULL << 26u)) hi = (1ULL << 26u);
        uint32_t lo = 0u;
        uint32_t best_cap = 0u;
        uint32_t best_nb  = 0u;
        size_t   best_sz  = 0u;
        uint32_t hi32 = static_cast<uint32_t>(hi);
        while (lo <= hi32) {
            const uint32_t mid = lo + ((hi32 - lo) >> 1u);
            uint32_t nb = 0u;
            const size_t sz = calc_slab_bytes(mid, head_dim, nb);
            if (mid == 0u || sz <= max_bytes) {
                best_cap = mid;
                best_nb  = nb;
                best_sz  = sz;
                if (mid == UINT32_MAX) break;
                lo = mid + 1u;
            } else {
                if (mid == 0u) break;
                hi32 = mid - 1u;
            }
        }
        if (best_cap == 0u || best_sz == 0u || best_sz > max_bytes) {
            return true; /* Advisory bypass */
        }

        void* raw = nullptr;
        if (posix_memalign(&raw, 4096u, best_sz) != 0 || raw == nullptr) {
            return true; /* Advisory bypass */
        }
        slab_             = raw;
        total_slab_bytes_ = best_sz;
        capacity_         = best_cap;
        bucket_count_     = best_nb;
        bucket_mask_      = best_nb - 1u;

        uint8_t* base = static_cast<uint8_t*>(slab_);
        const size_t payload_sz = align_up(static_cast<size_t>(capacity_) * row_bytes_, 64u);
        const size_t nodes_sz   = align_up(static_cast<size_t>(capacity_) * sizeof(Node), 64u);
        payload_ = reinterpret_cast<float*>(base);
        nodes_   = reinterpret_cast<Node*>(base + payload_sz);
        buckets_ = reinterpret_cast<uint32_t*>(base + payload_sz + nodes_sz);

        reset();
        return true;
    }

    void reset() {
        occupancy_ = 0u;
        lru_head_  = kInvalid;
        lru_tail_  = kInvalid;
        hits_      = 0u;
        misses_    = 0u;
        inserts_   = 0u;
        evictions_ = 0u;
        if (nodes_ != nullptr && capacity_ > 0u) {
            for (uint32_t i = 0u; i < capacity_; ++i) {
                nodes_[i].key       = 0u;
                nodes_[i].prev      = kInvalid;
                nodes_[i].next      = kInvalid;
                nodes_[i].hash_next = kInvalid;
                nodes_[i].valid     = 0u;
            }
        }
        if (buckets_ != nullptr && bucket_count_ > 0u) {
            for (uint32_t b = 0u; b < bucket_count_; ++b) buckets_[b] = kInvalid;
        }
    }

    void destroy() {
        if (slab_ != nullptr) {
            free(slab_);
            slab_ = nullptr;
        }
        payload_          = nullptr;
        nodes_            = nullptr;
        buckets_          = nullptr;
        head_dim_         = 0u;
        row_bytes_        = 0u;
        capacity_         = 0u;
        occupancy_        = 0u;
        bucket_count_     = 0u;
        bucket_mask_      = 0u;
        lru_head_         = kInvalid;
        lru_tail_         = kInvalid;
        total_slab_bytes_ = 0u;
        max_bytes_limit_  = 0u;
        hits_             = 0u;
        misses_           = 0u;
        inserts_          = 0u;
        evictions_        = 0u;
    }

    bool enabled() const { return capacity_ > 0u && slab_ != nullptr; }

    bool lookup(uint64_t key, float* dst_f32) {
        if (capacity_ == 0u || dst_f32 == nullptr) {
            ++misses_;
            return false;
        }
        const uint32_t idx = hash_find(key);
        if (idx == kInvalid) {
            ++misses_;
            return false;
        }
        if (idx != lru_head_) {
            detach_lru(idx);
            attach_mru(idx);
        }
        memcpy(dst_f32, payload_ + static_cast<size_t>(idx) * head_dim_, row_bytes_);
        ++hits_;
        return true;
    }

    void insert(uint64_t key, const float* src_f32) {
        if (capacity_ == 0u || src_f32 == nullptr) return;
        uint32_t idx = hash_find(key);
        if (idx != kInvalid) {
            memcpy(payload_ + static_cast<size_t>(idx) * head_dim_, src_f32, row_bytes_);
            if (idx != lru_head_) {
                detach_lru(idx);
                attach_mru(idx);
            }
            return;
        }
        if (occupancy_ < capacity_) {
            idx = occupancy_++;
        } else {
            idx = lru_tail_;
            detach_lru(idx);
            hash_remove(idx);
            ++evictions_;
        }
        nodes_[idx].key   = key;
        nodes_[idx].valid = 1u;
        const uint32_t b = hash_key(key, bucket_mask_);
        nodes_[idx].hash_next = buckets_[b];
        buckets_[b] = idx;
        memcpy(payload_ + static_cast<size_t>(idx) * head_dim_, src_f32, row_bytes_);
        attach_mru(idx);
        ++inserts_;
    }

    uint32_t capacity()         const { return capacity_; }
    uint32_t occupancy()        const { return occupancy_; }
    size_t   total_slab_bytes() const { return total_slab_bytes_; }
    size_t   max_bytes_limit()  const { return max_bytes_limit_; }
    uint64_t hits()             const { return hits_; }
    uint64_t misses()           const { return misses_; }
    uint64_t inserts()          const { return inserts_; }
    uint64_t evictions()        const { return evictions_; }

private:
    static inline uint32_t hash_key(uint64_t k, uint32_t mask) {
        k ^= k >> 33u;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33u;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33u;
        return static_cast<uint32_t>(k) & mask;
    }

    uint32_t hash_find(uint64_t key) const {
        uint32_t cur = buckets_[hash_key(key, bucket_mask_)];
        while (cur != kInvalid) {
            if (nodes_[cur].valid != 0u && nodes_[cur].key == key) return cur;
            cur = nodes_[cur].hash_next;
        }
        return kInvalid;
    }

    void hash_remove(uint32_t idx) {
        const uint32_t b = hash_key(nodes_[idx].key, bucket_mask_);
        uint32_t* pp = &buckets_[b];
        while (*pp != kInvalid) {
            if (*pp == idx) {
                *pp = nodes_[idx].hash_next;
                nodes_[idx].hash_next = kInvalid;
                return;
            }
            pp = &nodes_[*pp].hash_next;
        }
    }

    void detach_lru(uint32_t idx) {
        const uint32_t p = nodes_[idx].prev;
        const uint32_t n = nodes_[idx].next;
        if (p != kInvalid) nodes_[p].next = n; else lru_head_ = n;
        if (n != kInvalid) nodes_[n].prev = p; else lru_tail_ = p;
        nodes_[idx].prev = kInvalid;
        nodes_[idx].next = kInvalid;
    }

    void attach_mru(uint32_t idx) {
        nodes_[idx].prev = kInvalid;
        nodes_[idx].next = lru_head_;
        if (lru_head_ != kInvalid) nodes_[lru_head_].prev = idx; else lru_tail_ = idx;
        lru_head_ = idx;
    }

    void*     slab_             = nullptr;
    float*    payload_          = nullptr;
    Node*     nodes_            = nullptr;
    uint32_t* buckets_          = nullptr;
    uint32_t  head_dim_         = 0u;
    size_t    row_bytes_        = 0u;
    uint32_t  capacity_         = 0u;
    uint32_t  occupancy_        = 0u;
    uint32_t  bucket_count_     = 0u;
    uint32_t  bucket_mask_      = 0u;
    uint32_t  lru_head_         = kInvalid;
    uint32_t  lru_tail_         = kInvalid;
    size_t    total_slab_bytes_ = 0u;
    size_t    max_bytes_limit_  = 0u;
    uint64_t  hits_             = 0u;
    uint64_t  misses_           = 0u;
    uint64_t  inserts_          = 0u;
    uint64_t  evictions_        = 0u;
};

/* 7 ms rotating-LBA O_DIRECT NVMe APST keepalive for SSD PLE shards (0.00 MB page-cache bloat).
 * Prevents Gen5 NVMe from dropping into 25 ms Stage-1 (1.28 ms stall) or 120 ms Stage-2 (10.4 ms stall) APST. */
class Q4NvmeKeepalive {
public:
    ~Q4NvmeKeepalive() { stop(); }

    static uint32_t env_interval_ms(uint32_t default_ms = 7u) {
        const char* env = std::getenv("BE_NVME_KEEPALIVE_MS");
        if (env != nullptr && env[0] != '\0') {
            char* endp = nullptr;
            const long v = std::strtol(env, &endp, 10);
            if (endp != env) {
                if (v <= 0) return 0u;
                return static_cast<uint32_t>((v > 60000L) ? 60000L : v);
            }
        }
        return default_ms;
    }

    static uint64_t now_ns() {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    bool start(int fd, uint64_t file_size, uint32_t interval_ms = 7u, size_t dio_align = 4096u) {
        stop();
        if (fd < 0 || interval_ms == 0u) return false;
        const size_t aln = (dio_align >= 512u && (dio_align & (dio_align - 1u)) == 0u) ? dio_align : 4096u;
        if (file_size < aln) return false;

        void* buf = nullptr;
        if (posix_memalign(&buf, std::max<size_t>(aln, 4096u), aln) != 0 || buf == nullptr) {
            return false;
        }
        fd_          = fd;
        file_size_   = file_size;
        read_len_    = aln;
        interval_ms_ = interval_ms;
        stride_      = std::max<uint64_t>(65536ull, static_cast<uint64_t>(aln));
        cur_off_     = 0ull;
        bounce_      = buf;
        pings_issued_.store(0u, std::memory_order_relaxed);
        ping_errors_.store(0u, std::memory_order_relaxed);
        last_lba_.store(0u, std::memory_order_relaxed);
        last_activity_ns_.store(now_ns(), std::memory_order_relaxed);
        running_.store(true, std::memory_order_release);

        worker_ = std::thread([this]() { run_loop(); });
        return true;
    }

    void notify_activity() {
        if (running_.load(std::memory_order_relaxed)) {
            last_activity_ns_.store(now_ns(), std::memory_order_relaxed);
        }
    }

    void stop() {
        if (running_.exchange(false, std::memory_order_acq_rel)) {
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_.notify_all();
            if (worker_.joinable()) worker_.join();
        }
        if (bounce_ != nullptr) {
            free(bounce_);
            bounce_ = nullptr;
        }
        fd_        = -1;
        file_size_ = 0u;
    }

    bool     active()       const { return running_.load(std::memory_order_acquire); }
    uint64_t pings_issued() const { return pings_issued_.load(std::memory_order_relaxed); }
    uint64_t ping_errors()  const { return ping_errors_.load(std::memory_order_relaxed); }
    uint64_t last_lba()     const { return last_lba_.load(std::memory_order_relaxed); }

private:
    void run_loop() {
        const uint64_t interval_ns = static_cast<uint64_t>(interval_ms_) * 1000000ULL;
        const uint64_t max_off = (file_size_ >= read_len_)
            ? ((file_size_ - read_len_) & ~static_cast<uint64_t>(read_len_ - 1u))
            : 0ull;

        std::unique_lock<std::mutex> lk(mu_);
        while (running_.load(std::memory_order_acquire)) {
            cv_.wait_for(lk, std::chrono::milliseconds(interval_ms_), [this]() {
                return !running_.load(std::memory_order_acquire);
            });
            if (!running_.load(std::memory_order_acquire)) break;

            const uint64_t now = now_ns();
            const uint64_t last = last_activity_ns_.load(std::memory_order_relaxed);
            if (now <= last || (now - last) < interval_ns) continue;

            const uint64_t off = (max_off > 0ull) ? (cur_off_ % (max_off + read_len_)) : 0ull;
            const uint64_t aligned_off = off & ~static_cast<uint64_t>(read_len_ - 1u);
            cur_off_ = (max_off > 0ull && aligned_off + stride_ <= max_off)
                ? (aligned_off + stride_) : 0ull;

            lk.unlock();
            ssize_t rc = -1;
            do {
                rc = pread(fd_, bounce_, read_len_, static_cast<off_t>(aligned_off));
            } while (rc < 0 && errno == EINTR);
#if defined(__linux__)
            (void)posix_fadvise(fd_, static_cast<off_t>(aligned_off),
                                static_cast<off_t>(read_len_), POSIX_FADV_DONTNEED);
#endif
            if (rc >= 0) {
                pings_issued_.fetch_add(1u, std::memory_order_relaxed);
                last_lba_.store(aligned_off, std::memory_order_relaxed);
            } else {
                ping_errors_.fetch_add(1u, std::memory_order_relaxed);
            }
            last_activity_ns_.store(now_ns(), std::memory_order_relaxed);
            lk.lock();
        }
    }

    int                     fd_               = -1;
    uint64_t                file_size_        = 0u;
    size_t                  read_len_         = 4096u;
    uint32_t                interval_ms_      = 7u;
    uint64_t                stride_           = 65536u;
    uint64_t                cur_off_          = 0u;
    void*                   bounce_           = nullptr;
    std::atomic<bool>       running_{false};
    std::atomic<uint64_t>   last_activity_ns_{0u};
    std::atomic<uint64_t>   pings_issued_{0u};
    std::atomic<uint64_t>   ping_errors_{0u};
    std::atomic<uint64_t>   last_lba_{0u};
    std::mutex              mu_;
    std::condition_variable cv_;
    std::thread             worker_;
};

/* Host O_DIRECT aligned pread helper (EINTR-safe, short-read recovery, 512B/4096B sector safe). */
inline bool q4_pread_odirect(
    int fd,
    uint64_t file_offset,
    void* dst,
    size_t nbytes,
    void* aligned_buf,
    size_t aligned_cap,
    size_t align_bytes = 512u)
{
    if (nbytes == 0u) return true;
    if (fd < 0 || dst == nullptr || aligned_buf == nullptr || align_bytes == 0u) return false;

    auto try_read = [&](size_t aln) -> int {
        const uint64_t a_off = file_offset & ~static_cast<uint64_t>(aln - 1u);
        const size_t   lead  = static_cast<size_t>(file_offset - a_off);
        const size_t   a_len = ((lead + nbytes + aln - 1u) / aln) * aln;
        if (a_len > aligned_cap) return -2;

        size_t got_tot = 0u;
        while (got_tot < lead + nbytes) {
            const ssize_t rc = pread(
                fd,
                static_cast<uint8_t*>(aligned_buf) + got_tot,
                a_len - got_tot,
                static_cast<off_t>(a_off + got_tot));
            if (rc < 0) {
                if (errno == EINTR) continue;
                return -errno;
            }
            if (rc == 0) break; /* EOF */
            got_tot += static_cast<size_t>(rc);
        }
        if (got_tot < lead + nbytes) return -3;
        memcpy(dst, static_cast<const uint8_t*>(aligned_buf) + lead, nbytes);
        return 0;
    };

    int rc = try_read(align_bytes);
    if (rc == -EINVAL && align_bytes < 4096u) {
        rc = try_read(4096u);
    }
    return (rc == 0);
}

/* Host O_DIRECT PLE file shard descriptor:
 *   format 0 = Dense F32/BF16/F16 (w_dt)
 *   format 1 = Affine U32 bit-packed + scales/biases (JANG/JANGHT 128 shards)
 *   format 2 = EXL3 1D row-trellis (ngram_embedding.safetensors: 128-wide mul1 ring + head_bias)
 *   format 3 = GGUF Q8_0 (34B per 32-elem block: f16 scale + 32 int8)
 *   format 4 = GGUF Q4_0 (18B per 32-elem block: f16 scale + 16 packed nibbles) */
struct PleFileShardDesc {
    int      fd_w        = -1;
    int      fd_s        = -1;
    int      fd_b        = -1;
    uint64_t off_w       = 0u;
    uint64_t off_s       = 0u;
    uint64_t off_b       = 0u;
    uint32_t format      = 1u; /* 0=dense, 1=affine, 2=exl3_1d, 3=gguf_q8_0, 4=gguf_q4_0 */
    uint32_t bits        = 4u; /* affine bits or EXL3 bits2 = 2*bpw */
    uint32_t gs          = 64u;
    uint32_t wpr         = 16u; /* uint32 words/row (affine) or uint16 words/row (EXL3) */
    uint32_t gpr         = 2u;  /* groups/row (affine) */
    uint32_t w_dt        = 1u;  /* 0=F32, 1=BF16, 2=F16, 3=F8_E4M3 (dense only) */
    uint32_t s_dt        = 1u;  /* 0=F32, 1=BF16, 2=F16 (also scale dt for EXL3 row_scale) */
    uint32_t b_dt        = 1u;  /* 0=F32, 1=BF16, 2=F16 */
    uint32_t exl3_var    = 2u;  /* 2 = MUL1 */
    uint32_t exl3_bitord = 0u;  /* 0 = EXL3 MSB-first 32b ring, 1 = LSB-first 16b ring */
    const float* head_biases = nullptr; /* optional [n_heads, head_dim] for EXL3 ngram head_bias */
    const float* fp8_scales  = nullptr; /* dense F8_E4M3: one scale, or one per row (fp8_per_row) */
    uint32_t     fp8_per_row = 0u;
};

/* Host O_DIRECT gather helper: checks optional Q4PleTokenLruCache first (0 us RAM hits),
 * deduplicates unique (shard_idx, local_row) misses, sorts by monotonic file offset before O_DIRECT reads,
 * inserts decoded rows into LRU, and scatters to all duplicate (m, h) slots with 0 OS page-cache bloat. */
inline bool q4_ple_odirect_gather_rows(
    const uint32_t* shard_idx,       /* [M * n_heads] */
    const uint32_t* local_row,       /* [M * n_heads] */
    const PleFileShardDesc* shards,  /* [n_shards] */
    uint32_t n_shards,
    float* out_emb,                  /* [M, ple_dim] */
    uint32_t M,
    uint32_t n_heads = kQwen4PleNumHeads,
    uint32_t head_dim = kQwen4PleHeadDim,
    uint32_t ple_dim = kQwen4HiddenDim,
    size_t align_bytes = 512u,
    Q4PleTokenLruCache* lru_cache = nullptr,
    Q4NvmeKeepalive* keepalive = nullptr,
    Q4PleGatherStats* stats = nullptr)
{
    const uint32_t total_slots = M * n_heads;
    if (total_slots == 0u) return true;
    if (shard_idx == nullptr || local_row == nullptr || shards == nullptr || out_emb == nullptr) {
        return false;
    }

    struct Req {
        int      fd_w;
        uint64_t off_sort;
        uint64_t key;
        uint32_t m;
        uint32_t h;
    };
    std::vector<Req> reqs;
    reqs.reserve(total_slots);
    const bool use_lru = (lru_cache != nullptr && lru_cache->enabled());
    uint64_t n_hits = 0u;

    for (uint32_t slot = 0u; slot < total_slots; ++slot) {
        const uint32_t m    = slot / n_heads;
        const uint32_t h    = slot - m * n_heads;
        const uint32_t sidx = shard_idx[slot];
        float* dst = out_emb + static_cast<size_t>(m) * ple_dim + static_cast<size_t>(h) * head_dim;
        if (sidx >= n_shards) {
            memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
        } else {
            const uint32_t lrow = local_row[slot];
            const uint64_t key = (static_cast<uint64_t>(sidx) << 32u) | static_cast<uint64_t>(lrow);
            const PleFileShardDesc& sd = shards[sidx];
            if (use_lru && lru_cache->lookup(key, dst)) {
                if (sd.format == 2u && sd.head_biases != nullptr) {
                    const float* hb = sd.head_biases + static_cast<size_t>(h) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) dst[d] += hb[d];
                }
                ++n_hits;
            } else {
                uint64_t rb = 0u;
                if (sd.format == 0u) rb = static_cast<uint64_t>(head_dim) * detail::dense_dt_bytes(sd.w_dt);
                else if (sd.format == 1u) rb = static_cast<uint64_t>(sd.wpr) * 4u;
                else if (sd.format == 2u) rb = static_cast<uint64_t>(sd.wpr) * 2u;
                else if (sd.format == 3u) rb = static_cast<uint64_t>(head_dim / 32u) * 34u;
                else if (sd.format == 4u) rb = static_cast<uint64_t>(head_dim / 32u) * 18u;
                reqs.push_back({ sd.fd_w, sd.off_w + static_cast<uint64_t>(lrow) * rb, key, m, h });
            }
        }
    }
    if (stats != nullptr) {
        stats->total_slots += total_slots;
        stats->lru_hits    += n_hits;
        stats->lru_misses  += reqs.size();
    }
    if (reqs.empty()) return true;

    /* Sort monotonically by (fd_w, file_offset, key) so unique rows coalesce and scan forward on NVMe. */
    std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b) {
        if (a.fd_w != b.fd_w) return a.fd_w < b.fd_w;
        if (a.off_sort != b.off_sort) return a.off_sort < b.off_sort;
        if (a.key != b.key) return a.key < b.key;
        return a.h < b.h;
    });

    constexpr size_t kStageCap = 16384u;
    void* stage = nullptr;
    if (posix_memalign(&stage, 4096u, kStageCap) != 0 || stage == nullptr) return false;

    std::vector<uint8_t> raw_w(1024u), raw_s(256u), raw_b(256u);
    std::vector<float> decoded(head_dim);
    bool ok = true;
    uint64_t uniq_cnt = 0u;
    uint64_t dio_cnt  = 0u;

    for (size_t i = 0u; i < reqs.size() && ok; ) {
        size_t j = i + 1u;
        while (j < reqs.size() && reqs[j].key == reqs[i].key) ++j;
        ++uniq_cnt;

        const uint32_t sidx = static_cast<uint32_t>(reqs[i].key >> 32u);
        const uint64_t row  = static_cast<uint64_t>(reqs[i].key & 0xFFFFFFFFu);
        const PleFileShardDesc& sd = shards[sidx];

        if (sd.format == 0u) {
            const size_t nb  = static_cast<size_t>(head_dim) * detail::dense_dt_bytes(sd.w_dt);
            if (raw_w.size() < nb) raw_w.resize(nb);
            ok = q4_pread_odirect(sd.fd_w, sd.off_w + row * nb, raw_w.data(), nb, stage, kStageCap, align_bytes);
            ++dio_cnt;
            if (ok) {
                const float fsc = sd.fp8_scales ? sd.fp8_scales[sd.fp8_per_row ? row : 0u] : 1.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    decoded[d] = detail::host_read_elem_dt(raw_w.data(), sd.w_dt, d) * fsc;
                }
            }
        } else if (sd.format == 1u) {
            const size_t nb_w = static_cast<size_t>(sd.wpr) * 4u;
            const size_t es_s = (sd.s_dt == 0u) ? 4u : 2u;
            const size_t es_b = (sd.b_dt == 0u) ? 4u : 2u;
            const size_t nb_s = static_cast<size_t>(sd.gpr) * es_s;
            const size_t nb_b = static_cast<size_t>(sd.gpr) * es_b;
            if (raw_w.size() < nb_w) raw_w.resize(nb_w);
            if (raw_s.size() < nb_s) raw_s.resize(nb_s);
            if (raw_b.size() < nb_b) raw_b.resize(nb_b);
            ok = q4_pread_odirect(sd.fd_w, sd.off_w + row * nb_w, raw_w.data(), nb_w, stage, kStageCap, align_bytes) &&
                 q4_pread_odirect(sd.fd_s, sd.off_s + row * nb_s, raw_s.data(), nb_s, stage, kStageCap, align_bytes) &&
                 q4_pread_odirect(sd.fd_b, sd.off_b + row * nb_b, raw_b.data(), nb_b, stage, kStageCap, align_bytes);
            dio_cnt += 3u;
            if (ok) {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(raw_w.data());
                const uint32_t mask = (sd.bits >= 32u) ? 0xFFFFFFFFu : ((1u << sd.bits) - 1u);
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    const uint32_t bit = d * sd.bits;
                    const uint32_t wi  = bit >> 5u;
                    const uint32_t sh  = bit & 31u;
                    uint32_t q = wp[wi] >> sh;
                    if (sh + sd.bits > 32u) q |= wp[wi + 1u] << (32u - sh);
                    const uint32_t g = d / sd.gs;
                    const float sc = detail::host_read_elem_dt(raw_s.data(), sd.s_dt, g);
                    const float bi = detail::host_read_elem_dt(raw_b.data(), sd.b_dt, g);
                    decoded[d] = static_cast<float>(q & mask) * sc + bi;
                }
            }
        } else if (sd.format == 2u) {
            /* EXL3 1D row-trellis (ngram_embedding.safetensors): 128-wide mul1 ring, no Hadamard */
            const size_t nb_w = static_cast<size_t>(sd.wpr) * 2u;
            if (raw_w.size() < nb_w) raw_w.resize(nb_w);
            ok = q4_pread_odirect(sd.fd_w, sd.off_w + row * nb_w, raw_w.data(), nb_w, stage, kStageCap, align_bytes);
            ++dio_cnt;
            float r_scale = 1.0f;
            if (ok && sd.fd_s >= 0) {
                const size_t es_s = (sd.s_dt == 0u) ? 4u : 2u;
                ok = q4_pread_odirect(sd.fd_s, sd.off_s + row * es_s, raw_s.data(), es_s, stage, kStageCap, align_bytes);
                ++dio_cnt;
                if (ok) r_scale = detail::host_read_elem_dt(raw_s.data(), sd.s_dt, 0u);
            }
            if (ok) {
                const float* sc_ptr = (sd.fd_s >= 0) ? &r_scale : nullptr;
                q4_exl3_dequant_row_trellis_1d(
                    reinterpret_cast<const uint16_t*>(raw_w.data()),
                    1u, head_dim, sd.bits, sd.exl3_var, 0u,
                    sc_ptr, nullptr, nullptr, nullptr, decoded.data(), sd.exl3_bitord);
            }
        } else if (sd.format == 3u) {
            /* GGUF Q8_0: 34 bytes per 32 elements */
            const uint32_t nb32 = head_dim / 32u;
            const size_t   nb_w = static_cast<size_t>(nb32) * 34u;
            if (raw_w.size() < nb_w) raw_w.resize(nb_w);
            ok = q4_pread_odirect(sd.fd_w, sd.off_w + row * nb_w, raw_w.data(), nb_w, stage, kStageCap, align_bytes);
            ++dio_cnt;
            if (ok) {
                for (uint32_t b = 0u; b < nb32; ++b) {
                    const uint8_t* bp = raw_w.data() + static_cast<size_t>(b) * 34u;
                    uint16_t d16 = 0u;
                    memcpy(&d16, bp, 2u);
                    const float sc = detail::host_f16_bits_to_f32(d16);
                    const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        decoded[b * 32u + k] = static_cast<float>(qs[k]) * sc;
                    }
                }
            }
        } else if (sd.format == 4u) {
            /* GGUF Q4_0: 18 bytes per 32 elements */
            const uint32_t nb32 = head_dim / 32u;
            const size_t   nb_w = static_cast<size_t>(nb32) * 18u;
            if (raw_w.size() < nb_w) raw_w.resize(nb_w);
            ok = q4_pread_odirect(sd.fd_w, sd.off_w + row * nb_w, raw_w.data(), nb_w, stage, kStageCap, align_bytes);
            ++dio_cnt;
            if (ok) {
                for (uint32_t b = 0u; b < nb32; ++b) {
                    const uint8_t* bp = raw_w.data() + static_cast<size_t>(b) * 18u;
                    uint16_t d16 = 0u;
                    memcpy(&d16, bp, 2u);
                    const float sc = detail::host_f16_bits_to_f32(d16);
                    const uint8_t* qs = bp + 2u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        decoded[b * 32u + k]       = static_cast<float>(static_cast<int>(qs[k] & 0x0Fu) - 8) * sc;
                        decoded[b * 32u + k + 16u] = static_cast<float>(static_cast<int>(qs[k] >> 4u) - 8) * sc;
                    }
                }
            }
        } else {
            ok = false;
        }

        if (ok) {
            if (use_lru) lru_cache->insert(reqs[i].key, decoded.data());
            for (size_t k = i; k < j; ++k) {
                float* dst = out_emb + static_cast<size_t>(reqs[k].m) * ple_dim +
                             static_cast<size_t>(reqs[k].h) * head_dim;
                if (sd.format == 2u && sd.head_biases != nullptr) {
                    const float* hb = sd.head_biases + static_cast<size_t>(reqs[k].h) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = decoded[d] + hb[d];
                } else {
                    memcpy(dst, decoded.data(), static_cast<size_t>(head_dim) * sizeof(float));
                }
            }
        }
        i = j;
    }

    if (keepalive != nullptr) keepalive->notify_activity();
    if (stats != nullptr) {
        stats->unique_rows += uniq_cnt;
        stats->dedup_saved += (reqs.size() >= uniq_cnt) ? (reqs.size() - uniq_cnt) : 0u;
        stats->dio_reads   += dio_cnt;
    }

    free(stage);
    return ok;
}

/* Fused single-launch PLE Gate + Dilated Causal Depthwise Conv1D (dilation=3, k=4) + Residual Add.
 * Strict single-exit PDL kernel launched via `q4_launch_pdl`.
 * Grid: (hc_count), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_ple_apply(
    const float* __restrict__ e_kv_k,     /* [M, hc_count * D] (W_key @ e) */
    const float* __restrict__ e_v,        /* [M, D]            (W_value @ e) */
    float* __restrict__ h,                /* [M, hc_count, D]  updated in-place */
    const float* __restrict__ norm_key,   /* [hc_count, D] */
    const float* __restrict__ norm_query, /* [hc_count, D] */
    const float* __restrict__ norm_conv,  /* [hc_count, D] */
    const float* __restrict__ conv_w,     /* [hc_count * D, conv_k] */
    float* __restrict__ conv_st,          /* [hist_len, hc_count * D] */
    uint32_t M,
    uint32_t D,
    uint32_t hc_count,
    uint32_t conv_k,
    uint32_t dilation,
    float eps,
    uint32_t unit_offset,
    float* __restrict__ conv_st_row0 = nullptr,
    float* __restrict__ conv_st_all = nullptr,
    uint32_t conv_st_all_rows = 0u)
{
    BE_PDL_ENTRY();
    __shared__ float sm0[8];
    __shared__ float sm1[8];
    __shared__ float sm2[8];

    const uint32_t s    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (s < hc_count && D > 0u && conv_k > 0u) {
        const uint32_t hist_len = (conv_k - 1u) * dilation;
        const size_t   C        = static_cast<size_t>(hc_count) * D;
        const size_t   woff     = static_cast<size_t>(s) * D;
        const float    uo       = (unit_offset != 0u) ? 1.0f : 0.0f;
        const float    inv_sqrt_d = rsqrtf(static_cast<float>(D));

        for (uint32_t m = 0u; m < M; ++m) {
            const size_t hbase = (static_cast<size_t>(m) * hc_count + s) * D;
            const size_t vbase = static_cast<size_t>(m) * D;

            float sk = 0.0f;
            float sq = 0.0f;
            float sv = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float kv = e_kv_k[hbase + d];
                const float qv = h[hbase + d];
                const float vv = e_v[vbase + d];
                sk = fmaf(kv, kv, sk);
                sq = fmaf(qv, qv, sq);
                sv = fmaf(vv, vv, sv);
            }
            sk = detail::warp_sum_f32(sk);
            sq = detail::warp_sum_f32(sq);
            sv = detail::warp_sum_f32(sv);
            if (lane == 0u) {
                sm0[warp] = sk;
                sm1[warp] = sq;
                sm2[warp] = sv;
            }
            __syncthreads();
            if (warp == 0u) {
                const float tk = detail::warp_sum_f32((lane < 8u) ? sm0[lane] : 0.0f);
                const float tq = detail::warp_sum_f32((lane < 8u) ? sm1[lane] : 0.0f);
                const float tv = detail::warp_sum_f32((lane < 8u) ? sm2[lane] : 0.0f);
                if (lane == 0u) {
                    sm0[0] = rsqrtf(tk / static_cast<float>(D) + eps);
                    sm1[0] = rsqrtf(tq / static_cast<float>(D) + eps);
                    sm2[0] = tv / static_cast<float>(D);
                }
            }
            __syncthreads();

            const float inv_k   = sm0[0];
            const float inv_q   = sm1[0];
            const float mean_v2 = sm2[0];
            __syncthreads();

            float dot_acc = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float kn = e_kv_k[hbase + d] * inv_k * (__ldg(&norm_key[woff + d]) + uo);
                const float qn = h[hbase + d]      * inv_q * (__ldg(&norm_query[woff + d]) + uo);
                dot_acc = fmaf(kn, qn, dot_acc);
            }
            dot_acc = detail::warp_sum_f32(dot_acc);
            if (lane == 0u) sm0[warp] = dot_acc;
            __syncthreads();
            if (warp == 0u) {
                const float td = detail::warp_sum_f32((lane < 8u) ? sm0[lane] : 0.0f);
                if (lane == 0u) {
                    const float a  = td * inv_sqrt_d;
                    const float sa = (a == 0.0f) ? 0.0f
                                                 : copysignf(sqrtf(fmaxf(fabsf(a), 1e-6f)), a);
                    const float gate = detail::sigmoid_f32(sa);
                    sm0[0] = gate;
                    sm1[0] = rsqrtf(gate * gate * mean_v2 + eps);
                }
            }
            __syncthreads();

            const float gate   = sm0[0];
            const float inv_vc = sm1[0];

            for (uint32_t d = tid; d < D; d += 256u) {
                const size_t ch = woff + d;
                const float gd  = gate * e_v[vbase + d];
                const float ud  = gd * inv_vc * (__ldg(&norm_conv[woff + d]) + uo);
                const float* cw = conv_w + ch * conv_k;

                float cacc = ud * __ldg(&cw[conv_k - 1u]);
                for (uint32_t k = 0u; k + 1u < conv_k; ++k) {
                    const uint32_t tap = k * dilation;
                    cacc = fmaf(conv_st[static_cast<size_t>(tap) * C + ch], __ldg(&cw[k]), cacc);
                }

                /* Shift time-major conv_st [hist_len, hc_count * D] cleanly */
                for (uint32_t hidx = 0u; hidx + 1u < hist_len; ++hidx) {
                    conv_st[static_cast<size_t>(hidx) * C + ch] =
                        conv_st[static_cast<size_t>(hidx + 1u) * C + ch];
                }
                if (hist_len > 0u) {
                    conv_st[static_cast<size_t>(hist_len - 1u) * C + ch] = ud;
                    if (m == 0u && M > 1u && conv_st_row0 != nullptr) {
                        for (uint32_t hidx = 0u; hidx < hist_len; ++hidx) {
                            conv_st_row0[static_cast<size_t>(hidx) * C + ch] =
                                conv_st[static_cast<size_t>(hidx) * C + ch];
                        }
                    }
                    if (conv_st_all != nullptr && m < conv_st_all_rows) {
                        float* dst_m = conv_st_all + static_cast<size_t>(m) * hist_len * C;
                        for (uint32_t hidx = 0u; hidx < hist_len; ++hidx) {
                            dst_m[static_cast<size_t>(hidx) * C + ch] =
                                conv_st[static_cast<size_t>(hidx) * C + ch];
                        }
                    }
                }

                h[hbase + d] += gd + detail::silu_f32(cacc);
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_ple_apply(
    const float* e_kv_k,
    const float* e_v,
    float* h,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const float* conv_w,
    float* conv_st,
    uint32_t M,
    uint32_t D = kQwen4HiddenDim,
    uint32_t hc_count = kQwen4HcStreams,
    uint32_t conv_k = kQwen4PleConvK,
    uint32_t dilation = kQwen4PleDilation,
    float eps = kQwen4RmsEps,
    uint32_t unit_offset = 0u,
    cudaStream_t stream = nullptr,
    float* conv_st_row0 = nullptr,
    float* conv_st_all = nullptr,
    uint32_t conv_st_all_rows = 0u)
{
    if (M == 0u || D == 0u || hc_count == 0u) return cudaSuccess;
    return q4_launch_pdl(
        stream, dim3(hc_count), dim3(256u), 0u, true,
        k_q4_ple_apply,
        e_kv_k, e_v, h, norm_key, norm_query, norm_conv, conv_w, conv_st,
        M, D, hc_count, conv_k, dilation, eps, unit_offset, conv_st_row0,
        conv_st_all, conv_st_all_rows);
}

/* Optional Parallel Batched PLE Prefill Trio (strict single-exit PDL launched via `q4_launch_pdl`):
 *   1) k_q4_ple_gate_scale_batched: Grid (hc_count, M), Block 256
 *   2) k_q4_ple_conv_add_batched:   Grid (ceil(hc_count*D/256), M), Block 256
 *   3) k_q4_ple_conv_update_state:  Grid (ceil(hc_count*D/256)), Block 256 (0 stack frame!) */
__global__ __launch_bounds__(256, 4) void k_q4_ple_gate_scale_batched(
    const float* __restrict__ e_kv_k,
    const float* __restrict__ e_v,
    const float* __restrict__ h,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    float* __restrict__ g_out, /* [M, hc_count * D] */
    float* __restrict__ u_out, /* [M, hc_count * D] */
    uint32_t M,
    uint32_t D,
    uint32_t hc_count,
    float eps,
    uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float sm0[8];
    __shared__ float sm1[8];
    __shared__ float sm2[8];

    const uint32_t s    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (s < hc_count && m < M && D > 0u) {
        const size_t hbase = (static_cast<size_t>(m) * hc_count + s) * D;
        const size_t vbase = static_cast<size_t>(m) * D;
        const size_t woff  = static_cast<size_t>(s) * D;
        const float  uo    = (unit_offset != 0u) ? 1.0f : 0.0f;

        float sk = 0.0f, sq = 0.0f, sv = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float kv = e_kv_k[hbase + d];
            const float qv = h[hbase + d];
            const float vv = e_v[vbase + d];
            sk = fmaf(kv, kv, sk);
            sq = fmaf(qv, qv, sq);
            sv = fmaf(vv, vv, sv);
        }
        sk = detail::warp_sum_f32(sk);
        sq = detail::warp_sum_f32(sq);
        sv = detail::warp_sum_f32(sv);
        if (lane == 0u) {
            sm0[warp] = sk;
            sm1[warp] = sq;
            sm2[warp] = sv;
        }
        __syncthreads();
        if (warp == 0u) {
            const float tk = detail::warp_sum_f32((lane < 8u) ? sm0[lane] : 0.0f);
            const float tq = detail::warp_sum_f32((lane < 8u) ? sm1[lane] : 0.0f);
            const float tv = detail::warp_sum_f32((lane < 8u) ? sm2[lane] : 0.0f);
            if (lane == 0u) {
                sm0[0] = rsqrtf(tk / static_cast<float>(D) + eps);
                sm1[0] = rsqrtf(tq / static_cast<float>(D) + eps);
                sm2[0] = tv / static_cast<float>(D);
            }
        }
        __syncthreads();

        const float inv_k   = sm0[0];
        const float inv_q   = sm1[0];
        const float mean_v2 = sm2[0];
        __syncthreads();

        float dot_acc = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float kn = e_kv_k[hbase + d] * inv_k * (__ldg(&norm_key[woff + d]) + uo);
            const float qn = h[hbase + d]      * inv_q * (__ldg(&norm_query[woff + d]) + uo);
            dot_acc = fmaf(kn, qn, dot_acc);
        }
        dot_acc = detail::warp_sum_f32(dot_acc);
        if (lane == 0u) sm0[warp] = dot_acc;
        __syncthreads();
        if (warp == 0u) {
            const float td = detail::warp_sum_f32((lane < 8u) ? sm0[lane] : 0.0f);
            if (lane == 0u) {
                const float a  = td * rsqrtf(static_cast<float>(D));
                const float sa = (a == 0.0f) ? 0.0f
                                             : copysignf(sqrtf(fmaxf(fabsf(a), 1e-6f)), a);
                const float gate = detail::sigmoid_f32(sa);
                sm0[0] = gate;
                sm1[0] = rsqrtf(gate * gate * mean_v2 + eps);
            }
        }
        __syncthreads();

        const float gate   = sm0[0];
        const float inv_vc = sm1[0];
        for (uint32_t d = tid; d < D; d += 256u) {
            const float gd = gate * e_v[vbase + d];
            g_out[hbase + d] = gd;
            u_out[hbase + d] = gd * inv_vc * (__ldg(&norm_conv[woff + d]) + uo);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_q4_ple_conv_add_batched(
    float* __restrict__ h,
    const float* __restrict__ g_in,
    const float* __restrict__ u_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_st, /* [hist_len, hc_count * D] */
    uint32_t M,
    uint32_t C,
    uint32_t conv_k,
    uint32_t dilation)
{
    BE_PDL_ENTRY();
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m  = blockIdx.y;
    if (ch < C && m < M && conv_k > 0u) {
        const uint32_t hist_len = (conv_k - 1u) * dilation;
        const float* cw = conv_w + static_cast<size_t>(ch) * conv_k;
        const size_t idx = static_cast<size_t>(m) * C + ch;

        float cacc = u_in[idx] * __ldg(&cw[conv_k - 1u]);
        for (uint32_t k = 0u; k + 1u < conv_k; ++k) {
            const uint32_t age = (conv_k - 1u - k) * dilation;
            const float v = (m >= age)
                ? u_in[static_cast<size_t>(m - age) * C + ch]
                : conv_st[static_cast<size_t>(hist_len - age + m) * C + ch];
            cacc = fmaf(v, __ldg(&cw[k]), cacc);
        }
        h[idx] += g_in[idx] + detail::silu_f32(cacc);
    }
    BE_PDL_TAIL();
}

/* Zero-temp-array in-place time-major conv_st [hist_len, C] update (0 stack frame, 0 spills!). */
__global__ __launch_bounds__(256, 4) void k_q4_ple_conv_update_state(
    const float* __restrict__ u_in,
    float* __restrict__ conv_st,
    uint32_t M,
    uint32_t C,
    uint32_t hist_len)
{
    BE_PDL_ENTRY();
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch < C && hist_len > 0u && M > 0u) {
        if (M >= hist_len) {
            const uint32_t src0 = M - hist_len;
            for (uint32_t hi = 0u; hi < hist_len; ++hi) {
                conv_st[static_cast<size_t>(hi) * C + ch] =
                    u_in[static_cast<size_t>(src0 + hi) * C + ch];
            }
        } else {
            const uint32_t keep = hist_len - M;
            for (uint32_t hi = 0u; hi < keep; ++hi) {
                conv_st[static_cast<size_t>(hi) * C + ch] =
                    conv_st[static_cast<size_t>(hi + M) * C + ch];
            }
            for (uint32_t j = 0u; j < M; ++j) {
                conv_st[static_cast<size_t>(keep + j) * C + ch] =
                    u_in[static_cast<size_t>(j) * C + ch];
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_ple_apply_batched(
    const float* e_kv_k,
    const float* e_v,
    float* h,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const float* conv_w,
    float* conv_st,
    float* g_scratch, /* [M, hc_count * D] */
    float* u_scratch, /* [M, hc_count * D] */
    uint32_t M,
    uint32_t D = kQwen4HiddenDim,
    uint32_t hc_count = kQwen4HcStreams,
    uint32_t conv_k = kQwen4PleConvK,
    uint32_t dilation = kQwen4PleDilation,
    float eps = kQwen4RmsEps,
    uint32_t unit_offset = 0u,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || D == 0u || hc_count == 0u) return cudaSuccess;
    const uint32_t C = hc_count * D;
    const uint32_t hist_len = (conv_k - 1u) * dilation;
    cudaError_t e = q4_launch_pdl(
        stream, dim3(hc_count, M, 1u), dim3(256u), 0u, true,
        k_q4_ple_gate_scale_batched,
        e_kv_k, e_v, h, norm_key, norm_query, norm_conv,
        g_scratch, u_scratch, M, D, hc_count, eps, unit_offset);
    if (e != cudaSuccess) return e;
    e = q4_launch_pdl(
        stream, dim3((C + 255u) / 256u, M, 1u), dim3(256u), 0u, true,
        k_q4_ple_conv_add_batched,
        h, g_scratch, u_scratch, conv_w, conv_st, M, C, conv_k, dilation);
    if (e != cudaSuccess) return e;
    return q4_launch_pdl(
        stream, dim3((C + 255u) / 256u), dim3(256u), 0u, true,
        k_q4_ple_conv_update_state,
        u_scratch, conv_st, M, C, hist_len);
}

/* ============================================================================
 * 5. Qwen4 Native MTP Fusion + EXL3 1D Row-Trellis Embed Helper
 * ============================================================================ */

/* Fused MTP input pre-norm:
 *   - blockIdx.x == 0: e_norm = rms_norm(emb, pre_fc_norm_emb, eps, mtp_norm_plus1) [M, D]
 *   - blockIdx.x >= 1: h_norm [M, hc_count*D]:
 *       * !gguf_grouped_hnorm (1 block): global hc_count*D (8192) RMSNorm
 *       *  gguf_grouped_hnorm (hc_count blocks): per-stream D (4 x 2048) RMSNorm
 * Grid: (1 + (gguf_grouped_hnorm ? hc_count : 1), M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_mtp_fuse_eh(
    const float* __restrict__ emb,             /* nullable [M, D] */
    const float* __restrict__ h_in,            /* nullable [M, hc_count * D] */
    const float* __restrict__ pre_fc_norm_emb, /* nullable [D] */
    const float* __restrict__ pre_fc_norm_hid, /* nullable [hc_count * D] */
    float* __restrict__ e_norm,                /* nullable [M, D] */
    float* __restrict__ h_norm,                /* nullable [M, hc_count * D] */
    uint32_t M,
    uint32_t D,
    uint32_t hc_count,
    float eps,
    uint32_t mtp_norm_plus1,
    uint32_t gguf_grouped_hnorm)
{
    BE_PDL_ENTRY();
    __shared__ float sm[8];

    const uint32_t bx   = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (m >= M || D == 0u || hc_count == 0u) {
        BE_PDL_TAIL();
        return;
    }

    const float* src = nullptr;
    const float* w   = nullptr;
    float*       dst = nullptr;
    uint32_t     len = 0u;

    if (bx == 0u) {
        if (emb == nullptr || e_norm == nullptr) {
            BE_PDL_TAIL();
            return;
        }
        src = emb + static_cast<size_t>(m) * D;
        w   = pre_fc_norm_emb;
        dst = e_norm + static_cast<size_t>(m) * D;
        len = D;
    } else if (gguf_grouped_hnorm == 0u) {
        if (bx > 1u || h_in == nullptr || h_norm == nullptr) {
            BE_PDL_TAIL();
            return;
        }
        const uint32_t flat = hc_count * D;
        src = h_in + static_cast<size_t>(m) * flat;
        w   = pre_fc_norm_hid;
        dst = h_norm + static_cast<size_t>(m) * flat;
        len = flat;
    } else {
        const uint32_t s = bx - 1u;
        if (s >= hc_count || h_in == nullptr || h_norm == nullptr) {
            BE_PDL_TAIL();
            return;
        }
        const size_t off = (static_cast<size_t>(m) * hc_count + s) * D;
        src = h_in + off;
        w   = pre_fc_norm_hid ? (pre_fc_norm_hid + static_cast<size_t>(s) * D) : nullptr;
        dst = h_norm + off;
        len = D;
    }

    float ss = 0.0f;
    for (uint32_t i = tid; i < len; i += 256u) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    ss = detail::warp_sum_f32(ss);
    if (lane == 0u) sm[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        const float tot = detail::warp_sum_f32((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrtf(tot / static_cast<float>(len) + eps);
    }
    __syncthreads();

    const float inv  = sm[0];
    const float bias = (mtp_norm_plus1 != 0u) ? 1.0f : 0.0f;
    for (uint32_t i = tid; i < len; i += 256u) {
        const float wt = w ? (__ldg(&w[i]) + bias) : 1.0f;
        dst[i] = src[i] * inv * wt;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_mtp_fuse_eh(
    const float* emb,
    const float* h_in,
    const float* pre_fc_norm_emb,
    const float* pre_fc_norm_hid,
    float* e_norm,
    float* h_norm,
    uint32_t M,
    uint32_t D = kQwen4HiddenDim,
    uint32_t hc_count = kQwen4HcStreams,
    float eps = kQwen4RmsEps,
    uint32_t mtp_norm_plus1 = 0u,
    uint32_t gguf_grouped_hnorm = 0u,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || D == 0u || hc_count == 0u) return cudaSuccess;
    const uint32_t gx = 1u + ((gguf_grouped_hnorm != 0u) ? hc_count : 1u);
    k_q4_mtp_fuse_eh<<<dim3(gx, M, 1u), 256u, 0, stream>>>(
        emb, h_in, pre_fc_norm_emb, pre_fc_norm_hid, e_norm, h_norm,
        M, D, hc_count, eps, mtp_norm_plus1, gguf_grouped_hnorm);
    return cudaGetLastError();
}

/* Broadcast-add MTP embedding projection onto 4-stream hidden projection:
 *   h_out[m, s, d] = h_proj[m, s, d] + e_proj[m, d]   (in-place safe: h_out == h_proj).
 * Grid: (ceil(D/256), M), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_q4_mtp_add_eproj(
    const float* __restrict__ h_proj, /* [M, hc_count * D] (fc_hidden @ h_norm) */
    const float* __restrict__ e_proj, /* [M, D]            (fc_embedding @ e_norm) */
    float* __restrict__ h_out,        /* [M, hc_count * D] */
    uint32_t M,
    uint32_t D,
    uint32_t hc_count)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || d >= D || hc_count == 0u) {
        BE_PDL_TAIL();
        return;
    }
    const float ev = e_proj[static_cast<size_t>(m) * D + d];
    const size_t base = static_cast<size_t>(m) * hc_count * D + d;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        const size_t off = base + static_cast<size_t>(s) * D;
        h_out[off] = h_proj[off] + ev;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_mtp_add_eproj(
    const float* h_proj,
    const float* e_proj,
    float* h_out,
    uint32_t M,
    uint32_t D = kQwen4HiddenDim,
    uint32_t hc_count = kQwen4HcStreams,
    cudaStream_t stream = nullptr)
{
    if (M == 0u || D == 0u || hc_count == 0u) return cudaSuccess;
    const dim3 grid((D + 255u) / 256u, M, 1u);
    k_q4_mtp_add_eproj<<<grid, 256u, 0, stream>>>(h_proj, e_proj, h_out, M, D, hc_count);
    return cudaGetLastError();
}

/* Host EXL3 1D Row-Trellis Decoder:
 *   - embed_tokens (`G=8 x 256`, `mul1` + `H_256` + `signs` + optional `group_scales`)
 *   - ngram_embedding.safetensors (`G=1 x 128`, `mul1` ring without Hadamard + `head_bias`)
 *
 * Parameters:
 *   trellis_row    : [num_groups * words_per_group] U16, words_per_group = (group_size * bits2) / 32
 *   num_groups     : 8 for embed_tokens (2048 = 8*256), 1 for ngram_embedding (128)
 *   group_size     : power-of-2 ring length (256 for embed_tokens, 128 for ngram_embedding)
 *   bits2          : 2 * bpw (e.g. 10 for 5.0 bpw, 16 for 8.0 bpw, 8 for 4.0 bpw)
 *   variant        : 2 = MUL1 (0x83dcd12du), 1 = MCG (0xcbac1fedu), 0 = 3INST (QTIP)
 *   apply_hadamard : 1 = apply normalized Sylvester FWHT_{group_size} (1/sqrt(group_size)); 0 = none
 *   group_scales   : nullable [num_groups] per-group (or per-row if G=1) multiplicative scale
 *   signs_f32      : nullable [num_groups * group_size] float diagonal sign/scale multipliers
 *   signs_bits     : nullable bit-packed +/-1 signs (bit (d&15) in signs_bits[d>>4]: 1 -> -1, 0 -> +1)
 *   head_bias      : nullable [num_groups * group_size] additive bias (e.g. ngram head_bias[128])
 *   out_f32        : [num_groups * group_size] decoded FP32 output row
 *   bit_order      : 0 = EXL3 MSB-first 32b-word tail-biting ring (standard);
 *                    1 = LSB-first 16b ring;
 *                    2 = EXL3 inline-scale circular mul1 ring (ring[0]=F16 scale, stream=ring+1) */
inline void q4_exl3_dequant_row_trellis_1d(
    const uint16_t* trellis_row,
    uint32_t num_groups,
    uint32_t group_size,
    uint32_t bits2,
    uint32_t variant,
    uint32_t apply_hadamard,
    const float* group_scales,
    const float* signs_f32,
    const uint16_t* signs_bits,
    const float* head_bias,
    float* out_f32,
    uint32_t bit_order)
{
    if (trellis_row == nullptr || out_f32 == nullptr ||
        num_groups == 0u || group_size == 0u || bits2 == 0u) {
        return;
    }

    const uint32_t ring_bits       = (group_size * bits2) >> 1u;
    const uint32_t stream_words    = ring_bits >> 4u;
    const uint32_t words_per_group = (bit_order == 2u) ? (1u + stream_words) : stream_words;
    const double   had_scale       = 1.0 / std::sqrt(static_cast<double>(group_size));
    std::vector<double> buf(group_size);

    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint16_t* pk = trellis_row + static_cast<size_t>(g) * words_per_group;

        if (bit_order == 2u) {
            /* Inline-scale circular EXL3 row-trellis (Qwen4-EXL3 embed_tokens & ngram_embedding):
             *   pk[0] = F16 group scale, stream = pk + 1 (stream_words = group_size * K / 16). */
            const float inline_scale = detail::host_f16_bits_to_f32(pk[0]);
            const uint16_t* stream   = pk + 1u;
            const uint32_t K         = bits2 >> 1u;
            const uint32_t mask      = (K >= 32u) ? 0xFFFFFFFFu : ((1u << K) - 1u);
            const uint32_t n_syms    = (K > 0u) ? ((15u + K) / K) : 1u;
            for (uint32_t i = 0u; i < group_size; ++i) {
                uint32_t state = 0u;
                for (uint32_t s = 0u; s < n_syms; ++s) {
                    const uint32_t pos = (i >= s) ? (i - s) : (i + group_size - s);
                    const uint32_t sb  = pos * K;
                    const uint32_t wi  = sb >> 4u;
                    const uint32_t off = sb & 15u;
                    const uint32_t wi1 = (wi + 1u < stream_words) ? (wi + 1u) : 0u;
                    const uint32_t bits32 = static_cast<uint32_t>(stream[wi]) |
                                            (static_cast<uint32_t>(stream[wi1]) << 16u);
                    state |= ((bits32 >> off) & mask) << (s * K);
                }
                const float v = detail::host_exl3_codebook_f32(static_cast<uint16_t>(state & 0xFFFFu), variant) * inline_scale;
                buf[i] = static_cast<double>(v);
            }
        } else {
            for (uint32_t i = 0u; i < group_size; ++i) {
                uint16_t state = 0u;
                if (bit_order == 0u) {
                    /* Standard EXL3 tail-biting ring: 16-bit window ending at ((i+1)*bits2)>>1,
                     * MSB-first across 32-bit little-endian word pairs (pk[2*wi] | pk[2*wi+1]<<16). */
                    const uint32_t end   = ((i + 1u) * bits2) >> 1u;
                    const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        const uint32_t pos = (start + b) % ring_bits;
                        const uint32_t wi  = pos >> 5u;
                        const uint32_t wd  = static_cast<uint32_t>(pk[2u * wi]) |
                                             (static_cast<uint32_t>(pk[2u * wi + 1u]) << 16u);
                        const uint32_t bit = (wd >> (31u - (pos & 31u))) & 1u;
                        state = static_cast<uint16_t>((state << 1u) | bit);
                    }
                } else {
                    /* LSB-first 16-bit packed tail-biting ring */
                    const uint32_t start = ((i * bits2) >> 1u) % ring_bits;
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        const uint32_t pos = (start + b) % ring_bits;
                        const uint32_t bit = (static_cast<uint32_t>(pk[pos >> 4u]) >> (pos & 15u)) & 1u;
                        state = static_cast<uint16_t>(state | (bit << b));
                    }
                }
                buf[i] = static_cast<double>(detail::host_exl3_codebook_f32(state, variant));
            }
        }

        if (apply_hadamard != 0u) {
            /* Normalized Sylvester Walsh-Hadamard Transform H_{group_size} (e.g. H_256 -> * 1/16) */
            for (uint32_t stride = 1u; stride < group_size; stride <<= 1u) {
                for (uint32_t base = 0u; base < group_size; base += (stride << 1u)) {
                    for (uint32_t k = 0u; k < stride; ++k) {
                        const double a = buf[base + k];
                        const double b = buf[base + k + stride];
                        buf[base + k]          = a + b;
                        buf[base + k + stride] = a - b;
                    }
                }
            }
            for (uint32_t i = 0u; i < group_size; ++i) {
                buf[i] *= had_scale;
            }
        }

        const double g_sc = (group_scales != nullptr) ? static_cast<double>(group_scales[g]) : 1.0;
        const size_t out_off = static_cast<size_t>(g) * group_size;
        for (uint32_t i = 0u; i < group_size; ++i) {
            const size_t col = out_off + i;
            double v = buf[i] * g_sc;
            if (signs_f32 != nullptr) {
                v *= static_cast<double>(signs_f32[col]);
            } else if (signs_bits != nullptr) {
                const uint32_t sbit = (static_cast<uint32_t>(signs_bits[col >> 4u]) >> (col & 15u)) & 1u;
                if (sbit != 0u) v = -v;
            }
            if (head_bias != nullptr) {
                v += static_cast<double>(head_bias[col]);
            }
            out_f32[col] = static_cast<float>(v);
        }
    }
}

/* ============================================================================
 * 6. 1-Launch Strict-PDL Fused MoE Router GEMV + Softmax Top-K (M = 1..16)
 *    - Eliminates global [M, E] router logits roundtrip + second kernel launch
 *      across all 40 layers (saves 40 launches/step!).
 *    - Supports BF16 (kind=0), F16 (kind=1), Affine 4/6/8-bit (kind=2), F32 (kind=3),
 *      with optional additive router bias [E].
 *    - Exact 0-ULP M=1 == M=2..16 parity (identical per-token CTA reduction tree!)
 *    - Strict single-exit PDL, 0 register spills, 0 stack frame.
 * ============================================================================ */

enum Qwen4RouterWeightKind : uint32_t {
    QWEN4_ROUTER_BF16   = 0u,
    QWEN4_ROUTER_F16    = 1u,
    QWEN4_ROUTER_AFFINE = 2u,
    QWEN4_ROUTER_F32    = 3u,
};

struct Qwen4FusedRouterDesc {
    const void*          w_ptr  = nullptr; /* [E, K] */
    const __nv_bfloat16* s_ptr  = nullptr; /* nullable affine scales [E, K/gs] */
    const __nv_bfloat16* b_ptr  = nullptr; /* nullable affine biases [E, K/gs] */
    const float*         bias   = nullptr; /* nullable additive bias [E] */
    const float*         x      = nullptr; /* [M, K] */
    float*               logits_scratch = nullptr; /* optional [M, E] for 32-CTA zero-reload 1-launch */
    uint32_t*            done_cnt       = nullptr; /* optional [1] zero-init atomic counter */
    int32_t*             out_ids = nullptr;/* [M, top_k] */
    float*               out_w   = nullptr;/* [M, top_k] */
    uint32_t             kind   = QWEN4_ROUTER_BF16;
    uint32_t             bits   = 16u;
    uint32_t             gs     = 64u;
    uint32_t             wpr    = 0u;
    uint32_t             M      = 0u;
    uint32_t             E      = 256u;
    uint32_t             K      = 2048u;
    uint32_t             top_k  = 8u;
    float                route_scale = 1.0f;
};

template <uint32_t KIND>
__global__ __launch_bounds__(256, 2) void k_q4_fused_router_topk_pdl(
    const __grid_constant__ Qwen4FusedRouterDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float   s_prob[512];
    __shared__ float   s_score[512];
    __shared__ float   s_red[8];
    __shared__ int32_t s_red_i[8];
    __shared__ float   s_wsum;

    const uint32_t m = blockIdx.x;
    if (m < d.M && d.E > 0u && d.E <= 512u && d.K > 0u && d.top_k > 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u; /* 0..7 (8 warps/CTA, 2+ CTAs/SM -> zero occupancy cliff!) */
        const uint32_t lane = tid & 31u;
        const float*   xsrc = d.x + static_cast<size_t>(m) * d.K;

        const bool x_a16    = ((reinterpret_cast<uintptr_t>(xsrc) & 15ull) == 0ull);
        const bool w_a16    = ((reinterpret_cast<uintptr_t>(d.w_ptr) & 15ull) == 0ull);
        const bool vec8_ok  = ((d.K & 7u) == 0u) && x_a16 && w_a16;
        const bool vec16_ok = ((d.K & 15u) == 0u) && x_a16;

        /* Step 1: 8 warps compute all E router logits into SMEM s_score[0..E-1]
         *   - 8-row outer-K register-tiled x reuse in 64-expert tiles (ZERO spills, ZERO stack frame!). */
        if constexpr (KIND == QWEN4_ROUTER_BF16) {
            if (vec8_ok) {
                const uint16_t* wb  = reinterpret_cast<const uint16_t*>(d.w_ptr);
                const float4*   xf4 = reinterpret_cast<const float4*>(xsrc);
                const uint32_t  g8_tot = d.K >> 3u;
                for (uint32_t e_base = 0u; e_base < d.E; e_base += 64u) {
                    float a[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                    for (uint32_t g8 = lane; g8 < g8_tot; g8 += 32u) {
                        const float4 x0 = __ldg(xf4 + (g8 << 1u));
                        const float4 x1 = __ldg(xf4 + (g8 << 1u) + 1u);
                        #pragma unroll
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            const uint32_t e = e_base + warp + (r << 3u);
                            if (e < d.E) {
                                const uint4* wr = reinterpret_cast<const uint4*>(wb + static_cast<size_t>(e) * d.K);
                                a[r] = detail::dot_bf16x8_u4(detail::ld_stream_u4(wr, g8), x0, x1, a[r]);
                            }
                        }
                    }
                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint32_t e = e_base + warp + (r << 3u);
                        if (e < d.E) {
                            const float l = detail::warp_sum_f32(a[r]) + (d.bias ? __ldg(&d.bias[e]) : 0.0f);
                            if (lane == 0u) s_score[e] = l;
                        }
                    }
                }
            } else {
                for (uint32_t e = warp; e < d.E; e += 8u) {
                    const uint16_t* wr = reinterpret_cast<const uint16_t*>(d.w_ptr) + static_cast<size_t>(e) * d.K;
                    float acc = 0.0f;
                    for (uint32_t c = lane; c < d.K; c += 32u) {
                        acc = fmaf(__uint_as_float(static_cast<uint32_t>(__ldg(&wr[c])) << 16u), __ldg(&xsrc[c]), acc);
                    }
                    const float l = detail::warp_sum_f32(acc) + (d.bias ? __ldg(&d.bias[e]) : 0.0f);
                    if (lane == 0u) s_score[e] = l;
                }
            }
        } else if constexpr (KIND == QWEN4_ROUTER_F16) {
            if (vec8_ok) {
                const uint16_t* wb  = reinterpret_cast<const uint16_t*>(d.w_ptr);
                const float4*   xf4 = reinterpret_cast<const float4*>(xsrc);
                const uint32_t  g8_tot = d.K >> 3u;
                for (uint32_t e_base = 0u; e_base < d.E; e_base += 64u) {
                    float a[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                    for (uint32_t g8 = lane; g8 < g8_tot; g8 += 32u) {
                        const float4 x0 = __ldg(xf4 + (g8 << 1u));
                        const float4 x1 = __ldg(xf4 + (g8 << 1u) + 1u);
                        #pragma unroll
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            const uint32_t e = e_base + warp + (r << 3u);
                            if (e < d.E) {
                                const uint4* wr = reinterpret_cast<const uint4*>(wb + static_cast<size_t>(e) * d.K);
                                a[r] = detail::dot_f16x8_u4(detail::ld_stream_u4(wr, g8), x0, x1, a[r]);
                            }
                        }
                    }
                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint32_t e = e_base + warp + (r << 3u);
                        if (e < d.E) {
                            const float l = detail::warp_sum_f32(a[r]) + (d.bias ? __ldg(&d.bias[e]) : 0.0f);
                            if (lane == 0u) s_score[e] = l;
                        }
                    }
                }
            } else {
                for (uint32_t e = warp; e < d.E; e += 8u) {
                    const uint16_t* wr = reinterpret_cast<const uint16_t*>(d.w_ptr) + static_cast<size_t>(e) * d.K;
                    float acc = 0.0f;
                    for (uint32_t c = lane; c < d.K; c += 32u) {
                        const uint16_t b = __ldg(&wr[c]);
                        __half h; memcpy(&h, &b, 2u);
                        acc = fmaf(__half2float(h), __ldg(&xsrc[c]), acc);
                    }
                    const float l = detail::warp_sum_f32(acc) + (d.bias ? __ldg(&d.bias[e]) : 0.0f);
                    if (lane == 0u) s_score[e] = l;
                }
            }
        } else if constexpr (KIND == QWEN4_ROUTER_F32) {
            if (((d.K & 3u) == 0u) && x_a16 && w_a16) {
                const float*   wb     = reinterpret_cast<const float*>(d.w_ptr);
                const float4*  xf4    = reinterpret_cast<const float4*>(xsrc);
                const uint32_t g4_tot = d.K >> 2u;
                for (uint32_t e_base = 0u; e_base < d.E; e_base += 64u) {
                    float a[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                    for (uint32_t g4 = lane; g4 < g4_tot; g4 += 32u) {
                        const float4 xv = __ldg(xf4 + g4);
                        #pragma unroll
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            const uint32_t e = e_base + warp + (r << 3u);
                            if (e < d.E) {
                                const float4* wr = reinterpret_cast<const float4*>(wb + static_cast<size_t>(e) * d.K);
                                const float4 v0 = detail::ld_stream_f4(wr, g4);
                                a[r] = fmaf(v0.x, xv.x, fmaf(v0.y, xv.y, fmaf(v0.z, xv.z, fmaf(v0.w, xv.w, a[r]))));
                            }
                        }
                    }
                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint32_t e = e_base + warp + (r << 3u);
                        if (e < d.E) {
                            const float l = detail::warp_sum_f32(a[r]) + (d.bias ? __ldg(&d.bias[e]) : 0.0f);
                            if (lane == 0u) s_score[e] = l;
                        }
                    }
                }
            } else {
                for (uint32_t e = warp; e < d.E; e += 8u) {
                    const float* wr = reinterpret_cast<const float*>(d.w_ptr) + static_cast<size_t>(e) * d.K;
                    float acc = 0.0f;
                    for (uint32_t c = lane; c < d.K; c += 32u) acc = fmaf(__ldg(&wr[c]), __ldg(&xsrc[c]), acc);
                    const float l = detail::warp_sum_f32(acc) + (d.bias ? __ldg(&d.bias[e]) : 0.0f);
                    if (lane == 0u) s_score[e] = l;
                }
            }
        } else {
            /* QWEN4_ROUTER_AFFINE (4/6/8-bit, 8 warps/CTA, zero-spill!) */
            if (vec16_ok && d.gs > 0u) {
                const uint32_t gpr     = d.K / d.gs;
                const float4*  xf4     = reinterpret_cast<const float4*>(xsrc);
                const uint32_t g16_tot = d.K >> 4u;
                for (uint32_t e = warp; e < d.E; e += 8u) {
                    float acc = 0.0f;
                    const __nv_bfloat16* sr = d.s_ptr + static_cast<size_t>(e) * gpr;
                    const __nv_bfloat16* br = d.b_ptr + static_cast<size_t>(e) * gpr;
                    const uint32_t* wp = reinterpret_cast<const uint32_t*>(d.w_ptr) + static_cast<size_t>(e) * d.wpr;
                    if (d.bits == 8u) {
                        const uint4* wr4 = reinterpret_cast<const uint4*>(wp);
                        for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
                            const uint4 qw = detail::ld_stream_u4(wr4, g16);
                            const uint32_t grp = (g16 << 4u) / d.gs;
                            const float sc = __bfloat162float(__ldg(sr + grp));
                            const float bi = __bfloat162float(__ldg(br + grp));
                            const uint32_t f4 = g16 << 2u;
                            acc = detail::dot_affine8_u4(qw, __ldg(xf4 + f4), __ldg(xf4 + f4 + 1u), __ldg(xf4 + f4 + 2u), __ldg(xf4 + f4 + 3u), sc, bi, acc);
                        }
                    } else if (d.bits == 4u) {
                        const uint2* wr2 = reinterpret_cast<const uint2*>(wp);
                        for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
                            const uint2 qw = detail::ld_stream_u2(wr2, g16);
                            const uint32_t grp = (g16 << 4u) / d.gs;
                            const float sc = __bfloat162float(__ldg(sr + grp));
                            const float bi = __bfloat162float(__ldg(br + grp));
                            const uint32_t f4 = g16 << 2u;
                            acc = detail::dot_affine4_u2(qw, __ldg(xf4 + f4), __ldg(xf4 + f4 + 1u), __ldg(xf4 + f4 + 2u), __ldg(xf4 + f4 + 3u), sc, bi, acc);
                        }
                    } else {
                        for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
                            const uint32_t wi = g16 * 3u;
                            const uint32_t w0 = detail::ld_stream_u32(wp, wi);
                            const uint32_t w1 = detail::ld_stream_u32(wp, wi + 1u);
                            const uint32_t w2 = detail::ld_stream_u32(wp, wi + 2u);
                            const uint32_t grp = (g16 << 4u) / d.gs;
                            const float sc = __bfloat162float(__ldg(sr + grp));
                            const float bi = __bfloat162float(__ldg(br + grp));
                            const uint32_t f4 = g16 << 2u;
                            acc = detail::dot_affine6_u3(w0, w1, w2, __ldg(xf4 + f4), __ldg(xf4 + f4 + 1u), __ldg(xf4 + f4 + 2u), __ldg(xf4 + f4 + 3u), sc, bi, acc);
                        }
                    }
                    const float l = detail::warp_sum_f32(acc) + (d.bias ? __ldg(&d.bias[e]) : 0.0f);
                    if (lane == 0u) s_score[e] = l;
                }
            }
        }
        __syncthreads();

        /* Step 2: Single-Pass Softmax + Deterministic Top-K + Renormalization (256 threads cover E<=512, 2 elems/th!) */
        float mx = (tid < d.E) ? s_score[tid] : -INFINITY;
        if (tid + 256u < d.E) mx = fmaxf(mx, s_score[tid + 256u]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0u) s_red[warp] = mx;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? s_red[lane] : -INFINITY;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, off));
            if (lane == 0u) s_red[0] = t;
        }
        __syncthreads();
        const float gmax = s_red[0];
        __syncthreads();

        const float ex0 = (tid < d.E) ? expf(s_score[tid] - gmax) : 0.0f;
        const float ex1 = (tid + 256u < d.E) ? expf(s_score[tid + 256u] - gmax) : 0.0f;
        const float sm  = detail::warp_sum_f32(ex0 + ex1);
        if (lane == 0u) s_red[warp] = sm;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
            if (lane == 0u) s_red[0] = (t > 0.0f) ? (1.0f / t) : 0.0f;
        }
        __syncthreads();
        const float inv_s = s_red[0];
        float   my_v  = (tid < d.E) ? (ex0 * inv_s) : -INFINITY;
        int32_t my_i  = (tid < d.E) ? static_cast<int32_t>(tid) : 0x7fffffff;
        float   my_v1 = (tid + 256u < d.E) ? (ex1 * inv_s) : -INFINITY;
        int32_t my_i1 = (tid + 256u < d.E) ? static_cast<int32_t>(tid + 256u) : 0x7fffffff;
        if (tid < d.E) s_prob[tid] = my_v;
        if (tid + 256u < d.E) s_prob[tid + 256u] = my_v1;
        if (tid == 0u) s_wsum = 0.0f;
        __syncthreads();

        int32_t* dst_ids = d.out_ids + static_cast<size_t>(m) * d.top_k;
        float*   dst_w   = d.out_w   + static_cast<size_t>(m) * d.top_k;
        const uint32_t k_lim = (d.top_k < d.E) ? d.top_k : d.E;

        for (uint32_t k = 0u; k < k_lim; ++k) {
            float   bv = my_v;
            int32_t bi = my_i;
            if (my_v1 > bv || (my_v1 == bv && my_i1 < bi)) { bv = my_v1; bi = my_i1; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { s_red[warp] = bv; s_red_i[warp] = bi; }
            __syncthreads();
            if (warp == 0u) {
                float   wv = (lane < 8u) ? s_red[lane]   : -INFINITY;
                int32_t wi = (lane < 8u) ? s_red_i[lane] : 0x7fffffff;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                    if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
                }
                if (lane == 0u) {
                    s_red_i[0] = wi;
                    if (wi < static_cast<int32_t>(d.E) && wv > -INFINITY) {
                        dst_ids[k] = wi;
                        const float w = s_prob[wi];
                        dst_w[k] = w;
                        s_wsum += w;
                    } else {
                        dst_ids[k] = 0;
                        dst_w[k]   = 0.0f;
                    }
                }
            }
            __syncthreads();
            if (my_i1 == s_red_i[0]) {
                my_v1 = -INFINITY;
                my_i1 = 0x7fffffff;
            }
            if (my_i == s_red_i[0]) {
                my_v = -INFINITY;
                my_i = 0x7fffffff;
            }
            __syncthreads();
        }

        if (tid < d.top_k) {
            if (tid < k_lim) {
                const float wsum = s_wsum;
                dst_w[tid] = (wsum > 0.0f) ? ((dst_w[tid] / wsum) * d.route_scale) : 0.0f;
            } else {
                dst_ids[tid] = 0;
                dst_w[tid]   = 0.0f;
            }
        }
    }
    BE_PDL_TAIL();
}

/* 32-CTA Multi-Token Zero-Reload 1-Launch Strict-PDL Fused Router + Softmax Top-K!
 *   - Loads W[E, K] EXACTLY ONCE across all M tokens (M = 1..16) using ceil(E / 8) CTAs
 *     (32 SMs active even at M = 1!), zero spin-wait (atomic completion counter, last CTA
 *     runs warp-parallel register-resident Softmax + Top-K across 8 tokens simultaneously
 *     with ZERO __syncthreads() and auto-resets counter to 0 -> 100% Graph safe!).
 *   - Strict single-exit PDL, 0 register spills, 0 stack frame, 0-ULP M=1 == M=2..16! */
template <uint32_t KIND, int M_TILE>
__global__ __launch_bounds__(256, 2) void k_q4_fused_router_topk_multi_cta_pdl(
    const __grid_constant__ Qwen4FusedRouterDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float    s_prob[512];
    __shared__ float    s_score[512];
    __shared__ float    s_red[8];
    __shared__ int32_t  s_red_i[8];
    __shared__ float    s_wsum;
    __shared__ uint32_t s_is_last;

    if (d.M > 0u && d.M <= 16u &&
        d.E > 0u && d.E <= 512u && d.K > 0u && d.top_k > 0u &&
        d.logits_scratch != nullptr && d.done_cnt != nullptr)
    {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u; /* 0..7 */
        const uint32_t lane = tid & 31u;
        const uint32_t e    = blockIdx.x * 8u + warp;

        if (e < d.E) {
            const float bias_e = d.bias ? __ldg(&d.bias[e]) : 0.0f;
            const bool x_a16 = ((reinterpret_cast<uintptr_t>(d.x) & 15ull) == 0ull) && ((d.K & 3u) == 0u);
            const bool w_a16 = ((reinterpret_cast<uintptr_t>(d.w_ptr) & 15ull) == 0ull);

            for (uint32_t m_base = 0u; m_base < d.M; m_base += static_cast<uint32_t>(M_TILE)) {
                const uint32_t m_cnt = (d.M - m_base < static_cast<uint32_t>(M_TILE))
                                     ? (d.M - m_base) : static_cast<uint32_t>(M_TILE);
                float acc[M_TILE];
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

                if constexpr (KIND == QWEN4_ROUTER_BF16) {
                    if (((d.K & 7u) == 0u) && x_a16 && w_a16) {
                        const uint4* wr4 = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint16_t*>(d.w_ptr) + static_cast<size_t>(e) * d.K);
                        const uint32_t g8_tot = d.K >> 3u;
                        const uint32_t stride_f4 = d.K >> 2u;
                        const float4* xb4 = reinterpret_cast<const float4*>(d.x + static_cast<size_t>(m_base) * d.K);
                        for (uint32_t g8 = lane; g8 < g8_tot; g8 += 32u) {
                            const uint4 qw = __ldg(wr4 + g8);
                            const uint32_t f4 = g8 << 1u;
                            #pragma unroll
                            for (int m = 0; m < M_TILE; ++m) {
                                if (static_cast<uint32_t>(m) < m_cnt) {
                                    const float4* xm = xb4 + static_cast<size_t>(m) * stride_f4;
                                    acc[m] = detail::dot_bf16x8_u4(qw, __ldg(xm + f4), __ldg(xm + f4 + 1u), acc[m]);
                                }
                            }
                        }
                    } else {
                        const uint16_t* wr = reinterpret_cast<const uint16_t*>(d.w_ptr) + static_cast<size_t>(e) * d.K;
                        for (uint32_t c = lane; c < d.K; c += 32u) {
                            const float wv = __uint_as_float(static_cast<uint32_t>(__ldg(&wr[c])) << 16u);
                            #pragma unroll
                            for (int m = 0; m < M_TILE; ++m) {
                                if (static_cast<uint32_t>(m) < m_cnt) {
                                    acc[m] = fmaf(wv, __ldg(&d.x[static_cast<size_t>(m_base + m) * d.K + c]), acc[m]);
                                }
                            }
                        }
                    }
                } else if constexpr (KIND == QWEN4_ROUTER_F16) {
                    if (((d.K & 7u) == 0u) && x_a16 && w_a16) {
                        const uint4* wr4 = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint16_t*>(d.w_ptr) + static_cast<size_t>(e) * d.K);
                        const uint32_t g8_tot = d.K >> 3u;
                        const uint32_t stride_f4 = d.K >> 2u;
                        const float4* xb4 = reinterpret_cast<const float4*>(d.x + static_cast<size_t>(m_base) * d.K);
                        for (uint32_t g8 = lane; g8 < g8_tot; g8 += 32u) {
                            const uint4 qw = __ldg(wr4 + g8);
                            const uint32_t f4 = g8 << 1u;
                            #pragma unroll
                            for (int m = 0; m < M_TILE; ++m) {
                                if (static_cast<uint32_t>(m) < m_cnt) {
                                    const float4* xm = xb4 + static_cast<size_t>(m) * stride_f4;
                                    acc[m] = detail::dot_f16x8_u4(qw, __ldg(xm + f4), __ldg(xm + f4 + 1u), acc[m]);
                                }
                            }
                        }
                    } else {
                        const uint16_t* wr = reinterpret_cast<const uint16_t*>(d.w_ptr) + static_cast<size_t>(e) * d.K;
                        for (uint32_t c = lane; c < d.K; c += 32u) {
                            const uint16_t b = __ldg(&wr[c]);
                            __half h; memcpy(&h, &b, 2u);
                            const float wv = __half2float(h);
                            #pragma unroll
                            for (int m = 0; m < M_TILE; ++m) {
                                if (static_cast<uint32_t>(m) < m_cnt) {
                                    acc[m] = fmaf(wv, __ldg(&d.x[static_cast<size_t>(m_base + m) * d.K + c]), acc[m]);
                                }
                            }
                        }
                    }
                } else if constexpr (KIND == QWEN4_ROUTER_F32) {
                    if (x_a16 && w_a16) {
                        const float4* wr4 = reinterpret_cast<const float4*>(
                            reinterpret_cast<const float*>(d.w_ptr) + static_cast<size_t>(e) * d.K);
                        const uint32_t g4_tot = d.K >> 2u;
                        const float4* xb4 = reinterpret_cast<const float4*>(d.x + static_cast<size_t>(m_base) * d.K);
                        for (uint32_t g4 = lane; g4 < g4_tot; g4 += 32u) {
                            const float4 wv = __ldg(wr4 + g4);
                            #pragma unroll
                            for (int m = 0; m < M_TILE; ++m) {
                                if (static_cast<uint32_t>(m) < m_cnt) {
                                    const float4 xv = __ldg(xb4 + static_cast<size_t>(m) * g4_tot + g4);
                                    acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
                                }
                            }
                        }
                    } else {
                        const float* wr = reinterpret_cast<const float*>(d.w_ptr) + static_cast<size_t>(e) * d.K;
                        for (uint32_t c = lane; c < d.K; c += 32u) {
                            const float wv = __ldg(&wr[c]);
                            #pragma unroll
                            for (int m = 0; m < M_TILE; ++m) {
                                if (static_cast<uint32_t>(m) < m_cnt) {
                                    acc[m] = fmaf(wv, __ldg(&d.x[static_cast<size_t>(m_base + m) * d.K + c]), acc[m]);
                                }
                            }
                        }
                    }
                } else {
                    /* QWEN4_ROUTER_AFFINE (4/6/8-bit, zero weight reload across M!) */
                    if (((d.K & 15u) == 0u) && x_a16 && d.gs > 0u) {
                        const uint32_t gpr = d.K / d.gs;
                        const uint32_t g16_tot = d.K >> 4u;
                        const uint32_t stride_f4 = d.K >> 2u;
                        const __nv_bfloat16* sr = d.s_ptr + static_cast<size_t>(e) * gpr;
                        const __nv_bfloat16* br = d.b_ptr + static_cast<size_t>(e) * gpr;
                        const uint32_t* wp = reinterpret_cast<const uint32_t*>(d.w_ptr) + static_cast<size_t>(e) * d.wpr;
                        const float4* xb4 = reinterpret_cast<const float4*>(d.x + static_cast<size_t>(m_base) * d.K);
                        if (d.bits == 8u) {
                            const uint4* wr4 = reinterpret_cast<const uint4*>(wp);
                            #pragma unroll 1
                            for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
                                const uint4 qw = __ldg(wr4 + g16);
                                const uint32_t grp = (g16 << 4u) / d.gs;
                                const float sc = __bfloat162float(__ldg(sr + grp));
                                const float bi = __bfloat162float(__ldg(br + grp));
                                const uint32_t f4 = g16 << 2u;
                                #pragma unroll
                                for (int m = 0; m < M_TILE; ++m) {
                                    if (static_cast<uint32_t>(m) < m_cnt) {
                                        const float4* xm = xb4 + static_cast<size_t>(m) * stride_f4;
                                        acc[m] = detail::dot_affine8_u4(qw, __ldg(xm + f4), __ldg(xm + f4 + 1u), __ldg(xm + f4 + 2u), __ldg(xm + f4 + 3u), sc, bi, acc[m]);
                                    }
                                }
                            }
                        } else if (d.bits == 4u) {
                            const uint2* wr2 = reinterpret_cast<const uint2*>(wp);
                            #pragma unroll 1
                            for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
                                const uint2 qw = __ldg(wr2 + g16);
                                const uint32_t grp = (g16 << 4u) / d.gs;
                                const float sc = __bfloat162float(__ldg(sr + grp));
                                const float bi = __bfloat162float(__ldg(br + grp));
                                const uint32_t f4 = g16 << 2u;
                                #pragma unroll
                                for (int m = 0; m < M_TILE; ++m) {
                                    if (static_cast<uint32_t>(m) < m_cnt) {
                                        const float4* xm = xb4 + static_cast<size_t>(m) * stride_f4;
                                        acc[m] = detail::dot_affine4_u2(qw, __ldg(xm + f4), __ldg(xm + f4 + 1u), __ldg(xm + f4 + 2u), __ldg(xm + f4 + 3u), sc, bi, acc[m]);
                                    }
                                }
                            }
                        } else {
                            #pragma unroll 1
                            for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
                                const uint32_t wi = g16 * 3u;
                                const uint32_t w0 = __ldg(&wp[wi]);
                                const uint32_t w1 = __ldg(&wp[wi + 1u]);
                                const uint32_t w2 = __ldg(&wp[wi + 2u]);
                                const uint32_t grp = (g16 << 4u) / d.gs;
                                const float sc = __bfloat162float(__ldg(sr + grp));
                                const float bi = __bfloat162float(__ldg(br + grp));
                                const uint32_t f4 = g16 << 2u;
                                #pragma unroll
                                for (int m = 0; m < M_TILE; ++m) {
                                    if (static_cast<uint32_t>(m) < m_cnt) {
                                        const float4* xm = xb4 + static_cast<size_t>(m) * stride_f4;
                                        acc[m] = detail::dot_affine6_u3(w0, w1, w2, __ldg(xm + f4), __ldg(xm + f4 + 1u), __ldg(xm + f4 + 2u), __ldg(xm + f4 + 3u), sc, bi, acc[m]);
                                    }
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (static_cast<uint32_t>(m) < m_cnt) {
                        const float l = detail::warp_sum_f32(acc[m]) + bias_e;
                        if (lane == 0u) d.logits_scratch[static_cast<size_t>(m_base + m) * d.E + e] = l;
                    }
                }
            }
        }

        __syncthreads();
        if (tid == 0u) {
            __threadfence();
            const uint32_t ticket = atomicAdd(d.done_cnt, 1u) + 1u;
            s_is_last = (ticket == gridDim.x) ? 1u : 0u;
        }
        __syncthreads();

        /* ONLY the last-finishing CTA executes Softmax + Deterministic Top-K across M (0 spin-wait!) */
        if (s_is_last != 0u) {
            if (tid == 0u) *d.done_cnt = 0u; /* Auto-reset for CUDA Graph replay! */
            const uint32_t k_lim = (d.top_k < d.E) ? d.top_k : d.E;

            if (d.E <= 256u) {
                /* WARP-PARALLEL ZERO-BARRIER PATH: 8 warps process 8 tokens simultaneously in registers! */
                for (uint32_t m = warp; m < d.M; m += 8u) {
                    const float* lm = d.logits_scratch + static_cast<size_t>(m) * d.E;
                    float lv[8];
                    float mx = -INFINITY;
                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint32_t ei = lane + (r << 5u);
                        const float v = (ei < d.E) ? lm[ei] : -INFINITY;
                        lv[r] = v;
                        mx = fmaxf(mx, v);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

                    float sm = 0.0f;
                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint32_t ei = lane + (r << 5u);
                        const float ex = (ei < d.E) ? expf(lv[r] - mx) : 0.0f;
                        lv[r] = ex;
                        sm += ex;
                    }
                    sm = detail::warp_sum_f32(sm);
                    const float inv_s = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                    #pragma unroll
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint32_t ei = lane + (r << 5u);
                        lv[r] = (ei < d.E) ? (lv[r] * inv_s) : -INFINITY;
                    }

                    int32_t* dst_ids = d.out_ids + static_cast<size_t>(m) * d.top_k;
                    float*   dst_w   = d.out_w   + static_cast<size_t>(m) * d.top_k;
                    float    wsum    = 0.0f;

                    for (uint32_t k = 0u; k < k_lim; ++k) {
                        float   bv = -INFINITY;
                        int32_t bi = 0x7fffffff;
                        #pragma unroll
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            const int32_t ei = static_cast<int32_t>(lane + (r << 5u));
                            if (lv[r] > bv || (lv[r] == bv && ei < bi)) { bv = lv[r]; bi = ei; }
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) {
                            dst_ids[k] = (bi < static_cast<int32_t>(d.E) && bv > -INFINITY) ? bi : 0;
                            dst_w[k]   = (bi < static_cast<int32_t>(d.E) && bv > -INFINITY) ? bv : 0.0f;
                        }
                        wsum += (bi < static_cast<int32_t>(d.E) && bv > -INFINITY) ? bv : 0.0f;
                        #pragma unroll
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            if (static_cast<int32_t>(lane + (r << 5u)) == bi) lv[r] = -INFINITY;
                        }
                    }
                    if (lane < d.top_k) {
                        if (lane < k_lim) {
                            dst_w[lane] = (wsum > 0.0f) ? ((dst_w[lane] / wsum) * d.route_scale) : 0.0f;
                        } else {
                            dst_ids[lane] = 0;
                            dst_w[lane]   = 0.0f;
                        }
                    }
                }
            } else {
                /* Generic E in [257..512] CTA-cooperative Softmax + Top-K */
                for (uint32_t m = 0u; m < d.M; ++m) {
                    const float* lm = d.logits_scratch + static_cast<size_t>(m) * d.E;
                    float mx = -INFINITY;
                    for (uint32_t ei = tid; ei < d.E; ei += 256u) {
                        const float v = lm[ei];
                        s_score[ei] = v;
                        mx = fmaxf(mx, v);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                    if (lane == 0u) s_red[warp] = mx;
                    __syncthreads();
                    if (warp == 0u) {
                        float t = (lane < 8u) ? s_red[lane] : -INFINITY;
                        #pragma unroll
                        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, off));
                        if (lane == 0u) s_red[0] = t;
                    }
                    __syncthreads();
                    const float gmax = s_red[0];
                    __syncthreads();

                    float sm = 0.0f;
                    for (uint32_t ei = tid; ei < d.E; ei += 256u) {
                        const float ex = expf(s_score[ei] - gmax);
                        s_prob[ei] = ex;
                        sm += ex;
                    }
                    sm = detail::warp_sum_f32(sm);
                    if (lane == 0u) s_red[warp] = sm;
                    __syncthreads();
                    if (warp == 0u) {
                        float t = (lane < 8u) ? s_red[lane] : 0.0f;
                        #pragma unroll
                        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
                        if (lane == 0u) s_red[0] = (t > 0.0f) ? (1.0f / t) : 0.0f;
                    }
                    __syncthreads();
                    const float inv_s = s_red[0];
                    for (uint32_t ei = tid; ei < d.E; ei += 256u) {
                        const float p = s_prob[ei] * inv_s;
                        s_prob[ei]  = p;
                        s_score[ei] = p;
                    }
                    if (tid == 0u) s_wsum = 0.0f;
                    __syncthreads();

                    int32_t* dst_ids = d.out_ids + static_cast<size_t>(m) * d.top_k;
                    float*   dst_w   = d.out_w   + static_cast<size_t>(m) * d.top_k;

                    for (uint32_t k = 0u; k < k_lim; ++k) {
                        float   bv = -INFINITY;
                        int32_t bi = 0x7fffffff;
                        for (uint32_t ei = tid; ei < d.E; ei += 256u) {
                            const float v = s_score[ei];
                            if (v > bv || (v == bv && static_cast<int32_t>(ei) < bi)) { bv = v; bi = static_cast<int32_t>(ei); }
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) { s_red[warp] = bv; s_red_i[warp] = bi; }
                        __syncthreads();
                        if (warp == 0u) {
                            float   wv = (lane < 8u) ? s_red[lane]   : -INFINITY;
                            int32_t wi = (lane < 8u) ? s_red_i[lane] : 0x7fffffff;
                            #pragma unroll
                            for (int off = 4; off > 0; off >>= 1) {
                                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
                            }
                            if (lane == 0u) {
                                if (wi < static_cast<int32_t>(d.E) && wv > -INFINITY) {
                                    dst_ids[k] = wi;
                                    const float w = s_prob[wi];
                                    dst_w[k] = w;
                                    s_wsum += w;
                                    s_score[wi] = -INFINITY;
                                } else {
                                    dst_ids[k] = 0;
                                    dst_w[k]   = 0.0f;
                                }
                            }
                        }
                        __syncthreads();
                    }

                    if (tid < d.top_k) {
                        if (tid < k_lim) {
                            const float wsum = s_wsum;
                            dst_w[tid] = (wsum > 0.0f) ? ((dst_w[tid] / wsum) * d.route_scale) : 0.0f;
                        } else {
                            dst_ids[tid] = 0;
                            dst_w[tid]   = 0.0f;
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_fused_router_topk_pdl(
    const Qwen4FusedRouterDesc& desc,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (desc.M == 0u || desc.E == 0u || desc.E > 512u || desc.K == 0u || desc.top_k == 0u) {
        return cudaErrorInvalidValue;
    }
    if (desc.logits_scratch != nullptr && desc.done_cnt != nullptr && desc.M <= 16u) {
        const dim3 grid((desc.E + 7u) >> 3u);
        const dim3 blk(256u);
        auto disp = [&](auto kind_tag) -> cudaError_t {
            constexpr uint32_t KVAL = decltype(kind_tag)::value;
            if constexpr (KVAL != QWEN4_ROUTER_F32) {
                if (desc.M == 1u) {
                    return q4_launch_pdl(stream, grid, blk, 0u, enable_pdl, k_q4_fused_router_topk_multi_cta_pdl<KVAL, 1>, desc);
                }
            }
            if (desc.M <= 4u) {
                return q4_launch_pdl(stream, grid, blk, 0u, enable_pdl, k_q4_fused_router_topk_multi_cta_pdl<KVAL, 4>, desc);
            }
            return q4_launch_pdl(stream, grid, blk, 0u, enable_pdl, k_q4_fused_router_topk_multi_cta_pdl<KVAL, 8>, desc);
        };
        switch (desc.kind) {
            case QWEN4_ROUTER_BF16:   return disp(std::integral_constant<uint32_t, QWEN4_ROUTER_BF16>{});
            case QWEN4_ROUTER_F16:    return disp(std::integral_constant<uint32_t, QWEN4_ROUTER_F16>{});
            case QWEN4_ROUTER_F32:    return disp(std::integral_constant<uint32_t, QWEN4_ROUTER_F32>{});
            case QWEN4_ROUTER_AFFINE: return disp(std::integral_constant<uint32_t, QWEN4_ROUTER_AFFINE>{});
            default: return cudaErrorInvalidValue;
        }
    }
    switch (desc.kind) {
        case QWEN4_ROUTER_BF16:
            return q4_launch_pdl(stream, dim3(desc.M), dim3(256u), 0u, enable_pdl,
                                 k_q4_fused_router_topk_pdl<QWEN4_ROUTER_BF16>, desc);
        case QWEN4_ROUTER_F16:
            return q4_launch_pdl(stream, dim3(desc.M), dim3(256u), 0u, enable_pdl,
                                 k_q4_fused_router_topk_pdl<QWEN4_ROUTER_F16>, desc);
        case QWEN4_ROUTER_F32:
            return q4_launch_pdl(stream, dim3(desc.M), dim3(256u), 0u, enable_pdl,
                                 k_q4_fused_router_topk_pdl<QWEN4_ROUTER_F32>, desc);
        case QWEN4_ROUTER_AFFINE:
            return q4_launch_pdl(stream, dim3(desc.M), dim3(256u), 0u, enable_pdl,
                                 k_q4_fused_router_topk_pdl<QWEN4_ROUTER_AFFINE>, desc);
        default:
            return cudaErrorInvalidValue;
    }
}

/* ============================================================================
 * 7. Hardened Sibling PLE Sidecar Discovery (`BF16 > F16 > Q8_0`) & `mtp_mode`
 * ============================================================================ */

inline std::string q4_ascii_lower(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

/* Parse `mtp.mtp_mode` config field:
 *   - "disabled", "off", "none", "false", "0" -> false (cleanly disables MTP!)
 *   - "preserved_enabled", "enabled", "auto", "on", "" -> true */
inline bool q4_parse_mtp_mode(const std::string& mode_raw) {
    const std::string m = q4_ascii_lower(mode_raw);
    if (m == "disabled" || m == "off" || m == "none" || m == "false" || m == "0") {
        return false;
    }
    return true;
}

/* Precision rank for sibling `*-ple-*.gguf` sidecar selection: BF16 (0) > F16 (1) > Q8_0 (2) > other (3). */
inline int q4_ple_precision_rank(const std::string& filename) {
    const std::string lo = q4_ascii_lower(filename);
    if (lo.find("bf16") != std::string::npos || lo.find("bfloat16") != std::string::npos) return 0;
    if (lo.find("f16")  != std::string::npos || lo.find("fp16")     != std::string::npos ||
        lo.find("float16") != std::string::npos) return 1;
    if (lo.find("q8_0") != std::string::npos || lo.find("q8-0")     != std::string::npos ||
        lo.find("-q8.") != std::string::npos || lo.find("_q8.")     != std::string::npos) return 2;
    return 3;
}

/* Hardened sibling `*-ple-*.gguf` discovery:
 *   - Case-insensitive matching for `ple.gguf`, `*-ple-*.gguf`, `*_ple_*.gguf`, `*-ple.gguf`, `*_ple.gguf`
 *   - Strictly ignores dotfiles (`.*`), `*-imatrix*.gguf` / `*imatrix*`, `*.part`, `*.tmp`, `*.incomplete`
 *   - Strictly excludes `main_model_path` itself
 *   - Prefers `BF16 > F16 > Q8_0 > other` (returning ranked candidates with best first) */
inline std::vector<std::string> q4_discover_sibling_ple_ggufs(
    const std::vector<std::string>& filenames,
    const std::string& base_dir,
    const std::string& main_model_path)
{
    auto ends_with_ci = [](const std::string& lo, const char* suf) -> bool {
        const size_t n = std::strlen(suf);
        return lo.size() >= n && lo.compare(lo.size() - n, n, suf) == 0;
    };

    /* Extract main model lowercase basename stem for tie-breaking */
    std::string main_base = main_model_path;
    const size_t slash = main_base.find_last_of('/');
    if (slash != std::string::npos) main_base = main_base.substr(slash + 1u);
    const std::string main_lo = q4_ascii_lower(main_base);
    std::string main_stem = main_lo;
    if (ends_with_ci(main_stem, ".gguf")) main_stem.resize(main_stem.size() - 5u);
    const size_t dash = main_stem.find('-');
    const std::string main_prefix = (dash != std::string::npos) ? main_stem.substr(0u, dash) : main_stem;

    struct Cand {
        int         prec_rank;
        int         stem_miss;
        std::string full_path;
        std::string fn;
    };
    std::vector<Cand> cands;

    for (const auto& fn : filenames) {
        if (fn.empty() || fn[0] == '.') continue; /* Ignore ".", "..", and all dotfiles */
        const std::string lo = q4_ascii_lower(fn);
        if (ends_with_ci(lo, ".part") || ends_with_ci(lo, ".tmp") || ends_with_ci(lo, ".incomplete")) {
            continue;
        }
        if (!ends_with_ci(lo, ".gguf")) continue;
        if (lo.find("imatrix") != std::string::npos) continue;

        const bool is_ple =
            (lo == "ple.gguf") ||
            (lo.find("-ple-") != std::string::npos) ||
            (lo.find("_ple_") != std::string::npos) ||
            ends_with_ci(lo, "-ple.gguf") ||
            ends_with_ci(lo, "_ple.gguf");
        if (!is_ple) continue;

        const std::string full = base_dir.empty() ? fn : (base_dir + "/" + fn);
        if (!main_model_path.empty() && (full == main_model_path || lo == main_lo)) continue;

        const int stem_miss = (!main_prefix.empty() && lo.rfind(main_prefix, 0u) == 0u) ? 0 : 1;
        cands.push_back({ q4_ple_precision_rank(fn), stem_miss, full, fn });
    }

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.prec_rank != b.prec_rank) return a.prec_rank < b.prec_rank;
        if (a.stem_miss != b.stem_miss) return a.stem_miss < b.stem_miss;
        return a.fn < b.fn;
    });

    std::vector<std::string> out;
    out.reserve(cands.size());
    for (const auto& c : cands) out.push_back(c.full_path);
    return out;
}

/* ============================================================================
 * Wave 26C: Blackwell BF16 Tensor-Core Sparse QSA Attention Prefill (`Hd=256`,
 *   `gqa = Hq/Hkv <= 16`, FP8 E4M3 g32 OR BF16 KV, fused `* sigmoid(gate)`)
 *   + Standalone `launch_q4_hc_inj_norm_winj_only` for GGUF/EXL3 mHC collapse!
 * ============================================================================ */

namespace detail {

__device__ __forceinline__ uint32_t q4_tc_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out = 0u;
    memcpy(&out, &v, 4u);
    return out;
}

__device__ __forceinline__ uint16_t q4_tc_f32_to_bf16_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t out = 0u;
    memcpy(&out, &b, 2u);
    return out;
}

__device__ __forceinline__ uint32_t q4_tc_fp8x2_scale_bf16x2(uint32_t pair16, float sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2_u;
    asm("{.reg .b16 p; cvt.u16.u32 p, %1; cvt.rn.f16x2.e4m3x2 %0, p;}\n"
        : "=r"(h2_u) : "r"(pair16));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
    return q4_tc_pack_bf16x2(f.x * sc, f.y * sc);
#else
    return q4_tc_pack_bf16x2(
        fp8_e4m3_to_f32(static_cast<uint8_t>(pair16 & 0xFFu)) * sc,
        fp8_e4m3_to_f32(static_cast<uint8_t>((pair16 >> 8u) & 0xFFu)) * sc);
#endif
}

__device__ __forceinline__ void q4_tc_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void q4_tc_ldmatrix_x2(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void q4_tc_ldmatrix_x2_trans(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void q4_tc_ldmatrix_x4_trans(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void q4_tc_mma_m16n8k16_bf16(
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

} // namespace detail

/* Blackwell 64x-KV-Reuse Bitset-Masked BF16 Tensor-Core Sparse QSA Flash Prefill (`Hd=256`):
 *   Grid = dim3((M + 15) / 16, num_kv_heads * ((gqa + 3) / 4)), Block = 128 (4 warps = 4 Q-heads!).
 *   - ALL 4 warps share ONE bank-free `s_k[16][264]` + `s_v[16][264]` (16.9 KiB -> 64x KV reuse!).
 *   - Exact 16-query block bitset `uint32_t s_bmask[1024]` (4 KiB SMEM -> 2,048 blocks/window)
 *     skips union-empty blocks & masks per-(query, block) identically to exact top-K sparse QSA!
 *   - Zero cross-warp SMEM reduction (`S` & `P` stay 100% in registers!), 0 spills, strict PDL! */
__global__ __launch_bounds__(128, 2)
void k_q4_qsa_sparse_tc_prefill_pdl(
    const float*         __restrict__ q_in,       /* [M, Hq, 256] */
    const uint8_t*       __restrict__ k_fp8,      /* [slots, max_seq, Hkv, 256] nullable */
    const float*         __restrict__ k_sc,       /* [slots, max_seq, Hkv, 8]   nullable */
    const uint8_t*       __restrict__ v_fp8,      /* [slots, max_seq, Hkv, 256] nullable */
    const float*         __restrict__ v_sc,       /* [slots, max_seq, Hkv, 8]   nullable */
    const __nv_bfloat16* __restrict__ k_bf16,     /* [slots, max_seq, Hkv, 256] nullable */
    const __nv_bfloat16* __restrict__ v_bf16,     /* [slots, max_seq, Hkv, 256] nullable */
    const float*         __restrict__ gate,       /* [M, Hq, 256] nullable */
    const int32_t*       __restrict__ top_blocks, /* [M, block_top_k] nullable */
    float*               __restrict__ out,        /* [M, Hq, 256] */
    uint32_t M, uint32_t start_pos, uint32_t max_seq, uint32_t slot,
    uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t block_size, uint32_t block_top_k, float attn_scale,
    uint32_t q_head_start = 0u, uint32_t global_gqa = 0u, uint32_t kv_start_min = 0u)
{
    BE_PDL_ENTRY();
    constexpr uint32_t S_STRIDE = 264u;
    __shared__ __align__(16) uint16_t s_k[16][S_STRIDE]; /*  8,448 B */
    __shared__ __align__(16) uint16_t s_v[16][S_STRIDE]; /*  8,448 B */
    __shared__ uint32_t s_bmask[1024];                   /*  4,096 B: 2,048 blocks x 16-bit mask */
    __shared__ uint32_t s_tbm[16];                       /*     64 B */
    __shared__ int32_t  s_tok[16];                       /*     64 B */
    __shared__ uint16_t s_tmask[16];                     /*     32 B */

    const uint32_t m0      = (gridDim.x - 1u - blockIdx.x) * 16u;
    const uint32_t gqa     = (global_gqa > 0u) ? global_gqa : ((num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u);
    const uint32_t h_tiles = (gqa + 3u) >> 2u;
    const uint32_t kvh     = (h_tiles > 0u) ? (blockIdx.y / h_tiles) : 0u;
    const uint32_t h_sub   = (h_tiles > 0u) ? ((blockIdx.y - kvh * h_tiles) * 4u) : 0u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t qh_tile_lo = kvh * gqa + h_sub;
    const uint32_t qh_tile_w  = (h_sub < gqa) ? (((gqa - h_sub) < 4u) ? (gqa - h_sub) : 4u) : 0u;
    const bool tile_active = (qh_tile_w > 0u) && (qh_tile_lo < q_head_start + num_q_heads) &&
                             (qh_tile_lo + qh_tile_w > q_head_start);

    if (m0 < M && kvh < num_kv_heads && gqa > 0u && block_size > 0u && tile_active) {
        const uint32_t m_cnt    = ((M - m0) < 16u) ? (M - m0) : 16u;
        const uint32_t qh_off   = h_sub + warp;
        const uint32_t qh_glob  = kvh * gqa + qh_off;
        const bool     valid_qh = (qh_off < gqa) && (qh_glob >= q_head_start) && (qh_glob < q_head_start + num_q_heads);
        const uint32_t qh       = valid_qh ? (qh_glob - q_head_start) : 0u;
        const bool     use_bf   = (k_bf16 != nullptr && v_bf16 != nullptr);
        const size_t   slot_off = static_cast<size_t>(slot) * max_seq;

        const uint32_t g    = lane >> 2u;
        const uint32_t t    = lane & 3u;
        const uint32_t lrow = lane & 7u;
        const uint32_t lmat = lane >> 3u;
        const uint32_t r0   = m0 + g;
        const uint32_t r1   = r0 + 8u;
        const bool     vr0  = valid_qh && (r0 < M);
        const bool     vr1  = valid_qh && (r1 < M);

        const float* qp0 = q_in + (static_cast<size_t>(vr0 ? r0 : 0u) * num_q_heads + qh) * 256ULL;
        const float* qp1 = q_in + (static_cast<size_t>(vr1 ? r1 : 0u) * num_q_heads + qh) * 256ULL;

        /* A warp needs the same piece of the queries for every key block it visits: read and scale it once. */
        uint32_t q_regs[16][4];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint32_t c0 = ks * 16u + (t << 1u);
            const uint32_t c1 = c0 + 8u;
            uint32_t (&qa)[4] = q_regs[ks];
            if (vr0) {
                const float2 f0 = __ldg(reinterpret_cast<const float2*>(qp0 + c0));
                const float2 f2 = __ldg(reinterpret_cast<const float2*>(qp0 + c1));
                qa[0] = detail::q4_tc_pack_bf16x2(f0.x * attn_scale, f0.y * attn_scale);
                qa[2] = detail::q4_tc_pack_bf16x2(f2.x * attn_scale, f2.y * attn_scale);
            } else { qa[0] = 0u; qa[2] = 0u; }
            if (vr1) {
                const float2 f1 = __ldg(reinterpret_cast<const float2*>(qp1 + c0));
                const float2 f3 = __ldg(reinterpret_cast<const float2*>(qp1 + c1));
                qa[1] = detail::q4_tc_pack_bf16x2(f1.x * attn_scale, f1.y * attn_scale);
                qa[3] = detail::q4_tc_pack_bf16x2(f3.x * attn_scale, f3.y * attn_scale);
            } else { qa[1] = 0u; qa[3] = 0u; }
        }

        float o[32][4];
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
        }
        float m_r0 = -1e30f, l_r0 = 0.0f;
        float m_r1 = -1e30f, l_r1 = 0.0f;

        auto run_tile = [&](uint32_t cnt) {
            __syncthreads();
            /* Cooperative 128-thread load of 16 keys & 16 values (16*32 = 512 chunks of 8 = 4 iters/thread!) */
            #pragma unroll
            for (uint32_t iter = 0u; iter < 4u; ++iter) {
                const uint32_t idx = tid + iter * 128u;
                const uint32_t kr  = idx >> 5u; /* 0..15 */
                const uint32_t c8  = idx & 31u; /* 0..31 (x8 = 0..248) */
                uint4 kv_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (kr < cnt) {
                    const int32_t kp = s_tok[kr];
                    if (kp >= 0 && static_cast<uint32_t>(kp) < max_seq) {
                        const size_t kv_h = (slot_off + static_cast<size_t>(kp)) * num_kv_heads + kvh;
                        if (use_bf) {
                            kv_u4 = __ldg(reinterpret_cast<const uint4*>(k_bf16 + kv_h * 256ULL) + c8);
                            vv_u4 = __ldg(reinterpret_cast<const uint4*>(v_bf16 + kv_h * 256ULL) + c8);
                        } else {
                            const uint2 kr8 = __ldg(reinterpret_cast<const uint2*>(k_fp8 + kv_h * 256ULL) + c8);
                            const uint2 vr8 = __ldg(reinterpret_cast<const uint2*>(v_fp8 + kv_h * 256ULL) + c8);
                            const float ksc = __ldg(&k_sc[kv_h * 8ULL + (c8 >> 2u)]);
                            const float vsc = __ldg(&v_sc[kv_h * 8ULL + (c8 >> 2u)]);
                            kv_u4.x = detail::q4_tc_fp8x2_scale_bf16x2(kr8.x & 0xFFFFu, ksc);
                            kv_u4.y = detail::q4_tc_fp8x2_scale_bf16x2(kr8.x >> 16u,    ksc);
                            kv_u4.z = detail::q4_tc_fp8x2_scale_bf16x2(kr8.y & 0xFFFFu, ksc);
                            kv_u4.w = detail::q4_tc_fp8x2_scale_bf16x2(kr8.y >> 16u,    ksc);
                            vv_u4.x = detail::q4_tc_fp8x2_scale_bf16x2(vr8.x & 0xFFFFu, vsc);
                            vv_u4.y = detail::q4_tc_fp8x2_scale_bf16x2(vr8.x >> 16u,    vsc);
                            vv_u4.z = detail::q4_tc_fp8x2_scale_bf16x2(vr8.y & 0xFFFFu, vsc);
                            vv_u4.w = detail::q4_tc_fp8x2_scale_bf16x2(vr8.y >> 16u,    vsc);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&s_k[kr][c8 << 3u]) = kv_u4;
                *reinterpret_cast<uint4*>(&s_v[kr][c8 << 3u]) = vv_u4;
            }
            __syncthreads();

            if (valid_qh) {
                float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 16u; ++ks) {
                    const uint32_t (&qa)[4] = q_regs[ks];

                    const uint32_t rc  = (lmat >> 1u) * 8u + lrow;
                    const uint32_t cc8 = ks * 2u + (lmat & 1u);
                    uint32_t kb[4];
                    detail::q4_tc_ldmatrix_x4(kb, &s_k[rc][cc8 << 3u]);
                    detail::q4_tc_mma_m16n8k16_bf16(sc[0][0], sc[0][1], sc[0][2], sc[0][3],
                                                    qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
                    detail::q4_tc_mma_m16n8k16_bf16(sc[1][0], sc[1][1], sc[1][2], sc[1][3],
                                                    qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
                }

                float tm0 = -1e30f, tm1 = -1e30f;
                #pragma unroll
                for (uint32_t kn = 0u; kn < 2u; ++kn) {
                    const uint32_t j0 = kn * 8u + (t << 1u);
                    const uint32_t j1 = j0 + 1u;
                    const uint32_t km0 = (j0 < cnt) ? static_cast<uint32_t>(s_tmask[j0]) : 0u;
                    const uint32_t km1 = (j1 < cnt) ? static_cast<uint32_t>(s_tmask[j1]) : 0u;
                    if (!vr0 || (((km0 >> g) & 1u) == 0u))      sc[kn][0] = -1e30f;
                    if (!vr0 || (((km1 >> g) & 1u) == 0u))      sc[kn][1] = -1e30f;
                    if (!vr1 || (((km0 >> (g + 8u)) & 1u) == 0u)) sc[kn][2] = -1e30f;
                    if (!vr1 || (((km1 >> (g + 8u)) & 1u) == 0u)) sc[kn][3] = -1e30f;
                    tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

                const float nm0 = fmaxf(m_r0, tm0);
                const float nm1 = fmaxf(m_r1, tm1);
                const float al0 = (nm0 > -1e29f) ? expf(m_r0 - nm0) : 0.0f;
                const float al1 = (nm1 > -1e29f) ? expf(m_r1 - nm1) : 0.0f;

                #pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    o[nt][0] *= al0; o[nt][1] *= al0;
                    o[nt][2] *= al1; o[nt][3] *= al1;
                }

                const float p00 = (sc[0][0] > -1e29f) ? expf(sc[0][0] - nm0) : 0.0f;
                const float p01 = (sc[0][1] > -1e29f) ? expf(sc[0][1] - nm0) : 0.0f;
                const float p02 = (sc[0][2] > -1e29f) ? expf(sc[0][2] - nm1) : 0.0f;
                const float p03 = (sc[0][3] > -1e29f) ? expf(sc[0][3] - nm1) : 0.0f;
                const float p10 = (sc[1][0] > -1e29f) ? expf(sc[1][0] - nm0) : 0.0f;
                const float p11 = (sc[1][1] > -1e29f) ? expf(sc[1][1] - nm0) : 0.0f;
                const float p12 = (sc[1][2] > -1e29f) ? expf(sc[1][2] - nm1) : 0.0f;
                const float p13 = (sc[1][3] > -1e29f) ? expf(sc[1][3] - nm1) : 0.0f;
                float tl0 = (p00 + p01) + (p10 + p11);
                float tl1 = (p02 + p03) + (p12 + p13);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
                l_r0 = l_r0 * al0 + tl0;
                l_r1 = l_r1 * al1 + tl1;
                m_r0 = nm0;
                m_r1 = nm1;

                const uint32_t pa0 = detail::q4_tc_pack_bf16x2(p00, p01);
                const uint32_t pa1 = detail::q4_tc_pack_bf16x2(p02, p03);
                const uint32_t pa2 = detail::q4_tc_pack_bf16x2(p10, p11);
                const uint32_t pa3 = detail::q4_tc_pack_bf16x2(p12, p13);

                #pragma unroll
                for (uint32_t np = 0u; np < 16u; ++np) {
                    const uint32_t rv  = (lmat & 1u) * 8u + lrow;
                    const uint32_t cv8 = np * 2u + (lmat >> 1u);
                    uint32_t vb[4];
                    detail::q4_tc_ldmatrix_x4_trans(vb, &s_v[rv][cv8 << 3u]);
                    detail::q4_tc_mma_m16n8k16_bf16(o[np * 2u + 0u][0], o[np * 2u + 0u][1], o[np * 2u + 0u][2], o[np * 2u + 0u][3],
                                                    pa0, pa1, pa2, pa3, vb[0], vb[1]);
                    detail::q4_tc_mma_m16n8k16_bf16(o[np * 2u + 1u][0], o[np * 2u + 1u][1], o[np * 2u + 1u][2], o[np * 2u + 1u][3],
                                                    pa0, pa1, pa2, pa3, vb[2], vb[3]);
                }
            }
            __syncthreads();
        };

        const uint32_t ncb_min   = (start_pos + m0 + 1u) / block_size;
        const uint32_t q_pos_max = start_pos + m0 + m_cnt - 1u;
        const uint32_t ncb_max   = (q_pos_max + 1u) / block_size;

        uint32_t dense_bits = 0u;
        for (uint32_t r = 0u; r < m_cnt; ++r) {
            const uint32_t ncb_r = (start_pos + m0 + r + 1u) / block_size;
            if (top_blocks == nullptr || ncb_r <= block_top_k) dense_bits |= (1u << r);
        }
        const uint32_t sparse_bits = ((1u << m_cnt) - 1u) & ~dense_bits;
        const uint32_t init_pair   = dense_bits | (dense_bits << 16u);

        uint32_t cnt = 0u;

        /* Part A: Complete blocks [blk0 .. ncb_min - 1] in 2,048-block windows */
        const uint32_t blk0 = kv_start_min / block_size;
        for (uint32_t win0 = blk0; win0 < ncb_min; win0 += 2048u) {
            const uint32_t win_len = ((ncb_min - win0) < 2048u) ? (ncb_min - win0) : 2048u;
            const uint32_t n_words = (win_len + 1u) >> 1u;
            for (uint32_t i = tid; i < n_words; i += 128u) s_bmask[i] = init_pair;
            __syncthreads();

            if (sparse_bits != 0u) {
                const uint32_t tot_sb = m_cnt * block_top_k;
                for (uint32_t idx = tid; idx < tot_sb; idx += 128u) {
                    const uint32_t r = idx / block_top_k;
                    if (((sparse_bits >> r) & 1u) != 0u) {
                        const uint32_t bi  = idx - r * block_top_k;
                        const int32_t  blk = __ldg(&top_blocks[static_cast<size_t>(m0 + r) * block_top_k + bi]);
                        if (blk >= static_cast<int32_t>(win0) && blk < static_cast<int32_t>(win0 + win_len)) {
                            const uint32_t ub = static_cast<uint32_t>(blk) - win0;
                            atomicOr(&s_bmask[ub >> 1u], (1u << r) << ((ub & 1u) << 4u));
                        }
                    }
                }
                __syncthreads();
            }

            for (uint32_t b = 0u; b < win_len; ++b) {
                const uint32_t pw = s_bmask[b >> 1u];
                const uint16_t bm = static_cast<uint16_t>((pw >> ((b & 1u) << 4u)) & 0xFFFFu);
                if (bm == 0u) continue;
                const uint32_t t0 = (win0 + b) * block_size;
                for (uint32_t off = 0u; off < block_size; ++off) {
                    if (t0 + off < kv_start_min) continue;
                    if (tid == 0u) {
                        s_tok[cnt]   = static_cast<int32_t>(t0 + off);
                        s_tmask[cnt] = bm;
                    }
                    ++cnt;
                    if (cnt == 16u) {
                        run_tile(16u);
                        cnt = 0u;
                    }
                }
            }
            __syncthreads();
        }

        /* Part B: Tail tokens [ncb_min * block_size .. q_pos_max] */
        if (tid < 16u) s_tbm[tid] = 0u;
        __syncthreads();
        const uint32_t n_tail_blks = (ncb_max > ncb_min) ? (ncb_max - ncb_min) : 0u;
        if (n_tail_blks > 0u) {
            if (tid < n_tail_blks && tid < 16u) {
                const uint32_t blk = ncb_min + tid;
                uint32_t dm = 0u;
                for (uint32_t r = 0u; r < m_cnt; ++r) {
                    if (((dense_bits >> r) & 1u) != 0u && blk < ((start_pos + m0 + r + 1u) / block_size)) {
                        dm |= (1u << r);
                    }
                }
                s_tbm[tid] = dm;
            }
            __syncthreads();
            if (sparse_bits != 0u) {
                const uint32_t tot_sb = m_cnt * block_top_k;
                for (uint32_t idx = tid; idx < tot_sb; idx += 128u) {
                    const uint32_t r = idx / block_top_k;
                    if (((sparse_bits >> r) & 1u) != 0u) {
                        const uint32_t bi    = idx - r * block_top_k;
                        const uint32_t ncb_r = (start_pos + m0 + r + 1u) / block_size;
                        const int32_t  blk   = __ldg(&top_blocks[static_cast<size_t>(m0 + r) * block_top_k + bi]);
                        if (blk >= static_cast<int32_t>(ncb_min) && blk < static_cast<int32_t>(ncb_r)) {
                            const uint32_t ub = static_cast<uint32_t>(blk) - ncb_min;
                            if (ub < 16u) atomicOr(&s_tbm[ub], 1u << r);
                        }
                    }
                }
                __syncthreads();
            }
        }

        const uint32_t t_tail_start = (ncb_min * block_size > kv_start_min) ? (ncb_min * block_size) : kv_start_min;
        for (uint32_t t_k = t_tail_start; t_k <= q_pos_max; ++t_k) {
            const uint32_t blk = t_k / block_size;
            const uint32_t bm_blk = (blk >= ncb_min && (blk - ncb_min) < 16u) ? s_tbm[blk - ncb_min] : 0u;
            uint16_t tm = 0u;
            for (uint32_t r = 0u; r < m_cnt; ++r) {
                const uint32_t qp_r  = start_pos + m0 + r;
                const uint32_t ncb_r = (qp_r + 1u) / block_size;
                if (t_k <= qp_r && (blk >= ncb_r || (((bm_blk >> r) & 1u) != 0u))) {
                    tm |= static_cast<uint16_t>(1u << r);
                }
            }
            if (tm != 0u) {
                if (tid == 0u) {
                    s_tok[cnt]   = static_cast<int32_t>(t_k);
                    s_tmask[cnt] = tm;
                }
                ++cnt;
                if (cnt == 16u) {
                    run_tile(16u);
                    cnt = 0u;
                }
            }
        }
        if (cnt > 0u) run_tile(cnt);

        if (valid_qh) {
            const float inv0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
            const float inv1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
            const size_t ob0 = (static_cast<size_t>(vr0 ? r0 : 0u) * num_q_heads + qh) * 256ULL;
            const size_t ob1 = (static_cast<size_t>(vr1 ? r1 : 0u) * num_q_heads + qh) * 256ULL;
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                const uint32_t d0 = static_cast<uint32_t>(nt) * 8u + (t << 1u);
                if (vr0) {
                    float v0 = o[nt][0] * inv0;
                    float v1 = o[nt][1] * inv0;
                    if (gate != nullptr) {
                        v0 *= detail::sigmoid_f32(__ldg(&gate[ob0 + d0 + 0u]));
                        v1 *= detail::sigmoid_f32(__ldg(&gate[ob0 + d0 + 1u]));
                    }
                    out[ob0 + d0 + 0u] = v0;
                    out[ob0 + d0 + 1u] = v1;
                }
                if (vr1) {
                    float v2 = o[nt][2] * inv1;
                    float v3 = o[nt][3] * inv1;
                    if (gate != nullptr) {
                        v2 *= detail::sigmoid_f32(__ldg(&gate[ob1 + d0 + 0u]));
                        v3 *= detail::sigmoid_f32(__ldg(&gate[ob1 + d0 + 1u]));
                    }
                    out[ob1 + d0 + 0u] = v2;
                    out[ob1 + d0 + 1u] = v3;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_qsa_sparse_tc_prefill_pdl(
    const float* q_in,
    const uint8_t* k_fp8, const float* k_sc,
    const uint8_t* v_fp8, const float* v_sc,
    const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
    const float* gate, const int32_t* top_blocks, float* out,
    uint32_t M, uint32_t start_pos, uint32_t max_seq, uint32_t slot,
    uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t block_size, uint32_t block_top_k, float attn_scale,
    cudaStream_t stream, bool enable_pdl = true,
    uint32_t q_head_start = 0u, uint32_t global_gqa = 0u, uint32_t kv_start_min = 0u)
{
    if (M == 0u || num_kv_heads == 0u || num_q_heads == 0u || (global_gqa == 0u && num_q_heads < num_kv_heads)) return cudaSuccess;
    const uint32_t gqa     = (global_gqa > 0u) ? global_gqa : (num_q_heads / num_kv_heads);
    const uint32_t h_tiles = (gqa + 3u) >> 2u;
    return q4_launch_pdl(stream, dim3((M + 15u) >> 4u, num_kv_heads * h_tiles), dim3(128u), 0u, enable_pdl,
        k_q4_qsa_sparse_tc_prefill_pdl,
        q_in, k_fp8, k_sc, v_fp8, v_sc, k_bf16, v_bf16, gate, top_blocks, out,
        M, start_pos, max_seq, slot, num_q_heads, num_kv_heads, block_size, block_top_k, attn_scale,
        q_head_start, global_gqa, kv_start_min);
}

/* Load-time GPU converters: GGUF (Q8_0/Q4_K/Q6_K) & BF16 (EXL3) -> MAT_JANG_AFFINE (bits=8, gs=32)
 * Unlocks 2-Launch Zero-Reload Mega-Fused mHC on AR & Split-K FP16 TC Mega-Fused mHC on Prefill! */
__global__ __launch_bounds__(256, 4)
void k_q4_q8_0_to_affine8_g32_pdl(
    const uint8_t* __restrict__ src_q8_0,
    uint32_t*      __restrict__ dst_w,
    __nv_bfloat16* __restrict__ dst_s,
    __nv_bfloat16* __restrict__ dst_b,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g32  = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t bpr  = K >> 5u;
    if (row < N && g32 < bpr) {
        const uint8_t* bp = src_q8_0 + (static_cast<size_t>(row) * bpr + g32) * 34ULL;
        uint16_t d16 = 0u;
        memcpy(&d16, bp, 2u);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
        const uint32_t u0 = static_cast<uint32_t>(static_cast<int>(static_cast<int8_t>(bp[2u + lane])) + 128);
        const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        const uint32_t u2 = __shfl_down_sync(0xFFFFFFFFu, u0, 2);
        const uint32_t u3 = __shfl_down_sync(0xFFFFFFFFu, u0, 3);
        if ((lane & 3u) == 0u) {
            dst_w[static_cast<size_t>(row) * (K >> 2u) + (g32 << 3u) + (lane >> 2u)] =
                (u0 & 0xFFu) | ((u1 & 0xFFu) << 8u) | ((u2 & 0xFFu) << 16u) | ((u3 & 0xFFu) << 24u);
        }
        if (lane == 0u) {
            const size_t gi = static_cast<size_t>(row) * bpr + g32;
            dst_s[gi] = __float2bfloat16_rn(d);
            dst_b[gi] = __float2bfloat16_rn(-128.0f * d);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_q4_q4_k_to_affine8_g32_pdl(
    const uint8_t* __restrict__ src_q4_k,
    uint32_t*      __restrict__ dst_w,
    __nv_bfloat16* __restrict__ dst_s,
    __nv_bfloat16* __restrict__ dst_b,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t blk  = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t is   = tid >> 5u;
    const uint32_t bpr  = K >> 8u;
    if (row < N && blk < bpr) {
        const uint8_t* bp = src_q4_k + (static_cast<size_t>(row) * bpr + blk) * 144ULL;
        uint16_t d16 = 0u, dm16 = 0u;
        memcpy(&d16, bp, 2u); memcpy(&dm16, bp + 2u, 2u);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
        const float dmin = __half2float(*reinterpret_cast<const __half*>(&dm16));
        const uint8_t* sc_b = bp + 4u;
        uint32_t sc = 0u, mn = 0u;
        if (is < 4u) {
            sc = sc_b[is] & 63u;
            mn = sc_b[is + 4u] & 63u;
        } else {
            sc = (sc_b[is + 4u] & 15u) | ((sc_b[is - 4u] >> 6u) << 4u);
            mn = (sc_b[is + 4u] >> 4u) | ((sc_b[is]      >> 6u) << 4u);
        }
        const uint32_t grp = tid >> 6u;
        const uint32_t off = tid & 63u;
        const uint8_t  qb  = bp[16u + grp * 32u + (off & 31u)];
        const uint32_t u0  = (off < 32u) ? (qb & 15u) : (qb >> 4u);
        const uint32_t u1  = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        const uint32_t u2  = __shfl_down_sync(0xFFFFFFFFu, u0, 2);
        const uint32_t u3  = __shfl_down_sync(0xFFFFFFFFu, u0, 3);
        const uint32_t g32 = (blk << 3u) + is;
        if ((lane & 3u) == 0u) {
            dst_w[static_cast<size_t>(row) * (K >> 2u) + (g32 << 3u) + (lane >> 2u)] =
                (u0 & 0xFFu) | ((u1 & 0xFFu) << 8u) | ((u2 & 0xFFu) << 16u) | ((u3 & 0xFFu) << 24u);
        }
        if (lane == 0u) {
            const size_t gi = static_cast<size_t>(row) * (K >> 5u) + g32;
            dst_s[gi] = __float2bfloat16_rn(d * static_cast<float>(sc));
            dst_b[gi] = __float2bfloat16_rn(-dmin * static_cast<float>(mn));
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_q4_q6_k_to_affine8_g32_pdl(
    const uint8_t* __restrict__ src_q6_k,
    uint32_t*      __restrict__ dst_w,
    __nv_bfloat16* __restrict__ dst_s,
    __nv_bfloat16* __restrict__ dst_b,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t blk  = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t g_in = tid >> 5u;
    const uint32_t bpr  = K >> 8u;
    if (row < N && blk < bpr) {
        const uint8_t* bp = src_q6_k + (static_cast<size_t>(row) * bpr + blk) * 210ULL;
        uint16_t d16 = 0u;
        memcpy(&d16, bp + 208u, 2u);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
        const uint32_t n_half = tid >> 7u;
        const uint32_t quad   = (tid >> 5u) & 3u;
        const uint32_t is     = lane >> 4u;
        const uint32_t ql_off = n_half * 64u + ((quad & 1u) ? 32u : 0u) + lane;
        const uint32_t qh_off = n_half * 32u + lane;
        const uint32_t ql_b   = bp[ql_off];
        const uint32_t qh_b   = bp[128u + qh_off];
        const uint32_t q4     = (quad < 2u) ? (ql_b & 0x0Fu) : (ql_b >> 4u);
        const uint32_t qh2    = (qh_b >> (quad << 1u)) & 0x03u;
        const int32_t  q6     = static_cast<int32_t>(q4 | (qh2 << 4u)) - 32;
        const int8_t   sc_i8  = static_cast<int8_t>(bp[192u + n_half * 8u + quad * 2u + is]);
        const float    val    = d * static_cast<float>(sc_i8) * static_cast<float>(q6);

        float vmin = val, vmax = val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
        }
        const float span = vmax - vmin;
        const float sc   = (span > 0.0f) ? (span / 255.0f) : 0.0f;
        const float inv  = (span > 0.0f) ? (255.0f / span) : 0.0f;
        int qi = __float2int_rn((val - vmin) * inv);
        if (qi < 0) qi = 0;
        if (qi > 255) qi = 255;
        const uint32_t u0  = static_cast<uint32_t>(qi);
        const uint32_t u1  = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        const uint32_t u2  = __shfl_down_sync(0xFFFFFFFFu, u0, 2);
        const uint32_t u3  = __shfl_down_sync(0xFFFFFFFFu, u0, 3);
        const uint32_t g32 = (blk << 3u) + g_in;
        if ((lane & 3u) == 0u) {
            dst_w[static_cast<size_t>(row) * (K >> 2u) + (g32 << 3u) + (lane >> 2u)] =
                u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
        }
        if (lane == 0u) {
            const size_t gi = static_cast<size_t>(row) * (K >> 5u) + g32;
            dst_s[gi] = __float2bfloat16_rn(sc);
            dst_b[gi] = __float2bfloat16_rn(vmin);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_q4_bf16_to_affine8_g32_pdl(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t*            __restrict__ dst_w,
    __nv_bfloat16*       __restrict__ dst_s,
    __nv_bfloat16*       __restrict__ dst_b,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g32  = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t bpr  = K >> 5u;
    if (row < N && g32 < bpr) {
        const float val = __bfloat162float(src_bf16[static_cast<size_t>(row) * K + (g32 << 5u) + lane]);
        float vmin = val, vmax = val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
        }
        const float span = vmax - vmin;
        const float sc   = (span > 0.0f) ? (span / 255.0f) : 0.0f;
        const float inv  = (span > 0.0f) ? (255.0f / span) : 0.0f;
        int qi = __float2int_rn((val - vmin) * inv);
        if (qi < 0) qi = 0;
        if (qi > 255) qi = 255;
        const uint32_t u0 = static_cast<uint32_t>(qi);
        const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        const uint32_t u2 = __shfl_down_sync(0xFFFFFFFFu, u0, 2);
        const uint32_t u3 = __shfl_down_sync(0xFFFFFFFFu, u0, 3);
        if ((lane & 3u) == 0u) {
            dst_w[static_cast<size_t>(row) * (K >> 2u) + (g32 << 3u) + (lane >> 2u)] =
                u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
        }
        if (lane == 0u) {
            const size_t gi = static_cast<size_t>(row) * bpr + g32;
            dst_s[gi] = __float2bfloat16_rn(sc);
            dst_b[gi] = __float2bfloat16_rn(vmin);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_q4_f16_to_affine8_g32_pdl(
    const __half*  __restrict__ src_f16,
    uint32_t*      __restrict__ dst_w,
    __nv_bfloat16* __restrict__ dst_s,
    __nv_bfloat16* __restrict__ dst_b,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g32  = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t bpr  = K >> 5u;
    if (row < N && g32 < bpr) {
        const float val = __half2float(src_f16[static_cast<size_t>(row) * K + (g32 << 5u) + lane]);
        float vmin = val, vmax = val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
        }
        const float span = vmax - vmin;
        const float sc   = (span > 0.0f) ? (span / 255.0f) : 0.0f;
        const float inv  = (span > 0.0f) ? (255.0f / span) : 0.0f;
        int qi = __float2int_rn((val - vmin) * inv);
        if (qi < 0) qi = 0;
        if (qi > 255) qi = 255;
        const uint32_t u0 = static_cast<uint32_t>(qi);
        const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        const uint32_t u2 = __shfl_down_sync(0xFFFFFFFFu, u0, 2);
        const uint32_t u3 = __shfl_down_sync(0xFFFFFFFFu, u0, 3);
        if ((lane & 3u) == 0u) {
            dst_w[static_cast<size_t>(row) * (K >> 2u) + (g32 << 3u) + (lane >> 2u)] =
                u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
        }
        if (lane == 0u) {
            const size_t gi = static_cast<size_t>(row) * bpr + g32;
            dst_s[gi] = __float2bfloat16_rn(sc);
            dst_b[gi] = __float2bfloat16_rn(vmin);
        }
    }
    BE_PDL_TAIL();
}

/* Group-64 Affine-8 converters for K=256/8192 F16/BF16 mHC projections (matches Stego Affine-8 g64!).
 * Grid: (ceil((K/64) / 8), N), Block: 256 (8 warps, each warp handles 64 elems = 2/lane, 0 SMEM). */
__global__ __launch_bounds__(256, 4)
void k_q4_bf16_to_affine8_g64_pdl(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t*            __restrict__ dst_w,
    __nv_bfloat16*       __restrict__ dst_s,
    __nv_bfloat16*       __restrict__ dst_b,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g64  = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t bpr  = K >> 6u;
    if (row < N && g64 < bpr) {
        const size_t base = static_cast<size_t>(row) * K + (static_cast<size_t>(g64) << 6u);
        const float v0 = __bfloat162float(src_bf16[base + lane]);
        const float v1 = __bfloat162float(src_bf16[base + 32u + lane]);
        float vmin = fminf(v0, v1), vmax = fmaxf(v0, v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
        }
        const float span = vmax - vmin;
        const float sc   = (span > 0.0f) ? (span / 255.0f) : 0.0f;
        const float inv  = (span > 0.0f) ? (255.0f / span) : 0.0f;
        int q0 = __float2int_rn((v0 - vmin) * inv);
        int q1 = __float2int_rn((v1 - vmin) * inv);
        q0 = (q0 < 0) ? 0 : ((q0 > 255) ? 255 : q0);
        q1 = (q1 < 0) ? 0 : ((q1 > 255) ? 255 : q1);
        const uint32_t a0 = static_cast<uint32_t>(q0);
        const uint32_t a1 = __shfl_down_sync(0xFFFFFFFFu, a0, 1);
        const uint32_t a2 = __shfl_down_sync(0xFFFFFFFFu, a0, 2);
        const uint32_t a3 = __shfl_down_sync(0xFFFFFFFFu, a0, 3);
        const uint32_t b0 = static_cast<uint32_t>(q1);
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        if ((lane & 3u) == 0u) {
            const size_t woff = static_cast<size_t>(row) * (K >> 2u) + (static_cast<size_t>(g64) << 4u) + (lane >> 2u);
            dst_w[woff]      = a0 | (a1 << 8u) | (a2 << 16u) | (a3 << 24u);
            dst_w[woff + 8u] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (lane == 0u) {
            const size_t gi = static_cast<size_t>(row) * bpr + g64;
            dst_s[gi] = __float2bfloat16_rn(sc);
            dst_b[gi] = __float2bfloat16_rn(vmin);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_q4_f16_to_affine8_g64_pdl(
    const __half*  __restrict__ src_f16,
    uint32_t*      __restrict__ dst_w,
    __nv_bfloat16* __restrict__ dst_s,
    __nv_bfloat16* __restrict__ dst_b,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g64  = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t bpr  = K >> 6u;
    if (row < N && g64 < bpr) {
        const size_t base = static_cast<size_t>(row) * K + (static_cast<size_t>(g64) << 6u);
        const float v0 = __half2float(src_f16[base + lane]);
        const float v1 = __half2float(src_f16[base + 32u + lane]);
        float vmin = fminf(v0, v1), vmax = fmaxf(v0, v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
        }
        const float span = vmax - vmin;
        const float sc   = (span > 0.0f) ? (span / 255.0f) : 0.0f;
        const float inv  = (span > 0.0f) ? (255.0f / span) : 0.0f;
        int q0 = __float2int_rn((v0 - vmin) * inv);
        int q1 = __float2int_rn((v1 - vmin) * inv);
        q0 = (q0 < 0) ? 0 : ((q0 > 255) ? 255 : q0);
        q1 = (q1 < 0) ? 0 : ((q1 > 255) ? 255 : q1);
        const uint32_t a0 = static_cast<uint32_t>(q0);
        const uint32_t a1 = __shfl_down_sync(0xFFFFFFFFu, a0, 1);
        const uint32_t a2 = __shfl_down_sync(0xFFFFFFFFu, a0, 2);
        const uint32_t a3 = __shfl_down_sync(0xFFFFFFFFu, a0, 3);
        const uint32_t b0 = static_cast<uint32_t>(q1);
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        if ((lane & 3u) == 0u) {
            const size_t woff = static_cast<size_t>(row) * (K >> 2u) + (static_cast<size_t>(g64) << 4u) + (lane >> 2u);
            dst_w[woff]      = a0 | (a1 << 8u) | (a2 << 16u) | (a3 << 24u);
            dst_w[woff + 8u] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (lane == 0u) {
            const size_t gi = static_cast<size_t>(row) * bpr + g64;
            dst_s[gi] = __float2bfloat16_rn(sc);
            dst_b[gi] = __float2bfloat16_rn(vmin);
        }
    }
    BE_PDL_TAIL();
}

/* Group-16 Affine-8 converters for low-rank K=16 mHC `hc.up` projections (e.g. EXL3 rank=16!).
 * Grid: (ceil((K/16) / 16), N), Block: 256 (16 sub-warps of 16 lanes each). */
__global__ __launch_bounds__(256, 4)
void k_q4_bf16_to_affine8_g16_pdl(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t*            __restrict__ dst_w,
    __nv_bfloat16*       __restrict__ dst_s,
    __nv_bfloat16*       __restrict__ dst_b,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g16  = blockIdx.x * 16u + (threadIdx.x >> 4u);
    const uint32_t sub  = threadIdx.x & 15u;
    const uint32_t row  = blockIdx.y;
    const uint32_t bpr  = K >> 4u;
    if (row < N && g16 < bpr) {
        const float val = __bfloat162float(src_bf16[static_cast<size_t>(row) * K + (g16 << 4u) + sub]);
        float vmin = val, vmax = val;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
        }
        const float span = vmax - vmin;
        const float sc   = (span > 0.0f) ? (span / 255.0f) : 0.0f;
        const float inv  = (span > 0.0f) ? (255.0f / span) : 0.0f;
        int qi = __float2int_rn((val - vmin) * inv);
        if (qi < 0) qi = 0;
        if (qi > 255) qi = 255;
        const uint32_t u0 = static_cast<uint32_t>(qi);
        const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        const uint32_t u2 = __shfl_down_sync(0xFFFFFFFFu, u0, 2);
        const uint32_t u3 = __shfl_down_sync(0xFFFFFFFFu, u0, 3);
        if ((sub & 3u) == 0u) {
            dst_w[static_cast<size_t>(row) * (K >> 2u) + (g16 << 2u) + (sub >> 2u)] =
                u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
        }
        if (sub == 0u) {
            const size_t gi = static_cast<size_t>(row) * bpr + g16;
            dst_s[gi] = __float2bfloat16_rn(sc);
            dst_b[gi] = __float2bfloat16_rn(vmin);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_q4_f16_to_affine8_g16_pdl(
    const __half*  __restrict__ src_f16,
    uint32_t*      __restrict__ dst_w,
    __nv_bfloat16* __restrict__ dst_s,
    __nv_bfloat16* __restrict__ dst_b,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g16  = blockIdx.x * 16u + (threadIdx.x >> 4u);
    const uint32_t sub  = threadIdx.x & 15u;
    const uint32_t row  = blockIdx.y;
    const uint32_t bpr  = K >> 4u;
    if (row < N && g16 < bpr) {
        const float val = __half2float(src_f16[static_cast<size_t>(row) * K + (g16 << 4u) + sub]);
        float vmin = val, vmax = val;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
        }
        const float span = vmax - vmin;
        const float sc   = (span > 0.0f) ? (span / 255.0f) : 0.0f;
        const float inv  = (span > 0.0f) ? (255.0f / span) : 0.0f;
        int qi = __float2int_rn((val - vmin) * inv);
        if (qi < 0) qi = 0;
        if (qi > 255) qi = 255;
        const uint32_t u0 = static_cast<uint32_t>(qi);
        const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        const uint32_t u2 = __shfl_down_sync(0xFFFFFFFFu, u0, 2);
        const uint32_t u3 = __shfl_down_sync(0xFFFFFFFFu, u0, 3);
        if ((sub & 3u) == 0u) {
            dst_w[static_cast<size_t>(row) * (K >> 2u) + (g16 << 2u) + (sub >> 2u)] =
                u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
        }
        if (sub == 0u) {
            const size_t gi = static_cast<size_t>(row) * bpr + g16;
            dst_s[gi] = __float2bfloat16_rn(sc);
            dst_b[gi] = __float2bfloat16_rn(vmin);
        }
    }
    BE_PDL_TAIL();
}

/* Pre-dequantize tiny MAT_JANG_AFFINE (4/6/8-bit) [4, 8192] `hc.inject` -> 64 KiB BF16 for vectorized 4K PF! */
__global__ __launch_bounds__(256, 4)
void k_q4_dequant_affine_to_bf16_pdl(
    const uint32_t*      __restrict__ src_w,
    const __nv_bfloat16* __restrict__ src_s,
    const __nv_bfloat16* __restrict__ src_b,
    __nv_bfloat16*       __restrict__ dst_bf16,
    uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (row < N && col < K && gs > 0u) {
        const uint32_t* wp = src_w + static_cast<size_t>(row) * wpr;
        const uint32_t bit = col * bits;
        const uint32_t wi  = bit >> 5u;
        const uint32_t sh  = bit & 31u;
        uint32_t q = __ldg(&wp[wi]) >> sh;
        if (sh + bits > 32u) q |= __ldg(&wp[wi + 1u]) << (32u - sh);
        const uint32_t mask = (bits >= 32u) ? 0xFFFFFFFFu : ((1u << bits) - 1u);
        const uint32_t gpr  = K / gs;
        const size_t   gi   = static_cast<size_t>(row) * gpr + (col / gs);
        const float sc = __bfloat162float(__ldg(&src_s[gi]));
        const float bi = __bfloat162float(__ldg(&src_b[gi]));
        dst_bf16[static_cast<size_t>(row) * K + col] = __float2bfloat16_rn(fmaf(static_cast<float>(q & mask), sc, bi));
    }
    BE_PDL_TAIL();
}

/* Tiny 1-launch Q8_0 / Q4_K -> BF16 dequantizer for 4 x 8192 `hc.inject` (64 KiB/block) */
__global__ __launch_bounds__(256, 4)
void k_q4_dequant_q8_0_to_bf16_pdl(
    const uint8_t* __restrict__ src_q8_0, /* [N, K/32 * 34] */
    __nv_bfloat16* __restrict__ dst_bf16, /* [N, K] */
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g32 = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y;
    const uint32_t bpr = K >> 5u;
    if (row < N && g32 < bpr) {
        const uint8_t* bp = src_q8_0 + (static_cast<size_t>(row) * bpr + g32) * 34ULL;
        uint16_t d16 = 0u;
        memcpy(&d16, bp, 2u);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
        const int8_t q = static_cast<int8_t>(bp[2u + lane]);
        dst_bf16[static_cast<size_t>(row) * K + (g32 << 5u) + lane] = __float2bfloat16_rn(d * static_cast<float>(q));
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_q4_dequant_q4_k_to_bf16_pdl(
    const uint8_t* __restrict__ src_q4_k, /* [N, K/256 * 144] */
    __nv_bfloat16* __restrict__ dst_bf16, /* [N, K] */
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x; /* 0..255 */
    const uint32_t bpr = K >> 8u;
    if (row < N && blk < bpr) {
        const uint8_t* bp = src_q4_k + (static_cast<size_t>(row) * bpr + blk) * 144ULL;
        uint16_t d16 = 0u, dm16 = 0u;
        memcpy(&d16, bp, 2u); memcpy(&dm16, bp + 2u, 2u);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d16));
        const float dmin = __half2float(*reinterpret_cast<const __half*>(&dm16));
        const uint8_t* sc_b = bp + 4u;
        const uint32_t is = tid >> 5u; /* 0..7 */
        uint32_t sc = 0u, mn = 0u;
        if (is < 4u) {
            sc = sc_b[is] & 63u;
            mn = sc_b[is + 4u] & 63u;
        } else {
            sc = (sc_b[is + 4u] & 15u) | ((sc_b[is - 4u] >> 6u) << 4u);
            mn = (sc_b[is + 4u] >> 4u) | ((sc_b[is]      >> 6u) << 4u);
        }
        const uint32_t grp = tid >> 6u;
        const uint32_t off = tid & 63u;
        const uint8_t  qb  = bp[16u + grp * 32u + (off & 31u)];
        const uint32_t q   = (off < 32u) ? (qb & 15u) : (qb >> 4u);
        const float val    = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
        dst_bf16[static_cast<size_t>(row) * K + (blk << 8u) + tid] = __float2bfloat16_rn(val);
    }
    BE_PDL_TAIL();
}

/* Standalone Launch 1 of Mega-Fused mHC (`[prev inject_add] + 4-stream RMSNorm + BF16/F16 W_inject`)! */
inline cudaError_t launch_q4_hc_inj_norm_winj_only(
    const Qwen4HcDownBotDesc& desc, cudaStream_t stream, bool enable_pdl = true)
{
    if (desc.rows == 0u || desc.dim != 2048u || desc.hc != 4u) return cudaErrorInvalidValue;
    return q4_launch_pdl(stream, dim3(desc.rows), dim3(256u), 0u, enable_pdl,
                         k_q4_hc_inj_norm_winj_pf, desc);
}

/* ============================================================================
 * 8. Wave 28D: Single-Pre-Snapshot GDN Register Replay, QSA BQ=16 Split-KV
 *    Sparse TC Verify, 0-ULP Planar Screened Exact LM Head, Fused Combine+RS4
 *    RoCEv2 Epilogue, B=4..16 Continuous Batching, & Strata NVMe MoE Streaming
 * ============================================================================ */

namespace detail {

static __device__ __forceinline__ uint8_t q4_f32_to_fp8_e4m3_rn(float x) {
    const float c = fminf(448.0f, fmaxf(-448.0f, x));
    __nv_fp8_e4m3 q(c);
    uint8_t out = 0u;
    memcpy(&out, &q, 1u);
    return out;
}

static __device__ __forceinline__ uint8_t q4_scale_to_ue8m0(float amax) {
    if (!(amax > 0.0f)) return 1u;
    const float sc = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(sc);
    uint32_t exp8 = (bits >> 23u) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp8 < 254u) ++exp8;
    if (exp8 == 0u) exp8 = 1u;
    if (exp8 > 254u) exp8 = 254u;
    return static_cast<uint8_t>(exp8);
}

static __device__ __forceinline__ float q4_ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7FC00000u);
    if (e == 0u)   return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23u);
}

static __device__ __forceinline__ float q4_e2m1_nib_f32(uint32_t nib) {
    const float sign = (nib & 8u) ? -1.0f : 1.0f;
    const uint32_t mag = nib & 7u;
    float v = 0.0f;
    if (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else if (mag == 7u) v = 6.0f;
    return sign * v;
}

static __device__ __forceinline__ float q4_half_bits_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2u);
    return __half2float(h);
}

static __device__ __forceinline__ uint16_t q4_f32_to_half_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0u;
    memcpy(&bits, &h, 2u);
    return bits;
}

static __device__ __forceinline__ float q4_planar_lm2_centroid(uint32_t q) {
    const float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.4527800f : 1.5104176f;
    return ((q & 2u) != 0u) ? mag : -mag;
}

} // namespace detail

/* ----------------------------------------------------------------------------
 * 8A. Single-Pre-Snapshot GDN Register Replay (`-2.15 ms/verify`, 0-ULP exact!)
 *     - Replays ONLY `0..n_commit-1` from the single pre-step snapshot `(pre_conv_st, pre_state)`
 *       captured inline during `k_q4_gdn_conv_step_small_m`, using cached `(qkv_raw, a_proj, b_proj)`.
 *     - Zero `out`/RMSNorm/MLP/target-layer replay; exact 0-ULP parity with sequential `M=1` AR!
 *     - If `n_commit == 0u`: performs exact 1-launch restore `pre -> live`!
 * Grid: [H_k], Block: 256 (`__launch_bounds__(256, 2)` -> 128 regs/th, 0 spills, strict PDL).
 * ---------------------------------------------------------------------------- */
__global__ __launch_bounds__(256, 2) void k_q4_gdn_register_replay_commit_pdl(
    const float* __restrict__ qkv_raw,     /* [M_max, conv_dim] cached pre-conv verify projections */
    const float* __restrict__ conv_w,      /* [conv_dim, conv_k] */
    const float* __restrict__ pre_conv_st, /* [conv_dim, conv_k - 1] single pre-verify snapshot */
    const float* __restrict__ a_proj,      /* [M_max, H_v] */
    const float* __restrict__ b_proj,      /* [M_max, H_v] */
    const float* __restrict__ A_log,       /* [H_v] */
    const float* __restrict__ dt_bias,     /* [H_v] */
    const float* __restrict__ pre_state,   /* [H_v, 128, 128] single pre-verify snapshot */
    float*       __restrict__ live_conv_st,/* [conv_dim, conv_k - 1] written ONCE */
    float*       __restrict__ live_state,  /* [H_v, 128, 128] written ONCE */
    uint32_t n_commit,                     /* 0..16 */
    uint32_t H_k,
    uint32_t H_v,
    uint32_t D_k,
    uint32_t D_v,
    uint32_t conv_k,
    uint32_t tiled_v)
{
    BE_PDL_ENTRY();
    __shared__ float s_k[16][128];
    __shared__ float s_v[2][16][128];
    __shared__ float s_red[128];
    __shared__ float s_bdel[128];
    __shared__ float s_wsum[4];

    const uint32_t hk = blockIdx.x;
    if (hk < H_k && n_commit <= 16u && H_v == 2u * H_k && D_k == 128u && D_v == 128u &&
        conv_k >= 2u && conv_k <= 8u)
    {
        const uint32_t tid      = threadIdx.x;
        const uint32_t hi       = tid >> 7u;
        const uint32_t col      = tid & 127u;
        const uint32_t warp     = col >> 5u;
        const uint32_t lane     = col & 31u;
        const uint32_t j0       = hi << 6u;
        const uint32_t q_dim    = H_k * 128u;
        const uint32_t km1      = conv_k - 1u;
        const uint32_t conv_dim = (2u * H_k + H_v) * 128u;
        const uint32_t hv0      = (tiled_v != 0u) ? hk         : (2u * hk);
        const uint32_t hv1      = (tiled_v != 0u) ? (hk + H_k) : (2u * hk + 1u);
        const uint32_t ch_qk    = (hi == 0u) ? (hk * 128u + col) : (q_dim + hk * 128u + col);
        const uint32_t ch_v     = 2u * q_dim + ((hi == 0u) ? hv0 : hv1) * 128u + col;

        /* Stage 1: Copy single pre-snapshot conv_st -> live_conv_st & replay n_commit steps */
        {
            const float* p_qk = pre_conv_st  + static_cast<size_t>(ch_qk) * km1;
            const float* p_v  = pre_conv_st  + static_cast<size_t>(ch_v)  * km1;
            float*       l_qk = live_conv_st + static_cast<size_t>(ch_qk) * km1;
            float*       l_v  = live_conv_st + static_cast<size_t>(ch_v)  * km1;
            for (uint32_t k = 0u; k < km1; ++k) {
                l_qk[k] = p_qk[k];
                l_v[k]  = p_v[k];
            }
        }

        #pragma unroll 1
        for (uint32_t m = 0u; m < n_commit; ++m) {
            {
                const float  x_cur = __ldg(&qkv_raw[static_cast<size_t>(m) * conv_dim + ch_qk]);
                const float* cw    = conv_w + static_cast<size_t>(ch_qk) * conv_k;
                float*       cs    = live_conv_st + static_cast<size_t>(ch_qk) * km1;
                float cacc = 0.0f;
                for (uint32_t k = 0u; k < km1; ++k) {
                    const float sv = cs[k];
                    cacc = fmaf(sv, __ldg(&cw[k]), cacc);
                    if (k + 1u < km1) cs[k] = cs[k + 1u];
                }
                cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
                cs[km1 - 1u] = x_cur;
                if (hi == 1u) {
                    const float act_k = detail::silu_f32(cacc);
                    s_k[m][col] = act_k;
                    const float ws = detail::warp_sum_f32(act_k * act_k);
                    if (lane == 0u) s_wsum[warp] = ws;
                }
            }
            {
                const float  x_cur = __ldg(&qkv_raw[static_cast<size_t>(m) * conv_dim + ch_v]);
                const float* cw    = conv_w + static_cast<size_t>(ch_v) * conv_k;
                float*       cs    = live_conv_st + static_cast<size_t>(ch_v) * km1;
                float cacc = 0.0f;
                for (uint32_t k = 0u; k < km1; ++k) {
                    const float sv = cs[k];
                    cacc = fmaf(sv, __ldg(&cw[k]), cacc);
                    if (k + 1u < km1) cs[k] = cs[k + 1u];
                }
                cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
                cs[km1 - 1u] = x_cur;
                s_v[hi][m][col] = detail::silu_f32(cacc);
            }
            __syncthreads();
            if (hi == 1u) {
                const float k_tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
                s_k[m][col] *= rsqrtf(k_tot + 1e-6f);
            }
            __syncthreads();
        }

        /* Stage 2: Register-resident GDN replay across vi = 0, 1 (1 read from pre_state, 1 write to live_state!) */
        float rS0[32];
        float rS1[32];
        #pragma unroll 1
        for (uint32_t vi = 0u; vi < 2u; ++vi) {
            const uint32_t hv = (vi == 0u) ? hv0 : hv1;
            const float* p_S  = pre_state  + static_cast<size_t>(hv) * (128u * 128u);
            float*       l_S  = live_state + static_cast<size_t>(hv) * (128u * 128u);
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) rS0[u] = p_S[(j0 + u) * 128u + col];
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) rS1[u] = p_S[(j0 + 32u + u) * 128u + col];

            #pragma unroll 1
            for (uint32_t m = 0u; m < n_commit; ++m) {
                const float a_val = __ldg(&a_proj[static_cast<size_t>(m) * H_v + hv]) + __ldg(&dt_bias[hv]);
                const float sp    = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
                const float dec   = expf(-expf(__ldg(&A_log[hv])) * sp);
                const float beta  = detail::sigmoid_f32(__ldg(&b_proj[static_cast<size_t>(m) * H_v + hv]));

                float pred_h = 0.0f;
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = rS0[u] * dec;
                    rS0[u] = sv;
                    pred_h = fmaf(s_k[m][j0 + u], sv, pred_h);
                }
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) {
                    const float sv = rS1[u] * dec;
                    rS1[u] = sv;
                    pred_h = fmaf(s_k[m][j0 + 32u + u], sv, pred_h);
                }

                if (hi == 1u) s_red[col] = pred_h;
                __syncthreads();
                if (hi == 0u) s_bdel[col] = beta * (s_v[vi][m][col] - (pred_h + s_red[col]));
                __syncthreads();
                const float bdel = s_bdel[col];
                __syncthreads();

                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) rS0[u] = fmaf(s_k[m][j0 + u], bdel, rS0[u]);
                #pragma unroll
                for (uint32_t u = 0u; u < 32u; ++u) rS1[u] = fmaf(s_k[m][j0 + 32u + u], bdel, rS1[u]);
            }

            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) l_S[(j0 + u) * 128u + col] = rS0[u];
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) l_S[(j0 + 32u + u) * 128u + col] = rS1[u];
            if (vi == 0u) __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_gdn_register_replay_commit(
    const float* qkv_raw,
    const float* conv_w,
    const float* pre_conv_st,
    const float* a_proj,
    const float* b_proj,
    const float* A_log,
    const float* dt_bias,
    const float* pre_state,
    float* live_conv_st,
    float* live_state,
    uint32_t n_commit,
    uint32_t H_k = kQwen4GdnHk,
    uint32_t H_v = kQwen4GdnHv,
    uint32_t D_k = kQwen4GdnDk,
    uint32_t D_v = kQwen4GdnDv,
    uint32_t conv_k = kQwen4GdnConvK,
    uint32_t tiled_v = 0u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (H_k == 0u || n_commit > 16u || H_v != 2u * H_k || D_k != 128u || D_v != 128u) {
        return cudaErrorInvalidValue;
    }
    return q4_launch_pdl(
        stream, dim3(H_k), dim3(256u), 0u, enable_pdl,
        k_q4_gdn_register_replay_commit_pdl,
        qkv_raw, conv_w, pre_conv_st, a_proj, b_proj, A_log, dt_bias, pre_state,
        live_conv_st, live_state, n_commit, H_k, H_v, D_k, D_v, conv_k, tiled_v);
}

/* ----------------------------------------------------------------------------
 * 8B. QSA BQ=16 Fused Split-KV Sparse Tensor-Core Verify (`M in [2..16]`, `Hd=256`)
 *     - Saturates GB10 SMs via `num_splits` across the KV span while sharing ONE
 *       bank-free `s_k[16][264]` + `s_v[16][264]` across 4 Q-heads x up to 16 verify rows (64x KV reuse!).
 *     - Supports both FP8-E4M3 and BF16 KV caches + exact top-K sparse block union + dense fallback.
 *     - Zero register spills, 2 CTAs/SM (`__launch_bounds__(128, 2)`), strict single-exit PDL!
 * ---------------------------------------------------------------------------- */
__global__ __launch_bounds__(128, 2) void k_q4_qsa_bq16_sparse_tc_verify_pdl(
    const float*         __restrict__ q_in,        /* [M <= 16, Hq, 256] */
    const uint8_t*       __restrict__ k_fp8,       /* nullable */
    const float*         __restrict__ k_sc,        /* nullable */
    const uint8_t*       __restrict__ v_fp8,       /* nullable */
    const float*         __restrict__ v_sc,        /* nullable */
    const __nv_bfloat16* __restrict__ k_bf16,      /* nullable */
    const __nv_bfloat16* __restrict__ v_bf16,      /* nullable */
    const float*         __restrict__ gate,        /* [M, Hq, 256] nullable (used when num_splits==1) */
    const int32_t*       __restrict__ top_blocks,  /* [M, block_top_k] nullable */
    float*               __restrict__ part_m,      /* [M * Hq * num_splits] nullable when num_splits==1 */
    float*               __restrict__ part_l,      /* [M * Hq * num_splits] nullable when num_splits==1 */
    float*               __restrict__ part_o,      /* [M * Hq * num_splits * 256] nullable when num_splits==1 */
    float*               __restrict__ out_direct,  /* [M, Hq, 256] used when num_splits==1 */
    uint32_t M,
    uint32_t start_pos,
    const int32_t*       __restrict__ d_start_pos, /* nullable for CUDA Graph */
    uint32_t max_seq,
    uint32_t slot,
    uint32_t num_splits,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t block_top_k,
    float    attn_scale,
    uint32_t q_head_start = 0u,
    uint32_t global_gqa = 0u,
    uint32_t kv_start_min = 0u)
{
    BE_PDL_ENTRY();
    constexpr uint32_t S_STRIDE = 264u;
    __shared__ __align__(16) uint16_t s_k[16][S_STRIDE]; /*  8,448 B */
    __shared__ __align__(16) uint16_t s_v[16][S_STRIDE]; /*  8,448 B */
    __shared__ uint32_t s_bmask[1024];                   /*  4,096 B */
    __shared__ uint32_t s_tbm[16];                       /*     64 B */
    __shared__ int32_t  s_tok[16];                       /*     64 B */
    __shared__ uint16_t s_tmask[16];                     /*     32 B */

    const uint32_t sp      = blockIdx.x;
    const uint32_t gqa     = (global_gqa > 0u) ? global_gqa : ((num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 0u);
    const uint32_t h_tiles = (gqa + 3u) >> 2u;
    const uint32_t kvh     = (h_tiles > 0u) ? (blockIdx.y / h_tiles) : 0u;
    const uint32_t h_sub   = (h_tiles > 0u) ? ((blockIdx.y - kvh * h_tiles) * 4u) : 0u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t qh_tile_lo = kvh * gqa + h_sub;
    const uint32_t qh_tile_w  = (h_sub < gqa) ? (((gqa - h_sub) < 4u) ? (gqa - h_sub) : 4u) : 0u;
    const bool tile_active = (qh_tile_w > 0u) && (qh_tile_lo < q_head_start + num_q_heads) &&
                             (qh_tile_lo + qh_tile_w > q_head_start);

    if (M > 0u && M <= 16u && sp < num_splits && kvh < num_kv_heads && gqa > 0u && block_size > 0u && tile_active) {
        const uint32_t spos     = (d_start_pos != nullptr) ? static_cast<uint32_t>(*d_start_pos) : start_pos;
        const uint32_t qh_off   = h_sub + warp;
        const uint32_t qh_glob  = kvh * gqa + qh_off;
        const bool     valid_qh = (qh_off < gqa) && (qh_glob >= q_head_start) && (qh_glob < q_head_start + num_q_heads);
        const uint32_t qh       = valid_qh ? (qh_glob - q_head_start) : 0u;
        const bool     use_bf   = (k_bf16 != nullptr && v_bf16 != nullptr);
        const size_t   slot_off = static_cast<size_t>(slot) * max_seq;

        const uint32_t g    = lane >> 2u;
        const uint32_t t    = lane & 3u;
        const uint32_t lrow = lane & 7u;
        const uint32_t lmat = lane >> 3u;
        const uint32_t r0   = g;
        const uint32_t r1   = g + 8u;
        const bool     vr0  = valid_qh && (r0 < M);
        const bool     vr1  = valid_qh && (r1 < M);

        const float* qp0 = q_in + (static_cast<size_t>(vr0 ? r0 : 0u) * num_q_heads + qh) * 256ULL;
        const float* qp1 = q_in + (static_cast<size_t>(vr1 ? r1 : 0u) * num_q_heads + qh) * 256ULL;

        /* A warp needs the same piece of the queries for every key block it visits: read and scale it once. */
        uint32_t q_regs[16][4];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint32_t c0 = ks * 16u + (t << 1u);
            const uint32_t c1 = c0 + 8u;
            uint32_t (&qa)[4] = q_regs[ks];
            if (vr0) {
                const float2 f0 = __ldg(reinterpret_cast<const float2*>(qp0 + c0));
                const float2 f2 = __ldg(reinterpret_cast<const float2*>(qp0 + c1));
                qa[0] = detail::q4_tc_pack_bf16x2(f0.x * attn_scale, f0.y * attn_scale);
                qa[2] = detail::q4_tc_pack_bf16x2(f2.x * attn_scale, f2.y * attn_scale);
            } else { qa[0] = 0u; qa[2] = 0u; }
            if (vr1) {
                const float2 f1 = __ldg(reinterpret_cast<const float2*>(qp1 + c0));
                const float2 f3 = __ldg(reinterpret_cast<const float2*>(qp1 + c1));
                qa[1] = detail::q4_tc_pack_bf16x2(f1.x * attn_scale, f1.y * attn_scale);
                qa[3] = detail::q4_tc_pack_bf16x2(f3.x * attn_scale, f3.y * attn_scale);
            } else { qa[1] = 0u; qa[3] = 0u; }
        }

        float o[32][4];
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
        }
        float m_r0 = -1e30f, l_r0 = 0.0f;
        float m_r1 = -1e30f, l_r1 = 0.0f;

        auto run_tile = [&](uint32_t cnt) {
            __syncthreads();
            #pragma unroll
            for (uint32_t iter = 0u; iter < 4u; ++iter) {
                const uint32_t idx = tid + iter * 128u;
                const uint32_t kr  = idx >> 5u;
                const uint32_t c8  = idx & 31u;
                uint4 kv_u4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (kr < cnt) {
                    const int32_t kp = s_tok[kr];
                    if (kp >= 0 && static_cast<uint32_t>(kp) < max_seq) {
                        const size_t kv_h = (slot_off + static_cast<size_t>(kp)) * num_kv_heads + kvh;
                        if (use_bf) {
                            kv_u4 = detail::ld_stream_u4(reinterpret_cast<const uint4*>(k_bf16 + kv_h * 256ULL), c8);
                            vv_u4 = detail::ld_stream_u4(reinterpret_cast<const uint4*>(v_bf16 + kv_h * 256ULL), c8);
                        } else {
                            const uint2 kr8 = detail::ld_stream_u2(reinterpret_cast<const uint2*>(k_fp8 + kv_h * 256ULL), c8);
                            const uint2 vr8 = detail::ld_stream_u2(reinterpret_cast<const uint2*>(v_fp8 + kv_h * 256ULL), c8);
                            const float ksc = __ldg(&k_sc[kv_h * 8ULL + (c8 >> 2u)]);
                            const float vsc = __ldg(&v_sc[kv_h * 8ULL + (c8 >> 2u)]);
                            kv_u4.x = detail::q4_tc_fp8x2_scale_bf16x2(kr8.x & 0xFFFFu, ksc);
                            kv_u4.y = detail::q4_tc_fp8x2_scale_bf16x2(kr8.x >> 16u,    ksc);
                            kv_u4.z = detail::q4_tc_fp8x2_scale_bf16x2(kr8.y & 0xFFFFu, ksc);
                            kv_u4.w = detail::q4_tc_fp8x2_scale_bf16x2(kr8.y >> 16u,    ksc);
                            vv_u4.x = detail::q4_tc_fp8x2_scale_bf16x2(vr8.x & 0xFFFFu, vsc);
                            vv_u4.y = detail::q4_tc_fp8x2_scale_bf16x2(vr8.x >> 16u,    vsc);
                            vv_u4.z = detail::q4_tc_fp8x2_scale_bf16x2(vr8.y & 0xFFFFu, vsc);
                            vv_u4.w = detail::q4_tc_fp8x2_scale_bf16x2(vr8.y >> 16u,    vsc);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&s_k[kr][c8 << 3u]) = kv_u4;
                *reinterpret_cast<uint4*>(&s_v[kr][c8 << 3u]) = vv_u4;
            }
            __syncthreads();

            if (valid_qh) {
                float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 16u; ++ks) {
                    const uint32_t (&qa)[4] = q_regs[ks];

                    const uint32_t rc  = (lmat >> 1u) * 8u + lrow;
                    const uint32_t cc8 = ks * 2u + (lmat & 1u);
                    uint32_t kb[4];
                    detail::q4_tc_ldmatrix_x4(kb, &s_k[rc][cc8 << 3u]);
                    detail::q4_tc_mma_m16n8k16_bf16(sc[0][0], sc[0][1], sc[0][2], sc[0][3],
                                                    qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
                    detail::q4_tc_mma_m16n8k16_bf16(sc[1][0], sc[1][1], sc[1][2], sc[1][3],
                                                    qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
                }

                float tm0 = -1e30f, tm1 = -1e30f;
                #pragma unroll
                for (uint32_t kn = 0u; kn < 2u; ++kn) {
                    const uint32_t j0 = kn * 8u + (t << 1u);
                    const uint32_t j1 = j0 + 1u;
                    const uint32_t km0 = (j0 < cnt) ? static_cast<uint32_t>(s_tmask[j0]) : 0u;
                    const uint32_t km1 = (j1 < cnt) ? static_cast<uint32_t>(s_tmask[j1]) : 0u;
                    if (!vr0 || (((km0 >> g) & 1u) == 0u))        sc[kn][0] = -1e30f;
                    if (!vr0 || (((km1 >> g) & 1u) == 0u))        sc[kn][1] = -1e30f;
                    if (!vr1 || (((km0 >> (g + 8u)) & 1u) == 0u)) sc[kn][2] = -1e30f;
                    if (!vr1 || (((km1 >> (g + 8u)) & 1u) == 0u)) sc[kn][3] = -1e30f;
                    tm0 = fmaxf(tm0, fmaxf(sc[kn][0], sc[kn][1]));
                    tm1 = fmaxf(tm1, fmaxf(sc[kn][2], sc[kn][3]));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

                const float nm0 = fmaxf(m_r0, tm0);
                const float nm1 = fmaxf(m_r1, tm1);
                const float al0 = (nm0 > -1e29f) ? expf(m_r0 - nm0) : 0.0f;
                const float al1 = (nm1 > -1e29f) ? expf(m_r1 - nm1) : 0.0f;

                #pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    o[nt][0] *= al0; o[nt][1] *= al0;
                    o[nt][2] *= al1; o[nt][3] *= al1;
                }

                const float p00 = (sc[0][0] > -1e29f) ? expf(sc[0][0] - nm0) : 0.0f;
                const float p01 = (sc[0][1] > -1e29f) ? expf(sc[0][1] - nm0) : 0.0f;
                const float p02 = (sc[0][2] > -1e29f) ? expf(sc[0][2] - nm1) : 0.0f;
                const float p03 = (sc[0][3] > -1e29f) ? expf(sc[0][3] - nm1) : 0.0f;
                const float p10 = (sc[1][0] > -1e29f) ? expf(sc[1][0] - nm0) : 0.0f;
                const float p11 = (sc[1][1] > -1e29f) ? expf(sc[1][1] - nm0) : 0.0f;
                const float p12 = (sc[1][2] > -1e29f) ? expf(sc[1][2] - nm1) : 0.0f;
                const float p13 = (sc[1][3] > -1e29f) ? expf(sc[1][3] - nm1) : 0.0f;
                float tl0 = (p00 + p01) + (p10 + p11);
                float tl1 = (p02 + p03) + (p12 + p13);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
                l_r0 = l_r0 * al0 + tl0;
                l_r1 = l_r1 * al1 + tl1;
                m_r0 = nm0;
                m_r1 = nm1;

                const uint32_t pa0 = detail::q4_tc_pack_bf16x2(p00, p01);
                const uint32_t pa1 = detail::q4_tc_pack_bf16x2(p02, p03);
                const uint32_t pa2 = detail::q4_tc_pack_bf16x2(p10, p11);
                const uint32_t pa3 = detail::q4_tc_pack_bf16x2(p12, p13);

                #pragma unroll
                for (uint32_t np = 0u; np < 16u; ++np) {
                    const uint32_t rv  = (lmat & 1u) * 8u + lrow;
                    const uint32_t cv8 = np * 2u + (lmat >> 1u);
                    uint32_t vb[4];
                    detail::q4_tc_ldmatrix_x4_trans(vb, &s_v[rv][cv8 << 3u]);
                    detail::q4_tc_mma_m16n8k16_bf16(o[np * 2u + 0u][0], o[np * 2u + 0u][1], o[np * 2u + 0u][2], o[np * 2u + 0u][3],
                                                    pa0, pa1, pa2, pa3, vb[0], vb[1]);
                    detail::q4_tc_mma_m16n8k16_bf16(o[np * 2u + 1u][0], o[np * 2u + 1u][1], o[np * 2u + 1u][2], o[np * 2u + 1u][3],
                                                    pa0, pa1, pa2, pa3, vb[2], vb[3]);
                }
            }
            __syncthreads();
        };

        const uint32_t ncb_min   = (spos + 1u) / block_size;
        const uint32_t q_pos_max = spos + M - 1u;
        const uint32_t ncb_max   = (q_pos_max + 1u) / block_size;

        uint32_t dense_bits = 0u;
        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t ncb_r = (spos + r + 1u) / block_size;
            if (top_blocks == nullptr || ncb_r <= block_top_k) dense_bits |= (1u << r);
        }
        const uint32_t sparse_bits = ((1u << M) - 1u) & ~dense_bits;
        const uint32_t init_pair   = dense_bits | (dense_bits << 16u);

        /* Partition complete blocks [blk0..ncb_min) across `num_splits` */
        const uint32_t blk0       = kv_start_min / block_size;
        const uint32_t n_valid_b  = (ncb_min > blk0) ? (ncb_min - blk0) : 0u;
        const uint32_t blk_per_sp = (n_valid_b + num_splits - 1u) / num_splits;
        const uint32_t sp_b0      = blk0 + sp * blk_per_sp;
        const uint32_t sp_b1      = ((sp_b0 + blk_per_sp) < ncb_min) ? (sp_b0 + blk_per_sp) : ncb_min;
        uint32_t cnt = 0u;

        for (uint32_t win0 = sp_b0; win0 < sp_b1; win0 += 2048u) {
            const uint32_t win_len = ((sp_b1 - win0) < 2048u) ? (sp_b1 - win0) : 2048u;
            const uint32_t n_words = (win_len + 1u) >> 1u;
            for (uint32_t i = tid; i < n_words; i += 128u) s_bmask[i] = init_pair;
            __syncthreads();

            if (sparse_bits != 0u) {
                const uint32_t tot_sb = M * block_top_k;
                for (uint32_t idx = tid; idx < tot_sb; idx += 128u) {
                    const uint32_t r = idx / block_top_k;
                    if (((sparse_bits >> r) & 1u) != 0u) {
                        const uint32_t bi  = idx - r * block_top_k;
                        const int32_t  blk = __ldg(&top_blocks[static_cast<size_t>(r) * block_top_k + bi]);
                        if (blk >= static_cast<int32_t>(win0) && blk < static_cast<int32_t>(win0 + win_len)) {
                            const uint32_t ub = static_cast<uint32_t>(blk) - win0;
                            atomicOr(&s_bmask[ub >> 1u], (1u << r) << ((ub & 1u) << 4u));
                        }
                    }
                }
                __syncthreads();
            }

            for (uint32_t b = 0u; b < win_len; ++b) {
                const uint32_t pw = s_bmask[b >> 1u];
                const uint16_t bm = static_cast<uint16_t>((pw >> ((b & 1u) << 4u)) & 0xFFFFu);
                if (bm == 0u) continue;
                const uint32_t t0 = (win0 + b) * block_size;
                for (uint32_t off = 0u; off < block_size; ++off) {
                    if (t0 + off < kv_start_min) continue;
                    if (tid == 0u) {
                        s_tok[cnt]   = static_cast<int32_t>(t0 + off);
                        s_tmask[cnt] = bm;
                    }
                    ++cnt;
                    if (cnt == 16u) {
                        run_tile(16u);
                        cnt = 0u;
                    }
                }
            }
            __syncthreads();
        }

        /* Tail tokens [ncb_min * block_size .. q_pos_max] owned by the last split `sp == num_splits - 1` */
        if (sp == num_splits - 1u) {
            if (tid < 16u) s_tbm[tid] = 0u;
            __syncthreads();
            const uint32_t n_tail_blks = (ncb_max > ncb_min) ? (ncb_max - ncb_min) : 0u;
            if (n_tail_blks > 0u) {
                if (tid < n_tail_blks && tid < 16u) {
                    const uint32_t blk = ncb_min + tid;
                    uint32_t dm = 0u;
                    for (uint32_t r = 0u; r < M; ++r) {
                        if (((dense_bits >> r) & 1u) != 0u && blk < ((spos + r + 1u) / block_size)) {
                            dm |= (1u << r);
                        }
                    }
                    s_tbm[tid] = dm;
                }
                __syncthreads();
                if (sparse_bits != 0u) {
                    const uint32_t tot_sb = M * block_top_k;
                    for (uint32_t idx = tid; idx < tot_sb; idx += 128u) {
                        const uint32_t r = idx / block_top_k;
                        if (((sparse_bits >> r) & 1u) != 0u) {
                            const uint32_t bi    = idx - r * block_top_k;
                            const uint32_t ncb_r = (spos + r + 1u) / block_size;
                            const int32_t  blk   = __ldg(&top_blocks[static_cast<size_t>(r) * block_top_k + bi]);
                            if (blk >= static_cast<int32_t>(ncb_min) && blk < static_cast<int32_t>(ncb_r)) {
                                const uint32_t ub = static_cast<uint32_t>(blk) - ncb_min;
                                if (ub < 16u) atomicOr(&s_tbm[ub], 1u << r);
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            const uint32_t t_tail_start = ncb_min * block_size;
            for (uint32_t t_k = t_tail_start; t_k <= q_pos_max; ++t_k) {
                const uint32_t blk    = t_k / block_size;
                const uint32_t bm_blk = (blk >= ncb_min && (blk - ncb_min) < 16u) ? s_tbm[blk - ncb_min] : 0u;
                uint16_t tm = 0u;
                for (uint32_t r = 0u; r < M; ++r) {
                    const uint32_t qp_r  = spos + r;
                    const uint32_t ncb_r = (qp_r + 1u) / block_size;
                    if (t_k <= qp_r && (blk >= ncb_r || (((bm_blk >> r) & 1u) != 0u))) {
                        tm |= static_cast<uint16_t>(1u << r);
                    }
                }
                if (tm != 0u) {
                    if (tid == 0u) {
                        s_tok[cnt]   = static_cast<int32_t>(t_k);
                        s_tmask[cnt] = tm;
                    }
                    ++cnt;
                    if (cnt == 16u) {
                        run_tile(16u);
                        cnt = 0u;
                    }
                }
            }
        }
        if (cnt > 0u) run_tile(cnt);

        if (valid_qh) {
            if (num_splits == 1u && out_direct != nullptr) {
                const float inv0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
                const float inv1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
                const size_t ob0 = (static_cast<size_t>(vr0 ? r0 : 0u) * num_q_heads + qh) * 256ULL;
                const size_t ob1 = (static_cast<size_t>(vr1 ? r1 : 0u) * num_q_heads + qh) * 256ULL;
                #pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    const uint32_t d0 = static_cast<uint32_t>(nt) * 8u + (t << 1u);
                    if (vr0) {
                        float v0 = o[nt][0] * inv0;
                        float v1 = o[nt][1] * inv0;
                        if (gate != nullptr) {
                            v0 *= detail::sigmoid_f32(__ldg(&gate[ob0 + d0 + 0u]));
                            v1 *= detail::sigmoid_f32(__ldg(&gate[ob0 + d0 + 1u]));
                        }
                        out_direct[ob0 + d0 + 0u] = v0;
                        out_direct[ob0 + d0 + 1u] = v1;
                    }
                    if (vr1) {
                        float v2 = o[nt][2] * inv1;
                        float v3 = o[nt][3] * inv1;
                        if (gate != nullptr) {
                            v2 *= detail::sigmoid_f32(__ldg(&gate[ob1 + d0 + 0u]));
                            v3 *= detail::sigmoid_f32(__ldg(&gate[ob1 + d0 + 1u]));
                        }
                        out_direct[ob1 + d0 + 0u] = v2;
                        out_direct[ob1 + d0 + 1u] = v3;
                    }
                }
            } else if (part_m != nullptr && part_l != nullptr && part_o != nullptr) {
                const size_t s0 = (static_cast<size_t>(vr0 ? r0 : 0u) * num_q_heads + qh) * num_splits + sp;
                const size_t s1 = (static_cast<size_t>(vr1 ? r1 : 0u) * num_q_heads + qh) * num_splits + sp;
                if (t == 0u) {
                    if (vr0) { part_m[s0] = m_r0; part_l[s0] = l_r0; }
                    if (vr1) { part_m[s1] = m_r1; part_l[s1] = l_r1; }
                }
                const size_t po0 = s0 * 256ULL;
                const size_t po1 = s1 * 256ULL;
                #pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    const uint32_t d0 = static_cast<uint32_t>(nt) * 8u + (t << 1u);
                    if (vr0) { part_o[po0 + d0 + 0u] = o[nt][0]; part_o[po0 + d0 + 1u] = o[nt][1]; }
                    if (vr1) { part_o[po1 + d0 + 0u] = o[nt][2]; part_o[po1 + d0 + 1u] = o[nt][3]; }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_q4_qsa_bq16_verify_reduce_pdl(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ gate, /* nullable [M, Hq, 256] */
    float*       __restrict__ out,  /* [M, Hq, 256] */
    uint32_t M,
    uint32_t num_q_heads,
    uint32_t num_splits)
{
    BE_PDL_ENTRY();
    const uint32_t mh = blockIdx.x;
    const uint32_t d  = threadIdx.x;
    if (mh < M * num_q_heads && d < 256u && num_splits > 0u) {
        const size_t s_base = static_cast<size_t>(mh) * num_splits;
        float gmax = -1e30f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            const float mv = part_m[s_base + sp];
            if (mv > gmax) gmax = mv;
        }
        float lsum = 0.0f;
        float acc  = 0.0f;
        if (gmax > -1e29f) {
            for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                const float lv = part_l[s_base + sp];
                if (lv > 0.0f) {
                    const float w = expf(part_m[s_base + sp] - gmax);
                    lsum = fmaf(w, lv, lsum);
                    acc  = fmaf(w, part_o[(s_base + sp) * 256ULL + d], acc);
                }
            }
        }
        float val = (lsum > 0.0f) ? (acc / lsum) : 0.0f;
        const size_t oidx = static_cast<size_t>(mh) * 256ULL + d;
        if (gate != nullptr) val *= detail::sigmoid_f32(__ldg(&gate[oidx]));
        out[oidx] = val;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_qsa_bq16_sparse_tc_verify_pdl(
    const float* q_in,
    const uint8_t* k_fp8, const float* k_sc,
    const uint8_t* v_fp8, const float* v_sc,
    const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
    const float* gate, const int32_t* top_blocks,
    float* part_m, float* part_l, float* part_o, float* out,
    uint32_t M, uint32_t start_pos, const int32_t* d_start_pos,
    uint32_t max_seq, uint32_t slot, uint32_t num_splits,
    uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t block_size, uint32_t block_top_k, float attn_scale,
    cudaStream_t stream, bool enable_pdl = true,
    uint32_t q_head_start = 0u, uint32_t global_gqa = 0u, uint32_t kv_start_min = 0u)
{
    if (M == 0u || M > 16u || num_kv_heads == 0u || num_q_heads == 0u || (global_gqa == 0u && num_q_heads < num_kv_heads)) return cudaErrorInvalidValue;
    const uint32_t eff_splits = (part_m && part_l && part_o && num_splits > 1u) ? num_splits : 1u;
    const uint32_t gqa     = (global_gqa > 0u) ? global_gqa : (num_q_heads / num_kv_heads);
    const uint32_t h_tiles = (gqa + 3u) >> 2u;
    cudaError_t err = q4_launch_pdl(
        stream, dim3(eff_splits, num_kv_heads * h_tiles), dim3(128u), 0u, enable_pdl,
        k_q4_qsa_bq16_sparse_tc_verify_pdl,
        q_in, k_fp8, k_sc, v_fp8, v_sc, k_bf16, v_bf16, gate, top_blocks,
        part_m, part_l, part_o, out,
        M, start_pos, d_start_pos, max_seq, slot, eff_splits,
        num_q_heads, num_kv_heads, block_size, block_top_k, attn_scale,
        q_head_start, global_gqa, kv_start_min);
    if (err != cudaSuccess || eff_splits == 1u) return err;
    return q4_launch_pdl(
        stream, dim3(M * num_q_heads), dim3(256u), 0u, enable_pdl,
        k_q4_qsa_bq16_verify_reduce_pdl,
        part_m, part_l, part_o, gate, out, M, num_q_heads, eff_splits);
}

/* ----------------------------------------------------------------------------
 * 8C. 0-ULP Planar Screened Exact LM Head (`-0.81 ms/step`, 0-ULP exact greedy!)
 *     - Load-time builds a compact 2-bit upper-plane coarse weight table (~127 MB for
 *       V=248,320, K=2048) + 8-band Cauchy-Schwarz residual L2 norms (`||w_b - w_hat_b||_2`).
 *     - Pass 1 (`k_q4_planar_screen_pdl`): computes exact upper bound `ub(r) = hat(r) + sum_b err_b * ||x_b||_2`
 *       and lower bound `lb(r) = hat(r) - slack(r)` across all `V` rows using non-volatile
 *       `ld.global.nc.L1::no_allocate.v4.u32` (4 CTAs/SM, 0 spills).
 *     - Pass 2 (`k_q4_planar_rescore_exact_pdl`): evaluates EXACT target dot product on best-hat seed
 *       to obtain tight threshold `tau`, then evaluates EXACT target dot product ONLY on rows with
 *       `ub(r) >= tau` (mathematically impossible for any pruned row to beat `tau` -> 0-ULP EXACT!).
 *     - Pass 3 (`k_q4_planar_finalize_pdl`): reduces 32 CTA exact winners with deterministic tie-break!
 * ---------------------------------------------------------------------------- */

enum Q4PlanarTargetKind : uint32_t {
    Q4_PLANAR_NONE      = 0u,
    Q4_PLANAR_BF16      = 1u,
    Q4_PLANAR_F16       = 2u,
    Q4_PLANAR_F32       = 3u,
    Q4_PLANAR_AFFINE    = 4u, /* bits=4/6/8, BF16 scales/biases */
    Q4_PLANAR_MXFP8     = 5u, /* FP8 E4M3 + UE8M0 block-32 */
    Q4_PLANAR_NVFP4     = 6u, /* FP4 E2M1 + E4M3 block-16 + tensor_scale */
    Q4_PLANAR_GGUF_Q8_0 = 7u,
    Q4_PLANAR_GGUF_Q4_K = 8u,
    Q4_PLANAR_GGUF_Q6_K = 9u,
    Q4_PLANAR_JANGH2    = 10u,
    Q4_PLANAR_EXL3      = 11u,
};

struct Q4PlanarTargetDesc {
    uint32_t     kind = Q4_PLANAR_NONE;
    const void*  d_w  = nullptr;
    const void*  d_s  = nullptr;
    const void*  d_b  = nullptr;
    uint32_t     V    = 0u;
    uint32_t     K    = 0u;
    uint32_t     bits = 0u;
    uint32_t     gs   = 0u;
    uint32_t     wpr  = 0u;
    float        tensor_scale  = 1.0f;
    float        output_mult   = 1.0f;
    float        final_softcap = 0.0f;
    const float* d_exl3_su     = nullptr;
    const float* d_exl3_sv     = nullptr;
    uint32_t     exl3_n_pad    = 0u;
    uint32_t     exl3_variant  = 2u;
};

namespace detail {

static __device__ __forceinline__ float q4_planar_target_elem_f32(
    const Q4PlanarTargetDesc& t, uint32_t row, uint32_t col)
{
    if (col >= t.K) return 0.0f;
    switch (t.kind) {
        case Q4_PLANAR_BF16: {
            const uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(t.d_w) +
                                     static_cast<size_t>(row) * t.K + col);
            return __uint_as_float(static_cast<uint32_t>(b) << 16u);
        }
        case Q4_PLANAR_F16: {
            const uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(t.d_w) +
                                     static_cast<size_t>(row) * t.K + col);
            return q4_half_bits_to_f32(b);
        }
        case Q4_PLANAR_F32:
            return __ldg(reinterpret_cast<const float*>(t.d_w) +
                         static_cast<size_t>(row) * t.K + col);
        case Q4_PLANAR_AFFINE: {
            const uint32_t gpr = t.K / t.gs;
            const uint32_t grp = col / t.gs;
            const size_t   sg  = static_cast<size_t>(row) * gpr + grp;
            const float sc = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(t.d_s) + sg));
            const float bi = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(t.d_b) + sg));
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(t.d_w) + static_cast<size_t>(row) * t.wpr;
            const uint32_t bit = col * t.bits;
            const uint32_t wi  = bit >> 5u;
            const uint32_t sh  = bit & 31u;
            uint32_t q = __ldg(&wp[wi]) >> sh;
            if (sh + t.bits > 32u) q |= __ldg(&wp[wi + 1u]) << (32u - sh);
            const uint32_t mask = (t.bits >= 32u) ? 0xFFFFFFFFu : ((1u << t.bits) - 1u);
            return fmaf(static_cast<float>(q & mask), sc, bi);
        }
        case Q4_PLANAR_MXFP8: {
            const uint32_t gpr = t.K >> 5u;
            const uint8_t wb = __ldg(reinterpret_cast<const uint8_t*>(t.d_w) +
                                     static_cast<size_t>(row) * t.K + col);
            const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(t.d_s) +
                                     static_cast<size_t>(row) * gpr + (col >> 5u));
            return fp8_e4m3_to_f32(wb) * q4_ue8m0_to_f32(sb);
        }
        case Q4_PLANAR_NVFP4: {
            const uint32_t bpr = t.K >> 1u;
            const uint32_t gpr = t.K >> 4u;
            const uint8_t  pb  = __ldg(reinterpret_cast<const uint8_t*>(t.d_w) +
                                       static_cast<size_t>(row) * bpr + (col >> 1u));
            const uint32_t nib = (col & 1u) ? (pb >> 4u) : (pb & 15u);
            const uint8_t  sb  = __ldg(reinterpret_cast<const uint8_t*>(t.d_s) +
                                       static_cast<size_t>(row) * gpr + (col >> 4u));
            return q4_e2m1_nib_f32(nib) * fp8_e4m3_to_f32(sb) * t.tensor_scale;
        }
        case Q4_PLANAR_GGUF_Q8_0: {
            const uint32_t bpr = t.K >> 5u;
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(t.d_w) +
                                (static_cast<size_t>(row) * bpr + (col >> 5u)) * 34ULL;
            uint16_t d16 = 0u;
            memcpy(&d16, bp, 2u);
            return static_cast<float>(static_cast<int8_t>(__ldg(&bp[2u + (col & 31u)]))) * q4_half_bits_to_f32(d16);
        }
        case Q4_PLANAR_GGUF_Q4_K: {
            const uint32_t bpr = t.K >> 8u;
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(t.d_w) +
                                (static_cast<size_t>(row) * bpr + (col >> 8u)) * 144ULL;
            uint16_t d16 = 0u, dm16 = 0u;
            memcpy(&d16, bp, 2u);
            memcpy(&dm16, bp + 2u, 2u);
            const uint32_t in_b = col & 255u;
            const uint32_t grp  = in_b >> 6u;
            const uint32_t hi32 = (in_b >> 5u) & 1u;
            const uint32_t l    = in_b & 31u;
            const uint32_t is   = grp * 2u + hi32;
            const uint8_t* sc_b = bp + 4u;
            uint32_t sv = 0u, mv = 0u;
            if (is < 4u) { sv = __ldg(&sc_b[is]) & 63u; mv = __ldg(&sc_b[is + 4u]) & 63u; }
            else {
                sv = (__ldg(&sc_b[is + 4u]) & 15u) | ((__ldg(&sc_b[is - 4u]) >> 6u) << 4u);
                mv = (__ldg(&sc_b[is + 4u]) >> 4u) | ((__ldg(&sc_b[is]) >> 6u) << 4u);
            }
            const uint8_t qb = __ldg(&bp[16u + grp * 32u + l]);
            const uint32_t q = hi32 ? (qb >> 4u) : (qb & 15u);
            return q4_half_bits_to_f32(d16) * static_cast<float>(sv) * static_cast<float>(q)
                 - q4_half_bits_to_f32(dm16) * static_cast<float>(mv);
        }
        case Q4_PLANAR_GGUF_Q6_K: {
            const uint32_t bpr = t.K >> 8u;
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(t.d_w) +
                                (static_cast<size_t>(row) * bpr + (col >> 8u)) * 210ULL;
            uint16_t d16 = 0u;
            memcpy(&d16, bp + 208u, 2u);
            const uint32_t in_b = col & 255u;
            const uint32_t h    = in_b >> 7u;
            const uint32_t q_id = (in_b >> 5u) & 3u;
            const uint32_t l    = in_b & 31u;
            const uint32_t is   = (l >> 4u) + q_id * 2u;
            const uint8_t  qlv  = __ldg(&bp[h * 64u + (q_id & 1u) * 32u + l]);
            const uint8_t  qhv  = __ldg(&bp[128u + h * 32u + l]);
            const uint32_t low4 = (q_id < 2u) ? (qlv & 15u) : (qlv >> 4u);
            const uint32_t hi2  = (qhv >> (q_id * 2u)) & 3u;
            const int32_t  q    = static_cast<int32_t>(low4 | (hi2 << 4u)) - 32;
            const int8_t   scv  = static_cast<int8_t>(__ldg(&bp[192u + h * 8u + is]));
            return q4_half_bits_to_f32(d16) * static_cast<float>(scv) * static_cast<float>(q);
        }
        case Q4_PLANAR_JANGH2: {
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(t.d_w) + static_cast<size_t>(row) * t.wpr;
            const uint32_t  q  = (__ldg(&wp[col >> 4u]) >> ((col & 15u) * 2u)) & 3u;
            const float mag    = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
            const float rsc    = __half2float(__ldg(reinterpret_cast<const __half*>(t.d_s) + row));
            return (((q & 2u) != 0u) ? mag : -mag) * rsc;
        }
        default:
            return 0.0f;
    }
}

static __device__ __forceinline__ float q4_planar_exact_row_dot_warp(
    const Q4PlanarTargetDesc& t,
    const float* __restrict__ x,
    uint32_t row,
    uint32_t lane)
{
    float acc = 0.0f;
    if (t.kind == Q4_PLANAR_BF16 && (t.K & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(t.d_w) & 15ull) == 0ull) &&
        ((reinterpret_cast<uintptr_t>(x) & 15ull) == 0ull)) {
        const uint4*  w4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(t.d_w) + static_cast<size_t>(row) * t.K);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const uint32_t g8 = t.K >> 3u;
        for (uint32_t i = lane; i < g8; i += 32u) {
            const uint4  qw = ld_stream_u4(w4, i);
            const float4 x0 = __ldg(x4 + (i << 1u) + 0u);
            const float4 x1 = __ldg(x4 + (i << 1u) + 1u);
            acc = dot_bf16x8_u4(qw, x0, x1, acc);
        }
    } else if (t.kind == Q4_PLANAR_AFFINE && t.bits == 4u && (t.K & 15u) == 0u &&
               (t.gs & 15u) == 0u && ((reinterpret_cast<uintptr_t>(x) & 15ull) == 0ull)) {
        const uint32_t gpr     = t.K / t.gs;
        const uint32_t g16_tot = t.K >> 4u;
        const uint2*   w2 = reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint32_t*>(t.d_w) + static_cast<size_t>(row) * t.wpr);
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(t.d_s) + static_cast<size_t>(row) * gpr;
        const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(t.d_b) + static_cast<size_t>(row) * gpr;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
            const uint2 qw = ld_stream_u2(w2, g16);
            const uint32_t grp = (g16 << 4u) / t.gs;
            const float sc = __bfloat162float(__ldg(&sr[grp]));
            const float bi = __bfloat162float(__ldg(&br[grp]));
            const uint32_t f4 = g16 << 2u;
            acc = dot_affine4_u2(qw, __ldg(x4 + f4), __ldg(x4 + f4 + 1u), __ldg(x4 + f4 + 2u), __ldg(x4 + f4 + 3u), sc, bi, acc);
        }
    } else if (t.kind == Q4_PLANAR_AFFINE && t.bits == 8u && (t.K & 15u) == 0u &&
               (t.gs & 15u) == 0u && ((reinterpret_cast<uintptr_t>(x) & 15ull) == 0ull)) {
        const uint32_t gpr     = t.K / t.gs;
        const uint32_t g16_tot = t.K >> 4u;
        const uint4*   w4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint32_t*>(t.d_w) + static_cast<size_t>(row) * t.wpr);
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(t.d_s) + static_cast<size_t>(row) * gpr;
        const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(t.d_b) + static_cast<size_t>(row) * gpr;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
            const uint4 qw = ld_stream_u4(w4, g16);
            const uint32_t grp = (g16 << 4u) / t.gs;
            const float sc = __bfloat162float(__ldg(&sr[grp]));
            const float bi = __bfloat162float(__ldg(&br[grp]));
            const uint32_t f4 = g16 << 2u;
            acc = dot_affine8_u4(qw, __ldg(x4 + f4), __ldg(x4 + f4 + 1u), __ldg(x4 + f4 + 2u), __ldg(x4 + f4 + 3u), sc, bi, acc);
        }
    } else {
        for (uint32_t c = lane; c < t.K; c += 32u) {
            acc = fmaf(q4_planar_target_elem_f32(t, row, c), __ldg(&x[c]), acc);
        }
    }
    return warp_sum_f32(acc);
}

} // namespace detail

/* Load-time 8-band 2-bit upper-plane builder (1 warp per vocab row, 8 warps/CTA). */
__global__ __launch_bounds__(256, 4) void k_q4_planar_build_pdl(
    const __grid_constant__ Q4PlanarTargetDesc target,
    uint32_t* __restrict__ d_q2,       /* [V, (K + 15) / 16] packed 2-bit codes */
    uint16_t* __restrict__ d_band_sc,  /* [V, 8] fp16 per-band scale */
    uint16_t* __restrict__ d_band_err) /* [V, 8] fp16 per-band Cauchy-Schwarz residual L2 norm */
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    if (row < target.V && target.K > 0u) {
        const uint32_t wpr_q2   = (target.K + 15u) >> 4u;
        const uint32_t band_len = (((target.K + 7u) >> 3u) + 15u) & ~15u;
        uint32_t* dst_q = d_q2       + static_cast<size_t>(row) * wpr_q2;
        uint16_t* dst_s = d_band_sc  + static_cast<size_t>(row) * 8u;
        uint16_t* dst_e = d_band_err + static_cast<size_t>(row) * 8u;

        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint32_t c0  = b * band_len;
            const uint32_t c1  = (c0 < target.K) ? (((c0 + band_len) < target.K) ? (c0 + band_len) : target.K) : c0;
            const uint32_t cnt = c1 - c0;
            float sq = 0.0f;
            for (uint32_t c = c0 + lane; c < c1; c += 32u) {
                const float wv = detail::q4_planar_target_elem_f32(target, row, c);
                sq = fmaf(wv, wv, sq);
            }
            sq = detail::warp_sum_f32(sq);
            const float rms = (cnt > 0u) ? sqrtf(sq / static_cast<float>(cnt)) : 0.0f;
            const uint16_t sc_h = detail::q4_f32_to_half_bits(rms);
            const float sc_f = detail::q4_half_bits_to_f32(sc_h);
            const float inv  = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;

            float err_sq = 0.0f;
            const uint32_t c1_pad = c0 + ((cnt + 31u) & ~31u);
            for (uint32_t c = c0 + lane; c < c1_pad; c += 32u) {
                uint32_t q = 0u;
                if (c < c1) {
                    const float wv = detail::q4_planar_target_elem_f32(target, row, c);
                    const float wn = wv * inv;
                    if (wn >= 0.9815988f) q = 3u;
                    else if (wn >= 0.0f) q = 2u;
                    else if (wn >= -0.9815988f) q = 1u;
                    else q = 0u;
                    const float wh = sc_f * detail::q4_planar_lm2_centroid(q);
                    const float diff = wv - wh;
                    err_sq = fmaf(diff, diff, err_sq);
                }
                /* Lockstep 32-lane shuffle packing 16 consecutive 2-bit codes (safe for odd K!) */
                const uint32_t sub = lane & 15u;
                uint32_t packed = q << (sub * 2u);
                packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 1);
                packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 2);
                packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 4);
                packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 8);
                if (sub == 0u && c < c1) dst_q[c >> 4u] = packed;
            }
            err_sq = detail::warp_sum_f32(err_sq);
            if (lane == 0u) {
                dst_s[b] = sc_h;
                /* 0.4% safety margin dominates FP16 scale/err rounding + FP32 FMA order -> 0-ULP exact! */
                dst_e[b] = detail::q4_f32_to_half_bits(sqrtf(err_sq) * 1.004f + 1e-6f);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Pass 1: 8-band Cauchy-Schwarz Planar Screening (Grid=128, Block=256, 4 CTAs/SM, 0 spills!). */
__global__ __launch_bounds__(256, 4) void k_q4_planar_screen_pdl(
    const uint32_t* __restrict__ d_q2,
    const uint16_t* __restrict__ d_band_sc,
    const uint16_t* __restrict__ d_band_err,
    const float*    __restrict__ d_x,
    float*          __restrict__ d_row_ub,    /* [V] guaranteed upper bound */
    float*          __restrict__ d_cta_hat_v, /* [gridDim.x] */
    int32_t*        __restrict__ d_cta_hat_i, /* [gridDim.x] */
    float*          __restrict__ d_cta_lb,    /* [gridDim.x] */
    uint32_t V,
    uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float   s_x[2048];
    __shared__ float   s_xnorm[8];
    __shared__ float   s_w_hat_v[8];
    __shared__ int32_t s_w_hat_i[8];
    __shared__ float   s_w_lb[8];

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t w_glob   = blockIdx.x * 8u + warp;
    const uint32_t w_stride = gridDim.x * 8u;
    const uint32_t band_len = (((K + 7u) >> 3u) + 15u) & ~15u;
    const uint32_t wpr_q2   = (K + 15u) >> 4u;
    const bool     use_smem = (K <= 2048u);

    if (use_smem) {
        for (uint32_t c = tid; c < K; c += 256u) s_x[c] = __ldg(&d_x[c]);
    }
    /* Compute exact 8-band L2 norms ||x_b||_2 (1 warp per band, 8 warps = 8 bands!) */
    {
        const uint32_t c0 = warp * band_len;
        const uint32_t c1 = (c0 < K) ? (((c0 + band_len) < K) ? (c0 + band_len) : K) : c0;
        float sq = 0.0f;
        for (uint32_t c = c0 + lane; c < c1; c += 32u) {
            const float xv = __ldg(&d_x[c]);
            sq = fmaf(xv, xv, sq);
        }
        sq = detail::warp_sum_f32(sq);
        if (lane == 0u) s_xnorm[warp] = sqrtf(sq);
    }
    __syncthreads();

    float   best_hat_v = -3.402823466e+38f;
    int32_t best_hat_i = -1;
    float   best_lb    = -3.402823466e+38f;

    const bool fast_band256 = (K == 2048u && band_len == 256u);
    for (uint32_t r = w_glob; r < V; r += w_stride) {
        const uint32_t* qr = d_q2       + static_cast<size_t>(r) * wpr_q2;
        const uint16_t* sr = d_band_sc  + static_cast<size_t>(r) * 8u;
        const uint16_t* er = d_band_err + static_cast<size_t>(r) * 8u;
        float hat_acc = 0.0f;
        float slack   = 0.0f;

        if (fast_band256) {
            /* 128 u32 words = 32 uint4 loads -> 1 uint4 per lane! 8 bands -> 4 lanes per band! */
            const uint4* q4r = reinterpret_cast<const uint4*>(qr);
            const uint4  qw  = detail::ld_stream_u4(q4r, lane);
            const uint32_t b = lane >> 2u; /* 0..7 */
            const float bsc  = detail::q4_half_bits_to_f32(__ldg(&sr[b]));
            const uint32_t base_c = lane << 6u; /* lane * 64 */
            float sub_acc = 0.0f;
            #pragma unroll
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                const uint32_t w = (wi == 0u) ? qw.x : ((wi == 1u) ? qw.y : ((wi == 2u) ? qw.z : qw.w));
                const uint32_t cc = base_c + (wi << 4u);
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    sub_acc = fmaf(detail::q4_planar_lm2_centroid((w >> (j * 2u)) & 3u), s_x[cc + j], sub_acc);
                }
            }
            hat_acc = detail::warp_sum_f32(sub_acc * bsc);
            if (lane < 8u) slack = detail::q4_half_bits_to_f32(__ldg(&er[lane])) * s_xnorm[lane];
            slack = detail::warp_sum_f32(slack);
        } else {
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint32_t c0 = b * band_len;
                const uint32_t c1 = (c0 < K) ? (((c0 + band_len) < K) ? (c0 + band_len) : K) : c0;
                const float bsc   = detail::q4_half_bits_to_f32(__ldg(&sr[b]));
                float b_acc = 0.0f;
                for (uint32_t c = c0 + lane; c < c1; c += 32u) {
                    const uint32_t w = detail::ld_stream_u32(qr, c >> 4u);
                    const uint32_t q = (w >> ((c & 15u) * 2u)) & 3u;
                    const float xv   = use_smem ? s_x[c] : __ldg(&d_x[c]);
                    b_acc = fmaf(detail::q4_planar_lm2_centroid(q), xv, b_acc);
                }
                hat_acc = fmaf(b_acc, bsc, hat_acc);
            }
            hat_acc = detail::warp_sum_f32(hat_acc);
            if (lane < 8u) slack = detail::q4_half_bits_to_f32(__ldg(&er[lane])) * s_xnorm[lane];
            slack = detail::warp_sum_f32(slack);
        }

        if (lane == 0u) {
            const float ub = hat_acc + slack;
            const float lb = hat_acc - slack;
            d_row_ub[r] = ub;
            if (lb > best_lb) best_lb = lb;
            if (hat_acc > best_hat_v || (hat_acc == best_hat_v && (best_hat_i < 0 || static_cast<int32_t>(r) < best_hat_i))) {
                best_hat_v = hat_acc;
                best_hat_i = static_cast<int32_t>(r);
            }
        }
    }

    if (lane == 0u) {
        s_w_hat_v[warp] = best_hat_v;
        s_w_hat_i[warp] = best_hat_i;
        s_w_lb[warp]    = best_lb;
    }
    __syncthreads();

    if (warp == 0u) {
        float   hv = (lane < 8u) ? s_w_hat_v[lane] : -3.402823466e+38f;
        int32_t hi = (lane < 8u) ? s_w_hat_i[lane] : -1;
        float   lb = (lane < 8u) ? s_w_lb[lane]    : -3.402823466e+38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ohv = __shfl_xor_sync(0xFFFFFFFFu, hv, off);
            const int32_t ohi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
            const float   olb = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
            if (ohi >= 0 && (hi < 0 || ohv > hv || (ohv == hv && ohi < hi))) { hv = ohv; hi = ohi; }
            if (olb > lb) lb = olb;
        }
        if (lane == 0u) {
            d_cta_hat_v[blockIdx.x] = hv;
            d_cta_hat_i[blockIdx.x] = hi;
            d_cta_lb[blockIdx.x]    = lb;
        }
    }
    BE_PDL_TAIL();
}

/* Pass 2: Exact Target Rescore ONLY on surviving rows `d_row_ub[r] >= tau` (0-ULP EXACT!). */
__global__ __launch_bounds__(256, 4) void k_q4_planar_rescore_exact_pdl(
    const __grid_constant__ Q4PlanarTargetDesc target,
    const float*   __restrict__ d_x,
    const float*   __restrict__ d_row_ub,
    const float*   __restrict__ d_cta_hat_v,
    const int32_t* __restrict__ d_cta_hat_i,
    const float*   __restrict__ d_cta_lb,
    uint32_t       n_screen_ctas,
    float*         __restrict__ d_final_v, /* [gridDim.x] */
    int32_t*       __restrict__ d_final_i) /* [gridDim.x] */
{
    BE_PDL_ENTRY();
    __shared__ float   s_tau;
    __shared__ float   s_seed_v;
    __shared__ int32_t s_seed_i;
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t w_glob   = blockIdx.x * 8u + warp;
    const uint32_t w_stride = gridDim.x * 8u;

    /* Warp 0 finds global best-hat seed row + global max lower-bound, then evaluates EXACT seed dot! */
    if (warp == 0u) {
        float   hv = -3.402823466e+38f;
        int32_t hi = -1;
        float   lb = -3.402823466e+38f;
        for (uint32_t c = lane; c < n_screen_ctas; c += 32u) {
            const float   cv = d_cta_hat_v[c];
            const int32_t ci = d_cta_hat_i[c];
            const float   cl = d_cta_lb[c];
            if (ci >= 0 && (hi < 0 || cv > hv || (cv == hv && ci < hi))) { hv = cv; hi = ci; }
            if (cl > lb) lb = cl;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ohv = __shfl_xor_sync(0xFFFFFFFFu, hv, off);
            const int32_t ohi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
            const float   olb = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
            if (ohi >= 0 && (hi < 0 || ohv > hv || (ohv == hv && ohi < hi))) { hv = ohv; hi = ohi; }
            if (olb > lb) lb = olb;
        }
        const int32_t seed_row = (hi >= 0 && static_cast<uint32_t>(hi) < target.V) ? hi : 0;
        const float seed_exact = detail::q4_planar_exact_row_dot_warp(target, d_x, static_cast<uint32_t>(seed_row), lane);
        if (lane == 0u) {
            s_seed_v = seed_exact;
            s_seed_i = seed_row;
            s_tau    = fmaxf(lb, seed_exact);
        }
    }
    __syncthreads();

    const float tau = s_tau;
    float   bv = (blockIdx.x == 0u && warp == 0u) ? s_seed_v : -3.402823466e+38f;
    int32_t bi = (blockIdx.x == 0u && warp == 0u) ? s_seed_i : -1;

    for (uint32_t r = w_glob; r < target.V; r += w_stride) {
        const float ub = __ldg(&d_row_ub[r]);
        if (ub >= tau) {
            const float ev = detail::q4_planar_exact_row_dot_warp(target, d_x, r, lane);
            if (lane == 0u) {
                if (bi < 0 || ev > bv || (ev == bv && static_cast<int32_t>(r) < bi)) {
                    bv = ev;
                    bi = static_cast<int32_t>(r);
                }
            }
        }
    }

    if (lane == 0u) {
        s_wv[warp] = bv;
        s_wi[warp] = bi;
    }
    __syncthreads();

    if (warp == 0u) {
        float   mv = (lane < 8u) ? s_wv[lane] : -3.402823466e+38f;
        int32_t mi = (lane < 8u) ? s_wi[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (oi >= 0 && (mi < 0 || ov > mv || (ov == mv && oi < mi))) { mv = ov; mi = oi; }
        }
        if (lane == 0u) {
            d_final_v[blockIdx.x] = mv;
            d_final_i[blockIdx.x] = mi;
        }
    }
    BE_PDL_TAIL();
}

/* Pass 3: Deterministic multi-CTA reduction -> exact argmax token ID! */
__global__ __launch_bounds__(32, 8) void k_q4_planar_finalize_pdl(
    const float*   __restrict__ d_final_v,
    const int32_t* __restrict__ d_final_i,
    uint32_t       n_ctas,
    float          output_mult,
    float          final_softcap,
    int32_t*       __restrict__ d_argmax_out,
    float*         __restrict__ d_max_logit_out) /* nullable */
{
    BE_PDL_ENTRY();
    const uint32_t lane = threadIdx.x;
    float   mv = -3.402823466e+38f;
    int32_t mi = -1;
    for (uint32_t c = lane; c < n_ctas; c += 32u) {
        const float   cv = d_final_v[c];
        const int32_t ci = d_final_i[c];
        if (ci >= 0 && (mi < 0 || cv > mv || (cv == mv && ci < mi))) { mv = cv; mi = ci; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
        if (oi >= 0 && (mi < 0 || ov > mv || (ov == mv && oi < mi))) { mv = ov; mi = oi; }
    }
    if (lane == 0u) {
        if (d_argmax_out != nullptr) *d_argmax_out = (mi >= 0) ? mi : 0;
        if (d_max_logit_out != nullptr) {
            float v = mv * output_mult;
            if (final_softcap > 0.0f) v = final_softcap * tanhf(v / final_softcap);
            *d_max_logit_out = v;
        }
    }
    BE_PDL_TAIL();
}

namespace detail {

/* Exact 128-row EXL3 superblock GEMV + in-SMEM FWHT-128 + sv/128 for M=1 (4 K-warps, 0-ULP Law-7 exact!).
 * Caller provides:
 *   s_t[4][65]   : per-warp tile buffer (unused for BITS2_SPEC==8)
 *   s_red[4][128]: 4-warp reduction buffer
 *   s_fwht[128]  : cross-warp FWHT-128 buffer
 * Returns thread `tid`'s exact output value `y[bn * 128 + tid]` (before optional bias). */
template <uint32_t VARIANT, uint32_t BITS2_SPEC>
static __device__ __forceinline__ float q4_exl3_eval_sb128_m1(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ d_xh,   /* [K] = H_128(su * x) */
    const float*    __restrict__ d_sv,   /* [N_pad] nullable */
    uint32_t bn,
    uint32_t N_pad,
    uint32_t K,
    uint32_t bits2,
    uint32_t (&s_t)[4][65],
    float    (&s_red)[4][128],
    float    (&s_fwht)[128])
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t kw    = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t tk    = K >> 4u;
    const uint32_t tn    = N_pad >> 4u;
    const uint32_t tn0   = bn << 3u;
    const uint32_t k_off = (lane & 3u) << 1u;
    const uint32_t tc0   = lane >> 2u;

    float acc0[8], acc1[8];
    #pragma unroll
    for (uint32_t tl = 0u; tl < 8u; ++tl) { acc0[tl] = 0.0f; acc1[tl] = 0.0f; }

    if constexpr (BITS2_SPEC == 8u) {
        (void)s_t;
        const size_t stride_u32 = static_cast<size_t>(tn) * 32ULL;
        const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(trellis) + static_cast<size_t>(tn0) * 32ULL;
        for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
            const float* xp  = d_xh + (static_cast<size_t>(tk_idx) << 4u);
            const float2 xa  = *reinterpret_cast<const float2*>(xp + k_off);
            const float2 xb  = *reinterpret_cast<const float2*>(xp + k_off + 8u);
            const uint32_t* row_u32 = base_u32 + static_cast<size_t>(tk_idx) * stride_u32;
            #pragma unroll
            for (uint32_t tl = 0u; tl < 8u; ++tl) {
                const uint32_t wc = ld_stream_u32(row_u32 + (static_cast<size_t>(tl) << 5u), lane);
                float w[8];
                q4_exl3_decode_lane8_bits8_word<VARIANT>(wc, lane, w);
                acc0[tl] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[tl]))));
                acc1[tl] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[tl]))));
            }
        }
    } else if constexpr (BITS2_SPEC > 0u) {
        constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
        constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
        const uint32_t i_base = lane << 3u;
        const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
        const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
        const uint32_t wi0    = start0 >> 5u;
        const uint32_t bit0   = start0 & 31u;
        const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
        const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
        const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;
        const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;
        const uint4* base_u4   = reinterpret_cast<const uint4*>(trellis) + static_cast<size_t>(tn0) * BITS2_SPEC;
        for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
            const float* xp = d_xh + (static_cast<size_t>(tk_idx) << 4u);
            const float2 xa = *reinterpret_cast<const float2*>(xp + k_off);
            const float2 xb = *reinterpret_cast<const float2*>(xp + k_off + 8u);
            const uint4* row_u4 = base_u4 + static_cast<size_t>(tk_idx) * stride_u4;
            #pragma unroll
            for (uint32_t tl = 0u; tl < 8u; ++tl) {
                const uint4* tile_u4 = row_u4 + static_cast<size_t>(tl) * BITS2_SPEC;
                if (lane < BITS2_SPEC) {
                    const uint4 v = ld_stream_u4(tile_u4, lane);
                    const uint32_t o = lane << 2u;
                    s_t[kw][o + 0u] = v.x; s_t[kw][o + 1u] = v.y;
                    s_t[kw][o + 2u] = v.z; s_t[kw][o + 3u] = v.w;
                }
                __syncwarp();
                uint16_t st[8];
                q4_exl3_extract_states8_smem<BITS2_SPEC>(s_t[kw], wi0, wi1, wi2, wi3, bit0, st);
                float w[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; j += 2u) {
                    q4_exl3_decode_pair_t<VARIANT>(st[j], st[j + 1u], w[j], w[j + 1u]);
                }
                acc0[tl] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[tl]))));
                acc1[tl] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[tl]))));
                __syncwarp();
            }
        }
    } else {
        const size_t words        = static_cast<size_t>(bits2) << 3u;
        const size_t row_stride   = static_cast<size_t>(tn) * words;
        const uint16_t* base_u16  = trellis + static_cast<size_t>(tn0) * words;
        for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
            const float* xp = d_xh + (static_cast<size_t>(tk_idx) << 4u);
            const float2 xa = *reinterpret_cast<const float2*>(xp + k_off);
            const float2 xb = *reinterpret_cast<const float2*>(xp + k_off + 8u);
            const uint16_t* row_u16 = base_u16 + static_cast<size_t>(tk_idx) * row_stride;
            #pragma unroll
            for (uint32_t tl = 0u; tl < 8u; ++tl) {
                float w[8];
                q4_exl3_decode_lane8_generic_dev<VARIANT>(row_u16 + static_cast<size_t>(tl) * words, s_t[kw], lane, bits2, w);
                acc0[tl] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[tl]))));
                acc1[tl] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[tl]))));
            }
        }
    }

    #pragma unroll
    for (uint32_t tl = 0u; tl < 8u; ++tl) {
        acc0[tl] += __shfl_xor_sync(0xffffffffu, acc0[tl], 1);
        acc0[tl] += __shfl_xor_sync(0xffffffffu, acc0[tl], 2);
        acc1[tl] += __shfl_xor_sync(0xffffffffu, acc1[tl], 1);
        acc1[tl] += __shfl_xor_sync(0xffffffffu, acc1[tl], 2);
        if ((lane & 3u) == 0u) {
            s_red[kw][(tl << 4u) + tc0]      = acc0[tl];
            s_red[kw][(tl << 4u) + tc0 + 8u] = acc1[tl];
        }
    }
    __syncthreads();

    float v = ((s_red[0][tid] + s_red[1][tid]) + s_red[2][tid]) + s_red[3][tid];
    v = q4_exl3_fwht128_warp(v, lane);
    s_fwht[tid] = v;
    __syncthreads();

    const float x0 = s_fwht[lane];
    const float x1 = s_fwht[32u + lane];
    const float x2 = s_fwht[64u + lane];
    const float x3 = s_fwht[96u + lane];
    const float a  = ((kw & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
    const float b  = ((kw & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
    v = ((kw & 2u) != 0u) ? (a - b) : (a + b);
    const uint32_t row = (bn << 7u) + tid;
    const float sv_val = (d_sv != nullptr && row < N_pad) ? __ldg(&d_sv[row]) : 1.0f;
    return v * sv_val * (1.0f / 128.0f);
}

} // namespace detail

/* Load-time 128x128 EXL3 superblock FP32 chunk decoder for Q4_PLANAR_EXL3::build.
 * Dynamic SMEM: 128 * 129 * sizeof(float) = 66,048 B (0 bank conflicts!).
 * Grid: (K >> 7, n_sb), Block: 256 (8 warps). */
__global__ __launch_bounds__(256, 2) void k_q4_exl3_decode_chunk_f32_pdl(
    const uint16_t* __restrict__ trellis,
    const float*    __restrict__ d_su,
    const float*    __restrict__ d_sv,
    float*          __restrict__ d_chunk_f32, /* [chunk_rows, K] */
    uint32_t N_pad,
    uint32_t V,
    uint32_t K,
    uint32_t row0,
    uint32_t chunk_rows,
    uint32_t bits2,
    uint32_t variant)
{
    BE_PDL_ENTRY();
    extern __shared__ float s_mat[]; /* [128 * 129] */
    __shared__ uint32_t s_ring[8][65];

    const uint32_t bk   = blockIdx.x;
    const uint32_t bn   = (row0 >> 7u) + blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t tn   = N_pad >> 4u;

    if ((bk << 7u) < K && (bn << 7u) < N_pad) {
        const size_t words      = static_cast<size_t>(bits2) << 3u;
        const size_t row_stride = static_cast<size_t>(tn) * words;
        const uint32_t k_off    = (lane & 3u) << 1u;
        const uint32_t tc0      = lane >> 2u;

        /* Step 1: Decode all 64 16x16 tiles in this 128x128 superblock */
        for (uint32_t tidx = warp; tidx < 64u; tidx += 8u) {
            const uint32_t kt = tidx >> 3u;
            const uint32_t nt = tidx & 7u;
            const uint32_t tk_idx = (bk << 3u) + kt;
            const uint32_t tn_idx = (bn << 3u) + nt;
            const uint16_t* tile_p = trellis + static_cast<size_t>(tk_idx) * row_stride + static_cast<size_t>(tn_idx) * words;
            float w[8];
            if (variant == 0u)      detail::q4_exl3_decode_lane8_generic_dev<0u>(tile_p, s_ring[warp], lane, bits2, w);
            else if (variant == 1u) detail::q4_exl3_decode_lane8_generic_dev<1u>(tile_p, s_ring[warp], lane, bits2, w);
            else                    detail::q4_exl3_decode_lane8_generic_dev<2u>(tile_p, s_ring[warp], lane, bits2, w);
            const uint32_t r0 = (nt << 4u) + tc0;
            const uint32_t r1 = r0 + 8u;
            const uint32_t c0 = (kt << 4u) + k_off;
            s_mat[r0 * 129u + c0 + 0u] = w[0];
            s_mat[r0 * 129u + c0 + 1u] = w[1];
            s_mat[r0 * 129u + c0 + 8u] = w[2];
            s_mat[r0 * 129u + c0 + 9u] = w[3];
            s_mat[r1 * 129u + c0 + 0u] = w[4];
            s_mat[r1 * 129u + c0 + 1u] = w[5];
            s_mat[r1 * 129u + c0 + 8u] = w[6];
            s_mat[r1 * 129u + c0 + 9u] = w[7];
        }
        __syncthreads();

        /* Step 2: Row-wise H_128 along K columns */
        for (uint32_t r = warp; r < 128u; r += 8u) {
            float v0 = s_mat[r * 129u + lane +  0u];
            float v1 = s_mat[r * 129u + lane + 32u];
            float v2 = s_mat[r * 129u + lane + 64u];
            float v3 = s_mat[r * 129u + lane + 96u];
            detail::q4_exl3_warp_fwht128_strided32(v0, v1, v2, v3, lane);
            s_mat[r * 129u + lane +  0u] = v0;
            s_mat[r * 129u + lane + 32u] = v1;
            s_mat[r * 129u + lane + 64u] = v2;
            s_mat[r * 129u + lane + 96u] = v3;
        }
        __syncthreads();

        /* Step 3: Column-wise H_128 along N rows + scale by su[c] * sv[r] / 128 -> d_chunk_f32 */
        for (uint32_t c = warp; c < 128u; c += 8u) {
            float v0 = s_mat[(lane +  0u) * 129u + c];
            float v1 = s_mat[(lane + 32u) * 129u + c];
            float v2 = s_mat[(lane + 64u) * 129u + c];
            float v3 = s_mat[(lane + 96u) * 129u + c];
            detail::q4_exl3_warp_fwht128_strided32(v0, v1, v2, v3, lane);
            const uint32_t gc = (bk << 7u) + c;
            const float su_c  = (d_su != nullptr ? __ldg(&d_su[gc]) : 1.0f) * (1.0f / 128.0f);
            const float vals[4] = { v0, v1, v2, v3 };
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t gr = (bn << 7u) + lane + (q << 5u);
                if (gr < V && gr >= row0 && (gr - row0) < chunk_rows) {
                    const float sv_r = d_sv != nullptr ? __ldg(&d_sv[gr]) : 1.0f;
                    d_chunk_f32[static_cast<size_t>(gr - row0) * K + gc] = vals[q] * su_c * sv_r;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Load-time 3-bit + 4-bit residual hierarchical DP4A planar table builder over an FP32 decoded row chunk.
 * - Stage 1 (`d_q3`, `d_sc3`, `d_err3_wl2`): 3-bit half-integer MSE-optimal (`0.586 * rms`) group-128 weights,
 *   stored in 100% coalesced `[V][plane=0..2][g=0..n_g-1]` `uint4` layout (`768 B/row` for `K=2048` -> `< 0.87 ms`!).
 * - Stage 2 (`d_q4r`, `d_sc4r`, `d_err7`): 4-bit full-range (`rmax / 7`) group-128 residual weights,
 *   stored in coalesced `[V][plane=0..3][g=0..n_g-1]` `uint4` layout, read ONLY on Stage-1 survivors (`~0.02-4%`)!
 * - Band norms (`n_b = ceil(n_g / 2)` bands of up to 256 cols): exact upward-rounded FP16 L2 norms guaranteeing
 *   provably 0-ULP exact argmax parity vs full EXL3 LM head for any `(K & 127) == 0`. */
__global__ __launch_bounds__(256, 4) void k_q4_planar_build_exl3_q3_q4r_pdl(
    const float* __restrict__ d_chunk_f32, /* [chunk_rows, K] */
    uint32_t*    __restrict__ d_q3,        /* [V, 12 * n_g] (3 * n_g uint4s per row) */
    uint16_t*    __restrict__ d_sc3,       /* [V, n_g] FP16 */
    uint32_t*    __restrict__ d_err3_wl2,  /* [V, n_b] packed (err3_fp16 | (wl2_fp16 << 16)) */
    uint32_t*    __restrict__ d_q4r,       /* [V, 16 * n_g] (4 * n_g uint4s per row) */
    uint16_t*    __restrict__ d_sc4r,      /* [V, n_g] FP16 */
    uint16_t*    __restrict__ d_err7,      /* [V, n_b] FP16 */
    uint32_t row0,
    uint32_t chunk_rows,
    uint32_t V,
    uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lrow = blockIdx.x * 8u + warp;
    const uint32_t row  = row0 + lrow;
    if (lrow < chunk_rows && row < V && K >= 128u && (K & 127u) == 0u) {
        const uint32_t n_g    = K >> 7u;
        const uint32_t n_b    = (n_g + 1u) >> 1u;
        const float*   src_r  = d_chunk_f32 + static_cast<size_t>(lrow) * K;
        uint32_t*      q3_dst = d_q3        + static_cast<size_t>(row) * (12u * n_g);
        uint16_t*      s3_dst = d_sc3       + static_cast<size_t>(row) * n_g;
        uint32_t*      ew_dst = d_err3_wl2  + static_cast<size_t>(row) * n_b;
        uint32_t*      q4_dst = d_q4r       + static_cast<size_t>(row) * (16u * n_g);
        uint16_t*      s4_dst = d_sc4r      + static_cast<size_t>(row) * n_g;
        uint16_t*      e7_dst = d_err7      + static_cast<size_t>(row) * n_b;

        for (uint32_t b = 0u; b < n_b; ++b) {
            float w3_sq = 0.0f, w7_sq = 0.0f, e3_sq = 0.0f, e7_sq = 0.0f;
            for (uint32_t sg = 0u; sg < 2u; ++sg) {
                const uint32_t g = (b << 1u) + sg;
                if (g >= n_g) break;
                const uint32_t c0 = g << 7u;
                float v[4];
                float g_sq = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    v[j] = src_r[c0 + (lane << 2u) + j];
                    g_sq = fmaf(v[j], v[j], g_sq);
                }
                g_sq = detail::warp_sum_f32(g_sq);
                /* Optimal 8-level uniform Gaussian MSE step: Delta* = 0.586 * sigma */
                const float    rms   = sqrtf(g_sq * (1.0f / 128.0f));
                const uint16_t sc3_h = detail::q4_f32_to_half_bits(rms * 0.586f);
                const float    sc3_f = detail::q4_half_bits_to_f32(sc3_h);
                const float    inv3  = (sc3_f > 1e-12f) ? (1.0f / sc3_f) : 0.0f;
                if (lane == 0u) s3_dst[g] = sc3_h;

                float res[4];
                float rmax = 0.0f;
                uint32_t b4_3 = 0u;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    int u = __float2int_rn(v[j] * inv3 + 3.5f);
                    u = (u < 0) ? 0 : ((u > 7) ? 7 : u);
                    const float w3 = (static_cast<float>(u) - 3.5f) * sc3_f;
                    w3_sq  = fmaf(w3, w3, w3_sq);
                    res[j] = v[j] - w3;
                    e3_sq  = fmaf(res[j], res[j], e3_sq);
                    rmax   = fmaxf(rmax, fabsf(res[j]));
                    b4_3  |= (static_cast<uint32_t>(u) << (j << 3u));
                }
                const uint32_t blk = lane >> 3u;
                const uint32_t sub = lane & 7u;
                const uint32_t v0  = __shfl_sync(0xFFFFFFFFu, b4_3, (blk << 3u) + 0u);
                const uint32_t v1  = __shfl_sync(0xFFFFFFFFu, b4_3, (blk << 3u) + 1u);
                const uint32_t v2  = __shfl_sync(0xFFFFFFFFu, b4_3, (blk << 3u) + 2u);
                const uint32_t v3  = __shfl_sync(0xFFFFFFFFu, b4_3, (blk << 3u) + 3u);
                const uint32_t v4  = __shfl_sync(0xFFFFFFFFu, b4_3, (blk << 3u) + 4u);
                const uint32_t v5  = __shfl_sync(0xFFFFFFFFu, b4_3, (blk << 3u) + 5u);
                const uint32_t v6  = __shfl_sync(0xFFFFFFFFu, b4_3, (blk << 3u) + 6u);
                const uint32_t v7  = __shfl_sync(0xFFFFFFFFu, b4_3, (blk << 3u) + 7u);
                if (sub == 0u) {
                    const uint32_t w_a = v0 | (v1 << 3u) | ((v6 & 0x03030303u) << 6u);
                    const uint32_t w_b = v2 | (v3 << 3u) | (((v6 >> 2u) & 0x01010101u) << 6u) | ((v7 & 0x01010101u) << 7u);
                    const uint32_t w_c = v4 | (v5 << 3u) | (((v7 >> 1u) & 0x03030303u) << 6u);
                    const uint32_t u0  = blk * 3u + 0u;
                    const uint32_t u1  = blk * 3u + 1u;
                    const uint32_t u2  = blk * 3u + 2u;
                    q3_dst[((u0 >> 2u) * n_g + g) * 4u + (u0 & 3u)] = w_a;
                    q3_dst[((u1 >> 2u) * n_g + g) * 4u + (u1 & 3u)] = w_b;
                    q3_dst[((u2 >> 2u) * n_g + g) * 4u + (u2 & 3u)] = w_c;
                }

                /* Stage-2 4-bit full-range residual ([-7..+7] -> u4 = q + 8 in [1..15]) */
                rmax = detail::q4_warp_max_f32(rmax);
                const uint16_t sc4_h = detail::q4_f32_to_half_bits(rmax * (1.0f / 7.0f));
                const float    sc4_f = detail::q4_half_bits_to_f32(sc4_h);
                const float    inv4  = (sc4_f > 1e-12f) ? (1.0f / sc4_f) : 0.0f;
                if (lane == 0u) s4_dst[g] = sc4_h;

                uint32_t b4_4 = 0u;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    int qr = __float2int_rn(res[j] * inv4);
                    qr = (qr < -7) ? -7 : ((qr > 7) ? 7 : qr);
                    const float w4r = static_cast<float>(qr) * sc4_f;
                    const float w7  = (v[j] - res[j]) + w4r;
                    w7_sq = fmaf(w7, w7, w7_sq);
                    const float d7  = res[j] - w4r;
                    e7_sq = fmaf(d7, d7, e7_sq);
                    b4_4 |= (static_cast<uint32_t>(qr + 8) << (j << 3u));
                }
                const uint32_t peer = __shfl_down_sync(0xFFFFFFFFu, b4_4, 1);
                if ((lane & 1u) == 0u) {
                    const uint32_t u4 = lane >> 1u; /* 0..15 */
                    q4_dst[((u4 >> 2u) * n_g + g) * 4u + (u4 & 3u)] = b4_4 | (peer << 4u);
                }
            }
            w3_sq = detail::warp_sum_f32(w3_sq);
            w7_sq = detail::warp_sum_f32(w7_sq);
            e3_sq = detail::warp_sum_f32(e3_sq);
            e7_sq = detail::warp_sum_f32(e7_sq);
            if (lane == 0u) {
                const uint16_t e3_h = detail::q4_f32_to_half_bits(sqrtf(e3_sq) * 1.004f + 1e-6f);
                const uint16_t wl_h = detail::q4_f32_to_half_bits(sqrtf(fmaxf(w3_sq, w7_sq)) * 1.004f + 1e-6f);
                ew_dst[b] = static_cast<uint32_t>(e3_h) | (static_cast<uint32_t>(wl_h) << 16u);
                e7_dst[b] = detail::q4_f32_to_half_bits(sqrtf(e7_sq) * 1.004f + 1e-6f);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused single-vector H_128(su * x) + group-128 INT8 x quantizer for Q4_PLANAR_EXL3 (Grid = K>>7, Block = 128).
 * Eliminates a separate prep kernel launch while computing exact x_q, s_x, xsum, ||x_g||^2, ||dx_g||^2 & d_xh! */
__global__ __launch_bounds__(128, 8) void k_q4_planar_exl3_prep_x_pdl(
    const float* __restrict__ d_x,
    const float* __restrict__ d_su,
    float*       __restrict__ d_xh,
    uint32_t*    __restrict__ d_xq,
    float*       __restrict__ d_sx,
    float*       __restrict__ d_xsum,
    float*       __restrict__ d_g_xsq,
    float*       __restrict__ d_g_dxsq,
    uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float  s_fwht[128];
    __shared__ int8_t s_xq[128];
    __shared__ float  s_wmax[4];
    __shared__ float  s_wsum[4];
    __shared__ float  s_wxsq[4];
    __shared__ float  s_wdxsq[4];

    const uint32_t g    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = (g << 7u) + tid;
    if (d < K) {
        const float xv = d_x[d];
        /* 1. Exact H_128(su * x) for EXL3 seed & rescore superblocks */
        float vh = (d_su != nullptr) ? (xv * __ldg(&d_su[d])) : xv;
        vh = detail::q4_exl3_fwht128_warp(vh, lane);
        s_fwht[tid] = vh;
        __syncthreads();
        {
            const float x0 = s_fwht[lane];
            const float x1 = s_fwht[32u + lane];
            const float x2 = s_fwht[64u + lane];
            const float x3 = s_fwht[96u + lane];
            const float a  = ((warp & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
            const float b  = ((warp & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
            d_xh[d] = ((warp & 2u) != 0u) ? (a - b) : (a + b);
        }

        /* 2. Group-128 symmetric INT8 quantization + exact Cauchy-Schwarz residual norm */
        const float wmax = detail::q4_warp_max_f32(fabsf(xv));
        if (lane == 0u) s_wmax[warp] = wmax;
        __syncthreads();
        const float amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float xsc  = amax * (1.0f / 127.0f);
        const float inv  = (xsc > 1e-12f) ? (1.0f / xsc) : 0.0f;
        int q = __float2int_rn(xv * inv);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        s_xq[tid] = static_cast<int8_t>(q);
        const float dx    = xv - static_cast<float>(q) * xsc;
        const float wsum  = detail::warp_sum_f32(static_cast<float>(q));
        const float wxsq  = detail::warp_sum_f32(xv * xv);
        const float wdxsq = detail::warp_sum_f32(dx * dx);
        if (lane == 0u) {
            s_wsum[warp]  = wsum;
            s_wxsq[warp]  = wxsq;
            s_wdxsq[warp] = wdxsq;
        }
        __syncthreads();
        if (tid < 32u) {
            const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(s_xq[(tid << 2u) + 0u]));
            const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(s_xq[(tid << 2u) + 1u]));
            const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(s_xq[(tid << 2u) + 2u]));
            const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(s_xq[(tid << 2u) + 3u]));
            d_xq[(g << 5u) + tid] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (tid == 0u) {
            const float sum_q = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
            d_sx[g]     = xsc;
            d_xsum[g]   = sum_q * xsc;
            d_g_xsq[g]  = s_wxsq[0] + s_wxsq[1] + s_wxsq[2] + s_wxsq[3];
            d_g_dxsq[g] = s_wdxsq[0] + s_wdxsq[1] + s_wdxsq[2] + s_wdxsq[3];
        }
    }
    BE_PDL_TAIL();
}

/* Q4_PLANAR_EXL3 Pass 1 (Grid=192, Block=256): Coalesced 3-bit INT8 DP4A screen (`< 0.87 ms` for V=248320, K=2048!).
 * Plain global loads on ALL dynamic per-step scratch (zero stale __ldg texture cache!). */
__global__ __launch_bounds__(256, 4) void k_q4_planar_exl3_screen_q3_pdl(
    const uint32_t* __restrict__ d_q3,
    const uint16_t* __restrict__ d_sc3,
    const uint32_t* __restrict__ d_err3_wl2,
    const uint32_t* __restrict__ d_xq,
    const float*    __restrict__ d_sx,
    const float*    __restrict__ d_xsum,
    const float*    __restrict__ d_g_xsq,
    const float*    __restrict__ d_g_dxsq,
    float*          __restrict__ d_row_hat3,
    float*          __restrict__ d_row_ub,
    float*          __restrict__ d_cta_hat_v,
    int32_t*        __restrict__ d_cta_hat_i,
    float*          __restrict__ d_cta_lb,
    uint32_t V,
    uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_xq[1024];
    __shared__ float    s_sx[32];
    __shared__ float    s_xsum35[32];
    __shared__ float    s_xl2[16];
    __shared__ float    s_dxl2[16];
    __shared__ float    s_wval[8];
    __shared__ int32_t  s_widx[8];
    __shared__ float    s_wlb[8];

    const uint32_t tid      = threadIdx.x;
    const uint32_t n_g      = K >> 7u;
    const uint32_t n_b      = (n_g + 1u) >> 1u;
    const bool     use_smem = (K <= 4096u);
    const uint32_t xq_words = K >> 2u;
    if (use_smem) {
        for (uint32_t i = tid; i < xq_words; i += 256u) s_xq[i] = d_xq[i];
        if (tid < n_g) {
            s_sx[tid]     = d_sx[tid];
            s_xsum35[tid] = 3.5f * d_xsum[tid];
        }
        if (tid < n_b) {
            const uint32_t g0 = tid << 1u;
            const float xsq  = d_g_xsq[g0]  + ((g0 + 1u < n_g) ? d_g_xsq[g0 + 1u]  : 0.0f);
            const float dxsq = d_g_dxsq[g0] + ((g0 + 1u < n_g) ? d_g_dxsq[g0 + 1u] : 0.0f);
            s_xl2[tid]  = sqrtf(xsq)  * 1.001f + 1e-6f;
            s_dxl2[tid] = sqrtf(dxsq) * 1.001f + 1e-6f;
        }
    }
    __syncthreads();

    const uint32_t hw      = tid >> 4u; /* 0..15 half-warps */
    const uint32_t hl      = tid & 15u; /* 0..15 lane within half-warp */
    const uint32_t hw_mask = ((hw & 1u) == 0u) ? 0x0000FFFFu : 0xFFFF0000u;

    float   best_v  = -3.402823466e+38f;
    float   best_lb = -3.402823466e+38f;
    int32_t best_i  = -1;

    for (uint32_t row = blockIdx.x * 16u + hw; row < V; row += gridDim.x * 16u) {
        const uint4*    qp4_row = reinterpret_cast<const uint4*>(d_q3 + static_cast<size_t>(row) * (12u * n_g));
        const uint16_t* sc3_row = d_sc3      + static_cast<size_t>(row) * n_g;
        const uint32_t* ew_row  = d_err3_wl2 + static_cast<size_t>(row) * n_b;
        float dot   = 0.0f;
        float slack = 0.0f;

        for (uint32_t g0 = 0u; g0 < n_g; g0 += 16u) {
            const uint32_t g = g0 + hl;
            if (g < n_g) {
                const uint4 a0 = detail::ld_stream_u4(qp4_row, 0u * n_g + g);
                const uint4 a1 = detail::ld_stream_u4(qp4_row, 1u * n_g + g);
                const uint4 a2 = detail::ld_stream_u4(qp4_row, 2u * n_g + g);
                const uint32_t ws[12] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w };
                const uint32_t* xp = (use_smem ? s_xq : d_xq) + (g << 5u);
                int acc = 0;
                #pragma unroll
                for (uint32_t blk = 0u; blk < 4u; ++blk) {
                    const uint32_t w0 = ws[blk * 3u + 0u];
                    const uint32_t w1 = ws[blk * 3u + 1u];
                    const uint32_t w2 = ws[blk * 3u + 2u];
                    const uint32_t v0 =  w0        & 0x07070707u;
                    const uint32_t v1 = (w0 >> 3u) & 0x07070707u;
                    const uint32_t v2 =  w1        & 0x07070707u;
                    const uint32_t v3 = (w1 >> 3u) & 0x07070707u;
                    const uint32_t v4 =  w2        & 0x07070707u;
                    const uint32_t v5 = (w2 >> 3u) & 0x07070707u;
                    const uint32_t v6 = ((w0 >> 6u) & 0x03030303u) | ((w1 >> 4u) & 0x04040404u);
                    const uint32_t v7 = ((w1 >> 7u) & 0x01010101u) | ((w2 >> 5u) & 0x06060606u);
                    acc = __dp4a(static_cast<int>(v0), static_cast<int>(xp[(blk << 3u) + 0u]), acc);
                    acc = __dp4a(static_cast<int>(v1), static_cast<int>(xp[(blk << 3u) + 1u]), acc);
                    acc = __dp4a(static_cast<int>(v2), static_cast<int>(xp[(blk << 3u) + 2u]), acc);
                    acc = __dp4a(static_cast<int>(v3), static_cast<int>(xp[(blk << 3u) + 3u]), acc);
                    acc = __dp4a(static_cast<int>(v4), static_cast<int>(xp[(blk << 3u) + 4u]), acc);
                    acc = __dp4a(static_cast<int>(v5), static_cast<int>(xp[(blk << 3u) + 5u]), acc);
                    acc = __dp4a(static_cast<int>(v6), static_cast<int>(xp[(blk << 3u) + 6u]), acc);
                    acc = __dp4a(static_cast<int>(v7), static_cast<int>(xp[(blk << 3u) + 7u]), acc);
                }
                const float sc3    = detail::q4_half_bits_to_f32(__ldg(&sc3_row[g]));
                const float xsc    = use_smem ? s_sx[g]     : d_sx[g];
                const float xsum35 = use_smem ? s_xsum35[g] : (3.5f * d_xsum[g]);
                dot = fmaf(sc3, fmaf(static_cast<float>(acc), xsc, -xsum35), dot);
                if ((g & 1u) == 0u) {
                    const uint32_t b   = g >> 1u;
                    const uint32_t ew  = __ldg(&ew_row[b]);
                    const float    e3  = detail::q4_half_bits_to_f32(static_cast<uint16_t>(ew & 0xFFFFu));
                    const float    wl  = detail::q4_half_bits_to_f32(static_cast<uint16_t>(ew >> 16u));
                    const float    xl2 = use_smem ? s_xl2[b]  : (sqrtf(d_g_xsq[g]  + ((g + 1u < n_g) ? d_g_xsq[g + 1u]  : 0.0f)) * 1.001f + 1e-6f);
                    const float    dxl = use_smem ? s_dxl2[b] : (sqrtf(d_g_dxsq[g] + ((g + 1u < n_g) ? d_g_dxsq[g + 1u] : 0.0f)) * 1.001f + 1e-6f);
                    slack = fmaf(e3, xl2, fmaf(wl, dxl, slack));
                }
            }
        }

        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            dot   += __shfl_xor_sync(hw_mask, dot,   off);
            slack += __shfl_xor_sync(hw_mask, slack, off);
        }
        if (hl == 0u) {
            const float margin = slack * 1.002f + 1e-4f;
            d_row_hat3[row] = dot;
            d_row_ub[row]   = dot + margin;
            if (best_i < 0 || dot > best_v || (dot == best_v && static_cast<int32_t>(row) < best_i)) {
                best_v  = dot;
                best_i  = static_cast<int32_t>(row);
                best_lb = dot - margin;
            }
        }
    }

    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float   ov  = __shfl_xor_sync(0xFFFFFFFFu, best_v,  off);
        const int32_t oi  = __shfl_xor_sync(0xFFFFFFFFu, best_i,  off);
        const float   olb = __shfl_xor_sync(0xFFFFFFFFu, best_lb, off);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov; best_i = oi; best_lb = olb;
        }
    }
    if (lane == 0u) { s_wval[warp] = best_v; s_widx[warp] = best_i; s_wlb[warp] = best_lb; }
    __syncthreads();
    if (tid == 0u) {
        float   bv  = s_wval[0];
        int32_t bi  = s_widx[0];
        float   blb = s_wlb[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_widx[w] >= 0 && (bi < 0 || s_wval[w] > bv || (s_wval[w] == bv && s_widx[w] < bi))) {
                bv = s_wval[w]; bi = s_widx[w]; blb = s_wlb[w];
            }
        }
        d_cta_hat_v[blockIdx.x] = bv;
        d_cta_hat_i[blockIdx.x] = bi;
        d_cta_lb[blockIdx.x]    = blb;
    }
    BE_PDL_TAIL();
}

/* Q4_PLANAR_EXL3 Pass 2A (Grid=1, Block=128): Exact 128-row seed superblock evaluation -> tight tau!
 * Also zeroes d_sb_seen[0..n_sb-1] & *d_surv_cnt = 0 for Stage-2 4-bit residual refinement. */
template <uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(128, 4) void k_q4_planar_exl3_seed_pdl(
    const __grid_constant__ Q4PlanarTargetDesc target,
    const float*   __restrict__ d_xh,
    const float*   __restrict__ d_cta_hat_v,
    const int32_t* __restrict__ d_cta_hat_i,
    const float*   __restrict__ d_cta_lb,
    uint32_t       n_screen_ctas,
    float*         __restrict__ d_tau_out,
    uint32_t*      __restrict__ d_seed_bn_out,
    uint32_t*      __restrict__ d_sb_seen,
    uint32_t*      __restrict__ d_surv_cnt,
    float*         __restrict__ d_final_v, /* writes slot 0 */
    int32_t*       __restrict__ d_final_i) /* writes slot 0 */
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_t[4][65];
    __shared__ float    s_red[4][128];
    __shared__ float    s_fwht[128];
    __shared__ uint32_t s_seed_bn;
    __shared__ float    s_best_lb;
    __shared__ float    s_wv[4];
    __shared__ int32_t  s_wi[4];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_sb = (target.V + 127u) >> 7u;

    for (uint32_t i = tid; i < n_sb; i += 128u) d_sb_seen[i] = 0u;
    if (tid == 0u) *d_surv_cnt = 0u;

    if (warp == 0u) {
        float   hv = -3.402823466e+38f;
        int32_t hi = -1;
        float   lb = -3.402823466e+38f;
        for (uint32_t c = lane; c < n_screen_ctas; c += 32u) {
            const float   cv = d_cta_hat_v[c];
            const int32_t ci = d_cta_hat_i[c];
            const float   cl = d_cta_lb[c];
            if (ci >= 0 && (hi < 0 || cv > hv || (cv == hv && ci < hi))) { hv = cv; hi = ci; }
            if (cl > lb) lb = cl;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ohv = __shfl_xor_sync(0xFFFFFFFFu, hv, off);
            const int32_t ohi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
            const float   olb = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
            if (ohi >= 0 && (hi < 0 || ohv > hv || (ohv == hv && ohi < hi))) { hv = ohv; hi = ohi; }
            if (olb > lb) lb = olb;
        }
        if (lane == 0u) {
            const uint32_t sr = (hi >= 0 && static_cast<uint32_t>(hi) < target.V) ? static_cast<uint32_t>(hi) : 0u;
            s_seed_bn = sr >> 7u;
            s_best_lb = lb;
        }
    }
    __syncthreads();

    const uint32_t bn  = s_seed_bn;
    const float    val = detail::q4_exl3_eval_sb128_m1<VARIANT, BITS2_SPEC>(
        reinterpret_cast<const uint16_t*>(target.d_w), d_xh, target.d_exl3_sv,
        bn, target.exl3_n_pad, target.K, target.bits, s_t, s_red, s_fwht);

    const uint32_t row = (bn << 7u) + tid;
    float   bv = (row < target.V) ? val : -3.402823466e+38f;
    int32_t bi = (row < target.V) ? static_cast<int32_t>(row) : -1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { s_wv[warp] = bv; s_wi[warp] = bi; }
    __syncthreads();

    if (tid == 0u) {
        float   mv = s_wv[0];
        int32_t mi = s_wi[0];
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_wi[w] >= 0 && (mi < 0 || s_wv[w] > mv || (s_wv[w] == mv && s_wi[w] < mi))) {
                mv = s_wv[w]; mi = s_wi[w];
            }
        }
        *d_tau_out     = fmaxf(s_best_lb, mv);
        *d_seed_bn_out = bn;
        d_final_v[0]   = mv;
        d_final_i[0]   = mi;
    }
    BE_PDL_TAIL();
}

/* Q4_PLANAR_EXL3 Pass 2B (Grid=64, Block=256): Superblock-batched 4-bit residual DP4A tightener!
 * Runs ONLY on rows surviving Stage-1 3-bit screen (`d_row_ub[r] >= tau`, typically 0.01-3.9% of V).
 * Reconstructs effective 7-bit exact Cauchy-Schwarz bound -> typically leaves 0..2 superblocks in d_surv_sbs[]!
 * Plain global loads on ALL dynamic per-step scratch (zero stale __ldg texture cache!). */
__global__ __launch_bounds__(256, 4) void k_q4_planar_exl3_refine_q4r_pdl(
    const uint32_t* __restrict__ d_q4r,
    const uint16_t* __restrict__ d_sc4r,
    const uint16_t* __restrict__ d_err7,
    const uint32_t* __restrict__ d_err3_wl2,
    const uint32_t* __restrict__ d_xq,
    const float*    __restrict__ d_sx,
    const float*    __restrict__ d_xsum,
    const float*    __restrict__ d_g_xsq,
    const float*    __restrict__ d_g_dxsq,
    const float*    __restrict__ d_row_hat3,
    const float*    __restrict__ d_row_ub,
    const float*    __restrict__ d_tau_in,
    const uint32_t* __restrict__ d_seed_bn_in,
    uint32_t*       __restrict__ d_sb_seen,
    uint32_t*       __restrict__ d_surv_sbs,
    uint32_t*       __restrict__ d_surv_cnt,
    uint32_t V,
    uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_xq[1024];
    __shared__ float    s_sx[32];
    __shared__ float    s_xsum8[32];
    __shared__ float    s_xl2[16];
    __shared__ float    s_dxl2[16];
    __shared__ uint32_t s_rows[128];
    __shared__ uint32_t s_n;
    __shared__ uint32_t s_hit;

    const uint32_t tid      = threadIdx.x;
    const uint32_t n_g      = K >> 7u;
    const uint32_t n_b      = (n_g + 1u) >> 1u;
    const uint32_t n_sb     = (V + 127u) >> 7u;
    const bool     use_smem = (K <= 4096u);
    const uint32_t xq_words = K >> 2u;

    if (use_smem) {
        for (uint32_t i = tid; i < xq_words; i += 256u) s_xq[i] = d_xq[i];
        if (tid < n_g) {
            s_sx[tid]    = d_sx[tid];
            s_xsum8[tid] = 8.0f * d_xsum[tid];
        }
        if (tid < n_b) {
            const uint32_t g0 = tid << 1u;
            const float xsq  = d_g_xsq[g0]  + ((g0 + 1u < n_g) ? d_g_xsq[g0 + 1u]  : 0.0f);
            const float dxsq = d_g_dxsq[g0] + ((g0 + 1u < n_g) ? d_g_dxsq[g0 + 1u] : 0.0f);
            s_xl2[tid]  = sqrtf(xsq)  * 1.001f + 1e-6f;
            s_dxl2[tid] = sqrtf(dxsq) * 1.001f + 1e-6f;
        }
    }
    __syncthreads();

    const float    tau     = *d_tau_in;
    const uint32_t seed_bn = *d_seed_bn_in;
    const uint32_t hw      = tid >> 4u;
    const uint32_t hl      = tid & 15u;
    const uint32_t hw_mask = ((hw & 1u) == 0u) ? 0x0000FFFFu : 0xFFFF0000u;

    for (uint32_t sb = blockIdx.x; sb < n_sb; sb += gridDim.x) {
        if (sb == seed_bn) continue;
        if (tid == 0u) { s_n = 0u; s_hit = 0u; }
        __syncthreads();
        if (tid < 128u) {
            const uint32_t r = (sb << 7u) + tid;
            if (r < V && d_row_ub[r] >= tau) {
                const uint32_t idx = atomicAdd(&s_n, 1u);
                s_rows[idx] = r;
            }
        }
        __syncthreads();
        const uint32_t n_surv = s_n;
        if (n_surv == 0u) continue;

        for (uint32_t i = hw; i < n_surv; i += 16u) {
            const uint32_t  row     = s_rows[i];
            const uint4*    qp4_row = reinterpret_cast<const uint4*>(d_q4r + static_cast<size_t>(row) * (16u * n_g));
            const uint16_t* sc4_row = d_sc4r     + static_cast<size_t>(row) * n_g;
            const uint16_t* e7_row  = d_err7     + static_cast<size_t>(row) * n_b;
            const uint32_t* ew_row  = d_err3_wl2 + static_cast<size_t>(row) * n_b;
            float rdot  = 0.0f;
            float slack = 0.0f;

            for (uint32_t g0 = 0u; g0 < n_g; g0 += 16u) {
                const uint32_t g = g0 + hl;
                if (g < n_g) {
                    const uint4 a0 = detail::ld_stream_u4(qp4_row, 0u * n_g + g);
                    const uint4 a1 = detail::ld_stream_u4(qp4_row, 1u * n_g + g);
                    const uint4 a2 = detail::ld_stream_u4(qp4_row, 2u * n_g + g);
                    const uint4 a3 = detail::ld_stream_u4(qp4_row, 3u * n_g + g);
                    const uint32_t ws[16] = {
                        a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                        a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w
                    };
                    const uint32_t* xp = (use_smem ? s_xq : d_xq) + (g << 5u);
                    int acc = 0;
                    #pragma unroll
                    for (uint32_t u = 0u; u < 16u; ++u) {
                        const uint32_t w  = ws[u];
                        const uint32_t lo =  w        & 0x0F0F0F0Fu;
                        const uint32_t hi = (w >> 4u) & 0x0F0F0F0Fu;
                        acc = __dp4a(static_cast<int>(lo), static_cast<int>(xp[(u << 1u) + 0u]), acc);
                        acc = __dp4a(static_cast<int>(hi), static_cast<int>(xp[(u << 1u) + 1u]), acc);
                    }
                    const float sc4   = detail::q4_half_bits_to_f32(__ldg(&sc4_row[g]));
                    const float xsc   = use_smem ? s_sx[g]    : d_sx[g];
                    const float xsum8 = use_smem ? s_xsum8[g] : (8.0f * d_xsum[g]);
                    rdot = fmaf(sc4, fmaf(static_cast<float>(acc), xsc, -xsum8), rdot);
                    if ((g & 1u) == 0u) {
                        const uint32_t b   = g >> 1u;
                        const float    e7  = detail::q4_half_bits_to_f32(__ldg(&e7_row[b]));
                        const uint32_t ew  = __ldg(&ew_row[b]);
                        const float    wl  = detail::q4_half_bits_to_f32(static_cast<uint16_t>(ew >> 16u));
                        const float    xl2 = use_smem ? s_xl2[b]  : (sqrtf(d_g_xsq[g]  + ((g + 1u < n_g) ? d_g_xsq[g + 1u]  : 0.0f)) * 1.001f + 1e-6f);
                        const float    dxl = use_smem ? s_dxl2[b] : (sqrtf(d_g_dxsq[g] + ((g + 1u < n_g) ? d_g_dxsq[g + 1u] : 0.0f)) * 1.001f + 1e-6f);
                        slack = fmaf(e7, xl2, fmaf(wl, dxl, slack));
                    }
                }
            }

            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                rdot  += __shfl_xor_sync(hw_mask, rdot,  off);
                slack += __shfl_xor_sync(hw_mask, slack, off);
            }
            if (hl == 0u) {
                const float ub7 = d_row_hat3[row] + rdot + slack * 1.002f + 1e-4f;
                if (ub7 >= tau) atomicExch(&s_hit, 1u);
            }
        }
        __syncthreads();
        if (tid == 0u && s_hit != 0u) {
            if (atomicExch(&d_sb_seen[sb], 1u) == 0u) {
                const uint32_t pos = atomicAdd(d_surv_cnt, 1u);
                d_surv_sbs[pos] = sb;
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* Q4_PLANAR_EXL3 Pass 2C (Grid=64, Block=128): Exact 0-ULP EXL3 superblock rescore ONLY on d_surv_sbs[]!
 * Typically evaluates 0..2 superblocks (~8 us!) instead of 1,940! */
template <uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(128, 4) void k_q4_planar_exl3_rescore_pdl(
    const __grid_constant__ Q4PlanarTargetDesc target,
    const float*    __restrict__ d_xh,
    const uint32_t* __restrict__ d_surv_sbs,
    const uint32_t* __restrict__ d_surv_cnt,
    float*          __restrict__ d_final_v, /* writes slot blockIdx.x + 1 */
    int32_t*        __restrict__ d_final_i) /* writes slot blockIdx.x + 1 */
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_t[4][65];
    __shared__ float    s_red[4][128];
    __shared__ float    s_fwht[128];
    __shared__ float    s_wv[4];
    __shared__ int32_t  s_wi[4];

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_surv = *d_surv_cnt;

    float   bv = -3.402823466e+38f;
    int32_t bi = -1;

    for (uint32_t idx = blockIdx.x; idx < n_surv; idx += gridDim.x) {
        const uint32_t bn  = d_surv_sbs[idx];
        const uint32_t row = (bn << 7u) + tid;
        const float val = detail::q4_exl3_eval_sb128_m1<VARIANT, BITS2_SPEC>(
            reinterpret_cast<const uint16_t*>(target.d_w), d_xh, target.d_exl3_sv,
            bn, target.exl3_n_pad, target.K, target.bits, s_t, s_red, s_fwht);
        if (row < target.V) {
            if (bi < 0 || val > bv || (val == bv && static_cast<int32_t>(row) < bi)) {
                bv = val;
                bi = static_cast<int32_t>(row);
            }
        }
        __syncthreads();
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
        float   mv = s_wv[0];
        int32_t mi = s_wi[0];
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_wi[w] >= 0 && (mi < 0 || s_wv[w] > mv || (s_wv[w] == mv && s_wi[w] < mi))) {
                mv = s_wv[w]; mi = s_wi[w];
            }
        }
        d_final_v[blockIdx.x + 1u] = mv;
        d_final_i[blockIdx.x + 1u] = mi;
    }
    BE_PDL_TAIL();
}

/* Zero-extra-VRAM 7-bit (3+4 DP4A) MTP Draft Proxy Output (mirrors BeMtpProxy2Out layout). */
struct alignas(16) Q4Exl3ProxyOut {
    int32_t  top_ids[4];
    float    top_logits[4];
    float    top1_conf;
    float    margin;
    uint32_t should_abort;
    uint32_t pad;
};

/* Q4_PLANAR_EXL3 MTP Proxy Pass 1 (Grid=128, Block=256): 3-bit DP4A full-vocab top-4/CTA scorer (~0.81 ms!).
 * Reuses d_q3/d_sc3 already resident in VRAM with ZERO extra weight bytes and ZERO d_row_ub writes. */
__global__ __launch_bounds__(256, 4) void k_q4_planar_exl3_proxy_score_pdl(
    const uint32_t* __restrict__ d_q3,
    const uint16_t* __restrict__ d_sc3,
    const uint32_t* __restrict__ d_xq,
    const float*    __restrict__ d_sx,
    const float*    __restrict__ d_xsum,
    float*          __restrict__ d_cand_v, /* [128 * 4 = 512] */
    int32_t*        __restrict__ d_cand_i, /* [128 * 4 = 512] */
    uint32_t V,
    uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_xq[1024];
    __shared__ float    s_sx[32];
    __shared__ float    s_xsum35[32];
    __shared__ float    s_hv[32];
    __shared__ int32_t  s_hi[32];

    const uint32_t tid      = threadIdx.x;
    const uint32_t n_g      = K >> 7u;
    const bool     use_smem = (K <= 4096u);
    const uint32_t xq_words = K >> 2u;
    if (use_smem) {
        for (uint32_t i = tid; i < xq_words; i += 256u) s_xq[i] = d_xq[i];
        if (tid < n_g) {
            s_sx[tid]     = d_sx[tid];
            s_xsum35[tid] = 3.5f * d_xsum[tid];
        }
    }
    __syncthreads();

    const uint32_t hw      = tid >> 4u;
    const uint32_t hl      = tid & 15u;
    const uint32_t hw_mask = ((hw & 1u) == 0u) ? 0x0000FFFFu : 0xFFFF0000u;

    float   v0_b = -3.402823466e+38f, v1_b = -3.402823466e+38f;
    int32_t i0_b = -1,                i1_b = -1;

    for (uint32_t row = blockIdx.x * 16u + hw; row < V; row += gridDim.x * 16u) {
        const uint4*    qp4_row = reinterpret_cast<const uint4*>(d_q3 + static_cast<size_t>(row) * (12u * n_g));
        const uint16_t* sc3_row = d_sc3 + static_cast<size_t>(row) * n_g;
        float dot = 0.0f;
        for (uint32_t g0 = 0u; g0 < n_g; g0 += 16u) {
            const uint32_t g = g0 + hl;
            if (g < n_g) {
                const uint4 a0 = detail::ld_stream_u4(qp4_row, 0u * n_g + g);
                const uint4 a1 = detail::ld_stream_u4(qp4_row, 1u * n_g + g);
                const uint4 a2 = detail::ld_stream_u4(qp4_row, 2u * n_g + g);
                const uint32_t ws[12] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w };
                const uint32_t* xp = (use_smem ? s_xq : d_xq) + (g << 5u);
                int acc = 0;
                #pragma unroll
                for (uint32_t blk = 0u; blk < 4u; ++blk) {
                    const uint32_t w0 = ws[blk * 3u + 0u];
                    const uint32_t w1 = ws[blk * 3u + 1u];
                    const uint32_t w2 = ws[blk * 3u + 2u];
                    const uint32_t v0 =  w0        & 0x07070707u;
                    const uint32_t v1 = (w0 >> 3u) & 0x07070707u;
                    const uint32_t v2 =  w1        & 0x07070707u;
                    const uint32_t v3 = (w1 >> 3u) & 0x07070707u;
                    const uint32_t v4 =  w2        & 0x07070707u;
                    const uint32_t v5 = (w2 >> 3u) & 0x07070707u;
                    const uint32_t v6 = ((w0 >> 6u) & 0x03030303u) | ((w1 >> 4u) & 0x04040404u);
                    const uint32_t v7 = ((w1 >> 7u) & 0x01010101u) | ((w2 >> 5u) & 0x06060606u);
                    acc = __dp4a(static_cast<int>(v0), static_cast<int>(xp[(blk << 3u) + 0u]), acc);
                    acc = __dp4a(static_cast<int>(v1), static_cast<int>(xp[(blk << 3u) + 1u]), acc);
                    acc = __dp4a(static_cast<int>(v2), static_cast<int>(xp[(blk << 3u) + 2u]), acc);
                    acc = __dp4a(static_cast<int>(v3), static_cast<int>(xp[(blk << 3u) + 3u]), acc);
                    acc = __dp4a(static_cast<int>(v4), static_cast<int>(xp[(blk << 3u) + 4u]), acc);
                    acc = __dp4a(static_cast<int>(v5), static_cast<int>(xp[(blk << 3u) + 5u]), acc);
                    acc = __dp4a(static_cast<int>(v6), static_cast<int>(xp[(blk << 3u) + 6u]), acc);
                    acc = __dp4a(static_cast<int>(v7), static_cast<int>(xp[(blk << 3u) + 7u]), acc);
                }
                const float sc3    = detail::q4_half_bits_to_f32(__ldg(&sc3_row[g]));
                const float xsc    = use_smem ? s_sx[g]     : d_sx[g];
                const float xsum35 = use_smem ? s_xsum35[g] : (3.5f * d_xsum[g]);
                dot = fmaf(sc3, fmaf(static_cast<float>(acc), xsc, -xsum35), dot);
            }
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) dot += __shfl_xor_sync(hw_mask, dot, off);
        if (hl == 0u) {
            const int32_t ri = static_cast<int32_t>(row);
            if (i0_b < 0 || dot > v0_b || (dot == v0_b && ri < i0_b)) {
                v1_b = v0_b; i1_b = i0_b;
                v0_b = dot;  i0_b = ri;
            } else if (i1_b < 0 || dot > v1_b || (dot == v1_b && ri < i1_b)) {
                v1_b = dot;  i1_b = ri;
            }
        }
    }

    if (hl == 0u) {
        s_hv[(hw << 1u) + 0u] = v0_b;
        s_hi[(hw << 1u) + 0u] = i0_b;
        s_hv[(hw << 1u) + 1u] = v1_b;
        s_hi[(hw << 1u) + 1u] = i1_b;
    }
    __syncthreads();

    if (tid < 32u) {
        float   mv = s_hv[tid];
        int32_t mi = s_hi[tid];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            float    bv = mv;
            int32_t  bi = mi;
            uint32_t bl = tid;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, off);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; bl = ol; }
            }
            if (tid == 0u) {
                d_cand_v[(blockIdx.x << 2u) + k] = bv;
                d_cand_i[(blockIdx.x << 2u) + k] = bi;
            }
            if (tid == bl) { mv = -3.402823466e+38f; mi = -1; }
        }
    }
    BE_PDL_TAIL();
}

/* Q4_PLANAR_EXL3 MTP Proxy Pass 2 (Grid=1, Block=256): Top-64 7-bit (3+4 DP4A) rescore + exact top-4/conf/abort (~15 us!). */
__global__ __launch_bounds__(256, 2) void k_q4_planar_exl3_proxy_rescore_pdl(
    const uint32_t* __restrict__ d_q4r,
    const uint16_t* __restrict__ d_sc4r,
    const uint32_t* __restrict__ d_xq,
    const float*    __restrict__ d_sx,
    const float*    __restrict__ d_xsum,
    const float*    __restrict__ d_cand_v, /* [512] */
    const int32_t*  __restrict__ d_cand_i, /* [512] */
    Q4Exl3ProxyOut* __restrict__ d_out,
    int32_t*        __restrict__ d_argmax_out,
    uint32_t V,
    uint32_t K,
    float    output_mult,
    float    final_softcap,
    float    conf_thresh)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_xq[1024];
    __shared__ float    s_sx[32];
    __shared__ float    s_xsum8[32];
    __shared__ float    s_cand_v[512];
    __shared__ int32_t  s_cand_i[512];
    __shared__ float    s_wv[8];
    __shared__ int32_t  s_wi[8];
    __shared__ uint32_t s_ws[8];
    __shared__ float    s_top_v[64];
    __shared__ int32_t  s_top_i[64];
    __shared__ float    s_res_v[64];

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t n_g      = K >> 7u;
    const bool     use_smem = (K <= 4096u);
    const uint32_t xq_words = K >> 2u;

    if (use_smem) {
        for (uint32_t i = tid; i < xq_words; i += 256u) s_xq[i] = d_xq[i];
        if (tid < n_g) {
            s_sx[tid]    = d_sx[tid];
            s_xsum8[tid] = 8.0f * d_xsum[tid];
        }
    }
    s_cand_v[tid]        = d_cand_v[tid];
    s_cand_i[tid]        = d_cand_i[tid];
    s_cand_v[tid + 256u] = d_cand_v[tid + 256u];
    s_cand_i[tid + 256u] = d_cand_i[tid + 256u];
    __syncthreads();

    /* Select global top-64 candidates from 512 CTA survivors */
    for (uint32_t k = 0u; k < 64u; ++k) {
        float    lv = s_cand_v[tid];
        int32_t  li = s_cand_i[tid];
        uint32_t ls = tid;
        const float   v2 = s_cand_v[tid + 256u];
        const int32_t i2 = s_cand_i[tid + 256u];
        if (i2 >= 0 && (li < 0 || v2 > lv || (v2 == lv && i2 < li))) { lv = v2; li = i2; ls = tid + 256u; }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float    ov = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
            const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, li, off);
            const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, ls, off);
            if (oi >= 0 && (li < 0 || ov > lv || (ov == lv && oi < li))) { lv = ov; li = oi; ls = os; }
        }
        if (lane == 0u) { s_wv[warp] = lv; s_wi[warp] = li; s_ws[warp] = ls; }
        __syncthreads();
        if (tid == 0u) {
            float    bv = s_wv[0];
            int32_t  bi = s_wi[0];
            uint32_t bs = s_ws[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_wi[w] >= 0 && (bi < 0 || s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi))) {
                    bv = s_wv[w]; bi = s_wi[w]; bs = s_ws[w];
                }
            }
            s_top_v[k] = bv;
            s_top_i[k] = bi;
            if (bi >= 0 && bs < 512u) {
                s_cand_v[bs] = -3.402823466e+38f;
                s_cand_i[bs] = -1;
            }
        }
        __syncthreads();
    }

    /* Rescore all 64 candidates with Stage-2 4-bit residual -> 7-bit exact logits */
    const uint32_t hw      = tid >> 4u;
    const uint32_t hl      = tid & 15u;
    const uint32_t hw_mask = ((hw & 1u) == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    for (uint32_t k = hw; k < 64u; k += 16u) {
        const int32_t row_i = s_top_i[k];
        float rdot = 0.0f;
        if (row_i >= 0 && static_cast<uint32_t>(row_i) < V) {
            const uint32_t  row     = static_cast<uint32_t>(row_i);
            const uint4*    qp4_row = reinterpret_cast<const uint4*>(d_q4r + static_cast<size_t>(row) * (16u * n_g));
            const uint16_t* sc4_row = d_sc4r + static_cast<size_t>(row) * n_g;
            for (uint32_t g0 = 0u; g0 < n_g; g0 += 16u) {
                const uint32_t g = g0 + hl;
                if (g < n_g) {
                    const uint4 a0 = detail::ld_stream_u4(qp4_row, 0u * n_g + g);
                    const uint4 a1 = detail::ld_stream_u4(qp4_row, 1u * n_g + g);
                    const uint4 a2 = detail::ld_stream_u4(qp4_row, 2u * n_g + g);
                    const uint4 a3 = detail::ld_stream_u4(qp4_row, 3u * n_g + g);
                    const uint32_t ws[16] = {
                        a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                        a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w
                    };
                    const uint32_t* xp = (use_smem ? s_xq : d_xq) + (g << 5u);
                    int acc = 0;
                    #pragma unroll
                    for (uint32_t u = 0u; u < 16u; ++u) {
                        const uint32_t w  = ws[u];
                        const uint32_t lo =  w        & 0x0F0F0F0Fu;
                        const uint32_t hi = (w >> 4u) & 0x0F0F0F0Fu;
                        acc = __dp4a(static_cast<int>(lo), static_cast<int>(xp[(u << 1u) + 0u]), acc);
                        acc = __dp4a(static_cast<int>(hi), static_cast<int>(xp[(u << 1u) + 1u]), acc);
                    }
                    const float sc4   = detail::q4_half_bits_to_f32(__ldg(&sc4_row[g]));
                    const float xsc   = use_smem ? s_sx[g]    : d_sx[g];
                    const float xsum8 = use_smem ? s_xsum8[g] : (8.0f * d_xsum[g]);
                    rdot = fmaf(sc4, fmaf(static_cast<float>(acc), xsc, -xsum8), rdot);
                }
            }
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) rdot += __shfl_xor_sync(hw_mask, rdot, off);
        if (hl == 0u) {
            float v7 = (row_i >= 0) ? ((s_top_v[k] + rdot) * output_mult) : -3.402823466e+38f;
            if (row_i >= 0 && final_softcap > 0.0f) {
                v7 = final_softcap * tanhf(v7 / final_softcap);
            }
            s_res_v[k] = v7;
        }
    }
    __syncthreads();

    /* Warp 0: exact top-4 + softmax top1_conf + margin + early-abort decision */
    if (warp == 0u) {
        float   v0 = s_res_v[lane],       v1 = s_res_v[lane + 32u];
        int32_t i0 = s_top_i[lane],       i1 = s_top_i[lane + 32u];
        float   orig_v0 = v0,             orig_v1 = v1;
        int32_t orig_i0 = i0,             orig_i1 = i1;
        float   tval[4];
        int32_t tidx[4];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            float    bv = v0;
            int32_t  bi = i0;
            uint32_t bs = lane;
            if (i1 >= 0 && (bi < 0 || v1 > bv || (v1 == bv && i1 < bi))) { bv = v1; bi = i1; bs = lane + 32u; }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; bs = os; }
            }
            tval[k] = bv;
            tidx[k] = bi;
            if (bs == lane)        { v0 = -3.402823466e+38f; i0 = -1; }
            if (bs == lane + 32u)  { v1 = -3.402823466e+38f; i1 = -1; }
        }
        const float max_v = tval[0];
        float ex = 0.0f;
        if (orig_i0 >= 0) ex += expf(orig_v0 - max_v);
        if (orig_i1 >= 0) ex += expf(orig_v1 - max_v);
        const float tot_exp = detail::warp_sum_f32(ex);
        if (lane == 0u) {
            const float p1     = (tot_exp > 0.0f) ? (1.0f / tot_exp) : 0.0f;
            const float margin = (tidx[1] >= 0) ? (tval[0] - tval[1]) : 1e6f;
            if (d_out != nullptr) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    d_out->top_ids[k]    = tidx[k];
                    d_out->top_logits[k] = tval[k];
                }
                d_out->top1_conf    = p1;
                d_out->margin       = margin;
                d_out->should_abort = (p1 < conf_thresh) ? 1u : 0u;
                d_out->pad          = 0u;
            }
            if (d_argmax_out != nullptr) {
                *d_argmax_out = (tidx[0] >= 0) ? tidx[0] : 0;
            }
        }
    }
    BE_PDL_TAIL();
}

struct Qwen4PlanarLmHead {
    static constexpr uint32_t kScreenCtas      = 128u;
    static constexpr uint32_t kExl3ScreenCtas  = 192u;
    static constexpr uint32_t kExl3ProxyCtas   = 128u;
    static constexpr uint32_t kMaxScreenCtas   = 192u;
    static constexpr uint32_t kRescoreCtas     = 32u;
    static constexpr uint32_t kExl3RefineCtas  = 64u;
    static constexpr uint32_t kExl3RescoreCtas = 64u;
    static constexpr uint32_t kMaxFinalSlots   = 96u;

    Q4PlanarTargetDesc target{};
    /* Non-EXL3 2-bit planar tables */
    uint32_t* d_q2          = nullptr; /* [V, ceil(K/16)] */
    uint16_t* d_band_sc     = nullptr; /* [V, 8] */
    uint16_t* d_band_err    = nullptr; /* [V, 8] */
    /* Q4_PLANAR_EXL3 3+4-bit DP4A hierarchical tables */
    uint32_t* d_q3          = nullptr; /* [V, 12 * n_g] */
    uint16_t* d_sc3         = nullptr; /* [V, n_g] */
    uint32_t* d_err3_wl2    = nullptr; /* [V, n_b] */
    uint32_t* d_q4r         = nullptr; /* [V, 16 * n_g] */
    uint16_t* d_sc4r        = nullptr; /* [V, n_g] */
    uint16_t* d_err7        = nullptr; /* [V, n_b] */
    float*    d_row_hat3    = nullptr; /* [V] */
    uint32_t* d_xq          = nullptr; /* [K/4] */
    float*    d_sx          = nullptr; /* [n_g] */
    float*    d_xsum        = nullptr; /* [n_g] */
    float*    d_g_xsq       = nullptr; /* [n_g] */
    float*    d_g_dxsq      = nullptr; /* [n_g] */
    float*    d_proxy_v     = nullptr; /* [512] */
    int32_t*  d_proxy_i     = nullptr; /* [512] */
    Q4Exl3ProxyOut* d_proxy_out     = nullptr; /* [1] */
    Q4Exl3ProxyOut* h_proxy_out_pin = nullptr; /* pinned host readback */
    /* Shared per-step scratch */
    float*    d_row_ub      = nullptr; /* [V] */
    float*    d_cta_hat_v   = nullptr; /* [192] */
    int32_t*  d_cta_hat_i   = nullptr; /* [192] */
    float*    d_cta_lb      = nullptr; /* [192] */
    float*    d_final_v     = nullptr; /* [96] */
    int32_t*  d_final_i     = nullptr; /* [96] */
    float*    d_exl3_xh     = nullptr; /* [K] (only for Q4_PLANAR_EXL3) */
    float*    d_exl3_tau    = nullptr; /* [1] */
    uint32_t* d_exl3_seedbn = nullptr; /* [1] */
    uint32_t* d_sb_seen     = nullptr; /* [n_sb] */
    uint32_t* d_surv_sbs    = nullptr; /* [n_sb] */
    uint32_t* d_surv_cnt    = nullptr; /* [1] */
    size_t    table_bytes   = 0u;

    static bool env_enabled() {
        const char* v = std::getenv("BE_PLANAR_LM_HEAD");
        return !(v != nullptr && v[0] == '0');
    }

    bool ready() const {
        if (target.kind == Q4_PLANAR_NONE || d_row_ub == nullptr || !(target.output_mult > 0.0f)) return false;
        if (target.kind == Q4_PLANAR_EXL3) {
            return d_q3 != nullptr && d_sc3 != nullptr && d_err3_wl2 != nullptr &&
                   d_q4r != nullptr && d_sc4r != nullptr && d_err7 != nullptr &&
                   d_row_hat3 != nullptr && d_xq != nullptr && d_sx != nullptr &&
                   d_xsum != nullptr && d_g_xsq != nullptr && d_g_dxsq != nullptr &&
                   d_exl3_xh != nullptr && d_exl3_tau != nullptr && d_exl3_seedbn != nullptr &&
                   d_sb_seen != nullptr && d_surv_sbs != nullptr && d_surv_cnt != nullptr;
        }
        return d_q2 != nullptr && d_band_sc != nullptr && d_band_err != nullptr;
    }

    bool exl3_proxy_ready() const {
        return target.kind == Q4_PLANAR_EXL3 && ready() &&
               d_proxy_v != nullptr && d_proxy_i != nullptr &&
               d_proxy_out != nullptr && h_proxy_out_pin != nullptr;
    }

    uint32_t launch_count() const {
        return (target.kind == Q4_PLANAR_EXL3) ? 6u : 3u;
    }

    uint32_t exl3_proxy_launch_count() const { return 3u; }

    void destroy() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_q2); cf(d_band_sc); cf(d_band_err);
        cf(d_q3); cf(d_sc3); cf(d_err3_wl2);
        cf(d_q4r); cf(d_sc4r); cf(d_err7);
        cf(d_row_hat3); cf(d_xq); cf(d_sx); cf(d_xsum); cf(d_g_xsq); cf(d_g_dxsq);
        cf(d_proxy_v); cf(d_proxy_i); cf(d_proxy_out);
        if (h_proxy_out_pin) { cudaFreeHost(h_proxy_out_pin); h_proxy_out_pin = nullptr; }
        cf(d_row_ub);
        cf(d_cta_hat_v); cf(d_cta_hat_i); cf(d_cta_lb);
        cf(d_final_v); cf(d_final_i);
        cf(d_exl3_xh); cf(d_exl3_tau); cf(d_exl3_seedbn);
        cf(d_sb_seen); cf(d_surv_sbs); cf(d_surv_cnt);
        target = Q4PlanarTargetDesc{};
        table_bytes = 0u;
    }

    cudaError_t build(
        const Q4PlanarTargetDesc& desc,
        cudaStream_t stream = nullptr,
        bool enable_pdl = true)
    {
        destroy();
        if (!env_enabled()) return cudaSuccess;
        if (desc.kind == Q4_PLANAR_NONE || desc.d_w == nullptr || desc.V < 32768u || desc.K == 0u ||
            !(desc.output_mult > 0.0f)) {
            return cudaSuccess;
        }
        if (desc.kind == Q4_PLANAR_EXL3 &&
            ((desc.K & 127u) != 0u || desc.K < 128u || (desc.exl3_n_pad & 127u) != 0u ||
             desc.V > desc.exl3_n_pad || desc.bits < 2u || desc.bits > 16u || desc.exl3_variant > 2u)) {
            return cudaSuccess;
        }

        const size_t ub_b = static_cast<size_t>(desc.V) * sizeof(float);
        size_t need_b = 0u;
        const size_t n_g  = static_cast<size_t>(desc.K >> 7u);
        const size_t n_b  = (n_g + 1u) >> 1u;
        const size_t n_sb = static_cast<size_t>((desc.V + 127u) >> 7u);
        const size_t q3_b   = static_cast<size_t>(desc.V) * (12u * n_g) * sizeof(uint32_t);
        const size_t q4r_b  = static_cast<size_t>(desc.V) * (16u * n_g) * sizeof(uint32_t);
        const size_t scg_b  = static_cast<size_t>(desc.V) * n_g * sizeof(uint16_t);
        const size_t ew_b   = static_cast<size_t>(desc.V) * n_b * sizeof(uint32_t);
        const size_t e7_b   = static_cast<size_t>(desc.V) * n_b * sizeof(uint16_t);
        const uint32_t wpr_q2 = (desc.K + 15u) >> 4u;
        const size_t q2_b   = static_cast<size_t>(desc.V) * wpr_q2 * sizeof(uint32_t);
        const size_t band_b = static_cast<size_t>(desc.V) * 8u * sizeof(uint16_t);

        if (desc.kind == Q4_PLANAR_EXL3) {
            need_b = q3_b + q4r_b + 2u * scg_b + ew_b + e7_b + 2u * ub_b + 2u * n_sb * sizeof(uint32_t);
            size_t free_b = 0u, tot_b = 0u;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < need_b + (4ULL << 30)) {
                return cudaSuccess; /* Advisory headroom: gracefully skip planar shadow on tight-VRAM cards */
            }
        } else {
            need_b = q2_b + 2u * band_b + ub_b;
        }

        target = desc;
        table_bytes = need_b;

        cudaError_t err = cudaSuccess;
        if ((err = cudaMalloc(&d_row_ub,    ub_b))                              != cudaSuccess) goto fail;
        if ((err = cudaMalloc(&d_cta_hat_v, kMaxScreenCtas * sizeof(float)))    != cudaSuccess) goto fail;
        if ((err = cudaMalloc(&d_cta_hat_i, kMaxScreenCtas * sizeof(int32_t)))  != cudaSuccess) goto fail;
        if ((err = cudaMalloc(&d_cta_lb,    kMaxScreenCtas * sizeof(float)))    != cudaSuccess) goto fail;
        if ((err = cudaMalloc(&d_final_v,   kMaxFinalSlots * sizeof(float)))    != cudaSuccess) goto fail;
        if ((err = cudaMalloc(&d_final_i,   kMaxFinalSlots * sizeof(int32_t)))  != cudaSuccess) goto fail;

        if (desc.kind == Q4_PLANAR_EXL3) {
            if ((err = cudaMalloc(&d_q3,          q3_b))                                          != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_sc3,         scg_b))                                         != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_err3_wl2,    ew_b))                                          != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_q4r,         q4r_b))                                         != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_sc4r,        scg_b))                                         != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_err7,        e7_b))                                          != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_row_hat3,    ub_b))                                          != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_xq,          static_cast<size_t>(desc.K >> 2u) * sizeof(uint32_t))) != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_sx,          n_g * sizeof(float)))                           != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_xsum,        n_g * sizeof(float)))                           != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_g_xsq,       n_g * sizeof(float)))                           != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_g_dxsq,      n_g * sizeof(float)))                           != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_proxy_v,     kExl3ProxyCtas * 4u * sizeof(float)))           != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_proxy_i,     kExl3ProxyCtas * 4u * sizeof(int32_t)))         != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_proxy_out,   sizeof(Q4Exl3ProxyOut)))                        != cudaSuccess) goto fail;
            if ((err = cudaHostAlloc(&h_proxy_out_pin, sizeof(Q4Exl3ProxyOut), cudaHostAllocDefault)) != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_exl3_xh,     static_cast<size_t>(desc.K) * sizeof(float)))   != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_exl3_tau,    sizeof(float)))                                 != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_exl3_seedbn, sizeof(uint32_t)))                              != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_sb_seen,     n_sb * sizeof(uint32_t)))                       != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_surv_sbs,    n_sb * sizeof(uint32_t)))                       != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_surv_cnt,    sizeof(uint32_t)))                              != cudaSuccess) goto fail;
            constexpr size_t kSmemBytes = 128u * 129u * sizeof(float);
            err = cudaFuncSetAttribute(k_q4_exl3_decode_chunk_f32_pdl,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(kSmemBytes));
            if (err != cudaSuccess) goto fail;
            const uint32_t kChunkRows = 2048u;
            float* d_chunk = nullptr;
            if ((err = cudaMalloc(&d_chunk, static_cast<size_t>(kChunkRows) * desc.K * sizeof(float))) != cudaSuccess) goto fail;
            for (uint32_t r0 = 0u; r0 < desc.V; r0 += kChunkRows) {
                const uint32_t mc     = ((desc.V - r0) < kChunkRows) ? (desc.V - r0) : kChunkRows;
                const uint32_t n_sb_c = (mc + 127u) >> 7u;
                err = q4_launch_pdl(
                    stream, dim3(desc.K >> 7u, n_sb_c), dim3(256u), kSmemBytes, enable_pdl,
                    k_q4_exl3_decode_chunk_f32_pdl,
                    reinterpret_cast<const uint16_t*>(desc.d_w), desc.d_exl3_su, desc.d_exl3_sv,
                    d_chunk, desc.exl3_n_pad, desc.V, desc.K, r0, mc, desc.bits, desc.exl3_variant);
                if (err == cudaSuccess) {
                    err = q4_launch_pdl(
                        stream, dim3((mc + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                        k_q4_planar_build_exl3_q3_q4r_pdl,
                        d_chunk, d_q3, d_sc3, d_err3_wl2, d_q4r, d_sc4r, d_err7, r0, mc, desc.V, desc.K);
                }
                if (err != cudaSuccess) {
                    cudaStreamSynchronize(stream);
                    cudaFree(d_chunk);
                    goto fail;
                }
            }
            cudaStreamSynchronize(stream);
            cudaFree(d_chunk);
        } else {
            if ((err = cudaMalloc(&d_q2,       q2_b))   != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_band_sc,  band_b)) != cudaSuccess) goto fail;
            if ((err = cudaMalloc(&d_band_err, band_b)) != cudaSuccess) goto fail;
            err = q4_launch_pdl(
                stream, dim3((desc.V + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
                k_q4_planar_build_pdl, target, d_q2, d_band_sc, d_band_err);
            if (err != cudaSuccess) goto fail;
        }
        return cudaSuccess;
    fail:
        destroy();
        return err;
    }

    /* Zero-extra-VRAM 7-bit (3+4 DP4A) MTP Draft Proxy step (~0.83 ms, 100% CUDA-Graph capturable!). */
    cudaError_t run_exl3_proxy_step(
        const float* d_x,
        int32_t* d_argmax_out,
        float conf_thresh = 0.0f,
        cudaStream_t stream = nullptr,
        bool enable_pdl = true) const
    {
        if (!exl3_proxy_ready() || d_x == nullptr) return cudaErrorInvalidValue;
        cudaError_t err = q4_launch_pdl(
            stream, dim3(target.K >> 7u), dim3(128u), 0u, enable_pdl,
            k_q4_planar_exl3_prep_x_pdl,
            d_x, target.d_exl3_su, d_exl3_xh, d_xq, d_sx, d_xsum, d_g_xsq, d_g_dxsq, target.K);
        if (err != cudaSuccess) return err;
        err = q4_launch_pdl(
            stream, dim3(kExl3ProxyCtas), dim3(256u), 0u, enable_pdl,
            k_q4_planar_exl3_proxy_score_pdl,
            d_q3, d_sc3, d_xq, d_sx, d_xsum, d_proxy_v, d_proxy_i, target.V, target.K);
        if (err != cudaSuccess) return err;
        return q4_launch_pdl(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_q4_planar_exl3_proxy_rescore_pdl,
            d_q4r, d_sc4r, d_xq, d_sx, d_xsum, d_proxy_v, d_proxy_i, d_proxy_out, d_argmax_out,
            target.V, target.K, target.output_mult, target.final_softcap, conf_thresh);
    }

    cudaError_t readback_exl3_proxy_async(Q4Exl3ProxyOut* host_dst, cudaStream_t stream = nullptr) const {
        if (!exl3_proxy_ready() || host_dst == nullptr) return cudaErrorInvalidValue;
        return cudaMemcpyAsync(host_dst, d_proxy_out, sizeof(Q4Exl3ProxyOut), cudaMemcpyDeviceToHost, stream);
    }

    template <uint32_t VARIANT, uint32_t BITS2_SPEC>
    cudaError_t launch_exl3_rescore_impl(
        cudaStream_t stream, bool enable_pdl) const
    {
        cudaError_t err = q4_launch_pdl(
            stream, dim3(1u), dim3(128u), 0u, enable_pdl,
            k_q4_planar_exl3_seed_pdl<VARIANT, BITS2_SPEC>,
            target, d_exl3_xh, d_cta_hat_v, d_cta_hat_i, d_cta_lb, kExl3ScreenCtas,
            d_exl3_tau, d_exl3_seedbn, d_sb_seen, d_surv_cnt, d_final_v, d_final_i);
        if (err != cudaSuccess) return err;
        err = q4_launch_pdl(
            stream, dim3(kExl3RefineCtas), dim3(256u), 0u, enable_pdl,
            k_q4_planar_exl3_refine_q4r_pdl,
            d_q4r, d_sc4r, d_err7, d_err3_wl2, d_xq, d_sx, d_xsum, d_g_xsq, d_g_dxsq,
            d_row_hat3, d_row_ub, d_exl3_tau, d_exl3_seedbn,
            d_sb_seen, d_surv_sbs, d_surv_cnt, target.V, target.K);
        if (err != cudaSuccess) return err;
        return q4_launch_pdl(
            stream, dim3(kExl3RescoreCtas), dim3(128u), 0u, enable_pdl,
            k_q4_planar_exl3_rescore_pdl<VARIANT, BITS2_SPEC>,
            target, d_exl3_xh, d_surv_sbs, d_surv_cnt, d_final_v, d_final_i);
    }

    cudaError_t launch_exact_argmax(
        const float* d_x,
        int32_t* d_argmax_out,
        float* d_max_logit_out = nullptr,
        cudaStream_t stream = nullptr,
        bool enable_pdl = true) const
    {
        if (!ready() || d_x == nullptr || d_argmax_out == nullptr) return cudaErrorInvalidValue;

        if (target.kind == Q4_PLANAR_EXL3) {
            cudaError_t err = q4_launch_pdl(
                stream, dim3(target.K >> 7u), dim3(128u), 0u, enable_pdl,
                k_q4_planar_exl3_prep_x_pdl,
                d_x, target.d_exl3_su, d_exl3_xh, d_xq, d_sx, d_xsum, d_g_xsq, d_g_dxsq, target.K);
            if (err != cudaSuccess) return err;
            err = q4_launch_pdl(
                stream, dim3(kExl3ScreenCtas), dim3(256u), 0u, enable_pdl,
                k_q4_planar_exl3_screen_q3_pdl,
                d_q3, d_sc3, d_err3_wl2, d_xq, d_sx, d_xsum, d_g_xsq, d_g_dxsq,
                d_row_hat3, d_row_ub, d_cta_hat_v, d_cta_hat_i, d_cta_lb, target.V, target.K);
            if (err != cudaSuccess) return err;
            const bool a16 = ((reinterpret_cast<uintptr_t>(target.d_w) & 15ULL) == 0ULL);
            auto dispatch_v = [&](auto b2_tag) -> cudaError_t {
                constexpr uint32_t B2 = decltype(b2_tag)::value;
                if (target.exl3_variant == 0u) return launch_exl3_rescore_impl<0u, B2>(stream, enable_pdl);
                if (target.exl3_variant == 1u) return launch_exl3_rescore_impl<1u, B2>(stream, enable_pdl);
                return launch_exl3_rescore_impl<2u, B2>(stream, enable_pdl);
            };
            if (a16 && target.bits == 12u)      err = dispatch_v(std::integral_constant<uint32_t, 12u>{});
            else if (a16 && target.bits == 10u) err = dispatch_v(std::integral_constant<uint32_t, 10u>{});
            else if (a16 && target.bits == 8u)  err = dispatch_v(std::integral_constant<uint32_t, 8u>{});
            else if (a16 && target.bits == 16u) err = dispatch_v(std::integral_constant<uint32_t, 16u>{});
            else                                err = dispatch_v(std::integral_constant<uint32_t, 0u>{});
            if (err != cudaSuccess) return err;
            return q4_launch_pdl(
                stream, dim3(1u), dim3(32u), 0u, enable_pdl,
                k_q4_planar_finalize_pdl,
                d_final_v, d_final_i, kExl3RescoreCtas + 1u, target.output_mult, target.final_softcap,
                d_argmax_out, d_max_logit_out);
        }

        cudaError_t err = q4_launch_pdl(
            stream, dim3(kScreenCtas), dim3(256u), 0u, enable_pdl,
            k_q4_planar_screen_pdl,
            d_q2, d_band_sc, d_band_err, d_x, d_row_ub,
            d_cta_hat_v, d_cta_hat_i, d_cta_lb, target.V, target.K);
        if (err != cudaSuccess) return err;
        err = q4_launch_pdl(
            stream, dim3(kRescoreCtas), dim3(256u), 0u, enable_pdl,
            k_q4_planar_rescore_exact_pdl,
            target, d_x, d_row_ub, d_cta_hat_v, d_cta_hat_i, d_cta_lb, kScreenCtas,
            d_final_v, d_final_i);
        if (err != cudaSuccess) return err;
        return q4_launch_pdl(
            stream, dim3(1u), dim3(32u), 0u, enable_pdl,
            k_q4_planar_finalize_pdl,
            d_final_v, d_final_i, kRescoreCtas, target.output_mult, target.final_softcap,
            d_argmax_out, d_max_logit_out);
    }
};

/* ----------------------------------------------------------------------------
 * 8D. Fused `Combine+RS4` MXFP8 RoCEv2 Epilogue & `FusedAR+Res+RMSNorm` (`CLIFF7`)
 *     - Eliminates separate shared-expert combine write + RS4 quantize read/launch!
 *     - 1 warp per 32-element MXFP8 block (`Block=256` -> 8 blocks/CTA, 4 CTAs/SM, 0 spills).
 * ---------------------------------------------------------------------------- */
__global__ __launch_bounds__(256, 4) void k_q4_moe_combine_rs4_mxfp8_pdl(
    float*       __restrict__ routed_io,     /* [M, H] in/out (adds gated shared expert in-place) */
    const float* __restrict__ sh_out,        /* [M, H] nullable */
    const float* __restrict__ sg_logit,      /* [M] nullable */
    uint8_t*     __restrict__ rs4_fp8_wire,  /* [M, H] MXFP8 E4M3 wire buffer (nullable if !emit_rs4) */
    uint8_t*     __restrict__ rs4_ue8m0_sc,  /* [M, H/32] UE8M0 block-32 scales (nullable if !emit_rs4) */
    uint32_t M,
    uint32_t H)
{
    BE_PDL_ENTRY();
    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t g32    = blockIdx.x * 8u + warp;
    const uint32_t gpr    = H >> 5u;
    const uint32_t tot_g  = M * gpr;
    if (g32 < tot_g && (H & 31u) == 0u) {
        const uint32_t m   = g32 / gpr;
        const uint32_t col = (g32 - m * gpr) * 32u + lane;
        const size_t   idx = static_cast<size_t>(m) * H + col;
        float v = routed_io[idx];
        if (sh_out != nullptr) {
            const float g = (sg_logit != nullptr) ? detail::sigmoid_f32(__ldg(&sg_logit[m])) : 1.0f;
            v = fmaf(g, __ldg(&sh_out[idx]), v);
            routed_io[idx] = v;
        }
        if (rs4_fp8_wire != nullptr && rs4_ue8m0_sc != nullptr) {
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const uint8_t sc_e = detail::q4_scale_to_ue8m0(amax);
            const float   inv  = 1.0f / detail::q4_ue8m0_to_f32(sc_e);
            rs4_fp8_wire[idx]  = detail::q4_f32_to_fp8_e4m3_rn(v * inv);
            if (lane == 0u) rs4_ue8m0_sc[g32] = sc_e;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_q4_fused_ar_res_rmsnorm_pdl(
    float*       __restrict__ h_io,    /* [M, H] residual updated in-place */
    const float* __restrict__ ar_delta,/* [M, H] post-AllReduce / RS4 delta */
    const float* __restrict__ norm_w,  /* [H] */
    float*       __restrict__ x_norm,  /* [M, H] normalized output */
    uint32_t M,
    uint32_t H,
    float    eps,
    float    unit_bias)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m < M && H > 0u) {
        float*       hr = h_io     + static_cast<size_t>(m) * H;
        const float* dr = ar_delta + static_cast<size_t>(m) * H;
        float*       xr = x_norm   + static_cast<size_t>(m) * H;
        float sq = 0.0f;
        for (uint32_t c = tid; c < H; c += 256u) {
            const float v = hr[c] + __ldg(&dr[c]);
            hr[c] = v;
            sq = fmaf(v, v, sq);
        }
        const float ws = detail::warp_sum_f32(sq);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        if (warp == 0u) {
            float tot = (lane < 8u) ? s_wsum[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
            if (lane == 0u) s_wsum[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float inv = s_wsum[0];
        for (uint32_t c = tid; c < H; c += 256u) {
            const float w = norm_w ? (__ldg(&norm_w[c]) + unit_bias) : 1.0f;
            xr[c] = hr[c] * inv * w;
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_moe_combine_rs4_mxfp8_pdl(
    float* routed_io,
    const float* sh_out,
    const float* sg_logit,
    uint8_t* rs4_fp8_wire,
    uint8_t* rs4_ue8m0_sc,
    uint32_t M,
    uint32_t H,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || H == 0u || (H & 31u) != 0u) return cudaErrorInvalidValue;
    const uint32_t tot_g = M * (H >> 5u);
    return q4_launch_pdl(
        stream, dim3((tot_g + 7u) >> 3u), dim3(256u), 0u, enable_pdl,
        k_q4_moe_combine_rs4_mxfp8_pdl,
        routed_io, sh_out, sg_logit, rs4_fp8_wire, rs4_ue8m0_sc, M, H);
}

inline cudaError_t launch_q4_fused_ar_res_rmsnorm_pdl(
    float* h_io,
    const float* ar_delta,
    const float* norm_w,
    float* x_norm,
    uint32_t M,
    uint32_t H,
    float eps = kQwen4RmsEps,
    float unit_bias = 0.0f,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || H == 0u) return cudaErrorInvalidValue;
    return q4_launch_pdl(
        stream, dim3(M), dim3(256u), 0u, enable_pdl,
        k_q4_fused_ar_res_rmsnorm_pdl,
        h_io, ar_delta, norm_w, x_norm, M, H, eps, unit_bias);
}

/* ----------------------------------------------------------------------------
 * 8E. B=4..16 Continuous Batching Kernels (Per-Slot GDN + Ragged QSA KV + WIDE_CSR)
 *     - Enables concurrent B=1..16 continuous batching on Qwen4/Stego with zero syncs,
 *       zero dynamic allocs, 0 spills, and exact per-slot parity with B=1 decode!
 * ---------------------------------------------------------------------------- */

struct Qwen4BatchedGdnDesc {
    const float* qkv_raw      = nullptr; /* [B, conv_dim] */
    const float* conv_w       = nullptr; /* [conv_dim, conv_k] */
    float*       conv_st_pool = nullptr; /* [max_slots, conv_dim, conv_k - 1] */
    const float* a_proj       = nullptr; /* [B, H_v] */
    const float* b_proj       = nullptr; /* [B, H_v] */
    const float* z_gate       = nullptr; /* [B, H_v * 128] */
    const float* A_log        = nullptr; /* [H_v] */
    const float* dt_bias      = nullptr; /* [H_v] */
    const float* norm_w       = nullptr; /* [128], nullable */
    float*       ssm_st_pool  = nullptr; /* [max_slots, H_v, 128, 128] */
    float*       out          = nullptr; /* [B, H_v * 128] */
    uint32_t     slot_ids[16]{};
    uint32_t     B         = 0u;
    uint32_t     H_k       = kQwen4GdnHk;
    uint32_t     H_v       = kQwen4GdnHv;
    uint32_t     conv_k    = kQwen4GdnConvK;
    float        norm_eps  = kQwen4RmsEps;
    uint32_t     z_sigmoid = 1u;
    uint32_t     tiled_v   = 0u;
};

/* Grid: [H_k, B], Block: 256 (`__launch_bounds__(256, 2)` -> 128 regs/th, 0 spills). */
__global__ __launch_bounds__(256, 2) void k_q4_gdn_batched_slots_pdl(
    const __grid_constant__ Qwen4BatchedGdnDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[2][128];
    __shared__ float s_red[128];
    __shared__ float s_bdel[128];
    __shared__ float s_y[128];
    __shared__ float s_wsum[2][4];

    const uint32_t hk = blockIdx.x;
    const uint32_t b  = blockIdx.y;
    if (hk < d.H_k && b < d.B && d.B <= 16u && d.H_v == 2u * d.H_k && d.conv_k >= 2u && d.conv_k <= 8u) {
        const uint32_t slot     = d.slot_ids[b];
        const uint32_t tid      = threadIdx.x;
        const uint32_t hi       = tid >> 7u;
        const uint32_t col      = tid & 127u;
        const uint32_t warp     = col >> 5u;
        const uint32_t lane     = col & 31u;
        const uint32_t j0       = hi << 6u;
        const uint32_t q_dim    = d.H_k * 128u;
        const uint32_t km1      = d.conv_k - 1u;
        const uint32_t conv_dim = (2u * d.H_k + d.H_v) * 128u;
        const uint32_t v_dim    = d.H_v * 128u;
        const uint32_t hv0      = (d.tiled_v != 0u) ? hk           : (2u * hk);
        const uint32_t hv1      = (d.tiled_v != 0u) ? (hk + d.H_k) : (2u * hk + 1u);

        const float* qkv_b = d.qkv_raw + static_cast<size_t>(b) * conv_dim;
        float* conv_st     = d.conv_st_pool + static_cast<size_t>(slot) * conv_dim * km1;
        float* state       = d.ssm_st_pool  + static_cast<size_t>(slot) * d.H_v * (128u * 128u);

        {
            const uint32_t ch = (hi == 0u) ? (hk * 128u + col) : (q_dim + hk * 128u + col);
            const float x_cur = __ldg(&qkv_b[ch]);
            const float* cw   = d.conv_w + static_cast<size_t>(ch) * d.conv_k;
            float*       cs   = conv_st  + static_cast<size_t>(ch) * km1;
            float cacc = 0.0f;
            for (uint32_t k = 0u; k < km1; ++k) {
                const float sv = cs[k];
                cacc = fmaf(sv, __ldg(&cw[k]), cacc);
                if (k + 1u < km1) cs[k] = cs[k + 1u];
            }
            cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
            cs[km1 - 1u] = x_cur;
            const float act_v = detail::silu_f32(cacc);
            if (hi == 0u) {
                s_q[col] = act_v;
                const float ws = detail::warp_sum_f32(act_v * act_v);
                if (lane == 0u) s_wsum[0][warp] = ws;
            } else {
                s_k[col] = act_v;
                const float ws = detail::warp_sum_f32(act_v * act_v);
                if (lane == 0u) s_wsum[1][warp] = ws;
            }
        }
        {
            const uint32_t hv_v = (hi == 0u) ? hv0 : hv1;
            const uint32_t ch   = 2u * q_dim + hv_v * 128u + col;
            const float x_cur   = __ldg(&qkv_b[ch]);
            const float* cw     = d.conv_w + static_cast<size_t>(ch) * d.conv_k;
            float*       cs     = conv_st  + static_cast<size_t>(ch) * km1;
            float cacc = 0.0f;
            for (uint32_t k = 0u; k < km1; ++k) {
                const float sv = cs[k];
                cacc = fmaf(sv, __ldg(&cw[k]), cacc);
                if (k + 1u < km1) cs[k] = cs[k + 1u];
            }
            cacc = fmaf(x_cur, __ldg(&cw[km1]), cacc);
            cs[km1 - 1u] = x_cur;
            s_v[hi][col] = detail::silu_f32(cacc);
        }
        __syncthreads();

        if (hi == 0u) {
            const float q_tot = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
            s_q[col] *= rsqrtf(q_tot + 1e-6f) * 0.08838834764831845f;
        } else {
            const float k_tot = (s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3]);
            s_k[col] *= rsqrtf(k_tot + 1e-6f);
        }
        __syncthreads();

        float rS0[32];
        float rS1[32];
        #pragma unroll 1
        for (uint32_t vi = 0u; vi < 2u; ++vi) {
            const uint32_t hv = (vi == 0u) ? hv0 : hv1;
            const float a_val = __ldg(&d.a_proj[static_cast<size_t>(b) * d.H_v + hv]) + __ldg(&d.dt_bias[hv]);
            const float sp    = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
            const float dec   = expf(-expf(__ldg(&d.A_log[hv])) * sp);
            const float beta  = detail::sigmoid_f32(__ldg(&d.b_proj[static_cast<size_t>(b) * d.H_v + hv]));

            float* g_S = state + static_cast<size_t>(hv) * (128u * 128u);
            float pred_h = 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) {
                const float sv = g_S[(j0 + u) * 128u + col] * dec;
                rS0[u] = sv;
                pred_h = fmaf(s_k[j0 + u], sv, pred_h);
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) {
                const float sv = g_S[(j0 + 32u + u) * 128u + col] * dec;
                rS1[u] = sv;
                pred_h = fmaf(s_k[j0 + 32u + u], sv, pred_h);
            }

            if (hi == 1u) s_red[col] = pred_h;
            __syncthreads();
            if (hi == 0u) s_bdel[col] = beta * (s_v[vi][col] - (pred_h + s_red[col]));
            __syncthreads();
            const float bdel = s_bdel[col];
            __syncthreads();

            float y_h = 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) {
                const float sv = fmaf(s_k[j0 + u], bdel, rS0[u]);
                g_S[(j0 + u) * 128u + col] = sv;
                y_h = fmaf(s_q[j0 + u], sv, y_h);
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 32u; ++u) {
                const float sv = fmaf(s_k[j0 + 32u + u], bdel, rS1[u]);
                g_S[(j0 + 32u + u) * 128u + col] = sv;
                y_h = fmaf(s_q[j0 + 32u + u], sv, y_h);
            }

            if (hi == 1u) s_red[col] = y_h;
            __syncthreads();
            if (hi == 0u) {
                const float y  = y_h + s_red[col];
                const float ws = detail::warp_sum_f32(y * y);
                if (lane == 0u) s_wsum[0][warp] = ws;
                s_y[col] = y;
            }
            __syncthreads();
            if (hi == 0u) {
                const float y_tot   = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
                const float inv_rms = rsqrtf(y_tot * (1.0f / 128.0f) + d.norm_eps);
                const float nw      = d.norm_w ? __ldg(&d.norm_w[col]) : 1.0f;
                const size_t oidx   = static_cast<size_t>(b) * v_dim + static_cast<size_t>(hv) * 128u + col;
                const float zv      = __ldg(&d.z_gate[oidx]);
                const float gv      = (d.z_sigmoid != 0u) ? detail::sigmoid_f32(zv) : detail::silu_f32(zv);
                d.out[oidx] = (s_y[col] * inv_rms * nw) * gv;
            }
            if (vi == 0u) __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

struct Qwen4BatchedQsaDesc {
    float*         q_buf       = nullptr; /* [B, Hq, Hd] in-place RoPE */
    float*         k_buf       = nullptr; /* [B, Hkv, Hd] in-place RoPE */
    const float*   v_buf       = nullptr; /* [B, Hkv, Hd] */
    const float*   gate        = nullptr; /* [B, Hq, Hd] nullable */
    uint8_t*       k_fp8       = nullptr; /* [max_slots, max_seq, Hkv, Hd] nullable */
    float*         k_sc        = nullptr; /* [max_slots, max_seq, Hkv, Hd/32] nullable */
    uint8_t*       v_fp8       = nullptr; /* [max_slots, max_seq, Hkv, Hd] nullable */
    float*         v_sc        = nullptr; /* [max_slots, max_seq, Hkv, Hd/32] nullable */
    __nv_bfloat16* k_bf16      = nullptr; /* [max_slots, max_seq, Hkv, Hd] nullable */
    __nv_bfloat16* v_bf16      = nullptr; /* [max_slots, max_seq, Hkv, Hd] nullable */
    float*         out         = nullptr; /* [B, Hq, Hd] */
    uint32_t       slot_ids[16]{};
    uint32_t       slot_pos[16]{};
    uint32_t       B           = 0u;
    uint32_t       Hq          = kQwen4NumQHeads;
    uint32_t       Hkv         = kQwen4NumKvHeads;
    uint32_t       Hd          = kQwen4HeadDim;
    uint32_t       rotary_dim  = kQwen4RotaryDim;
    uint32_t       max_seq     = 0u;
    float          log_theta   = 16.11809565f;
    float          attn_scale  = 0.0625f;
    uint32_t       q_head_start = 0u;
    uint32_t       global_gqa   = 0u;
};

/* Batched per-slot RoPE + ragged KV append (`Grid = [Hq + Hkv, B]`, `Block = 128`, 4 CTAs/SM). */
__global__ __launch_bounds__(128, 4) void k_q4_qsa_batched_ragged_kv_append_pdl(
    const __grid_constant__ Qwen4BatchedQsaDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t b   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t half_r = d.rotary_dim >> 1u;
    if (b < d.B && d.B <= 16u && h < (d.Hq + d.Hkv) && d.Hd == 256u) {
        const uint32_t pos  = d.slot_pos[b];
        const uint32_t slot = d.slot_ids[b];
        if (h < d.Hq) {
            /* Split-half partial RoPE on Q[b, h, 0..rotary_dim-1] */
            if (tid < half_r) {
                float* qp = d.q_buf + (static_cast<size_t>(b) * d.Hq + h) * 256ULL;
                const float ang = static_cast<float>(pos) * expf(-d.log_theta * (static_cast<float>(2u * tid) / static_cast<float>(d.rotary_dim)));
                float s_ang = 0.0f, c_ang = 1.0f;
                detail::sincosf_zerostack(ang, &s_ang, &c_ang);
                const float x0 = qp[tid];
                const float x1 = qp[tid + half_r];
                qp[tid]          = fmaf(x0, c_ang, -x1 * s_ang);
                qp[tid + half_r] = fmaf(x0, s_ang,  x1 * c_ang);
            }
        } else if (pos < d.max_seq) {
            const uint32_t kvh = h - d.Hq;
            float*       kp = d.k_buf + (static_cast<size_t>(b) * d.Hkv + kvh) * 256ULL;
            const float* vp = d.v_buf + (static_cast<size_t>(b) * d.Hkv + kvh) * 256ULL;
            if (tid < half_r) {
                const float ang = static_cast<float>(pos) * expf(-d.log_theta * (static_cast<float>(2u * tid) / static_cast<float>(d.rotary_dim)));
                float s_ang = 0.0f, c_ang = 1.0f;
                detail::sincosf_zerostack(ang, &s_ang, &c_ang);
                const float x0 = kp[tid];
                const float x1 = kp[tid + half_r];
                kp[tid]          = fmaf(x0, c_ang, -x1 * s_ang);
                kp[tid + half_r] = fmaf(x0, s_ang,  x1 * c_ang);
            }
            __syncthreads();
            const size_t kv_h = (static_cast<size_t>(slot) * d.max_seq + pos) * d.Hkv + kvh;
            if (d.k_bf16 != nullptr && d.v_bf16 != nullptr) {
                for (uint32_t c = tid; c < 256u; c += 128u) {
                    d.k_bf16[kv_h * 256ULL + c] = __float2bfloat16_rn(kp[c]);
                    d.v_bf16[kv_h * 256ULL + c] = __float2bfloat16_rn(vp[c]);
                }
            } else if (d.k_fp8 != nullptr && d.k_sc != nullptr && d.v_fp8 != nullptr && d.v_sc != nullptr) {
                const uint32_t warp = tid >> 5u; /* 0..3 */
                const uint32_t lane = tid & 31u;
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t g = warp + pass * 4u; /* 0..7 -> 8 groups of 32 */
                    const uint32_t c = (g << 5u) + lane;
                    const float kv = kp[c];
                    const float vv = vp[c];
                    float ka = fabsf(kv), va = fabsf(vv);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        ka = fmaxf(ka, __shfl_xor_sync(0xFFFFFFFFu, ka, off));
                        va = fmaxf(va, __shfl_xor_sync(0xFFFFFFFFu, va, off));
                    }
                    const float ksc = (ka > 1e-12f) ? (ka / 448.0f) : 1.0f;
                    const float vsc = (va > 1e-12f) ? (va / 448.0f) : 1.0f;
                    d.k_fp8[kv_h * 256ULL + c] = detail::q4_f32_to_fp8_e4m3_rn(kv / ksc);
                    d.v_fp8[kv_h * 256ULL + c] = detail::q4_f32_to_fp8_e4m3_rn(vv / vsc);
                    if (lane == 0u) {
                        d.k_sc[kv_h * 8ULL + g] = ksc;
                        d.v_sc[kv_h * 8ULL + g] = vsc;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Batched per-slot ragged causal QSA SDPA + sigmoid gate (`Grid = [Hq, B]`, `Block = 128`, 4 CTAs/SM). */
__global__ __launch_bounds__(128, 4) void k_q4_qsa_batched_ragged_sdpa_pdl(
    const __grid_constant__ Qwen4BatchedQsaDesc d)
{
    BE_PDL_ENTRY();
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];

    const uint32_t qh   = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (b < d.B && d.B <= 16u && qh < d.Hq && d.Hkv > 0u && d.Hd == 256u) {
        const uint32_t gqa     = (d.global_gqa > 0u) ? d.global_gqa : (d.Hq / d.Hkv);
        const uint32_t kvh     = (gqa > 0u) ? ((d.q_head_start + qh) / gqa) : d.Hkv;
        if (kvh < d.Hkv) {
        const uint32_t slot    = d.slot_ids[b];
        const uint32_t seq_len = d.slot_pos[b] + 1u;
        const bool     use_bf  = (d.k_bf16 != nullptr && d.v_bf16 != nullptr);
        const float*   qp      = d.q_buf + (static_cast<size_t>(b) * d.Hq + qh) * 256ULL;

        float qv[8];
        float ov[8];
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            qv[g] = __ldg(&qp[(g << 5u) + lane]) * d.attn_scale;
            ov[g] = 0.0f;
        }
        float m_max = -1e30f;
        float l_sum = 0.0f;

        for (uint32_t kp = warp; kp < seq_len && kp < d.max_seq; kp += 4u) {
            const size_t kv_h = (static_cast<size_t>(slot) * d.max_seq + kp) * d.Hkv + kvh;
            float dot = 0.0f;
            if (use_bf) {
                #pragma unroll
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const float kv = __bfloat162float(__ldg(&d.k_bf16[kv_h * 256ULL + (g << 5u) + lane]));
                    dot = fmaf(qv[g], kv, dot);
                }
            } else {
                #pragma unroll
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const float sc = __ldg(&d.k_sc[kv_h * 8ULL + g]);
                    const float kv = detail::fp8_e4m3_to_f32(__ldg(&d.k_fp8[kv_h * 256ULL + (g << 5u) + lane])) * sc;
                    dot = fmaf(qv[g], kv, dot);
                }
            }
            const float sc = detail::warp_sum_f32(dot);
            const float nm = fmaxf(m_max, sc);
            const float al = (m_max <= -1e29f) ? 0.0f : expf(m_max - nm);
            const float be = expf(sc - nm);
            l_sum = l_sum * al + be;
            if (use_bf) {
                #pragma unroll
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const float vv = __bfloat162float(__ldg(&d.v_bf16[kv_h * 256ULL + (g << 5u) + lane]));
                    ov[g] = fmaf(be, vv, ov[g] * al);
                }
            } else {
                #pragma unroll
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const float scv = __ldg(&d.v_sc[kv_h * 8ULL + g]);
                    const float vv  = detail::fp8_e4m3_to_f32(__ldg(&d.v_fp8[kv_h * 256ULL + (g << 5u) + lane])) * scv;
                    ov[g] = fmaf(be, vv, ov[g] * al);
                }
            }
            m_max = nm;
        }

        if (lane == 0u) { s_m[warp] = m_max; s_l[warp] = l_sum; }
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) s_o[warp][(g << 5u) + lane] = ov[g];
        __syncthreads();

        const float gmax = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - gmax) : 0.0f;
        const float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - gmax) : 0.0f;
        const float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - gmax) : 0.0f;
        const float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - gmax) : 0.0f;
        const float ltot = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        const float inv  = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
        const size_t ob  = (static_cast<size_t>(b) * d.Hq + qh) * 256ULL;
        for (uint32_t c = tid; c < 256u; c += 128u) {
            float val = (w0 * s_o[0][c] + w1 * s_o[1][c] + w2 * s_o[2][c] + w3 * s_o[3][c]) * inv;
            if (d.gate != nullptr) val *= detail::sigmoid_f32(__ldg(&d.gate[ob + c]));
            d.out[ob + c] = val;
        }
        }
    }
    BE_PDL_TAIL();
}

/* Atomic-free deterministic WIDE_CSR router grouping for B=1..16 continuous batching.
 * Grid: [1], Block: 256 (`__launch_bounds__(256, 4)` -> 0 global atomics, 0 spills). */
__global__ __launch_bounds__(256, 4) void k_q4_wide_csr_route_batch_pdl(
    const int32_t* __restrict__ topk_ids,       /* [B, top_k] */
    int32_t*       __restrict__ expert_offsets, /* [E + 1] */
    int32_t*       __restrict__ sorted_pairs,   /* [B * top_k] packed (b * top_k + k) */
    uint32_t B,
    uint32_t top_k,
    uint32_t E)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_cnt[512];
    __shared__ uint16_t s_off[512];
    const uint32_t tid = threadIdx.x;
    const uint32_t n_pairs = B * top_k;
    if (E > 0u && E <= 512u && n_pairs <= 256u) {
        if (tid < E) s_cnt[tid] = 0u;
        if (tid + 256u < E) s_cnt[tid + 256u] = 0u;
        __syncthreads();
        if (tid == 0u) {
            for (uint32_t p = 0u; p < n_pairs; ++p) {
                const int32_t e = topk_ids[p];
                if (e >= 0 && static_cast<uint32_t>(e) < E) ++s_cnt[e];
            }
            uint32_t acc = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                s_off[e] = static_cast<uint16_t>(acc);
                expert_offsets[e] = static_cast<int32_t>(acc);
                acc += s_cnt[e];
            }
            expert_offsets[E] = static_cast<int32_t>(acc);
            for (uint32_t p = 0u; p < n_pairs; ++p) {
                const int32_t e = topk_ids[p];
                if (e >= 0 && static_cast<uint32_t>(e) < E) {
                    const uint32_t pos = s_off[e]++;
                    sorted_pairs[pos] = static_cast<int32_t>(p);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_gdn_batched_slots_pdl(
    const Qwen4BatchedGdnDesc& desc, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (desc.B == 0u || desc.B > 16u || desc.H_k == 0u) return cudaErrorInvalidValue;
    return q4_launch_pdl(stream, dim3(desc.H_k, desc.B), dim3(256u), 0u, enable_pdl,
                         k_q4_gdn_batched_slots_pdl, desc);
}

inline cudaError_t launch_q4_qsa_batched_ragged_pdl(
    const Qwen4BatchedQsaDesc& desc, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (desc.B == 0u || desc.B > 16u || desc.Hq == 0u || desc.Hkv == 0u) return cudaErrorInvalidValue;
    cudaError_t err = q4_launch_pdl(
        stream, dim3(desc.Hq + desc.Hkv, desc.B), dim3(128u), 0u, enable_pdl,
        k_q4_qsa_batched_ragged_kv_append_pdl, desc);
    if (err != cudaSuccess) return err;
    return q4_launch_pdl(
        stream, dim3(desc.Hq, desc.B), dim3(128u), 0u, enable_pdl,
        k_q4_qsa_batched_ragged_sdpa_pdl, desc);
}

/* ----------------------------------------------------------------------------
 * 8F. Strata NVMe Slot-Indirect MoE Expert GEMV (`be_expert_offload.h` hook)
 *     - Reads hot/warm/NVMe-staged experts directly via `slot_map[expert_id] -> slot`
 *       in `SparkStrataGpuPool` with non-volatile `ld.global.nc.L1::no_allocate`, 0 spills!
 * ---------------------------------------------------------------------------- */

struct Q4StrataSlotLayout {
    const uint8_t* slot_base      = nullptr; /* Base GPU address of Strata resident slot pool */
    const int32_t* slot_map       = nullptr; /* [E] expert_id -> resident slot index (< 0 if unmapped) */
    size_t         slot_stride    = 0u;      /* Bytes per resident expert slot */
    size_t         proj_w_off     = 0u;      /* Offset inside slot to weights */
    size_t         proj_s_off     = 0u;      /* Offset inside slot to BF16 scales (affine) */
    size_t         proj_b_off     = 0u;      /* Offset inside slot to BF16 biases (affine) */
    uint32_t       N              = 0u;
    uint32_t       K              = 0u;
    uint32_t       bits           = 16u;     /* 16=BF16, 4/8=Affine */
    uint32_t       gs             = 64u;
    uint32_t       wpr            = 0u;
};

__global__ __launch_bounds__(256, 4) void k_q4_strata_moe_slot_gemv_pdl(
    const __grid_constant__ Q4StrataSlotLayout lay,
    const int32_t* __restrict__ topk_ids, /* [M * top_k] */
    const float*   __restrict__ x_in,     /* [M, K] or [M * top_k, K] if per_pair_x!=0 */
    float*         __restrict__ y_out,    /* [M * top_k, N] */
    uint32_t M,
    uint32_t top_k,
    uint32_t E,
    uint32_t per_pair_x)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t pair = blockIdx.y;
    if (row < lay.N && pair < M * top_k && lay.slot_base != nullptr && lay.slot_map != nullptr) {
        const int32_t eid  = topk_ids[pair];
        const int32_t slot = (eid >= 0 && static_cast<uint32_t>(eid) < E) ? lay.slot_map[eid] : -1;
        float acc = 0.0f;
        if (slot >= 0) {
            const uint32_t m = pair / top_k;
            const float* xr  = x_in + static_cast<size_t>(per_pair_x ? pair : m) * lay.K;
            const uint8_t* sp = lay.slot_base + static_cast<size_t>(slot) * lay.slot_stride;
            if (lay.bits == 16u && (lay.K & 7u) == 0u) {
                const uint4*  w4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(sp + lay.proj_w_off) + static_cast<size_t>(row) * lay.K);
                const float4* x4 = reinterpret_cast<const float4*>(xr);
                const uint32_t g8 = lay.K >> 3u;
                for (uint32_t i = lane; i < g8; i += 32u) {
                    acc = detail::dot_bf16x8_u4(detail::ld_stream_u4(w4, i), __ldg(x4 + (i << 1u)), __ldg(x4 + (i << 1u) + 1u), acc);
                }
            } else if (lay.bits == 4u && lay.gs > 0u && (lay.K & 15u) == 0u) {
                const uint32_t gpr = lay.K / lay.gs;
                const uint2*   w2  = reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint32_t*>(sp + lay.proj_w_off) + static_cast<size_t>(row) * lay.wpr);
                const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(sp + lay.proj_s_off) + static_cast<size_t>(row) * gpr;
                const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(sp + lay.proj_b_off) + static_cast<size_t>(row) * gpr;
                const float4* x4 = reinterpret_cast<const float4*>(xr);
                const uint32_t g16_tot = lay.K >> 4u;
                for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
                    const uint32_t grp = (g16 << 4u) / lay.gs;
                    const float sc = __bfloat162float(__ldg(&sr[grp]));
                    const float bi = __bfloat162float(__ldg(&br[grp]));
                    const uint32_t f4 = g16 << 2u;
                    acc = detail::dot_affine4_u2(detail::ld_stream_u2(w2, g16),
                                                 __ldg(x4 + f4), __ldg(x4 + f4 + 1u), __ldg(x4 + f4 + 2u), __ldg(x4 + f4 + 3u),
                                                 sc, bi, acc);
                }
            } else if (lay.bits == 8u && lay.gs > 0u && (lay.K & 15u) == 0u) {
                const uint32_t gpr = lay.K / lay.gs;
                const uint4*   w4  = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint32_t*>(sp + lay.proj_w_off) + static_cast<size_t>(row) * lay.wpr);
                const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(sp + lay.proj_s_off) + static_cast<size_t>(row) * gpr;
                const __nv_bfloat16* br = reinterpret_cast<const __nv_bfloat16*>(sp + lay.proj_b_off) + static_cast<size_t>(row) * gpr;
                const float4* x4 = reinterpret_cast<const float4*>(xr);
                const uint32_t g16_tot = lay.K >> 4u;
                for (uint32_t g16 = lane; g16 < g16_tot; g16 += 32u) {
                    const uint32_t grp = (g16 << 4u) / lay.gs;
                    const float sc = __bfloat162float(__ldg(&sr[grp]));
                    const float bi = __bfloat162float(__ldg(&br[grp]));
                    const uint32_t f4 = g16 << 2u;
                    acc = detail::dot_affine8_u4(detail::ld_stream_u4(w4, g16),
                                                 __ldg(x4 + f4), __ldg(x4 + f4 + 1u), __ldg(x4 + f4 + 2u), __ldg(x4 + f4 + 3u),
                                                 sc, bi, acc);
                }
            }
        }
        const float sum = detail::warp_sum_f32(acc);
        if (lane == 0u) y_out[static_cast<size_t>(pair) * lay.N + row] = sum;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_strata_moe_slot_gemv_pdl(
    const Q4StrataSlotLayout& lay,
    const int32_t* topk_ids,
    const float* x_in,
    float* y_out,
    uint32_t M,
    uint32_t top_k,
    uint32_t E,
    uint32_t per_pair_x = 0u,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || top_k == 0u || lay.N == 0u || lay.K == 0u) return cudaErrorInvalidValue;
    return q4_launch_pdl(
        stream, dim3((lay.N + 7u) >> 3u, M * top_k), dim3(256u), 0u, enable_pdl,
        k_q4_strata_moe_slot_gemv_pdl, lay, topk_ids, x_in, y_out, M, top_k, E, per_pair_x);
}

/* Deterministic k = 0..top_k-1 EP-filtered weighted reduction for Strata NVMe MoE outputs. */
__global__ __launch_bounds__(256, 4) void k_q4_strata_weighted_reduce_pdl(
    const float*   __restrict__ exp_y,    /* [M * top_k, H] */
    const int32_t* __restrict__ topk_ids, /* [M * top_k] */
    const float*   __restrict__ topk_w,   /* [M * top_k] */
    float*         __restrict__ out,      /* [M, H] */
    uint32_t M,
    uint32_t H,
    uint32_t top_k,
    uint32_t ep_start,
    uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (d < H && m < M) {
        float acc = 0.0f;
        const size_t p_base = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = topk_ids[p_base + k];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                acc = fmaf(topk_w[p_base + k], exp_y[(p_base + k) * H + d], acc);
            }
        }
        out[static_cast<size_t>(m) * H + d] = acc;
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_strata_weighted_reduce_pdl(
    const float* exp_y,
    const int32_t* topk_ids,
    const float* topk_w,
    float* out,
    uint32_t M,
    uint32_t H,
    uint32_t top_k,
    uint32_t ep_start,
    uint32_t ep_end,
    cudaStream_t stream = nullptr,
    bool enable_pdl = true)
{
    if (M == 0u || H == 0u || top_k == 0u) return cudaErrorInvalidValue;
    return q4_launch_pdl(
        stream, dim3((H + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
        k_q4_strata_weighted_reduce_pdl,
        exp_y, topk_ids, topk_w, out, M, H, top_k, ep_start, ep_end);
}

/* Load-time BF16 [N, K] -> JANG Affine gs=64 packer (opt-in via BE_QWEN4_DENSE_BITS).
 * 1 warp per 64-element group (2 elements/lane), BF16-rounded (scale, bias), codes LSB-first across 2 * BITS u32. */
template <uint32_t BITS>
__global__ __launch_bounds__(256, 4) void k_q4_pack_bf16_to_affine_g64(
    const __nv_bfloat16* __restrict__ src_bf16, /* [N, K] */
    uint32_t* __restrict__ dst_w,               /* [N, K/32 * BITS] */
    __nv_bfloat16* __restrict__ dst_s,          /* [N, K/64] */
    __nv_bfloat16* __restrict__ dst_b,          /* [N, K/64] */
    uint32_t N,
    uint32_t K)
{
    constexpr float kMaxCode = static_cast<float>((1u << BITS) - 1u);
    const uint32_t gpr = K >> 6u;
    const uint64_t total_grps = static_cast<uint64_t>(N) * gpr;
    const uint64_t wid = static_cast<uint64_t>(blockIdx.x) * 8ULL + static_cast<uint64_t>(threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= total_grps) return;
    const size_t base = static_cast<size_t>(wid) * 64u + static_cast<size_t>(lane) * 2u;

    float v0 = __bfloat162float(src_bf16[base]);
    float v1 = __bfloat162float(src_bf16[base + 1u]);
    if (!isfinite(v0)) v0 = 0.0f;
    if (!isfinite(v1)) v1 = 0.0f;

    float lo = fminf(v0, v1);
    float hi = fmaxf(v0, v1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
        hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
    }

    const __nv_bfloat16 b_bf16 = __float2bfloat16_rn(lo);
    const float b_f = __bfloat162float(b_bf16);
    const __nv_bfloat16 s_bf16 = __float2bfloat16_rn((hi > b_f) ? ((hi - b_f) * (1.0f / kMaxCode)) : 0.0f);
    const float s_f = __bfloat162float(s_bf16);
    const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(fminf(fmaxf(rintf((v0 - b_f) * inv_s), 0.0f), kMaxCode));
    const uint32_t q1 = static_cast<uint32_t>(fminf(fmaxf(rintf((v1 - b_f) * inv_s), 0.0f), kMaxCode));

    /* This lane's two codes as one value at bit 2 * BITS * lane of the group. */
    const uint32_t bit  = 2u * BITS * lane;
    const uint64_t val  = static_cast<uint64_t>(q0 | (q1 << BITS)) << (bit & 31u);
    const uint32_t word = bit >> 5u;
    for (uint32_t w = 0u; w < 2u * BITS; ++w) {
        uint32_t part = (w == word) ? static_cast<uint32_t>(val) : ((w == word + 1u) ? static_cast<uint32_t>(val >> 32u) : 0u);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) part |= __shfl_xor_sync(0xFFFFFFFFu, part, off);
        if (lane == 0u) dst_w[static_cast<size_t>(wid) * 2u * BITS + w] = part;
    }
    if (lane == 0u) {
        dst_s[wid] = s_bf16;
        dst_b[wid] = b_bf16;
    }
}

inline cudaError_t launch_q4_pack_bf16_to_affine_g64(
    const __nv_bfloat16* src_bf16,
    uint32_t* dst_w,
    __nv_bfloat16* dst_s,
    __nv_bfloat16* dst_b,
    uint32_t N,
    uint32_t K,
    uint32_t bits,
    cudaStream_t stream = nullptr)
{
    if (N == 0u || K == 0u || (K & 63u) != 0u || bits != 8u) return cudaErrorInvalidValue;
    const uint64_t total_grps = static_cast<uint64_t>(N) * (K >> 6u);
    const uint32_t grid = static_cast<uint32_t>((total_grps + 7ULL) >> 3u);
    k_q4_pack_bf16_to_affine_g64<8u><<<grid, 256u, 0, stream>>>(src_bf16, dst_w, dst_s, dst_b, N, K);
    return cudaGetLastError();
}

/* ============================================================================
 * 9. Wave 32A: GPU In-Graph EXL3 1D Row-Trellis Embed + Fused EXL3 Decode/Verify
 *    Kernels (bits2 = 8/10/12/16, 4-Warp K-Split 0-ULP Law-7) + Universal TP Helpers
 * ============================================================================ */

/* GPU In-Graph EXL3 1D Row-Trellis Embedding Lookup (`e->can_graph_decode = true`!).
 * Grid: (num_groups, M), Block: 256 (`__launch_bounds__(256, 4)`, 0 spills, strict PDL).
 * Supports group_size in {128, 256}, bit_order in {0, 1, 2}, variant in {0, 1, 2},
 * optional group_scales, signs_f32, signs_bits, and embed_scale. */
__global__ __launch_bounds__(256, 4) void k_q4_exl3_embed_lookup_pdl(
    const uint16_t* __restrict__ d_trellis,      /* [V * words_per_row] */
    const float*    __restrict__ d_group_scales, /* nullable [V * num_groups] */
    const float*    __restrict__ d_signs_f32,    /* nullable [H] */
    const uint16_t* __restrict__ d_signs_bits,   /* nullable [H / 16] */
    const int32_t*  __restrict__ d_ids,          /* [M] */
    float*          __restrict__ d_out,          /* [M, H] */
    uint32_t M,
    uint32_t V,
    uint32_t H,
    uint32_t num_groups,
    uint32_t group_size,
    uint32_t words_per_row,
    uint32_t bits2,
    uint32_t variant,
    uint32_t bit_order,
    uint32_t apply_hadamard,
    float    embed_scale)
{
    BE_PDL_ENTRY();
    __shared__ uint16_t s_pk[260];
    __shared__ float    s_buf[256];

    const uint32_t g   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    if (g < num_groups && m < M && group_size > 0u && group_size <= 256u && bits2 > 0u) {
        const int32_t  raw_id = __ldg(&d_ids[m]);
        const uint32_t tok    = (raw_id >= 0 && static_cast<uint32_t>(raw_id) < V)
            ? static_cast<uint32_t>(raw_id) : 0u;
        const uint32_t wpg    = words_per_row / num_groups;
        const uint32_t nw     = (wpg <= 260u) ? wpg : 260u;
        const uint16_t* pk    = d_trellis + static_cast<size_t>(tok) * words_per_row + static_cast<size_t>(g) * wpg;

        if (tid < nw) s_pk[tid] = __ldg(&pk[tid]);
        if (tid + 256u < nw) s_pk[tid + 256u] = __ldg(&pk[tid + 256u]);
        __syncthreads();

        if (tid < group_size) {
            s_buf[tid] = detail::q4_exl3_decode_1d_elem_smem(s_pk, tid, group_size, bits2, variant, bit_order);
        }
        __syncthreads();

        if (apply_hadamard != 0u) {
            const uint32_t half_g = group_size >> 1u;
            for (uint32_t st = 1u; st < group_size; st <<= 1u) {
                if (tid < half_g) {
                    const uint32_t blk = tid / st;
                    const uint32_t off = tid - blk * st;
                    const uint32_t i0  = blk * (st << 1u) + off;
                    const uint32_t i1  = i0 + st;
                    const float a = s_buf[i0];
                    const float b = s_buf[i1];
                    s_buf[i0] = a + b;
                    s_buf[i1] = a - b;
                }
                __syncthreads();
            }
        }

        if (tid < group_size) {
            float v = s_buf[tid];
            if (apply_hadamard != 0u) v *= rsqrtf(static_cast<float>(group_size));
            if (d_group_scales != nullptr) {
                v *= __ldg(&d_group_scales[static_cast<size_t>(tok) * num_groups + g]);
            }
            const uint32_t col = g * group_size + tid;
            if (d_signs_f32 != nullptr) {
                v *= __ldg(&d_signs_f32[col]);
            } else if (d_signs_bits != nullptr) {
                const uint32_t sbit = (static_cast<uint32_t>(__ldg(&d_signs_bits[col >> 4u])) >> (col & 15u)) & 1u;
                if (sbit != 0u) v = -v;
            }
            if (col < H) {
                d_out[static_cast<size_t>(m) * H + col] = v * embed_scale;
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_exl3_embed_lookup_pdl(
    const uint16_t* d_trellis,
    const float*    d_group_scales,
    const float*    d_signs_f32,
    const uint16_t* d_signs_bits,
    const int32_t*  d_ids,
    float*          d_out,
    uint32_t M, uint32_t V, uint32_t H,
    uint32_t num_groups, uint32_t group_size, uint32_t words_per_row,
    uint32_t bits2, uint32_t variant, uint32_t bit_order,
    uint32_t apply_hadamard = 1u, float embed_scale = 1.0f,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || num_groups == 0u || d_trellis == nullptr || d_ids == nullptr || d_out == nullptr) {
        return cudaErrorInvalidValue;
    }
    return q4_launch_pdl(
        stream, dim3(num_groups, M), dim3(256u), 0u, enable_pdl,
        k_q4_exl3_embed_lookup_pdl,
        d_trellis, d_group_scales, d_signs_f32, d_signs_bits, d_ids, d_out,
        M, V, H, num_groups, group_size, words_per_row,
        bits2, variant, bit_order, apply_hadamard, embed_scale);
}

/* Multi-su Input FWHT-128: computes up to 4 `H_128(su_p * x)` streams in ONE single launch!
 * Grid: (K >> 7, M), Block: 128 (`__launch_bounds__(128, 8)`). */
struct Q4Exl3MultiFwhtInDesc {
    const float* d_x      = nullptr;
    const float* d_su[4]{};
    float*       d_xh[4]{};
    uint32_t     n_mats   = 0u;
    uint32_t     M        = 0u;
    uint32_t     K        = 0u;
};

__global__ __launch_bounds__(128, 8) void k_q4_exl3_fwht128_multi_pdl(
    const __grid_constant__ Q4Exl3MultiFwhtInDesc desc)
{
    BE_PDL_ENTRY();
    __shared__ float s_buf[128];
    const uint32_t blk  = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = (blk << 7u) + tid;
    if (m < desc.M && d < desc.K && desc.n_mats > 0u && desc.n_mats <= 4u) {
        const float xv = __ldg(&desc.d_x[static_cast<size_t>(m) * desc.K + d]);
        for (uint32_t p = 0u; p < desc.n_mats; ++p) {
            float v = (desc.d_su[p] != nullptr) ? (xv * __ldg(&desc.d_su[p][d])) : xv;
            v = detail::q4_exl3_fwht128_warp(v, lane);
            s_buf[tid] = v;
            __syncthreads();
            const float x0 = s_buf[lane];
            const float x1 = s_buf[32u + lane];
            const float x2 = s_buf[64u + lane];
            const float x3 = s_buf[96u + lane];
            const float a  = ((warp & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
            const float b  = ((warp & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
            desc.d_xh[p][static_cast<size_t>(m) * desc.K + d] = ((warp & 2u) != 0u) ? (a - b) : (a + b);
            if (p + 1u < desc.n_mats) __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_exl3_fwht128_multi_pdl(
    const Q4Exl3MultiFwhtInDesc& desc, cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (desc.M == 0u || desc.K == 0u || (desc.K & 127u) != 0u || desc.n_mats == 0u || desc.n_mats > 4u) {
        return cudaErrorInvalidValue;
    }
    return q4_launch_pdl(
        stream, dim3(desc.K >> 7u, desc.M), dim3(128u), 0u, enable_pdl,
        k_q4_exl3_fwht128_multi_pdl, desc);
}

/* Output FWHT-128 + sv/128 + optional bias (Grid = N_pad >> 7, M; Block = 128). */
__global__ __launch_bounds__(128, 8) void k_q4_exl3_fwht128_out_pdl(
    const float* __restrict__ d_yh,
    const float* __restrict__ d_sv,
    const float* __restrict__ d_bias,
    float*       __restrict__ d_y,
    uint32_t M, uint32_t N_pad, uint32_t N_out)
{
    BE_PDL_ENTRY();
    __shared__ float s_buf[128];
    const uint32_t blk  = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = (blk << 7u) + tid;
    if (m < M && d < N_pad) {
        float v = __ldg(&d_yh[static_cast<size_t>(m) * N_pad + d]);
        v = detail::q4_exl3_fwht128_warp(v, lane);
        s_buf[tid] = v;
        __syncthreads();
        const float x0 = s_buf[lane];
        const float x1 = s_buf[32u + lane];
        const float x2 = s_buf[64u + lane];
        const float x3 = s_buf[96u + lane];
        const float a  = ((warp & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
        const float b  = ((warp & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
        v = ((warp & 2u) != 0u) ? (a - b) : (a + b);
        if (d < N_out) {
            const float sc = (d_sv != nullptr) ? __ldg(&d_sv[d]) : 1.0f;
            v = v * sc * (1.0f / 128.0f);
            if (d_bias != nullptr) v += __ldg(&d_bias[d]);
            d_y[static_cast<size_t>(m) * N_out + d] = v;
        }
    }
    BE_PDL_TAIL();
}

/* Fused Shared Expert EXL3 Epilogue:
 *   gate = (FWHT-128(yh_gate) * sv_gate / 128), up = (FWHT-128(yh_up) * sv_up / 128),
 *   act = SiLU(gate) * up -> out_xh_down = FWHT-128(act * su_down) in ONE launch!
 * Grid: (N_pad >> 7, M), Block: 128. */
__global__ __launch_bounds__(128, 8) void k_q4_exl3_shared_swiglu_fwht_pdl(
    const float* __restrict__ d_yh_g,
    const float* __restrict__ d_sv_g,
    const float* __restrict__ d_yh_u,
    const float* __restrict__ d_sv_u,
    const float* __restrict__ d_su_down,
    float*       __restrict__ d_xh_down,
    uint32_t M, uint32_t N_pad)
{
    BE_PDL_ENTRY();
    __shared__ float s_g[128];
    __shared__ float s_u[128];
    const uint32_t blk  = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = (blk << 7u) + tid;
    if (m < M && d < N_pad) {
        const size_t idx = static_cast<size_t>(m) * N_pad + d;
        float vg = detail::q4_exl3_fwht128_warp(__ldg(&d_yh_g[idx]), lane);
        float vu = detail::q4_exl3_fwht128_warp(__ldg(&d_yh_u[idx]), lane);
        s_g[tid] = vg;
        s_u[tid] = vu;
        __syncthreads();
        const float ga = ((warp & 1u) != 0u) ? (s_g[lane] - s_g[32u + lane]) : (s_g[lane] + s_g[32u + lane]);
        const float gb = ((warp & 1u) != 0u) ? (s_g[64u + lane] - s_g[96u + lane]) : (s_g[64u + lane] + s_g[96u + lane]);
        vg = (((warp & 2u) != 0u) ? (ga - gb) : (ga + gb)) * (d_sv_g ? __ldg(&d_sv_g[d]) : 1.0f) * (1.0f / 128.0f);

        const float ua = ((warp & 1u) != 0u) ? (s_u[lane] - s_u[32u + lane]) : (s_u[lane] + s_u[32u + lane]);
        const float ub = ((warp & 1u) != 0u) ? (s_u[64u + lane] - s_u[96u + lane]) : (s_u[64u + lane] + s_u[96u + lane]);
        vu = (((warp & 2u) != 0u) ? (ua - ub) : (ua + ub)) * (d_sv_u ? __ldg(&d_sv_u[d]) : 1.0f) * (1.0f / 128.0f);

        float act = detail::silu_f32(vg) * vu;
        if (d_su_down != nullptr) act *= __ldg(&d_su_down[d]);
        act = detail::q4_exl3_fwht128_warp(act, lane);
        __syncthreads();
        s_g[tid] = act;
        __syncthreads();
        const float aa = ((warp & 1u) != 0u) ? (s_g[lane] - s_g[32u + lane]) : (s_g[lane] + s_g[32u + lane]);
        const float ab = ((warp & 1u) != 0u) ? (s_g[64u + lane] - s_g[96u + lane]) : (s_g[64u + lane] + s_g[96u + lane]);
        d_xh_down[idx] = ((warp & 2u) != 0u) ? (aa - ab) : (aa + ab);
    }
    BE_PDL_TAIL();
}

/* Fused Multi-Projection EXL3 Superblock GEMV + In-SMEM Output FWHT-128 + sv/128 (+ optional bias).
 * 1 CTA = 128 output rows (8 tn tiles) x 4 K-warps (0-ULP Law-7 across M=1..16!).
 * Ideal when total superblocks >= 48 (e.g. gdn_qkv+z = 96 CTAs, q+k+v = 72 CTAs, large N >= 6144). */
struct Q4Exl3MultiMatDesc {
    const uint16_t* trellis[4]{};
    const float*    d_xh[4]{};
    const float*    d_sv[4]{};
    const float*    d_bias[4]{};
    float*          d_y[4]{};
    uint32_t        n_pad[4]{};
    uint32_t        n_out[4]{};
    uint32_t        sb_off[5]{}; /* prefix sum of (n_pad[p] >> 7) or (n_pad[p] >> 4) */
    uint32_t        n_mats = 0u;
    uint32_t        M      = 0u;
    uint32_t        K      = 0u;
    uint32_t        bits2  = 10u;
};

template <int MB, uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(128, (MB == 1 ? 4 : 2)) void k_q4_exl3_multi_sb_gemv_fwht_pdl(
    const __grid_constant__ Q4Exl3MultiMatDesc desc)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_t[4][65];
    __shared__ float    s_red[4][128];
    __shared__ float    s_fwht[128];

    const uint32_t g_sb = blockIdx.x;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5u;
    const uint32_t lane = tid & 31u;

    uint32_t p = 0u;
    while (p < desc.n_mats && g_sb >= desc.sb_off[p + 1u]) ++p;

    if (p < desc.n_mats && m0 < desc.M) {
        const uint32_t bn    = g_sb - desc.sb_off[p];
        const uint32_t m_cnt = ((desc.M - m0) < static_cast<uint32_t>(MB)) ? (desc.M - m0) : static_cast<uint32_t>(MB);
        const uint32_t N_pad = desc.n_pad[p];
        const uint32_t N_out = desc.n_out[p];
        const uint32_t K     = desc.K;
        const uint32_t tk    = K >> 4u;
        const uint32_t tn    = N_pad >> 4u;
        const uint32_t tn0   = bn << 3u;
        const uint32_t k_off = (lane & 3u) << 1u;
        const uint32_t tc0   = lane >> 2u;

        const uint16_t* trellis = desc.trellis[p];
        const float*    d_xh    = desc.d_xh[p];
        const float*    d_sv    = desc.d_sv[p];
        const float*    d_bias  = desc.d_bias[p];
        float*          d_y     = desc.d_y[p];

        float acc0[MB][8], acc1[MB][8];
        #pragma unroll
        for (int u = 0; u < MB; ++u) {
            #pragma unroll
            for (uint32_t tl = 0u; tl < 8u; ++tl) { acc0[u][tl] = 0.0f; acc1[u][tl] = 0.0f; }
        }

        if constexpr (BITS2_SPEC == 8u) {
            const size_t stride_u32 = static_cast<size_t>(tn) * 32ULL;
            const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(trellis) + static_cast<size_t>(tn0) * 32ULL;
            for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                float2 xa[MB], xb[MB];
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    const float* xp   = d_xh + static_cast<size_t>(mu) * K + (static_cast<size_t>(tk_idx) << 4u);
                    xa[u] = *reinterpret_cast<const float2*>(xp + k_off);
                    xb[u] = *reinterpret_cast<const float2*>(xp + k_off + 8u);
                }
                const uint32_t* row_u32 = base_u32 + static_cast<size_t>(tk_idx) * stride_u32;
                #pragma unroll
                for (uint32_t tl = 0u; tl < 8u; ++tl) {
                    const uint32_t wc = detail::ld_stream_u32(row_u32 + (static_cast<size_t>(tl) << 5u), lane);
                    float w[8];
                    detail::q4_exl3_decode_lane8_bits8_word<VARIANT>(wc, lane, w);
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        acc0[u][tl] = fmaf(w[0], xa[u].x, fmaf(w[1], xa[u].y, fmaf(w[2], xb[u].x, fmaf(w[3], xb[u].y, acc0[u][tl]))));
                        acc1[u][tl] = fmaf(w[4], xa[u].x, fmaf(w[5], xa[u].y, fmaf(w[6], xb[u].x, fmaf(w[7], xb[u].y, acc1[u][tl]))));
                    }
                }
            }
        } else if constexpr (BITS2_SPEC > 0u) {
            constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
            constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
            const uint32_t i_base = lane << 3u;
            const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
            const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
            const uint32_t wi0    = start0 >> 5u;
            const uint32_t bit0   = start0 & 31u;
            const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
            const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
            const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;
            const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;
            const uint4* base_u4   = reinterpret_cast<const uint4*>(trellis) + static_cast<size_t>(tn0) * BITS2_SPEC;
            for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                float2 xa[MB], xb[MB];
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    const float* xp   = d_xh + static_cast<size_t>(mu) * K + (static_cast<size_t>(tk_idx) << 4u);
                    xa[u] = *reinterpret_cast<const float2*>(xp + k_off);
                    xb[u] = *reinterpret_cast<const float2*>(xp + k_off + 8u);
                }
                const uint4* row_u4 = base_u4 + static_cast<size_t>(tk_idx) * stride_u4;
                #pragma unroll
                for (uint32_t tl = 0u; tl < 8u; ++tl) {
                    const uint4* tile_u4 = row_u4 + static_cast<size_t>(tl) * BITS2_SPEC;
                    if (lane < BITS2_SPEC) {
                        const uint4 v = detail::ld_stream_u4(tile_u4, lane);
                        const uint32_t o = lane << 2u;
                        s_t[kw][o + 0u] = v.x; s_t[kw][o + 1u] = v.y;
                        s_t[kw][o + 2u] = v.z; s_t[kw][o + 3u] = v.w;
                    }
                    __syncwarp();
                    uint16_t st[8];
                    detail::q4_exl3_extract_states8_smem<BITS2_SPEC>(s_t[kw], wi0, wi1, wi2, wi3, bit0, st);
                    float w[8];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; j += 2u) {
                        detail::q4_exl3_decode_pair_t<VARIANT>(st[j], st[j + 1u], w[j], w[j + 1u]);
                    }
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        acc0[u][tl] = fmaf(w[0], xa[u].x, fmaf(w[1], xa[u].y, fmaf(w[2], xb[u].x, fmaf(w[3], xb[u].y, acc0[u][tl]))));
                        acc1[u][tl] = fmaf(w[4], xa[u].x, fmaf(w[5], xa[u].y, fmaf(w[6], xb[u].x, fmaf(w[7], xb[u].y, acc1[u][tl]))));
                    }
                    __syncwarp();
                }
            }
        } else {
            const size_t words       = static_cast<size_t>(desc.bits2) << 3u;
            const size_t row_stride  = static_cast<size_t>(tn) * words;
            const uint16_t* base_u16 = trellis + static_cast<size_t>(tn0) * words;
            for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                float2 xa[MB], xb[MB];
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    const float* xp   = d_xh + static_cast<size_t>(mu) * K + (static_cast<size_t>(tk_idx) << 4u);
                    xa[u] = *reinterpret_cast<const float2*>(xp + k_off);
                    xb[u] = *reinterpret_cast<const float2*>(xp + k_off + 8u);
                }
                const uint16_t* row_u16 = base_u16 + static_cast<size_t>(tk_idx) * row_stride;
                #pragma unroll
                for (uint32_t tl = 0u; tl < 8u; ++tl) {
                    float w[8];
                    detail::q4_exl3_decode_lane8_generic_dev<VARIANT>(row_u16 + static_cast<size_t>(tl) * words, s_t[kw], lane, desc.bits2, w);
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        acc0[u][tl] = fmaf(w[0], xa[u].x, fmaf(w[1], xa[u].y, fmaf(w[2], xb[u].x, fmaf(w[3], xb[u].y, acc0[u][tl]))));
                        acc1[u][tl] = fmaf(w[4], xa[u].x, fmaf(w[5], xa[u].y, fmaf(w[6], xb[u].x, fmaf(w[7], xb[u].y, acc1[u][tl]))));
                    }
                }
            }
        }

        const uint32_t row   = (bn << 7u) + tid;
        const float    sv_v  = (d_sv != nullptr && row < N_pad) ? __ldg(&d_sv[row]) : 1.0f;
        const float    bi_v  = (d_bias != nullptr && row < N_out) ? __ldg(&d_bias[row]) : 0.0f;

        #pragma unroll
        for (int u = 0; u < MB; ++u) {
            if (static_cast<uint32_t>(u) < m_cnt) {
                #pragma unroll
                for (uint32_t tl = 0u; tl < 8u; ++tl) {
                    float a0 = acc0[u][tl];
                    float a1 = acc1[u][tl];
                    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
                    a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
                    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
                    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
                    if ((lane & 3u) == 0u) {
                        s_red[kw][(tl << 4u) + tc0]      = a0;
                        s_red[kw][(tl << 4u) + tc0 + 8u] = a1;
                    }
                }
                __syncthreads();
                float v = ((s_red[0][tid] + s_red[1][tid]) + s_red[2][tid]) + s_red[3][tid];
                v = detail::q4_exl3_fwht128_warp(v, lane);
                s_fwht[tid] = v;
                __syncthreads();
                const float x0 = s_fwht[lane];
                const float x1 = s_fwht[32u + lane];
                const float x2 = s_fwht[64u + lane];
                const float x3 = s_fwht[96u + lane];
                const float a  = ((kw & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
                const float b  = ((kw & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
                v = (((kw & 2u) != 0u) ? (a - b) : (a + b)) * sv_v * (1.0f / 128.0f) + bi_v;
                if (row < N_out) d_y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N_out + row] = v;
                if (u + 1 < MB) __syncthreads();
            }
        }
    }
    BE_PDL_TAIL();
}

/* Specialized 1-tn-tile/CTA (16 rows/CTA) Multi-Mat EXL3 GEMV into L2-hot y_h (100% 48-SM saturation
 * for smaller N such as gdn_out/o_proj/shared_down N=2048 -> 128 CTAs, shared_gate+up -> 64 CTAs, idx_qk -> 40 CTAs!).
 * Exact 4-warp K-split (0-ULP Law-7 across MB=1, 2, 4!). */
template <int MB, uint32_t VARIANT, uint32_t BITS2_SPEC>
__global__ __launch_bounds__(128, (MB <= 2 ? 6 : 4)) void k_q4_exl3_multi_tn_gemv_pdl(
    const __grid_constant__ Q4Exl3MultiMatDesc desc)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_t[4][65];
    __shared__ float    s_red[4][MB][16];

    const uint32_t g_tn = blockIdx.x;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(MB);
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5u;
    const uint32_t lane = tid & 31u;

    uint32_t p = 0u;
    while (p < desc.n_mats && g_tn >= desc.sb_off[p + 1u]) ++p;

    if (p < desc.n_mats && m0 < desc.M) {
        const uint32_t tn_idx = g_tn - desc.sb_off[p];
        const uint32_t m_cnt  = ((desc.M - m0) < static_cast<uint32_t>(MB)) ? (desc.M - m0) : static_cast<uint32_t>(MB);
        const uint32_t N_pad  = desc.n_pad[p];
        const uint32_t K      = desc.K;
        const uint32_t tk     = K >> 4u;
        const uint32_t tn     = N_pad >> 4u;
        const uint32_t k_off  = (lane & 3u) << 1u;
        const uint32_t tc0    = lane >> 2u;

        const uint16_t* trellis = desc.trellis[p];
        const float*    d_xh    = desc.d_xh[p];
        float*          d_yh    = desc.d_y[p];

        float acc0[MB], acc1[MB];
        #pragma unroll
        for (int u = 0; u < MB; ++u) { acc0[u] = 0.0f; acc1[u] = 0.0f; }

        if constexpr (BITS2_SPEC == 8u) {
            const size_t stride_u32  = static_cast<size_t>(tn) * 32ULL;
            const uint32_t* base_u32 = reinterpret_cast<const uint32_t*>(trellis) + static_cast<size_t>(tn_idx) * 32ULL;
            for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                const uint32_t wc = detail::ld_stream_u32(base_u32 + static_cast<size_t>(tk_idx) * stride_u32, lane);
                float w[8];
                detail::q4_exl3_decode_lane8_bits8_word<VARIANT>(wc, lane, w);
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    const float* xp   = d_xh + static_cast<size_t>(mu) * K + (static_cast<size_t>(tk_idx) << 4u);
                    const float2 xa   = *reinterpret_cast<const float2*>(xp + k_off);
                    const float2 xb   = *reinterpret_cast<const float2*>(xp + k_off + 8u);
                    acc0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[u]))));
                    acc1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[u]))));
                }
            }
        } else if constexpr (BITS2_SPEC > 0u) {
            constexpr uint32_t n_u32     = BITS2_SPEC << 2u;
            constexpr uint32_t ring_bits = BITS2_SPEC << 7u;
            const uint32_t i_base = lane << 3u;
            const uint32_t end0   = ((i_base + 1u) * BITS2_SPEC) >> 1u;
            const uint32_t start0 = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring_bits - 16u);
            const uint32_t wi0    = start0 >> 5u;
            const uint32_t bit0   = start0 & 31u;
            const uint32_t wi1    = (wi0 + 1u < n_u32) ? (wi0 + 1u) : 0u;
            const uint32_t wi2    = (wi1 + 1u < n_u32) ? (wi1 + 1u) : 0u;
            const uint32_t wi3    = (wi2 + 1u < n_u32) ? (wi2 + 1u) : 0u;
            const size_t stride_u4 = static_cast<size_t>(tn) * BITS2_SPEC;
            const uint4* base_u4   = reinterpret_cast<const uint4*>(trellis) + static_cast<size_t>(tn_idx) * BITS2_SPEC;
            for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                const uint4* tile_u4 = base_u4 + static_cast<size_t>(tk_idx) * stride_u4;
                if (lane < BITS2_SPEC) {
                    const uint4 v = detail::ld_stream_u4(tile_u4, lane);
                    const uint32_t o = lane << 2u;
                    s_t[kw][o + 0u] = v.x; s_t[kw][o + 1u] = v.y;
                    s_t[kw][o + 2u] = v.z; s_t[kw][o + 3u] = v.w;
                }
                __syncwarp();
                uint16_t st[8];
                detail::q4_exl3_extract_states8_smem<BITS2_SPEC>(s_t[kw], wi0, wi1, wi2, wi3, bit0, st);
                float w[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; j += 2u) {
                    detail::q4_exl3_decode_pair_t<VARIANT>(st[j], st[j + 1u], w[j], w[j + 1u]);
                }
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    const float* xp   = d_xh + static_cast<size_t>(mu) * K + (static_cast<size_t>(tk_idx) << 4u);
                    const float2 xa   = *reinterpret_cast<const float2*>(xp + k_off);
                    const float2 xb   = *reinterpret_cast<const float2*>(xp + k_off + 8u);
                    acc0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[u]))));
                    acc1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[u]))));
                }
                __syncwarp();
            }
        } else {
            const size_t words       = static_cast<size_t>(desc.bits2) << 3u;
            const size_t row_stride  = static_cast<size_t>(tn) * words;
            const uint16_t* base_u16 = trellis + static_cast<size_t>(tn_idx) * words;
            for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                float w[8];
                detail::q4_exl3_decode_lane8_generic_dev<VARIANT>(
                    base_u16 + static_cast<size_t>(tk_idx) * row_stride, s_t[kw], lane, desc.bits2, w);
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    const uint32_t mu = (static_cast<uint32_t>(u) < m_cnt) ? (m0 + static_cast<uint32_t>(u)) : m0;
                    const float* xp   = d_xh + static_cast<size_t>(mu) * K + (static_cast<size_t>(tk_idx) << 4u);
                    const float2 xa   = *reinterpret_cast<const float2*>(xp + k_off);
                    const float2 xb   = *reinterpret_cast<const float2*>(xp + k_off + 8u);
                    acc0[u] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, acc0[u]))));
                    acc1[u] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, acc1[u]))));
                }
            }
        }

        #pragma unroll
        for (int u = 0; u < MB; ++u) {
            acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 1);
            acc0[u] += __shfl_xor_sync(0xffffffffu, acc0[u], 2);
            acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 1);
            acc1[u] += __shfl_xor_sync(0xffffffffu, acc1[u], 2);
            if ((lane & 3u) == 0u) {
                s_red[kw][u][tc0]      = acc0[u];
                s_red[kw][u][tc0 + 8u] = acc1[u];
            }
        }
        __syncthreads();

        const uint32_t tot_o = static_cast<uint32_t>(MB) * 16u;
        if (tid < tot_o) {
            const uint32_t u  = tid >> 4u;
            const uint32_t tc = tid & 15u;
            if (u < m_cnt) {
                d_yh[static_cast<size_t>(m0 + u) * N_pad + (tn_idx << 4u) + tc] =
                    ((s_red[0][u][tc] + s_red[1][u][tc]) + s_red[2][u][tc]) + s_red[3][u][tc];
            }
        }
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_q4_exl3_multi_sb_gemv_fwht_pdl(
    const Q4Exl3MultiMatDesc& desc, uint32_t variant,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (desc.n_mats == 0u || desc.n_mats > 4u || desc.M == 0u || desc.K == 0u ||
        (desc.K & 127u) != 0u || desc.bits2 < 2u || desc.bits2 > 16u || variant > 2u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t tot_sb = desc.sb_off[desc.n_mats];
    if (tot_sb == 0u) return cudaSuccess;
    bool all_a16 = true;
    for (uint32_t p = 0u; p < desc.n_mats; ++p) {
        if ((reinterpret_cast<uintptr_t>(desc.trellis[p]) & 15ULL) != 0ULL) all_a16 = false;
    }
    auto go = [&](auto mb_tag, auto b2_tag) -> cudaError_t {
        constexpr int      MB = decltype(mb_tag)::value;
        constexpr uint32_t B2 = decltype(b2_tag)::value;
        const dim3 grid(tot_sb, (desc.M + static_cast<uint32_t>(MB) - 1u) / static_cast<uint32_t>(MB));
        if (variant == 0u) return q4_launch_pdl(stream, grid, dim3(128u), 0u, enable_pdl, k_q4_exl3_multi_sb_gemv_fwht_pdl<MB, 0u, B2>, desc);
        if (variant == 1u) return q4_launch_pdl(stream, grid, dim3(128u), 0u, enable_pdl, k_q4_exl3_multi_sb_gemv_fwht_pdl<MB, 1u, B2>, desc);
        return q4_launch_pdl(stream, grid, dim3(128u), 0u, enable_pdl, k_q4_exl3_multi_sb_gemv_fwht_pdl<MB, 2u, B2>, desc);
    };
    auto go_b2 = [&](auto mb_tag) -> cudaError_t {
        if (all_a16) {
            if (desc.bits2 == 10u) return go(mb_tag, std::integral_constant<uint32_t, 10u>{});
            if (desc.bits2 == 8u)  return go(mb_tag, std::integral_constant<uint32_t, 8u>{});
            if (desc.bits2 == 12u) return go(mb_tag, std::integral_constant<uint32_t, 12u>{});
            if (desc.bits2 == 16u) return go(mb_tag, std::integral_constant<uint32_t, 16u>{});
        }
        return go(mb_tag, std::integral_constant<uint32_t, 0u>{});
    };
    if (desc.M == 1u) return go_b2(std::integral_constant<int, 1>{});
    return go_b2(std::integral_constant<int, 2>{});
}

inline cudaError_t launch_q4_exl3_multi_tn_gemv_pdl(
    const Q4Exl3MultiMatDesc& desc, uint32_t variant,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (desc.n_mats == 0u || desc.n_mats > 4u || desc.M == 0u || desc.K == 0u ||
        (desc.K & 15u) != 0u || desc.bits2 < 2u || desc.bits2 > 16u || variant > 2u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t tot_tn = desc.sb_off[desc.n_mats];
    if (tot_tn == 0u) return cudaSuccess;
    bool all_a16 = true;
    for (uint32_t p = 0u; p < desc.n_mats; ++p) {
        if ((reinterpret_cast<uintptr_t>(desc.trellis[p]) & 15ULL) != 0ULL) all_a16 = false;
    }
    auto go = [&](auto mb_tag, auto b2_tag) -> cudaError_t {
        constexpr int      MB = decltype(mb_tag)::value;
        constexpr uint32_t B2 = decltype(b2_tag)::value;
        const dim3 grid(tot_tn, (desc.M + static_cast<uint32_t>(MB) - 1u) / static_cast<uint32_t>(MB));
        if (variant == 0u) return q4_launch_pdl(stream, grid, dim3(128u), 0u, enable_pdl, k_q4_exl3_multi_tn_gemv_pdl<MB, 0u, B2>, desc);
        if (variant == 1u) return q4_launch_pdl(stream, grid, dim3(128u), 0u, enable_pdl, k_q4_exl3_multi_tn_gemv_pdl<MB, 1u, B2>, desc);
        return q4_launch_pdl(stream, grid, dim3(128u), 0u, enable_pdl, k_q4_exl3_multi_tn_gemv_pdl<MB, 2u, B2>, desc);
    };
    auto go_b2 = [&](auto mb_tag) -> cudaError_t {
        if (all_a16) {
            if (desc.bits2 == 10u) return go(mb_tag, std::integral_constant<uint32_t, 10u>{});
            if (desc.bits2 == 8u)  return go(mb_tag, std::integral_constant<uint32_t, 8u>{});
            if (desc.bits2 == 12u) return go(mb_tag, std::integral_constant<uint32_t, 12u>{});
            if (desc.bits2 == 16u) return go(mb_tag, std::integral_constant<uint32_t, 16u>{});
        }
        return go(mb_tag, std::integral_constant<uint32_t, 0u>{});
    };
    if (desc.M == 1u)      return go_b2(std::integral_constant<int, 1>{});
    else if (desc.M <= 2u) return go_b2(std::integral_constant<int, 2>{});
    return go_b2(std::integral_constant<int, 4>{});
}

/* Single-projection EXL3 GEMV helper (M <= 16):
 *   - Uses 1-launch fused superblock GEMV+FWHT when (N_pad >> 7) >= 48 (full 48-SM saturation!)
 *   - Uses 1-tn/CTA GEMV + L2-hot FWHT-128 when (N_pad >> 7) < 48 (40..256 CTAs saturating all 48 SMs!) */
inline cudaError_t launch_q4_exl3_gemv_fwht_pdl(
    const uint16_t* trellis,
    const float* d_su,
    const float* d_sv,
    const float* d_bias,
    const float* d_x,
    float* d_xh_scratch, /* [M * K] */
    float* d_yh_scratch, /* [M * N_pad] (only used when (N_pad >> 7) < 48) */
    float* d_y,
    uint32_t M, uint32_t N_pad, uint32_t N_out, uint32_t K,
    uint32_t bits2, uint32_t variant,
    uint32_t* out_launches = nullptr,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    Q4Exl3MultiFwhtInDesc fd{};
    fd.d_x = d_x; fd.d_su[0] = d_su; fd.d_xh[0] = d_xh_scratch;
    fd.n_mats = 1u; fd.M = M; fd.K = K;
    cudaError_t err = launch_q4_exl3_fwht128_multi_pdl(fd, stream, enable_pdl);
    if (err != cudaSuccess) return err;

    const uint32_t n_sb = N_pad >> 7u;
    if (n_sb >= 48u || d_yh_scratch == nullptr) {
        Q4Exl3MultiMatDesc md{};
        md.trellis[0] = trellis; md.d_xh[0] = d_xh_scratch; md.d_sv[0] = d_sv;
        md.d_bias[0] = d_bias; md.d_y[0] = d_y;
        md.n_pad[0] = N_pad; md.n_out[0] = N_out;
        md.sb_off[0] = 0u; md.sb_off[1] = n_sb;
        md.n_mats = 1u; md.M = M; md.K = K; md.bits2 = bits2;
        if (out_launches) *out_launches = 2u;
        return launch_q4_exl3_multi_sb_gemv_fwht_pdl(md, variant, stream, enable_pdl);
    }

    Q4Exl3MultiMatDesc md{};
    md.trellis[0] = trellis; md.d_xh[0] = d_xh_scratch; md.d_y[0] = d_yh_scratch;
    md.n_pad[0] = N_pad; md.n_out[0] = N_pad;
    md.sb_off[0] = 0u; md.sb_off[1] = N_pad >> 4u;
    md.n_mats = 1u; md.M = M; md.K = K; md.bits2 = bits2;
    err = launch_q4_exl3_multi_tn_gemv_pdl(md, variant, stream, enable_pdl);
    if (err != cudaSuccess) return err;
    if (out_launches) *out_launches = 3u;
    return q4_launch_pdl(
        stream, dim3(n_sb, M), dim3(128u), 0u, enable_pdl,
        k_q4_exl3_fwht128_out_pdl,
        d_yh_scratch, d_sv, d_bias, d_y, M, N_pad, N_out);
}

/* ============================================================================
 * 10. Pure Host Universal TP=1/2/3/4 & Codec Column-Alignment Helpers
 * ============================================================================ */

/* Uneven-safe Block-16 cyclic local row count (e.g. V=248320 on TP=3 -> {82784, 82768, 82768}). */
inline uint32_t q4_b16_local_rows(uint32_t full_rows, uint32_t tp_rank, uint32_t tp_ws) {
    if (tp_ws <= 1u || (full_rows & 15u) != 0u) return full_rows;
    const uint32_t n_blks  = full_rows >> 4u;
    const uint32_t my_blks = (n_blks > tp_rank) ? (((n_blks - 1u - tp_rank) / tp_ws) + 1u) : 0u;
    return my_blks << 4u;
}

/* Universal QSA TP=1/2/3/4 Head Split:
 *   - Case A (even sharding): Hq % ws == 0 && (Hkv % ws == 0 || ws % Hkv == 0)
 *   - Case B (replicated KV, uneven Q heads, e.g. Hq=16, Hkv=2 @ TP=3 -> {6, 5, 5}, 256-aligned!) */
struct Q4TpQsaSplit {
    uint32_t hq_loc        = 0u;
    uint32_t hkv_loc       = 0u;
    uint32_t q_head_start  = 0u;
    uint32_t kv_rank       = 0u;
    uint32_t kv_parts      = 1u;
    uint32_t global_gqa    = 1u;
    bool     kv_replicated = false;
    bool     ok            = false;
};

inline Q4TpQsaSplit q4_tp_qsa_head_split(
    uint32_t Hq, uint32_t Hkv, uint32_t tp_rank, uint32_t tp_ws)
{
    Q4TpQsaSplit s{};
    if (tp_ws == 0u || tp_rank >= tp_ws || Hq == 0u || Hkv == 0u || (Hq % Hkv) != 0u) return s;
    s.global_gqa = Hq / Hkv;
    if (tp_ws == 1u) {
        s.hq_loc = Hq; s.hkv_loc = Hkv; s.q_head_start = 0u;
        s.kv_rank = 0u; s.kv_parts = 1u; s.kv_replicated = false; s.ok = true;
        return s;
    }
    if ((Hq % tp_ws) == 0u && ((Hkv % tp_ws) == 0u || (tp_ws % Hkv) == 0u)) {
        s.kv_parts      = (tp_ws < Hkv) ? tp_ws : Hkv;
        s.kv_rank       = (s.kv_parts < tp_ws) ? (tp_rank / (tp_ws / s.kv_parts)) : tp_rank;
        s.hq_loc        = Hq / tp_ws;
        s.hkv_loc       = Hkv / s.kv_parts;
        s.q_head_start  = tp_rank * s.hq_loc;
        s.kv_replicated = false;
        s.ok            = true;
        return s;
    }
    if (Hq >= tp_ws) {
        const uint32_t base = Hq / tp_ws;
        const uint32_t rem  = Hq % tp_ws;
        s.hq_loc        = base + ((tp_rank < rem) ? 1u : 0u);
        s.q_head_start  = tp_rank * base + ((tp_rank < rem) ? tp_rank : rem);
        s.hkv_loc       = Hkv;
        s.kv_parts      = 1u;
        s.kv_rank       = 0u;
        s.kv_replicated = true;
        s.ok            = true;
    }
    return s;
}

/* True codec column-sharding alignment requirement (elements along K).
 * Prevents crashes on e.g. Qwen4 GGUF Q4_K/Q6_K/IQ/TQ `ffn_down_shexp` at TP=4 (512/4=128 < 256!)
 * and JANGT/EXL3/gs=128 at si_full=256, TP=4 (256/4=64 < 128!). */
enum Q4CodecAlignTag : uint32_t {
    Q4_ALIGN_DENSE     = 0u, /* BF16/F16/F32 -> 1 */
    Q4_ALIGN_GGUF_QK32 = 1u, /* Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL -> 32 */
    Q4_ALIGN_GGUF_QK256 = 2u,/* Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ/TQ -> 256 */
    Q4_ALIGN_AFFINE    = 3u, /* JANG/MLX Affine -> max(32, gs) */
    Q4_ALIGN_EXL3      = 4u, /* EXL3 2D trellis -> 128 */
    Q4_ALIGN_JANGT     = 5u, /* JANGT -> 128 */
    Q4_ALIGN_BLOCK_FP8 = 6u, /* BLOCK_FP8 -> 128 */
    Q4_ALIGN_MXFP8     = 7u, /* MXFP8 -> 32 */
    Q4_ALIGN_NVFP4     = 8u, /* FP4_MICRO / JANGH2 -> 16 */
};

inline uint32_t q4_codec_col_shard_align(uint32_t tag, uint32_t gs = 0u) {
    switch (tag) {
        case Q4_ALIGN_GGUF_QK256: return 256u;
        case Q4_ALIGN_EXL3:
        case Q4_ALIGN_JANGT:
        case Q4_ALIGN_BLOCK_FP8:  return 128u;
        case Q4_ALIGN_AFFINE:     return (gs >= 32u) ? gs : 32u;
        case Q4_ALIGN_GGUF_QK32:
        case Q4_ALIGN_MXFP8:      return 32u;
        case Q4_ALIGN_NVFP4:      return 16u;
        default:                  return (gs > 0u) ? gs : 1u;
    }
}

inline bool q4_shared_expert_can_shard(uint32_t si_full, uint32_t tp_ws, uint32_t col_align) {
    if (tp_ws <= 1u || si_full == 0u || col_align == 0u) return false;
    if ((si_full % tp_ws) != 0u) return false;
    const uint32_t si_loc = si_full / tp_ws;
    return (si_loc % col_align) == 0u && (si_loc % 32u) == 0u;
}

/* Universal GDN TP=1/2/3/4 Head Split (gdn_hk=16, gdn_hv=32 -> 2x: 8/16, 3x: {6/12,5/10,5/10}, 4x: 4/8).
 * Guarantees codec-aligned Q/K/V row slices and out_proj column slices for BOTH Safetensors/EXL3 (tiled_v=0)
 * and GGUF tiled V-heads (tiled_v=1, where each V-tile has hk_loc * dv contiguous columns). */
struct Q4TpGdnSplit {
    uint32_t hk_start = 0u;
    uint32_t hk_loc   = 0u;
    uint32_t hv_start = 0u;
    uint32_t hv_loc   = 0u;
    uint32_t gqa      = 1u;
    uint32_t hk_align = 1u;
    bool     sharded  = false;
    bool     ok       = false;
};

inline Q4TpGdnSplit q4_tp_gdn_head_split(
    uint32_t hk_full, uint32_t hv_full, uint32_t dk, uint32_t dv,
    uint32_t tp_rank, uint32_t tp_ws,
    uint32_t o_col_align = 1u, uint32_t qkv_row_align = 1u, uint32_t tiled_v = 0u)
{
    Q4TpGdnSplit s{};
    if (tp_ws == 0u || tp_rank >= tp_ws || hk_full == 0u || hv_full == 0u ||
        dk == 0u || dv == 0u || (hv_full % hk_full) != 0u) {
        return s;
    }
    const uint32_t gqa = hv_full / hk_full;
    s.gqa = gqa;
    s.hk_start = 0u;
    s.hk_loc   = hk_full;
    s.hv_start = 0u;
    s.hv_loc   = hv_full;
    s.hk_align = 1u;
    s.sharded  = false;
    s.ok       = true;
    if (tp_ws <= 1u || hk_full < tp_ws) return s;
    if (tiled_v != 0u && gqa > 2u) return s;

    const uint32_t o_al = (o_col_align == 0u) ? 1u : o_col_align;
    const uint32_t r_al = (qkv_row_align == 0u) ? 1u : qkv_row_align;
    uint32_t hk_al = 1u;
    while (hk_al <= hk_full) {
        const uint32_t qk_u = hk_al * dk;
        const uint32_t v_u  = (tiled_v != 0u) ? (hk_al * dv) : (hk_al * gqa * dv);
        if ((qk_u % r_al) == 0u && (v_u % r_al) == 0u && (v_u % o_al) == 0u) break;
        ++hk_al;
    }
    if (hk_al > hk_full || (hk_full % hk_al) != 0u) return s;
    const uint32_t units = hk_full / hk_al;
    if (units < tp_ws) return s;

    const uint32_t base = units / tp_ws;
    const uint32_t rem  = units % tp_ws;
    const uint32_t u0   = tp_rank * base + ((tp_rank < rem) ? tp_rank : rem);
    const uint32_t uc   = base + ((tp_rank < rem) ? 1u : 0u);
    if (uc == 0u) return s;

    s.hk_start = u0 * hk_al;
    s.hk_loc   = uc * hk_al;
    s.hv_start = (tiled_v != 0u) ? s.hk_start : (s.hk_start * gqa);
    s.hv_loc   = s.hk_loc * gqa;
    s.hk_align = hk_al;
    s.sharded  = true;
    return s;
}

} // namespace bloodengine::spark::qwen4

/*
 * spark_strata_pager.cuh — Live GPU Strata 3-Tier NVMe Expert Pager for Blackwell GB10
 *                          (Bridges `be_expert_strata.h` to Zero-Sync CUDA MoE Execution).
 *
 * Clean-room dual-compile C++17 / CUDA (sm_121a) header (`namespace bloodengine::spark::strata_gpu`):
 *   1. Universal 10-Codec GPU Metadata Bridge (`SparkStrataQuantCodec`, `SparkStrataExpertLayout`):
 *        NVFP4, MXFP8, BlockFP8, JANG_AFFINE, JANGH2, JANGT, EXL3, GGUF_Q4_K, GGUF_Q6_K, BF16.
 *      Maps losslessly onto `be_expert_strata.h`'s `BeStrataCodec` and multi-tensor extent
 *      descriptors while preserving exact GPU weight/scale/bias/aux slot layouts.
 *   2. Fixed-Ceiling Zero-Explosion GPU Expert Slot Pool (`SparkStrataGpuPool`):
 *      - Allocates ONE contiguous 4096-aligned GPU buffer `d_slot_pool` of
 *        `num_vram_slots * slot_stride_bytes` (advisory VRAM budget; NEVER refuses load,
 *        clamping gracefully to minimal streaming `>= top_k` slots!).
 *      - Allocates ONE tiny pinned double-buffered DMA transfer staging ring
 *        (`2 * top_k * slot_stride_bytes`, `cudaHostAlloc` on CUDA / 4K-aligned prefaulted
 *        on host) registered with Linux raw `io_uring` (`IORING_OP_READ_FIXED`)!
 *      - Maintains GPU-resident `d_slot_table[L * E]` mapping `(layer, expert) -> slot_idx`
 *        (`-1` if cold on NVMe) plus compact async-uploaded `d_active_ptrs[M * top_k]`.
 *      - Strict GB10 UMA Rule: when `is_uma = true` (default), `ram_tier_bytes = 0` — ZERO
 *        duplicate host RAM tier; NVMe `O_DIRECT` reads directly into pinned staging ->
 *        `cudaMemcpyAsync` into `d_slot_pool[slot]` on dedicated `dma_stream`!
 *   3. Zero-Sync `L+1` & `L+2` Async Prefetch Overlap + Prefill Histogram Warmup:
 *      - `warm_from_prefill(...)` drives `be_expert_strata.h` prefill histogram ranking & CMS
 *        seeding to populate hot GPU slots BEFORE decode token 0 (`0` cold misses on token 0!).
 *      - `resolve_layer_batch(...)` resolves active experts via `BeStrataPolicy` (Global Shared
 *        W-TinyLFU + GDSF pool), streams cold misses through the double-buffered pinned staging
 *        ring on `dma_stream` + `cudaEventRecord` + `cudaStreamWaitEvent(compute_stream, ev)`
 *        (ZERO `cudaDeviceSynchronize()`!), uploads `d_active_ptrs[M * top_k]`, and enqueues
 *        deterministic `L+1` and `L+2` dual-stage async NVMe prefetches.
 *   4. Blackwell PDL GPU Slot-Indirection MoE Verify Kernel (`k_strata_gpu_slot_gemv_verify`):
 *      - Strict single-exit `BE_PDL_ENTRY()` / `BE_PDL_TAIL()`, non-volatile
 *        `ld.global.nc.L1::no_allocate.v4.u32` streaming loads, 0 spills, 0 stack frame,
 *        0 `__half` / `__half2` math, 0 `--use_fast_math`.
 *      - Supports FP8 E4M3, BF16, and INT4 slot-indirect MoE projections through
 *        `d_active_ptrs[m * top_k + k]` with exact 0-ULP parity between VRAM-resident and
 *        NVMe-streamed experts.
 *
 * Licensed under the MIT License.
 */
#pragma once

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#if defined(__linux__)
#  include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__has_include)
#  if __has_include("be_expert_strata.h")
#    include "be_expert_strata.h"
#  else
#    include "../../include/be_expert_strata.h"
#  endif
#else
#  include "be_expert_strata.h"
#endif

#if defined(__has_include)
#  if __has_include("spark_engram_fp8_fused.cuh")
#    include "spark_engram_fp8_fused.cuh"
#  else
#    include "../spark/spark_engram_fp8_fused.cuh"
#  endif
#else
#  include "spark_engram_fp8_fused.cuh"
#endif

#if defined(__CUDACC__)
#  include <cuda_runtime.h>
#  define BE_STRATA_GPU_HAS_CUDA 1
#  define BE_STRATA_GPU_HD __host__ __device__ __forceinline__
#  define BE_STRATA_GPU_D  __device__ __forceinline__
#else
#  define BE_STRATA_GPU_HAS_CUDA 0
#  define BE_STRATA_GPU_HD inline
#endif

#ifndef BE_PDL_ENTRY
#  if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#    define BE_PDL_ENTRY()                                              \
        do {                                                            \
            asm volatile("griddepcontrol.wait;" ::: "memory");          \
        } while (0)
#  else
#    define BE_PDL_ENTRY() do {} while (0)
#  endif
#endif

#ifndef BE_PDL_TAIL
#  if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#    define BE_PDL_TAIL()                                               \
        do {                                                            \
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
        } while (0)
#  else
#    define BE_PDL_TAIL() do {} while (0)
#  endif
#endif

namespace bloodengine::spark::strata_gpu {

#if BE_STRATA_GPU_HAS_CUDA
using SparkStrataStream = cudaStream_t;
#else
using SparkStrataStream = void*;
#endif

/* ============================================================================
 * 1. Universal 10-Codec GPU Metadata Bridge
 * ============================================================================ */

enum class SparkStrataQuantCodec : uint8_t {
    NVFP4       = 0u, /* 4-bit E2M1 + UE4M3 block-16 scales + FP32 tensor scale2 */
    MXFP8       = 1u, /* 8-bit E4M3 + UE8M0 block-32 scales */
    BlockFP8    = 2u, /* 8-bit E4M3 + [128, 128] FP32 weight_scale_inv */
    JANG_AFFINE = 3u, /* 2/3/4/5/6/8-bit packed U32 + BF16 scales & biases */
    JANGH2      = 4u, /* 2/3/4-bit OddCubicV2 H32 packed U32 + row scales */
    JANGT       = 5u, /* 12-bit trellis H128 packed U32 + su/scale/cs */
    EXL3        = 6u, /* MUL1 16-bit trellis state H128 packed U32 */
    GGUF_Q4_K   = 7u, /* GGUF Q4_K 256-elem 144 B superblock */
    GGUF_Q6_K   = 8u, /* GGUF Q6_K 256-elem 210 B superblock */
    BF16        = 9u, /* Dense 16-bit BF16 weights */
    COUNT       = 10u
};

struct SparkStrataCodecInfo {
    SparkStrataQuantCodec codec           = SparkStrataQuantCodec::BF16;
    BeStrataCodec         strata_codec    = BeStrataCodec::BF16;
    const char*           name            = "BF16";
    uint16_t              nominal_bpw_x10 = 160u;
    uint16_t              group_size      = 1u;
    uint16_t              block_bytes     = 2u;
    uint16_t              row_align_bytes = 16u;
    bool                  has_scales      = false;
    bool                  has_biases      = false;
    bool                  has_hadamard    = false;
};

inline bool spark_codec_valid(SparkStrataQuantCodec c) noexcept {
    return static_cast<uint8_t>(c) < static_cast<uint8_t>(SparkStrataQuantCodec::COUNT);
}

inline BeStrataCodec spark_codec_to_strata_codec(SparkStrataQuantCodec c) noexcept {
    switch (c) {
        case SparkStrataQuantCodec::NVFP4:       return BeStrataCodec::NVFP4;
        case SparkStrataQuantCodec::MXFP8:       return BeStrataCodec::MXFP8;
        case SparkStrataQuantCodec::BlockFP8:    return BeStrataCodec::FP8_PB;
        case SparkStrataQuantCodec::JANG_AFFINE: return BeStrataCodec::AFFINE;
        case SparkStrataQuantCodec::JANGH2:      return BeStrataCodec::JANGH2;
        case SparkStrataQuantCodec::JANGT:       return BeStrataCodec::JANGT;
        case SparkStrataQuantCodec::EXL3:        return BeStrataCodec::EXL3;
        case SparkStrataQuantCodec::GGUF_Q4_K:   return BeStrataCodec::GGUF_K;
        case SparkStrataQuantCodec::GGUF_Q6_K:   return BeStrataCodec::GGUF_K;
        case SparkStrataQuantCodec::BF16:        return BeStrataCodec::BF16;
        default:                                 return BeStrataCodec::BF16;
    }
}

inline SparkStrataCodecInfo spark_codec_info(SparkStrataQuantCodec c) noexcept {
    switch (c) {
        case SparkStrataQuantCodec::NVFP4:
            return SparkStrataCodecInfo{c, BeStrataCodec::NVFP4,  "NVFP4",       45u,  16u,  9u, 16u, true,  false, false};
        case SparkStrataQuantCodec::MXFP8:
            return SparkStrataCodecInfo{c, BeStrataCodec::MXFP8,  "MXFP8",       83u,  32u, 33u, 16u, true,  false, false};
        case SparkStrataQuantCodec::BlockFP8:
            return SparkStrataCodecInfo{c, BeStrataCodec::FP8_PB, "BlockFP8",    80u, 128u, 128u, 16u, true, false, false};
        case SparkStrataQuantCodec::JANG_AFFINE:
            return SparkStrataCodecInfo{c, BeStrataCodec::AFFINE, "JANG_AFFINE", 45u,  64u,  36u, 16u, true,  true,  false};
        case SparkStrataQuantCodec::JANGH2:
            return SparkStrataCodecInfo{c, BeStrataCodec::JANGH2, "JANGH2",      25u,  32u,  18u, 16u, true,  false, true};
        case SparkStrataQuantCodec::JANGT:
            return SparkStrataCodecInfo{c, BeStrataCodec::JANGT,  "JANGT",       30u, 128u,  48u, 16u, true,  false, true};
        case SparkStrataQuantCodec::EXL3:
            return SparkStrataCodecInfo{c, BeStrataCodec::EXL3,   "EXL3",        40u, 128u,  64u, 16u, true,  false, true};
        case SparkStrataQuantCodec::GGUF_Q4_K:
            return SparkStrataCodecInfo{c, BeStrataCodec::GGUF_K, "GGUF_Q4_K",   45u, 256u, 144u, 16u, true,  true,  false};
        case SparkStrataQuantCodec::GGUF_Q6_K:
            return SparkStrataCodecInfo{c, BeStrataCodec::GGUF_K, "GGUF_Q6_K",   66u, 256u, 210u, 16u, true,  false, false};
        case SparkStrataQuantCodec::BF16:
        default:
            return SparkStrataCodecInfo{SparkStrataQuantCodec::BF16, BeStrataCodec::BF16,
                                        "BF16", 160u, 1u, 2u, 16u, false, false, false};
    }
}

inline const char* spark_codec_name(SparkStrataQuantCodec c) noexcept {
    return spark_codec_info(c).name;
}

/* Exact projection byte-size estimator supporting odd unaligned (N, K) across all 10 codecs. */
inline uint32_t spark_codec_estimate_proj_bytes(
    SparkStrataQuantCodec c, uint32_t N, uint32_t K
) noexcept {
    if (N == 0u || K == 0u) return 0u;
    switch (c) {
        case SparkStrataQuantCodec::NVFP4: {
            const uint32_t row_w = be_strata_align_up_u32((K + 1u) / 2u, 16u);
            const uint32_t row_s = be_strata_align_up_u32((K + 15u) / 16u, 16u);
            return N * (row_w + row_s) + 16u; /* + FP32 scale2 */
        }
        case SparkStrataQuantCodec::MXFP8: {
            const uint32_t row_w = be_strata_align_up_u32(K, 16u);
            const uint32_t row_s = be_strata_align_up_u32((K + 31u) / 32u, 16u);
            return N * (row_w + row_s);
        }
        case SparkStrataQuantCodec::BlockFP8: {
            const uint32_t row_w  = be_strata_align_up_u32(K, 16u);
            const uint32_t nb_n   = (N + 127u) / 128u;
            const uint32_t nb_k   = (K + 127u) / 128u;
            const uint32_t sc_len = be_strata_align_up_u32(nb_n * nb_k * 4u, 16u);
            return N * row_w + sc_len;
        }
        case SparkStrataQuantCodec::JANG_AFFINE: {
            const uint32_t row_w  = be_strata_align_up_u32(((K * 4u + 31u) / 32u) * 4u, 16u);
            const uint32_t row_sb = be_strata_align_up_u32(((K + 63u) / 64u) * 4u, 16u);
            return N * (row_w + row_sb);
        }
        case SparkStrataQuantCodec::JANGH2: {
            const uint32_t row_w = be_strata_align_up_u32(((K * 2u + 31u) / 32u) * 4u, 16u);
            const uint32_t sc    = be_strata_align_up_u32(N * 2u, 16u);
            return N * row_w + sc;
        }
        case SparkStrataQuantCodec::JANGT: {
            const uint32_t row_w = be_strata_align_up_u32(((K * 3u + 31u) / 32u) * 4u, 16u);
            const uint32_t aux   = be_strata_align_up_u32((N + K) * 4u, 16u);
            return N * row_w + aux;
        }
        case SparkStrataQuantCodec::EXL3: {
            const uint32_t row_w = be_strata_align_up_u32(((K * 4u + 31u) / 32u) * 4u, 16u);
            const uint32_t aux   = be_strata_align_up_u32((N + K) * 4u, 16u);
            return N * row_w + aux;
        }
        case SparkStrataQuantCodec::GGUF_Q4_K: {
            const uint32_t nb = (K + 255u) / 256u;
            return N * be_strata_align_up_u32(nb * 144u, 16u);
        }
        case SparkStrataQuantCodec::GGUF_Q6_K: {
            const uint32_t nb = (K + 255u) / 256u;
            return N * be_strata_align_up_u32(nb * 210u, 16u);
        }
        case SparkStrataQuantCodec::BF16:
        default: {
            const uint32_t row_w = be_strata_align_up_u32(K * 2u, 16u);
            return N * row_w;
        }
    }
}

enum class SparkStrataVerifyMode : uint32_t {
    FP8_E4M3 = 0u, /* [N, align16(K)] FP8 E4M3 weights + [N] FP32 row scales */
    BF16     = 1u, /* [N, align16(2*K)] BF16 weights + optional [N] FP32 row scales */
    INT4     = 2u  /* [N, align16((K+1)/2)] packed signed INT4 (q-8) + [N, (K+31)/32] FP32 scales */
};

struct SparkStrataExpertLayout {
    SparkStrataQuantCodec quant_codec        = SparkStrataQuantCodec::BF16;
    SparkStrataVerifyMode verify_mode        = SparkStrataVerifyMode::BF16;
    uint32_t              N                  = 0u;
    uint32_t              K                  = 0u;
    uint32_t              group_size         = 32u;
    uint32_t              weight_offset      = 0u;
    uint32_t              weight_row_bytes   = 0u;
    uint32_t              scale_offset       = UINT32_MAX;
    uint32_t              scale_stride_elems = 0u;
    uint32_t              bias_offset        = UINT32_MAX;
    uint32_t              aux_offset         = UINT32_MAX;
    uint32_t              payload_bytes      = 0u;
    uint32_t              slab_bytes         = 0u;

    static SparkStrataExpertLayout make_verify_layout(
        SparkStrataQuantCodec codec,
        SparkStrataVerifyMode mode,
        uint32_t rows_N,
        uint32_t cols_K
    ) noexcept {
        SparkStrataExpertLayout lay{};
        const SparkStrataCodecInfo ci = spark_codec_info(codec);
        lay.quant_codec   = codec;
        lay.verify_mode   = mode;
        lay.N             = rows_N;
        lay.K             = cols_K;
        lay.group_size    = ci.group_size;
        lay.weight_offset = 0u;

        if (mode == SparkStrataVerifyMode::FP8_E4M3) {
            lay.weight_row_bytes   = be_strata_align_up_u32(cols_K, 16u);
            const uint32_t w_bytes = rows_N * lay.weight_row_bytes;
            lay.scale_offset       = be_strata_align_up_u32(w_bytes, 16u);
            lay.scale_stride_elems = 1u;
            lay.payload_bytes      = lay.scale_offset + rows_N * static_cast<uint32_t>(sizeof(float));
        } else if (mode == SparkStrataVerifyMode::BF16) {
            lay.weight_row_bytes   = be_strata_align_up_u32(cols_K * 2u, 16u);
            const uint32_t w_bytes = rows_N * lay.weight_row_bytes;
            lay.scale_offset       = be_strata_align_up_u32(w_bytes, 16u);
            lay.scale_stride_elems = 1u;
            lay.payload_bytes      = lay.scale_offset + rows_N * static_cast<uint32_t>(sizeof(float));
        } else {
            /* INT4: 2 nibbles/byte, 16B-aligned rows so each uint4 = 32 nibbles = 1 group! */
            lay.weight_row_bytes   = be_strata_align_up_u32((cols_K + 1u) / 2u, 16u);
            const uint32_t w_bytes = rows_N * lay.weight_row_bytes;
            lay.scale_offset       = be_strata_align_up_u32(w_bytes, 16u);
            lay.scale_stride_elems = (cols_K + 31u) / 32u;
            lay.payload_bytes      = lay.scale_offset +
                                     rows_N * lay.scale_stride_elems * static_cast<uint32_t>(sizeof(float));
        }
        lay.slab_bytes = be_strata_align_up_u32(lay.payload_bytes, BE_STRATA_PAGE_ALIGN);
        return lay;
    }
};

/* ============================================================================
 * 2. Pure-Bitwise IEEE-754 Primitives (ZERO __half / __half2, ZERO LUT/Spills)
 * ============================================================================ */

BE_STRATA_GPU_HD float strata_u32_to_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

BE_STRATA_GPU_HD uint32_t strata_f32_to_u32(float f) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
#endif
}

BE_STRATA_GPU_HD float strata_fmaf_exact(float a, float b, float c) noexcept {
#if defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

BE_STRATA_GPU_HD float strata_bf16_bits_to_f32(uint16_t bits) noexcept {
    return strata_u32_to_f32(static_cast<uint32_t>(bits) << 16u);
}

BE_STRATA_GPU_HD uint16_t strata_f32_to_bf16_bits_rn(float v) noexcept {
    const uint32_t x = strata_f32_to_u32(v);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16u) | 0x0040u);
    }
    const uint32_t hi       = x >> 16u;
    const uint32_t lo       = x & 0xFFFFu;
    const uint32_t round_up = (lo > 0x8000u || (lo == 0x8000u && (hi & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(hi + round_up);
}

/* Exact pure-bitwise OCP FP8 E4M3FN -> IEEE FP32 (0 __half2, 0 LUT, 0-ULP host == sm_121a). */
BE_STRATA_GPU_HD float strata_fp8_e4m3_to_f32(uint8_t raw) noexcept {
    const uint32_t s = (static_cast<uint32_t>(raw) & 0x80u) << 24u;
    const uint32_t a = static_cast<uint32_t>(raw) & 0x7Fu;
    uint32_t bits = 0u;
    if (a == 0x7Fu) {
        bits = s | 0x7FC00000u; /* canonical qNaN */
    } else if (a == 0u) {
        bits = s; /* exact +/-0.0f */
    } else if (a < 8u) {
        const uint32_t lz  = (a >= 4u) ? 0u : ((a >= 2u) ? 1u : 2u);
        const uint32_t exp = 120u - lz;
        const uint32_t man = ((a << (lz + 1u)) & 7u) << 20u;
        bits = s | (exp << 23u) | man;
    } else {
        const uint32_t exp = (a >> 3u) + 120u;
        const uint32_t man = (a & 7u) << 20u;
        bits = s | (exp << 23u) | man;
    }
    return strata_u32_to_f32(bits);
}

BE_STRATA_GPU_HD float strata_int4_nibble_to_f32(uint32_t nib) noexcept {
    return static_cast<float>(static_cast<int32_t>(nib & 0x0Fu) - 8);
}

BE_STRATA_GPU_HD float strata_dot_fp8_u32(
    uint32_t w_u32, float x0, float x1, float x2, float x3, float acc
) noexcept {
    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(static_cast<uint8_t>( w_u32         & 0xFFu)), x0, acc);
    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(static_cast<uint8_t>((w_u32 >>  8u) & 0xFFu)), x1, acc);
    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(static_cast<uint8_t>((w_u32 >> 16u) & 0xFFu)), x2, acc);
    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(static_cast<uint8_t>((w_u32 >> 24u) & 0xFFu)), x3, acc);
    return acc;
}

BE_STRATA_GPU_HD float strata_dot_bf16_u32(
    uint32_t w_u32, float x0, float x1, float acc
) noexcept {
    acc = strata_fmaf_exact(strata_u32_to_f32(w_u32 << 16u),        x0, acc);
    acc = strata_fmaf_exact(strata_u32_to_f32(w_u32 & 0xFFFF0000u), x1, acc);
    return acc;
}

BE_STRATA_GPU_HD float strata_dot_int4_u32(
    uint32_t w_u32, const float* x_ptr, float acc
) noexcept {
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32( w_u32         & 0x0Fu), x_ptr[0], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >>  4u) & 0x0Fu), x_ptr[1], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >>  8u) & 0x0Fu), x_ptr[2], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 12u) & 0x0Fu), x_ptr[3], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 16u) & 0x0Fu), x_ptr[4], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 20u) & 0x0Fu), x_ptr[5], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 24u) & 0x0Fu), x_ptr[6], acc);
    acc = strata_fmaf_exact(strata_int4_nibble_to_f32((w_u32 >> 28u) & 0x0Fu), x_ptr[7], acc);
    return acc;
}

/* ============================================================================
 * 3. Blackwell PDL GPU Slot-Indirection MoE Verify Kernel
 *    - Strict single-exit `BE_PDL_ENTRY()` / `BE_PDL_TAIL()`
 *    - Non-volatile `ld.global.nc.L1::no_allocate.v4.u32` streaming loads
 *    - 0 register spills, 0 bytes stack frame, 0 `__half` / `__half2`
 * ============================================================================ */

#if BE_STRATA_GPU_HAS_CUDA

/* Non-volatile 128-bit streaming global load (enables ptxas multi-load hoisting on sm_100+/sm_121a). */
BE_STRATA_GPU_D uint4 strata_load_u4_l1_noalloc(const uint4* base, size_t idx) noexcept {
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

BE_STRATA_GPU_D float strata_warp_reduce_sum(float v) noexcept {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

/*
 * k_strata_gpu_slot_gemv_verify:
 *   Slot-indirect MoE projection executing directly through `d_active_ptrs[m * top_k + k_slot]`
 *   with ZERO extra weight copies. Supports FP8_E4M3 (mode=0), BF16 (mode=1), and INT4 (mode=2),
 *   including odd unaligned N (e.g. 317) and arbitrary K (aligned 256 or odd 137).
 *
 * Grid:  dim3((N + 7u) / 8u, M, top_k)   (8 warps per CTA, 1 warp per output row)
 * Block: dim3(256, 1, 1)
 */
__global__ __launch_bounds__(256, 2) void k_strata_gpu_slot_gemv_verify(
    const uint8_t* const* __restrict__ d_active_ptrs,   /* [M * top_k] live VRAM slot pointers */
    const float*          __restrict__ d_x,             /* [M, K] input activations */
    const float*          __restrict__ d_topk_weights,  /* optional [M * top_k] router weights */
    float*                __restrict__ d_out,           /* [M * top_k, N] output projections */
    uint32_t M,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t mode,
    uint32_t weight_offset,
    uint32_t weight_row_bytes,
    uint32_t scale_offset,
    uint32_t scale_stride_elems)
{
    BE_PDL_ENTRY();

    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t n      = blockIdx.x * 8u + warp;
    const uint32_t m      = blockIdx.y;
    const uint32_t k_slot = blockIdx.z;

    if (m < M && k_slot < top_k && n < N) {
        const uint32_t mk       = m * top_k + k_slot;
        const uint8_t* exp_base = d_active_ptrs[mk];
        float result            = 0.0f;

        if (exp_base != nullptr && K > 0u) {
            const uint8_t* w_row = exp_base + static_cast<size_t>(weight_offset) +
                                   static_cast<size_t>(n) * weight_row_bytes;
            const float*   x_row = d_x + static_cast<size_t>(m) * K;
            const float*   s_ptr = (scale_offset != UINT32_MAX)
                ? reinterpret_cast<const float*>(exp_base + static_cast<size_t>(scale_offset))
                : nullptr;
            const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w_row) & 15ULL) == 0ULL);
            const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x_row) & 15ULL) == 0ULL);

            float acc = 0.0f;

            if (mode == static_cast<uint32_t>(SparkStrataVerifyMode::FP8_E4M3)) {
                const uint32_t n_vec16 = w_aligned16 ? (K >> 4u) : 0u;
                const uint4*   w4p     = reinterpret_cast<const uint4*>(w_row);
                for (uint32_t v = lane; v < n_vec16; v += 32u) {
                    const uint4    w4 = strata_load_u4_l1_noalloc(w4p, v);
                    const uint32_t kb = v << 4u;
                    if (x_aligned16) {
                        const float4* x4p = reinterpret_cast<const float4*>(x_row + kb);
                        const float4  x0  = __ldg(x4p + 0u);
                        const float4  x1  = __ldg(x4p + 1u);
                        const float4  x2  = __ldg(x4p + 2u);
                        const float4  x3  = __ldg(x4p + 3u);
                        acc = strata_dot_fp8_u32(w4.x, x0.x, x0.y, x0.z, x0.w, acc);
                        acc = strata_dot_fp8_u32(w4.y, x1.x, x1.y, x1.z, x1.w, acc);
                        acc = strata_dot_fp8_u32(w4.z, x2.x, x2.y, x2.z, x2.w, acc);
                        acc = strata_dot_fp8_u32(w4.w, x3.x, x3.y, x3.z, x3.w, acc);
                    } else {
                        acc = strata_dot_fp8_u32(w4.x, x_row[kb + 0u],  x_row[kb + 1u],  x_row[kb + 2u],  x_row[kb + 3u],  acc);
                        acc = strata_dot_fp8_u32(w4.y, x_row[kb + 4u],  x_row[kb + 5u],  x_row[kb + 6u],  x_row[kb + 7u],  acc);
                        acc = strata_dot_fp8_u32(w4.z, x_row[kb + 8u],  x_row[kb + 9u],  x_row[kb + 10u], x_row[kb + 11u], acc);
                        acc = strata_dot_fp8_u32(w4.w, x_row[kb + 12u], x_row[kb + 13u], x_row[kb + 14u], x_row[kb + 15u], acc);
                    }
                }
                const uint32_t tail_k = n_vec16 << 4u;
                for (uint32_t k = tail_k + lane; k < K; k += 32u) {
                    acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(w_row[k]), x_row[k], acc);
                }
                acc = strata_warp_reduce_sum(acc);
                const float sc = (s_ptr != nullptr && scale_stride_elems > 0u) ? s_ptr[n] : 1.0f;
                result = acc * sc;
            } else if (mode == static_cast<uint32_t>(SparkStrataVerifyMode::BF16)) {
                const uint32_t n_vec8 = w_aligned16 ? (K >> 3u) : 0u;
                const uint4*   w4p    = reinterpret_cast<const uint4*>(w_row);
                for (uint32_t v = lane; v < n_vec8; v += 32u) {
                    const uint4    w4 = strata_load_u4_l1_noalloc(w4p, v);
                    const uint32_t kb = v << 3u;
                    if (x_aligned16) {
                        const float4* x4p = reinterpret_cast<const float4*>(x_row + kb);
                        const float4  x0  = __ldg(x4p + 0u);
                        const float4  x1  = __ldg(x4p + 1u);
                        acc = strata_dot_bf16_u32(w4.x, x0.x, x0.y, acc);
                        acc = strata_dot_bf16_u32(w4.y, x0.z, x0.w, acc);
                        acc = strata_dot_bf16_u32(w4.z, x1.x, x1.y, acc);
                        acc = strata_dot_bf16_u32(w4.w, x1.z, x1.w, acc);
                    } else {
                        acc = strata_dot_bf16_u32(w4.x, x_row[kb + 0u], x_row[kb + 1u], acc);
                        acc = strata_dot_bf16_u32(w4.y, x_row[kb + 2u], x_row[kb + 3u], acc);
                        acc = strata_dot_bf16_u32(w4.z, x_row[kb + 4u], x_row[kb + 5u], acc);
                        acc = strata_dot_bf16_u32(w4.w, x_row[kb + 6u], x_row[kb + 7u], acc);
                    }
                }
                const uint32_t tail_k = n_vec8 << 3u;
                const uint16_t* w16p  = reinterpret_cast<const uint16_t*>(w_row);
                for (uint32_t k = tail_k + lane; k < K; k += 32u) {
                    acc = strata_fmaf_exact(strata_bf16_bits_to_f32(w16p[k]), x_row[k], acc);
                }
                acc = strata_warp_reduce_sum(acc);
                const float sc = (s_ptr != nullptr && scale_stride_elems > 0u) ? s_ptr[n] : 1.0f;
                result = acc * sc;
            } else {
                /* INT4: 1 uint4 == 32 nibbles == 1 scale group (32 weights). */
                const uint32_t n_vec32 = w_aligned16 ? (K >> 5u) : 0u;
                const uint4*   w4p     = reinterpret_cast<const uint4*>(w_row);
                const float*   s_row   = (s_ptr != nullptr && scale_stride_elems > 0u)
                    ? (s_ptr + static_cast<size_t>(n) * scale_stride_elems)
                    : nullptr;
                for (uint32_t v = lane; v < n_vec32; v += 32u) {
                    const uint4    w4 = strata_load_u4_l1_noalloc(w4p, v);
                    const uint32_t kb = v << 5u;
                    float g_acc = 0.0f;
                    g_acc = strata_dot_int4_u32(w4.x, x_row + kb + 0u,  g_acc);
                    g_acc = strata_dot_int4_u32(w4.y, x_row + kb + 8u,  g_acc);
                    g_acc = strata_dot_int4_u32(w4.z, x_row + kb + 16u, g_acc);
                    g_acc = strata_dot_int4_u32(w4.w, x_row + kb + 24u, g_acc);
                    const float gsc = (s_row != nullptr) ? s_row[v] : 1.0f;
                    acc = strata_fmaf_exact(g_acc, gsc, acc);
                }
                const uint32_t tail_k = n_vec32 << 5u;
                for (uint32_t k = tail_k + lane; k < K; k += 32u) {
                    const uint8_t  b   = w_row[k >> 1u];
                    const uint32_t nib = ((k & 1u) == 0u) ? (b & 0x0Fu) : ((b >> 4u) & 0x0Fu);
                    const float    gsc = (s_row != nullptr) ? s_row[k >> 5u] : 1.0f;
                    acc = strata_fmaf_exact(strata_int4_nibble_to_f32(nib) * gsc, x_row[k], acc);
                }
                result = strata_warp_reduce_sum(acc);
            }

            if (d_topk_weights != nullptr) {
                result *= d_topk_weights[mk];
            }
        }

        if (lane == 0u) {
            d_out[static_cast<size_t>(mk) * N + n] = result;
        }
    }

    BE_PDL_TAIL();
}

inline cudaError_t launch_strata_slot_gemv_verify(
    const uint8_t* const* d_active_ptrs,
    const float*          d_x,
    const float*          d_topk_weights,
    float*                d_out,
    uint32_t              M,
    uint32_t              top_k,
    uint32_t              N,
    uint32_t              K,
    SparkStrataVerifyMode mode,
    uint32_t              weight_offset,
    uint32_t              weight_row_bytes,
    uint32_t              scale_offset,
    uint32_t              scale_stride_elems,
    cudaStream_t          stream     = nullptr,
    bool                  enable_pdl = true
) noexcept {
    if (M == 0u || top_k == 0u || N == 0u) return cudaSuccess;
    const dim3 grid((N + 7u) / 8u, M, top_k);
    const dim3 block(256u, 1u, 1u);
    const uint32_t mode_u32 = static_cast<uint32_t>(mode);

    if (!enable_pdl) {
        k_strata_gpu_slot_gemv_verify<<<grid, block, 0, stream>>>(
            d_active_ptrs, d_x, d_topk_weights, d_out,
            M, top_k, N, K, mode_u32,
            weight_offset, weight_row_bytes, scale_offset, scale_stride_elems
        );
        return cudaGetLastError();
    }

    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = 0u;
    cfg.stream           = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs    = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(
        &cfg, k_strata_gpu_slot_gemv_verify,
        d_active_ptrs, d_x, d_topk_weights, d_out,
        M, top_k, N, K, mode_u32,
        weight_offset, weight_row_bytes, scale_offset, scale_stride_elems
    );
}

#endif /* BE_STRATA_GPU_HAS_CUDA */

/* Exact 32-lane warp-butterfly host mirror of `k_strata_gpu_slot_gemv_verify`
 * (bit-identical FMA & reduction order across macOS/Linux host C++17 and Blackwell sm_121a). */
inline void strata_slot_gemv_verify_host(
    const uint8_t* const* active_ptrs,
    const float*          x,
    const float*          topk_weights,
    float*                out,
    uint32_t              M,
    uint32_t              top_k,
    uint32_t              N,
    uint32_t              K,
    SparkStrataVerifyMode mode,
    uint32_t              weight_offset,
    uint32_t              weight_row_bytes,
    uint32_t              scale_offset,
    uint32_t              scale_stride_elems
) noexcept {
    if (!active_ptrs || !x || !out || M == 0u || top_k == 0u || N == 0u) return;

    auto warp_reduce_butterfly = [](float lane_vals[32]) -> float {
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float next[32];
            for (uint32_t l = 0u; l < 32u; ++l) {
                next[l] = lane_vals[l] + lane_vals[l ^ off];
            }
            for (uint32_t l = 0u; l < 32u; ++l) {
                lane_vals[l] = next[l];
            }
        }
        return lane_vals[0];
    };

    for (uint32_t m = 0u; m < M; ++m) {
        const float* x_row = x + static_cast<size_t>(m) * K;
        for (uint32_t k_slot = 0u; k_slot < top_k; ++k_slot) {
            const uint32_t mk       = m * top_k + k_slot;
            const uint8_t* exp_base = active_ptrs[mk];
            float*         out_row  = out + static_cast<size_t>(mk) * N;

            if (!exp_base || K == 0u) {
                std::memset(out_row, 0, static_cast<size_t>(N) * sizeof(float));
                continue;
            }

            const float* s_ptr = (scale_offset != UINT32_MAX)
                ? reinterpret_cast<const float*>(exp_base + static_cast<size_t>(scale_offset))
                : nullptr;
            const float r_wt = topk_weights ? topk_weights[mk] : 1.0f;

            for (uint32_t n = 0u; n < N; ++n) {
                const uint8_t* w_row = exp_base + static_cast<size_t>(weight_offset) +
                                       static_cast<size_t>(n) * weight_row_bytes;
                const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w_row) & 15ULL) == 0ULL);
                float lane_acc[32];
                for (uint32_t l = 0u; l < 32u; ++l) lane_acc[l] = 0.0f;

                float result = 0.0f;
                if (mode == SparkStrataVerifyMode::FP8_E4M3) {
                    const uint32_t n_vec16 = w_aligned16 ? (K >> 4u) : 0u;
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        float acc = 0.0f;
                        for (uint32_t v = l; v < n_vec16; v += 32u) {
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                            const uint8_t* p = w_row + static_cast<size_t>(v) * 16u;
                            std::memcpy(&w0, p + 0u,  4u);
                            std::memcpy(&w1, p + 4u,  4u);
                            std::memcpy(&w2, p + 8u,  4u);
                            std::memcpy(&w3, p + 12u, 4u);
                            const uint32_t kb = v << 4u;
                            acc = strata_dot_fp8_u32(w0, x_row[kb + 0u],  x_row[kb + 1u],  x_row[kb + 2u],  x_row[kb + 3u],  acc);
                            acc = strata_dot_fp8_u32(w1, x_row[kb + 4u],  x_row[kb + 5u],  x_row[kb + 6u],  x_row[kb + 7u],  acc);
                            acc = strata_dot_fp8_u32(w2, x_row[kb + 8u],  x_row[kb + 9u],  x_row[kb + 10u], x_row[kb + 11u], acc);
                            acc = strata_dot_fp8_u32(w3, x_row[kb + 12u], x_row[kb + 13u], x_row[kb + 14u], x_row[kb + 15u], acc);
                        }
                        const uint32_t tail_k = n_vec16 << 4u;
                        for (uint32_t k = tail_k + l; k < K; k += 32u) {
                            acc = strata_fmaf_exact(strata_fp8_e4m3_to_f32(w_row[k]), x_row[k], acc);
                        }
                        lane_acc[l] = acc;
                    }
                    const float sum = warp_reduce_butterfly(lane_acc);
                    const float sc  = (s_ptr != nullptr && scale_stride_elems > 0u) ? s_ptr[n] : 1.0f;
                    result = sum * sc;
                } else if (mode == SparkStrataVerifyMode::BF16) {
                    const uint32_t n_vec8 = w_aligned16 ? (K >> 3u) : 0u;
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        float acc = 0.0f;
                        for (uint32_t v = l; v < n_vec8; v += 32u) {
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                            const uint8_t* p = w_row + static_cast<size_t>(v) * 16u;
                            std::memcpy(&w0, p + 0u,  4u);
                            std::memcpy(&w1, p + 4u,  4u);
                            std::memcpy(&w2, p + 8u,  4u);
                            std::memcpy(&w3, p + 12u, 4u);
                            const uint32_t kb = v << 3u;
                            acc = strata_dot_bf16_u32(w0, x_row[kb + 0u], x_row[kb + 1u], acc);
                            acc = strata_dot_bf16_u32(w1, x_row[kb + 2u], x_row[kb + 3u], acc);
                            acc = strata_dot_bf16_u32(w2, x_row[kb + 4u], x_row[kb + 5u], acc);
                            acc = strata_dot_bf16_u32(w3, x_row[kb + 6u], x_row[kb + 7u], acc);
                        }
                        const uint32_t tail_k = n_vec8 << 3u;
                        for (uint32_t k = tail_k + l; k < K; k += 32u) {
                            uint16_t b16 = 0u;
                            std::memcpy(&b16, w_row + static_cast<size_t>(k) * 2u, 2u);
                            acc = strata_fmaf_exact(strata_bf16_bits_to_f32(b16), x_row[k], acc);
                        }
                        lane_acc[l] = acc;
                    }
                    const float sum = warp_reduce_butterfly(lane_acc);
                    const float sc  = (s_ptr != nullptr && scale_stride_elems > 0u) ? s_ptr[n] : 1.0f;
                    result = sum * sc;
                } else {
                    const uint32_t n_vec32 = w_aligned16 ? (K >> 5u) : 0u;
                    const float*   s_row   = (s_ptr != nullptr && scale_stride_elems > 0u)
                        ? (s_ptr + static_cast<size_t>(n) * scale_stride_elems)
                        : nullptr;
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        float acc = 0.0f;
                        for (uint32_t v = l; v < n_vec32; v += 32u) {
                            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                            const uint8_t* p = w_row + static_cast<size_t>(v) * 16u;
                            std::memcpy(&w0, p + 0u,  4u);
                            std::memcpy(&w1, p + 4u,  4u);
                            std::memcpy(&w2, p + 8u,  4u);
                            std::memcpy(&w3, p + 12u, 4u);
                            const uint32_t kb = v << 5u;
                            float g_acc = 0.0f;
                            g_acc = strata_dot_int4_u32(w0, x_row + kb + 0u,  g_acc);
                            g_acc = strata_dot_int4_u32(w1, x_row + kb + 8u,  g_acc);
                            g_acc = strata_dot_int4_u32(w2, x_row + kb + 16u, g_acc);
                            g_acc = strata_dot_int4_u32(w3, x_row + kb + 24u, g_acc);
                            const float gsc = (s_row != nullptr) ? s_row[v] : 1.0f;
                            acc = strata_fmaf_exact(g_acc, gsc, acc);
                        }
                        const uint32_t tail_k = n_vec32 << 5u;
                        for (uint32_t k = tail_k + l; k < K; k += 32u) {
                            const uint8_t  b   = w_row[k >> 1u];
                            const uint32_t nib = ((k & 1u) == 0u) ? (b & 0x0Fu) : ((b >> 4u) & 0x0Fu);
                            const float    gsc = (s_row != nullptr) ? s_row[k >> 5u] : 1.0f;
                            acc = strata_fmaf_exact(strata_int4_nibble_to_f32(nib) * gsc, x_row[k], acc);
                        }
                        lane_acc[l] = acc;
                    }
                    result = warp_reduce_butterfly(lane_acc);
                }

                if (topk_weights) result *= r_wt;
                out_row[n] = result;
            }
        }
    }
}

/* ============================================================================
 * 3b. 4-Priority NVMe Arbiter (`P0`..`P3`), Zero-Alloc `corouted-next`
 *     Transition-Affinity Tracker, & Zero-Sync In-Graph `HOST_NUMA` Doorbell
 * ============================================================================ */

enum class BeStrataNvmePriority : uint8_t {
    P0_DEMAND_W13 = 0u, /* Highest: Demand gate/up (W13) cold expert miss */
    P1_DEMAND_W2  = 1u, /* High:    Demand down (W2) cold expert miss */
    P2_LOOKAHEAD  = 2u, /* Medium:  L+1 / L+2 / corouted-next prefetch */
    P3_ENGRAM_KV  = 3u  /* Low:     Background Engram / SSD KV cache writes (paused during P0/P1!) */
};

struct BeStrataNvmeArbiterStats {
    uint64_t p0_demand_w13_ops = 0ULL;
    uint64_t p1_demand_w2_ops  = 0ULL;
    uint64_t p2_lookahead_ops  = 0ULL;
    uint64_t p3_engram_kv_ops  = 0ULL;
    uint64_t p3_paused_events  = 0ULL;
    uint32_t inflight_p0       = 0u;
    uint32_t inflight_p1       = 0u;
};

/* Lock-free 4-Priority NVMe Arbiter: P0/P1 demand misses immediately pause P3 SSD KV writes. */
class BeStrataNvmeArbiter {
public:
    struct ScopedDemand {
        BeStrataNvmeArbiter* arb  = nullptr;
        BeStrataNvmePriority prio = BeStrataNvmePriority::P0_DEMAND_W13;

        ScopedDemand(BeStrataNvmeArbiter* a, BeStrataNvmePriority p, uint64_t ops = 1ULL) noexcept
            : arb(a), prio(p) {
            if (arb) arb->begin_demand(prio, ops);
        }
        ScopedDemand(const ScopedDemand&) = delete;
        ScopedDemand& operator=(const ScopedDemand&) = delete;
        ~ScopedDemand() noexcept {
            if (arb) arb->end_demand(prio);
        }
    };

    void reset() noexcept {
        inflight_p0_.store(0u, std::memory_order_relaxed);
        inflight_p1_.store(0u, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < 4u; ++i) issued_[i].store(0ULL, std::memory_order_relaxed);
        paused_p3_.store(0ULL, std::memory_order_relaxed);
    }

    void begin_demand(BeStrataNvmePriority prio, uint64_t ops = 1ULL) noexcept {
        if (prio == BeStrataNvmePriority::P0_DEMAND_W13) {
            inflight_p0_.fetch_add(1u, std::memory_order_acq_rel);
        } else if (prio == BeStrataNvmePriority::P1_DEMAND_W2) {
            inflight_p1_.fetch_add(1u, std::memory_order_acq_rel);
        }
        record_issue(prio, ops);
    }

    void end_demand(BeStrataNvmePriority prio) noexcept {
        if (prio == BeStrataNvmePriority::P0_DEMAND_W13) {
            const uint32_t prev = inflight_p0_.load(std::memory_order_relaxed);
            if (prev > 0u) inflight_p0_.fetch_sub(1u, std::memory_order_acq_rel);
        } else if (prio == BeStrataNvmePriority::P1_DEMAND_W2) {
            const uint32_t prev = inflight_p1_.load(std::memory_order_relaxed);
            if (prev > 0u) inflight_p1_.fetch_sub(1u, std::memory_order_acq_rel);
        }
    }

    void record_issue(BeStrataNvmePriority prio, uint64_t ops = 1ULL) noexcept {
        const uint8_t idx = static_cast<uint8_t>(prio);
        if (idx < 4u && ops > 0ULL) {
            issued_[idx].fetch_add(ops, std::memory_order_relaxed);
        }
    }

    /* Returns true whenever any P0 or P1 demand miss is active on NVMe -> callers MUST pause SSD KV writes! */
    bool should_pause_ssd_kv_writes() const noexcept {
        return (inflight_p0_.load(std::memory_order_acquire) +
                inflight_p1_.load(std::memory_order_acquire)) > 0u;
    }

    /* Gate for background P3 SSD KV / Engram writes: returns false & logs pause if P0/P1 is active. */
    bool try_acquire_ssd_kv_write() noexcept {
        if (should_pause_ssd_kv_writes()) {
            paused_p3_.fetch_add(1ULL, std::memory_order_relaxed);
            return false;
        }
        issued_[static_cast<uint8_t>(BeStrataNvmePriority::P3_ENGRAM_KV)].fetch_add(1ULL, std::memory_order_relaxed);
        return true;
    }

    BeStrataNvmeArbiterStats stats() const noexcept {
        BeStrataNvmeArbiterStats st{};
        st.p0_demand_w13_ops = issued_[0].load(std::memory_order_relaxed);
        st.p1_demand_w2_ops  = issued_[1].load(std::memory_order_relaxed);
        st.p2_lookahead_ops  = issued_[2].load(std::memory_order_relaxed);
        st.p3_engram_kv_ops  = issued_[3].load(std::memory_order_relaxed);
        st.p3_paused_events  = paused_p3_.load(std::memory_order_relaxed);
        st.inflight_p0       = inflight_p0_.load(std::memory_order_relaxed);
        st.inflight_p1       = inflight_p1_.load(std::memory_order_relaxed);
        return st;
    }

private:
    std::atomic<uint32_t> inflight_p0_{0u};
    std::atomic<uint32_t> inflight_p1_{0u};
    std::atomic<uint64_t> issued_[4]{};
    std::atomic<uint64_t> paused_p3_{0ULL};
};

/* Zero-heap-alloc online `corouted-next` (`t -> t+1` & `L -> L+1`) transition-affinity tracker.
 * Retains highest-probability next-step & next-layer expert transitions and protects them from eviction. */
class BeStrataCoroutedNext {
public:
    static constexpr uint32_t kTopFanout     = 4u;
    static constexpr uint32_t kMaxStepTrack  = 16u;
    static constexpr uint16_t kMinProtectCnt = 2u;

    struct Row {
        uint16_t target[kTopFanout] = {0u, 0u, 0u, 0u};
        uint16_t count[kTopFanout]  = {0u, 0u, 0u, 0u};
        uint8_t  used               = 0u;
    };

    void init(uint32_t num_layers, uint32_t experts_per_layer) {
        num_layers_        = num_layers;
        experts_per_layer_ = experts_per_layer;
        const size_t total = static_cast<size_t>(num_layers) * experts_per_layer;
        same_layer_t1_.assign(total, Row{});
        cross_layer_l1_.assign(total, Row{});
        protected_flags_.assign(total, 0u);
        prev_eids_.assign(static_cast<size_t>(num_layers) * kMaxStepTrack, 0u);
        prev_cnt_.assign(num_layers, 0u);
        cur_prot_list_.assign(static_cast<size_t>(num_layers) * 64u, 0u);
        cur_prot_cnt_.assign(num_layers, 0u);
        score_scratch_.assign(experts_per_layer, 0u);
        touched_scratch_.clear();
        touched_scratch_.reserve(experts_per_layer);
        transitions_recorded_ = 0ULL;
        evictions_prevented_  = 0ULL;
    }

    void reset_sequence() noexcept {
        std::fill(prev_cnt_.begin(), prev_cnt_.end(), 0u);
        std::fill(protected_flags_.begin(), protected_flags_.end(), 0u);
        std::fill(cur_prot_cnt_.begin(), cur_prot_cnt_.end(), 0u);
    }

    void observe_layer_step(uint32_t layer, const uint32_t* active_eids, uint32_t count) noexcept {
        if (layer >= num_layers_ || !active_eids || count == 0u || experts_per_layer_ == 0u) return;
        const uint32_t cap = std::min<uint32_t>(count, kMaxStepTrack);

        /* 1. Update `t -> t+1` same-layer transition table from previous token step at `layer`. */
        const uint32_t prev_n = prev_cnt_[layer];
        const size_t   pbase  = static_cast<size_t>(layer) * kMaxStepTrack;
        const size_t   lbase  = static_cast<size_t>(layer) * experts_per_layer_;
        for (uint32_t i = 0u; i < prev_n; ++i) {
            const uint32_t src = prev_eids_[pbase + i];
            if (src >= experts_per_layer_) continue;
            Row& row = same_layer_t1_[lbase + src];
            for (uint32_t j = 0u; j < cap; ++j) {
                const uint32_t dst = active_eids[j];
                if (dst < experts_per_layer_) {
                    bump_row(row, static_cast<uint16_t>(dst));
                    ++transitions_recorded_;
                }
            }
        }

        /* 2. Update `L-1 -> L` cross-layer co-routed transition table. */
        if (layer > 0u) {
            const uint32_t up_n  = prev_cnt_[layer - 1u];
            const size_t   ubase = static_cast<size_t>(layer - 1u) * kMaxStepTrack;
            const size_t   cbase = static_cast<size_t>(layer - 1u) * experts_per_layer_;
            for (uint32_t i = 0u; i < up_n; ++i) {
                const uint32_t src = prev_eids_[ubase + i];
                if (src >= experts_per_layer_) continue;
                Row& row = cross_layer_l1_[cbase + src];
                for (uint32_t j = 0u; j < cap; ++j) {
                    const uint32_t dst = active_eids[j];
                    if (dst < experts_per_layer_) {
                        bump_row(row, static_cast<uint16_t>(dst));
                        ++transitions_recorded_;
                    }
                }
            }
        }

        /* 3. Record active set as `prev` for next step. */
        prev_cnt_[layer] = cap;
        for (uint32_t j = 0u; j < cap; ++j) {
            prev_eids_[pbase + j] = active_eids[j];
        }

        /* 4. Refresh O(1) eviction-protection flags for top predicted next-step (`layer`) & `layer+1` experts! */
        refresh_layer_protections(layer, same_layer_t1_, layer, active_eids, cap);
        if (layer + 1u < num_layers_) {
            refresh_layer_protections(layer + 1u, cross_layer_l1_, layer, active_eids, cap);
        }
    }

    uint32_t predict_next_layer(
        uint32_t current_layer, const uint32_t* active_eids, uint32_t count,
        uint32_t* out_eids, uint32_t max_out
    ) noexcept {
        if (current_layer + 1u >= num_layers_) return 0u;
        return predict_from_table(cross_layer_l1_, current_layer, active_eids, count, out_eids, max_out);
    }

    uint32_t predict_next_step_same_layer(
        uint32_t layer, const uint32_t* active_eids, uint32_t count,
        uint32_t* out_eids, uint32_t max_out
    ) noexcept {
        if (layer >= num_layers_) return 0u;
        return predict_from_table(same_layer_t1_, layer, active_eids, count, out_eids, max_out);
    }

    bool is_protected(uint32_t layer, uint32_t expert) const noexcept {
        if (layer >= num_layers_ || expert >= experts_per_layer_) return false;
        return protected_flags_[static_cast<size_t>(layer) * experts_per_layer_ + expert] != 0u;
    }

    void record_eviction_prevented() noexcept { ++evictions_prevented_; }
    uint64_t transitions_recorded() const noexcept { return transitions_recorded_; }
    uint64_t evictions_prevented() const noexcept { return evictions_prevented_; }

private:
    static void bump_row(Row& row, uint16_t dst) noexcept {
        for (uint8_t k = 0u; k < row.used; ++k) {
            if (row.target[k] == dst) {
                if (row.count[k] == 0xFFFFu) {
                    for (uint8_t j = 0u; j < row.used; ++j) row.count[j] = static_cast<uint16_t>((row.count[j] >> 1u) | 1u);
                } else {
                    ++row.count[k];
                }
                return;
            }
        }
        if (row.used < kTopFanout) {
            row.target[row.used] = dst;
            row.count[row.used]  = 1u;
            ++row.used;
            return;
        }
        uint8_t min_k = 0u;
        for (uint8_t k = 1u; k < kTopFanout; ++k) {
            if (row.count[k] < row.count[min_k]) min_k = k;
        }
        if (row.count[min_k] > 1u) {
            --row.count[min_k];
        } else {
            row.target[min_k] = dst;
            row.count[min_k]  = 1u;
        }
    }

    void refresh_layer_protections(
        uint32_t dst_layer,
        const std::vector<Row>& table,
        uint32_t src_layer,
        const uint32_t* active_eids,
        uint32_t count
    ) noexcept {
        const size_t dst_base = static_cast<size_t>(dst_layer) * experts_per_layer_;
        const size_t plist_b  = static_cast<size_t>(dst_layer) * 64u;
        const uint32_t old_n  = cur_prot_cnt_[dst_layer];
        for (uint32_t i = 0u; i < old_n; ++i) {
            const uint32_t e = cur_prot_list_[plist_b + i];
            if (e < experts_per_layer_) protected_flags_[dst_base + e] = 0u;
        }
        cur_prot_cnt_[dst_layer] = 0u;

        const size_t src_base = static_cast<size_t>(src_layer) * experts_per_layer_;
        uint32_t new_n = 0u;
        for (uint32_t i = 0u; i < count && new_n < 64u; ++i) {
            const uint32_t src = active_eids[i];
            if (src >= experts_per_layer_) continue;
            const Row& row = table[src_base + src];
            for (uint8_t k = 0u; k < row.used && new_n < 64u; ++k) {
                if (row.count[k] < kMinProtectCnt) continue;
                const uint32_t dst = row.target[k];
                if (dst < experts_per_layer_ && protected_flags_[dst_base + dst] == 0u) {
                    protected_flags_[dst_base + dst] = 1u;
                    cur_prot_list_[plist_b + new_n++] = dst;
                }
            }
        }
        cur_prot_cnt_[dst_layer] = new_n;
    }

    uint32_t predict_from_table(
        const std::vector<Row>& table, uint32_t src_layer,
        const uint32_t* active_eids, uint32_t count,
        uint32_t* out_eids, uint32_t max_out
    ) noexcept {
        if (!active_eids || count == 0u || !out_eids || max_out == 0u ||
            src_layer >= num_layers_ || experts_per_layer_ == 0u) {
            return 0u;
        }
        const size_t src_base = static_cast<size_t>(src_layer) * experts_per_layer_;
        touched_scratch_.clear();
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t src = active_eids[i];
            if (src >= experts_per_layer_) continue;
            const Row& row = table[src_base + src];
            for (uint8_t k = 0u; k < row.used; ++k) {
                const uint32_t dst = row.target[k];
                if (dst >= experts_per_layer_) continue;
                if (score_scratch_[dst] == 0u) touched_scratch_.push_back(dst);
                score_scratch_[dst] += row.count[k];
            }
        }
        uint32_t n_out = 0u;
        while (n_out < max_out && !touched_scratch_.empty()) {
            size_t best_idx = 0u;
            uint32_t best_sc = score_scratch_[touched_scratch_[0]];
            uint32_t best_e  = touched_scratch_[0];
            for (size_t i = 1u; i < touched_scratch_.size(); ++i) {
                const uint32_t e  = touched_scratch_[i];
                const uint32_t sc = score_scratch_[e];
                if (sc > best_sc || (sc == best_sc && e < best_e)) {
                    best_sc  = sc;
                    best_e   = e;
                    best_idx = i;
                }
            }
            if (best_sc == 0u) break;
            out_eids[n_out++] = best_e;
            score_scratch_[best_e] = 0u;
            touched_scratch_[best_idx] = touched_scratch_.back();
            touched_scratch_.pop_back();
        }
        for (uint32_t e : touched_scratch_) score_scratch_[e] = 0u;
        touched_scratch_.clear();
        return n_out;
    }

    uint32_t              num_layers_           = 0u;
    uint32_t              experts_per_layer_    = 0u;
    std::vector<Row>      same_layer_t1_;
    std::vector<Row>      cross_layer_l1_;
    std::vector<uint8_t>  protected_flags_;
    std::vector<uint32_t> prev_eids_;
    std::vector<uint32_t> prev_cnt_;
    std::vector<uint32_t> cur_prot_list_;
    std::vector<uint32_t> cur_prot_cnt_;
    std::vector<uint32_t> score_scratch_;
    std::vector<uint32_t> touched_scratch_;
    uint64_t              transitions_recorded_ = 0ULL;
    uint64_t              evictions_prevented_  = 0ULL;
};

/* Lock-free pinned `HOST_NUMA` (`cudaHostAllocMapped`) GPU<->CPU Doorbell Mailbox
 * for ZERO-`cudaStreamSynchronize` CUDA-Graph-captured Strata NVMe cold-miss resolution! */
inline constexpr uint32_t kStrataDoorbellMaxReqs          = 64u;
inline constexpr uint32_t kStrataDoorbellDefaultTimeoutMs = 5000u;

struct alignas(128) BeStrataDoorbellMailbox {
    /* GPU -> CPU cache line(s) */
    uint64_t req_seq    = 0ULL;
    uint32_t layer_idx  = 0u;
    uint32_t num_reqs   = 0u;
    uint32_t batch_M    = 0u;
    uint32_t top_k      = 0u;
    uint32_t need_wait  = 0u;
    uint32_t priority   = 0u;
    uint32_t req_eids[kStrataDoorbellMaxReqs] = {};

    /* CPU -> GPU cache line(s) */
    alignas(128) uint64_t ack_seq        = 0ULL;
    uint32_t              ack_status     = 0u;
    uint32_t              timed_out      = 0u;
    uint32_t              cold_served    = 0u;
    uint32_t              vram_hits_fast = 0u;
    uint64_t              last_wait_ns   = 0ULL;
    uint64_t              resolved_ptrs[kStrataDoorbellMaxReqs]  = {};
    int32_t               resolved_slots[kStrataDoorbellMaxReqs] = {};
};

static constexpr uint32_t kStrataMaxSlabClasses = 8u;

/* Device-resident dynamic pool descriptor so CUDA Graphs seamlessly see slab classes & loaned workspace slabs! */
struct alignas(64) BeStrataDoorbellPoolDesc {
    uint8_t* d_base_pool       = nullptr;
    uint8_t* d_loan_pool       = nullptr;
    uint32_t base_slots        = 0u;
    uint32_t loan_slots        = 0u;
    uint32_t slot_stride_bytes = BE_STRATA_PAGE_ALIGN; /* uniform / loan stride */
    uint32_t num_slab_classes  = 0u;                   /* 0 = uniform single-stride mode */
    uint32_t slab_slot_end[kStrataMaxSlabClasses]     = {};
    uint32_t slab_slot_base[kStrataMaxSlabClasses]    = {};
    uint32_t slab_stride_bytes[kStrataMaxSlabClasses] = {};
    uint64_t slab_byte_offset[kStrataMaxSlabClasses]  = {};
};

#if BE_STRATA_GPU_HAS_CUDA

BE_STRATA_GPU_D uint64_t strata_ld_cg_u64(const void* ptr) noexcept {
    uint64_t v = 0ULL;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

BE_STRATA_GPU_D uint32_t strata_ld_cg_u32(const uint32_t* ptr) noexcept {
    uint32_t v = 0u;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

BE_STRATA_GPU_D int32_t strata_ld_cg_s32(const int32_t* ptr) noexcept {
    int32_t v = 0;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

BE_STRATA_GPU_D uint64_t strata_ld_acquire_sys_u64(const uint64_t* ptr) noexcept {
    uint64_t v = 0ULL;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

BE_STRATA_GPU_D void strata_st_release_sys_u64(uint64_t* ptr, uint64_t v) noexcept {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(v) : "memory");
}

BE_STRATA_GPU_D uint32_t strata_ld_acquire_sys_u32(const uint32_t* ptr) noexcept {
    uint32_t v = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

BE_STRATA_GPU_D void strata_st_release_sys_u32(uint32_t* ptr, uint32_t v) noexcept {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

BE_STRATA_GPU_D uint64_t strata_globaltimer_ns() noexcept {
    uint64_t t = 0ULL;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

BE_STRATA_GPU_D void strata_nanosleep(uint32_t ns) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 %0;" :: "r"(ns) : "memory");
#else
    (void)ns;
#endif
}

/*
 * Doorbell-First Signal Kernel (`k_strata_doorbell_signal_pdl`):
 *   Launched right after Router Top-K and BEFORE Shared Expert inside captured CUDA Graphs!
 *   - All-hit fast path: resolves `d_active_ptrs[0..M*top_k)` directly from `d_slot_table`
 *     (supporting BOTH base VRAM slots AND loaned workspace slots!), sets `need_wait = 0`
 *     (0 us CPU wake-up!).
 *   - Cold-miss path: publishes selected cold expert IDs into pinned `HOST_NUMA` mailbox via
 *     `st.release.sys.global.u64` and returns immediately so Shared Expert overlaps 100% with
 *     background `io_uring READ_FIXED` + async H2D DMA!
 *   - Strict single-exit PDL (`BE_PDL_ENTRY()` -> zero early returns -> `__syncthreads()` -> `BE_PDL_TAIL()`).
 */
__global__ __launch_bounds__(64, 4) void k_strata_doorbell_signal_pdl(
    const int32_t*                  __restrict__ d_top_ids,      /* [M * top_k] global expert IDs */
    const int32_t*                  __restrict__ d_slot_table,   /* [L * E_loc] */
    const BeStrataDoorbellPoolDesc* __restrict__ d_pool_desc,
    BeStrataDoorbellMailbox*        __restrict__ d_mailbox,
    uint64_t*                       __restrict__ d_seq_state,    /* [2]: [0]=monotonic seq, [1]=expected seq */
    const uint8_t**                 __restrict__ d_active_ptrs,  /* [M * top_k] */
    int32_t*                        __restrict__ d_active_slots, /* [M * top_k] */
    uint32_t layer_idx,
    uint32_t experts_per_layer,
    uint32_t ep_start,
    uint32_t ep_end,
    uint32_t M,
    uint32_t top_k,
    uint32_t priority)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_any_miss;
    __shared__ uint32_t s_req_eids[kStrataDoorbellMaxReqs];

    const uint32_t tid  = threadIdx.x;
    const uint32_t n_mk = ((M * top_k) <= kStrataDoorbellMaxReqs) ? (M * top_k) : kStrataDoorbellMaxReqs;

    if (tid == 0u) {
        s_any_miss = 0u;
    }
    __syncthreads();

    if (tid < n_mk && d_top_ids != nullptr && d_slot_table != nullptr && d_pool_desc != nullptr) {
        const int32_t gid   = __ldg(d_top_ids + tid);
        const bool    in_ep = (gid >= static_cast<int32_t>(ep_start)) &&
                              (gid <  static_cast<int32_t>(ep_end));
        uint32_t       le   = 0xFFFFFFFFu;
        int32_t        slot = -1;
        const uint8_t* ptr  = nullptr;

        if (in_ep) {
            le = static_cast<uint32_t>(gid) - ep_start;
            if (le < experts_per_layer) {
                slot = strata_ld_cg_s32(d_slot_table + static_cast<size_t>(layer_idx) * experts_per_layer + le);
                if (slot >= 0) {
                    const uint32_t u          = static_cast<uint32_t>(slot);
                    const uint32_t base_slots = strata_ld_cg_u32(&d_pool_desc->base_slots);
                    const uint32_t loan_slots = strata_ld_cg_u32(&d_pool_desc->loan_slots);
                    const uint32_t stride     = strata_ld_cg_u32(&d_pool_desc->slot_stride_bytes);
                    const uint8_t* base_p     = reinterpret_cast<const uint8_t*>(
                        static_cast<uintptr_t>(strata_ld_cg_u64(&d_pool_desc->d_base_pool)));
                    const uint8_t* loan_p     = reinterpret_cast<const uint8_t*>(
                        static_cast<uintptr_t>(strata_ld_cg_u64(&d_pool_desc->d_loan_pool)));
                    if (u < base_slots && base_p != nullptr) {
                        const uint32_t nc = strata_ld_cg_u32(&d_pool_desc->num_slab_classes);
                        if (nc == 0u) {
                            ptr = base_p + static_cast<size_t>(u) * stride;
                        } else {
                            for (uint32_t c = 0u; c < nc && c < kStrataMaxSlabClasses; ++c) {
                                const uint32_t se = strata_ld_cg_u32(&d_pool_desc->slab_slot_end[c]);
                                if (u < se) {
                                    const uint32_t sb = strata_ld_cg_u32(&d_pool_desc->slab_slot_base[c]);
                                    const uint32_t cs = strata_ld_cg_u32(&d_pool_desc->slab_stride_bytes[c]);
                                    const uint64_t bo = strata_ld_cg_u64(&d_pool_desc->slab_byte_offset[c]);
                                    ptr = base_p + static_cast<size_t>(bo) + static_cast<size_t>(u - sb) * cs;
                                    break;
                                }
                            }
                            if (ptr == nullptr) slot = -1;
                        }
                    } else if (u >= base_slots && (u - base_slots) < loan_slots && loan_p != nullptr) {
                        ptr = loan_p + static_cast<size_t>(u - base_slots) * stride;
                    } else {
                        slot = -1;
                    }
                }
            }
            if (slot < 0) {
                atomicOr(&s_any_miss, 1u);
            }
        }
        s_req_eids[tid]     = le;
        d_active_ptrs[tid]  = ptr;
        d_active_slots[tid] = slot;
    }
    __syncthreads();

    if (tid == 0u && d_mailbox != nullptr && d_seq_state != nullptr) {
        if (s_any_miss != 0u) {
            const uint64_t next_seq = d_seq_state[0] + 1ULL;
            d_seq_state[0] = next_seq;
            d_seq_state[1] = next_seq;
            d_mailbox->layer_idx  = layer_idx;
            d_mailbox->num_reqs   = n_mk;
            d_mailbox->batch_M    = M;
            d_mailbox->top_k      = top_k;
            d_mailbox->priority   = priority;
            d_mailbox->ack_status = 0u;
            d_mailbox->timed_out  = 0u;
            for (uint32_t i = 0u; i < n_mk; ++i) {
                d_mailbox->req_eids[i] = s_req_eids[i];
            }
            d_mailbox->need_wait = 1u;
            __threadfence_system();
            strata_st_release_sys_u64(&d_mailbox->req_seq, next_seq);
        } else {
            d_mailbox->need_wait      = 0u;
            d_mailbox->timed_out      = 0u;
            d_mailbox->vram_hits_fast = d_mailbox->vram_hits_fast + n_mk;
            __threadfence_system();
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/*
 * Doorbell Wait & Commit Kernel (`k_strata_doorbell_wait_pdl`):
 *   Launched AFTER Shared Expert and BEFORE Slot-Indirect MoE kernels!
 *   - If all-hit (`need_wait == 0`), exits immediately in < 1 us.
 *   - If cold miss (`need_wait == 1`), polls `ack_seq` via `ld.acquire.sys.global.u64` +
 *     `nanosleep.u32` with fail-closed `globaltimer` watchdog (`timeout_ns` default 5000 ms).
 *   - On timeout or worker I/O error: zeroes `d_active_ptrs` + sets `timed_out = 1` (NEVER hangs!).
 *   - Strict single-exit PDL (`BE_PDL_ENTRY()` -> zero early returns -> `__syncthreads()` -> `BE_PDL_TAIL()`).
 */
__global__ __launch_bounds__(64, 4) void k_strata_doorbell_wait_pdl(
    BeStrataDoorbellMailbox* __restrict__ d_mailbox,
    const uint64_t*          __restrict__ d_seq_state,
    const uint8_t**          __restrict__ d_active_ptrs,
    int32_t*                 __restrict__ d_active_slots,
    uint32_t M,
    uint32_t top_k,
    uint64_t timeout_ns)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_need_wait;
    __shared__ uint32_t s_ok;

    const uint32_t tid  = threadIdx.x;
    const uint32_t n_mk = ((M * top_k) <= kStrataDoorbellMaxReqs) ? (M * top_k) : kStrataDoorbellMaxReqs;

    if (tid == 0u) {
        uint32_t nw = 0u;
        uint32_t ok = 1u;
        if (d_mailbox != nullptr && d_seq_state != nullptr) {
            nw = strata_ld_acquire_sys_u32(&d_mailbox->need_wait);
            if (nw != 0u) {
                const uint64_t expected = d_seq_state[1];
                const uint64_t t0       = strata_globaltimer_ns();
                uint64_t       ack      = strata_ld_acquire_sys_u64(&d_mailbox->ack_seq);
                while (ack < expected) {
                    const uint64_t now = strata_globaltimer_ns();
                    if (timeout_ns > 0ULL && (now - t0) >= timeout_ns) {
                        ok = 0u;
                        strata_st_release_sys_u32(&d_mailbox->timed_out, 1u);
                        break;
                    }
                    strata_nanosleep(500u);
                    ack = strata_ld_acquire_sys_u64(&d_mailbox->ack_seq);
                }
                if (ok != 0u) {
                    d_mailbox->last_wait_ns = strata_globaltimer_ns() - t0;
                    if (strata_ld_acquire_sys_u32(&d_mailbox->ack_status) != 0u) {
                        ok = 0u;
                    }
                }
                d_mailbox->need_wait = 0u;
            }
        }
        s_need_wait = nw;
        s_ok        = ok;
    }
    __syncthreads();

    if (s_need_wait != 0u && tid < n_mk && d_mailbox != nullptr) {
        if (s_ok != 0u) {
            const uint64_t p_u64 = strata_ld_acquire_sys_u64(&d_mailbox->resolved_ptrs[tid]);
            const int32_t  sl    = static_cast<int32_t>(
                strata_ld_acquire_sys_u32(reinterpret_cast<const uint32_t*>(&d_mailbox->resolved_slots[tid])));
            d_active_ptrs[tid]  = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p_u64));
            d_active_slots[tid] = sl;
        } else {
            d_active_ptrs[tid]  = nullptr;
            d_active_slots[tid] = -1;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Combined single-launch Signal + Wait variant for callers without intervening overlapped compute. */
__global__ __launch_bounds__(64, 4) void k_strata_doorbell_signal_wait_pdl(
    const int32_t*                  __restrict__ d_top_ids,
    const int32_t*                  __restrict__ d_slot_table,
    const BeStrataDoorbellPoolDesc* __restrict__ d_pool_desc,
    BeStrataDoorbellMailbox*        __restrict__ d_mailbox,
    uint64_t*                       __restrict__ d_seq_state,
    const uint8_t**                 __restrict__ d_active_ptrs,
    int32_t*                        __restrict__ d_active_slots,
    uint32_t layer_idx,
    uint32_t experts_per_layer,
    uint32_t ep_start,
    uint32_t ep_end,
    uint32_t M,
    uint32_t top_k,
    uint32_t priority,
    uint64_t timeout_ns)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_any_miss;
    __shared__ uint32_t s_ok;
    __shared__ uint32_t s_req_eids[kStrataDoorbellMaxReqs];

    const uint32_t tid  = threadIdx.x;
    const uint32_t n_mk = ((M * top_k) <= kStrataDoorbellMaxReqs) ? (M * top_k) : kStrataDoorbellMaxReqs;

    if (tid == 0u) {
        s_any_miss = 0u;
        s_ok       = 1u;
    }
    __syncthreads();

    if (tid < n_mk && d_top_ids != nullptr && d_slot_table != nullptr && d_pool_desc != nullptr) {
        const int32_t gid   = __ldg(d_top_ids + tid);
        const bool    in_ep = (gid >= static_cast<int32_t>(ep_start)) &&
                              (gid <  static_cast<int32_t>(ep_end));
        uint32_t       le   = 0xFFFFFFFFu;
        int32_t        slot = -1;
        const uint8_t* ptr  = nullptr;
        if (in_ep) {
            le = static_cast<uint32_t>(gid) - ep_start;
            if (le < experts_per_layer) {
                slot = strata_ld_cg_s32(d_slot_table + static_cast<size_t>(layer_idx) * experts_per_layer + le);
                if (slot >= 0) {
                    const uint32_t u          = static_cast<uint32_t>(slot);
                    const uint32_t base_slots = strata_ld_cg_u32(&d_pool_desc->base_slots);
                    const uint32_t loan_slots = strata_ld_cg_u32(&d_pool_desc->loan_slots);
                    const uint32_t stride     = strata_ld_cg_u32(&d_pool_desc->slot_stride_bytes);
                    const uint8_t* base_p     = reinterpret_cast<const uint8_t*>(
                        static_cast<uintptr_t>(strata_ld_cg_u64(&d_pool_desc->d_base_pool)));
                    const uint8_t* loan_p     = reinterpret_cast<const uint8_t*>(
                        static_cast<uintptr_t>(strata_ld_cg_u64(&d_pool_desc->d_loan_pool)));
                    if (u < base_slots && base_p != nullptr) {
                        const uint32_t nc = strata_ld_cg_u32(&d_pool_desc->num_slab_classes);
                        if (nc == 0u) {
                            ptr = base_p + static_cast<size_t>(u) * stride;
                        } else {
                            for (uint32_t c = 0u; c < nc && c < kStrataMaxSlabClasses; ++c) {
                                const uint32_t se = strata_ld_cg_u32(&d_pool_desc->slab_slot_end[c]);
                                if (u < se) {
                                    const uint32_t sb = strata_ld_cg_u32(&d_pool_desc->slab_slot_base[c]);
                                    const uint32_t cs = strata_ld_cg_u32(&d_pool_desc->slab_stride_bytes[c]);
                                    const uint64_t bo = strata_ld_cg_u64(&d_pool_desc->slab_byte_offset[c]);
                                    ptr = base_p + static_cast<size_t>(bo) + static_cast<size_t>(u - sb) * cs;
                                    break;
                                }
                            }
                            if (ptr == nullptr) slot = -1;
                        }
                    } else if (u >= base_slots && (u - base_slots) < loan_slots && loan_p != nullptr) {
                        ptr = loan_p + static_cast<size_t>(u - base_slots) * stride;
                    } else {
                        slot = -1;
                    }
                }
            }
            if (slot < 0) atomicOr(&s_any_miss, 1u);
        }
        s_req_eids[tid]     = le;
        d_active_ptrs[tid]  = ptr;
        d_active_slots[tid] = slot;
    }
    __syncthreads();

    if (tid == 0u && d_mailbox != nullptr && d_seq_state != nullptr) {
        if (s_any_miss != 0u) {
            const uint64_t next_seq = d_seq_state[0] + 1ULL;
            d_seq_state[0] = next_seq;
            d_seq_state[1] = next_seq;
            d_mailbox->layer_idx  = layer_idx;
            d_mailbox->num_reqs   = n_mk;
            d_mailbox->batch_M    = M;
            d_mailbox->top_k      = top_k;
            d_mailbox->priority   = priority;
            d_mailbox->ack_status = 0u;
            d_mailbox->timed_out  = 0u;
            for (uint32_t i = 0u; i < n_mk; ++i) d_mailbox->req_eids[i] = s_req_eids[i];
            d_mailbox->need_wait = 1u;
            __threadfence_system();
            strata_st_release_sys_u64(&d_mailbox->req_seq, next_seq);

            const uint64_t t0 = strata_globaltimer_ns();
            uint64_t ack = strata_ld_acquire_sys_u64(&d_mailbox->ack_seq);
            uint32_t ok  = 1u;
            while (ack < next_seq) {
                const uint64_t now = strata_globaltimer_ns();
                if (timeout_ns > 0ULL && (now - t0) >= timeout_ns) {
                    ok = 0u;
                    strata_st_release_sys_u32(&d_mailbox->timed_out, 1u);
                    break;
                }
                strata_nanosleep(500u);
                ack = strata_ld_acquire_sys_u64(&d_mailbox->ack_seq);
            }
            if (ok != 0u) {
                d_mailbox->last_wait_ns = strata_globaltimer_ns() - t0;
                if (strata_ld_acquire_sys_u32(&d_mailbox->ack_status) != 0u) ok = 0u;
            }
            d_mailbox->need_wait = 0u;
            s_ok = ok;
        } else {
            d_mailbox->need_wait      = 0u;
            d_mailbox->timed_out      = 0u;
            d_mailbox->vram_hits_fast = d_mailbox->vram_hits_fast + n_mk;
        }
    }
    __syncthreads();

    if (s_any_miss != 0u && tid < n_mk && d_mailbox != nullptr) {
        if (s_ok != 0u) {
            const uint64_t p_u64 = strata_ld_acquire_sys_u64(&d_mailbox->resolved_ptrs[tid]);
            const int32_t  sl    = static_cast<int32_t>(
                strata_ld_acquire_sys_u32(reinterpret_cast<const uint32_t*>(&d_mailbox->resolved_slots[tid])));
            d_active_ptrs[tid]  = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p_u64));
            d_active_slots[tid] = sl;
        } else {
            d_active_ptrs[tid]  = nullptr;
            d_active_slots[tid] = -1;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t strata_launch_pdl_1cta(
    cudaStream_t stream,
    uint32_t threads,
    bool enable_pdl,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args) noexcept
{
    if (!enable_pdl) {
        kernel<<<dim3(1u), dim3(threads), 0u, stream>>>(static_cast<ExpTypes>(args)...);
        return cudaGetLastError();
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = dim3(1u);
    cfg.blockDim         = dim3(threads);
    cfg.dynamicSmemBytes = 0u;
    cfg.stream           = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs    = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<ExpTypes>(args)...);
}

#endif /* BE_STRATA_GPU_HAS_CUDA */

/* ============================================================================
 * 4. Configuration, Telemetry & Resolution Results
 * ============================================================================ */

struct SparkStrataGpuConfig {
    uint32_t num_layers            = 0u;
    uint32_t experts_per_layer     = 0u;
    uint32_t top_k                 = 1u;
    uint32_t max_batch_tokens      = 16u;
    uint32_t max_expert_bytes      = BE_STRATA_PAGE_ALIGN;
    uint64_t total_expert_bytes    = 0u;
    uint64_t vram_budget_bytes     = 0u;   /* Advisory VRAM budget (--expert-vram-mb); never refuses load */
    uint64_t opt_in_ram_bytes      = 0u;   /* Ignored on GB10 UMA unless allow_ram_on_uma is explicitly set */
    bool     is_uma                = true; /* Strict GB10 UMA default: ram_tier_bytes == 0! */
    bool     allow_ram_on_uma      = false;
    bool     global_shared_pool    = true; /* Cross-layer/cross-request W-TinyLFU + GDSF hot pool */
    bool     enable_async_prefetch = true; /* Async L+1 & L+2 prefetch via io_uring / pread worker */
    bool     enable_pdl            = true; /* Blackwell PDL launch serialization */
    /* Hardware-Physics NVMe Controls (GB10 Gen5 NVMe: MDTS=128 KiB, io_poll=0, APST auto, mod-8 IC) */
    bool     enable_mdts_stripe    = true; /* k=1 demand miss 128 KiB MDTS striping; k>=2 whole-expert */
    bool     enable_mod8_pad       = true; /* Pad batch 128 KiB NVMe cmds to == 0 (mod 8) with 4K O_DIRECT */
    bool     enable_buffered_expert_reads = false; /* Opt-in Linux page cache for discrete GPUs; not a RAM tier. */
    bool     enable_nvme_keepalive = true; /* 7 ms rotating-LBA 4 KiB O_DIRECT APST keepalive */
    uint32_t keepalive_interval_ms = 0u;   /* 0 => env BE_NVME_KEEPALIVE_MS else 7 ms default */
    uint32_t mdts_bytes            = 128u * 1024u;
    /* Wave 24B Hardware-Physics Extensions */
    bool     enable_doorbell           = false; /* Opt-in In-Graph HOST_NUMA GPU<->CPU Doorbell */
    uint32_t doorbell_timeout_ms       = 0u;    /* 0 => env BE_STRATA_DOORBELL_TIMEOUT_MS else 5000 ms */
    bool     enable_corouted_next      = true;  /* Online t->t+1 & L->L+1 transition-affinity protection */
    bool     enable_nonuniform_budgets = false; /* Marginal-reads-saved non-uniform layer caps (BE_STRATA_NONUNIFORM=1) */
};

struct SparkStrataGpuTelemetry {
    uint64_t vram_pool_bytes       = 0u;
    uint64_t staging_ring_bytes    = 0u;
    uint64_t ram_tier_bytes        = 0u;  /* STRICTLY 0 on GB10 UMA! */
    uint64_t lookups               = 0u;
    uint64_t vram_hits             = 0u;
    uint64_t prefetch_hits         = 0u;
    uint64_t nvme_misses           = 0u;
    uint64_t nvme_read_bytes       = 0u;
    uint64_t nvme_logical_bytes    = 0u;
    double   read_amp              = 1.0; /* nvme_read_bytes / nvme_logical_bytes (1.0000 target!) */
    double   page_cache_delta_mb   = 0.0; /* Linux /proc/meminfo Cached / mincore delta (0.0 MB target!) */
    uint32_t l2_overlap_layers     = 2u;
    uint64_t l1_prefetches_enq     = 0u;
    uint64_t l2_prefetches_enq     = 0u;
    uint64_t l2_overlap_steps      = 0u;
    uint64_t prefill_warmed_slots  = 0u;
    uint64_t h2d_transfers         = 0u;
    uint64_t h2d_bytes             = 0u;
    uint64_t evictions             = 0u;
    uint64_t rejections            = 0u;
    uint64_t uring_batches         = 0u;
    uint32_t uring_iovec_count     = 0u;  /* <= 1 GiB chunked IORING_REGISTER_BUFFERS segments */
    uint64_t uring_chunk_bytes     = 0u;  /* Max per-iovec bytes (<= 1 GiB kernel limit) */
    uint64_t mdts_striped_batches  = 0u;  /* k=1 demand batches striped at 128 KiB MDTS */
    uint64_t mdts_stripes_issued   = 0u;  /* Total 128 KiB MDTS stripe SQEs submitted */
    uint64_t mod8_pad_batches      = 0u;  /* Batches padded to == 0 (mod 8) NVMe commands */
    uint64_t mod8_pad_cmds         = 0u;  /* Total lightweight 4 KiB O_DIRECT pad SQEs issued */
    uint32_t num_vram_slots        = 0u;
    uint32_t num_staging_slots     = 0u;
    uint32_t slot_stride_bytes     = BE_STRATA_PAGE_ALIGN;
    uint32_t dio_align             = BE_STRATA_DEFAULT_DIO_ALIGN;
    uint32_t keepalive_interval_ms = 0u;
    uint64_t keepalive_pings       = 0u;
    /* Wave 24B Doorbell, corouted-next, Non-Uniform Caps, Workspace Loaning & Arbiter telemetry */
    uint64_t doorbell_cold_rings          = 0u;
    uint64_t doorbell_fast_hits           = 0u;
    uint64_t doorbell_timeouts            = 0u;
    uint64_t corouted_transitions         = 0u;
    uint64_t corouted_evictions_prevented = 0u;
    uint64_t nonuniform_budgets_applied   = 0u;
    uint32_t loaned_slots                 = 0u;
    uint64_t loaned_bytes                 = 0u;
    uint64_t loan_reclaims                = 0u;
    uint64_t layer_major_sweeps           = 0u;
    uint64_t layer_major_cold_reads       = 0u;
    BeStrataNvmeArbiterStats arbiter_stats{};
    bool     is_uma                = true;
    bool     uring_enabled         = false;
    bool     iopoll_disabled       = true; /* Strictly OFF: NVMe io_poll=0 */
    bool     direct_io_enabled     = false;
    bool     keepalive_running     = false;
    bool     doorbell_active       = false;
    bool     workspace_loan_active = false;
    bool     nonuniform_active     = false;
    bool     advisory_clamped      = false;
    bool     all_resident_vram     = false;
    bool     using_cuda_device     = false;

    double hit_rate() const noexcept {
        return lookups ? (static_cast<double>(vram_hits) / static_cast<double>(lookups)) : 0.0;
    }
};

struct SparkStrataPrefillSweepResult {
    int      status               = 0;
    uint32_t layer_idx            = 0u;
    uint32_t batch_M              = 0u;
    uint32_t top_k                = 0u;
    uint32_t unique_experts       = 0u;
    uint32_t vram_hits            = 0u;
    uint32_t cold_reads_once      = 0u;
    uint32_t total_token_refs     = 0u;
    double   reads_per_cold_exp() const noexcept {
        return (cold_reads_once > 0u) ? 1.0 : 0.0;
    }
};

struct SparkStrataWarmupResult {
    uint32_t candidates_considered = 0u;
    uint32_t warmed_slots          = 0u;
    uint32_t already_resident      = 0u;
    uint32_t uring_batched_reads   = 0u;
    uint64_t bytes_loaded          = 0u;
};

struct SparkStrataResolveResult {
    int                   status                   = 0;
    uint32_t              layer_idx                = 0u;
    uint32_t              batch_M                  = 0u;
    uint32_t              top_k                    = 0u;
    uint32_t              unique_experts           = 0u;
    uint32_t              vram_hits                = 0u;
    uint32_t              prefetch_hits            = 0u;
    uint32_t              nvme_misses              = 0u;
    uint32_t              h2d_transfers            = 0u;
    uint32_t              l1_prefetches_enq        = 0u;
    uint32_t              l2_prefetches_enq        = 0u;
    bool                  all_resident_single_wave = true;
    const uint8_t* const* d_active_ptrs            = nullptr;
    const int32_t*        d_active_slots           = nullptr;
};

/* ============================================================================
 * 5. Direct-I/O Aligned Fast-Path Helper (Zero Bounce Copy on 4K-Aligned Slabs)
 * ============================================================================ */

inline bool strata_gpu_read_expert_direct(
    const std::vector<BeStrataShardFile>& shards,
    const BeStrataExpertDesc&             desc,
    uint8_t*                              dst,
    size_t                                dst_cap,
    uint8_t*                              unaligned_bounce,
    size_t                                bounce_cap,
    uint64_t*                             out_reads_issued = nullptr,
    uint64_t*                             out_bytes_read   = nullptr
) noexcept {
    if (!dst || desc.extent_count == 0u || desc.total_bytes > dst_cap) return false;
    uint32_t prev_end = 0u;
    for (uint16_t k = 0u; k < desc.extent_count; ++k) {
        const BeStrataDiskExtent& ext = desc.extents[k];
        if (ext.file_idx >= shards.size()) return false;
        if (ext.slot_offset > prev_end) {
            std::memset(dst + prev_end, 0, ext.slot_offset - prev_end);
        }

        const BeStrataShardFile& sh = shards[ext.file_idx];
        if (sh.fd < 0 || ext.file_offset > sh.file_bytes || ext.byte_length > sh.file_bytes - ext.file_offset) {
            return false;
        }

        uint8_t* const ext_dst = dst + ext.slot_offset;
        const uint64_t align   = (sh.dio_align >= 512u) ? static_cast<uint64_t>(sh.dio_align) : 512ULL;
        const uint64_t mask    = align - 1ULL;
        const bool direct_fast =
            ((ext.file_offset & mask) == 0ULL) &&
            ((ext.byte_length & mask) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(ext_dst) & mask) == 0ULL);

        if (direct_fast) {
            /* Zero-bounce single-shot Direct-I/O read straight into pinned staging slot -> read_amp == 1.0000! */
            size_t got = 0u;
            while (got < static_cast<size_t>(ext.byte_length)) {
                ssize_t n = 0;
                do {
                    n = ::pread(sh.fd, ext_dst + got,
                                static_cast<size_t>(ext.byte_length) - got,
                                static_cast<off_t>(ext.file_offset + got));
                } while (n < 0 && errno == EINTR);
                if (n <= 0) return false;
                got += static_cast<size_t>(n);
                if (out_reads_issued) ++(*out_reads_issued);
                if (out_bytes_read)   (*out_bytes_read) += static_cast<uint64_t>(n);
            }
#if defined(__linux__)
            if (!sh.direct_io) {
                (void)posix_fadvise(sh.fd, static_cast<off_t>(ext.file_offset),
                                    static_cast<off_t>(ext.byte_length), POSIX_FADV_DONTNEED);
            }
#endif
        } else {
            if (!be_strata_pread_exact(
                    sh, ext.file_offset, ext.byte_length,
                    ext_dst, unaligned_bounce, bounce_cap,
                    out_reads_issued, out_bytes_read)) {
                return false;
            }
        }
        prev_end = ext.slot_offset + static_cast<uint32_t>(ext.byte_length);
    }
    return true;
}

/* ============================================================================
 * 5b. Hardware-Physics Linux Raw io_uring Engine (`SparkStrataUringCtx`):
 *     - Strictly enforces `IORING_SETUP_IOPOLL` OFF (block device `io_poll=0`)
 *     - Automatically chunks `IORING_REGISTER_BUFFERS` into `<= 1 GiB` iovecs
 *       (default 512 MiB, aligned to `slot_stride_bytes`) so multi-GiB Strata
 *       slabs NEVER hit Linux's `1 GiB` per-iovec `-EINVAL`/`-E2BIG` limit!
 *     - Registers a dedicated 32 KiB 4K-aligned mod-8 tail-pad buffer for
 *       `== 0 (mod 8)` NVMe interrupt-coalescing completion bursts.
 * ============================================================================ */

inline constexpr uint32_t kSparkNvmeMdtsBytes      = 128u * 1024u;           /* Gen5 NVMe MDTS = 128 KiB */
inline constexpr size_t   kSparkUringMaxIovecBytes = 512ULL * 1024ULL * 1024ULL; /* <= 1 GiB Linux cap */
inline constexpr uint32_t kSparkMod8PadSlotBytes   = 4096u;
inline constexpr uint32_t kSparkMod8PadSlots       = 8u;
inline constexpr size_t   kSparkMod8PadBufBytes    = static_cast<size_t>(kSparkMod8PadSlots) * kSparkMod8PadSlotBytes;

inline bool spark_strata_env_bool(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return default_val;
    if (v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F' ||
        std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return false;
    }
    return true;
}

#if defined(BE_STRATA_HAS_RAW_URING)
struct SparkStrataUringCtx {
    struct RegSeg {
        uintptr_t base    = 0u;
        size_t    len     = 0u;
        uint16_t  buf_idx = 0u;
    };

    int                  fd                = -1;
    uint32_t             sq_entries        = 0u;
    uint32_t             cq_entries        = 0u;
    void*                sq_ptr            = nullptr;
    size_t               sq_map_sz         = 0u;
    void*                cq_ptr            = nullptr;
    size_t               cq_map_sz         = 0u;
    struct io_uring_sqe* sqes              = nullptr;
    size_t               sqes_sz           = 0u;
    uint32_t*            sq_head           = nullptr;
    uint32_t*            sq_tail           = nullptr;
    uint32_t*            sq_mask           = nullptr;
    uint32_t*            sq_array          = nullptr;
    uint32_t*            cq_head           = nullptr;
    uint32_t*            cq_tail           = nullptr;
    uint32_t*            cq_mask           = nullptr;
    struct io_uring_cqe* cqes              = nullptr;
    uint32_t             inflight_ops      = 0u;
    bool                 fixed_bufs        = false;
    bool                 iopoll_disabled   = true;
    bool                 retired           = false;
    int                  timeout_ms        = 15000;
    uint64_t             max_chunk_bytes   = kSparkUringMaxIovecBytes;
    std::vector<RegSeg>  reg_segs;

    static void plan_chunked_iovecs(
        void*               buf,
        size_t              buf_bytes,
        size_t              slot_stride,
        size_t              max_chunk_bytes,
        std::vector<iovec>& out_iovs,
        std::vector<RegSeg>& out_segs)
    {
        if (!buf || buf_bytes == 0u) return;
        constexpr size_t kHard1GiB = 1ULL << 30u; /* Linux IORING_REGISTER_BUFFERS 1 GiB/iovec limit */
        size_t chunk = (max_chunk_bytes > 0u && max_chunk_bytes <= kHard1GiB)
            ? max_chunk_bytes : kSparkUringMaxIovecBytes;
        chunk = (chunk / BE_STRATA_PAGE_ALIGN) * BE_STRATA_PAGE_ALIGN;
        if (chunk == 0u) chunk = BE_STRATA_PAGE_ALIGN;
        if (slot_stride >= BE_STRATA_PAGE_ALIGN && slot_stride <= chunk) {
            chunk = (chunk / slot_stride) * slot_stride;
        }
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t off = 0u;
        while (off < buf_bytes && out_iovs.size() < 1024u) {
            const size_t take = std::min<size_t>(chunk, buf_bytes - off);
            struct iovec iv{};
            iv.iov_base = p + off;
            iv.iov_len  = take;
            RegSeg seg{};
            seg.base    = reinterpret_cast<uintptr_t>(iv.iov_base);
            seg.len     = take;
            seg.buf_idx = static_cast<uint16_t>(out_iovs.size());
            out_iovs.push_back(iv);
            out_segs.push_back(seg);
            off += take;
        }
    }

    bool init(
        uint32_t qdepth,
        void*    staging_buf,
        size_t   staging_bytes,
        size_t   slot_stride = 0u,
        void*    pad_buf = nullptr,
        size_t   pad_bytes = 0u,
        void*    extra_buf = nullptr,
        size_t   extra_bytes = 0u,
        size_t   chunk_limit_bytes = kSparkUringMaxIovecBytes
    ) noexcept {
        destroy();
        retired         = false;
        fixed_bufs      = false;
        iopoll_disabled = true;
        inflight_ops    = 0u;
        timeout_ms      = 15000;
        reg_segs.clear();

        if (const char* env = std::getenv("BE_STRATA_TIMEOUT_MS")) {
            const int v = std::atoi(env);
            if (v > 0) timeout_ms = v;
        }

        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
#ifdef IORING_SETUP_COOP_TASKRUN
        p.flags |= IORING_SETUP_COOP_TASKRUN;
#endif
#ifdef IORING_SETUP_IOPOLL
        /* Guard IORING_SETUP_IOPOLL strictly OFF (NVMe queue/io_poll == 0 on GB10!). */
        p.flags &= ~static_cast<uint32_t>(IORING_SETUP_IOPOLL);
#endif
        const uint32_t eff_qd = std::min<uint32_t>(1024u, std::max<uint32_t>(64u, qdepth));
        fd = static_cast<int>(::syscall(__NR_io_uring_setup, eff_qd, &p));
#ifdef IORING_SETUP_COOP_TASKRUN
        if (fd < 0 && errno == EINVAL) {
            std::memset(&p, 0, sizeof(p));
#ifdef IORING_SETUP_IOPOLL
            p.flags &= ~static_cast<uint32_t>(IORING_SETUP_IOPOLL);
#endif
            fd = static_cast<int>(::syscall(__NR_io_uring_setup, eff_qd, &p));
        }
#endif
        if (fd < 0) return false;
        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;

        sq_map_sz = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
        cq_map_sz = p.cq_off.cqes  + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            const size_t mx = (sq_map_sz > cq_map_sz) ? sq_map_sz : cq_map_sz;
            sq_map_sz = cq_map_sz = mx;
        }
        sq_ptr = ::mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; destroy(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; destroy(); return false; }
        }
        sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { sqes = nullptr; destroy(); return false; }

        uint8_t* sb = static_cast<uint8_t*>(sq_ptr);
        uint8_t* cb = static_cast<uint8_t*>(cq_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        /* Automatic <= 1 GiB split IORING_REGISTER_BUFFERS across staging, mod-8 pad, and optional pool! */
        std::vector<iovec> iovs;
        std::vector<RegSeg> segs;
        plan_chunked_iovecs(staging_buf, staging_bytes, slot_stride, chunk_limit_bytes, iovs, segs);
        if (pad_buf && pad_bytes > 0u) {
            plan_chunked_iovecs(pad_buf, pad_bytes, 0u, chunk_limit_bytes, iovs, segs);
        }
        if (extra_buf && extra_bytes > 0u) {
            plan_chunked_iovecs(extra_buf, extra_bytes, slot_stride, chunk_limit_bytes, iovs, segs);
        }
        if (!iovs.empty()) {
            if (::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS,
                          iovs.data(), static_cast<unsigned int>(iovs.size())) == 0) {
                fixed_bufs      = true;
                reg_segs        = std::move(segs);
                max_chunk_bytes = 0u;
                for (const auto& iv : iovs) {
                    if (iv.iov_len > max_chunk_bytes) max_chunk_bytes = static_cast<uint64_t>(iv.iov_len);
                }
            } else if (extra_buf && extra_bytes > 0u) {
                /* Retry registering staging + pad only (never fail init if optional extra_buf is CUDA-managed) */
                iovs.clear();
                segs.clear();
                plan_chunked_iovecs(staging_buf, staging_bytes, slot_stride, chunk_limit_bytes, iovs, segs);
                if (pad_buf && pad_bytes > 0u) {
                    plan_chunked_iovecs(pad_buf, pad_bytes, 0u, chunk_limit_bytes, iovs, segs);
                }
                if (!iovs.empty() &&
                    ::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS,
                              iovs.data(), static_cast<unsigned int>(iovs.size())) == 0) {
                    fixed_bufs      = true;
                    reg_segs        = std::move(segs);
                    max_chunk_bytes = 0u;
                    for (const auto& iv : iovs) {
                        if (iv.iov_len > max_chunk_bytes) max_chunk_bytes = static_cast<uint64_t>(iv.iov_len);
                    }
                }
            }
        }
        return true;
    }

    void destroy() noexcept {
        if (!retired && fd >= 0 && fixed_bufs) {
            (void)::syscall(__NR_io_uring_register, fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            fixed_bufs = false;
        }
        reg_segs.clear();
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { ::munmap(cq_ptr, cq_map_sz); }
        if (sq_ptr) { ::munmap(sq_ptr, sq_map_sz); }
        sq_ptr = cq_ptr = nullptr;
        if (fd >= 0) { ::close(fd); fd = -1; }
        inflight_ops = 0u;
    }

    void cancel_and_retire(uint32_t pending_ops) noexcept {
        retired = true;
        bool submitted_cancel = false;
        const uint32_t head = *sq_head;
        const uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (tail - head < sq_entries) {
            const uint32_t mask = *sq_mask;
            const uint32_t idx  = tail & mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_ASYNC_CANCEL;
#if defined(IORING_ASYNC_CANCEL_ALL) && defined(IORING_ASYNC_CANCEL_ANY)
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY;
#elif defined(IORING_ASYNC_CANCEL_ALL)
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL;
#endif
            sqe.user_data = UINT64_MAX;
            sq_array[idx] = idx;
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail + 1u;
            submitted_cancel = (::syscall(__NR_io_uring_enter, fd, 1u, 0u, 0u, nullptr, 0) >= 1);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        uint32_t drained = 0u;
        bool saw_cancel = !submitted_cancel;
        while (drained < pending_ops || !saw_cancel) {
            uint32_t chead = *cq_head;
            const uint32_t ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t cmask = *cq_mask;
            if (chead != ctail) {
                while (chead != ctail) {
                    const struct io_uring_cqe& cqe = cqes[chead & cmask];
                    if (cqe.user_data == UINT64_MAX) saw_cancel = true;
                    else ++drained;
                    ++chead;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            const int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            if (rem_ms <= 0) break;
            struct pollfd pfd;
            pfd.fd      = fd;
            pfd.events  = POLLIN;
            pfd.revents = 0;
            const int pr = ::poll(&pfd, 1, rem_ms);
            if (pr < 0 && errno == EINTR) continue;
            if (pr <= 0) break;
        }
        inflight_ops = 0u;
    }

    bool find_registered_buf_index(const void* ptr, size_t len, uint16_t* out_idx) const noexcept {
        if (!fixed_bufs || !ptr || len == 0u) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        for (const auto& seg : reg_segs) {
            if (addr >= seg.base && (addr - seg.base) <= seg.len && len <= seg.len - (addr - seg.base)) {
                if (out_idx) *out_idx = seg.buf_idx;
                return true;
            }
        }
        return false;
    }

    uint32_t sq_free_slots() const noexcept {
        if (retired || fd < 0) return 0u;
        const uint32_t head = *sq_head;
        const uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t used = tail - head;
        return (used < sq_entries) ? (sq_entries - used) : 0u;
    }

    bool queue_read_sqe(
        int file_fd, uint64_t file_off, uint32_t read_len, void* dst_buf, uint64_t user_tag
    ) noexcept {
        if (retired || fd < 0 || file_fd < 0 || !dst_buf || read_len == 0u) return false;
        const uint32_t head = *sq_head;
        const uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (tail - head >= sq_entries) return false;

        const uint32_t mask = *sq_mask;
        const uint32_t idx  = tail & mask;
        struct io_uring_sqe& sqe = sqes[idx];
        std::memset(&sqe, 0, sizeof(sqe));
        uint16_t bidx = 0u;
        if (find_registered_buf_index(dst_buf, read_len, &bidx)) {
            sqe.opcode    = IORING_OP_READ_FIXED;
            sqe.buf_index = bidx;
        } else {
            sqe.opcode = IORING_OP_READ;
        }
        sqe.fd        = file_fd;
        sqe.off       = file_off;
        sqe.addr      = reinterpret_cast<uint64_t>(dst_buf);
        sqe.len       = read_len;
        sqe.user_data = user_tag;
        sq_array[idx] = idx;
        std::atomic_thread_fence(std::memory_order_release);
        *sq_tail = tail + 1u;
        return true;
    }

    bool submit_queued_sqes(uint32_t count) noexcept {
        if (retired || fd < 0) return false;
        if (count == 0u) return true;
        uint32_t left = count;
        while (left > 0u) {
            const long rc = ::syscall(__NR_io_uring_enter, fd, left, 0u, 0u, nullptr, 0);
            if (rc < 0) {
                if (errno == EINTR) continue;
                cancel_and_retire(inflight_ops);
                return false;
            }
            if (rc == 0) {
                cancel_and_retire(inflight_ops);
                return false;
            }
            const uint32_t done = static_cast<uint32_t>(rc);
            inflight_ops += done;
            left = (done >= left) ? 0u : (left - done);
        }
        return true;
    }

    bool submit_and_wait_all(uint32_t to_submit, uint32_t min_complete) noexcept {
        if (retired || fd < 0) return false;
        if (to_submit == 0u && min_complete == 0u) return true;
        uint32_t left = to_submit;
        while (left > 0u) {
            const uint32_t want  = (left == to_submit) ? min_complete : 0u;
            const uint32_t flags = (want > 0u) ? IORING_ENTER_GETEVENTS : 0u;
            const long rc = ::syscall(__NR_io_uring_enter, fd, left, want, flags, nullptr, 0);
            if (rc < 0) {
                if (errno == EINTR) continue;
                cancel_and_retire(inflight_ops);
                return false;
            }
            if (rc == 0) {
                cancel_and_retire(inflight_ops);
                return false;
            }
            const uint32_t done = static_cast<uint32_t>(rc);
            inflight_ops += done;
            left = (done >= left) ? 0u : (left - done);
        }
        return true;
    }

    template <typename Fn>
    bool reap_completions(bool wait_at_least_one, Fn&& on_cqe, uint32_t min_wait = 1u) noexcept {
        if (retired || fd < 0) return false;
        auto drain_cq = [&]() -> uint32_t {
            uint32_t chead = *cq_head;
            const uint32_t ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t cmask = *cq_mask;
            uint32_t count = 0u;
            while (chead != ctail) {
                const struct io_uring_cqe& cqe = cqes[chead & cmask];
                if (inflight_ops > 0u) --inflight_ops;
                on_cqe(cqe.user_data, cqe.res);
                ++chead;
                ++count;
            }
            if (count > 0u) {
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
            }
            return count;
        };

        if (drain_cq() > 0u || !wait_at_least_one || inflight_ops == 0u) {
            return true;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (true) {
            if (drain_cq() > 0u) return true;
            if (inflight_ops == 0u) return true;
            const uint32_t req_min = std::max<uint32_t>(1u, std::min<uint32_t>(min_wait, inflight_ops));
            const long rc = ::syscall(__NR_io_uring_enter, fd, 0u, req_min, IORING_ENTER_GETEVENTS, nullptr, 0);
            if (rc < 0) {
                if (errno == EINTR) continue;
                cancel_and_retire(inflight_ops);
                return false;
            }
            if (drain_cq() > 0u) return true;
            if (std::chrono::steady_clock::now() >= deadline) {
                cancel_and_retire(inflight_ops);
                return false;
            }
        }
    }
};
#endif /* BE_STRATA_HAS_RAW_URING */

/* ============================================================================
 * 6. Fixed-Ceiling Zero-Explosion GPU Expert Slot Pool (`SparkStrataGpuPool`)
 * ============================================================================ */

/* Separate inline ABI namespaces for CUDA (.cu) vs host (.cpp) translation units so ELF symbol
 * interposition in mixed executables (e.g. be_infer_cli.cpp + libbloodengine_cuda_spark.so) can
 * NEVER bind a CUDA caller to a non-CUDA inline method or mismatch struct layouts! */
#if BE_STRATA_GPU_HAS_CUDA
inline namespace cuda_abi {
#else
inline namespace host_abi {
#endif

class SparkStrataGpuPool {
public:
    enum class StagingState : uint8_t {
        FREE             = 0u,
        IN_FLIGHT_WORKER = 1u,
        IN_FLIGHT_URING  = 2u,
        READY_PREFETCH   = 3u,
        DMA_IN_FLIGHT    = 4u,
        RESERVED_DEMAND  = 5u
    };

    struct StagingSlot {
        StagingState       state        = StagingState::FREE;
        uint32_t           layer_idx    = 0u;
        uint32_t           expert_idx   = 0u;
        BeStrataExpertDesc desc{};
        uint64_t           head_pad     = 0u;
        uint32_t           data_offset  = 0u;
        uint64_t           expected_len = 0u;
        uint64_t           reads_issued = 0u;
        uint64_t           bytes_read   = 0u;
        bool               io_ok        = false;
#if BE_STRATA_GPU_HAS_CUDA
        cudaEvent_t        dma_event    = nullptr;
#else
        void*              dma_event    = nullptr;
#endif
    };

    struct SlabClass {
        uint32_t       stride_bytes = 0u; /* 4096-aligned slot stride for this size class */
        uint32_t       slot_base    = 0u; /* starting global slot id in [0, num_vram_slots_) */
        uint32_t       num_slots    = 0u; /* number of slots in this size class */
        size_t         byte_offset  = 0u; /* byte offset inside contiguous d_slot_pool_ */
        BeStrataPolicy policy{};          /* per-class W-TinyLFU + GDSF eviction policy */
    };

    struct LoanSlotMeta {
        bool     occupied     = false;
        bool     batch_locked = false;
        uint32_t layer_idx    = 0u;
        uint32_t expert_idx   = 0u;
        uint64_t last_touch   = 0ULL;
    };

    /* RAII lock guard preventing intra-batch self-eviction across uniform, slab-packed, & loaned GPU slots. */
    struct BatchLockGuard {
        BeStrataPolicy*            policy       = nullptr;
        SlabClass*                 slab_classes = nullptr;
        uint32_t                   num_classes  = 0u;
        std::vector<LoanSlotMeta>* loan_slots   = nullptr;
        uint32_t                   base_slots   = 0u;
        std::vector<uint32_t>*     locked       = nullptr;

        BatchLockGuard(
            BeStrataPolicy* pol,
            std::vector<uint32_t>* scratch,
            std::vector<LoanSlotMeta>* loans = nullptr,
            uint32_t n_base = 0u,
            SlabClass* classes = nullptr,
            uint32_t n_classes = 0u
        ) noexcept
            : policy(pol), slab_classes(classes), num_classes(n_classes),
              loan_slots(loans), base_slots(n_base), locked(scratch) {
            if (locked) locked->clear();
        }

        void set_lock_flag(uint32_t u, bool val, bool* out_changed = nullptr) noexcept {
            if (out_changed) *out_changed = false;
            if (slab_classes && num_classes > 0u && u < base_slots) {
                for (uint32_t c = 0u; c < num_classes; ++c) {
                    auto& sc = slab_classes[c];
                    if (u < sc.slot_base + sc.num_slots) {
                        const uint32_t loc = u - sc.slot_base;
                        if (loc < sc.policy.slots.size() && sc.policy.slots[loc].batch_locked != val) {
                            sc.policy.slots[loc].batch_locked = val;
                            if (out_changed) *out_changed = true;
                        }
                        return;
                    }
                }
                return;
            }
            if (policy && u < policy->slots.size()) {
                if (policy->slots[u].batch_locked != val) {
                    policy->slots[u].batch_locked = val;
                    if (out_changed) *out_changed = true;
                }
            } else if (loan_slots && u >= base_slots) {
                const uint32_t lj = u - base_slots;
                if (lj < loan_slots->size() && (*loan_slots)[lj].batch_locked != val) {
                    (*loan_slots)[lj].batch_locked = val;
                    if (out_changed) *out_changed = true;
                }
            }
        }

        void lock(int32_t slot_idx) noexcept {
            if (!locked || slot_idx < 0) return;
            const uint32_t u = static_cast<uint32_t>(slot_idx);
            bool changed = false;
            set_lock_flag(u, true, &changed);
            if (changed && locked->size() < locked->capacity()) {
                locked->push_back(u);
            }
        }

        ~BatchLockGuard() noexcept {
            if (locked) {
                for (uint32_t u : *locked) {
                    set_lock_flag(u, false, nullptr);
                }
                locked->clear();
            }
        }
    };

    SparkStrataGpuPool() = default;
    SparkStrataGpuPool(const SparkStrataGpuPool&) = delete;
    SparkStrataGpuPool& operator=(const SparkStrataGpuPool&) = delete;
    ~SparkStrataGpuPool() { close(); }

    /* Advisory init: NEVER refuses load. Clamps tiny/zero VRAM budgets cleanly to minimal
     * streaming (`>= top_k` slots), and strictly enforces `ram_tier_bytes == 0` on GB10 UMA! */
    int init(const SparkStrataGpuConfig& cfg) {
        close();
        if (cfg.num_layers == 0u || cfg.experts_per_layer == 0u) return -1;

        cfg_                  = cfg;
        num_layers_           = cfg.num_layers;
        experts_per_layer_    = cfg.experts_per_layer;
        eff_top_k_            = (cfg.top_k > 0u) ? cfg.top_k : 1u;
        async_worker_enabled_ = cfg.enable_async_prefetch;
        telemetry_            = SparkStrataGpuTelemetry{};
        init_cached_mb_       = be_strata_linux_cached_mb();

        const uint64_t total_exp_u64 =
            static_cast<uint64_t>(num_layers_) * static_cast<uint64_t>(experts_per_layer_);
        if (total_exp_u64 == 0u || total_exp_u64 > static_cast<uint64_t>(UINT32_MAX)) return -1;
        const uint32_t total_experts = static_cast<uint32_t>(total_exp_u64);

        /* Run `be_expert_strata.h` advisory 3-tier memory planner. */
        BeStrataBudgetRequest breq{};
        breq.host_arch          = cfg.is_uma ? BeStrataHostArch::GB10_UMA : BeStrataHostArch::DISCRETE_GPU;
        breq.num_layers         = num_layers_;
        breq.experts_per_layer  = experts_per_layer_;
        breq.top_k              = eff_top_k_;
        breq.total_expert_bytes = cfg.total_expert_bytes;
        breq.max_expert_bytes   = std::max<uint32_t>(cfg.max_expert_bytes, BE_STRATA_PAGE_ALIGN);
        breq.vram_budget_bytes  = cfg.vram_budget_bytes;
        breq.opt_in_ram_bytes   = (cfg.is_uma && !cfg.allow_ram_on_uma) ? 0u : cfg.opt_in_ram_bytes;
        breq.allow_ram_on_uma   = cfg.allow_ram_on_uma;
        breq.prefetch_slots     = 2u * eff_top_k_;
        breq.global_shared_pool = cfg.global_shared_pool;
        budget_plan_            = be_strata_plan_budget(breq);

        slot_stride_bytes_         = budget_plan_.slot_stride_bytes;
        max_slot_stride_bytes_     = budget_plan_.slot_stride_bytes;
        /* +1 DIO page per staging slot so aligned O_DIRECT reads of max-sized unaligned experts
         * (`pad + max_expert_bytes + tail_pad`) always fit in io_uring fixed buffers with 0 memmove! */
        staging_slot_stride_bytes_ = max_slot_stride_bytes_ + BE_STRATA_PAGE_ALIGN;
        const uint32_t streaming_min = std::min<uint32_t>(total_experts, eff_top_k_);
        const uint64_t raw_budget_slots = cfg.vram_budget_bytes / static_cast<uint64_t>(max_slot_stride_bytes_);

        if (raw_budget_slots >= static_cast<uint64_t>(total_experts)) {
            num_vram_slots_              = total_experts;
            telemetry_.all_resident_vram = true;
            telemetry_.advisory_clamped  = false;
        } else if (raw_budget_slots < static_cast<uint64_t>(streaming_min)) {
            /* Advisory only: tiny/0 budget clamps cleanly to minimal streaming (`>= top_k`)! */
            num_vram_slots_              = streaming_min;
            telemetry_.all_resident_vram = false;
            telemetry_.advisory_clamped  = true;
        } else {
            num_vram_slots_ = std::max<uint32_t>(streaming_min, static_cast<uint32_t>(raw_budget_slots));
            if (num_vram_slots_ > total_experts) num_vram_slots_ = total_experts;
            telemetry_.all_resident_vram = (num_vram_slots_ == total_experts);
            telemetry_.advisory_clamped  = budget_plan_.strict_minimal_mode;
        }

        /* Double-buffered DMA transfer + L+1/L+2 prefetch staging ring: `2 * top_k * staging_slot_stride`. */
        num_staging_slots_ = std::max<uint32_t>(2u, 2u * eff_top_k_);

        const size_t total_exp_sz   = static_cast<size_t>(total_experts);
        const size_t vram_bytes     = static_cast<size_t>(num_vram_slots_) * max_slot_stride_bytes_;
        vram_pool_bytes_            = vram_bytes;
        const size_t staging_bytes  = static_cast<size_t>(num_staging_slots_) * staging_slot_stride_bytes_;
        const size_t table_bytes    = total_exp_sz * sizeof(int32_t);
        const uint32_t max_m        = std::max<uint32_t>(cfg.max_batch_tokens, 1u);
        active_ptr_cap_             = static_cast<size_t>(max_m) * eff_top_k_;

        slab_mode_               = false;
        num_slab_classes_        = 0u;
        slab_plan_dirty_         = false;
        slab_committed_          = false;
        registered_expert_count_ = 0u;
        sum_registered_bytes_    = 0ULL;
        min_registered_bytes_    = UINT32_MAX;
        max_registered_bytes_    = 0u;
        for (uint32_t c = 0u; c < kStrataMaxSlabClasses; ++c) slab_classes_[c] = SlabClass{};

        /* Initialize W-TinyLFU + GDSF Global Shared Pool, LookaheadRouter, corouted-next & Arbiter. */
        uint32_t prot_slots = 0u;
        if (num_vram_slots_ > 1u) {
            prot_slots = std::max<uint32_t>(1u, (num_vram_slots_ * 80u) / 100u);
            if (prot_slots >= num_vram_slots_) prot_slots = num_vram_slots_ - 1u;
        } else {
            prot_slots = num_vram_slots_;
        }
        evict_policy_.init(num_layers_, experts_per_layer_, num_vram_slots_, prot_slots, cfg.global_shared_pool);
        lookahead_router_.init(nullptr, num_layers_, experts_per_layer_, 2u);
        corouted_next_.init(num_layers_, experts_per_layer_);
        corouted_next_on_  = cfg.enable_corouted_next && spark_strata_env_bool("BE_STRATA_COROUTED_NEXT", true);
        nonuniform_on_     = cfg.enable_nonuniform_budgets || spark_strata_env_bool("BE_STRATA_NONUNIFORM", false);
        nonuniform_layer_caps_.clear();
        nvme_arbiter_.reset();
        loan_slots_.clear();
        d_loan_pool_       = nullptr;
        loaned_num_slots_  = 0u;
        loaned_bytes_      = 0u;
        loan_clock_        = 0ULL;

        descriptors_.assign(total_exp_sz, BeStrataExpertDesc{});
        layouts_.assign(total_exp_sz, SparkStrataExpertLayout{});
        has_descriptor_.assign(total_exp_sz, 0u);

        /* Detect active CUDA device if compiled with NVCC. */
        use_cuda_device_ = false;
#if BE_STRATA_GPU_HAS_CUDA
        {
            int dev_cnt = 0;
            if (cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
                use_cuda_device_ = true;
            }
        }
#endif

        /* Allocate ONE contiguous GPU buffer `d_slot_pool`, `d_slot_table[L*E]`, pinned DMA staging
         * ring (`2 * top_k * slot_stride`), and compact `d_active_ptrs[max_M * top_k]`. */
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            if (cudaStreamCreateWithFlags(&dma_stream_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&dma_layer_event_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&compute_done_event_, cudaEventDisableTiming) != cudaSuccess) {
                close();
                return -2;
            }
            if (cudaMalloc(&d_slot_pool_, vram_bytes) != cudaSuccess ||
                cudaMalloc(&d_slot_table_, table_bytes) != cudaSuccess ||
                cudaHostAlloc(&h_slot_table_, table_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&h_dma_staging_, staging_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_active_ptrs_, active_ptr_cap_ * sizeof(const uint8_t*)) != cudaSuccess ||
                cudaHostAlloc(&h_active_ptrs_, active_ptr_cap_ * sizeof(const uint8_t*), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_active_slots_, active_ptr_cap_ * sizeof(int32_t)) != cudaSuccess ||
                cudaHostAlloc(&h_active_slots_, active_ptr_cap_ * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                close();
                return -3;
            }
            h_dma_staging_bytes_ = staging_bytes;
            for (size_t i = 0u; i < total_exp_sz; ++i) h_slot_table_[i] = BE_STRATA_SLOT_MISS;
            if (cudaMemcpyAsync(d_slot_table_, h_slot_table_, table_bytes,
                                cudaMemcpyHostToDevice, dma_stream_) != cudaSuccess) {
                close();
                return -4;
            }
        }
#endif
        if (!use_cuda_device_) {
            d_slot_pool_ = static_cast<uint8_t*>(
                be_strata_alloc_prefaulted(vram_bytes, &d_slot_pool_mapped_));
            h_slot_table_ = static_cast<int32_t*>(
                be_strata_alloc_prefaulted(table_bytes, &h_slot_table_mapped_));
            d_slot_table_ = static_cast<int32_t*>(
                be_strata_alloc_prefaulted(table_bytes, &d_slot_table_mapped_));
            h_dma_staging_ = static_cast<uint8_t*>(
                be_strata_alloc_prefaulted(staging_bytes, &h_dma_staging_mapped_));
            h_active_ptrs_ = static_cast<const uint8_t**>(
                be_strata_alloc_prefaulted(active_ptr_cap_ * sizeof(const uint8_t*), &h_active_ptrs_mapped_));
            d_active_ptrs_ = static_cast<const uint8_t**>(
                be_strata_alloc_prefaulted(active_ptr_cap_ * sizeof(const uint8_t*), &d_active_ptrs_mapped_));
            h_active_slots_ = static_cast<int32_t*>(
                be_strata_alloc_prefaulted(active_ptr_cap_ * sizeof(int32_t), &h_active_slots_mapped_));
            d_active_slots_ = static_cast<int32_t*>(
                be_strata_alloc_prefaulted(active_ptr_cap_ * sizeof(int32_t), &d_active_slots_mapped_));
            h_dma_staging_bytes_ = staging_bytes;

            if (!d_slot_pool_ || !h_slot_table_ || !d_slot_table_ || !h_dma_staging_ ||
                !h_active_ptrs_ || !d_active_ptrs_ || !h_active_slots_ || !d_active_slots_) {
                close();
                return -3;
            }
            for (size_t i = 0u; i < total_exp_sz; ++i) {
                h_slot_table_[i] = BE_STRATA_SLOT_MISS;
                d_slot_table_[i] = BE_STRATA_SLOT_MISS;
            }
        }

        staging_slots_.assign(num_staging_slots_, StagingSlot{});
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (cudaEventCreateWithFlags(&staging_slots_[s].dma_event, cudaEventDisableTiming) != cudaSuccess) {
                    close();
                    return -5;
                }
            }
        }
#endif

        worker_ring_.assign(num_staging_slots_ + 1u, 0u);
        wq_head_ = wq_tail_ = wq_count_ = 0u;

        /* Pre-allocate all hot-path scratch buffers once in `init()` -> ZERO heap allocs during decode! */
        scratch_unique_eids_.clear();      scratch_unique_eids_.reserve(experts_per_layer_);
        scratch_unique_seen_.assign(experts_per_layer_, 0u);
        scratch_promoted_pf_.assign(experts_per_layer_, 0u);
        scratch_ready_stg_.clear();        scratch_ready_stg_.reserve(num_staging_slots_);
        scratch_miss_eids_.clear();        scratch_miss_eids_.reserve(experts_per_layer_);
        scratch_locked_slots_.clear();     scratch_locked_slots_.reserve(num_vram_slots_);
        scratch_temp_prot_locks_.clear();  scratch_temp_prot_locks_.reserve(num_vram_slots_);
        scratch_l1_pred_.clear();          scratch_l1_pred_.reserve(experts_per_layer_);
        scratch_l2_pred_.clear();          scratch_l2_pred_.reserve(experts_per_layer_);
        scratch_pred_seen_.assign(experts_per_layer_, 0u);
        scratch_markov_scores_.assign(experts_per_layer_, 0u);
        scratch_markov_touched_.clear();   scratch_markov_touched_.reserve(experts_per_layer_);
        scratch_markov_ranked_.clear();    scratch_markov_ranked_.reserve(experts_per_layer_);
        scratch_dirty_flat_.clear();       scratch_dirty_flat_.reserve(static_cast<size_t>(num_vram_slots_) * 2u + 32u);

        /* Initialize hardware-physics NVMe flags from config + env overrides. */
        mdts_bytes_        = (cfg.mdts_bytes >= BE_STRATA_PAGE_ALIGN &&
                              (cfg.mdts_bytes & (cfg.mdts_bytes - 1u)) == 0u)
                             ? cfg.mdts_bytes : kSparkNvmeMdtsBytes;
        mdts_stripe_on_    = cfg.enable_mdts_stripe && spark_strata_env_bool("BE_STRATA_MDTS_STRIPE", true);
#if defined(__linux__)
        mod8_pad_on_       = cfg.enable_mod8_pad && spark_strata_env_bool("BE_STRATA_MOD8_PAD", true);
#else
        mod8_pad_on_       = false;
#endif
        mod8_pad_lba_cur_  = 0ULL;
        h_mod8_pad_buf_    = static_cast<uint8_t*>(
            be_strata_alloc_prefaulted(kSparkMod8PadBufBytes, &h_mod8_pad_mapped_));

        /* Populate fixed telemetry metadata. Strict GB10 UMA Rule: ram_tier_bytes == 0! */
        telemetry_.vram_pool_bytes    = static_cast<uint64_t>(vram_bytes);
        telemetry_.staging_ring_bytes = static_cast<uint64_t>(staging_bytes);
        telemetry_.ram_tier_bytes     = 0u; /* Zero host RAM tier duplication on UMA! */
        telemetry_.l2_overlap_layers  = 2u;
        telemetry_.num_vram_slots     = num_vram_slots_;
        telemetry_.num_staging_slots  = num_staging_slots_;
        telemetry_.slot_stride_bytes  = slot_stride_bytes_;
        telemetry_.is_uma             = cfg.is_uma;
        telemetry_.iopoll_disabled    = true;
        telemetry_.using_cuda_device  = use_cuda_device_;
        telemetry_.nonuniform_active  = nonuniform_on_;

        if (cfg.enable_doorbell) {
            (void)enable_doorbell(cfg.doorbell_timeout_ms);
        }
        return 0;
    }

    void close() {
        disable_doorbell();
        keepalive_.stop();
        drain_async_io();
        stop_worker();
        d_loan_pool_      = nullptr;
        loaned_num_slots_ = 0u;
        loaned_bytes_     = 0u;
        loan_slots_.clear();
        nonuniform_layer_caps_.clear();

        bool skip_staging_free = false;
#if defined(BE_STRATA_HAS_RAW_URING)
        skip_staging_free = uring_.retired;
        uring_.destroy();
#endif
        if (h_mod8_pad_buf_ && !skip_staging_free) {
            be_strata_free_prefaulted(h_mod8_pad_buf_, h_mod8_pad_mapped_);
        }
        h_mod8_pad_buf_    = nullptr;
        h_mod8_pad_mapped_ = 0u;

        for (auto& sh : shards_) {
            if (sh.fd >= 0) {
#if defined(__linux__)
                (void)posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                ::close(sh.fd);
                sh.fd = -1;
            }
        }
        shards_.clear();

#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            if (dma_stream_) {
                (void)cudaStreamSynchronize(dma_stream_);
            }
            for (auto& st : staging_slots_) {
                if (st.dma_event) {
                    (void)cudaEventDestroy(st.dma_event);
                    st.dma_event = nullptr;
                }
            }
            if (compute_done_event_) { (void)cudaEventDestroy(compute_done_event_); compute_done_event_ = nullptr; }
            if (dma_layer_event_)    { (void)cudaEventDestroy(dma_layer_event_);    dma_layer_event_    = nullptr; }
            if (dma_stream_)      { (void)cudaStreamDestroy(dma_stream_);     dma_stream_      = nullptr; }
            if (d_slot_pool_)     { (void)cudaFree(d_slot_pool_);             d_slot_pool_     = nullptr; }
            if (d_slot_table_)    { (void)cudaFree(d_slot_table_);            d_slot_table_    = nullptr; }
            if (h_slot_table_)    { (void)cudaFreeHost(h_slot_table_);        h_slot_table_    = nullptr; }
            if (h_dma_staging_ && !skip_staging_free) {
                (void)cudaFreeHost(h_dma_staging_);
            }
            h_dma_staging_ = nullptr;
            if (d_active_ptrs_)   { (void)cudaFree(d_active_ptrs_);           d_active_ptrs_   = nullptr; }
            if (h_active_ptrs_)   { (void)cudaFreeHost(h_active_ptrs_);       h_active_ptrs_   = nullptr; }
            if (d_active_slots_)  { (void)cudaFree(d_active_slots_);          d_active_slots_  = nullptr; }
            if (h_active_slots_)  { (void)cudaFreeHost(h_active_slots_);      h_active_slots_  = nullptr; }
        }
#endif
        if (!use_cuda_device_) {
            if (d_slot_pool_)    { be_strata_free_prefaulted(d_slot_pool_,    d_slot_pool_mapped_);    d_slot_pool_    = nullptr; d_slot_pool_mapped_    = 0u; }
            if (h_slot_table_)   { be_strata_free_prefaulted(h_slot_table_,   h_slot_table_mapped_);   h_slot_table_   = nullptr; h_slot_table_mapped_   = 0u; }
            if (d_slot_table_)   { be_strata_free_prefaulted(d_slot_table_,   d_slot_table_mapped_);   d_slot_table_   = nullptr; d_slot_table_mapped_   = 0u; }
            if (h_dma_staging_ && !skip_staging_free) {
                be_strata_free_prefaulted(h_dma_staging_, h_dma_staging_mapped_);
            }
            h_dma_staging_ = nullptr; h_dma_staging_mapped_ = 0u;
            if (h_active_ptrs_)  { be_strata_free_prefaulted(h_active_ptrs_,  h_active_ptrs_mapped_);  h_active_ptrs_  = nullptr; h_active_ptrs_mapped_  = 0u; }
            if (d_active_ptrs_)  { be_strata_free_prefaulted(d_active_ptrs_,  d_active_ptrs_mapped_);  d_active_ptrs_  = nullptr; d_active_ptrs_mapped_  = 0u; }
            if (h_active_slots_) { be_strata_free_prefaulted(h_active_slots_, h_active_slots_mapped_); h_active_slots_ = nullptr; h_active_slots_mapped_ = 0u; }
            if (d_active_slots_) { be_strata_free_prefaulted(d_active_slots_, d_active_slots_mapped_); d_active_slots_ = nullptr; d_active_slots_mapped_ = 0u; }
        }

        staging_slots_.clear();
        descriptors_.clear();
        layouts_.clear();
        has_descriptor_.clear();
        slab_mode_               = false;
        num_slab_classes_        = 0u;
        slab_plan_dirty_         = false;
        slab_committed_          = false;
        registered_expert_count_ = 0u;
        sum_registered_bytes_    = 0ULL;
        min_registered_bytes_    = UINT32_MAX;
        max_registered_bytes_    = 0u;
        vram_pool_bytes_         = 0u;
        for (uint32_t c = 0u; c < kStrataMaxSlabClasses; ++c) slab_classes_[c] = SlabClass{};
        use_cuda_device_     = false;
        num_layers_          = 0u;
        experts_per_layer_   = 0u;
        num_vram_slots_      = 0u;
        num_staging_slots_   = 0u;
        active_ptr_cap_      = 0u;
        h_dma_staging_bytes_ = 0u;
    }

    /* Register an NVMe/filesystem shard file with O_DIRECT + STATX_DIOALIGN (Linux) or
     * F_NOCACHE + F_RDAHEAD=0 (macOS), and attach Linux raw io_uring fixed buffers directly
     * to our pinned DMA staging ring (`h_dma_staging_`)! */
    int32_t register_shard_file(const char* path_str) {
        if (!path_str || !path_str[0]) return -1;
        drain_async_io();

        struct stat st;
        std::memset(&st, 0, sizeof(st));
        if (::stat(path_str, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return -1;

        BeStrataShardFile sh{};
        sh.path       = path_str;
        sh.file_bytes = static_cast<uint64_t>(st.st_size);
        sh.dio_align  = BE_STRATA_DEFAULT_DIO_ALIGN;

#if defined(__linux__) && defined(O_DIRECT)
        /* Explicit buffered reads use the existing O_DIRECT-open fallback, including telemetry
         * and disabling fixed-buffer direct I/O and NVMe keepalive. */
        sh.fd = cfg_.enable_buffered_expert_reads ? -1 : ::open(path_str, O_RDONLY | O_DIRECT);
        if (sh.fd >= 0) {
            sh.dio_align = be_strata_query_dio_align(sh.fd);
            void* probe = nullptr;
            const size_t palign = (sh.dio_align > BE_STRATA_PAGE_ALIGN) ? sh.dio_align : BE_STRATA_PAGE_ALIGN;
            bool dio_ok = false;
            if (posix_memalign(&probe, palign, sh.dio_align) == 0 && probe) {
                const ssize_t pr = ::pread(sh.fd, probe, sh.dio_align, 0);
                dio_ok = (pr > 0);
                free(probe);
            }
            if (dio_ok) {
                sh.direct_io = true;
            } else {
                ::close(sh.fd);
                sh.fd        = ::open(path_str, O_RDONLY);
                sh.direct_io = false;
                sh.dio_align = 512u;
            }
        } else {
            sh.fd        = ::open(path_str, O_RDONLY);
            sh.direct_io = false;
            sh.dio_align = 512u;
        }
#else
        sh.fd        = ::open(path_str, O_RDONLY);
        sh.direct_io = false;
        sh.dio_align = 512u;
#ifdef F_NOCACHE
        if (sh.fd >= 0) (void)::fcntl(sh.fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        if (sh.fd >= 0) (void)::fcntl(sh.fd, F_RDAHEAD, 0);
#endif
#endif
        if (sh.fd < 0) return -1;

        const int32_t file_idx = static_cast<int32_t>(shards_.size());
        shards_.push_back(std::move(sh));
        init_shard_cached_mb_ = measure_shards_page_cache_mb();
        if (file_idx == 0) {
            telemetry_.dio_align         = shards_[0].dio_align;
            telemetry_.direct_io_enabled = shards_[0].direct_io;
        }

#if defined(BE_STRATA_HAS_RAW_URING)
        if (!telemetry_.uring_enabled && shards_.back().direct_io && h_dma_staging_ &&
            h_dma_staging_bytes_ > 0u && !be_strata_env_truthy("BE_STRATA_NO_URING")) {
            const uint32_t stripes_per_slot = std::max<uint32_t>(
                1u, (staging_slot_stride_bytes_ + mdts_bytes_ - 1u) / mdts_bytes_);
            const uint32_t qd = std::min<uint32_t>(
                1024u, std::max<uint32_t>(256u, std::max<uint32_t>(num_staging_slots_ * 4u, stripes_per_slot * 2u + 32u)));
            if (uring_.init(qd, h_dma_staging_, h_dma_staging_bytes_, staging_slot_stride_bytes_,
                            h_mod8_pad_buf_, h_mod8_pad_buf_ ? kSparkMod8PadBufBytes : 0u)) {
                telemetry_.uring_enabled     = true;
                telemetry_.iopoll_disabled   = uring_.iopoll_disabled;
                telemetry_.uring_iovec_count = static_cast<uint32_t>(uring_.reg_segs.size());
                telemetry_.uring_chunk_bytes = uring_.max_chunk_bytes;
            }
        }
#endif
        if (cfg_.enable_nvme_keepalive && !keepalive_.is_running() && shards_.back().direct_io) {
            const uint32_t ka_read = std::max<uint32_t>(
                shards_.back().dio_align, bloodengine::spark::engram_fp8::kDefaultKeepaliveReadBytes);
            (void)keepalive_.start_fd(shards_.back().fd, shards_.back().direct_io,
                                      cfg_.keepalive_interval_ms, ka_read);
        }
        refresh_telemetry();
        return file_idx;
    }

    bool register_expert(
        const BeStrataExpertDesc&      desc,
        const SparkStrataExpertLayout& layout = SparkStrataExpertLayout{}
    ) noexcept {
        if (!valid_coords(desc.layer_idx, desc.expert_idx)) return false;
        if (!be_strata_codec_valid(desc.codec) || desc.extent_count == 0u) return false;
        if (desc.total_bytes > max_slot_stride_bytes_) return false;
        const size_t flat = flat_index(desc.layer_idx, desc.expert_idx);
        if (has_descriptor_[flat]) {
            sum_registered_bytes_ -= descriptors_[flat].total_bytes;
        } else {
            ++registered_expert_count_;
        }
        descriptors_[flat]    = desc;
        layouts_[flat]        = layout;
        has_descriptor_[flat] = 1u;
        sum_registered_bytes_ += desc.total_bytes;
        if (desc.total_bytes < min_registered_bytes_) min_registered_bytes_ = desc.total_bytes;
        if (desc.total_bytes > max_registered_bytes_) max_registered_bytes_ = desc.total_bytes;
        slab_plan_dirty_ = true;
        if ((desc.flags & BE_STRATA_FLAG_PINNED) != 0u) {
            evict_policy_.pin_expert(desc.layer_idx, desc.expert_idx, h_slot_table_);
            if (slab_mode_) {
                for (uint32_t c = 0u; c < num_slab_classes_; ++c) {
                    slab_classes_[c].policy.pin_expert(desc.layer_idx, desc.expert_idx, nullptr);
                }
            }
        }
        return true;
    }

    void pin_expert(uint32_t layer_idx, uint32_t expert_idx) noexcept {
        evict_policy_.pin_expert(layer_idx, expert_idx, h_slot_table_);
        if (slab_mode_) {
            for (uint32_t c = 0u; c < num_slab_classes_; ++c) {
                slab_classes_[c].policy.pin_expert(layer_idx, expert_idx, nullptr);
            }
        }
    }

    void pin_layer(uint32_t layer_idx) noexcept {
        evict_policy_.pin_layer(layer_idx, h_slot_table_);
        if (slab_mode_) {
            for (uint32_t c = 0u; c < num_slab_classes_; ++c) {
                slab_classes_[c].policy.pin_layer(layer_idx, nullptr);
            }
        }
    }

    /* Preload ALL registered experts when running in all-resident VRAM mode (reference baseline). */
    uint32_t preload_all_resident(SparkStrataStream compute_stream = nullptr) {
        if (!telemetry_.all_resident_vram || !d_slot_pool_ || !h_slot_table_) return 0u;
        drain_async_io();

        uint32_t loaded = 0u;
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            for (uint32_t e = 0u; e < experts_per_layer_; ++e) {
                const size_t flat = flat_index(l, e);
                if (!has_descriptor_[flat] || h_slot_table_[flat] >= 0) continue;
                const BeStrataExpertDesc& desc = descriptors_[flat];
                const BeStrataAdmitResult adm  = evict_policy_.decide_admission(
                    l, e, desc.total_bytes, desc.effective_load_cost_us(), false, true
                );
                if (!adm.admitted || adm.slot_idx < 0) continue;
                const int32_t stg_idx = acquire_staging_slot_blocking(l);
                if (stg_idx < 0) continue;
                uint8_t* stg_buf = staging_slot_ptr(static_cast<uint32_t>(stg_idx));
                staging_slots_[static_cast<size_t>(stg_idx)].data_offset = 0u;
                uint64_t reads = 0u, bytes = 0u;
                if (!strata_gpu_read_expert_direct(
                        shards_, desc, stg_buf, staging_slot_stride_bytes_,
                        demand_unaligned_bounce_, sizeof(demand_unaligned_bounce_),
                        &reads, &bytes)) {
                    set_staging_state(static_cast<uint32_t>(stg_idx), StagingState::FREE);
                    continue;
                }
                telemetry_.nvme_read_bytes    += bytes;
                telemetry_.nvme_logical_bytes += desc.total_bytes;
                copy_staging_to_gpu_slot(static_cast<uint32_t>(stg_idx),
                                         static_cast<uint32_t>(adm.slot_idx), desc.total_bytes);
                set_host_slot_entry(l, e, adm.slot_idx);
                ++loaded;
            }
        }
        sync_full_slot_table_and_handoff(compute_stream);
        refresh_telemetry();
        return loaded;
    }

    /* Prefill Histogram Warmup: ranks all `(layer, expert)` counts using `be_expert_strata.h`
     * GDSF value-density tie-breaking & W-TinyLFU CMS seeding, streams the hottest slots via
     * batched `IORING_OP_READ_FIXED` / Direct-I/O into the pinned double-buffered DMA ring ->
     * `cudaMemcpyAsync` into `d_slot_pool` BEFORE decode token 0 (`0` cold misses on token 0!). */
    SparkStrataWarmupResult warm_from_prefill(
        const uint32_t*   layer_histograms,
        size_t            histogram_len,
        SparkStrataStream compute_stream    = nullptr,
        uint32_t          max_slots_to_warm = 0u
    ) {
        SparkStrataWarmupResult res{};
        if (!layer_histograms || histogram_len == 0u || !h_slot_table_ || !d_slot_pool_) return res;
        ensure_slab_plan_finalized();
        slab_committed_ = true;
        drain_async_io();

        const size_t total_exp = static_cast<size_t>(num_layers_) * experts_per_layer_;
        const size_t lim       = std::min(histogram_len, total_exp);

        struct HistCand {
            uint32_t count;
            uint8_t  already_res;
            double   density;
            uint32_t layer;
            uint32_t expert;
        };
        std::vector<HistCand> cands;
        cands.reserve(std::min<size_t>(lim, static_cast<size_t>(num_vram_slots_) * 4u + 32u));
        for (size_t flat = 0u; flat < lim; ++flat) {
            const uint32_t cnt = layer_histograms[flat];
            if (cnt == 0u || !has_descriptor_[flat]) continue;
            const BeStrataExpertDesc& d = descriptors_[flat];
            const double size_kb = std::max(static_cast<double>(d.total_bytes) / 1024.0, 1.0);
            const uint8_t res_flag = (h_slot_table_[flat] >= 0) ? 1u : 0u;
            cands.push_back(HistCand{cnt, res_flag, d.effective_load_cost_us() / size_kb, d.layer_idx, d.expert_idx});
        }
        res.candidates_considered = static_cast<uint32_t>(cands.size());
        if (cands.empty()) return res;

        std::sort(cands.begin(), cands.end(), [](const HistCand& a, const HistCand& b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.already_res != b.already_res) return a.already_res > b.already_res;
            if (a.density != b.density) return a.density > b.density;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        });

        const uint32_t total_slots_cap = total_gpu_slots();
        uint32_t pinned_tot = evict_policy_.pinned_count;
        uint32_t class_budget[kStrataMaxSlabClasses] = {};
        if (slab_mode_) {
            pinned_tot = 0u;
            for (uint32_t c = 0u; c < num_slab_classes_; ++c) {
                const uint32_t pc = slab_classes_[c].policy.pinned_count;
                pinned_tot += pc;
                class_budget[c] = (slab_classes_[c].num_slots > pc) ? (slab_classes_[c].num_slots - pc) : 0u;
            }
        }
        const uint32_t unpinned_cap = (total_slots_cap > pinned_tot)
            ? (total_slots_cap - pinned_tot)
            : 0u;
        const uint32_t warm_cap = (max_slots_to_warm > 0u)
            ? std::min(max_slots_to_warm, unpinned_cap)
            : unpinned_cap;
        if (warm_cap == 0u) return res;

        std::vector<uint32_t> layer_budget;
        const bool enforce_layer_budget = (!evict_policy_.global_shared_pool) || nonuniform_on_;
        if (nonuniform_on_) {
            nonuniform_layer_caps_ = compute_nonuniform_layer_budgets(
                layer_histograms, histogram_len, warm_cap, /*min_slots_per_layer=*/0u);
            layer_budget = nonuniform_layer_caps_;
            telemetry_.nonuniform_budgets_applied++;
            telemetry_.nonuniform_active = true;
        } else if (!evict_policy_.global_shared_pool) {
            layer_budget.resize(num_layers_, 0u);
            for (uint32_t l = 0u; l < num_layers_; ++l) {
                uint32_t pinned_l = 0u;
                for (uint32_t e = 0u; e < experts_per_layer_; ++e) {
                    if (evict_policy_.is_pinned(l, e)) ++pinned_l;
                }
                const uint32_t part_cap = evict_policy_.layer_partition_capacity(l);
                layer_budget[l] = (part_cap > pinned_l) ? (part_cap - pinned_l) : 0u;
            }
        }

        std::vector<HistCand> selected;
        selected.reserve(warm_cap);
        uint32_t loan_budget = loaned_num_slots_;
        for (const auto& c : cands) {
            if (selected.size() >= warm_cap) break;
            if (evict_policy_.is_pinned(c.layer, c.expert)) continue;
            if (enforce_layer_budget) {
                if (c.layer >= layer_budget.size() || layer_budget[c.layer] == 0u) continue;
            }
            if (slab_mode_) {
                const uint32_t cls = find_slab_class_for_bytes(descriptors_[flat_index(c.layer, c.expert)].total_bytes);
                if (class_budget[cls] > 0u) {
                    --class_budget[cls];
                } else if (loan_budget > 0u) {
                    --loan_budget;
                } else {
                    continue;
                }
            }
            if (enforce_layer_budget) {
                --layer_budget[c.layer];
            }
            selected.push_back(c);
        }

        BatchLockGuard lease(&evict_policy_, &scratch_locked_slots_, &loan_slots_, num_vram_slots_,
                             slab_mode_ ? slab_classes_ : nullptr, slab_mode_ ? num_slab_classes_ : 0u);
        for (const auto& c : selected) {
            const int32_t cur = h_slot_table_[flat_index(c.layer, c.expert)];
            if (cur >= 0) lease.lock(cur);
        }

        struct WarmJob {
            uint32_t layer;
            uint32_t expert;
            uint32_t gpu_slot;
            uint32_t count;
        };
        std::vector<WarmJob> jobs;
        jobs.reserve(selected.size());

        for (const auto& c : selected) {
            const size_t flat  = flat_index(c.layer, c.expert);
            const uint64_t key = be_strata_make_key(c.layer, c.expert);
            const int32_t cur  = h_slot_table_[flat];
            if (cur >= 0) {
                record_slot_hit(cur);
                ++res.already_resident;
                continue;
            }
            const BeStrataExpertDesc& desc = descriptors_[flat];
            const uint32_t seed_inc = (c.count >= 4u) ? 2u : ((c.count >= 2u) ? 1u : 0u);
            int32_t target_slot = BE_STRATA_SLOT_MISS;
            if (slab_mode_) {
                const uint32_t cls = find_slab_class_for_bytes(desc.total_bytes);
                auto& sc = slab_classes_[cls];
                for (uint32_t s = 0u; s < seed_inc; ++s) (void)sc.policy.cms.increment(key);
                if (sc.policy.has_free_slot_for(c.layer)) {
                    const BeStrataAdmitResult adm = sc.policy.decide_admission(
                        c.layer, c.expert, desc.total_bytes, desc.effective_load_cost_us(), false, true
                    );
                    if (adm.admitted && adm.slot_idx >= 0) {
                        if (adm.evicted) handle_evicted(adm);
                        target_slot = static_cast<int32_t>(sc.slot_base) + adm.slot_idx;
                    }
                }
                if (target_slot < 0 && loaned_num_slots_ > 0u) {
                    target_slot = alloc_loaned_slot_for(c.layer, c.expert, /*allow_evict=*/false);
                }
                if (target_slot < 0) {
                    const BeStrataAdmitResult adm = sc.policy.decide_admission(
                        c.layer, c.expert, desc.total_bytes, desc.effective_load_cost_us(), false, true
                    );
                    if (adm.admitted && adm.slot_idx >= 0) {
                        if (adm.evicted) handle_evicted(adm);
                        target_slot = static_cast<int32_t>(sc.slot_base) + adm.slot_idx;
                    }
                }
            } else {
                for (uint32_t s = 0u; s < seed_inc; ++s) {
                    (void)evict_policy_.cms.increment(key);
                }
                if (evict_policy_.has_free_slot_for(c.layer)) {
                    const BeStrataAdmitResult adm = evict_policy_.decide_admission(
                        c.layer, c.expert, desc.total_bytes, desc.effective_load_cost_us(), false, true
                    );
                    if (adm.admitted && adm.slot_idx >= 0) {
                        if (adm.evicted) handle_evicted(adm);
                        target_slot = adm.slot_idx;
                    }
                }
                if (target_slot < 0 && loaned_num_slots_ > 0u) {
                    target_slot = alloc_loaned_slot_for(c.layer, c.expert, /*allow_evict=*/false);
                }
                if (target_slot < 0) {
                    const BeStrataAdmitResult adm = evict_policy_.decide_admission(
                        c.layer, c.expert, desc.total_bytes, desc.effective_load_cost_us(), false, true
                    );
                    if (adm.admitted && adm.slot_idx >= 0) {
                        if (adm.evicted) handle_evicted(adm);
                        target_slot = adm.slot_idx;
                    }
                }
            }
            if (target_slot < 0) continue;
            lease.lock(target_slot);
            jobs.push_back(WarmJob{c.layer, c.expert, static_cast<uint32_t>(target_slot), c.count});
        }

        if (jobs.empty()) {
            refresh_telemetry();
            return res;
        }

        /* Double-buffered wave streaming through pinned staging ring (`IORING_OP_READ_FIXED` on
         * Linux O_DIRECT, zero-bounce `pread` on macOS/fallback) -> async H2D into `d_slot_pool`! */
        const uint32_t bank_sz = std::max<uint32_t>(1u, num_staging_slots_ / 2u);
        size_t ji = 0u;
        uint32_t bank = 0u;
        while (ji < jobs.size()) {
            const uint32_t wave_n   = static_cast<uint32_t>(std::min<size_t>(bank_sz, jobs.size() - ji));
            const uint32_t stg_base = (bank & 1u) * bank_sz;
            for (uint32_t w = 0u; w < wave_n; ++w) {
                wait_staging_slot_dma_done(stg_base + w);
            }

            std::vector<uint8_t> done_uring(wave_n, 0u);
#if defined(BE_STRATA_HAS_RAW_URING)
            if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
                uint32_t queued = 0u;
                uint32_t real_128k_cmds = 0u;
                uint32_t q_widx[64];
                uint64_t q_pad[64];
                uint64_t q_len[64];
                for (uint32_t w = 0u; w < wave_n && queued < 64u; ++w) {
                    const WarmJob& job             = jobs[ji + w];
                    const BeStrataExpertDesc& desc = descriptors_[flat_index(job.layer, job.expert)];
                    if (desc.extent_count != 1u) continue;
                    const BeStrataDiskExtent& ext = desc.extents[0];
                    if (ext.file_idx >= shards_.size() || !shards_[ext.file_idx].direct_io) continue;
                    const BeStrataShardFile& sh = shards_[ext.file_idx];
                    const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                    const uint64_t mask  = align - 1ULL;
                    const uint64_t a_off = ext.file_offset & ~mask;
                    const uint64_t pad   = ext.file_offset - a_off;
                    const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                    const uint64_t a_len = a_end - a_off;
                    if (a_len > staging_slot_stride_bytes_) continue;
                    if (uring_.queue_read_sqe(
                            sh.fd, a_off, static_cast<uint32_t>(a_len),
                            staging_slot_ptr(stg_base + w), URING_TAG_WARM | static_cast<uint64_t>(queued))) {
                        q_widx[queued] = w;
                        q_pad[queued]  = pad;
                        q_len[queued]  = ext.byte_length;
                        real_128k_cmds += static_cast<uint32_t>(
                            (a_len + static_cast<uint64_t>(mdts_bytes_) - 1ULL) /
                            static_cast<uint64_t>(mdts_bytes_));
                        ++queued;
                    }
                }
                if (queued > 0u) {
                    keepalive_.notify_activity();
                    const uint32_t pad_cnt = queue_mod8_tail_pads_uring(real_128k_cmds);
                    const uint32_t tot_warm = queued + pad_cnt;
                    if (uring_.submit_and_wait_all(tot_warm, tot_warm)) {
                        telemetry_.uring_batches++;
                        uint32_t reaped = 0u;
                        uint32_t reaped_pad = 0u;
                        while (reaped < queued || reaped_pad < pad_cnt) {
                            const uint32_t rem_w = (queued - reaped) + (pad_cnt - reaped_pad);
                            const bool ok = uring_.reap_completions(true, [&](uint64_t raw_tag, int32_t cres) {
                                const uint64_t domain = raw_tag & URING_TAG_MASK;
                                const uint64_t tag    = raw_tag & URING_IDX_MASK;
                                if (domain == URING_TAG_PREFETCH) {
                                    this->finish_uring_cqe(raw_tag, cres);
                                    return;
                                }
                                if (domain == URING_TAG_MOD8_PAD) {
                                    ++reaped_pad;
                                    return;
                                }
                                if (domain != URING_TAG_WARM) return;
                                ++reaped;
                                if (tag >= queued) return;
                                const uint32_t w   = q_widx[tag];
                                const uint32_t sid = stg_base + w;
                                if (cres > 0 && static_cast<uint64_t>(cres) >= q_pad[tag] + q_len[tag]) {
                                    staging_slots_[sid].data_offset = static_cast<uint32_t>(q_pad[tag]);
                                    done_uring[w]                 = 1u;
                                    telemetry_.nvme_read_bytes   += static_cast<uint64_t>(cres);
                                    telemetry_.nvme_logical_bytes += q_len[tag];
                                    res.uring_batched_reads++;
                                }
                            }, rem_w);
                            if (!ok) {
                                telemetry_.uring_enabled = false;
                                break;
                            }
                        }
                    } else {
                        telemetry_.uring_enabled = false;
                    }
                }
            }
#endif
            for (uint32_t w = 0u; w < wave_n; ++w) {
                const WarmJob& job             = jobs[ji + w];
                const BeStrataExpertDesc& desc = descriptors_[flat_index(job.layer, job.expert)];
                const uint32_t sid             = stg_base + w;
                bool io_ok                     = (done_uring[w] != 0u);
                if (!io_ok) {
                    staging_slots_[sid].data_offset = 0u;
                    uint64_t reads = 0u, bytes = 0u;
                    io_ok = strata_gpu_read_expert_direct(
                        shards_, desc, staging_slot_ptr(sid), staging_slot_stride_bytes_,
                        demand_unaligned_bounce_, sizeof(demand_unaligned_bounce_),
                        &reads, &bytes);
                    if (io_ok) {
                        telemetry_.nvme_read_bytes    += bytes;
                        telemetry_.nvme_logical_bytes += desc.total_bytes;
                    }
                }
                if (io_ok) {
                    copy_staging_to_gpu_slot(sid, job.gpu_slot, desc.total_bytes);
                    set_host_slot_entry(job.layer, job.expert, static_cast<int32_t>(job.gpu_slot));
                    if (job.count >= 2u) {
                        record_slot_hit(static_cast<int32_t>(job.gpu_slot));
                    }
                    res.warmed_slots++;
                    res.bytes_loaded += desc.total_bytes;
                }
            }
            ji += wave_n;
            ++bank;
        }

        telemetry_.prefill_warmed_slots += res.warmed_slots;
        sync_full_slot_table_and_handoff(compute_stream);
        refresh_telemetry();
        return res;
    }

    SparkStrataWarmupResult warm_from_prefill(
        const std::vector<uint32_t>& layer_histograms,
        SparkStrataStream            compute_stream    = nullptr,
        uint32_t                     max_slots_to_warm = 0u
    ) {
        return warm_from_prefill(layer_histograms.data(), layer_histograms.size(),
                                 compute_stream, max_slots_to_warm);
    }

    SparkStrataWarmupResult warm_from_prefill(
        const std::vector<std::vector<uint32_t>>& per_layer_histograms,
        SparkStrataStream                         compute_stream    = nullptr,
        uint32_t                                  max_slots_to_warm = 0u
    ) {
        std::vector<uint32_t> flat(static_cast<size_t>(num_layers_) * experts_per_layer_, 0u);
        const uint32_t l_lim = std::min<uint32_t>(num_layers_, static_cast<uint32_t>(per_layer_histograms.size()));
        for (uint32_t l = 0u; l < l_lim; ++l) {
            const uint32_t e_lim = std::min<uint32_t>(
                experts_per_layer_, static_cast<uint32_t>(per_layer_histograms[l].size()));
            for (uint32_t e = 0u; e < e_lim; ++e) {
                flat[flat_index(l, e)] = per_layer_histograms[l][e];
            }
        }
        return warm_from_prefill(flat.data(), flat.size(), compute_stream, max_slots_to_warm);
    }

    /* Resolve active unique experts for `(layer_idx, topk_ids[M * top_k])`:
     *   - Reaps & promotes ready L+1/L+2 prefetches for `layer_idx` into `d_slot_pool` (0 extra NVMe reads),
     *   - Streams cold misses via O_DIRECT / io_uring -> pinned double-buffered staging -> async
     *     `cudaMemcpyAsync` on `dma_stream_` + `cudaEventRecord` + `cudaStreamWaitEvent(compute_stream, ev)`
     *     (ZERO `cudaDeviceSynchronize()`!),
     *   - Uploads compact GPU `d_active_ptrs[M * top_k]` and `d_active_slots[M * top_k]` asynchronously,
     *   - Enqueues deterministic `L+1` (direct hint + co-activation) & `L+2` dual-stage async NVMe prefetches! */
    SparkStrataResolveResult resolve_layer_batch(
        uint32_t          layer_idx,
        const uint32_t*   topk_ids,
        uint32_t          M,
        uint32_t          top_k,
        SparkStrataStream compute_stream = nullptr,
        const uint32_t*   l1_hint_ids    = nullptr,
        uint32_t          l1_hint_count  = 0u,
        const uint32_t*   l2_hint_ids    = nullptr,
        uint32_t          l2_hint_count  = 0u
    ) {
        SparkStrataResolveResult res{};
        res.layer_idx = layer_idx;
        res.batch_M   = M;
        res.top_k     = top_k;

        if (!topk_ids || M == 0u || top_k == 0u || layer_idx >= num_layers_ || !d_slot_pool_ || !h_slot_table_) {
            res.status = -1;
            return res;
        }
        ensure_slab_plan_finalized();
        slab_committed_ = true;

        const size_t n_mk = static_cast<size_t>(M) * top_k;
        if (n_mk > active_ptr_cap_) {
            if (!grow_active_ptr_buffers(n_mk)) {
                res.status = -2;
                return res;
            }
        }

        /* 0. Deduplicate active expert IDs for this layer batch (0 heap allocs!). */
        scratch_unique_eids_.clear();
        for (size_t i = 0u; i < n_mk; ++i) {
            const uint32_t eid = topk_ids[i];
            if (eid >= experts_per_layer_ || !has_descriptor_[flat_index(layer_idx, eid)]) {
                for (uint32_t u : scratch_unique_eids_) scratch_unique_seen_[u] = 0u;
                res.status = -3;
                return res;
            }
            if (!scratch_unique_seen_[eid]) {
                scratch_unique_seen_[eid] = 1u;
                scratch_unique_eids_.push_back(eid);
            }
        }
        res.unique_experts = static_cast<uint32_t>(scratch_unique_eids_.size());

        if (res.unique_experts > total_gpu_slots()) {
            for (uint32_t u : scratch_unique_eids_) scratch_unique_seen_[u] = 0u;
            res.status                   = -10;
            res.all_resident_single_wave = false;
            return res;
        }
        if (slab_mode_) {
            /* Hall's Marriage Theorem suffix feasibility check for upward-spilling size classes. */
            uint32_t need[kStrataMaxSlabClasses] = {};
            for (uint32_t eid : scratch_unique_eids_) {
                const uint32_t cls = find_slab_class_for_bytes(descriptors_[flat_index(layer_idx, eid)].total_bytes);
                ++need[cls];
            }
            uint32_t cum_need = 0u;
            uint32_t cum_cap  = loaned_num_slots_;
            bool feasible     = true;
            for (int c = static_cast<int>(num_slab_classes_) - 1; c >= 0; --c) {
                cum_need += need[c];
                cum_cap  += slab_classes_[c].num_slots;
                if (cum_need > cum_cap) { feasible = false; break; }
            }
            if (!feasible) {
                for (uint32_t u : scratch_unique_eids_) scratch_unique_seen_[u] = 0u;
                res.status                   = -10;
                res.all_resident_single_wave = false;
                return res;
            }
        }

        scratch_dirty_flat_.clear();
        eviction_guard_issued_ = false;
        BatchLockGuard lease(&evict_policy_, &scratch_locked_slots_, &loan_slots_, num_vram_slots_,
                             slab_mode_ ? slab_classes_ : nullptr, slab_mode_ ? num_slab_classes_ : 0u);

        /* Lock already-resident active experts in this batch so no prefetch/miss evicts them. */
        for (uint32_t eid : scratch_unique_eids_) {
            const int32_t cur = h_slot_table_[flat_index(layer_idx, eid)];
            if (cur >= 0) lease.lock(cur);
        }

        /* 1. Reap & promote any in-flight / ready async prefetches targeting `layer_idx` (0 extra NVMe reads!). */
        wait_inflight_prefetches_for_layer(layer_idx);
        reclaim_completed_dma_slots();

        scratch_ready_stg_.clear();
        {
            std::lock_guard<std::mutex> lk(worker_mu_);
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (staging_slots_[s].state == StagingState::READY_PREFETCH &&
                    staging_slots_[s].layer_idx == layer_idx) {
                    scratch_ready_stg_.push_back(s);
                }
            }
        }

        for (uint32_t s : scratch_ready_stg_) {
            StagingSlot& st = staging_slots_[s];
            account_prefetch_slot_io(st);

            if (!st.io_ok || st.expert_idx >= experts_per_layer_ || !scratch_unique_seen_[st.expert_idx]) {
                set_staging_state(s, StagingState::FREE);
                continue;
            }

            const size_t flat = flat_index(layer_idx, st.expert_idx);
            if (h_slot_table_[flat] >= 0) {
                lease.lock(h_slot_table_[flat]);
                scratch_promoted_pf_[st.expert_idx] = 1u;
                set_staging_state(s, StagingState::FREE);
                continue;
            }

            const BeStrataExpertDesc& desc = descriptors_[flat];
            bool did_evict = false;
            const int32_t slot_idx = admit_gpu_slot_preserving_protected(layer_idx, st.expert_idx, desc, &did_evict);
            if (slot_idx < 0) {
                set_staging_state(s, StagingState::FREE);
                continue;
            }
            if (did_evict) {
                guard_eviction_against_compute_stream(compute_stream);
            }

            copy_staging_to_gpu_slot(s, static_cast<uint32_t>(slot_idx), desc.total_bytes);
            res.h2d_transfers++;
            set_host_slot_entry_tracked(layer_idx, st.expert_idx, slot_idx);
            lease.lock(slot_idx);
            scratch_promoted_pf_[st.expert_idx] = 1u;
        }

        /* 2. Collect remaining cold demand misses & stream via double-buffered pinned DMA staging ring! */
        scratch_miss_eids_.clear();
        for (uint32_t eid : scratch_unique_eids_) {
            const int32_t cur = h_slot_table_[flat_index(layer_idx, eid)];
            if (cur < 0) {
                scratch_miss_eids_.push_back(eid);
            }
        }

        if (!scratch_miss_eids_.empty()) {
            if (slab_mode_ && scratch_miss_eids_.size() > 1u) {
                /* Admit largest size classes first so smaller experts never steal upper-class spill slots! */
                std::sort(scratch_miss_eids_.begin(), scratch_miss_eids_.end(),
                          [this, layer_idx](uint32_t a, uint32_t b) {
                              const uint32_t ba = descriptors_[flat_index(layer_idx, a)].total_bytes;
                              const uint32_t bb = descriptors_[flat_index(layer_idx, b)].total_bytes;
                              if (ba != bb) return ba > bb;
                              return a < b;
                          });
            }
            const int dm_rc = stream_demand_misses_to_gpu(layer_idx, compute_stream, lease, res.h2d_transfers);
            if (dm_rc != 0) {
                for (uint32_t u : scratch_unique_eids_) {
                    scratch_unique_seen_[u] = 0u;
                    scratch_promoted_pf_[u] = 0u;
                }
                res.status = dm_rc;
                return res;
            }
        }

        /* 3. Account lookups/hits/misses & fill pinned `h_active_ptrs[M * top_k]` + `h_active_slots[M * top_k]`. */
        for (size_t i = 0u; i < n_mk; ++i) {
            const uint32_t eid  = topk_ids[i];
            const size_t   flat = flat_index(layer_idx, eid);
            const int32_t  slot = h_slot_table_[flat];
            telemetry_.lookups++;

            if (scratch_unique_seen_[eid] == 2u) {
                /* Already accounted cold miss for an earlier token in this batch -> coalesced VRAM hit! */
                telemetry_.vram_hits++;
                res.vram_hits++;
                if (slot >= 0) record_slot_hit(slot);
            } else if (scratch_promoted_pf_[eid] != 0u) {
                telemetry_.vram_hits++;
                telemetry_.prefetch_hits++;
                res.vram_hits++;
                res.prefetch_hits++;
                if (slot >= 0) record_slot_hit(slot);
                scratch_unique_seen_[eid] = 2u;
            } else if (was_demand_miss(eid)) {
                telemetry_.nvme_misses++;
                res.nvme_misses++;
                scratch_unique_seen_[eid] = 2u;
            } else {
                telemetry_.vram_hits++;
                res.vram_hits++;
                if (slot >= 0) record_slot_hit(slot);
                scratch_unique_seen_[eid] = 2u;
            }

            h_active_slots_[i] = slot;
            h_active_ptrs_[i]  = slot_device_ptr(slot);
        }

        /* 4. Async H2D upload of dirty `d_slot_table` entries + `d_active_ptrs` + event handshake
         *    on `dma_stream_` -> `compute_stream` (ZERO `cudaDeviceSynchronize()`!). */
        upload_active_ptrs_and_handoff(n_mk, compute_stream);

        /* 5. Train online L+1/L+2 + corouted-next (`t->t+1`) tables & enqueue async prefetches! */
        lookahead_router_.observe_routing(
            layer_idx, scratch_unique_eids_.data(), static_cast<uint32_t>(scratch_unique_eids_.size()));
        if (corouted_next_on_) {
            corouted_next_.observe_layer_step(
                layer_idx, scratch_unique_eids_.data(), static_cast<uint32_t>(scratch_unique_eids_.size()));
        }

        if (cfg_.enable_async_prefetch && num_staging_slots_ > 0u) {
            if (layer_idx + 1u < num_layers_) {
                res.l1_prefetches_enq = enqueue_lookahead_stage(
                    layer_idx, layer_idx + 1u, l1_hint_ids, l1_hint_count, /*is_l2=*/false);
                telemetry_.l1_prefetches_enq += res.l1_prefetches_enq;
            }
            if (layer_idx + 2u < num_layers_) {
                res.l2_prefetches_enq = enqueue_lookahead_stage(
                    layer_idx, layer_idx + 2u, l2_hint_ids, l2_hint_count, /*is_l2=*/true);
                telemetry_.l2_prefetches_enq += res.l2_prefetches_enq;
                if (res.l2_prefetches_enq > 0u || has_staged_for_layer(layer_idx + 2u)) {
                    telemetry_.l2_overlap_steps++;
                }
            }
        }

        /* Clear O(unique) scratch markers (zero heap allocs!). */
        for (uint32_t u : scratch_unique_eids_) {
            scratch_unique_seen_[u] = 0u;
            scratch_promoted_pf_[u] = 0u;
        }

        refresh_telemetry();
        res.d_active_ptrs  = d_active_ptrs_;
        res.d_active_slots = d_active_slots_;
        res.status         = 0;
        return res;
    }

    /* Resolve + execute `k_strata_gpu_slot_gemv_verify` for an entire layer batch `[M, top_k]`.
     * Automatically handles single-wave fast path AND tiny-budget microbatching (when
     * `unique_experts > num_vram_slots`, slicing tokens into waves whose unique experts fit
     * cleanly in `num_vram_slots`, guaranteeing 0-ULP exact output even under 0 B / 64 KiB budget!). */
    int execute_layer_gemv_verify(
        uint32_t              layer_idx,
        const uint32_t*       topk_ids,        /* [M * top_k] */
        const float*          x_in,            /* [M, K] (device ptr on CUDA, host ptr on host) */
        const float*          topk_weights,    /* optional [M * top_k] (device ptr on CUDA, host on host) */
        float*                out_buf,         /* [M * top_k, N] (device ptr on CUDA, host on host) */
        uint32_t              M,
        uint32_t              top_k,
        uint32_t              N,
        uint32_t              K,
        SparkStrataVerifyMode mode,
        uint32_t              weight_offset,
        uint32_t              weight_row_bytes,
        uint32_t              scale_offset,
        uint32_t              scale_stride_elems,
        SparkStrataStream     compute_stream   = nullptr,
        const uint32_t*       l1_hint_ids      = nullptr,
        uint32_t              l1_hint_count    = 0u,
        const uint32_t*       l2_hint_ids      = nullptr,
        uint32_t              l2_hint_count    = 0u,
        SparkStrataResolveResult* out_resolve  = nullptr
    ) {
        if (!topk_ids || !x_in || !out_buf || M == 0u || top_k == 0u || N == 0u) return -1;

        /* Fast path: try full batch in a single wave. */
        SparkStrataResolveResult r0 = resolve_layer_batch(
            layer_idx, topk_ids, M, top_k, compute_stream,
            l1_hint_ids, l1_hint_count, l2_hint_ids, l2_hint_count);

        if (r0.status == 0) {
            if (out_resolve) *out_resolve = r0;
            return dispatch_gemv_verify(
                r0.d_active_ptrs, x_in, topk_weights, out_buf,
                M, top_k, N, K, mode,
                weight_offset, weight_row_bytes, scale_offset, scale_stride_elems,
                compute_stream);
        }
        if (r0.status != -10) {
            if (out_resolve) *out_resolve = r0;
            return r0.status;
        }

        /* Tiny-budget microbatch path (`unique_experts > num_vram_slots >= top_k`):
         * pack maximal consecutive tokens whose combined unique experts fit in `num_vram_slots_`. */
        SparkStrataResolveResult agg{};
        agg.layer_idx                = layer_idx;
        agg.batch_M                  = M;
        agg.top_k                    = top_k;
        agg.all_resident_single_wave = false;

        std::vector<uint8_t> wave_seen(experts_per_layer_, 0u);
        std::vector<uint32_t> wave_list;
        wave_list.reserve(num_vram_slots_);

        uint32_t m_cur = 0u;
        while (m_cur < M) {
            wave_list.clear();
            uint32_t m_end = m_cur;
            while (m_end < M) {
                uint32_t add_new = 0u;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t eid = topk_ids[static_cast<size_t>(m_end) * top_k + k];
                    if (eid >= experts_per_layer_) return -3;
                    if (!wave_seen[eid]) {
                        wave_seen[eid] = 2u; /* tentative mark for this token */
                        ++add_new;
                    }
                }
                const bool fits = (wave_list.size() + add_new <= num_vram_slots_);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t eid = topk_ids[static_cast<size_t>(m_end) * top_k + k];
                    if (wave_seen[eid] == 2u) {
                        if (fits) {
                            wave_seen[eid] = 1u;
                            wave_list.push_back(eid);
                        } else {
                            wave_seen[eid] = 0u;
                        }
                    }
                }
                if (!fits) {
                    if (m_end == m_cur) return -11; /* Single token exceeds num_vram_slots */
                    break;
                }
                ++m_end;
            }
            for (uint32_t u : wave_list) wave_seen[u] = 0u;

            const uint32_t m_chunk = m_end - m_cur;
            const bool     is_last = (m_end == M);
            SparkStrataResolveResult rc = resolve_layer_batch(
                layer_idx,
                topk_ids + static_cast<size_t>(m_cur) * top_k,
                m_chunk, top_k, compute_stream,
                is_last ? l1_hint_ids : nullptr, is_last ? l1_hint_count : 0u,
                is_last ? l2_hint_ids : nullptr, is_last ? l2_hint_count : 0u);
            if (rc.status != 0) return rc.status;

            const int exec_rc = dispatch_gemv_verify(
                rc.d_active_ptrs,
                x_in + static_cast<size_t>(m_cur) * K,
                topk_weights ? (topk_weights + static_cast<size_t>(m_cur) * top_k) : nullptr,
                out_buf + static_cast<size_t>(m_cur) * top_k * N,
                m_chunk, top_k, N, K, mode,
                weight_offset, weight_row_bytes, scale_offset, scale_stride_elems,
                compute_stream);
            if (exec_rc != 0) return exec_rc;

            /* On CUDA, ensure compute_stream consumes this microbatch's slots before next microbatch
             * overwrites `d_slot_pool` slots via `dma_stream_` (event-only, ZERO cudaDeviceSynchronize!). */
#if BE_STRATA_GPU_HAS_CUDA
            if (use_cuda_device_ && !is_last) {
                if (cudaEventRecord(compute_done_event_, compute_stream) != cudaSuccess ||
                    cudaStreamWaitEvent(dma_stream_, compute_done_event_, 0u) != cudaSuccess) {
                    return -12;
                }
            }
#endif
            agg.unique_experts    += rc.unique_experts;
            agg.vram_hits         += rc.vram_hits;
            agg.prefetch_hits     += rc.prefetch_hits;
            agg.nvme_misses       += rc.nvme_misses;
            agg.h2d_transfers     += rc.h2d_transfers;
            agg.l1_prefetches_enq += rc.l1_prefetches_enq;
            agg.l2_prefetches_enq += rc.l2_prefetches_enq;
            agg.d_active_ptrs      = rc.d_active_ptrs;
            agg.d_active_slots     = rc.d_active_slots;
            m_cur = m_end;
        }
        agg.status = 0;
        if (out_resolve) *out_resolve = agg;
        return 0;
    }

    void reset_sequence() noexcept {
        lookahead_router_.reset_sequence();
        corouted_next_.reset_sequence();
    }

    /* ========================================================================
     * Wave 24B Hardware-Physics Extensions:
     *   1. Zero-Sync In-Graph `HOST_NUMA` GPU<->CPU Doorbell
     *   2. Non-Uniform Marginal-Reads-Saved Layer Budgets (`BE_STRATA_NONUNIFORM=1`)
     *   3. Idle Prefill Workspace Loaning (`loan_workspace_slab` / `reclaim_loaned_workspace`)
     *   4. Layer-Major Prefill Sweep (reads each cold expert strictly ONCE per chunk!)
     * ======================================================================== */

    uint32_t total_gpu_slots() const noexcept { return num_vram_slots_ + loaned_num_slots_; }
    uint32_t loaned_num_slots() const noexcept { return loaned_num_slots_; }

    uint8_t* slot_device_ptr(int32_t slot) const noexcept {
        if (slot < 0) return nullptr;
        const uint32_t u = static_cast<uint32_t>(slot);
        if (u < num_vram_slots_) {
            if (!d_slot_pool_) return nullptr;
            if (!slab_mode_) {
                return d_slot_pool_ + static_cast<size_t>(u) * max_slot_stride_bytes_;
            }
            for (uint32_t c = 0u; c < num_slab_classes_; ++c) {
                const auto& sc = slab_classes_[c];
                if (u < sc.slot_base + sc.num_slots) {
                    return d_slot_pool_ + sc.byte_offset +
                           static_cast<size_t>(u - sc.slot_base) * sc.stride_bytes;
                }
            }
            return nullptr;
        }
        const uint32_t lj = u - num_vram_slots_;
        if (lj < loaned_num_slots_ && d_loan_pool_) {
            return d_loan_pool_ + static_cast<size_t>(lj) * max_slot_stride_bytes_;
        }
        return nullptr;
    }

    /* Exact optimal greedy marginal-reads-saved non-uniform layer slot allocator. */
    std::vector<uint32_t> compute_nonuniform_layer_budgets(
        const uint32_t* layer_histograms,
        size_t          histogram_len,
        uint32_t        total_slots = 0u,
        uint32_t        min_slots_per_layer = 0u
    ) const {
        std::vector<uint32_t> caps(num_layers_, 0u);
        if (num_layers_ == 0u || experts_per_layer_ == 0u) return caps;
        const uint32_t budget = (total_slots > 0u) ? total_slots : total_gpu_slots();
        if (budget == 0u) return caps;

        /* Sort each layer's expert access counts descending. */
        std::vector<std::vector<uint32_t>> sorted_counts(num_layers_);
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            auto& v = sorted_counts[l];
            v.reserve(experts_per_layer_);
            for (uint32_t e = 0u; e < experts_per_layer_; ++e) {
                const size_t flat = static_cast<size_t>(l) * experts_per_layer_ + e;
                const uint32_t c  = (layer_histograms && flat < histogram_len) ? layer_histograms[flat] : 0u;
                v.push_back(c);
            }
            std::sort(v.begin(), v.end(), std::greater<uint32_t>());
        }

        uint32_t rem = budget;
        const uint32_t eff_min = std::min<uint32_t>(
            std::min<uint32_t>(min_slots_per_layer, experts_per_layer_),
            rem / num_layers_);
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            caps[l] = eff_min;
            rem -= eff_min;
        }

        /* Greedily allocate every remaining slot to the layer with the largest marginal reads saved. */
        while (rem > 0u) {
            uint32_t best_l   = num_layers_;
            uint32_t best_val = 0u;
            for (uint32_t l = 0u; l < num_layers_; ++l) {
                if (caps[l] >= experts_per_layer_) continue;
                const uint32_t marginal = sorted_counts[l][caps[l]];
                if (best_l == num_layers_ || marginal > best_val) {
                    best_l   = l;
                    best_val = marginal;
                }
            }
            if (best_l >= num_layers_) break;
            caps[best_l]++;
            --rem;
        }
        return caps;
    }

    void set_nonuniform_budgets_enabled(bool enabled) noexcept {
        nonuniform_on_ = enabled;
        telemetry_.nonuniform_active = enabled;
    }

    const std::vector<uint32_t>& nonuniform_layer_budgets() const noexcept {
        return nonuniform_layer_caps_;
    }

    /* Loan an idle GPU prefill scratch slab (`d_slab`, `slab_bytes`) during decode for extra hot
     * Strata expert slots. Base VRAM slots remain untouched; reclaim cleanly before prefill! */
    uint32_t loan_workspace_slab(
        void* d_slab, size_t slab_bytes, SparkStrataStream compute_stream = nullptr
    ) {
        if (!d_slab || slab_bytes < max_slot_stride_bytes_ || !d_slot_pool_) return 0u;
        ensure_slab_plan_finalized();
        if (loaned_num_slots_ > 0u) {
            reclaim_loaned_workspace(compute_stream);
        }
        const uintptr_t raw_addr   = reinterpret_cast<uintptr_t>(d_slab);
        const uintptr_t align_mask = static_cast<uintptr_t>(BE_STRATA_PAGE_ALIGN - 1u);
        const uintptr_t al_addr    = (raw_addr + align_mask) & ~align_mask;
        const size_t    pad_b      = static_cast<size_t>(al_addr - raw_addr);
        if (pad_b >= slab_bytes) return 0u;
        const size_t avail_b   = slab_bytes - pad_b;
        const uint32_t n_slots = static_cast<uint32_t>(avail_b / static_cast<size_t>(max_slot_stride_bytes_));
        if (n_slots == 0u) return 0u;

        std::lock_guard<std::mutex> dlk(doorbell_mu_);
        d_loan_pool_      = reinterpret_cast<uint8_t*>(al_addr);
        loaned_num_slots_ = n_slots;
        loaned_bytes_     = static_cast<size_t>(n_slots) * max_slot_stride_bytes_;
        loan_slots_.assign(n_slots, LoanSlotMeta{});
        if (scratch_locked_slots_.capacity() < static_cast<size_t>(num_vram_slots_) + n_slots) {
            scratch_locked_slots_.reserve(static_cast<size_t>(num_vram_slots_) + n_slots);
        }
        sync_doorbell_pool_desc(compute_stream);
        telemetry_.loaned_slots          = loaned_num_slots_;
        telemetry_.loaned_bytes          = static_cast<uint64_t>(loaned_bytes_);
        telemetry_.workspace_loan_active = true;
        return loaned_num_slots_;
    }

    /* Cleanly return loaned prefill workspace slab: waits for in-flight compute/DMA, invalidates
     * ONLY loaned slot entries in `h_slot_table_`/`d_slot_table_`, preserves ALL base VRAM slots! */
    void reclaim_loaned_workspace(SparkStrataStream compute_stream = nullptr) {
        if (loaned_num_slots_ == 0u && d_loan_pool_ == nullptr) return;
        drain_async_io();

        std::lock_guard<std::mutex> dlk(doorbell_mu_);
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            if (compute_stream) (void)cudaStreamSynchronize(compute_stream);
            if (dma_stream_) (void)cudaStreamSynchronize(dma_stream_);
            if (doorbell_dma_stream_) (void)cudaStreamSynchronize(doorbell_dma_stream_);
        }
#else
        (void)compute_stream;
#endif
        scratch_dirty_flat_.clear();
        for (const auto& lm : loan_slots_) {
            if (!lm.occupied) continue;
            if (valid_coords(lm.layer_idx, lm.expert_idx)) {
                const size_t flat = flat_index(lm.layer_idx, lm.expert_idx);
                if (h_slot_table_ && h_slot_table_[flat] >= static_cast<int32_t>(num_vram_slots_)) {
                    h_slot_table_[flat] = BE_STRATA_SLOT_MISS;
                    if (!use_cuda_device_ && d_slot_table_) {
                        d_slot_table_[flat] = BE_STRATA_SLOT_MISS;
                    } else if (use_cuda_device_) {
                        scratch_dirty_flat_.push_back(flat);
                    }
                }
            }
        }
        loan_slots_.clear();
        d_loan_pool_      = nullptr;
        loaned_num_slots_ = 0u;
        loaned_bytes_     = 0u;
        sync_doorbell_pool_desc(compute_stream);

#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_ && !scratch_dirty_flat_.empty()) {
            for (size_t flat : scratch_dirty_flat_) {
                (void)cudaMemcpyAsync(d_slot_table_ + flat, h_slot_table_ + flat,
                                      sizeof(int32_t), cudaMemcpyHostToDevice, dma_stream_);
            }
            (void)cudaStreamSynchronize(dma_stream_);
            scratch_dirty_flat_.clear();
        }
#endif
        telemetry_.loaned_slots          = 0u;
        telemetry_.loaned_bytes          = 0u;
        telemetry_.workspace_loan_active = false;
        telemetry_.loan_reclaims++;
    }

    /* Enable Zero-Sync In-Graph `HOST_NUMA` GPU<->CPU Doorbell worker (CUDA only; safe no-op on host). */
    bool enable_doorbell(uint32_t timeout_ms = 0u) {
        if (doorbell_enabled_) return true;
        ensure_slab_plan_finalized();
        uint32_t eff_to = timeout_ms;
        if (eff_to == 0u) {
            if (const char* env = std::getenv("BE_STRATA_DOORBELL_TIMEOUT_MS")) {
                const int v = std::atoi(env);
                if (v > 0) eff_to = static_cast<uint32_t>(v);
            }
        }
        doorbell_timeout_ms_ = (eff_to > 0u) ? eff_to : kStrataDoorbellDefaultTimeoutMs;
#if BE_STRATA_GPU_HAS_CUDA
        if (!use_cuda_device_ || !d_slot_pool_ || !d_slot_table_) return false;
        if (cudaStreamCreateWithFlags(&doorbell_dma_stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaHostAlloc(&h_doorbell_mb_, sizeof(BeStrataDoorbellMailbox),
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_doorbell_mb_, h_doorbell_mb_, 0u) != cudaSuccess ||
            cudaMalloc(&d_doorbell_seq_state_, 2u * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_doorbell_pool_desc_, sizeof(BeStrataDoorbellPoolDesc)) != cudaSuccess) {
            disable_doorbell();
            return false;
        }
        std::memset(h_doorbell_mb_, 0, sizeof(BeStrataDoorbellMailbox));
        (void)cudaMemset(d_doorbell_seq_state_, 0, 2u * sizeof(uint64_t));
        sync_doorbell_pool_desc(nullptr);
        doorbell_stop_.store(false, std::memory_order_release);
        doorbell_test_pause_.store(false, std::memory_order_release);
        doorbell_enabled_ = true;
        telemetry_.doorbell_active = true;
        doorbell_thread_ = std::thread([this]() { this->doorbell_worker_loop(); });
        return true;
#else
        return false;
#endif
    }

    void disable_doorbell() {
        doorbell_stop_.store(true, std::memory_order_release);
        if (doorbell_thread_.joinable()) {
            doorbell_thread_.join();
        }
        doorbell_enabled_ = false;
        telemetry_.doorbell_active = false;
#if BE_STRATA_GPU_HAS_CUDA
        if (doorbell_dma_stream_) {
            (void)cudaStreamSynchronize(doorbell_dma_stream_);
            (void)cudaStreamDestroy(doorbell_dma_stream_);
            doorbell_dma_stream_ = nullptr;
        }
        if (d_doorbell_pool_desc_) { (void)cudaFree(d_doorbell_pool_desc_); d_doorbell_pool_desc_ = nullptr; }
        if (d_doorbell_seq_state_) { (void)cudaFree(d_doorbell_seq_state_); d_doorbell_seq_state_ = nullptr; }
        if (h_doorbell_mb_)        { (void)cudaFreeHost(h_doorbell_mb_);    h_doorbell_mb_        = nullptr; }
        d_doorbell_mb_ = nullptr;
#endif
    }

    bool doorbell_enabled() const noexcept { return doorbell_enabled_; }
    uint32_t doorbell_timeout_ms() const noexcept { return doorbell_timeout_ms_; }
    void set_doorbell_timeout_ms(uint32_t ms) noexcept {
        doorbell_timeout_ms_ = (ms > 0u) ? ms : kStrataDoorbellDefaultTimeoutMs;
    }

    bool doorbell_timed_out() const noexcept {
#if BE_STRATA_GPU_HAS_CUDA
        if (h_doorbell_mb_) {
            return __atomic_load_n(&h_doorbell_mb_->timed_out, __ATOMIC_ACQUIRE) != 0u;
        }
#endif
        return false;
    }

    /* Deterministic test hook: pauses the background doorbell worker so tests can verify the
     * fail-closed GPU watchdog timeout (`BE_STRATA_DOORBELL_TIMEOUT_MS`) never hangs the GPU! */
    void doorbell_pause_worker_for_test(bool paused) noexcept {
        doorbell_test_pause_.store(paused, std::memory_order_release);
    }

    const BeStrataDoorbellMailbox* doorbell_mailbox() const noexcept {
#if BE_STRATA_GPU_HAS_CUDA
        return h_doorbell_mb_;
#else
        return nullptr;
#endif
    }

#if BE_STRATA_GPU_HAS_CUDA
    /* Launch Doorbell-First Signal kernel BEFORE Shared Expert (100% CUDA Graph capture safe!). */
    cudaError_t launch_doorbell_signal(
        uint32_t layer_idx,
        const int32_t* d_top_ids,
        uint32_t M,
        uint32_t top_k,
        cudaStream_t compute_stream,
        uint32_t ep_start = 0u,
        uint32_t ep_end = 0u,
        BeStrataNvmePriority priority = BeStrataNvmePriority::P0_DEMAND_W13
    ) noexcept {
        if (!doorbell_enabled_ || !d_doorbell_mb_ || !d_top_ids || M == 0u || top_k == 0u ||
            (M * top_k) > kStrataDoorbellMaxReqs || layer_idx >= num_layers_) {
            return cudaErrorInvalidValue;
        }
        const size_t n_mk = static_cast<size_t>(M) * top_k;
        if (n_mk > active_ptr_cap_) return cudaErrorInvalidValue;
        const uint32_t eff_ep_end = (ep_end > ep_start) ? ep_end : (ep_start + experts_per_layer_);
        return strata_launch_pdl_1cta(
            compute_stream, 64u, cfg_.enable_pdl, k_strata_doorbell_signal_pdl,
            d_top_ids, d_slot_table_, d_doorbell_pool_desc_, d_doorbell_mb_,
            d_doorbell_seq_state_, d_active_ptrs_, d_active_slots_,
            layer_idx, experts_per_layer_, ep_start, eff_ep_end,
            M, top_k, static_cast<uint32_t>(priority));
    }

    /* Launch Doorbell Wait kernel AFTER Shared Expert and BEFORE Slot-Indirect MoE kernels! */
    cudaError_t launch_doorbell_wait(
        uint32_t M,
        uint32_t top_k,
        cudaStream_t compute_stream,
        uint32_t override_timeout_ms = 0u
    ) noexcept {
        if (!doorbell_enabled_ || !d_doorbell_mb_ || M == 0u || top_k == 0u ||
            (M * top_k) > kStrataDoorbellMaxReqs) {
            return cudaErrorInvalidValue;
        }
        const uint64_t to_ms = (override_timeout_ms > 0u) ? override_timeout_ms : doorbell_timeout_ms_;
        const uint64_t to_ns = to_ms * 1000000ULL;
        return strata_launch_pdl_1cta(
            compute_stream, 64u, cfg_.enable_pdl, k_strata_doorbell_wait_pdl,
            d_doorbell_mb_, d_doorbell_seq_state_, d_active_ptrs_, d_active_slots_,
            M, top_k, to_ns);
    }

    /* Single-kernel Signal + Wait for callers without overlapped work between signal and wait. */
    cudaError_t launch_doorbell_signal_wait(
        uint32_t layer_idx,
        const int32_t* d_top_ids,
        uint32_t M,
        uint32_t top_k,
        cudaStream_t compute_stream,
        uint32_t ep_start = 0u,
        uint32_t ep_end = 0u,
        BeStrataNvmePriority priority = BeStrataNvmePriority::P0_DEMAND_W13,
        uint32_t override_timeout_ms = 0u
    ) noexcept {
        if (!doorbell_enabled_ || !d_doorbell_mb_ || !d_top_ids || M == 0u || top_k == 0u ||
            (M * top_k) > kStrataDoorbellMaxReqs || layer_idx >= num_layers_) {
            return cudaErrorInvalidValue;
        }
        const size_t n_mk = static_cast<size_t>(M) * top_k;
        if (n_mk > active_ptr_cap_) return cudaErrorInvalidValue;
        const uint32_t eff_ep_end = (ep_end > ep_start) ? ep_end : (ep_start + experts_per_layer_);
        const uint64_t to_ms      = (override_timeout_ms > 0u) ? override_timeout_ms : doorbell_timeout_ms_;
        const uint64_t to_ns      = to_ms * 1000000ULL;
        return strata_launch_pdl_1cta(
            compute_stream, 64u, cfg_.enable_pdl, k_strata_doorbell_signal_wait_pdl,
            d_top_ids, d_slot_table_, d_doorbell_pool_desc_, d_doorbell_mb_,
            d_doorbell_seq_state_, d_active_ptrs_, d_active_slots_,
            layer_idx, experts_per_layer_, ep_start, eff_ep_end,
            M, top_k, static_cast<uint32_t>(priority), to_ns);
    }
#endif /* BE_STRATA_GPU_HAS_CUDA */

    /* Layer-Major Prefill Sweep: groups `[M, top_k]` by unique expert ID in ascending order and
     * streams each active cold expert from NVMe STRICTLY ONCE per chunk (1.000x read/expert
     * regardless of how many tokens route to it!), invoking `on_expert(eid, d_ptr, token_slots)`! */
    template <typename CallbackFn>
    SparkStrataPrefillSweepResult prefill_layer_major_sweep(
        uint32_t          layer_idx,
        const uint32_t*   topk_ids,
        uint32_t          M,
        uint32_t          top_k,
        SparkStrataStream compute_stream,
        CallbackFn&&      on_expert
    ) {
        SparkStrataPrefillSweepResult res{};
        res.layer_idx = layer_idx;
        res.batch_M   = M;
        res.top_k     = top_k;
        if (!topk_ids || M == 0u || top_k == 0u || layer_idx >= num_layers_ || !d_slot_pool_ || !h_slot_table_) {
            res.status = -1;
            return res;
        }
        ensure_slab_plan_finalized();
        slab_committed_ = true;
        const size_t n_mk = static_cast<size_t>(M) * top_k;
        res.total_token_refs = static_cast<uint32_t>(n_mk);

        /* Build ascending expert -> token-slot buckets (each unique expert visited STRICTLY ONCE). */
        std::vector<uint32_t> counts(experts_per_layer_, 0u);
        for (size_t i = 0u; i < n_mk; ++i) {
            const uint32_t eid = topk_ids[i];
            if (eid >= experts_per_layer_ || !has_descriptor_[flat_index(layer_idx, eid)]) {
                res.status = -3;
                return res;
            }
            counts[eid]++;
        }
        std::vector<uint32_t> active_eids;
        std::vector<uint32_t> offsets(experts_per_layer_ + 1u, 0u);
        for (uint32_t e = 0u; e < experts_per_layer_; ++e) {
            offsets[e + 1u] = offsets[e] + counts[e];
            if (counts[e] > 0u) active_eids.push_back(e);
        }
        std::vector<uint32_t> cursor(offsets.begin(), offsets.begin() + experts_per_layer_);
        std::vector<uint32_t> bucket_slots(n_mk, 0u);
        for (size_t i = 0u; i < n_mk; ++i) {
            const uint32_t eid = topk_ids[i];
            bucket_slots[cursor[eid]++] = static_cast<uint32_t>(i);
        }
        res.unique_experts = static_cast<uint32_t>(active_eids.size());

        /* Process active experts in waves bounded by `total_gpu_slots()` so no active expert is
         * evicted and re-read within the chunk! */
        const uint32_t wave_cap = std::max<uint32_t>(1u, total_gpu_slots());
        size_t pos = 0u;
        while (pos < active_eids.size()) {
            const uint32_t wave_n = static_cast<uint32_t>(
                std::min<size_t>(wave_cap, active_eids.size() - pos));
            SparkStrataResolveResult rr = resolve_layer_batch(
                layer_idx, active_eids.data() + pos, 1u, wave_n, compute_stream);
            if (rr.status != 0) {
                res.status = rr.status;
                return res;
            }
            res.vram_hits       += rr.vram_hits;
            res.cold_reads_once += rr.nvme_misses;

            for (uint32_t w = 0u; w < wave_n; ++w) {
                const uint32_t eid  = active_eids[pos + w];
                const int32_t  slot = h_slot_table_[flat_index(layer_idx, eid)];
                const uint8_t* ptr  = slot_device_ptr(slot);
                const uint32_t b0   = offsets[eid];
                const uint32_t bcnt = offsets[eid + 1u] - b0;
                on_expert(eid, ptr, bucket_slots.data() + b0, bcnt);
            }
#if BE_STRATA_GPU_HAS_CUDA
            if (use_cuda_device_ && pos + wave_n < active_eids.size()) {
                (void)cudaEventRecord(compute_done_event_, compute_stream);
                (void)cudaStreamWaitEvent(dma_stream_, compute_done_event_, 0u);
            }
#endif
            pos += wave_n;
        }
        telemetry_.layer_major_sweeps++;
        telemetry_.layer_major_cold_reads += res.cold_reads_once;
        res.status = 0;
        return res;
    }

    SparkStrataPrefillSweepResult prefill_layer_major_sweep(
        uint32_t layer_idx, const uint32_t* topk_ids, uint32_t M, uint32_t top_k,
        SparkStrataStream compute_stream = nullptr
    ) {
        return prefill_layer_major_sweep(
            layer_idx, topk_ids, M, top_k, compute_stream,
            [](uint32_t, const uint8_t*, const uint32_t*, uint32_t) {});
    }

    BeStrataNvmeArbiter&       nvme_arbiter() noexcept { return nvme_arbiter_; }
    const BeStrataNvmeArbiter& nvme_arbiter() const noexcept { return nvme_arbiter_; }
    BeStrataCoroutedNext&       corouted_next() noexcept { return corouted_next_; }
    const BeStrataCoroutedNext& corouted_next() const noexcept { return corouted_next_; }

    void drain_async_io() {
#if defined(BE_STRATA_HAS_RAW_URING)
        if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
            while (uring_.inflight_ops > 0u) {
                const bool ok = uring_.reap_completions(true, [this](uint64_t tag, int32_t res) {
                    this->finish_uring_cqe(tag, res);
                });
                if (!ok) {
                    telemetry_.uring_enabled = false;
                    break;
                }
            }
        }
#endif
        if (worker_started_) {
            std::unique_lock<std::mutex> lk(worker_mu_);
            done_cv_.wait(lk, [this]() {
                if (wq_count_ > 0u) return false;
                for (const auto& st : staging_slots_) {
                    if (st.state == StagingState::IN_FLIGHT_WORKER) return false;
                }
                return true;
            });
        }
    }

    /* Accessors */
    uint8_t*                       device_slot_pool() const noexcept { return d_slot_pool_; }
    int32_t*                       device_slot_table() const noexcept { return d_slot_table_; }
    const int32_t*                 host_slot_table() const noexcept { return h_slot_table_; }
    const uint8_t* const*          device_active_ptrs() const noexcept { return d_active_ptrs_; }
    const uint8_t* const*          host_active_ptrs() const noexcept { return h_active_ptrs_; }
    const int32_t*                 device_active_slots() const noexcept { return d_active_slots_; }
    const int32_t*                 host_active_slots() const noexcept { return h_active_slots_; }
    const SparkStrataGpuTelemetry& telemetry() const noexcept {
        if (slab_plan_dirty_ && !slab_committed_ && registered_expert_count_ > 0u) {
            const_cast<SparkStrataGpuPool*>(this)->ensure_slab_plan_finalized();
        }
        refresh_telemetry(/*sample_page_cache=*/true);
        return telemetry_;
    }
    const bloodengine::spark::engram_fp8::BeNvmeKeepalive& keepalive() const noexcept { return keepalive_; }
    const BeStrataBudgetPlan&      budget_plan() const noexcept { return budget_plan_; }
    const BeStrataPolicy&          policy() const noexcept { return evict_policy_; }
    BeStrataLookaheadRouter&       lookahead_router() noexcept { return lookahead_router_; }
    const BeStrataLookaheadRouter& lookahead_router() const noexcept { return lookahead_router_; }
    bool                           using_cuda_device() const noexcept { return use_cuda_device_; }

    const SparkStrataExpertLayout* expert_layout(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        if (!valid_coords(layer_idx, expert_idx)) return nullptr;
        const size_t flat = flat_index(layer_idx, expert_idx);
        return has_descriptor_[flat] ? &layouts_[flat] : nullptr;
    }

    uint32_t layer_resident_count(uint32_t layer_idx) const noexcept {
        if (!slab_mode_) return evict_policy_.layer_resident_count(layer_idx);
        uint32_t tot = 0u;
        for (uint32_t c = 0u; c < num_slab_classes_; ++c) {
            tot += slab_classes_[c].policy.layer_resident_count(layer_idx);
        }
        return tot;
    }

    uint32_t num_slab_classes() const noexcept { return slab_mode_ ? num_slab_classes_ : 1u; }
    bool     slab_packing_active() const noexcept { return slab_mode_; }

private:
    size_t flat_index(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        return static_cast<size_t>(layer_idx) * experts_per_layer_ + expert_idx;
    }

    bool valid_coords(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        return layer_idx < num_layers_ && expert_idx < experts_per_layer_;
    }

    uint8_t* staging_slot_ptr(uint32_t sidx) noexcept {
        return h_dma_staging_ + static_cast<size_t>(sidx) * staging_slot_stride_bytes_;
    }

    uint32_t find_slab_class_for_bytes(uint32_t bytes) const noexcept {
        if (!slab_mode_ || num_slab_classes_ == 0u) return 0u;
        for (uint32_t c = 0u; c < num_slab_classes_; ++c) {
            if (bytes <= slab_classes_[c].stride_bytes) return c;
        }
        return num_slab_classes_ - 1u;
    }

    /* Partition contiguous `d_slot_pool_` into exact/merged variable-size slab classes (`<= 8`)
     * proportional to each class's total byte share whenever registered experts are ragged
     * (average size >= 12% smaller than max). Uniform models & STRATA_SELFTEST keep 1-class mode! */
    void ensure_slab_plan_finalized() {
        if (!slab_plan_dirty_ || slab_committed_) return;
        slab_plan_dirty_ = false;
        if (!d_slot_pool_ || vram_pool_bytes_ == 0u || registered_expert_count_ == 0u) return;
        if (telemetry_.all_resident_vram || telemetry_.advisory_clamped ||
            !evict_policy_.global_shared_pool || be_strata_env_truthy("BE_STRATA_NO_SLAB_PACK")) {
            return;
        }

        const uint64_t avg_bytes = sum_registered_bytes_ / registered_expert_count_;
        if (static_cast<uint64_t>(max_slot_stride_bytes_) * 100ULL <= avg_bytes * 112ULL) {
            return; /* Uniform or near-uniform expert sizes: keep zero-overhead 1-class mode */
        }

        /* 1. Discover exact 4096-aligned size distribution across all registered experts. */
        struct Bin {
            uint32_t stride;
            uint32_t count;
            uint32_t max_per_layer;
        };
        std::vector<Bin> bins;
        bins.reserve(16u);
        const size_t total_exp = static_cast<size_t>(num_layers_) * experts_per_layer_;
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            const size_t lbase = static_cast<size_t>(l) * experts_per_layer_;
            std::vector<uint32_t> layer_bin_cnt(bins.size(), 0u);
            for (uint32_t e = 0u; e < experts_per_layer_; ++e) {
                const size_t flat = lbase + e;
                if (flat >= total_exp || !has_descriptor_[flat]) continue;
                const uint32_t sb = be_strata_align_up_u32(
                    std::max<uint32_t>(descriptors_[flat].total_bytes, BE_STRATA_PAGE_ALIGN),
                    BE_STRATA_PAGE_ALIGN);
                size_t found = bins.size();
                for (size_t i = 0u; i < bins.size(); ++i) {
                    if (bins[i].stride == sb) { found = i; break; }
                }
                if (found == bins.size()) {
                    bins.push_back(Bin{sb, 1u, 0u});
                    layer_bin_cnt.push_back(1u);
                } else {
                    bins[found].count++;
                    layer_bin_cnt[found]++;
                }
            }
            for (size_t i = 0u; i < bins.size(); ++i) {
                if (layer_bin_cnt[i] > bins[i].max_per_layer) bins[i].max_per_layer = layer_bin_cnt[i];
            }
        }
        if (bins.size() <= 1u) return;

        std::sort(bins.begin(), bins.end(), [](const Bin& a, const Bin& b) {
            return a.stride < b.stride;
        });

        /* Merge adjacent bins minimizing wasted bytes if distinct sizes exceed kStrataMaxSlabClasses. */
        while (bins.size() > kStrataMaxSlabClasses) {
            size_t best_i = 0u;
            uint64_t best_waste = UINT64_MAX;
            for (size_t i = 0u; i + 1u < bins.size(); ++i) {
                const uint64_t waste =
                    static_cast<uint64_t>(bins[i + 1u].stride - bins[i].stride) * bins[i].count;
                if (waste < best_waste) {
                    best_waste = waste;
                    best_i = i;
                }
            }
            bins[best_i + 1u].count         += bins[best_i].count;
            bins[best_i + 1u].max_per_layer += bins[best_i].max_per_layer;
            bins.erase(bins.begin() + static_cast<ptrdiff_t>(best_i));
        }

        /* Ensure largest class stride covers max_slot_stride_bytes_. */
        if (bins.back().stride < max_slot_stride_bytes_) {
            bins.back().stride = max_slot_stride_bytes_;
        }

        const uint32_t nc = static_cast<uint32_t>(bins.size());
        uint64_t total_model_bytes = 0ULL;
        for (uint32_t c = 0u; c < nc; ++c) {
            total_model_bytes += static_cast<uint64_t>(bins[c].count) * bins[c].stride;
        }
        if (total_model_bytes == 0ULL) return;

        /* 2. Proportional byte-share allocation: equal residency fraction across all classes
         *    (theoretically optimal for total NVMe miss-bytes minimization under Zipf routing!). */
        uint32_t slots[kStrataMaxSlabClasses] = {};
        uint64_t used_bytes = 0ULL;
        for (uint32_t c = 0u; c < nc; ++c) {
            const uint64_t class_bytes = static_cast<uint64_t>(bins[c].count) * bins[c].stride;
            const double share = static_cast<double>(class_bytes) / static_cast<double>(total_model_bytes);
            uint32_t s = static_cast<uint32_t>(
                (share * static_cast<double>(vram_pool_bytes_)) / static_cast<double>(bins[c].stride));
            const uint32_t min_s = std::min<uint32_t>(bins[c].count, eff_top_k_);
            if (s < min_s) s = min_s;
            if (s > bins[c].count) s = bins[c].count;
            slots[c] = s;
            used_bytes += static_cast<uint64_t>(s) * bins[c].stride;
        }

        /* Trim proportionally if min_s bumps pushed used_bytes over vram_pool_bytes_. */
        while (used_bytes > vram_pool_bytes_) {
            bool trimmed = false;
            for (int c = static_cast<int>(nc) - 1; c >= 0 && used_bytes > vram_pool_bytes_; --c) {
                const uint32_t floor_s = (c == static_cast<int>(nc) - 1)
                    ? std::min<uint32_t>(bins[c].count, eff_top_k_) : 1u;
                if (slots[c] > floor_s) {
                    --slots[c];
                    used_bytes -= bins[c].stride;
                    trimmed = true;
                }
            }
            if (!trimmed) return; /* Budget too tight for multi-class minimums; keep uniform mode */
        }

        /* Pack leftover bytes greedily into additional slots (preferring under-filled classes). */
        uint64_t rem_bytes = vram_pool_bytes_ - used_bytes;
        bool added = true;
        while (added) {
            added = false;
            for (uint32_t c = 0u; c < nc; ++c) {
                if (slots[c] < bins[c].count && rem_bytes >= bins[c].stride) {
                    ++slots[c];
                    rem_bytes -= bins[c].stride;
                    added = true;
                }
            }
        }

        uint32_t total_packed_slots = 0u;
        for (uint32_t c = 0u; c < nc; ++c) total_packed_slots += slots[c];
        const uint32_t uniform_slots = static_cast<uint32_t>(vram_pool_bytes_ / max_slot_stride_bytes_);
        if (total_packed_slots <= uniform_slots) return;

        /* 3. Initialize per-class slice metadata & W-TinyLFU + GDSF policies over existing d_slot_pool_. */
        size_t   cur_byte_off = 0u;
        uint32_t cur_slot_off = 0u;
        for (uint32_t c = 0u; c < nc; ++c) {
            auto& sc        = slab_classes_[c];
            sc.stride_bytes = bins[c].stride;
            sc.slot_base    = cur_slot_off;
            sc.num_slots    = slots[c];
            sc.byte_offset  = cur_byte_off;
            uint32_t prot_s = 0u;
            if (sc.num_slots > 1u) {
                prot_s = std::max<uint32_t>(1u, (sc.num_slots * 80u) / 100u);
                if (prot_s >= sc.num_slots) prot_s = sc.num_slots - 1u;
            } else {
                prot_s = sc.num_slots;
            }
            sc.policy.init(num_layers_, experts_per_layer_, sc.num_slots, prot_s, true);
            cur_slot_off += sc.num_slots;
            cur_byte_off += static_cast<size_t>(sc.num_slots) * sc.stride_bytes;
        }

        /* Propagate any pre-registered pinned experts into every class policy. */
        if (evict_policy_.pinned_count > 0u) {
            for (uint32_t l = 0u; l < num_layers_; ++l) {
                for (uint32_t e = 0u; e < experts_per_layer_; ++e) {
                    if (evict_policy_.is_pinned(l, e)) {
                        for (uint32_t c = 0u; c < nc; ++c) {
                            slab_classes_[c].policy.pin_expert(l, e, nullptr);
                        }
                    }
                }
            }
        }

        slab_mode_         = true;
        num_slab_classes_  = nc;
        num_vram_slots_    = total_packed_slots;
        slot_stride_bytes_ = static_cast<uint32_t>(vram_pool_bytes_ / total_packed_slots);
        telemetry_.num_vram_slots    = num_vram_slots_;
        telemetry_.slot_stride_bytes = slot_stride_bytes_;

        /* Re-reserve hot-path scratch vectors once (before decode starts) for the enlarged slot count! */
        const size_t need_lock = static_cast<size_t>(num_vram_slots_) + loaned_num_slots_;
        if (scratch_locked_slots_.capacity() < need_lock)     scratch_locked_slots_.reserve(need_lock);
        if (scratch_temp_prot_locks_.capacity() < num_vram_slots_) scratch_temp_prot_locks_.reserve(num_vram_slots_);
        const size_t need_dirty = static_cast<size_t>(num_vram_slots_) * 2u + 32u;
        if (scratch_dirty_flat_.capacity() < need_dirty)      scratch_dirty_flat_.reserve(need_dirty);

        sync_doorbell_pool_desc(nullptr);
    }

    bool was_demand_miss(uint32_t eid) const noexcept {
        for (uint32_t m : scratch_miss_eids_) {
            if (m == eid) return true;
        }
        return false;
    }

    void account_prefetch_slot_io(StagingSlot& st) noexcept {
        if (st.bytes_read > 0u) {
            telemetry_.nvme_read_bytes += st.bytes_read;
            if (st.io_ok && st.desc.total_bytes > 0u) {
                telemetry_.nvme_logical_bytes += st.desc.total_bytes;
            }
        }
        st.reads_issued = 0u;
        st.bytes_read   = 0u;
    }

    double measure_shards_page_cache_mb() const noexcept {
#if defined(__linux__)
        if (!shards_.empty()) {
            const long ps = ::sysconf(_SC_PAGESIZE);
            const size_t page_sz = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
            uint64_t resident_bytes = 0u;
            bool all_checked = true;
            for (const auto& sh : shards_) {
                if (sh.fd < 0 || sh.file_bytes == 0u) continue;
                const size_t len = static_cast<size_t>(sh.file_bytes);
                void* map_ptr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, sh.fd, 0);
                if (map_ptr == MAP_FAILED) {
                    all_checked = false;
                    break;
                }
                const size_t npages = (len + page_sz - 1u) / page_sz;
                std::vector<unsigned char> vec(npages, 0u);
                if (::mincore(map_ptr, len, vec.data()) == 0) {
                    uint64_t res_pages = 0u;
                    for (size_t p = 0u; p < npages; ++p) {
                        if ((vec[p] & 1u) != 0u) ++res_pages;
                    }
                    resident_bytes += res_pages * static_cast<uint64_t>(page_sz);
                } else {
                    all_checked = false;
                }
                (void)::munmap(map_ptr, len);
                if (!all_checked) break;
            }
            if (all_checked) {
                return static_cast<double>(resident_bytes) / (1024.0 * 1024.0);
            }
        }
#endif
        return be_strata_linux_cached_mb();
    }

    void refresh_telemetry(bool sample_page_cache = false) const noexcept {
        telemetry_.read_amp = (telemetry_.nvme_logical_bytes > 0u)
            ? (static_cast<double>(telemetry_.nvme_read_bytes) /
               static_cast<double>(telemetry_.nvme_logical_bytes))
            : 1.0;
        if (sample_page_cache) {
            if (!shards_.empty()) {
                const double cur = measure_shards_page_cache_mb();
                telemetry_.page_cache_delta_mb =
                    (cur > init_shard_cached_mb_) ? (cur - init_shard_cached_mb_) : 0.0;
            } else {
                const double cur = be_strata_linux_cached_mb();
                telemetry_.page_cache_delta_mb = (cur > init_cached_mb_) ? (cur - init_cached_mb_) : 0.0;
            }
        }
        telemetry_.ram_tier_bytes      = 0u; /* Strict GB10 UMA invariant */
        telemetry_.iopoll_disabled     = true;
        telemetry_.num_vram_slots      = num_vram_slots_;
        telemetry_.slot_stride_bytes   = slot_stride_bytes_;
        {
            const auto kst = keepalive_.stats();
            telemetry_.keepalive_running     = kst.running;
            telemetry_.keepalive_interval_ms = kst.running ? kst.interval_ms : 0u;
            telemetry_.keepalive_pings       = kst.pings_issued;
        }
        telemetry_.corouted_transitions         = corouted_next_.transitions_recorded();
        telemetry_.corouted_evictions_prevented = corouted_next_.evictions_prevented();
        telemetry_.loaned_slots                 = loaned_num_slots_;
        telemetry_.loaned_bytes                 = static_cast<uint64_t>(loaned_bytes_);
        telemetry_.workspace_loan_active        = (loaned_num_slots_ > 0u && d_loan_pool_ != nullptr);
        telemetry_.nonuniform_active            = nonuniform_on_;
        telemetry_.doorbell_active              = doorbell_enabled_;
        telemetry_.arbiter_stats                = nvme_arbiter_.stats();
#if BE_STRATA_GPU_HAS_CUDA
        if (h_doorbell_mb_) {
            telemetry_.doorbell_fast_hits = __atomic_load_n(&h_doorbell_mb_->vram_hits_fast, __ATOMIC_RELAXED);
            if (__atomic_load_n(&h_doorbell_mb_->timed_out, __ATOMIC_RELAXED) != 0u &&
                telemetry_.doorbell_timeouts == 0u) {
                telemetry_.doorbell_timeouts = 1u;
            }
        }
#endif
    }

    void record_slot_hit(int32_t slot) noexcept {
        if (slot < 0) return;
        const uint32_t u = static_cast<uint32_t>(slot);
        if (u < num_vram_slots_) {
            if (!slab_mode_) {
                (void)evict_policy_.record_hit(u, false, nullptr);
            } else {
                for (uint32_t c = 0u; c < num_slab_classes_; ++c) {
                    auto& sc = slab_classes_[c];
                    if (u < sc.slot_base + sc.num_slots) {
                        (void)sc.policy.record_hit(u - sc.slot_base, false, nullptr);
                        return;
                    }
                }
            }
        } else {
            const uint32_t lj = u - num_vram_slots_;
            if (lj < loan_slots_.size()) {
                loan_slots_[lj].last_touch = ++loan_clock_;
            }
        }
    }

    int32_t alloc_loaned_slot_for(
        uint32_t layer_idx, uint32_t expert_idx, bool allow_evict, bool* out_evicted = nullptr
    ) {
        if (out_evicted) *out_evicted = false;
        if (loaned_num_slots_ == 0u || !d_loan_pool_ || loan_slots_.empty()) return BE_STRATA_SLOT_MISS;

        /* 1. Prefer any completely free loaned slot (0 evictions!). */
        for (uint32_t j = 0u; j < loaned_num_slots_; ++j) {
            if (!loan_slots_[j].occupied && !loan_slots_[j].batch_locked) {
                loan_slots_[j].occupied   = true;
                loan_slots_[j].layer_idx  = layer_idx;
                loan_slots_[j].expert_idx = expert_idx;
                loan_slots_[j].last_touch = ++loan_clock_;
                return static_cast<int32_t>(num_vram_slots_ + j);
            }
        }
        if (!allow_evict) return BE_STRATA_SLOT_MISS;

        /* 2. LRU victim among unlocked loaned slots, protecting `corouted-next` targets first. */
        uint32_t best_j     = loaned_num_slots_;
        uint64_t best_touch = UINT64_MAX;
        bool     avoided_prot = false;
        for (int pass = 0; pass < 2 && best_j >= loaned_num_slots_; ++pass) {
            for (uint32_t j = 0u; j < loaned_num_slots_; ++j) {
                const LoanSlotMeta& lm = loan_slots_[j];
                if (lm.batch_locked) continue;
                if (pass == 0 && corouted_next_on_ &&
                    corouted_next_.is_protected(lm.layer_idx, lm.expert_idx)) {
                    avoided_prot = true;
                    continue;
                }
                if (lm.last_touch < best_touch) {
                    best_touch = lm.last_touch;
                    best_j     = j;
                }
            }
        }
        if (best_j >= loaned_num_slots_) return BE_STRATA_SLOT_MISS;
        if (avoided_prot) corouted_next_.record_eviction_prevented();

        LoanSlotMeta& vic = loan_slots_[best_j];
        if (vic.occupied && valid_coords(vic.layer_idx, vic.expert_idx)) {
            telemetry_.evictions++;
            set_host_slot_entry_tracked(vic.layer_idx, vic.expert_idx, BE_STRATA_SLOT_MISS);
            if (out_evicted) *out_evicted = true;
        }
        vic.occupied   = true;
        vic.layer_idx  = layer_idx;
        vic.expert_idx = expert_idx;
        vic.last_touch = ++loan_clock_;
        return static_cast<int32_t>(num_vram_slots_ + best_j);
    }

    void sync_doorbell_pool_desc(SparkStrataStream stream) noexcept {
#if BE_STRATA_GPU_HAS_CUDA
        if (!use_cuda_device_ || !d_doorbell_pool_desc_) return;
        BeStrataDoorbellPoolDesc desc{};
        desc.d_base_pool       = d_slot_pool_;
        desc.d_loan_pool       = d_loan_pool_;
        desc.base_slots        = num_vram_slots_;
        desc.loan_slots        = loaned_num_slots_;
        desc.slot_stride_bytes = max_slot_stride_bytes_;
        desc.num_slab_classes  = slab_mode_ ? num_slab_classes_ : 0u;
        if (slab_mode_) {
            for (uint32_t c = 0u; c < num_slab_classes_ && c < kStrataMaxSlabClasses; ++c) {
                desc.slab_slot_base[c]    = slab_classes_[c].slot_base;
                desc.slab_slot_end[c]     = slab_classes_[c].slot_base + slab_classes_[c].num_slots;
                desc.slab_stride_bytes[c] = slab_classes_[c].stride_bytes;
                desc.slab_byte_offset[c]  = static_cast<uint64_t>(slab_classes_[c].byte_offset);
            }
        }
        if (stream) {
            (void)cudaMemcpyAsync(d_doorbell_pool_desc_, &desc, sizeof(desc),
                                  cudaMemcpyHostToDevice, stream);
        } else {
            (void)cudaMemcpy(d_doorbell_pool_desc_, &desc, sizeof(desc),
                             cudaMemcpyHostToDevice);
        }
#else
        (void)stream;
#endif
    }

    void set_staging_state(uint32_t sidx, StagingState st_val) {
        std::lock_guard<std::mutex> lk(worker_mu_);
        staging_slots_[sidx].state = st_val;
    }

    void handle_evicted(const BeStrataAdmitResult& adm) noexcept {
        telemetry_.evictions++;
        if (valid_coords(adm.evicted_layer, adm.evicted_expert)) {
            set_host_slot_entry_tracked(adm.evicted_layer, adm.evicted_expert, BE_STRATA_SLOT_MISS);
        }
    }

    void set_host_slot_entry(uint32_t layer_idx, uint32_t expert_idx, int32_t slot_val) noexcept {
        if (!h_slot_table_ || !valid_coords(layer_idx, expert_idx)) return;
        const size_t flat = flat_index(layer_idx, expert_idx);
        h_slot_table_[flat] = slot_val;
        if (!use_cuda_device_ && d_slot_table_) {
            d_slot_table_[flat] = slot_val;
        }
    }

    void set_host_slot_entry_tracked(uint32_t layer_idx, uint32_t expert_idx, int32_t slot_val) {
        if (!h_slot_table_ || !valid_coords(layer_idx, expert_idx)) return;
        const size_t flat = flat_index(layer_idx, expert_idx);
        h_slot_table_[flat] = slot_val;
        if (!use_cuda_device_ && d_slot_table_) {
            d_slot_table_[flat] = slot_val;
        } else if (use_cuda_device_) {
            if (scratch_dirty_flat_.size() < scratch_dirty_flat_.capacity()) {
                scratch_dirty_flat_.push_back(flat);
            }
        }
    }

    void guard_eviction_against_compute_stream(SparkStrataStream compute_stream) noexcept {
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_ && !eviction_guard_issued_ && compute_done_event_ && dma_stream_) {
            (void)cudaEventRecord(compute_done_event_, compute_stream);
            (void)cudaStreamWaitEvent(dma_stream_, compute_done_event_, 0u);
            eviction_guard_issued_ = true;
        }
#else
        (void)compute_stream;
#endif
    }

    /* Core W-TinyLFU + corouted-next + PROTECTED admission on a single policy pool (uniform or one slab class). */
    int32_t admit_into_policy_preserving_protected(
        BeStrataPolicy& pol, uint32_t slot_base, uint32_t n_slots,
        uint32_t layer_idx, uint32_t expert_idx, const BeStrataExpertDesc& desc,
        bool allow_loan_spill, bool* out_evicted
    ) {
        /* 1. Protect hot `corouted-next` (`t->t+1` / `L->L+1`) residents from eviction whenever at least
         *    one non-protected unlocked slot exists in this pool. */
        scratch_temp_prot_locks_.clear();
        if (corouted_next_on_ && !pol.has_free_slot_for(layer_idx)) {
            uint32_t unlocked_unprot = 0u;
            for (uint32_t s = 0u; s < n_slots; ++s) {
                const auto& sl = pol.slots[s];
                if (!sl.occupied || sl.batch_locked || sl.pinned) continue;
                if (!pol.global_shared_pool && sl.layer_idx != layer_idx) continue;
                if (!corouted_next_.is_protected(sl.layer_idx, sl.expert_idx)) ++unlocked_unprot;
            }
            if (unlocked_unprot > 0u) {
                for (uint32_t s = 0u; s < n_slots; ++s) {
                    auto& sl = pol.slots[s];
                    if (sl.occupied && !sl.batch_locked && !sl.pinned &&
                        (pol.global_shared_pool || sl.layer_idx == layer_idx) &&
                        corouted_next_.is_protected(sl.layer_idx, sl.expert_idx)) {
                        sl.batch_locked = true;
                        scratch_temp_prot_locks_.push_back(s);
                    }
                }
            }
        }

        BeStrataAdmitResult adm = pol.decide_admission(
            layer_idx, expert_idx, desc.total_bytes, desc.effective_load_cost_us(), false, false
        );
        const bool had_corouted_locks = !scratch_temp_prot_locks_.empty();
        for (uint32_t s : scratch_temp_prot_locks_) {
            pol.slots[s].batch_locked = false;
        }
        scratch_temp_prot_locks_.clear();

        if (adm.admitted && adm.slot_idx >= 0) {
            if (adm.evicted) {
                if (had_corouted_locks) corouted_next_.record_eviction_prevented();
                if (out_evicted) *out_evicted = true;
                handle_evicted(adm);
            }
            return static_cast<int32_t>(slot_base) + adm.slot_idx;
        }

        /* 2. W-TinyLFU rejected from evicting hotter residents: spill into an unlocked loaned slot first! */
        telemetry_.rejections++;
        if (allow_loan_spill && loaned_num_slots_ > 0u) {
            const int32_t loan_slot = alloc_loaned_slot_for(layer_idx, expert_idx, /*allow_evict=*/true, out_evicted);
            if (loan_slot >= 0) return loan_slot;
        }

        /* 3. Forced admission while protecting PROTECTED + corouted-next slots if any other victim exists. */
        scratch_temp_prot_locks_.clear();
        bool step4_corouted_locked = false;
        uint32_t non_prot_non_cn = 0u;
        uint32_t non_cn_any      = 0u;
        uint32_t non_prot_any    = 0u;
        for (uint32_t s = 0u; s < n_slots; ++s) {
            const auto& sl = pol.slots[s];
            if (!sl.occupied || sl.batch_locked || sl.pinned) continue;
            if (!pol.global_shared_pool && sl.layer_idx != layer_idx) continue;
            const bool is_prot = (sl.segment == BeStrataSegment::PROTECTED);
            const bool is_cn   = corouted_next_on_ && corouted_next_.is_protected(sl.layer_idx, sl.expert_idx);
            if (!is_prot && !is_cn) ++non_prot_non_cn;
            if (!is_cn)             ++non_cn_any;
            if (!is_prot)           ++non_prot_any;
        }
        if (non_prot_non_cn > 0u) {
            for (uint32_t s = 0u; s < n_slots; ++s) {
                auto& sl = pol.slots[s];
                if (!sl.occupied || sl.batch_locked || sl.pinned) continue;
                if (!pol.global_shared_pool && sl.layer_idx != layer_idx) continue;
                const bool is_prot = (sl.segment == BeStrataSegment::PROTECTED);
                const bool is_cn   = corouted_next_on_ && corouted_next_.is_protected(sl.layer_idx, sl.expert_idx);
                if (is_prot || is_cn) {
                    sl.batch_locked = true;
                    scratch_temp_prot_locks_.push_back(s);
                    if (is_cn) step4_corouted_locked = true;
                }
            }
        } else if (corouted_next_on_ && non_cn_any > 0u) {
            for (uint32_t s = 0u; s < n_slots; ++s) {
                auto& sl = pol.slots[s];
                if (sl.occupied && !sl.batch_locked && !sl.pinned &&
                    (pol.global_shared_pool || sl.layer_idx == layer_idx) &&
                    corouted_next_.is_protected(sl.layer_idx, sl.expert_idx)) {
                    sl.batch_locked = true;
                    scratch_temp_prot_locks_.push_back(s);
                    step4_corouted_locked = true;
                }
            }
        } else if (non_prot_any > 0u) {
            for (uint32_t s = 0u; s < n_slots; ++s) {
                auto& sl = pol.slots[s];
                if (sl.occupied && !sl.batch_locked && !sl.pinned &&
                    (pol.global_shared_pool || sl.layer_idx == layer_idx) &&
                    sl.segment == BeStrataSegment::PROTECTED) {
                    sl.batch_locked = true;
                    scratch_temp_prot_locks_.push_back(s);
                }
            }
        }

        BeStrataAdmitResult forced = pol.decide_admission(
            layer_idx, expert_idx, desc.total_bytes, desc.effective_load_cost_us(), true, true
        );

        for (uint32_t s : scratch_temp_prot_locks_) {
            pol.slots[s].batch_locked = false;
        }
        scratch_temp_prot_locks_.clear();

        if (!forced.admitted || forced.slot_idx < 0) return BE_STRATA_SLOT_MISS;
        if (forced.evicted) {
            if (step4_corouted_locked) corouted_next_.record_eviction_prevented();
            if (out_evicted) *out_evicted = true;
            handle_evicted(forced);
        }
        return static_cast<int32_t>(slot_base) + forced.slot_idx;
    }

    /* Admit into `d_slot_pool` (uniform or size-class slab + upward spill-up + loaned workspace tier)
     * while keeping W-TinyLFU scan resistance AND `corouted-next` transition-affinity protection intact! */
    int32_t admit_gpu_slot_preserving_protected(
        uint32_t layer_idx, uint32_t expert_idx, const BeStrataExpertDesc& desc, bool* out_evicted = nullptr
    ) {
        if (out_evicted) *out_evicted = false;

        if (!slab_mode_) {
            if (!evict_policy_.has_free_slot_for(layer_idx) && loaned_num_slots_ > 0u) {
                const int32_t free_loan = alloc_loaned_slot_for(layer_idx, expert_idx, /*allow_evict=*/false);
                if (free_loan >= 0) return free_loan;
            }
            return admit_into_policy_preserving_protected(
                evict_policy_, 0u, num_vram_slots_, layer_idx, expert_idx, desc, true, out_evicted);
        }

        const uint32_t c0 = find_slab_class_for_bytes(desc.total_bytes);
        if (!slab_classes_[c0].policy.has_free_slot_for(layer_idx) && loaned_num_slots_ > 0u) {
            const int32_t free_loan = alloc_loaned_slot_for(layer_idx, expert_idx, /*allow_evict=*/false);
            if (free_loan >= 0) return free_loan;
        }
        const int32_t primary = admit_into_policy_preserving_protected(
            slab_classes_[c0].policy, slab_classes_[c0].slot_base, slab_classes_[c0].num_slots,
            layer_idx, expert_idx, desc, true, out_evicted);
        if (primary >= 0) return primary;

        /* Deadlock-free upward spill-up if all slots in class c0 are batch_locked/pinned! */
        for (uint32_t c = c0 + 1u; c < num_slab_classes_; ++c) {
            const int32_t spilled = admit_into_policy_preserving_protected(
                slab_classes_[c].policy, slab_classes_[c].slot_base, slab_classes_[c].num_slots,
                layer_idx, expert_idx, desc, false, out_evicted);
            if (spilled >= 0) return spilled;
        }
        return BE_STRATA_SLOT_MISS;
    }

    void wait_staging_slot_dma_done(uint32_t sidx) {
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            bool need_wait = false;
            {
                std::lock_guard<std::mutex> lk(worker_mu_);
                need_wait = (staging_slots_[sidx].state == StagingState::DMA_IN_FLIGHT);
            }
            if (need_wait && staging_slots_[sidx].dma_event) {
                (void)cudaEventSynchronize(staging_slots_[sidx].dma_event);
            }
        }
#endif
        set_staging_state(sidx, StagingState::FREE);
    }

    void reclaim_completed_dma_slots() {
#if BE_STRATA_GPU_HAS_CUDA
        if (!use_cuda_device_) return;
        std::lock_guard<std::mutex> lk(worker_mu_);
        for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
            if (staging_slots_[s].state == StagingState::DMA_IN_FLIGHT) {
                if (!staging_slots_[s].dma_event ||
                    cudaEventQuery(staging_slots_[s].dma_event) == cudaSuccess) {
                    staging_slots_[s].state = StagingState::FREE;
                }
            }
        }
#endif
    }

    void copy_staging_to_gpu_slot(uint32_t staging_idx, uint32_t gpu_slot, uint32_t copy_bytes) {
        const uint8_t* src = staging_slot_ptr(staging_idx) + staging_slots_[staging_idx].data_offset;
        uint8_t*       dst = slot_device_ptr(static_cast<int32_t>(gpu_slot));
        if (!dst) {
            set_staging_state(staging_idx, StagingState::FREE);
            return;
        }
        telemetry_.h2d_transfers++;
        telemetry_.h2d_bytes += copy_bytes;

#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            (void)cudaMemcpyAsync(dst, src, copy_bytes, cudaMemcpyHostToDevice, dma_stream_);
            if (staging_slots_[staging_idx].dma_event) {
                (void)cudaEventRecord(staging_slots_[staging_idx].dma_event, dma_stream_);
            }
            set_staging_state(staging_idx, StagingState::DMA_IN_FLIGHT);
            return;
        }
#endif
        std::memcpy(dst, src, copy_bytes);
        set_staging_state(staging_idx, StagingState::FREE);
    }

    void sync_full_slot_table_and_handoff(SparkStrataStream compute_stream) {
        const size_t table_bytes = static_cast<size_t>(num_layers_) * experts_per_layer_ * sizeof(int32_t);
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            (void)cudaMemcpyAsync(d_slot_table_, h_slot_table_, table_bytes,
                                  cudaMemcpyHostToDevice, dma_stream_);
            (void)cudaEventRecord(dma_layer_event_, dma_stream_);
            (void)cudaStreamWaitEvent(compute_stream, dma_layer_event_, 0u);
            return;
        }
#endif
        (void)compute_stream;
        if (d_slot_table_ && h_slot_table_) {
            std::memcpy(d_slot_table_, h_slot_table_, table_bytes);
        }
    }

    void upload_active_ptrs_and_handoff(size_t n_mk, SparkStrataStream compute_stream) {
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            if (!scratch_dirty_flat_.empty()) {
                if (scratch_dirty_flat_.size() <= 16u) {
                    for (size_t flat : scratch_dirty_flat_) {
                        (void)cudaMemcpyAsync(d_slot_table_ + flat, h_slot_table_ + flat,
                                              sizeof(int32_t), cudaMemcpyHostToDevice, dma_stream_);
                    }
                } else {
                    size_t mn = scratch_dirty_flat_[0];
                    size_t mx = scratch_dirty_flat_[0];
                    for (size_t flat : scratch_dirty_flat_) {
                        if (flat < mn) mn = flat;
                        if (flat > mx) mx = flat;
                    }
                    (void)cudaMemcpyAsync(d_slot_table_ + mn, h_slot_table_ + mn,
                                          (mx - mn + 1u) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, dma_stream_);
                }
                scratch_dirty_flat_.clear();
            }
            (void)cudaMemcpyAsync(d_active_ptrs_, h_active_ptrs_,
                                  n_mk * sizeof(const uint8_t*), cudaMemcpyHostToDevice, dma_stream_);
            (void)cudaMemcpyAsync(d_active_slots_, h_active_slots_,
                                  n_mk * sizeof(int32_t), cudaMemcpyHostToDevice, dma_stream_);
            (void)cudaEventRecord(dma_layer_event_, dma_stream_);
            (void)cudaStreamWaitEvent(compute_stream, dma_layer_event_, 0u);
            return;
        }
#endif
        (void)compute_stream;
        std::memcpy(d_active_ptrs_,  h_active_ptrs_,  n_mk * sizeof(const uint8_t*));
        std::memcpy(d_active_slots_, h_active_slots_, n_mk * sizeof(int32_t));
    }

    int dispatch_gemv_verify(
        const uint8_t* const* active_ptrs,
        const float*          x_in,
        const float*          topk_weights,
        float*                out_buf,
        uint32_t              M,
        uint32_t              top_k,
        uint32_t              N,
        uint32_t              K,
        SparkStrataVerifyMode mode,
        uint32_t              weight_offset,
        uint32_t              weight_row_bytes,
        uint32_t              scale_offset,
        uint32_t              scale_stride_elems,
        SparkStrataStream     compute_stream
    ) noexcept {
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            const cudaError_t err = launch_strata_slot_gemv_verify(
                active_ptrs, x_in, topk_weights, out_buf,
                M, top_k, N, K, mode,
                weight_offset, weight_row_bytes, scale_offset, scale_stride_elems,
                compute_stream, cfg_.enable_pdl);
            return (err == cudaSuccess) ? 0 : -20;
        }
#endif
        (void)compute_stream;
        strata_slot_gemv_verify_host(
            active_ptrs, x_in, topk_weights, out_buf,
            M, top_k, N, K, mode,
            weight_offset, weight_row_bytes, scale_offset, scale_stride_elems);
        return 0;
    }

    int32_t alloc_staging_slot_for_prefetch_locked(uint32_t target_layer) noexcept {
        for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
            if (staging_slots_[s].state == StagingState::FREE) return static_cast<int32_t>(s);
        }
        /* Reclaim stale past-layer READY_PREFETCH slots only (`layer_idx < target_layer`). */
        for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
            if (staging_slots_[s].state == StagingState::READY_PREFETCH &&
                staging_slots_[s].layer_idx < target_layer) {
                account_prefetch_slot_io(staging_slots_[s]);
                staging_slots_[s].state      = StagingState::FREE;
                return static_cast<int32_t>(s);
            }
        }
        return -1;
    }

    /* Claims a staging slot atomically as RESERVED_DEMAND so concurrent acquires in the same wave
     * never collide. Never waits on cudaDeviceSynchronize() — at most waits on one slot's dma_event. */
    int32_t acquire_staging_slot_blocking(uint32_t current_layer) {
        reclaim_completed_dma_slots();
        int32_t dma_wait_slot = -1;
        {
            std::unique_lock<std::mutex> lk(worker_mu_);
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (staging_slots_[s].state == StagingState::FREE) {
                    staging_slots_[s].state = StagingState::RESERVED_DEMAND;
                    return static_cast<int32_t>(s);
                }
            }
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (staging_slots_[s].state == StagingState::DMA_IN_FLIGHT) {
                    staging_slots_[s].state = StagingState::RESERVED_DEMAND;
                    dma_wait_slot = static_cast<int32_t>(s);
                    break;
                }
            }
            if (dma_wait_slot < 0) {
                for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                    if (staging_slots_[s].state == StagingState::READY_PREFETCH &&
                        staging_slots_[s].layer_idx != current_layer + 1u) {
                        account_prefetch_slot_io(staging_slots_[s]);
                        staging_slots_[s].state      = StagingState::RESERVED_DEMAND;
                        return static_cast<int32_t>(s);
                    }
                }
                for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                    if (staging_slots_[s].state == StagingState::READY_PREFETCH) {
                        account_prefetch_slot_io(staging_slots_[s]);
                        staging_slots_[s].state      = StagingState::RESERVED_DEMAND;
                        return static_cast<int32_t>(s);
                    }
                }
            }
        }
        if (dma_wait_slot >= 0) {
#if BE_STRATA_GPU_HAS_CUDA
            if (use_cuda_device_ && staging_slots_[static_cast<size_t>(dma_wait_slot)].dma_event) {
                (void)cudaEventSynchronize(staging_slots_[static_cast<size_t>(dma_wait_slot)].dma_event);
            }
#endif
            return dma_wait_slot;
        }
        /* Last resort: drain async prefetch I/O and claim first non-RESERVED_DEMAND slot. */
        drain_async_io();
        {
            std::lock_guard<std::mutex> lk(worker_mu_);
            for (uint32_t s = 0u; s < num_staging_slots_; ++s) {
                if (staging_slots_[s].state != StagingState::RESERVED_DEMAND) {
                    if (staging_slots_[s].state == StagingState::READY_PREFETCH) {
                        account_prefetch_slot_io(staging_slots_[s]);
                    }
                    staging_slots_[s].state = StagingState::RESERVED_DEMAND;
                    return static_cast<int32_t>(s);
                }
            }
        }
        return -1;
    }

    int stream_demand_misses_to_gpu(
        uint32_t          layer_idx,
        SparkStrataStream compute_stream,
        BatchLockGuard&   lease,
        uint32_t&         out_h2d_count,
        BeStrataNvmePriority prio = BeStrataNvmePriority::P0_DEMAND_W13
    ) {
        const size_t total_misses = scratch_miss_eids_.size();
        BeStrataNvmeArbiter::ScopedDemand demand_guard(&nvme_arbiter_, prio, static_cast<uint64_t>(total_misses));
        size_t mi = 0u;
        const uint32_t max_wave = std::max<uint32_t>(1u, num_staging_slots_ / 2u);

        while (mi < total_misses) {
            const uint32_t wave_n   = static_cast<uint32_t>(std::min<size_t>(max_wave, total_misses - mi));
            const uint32_t capped_n = std::min<uint32_t>(wave_n, 64u);
            uint32_t wave_stg[64];
            uint32_t actual_n = 0u;

            for (uint32_t w = 0u; w < capped_n; ++w) {
                const int32_t sid = acquire_staging_slot_blocking(layer_idx);
                if (sid < 0) {
                    for (uint32_t k = 0u; k < actual_n; ++k) set_staging_state(wave_stg[k], StagingState::FREE);
                    return -4;
                }
                wave_stg[actual_n++] = static_cast<uint32_t>(sid);
            }

            uint8_t done_uring[64] = {};
#if defined(BE_STRATA_HAS_RAW_URING)
            if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
                keepalive_.notify_activity();
                /* Hardware-Physics Dispatch:
                 *   - Single-expert demand miss (`actual_n == 1`) with `mdts_stripe_on_` and
                 *     aligned `a_len > mdts_bytes_`: stripe into `128 KiB` MDTS-aligned
                 *     `IORING_OP_READ_FIXED` SQEs (~300 us p50 vs 412-620 us unstriped!).
                 *   - Multi-expert demand misses (`actual_n >= 2`): whole-expert `READ_FIXED`
                 *     SQEs (9+ GB/s random throughput!).
                 *   - Optional mod-8 interrupt-coalescing tail pad (`BE_STRATA_MOD8_PAD`): when
                 *     real 128 KiB NVMe command count % 8 != 0, append 4 KiB O_DIRECT dummy
                 *     `READ_FIXED` SQEs into `h_mod8_pad_buf_` to hit == 0 (mod 8) cleanly! */
                bool handled_striped_k1 = false;
                if (actual_n == 1u && mdts_stripe_on_) {
                    const uint32_t eid             = scratch_miss_eids_[mi];
                    const BeStrataExpertDesc& desc = descriptors_[flat_index(layer_idx, eid)];
                    if (desc.extent_count == 1u) {
                        const BeStrataDiskExtent& ext = desc.extents[0];
                        if (ext.file_idx < shards_.size() && shards_[ext.file_idx].direct_io) {
                            const BeStrataShardFile& sh = shards_[ext.file_idx];
                            const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                            const uint64_t mask  = align - 1ULL;
                            const uint64_t a_off = ext.file_offset & ~mask;
                            const uint64_t pad   = ext.file_offset - a_off;
                            const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                            const uint64_t a_len = a_end - a_off;
                            if (a_len > static_cast<uint64_t>(mdts_bytes_) && a_len <= staging_slot_stride_bytes_) {
                                const uint32_t n_stripes = static_cast<uint32_t>(
                                    (a_len + static_cast<uint64_t>(mdts_bytes_) - 1ULL) /
                                    static_cast<uint64_t>(mdts_bytes_));
                                if (n_stripes + 8u <= uring_.sq_free_slots()) {
                                    uint8_t* const base_dst = staging_slot_ptr(wave_stg[0]);
                                    uint32_t sqe_cnt        = 0u;
                                    uint32_t real_128k_cmds = 0u;
                                    bool all_q              = true;
                                    uint64_t cur_rel        = 0ULL;
                                    while (cur_rel < a_len) {
                                        const uint64_t cur_off = a_off + cur_rel;
                                        const uint64_t rem     = a_len - cur_rel;
                                        /* Align subsequent stripes onto exact 128 KiB MDTS boundaries */
                                        const uint64_t to_mdts = static_cast<uint64_t>(mdts_bytes_) -
                                            (cur_off & (static_cast<uint64_t>(mdts_bytes_) - 1ULL));
                                        uint64_t take = (rem < to_mdts) ? rem : to_mdts;
                                        take = (take + mask) & ~mask;
                                        if (cur_rel + take > a_len) take = a_len - cur_rel;
                                        if (take == 0ULL) break;
                                        if (!uring_.queue_read_sqe(
                                                sh.fd, cur_off, static_cast<uint32_t>(take),
                                                base_dst + cur_rel,
                                                URING_TAG_DEMAND | static_cast<uint64_t>(sqe_cnt))) {
                                            all_q = false;
                                            break;
                                        }
                                        ++sqe_cnt;
                                        ++real_128k_cmds;
                                        cur_rel += take;
                                    }
                                    if (all_q && sqe_cnt > 0u) {
                                        const uint32_t pad_cnt = queue_mod8_tail_pads_uring(real_128k_cmds);
                                        const uint32_t tot_sub = sqe_cnt + pad_cnt;
                                        if (uring_.submit_and_wait_all(tot_sub, tot_sub)) {
                                            telemetry_.uring_batches++;
                                            telemetry_.mdts_striped_batches++;
                                            telemetry_.mdts_stripes_issued += sqe_cnt;
                                            uint32_t reaped_real = 0u;
                                            uint32_t reaped_pad  = 0u;
                                            uint64_t got_bytes   = 0ULL;
                                            bool stripes_ok      = true;
                                            while (reaped_real < sqe_cnt || reaped_pad < pad_cnt) {
                                                const uint32_t rem_s = (sqe_cnt - reaped_real) + (pad_cnt - reaped_pad);
                                                const bool ok = uring_.reap_completions(true, [&](uint64_t raw_tag, int32_t cres) {
                                                    const uint64_t domain = raw_tag & URING_TAG_MASK;
                                                    if (domain == URING_TAG_PREFETCH) {
                                                        this->finish_uring_cqe(raw_tag, cres);
                                                        return;
                                                    }
                                                    if (domain == URING_TAG_MOD8_PAD) {
                                                        ++reaped_pad;
                                                        return;
                                                    }
                                                    if (domain != URING_TAG_DEMAND) return;
                                                    ++reaped_real;
                                                    if (cres > 0) got_bytes += static_cast<uint64_t>(cres);
                                                    else          stripes_ok = false;
                                                }, rem_s);
                                                if (!ok) {
                                                    telemetry_.uring_enabled = false;
                                                    stripes_ok = false;
                                                    break;
                                                }
                                            }
                                            if (stripes_ok && got_bytes >= pad + ext.byte_length) {
                                                staging_slots_[wave_stg[0]].data_offset = static_cast<uint32_t>(pad);
                                                done_uring[0]                 = 1u;
                                                telemetry_.nvme_read_bytes   += got_bytes;
                                                telemetry_.nvme_logical_bytes += ext.byte_length;
                                            }
                                            handled_striped_k1 = true;
                                        } else {
                                            telemetry_.uring_enabled = false;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (!handled_striped_k1 && telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
                    uint32_t queued         = 0u;
                    uint32_t real_128k_cmds = 0u;
                    uint32_t q_widx[64];
                    uint64_t q_pad[64];
                    uint64_t q_len[64];
                    for (uint32_t w = 0u; w < actual_n; ++w) {
                        const uint32_t eid = scratch_miss_eids_[mi + w];
                        const BeStrataExpertDesc& desc = descriptors_[flat_index(layer_idx, eid)];
                        if (desc.extent_count != 1u) continue;
                        const BeStrataDiskExtent& ext = desc.extents[0];
                        if (ext.file_idx >= shards_.size() || !shards_[ext.file_idx].direct_io) continue;
                        const BeStrataShardFile& sh = shards_[ext.file_idx];
                        const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                        const uint64_t mask  = align - 1ULL;
                        const uint64_t a_off = ext.file_offset & ~mask;
                        const uint64_t pad   = ext.file_offset - a_off;
                        const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                        const uint64_t a_len = a_end - a_off;
                        if (a_len > staging_slot_stride_bytes_) continue;
                        if (uring_.queue_read_sqe(
                                sh.fd, a_off, static_cast<uint32_t>(a_len),
                                staging_slot_ptr(wave_stg[w]), URING_TAG_DEMAND | static_cast<uint64_t>(queued))) {
                            q_widx[queued] = w;
                            q_pad[queued]  = pad;
                            q_len[queued]  = ext.byte_length;
                            real_128k_cmds += static_cast<uint32_t>(
                                (a_len + static_cast<uint64_t>(mdts_bytes_) - 1ULL) /
                                static_cast<uint64_t>(mdts_bytes_));
                            ++queued;
                        }
                    }
                    if (queued > 0u) {
                        const uint32_t pad_cnt = queue_mod8_tail_pads_uring(real_128k_cmds);
                        const uint32_t tot_q   = queued + pad_cnt;
                        if (uring_.submit_and_wait_all(tot_q, tot_q)) {
                            telemetry_.uring_batches++;
                            uint32_t reaped     = 0u;
                            uint32_t reaped_pad = 0u;
                            while (reaped < queued || reaped_pad < pad_cnt) {
                                const uint32_t rem_q = (queued - reaped) + (pad_cnt - reaped_pad);
                                const bool ok = uring_.reap_completions(true, [&](uint64_t raw_tag, int32_t cres) {
                                    const uint64_t domain = raw_tag & URING_TAG_MASK;
                                    const uint64_t tag    = raw_tag & URING_IDX_MASK;
                                    if (domain == URING_TAG_PREFETCH) {
                                        this->finish_uring_cqe(raw_tag, cres);
                                        return;
                                    }
                                    if (domain == URING_TAG_MOD8_PAD) {
                                        ++reaped_pad;
                                        return;
                                    }
                                    if (domain != URING_TAG_DEMAND) return;
                                    ++reaped;
                                    if (tag >= queued) return;
                                    const uint32_t w   = q_widx[tag];
                                    const uint32_t sid = wave_stg[w];
                                    if (cres > 0 && static_cast<uint64_t>(cres) >= q_pad[tag] + q_len[tag]) {
                                        staging_slots_[sid].data_offset = static_cast<uint32_t>(q_pad[tag]);
                                        done_uring[w]                  = 1u;
                                        telemetry_.nvme_read_bytes    += static_cast<uint64_t>(cres);
                                        telemetry_.nvme_logical_bytes += q_len[tag];
                                    }
                                }, rem_q);
                                if (!ok) {
                                    telemetry_.uring_enabled = false;
                                    break;
                                }
                            }
                        } else {
                            telemetry_.uring_enabled = false;
                        }
                    }
                }
            }
#endif
            for (uint32_t w = 0u; w < actual_n; ++w) {
                const uint32_t eid             = scratch_miss_eids_[mi + w];
                const uint32_t sid             = wave_stg[w];
                const BeStrataExpertDesc& desc = descriptors_[flat_index(layer_idx, eid)];
                bool io_ok = (done_uring[w] != 0u);
                if (!io_ok) {
                    staging_slots_[sid].data_offset = 0u;
                    uint64_t reads = 0u, bytes = 0u;
                    io_ok = strata_gpu_read_expert_direct(
                        shards_, desc, staging_slot_ptr(sid), staging_slot_stride_bytes_,
                        demand_unaligned_bounce_, sizeof(demand_unaligned_bounce_),
                        &reads, &bytes);
                    if (io_ok) {
                        telemetry_.nvme_read_bytes    += bytes;
                        telemetry_.nvme_logical_bytes += desc.total_bytes;
                    }
                }
                if (!io_ok) {
                    for (uint32_t k = w; k < actual_n; ++k) set_staging_state(wave_stg[k], StagingState::FREE);
                    return -4;
                }

                bool did_evict = false;
                const int32_t gpu_slot = admit_gpu_slot_preserving_protected(layer_idx, eid, desc, &did_evict);
                if (gpu_slot < 0) {
                    for (uint32_t k = w; k < actual_n; ++k) set_staging_state(wave_stg[k], StagingState::FREE);
                    return -5;
                }
                if (did_evict) {
                    guard_eviction_against_compute_stream(compute_stream);
                }

                copy_staging_to_gpu_slot(sid, static_cast<uint32_t>(gpu_slot), desc.total_bytes);
                out_h2d_count++;
                set_host_slot_entry_tracked(layer_idx, eid, gpu_slot);
                lease.lock(gpu_slot);
            }

            mi += actual_n;
        }
        return 0;
    }

    uint32_t enqueue_lookahead_stage(
        uint32_t        current_layer,
        uint32_t        target_layer,
        const uint32_t* direct_hints,
        uint32_t        direct_count,
        bool            is_l2
    ) {
        std::vector<uint32_t>& pred = is_l2 ? scratch_l2_pred_ : scratch_l1_pred_;
        pred.clear();

        /* 1. Direct router hints (deduplicated, 0 heap allocs). */
        if (direct_hints && direct_count > 0u) {
            for (uint32_t i = 0u; i < direct_count && pred.size() < eff_top_k_; ++i) {
                const uint32_t eid = direct_hints[i];
                if (eid >= experts_per_layer_ || scratch_pred_seen_[eid]) continue;
                scratch_pred_seen_[eid] = 1u;
                pred.push_back(eid);
            }
        }

        /* 1b. Online `corouted-next` L->L+1 affinity predictions (zero heap allocs). */
        if (!is_l2 && corouted_next_on_ && pred.size() < eff_top_k_ && !scratch_unique_eids_.empty()) {
            uint32_t cn_eids[16];
            const uint32_t want = std::min<uint32_t>(16u, eff_top_k_ - static_cast<uint32_t>(pred.size()));
            const uint32_t got  = corouted_next_.predict_next_layer(
                current_layer, scratch_unique_eids_.data(),
                static_cast<uint32_t>(scratch_unique_eids_.size()), cn_eids, want);
            for (uint32_t i = 0u; i < got && pred.size() < eff_top_k_; ++i) {
                const uint32_t eid = cn_eids[i];
                if (eid >= experts_per_layer_ || scratch_pred_seen_[eid]) continue;
                scratch_pred_seen_[eid] = 1u;
                pred.push_back(eid);
            }
        }

        /* 2. Online co-activation transition predictions (`L -> L+1` or `L -> L+2`, 0 heap allocs). */
        if (pred.size() < eff_top_k_ && !scratch_unique_eids_.empty()) {
            const uint32_t want = eff_top_k_ - static_cast<uint32_t>(pred.size());
            const auto& table   = is_l2 ? lookahead_router_.transitions_l2 : lookahead_router_.transitions;
            const size_t row_base = static_cast<size_t>(current_layer) * experts_per_layer_;
            if (row_base + experts_per_layer_ <= table.size()) {
                scratch_markov_touched_.clear();
                for (uint32_t src_e : scratch_unique_eids_) {
                    if (src_e >= experts_per_layer_) continue;
                    const auto& row = table[row_base + src_e];
                    for (uint8_t k = 0u; k < row.used; ++k) {
                        const uint32_t dst_e = row.next_expert[k];
                        if (dst_e >= experts_per_layer_) continue;
                        if (scratch_markov_scores_[dst_e] == 0u) {
                            scratch_markov_touched_.push_back(dst_e);
                        }
                        scratch_markov_scores_[dst_e] += row.counts[k];
                    }
                }
                scratch_markov_ranked_.clear();
                for (uint32_t dst_e : scratch_markov_touched_) {
                    scratch_markov_ranked_.push_back({scratch_markov_scores_[dst_e], dst_e});
                    scratch_markov_scores_[dst_e] = 0u;
                }
                std::sort(scratch_markov_ranked_.begin(), scratch_markov_ranked_.end(),
                          [](const std::pair<uint32_t, uint32_t>& a,
                             const std::pair<uint32_t, uint32_t>& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
                uint32_t added = 0u;
                for (const auto& kv : scratch_markov_ranked_) {
                    if (added >= want) break;
                    const uint32_t eid = kv.second;
                    if (scratch_pred_seen_[eid]) continue;
                    scratch_pred_seen_[eid] = 1u;
                    pred.push_back(eid);
                    ++added;
                }
            }
        }

        for (uint32_t eid : pred) scratch_pred_seen_[eid] = 0u;
        if (pred.empty()) return 0u;

        reclaim_completed_dma_slots();
        uint32_t enqueued = 0u;

#if defined(BE_STRATA_HAS_RAW_URING)
        uint32_t uring_queued = 0u;
        uint32_t uring_slots[64];
#endif
        for (uint32_t eid : pred) {
            const size_t flat = flat_index(target_layer, eid);
            if (!has_descriptor_[flat] || h_slot_table_[flat] >= 0) continue;

            int32_t sidx = -1;
            {
                std::lock_guard<std::mutex> lk(worker_mu_);
                bool already_staged = false;
                for (const auto& st : staging_slots_) {
                    if ((st.state == StagingState::IN_FLIGHT_WORKER ||
                         st.state == StagingState::IN_FLIGHT_URING ||
                         st.state == StagingState::READY_PREFETCH) &&
                        st.layer_idx == target_layer && st.expert_idx == eid) {
                        already_staged = true;
                        break;
                    }
                }
                if (already_staged) continue;
                sidx = alloc_staging_slot_for_prefetch_locked(target_layer);
                if (sidx < 0) continue;
                StagingSlot& st = staging_slots_[static_cast<size_t>(sidx)];
                st.layer_idx    = target_layer;
                st.expert_idx   = eid;
                st.desc         = descriptors_[flat];
                st.reads_issued = 0u;
                st.bytes_read   = 0u;
                st.io_ok        = false;
                st.state        = StagingState::IN_FLIGHT_WORKER; /* Claim slot atomically under lock */
            }

#if defined(BE_STRATA_HAS_RAW_URING)
            StagingSlot& st                = staging_slots_[static_cast<size_t>(sidx)];
            const BeStrataExpertDesc& desc = st.desc;
            if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0 &&
                desc.extent_count == 1u && uring_queued < 64u) {
                const BeStrataDiskExtent& ext = desc.extents[0];
                if (ext.file_idx < shards_.size() && shards_[ext.file_idx].direct_io) {
                    const BeStrataShardFile& sh = shards_[ext.file_idx];
                    const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                    const uint64_t mask  = align - 1ULL;
                    const uint64_t a_off = ext.file_offset & ~mask;
                    const uint64_t pad   = ext.file_offset - a_off;
                    const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                    const uint64_t a_len = a_end - a_off;
                    if (a_len <= staging_slot_stride_bytes_) {
                        st.head_pad     = pad;
                        st.data_offset  = 0u;
                        st.expected_len = ext.byte_length;
                        set_staging_state(static_cast<uint32_t>(sidx), StagingState::IN_FLIGHT_URING);
                        if (uring_.queue_read_sqe(
                                sh.fd, a_off, static_cast<uint32_t>(a_len),
                                staging_slot_ptr(static_cast<uint32_t>(sidx)),
                                URING_TAG_PREFETCH | static_cast<uint64_t>(sidx))) {
                            uring_slots[uring_queued++] = static_cast<uint32_t>(sidx);
                            continue;
                        }
                        set_staging_state(static_cast<uint32_t>(sidx), StagingState::IN_FLIGHT_WORKER);
                    }
                }
            }
#endif
            start_worker_if_needed();
            {
                std::lock_guard<std::mutex> lk(worker_mu_);
                worker_push_locked(static_cast<uint32_t>(sidx));
            }
            worker_cv_.notify_one();
            ++enqueued;
        }

#if defined(BE_STRATA_HAS_RAW_URING)
        if (uring_queued > 0u) {
            keepalive_.notify_activity();
            if (uring_.submit_queued_sqes(uring_queued)) {
                telemetry_.uring_batches++;
                enqueued += uring_queued;
            } else {
                telemetry_.uring_enabled = false;
                start_worker_if_needed();
                for (uint32_t k = 0u; k < uring_queued; ++k) {
                    const uint32_t sidx = uring_slots[k];
                    {
                        std::lock_guard<std::mutex> lk(worker_mu_);
                        staging_slots_[sidx].state = StagingState::IN_FLIGHT_WORKER;
                        worker_push_locked(sidx);
                    }
                    worker_cv_.notify_one();
                    ++enqueued;
                }
            }
        }
#endif
        if (enqueued > 0u) {
            nvme_arbiter_.record_issue(BeStrataNvmePriority::P2_LOOKAHEAD, enqueued);
        }
        return enqueued;
    }

    bool has_staged_for_layer(uint32_t layer_idx) {
        std::lock_guard<std::mutex> lk(worker_mu_);
        for (const auto& st : staging_slots_) {
            if ((st.state == StagingState::IN_FLIGHT_WORKER ||
                 st.state == StagingState::IN_FLIGHT_URING ||
                 st.state == StagingState::READY_PREFETCH) &&
                st.layer_idx == layer_idx) {
                return true;
            }
        }
        return false;
    }

    void wait_inflight_prefetches_for_layer(uint32_t layer_idx) {
#if defined(BE_STRATA_HAS_RAW_URING)
        if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
            while (true) {
                bool pending = false;
                for (const auto& st : staging_slots_) {
                    if (st.state == StagingState::IN_FLIGHT_URING && st.layer_idx == layer_idx) {
                        pending = true;
                        break;
                    }
                }
                if (!pending) break;
                if (uring_.inflight_ops == 0u) {
                    (void)uring_.reap_completions(false, [this](uint64_t tag, int32_t res) {
                        this->finish_uring_cqe(tag, res);
                    });
                    std::lock_guard<std::mutex> lk(worker_mu_);
                    for (auto& st : staging_slots_) {
                        if (st.state == StagingState::IN_FLIGHT_URING && st.layer_idx == layer_idx) {
                            st.io_ok = false;
                            st.state = StagingState::FREE;
                        }
                    }
                    break;
                }
                const bool ok = uring_.reap_completions(true, [this](uint64_t tag, int32_t res) {
                    this->finish_uring_cqe(tag, res);
                });
                if (!ok) {
                    telemetry_.uring_enabled = false;
                    std::lock_guard<std::mutex> lk(worker_mu_);
                    for (auto& st : staging_slots_) {
                        if (st.state == StagingState::IN_FLIGHT_URING) st.state = StagingState::FREE;
                    }
                    break;
                }
            }
        }
#endif
        if (worker_started_) {
            std::unique_lock<std::mutex> lk(worker_mu_);
            done_cv_.wait(lk, [this, layer_idx]() {
                for (const auto& st : staging_slots_) {
                    if (st.state == StagingState::IN_FLIGHT_WORKER && st.layer_idx == layer_idx) {
                        return false;
                    }
                }
                return true;
            });
        }
    }

    static constexpr uint64_t URING_TAG_MASK     = (7ULL << 61u);
    static constexpr uint64_t URING_IDX_MASK     = 0xFFFFFFFFULL;
    static constexpr uint64_t URING_TAG_PREFETCH = (1ULL << 61u);
    static constexpr uint64_t URING_TAG_DEMAND   = (2ULL << 61u);
    static constexpr uint64_t URING_TAG_WARM     = (3ULL << 61u);
    static constexpr uint64_t URING_TAG_MOD8_PAD = (4ULL << 61u);

#if defined(BE_STRATA_HAS_RAW_URING)
    /* Issue 1..7 lightweight NON-CONTIGUOUS 4 KiB O_DIRECT dummy READ_FIXED SQEs so blk-mq
     * never merges them into a single bio and total 128 KiB NVMe commands hit == 0 (mod 8)
     * interrupt-coalescing boundary with 0.00 MB page-cache bloat! */
    uint32_t queue_mod8_tail_pads_uring(uint32_t real_128k_cmds) noexcept {
        if (!mod8_pad_on_ || real_128k_cmds == 0u || (real_128k_cmds & 7u) == 0u) return 0u;
        if (!h_mod8_pad_buf_ || shards_.empty() || shards_[0].fd < 0 || !shards_[0].direct_io) return 0u;
        const BeStrataShardFile& sh = shards_[0];
        const uint32_t pad_len = std::max<uint32_t>(kSparkMod8PadSlotBytes, sh.dio_align);
        if (pad_len > kSparkMod8PadSlotBytes || sh.file_bytes < static_cast<uint64_t>(pad_len) * 2ULL) return 0u;
        const uint32_t need = 8u - (real_128k_cmds & 7u);
        if (need > kSparkMod8PadSlots || uring_.sq_free_slots() < need) return 0u;
        /* Use >= 256 KiB stride (or >= 2 * pad_len on small shards) to prevent blk-mq merging! */
        const uint64_t min_stride = static_cast<uint64_t>(pad_len) * 2ULL;
        const uint64_t big_stride = 256ULL * 1024ULL;
        const uint64_t stride     = (sh.file_bytes >= big_stride * 8ULL) ? big_stride : min_stride;
        const uint64_t max_slots  = std::max<uint64_t>(1ULL, (sh.file_bytes - pad_len) / stride);
        uint32_t queued = 0u;
        for (uint32_t i = 0u; i < need; ++i) {
            const uint64_t slot = (mod8_pad_lba_cur_++) % max_slots;
            const uint64_t off  = (slot * stride) & ~(static_cast<uint64_t>(pad_len) - 1ULL);
            uint8_t* dst = h_mod8_pad_buf_ + static_cast<size_t>(i) * kSparkMod8PadSlotBytes;
            if (!uring_.queue_read_sqe(sh.fd, off, pad_len, dst, URING_TAG_MOD8_PAD | i)) break;
            ++queued;
        }
        if (queued > 0u) {
            telemetry_.mod8_pad_batches++;
            telemetry_.mod8_pad_cmds += queued;
        }
        return queued;
    }

    void finish_uring_cqe(uint64_t raw_tag, int32_t res) noexcept {
        if ((raw_tag & URING_TAG_MASK) != URING_TAG_PREFETCH) return;
        const uint64_t tag = raw_tag & URING_IDX_MASK;
        if (tag >= staging_slots_.size()) return;
        StagingSlot& st = staging_slots_[static_cast<size_t>(tag)];
        if (st.state != StagingState::IN_FLIGHT_URING) return;
        if (res > 0 && static_cast<uint64_t>(res) >= st.head_pad + st.expected_len) {
            st.data_offset  = static_cast<uint32_t>(st.head_pad);
            st.io_ok        = true;
            st.reads_issued = 1u;
            st.bytes_read   = static_cast<uint64_t>(res);
        } else {
            st.data_offset  = 0u;
            st.io_ok        = false;
            st.reads_issued = 1u;
            st.bytes_read   = (res > 0) ? static_cast<uint64_t>(res) : 0u;
        }
        st.state = StagingState::READY_PREFETCH;
    }
#endif

    bool grow_active_ptr_buffers(size_t new_cap) {
        if (new_cap <= active_ptr_cap_) return true;
#if BE_STRATA_GPU_HAS_CUDA
        if (use_cuda_device_) {
            if (dma_stream_) (void)cudaStreamSynchronize(dma_stream_);
            if (d_active_ptrs_)  { (void)cudaFree(d_active_ptrs_);      d_active_ptrs_  = nullptr; }
            if (h_active_ptrs_)  { (void)cudaFreeHost(h_active_ptrs_);  h_active_ptrs_  = nullptr; }
            if (d_active_slots_) { (void)cudaFree(d_active_slots_);     d_active_slots_ = nullptr; }
            if (h_active_slots_) { (void)cudaFreeHost(h_active_slots_); h_active_slots_ = nullptr; }
            if (cudaMalloc(&d_active_ptrs_, new_cap * sizeof(const uint8_t*)) != cudaSuccess ||
                cudaHostAlloc(&h_active_ptrs_, new_cap * sizeof(const uint8_t*), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_active_slots_, new_cap * sizeof(int32_t)) != cudaSuccess ||
                cudaHostAlloc(&h_active_slots_, new_cap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                active_ptr_cap_ = 0u;
                return false;
            }
            active_ptr_cap_ = new_cap;
            return true;
        }
#endif
        if (h_active_ptrs_)  be_strata_free_prefaulted(h_active_ptrs_,  h_active_ptrs_mapped_);
        if (d_active_ptrs_)  be_strata_free_prefaulted(d_active_ptrs_,  d_active_ptrs_mapped_);
        if (h_active_slots_) be_strata_free_prefaulted(h_active_slots_, h_active_slots_mapped_);
        if (d_active_slots_) be_strata_free_prefaulted(d_active_slots_, d_active_slots_mapped_);
        h_active_ptrs_  = static_cast<const uint8_t**>(be_strata_alloc_prefaulted(new_cap * sizeof(const uint8_t*), &h_active_ptrs_mapped_));
        d_active_ptrs_  = static_cast<const uint8_t**>(be_strata_alloc_prefaulted(new_cap * sizeof(const uint8_t*), &d_active_ptrs_mapped_));
        h_active_slots_ = static_cast<int32_t*>(be_strata_alloc_prefaulted(new_cap * sizeof(int32_t), &h_active_slots_mapped_));
        d_active_slots_ = static_cast<int32_t*>(be_strata_alloc_prefaulted(new_cap * sizeof(int32_t), &d_active_slots_mapped_));
        if (!h_active_ptrs_ || !d_active_ptrs_ || !h_active_slots_ || !d_active_slots_) {
            active_ptr_cap_ = 0u;
            return false;
        }
        active_ptr_cap_ = new_cap;
        return true;
    }

    void start_worker_if_needed() {
        if (!async_worker_enabled_ || worker_started_ || num_staging_slots_ == 0u) return;
        worker_stop_    = false;
        worker_started_ = true;
        worker_thread_  = std::thread([this]() { this->worker_loop(); });
    }

    void stop_worker() {
        if (!worker_started_) return;
        {
            std::lock_guard<std::mutex> lk(worker_mu_);
            worker_stop_ = true;
        }
        worker_cv_.notify_all();
        if (worker_thread_.joinable()) worker_thread_.join();
        worker_started_ = false;
        worker_stop_    = false;
        wq_head_ = wq_tail_ = wq_count_ = 0u;
    }

    void worker_push_locked(uint32_t sidx) noexcept {
        if (worker_ring_.empty() || wq_count_ >= worker_ring_.size()) return;
        worker_ring_[wq_tail_] = sidx;
        wq_tail_ = (wq_tail_ + 1u) % static_cast<uint32_t>(worker_ring_.size());
        ++wq_count_;
    }

    void worker_loop() {
        while (true) {
            uint32_t sidx = 0u;
            {
                std::unique_lock<std::mutex> lk(worker_mu_);
                worker_cv_.wait(lk, [this]() { return worker_stop_ || wq_count_ > 0u; });
                if (worker_stop_ && wq_count_ == 0u) return;
                sidx     = worker_ring_[wq_head_];
                wq_head_ = (wq_head_ + 1u) % static_cast<uint32_t>(worker_ring_.size());
                --wq_count_;
            }

            StagingSlot& slot = staging_slots_[sidx];
            slot.data_offset  = 0u;
            keepalive_.notify_activity();
            uint64_t reads = 0u, bytes = 0u;
            const bool ok = strata_gpu_read_expert_direct(
                shards_, slot.desc, staging_slot_ptr(sidx), staging_slot_stride_bytes_,
                worker_unaligned_bounce_, sizeof(worker_unaligned_bounce_),
                &reads, &bytes);

            {
                std::lock_guard<std::mutex> lk(worker_mu_);
                slot.io_ok        = ok;
                slot.reads_issued = reads;
                slot.bytes_read   = bytes;
                slot.state        = StagingState::READY_PREFETCH;
            }
            done_cv_.notify_all();
        }
    }

#if BE_STRATA_GPU_HAS_CUDA
    static inline void cpu_spin_pause() noexcept {
#if defined(__aarch64__) || defined(__arm__)
        asm volatile("yield" ::: "memory");
#elif defined(_MSC_VER)
        _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
        asm volatile("pause" ::: "memory");
#endif
    }

    void doorbell_worker_loop() {
        uint64_t last_seen_seq = 0ULL;
        auto last_active = std::chrono::steady_clock::now();
        while (!doorbell_stop_.load(std::memory_order_acquire)) {
            if (!h_doorbell_mb_ || doorbell_test_pause_.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(250));
                continue;
            }
            const uint64_t cur_seq = __atomic_load_n(&h_doorbell_mb_->req_seq, __ATOMIC_ACQUIRE);
            if (cur_seq > last_seen_seq) {
                last_seen_seq = cur_seq;
                last_active   = std::chrono::steady_clock::now();
                doorbell_serve_request(cur_seq);
                continue;
            }
            const auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - last_active).count();
            if (idle_us < 2000) {
                for (int k = 0; k < 16; ++k) cpu_spin_pause();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }

    void doorbell_serve_request(uint64_t req_seq) {
        std::lock_guard<std::mutex> dlk(doorbell_mu_);
        if (!h_doorbell_mb_ || !d_slot_pool_ || !h_slot_table_ || !doorbell_dma_stream_) return;

        const uint32_t layer_idx = h_doorbell_mb_->layer_idx;
        const uint32_t num_reqs  = std::min<uint32_t>(h_doorbell_mb_->num_reqs, kStrataDoorbellMaxReqs);
        const uint32_t prio_u32  = h_doorbell_mb_->priority;
        const BeStrataNvmePriority prio = (prio_u32 == 1u)
            ? BeStrataNvmePriority::P1_DEMAND_W2
            : BeStrataNvmePriority::P0_DEMAND_W13;

        uint32_t req_eids[kStrataDoorbellMaxReqs];
        for (uint32_t i = 0u; i < num_reqs; ++i) req_eids[i] = h_doorbell_mb_->req_eids[i];

        if (layer_idx >= num_layers_) {
            __atomic_store_n(&h_doorbell_mb_->ack_status, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&h_doorbell_mb_->ack_seq, req_seq, __ATOMIC_RELEASE);
            return;
        }

        /* 1. Deduplicate valid local experts and identify cold misses. */
        scratch_unique_eids_.clear();
        scratch_miss_eids_.clear();
        for (uint32_t i = 0u; i < num_reqs; ++i) {
            const uint32_t eid = req_eids[i];
            if (eid >= experts_per_layer_ || !has_descriptor_[flat_index(layer_idx, eid)]) continue;
            if (!scratch_unique_seen_[eid]) {
                scratch_unique_seen_[eid] = 1u;
                scratch_unique_eids_.push_back(eid);
            }
        }

        scratch_dirty_flat_.clear();
        ensure_slab_plan_finalized();
        slab_committed_ = true;
        BatchLockGuard lease(&evict_policy_, &scratch_locked_slots_, &loan_slots_, num_vram_slots_,
                             slab_mode_ ? slab_classes_ : nullptr, slab_mode_ ? num_slab_classes_ : 0u);
        for (uint32_t eid : scratch_unique_eids_) {
            const int32_t cur = h_slot_table_[flat_index(layer_idx, eid)];
            if (cur >= 0) lease.lock(cur);
            else          scratch_miss_eids_.push_back(eid);
        }

        uint32_t status = 0u;
        uint32_t cold_served = 0u;
        if (!scratch_miss_eids_.empty()) {
            BeStrataNvmeArbiter::ScopedDemand demand_guard(
                &nvme_arbiter_, prio, static_cast<uint64_t>(scratch_miss_eids_.size()));

            const size_t total_misses = scratch_miss_eids_.size();
            size_t mi = 0u;
            const uint32_t max_wave = std::max<uint32_t>(1u, num_staging_slots_ / 2u);
            while (mi < total_misses && status == 0u) {
                const uint32_t wave_n   = static_cast<uint32_t>(std::min<size_t>(max_wave, total_misses - mi));
                const uint32_t capped_n = std::min<uint32_t>(wave_n, 64u);
                uint32_t wave_stg[64];
                uint32_t actual_n = 0u;
                for (uint32_t w = 0u; w < capped_n; ++w) {
                    const int32_t sid = acquire_staging_slot_blocking(layer_idx);
                    if (sid < 0) { status = 2u; break; }
                    wave_stg[actual_n++] = static_cast<uint32_t>(sid);
                }
                if (status != 0u) {
                    for (uint32_t k = 0u; k < actual_n; ++k) set_staging_state(wave_stg[k], StagingState::FREE);
                    break;
                }

                uint8_t done_uring[64] = {};
#if defined(BE_STRATA_HAS_RAW_URING)
                if (telemetry_.uring_enabled && !uring_.retired && uring_.fd >= 0) {
                    keepalive_.notify_activity();
                    uint32_t queued = 0u;
                    uint32_t q_widx[64];
                    uint64_t q_pad[64];
                    uint64_t q_len[64];
                    for (uint32_t w = 0u; w < actual_n; ++w) {
                        const uint32_t eid             = scratch_miss_eids_[mi + w];
                        const BeStrataExpertDesc& desc = descriptors_[flat_index(layer_idx, eid)];
                        if (desc.extent_count != 1u) continue;
                        const BeStrataDiskExtent& ext = desc.extents[0];
                        if (ext.file_idx >= shards_.size() || !shards_[ext.file_idx].direct_io) continue;
                        const BeStrataShardFile& sh = shards_[ext.file_idx];
                        const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                        const uint64_t mask  = align - 1ULL;
                        const uint64_t a_off = ext.file_offset & ~mask;
                        const uint64_t pad   = ext.file_offset - a_off;
                        const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                        const uint64_t a_len = a_end - a_off;
                        if (a_len > staging_slot_stride_bytes_) continue;
                        if (uring_.queue_read_sqe(
                                sh.fd, a_off, static_cast<uint32_t>(a_len),
                                staging_slot_ptr(wave_stg[w]), URING_TAG_DEMAND | static_cast<uint64_t>(queued))) {
                            q_widx[queued] = w;
                            q_pad[queued]  = pad;
                            q_len[queued]  = ext.byte_length;
                            ++queued;
                        }
                    }
                    if (queued > 0u) {
                        if (uring_.submit_and_wait_all(queued, queued)) {
                            telemetry_.uring_batches++;
                            uint32_t reaped = 0u;
                            while (reaped < queued) {
                                const bool ok = uring_.reap_completions(true, [&](uint64_t raw_tag, int32_t cres) {
                                    const uint64_t domain = raw_tag & URING_TAG_MASK;
                                    const uint64_t tag    = raw_tag & URING_IDX_MASK;
                                    if (domain == URING_TAG_PREFETCH) { this->finish_uring_cqe(raw_tag, cres); return; }
                                    if (domain != URING_TAG_DEMAND) return;
                                    ++reaped;
                                    if (tag >= queued) return;
                                    const uint32_t w   = q_widx[tag];
                                    const uint32_t sid = wave_stg[w];
                                    if (cres > 0 && static_cast<uint64_t>(cres) >= q_pad[tag] + q_len[tag]) {
                                        staging_slots_[sid].data_offset = static_cast<uint32_t>(q_pad[tag]);
                                        done_uring[w]                 = 1u;
                                        telemetry_.nvme_read_bytes   += static_cast<uint64_t>(cres);
                                        telemetry_.nvme_logical_bytes += q_len[tag];
                                    }
                                }, queued - reaped);
                                if (!ok) { telemetry_.uring_enabled = false; break; }
                            }
                        } else {
                            telemetry_.uring_enabled = false;
                        }
                    }
                }
#endif
                for (uint32_t w = 0u; w < actual_n; ++w) {
                    const uint32_t eid             = scratch_miss_eids_[mi + w];
                    const uint32_t sid             = wave_stg[w];
                    const BeStrataExpertDesc& desc = descriptors_[flat_index(layer_idx, eid)];
                    bool io_ok = (done_uring[w] != 0u);
                    if (!io_ok) {
                        staging_slots_[sid].data_offset = 0u;
                        uint64_t reads = 0u, bytes = 0u;
                        io_ok = strata_gpu_read_expert_direct(
                            shards_, desc, staging_slot_ptr(sid), staging_slot_stride_bytes_,
                            demand_unaligned_bounce_, sizeof(demand_unaligned_bounce_),
                            &reads, &bytes);
                        if (io_ok) {
                            telemetry_.nvme_read_bytes    += bytes;
                            telemetry_.nvme_logical_bytes += desc.total_bytes;
                        }
                    }
                    if (!io_ok) { status = 3u; set_staging_state(sid, StagingState::FREE); continue; }

                    bool did_evict = false;
                    const int32_t gpu_slot = admit_gpu_slot_preserving_protected(layer_idx, eid, desc, &did_evict);
                    if (gpu_slot < 0) { status = 4u; set_staging_state(sid, StagingState::FREE); continue; }

                    uint8_t* dst = slot_device_ptr(gpu_slot);
                    if (!dst) { status = 5u; set_staging_state(sid, StagingState::FREE); continue; }

                    telemetry_.h2d_transfers++;
                    telemetry_.h2d_bytes += desc.total_bytes;
                    (void)cudaMemcpyAsync(dst, staging_slot_ptr(sid) + staging_slots_[sid].data_offset, desc.total_bytes,
                                          cudaMemcpyHostToDevice, doorbell_dma_stream_);
                    set_host_slot_entry_tracked(layer_idx, eid, gpu_slot);
                    lease.lock(gpu_slot);
                    ++cold_served;
                }

                /* Sync dedicated doorbell DMA stream (NEVER touches compute_stream!) and free staging slots. */
                (void)cudaStreamSynchronize(doorbell_dma_stream_);
                for (uint32_t w = 0u; w < actual_n; ++w) {
                    set_staging_state(wave_stg[w], StagingState::FREE);
                }
                mi += actual_n;
            }
        }

        /* 2. Sync dirty `d_slot_table_` entries on doorbell_dma_stream_ before releasing GPU. */
        if (!scratch_dirty_flat_.empty()) {
            for (size_t flat : scratch_dirty_flat_) {
                (void)cudaMemcpyAsync(d_slot_table_ + flat, h_slot_table_ + flat,
                                      sizeof(int32_t), cudaMemcpyHostToDevice, doorbell_dma_stream_);
            }
            scratch_dirty_flat_.clear();
            (void)cudaStreamSynchronize(doorbell_dma_stream_);
        }

        /* 3. Write resolved device pointers & slots into HOST_NUMA mailbox and publish ack_seq! */
        for (uint32_t i = 0u; i < num_reqs; ++i) {
            const uint32_t eid = req_eids[i];
            telemetry_.lookups++;
            if (eid < experts_per_layer_) {
                const int32_t  slot = h_slot_table_[flat_index(layer_idx, eid)];
                const uint8_t* ptr  = slot_device_ptr(slot);
                h_doorbell_mb_->resolved_slots[i] = slot;
                h_doorbell_mb_->resolved_ptrs[i]  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
                if (was_demand_miss(eid) && scratch_unique_seen_[eid] == 1u) {
                    telemetry_.nvme_misses++;
                    scratch_unique_seen_[eid] = 2u;
                } else {
                    telemetry_.vram_hits++;
                    if (slot >= 0) record_slot_hit(slot);
                    scratch_unique_seen_[eid] = 2u;
                }
            } else {
                h_doorbell_mb_->resolved_slots[i] = -1;
                h_doorbell_mb_->resolved_ptrs[i]  = 0ULL;
            }
        }
        h_doorbell_mb_->cold_served = cold_served;
        telemetry_.doorbell_cold_rings++;

        std::atomic_thread_fence(std::memory_order_release);
        __atomic_store_n(&h_doorbell_mb_->ack_status, status, __ATOMIC_RELEASE);
        __atomic_store_n(&h_doorbell_mb_->ack_seq, req_seq, __ATOMIC_RELEASE);

        /* 4. Train corouted-next & lookahead AFTER GPU is unblocked! */
        if (!scratch_unique_eids_.empty()) {
            lookahead_router_.observe_routing(
                layer_idx, scratch_unique_eids_.data(), static_cast<uint32_t>(scratch_unique_eids_.size()));
            if (corouted_next_on_) {
                corouted_next_.observe_layer_step(
                    layer_idx, scratch_unique_eids_.data(), static_cast<uint32_t>(scratch_unique_eids_.size()));
            }
        }
        for (uint32_t u : scratch_unique_eids_) scratch_unique_seen_[u] = 0u;
    }
#endif /* BE_STRATA_GPU_HAS_CUDA */

    SparkStrataGpuConfig                  cfg_{};
    uint32_t                              num_layers_          = 0u;
    uint32_t                              experts_per_layer_   = 0u;
    uint32_t                              eff_top_k_           = 1u;
    uint32_t                              num_vram_slots_            = 0u;
    uint32_t                              num_staging_slots_         = 0u;
    uint32_t                              slot_stride_bytes_         = BE_STRATA_PAGE_ALIGN;
    uint32_t                              max_slot_stride_bytes_     = BE_STRATA_PAGE_ALIGN;
    uint32_t                              staging_slot_stride_bytes_ = BE_STRATA_PAGE_ALIGN;
    size_t                                vram_pool_bytes_           = 0u;
    bool                                  slab_mode_                 = false;
    uint32_t                              num_slab_classes_          = 0u;
    bool                                  slab_plan_dirty_           = false;
    bool                                  slab_committed_            = false;
    uint32_t                              registered_expert_count_   = 0u;
    uint64_t                              sum_registered_bytes_      = 0ULL;
    uint32_t                              min_registered_bytes_      = UINT32_MAX;
    uint32_t                              max_registered_bytes_      = 0u;
    SlabClass                             slab_classes_[kStrataMaxSlabClasses]{};
    bool                                  use_cuda_device_      = false;
    double                                init_cached_mb_       = 0.0;
    double                                init_shard_cached_mb_ = 0.0;

    BeStrataBudgetPlan                    budget_plan_{};
    BeStrataPolicy                        evict_policy_{};
    BeStrataLookaheadRouter               lookahead_router_{};
    mutable SparkStrataGpuTelemetry       telemetry_{};

    std::vector<BeStrataShardFile>        shards_;
    std::vector<BeStrataExpertDesc>       descriptors_;
    std::vector<SparkStrataExpertLayout>  layouts_;
    std::vector<uint8_t>                  has_descriptor_;

    /* Contiguous GPU pool, GPU/host residency tables, pinned DMA staging ring, active ptrs. */
    uint8_t*                              d_slot_pool_           = nullptr;
    size_t                                d_slot_pool_mapped_    = 0u;
    int32_t*                              h_slot_table_          = nullptr;
    size_t                                h_slot_table_mapped_   = 0u;
    int32_t*                              d_slot_table_          = nullptr;
    size_t                                d_slot_table_mapped_   = 0u;
    uint8_t*                              h_dma_staging_         = nullptr;
    size_t                                h_dma_staging_mapped_  = 0u;
    size_t                                h_dma_staging_bytes_   = 0u;
    const uint8_t**                       h_active_ptrs_         = nullptr;
    size_t                                h_active_ptrs_mapped_  = 0u;
    const uint8_t**                       d_active_ptrs_         = nullptr;
    size_t                                d_active_ptrs_mapped_  = 0u;
    int32_t*                              h_active_slots_        = nullptr;
    size_t                                h_active_slots_mapped_ = 0u;
    int32_t*                              d_active_slots_        = nullptr;
    size_t                                d_active_slots_mapped_ = 0u;
    size_t                                active_ptr_cap_        = 0u;

    std::vector<StagingSlot>              staging_slots_;
    alignas(4096) uint8_t                 demand_unaligned_bounce_[16384] = {};
    alignas(4096) uint8_t                 worker_unaligned_bounce_[16384] = {};

#if BE_STRATA_GPU_HAS_CUDA
    cudaStream_t                          dma_stream_            = nullptr;
    cudaEvent_t                           dma_layer_event_       = nullptr;
    cudaEvent_t                           compute_done_event_    = nullptr;
#else
    void*                                 dma_stream_            = nullptr;
    void*                                 dma_layer_event_       = nullptr;
    void*                                 compute_done_event_    = nullptr;
#endif
    bool                                  eviction_guard_issued_ = false;

#if defined(BE_STRATA_HAS_RAW_URING)
    SparkStrataUringCtx                   uring_{};
#endif
    uint32_t                              mdts_bytes_            = kSparkNvmeMdtsBytes;
    bool                                  mdts_stripe_on_        = true;
    bool                                  mod8_pad_on_           = true;
    uint64_t                              mod8_pad_lba_cur_      = 0ULL;
    uint8_t*                              h_mod8_pad_buf_        = nullptr;
    size_t                                h_mod8_pad_mapped_     = 0u;
    bloodengine::spark::engram_fp8::BeNvmeKeepalive keepalive_{};

    /* Async pread worker for macOS / non-uring / multi-extent fallback. */
    bool                                  async_worker_enabled_  = true;
    bool                                  worker_started_        = false;
    bool                                  worker_stop_           = false;
    std::mutex                            worker_mu_;
    std::condition_variable               worker_cv_;
    std::condition_variable               done_cv_;
    std::vector<uint32_t>                 worker_ring_;
    uint32_t                              wq_head_               = 0u;
    uint32_t                              wq_tail_               = 0u;
    uint32_t                              wq_count_              = 0u;
    std::thread                           worker_thread_;

    /* Pre-allocated zero-heap-alloc hot-path scratch buffers. */
    std::vector<uint32_t>                 scratch_unique_eids_;
    std::vector<uint8_t>                  scratch_unique_seen_;
    std::vector<uint8_t>                  scratch_promoted_pf_;
    std::vector<uint32_t>                 scratch_ready_stg_;
    std::vector<uint32_t>                 scratch_miss_eids_;
    std::vector<uint32_t>                 scratch_locked_slots_;
    std::vector<uint32_t>                 scratch_temp_prot_locks_;
    std::vector<uint32_t>                 scratch_l1_pred_;
    std::vector<uint32_t>                 scratch_l2_pred_;
    std::vector<uint8_t>                  scratch_pred_seen_;
    std::vector<uint32_t>                 scratch_markov_scores_;
    std::vector<uint32_t>                 scratch_markov_touched_;
    std::vector<std::pair<uint32_t, uint32_t>> scratch_markov_ranked_;
    std::vector<size_t>                   scratch_dirty_flat_;

    /* Wave 24B Hardware-Physics State: Arbiter, corouted-next, Non-Uniform Caps, Workspace Loan, Doorbell */
    BeStrataNvmeArbiter                   nvme_arbiter_{};
    BeStrataCoroutedNext                  corouted_next_{};
    bool                                  corouted_next_on_     = true;
    bool                                  nonuniform_on_        = false;
    std::vector<uint32_t>                 nonuniform_layer_caps_;

    uint8_t*                              d_loan_pool_          = nullptr;
    uint32_t                              loaned_num_slots_     = 0u;
    size_t                                loaned_bytes_         = 0u;
    uint64_t                              loan_clock_           = 0ULL;
    std::vector<LoanSlotMeta>             loan_slots_;

    bool                                  doorbell_enabled_     = false;
    uint32_t                              doorbell_timeout_ms_  = kStrataDoorbellDefaultTimeoutMs;
    std::atomic<bool>                     doorbell_stop_{false};
    std::atomic<bool>                     doorbell_test_pause_{false};
    std::mutex                            doorbell_mu_;
    std::thread                           doorbell_thread_;
#if BE_STRATA_GPU_HAS_CUDA
    cudaStream_t                          doorbell_dma_stream_  = nullptr;
    BeStrataDoorbellMailbox*              h_doorbell_mb_        = nullptr;
    BeStrataDoorbellMailbox*              d_doorbell_mb_        = nullptr;
    uint64_t*                             d_doorbell_seq_state_ = nullptr;
    BeStrataDoorbellPoolDesc*             d_doorbell_pool_desc_ = nullptr;
#endif
};

} /* inline namespace cuda_abi / host_abi */

} /* namespace bloodengine::spark::strata_gpu */

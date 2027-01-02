/*
 * spark_compact_scales_l2_moe.cuh — Zero-Spill Blackwell GB10 (sm_121a) Primitives:
 *   A. 0-ULP Lossless 1-Bit / 2-Bit UE8M0 Compact Scale Side-Tables (`BeCompactUe8m0Scales`,
 *      `be_compact_ue8m0_pack`, `be_compact_ue8m0_decode_u8`, `k_compact_ue8m0_mxfp8_gemv`)
 *   B. Persisting-L2 N-Slab Prefill MoE `down_proj` Accumulator (`BeL2SlabDownConfig`,
 *      `BeL2SlabPlan`, `be_l2_slab_enable_persisting`, `be_l2_slab_demote_streaming`,
 *      `k_l2_slab_down_accum_flush`)
 *   C. Split Wait/Go Blackwell PDL Macros (`BE_PDL_PREFETCH_WAIT`, `BE_PDL_EARLY_GO`)
 *      + Static Constant-Pointer Prefetch Helpers + `k_split_pdl_gemv_demo`
 *
 * Compilation & Hardware Invariants:
 *   - Compiles cleanly on macOS host (`clang++ -O3 -std=c++17 -Wall -Wextra -Werror -x c++`)
 *     AND Linux CUDA (`nvcc -gencode=arch=compute_121a,code=sm_121a -O3 -std=c++17
 *     -Werror=all-warnings -Xptxas=-v`, zero `--use_fast_math`).
 *   - ZERO FP16 (`__half` / `__half2`) anywhere (pure-bitwise FP8 E4M3 / UE8M0 -> IEEE FP32).
 *   - ZERO stack frame, ZERO register spills, ZERO local-memory arrays across all GPU kernels.
 *   - Strict single-exit Programmatic Dependent Launch (`griddepcontrol.wait` before any
 *     upstream-produced dynamic load; zero global stores after `griddepcontrol.launch_dependents`).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__CUDACC__)
#define BE_W15B_HAS_CUDA 1
#include <cuda_runtime.h>
#if defined(__has_include)
#if __has_include("be_quant_math.cuh")
#include "be_quant_math.cuh"
#else
#include "../common/be_quant_math.cuh"
#endif
#else
#include "../common/be_quant_math.cuh"
#endif
#define BE_W15B_HD __host__ __device__ __forceinline__
#define BE_W15B_D  __device__ __forceinline__
#else
#define BE_W15B_HAS_CUDA 0
#define BE_W15B_HD inline
#endif

/* ============================================================================
 * Split Wait/Go Programmatic Dependent Launch (PDL) Macros (sm_90+ / sm_121a)
 *
 * Contract (strict single-exit, zero global stores after launch_dependents):
 *   1. Downstream consumer may issue ONLY static read-only constant-pointer
 *      weight/scale prefetches (`be_pdl_prefetch_*_const`) BEFORE
 *      `BE_PDL_PREFETCH_WAIT()`. Never read upstream-produced dynamic buffers
 *      before `BE_PDL_PREFETCH_WAIT()`.
 *   2. Upstream producer emits `BE_PDL_EARLY_GO()` only AFTER every global
 *      write is issued (and after `__syncthreads()` when multiple warps write).
 *      Strictly ZERO global stores, atomics, or reductions may follow
 *      `BE_PDL_EARLY_GO()`.
 *   3. No early `return` may bypass either wait or go in a PDL kernel.
 * ============================================================================ */

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                                  \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
    } while (0)
#else
#define BE_PDL_ENTRY() do {} while (0)
#endif
#endif

#ifndef BE_PDL_TAIL
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_TAIL()                                                   \
    do {                                                                \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define BE_PDL_TAIL() do {} while (0)
#endif
#endif

#ifndef BE_PDL_PREFETCH_WAIT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_PREFETCH_WAIT()                                          \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
    } while (0)
#else
#define BE_PDL_PREFETCH_WAIT() do {} while (0)
#endif
#endif

#ifndef BE_PDL_EARLY_GO
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_EARLY_GO()                                               \
    do {                                                                \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define BE_PDL_EARLY_GO() do {} while (0)
#endif
#endif

namespace bloodengine::spark::w15b {

/* ============================================================================
 * 0. Portable Bitwise IEEE-754 Math & Blackwell PTX Streaming/Prefetch Helpers
 * ============================================================================ */

BE_W15B_HD float be_u32_to_f32_bits(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

BE_W15B_HD uint32_t be_f32_to_u32_bits(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
#endif
}

BE_W15B_HD float be_fmaf_exact(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

BE_W15B_HD uint32_t be_popc32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__popc(x));
#elif defined(__clang__) || defined(__GNUC__)
    return static_cast<uint32_t>(__builtin_popcount(x));
#else
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    return (((x + (x >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
#endif
}

/* Exact OCP MX v1.0 UE8M0 -> IEEE FP32 (0-ULP identical across host & sm_121a):
 *   e == 0   -> 2^-127 (0x00400000 subnormal)
 *   e 1..254 -> 2^(e - 127)
 *   e == 255 -> canonical qNaN (0x7FC00000) */
BE_W15B_HD float be_decode_ue8m0_f32_exact(uint8_t e) {
    if (e == 255u) return be_u32_to_f32_bits(0x7FC00000u);
    if (e == 0u)   return be_u32_to_f32_bits(0x00400000u);
    return be_u32_to_f32_bits(static_cast<uint32_t>(e) << 23u);
}

/* Exact pure-bitwise OCP FP8 E4M3 -> IEEE FP32 (zero __half, zero LUT, zero spills,
 * bit-identical across host C++ and Blackwell sm_121a for all 256 byte encodings). */
BE_W15B_HD float be_fp8_e4m3_to_f32_exact(uint8_t raw) {
    const uint32_t s = (static_cast<uint32_t>(raw) & 0x80u) << 24u;
    const uint32_t a = static_cast<uint32_t>(raw) & 0x7Fu;
    uint32_t bits = 0u;
    if (a == 0x7Fu) {
        bits = 0x7FC00000u; /* canonical qNaN */
    } else if (a == 0u) {
        bits = s; /* exact +/-0.0f */
    } else if (a < 8u) {
        /* Subnormals a in 1..7: exact value (-1)^s * a * 2^-9 */
        const uint32_t lz  = (a >= 4u) ? 0u : ((a >= 2u) ? 1u : 2u);
        const uint32_t exp = 120u - lz;
        const uint32_t man = ((a << (lz + 1u)) & 7u) << 20u;
        bits = s | (exp << 23u) | man;
    } else {
        /* Normals: exp in 1..15 -> biased FP32 exp = (a >> 3) + 120 */
        const uint32_t exp = (a >> 3u) + 120u;
        const uint32_t man = (a & 7u) << 20u;
        bits = s | (exp << 23u) | man;
    }
    return be_u32_to_f32_bits(bits);
}

#if BE_W15B_HAS_CUDA

/* Pre-wait static constant-pointer weight prefetch helpers:
 * Non-volatile read-only `.nc` loads preserve L1::no_allocate streaming semantics while
 * allowing ptxas to hoist and vector-pipeline multiple 128-bit weight loads across K. */
BE_W15B_D uint4 be_pdl_prefetch_u4_const(const uint4* base, size_t idx) {
    const void* addr = static_cast<const void*>(base + idx);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(addr));
    return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 out;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(addr));
    return out;
#else
    (void)addr;
    return __ldg(base + idx);
#endif
}

BE_W15B_D uint2 be_pdl_prefetch_u2_const(const uint2* base, size_t idx) {
    const void* addr = static_cast<const void*>(base + idx);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint2 out;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
        : "=r"(out.x), "=r"(out.y)
        : "l"(addr));
    return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 out;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];"
        : "=r"(out.x), "=r"(out.y)
        : "l"(addr));
    return out;
#else
    (void)addr;
    return __ldg(base + idx);
#endif
}

BE_W15B_D uint32_t be_pdl_prefetch_u32_const(const uint32_t* base, size_t idx) {
    const void* addr = static_cast<const void*>(base + idx);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
        : "=r"(out)
        : "l"(addr));
    return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t out;
    asm("ld.global.nc.u32 %0, [%1];"
        : "=r"(out)
        : "l"(addr));
    return out;
#else
    (void)addr;
    return __ldg(base + idx);
#endif
}

BE_W15B_D uint8_t be_pdl_prefetch_u8_const(const uint8_t* base, size_t idx) {
    const void* addr = static_cast<const void*>(base + idx);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u8 %0, [%1];"
        : "=r"(out)
        : "l"(addr));
    return static_cast<uint8_t>(out);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t out;
    asm("ld.global.nc.u8 %0, [%1];"
        : "=r"(out)
        : "l"(addr));
    return static_cast<uint8_t>(out);
#else
    (void)addr;
    return __ldg(base + idx);
#endif
}

/* Streaming (cache-evict-first) global stores so flushing an L2-persisting accumulator
 * to DRAM never pollutes or evicts the persisting L2 slab. */
BE_W15B_D void be_store_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

BE_W15B_D void be_store_u32_cs(void* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.u32 [%0], %1;"
                 :: "l"(ptr), "r"(v)
                 : "memory");
#else
    *reinterpret_cast<uint32_t*>(ptr) = v;
#endif
}

BE_W15B_D float be_w15b_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

#endif /* BE_W15B_HAS_CUDA */

/* ============================================================================
 * A. 0-ULP Lossless 1-Bit / 2-Bit UE8M0 Compact Scale Side-Tables
 *
 * Layout (16-row superblocks -> 1.75 bytes/row total metadata overhead, O(1)
 * branchless row lookup via 3 POPC instructions, exabyte-safe 64-bit offsets):
 *   - `sb_modes[ceil(rows / 16)]`:  16 x 2-bit per-row mode packed in uint32_t
 *       MODE_CONST (0): span == 0 -> 0 bits/group (0 payload bytes)
 *       MODE_1BIT  (1): span == 1 -> 1 bit/group  ((G + 7) / 8 payload bytes)
 *       MODE_2BIT  (2): span <= 3 -> 2 bits/group ((G + 3) / 4 payload bytes)
 *       MODE_RAW   (3): span >  3 -> 8 bits/group (G payload bytes, 100% lossless)
 *   - `sb_byte_offset[ceil(rows / 16)]`: starting byte offset of superblock payload
 *   - `row_min_e[rows]`:            base exponent min_e (uint8_t) per row
 *   - `payload[payload_bytes]`:     tightly bit-packed row payloads
 * ============================================================================ */

enum BeCompactUe8m0Mode : uint8_t {
    MODE_CONST = 0u,
    MODE_1BIT  = 1u,
    MODE_2BIT  = 2u,
    MODE_RAW   = 3u
};

struct BeCompactUe8m0Stats {
    uint32_t rows                   = 0u;
    uint32_t groups_per_row         = 0u;
    uint64_t raw_bytes              = 0ULL;
    uint64_t payload_bytes          = 0ULL;
    uint64_t metadata_bytes         = 0ULL;
    uint64_t total_compressed_bytes = 0ULL;
    double   compression_ratio      = 1.0;
    double   payload_only_ratio     = 1.0;
    uint32_t mode_counts[4]         = {0u, 0u, 0u, 0u};
};

/* Lightweight POD host/device view passed by value to kernels (zero std::vector on device). */
struct BeCompactUe8m0View {
    const uint32_t* sb_modes       = nullptr;
    const uint64_t* sb_byte_offset = nullptr;
    const uint8_t*  row_min_e      = nullptr;
    const uint8_t*  payload        = nullptr;
    uint32_t        rows           = 0u;
    uint32_t        groups_per_row = 0u;
    uint32_t        row_bytes_1b   = 0u;
    uint32_t        row_bytes_2b   = 0u;
    uint32_t        row_bytes_raw  = 0u;
};

/* O(1) zero-spill per-row header & payload-offset resolver (3 POPCs, zero loops). */
BE_W15B_HD void be_compact_ue8m0_row_info(
    const BeCompactUe8m0View& view,
    uint32_t row,
    uint8_t*  out_mode,
    uint8_t*  out_min_e,
    uint64_t* out_payload_off)
{
    const uint32_t sb  = row >> 4u;
    const uint32_t sub = row & 15u;
#if defined(__CUDA_ARCH__)
    const uint32_t modes_w = __ldg(view.sb_modes + sb);
    const uint64_t sb_off  = __ldg(view.sb_byte_offset + sb);
    const uint8_t  min_e   = __ldg(view.row_min_e + row);
#else
    const uint32_t modes_w = view.sb_modes[sb];
    const uint64_t sb_off  = view.sb_byte_offset[sb];
    const uint8_t  min_e   = view.row_min_e[row];
#endif
    const uint8_t mode = static_cast<uint8_t>((modes_w >> (sub << 1u)) & 3u);

    /* Prefix-mask all rows 0..(sub - 1) in this 16-row superblock; sub <= 15 => shift <= 30. */
    const uint32_t mask = (sub == 0u) ? 0u : ((1u << (sub << 1u)) - 1u);
    const uint32_t prev = modes_w & mask;
    const uint32_t b0   = prev & 0x55555555u;
    const uint32_t b1   = (prev >> 1u) & 0x55555555u;

    const uint32_t n_1b  = be_popc32(b0 & (~b1));
    const uint32_t n_2b  = be_popc32((~b0) & b1);
    const uint32_t n_raw = be_popc32(b0 & b1);

    const uint64_t intra =
        static_cast<uint64_t>(n_1b)  * static_cast<uint64_t>(view.row_bytes_1b) +
        static_cast<uint64_t>(n_2b)  * static_cast<uint64_t>(view.row_bytes_2b) +
        static_cast<uint64_t>(n_raw) * static_cast<uint64_t>(view.row_bytes_raw);

    *out_mode        = mode;
    *out_min_e       = min_e;
    *out_payload_off = sb_off + intra;
}

/* Fast group decode once per-row metadata is held in registers. */
BE_W15B_HD uint8_t be_compact_ue8m0_decode_from_row_u8(
    const uint8_t* payload,
    uint64_t row_payload_off,
    uint8_t  mode,
    uint8_t  min_e,
    uint32_t group)
{
    if (mode == MODE_CONST) {
        return min_e;
    }
    if (mode == MODE_1BIT) {
        const uint64_t idx = row_payload_off + static_cast<uint64_t>(group >> 3u);
#if defined(__CUDA_ARCH__)
        const uint8_t byte_v = __ldg(payload + idx);
#else
        const uint8_t byte_v = payload[idx];
#endif
        const uint32_t delta = (static_cast<uint32_t>(byte_v) >> (group & 7u)) & 1u;
        return static_cast<uint8_t>(static_cast<uint32_t>(min_e) + delta);
    }
    if (mode == MODE_2BIT) {
        const uint64_t idx = row_payload_off + static_cast<uint64_t>(group >> 2u);
#if defined(__CUDA_ARCH__)
        const uint8_t byte_v = __ldg(payload + idx);
#else
        const uint8_t byte_v = payload[idx];
#endif
        const uint32_t delta = (static_cast<uint32_t>(byte_v) >> ((group & 3u) << 1u)) & 3u;
        return static_cast<uint8_t>(static_cast<uint32_t>(min_e) + delta);
    }
    const uint64_t idx = row_payload_off + static_cast<uint64_t>(group);
#if defined(__CUDA_ARCH__)
    return __ldg(payload + idx);
#else
    return payload[idx];
#endif
}

/* Standalone zero-spill O(1) host+device UE8M0 scale unpacker for any (row, group). */
BE_W15B_HD uint8_t be_compact_ue8m0_decode_u8(
    const BeCompactUe8m0View& view,
    uint32_t row,
    uint32_t group)
{
    uint8_t  mode  = 0u;
    uint8_t  min_e = 0u;
    uint64_t off   = 0ULL;
    be_compact_ue8m0_row_info(view, row, &mode, &min_e, &off);
    return be_compact_ue8m0_decode_from_row_u8(view.payload, off, mode, min_e, group);
}

/* Owning container for compact UE8M0 scales (host buffers + optional GPU mirror). */
struct BeCompactUe8m0Scales {
    uint32_t              rows           = 0u;
    uint32_t              groups_per_row = 0u;
    uint32_t              row_bytes_1b   = 0u;
    uint32_t              row_bytes_2b   = 0u;
    uint32_t              row_bytes_raw  = 0u;
    std::vector<uint32_t> h_sb_modes;
    std::vector<uint64_t> h_sb_byte_offset;
    std::vector<uint8_t>  h_row_min_e;
    std::vector<uint8_t>  h_payload;
    BeCompactUe8m0Stats   stats{};

#if BE_W15B_HAS_CUDA
    uint32_t* d_sb_modes       = nullptr;
    uint64_t* d_sb_byte_offset = nullptr;
    uint8_t*  d_row_min_e      = nullptr;
    uint8_t*  d_payload        = nullptr;
#endif

    BeCompactUe8m0Scales() = default;
    BeCompactUe8m0Scales(const BeCompactUe8m0Scales&) = delete;
    BeCompactUe8m0Scales& operator=(const BeCompactUe8m0Scales&) = delete;

    BeCompactUe8m0Scales(BeCompactUe8m0Scales&& o) noexcept
        : rows(o.rows),
          groups_per_row(o.groups_per_row),
          row_bytes_1b(o.row_bytes_1b),
          row_bytes_2b(o.row_bytes_2b),
          row_bytes_raw(o.row_bytes_raw),
          h_sb_modes(std::move(o.h_sb_modes)),
          h_sb_byte_offset(std::move(o.h_sb_byte_offset)),
          h_row_min_e(std::move(o.h_row_min_e)),
          h_payload(std::move(o.h_payload)),
          stats(o.stats)
    {
#if BE_W15B_HAS_CUDA
        d_sb_modes       = o.d_sb_modes;       o.d_sb_modes       = nullptr;
        d_sb_byte_offset = o.d_sb_byte_offset; o.d_sb_byte_offset = nullptr;
        d_row_min_e      = o.d_row_min_e;      o.d_row_min_e      = nullptr;
        d_payload        = o.d_payload;        o.d_payload        = nullptr;
#endif
    }

    BeCompactUe8m0Scales& operator=(BeCompactUe8m0Scales&& o) noexcept {
        if (this != &o) {
            free_gpu();
            rows             = o.rows;
            groups_per_row   = o.groups_per_row;
            row_bytes_1b     = o.row_bytes_1b;
            row_bytes_2b     = o.row_bytes_2b;
            row_bytes_raw    = o.row_bytes_raw;
            h_sb_modes       = std::move(o.h_sb_modes);
            h_sb_byte_offset = std::move(o.h_sb_byte_offset);
            h_row_min_e      = std::move(o.h_row_min_e);
            h_payload        = std::move(o.h_payload);
            stats            = o.stats;
#if BE_W15B_HAS_CUDA
            d_sb_modes       = o.d_sb_modes;       o.d_sb_modes       = nullptr;
            d_sb_byte_offset = o.d_sb_byte_offset; o.d_sb_byte_offset = nullptr;
            d_row_min_e      = o.d_row_min_e;      o.d_row_min_e      = nullptr;
            d_payload        = o.d_payload;        o.d_payload        = nullptr;
#endif
        }
        return *this;
    }

    ~BeCompactUe8m0Scales() {
        free_gpu();
    }

    void free_gpu() {
#if BE_W15B_HAS_CUDA
        if (d_sb_modes)       { cudaFree(d_sb_modes);       d_sb_modes       = nullptr; }
        if (d_sb_byte_offset) { cudaFree(d_sb_byte_offset); d_sb_byte_offset = nullptr; }
        if (d_row_min_e)      { cudaFree(d_row_min_e);      d_row_min_e      = nullptr; }
        if (d_payload)        { cudaFree(d_payload);        d_payload        = nullptr; }
#endif
    }

    BeCompactUe8m0View host_view() const {
        BeCompactUe8m0View v{};
        v.sb_modes       = h_sb_modes.empty() ? nullptr : h_sb_modes.data();
        v.sb_byte_offset = h_sb_byte_offset.empty() ? nullptr : h_sb_byte_offset.data();
        v.row_min_e      = h_row_min_e.empty() ? nullptr : h_row_min_e.data();
        v.payload        = h_payload.empty() ? nullptr : h_payload.data();
        v.rows           = rows;
        v.groups_per_row = groups_per_row;
        v.row_bytes_1b   = row_bytes_1b;
        v.row_bytes_2b   = row_bytes_2b;
        v.row_bytes_raw  = row_bytes_raw;
        return v;
    }

#if BE_W15B_HAS_CUDA
    cudaError_t upload_to_gpu(cudaStream_t stream = nullptr) {
        free_gpu();
        if (rows == 0u || groups_per_row == 0u) return cudaSuccess;

        const size_t sb_modes_b = h_sb_modes.size() * sizeof(uint32_t);
        const size_t sb_off_b   = h_sb_byte_offset.size() * sizeof(uint64_t);
        const size_t min_e_b    = h_row_min_e.size() * sizeof(uint8_t);
        const size_t payload_b  = h_payload.empty() ? 1ULL : h_payload.size();

        cudaError_t err = cudaMalloc(&d_sb_modes, sb_modes_b);
        if (err != cudaSuccess) { free_gpu(); return err; }
        err = cudaMalloc(&d_sb_byte_offset, sb_off_b);
        if (err != cudaSuccess) { free_gpu(); return err; }
        err = cudaMalloc(&d_row_min_e, min_e_b);
        if (err != cudaSuccess) { free_gpu(); return err; }
        err = cudaMalloc(&d_payload, payload_b);
        if (err != cudaSuccess) { free_gpu(); return err; }

        err = cudaMemcpyAsync(d_sb_modes, h_sb_modes.data(), sb_modes_b, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) { free_gpu(); return err; }
        err = cudaMemcpyAsync(d_sb_byte_offset, h_sb_byte_offset.data(), sb_off_b, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) { free_gpu(); return err; }
        err = cudaMemcpyAsync(d_row_min_e, h_row_min_e.data(), min_e_b, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) { free_gpu(); return err; }
        if (!h_payload.empty()) {
            err = cudaMemcpyAsync(d_payload, h_payload.data(), h_payload.size(), cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) { free_gpu(); return err; }
        } else {
            err = cudaMemsetAsync(d_payload, 0, 1ULL, stream);
            if (err != cudaSuccess) { free_gpu(); return err; }
        }
        return cudaSuccess;
    }

    BeCompactUe8m0View device_view() const {
        BeCompactUe8m0View v{};
        v.sb_modes       = d_sb_modes;
        v.sb_byte_offset = d_sb_byte_offset;
        v.row_min_e      = d_row_min_e;
        v.payload        = d_payload;
        v.rows           = rows;
        v.groups_per_row = groups_per_row;
        v.row_bytes_1b   = row_bytes_1b;
        v.row_bytes_2b   = row_bytes_2b;
        v.row_bytes_raw  = row_bytes_raw;
        return v;
    }
#endif
};

/* Host lossless compressor: encodes raw [rows, groups_per_row] UE8M0 bytes into
 * `BeCompactUe8m0Scales`, returning exact compression ratio & per-mode row counts. */
inline BeCompactUe8m0Stats be_compact_ue8m0_pack(
    const uint8_t* raw_scales,
    uint32_t rows,
    uint32_t groups_per_row,
    BeCompactUe8m0Scales& out)
{
    out.free_gpu();
    out.rows           = rows;
    out.groups_per_row = groups_per_row;
    out.row_bytes_1b   = (groups_per_row + 7u) >> 3u;
    out.row_bytes_2b   = (groups_per_row + 3u) >> 2u;
    out.row_bytes_raw  = groups_per_row;
    out.h_sb_modes.clear();
    out.h_sb_byte_offset.clear();
    out.h_row_min_e.clear();
    out.h_payload.clear();

    BeCompactUe8m0Stats st{};
    st.rows           = rows;
    st.groups_per_row = groups_per_row;
    st.raw_bytes      = static_cast<uint64_t>(rows) * static_cast<uint64_t>(groups_per_row);

    if (rows == 0u || groups_per_row == 0u || raw_scales == nullptr) {
        st.compression_ratio  = 1.0;
        st.payload_only_ratio = 1.0;
        out.stats             = st;
        return st;
    }

    const uint32_t num_sb = (rows + 15u) >> 4u;
    out.h_sb_modes.assign(num_sb, 0u);
    out.h_sb_byte_offset.assign(num_sb, 0ULL);
    out.h_row_min_e.assign(rows, 0u);

    /* Pass 1: classify each row and compute exact payload size. */
    std::vector<uint8_t> row_modes(rows, 0u);
    uint64_t total_payload = 0ULL;
    for (uint32_t r = 0u; r < rows; ++r) {
        if ((r & 15u) == 0u) {
            out.h_sb_byte_offset[r >> 4u] = total_payload;
        }
        const uint8_t* row_ptr = raw_scales + static_cast<size_t>(r) * groups_per_row;
        uint8_t mn = row_ptr[0];
        uint8_t mx = row_ptr[0];
        for (uint32_t g = 1u; g < groups_per_row; ++g) {
            const uint8_t v = row_ptr[g];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        const uint32_t span = static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn);
        uint8_t mode = MODE_RAW;
        if (span == 0u) {
            mode = MODE_CONST;
        } else if (span == 1u) {
            mode = MODE_1BIT;
            total_payload += out.row_bytes_1b;
        } else if (span <= 3u) {
            mode = MODE_2BIT;
            total_payload += out.row_bytes_2b;
        } else {
            mode = MODE_RAW;
            total_payload += out.row_bytes_raw;
        }
        row_modes[r]           = mode;
        out.h_row_min_e[r]     = mn;
        out.h_sb_modes[r >> 4u] |= (static_cast<uint32_t>(mode) << ((r & 15u) << 1u));
        st.mode_counts[mode]  += 1u;
    }

    /* Pass 2: bit-pack each row tightly into `out.h_payload`. */
    out.h_payload.assign(static_cast<size_t>(total_payload), 0u);
    uint64_t cursor = 0ULL;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t  mode    = row_modes[r];
        const uint8_t  min_e   = out.h_row_min_e[r];
        const uint8_t* row_ptr = raw_scales + static_cast<size_t>(r) * groups_per_row;

        if (mode == MODE_CONST) {
            continue;
        } else if (mode == MODE_1BIT) {
            uint8_t* dst = out.h_payload.data() + static_cast<size_t>(cursor);
            for (uint32_t g = 0u; g < groups_per_row; ++g) {
                const uint32_t delta = static_cast<uint32_t>(row_ptr[g]) - static_cast<uint32_t>(min_e);
                dst[g >> 3u] |= static_cast<uint8_t>((delta & 1u) << (g & 7u));
            }
            cursor += out.row_bytes_1b;
        } else if (mode == MODE_2BIT) {
            uint8_t* dst = out.h_payload.data() + static_cast<size_t>(cursor);
            for (uint32_t g = 0u; g < groups_per_row; ++g) {
                const uint32_t delta = static_cast<uint32_t>(row_ptr[g]) - static_cast<uint32_t>(min_e);
                dst[g >> 2u] |= static_cast<uint8_t>((delta & 3u) << ((g & 3u) << 1u));
            }
            cursor += out.row_bytes_2b;
        } else {
            uint8_t* dst = out.h_payload.data() + static_cast<size_t>(cursor);
            std::memcpy(dst, row_ptr, groups_per_row);
            cursor += out.row_bytes_raw;
        }
    }

    st.payload_bytes = total_payload;
    st.metadata_bytes =
        static_cast<uint64_t>(out.h_sb_modes.size()) * sizeof(uint32_t) +
        static_cast<uint64_t>(out.h_sb_byte_offset.size()) * sizeof(uint64_t) +
        static_cast<uint64_t>(out.h_row_min_e.size()) * sizeof(uint8_t);
    st.total_compressed_bytes = st.payload_bytes + st.metadata_bytes;
    st.compression_ratio = (st.total_compressed_bytes > 0ULL)
        ? (static_cast<double>(st.raw_bytes) / static_cast<double>(st.total_compressed_bytes))
        : 1.0;
    st.payload_only_ratio = (st.payload_bytes > 0ULL)
        ? (static_cast<double>(st.raw_bytes) / static_cast<double>(st.payload_bytes))
        : static_cast<double>(st.raw_bytes);
    out.stats = st;
    return st;
}

/* Host warp-order FP32 exact reference for MXFP8 GEMV (matches `k_compact_ue8m0_mxfp8_gemv`
 * and `k_raw_ue8m0_mxfp8_gemv` to strict 0-ULP on every row and odd shape). */
inline void be_compact_ue8m0_mxfp8_gemv_host(
    const uint8_t*            w_fp8,       /* [rows, K] */
    const BeCompactUe8m0View& scales,      /* [rows, (K + 31) / 32] */
    const float*              x,           /* [K] */
    float*                    y_out,       /* [rows] */
    uint32_t                  rows,
    uint32_t                  K)
{
    const uint32_t G = (K + 31u) >> 5u;
    for (uint32_t r = 0u; r < rows; ++r) {
        uint8_t  mode  = 0u;
        uint8_t  min_e = 0u;
        uint64_t off   = 0ULL;
        be_compact_ue8m0_row_info(scales, r, &mode, &min_e, &off);

        const uint8_t* w_row = w_fp8 + static_cast<size_t>(r) * K;
        float lane_acc[32];
        for (uint32_t l = 0u; l < 32u; ++l) lane_acc[l] = 0.0f;

        for (uint32_t g_base = 0u; g_base < G; g_base += 16u) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t g  = g_base + (lane >> 1u);
                const uint32_t k0 = (g_base << 5u) + (lane << 4u);
                if (k0 < K) {
                    const uint8_t e  = be_compact_ue8m0_decode_from_row_u8(
                        scales.payload, off, mode, min_e, g);
                    const float   sc = be_decode_ue8m0_f32_exact(e);
                    const uint32_t kend = ((k0 + 16u) < K) ? (k0 + 16u) : K;
                    float s = 0.0f;
                    for (uint32_t k = k0; k < kend; ++k) {
                        s = be_fmaf_exact(be_fp8_e4m3_to_f32_exact(w_row[k]), x[k], s);
                    }
                    lane_acc[lane] = be_fmaf_exact(s, sc, lane_acc[lane]);
                }
            }
        }

        /* Exact butterfly warp_reduce_sum matching __shfl_xor_sync(offset = 16,8,4,2,1). */
        for (uint32_t off_s = 16u; off_s > 0u; off_s >>= 1u) {
            float tmp[32];
            for (uint32_t l = 0u; l < 32u; ++l) {
                tmp[l] = lane_acc[l] + lane_acc[l ^ off_s];
            }
            for (uint32_t l = 0u; l < 32u; ++l) lane_acc[l] = tmp[l];
        }
        y_out[r] = lane_acc[0];
    }
}

inline void be_raw_ue8m0_mxfp8_gemv_host(
    const uint8_t* w_fp8,       /* [rows, K] */
    const uint8_t* raw_scales,  /* [rows, (K + 31) / 32] */
    const float*   x,           /* [K] */
    float*         y_out,       /* [rows] */
    uint32_t       rows,
    uint32_t       K)
{
    const uint32_t G = (K + 31u) >> 5u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t* w_row = w_fp8 + static_cast<size_t>(r) * K;
        const uint8_t* s_row = raw_scales + static_cast<size_t>(r) * G;
        float lane_acc[32];
        for (uint32_t l = 0u; l < 32u; ++l) lane_acc[l] = 0.0f;

        for (uint32_t g_base = 0u; g_base < G; g_base += 16u) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t g  = g_base + (lane >> 1u);
                const uint32_t k0 = (g_base << 5u) + (lane << 4u);
                if (k0 < K) {
                    const float    sc   = be_decode_ue8m0_f32_exact(s_row[g]);
                    const uint32_t kend = ((k0 + 16u) < K) ? (k0 + 16u) : K;
                    float s = 0.0f;
                    for (uint32_t k = k0; k < kend; ++k) {
                        s = be_fmaf_exact(be_fp8_e4m3_to_f32_exact(w_row[k]), x[k], s);
                    }
                    lane_acc[lane] = be_fmaf_exact(s, sc, lane_acc[lane]);
                }
            }
        }

        for (uint32_t off_s = 16u; off_s > 0u; off_s >>= 1u) {
            float tmp[32];
            for (uint32_t l = 0u; l < 32u; ++l) {
                tmp[l] = lane_acc[l] + lane_acc[l ^ off_s];
            }
            for (uint32_t l = 0u; l < 32u; ++l) lane_acc[l] = tmp[l];
        }
        y_out[r] = lane_acc[0];
    }
}

#if BE_W15B_HAS_CUDA

/* Zero-spill warp-register 16-group UE8M0 unpacker:
 * All 32 lanes of a warp share the same row header (`mode`, `min_e`, `row_payload_off`).
 * Issues the minimum number of coalesced global loads (0B CONST, 2B 1BIT, 4B 2BIT, 16B RAW)
 * per 512 weights and distributes exact uint8_t exponents to lanes via 1-cycle __shfl_sync. */
BE_W15B_D uint8_t be_compact_ue8m0_decode_warp16(
    const uint8_t* __restrict__ payload,
    uint64_t row_payload_off,
    uint8_t  mode,
    uint8_t  min_e,
    uint32_t g_base,
    uint32_t groups_per_row,
    uint32_t lane)
{
    const uint32_t g_rel = lane >> 1u; /* 0..15 */
    if (mode == MODE_CONST) {
        return min_e;
    }
    if (mode == MODE_1BIT) {
        const uint32_t b_base = g_base >> 3u;
        const uint32_t row_b  = (groups_per_row + 7u) >> 3u;
        uint32_t bval = 0u;
        if (lane < 2u && (b_base + lane) < row_b) {
            bval = static_cast<uint32_t>(__ldg(payload + row_payload_off + b_base + lane));
        }
        const uint32_t byte_u = __shfl_sync(0xffffffffu, bval, static_cast<int>(g_rel >> 3u));
        const uint32_t delta  = (byte_u >> (g_rel & 7u)) & 1u;
        return static_cast<uint8_t>(static_cast<uint32_t>(min_e) + delta);
    }
    if (mode == MODE_2BIT) {
        const uint32_t b_base = g_base >> 2u;
        const uint32_t row_b  = (groups_per_row + 3u) >> 2u;
        uint32_t bval = 0u;
        if (lane < 4u && (b_base + lane) < row_b) {
            bval = static_cast<uint32_t>(__ldg(payload + row_payload_off + b_base + lane));
        }
        const uint32_t byte_u = __shfl_sync(0xffffffffu, bval, static_cast<int>(g_rel >> 2u));
        const uint32_t delta  = (byte_u >> ((g_rel & 3u) << 1u)) & 3u;
        return static_cast<uint8_t>(static_cast<uint32_t>(min_e) + delta);
    }
    uint32_t bval = 0u;
    if (lane < 16u && (g_base + lane) < groups_per_row) {
        bval = static_cast<uint32_t>(__ldg(payload + row_payload_off + g_base + lane));
    }
    const uint32_t raw_u = __shfl_sync(0xffffffffu, bval, static_cast<int>(g_rel));
    return static_cast<uint8_t>(raw_u);
}

BE_W15B_D float be_mxfp8_fma4_u32(uint32_t w4b, float4 x4, float s) {
    s = fmaf(be_fp8_e4m3_to_f32_exact(static_cast<uint8_t>( w4b         & 0xFFu)), x4.x, s);
    s = fmaf(be_fp8_e4m3_to_f32_exact(static_cast<uint8_t>((w4b >>  8u) & 0xFFu)), x4.y, s);
    s = fmaf(be_fp8_e4m3_to_f32_exact(static_cast<uint8_t>((w4b >> 16u) & 0xFFu)), x4.z, s);
    s = fmaf(be_fp8_e4m3_to_f32_exact(static_cast<uint8_t>((w4b >> 24u) & 0xFFu)), x4.w, s);
    return s;
}

/* Zero-spill MXFP8 GEMV with compact 1b/2b UE8M0 scale side-table:
 *   - 8 warps/CTA (256 threads), 1 warp = 1 output row, 128-bit `load_u4_l1_noalloc` weights
 *   - Handles arbitrary odd `rows` and odd `K` with strict 0-ULP parity vs raw UE8M0 GEMV
 *   - Strict single-exit PDL (`BE_PDL_ENTRY()` -> `BE_PDL_TAIL()`), 0 stack, 0 spills. */
__global__ __launch_bounds__(256, 4) void k_compact_ue8m0_mxfp8_gemv(
    const uint8_t*     __restrict__ d_w_fp8,  /* [rows, K] FP8 E4M3 */
    BeCompactUe8m0View              scales,   /* [rows, (K + 31) / 32] */
    const float*       __restrict__ d_x,      /* [K] */
    float*             __restrict__ d_y,      /* [rows] */
    uint32_t                        rows,
    uint32_t                        K)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < rows) {
        const uint32_t G = (K + 31u) >> 5u;
        uint32_t meta_packed = 0u;
        uint32_t off_lo      = 0u;
        uint32_t off_hi      = 0u;
        if (lane == 0u) {
            uint8_t  m_tmp = 0u;
            uint8_t  e_tmp = 0u;
            uint64_t o_tmp = 0ULL;
            be_compact_ue8m0_row_info(scales, row, &m_tmp, &e_tmp, &o_tmp);
            meta_packed = static_cast<uint32_t>(m_tmp) | (static_cast<uint32_t>(e_tmp) << 8u);
            off_lo      = static_cast<uint32_t>(o_tmp & 0xFFFFFFFFULL);
            off_hi      = static_cast<uint32_t>(o_tmp >> 32u);
        }
        meta_packed = __shfl_sync(0xffffffffu, meta_packed, 0);
        off_lo      = __shfl_sync(0xffffffffu, off_lo, 0);
        off_hi      = __shfl_sync(0xffffffffu, off_hi, 0);
        const uint8_t  mode    = static_cast<uint8_t>(meta_packed & 0xFFu);
        const uint8_t  min_e   = static_cast<uint8_t>((meta_packed >> 8u) & 0xFFu);
        const uint64_t row_off = static_cast<uint64_t>(off_lo) | (static_cast<uint64_t>(off_hi) << 32u);

        const uint8_t* w_row = d_w_fp8 + static_cast<size_t>(row) * K;
        const bool aligned_row =
            ((reinterpret_cast<uintptr_t>(w_row) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(d_x)   & 15ULL) == 0ULL);

        float acc = 0.0f;
        for (uint32_t g_base = 0u; g_base < G; g_base += 16u) {
            const uint8_t e = be_compact_ue8m0_decode_warp16(
                scales.payload, row_off, mode, min_e, g_base, G, lane);
            const uint32_t k0 = (g_base << 5u) + (lane << 4u);
            if (k0 < K) {
                const float sc = be_decode_ue8m0_f32_exact(e);
                float s = 0.0f;
                if (aligned_row && (k0 + 16u <= K)) {
                    const uint4 w4 = bloodengine::cuda_math::load_u4_l1_noalloc(
                        reinterpret_cast<const uint4*>(w_row + k0), 0u);
                    const float4* x4p = reinterpret_cast<const float4*>(d_x + k0);
                    s = be_mxfp8_fma4_u32(w4.x, __ldg(x4p + 0), s);
                    s = be_mxfp8_fma4_u32(w4.y, __ldg(x4p + 1), s);
                    s = be_mxfp8_fma4_u32(w4.z, __ldg(x4p + 2), s);
                    s = be_mxfp8_fma4_u32(w4.w, __ldg(x4p + 3), s);
                } else {
                    const uint32_t kend = ((k0 + 16u) < K) ? (k0 + 16u) : K;
                    for (uint32_t k = k0; k < kend; ++k) {
                        s = fmaf(be_fp8_e4m3_to_f32_exact(__ldg(w_row + k)), __ldg(d_x + k), s);
                    }
                }
                acc = fmaf(s, sc, acc);
            }
        }
        acc = be_w15b_warp_reduce_sum(acc);
        if (lane == 0u) {
            d_y[row] = acc;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Raw UE8M0 baseline GEMV with identical reduction order (for 0-ULP GPU verification). */
__global__ __launch_bounds__(256, 4) void k_raw_ue8m0_mxfp8_gemv(
    const uint8_t* __restrict__ d_w_fp8,      /* [rows, K] FP8 E4M3 */
    const uint8_t* __restrict__ d_raw_scales, /* [rows, (K + 31) / 32] */
    const float*   __restrict__ d_x,          /* [K] */
    float*         __restrict__ d_y,          /* [rows] */
    uint32_t                    rows,
    uint32_t                    K)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < rows) {
        const uint32_t G = (K + 31u) >> 5u;
        const uint8_t* w_row = d_w_fp8 + static_cast<size_t>(row) * K;
        const uint8_t* s_row = d_raw_scales + static_cast<size_t>(row) * G;
        const bool aligned_row =
            ((reinterpret_cast<uintptr_t>(w_row) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(d_x)   & 15ULL) == 0ULL);

        float acc = 0.0f;
        for (uint32_t g_base = 0u; g_base < G; g_base += 16u) {
            uint32_t bval = 0u;
            if (lane < 16u && (g_base + lane) < G) {
                bval = static_cast<uint32_t>(__ldg(s_row + g_base + lane));
            }
            const uint8_t e = static_cast<uint8_t>(
                __shfl_sync(0xffffffffu, bval, static_cast<int>(lane >> 1u)));
            const uint32_t k0 = (g_base << 5u) + (lane << 4u);
            if (k0 < K) {
                const float sc = be_decode_ue8m0_f32_exact(e);
                float s = 0.0f;
                if (aligned_row && (k0 + 16u <= K)) {
                    const uint4 w4 = bloodengine::cuda_math::load_u4_l1_noalloc(
                        reinterpret_cast<const uint4*>(w_row + k0), 0u);
                    const float4* x4p = reinterpret_cast<const float4*>(d_x + k0);
                    s = be_mxfp8_fma4_u32(w4.x, __ldg(x4p + 0), s);
                    s = be_mxfp8_fma4_u32(w4.y, __ldg(x4p + 1), s);
                    s = be_mxfp8_fma4_u32(w4.z, __ldg(x4p + 2), s);
                    s = be_mxfp8_fma4_u32(w4.w, __ldg(x4p + 3), s);
                } else {
                    const uint32_t kend = ((k0 + 16u) < K) ? (k0 + 16u) : K;
                    for (uint32_t k = k0; k < kend; ++k) {
                        s = fmaf(be_fp8_e4m3_to_f32_exact(__ldg(w_row + k)), __ldg(d_x + k), s);
                    }
                }
                acc = fmaf(s, sc, acc);
            }
        }
        acc = be_w15b_warp_reduce_sum(acc);
        if (lane == 0u) {
            d_y[row] = acc;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Verification kernel exercising standalone `be_compact_ue8m0_decode_u8` on GPU. */
__global__ __launch_bounds__(256, 4) void k_compact_ue8m0_unpack_all(
    BeCompactUe8m0View    scales,
    uint8_t* __restrict__ d_out)
{
    BE_PDL_ENTRY();
    const uint64_t total = static_cast<uint64_t>(scales.rows) * static_cast<uint64_t>(scales.groups_per_row);
    const uint64_t idx   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total && scales.groups_per_row > 0u) {
        const uint32_t r = static_cast<uint32_t>(idx / scales.groups_per_row);
        const uint32_t g = static_cast<uint32_t>(idx % scales.groups_per_row);
        d_out[idx] = be_compact_ue8m0_decode_u8(scales, r, g);
    }
    __syncthreads();
    BE_PDL_TAIL();
}

inline cudaError_t be_launch_compact_ue8m0_mxfp8_gemv(
    const uint8_t*            d_w_fp8,
    const BeCompactUe8m0View& scales,
    const float*              d_x,
    float*                    d_y,
    uint32_t                  rows,
    uint32_t                  K,
    cudaStream_t              stream     = nullptr,
    bool                      enable_pdl = true)
{
    if (rows == 0u) return cudaSuccess;
    const dim3 grid((rows + 7u) >> 3u, 1u, 1u);
    const dim3 block(256u, 1u, 1u);
    return bloodengine::cuda_math::be_launch_pdl(
        stream, grid, block, 0u, enable_pdl,
        k_compact_ue8m0_mxfp8_gemv, d_w_fp8, scales, d_x, d_y, rows, K);
}

inline cudaError_t be_launch_raw_ue8m0_mxfp8_gemv(
    const uint8_t* d_w_fp8,
    const uint8_t* d_raw_scales,
    const float*   d_x,
    float*         d_y,
    uint32_t       rows,
    uint32_t       K,
    cudaStream_t   stream     = nullptr,
    bool           enable_pdl = true)
{
    if (rows == 0u) return cudaSuccess;
    const dim3 grid((rows + 7u) >> 3u, 1u, 1u);
    const dim3 block(256u, 1u, 1u);
    return bloodengine::cuda_math::be_launch_pdl(
        stream, grid, block, 0u, enable_pdl,
        k_raw_ue8m0_mxfp8_gemv, d_w_fp8, d_raw_scales, d_x, d_y, rows, K);
}

#endif /* BE_W15B_HAS_CUDA */

/* ============================================================================
 * B. Persisting-L2 N-Slab Prefill MoE `down_proj` Accumulator
 *
 * Sub-chunks large prefill (`M >= 4096`, or whenever FP32 `[M, H]` exceeds the
 * configured persisting L2 window) along the output column dimension `H` into
 * N-slabs sized to fit inside GB10's 18 MiB persisting L2 cap (`8..16 MiB`
 * configurable). Each N-slab accumulates all active experts inside persisting L2,
 * then `k_l2_slab_down_accum_flush` streams the finished slab directly to final
 * `[M, H]` via `st.global.cs.v4.u32` (cache-bypass) while zeroing the L2 slab
 * in-place for the next N-slab. Post-op demotion releases persisting L2 lines so
 * subsequent `gate_up` / attention kernels keep the full 24 MiB L2 cache.
 * ============================================================================ */

struct BeL2SlabDownConfig {
    static constexpr size_t   kGb10MaxPersistingL2Bytes = 18ULL << 20; /* 18 MiB hardware cap */
    static constexpr size_t   kMinWindowBytes           =  8ULL << 20; /*  8 MiB min window */
    static constexpr size_t   kMaxWindowBytes           = 16ULL << 20; /* 16 MiB max default */
    static constexpr size_t   kDefaultWindowBytes       = 12ULL << 20; /* 12 MiB balanced */
    static constexpr uint32_t kDefaultMThreshold        = 4096u;
    static constexpr uint32_t kDefaultNAlign            = 64u;

    size_t   target_l2_bytes   = kDefaultWindowBytes; /* Clamped to [8 MiB, 16 MiB] (<= 18 MiB) */
    uint32_t m_threshold       = kDefaultMThreshold;  /* Prefill M >= 4096 sub-chunk trigger */
    uint32_t n_align           = kDefaultNAlign;      /* Tensor Core BN alignment (default 64) */
    float    hit_ratio         = 1.0f;                /* accessPolicyWindow.hitRatio in (0, 1] */
    bool     enable_l2_persist = true;                /* Configure persisting accessPolicyWindow */
    bool     demote_after_op   = true;                /* Demote window to Streaming post-op */

    BE_W15B_HD size_t clamped_window_bytes() const {
        size_t w = target_l2_bytes;
        if (w < kMinWindowBytes) w = kMinWindowBytes;
        if (w > kMaxWindowBytes) w = kMaxWindowBytes;
        if (w > kGb10MaxPersistingL2Bytes) w = kGb10MaxPersistingL2Bytes;
        return w;
    }
};

struct BeL2SlabSlice {
    uint32_t n_start = 0u;
    uint32_t n_len   = 0u;
};

struct BeL2SlabPlan {
    uint32_t M                      = 0u;
    uint32_t H                      = 0u;
    size_t   effective_window_bytes = 0ULL;
    uint32_t max_slab_n             = 0u;
    uint32_t slab_stride_n          = 0u; /* Multiple of 4 floats (16B aligned rows) */
    uint32_t num_slabs              = 0u;
    size_t   slab_bytes             = 0ULL;
    bool     use_subchunking        = false;
    bool     fits_in_window         = true;

    BE_W15B_HD BeL2SlabSlice slice(uint32_t slab_idx) const {
        BeL2SlabSlice s{};
        if (slab_idx >= num_slabs || max_slab_n == 0u) return s;
        const uint32_t start = slab_idx * max_slab_n;
        const uint32_t rem   = (start < H) ? (H - start) : 0u;
        s.n_start = start;
        s.n_len   = (rem < max_slab_n) ? rem : max_slab_n;
        return s;
    }
};

BE_W15B_HD BeL2SlabPlan be_l2_slab_plan(
    uint32_t M,
    uint32_t H,
    const BeL2SlabDownConfig& cfg = BeL2SlabDownConfig{})
{
    BeL2SlabPlan p{};
    p.M                      = M;
    p.H                      = H;
    p.effective_window_bytes = cfg.clamped_window_bytes();
    if (M == 0u || H == 0u) {
        return p;
    }

    const size_t row_elem_bytes = static_cast<size_t>(M) * sizeof(float);
    const uint32_t h_stride4    = (H + 3u) & ~3u;
    const size_t full_bytes     = static_cast<size_t>(M) * static_cast<size_t>(h_stride4) * sizeof(float);

    if (full_bytes <= p.effective_window_bytes) {
        /* Entire FP32 [M, H] accumulator fits directly inside the persisting L2 window. */
        p.max_slab_n      = H;
        p.slab_stride_n   = h_stride4;
        p.num_slabs       = 1u;
        p.slab_bytes      = full_bytes;
        p.use_subchunking = false;
        p.fits_in_window  = true;
        return p;
    }

    /* Sub-chunk along N (H) so [M, slab_stride_n] fits strictly inside effective_window_bytes. */
    const uint32_t raw_n = static_cast<uint32_t>(p.effective_window_bytes / row_elem_bytes);
    const uint32_t align = (cfg.n_align >= 4u) ? ((cfg.n_align + 3u) & ~3u) : 4u;
    uint32_t sn = (raw_n / align) * align;
    if (sn == 0u) {
        sn = (raw_n & ~3u);
    }
    if (sn == 0u) {
        sn = (raw_n > 0u) ? raw_n : 1u;
    }
    if (sn > H) sn = H;

    p.max_slab_n      = sn;
    p.slab_stride_n   = (sn + 3u) & ~3u;
    p.num_slabs       = (H + sn - 1u) / sn;
    p.slab_bytes      = static_cast<size_t>(M) * static_cast<size_t>(p.slab_stride_n) * sizeof(float);
    p.use_subchunking = (p.num_slabs > 1u);
    p.fits_in_window  = (p.slab_bytes <= p.effective_window_bytes);
    return p;
}

/* Exact host mirror of `k_l2_slab_down_accum_flush` (bit-exact flush + optional in-place zero). */
inline void be_l2_slab_down_flush_host(
    float*   slab,          /* [M, slab_stride_n] */
    float*   out,           /* [M, H] */
    uint32_t M,
    uint32_t H,
    uint32_t n_start,
    uint32_t cur_n,
    uint32_t slab_stride_n,
    bool     zero_slab)
{
    for (uint32_t m = 0u; m < M; ++m) {
        float* src = slab + static_cast<size_t>(m) * slab_stride_n;
        float* dst = out  + static_cast<size_t>(m) * H + n_start;
        if (cur_n > 0u) {
            std::memcpy(dst, src, static_cast<size_t>(cur_n) * sizeof(float));
        }
        if (zero_slab) {
            std::memset(src, 0, static_cast<size_t>(slab_stride_n) * sizeof(float));
        }
    }
}

#if BE_W15B_HAS_CUDA

/* Pin `[d_slab, d_slab + slab_bytes)` into GB10's persisting L2 cache window. */
inline cudaError_t be_l2_slab_enable_persisting(
    cudaStream_t              stream,
    void*                     d_slab,
    size_t                    slab_bytes,
    const BeL2SlabDownConfig& cfg,
    size_t*                   applied_bytes_out = nullptr)
{
    if (applied_bytes_out) *applied_bytes_out = 0ULL;
    if (!cfg.enable_l2_persist || d_slab == nullptr || slab_bytes == 0ULL) {
        return cudaSuccess;
    }

    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;

    int max_persist = 0;
    int max_win     = 0;
    (void)cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    (void)cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev);
    if (max_persist <= 0 || max_win <= 0) {
        return cudaSuccess; /* Advisory on devices without persisting L2 */
    }

    size_t persist_b = cfg.clamped_window_bytes();
    if (slab_bytes < persist_b) persist_b = slab_bytes;
    if (static_cast<size_t>(max_persist) < persist_b) persist_b = static_cast<size_t>(max_persist);

    size_t win_b = slab_bytes;
    if (static_cast<size_t>(max_win) < win_b) win_b = static_cast<size_t>(max_win);

    err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_b);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return cudaSuccess; /* Advisory: never fail model execution */
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = d_slab;
    attr.accessPolicyWindow.num_bytes = win_b;
    attr.accessPolicyWindow.hitRatio  = (cfg.hit_ratio < 0.0f) ? 0.0f : ((cfg.hit_ratio > 1.0f) ? 1.0f : cfg.hit_ratio);
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;

    err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err == cudaSuccess && applied_bytes_out) {
        *applied_bytes_out = persist_b;
    }
    return err;
}

/* Optionally mark `[d_slab, d_slab + slab_bytes)` as Streaming during final flush. */
inline cudaError_t be_l2_slab_set_streaming_window(
    cudaStream_t stream,
    void*        d_slab,
    size_t       slab_bytes)
{
    if (d_slab == nullptr || slab_bytes == 0ULL) return cudaSuccess;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return cudaSuccess;
    int max_win = 0;
    (void)cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev);
    if (max_win <= 0) return cudaSuccess;

    const size_t win_b = (slab_bytes < static_cast<size_t>(max_win))
        ? slab_bytes
        : static_cast<size_t>(max_win);

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = d_slab;
    attr.accessPolicyWindow.num_bytes = win_b;
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyStreaming;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

/* Post-op L2 demotion: clears stream accessPolicyWindow to Streaming (num_bytes = 0) and
 * resets persisting L2 lines so subsequent `gate_up` / attention stays full-speed. */
inline cudaError_t be_l2_slab_demote_streaming(cudaStream_t stream) {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = nullptr;
    attr.accessPolicyWindow.num_bytes = 0u;
    attr.accessPolicyWindow.hitRatio  = 0.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyStreaming;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    const cudaError_t e1 = cudaStreamSetAttribute(
        stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    const cudaError_t e2 = cudaCtxResetPersistingL2Cache();
    return (e1 != cudaSuccess) ? e1 : e2;
}

/* Fused streaming flush + in-place L2 slab zero kernel:
 *   - Copies finished FP32 N-slab `d_slab[M, slab_stride_n]` -> `d_out[M, H]` at columns
 *     `[n_start, n_start + cur_n)` using `st.global.cs.v4.u32` (cache-bypass streaming store).
 *   - Zeroes `d_slab` in-place (keeping lines hot in persisting L2 for the next N-slab)
 *     when `zero_slab != 0`.
 *   - Strict single-exit PDL (`BE_PDL_ENTRY()` -> `__syncthreads(); BE_PDL_TAIL()`),
 *     0 bytes stack frame, 0 register spills, full odd `M`/`H`/`cur_n` support. */
__global__ __launch_bounds__(256, 4) void k_l2_slab_down_accum_flush(
    float*   __restrict__ d_slab,        /* [M, slab_stride_n] */
    float*   __restrict__ d_out,         /* [M, H] */
    uint32_t              M,
    uint32_t              H,
    uint32_t              n_start,
    uint32_t              cur_n,
    uint32_t              slab_stride_n,
    uint32_t              zero_slab)
{
    BE_PDL_ENTRY();
    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (m < M && cur_n > 0u) {
        float* src = d_slab + static_cast<size_t>(m) * slab_stride_n;
        float* dst = d_out  + static_cast<size_t>(m) * H + n_start;

        const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
        const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
        const bool fast_v4 = ((cur_n & 3u) == 0u) &&
                             ((src_addr & 15ULL) == 0ULL) &&
                             ((dst_addr & 15ULL) == 0ULL);

        if (fast_v4) {
            const uint32_t n4 = cur_n >> 2u;
            uint4* src4 = reinterpret_cast<uint4*>(src);
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t i = tid; i < n4; i += blockDim.x) {
                const uint4 v = src4[i];
                be_store_u4_cs(dst4 + i, v);
                if (zero_slab != 0u) {
                    src4[i] = z4;
                }
            }
        } else {
            const uint32_t dst_mis_f    = static_cast<uint32_t>((dst_addr >> 2u) & 3ULL);
            const uint32_t lead         = (dst_mis_f == 0u) ? 0u : (4u - dst_mis_f);
            const uint32_t lead_clamped = (lead < cur_n) ? lead : cur_n;
            const uint32_t rem_lead     = cur_n - lead_clamped;
            const uint32_t mid_v4       = ((dst_addr & 3ULL) == 0ULL) ? (rem_lead >> 2u) : 0u;
            const uint32_t tail_start   = lead_clamped + (mid_v4 << 2u);

            for (uint32_t c = tid; c < lead_clamped; c += blockDim.x) {
                const uint32_t bits = __float_as_uint(src[c]);
                be_store_u32_cs(dst + c, bits);
                if (zero_slab != 0u) src[c] = 0.0f;
            }

            uint4* dst_mid4 = reinterpret_cast<uint4*>(dst + lead_clamped);
            for (uint32_t i = tid; i < mid_v4; i += blockDim.x) {
                const uint32_t c = lead_clamped + (i << 2u);
                uint4 v;
                v.x = __float_as_uint(src[c + 0u]);
                v.y = __float_as_uint(src[c + 1u]);
                v.z = __float_as_uint(src[c + 2u]);
                v.w = __float_as_uint(src[c + 3u]);
                be_store_u4_cs(dst_mid4 + i, v);
                if (zero_slab != 0u) {
                    src[c + 0u] = 0.0f;
                    src[c + 1u] = 0.0f;
                    src[c + 2u] = 0.0f;
                    src[c + 3u] = 0.0f;
                }
            }

            for (uint32_t c = tail_start + tid; c < cur_n; c += blockDim.x) {
                const uint32_t bits = __float_as_uint(src[c]);
                be_store_u32_cs(dst + c, bits);
                if (zero_slab != 0u) src[c] = 0.0f;
            }
        }

        if (zero_slab != 0u && cur_n < slab_stride_n) {
            for (uint32_t c = cur_n + tid; c < slab_stride_n; c += blockDim.x) {
                src[c] = 0.0f;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

inline cudaError_t be_launch_l2_slab_down_accum_flush(
    float*       d_slab,
    float*       d_out,
    uint32_t     M,
    uint32_t     H,
    uint32_t     n_start,
    uint32_t     cur_n,
    uint32_t     slab_stride_n,
    bool         zero_slab,
    cudaStream_t stream     = nullptr,
    bool         enable_pdl = true)
{
    if (M == 0u || cur_n == 0u) return cudaSuccess;
    const dim3 grid(M, 1u, 1u);
    const dim3 block(256u, 1u, 1u);
    const uint32_t zero_flag = zero_slab ? 1u : 0u;
    return bloodengine::cuda_math::be_launch_pdl(
        stream, grid, block, 0u, enable_pdl,
        k_l2_slab_down_accum_flush,
        d_slab, d_out, M, H, n_start, cur_n, slab_stride_n, zero_flag);
}

#endif /* BE_W15B_HAS_CUDA */

/* ============================================================================
 * C. Split Wait/Go Blackwell PDL Reference Micro-Kernel (`k_split_pdl_gemv_demo`)
 * ============================================================================ */

/* Exact warp-order FP32 host simulator matching `k_split_pdl_gemv_demo` and
 * `k_baseline_pdl_gemv_demo` to strict 0-ULP across aligned and odd (M, K). */
inline void be_split_pdl_gemv_host(
    const float* w_static,   /* [M, K] */
    const float* x_dynamic,  /* [K] */
    float*       y_out,      /* [M] */
    uint32_t     M,
    uint32_t     K,
    bool         use_vec4_order = true)
{
    const bool vec4 = use_vec4_order && ((K & 3u) == 0u);
    const uint32_t n4 = K >> 2u;

    for (uint32_t r = 0u; r < M; ++r) {
        const float* w_row = w_static + static_cast<size_t>(r) * K;
        float lane_acc[32];
        for (uint32_t l = 0u; l < 32u; ++l) lane_acc[l] = 0.0f;

        if (vec4) {
            for (uint32_t l = 0u; l < 32u; ++l) {
                float acc = 0.0f;
                for (uint32_t k4 = l; k4 < n4; k4 += 32u) {
                    const uint32_t base = k4 << 2u;
                    acc = be_fmaf_exact(w_row[base + 0u], x_dynamic[base + 0u], acc);
                    acc = be_fmaf_exact(w_row[base + 1u], x_dynamic[base + 1u], acc);
                    acc = be_fmaf_exact(w_row[base + 2u], x_dynamic[base + 2u], acc);
                    acc = be_fmaf_exact(w_row[base + 3u], x_dynamic[base + 3u], acc);
                }
                lane_acc[l] = acc;
            }
        } else {
            for (uint32_t l = 0u; l < 32u; ++l) {
                float acc = 0.0f;
                for (uint32_t k = l; k < K; k += 32u) {
                    acc = be_fmaf_exact(w_row[k], x_dynamic[k], acc);
                }
                lane_acc[l] = acc;
            }
        }

        for (uint32_t off_s = 16u; off_s > 0u; off_s >>= 1u) {
            float tmp[32];
            for (uint32_t l = 0u; l < 32u; ++l) {
                tmp[l] = lane_acc[l] + lane_acc[l ^ off_s];
            }
            for (uint32_t l = 0u; l < 32u; ++l) lane_acc[l] = tmp[l];
        }
        y_out[r] = lane_acc[0];
    }
}

#if BE_W15B_HAS_CUDA

/* Upstream producer demo: writes `d_x_dynamic[k] = d_in[k] * scale`, synchronizes CTA,
 * and immediately fires `BE_PDL_EARLY_GO()` with strictly ZERO global stores afterward. */
__global__ __launch_bounds__(256, 4) void k_split_pdl_upstream_scale_demo(
    const float* __restrict__ d_in,
    float*       __restrict__ d_x_dynamic,
    float                     scale,
    uint32_t                  K)
{
    BE_PDL_ENTRY();
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < K) {
        d_x_dynamic[idx] = __ldg(d_in + idx) * scale;
    }
    __syncthreads();
    BE_PDL_EARLY_GO();
}

/* Downstream Split Wait/Go PDL reference micro-kernel:
 *   1. Issues static constant-pointer weight prefetch (`be_pdl_prefetch_u4_const` /
 *      `be_pdl_prefetch_u32_const`) BEFORE `BE_PDL_PREFETCH_WAIT()`.
 *   2. Calls `BE_PDL_PREFETCH_WAIT()` (`griddepcontrol.wait`) BEFORE first read of
 *      upstream-produced `d_x_dynamic`.
 *   3. Consumes prefetched tile 0 + streams remaining weights (`load_u4_l1_noalloc`),
 *      writes `d_y_out[row]`, synchronizes CTA, and emits `BE_PDL_EARLY_GO()` with
 *      strictly ZERO global stores after `BE_PDL_EARLY_GO()`.
 *   - Strict single-exit, 0 bytes stack frame, 0 spills, 0-ULP parity vs baseline! */
__global__ __launch_bounds__(256, 4) void k_split_pdl_gemv_demo(
    const float* __restrict__ d_w_static,   /* [M, K] static immutable weights */
    const float* __restrict__ d_x_dynamic,  /* [K]    upstream-produced activations */
    float*       __restrict__ d_y_out,      /* [M]    output */
    uint32_t                  M,
    uint32_t                  K)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    const float* w_row = (row < M) ? (d_w_static + static_cast<size_t>(row) * K) : nullptr;
    const bool fast_vec4 = (row < M) &&
                           ((K & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w_row)       & 15ULL) == 0ULL) &&
                           ((reinterpret_cast<uintptr_t>(d_x_dynamic) & 15ULL) == 0ULL);
    const uint32_t n4 = K >> 2u;

    /* Phase 1: Pre-wait static constant-pointer weight prefetch (read-only `.nc`). */
    uint4    pref_w4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pref_ws = 0u;
    if (row < M) {
        if (fast_vec4) {
            if (lane < n4) {
                pref_w4 = be_pdl_prefetch_u4_const(
                    reinterpret_cast<const uint4*>(w_row), lane);
            }
        } else {
            if (lane < K) {
                pref_ws = be_pdl_prefetch_u32_const(
                    reinterpret_cast<const uint32_t*>(w_row), lane);
            }
        }
    }

    /* Phase 2: Split PDL wait barrier — guarantees upstream `d_x_dynamic` visibility. */
    BE_PDL_PREFETCH_WAIT();

    /* Phase 3: Consume prefetched static tile 0 + stream remaining tiles. */
    if (row < M) {
        float acc = 0.0f;
        if (fast_vec4) {
            const uint4*  w4p = reinterpret_cast<const uint4*>(w_row);
            const float4* x4p = reinterpret_cast<const float4*>(d_x_dynamic);
            if (lane < n4) {
                const float4 x0 = __ldg(x4p + lane);
                acc = fmaf(__uint_as_float(pref_w4.x), x0.x, acc);
                acc = fmaf(__uint_as_float(pref_w4.y), x0.y, acc);
                acc = fmaf(__uint_as_float(pref_w4.z), x0.z, acc);
                acc = fmaf(__uint_as_float(pref_w4.w), x0.w, acc);
            }
            for (uint32_t k4 = lane + 32u; k4 < n4; k4 += 32u) {
                const uint4  w4 = bloodengine::cuda_math::load_u4_l1_noalloc(w4p, k4);
                const float4 xv = __ldg(x4p + k4);
                acc = fmaf(__uint_as_float(w4.x), xv.x, acc);
                acc = fmaf(__uint_as_float(w4.y), xv.y, acc);
                acc = fmaf(__uint_as_float(w4.z), xv.z, acc);
                acc = fmaf(__uint_as_float(w4.w), xv.w, acc);
            }
        } else {
            const uint32_t* w1p = reinterpret_cast<const uint32_t*>(w_row);
            if (lane < K) {
                acc = fmaf(__uint_as_float(pref_ws), __ldg(d_x_dynamic + lane), acc);
            }
            for (uint32_t k = lane + 32u; k < K; k += 32u) {
                const uint32_t wu = bloodengine::cuda_math::load_u32_l1_noalloc(w1p, k);
                acc = fmaf(__uint_as_float(wu), __ldg(d_x_dynamic + k), acc);
            }
        }
        acc = be_w15b_warp_reduce_sum(acc);
        if (lane == 0u) {
            d_y_out[row] = acc;
        }
    }

    /* Phase 4: CTA barrier + early launch of dependent grids (zero stores after this!). */
    __syncthreads();
    BE_PDL_EARLY_GO();
}

/* Standard entry-wait PDL baseline GEMV with identical FP32 reduction order (0-ULP ref). */
__global__ __launch_bounds__(256, 4) void k_baseline_pdl_gemv_demo(
    const float* __restrict__ d_w_static,
    const float* __restrict__ d_x_dynamic,
    float*       __restrict__ d_y_out,
    uint32_t                  M,
    uint32_t                  K)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < M) {
        const float* w_row = d_w_static + static_cast<size_t>(row) * K;
        const bool fast_vec4 = ((K & 3u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(w_row)       & 15ULL) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(d_x_dynamic) & 15ULL) == 0ULL);
        float acc = 0.0f;
        if (fast_vec4) {
            const uint32_t n4 = K >> 2u;
            const uint4*  w4p = reinterpret_cast<const uint4*>(w_row);
            const float4* x4p = reinterpret_cast<const float4*>(d_x_dynamic);
            for (uint32_t k4 = lane; k4 < n4; k4 += 32u) {
                const uint4  w4 = bloodengine::cuda_math::load_u4_l1_noalloc(w4p, k4);
                const float4 xv = __ldg(x4p + k4);
                acc = fmaf(__uint_as_float(w4.x), xv.x, acc);
                acc = fmaf(__uint_as_float(w4.y), xv.y, acc);
                acc = fmaf(__uint_as_float(w4.z), xv.z, acc);
                acc = fmaf(__uint_as_float(w4.w), xv.w, acc);
            }
        } else {
            const uint32_t* w1p = reinterpret_cast<const uint32_t*>(w_row);
            for (uint32_t k = lane; k < K; k += 32u) {
                const uint32_t wu = bloodengine::cuda_math::load_u32_l1_noalloc(w1p, k);
                acc = fmaf(__uint_as_float(wu), __ldg(d_x_dynamic + k), acc);
            }
        }
        acc = be_w15b_warp_reduce_sum(acc);
        if (lane == 0u) {
            d_y_out[row] = acc;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

inline cudaError_t be_launch_split_pdl_gemv_demo(
    const float* d_w_static,
    const float* d_x_dynamic,
    float*       d_y_out,
    uint32_t     M,
    uint32_t     K,
    cudaStream_t stream     = nullptr,
    bool         enable_pdl = true)
{
    if (M == 0u) return cudaSuccess;
    const dim3 grid((M + 7u) >> 3u, 1u, 1u);
    const dim3 block(256u, 1u, 1u);
    return bloodengine::cuda_math::be_launch_pdl(
        stream, grid, block, 0u, enable_pdl,
        k_split_pdl_gemv_demo, d_w_static, d_x_dynamic, d_y_out, M, K);
}

inline cudaError_t be_launch_baseline_pdl_gemv_demo(
    const float* d_w_static,
    const float* d_x_dynamic,
    float*       d_y_out,
    uint32_t     M,
    uint32_t     K,
    cudaStream_t stream     = nullptr,
    bool         enable_pdl = true)
{
    if (M == 0u) return cudaSuccess;
    const dim3 grid((M + 7u) >> 3u, 1u, 1u);
    const dim3 block(256u, 1u, 1u);
    return bloodengine::cuda_math::be_launch_pdl(
        stream, grid, block, 0u, enable_pdl,
        k_baseline_pdl_gemv_demo, d_w_static, d_x_dynamic, d_y_out, M, K);
}

#endif /* BE_W15B_HAS_CUDA */

} /* namespace bloodengine::spark::w15b */

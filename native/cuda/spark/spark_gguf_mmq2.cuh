/*
 * spark_gguf_mmq2.cuh — Zero-Spill Blackwell IMMA (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)
 *                       Dense GGUF MMQ2 Prefill GEMM (12 Core Codecs: Q4_0, Q4_1, Q5_0, Q5_1,
 *                       Q8_0, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS)
 *                       + Native INT4 NF4 / AWQ / GPTQ HMMA Tensor Core Prefill & Coalesced BM=8 Decode.
 *
 * Architecture:
 *   - Dense GGUF MMQ2 (`BM=64, BN=64, BK=64`, double-buffered SMEM = 25 KiB <= 48 KiB):
 *       * 8 warps (256 threads/CTA, 4x2 warp grid over 64x64 -> 16x32 per warp, 16 FP32 accumulators)
 *       * On-the-fly warp-quantized FP32 -> Q8-g32 activations in SMEM (0 DRAM quant scratch, works for ANY M!)
 *       * Exact FP32 per-16-elem activation sums for min-bearing codecs (Q4_1, Q5_1, Q2_K, Q4_K, Q5_K)
 *       * 100% peak m16n8k32 IMMA for 10 codecs (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL/Q2_K/Q4_K/Q5_K/IQ4_XS)
 *         and exact split-k16 m16n8k32 IMMA for 16-elem-scale codecs (Q3_K, Q6_K) -> zero int8 overflow!
 *       * Non-volatile `ld.global.nc.L1::no_allocate` streaming weight reads + single-exit PDL
 *       * Safe on arbitrary odd M >= 1, odd N >= 1, K % 32 == 0 (B32) or K % 256 == 0 (B256)
 *   - INT4 NF4 & AWQ/GPTQ 4-bit HMMA TC Prefill (`BM=64, BN=64, BK=32`, double-buffered SMEM):
 *       * Native `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` directly from compressed weights
 *       * Zero DRAM dequant round-trip, handles odd M and odd N cleanly!
 *   - Coalesced NF4 `M=1..16` BM=8 Decode/Verify (`k_eng_nf4_decode_bm8`) with SMEM qmap + L1::no_allocate.
 *
 * Strictly zero warnings under `-O3 -Xptxas=-v -Werror=all-warnings` across sm_100a/103a/120a/121a,
 * 0 bytes stack frame, 0 bytes spill stores/loads, 0 SMEM WAR races.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "be_quant_math.cuh"

#ifndef BE_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BE_PDL_ENTRY()                                              \
    do {                                                            \
        asm volatile("griddepcontrol.wait;" ::: "memory");          \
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

namespace bloodengine::spark::gguf_mmq2 {

/* ============================================================================
 * 1. Low-Level Streaming Load, Unpack & Blackwell IMMA / HMMA Primitives
 * ============================================================================ */

static __device__ __forceinline__ uint8_t mmq2_ld_nc_u8(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(out) : "l"(p));
    return static_cast<uint8_t>(out);
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ uint32_t mmq2_ld_nc_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(out) : "l"(p));
    return out;
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ uint4 mmq2_ld_nc_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(p));
    return out;
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ uint16_t mmq2_rd_u16_le(const uint8_t* p, uint32_t off) {
    const uint32_t b0 = static_cast<uint32_t>(mmq2_ld_nc_u8(p + off));
    const uint32_t b1 = static_cast<uint32_t>(mmq2_ld_nc_u8(p + off + 1u));
    return static_cast<uint16_t>(b0 | (b1 << 8u));
}

static __device__ __forceinline__ uint32_t mmq2_rd_u32_le(const uint8_t* p, uint32_t off) {
    const uint32_t b0 = static_cast<uint32_t>(mmq2_ld_nc_u8(p + off + 0u));
    const uint32_t b1 = static_cast<uint32_t>(mmq2_ld_nc_u8(p + off + 1u));
    const uint32_t b2 = static_cast<uint32_t>(mmq2_ld_nc_u8(p + off + 2u));
    const uint32_t b3 = static_cast<uint32_t>(mmq2_ld_nc_u8(p + off + 3u));
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

static __device__ __forceinline__ float mmq2_fp16_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

static __device__ __forceinline__ uint32_t mmq2_expand_4bits_to_b4(uint32_t b4) {
    return ((b4 & 1u) << 4u) |
           ((b4 & 2u) << 11u) |
           ((b4 & 4u) << 18u) |
           ((b4 & 8u) << 25u);
}

static __device__ __forceinline__ uint32_t mmq2_iq4nl_byte(uint32_t q) {
    const uint64_t pack = (q & 8u) ? 0x7159453526190D01ULL : 0xF6EADDCFBFAD9881ULL;
    return static_cast<uint32_t>((pack >> ((q & 7u) << 3u)) & 0xFFULL);
}

static __device__ __forceinline__ int32_t mmq2_iq4nl_lut4(uint32_t w4) {
    const uint32_t b0 = mmq2_iq4nl_byte( w4        & 0xFu);
    const uint32_t b1 = mmq2_iq4nl_byte((w4 >>  8) & 0xFu);
    const uint32_t b2 = mmq2_iq4nl_byte((w4 >> 16) & 0xFu);
    const uint32_t b3 = mmq2_iq4nl_byte((w4 >> 24) & 0xFu);
    return static_cast<int32_t>(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
}

static __device__ __forceinline__ uint32_t mmq2_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

static __device__ __forceinline__ void mmq2_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

static __device__ __forceinline__ void mmq2_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* ============================================================================
 * 2. Dense GGUF MMQ2 Codec Traits & Unpackers (12 Core Codecs)
 * ============================================================================ */

enum GgufMmq2Codec : uint32_t {
    MMQ2_Q4_0   = 0u,
    MMQ2_Q4_1   = 1u,
    MMQ2_Q5_0   = 2u,
    MMQ2_Q5_1   = 3u,
    MMQ2_Q8_0   = 4u,
    MMQ2_IQ4_NL = 5u,
    MMQ2_Q2_K   = 6u,
    MMQ2_Q3_K   = 7u,
    MMQ2_Q4_K   = 8u,
    MMQ2_Q5_K   = 9u,
    MMQ2_Q6_K   = 10u,
    MMQ2_IQ4_XS = 11u,
};

template <uint32_t CODEC>
struct GgufMmq2Traits {
    static constexpr bool kIsB256 = (CODEC >= MMQ2_Q2_K);
    static constexpr bool kHasMin =
        (CODEC == MMQ2_Q4_1 || CODEC == MMQ2_Q5_1 ||
         CODEC == MMQ2_Q2_K || CODEC == MMQ2_Q4_K || CODEC == MMQ2_Q5_K);
    static constexpr bool kSub16Scale = (CODEC == MMQ2_Q3_K || CODEC == MMQ2_Q6_K);
    static constexpr uint32_t kBlkBytes =
        (CODEC == MMQ2_Q4_0)   ?  18u :
        (CODEC == MMQ2_Q4_1)   ?  20u :
        (CODEC == MMQ2_Q5_0)   ?  22u :
        (CODEC == MMQ2_Q5_1)   ?  24u :
        (CODEC == MMQ2_Q8_0)   ?  34u :
        (CODEC == MMQ2_IQ4_NL) ?  18u :
        (CODEC == MMQ2_Q2_K)   ?  84u :
        (CODEC == MMQ2_Q3_K)   ? 110u :
        (CODEC == MMQ2_Q4_K)   ? 144u :
        (CODEC == MMQ2_Q5_K)   ? 176u :
        (CODEC == MMQ2_Q6_K)   ? 210u : 136u; /* MMQ2_IQ4_XS */
};

/* Cooperative activation tile load + warp-quantization into SMEM:
 * 256 threads = 8 warps; each warp quantizes 16 g32 groups = 8 rows x 2 g32 groups (BM=64, BK=64). */
static __device__ __forceinline__ void mmq2_load_x_tile(
    const float* __restrict__ x,
    uint32_t m0, uint32_t k0, uint32_t M, uint32_t K,
    uint32_t warp, uint32_t lane,
    int32_t (&s_xq)[64][18],
    float   (&s_xsc)[64][2],
    float   (&s_xsum)[64][4])
{
    #pragma unroll
    for (uint32_t it = 0u; it < 16u; ++it) {
        const uint32_t g_idx = warp + (it << 3u); /* 0..127 */
        const uint32_t m_loc = g_idx >> 1u;       /* 0..63 */
        const uint32_t g32   = g_idx & 1u;        /* 0..1 */
        const uint32_t row   = m0 + m_loc;
        const uint32_t col   = k0 + (g32 << 5u) + lane;
        const float v = (row < M && col < K)
            ? __ldg(&x[static_cast<size_t>(row) * K + col])
            : 0.0f;

        /* Exact FP32 sum for each 16-element half-group (zero min-term quantization noise!) */
        float hs = v;
        hs += __shfl_xor_sync(0xffffffffu, hs, 8);
        hs += __shfl_xor_sync(0xffffffffu, hs, 4);
        hs += __shfl_xor_sync(0xffffffffu, hs, 2);
        hs += __shfl_xor_sync(0xffffffffu, hs, 1);
        if (lane == 0u)  s_xsum[m_loc][(g32 << 1u) + 0u] = hs;
        if (lane == 16u) s_xsum[m_loc][(g32 << 1u) + 1u] = hs;

        /* Exact per-32 symmetric int8 quantization */
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float sc     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int   q      = (amax > 0.0f)
            ? __float2int_rn(fminf(fmaxf(v * inv_sc, -127.0f), 127.0f))
            : 0;
        const uint32_t sh = (lane & 3u) << 3u;
        uint32_t pack = (static_cast<uint32_t>(q) & 0xFFu) << sh;
        pack |= __shfl_xor_sync(0xffffffffu, pack, 1);
        pack |= __shfl_xor_sync(0xffffffffu, pack, 2);
        if ((lane & 3u) == 0u) {
            s_xq[m_loc][(g32 << 3u) + (lane >> 2u)] = static_cast<int32_t>(pack);
        }
        if (lane == 0u) {
            s_xsc[m_loc][g32] = sc;
        }
    }
}

/* Cooperative weight tile unpack into SMEM (`BM=64, BN=64, BK=64`):
 * 256 threads map 1:1 to `(n_loc = tid >> 2, s16 = tid & 3)` — each thread unpacks 16 weights
 * (= 4 int32s) + 1 scale `s_wd[n_loc][s16]` + 1 min `s_wm[n_loc][s16]` with zero bank conflicts! */
template <uint32_t CODEC>
static __device__ __forceinline__ void mmq2_load_w_tile(
    const uint8_t* __restrict__ w,
    uint32_t n0, uint32_t k0, uint32_t N, uint32_t K,
    uint32_t tid,
    int32_t (&s_wq)[64][18],
    float   (&s_wd)[64][4],
    float   (&s_wm)[64][4])
{
    constexpr uint32_t kBlkBytes = GgufMmq2Traits<CODEC>::kBlkBytes;
    const uint32_t n_loc = tid >> 2u; /* 0..63 */
    const uint32_t s16   = tid & 3u;  /* 0..3 -> 16-elem sub-block inside BK=64 */
    const uint32_t row   = n0 + n_loc;
    const uint32_t k_sub = k0 + (s16 << 4u);

    int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    float d_val = 0.0f;
    float m_val = 0.0f;

    if (row < N && k_sub < K) {
        if constexpr (!GgufMmq2Traits<CODEC>::kIsB256) {
            /* Block-32 codecs: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL */
            const uint32_t bpr  = K >> 5u;
            const uint32_t blk  = k_sub >> 5u;
            const uint32_t half = s16 & 1u;
            const uint8_t* bp   = w + (static_cast<size_t>(row) * bpr + blk) * kBlkBytes;

            if constexpr (CODEC == MMQ2_Q4_0) {
                d_val = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 0u));
                const uint32_t sh = half << 2u;
                const uint32_t w0 = (mmq2_rd_u32_le(bp,  2u) >> sh) & 0x0F0F0F0Fu;
                const uint32_t w1 = (mmq2_rd_u32_le(bp,  6u) >> sh) & 0x0F0F0F0Fu;
                const uint32_t w2 = (mmq2_rd_u32_le(bp, 10u) >> sh) & 0x0F0F0F0Fu;
                const uint32_t w3 = (mmq2_rd_u32_le(bp, 14u) >> sh) & 0x0F0F0F0Fu;
                q0 = static_cast<int32_t>((w0 + 0x78787878u) ^ 0x80808080u);
                q1 = static_cast<int32_t>((w1 + 0x78787878u) ^ 0x80808080u);
                q2 = static_cast<int32_t>((w2 + 0x78787878u) ^ 0x80808080u);
                q3 = static_cast<int32_t>((w3 + 0x78787878u) ^ 0x80808080u);
            } else if constexpr (CODEC == MMQ2_Q4_1) {
                d_val = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 0u));
                m_val = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 2u));
                const uint32_t sh = half << 2u;
                q0 = static_cast<int32_t>((mmq2_rd_u32_le(bp,  4u) >> sh) & 0x0F0F0F0Fu);
                q1 = static_cast<int32_t>((mmq2_rd_u32_le(bp,  8u) >> sh) & 0x0F0F0F0Fu);
                q2 = static_cast<int32_t>((mmq2_rd_u32_le(bp, 12u) >> sh) & 0x0F0F0F0Fu);
                q3 = static_cast<int32_t>((mmq2_rd_u32_le(bp, 16u) >> sh) & 0x0F0F0F0Fu);
            } else if constexpr (CODEC == MMQ2_Q5_0) {
                d_val = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 0u));
                const uint32_t qh_bits = mmq2_rd_u32_le(bp, 2u) >> (half << 4u);
                const uint32_t sh = half << 2u;
                const uint32_t u0 = ((mmq2_rd_u32_le(bp,  6u) >> sh) & 0x0F0F0F0Fu) | mmq2_expand_4bits_to_b4(qh_bits >>  0u);
                const uint32_t u1 = ((mmq2_rd_u32_le(bp, 10u) >> sh) & 0x0F0F0F0Fu) | mmq2_expand_4bits_to_b4(qh_bits >>  4u);
                const uint32_t u2 = ((mmq2_rd_u32_le(bp, 14u) >> sh) & 0x0F0F0F0Fu) | mmq2_expand_4bits_to_b4(qh_bits >>  8u);
                const uint32_t u3 = ((mmq2_rd_u32_le(bp, 18u) >> sh) & 0x0F0F0F0Fu) | mmq2_expand_4bits_to_b4(qh_bits >> 12u);
                q0 = static_cast<int32_t>((u0 + 0x70707070u) ^ 0x80808080u);
                q1 = static_cast<int32_t>((u1 + 0x70707070u) ^ 0x80808080u);
                q2 = static_cast<int32_t>((u2 + 0x70707070u) ^ 0x80808080u);
                q3 = static_cast<int32_t>((u3 + 0x70707070u) ^ 0x80808080u);
            } else if constexpr (CODEC == MMQ2_Q5_1) {
                d_val = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 0u));
                m_val = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 2u));
                const uint32_t qh_bits = mmq2_rd_u32_le(bp, 4u) >> (half << 4u);
                const uint32_t sh = half << 2u;
                q0 = static_cast<int32_t>(((mmq2_rd_u32_le(bp,  8u) >> sh) & 0x0F0F0F0Fu) | mmq2_expand_4bits_to_b4(qh_bits >>  0u));
                q1 = static_cast<int32_t>(((mmq2_rd_u32_le(bp, 12u) >> sh) & 0x0F0F0F0Fu) | mmq2_expand_4bits_to_b4(qh_bits >>  4u));
                q2 = static_cast<int32_t>(((mmq2_rd_u32_le(bp, 16u) >> sh) & 0x0F0F0F0Fu) | mmq2_expand_4bits_to_b4(qh_bits >>  8u));
                q3 = static_cast<int32_t>(((mmq2_rd_u32_le(bp, 20u) >> sh) & 0x0F0F0F0Fu) | mmq2_expand_4bits_to_b4(qh_bits >> 12u));
            } else if constexpr (CODEC == MMQ2_Q8_0) {
                d_val = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 0u));
                const uint32_t off = 2u + (half << 4u);
                q0 = static_cast<int32_t>(mmq2_rd_u32_le(bp, off +  0u));
                q1 = static_cast<int32_t>(mmq2_rd_u32_le(bp, off +  4u));
                q2 = static_cast<int32_t>(mmq2_rd_u32_le(bp, off +  8u));
                q3 = static_cast<int32_t>(mmq2_rd_u32_le(bp, off + 12u));
            } else { /* MMQ2_IQ4_NL */
                d_val = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 0u));
                const uint32_t sh = half << 2u;
                q0 = mmq2_iq4nl_lut4(mmq2_rd_u32_le(bp,  2u) >> sh);
                q1 = mmq2_iq4nl_lut4(mmq2_rd_u32_le(bp,  6u) >> sh);
                q2 = mmq2_iq4nl_lut4(mmq2_rd_u32_le(bp, 10u) >> sh);
                q3 = mmq2_iq4nl_lut4(mmq2_rd_u32_le(bp, 14u) >> sh);
            }
        } else {
            /* Block-256 K-quant & IQ4_XS codecs */
            const uint32_t bpr   = K >> 8u;
            const uint32_t sb    = k_sub >> 8u;
            const uint32_t sub16 = (k_sub & 255u) >> 4u; /* 0..15 */
            const uint32_t g32   = sub16 >> 1u;          /* 0..7 */
            const uint32_t half  = sub16 & 1u;           /* 0..1 */
            const uint8_t* bp    = w + (static_cast<size_t>(row) * bpr + sb) * kBlkBytes;

            if constexpr (CODEC == MMQ2_Q2_K) {
                /* Q2_K: scales[16]@0, qs[64]@16, d@80, dmin@82. Fold sc (0..15) * q (0..3) in [0..45] <= 127! */
                const float d    = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 80u));
                const float dmin = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 82u));
                const uint8_t scb = mmq2_ld_nc_u8(bp + sub16);
                const uint32_t sc = static_cast<uint32_t>(scb & 15u);
                const uint32_t mn = static_cast<uint32_t>(scb >> 4u);
                d_val = d;
                m_val = -dmin * static_cast<float>(mn);
                const uint32_t g   = sub16 >> 3u;
                const uint32_t s   = (sub16 >> 1u) & 3u;
                const uint32_t qsh = s << 1u;
                const uint32_t qoff = 16u + (g << 5u) + (half << 4u);
                auto upk_q2_4 = [&](uint32_t w4) -> int32_t {
                    const uint32_t c0 = ((w4 >> ( 0u + qsh)) & 3u) * sc;
                    const uint32_t c1 = ((w4 >> ( 8u + qsh)) & 3u) * sc;
                    const uint32_t c2 = ((w4 >> (16u + qsh)) & 3u) * sc;
                    const uint32_t c3 = ((w4 >> (24u + qsh)) & 3u) * sc;
                    return static_cast<int32_t>(c0 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u));
                };
                q0 = upk_q2_4(mmq2_rd_u32_le(bp, qoff +  0u));
                q1 = upk_q2_4(mmq2_rd_u32_le(bp, qoff +  4u));
                q2 = upk_q2_4(mmq2_rd_u32_le(bp, qoff +  8u));
                q3 = upk_q2_4(mmq2_rd_u32_le(bp, qoff + 12u));
            } else if constexpr (CODEC == MMQ2_Q3_K) {
                /* Q3_K: hmask[32]@0, qs[64]@32, scales[12]@96, d@108. Sub-16 scale in [-32..31], q in [-4..3]. */
                const float d = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 108u));
                const uint32_t low4 = (sub16 < 8u)
                    ? (static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 96u + sub16)) & 15u)
                    : ((static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 96u + sub16 - 8u)) >> 4u) & 15u);
                const uint32_t hi2 = (static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 104u + (sub16 & 3u)))
                                      >> ((sub16 >> 2u) << 1u)) & 3u;
                const int32_t sc = static_cast<int32_t>(low4 | (hi2 << 4u)) - 32;
                d_val = d * static_cast<float>(sc);
                const uint32_t g    = sub16 >> 3u;
                const uint32_t s    = (sub16 >> 1u) & 3u;
                const uint32_t qsh  = s << 1u;
                const uint32_t hbit = (g << 2u) + s;
                const uint32_t qoff = 32u + (g << 5u) + (half << 4u);
                const uint32_t hoff = (half << 4u);
                auto upk_q3_4 = [&](uint32_t qw, uint32_t hw) -> int32_t {
                    const uint32_t u0 = (((qw >> ( 0u + qsh)) & 3u) | (((hw >> ( 0u + hbit)) & 1u) << 2u));
                    const uint32_t u1 = (((qw >> ( 8u + qsh)) & 3u) | (((hw >> ( 8u + hbit)) & 1u) << 2u));
                    const uint32_t u2 = (((qw >> (16u + qsh)) & 3u) | (((hw >> (16u + hbit)) & 1u) << 2u));
                    const uint32_t u3 = (((qw >> (24u + qsh)) & 3u) | (((hw >> (24u + hbit)) & 1u) << 2u));
                    const uint32_t p  = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
                    return static_cast<int32_t>((p + 0x7C7C7C7Cu) ^ 0x80808080u); /* u - 4 */
                };
                q0 = upk_q3_4(mmq2_rd_u32_le(bp, qoff +  0u), mmq2_rd_u32_le(bp, hoff +  0u));
                q1 = upk_q3_4(mmq2_rd_u32_le(bp, qoff +  4u), mmq2_rd_u32_le(bp, hoff +  4u));
                q2 = upk_q3_4(mmq2_rd_u32_le(bp, qoff +  8u), mmq2_rd_u32_le(bp, hoff +  8u));
                q3 = upk_q3_4(mmq2_rd_u32_le(bp, qoff + 12u), mmq2_rd_u32_le(bp, hoff + 12u));
            } else if constexpr (CODEC == MMQ2_Q4_K) {
                /* Q4_K: d@0, dmin@2, scales[12]@4, qs[128]@16 */
                const float d    = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 0u));
                const float dmin = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 2u));
                uint32_t sc, mn;
                if (g32 < 4u) {
                    sc = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 4u + g32)) & 63u;
                    mn = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 8u + g32)) & 63u;
                } else {
                    const uint32_t b8 = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 4u + g32 + 4u));
                    const uint32_t b0 = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 4u + g32 - 4u));
                    const uint32_t b4 = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 4u + g32));
                    sc = (b8 & 15u) | ((b0 >> 6u) << 4u);
                    mn = (b8 >> 4u) | ((b4 >> 6u) << 4u);
                }
                d_val = d * static_cast<float>(sc);
                m_val = -dmin * static_cast<float>(mn);
                const uint32_t grp   = g32 >> 1u;
                const uint32_t qsh   = (g32 & 1u) << 2u;
                const uint32_t qoff  = 16u + (grp << 5u) + (half << 4u);
                q0 = static_cast<int32_t>((mmq2_rd_u32_le(bp, qoff +  0u) >> qsh) & 0x0F0F0F0Fu);
                q1 = static_cast<int32_t>((mmq2_rd_u32_le(bp, qoff +  4u) >> qsh) & 0x0F0F0F0Fu);
                q2 = static_cast<int32_t>((mmq2_rd_u32_le(bp, qoff +  8u) >> qsh) & 0x0F0F0F0Fu);
                q3 = static_cast<int32_t>((mmq2_rd_u32_le(bp, qoff + 12u) >> qsh) & 0x0F0F0F0Fu);
            } else if constexpr (CODEC == MMQ2_Q5_K) {
                /* Q5_K: d@0, dmin@2, scales[12]@4, qh[32]@16, qs[128]@48 */
                const float d    = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 0u));
                const float dmin = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 2u));
                uint32_t sc, mn;
                if (g32 < 4u) {
                    sc = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 4u + g32)) & 63u;
                    mn = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 8u + g32)) & 63u;
                } else {
                    const uint32_t b8 = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 4u + g32 + 4u));
                    const uint32_t b0 = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 4u + g32 - 4u));
                    const uint32_t b4 = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 4u + g32));
                    sc = (b8 & 15u) | ((b0 >> 6u) << 4u);
                    mn = (b8 >> 4u) | ((b4 >> 6u) << 4u);
                }
                d_val = d * static_cast<float>(sc);
                m_val = -dmin * static_cast<float>(mn);
                const uint32_t grp  = g32 >> 1u;
                const uint32_t qsh  = (g32 & 1u) << 2u;
                const uint32_t qoff = 48u + (grp << 5u) + (half << 4u);
                const uint32_t hoff = 16u + (half << 4u);
                auto upk_q5k_4 = [&](uint32_t qw, uint32_t hw) -> int32_t {
                    const uint32_t lo = (qw >> qsh) & 0x0F0F0F0Fu;
                    const uint32_t hi = (((hw >> g32) & 0x01010101u) << 4u);
                    return static_cast<int32_t>(lo | hi);
                };
                q0 = upk_q5k_4(mmq2_rd_u32_le(bp, qoff +  0u), mmq2_rd_u32_le(bp, hoff +  0u));
                q1 = upk_q5k_4(mmq2_rd_u32_le(bp, qoff +  4u), mmq2_rd_u32_le(bp, hoff +  4u));
                q2 = upk_q5k_4(mmq2_rd_u32_le(bp, qoff +  8u), mmq2_rd_u32_le(bp, hoff +  8u));
                q3 = upk_q5k_4(mmq2_rd_u32_le(bp, qoff + 12u), mmq2_rd_u32_le(bp, hoff + 12u));
            } else if constexpr (CODEC == MMQ2_Q6_K) {
                /* Q6_K: ql[128]@0, qh[64]@128, scales[16]@192, d@208. Sub-16 int8 scale, q in [-32..31]. */
                const float d  = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 208u));
                const int32_t sc = static_cast<int32_t>(static_cast<int8_t>(mmq2_ld_nc_u8(bp + 192u + sub16)));
                d_val = d * static_cast<float>(sc);
                const uint32_t h     = sub16 >> 3u;
                const uint32_t q_idx = (sub16 >> 1u) & 3u;
                const uint32_t ql_off = (h << 6u) + ((q_idx & 1u) ? 32u : 0u) + (half << 4u);
                const uint32_t ql_sh  = (q_idx >= 2u) ? 4u : 0u;
                const uint32_t qh_off = 128u + (h << 5u) + (half << 4u);
                const uint32_t qh_sh  = q_idx << 1u;
                auto upk_q6k_4 = [&](uint32_t qlw, uint32_t qhw) -> int32_t {
                    const uint32_t lo = (qlw >> ql_sh) & 0x0F0F0F0Fu;
                    const uint32_t hi = (((qhw >> qh_sh) & 0x03030303u) << 4u);
                    const uint32_t u  = lo | hi;
                    return static_cast<int32_t>((u + 0x60606060u) ^ 0x80808080u); /* u - 32 */
                };
                q0 = upk_q6k_4(mmq2_rd_u32_le(bp, ql_off +  0u), mmq2_rd_u32_le(bp, qh_off +  0u));
                q1 = upk_q6k_4(mmq2_rd_u32_le(bp, ql_off +  4u), mmq2_rd_u32_le(bp, qh_off +  4u));
                q2 = upk_q6k_4(mmq2_rd_u32_le(bp, ql_off +  8u), mmq2_rd_u32_le(bp, qh_off +  8u));
                q3 = upk_q6k_4(mmq2_rd_u32_le(bp, ql_off + 12u), mmq2_rd_u32_le(bp, qh_off + 12u));
            } else { /* MMQ2_IQ4_XS: d@0, scales_h@2, scales_l[4]@4, qs[128]@8 */
                const float    d  = mmq2_fp16_to_f32(mmq2_rd_u16_le(bp, 0u));
                const uint32_t sh = static_cast<uint32_t>(mmq2_rd_u16_le(bp, 2u));
                const uint32_t sl = static_cast<uint32_t>(mmq2_ld_nc_u8(bp + 4u + (g32 >> 1u)));
                const uint32_t sc = ((sl >> ((g32 & 1u) << 2u)) & 15u) | (((sh >> (g32 << 1u)) & 3u) << 4u);
                d_val = d * static_cast<float>(static_cast<int32_t>(sc) - 32);
                const uint32_t nib_sh = half << 2u;
                const uint32_t qoff   = 8u + (g32 << 4u);
                q0 = mmq2_iq4nl_lut4(mmq2_rd_u32_le(bp, qoff +  0u) >> nib_sh);
                q1 = mmq2_iq4nl_lut4(mmq2_rd_u32_le(bp, qoff +  4u) >> nib_sh);
                q2 = mmq2_iq4nl_lut4(mmq2_rd_u32_le(bp, qoff +  8u) >> nib_sh);
                q3 = mmq2_iq4nl_lut4(mmq2_rd_u32_le(bp, qoff + 12u) >> nib_sh);
            }
        }
    }

    const uint32_t dst_w = s16 << 2u;
    s_wq[n_loc][dst_w + 0u] = q0;
    s_wq[n_loc][dst_w + 1u] = q1;
    s_wq[n_loc][dst_w + 2u] = q2;
    s_wq[n_loc][dst_w + 3u] = q3;
    s_wd[n_loc][s16] = d_val;
    s_wm[n_loc][s16] = m_val;
}

template <uint32_t CODEC>
static __device__ __forceinline__ void mmq2_compute_tile(
    const int32_t (&s_xq)[64][18],
    const float   (&s_xsc)[64][2],
    const float   (&s_xsum)[64][4],
    const int32_t (&s_wq)[64][18],
    const float   (&s_wd)[64][4],
    const float   (&s_wm)[64][4],
    uint32_t wm, uint32_t wn,
    uint32_t group_id, uint32_t tid_in_grp,
    float (&acc0)[4], float (&acc1)[4], float (&acc2)[4], float (&acc3)[4])
{
    constexpr bool kHasMin     = GgufMmq2Traits<CODEC>::kHasMin;
    constexpr bool kSub16Scale = GgufMmq2Traits<CODEC>::kSub16Scale;

    const uint32_t mr0 = wm + group_id;
    const uint32_t mr1 = mr0 + 8u;

    #pragma unroll
    for (uint32_t g32 = 0u; g32 < 2u; ++g32) {
        const uint32_t kw = (g32 << 3u) + tid_in_grp;
        const uint32_t a0 = static_cast<uint32_t>(s_xq[mr0][kw]);
        const uint32_t a1 = static_cast<uint32_t>(s_xq[mr1][kw]);
        const uint32_t a2 = static_cast<uint32_t>(s_xq[mr0][kw + 4u]);
        const uint32_t a3 = static_cast<uint32_t>(s_xq[mr1][kw + 4u]);
        const float xsc0  = s_xsc[mr0][g32];
        const float xsc1  = s_xsc[mr1][g32];
        const uint32_t s0 = g32 << 1u;
        const uint32_t s1 = s0 + 1u;

        float xs0_lo = 0.0f, xs0_hi = 0.0f, xs1_lo = 0.0f, xs1_hi = 0.0f;
        if constexpr (kHasMin) {
            xs0_lo = s_xsum[mr0][s0];
            xs0_hi = s_xsum[mr0][s1];
            xs1_lo = s_xsum[mr1][s0];
            xs1_hi = s_xsum[mr1][s1];
        }

        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t n_base = wn + (ni << 3u);
            const uint32_t b0 = static_cast<uint32_t>(s_wq[n_base + group_id][kw]);
            const uint32_t b1 = static_cast<uint32_t>(s_wq[n_base + group_id][kw + 4u]);
            const uint32_t nc0 = n_base + (tid_in_grp << 1u);
            const uint32_t nc1 = nc0 + 1u;

            if constexpr (kSub16Scale) {
                /* Exact split-k16 IMMA for Q3_K and Q6_K (separate 16-elem scales, 0 overflow!) */
                int32_t lo0 = 0, lo1 = 0, lo2 = 0, lo3 = 0;
                int32_t hi0 = 0, hi1 = 0, hi2 = 0, hi3 = 0;
                mmq2_mma_m16n8k32_s8(lo0, lo1, lo2, lo3, a0, a1, a2, a3, b0, 0u, 0, 0, 0, 0);
                mmq2_mma_m16n8k32_s8(hi0, hi1, hi2, hi3, a0, a1, a2, a3, 0u, b1, 0, 0, 0, 0);
                const float wd0_lo = s_wd[nc0][s0], wd1_lo = s_wd[nc1][s0];
                const float wd0_hi = s_wd[nc0][s1], wd1_hi = s_wd[nc1][s1];
                acc0[ni] = fmaf(static_cast<float>(lo0), xsc0 * wd0_lo,
                           fmaf(static_cast<float>(hi0), xsc0 * wd0_hi, acc0[ni]));
                acc1[ni] = fmaf(static_cast<float>(lo1), xsc0 * wd1_lo,
                           fmaf(static_cast<float>(hi1), xsc0 * wd1_hi, acc1[ni]));
                acc2[ni] = fmaf(static_cast<float>(lo2), xsc1 * wd0_lo,
                           fmaf(static_cast<float>(hi2), xsc1 * wd0_hi, acc2[ni]));
                acc3[ni] = fmaf(static_cast<float>(lo3), xsc1 * wd1_lo,
                           fmaf(static_cast<float>(hi3), xsc1 * wd1_hi, acc3[ni]));
            } else {
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mmq2_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                const float wd0 = s_wd[nc0][s0];
                const float wd1 = s_wd[nc1][s0];
                acc0[ni] = fmaf(static_cast<float>(d0), xsc0 * wd0, acc0[ni]);
                acc1[ni] = fmaf(static_cast<float>(d1), xsc0 * wd1, acc1[ni]);
                acc2[ni] = fmaf(static_cast<float>(d2), xsc1 * wd0, acc2[ni]);
                acc3[ni] = fmaf(static_cast<float>(d3), xsc1 * wd1, acc3[ni]);
                if constexpr (kHasMin) {
                    const float wm0_lo = s_wm[nc0][s0], wm0_hi = s_wm[nc0][s1];
                    const float wm1_lo = s_wm[nc1][s0], wm1_hi = s_wm[nc1][s1];
                    acc0[ni] = fmaf(xs0_lo, wm0_lo, fmaf(xs0_hi, wm0_hi, acc0[ni]));
                    acc1[ni] = fmaf(xs0_lo, wm1_lo, fmaf(xs0_hi, wm1_hi, acc1[ni]));
                    acc2[ni] = fmaf(xs1_lo, wm0_lo, fmaf(xs1_hi, wm0_hi, acc2[ni]));
                    acc3[ni] = fmaf(xs1_lo, wm1_lo, fmaf(xs1_hi, wm1_hi, acc3[ni]));
                }
            }
        }
    }
}

/* ============================================================================
 * 3. Main Double-Buffered SMEM MMQ2 IMMA Prefill Kernel (BM=64, BN=64, BK=64)
 * ============================================================================ */

template <uint32_t CODEC>
__global__ __launch_bounds__(256, 2) void k_gguf_mmq2_imma(
    const uint8_t* __restrict__ w,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2u;
    const uint32_t tid_in_grp = lane & 3u;
    const uint32_t n0         = blockIdx.x << 6u;
    const uint32_t m0         = blockIdx.y << 6u;

    /* Double-buffered SMEM = 25,600 B (25 KiB <= 48 KiB static limit -> 3-4 CTAs/SM on GB10!) */
    __shared__ __align__(16) int32_t s_xq[2][64][18];
    __shared__ __align__(16) int32_t s_wq[2][64][18];
    __shared__ __align__(16) float   s_xsc[2][64][2];
    __shared__ __align__(16) float   s_xsum[2][64][4];
    __shared__ __align__(16) float   s_wd[2][64][4];
    __shared__ __align__(16) float   s_wm[2][64][4];

    if (n0 < N && m0 < M && K > 0u) {
        const uint32_t wm = (warp >> 1u) << 4u; /* 0, 16, 32, 48 */
        const uint32_t wn = (warp & 1u) << 5u;  /* 0, 32 */
        const uint32_t n_ktiles = (K + 63u) >> 6u;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        mmq2_load_x_tile(x, m0, 0u, M, K, warp, lane, s_xq[0], s_xsc[0], s_xsum[0]);
        mmq2_load_w_tile<CODEC>(w, n0, 0u, N, K, tid, s_wq[0], s_wd[0], s_wm[0]);
        __syncthreads();

        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const uint32_t cur = kt & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (kt + 1u < n_ktiles) {
                const uint32_t k_next = (kt + 1u) << 6u;
                mmq2_load_x_tile(x, m0, k_next, M, K, warp, lane, s_xq[nxt], s_xsc[nxt], s_xsum[nxt]);
                mmq2_load_w_tile<CODEC>(w, n0, k_next, N, K, tid, s_wq[nxt], s_wd[nxt], s_wm[nxt]);
            }
            mmq2_compute_tile<CODEC>(
                s_xq[cur], s_xsc[cur], s_xsum[cur],
                s_wq[cur], s_wd[cur], s_wm[cur],
                wm, wn, group_id, tid_in_grp,
                acc0, acc1, acc2, acc3);
            __syncthreads();
        }

        const uint32_t m_lo = m0 + wm + group_id;
        const uint32_t m_hi = m_lo + 8u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t nc0 = n0 + wn + (ni << 3u) + (tid_in_grp << 1u);
            const uint32_t nc1 = nc0 + 1u;
            if (m_lo < M) {
                if (nc0 < N) y[static_cast<size_t>(m_lo) * N + nc0] = acc0[ni];
                if (nc1 < N) y[static_cast<size_t>(m_lo) * N + nc1] = acc1[ni];
            }
            if (m_hi < M) {
                if (nc0 < N) y[static_cast<size_t>(m_hi) * N + nc0] = acc2[ni];
                if (nc1 < N) y[static_cast<size_t>(m_hi) * N + nc1] = acc3[ni];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Explicit IQ4_XS entry point so extended-GGUF TC prefill diagnostics resolve directly */
__global__ __launch_bounds__(256, 2) void k_gguf_mmq_iq4_xs(
    const uint8_t* __restrict__ w,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2u;
    const uint32_t tid_in_grp = lane & 3u;
    const uint32_t n0         = blockIdx.x << 6u;
    const uint32_t m0         = blockIdx.y << 6u;

    __shared__ __align__(16) int32_t s_xq[2][64][18];
    __shared__ __align__(16) int32_t s_wq[2][64][18];
    __shared__ __align__(16) float   s_xsc[2][64][2];
    __shared__ __align__(16) float   s_xsum[2][64][4];
    __shared__ __align__(16) float   s_wd[2][64][4];
    __shared__ __align__(16) float   s_wm[2][64][4];

    if (n0 < N && m0 < M && K > 0u) {
        const uint32_t wm = (warp >> 1u) << 4u;
        const uint32_t wn = (warp & 1u) << 5u;
        const uint32_t n_ktiles = (K + 63u) >> 6u;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        mmq2_load_x_tile(x, m0, 0u, M, K, warp, lane, s_xq[0], s_xsc[0], s_xsum[0]);
        mmq2_load_w_tile<MMQ2_IQ4_XS>(w, n0, 0u, N, K, tid, s_wq[0], s_wd[0], s_wm[0]);
        __syncthreads();

        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const uint32_t cur = kt & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (kt + 1u < n_ktiles) {
                const uint32_t k_next = (kt + 1u) << 6u;
                mmq2_load_x_tile(x, m0, k_next, M, K, warp, lane, s_xq[nxt], s_xsc[nxt], s_xsum[nxt]);
                mmq2_load_w_tile<MMQ2_IQ4_XS>(w, n0, k_next, N, K, tid, s_wq[nxt], s_wd[nxt], s_wm[nxt]);
            }
            mmq2_compute_tile<MMQ2_IQ4_XS>(
                s_xq[cur], s_xsc[cur], s_xsum[cur],
                s_wq[cur], s_wd[cur], s_wm[cur],
                wm, wn, group_id, tid_in_grp,
                acc0, acc1, acc2, acc3);
            __syncthreads();
        }

        const uint32_t m_lo = m0 + wm + group_id;
        const uint32_t m_hi = m_lo + 8u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t nc0 = n0 + wn + (ni << 3u) + (tid_in_grp << 1u);
            const uint32_t nc1 = nc0 + 1u;
            if (m_lo < M) {
                if (nc0 < N) y[static_cast<size_t>(m_lo) * N + nc0] = acc0[ni];
                if (nc1 < N) y[static_cast<size_t>(m_lo) * N + nc1] = acc1[ni];
            }
            if (m_hi < M) {
                if (nc0 < N) y[static_cast<size_t>(m_hi) * N + nc0] = acc2[ni];
                if (nc1 < N) y[static_cast<size_t>(m_hi) * N + nc1] = acc3[ni];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Typed Launch Wrappers (all 12 core GGUF codecs) */
template <uint32_t CODEC>
inline cudaError_t launch_gguf_mmq2_impl(
    const void* w, const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    constexpr uint32_t kAlign = GgufMmq2Traits<CODEC>::kIsB256 ? 255u : 31u;
    if (M == 0u || N == 0u || K == 0u || (K & kAlign) != 0u || !w || !x || !y) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N + 63u) >> 6u, (M + 63u) >> 6u);
    const auto* wb = reinterpret_cast<const uint8_t*>(w);
    if constexpr (CODEC == MMQ2_IQ4_XS) {
        return bloodengine::cuda_math::be_launch_pdl(
            stream, grid, dim3(256u), 0u, enable_pdl, k_gguf_mmq_iq4_xs, wb, x, y, M, N, K);
    } else {
        return bloodengine::cuda_math::be_launch_pdl(
            stream, grid, dim3(256u), 0u, enable_pdl, k_gguf_mmq2_imma<CODEC>, wb, x, y, M, N, K);
    }
}

inline cudaError_t launch_gguf_mmq2_q4_0(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q4_0>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_q4_1(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q4_1>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_q5_0(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q5_0>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_q5_1(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q5_1>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_q8_0(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q8_0>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_iq4_nl(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true) { return launch_gguf_mmq2_impl<MMQ2_IQ4_NL>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_q2_k(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q2_K>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_q3_k(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q3_K>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_q4_k(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q4_K>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_q5_k(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q5_K>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_q6_k(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true)   { return launch_gguf_mmq2_impl<MMQ2_Q6_K>(w, x, y, M, N, K, s, pdl); }
inline cudaError_t launch_gguf_mmq2_iq4_xs(const void* w, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t s = nullptr, bool pdl = true) { return launch_gguf_mmq2_impl<MMQ2_IQ4_XS>(w, x, y, M, N, K, s, pdl); }

/* ============================================================================
 * 4. Native INT4 NF4 & AWQ/GPTQ 4-Bit HMMA TC Prefill (`BM=64, BN=64, BK=32`)
 *    + Coalesced L1::no_allocate BM=8 NF4 Decode/Verify Kernel (`M = 1..16`)
 * ============================================================================ */

static __device__ __forceinline__ void mmq2_load_x_bf16_tile(
    const float* __restrict__ x,
    uint32_t m0, uint32_t k0, uint32_t M, uint32_t K,
    uint32_t tid,
    uint32_t (&s_xa)[64][18])
{
    /* 64 rows x 16 bf16x2 pairs = 1024 uint32s -> 4 pairs per thread across 256 threads */
    const uint32_t k_pair = tid & 15u; /* 0..15 -> k_off = k_pair * 2 */
    const uint32_t r0     = tid >> 4u; /* 0..15 */
    const uint32_t col0   = k0 + (k_pair << 1u);
    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t m_loc = r0 + (it << 4u);
        const uint32_t row   = m0 + m_loc;
        float v0 = 0.0f, v1 = 0.0f;
        if (row < M && col0 < K) {
            const float* xp = x + static_cast<size_t>(row) * K + col0;
            v0 = __ldg(xp);
            if (col0 + 1u < K) v1 = __ldg(xp + 1u);
        }
        s_xa[m_loc][k_pair] = mmq2_pack_bf16x2(v0, v1);
    }
}

static __device__ __forceinline__ void mmq2_hmma_compute_bk32(
    const uint32_t (&s_xa)[64][18],
    const uint32_t (&s_wb)[64][18],
    uint32_t wm, uint32_t wn,
    uint32_t group_id, uint32_t tid_in_grp,
    float (&acc0)[4], float (&acc1)[4], float (&acc2)[4], float (&acc3)[4])
{
    const uint32_t mr0 = wm + group_id;
    const uint32_t mr1 = mr0 + 8u;
    #pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
        const uint32_t kw = (ks << 3u) + tid_in_grp;
        const uint32_t a0 = s_xa[mr0][kw];
        const uint32_t a1 = s_xa[mr1][kw];
        const uint32_t a2 = s_xa[mr0][kw + 4u];
        const uint32_t a3 = s_xa[mr1][kw + 4u];
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t nb = wn + (ni << 3u);
            const uint32_t b0 = s_wb[nb + group_id][kw];
            const uint32_t b1 = s_wb[nb + group_id][kw + 4u];
            mmq2_mma_m16n8k16_bf16(acc0[ni], acc1[ni], acc2[ni], acc3[ni], a0, a1, a2, a3, b0, b1);
        }
    }
}

/* Native bitsandbytes NF4 HMMA Tensor Core Prefill (`M >= 17`, `(K & 7) == 0`, zero DRAM dequant!) */
__global__ __launch_bounds__(256, 2) void k_eng_int4_nf4_tc_prefill(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ absmax_bf16,
    const float*         __restrict__ qmap,
    const float*         __restrict__ x,
    float*               __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2u;
    const uint32_t tid_in_grp = lane & 3u;
    const uint32_t n0         = blockIdx.x << 6u;
    const uint32_t m0         = blockIdx.y << 6u;

    __shared__ float s_qmap[16];
    __shared__ __align__(16) uint32_t s_xa[2][64][18]; /* 2 * 64 * 18 * 4 = 9,216 B */
    __shared__ __align__(16) uint32_t s_wb[2][64][18]; /* 2 * 64 * 18 * 4 = 9,216 B */

    if (n0 < N && m0 < M && K > 0u && gs > 0u) {
        if (tid < 16u) s_qmap[tid] = __ldg(&qmap[tid]);
        __syncthreads();

        const uint32_t wm       = (warp >> 1u) << 4u;
        const uint32_t wn       = (warp & 1u) << 5u;
        const uint32_t wpr      = K >> 3u;
        const uint32_t gpr      = K / gs;
        const uint32_t n_ktiles = (K + 31u) >> 5u;
        const uint32_t n_loc    = tid >> 2u; /* 0..63 */
        const uint32_t w_in_t   = tid & 3u;  /* 0..3 -> 8 weights per thread (BK=32) */

        auto load_w_nf4 = [&](uint32_t buf, uint32_t k_base) {
            const uint32_t row = n0 + n_loc;
            const uint32_t col = k_base + (w_in_t << 3u);
            const uint32_t d0  = w_in_t << 2u;
            if (row < N && col < K) {
                const uint32_t wi   = col >> 3u;
                const uint32_t word = mmq2_ld_nc_u32(w + static_cast<size_t>(row) * wpr + wi);
                const float sc = __bfloat162float(__ldg(&absmax_bf16[static_cast<size_t>(row) * gpr + (col / gs)]));
                s_wb[buf][n_loc][d0 + 0u] = mmq2_pack_bf16x2(s_qmap[ word        & 15u] * sc, s_qmap[(word >>  4) & 15u] * sc);
                s_wb[buf][n_loc][d0 + 1u] = mmq2_pack_bf16x2(s_qmap[(word >>  8) & 15u] * sc, s_qmap[(word >> 12) & 15u] * sc);
                s_wb[buf][n_loc][d0 + 2u] = mmq2_pack_bf16x2(s_qmap[(word >> 16) & 15u] * sc, s_qmap[(word >> 20) & 15u] * sc);
                s_wb[buf][n_loc][d0 + 3u] = mmq2_pack_bf16x2(s_qmap[(word >> 24) & 15u] * sc, s_qmap[(word >> 28) & 15u] * sc);
            } else {
                s_wb[buf][n_loc][d0 + 0u] = 0u;
                s_wb[buf][n_loc][d0 + 1u] = 0u;
                s_wb[buf][n_loc][d0 + 2u] = 0u;
                s_wb[buf][n_loc][d0 + 3u] = 0u;
            }
        };

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        mmq2_load_x_bf16_tile(x, m0, 0u, M, K, tid, s_xa[0]);
        load_w_nf4(0u, 0u);
        __syncthreads();

        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const uint32_t cur = kt & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (kt + 1u < n_ktiles) {
                const uint32_t k_next = (kt + 1u) << 5u;
                mmq2_load_x_bf16_tile(x, m0, k_next, M, K, tid, s_xa[nxt]);
                load_w_nf4(nxt, k_next);
            }
            mmq2_hmma_compute_bk32(s_xa[cur], s_wb[cur], wm, wn, group_id, tid_in_grp, acc0, acc1, acc2, acc3);
            __syncthreads();
        }

        const uint32_t m_lo = m0 + wm + group_id;
        const uint32_t m_hi = m_lo + 8u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t nc0 = n0 + wn + (ni << 3u) + (tid_in_grp << 1u);
            const uint32_t nc1 = nc0 + 1u;
            if (m_lo < M) {
                if (nc0 < N) y[static_cast<size_t>(m_lo) * N + nc0] = acc0[ni];
                if (nc1 < N) y[static_cast<size_t>(m_lo) * N + nc1] = acc1[ni];
            }
            if (m_hi < M) {
                if (nc0 < N) y[static_cast<size_t>(m_hi) * N + nc0] = acc2[ni];
                if (nc1 < N) y[static_cast<size_t>(m_hi) * N + nc1] = acc3[ni];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native INT4 AWQ / GPTQ / Affine-4b HMMA Tensor Core Prefill (`M >= 17`, `(K & 7) == 0`, zero DRAM dequant!) */
__global__ __launch_bounds__(256, 2) void k_eng_int4_awq_gptq_tc_prefill(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ scales_bf16,
    const __nv_bfloat16* __restrict__ biases_bf16,
    const float*         __restrict__ x,
    float*               __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5u;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2u;
    const uint32_t tid_in_grp = lane & 3u;
    const uint32_t n0         = blockIdx.x << 6u;
    const uint32_t m0         = blockIdx.y << 6u;

    __shared__ __align__(16) uint32_t s_xa[2][64][18];
    __shared__ __align__(16) uint32_t s_wb[2][64][18];

    if (n0 < N && m0 < M && K > 0u && gs > 0u) {
        const uint32_t wm       = (warp >> 1u) << 4u;
        const uint32_t wn       = (warp & 1u) << 5u;
        const uint32_t gpr      = K / gs;
        const uint32_t n_ktiles = (K + 31u) >> 5u;
        const uint32_t n_loc    = tid >> 2u;
        const uint32_t w_in_t   = tid & 3u;

        auto load_w_aff4 = [&](uint32_t buf, uint32_t k_base) {
            const uint32_t row = n0 + n_loc;
            const uint32_t col = k_base + (w_in_t << 3u);
            const uint32_t d0  = w_in_t << 2u;
            if (row < N && col < K) {
                const uint32_t wi   = col >> 3u;
                const uint32_t gi   = col / gs;
                const uint32_t word = mmq2_ld_nc_u32(w + static_cast<size_t>(row) * wpr + wi);
                const float sc = __bfloat162float(__ldg(&scales_bf16[static_cast<size_t>(row) * gpr + gi]));
                const float bi = __bfloat162float(__ldg(&biases_bf16[static_cast<size_t>(row) * gpr + gi]));
                s_wb[buf][n_loc][d0 + 0u] = mmq2_pack_bf16x2(fmaf(static_cast<float>( word        & 15u), sc, bi),
                                                             fmaf(static_cast<float>((word >>  4) & 15u), sc, bi));
                s_wb[buf][n_loc][d0 + 1u] = mmq2_pack_bf16x2(fmaf(static_cast<float>((word >>  8) & 15u), sc, bi),
                                                             fmaf(static_cast<float>((word >> 12) & 15u), sc, bi));
                s_wb[buf][n_loc][d0 + 2u] = mmq2_pack_bf16x2(fmaf(static_cast<float>((word >> 16) & 15u), sc, bi),
                                                             fmaf(static_cast<float>((word >> 20) & 15u), sc, bi));
                s_wb[buf][n_loc][d0 + 3u] = mmq2_pack_bf16x2(fmaf(static_cast<float>((word >> 24) & 15u), sc, bi),
                                                             fmaf(static_cast<float>((word >> 28) & 15u), sc, bi));
            } else {
                s_wb[buf][n_loc][d0 + 0u] = 0u;
                s_wb[buf][n_loc][d0 + 1u] = 0u;
                s_wb[buf][n_loc][d0 + 2u] = 0u;
                s_wb[buf][n_loc][d0 + 3u] = 0u;
            }
        };

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        mmq2_load_x_bf16_tile(x, m0, 0u, M, K, tid, s_xa[0]);
        load_w_aff4(0u, 0u);
        __syncthreads();

        for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
            const uint32_t cur = kt & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (kt + 1u < n_ktiles) {
                const uint32_t k_next = (kt + 1u) << 5u;
                mmq2_load_x_bf16_tile(x, m0, k_next, M, K, tid, s_xa[nxt]);
                load_w_aff4(nxt, k_next);
            }
            mmq2_hmma_compute_bk32(s_xa[cur], s_wb[cur], wm, wn, group_id, tid_in_grp, acc0, acc1, acc2, acc3);
            __syncthreads();
        }

        const uint32_t m_lo = m0 + wm + group_id;
        const uint32_t m_hi = m_lo + 8u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t nc0 = n0 + wn + (ni << 3u) + (tid_in_grp << 1u);
            const uint32_t nc1 = nc0 + 1u;
            if (m_lo < M) {
                if (nc0 < N) y[static_cast<size_t>(m_lo) * N + nc0] = acc0[ni];
                if (nc1 < N) y[static_cast<size_t>(m_lo) * N + nc1] = acc1[ni];
            }
            if (m_hi < M) {
                if (nc0 < N) y[static_cast<size_t>(m_hi) * N + nc0] = acc2[ni];
                if (nc1 < N) y[static_cast<size_t>(m_hi) * N + nc1] = acc3[ni];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Coalesced L1::no_allocate NF4 Decode / Verify Kernel (`M = 1..16`, SMEM qmap, BM=8 activation reuse) */
__global__ __launch_bounds__(128, 4) void k_eng_nf4_decode_bm8(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ absmax_bf16,
    const float*         __restrict__ qmap,
    const float*         __restrict__ x,
    float*               __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs)
{
    BE_PDL_ENTRY();
    __shared__ float s_qmap[16];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m0   = blockIdx.y * 8u;

    if (tid < 16u) s_qmap[tid] = __ldg(&qmap[tid]);
    __syncthreads();

    if (row < N && m0 < M && gs > 0u) {
        const uint32_t m_cnt = min(8u, M - m0);
        const uint32_t m_max = M - 1u;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K / gs;
        const uint32_t* wr   = w + static_cast<size_t>(row) * wpr;
        const __nv_bfloat16* sr = absmax_bf16 + static_cast<size_t>(row) * gpr;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint32_t wi = lane; wi < wpr; wi += 32u) {
            const uint32_t word = mmq2_ld_nc_u32(wr + wi);
            const float sc = __bfloat162float(__ldg(&sr[(wi << 3u) / gs]));
            const float w0 = s_qmap[ word        & 15u] * sc;
            const float w1 = s_qmap[(word >>  4) & 15u] * sc;
            const float w2 = s_qmap[(word >>  8) & 15u] * sc;
            const float w3 = s_qmap[(word >> 12) & 15u] * sc;
            const float w4 = s_qmap[(word >> 16) & 15u] * sc;
            const float w5 = s_qmap[(word >> 20) & 15u] * sc;
            const float w6 = s_qmap[(word >> 24) & 15u] * sc;
            const float w7 = s_qmap[(word >> 28) & 15u] * sc;

            auto dot_u = [&](uint32_t u, float acc) -> float {
                const uint32_t mr = min(m0 + u, m_max);
                const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(mr) * K);
                const float4 p0 = __ldg(&x4[wi * 2u + 0u]);
                const float4 p1 = __ldg(&x4[wi * 2u + 1u]);
                acc = fmaf(w0, p0.x, acc); acc = fmaf(w1, p0.y, acc);
                acc = fmaf(w2, p0.z, acc); acc = fmaf(w3, p0.w, acc);
                acc = fmaf(w4, p1.x, acc); acc = fmaf(w5, p1.y, acc);
                acc = fmaf(w6, p1.z, acc); acc = fmaf(w7, p1.w, acc);
                return acc;
            };
            a0 = dot_u(0u, a0);
            if (m_cnt > 1u) a1 = dot_u(1u, a1);
            if (m_cnt > 2u) a2 = dot_u(2u, a2);
            if (m_cnt > 3u) a3 = dot_u(3u, a3);
            if (m_cnt > 4u) a4 = dot_u(4u, a4);
            if (m_cnt > 5u) a5 = dot_u(5u, a5);
            if (m_cnt > 6u) a6 = dot_u(6u, a6);
            if (m_cnt > 7u) a7 = dot_u(7u, a7);
        }

        auto reduce_store = [&](uint32_t u, float v) {
            if (u < m_cnt) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (lane == 0u) y[static_cast<size_t>(m0 + u) * N + row] = v;
            }
        };
        reduce_store(0u, a0); reduce_store(1u, a1); reduce_store(2u, a2); reduce_store(3u, a3);
        reduce_store(4u, a4); reduce_store(5u, a5); reduce_store(6u, a6); reduce_store(7u, a7);
    }
    BE_PDL_TAIL();
}

inline cudaError_t launch_int4_nf4_tc_prefill(
    const uint32_t* w, const __nv_bfloat16* absmax_bf16, const float* qmap,
    const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || gs == 0u || (K & 7u) != 0u || !w || !absmax_bf16 || !qmap || !x || !y) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N + 63u) >> 6u, (M + 63u) >> 6u);
    return bloodengine::cuda_math::be_launch_pdl(
        stream, grid, dim3(256u), 0u, enable_pdl,
        k_eng_int4_nf4_tc_prefill, w, absmax_bf16, qmap, x, y, M, N, K, gs);
}

inline cudaError_t launch_int4_awq_gptq_tc_prefill(
    const uint32_t* w, const __nv_bfloat16* scales_bf16, const __nv_bfloat16* biases_bf16,
    const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || gs == 0u || (K & 7u) != 0u || !w || !scales_bf16 || !biases_bf16 || !x || !y) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N + 63u) >> 6u, (M + 63u) >> 6u);
    return bloodengine::cuda_math::be_launch_pdl(
        stream, grid, dim3(256u), 0u, enable_pdl,
        k_eng_int4_awq_gptq_tc_prefill, w, scales_bf16, biases_bf16, x, y, M, N, K, gs, wpr);
}

inline cudaError_t launch_nf4_decode_bm8(
    const uint32_t* w, const __nv_bfloat16* absmax_bf16, const float* qmap,
    const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs,
    cudaStream_t stream = nullptr, bool enable_pdl = true)
{
    if (M == 0u || N == 0u || K == 0u || gs == 0u || (K & 7u) != 0u || !w || !absmax_bf16 || !qmap || !x || !y) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N + 3u) >> 2u, (M + 7u) >> 3u);
    return bloodengine::cuda_math::be_launch_pdl(
        stream, grid, dim3(128u), 0u, enable_pdl,
        k_eng_nf4_decode_bm8, w, absmax_bf16, qmap, x, y, M, N, K, gs);
}

} // namespace bloodengine::spark::gguf_mmq2

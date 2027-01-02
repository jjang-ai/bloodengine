/*
 * spark_fast_verify.cuh — Zero-spill GB10 (sm_121a) Unified 0-ULP M=1..16 HMMA.16816 Kernels
 *                         for JANGH2 (2-bit H32) & Affine (4/6/8-bit), plus 8-Band Cauchy-Schwarz
 *                         Certified Shortlist LM Head (100% GPU-Resident, CUDA-Graph Capturable).
 *
 * Guarantees:
 *   - Compiles cleanly WITHOUT --use_fast_math (-arch=sm_121a -O3 -Xptxas=-v -Werror=all-warnings)
 *   - 0 warnings, 0 spills, 0 stack frame, 0 STL/LDL local-memory ops, 0 odd-UR LDGSTS
 *   - Literal 0-ULP M=1 == M=8 == M=16 parity via identical padded m16n8k16 MMA reduction trees
 *   - Certified LM Head guarantees 0-diff exact argmax against full target BF16 / Affine LM Head
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#if defined(__has_include)
#if __has_include("be_quant_math.cuh")
#include "be_quant_math.cuh"
#else
#include "../common/be_quant_math.cuh"
#endif
#else
#include "be_quant_math.cuh"
#endif

namespace bloodengine::spark::fast {

using namespace bloodengine::cuda_math;

/* ============================================================================
 * 0. Common Zero-Spill Device Primitives
 * ============================================================================ */

static __device__ __forceinline__ float fast_mlp_act(
    float g, float u, uint32_t act_kind, float clamp_limit)
{
    if (act_kind == 0u) return silu_f32(g) * u;
    if (act_kind == 1u) return gelu_tanh_f32(g) * u;
    const float gc = fminf(g, clamp_limit);
    const float uc = fminf(fmaxf(u, -clamp_limit), clamp_limit);
    return silu_f32(gc) * uc;
}

static __device__ __forceinline__ int fast_warp_sum_i32(int v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

static __device__ __forceinline__ uint32_t fast_pack_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    uint32_t bits;
    memcpy(&bits, &p, sizeof(uint32_t));
    return bits;
}

/* Optimal BF16-scaled JANGH2 codebook decode (zero LUT, zero local mem, max rel err 6.2e-5):
 *   Exact codebook: {-1.51044375, -0.45283125, +0.45283125, +1.51044375}
 *   Scaled BF16:    {-6.59375 (0xC0D3), -1.9765625 (0xBFFD), +1.9765625 (0x3FFD), +6.59375 (0x40D3)}
 *   Inverse scale folded into row scale once in epilogue: kJangh2InvScale = 0.2290862145f */
static constexpr float kJangh2InvScale = 0.2290862145f;

static __device__ __forceinline__ uint32_t decode_jangh2_nib_bf16x2(uint32_t nib) {
    const uint32_t q0 = nib & 3u;
    const uint32_t q1 = (nib >> 2u) & 3u;
    const uint32_t lo = ((((q0 ^ (q0 >> 1u)) & 1u) != 0u) ? 0x3FFDu : 0x40D3u)
                      | (((q0 & 2u) ^ 2u) << 14u);
    const uint32_t hi = ((((q1 ^ (q1 >> 1u)) & 1u) != 0u) ? 0x3FFD0000u : 0x40D30000u)
                      | (((q1 & 2u) ^ 2u) << 30u);
    return lo | hi;
}

/* Zero-I2F 4-bit Affine -> BF16x2 pack representing (16.0f + q0, 16.0f + q1) exactly */
static __device__ __forceinline__ uint32_t decode_affine4_byte_bf16x2(uint32_t byte_pair) {
    return 0x41804180u | ((byte_pair & 0x0Fu) << 3u) | ((byte_pair & 0xF0u) << 15u);
}

/* Zero-I2F 6-bit Affine -> BF16x2 pack representing (64.0f + q0, 64.0f + q1) exactly */
static __device__ __forceinline__ uint32_t decode_affine6_pair_bf16x2(uint32_t p12) {
    return 0x42804280u | ((p12 & 0x3Fu) << 1u) | ((p12 & 0xFC0u) << 11u);
}

/* Exact 8-bit Affine -> BF16x2 pack (all integers 0..255 are exact in BF16) */
static __device__ __forceinline__ uint32_t decode_affine8_pair_bf16x2(uint32_t q0, uint32_t q1) {
    return fast_pack_bf16x2_u32(static_cast<float>(q0), static_cast<float>(q1));
}

/* ============================================================================
 * 1. Unified 0-ULP M=1..16 HMMA.16816.F32.BF16 JANGH2 (2-bit H32) Kernels
 * ============================================================================ */

/* Load 16x256 BF16 activation tile into bank-conflict-free s_x[16][264] (8.25 KiB). */
template <uint32_t NUM_WARPS>
static __device__ __forceinline__ void load_x_tile_16x256_bf16(
    uint16_t (&s_x)[16][264],
    const float* __restrict__ x,
    uint32_t m0, uint32_t m_cnt, uint32_t k0, uint32_t K,
    uint32_t warp, uint32_t lane)
{
    constexpr uint32_t ROWS_PER_WARP = 16u / NUM_WARPS;
    const bool full_k = (k0 + 256u <= K);
    #pragma unroll
    for (uint32_t r = 0u; r < ROWS_PER_WARP; ++r) {
        const uint32_t m = warp + r * NUM_WARPS;
        if (m < m_cnt) {
            const float* xr = x + static_cast<size_t>(m0 + m) * K + k0;
            const uint32_t c0 = lane * 8u;
            if (full_k && ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL)) {
                const float4 a0 = *reinterpret_cast<const float4*>(xr + c0);
                const float4 a1 = *reinterpret_cast<const float4*>(xr + c0 + 4u);
                uint4 out;
                out.x = fast_pack_bf16x2_u32(a0.x, a0.y);
                out.y = fast_pack_bf16x2_u32(a0.z, a0.w);
                out.z = fast_pack_bf16x2_u32(a1.x, a1.y);
                out.w = fast_pack_bf16x2_u32(a1.z, a1.w);
                *reinterpret_cast<uint4*>(&s_x[m][c0]) = out;
            } else {
                const uint32_t rem = (k0 + c0 < K) ? (K - (k0 + c0)) : 0u;
                const float f0 = (0u < rem) ? xr[c0 + 0u] : 0.0f;
                const float f1 = (1u < rem) ? xr[c0 + 1u] : 0.0f;
                const float f2 = (2u < rem) ? xr[c0 + 2u] : 0.0f;
                const float f3 = (3u < rem) ? xr[c0 + 3u] : 0.0f;
                const float f4 = (4u < rem) ? xr[c0 + 4u] : 0.0f;
                const float f5 = (5u < rem) ? xr[c0 + 5u] : 0.0f;
                const float f6 = (6u < rem) ? xr[c0 + 6u] : 0.0f;
                const float f7 = (7u < rem) ? xr[c0 + 7u] : 0.0f;
                uint4 out;
                out.x = fast_pack_bf16x2_u32(f0, f1);
                out.y = fast_pack_bf16x2_u32(f2, f3);
                out.z = fast_pack_bf16x2_u32(f4, f5);
                out.w = fast_pack_bf16x2_u32(f6, f7);
                *reinterpret_cast<uint4*>(&s_x[m][c0]) = out;
            }
        }
    }
}

static __device__ __forceinline__ uint4 load_jangh2_256_row_u4(
    const uint32_t* __restrict__ wr,
    uint32_t k0, uint32_t wpr, uint32_t t, bool fast_u4)
{
    if (fast_u4) {
        return load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr), static_cast<size_t>(k0 >> 6u) + t);
    }
    const uint32_t bw = (k0 >> 4u) + (t << 2u);
    uint4 out;
    out.x = (bw + 0u < wpr) ? load_u32_l1_noalloc(wr, bw + 0u) : 0u;
    out.y = (bw + 1u < wpr) ? load_u32_l1_noalloc(wr, bw + 1u) : 0u;
    out.z = (bw + 2u < wpr) ? load_u32_l1_noalloc(wr, bw + 2u) : 0u;
    out.w = (bw + 3u < wpr) ? load_u32_l1_noalloc(wr, bw + 3u) : 0u;
    return out;
}

/* Unified 0-ULP M=1..16 HMMA.16816 JANGH2 Linear:
 *   BN=32 (4 warps/CTA = 128 threads), BK=512 (2x uint4 = 128B/row full cache line bursts,
 *   half the barriers on long-K Down projections) + 1-instruction warp-register LUT!
 * Launch: grid = dim3((N + 31) / 32, (M + 15) / 16), block = 128. */
__global__ __launch_bounds__(128, 4) void k_fast_jangh2_linear_hmma(
    const uint32_t* __restrict__ w,
    const __half*   __restrict__ scales,
    const float*    __restrict__ x_had,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_x[16][520]; /* 520/2 = 260, 260%32 = 4 -> 0 bank conflicts */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;
    const uint32_t sh   = t << 2u;

    const uint32_t bn = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 16u;
    if (bn >= N || m0 >= M) {
        BE_PDL_TAIL();
        return;
    }

    /* 16-entry register-resident BF16x2 codebook LUT across warp lanes (0 SMEM, 0 local mem, 1 SHFL!) */
    const uint32_t jh2_lut = decode_jangh2_nib_bf16x2(lane & 15u);

    const uint32_t m_cnt = min(16u, M - m0);
    if (m_cnt < 16u) {
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t m = warp + r * 4u;
            if (m >= m_cnt) {
                *reinterpret_cast<uint4*>(&s_x[m][lane * 8u])        = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_x[m][256u + lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    const uint32_t wrow0 = bn + warp * 8u;
    const uint32_t sr    = (wrow0 + g < N) ? (wrow0 + g) : (N - 1u);
    const uint32_t* wr   = w + static_cast<size_t>(sr) * wpr;
    const bool aligned_u4 = ((wpr & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 512u) {
        const bool full_k = (k0 + 512u <= K);
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t m = warp + r * 4u;
            if (m < m_cnt) {
                const float* xr = x_had + static_cast<size_t>(m0 + m) * K + k0;
                #pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t c0_x = h * 256u + lane * 8u;
                    if (full_k && ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL)) {
                        const float4 a0 = *reinterpret_cast<const float4*>(xr + c0_x);
                        const float4 a1 = *reinterpret_cast<const float4*>(xr + c0_x + 4u);
                        uint4 out;
                        out.x = fast_pack_bf16x2_u32(a0.x, a0.y);
                        out.y = fast_pack_bf16x2_u32(a0.z, a0.w);
                        out.z = fast_pack_bf16x2_u32(a1.x, a1.y);
                        out.w = fast_pack_bf16x2_u32(a1.z, a1.w);
                        *reinterpret_cast<uint4*>(&s_x[m][c0_x]) = out;
                    } else {
                        const uint32_t rem = (k0 + c0_x < K) ? (K - (k0 + c0_x)) : 0u;
                        uint4 out;
                        out.x = fast_pack_bf16x2_u32((0u < rem) ? xr[c0_x + 0u] : 0.0f, (1u < rem) ? xr[c0_x + 1u] : 0.0f);
                        out.y = fast_pack_bf16x2_u32((2u < rem) ? xr[c0_x + 2u] : 0.0f, (3u < rem) ? xr[c0_x + 3u] : 0.0f);
                        out.z = fast_pack_bf16x2_u32((4u < rem) ? xr[c0_x + 4u] : 0.0f, (5u < rem) ? xr[c0_x + 5u] : 0.0f);
                        out.w = fast_pack_bf16x2_u32((6u < rem) ? xr[c0_x + 6u] : 0.0f, (7u < rem) ? xr[c0_x + 7u] : 0.0f);
                        *reinterpret_cast<uint4*>(&s_x[m][c0_x]) = out;
                    }
                }
            }
        }
        const uint4 w4_a = load_jangh2_256_row_u4(wr, k0, wpr, t, aligned_u4 && (k0 + 256u <= K));
        const uint4 w4_b = (k0 + 256u < K)
            ? load_jangh2_256_row_u4(wr, k0 + 256u, wpr, t, aligned_u4 && (k0 + 512u <= K))
            : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint4 w4 = (h == 0u) ? w4_a : w4_b;
            #pragma unroll 1
            for (uint32_t src_t = 0u; src_t < 4u; ++src_t) {
                const int src_lane = static_cast<int>((g << 2u) | src_t);
                const uint32_t ko_base = h * 256u + src_t * 64u;
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t ko = ko_base + sub * 16u;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u + 8u]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u + 8u]);

                    const uint32_t wd = (sub == 0u) ? w4.x : (sub == 1u) ? w4.y : (sub == 2u) ? w4.z : w4.w;
                    const uint32_t p  = __shfl_sync(0xffffffffu, wd, src_lane);
                    const uint32_t b0 = __shfl_sync(0xffffffffu, jh2_lut, static_cast<int>((p >> sh) & 0xFu));
                    const uint32_t b1 = __shfl_sync(0xffffffffu, jh2_lut, static_cast<int>((p >> (sh + 16u)) & 0xFu));
                    mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t rm0  = m0 + g;
    const uint32_t rm1  = m0 + g + 8u;
    const uint32_t col0 = wrow0 + t * 2u;
    const uint32_t col1 = col0 + 1u;
    const float sc0 = (col0 < N) ? (__half2float(__ldg(&scales[col0])) * kJangh2InvScale) : 0.0f;
    const float sc1 = (col1 < N) ? (__half2float(__ldg(&scales[col1])) * kJangh2InvScale) : 0.0f;
    if (rm0 < M) {
        if (col0 < N) y[static_cast<size_t>(rm0) * N + col0] = c0 * sc0;
        if (col1 < N) y[static_cast<size_t>(rm0) * N + col1] = c1 * sc1;
    }
    if (rm1 < M) {
        if (col0 < N) y[static_cast<size_t>(rm1) * N + col0] = c2 * sc0;
        if (col1 < N) y[static_cast<size_t>(rm1) * N + col1] = c3 * sc1;
    }
    BE_PDL_TAIL();
}

/* Unified 0-ULP M=1..16 HMMA.16816 Fused Gate + Up + Act (+ optional in-warp FWHT32 epilogue!).
 * BN=32 per 4-warp CTA (4 warps x 8 cols = 32 contiguous cols -> exact 32-point warp FWHT32).
 * Launch: grid = dim3((N + 31) / 32, (M + 15) / 16), block = 128. */
__global__ __launch_bounds__(128, 6) void k_fast_jangh2_fused_gu_swiglu_h32_hmma(
    const uint32_t* __restrict__ wg,
    const __half*   __restrict__ sg,
    const uint32_t* __restrict__ wu,
    const __half*   __restrict__ su,
    const float*    __restrict__ x_had,
    float*          __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr,
    uint32_t act_kind, float clamp_limit, bool do_out_fwht32)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        uint16_t s_x[16][264];
        float    s_act[16][33];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;
    const uint32_t sh   = t << 2u;

    const uint32_t bn = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 16u;
    if (bn >= N || m0 >= M) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t jh2_lut = decode_jangh2_nib_bf16x2(lane & 15u);

    const uint32_t m_cnt = min(16u, M - m0);
    if (m_cnt < 16u) {
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t m = warp + r * 4u;
            if (m >= m_cnt) {
                *reinterpret_cast<uint4*>(&smem.s_x[m][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    const uint32_t wrow0 = bn + warp * 8u;
    const uint32_t sr    = (wrow0 + g < N) ? (wrow0 + g) : (N - 1u);
    const uint32_t* wgr  = wg + static_cast<size_t>(sr) * wpr;
    const uint32_t* wur  = wu + static_cast<size_t>(sr) * wpr;
    const bool aligned_u4 = ((wpr & 3u) == 0u)
                         && ((reinterpret_cast<uintptr_t>(wg) & 15ULL) == 0ULL)
                         && ((reinterpret_cast<uintptr_t>(wu) & 15ULL) == 0ULL);

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    uint4 w4g_cur = (K > 0u) ? load_jangh2_256_row_u4(wgr, 0u, wpr, t, aligned_u4 && (256u <= K)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w4u_cur = (K > 0u) ? load_jangh2_256_row_u4(wur, 0u, wpr, t, aligned_u4 && (256u <= K)) : make_uint4(0u, 0u, 0u, 0u);

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        load_x_tile_16x256_bf16<4u>(smem.s_x, x_had, m0, m_cnt, k0, K, warp, lane);
        __syncthreads();

        const uint32_t knext = k0 + 256u;
        uint4 w4g_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 w4u_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (knext < K) {
            const bool fu = aligned_u4 && (knext + 256u <= K);
            w4g_nxt = load_jangh2_256_row_u4(wgr, knext, wpr, t, fu);
            w4u_nxt = load_jangh2_256_row_u4(wur, knext, wpr, t, fu);
        }

        #pragma unroll 1
        for (uint32_t src_t = 0u; src_t < 4u; ++src_t) {
            const int src_lane = static_cast<int>((g << 2u) | src_t);
            const uint32_t ko_base = src_t * 64u;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t ko = ko_base + sub * 16u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.s_x[g][ko + t * 2u]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.s_x[g + 8u][ko + t * 2u]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.s_x[g][ko + t * 2u + 8u]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.s_x[g + 8u][ko + t * 2u + 8u]);

                const uint32_t wdg = (sub == 0u) ? w4g_cur.x : (sub == 1u) ? w4g_cur.y : (sub == 2u) ? w4g_cur.z : w4g_cur.w;
                const uint32_t wdu = (sub == 0u) ? w4u_cur.x : (sub == 1u) ? w4u_cur.y : (sub == 2u) ? w4u_cur.z : w4u_cur.w;
                const uint32_t pg  = __shfl_sync(0xffffffffu, wdg, src_lane);
                const uint32_t pu  = __shfl_sync(0xffffffffu, wdu, src_lane);

                const uint32_t bg0 = __shfl_sync(0xffffffffu, jh2_lut, static_cast<int>((pg >> sh) & 0xFu));
                const uint32_t bg1 = __shfl_sync(0xffffffffu, jh2_lut, static_cast<int>((pg >> (sh + 16u)) & 0xFu));
                mma_m16n8k16_bf16(cg0, cg1, cg2, cg3, a0, a1, a2, a3, bg0, bg1);

                const uint32_t bu0 = __shfl_sync(0xffffffffu, jh2_lut, static_cast<int>((pu >> sh) & 0xFu));
                const uint32_t bu1 = __shfl_sync(0xffffffffu, jh2_lut, static_cast<int>((pu >> (sh + 16u)) & 0xFu));
                mma_m16n8k16_bf16(cu0, cu1, cu2, cu3, a0, a1, a2, a3, bu0, bu1);
            }
        }
        w4g_cur = w4g_nxt;
        w4u_cur = w4u_nxt;
        __syncthreads();
    }

    const uint32_t col0 = wrow0 + t * 2u;
    const uint32_t col1 = col0 + 1u;
    const float sg0 = (col0 < N) ? (__half2float(__ldg(&sg[col0])) * kJangh2InvScale) : 0.0f;
    const float su0 = (col0 < N) ? (__half2float(__ldg(&su[col0])) * kJangh2InvScale) : 0.0f;
    const float sg1 = (col1 < N) ? (__half2float(__ldg(&sg[col1])) * kJangh2InvScale) : 0.0f;
    const float su1 = (col1 < N) ? (__half2float(__ldg(&su[col1])) * kJangh2InvScale) : 0.0f;

    const float v0 = (col0 < N) ? fast_mlp_act(cg0 * sg0, cu0 * su0, act_kind, clamp_limit) : 0.0f;
    const float v1 = (col1 < N) ? fast_mlp_act(cg1 * sg1, cu1 * su1, act_kind, clamp_limit) : 0.0f;
    const float v2 = (col0 < N) ? fast_mlp_act(cg2 * sg0, cu2 * su0, act_kind, clamp_limit) : 0.0f;
    const float v3 = (col1 < N) ? fast_mlp_act(cg3 * sg1, cu3 * su1, act_kind, clamp_limit) : 0.0f;

    if (!do_out_fwht32) {
        const uint32_t rm0 = m0 + g;
        const uint32_t rm1 = m0 + g + 8u;
        if (rm0 < M) {
            if (col0 < N) act_out[static_cast<size_t>(rm0) * N + col0] = v0;
            if (col1 < N) act_out[static_cast<size_t>(rm0) * N + col1] = v1;
        }
        if (rm1 < M) {
            if (col0 < N) act_out[static_cast<size_t>(rm1) * N + col0] = v2;
            if (col1 < N) act_out[static_cast<size_t>(rm1) * N + col1] = v3;
        }
    } else {
        const uint32_t lc0 = warp * 8u + t * 2u;
        smem.s_act[g][lc0]           = v0;
        smem.s_act[g][lc0 + 1u]      = v1;
        smem.s_act[g + 8u][lc0]      = v2;
        smem.s_act[g + 8u][lc0 + 1u] = v3;
        __syncthreads();

        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t m_rel = warp + r * 4u;
            if (m_rel < m_cnt) {
                const float hv = warp_fwht32(smem.s_act[m_rel][lane], lane);
                if (bn + lane < N) {
                    act_out[static_cast<size_t>(m0 + m_rel) * N + bn + lane] = hv;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 2. Unified 0-ULP M=1..16 HMMA.16816 Affine (4-bit / 6-bit / 8-bit) Kernels
 * ============================================================================ */

/* Load 16x128 BF16 activation tile + exact 32- and 64-element BF16 sums (for 4-bit & 8-bit). */
static __device__ __forceinline__ void load_x_tile_16x128_bf16_sums(
    uint16_t (&s_x)[16][136],
    float (&s_sx32)[16][4],
    float (&s_sx64)[16][2],
    const float* __restrict__ x,
    uint32_t m0, uint32_t m_cnt, uint32_t k0, uint32_t K,
    uint32_t warp, uint32_t lane)
{
    const bool full_k = (k0 + 128u <= K);
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t m = warp + r * 4u;
        if (m < m_cnt) {
            const float* xr = x + static_cast<size_t>(m0 + m) * K + k0;
            const uint32_t c0 = lane * 4u;
            float f0, f1, f2, f3;
            if (full_k && ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL)) {
                const float4 a = *reinterpret_cast<const float4*>(xr + c0);
                f0 = a.x; f1 = a.y; f2 = a.z; f3 = a.w;
            } else {
                const uint32_t rem = (k0 + c0 < K) ? (K - (k0 + c0)) : 0u;
                f0 = (0u < rem) ? xr[c0 + 0u] : 0.0f;
                f1 = (1u < rem) ? xr[c0 + 1u] : 0.0f;
                f2 = (2u < rem) ? xr[c0 + 2u] : 0.0f;
                f3 = (3u < rem) ? xr[c0 + 3u] : 0.0f;
            }
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(f0, f1);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(f2, f3);
            uint2 out;
            memcpy(&out.x, &p0, sizeof(uint32_t));
            memcpy(&out.y, &p1, sizeof(uint32_t));
            *reinterpret_cast<uint2*>(&s_x[m][c0]) = out;

            const float2 b0 = __bfloat1622float2(p0);
            const float2 b1 = __bfloat1622float2(p1);
            float s32 = (b0.x + b0.y) + (b1.x + b1.y);
            s32 += __shfl_xor_sync(0xffffffffu, s32, 1);
            s32 += __shfl_xor_sync(0xffffffffu, s32, 2);
            s32 += __shfl_xor_sync(0xffffffffu, s32, 4);
            if ((lane & 7u) == 0u) s_sx32[m][lane >> 3u] = s32;
            const float s64 = s32 + __shfl_xor_sync(0xffffffffu, s32, 8);
            if ((lane & 15u) == 0u) s_sx64[m][lane >> 4u] = s64;
        }
    }
}

/* Load 16x256 BF16 activation tile + exact 32- and 64-element BF16 sums (for 6-bit 3x uint4 192B bursts). */
static __device__ __forceinline__ void load_x_tile_16x256_bf16_sums(
    uint16_t (&s_x)[16][264],
    float (&s_sx32)[16][8],
    float (&s_sx64)[16][4],
    const float* __restrict__ x,
    uint32_t m0, uint32_t m_cnt, uint32_t k0, uint32_t K,
    uint32_t warp, uint32_t lane)
{
    const bool full_k = (k0 + 256u <= K);
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t m = warp + r * 4u;
        if (m < m_cnt) {
            const float* xr = x + static_cast<size_t>(m0 + m) * K + k0;
            const uint32_t c0 = lane * 8u;
            float f0, f1, f2, f3, f4, f5, f6, f7;
            if (full_k && ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL)) {
                const float4 a0 = *reinterpret_cast<const float4*>(xr + c0);
                const float4 a1 = *reinterpret_cast<const float4*>(xr + c0 + 4u);
                f0 = a0.x; f1 = a0.y; f2 = a0.z; f3 = a0.w;
                f4 = a1.x; f5 = a1.y; f6 = a1.z; f7 = a1.w;
            } else {
                const uint32_t rem = (k0 + c0 < K) ? (K - (k0 + c0)) : 0u;
                f0 = (0u < rem) ? xr[c0 + 0u] : 0.0f;
                f1 = (1u < rem) ? xr[c0 + 1u] : 0.0f;
                f2 = (2u < rem) ? xr[c0 + 2u] : 0.0f;
                f3 = (3u < rem) ? xr[c0 + 3u] : 0.0f;
                f4 = (4u < rem) ? xr[c0 + 4u] : 0.0f;
                f5 = (5u < rem) ? xr[c0 + 5u] : 0.0f;
                f6 = (6u < rem) ? xr[c0 + 6u] : 0.0f;
                f7 = (7u < rem) ? xr[c0 + 7u] : 0.0f;
            }
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(f0, f1);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(f2, f3);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(f4, f5);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(f6, f7);
            uint4 out;
            memcpy(&out.x, &p0, sizeof(uint32_t));
            memcpy(&out.y, &p1, sizeof(uint32_t));
            memcpy(&out.z, &p2, sizeof(uint32_t));
            memcpy(&out.w, &p3, sizeof(uint32_t));
            *reinterpret_cast<uint4*>(&s_x[m][c0]) = out;

            const float2 b0 = __bfloat1622float2(p0), b1 = __bfloat1622float2(p1);
            const float2 b2 = __bfloat1622float2(p2), b3 = __bfloat1622float2(p3);
            float s32 = ((b0.x + b0.y) + (b1.x + b1.y)) + ((b2.x + b2.y) + (b3.x + b3.y));
            s32 += __shfl_xor_sync(0xffffffffu, s32, 1);
            s32 += __shfl_xor_sync(0xffffffffu, s32, 2);
            if ((lane & 3u) == 0u) s_sx32[m][lane >> 2u] = s32;
            const float s64 = s32 + __shfl_xor_sync(0xffffffffu, s32, 4);
            if ((lane & 7u) == 0u) s_sx64[m][lane >> 3u] = s64;
        }
    }
}

/* Affine coalesced 64B/burst L1::no_allocate weight loaders */
static __device__ __forceinline__ uint4 load_affine4_128_u4(
    const uint32_t* __restrict__ wr, uint32_t k0, uint32_t wpr, uint32_t t, bool fast_u4)
{
    if (fast_u4) {
        return load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr), static_cast<size_t>(k0 >> 5u) + t);
    }
    const uint32_t bw = (k0 >> 3u) + (t << 2u);
    uint4 out;
    out.x = (bw + 0u < wpr) ? load_u32_l1_noalloc(wr, bw + 0u) : 0u;
    out.y = (bw + 1u < wpr) ? load_u32_l1_noalloc(wr, bw + 1u) : 0u;
    out.z = (bw + 2u < wpr) ? load_u32_l1_noalloc(wr, bw + 2u) : 0u;
    out.w = (bw + 3u < wpr) ? load_u32_l1_noalloc(wr, bw + 3u) : 0u;
    return out;
}

static __device__ __forceinline__ void load_affine6_256_u4x3(
    const uint32_t* __restrict__ wr, uint32_t k0, uint32_t wpr, uint32_t t, bool fast_u4,
    uint4& v0, uint4& v1, uint4& v2)
{
    if (fast_u4) {
        const size_t base4 = static_cast<size_t>(k0 >> 8u) * 12ULL;
        const uint4* wp4 = reinterpret_cast<const uint4*>(wr);
        v0 = load_u4_l1_noalloc(wp4, base4 + 0ULL + t);
        v1 = load_u4_l1_noalloc(wp4, base4 + 4ULL + t);
        v2 = load_u4_l1_noalloc(wp4, base4 + 8ULL + t);
        return;
    }
    const uint32_t bw = (k0 >> 8u) * 48u;
    const uint32_t i0 = bw + (t << 2u);
    const uint32_t i1 = i0 + 16u;
    const uint32_t i2 = i0 + 32u;
    v0.x = (i0 + 0u < wpr) ? load_u32_l1_noalloc(wr, i0 + 0u) : 0u;
    v0.y = (i0 + 1u < wpr) ? load_u32_l1_noalloc(wr, i0 + 1u) : 0u;
    v0.z = (i0 + 2u < wpr) ? load_u32_l1_noalloc(wr, i0 + 2u) : 0u;
    v0.w = (i0 + 3u < wpr) ? load_u32_l1_noalloc(wr, i0 + 3u) : 0u;
    v1.x = (i1 + 0u < wpr) ? load_u32_l1_noalloc(wr, i1 + 0u) : 0u;
    v1.y = (i1 + 1u < wpr) ? load_u32_l1_noalloc(wr, i1 + 1u) : 0u;
    v1.z = (i1 + 2u < wpr) ? load_u32_l1_noalloc(wr, i1 + 2u) : 0u;
    v1.w = (i1 + 3u < wpr) ? load_u32_l1_noalloc(wr, i1 + 3u) : 0u;
    v2.x = (i2 + 0u < wpr) ? load_u32_l1_noalloc(wr, i2 + 0u) : 0u;
    v2.y = (i2 + 1u < wpr) ? load_u32_l1_noalloc(wr, i2 + 1u) : 0u;
    v2.z = (i2 + 2u < wpr) ? load_u32_l1_noalloc(wr, i2 + 2u) : 0u;
    v2.w = (i2 + 3u < wpr) ? load_u32_l1_noalloc(wr, i2 + 3u) : 0u;
}

static __device__ __forceinline__ void load_affine8_128_u4x2(
    const uint32_t* __restrict__ wr, uint32_t k0, uint32_t wpr, uint32_t t, bool fast_u4,
    uint4& u0, uint4& u1)
{
    if (fast_u4) {
        const size_t base4 = static_cast<size_t>(k0 >> 4u);
        const uint4* wp4 = reinterpret_cast<const uint4*>(wr);
        u0 = load_u4_l1_noalloc(wp4, base4 + 0ULL + t);
        u1 = load_u4_l1_noalloc(wp4, base4 + 4ULL + t);
        return;
    }
    const uint32_t bw0 = (k0 >> 2u) + (t << 2u);
    const uint32_t bw1 = bw0 + 16u;
    u0.x = (bw0 + 0u < wpr) ? load_u32_l1_noalloc(wr, bw0 + 0u) : 0u;
    u0.y = (bw0 + 1u < wpr) ? load_u32_l1_noalloc(wr, bw0 + 1u) : 0u;
    u0.z = (bw0 + 2u < wpr) ? load_u32_l1_noalloc(wr, bw0 + 2u) : 0u;
    u0.w = (bw0 + 3u < wpr) ? load_u32_l1_noalloc(wr, bw0 + 3u) : 0u;
    u1.x = (bw1 + 0u < wpr) ? load_u32_l1_noalloc(wr, bw1 + 0u) : 0u;
    u1.y = (bw1 + 1u < wpr) ? load_u32_l1_noalloc(wr, bw1 + 1u) : 0u;
    u1.z = (bw1 + 2u < wpr) ? load_u32_l1_noalloc(wr, bw1 + 2u) : 0u;
    u1.w = (bw1 + 3u < wpr) ? load_u32_l1_noalloc(wr, bw1 + 3u) : 0u;
}

template <uint32_t IDX>
static __device__ __forceinline__ uint32_t shfl_word48(uint4 v0, uint4 v1, uint4 v2, uint32_t g4) {
    const uint4 vec = (IDX < 16u) ? v0 : ((IDX < 32u) ? v1 : v2);
    constexpr uint32_t local = IDX & 15u;
    constexpr uint32_t src_t = local >> 2u;
    constexpr uint32_t comp  = local & 3u;
    const uint32_t word = (comp == 0u) ? vec.x : (comp == 1u) ? vec.y : (comp == 2u) ? vec.z : vec.w;
    return __shfl_sync(0xffffffffu, word, static_cast<int>(g4 | src_t));
}

static __device__ __forceinline__ void unpack_affine6_slice_bf16x2(
    uint32_t w0, uint32_t w1, uint32_t w2,
    bool t_le2, bool t_le1, uint32_t sh0, uint32_t sh1,
    uint32_t& b0, uint32_t& b1)
{
    const uint32_t p0 = __funnelshift_r(t_le2 ? w0 : w1, t_le2 ? w1 : w2, sh0) & 0xFFFu;
    const uint32_t p1 = __funnelshift_r(t_le1 ? w1 : w2, w2, sh1) & 0xFFFu;
    b0 = decode_affine6_pair_bf16x2(p0);
    b1 = decode_affine6_pair_bf16x2(p1);
}

static __device__ __forceinline__ void unpack_affine8_slice_bf16x2(
    uint4 w4_slice, uint32_t t, int src_lane, uint32_t& b0, uint32_t& b1)
{
    const uint32_t wx = __shfl_sync(0xffffffffu, w4_slice.x, src_lane);
    const uint32_t wy = __shfl_sync(0xffffffffu, w4_slice.y, src_lane);
    const uint32_t wz = __shfl_sync(0xffffffffu, w4_slice.z, src_lane);
    const uint32_t ww = __shfl_sync(0xffffffffu, w4_slice.w, src_lane);
    const uint32_t u0 = ((t & 2u) != 0u) ? wy : wx;
    const uint32_t u1 = ((t & 2u) != 0u) ? ww : wz;
    const uint32_t sh = (t & 1u) << 4u;
    b0 = decode_affine8_pair_bf16x2((u0 >> sh) & 0xFFu, (u0 >> (sh + 8u)) & 0xFFu);
    b1 = decode_affine8_pair_bf16x2((u1 >> sh) & 0xFFu, (u1 >> (sh + 8u)) & 0xFFu);
}

static __device__ __forceinline__ void affine_fold_group(
    float& c0, float& c1, float& c2, float& c3,
    float gc0, float gc1, float gc2, float gc3,
    float sx_lo, float sx_hi,
    const __nv_bfloat16* __restrict__ sc_r0, const __nv_bfloat16* __restrict__ bi_r0,
    const __nv_bfloat16* __restrict__ sc_r1, const __nv_bfloat16* __restrict__ bi_r1,
    uint32_t grp, float k_off)
{
    const float sc0 = __bfloat162float(__ldg(&sc_r0[grp]));
    const float bi0 = fmaf(-k_off, sc0, __bfloat162float(__ldg(&bi_r0[grp])));
    const float sc1 = __bfloat162float(__ldg(&sc_r1[grp]));
    const float bi1 = fmaf(-k_off, sc1, __bfloat162float(__ldg(&bi_r1[grp])));
    c0 = fmaf(gc0, sc0, fmaf(sx_lo, bi0, c0));
    c1 = fmaf(gc1, sc1, fmaf(sx_lo, bi1, c1));
    c2 = fmaf(gc2, sc0, fmaf(sx_hi, bi0, c2));
    c3 = fmaf(gc3, sc1, fmaf(sx_hi, bi1, c3));
}

template <uint32_t KS>
static __device__ __forceinline__ void affine6_fetch_slice_256(
    uint4 v0, uint4 v1, uint4 v2, uint32_t g4,
    bool t_le2, bool t_le1, uint32_t sh0, uint32_t sh1,
    uint32_t& b0, uint32_t& b1)
{
    const uint32_t w0 = shfl_word48<KS * 3u + 0u>(v0, v1, v2, g4);
    const uint32_t w1 = shfl_word48<KS * 3u + 1u>(v0, v1, v2, g4);
    const uint32_t w2 = shfl_word48<KS * 3u + 2u>(v0, v1, v2, g4);
    unpack_affine6_slice_bf16x2(w0, w1, w2, t_le2, t_le1, sh0, sh1, b0, b1);
}

template <uint32_t SUB32>
static __device__ __forceinline__ void affine6_run_sub32(
    const uint16_t (&s_x)[16][264], uint4 v0, uint4 v1, uint4 v2,
    uint32_t g, uint32_t t, bool t_le2, bool t_le1, uint32_t sh0, uint32_t sh1,
    float& gc0, float& gc1, float& gc2, float& gc3)
{
    const uint32_t g4 = g << 2u;
    {
        constexpr uint32_t ks = SUB32 * 2u;
        constexpr uint32_t ko = ks * 16u;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u + 8u]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u + 8u]);
        uint32_t b0, b1;
        affine6_fetch_slice_256<ks>(v0, v1, v2, g4, t_le2, t_le1, sh0, sh1, b0, b1);
        mma_m16n8k16_bf16(gc0, gc1, gc2, gc3, a0, a1, a2, a3, b0, b1);
    }
    {
        constexpr uint32_t ks = SUB32 * 2u + 1u;
        constexpr uint32_t ko = ks * 16u;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u + 8u]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u + 8u]);
        uint32_t b0, b1;
        affine6_fetch_slice_256<ks>(v0, v1, v2, g4, t_le2, t_le1, sh0, sh1, b0, b1);
        mma_m16n8k16_bf16(gc0, gc1, gc2, gc3, a0, a1, a2, a3, b0, b1);
    }
}

template <uint32_t SUB32>
static __device__ __forceinline__ void affine6_run_sub32_gu(
    const uint16_t (&s_x)[16][264],
    uint4 v0g, uint4 v1g, uint4 v2g, uint4 v0u, uint4 v1u, uint4 v2u,
    uint32_t g, uint32_t t, bool t_le2, bool t_le1, uint32_t sh0, uint32_t sh1,
    float& gg0, float& gg1, float& gg2, float& gg3,
    float& gu0, float& gu1, float& gu2, float& gu3)
{
    const uint32_t g4 = g << 2u;
    {
        constexpr uint32_t ks = SUB32 * 2u;
        constexpr uint32_t ko = ks * 16u;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u + 8u]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u + 8u]);
        uint32_t b0, b1;
        affine6_fetch_slice_256<ks>(v0g, v1g, v2g, g4, t_le2, t_le1, sh0, sh1, b0, b1);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1);
        affine6_fetch_slice_256<ks>(v0u, v1u, v2u, g4, t_le2, t_le1, sh0, sh1, b0, b1);
        mma_m16n8k16_bf16(gu0, gu1, gu2, gu3, a0, a1, a2, a3, b0, b1);
    }
    {
        constexpr uint32_t ks = SUB32 * 2u + 1u;
        constexpr uint32_t ko = ks * 16u;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u + 8u]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u + 8u]);
        uint32_t b0, b1;
        affine6_fetch_slice_256<ks>(v0g, v1g, v2g, g4, t_le2, t_le1, sh0, sh1, b0, b1);
        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1);
        affine6_fetch_slice_256<ks>(v0u, v1u, v2u, g4, t_le2, t_le1, sh0, sh1, b0, b1);
        mma_m16n8k16_bf16(gu0, gu1, gu2, gu3, a0, a1, a2, a3, b0, b1);
    }
}

/* Unified 0-ULP M=1..16 HMMA.16816 Affine Linear (BITS in {4, 6, 8}, power-of-2 gs >= 32).
 * BN=32 per 4-warp CTA (1 m16n8 tile/warp, 100% 64B uint4 LPDDR5X bursts, 0 spills!).
 * Launch: grid = dim3((N + 31) / 32, (M + 15) / 16), block = 128. */
template <int BITS>
__global__ __launch_bounds__(128, 6) void k_fast_affine_linear_hmma(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const float*         __restrict__ x,
    float*               __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr)
{
    static_assert(BITS == 4 || BITS == 6 || BITS == 8, "BITS must be 4, 6, or 8");
    BE_PDL_ENTRY();

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;

    const uint32_t bn = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 16u;
    if (bn >= N || m0 >= M) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t m_cnt = min(16u, M - m0);
    const uint32_t gsh   = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr   = (K + gs - 1u) >> gsh;
    const bool is_gs32   = (gs == 32u);
    constexpr float kOff = (BITS == 4) ? 16.0f : ((BITS == 6) ? 64.0f : 0.0f);

    const uint32_t wrow0 = bn + warp * 8u;
    const uint32_t sr    = (wrow0 + g < N) ? (wrow0 + g) : (N - 1u);
    const uint32_t* wr   = w + static_cast<size_t>(sr) * wpr;

    const uint32_t col0 = wrow0 + t * 2u;
    const uint32_t col1 = col0 + 1u;
    const size_t sr0 = static_cast<size_t>((col0 < N) ? col0 : (N - 1u)) * gpr;
    const size_t sr1 = static_cast<size_t>((col1 < N) ? col1 : (N - 1u)) * gpr;
    const __nv_bfloat16* sc_p0 = scales + sr0; const __nv_bfloat16* bi_p0 = biases + sr0;
    const __nv_bfloat16* sc_p1 = scales + sr1; const __nv_bfloat16* bi_p1 = biases + sr1;

    const bool aligned_u4 = ((wpr & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    if constexpr (BITS == 6) {
        __shared__ __align__(16) uint16_t s_x[16][264];
        __shared__ float s_sx32[16][8];
        __shared__ float s_sx64[16][4];

        if (m_cnt < 16u) {
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t m = warp + r * 4u;
                if (m >= m_cnt) {
                    *reinterpret_cast<uint4*>(&s_x[m][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane < 8u) s_sx32[m][lane] = 0.0f;
                    if (lane < 4u) s_sx64[m][lane] = 0.0f;
                }
            }
        }

        const bool t_le2   = (t <= 2u);
        const bool t_le1   = (t <= 1u);
        const uint32_t sh0 = t_le2 ? (t * 12u) : 4u;
        const uint32_t sh1 = (t == 0u) ? 16u : ((t == 1u) ? 28u : ((t == 2u) ? 8u : 20u));

        for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
            load_x_tile_16x256_bf16_sums(s_x, s_sx32, s_sx64, x, m0, m_cnt, k0, K, warp, lane);
            uint4 v0, v1, v2;
            load_affine6_256_u4x3(wr, k0, wpr, t, aligned_u4 && (k0 + 256u <= K), v0, v1, v2);
            __syncthreads();

            float gc0 = 0.0f, gc1 = 0.0f, gc2 = 0.0f, gc3 = 0.0f;
            auto step_fold = [&](uint32_t sub32) {
                if (is_gs32) {
                    if (k0 + sub32 * 32u < K) {
                        affine_fold_group(c0, c1, c2, c3, gc0, gc1, gc2, gc3,
                                          s_sx32[g][sub32], s_sx32[g + 8u][sub32],
                                          sc_p0, bi_p0, sc_p1, bi_p1, (k0 + sub32 * 32u) >> gsh, kOff);
                    }
                    gc0 = gc1 = gc2 = gc3 = 0.0f;
                } else if ((sub32 & 1u) == 1u) {
                    const uint32_t kh = k0 + (sub32 & ~1u) * 32u;
                    if (kh < K) {
                        const uint32_t h = sub32 >> 1u;
                        affine_fold_group(c0, c1, c2, c3, gc0, gc1, gc2, gc3,
                                          s_sx64[g][h], s_sx64[g + 8u][h],
                                          sc_p0, bi_p0, sc_p1, bi_p1, kh >> gsh, kOff);
                    }
                    gc0 = gc1 = gc2 = gc3 = 0.0f;
                }
            };
            affine6_run_sub32<0u>(s_x, v0, v1, v2, g, t, t_le2, t_le1, sh0, sh1, gc0, gc1, gc2, gc3); step_fold(0u);
            affine6_run_sub32<1u>(s_x, v0, v1, v2, g, t, t_le2, t_le1, sh0, sh1, gc0, gc1, gc2, gc3); step_fold(1u);
            affine6_run_sub32<2u>(s_x, v0, v1, v2, g, t, t_le2, t_le1, sh0, sh1, gc0, gc1, gc2, gc3); step_fold(2u);
            affine6_run_sub32<3u>(s_x, v0, v1, v2, g, t, t_le2, t_le1, sh0, sh1, gc0, gc1, gc2, gc3); step_fold(3u);
            affine6_run_sub32<4u>(s_x, v0, v1, v2, g, t, t_le2, t_le1, sh0, sh1, gc0, gc1, gc2, gc3); step_fold(4u);
            affine6_run_sub32<5u>(s_x, v0, v1, v2, g, t, t_le2, t_le1, sh0, sh1, gc0, gc1, gc2, gc3); step_fold(5u);
            affine6_run_sub32<6u>(s_x, v0, v1, v2, g, t, t_le2, t_le1, sh0, sh1, gc0, gc1, gc2, gc3); step_fold(6u);
            affine6_run_sub32<7u>(s_x, v0, v1, v2, g, t, t_le2, t_le1, sh0, sh1, gc0, gc1, gc2, gc3); step_fold(7u);
            __syncthreads();
        }
    } else {
        __shared__ __align__(16) uint16_t s_x[16][136];
        __shared__ float s_sx32[16][4];
        __shared__ float s_sx64[16][2];

        if (m_cnt < 16u) {
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t m = warp + r * 4u;
                if (m >= m_cnt) {
                    *reinterpret_cast<uint2*>(&s_x[m][lane * 4u]) = make_uint2(0u, 0u);
                    if (lane < 4u) s_sx32[m][lane] = 0.0f;
                    if (lane < 2u) s_sx64[m][lane] = 0.0f;
                }
            }
        }

        const uint32_t sh8 = t << 3u;
        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
            load_x_tile_16x128_bf16_sums(s_x, s_sx32, s_sx64, x, m0, m_cnt, k0, K, warp, lane);
            const bool fast_v = aligned_u4 && (k0 + 128u <= K);
            uint4 w4a{}, w4b{};
            if constexpr (BITS == 4) {
                w4a = load_affine4_128_u4(wr, k0, wpr, t, fast_v);
            } else {
                load_affine8_128_u4x2(wr, k0, wpr, t, fast_v, w4a, w4b);
            }
            __syncthreads();

            float gc0 = 0.0f, gc1 = 0.0f, gc2 = 0.0f, gc3 = 0.0f;
            #pragma unroll
            for (uint32_t sub32 = 0u; sub32 < 4u; ++sub32) {
                #pragma unroll
                for (uint32_t s = 0u; s < 2u; ++s) {
                    const uint32_t ks = sub32 * 2u + s;
                    const uint32_t ko = ks * 16u;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u + 8u]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u + 8u]);
                    uint32_t b0, b1;
                    if constexpr (BITS == 4) {
                        const int src_lane = static_cast<int>((g << 2u) | sub32);
                        const uint32_t lo8 = __shfl_sync(0xffffffffu, (s == 0u) ? w4a.x : w4a.z, src_lane);
                        const uint32_t hi8 = __shfl_sync(0xffffffffu, (s == 0u) ? w4a.y : w4a.w, src_lane);
                        b0 = decode_affine4_byte_bf16x2((lo8 >> sh8) & 0xFFu);
                        b1 = decode_affine4_byte_bf16x2((hi8 >> sh8) & 0xFFu);
                    } else {
                        const int src_lane = static_cast<int>((g << 2u) | (ks & 3u));
                        unpack_affine8_slice_bf16x2((ks < 4u) ? w4a : w4b, t, src_lane, b0, b1);
                    }
                    mma_m16n8k16_bf16(gc0, gc1, gc2, gc3, a0, a1, a2, a3, b0, b1);
                }
                if (is_gs32) {
                    if (k0 + sub32 * 32u < K) {
                        affine_fold_group(c0, c1, c2, c3, gc0, gc1, gc2, gc3,
                                          s_sx32[g][sub32], s_sx32[g + 8u][sub32],
                                          sc_p0, bi_p0, sc_p1, bi_p1, (k0 + sub32 * 32u) >> gsh, kOff);
                    }
                    gc0 = gc1 = gc2 = gc3 = 0.0f;
                } else if ((sub32 & 1u) == 1u) {
                    const uint32_t kh = k0 + (sub32 & ~1u) * 32u;
                    if (kh < K) {
                        const uint32_t h = sub32 >> 1u;
                        affine_fold_group(c0, c1, c2, c3, gc0, gc1, gc2, gc3,
                                          s_sx64[g][h], s_sx64[g + 8u][h],
                                          sc_p0, bi_p0, sc_p1, bi_p1, kh >> gsh, kOff);
                    }
                    gc0 = gc1 = gc2 = gc3 = 0.0f;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t rm0 = m0 + g;
    const uint32_t rm1 = m0 + g + 8u;
    if (rm0 < M) {
        if (col0 < N) y[static_cast<size_t>(rm0) * N + col0] = c0;
        if (col1 < N) y[static_cast<size_t>(rm0) * N + col1] = c1;
    }
    if (rm1 < M) {
        if (col0 < N) y[static_cast<size_t>(rm1) * N + col0] = c2;
        if (col1 < N) y[static_cast<size_t>(rm1) * N + col1] = c3;
    }
    BE_PDL_TAIL();
}

/* Unified 0-ULP M=1..16 HMMA.16816 Affine Fused Gate + Up + SwiGLU/GeGLU/ClampedSwiGLU.
 * BN=32 per 4-warp CTA (each warp computes Gate & Up for 8 output cols, 0 spills across 4/6/8-bit!).
 * Launch: grid = dim3((N + 31) / 32, (M + 15) / 16), block = 128. */
template <int BITS>
__global__ __launch_bounds__(128, (BITS == 4 ? 6 : 4)) void k_fast_affine_fused_gu_swiglu_hmma(
    const uint32_t*      __restrict__ wg,
    const __nv_bfloat16* __restrict__ sg,
    const __nv_bfloat16* __restrict__ bg,
    const uint32_t*      __restrict__ wu,
    const __nv_bfloat16* __restrict__ su,
    const __nv_bfloat16* __restrict__ bu,
    const float*         __restrict__ x,
    float*               __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr,
    uint32_t act_kind, float clamp_limit)
{
    static_assert(BITS == 4 || BITS == 6 || BITS == 8, "BITS must be 4, 6, or 8");
    BE_PDL_ENTRY();

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;

    const uint32_t bn = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 16u;
    if (bn >= N || m0 >= M) {
        BE_PDL_TAIL();
        return;
    }

    const uint32_t m_cnt = min(16u, M - m0);
    const uint32_t gsh   = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr   = (K + gs - 1u) >> gsh;
    const bool is_gs32   = (gs == 32u);
    constexpr float kOff = (BITS == 4) ? 16.0f : ((BITS == 6) ? 64.0f : 0.0f);

    const uint32_t wrow0 = bn + warp * 8u;
    const uint32_t sr    = (wrow0 + g < N) ? (wrow0 + g) : (N - 1u);
    const uint32_t* wgr  = wg + static_cast<size_t>(sr) * wpr;
    const uint32_t* wur  = wu + static_cast<size_t>(sr) * wpr;

    const uint32_t col0 = wrow0 + t * 2u;
    const uint32_t col1 = col0 + 1u;
    const size_t sr0 = static_cast<size_t>((col0 < N) ? col0 : (N - 1u)) * gpr;
    const size_t sr1 = static_cast<size_t>((col1 < N) ? col1 : (N - 1u)) * gpr;
    const __nv_bfloat16* sg_p0 = sg + sr0; const __nv_bfloat16* bg_p0 = bg + sr0;
    const __nv_bfloat16* sg_p1 = sg + sr1; const __nv_bfloat16* bg_p1 = bg + sr1;
    const __nv_bfloat16* su_p0 = su + sr0; const __nv_bfloat16* bu_p0 = bu + sr0;
    const __nv_bfloat16* su_p1 = su + sr1; const __nv_bfloat16* bu_p1 = bu + sr1;

    const bool aligned_u4 = ((wpr & 3u) == 0u)
                         && ((reinterpret_cast<uintptr_t>(wg) & 15ULL) == 0ULL)
                         && ((reinterpret_cast<uintptr_t>(wu) & 15ULL) == 0ULL);

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    if constexpr (BITS == 6) {
        __shared__ __align__(16) uint16_t s_x[16][264];
        __shared__ float s_sx32[16][8];
        __shared__ float s_sx64[16][4];

        if (m_cnt < 16u) {
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t m = warp + r * 4u;
                if (m >= m_cnt) {
                    *reinterpret_cast<uint4*>(&s_x[m][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane < 8u) s_sx32[m][lane] = 0.0f;
                    if (lane < 4u) s_sx64[m][lane] = 0.0f;
                }
            }
        }

        const bool t_le2   = (t <= 2u);
        const bool t_le1   = (t <= 1u);
        const uint32_t sh0 = t_le2 ? (t * 12u) : 4u;
        const uint32_t sh1 = (t == 0u) ? 16u : ((t == 1u) ? 28u : ((t == 2u) ? 8u : 20u));

        for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
            load_x_tile_16x256_bf16_sums(s_x, s_sx32, s_sx64, x, m0, m_cnt, k0, K, warp, lane);
            const bool fu = aligned_u4 && (k0 + 256u <= K);
            uint4 v0g, v1g, v2g, v0u, v1u, v2u;
            load_affine6_256_u4x3(wgr, k0, wpr, t, fu, v0g, v1g, v2g);
            load_affine6_256_u4x3(wur, k0, wpr, t, fu, v0u, v1u, v2u);
            __syncthreads();

            float gg0 = 0.0f, gg1 = 0.0f, gg2 = 0.0f, gg3 = 0.0f;
            float gu0 = 0.0f, gu1 = 0.0f, gu2 = 0.0f, gu3 = 0.0f;
            auto step_fold = [&](uint32_t sub32) {
                if (is_gs32) {
                    if (k0 + sub32 * 32u < K) {
                        const uint32_t grp = (k0 + sub32 * 32u) >> gsh;
                        const float sl = s_sx32[g][sub32], sh = s_sx32[g + 8u][sub32];
                        affine_fold_group(cg0, cg1, cg2, cg3, gg0, gg1, gg2, gg3, sl, sh, sg_p0, bg_p0, sg_p1, bg_p1, grp, kOff);
                        affine_fold_group(cu0, cu1, cu2, cu3, gu0, gu1, gu2, gu3, sl, sh, su_p0, bu_p0, su_p1, bu_p1, grp, kOff);
                    }
                    gg0 = gg1 = gg2 = gg3 = 0.0f; gu0 = gu1 = gu2 = gu3 = 0.0f;
                } else if ((sub32 & 1u) == 1u) {
                    const uint32_t kh = k0 + (sub32 & ~1u) * 32u;
                    if (kh < K) {
                        const uint32_t h = sub32 >> 1u, grp = kh >> gsh;
                        const float sl = s_sx64[g][h], sh = s_sx64[g + 8u][h];
                        affine_fold_group(cg0, cg1, cg2, cg3, gg0, gg1, gg2, gg3, sl, sh, sg_p0, bg_p0, sg_p1, bg_p1, grp, kOff);
                        affine_fold_group(cu0, cu1, cu2, cu3, gu0, gu1, gu2, gu3, sl, sh, su_p0, bu_p0, su_p1, bu_p1, grp, kOff);
                    }
                    gg0 = gg1 = gg2 = gg3 = 0.0f; gu0 = gu1 = gu2 = gu3 = 0.0f;
                }
            };
            affine6_run_sub32_gu<0u>(s_x, v0g, v1g, v2g, v0u, v1u, v2u, g, t, t_le2, t_le1, sh0, sh1, gg0, gg1, gg2, gg3, gu0, gu1, gu2, gu3); step_fold(0u);
            affine6_run_sub32_gu<1u>(s_x, v0g, v1g, v2g, v0u, v1u, v2u, g, t, t_le2, t_le1, sh0, sh1, gg0, gg1, gg2, gg3, gu0, gu1, gu2, gu3); step_fold(1u);
            affine6_run_sub32_gu<2u>(s_x, v0g, v1g, v2g, v0u, v1u, v2u, g, t, t_le2, t_le1, sh0, sh1, gg0, gg1, gg2, gg3, gu0, gu1, gu2, gu3); step_fold(2u);
            affine6_run_sub32_gu<3u>(s_x, v0g, v1g, v2g, v0u, v1u, v2u, g, t, t_le2, t_le1, sh0, sh1, gg0, gg1, gg2, gg3, gu0, gu1, gu2, gu3); step_fold(3u);
            affine6_run_sub32_gu<4u>(s_x, v0g, v1g, v2g, v0u, v1u, v2u, g, t, t_le2, t_le1, sh0, sh1, gg0, gg1, gg2, gg3, gu0, gu1, gu2, gu3); step_fold(4u);
            affine6_run_sub32_gu<5u>(s_x, v0g, v1g, v2g, v0u, v1u, v2u, g, t, t_le2, t_le1, sh0, sh1, gg0, gg1, gg2, gg3, gu0, gu1, gu2, gu3); step_fold(5u);
            affine6_run_sub32_gu<6u>(s_x, v0g, v1g, v2g, v0u, v1u, v2u, g, t, t_le2, t_le1, sh0, sh1, gg0, gg1, gg2, gg3, gu0, gu1, gu2, gu3); step_fold(6u);
            affine6_run_sub32_gu<7u>(s_x, v0g, v1g, v2g, v0u, v1u, v2u, g, t, t_le2, t_le1, sh0, sh1, gg0, gg1, gg2, gg3, gu0, gu1, gu2, gu3); step_fold(7u);
            __syncthreads();
        }
    } else {
        __shared__ __align__(16) uint16_t s_x[16][136];
        __shared__ float s_sx32[16][4];
        __shared__ float s_sx64[16][2];

        if (m_cnt < 16u) {
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t m = warp + r * 4u;
                if (m >= m_cnt) {
                    *reinterpret_cast<uint2*>(&s_x[m][lane * 4u]) = make_uint2(0u, 0u);
                    if (lane < 4u) s_sx32[m][lane] = 0.0f;
                    if (lane < 2u) s_sx64[m][lane] = 0.0f;
                }
            }
        }

        const uint32_t sh8 = t << 3u;
        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
            load_x_tile_16x128_bf16_sums(s_x, s_sx32, s_sx64, x, m0, m_cnt, k0, K, warp, lane);
            const bool fast_v = aligned_u4 && (k0 + 128u <= K);
            uint4 w4ag{}, w4bg{}, w4au{}, w4bu{};
            if constexpr (BITS == 4) {
                w4ag = load_affine4_128_u4(wgr, k0, wpr, t, fast_v);
                w4au = load_affine4_128_u4(wur, k0, wpr, t, fast_v);
            } else {
                load_affine8_128_u4x2(wgr, k0, wpr, t, fast_v, w4ag, w4bg);
                load_affine8_128_u4x2(wur, k0, wpr, t, fast_v, w4au, w4bu);
            }
            __syncthreads();

            float gg0 = 0.0f, gg1 = 0.0f, gg2 = 0.0f, gg3 = 0.0f;
            float gu0 = 0.0f, gu1 = 0.0f, gu2 = 0.0f, gu3 = 0.0f;
            #pragma unroll
            for (uint32_t sub32 = 0u; sub32 < 4u; ++sub32) {
                #pragma unroll
                for (uint32_t s = 0u; s < 2u; ++s) {
                    const uint32_t ks = sub32 * 2u + s;
                    const uint32_t ko = ks * 16u;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + t * 2u + 8u]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8u][ko + t * 2u + 8u]);
                    uint32_t b0, b1;
                    if constexpr (BITS == 4) {
                        const int src_lane = static_cast<int>((g << 2u) | sub32);
                        const uint32_t lo8g = __shfl_sync(0xffffffffu, (s == 0u) ? w4ag.x : w4ag.z, src_lane);
                        const uint32_t hi8g = __shfl_sync(0xffffffffu, (s == 0u) ? w4ag.y : w4ag.w, src_lane);
                        b0 = decode_affine4_byte_bf16x2((lo8g >> sh8) & 0xFFu);
                        b1 = decode_affine4_byte_bf16x2((hi8g >> sh8) & 0xFFu);
                        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1);

                        const uint32_t lo8u = __shfl_sync(0xffffffffu, (s == 0u) ? w4au.x : w4au.z, src_lane);
                        const uint32_t hi8u = __shfl_sync(0xffffffffu, (s == 0u) ? w4au.y : w4au.w, src_lane);
                        b0 = decode_affine4_byte_bf16x2((lo8u >> sh8) & 0xFFu);
                        b1 = decode_affine4_byte_bf16x2((hi8u >> sh8) & 0xFFu);
                        mma_m16n8k16_bf16(gu0, gu1, gu2, gu3, a0, a1, a2, a3, b0, b1);
                    } else {
                        const int src_lane = static_cast<int>((g << 2u) | (ks & 3u));
                        unpack_affine8_slice_bf16x2((ks < 4u) ? w4ag : w4bg, t, src_lane, b0, b1);
                        mma_m16n8k16_bf16(gg0, gg1, gg2, gg3, a0, a1, a2, a3, b0, b1);
                        unpack_affine8_slice_bf16x2((ks < 4u) ? w4au : w4bu, t, src_lane, b0, b1);
                        mma_m16n8k16_bf16(gu0, gu1, gu2, gu3, a0, a1, a2, a3, b0, b1);
                    }
                }
                if (is_gs32) {
                    if (k0 + sub32 * 32u < K) {
                        const uint32_t grp = (k0 + sub32 * 32u) >> gsh;
                        const float sl = s_sx32[g][sub32], sh = s_sx32[g + 8u][sub32];
                        affine_fold_group(cg0, cg1, cg2, cg3, gg0, gg1, gg2, gg3, sl, sh, sg_p0, bg_p0, sg_p1, bg_p1, grp, kOff);
                        affine_fold_group(cu0, cu1, cu2, cu3, gu0, gu1, gu2, gu3, sl, sh, su_p0, bu_p0, su_p1, bu_p1, grp, kOff);
                    }
                    gg0 = gg1 = gg2 = gg3 = 0.0f; gu0 = gu1 = gu2 = gu3 = 0.0f;
                } else if ((sub32 & 1u) == 1u) {
                    const uint32_t kh = k0 + (sub32 & ~1u) * 32u;
                    if (kh < K) {
                        const uint32_t h = sub32 >> 1u, grp = kh >> gsh;
                        const float sl = s_sx64[g][h], sh = s_sx64[g + 8u][h];
                        affine_fold_group(cg0, cg1, cg2, cg3, gg0, gg1, gg2, gg3, sl, sh, sg_p0, bg_p0, sg_p1, bg_p1, grp, kOff);
                        affine_fold_group(cu0, cu1, cu2, cu3, gu0, gu1, gu2, gu3, sl, sh, su_p0, bu_p0, su_p1, bu_p1, grp, kOff);
                    }
                    gg0 = gg1 = gg2 = gg3 = 0.0f; gu0 = gu1 = gu2 = gu3 = 0.0f;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t rm0 = m0 + g;
    const uint32_t rm1 = m0 + g + 8u;
    if (rm0 < M) {
        if (col0 < N) act_out[static_cast<size_t>(rm0) * N + col0] = fast_mlp_act(cg0, cu0, act_kind, clamp_limit);
        if (col1 < N) act_out[static_cast<size_t>(rm0) * N + col1] = fast_mlp_act(cg1, cu1, act_kind, clamp_limit);
    }
    if (rm1 < M) {
        if (col0 < N) act_out[static_cast<size_t>(rm1) * N + col0] = fast_mlp_act(cg2, cu2, act_kind, clamp_limit);
        if (col1 < N) act_out[static_cast<size_t>(rm1) * N + col1] = fast_mlp_act(cg3, cu3, act_kind, clamp_limit);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 3. 0-ULP 16-Band Progressive 4+2-Bit Certified Shortlist LM Head (SparkCertifiedLmHead)
 * ============================================================================ */

enum CertTargetKind : uint32_t {
    CERT_TARGET_NONE   = 0u,
    CERT_TARGET_BF16   = 1u,
    CERT_TARGET_AFFINE = 2u,
};

static __device__ __forceinline__ float cert_target_weight_f32(
    uint32_t target_kind,
    const void*          __restrict__ d_w,
    const __nv_bfloat16* __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    uint32_t row, uint32_t k, uint32_t K, uint32_t bits, uint32_t gsh, uint32_t gpr, uint32_t wpr)
{
    if (target_kind == CERT_TARGET_BF16) {
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(d_w);
        return __bfloat162float(__ldg(&wp[static_cast<size_t>(row) * K + k]));
    }
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(d_w) + static_cast<size_t>(row) * wpr;
    const uint32_t bit = k * bits;
    const uint32_t wi  = bit >> 5u;
    const uint32_t sh  = bit & 31u;
    const uint32_t mask = (1u << bits) - 1u;
    uint32_t q = __ldg(&wr[wi]) >> sh;
    if (sh + bits > 32u) q |= __ldg(&wr[wi + 1u]) << (32u - sh);
    q &= mask;
    const uint32_t g = k >> gsh;
    const size_t sg_idx = static_cast<size_t>(row) * gpr + g;
    return fmaf(static_cast<float>(q), __bfloat162float(__ldg(&d_s[sg_idx])), __bfloat162float(__ldg(&d_b[sg_idx])));
}

/* Exact warp-level dot product of a single target LM head row against FP32 x[K] */
static __device__ __forceinline__ float cert_exact_row_dot_warp(
    uint32_t target_kind,
    const void*          __restrict__ d_w,
    const __nv_bfloat16* __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    const float*         __restrict__ xr,
    uint32_t row, uint32_t K, uint32_t bits, uint32_t gsh, uint32_t gpr, uint32_t wpr,
    uint32_t lane)
{
    float acc = 0.0f;
    if (target_kind == CERT_TARGET_BF16) {
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(d_w) + static_cast<size_t>(row) * K;
        const uint32_t k8 = K >> 3u;
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const bool x_al16 = ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);
        if (x_al16) {
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
                const uint4  v  = load_u4_l1_noalloc(w4, c8);
                const float4 a0 = __ldg(&x4[c8 * 2u + 0u]);
                const float4 a1 = __ldg(&x4[c8 * 2u + 1u]);
                acc = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16), a0.x, acc);
                acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u),     a0.y, acc);
                acc = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16), a0.z, acc);
                acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u),     a0.w, acc);
                acc = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16), a1.x, acc);
                acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u),     a1.y, acc);
                acc = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16), a1.z, acc);
                acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u),     a1.w, acc);
            }
        } else {
            for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
                const uint4 v = load_u4_l1_noalloc(w4, c8);
                const uint32_t base = c8 << 3u;
                acc = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16), xr[base + 0u], acc);
                acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u),     xr[base + 1u], acc);
                acc = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16), xr[base + 2u], acc);
                acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u),     xr[base + 3u], acc);
                acc = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16), xr[base + 4u], acc);
                acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u),     xr[base + 5u], acc);
                acc = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16), xr[base + 6u], acc);
                acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u),     xr[base + 7u], acc);
            }
        }
        return warp_reduce_sum(acc);
    }

    const uint32_t* wr = reinterpret_cast<const uint32_t*>(d_w) + static_cast<size_t>(row) * wpr;
    const __nv_bfloat16* sr = d_s + static_cast<size_t>(row) * gpr;
    const __nv_bfloat16* br = d_b + static_cast<size_t>(row) * gpr;
    if (bits == 4u && (K & 31u) == 0u && gsh >= 5u && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
        const uint32_t n4 = K >> 5u;
        const uint4* w4p = reinterpret_cast<const uint4*>(wr);
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            const uint4 w4 = load_u4_l1_noalloc(w4p, i4);
            const uint32_t c0 = i4 << 5u;
            const uint32_t grp = c0 >> gsh;
            const float sc = __bfloat162float(__ldg(&sr[grp]));
            const float bi = __bfloat162float(__ldg(&br[grp]));
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float qx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t wd = (k == 0) ? w4.x : (k == 1) ? w4.y : (k == 2) ? w4.z : w4.w;
                const float4 a0 = __ldg(&x4[k * 2 + 0]);
                const float4 a1 = __ldg(&x4[k * 2 + 1]);
                sx += (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
                qx = fmaf(static_cast<float>( wd        & 15u), a0.x, qx);
                qx = fmaf(static_cast<float>((wd >>  4) & 15u), a0.y, qx);
                qx = fmaf(static_cast<float>((wd >>  8) & 15u), a0.z, qx);
                qx = fmaf(static_cast<float>((wd >> 12) & 15u), a0.w, qx);
                qx = fmaf(static_cast<float>((wd >> 16) & 15u), a1.x, qx);
                qx = fmaf(static_cast<float>((wd >> 20) & 15u), a1.y, qx);
                qx = fmaf(static_cast<float>((wd >> 24) & 15u), a1.z, qx);
                qx = fmaf(static_cast<float>((wd >> 28) & 15u), a1.w, qx);
            }
            acc = fmaf(qx, sc, fmaf(sx, bi, acc));
        }
    } else if (bits == 8u && (K & 15u) == 0u && gsh >= 4u && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
        const uint32_t n4 = K >> 4u;
        const uint4* w4p = reinterpret_cast<const uint4*>(wr);
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            const uint4 w4 = load_u4_l1_noalloc(w4p, i4);
            const uint32_t c0 = i4 << 4u;
            const uint32_t grp = c0 >> gsh;
            const float sc = __bfloat162float(__ldg(&sr[grp]));
            const float bi = __bfloat162float(__ldg(&br[grp]));
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float qx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t wd = (k == 0) ? w4.x : (k == 1) ? w4.y : (k == 2) ? w4.z : w4.w;
                const float4 a = __ldg(&x4[k]);
                sx += (a.x + a.y) + (a.z + a.w);
                qx = fmaf(static_cast<float>( wd        & 255u), a.x, qx);
                qx = fmaf(static_cast<float>((wd >>  8) & 255u), a.y, qx);
                qx = fmaf(static_cast<float>((wd >> 16) & 255u), a.z, qx);
                qx = fmaf(static_cast<float>((wd >> 24) & 255u), a.w, qx);
            }
            acc = fmaf(qx, sc, fmaf(sx, bi, acc));
        }
    } else if (bits == 6u && (K & 15u) == 0u && gsh >= 4u) {
        const uint32_t ng = K >> 4u;
        for (uint32_t ig = lane; ig < ng; ig += 32u) {
            const uint32_t w0 = load_u32_l1_noalloc(wr, ig * 3u + 0u);
            const uint32_t w1 = load_u32_l1_noalloc(wr, ig * 3u + 1u);
            const uint32_t w2 = load_u32_l1_noalloc(wr, ig * 3u + 2u);
            const uint32_t c0 = ig << 4u;
            const uint32_t grp = c0 >> gsh;
            const float sc = __bfloat162float(__ldg(&sr[grp]));
            const float bi = __bfloat162float(__ldg(&br[grp]));
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            const float4 a0 = __ldg(&x4[0]), a1 = __ldg(&x4[1]), a2 = __ldg(&x4[2]), a3 = __ldg(&x4[3]);
            const float sx = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                             (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
            float qx = 0.0f;
            qx = fmaf(static_cast<float>( w0        & 63u), a0.x, qx);
            qx = fmaf(static_cast<float>((w0 >>  6) & 63u), a0.y, qx);
            qx = fmaf(static_cast<float>((w0 >> 12) & 63u), a0.z, qx);
            qx = fmaf(static_cast<float>((w0 >> 18) & 63u), a0.w, qx);
            qx = fmaf(static_cast<float>((w0 >> 24) & 63u), a1.x, qx);
            qx = fmaf(static_cast<float>((w0 >> 30) | ((w1 & 15u) << 2)), a1.y, qx);
            qx = fmaf(static_cast<float>((w1 >>  4) & 63u), a1.z, qx);
            qx = fmaf(static_cast<float>((w1 >> 10) & 63u), a1.w, qx);
            qx = fmaf(static_cast<float>((w1 >> 16) & 63u), a2.x, qx);
            qx = fmaf(static_cast<float>((w1 >> 22) & 63u), a2.y, qx);
            qx = fmaf(static_cast<float>((w1 >> 28) | ((w2 &  3u) << 4)), a2.z, qx);
            qx = fmaf(static_cast<float>((w2 >>  2) & 63u), a2.w, qx);
            qx = fmaf(static_cast<float>((w2 >>  8) & 63u), a3.x, qx);
            qx = fmaf(static_cast<float>((w2 >> 14) & 63u), a3.y, qx);
            qx = fmaf(static_cast<float>((w2 >> 20) & 63u), a3.z, qx);
            qx = fmaf(static_cast<float>((w2 >> 26) & 63u), a3.w, qx);
            acc = fmaf(qx, sc, fmaf(sx, bi, acc));
        }
    } else {
        for (uint32_t c = lane; c < K; c += 32u) {
            const float wv = cert_target_weight_f32(target_kind, d_w, d_s, d_b, row, c, K, bits, gsh, gpr, wpr);
            acc = fmaf(wv, xr[c], acc);
        }
    }
    return warp_reduce_sum(acc);
}

/* Vectorized load-time GPU progressive 4+2-bit asymmetric shadow builder (16-band L2 norms):
 * Each group of 32 weights is quantized to asymmetric 6-bit q6 in [0..63] with __half2(sw6, bw):
 *   - w_q6 = bw + sw6 * (4 * q4 + q2)
 *   - w_q4 = bw + sw6 * (4 * q4 + 1.5)  (centered 4-bit MSB approximation for Stage 1 DP4A)
 *   - d_w_q4[V, K/8]:  4 MSBs (q4 in 0..15), identical 16B/group layout for Stage 1
 *   - d_w_q2[V, K/16]: 2 LSBs (q2 in 0..3), interleaved to match d_x_q8 directly via 1 LDG.64 + 8 DP4As
 *   - d_w_sb[V, K/32]: __half2(sw6, bw)
 *   - d_err4_l2[V, 16], d_err6_l2[V, 16], d_w_l2[V, 16]: 16-band L2 norms rounded UP to FP16
 * Launch: grid = (V + 7) / 8, block = 256. */
template <int MODE>
__global__ __launch_bounds__(256, 4) void k_cert_build_shadow(
    const void*          __restrict__ d_w,
    const __nv_bfloat16* __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    uint32_t*            __restrict__ d_w_q4,    /* [V, K / 8] */
    uint32_t*            __restrict__ d_w_q2,    /* [V, K / 16] */
    __half2*             __restrict__ d_w_sc,    /* [V, K / 32] = (sw6, bw) */
    __half*              __restrict__ d_err4_l2, /* [V, 16] rounded UP */
    __half*              __restrict__ d_err6_l2, /* [V, 16] rounded UP */
    __half*              __restrict__ d_w_l2,    /* [V, 16] rounded UP */
    uint32_t V, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;

    if (row < V) {
        const uint32_t n_g32 = K >> 5u;
        const uint32_t gsh   = (gs > 0u) ? static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1) : 5u;
        const uint32_t gpr   = (gs > 0u) ? ((K + gs - 1u) >> gsh) : n_g32;

        uint32_t* q4_u32_row = d_w_q4 + static_cast<size_t>(row) * (n_g32 * 4u);
        uint32_t* q2_u32_row = d_w_q2 + static_cast<size_t>(row) * (n_g32 * 2u);
        __half2*  sb_row     = d_w_sc + static_cast<size_t>(row) * n_g32;

        const uint32_t grp_sub = lane >> 2u; /* 0..7 (8 groups processed in parallel) */
        const uint32_t t       = lane & 3u;  /* 0..3 (8 consecutive weights per lane) */

        const uint4*         bf16_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(d_w) + static_cast<size_t>(row) * K);
        const uint32_t*      aff_u32 = reinterpret_cast<const uint32_t*>(d_w) + static_cast<size_t>(row) * wpr;
        const uint2*         aff_u2  = reinterpret_cast<const uint2*>(aff_u32);
        const __nv_bfloat16* sr_row  = d_s ? (d_s + static_cast<size_t>(row) * gpr) : nullptr;
        const __nv_bfloat16* br_row  = d_b ? (d_b + static_cast<size_t>(row) * gpr) : nullptr;

        auto load8 = [&](uint32_t g, float& w0, float& w1, float& w2, float& w3,
                         float& w4, float& w5, float& w6, float& w7) {
            const uint32_t idx8 = (g << 2u) + t;
            if constexpr (MODE == 0) {
                const uint4 v = load_u4_l1_noalloc(bf16_u4, idx8);
                w0 = __uint_as_float((v.x & 0xFFFFu) << 16);
                w1 = __uint_as_float(v.x & 0xFFFF0000u);
                w2 = __uint_as_float((v.y & 0xFFFFu) << 16);
                w3 = __uint_as_float(v.y & 0xFFFF0000u);
                w4 = __uint_as_float((v.z & 0xFFFFu) << 16);
                w5 = __uint_as_float(v.z & 0xFFFF0000u);
                w6 = __uint_as_float((v.w & 0xFFFFu) << 16);
                w7 = __uint_as_float(v.w & 0xFFFF0000u);
            } else if constexpr (MODE == 1) {
                const uint32_t wd = load_u32_l1_noalloc(aff_u32, idx8);
                const uint32_t agrp = (idx8 << 3u) >> gsh;
                const float sc = __bfloat162float(__ldg(&sr_row[agrp]));
                const float bi = __bfloat162float(__ldg(&br_row[agrp]));
                w0 = fmaf(static_cast<float>( wd        & 15u), sc, bi);
                w1 = fmaf(static_cast<float>((wd >>  4) & 15u), sc, bi);
                w2 = fmaf(static_cast<float>((wd >>  8) & 15u), sc, bi);
                w3 = fmaf(static_cast<float>((wd >> 12) & 15u), sc, bi);
                w4 = fmaf(static_cast<float>((wd >> 16) & 15u), sc, bi);
                w5 = fmaf(static_cast<float>((wd >> 20) & 15u), sc, bi);
                w6 = fmaf(static_cast<float>((wd >> 24) & 15u), sc, bi);
                w7 = fmaf(static_cast<float>((wd >> 28) & 15u), sc, bi);
            } else if constexpr (MODE == 2) {
                const uint32_t bit0 = idx8 * 48u;
                const uint32_t wi   = bit0 >> 5u;
                const uint32_t lo_w = __ldg(&aff_u32[wi]);
                const uint32_t hi_w = __ldg(&aff_u32[wi + 1u]);
                const uint32_t agrp = (idx8 << 3u) >> gsh;
                const float sc = __bfloat162float(__ldg(&sr_row[agrp]));
                const float bi = __bfloat162float(__ldg(&br_row[agrp]));
                if ((t & 1u) == 0u) {
                    w0 = fmaf(static_cast<float>( lo_w        & 63u), sc, bi);
                    w1 = fmaf(static_cast<float>((lo_w >>  6) & 63u), sc, bi);
                    w2 = fmaf(static_cast<float>((lo_w >> 12) & 63u), sc, bi);
                    w3 = fmaf(static_cast<float>((lo_w >> 18) & 63u), sc, bi);
                    w4 = fmaf(static_cast<float>((lo_w >> 24) & 63u), sc, bi);
                    w5 = fmaf(static_cast<float>((lo_w >> 30) | ((hi_w & 15u) << 2)), sc, bi);
                    w6 = fmaf(static_cast<float>((hi_w >>  4) & 63u), sc, bi);
                    w7 = fmaf(static_cast<float>((hi_w >> 10) & 63u), sc, bi);
                } else {
                    w0 = fmaf(static_cast<float>((lo_w >> 16) & 63u), sc, bi);
                    w1 = fmaf(static_cast<float>((lo_w >> 22) & 63u), sc, bi);
                    w2 = fmaf(static_cast<float>((lo_w >> 28) | ((hi_w & 3u) << 4)), sc, bi);
                    w3 = fmaf(static_cast<float>((hi_w >>  2) & 63u), sc, bi);
                    w4 = fmaf(static_cast<float>((hi_w >>  8) & 63u), sc, bi);
                    w5 = fmaf(static_cast<float>((hi_w >> 14) & 63u), sc, bi);
                    w6 = fmaf(static_cast<float>((hi_w >> 20) & 63u), sc, bi);
                    w7 = fmaf(static_cast<float>((hi_w >> 26) & 63u), sc, bi);
                }
            } else if constexpr (MODE == 3) {
                const uint2 wd = load_u2_l1_noalloc(aff_u2, idx8);
                const uint32_t agrp = (idx8 << 3u) >> gsh;
                const float sc = __bfloat162float(__ldg(&sr_row[agrp]));
                const float bi = __bfloat162float(__ldg(&br_row[agrp]));
                w0 = fmaf(static_cast<float>( wd.x        & 255u), sc, bi);
                w1 = fmaf(static_cast<float>((wd.x >>  8) & 255u), sc, bi);
                w2 = fmaf(static_cast<float>((wd.x >> 16) & 255u), sc, bi);
                w3 = fmaf(static_cast<float>((wd.x >> 24) & 255u), sc, bi);
                w4 = fmaf(static_cast<float>( wd.y        & 255u), sc, bi);
                w5 = fmaf(static_cast<float>((wd.y >>  8) & 255u), sc, bi);
                w6 = fmaf(static_cast<float>((wd.y >> 16) & 255u), sc, bi);
                w7 = fmaf(static_cast<float>((wd.y >> 24) & 255u), sc, bi);
            } else {
                const uint32_t k0 = idx8 << 3u;
                w0 = cert_target_weight_f32(CERT_TARGET_AFFINE, d_w, d_s, d_b, row, k0 + 0u, K, bits, gsh, gpr, wpr);
                w1 = cert_target_weight_f32(CERT_TARGET_AFFINE, d_w, d_s, d_b, row, k0 + 1u, K, bits, gsh, gpr, wpr);
                w2 = cert_target_weight_f32(CERT_TARGET_AFFINE, d_w, d_s, d_b, row, k0 + 2u, K, bits, gsh, gpr, wpr);
                w3 = cert_target_weight_f32(CERT_TARGET_AFFINE, d_w, d_s, d_b, row, k0 + 3u, K, bits, gsh, gpr, wpr);
                w4 = cert_target_weight_f32(CERT_TARGET_AFFINE, d_w, d_s, d_b, row, k0 + 4u, K, bits, gsh, gpr, wpr);
                w5 = cert_target_weight_f32(CERT_TARGET_AFFINE, d_w, d_s, d_b, row, k0 + 5u, K, bits, gsh, gpr, wpr);
                w6 = cert_target_weight_f32(CERT_TARGET_AFFINE, d_w, d_s, d_b, row, k0 + 6u, K, bits, gsh, gpr, wpr);
                w7 = cert_target_weight_f32(CERT_TARGET_AFFINE, d_w, d_s, d_b, row, k0 + 7u, K, bits, gsh, gpr, wpr);
            }
        };

        auto quant_store_group = [&](uint32_t g, uint32_t g0, uint32_t g_lim, bool active,
                                     float w0, float w1, float w2, float w3,
                                     float w4, float w5, float w6, float w7,
                                     float& loc_e4, float& loc_e6, float& loc_w, float& loc_wq) {
            float wmin = active ? fminf(fminf(fminf(w0, w1), fminf(w2, w3)), fminf(fminf(w4, w5), fminf(w6, w7))) : 0.0f;
            float wmax = active ? fmaxf(fmaxf(fmaxf(w0, w1), fmaxf(w2, w3)), fmaxf(fmaxf(w4, w5), fmaxf(w6, w7))) : 0.0f;
            wmin = fminf(wmin, __shfl_xor_sync(0xffffffffu, wmin, 1));
            wmin = fminf(wmin, __shfl_xor_sync(0xffffffffu, wmin, 2));
            wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, 1));
            wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, 2));

            const __half bw_h = __float2half_rn(wmin);
            const float  bw   = __half2float(bw_h);
            const float  span = fmaxf(wmax - bw, 0.0f);
            const __half sw_h = (span > 0.0f) ? __float2half_rn(span * (1.0f / 63.0f)) : __float2half_rn(0.0f);
            const float  sw6  = __half2float(sw_h);
            const float  inv_sw6 = (sw6 > 0.0f) ? (1.0f / sw6) : 0.0f;
            const float  b4   = fmaf(1.5f, sw6, bw);
            const float  sw4  = 4.0f * sw6;

            loc_e4 = 0.0f; loc_e6 = 0.0f; loc_w = 0.0f; loc_wq = 0.0f;
            auto quant1 = [&](float wv) -> uint32_t {
                const int q6i = (sw6 > 0.0f) ? __float2int_rn(fminf(fmaxf((wv - bw) * inv_sw6, 0.0f), 63.0f)) : 0;
                const uint32_t q6 = static_cast<uint32_t>(q6i);
                const uint32_t q4 = q6 >> 2u;
                const float wq4 = fmaf(static_cast<float>(q4), sw4, b4);
                const float wq6 = fmaf(static_cast<float>(q6), sw6, bw);
                const float e4  = wv - wq4;
                const float e6  = wv - wq6;
                loc_e4 = fmaf(e4,  e4,  loc_e4);
                loc_e6 = fmaf(e6,  e6,  loc_e6);
                loc_w  = fmaf(wv,  wv,  loc_w);
                loc_wq = fmaf(fmaxf(fabsf(wq4), fabsf(wq6)), fmaxf(fabsf(wq4), fabsf(wq6)), loc_wq);
                return q6;
            };

            uint32_t q2_16 = 0u;
            if (active) {
                const uint32_t q0 = quant1(w0), q1 = quant1(w1), q2 = quant1(w2), q3 = quant1(w3);
                const uint32_t q4 = quant1(w4), q5 = quant1(w5), q6 = quant1(w6), q7 = quant1(w7);
                const uint32_t packed4 =  ((q0 >> 2u) & 0xFu)
                                       | (((q1 >> 2u) & 0xFu) <<  4u)
                                       | (((q2 >> 2u) & 0xFu) <<  8u)
                                       | (((q3 >> 2u) & 0xFu) << 12u)
                                       | (((q4 >> 2u) & 0xFu) << 16u)
                                       | (((q5 >> 2u) & 0xFu) << 20u)
                                       | (((q6 >> 2u) & 0xFu) << 24u)
                                       | (((q7 >> 2u) & 0xFu) << 28u);
                q4_u32_row[(g << 2u) + t] = packed4;

                /* Interleave 2-bit LSBs to match d_x_q8 (even weights at bits 0,8,16,24; odd at 2,10,18,26). */
                q2_16 =  (q0 & 3u)        | ((q1 & 3u) <<  2u)
                      | ((q2 & 3u) <<  8u) | ((q3 & 3u) << 10u)
                      | ((q4 & 3u) << 16u) | ((q5 & 3u) << 18u)
                      | ((q6 & 3u) << 24u) | ((q7 & 3u) << 26u);
            }
            const uint32_t q2_partner = __shfl_xor_sync(0xffffffffu, q2_16, 1);
            if (active && ((t & 1u) == 0u)) {
                q2_u32_row[(g << 1u) + (t >> 1u)] = q2_16 | (q2_partner << 4u);
            }

            const __half2 sb_h2 = __halves2half2(sw_h, bw_h);
            uint32_t sb_raw = 0u;
            memcpy(&sb_raw, &sb_h2, sizeof(uint32_t));
            const uint32_t sb_gathered = __shfl_sync(0xffffffffu, sb_raw, static_cast<int>((lane & 7u) << 2u));
            if (lane < 8u && g0 + lane < g_lim) {
                __half2 sb_out;
                memcpy(&sb_out, &sb_gathered, sizeof(uint32_t));
                sb_row[g0 + lane] = sb_out;
            }
        };

        if (n_g32 >= 128u) {
            /* Continuous 8-group streaming across all 16 bands (each band >= 8 groups -> at most 1 split per step). */
            uint32_t cur_b   = 0u;
            uint32_t g_split = (1u * n_g32) >> 4u;
            float b_e4_sq = 0.0f, b_e6_sq = 0.0f, b_w_sq = 0.0f, b_wq_sq = 0.0f;

            for (uint32_t g0 = 0u; g0 < n_g32; g0 += 8u) {
                const uint32_t g = g0 + grp_sub;
                const bool active = (g < n_g32);
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                float w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f;
                if (active) load8(g, w0, w1, w2, w3, w4, w5, w6, w7);

                float loc_e4 = 0.0f, loc_e6 = 0.0f, loc_w = 0.0f, loc_wq = 0.0f;
                quant_store_group(g, g0, n_g32, active, w0, w1, w2, w3, w4, w5, w6, w7,
                                  loc_e4, loc_e6, loc_w, loc_wq);

                if (g0 + 8u < g_split) {
                    b_e4_sq += loc_e4; b_e6_sq += loc_e6; b_w_sq += loc_w; b_wq_sq += loc_wq;
                } else {
                    const bool in_cur = (g < g_split);
                    const float tot_e4 = warp_reduce_sum(b_e4_sq + (in_cur ? loc_e4 : 0.0f));
                    const float tot_e6 = warp_reduce_sum(b_e6_sq + (in_cur ? loc_e6 : 0.0f));
                    const float tot_w  = warp_reduce_sum(b_w_sq  + (in_cur ? loc_w  : 0.0f));
                    const float tot_wq = warp_reduce_sum(b_wq_sq + (in_cur ? loc_wq : 0.0f));
                    if (lane == 0u && cur_b < 16u) {
                        d_err4_l2[static_cast<size_t>(row) * 16u + cur_b] = __float2half_ru(sqrtf(tot_e4) * 1.0001f);
                        d_err6_l2[static_cast<size_t>(row) * 16u + cur_b] = __float2half_ru(sqrtf(tot_e6) * 1.0001f);
                        d_w_l2   [static_cast<size_t>(row) * 16u + cur_b] = __float2half_ru(sqrtf(fmaxf(tot_w, tot_wq)) * 1.0001f);
                    }
                    ++cur_b;
                    g_split = ((cur_b + 1u) * n_g32) >> 4u;
                    b_e4_sq = in_cur ? 0.0f : loc_e4;
                    b_e6_sq = in_cur ? 0.0f : loc_e6;
                    b_w_sq  = in_cur ? 0.0f : loc_w;
                    b_wq_sq = in_cur ? 0.0f : loc_wq;
                }
            }
        } else {
            for (uint32_t b = 0u; b < 16u; ++b) {
                const uint32_t g_lo = (b * n_g32) >> 4u;
                const uint32_t g_hi = ((b + 1u) * n_g32) >> 4u;
                float b_e4_sq = 0.0f, b_e6_sq = 0.0f, b_w_sq = 0.0f, b_wq_sq = 0.0f;

                for (uint32_t g0 = g_lo; g0 < g_hi; g0 += 8u) {
                    const uint32_t g = g0 + grp_sub;
                    const bool active = (g < g_hi);
                    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                    float w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f;
                    if (active) load8(g, w0, w1, w2, w3, w4, w5, w6, w7);

                    float loc_e4 = 0.0f, loc_e6 = 0.0f, loc_w = 0.0f, loc_wq = 0.0f;
                    quant_store_group(g, g0, g_hi, active, w0, w1, w2, w3, w4, w5, w6, w7,
                                      loc_e4, loc_e6, loc_w, loc_wq);
                    b_e4_sq += loc_e4; b_e6_sq += loc_e6; b_w_sq += loc_w; b_wq_sq += loc_wq;
                }

                const float tot_e4 = warp_reduce_sum(b_e4_sq);
                const float tot_e6 = warp_reduce_sum(b_e6_sq);
                const float tot_w  = warp_reduce_sum(b_w_sq);
                const float tot_wq = warp_reduce_sum(b_wq_sq);
                if (lane == 0u) {
                    d_err4_l2[static_cast<size_t>(row) * 16u + b] = __float2half_ru(sqrtf(tot_e4) * 1.0001f);
                    d_err6_l2[static_cast<size_t>(row) * 16u + b] = __float2half_ru(sqrtf(tot_e6) * 1.0001f);
                    d_w_l2   [static_cast<size_t>(row) * 16u + b] = __float2half_ru(sqrtf(fmaxf(tot_w, tot_wq)) * 1.0001f);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Stage 1: Quantize X[0..M-1] to INT8-g32 interleaved DP4A layout + 16-band x_l2 & dx_l2. */
__global__ __launch_bounds__(256, 4) void k_cert_quant_x(
    const float* __restrict__ d_x,      /* [M, K] */
    int32_t*     __restrict__ d_x_q8,   /* [M, K / 4] */
    float*       __restrict__ d_x_sc,   /* [M, K / 32] */
    int32_t*     __restrict__ d_x_sum,  /* [M, K / 32] */
    float*       __restrict__ d_x_l2,   /* [M, 16] */
    float*       __restrict__ d_dx_l2,  /* [M, 16] */
    uint32_t M, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t m    = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;

    if (m < M) {
        const uint32_t n_g32 = K >> 5u;
        const float* xr = d_x + static_cast<size_t>(m) * K;
        int32_t* xq_row = d_x_q8  + static_cast<size_t>(m) * (n_g32 * 8u);
        float*   xs_row = d_x_sc  + static_cast<size_t>(m) * n_g32;
        int32_t* xm_row = d_x_sum + static_cast<size_t>(m) * n_g32;

        const uint32_t chunk = lane >> 3u;
        const uint32_t sub   = lane & 7u;
        const uint32_t shift = (sub >> 1u) << 3u;

        #pragma unroll
        for (uint32_t sub_b = 0u; sub_b < 2u; ++sub_b) {
            const uint32_t band = (warp << 1u) + sub_b;
            const uint32_t g_lo = (band * n_g32) >> 4u;
            const uint32_t g_hi = ((band + 1u) * n_g32) >> 4u;

            float b_x_sq  = 0.0f;
            float b_dx_sq = 0.0f;

            for (uint32_t g = g_lo; g < g_hi; ++g) {
                const float xv = xr[(g << 5u) + lane];
                const float amax = warp_reduce_max(fabsf(xv));
                const float sx = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_sx = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
                const int xq = (sx > 0.0f) ? __float2int_rn(fminf(fmaxf(xv * inv_sx, -127.0f), 127.0f)) : 0;
                const float dx = xv - static_cast<float>(xq) * sx;

                b_x_sq  = fmaf(xv, xv, b_x_sq);
                b_dx_sq = fmaf(dx, dx, b_dx_sq);

                const int g_sum = fast_warp_sum_i32(xq);
                const uint32_t byte_u = static_cast<uint32_t>(xq) & 0xFFu;
                uint32_t ev = ((sub & 1u) == 0u) ? (byte_u << shift) : 0u;
                uint32_t od = ((sub & 1u) != 0u) ? (byte_u << shift) : 0u;
                ev |= __shfl_xor_sync(0xffffffffu, ev, 1);
                ev |= __shfl_xor_sync(0xffffffffu, ev, 2);
                ev |= __shfl_xor_sync(0xffffffffu, ev, 4);
                od |= __shfl_xor_sync(0xffffffffu, od, 1);
                od |= __shfl_xor_sync(0xffffffffu, od, 2);
                od |= __shfl_xor_sync(0xffffffffu, od, 4);
                if (sub == 0u) {
                    xq_row[g * 8u + chunk * 2u + 0u] = static_cast<int32_t>(ev);
                    xq_row[g * 8u + chunk * 2u + 1u] = static_cast<int32_t>(od);
                }
                if (lane == 0u) {
                    xs_row[g] = sx;
                    xm_row[g] = g_sum;
                }
            }

            const float tot_x  = warp_reduce_sum(b_x_sq);
            const float tot_dx = warp_reduce_sum(b_dx_sq);
            if (lane == 0u) {
                d_x_l2 [static_cast<size_t>(m) * 16u + band] = sqrtf(tot_x)  * 1.00001f;
                d_dx_l2[static_cast<size_t>(m) * 16u + band] = sqrtf(tot_dx) * 1.00001f;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Stage 2: Streaming L1::no_allocate Asymmetric INT4-g32 DP4A scan across V rows + atomic-free block argmax.
 * ALWAYS uses RPW=2 (2 rows/warp = 16 rows/CTA -> 2x MLP + half CTAs!).
 * Uses centered 4-bit MSB reconstruction w_q4 = (bw + 1.5*sw6) + (4*sw6)*q4 so Stage 2 Q2 refinement
 * adds only the incremental 2-bit residual without re-reading d_w_q4! */
template <int MB>
__global__ __launch_bounds__(256, (MB == 1 ? 4 : (MB == 8 ? 3 : 2))) void k_cert_dp4a_scan(
    const uint32_t* __restrict__ d_w_q4,    /* [V, K / 8] */
    const __half2*  __restrict__ d_w_sc,    /* [V, K / 32] = (sw6, bw) */
    const int32_t*  __restrict__ d_x_q8,    /* [M, K / 4] */
    const float*    __restrict__ d_x_sc,    /* [M, K / 32] */
    const int32_t*  __restrict__ d_x_sum,   /* [M, K / 32] */
    float*          __restrict__ d_approx,  /* [M, V] */
    float*          __restrict__ d_blk_val, /* [M, gridDim.x] */
    int32_t*        __restrict__ d_blk_id,  /* [M, gridDim.x] */
    uint32_t M, uint32_t V, uint32_t K)
{
    static_assert(MB == 1 || MB == 8 || MB == 16, "MB must be 1, 8, or 16");
    BE_PDL_ENTRY();
    constexpr int SMEM_ROWS = (MB == 16) ? 8 : MB;
    constexpr int PASSES    = (MB == 16) ? 2 : 1;

    __shared__ __align__(16) union {
        struct {
            int32_t xq[SMEM_ROWS][32][12]; /* stride 12 -> 0 bank conflicts on LDS.128 */
            float   xsc[SMEM_ROWS][32];
            float   xsum_sc[SMEM_ROWS][32];
        } tile;
        struct {
            float   val[MB][8];
            int32_t id[MB][8];
        } red;
    } smem;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t row0  = (blockIdx.x * 8u + warp) * 2u;
    const uint32_t n_g32 = K >> 5u;
    const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M);

    const bool v0 = (row0 < V);
    const bool v1 = (row0 + 1u < V);
    const uint32_t sr0 = v0 ? row0 : (V - 1u);
    const uint32_t sr1 = v1 ? (row0 + 1u) : (V - 1u);
    const uint4*    wq0 = reinterpret_cast<const uint4*>(d_w_q4) + static_cast<size_t>(sr0) * n_g32;
    const uint4*    wq1 = reinterpret_cast<const uint4*>(d_w_q4) + static_cast<size_t>(sr1) * n_g32;
    const uint32_t* sb0 = reinterpret_cast<const uint32_t*>(d_w_sc) + static_cast<size_t>(sr0) * n_g32;
    const uint32_t* sb1 = reinterpret_cast<const uint32_t*>(d_w_sc) + static_cast<size_t>(sr1) * n_g32;

    float a0[MB], a1[MB];
    #pragma unroll
    for (int u = 0; u < MB; ++u) { a0[u] = 0.0f; a1[u] = 0.0f; }

    const uint32_t lg_v = (tid >> 1u) & 31u;
    const uint32_t lh_v = (tid & 1u) << 2u;
    const uint32_t lr_v = tid >> 6u;

    for (uint32_t kg0 = 0u; kg0 < n_g32; kg0 += 32u) {
        const uint32_t g = kg0 + lane;
        const bool g_lane_ok = (v0 && g < n_g32);
        const uint4 w4_0 = g_lane_ok ? load_u4_l1_noalloc(wq0, g) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w4_1 = g_lane_ok ? load_u4_l1_noalloc(wq1, g) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sbr0 = g_lane_ok ? load_u32_l1_noalloc(sb0, g) : 0u;
        const uint32_t sbr1 = g_lane_ok ? load_u32_l1_noalloc(sb1, g) : 0u;
        const float2 sb_f0 = __half22float2(*reinterpret_cast<const __half2*>(&sbr0));
        const float2 sb_f1 = __half22float2(*reinterpret_cast<const __half2*>(&sbr1));
        const float sw4_0 = 4.0f * sb_f0.x;
        const float b4_0  = fmaf(1.5f, sb_f0.x, sb_f0.y);
        const float sw4_1 = 4.0f * sb_f1.x;
        const float b4_1  = fmaf(1.5f, sb_f1.x, sb_f1.y);

        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            const uint32_t u_off = static_cast<uint32_t>(pass * SMEM_ROWS);
            const bool g_v_ok = (kg0 + lg_v < n_g32);
            #pragma unroll
            for (int rbase = 0; rbase < SMEM_ROWS; rbase += 4) {
                const uint32_t su = static_cast<uint32_t>(rbase) + lr_v;
                if (su < static_cast<uint32_t>(SMEM_ROWS)) {
                    const uint32_t gu = u_off + su;
                    if (gu < m_cnt && g_v_ok) {
                        const int32_t* xp = d_x_q8 + (static_cast<size_t>(gu) * n_g32 + (kg0 + lg_v)) * 8u + lh_v;
                        *reinterpret_cast<int4*>(&smem.tile.xq[su][lg_v][lh_v]) = *reinterpret_cast<const int4*>(xp);
                        if (lh_v == 0u) {
                            const float scv = d_x_sc[static_cast<size_t>(gu) * n_g32 + (kg0 + lg_v)];
                            smem.tile.xsc[su][lg_v]     = scv;
                            smem.tile.xsum_sc[su][lg_v] = static_cast<float>(d_x_sum[static_cast<size_t>(gu) * n_g32 + (kg0 + lg_v)]) * scv;
                        }
                    } else if (gu < m_cnt) {
                        *reinterpret_cast<int4*>(&smem.tile.xq[su][lg_v][lh_v]) = make_int4(0, 0, 0, 0);
                        if (lh_v == 0u) {
                            smem.tile.xsc[su][lg_v]     = 0.0f;
                            smem.tile.xsum_sc[su][lg_v] = 0.0f;
                        }
                    }
                }
            }
            __syncthreads();

            if (g_lane_ok) {
                {
                    const int we0 = static_cast<int>( w4_0.x        & 0x0F0F0F0Fu);
                    const int wo0 = static_cast<int>((w4_0.x >> 4u) & 0x0F0F0F0Fu);
                    const int we1 = static_cast<int>( w4_0.y        & 0x0F0F0F0Fu);
                    const int wo1 = static_cast<int>((w4_0.y >> 4u) & 0x0F0F0F0Fu);
                    const int we2 = static_cast<int>( w4_0.z        & 0x0F0F0F0Fu);
                    const int wo2 = static_cast<int>((w4_0.z >> 4u) & 0x0F0F0F0Fu);
                    const int we3 = static_cast<int>( w4_0.w        & 0x0F0F0F0Fu);
                    const int wo3 = static_cast<int>((w4_0.w >> 4u) & 0x0F0F0F0Fu);
                    #pragma unroll
                    for (int su = 0; su < SMEM_ROWS; ++su) {
                        const int u = pass * SMEM_ROWS + su;
                        if (static_cast<uint32_t>(u) < m_cnt) {
                            const int4 xa = *reinterpret_cast<const int4*>(&smem.tile.xq[su][lane][0]);
                            const int4 xb = *reinterpret_cast<const int4*>(&smem.tile.xq[su][lane][4]);
                            int dot = 0;
                            dot = __dp4a(we0, xa.x, dot); dot = __dp4a(wo0, xa.y, dot);
                            dot = __dp4a(we1, xa.z, dot); dot = __dp4a(wo1, xa.w, dot);
                            dot = __dp4a(we2, xb.x, dot); dot = __dp4a(wo2, xb.y, dot);
                            dot = __dp4a(we3, xb.z, dot); dot = __dp4a(wo3, xb.w, dot);
                            a0[u] = fmaf(static_cast<float>(dot), sw4_0 * smem.tile.xsc[su][lane],
                                         fmaf(b4_0, smem.tile.xsum_sc[su][lane], a0[u]));
                        }
                    }
                }
                {
                    const int we0 = static_cast<int>( w4_1.x        & 0x0F0F0F0Fu);
                    const int wo0 = static_cast<int>((w4_1.x >> 4u) & 0x0F0F0F0Fu);
                    const int we1 = static_cast<int>( w4_1.y        & 0x0F0F0F0Fu);
                    const int wo1 = static_cast<int>((w4_1.y >> 4u) & 0x0F0F0F0Fu);
                    const int we2 = static_cast<int>( w4_1.z        & 0x0F0F0F0Fu);
                    const int wo2 = static_cast<int>((w4_1.z >> 4u) & 0x0F0F0F0Fu);
                    const int we3 = static_cast<int>( w4_1.w        & 0x0F0F0F0Fu);
                    const int wo3 = static_cast<int>((w4_1.w >> 4u) & 0x0F0F0F0Fu);
                    #pragma unroll
                    for (int su = 0; su < SMEM_ROWS; ++su) {
                        const int u = pass * SMEM_ROWS + su;
                        if (static_cast<uint32_t>(u) < m_cnt) {
                            const int4 xa = *reinterpret_cast<const int4*>(&smem.tile.xq[su][lane][0]);
                            const int4 xb = *reinterpret_cast<const int4*>(&smem.tile.xq[su][lane][4]);
                            int dot = 0;
                            dot = __dp4a(we0, xa.x, dot); dot = __dp4a(wo0, xa.y, dot);
                            dot = __dp4a(we1, xa.z, dot); dot = __dp4a(wo1, xa.w, dot);
                            dot = __dp4a(we2, xb.x, dot); dot = __dp4a(wo2, xb.y, dot);
                            dot = __dp4a(we3, xb.z, dot); dot = __dp4a(wo3, xb.w, dot);
                            a1[u] = fmaf(static_cast<float>(dot), sw4_1 * smem.tile.xsc[su][lane],
                                         fmaf(b4_1, smem.tile.xsum_sc[su][lane], a1[u]));
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int u = 0; u < MB; ++u) {
        float   bv = -3.402823466e+38f;
        int32_t bi = -1;
        if (static_cast<uint32_t>(u) < m_cnt) {
            const float sv0 = warp_reduce_sum(a0[u]);
            const float sv1 = warp_reduce_sum(a1[u]);
            if (lane == 0u) {
                if (v0) {
                    d_approx[static_cast<size_t>(u) * V + row0] = sv0;
                    bv = sv0;
                    bi = static_cast<int32_t>(row0);
                }
                if (v1) {
                    d_approx[static_cast<size_t>(u) * V + row0 + 1u] = sv1;
                    if (sv1 > bv || (sv1 == bv && (bi < 0 || static_cast<int32_t>(row0 + 1u) < bi))) {
                        bv = sv1;
                        bi = static_cast<int32_t>(row0 + 1u);
                    }
                }
            }
        }
        if (lane == 0u) {
            smem.red.val[u][warp] = bv;
            smem.red.id[u][warp]  = bi;
        }
    }
    __syncthreads();

    if (tid < m_cnt) {
        float   bv = -3.402823466e+38f;
        int32_t bi = -1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float   v = smem.red.val[tid][w];
            const int32_t i = smem.red.id[tid][w];
            if (i >= 0 && (v > bv || (v == bv && (bi < 0 || i < bi)))) {
                bv = v;
                bi = i;
            }
        }
        d_blk_val[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bv;
        d_blk_id [static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bi;
    }
    __syncthreads();
    BE_PDL_TAIL();
}

/* Stage 3: Finalize approx_argmax[m], reset stage counters, evaluate exact target anchor -> lb[m]. */
__global__ __launch_bounds__(256, 4) void k_cert_eval_anchor(
    uint32_t target_kind,
    const void*          __restrict__ d_w,
    const __nv_bfloat16* __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    const float*         __restrict__ d_x,
    const float*         __restrict__ d_blk_val,
    const int32_t*       __restrict__ d_blk_id,
    float*               __restrict__ d_lb,
    int32_t*             __restrict__ d_anchor_id,
    uint32_t*            __restrict__ d_s1_cnt,
    uint32_t*            __restrict__ d_s1_ovf,
    uint32_t*            __restrict__ d_s2_cnt,
    uint32_t*            __restrict__ d_s2_ovf,
    uint32_t M, uint32_t num_blks, uint32_t blk_stride, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[8];
    __shared__ int32_t s_id[8];
    __shared__ int32_t s_anchor;

    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;

        const float*   bv_row = d_blk_val + static_cast<size_t>(m) * blk_stride;
        const int32_t* bi_row = d_blk_id  + static_cast<size_t>(m) * blk_stride;
        float   best_v = -3.402823466e+38f;
        int32_t best_i = -1;
        for (uint32_t i = tid; i < num_blks; i += 256u) {
            const float   v  = bv_row[i];
            const int32_t id = bi_row[i];
            if (id >= 0 && (v > best_v || (v == best_v && (best_i < 0 || id < best_i)))) {
                best_v = v;
                best_i = id;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
            if (oi >= 0 && (ov > best_v || (ov == best_v && (best_i < 0 || oi < best_i)))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_val[warp] = best_v;
            s_id[warp]  = best_i;
        }
        __syncthreads();

        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
            int32_t wi = (lane < 8u) ? s_id[lane]  : -1;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, wv, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
                if (oi >= 0 && (ov > wv || (ov == wv && (wi < 0 || oi < wi)))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0u) {
                s_anchor       = (wi >= 0) ? wi : 0;
                d_anchor_id[m] = s_anchor;
                d_s1_cnt[m]    = 0u;
                d_s1_ovf[m]    = 0u;
                d_s2_cnt[m]    = 0u;
                d_s2_ovf[m]    = 0u;
            }
        }
        __syncthreads();

        if (warp == 0u) {
            const uint32_t gsh = (gs > 0u) ? static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1) : 5u;
            const uint32_t gpr = (gs > 0u) ? ((K + gs - 1u) >> gsh) : (K >> 5u);
            const float exact_v = cert_exact_row_dot_warp(
                target_kind, d_w, d_s, d_b, d_x + static_cast<size_t>(m) * K,
                static_cast<uint32_t>(s_anchor), K, bits, gsh, gpr, wpr, lane);
            if (lane == 0u) {
                d_lb[m] = exact_v;
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* Stage 4: 16-Band Cauchy-Schwarz Upper-Bound Filter (4-bit MSB Stage 1).
 * Writes BOTH compact d_s1_ids[M, max_s1_cands] AND atomic-free 1-bit d_s1_mask[M, (V+31)/32]
 * so Stage 2 Q2 refinement NEVER touches pruned rows even when > max_s1_cands survive Stage 1! */
__global__ __launch_bounds__(256, 4) void k_cert_filter_cands(
    const float*  __restrict__ d_approx,    /* [M, V] */
    const __half* __restrict__ d_err4_l2,   /* [V, 16] */
    const __half* __restrict__ d_w_l2,      /* [V, 16] */
    const float*  __restrict__ d_x_l2,      /* [M, 16] */
    const float*  __restrict__ d_dx_l2,     /* [M, 16] */
    const float*  __restrict__ d_lb,        /* [M] */
    int32_t*      __restrict__ d_s1_ids,    /* [M, max_s1_cands] */
    uint32_t*     __restrict__ d_s1_cnt,    /* [M] */
    uint32_t*     __restrict__ d_s1_ovf,    /* [M] */
    uint32_t*     __restrict__ d_s1_mask,   /* [M, mask_words] */
    uint32_t M, uint32_t V, uint32_t max_s1_cands, uint32_t mask_words)
{
    BE_PDL_ENTRY();
    __shared__ float s_xl2[16][16];
    __shared__ float s_dxl2[16][16];
    __shared__ float s_lb[16];

    const uint32_t tid = threadIdx.x;
    if (tid < M * 16u) {
        const uint32_t rm = tid >> 4u;
        const uint32_t rb = tid & 15u;
        s_xl2[rm][rb]  = d_x_l2[tid];
        s_dxl2[rm][rb] = d_dx_l2[tid];
    }
    if (tid < M) {
        s_lb[tid] = d_lb[tid];
    }
    __syncthreads();

    const uint32_t n      = blockIdx.x * 256u + tid;
    const bool     active = (n < V);
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t word_idx = (blockIdx.x << 3u) + warp;

    uint4 e4_a = make_uint4(0u, 0u, 0u, 0u), e4_b = make_uint4(0u, 0u, 0u, 0u);
    uint4 w4_a = make_uint4(0u, 0u, 0u, 0u), w4_b = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        const uint4* ep = reinterpret_cast<const uint4*>(d_err4_l2);
        const uint4* wp = reinterpret_cast<const uint4*>(d_w_l2);
        e4_a = load_u4_l1_noalloc(ep, static_cast<size_t>(n) * 2u + 0u);
        e4_b = load_u4_l1_noalloc(ep, static_cast<size_t>(n) * 2u + 1u);
        w4_a = load_u4_l1_noalloc(wp, static_cast<size_t>(n) * 2u + 0u);
        w4_b = load_u4_l1_noalloc(wp, static_cast<size_t>(n) * 2u + 1u);
    }

    const float2 ef0 = __half22float2(*reinterpret_cast<const __half2*>(&e4_a.x));
    const float2 ef1 = __half22float2(*reinterpret_cast<const __half2*>(&e4_a.y));
    const float2 ef2 = __half22float2(*reinterpret_cast<const __half2*>(&e4_a.z));
    const float2 ef3 = __half22float2(*reinterpret_cast<const __half2*>(&e4_a.w));
    const float2 ef4 = __half22float2(*reinterpret_cast<const __half2*>(&e4_b.x));
    const float2 ef5 = __half22float2(*reinterpret_cast<const __half2*>(&e4_b.y));
    const float2 ef6 = __half22float2(*reinterpret_cast<const __half2*>(&e4_b.z));
    const float2 ef7 = __half22float2(*reinterpret_cast<const __half2*>(&e4_b.w));

    const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&w4_a.x));
    const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&w4_a.y));
    const float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&w4_a.z));
    const float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&w4_a.w));
    const float2 wf4 = __half22float2(*reinterpret_cast<const __half2*>(&w4_b.x));
    const float2 wf5 = __half22float2(*reinterpret_cast<const __half2*>(&w4_b.y));
    const float2 wf6 = __half22float2(*reinterpret_cast<const __half2*>(&w4_b.z));
    const float2 wf7 = __half22float2(*reinterpret_cast<const __half2*>(&w4_b.w));

    for (uint32_t m = 0u; m < M; ++m) {
        bool keep = false;
        if (active) {
            float eb = 0.0f;
            float wx = 0.0f;
            eb = fmaf(s_xl2[m][ 0], ef0.x, fmaf(s_dxl2[m][ 0], wf0.x, eb)); wx = fmaf(s_xl2[m][ 0], wf0.x, wx);
            eb = fmaf(s_xl2[m][ 1], ef0.y, fmaf(s_dxl2[m][ 1], wf0.y, eb)); wx = fmaf(s_xl2[m][ 1], wf0.y, wx);
            eb = fmaf(s_xl2[m][ 2], ef1.x, fmaf(s_dxl2[m][ 2], wf1.x, eb)); wx = fmaf(s_xl2[m][ 2], wf1.x, wx);
            eb = fmaf(s_xl2[m][ 3], ef1.y, fmaf(s_dxl2[m][ 3], wf1.y, eb)); wx = fmaf(s_xl2[m][ 3], wf1.y, wx);
            eb = fmaf(s_xl2[m][ 4], ef2.x, fmaf(s_dxl2[m][ 4], wf2.x, eb)); wx = fmaf(s_xl2[m][ 4], wf2.x, wx);
            eb = fmaf(s_xl2[m][ 5], ef2.y, fmaf(s_dxl2[m][ 5], wf2.y, eb)); wx = fmaf(s_xl2[m][ 5], wf2.y, wx);
            eb = fmaf(s_xl2[m][ 6], ef3.x, fmaf(s_dxl2[m][ 6], wf3.x, eb)); wx = fmaf(s_xl2[m][ 6], wf3.x, wx);
            eb = fmaf(s_xl2[m][ 7], ef3.y, fmaf(s_dxl2[m][ 7], wf3.y, eb)); wx = fmaf(s_xl2[m][ 7], wf3.y, wx);
            eb = fmaf(s_xl2[m][ 8], ef4.x, fmaf(s_dxl2[m][ 8], wf4.x, eb)); wx = fmaf(s_xl2[m][ 8], wf4.x, wx);
            eb = fmaf(s_xl2[m][ 9], ef4.y, fmaf(s_dxl2[m][ 9], wf4.y, eb)); wx = fmaf(s_xl2[m][ 9], wf4.y, wx);
            eb = fmaf(s_xl2[m][10], ef5.x, fmaf(s_dxl2[m][10], wf5.x, eb)); wx = fmaf(s_xl2[m][10], wf5.x, wx);
            eb = fmaf(s_xl2[m][11], ef5.y, fmaf(s_dxl2[m][11], wf5.y, eb)); wx = fmaf(s_xl2[m][11], wf5.y, wx);
            eb = fmaf(s_xl2[m][12], ef6.x, fmaf(s_dxl2[m][12], wf6.x, eb)); wx = fmaf(s_xl2[m][12], wf6.x, wx);
            eb = fmaf(s_xl2[m][13], ef6.y, fmaf(s_dxl2[m][13], wf6.y, eb)); wx = fmaf(s_xl2[m][13], wf6.y, wx);
            eb = fmaf(s_xl2[m][14], ef7.x, fmaf(s_dxl2[m][14], wf7.x, eb)); wx = fmaf(s_xl2[m][14], wf7.x, wx);
            eb = fmaf(s_xl2[m][15], ef7.y, fmaf(s_dxl2[m][15], wf7.y, eb)); wx = fmaf(s_xl2[m][15], wf7.y, wx);
            const float ap = d_approx[static_cast<size_t>(m) * V + n];
            const float ub = fmaf(1.005f, eb, ap) + 1e-3f + 2e-5f * wx;
            keep = (ub >= s_lb[m]);
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (lane == 0u && word_idx < mask_words) {
            d_s1_mask[static_cast<size_t>(m) * mask_words + word_idx] = mask;
        }
        if (mask != 0u) {
            const uint32_t cnt = static_cast<uint32_t>(__popc(mask));
            const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
            uint32_t base = 0u;
            if (lane == leader) {
                base = atomicAdd(&d_s1_cnt[m], cnt);
            }
            base = __shfl_sync(0xffffffffu, base, static_cast<int>(leader));
            if (keep) {
                const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                const uint32_t pos = base + rank;
                if (pos < max_s1_cands) {
                    d_s1_ids[static_cast<size_t>(m) * max_s1_cands + pos] = static_cast<int32_t>(n);
                } else {
                    d_s1_ovf[m] = 1u;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Stage 4b (Progressive 2-Bit Residual Refinement):
 * Immediate no-op when Stage 1 already pruned to <= small_thresh survivors (with s1_ovf == 0).
 * Otherwise refines ONLY Stage-1 survivors using 0.25 B/wt d_w_q2 + 16-band d_err6_l2 (~4-5x tighter bound!),
 * collapsing thousands/tens-of-thousands of Stage-1 survivors down to a handful of exact candidates!
 * Grid: dim3(256, M), Block: 256 (8 warps = 2048 warps across all SMs). */
__global__ __launch_bounds__(256, 4) void k_cert_refine_q2_blocks(
    const uint32_t* __restrict__ d_w_q2,       /* [V, K / 16] */
    const __half2*  __restrict__ d_w_sb,       /* [V, K / 32] */
    const __half*   __restrict__ d_err6_l2,    /* [V, 16] */
    const __half*   __restrict__ d_w_l2,       /* [V, 16] */
    const int32_t*  __restrict__ d_x_q8,       /* [M, K / 4] */
    const float*    __restrict__ d_x_sc,       /* [M, K / 32] */
    const int32_t*  __restrict__ d_x_sum,      /* [M, K / 32] */
    const float*    __restrict__ d_x_l2,       /* [M, 16] */
    const float*    __restrict__ d_dx_l2,      /* [M, 16] */
    const float*    __restrict__ d_approx,     /* [M, V] */
    const float*    __restrict__ d_lb,         /* [M] */
    const int32_t*  __restrict__ d_s1_ids,     /* [M, max_s1_cands] */
    const uint32_t* __restrict__ d_s1_cnt,     /* [M] */
    const uint32_t* __restrict__ d_s1_ovf,     /* [M] */
    const uint32_t* __restrict__ d_s1_mask,    /* [M, mask_words] */
    int32_t*        __restrict__ d_s2_ids,     /* [M, max_s2_cands] */
    uint32_t*       __restrict__ d_s2_cnt,     /* [M] */
    uint32_t*       __restrict__ d_s2_ovf,     /* [M] */
    uint32_t M, uint32_t V, uint32_t K, uint32_t max_s1_cands, uint32_t max_s2_cands,
    uint32_t mask_words, uint32_t small_thresh)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m < M) {
        const uint32_t s1_ovf = d_s1_ovf[m];
        const uint32_t s1_cnt = d_s1_cnt[m];
        if (s1_ovf != 0u || s1_cnt > small_thresh) {
            __shared__ int32_t s_xq[2048];   /* 8 KiB: caches d_x_q8 when K <= 8192 */
            __shared__ float   s_xsc[256];   /* 1 KiB */
            __shared__ float   s_xsum[256];  /* 1 KiB */
            __shared__ float   s_xl2[16];
            __shared__ float   s_dxl2[16];

            const uint32_t tid   = threadIdx.x;
            const uint32_t warp  = tid >> 5u;
            const uint32_t lane  = tid & 31u;
            const uint32_t n_g32 = K >> 5u;
            const bool     use_smem = (n_g32 <= 256u);

            const int32_t* xq_g = d_x_q8  + static_cast<size_t>(m) * (n_g32 * 8u);
            const float*   xs_g = d_x_sc  + static_cast<size_t>(m) * n_g32;
            const int32_t* xm_g = d_x_sum + static_cast<size_t>(m) * n_g32;

            if (use_smem) {
                const uint32_t n_i4 = n_g32 * 2u; /* n_g32 * 8 int32 = n_g32 * 2 int4 */
                const int4* xq4 = reinterpret_cast<const int4*>(xq_g);
                int4*       sq4 = reinterpret_cast<int4*>(s_xq);
                for (uint32_t i = tid; i < n_i4; i += 256u) {
                    sq4[i] = xq4[i];
                }
                if (tid < n_g32) {
                    s_xsc[tid]  = xs_g[tid];
                    s_xsum[tid] = static_cast<float>(xm_g[tid]);
                }
            }
            if (tid < 16u) {
                s_xl2[tid]  = d_x_l2 [static_cast<size_t>(m) * 16u + tid];
                s_dxl2[tid] = d_dx_l2[static_cast<size_t>(m) * 16u + tid];
            }
            __syncthreads();

            const float lb = d_lb[m];
            const float* ap_row = d_approx + static_cast<size_t>(m) * V;
            int32_t* s2_row = d_s2_ids + static_cast<size_t>(m) * max_s2_cands;

            auto eval_row_q2 = [&](uint32_t n) {
                const uint2*    wq2 = reinterpret_cast<const uint2*>(d_w_q2) + static_cast<size_t>(n) * n_g32;
                const uint32_t* wsb = reinterpret_cast<const uint32_t*>(d_w_sb) + static_cast<size_t>(n) * n_g32;
                float delta_acc = 0.0f;
                for (uint32_t g = lane; g < n_g32; g += 32u) {
                    const uint2    w2  = load_u2_l1_noalloc(wq2, g);
                    const uint32_t sbr = load_u32_l1_noalloc(wsb, g);
                    const float    sw6 = __low2float(*reinterpret_cast<const __half2*>(&sbr));

                    int4 xa, xb;
                    float xsc_g, xsum_f;
                    if (use_smem) {
                        xa     = *reinterpret_cast<const int4*>(&s_xq[g * 8u + 0u]);
                        xb     = *reinterpret_cast<const int4*>(&s_xq[g * 8u + 4u]);
                        xsc_g  = s_xsc[g];
                        xsum_f = s_xsum[g];
                    } else {
                        xa     = *reinterpret_cast<const int4*>(&xq_g[g * 8u + 0u]);
                        xb     = *reinterpret_cast<const int4*>(&xq_g[g * 8u + 4u]);
                        xsc_g  = __ldg(&xs_g[g]);
                        xsum_f = static_cast<float>(__ldg(&xm_g[g]));
                    }

                    int dot2 = 0;
                    dot2 = __dp4a(static_cast<int>( w2.x        & 0x03030303u), xa.x, dot2);
                    dot2 = __dp4a(static_cast<int>((w2.x >> 2u) & 0x03030303u), xa.y, dot2);
                    dot2 = __dp4a(static_cast<int>((w2.x >> 4u) & 0x03030303u), xa.z, dot2);
                    dot2 = __dp4a(static_cast<int>((w2.x >> 6u) & 0x03030303u), xa.w, dot2);
                    dot2 = __dp4a(static_cast<int>( w2.y        & 0x03030303u), xb.x, dot2);
                    dot2 = __dp4a(static_cast<int>((w2.y >> 2u) & 0x03030303u), xb.y, dot2);
                    dot2 = __dp4a(static_cast<int>((w2.y >> 4u) & 0x03030303u), xb.z, dot2);
                    dot2 = __dp4a(static_cast<int>((w2.y >> 6u) & 0x03030303u), xb.w, dot2);

                    const float diff = static_cast<float>(dot2) - 1.5f * xsum_f;
                    delta_acc = fmaf(diff, sw6 * xsc_g, delta_acc);
                }
                const float delta = warp_reduce_sum(delta_acc);

                float eb6_lane = 0.0f;
                float wx_lane  = 0.0f;
                if (lane < 16u) {
                    const float e6 = __half2float(__ldg(&d_err6_l2[static_cast<size_t>(n) * 16u + lane]));
                    const float wl = __half2float(__ldg(&d_w_l2   [static_cast<size_t>(n) * 16u + lane]));
                    eb6_lane = fmaf(s_xl2[lane], e6, s_dxl2[lane] * wl);
                    wx_lane  = s_xl2[lane] * wl;
                }
                const float eb6 = warp_reduce_sum(eb6_lane);
                const float wx  = warp_reduce_sum(wx_lane);

                if (lane == 0u) {
                    const float ap6 = ap_row[n] + delta;
                    const float ub6 = fmaf(1.005f, eb6, ap6) + 1e-3f + 2e-5f * wx;
                    if (ub6 >= lb) {
                        const uint32_t pos = atomicAdd(&d_s2_cnt[m], 1u);
                        if (pos < max_s2_cands) {
                            s2_row[pos] = static_cast<int32_t>(n);
                        } else {
                            d_s2_ovf[m] = 1u;
                        }
                    }
                }
            };

            const uint32_t gw          = blockIdx.x * 8u + warp;
            const uint32_t total_warps = gridDim.x * 8u;
            if (s1_ovf == 0u) {
                const int32_t* s1_row = d_s1_ids + static_cast<size_t>(m) * max_s1_cands;
                for (uint32_t ci = gw; ci < s1_cnt; ci += total_warps) {
                    eval_row_q2(static_cast<uint32_t>(s1_row[ci]));
                }
            } else {
                const uint32_t* m_row = d_s1_mask + static_cast<size_t>(m) * mask_words;
                for (uint32_t wi = gw; wi < mask_words; wi += total_warps) {
                    uint32_t bits_w = __ldg(&m_row[wi]);
                    while (bits_w != 0u) {
                        const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(bits_w)) - 1);
                        bits_w &= (bits_w - 1u);
                        const uint32_t n = (wi << 5u) + bit;
                        if (n < V) {
                            eval_row_q2(n);
                        }
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Stage 5a (Multi-CTA Parallel Exact Evaluator for Large Stage-2 Survivor Sets):
 * Immediate no-op whenever Stage 1 OR Stage 2 pruned survivors to <= small_thresh!
 * Otherwise evaluates ONLY the surviving Stage-2 rows (d_s2_ids if s2_ovf == 0, else d_s1_mask)
 * across 256 CTAs (2048 warps) — NEVER scans pruned vocabulary rows! */
__global__ __launch_bounds__(256, 4) void k_cert_exact_overflow_blocks(
    uint32_t target_kind,
    const void*          __restrict__ d_w,
    const __nv_bfloat16* __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    const float*         __restrict__ d_x,
    const uint32_t*      __restrict__ d_s1_cnt,
    const uint32_t*      __restrict__ d_s1_ovf,
    const uint32_t*      __restrict__ d_s1_mask,
    const int32_t*       __restrict__ d_s2_ids,
    const uint32_t*      __restrict__ d_s2_cnt,
    const uint32_t*      __restrict__ d_s2_ovf,
    float*               __restrict__ d_blk_val,
    int32_t*             __restrict__ d_blk_id,
    uint32_t M, uint32_t V, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr,
    uint32_t max_s2_cands, uint32_t mask_words, uint32_t blk_stride, uint32_t small_thresh)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[8];
    __shared__ int32_t s_id[8];

    const uint32_t m = blockIdx.y;
    if (m < M) {
        const bool ran_s2 = (d_s1_ovf[m] != 0u || d_s1_cnt[m] > small_thresh);
        const uint32_t s2_ovf = d_s2_ovf[m];
        const uint32_t s2_cnt = d_s2_cnt[m];
        if (ran_s2 && (s2_ovf != 0u || s2_cnt > small_thresh)) {
            const uint32_t tid         = threadIdx.x;
            const uint32_t warp        = tid >> 5u;
            const uint32_t lane        = tid & 31u;
            const uint32_t gsh         = (gs > 0u) ? static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1) : 5u;
            const uint32_t gpr         = (gs > 0u) ? ((K + gs - 1u) >> gsh) : (K >> 5u);
            const float*   xr          = d_x + static_cast<size_t>(m) * K;
            const uint32_t gw          = blockIdx.x * 8u + warp;
            const uint32_t total_warps = gridDim.x * 8u;

            float   best_v = -3.402823466e+38f;
            int32_t best_i = -1;

            if (s2_ovf == 0u) {
                const int32_t* s2_row = d_s2_ids + static_cast<size_t>(m) * max_s2_cands;
                for (uint32_t ci = gw; ci < s2_cnt; ci += total_warps) {
                    const int32_t row = s2_row[ci];
                    const float v = cert_exact_row_dot_warp(
                        target_kind, d_w, d_s, d_b, xr,
                        static_cast<uint32_t>(row), K, bits, gsh, gpr, wpr, lane);
                    if (lane == 0u && (v > best_v || (v == best_v && (best_i < 0 || row < best_i)))) {
                        best_v = v;
                        best_i = row;
                    }
                }
            } else {
                const uint32_t* m_row = d_s1_mask + static_cast<size_t>(m) * mask_words;
                for (uint32_t wi = gw; wi < mask_words; wi += total_warps) {
                    uint32_t bits_w = __ldg(&m_row[wi]);
                    while (bits_w != 0u) {
                        const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(bits_w)) - 1);
                        bits_w &= (bits_w - 1u);
                        const uint32_t n = (wi << 5u) + bit;
                        if (n < V) {
                            const float v = cert_exact_row_dot_warp(
                                target_kind, d_w, d_s, d_b, xr, n, K, bits, gsh, gpr, wpr, lane);
                            const int32_t row = static_cast<int32_t>(n);
                            if (lane == 0u && (v > best_v || (v == best_v && (best_i < 0 || row < best_i)))) {
                                best_v = v;
                                best_i = row;
                            }
                        }
                    }
                }
            }

            if (lane == 0u) { s_val[warp] = best_v; s_id[warp] = best_i; }
            __syncthreads();
            if (warp == 0u) {
                float   wv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
                int32_t wi = (lane < 8u) ? s_id[lane]  : -1;
                #pragma unroll
                for (int mask = 4; mask > 0; mask >>= 1) {
                    const float   ov = __shfl_xor_sync(0xffffffffu, wv, mask);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
                    if (oi >= 0 && (ov > wv || (ov == wv && (wi < 0 || oi < wi)))) { wv = ov; wi = oi; }
                }
                if (lane == 0u) {
                    d_blk_val[static_cast<size_t>(m) * blk_stride + blockIdx.x] = wv;
                    d_blk_id [static_cast<size_t>(m) * blk_stride + blockIdx.x] = wi;
                }
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* Stage 5b: Exact target LM head evaluation over small survivor sets (<= small_thresh)
 * OR fast reduction of Stage 5a parallel block winners.
 * Supports BOTH TP=1 (writes d_argmax_out[m]) AND TP>1 Block-16 cyclic sharded lm_head! */
__global__ __launch_bounds__(256, 4) void k_cert_exact_survivors(
    uint32_t target_kind,
    const void*          __restrict__ d_w,
    const __nv_bfloat16* __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    const float*         __restrict__ d_x,
    const float*         __restrict__ d_lb,
    const int32_t*       __restrict__ d_anchor_id,
    const int32_t*       __restrict__ d_s1_ids,
    const uint32_t*      __restrict__ d_s1_cnt,
    const uint32_t*      __restrict__ d_s1_ovf,
    const int32_t*       __restrict__ d_s2_ids,
    const uint32_t*      __restrict__ d_s2_cnt,
    const uint32_t*      __restrict__ d_s2_ovf,
    const float*         __restrict__ d_blk_val,
    const int32_t*       __restrict__ d_blk_id,
    int32_t*             __restrict__ d_argmax_out,
    uint64_t*            __restrict__ d_pairs_out,
    uint32_t tp_rank, uint32_t tp_ws,
    uint32_t M, uint32_t refine_blks, uint32_t blk_stride, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr,
    uint32_t max_s1_cands, uint32_t max_s2_cands, uint32_t small_thresh)
{
    BE_PDL_ENTRY();
    __shared__ float   s_val[8];
    __shared__ int32_t s_id[8];

    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t gsh  = (gs > 0u) ? static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1) : 5u;
        const uint32_t gpr  = (gs > 0u) ? ((K + gs - 1u) >> gsh) : (K >> 5u);
        const float* xr     = d_x + static_cast<size_t>(m) * K;

        const uint32_t s1_ovf = d_s1_ovf[m];
        const uint32_t s1_cnt = d_s1_cnt[m];
        const bool     ran_s2 = (s1_ovf != 0u || s1_cnt > small_thresh);
        const uint32_t s2_ovf = d_s2_ovf[m];
        const uint32_t s2_cnt = d_s2_cnt[m];

        float   best_v = d_lb[m];
        int32_t best_i = d_anchor_id[m];

        if (!ran_s2) {
            const int32_t* cids = d_s1_ids + static_cast<size_t>(m) * max_s1_cands;
            for (uint32_t ci = warp; ci < s1_cnt; ci += 8u) {
                const int32_t row = cids[ci];
                const float v = cert_exact_row_dot_warp(
                    target_kind, d_w, d_s, d_b, xr,
                    static_cast<uint32_t>(row), K, bits, gsh, gpr, wpr, lane);
                if (lane == 0u && (v > best_v || (v == best_v && row < best_i))) {
                    best_v = v;
                    best_i = row;
                }
            }
        } else if (s2_ovf == 0u && s2_cnt <= small_thresh) {
            const int32_t* cids = d_s2_ids + static_cast<size_t>(m) * max_s2_cands;
            for (uint32_t ci = warp; ci < s2_cnt; ci += 8u) {
                const int32_t row = cids[ci];
                const float v = cert_exact_row_dot_warp(
                    target_kind, d_w, d_s, d_b, xr,
                    static_cast<uint32_t>(row), K, bits, gsh, gpr, wpr, lane);
                if (lane == 0u && (v > best_v || (v == best_v && row < best_i))) {
                    best_v = v;
                    best_i = row;
                }
            }
        } else {
            const float*   bv_row = d_blk_val + static_cast<size_t>(m) * blk_stride;
            const int32_t* bi_row = d_blk_id  + static_cast<size_t>(m) * blk_stride;
            for (uint32_t bi = tid; bi < refine_blks; bi += 256u) {
                const float   v  = bv_row[bi];
                const int32_t id = bi_row[bi];
                if (id >= 0 && (v > best_v || (v == best_v && (best_i < 0 || id < best_i)))) {
                    best_v = v;
                    best_i = id;
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
                if (oi >= 0 && (ov > best_v || (ov == best_v && (best_i < 0 || oi < best_i)))) {
                    best_v = ov;
                    best_i = oi;
                }
            }
        }

        if (lane == 0u) {
            s_val[warp] = best_v;
            s_id[warp]  = best_i;
        }
        __syncthreads();

        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
            int32_t wi = (lane < 8u) ? s_id[lane]  : -1;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, wv, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
                if (oi >= 0 && (ov > wv || (ov == wv && (wi < 0 || oi < wi)))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0u) {
                if (d_pairs_out) {
                    const uint32_t loc = (wi >= 0) ? static_cast<uint32_t>(wi) : 0u;
                    const uint32_t gid = (tp_ws > 1u)
                        ? ((((loc >> 4u) * tp_ws + tp_rank) << 4u) | (loc & 15u))
                        : loc;
                    const uint32_t vb = __float_as_uint(wv);
                    d_pairs_out[m] = static_cast<uint64_t>(vb) | (static_cast<uint64_t>(gid) << 32u);
                }
                if (d_argmax_out) {
                    d_argmax_out[m] = wi;
                }
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* Self-contained GPU-resident 0-ULP Progressive 4+2-Bit Certified Shortlist LM Head controller. */
struct SparkCertifiedLmHead {
    static constexpr uint32_t kMaxM         = 16u;
    static constexpr uint32_t kMaxS1Cands   = 16384u;
    static constexpr uint32_t kMaxS2Cands   = 16384u;
    static constexpr uint32_t kRefineBlocks = 256u;
    static constexpr uint32_t kSmallThresh  = 64u;

    CertTargetKind target_kind = CERT_TARGET_NONE;
    uint32_t V = 0u, K = 0u, bits = 0u, gs = 0u, wpr = 0u;
    uint32_t scan_blks = 0u, blk_stride = 0u, mask_words = 0u;
    const void*          d_target_w = nullptr;
    const __nv_bfloat16* d_target_s = nullptr;
    const __nv_bfloat16* d_target_b = nullptr;

    /* Owned progressive 4+2-bit asymmetric shadow + 16-band upper-bound L2 norms */
    uint32_t* d_w_q4    = nullptr;
    uint32_t* d_w_q2    = nullptr;
    __half2*  d_w_sc    = nullptr;
    __half*   d_err4_l2 = nullptr;
    __half*   d_err6_l2 = nullptr;
    __half*   d_w_l2    = nullptr;

    /* Owned online scratch buffers (pre-allocated for M <= kMaxM -> CUDA-Graph capturable) */
    int32_t*  d_x_q8      = nullptr;
    float*    d_x_sc      = nullptr;
    int32_t*  d_x_sum     = nullptr;
    float*    d_x_l2      = nullptr;
    float*    d_dx_l2     = nullptr;
    float*    d_approx    = nullptr;
    float*    d_blk_val   = nullptr;
    int32_t*  d_blk_id    = nullptr;
    float*    d_lb        = nullptr;
    int32_t*  d_anchor_id = nullptr;
    int32_t*  d_s1_ids    = nullptr;
    uint32_t* d_s1_cnt    = nullptr;
    uint32_t* d_s1_ovf    = nullptr;
    uint32_t* d_s1_mask   = nullptr;
    int32_t*  d_s2_ids    = nullptr;
    uint32_t* d_s2_cnt    = nullptr;
    uint32_t* d_s2_ovf    = nullptr;

    void destroy() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_w_q4); cf(d_w_q2); cf(d_w_sc); cf(d_err4_l2); cf(d_err6_l2); cf(d_w_l2);
        cf(d_x_q8); cf(d_x_sc); cf(d_x_sum); cf(d_x_l2); cf(d_dx_l2);
        cf(d_approx); cf(d_blk_val); cf(d_blk_id);
        cf(d_lb); cf(d_anchor_id);
        cf(d_s1_ids); cf(d_s1_cnt); cf(d_s1_ovf); cf(d_s1_mask);
        cf(d_s2_ids); cf(d_s2_cnt); cf(d_s2_ovf);
        target_kind = CERT_TARGET_NONE;
        V = K = bits = gs = wpr = scan_blks = blk_stride = mask_words = 0u;
        d_target_w = nullptr; d_target_s = nullptr; d_target_b = nullptr;
    }

    cudaError_t launch_build_shadow(cudaStream_t stream = nullptr) const {
        const dim3 grid((V + 7u) / 8u);
        if (target_kind == CERT_TARGET_BF16) {
            k_cert_build_shadow<0><<<grid, 256, 0, stream>>>(
                d_target_w, d_target_s, d_target_b, d_w_q4, d_w_q2, d_w_sc,
                d_err4_l2, d_err6_l2, d_w_l2, V, K, bits, gs, wpr);
        } else if (bits == 4u && gs >= 8u && ((reinterpret_cast<uintptr_t>(d_target_w) & 3ULL) == 0ULL)) {
            k_cert_build_shadow<1><<<grid, 256, 0, stream>>>(
                d_target_w, d_target_s, d_target_b, d_w_q4, d_w_q2, d_w_sc,
                d_err4_l2, d_err6_l2, d_w_l2, V, K, bits, gs, wpr);
        } else if (bits == 6u && gs >= 8u) {
            k_cert_build_shadow<2><<<grid, 256, 0, stream>>>(
                d_target_w, d_target_s, d_target_b, d_w_q4, d_w_q2, d_w_sc,
                d_err4_l2, d_err6_l2, d_w_l2, V, K, bits, gs, wpr);
        } else if (bits == 8u && gs >= 8u && ((wpr & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(d_target_w) & 7ULL) == 0ULL)) {
            k_cert_build_shadow<3><<<grid, 256, 0, stream>>>(
                d_target_w, d_target_s, d_target_b, d_w_q4, d_w_q2, d_w_sc,
                d_err4_l2, d_err6_l2, d_w_l2, V, K, bits, gs, wpr);
        } else {
            k_cert_build_shadow<4><<<grid, 256, 0, stream>>>(
                d_target_w, d_target_s, d_target_b, d_w_q4, d_w_q2, d_w_sc,
                d_err4_l2, d_err6_l2, d_w_l2, V, K, bits, gs, wpr);
        }
        return cudaGetLastError();
    }

    cudaError_t build_internal(
        CertTargetKind kind,
        const void* d_w, const __nv_bfloat16* d_s, const __nv_bfloat16* d_b,
        uint32_t vocab, uint32_t hidden, uint32_t qbits, uint32_t qgs, uint32_t qwpr,
        cudaStream_t stream)
    {
        destroy();
        if (vocab == 0u || hidden == 0u || (hidden & 31u) != 0u || !d_w) {
            return cudaErrorInvalidValue;
        }
        target_kind = kind;
        V = vocab; K = hidden; bits = qbits; gs = qgs; wpr = qwpr;
        d_target_w = d_w; d_target_s = d_s; d_target_b = d_b;

        const uint32_t n_g32 = K >> 5u;
        scan_blks  = (V + 15u) / 16u;
        blk_stride = (scan_blks > kRefineBlocks) ? scan_blks : kRefineBlocks;
        mask_words = (V + 31u) / 32u;

        auto alloc = [&](auto** ptr, size_t count) -> cudaError_t {
            return cudaMalloc(ptr, count * sizeof(**ptr));
        };
        cudaError_t err = cudaSuccess;
        if ((err = alloc(&d_w_q4,      static_cast<size_t>(V) * (K >> 3u)))          != cudaSuccess) goto fail;
        if ((err = alloc(&d_w_q2,      static_cast<size_t>(V) * (K >> 4u)))          != cudaSuccess) goto fail;
        if ((err = alloc(&d_w_sc,      static_cast<size_t>(V) * n_g32))              != cudaSuccess) goto fail;
        if ((err = alloc(&d_err4_l2,   static_cast<size_t>(V) * 16u))                != cudaSuccess) goto fail;
        if ((err = alloc(&d_err6_l2,   static_cast<size_t>(V) * 16u))                != cudaSuccess) goto fail;
        if ((err = alloc(&d_w_l2,      static_cast<size_t>(V) * 16u))                != cudaSuccess) goto fail;
        if ((err = alloc(&d_x_q8,      static_cast<size_t>(kMaxM) * (K >> 2u)))      != cudaSuccess) goto fail;
        if ((err = alloc(&d_x_sc,      static_cast<size_t>(kMaxM) * n_g32))          != cudaSuccess) goto fail;
        if ((err = alloc(&d_x_sum,     static_cast<size_t>(kMaxM) * n_g32))          != cudaSuccess) goto fail;
        if ((err = alloc(&d_x_l2,      static_cast<size_t>(kMaxM) * 16u))            != cudaSuccess) goto fail;
        if ((err = alloc(&d_dx_l2,     static_cast<size_t>(kMaxM) * 16u))            != cudaSuccess) goto fail;
        if ((err = alloc(&d_approx,    static_cast<size_t>(kMaxM) * V))              != cudaSuccess) goto fail;
        if ((err = alloc(&d_blk_val,   static_cast<size_t>(kMaxM) * blk_stride))     != cudaSuccess) goto fail;
        if ((err = alloc(&d_blk_id,    static_cast<size_t>(kMaxM) * blk_stride))     != cudaSuccess) goto fail;
        if ((err = alloc(&d_lb,        kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_anchor_id, kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_s1_ids,    static_cast<size_t>(kMaxM) * kMaxS1Cands))    != cudaSuccess) goto fail;
        if ((err = alloc(&d_s1_cnt,    kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_s1_ovf,    kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_s1_mask,   static_cast<size_t>(kMaxM) * mask_words))     != cudaSuccess) goto fail;
        if ((err = alloc(&d_s2_ids,    static_cast<size_t>(kMaxM) * kMaxS2Cands))    != cudaSuccess) goto fail;
        if ((err = alloc(&d_s2_cnt,    kMaxM))                                       != cudaSuccess) goto fail;
        if ((err = alloc(&d_s2_ovf,    kMaxM))                                       != cudaSuccess) goto fail;

        if ((err = launch_build_shadow(stream)) != cudaSuccess) goto fail;
        return cudaSuccess;
    fail:
        destroy();
        return err;
    }

    cudaError_t build_bf16(
        const __nv_bfloat16* d_w, uint32_t vocab, uint32_t hidden, cudaStream_t stream = nullptr)
    {
        return build_internal(CERT_TARGET_BF16, d_w, nullptr, nullptr, vocab, hidden, 16u, 32u, hidden >> 1u, stream);
    }

    cudaError_t build_affine(
        const uint32_t* d_w, const __nv_bfloat16* d_s, const __nv_bfloat16* d_b,
        uint32_t vocab, uint32_t hidden, uint32_t qbits, uint32_t qgs, uint32_t qwpr,
        cudaStream_t stream = nullptr)
    {
        return build_internal(CERT_TARGET_AFFINE, d_w, d_s, d_b, vocab, hidden, qbits, qgs, qwpr, stream);
    }

    /* 100% GPU-resident progressive 4+2-bit PDL certified argmax pass (M in [1..16], zero host syncs, CUDA-Graph safe).
     * When d_pairs_out != nullptr (TP > 1 Block-16 sharded lm_head), writes packed64(val, global_id) for RoCE gather! */
    cudaError_t run_argmax_impl(
        const float* d_x, uint32_t M, int32_t* d_argmax_out,
        uint64_t* d_pairs_out, uint32_t tp_rank, uint32_t tp_ws,
        cudaStream_t stream = nullptr, bool enable_pdl = true) const
    {
        if (target_kind == CERT_TARGET_NONE || M == 0u || M > kMaxM || !d_x || (!d_argmax_out && !d_pairs_out)) {
            return cudaErrorInvalidValue;
        }

        be_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
            k_cert_quant_x, d_x, d_x_q8, d_x_sc, d_x_sum, d_x_l2, d_dx_l2, M, K);

        if (M == 1u) {
            be_launch_pdl(stream, dim3(scan_blks), dim3(256u), 0, enable_pdl,
                k_cert_dp4a_scan<1>, d_w_q4, d_w_sc, d_x_q8, d_x_sc, d_x_sum,
                d_approx, d_blk_val, d_blk_id, M, V, K);
        } else if (M <= 8u) {
            be_launch_pdl(stream, dim3(scan_blks), dim3(256u), 0, enable_pdl,
                k_cert_dp4a_scan<8>, d_w_q4, d_w_sc, d_x_q8, d_x_sc, d_x_sum,
                d_approx, d_blk_val, d_blk_id, M, V, K);
        } else {
            be_launch_pdl(stream, dim3(scan_blks), dim3(256u), 0, enable_pdl,
                k_cert_dp4a_scan<16>, d_w_q4, d_w_sc, d_x_q8, d_x_sc, d_x_sum,
                d_approx, d_blk_val, d_blk_id, M, V, K);
        }

        be_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
            k_cert_eval_anchor, static_cast<uint32_t>(target_kind), d_target_w, d_target_s, d_target_b,
            d_x, d_blk_val, d_blk_id, d_lb, d_anchor_id, d_s1_cnt, d_s1_ovf, d_s2_cnt, d_s2_ovf,
            M, scan_blks, scan_blks, K, bits, gs, wpr);

        be_launch_pdl(stream, dim3((V + 255u) / 256u), dim3(256u), 0, enable_pdl,
            k_cert_filter_cands, d_approx, d_err4_l2, d_w_l2, d_x_l2, d_dx_l2, d_lb,
            d_s1_ids, d_s1_cnt, d_s1_ovf, d_s1_mask, M, V, kMaxS1Cands, mask_words);

        be_launch_pdl(stream, dim3(kRefineBlocks, M), dim3(256u), 0, enable_pdl,
            k_cert_refine_q2_blocks, d_w_q2, d_w_sc, d_err6_l2, d_w_l2,
            d_x_q8, d_x_sc, d_x_sum, d_x_l2, d_dx_l2, d_approx, d_lb,
            d_s1_ids, d_s1_cnt, d_s1_ovf, d_s1_mask, d_s2_ids, d_s2_cnt, d_s2_ovf,
            M, V, K, kMaxS1Cands, kMaxS2Cands, mask_words, kSmallThresh);

        be_launch_pdl(stream, dim3(kRefineBlocks, M), dim3(256u), 0, enable_pdl,
            k_cert_exact_overflow_blocks, static_cast<uint32_t>(target_kind), d_target_w, d_target_s, d_target_b,
            d_x, d_s1_cnt, d_s1_ovf, d_s1_mask, d_s2_ids, d_s2_cnt, d_s2_ovf,
            d_blk_val, d_blk_id, M, V, K, bits, gs, wpr, kMaxS2Cands, mask_words, kRefineBlocks, kSmallThresh);

        be_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
            k_cert_exact_survivors, static_cast<uint32_t>(target_kind), d_target_w, d_target_s, d_target_b,
            d_x, d_lb, d_anchor_id, d_s1_ids, d_s1_cnt, d_s1_ovf, d_s2_ids, d_s2_cnt, d_s2_ovf,
            d_blk_val, d_blk_id, d_argmax_out, d_pairs_out, tp_rank, tp_ws,
            M, kRefineBlocks, kRefineBlocks, K, bits, gs, wpr, kMaxS1Cands, kMaxS2Cands, kSmallThresh);

        return cudaGetLastError();
    }

    cudaError_t run_argmax(
        const float* d_x, uint32_t M, int32_t* d_argmax_out, cudaStream_t stream = nullptr) const
    {
        return run_argmax_impl(d_x, M, d_argmax_out, nullptr, 0u, 1u, stream, true);
    }

    cudaError_t run_argmax_sharded_b16(
        const float* d_x, uint32_t M, uint32_t tp_rank, uint32_t tp_ws,
        uint64_t* d_pairs_out, cudaStream_t stream = nullptr) const
    {
        return run_argmax_impl(d_x, M, nullptr, d_pairs_out, tp_rank, tp_ws, stream, true);
    }
};

/* Convenience host launchers with optional PDL support */
inline cudaError_t launch_fast_jangh2_linear_hmma(
    const uint32_t* w, const __half* scales, const float* x_had, float* y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr,
    cudaStream_t stream = nullptr, bool enable_pdl = false)
{
    const dim3 grid((N + 31u) / 32u, (M + 15u) / 16u);
    return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl,
                         k_fast_jangh2_linear_hmma, w, scales, x_had, y, M, N, K, wpr);
}

inline cudaError_t launch_fast_jangh2_fused_gu_swiglu_h32_hmma(
    const uint32_t* wg, const __half* sg, const uint32_t* wu, const __half* su,
    const float* x_had, float* act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr,
    uint32_t act_kind, float clamp_limit, bool do_out_fwht32,
    cudaStream_t stream = nullptr, bool enable_pdl = false)
{
    const dim3 grid((N + 31u) / 32u, (M + 15u) / 16u);
    return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl,
                         k_fast_jangh2_fused_gu_swiglu_h32_hmma,
                         wg, sg, wu, su, x_had, act_out, M, N, K, wpr,
                         act_kind, clamp_limit, do_out_fwht32);
}

template <int BITS>
inline cudaError_t launch_fast_affine_linear_hmma(
    const uint32_t* w, const __nv_bfloat16* scales, const __nv_bfloat16* biases,
    const float* x, float* y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr,
    cudaStream_t stream = nullptr, bool enable_pdl = false)
{
    if (gs < 32u || (gs & 31u) != 0u) return cudaErrorInvalidValue;
    const dim3 grid((N + 31u) / 32u, (M + 15u) / 16u);
    return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl,
                         k_fast_affine_linear_hmma<BITS>, w, scales, biases, x, y, M, N, K, gs, wpr);
}

template <int BITS>
inline cudaError_t launch_fast_affine_fused_gu_swiglu_hmma(
    const uint32_t* wg, const __nv_bfloat16* sg, const __nv_bfloat16* bg,
    const uint32_t* wu, const __nv_bfloat16* su, const __nv_bfloat16* bu,
    const float* x, float* act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t wpr,
    uint32_t act_kind, float clamp_limit,
    cudaStream_t stream = nullptr, bool enable_pdl = false)
{
    if (gs < 32u || (gs & 31u) != 0u) return cudaErrorInvalidValue;
    const dim3 grid((N + 31u) / 32u, (M + 15u) / 16u);
    return be_launch_pdl(stream, grid, dim3(128u), 0, enable_pdl,
                         k_fast_affine_fused_gu_swiglu_hmma<BITS>,
                         wg, sg, bg, wu, su, bu, x, act_out, M, N, K, gs, wpr, act_kind, clamp_limit);
}

} // namespace bloodengine::spark::fast

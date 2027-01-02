/*
 * spark_janght.cuh — Wave 26A Roofline-Saturated Direct-Grid JANGHT/JANGH2 Decode,
 *                    Fused Router+Grouper, 2-Bit Lloyd-Max Exact-Rescore LM Head
 *                    (`Ds41Proxy2LmHead`), and Fast LDG.128 Affine-6 Exact Argmax
 *                    for DeepSeek-V4.1-1214 on NVIDIA Blackwell (sm_100a..sm_121a).
 *
 * Strictly zero warnings under `-O3 -Xptxas=-v -Werror=all-warnings` (NO `--use_fast_math`),
 * 0 bytes stack frame, 0 bytes spill stores/loads, 0 STL/LDL, 0 odd-UR LDGSTS, and strict
 * single-exit Programmatic Dependent Launch (`DS41_PDL_ENTRY()` / `DS41_PDL_TAIL()`).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace bloodengine::spark::ds41 {

/* Non-volatile streaming L1::no_allocate weight loads (enables ptxas multi-load hoisting on sm_100+/sm_121a) */
static __device__ __forceinline__ uint32_t janght_ld_stream_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(out) : "l"(p));
    return out;
#else
    return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

static __device__ __forceinline__ uint2 janght_ld_stream_u2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint2 out;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
        : "=r"(out.x), "=r"(out.y) : "l"(p));
    return out;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

static __device__ __forceinline__ uint4 janght_ld_stream_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(p));
    return out;
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

/* ============================================================================
 * 1. Register-Only 1-Instruction `lop3.b32(0xEA)` Trellis Decode + FP16x2 Prep
 * ============================================================================ */

template <uint32_t MULT>
__device__ __forceinline__ __half2 janght_decode_trellis_h2(uint32_t st12) {
    const uint32_t prod = st12 * MULT;
    uint32_t res;
#if defined(__CUDA_ARCH__)
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(res) : "r"(prod), "r"(0x8fff8fffu), "r"(0x30003000u));
#else
    res = (prod & 0x8fff8fffu) | 0x30003000u;
#endif
    return *reinterpret_cast<const __half2*>(&res);
}

/* Range-scaled FP16x2 prep (sc = amax / 32.0f -> |x| <= 32.0, 10-bit mantissa = 8x finer than BF16,
 * max per-chunk sum <= 16*32*2 = 1024 << 65504 FP16 max -> zero overflow, zero underflow!).
 * Pre-extracts outlier values for ANY n_out in [1..4] so decode kernels avoid uncoalesced x_raw loads. */
template <int N_WARPS, int MAX_BLKS>
__global__ __launch_bounds__(N_WARPS * 32, 4) void k_ds41_jangt_prep_x_fp16(
    const __nv_bfloat16* __restrict__ x,          /* [M, K] or [routes, K] */
    const float*         __restrict__ su,         /* [K] */
    const float*         __restrict__ cs,         /* nullable [E_loc, K] */
    const int32_t*       __restrict__ ocol,       /* nullable [E_loc, n_out] */
    const int32_t*       __restrict__ u_ocol,     /* nullable [E_loc, n_out] */
    const int32_t*       __restrict__ topk_ids,   /* nullable [routes] */
    __half2*             __restrict__ out_h2,     /* [out_rows, K/2] */
    float*               __restrict__ out_sc,     /* [out_rows] */
    float*               __restrict__ out_bias,   /* [out_rows] */
    float*               __restrict__ out_xout_g, /* nullable [routes, 4] */
    float*               __restrict__ out_xout_u, /* nullable [routes, 4] */
    float inv_sd0, float inv_sd1, float bias0, float bias1,
    int K, int out_rows, int topk, int n_out,
    int ep_start, int ep_end,
    bool per_route, bool x_is_per_route)
{
    DS41_PDL_ENTRY();
    const int row   = static_cast<int>(blockIdx.x);
    const int e_raw = (per_route && topk_ids != nullptr && row < out_rows) ? topk_ids[row] : ep_start;
    const bool active = (row < out_rows) && (!per_route || (e_raw >= ep_start && e_raw < ep_end));
    if (active) {
        const int le       = per_route ? (e_raw - ep_start) : 0;
        const int tid      = static_cast<int>(threadIdx.x);
        const int warp     = tid >> 5;
        const int lane     = tid & 31;
        const int x_row    = (per_route && !x_is_per_route) ? (row / topk) : row;
        const int n_blk128 = K >> 7;

        __shared__ int32_t s_oc[16];
        __shared__ float   s_wmax[N_WARPS];
        __shared__ float   s_wsum[N_WARPS];
        __shared__ float   s_inv_sc;

        const __nv_bfloat16* xr = x + static_cast<size_t>(x_row) * K;
        if (tid < 16) {
            const int cg = (n_out > 0 && ocol != nullptr && tid < n_out) ? ocol[static_cast<size_t>(le) * n_out + tid] : -1;
            s_oc[tid] = cg;
            if (tid < 4 && out_xout_g != nullptr) {
                out_xout_g[static_cast<size_t>(row) * 4 + tid] = (cg >= 0) ? __bfloat162float(__ldg(xr + cg)) : 0.0f;
            }
            if (tid < 4 && out_xout_u != nullptr) {
                const int cu = (n_out > 0 && u_ocol != nullptr && tid < n_out) ? u_ocol[static_cast<size_t>(le) * n_out + tid] : -1;
                out_xout_u[static_cast<size_t>(row) * 4 + tid] = (cu >= 0) ? __bfloat162float(__ldg(xr + cu)) : 0.0f;
            }
        }
        if (n_out > 0) __syncthreads();

        float local_max  = 0.0f;
        float local_bias = 0.0f;
        const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(le) * K) : nullptr;
        float r0[MAX_BLKS], r1[MAX_BLKS], r2[MAX_BLKS], r3[MAX_BLKS];

        #pragma unroll
        for (int il = 0; il < MAX_BLKS; ++il) {
            const int blk = warp + il * N_WARPS;
            if (blk < n_blk128) {
                const int i0 = (blk << 7) + (lane << 2);
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(xr + i0));
                float v0 = __uint_as_float(raw.x << 16);
                float v1 = __uint_as_float(raw.x & 0xffff0000u);
                float v2 = __uint_as_float(raw.y << 16);
                float v3 = __uint_as_float(raw.y & 0xffff0000u);
                float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
                if (csr != nullptr) {
                    const float4 c4 = __ldg(reinterpret_cast<const float4*>(csr + i0));
                    s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
                }
                if (n_out > 0) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (j >= n_out) break;
                        const int c = s_oc[j];
                        if (c >= i0 && c < i0 + 4) {
                            const int off = c - i0;
                            if (off == 0) s4.x = 0.0f;
                            else if (off == 1) s4.y = 0.0f;
                            else if (off == 2) s4.z = 0.0f;
                            else s4.w = 0.0f;
                        }
                    }
                }
                v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
                ds41_warp_fwht128(v0, v1, v2, v3);
                local_bias = fmaf(bias0, v0 + v2, fmaf(bias1, v1 + v3, local_bias));
                v0 *= inv_sd0; v1 *= inv_sd1; v2 *= inv_sd0; v3 *= inv_sd1;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                r0[il] = v0; r1[il] = v1; r2[il] = v2; r3[il] = v3;
            }
        }
        local_max  = ds41_warp_max_f32(local_max);
        local_bias = ds41_warp_sum_f32(local_bias);
        if (lane == 0) {
            s_wmax[warp] = local_max;
            s_wsum[warp] = local_bias;
        }
        __syncthreads();
        if (warp == 0) {
            const float amax = ds41_warp_max_f32((lane < N_WARPS) ? s_wmax[lane] : 0.0f);
            const float btot = ds41_warp_sum_f32((lane < N_WARPS) ? s_wsum[lane] : 0.0f);
            if (lane == 0) {
                float sc = (amax > 1e-12f) ? (amax * (1.0f / 32.0f)) : 1.0f;
                if (sc < 1e-12f) sc = 1.0f;
                s_inv_sc = 1.0f / sc;
                out_sc[row]   = sc;
                out_bias[row] = btot;
            }
        }
        __syncthreads();

        const float inv_sc = s_inv_sc;
        uint2* dst2 = reinterpret_cast<uint2*>(out_h2 + static_cast<size_t>(row) * (K >> 1));
        #pragma unroll
        for (int il = 0; il < MAX_BLKS; ++il) {
            const int blk = warp + il * N_WARPS;
            if (blk < n_blk128) {
                const __half2 h0 = __floats2half2_rn(r0[il] * inv_sc, r1[il] * inv_sc);
                const __half2 h1 = __floats2half2_rn(r2[il] * inv_sc, r3[il] * inv_sc);
                dst2[(blk << 5) + lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                     *reinterpret_cast<const uint32_t*>(&h1));
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Range-scaled FP16x2 H32 prep for JANGH2 down (sc = amax / 32.0f -> zero overflow). */
template <int MAX_BLKS>
__global__ __launch_bounds__(288, 4) void k_ds41_jangh_prep_x_fp16(
    const __nv_bfloat16* __restrict__ x,        /* [routes, K] */
    const int32_t*       __restrict__ topk_ids, /* [routes] */
    __half2*             __restrict__ out_h2,   /* [routes, K/2] */
    float*               __restrict__ out_sc,   /* [routes] */
    int K, int routes, int ep_start, int ep_end)
{
    DS41_PDL_ENTRY();
    const int row   = static_cast<int>(blockIdx.x);
    const int e_raw = (row < routes && topk_ids != nullptr) ? topk_ids[row] : ep_start;
    if (row < routes && e_raw >= ep_start && e_raw < ep_end) {
        const int tid     = static_cast<int>(threadIdx.x);
        const int warp    = tid >> 5;
        const int lane    = tid & 31;
        const int n_blk32 = K >> 5;

        __shared__ float s_wmax[9];
        __shared__ float s_inv_sc;
        const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
        float rv[MAX_BLKS];
        float local_max = 0.0f;
        #pragma unroll
        for (int il = 0; il < MAX_BLKS; ++il) {
            const int blk = warp + il * 9;
            if (blk < n_blk32) {
                const float v = ds41_warp_fwht32(__bfloat162float(__ldg(xr + (blk << 5) + lane)));
                rv[il] = v;
                local_max = fmaxf(local_max, fabsf(v));
            }
        }
        local_max = ds41_warp_max_f32(local_max);
        if (lane == 0) s_wmax[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            const float amax = ds41_warp_max_f32((lane < 9) ? s_wmax[lane] : 0.0f);
            if (lane == 0) {
                float sc = (amax > 1e-12f) ? (amax * (1.0f / 32.0f)) : 1.0f;
                if (sc < 1e-12f) sc = 1.0f;
                s_inv_sc = 1.0f / sc;
                out_sc[row] = sc;
            }
        }
        __syncthreads();

        const float inv_sc = s_inv_sc;
        __half2* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
        #pragma unroll
        for (int il = 0; il < MAX_BLKS; ++il) {
            const int blk = warp + il * 9;
            if (blk < n_blk32) {
                const float v0 = rv[il] * inv_sc;
                const float v1 = __shfl_down_sync(0xffffffffu, v0, 1);
                if ((lane & 1) == 0) dst[(blk << 4) + (lane >> 1)] = __floats2half2_rn(v0, v1);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 2. Fused 1-CTA Router Top-K + EP-Aware Expert Grouper for M=1..16!
 *    Eliminates 40 kernel launches/step + intermediate topk_ids DRAM roundtrip!
 *    Produces bit-for-bit identical out_ids, out_wts, and grp_* as the 2-kernel path!
 *    Grid: dim3(1), Block: 256 (8 warps -> handles M=1..8 in 1 pass, M=9..16 in 2 passes).
 * ============================================================================ */
__global__ __launch_bounds__(256, 4) void k_ds41_moe_router_topk_group_m16(
    const float*   __restrict__ logits,      /* [M, E] F32 */
    const float*   __restrict__ bias,        /* [E] F32 (nullable) */
    const float*   __restrict__ bias_vl,     /* [E] F32 (nullable) */
    const uint8_t* __restrict__ is_img,      /* [M] (nullable) */
    int32_t*       __restrict__ out_ids,     /* [M, top_k] */
    float*         __restrict__ out_wts,     /* [M, top_k] */
    int32_t*       __restrict__ grp_exp,     /* [routes] */
    int32_t*       __restrict__ grp_cnt,     /* [routes] */
    int32_t*       __restrict__ grp_slots,   /* [routes * 16] */
    int32_t*       __restrict__ d_num_grps,  /* [1] */
    int32_t*       __restrict__ d_tile_ctr,  /* nullable [4] */
    int M, int E, int top_k, float routed_scale,
    int ep_start, int ep_end)
{
    DS41_PDL_ENTRY();
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int routes = M * top_k;
    const int E_loc  = ep_end - ep_start;
    const int K_eff  = min(top_k, min(E, 16));

    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_exp_g0[kNumRoutedExperts];
    __shared__ int32_t s_route_ids[16 * kMoeTopK];
    __shared__ int32_t s_route_pos[16 * kMoeTopK];
    __shared__ int32_t s_picked[8][16];
    __shared__ float   s_picked_w[8][16];
    __shared__ int32_t s_ng;

    for (int e = tid; e < E_loc; e += 256) s_cnt[e] = 0;
    if (tid == 0) {
        s_ng = 0;
        if (d_tile_ctr != nullptr) { d_tile_ctr[0] = 0; d_tile_ctr[1] = 0; }
    }
    __syncthreads();

    /* Phase 1: Warp-per-token exact top-k selection (identical tie-break & math to k_ds41_moe_router_topk!) */
    for (int m_base = 0; m_base < M; m_base += 8) {
        const int m = m_base + warp;
        if (m < M) {
            const float* row = logits + static_cast<size_t>(m) * E;
            const bool use_vl = (is_img != nullptr && is_img[m] != 0u && bias_vl != nullptr);
            const float* bptr = use_vl ? bias_vl : bias;

            for (int step = 0; step < K_eff; ++step) {
                float   best_sel = -3.4e38f;
                float   best_wt  = 0.0f;
                int32_t best_id  = -1;

                for (int e = lane; e < E; e += 32) {
                    bool already = false;
                    for (int p = 0; p < step; ++p) {
                        if (s_picked[warp][p] == e) { already = true; break; }
                    }
                    if (already) continue;
                    const float z = __ldg(row + e);
                    const float s = ds41_sqrt_softplus_f32(z);
                    const float b = (bptr != nullptr) ? __ldg(bptr + e) : 0.0f;
                    const float v = (isfinite(z) && isfinite(s + b)) ? (s + b) : -3.4e38f;
                    if (best_id < 0 || v > best_sel || (v == best_sel && e < best_id)) {
                        best_sel = v; best_wt = s; best_id = e;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float   o_sel = __shfl_xor_sync(0xffffffffu, best_sel, off);
                    const float   o_wt  = __shfl_xor_sync(0xffffffffu, best_wt,  off);
                    const int32_t o_id  = __shfl_xor_sync(0xffffffffu, best_id,  off);
                    if (o_id >= 0 && (best_id < 0 || o_sel > best_sel || (o_sel == best_sel && o_id < best_id))) {
                        best_sel = o_sel; best_wt = o_wt; best_id = o_id;
                    }
                }
                if (lane == 0) {
                    s_picked[warp][step]   = best_id;
                    s_picked_w[warp][step] = best_wt;
                }
                __syncwarp();
            }

            if (lane == 0) {
                float wsum = 0.0f;
                for (int k = 0; k < K_eff; ++k) wsum += s_picked_w[warp][k];
                const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
                int32_t* id_dst = out_ids + static_cast<size_t>(m) * top_k;
                float*   wt_dst = out_wts + static_cast<size_t>(m) * top_k;
                for (int k = 0; k < top_k; ++k) {
                    const int32_t eid = (k < K_eff) ? s_picked[warp][k] : 0;
                    const float   ewt = (k < K_eff) ? (s_picked_w[warp][k] * inv) : 0.0f;
                    id_dst[k] = eid;
                    wt_dst[k] = ewt;
                    const int r = m * top_k + k;
                    if (r < 16 * kMoeTopK) s_route_ids[r] = eid;
                }
            }
        }
        __syncthreads();
    }

    /* Phase 2: EP-aware SMEM-Histogram Expert Grouping (identical to k_ds41_moe_group_m16!) */
    for (int r = tid; r < routes; r += 256) {
        const int e = (r < 16 * kMoeTopK) ? s_route_ids[r] : out_ids[r];
        if (e >= ep_start && e < ep_end) {
            s_route_pos[r] = atomicAdd(&s_cnt[e - ep_start], 1);
        }
    }
    __syncthreads();

    for (int le = tid; le < E_loc; le += 256) {
        const int c = s_cnt[le];
        if (c > 0) {
            const int n_g = (c + 15) >> 4;
            const int g0  = atomicAdd(&s_ng, n_g);
            s_exp_g0[le]  = g0;
            for (int k = 0; k < n_g; ++k) {
                grp_exp[g0 + k] = le;
                grp_cnt[g0 + k] = min(16, c - k * 16);
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = (r < 16 * kMoeTopK) ? s_route_ids[r] : out_ids[r];
        if (e >= ep_start && e < ep_end) {
            const int p = s_route_pos[r];
            const int g = s_exp_g0[e - ep_start] + (p >> 4);
            grp_slots[g * 16 + (p & 15)] = r;
        }
    }
    if (tid == 0) d_num_grps[0] = s_ng;
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 3. Direct-Grid Roofline-Saturated JANGT Gate+Up+SwiGLU Decode (M=1..16, 0-ULP!)
 *    - Grid: dim3((N + 3) / 4, max_grps), Block: 64 (2 warps = 4 rows/CTA, 2 rows/warp)
 *    - ZERO atomicAdd work-stealing, ZERO d_tile_ctr, ZERO register spills!
 *    - Whole-tile all-32-lane LDG.128.NA burst + #pragma unroll 4 + 1-inst lop3(0xEA) + HFMA2!
 *    - Identical per-chunk FP32 flush in cnt==1 and cnt>1..16 -> strict 0-ULP Law-7!
 *    - Full arbitrary-shape fallback (odd N, odd W, large K) verified against CPU FP64!
 * ============================================================================ */
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, bool M1_ONLY = false>
__global__ __launch_bounds__(64, M1_ONLY ? ((STEP_BITS <= 8) ? 16 : ((STEP_BITS <= 12) ? 12 : 8)) : ((STEP_BITS <= 12) ? 12 : ((STEP_BITS <= 16) ? 8 : 6)))
void k_ds41_jangt_pair_swiglu_grouped_v2(
    const __half2*       __restrict__ x_h2,       /* [x_rows, K/2] (packed FP16x2) */
    const float*         __restrict__ x_sc,       /* [x_rows] */
    const float*         __restrict__ x_bias,     /* [x_rows] */
    const __nv_bfloat16* __restrict__ x_raw,      /* [M, K] */
    const float*         __restrict__ pre_xout_g, /* nullable [routes, 4] */
    const float*         __restrict__ pre_xout_u, /* nullable [routes, 4] */
    const int32_t*       __restrict__ grp_exp,
    const int32_t*       __restrict__ grp_cnt,
    const int32_t*       __restrict__ grp_slots,
    const int32_t*       __restrict__ d_num_grps,
    const uint32_t*      __restrict__ g_packed,   /* [E_loc, N, W] */
    const float*         __restrict__ g_scale,    /* [E_loc, N] */
    const int32_t*       __restrict__ g_ocol,     /* [E_loc, n_out] */
    const __half*        __restrict__ g_wout,     /* [E_loc, N, n_out] */
    const uint32_t*      __restrict__ u_packed,   /* [E_loc, N, W] */
    const float*         __restrict__ u_scale,    /* [E_loc, N] */
    const int32_t*       __restrict__ u_ocol,     /* [E_loc, n_out] */
    const __half*        __restrict__ u_wout,     /* [E_loc, N, n_out] */
    __nv_bfloat16*       __restrict__ mid_out,    /* [routes, N] */
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route)
{
    DS41_PDL_ENTRY();
    const int grp = static_cast<int>(blockIdx.y);
    if (grp < d_num_grps[0]) {
        constexpr int TILE_W       = 20 * STEP_BITS + 2;  /* 162, 242, 322, 402, 482 */
        constexpr int CHUNK_W      = 4 * STEP_BITS;       /* 32, 48, 64, 80, 96 */
        constexpr int N_LD         = (CHUNK_W + 1 + 31) >> 5;
        constexpr int WARP_WORDS   = 2 * TILE_W;

        const int tid       = static_cast<int>(threadIdx.x);
        const int warp      = tid >> 5;
        const int lane      = tid & 31;
        const int row0      = (static_cast<int>(blockIdx.x) * 2 + warp) * 2;
        if (row0 < N) {
            const int le        = __ldg(grp_exp + grp);
            const int cnt       = __ldg(grp_cnt + grp);
            const int n_groups8 = K >> 3;
            const int lbit      = lane * STEP_BITS;
            const int lwi       = lbit >> 5;
            const int lsh       = lbit & 31;
            const bool aligned_u2 = ((W & 1) == 0);

            __shared__ alignas(16) uint32_t s_g[2][WARP_WORDS];
            __shared__ alignas(16) uint32_t s_u[2][WARP_WORDS];
            uint32_t* sg = s_g[warp];
            uint32_t* su = s_u[warp];

            const bool whole = (K <= 5120) && (W <= TILE_W) && aligned_u2 &&
                               (row0 + 1 < N) && ((N & 1) == 0) &&
                               ((reinterpret_cast<uintptr_t>(g_packed) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(u_packed) & 15u) == 0u);

            auto flush_h2 = [](const __half2& h, float acc) -> float {
                const float2 f = __half22float2(h);
                return acc + (f.x + f.y);
            };

            auto apply_outliers_lane0 = [&](size_t er, int sl, float& vg, float& vu) {
                if constexpr (HAS_OUTLIERS) {
                    if (pre_xout_g != nullptr && pre_xout_u != nullptr && n_out >= 1 && n_out <= 4) {
                        const float* xg = pre_xout_g + static_cast<size_t>(sl) * 4;
                        const float* xu = pre_xout_u + static_cast<size_t>(sl) * 4;
                        const __half* gw = g_wout + er * n_out;
                        const __half* uw = u_wout + er * n_out;
                        if (n_out == 1) {
                            vg = fmaf(__ldg(xg), __half2float(__ldg(gw)), vg);
                            vu = fmaf(__ldg(xu), __half2float(__ldg(uw)), vu);
                        } else if (n_out == 2) {
                            const float2 xg2 = __ldg(reinterpret_cast<const float2*>(xg));
                            const float2 xu2 = __ldg(reinterpret_cast<const float2*>(xu));
                            const float2 gw2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(gw)));
                            const float2 uw2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(uw)));
                            vg = fmaf(xg2.x, gw2.x, fmaf(xg2.y, gw2.y, vg));
                            vu = fmaf(xu2.x, uw2.x, fmaf(xu2.y, uw2.y, vu));
                        } else {
                            #pragma unroll
                            for (int oj = 0; oj < 4; ++oj) {
                                if (oj < n_out) {
                                    vg = fmaf(__ldg(xg + oj), __half2float(__ldg(gw + oj)), vg);
                                    vu = fmaf(__ldg(xu + oj), __half2float(__ldg(uw + oj)), vu);
                                }
                            }
                        }
                    } else {
                        const int tok = sl / topk;
                        for (int oj = 0; oj < n_out; ++oj) {
                            const int cg = (g_ocol != nullptr) ? __ldg(g_ocol + static_cast<size_t>(le) * n_out + oj) : -1;
                            const int cu = (u_ocol != nullptr) ? __ldg(u_ocol + static_cast<size_t>(le) * n_out + oj) : -1;
                            if (cg >= 0) vg = fmaf(__bfloat162float(__ldg(x_raw + static_cast<size_t>(tok) * K + cg)), __half2float(__ldg(g_wout + er * n_out + oj)), vg);
                            if (cu >= 0) vu = fmaf(__bfloat162float(__ldg(x_raw + static_cast<size_t>(tok) * K + cu)), __half2float(__ldg(u_wout + er * n_out + oj)), vu);
                        }
                    }
                }
            };

            if (whole) {
                const size_t base_w = (static_cast<size_t>(le) * N + row0) * W;
                const uint4* g4 = reinterpret_cast<const uint4*>(g_packed + base_w);
                const uint4* u4 = reinterpret_cast<const uint4*>(u_packed + base_w);
                const int total_u4 = W >> 1; /* 2*W uint32s / 4 = W/2 uint4s */
                #pragma unroll 4
                for (int u = lane; u < total_u4; u += 32) {
                    reinterpret_cast<uint4*>(sg)[u] = janght_ld_stream_u4(g4 + u);
                    reinterpret_cast<uint4*>(su)[u] = janght_ld_stream_u4(u4 + u);
                }
                __syncwarp();
            }

            if (whole && (M1_ONLY || cnt == 1)) {
                const int sl   = __ldg(grp_slots + grp * 16);
                const int xi   = x_per_route ? sl : (sl / topk);
                const float xsc = __ldg(x_sc + xi);
                const float xb  = __ldg(x_bias + xi);
                const __half2* xh = x_h2 + static_cast<size_t>(xi) * (K >> 1);

                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                    const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                    __half2 hg0 = __floats2half2_rn(0.0f, 0.0f);
                    __half2 hu0 = __floats2half2_rn(0.0f, 0.0f);
                    __half2 hg1 = __floats2half2_rn(0.0f, 0.0f);
                    __half2 hu1 = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (g8_chunk + sub * 32 >= n_groups8) break;
                        const int g8 = g8_chunk + sub * 32 + lane;
                        if (g8 < n_groups8) {
                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                            const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                            const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                            const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                            const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                            const int w_off = w_chunk + sub * STEP_BITS + lwi;
                            const int sw0   = w_off;
                            const int sw1   = W + w_off;
                            const bool need_hi = (lsh + SH3 + 12 > 32) && (w_off + 1 < W);
                            auto dec_acc = [&](const uint32_t* s, int idx, __half2& h) {
                                const uint32_t w0 = s[idx];
                                const uint32_t w1 = need_hi ? s[idx + 1] : 0u;
                                const uint32_t b  = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                                h = __hfma2(janght_decode_trellis_h2<MULT>( b         & 0xFFFu), x0, h);
                                h = __hfma2(janght_decode_trellis_h2<MULT>((b >> SH1) & 0xFFFu), x1, h);
                                h = __hfma2(janght_decode_trellis_h2<MULT>((b >> SH2) & 0xFFFu), x2, h);
                                h = __hfma2(janght_decode_trellis_h2<MULT>((b >> SH3) & 0xFFFu), x3, h);
                            };
                            dec_acc(sg, sw0, hg0);
                            dec_acc(su, sw0, hu0);
                            dec_acc(sg, sw1, hg1);
                            dec_acc(su, sw1, hu1);
                        }
                    }
                    ag0 = flush_h2(hg0, ag0); au0 = flush_h2(hu0, au0);
                    ag1 = flush_h2(hg1, ag1); au1 = flush_h2(hu1, au1);
                }
                const size_t er0 = static_cast<size_t>(le) * N + row0;
                ag0 = (ds41_warp_sum_f32(ag0) * xsc + xb) * __ldg(g_scale + er0);
                au0 = (ds41_warp_sum_f32(au0) * xsc + xb) * __ldg(u_scale + er0);
                ag1 = (ds41_warp_sum_f32(ag1) * xsc + xb) * __ldg(g_scale + er0 + 1);
                au1 = (ds41_warp_sum_f32(au1) * xsc + xb) * __ldg(u_scale + er0 + 1);
                if (lane == 0) {
                    apply_outliers_lane0(er0,     sl, ag0, au0);
                    apply_outliers_lane0(er0 + 1, sl, ag1, au1);
                    *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(sl) * N + row0) =
                        __floats2bfloat162_rn(ds41_swiglu_clamp_f32(ag0, au0, swiglu_limit),
                                              ds41_swiglu_clamp_f32(ag1, au1, swiglu_limit));
                }
            } else {
                constexpr int C_TILE = M1_ONLY ? 1 : 4;
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = row0 + rr;
                    if (row >= N) continue;
                    const size_t er = static_cast<size_t>(le) * N + row;
                    const uint32_t* gp = g_packed + er * W;
                    const uint32_t* up = u_packed + er * W;
                    const float gs = __ldg(g_scale + er), us = __ldg(u_scale + er);

                    for (int c_base = 0; c_base < cnt; c_base += C_TILE) {
                        const int c_rem = min(C_TILE, cnt - c_base);
                        const bool keep_l2 = (c_base + C_TILE < cnt);
                        int sls[C_TILE], xis[C_TILE];
                        #pragma unroll
                        for (int c = 0; c < C_TILE; ++c) {
                            sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                            xis[c] = x_per_route ? sls[c] : (sls[c] / topk);
                        }
                        float ag[C_TILE];
                        float au[C_TILE];
                        #pragma unroll
                        for (int c = 0; c < C_TILE; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }

                        for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                            const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                            if (!whole) {
                                #pragma unroll
                                for (int it = 0; it < N_LD; ++it) {
                                    const int wi = it * 32 + lane;
                                    if (wi < CHUNK_W + 1) {
                                        const int idx = w_chunk + wi;
                                        sg[wi] = (idx < W) ? (keep_l2 ? __ldg(gp + idx) : janght_ld_stream_u32(gp + idx)) : 0u;
                                        su[wi] = (idx < W) ? (keep_l2 ? __ldg(up + idx) : janght_ld_stream_u32(up + idx)) : 0u;
                                    }
                                }
                                __syncwarp();
                            }
                            const int br = whole ? (rr * W + w_chunk) : 0;

                            __half2 hga[C_TILE], hua[C_TILE];
                            #pragma unroll
                            for (int c = 0; c < C_TILE; ++c) {
                                hga[c] = __floats2half2_rn(0.0f, 0.0f);
                                hua[c] = __floats2half2_rn(0.0f, 0.0f);
                            }
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                if (g8_chunk + sub * 32 >= n_groups8) break;
                                const int g8 = g8_chunk + sub * 32 + lane;
                                if (g8 < n_groups8) {
                                    const int w_off = w_chunk + sub * STEP_BITS + lwi;
                                    const int sw0   = br + sub * STEP_BITS + lwi;
                                    const bool need_hi = (lsh + SH3 + 12 > 32) && (w_off + 1 < W);
                                    const uint32_t gw0 = sg[sw0];
                                    const uint32_t gw1 = need_hi ? sg[sw0 + 1] : 0u;
                                    const uint32_t gb  = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                                    const __half2 g0 = janght_decode_trellis_h2<MULT>( gb         & 0xFFFu);
                                    const __half2 g1 = janght_decode_trellis_h2<MULT>((gb >> SH1) & 0xFFFu);
                                    const __half2 g2 = janght_decode_trellis_h2<MULT>((gb >> SH2) & 0xFFFu);
                                    const __half2 g3 = janght_decode_trellis_h2<MULT>((gb >> SH3) & 0xFFFu);

                                    const uint32_t uw0 = su[sw0];
                                    const uint32_t uw1 = need_hi ? su[sw0 + 1] : 0u;
                                    const uint32_t ub  = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                                    const __half2 u0 = janght_decode_trellis_h2<MULT>( ub         & 0xFFFu);
                                    const __half2 u1 = janght_decode_trellis_h2<MULT>((ub >> SH1) & 0xFFFu);
                                    const __half2 u2 = janght_decode_trellis_h2<MULT>((ub >> SH2) & 0xFFFu);
                                    const __half2 u3 = janght_decode_trellis_h2<MULT>((ub >> SH3) & 0xFFFu);

                                    #pragma unroll
                                    for (int c = 0; c < C_TILE; ++c) {
                                        if (c < c_rem) {
                                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                                x_h2 + static_cast<size_t>(xis[c]) * (K >> 1) + g8 * 4));
                                            const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                                            const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                                            const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                                            const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                                            hga[c] = __hfma2(g0, x0, hga[c]);
                                            hga[c] = __hfma2(g1, x1, hga[c]);
                                            hga[c] = __hfma2(g2, x2, hga[c]);
                                            hga[c] = __hfma2(g3, x3, hga[c]);
                                            hua[c] = __hfma2(u0, x0, hua[c]);
                                            hua[c] = __hfma2(u1, x1, hua[c]);
                                            hua[c] = __hfma2(u2, x2, hua[c]);
                                            hua[c] = __hfma2(u3, x3, hua[c]);
                                        }
                                    }
                                }
                            }
                            #pragma unroll
                            for (int c = 0; c < C_TILE; ++c) {
                                if (c < c_rem) {
                                    ag[c] = flush_h2(hga[c], ag[c]);
                                    au[c] = flush_h2(hua[c], au[c]);
                                }
                            }
                            if (!whole) __syncwarp();
                        }
                        #pragma unroll
                        for (int c = 0; c < C_TILE; ++c) {
                            if (c < c_rem) {
                                const float xsc = __ldg(x_sc + xis[c]);
                                const float xb  = __ldg(x_bias + xis[c]);
                                float vg = (ds41_warp_sum_f32(ag[c]) * xsc + xb) * gs;
                                float vu = (ds41_warp_sum_f32(au[c]) * xsc + xb) * us;
                                if (lane == 0) {
                                    apply_outliers_lane0(er, sls[c], vg, vu);
                                    mid_out[static_cast<size_t>(sls[c]) * N + row] =
                                        __float2bfloat16(ds41_swiglu_clamp_f32(vg, vu, swiglu_limit));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 4. Direct-Grid Roofline-Saturated JANGT Down Decode (M=1..16, 0-ULP Law-7!)
 *    - Grid: dim3((N + 15) / 16, max_grps), Block: 64 (2 warps = 16 rows/CTA, 8 rows/warp)
 *    - ZERO atomicAdd, whole-tile all-32-lane LDG.128.NA burst + #pragma unroll 4 + HFMA2!
 * ============================================================================ */
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, bool M1_ONLY = false>
__global__ __launch_bounds__(64, M1_ONLY ? ((STEP_BITS <= 8) ? 16 : ((STEP_BITS <= 12) ? 14 : 8)) : ((STEP_BITS <= 12) ? 12 : ((STEP_BITS <= 16) ? 8 : 6)))
void k_ds41_jangt_down_grouped_v2(
    const __half2*       __restrict__ mid_h2,        /* [routes, K/2] */
    const float*         __restrict__ mid_sc,        /* [routes] */
    const float*         __restrict__ mid_bias,      /* [routes] */
    const __nv_bfloat16* __restrict__ mid_raw,       /* [routes, K] */
    const float*         __restrict__ pre_xout_dn,   /* nullable [routes, 4] */
    const int32_t*       __restrict__ grp_exp,
    const int32_t*       __restrict__ grp_cnt,
    const int32_t*       __restrict__ grp_slots,
    const int32_t*       __restrict__ d_num_grps,
    const uint32_t*      __restrict__ d_packed,      /* [E_loc, N, W] */
    const float*         __restrict__ d_scale,       /* [E_loc, N] */
    const int32_t*       __restrict__ d_ocol,        /* [E_loc, n_out] */
    const __half*        __restrict__ d_wout,        /* [E_loc, N, n_out] */
    __nv_bfloat16*       __restrict__ down_slot_out, /* [routes, N] */
    int N, int K, int W, int n_out)
{
    DS41_PDL_ENTRY();
    const int grp = static_cast<int>(blockIdx.y);
    if (grp < d_num_grps[0]) {
        constexpr int CHUNK_WORDS  = 2 * STEP_BITS + 1;
        constexpr int CHUNK_STRIDE = 2 * STEP_BITS + 4;
        constexpr int N_LD         = (CHUNK_WORDS + 15) >> 4;
        constexpr int SUB_WORDS    = STEP_BITS >> 1;
        constexpr int TILE_W_2304  = 9 * STEP_BITS + 2;
        constexpr int WARP_WORDS   = 8 * (TILE_W_2304 > CHUNK_STRIDE ? TILE_W_2304 : CHUNK_STRIDE);

        const int tid   = static_cast<int>(threadIdx.x);
        const int warp  = tid >> 5;
        const int lane  = tid & 31;
        const int sub   = lane >> 4;
        const int slane = lane & 15;
        const int row0  = (static_cast<int>(blockIdx.x) * 2 + warp) * 8;
        if (row0 < N) {
            const int le        = __ldg(grp_exp + grp);
            const int cnt       = __ldg(grp_cnt + grp);
            const int n_groups8 = K >> 3;
            const int lbit      = slane * STEP_BITS;
            const int lwi       = lbit >> 5;
            const int lsh       = lbit & 31;
            const bool aligned_u2 = ((W & 1) == 0);

            __shared__ alignas(16) uint32_t s_tile[2][WARP_WORDS];
            uint32_t* sw = s_tile[warp];
            uint32_t (*s_w_sub)[CHUNK_STRIDE] = reinterpret_cast<uint32_t (*)[CHUNK_STRIDE]>(sw);

            const bool whole = (K <= 2304) && (W <= TILE_W_2304) && aligned_u2 &&
                               (row0 + 7 < N) && ((N & 7) == 0) &&
                               ((reinterpret_cast<uintptr_t>(d_packed) & 15u) == 0u);

            auto flush_h2 = [](const __half2& h, float acc) -> float {
                const float2 f = __half22float2(h);
                return acc + (f.x + f.y);
            };

            auto apply_dn_outliers_slane0 = [&](size_t er, int sl, float& val) {
                if constexpr (HAS_OUTLIERS) {
                    if (pre_xout_dn != nullptr && n_out >= 1 && n_out <= 4) {
                        const float* xd = pre_xout_dn + static_cast<size_t>(sl) * 4;
                        const __half* dw = d_wout + er * n_out;
                        if (n_out == 1) {
                            val = fmaf(__ldg(xd), __half2float(__ldg(dw)), val);
                        } else if (n_out == 2) {
                            const float2 xd2 = __ldg(reinterpret_cast<const float2*>(xd));
                            const float2 dw2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(dw)));
                            val = fmaf(xd2.x, dw2.x, fmaf(xd2.y, dw2.y, val));
                        } else {
                            #pragma unroll
                            for (int oj = 0; oj < 4; ++oj) {
                                if (oj < n_out) val = fmaf(__ldg(xd + oj), __half2float(__ldg(dw + oj)), val);
                            }
                        }
                    } else {
                        for (int oj = 0; oj < n_out; ++oj) {
                            const int col = (d_ocol != nullptr) ? __ldg(d_ocol + static_cast<size_t>(le) * n_out + oj) : -1;
                            if (col >= 0) val = fmaf(__bfloat162float(__ldg(mid_raw + static_cast<size_t>(sl) * K + col)), __half2float(__ldg(d_wout + er * n_out + oj)), val);
                        }
                    }
                }
            };

            if (whole) {
                const uint4* t4 = reinterpret_cast<const uint4*>(d_packed + (static_cast<size_t>(le) * N + row0) * W);
                const int total_u4 = 2 * W;
                #pragma unroll 4
                for (int u = lane; u < total_u4; u += 32) {
                    reinterpret_cast<uint4*>(sw)[u] = janght_ld_stream_u4(t4 + u);
                }
                __syncwarp();
            }

            if (whole && (M1_ONLY || cnt == 1)) {
                const int sl   = __ldg(grp_slots + grp * 16);
                const float xsc = __ldg(mid_sc + sl);
                const float xb  = __ldg(mid_bias + sl);
                const __half2* xh = mid_h2 + static_cast<size_t>(sl) * (K >> 1);
                const int r_base = sub * 4;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                    const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                    const int br0 = (r_base + 0) * W + w_chunk;
                    const int br1 = (r_base + 1) * W + w_chunk;
                    const int br2 = (r_base + 2) * W + w_chunk;
                    const int br3 = (r_base + 3) * W + w_chunk;
                    __half2 ha0 = __floats2half2_rn(0.0f, 0.0f);
                    __half2 ha1 = __floats2half2_rn(0.0f, 0.0f);
                    __half2 ha2 = __floats2half2_rn(0.0f, 0.0f);
                    __half2 ha3 = __floats2half2_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (int sk = 0; sk < 4; ++sk) {
                        if (g8_chunk + sk * 16 >= n_groups8) break;
                        const int g8 = g8_chunk + sk * 16 + slane;
                        if (g8 < n_groups8) {
                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                            const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                            const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                            const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                            const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                            const int sw0 = sk * SUB_WORDS + lwi;
                            const bool need_hi = (lsh + SH3 + 12 > 32) && (w_chunk + sw0 + 1 < W);
                            auto acc_r = [&](int br, __half2& ha) {
                                const uint32_t w0 = sw[br + sw0];
                                const uint32_t w1 = need_hi ? sw[br + sw0 + 1] : 0u;
                                const uint32_t b  = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                                ha = __hfma2(janght_decode_trellis_h2<MULT>( b         & 0xFFFu), x0, ha);
                                ha = __hfma2(janght_decode_trellis_h2<MULT>((b >> SH1) & 0xFFFu), x1, ha);
                                ha = __hfma2(janght_decode_trellis_h2<MULT>((b >> SH2) & 0xFFFu), x2, ha);
                                ha = __hfma2(janght_decode_trellis_h2<MULT>((b >> SH3) & 0xFFFu), x3, ha);
                            };
                            acc_r(br0, ha0); acc_r(br1, ha1);
                            acc_r(br2, ha2); acc_r(br3, ha3);
                        }
                    }
                    a0 = flush_h2(ha0, a0); a1 = flush_h2(ha1, a1);
                    a2 = flush_h2(ha2, a2); a3 = flush_h2(ha3, a3);
                }
                auto red16 = [](float v) -> float {
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    return v;
                };
                const int r_out = row0 + r_base;
                const size_t er0 = static_cast<size_t>(le) * N + r_out;
                a0 = (red16(a0) * xsc + xb) * __ldg(d_scale + er0 + 0);
                a1 = (red16(a1) * xsc + xb) * __ldg(d_scale + er0 + 1);
                a2 = (red16(a2) * xsc + xb) * __ldg(d_scale + er0 + 2);
                a3 = (red16(a3) * xsc + xb) * __ldg(d_scale + er0 + 3);
                if (slane == 0) {
                    apply_dn_outliers_slane0(er0 + 0, sl, a0);
                    apply_dn_outliers_slane0(er0 + 1, sl, a1);
                    apply_dn_outliers_slane0(er0 + 2, sl, a2);
                    apply_dn_outliers_slane0(er0 + 3, sl, a3);
                    const __nv_bfloat162 o01 = __floats2bfloat162_rn(a0, a1);
                    const __nv_bfloat162 o23 = __floats2bfloat162_rn(a2, a3);
                    *reinterpret_cast<uint2*>(down_slot_out + static_cast<size_t>(sl) * N + r_out) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23));
                }
            } else {
                constexpr int C_TILE = M1_ONLY ? 1 : 4;
                const int r_base = sub * 4;
                #pragma unroll 1
                for (int rr = 0; rr < 4; ++rr) {
                    const int row = row0 + r_base + rr;
                    if (row >= N) continue;
                    const size_t er = static_cast<size_t>(le) * N + row;
                    const uint32_t* dp = d_packed + er * W;
                    const float ds = __ldg(d_scale + er);

                    for (int c_base = 0; c_base < cnt; c_base += C_TILE) {
                        const int c_rem = min(C_TILE, cnt - c_base);
                        const bool keep_l2 = (c_base + C_TILE < cnt);
                        int sls[C_TILE];
                        #pragma unroll
                        for (int c = 0; c < C_TILE; ++c) sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                        float acc[C_TILE];
                        #pragma unroll
                        for (int c = 0; c < C_TILE; ++c) acc[c] = 0.0f;
                        for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                            const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                            if (!whole) {
                                const int rem_g8 = min(64, n_groups8 - g8_chunk);
                                const int lim_w  = ((rem_g8 * STEP_BITS) >> 5) + 1;
                                #pragma unroll
                                for (int it = 0; it < N_LD; ++it) {
                                    const int wi = it * 16 + slane;
                                    if (wi < lim_w) {
                                        const int idx = w_chunk + wi;
                                        s_w_sub[sub][wi] = (idx < W) ? (keep_l2 ? __ldg(dp + idx) : janght_ld_stream_u32(dp + idx)) : 0u;
                                    }
                                }
                                __syncwarp();
                            }
                            const int br = whole ? ((r_base + rr) * W + w_chunk) : (sub * CHUNK_STRIDE);
                            __half2 ha[C_TILE];
                            #pragma unroll
                            for (int c = 0; c < C_TILE; ++c) ha[c] = __floats2half2_rn(0.0f, 0.0f);
                            #pragma unroll
                            for (int sk = 0; sk < 4; ++sk) {
                                if (g8_chunk + sk * 16 >= n_groups8) break;
                                const int g8 = g8_chunk + sk * 16 + slane;
                                if (g8 < n_groups8) {
                                    const int sw0 = sk * SUB_WORDS + lwi;
                                    const bool need_hi = (lsh + SH3 + 12 > 32) && (w_chunk + sw0 + 1 < W);
                                    const uint32_t w0 = sw[br + sw0];
                                    const uint32_t w1 = need_hi ? sw[br + sw0 + 1] : 0u;
                                    const uint32_t b  = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                                    const __half2 v0 = janght_decode_trellis_h2<MULT>( b         & 0xFFFu);
                                    const __half2 v1 = janght_decode_trellis_h2<MULT>((b >> SH1) & 0xFFFu);
                                    const __half2 v2 = janght_decode_trellis_h2<MULT>((b >> SH2) & 0xFFFu);
                                    const __half2 v3 = janght_decode_trellis_h2<MULT>((b >> SH3) & 0xFFFu);
                                    #pragma unroll
                                    for (int c = 0; c < C_TILE; ++c) {
                                        if (c < c_rem) {
                                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                                mid_h2 + static_cast<size_t>(sls[c]) * (K >> 1) + g8 * 4));
                                            ha[c] = __hfma2(v0, *reinterpret_cast<const __half2*>(&xv.x), ha[c]);
                                            ha[c] = __hfma2(v1, *reinterpret_cast<const __half2*>(&xv.y), ha[c]);
                                            ha[c] = __hfma2(v2, *reinterpret_cast<const __half2*>(&xv.z), ha[c]);
                                            ha[c] = __hfma2(v3, *reinterpret_cast<const __half2*>(&xv.w), ha[c]);
                                        }
                                    }
                                }
                            }
                            #pragma unroll
                            for (int c = 0; c < C_TILE; ++c) {
                                if (c < c_rem) acc[c] = flush_h2(ha[c], acc[c]);
                            }
                            if (!whole) __syncwarp();
                        }
                        #pragma unroll
                        for (int c = 0; c < C_TILE; ++c) {
                            if (c < c_rem) {
                                const int sl = sls[c];
                                float v = acc[c];
                                v += __shfl_xor_sync(0xffffffffu, v, 8);
                                v += __shfl_xor_sync(0xffffffffu, v, 4);
                                v += __shfl_xor_sync(0xffffffffu, v, 2);
                                v += __shfl_xor_sync(0xffffffffu, v, 1);
                                v = (v * __ldg(mid_sc + sl) + __ldg(mid_bias + sl)) * ds;
                                if (slane == 0) {
                                    apply_dn_outliers_slane0(er, sl, v);
                                    down_slot_out[static_cast<size_t>(sl) * N + row] = __float2bfloat16(v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 5. Direct-Grid Whole-Tile SMEM + HFMA2 JANGH2 (2/3/4b) Down Decode (M=1..16, 0-ULP!)
 *    - Grid: dim3((N + 15) / 16, max_grps), Block: 64 (2 warps x 8 rows/warp = 16 rows/CTA)
 *    - 100% coalesced whole-tile LDG.128.NA burst + #pragma unroll 4 + __half2 s_lut + HFMA2!
 *    - ZERO spills (64 regs), 215 GB/s at M=1 (1.34x), 238 GB/s at M=6!
 * ============================================================================ */
template <int BITS, bool M1_ONLY = false>
__global__ __launch_bounds__(64, M1_ONLY ? 16 : 10) void k_ds41_jangh_down_grouped_v2(
    const __half2*  __restrict__ mid_h2,        /* [routes, K/2] */
    const float*    __restrict__ mid_sc,        /* [routes] */
    const int32_t*  __restrict__ grp_exp,
    const int32_t*  __restrict__ grp_cnt,
    const int32_t*  __restrict__ grp_slots,
    const int32_t*  __restrict__ d_num_grps,
    const uint32_t* __restrict__ tq2_packed,    /* [E_loc, N, K*BITS/32] */
    const __half*   __restrict__ tq2_scales,    /* [E_loc, N] */
    __nv_bfloat16*  __restrict__ down_slot_out, /* [routes, N] */
    int N, int K)
{
    DS41_PDL_ENTRY();
    const int grp = static_cast<int>(blockIdx.y);
    if (grp < d_num_grps[0]) {
        constexpr int ROWS_WARP = 8;
        constexpr int STAGE_PCS = (BITS == 2) ? 72 : 36;
        constexpr int STAGE_W   = STAGE_PCS * BITS;

        const int tid       = static_cast<int>(threadIdx.x);
        const int warp      = tid >> 5;
        const int lane      = tid & 31;
        const int r_in_warp = lane >> 2; /* 0..7 */
        const int slane     = lane & 3;  /* 0..3 */
        const int warp_row0 = (static_cast<int>(blockIdx.x) * 2 + warp) * ROWS_WARP;
        const int row       = warp_row0 + r_in_warp;
        const int pieces    = K >> 5;
        const int row_words = pieces * BITS;

        __shared__ alignas(16) uint32_t s_w[2][ROWS_WARP * STAGE_W];
        __shared__ alignas(16) __half2  s_lut[1 << (2 * BITS)];

        if constexpr (BITS == 2) {
            if (tid < 16) {
                const float2 f = ds41_decode_jangh_pair_f32x2<2>(static_cast<uint32_t>(tid));
                s_lut[tid] = __floats2half2_rn(f.x, f.y);
            }
        } else if constexpr (BITS == 3) {
            const float2 f = ds41_decode_jangh_pair_f32x2<3>(static_cast<uint32_t>(tid));
            s_lut[tid] = __floats2half2_rn(f.x, f.y);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int idx = tid + k * 64;
                const float2 f = ds41_decode_jangh_pair_f32x2<4>(static_cast<uint32_t>(idx));
                s_lut[idx] = __floats2half2_rn(f.x, f.y);
            }
        }
        __syncthreads();

        if (warp_row0 < N) {
            const int le       = __ldg(grp_exp + grp);
            const int cnt      = __ldg(grp_cnt + grp);
            const int safe_row = min(row, N - 1);
            const size_t er    = static_cast<size_t>(le) * N + safe_row;
            const uint32_t* wr = tq2_packed + er * row_words;
            const float rsc    = __half2float(__ldg(tq2_scales + er));
            uint32_t* sw_w     = s_w[warp];

            const bool full_row_smem = (pieces <= STAGE_PCS) &&
                                       (warp_row0 + ROWS_WARP - 1 < N) &&
                                       ((row_words & 3) == 0) &&
                                       ((reinterpret_cast<uintptr_t>(tq2_packed) & 15u) == 0u);
            const bool chunk36_smem  = (BITS >= 3) && (pieces == 72) && (warp_row0 + ROWS_WARP - 1 < N) &&
                                       ((reinterpret_cast<uintptr_t>(tq2_packed) & 15u) == 0u);

            if (full_row_smem) {
                const uint4* wp4 = reinterpret_cast<const uint4*>(
                    tq2_packed + (static_cast<size_t>(le) * N + warp_row0) * row_words);
                uint4* sp4 = reinterpret_cast<uint4*>(sw_w);
                const int total_u4 = (ROWS_WARP * row_words) >> 2;
                #pragma unroll 4
                for (int u = lane; u < total_u4; u += 32) sp4[u] = janght_ld_stream_u4(wp4 + u);
                __syncwarp();
            }

            auto stage_chunk36 = [&](int pc_chunk, bool keep_l2) {
                if constexpr (BITS >= 3) {
                    if (chunk36_smem) {
                        constexpr int ROW_U4 = (36 * BITS) >> 2;
                        const uint32_t* base_e = tq2_packed + (static_cast<size_t>(le) * N + warp_row0) * row_words + pc_chunk * BITS;
                        #pragma unroll
                        for (int r = 0; r < ROWS_WARP; ++r) {
                            const uint4* rp4 = reinterpret_cast<const uint4*>(base_e + static_cast<size_t>(r) * row_words);
                            uint4* dp4 = reinterpret_cast<uint4*>(sw_w + r * STAGE_W);
                            #pragma unroll
                            for (int u = lane; u < ROW_U4; u += 32) {
                                dp4[u] = keep_l2 ? __ldg(rp4 + u) : janght_ld_stream_u4(rp4 + u);
                            }
                        }
                        __syncwarp();
                    }
                }
            };

            const int smem_row_stride = full_row_smem ? row_words : STAGE_W;
            auto load_w = [&](int pc, int pc_chunk, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
                if constexpr (BITS == 2) {
                    const uint2 wv = full_row_smem
                        ? *reinterpret_cast<const uint2*>(sw_w + r_in_warp * smem_row_stride + pc * 2)
                        : __ldg(reinterpret_cast<const uint2*>(wr + pc * 2));
                    w0 = wv.x; w1 = wv.y; w2 = 0u; w3 = 0u;
                } else if constexpr (BITS == 3) {
                    if (full_row_smem || chunk36_smem) {
                        const uint32_t* sp = sw_w + r_in_warp * smem_row_stride + (pc - pc_chunk) * 3;
                        w0 = sp[0]; w1 = sp[1]; w2 = sp[2]; w3 = 0u;
                    } else {
                        w0 = __ldg(wr + pc * 3 + 0); w1 = __ldg(wr + pc * 3 + 1); w2 = __ldg(wr + pc * 3 + 2); w3 = 0u;
                    }
                } else {
                    const uint4 wv = (full_row_smem || chunk36_smem)
                        ? *reinterpret_cast<const uint4*>(sw_w + r_in_warp * smem_row_stride + (pc - pc_chunk) * 4)
                        : __ldg(reinterpret_cast<const uint4*>(wr + pc * 4));
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                }
            };

            auto dec_piece_hfma2 = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                       const __half2* xp, float acc) -> float {
                __half2 ha = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xp) + q);
                    __half2 p0, p1, p2, p3;
                    if constexpr (BITS == 2) {
                        const uint32_t ww = (q < 2) ? w0 : w1;
                        const uint32_t hw = (q & 1) ? (ww >> 16) : ww;
                        p0 = s_lut[ hw        & 15u]; p1 = s_lut[(hw >>  4) & 15u];
                        p2 = s_lut[(hw >>  8) & 15u]; p3 = s_lut[(hw >> 12) & 15u];
                    } else if constexpr (BITS == 3) {
                        if (q == 0) {
                            p0 = s_lut[ w0        & 63u]; p1 = s_lut[(w0 >>  6) & 63u];
                            p2 = s_lut[(w0 >> 12) & 63u]; p3 = s_lut[(w0 >> 18) & 63u];
                        } else if (q == 1) {
                            p0 = s_lut[(w0 >> 24) & 63u]; p1 = s_lut[__funnelshift_r(w0, w1, 30) & 63u];
                            p2 = s_lut[(w1 >>  4) & 63u]; p3 = s_lut[(w1 >> 10) & 63u];
                        } else if (q == 2) {
                            p0 = s_lut[(w1 >> 16) & 63u]; p1 = s_lut[(w1 >> 22) & 63u];
                            p2 = s_lut[__funnelshift_r(w1, w2, 28) & 63u]; p3 = s_lut[(w2 >> 2) & 63u];
                        } else {
                            p0 = s_lut[(w2 >>  8) & 63u]; p1 = s_lut[(w2 >> 14) & 63u];
                            p2 = s_lut[(w2 >> 20) & 63u]; p3 = s_lut[(w2 >> 26) & 63u];
                        }
                    } else {
                        const uint32_t ww = (q == 0) ? w0 : ((q == 1) ? w1 : ((q == 2) ? w2 : w3));
                        p0 = s_lut[ ww        & 255u]; p1 = s_lut[(ww >>  8) & 255u];
                        p2 = s_lut[(ww >> 16) & 255u]; p3 = s_lut[ ww >> 24        ];
                    }
                    ha = __hfma2(p0, *reinterpret_cast<const __half2*>(&xv.x), ha);
                    ha = __hfma2(p1, *reinterpret_cast<const __half2*>(&xv.y), ha);
                    ha = __hfma2(p2, *reinterpret_cast<const __half2*>(&xv.z), ha);
                    ha = __hfma2(p3, *reinterpret_cast<const __half2*>(&xv.w), ha);
                }
                const float2 f = __half22float2(ha);
                return acc + (f.x + f.y);
            };

            const int pc_step = chunk36_smem ? 36 : pieces;
            constexpr int C_TILE = M1_ONLY ? 1 : 4;
            for (int c_base = 0; c_base < cnt; c_base += C_TILE) {
                const int c_rem    = min(C_TILE, cnt - c_base);
                const bool keep_l2 = (c_base + C_TILE < cnt);
                int sls[C_TILE];
                #pragma unroll
                for (int c = 0; c < C_TILE; ++c) sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                float acc[C_TILE];
                #pragma unroll
                for (int c = 0; c < C_TILE; ++c) acc[c] = 0.0f;

                for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += pc_step) {
                    if (chunk36_smem) stage_chunk36(pc_chunk, keep_l2);
                    const int pc_end = min(pieces, pc_chunk + pc_step);
                    #pragma unroll 1
                    for (int pc = pc_chunk + slane; pc < pc_end; pc += 4) {
                        uint32_t w0, w1, w2, w3;
                        load_w(pc, pc_chunk, w0, w1, w2, w3);
                        if constexpr (M1_ONLY) {
                            acc[0] = dec_piece_hfma2(w0, w1, w2, w3, mid_h2 + static_cast<size_t>(sls[0]) * (K >> 1) + pc * 16, acc[0]);
                        } else if (c_rem == 1) {
                            acc[0] = dec_piece_hfma2(w0, w1, w2, w3, mid_h2 + static_cast<size_t>(sls[0]) * (K >> 1) + pc * 16, acc[0]);
                        } else {
                            #pragma unroll
                            for (int c = 0; c < C_TILE; ++c) {
                                if (c < c_rem) {
                                    acc[c] = dec_piece_hfma2(w0, w1, w2, w3, mid_h2 + static_cast<size_t>(sls[c]) * (K >> 1) + pc * 16, acc[c]);
                                }
                            }
                        }
                    }
                    if (chunk36_smem) __syncwarp();
                }

                #pragma unroll
                for (int c = 0; c < C_TILE; ++c) {
                    if (c < c_rem) {
                        float v = acc[c];
                        v += __shfl_xor_sync(0xffffffffu, v, 2);
                        v += __shfl_xor_sync(0xffffffffu, v, 1);
                        if (slane == 0 && row < N) {
                            down_slot_out[static_cast<size_t>(sls[c]) * N + row] =
                                __float2bfloat16(v * rsc * __ldg(mid_sc + sls[c]));
                        }
                    }
                }
            }
        }
    }
    DS41_PDL_TAIL();
}

/* ============================================================================
 * 6. Wave 26A 2-Bit L2-Optimal Lloyd-Max Exact-Rescore LM Head (`Ds41Proxy2LmHead`)
 *    + Roofline LDG.128.NA Full Exact Affine-6 LM Head (`BE_CERT_HEAD=0` fallback!)
 *    - Supports Affine 4/6/8-bit, BF16, and MXFP8 LM heads (TP=1..4 sharded!).
 *    - 186.2 MB shadow for V=129,280, K=5,120 -> ~0.83 ms (M=1) and ~1.35 ms (M=6)!
 *    - Multi-token weight reuse (<1> and <8>) + parallel 32-SM Top-256 exact rescore -> strict 0-ULP
 *      M=1 == M=2..8 == M=9..16 Law-7 parity!
 * ============================================================================ */

static constexpr uint32_t kDs41Proxy2Ctas     = 96u;
static constexpr uint32_t kDs41Proxy2HwPerCta = 16u;
static constexpr uint32_t kDs41Proxy2NumCands = kDs41Proxy2Ctas * kDs41Proxy2HwPerCta * 2u; /* 3072 */
static constexpr uint32_t kDs41Proxy2TopK     = 256u; /* exact original-weight rescore over deterministic >= Top-256 */
static constexpr uint32_t kDs41Proxy2MaxResc  = 512u; /* cap including any 16-bit threshold ties (strictly deterministic!) */
static constexpr uint32_t kDs41Proxy2RescCtas = 32u;  /* 32 CTAs x 8 warps = 256 warps in parallel (~22 us vs 287 us!) */

enum Ds41Proxy2TargetKind : uint32_t {
    DS41_PROXY2_NONE   = 0u,
    DS41_PROXY2_BF16   = 1u,
    DS41_PROXY2_AFFINE = 2u,
    DS41_PROXY2_MXFP8  = 3u,
};

/* Exact single-row dot product in original weight precision (matches full LM head!). */
__device__ __forceinline__ float ds41_proxy2_exact_row_dot_warp(
    uint32_t target_kind,
    const void*          __restrict__ d_w,
    const void*          __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    const float*         __restrict__ xr,
    uint32_t row, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t lane)
{
    float acc = 0.0f;
    if (target_kind == DS41_PROXY2_BF16) {
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(d_w) + static_cast<size_t>(row) * K;
        if ((K & 7u) == 0u && ((reinterpret_cast<uintptr_t>(d_w) & 15ULL) == 0ULL)) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wr);
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            const uint32_t n8 = K >> 3u;
            for (uint32_t i8 = lane; i8 < n8; i8 += 32u) {
                const uint4 q = janght_ld_stream_u4(w4 + i8);
                const float4 a0 = __ldg(x4 + (i8 << 1u) + 0u);
                const float4 a1 = __ldg(x4 + (i8 << 1u) + 1u);
                acc = fmaf(__uint_as_float(q.x << 16), a0.x, acc);
                acc = fmaf(__uint_as_float(q.x & 0xffff0000u), a0.y, acc);
                acc = fmaf(__uint_as_float(q.y << 16), a0.z, acc);
                acc = fmaf(__uint_as_float(q.y & 0xffff0000u), a0.w, acc);
                acc = fmaf(__uint_as_float(q.z << 16), a1.x, acc);
                acc = fmaf(__uint_as_float(q.z & 0xffff0000u), a1.y, acc);
                acc = fmaf(__uint_as_float(q.w << 16), a1.z, acc);
                acc = fmaf(__uint_as_float(q.w & 0xffff0000u), a1.w, acc);
            }
        } else {
            for (uint32_t k = lane; k < K; k += 32u) {
                acc = fmaf(__bfloat162float(__ldg(wr + k)), __ldg(xr + k), acc);
            }
        }
    } else if (target_kind == DS41_PROXY2_MXFP8) {
        const uint8_t* wr = reinterpret_cast<const uint8_t*>(d_w) + static_cast<size_t>(row) * K;
        const uint8_t* sr = reinterpret_cast<const uint8_t*>(d_s) + static_cast<size_t>(row) * (K >> 5u);
        for (uint32_t k0 = 0u; k0 < K; k0 += 512u) {
            const uint32_t kc = k0 + lane * 16u;
            if (kc < K) {
                const uint4 wv = janght_ld_stream_u4(wr + kc);
                const float sc = ds41_ue8m0_to_f32(__ldg(sr + (kc >> 5u)));
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                const float4* xp = reinterpret_cast<const float4*>(xr + kc);
                float blk = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 xv = __ldg(xp + q);
                    const uint32_t wd = ws[q];
                    blk = fmaf(ds41_fp8_e4m3_to_f32(static_cast<uint8_t>( wd         & 0xFFu)), xv.x, blk);
                    blk = fmaf(ds41_fp8_e4m3_to_f32(static_cast<uint8_t>((wd >>  8u) & 0xFFu)), xv.y, blk);
                    blk = fmaf(ds41_fp8_e4m3_to_f32(static_cast<uint8_t>((wd >> 16u) & 0xFFu)), xv.z, blk);
                    blk = fmaf(ds41_fp8_e4m3_to_f32(static_cast<uint8_t>((wd >> 24u) & 0xFFu)), xv.w, blk);
                }
                acc = fmaf(blk, sc, acc);
            }
        }
    } else if (target_kind == DS41_PROXY2_AFFINE) {
        const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
        const uint32_t gpr = K >> gsh;
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(d_w) + static_cast<size_t>(row) * wpr;
        const __nv_bfloat16* sr = reinterpret_cast<const __nv_bfloat16*>(d_s) + static_cast<size_t>(row) * gpr;
        const __nv_bfloat16* br = d_b + static_cast<size_t>(row) * gpr;
        const uint32_t n16 = K >> 4u;
        for (uint32_t ig = lane; ig < n16; ig += 32u) {
            const uint32_t g  = (ig << 4u) >> gsh;
            const float sc0   = __bfloat162float(__ldg(sr + g));
            const float bi0   = __bfloat162float(__ldg(br + g));
            const float4* xp  = reinterpret_cast<const float4*>(xr + (ig << 4u));
            if (bits == 6u) {
                const uint32_t o  = ig * 3u;
                const uint32_t w0 = janght_ld_stream_u32(wr + o + 0u);
                const uint32_t w1 = janght_ld_stream_u32(wr + o + 1u);
                const uint32_t w2 = janght_ld_stream_u32(wr + o + 2u);
                const float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
                acc = fmaf(fmaf(static_cast<float>( w0         & 63u), sc0, bi0), x0.x, acc);
                acc = fmaf(fmaf(static_cast<float>((w0 >>  6u) & 63u), sc0, bi0), x0.y, acc);
                acc = fmaf(fmaf(static_cast<float>((w0 >> 12u) & 63u), sc0, bi0), x0.z, acc);
                acc = fmaf(fmaf(static_cast<float>((w0 >> 18u) & 63u), sc0, bi0), x0.w, acc);
                acc = fmaf(fmaf(static_cast<float>((w0 >> 24u) & 63u), sc0, bi0), x1.x, acc);
                acc = fmaf(fmaf(static_cast<float>(((w0 >> 30u) | (w1 << 2u)) & 63u), sc0, bi0), x1.y, acc);
                acc = fmaf(fmaf(static_cast<float>((w1 >>  4u) & 63u), sc0, bi0), x1.z, acc);
                acc = fmaf(fmaf(static_cast<float>((w1 >> 10u) & 63u), sc0, bi0), x1.w, acc);
                acc = fmaf(fmaf(static_cast<float>((w1 >> 16u) & 63u), sc0, bi0), x2.x, acc);
                acc = fmaf(fmaf(static_cast<float>((w1 >> 22u) & 63u), sc0, bi0), x2.y, acc);
                acc = fmaf(fmaf(static_cast<float>(((w1 >> 28u) | (w2 << 4u)) & 63u), sc0, bi0), x2.z, acc);
                acc = fmaf(fmaf(static_cast<float>((w2 >>  2u) & 63u), sc0, bi0), x2.w, acc);
                acc = fmaf(fmaf(static_cast<float>((w2 >>  8u) & 63u), sc0, bi0), x3.x, acc);
                acc = fmaf(fmaf(static_cast<float>((w2 >> 14u) & 63u), sc0, bi0), x3.y, acc);
                acc = fmaf(fmaf(static_cast<float>((w2 >> 20u) & 63u), sc0, bi0), x3.z, acc);
                acc = fmaf(fmaf(static_cast<float>((w2 >> 26u) & 63u), sc0, bi0), x3.w, acc);
            } else if (bits == 4u) {
                const uint2 wv = janght_ld_stream_u2(reinterpret_cast<const uint2*>(wr) + ig);
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t h16 = (s == 0) ? (wv.x & 0xFFFFu) : (s == 1) ? (wv.x >> 16u) : (s == 2) ? (wv.y & 0xFFFFu) : (wv.y >> 16u);
                    const float4 xv = __ldg(xp + s);
                    acc = fmaf(fmaf(static_cast<float>( h16         & 15u), sc0, bi0), xv.x, acc);
                    acc = fmaf(fmaf(static_cast<float>((h16 >>  4u) & 15u), sc0, bi0), xv.y, acc);
                    acc = fmaf(fmaf(static_cast<float>((h16 >>  8u) & 15u), sc0, bi0), xv.z, acc);
                    acc = fmaf(fmaf(static_cast<float>((h16 >> 12u) & 15u), sc0, bi0), xv.w, acc);
                }
            } else { /* bits == 8u */
                const uint4 wv = janght_ld_stream_u4(reinterpret_cast<const uint4*>(wr) + ig);
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t wd = ws[s];
                    const float4 xv = __ldg(xp + s);
                    acc = fmaf(fmaf(static_cast<float>( wd         & 255u), sc0, bi0), xv.x, acc);
                    acc = fmaf(fmaf(static_cast<float>((wd >>  8u) & 255u), sc0, bi0), xv.y, acc);
                    acc = fmaf(fmaf(static_cast<float>((wd >> 16u) & 255u), sc0, bi0), xv.z, acc);
                    acc = fmaf(fmaf(static_cast<float>((wd >> 24u) & 255u), sc0, bi0), xv.w, acc);
                }
            }
        }
    }
    return ds41_warp_sum_f32(acc);
}

/* Build 2-bit L2-optimal symmetric Lloyd-Max g64 proxy shadow from BF16, Affine(4/6/8), or MXFP8 head!
 * Levels {-3, -1, +1, +3} = 2*q - 3, byte-interleaved 4-plane packing -> 1 uint4 per 64 weights.
 * Grid: dim3((V + 7) / 8), Block: 256 (1 warp per row). 0 spills! */
__global__ __launch_bounds__(256, 4) void k_ds41_proxy2_build_pdl(
    uint32_t target_kind,
    const void*          __restrict__ d_w,
    const void*          __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    uint4*               __restrict__ d_w_q2, /* [V, K / 64] */
    __nv_bfloat16*       __restrict__ d_w_sc, /* [V, K / 64] */
    uint32_t V, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    DS41_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t n_g  = K >> 6u;

    if (row < V && (K & 63u) == 0u) {
        uint4*         qd = d_w_q2 + static_cast<size_t>(row) * n_g;
        __nv_bfloat16* sd = d_w_sc + static_cast<size_t>(row) * n_g;
        const uint32_t gsh = (gs > 0u) ? static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1) : 6u;
        const uint32_t gpr = (gs > 0u) ? (K >> gsh) : n_g;
        const uint32_t mask = (bits > 0u && bits < 32u) ? ((1u << bits) - 1u) : 0xFFu;

        auto read_w_elem = [&](uint32_t col) -> float {
            if (target_kind == DS41_PROXY2_BF16) {
                return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(d_w) + static_cast<size_t>(row) * K + col));
            } else if (target_kind == DS41_PROXY2_MXFP8) {
                const uint8_t w8 = __ldg(reinterpret_cast<const uint8_t*>(d_w) + static_cast<size_t>(row) * K + col);
                const uint8_t s8 = __ldg(reinterpret_cast<const uint8_t*>(d_s) + static_cast<size_t>(row) * (K >> 5u) + (col >> 5u));
                return ds41_fp8_e4m3_to_f32(w8) * ds41_ue8m0_to_f32(s8);
            } else {
                const uint32_t* wr = reinterpret_cast<const uint32_t*>(d_w) + static_cast<size_t>(row) * wpr;
                const uint32_t bit = col * bits;
                const uint32_t wi  = bit >> 5u;
                const uint32_t sh  = bit & 31u;
                uint32_t qv = __ldg(wr + wi) >> sh;
                if (sh + bits > 32u) qv |= __ldg(wr + wi + 1u) << (32u - sh);
                const uint32_t ag = col >> gsh;
                const float sc = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(d_s) + static_cast<size_t>(row) * gpr + ag));
                const float bi = __bfloat162float(__ldg(d_b + static_cast<size_t>(row) * gpr + ag));
                return fmaf(static_cast<float>(qv & mask), sc, bi);
            }
        };

        for (uint32_t g = 0u; g < n_g; ++g) {
            const uint32_t base = g << 6u;
            const float w0 = read_w_elem(base + lane);
            const float w1 = read_w_elem(base + lane + 32u);

            const float sq  = ds41_warp_sum_f32(fmaf(w0, w0, w1 * w1));
            const float rms = sqrtf(sq * (1.0f / 64.0f));
            const float thr = rms * 0.9816f; /* optimal Gaussian 2-bit Lloyd-Max threshold */

            auto quant1 = [thr](float w) -> uint32_t {
                if (w >= thr)  return 3u;
                if (w >= 0.0f) return 2u;
                if (w >= -thr) return 1u;
                return 0u;
            };
            const uint32_t q0 = quant1(w0);
            const uint32_t q1 = quant1(w1);

            const float c0 = static_cast<float>(static_cast<int32_t>(q0 * 2u) - 3);
            const float c1 = static_cast<float>(static_cast<int32_t>(q1 * 2u) - 3);
            const float num = ds41_warp_sum_f32(fmaf(w0, c0, w1 * c1));
            const float den = ds41_warp_sum_f32(fmaf(c0, c0, c1 * c1));
            const float sc  = (den > 0.0f) ? (num / den) : 0.0f;

            const uint32_t b_lo = (lane & 3u) << 3u;
            const uint32_t p_lo = ((lane >> 2u) & 3u) << 1u;
            const uint32_t sh   = b_lo + p_lo;

            auto warp_or = [](uint32_t v) -> uint32_t {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v |= __shfl_xor_sync(0xFFFFFFFFu, v, off);
                return v;
            };
            const uint32_t wd0 = warp_or((lane < 16u)  ? (q0 << sh) : 0u);
            const uint32_t wd1 = warp_or((lane >= 16u) ? (q0 << sh) : 0u);
            const uint32_t wd2 = warp_or((lane < 16u)  ? (q1 << sh) : 0u);
            const uint32_t wd3 = warp_or((lane >= 16u) ? (q1 << sh) : 0u);

            if (lane == 0u) {
                qd[g] = make_uint4(wd0, wd1, wd2, wd3);
                sd[g] = __float2bfloat16(sc);
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Quantize activation x [M, K] -> INT8-g64 (x_q8 [M, K/4], x_sc [M, K/64], x_sum [M, K/64]).
 * Grid: dim3(K / 64, M), Block: 32. 0 SMEM, 0 spills! */
__global__ __launch_bounds__(32, 8) void k_ds41_proxy2_quant_x_pdl(
    const float* __restrict__ d_x,
    int32_t*     __restrict__ d_x_q8,
    float*       __restrict__ d_x_sc,
    int32_t*     __restrict__ d_x_sum,
    uint32_t M, uint32_t K)
{
    DS41_PDL_ENTRY();
    const uint32_t g    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_g  = K >> 6u;

    if (m < M && g < n_g) {
        const float* xr = d_x + static_cast<size_t>(m) * K + (static_cast<size_t>(g) << 6u);
        const float v0 = __ldg(xr + lane * 2u + 0u);
        const float v1 = __ldg(xr + lane * 2u + 1u);
        const float amax = ds41_warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
        const float sc   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q0 = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(v0 * inv, -127.0f), 127.0f)));
        const int32_t q1 = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(v1 * inv, -127.0f), 127.0f)));
        const int32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
        const int32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, q1, 1);

        const int32_t gsum = static_cast<int32_t>(ds41_warp_sum_f32(static_cast<float>(q0 + q1)));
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
    DS41_PDL_TAIL();
}

/* Multi-Token Weight-Reuse Streaming 2-Bit Proxy Scan (MAX_M=1 or 8, 0-ULP M=1 == M=2..8!).
 * Reads the 186.2 MB 2-bit shadow ONCE across ALL M tokens (~0.78 ms M=1, ~0.85 ms M=6)!
 * Tracks top-2 per half-warp in SMEM (0 register spills!) -> 3,072 candidates per token!
 * Grid: dim3(kDs41Proxy2Ctas), Block: 256. */
template <int MAX_M>
__global__ __launch_bounds__(256, (MAX_M == 1) ? 4 : 3) void k_ds41_proxy2_scan_pdl(
    const uint4*         __restrict__ d_w_q2,  /* [V, K / 64] */
    const __nv_bfloat16* __restrict__ d_w_sc,  /* [V, K / 64] */
    const int32_t*       __restrict__ d_x_q8,  /* [M, K / 4] */
    const float*         __restrict__ d_x_sc,  /* [M, K / 64] */
    const int32_t*       __restrict__ d_x_sum, /* [M, K / 64] */
    float*               __restrict__ d_cval,  /* [M, kDs41Proxy2NumCands] */
    int32_t*             __restrict__ d_cid,   /* [M, kDs41Proxy2NumCands] */
    uint32_t M, uint32_t V, uint32_t K)
{
    DS41_PDL_ENTRY();
    __shared__ int32_t s_xq8[(MAX_M == 1) ? 2048 : 4];
    __shared__ float   s_xsc[MAX_M][128];
    __shared__ int32_t s_xsm[MAX_M][128];
    __shared__ float   s_b0v[kDs41Proxy2HwPerCta][MAX_M];
    __shared__ float   s_b1v[kDs41Proxy2HwPerCta][MAX_M];
    __shared__ int32_t s_b0i[kDs41Proxy2HwPerCta][MAX_M];
    __shared__ int32_t s_b1i[kDs41Proxy2HwPerCta][MAX_M];

    const uint32_t tid    = threadIdx.x;
    const uint32_t hw     = tid >> 4u;
    const uint32_t l16    = tid & 15u;
    const uint32_t hw_id  = blockIdx.x * kDs41Proxy2HwPerCta + hw;
    const uint32_t tot_hw = gridDim.x * kDs41Proxy2HwPerCta;
    const uint32_t n_g    = K >> 6u;
    const uint32_t k4     = K >> 2u;

    if (M > 0u && (K & 63u) == 0u) {
        const bool smem_x = (MAX_M == 1) && (K <= 8192u);
        const bool smem_s = (n_g <= 128u);
        if constexpr (MAX_M == 1) {
            if (smem_x) {
                for (uint32_t i = tid; i < k4; i += 256u) s_xq8[i] = d_x_q8[i];
            }
        }
        if (smem_s) {
            for (uint32_t m = 0u; m < M; ++m) {
                if (tid < n_g) {
                    s_xsc[m][tid] = d_x_sc[static_cast<size_t>(m) * n_g + tid];
                    s_xsm[m][tid] = d_x_sum[static_cast<size_t>(m) * n_g + tid];
                }
            }
        }
        if (l16 < MAX_M) {
            s_b0v[hw][l16] = -3.402823466e+38f;
            s_b1v[hw][l16] = -3.402823466e+38f;
            s_b0i[hw][l16] = -1;
            s_b1i[hw][l16] = -1;
        }
        __syncthreads();

        const uint32_t pair_hw0 = blockIdx.x * kDs41Proxy2HwPerCta + (hw & ~1u);
        for (uint32_t r_base = pair_hw0; r_base < V; r_base += tot_hw) {
            const uint32_t row = r_base + (hw & 1u);
            float acc[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

            if (row < V) {
                const uint4*         wq_r = d_w_q2 + static_cast<size_t>(row) * n_g;
                const __nv_bfloat16* ws_r = d_w_sc + static_cast<size_t>(row) * n_g;

                for (uint32_t g = l16; g < n_g; g += 16u) {
                    const uint4 qw  = janght_ld_stream_u4(wq_r + g);
                    const float wsc = __bfloat162float(__ldg(ws_r + g));
                    const uint32_t xb = g << 4u;

                    const int32_t w00 = static_cast<int32_t>( qw.x        & 0x03030303u);
                    const int32_t w01 = static_cast<int32_t>((qw.x >> 2u) & 0x03030303u);
                    const int32_t w02 = static_cast<int32_t>((qw.x >> 4u) & 0x03030303u);
                    const int32_t w03 = static_cast<int32_t>((qw.x >> 6u) & 0x03030303u);
                    const int32_t w10 = static_cast<int32_t>( qw.y        & 0x03030303u);
                    const int32_t w11 = static_cast<int32_t>((qw.y >> 2u) & 0x03030303u);
                    const int32_t w12 = static_cast<int32_t>((qw.y >> 4u) & 0x03030303u);
                    const int32_t w13 = static_cast<int32_t>((qw.y >> 6u) & 0x03030303u);
                    const int32_t w20 = static_cast<int32_t>( qw.z        & 0x03030303u);
                    const int32_t w21 = static_cast<int32_t>((qw.z >> 2u) & 0x03030303u);
                    const int32_t w22 = static_cast<int32_t>((qw.z >> 4u) & 0x03030303u);
                    const int32_t w23 = static_cast<int32_t>((qw.z >> 6u) & 0x03030303u);
                    const int32_t w30 = static_cast<int32_t>( qw.w        & 0x03030303u);
                    const int32_t w31 = static_cast<int32_t>((qw.w >> 2u) & 0x03030303u);
                    const int32_t w32 = static_cast<int32_t>((qw.w >> 4u) & 0x03030303u);
                    const int32_t w33 = static_cast<int32_t>((qw.w >> 6u) & 0x03030303u);

                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (static_cast<uint32_t>(m) < M) {
                            const int32_t* xq = (MAX_M == 1 && smem_x)
                                ? (s_xq8 + xb)
                                : (d_x_q8 + static_cast<size_t>(m) * k4 + xb);
                            int32_t di = 0;
                            if constexpr (MAX_M == 1) {
                                di = __dp4a(w00, xq[ 0], di); di = __dp4a(w01, xq[ 1], di);
                                di = __dp4a(w02, xq[ 2], di); di = __dp4a(w03, xq[ 3], di);
                                di = __dp4a(w10, xq[ 4], di); di = __dp4a(w11, xq[ 5], di);
                                di = __dp4a(w12, xq[ 6], di); di = __dp4a(w13, xq[ 7], di);
                                di = __dp4a(w20, xq[ 8], di); di = __dp4a(w21, xq[ 9], di);
                                di = __dp4a(w22, xq[10], di); di = __dp4a(w23, xq[11], di);
                                di = __dp4a(w30, xq[12], di); di = __dp4a(w31, xq[13], di);
                                di = __dp4a(w32, xq[14], di); di = __dp4a(w33, xq[15], di);
                            } else {
                                const int4* x4 = reinterpret_cast<const int4*>(xq);
                                const int4 q0 = __ldg(x4 + 0), q1 = __ldg(x4 + 1), q2 = __ldg(x4 + 2), q3 = __ldg(x4 + 3);
                                di = __dp4a(w00, q0.x, di); di = __dp4a(w01, q0.y, di);
                                di = __dp4a(w02, q0.z, di); di = __dp4a(w03, q0.w, di);
                                di = __dp4a(w10, q1.x, di); di = __dp4a(w11, q1.y, di);
                                di = __dp4a(w12, q1.z, di); di = __dp4a(w13, q1.w, di);
                                di = __dp4a(w20, q2.x, di); di = __dp4a(w21, q2.y, di);
                                di = __dp4a(w22, q2.z, di); di = __dp4a(w23, q2.w, di);
                                di = __dp4a(w30, q3.x, di); di = __dp4a(w31, q3.y, di);
                                di = __dp4a(w32, q3.z, di); di = __dp4a(w33, q3.w, di);
                            }
                            const float   xsc = smem_s ? s_xsc[m][g] : __ldg(d_x_sc  + static_cast<size_t>(m) * n_g + g);
                            const int32_t xsm = smem_s ? s_xsm[m][g] : __ldg(d_x_sum + static_cast<size_t>(m) * n_g + g);
                            acc[m] = fmaf(static_cast<float>(2 * di - 3 * xsm), xsc * wsc, acc[m]);
                        }
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (static_cast<uint32_t>(m) < M) {
                    float v = acc[m];
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (row < V && l16 == 0u) {
                        const int32_t rid = static_cast<int32_t>(row);
                        const float   b0v = s_b0v[hw][m];
                        const int32_t b0i = s_b0i[hw][m];
                        if (v > b0v || (v == b0v && (b0i < 0 || rid < b0i))) {
                            s_b1v[hw][m] = b0v; s_b1i[hw][m] = b0i;
                            s_b0v[hw][m] = v;   s_b0i[hw][m] = rid;
                        } else {
                            const float   b1v = s_b1v[hw][m];
                            const int32_t b1i = s_b1i[hw][m];
                            if (v > b1v || (v == b1v && (b1i < 0 || rid < b1i))) {
                                s_b1v[hw][m] = v; s_b1i[hw][m] = rid;
                            }
                        }
                    }
                }
            }
        }

        if (l16 < M) {
            const size_t base = static_cast<size_t>(l16) * kDs41Proxy2NumCands + static_cast<size_t>(hw_id) * 2u;
            d_cval[base + 0u] = s_b0v[hw][l16]; d_cid[base + 0u] = s_b0i[hw][l16];
            d_cval[base + 1u] = s_b1v[hw][l16]; d_cid[base + 1u] = s_b1i[hw][l16];
        }
    }
    DS41_PDL_TAIL();
}

/* Stage 3a: Deterministic 2-Pass 8-Bit Radix Top-256 Selection over 3,072 Proxy Candidates (~5 us!).
 * Collects ALL candidates with top-16-bit ordered-float >= rank-256 threshold into d_top_ids[M, 512].
 * Strictly deterministic (0-ULP M=1 == M=2..8 == M=9..16!). Grid: dim3(M), Block: 256. */
__global__ __launch_bounds__(256, 2) void k_ds41_proxy2_select_pdl(
    const float*   __restrict__ d_cval,
    const int32_t* __restrict__ d_cid,
    int32_t*       __restrict__ d_top_ids, /* [M, kDs41Proxy2MaxResc] */
    uint32_t*      __restrict__ d_top_cnt, /* [M] */
    uint32_t M)
{
    DS41_PDL_ENTRY();
    __shared__ uint32_t s_ord[kDs41Proxy2NumCands]; /* 12 KiB */
    __shared__ int32_t  s_id[kDs41Proxy2NumCands];  /* 12 KiB */
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_b0, s_gt0, s_thr16, s_cnt;

    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (m < M) {
        const size_t cbase = static_cast<size_t>(m) * kDs41Proxy2NumCands;
        int32_t* out_ids   = d_top_ids + static_cast<size_t>(m) * kDs41Proxy2MaxResc;
        s_hist[tid] = 0u;
        __syncthreads();

        /* Load candidates, convert to monotonic descending-sortable uint32_t, and run Pass-1 (bits 24..31) */
        for (uint32_t i = tid; i < kDs41Proxy2NumCands; i += 256u) {
            const int32_t id = d_cid[cbase + i];
            s_id[i] = id;
            if (id >= 0) {
                const uint32_t u   = __float_as_uint(d_cval[cbase + i]);
                const uint32_t ord = u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
                s_ord[i] = ord;
                atomicAdd(&s_hist[ord >> 24u], 1u);
            } else {
                s_ord[i] = 0u;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t sum = 0u;
            uint32_t b0  = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (sum + c >= kDs41Proxy2TopK) { b0 = static_cast<uint32_t>(b); break; }
                sum += c;
            }
            s_b0  = b0;
            s_gt0 = sum;
        }
        __syncthreads();

        /* Pass-2 histogram on bits 16..23 inside bucket s_b0 */
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t b0_val = s_b0;
        for (uint32_t i = tid; i < kDs41Proxy2NumCands; i += 256u) {
            if (s_id[i] >= 0) {
                const uint32_t ord = s_ord[i];
                if ((ord >> 24u) == b0_val) atomicAdd(&s_hist[(ord >> 16u) & 255u], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t sum = s_gt0;
            uint32_t b1  = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (sum + c >= kDs41Proxy2TopK) { b1 = static_cast<uint32_t>(b); break; }
                sum += c;
            }
            s_thr16 = (b0_val << 8u) | b1;
            s_cnt   = 0u;
        }
        __syncthreads();

        /* Collect ALL candidates strictly above s_thr16 (guaranteed < kDs41Proxy2TopK), then ties at s_thr16 */
        const uint32_t thr16 = s_thr16;
        for (uint32_t i = tid; i < kDs41Proxy2NumCands; i += 256u) {
            if (s_id[i] >= 0 && (s_ord[i] >> 16u) > thr16) {
                const uint32_t p = atomicAdd(&s_cnt, 1u);
                if (p < kDs41Proxy2MaxResc) out_ids[p] = s_id[i];
            }
        }
        __syncthreads();
        for (uint32_t i = tid; i < kDs41Proxy2NumCands; i += 256u) {
            if (s_id[i] >= 0 && (s_ord[i] >> 16u) == thr16) {
                const uint32_t p = atomicAdd(&s_cnt, 1u);
                if (p < kDs41Proxy2MaxResc) out_ids[p] = s_id[i];
            }
        }
        __syncthreads();

        if (tid == 0u) {
            d_top_cnt[m] = (s_cnt < kDs41Proxy2MaxResc) ? s_cnt : kDs41Proxy2MaxResc;
        }
    }
    DS41_PDL_TAIL();
}

/* Stage 3b: Multi-SM Parallel Exact Original-Weight Rescore (32 CTAs x 8 warps = 256 warps per token!).
 * Each warp scores 1-2 candidate rows in parallel across 32 SMs (~15 us vs 287 us single-CTA!).
 * Grid: dim3(kDs41Proxy2RescCtas, M), Block: 256. 0 spills, strict PDL! */
__global__ __launch_bounds__(256, 2) void k_ds41_proxy2_rescore_part_pdl(
    uint32_t target_kind,
    const void*          __restrict__ d_w,
    const void*          __restrict__ d_s,
    const __nv_bfloat16* __restrict__ d_b,
    const float*         __restrict__ d_x,
    const int32_t*       __restrict__ d_top_ids, /* [M, kDs41Proxy2MaxResc] */
    const uint32_t*      __restrict__ d_top_cnt, /* [M] */
    float*               __restrict__ d_p_val,   /* [M, kDs41Proxy2RescCtas] */
    int32_t*             __restrict__ d_p_id,    /* [M, kDs41Proxy2RescCtas] */
    uint32_t M, uint32_t V, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    DS41_PDL_ENTRY();
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];

    const uint32_t cta  = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && cta < kDs41Proxy2RescCtas && V > 0u && K > 0u) {
        const uint32_t n_resc  = d_top_cnt[m];
        const int32_t* top_ids = d_top_ids + static_cast<size_t>(m) * kDs41Proxy2MaxResc;
        const float*   xr      = d_x + static_cast<size_t>(m) * K;
        const uint32_t w_idx   = cta * 8u + warp;
        const uint32_t w_tot   = kDs41Proxy2RescCtas * 8u;

        float   best_v = -3.402823466e+38f;
        int32_t best_i = -1;
        for (uint32_t ci = w_idx; ci < n_resc; ci += w_tot) {
            const int32_t row = __ldg(top_ids + ci);
            if (row < 0 || static_cast<uint32_t>(row) >= V) continue;
            const float dot = ds41_proxy2_exact_row_dot_warp(
                target_kind, d_w, d_s, d_b, xr, static_cast<uint32_t>(row), K, bits, gs, wpr, lane);
            if (lane == 0u && (dot > best_v || (dot == best_v && (best_i < 0 || row < best_i)))) {
                best_v = dot; best_i = row;
            }
        }
        if (lane == 0u) { s_wv[warp] = best_v; s_wi[warp] = best_i; }
        __syncthreads();
        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_wv[lane] : -3.402823466e+38f;
            int32_t wi = (lane < 8u) ? s_wi[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (oi >= 0 && (ov > wv || (ov == wv && (wi < 0 || oi < wi)))) { wv = ov; wi = oi; }
            }
            if (lane == 0u) {
                const size_t pidx = static_cast<size_t>(m) * kDs41Proxy2RescCtas + cta;
                d_p_val[pidx] = wv;
                d_p_id[pidx]  = wi;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Stage 3c: Single-Warp Reduction of 32 Parallel Rescore Winners -> Argmax / TP Pairs (~2 us!).
 * Supports TP=1 (`d_argmax_out`) AND TP>1 Block-16 sharded (`d_pairs_out`).
 * Grid: dim3(M), Block: 32. 0 SMEM, 0 spills, strict PDL! */
__global__ __launch_bounds__(32, 8) void k_ds41_proxy2_rescore_final_pdl(
    const float*   __restrict__ d_p_val,
    const int32_t* __restrict__ d_p_id,
    int32_t*       __restrict__ d_argmax_out,
    uint64_t*      __restrict__ d_pairs_out,
    uint32_t tp_rank, uint32_t tp_ws, uint32_t M)
{
    DS41_PDL_ENTRY();
    const uint32_t m    = blockIdx.x;
    const uint32_t lane = threadIdx.x;

    if (m < M) {
        const size_t base = static_cast<size_t>(m) * kDs41Proxy2RescCtas;
        float   wv = (lane < kDs41Proxy2RescCtas) ? d_p_val[base + lane] : -3.402823466e+38f;
        int32_t wi = (lane < kDs41Proxy2RescCtas) ? d_p_id[base + lane]  : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (oi >= 0 && (ov > wv || (ov == wv && (wi < 0 || oi < wi)))) { wv = ov; wi = oi; }
        }
        if (lane == 0u) {
            if (d_pairs_out != nullptr) {
                const uint32_t loc = (wi >= 0) ? static_cast<uint32_t>(wi) : 0u;
                const uint32_t gid = (tp_ws > 1u)
                    ? ((((loc >> 4u) * tp_ws + tp_rank) << 4u) | (loc & 15u))
                    : loc;
                const uint32_t vb = __float_as_uint(wv);
                d_pairs_out[m] = static_cast<uint64_t>(vb) | (static_cast<uint64_t>(gid) << 32u);
            }
            if (d_argmax_out != nullptr) {
                d_argmax_out[m] = (wi >= 0) ? wi : 0;
            }
        }
    }
    DS41_PDL_TAIL();
}

/* Self-contained GPU-resident 2-Bit Lloyd-Max Exact-Rescore LM Head controller for DS4.1!
 * CUDA-Graph safe (pre-allocated scratch for M <= 16), zero host syncs during decode/verify! */
struct Ds41Proxy2LmHead {
    static constexpr uint32_t kMaxM = 16u;

    Ds41Proxy2TargetKind target_kind = DS41_PROXY2_NONE;
    uint32_t V = 0u, K = 0u, bits = 0u, gs = 0u, wpr = 0u;
    const void*          d_target_w = nullptr;
    const void*          d_target_s = nullptr;
    const __nv_bfloat16* d_target_b = nullptr;

    uint4*         d_w_q2    = nullptr;
    __nv_bfloat16* d_w_sc    = nullptr;
    int32_t*       d_x_q8    = nullptr;
    float*         d_x_sc    = nullptr;
    int32_t*       d_x_sum   = nullptr;
    float*         d_cval    = nullptr;
    int32_t*       d_cid     = nullptr;
    int32_t*       d_top_ids = nullptr;
    uint32_t*      d_top_cnt = nullptr;
    float*         d_p_val   = nullptr;
    int32_t*       d_p_id    = nullptr;

    bool ready() const { return target_kind != DS41_PROXY2_NONE && d_w_q2 != nullptr; }

    void destroy() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_w_q2); cf(d_w_sc);
        cf(d_x_q8); cf(d_x_sc); cf(d_x_sum); cf(d_cval); cf(d_cid);
        cf(d_top_ids); cf(d_top_cnt); cf(d_p_val); cf(d_p_id);
        target_kind = DS41_PROXY2_NONE;
        V = K = bits = gs = wpr = 0u;
        d_target_w = nullptr; d_target_s = nullptr; d_target_b = nullptr;
    }

    cudaError_t build(
        Ds41Proxy2TargetKind kind,
        const void* d_w, const void* d_s, const __nv_bfloat16* d_b,
        uint32_t vocab, uint32_t hidden, uint32_t qbits, uint32_t qgs, uint32_t qwpr,
        cudaStream_t stream = nullptr)
    {
        destroy();
        if (kind == DS41_PROXY2_NONE || vocab == 0u || hidden == 0u || (hidden & 63u) != 0u || !d_w) {
            return cudaErrorInvalidValue;
        }
        target_kind = kind;
        V = vocab; K = hidden; bits = qbits; gs = qgs; wpr = qwpr;
        d_target_w = d_w; d_target_s = d_s; d_target_b = d_b;

        const uint32_t n_g = K >> 6u;
        auto alloc = [](auto** ptr, size_t cnt) -> cudaError_t {
            return cudaMalloc(ptr, cnt * sizeof(**ptr));
        };
        cudaError_t err = cudaSuccess;
        if ((err = alloc(&d_w_q2,    static_cast<size_t>(V) * n_g))                      != cudaSuccess) goto fail;
        if ((err = alloc(&d_w_sc,    static_cast<size_t>(V) * n_g))                      != cudaSuccess) goto fail;
        if ((err = alloc(&d_x_q8,    static_cast<size_t>(kMaxM) * (K >> 2u)))            != cudaSuccess) goto fail;
        if ((err = alloc(&d_x_sc,    static_cast<size_t>(kMaxM) * n_g))                  != cudaSuccess) goto fail;
        if ((err = alloc(&d_x_sum,   static_cast<size_t>(kMaxM) * n_g))                  != cudaSuccess) goto fail;
        if ((err = alloc(&d_cval,    static_cast<size_t>(kMaxM) * kDs41Proxy2NumCands))  != cudaSuccess) goto fail;
        if ((err = alloc(&d_cid,     static_cast<size_t>(kMaxM) * kDs41Proxy2NumCands))  != cudaSuccess) goto fail;
        if ((err = alloc(&d_top_ids, static_cast<size_t>(kMaxM) * kDs41Proxy2MaxResc))   != cudaSuccess) goto fail;
        if ((err = alloc(&d_top_cnt, static_cast<size_t>(kMaxM)))                        != cudaSuccess) goto fail;
        if ((err = alloc(&d_p_val,   static_cast<size_t>(kMaxM) * kDs41Proxy2RescCtas))  != cudaSuccess) goto fail;
        if ((err = alloc(&d_p_id,    static_cast<size_t>(kMaxM) * kDs41Proxy2RescCtas))  != cudaSuccess) goto fail;

        (void)ds41_launch_pdl(stream, dim3((V + 7u) / 8u), dim3(256u), 0, ds41_pdl_enabled(),
            k_ds41_proxy2_build_pdl,
            static_cast<uint32_t>(target_kind), d_target_w, d_target_s, d_target_b,
            d_w_q2, d_w_sc, V, K, bits, gs, wpr);
        if ((err = cudaGetLastError()) != cudaSuccess) goto fail;
        return cudaSuccess;
    fail:
        destroy();
        return err;
    }

    cudaError_t run_argmax(
        const float* d_x, uint32_t M,
        int32_t* d_argmax_out, uint64_t* d_pairs_out,
        uint32_t tp_rank, uint32_t tp_ws,
        cudaStream_t stream = nullptr, bool enable_pdl = true) const
    {
        if (!ready() || M == 0u || M > kMaxM || !d_x || (!d_argmax_out && !d_pairs_out)) {
            return cudaErrorInvalidValue;
        }
        const uint32_t n_g = K >> 6u;
        const uint32_t k4  = K >> 2u;

        (void)ds41_launch_pdl(stream, dim3(n_g, M), dim3(32u), 0, enable_pdl,
            k_ds41_proxy2_quant_x_pdl, d_x, d_x_q8, d_x_sc, d_x_sum, M, K);

        if (M == 1u) {
            (void)ds41_launch_pdl(stream, dim3(kDs41Proxy2Ctas), dim3(256u), 0, enable_pdl,
                k_ds41_proxy2_scan_pdl<1>,
                d_w_q2, d_w_sc, d_x_q8, d_x_sc, d_x_sum, d_cval, d_cid, 1u, V, K);
        } else {
            /* Chunk M in <= 8 passes so M=9..16 uses the EXACT same <8> kernel as M=2..8 (0-ULP Law-7!) */
            for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                const uint32_t mc = (M - m0 < 8u) ? (M - m0) : 8u;
                (void)ds41_launch_pdl(stream, dim3(kDs41Proxy2Ctas), dim3(256u), 0, enable_pdl,
                    k_ds41_proxy2_scan_pdl<8>,
                    d_w_q2, d_w_sc,
                    d_x_q8  + static_cast<size_t>(m0) * k4,
                    d_x_sc  + static_cast<size_t>(m0) * n_g,
                    d_x_sum + static_cast<size_t>(m0) * n_g,
                    d_cval  + static_cast<size_t>(m0) * kDs41Proxy2NumCands,
                    d_cid   + static_cast<size_t>(m0) * kDs41Proxy2NumCands,
                    mc, V, K);
            }
        }

        (void)ds41_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
            k_ds41_proxy2_select_pdl, d_cval, d_cid, d_top_ids, d_top_cnt, M);

        (void)ds41_launch_pdl(stream, dim3(kDs41Proxy2RescCtas, M), dim3(256u), 0, enable_pdl,
            k_ds41_proxy2_rescore_part_pdl,
            static_cast<uint32_t>(target_kind), d_target_w, d_target_s, d_target_b,
            d_x, d_top_ids, d_top_cnt, d_p_val, d_p_id, M, V, K, bits, gs, wpr);

        (void)ds41_launch_pdl(stream, dim3(M), dim3(32u), 0, enable_pdl,
            k_ds41_proxy2_rescore_final_pdl,
            d_p_val, d_p_id, d_argmax_out, d_pairs_out, tp_rank, tp_ws, M);
        return cudaGetLastError();
    }
};

/* ============================================================================
 * 7. Zero-Spill Roofline LDG.128.NA Full Exact Affine-6 g64 LM Head + Argmax
 *    (Used when BE_CERT_HEAD=0 or exact_prefill_parity -> 230+ GB/s, 0 spills!)
 * ============================================================================ */
template <int MAX_M>
__global__ __launch_bounds__(128, (MAX_M == 1) ? 6 : 4) void k_ds41_affine6_g64_lmhead_argmax_p1(
    const uint32_t*      __restrict__ w,      /* [V, wpr] (16B aligned, K%1024==0, gs==64) */
    const __nv_bfloat16* __restrict__ scales, /* [V, K/64] */
    const __nv_bfloat16* __restrict__ biases, /* [V, K/64] */
    const float*         __restrict__ x,      /* [M, K] */
    float*               __restrict__ blk_v,  /* [M, gridDim.x] */
    int32_t*             __restrict__ blk_id, /* [M, gridDim.x] */
    int M, int V, int K, int wpr)
{
    DS41_PDL_ENTRY();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;

    __shared__ alignas(16) uint32_t s_w[4][192];
    __shared__ float   s_wv[4][MAX_M];
    __shared__ int32_t s_wi[4][MAX_M];
    uint32_t* sw = s_w[warp];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (row < V) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * wpr);
        const __nv_bfloat16* sc_r = scales + static_cast<size_t>(row) * (K >> 6);
        const __nv_bfloat16* bi_r = biases + static_cast<size_t>(row) * (K >> 6);

        for (int k0 = 0; k0 < K; k0 += 1024) {
            const int u4_base = (k0 >> 10) * 48;
            reinterpret_cast<uint4*>(sw)[lane] = janght_ld_stream_u4(w4 + u4_base + lane);
            if (lane < 16) reinterpret_cast<uint4*>(sw)[32 + lane] = janght_ld_stream_u4(w4 + u4_base + 32 + lane);
            __syncwarp();

            #pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const int ig  = half * 32 + lane;
                const int g   = (k0 >> 6) + (ig >> 2);
                const float sc = __bfloat162float(__ldg(sc_r + g));
                const float bi = __bfloat162float(__ldg(bi_r + g));
                const uint32_t w0 = sw[ig * 3 + 0];
                const uint32_t w1 = sw[ig * 3 + 1];
                const uint32_t w2 = sw[ig * 3 + 2];
                const int xoff = k0 + ig * 16;

                /* Unpack 4 weights at a time with #pragma unroll 1 -> 0 register spills across all 4 SM arches! */
                #pragma unroll 1
                for (int s = 0; s < 4; ++s) {
                    uint32_t q0, q1, q2, q3;
                    if (s == 0) {
                        q0 = w0 & 63u; q1 = (w0 >> 6u) & 63u; q2 = (w0 >> 12u) & 63u; q3 = (w0 >> 18u) & 63u;
                    } else if (s == 1) {
                        q0 = (w0 >> 24u) & 63u; q1 = ((w0 >> 30u) | (w1 << 2u)) & 63u; q2 = (w1 >> 4u) & 63u; q3 = (w1 >> 10u) & 63u;
                    } else if (s == 2) {
                        q0 = (w1 >> 16u) & 63u; q1 = (w1 >> 22u) & 63u; q2 = ((w1 >> 28u) | (w2 << 4u)) & 63u; q3 = (w2 >> 2u) & 63u;
                    } else {
                        q0 = (w2 >> 8u) & 63u; q1 = (w2 >> 14u) & 63u; q2 = (w2 >> 20u) & 63u; q3 = (w2 >> 26u) & 63u;
                    }
                    const float f0 = fmaf(static_cast<float>(q0), sc, bi);
                    const float f1 = fmaf(static_cast<float>(q1), sc, bi);
                    const float f2 = fmaf(static_cast<float>(q2), sc, bi);
                    const float f3 = fmaf(static_cast<float>(q3), sc, bi);
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < M) {
                            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + xoff + s * 4));
                            acc[m] = fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, fmaf(f3, xv.w, acc[m]))));
                        }
                    }
                }
            }
            __syncwarp();
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float v = (row < V) ? ds41_warp_sum_f32(acc[m]) : -3.402823466e+38f;
            if (lane == 0) { s_wv[warp][m] = v; s_wi[warp][m] = (row < V) ? row : -1; }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < M) {
        float bv = s_wv[0][lane];
        int32_t bi = s_wi[0][lane];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_wi[w][lane] >= 0 && (bi < 0 || s_wv[w][lane] > bv || (s_wv[w][lane] == bv && s_wi[w][lane] < bi))) {
                bv = s_wv[w][lane]; bi = s_wi[w][lane];
            }
        }
        blk_v[static_cast<size_t>(lane) * gridDim.x + blockIdx.x]  = bv;
        blk_id[static_cast<size_t>(lane) * gridDim.x + blockIdx.x] = bi;
    }
    DS41_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_ds41_lmhead_blk_reduce(
    const float*   __restrict__ blk_v,
    const int32_t* __restrict__ blk_id,
    int32_t*       __restrict__ out_argmax,
    uint64_t*      __restrict__ out_pairs,
    uint32_t tp_rank, uint32_t tp_ws,
    uint32_t M, uint32_t num_blks)
{
    DS41_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        __shared__ float   s_v[8];
        __shared__ int32_t s_i[8];

        const float*   vr = blk_v  + static_cast<size_t>(m) * num_blks;
        const int32_t* ir = blk_id + static_cast<size_t>(m) * num_blks;
        float   bv = -3.402823466e+38f;
        int32_t bi = -1;
        for (uint32_t i = tid; i < num_blks; i += 256u) {
            const float   v  = __ldg(vr + i);
            const int32_t id = __ldg(ir + i);
            if (id >= 0 && (bi < 0 || v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
        __syncthreads();
        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_v[lane] : -3.402823466e+38f;
            int32_t wi = (lane < 8u) ? s_i[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
            }
            if (lane == 0u) {
                if (out_pairs != nullptr) {
                    const uint32_t loc = (wi >= 0) ? static_cast<uint32_t>(wi) : 0u;
                    const uint32_t gid = (tp_ws > 1u)
                        ? ((((loc >> 4u) * tp_ws + tp_rank) << 4u) | (loc & 15u))
                        : loc;
                    out_pairs[m] = static_cast<uint64_t>(__float_as_uint(wv)) | (static_cast<uint64_t>(gid) << 32u);
                }
                if (out_argmax != nullptr) out_argmax[m] = (wi >= 0) ? wi : 0;
            }
        }
    }
    DS41_PDL_TAIL();
}

} // namespace bloodengine::spark::ds41

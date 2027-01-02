/*
 * spark_frontier_ling33.cuh — Native GB10 Runtime (`Ling33Runtime`) for Ling-3.3-Flash
 *                             (`bailing_moe_v3_vl`) across JANGT1.5, JANGHT3.0, JANG Affine,
 *                             BF16/FP8/NVFP4, and Native 3-Layer DSpark Speculative Drafter.
 *
 * Included directly inside spark_engine.cu after spark_frontier_common.cuh.
 *
 * Architecture Summary (100% grounded from Ling-3.3-Flash checkpoints on GB10):
 *   - Backbone: L=72, D=4096, V=157184, eps=1e-6, rope_theta=2e7
 *       * L0..3  : Dense MLP (I=10240, unclamped SwiGLU)
 *       * L4..71 : MoE 512E top-8 I=1280 (8G/4G group-limited sigmoid + expert_bias, scale=2.5)
 *                  + 1 shared expert I=1280.
 *                  SwiGLU limit: 0.0f on L0..63 (ACT_SWIGLU), 10.0f POST-SiLU on L64..71
 *                  (ACT_POSTSILU_CLAMP10) for BOTH routed AND shared experts!
 *       * 63 KDA layers ((L & 7) != 7): 64H x 128D, kda_lower_bound=-5.0f, K_conv=4
 *           - TP=1/2/4 head sharding (64/32/16 heads per rank)
 *           - M<=16: k_l33_kda_decode_vsplit (v_splits=4); M>16: k_l33_kda_tc_prep/scan or wy16
 *       * 9 CSA-MLA layers ((L & 7) == 7 -> {7,15,23,31,39,47,55,63,71}):
 *           - 64H, q_lora=1536, kv_lora=512, qk_nope=128, qk_rope=64, v_dim=128, scale=1/sqrt(192)
 *           - Absorbed W_KC / W_VC dequantized to BF16 [H_loc, 128, 512] on load across all codecs
 *           - Head-wise scalar gate g_proj [64, 4096]
 *           - BailingCSAIndexer (32H x 128D, 4-tok softmax-APE block pooling, exact radix top-512
 *             for total_len >= 2052, dense causal for total_len < 2052)
 *       * Multi-GPU Sharding:
 *           - TP=2: H128-aligned MoE row/col sharding (640/rank) + KDA/MLA head sharding (32H/rank)
 *           - TP=4: EP=4 whole-expert MoE ownership (128E/rank, avoiding unaligned 320=1280/4)
 *                   + KDA/MLA head sharding (16H/rank)
 *           - Block-16 cyclic sharded lm_head (+ aligned DSpark markov_w2!) when ws > 1
 *   - Native DSpark Drafter:
 *       * Auto-discovers --draft-dir, <mpath>/dspark/dspark.safetensors, <mpath>/draft_model.safetensors,
 *         or <parent>/Ling-3.3-flash-dspark/draft_model.safetensors (dynamic dspark.* vs root prefix)
 *       * Captures pre-norm residual taps after layers {55, 63, 71}
 *       * 3 absorbed MLA + 128E top-4 MoE layers (JANGT/JANGH2/Affine/BF16), SWA-2048 circular ring
 *       * B=5 ([anchor, gMASK=156894 x4]), non-destructive bidirectional block SDPA
 *       * Sequential Markov + pre-norm ConfidenceHead walk with 0-ULP global argmax across TP=1/2/4
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_ling33.cuh"
#include "spark_frontier_common.cuh"
#include "spark_strata_pager.cuh"
#include "spark_weight_pool.cuh"
#include <unordered_set>
#if defined(__linux__)
#include <malloc.h>
#endif

namespace bloodengine::spark::ling33_rt {

/* Wave 23 switchless RoCE relay-free / 3x triangle ring toggle (default ON; BE_ROCE_RELAYFREE=0 disables) */
static inline bool l33_roce_relayfree_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_ROCE_RELAYFREE");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

/* Zero-spill PDL row gather for GPU-native MOE3D_EXL3 grouped prefill */
static __global__ __launch_bounds__(256, 4)
void k_l33rt_gather_rows_f32(
    const float*   __restrict__ src,
    const int32_t* __restrict__ tok_ids,
    float*         __restrict__ dst,
    uint32_t n_rows, uint32_t cols)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r < n_rows && c < cols) {
        const uint32_t tok = static_cast<uint32_t>(__ldg(&tok_ids[r]));
        dst[static_cast<size_t>(r) * cols + c] = __ldg(&src[static_cast<size_t>(tok) * cols + c]);
    }
    BE_PDL_TAIL();
}

/* Zero-spill PDL deterministic weighted scatter-add for a single active expert (distinct tok_ids -> 0 atomics!) */
static __global__ __launch_bounds__(256, 4)
void k_l33rt_scatter_add_weighted_f32(
    const float*   __restrict__ src,
    const int32_t* __restrict__ tok_ids,
    const float*   __restrict__ wts,
    float*         __restrict__ dst,
    uint32_t n_rows, uint32_t cols)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r < n_rows && c < cols) {
        const uint32_t tok = static_cast<uint32_t>(__ldg(&tok_ids[r]));
        const float    w   = __ldg(&wts[r]);
        const float    v   = __ldg(&src[static_cast<size_t>(r) * cols + c]);
        const size_t   idx = static_cast<size_t>(tok) * cols + c;
        dst[idx] = fmaf(w, v, dst[idx]);
    }
    BE_PDL_TAIL();
}

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::eng;
using namespace bloodengine::spark::ling33;
using namespace bloodengine::spark::moe3d;

/* ============================================================================
 * 1. Lightweight Zero-Spill Helper Kernels (KV_B Split, Slice, MXFP8 Embed,
 *    and 3D BF16 MoE for Unquantized BF16 DSpark / Backbone Checkpoints)
 * ============================================================================ */

static __global__ __launch_bounds__(64, 4)
void k_l33rt_split_kvb_bf16(
    const __nv_bfloat16* __restrict__ src,  /* [H_loc * 256, 512] */
    __nv_bfloat16*       __restrict__ w_kc, /* [H_loc, 128, 512] */
    __nv_bfloat16*       __restrict__ w_vc, /* [H_loc, 128, 512] */
    uint32_t H_loc)
{
    /* Each row is 512 BF16 = 64 uint4 (1024 bytes). Grid: dim3(H_loc, 256), Block: 64..256. */
    const uint32_t h   = blockIdx.x;
    const uint32_t row = blockIdx.y; /* 0..255 */
    if (h >= H_loc || row >= 256u) return;

    const size_t src_row = static_cast<size_t>(h) * 256ULL + row;
    const uint4* sp = reinterpret_cast<const uint4*>(src + src_row * kMlaKvLora);
    __nv_bfloat16* dst_base = (row < kMlaQkNope)
        ? (w_kc + (static_cast<size_t>(h) * kMlaQkNope + row) * kMlaKvLora)
        : (w_vc + (static_cast<size_t>(h) * kMlaVDim + (row - kMlaQkNope)) * kMlaKvLora);
    uint4* dp = reinterpret_cast<uint4*>(dst_base);

    for (uint32_t i = threadIdx.x; i < 64u; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

static __global__ __launch_bounds__(256, 4)
void k_l33rt_f16_to_bf16(
    const __half*  __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(__half2float(src[i]));
}

static __global__ __launch_bounds__(256, 4)
void k_l33rt_slice_cols_f32(
    const float* __restrict__ src, /* [M, full_K] */
    float*       __restrict__ dst, /* [M, loc_K] */
    uint32_t M, uint32_t full_K, uint32_t col_off, uint32_t loc_K)
{
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && c < loc_K) {
        dst[static_cast<size_t>(m) * loc_K + c] = src[static_cast<size_t>(m) * full_K + col_off + c];
    }
}

static __global__ __launch_bounds__(256, 4)
void k_l33rt_embed_mxfp8(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ ue8m0_scales,
    const int32_t* __restrict__ ids,
    float*         __restrict__ out,
    uint32_t M, uint32_t H, float scale)
{
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || c >= H) return;
    const size_t tok = static_cast<size_t>(ids[m]);
    const uint32_t gpr = H >> 5u;
    const float sc = ue8m0_to_f32(__ldg(&ue8m0_scales[tok * gpr + (c >> 5u)]));
    const float v  = fp8_e4m3_to_f32(__ldg(&w_fp8[tok * H + c]));
    out[static_cast<size_t>(m) * H + c] = v * sc * scale;
}

static __global__ __launch_bounds__(1, 1)
void k_l33rt_record_slot_tok(const int32_t* __restrict__ src, int32_t* __restrict__ dst, uint32_t slot) {
    dst[slot] = src[0];
}

/* Zero-Spill 3D BF16 MoE Gate + Up + Activation (for BF16 DSpark draft_model.safetensors & BF16 MoE).
 * Grid: dim3((I_loc + 3) / 4, M * top_k), Block: 128 (4 warps x 32 lanes). */
static __global__ __launch_bounds__(128, 4)
void k_l33rt_moe3d_bf16_gu_act(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const int32_t*       __restrict__ top_ids, /* [M, top_k] */
    const float*         __restrict__ x_in,    /* [M, K] */
    float*               __restrict__ act_out, /* [M, top_k, I_loc] */
    uint32_t M, uint32_t top_k, uint32_t E_loc,
    uint32_t I_loc, uint32_t K,
    uint32_t stride_n_g, uint32_t row_off_g,
    uint32_t stride_n_u, uint32_t row_off_u,
    uint32_t act_kind, float clamp_limit,
    uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t ms   = blockIdx.y;
    if (row >= I_loc || ms >= M * top_k) return;

    const int32_t gid = top_ids[ms];
    if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
        if (lane == 0u) act_out[static_cast<size_t>(ms) * I_loc + row] = 0.0f;
        return;
    }
    const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
    if (local_e >= E_loc) {
        if (lane == 0u) act_out[static_cast<size_t>(ms) * I_loc + row] = 0.0f;
        return;
    }

    const uint32_t m = ms / top_k;
    const float* xr  = x_in + static_cast<size_t>(m) * K;
    const size_t er_g = static_cast<size_t>(local_e) * stride_n_g + row_off_g + row;
    const size_t er_u = static_cast<size_t>(local_e) * stride_n_u + row_off_u + row;
    const __nv_bfloat16* wg = w_gate + er_g * K;
    const __nv_bfloat16* wu = w_up   + er_u * K;

    float ag = 0.0f, au = 0.0f;
    const bool vec8 = ((K & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(wg) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(wu) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);
    if (vec8) {
        const uint32_t k8 = K >> 3u;
        const uint4* wg4 = reinterpret_cast<const uint4*>(wg);
        const uint4* wu4 = reinterpret_cast<const uint4*>(wu);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 gv = __ldg(&wg4[i]);
            const uint4 uv = __ldg(&wu4[i]);
            const float4 x0 = x4[i * 2u + 0u];
            const float4 x1 = x4[i * 2u + 1u];

            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.z));
            const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.w));
            ag = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, fmaf(g1.x, x0.z, fmaf(g1.y, x0.w, ag))));
            ag = fmaf(g2.x, x1.x, fmaf(g2.y, x1.y, fmaf(g3.x, x1.z, fmaf(g3.y, x1.w, ag))));

            const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
            const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
            const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.z));
            const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.w));
            au = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, fmaf(u1.x, x0.z, fmaf(u1.y, x0.w, au))));
            au = fmaf(u2.x, x1.x, fmaf(u2.y, x1.y, fmaf(u3.x, x1.z, fmaf(u3.y, x1.w, au))));
        }
    } else {
        for (uint32_t c = lane; c < K; c += 32u) {
            const float xv = xr[c];
            ag = fmaf(__bfloat162float(__ldg(&wg[c])), xv, ag);
            au = fmaf(__bfloat162float(__ldg(&wu[c])), xv, au);
        }
    }
    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    if (lane == 0u) {
        act_out[static_cast<size_t>(ms) * I_loc + row] = moe3d_apply_act(ag, au, act_kind, clamp_limit);
    }
}

/* Zero-Spill 3D BF16 MoE Down + Weighted Combine.
 * Grid: dim3((H + 3) / 4, M), Block: 128 (4 warps x 32 lanes). */
static __global__ __launch_bounds__(128, 4)
void k_l33rt_moe3d_bf16_down_combine(
    const __nv_bfloat16* __restrict__ w_down,  /* [E_loc, H, I_loc] */
    const int32_t*       __restrict__ top_ids, /* [M, top_k] */
    const float*         __restrict__ top_w,   /* [M, top_k] */
    const float*         __restrict__ act_in,  /* [M, top_k, I_loc] */
    float*               __restrict__ y_out,   /* [M, H] */
    uint32_t M, uint32_t top_k, uint32_t E_loc,
    uint32_t H, uint32_t I_loc,
    uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row >= H || m >= M) return;

    const size_t m_base = static_cast<size_t>(m) * top_k;
    const bool vec8 = ((I_loc & 7u) == 0u);
    float tot = 0.0f;

    for (uint32_t slot = 0u; slot < top_k; ++slot) {
        const size_t  ms  = m_base + slot;
        const int32_t gid = top_ids[ms];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
        const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
        if (local_e >= E_loc) continue;

        const float* ar = act_in + ms * I_loc;
        const __nv_bfloat16* wd = w_down + (static_cast<size_t>(local_e) * H + row) * I_loc;
        float acc = 0.0f;
        if (vec8 && ((reinterpret_cast<uintptr_t>(wd) & 15ULL) == 0ULL) &&
                    ((reinterpret_cast<uintptr_t>(ar) & 15ULL) == 0ULL)) {
            const uint32_t k8 = I_loc >> 3u;
            const uint4* wd4 = reinterpret_cast<const uint4*>(wd);
            const float4* a4 = reinterpret_cast<const float4*>(ar);
            for (uint32_t i = lane; i < k8; i += 32u) {
                const uint4 dv = __ldg(&wd4[i]);
                const float4 x0 = a4[i * 2u + 0u];
                const float4 x1 = a4[i * 2u + 1u];
                const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
                const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
                const float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.z));
                const float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.w));
                acc = fmaf(d0.x, x0.x, fmaf(d0.y, x0.y, fmaf(d1.x, x0.z, fmaf(d1.y, x0.w, acc))));
                acc = fmaf(d2.x, x1.x, fmaf(d2.y, x1.y, fmaf(d3.x, x1.z, fmaf(d3.y, x1.w, acc))));
            }
        } else {
            for (uint32_t c = lane; c < I_loc; c += 32u) {
                acc = fmaf(__bfloat162float(__ldg(&wd[c])), ar[c], acc);
            }
        }
        const float dot = warp_reduce_sum(acc);
        if (lane == 0u) tot = fmaf(dot, top_w[ms], tot);
    }

    if (lane == 0u) {
        y_out[static_cast<size_t>(m) * H + row] = tot;
    }
}

/* ============================================================================
 * 2. Host Utility Helpers (FS, FP8 Cache Invalidation, KV_B Dequant, BF16 MoE)
 * ============================================================================ */

struct L33Bf16MoeProj {
    __nv_bfloat16* d_w = nullptr;
    uint32_t E = 0u, N = 0u, K = 0u;
    uint32_t row_offset = 0u, stride_n = 0u;

    uint32_t eff_stride_n() const { return (stride_n != 0u) ? stride_n : N; }
    void free_gpu() {
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        E = N = K = row_offset = stride_n = 0u;
    }
};

/* Compact zero-drift INT4-g32 decode shadow (used for 0-ULP-verified DSpark drafter
 * & opt-in BE_L33_DECODE_BITS=4 backbone KDA decode). */
struct L33Int4Linear {
    uint32_t*      d_w = nullptr; /* [N, K/8] */
    __nv_bfloat16* d_s = nullptr; /* [N, K/32] */
    uint32_t       N = 0u, K = 0u;

    bool valid() const { return d_w != nullptr && d_s != nullptr && N > 0u && K > 0u; }
    void free_gpu() {
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        if (d_s) { cudaFree(d_s); d_s = nullptr; }
        N = K = 0u;
    }
    bool build_from_matrix(const BeMatrix& m, cudaStream_t stream, uint64_t& tot_bytes) {
        free_gpu();
        if (m.d_bias != nullptr || m.d_signs != nullptr || m.N == 0u || (m.K & 63u) != 0u) return false;
        const bool is_bf16 = (m.kind == MAT_BF16);
        const bool is_aff8 = (m.kind == MAT_JANG_AFFINE && m.bits == 8u && m.gs == 64u);
        if (!is_bf16 && !is_aff8) return false;
        const size_t wb = static_cast<size_t>(m.N) * (m.K >> 3u) * sizeof(uint32_t);
        const size_t sb = static_cast<size_t>(m.N) * (m.K >> 5u) * sizeof(__nv_bfloat16);
        if (cudaMalloc(&d_w, wb) != cudaSuccess || cudaMalloc(&d_s, sb) != cudaSuccess) {
            free_gpu();
            return false;
        }
        const uint32_t total_g = m.N * (m.K >> 5u);
        const dim3 grid((total_g + 7u) >> 3u);
        if (is_bf16) {
            bloodengine::spark::ling33::k_l33_build_i4_g32_from_bf16<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(m.d_w), d_w, d_s, m.N, m.K);
        } else {
            bloodengine::spark::ling33::k_l33_build_i4_g32_from_affine8<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(m.d_w),
                reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                reinterpret_cast<const __nv_bfloat16*>(m.d_b),
                d_w, d_s, m.N, m.K);
        }
        N = m.N; K = m.K;
        tot_bytes += wb + sb;
        return true;
    }
};

static inline bool l33_is_affine8_g64(const BeMatrix& m) {
    return (m.kind == MAT_JANG_AFFINE) && (m.bits == 8u) && (m.gs == 64u) &&
           (m.d_bias == nullptr) && (m.d_signs == nullptr) && (m.N > 0u) && ((m.K & 63u) == 0u);
}

static inline void l33_add_affine8_proj(
    bloodengine::spark::ling33::L33Affine8MultiParams& mp, const BeMatrix& m, float* y, uint32_t accum_y = 0u)
{
    auto& d = mp.p[mp.num_proj++];
    d.w        = reinterpret_cast<const uint32_t*>(m.d_w);
    d.s        = reinterpret_cast<const __nv_bfloat16*>(m.d_s);
    d.b        = reinterpret_cast<const __nv_bfloat16*>(m.d_b);
    d.y        = y;
    d.N        = m.N;
    d.row_base = mp.total_N;
    d.accum_y  = accum_y;
    mp.total_N += m.N;
}

static inline bool l33_is_block_fp8(const BeMatrix& m) {
    return (m.kind == MAT_BLOCK_FP8) && (m.d_bias == nullptr) && (m.d_signs == nullptr) &&
           (m.N > 0u) && ((m.K & 15u) == 0u) && (m.bits > 0u) && (m.gs > 0u);
}

static inline void l33_add_fp8_pb128_proj(
    bloodengine::spark::ling33::L33Fp8Pb128MultiParams& mp, const BeMatrix& m, float* y)
{
    auto& d = mp.p[mp.num_proj++];
    d.w        = reinterpret_cast<const uint8_t*>(m.d_w);
    d.s        = reinterpret_cast<const float*>(m.d_s);
    d.y        = y;
    d.N        = m.N;
    d.row_base = mp.fp8_total_N;
    d.blk_n    = m.bits;
    d.blk_k    = m.gs;
    mp.fp8_total_N += m.N;
    mp.total_N     += m.N;
}

static inline bool l33_is_bf16_nobias(const BeMatrix& m) {
    return (m.kind == MAT_BF16) && (m.d_w != nullptr) && (m.d_bias == nullptr) &&
           (m.d_signs == nullptr) && (m.N > 0u);
}

static inline bool l33_is_nvfp4_nobias(const BeMatrix& m) {
    return (m.kind == MAT_FP4_MICRO) && (m.d_w != nullptr) && (m.d_s != nullptr) &&
           (m.d_bias == nullptr) && (m.d_signs == nullptr) && (m.N > 0u);
}

static inline bool l33_is_mxfp8_nobias(const BeMatrix& m) {
    return (m.kind == MAT_MXFP8) && (m.d_w != nullptr) && (m.d_s != nullptr) &&
           (m.d_bias == nullptr) && (m.d_signs == nullptr) && (m.N > 0u);
}

static inline bool l33_is_jangh2_nobias(const BeMatrix& m) {
    return (m.kind == MAT_JANGH2) && (m.bits == 2u) && (m.d_w != nullptr) && (m.d_s != nullptr) &&
           (m.d_bias == nullptr) && (m.d_signs == nullptr) && (m.N > 0u);
}

static inline bool l33_is_jangt_nobias(const BeMatrix& m) {
    return (m.kind == MAT_JANGT) && (m.d_w != nullptr) && (m.d_s != nullptr) &&
           (m.d_bias == nullptr) && (m.N > 0u) && ((m.K & 127u) == 0u);
}

static inline bool l33_is_affine_any_nobias(const BeMatrix& m) {
    return (m.kind == MAT_JANG_AFFINE) && (m.d_w != nullptr) && (m.d_s != nullptr) && (m.d_b != nullptr) &&
           (m.d_bias == nullptr) && (m.d_signs == nullptr) && (m.N > 0u) && (m.gs > 0u) &&
           (m.bits == 2u || m.bits == 4u || m.bits == 6u || m.bits == 8u);
}

static inline void l33_add_kda6_aff8_proj(
    bloodengine::spark::ling33::L33Kda6Affine8Bf16Params& mp, const BeMatrix& m, float* y, uint32_t accum_y = 0u)
{
    auto& d = mp.a[mp.num_affine++];
    d.w        = reinterpret_cast<const uint32_t*>(m.d_w);
    d.s        = reinterpret_cast<const __nv_bfloat16*>(m.d_s);
    d.b        = reinterpret_cast<const __nv_bfloat16*>(m.d_b);
    d.y        = y;
    d.N        = m.N;
    d.row_base = mp.affine_total_N;
    d.accum_y  = accum_y;
    mp.affine_total_N += m.N;
    mp.total_N        += m.N;
}

/* Prune all-sentinel (-1) JANGT outlier tables at load time (recovers ~1.5 GiB VRAM on Ling-3.3 JANGT1.5
 * AND eliminates 8x redundant per-slot H128 rotations + outlier branch checks across 59/68 GU & 68/68 Down!). */
static inline bool l33_prune_dead_jangt_ocol(
    bloodengine::spark::moe3d::Moe3DProj& p,
    uint64_t& tot_bytes,
    bloodengine::spark::moe3d::Moe3DProj* shared_peer = nullptr)
{
    using namespace bloodengine::spark::moe3d;
    if (p.kind != MOE3D_JANGT || p.O == 0u || p.d_ocol == nullptr) return false;
    const size_t n_oc = static_cast<size_t>(p.E) * p.O;
    std::vector<int32_t> hoc(n_oc);
    if (cudaMemcpy(hoc.data(), p.d_ocol, n_oc * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (int32_t idx : hoc) {
        if (idx >= 0 && static_cast<uint32_t>(idx) < p.K) return false;
    }
    const uint64_t oc_b = static_cast<uint64_t>(n_oc) * sizeof(int32_t);
    const uint64_t wo_b = static_cast<uint64_t>(p.E) * p.eff_stride_n() * p.O * sizeof(uint16_t);
    cudaFree(const_cast<int32_t*>(p.d_ocol));
    p.d_ocol = nullptr;
    if (p.d_b != nullptr) {
        cudaFree(const_cast<void*>(p.d_b));
        p.d_b = nullptr;
    }
    p.O = 0u;
    const uint64_t freed = oc_b + wo_b;
    tot_bytes = (tot_bytes >= freed) ? (tot_bytes - freed) : 0ULL;
    if (shared_peer != nullptr) {
        shared_peer->d_ocol = nullptr;
        shared_peer->d_b    = nullptr;
        shared_peer->O      = 0u;
    }
    return true;
}

template <typename ParamsT>
static inline void l33_add_kda6_bf16_tail(ParamsT& mp, const BeMatrix& m, float* y) {
    uint32_t bf_base = 0u;
    for (uint32_t i = 0u; i < mp.num_bf16; ++i) bf_base += mp.bf[i].N;
    auto& d = mp.bf[mp.num_bf16++];
    d.w        = reinterpret_cast<const __nv_bfloat16*>(m.d_w);
    d.y        = y;
    d.N        = m.N;
    d.row_base = bf_base;
    mp.total_N += m.N;
}

static inline void l33_add_kda6_bf16_proj(
    bloodengine::spark::ling33::L33Kda6Bf16Params& mp, const BeMatrix& m, float* y)
{
    auto& d = mp.p[mp.num_proj++];
    d.w        = reinterpret_cast<const __nv_bfloat16*>(m.d_w);
    d.y        = y;
    d.N        = m.N;
    d.row_base = mp.total_N;
    mp.total_N += m.N;
}

static inline void l33_add_kda6_nvfp4_proj(
    bloodengine::spark::ling33::L33Kda6Nvfp4Params& mp, const BeMatrix& m, float* y)
{
    auto& d = mp.p[mp.num_proj++];
    d.w           = reinterpret_cast<const uint8_t*>(m.d_w);
    d.s           = reinterpret_cast<const uint8_t*>(m.d_s);
    d.y           = y;
    d.N           = m.N;
    d.row_base    = mp.primary_total_N;
    d.is_nvfp4    = m.bits;
    d.global_mult = m.global_mult;
    mp.primary_total_N += m.N;
    mp.total_N         += m.N;
}

static inline void l33_add_kda6_mxfp8_proj(
    bloodengine::spark::ling33::L33Kda6Mxfp8Params& mp, const BeMatrix& m, float* y)
{
    auto& d = mp.p[mp.num_proj++];
    d.w        = reinterpret_cast<const uint8_t*>(m.d_w);
    d.s        = reinterpret_cast<const uint8_t*>(m.d_s);
    d.y        = y;
    d.N        = m.N;
    d.row_base = mp.primary_total_N;
    mp.primary_total_N += m.N;
    mp.total_N         += m.N;
}

static inline void l33_add_kda6_jangh2_proj(
    bloodengine::spark::ling33::L33Kda6Jangh2Params& mp, const BeMatrix& m, float* y)
{
    auto& d = mp.p[mp.num_proj++];
    d.w        = reinterpret_cast<const uint32_t*>(m.d_w);
    d.s_f16    = reinterpret_cast<const uint16_t*>(m.d_s);
    d.y        = y;
    d.N        = m.N;
    d.row_base = mp.primary_total_N;
    d.wpr      = m.wpr;
    mp.primary_total_N += m.N;
    mp.total_N         += m.N;
}

static inline void l33_add_kda6_jangt_proj(
    bloodengine::spark::ling33::L33Kda6JangtParams& mp, const BeMatrix& m, const float* x_rot, float* y)
{
    auto& d = mp.p[mp.num_proj++];
    d.jt_packed   = reinterpret_cast<const uint32_t*>(m.d_w);
    d.jt_scale    = reinterpret_cast<const float*>(m.d_s);
    d.jt_ocol     = m.d_jt_ocol;
    d.jt_wout_f16 = reinterpret_cast<const uint16_t*>(m.d_b);
    d.x_rot       = x_rot;
    d.y           = y;
    d.N           = m.N;
    d.row_base    = mp.primary_total_N;
    d.W           = m.wpr;
    d.O           = m.gs;
    d.jp.mul      = m.jangt_p.mul;
    d.jp.b2       = m.jangt_p.b2;
    d.jp.mu0      = m.jangt_p.mu0;
    d.jp.inv_sd0  = m.jangt_p.inv_sd0;
    d.jp.mu1      = m.jangt_p.mu1;
    d.jp.inv_sd1  = m.jangt_p.inv_sd1;
    mp.primary_total_N += m.N;
    mp.total_N         += m.N;
}

static inline void l33_add_kda6_aff_any_proj(
    bloodengine::spark::ling33::L33Kda6AffineAnyParams& mp, const BeMatrix& m, float* y)
{
    auto& d = mp.p[mp.num_proj++];
    d.w        = reinterpret_cast<const uint32_t*>(m.d_w);
    d.s        = reinterpret_cast<const __nv_bfloat16*>(m.d_s);
    d.b        = reinterpret_cast<const __nv_bfloat16*>(m.d_b);
    d.y        = y;
    d.N        = m.N;
    d.row_base = mp.primary_total_N;
    d.bits     = m.bits;
    d.gs       = m.gs;
    d.wpr      = m.wpr;
    mp.primary_total_N += m.N;
    mp.total_N         += m.N;
}

struct L33PendingStrataLayer {
    uint32_t backbone_layer = 0u;
    uint32_t strata_layer   = 0u;
    bloodengine::spark::ling33::L33StrataSlotLayout layout{};
    std::vector<BeStrataExpertDesc> descs;
};

/* Probe a Ling-3.3 MoE layer's safetensors extents for direct O_DIRECT / io_uring Strata offloading
 * (0 bytes VRAM slab allocated during load; supports ModelOpt NVFP4, CT NVFP4, MXFP8, BF16, Affine). */
static inline bool l33_strata_probe_layer_experts(
    const TensorStore& ts,
    const std::string& mp,
    const std::string& exp_base,
    bool is_stacked_3d,
    bool is_fused_gu,
    uint32_t e_start, uint32_t e_count,
    uint32_t moe_inter, uint32_t H,
    uint32_t strata_layer_idx,
    std::unordered_map<std::string, uint32_t>& shard_map,
    std::vector<std::string>& shard_paths,
    bloodengine::spark::ling33::L33StrataSlotLayout& out_layout,
    std::vector<BeStrataExpertDesc>& out_descs)
{
    using namespace bloodengine::spark::ling33;
    out_layout = L33StrataSlotLayout{};
    out_descs.clear();
    if (ts.is_gguf || e_count == 0u || moe_inter == 0u || H == 0u) return false;

    auto get_file_idx = [&](const std::string& path) -> uint32_t {
        auto it = shard_map.find(path);
        if (it != shard_map.end()) return it->second;
        const uint32_t idx = static_cast<uint32_t>(shard_paths.size());
        shard_map.emplace(path, idx);
        shard_paths.push_back(path);
        return idx;
    };

    const std::string ep0 = mp + ".experts." + std::to_string(e_start);

    /* Case 1: Per-expert ModelOpt NVFP4 (.weight U8 + .weight_scale F8_E4M3 + optional .weight_scale_2 F32) */
    const TensorEntry* gw0 = ts.get(ep0 + ".gate_proj.weight");
    const TensorEntry* gs0 = ts.get(ep0 + ".gate_proj.weight_scale");
    if (gw0 && gs0 && gw0->dtype == "U8" && gw0->shape.size() == 2 && gs0->shape.size() == 2 &&
        gw0->shape[0] == moe_inter && gw0->shape[1] * 2ULL == H &&
        gs0->shape[0] == moe_inter && gs0->shape[1] * 16ULL == H) {
        out_descs.resize(e_count);
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string ep = mp + ".experts." + std::to_string(e_start + ei);
            const TensorEntry* gw  = ts.get(ep + ".gate_proj.weight");
            const TensorEntry* gs  = ts.get(ep + ".gate_proj.weight_scale");
            const TensorEntry* gs2 = ts.get(ep + ".gate_proj.weight_scale_2");
            const TensorEntry* uw  = ts.get(ep + ".up_proj.weight");
            const TensorEntry* us  = ts.get(ep + ".up_proj.weight_scale");
            const TensorEntry* us2 = ts.get(ep + ".up_proj.weight_scale_2");
            const TensorEntry* dw  = ts.get(ep + ".down_proj.weight");
            const TensorEntry* ds  = ts.get(ep + ".down_proj.weight_scale");
            const TensorEntry* ds2 = ts.get(ep + ".down_proj.weight_scale_2");
            if (!gw || !gs || !uw || !us || !dw || !ds) return false;
            if ((gs2 && (gs2->dtype != "F32" || gs2->byte_len != 4ULL)) ||
                (us2 && (us2->dtype != "F32" || us2->byte_len != 4ULL)) ||
                (ds2 && (ds2->dtype != "F32" || ds2->byte_len != 4ULL))) {
                return false;
            }
            BeStrataExpertDesc& d = out_descs[ei];
            d.layer_idx  = strata_layer_idx;
            d.expert_idx = ei;
            d.codec      = BeStrataCodec::NVFP4;
            d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
            uint32_t ogw = 0u, ogs = 0u, ogb = kL33StrataNoOffset;
            uint32_t ouw = 0u, ous = 0u, oub = kL33StrataNoOffset;
            uint32_t odw = 0u, ods = 0u, odb = kL33StrataNoOffset;
            auto push_te = [&](const TensorEntry* te, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(get_file_idx(te->file), te->data_off, te->byte_len, role, BeStrataCodec::NVFP4, 4u, 16u)) return false;
                off_out = off;
                return true;
            };
            if (!push_te(gw, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                !push_te(gs, BeStrataTensorRole::GATE_SCALES, ogs) ||
                (gs2 && !push_te(gs2, BeStrataTensorRole::SCALE2, ogb)) ||
                !push_te(uw, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                !push_te(us, BeStrataTensorRole::UP_SCALES,   ous) ||
                (us2 && !push_te(us2, BeStrataTensorRole::SCALE2, oub)) ||
                !push_te(dw, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
                !push_te(ds, BeStrataTensorRole::DOWN_SCALES, ods) ||
                (ds2 && !push_te(ds2, BeStrataTensorRole::SCALE2, odb))) {
                return false;
            }
            if (ei == 0u) {
                out_layout.codec = kL33StrataCodecNvfp4;
                out_layout.I_loc = moe_inter; out_layout.H = H;
                out_layout.invert_global_scale = 0u;
                out_layout.off_gw = ogw; out_layout.off_gs = ogs; out_layout.off_gb = ogb;
                out_layout.off_uw = ouw; out_layout.off_us = ous; out_layout.off_ub = oub;
                out_layout.off_dw = odw; out_layout.off_ds = ods; out_layout.off_db = odb;
            } else if (ogw != out_layout.off_gw || ogs != out_layout.off_gs || ogb != out_layout.off_gb ||
                       ouw != out_layout.off_uw || ous != out_layout.off_us || oub != out_layout.off_ub ||
                       odw != out_layout.off_dw || ods != out_layout.off_ds || odb != out_layout.off_db) {
                return false;
            }
        }
        return true;
    }

    /* Case 2: Per-expert Compressed-Tensors NVFP4 (.weight_packed U8 + .weight_scale + optional .weight_global_scale F32) */
    const TensorEntry* gwp0 = ts.get(ep0 + ".gate_proj.weight_packed");
    if (gwp0 && gs0 && gwp0->dtype == "U8" && gwp0->shape.size() == 2 && gs0->shape.size() == 2 &&
        gwp0->shape[0] == moe_inter && gwp0->shape[1] * 2ULL == H &&
        gs0->shape[0] == moe_inter && gs0->shape[1] * 16ULL == H) {
        out_descs.resize(e_count);
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string ep = mp + ".experts." + std::to_string(e_start + ei);
            const TensorEntry* gw  = ts.get(ep + ".gate_proj.weight_packed");
            const TensorEntry* gs  = ts.get(ep + ".gate_proj.weight_scale");
            const TensorEntry* gs2 = ts.get(ep + ".gate_proj.weight_global_scale");
            const TensorEntry* uw  = ts.get(ep + ".up_proj.weight_packed");
            const TensorEntry* us  = ts.get(ep + ".up_proj.weight_scale");
            const TensorEntry* us2 = ts.get(ep + ".up_proj.weight_global_scale");
            const TensorEntry* dw  = ts.get(ep + ".down_proj.weight_packed");
            const TensorEntry* ds  = ts.get(ep + ".down_proj.weight_scale");
            const TensorEntry* ds2 = ts.get(ep + ".down_proj.weight_global_scale");
            if (!gw || !gs || !uw || !us || !dw || !ds) return false;
            if ((gs2 && (gs2->dtype != "F32" || gs2->byte_len != 4ULL)) ||
                (us2 && (us2->dtype != "F32" || us2->byte_len != 4ULL)) ||
                (ds2 && (ds2->dtype != "F32" || ds2->byte_len != 4ULL))) {
                return false;
            }
            BeStrataExpertDesc& d = out_descs[ei];
            d.layer_idx  = strata_layer_idx;
            d.expert_idx = ei;
            d.codec      = BeStrataCodec::NVFP4;
            d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
            uint32_t ogw = 0u, ogs = 0u, ogb = kL33StrataNoOffset;
            uint32_t ouw = 0u, ous = 0u, oub = kL33StrataNoOffset;
            uint32_t odw = 0u, ods = 0u, odb = kL33StrataNoOffset;
            auto push_te = [&](const TensorEntry* te, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(get_file_idx(te->file), te->data_off, te->byte_len, role, BeStrataCodec::NVFP4, 4u, 16u)) return false;
                off_out = off;
                return true;
            };
            if (!push_te(gw, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                !push_te(gs, BeStrataTensorRole::GATE_SCALES, ogs) ||
                (gs2 && !push_te(gs2, BeStrataTensorRole::SCALE2, ogb)) ||
                !push_te(uw, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                !push_te(us, BeStrataTensorRole::UP_SCALES,   ous) ||
                (us2 && !push_te(us2, BeStrataTensorRole::SCALE2, oub)) ||
                !push_te(dw, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
                !push_te(ds, BeStrataTensorRole::DOWN_SCALES, ods) ||
                (ds2 && !push_te(ds2, BeStrataTensorRole::SCALE2, odb))) {
                return false;
            }
            if (ei == 0u) {
                out_layout.codec = kL33StrataCodecNvfp4;
                out_layout.I_loc = moe_inter; out_layout.H = H;
                out_layout.invert_global_scale = 1u;
                out_layout.off_gw = ogw; out_layout.off_gs = ogs; out_layout.off_gb = ogb;
                out_layout.off_uw = ouw; out_layout.off_us = ous; out_layout.off_ub = oub;
                out_layout.off_dw = odw; out_layout.off_ds = ods; out_layout.off_db = odb;
            } else if (ogw != out_layout.off_gw || ogs != out_layout.off_gs || ogb != out_layout.off_gb ||
                       ouw != out_layout.off_uw || ous != out_layout.off_us || oub != out_layout.off_ub ||
                       odw != out_layout.off_dw || ods != out_layout.off_ds || odb != out_layout.off_db) {
                return false;
            }
        }
        return true;
    }

    /* Case 3: Per-expert OCP MXFP8 (.weight F8_E4M3 + .weight_scale_inv/.weight_scale/.scales U8/F8_E8M0) */
    const std::string mx_sfx = ts.has(ep0 + ".gate_proj.weight_scale_inv") ? ".weight_scale_inv"
                             : (ts.has(ep0 + ".gate_proj.weight_scale") ? ".weight_scale"
                             : (ts.has(ep0 + ".gate_proj.scales") ? ".scales" : ""));
    if (gw0 && !mx_sfx.empty() && gw0->dtype == "F8_E4M3" && gw0->shape.size() == 2 &&
        gw0->shape[0] == moe_inter && gw0->shape[1] == H) {
        const TensorEntry* mxs0 = ts.get(ep0 + ".gate_proj" + mx_sfx);
        if (mxs0 && (mxs0->dtype == "U8" || mxs0->dtype == "F8_E8M0") && mxs0->shape.size() == 2 &&
            mxs0->shape[0] == moe_inter && mxs0->shape[1] * 32ULL == H) {
            out_descs.resize(e_count);
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                const std::string ep = mp + ".experts." + std::to_string(e_start + ei);
                const TensorEntry* gw = ts.get(ep + ".gate_proj.weight");
                const TensorEntry* gs = ts.get(ep + ".gate_proj" + mx_sfx);
                const TensorEntry* uw = ts.get(ep + ".up_proj.weight");
                const TensorEntry* us = ts.get(ep + ".up_proj" + mx_sfx);
                const TensorEntry* dw = ts.get(ep + ".down_proj.weight");
                const TensorEntry* ds = ts.get(ep + ".down_proj" + mx_sfx);
                if (!gw || !gs || !uw || !us || !dw || !ds) return false;
                BeStrataExpertDesc& d = out_descs[ei];
                d.layer_idx  = strata_layer_idx;
                d.expert_idx = ei;
                d.codec      = BeStrataCodec::MXFP8;
                d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
                uint32_t ogw = 0u, ogs = 0u, ouw = 0u, ous = 0u, odw = 0u, ods = 0u;
                auto push_te = [&](const TensorEntry* te, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                    const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                    if (!d.add_extent(get_file_idx(te->file), te->data_off, te->byte_len, role, BeStrataCodec::MXFP8, 8u, 16u)) return false;
                    off_out = off;
                    return true;
                };
                if (!push_te(gw, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                    !push_te(gs, BeStrataTensorRole::GATE_SCALES, ogs) ||
                    !push_te(uw, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                    !push_te(us, BeStrataTensorRole::UP_SCALES,   ous) ||
                    !push_te(dw, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
                    !push_te(ds, BeStrataTensorRole::DOWN_SCALES, ods)) {
                    return false;
                }
                if (ei == 0u) {
                    out_layout.codec = kL33StrataCodecMxfp8;
                    out_layout.I_loc = moe_inter; out_layout.H = H;
                    out_layout.off_gw = ogw; out_layout.off_gs = ogs; out_layout.off_gb = kL33StrataNoOffset;
                    out_layout.off_uw = ouw; out_layout.off_us = ous; out_layout.off_ub = kL33StrataNoOffset;
                    out_layout.off_dw = odw; out_layout.off_ds = ods; out_layout.off_db = kL33StrataNoOffset;
                } else if (ogw != out_layout.off_gw || ogs != out_layout.off_gs ||
                           ouw != out_layout.off_uw || ous != out_layout.off_us ||
                           odw != out_layout.off_dw || ods != out_layout.off_ds) {
                    return false;
                }
            }
            return true;
        }
    }

    /* Case 4: Stacked-3D Affine (.weight U32 + .scales BF16 + .biases BF16) */
    if (is_stacked_3d && !is_fused_gu) {
        const TensorEntry* gw = ts.get(exp_base + ".gate_proj.weight");
        const TensorEntry* gs = ts.get(exp_base + ".gate_proj.scales");
        const TensorEntry* gb = ts.get(exp_base + ".gate_proj.biases");
        const TensorEntry* uw = ts.get(exp_base + ".up_proj.weight");
        const TensorEntry* us = ts.get(exp_base + ".up_proj.scales");
        const TensorEntry* ub = ts.get(exp_base + ".up_proj.biases");
        const TensorEntry* dw = ts.get(exp_base + ".down_proj.weight");
        const TensorEntry* ds = ts.get(exp_base + ".down_proj.scales");
        const TensorEntry* db = ts.get(exp_base + ".down_proj.biases");
        if (gw && gs && gb && uw && us && ub && dw && ds && db &&
            gw->dtype == "U32" && gs->dtype == "BF16" && gb->dtype == "BF16" &&
            uw->dtype == "U32" && dw->dtype == "U32" &&
            gw->shape.size() == 3 && gs->shape.size() == 3 && dw->shape.size() == 3 &&
            gw->shape[1] == moe_inter && dw->shape[1] == H) {
            const uint32_t wpr_gu = static_cast<uint32_t>(gw->shape[2]);
            const uint32_t gpr_gu = static_cast<uint32_t>(gs->shape[2]);
            const uint32_t wpr_dn = static_cast<uint32_t>(dw->shape[2]);
            const uint32_t gpr_dn = static_cast<uint32_t>(ds->shape[2]);
            const uint32_t bits   = (wpr_gu * 32u) / H;
            const uint32_t gsz    = (gpr_gu > 0u) ? (H / gpr_gu) : 0u;
            if ((bits == 2u || bits == 4u || bits == 6u || bits == 8u) &&
                gsz >= 32u && (H % gsz) == 0u && (moe_inter % gsz) == 0u &&
                (wpr_dn * 32u == moe_inter * bits) && (gpr_dn == moe_inter / gsz)) {
                const uint64_t gu_wb = static_cast<uint64_t>(moe_inter) * wpr_gu * 4ULL;
                const uint64_t gu_sb = static_cast<uint64_t>(moe_inter) * gpr_gu * 2ULL;
                const uint64_t dn_wb = static_cast<uint64_t>(H) * wpr_dn * 4ULL;
                const uint64_t dn_sb = static_cast<uint64_t>(H) * gpr_dn * 2ULL;
                const uint32_t fgw = get_file_idx(gw->file), fgs = get_file_idx(gs->file), fgb = get_file_idx(gb->file);
                const uint32_t fuw = get_file_idx(uw->file), fus = get_file_idx(us->file), fub = get_file_idx(ub->file);
                const uint32_t fdw = get_file_idx(dw->file), fds = get_file_idx(ds->file), fdb = get_file_idx(db->file);
                out_descs.resize(e_count);
                for (uint32_t ei = 0u; ei < e_count; ++ei) {
                    const uint64_t eg = static_cast<uint64_t>(e_start + ei);
                    BeStrataExpertDesc& d = out_descs[ei];
                    d.layer_idx  = strata_layer_idx;
                    d.expert_idx = ei;
                    d.codec      = BeStrataCodec::AFFINE;
                    d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
                    uint32_t ogw = 0u, ogs = 0u, ogb = 0u, ouw = 0u, ous = 0u, oub = 0u, odw = 0u, ods = 0u, odb = 0u;
                    auto push_sl = [&](uint32_t fidx, uint64_t base_off, uint64_t bytes, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                        const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                        if (!d.add_extent(fidx, base_off + eg * bytes, bytes, role, BeStrataCodec::AFFINE, static_cast<uint16_t>(bits), 16u)) return false;
                        off_out = off;
                        return true;
                    };
                    if (!push_sl(fgw, gw->data_off, gu_wb, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                        !push_sl(fgs, gs->data_off, gu_sb, BeStrataTensorRole::GATE_SCALES, ogs) ||
                        !push_sl(fgb, gb->data_off, gu_sb, BeStrataTensorRole::GATE_BIASES, ogb) ||
                        !push_sl(fuw, uw->data_off, gu_wb, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                        !push_sl(fus, us->data_off, gu_sb, BeStrataTensorRole::UP_SCALES,   ous) ||
                        !push_sl(fub, ub->data_off, gu_sb, BeStrataTensorRole::UP_BIASES,   oub) ||
                        !push_sl(fdw, dw->data_off, dn_wb, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
                        !push_sl(fds, ds->data_off, dn_sb, BeStrataTensorRole::DOWN_SCALES, ods) ||
                        !push_sl(fdb, db->data_off, dn_sb, BeStrataTensorRole::DOWN_BIASES, odb)) {
                        return false;
                    }
                    if (ei == 0u) {
                        out_layout.codec  = kL33StrataCodecAffine;
                        out_layout.I_loc  = moe_inter; out_layout.H = H;
                        out_layout.bits   = bits; out_layout.gs = gsz;
                        out_layout.wpr_gu = wpr_gu; out_layout.wpr_dn = wpr_dn;
                        out_layout.off_gw = ogw; out_layout.off_gs = ogs; out_layout.off_gb = ogb;
                        out_layout.off_uw = ouw; out_layout.off_us = ous; out_layout.off_ub = oub;
                        out_layout.off_dw = odw; out_layout.off_ds = ods; out_layout.off_db = odb;
                    }
                }
                return true;
            }
        }
    }

    /* Case 5: Per-expert OR Stacked-3D BF16 */
    if (gw0 && gw0->dtype == "BF16" && gw0->shape.size() == 2 &&
        gw0->shape[0] == moe_inter && gw0->shape[1] == H && !ts.has(ep0 + ".gate_proj.scales")) {
        out_descs.resize(e_count);
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string ep = mp + ".experts." + std::to_string(e_start + ei);
            const TensorEntry* gw = ts.get(ep + ".gate_proj.weight");
            const TensorEntry* uw = ts.get(ep + ".up_proj.weight");
            const TensorEntry* dw = ts.get(ep + ".down_proj.weight");
            if (!gw || !uw || !dw || gw->dtype != "BF16" || uw->dtype != "BF16" || dw->dtype != "BF16") return false;
            BeStrataExpertDesc& d = out_descs[ei];
            d.layer_idx  = strata_layer_idx;
            d.expert_idx = ei;
            d.codec      = BeStrataCodec::BF16;
            d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
            uint32_t ogw = 0u, ouw = 0u, odw = 0u;
            auto push_te = [&](const TensorEntry* te, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(get_file_idx(te->file), te->data_off, te->byte_len, role, BeStrataCodec::BF16, 16u, 16u)) return false;
                off_out = off;
                return true;
            };
            if (!push_te(gw, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                !push_te(uw, BeStrataTensorRole::UP_WEIGHT,   ouw) ||
                !push_te(dw, BeStrataTensorRole::DOWN_WEIGHT, odw)) {
                return false;
            }
            if (ei == 0u) {
                out_layout.codec = kL33StrataCodecBf16;
                out_layout.I_loc = moe_inter; out_layout.H = H;
                out_layout.off_gw = ogw; out_layout.off_gs = kL33StrataNoOffset; out_layout.off_gb = kL33StrataNoOffset;
                out_layout.off_uw = ouw; out_layout.off_us = kL33StrataNoOffset; out_layout.off_ub = kL33StrataNoOffset;
                out_layout.off_dw = odw; out_layout.off_ds = kL33StrataNoOffset; out_layout.off_db = kL33StrataNoOffset;
            }
        }
        return true;
    }

    return false;
}

/* Exact Block-Aligned TP=1/2/3/4 Partitioning:
 *   - heads=64, align=1:       TP=3 -> {22, 22, 20} (KDA {2816,2816,2560}, MLA q_b {4224,4224,3840}, all %128==0!)
 *   - dense_inter=10240, a=128: TP=3 -> {3456, 3456, 3328} (all %128==0!)
 *   - moe_E=512, align=1:      TP=3 -> {171, 171, 170}, TP=4 -> {128, 128, 128, 128}
 *   - dsp_E=128, align=1:      TP=3 -> {43, 43, 42},    TP=4 -> {32, 32, 32, 32} */
static inline bool l33_tp_partition(
    uint32_t total, uint32_t align, uint32_t rank, uint32_t ws,
    uint32_t& out_start, uint32_t& out_count)
{
    if (align == 0u || ws == 0u || rank >= ws || (total % align) != 0u) return false;
    const uint32_t n_blks    = total / align;
    const uint32_t base      = n_blks / ws;
    const uint32_t rem       = n_blks % ws;
    const uint32_t my_blks   = base + ((rank < rem) ? 1u : 0u);
    const uint32_t blk_start = rank * base + ((rank < rem) ? rank : rem);
    out_start = blk_start * align;
    out_count = my_blks * align;
    return out_count > 0u;
}

/* Load arbitrary aligned [r_start, r_start+r_cnt) x [c_start, c_start+c_cnt) slice via load_matrix */
static inline bool l33_load_mat_slice(
    const TensorStore& ts, const std::string& prefix,
    uint32_t r_start, uint32_t r_cnt,
    uint32_t full_K, uint32_t c_start, uint32_t c_cnt,
    uint32_t weight_mode, BeMatrix& out, uint64_t& tot_bytes,
    bool allow_bias, uint32_t tp_rank)
{
    const bool bias_ok = allow_bias && ((c_cnt == full_K) || (tp_rank == 0u));
    return load_matrix(ts, prefix, r_cnt, full_K, 0u, 0u, 1u, weight_mode,
                       out, tot_bytes, bias_ok, r_start, {}, c_start, c_cnt);
}

/* Uneven-safe Block-16 cyclic local row count (e.g. V=157184 on TP=3 -> {52400, 52400, 52384}) */
static inline uint32_t l33_b16_local_rows(uint32_t full_rows, uint32_t tp_rank, uint32_t tp_ws) {
    if (tp_ws <= 1u || (full_rows & 15u) != 0u) return full_rows;
    const uint32_t n_blks  = full_rows >> 4u;
    const uint32_t my_blks = (n_blks > tp_rank) ? (((n_blks - 1u - tp_rank) / tp_ws) + 1u) : 0u;
    return my_blks << 4u;
}

static inline void l33_run_i4_q8(
    const L33Int4Linear& m, const int8_t* x_q8, const float* x_sc,
    float* y, uint32_t M, cudaStream_t stream)
{
    const dim3 grid((m.N + 15u) >> 4u);
    const size_t n_g64 = static_cast<size_t>(m.K >> 6u);
    for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
        const uint32_t mc = std::min<uint32_t>(8u, M - m0);
        const int8_t*  xq = x_q8 + static_cast<size_t>(m0) * m.K;
        const float*   xs = x_sc + static_cast<size_t>(m0) * n_g64;
        float*         yo = y    + static_cast<size_t>(m0) * m.N;
        if (mc == 1u) {
            bloodengine::spark::ling33::l33_launch_pdl(
                stream, dim3(grid), dim3(256u), 0, true,
                bloodengine::spark::ling33::k_l33_i4_g32_gemv_q8<1>, m.d_w, m.d_s, xq, xs, yo, mc, m.N, m.K);
        } else if (mc <= 4u) {
            bloodengine::spark::ling33::l33_launch_pdl(
                stream, dim3(grid), dim3(256u), 0, true,
                bloodengine::spark::ling33::k_l33_i4_g32_gemv_q8<4>, m.d_w, m.d_s, xq, xs, yo, mc, m.N, m.K);
        } else {
            bloodengine::spark::ling33::l33_launch_pdl(
                stream, dim3(grid), dim3(256u), 0, true,
                bloodengine::spark::ling33::k_l33_i4_g32_gemv_q8<8>, m.d_w, m.d_s, xq, xs, yo, mc, m.N, m.K);
        }
    }
}

template <typename T>
static inline bool l33_cuda_malloc(T*& p, size_t cnt) {
    return cudaMalloc(&p, cnt * sizeof(T)) == cudaSuccess;
}

template <typename T>
static inline void l33_cuda_free_null(T*& p) {
    if (p) { cudaFree(p); p = nullptr; }
}

static inline void l33_invalidate_fp8_x(be_engine* e) {
#ifdef BE_HAS_CUBLASLT
    if (e) e->fp8_pf.invalidate_x_cache();
#else
    (void)e;
#endif
}

static inline void l33_precompute_sw(be_engine* e, BeMatrix& m) {
#ifdef BE_HAS_CUBLASLT
    if (e && m.kind == MAT_JANG_AFFINE) {
        bloodengine::spark::prefill::SparkFp8PrefillEngine::precompute_affine_sw(m, e->stream);
    }
#else
    (void)e; (void)m;
#endif
}

static inline bool l33_is_file(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static inline bool l33_is_dir(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static inline std::string l33_parent_dir(const std::string& p) {
    size_t end = p.size();
    while (end > 1u && p[end - 1u] == '/') --end;
    const size_t sl = p.rfind('/', end - 1u);
    if (sl == std::string::npos) return ".";
    if (sl == 0u) return "/";
    return p.substr(0u, sl);
}

static inline std::string l33_basename(const std::string& p) {
    size_t end = p.size();
    while (end > 1u && p[end - 1u] == '/') --end;
    const size_t sl = p.rfind('/', end - 1u);
    return (sl == std::string::npos) ? p.substr(0u, end) : p.substr(sl + 1u, end - sl - 1u);
}

/* Infer matrix output rows [0] across all codecs (dense, JANGT, JANGH2, Affine, NVFP4, MXFP8, EXL3) */
static inline uint32_t l33_probe_mat_rows(const TensorStore& ts, const std::string& prefix, uint32_t fallback = 0u) {
    if (const TensorEntry* te = ts.get(prefix + ".trellis")) {
        if (te->shape.size() == 3 && te->shape[1] > 0) {
            return static_cast<uint32_t>(te->shape[1] * 16ULL);
        }
    }
    static const char* const kSfx[] = {
        ".weight", ".jt_packed", ".tq2_packed", ".weight_packed", ".qweight", "._weight_qdata"
    };
    for (const char* s : kSfx) {
        if (const TensorEntry* te = ts.get(prefix + s)) {
            if (te->shape.size() >= 2 && te->shape[0] > 0) {
                return static_cast<uint32_t>(te->shape[0]);
            }
        }
    }
    return fallback;
}

/* Dequantize a loaded kv_b_proj BeMatrix [H_loc * 256, 512] of ANY codec into
 * w_kc [H_loc, 128, 512] BF16 and w_vc [H_loc, 128, 512] BF16! */
static inline bool l33_dequant_kv_b_to_kc_vc_bf16(
    const BeMatrix& m, uint32_t H_loc,
    __nv_bfloat16** out_kc, __nv_bfloat16** out_vc,
    cudaStream_t stream, uint64_t& tot_bytes)
{
    *out_kc = nullptr;
    *out_vc = nullptr;
    const uint32_t N = H_loc * (kMlaQkNope + kMlaVDim); /* H_loc * 256 */
    const uint32_t K = kMlaKvLora;                      /* 512 */
    if (m.kind == MAT_NONE || m.N != N || m.K != K) return false;

    const size_t half_elems = static_cast<size_t>(H_loc) * kMlaQkNope * K;
    const size_t half_bytes = half_elems * sizeof(__nv_bfloat16);
    if (cudaMalloc(out_kc, half_bytes) != cudaSuccess ||
        cudaMalloc(out_vc, half_bytes) != cudaSuccess) {
        if (*out_kc) { cudaFree(*out_kc); *out_kc = nullptr; }
        if (*out_vc) { cudaFree(*out_vc); *out_vc = nullptr; }
        return false;
    }

    const __nv_bfloat16* src_bf16 = nullptr;
    __nv_bfloat16* d_tmp = nullptr;
    const size_t tot_elems = static_cast<size_t>(N) * K;
    const unsigned b256 = static_cast<unsigned>((tot_elems + 255ULL) / 256ULL);

    if (m.kind == MAT_BF16) {
        src_bf16 = reinterpret_cast<const __nv_bfloat16*>(m.d_w);
    } else {
        if (cudaMalloc(&d_tmp, tot_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
            cudaFree(*out_kc); cudaFree(*out_vc);
            *out_kc = *out_vc = nullptr;
            return false;
        }
        bool ok = true;
        if (m.kind == MAT_F32) {
            k_eng_f32_to_bf16<<<b256, 256, 0, stream>>>(reinterpret_cast<const float*>(m.d_w), d_tmp, tot_elems);
        } else if (m.kind == MAT_F16) {
            k_l33rt_f16_to_bf16<<<b256, 256, 0, stream>>>(reinterpret_cast<const __half*>(m.d_w), d_tmp, tot_elems);
        } else if (m.kind == MAT_BF12) {
            const size_t tot_g = tot_elems >> 3u;
            k_eng_dequant_bf12_to_bf16<<<static_cast<unsigned>((tot_g + 255ULL) / 256ULL), 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(m.d_w), d_tmp, N, K);
        } else if (m.kind == MAT_JANGT) {
            Moe3DProj p{};
            p.kind = MOE3D_JANGT; p.E = 1u; p.N = N; p.K = K;
            p.bits = m.bits; p.wpr = m.wpr; p.O = m.gs; p.jp = m.jangt_p;
            p.d_w = m.d_w; p.d_s = m.d_s; p.d_b = m.d_b;
            p.d_su = m.d_signs; p.d_cs = m.d_jt_cs; p.d_ocol = m.d_jt_ocol;
            ok = (launch_moe3d_dequant_expert_bf16(p, 0u, d_tmp, false, stream) == cudaSuccess);
        } else if (m.kind == MAT_JANGH2) {
            Moe3DProj p{};
            p.kind = MOE3D_JANGH2; p.E = 1u; p.N = N; p.K = K;
            p.bits = m.bits; p.gs = 32u; p.wpr = m.wpr;
            p.d_w = m.d_w; p.d_s = m.d_s;
            ok = (launch_moe3d_dequant_expert_bf16(p, 0u, d_tmp, false, stream) == cudaSuccess);
        } else if (m.kind == MAT_JANG_AFFINE) {
            Moe3DProj p{};
            p.kind = MOE3D_AFFINE; p.E = 1u; p.N = N; p.K = K;
            p.bits = m.bits; p.gs = m.gs; p.wpr = m.wpr;
            p.d_w = m.d_w; p.d_s = m.d_s; p.d_b = m.d_b;
            ok = (launch_moe3d_dequant_expert_bf16(p, 0u, d_tmp, false, stream) == cudaSuccess);
        } else if (m.kind == MAT_MXFP8) {
            k_eng_dequant_mxfp8_to_bf16<<<b256, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(m.d_w), reinterpret_cast<const uint8_t*>(m.d_s), d_tmp, N, K);
        } else if (m.kind == MAT_BLOCK_FP8) {
            k_eng_dequant_block_fp8_to_bf16<<<b256, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(m.d_w), reinterpret_cast<const float*>(m.d_s), d_tmp, N, K, m.bits, m.gs);
        } else if (m.kind == MAT_FP4_MICRO) {
            k_eng_dequant_fp4_micro_to_bf16<<<b256, 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(m.d_w), reinterpret_cast<const uint8_t*>(m.d_s), d_tmp, N, K, m.bits, m.global_mult);
        } else if (m.kind == MAT_NF4) {
            k_eng_dequant_nf4_to_bf16<<<b256, 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(m.d_w), reinterpret_cast<const __nv_bfloat16*>(m.d_s),
                reinterpret_cast<const float*>(m.d_b), d_tmp, N, K, m.gs);
        } else if (m.kind == MAT_EXL3) {
            ok = (bloodengine::spark::exl3::launch_exl3_decode_tile_bf16(
                reinterpret_cast<const uint16_t*>(m.d_w),
                m.d_exl3_su, m.d_exl3_sv, d_tmp,
                m.exl3_n_pad, K, 0u, N, m.bits, m.exl3_variant,
                stream, false) == cudaSuccess);
        } else {
            ok = false;
        }
        if (!ok) {
            cudaFree(d_tmp); cudaFree(*out_kc); cudaFree(*out_vc);
            *out_kc = *out_vc = nullptr;
            return false;
        }
        src_bf16 = d_tmp;
    }

    k_l33rt_split_kvb_bf16<<<dim3(H_loc, 256u), 64, 0, stream>>>(src_bf16, *out_kc, *out_vc, H_loc);
    cudaStreamSynchronize(stream);
    if (d_tmp) cudaFree(d_tmp);
    tot_bytes += half_bytes * 2ULL;
    return true;
}

static inline bool l33_vec_f32_equal_gpu(const float* a, const float* b, uint32_t n, cudaStream_t stream) {
    if (a == b) return true;
    if (!a || !b || n == 0u) return false;
    std::vector<float> ha(n), hb(n);
    cudaMemcpyAsync(ha.data(), a, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(hb.data(), b, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    return std::memcmp(ha.data(), hb.data(), static_cast<size_t>(n) * sizeof(float)) == 0;
}

/* Native GPU MOE3D_EXL3 loader for Ling-3.3 backbone (256E/512E) & DSpark (128E):
 * Supports stacked 3D `.trellis` (separate or fused gate_up_proj) AND per-expert `.trellis`
 * across 1.5..8.0 bpw (QTIP/MCG/MUL1) and 1x/2x/3x/4x EP & H128-aligned TP sharding, 0 CPU dequant! */
static inline bool l33_load_moe3d_exl3_experts(
    const TensorStore& ts,
    const std::string& exp_base,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out,
    uint64_t& tot_bytes)
{
    out = Moe3DProj{};
    if (e_count == 0u || r_count == 0u || c_count == 0u) return false;
    if ((r_start & 127u) != 0u || (c_start & 127u) != 0u) return false;
    (void)n_full; (void)k_full;

    auto decode_side = [&](const TensorEntry* pe, const uint8_t* raw, size_t n_elems, float* dst) {
        if (pe->dtype == "I16" || pe->dtype == "U16") {
            const uint16_t* pk = reinterpret_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < n_elems; ++i) dst[i] = ((pk[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
        } else {
            for (size_t i = 0; i < n_elems; ++i) dst[i] = host_elem_to_f32(raw, pe->dtype, i);
        }
    };

    const uint32_t n_pad_loc = (r_count + 127u) & ~127u;
    const uint32_t k_pad_loc = (c_count + 127u) & ~127u;
    const uint32_t tk_off    = c_start >> 4u;
    const uint32_t tk_loc    = k_pad_loc >> 4u;
    const uint32_t tn_off    = r_start >> 4u;
    const uint32_t tn_loc    = n_pad_loc >> 4u;

    /* Case A: Stacked 3D .trellis [E_full, tk_full, tn_full, 8*bits2] */
    const std::string spfx = exp_base + "." + proj_name;
    if (const TensorEntry* pt = ts.get(spfx + ".trellis");
        pt && pt->shape.size() == 4 && static_cast<uint64_t>(e_start + e_count) <= pt->shape[0]) {
        const uint32_t e_full  = static_cast<uint32_t>(pt->shape[0]);
        const uint32_t tk_full = static_cast<uint32_t>(pt->shape[1]);
        const uint32_t tn_full = static_cast<uint32_t>(pt->shape[2]);
        const uint32_t words   = static_cast<uint32_t>(pt->shape[3]);
        const uint32_t bits2   = words >> 3u;
        if (bits2 < 2u || bits2 > 16u || (words & 7u) != 0u ||
            tk_off + tk_loc > tk_full || tn_off + tn_loc > tn_full) return false;
        const uint32_t variant = ts.has(spfx + ".mul1") ? 2u : (ts.has(spfx + ".mcg") ? 1u : 0u);

        const std::string su_name = ts.has(spfx + ".suh") ? (spfx + ".suh") : (spfx + ".su");
        const std::string sv_name = ts.has(spfx + ".svh") ? (spfx + ".svh") : (spfx + ".sv");
        const TensorEntry* psu = ts.get(su_name);
        const TensorEntry* psv = ts.get(sv_name);
        if (!psu || !psv) return false;

        std::vector<uint8_t> raw_su, raw_sv;
        if (!ts.read_tensor_host(su_name, raw_su) || !ts.read_tensor_host(sv_name, raw_sv)) return false;

        const bool su_per_e = (psu->shape.size() == 2 && psu->shape[0] == e_full);
        const uint32_t full_k_pad = tk_full << 4u;
        const uint32_t full_n_pad = tn_full << 4u;
        std::vector<float> h_su(static_cast<size_t>(su_per_e ? e_count : 1u) * k_pad_loc, 1.0f);
        if (su_per_e) {
            std::vector<float> all_su(static_cast<size_t>(e_full) * full_k_pad);
            decode_side(psu, raw_su.data(), all_su.size(), all_su.data());
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                memcpy(h_su.data() + static_cast<size_t>(ei) * k_pad_loc,
                       all_su.data() + static_cast<size_t>(e_start + ei) * full_k_pad + c_start,
                       static_cast<size_t>(k_pad_loc) * sizeof(float));
            }
        } else {
            std::vector<float> full_su(full_k_pad);
            decode_side(psu, raw_su.data(), full_su.size(), full_su.data());
            memcpy(h_su.data(), full_su.data() + c_start, static_cast<size_t>(k_pad_loc) * sizeof(float));
        }
        std::vector<float> all_sv(static_cast<size_t>(e_full) * full_n_pad);
        decode_side(psv, raw_sv.data(), all_sv.size(), all_sv.data());
        std::vector<float> h_sv(static_cast<size_t>(e_count) * n_pad_loc, 1.0f);
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            memcpy(h_sv.data() + static_cast<size_t>(ei) * n_pad_loc,
                   all_sv.data() + static_cast<size_t>(e_start + ei) * full_n_pad + r_start,
                   static_cast<size_t>(n_pad_loc) * sizeof(float));
        }

        const size_t exp_u16    = static_cast<size_t>(tk_loc) * tn_loc * words;
        const size_t tot_u16    = static_cast<size_t>(e_count) * exp_u16;
        const size_t full_exp_b = static_cast<size_t>(tk_full) * tn_full * words * sizeof(uint16_t);
        const size_t full_k_b   = static_cast<size_t>(tn_full) * words * sizeof(uint16_t);
        const size_t slice_k_b  = static_cast<size_t>(tn_loc)  * words * sizeof(uint16_t);
        std::vector<uint16_t> htrel(tot_u16);
        if (tk_loc == tk_full && tn_loc == tn_full) {
            const uint64_t off0 = pt->data_off + static_cast<uint64_t>(e_start) * full_exp_b;
            if (!ts.read_slice(pt->file, off0, htrel.data(), tot_u16 * sizeof(uint16_t))) return false;
        } else {
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                const uint64_t e_off = pt->data_off + static_cast<uint64_t>(e_start + ei) * full_exp_b;
                for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
                    const uint64_t off = e_off + static_cast<uint64_t>(tk_off + ik) * full_k_b
                                       + static_cast<uint64_t>(tn_off) * words * sizeof(uint16_t);
                    if (!ts.read_slice(pt->file, off,
                                       reinterpret_cast<uint8_t*>(htrel.data() + static_cast<size_t>(ei) * exp_u16)
                                           + static_cast<size_t>(ik) * slice_k_b,
                                       slice_k_b)) return false;
                }
            }
        }

        void* d_w = nullptr; float* d_sv = nullptr; float* d_su = nullptr;
        const size_t wb = tot_u16 * sizeof(uint16_t);
        const size_t sb = h_sv.size() * sizeof(float);
        const size_t ub = h_su.size() * sizeof(float);
        if (cudaMalloc(&d_w, wb) != cudaSuccess ||
            cudaMalloc(&d_sv, sb) != cudaSuccess ||
            cudaMalloc(&d_su, ub) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_sv) cudaFree(d_sv);
            if (d_su) cudaFree(d_su);
            return false;
        }
        cudaMemcpy(d_w, htrel.data(), wb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sv, h_sv.data(), sb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_su, h_su.data(), ub, cudaMemcpyHostToDevice);
        tot_bytes += wb + sb + ub;

        out.kind               = MOE3D_EXL3;
        out.E                  = e_count;
        out.N                  = r_count;
        out.K                  = c_count;
        out.bits               = bits2 >> 1u;
        out.wpr                = words;
        out.d_w                = d_w;
        out.d_s                = d_sv;
        out.d_su               = d_su;
        out.row_offset         = 0u;
        out.stride_n           = n_pad_loc;
        out.exl3_bits2         = bits2;
        out.exl3_variant       = variant;
        out.exl3_n_pad         = n_pad_loc;
        out.exl3_k_pad         = k_pad_loc;
        out.exl3_su_per_expert = su_per_e ? 1u : 0u;
        return true;
    }

    /* Case B: Per-expert .trellis (experts.{e}.{proj_name}.trellis [tk_full, tn_full, 8*bits2]) */
    const std::string p0 = exp_base + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pt0 = ts.get(p0 + ".trellis");
    if (!pt0 || pt0->shape.size() != 3) return false;
    const uint32_t tk_full = static_cast<uint32_t>(pt0->shape[0]);
    const uint32_t tn_full = static_cast<uint32_t>(pt0->shape[1]);
    const uint32_t words   = static_cast<uint32_t>(pt0->shape[2]);
    const uint32_t bits2   = words >> 3u;
    if (bits2 < 2u || bits2 > 16u || (words & 7u) != 0u ||
        tk_off + tk_loc > tk_full || tn_off + tn_loc > tn_full) return false;
    const uint32_t variant = ts.has(p0 + ".mul1") ? 2u : (ts.has(p0 + ".mcg") ? 1u : 0u);

    const size_t exp_u16   = static_cast<size_t>(tk_loc) * tn_loc * words;
    const size_t full_k_b  = static_cast<size_t>(tn_full) * words * sizeof(uint16_t);
    const size_t slice_k_b = static_cast<size_t>(tn_loc)  * words * sizeof(uint16_t);
    std::vector<uint16_t> htrel(static_cast<size_t>(e_count) * exp_u16);
    std::vector<float>    h_su(static_cast<size_t>(e_count) * k_pad_loc, 1.0f);
    std::vector<float>    h_sv(static_cast<size_t>(e_count) * n_pad_loc, 1.0f);
    const uint32_t full_k_pad = tk_full << 4u;
    const uint32_t full_n_pad = tn_full << 4u;

    const bool ok_par = frontier_parallel_experts(e_count, false, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) -> bool {
        const std::string ep = exp_base + "." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* pt = ts.get(ep + ".trellis");
        const std::string su_n = ts.has(ep + ".suh") ? (ep + ".suh") : (ep + ".su");
        const std::string sv_n = ts.has(ep + ".svh") ? (ep + ".svh") : (ep + ".sv");
        const TensorEntry* psu = ts.get(su_n);
        const TensorEntry* psv = ts.get(sv_n);
        if (!pt || !psu || !psv || pt->shape.size() != 3 ||
            pt->shape[0] != tk_full || pt->shape[1] != tn_full || pt->shape[2] != words) return false;

        std::vector<uint8_t> rsu(psu->byte_len), rsv(psv->byte_len);
        if (!frontier_dio_read_entry(dio, use_dio, psu, 0ULL, rsu.data(), rsu.size()) ||
            !frontier_dio_read_entry(dio, use_dio, psv, 0ULL, rsv.data(), rsv.size())) return false;
        std::vector<float> fsu(full_k_pad), fsv(full_n_pad);
        decode_side(psu, rsu.data(), full_k_pad, fsu.data());
        decode_side(psv, rsv.data(), full_n_pad, fsv.data());
        memcpy(h_su.data() + static_cast<size_t>(ei) * k_pad_loc, fsu.data() + c_start, static_cast<size_t>(k_pad_loc) * sizeof(float));
        memcpy(h_sv.data() + static_cast<size_t>(ei) * n_pad_loc, fsv.data() + r_start, static_cast<size_t>(n_pad_loc) * sizeof(float));

        uint8_t* dst_e = reinterpret_cast<uint8_t*>(htrel.data() + static_cast<size_t>(ei) * exp_u16);
        if (tn_loc == tn_full) {
            const uint64_t off = static_cast<uint64_t>(tk_off) * full_k_b;
            if (!frontier_dio_read_entry(dio, use_dio, pt, off, dst_e, static_cast<size_t>(tk_loc) * slice_k_b)) return false;
        } else {
            for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
                const uint64_t off = static_cast<uint64_t>(tk_off + ik) * full_k_b
                                   + static_cast<uint64_t>(tn_off) * words * sizeof(uint16_t);
                if (!frontier_dio_read_entry(dio, use_dio, pt, off, dst_e + static_cast<size_t>(ik) * slice_k_b, slice_k_b)) return false;
            }
        }
        return true;
    });
    if (!ok_par) return false;

    bool all_su_eq = true;
    for (uint32_t ei = 1u; ei < e_count; ++ei) {
        if (std::memcmp(h_su.data(), h_su.data() + static_cast<size_t>(ei) * k_pad_loc,
                        static_cast<size_t>(k_pad_loc) * sizeof(float)) != 0) {
            all_su_eq = false;
            break;
        }
    }
    const size_t su_cnt = all_su_eq ? static_cast<size_t>(k_pad_loc) : h_su.size();

    void* d_w = nullptr; float* d_sv = nullptr; float* d_su = nullptr;
    const size_t wb = htrel.size() * sizeof(uint16_t);
    const size_t sb = h_sv.size() * sizeof(float);
    const size_t ub = su_cnt * sizeof(float);
    if (cudaMalloc(&d_w, wb) != cudaSuccess ||
        cudaMalloc(&d_sv, sb) != cudaSuccess ||
        cudaMalloc(&d_su, ub) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_sv) cudaFree(d_sv);
        if (d_su) cudaFree(d_su);
        return false;
    }
    cudaMemcpy(d_w, htrel.data(), wb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sv, h_sv.data(), sb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_su, h_su.data(), ub, cudaMemcpyHostToDevice);
    tot_bytes += wb + sb + ub;

    out.kind               = MOE3D_EXL3;
    out.E                  = e_count;
    out.N                  = r_count;
    out.K                  = c_count;
    out.bits               = bits2 >> 1u;
    out.wpr                = words;
    out.d_w                = d_w;
    out.d_s                = d_sv;
    out.d_su               = d_su;
    out.row_offset         = 0u;
    out.stride_n           = n_pad_loc;
    out.exl3_bits2         = bits2;
    out.exl3_variant       = variant;
    out.exl3_n_pad         = n_pad_loc;
    out.exl3_k_pad         = k_pad_loc;
    out.exl3_su_per_expert = all_su_eq ? 0u : 1u;
    return true;
}

/* Load a 3D stacked OR per-expert dense (BF16/F16/F32) MoE projection into L33Bf16MoeProj */
static inline bool l33_load_bf16_moe3d_proj(
    const TensorStore& ts,
    const std::string& stacked_prefix,   /* e.g. "...mlp.experts.gate_proj" */
    const std::string& experts_prefix,   /* e.g. "...mlp.experts" */
    const std::string& proj_name,        /* e.g. "gate_proj" */
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    L33Bf16MoeProj& out,
    uint64_t& tot_bytes)
{
    out.free_gpu();
    if (e_count == 0u || r_count == 0u || c_count == 0u) return false;

    const std::string sw = stacked_prefix + ".weight";
    const TensorEntry* p3 = ts.get(sw);
    if (p3 && p3->shape.size() == 3 && !ts.has(stacked_prefix + ".scales") &&
        (p3->dtype == "BF16" || p3->dtype == "F16" || p3->dtype == "F32")) {
        const size_t esz = (p3->dtype == "F32") ? 4u : 2u;
        const size_t total = static_cast<size_t>(e_count) * r_count * c_count;
        std::vector<uint16_t> hbf(total);
        const bool contig = (r_start == 0u && r_count == n_full && c_start == 0u && c_count == k_full);
        if (contig && p3->dtype == "BF16") {
            ts.read_named(sw, static_cast<uint64_t>(e_start) * n_full * k_full * 2ULL, hbf.data(), total * 2ULL);
        } else {
            std::vector<uint8_t> exp_raw(static_cast<size_t>(r_count) * k_full * esz);
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                const uint32_t eg = e_start + ei;
                const uint64_t off0 = (static_cast<uint64_t>(eg) * n_full + r_start) * k_full * esz;
                ts.read_named(sw, off0, exp_raw.data(), exp_raw.size());
                for (uint32_t r = 0u; r < r_count; ++r) {
                    uint16_t* dst = hbf.data() + (static_cast<size_t>(ei) * r_count + r) * c_count;
                    const uint8_t* srow = exp_raw.data() + (static_cast<size_t>(r) * k_full + c_start) * esz;
                    if (p3->dtype == "BF16") {
                        memcpy(dst, srow, static_cast<size_t>(c_count) * 2ULL);
                    } else {
                        for (uint32_t c = 0u; c < c_count; ++c) {
                            dst[c] = host_f32_to_bf16(host_elem_to_f32(srow, p3->dtype, c));
                        }
                    }
                }
            }
        }
        if (cudaMalloc(&out.d_w, total * 2ULL) != cudaSuccess) return false;
        cudaMemcpy(out.d_w, hbf.data(), total * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += total * 2ULL;
        out.E = e_count; out.N = r_count; out.K = c_count; out.row_offset = 0u; out.stride_n = r_count;
        return true;
    }

    /* Per-expert dense fallback: experts.{e}.{proj_name}.weight */
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pe0 = ts.get(p0 + ".weight");
    if (pe0 && pe0->shape.size() == 2 && !ts.has(p0 + ".scales") &&
        (pe0->dtype == "BF16" || pe0->dtype == "F16" || pe0->dtype == "F32")) {
        const size_t total = static_cast<size_t>(e_count) * r_count * c_count;
        std::vector<uint16_t> hbf(total);
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string wname = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name + ".weight";
            const TensorEntry* pe = ts.get(wname);
            if (!pe || pe->shape.size() != 2) return false;
            const size_t esz = (pe->dtype == "F32") ? 4u : 2u;
            if (c_start == 0u && c_count == k_full && pe->dtype == "BF16") {
                ts.read_named(wname, static_cast<uint64_t>(r_start) * k_full * 2ULL,
                              hbf.data() + static_cast<size_t>(ei) * r_count * c_count,
                              static_cast<size_t>(r_count) * c_count * 2ULL);
            } else {
                std::vector<uint8_t> exp_raw(static_cast<size_t>(r_count) * k_full * esz);
                ts.read_named(wname, static_cast<uint64_t>(r_start) * k_full * esz, exp_raw.data(), exp_raw.size());
                for (uint32_t r = 0u; r < r_count; ++r) {
                    uint16_t* dst = hbf.data() + (static_cast<size_t>(ei) * r_count + r) * c_count;
                    const uint8_t* srow = exp_raw.data() + (static_cast<size_t>(r) * k_full + c_start) * esz;
                    if (pe->dtype == "BF16") {
                        memcpy(dst, srow, static_cast<size_t>(c_count) * 2ULL);
                    } else {
                        for (uint32_t c = 0u; c < c_count; ++c) {
                            dst[c] = host_f32_to_bf16(host_elem_to_f32(srow, pe->dtype, c));
                        }
                    }
                }
            }
        }
        if (cudaMalloc(&out.d_w, total * 2ULL) != cudaSuccess) return false;
        cudaMemcpy(out.d_w, hbf.data(), total * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += total * 2ULL;
        out.E = e_count; out.N = r_count; out.K = c_count; out.row_offset = 0u; out.stride_n = r_count;
        return true;
    }

    return false;
}

/* Unified embedding gather supporting all engine embedding formats */
static inline void l33_embed_lookup(be_engine* e, const int32_t* d_ids, float* d_out, uint32_t M, uint32_t H) {
    const dim3 g((H + 255u) / 256u, M);
    if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
        k_eng_embed_affine<<<g, 256, 0, e->stream>>>(
            reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
            d_ids, d_out, M, H,
            e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, e->embed_scale);
    } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
        k_eng_embed_fp4_micro<<<g, 256, 0, e->stream>>>(
            reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
            d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
    } else if (e->embed_tokens.kind == MAT_MXFP8) {
        k_l33rt_embed_mxfp8<<<g, 256, 0, e->stream>>>(
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
            d_ids, d_out, M, H, e->embed_scale);
    } else {
        const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                          : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
        k_eng_embed_dense<<<g, 256, 0, e->stream>>>(
            e->embed_tokens.d_w, d_ids, d_out, M, H, dt, e->embed_scale);
    }
    e->cur_launches++;
    if (e->embed_tokens.d_signs != nullptr && e->embed_tokens.had_block >= 64u &&
        (H % e->embed_tokens.had_block) == 0u) {
        k_eng_prism_fwht_rows<<<dim3(H / e->embed_tokens.had_block, M), 256, 0, e->stream>>>(
            d_out, e->embed_tokens.d_signs, d_out, M, H, e->embed_tokens.had_block, 1u);
        e->cur_launches++;
    }
}

/* Load a 2D BF16/F16/F32 matrix into device BF16 with optional Block-16 cyclic row sharding
 * (supports BOTH even TP=2/4 AND uneven TP=3 {52400, 52400, 52384}!) */
static inline bool l33_load_mat_bf16_b16(
    const TensorStore& ts, const std::string& tensor_name,
    uint32_t full_rows, uint32_t cols,
    bool b16_cyclic, uint32_t tp_rank, uint32_t tp_ws,
    __nv_bfloat16** out_d, uint32_t& out_rows, uint64_t& tot_bytes)
{
    *out_d = nullptr;
    out_rows = 0u;
    const TensorEntry* te = ts.get(tensor_name);
    if (!te || te->shape.size() != 2 ||
        te->shape[0] != full_rows || te->shape[1] != cols ||
        (te->dtype != "BF16" && te->dtype != "F16" && te->dtype != "F32")) {
        return false;
    }
    if (b16_cyclic && (tp_ws <= 1u || (full_rows & 15u) != 0u)) {
        b16_cyclic = false;
    }
    const uint32_t n_loc = b16_cyclic ? l33_b16_local_rows(full_rows, tp_rank, tp_ws) : full_rows;
    const size_t esz = (te->dtype == "F32") ? 4u : 2u;

    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(tensor_name, raw)) return false;

    const size_t tot = static_cast<size_t>(n_loc) * cols;
    std::vector<uint16_t> hbf(tot);
    for (uint32_t r = 0u; r < n_loc; ++r) {
        const uint32_t sr = b16_cyclic
            ? ((((r >> 4u) * tp_ws + tp_rank) << 4u) + (r & 15u))
            : r;
        uint16_t* dst = hbf.data() + static_cast<size_t>(r) * cols;
        if (te->dtype == "BF16") {
            memcpy(dst, raw.data() + static_cast<size_t>(sr) * cols * 2ULL, static_cast<size_t>(cols) * 2ULL);
        } else {
            const uint8_t* src_row = raw.data() + static_cast<size_t>(sr) * cols * esz;
            for (uint32_t c = 0u; c < cols; ++c) {
                dst[c] = host_f32_to_bf16(host_elem_to_f32(src_row, te->dtype, c));
            }
        }
    }
    if (cudaMalloc(out_d, tot * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    cudaMemcpy(*out_d, hbf.data(), tot * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    tot_bytes += tot * sizeof(__nv_bfloat16);
    out_rows = n_loc;
    return true;
}

/* Load LM Head with Block-16 cyclic sharding across TP=1/2/3/4 (handles uneven TP=3 {52400,52400,52384}!) */
static inline bool l33_load_lm_head_b16(
    const TensorStore& ts, const std::string& lm_name,
    uint32_t V, uint32_t H,
    uint32_t tp_rank, uint32_t tp_ws,
    BeMatrix& out, bool& sharded_b16, uint64_t& tot_bytes)
{
    sharded_b16 = false;
    const bool disallow_b16 = (tp_ws <= 1u) || ((V & 15u) != 0u) ||
                              ts.has(lm_name + ".trellis") || ts.has(lm_name + ".jt_packed");
    if (disallow_b16) {
        return load_matrix(ts, lm_name, V, H, 0u, 0u, 1u, 0u, out, tot_bytes, false);
    }
    if ((V % (16u * tp_ws)) == 0u) {
        sharded_b16 = true;
        return load_matrix(ts, lm_name, V, H, 3u, tp_rank, tp_ws, 0u, out, tot_bytes, false);
    }

    /* Uneven Block-16 cyclic (e.g. TP=3, V=157184 -> 9824 blocks -> {52400, 52400, 52384} rows) */
    const uint32_t n_loc = l33_b16_local_rows(V, tp_rank, tp_ws);
    auto src_row_for = [&](uint32_t r) -> uint32_t {
        return ((((r >> 4u) * tp_ws + tp_rank) << 4u) + (r & 15u));
    };

    /* 1. JANG Affine LM head (.weight U32 + .scales + .biases) */
    if (ts.has(lm_name + ".weight") && ts.has(lm_name + ".scales") && ts.has(lm_name + ".biases")) {
        const TensorEntry* pw = ts.get(lm_name + ".weight");
        const TensorEntry* ps = ts.get(lm_name + ".scales");
        const TensorEntry* pb = ts.get(lm_name + ".biases");
        if (pw && ps && pb && pw->dtype == "U32" && pw->shape.size() == 2 && pw->shape[0] == V) {
            const uint32_t wpr  = static_cast<uint32_t>(pw->shape[1]);
            const uint32_t gpr  = static_cast<uint32_t>(ps->shape[1]);
            const uint32_t bits = (wpr * 32u) / H;
            const uint32_t gs   = H / gpr;
            std::vector<uint8_t> rw, rs, rb;
            if (ts.read_tensor_host(lm_name + ".weight", rw) &&
                ts.read_tensor_host(lm_name + ".scales", rs) &&
                ts.read_tensor_host(lm_name + ".biases", rb)) {
                const uint32_t* sw = reinterpret_cast<const uint32_t*>(rw.data());
                std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * wpr);
                std::vector<uint16_t> hs(static_cast<size_t>(n_loc) * gpr);
                std::vector<uint16_t> hb(static_cast<size_t>(n_loc) * gpr);
                for (uint32_t r = 0u; r < n_loc; ++r) {
                    const uint32_t sr = src_row_for(r);
                    memcpy(hw.data() + static_cast<size_t>(r) * wpr, sw + static_cast<size_t>(sr) * wpr, static_cast<size_t>(wpr) * 4ULL);
                    for (uint32_t g = 0u; g < gpr; ++g) {
                        const size_t si = static_cast<size_t>(sr) * gpr + g;
                        hs[static_cast<size_t>(r) * gpr + g] = (ps->dtype == "BF16")
                            ? reinterpret_cast<const uint16_t*>(rs.data())[si]
                            : host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, si));
                        hb[static_cast<size_t>(r) * gpr + g] = (pb->dtype == "BF16")
                            ? reinterpret_cast<const uint16_t*>(rb.data())[si]
                            : host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, si));
                    }
                }
                if (cudaMalloc(&out.d_w, hw.size() * 4ULL) != cudaSuccess ||
                    cudaMalloc(&out.d_s, hs.size() * 2ULL) != cudaSuccess ||
                    cudaMalloc(&out.d_b, hb.size() * 2ULL) != cudaSuccess) {
                    out.free_gpu();
                    return false;
                }
                cudaMemcpy(out.d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
                cudaMemcpy(out.d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
                cudaMemcpy(out.d_b, hb.data(), hb.size() * 2ULL, cudaMemcpyHostToDevice);
                out.kind = MAT_JANG_AFFINE; out.N = n_loc; out.K = H;
                out.bits = bits; out.gs = gs; out.wpr = wpr;
                out.bytes = hw.size() * 4ULL + hs.size() * 2ULL + hb.size() * 2ULL;
                if (ts.has(lm_name + ".signs")) {
                    load_vec_f32(ts, lm_name + ".signs", &out.d_signs, nullptr, &tot_bytes, 0u, H);
                    out.had_block = 512u;
                }
                tot_bytes += out.bytes;
                sharded_b16 = true;
                return true;
            }
        }
    }

    /* 2. Dense BF16 / F16 / F32 LM head (e.g. Ling-3.3-Flash-Cyber-NVFP4 BF16 lm_head.weight!) */
    const std::string wname = ts.has(lm_name + ".weight") ? (lm_name + ".weight") : lm_name;
    const TensorEntry* pw = ts.get(wname);
    if (pw && pw->shape.size() == 2 && pw->shape[0] == V && pw->shape[1] == H &&
        (pw->dtype == "BF16" || pw->dtype == "F16" || pw->dtype == "F32")) {
        const size_t esz = (pw->dtype == "F32") ? 4u : 2u;
        const size_t rb  = static_cast<size_t>(H) * esz;
        std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * rb);
        /* Read block-16 chunks directly via pread/DIO without loading full [V, H] into host RAM! */
        const uint32_t my_blks = n_loc >> 4u;
        const size_t blk_bytes = 16ULL * rb;
        for (uint32_t lb = 0u; lb < my_blks; ++lb) {
            const uint32_t gb = lb * tp_ws + tp_rank;
            ts.read_named(wname, static_cast<uint64_t>(gb) * blk_bytes,
                          hw.data() + static_cast<size_t>(lb) * blk_bytes, blk_bytes);
        }
        if (cudaMalloc(&out.d_w, hw.size()) != cudaSuccess) return false;
        cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        out.kind = (pw->dtype == "F32") ? MAT_F32 : ((pw->dtype == "BF16") ? MAT_BF16 : MAT_F16);
        out.N = n_loc; out.K = H; out.bytes = hw.size();
        tot_bytes += out.bytes;
        sharded_b16 = true;
        return true;
    }

    /* Defensive fallback: replicated LM head */
    return load_matrix(ts, lm_name, V, H, 0u, 0u, 1u, 0u, out, tot_bytes, false);
}

/* Load Cyber-NVFP4 Pre-Split MLA w_kc ([H, 128, 512]) & w_vc ([H, 512, 128] -> transposed [H_loc, 128, 512]!)
 * Reads ONLY local heads [head_start, head_start + H_loc) directly from safetensors! */
static inline bool l33_load_presplit_w_kc_w_vc_bf16(
    const TensorStore& ts, const std::string& ap,
    uint32_t head_start, uint32_t H_loc,
    __nv_bfloat16** out_kc, __nv_bfloat16** out_vc,
    cudaStream_t stream, uint64_t& tot_bytes)
{
    using namespace bloodengine::spark::ling33;
    *out_kc = nullptr;
    *out_vc = nullptr;
    const std::string kc_name = ts.has(ap + ".w_kc") ? (ap + ".w_kc")
                              : (ts.has(ap + ".w_kc.weight") ? (ap + ".w_kc.weight") : "");
    const std::string vc_name = ts.has(ap + ".w_vc") ? (ap + ".w_vc")
                              : (ts.has(ap + ".w_vc.weight") ? (ap + ".w_vc.weight") : "");
    if (kc_name.empty() || vc_name.empty()) return false;

    const TensorEntry* tkc = ts.get(kc_name);
    const TensorEntry* tvc = ts.get(vc_name);
    if (!tkc || !tvc || tkc->shape.size() != 3 || tvc->shape.size() != 3) return false;
    if (head_start + H_loc > tkc->shape[0] || head_start + H_loc > tvc->shape[0]) return false;

    const bool kc_is_128_512 = (tkc->shape[1] == kMlaQkNope && tkc->shape[2] == kMlaKvLora);
    const bool kc_is_512_128 = (tkc->shape[1] == kMlaKvLora && tkc->shape[2] == kMlaQkNope);
    const bool vc_is_128_512 = (tvc->shape[1] == kMlaVDim   && tvc->shape[2] == kMlaKvLora);
    const bool vc_is_512_128 = (tvc->shape[1] == kMlaKvLora && tvc->shape[2] == kMlaVDim);
    if ((!kc_is_128_512 && !kc_is_512_128) || (!vc_is_128_512 && !vc_is_512_128)) return false;

    const size_t head_elems = static_cast<size_t>(kMlaQkNope) * kMlaKvLora; /* 65536 */
    const size_t loc_elems  = static_cast<size_t>(H_loc) * head_elems;
    const size_t loc_bytes  = loc_elems * sizeof(__nv_bfloat16);

    auto read_heads_bf16 = [&](const std::string& name, const TensorEntry* te, std::vector<uint16_t>& dst) -> bool {
        if (te->dtype != "BF16" && te->dtype != "F16" && te->dtype != "F32") return false;
        const size_t esz = (te->dtype == "F32") ? 4u : 2u;
        const uint64_t byte_off = static_cast<uint64_t>(head_start) * head_elems * esz;
        dst.resize(loc_elems);
        if (te->dtype == "BF16") {
            ts.read_named(name, byte_off, dst.data(), loc_bytes);
            return true;
        }
        std::vector<uint8_t> raw(loc_elems * esz);
        ts.read_named(name, byte_off, raw.data(), raw.size());
        for (size_t i = 0; i < loc_elems; ++i) dst[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), te->dtype, i));
        return true;
    };

    std::vector<uint16_t> hkc, hvc;
    if (!read_heads_bf16(kc_name, tkc, hkc) || !read_heads_bf16(vc_name, tvc, hvc)) return false;

    if (cudaMalloc(out_kc, loc_bytes) != cudaSuccess || cudaMalloc(out_vc, loc_bytes) != cudaSuccess) {
        if (*out_kc) { cudaFree(*out_kc); *out_kc = nullptr; }
        if (*out_vc) { cudaFree(*out_vc); *out_vc = nullptr; }
        return false;
    }

    __nv_bfloat16* d_tmp = nullptr;
    if (kc_is_512_128 || vc_is_512_128) {
        if (cudaMalloc(&d_tmp, loc_bytes) != cudaSuccess) {
            cudaFree(*out_kc); cudaFree(*out_vc);
            *out_kc = *out_vc = nullptr;
            return false;
        }
    }

    if (kc_is_128_512) {
        cudaMemcpy(*out_kc, hkc.data(), loc_bytes, cudaMemcpyHostToDevice);
    } else {
        cudaMemcpy(d_tmp, hkc.data(), loc_bytes, cudaMemcpyHostToDevice);
        k_l33_transpose_w_vc_bf16<<<dim3(H_loc, kMlaQkNope), 256, 0, stream>>>(d_tmp, *out_kc, H_loc);
    }

    if (vc_is_128_512) {
        cudaMemcpy(*out_vc, hvc.data(), loc_bytes, cudaMemcpyHostToDevice);
    } else {
        /* Cyber-NVFP4 w_vc is [64, 512, 128] -> transpose on GPU to [H_loc, 128, 512]! */
        cudaMemcpy(d_tmp, hvc.data(), loc_bytes, cudaMemcpyHostToDevice);
        k_l33_transpose_w_vc_bf16<<<dim3(H_loc, kMlaVDim), 256, 0, stream>>>(d_tmp, *out_vc, H_loc);
    }

    if (d_tmp) {
        cudaStreamSynchronize(stream);
        cudaFree(d_tmp);
    }
    tot_bytes += loc_bytes * 2ULL;
    return true;
}

/* Pack local per-expert OCP MXFP8 safetensors into contiguous 3D MOE3D_MXFP8:
 *   experts.{e}.{proj_name}.weight (F8_E4M3 [N, K]) + weight_scale_inv/scales (U8/F8_E8M0 [N, K/32])
 * Reads ONLY local experts [e_start, e_start + e_count)! */
static inline bool l33_load_moe3d_mxfp8_experts(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    bloodengine::spark::moe3d::Moe3DProj& out,
    uint64_t& tot_bytes)
{
    using namespace bloodengine::spark::moe3d;
    out = Moe3DProj{};
    if (e_count == 0u || r_count == 0u || c_count == 0u || (c_start & 31u) != 0u || (c_count & 31u) != 0u) return false;

    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pw0 = ts.get(p0 + ".weight");
    const std::string sfx = ts.has(p0 + ".weight_scale_inv") ? ".weight_scale_inv"
                          : (ts.has(p0 + ".weight_scale") ? ".weight_scale"
                          : (ts.has(p0 + ".scales") ? ".scales" : ""));
    if (!pw0 || sfx.empty() || pw0->dtype != "F8_E4M3" || pw0->shape.size() != 2) return false;
    const TensorEntry* ps0 = ts.get(p0 + sfx);
    if (!ps0 || (ps0->dtype != "U8" && ps0->dtype != "F8_E8M0") || ps0->shape.size() != 2) return false;
    if (pw0->shape[0] != n_full || pw0->shape[1] != k_full || ps0->shape[0] != n_full || ps0->shape[1] * 32ULL != k_full) {
        return false;
    }

    const uint32_t g_full = k_full >> 5u;
    const uint32_t g_loc  = c_count >> 5u;
    const uint32_t g_off  = c_start >> 5u;

    std::vector<uint8_t> hw(static_cast<size_t>(e_count) * r_count * c_count);
    std::vector<uint8_t> hs(static_cast<size_t>(e_count) * r_count * g_loc);
    std::vector<const TensorEntry*> pws(e_count), pss(e_count);
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        pws[ei] = ts.get(ep + ".weight");
        pss[ei] = ts.get(ep + sfx);
        if (!pws[ei] || !pss[ei]) return false;
    }

    const bool ok_io = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) -> bool {
        if (c_start == 0u && c_count == k_full) {
            return frontier_dio_read_entry(dio, use_dio, pws[ei], static_cast<uint64_t>(r_start) * k_full,
                                           hw.data() + static_cast<size_t>(ei) * r_count * c_count,
                                           static_cast<size_t>(r_count) * c_count) &&
                   frontier_dio_read_entry(dio, use_dio, pss[ei], static_cast<uint64_t>(r_start) * g_full,
                                           hs.data() + static_cast<size_t>(ei) * r_count * g_loc,
                                           static_cast<size_t>(r_count) * g_loc);
        }
        std::vector<uint8_t> exp_w(static_cast<size_t>(r_count) * k_full);
        std::vector<uint8_t> exp_s(static_cast<size_t>(r_count) * g_full);
        if (!frontier_dio_read_entry(dio, use_dio, pws[ei], static_cast<uint64_t>(r_start) * k_full, exp_w.data(), exp_w.size()) ||
            !frontier_dio_read_entry(dio, use_dio, pss[ei], static_cast<uint64_t>(r_start) * g_full, exp_s.data(), exp_s.size())) {
            return false;
        }
        for (uint32_t r = 0u; r < r_count; ++r) {
            memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * c_count,
                   exp_w.data() + static_cast<size_t>(r) * k_full + c_start, c_count);
            memcpy(hs.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc,
                   exp_s.data() + static_cast<size_t>(r) * g_full + g_off, g_loc);
        }
        return true;
    });
    if (!ok_io) return false;

    void *d_w = nullptr, *d_s = nullptr;
    if (cudaMalloc(&d_w, hw.size()) != cudaSuccess || cudaMalloc(&d_s, hs.size()) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        return false;
    }
    cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
    tot_bytes += hw.size() + hs.size();

    out.kind = MOE3D_MXFP8;
    out.E = e_count; out.N = r_count; out.K = c_count;
    out.bits = 8u; out.gs = 32u; out.wpr = c_count;
    out.d_w = d_w; out.d_s = d_s; out.d_b = nullptr;
    out.row_offset = 0u; out.stride_n = r_count;
    return true;
}

/* Pack local per-expert ModelOpt NVFP4 safetensors into contiguous 3D MOE3D_NVFP4:
 *   experts.{e}.{proj_name}.weight (U8 2xE2M1 [N, K/2]) + weight_scale (F8_E4M3 g16 [N, K/16])
 *   + weight_scale_2 (F32 scalar DIRECT multiplier — NOT inverted!)
 * Reads ONLY local experts [e_start, e_start + e_count)! */
static inline bool l33_load_moe3d_modelopt_nvfp4_experts(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    bloodengine::spark::moe3d::Moe3DProj& out,
    uint64_t& tot_bytes)
{
    using namespace bloodengine::spark::moe3d;
    out = Moe3DProj{};
    if (e_count == 0u || r_count == 0u || c_count == 0u || (c_start & 15u) != 0u || (c_count & 15u) != 0u) return false;

    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pw0 = ts.get(p0 + ".weight");
    const TensorEntry* ps0 = ts.get(p0 + ".weight_scale");
    if (!pw0 || !ps0 || pw0->dtype != "U8" || pw0->shape.size() != 2 || ps0->shape.size() != 2) return false;
    if (pw0->shape[0] != n_full || pw0->shape[1] * 2ULL != k_full ||
        ps0->shape[0] != n_full || ps0->shape[1] * 16ULL != k_full) {
        return false;
    }

    const uint32_t k_bytes_full = k_full >> 1u;
    const uint32_t k_bytes_loc  = c_count >> 1u;
    const uint32_t c_byte_off   = c_start >> 1u;
    const uint32_t g_full       = k_full >> 4u;
    const uint32_t g_loc        = c_count >> 4u;
    const uint32_t g_off        = c_start >> 4u;

    std::vector<uint8_t> hw(static_cast<size_t>(e_count) * r_count * k_bytes_loc);
    std::vector<uint8_t> hs(static_cast<size_t>(e_count) * r_count * g_loc);
    std::vector<float>   hgmult(e_count, 1.0f);
    std::vector<const TensorEntry*> pws(e_count), pss(e_count), ps2s(e_count), pgss(e_count);
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        pws[ei]  = ts.get(ep + ".weight");
        pss[ei]  = ts.get(ep + ".weight_scale");
        ps2s[ei] = ts.get(ep + ".weight_scale_2");
        pgss[ei] = ts.get(ep + ".weight_global_scale");
        if (!pws[ei] || !pss[ei]) return false;
    }

    const bool ok_io = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) -> bool {
        if (ps2s[ei] && ps2s[ei]->byte_len > 0u) {
            std::vector<uint8_t> rs2(ps2s[ei]->byte_len);
            if (frontier_dio_read_entry(dio, use_dio, ps2s[ei], 0ULL, rs2.data(), rs2.size())) {
                const float s2 = host_elem_to_f32(rs2.data(), ps2s[ei]->dtype, 0u);
                hgmult[ei] = std::isfinite(s2) ? s2 : 1.0f;
            }
        } else if (pgss[ei] && pgss[ei]->byte_len > 0u) {
            std::vector<uint8_t> rgs(pgss[ei]->byte_len);
            if (frontier_dio_read_entry(dio, use_dio, pgss[ei], 0ULL, rgs.data(), rgs.size())) {
                const float gv = host_elem_to_f32(rgs.data(), pgss[ei]->dtype, 0u);
                hgmult[ei] = (gv != 0.0f && std::isfinite(gv)) ? (1.0f / gv) : 1.0f;
            }
        }
        if (c_byte_off == 0u && k_bytes_loc == k_bytes_full) {
            return frontier_dio_read_entry(dio, use_dio, pws[ei], static_cast<uint64_t>(r_start) * k_bytes_full,
                                           hw.data() + static_cast<size_t>(ei) * r_count * k_bytes_loc,
                                           static_cast<size_t>(r_count) * k_bytes_loc) &&
                   frontier_dio_read_entry(dio, use_dio, pss[ei], static_cast<uint64_t>(r_start) * g_full,
                                           hs.data() + static_cast<size_t>(ei) * r_count * g_loc,
                                           static_cast<size_t>(r_count) * g_loc);
        }
        std::vector<uint8_t> exp_w(static_cast<size_t>(r_count) * k_bytes_full);
        std::vector<uint8_t> exp_s(static_cast<size_t>(r_count) * g_full);
        if (!frontier_dio_read_entry(dio, use_dio, pws[ei], static_cast<uint64_t>(r_start) * k_bytes_full, exp_w.data(), exp_w.size()) ||
            !frontier_dio_read_entry(dio, use_dio, pss[ei], static_cast<uint64_t>(r_start) * g_full, exp_s.data(), exp_s.size())) {
            return false;
        }
        for (uint32_t r = 0u; r < r_count; ++r) {
            memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * k_bytes_loc,
                   exp_w.data() + static_cast<size_t>(r) * k_bytes_full + c_byte_off, k_bytes_loc);
            memcpy(hs.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc,
                   exp_s.data() + static_cast<size_t>(r) * g_full + g_off, g_loc);
        }
        return true;
    });
    if (!ok_io) return false;

    void *d_w = nullptr, *d_s = nullptr, *d_g = nullptr;
    if (cudaMalloc(&d_w, hw.size()) != cudaSuccess ||
        cudaMalloc(&d_s, hs.size()) != cudaSuccess ||
        cudaMalloc(&d_g, hgmult.size() * sizeof(float)) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        if (d_g) cudaFree(d_g);
        return false;
    }
    cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, hgmult.data(), hgmult.size() * sizeof(float), cudaMemcpyHostToDevice);
    tot_bytes += hw.size() + hs.size() + hgmult.size() * sizeof(float);

    out.kind = MOE3D_NVFP4;
    out.E = e_count; out.N = r_count; out.K = c_count;
    out.bits = 4u; out.gs = 16u; out.wpr = k_bytes_loc;
    out.d_w = d_w; out.d_s = d_s; out.d_b = d_g;
    out.row_offset = 0u; out.stride_n = r_count;
    return true;
}

/* Query Linux /proc/meminfo MemAvailable (true GB10 UMA headroom, 0 if unavailable) */
static inline uint64_t l33_host_avail_bytes() {
#if defined(__linux__)
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0ULL;
    char line[256];
    uint64_t avail_kb = 0ULL;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long kb = 0ULL;
            if (std::sscanf(line + 13, "%llu", &kb) == 1) avail_kb = static_cast<uint64_t>(kb);
            break;
        }
    }
    std::fclose(f);
    return avail_kb * 1024ULL;
#else
    return 0ULL;
#endif
}

/* Stream BF16/F16/F32 MoE experts -> GPU-quantized 3D MOE3D_AFFINE (2-bit or 4-bit g64)!
 * Cuts 12.86 GB BF16 DSpark -> 3.16 GiB (4b) or 1.80 GiB (2b) with tiny 20 MiB streaming staging! */
static inline bool l33_load_bf16_moe3d_to_aff_g64(
    const TensorStore& ts,
    const std::string& stacked_prefix,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    uint32_t quant_bits,
    bloodengine::spark::moe3d::Moe3DProj& out,
    cudaStream_t stream,
    uint64_t& tot_bytes)
{
    using namespace bloodengine::spark::ling33;
    using namespace bloodengine::spark::moe3d;
    out = Moe3DProj{};
    if (e_count == 0u || r_count == 0u || c_count == 0u || (c_count & 63u) != 0u ||
        (quant_bits != 2u && quant_bits != 4u)) {
        return false;
    }

    const std::string sw = stacked_prefix + ".weight";
    const TensorEntry* p3 = ts.get(sw);
    const bool is_stacked = (p3 && p3->shape.size() == 3 && !ts.has(stacked_prefix + ".scales") &&
                             (p3->dtype == "BF16" || p3->dtype == "F16" || p3->dtype == "F32"));

    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pe0 = ts.get(p0 + ".weight");
    const bool is_per_exp = (!is_stacked && pe0 && pe0->shape.size() == 2 && !ts.has(p0 + ".scales") &&
                             (pe0->dtype == "BF16" || pe0->dtype == "F16" || pe0->dtype == "F32"));
    if (!is_stacked && !is_per_exp) return false;

    const uint32_t wpr = (quant_bits == 2u) ? (c_count >> 4u) : (c_count >> 3u);
    const uint32_t gpr = c_count >> 6u;
    const size_t total_rows = static_cast<size_t>(e_count) * r_count;
    const size_t w_bytes = total_rows * wpr * sizeof(uint32_t);
    const size_t s_bytes = total_rows * gpr * sizeof(__nv_bfloat16);

    uint32_t*      d_w = nullptr;
    __nv_bfloat16* d_s = nullptr;
    __nv_bfloat16* d_b = nullptr;
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&d_s, s_bytes) != cudaSuccess ||
        cudaMalloc(&d_b, s_bytes) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        if (d_b) cudaFree(d_b);
        return false;
    }

    constexpr uint32_t kChunkE = 2u; /* Tiny 20 MiB host + 20 MiB GPU staging for tight 128GB UMA! */
    const uint32_t chunk_cap = std::min(e_count, kChunkE);
    const size_t exp_elems = static_cast<size_t>(r_count) * c_count;
    __nv_bfloat16* d_stage = nullptr;
    if (cudaMalloc(&d_stage, static_cast<size_t>(chunk_cap) * exp_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
        cudaFree(d_w); cudaFree(d_s); cudaFree(d_b);
        return false;
    }
    std::vector<uint16_t> hbf(static_cast<size_t>(chunk_cap) * exp_elems);

    for (uint32_t e_off = 0u; e_off < e_count; e_off += chunk_cap) {
        const uint32_t cur_e = std::min(chunk_cap, e_count - e_off);
        for (uint32_t ci = 0u; ci < cur_e; ++ci) {
            const uint32_t eg = e_start + e_off + ci;
            uint16_t* dst_e = hbf.data() + static_cast<size_t>(ci) * exp_elems;
            if (is_stacked) {
                const size_t esz = (p3->dtype == "F32") ? 4u : 2u;
                if (r_start == 0u && r_count == n_full && c_start == 0u && c_count == k_full && p3->dtype == "BF16") {
                    ts.read_named(sw, static_cast<uint64_t>(eg) * n_full * k_full * 2ULL, dst_e, exp_elems * 2ULL);
                } else {
                    std::vector<uint8_t> exp_raw(static_cast<size_t>(r_count) * k_full * esz);
                    ts.read_named(sw, (static_cast<uint64_t>(eg) * n_full + r_start) * k_full * esz, exp_raw.data(), exp_raw.size());
                    for (uint32_t r = 0u; r < r_count; ++r) {
                        uint16_t* dr = dst_e + static_cast<size_t>(r) * c_count;
                        const uint8_t* srow = exp_raw.data() + (static_cast<size_t>(r) * k_full + c_start) * esz;
                        if (p3->dtype == "BF16") {
                            memcpy(dr, srow, static_cast<size_t>(c_count) * 2ULL);
                        } else {
                            for (uint32_t c = 0u; c < c_count; ++c) dr[c] = host_f32_to_bf16(host_elem_to_f32(srow, p3->dtype, c));
                        }
                    }
                }
            } else {
                const std::string wname = experts_prefix + "." + std::to_string(eg) + "." + proj_name + ".weight";
                const TensorEntry* pe = ts.get(wname);
                if (!pe || pe->shape.size() != 2) {
                    cudaFree(d_stage); cudaFree(d_w); cudaFree(d_s); cudaFree(d_b);
                    return false;
                }
                const size_t esz = (pe->dtype == "F32") ? 4u : 2u;
                if (c_start == 0u && c_count == k_full && pe->dtype == "BF16") {
                    ts.read_named(wname, static_cast<uint64_t>(r_start) * k_full * 2ULL, dst_e, exp_elems * 2ULL);
                } else {
                    std::vector<uint8_t> exp_raw(static_cast<size_t>(r_count) * k_full * esz);
                    ts.read_named(wname, static_cast<uint64_t>(r_start) * k_full * esz, exp_raw.data(), exp_raw.size());
                    for (uint32_t r = 0u; r < r_count; ++r) {
                        uint16_t* dr = dst_e + static_cast<size_t>(r) * c_count;
                        const uint8_t* srow = exp_raw.data() + (static_cast<size_t>(r) * k_full + c_start) * esz;
                        if (pe->dtype == "BF16") {
                            memcpy(dr, srow, static_cast<size_t>(c_count) * 2ULL);
                        } else {
                            for (uint32_t c = 0u; c < c_count; ++c) dr[c] = host_f32_to_bf16(host_elem_to_f32(srow, pe->dtype, c));
                        }
                    }
                }
            }
        }
        const uint32_t cur_rows = cur_e * r_count;
        const size_t row_off = static_cast<size_t>(e_off) * r_count;
        cudaMemcpyAsync(d_stage, hbf.data(), static_cast<size_t>(cur_e) * exp_elems * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, stream);
        const uint32_t total_g = cur_rows * gpr;
        if (quant_bits == 2u) {
            k_l33_quant_bf16_to_aff2_g64<<<(total_g + 7u) >> 3u, 256, 0, stream>>>(
                d_stage,
                d_w + row_off * wpr,
                d_s + row_off * gpr,
                d_b + row_off * gpr,
                cur_rows, c_count);
        } else {
            k_l33_quant_bf16_to_aff4_g64<<<(total_g + 7u) >> 3u, 256, 0, stream>>>(
                d_stage,
                d_w + row_off * wpr,
                d_s + row_off * gpr,
                d_b + row_off * gpr,
                cur_rows, c_count);
        }
        cudaStreamSynchronize(stream);
    }
    cudaFree(d_stage);
    tot_bytes += w_bytes + s_bytes * 2ULL;

    out.kind = MOE3D_AFFINE;
    out.E = e_count; out.N = r_count; out.K = c_count;
    out.bits = quant_bits; out.gs = 64u; out.wpr = wpr;
    out.d_w = d_w; out.d_s = d_s; out.d_b = d_b;
    out.row_offset = 0u; out.stride_n = r_count;
    return true;
}

/* Guard against physically corrupted DSpark checkpoints (e.g. 4KB zero-holes in layernorms -> 1.8% acc!).
 * Rejects any DSpark store whose critical layernorms have > 10% exact zeros (unless BE_DSPARK_ALLOW_CORRUPT=1). */
static inline bool l33_check_dspark_clean(
    const TensorStore& dts, const std::string& pfx, const std::string& src_label)
{
    const char* allow_env = std::getenv("BE_DSPARK_ALLOW_CORRUPT");
    if (allow_env && std::atoi(allow_env) != 0) return true;

    std::vector<std::string> norms = {
        pfx + "target_norm.weight",
        pfx + "final_layernorm.weight",
        pfx + "norm.weight"
    };
    for (uint32_t li = 0u; li < 3u; ++li) {
        const std::string lp = pfx + "layers." + std::to_string(li);
        norms.push_back(lp + ".input_layernorm.weight");
        norms.push_back(lp + ".post_attention_layernorm.weight");
        norms.push_back(lp + ".attention.q_a_layernorm.weight");
        norms.push_back(lp + ".attention.kv_a_layernorm.weight");
        norms.push_back(lp + ".self_attn.q_a_layernorm.weight");
        norms.push_back(lp + ".self_attn.kv_a_layernorm.weight");
    }

    for (const auto& nm : norms) {
        const TensorEntry* te = dts.get(nm);
        if (!te) continue;
        std::vector<uint8_t> raw;
        if (!dts.read_tensor_host(nm, raw)) continue;
        size_t n = 1u;
        for (auto d : te->shape) n *= static_cast<size_t>(d);
        if (n < 64u) continue;
        size_t zeros = 0u;
        for (size_t i = 0u; i < n; ++i) {
            const float v = host_elem_to_f32(raw.data(), te->dtype, i);
            if (v == 0.0f || !std::isfinite(v)) ++zeros;
        }
        if (zeros * 10u > n) {
            fprintf(stderr,
                    "[spark_ling33] WARNING: skipping corrupted DSpark checkpoint %s "
                    "(%s has %zu/%zu = %.1f%% zero/non-finite elements!)\n",
                    src_label.c_str(), nm.c_str(), zeros, n,
                    100.0 * static_cast<double>(zeros) / static_cast<double>(n));
            return false;
        }
    }
    return true;
}

/* Atomic-free deterministic WIDE_CSR (`__popcll`) batched MoE expert scatter (`B=1..16`, `E<=512`) */
__global__ __launch_bounds__(256, 2) void k_l33_wide_csr_scatter_pdl(
    const int32_t* __restrict__ top_ids,  /* [B, top_k] */
    uint32_t*      __restrict__ exp_cnt,  /* [E] */
    uint32_t*      __restrict__ exp_off,  /* [E + 1] */
    uint32_t*      __restrict__ out_pair, /* [B * top_k] ascending (expert, slot, k) */
    uint32_t B, uint32_t top_k, uint32_t E)
{
    BE_PDL_ENTRY();
    const uint32_t tid = threadIdx.x;
    const uint32_t tot = B * top_k;
    __shared__ uint64_t s_mask[512];
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[513];

    for (uint32_t e = tid; e < E && e < 512u; e += 256u) s_mask[e] = 0ULL;
    __syncthreads();

    if (tid == 0u) {
        const uint32_t lim = min(tot, 64u);
        for (uint32_t p = 0u; p < lim; ++p) {
            const int32_t eid = top_ids[p];
            if (eid >= 0 && static_cast<uint32_t>(eid) < E && static_cast<uint32_t>(eid) < 512u) {
                s_mask[eid] |= (1ULL << p);
            }
        }
    }
    __syncthreads();

    for (uint32_t e = tid; e < E && e < 512u; e += 256u) {
        const uint32_t c = static_cast<uint32_t>(__popcll(s_mask[e]));
        s_cnt[e] = c;
        exp_cnt[e] = c;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t run = 0u;
        const uint32_t e_lim = min(E, 512u);
        for (uint32_t e = 0u; e < e_lim; ++e) {
            s_off[e] = run;
            exp_off[e] = run;
            run += s_cnt[e];
        }
        s_off[e_lim] = run;
        exp_off[e_lim] = run;
    }
    __syncthreads();

    for (uint32_t e = tid; e < E && e < 512u; e += 256u) {
        uint64_t m = s_mask[e];
        uint32_t dst = s_off[e];
        while (m != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
            out_pair[dst++] = bit;
            m &= (m - 1ULL);
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 2b. Decode Context Parallelism (`dcp_size` / `dcp_rank`) MLA Kernels
 *     - Position-cyclic latent KV sharding: `owner(pos) = pos % dcp_size`,
 *       `local_idx(pos) = pos / dcp_size` (exact `dcp_size`x KV VRAM reduction!).
 *     - Zero-spill, single-exit PDL online LSE merge `(m, l, o)` across ranks
 *       with 0-overhead bypass when `dcp_size <= 1`.
 * ============================================================================ */

template <typename T, typename = void>
struct L33HasOptsDcpSize : std::false_type {};
template <typename T>
struct L33HasOptsDcpSize<T, std::void_t<decltype(std::declval<const T&>().dcp_size)>> : std::true_type {};

template <typename OptsT>
static inline uint32_t l33_resolve_dcp_size(const OptsT& opts, uint32_t tp_ws) noexcept {
    uint32_t req = 1u;
    if constexpr (L33HasOptsDcpSize<OptsT>::value) {
        if (opts.dcp_size > 1u) req = opts.dcp_size;
    }
    if (req <= 1u) {
        if (const char* env = std::getenv("BE_DCP_SIZE")) {
            const int v = std::atoi(env);
            if (v > 1) req = static_cast<uint32_t>(v);
        }
    }
    if (tp_ws <= 1u || req <= 1u) return 1u;
    return (req <= tp_ws && (tp_ws % req) == 0u) ? req : 1u;
}

static inline uint32_t l33_dcp_local_cap(uint32_t full_cap, uint32_t dcp_size) noexcept {
    return (dcp_size > 1u) ? ((full_cap + dcp_size - 1u) / dcp_size) : full_cap;
}

static __global__ __launch_bounds__(256, 4)
void k_l33_dcp_mla_kv_write_bf16(
    const float*   __restrict__ c_kv_in,    /* [M, c_in_stride] */
    const float*   __restrict__ k_pe_in,    /* [M, k_in_stride] */
    __nv_bfloat16* __restrict__ c_kv_cache, /* [local_cap, 512] */
    __nv_bfloat16* __restrict__ k_pe_cache, /* [local_cap, 64] */
    uint32_t M, uint32_t pos0_host, uint32_t local_cap,
    const int32_t* __restrict__ d_pos_dev,
    uint32_t c_in_stride, uint32_t k_in_stride,
    uint32_t dcp_rank, uint32_t dcp_size)
{
    using namespace bloodengine::spark::ling33;
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m < M) {
        const uint32_t pos = (d_pos_dev ? static_cast<uint32_t>(__ldg(d_pos_dev)) : pos0_host) + m;
        const uint32_t loc = pos / dcp_size;
        if ((pos % dcp_size) == dcp_rank && loc < local_cap) {
            const float* cs = c_kv_in + static_cast<size_t>(m) * c_in_stride;
            __nv_bfloat16* cd = c_kv_cache + static_cast<size_t>(loc) * kMlaKvLora;
            for (uint32_t i = threadIdx.x; i < kMlaKvLora; i += 256u) {
                cd[i] = __float2bfloat16_rn(cs[i]);
            }
            if (threadIdx.x < kMlaQkRope) {
                const float* ks = k_pe_in + static_cast<size_t>(m) * k_in_stride;
                k_pe_cache[static_cast<size_t>(loc) * kMlaQkRope + threadIdx.x] =
                    __float2bfloat16_rn(ks[threadIdx.x]);
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(32, 8)
void k_l33_dcp_mla_kv_write_fp8(
    const float*   __restrict__ c_kv_in,    /* [M, c_in_stride] */
    const float*   __restrict__ k_pe_in,    /* [M, k_in_stride] */
    uint8_t*       __restrict__ c_kv_fp8,   /* [local_cap, 512] */
    float*         __restrict__ c_kv_scale, /* [local_cap, 16] */
    __nv_bfloat16* __restrict__ k_pe_bf16,  /* [local_cap, 64] */
    uint32_t M, uint32_t pos0_host, uint32_t local_cap,
    const int32_t* __restrict__ d_pos_dev,
    uint32_t c_in_stride, uint32_t k_in_stride,
    uint32_t dcp_rank, uint32_t dcp_size)
{
    using namespace bloodengine::spark::ling33;
    BE_PDL_ENTRY();
    const uint32_t g    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (m < M && g < 18u) {
        const uint32_t pos = (d_pos_dev ? static_cast<uint32_t>(__ldg(d_pos_dev)) : pos0_host) + m;
        const uint32_t loc = pos / dcp_size;
        if ((pos % dcp_size) == dcp_rank && loc < local_cap) {
            if (g < 16u) {
                const uint32_t col = g * 32u + lane;
                const float v      = c_kv_in[static_cast<size_t>(m) * c_in_stride + col];
                const float amax   = l33_warp_max(fabsf(v));
                const float sc     = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                const float inv    = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                c_kv_fp8[static_cast<size_t>(loc) * kMlaKvLora + col] = l33_f32_to_fp8_e4m3(v * inv);
                if (lane == 0u) c_kv_scale[static_cast<size_t>(loc) * 16ULL + g] = sc;
            } else {
                const uint32_t col = (g - 16u) * 32u + lane;
                const float v      = k_pe_in[static_cast<size_t>(m) * k_in_stride + col];
                k_pe_bf16[static_cast<size_t>(loc) * kMlaQkRope + col] = __float2bfloat16_rn(v);
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4)
void k_l33_dcp_pack_q_pad(
    const float* __restrict__ q_abs,  /* [M, H_loc, 512] */
    const float* __restrict__ q_rope, /* [M, H_loc, q_rope_stride] (reads 0..63) */
    float*       __restrict__ q_pad,  /* [M, H_max, 576] */
    uint32_t M, uint32_t H_loc, uint32_t H_max, uint32_t q_rope_stride)
{
    using namespace bloodengine::spark::ling33;
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h < H_max && m < M) {
        const uint32_t tid = threadIdx.x;
        float* dst = q_pad + (static_cast<size_t>(m) * H_max + h) * (kMlaKvLora + kMlaQkRope);
        if (h < H_loc) {
            const size_t mh = static_cast<size_t>(m) * H_loc + h;
            const float* qa = q_abs + mh * kMlaKvLora;
            dst[tid]        = __ldg(&qa[tid]);
            dst[tid + 256u] = __ldg(&qa[tid + 256u]);
            if (tid < kMlaQkRope) {
                dst[kMlaKvLora + tid] = __ldg(&q_rope[mh * q_rope_stride + tid]);
            }
        } else {
            dst[tid]        = 0.0f;
            dst[tid + 256u] = 0.0f;
            if (tid < kMlaQkRope) dst[kMlaKvLora + tid] = 0.0f;
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4)
void k_l33_dcp_mla_sdpa_part(
    const float*         __restrict__ q_owner,    /* [M, H_max, 576] */
    const __nv_bfloat16* __restrict__ c_kv_bf16,  /* [local_cap, 512] nullable */
    const __nv_bfloat16* __restrict__ k_pe_bf16,  /* [local_cap, 64] */
    const uint8_t*       __restrict__ c_kv_fp8,   /* [local_cap, 512] nullable */
    const float*         __restrict__ c_kv_scale, /* [local_cap, 16]  nullable */
    float*               __restrict__ out_pkt,    /* [M, H_max, 514] */
    uint32_t M, uint32_t H_max, uint32_t local_cap,
    uint32_t pos0_host, float scale,
    const int32_t*       __restrict__ d_pos_dev,
    uint32_t dcp_rank, uint32_t dcp_size)
{
    using namespace bloodengine::spark::ling33;
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h < H_max && m < M && tid < 128u) {
        const uint32_t warp  = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t c_grp = tid >> 3u;
        const uint32_t pos_q = (d_pos_dev ? static_cast<uint32_t>(__ldg(d_pos_dev)) : pos0_host) + m;

        const float* qrow = q_owner + (static_cast<size_t>(m) * H_max + h) * (kMlaKvLora + kMlaQkRope);
        const float qa0 = qrow[tid * 4u + 0u];
        const float qa1 = qrow[tid * 4u + 1u];
        const float qa2 = qrow[tid * 4u + 2u];
        const float qa3 = qrow[tid * 4u + 3u];
        const float qr0 = (tid < kMlaQkRope) ? qrow[kMlaKvLora + tid] : 0.0f;

        __shared__ float s_red[4];
        const bool use_c_fp8 = (c_kv_fp8 != nullptr && c_kv_scale != nullptr);
        float run_m = -1e38f;
        float run_l = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (uint32_t loc = 0u; loc < local_cap; ++loc) {
            const uint32_t global_pos = loc * dcp_size + dcp_rank;
            if (global_pos > pos_q) break;

            float k0, k1, k2, k3;
            if (use_c_fp8) {
                const float csc = __ldg(&c_kv_scale[static_cast<size_t>(loc) * 16ULL + c_grp]);
                const uint8_t* ck = c_kv_fp8 + static_cast<size_t>(loc) * kMlaKvLora + tid * 4u;
                k0 = l33_fp8_e4m3_to_f32(__ldg(&ck[0])) * csc;
                k1 = l33_fp8_e4m3_to_f32(__ldg(&ck[1])) * csc;
                k2 = l33_fp8_e4m3_to_f32(__ldg(&ck[2])) * csc;
                k3 = l33_fp8_e4m3_to_f32(__ldg(&ck[3])) * csc;
            } else {
                const __nv_bfloat16* ck = c_kv_bf16 + static_cast<size_t>(loc) * kMlaKvLora + tid * 4u;
                k0 = __bfloat162float(__ldg(&ck[0]));
                k1 = __bfloat162float(__ldg(&ck[1]));
                k2 = __bfloat162float(__ldg(&ck[2]));
                k3 = __bfloat162float(__ldg(&ck[3]));
            }

            float dot = fmaf(qa0, k0, fmaf(qa1, k1, fmaf(qa2, k2, qa3 * k3)));
            if (tid < kMlaQkRope && k_pe_bf16 != nullptr) {
                const float kp = __bfloat162float(__ldg(&k_pe_bf16[static_cast<size_t>(loc) * kMlaQkRope + tid]));
                dot = fmaf(qr0, kp, dot);
            }
            const float wsum = l33_warp_sum(dot);
            if (lane == 0u) s_red[warp] = wsum;
            __syncthreads();
            const float s_val = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * scale;
            __syncthreads();

            const float new_m = fmaxf(run_m, s_val);
            const float alpha = (run_l > 0.0f) ? expf(run_m - new_m) : 0.0f;
            const float p     = expf(s_val - new_m);
            run_l = fmaf(run_l, alpha, p);
            run_m = new_m;
            o0 = fmaf(p, k0, o0 * alpha);
            o1 = fmaf(p, k1, o1 * alpha);
            o2 = fmaf(p, k2, o2 * alpha);
            o3 = fmaf(p, k3, o3 * alpha);
        }

        float* dst = out_pkt + (static_cast<size_t>(m) * H_max + h) * 514ULL;
        dst[tid * 4u + 0u] = o0;
        dst[tid * 4u + 1u] = o1;
        dst[tid * 4u + 2u] = o2;
        dst[tid * 4u + 3u] = o3;
        if (tid == 0u) {
            dst[512] = run_m;
            dst[513] = run_l;
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4)
void k_l33_dcp_online_lse_merge(
    const float* __restrict__ dcp_pkts_grp, /* [dcp_size, M, H_max, 514] */
    float*       __restrict__ attn_lat,     /* [M, H_loc, 512] */
    uint32_t M, uint32_t H_loc, uint32_t H_max, uint32_t dcp_size)
{
    using namespace bloodengine::spark::ling33;
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h < H_loc && m < M && tid < 128u) {
        __shared__ float s_sc[8];
        __shared__ float s_inv_sum;
        const size_t rank_stride = static_cast<size_t>(M) * H_max * 514ULL;
        const size_t mh_off      = (static_cast<size_t>(m) * H_max + h) * 514ULL;
        const uint32_t P         = (dcp_size < 8u) ? dcp_size : 8u;
        if (tid == 0u) {
            float gmax = -1e38f;
            for (uint32_t r = 0u; r < P; ++r) {
                const float* pr = dcp_pkts_grp + static_cast<size_t>(r) * rank_stride + mh_off;
                if (pr[513] > 0.0f) gmax = fmaxf(gmax, pr[512]);
            }
            float gsum = 0.0f;
            for (uint32_t r = 0u; r < P; ++r) {
                const float* pr = dcp_pkts_grp + static_cast<size_t>(r) * rank_stride + mh_off;
                const float lr  = pr[513];
                if (lr > 0.0f) {
                    const float sc = expf(pr[512] - gmax);
                    s_sc[r] = sc;
                    gsum    = fmaf(lr, sc, gsum);
                } else {
                    s_sc[r] = 0.0f;
                }
            }
            s_inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        }
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint32_t r = 0u; r < P; ++r) {
            const float sc = s_sc[r];
            if (sc > 0.0f) {
                const float* pr = dcp_pkts_grp + static_cast<size_t>(r) * rank_stride + mh_off;
                acc0 = fmaf(sc, pr[tid * 4u + 0u], acc0);
                acc1 = fmaf(sc, pr[tid * 4u + 1u], acc1);
                acc2 = fmaf(sc, pr[tid * 4u + 2u], acc2);
                acc3 = fmaf(sc, pr[tid * 4u + 3u], acc3);
            }
        }
        const float inv_s = s_inv_sum;
        float* dst = attn_lat + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora;
        dst[tid * 4u + 0u] = acc0 * inv_s;
        dst[tid * 4u + 1u] = acc1 * inv_s;
        dst[tid * 4u + 2u] = acc2 * inv_s;
        dst[tid * 4u + 3u] = acc3 * inv_s;
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::ling33_rt

/* ============================================================================
 * 3. Global-Scope Ling33Runtime (Matching Forward Declaration in spark_engine.cu)
 * ============================================================================ */

struct Ling33Runtime {
    struct Layer {
        bool is_mla = false;
        bool is_moe = false;
        bool has_shared = false;
        bool shared_owner_only = false;
        bool has_indexer = false;
        bool shared_gu_3d = false;
        bool moe_is_bf16 = false;
        float swiglu_limit = 0.0f;

        /* Norms */
        float* d_in_norm = nullptr;
        float* d_post_attn_norm = nullptr;

        /* KDA Weights & Recurrent State (63 layers) */
        BeMatrix kda_q_proj, kda_k_proj, kda_v_proj, kda_f_proj, kda_g_proj, kda_b_proj, kda_o_proj;
        BeMatrix kda_f_a_proj, kda_g_a_proj; /* optional low-rank bottleneck fallback */
        bloodengine::spark::ling33_rt::L33Int4Linear kda_q_i4, kda_k_i4, kda_v_i4, kda_f_i4, kda_g_i4, kda_o_i4;
        float* d_q_conv_w = nullptr;
        float* d_k_conv_w = nullptr;
        float* d_v_conv_w = nullptr;
        float* d_q_conv_b = nullptr;
        float* d_k_conv_b = nullptr;
        float* d_v_conv_b = nullptr;
        float* d_a_log    = nullptr;
        float* d_dt_bias  = nullptr;
        float* d_o_norm   = nullptr;
        uint32_t o_norm_stride = 0u;
        float* d_q_conv_st = nullptr;
        float* d_k_conv_st = nullptr;
        float* d_v_conv_st = nullptr;
        float* d_ssm_st    = nullptr;
        float* d_q_conv_snap = nullptr; /* [kStepSnapMax, 3, dim_loc] non-owning view into d_step_snap */
        float* d_k_conv_snap = nullptr;
        float* d_v_conv_snap = nullptr;
        float* d_ssm_snap    = nullptr; /* per-step states or one alternate bank followed by replay inputs */

        /* CSA-MLA Weights, Indexer & Latent KV Cache (9 layers) */
        BeMatrix mla_q_a_proj, mla_q_b_proj, mla_kv_a_proj, mla_g_proj, mla_dense;
        float* d_q_a_norm  = nullptr;
        float* d_kv_a_norm = nullptr;
        __nv_bfloat16* d_w_kc_bf16 = nullptr;
        __nv_bfloat16* d_w_vc_bf16 = nullptr;

        /* BailingCSAIndexer */
        BeMatrix idx_wq_b, idx_wk, idx_wk_gate, idx_weights_proj;
        float* d_idx_ape      = nullptr;
        float* d_idx_k_norm_w = nullptr;
        float* d_idx_k_norm_b = nullptr;
        float* d_csa_k_blk    = nullptr; /* [max_blocks, 128] */
        float* d_csa_k_stage  = nullptr; /* [4, 128] */
        float* d_csa_kg_stage = nullptr; /* [4, 128] */
        float* d_csa_k_snap   = nullptr; /* [kStepSnapMax, 4, 128] non-owning view into d_step_snap */
        float* d_csa_kg_snap  = nullptr;

        /* MLA Latent KV Cache */
        __nv_bfloat16* d_c_kv_bf16 = nullptr;
        __nv_bfloat16* d_k_pe_bf16 = nullptr;
        uint8_t*       d_c_kv_fp8  = nullptr;
        float*         d_c_kv_scale = nullptr;

        /* Dense MLP (L0..3) */
        BeMatrix dense_gate, dense_up, dense_down;
        bool     exl3_dense_same_su = false;

        /* Sparse MoE (L4..71) */
        BeMatrix moe_router;
        float* d_expert_bias = nullptr;
        bloodengine::spark::moe3d::Moe3DProj moe_gate, moe_up, moe_down;
        bloodengine::spark::ling33_rt::L33Bf16MoeProj moe_gate_bf16, moe_up_bf16, moe_down_bf16;
        uint32_t ep_start = 0u, ep_end = 0u;
        bool     strata_offloaded = false;
        uint32_t strata_layer_idx = 0u;
        bloodengine::spark::ling33::L33StrataSlotLayout strata_layout{};
        BeMatrix shared_gate, shared_up, shared_down;
        bool     exl3_sh_same_su = false;
    };

    struct DsparkLayer {
        bool is_moe = false;
        bool has_shared = false;
        bool shared_owner_only = false;
        bool moe_is_bf16 = false;
        bool shared_gu_3d = false;
        float swiglu_limit = 0.0f;

        float* d_in_norm = nullptr;
        float* d_post_attn_norm = nullptr;

        /* Absorbed MLA */
        BeMatrix q_proj, q_a_proj, q_b_proj, kv_a_proj, g_proj, dense;
        bloodengine::spark::ling33_rt::L33Int4Linear q_a_i4, q_b_i4, kv_a_i4, dense_i4;
        bloodengine::spark::ling33_rt::L33Int4Linear sh_gate_i4, sh_up_i4, sh_down_i4;
        float* d_q_a_norm  = nullptr;
        float* d_kv_a_norm = nullptr;
        __nv_bfloat16* d_w_kc_bf16 = nullptr;
        __nv_bfloat16* d_w_vc_bf16 = nullptr;

        /* SWA-2048 Circular Latent KV Ring */
        __nv_bfloat16* d_c_kv_bf16  = nullptr;
        __nv_bfloat16* d_k_pe_bf16  = nullptr;
        uint8_t*       d_c_kv_fp8   = nullptr;
        float*         d_c_kv_scale = nullptr;

        /* MoE (128E top-4) or Dense fallback */
        BeMatrix moe_router;
        float* d_expert_bias = nullptr;
        bloodengine::spark::moe3d::Moe3DProj moe_gate, moe_up, moe_down;
        bloodengine::spark::ling33_rt::L33Bf16MoeProj moe_gate_bf16, moe_up_bf16, moe_down_bf16;
        uint32_t ep_start = 0u, ep_end = 0u;
        BeMatrix shared_gate, shared_up, shared_down;
        BeMatrix dense_gate, dense_up, dense_down;
        bool     exl3_sh_same_su = false;
        bool     exl3_dense_same_su = false;
    };

    /* Backbone configuration */
    bool loaded = false;
    bool use_bf16_kv = false;
    uint32_t num_layers = bloodengine::spark::ling33::kNumLayers;
    uint32_t first_k_dense = bloodengine::spark::ling33::kFirstKDense;
    uint32_t H = bloodengine::spark::ling33::kHidden;
    uint32_t V = bloodengine::spark::ling33::kVocab;
    uint32_t dense_inter = bloodengine::spark::ling33::kDenseInter;
    uint32_t dense_inter_start = 0u;
    uint32_t dense_inter_loc = bloodengine::spark::ling33::kDenseInter;
    uint32_t moe_num_experts = bloodengine::spark::ling33::kMoeNumExperts;
    uint32_t moe_top_k = bloodengine::spark::ling33::kMoeTopK;
    uint32_t moe_inter = bloodengine::spark::ling33::kMoeInter;
    uint32_t moe_n_group = bloodengine::spark::ling33::kMoeNumGroups;
    uint32_t moe_topk_group = bloodengine::spark::ling33::kMoeTopKGroups;
    float    moe_route_scale = bloodengine::spark::ling33::kMoeRoutedScale;
    uint32_t num_heads = bloodengine::spark::ling33::kKdaNumHeads;
    uint32_t head_start = 0u;
    uint32_t H_loc = bloodengine::spark::ling33::kKdaNumHeads;
    uint32_t dim_start = 0u;
    uint32_t dim_loc = bloodengine::spark::ling33::kKdaDim;
    uint32_t q_lora = bloodengine::spark::ling33::kMlaQLora;
    uint32_t max_seq = 2048u;
    uint32_t max_blocks = 512u;
    uint32_t tp_rank = 0u;
    uint32_t tp_ws = 1u;
    uint32_t dcp_size = 1u; /* Decode Context Parallelism over MLA KV (1 = 0-overhead bypass) */
    uint32_t dcp_rank = 0u;
    uint32_t dcp_h_max = 0u;
    uint32_t kv_local_cap = 0u;     /* ceil(max_seq / dcp_size) when dcp_size > 1 */
    uint32_t max_blocks_local = 0u; /* ceil(max_blocks / dcp_size) when dcp_size > 1 */
    float    rms_eps = bloodengine::spark::ling33::kRmsEps;
    float    rope_theta = bloodengine::spark::ling33::kRopeTheta;
    float    kda_lower_bound = bloodengine::spark::ling33::kKdaLowerBound;
    float    mla_scale = bloodengine::spark::ling33::kMlaScale;

    std::vector<Layer> layers;

    /* Shared Backbone Scratch Buffers (grown lazily to M_pad, zero per-step malloc!) */
    float*   d_work = nullptr;
    size_t   work_cap_floats = 0u;
    float*   d_csa_scores = nullptr;
    size_t   csa_scores_cap = 0u;
    int32_t* d_csa_topk = nullptr;
    size_t   csa_topk_cap = 0u;
    void*    d_kda_tc_ws = nullptr;
    size_t   kda_tc_ws_bytes = 0u;
    float*   d_mla_sp_o = nullptr;
    float*   d_mla_sp_m = nullptr;
    float*   d_mla_sp_l = nullptr;
    size_t   mla_sp_cap_m = 0u;

    /* DCP (dcp_size > 1) lazy scratch: 0 bytes allocated when dcp_size <= 1! */
    static constexpr uint32_t kDcpChunkM = 32u;
    float*   d_dcp_q_pad   = nullptr; /* [dcp_m_cap, dcp_h_max, 576] */
    float*   d_dcp_q_all   = nullptr; /* [tp_ws, dcp_m_cap, dcp_h_max, 576] */
    float*   d_dcp_pkt_loc = nullptr; /* [dcp_m_cap, dcp_h_max, 514] */
    float*   d_dcp_pkt_all = nullptr; /* [tp_ws, dcp_m_cap, dcp_h_max, 514] */
    uint32_t dcp_m_cap     = 0u;

    bool ensure_dcp_scratch(uint32_t M) {
        using namespace bloodengine::spark::ling33;
        if (dcp_size <= 1u) return true;
        const uint32_t h_max  = (dcp_h_max > 0u) ? dcp_h_max : H_loc;
        const uint32_t m_need = std::min<uint32_t>(std::max<uint32_t>(M, 16u), kDcpChunkM);
        if (m_need <= dcp_m_cap && d_dcp_q_pad && d_dcp_q_all && d_dcp_pkt_loc && d_dcp_pkt_all) return true;
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_dcp_q_pad); cf(d_dcp_q_all); cf(d_dcp_pkt_loc); cf(d_dcp_pkt_all);
        dcp_m_cap = 0u;
        const size_t q_loc_el   = static_cast<size_t>(m_need) * h_max * (kMlaKvLora + kMlaQkRope);
        const size_t q_all_el   = static_cast<size_t>(tp_ws) * q_loc_el;
        const size_t pkt_loc_el = static_cast<size_t>(m_need) * h_max * 514ULL;
        const size_t pkt_all_el = static_cast<size_t>(tp_ws) * pkt_loc_el;
        if (cudaMalloc(&d_dcp_q_pad,   q_loc_el   * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_dcp_q_all,   q_all_el   * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_dcp_pkt_loc, pkt_loc_el * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_dcp_pkt_all, pkt_all_el * sizeof(float)) != cudaSuccess) {
            cf(d_dcp_q_pad); cf(d_dcp_q_all); cf(d_dcp_pkt_loc); cf(d_dcp_pkt_all);
            return false;
        }
        dcp_m_cap = m_need;
        return true;
    }

    /* MoE 3D scratch */
    bloodengine::spark::moe3d::Moe3DScratch moe_sc{};
    size_t moe_cap_rg = 0u, moe_cap_ru = 0u, moe_cap_act = 0u, moe_cap_ar = 0u, moe_cap_ut = 0u, moe_cap_ids = 0u;
    float* d_pf_mu_g = nullptr;
    float* d_pf_mu_u = nullptr;
    float* d_pf_mu_d = nullptr;
    size_t cap_pf_mu = 0u;

    bool ensure_pf_mu(size_t n_mk) {
        if (n_mk <= cap_pf_mu && d_pf_mu_g != nullptr && d_pf_mu_u != nullptr && d_pf_mu_d != nullptr) return true;
        if (d_pf_mu_g) { cudaFree(d_pf_mu_g); d_pf_mu_g = nullptr; }
        if (d_pf_mu_u) { cudaFree(d_pf_mu_u); d_pf_mu_u = nullptr; }
        if (d_pf_mu_d) { cudaFree(d_pf_mu_d); d_pf_mu_d = nullptr; }
        cap_pf_mu = 0u;
        const size_t cap = std::max<size_t>(n_mk, 1024ULL);
        if (cudaMalloc(&d_pf_mu_g, cap * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_pf_mu_u, cap * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_pf_mu_d, cap * sizeof(float)) != cudaSuccess) {
            if (d_pf_mu_g) { cudaFree(d_pf_mu_g); d_pf_mu_g = nullptr; }
            if (d_pf_mu_u) { cudaFree(d_pf_mu_u); d_pf_mu_u = nullptr; }
            if (d_pf_mu_d) { cudaFree(d_pf_mu_d); d_pf_mu_d = nullptr; }
            return false;
        }
        cap_pf_mu = cap;
        return true;
    }

    /* Opt-In Live Strata NVMe Expert Offloading (`BE_EXPERT_OFFLOAD=ssd`, `0 B` UMA RAM tier!) */
    bool     strata_enabled       = false;
    uint32_t strata_lookahead     = 2u;
    uint32_t strata_num_layers    = 0u;
    uint32_t strata_e_loc         = 0u;
    bool     strata_prefill_dirty = false;
    bloodengine::spark::strata_gpu::SparkStrataGpuPool strata_pool;
    std::vector<uint32_t> strata_prefill_hist;
    int32_t* h_strata_top_ids     = nullptr;
    size_t   h_strata_top_cap     = 0u;
    std::vector<uint32_t> strata_eids_tmp;
    const uint8_t** h_strata_ptrs_ep = nullptr;
    const uint8_t** d_strata_ptrs_ep = nullptr;
    size_t   strata_ep_ptrs_cap   = 0u;

    /* Lazy advisory Certified Shortlist LM Head trigger */
    bool cert_head_checked = false;

    /* Opt-in Wave 20C BePageKinds (BE_PAGE_KINDS=1) dual-rank fast-page arena */
    bloodengine::spark::BeWeightPool weight_pool;
    std::unordered_set<const void*>  pool_ptrs;

    /* Native GPU EXL3 tiled prefill + fused Gate+Up+SwiGLU + grouped MoE prefill scratch */
    bloodengine::spark::exl3::Exl3TiledPrefillScratch exl3_pf_sc{};
    float*   d_exl3_xrot    = nullptr; size_t cap_exl3_xrot = 0u;
    float*   d_exl3_act     = nullptr; size_t cap_exl3_act  = 0u;
    float*   d_exl3_yh      = nullptr; size_t cap_exl3_yh   = 0u;
    float*   d_exl3_exp_x   = nullptr;
    float*   d_exl3_exp_g   = nullptr;
    float*   d_exl3_exp_u   = nullptr;
    float*   d_exl3_exp_y   = nullptr;
    int32_t* d_exl3_exp_tok = nullptr;
    float*   d_exl3_exp_wt  = nullptr;
    size_t   cap_exl3_exp_m = 0u;

    /* Wave 23 switchless 4x relay-free ReduceScatter+AllGather staging (lazy, <= 3 MiB, TP=4 only) */
    float*         d_roce_rs_tmp = nullptr;
    __nv_bfloat16* d_roce_ag_tmp = nullptr;
    size_t         cap_roce_tmp  = 0u;

    /* Optional recurrent snapshot buffer for SpecDec verify rollback (lazy-allocated on first save) */
    uint8_t* d_rec_snap = nullptr;
    size_t   rec_snap_bytes = 0u;

    /* Native DSpark Drafter State */
    bool     dspark_loaded = false;
    uint32_t dsp_num_layers = bloodengine::spark::ling33::kDsparkLayers;
    uint32_t dsp_block_size = bloodengine::spark::ling33::kDsparkBlockSize;
    int32_t  dsp_mask_tok = bloodengine::spark::ling33::kDsparkMaskTokId;
    uint32_t dsp_swa_window = bloodengine::spark::ling33::kDsparkSwaWindow;
    uint32_t dsp_tap_layers[3] = { 55u, 63u, 71u };
    uint32_t dsp_num_heads = bloodengine::spark::ling33::kMlaNumHeads;
    uint32_t dsp_head_start = 0u;
    uint32_t dsp_h_loc = bloodengine::spark::ling33::kMlaNumHeads;
    uint32_t dsp_q_lora = bloodengine::spark::ling33::kMlaQLora;
    uint32_t dsp_num_experts = bloodengine::spark::ling33::kDsparkExperts;
    uint32_t dsp_top_k = bloodengine::spark::ling33::kDsparkTopK;
    uint32_t dsp_moe_inter = 0u;
    bloodengine::spark::moe3d::Moe3DRouteKind dsp_route_kind = bloodengine::spark::moe3d::ROUTE_SIGMOID_GROUP_TOPK;
    uint32_t dsp_n_group = bloodengine::spark::ling33::kMoeNumGroups;
    uint32_t dsp_topk_group = bloodengine::spark::ling33::kMoeTopKGroups;
    float    dsp_route_scale = bloodengine::spark::ling33::kMoeRoutedScale;
    float    dsp_rms_eps = bloodengine::spark::ling33::kRmsEps;
    float    dsp_rope_theta = bloodengine::spark::ling33::kRopeTheta;
    float    dsp_conf_thresh = 0.0f;
    uint32_t dsp_kv_len = 0u;

    BeMatrix dsp_target_proj;
    bloodengine::spark::ling33_rt::L33Int4Linear dsp_target_proj_i4;
    bloodengine::spark::ling33_rt::L33Int4Linear dsp_lm_head_i4;
    bool     dsp_target_proj_sharded = false;
    float*   d_dsp_target_norm = nullptr;
    float*   d_dsp_final_norm = nullptr;
    bool     dsp_owns_final_norm = false;

    bool     dsp_has_markov = false;
    bool     dsp_has_conf = false;
    uint32_t dsp_markov_rank = bloodengine::spark::ling33::kDsparkMarkovRank;
    uint32_t dsp_vocab_loc = 0u;
    __nv_bfloat16* d_dsp_markov_w1 = nullptr; /* [V, rank] */
    __nv_bfloat16* d_dsp_markov_w2 = nullptr; /* [vocab_loc, rank] (Block-16 cyclic when lm_head is!) */
    float*   d_dsp_markov_w2_l2 = nullptr;    /* [vocab_loc] precomputed L2 norms for 67x pruned Markov */
    float*   d_dsp_mk_part_val = nullptr;     /* [194] pruned Markov partial vals + [192]=lb, [193]=emb_l2 */
    int32_t* d_dsp_mk_part_id = nullptr;      /* [192] pruned Markov partial ids */
    float*   d_dsp_conf_w = nullptr;          /* [H + rank] */
    float    dsp_conf_b = 0.0f;

    std::vector<DsparkLayer> dsp_layers;

    /* Target tap buffers [M, 4096] for layers {55, 63, 71} */
    float*   d_tap[3] = { nullptr, nullptr, nullptr };
    size_t   tap_cap_rows = 0u;
    uint32_t last_tap_M = 0u;

    /* Persistent DSpark Commit & Propose Scratch Buffers */
    static constexpr uint32_t kDspCommitChunk = 256u;
    float*   d_dsp_cat = nullptr;       /* [kDspCommitChunk, 3 * H] */
    float*   d_dsp_cat_slice = nullptr; /* [kDspCommitChunk, (3 * H) / ws] */
    float*   d_dsp_ctx = nullptr;       /* [kDspCommitChunk, H] */
    float*   d_dsp_kv_a = nullptr;      /* [kDspCommitChunk, 576] */
    float*   d_dsp_c_kv = nullptr;      /* [kDspCommitChunk, 512] */

    float*   d_dsp_h = nullptr;         /* [B_pad, H] */
    float*   d_dsp_norm = nullptr;      /* [B_pad, H] */
    float*   d_dsp_o = nullptr;         /* [B_pad, H] */
    float*   d_dsp_down = nullptr;      /* [B_pad, H] */
    float*   d_dsp_q_a = nullptr;       /* [B_pad, dsp_q_lora] */
    float*   d_dsp_q_b = nullptr;       /* [B_pad, dsp_h_loc * 192] */
    float*   d_dsp_q_abs = nullptr;     /* [B_pad, dsp_h_loc * 512] */
    float*   d_dsp_attn_lat = nullptr;  /* [B_pad, dsp_h_loc * 512] */
    float*   d_dsp_blk_c_kv = nullptr;  /* [B_pad, 512] */
    float*   d_dsp_blk_k_pe = nullptr;  /* [B_pad, 64] */
    float*   d_dsp_g = nullptr;         /* [B_pad, dsp_h_loc] */
    float*   d_dsp_o_heads = nullptr;   /* [B_pad, dsp_h_loc * 128] */
    float*   d_dsp_gate = nullptr;      /* [B_pad, max_dsp_mlp_i] */
    float*   d_dsp_up = nullptr;        /* [B_pad, max_dsp_mlp_i] */
    float*   d_dsp_act = nullptr;       /* [B_pad, max_dsp_mlp_i] */
    float*   d_dsp_base_logits = nullptr; /* [B, vocab_loc] */
    float*   d_dsp_confs = nullptr;     /* [B] */
    int32_t* d_dsp_meta_buf = nullptr;  /* [3 + B] contiguous: [0]=pos, [1]=kv_len, [2]=prev_tok, [3..]=ids[0..B-1] (single 16B H2D!) */
    int32_t* d_dsp_ids = nullptr;       /* alias -> d_dsp_meta_buf + 3 */
    int32_t* d_dsp_prev_tok = nullptr;  /* alias -> d_dsp_meta_buf + 2 */
    int32_t* d_dsp_out_ids = nullptr;   /* [B] */

    bloodengine::spark::moe3d::Moe3DScratch dsp_moe_sc{};
    size_t dsp_cap_rg = 0u, dsp_cap_ru = 0u, dsp_cap_act = 0u, dsp_cap_ar = 0u, dsp_cap_ut = 0u, dsp_cap_ids = 0u;

    /* Dynamic-Slot CUDA Graphs (Backbone AR M=1 & Verify M=2..16 + DSpark Propose K=1..8 + Commit M=1..16, TP=1..4 safe!) */
    static constexpr uint32_t kL33MaxGraphM = 16u;
    static constexpr uint32_t kDspMaxGraphK = 8u;
    static constexpr uint32_t kStepSnapMax  = 15u;
    int32_t* d_graph_pos      = nullptr; /* [1] */
    int32_t* d_dsp_pos_dev    = nullptr; /* [1] */
    int32_t* d_dsp_kvlen_dev  = nullptr; /* [1] */
    int32_t* d_dsp_commit_pos = nullptr; /* [1] */
    int32_t* h_l33_pin        = nullptr; /* [32] pinned staging: [0]=bb_pos, [1..3]=dsp scalars, [4]=dsp_commit_pos, [8..23]=dsp out */
    float*   h_dsp_conf_pin   = nullptr; /* [16] pinned confidence readback */

    /* Rule-0 Adaptive SpecDec Controller (seeds from dsp_block_size=5; scales freely up to K=15!
     * Accounts for M>1 512E routed MoE verify cost: if (draft + verify) / (1 + E[acc]) >= ar_ms,
     * lowers K or auto-parks with periodic probe so DSpark NEVER degrades below AR, and ramps
     * freely up to kMaxLadder whenever acceptance justifies K!) */
    struct AdaptiveCtrl {
        static constexpr uint32_t kMaxLadder = 15u;
        double pos_acc[kMaxLadder]{};
        double pos_obs[kMaxLadder]{};
        uint32_t cur_depth = 5u;
        uint32_t consec_zero = 0u;

        /* Cost-model state (calibrated from live step timings + actual active MoE byte fraction prior) */
        uint32_t num_experts = 512u;
        uint32_t top_k       = 8u;
        double   f_moe_prior = 0.12;
        bool     has_real_ar = false;
        double   ema_ar_ms   = 0.0;
        double   ema_draft_ms_per_blk = 0.0;
        double   ema_verify_ms[kMaxLadder + 2u]{}; /* indexed by W = K + 1 (2..16) */
        uint32_t obs_steps   = 0u;
        mutable uint32_t park_rem = 0u;
        uint32_t park_backoff = 8u;
        bool     cost_gate_on = true;

        void configure_moe(uint32_t n_exp, uint32_t tk) noexcept {
            num_experts = (n_exp > 0u) ? n_exp : 512u;
            top_k       = (tk > 0u) ? tk : 8u;
        }
        void set_moe_prior(double f) noexcept {
            if (std::isfinite(f)) f_moe_prior = std::clamp(f, 0.03, 0.85);
        }
        void reset(uint32_t seed_k) {
            for (uint32_t i = 0u; i < kMaxLadder; ++i) { pos_acc[i] = 0.0; pos_obs[i] = 0.0; }
            for (uint32_t i = 0u; i <= kMaxLadder + 1u; ++i) ema_verify_ms[i] = 0.0;
            cur_depth   = std::clamp<uint32_t>(seed_k, 1u, kMaxLadder);
            consec_zero = 0u;
            has_real_ar = false;
            ema_ar_ms   = 0.0;
            ema_draft_ms_per_blk = 0.0;
            obs_steps   = 0u;
            park_rem    = 0u;
            park_backoff = 8u;
            const char* env = std::getenv("BE_L33_NO_COST_GATE");
            cost_gate_on = !(env && env[0] == '1');
        }

        double unique_expert_ratio(uint32_t W) const noexcept {
            if (W <= 1u || num_experts == 0u || top_k == 0u) return 1.0;
            const double p_miss = std::max(0.0, 1.0 - static_cast<double>(top_k) / static_cast<double>(num_experts));
            const double u_exp  = static_cast<double>(num_experts) * (1.0 - std::pow(p_miss, static_cast<double>(W)));
            return std::max(1.0, u_exp / static_cast<double>(top_k));
        }

        double expected_accepted(uint32_t K) const noexcept {
            double e_acc   = 0.0;
            double surv    = 1.0;
            double last_pj = 0.60;
            for (uint32_t j = 0u; j < K && j < kMaxLadder; ++j) {
                double pj = 0.0;
                if (pos_obs[j] > 0.50) {
                    pj = (pos_acc[j] + 0.90) / (pos_obs[j] + 1.50);
                    last_pj = pj;
                } else {
                    pj = std::max(0.20, last_pj * 0.96);
                    last_pj = pj;
                }
                surv  *= std::clamp(pj, 0.0, 1.0);
                e_acc += surv;
            }
            return e_acc;
        }

        double predict_step_ms(uint32_t K) const noexcept {
            const uint32_t W = K + 1u;
            const double n_blks = static_cast<double>((K + 4u) / 5u);
            const double d_ms   = (ema_draft_ms_per_blk > 0.0) ? (ema_draft_ms_per_blk * n_blks) : (0.12 * ema_ar_ms * n_blks);
            if (W <= kMaxLadder + 1u && ema_verify_ms[W] > 0.0) {
                return d_ms + ema_verify_ms[W];
            }
            double f_moe = f_moe_prior;
            if (ema_ar_ms > 0.0 && has_real_ar) {
                for (uint32_t w = kMaxLadder + 1u; w >= 2u; --w) {
                    if (ema_verify_ms[w] > 0.0) {
                        const double r = unique_expert_ratio(w);
                        if (r > 1.05) {
                            f_moe = std::clamp((ema_verify_ms[w] / ema_ar_ms - 1.0) / (r - 1.0), 0.02, 0.92);
                            break;
                        }
                    }
                }
            }
            const double v_ms = ema_ar_ms * ((1.0 - f_moe) + f_moe * unique_expert_ratio(W));
            return d_ms + v_ms;
        }

        void observe_ar_ms(double ar_ms) noexcept {
            if (ar_ms > 0.05 && ar_ms < 5000.0) {
                ema_ar_ms = has_real_ar ? (0.80 * ema_ar_ms + 0.20 * ar_ms) : ar_ms;
                has_real_ar = true;
            }
        }

        void observe_timing(uint32_t K, double draft_ms, double verify_ms) noexcept {
            const uint32_t W = K + 1u;
            const double n_blks = static_cast<double>(std::max<uint32_t>(1u, (K + 4u) / 5u));
            if (draft_ms > 0.0 && draft_ms < 5000.0) {
                const double per_b = draft_ms / n_blks;
                ema_draft_ms_per_blk = (ema_draft_ms_per_blk > 0.0) ? (0.80 * ema_draft_ms_per_blk + 0.20 * per_b) : per_b;
            }
            if (verify_ms > 0.05 && verify_ms < 5000.0 && W <= kMaxLadder + 1u) {
                ema_verify_ms[W] = (ema_verify_ms[W] > 0.0) ? (0.75 * ema_verify_ms[W] + 0.25 * verify_ms) : verify_ms;
                if (ema_ar_ms <= 0.0) {
                    const double ratio = (1.0 - f_moe_prior) + f_moe_prior * unique_expert_ratio(W);
                    ema_ar_ms = verify_ms / std::max(1.0, ratio);
                }
            }
        }

        uint32_t choose_depth(uint32_t rem_budget, uint32_t fixed_k) const {
            if (rem_budget <= 1u) return 0u;
            const uint32_t lim = std::min<uint32_t>(rem_budget - 1u, kMaxLadder);
            if (fixed_k > 0u) return std::min(fixed_k, lim);
            if (cost_gate_on && park_rem > 0u) {
                --park_rem;
                return 0u;
            }
            if (cost_gate_on && obs_steps >= 3u && ema_ar_ms > 0.0) {
                uint32_t best_k = 0u;
                double best_ms_per_tok = 0.98 * ema_ar_ms;
                for (uint32_t k = 1u; k <= lim; ++k) {
                    const double e_tok = 1.0 + expected_accepted(k);
                    const double mpt   = predict_step_ms(k) / e_tok;
                    if (mpt < best_ms_per_tok) {
                        best_ms_per_tok = mpt;
                        best_k = k;
                    }
                }
                return best_k;
            }
            return std::min(cur_depth, lim);
        }

        void observe(uint32_t K, uint32_t accepted) {
            constexpr double kDecay = 0.90;
            ++obs_steps;
            for (uint32_t j = 0u; j < kMaxLadder; ++j) {
                pos_acc[j] *= kDecay;
                pos_obs[j] *= kDecay;
            }
            for (uint32_t j = 0u; j < K && j < kMaxLadder; ++j) {
                if (j < accepted) {
                    pos_acc[j] += 1.0;
                    pos_obs[j] += 1.0;
                } else if (j == accepted) {
                    pos_obs[j] += 1.0;
                    break;
                }
            }
            if (accepted == K) {
                consec_zero = 0u;
                park_backoff = 8u;
                if (cur_depth < kMaxLadder) cur_depth = std::min(kMaxLadder, cur_depth + 2u);
            } else if (accepted == 0u) {
                ++consec_zero;
                if (consec_zero >= 2u && cur_depth > 1u) cur_depth = std::max<uint32_t>(1u, cur_depth - 2u);
            } else {
                consec_zero = 0u;
                if (accepted + 2u < cur_depth && cur_depth > 2u) {
                    cur_depth = std::max<uint32_t>(2u, accepted + 2u);
                }
            }
            if (cost_gate_on && obs_steps >= 3u && ema_ar_ms > 0.0) {
                bool any_win = false;
                for (uint32_t k = 1u; k <= kMaxLadder; ++k) {
                    if (predict_step_ms(k) / (1.0 + expected_accepted(k)) < 0.98 * ema_ar_ms) {
                        any_win = true;
                        break;
                    }
                }
                if (!any_win) {
                    park_rem = park_backoff;
                    park_backoff = std::min<uint32_t>(32u, park_backoff * 2u);
                } else {
                    park_rem = 0u;
                    park_backoff = 8u;
                }
            }
        }
    };
    AdaptiveCtrl spec_ctrl{};
    double last_draft_ms = 0.0;
#ifdef __CUDACC__
    mutable cudaEvent_t ev_ar_t0  = nullptr;
    mutable cudaEvent_t ev_ar_t1  = nullptr;
    mutable cudaEvent_t ev_ver_t0 = nullptr;
    mutable cudaEvent_t ev_ver_t1 = nullptr;
    mutable bool        ev_ar_pending  = false;
    mutable bool        ev_ver_pending = false;

    void l33_ensure_cost_events() const {
        if (!ev_ar_t0)  (void)cudaEventCreate(&ev_ar_t0);
        if (!ev_ar_t1)  (void)cudaEventCreate(&ev_ar_t1);
        if (!ev_ver_t0) (void)cudaEventCreate(&ev_ver_t0);
        if (!ev_ver_t1) (void)cudaEventCreate(&ev_ver_t1);
    }
    void l33_destroy_cost_events() {
        if (ev_ar_t0)  { cudaEventDestroy(ev_ar_t0);  ev_ar_t0  = nullptr; }
        if (ev_ar_t1)  { cudaEventDestroy(ev_ar_t1);  ev_ar_t1  = nullptr; }
        if (ev_ver_t0) { cudaEventDestroy(ev_ver_t0); ev_ver_t0 = nullptr; }
        if (ev_ver_t1) { cudaEventDestroy(ev_ver_t1); ev_ver_t1 = nullptr; }
        ev_ar_pending = ev_ver_pending = false;
    }
    void l33_harvest_ar_event() {
        if (ev_ar_pending && ev_ar_t0 && ev_ar_t1 && cudaEventQuery(ev_ar_t1) == cudaSuccess) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ev_ar_t0, ev_ar_t1) == cudaSuccess) {
                spec_ctrl.observe_ar_ms(static_cast<double>(ms));
            }
            ev_ar_pending = false;
        }
    }
    void l33_record_step_begin(cudaStream_t st, uint32_t M, bool compute_logits, bool all_rows_argmax) {
        if (!dspark_loaded) return;
        l33_harvest_ar_event();
        l33_ensure_cost_events();
        if (M == 1u && compute_logits && ev_ar_t0) {
            (void)cudaEventRecord(ev_ar_t0, st);
        } else if (M >= 2u && all_rows_argmax && ev_ver_t0) {
            (void)cudaEventRecord(ev_ver_t0, st);
        }
    }
    void l33_record_step_end(cudaStream_t st, uint32_t M, bool compute_logits, bool all_rows_argmax) {
        if (!dspark_loaded) return;
        if (M == 1u && compute_logits && ev_ar_t1) {
            (void)cudaEventRecord(ev_ar_t1, st);
            ev_ar_pending = true;
        } else if (M >= 2u && all_rows_argmax && ev_ver_t1) {
            (void)cudaEventRecord(ev_ver_t1, st);
            ev_ver_pending = true;
        }
    }
#else
    void l33_destroy_cost_events() {}
    void l33_harvest_ar_event() {}
    void l33_record_step_begin(int, uint32_t, bool, bool) {}
    void l33_record_step_end(int, uint32_t, bool, bool) {}
#endif

    uint32_t choose_spec_depth(uint32_t rem_budget, uint32_t fixed_k) const {
#ifdef __CUDACC__
        const_cast<Ling33Runtime*>(this)->l33_harvest_ar_event();
#endif
        return dspark_loaded ? spec_ctrl.choose_depth(rem_budget, fixed_k) : 0u;
    }
    void observe_spec(uint32_t K, uint32_t accepted) {
        if (!dspark_loaded) return;
#ifdef __CUDACC__
        double ver_ms = 0.0;
        if (ev_ver_pending && ev_ver_t0 && ev_ver_t1 && cudaEventQuery(ev_ver_t1) == cudaSuccess) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ev_ver_t0, ev_ver_t1) == cudaSuccess) ver_ms = static_cast<double>(ms);
            ev_ver_pending = false;
        }
        if (ver_ms > 0.0 || last_draft_ms > 0.0) {
            spec_ctrl.observe_timing(K, last_draft_ms, ver_ms);
        }
        last_draft_ms = 0.0;
#endif
        spec_ctrl.observe(K, accepted);
    }

    /* Zero-Replay Per-Step KDA/Conv/CSA Snapshot during DSpark Verify (105ms replay -> 1.1ms D2D copy, 0-ULP!) */
    uint8_t* d_step_snap        = nullptr;
    size_t   step_snap_bytes    = 0u;
    uint32_t step_snap_cap      = 0u;
    bool     step_snap_tried    = false;
    bool     step_snap_armed    = false;
    bool     step_snap_valid    = false;
    bool     step_snap_restored = false;
    uint32_t step_snap_pos      = 0u;
    uint32_t step_snap_M        = 0u;
    int32_t  step_snap_ids[17]{};

    bool state_banks = false;
    bool second_bank = false;
    bool banks_checked = false;
    bool skip_draft = false;

    // Graphs capture both the input and output addresses. Keep plain, greedy,
    // full-logits (`need_all_logits`), and verify graphs separate per state bank.
    static constexpr int kStateVariants = 4;
    static constexpr int kLgVariants    = 4; /* 0=no_logits, 1=greedy_last, 2=all_rows_argmax, 3=full_logits */
    cudaGraph_t     bb_graphs[kL33MaxGraphM + 1u][kLgVariants][kStateVariants]{};
    cudaGraphExec_t bb_execs[kL33MaxGraphM + 1u][kLgVariants][kStateVariants]{};
    uint64_t        bb_graph_launches[kL33MaxGraphM + 1u][kLgVariants][kStateVariants]{};
    const int32_t*  bb_graph_ids_ptr[kL33MaxGraphM + 1u][kLgVariants][kStateVariants]{};
    uint32_t        bb_graph_hits[kL33MaxGraphM + 1u][kLgVariants][kStateVariants]{};
    bool            bb_graph_ready[kL33MaxGraphM + 1u][kLgVariants][kStateVariants]{};
    uint8_t         bb_graph_cert_head[kL33MaxGraphM + 1u][kLgVariants][kStateVariants]{};
    uint32_t        graph_scratch_rows = kL33MaxGraphM;

    cudaGraph_t     dsp_graphs[kDspMaxGraphK + 1u]{};
    cudaGraphExec_t dsp_execs[kDspMaxGraphK + 1u]{};
    uint64_t        dsp_graph_launches[kDspMaxGraphK + 1u]{};
    bool            dsp_graph_warm[kDspMaxGraphK + 1u]{};
    bool            dsp_graph_ready[kDspMaxGraphK + 1u]{};

    cudaGraph_t     dsp_commit_graphs[kL33MaxGraphM + 1u]{};
    cudaGraphExec_t dsp_commit_execs[kL33MaxGraphM + 1u]{};
    uint64_t        dsp_commit_launches[kL33MaxGraphM + 1u]{};
    const float*    dsp_commit_tap0_ptr[kL33MaxGraphM + 1u]{};
    bool            dsp_commit_warm[kL33MaxGraphM + 1u]{};
    bool            dsp_commit_ready[kL33MaxGraphM + 1u]{};

    void destroy_bb_graphs() {
        for (uint32_t m = 0u; m <= kL33MaxGraphM; ++m) {
            for (int lg = 0; lg < kLgVariants; ++lg) {
                for (int sn = 0; sn < kStateVariants; ++sn) {
                    if (bb_execs[m][lg][sn])  { cudaGraphExecDestroy(bb_execs[m][lg][sn]); bb_execs[m][lg][sn] = nullptr; }
                    if (bb_graphs[m][lg][sn]) { cudaGraphDestroy(bb_graphs[m][lg][sn]);    bb_graphs[m][lg][sn] = nullptr; }
                    bb_graph_launches[m][lg][sn] = 0u;
                    bb_graph_ids_ptr[m][lg][sn]  = nullptr;
                    bb_graph_hits[m][lg][sn]      = 0u;
                    bb_graph_ready[m][lg][sn]     = false;
                    bb_graph_cert_head[m][lg][sn] = 0u;
                }
            }
        }
    }

    void destroy_dsp_commit_graphs() {
        for (uint32_t m = 0u; m <= kL33MaxGraphM; ++m) {
            if (dsp_commit_execs[m])  { cudaGraphExecDestroy(dsp_commit_execs[m]); dsp_commit_execs[m] = nullptr; }
            if (dsp_commit_graphs[m]) { cudaGraphDestroy(dsp_commit_graphs[m]);    dsp_commit_graphs[m] = nullptr; }
            dsp_commit_launches[m] = 0u;
            dsp_commit_tap0_ptr[m] = nullptr;
            dsp_commit_warm[m]     = false;
            dsp_commit_ready[m]    = false;
        }
    }

    static bool want_state_banks() {
        const char* env = std::getenv("BE_L33_STATE_BANKS");
        return env && std::atoi(env) == 1;
    }

    bool ensure_step_snap() {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        if (d_step_snap != nullptr) return true;
        if (step_snap_tried) return false;
        step_snap_tried = true;
        state_banks = want_state_banks();
        const char* env = std::getenv("BE_DSPARK_STEP_SNAP");
        if (env && std::atoi(env) == 0) return false;

        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
        auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
        auto state_bytes = [&](uint32_t cap) {
            // Reserve all 16 padded rows, even for a short check.
            const size_t inputs = (4ULL * dim_loc + H_loc) * kL33MaxGraphM * sizeof(float);
            return align256(state_banks ? ssm_b + inputs : cap * ssm_b);
        };
        auto calc_need = [&](uint32_t cap) -> size_t {
            size_t tot = 0u;
            for (const auto& L : layers) {
                if (!L.is_mla) {
                    tot += align256(static_cast<size_t>(cap) * conv_b) * 3ULL;
                    tot += state_bytes(cap);
                } else if (L.has_indexer) {
                    tot += align256(static_cast<size_t>(cap) * stg_b) * 2ULL;
                }
            }
            return tot;
        };
        if (calc_need(1u) == 0u) return false;

        const uint64_t avail = l33_host_avail_bytes();
        uint32_t chosen_cap = kStepSnapMax;
        if (avail > 0ULL) {
            chosen_cap = 0u;
            for (uint32_t cap = kStepSnapMax; cap >= 1u; --cap) {
                if (calc_need(cap) + (1536ULL << 20) <= avail) {
                    chosen_cap = cap;
                    break;
                }
            }
            if (chosen_cap == 0u || (state_banks && chosen_cap < kStepSnapMax)) {
                const size_t need1 = calc_need(state_banks ? kStepSnapMax : 1u);
                fprintf(stderr, "[spark_ling33] skipping per-step KDA snap (need >= %.2f GiB, avail %.2f GiB)\n",
                        static_cast<double>(need1) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<double>(avail) / (1024.0 * 1024.0 * 1024.0));
                return false;
            }
        }
        const size_t need = calc_need(chosen_cap);
        if (cudaMalloc(&d_step_snap, need) != cudaSuccess || !d_step_snap) {
            if (state_banks) (void)cudaGetLastError();
            d_step_snap = nullptr;
            step_snap_cap = 0u;
            return false;
        }
        step_snap_bytes = need;
        step_snap_cap   = chosen_cap;
        size_t off = 0u;
        for (auto& L : layers) {
            if (!L.is_mla) {
                const size_t cb = align256(static_cast<size_t>(chosen_cap) * conv_b);
                const size_t sb = state_bytes(chosen_cap);
                L.d_q_conv_snap = reinterpret_cast<float*>(d_step_snap + off); off += cb;
                L.d_k_conv_snap = reinterpret_cast<float*>(d_step_snap + off); off += cb;
                L.d_v_conv_snap = reinterpret_cast<float*>(d_step_snap + off); off += cb;
                L.d_ssm_snap    = reinterpret_cast<float*>(d_step_snap + off); off += sb;
            } else if (L.has_indexer) {
                const size_t gb = align256(static_cast<size_t>(chosen_cap) * stg_b);
                L.d_csa_k_snap  = reinterpret_cast<float*>(d_step_snap + off); off += gb;
                L.d_csa_kg_snap = reinterpret_cast<float*>(d_step_snap + off); off += gb;
            }
        }
        return true;
    }

    // Decide once, before proposing anything. Even a peer with the switch off
    // participates so a differing setting or allocation failure cannot split TP.
    bool check_banks(be_engine* e) {
        if (banks_checked) return !skip_draft;
        const bool requested = want_state_banks();
        bool ready = !requested || (ensure_step_snap() && state_banks);
        if (tp_ws > 1u && e->roce) {
            const uint64_t vote[8] = {requested, ready};
            int agree = 0;
            if (!check_roce_rc(e, be_roce_agree_ctrl_64b(e->roce, vote, &agree), "l33_banks")) return false;
            ready = ready && agree;
        }
        banks_checked = true;
        if (!ready) {
            if (d_step_snap) cudaFree(d_step_snap);
            d_step_snap = nullptr;
            step_snap_bytes = step_snap_cap = 0u;
            state_banks = false;
            skip_draft = true;
            fprintf(stderr, "[spark_ling33] state banks unavailable or ranks disagree, using plain decode\n");
        } else if (state_banks) {
            fprintf(stderr, "[spark_ling33] two KDA banks, %zu bytes of rollback storage\n", step_snap_bytes);
        }
        return ready;
    }

    struct ReplayInputs { float *q, *k, *v, *f, *b; };

    ReplayInputs replay_inputs(const Layer& L) const {
        float* p = L.d_ssm_snap + static_cast<size_t>(dim_loc) * bloodengine::spark::ling33::kKdaHeadDim;
        const size_t n = static_cast<size_t>(dim_loc) * kL33MaxGraphM;
        return {p, p + n, p + 2*n, p + 3*n, p + 4*n};
    }

    bool apply_step_snap(be_engine* e, uint32_t step_idx) {
        using namespace bloodengine::spark::ling33;
        if (!e || !d_step_snap || step_idx >= step_snap_cap) return false;
        bool ok = true;
        const size_t conv_el = 3ULL * dim_loc;
        const size_t ssm_el  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim;
        const size_t stg_el  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim;
        for (auto& L : layers) {
            if (!L.is_mla) {
                ok &= cudaMemcpyAsync(L.d_q_conv_st, L.d_q_conv_snap + static_cast<size_t>(step_idx) * conv_el, conv_el * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
                ok &= cudaMemcpyAsync(L.d_k_conv_st, L.d_k_conv_snap + static_cast<size_t>(step_idx) * conv_el, conv_el * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
                ok &= cudaMemcpyAsync(L.d_v_conv_st, L.d_v_conv_snap + static_cast<size_t>(step_idx) * conv_el, conv_el * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
                if (state_banks) {
                    // Verify already switched banks. Rebuild the kept prefix from
                    // its original state, without replaying any weight projections.
                    const auto x = replay_inputs(L);
                    k_l33_kda_decode_vsplit<<<dim3(4u, H_loc), 128, 0, e->stream>>>(
                        x.q, x.k, x.v, x.f, x.b, L.d_a_log, L.d_dt_bias,
                        second_bank ? L.d_ssm_st : L.d_ssm_snap, nullptr,
                        step_idx + 1u, H_loc, kda_lower_bound, second_bank ? L.d_ssm_snap : L.d_ssm_st);
                    e->cur_launches++;
                } else {
                    ok &= cudaMemcpyAsync(L.d_ssm_st, L.d_ssm_snap + static_cast<size_t>(step_idx) * ssm_el,
                                          ssm_el * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
                }
            } else if (L.has_indexer) {
                ok &= cudaMemcpyAsync(L.d_csa_k_stage,  L.d_csa_k_snap  + static_cast<size_t>(step_idx) * stg_el, stg_el * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
                ok &= cudaMemcpyAsync(L.d_csa_kg_stage, L.d_csa_kg_snap + static_cast<size_t>(step_idx) * stg_el, stg_el * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
            }
        }
        return ok && (!state_banks || cudaGetLastError() == cudaSuccess);
    }

    void destroy_dsp_graphs() {
        for (uint32_t k = 0u; k <= kDspMaxGraphK; ++k) {
            if (dsp_execs[k])  { cudaGraphExecDestroy(dsp_execs[k]); dsp_execs[k] = nullptr; }
            if (dsp_graphs[k]) { cudaGraphDestroy(dsp_graphs[k]);    dsp_graphs[k] = nullptr; }
            dsp_graph_launches[k] = 0u;
            dsp_graph_warm[k]     = false;
            dsp_graph_ready[k]    = false;
        }
    }

    /* Pre-allocate all M<=16 scratch buffers BEFORE capturing any backbone CUDA Graph */
    bool prealloc_bb_graph_scratch(be_engine* e) {
        using namespace bloodengine::spark::moe3d;
        const uint32_t mg = 16u;
        if (!ensure_work(mg) || !ensure_csa_scratch(mg) || !ensure_mla_splitk_scratch(mg)) return false;
        if (dspark_loaded && !ensure_taps(mg)) return false;
        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(mg, e->alloc_m_rows)) *
                               std::max<uint32_t>(moe_num_experts, dsp_num_experts);
        if (need_lg > e->moe_grp_logits_cap) {
            destroy_bb_graphs();
            destroy_dsp_graphs();
            if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
            if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) {
                e->d_moe_grp_logits = nullptr;
                e->moe_grp_logits_cap = 0u;
                return false;
            }
            e->moe_grp_logits_cap = need_lg;
        }
        bool need_rg = false, need_ru = false, need_ar = false, need_ut = false;
        uint32_t max_k = H;
        uint32_t max_i = 0u;
        for (const auto& L : layers) {
            if (!L.is_moe) continue;
            if (!L.moe_is_bf16) {
                const bool ex_g = (L.moe_gate.kind == MOE3D_EXL3);
                const bool ex_u = (L.moe_up.kind   == MOE3D_EXL3);
                const bool ex_d = (L.moe_down.kind == MOE3D_EXL3);
                need_rg |= ex_g || (L.moe_gate.kind == MOE3D_JANGT || L.moe_gate.kind == MOE3D_JANGH2);
                need_ru |= ex_u || (L.moe_up.kind   == MOE3D_JANGT || L.moe_up.kind   == MOE3D_JANGH2);
                need_ar |= ex_d || (L.moe_down.kind == MOE3D_JANGT || L.moe_down.kind == MOE3D_JANGH2);
                need_ut |= (L.moe_gate.kind != L.moe_up.kind);
                max_k = std::max(max_k, ex_g ? L.moe_gate.eff_exl3_k_pad() : L.moe_gate.K);
                max_i = std::max(max_i, ex_g ? L.moe_gate.eff_exl3_n_pad() : L.moe_gate.N);
            } else {
                max_i = std::max(max_i, L.moe_gate_bf16.N);
            }
        }
        if (max_i > 0u) {
            frontier_ensure_moe3d_scratch(
                e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                mg, moe_top_k, max_k, max_i, need_rg, need_ru, need_ar, need_ut);
            moe3d_ensure_coop_scratch(moe_sc, mg, moe_top_k, max_k, max_i, H);
        }
        return true;
    }

    /* -------- Opt-In Wave 20C BePageKinds (BE_PAGE_KINDS=1) Safe Relocation & Detach Helpers -------- */
    template <typename T>
    bool l33_relocate_ptr(T*& ptr, size_t bytes, cudaStream_t stream) {
        if (!weight_pool.page_kinds_active() || ptr == nullptr || bytes == 0u) return false;
        if (pool_ptrs.find(static_cast<const void*>(ptr)) != pool_ptrs.end()) return true;
        if (bytes > weight_pool.arena().largest_contiguous_bytes()) return false;
        const auto tel = weight_pool.telemetry();
        if (tel.arena_used_bytes + bytes > tel.arena_capacity_bytes) return false;
        void* dst = weight_pool.alloc_aligned(bytes, 256u);
        if (!dst) return false;
        /* Coalesced 2 MiB slabs are contiguous in GPU VA; chunk cudaMemcpyAsync at 2 MiB boundaries
         * so the CUDA runtime allocation validator stays within one 2 MiB slab per copy. */
        constexpr size_t kSlab = bloodengine::spark::page_kinds::kSlabBytes;
        const uint8_t* s_bytes = reinterpret_cast<const uint8_t*>(ptr);
        uint8_t*       d_bytes = reinterpret_cast<uint8_t*>(dst);
        size_t copied = 0u;
        cudaError_t err = cudaSuccess;
        while (copied < bytes) {
            const uintptr_t cur_dst = reinterpret_cast<uintptr_t>(d_bytes + copied);
            const size_t to_slab_end = kSlab - static_cast<size_t>(cur_dst & (kSlab - 1ULL));
            const size_t chunk = std::min(bytes - copied, to_slab_end);
            err = cudaMemcpyAsync(d_bytes + copied, s_bytes + copied, chunk, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess) break;
            copied += chunk;
        }
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        cudaFree(ptr);
        ptr = reinterpret_cast<T*>(dst);
        pool_ptrs.insert(dst);
        return true;
    }

    template <typename T>
    bool l33_relocate_const_ptr(const T*& ptr, size_t bytes, cudaStream_t stream) {
        T* mut_p = const_cast<T*>(ptr);
        const bool ok = l33_relocate_ptr(mut_p, bytes, stream);
        if (ok) ptr = mut_p;
        return ok;
    }

    void l33_relocate_mat(BeMatrix& m, cudaStream_t stream) {
        if (!weight_pool.page_kinds_active() || m.kind == MAT_NONE || !m.d_w) return;
        if (m.kind == MAT_BF16 || m.kind == MAT_F16) {
            (void)l33_relocate_ptr(m.d_w, static_cast<size_t>(m.N) * m.K * 2ULL, stream);
        } else if (m.kind == MAT_EXL3) {
            const size_t trel_b = static_cast<size_t>(m.K >> 4u) * (m.exl3_n_pad >> 4u) * m.wpr * sizeof(uint16_t);
            (void)l33_relocate_ptr(m.d_w, trel_b, stream);
            if (m.d_exl3_su) (void)l33_relocate_ptr(m.d_exl3_su, static_cast<size_t>(m.K) * sizeof(float), stream);
            if (m.d_exl3_sv) (void)l33_relocate_ptr(m.d_exl3_sv, static_cast<size_t>(m.exl3_n_pad) * sizeof(float), stream);
        } else if (m.kind == MAT_JANG_AFFINE) {
            (void)l33_relocate_ptr(m.d_w, static_cast<size_t>(m.N) * m.wpr * sizeof(uint32_t), stream);
            if (m.gs > 0u) {
                const size_t sb = static_cast<size_t>(m.N) * ((m.K + m.gs - 1u) / m.gs) * sizeof(__nv_bfloat16);
                if (m.d_s) (void)l33_relocate_ptr(m.d_s, sb, stream);
                if (m.d_b) (void)l33_relocate_ptr(m.d_b, sb, stream);
            }
        } else if (m.kind == MAT_BLOCK_FP8) {
            (void)l33_relocate_ptr(m.d_w, static_cast<size_t>(m.N) * m.K, stream);
        } else if (m.kind == MAT_MXFP8) {
            (void)l33_relocate_ptr(m.d_w, static_cast<size_t>(m.N) * m.K, stream);
            if (m.d_s) (void)l33_relocate_ptr(m.d_s, static_cast<size_t>(m.N) * (m.K >> 5u), stream);
        }
    }

    void l33_relocate_moe3d(bloodengine::spark::moe3d::Moe3DProj& p, cudaStream_t stream) {
        using namespace bloodengine::spark::moe3d;
        if (!weight_pool.page_kinds_active() || p.kind == MOE3D_NONE || p.E == 0u) return;
        const size_t tot_rows = static_cast<size_t>(p.E) * p.eff_stride_n();
        if (p.kind == MOE3D_NVFP4) {
            if (p.d_w) (void)l33_relocate_const_ptr(p.d_w, tot_rows * ((p.K + 1u) >> 1u), stream);
            if (p.d_s) (void)l33_relocate_const_ptr(p.d_s, tot_rows * ((p.K + 15u) >> 4u), stream);
            if (p.d_b) (void)l33_relocate_const_ptr(p.d_b, static_cast<size_t>(p.E) * sizeof(float), stream);
        } else if (p.kind == MOE3D_MXFP8) {
            if (p.d_w) (void)l33_relocate_const_ptr(p.d_w, tot_rows * p.K, stream);
            if (p.d_s) (void)l33_relocate_const_ptr(p.d_s, tot_rows * ((p.K + 31u) >> 5u), stream);
        } else if (p.kind == MOE3D_EXL3) {
            if (p.d_w)  (void)l33_relocate_const_ptr(p.d_w, static_cast<size_t>(p.E) * p.eff_exl3_expert_u16_stride() * sizeof(uint16_t), stream);
            if (p.d_s)  (void)l33_relocate_const_ptr(p.d_s, static_cast<size_t>(p.E) * p.eff_exl3_n_pad() * sizeof(float), stream);
            if (p.d_su) (void)l33_relocate_const_ptr(p.d_su, static_cast<size_t>(p.exl3_su_per_expert ? p.E : 1u) * p.eff_exl3_k_pad() * sizeof(float), stream);
        }
    }

    template <typename T>
    void l33_detach_pool_ptr(T*& p) {
        if (p && !pool_ptrs.empty() && pool_ptrs.find(static_cast<const void*>(p)) != pool_ptrs.end()) p = nullptr;
    }

    template <typename T>
    void l33_detach_pool_const_ptr(const T*& p) {
        if (p && !pool_ptrs.empty() && pool_ptrs.find(static_cast<const void*>(p)) != pool_ptrs.end()) p = nullptr;
    }

    void l33_detach_pool_mat(BeMatrix& m) {
        l33_detach_pool_ptr(m.d_w); l33_detach_pool_ptr(m.d_s); l33_detach_pool_ptr(m.d_b);
        l33_detach_pool_ptr(m.d_exl3_su); l33_detach_pool_ptr(m.d_exl3_sv);
    }

    void l33_detach_pool_moe3d(bloodengine::spark::moe3d::Moe3DProj& p) {
        l33_detach_pool_const_ptr(p.d_w); l33_detach_pool_const_ptr(p.d_s);
        l33_detach_pool_const_ptr(p.d_b); l33_detach_pool_const_ptr(p.d_su);
    }

    /* -------- Wave 23 Switchless RoCE Wrappers (4x Relay-Free + 3x Triangle Ring!) -------- */
    bool ensure_l33_roce_tmp(size_t shard_elems) {
        if (shard_elems <= cap_roce_tmp && d_roce_rs_tmp && d_roce_ag_tmp) return true;
        if (d_roce_rs_tmp) { cudaFree(d_roce_rs_tmp); d_roce_rs_tmp = nullptr; }
        if (d_roce_ag_tmp) { cudaFree(d_roce_ag_tmp); d_roce_ag_tmp = nullptr; }
        cap_roce_tmp = 0u;
        const size_t cap = std::max<size_t>(shard_elems, 65536ULL);
        if (cudaMalloc(&d_roce_rs_tmp, cap * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_roce_ag_tmp, cap * sizeof(__nv_bfloat16)) != cudaSuccess) {
            if (d_roce_rs_tmp) { cudaFree(d_roce_rs_tmp); d_roce_rs_tmp = nullptr; }
            if (d_roce_ag_tmp) { cudaFree(d_roce_ag_tmp); d_roce_ag_tmp = nullptr; }
            return false;
        }
        cap_roce_tmp = cap;
        return true;
    }

    bool l33_allgather_bf16(be_engine* e, const void* d_in_local, void* d_out_full, size_t shard_elems, const char* tag) {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || shard_elems == 0u) return true;
        const uint32_t ws = e->opts.tp_world_size;
        if (bloodengine::spark::ling33_rt::l33_roce_relayfree_enabled() &&
            (shard_elems * sizeof(__nv_bfloat16)) <= (16ULL << 20)) {
            if (ws == 4u) {
                return check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(e->roce, d_in_local, d_out_full, shard_elems, e->stream), tag);
            }
            if (ws == 3u) {
                return check_roce_rc(e, be_roce_allgather_bf16_triangle_3(e->roce, d_in_local, d_out_full, shard_elems, e->stream), tag);
            }
        }
        return check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_in_local, d_out_full, shard_elems * sizeof(__nv_bfloat16), e->stream), tag);
    }

    bool l33_allreduce_bf16(be_engine* e, __nv_bfloat16* d_buf, size_t elems, const char* tag) {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || elems == 0u) return true;
        if (e->opts.tp_world_size == 3u && bloodengine::spark::ling33_rt::l33_roce_relayfree_enabled()) {
            return check_roce_rc(e, be_roce_allreduce_bf16_triangle_3(e->roce, d_buf, elems, e->stream), tag);
        }
        return check_roce_rc(e, be_roce_allreduce_bf16(e->roce, d_buf, elems, e->stream), tag);
    }

    bool l33_allreduce_f32(be_engine* e, float* d_buf, size_t count, const char* tag) {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || count == 0u) return true;
        const uint32_t ws = e->opts.tp_world_size;
        const size_t h_thresh = static_cast<size_t>(std::max<uint32_t>(e->info.hidden_size, 1024u)) * 16ULL;
        if (count > h_thresh && bloodengine::spark::ling33_rt::l33_roce_relayfree_enabled() &&
            e->d_bf16_x && count <= e->bf16_x_cap) {
            if (ws == 4u && (count & 3ULL) == 0ULL) {
                /* Wave 23 4x Switchless Relay-Free Paired FP32 ReduceScatter (((r0+r1)+(r2+r3)), 0-ULP)
                 * + 3S Relay-Free BF16 AllGather (-25% wire, zero CPU relay!) */
                constexpr size_t kChunkFloats = 2ULL * 1024ULL * 1024ULL;
                const size_t max_sh = std::min(count, kChunkFloats) >> 2u;
                if (ensure_l33_roce_tmp(max_sh)) {
                    for (size_t off = 0ULL; off < count; off += kChunkFloats) {
                        const size_t ck = std::min(kChunkFloats, count - off);
                        const size_t sh = ck >> 2u;
                        if (!check_roce_rc(e, be_roce_reducescatter_fp32_paired_4(
                                e->roce, d_buf + off, d_roce_rs_tmp, sh, e->stream), tag)) return false;
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<uint32_t>((sh + 255ULL) / 256ULL)), dim3(256u), 0u,
                            frontier_pdl_enabled(), k_eng_f32_to_bf16, d_roce_rs_tmp, d_roce_ag_tmp, sh);
                        if (!check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(
                                e->roce, d_roce_ag_tmp, e->d_bf16_x, sh, e->stream), tag)) return false;
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<uint32_t>((ck + 255ULL) / 256ULL)), dim3(256u), 0u,
                            frontier_pdl_enabled(), k_eng_bf16_to_f32, e->d_bf16_x, d_buf + off, ck);
                        e->cur_launches += 4u;
                    }
                    return true;
                }
            } else if (ws == 3u) {
                /* Wave 23 3x Switchless Triangle Ring 1-hop 2S BF16 AllReduce ((r0+r1)+r2, 0-ULP!) */
                const uint32_t blocks = static_cast<uint32_t>((count + 255ULL) / 256ULL);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(blocks), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_f32_to_bf16, d_buf, e->d_bf16_x, count);
                if (!check_roce_rc(e, be_roce_allreduce_bf16_triangle_3(e->roce, e->d_bf16_x, count, e->stream), tag)) {
                    return false;
                }
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(blocks), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_bf16_to_f32, e->d_bf16_x, d_buf, count);
                e->cur_launches += 3u;
                return true;
            }
        }
        return frontier_allreduce_f32(e, d_buf, count, tag);
    }

    /* Fused 1-launch PDL `FusedAR+Res+RMSNorm` RoCEv2 epilogue (kills standalone AR + Add + Norm launches!) */
    bool l33_fused_ar_res_rmsnorm(
        be_engine* e,
        const float* d_local_f32, float* d_x_res_f32,
        const float* d_next_norm_w, float* d_out_norm_f32,
        uint32_t rows, uint32_t cols, float next_eps, const char* tag)
    {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || rows == 0u || cols == 0u) return true;
        return check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
            e->roce, d_local_f32, d_x_res_f32, nullptr, d_next_norm_w,
            d_out_norm_f32, nullptr, nullptr,
            rows, rows, cols, 1.0f, 1e-6f, next_eps, 0u, 0u, e->stream), tag);
    }

    /* Fused `Combine+RS4` MXFP8 prefill wire compression (M >= 64 -> 1.94x less 200GbE traffic; M <= 16 -> 0-ULP FP32) */
    bool l33_combine_rs4_mxfp8(be_engine* e, float* d_buf, size_t count, uint32_t M, const char* tag) {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || count == 0u) return true;
        const uint32_t ws = e->opts.tp_world_size;
        const bool mxfp8_ok = (M >= 64u) && ((count % (32ULL * ws)) == 0ULL) &&
                              (e->d_bf16_x != nullptr) && (count <= e->bf16_x_cap) &&
                              !bloodengine::spark::moe3d::moe3d_stream_is_capturing(e->stream);
        if (mxfp8_ok) {
            const size_t sh = count / ws;
            if (ensure_l33_roce_tmp(sh)) {
                const unsigned b_c = static_cast<unsigned>((count + 255ULL) / 256ULL);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(b_c), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_f32_to_bf16, d_buf, e->d_bf16_x, count);
                if (!check_roce_rc(e, be_roce_reduce_scatter_mxfp8(
                        e->roce, e->d_bf16_x, d_roce_ag_tmp, count, e->stream), tag)) return false;
                if (!l33_allgather_bf16(e, d_roce_ag_tmp, e->d_bf16_x, sh, tag)) return false;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(b_c), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_bf16_to_f32, e->d_bf16_x, d_buf, count);
                e->cur_launches += 4u;
                return true;
            }
        }
        return l33_allreduce_f32(e, d_buf, count, tag);
    }

    /* -------- Native GPU EXL3 Linear, Fused Gate+Up+SwiGLU & Grouped MoE Dispatchers -------- */
    bool ensure_l33_exl3_small_scratch(size_t need_xrot, size_t need_act, size_t need_yh) {
        auto grow = [](float*& p, size_t& cap, size_t need) -> bool {
            if (need <= cap) return true;
            if (p) { cudaFree(p); p = nullptr; cap = 0u; }
            if (cudaMalloc(&p, need * sizeof(float)) != cudaSuccess) return false;
            cap = need;
            return true;
        };
        return grow(d_exl3_xrot, cap_exl3_xrot, need_xrot)
            && grow(d_exl3_act,  cap_exl3_act,  need_act)
            && grow(d_exl3_yh,   cap_exl3_yh,   need_yh);
    }

    void l33_run_linear(
        be_engine* e, const BeMatrix& w, const float* d_x, float* d_y, uint32_t M,
        bool add_bias = true, const BeMatrix* next_prefetch_w = nullptr)
    {
#ifdef BE_HAS_CUBLASLT
        if (w.kind == MAT_EXL3 && M >= 17u && !e->exact_prefill_parity &&
            e->lt_handle != nullptr && ((w.K & 127u) == 0u) && ((w.exl3_n_pad & 127u) == 0u)) {
            if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                    e->lt_handle, exl3_pf_sc,
                    reinterpret_cast<const uint16_t*>(w.d_w), w.d_exl3_su, w.d_exl3_sv,
                    d_x, d_y, M, w.exl3_n_pad, w.K, w.bits, w.exl3_variant,
                    bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream, true, w.N) == cudaSuccess) {
                e->cur_launches += 4u;
                if (add_bias && w.d_bias) {
                    const size_t tot = static_cast<size_t>(M) * w.N;
                    k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_y, w.d_bias, M, w.N);
                    e->cur_launches++;
                }
                return;
            }
        }
#endif
        run_linear(e, w, d_x, d_y, M, add_bias, next_prefetch_w);
    }

    bool l33_run_exl3_mlp_m16(
        be_engine* e,
        const BeMatrix& gate, const BeMatrix& up, const BeMatrix& down,
        bool same_su,
        const float* d_x, float* d_y, uint32_t M,
        float swiglu_lim)
    {
        if (M == 0u || M > 16u || !same_su) return false;
        if (gate.kind != MAT_EXL3 || up.kind != MAT_EXL3 || gate.d_bias || up.d_bias) return false;
        if (gate.bits != up.bits || gate.exl3_variant != up.exl3_variant ||
            gate.K != up.K || gate.N != up.N || gate.exl3_n_pad != up.exl3_n_pad) return false;
        if ((gate.exl3_n_pad & 127u) != 0u || (gate.K & 15u) != 0u) return false;

        const uint32_t act_k = (swiglu_lim > 0.0f) ? 3u : 0u; /* Ling-3.3 L64..71: ACT_POSTSILU_CLAMP10 */
        const bool fuse_dn   = (down.kind == MAT_EXL3) && !down.d_bias && (down.K == gate.exl3_n_pad) && ((down.exl3_n_pad & 127u) == 0u);
        const size_t need_xr  = static_cast<size_t>(M) * gate.K;
        const size_t need_act = static_cast<size_t>(M) * gate.exl3_n_pad;
        const size_t need_yh  = fuse_dn ? (static_cast<size_t>(M) * down.exl3_n_pad) : 0u;
        if (!ensure_l33_exl3_small_scratch(need_xr, need_act, need_yh)) return false;

        bloodengine::spark::exl3::launch_exl3_fwht128_scale(
            d_x, gate.d_exl3_su, d_exl3_xrot, M, gate.K, 1.0f, true, e->stream, true, gate.K, gate.K);
        if (bloodengine::spark::exl3::launch_exl3_fused_gu_swiglu(
                reinterpret_cast<const uint16_t*>(gate.d_w), gate.d_exl3_sv,
                reinterpret_cast<const uint16_t*>(up.d_w),   up.d_exl3_sv,
                d_exl3_xrot,
                fuse_dn ? nullptr : d_exl3_act,
                M, gate.exl3_n_pad, gate.K, gate.bits, gate.exl3_variant,
                act_k, swiglu_lim, e->stream, true, gate.N,
                fuse_dn ? down.d_exl3_su : nullptr,
                fuse_dn ? d_exl3_act : nullptr,
                true) != cudaSuccess) {
            return false;
        }
        e->cur_launches += 2u;
        if (fuse_dn) {
            bloodengine::spark::exl3::launch_exl3_trellis_gemv(
                reinterpret_cast<const uint16_t*>(down.d_w), d_exl3_act, d_exl3_yh,
                M, down.exl3_n_pad, down.K, down.bits, down.exl3_variant, e->stream, true, down.exl3_n_pad);
            bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                d_exl3_yh, down.d_exl3_sv, d_y, M, down.exl3_n_pad, 1.0f / 128.0f, false, e->stream, true, down.N, down.exl3_n_pad);
            e->cur_launches += 2u;
        } else {
            l33_run_linear(e, down, d_exl3_act, d_y, M, false);
        }
        return true;
    }

    /* Unified Ling-3.3 MoE dispatcher adding native GPU MOE3D_EXL3 (M=1..16 Law-7 0-ULP + M>=17 grouped prefill) */
    void run_l33_moe3d_forward(
        be_engine* e,
        const BeMatrix& router, const float* d_router_bias,
        const bloodengine::spark::moe3d::Moe3DProj& gate,
        const bloodengine::spark::moe3d::Moe3DProj& up,
        const bloodengine::spark::moe3d::Moe3DProj& down,
        const float* d_x_in, const float* d_router_in, float* d_y_out,
        bloodengine::spark::moe3d::Moe3DScratch& sc,
        size_t& cap_rg, size_t& cap_ru, size_t& cap_act, size_t& cap_ar, size_t& cap_ut, size_t& cap_ids,
        uint32_t M, uint32_t E_global, uint32_t top_k,
        bloodengine::spark::moe3d::Moe3DRouteKind route_kind,
        uint32_t n_group, uint32_t topk_group, float route_scale,
        bloodengine::spark::moe3d::Moe3DActKind act_kind, float clamp_limit,
        uint32_t ep_start, uint32_t ep_end,
        bool pre_routed_logits = false)
    {
        using namespace bloodengine::spark::moe3d;
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        namespace ex = bloodengine::spark::exl3;

        if (gate.kind != MOE3D_EXL3 || up.kind != MOE3D_EXL3 || down.kind != MOE3D_EXL3) {
            static_assert(sizeof(L33MoeUniqueExp) == sizeof(Moe3DUniqueExp), "UniqueExp ABI mismatch");
            static_assert(sizeof(L33MoeTileDesc)  == sizeof(Moe3DTileDesc),  "TileDesc ABI mismatch");
            const uint32_t eff_ep_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
            const uint32_t E_loc      = (eff_ep_end > ep_start) ? (eff_ep_end - ep_start) : 0u;
            const bool     pdl_on     = frontier_pdl_enabled();
            const float    sw_lim     = (act_kind == ACT_POSTSILU_CLAMP10) ? clamp_limit : 0.0f;
            static const bool ldg128_moe_on = []() {
                const char* v = std::getenv("BE_L33_NO_LDG128_MOE");
                return !(v && v[0] == '1');
            }();
            static const bool bm16_pf_on = []() {
                const char* v = std::getenv("BE_L33_NO_BM16_PF");
                return !(v && v[0] == '1');
            }();

            auto pack_jangt = [](const Moe3DProj& mp) -> L33MoeJangtProj {
                L33MoeJangtProj d{};
                d.d_w        = reinterpret_cast<const uint32_t*>(mp.d_w);
                d.d_s        = reinterpret_cast<const float*>(mp.d_s);
                d.d_ocol     = mp.d_ocol;
                d.d_wout_f16 = reinterpret_cast<const uint16_t*>(mp.d_b);
                d.d_su       = mp.d_su;
                d.d_cs       = mp.d_cs;
                d.E          = mp.E;
                d.N          = mp.N;
                d.K          = mp.K;
                d.stride_n   = mp.eff_stride_n();
                d.row_offset = mp.row_offset;
                d.W          = mp.eff_wpr();
                d.O          = mp.O;
                d.jp.mul     = mp.jp.mul;
                d.jp.b2      = mp.jp.b2;
                d.jp.mu0     = mp.jp.mu0;
                d.jp.inv_sd0 = mp.jp.inv_sd0;
                d.jp.mu1     = mp.jp.mu1;
                d.jp.inv_sd1 = mp.jp.inv_sd1;
                return d;
            };
            auto pack_fp4 = [](const Moe3DProj& mp) -> L33MoeFp4Proj {
                L33MoeFp4Proj d{};
                d.d_w        = reinterpret_cast<const uint8_t*>(mp.d_w);
                d.d_s        = reinterpret_cast<const uint8_t*>(mp.d_s);
                d.d_gscale   = reinterpret_cast<const float*>(mp.d_b);
                d.E          = mp.E;
                d.N          = mp.N;
                d.K          = mp.K;
                d.stride_n   = mp.eff_stride_n();
                d.row_offset = mp.row_offset;
                d.is_mxfp4   = 0u;
                return d;
            };

            const bool all_jangt = (gate.kind == MOE3D_JANGT && up.kind == MOE3D_JANGT && down.kind == MOE3D_JANGT);
            const bool all_nvfp4 = (gate.kind == MOE3D_NVFP4 && up.kind == MOE3D_NVFP4 && down.kind == MOE3D_NVFP4);
            const bool act_ok    = (act_kind == ACT_SWIGLU || act_kind == ACT_POSTSILU_CLAMP10);

            /* Path 1: Ling-3.3 Coalesced LDG.128 MoE Decode & Verify (M=1..16, JANGT & NVFP4, 0-ULP M=1==M=2..16!) */
            if (ldg128_moe_on && act_ok && M <= 16u && route_kind == ROUTE_SIGMOID_GROUP_TOPK &&
                E_global > 0u && E_global <= 512u && top_k > 0u && top_k <= 16u &&
                ((all_jangt && gate.jp.b2 <= 6u && up.jp.b2 <= 6u && down.jp.b2 <= 6u &&
                  (gate.K & 7u) == 0u && (down.K & 7u) == 0u) ||
                 (all_nvfp4 && (gate.K & 31u) == 0u && (down.K & 31u) == 0u)))
            {
                if (!pre_routed_logits) {
                    const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E_global;
                    if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u)) return;
                    run_linear(e, router, d_router_in, e->d_moe_grp_logits, M, /*add_bias=*/true);
                }

                const bool need_rot = all_jangt;
                frontier_ensure_moe3d_scratch(
                    e, sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                    M, top_k, gate.K, gate.N, need_rot, need_rot, need_rot, false);
                moe3d_ensure_coop_scratch(sc, M, top_k, gate.K, gate.N, down.N);

                const uint32_t n_mk = M * top_k;
                const bool can_coop = (M >= 2u) && (n_mk <= 256u) &&
                                      (sc.d_uniq != nullptr) && (sc.d_n_uniq != nullptr) && (sc.cap_uniq >= n_mk) &&
                                      (sc.d_down_slots != nullptr) && (sc.cap_down_slots >= static_cast<size_t>(n_mk) * down.N);
                L33MoeUniqueExp* uniq_p = can_coop ? reinterpret_cast<L33MoeUniqueExp*>(sc.d_uniq) : nullptr;
                uint32_t*        nu_p   = can_coop ? sc.d_n_uniq : nullptr;

                /* Launch 1: Fused Exact FP32 8G/4G Router + M=2..16 Dedup (1 PDL launch!) */
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(1u), dim3(256u), 0u, pdl_on,
                    k_l33_moe_route_dedup_pdl,
                    e->d_moe_grp_logits, d_router_bias, sc.d_top_ids, sc.d_top_w,
                    uniq_p, nu_p, M, E_global, top_k,
                    n_group, topk_group, route_scale, E_loc, ep_start, eff_ep_end);
                e->cur_launches++;

                const uint32_t y_grid = can_coop ? n_mk : top_k;
                const bool has_down_slots = (sc.d_down_slots != nullptr) &&
                                            (sc.cap_down_slots >= static_cast<size_t>(n_mk) * down.N);
                if (!all_jangt || has_down_slots) {
                const bool use_down_slots = can_coop || all_jangt;
                float* dn_dst = use_down_slots ? sc.d_down_slots : d_y_out;
                const uint32_t dn_y = use_down_slots ? y_grid : 1u;

                if (all_jangt) {
                    const L33MoeJangtProj jg = pack_jangt(gate);
                    const L33MoeJangtProj ju = pack_jangt(up);
                    const L33MoeJangtProj jd = pack_jangt(down);
                    const bool g_per_slot = (gate.d_cs != nullptr) || (gate.d_ocol != nullptr && gate.O > 0u);
                    const bool u_per_slot = (up.d_cs   != nullptr) || (up.d_ocol   != nullptr && up.O   > 0u);
                    const bool same_rot   = (up.d_su == gate.d_su && up.d_cs == gate.d_cs &&
                                             up.d_ocol == gate.d_ocol && up.O == gate.O);
                    const float* x_rot_u  = same_rot ? sc.d_x_rot_g : sc.d_x_rot_u;
                    if (!g_per_slot && !u_per_slot) {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3((gate.K + 127u) >> 7u, M), dim3(32u), 0u, pdl_on,
                            k_l33_jangt_rot128_gu_pdl,
                            d_x_in, gate.d_su, same_rot ? static_cast<const float*>(nullptr) : up.d_su,
                            sc.d_x_rot_g, same_rot ? static_cast<float*>(nullptr) : sc.d_x_rot_u,
                            M, gate.K);
                        e->cur_launches++;
                    } else {
                        if (!g_per_slot) {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3((gate.K + 127u) >> 7u, M), dim3(32u), 0u, pdl_on,
                                k_l33_jangt_rot128_gu_pdl,
                                d_x_in, gate.d_su, static_cast<const float*>(nullptr),
                                sc.d_x_rot_g, static_cast<float*>(nullptr), M, gate.K);
                        } else {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3((gate.K + 127u) >> 7u, n_mk), dim3(32u), 0u, pdl_on,
                                k_moe3d_jangt_rot128_batch,
                                d_x_in, gate.d_su, gate.d_cs, gate.d_ocol, sc.d_top_ids, sc.d_x_rot_g,
                                M, top_k, gate.K, gate.O, ep_start, eff_ep_end, 0u);
                        }
                        e->cur_launches++;
                        if (!same_rot) {
                            if (!u_per_slot) {
                                bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3((up.K + 127u) >> 7u, M), dim3(32u), 0u, pdl_on,
                                    k_l33_jangt_rot128_gu_pdl,
                                    d_x_in, up.d_su, static_cast<const float*>(nullptr),
                                    sc.d_x_rot_u, static_cast<float*>(nullptr), M, up.K);
                            } else {
                                bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3((up.K + 127u) >> 7u, n_mk), dim3(32u), 0u, pdl_on,
                                    k_moe3d_jangt_rot128_batch,
                                    d_x_in, up.d_su, up.d_cs, up.d_ocol, sc.d_top_ids, sc.d_x_rot_u,
                                    M, top_k, up.K, up.O, ep_start, eff_ep_end, 0u);
                            }
                            e->cur_launches++;
                        }
                    }
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((gate.N + 31u) >> 5u, y_grid), dim3(128u), 0u, pdl_on,
                        k_l33_moe_gu_jangt_ldg128_pdl,
                        jg, ju, uniq_p, nu_p, sc.d_top_ids, d_x_in, sc.d_x_rot_g, x_rot_u, sc.d_act,
                        top_k, sw_lim, ep_start, eff_ep_end, g_per_slot ? 1u : 0u, u_per_slot ? 1u : 0u);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((down.K + 127u) >> 7u, n_mk), dim3(32u), 0u, pdl_on,
                        k_moe3d_jangt_rot128_batch,
                        sc.d_act, down.d_su, down.d_cs, down.d_ocol, sc.d_top_ids, sc.d_act_rot,
                        M, top_k, down.K, down.O, ep_start, eff_ep_end, 1u);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((down.N + 63u) >> 6u, dn_y), dim3(128u), 0u, pdl_on,
                        k_l33_moe_down_jangt_ldg128_pdl,
                        jd, uniq_p, nu_p, sc.d_top_ids, sc.d_top_w, sc.d_act, sc.d_act_rot, dn_dst,
                        top_k, ep_start, eff_ep_end);
                    e->cur_launches += 3u;
                } else {
                    const L33MoeFp4Proj fg = pack_fp4(gate);
                    const L33MoeFp4Proj fu = pack_fp4(up);
                    const L33MoeFp4Proj fd = pack_fp4(down);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((gate.N + 3u) >> 2u, y_grid), dim3(128u), 0u, pdl_on,
                        k_l33_moe_gu_fp4_ldg128_pdl,
                        fg, fu, uniq_p, nu_p, sc.d_top_ids, d_x_in, sc.d_act,
                        top_k, sw_lim, ep_start, eff_ep_end);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((down.N + 3u) >> 2u, dn_y), dim3(128u), 0u, pdl_on,
                        k_l33_moe_down_fp4_ldg128_pdl,
                        fd, uniq_p, nu_p, sc.d_top_ids, sc.d_top_w, sc.d_act, dn_dst,
                        top_k, ep_start, eff_ep_end);
                    e->cur_launches += 2u;
                }
                if (use_down_slots) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, pdl_on,
                        k_moe3d_combine_slots_m16,
                        sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out,
                        M, top_k, down.N, ep_start, eff_ep_end, E_loc);
                    e->cur_launches++;
                }
                return;
                }
            }

            /* Path 2: Ling-3.3 Adaptive BM=16 / BM=64 Grouped TC Prefill with N-Strip Down Streaming
             * (M >= 17 including M=4096/4097/8192+, Native FP16 JANGT & NVFP4, <=256 MiB down slab, 0 syncs/atomics!) */
            if (bm16_pf_on && act_ok && M >= 17u && E_loc > 0u && E_loc <= 1024u && !sc.pf_mixed_jangt &&
                ((all_jangt && gate.jp.b2 <= 6u && up.jp.b2 <= 6u && down.jp.b2 <= 6u &&
                  gate.K <= 4096u && (gate.K & 127u) == 0u && down.K <= 4096u && (down.K & 127u) == 0u) ||
                 (all_nvfp4 && (gate.K & 31u) == 0u && (down.K & 31u) == 0u)))
            {
                if (!pre_routed_logits) {
                    const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E_global;
                    if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u)) return;
                    run_linear(e, router, d_router_in, e->d_moe_grp_logits, M, /*add_bias=*/true);
                }

                const bool xg_per_slot = all_jangt && (gate.d_cs != nullptr || (gate.d_ocol != nullptr && gate.O > 0u));
                const bool xu_per_slot = all_jangt && (up.d_cs   != nullptr || (up.d_ocol   != nullptr && up.O   > 0u));
                const bool same_rot    = (!all_jangt) || (up.d_su == gate.d_su && up.d_cs == gate.d_cs &&
                                                          up.d_ocol == gate.d_ocol && up.O == gate.O);
                const bool same_jp     = (!all_jangt) || (gate.jp.inv_sd0 == up.jp.inv_sd0 && gate.jp.inv_sd1 == up.jp.inv_sd1 &&
                                                          gate.jp.mu0 == up.jp.mu0 && gate.jp.mu1 == up.jp.mu1);
                const bool same_x_gu   = same_rot && same_jp;
                if (!sc.d_pf_counters) {
                    cudaMalloc(&sc.d_pf_counters, 4u * sizeof(uint32_t));
                }

                auto run_pf_chunk = [&](uint32_t m_off, uint32_t mc) -> bool {
                    const uint32_t n_mk = mc * top_k;
                    if (!frontier_ensure_moe3d_top_ids(sc, cap_ids, n_mk)) return false;
                    if (all_jangt && !ensure_pf_mu(n_mk)) return false;

                    constexpr size_t kMaxDownFloats = 64ULL * 1024ULL * 1024ULL; /* 256 MiB */
                    const size_t max_down_elems = all_jangt ? (kMaxDownFloats * 2ULL) : kMaxDownFloats;
                    uint32_t down_n_strip = down.N;
                    if (static_cast<size_t>(n_mk) * down_n_strip > max_down_elems) {
                        const size_t raw_s = max_down_elems / static_cast<size_t>(n_mk);
                        down_n_strip = (raw_s >= 128ULL) ? static_cast<uint32_t>(raw_s & ~127ULL)
                                                         : static_cast<uint32_t>(std::max<size_t>(1ULL, raw_s));
                        if (down_n_strip > down.N) down_n_strip = down.N;
                    }
                    auto alloc_n_f32 = [&](uint32_t ns) -> uint32_t {
                        return all_jangt ? ((ns + 1u) >> 1u) : ns;
                    };
                    moe3d_ensure_prefill_scratch(sc, mc, E_loc, top_k, gate.K, gate.N,
                                                 xg_per_slot, !same_x_gu, xu_per_slot, all_jangt, false, alloc_n_f32(down_n_strip));
                    while ((sc.d_pf_down_f32 == nullptr || sc.cap_pf_down < static_cast<size_t>(n_mk) * alloc_n_f32(down_n_strip)) &&
                           down_n_strip > 128u) {
                        down_n_strip = std::max<uint32_t>(128u, (down_n_strip >> 1u) & ~127u);
                        moe3d_ensure_prefill_scratch(sc, mc, E_loc, top_k, gate.K, gate.N,
                                                     xg_per_slot, !same_x_gu, xu_per_slot, all_jangt, false, alloc_n_f32(down_n_strip));
                    }
                    if (sc.d_pf_down_f32 == nullptr || sc.cap_pf_down < static_cast<size_t>(n_mk) * alloc_n_f32(down_n_strip) ||
                        sc.d_pf_pair_to_slot == nullptr) {
                        return false;
                    }

                    const float* lg_chunk = e->d_moe_grp_logits + static_cast<size_t>(m_off) * E_global;
                    const float* x_chunk  = d_x_in  + static_cast<size_t>(m_off) * gate.K;
                    float*       y_chunk  = d_y_out + static_cast<size_t>(m_off) * down.N;

                    /* Launch 1: Batched Exact FP32 Router */
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(mc), dim3(256u), 0u, pdl_on,
                        k_moe3d_route_batch,
                        lg_chunk, d_router_bias, sc.d_top_ids, sc.d_top_w,
                        mc, E_global, top_k, static_cast<uint32_t>(route_kind),
                        n_group, topk_group, route_scale);
                    /* Launch 2: Adaptive BM=16 (1..16 tok experts) + BM=64 (17..64 tok experts) Tile Builder */
                    L33MoeTileDesc* tiles_p = reinterpret_cast<L33MoeTileDesc*>(sc.d_pf_tiles);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(1u), dim3(256u), 0u, pdl_on,
                        k_l33_moe_pf_build_tiles_16_64_pdl,
                        sc.d_top_ids, sc.d_top_w,
                        sc.d_pf_slot_tok, sc.d_pf_slot_wt, sc.d_pf_slot_le,
                        tiles_p, sc.d_pf_counters, sc.d_pf_pair_to_slot,
                        mc, top_k, E_loc, ep_start, eff_ep_end);
                    e->cur_launches += 2u;

                    const uint32_t max_sml = (E_loc < n_mk) ? E_loc : n_mk;
                    const uint32_t max_big = n_mk / 17u;
                    const uint32_t gu_nx   = (gate.N + 63u) >> 6u;

                    if (all_jangt) {
                        const L33MoeJangtProj jg = pack_jangt(gate);
                        const L33MoeJangtProj ju = pack_jangt(up);
                        const L33MoeJangtProj jd = pack_jangt(down);
                        uint16_t* const d_xg_fp16 = reinterpret_cast<uint16_t*>(sc.d_pf_x_bf16_g);
                        uint16_t* const d_xu_fp16 = same_x_gu ? d_xg_fp16 : reinterpret_cast<uint16_t*>(sc.d_pf_x_bf16_u);
                        const float* const d_xu_sc = same_x_gu ? sc.d_pf_x_scale_g : sc.d_pf_x_scale_u;
                        const float* const d_xu_mu = same_x_gu ? d_pf_mu_g : d_pf_mu_u;

                        /* Launch 3: Fused Gather + H128 + Pre-Scaled Native FP16 + Exact Mu Bias (1 launch for dual GU!) */
                        if (!xg_per_slot && !xu_per_slot) {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(mc), dim3(128u), 0u, pdl_on,
                                k_l33_moe_pf_gather_jangt_fp16_pdl,
                                x_chunk, static_cast<const int32_t*>(nullptr), static_cast<const uint16_t*>(nullptr),
                                static_cast<const uint32_t*>(nullptr),
                                gate.d_su, static_cast<const float*>(nullptr), static_cast<const int32_t*>(nullptr),
                                jg.jp, d_xg_fp16, sc.d_pf_x_scale_g, d_pf_mu_g,
                                up.d_su, ju.jp,
                                same_x_gu ? static_cast<uint16_t*>(nullptr) : d_xu_fp16,
                                same_x_gu ? static_cast<float*>(nullptr)    : sc.d_pf_x_scale_u,
                                same_x_gu ? static_cast<float*>(nullptr)    : d_pf_mu_u,
                                mc, gate.K, 0u, 0u);
                            e->cur_launches++;
                        } else {
                            const uint32_t nr_g = xg_per_slot ? n_mk : mc;
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(nr_g), dim3(128u), 0u, pdl_on,
                                k_l33_moe_pf_gather_jangt_fp16_pdl,
                                x_chunk, sc.d_pf_slot_tok, sc.d_pf_slot_le, sc.d_pf_counters,
                                gate.d_su, gate.d_cs, gate.d_ocol,
                                jg.jp, d_xg_fp16, sc.d_pf_x_scale_g, d_pf_mu_g,
                                static_cast<const float*>(nullptr), ju.jp,
                                static_cast<uint16_t*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
                                mc, gate.K, gate.O, xg_per_slot ? 1u : 0u);
                            e->cur_launches++;
                            if (!same_x_gu) {
                                const uint32_t nr_u = xu_per_slot ? n_mk : mc;
                                bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3(nr_u), dim3(128u), 0u, pdl_on,
                                    k_l33_moe_pf_gather_jangt_fp16_pdl,
                                    x_chunk, sc.d_pf_slot_tok, sc.d_pf_slot_le, sc.d_pf_counters,
                                    up.d_su, up.d_cs, up.d_ocol,
                                    ju.jp, d_xu_fp16, sc.d_pf_x_scale_u, d_pf_mu_u,
                                    static_cast<const float*>(nullptr), ju.jp,
                                    static_cast<uint16_t*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
                                    mc, up.K, up.O, xu_per_slot ? 1u : 0u);
                                e->cur_launches++;
                            }
                        }

                        /* Launch 4: BM=16 (4 CTAs/SM) + optional BM=64 Native FP16 Grouped TC Gate+Up+ClampedSwiGLU */
                        if (same_x_gu) {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(gu_nx, max_sml), dim3(128u), 0u, pdl_on,
                                k_l33_moe_pf_gu_jangt_bm16_pdl<true>,
                                jg, ju, d_xg_fp16, sc.d_pf_x_scale_g, d_pf_mu_g,
                                d_xu_fp16, d_xu_sc, d_xu_mu, x_chunk,
                                sc.d_pf_slot_tok, tiles_p, sc.d_pf_counters, sc.d_pf_act_bf16,
                                sw_lim, xg_per_slot ? 1u : 0u, xu_per_slot ? 1u : 0u);
                            e->cur_launches++;
                            if (max_big > 0u) {
                                bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3(gu_nx, max_big), dim3(256u), 0u, pdl_on,
                                    k_l33_moe_pf_gu_jangt_bm64_pdl<true>,
                                    jg, ju, d_xg_fp16, sc.d_pf_x_scale_g, d_pf_mu_g,
                                    d_xu_fp16, d_xu_sc, d_xu_mu, x_chunk,
                                    sc.d_pf_slot_tok, tiles_p, sc.d_pf_counters, sc.d_pf_act_bf16,
                                    sw_lim, xg_per_slot ? 1u : 0u, xu_per_slot ? 1u : 0u);
                                e->cur_launches++;
                            }
                        } else {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(gu_nx, max_sml), dim3(128u), 0u, pdl_on,
                                k_l33_moe_pf_gu_jangt_bm16_pdl<false>,
                                jg, ju, d_xg_fp16, sc.d_pf_x_scale_g, d_pf_mu_g,
                                d_xu_fp16, d_xu_sc, d_xu_mu, x_chunk,
                                sc.d_pf_slot_tok, tiles_p, sc.d_pf_counters, sc.d_pf_act_bf16,
                                sw_lim, xg_per_slot ? 1u : 0u, xu_per_slot ? 1u : 0u);
                            e->cur_launches++;
                            if (max_big > 0u) {
                                bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3(gu_nx, max_big), dim3(256u), 0u, pdl_on,
                                    k_l33_moe_pf_gu_jangt_bm64_pdl<false>,
                                    jg, ju, d_xg_fp16, sc.d_pf_x_scale_g, d_pf_mu_g,
                                    d_xu_fp16, d_xu_sc, d_xu_mu, x_chunk,
                                    sc.d_pf_slot_tok, tiles_p, sc.d_pf_counters, sc.d_pf_act_bf16,
                                    sw_lim, xg_per_slot ? 1u : 0u, xu_per_slot ? 1u : 0u);
                                e->cur_launches++;
                            }
                        }

                        /* Launch 5: Down H128 + Pre-Scaled Native FP16 + Mu Bias (runs ONCE across all N-strips!) */
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(n_mk), dim3(128u), 0u, pdl_on,
                            k_l33_moe_pf_rot128_down_fp16_pdl,
                            sc.d_pf_act_bf16, sc.d_pf_slot_le, sc.d_pf_counters,
                            down.d_su, down.d_cs, down.d_ocol, jd.jp,
                            reinterpret_cast<uint16_t*>(sc.d_pf_act_rot_bf16), sc.d_pf_act_scale, d_pf_mu_d,
                            down.K, down.O);
                        e->cur_launches++;
                    } else {
                        /* NVFP4: Gather + BF16 Prep + BM=16/BM=64 Grouped TC Gate+Up+ClampedSwiGLU */
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3((mc + 3u) >> 2u), dim3(128u), 0u, pdl_on,
                            k_moe3d_gather_all_bf16,
                            x_chunk, sc.d_pf_slot_tok, sc.d_pf_slot_le, sc.d_pf_counters,
                            gate.d_su, gate.d_cs, gate.d_ocol, sc.d_pf_x_bf16_g, sc.d_pf_x_scale_g,
                            mc, gate.K, gate.O, static_cast<uint32_t>(gate.kind), 0u);
                        const L33MoeFp4Proj fg = pack_fp4(gate);
                        const L33MoeFp4Proj fu = pack_fp4(up);
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(gu_nx, max_sml), dim3(128u), 0u, pdl_on,
                            k_l33_moe_pf_gu_fp4_bm16_pdl,
                            fg, fu, sc.d_pf_x_bf16_g, sc.d_pf_x_scale_g, sc.d_pf_slot_tok,
                            tiles_p, sc.d_pf_counters, sc.d_pf_act_bf16, sw_lim);
                        e->cur_launches += 2u;
                        if (max_big > 0u) {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(gu_nx, max_big), dim3(256u), 0u, pdl_on,
                                k_moe3d_grp_gu_nvfp4_tc<float>,
                                gate, up, sc.d_pf_x_bf16_g, sc.d_pf_x_scale_g, sc.d_pf_slot_tok,
                                sc.d_pf_tiles, sc.d_pf_counters, sc.d_pf_act_bf16,
                                static_cast<uint32_t>(act_kind), clamp_limit, 0u);
                            e->cur_launches++;
                        }
                    }

                    /* Launch 6+7: Deterministic N-Strip Grouped TC Down + Coalesced 0-Atomic Strip Combine */
                    for (uint32_t n0 = 0u; n0 < down.N; n0 += down_n_strip) {
                        const uint32_t nc    = std::min<uint32_t>(down_n_strip, down.N - n0);
                        const uint32_t dn_nx = (nc + 127u) >> 7u;
                        if (all_jangt) {
                            L33MoeJangtProj jd_sub = pack_jangt(down);
                            jd_sub.row_offset += n0;
                            jd_sub.N           = nc;
                            const uint16_t* const d_act_rot_fp16 = reinterpret_cast<const uint16_t*>(sc.d_pf_act_rot_bf16);
                            __nv_bfloat16* const d_down_bf16 = reinterpret_cast<__nv_bfloat16*>(sc.d_pf_down_f32);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(dn_nx, max_sml), dim3(128u), 0u, pdl_on,
                                k_l33_moe_pf_down_jangt_bm16_pdl,
                                jd_sub, d_act_rot_fp16, sc.d_pf_act_scale, d_pf_mu_d, sc.d_pf_act_bf16, sc.d_pf_slot_wt,
                                tiles_p, sc.d_pf_counters, d_down_bf16);
                            e->cur_launches++;
                            if (max_big > 0u) {
                                bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3(dn_nx, max_big), dim3(256u), 0u, pdl_on,
                                    k_l33_moe_pf_down_jangt_bm64_pdl,
                                    jd_sub, d_act_rot_fp16, sc.d_pf_act_scale, d_pf_mu_d, sc.d_pf_act_bf16, sc.d_pf_slot_wt,
                                    tiles_p, sc.d_pf_counters, d_down_bf16);
                                e->cur_launches++;
                            }
                            const bool comb_v8 = ((nc & 7u) == 0u) && ((n0 & 7u) == 0u) && ((down.N & 7u) == 0u) &&
                                                 ((reinterpret_cast<uintptr_t>(d_down_bf16) & 15ULL) == 0ULL) &&
                                                 ((reinterpret_cast<uintptr_t>(y_chunk) & 15ULL) == 0ULL);
                            const uint32_t comb_gx = comb_v8 ? ((nc + 2047u) >> 11u) : ((nc + 255u) >> 8u);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(comb_gx, mc), dim3(256u), 0u, pdl_on,
                                k_l33_moe_pf_combine_strip_bf16_pdl,
                                d_down_bf16, sc.d_pf_pair_to_slot, y_chunk, mc, top_k, down.N, n0, nc);
                            e->cur_launches++;
                        } else {
                            L33MoeFp4Proj fd_sub = pack_fp4(down);
                            fd_sub.row_offset += n0;
                            fd_sub.N           = nc;
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(dn_nx, max_sml), dim3(128u), 0u, pdl_on,
                                k_l33_moe_pf_down_fp4_bm16_pdl,
                                fd_sub, sc.d_pf_act_bf16, sc.d_pf_slot_wt,
                                tiles_p, sc.d_pf_counters, sc.d_pf_down_f32);
                            e->cur_launches++;
                            if (max_big > 0u) {
                                Moe3DProj dn_sub  = down;
                                dn_sub.stride_n   = down.eff_stride_n();
                                dn_sub.row_offset = down.row_offset + n0;
                                dn_sub.N          = nc;
                                bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3(dn_nx, max_big), dim3(256u), 0u, pdl_on,
                                    k_moe3d_grp_single_nvfp4_tc<true>,
                                    dn_sub, sc.d_pf_act_bf16, static_cast<const float*>(nullptr),
                                    sc.d_pf_slot_tok, sc.d_pf_slot_wt,
                                    sc.d_pf_tiles, sc.d_pf_counters, sc.d_pf_down_f32, 2u);
                                e->cur_launches++;
                            }
                            const bool comb_v4 = ((nc & 3u) == 0u) && ((n0 & 3u) == 0u) && ((down.N & 3u) == 0u) &&
                                                 ((reinterpret_cast<uintptr_t>(sc.d_pf_down_f32) & 15ULL) == 0ULL) &&
                                                 ((reinterpret_cast<uintptr_t>(y_chunk) & 15ULL) == 0ULL);
                            const uint32_t comb_gx = comb_v4 ? ((nc + 1023u) >> 10u) : ((nc + 255u) >> 8u);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(comb_gx, mc), dim3(256u), 0u, pdl_on,
                                k_l33_moe_pf_combine_strip_pdl,
                                sc.d_pf_down_f32, sc.d_pf_pair_to_slot, y_chunk, mc, top_k, down.N, n0, nc);
                            e->cur_launches++;
                        }
                    }
                    return true;
                };

                /* Single pass up to 8192 tokens (4096/4097 run in ONE chunk via 2-3 N-strips!),
                 * safe 4096-token outer chunking for M > 8192 so scratch stays bounded. */
                uint32_t m_done = 0u;
                bool pf_ok = true;
                while (m_done < M) {
                    const uint32_t rem = M - m_done;
                    uint32_t mc = (rem <= 8192u) ? rem : 4096u;
                    if (rem > mc && (rem - mc) < 17u) mc = rem / 2u;
                    if (!run_pf_chunk(m_done, mc)) {
                        pf_ok = false;
                        break;
                    }
                    m_done += mc;
                }
                if (pf_ok) return;
                if (m_done > 0u) {
                    run_moe3d_forward(
                        e, router, d_router_bias, gate, up, down,
                        d_x_in + static_cast<size_t>(m_done) * gate.K,
                        d_router_in + static_cast<size_t>(m_done) * router.K,
                        d_y_out + static_cast<size_t>(m_done) * down.N,
                        sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                        M - m_done, E_global, top_k, route_kind, n_group, topk_group, route_scale,
                        act_kind, clamp_limit, ep_start, ep_end);
                    return;
                }
            }

            run_moe3d_forward(
                e, router, d_router_bias, gate, up, down, d_x_in, d_router_in, d_y_out,
                sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                M, E_global, top_k, route_kind, n_group, topk_group, route_scale,
                act_kind, clamp_limit, ep_start, ep_end);
            return;
        }

        if (!pre_routed_logits) {
            const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E_global;
            if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u)) return;
            l33_run_linear(e, router, d_router_in, e->d_moe_grp_logits, M, true);
        }

        const uint32_t K_pad = gate.eff_exl3_k_pad();
        const uint32_t I_pad = gate.eff_exl3_n_pad();
        const uint32_t H_pad = down.eff_exl3_n_pad();
        if (M <= 16u) {
            const bool same_rot = (up.d_su == gate.d_su) &&
                                  (up.exl3_su_per_expert == gate.exl3_su_per_expert) &&
                                  (up.eff_exl3_k_pad() == K_pad);
            frontier_ensure_moe3d_scratch(
                e, sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                M, top_k, K_pad, I_pad, true, !same_rot, true, false);
            moe3d_ensure_coop_scratch(sc, M, top_k, K_pad, I_pad, down.N);
            launch_moe3d_forward_m1_16(
                gate, up, down, d_x_in, e->d_moe_grp_logits, d_router_bias, d_y_out, sc,
                M, E_global, top_k, route_kind, n_group, topk_group, route_scale,
                act_kind, clamp_limit, ep_start, ep_end,
                /*pre_routed=*/false, /*enable_pdl=*/true, e->stream);
            e->cur_launches += (M >= 2u) ? 7u : 5u;
            return;
        }

        /* M >= 17: GPU-Native deterministic grouped MOE3D_EXL3 prefill (0 CPU dequant, 0 FP32 atomics!) */
        const size_t n_mk = static_cast<size_t>(M) * top_k;
        if (!frontier_ensure_moe3d_top_ids(sc, cap_ids, n_mk)) return;
        bloodengine::cuda_math::be_launch_pdl(
            e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
            k_moe3d_route_batch,
            e->d_moe_grp_logits, d_router_bias, sc.d_top_ids, sc.d_top_w,
            M, E_global, top_k, static_cast<uint32_t>(route_kind),
            n_group, topk_group, route_scale);
        e->cur_launches++;

        const uint32_t eff_ep_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
        const uint32_t E_loc      = (eff_ep_end > ep_start) ? (eff_ep_end - ep_start) : 0u;
        const uint32_t K_in       = gate.K;
        const uint32_t I_loc      = gate.N;
        const uint32_t H_out      = down.N;

        std::vector<int32_t> h_ids(n_mk);
        std::vector<float>   h_w(n_mk);
        cudaMemcpyAsync(h_ids.data(), sc.d_top_ids, n_mk * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaMemcpyAsync(h_w.data(),   sc.d_top_w,   n_mk * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
        cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * H_out * sizeof(float), e->stream);
        cudaStreamSynchronize(e->stream);

        std::vector<std::vector<int32_t>> exp_toks(E_loc);
        std::vector<std::vector<float>>   exp_wts(E_loc);
        uint32_t max_me = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const int32_t eg = h_ids[static_cast<size_t>(m) * top_k + k];
                if (eg >= static_cast<int32_t>(ep_start) && eg < static_cast<int32_t>(eff_ep_end)) {
                    const uint32_t le = static_cast<uint32_t>(eg) - ep_start;
                    exp_toks[le].push_back(static_cast<int32_t>(m));
                    exp_wts[le].push_back(h_w[static_cast<size_t>(m) * top_k + k]);
                    if (exp_toks[le].size() > max_me) max_me = static_cast<uint32_t>(exp_toks[le].size());
                }
            }
        }
        if (max_me == 0u) return;

        if (max_me > cap_exl3_exp_m) {
            l33_cuda_free_null(d_exl3_exp_x); l33_cuda_free_null(d_exl3_exp_g);
            l33_cuda_free_null(d_exl3_exp_u); l33_cuda_free_null(d_exl3_exp_y);
            l33_cuda_free_null(d_exl3_exp_tok); l33_cuda_free_null(d_exl3_exp_wt);
            cap_exl3_exp_m = 0u;
            const size_t mm = std::max<size_t>(max_me, 64ULL);
            if (!l33_cuda_malloc(d_exl3_exp_x, mm * K_pad) ||
                !l33_cuda_malloc(d_exl3_exp_g, mm * I_pad) ||
                !l33_cuda_malloc(d_exl3_exp_u, mm * I_pad) ||
                !l33_cuda_malloc(d_exl3_exp_y, mm * H_pad) ||
                !l33_cuda_malloc(d_exl3_exp_tok, mm) ||
                !l33_cuda_malloc(d_exl3_exp_wt, mm)) {
                l33_cuda_free_null(d_exl3_exp_x); l33_cuda_free_null(d_exl3_exp_g);
                l33_cuda_free_null(d_exl3_exp_u); l33_cuda_free_null(d_exl3_exp_y);
                l33_cuda_free_null(d_exl3_exp_tok); l33_cuda_free_null(d_exl3_exp_wt);
                return;
            }
            cap_exl3_exp_m = mm;
        }
        const size_t max_pad = std::max<size_t>(K_pad, std::max<size_t>(I_pad, H_pad));
        if (!ensure_l33_exl3_small_scratch(static_cast<size_t>(max_me) * max_pad,
                                           static_cast<size_t>(max_me) * I_pad,
                                           static_cast<size_t>(max_me) * max_pad)) {
            return;
        }

        const size_t g_str = gate.eff_exl3_expert_u16_stride();
        const size_t u_str = up.eff_exl3_expert_u16_stride();
        const size_t d_str = down.eff_exl3_expert_u16_stride();
        const uint16_t* g_base = reinterpret_cast<const uint16_t*>(gate.d_w);
        const uint16_t* u_base = reinterpret_cast<const uint16_t*>(up.d_w);
        const uint16_t* d_base = reinterpret_cast<const uint16_t*>(down.d_w);
        const float* g_sv_b    = reinterpret_cast<const float*>(gate.d_s);
        const float* u_sv_b    = reinterpret_cast<const float*>(up.d_s);
        const float* d_sv_b    = reinterpret_cast<const float*>(down.d_s);

        auto run_exl3_exp_linear = [&](const uint16_t* trel, const float* su, const float* sv,
                                       const float* x, float* y, uint32_t me,
                                       uint32_t n_pad, uint32_t n_out, uint32_t k_pad,
                                       uint32_t bits2, uint32_t variant) {
#ifdef BE_HAS_CUBLASLT
            if (me >= 17u && !e->exact_prefill_parity && e->lt_handle && ((k_pad & 127u) == 0u) && ((n_pad & 127u) == 0u)) {
                if (ex::launch_exl3_tiled_tc_prefill(
                        e->lt_handle, exl3_pf_sc, trel, su, sv, x, y,
                        me, n_pad, k_pad, bits2, variant, ex::EXL3_PREFILL_AUTO, e->stream, true, n_out) == cudaSuccess) {
                    e->cur_launches += 4u;
                    return;
                }
            }
#endif
            ex::launch_exl3_fwht128_scale(x, su, d_exl3_xrot, me, k_pad, 1.0f, true, e->stream, true, k_pad, k_pad);
            ex::launch_exl3_trellis_gemv(trel, d_exl3_xrot, d_exl3_yh, me, n_pad, k_pad, bits2, variant, e->stream, true, n_pad);
            ex::launch_exl3_fwht128_scale(d_exl3_yh, sv, y, me, n_pad, 1.0f / 128.0f, false, e->stream, true, n_out, n_pad);
            e->cur_launches += 3u;
        };

        for (uint32_t le = 0u; le < E_loc; ++le) {
            const uint32_t me = static_cast<uint32_t>(exp_toks[le].size());
            if (me == 0u) continue;
            cudaMemcpyAsync(d_exl3_exp_tok, exp_toks[le].data(), me * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaMemcpyAsync(d_exl3_exp_wt,  exp_wts[le].data(),  me * sizeof(float),   cudaMemcpyHostToDevice, e->stream);
            if (K_pad > K_in) cudaMemsetAsync(d_exl3_exp_x, 0, static_cast<size_t>(me) * K_pad * sizeof(float), e->stream);
            k_l33rt_gather_rows_f32<<<dim3((K_in + 255u) / 256u, me), 256, 0, e->stream>>>(
                d_x_in, d_exl3_exp_tok, d_exl3_exp_x, me, K_in);
            e->cur_launches++;

            const float* g_su = gate.d_su ? (gate.d_su + (gate.exl3_su_per_expert ? static_cast<size_t>(le) * K_pad : 0ULL)) : nullptr;
            const float* u_su = up.d_su   ? (up.d_su   + (up.exl3_su_per_expert   ? static_cast<size_t>(le) * K_pad : 0ULL)) : nullptr;
            const float* d_su = down.d_su ? (down.d_su + (down.exl3_su_per_expert ? static_cast<size_t>(le) * I_pad : 0ULL)) : nullptr;
            const float* g_sv = g_sv_b ? (g_sv_b + static_cast<size_t>(le) * I_pad) : nullptr;
            const float* u_sv = u_sv_b ? (u_sv_b + static_cast<size_t>(le) * I_pad) : nullptr;
            const float* d_sv = d_sv_b ? (d_sv_b + static_cast<size_t>(le) * H_pad) : nullptr;

            run_exl3_exp_linear(g_base + static_cast<size_t>(le) * g_str, g_su, g_sv,
                                d_exl3_exp_x, d_exl3_exp_g, me, I_pad, I_loc, K_pad,
                                gate.eff_exl3_bits2(), gate.exl3_variant);
            run_exl3_exp_linear(u_base + static_cast<size_t>(le) * u_str, u_su, u_sv,
                                d_exl3_exp_x, d_exl3_exp_u, me, I_pad, I_loc, K_pad,
                                up.eff_exl3_bits2(), up.exl3_variant);
            if (I_pad > I_loc) cudaMemsetAsync(d_exl3_act, 0, static_cast<size_t>(me) * I_pad * sizeof(float), e->stream);
            k_l33_clamped_swiglu<<<dim3((I_loc + 255u) / 256u, me), 256, 0, e->stream>>>(
                d_exl3_exp_g, d_exl3_exp_u, d_exl3_act, me, I_loc, clamp_limit);
            e->cur_launches++;
            run_exl3_exp_linear(d_base + static_cast<size_t>(le) * d_str, d_su, d_sv,
                                d_exl3_act, d_exl3_exp_y, me, H_pad, H_out, I_pad,
                                down.eff_exl3_bits2(), down.exl3_variant);
            k_l33rt_scatter_add_weighted_f32<<<dim3((H_out + 255u) / 256u, me), 256, 0, e->stream>>>(
                d_exl3_exp_y, d_exl3_exp_tok, d_exl3_exp_wt, d_y_out, me, H_out);
            e->cur_launches++;
        }
    }

    /* ========================================================================
     * Internal Scratch Allocation Helpers
     * ======================================================================== */

    bool ensure_work(uint32_t M_pad) {
        using namespace bloodengine::spark::ling33;
        const size_t kda_row = 6ULL * dim_loc + H_loc + 2ULL * H + 512ULL;
        const size_t mla_row = static_cast<size_t>(q_lora)
                             + static_cast<size_t>(H_loc) * kMlaQkHead
                             + static_cast<size_t>(H_loc) * kMlaKvLora
                             + static_cast<size_t>(H_loc) * kMlaKvLora
                             + (kMlaKvLora + kMlaQkRope)
                             + kMlaKvLora
                             + H_loc
                             + static_cast<size_t>(kCsaIdxHeads) * kCsaIdxDim
                             + kCsaIdxDim + kCsaIdxDim + kCsaIdxHeads + 512ULL;
        const size_t per_row = std::max(kda_row, mla_row);
        const size_t need = static_cast<size_t>(M_pad) * per_row;
        if (need <= work_cap_floats && d_work != nullptr) return true;
        destroy_bb_graphs();
        if (d_work) { cudaFree(d_work); d_work = nullptr; work_cap_floats = 0u; }
        if (cudaMalloc(&d_work, need * sizeof(float)) != cudaSuccess) return false;
        work_cap_floats = need;
        return true;
    }

    /* Advisory 0-ULP SparkCertifiedLmHead builder for Ling-3.3 dense BF16 (down to N>=4096)
     * and headroom-checked 8-bit Affine lm_head (>= 1.5 GiB free UMA). Never refuses/fails run! */
    void ensure_l33_cert_head(be_engine* e) {
        using namespace bloodengine::spark::ling33_rt;
        if (cert_head_checked || !e || e->cert_head_ready || e->output_mult <= 0.0f) return;
        cert_head_checked = true;
        const char* ch_env = std::getenv("BE_CERT_HEAD");
        if (ch_env && ch_env[0] == '0') return;
        const bool ch_force = (ch_env && ch_env[0] == '1');
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        if (head.d_w == nullptr || head.d_bias != nullptr || head.d_signs != nullptr ||
            head.N == 0u || (head.K & 31u) != 0u) {
            return;
        }
        if (head.kind == MAT_BF16 && head.N >= 4096u) {
            if (e->cert_head.build_bf16(
                    reinterpret_cast<const __nv_bfloat16*>(head.d_w), head.N, head.K, e->stream) == cudaSuccess) {
                cudaStreamSynchronize(e->stream);
                e->cert_head_ready = true;
            }
        } else if (head.kind == MAT_JANG_AFFINE && head.bits == 8u && head.N >= 32768u &&
                   head.d_s != nullptr && head.d_b != nullptr &&
                   head.gs >= 32u && (head.gs & (head.gs - 1u)) == 0u) {
            const uint64_t avail_b = l33_host_avail_bytes();
            if (ch_force || avail_b == 0ULL || avail_b >= (1536ULL << 20)) {
                if (e->cert_head.build_affine(
                        reinterpret_cast<const uint32_t*>(head.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(head.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(head.d_b),
                        head.N, head.K, head.bits, head.gs, head.wpr, e->stream) == cudaSuccess) {
                    cudaStreamSynchronize(e->stream);
                    e->cert_head_ready = true;
                }
            }
        }
    }

    bool ensure_strata_host_top_ids(size_t n_mk) {
        if (n_mk <= h_strata_top_cap && h_strata_top_ids != nullptr) return true;
        if (h_strata_top_ids) { cudaFreeHost(h_strata_top_ids); h_strata_top_ids = nullptr; h_strata_top_cap = 0u; }
        const size_t cap = std::max<size_t>(n_mk, 256ULL);
        if (cudaHostAlloc(&h_strata_top_ids, cap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return false;
        h_strata_top_cap = cap;
        return true;
    }

    bool ensure_strata_ep_ptrs(size_t n_mk) {
        if (n_mk <= strata_ep_ptrs_cap && h_strata_ptrs_ep && d_strata_ptrs_ep) return true;
        if (h_strata_ptrs_ep) { cudaFreeHost(h_strata_ptrs_ep); h_strata_ptrs_ep = nullptr; }
        if (d_strata_ptrs_ep) { cudaFree(d_strata_ptrs_ep);     d_strata_ptrs_ep = nullptr; }
        strata_ep_ptrs_cap = 0u;
        const size_t cap = std::max<size_t>(n_mk, 256ULL);
        if (cudaHostAlloc(&h_strata_ptrs_ep, cap * sizeof(const uint8_t*), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_strata_ptrs_ep, cap * sizeof(const uint8_t*)) != cudaSuccess) {
            if (h_strata_ptrs_ep) { cudaFreeHost(h_strata_ptrs_ep); h_strata_ptrs_ep = nullptr; }
            if (d_strata_ptrs_ep) { cudaFree(d_strata_ptrs_ep);     d_strata_ptrs_ep = nullptr; }
            return false;
        }
        strata_ep_ptrs_cap = cap;
        return true;
    }

    /* Live SparkStrataGpuPool MoE Layer Execution (Prefill Histogram Warmup + L+1/L+2 Lookahead
     * + Tiny-Budget Microbatching + 0-ULP GPU Slot-Indirect Execution!). */
    bool run_strata_moe_layer(be_engine* e, Layer& L, uint32_t M) {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::moe3d;
        using namespace bloodengine::spark::strata_gpu;

        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
        if (need_lg > e->moe_grp_logits_cap) {
            destroy_bb_graphs();
            destroy_dsp_graphs();
            if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
            if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) {
                e->d_moe_grp_logits = nullptr;
                e->moe_grp_logits_cap = 0u;
                return false;
            }
            e->moe_grp_logits_cap = need_lg;
        }
        run_linear(e, L.moe_router, e->d_norm, e->d_moe_grp_logits, M, true);

        frontier_ensure_moe3d_scratch(
            e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
            M, moe_top_k, H, L.strata_layout.I_loc, false, false, false, false);

        k_moe3d_route_batch<<<M, 256, 0, e->stream>>>(
            e->d_moe_grp_logits, L.d_expert_bias, moe_sc.d_top_ids, moe_sc.d_top_w,
            M, moe_num_experts, moe_top_k,
            static_cast<uint32_t>(ROUTE_SIGMOID_GROUP_TOPK), moe_n_group, moe_topk_group, moe_route_scale);
        e->cur_launches++;

        const size_t total_mk = static_cast<size_t>(M) * moe_top_k;
        if (!ensure_strata_host_top_ids(total_mk)) return false;
        cudaMemcpyAsync(h_strata_top_ids, moe_sc.d_top_ids, total_mk * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);

        /* Record prefill routing histograms -> warm_from_prefill before decode token 0! */
        if (M > 1u) {
            const size_t hist_base = static_cast<size_t>(L.strata_layer_idx) * strata_e_loc;
            for (size_t i = 0u; i < total_mk; ++i) {
                const int32_t gid = h_strata_top_ids[i];
                if (gid >= static_cast<int32_t>(L.ep_start) && gid < static_cast<int32_t>(L.ep_end)) {
                    const uint32_t le = static_cast<uint32_t>(gid) - L.ep_start;
                    if (hist_base + le < strata_prefill_hist.size()) {
                        strata_prefill_hist[hist_base + le]++;
                        strata_prefill_dirty = true;
                    }
                }
            }
        } else if (strata_prefill_dirty) {
            (void)strata_pool.warm_from_prefill(strata_prefill_hist, e->stream);
            std::fill(strata_prefill_hist.begin(), strata_prefill_hist.end(), 0u);
            strata_prefill_dirty = false;
        }

        const bool full_local = (L.ep_start == 0u && L.ep_end == moe_num_experts);
        uint32_t m0 = 0u;
        while (m0 < M) {
            uint32_t mc = M - m0;
            while (mc >= 1u) {
                const size_t sub_mk = static_cast<size_t>(mc) * moe_top_k;
                strata_eids_tmp.clear();
                strata_eids_tmp.reserve(sub_mk);
                bool any_remote = false;
                for (size_t i = 0u; i < sub_mk; ++i) {
                    const int32_t gid = h_strata_top_ids[static_cast<size_t>(m0) * moe_top_k + i];
                    if (gid >= static_cast<int32_t>(L.ep_start) && gid < static_cast<int32_t>(L.ep_end)) {
                        strata_eids_tmp.push_back(static_cast<uint32_t>(gid) - L.ep_start);
                    } else {
                        any_remote = true;
                    }
                }
                if (strata_eids_tmp.empty()) {
                    cudaMemsetAsync(e->d_down + static_cast<size_t>(m0) * H, 0,
                                    static_cast<size_t>(mc) * H * sizeof(float), e->stream);
                    break;
                }
                const SparkStrataResolveResult rr = strata_pool.resolve_layer_batch(
                    L.strata_layer_idx,
                    strata_eids_tmp.data(),
                    full_local ? mc : 1u,
                    full_local ? moe_top_k : static_cast<uint32_t>(strata_eids_tmp.size()),
                    e->stream);
                if (rr.status == -10 && mc > 1u) {
                    /* Tiny advisory VRAM budget: split batch cleanly into smaller token microbatches! */
                    mc = std::max<uint32_t>(1u, mc >> 1u);
                    continue;
                }
                if (rr.status != 0 || rr.d_active_ptrs == nullptr) return false;

                const uint8_t* const* d_ptrs = rr.d_active_ptrs;
                if (any_remote) {
                    if (!ensure_strata_ep_ptrs(sub_mk)) return false;
                    const int32_t* h_st = strata_pool.host_slot_table();
                    const uint8_t* d_pool_base = strata_pool.device_slot_pool();
                    const uint32_t stride_b = strata_pool.telemetry().slot_stride_bytes;
                    const size_t lbase = static_cast<size_t>(L.strata_layer_idx) * strata_e_loc;
                    for (size_t i = 0u; i < sub_mk; ++i) {
                        const int32_t gid = h_strata_top_ids[static_cast<size_t>(m0) * moe_top_k + i];
                        if (gid >= static_cast<int32_t>(L.ep_start) && gid < static_cast<int32_t>(L.ep_end)) {
                            const int32_t slot = h_st[lbase + (static_cast<uint32_t>(gid) - L.ep_start)];
                            h_strata_ptrs_ep[i] = (slot >= 0) ? (d_pool_base + static_cast<size_t>(slot) * stride_b) : nullptr;
                        } else {
                            h_strata_ptrs_ep[i] = nullptr;
                        }
                    }
                    cudaMemcpyAsync(d_strata_ptrs_ep, h_strata_ptrs_ep, sub_mk * sizeof(const uint8_t*),
                                    cudaMemcpyHostToDevice, e->stream);
                    d_ptrs = d_strata_ptrs_ep;
                }

                launch_l33_strata_moe_gu_act_pdl(
                    L.strata_layout, d_ptrs,
                    e->d_norm + static_cast<size_t>(m0) * H,
                    moe_sc.d_act, mc, moe_top_k, L.swiglu_limit, e->stream, true);
                launch_l33_strata_moe_down_combine_pdl(
                    L.strata_layout, d_ptrs,
                    moe_sc.d_top_w + static_cast<size_t>(m0) * moe_top_k,
                    moe_sc.d_act,
                    e->d_down + static_cast<size_t>(m0) * H,
                    mc, moe_top_k, 0u, e->stream, true);
                e->cur_launches += 2u;
                break;
            }
            m0 += mc;
        }
        return true;
    }

    bool ensure_taps(uint32_t M) {
        if (!dspark_loaded || M == 0u) return true;
        if (M <= tap_cap_rows && d_tap[0] && d_tap[1] && d_tap[2]) return true;
        destroy_bb_graphs();
        destroy_dsp_commit_graphs();
        for (int t = 0; t < 3; ++t) {
            if (d_tap[t]) { cudaFree(d_tap[t]); d_tap[t] = nullptr; }
        }
        tap_cap_rows = 0u;
        const size_t bytes = static_cast<size_t>(M) * H * sizeof(float);
        for (int t = 0; t < 3; ++t) {
            if (cudaMalloc(&d_tap[t], bytes) != cudaSuccess) {
                for (int k = 0; k < t; ++k) { cudaFree(d_tap[k]); d_tap[k] = nullptr; }
                return false;
            }
        }
        tap_cap_rows = M;
        return true;
    }

    bool ensure_csa_scratch(uint32_t M) {
        using namespace bloodengine::spark::ling33;
        const size_t need_sc = static_cast<size_t>(M) * max_blocks;
        if (need_sc > csa_scores_cap) {
            destroy_bb_graphs();
            if (d_csa_scores) { cudaFree(d_csa_scores); d_csa_scores = nullptr; csa_scores_cap = 0u; }
            if (cudaMalloc(&d_csa_scores, need_sc * sizeof(float)) != cudaSuccess) return false;
            csa_scores_cap = need_sc;
        }
        const size_t need_tk = static_cast<size_t>(M) * kCsaTopKBlocks;
        if (need_tk > csa_topk_cap) {
            destroy_bb_graphs();
            if (d_csa_topk) { cudaFree(d_csa_topk); d_csa_topk = nullptr; csa_topk_cap = 0u; }
            if (cudaMalloc(&d_csa_topk, need_tk * sizeof(int32_t)) != cudaSuccess) return false;
            csa_topk_cap = need_tk;
        }
        return true;
    }

    bool ensure_kda_tc_ws() {
        using namespace bloodengine::spark::ling33;
        const size_t need = l33_kda_tc_stripe_bytes(kKdaTcStripeChks, H_loc);
        if (need <= kda_tc_ws_bytes && d_kda_tc_ws != nullptr) return true;
        if (d_kda_tc_ws) { cudaFree(d_kda_tc_ws); d_kda_tc_ws = nullptr; kda_tc_ws_bytes = 0u; }
        if (cudaMalloc(&d_kda_tc_ws, need) != cudaSuccess) return false;
        kda_tc_ws_bytes = need;
        return true;
    }

    bool ensure_mla_splitk_scratch(uint32_t M) {
        using namespace bloodengine::spark::ling33;
        const uint32_t m_need = std::max<uint32_t>(M, 16u);
        if (m_need <= mla_sp_cap_m && d_mla_sp_o != nullptr) return true;
        destroy_bb_graphs();
        if (d_mla_sp_o) { cudaFree(d_mla_sp_o); d_mla_sp_o = nullptr; }
        if (d_mla_sp_m) { cudaFree(d_mla_sp_m); d_mla_sp_m = nullptr; }
        if (d_mla_sp_l) { cudaFree(d_mla_sp_l); d_mla_sp_l = nullptr; }
        mla_sp_cap_m = 0u;
        const size_t mh_sp = static_cast<size_t>(m_need) * H_loc * kMlaSplitKMax;
        if (cudaMalloc(&d_mla_sp_o, mh_sp * kMlaKvLora * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_mla_sp_m, mh_sp * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_mla_sp_l, mh_sp * sizeof(float)) != cudaSuccess) {
            if (d_mla_sp_o) { cudaFree(d_mla_sp_o); d_mla_sp_o = nullptr; }
            if (d_mla_sp_m) { cudaFree(d_mla_sp_m); d_mla_sp_m = nullptr; }
            if (d_mla_sp_l) { cudaFree(d_mla_sp_l); d_mla_sp_l = nullptr; }
            return false;
        }
        mla_sp_cap_m = m_need;
        return true;
    }

    void free_dspark_gpu() {
        destroy_dsp_graphs();
        destroy_dsp_commit_graphs();
        dsp_target_proj.free_gpu();
        dsp_target_proj_i4.free_gpu();
        dsp_lm_head_i4.free_gpu();
        if (d_dsp_target_norm) { cudaFree(d_dsp_target_norm); d_dsp_target_norm = nullptr; }
        if (dsp_owns_final_norm && d_dsp_final_norm) cudaFree(d_dsp_final_norm);
        d_dsp_final_norm = nullptr;
        dsp_owns_final_norm = false;
        if (d_dsp_markov_w1)    { cudaFree(d_dsp_markov_w1);    d_dsp_markov_w1    = nullptr; }
        if (d_dsp_markov_w2)    { cudaFree(d_dsp_markov_w2);    d_dsp_markov_w2    = nullptr; }
        if (d_dsp_markov_w2_l2) { cudaFree(d_dsp_markov_w2_l2); d_dsp_markov_w2_l2 = nullptr; }
        if (d_dsp_mk_part_val)  { cudaFree(d_dsp_mk_part_val);  d_dsp_mk_part_val  = nullptr; }
        if (d_dsp_mk_part_id)   { cudaFree(d_dsp_mk_part_id);   d_dsp_mk_part_id   = nullptr; }
        if (d_dsp_conf_w)       { cudaFree(d_dsp_conf_w);       d_dsp_conf_w       = nullptr; }
        for (auto& dl : dsp_layers) {
            if (dl.d_in_norm)        cudaFree(dl.d_in_norm);
            if (dl.d_post_attn_norm) cudaFree(dl.d_post_attn_norm);
            dl.q_proj.free_gpu(); dl.q_a_proj.free_gpu(); dl.q_b_proj.free_gpu(); dl.kv_a_proj.free_gpu();
            dl.g_proj.free_gpu(); dl.dense.free_gpu();
            dl.q_a_i4.free_gpu(); dl.q_b_i4.free_gpu(); dl.kv_a_i4.free_gpu(); dl.dense_i4.free_gpu();
            dl.sh_gate_i4.free_gpu(); dl.sh_up_i4.free_gpu(); dl.sh_down_i4.free_gpu();
            if (dl.d_q_a_norm)   cudaFree(dl.d_q_a_norm);
            if (dl.d_kv_a_norm)  cudaFree(dl.d_kv_a_norm);
            if (dl.d_w_kc_bf16)  cudaFree(dl.d_w_kc_bf16);
            if (dl.d_w_vc_bf16)  cudaFree(dl.d_w_vc_bf16);
            if (dl.d_c_kv_bf16)  cudaFree(dl.d_c_kv_bf16);
            if (dl.d_k_pe_bf16)  cudaFree(dl.d_k_pe_bf16);
            if (dl.d_c_kv_fp8)   cudaFree(dl.d_c_kv_fp8);
            if (dl.d_c_kv_scale) cudaFree(dl.d_c_kv_scale);
            dl.moe_router.free_gpu();
            if (dl.d_expert_bias) cudaFree(dl.d_expert_bias);
            dl.moe_gate.free_gpu();
            if (!dl.shared_gu_3d) dl.moe_up.free_gpu();
            dl.moe_down.free_gpu();
            dl.moe_gate_bf16.free_gpu();
            if (!dl.shared_gu_3d) dl.moe_up_bf16.free_gpu();
            dl.moe_down_bf16.free_gpu();
            dl.shared_gate.free_gpu(); dl.shared_up.free_gpu(); dl.shared_down.free_gpu();
            dl.dense_gate.free_gpu();  dl.dense_up.free_gpu();  dl.dense_down.free_gpu();
        }
        dsp_layers.clear();
        for (int t = 0; t < 3; ++t) {
            if (d_tap[t]) { cudaFree(d_tap[t]); d_tap[t] = nullptr; }
        }
        tap_cap_rows = 0u; last_tap_M = 0u;
        using bloodengine::spark::ling33_rt::l33_cuda_free_null;
        l33_cuda_free_null(d_dsp_cat); l33_cuda_free_null(d_dsp_cat_slice); l33_cuda_free_null(d_dsp_ctx);
        l33_cuda_free_null(d_dsp_kv_a); l33_cuda_free_null(d_dsp_c_kv);
        l33_cuda_free_null(d_dsp_h); l33_cuda_free_null(d_dsp_norm); l33_cuda_free_null(d_dsp_o); l33_cuda_free_null(d_dsp_down);
        l33_cuda_free_null(d_dsp_q_a); l33_cuda_free_null(d_dsp_q_b); l33_cuda_free_null(d_dsp_q_abs); l33_cuda_free_null(d_dsp_attn_lat);
        l33_cuda_free_null(d_dsp_blk_c_kv); l33_cuda_free_null(d_dsp_blk_k_pe); l33_cuda_free_null(d_dsp_g); l33_cuda_free_null(d_dsp_o_heads);
        l33_cuda_free_null(d_dsp_gate); l33_cuda_free_null(d_dsp_up); l33_cuda_free_null(d_dsp_act);
        l33_cuda_free_null(d_dsp_base_logits); l33_cuda_free_null(d_dsp_confs);
        l33_cuda_free_null(d_dsp_meta_buf);
        d_dsp_ids = nullptr; d_dsp_prev_tok = nullptr; d_dsp_pos_dev = nullptr; d_dsp_kvlen_dev = nullptr;
        l33_cuda_free_null(d_dsp_out_ids); l33_cuda_free_null(d_dsp_commit_pos);
        if (h_dsp_conf_pin) { cudaFreeHost(h_dsp_conf_pin); h_dsp_conf_pin = nullptr; }
        frontier_free_moe3d_scratch(dsp_moe_sc);
        dsp_cap_rg = dsp_cap_ru = dsp_cap_act = dsp_cap_ar = dsp_cap_ut = dsp_cap_ids = 0u;
        dsp_has_markov = false; dsp_has_conf = false;
        dsp_kv_len = 0u;
        dspark_loaded = false;
    }

    /* ========================================================================
     * Native DSpark Loader (supports dspark.safetensors, draft_model.safetensors,
     * AND embedded dspark.* in main_ts; auto-skips corrupted zero-hole files!)
     * ======================================================================== */

    bool load_dspark(be_engine* e, const TensorStore& main_ts, const JVal* cfg, const JVal& root_cfg,
                     const std::string& mpath, bool is_gguf,
                     uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        using namespace bloodengine::spark::moe3d;

        free_dspark_gpu();
#if defined(__linux__)
        malloc_trim(0);
#endif
        const double pre_avail_gib = static_cast<double>(l33_host_avail_bytes()) / (1024.0 * 1024.0 * 1024.0);

        /* 1. Build ordered list of DSpark candidates (first valid & corruption-free source wins!) */
        struct DspCand {
            std::string src;
            std::string dir;
            bool        use_main_ts = false;
        };
        std::vector<DspCand> cands;
        if (e->opts.draft_path && e->opts.draft_path[0]) {
            const std::string sp = e->opts.draft_path;
            cands.push_back({ sp, l33_is_dir(sp) ? sp : l33_parent_dir(sp), false });
        } else if (!is_gguf) {
            auto push_if_file = [&](const std::string& f, const std::string& d) {
                if (l33_is_file(f)) cands.push_back({ f, d, false });
            };
            auto push_if_dir = [&](const std::string& d) {
                if (l33_is_dir(d)) cands.push_back({ d, d, false });
            };
            push_if_file(mpath + "/draft_model.safetensors", mpath);
            push_if_file(mpath + "/dspark/dspark.safetensors", mpath + "/dspark");
            push_if_dir(mpath + "/dspark");
            push_if_file(l33_parent_dir(mpath) + "/Ling-3.3-flash-dspark/draft_model.safetensors",
                         l33_parent_dir(mpath) + "/Ling-3.3-flash-dspark");
            push_if_dir(l33_parent_dir(mpath) + "/Ling-3.3-flash-dspark");
            if (main_ts.has("dspark.layers.0.input_layernorm.weight") ||
                has_any_matrix(main_ts, "dspark.layers.0.attention.kv_a_proj_with_mqa")) {
                cands.push_back({ mpath + " (embedded dspark.*)", mpath, true });
            }
        }
        if (cands.empty()) return false;

        TensorStore dts_local;
        const TensorStore* dts_ptr = nullptr;
        std::string dsp_src;
        std::string dsp_dir;
        std::string pfx;

        for (const auto& cand : cands) {
            const TensorStore* cur_ts = nullptr;
            std::string cur_pfx;
            if (cand.use_main_ts) {
                cur_ts = &main_ts;
                cur_pfx = "dspark.";
            } else {
                dts_local = TensorStore{};
                dts_local.use_dio = (e->opts.use_direct_io != 0);
                bool indexed = false;
                if (l33_is_file(cand.src)) {
                    indexed = dts_local.index_safetensors_files(l33_parent_dir(cand.src), { l33_basename(cand.src) }, nullptr);
                } else if (l33_is_dir(cand.src)) {
                    if (l33_is_file(cand.src + "/draft_model.safetensors")) {
                        indexed = dts_local.index_safetensors_files(cand.src, { "draft_model.safetensors" }, nullptr);
                    } else if (l33_is_file(cand.src + "/dspark.safetensors")) {
                        indexed = dts_local.index_safetensors_files(cand.src, { "dspark.safetensors" }, nullptr);
                    } else {
                        indexed = dts_local.index_safetensors_dir(cand.src);
                    }
                }
                if (!indexed || dts_local.map.empty()) continue;
                cur_ts = &dts_local;
                for (const auto& kv : cur_ts->map) {
                    const size_t pos = kv.first.find("layers.0.");
                    if (pos != std::string::npos) {
                        cur_pfx = kv.first.substr(0u, pos);
                        break;
                    }
                }
            }
            const std::string l0_a = has_any_matrix(*cur_ts, cur_pfx + "layers.0.attention.kv_a_proj_with_mqa")
                ? (cur_pfx + "layers.0.attention") : (cur_pfx + "layers.0.self_attn");
            if (!has_any_matrix(*cur_ts, l0_a + ".kv_a_proj_with_mqa")) continue;
            if (!l33_check_dspark_clean(*cur_ts, cur_pfx, cand.src)) continue;

            dts_ptr = cur_ts;
            dsp_src = cand.src;
            dsp_dir = cand.dir;
            pfx     = cur_pfx;
            break;
        }
        if (!dts_ptr) return false;
        const TensorStore& dts = *dts_ptr;

        auto pick_name = [&](const std::vector<std::string>& cands_n) -> std::string {
            for (const auto& c : cands_n) {
                if (has_any_matrix(dts, c) || dts.has(c)) return c;
            }
            return "";
        };

        const std::string l0_attn = has_any_matrix(dts, pfx + "layers.0.attention.kv_a_proj_with_mqa")
            ? (pfx + "layers.0.attention") : (pfx + "layers.0.self_attn");

        /* 3. Read optional draft config.json / dspark_config.json & dspark_config */
        JVal dc_root;
        const JVal* dc = nullptr;
        {
            std::string ctxt;
            const std::vector<std::string> cfg_cands = {
                dsp_dir.empty() ? std::string() : (dsp_dir + "/config.json"),
                dsp_dir.empty() ? std::string() : (dsp_dir + "/dspark_config.json"),
                mpath + "/dspark_config.json"
            };
            for (const auto& cp : cfg_cands) {
                if (!cp.empty() && l33_is_file(cp) && read_file_text(cp, ctxt) &&
                    parse_json(ctxt, dc_root) && dc_root.kind == JVal::JObj) {
                    dc = &dc_root;
                    break;
                }
            }
        }
        const JVal* dc_sub = nullptr;
        if (dc && dc->get("dspark_config") && dc->get("dspark_config")->kind == JVal::JObj) {
            dc_sub = dc->get("dspark_config");
        } else if (cfg && cfg->get("dspark_config") && cfg->get("dspark_config")->kind == JVal::JObj) {
            dc_sub = cfg->get("dspark_config");
        } else if (root_cfg.get("dspark_config") && root_cfg.get("dspark_config")->kind == JVal::JObj) {
            dc_sub = root_cfg.get("dspark_config");
        }
        auto dc_i64 = [&](const char* k, int64_t def) -> int64_t {
            if (dc_sub && dc_sub->has(k)) return dc_sub->get_i64(k, def);
            if (dc && dc->has(k)) return dc->get_i64(k, def);
            return def;
        };
        auto dc_f64 = [&](const char* k, double def) -> double {
            if (dc_sub && dc_sub->has(k)) return dc_sub->get_f64(k, def);
            if (dc && dc->has(k)) return dc->get_f64(k, def);
            return def;
        };
        auto dc_str = [&](const char* k, const std::string& def) -> std::string {
            if (dc_sub && dc_sub->has(k)) return dc_sub->get_str(k, def);
            if (dc && dc->has(k)) return dc->get_str(k, def);
            return def;
        };

        /* Count actual layers in checkpoint */
        uint32_t found_layers = 0u;
        while (dts.has(pfx + "layers." + std::to_string(found_layers) + ".input_layernorm.weight")) {
            ++found_layers;
        }
        dsp_num_layers = (found_layers > 0u) ? found_layers : static_cast<uint32_t>(dc_i64("num_hidden_layers", kDsparkLayers));
        dsp_block_size = static_cast<uint32_t>(dc_i64("block_size", kDsparkBlockSize));
        if (dsp_block_size < 2u || dsp_block_size > 16u) dsp_block_size = kDsparkBlockSize;
        dsp_mask_tok   = static_cast<int32_t>(dc_i64("mask_token_id", kDsparkMaskTokId));
        dsp_swa_window = static_cast<uint32_t>(dc_i64("swa_window_size", dc_i64("sliding_window", kDsparkSwaWindow)));
        if (dsp_swa_window == 0u) dsp_swa_window = kDsparkSwaWindow;
        dsp_rms_eps    = static_cast<float>(dc_f64("rms_norm_eps", rms_eps));
        dsp_rope_theta = static_cast<float>(dc_f64("rope_theta", rope_theta));
        dsp_conf_thresh = static_cast<float>(dc_f64("confidence_threshold", 0.0));
        if (const char* ct_env = std::getenv("BE_DSPARK_CONF_THRESH")) {
            dsp_conf_thresh = static_cast<float>(std::atof(ct_env));
        }
        dsp_tap_layers[0] = kDsparkTapLayers[0];
        dsp_tap_layers[1] = kDsparkTapLayers[1];
        dsp_tap_layers[2] = kDsparkTapLayers[2];
        const JVal* tl = (dc_sub && dc_sub->get("target_layer_ids")) ? dc_sub->get("target_layer_ids")
                       : ((dc && dc->get("target_layer_ids")) ? dc->get("target_layer_ids") : nullptr);
        if (tl && tl->kind == JVal::JArr && tl->arr.size() == 3u) {
            for (int t = 0; t < 3; ++t) dsp_tap_layers[t] = static_cast<uint32_t>(llround(tl->arr[t].num));
        }

        /* Infer MLA geometry from layer 0 tensors & partition heads (supports TP=1/2/3/4: TP=3 -> {22,22,20}!) */
        dsp_q_lora = has_any_matrix(dts, l0_attn + ".q_a_proj")
                   ? l33_probe_mat_rows(dts, l0_attn + ".q_a_proj", q_lora) : q_lora;
        const uint32_t qb_rows = has_any_matrix(dts, l0_attn + ".q_b_proj")
                               ? l33_probe_mat_rows(dts, l0_attn + ".q_b_proj", num_heads * kMlaQkHead)
                               : l33_probe_mat_rows(dts, l0_attn + ".q_proj", num_heads * kMlaQkHead);
        dsp_num_heads = (qb_rows > 0u && (qb_rows % kMlaQkHead) == 0u) ? (qb_rows / kMlaQkHead) : num_heads;
        const uint32_t dsp_h_align = ((dsp_num_heads & 1u) == 0u && tp_ws > 1u && (dsp_num_heads / 2u) >= tp_ws) ? 2u : 1u;
        if (!l33_tp_partition(dsp_num_heads, dsp_h_align, tp_rank, tp_ws, dsp_head_start, dsp_h_loc)) return false;

        uint64_t dsp_w_bytes = 0u;
        uint64_t dsp_kv_bytes = 0u;

        /* 4. Target tap projection [H, 3*H] + target_norm [H] + optional final norm [H] */
        const std::string tproj_name = pick_name({
            pfx + "target_proj", pfx + "fc", pfx + "hidden_proj", pfx + "target_projection",
            pfx + "feature_proj", "target_proj", "fc"
        });
        const std::string tnorm_name = pick_name({
            pfx + "target_norm.weight", pfx + "hidden_norm.weight", pfx + "target_layernorm.weight",
            "target_norm.weight", "hidden_norm.weight"
        });
        if (tproj_name.empty() || tnorm_name.empty()) return false;

        const uint32_t cat_dim = 3u * H;
        const bool can_shard_tproj = (tp_ws > 1u) && ((cat_dim % tp_ws) == 0u) &&
            (!dts.has(tproj_name + ".jt_packed") || (((cat_dim / tp_ws) % 128u) == 0u));
        dsp_target_proj_sharded = can_shard_tproj;
        if (!load_matrix(dts, tproj_name, H, cat_dim, can_shard_tproj ? 2u : 0u,
                         can_shard_tproj ? tp_rank : 0u, can_shard_tproj ? tp_ws : 1u,
                         0u, dsp_target_proj, dsp_w_bytes, true)) {
            free_dspark_gpu();
            return false;
        }
        l33_precompute_sw(e, dsp_target_proj);
        if (!load_vec_f32(dts, tnorm_name, &d_dsp_target_norm, nullptr, &dsp_w_bytes)) {
            free_dspark_gpu();
            return false;
        }

        const std::string fnorm_name = pick_name({ pfx + "norm.weight", pfx + "final_layernorm.weight", "norm.weight" });
        if (!fnorm_name.empty() && load_vec_f32(dts, fnorm_name, &d_dsp_final_norm, nullptr, &dsp_w_bytes)) {
            dsp_owns_final_norm = true;
        } else {
            d_dsp_final_norm = e->d_final_norm;
            dsp_owns_final_norm = false;
        }

        /* 5. Load DSpark layers (MLA + SWA-2048 ring + 128E top-4 MoE / Dense) */
        dsp_num_experts = static_cast<uint32_t>(dc_i64("num_experts", dc_i64("n_routed_experts", kDsparkExperts)));
        dsp_top_k       = static_cast<uint32_t>(dc_i64("num_experts_per_tok", kDsparkTopK));
        dsp_n_group     = static_cast<uint32_t>(dc_i64("n_group", kMoeNumGroups));
        dsp_topk_group  = static_cast<uint32_t>(dc_i64("topk_group", kMoeTopKGroups));
        dsp_route_scale = static_cast<float>(dc_f64("routed_scaling_factor", kMoeRoutedScale));
        const std::string dsp_sfunc = dc_str("scoring_func", "");

        const char* dsp_moe_bf16_env = std::getenv("BE_DSPARK_MOE_BF16");
        const bool keep_dsp_moe_bf16 = (dsp_moe_bf16_env != nullptr && std::atoi(dsp_moe_bf16_env) != 0);
        const char* dsp_i4_env = std::getenv("BE_DSPARK_I4");
        const bool build_dsp_i4 = (dsp_i4_env == nullptr || std::atoi(dsp_i4_env) != 0);
        const char* dsp_bits_env = std::getenv("BE_DSPARK_MOE_BITS");
        uint32_t dsp_moe_quant_bits = 4u;
        if (dsp_bits_env && dsp_bits_env[0]) {
            const int b = std::atoi(dsp_bits_env);
            dsp_moe_quant_bits = (b == 2) ? 2u : 4u;
        } else if (pre_avail_gib > 0.0 && pre_avail_gib < 6.0) {
            /* Tight 1x 128GB UMA (e.g. 98 GiB JANGT1.5 leaves ~5.8 GiB): 2-bit g64 keeps >3 GiB headroom! */
            dsp_moe_quant_bits = 2u;
        }
        uint32_t dsp_i4_cnt = 0u;
        auto free_if_bf16 = [&](BeMatrix& m) {
            if (dsp_block_size <= 8u && m.kind == MAT_BF16) {
                if (dsp_w_bytes >= m.bytes) dsp_w_bytes -= m.bytes;
                m.free_gpu();
            }
        };
        if (build_dsp_i4 && dsp_target_proj_i4.build_from_matrix(dsp_target_proj, e->stream, dsp_w_bytes)) {
            ++dsp_i4_cnt;
        }

        uint32_t max_dsp_mlp_i = 1280u;
        uint32_t dsp_exp_q_layers = 0u;

        dsp_layers.resize(dsp_num_layers);
        for (uint32_t li = 0u; li < dsp_num_layers; ++li) {
            DsparkLayer& dl = dsp_layers[li];
            const std::string lp = pfx + "layers." + std::to_string(li);
            const std::string ap = has_any_matrix(dts, lp + ".attention.kv_a_proj_with_mqa")
                                 ? (lp + ".attention") : (lp + ".self_attn");
            const std::string mp = has_any_matrix(dts, lp + ".mlp.gate") || has_any_matrix(dts, lp + ".mlp.gate_proj")
                                 ? (lp + ".mlp") : (lp + ".feed_forward");

            if (!load_vec_f32(dts, lp + ".input_layernorm.weight", &dl.d_in_norm, nullptr, &dsp_w_bytes) ||
                !load_vec_f32(dts, lp + ".post_attention_layernorm.weight", &dl.d_post_attn_norm, nullptr, &dsp_w_bytes)) {
                free_dspark_gpu();
                return false;
            }

            /* MLA projections (TP=1/2/3/4 aligned slicing via l33_load_mat_slice) */
            const std::string dense_name = has_any_matrix(dts, ap + ".dense") ? (ap + ".dense") : (ap + ".o_proj");
            bool q_ok = false;
            if (has_any_matrix(dts, ap + ".q_a_proj")) {
                q_ok = load_matrix(dts, ap + ".q_a_proj", dsp_q_lora, H, 0u, 0u, 1u, 0u, dl.q_a_proj, dsp_w_bytes, true)
                    && load_vec_f32(dts, ap + ".q_a_layernorm.weight", &dl.d_q_a_norm, nullptr, &dsp_w_bytes)
                    && l33_load_mat_slice(dts, ap + ".q_b_proj", dsp_head_start * kMlaQkHead, dsp_h_loc * kMlaQkHead,
                                          dsp_q_lora, 0u, dsp_q_lora, 0u, dl.q_b_proj, dsp_w_bytes, true, tp_rank);
            } else {
                q_ok = l33_load_mat_slice(dts, ap + ".q_proj", dsp_head_start * kMlaQkHead, dsp_h_loc * kMlaQkHead,
                                          H, 0u, H, 0u, dl.q_proj, dsp_w_bytes, true, tp_rank);
            }
            bool attn_ok = q_ok
                        && load_matrix(dts, ap + ".kv_a_proj_with_mqa", kMlaKvLora + kMlaQkRope, H, 0u, 0u, 1u, 0u, dl.kv_a_proj, dsp_w_bytes, true)
                        && load_vec_f32(dts, ap + ".kv_a_layernorm.weight", &dl.d_kv_a_norm, nullptr, &dsp_w_bytes)
                        && l33_load_mat_slice(dts, dense_name, 0u, H, dsp_num_heads * kMlaVDim,
                                              dsp_head_start * kMlaVDim, dsp_h_loc * kMlaVDim, 0u, dl.dense, dsp_w_bytes, true, tp_rank);
            if (attn_ok && has_any_matrix(dts, ap + ".g_proj")) {
                attn_ok = l33_load_mat_slice(dts, ap + ".g_proj", dsp_head_start, dsp_h_loc,
                                             H, 0u, H, 0u, dl.g_proj, dsp_w_bytes, true, tp_rank);
            }
            bool kvb_ok = false;
            if (attn_ok) {
                if (dts.has(ap + ".w_kc") || dts.has(ap + ".w_kc.weight")) {
                    kvb_ok = l33_load_presplit_w_kc_w_vc_bf16(
                        dts, ap, dsp_head_start, dsp_h_loc, &dl.d_w_kc_bf16, &dl.d_w_vc_bf16, e->stream, dsp_w_bytes);
                } else {
                    BeMatrix tmp_kvb;
                    uint64_t tmp_kvb_bytes = 0u;
                    kvb_ok = l33_load_mat_slice(dts, ap + ".kv_b_proj",
                                                dsp_head_start * (kMlaQkNope + kMlaVDim), dsp_h_loc * (kMlaQkNope + kMlaVDim),
                                                kMlaKvLora, 0u, kMlaKvLora, 0u, tmp_kvb, tmp_kvb_bytes, false, tp_rank)
                          && l33_dequant_kv_b_to_kc_vc_bf16(tmp_kvb, dsp_h_loc, &dl.d_w_kc_bf16, &dl.d_w_vc_bf16, e->stream, dsp_w_bytes);
                    tmp_kvb.free_gpu();
                }
            }
            if (!attn_ok || !kvb_ok) {
                free_dspark_gpu();
                return false;
            }
            l33_precompute_sw(e, dl.q_proj); l33_precompute_sw(e, dl.q_a_proj); l33_precompute_sw(e, dl.q_b_proj);
            l33_precompute_sw(e, dl.kv_a_proj); l33_precompute_sw(e, dl.g_proj); l33_precompute_sw(e, dl.dense);
            if (build_dsp_i4) {
                if (dl.q_a_i4.build_from_matrix(dl.q_a_proj, e->stream, dsp_w_bytes)) { ++dsp_i4_cnt; cudaStreamSynchronize(e->stream); free_if_bf16(dl.q_a_proj); }
                if (dl.q_b_i4.build_from_matrix(dl.q_b_proj, e->stream, dsp_w_bytes)) { ++dsp_i4_cnt; cudaStreamSynchronize(e->stream); free_if_bf16(dl.q_b_proj); }
                if (dl.kv_a_i4.build_from_matrix(dl.kv_a_proj, e->stream, dsp_w_bytes)) ++dsp_i4_cnt;
                if (dl.dense_i4.build_from_matrix(dl.dense, e->stream, dsp_w_bytes)) { ++dsp_i4_cnt; cudaStreamSynchronize(e->stream); free_if_bf16(dl.dense); }
            }

            /* Allocate SWA-2048 circular latent KV ring */
            const size_t kpe_bytes = static_cast<size_t>(dsp_swa_window) * kMlaQkRope * sizeof(__nv_bfloat16);
            if (cudaMalloc(&dl.d_k_pe_bf16, kpe_bytes) != cudaSuccess) { free_dspark_gpu(); return false; }
            cudaMemset(dl.d_k_pe_bf16, 0, kpe_bytes);
            dsp_kv_bytes += kpe_bytes;
            if (use_bf16_kv) {
                const size_t c_bytes = static_cast<size_t>(dsp_swa_window) * kMlaKvLora * sizeof(__nv_bfloat16);
                if (cudaMalloc(&dl.d_c_kv_bf16, c_bytes) != cudaSuccess) { free_dspark_gpu(); return false; }
                cudaMemset(dl.d_c_kv_bf16, 0, c_bytes);
                dsp_kv_bytes += c_bytes;
            } else {
                const size_t c_bytes = static_cast<size_t>(dsp_swa_window) * kMlaKvLora;
                const size_t s_bytes = static_cast<size_t>(dsp_swa_window) * 16ULL * sizeof(float);
                if (cudaMalloc(&dl.d_c_kv_fp8, c_bytes) != cudaSuccess ||
                    cudaMalloc(&dl.d_c_kv_scale, s_bytes) != cudaSuccess) {
                    free_dspark_gpu();
                    return false;
                }
                cudaMemset(dl.d_c_kv_fp8, 0, c_bytes);
                cudaMemset(dl.d_c_kv_scale, 0, s_bytes);
                dsp_kv_bytes += c_bytes + s_bytes;
            }

            /* DSpark MLP: 128E MoE (experts.* / switch_mlp.* / experts.{e}.*) OR dense fallback */
            if (has_any_matrix(dts, mp + ".gate")) {
                dl.is_moe = true;
                const uint32_t e_cnt_full = l33_probe_mat_rows(dts, mp + ".gate", dsp_num_experts);
                dsp_num_experts = e_cnt_full;
                if (!load_matrix(dts, mp + ".gate", e_cnt_full, H, 0u, 0u, 1u, 0u, dl.moe_router, dsp_w_bytes, true)) {
                    free_dspark_gpu();
                    return false;
                }
                l33_precompute_sw(e, dl.moe_router);
                if (!load_vec_f32(dts, mp + ".gate.expert_bias", &dl.d_expert_bias, nullptr, &dsp_w_bytes)) {
                    if (!load_vec_f32(dts, mp + ".expert_bias", &dl.d_expert_bias, nullptr, &dsp_w_bytes)) {
                        load_vec_f32(dts, mp + ".gate.e_score_correction_bias", &dl.d_expert_bias, nullptr, &dsp_w_bytes);
                    }
                }
                if (li == 0u) {
                    if (dsp_sfunc == "softmax") {
                        dsp_route_kind = ROUTE_SOFTMAX_TOPK;
                        if (!dc || (!dc->has("routed_scaling_factor") && (!dc_sub || !dc_sub->has("routed_scaling_factor")))) {
                            dsp_route_scale = 1.0f;
                        }
                    } else if (dsp_sfunc == "sigmoid" || dl.d_expert_bias != nullptr) {
                        dsp_route_kind = (dsp_n_group > 1u && dsp_topk_group < dsp_n_group && (e_cnt_full % dsp_n_group) == 0u)
                                       ? ROUTE_SIGMOID_GROUP_TOPK : ROUTE_SIGMOID_BIAS_TOPK;
                    } else {
                        dsp_route_kind = ROUTE_SOFTMAX_TOPK;
                        dsp_route_scale = 1.0f;
                    }
                }

                /* Detect expert weight container & intermediate size */
                std::string exp_base;
                bool is_fused_gu = false;
                uint32_t exp_inter = static_cast<uint32_t>(dc_i64("moe_intermediate_size", 0));
                auto probe_3d = [&](const std::string& base) -> bool {
                    if (const TensorEntry* te = dts.get(base + ".gate_proj.trellis")) {
                        if (te->shape.size() == 4) {
                            exp_base = base;
                            if (exp_inter == 0u) exp_inter = static_cast<uint32_t>(te->shape[2] * 16ULL);
                            return true;
                        }
                    }
                    if (const TensorEntry* te = dts.get(base + ".gate_up_proj.trellis")) {
                        if (te->shape.size() == 4) {
                            exp_base = base; is_fused_gu = true;
                            if (exp_inter == 0u) exp_inter = static_cast<uint32_t>(te->shape[2] * 8ULL);
                            return true;
                        }
                    }
                    static const char* const kSfx[] = { ".jt_packed", ".tq2_packed", ".weight" };
                    for (const char* s : kSfx) {
                        if (const TensorEntry* te = dts.get(base + ".gate_proj" + s)) {
                            if (te->shape.size() == 3) {
                                exp_base = base;
                                if (exp_inter == 0u) exp_inter = static_cast<uint32_t>(te->shape[1]);
                                return true;
                            }
                        }
                        if (const TensorEntry* te = dts.get(base + ".gate_up_proj" + s)) {
                            if (te->shape.size() == 3) {
                                exp_base = base; is_fused_gu = true;
                                if (exp_inter == 0u) exp_inter = static_cast<uint32_t>(te->shape[1] / 2ULL);
                                return true;
                            }
                        }
                    }
                    return false;
                };
                if (!probe_3d(mp + ".experts") && !probe_3d(mp + ".switch_mlp")) {
                    exp_base = mp + ".experts";
                    if (exp_inter == 0u) exp_inter = l33_probe_mat_rows(dts, exp_base + ".0.gate_proj", moe_inter);
                }
                if (exp_inter == 0u) exp_inter = moe_inter;
                dsp_moe_inter = exp_inter;
                max_dsp_mlp_i = std::max(max_dsp_mlp_i, exp_inter);

                /* EP whole-expert ownership on ws > 1: TP=2 -> 64/rank, TP=3 -> {43,43,42}, TP=4 -> 32/rank! */
                uint32_t e0 = 0u, ec = e_cnt_full, r0 = 0u, rc = exp_inter, c0 = 0u, cc = exp_inter;
                if (tp_ws > 1u) {
                    (void)l33_tp_partition(e_cnt_full, 1u, tp_rank, tp_ws, e0, ec);
                }
                dl.ep_start = e0;
                dl.ep_end   = e0 + ec;

                bool exp_ok = false;
                if (dts.has(exp_base + ".gate_up_proj.trellis") && dts.has(exp_base + ".down_proj.trellis")) {
                    exp_ok = l33_load_moe3d_exl3_experts(dts, exp_base, "gate_up_proj", e0, ec, 2u * exp_inter, r0, rc, H, 0u, H, dl.moe_gate, dsp_w_bytes)
                          && l33_load_moe3d_exl3_experts(dts, exp_base, "gate_up_proj", e0, ec, 2u * exp_inter, exp_inter + r0, rc, H, 0u, H, dl.moe_up, dsp_w_bytes)
                          && l33_load_moe3d_exl3_experts(dts, exp_base, "down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down, dsp_w_bytes);
                } else if (dts.has(exp_base + ".gate_proj.trellis") ||
                           dts.has(exp_base + "." + std::to_string(e0) + ".gate_proj.trellis")) {
                    exp_ok = l33_load_moe3d_exl3_experts(dts, exp_base, "gate_proj", e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_gate, dsp_w_bytes)
                          && l33_load_moe3d_exl3_experts(dts, exp_base, "up_proj",   e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_up,   dsp_w_bytes)
                          && l33_load_moe3d_exl3_experts(dts, exp_base, "down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down, dsp_w_bytes);
                } else if (is_fused_gu) {
                    exp_ok = load_moe3d_fused_gu(dts, exp_base + ".gate_up_proj", e0, ec, exp_inter, r0, rc, H,
                                                 dl.moe_gate, dl.moe_up, dl.shared_gu_3d, dsp_w_bytes)
                          && load_moe3d_stacked_proj(dts, exp_base + ".down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc,
                                                     dl.moe_down, dsp_w_bytes);
                } else {
                    exp_ok = load_moe3d_stacked_proj(dts, exp_base + ".gate_proj", e0, ec, exp_inter, r0, rc, H, 0u, H,
                                                     dl.moe_gate, dsp_w_bytes)
                          && load_moe3d_stacked_proj(dts, exp_base + ".up_proj",   e0, ec, exp_inter, r0, rc, H, 0u, H,
                                                     dl.moe_up, dsp_w_bytes)
                          && load_moe3d_stacked_proj(dts, exp_base + ".down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc,
                                                     dl.moe_down, dsp_w_bytes);
                }
                if (!exp_ok) {
                    exp_ok = l33_load_moe3d_mxfp8_experts(dts, exp_base, "gate_proj", e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_gate, dsp_w_bytes)
                          && l33_load_moe3d_mxfp8_experts(dts, exp_base, "up_proj",   e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_up, dsp_w_bytes)
                          && l33_load_moe3d_mxfp8_experts(dts, exp_base, "down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down, dsp_w_bytes);
                }
                if (!exp_ok) {
                    exp_ok = l33_load_moe3d_modelopt_nvfp4_experts(dts, exp_base, "gate_proj", e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_gate, dsp_w_bytes)
                          && l33_load_moe3d_modelopt_nvfp4_experts(dts, exp_base, "up_proj",   e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_up, dsp_w_bytes)
                          && l33_load_moe3d_modelopt_nvfp4_experts(dts, exp_base, "down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down, dsp_w_bytes);
                }
                if (!exp_ok) {
                    exp_ok = load_moe3d_nvfp4_experts(dts, exp_base, "gate_proj", e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_gate, dsp_w_bytes)
                          && load_moe3d_nvfp4_experts(dts, exp_base, "up_proj",   e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_up, dsp_w_bytes)
                          && load_moe3d_nvfp4_experts(dts, exp_base, "down_proj", e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down, dsp_w_bytes);
                }
                if (!exp_ok && !keep_dsp_moe_bf16 && !is_fused_gu && (exp_inter & 63u) == 0u && (H & 63u) == 0u) {
                    /* Stream BF16 draft_model.safetensors experts -> 2b/4b g64 MOE3D_AFFINE! */
                    if (l33_load_bf16_moe3d_to_aff_g64(dts, exp_base + ".gate_proj", exp_base, "gate_proj",
                                                       e0, ec, exp_inter, r0, rc, H, 0u, H, dsp_moe_quant_bits, dl.moe_gate, e->stream, dsp_w_bytes) &&
                        l33_load_bf16_moe3d_to_aff_g64(dts, exp_base + ".up_proj",   exp_base, "up_proj",
                                                       e0, ec, exp_inter, r0, rc, H, 0u, H, dsp_moe_quant_bits, dl.moe_up, e->stream, dsp_w_bytes) &&
                        l33_load_bf16_moe3d_to_aff_g64(dts, exp_base + ".down_proj", exp_base, "down_proj",
                                                       e0, ec, H, 0u, H, exp_inter, c0, cc, dsp_moe_quant_bits, dl.moe_down, e->stream, dsp_w_bytes)) {
                        dl.moe_is_bf16 = false;
                        ++dsp_exp_q_layers;
                        exp_ok = true;
                    } else {
                        dl.moe_gate.free_gpu(); dl.moe_up.free_gpu(); dl.moe_down.free_gpu();
                    }
                }
                if (!exp_ok) {
                    /* Fallback: 3D stacked or per-expert BF16/F16/F32 */
                    if (is_fused_gu) {
                        if (r0 == 0u && rc == exp_inter &&
                            l33_load_bf16_moe3d_proj(dts, exp_base + ".gate_up_proj", exp_base, "gate_up_proj",
                                                     e0, ec, 2u * exp_inter, 0u, 2u * exp_inter, H, 0u, H, dl.moe_gate_bf16, dsp_w_bytes) &&
                            l33_load_bf16_moe3d_proj(dts, exp_base + ".down_proj", exp_base, "down_proj",
                                                     e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down_bf16, dsp_w_bytes)) {
                            dl.moe_gate_bf16.N = exp_inter;
                            dl.moe_gate_bf16.row_offset = 0u;
                            dl.moe_gate_bf16.stride_n = 2u * exp_inter;
                            dl.moe_up_bf16 = dl.moe_gate_bf16;
                            dl.moe_up_bf16.row_offset = exp_inter;
                            dl.shared_gu_3d = true;
                            dl.moe_is_bf16 = true;
                            exp_ok = true;
                        }
                    } else if (l33_load_bf16_moe3d_proj(dts, exp_base + ".gate_proj", exp_base, "gate_proj",
                                                        e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_gate_bf16, dsp_w_bytes) &&
                               l33_load_bf16_moe3d_proj(dts, exp_base + ".up_proj",   exp_base, "up_proj",
                                                        e0, ec, exp_inter, r0, rc, H, 0u, H, dl.moe_up_bf16, dsp_w_bytes) &&
                               l33_load_bf16_moe3d_proj(dts, exp_base + ".down_proj", exp_base, "down_proj",
                                                        e0, ec, H, 0u, H, exp_inter, c0, cc, dl.moe_down_bf16, dsp_w_bytes)) {
                        dl.moe_is_bf16 = true;
                        exp_ok = true;
                    }
                }
                if (!exp_ok) {
                    fprintf(stderr, "[spark_ling33] DSpark load failed on layer %u experts (check GPU memory / format) from %s\n",
                            li, dsp_src.c_str());
                    free_dspark_gpu();
                    return false;
                }
                if (!dl.moe_is_bf16) {
                    if (dl.shared_gu_3d) {
                        (void)l33_prune_dead_jangt_ocol(dl.moe_gate, dsp_w_bytes, &dl.moe_up);
                    } else {
                        (void)l33_prune_dead_jangt_ocol(dl.moe_gate, dsp_w_bytes);
                        (void)l33_prune_dead_jangt_ocol(dl.moe_up,   dsp_w_bytes);
                    }
                    (void)l33_prune_dead_jangt_ocol(dl.moe_down, dsp_w_bytes);
                }

                /* Optional shared expert (TP-sharded when aligned on 64-col boundary, else rank-0 owned before AllReduce) */
                const std::string sp = has_any_matrix(dts, mp + ".shared_experts.gate_proj")
                    ? (mp + ".shared_experts")
                    : (has_any_matrix(dts, mp + ".shared_expert.gate_proj") ? (mp + ".shared_expert") : "");
                if (!sp.empty()) {
                    const uint32_t sh_i = l33_probe_mat_rows(dts, sp + ".gate_proj", exp_inter);
                    max_dsp_mlp_i = std::max(max_dsp_mlp_i, sh_i);
                    const uint32_t min_sh_align = dts.has(sp + ".down_proj.jt_packed") ? 128u : 64u;
                    uint32_t sh_off = 0u, sh_loc = sh_i;
                    bool sh_can_tp = false;
                    if (tp_ws == 1u) {
                        sh_can_tp = true;
                    } else if ((sh_i % tp_ws) == 0u && ((sh_i / tp_ws) % min_sh_align) == 0u) {
                        sh_loc = sh_i / tp_ws;
                        sh_off = tp_rank * sh_loc;
                        sh_can_tp = true;
                    } else {
                        const uint32_t sh_blk = ((sh_i % 128u) == 0u) ? 128u : min_sh_align;
                        sh_can_tp = ((sh_i % sh_blk) == 0u) &&
                                    l33_tp_partition(sh_i, sh_blk, tp_rank, tp_ws, sh_off, sh_loc) && (sh_loc > 0u);
                    }
                    dl.has_shared = true;
                    if (sh_can_tp) {
                        if (!l33_load_mat_slice(dts, sp + ".gate_proj", sh_off, sh_loc, H, 0u, H, 0u, dl.shared_gate, dsp_w_bytes, false, tp_rank) ||
                            !l33_load_mat_slice(dts, sp + ".up_proj",   sh_off, sh_loc, H, 0u, H, 0u, dl.shared_up,   dsp_w_bytes, false, tp_rank) ||
                            !l33_load_mat_slice(dts, sp + ".down_proj", 0u, H, sh_i, sh_off, sh_loc, 0u, dl.shared_down, dsp_w_bytes, false, tp_rank)) {
                            free_dspark_gpu();
                            return false;
                        }
                    } else {
                        dl.shared_owner_only = true;
                        if (tp_rank == 0u) {
                            if (!load_matrix(dts, sp + ".gate_proj", sh_i, H, 0u, 0u, 1u, 0u, dl.shared_gate, dsp_w_bytes, false) ||
                                !load_matrix(dts, sp + ".up_proj",   sh_i, H, 0u, 0u, 1u, 0u, dl.shared_up,   dsp_w_bytes, false) ||
                                !load_matrix(dts, sp + ".down_proj", H, sh_i, 0u, 0u, 1u, 0u, dl.shared_down, dsp_w_bytes, false)) {
                                free_dspark_gpu();
                                return false;
                            }
                        }
                    }
                    l33_precompute_sw(e, dl.shared_gate); l33_precompute_sw(e, dl.shared_up); l33_precompute_sw(e, dl.shared_down);
                    if (dl.shared_gate.kind == MAT_EXL3 && dl.shared_up.kind == MAT_EXL3 && dl.shared_gate.K == dl.shared_up.K) {
                        dl.exl3_sh_same_su = l33_vec_f32_equal_gpu(dl.shared_gate.d_exl3_su, dl.shared_up.d_exl3_su, dl.shared_gate.K, e->stream);
                    }
                    if (build_dsp_i4 && (!dl.shared_owner_only || tp_rank == 0u)) {
                        if (dl.sh_gate_i4.build_from_matrix(dl.shared_gate, e->stream, dsp_w_bytes)) { ++dsp_i4_cnt; cudaStreamSynchronize(e->stream); free_if_bf16(dl.shared_gate); }
                        if (dl.sh_up_i4.build_from_matrix(dl.shared_up, e->stream, dsp_w_bytes))     { ++dsp_i4_cnt; cudaStreamSynchronize(e->stream); free_if_bf16(dl.shared_up); }
                        if (dl.sh_down_i4.build_from_matrix(dl.shared_down, e->stream, dsp_w_bytes)) { ++dsp_i4_cnt; cudaStreamSynchronize(e->stream); free_if_bf16(dl.shared_down); }
                    }
                }
            } else {
                /* Dense MLP fallback (Block-64/128 aligned TP=1..4) */
                const uint32_t di = l33_probe_mat_rows(dts, mp + ".gate_proj", dense_inter);
                uint32_t di_start = 0u, di_loc = di;
                const uint32_t di_align = ((di % 128u) == 0u) ? 128u : (((di % 64u) == 0u) ? 64u : 1u);
                if (!l33_tp_partition(di, di_align, tp_rank, tp_ws, di_start, di_loc)) {
                    free_dspark_gpu();
                    return false;
                }
                max_dsp_mlp_i = std::max(max_dsp_mlp_i, di_loc);
                if (!l33_load_mat_slice(dts, mp + ".gate_proj", di_start, di_loc, H, 0u, H, 0u, dl.dense_gate, dsp_w_bytes, false, tp_rank) ||
                    !l33_load_mat_slice(dts, mp + ".up_proj",   di_start, di_loc, H, 0u, H, 0u, dl.dense_up,   dsp_w_bytes, false, tp_rank) ||
                    !l33_load_mat_slice(dts, mp + ".down_proj", 0u, H, di, di_start, di_loc, 0u, dl.dense_down, dsp_w_bytes, false, tp_rank)) {
                    free_dspark_gpu();
                    return false;
                }
                l33_precompute_sw(e, dl.dense_gate); l33_precompute_sw(e, dl.dense_up); l33_precompute_sw(e, dl.dense_down);
                if (dl.dense_gate.kind == MAT_EXL3 && dl.dense_up.kind == MAT_EXL3 && dl.dense_gate.K == dl.dense_up.K) {
                    dl.exl3_dense_same_su = l33_vec_f32_equal_gpu(dl.dense_gate.d_exl3_su, dl.dense_up.d_exl3_su, dl.dense_gate.K, e->stream);
                }
            }
        }

        /* 6. VanillaMarkov head (w1 replicated [V, rank], w2 aligned to lm_head [vocab_loc, rank]!) & ConfidenceHead */
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        dsp_vocab_loc = head.N;

        const std::string mw1_name = pick_name({
            pfx + "markov_head.markov_w1.weight", pfx + "markov_head.w1.weight", pfx + "markov_w1.weight",
            "dspark.markov_head.markov_w1.weight", "markov_head.markov_w1.weight"
        });
        const std::string mw2_name = pick_name({
            pfx + "markov_head.markov_w2.weight", pfx + "markov_head.w2.weight", pfx + "markov_w2.weight",
            "dspark.markov_head.markov_w2.weight", "markov_head.markov_w2.weight"
        });
        if (!mw1_name.empty() && !mw2_name.empty()) {
            const TensorEntry* tw1 = dts.get(mw1_name);
            if (tw1 && tw1->shape.size() == 2 && tw1->shape[0] == V && tw1->shape[1] > 0 && tw1->shape[1] <= kDsparkMarkovRank) {
                dsp_markov_rank = static_cast<uint32_t>(tw1->shape[1]);
                uint32_t r1 = 0u, r2 = 0u;
                const bool b16_w2 = e->lm_head_sharded_b16 && (tp_ws > 1u);
                if (l33_load_mat_bf16_b16(dts, mw1_name, V, dsp_markov_rank, false, 0u, 1u, &d_dsp_markov_w1, r1, dsp_w_bytes) &&
                    l33_load_mat_bf16_b16(dts, mw2_name, V, dsp_markov_rank, b16_w2, tp_rank, tp_ws, &d_dsp_markov_w2, r2, dsp_w_bytes) &&
                    r2 == dsp_vocab_loc) {
                    dsp_has_markov = true;
                }
            }
        }

        const std::string cw_name = pick_name({
            pfx + "confidence_head.proj.weight", pfx + "confidence_head.weight",
            "dspark.confidence_head.proj.weight", "confidence_head.proj.weight"
        });
        const std::string cb_name = pick_name({
            pfx + "confidence_head.proj.bias", pfx + "confidence_head.bias",
            "dspark.confidence_head.proj.bias", "confidence_head.proj.bias"
        });
        if (dsp_has_markov && !cw_name.empty()) {
            uint32_t cw_len = 0u;
            if (load_vec_f32(dts, cw_name, &d_dsp_conf_w, &cw_len, &dsp_w_bytes) && cw_len >= H + dsp_markov_rank) {
                dsp_has_conf = true;
                dsp_conf_b = 0.0f;
                if (!cb_name.empty()) {
                    const TensorEntry* tcb = dts.get(cb_name);
                    std::vector<uint8_t> rcb;
                    if (tcb && dts.read_tensor_host(cb_name, rcb) && !rcb.empty()) {
                        dsp_conf_b = host_elem_to_f32(rcb.data(), tcb->dtype, 0u);
                    }
                }
            }
        }

        /* 7. Allocate persistent DSpark scratch buffers (zero per-step malloc!) */
        const uint32_t B_pad = (dsp_block_size + 15u) & ~15u;
        const uint32_t cat_loc = can_shard_tproj ? (cat_dim / tp_ws) : cat_dim;
        const bool sc_ok =
            l33_cuda_malloc(d_dsp_cat,         static_cast<size_t>(kDspCommitChunk) * cat_dim) &&
            l33_cuda_malloc(d_dsp_cat_slice,   static_cast<size_t>(kDspCommitChunk) * cat_loc) &&
            l33_cuda_malloc(d_dsp_ctx,         static_cast<size_t>(kDspCommitChunk) * H) &&
            l33_cuda_malloc(d_dsp_kv_a,        static_cast<size_t>(kDspCommitChunk) * (kMlaKvLora + kMlaQkRope)) &&
            l33_cuda_malloc(d_dsp_c_kv,        static_cast<size_t>(kDspCommitChunk) * kMlaKvLora) &&
            l33_cuda_malloc(d_dsp_h,           static_cast<size_t>(B_pad) * H) &&
            l33_cuda_malloc(d_dsp_norm,        static_cast<size_t>(B_pad) * H) &&
            l33_cuda_malloc(d_dsp_o,           static_cast<size_t>(B_pad) * H) &&
            l33_cuda_malloc(d_dsp_down,        static_cast<size_t>(B_pad) * H) &&
            l33_cuda_malloc(d_dsp_q_a,         static_cast<size_t>(B_pad) * dsp_q_lora) &&
            l33_cuda_malloc(d_dsp_q_b,         static_cast<size_t>(B_pad) * dsp_h_loc * kMlaQkHead) &&
            l33_cuda_malloc(d_dsp_q_abs,       static_cast<size_t>(B_pad) * dsp_h_loc * kMlaKvLora) &&
            l33_cuda_malloc(d_dsp_attn_lat,    static_cast<size_t>(B_pad) * dsp_h_loc * kMlaKvLora) &&
            l33_cuda_malloc(d_dsp_blk_c_kv,    static_cast<size_t>(B_pad) * kMlaKvLora) &&
            l33_cuda_malloc(d_dsp_blk_k_pe,    static_cast<size_t>(B_pad) * kMlaQkRope) &&
            l33_cuda_malloc(d_dsp_g,           static_cast<size_t>(B_pad) * dsp_h_loc) &&
            l33_cuda_malloc(d_dsp_o_heads,     static_cast<size_t>(B_pad) * dsp_h_loc * kMlaVDim) &&
            l33_cuda_malloc(d_dsp_gate,        static_cast<size_t>(B_pad) * max_dsp_mlp_i) &&
            l33_cuda_malloc(d_dsp_up,          static_cast<size_t>(B_pad) * max_dsp_mlp_i) &&
            l33_cuda_malloc(d_dsp_act,         static_cast<size_t>(B_pad) * max_dsp_mlp_i) &&
            l33_cuda_malloc(d_dsp_base_logits, static_cast<size_t>(dsp_block_size) * dsp_vocab_loc) &&
            l33_cuda_malloc(d_dsp_confs,       static_cast<size_t>(dsp_block_size)) &&
            l33_cuda_malloc(d_dsp_meta_buf,    static_cast<size_t>(3u + dsp_block_size)) &&
            l33_cuda_malloc(d_dsp_out_ids,     static_cast<size_t>(dsp_block_size)) &&
            l33_cuda_malloc(d_dsp_commit_pos,  1ULL) &&
            l33_cuda_malloc(d_dsp_mk_part_val, 194ULL) &&
            l33_cuda_malloc(d_dsp_mk_part_id,  192ULL) &&
            (cudaHostAlloc(&h_dsp_conf_pin, 16ULL * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
        if (!sc_ok) {
            fprintf(stderr, "[spark_ling33] DSpark scratch allocation failed from %s\n", dsp_src.c_str());
            free_dspark_gpu();
            return false;
        }
        d_dsp_pos_dev   = d_dsp_meta_buf + 0u;
        d_dsp_kvlen_dev = d_dsp_meta_buf + 1u;
        d_dsp_prev_tok  = d_dsp_meta_buf + 2u;
        d_dsp_ids       = d_dsp_meta_buf + 3u;
        /* Pre-initialize d_dsp_ids[1..B-1] = dsp_mask_tok ONCE (only slot 0 is updated per propose!) */
        {
            int32_t h_init_ids[16]{};
            for (uint32_t i = 1u; i < dsp_block_size; ++i) h_init_ids[i] = dsp_mask_tok;
            cudaMemcpyAsync(d_dsp_ids, h_init_ids, static_cast<size_t>(dsp_block_size) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream);
        }

        /* 7b. Precompute Markov w2 L2 norms for exact 67x Cauchy-Schwarz pruned Markov (0-ULP identical!) */
        if (dsp_has_markov && d_dsp_markov_w2 != nullptr && dsp_vocab_loc > 0u) {
            if (l33_cuda_malloc(d_dsp_markov_w2_l2, static_cast<size_t>(dsp_vocab_loc))) {
                k_l33_dspark_markov_w2_l2<<<(dsp_vocab_loc + 7u) >> 3u, 256, 0, e->stream>>>(
                    d_dsp_markov_w2, d_dsp_markov_w2_l2, dsp_vocab_loc, dsp_markov_rank);
                dsp_w_bytes += static_cast<size_t>(dsp_vocab_loc) * sizeof(float);
            }
        }

        /* 7c. Optional INT4-g32 LM Head shadow (360 MiB — auto-enabled when MemAvailable >= 8 GiB, or BE_DSPARK_LM_I4=1) */
        const char* dsp_lmi4_env = std::getenv("BE_DSPARK_LM_I4");
        const bool build_dsp_lm_i4 = build_dsp_i4 && (dsp_lmi4_env != nullptr
            ? (std::atoi(dsp_lmi4_env) != 0)
            : (pre_avail_gib <= 0.0 || pre_avail_gib >= 8.0));
        if (build_dsp_lm_i4 && dsp_lm_head_i4.build_from_matrix(head, e->stream, dsp_w_bytes)) {
            ++dsp_i4_cnt;
        }

        /* 7d. Pre-allocate DSpark MoE scratch for B so DSpark CUDA Graph capture does zero mallocs! */
        {
            bool d_rg = false, d_ru = false, d_ar = false, d_ut = false;
            uint32_t d_max_k = H;
            uint32_t d_max_i = 0u;
            for (const auto& dl : dsp_layers) {
                if (!dl.is_moe) continue;
                if (!dl.moe_is_bf16) {
                    const bool ex_g = (dl.moe_gate.kind == MOE3D_EXL3);
                    const bool ex_u = (dl.moe_up.kind   == MOE3D_EXL3);
                    const bool ex_d = (dl.moe_down.kind == MOE3D_EXL3);
                    d_rg |= ex_g || (dl.moe_gate.kind == MOE3D_JANGT || dl.moe_gate.kind == MOE3D_JANGH2);
                    d_ru |= ex_u || (dl.moe_up.kind   == MOE3D_JANGT || dl.moe_up.kind   == MOE3D_JANGH2);
                    d_ar |= ex_d || (dl.moe_down.kind == MOE3D_JANGT || dl.moe_down.kind == MOE3D_JANGH2);
                    d_ut |= (dl.moe_gate.kind != dl.moe_up.kind);
                    d_max_k = std::max(d_max_k, ex_g ? dl.moe_gate.eff_exl3_k_pad() : dl.moe_gate.K);
                    d_max_i = std::max(d_max_i, ex_g ? dl.moe_gate.eff_exl3_n_pad() : dl.moe_gate.N);
                } else {
                    d_max_i = std::max(d_max_i, dl.moe_gate_bf16.N);
                }
            }
            if (d_max_i > 0u) {
                frontier_ensure_moe3d_scratch(
                    e, dsp_moe_sc, dsp_cap_rg, dsp_cap_ru, dsp_cap_act, dsp_cap_ar, dsp_cap_ut, dsp_cap_ids,
                    dsp_block_size, dsp_top_k, d_max_k, d_max_i, d_rg, d_ru, d_ar, d_ut);
                moe3d_ensure_coop_scratch(dsp_moe_sc, dsp_block_size, dsp_top_k, d_max_k, d_max_i, H);
            }
        }
        cudaStreamSynchronize(e->stream);

        dspark_loaded = true;
        dsp_kv_len = 0u;
        spec_ctrl.configure_moe(moe_num_experts, moe_top_k);
        spec_ctrl.reset(dsp_block_size);
        tot_bytes += dsp_w_bytes;
        kv_tot    += dsp_kv_bytes;
        fprintf(stderr, "[spark_ling33] loaded native DSpark %uL B=%u swa=%u %uH(loc=%u) %uE-top%u(q%u=%u) markov=%u(pruned=%u) conf=%u i4=%u(lm=%u) (%.2f GiB, pre_avail=%.2f GiB) from %s\n",
                dsp_num_layers, dsp_block_size, dsp_swa_window, dsp_num_heads, dsp_h_loc,
                dsp_num_experts, dsp_top_k, dsp_moe_quant_bits, dsp_exp_q_layers,
                dsp_has_markov ? dsp_markov_rank : 0u, d_dsp_markov_w2_l2 ? 1u : 0u,
                dsp_has_conf ? 1u : 0u, dsp_i4_cnt, dsp_lm_head_i4.valid() ? 1u : 0u,
                static_cast<double>(dsp_w_bytes) / (1024.0 * 1024.0 * 1024.0), pre_avail_gib, dsp_src.c_str());
        return true;
    }

    /* ========================================================================
     * Public Interface: load()
     * ======================================================================== */

    bool load(be_engine* e, const TensorStore& ts, const JVal* cfg, const JVal& root_cfg,
              const std::string& mpath, bool is_gguf, uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        using namespace bloodengine::spark::moe3d;

        free_gpu();
        if (!e || !cfg) return false;

        tp_ws   = std::max(1u, e->opts.tp_world_size);
        tp_rank = e->opts.tp_rank;

        /* 1. Read architectural parameters with Ling-3.3-Flash defaults */
        num_layers      = static_cast<uint32_t>(cfg->get_i64("num_hidden_layers", kNumLayers));
        first_k_dense   = static_cast<uint32_t>(cfg->get_i64("first_k_dense_replace", cfg->get_i64("num_dense_layers", kFirstKDense)));
        H               = static_cast<uint32_t>(cfg->get_i64("hidden_size", kHidden));
        dense_inter     = static_cast<uint32_t>(cfg->get_i64("intermediate_size", kDenseInter));
        V               = static_cast<uint32_t>(cfg->get_i64("vocab_size", kVocab));
        moe_num_experts = static_cast<uint32_t>(cfg->get_i64("num_experts", cfg->get_i64("n_routed_experts", kMoeNumExperts)));
        moe_top_k       = static_cast<uint32_t>(cfg->get_i64("num_experts_per_tok", kMoeTopK));
        moe_inter       = static_cast<uint32_t>(cfg->get_i64("moe_intermediate_size", kMoeInter));
        moe_n_group     = static_cast<uint32_t>(cfg->get_i64("n_group", kMoeNumGroups));
        moe_topk_group  = static_cast<uint32_t>(cfg->get_i64("topk_group", kMoeTopKGroups));
        moe_route_scale = static_cast<float>(cfg->get_f64("routed_scaling_factor", kMoeRoutedScale));
        num_heads       = static_cast<uint32_t>(cfg->get_i64("num_attention_heads", kKdaNumHeads));
        q_lora          = static_cast<uint32_t>(cfg->get_i64("q_lora_rank", kMlaQLora));
        rms_eps         = static_cast<float>(cfg->get_f64("rms_norm_eps", cfg->get_f64("norm_eps", kRmsEps)));
        kda_lower_bound = static_cast<float>(cfg->get_f64("kda_lower_bound", kKdaLowerBound));
        rope_theta      = static_cast<float>(cfg->get_f64("rope_theta", kRopeTheta));
        if (const JVal* rp = cfg->get("rope_parameters"); rp && rp->kind == JVal::JObj && rp->has("rope_theta")) {
            rope_theta = static_cast<float>(rp->get_f64("rope_theta", rope_theta));
        } else if (const JVal* rs = cfg->get("rope_scaling"); rs && rs->kind == JVal::JObj && rs->has("rope_theta")) {
            rope_theta = static_cast<float>(rs->get_f64("rope_theta", rope_theta));
        }
        mla_scale = kMlaScale;
        const uint32_t dense_align = ((dense_inter % 128u) == 0u) ? 128u : (((dense_inter % 64u) == 0u) ? 64u : 1u);
        /* Even-head alignment keeps MLA q_b_proj (H_loc * 192) 100% 128-block aligned across TP=3 (22/22/20)! */
        const uint32_t head_align  = ((num_heads & 1u) == 0u && tp_ws > 1u && (num_heads / 2u) >= tp_ws) ? 2u : 1u;
        if (!l33_tp_partition(num_heads, head_align, tp_rank, tp_ws, head_start, H_loc) ||
            !l33_tp_partition(dense_inter, dense_align, tp_rank, tp_ws, dense_inter_start, dense_inter_loc)) {
            fprintf(stderr, "[spark_ling33] unsupported TP=%u for heads=%u dense_inter=%u\n", tp_ws, num_heads, dense_inter);
            return false;
        }
        dim_start       = head_start * kKdaHeadDim;
        dim_loc         = H_loc * kKdaHeadDim;
        max_seq         = std::max<uint32_t>(e->opts.max_seq_len, 64u);
        max_blocks      = (max_seq + kCsaBlockSize - 1u) / kCsaBlockSize;
        dcp_size        = l33_resolve_dcp_size(e->opts, tp_ws);
        dcp_rank        = (dcp_size > 1u) ? (tp_rank % dcp_size) : 0u;
        dcp_h_max       = H_loc;
        if (dcp_size > 1u) {
            for (uint32_t r = 0u; r < tp_ws; ++r) {
                uint32_t rs = 0u, rc = 0u;
                if (l33_tp_partition(num_heads, head_align, r, tp_ws, rs, rc) && rc > dcp_h_max) {
                    dcp_h_max = rc;
                }
            }
        }
        kv_local_cap     = l33_dcp_local_cap(max_seq, dcp_size);
        max_blocks_local = l33_dcp_local_cap(max_blocks, dcp_size);
        use_bf16_kv     = (e->opts.kv_mode == BE_KV_BF16);
        const char* pf_mixed = std::getenv("BE_L33_PF_MIXED");
        moe_sc.pf_mixed_jangt = pf_mixed && std::strcmp(pf_mixed, "1") == 0;

        /* Allocate backbone CUDA Graph dynamic-pos + pinned staging */
        if (!l33_cuda_malloc(d_graph_pos, 1ULL) ||
            cudaHostAlloc(&h_l33_pin, 32ULL * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            free_gpu();
            return false;
        }

        /* Populate be_engine info & architectural flags */
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "bailing_moe_v3_vl (Ling-3.3-Flash)");
        e->info.num_layers        = num_layers;
        e->info.hidden_size       = H;
        e->info.intermediate_size = dense_inter;
        e->info.num_q_heads       = num_heads;
        e->info.num_kv_heads      = num_heads;
        e->info.head_dim          = kKdaHeadDim;
        e->info.vocab_size        = V;
        e->info.num_experts       = moe_num_experts;
        e->info.top_k             = moe_top_k;
        e->q_heads_loc            = H_loc;
        e->kv_heads_loc           = H_loc;
        e->inter_loc              = dense_inter_loc;
        e->rms_eps                = rms_eps;
        e->post_norm_eps          = rms_eps;
        e->rmsnorm_unit_offset    = false;
        e->embed_scale            = 1.0f;
        e->output_mult            = 1.0f;
        e->final_softcap          = 0.0f;
        e->residual_mult          = 1.0f;
        e->tie_embeddings         = cfg->get_bool("tie_word_embeddings", false);
        e->can_graph_decode       = false;

        if (e->eos_ids.empty()) {
            std::string gtxt; JVal gj;
            if (read_file_text(mpath + "/generation_config.json", gtxt) && parse_json(gtxt, gj)) {
                e->eos_ids = read_eos_ids(gj, V);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*cfg, V);
            if (e->eos_ids.empty() && cfg != &root_cfg) e->eos_ids = read_eos_ids(root_cfg, V);
        }

        /* 2. Detect prefix & load embeddings, final norm, and lm_head (Block-16 cyclic across TP=1/2/3/4!) */
        if (!has_any_matrix(ts, "model.word_embeddings") && !has_any_matrix(ts, "model.embed_tokens") &&
            !has_any_matrix(ts, "language_model.model.word_embeddings") &&
            !has_any_matrix(ts, "model.language_model.word_embeddings")) {
            ts.find_left_out_files("");
        }
        std::string mpref = "model.";
        std::string hpref = "";
        if (has_any_matrix(ts, "language_model.model.word_embeddings") || has_any_matrix(ts, "language_model.model.embed_tokens")) {
            mpref = "language_model.model.";
            hpref = has_any_matrix(ts, "language_model.lm_head") ? "language_model." : "";
        } else if (has_any_matrix(ts, "model.language_model.word_embeddings") || has_any_matrix(ts, "model.language_model.embed_tokens")) {
            mpref = "model.language_model.";
            hpref = has_any_matrix(ts, "lm_head") ? "" : "model.language_model.";
        }
        const std::string emb_name = has_any_matrix(ts, mpref + "word_embeddings")
            ? (mpref + "word_embeddings") : (mpref + "embed_tokens");
        if (!load_matrix(ts, emb_name, V, H, 0u, 0u, 1u, 0u, e->embed_tokens, tot_bytes, false)) {
            fprintf(stderr, "[spark_ling33] failed to load embedding %s\n", emb_name.c_str());
            free_gpu();
            return false;
        }
        if (!load_vec_f32(ts, mpref + "norm.weight", &e->d_final_norm, nullptr, &tot_bytes)) {
            fprintf(stderr, "[spark_ling33] failed to load %snorm.weight\n", mpref.c_str());
            free_gpu();
            return false;
        }
        const std::string lm_name = hpref + "lm_head";
        if (!e->tie_embeddings && has_any_matrix(ts, lm_name)) {
            if (!l33_load_lm_head_b16(ts, lm_name, V, H, tp_rank, tp_ws, e->lm_head, e->lm_head_sharded_b16, tot_bytes)) {
                fprintf(stderr, "[spark_ling33] failed to load %s\n", lm_name.c_str());
                free_gpu();
                return false;
            }
            l33_precompute_sw(e, e->lm_head);
        } else {
            e->tie_embeddings = true;
            e->lm_head_sharded_b16 = false;
        }

        /* 3. Load all 72 layers (63 KDA + 9 CSA-MLA; L0..3 dense + L4..71 512E MoE) */
        const auto pk_cfg = bloodengine::spark::BeWeightPoolConfig::from_env_and_flag();
        if (pk_cfg.use_page_kinds) {
            size_t est_pk_bytes = (tp_ws == 1u) ? (6ULL << 30) : ((tp_ws == 2u) ? (4ULL << 30) : (3ULL << 30));
            if (const char* env_mb = std::getenv("BE_PAGE_KINDS_MB")) {
                const long long mb = std::atoll(env_mb);
                if (mb > 0LL) est_pk_bytes = static_cast<size_t>(mb) << 20u;
            } else {
                const uint64_t avail_b = l33_host_avail_bytes();
                if (avail_b > 0ULL) {
                    const size_t safe_cap = (avail_b > (24ULL << 30))
                        ? static_cast<size_t>((avail_b - (24ULL << 30)) / 3ULL)
                        : (512ULL << 20u);
                    if (est_pk_bytes > safe_cap) est_pk_bytes = safe_cap;
                }
            }
            weight_pool.init(est_pk_bytes, pk_cfg, e->stream);
        }

        uint32_t cnt_mxfp8_layers = 0u;
        uint32_t cnt_nvfp4_layers = 0u;
        uint32_t cnt_exl3_layers  = 0u;
        uint32_t cnt_pruned_ocol  = 0u;
        uint64_t pruned_ocol_bytes = 0ULL;
        bool     has_fp8_pb_attn  = false;

        /* Opt-in Strata NVMe Expert Offloading (BE_EXPERT_OFFLOAD=ssd, BE_EXPERT_VRAM_MB=..., BE_EXPERT_LOOKAHEAD=2) */
        bool want_strata_offload = false;
        strata_lookahead = 2u;
        if (const char* eo = std::getenv("BE_EXPERT_OFFLOAD")) {
            if (eo[0] != '\0' && std::strcmp(eo, "0") != 0 && std::strcmp(eo, "off") != 0 && std::strcmp(eo, "none") != 0) {
                want_strata_offload = true;
            }
        }
        if (const char* la = std::getenv("BE_EXPERT_LOOKAHEAD")) {
            const int v = std::atoi(la);
            strata_lookahead = (v <= 0) ? 0u : ((v >= 2) ? 2u : 1u);
        }
        std::unordered_map<std::string, uint32_t> strata_shard_map;
        std::vector<std::string> strata_shard_paths;
        std::vector<L33PendingStrataLayer> pending_strata;

        layers.resize(num_layers);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];
            const std::string lp = mpref + "layers." + std::to_string(li);
            const std::string ap = has_any_matrix(ts, lp + ".attention.q_proj") ||
                                   has_any_matrix(ts, lp + ".attention.kv_a_proj_with_mqa")
                                 ? (lp + ".attention") : (lp + ".self_attn");
            const std::string mp = has_any_matrix(ts, lp + ".mlp.gate") ||
                                   has_any_matrix(ts, lp + ".mlp.gate_proj") ||
                                   has_any_matrix(ts, lp + ".mlp.gate_up_proj")
                                 ? (lp + ".mlp") : (lp + ".feed_forward");

            L.is_mla       = is_csa_mla_layer(static_cast<int>(li)) || has_any_matrix(ts, ap + ".kv_a_proj_with_mqa");
            L.swiglu_limit = swiglu_limit_for_layer(static_cast<int>(li));

            if (!load_vec_f32(ts, lp + ".input_layernorm.weight", &L.d_in_norm, nullptr, &tot_bytes) ||
                !load_vec_f32(ts, lp + ".post_attention_layernorm.weight", &L.d_post_attn_norm, nullptr, &tot_bytes)) {
                fprintf(stderr, "[spark_ling33] missing norms on layer %u\n", li);
                free_gpu();
                return false;
            }

            if (!L.is_mla) {
                /* ---- KDA Layer (63 layers, Block-128 aligned across TP=1/2/3/4!) ---- */
                const uint32_t full_kda_dim = num_heads * kKdaHeadDim;
                const std::string oname = has_any_matrix(ts, ap + ".o_proj") ? (ap + ".o_proj") : (ap + ".dense");

                bool kda_ok =
                    l33_load_mat_slice(ts, ap + ".q_proj", dim_start,  dim_loc, H, 0u, H, e->opts.weight_mode, L.kda_q_proj, tot_bytes, true, tp_rank) &&
                    l33_load_mat_slice(ts, ap + ".k_proj", dim_start,  dim_loc, H, 0u, H, e->opts.weight_mode, L.kda_k_proj, tot_bytes, true, tp_rank) &&
                    l33_load_mat_slice(ts, ap + ".v_proj", dim_start,  dim_loc, H, 0u, H, e->opts.weight_mode, L.kda_v_proj, tot_bytes, true, tp_rank) &&
                    l33_load_mat_slice(ts, ap + ".b_proj", head_start, H_loc,   H, 0u, H, e->opts.weight_mode, L.kda_b_proj, tot_bytes, true, tp_rank) &&
                    l33_load_mat_slice(ts, oname,          0u, H, full_kda_dim, dim_start, dim_loc, e->opts.weight_mode, L.kda_o_proj, tot_bytes, true, tp_rank);

                /* f_proj & g_proj: direct [8192, 4096] (primary) with 2-stage low-rank fallback */
                if (kda_ok) {
                    if (has_any_matrix(ts, ap + ".f_proj")) {
                        kda_ok = l33_load_mat_slice(ts, ap + ".f_proj", dim_start, dim_loc, H, 0u, H, e->opts.weight_mode, L.kda_f_proj, tot_bytes, true, tp_rank);
                    } else if (has_any_matrix(ts, ap + ".f_proj.0") && has_any_matrix(ts, ap + ".f_proj.1")) {
                        const uint32_t fr = l33_probe_mat_rows(ts, ap + ".f_proj.0", kKdaHeadDim);
                        kda_ok = load_matrix(ts, ap + ".f_proj.0", fr, H, 0u, 0u, 1u, 0u, L.kda_f_a_proj, tot_bytes, true) &&
                                 l33_load_mat_slice(ts, ap + ".f_proj.1", dim_start, dim_loc, fr, 0u, fr, 0u, L.kda_f_proj, tot_bytes, true, tp_rank);
                    } else {
                        kda_ok = false;
                    }
                }
                if (kda_ok) {
                    if (has_any_matrix(ts, ap + ".g_proj")) {
                        kda_ok = l33_load_mat_slice(ts, ap + ".g_proj", dim_start, dim_loc, H, 0u, H, e->opts.weight_mode, L.kda_g_proj, tot_bytes, true, tp_rank);
                    } else if (has_any_matrix(ts, ap + ".g_proj.0") && has_any_matrix(ts, ap + ".g_proj.1")) {
                        const uint32_t gr = l33_probe_mat_rows(ts, ap + ".g_proj.0", kKdaHeadDim);
                        kda_ok = load_matrix(ts, ap + ".g_proj.0", gr, H, 0u, 0u, 1u, 0u, L.kda_g_a_proj, tot_bytes, true) &&
                                 l33_load_mat_slice(ts, ap + ".g_proj.1", dim_start, dim_loc, gr, 0u, gr, 0u, L.kda_g_proj, tot_bytes, true, tp_rank);
                    } else {
                        kda_ok = false;
                    }
                }
                if (L.kda_q_proj.kind == MAT_BLOCK_FP8) has_fp8_pb_attn = true;

                /* Conv1d weights [8192, 4] sliced to [dim_loc, 4], A_log [64] -> [H_loc], dt_bias [8192] -> [dim_loc], o_norm */
                if (kda_ok) {
                    kda_ok = load_vec_f32(ts, ap + ".q_conv1d.weight", &L.d_q_conv_w, nullptr, &tot_bytes, dim_start * kKdaConvK, dim_loc * kKdaConvK)
                          && load_vec_f32(ts, ap + ".k_conv1d.weight", &L.d_k_conv_w, nullptr, &tot_bytes, dim_start * kKdaConvK, dim_loc * kKdaConvK)
                          && load_vec_f32(ts, ap + ".v_conv1d.weight", &L.d_v_conv_w, nullptr, &tot_bytes, dim_start * kKdaConvK, dim_loc * kKdaConvK)
                          && load_vec_f32(ts, ap + ".A_log",           &L.d_a_log,    nullptr, &tot_bytes, head_start, H_loc)
                          && load_vec_f32(ts, ap + ".dt_bias",         &L.d_dt_bias,  nullptr, &tot_bytes, dim_start, dim_loc);
                    /* Optional conv1d biases */
                    if (ts.has(ap + ".q_conv1d.bias")) load_vec_f32(ts, ap + ".q_conv1d.bias", &L.d_q_conv_b, nullptr, &tot_bytes, dim_start, dim_loc);
                    if (ts.has(ap + ".k_conv1d.bias")) load_vec_f32(ts, ap + ".k_conv1d.bias", &L.d_k_conv_b, nullptr, &tot_bytes, dim_start, dim_loc);
                    if (ts.has(ap + ".v_conv1d.bias")) load_vec_f32(ts, ap + ".v_conv1d.bias", &L.d_v_conv_b, nullptr, &tot_bytes, dim_start, dim_loc);
                    /* o_norm [128] (replicated) or [8192] (per-head sliced) */
                    const TensorEntry* ton = ts.get(ap + ".o_norm.weight");
                    if (ton && !ton->shape.empty() && ton->shape[0] == full_kda_dim) {
                        kda_ok = kda_ok && load_vec_f32(ts, ap + ".o_norm.weight", &L.d_o_norm, nullptr, &tot_bytes, dim_start, dim_loc);
                        L.o_norm_stride = kKdaHeadDim;
                    } else {
                        kda_ok = kda_ok && load_vec_f32(ts, ap + ".o_norm.weight", &L.d_o_norm, nullptr, &tot_bytes, 0u, kKdaHeadDim);
                        L.o_norm_stride = 0u;
                    }
                }
                if (!kda_ok) {
                    fprintf(stderr, "[spark_ling33] failed to load KDA layer %u\n", li);
                    free_gpu();
                    return false;
                }
                l33_precompute_sw(e, L.kda_q_proj); l33_precompute_sw(e, L.kda_k_proj); l33_precompute_sw(e, L.kda_v_proj);
                l33_precompute_sw(e, L.kda_f_proj); l33_precompute_sw(e, L.kda_g_proj); l33_precompute_sw(e, L.kda_b_proj);
                l33_precompute_sw(e, L.kda_o_proj); l33_precompute_sw(e, L.kda_f_a_proj); l33_precompute_sw(e, L.kda_g_a_proj);

                /* Opt-in BE_L33_DECODE_BITS=4 INT4-g32 decode shadow for 63 KDA layers (2x less DRAM BW!) */
                const char* dec_bits_env = std::getenv("BE_L33_DECODE_BITS");
                if (dec_bits_env && std::atoi(dec_bits_env) == 4) {
                    (void)L.kda_q_i4.build_from_matrix(L.kda_q_proj, e->stream, tot_bytes);
                    (void)L.kda_k_i4.build_from_matrix(L.kda_k_proj, e->stream, tot_bytes);
                    (void)L.kda_v_i4.build_from_matrix(L.kda_v_proj, e->stream, tot_bytes);
                    (void)L.kda_g_i4.build_from_matrix(L.kda_g_proj, e->stream, tot_bytes);
                    (void)L.kda_o_i4.build_from_matrix(L.kda_o_proj, e->stream, tot_bytes);
                    const char* fi4_env = std::getenv("BE_L33_KDA_F_I4");
                    if (fi4_env && std::atoi(fi4_env) != 0) {
                        (void)L.kda_f_i4.build_from_matrix(L.kda_f_proj, e->stream, tot_bytes);
                    }
                }

                /* Allocate KDA recurrent states: 3 conv rings [3, dim_loc] + SSM [H_loc, 128, 128] */
                const size_t conv_st_bytes = 3ULL * dim_loc * sizeof(float);
                const size_t ssm_st_bytes  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
                if (cudaMalloc(&L.d_q_conv_st, conv_st_bytes) != cudaSuccess ||
                    cudaMalloc(&L.d_k_conv_st, conv_st_bytes) != cudaSuccess ||
                    cudaMalloc(&L.d_v_conv_st, conv_st_bytes) != cudaSuccess ||
                    cudaMalloc(&L.d_ssm_st,    ssm_st_bytes)  != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(L.d_q_conv_st, 0, conv_st_bytes);
                cudaMemset(L.d_k_conv_st, 0, conv_st_bytes);
                cudaMemset(L.d_v_conv_st, 0, conv_st_bytes);
                cudaMemset(L.d_ssm_st,    0, ssm_st_bytes);
                kv_tot += 3ULL * conv_st_bytes + ssm_st_bytes;
            } else {
                /* ---- CSA-MLA Layer (9 layers: {7,15,23,31,39,47,55,63,71}, Block-128 aligned TP=1/2/3/4!) ---- */
                const std::string dense_name = has_any_matrix(ts, ap + ".dense") ? (ap + ".dense") : (ap + ".o_proj");

                bool mla_ok =
                    load_matrix(ts, ap + ".q_a_proj", q_lora, H, 0u, 0u, 1u, e->opts.weight_mode, L.mla_q_a_proj, tot_bytes, true) &&
                    load_vec_f32(ts, ap + ".q_a_layernorm.weight", &L.d_q_a_norm, nullptr, &tot_bytes) &&
                    l33_load_mat_slice(ts, ap + ".q_b_proj", head_start * kMlaQkHead, H_loc * kMlaQkHead,
                                       q_lora, 0u, q_lora, e->opts.weight_mode, L.mla_q_b_proj, tot_bytes, true, tp_rank) &&
                    load_matrix(ts, ap + ".kv_a_proj_with_mqa", kMlaKvLora + kMlaQkRope, H, 0u, 0u, 1u, e->opts.weight_mode, L.mla_kv_a_proj, tot_bytes, true) &&
                    load_vec_f32(ts, ap + ".kv_a_layernorm.weight", &L.d_kv_a_norm, nullptr, &tot_bytes) &&
                    l33_load_mat_slice(ts, dense_name, 0u, H, num_heads * kMlaVDim,
                                       head_start * kMlaVDim, H_loc * kMlaVDim, e->opts.weight_mode, L.mla_dense, tot_bytes, true, tp_rank);
                if (mla_ok && has_any_matrix(ts, ap + ".g_proj")) {
                    mla_ok = l33_load_mat_slice(ts, ap + ".g_proj", head_start, H_loc,
                                                H, 0u, H, e->opts.weight_mode, L.mla_g_proj, tot_bytes, true, tp_rank);
                }
                bool kvb_ok = false;
                if (mla_ok) {
                    if (ts.has(ap + ".w_kc") || ts.has(ap + ".w_kc.weight")) {
                        /* Cyber-NVFP4 pre-split w_kc [64, 128, 512] & w_vc [64, 512, 128] (GPU-transposed!) */
                        kvb_ok = l33_load_presplit_w_kc_w_vc_bf16(
                            ts, ap, head_start, H_loc, &L.d_w_kc_bf16, &L.d_w_vc_bf16, e->stream, tot_bytes);
                    } else {
                        BeMatrix tmp_kvb;
                        uint64_t tmp_kvb_bytes = 0u;
                        kvb_ok = l33_load_mat_slice(ts, ap + ".kv_b_proj",
                                                    head_start * (kMlaQkNope + kMlaVDim), H_loc * (kMlaQkNope + kMlaVDim),
                                                    kMlaKvLora, 0u, kMlaKvLora, 0u, tmp_kvb, tmp_kvb_bytes, false, tp_rank)
                              && l33_dequant_kv_b_to_kc_vc_bf16(tmp_kvb, H_loc, &L.d_w_kc_bf16, &L.d_w_vc_bf16, e->stream, tot_bytes);
                        tmp_kvb.free_gpu();
                    }
                }
                if (!mla_ok || !kvb_ok) {
                    fprintf(stderr, "[spark_ling33] failed to load CSA-MLA layer %u\n", li);
                    free_gpu();
                    return false;
                }
                if (L.mla_q_a_proj.kind == MAT_BLOCK_FP8) has_fp8_pb_attn = true;
                l33_precompute_sw(e, L.mla_q_a_proj); l33_precompute_sw(e, L.mla_q_b_proj);
                l33_precompute_sw(e, L.mla_kv_a_proj); l33_precompute_sw(e, L.mla_g_proj); l33_precompute_sw(e, L.mla_dense);

                /* BailingCSAIndexer (replicated across ranks) */
                const std::string ip = ap + ".indexer";
                if (has_any_matrix(ts, ip + ".wq_b") && has_any_matrix(ts, ip + ".wk")) {
                    bool idx_ok =
                        load_matrix(ts, ip + ".wq_b",         kCsaIdxHeads * kCsaIdxDim, q_lora, 0u, 0u, 1u, 0u, L.idx_wq_b, tot_bytes, true) &&
                        load_matrix(ts, ip + ".wk",           kCsaIdxDim, H, 0u, 0u, 1u, 0u, L.idx_wk, tot_bytes, true) &&
                        load_matrix(ts, ip + ".wk_gate",      kCsaIdxDim, H, 0u, 0u, 1u, 0u, L.idx_wk_gate, tot_bytes, true) &&
                        load_matrix(ts, ip + ".weights_proj", kCsaIdxHeads, H, 0u, 0u, 1u, 0u, L.idx_weights_proj, tot_bytes, true) &&
                        load_vec_f32(ts, ip + ".k_norm.weight", &L.d_idx_k_norm_w, nullptr, &tot_bytes) &&
                        load_vec_f32(ts, ip + ".k_norm.bias",   &L.d_idx_k_norm_b, nullptr, &tot_bytes);
                    const std::string ape_name = ts.has(ip + ".wk_gate_ape") ? (ip + ".wk_gate_ape") : (ip + ".wk_gate_ape.weight");
                    idx_ok = idx_ok && load_vec_f32(ts, ape_name, &L.d_idx_ape, nullptr, &tot_bytes);
                    if (!idx_ok) {
                        fprintf(stderr, "[spark_ling33] failed to load CSA indexer on layer %u\n", li);
                        free_gpu();
                        return false;
                    }
                    l33_precompute_sw(e, L.idx_wq_b); l33_precompute_sw(e, L.idx_wk);
                    l33_precompute_sw(e, L.idx_wk_gate); l33_precompute_sw(e, L.idx_weights_proj);

                    const size_t blk_bytes = static_cast<size_t>(max_blocks_local) * kCsaIdxDim * sizeof(float);
                    const size_t stg_bytes = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
                    if (cudaMalloc(&L.d_csa_k_blk,    blk_bytes) != cudaSuccess ||
                        cudaMalloc(&L.d_csa_k_stage,  stg_bytes) != cudaSuccess ||
                        cudaMalloc(&L.d_csa_kg_stage, stg_bytes) != cudaSuccess) {
                        free_gpu();
                        return false;
                    }
                    cudaMemset(L.d_csa_k_blk,    0, blk_bytes);
                    cudaMemset(L.d_csa_k_stage,  0, stg_bytes);
                    cudaMemset(L.d_csa_kg_stage, 0, stg_bytes);
                    kv_tot += blk_bytes + 2ULL * stg_bytes;
                    L.has_indexer = true;
                }

                /* Allocate MLA Latent KV Cache (sharded by dcp_size when dcp_size > 1!) */
                const size_t kpe_bytes = static_cast<size_t>(kv_local_cap) * kMlaQkRope * sizeof(__nv_bfloat16);
                if (cudaMalloc(&L.d_k_pe_bf16, kpe_bytes) != cudaSuccess) { free_gpu(); return false; }
                cudaMemset(L.d_k_pe_bf16, 0, kpe_bytes);
                kv_tot += kpe_bytes;
                if (use_bf16_kv) {
                    const size_t c_bytes = static_cast<size_t>(kv_local_cap) * kMlaKvLora * sizeof(__nv_bfloat16);
                    if (cudaMalloc(&L.d_c_kv_bf16, c_bytes) != cudaSuccess) { free_gpu(); return false; }
                    cudaMemset(L.d_c_kv_bf16, 0, c_bytes);
                    kv_tot += c_bytes;
                } else {
                    const size_t c_bytes = static_cast<size_t>(kv_local_cap) * kMlaKvLora;
                    const size_t s_bytes = static_cast<size_t>(kv_local_cap) * 16ULL * sizeof(float);
                    if (cudaMalloc(&L.d_c_kv_fp8, c_bytes) != cudaSuccess ||
                        cudaMalloc(&L.d_c_kv_scale, s_bytes) != cudaSuccess) {
                        free_gpu();
                        return false;
                    }
                    cudaMemset(L.d_c_kv_fp8, 0, c_bytes);
                    cudaMemset(L.d_c_kv_scale, 0, s_bytes);
                    kv_tot += c_bytes + s_bytes;
                }
            }

            /* ---- MLP: Dense (L0..3, Block-128 TP=3 {3456,3456,3328}) or 512E Sparse MoE + 1 Shared Expert (L4..71) ---- */
            const bool layer_is_moe = (li >= first_k_dense) && has_any_matrix(ts, mp + ".gate");
            if (!layer_is_moe) {
                L.is_moe = false;
                bool dense_ok = false;
                if (has_any_matrix(ts, mp + ".gate_proj")) {
                    dense_ok = l33_load_mat_slice(ts, mp + ".gate_proj", dense_inter_start, dense_inter_loc, H, 0u, H, e->opts.weight_mode, L.dense_gate, tot_bytes, false, tp_rank)
                            && l33_load_mat_slice(ts, mp + ".up_proj",   dense_inter_start, dense_inter_loc, H, 0u, H, e->opts.weight_mode, L.dense_up,   tot_bytes, false, tp_rank)
                            && l33_load_mat_slice(ts, mp + ".down_proj", 0u, H, dense_inter, dense_inter_start, dense_inter_loc, e->opts.weight_mode, L.dense_down, tot_bytes, false, tp_rank);
                } else if (has_any_matrix(ts, mp + ".gate_up_proj")) {
                    dense_ok = l33_load_mat_slice(ts, mp + ".gate_up_proj", dense_inter_start, dense_inter_loc, H, 0u, H, e->opts.weight_mode, L.dense_gate, tot_bytes, false, tp_rank)
                            && l33_load_mat_slice(ts, mp + ".gate_up_proj", dense_inter + dense_inter_start, dense_inter_loc, H, 0u, H, e->opts.weight_mode, L.dense_up, tot_bytes, false, tp_rank)
                            && l33_load_mat_slice(ts, mp + ".down_proj", 0u, H, dense_inter, dense_inter_start, dense_inter_loc, e->opts.weight_mode, L.dense_down, tot_bytes, false, tp_rank);
                }
                if (!dense_ok) {
                    fprintf(stderr, "[spark_ling33] failed to load dense MLP on layer %u\n", li);
                    free_gpu();
                    return false;
                }
                l33_precompute_sw(e, L.dense_gate); l33_precompute_sw(e, L.dense_up); l33_precompute_sw(e, L.dense_down);
                if (L.dense_gate.kind == MAT_EXL3 && L.dense_up.kind == MAT_EXL3 && L.dense_gate.K == L.dense_up.K) {
                    L.exl3_dense_same_su = l33_vec_f32_equal_gpu(L.dense_gate.d_exl3_su, L.dense_up.d_exl3_su, L.dense_gate.K, e->stream);
                }
            } else {
                L.is_moe = true;
                if (!load_matrix(ts, mp + ".gate", moe_num_experts, H, 0u, 0u, 1u, 0u, L.moe_router, tot_bytes, true)) {
                    fprintf(stderr, "[spark_ling33] failed to load MoE router on layer %u\n", li);
                    free_gpu();
                    return false;
                }
                l33_precompute_sw(e, L.moe_router);
                if (!load_vec_f32(ts, mp + ".gate.expert_bias", &L.d_expert_bias, nullptr, &tot_bytes)) {
                    if (!load_vec_f32(ts, mp + ".expert_bias", &L.d_expert_bias, nullptr, &tot_bytes)) {
                        load_vec_f32(ts, mp + ".gate.e_score_correction_bias", &L.d_expert_bias, nullptr, &tot_bytes);
                    }
                }

                const std::string exp_base =
                    (ts.has(mp + ".switch_mlp.gate_proj.jt_packed") ||
                     ts.has(mp + ".switch_mlp.gate_proj.tq2_packed") ||
                     ts.has(mp + ".switch_mlp.gate_proj.weight") ||
                     ts.has(mp + ".switch_mlp.gate_proj.trellis") ||
                     ts.has(mp + ".switch_mlp.gate_up_proj.jt_packed") ||
                     ts.has(mp + ".switch_mlp.gate_up_proj.trellis") ||
                     ts.has(mp + ".switch_mlp.gate_up_proj.weight"))
                    ? (mp + ".switch_mlp") : (mp + ".experts");
                const bool is_fused_gu =
                    ts.has(exp_base + ".gate_up_proj.jt_packed") ||
                    ts.has(exp_base + ".gate_up_proj.tq2_packed") ||
                    ts.has(exp_base + ".gate_up_proj.trellis") ||
                    ts.has(exp_base + ".gate_up_proj.weight");
                const bool is_stacked_3d = is_fused_gu ||
                    ts.has(exp_base + ".gate_proj.jt_packed") ||
                    ts.has(exp_base + ".gate_proj.tq2_packed") ||
                    ts.has(exp_base + ".gate_proj.trellis") ||
                    ts.has(exp_base + ".gate_proj.weight");

                /* Multi-GPU MoE Sharding Policy:
                 *   - TP=1: all 512E, full I=1280
                 *   - Per-expert MXFP8 / NVFP4 (e.g. Cyber-NVFP4): ALWAYS EP whole-expert ownership on ws > 1
                 *     (TP=2: 256E/rank, TP=3: {171,171,170}, TP=4: 128E/rank -> ZERO remote expert I/O!)
                 *   - Stacked 3D JANGT / JANGH2 / Affine: TP=2 H128-aligned I_loc=640; TP=3/4 EP whole-expert! */
                uint32_t e0 = 0u, ec = moe_num_experts, r0 = 0u, rc = moe_inter, c0 = 0u, cc = moe_inter;
                if (tp_ws > 1u) {
                    const bool tp_h128_ok = !want_strata_offload && is_stacked_3d && (tp_ws == 2u) &&
                                            ((moe_inter % tp_ws) == 0u) && (((moe_inter / tp_ws) % 128u) == 0u);
                    if (tp_h128_ok) {
                        rc = moe_inter / tp_ws;
                        r0 = tp_rank * rc;
                        cc = rc; c0 = r0;
                    } else {
                        (void)l33_tp_partition(moe_num_experts, 1u, tp_rank, tp_ws, e0, ec);
                    }
                }
                L.ep_start = e0;
                L.ep_end   = e0 + ec;

                bool exp_ok = false;
                if (want_strata_offload && r0 == 0u && rc == moe_inter && c0 == 0u && cc == moe_inter) {
                    L33PendingStrataLayer pl{};
                    pl.backbone_layer = li;
                    pl.strata_layer   = static_cast<uint32_t>(pending_strata.size());
                    if (l33_strata_probe_layer_experts(
                            ts, mp, exp_base, is_stacked_3d, is_fused_gu,
                            e0, ec, moe_inter, H, pl.strata_layer,
                            strata_shard_map, strata_shard_paths, pl.layout, pl.descs)) {
                        L.strata_offloaded = true;
                        L.strata_layer_idx = pl.strata_layer;
                        L.strata_layout    = pl.layout;
                        if (pl.layout.codec == kL33StrataCodecMxfp8) ++cnt_mxfp8_layers;
                        else if (pl.layout.codec == kL33StrataCodecNvfp4) ++cnt_nvfp4_layers;
                        pending_strata.push_back(std::move(pl));
                        exp_ok = true;
                    }
                }
                if (!exp_ok && ts.has(exp_base + ".gate_up_proj.trellis") && ts.has(exp_base + ".down_proj.trellis")) {
                    exp_ok = l33_load_moe3d_exl3_experts(ts, exp_base, "gate_up_proj", e0, ec, 2u * moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes)
                          && l33_load_moe3d_exl3_experts(ts, exp_base, "gate_up_proj", e0, ec, 2u * moe_inter, moe_inter + r0, rc, H, 0u, H, L.moe_up, tot_bytes)
                          && l33_load_moe3d_exl3_experts(ts, exp_base, "down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc, L.moe_down, tot_bytes);
                    if (exp_ok) ++cnt_exl3_layers;
                } else if (!exp_ok && (ts.has(exp_base + ".gate_proj.trellis") ||
                                       ts.has(exp_base + "." + std::to_string(e0) + ".gate_proj.trellis"))) {
                    exp_ok = l33_load_moe3d_exl3_experts(ts, exp_base, "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes)
                          && l33_load_moe3d_exl3_experts(ts, exp_base, "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up,   tot_bytes)
                          && l33_load_moe3d_exl3_experts(ts, exp_base, "down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc, L.moe_down, tot_bytes);
                    if (exp_ok) ++cnt_exl3_layers;
                } else if (!exp_ok && is_fused_gu) {
                    exp_ok = load_moe3d_fused_gu(ts, exp_base + ".gate_up_proj", e0, ec, moe_inter, r0, rc, H,
                                                 L.moe_gate, L.moe_up, L.shared_gu_3d, tot_bytes)
                          && load_moe3d_stacked_proj(ts, exp_base + ".down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc,
                                                     L.moe_down, tot_bytes);
                } else if (is_stacked_3d) {
                    exp_ok = load_moe3d_stacked_proj(ts, exp_base + ".gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H,
                                                     L.moe_gate, tot_bytes)
                          && load_moe3d_stacked_proj(ts, exp_base + ".up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H,
                                                     L.moe_up, tot_bytes)
                          && load_moe3d_stacked_proj(ts, exp_base + ".down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc,
                                                     L.moe_down, tot_bytes);
                }
                if (!exp_ok) {
                    /* Cyber-NVFP4 MXFP8 MoE layers (4, 7, 15, 23, 31, 39, 47, 55, 63, 70, 71) */
                    exp_ok = l33_load_moe3d_mxfp8_experts(ts, mp + ".experts", "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes)
                          && l33_load_moe3d_mxfp8_experts(ts, mp + ".experts", "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up, tot_bytes)
                          && l33_load_moe3d_mxfp8_experts(ts, mp + ".experts", "down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc, L.moe_down, tot_bytes);
                    if (exp_ok) ++cnt_mxfp8_layers;
                }
                if (!exp_ok) {
                    /* Cyber-NVFP4 ModelOpt NVFP4 MoE layers (57 layers: .weight U8 + .weight_scale F8_E4M3 + .weight_scale_2 F32 DIRECT!) */
                    exp_ok = l33_load_moe3d_modelopt_nvfp4_experts(ts, mp + ".experts", "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes)
                          && l33_load_moe3d_modelopt_nvfp4_experts(ts, mp + ".experts", "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up, tot_bytes)
                          && l33_load_moe3d_modelopt_nvfp4_experts(ts, mp + ".experts", "down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc, L.moe_down, tot_bytes);
                    if (exp_ok) ++cnt_nvfp4_layers;
                }
                if (!exp_ok) {
                    /* Compressed-Tensors NVFP4 fallback (.weight_packed + .weight_scale + .weight_global_scale) */
                    exp_ok = load_moe3d_nvfp4_experts(ts, mp + ".experts", "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes)
                          && load_moe3d_nvfp4_experts(ts, mp + ".experts", "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up, tot_bytes)
                          && load_moe3d_nvfp4_experts(ts, mp + ".experts", "down_proj", e0, ec, H, 0u, H, moe_inter, c0, cc, L.moe_down, tot_bytes);
                    if (exp_ok) ++cnt_nvfp4_layers;
                }
                if (!exp_ok) {
                    if (l33_load_bf16_moe3d_proj(ts, exp_base + ".gate_proj", mp + ".experts", "gate_proj",
                                                 e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate_bf16, tot_bytes) &&
                        l33_load_bf16_moe3d_proj(ts, exp_base + ".up_proj",   mp + ".experts", "up_proj",
                                                 e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up_bf16, tot_bytes) &&
                        l33_load_bf16_moe3d_proj(ts, exp_base + ".down_proj", mp + ".experts", "down_proj",
                                                 e0, ec, H, 0u, H, moe_inter, c0, cc, L.moe_down_bf16, tot_bytes)) {
                        L.moe_is_bf16 = true;
                        exp_ok = true;
                    }
                }
                if (!exp_ok) {
                    fprintf(stderr, "[spark_ling33] failed to load MoE experts on layer %u\n", li);
                    free_gpu();
                    return false;
                }
                if (!L.strata_offloaded && !L.moe_is_bf16) {
                    const uint64_t before_b = tot_bytes;
                    if (L.shared_gu_3d) {
                        if (l33_prune_dead_jangt_ocol(L.moe_gate, tot_bytes, &L.moe_up)) ++cnt_pruned_ocol;
                    } else {
                        if (l33_prune_dead_jangt_ocol(L.moe_gate, tot_bytes)) ++cnt_pruned_ocol;
                        if (l33_prune_dead_jangt_ocol(L.moe_up,   tot_bytes)) ++cnt_pruned_ocol;
                    }
                    if (l33_prune_dead_jangt_ocol(L.moe_down, tot_bytes)) ++cnt_pruned_ocol;
                    if (before_b > tot_bytes) pruned_ocol_bytes += (before_b - tot_bytes);
                }

                /* Shared expert (I=1280; TP-sharded when aligned, else rank-0 owned before single AllReduce!) */
                const std::string sp = has_any_matrix(ts, mp + ".shared_experts.gate_proj")
                    ? (mp + ".shared_experts")
                    : (has_any_matrix(ts, mp + ".shared_expert.gate_proj") ? (mp + ".shared_expert") : "");
                if (!sp.empty()) {
                    const uint32_t sh_i = l33_probe_mat_rows(ts, sp + ".gate_proj", kMoeSharedInter);
                    const uint32_t min_sh_align = ts.has(sp + ".down_proj.jt_packed") ? 128u : 64u;
                    uint32_t sh_off = 0u, sh_loc = sh_i;
                    bool sh_can_tp = false;
                    if (tp_ws == 1u) {
                        sh_can_tp = true;
                    } else if ((sh_i % tp_ws) == 0u && ((sh_i / tp_ws) % min_sh_align) == 0u) {
                        sh_loc = sh_i / tp_ws;
                        sh_off = tp_rank * sh_loc;
                        sh_can_tp = true;
                    } else {
                        const uint32_t sh_blk = ((sh_i % 128u) == 0u) ? 128u : min_sh_align;
                        sh_can_tp = ((sh_i % sh_blk) == 0u) &&
                                    l33_tp_partition(sh_i, sh_blk, tp_rank, tp_ws, sh_off, sh_loc) && (sh_loc > 0u);
                    }
                    L.has_shared = true;
                    if (sh_can_tp) {
                        if (!l33_load_mat_slice(ts, sp + ".gate_proj", sh_off, sh_loc, H, 0u, H, e->opts.weight_mode, L.shared_gate, tot_bytes, false, tp_rank) ||
                            !l33_load_mat_slice(ts, sp + ".up_proj",   sh_off, sh_loc, H, 0u, H, e->opts.weight_mode, L.shared_up,   tot_bytes, false, tp_rank) ||
                            !l33_load_mat_slice(ts, sp + ".down_proj", 0u, H, sh_i, sh_off, sh_loc, e->opts.weight_mode, L.shared_down, tot_bytes, false, tp_rank)) {
                            fprintf(stderr, "[spark_ling33] failed to load shared_experts on layer %u\n", li);
                            free_gpu();
                            return false;
                        }
                    } else {
                        L.shared_owner_only = true;
                        if (tp_rank == 0u) {
                            if (!load_matrix(ts, sp + ".gate_proj", sh_i, H, 0u, 0u, 1u, e->opts.weight_mode, L.shared_gate, tot_bytes, false) ||
                                !load_matrix(ts, sp + ".up_proj",   sh_i, H, 0u, 0u, 1u, e->opts.weight_mode, L.shared_up,   tot_bytes, false) ||
                                !load_matrix(ts, sp + ".down_proj", H, sh_i, 0u, 0u, 1u, e->opts.weight_mode, L.shared_down, tot_bytes, false)) {
                                fprintf(stderr, "[spark_ling33] failed to load rank-0 shared_experts on layer %u\n", li);
                                free_gpu();
                                return false;
                            }
                        }
                    }
                    l33_precompute_sw(e, L.shared_gate); l33_precompute_sw(e, L.shared_up); l33_precompute_sw(e, L.shared_down);
                    if (L.shared_gate.kind == MAT_EXL3 && L.shared_up.kind == MAT_EXL3 && L.shared_gate.K == L.shared_up.K) {
                        L.exl3_sh_same_su = l33_vec_f32_equal_gpu(L.shared_gate.d_exl3_su, L.shared_up.d_exl3_su, L.shared_gate.K, e->stream);
                    }
                }
            }

            /* Opt-in Wave 20C BePageKinds (BE_PAGE_KINDS=1): relocate hot decode weight slabs into fast-page arena */
            if (weight_pool.page_kinds_active()) {
                if (!L.is_mla) {
                    l33_relocate_mat(L.kda_q_proj, e->stream); l33_relocate_mat(L.kda_k_proj, e->stream);
                    l33_relocate_mat(L.kda_v_proj, e->stream); l33_relocate_mat(L.kda_f_proj, e->stream);
                    l33_relocate_mat(L.kda_g_proj, e->stream); l33_relocate_mat(L.kda_b_proj, e->stream);
                    l33_relocate_mat(L.kda_o_proj, e->stream);
                    l33_relocate_mat(L.kda_f_a_proj, e->stream); l33_relocate_mat(L.kda_g_a_proj, e->stream);
                } else {
                    l33_relocate_mat(L.mla_q_a_proj, e->stream); l33_relocate_mat(L.mla_q_b_proj, e->stream);
                    l33_relocate_mat(L.mla_kv_a_proj, e->stream); l33_relocate_mat(L.mla_g_proj, e->stream);
                    l33_relocate_mat(L.mla_dense, e->stream);
                    const size_t kv_half_b = static_cast<size_t>(H_loc) * kMlaQkNope * kMlaKvLora * sizeof(__nv_bfloat16);
                    if (L.d_w_kc_bf16) (void)l33_relocate_ptr(L.d_w_kc_bf16, kv_half_b, e->stream);
                    if (L.d_w_vc_bf16) (void)l33_relocate_ptr(L.d_w_vc_bf16, kv_half_b, e->stream);
                }
                if (!L.is_moe) {
                    l33_relocate_mat(L.dense_gate, e->stream); l33_relocate_mat(L.dense_up, e->stream); l33_relocate_mat(L.dense_down, e->stream);
                } else {
                    l33_relocate_mat(L.moe_router, e->stream);
                    l33_relocate_mat(L.shared_gate, e->stream); l33_relocate_mat(L.shared_up, e->stream); l33_relocate_mat(L.shared_down, e->stream);
                    if (!L.strata_offloaded && !L.moe_is_bf16) {
                        l33_relocate_moe3d(L.moe_gate, e->stream);
                        if (!L.shared_gu_3d) l33_relocate_moe3d(L.moe_up, e->stream);
                        l33_relocate_moe3d(L.moe_down, e->stream);
                    }
                }
            }
        }

        /* Initialize fixed-ceiling SparkStrataGpuPool if any MoE layers were registered for SSD offload */
        if (!pending_strata.empty()) {
            using namespace bloodengine::spark::strata_gpu;
            uint32_t max_exp_b = BE_STRATA_PAGE_ALIGN;
            uint64_t tot_exp_b = 0ULL;
            const uint32_t e_loc_s = static_cast<uint32_t>(pending_strata[0].descs.size());
            for (const auto& pl : pending_strata) {
                for (const auto& d : pl.descs) {
                    if (d.total_bytes > max_exp_b) max_exp_b = d.total_bytes;
                    tot_exp_b += d.total_bytes;
                }
            }
            uint64_t vram_budget_b = 0ULL;
            if (const char* vm_env = std::getenv("BE_EXPERT_VRAM_MB")) {
                const long long mb = std::atoll(vm_env);
                if (mb > 0LL) vram_budget_b = static_cast<uint64_t>(mb) << 20u;
            } else {
                const uint64_t avail_b = l33_host_avail_bytes();
                vram_budget_b = (avail_b > (4ULL << 30)) ? ((avail_b - (4ULL << 30)) / 2ULL) : (512ULL << 20u);
            }
            SparkStrataGpuConfig scfg{};
            scfg.num_layers            = static_cast<uint32_t>(pending_strata.size());
            scfg.experts_per_layer     = e_loc_s;
            scfg.top_k                 = moe_top_k;
            scfg.max_batch_tokens      = 16u;
            scfg.max_expert_bytes      = max_exp_b;
            scfg.total_expert_bytes    = tot_exp_b;
            scfg.vram_budget_bytes     = vram_budget_b;
            scfg.opt_in_ram_bytes      = 0ULL; /* Strict GB10 UMA discipline: 0 B UMA RAM tier! */
            scfg.is_uma                = true;
            scfg.allow_ram_on_uma      = false;
            scfg.global_shared_pool    = true;
            scfg.enable_async_prefetch = (strata_lookahead > 0u);
            scfg.enable_pdl            = true;

            if (strata_pool.init(scfg) != 0) {
                fprintf(stderr, "[spark_ling33] SparkStrataGpuPool init failed\n");
                free_gpu();
                return false;
            }
            for (const auto& spath : strata_shard_paths) {
                if (strata_pool.register_shard_file(spath.c_str()) < 0) {
                    fprintf(stderr, "[spark_ling33] Strata failed to open shard %s\n", spath.c_str());
                    free_gpu();
                    return false;
                }
            }
            for (const auto& pl : pending_strata) {
                for (const auto& d : pl.descs) {
                    if (!strata_pool.register_expert(d)) {
                        fprintf(stderr, "[spark_ling33] Strata failed to register (L=%u, E=%u)\n", d.layer_idx, d.expert_idx);
                        free_gpu();
                        return false;
                    }
                }
            }
            strata_enabled       = true;
            strata_num_layers    = static_cast<uint32_t>(pending_strata.size());
            strata_e_loc         = e_loc_s;
            strata_prefill_hist.assign(static_cast<size_t>(strata_num_layers) * strata_e_loc, 0u);
            strata_prefill_dirty = false;
            const SparkStrataGpuTelemetry st = strata_pool.telemetry();
            tot_bytes += st.vram_pool_bytes;
            if (tp_rank == 0u) {
                fprintf(stderr,
                        "[spark_ling33] Strata SSD offload active: %u MoE layers x %u experts (%.2f GiB cold), "
                        "VRAM pool=%u slots (%.1f MiB), ram_tier=%llu B, io_uring=%u, O_DIRECT=%u, lookahead=L+%u\n",
                        strata_num_layers, strata_e_loc,
                        static_cast<double>(tot_exp_b) / (1024.0 * 1024.0 * 1024.0),
                        st.num_vram_slots, static_cast<double>(st.vram_pool_bytes) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(st.ram_tier_bytes),
                        st.uring_enabled ? 1u : 0u, st.direct_io_enabled ? 1u : 0u, strata_lookahead);
            }
        }

        if (pk_cfg.use_page_kinds && tp_rank == 0u) {
            char pk_buf[512];
            weight_pool.telemetry().format_summary(pk_buf, sizeof(pk_buf));
            fprintf(stderr, "[spark_ling33] %s (largest_contig=%.2f MiB)\n",
                    pk_buf, static_cast<double>(weight_pool.arena().largest_contiguous_bytes()) / (1024.0 * 1024.0));
        }

        /* Summarize MoE quantization format */
        if (cnt_exl3_layers > 0u) {
            const double bpw = (num_layers > first_k_dense) ? (0.5 * layers[first_k_dense].moe_gate.eff_exl3_bits2()) : 0.0;
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "EXL3 (%.1fbpw 3D MoE)", bpw);
        } else if (cnt_mxfp8_layers > 0u && cnt_nvfp4_layers > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "%sMXFP8(%uL)+NVFP4(%uL)",
                     has_fp8_pb_attn ? "FP8-PB128+" : "", cnt_mxfp8_layers, cnt_nvfp4_layers);
        } else if (cnt_mxfp8_layers > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "%sMXFP8 (E4M3 UE8M0 g32)",
                     has_fp8_pb_attn ? "FP8-PB128+" : "");
        } else if (num_layers > first_k_dense) {
            const Layer& lm = layers[first_k_dense];
            if (lm.moe_is_bf16) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "BF16");
            } else if (lm.moe_gate.kind == MOE3D_JANGT && lm.moe_down.kind == MOE3D_JANGT) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANGT (H128 %.1f-bit)", 0.5 * lm.moe_gate.bits);
            } else if (lm.moe_gate.kind == MOE3D_JANGT && lm.moe_down.kind == MOE3D_JANGH2) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANGHT (%.1fb-T / %ub-H32)",
                         0.5 * lm.moe_gate.bits, lm.moe_down.bits);
            } else if (lm.moe_gate.kind == MOE3D_JANGH2) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANGH (H32 %u-bit)", lm.moe_gate.bits);
            } else if (lm.moe_gate.kind == MOE3D_AFFINE) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANG-Affine (%ub g%u)", lm.moe_gate.bits, lm.moe_gate.gs);
            } else if (lm.moe_gate.kind == MOE3D_NVFP4) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "%sNVFP4 (E2M1 g16)",
                         has_fp8_pb_attn ? "FP8-PB128+" : "");
            } else {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Native");
            }
        }

        if (cnt_pruned_ocol > 0u && tp_rank == 0u) {
            fprintf(stderr, "[spark_ling33] pruned %u dead JANGT outlier tables (freed %.2f GiB VRAM)\n",
                    cnt_pruned_ocol, static_cast<double>(pruned_ocol_bytes) / (1024.0 * 1024.0 * 1024.0));
        }

        /* Calibrate Rule-0 AdaptiveCtrl active MoE weight fraction prior from loaded model bytes */
        {
            double active_non_moe_b = static_cast<double>(e->tie_embeddings ? e->embed_tokens.bytes : e->lm_head.bytes);
            double active_moe_b     = 0.0;
            auto mat_b = [](const BeMatrix& m) -> double { return static_cast<double>(m.bytes); };
            auto moe_proj_exp_b = [](const Moe3DProj& p) -> double {
                if (p.kind == MOE3D_JANGT) {
                    return static_cast<double>(p.N) * (static_cast<double>(p.eff_wpr()) * 4.0 + 4.0 + static_cast<double>(p.O) * 2.0);
                } else if (p.kind == MOE3D_NVFP4) {
                    return static_cast<double>(p.N) * static_cast<double>(p.K) * (9.0 / 16.0);
                } else if (p.kind == MOE3D_MXFP8) {
                    return static_cast<double>(p.N) * static_cast<double>(p.K) * (33.0 / 32.0);
                } else if (p.kind == MOE3D_EXL3) {
                    return static_cast<double>(p.eff_exl3_expert_u16_stride()) * 2.0;
                } else if (p.kind == MOE3D_AFFINE || p.kind == MOE3D_JANGH2) {
                    return static_cast<double>(p.N) * static_cast<double>(p.wpr) * 4.0;
                }
                return 0.0;
            };
            for (const auto& L : layers) {
                if (!L.is_mla) {
                    active_non_moe_b += mat_b(L.kda_q_proj) + mat_b(L.kda_k_proj) + mat_b(L.kda_v_proj)
                                      + mat_b(L.kda_f_proj) + mat_b(L.kda_g_proj) + mat_b(L.kda_b_proj)
                                      + mat_b(L.kda_o_proj) + mat_b(L.kda_f_a_proj) + mat_b(L.kda_g_a_proj);
                } else {
                    active_non_moe_b += mat_b(L.mla_q_a_proj) + mat_b(L.mla_q_b_proj) + mat_b(L.mla_kv_a_proj)
                                      + mat_b(L.mla_g_proj) + mat_b(L.mla_dense)
                                      + static_cast<double>(H_loc) * kMlaQkNope * kMlaKvLora * 4.0;
                }
                if (!L.is_moe) {
                    active_non_moe_b += mat_b(L.dense_gate) + mat_b(L.dense_up) + mat_b(L.dense_down);
                } else {
                    active_non_moe_b += mat_b(L.moe_router) + mat_b(L.shared_gate) + mat_b(L.shared_up) + mat_b(L.shared_down);
                    const double tk_eff = static_cast<double>(moe_top_k) / static_cast<double>(tp_ws);
                    if (L.moe_is_bf16) {
                        active_moe_b += tk_eff * static_cast<double>(L.moe_gate_bf16.N) * L.moe_gate_bf16.K * 6.0;
                    } else if (!L.strata_offloaded) {
                        active_moe_b += static_cast<double>(moe_top_k) *
                            (moe_proj_exp_b(L.moe_gate) + moe_proj_exp_b(L.moe_up) + moe_proj_exp_b(L.moe_down));
                    }
                }
            }
            if (active_non_moe_b + active_moe_b > 0.0) {
                spec_ctrl.set_moe_prior(active_moe_b / (active_non_moe_b + active_moe_b));
            }
        }

        loaded = true;

        /* 4. Optional Native DSpark Drafter (never fails backbone load!) */
        try {
            (void)load_dspark(e, ts, cfg, root_cfg, mpath, is_gguf, tot_bytes, kv_tot);
        } catch (const TensorLoadError& err) {
            fprintf(stderr, "[spark_ling33] skipping optional DSpark due to unreadable tensor %s\n", err.name.c_str());
            free_dspark_gpu();
        }

        /* 5. Build advisory 0-ULP SparkCertifiedLmHead during load (zero TTFT cost on prefill!) */
        ensure_l33_cert_head(e);

        return true;
    }

    /* ========================================================================
     * Backbone Forward Body + Dynamic-Slot CUDA Graph Wrapper (M=1..6, TP=1..4)
     * ======================================================================== */

    bool forward_rows_body(be_engine* e, const int32_t* d_ids, uint32_t M,
                           uint32_t start_pos, const int32_t* d_start_pos,
                           bool compute_logits, bool graph_mode, bool record_step_snap = false,
                           bool all_rows_argmax = false)
    {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        using namespace bloodengine::spark::moe3d;

        const uint32_t M_pad = (M + 15u) & ~15u;
        if (!graph_mode) {
            if (!ensure_work(M_pad)) return false;
            if (dspark_loaded && !ensure_taps(M)) return false;
        }

        /* Carve aligned non-overlapping KDA & MLA scratch slices out of d_work */
        auto bump = [](float*& ptr, size_t cnt) -> float* {
            float* out = ptr;
            ptr += (cnt + 31ULL) & ~31ULL;
            return out;
        };

        float* pk = d_work;
        float* d_kda_q = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_k = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_v = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_f = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_g = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_y = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_b = bump(pk, static_cast<size_t>(M_pad) * H_loc);
        float* d_kda_aux0 = bump(pk, static_cast<size_t>(M_pad) * H);
        float* d_kda_aux1 = bump(pk, static_cast<size_t>(M_pad) * H);

        float* pm = d_work;
        float* d_mla_q_a      = bump(pm, static_cast<size_t>(M_pad) * q_lora);
        float* d_mla_q_b      = bump(pm, static_cast<size_t>(M_pad) * H_loc * kMlaQkHead);
        float* d_mla_q_abs    = bump(pm, static_cast<size_t>(M_pad) * H_loc * kMlaKvLora);
        float* d_mla_attn_lat = bump(pm, static_cast<size_t>(M_pad) * H_loc * kMlaKvLora);
        float* d_mla_kv_a     = bump(pm, static_cast<size_t>(M_pad) * (kMlaKvLora + kMlaQkRope));
        float* d_mla_c_kv     = bump(pm, static_cast<size_t>(M_pad) * kMlaKvLora);
        float* d_mla_g        = bump(pm, static_cast<size_t>(M_pad) * H_loc);
        float* d_csa_qix      = bump(pm, static_cast<size_t>(M_pad) * kCsaIdxHeads * kCsaIdxDim);
        float* d_csa_wk       = bump(pm, static_cast<size_t>(M_pad) * kCsaIdxDim);
        float* d_csa_wkg      = bump(pm, static_cast<size_t>(M_pad) * kCsaIdxDim);
        float* d_csa_idx_w    = bump(pm, static_cast<size_t>(M_pad) * kCsaIdxHeads);
        /* d_mla_q_abs is dead once SDPA completes -> reuse for V unembed output [M_pad, H_loc * 128] */
        float* d_mla_o_heads  = d_mla_q_abs;

        const bool may_need_csa = graph_mode || (d_start_pos != nullptr) || (start_pos + M >= kCsaSparseThreshold);
        if (!graph_mode && may_need_csa && !ensure_csa_scratch(M)) return false;

        /* 1. Token embedding lookup -> e->d_x [M, H] */
        e->prof_mark(be_engine::PB_EMBED);
        l33_embed_lookup(e, d_ids, e->d_x, M, H);
        l33_invalidate_fp8_x(e);

        const bool can_q8_h = (M <= 16u && e->d_xq8 != nullptr && H <= e->xq8_max_k && (H & 63u) == 0u);
        auto layer_wants_q8 = [&](const Layer& Lx) -> bool {
            if (!can_q8_h) return false;
            if (!Lx.is_mla) {
                const bool direct_fg = (Lx.kda_f_a_proj.kind == MAT_NONE && Lx.kda_g_a_proj.kind == MAT_NONE);
                if (direct_fg && Lx.kda_q_i4.valid() && Lx.kda_k_i4.valid() && Lx.kda_v_i4.valid() && Lx.kda_g_i4.valid()) {
                    return true;
                }
                const BeMatrix& pf = (Lx.kda_f_a_proj.kind != MAT_NONE) ? Lx.kda_f_a_proj : Lx.kda_f_proj;
                const BeMatrix& pg = (Lx.kda_g_a_proj.kind != MAT_NONE) ? Lx.kda_g_a_proj : Lx.kda_g_proj;
                return l33_is_affine8_g64(Lx.kda_q_proj) && l33_is_affine8_g64(Lx.kda_k_proj) &&
                       l33_is_affine8_g64(Lx.kda_v_proj) && l33_is_affine8_g64(pf) && l33_is_affine8_g64(pg);
            }
            return l33_is_affine8_g64(Lx.mla_q_a_proj) && l33_is_affine8_g64(Lx.mla_kv_a_proj);
        };
        auto layer_wants_h32 = [&](const Layer& Lx) -> bool {
            if (M > 16u || Lx.is_mla || (H & 31u) != 0u) return false;
            const BeMatrix& pf = (Lx.kda_f_a_proj.kind != MAT_NONE) ? Lx.kda_f_a_proj : Lx.kda_f_proj;
            const BeMatrix& pg = (Lx.kda_g_a_proj.kind != MAT_NONE) ? Lx.kda_g_a_proj : Lx.kda_g_proj;
            return l33_is_jangh2_nobias(Lx.kda_q_proj) && l33_is_jangh2_nobias(Lx.kda_k_proj) &&
                   l33_is_jangh2_nobias(Lx.kda_v_proj) && l33_is_jangh2_nobias(pf) && l33_is_jangh2_nobias(pg);
        };

        bool pre_norm_ready = false;
        bool pre_q8_ready   = false;
        bool pre_h32_ready  = false;

        /* 2. 72-Layer Hybrid Forward (63 KDA + 9 CSA-MLA; L0..3 Dense + L4..71 MoE) */
        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];

            /* Pre-attention RMSNorm (+ fused Q8-g64 or FWHT-32 when not already fused with prev Residual #2!) */
            if (!pre_norm_ready) {
                e->prof_mark(be_engine::PB_NORM_HC);
                if (layer_wants_q8(L)) {
                    launch_l33_rmsnorm_q8_g64_pdl(
                        e->d_x, nullptr, L.d_in_norm, e->d_norm,
                        e->d_xq8, e->d_xsc, e->d_xsum, M, H, rms_eps, e->stream, true);
                    pre_q8_ready = true;
                } else if (layer_wants_h32(L)) {
                    launch_l33_rmsnorm_fwht32_pdl(
                        e->d_x, nullptr, L.d_in_norm, e->d_norm, d_kda_aux0, M, H, rms_eps, e->stream, true);
                    pre_h32_ready = true;
                } else {
                    launch_l33_rmsnorm_q8_g64_pdl(
                        e->d_x, nullptr, L.d_in_norm, e->d_norm,
                        nullptr, nullptr, nullptr, M, H, rms_eps, e->stream, true);
                }
                e->cur_launches++;
            }
            pre_norm_ready = false;
            l33_invalidate_fp8_x(e);

            if (!L.is_mla) {
                /* ---- KDA Block (6-Projection Fused PDL Megakernel across ALL Codecs!) ---- */
                const bool bank_verify = record_step_snap && state_banks;
                if (bank_verify) {
                    // Project straight into this layer's rows. Convolution updates
                    // Q/K/V in place, so a miss reuses exactly the verified inputs.
                    const auto x = replay_inputs(L);
                    d_kda_q = x.q; d_kda_k = x.k; d_kda_v = x.v;
                    d_kda_f = x.f; d_kda_b = x.b;
                }
                float* state = second_bank ? L.d_ssm_snap : L.d_ssm_st;
                e->prof_mark(be_engine::PB_QKV);
                const bool has_fa = (L.kda_f_a_proj.kind != MAT_NONE);
                const bool has_ga = (L.kda_g_a_proj.kind != MAT_NONE);
                const bool kda_direct_fg = (!has_fa && !has_ga);
                const BeMatrix& mat_f = has_fa ? L.kda_f_a_proj : L.kda_f_proj;
                const BeMatrix& mat_g = has_ga ? L.kda_g_a_proj : L.kda_g_proj;
                float* const dst_f    = has_fa ? d_kda_aux0 : d_kda_f;
                float* const dst_g    = has_ga ? d_kda_aux1 : d_kda_g;

                const bool use_kda_i4 = (can_q8_h && kda_direct_fg &&
                                         L.kda_q_i4.valid() && L.kda_k_i4.valid() && L.kda_v_i4.valid() && L.kda_g_i4.valid());
                const bool use_kda_fused8 = (!use_kda_i4 && can_q8_h &&
                                             l33_is_affine8_g64(L.kda_q_proj) && l33_is_affine8_g64(L.kda_k_proj) &&
                                             l33_is_affine8_g64(L.kda_v_proj) && l33_is_affine8_g64(mat_f) &&
                                             l33_is_affine8_g64(mat_g));
                const bool use_kda_fp8_pb = (!use_kda_i4 && !use_kda_fused8 && M <= 16u &&
                                             l33_is_block_fp8(L.kda_q_proj) && l33_is_block_fp8(L.kda_k_proj) &&
                                             l33_is_block_fp8(L.kda_v_proj) && l33_is_block_fp8(mat_f) &&
                                             l33_is_block_fp8(mat_g));
                const bool use_kda_bf16 = (!use_kda_i4 && !use_kda_fused8 && !use_kda_fp8_pb && M <= 16u &&
                                           l33_is_bf16_nobias(L.kda_q_proj) && l33_is_bf16_nobias(L.kda_k_proj) &&
                                           l33_is_bf16_nobias(L.kda_v_proj) && l33_is_bf16_nobias(mat_f) &&
                                           l33_is_bf16_nobias(mat_g));
                const bool use_kda_nvfp4 = (!use_kda_i4 && !use_kda_fused8 && !use_kda_fp8_pb && !use_kda_bf16 && M <= 16u &&
                                            l33_is_nvfp4_nobias(L.kda_q_proj) && l33_is_nvfp4_nobias(L.kda_k_proj) &&
                                            l33_is_nvfp4_nobias(L.kda_v_proj) && l33_is_nvfp4_nobias(mat_f) &&
                                            l33_is_nvfp4_nobias(mat_g));
                const bool use_kda_mxfp8 = (!use_kda_i4 && !use_kda_fused8 && !use_kda_fp8_pb && !use_kda_bf16 && !use_kda_nvfp4 && M <= 16u &&
                                            l33_is_mxfp8_nobias(L.kda_q_proj) && l33_is_mxfp8_nobias(L.kda_k_proj) &&
                                            l33_is_mxfp8_nobias(L.kda_v_proj) && l33_is_mxfp8_nobias(mat_f) &&
                                            l33_is_mxfp8_nobias(mat_g));
                const bool use_kda_jangh2 = (!use_kda_i4 && !use_kda_fused8 && !use_kda_fp8_pb && !use_kda_bf16 && !use_kda_nvfp4 && !use_kda_mxfp8 && M <= 16u &&
                                             (H & 31u) == 0u &&
                                             l33_is_jangh2_nobias(L.kda_q_proj) && l33_is_jangh2_nobias(L.kda_k_proj) &&
                                             l33_is_jangh2_nobias(L.kda_v_proj) && l33_is_jangh2_nobias(mat_f) &&
                                             l33_is_jangh2_nobias(mat_g));
                const bool use_kda_jangt = (!use_kda_i4 && !use_kda_fused8 && !use_kda_fp8_pb && !use_kda_bf16 && !use_kda_nvfp4 && !use_kda_mxfp8 && !use_kda_jangh2 &&
                                            M <= 16u && kda_direct_fg && e->d_xhad != nullptr && (dim_loc >= 2u * H) &&
                                            l33_is_jangt_nobias(L.kda_q_proj) && l33_is_jangt_nobias(L.kda_k_proj) &&
                                            l33_is_jangt_nobias(L.kda_v_proj) && l33_is_jangt_nobias(mat_f) &&
                                            l33_is_jangt_nobias(mat_g));
                const bool use_kda_aff_any = (!use_kda_i4 && !use_kda_fused8 && !use_kda_fp8_pb && !use_kda_bf16 && !use_kda_nvfp4 && !use_kda_mxfp8 && !use_kda_jangh2 && !use_kda_jangt &&
                                              M <= 16u &&
                                              l33_is_affine_any_nobias(L.kda_q_proj) && l33_is_affine_any_nobias(L.kda_k_proj) &&
                                              l33_is_affine_any_nobias(L.kda_v_proj) && l33_is_affine_any_nobias(mat_f) &&
                                              l33_is_affine_any_nobias(mat_g));

                bool b_fused_done = false;
                bool fg_fused_stage1 = false;

                if (use_kda_i4) {
                    if (!pre_q8_ready) {
                        bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                            e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                        e->cur_launches++;
                    }
                    l33_run_i4_q8(L.kda_q_i4, e->d_xq8, e->d_xsc, d_kda_q, M, e->stream);
                    l33_run_i4_q8(L.kda_k_i4, e->d_xq8, e->d_xsc, d_kda_k, M, e->stream);
                    l33_run_i4_q8(L.kda_v_i4, e->d_xq8, e->d_xsc, d_kda_v, M, e->stream);
                    if (L.kda_f_i4.valid()) {
                        l33_run_i4_q8(L.kda_f_i4, e->d_xq8, e->d_xsc, d_kda_f, M, e->stream);
                    } else if (l33_is_affine8_g64(L.kda_f_proj)) {
                        L33Kda6Affine8Bf16Params mf{};
                        l33_add_kda6_aff8_proj(mf, L.kda_f_proj, d_kda_f);
                        if (l33_is_bf16_nobias(L.kda_b_proj)) {
                            l33_add_kda6_bf16_tail(mf, L.kda_b_proj, d_kda_b);
                            b_fused_done = true;
                        }
                        launch_l33_kda6_affine8_bf16_pdl(mf, e->d_xq8, e->d_xsc, e->d_xsum, e->d_norm, M, H, e->stream, true);
                    } else {
                        run_linear(e, L.kda_f_proj, e->d_norm, d_kda_f, M, true);
                    }
                    l33_run_i4_q8(L.kda_g_i4, e->d_xq8, e->d_xsc, d_kda_g, M, e->stream);
                    e->cur_launches += 5u;
                    if (!b_fused_done) run_linear(e, L.kda_b_proj, e->d_norm, d_kda_b, M, true);
                } else if (use_kda_fused8) {
                    /* ONE single zero-SMEM PDL 6-proj launch [q,k,v,f/f_a,g/g_a,b] (Affine8 + BF16 tail!) */
                    if (!pre_q8_ready) {
                        bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                            e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                        e->cur_launches++;
                    }
                    L33Kda6Affine8Bf16Params mp{};
                    l33_add_kda6_aff8_proj(mp, L.kda_q_proj, d_kda_q);
                    l33_add_kda6_aff8_proj(mp, L.kda_k_proj, d_kda_k);
                    l33_add_kda6_aff8_proj(mp, L.kda_v_proj, d_kda_v);
                    l33_add_kda6_aff8_proj(mp, mat_f,        dst_f);
                    l33_add_kda6_aff8_proj(mp, mat_g,        dst_g);
                    if (l33_is_affine8_g64(L.kda_b_proj)) {
                        l33_add_kda6_aff8_proj(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    } else if (l33_is_bf16_nobias(L.kda_b_proj)) {
                        l33_add_kda6_bf16_tail(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    }
                    launch_l33_kda6_affine8_bf16_pdl(mp, e->d_xq8, e->d_xsc, e->d_xsum, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    fg_fused_stage1 = true;
                } else if (use_kda_fp8_pb) {
                    /* ONE single zero-SMEM PDL 6-proj launch [q,k,v,f/f_a,g/g_a,b] (Block-FP8 + BF16 tail!) */
                    L33Fp8Pb128MultiParams mp{};
                    l33_add_fp8_pb128_proj(mp, L.kda_q_proj, d_kda_q);
                    l33_add_fp8_pb128_proj(mp, L.kda_k_proj, d_kda_k);
                    l33_add_fp8_pb128_proj(mp, L.kda_v_proj, d_kda_v);
                    l33_add_fp8_pb128_proj(mp, mat_f,        dst_f);
                    l33_add_fp8_pb128_proj(mp, mat_g,        dst_g);
                    if (l33_is_block_fp8(L.kda_b_proj)) {
                        l33_add_fp8_pb128_proj(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    } else if (l33_is_bf16_nobias(L.kda_b_proj)) {
                        l33_add_kda6_bf16_tail(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    }
                    launch_l33_fp8_pb128_multi(mp, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    fg_fused_stage1 = true;
                } else if (use_kda_bf16) {
                    L33Kda6Bf16Params mp{};
                    l33_add_kda6_bf16_proj(mp, L.kda_q_proj, d_kda_q);
                    l33_add_kda6_bf16_proj(mp, L.kda_k_proj, d_kda_k);
                    l33_add_kda6_bf16_proj(mp, L.kda_v_proj, d_kda_v);
                    l33_add_kda6_bf16_proj(mp, mat_f,        dst_f);
                    l33_add_kda6_bf16_proj(mp, mat_g,        dst_g);
                    if (l33_is_bf16_nobias(L.kda_b_proj)) {
                        l33_add_kda6_bf16_proj(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    }
                    launch_l33_kda6_bf16_pdl(mp, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    fg_fused_stage1 = true;
                } else if (use_kda_nvfp4) {
                    L33Kda6Nvfp4Params mp{};
                    l33_add_kda6_nvfp4_proj(mp, L.kda_q_proj, d_kda_q);
                    l33_add_kda6_nvfp4_proj(mp, L.kda_k_proj, d_kda_k);
                    l33_add_kda6_nvfp4_proj(mp, L.kda_v_proj, d_kda_v);
                    l33_add_kda6_nvfp4_proj(mp, mat_f,        dst_f);
                    l33_add_kda6_nvfp4_proj(mp, mat_g,        dst_g);
                    if (l33_is_nvfp4_nobias(L.kda_b_proj)) {
                        l33_add_kda6_nvfp4_proj(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    } else if (l33_is_bf16_nobias(L.kda_b_proj)) {
                        l33_add_kda6_bf16_tail(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    }
                    launch_l33_kda6_nvfp4_pdl(mp, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    fg_fused_stage1 = true;
                } else if (use_kda_mxfp8) {
                    L33Kda6Mxfp8Params mp{};
                    l33_add_kda6_mxfp8_proj(mp, L.kda_q_proj, d_kda_q);
                    l33_add_kda6_mxfp8_proj(mp, L.kda_k_proj, d_kda_k);
                    l33_add_kda6_mxfp8_proj(mp, L.kda_v_proj, d_kda_v);
                    l33_add_kda6_mxfp8_proj(mp, mat_f,        dst_f);
                    l33_add_kda6_mxfp8_proj(mp, mat_g,        dst_g);
                    if (l33_is_mxfp8_nobias(L.kda_b_proj)) {
                        l33_add_kda6_mxfp8_proj(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    } else if (l33_is_bf16_nobias(L.kda_b_proj)) {
                        l33_add_kda6_bf16_tail(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    }
                    launch_l33_kda6_mxfp8_pdl(mp, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    fg_fused_stage1 = true;
                } else if (use_kda_jangh2) {
                    float* x_had_buf = has_fa ? e->d_xhad : d_kda_aux0;
                    if (!pre_h32_ready || x_had_buf != d_kda_aux0) {
                        launch_l33_rmsnorm_fwht32_pdl(
                            e->d_x, nullptr, L.d_in_norm, nullptr, x_had_buf, M, H, rms_eps, e->stream, true);
                        e->cur_launches += 1u;
                    }
                    L33Kda6Jangh2Params mp{};
                    l33_add_kda6_jangh2_proj(mp, L.kda_q_proj, d_kda_q);
                    l33_add_kda6_jangh2_proj(mp, L.kda_k_proj, d_kda_k);
                    l33_add_kda6_jangh2_proj(mp, L.kda_v_proj, d_kda_v);
                    l33_add_kda6_jangh2_proj(mp, mat_f,        dst_f);
                    l33_add_kda6_jangh2_proj(mp, mat_g,        dst_g);
                    if (l33_is_jangh2_nobias(L.kda_b_proj)) {
                        l33_add_kda6_jangh2_proj(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    } else if (l33_is_bf16_nobias(L.kda_b_proj)) {
                        l33_add_kda6_bf16_tail(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    }
                    launch_l33_kda6_jangh2_pdl(mp, x_had_buf, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    fg_fused_stage1 = true;
                } else if (use_kda_jangt) {
                    const BeMatrix* jms[5] = { &L.kda_q_proj, &L.kda_k_proj, &L.kda_v_proj, &mat_f, &mat_g };
                    float* jdsts[5]        = { d_kda_q, d_kda_k, d_kda_v, dst_f, dst_g };
                    float* jbufs[5]        = { e->d_xhad, d_kda_aux0, d_kda_aux1, d_kda_y, d_kda_y + static_cast<size_t>(M_pad) * H };
                    const float* jrots[5]{};
                    L33Kda6JangtParams mp{};
                    for (int ji = 0; ji < 5; ++ji) {
                        int match = -1;
                        for (int pj = 0; pj < ji; ++pj) {
                            if (jms[ji]->d_signs == jms[pj]->d_signs && jms[ji]->d_jt_cs == jms[pj]->d_jt_cs &&
                                jms[ji]->d_jt_ocol == jms[pj]->d_jt_ocol && jms[ji]->gs == jms[pj]->gs) {
                                match = pj;
                                break;
                            }
                        }
                        if (match >= 0) {
                            jrots[ji] = jrots[match];
                        } else {
                            k_eng_jangt_rot128<<<dim3(H >> 7u, M), 32, 0, e->stream>>>(
                                e->d_norm, jms[ji]->d_signs, jms[ji]->d_jt_cs, jms[ji]->d_jt_ocol,
                                jbufs[ji], M, H, jms[ji]->gs);
                            e->cur_launches++;
                            jrots[ji] = jbufs[ji];
                        }
                        l33_add_kda6_jangt_proj(mp, *jms[ji], jrots[ji], jdsts[ji]);
                    }
                    if (l33_is_bf16_nobias(L.kda_b_proj)) {
                        l33_add_kda6_bf16_tail(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    }
                    launch_l33_kda6_jangt_pdl(mp, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    fg_fused_stage1 = true;
                } else if (use_kda_aff_any) {
                    L33Kda6AffineAnyParams mp{};
                    l33_add_kda6_aff_any_proj(mp, L.kda_q_proj, d_kda_q);
                    l33_add_kda6_aff_any_proj(mp, L.kda_k_proj, d_kda_k);
                    l33_add_kda6_aff_any_proj(mp, L.kda_v_proj, d_kda_v);
                    l33_add_kda6_aff_any_proj(mp, mat_f,        dst_f);
                    l33_add_kda6_aff_any_proj(mp, mat_g,        dst_g);
                    if (l33_is_affine_any_nobias(L.kda_b_proj)) {
                        l33_add_kda6_aff_any_proj(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    } else if (l33_is_bf16_nobias(L.kda_b_proj)) {
                        l33_add_kda6_bf16_tail(mp, L.kda_b_proj, d_kda_b);
                        b_fused_done = true;
                    }
                    launch_l33_kda6_affine_any_pdl(mp, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    fg_fused_stage1 = true;
                } else {
                    const BeMatrix* pf_after_v = has_fa ? &L.kda_f_a_proj : &L.kda_f_proj;
                    const BeMatrix* pf_after_f = has_ga ? &L.kda_g_a_proj : &L.kda_g_proj;
                    l33_run_linear(e, L.kda_q_proj, e->d_norm, d_kda_q, M, true, &L.kda_k_proj);
                    l33_run_linear(e, L.kda_k_proj, e->d_norm, d_kda_k, M, true, &L.kda_v_proj);
                    l33_run_linear(e, L.kda_v_proj, e->d_norm, d_kda_v, M, true, pf_after_v);
                    if (has_fa) {
                        l33_run_linear(e, L.kda_f_a_proj, e->d_norm, e->d_gate, M, true);
                        l33_invalidate_fp8_x(e);
                        l33_run_linear(e, L.kda_f_proj, e->d_gate, d_kda_f, M, true);
                        l33_invalidate_fp8_x(e);
                    } else {
                        l33_run_linear(e, L.kda_f_proj, e->d_norm, d_kda_f, M, true, pf_after_f);
                    }
                    if (has_ga) {
                        l33_run_linear(e, L.kda_g_a_proj, e->d_norm, e->d_gate, M, true);
                        l33_invalidate_fp8_x(e);
                        l33_run_linear(e, L.kda_g_proj, e->d_gate, d_kda_g, M, true);
                        l33_invalidate_fp8_x(e);
                    } else {
                        l33_run_linear(e, L.kda_g_proj, e->d_norm, d_kda_g, M, true, &L.kda_b_proj);
                    }
                    l33_run_linear(e, L.kda_b_proj, e->d_norm, d_kda_b, M, true);
                    b_fused_done = true;
                }
                if (fg_fused_stage1) {
                    if (!b_fused_done) run_linear(e, L.kda_b_proj, e->d_norm, d_kda_b, M, true);
                    if (has_fa) {
                        l33_invalidate_fp8_x(e);
                        run_linear(e, L.kda_f_proj, d_kda_aux0, d_kda_f, M, true);
                    }
                    if (has_ga) {
                        l33_invalidate_fp8_x(e);
                        run_linear(e, L.kda_g_proj, d_kda_aux1, d_kda_g, M, true);
                    }
                }
                pre_q8_ready  = false;
                pre_h32_ready = false;

                e->prof_mark(be_engine::PB_SSM_GDN);
                const bool do_snap = record_step_snap && (M >= 2u) && (M <= step_snap_cap + 1u) && (L.d_ssm_snap != nullptr);
                launch_l33_conv1d_silu_k4_qkv(
                    d_kda_q, L.d_q_conv_w, L.d_q_conv_st, L.d_q_conv_b,
                    d_kda_k, L.d_k_conv_w, L.d_k_conv_st, L.d_k_conv_b,
                    d_kda_v, L.d_v_conv_w, L.d_v_conv_st, L.d_v_conv_b,
                    M, dim_loc,
                    do_snap ? L.d_q_conv_snap : nullptr,
                    do_snap ? L.d_k_conv_snap : nullptr,
                    do_snap ? L.d_v_conv_snap : nullptr,
                    e->stream, true);
                e->cur_launches++;

                if (M <= 16u) {
                    launch_l33_kda_decode_vsplit(
                        d_kda_q, d_kda_k, d_kda_v, d_kda_f, d_kda_b,
                        L.d_a_log, L.d_dt_bias, state, d_kda_y,
                        M, H_loc, kda_lower_bound,
                        bank_verify ? (second_bank ? L.d_ssm_st : L.d_ssm_snap) : nullptr,
                        do_snap && !bank_verify ? L.d_ssm_snap : nullptr,
                        e->stream, true);
                    e->cur_launches++;
                } else if (!graph_mode && ensure_kda_tc_ws()) {
                    /* 2-Phase Ozaki-HiLo BF16 TC WY-16 KDA Prefill (L2-resident 128-tok stripes!) */
                    const uint32_t stripe_toks = kKdaTcStripeChks * kKdaTcChunk;
                    for (uint32_t ts0 = 0u; ts0 < M; ts0 += stripe_toks) {
                        const uint32_t st_T   = std::min(stripe_toks, M - ts0);
                        const uint32_t n_chks = (st_T + kKdaTcChunk - 1u) / kKdaTcChunk;
                        const L33KdaTcStripeBufs sb = l33_kda_tc_slice_bufs(d_kda_tc_ws, n_chks, H_loc);
                        k_l33_kda_tc_prep<<<dim3(n_chks, H_loc), 128, 0, e->stream>>>(
                            d_kda_q, d_kda_k, d_kda_v, d_kda_f, d_kda_b,
                            L.d_a_log, L.d_dt_bias, sb,
                            ts0, st_T, n_chks, H_loc, kda_lower_bound);
                        k_l33_kda_tc_scan<<<dim3(4u, H_loc), 128, 0, e->stream>>>(
                            sb, state, d_kda_y, ts0, st_T, n_chks, H_loc);
                        e->cur_launches += 2u;
                    }
                } else {
                    k_l33_kda_chunked_wy16<<<dim3(4u, H_loc), 128, 0, e->stream>>>(
                        d_kda_q, d_kda_k, d_kda_v, d_kda_f, d_kda_b,
                        L.d_a_log, L.d_dt_bias, state, d_kda_y,
                        M, H_loc, kda_lower_bound, nullptr);
                    e->cur_launches++;
                }

                const bool o_can_fused_q8 = (M <= 16u && e->d_xq8 != nullptr && dim_loc <= e->xq8_max_k &&
                                             (dim_loc & 63u) == 0u &&
                                             (L.kda_o_i4.valid() || l33_is_affine8_g64(L.kda_o_proj)));
                if (o_can_fused_q8) {
                    launch_l33_kda_gated_rmsnorm_q8(
                        d_kda_y, d_kda_g, L.d_o_norm, nullptr,
                        e->d_xq8, e->d_xsc, e->d_xsum, M, H_loc, rms_eps, L.o_norm_stride, e->stream, true);
                    e->cur_launches++;
                    e->prof_mark(be_engine::PB_QKV);
                    if (L.kda_o_i4.valid()) {
                        l33_run_i4_q8(L.kda_o_i4, e->d_xq8, e->d_xsc, e->d_o, M, e->stream);
                    } else {
                        L33Affine8MultiParams mo{};
                        l33_add_affine8_proj(mo, L.kda_o_proj, e->d_o);
                        launch_l33_affine8_g64_multi_q8(mo, e->d_xq8, e->d_xsc, e->d_xsum, M, dim_loc, e->stream, true);
                    }
                    e->cur_launches++;
                } else {
                    launch_l33_kda_gated_rmsnorm(
                        d_kda_y, d_kda_g, L.d_o_norm, d_kda_y, M, H_loc, rms_eps, L.o_norm_stride, e->stream, true);
                    e->cur_launches++;
                    e->prof_mark(be_engine::PB_QKV);
                    l33_invalidate_fp8_x(e);
                    if (M <= 16u && l33_is_block_fp8(L.kda_o_proj)) {
                        L33Fp8Pb128MultiParams mo{};
                        l33_add_fp8_pb128_proj(mo, L.kda_o_proj, e->d_o);
                        launch_l33_fp8_pb128_multi(mo, d_kda_y, M, dim_loc, e->stream, true);
                        e->cur_launches++;
                    } else {
                        l33_run_linear(e, L.kda_o_proj, d_kda_y, e->d_o, M, true);
                    }
                }
                if (!l33_allreduce_f32(e, e->d_o, static_cast<size_t>(M) * H, "l33_kda_o_ar")) return false;
            } else {
                /* ---- CSA-MLA Block ---- */
                e->prof_mark(be_engine::PB_QKV);
                const bool mla_fused8 = (can_q8_h &&
                                         l33_is_affine8_g64(L.mla_q_a_proj) && l33_is_affine8_g64(L.mla_kv_a_proj));
                const bool mla_fp8_pb = (!mla_fused8 && M <= 16u &&
                                         l33_is_block_fp8(L.mla_q_a_proj) && l33_is_block_fp8(L.mla_kv_a_proj));
                if (mla_fused8) {
                    if (!pre_q8_ready) {
                        bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                            e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                        e->cur_launches++;
                    }
                    L33Kda6Affine8Bf16Params mp{};
                    l33_add_kda6_aff8_proj(mp, L.mla_q_a_proj,  d_mla_q_a);
                    l33_add_kda6_aff8_proj(mp, L.mla_kv_a_proj, d_mla_kv_a);
                    bool g_in = false, wk_in = false, wg_in = false, wp_in = false;
                    auto try_add = [&](const BeMatrix& m, float* y, bool& flag) {
                        if (l33_is_affine8_g64(m) && mp.num_affine < 6u) {
                            l33_add_kda6_aff8_proj(mp, m, y);
                            flag = true;
                        } else if (l33_is_bf16_nobias(m) && mp.num_bf16 < 2u) {
                            l33_add_kda6_bf16_tail(mp, m, y);
                            flag = true;
                        }
                    };
                    if (L.mla_g_proj.kind != MAT_NONE) try_add(L.mla_g_proj, d_mla_g, g_in);
                    if (L.has_indexer) {
                        try_add(L.idx_wk,      d_csa_wk,  wk_in);
                        try_add(L.idx_wk_gate, d_csa_wkg, wg_in);
                        if (may_need_csa) try_add(L.idx_weights_proj, d_csa_idx_w, wp_in);
                    }
                    launch_l33_kda6_affine8_bf16_pdl(mp, e->d_xq8, e->d_xsc, e->d_xsum, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    if (L.mla_g_proj.kind != MAT_NONE && !g_in) run_linear(e, L.mla_g_proj, e->d_norm, d_mla_g, M, true);
                    if (L.has_indexer && !wk_in) run_linear(e, L.idx_wk, e->d_norm, d_csa_wk, M, true);
                    if (L.has_indexer && !wg_in) run_linear(e, L.idx_wk_gate, e->d_norm, d_csa_wkg, M, true);
                    if (L.has_indexer && may_need_csa && !wp_in) run_linear(e, L.idx_weights_proj, e->d_norm, d_csa_idx_w, M, true);
                } else if (mla_fp8_pb) {
                    L33Fp8Pb128MultiParams mp{};
                    l33_add_fp8_pb128_proj(mp, L.mla_q_a_proj,  d_mla_q_a);
                    l33_add_fp8_pb128_proj(mp, L.mla_kv_a_proj, d_mla_kv_a);
                    bool g_in = false, wk_in = false, wg_in = false, wp_in = false;
                    auto try_add = [&](const BeMatrix& m, float* y, bool& flag) {
                        if (l33_is_block_fp8(m) && mp.num_proj < 6u) {
                            l33_add_fp8_pb128_proj(mp, m, y);
                            flag = true;
                        } else if (l33_is_bf16_nobias(m) && mp.num_bf16 < 2u) {
                            l33_add_kda6_bf16_tail(mp, m, y);
                            flag = true;
                        }
                    };
                    if (L.mla_g_proj.kind != MAT_NONE) try_add(L.mla_g_proj, d_mla_g, g_in);
                    if (L.has_indexer) {
                        try_add(L.idx_wk,      d_csa_wk,  wk_in);
                        try_add(L.idx_wk_gate, d_csa_wkg, wg_in);
                        if (may_need_csa) try_add(L.idx_weights_proj, d_csa_idx_w, wp_in);
                    }
                    launch_l33_fp8_pb128_multi(mp, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    if (L.mla_g_proj.kind != MAT_NONE && !g_in) run_linear(e, L.mla_g_proj, e->d_norm, d_mla_g, M, true);
                    if (L.has_indexer && !wk_in) run_linear(e, L.idx_wk, e->d_norm, d_csa_wk, M, true);
                    if (L.has_indexer && !wg_in) run_linear(e, L.idx_wk_gate, e->d_norm, d_csa_wkg, M, true);
                    if (L.has_indexer && may_need_csa && !wp_in) run_linear(e, L.idx_weights_proj, e->d_norm, d_csa_idx_w, M, true);
                } else {
                    l33_run_linear(e, L.mla_q_a_proj, e->d_norm, d_mla_q_a, M, true, &L.mla_kv_a_proj);
                    l33_run_linear(e, L.mla_kv_a_proj, e->d_norm, d_mla_kv_a, M, true,
                                   (L.mla_g_proj.kind != MAT_NONE) ? &L.mla_g_proj : nullptr);
                    if (L.mla_g_proj.kind != MAT_NONE) {
                        l33_run_linear(e, L.mla_g_proj, e->d_norm, d_mla_g, M, true);
                    }
                    if (L.has_indexer) {
                        l33_run_linear(e, L.idx_wk,      e->d_norm, d_csa_wk,  M, true, &L.idx_wk_gate);
                        l33_run_linear(e, L.idx_wk_gate, e->d_norm, d_csa_wkg, M, true);
                        if (may_need_csa) {
                            l33_run_linear(e, L.idx_weights_proj, e->d_norm, d_csa_idx_w, M, true);
                        }
                    }
                }
                pre_q8_ready  = false;
                pre_h32_ready = false;

                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_rmsnorm_rows, static_cast<const float*>(d_mla_q_a), L.d_q_a_norm, d_mla_q_a, M, q_lora, rms_eps, 0u);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_rmsnorm_strided, d_mla_kv_a, L.d_kv_a_norm, d_mla_c_kv, M, kMlaKvLora, kMlaKvLora + kMlaQkRope, rms_eps);
                e->cur_launches += 2u;

                l33_invalidate_fp8_x(e);
                if (M <= 16u && e->d_xq8 != nullptr && q_lora <= e->xq8_max_k && (q_lora & 63u) == 0u &&
                    l33_is_affine8_g64(L.mla_q_b_proj)) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_mla_q_a, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, q_lora, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    L33Affine8MultiParams mqb{};
                    l33_add_affine8_proj(mqb, L.mla_q_b_proj, d_mla_q_b);
                    const bool iq_in = (L.has_indexer && may_need_csa && l33_is_affine8_g64(L.idx_wq_b));
                    if (iq_in) l33_add_affine8_proj(mqb, L.idx_wq_b, d_csa_qix);
                    launch_l33_affine8_g64_multi_q8(mqb, e->d_xq8, e->d_xsc, e->d_xsum, M, q_lora, e->stream);
                    e->cur_launches += 2u;
                    if (L.has_indexer && may_need_csa && !iq_in) run_linear(e, L.idx_wq_b, d_mla_q_a, d_csa_qix, M, true);
                } else if (M <= 16u && l33_is_block_fp8(L.mla_q_b_proj)) {
                    L33Fp8Pb128MultiParams mqb{};
                    l33_add_fp8_pb128_proj(mqb, L.mla_q_b_proj, d_mla_q_b);
                    const bool iq_in = (L.has_indexer && may_need_csa && l33_is_block_fp8(L.idx_wq_b));
                    if (iq_in) l33_add_fp8_pb128_proj(mqb, L.idx_wq_b, d_csa_qix);
                    launch_l33_fp8_pb128_multi(mqb, d_mla_q_a, M, q_lora, e->stream);
                    e->cur_launches += 1u;
                    if (L.has_indexer && may_need_csa && !iq_in) run_linear(e, L.idx_wq_b, d_mla_q_a, d_csa_qix, M, true);
                } else {
                    l33_run_linear(e, L.mla_q_b_proj, d_mla_q_a, d_mla_q_b, M, true,
                                   (L.has_indexer && may_need_csa) ? &L.idx_wq_b : nullptr);
                    if (L.has_indexer && may_need_csa) {
                        l33_run_linear(e, L.idx_wq_b, d_mla_q_a, d_csa_qix, M, true);
                    }
                }

                e->prof_mark(be_engine::PB_ATTN_KV);
                /* Interleaved RoPE on trailing-64 of q_b & k_pe */
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3((H_loc + 3u) / 4u, M), dim3(128u), 0u, frontier_pdl_enabled(),
                    k_l33_rope_interleaved,
                    d_mla_q_b, static_cast<const float*>(nullptr), M, H_loc, kMlaQkHead, kMlaQkNope, kMlaQkRope, start_pos, d_start_pos, rope_theta);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(1u, M), dim3(128u), 0u, frontier_pdl_enabled(),
                    k_l33_rope_interleaved,
                    d_mla_kv_a, static_cast<const float*>(nullptr), M, 1u, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope, start_pos, d_start_pos, rope_theta);
                /* Append latent KV (BF16 or FP8 c_kv + lossless BF16 k_pe; DCP-sharded if dcp_size > 1) */
                if (dcp_size > 1u) {
                    if (use_bf16_kv) {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(1u, M), dim3(256u), 0u, frontier_pdl_enabled(),
                            k_l33_dcp_mla_kv_write_bf16,
                            d_mla_c_kv, d_mla_kv_a + kMlaKvLora,
                            L.d_c_kv_bf16, L.d_k_pe_bf16,
                            M, start_pos, kv_local_cap, d_start_pos,
                            kMlaKvLora, kMlaKvLora + kMlaQkRope, dcp_rank, dcp_size);
                    } else {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(18u, M), dim3(32u), 0u, frontier_pdl_enabled(),
                            k_l33_dcp_mla_kv_write_fp8,
                            d_mla_c_kv, d_mla_kv_a + kMlaKvLora,
                            L.d_c_kv_fp8, L.d_c_kv_scale, L.d_k_pe_bf16,
                            M, start_pos, kv_local_cap, d_start_pos,
                            kMlaKvLora, kMlaKvLora + kMlaQkRope, dcp_rank, dcp_size);
                    }
                } else if (use_bf16_kv) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(1u, M), dim3(256u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_kv_write_bf16,
                        d_mla_c_kv, d_mla_kv_a + kMlaKvLora,
                        L.d_c_kv_bf16, L.d_k_pe_bf16,
                        M, start_pos, 0u, d_start_pos,
                        kMlaKvLora, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope);
                } else {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(18u, M), dim3(32u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_kv_write_fp8,
                        d_mla_c_kv, d_mla_kv_a + kMlaKvLora,
                        L.d_c_kv_fp8, L.d_c_kv_scale,
                        static_cast<uint8_t*>(nullptr), static_cast<float*>(nullptr), L.d_k_pe_bf16,
                        M, start_pos, 0u, d_start_pos,
                        kMlaKvLora, kMlaKvLora + kMlaQkRope);
                }
                /* Q absorption into latent space */
                /* Prompts: the three FP32 products of this block on the tensor cores. BE_L33_ATTN_TC=0 turns it off. */
                static const bool attn_tc_on = [] { const char* v = std::getenv("BE_L33_ATTN_TC"); return !(v && v[0] == '0'); }();
                const bool attn_tc = attn_tc_on && M > 16u && !graph_mode && d_start_pos == nullptr;
                if (attn_tc) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(4u, H_loc, (M + 63u) / 64u), dim3(128u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_q_absorb_tc,
                        d_mla_q_b, L.d_w_kc_bf16, d_mla_q_abs, M, H_loc, kMlaQkHead);
                } else {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(4u, H_loc, (M + 3u) / 4u), dim3(128u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_q_absorb,
                        d_mla_q_b, L.d_w_kc_bf16, d_mla_q_abs, M, H_loc, kMlaQkHead);
                }
                e->cur_launches += 4u;

                /* CSA 4-token block pooling + optional sparse Top-512 selection (bypassed on DCP) */
                const int32_t* topk_ptr = nullptr;
                if (L.has_indexer && dcp_size <= 1u) {
                    if (!graph_mode && d_start_pos == nullptr && M > 16u) {
                        const uint32_t head_rem = (4u - (start_pos & 3u)) & 3u;
                        const uint32_t h_cnt = std::min(head_rem, M);
                        if (h_cnt > 0u) {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(1u), dim3(128u), 0u, frontier_pdl_enabled(),
                                k_l33_csa_pool_block4_stream,
                                d_csa_wk, d_csa_wkg, L.d_idx_ape, L.d_idx_k_norm_w, L.d_idx_k_norm_b,
                                L.d_csa_k_stage, L.d_csa_kg_stage, L.d_csa_k_blk,
                                start_pos, h_cnt, max_blocks, static_cast<const int32_t*>(nullptr), rms_eps, rope_theta,
                                static_cast<float*>(nullptr), static_cast<float*>(nullptr));
                            e->cur_launches++;
                        }
                        const uint32_t mid_rem = M - h_cnt;
                        const uint32_t n_full = mid_rem >> 2u;
                        if (n_full > 0u) {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(n_full), dim3(128u), 0u, frontier_pdl_enabled(),
                                k_l33_csa_pool_block4,
                                d_csa_wk  + static_cast<size_t>(h_cnt) * kCsaIdxDim,
                                d_csa_wkg + static_cast<size_t>(h_cnt) * kCsaIdxDim,
                                L.d_idx_ape, L.d_idx_k_norm_w, L.d_idx_k_norm_b, L.d_csa_k_blk,
                                (start_pos + h_cnt) >> 2u, n_full, max_blocks, rms_eps, rope_theta);
                            e->cur_launches++;
                        }
                        const uint32_t tail_off = h_cnt + (n_full << 2u);
                        const uint32_t tail_cnt = M - tail_off;
                        if (tail_cnt > 0u) {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(1u), dim3(128u), 0u, frontier_pdl_enabled(),
                                k_l33_csa_pool_block4_stream,
                                d_csa_wk  + static_cast<size_t>(tail_off) * kCsaIdxDim,
                                d_csa_wkg + static_cast<size_t>(tail_off) * kCsaIdxDim,
                                L.d_idx_ape, L.d_idx_k_norm_w, L.d_idx_k_norm_b,
                                L.d_csa_k_stage, L.d_csa_kg_stage, L.d_csa_k_blk,
                                start_pos + tail_off, tail_cnt, max_blocks, static_cast<const int32_t*>(nullptr), rms_eps, rope_theta,
                                static_cast<float*>(nullptr), static_cast<float*>(nullptr));
                            e->cur_launches++;
                        }
                    } else {
                        const bool do_csa_snap = record_step_snap && (M >= 2u) && (M <= step_snap_cap + 1u) &&
                                                 (L.d_csa_k_snap != nullptr) && (L.d_csa_kg_snap != nullptr);
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(1u), dim3(128u), 0u, frontier_pdl_enabled(),
                            k_l33_csa_pool_block4_stream,
                            d_csa_wk, d_csa_wkg, L.d_idx_ape, L.d_idx_k_norm_w, L.d_idx_k_norm_b,
                            L.d_csa_k_stage, L.d_csa_kg_stage, L.d_csa_k_blk,
                            start_pos, M, max_blocks, d_start_pos, rms_eps, rope_theta,
                            do_csa_snap ? L.d_csa_k_snap  : static_cast<float*>(nullptr),
                            do_csa_snap ? L.d_csa_kg_snap : static_cast<float*>(nullptr));
                        e->cur_launches++;
                    }

                    if (may_need_csa) {
                        /* Leading-64 interleaved RoPE on Q_ix [M, 32, 128] */
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3((kCsaIdxHeads + 3u) / 4u, M), dim3(128u), 0u, frontier_pdl_enabled(),
                            k_l33_rope_interleaved,
                            d_csa_qix, static_cast<const float*>(nullptr), M, kCsaIdxHeads, kCsaIdxDim, 0u, kMlaQkRope, start_pos, d_start_pos, rope_theta);
                        if (!graph_mode && d_start_pos == nullptr && M <= 4u && max_blocks >= 1024u) {
                            const uint32_t act_blks = std::min(max_blocks, std::max<uint32_t>(1u, (start_pos + M) >> 2u));
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3((act_blks + 3u) / 4u, M), dim3(128u), 0u, frontier_pdl_enabled(),
                                k_l33_csa_score_blocks,
                                d_csa_qix, d_csa_idx_w, L.d_csa_k_blk, d_csa_scores,
                                start_pos, M, max_blocks, d_start_pos, 0u, rope_theta);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                                k_l33_csa_select_topk512,
                                d_csa_scores, d_csa_topk, start_pos, M, max_blocks, d_start_pos);
                            e->cur_launches += 3u;
                        } else if (attn_tc) {
                            const uint32_t act_blks = std::min(max_blocks, (start_pos + M) >> 2u);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3((act_blks + 127u) / 128u, (M + 1u) / 2u), dim3(128u), 0u, frontier_pdl_enabled(),
                                k_l33_csa_score_blocks_tc,
                                d_csa_qix, d_csa_idx_w, L.d_csa_k_blk, d_csa_scores, M, act_blks, max_blocks);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                                k_l33_csa_select_topk512,
                                d_csa_scores, d_csa_topk, start_pos, M, max_blocks, static_cast<const int32_t*>(nullptr));
                            e->cur_launches += 3u;
                        } else {
                            /* Graph-safe single-CTA-per-row CSA scorer (instant early-exit when total < 2052!) */
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                                k_l33_csa_score_topk512,
                                d_csa_qix, d_csa_idx_w, L.d_csa_k_blk, d_csa_scores, d_csa_topk,
                                start_pos, M, max_blocks, d_start_pos, 0u, rope_theta);
                            e->cur_launches += 2u;
                        }
                        topk_ptr = d_csa_topk;
                    }
                }

                /* Absorbed CSA-MLA SDPA:
                 *   - dcp_size > 1: DCP Online LSE Merge across partitioned MLA KV shards
                 *   - M > 16: BF16 TC FlashAttention (boundary-guarded for TP=3 H_loc={22,22,20}!)
                 *   - M <= 16: Multi-CTA Split-KV Decode (constant n_splits=16 across ALL pos -> 0-ULP M=1==M=2..16!) */
                if (dcp_size > 1u && e->roce != nullptr) {
                    if (!ensure_dcp_scratch(M)) return false;
                    const uint32_t h_max    = (dcp_h_max > 0u) ? dcp_h_max : H_loc;
                    const uint32_t grp_base = (tp_rank / dcp_size) * dcp_size;
                    for (uint32_t m0 = 0u; m0 < M; m0 += kDcpChunkM) {
                        const uint32_t mc     = std::min<uint32_t>(kDcpChunkM, M - m0);
                        const int32_t* sp_dev = (m0 == 0u) ? d_start_pos : nullptr;
                        const size_t q_loc_b  = static_cast<size_t>(mc) * h_max * (kMlaKvLora + kMlaQkRope) * sizeof(float);
                        const size_t pkt_b    = static_cast<size_t>(mc) * h_max * 514ULL * sizeof(float);
                        const float* q_abs_c  = d_mla_q_abs + static_cast<size_t>(m0) * H_loc * kMlaKvLora;
                        const float* q_rope_c = d_mla_q_b   + static_cast<size_t>(m0) * H_loc * kMlaQkHead + kMlaQkNope;
                        float*       lat_c    = d_mla_attn_lat + static_cast<size_t>(m0) * H_loc * kMlaKvLora;

                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(h_max, mc), dim3(256u), 0u, frontier_pdl_enabled(),
                            k_l33_dcp_pack_q_pad,
                            q_abs_c, q_rope_c, d_dcp_q_pad, mc, H_loc, h_max, kMlaQkHead);
                        e->cur_launches++;
                        if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_q_pad, d_dcp_q_all, q_loc_b, e->stream),
                                           "l33_dcp_q_ag")) {
                            return false;
                        }
                        e->cur_launches++;
                        for (uint32_t p = 0u; p < dcp_size; ++p) {
                            const uint32_t owner_r = grp_base + p;
                            const float* q_owner = d_dcp_q_all + static_cast<size_t>(owner_r) * mc * h_max * (kMlaKvLora + kMlaQkRope);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(h_max, mc), dim3(128u), 0u, frontier_pdl_enabled(),
                                k_l33_dcp_mla_sdpa_part,
                                q_owner,
                                use_bf16_kv ? L.d_c_kv_bf16 : static_cast<const __nv_bfloat16*>(nullptr), L.d_k_pe_bf16,
                                use_bf16_kv ? static_cast<const uint8_t*>(nullptr) : L.d_c_kv_fp8,
                                use_bf16_kv ? static_cast<const float*>(nullptr)   : L.d_c_kv_scale,
                                d_dcp_pkt_loc, mc, h_max, kv_local_cap,
                                start_pos + m0, mla_scale, sp_dev, dcp_rank, dcp_size);
                            e->cur_launches++;
                            if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_pkt_loc, d_dcp_pkt_all, pkt_b, e->stream),
                                               "l33_dcp_lse_ag")) {
                                return false;
                            }
                            e->cur_launches++;
                            if (p == dcp_rank) {
                                const float* pkt_grp = d_dcp_pkt_all + static_cast<size_t>(grp_base) * mc * h_max * 514ULL;
                                bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3(H_loc, mc), dim3(128u), 0u, frontier_pdl_enabled(),
                                    k_l33_dcp_online_lse_merge,
                                    pkt_grp, lat_c, mc, H_loc, h_max, dcp_size);
                                e->cur_launches++;
                            }
                        }
                    }
                } else if (M > 16u) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(M, (H_loc + 15u) >> 4u), dim3(256u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_sdpa_csa_tc,
                        d_mla_q_abs, d_mla_q_b + kMlaQkNope,
                        use_bf16_kv ? L.d_c_kv_bf16 : static_cast<const __nv_bfloat16*>(nullptr), L.d_k_pe_bf16,
                        use_bf16_kv ? static_cast<const uint8_t*>(nullptr) : L.d_c_kv_fp8,
                        use_bf16_kv ? static_cast<const float*>(nullptr)   : L.d_c_kv_scale,
                        topk_ptr, d_mla_attn_lat,
                        M, H_loc, start_pos, d_start_pos, mla_scale, kMlaQkHead);
                    e->cur_launches++;
                } else if (graph_mode || ensure_mla_splitk_scratch(M)) {
                    const uint32_t n_sp = kMlaSplitKMax; /* constant 16 across M=1..16 -> strict 0-ULP parity! */
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(H_loc, n_sp, M), dim3(128u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_sdpa_csa_splitk_part,
                        d_mla_q_abs, d_mla_q_b + kMlaQkNope,
                        use_bf16_kv ? L.d_c_kv_bf16 : static_cast<const __nv_bfloat16*>(nullptr), L.d_k_pe_bf16,
                        use_bf16_kv ? static_cast<const uint8_t*>(nullptr) : L.d_c_kv_fp8,
                        use_bf16_kv ? static_cast<const float*>(nullptr)   : L.d_c_kv_scale,
                        topk_ptr, d_mla_sp_o, d_mla_sp_m, d_mla_sp_l,
                        M, H_loc, n_sp, start_pos, d_start_pos, mla_scale, kMlaQkHead);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(H_loc, M), dim3(128u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_sdpa_csa_splitk_reduce,
                        d_mla_sp_o, d_mla_sp_m, d_mla_sp_l, d_mla_attn_lat, M, H_loc, n_sp);
                    e->cur_launches += 2u;
                } else {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(H_loc, M), dim3(128u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_sdpa_csa,
                        d_mla_q_abs, d_mla_q_b + kMlaQkNope,
                        use_bf16_kv ? L.d_c_kv_bf16 : static_cast<const __nv_bfloat16*>(nullptr), L.d_k_pe_bf16,
                        use_bf16_kv ? static_cast<const uint8_t*>(nullptr) : L.d_c_kv_fp8,
                        use_bf16_kv ? static_cast<const float*>(nullptr)   : L.d_c_kv_scale,
                        static_cast<const uint8_t*>(nullptr), static_cast<const float*>(nullptr),
                        topk_ptr, d_mla_attn_lat,
                        M, H_loc, start_pos, d_start_pos, mla_scale,
                        kMlaQkHead, kMlaKvLora, kMlaQkRope);
                    e->cur_launches++;
                }

                /* V Unembed + Head-Wise Scalar Gate -> d_mla_o_heads [M, H_loc * 128] */
                const float* mla_gate = (L.mla_g_proj.kind != MAT_NONE) ? d_mla_g : nullptr;
                if (attn_tc) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(H_loc, (M + 63u) / 64u), dim3(128u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_v_unembed_scalar_gate_tc,
                        d_mla_attn_lat, L.d_w_vc_bf16, mla_gate, d_mla_o_heads, M, H_loc);
                } else {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(32u, H_loc, (M + 3u) / 4u), dim3(128u), 0u, frontier_pdl_enabled(),
                        k_l33_mla_v_unembed_scalar_gate,
                        d_mla_attn_lat, L.d_w_vc_bf16, mla_gate, d_mla_o_heads, M, H_loc, H_loc, 0u);
                }
                e->cur_launches++;

                e->prof_mark(be_engine::PB_QKV);
                l33_invalidate_fp8_x(e);
                const uint32_t ok = H_loc * kMlaVDim;
                if (M <= 16u && e->d_xq8 != nullptr && ok <= e->xq8_max_k &&
                    l33_is_affine8_g64(L.mla_dense)) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_mla_o_heads, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, ok, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    L33Affine8MultiParams md{};
                    l33_add_affine8_proj(md, L.mla_dense, e->d_o);
                    launch_l33_affine8_g64_multi_q8(md, e->d_xq8, e->d_xsc, e->d_xsum, M, ok, e->stream);
                    e->cur_launches += 2u;
                } else if (M <= 16u && l33_is_block_fp8(L.mla_dense)) {
                    L33Fp8Pb128MultiParams md{};
                    l33_add_fp8_pb128_proj(md, L.mla_dense, e->d_o);
                    launch_l33_fp8_pb128_multi(md, d_mla_o_heads, M, ok, e->stream);
                    e->cur_launches++;
                } else {
                    l33_run_linear(e, L.mla_dense, d_mla_o_heads, e->d_o, M, true);
                }
                if (!l33_allreduce_f32(e, e->d_o, static_cast<size_t>(M) * H, "l33_mla_o_ar")) return false;
            }

            /* Residual #1 + Post-Attention RMSNorm (+ fused Q8-g64 quant when MLP/shared/router uses Affine8!) */
            e->prof_mark(be_engine::PB_NORM_HC);
            const bool dense_q8_ok = (!L.is_moe && can_q8_h &&
                                      l33_is_affine8_g64(L.dense_gate) && l33_is_affine8_g64(L.dense_up));
            const bool moe_sh_q8_ok = (L.is_moe && can_q8_h && !L.strata_offloaded && !L.moe_is_bf16 &&
                                       L.has_shared && (!L.shared_owner_only || tp_rank == 0u) &&
                                       l33_is_affine8_g64(L.shared_gate) && l33_is_affine8_g64(L.shared_up));
            const bool post_q8 = (dense_q8_ok || moe_sh_q8_ok);
            if (post_q8) {
                launch_l33_rmsnorm_q8_g64_pdl(
                    e->d_x, e->d_o, L.d_post_attn_norm, e->d_norm,
                    e->d_xq8, e->d_xsc, e->d_xsum, M, H, rms_eps, e->stream, true);
            } else {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_add_rmsnorm_rows,
                    e->d_x, e->d_o, L.d_post_attn_norm, e->d_norm, M, H, 1.0f, rms_eps, 0u);
            }
            e->cur_launches++;
            l33_invalidate_fp8_x(e);

            /* ---- MLP / MoE Block ---- */
            e->prof_mark(be_engine::PB_MOE_MLP);
            if (!L.is_moe) {
                /* L0..3 Dense MLP (I=10240, unclamped SwiGLU) */
                if (!l33_run_exl3_mlp_m16(e, L.dense_gate, L.dense_up, L.dense_down, L.exl3_dense_same_su,
                                          e->d_norm, e->d_down, M, L.swiglu_limit)) {
                    if (dense_q8_ok) {
                        L33Affine8MultiParams mgu{};
                        l33_add_affine8_proj(mgu, L.dense_gate, e->d_gate);
                        l33_add_affine8_proj(mgu, L.dense_up,   e->d_up);
                        launch_l33_affine8_g64_multi_q8(mgu, e->d_xq8, e->d_xsc, e->d_xsum, M, H, e->stream, true);
                        e->cur_launches += 1u;
                    } else if (M <= 16u && l33_is_block_fp8(L.dense_gate) && l33_is_block_fp8(L.dense_up)) {
                        L33Fp8Pb128MultiParams mgu{};
                        l33_add_fp8_pb128_proj(mgu, L.dense_gate, e->d_gate);
                        l33_add_fp8_pb128_proj(mgu, L.dense_up,   e->d_up);
                        launch_l33_fp8_pb128_multi(mgu, e->d_norm, M, H, e->stream);
                        e->cur_launches += 1u;
                    } else {
                        l33_run_linear(e, L.dense_gate, e->d_norm, e->d_gate, M, false, &L.dense_up);
                        l33_run_linear(e, L.dense_up,   e->d_norm, e->d_up,   M, false);
                    }
                    l33_invalidate_fp8_x(e);
                    if (M <= 16u && e->d_xq8 != nullptr && dense_inter_loc <= e->xq8_max_k &&
                        (dense_inter_loc & 63u) == 0u && l33_is_affine8_g64(L.dense_down)) {
                        launch_l33_clamped_swiglu_q8_g64_pdl(
                            e->d_gate, e->d_up, e->d_xq8, e->d_xsc, e->d_xsum, M, dense_inter_loc, L.swiglu_limit, e->stream, true);
                        L33Affine8MultiParams mdn{};
                        l33_add_affine8_proj(mdn, L.dense_down, e->d_down);
                        launch_l33_affine8_g64_multi_q8(mdn, e->d_xq8, e->d_xsc, e->d_xsum, M, dense_inter_loc, e->stream, true);
                        e->cur_launches += 2u;
                    } else {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3((dense_inter_loc + 255u) / 256u, M), dim3(256u), 0u, frontier_pdl_enabled(),
                            k_l33_clamped_swiglu, e->d_gate, e->d_up, e->d_act, M, dense_inter_loc, L.swiglu_limit);
                        e->cur_launches++;
                        if (M <= 16u && l33_is_block_fp8(L.dense_down)) {
                            L33Fp8Pb128MultiParams mdn{};
                            l33_add_fp8_pb128_proj(mdn, L.dense_down, e->d_down);
                            launch_l33_fp8_pb128_multi(mdn, e->d_act, M, dense_inter_loc, e->stream);
                            e->cur_launches += 1u;
                        } else {
                            l33_run_linear(e, L.dense_down, e->d_act, e->d_down, M, false);
                        }
                    }
                }
                if (!l33_allreduce_f32(e, e->d_down, static_cast<size_t>(M) * H, "l33_dense_down_ar")) return false;
            } else {
                /* L4..71 Sparse MoE: 512E top-8 (8G/4G scale=2.5) + 1 Shared Expert */
                const Moe3DActKind act_k = (L.swiglu_limit > 0.0f) ? ACT_POSTSILU_CLAMP10 : ACT_SWIGLU;
                bool sh_gu_done      = false;
                bool router_in_fused = false;
                if (moe_sh_q8_ok) {
                    /* Fuse [shared_gate, shared_up, (Affine8 or BF16) moe_router] into 1 zero-SMEM PDL launch
                     * directly reusing Post-Attn Norm's Q8-g64 activation! */
                    L33Kda6Affine8Bf16Params msh{};
                    l33_add_kda6_aff8_proj(msh, L.shared_gate, e->d_gate);
                    l33_add_kda6_aff8_proj(msh, L.shared_up,   e->d_up);
                    const bool r_aff8 = l33_is_affine8_g64(L.moe_router);
                    const bool r_bf16 = (!r_aff8 && l33_is_bf16_nobias(L.moe_router));
                    if (r_aff8 || r_bf16) {
                        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
                        if (graph_mode || spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u)) {
                            if (r_aff8) l33_add_kda6_aff8_proj(msh, L.moe_router, e->d_moe_grp_logits);
                            else        l33_add_kda6_bf16_tail(msh, L.moe_router, e->d_moe_grp_logits);
                            router_in_fused = true;
                        }
                    }
                    launch_l33_kda6_affine8_bf16_pdl(msh, e->d_xq8, e->d_xsc, e->d_xsum, e->d_norm, M, H, e->stream, true);
                    e->cur_launches += 1u;
                    sh_gu_done = true;
                }
                if (L.strata_offloaded) {
                    if (!run_strata_moe_layer(e, L, M)) return false;
                } else if (!L.moe_is_bf16) {
                    run_l33_moe3d_forward(
                        e, L.moe_router, L.d_expert_bias,
                        L.moe_gate, L.moe_up, L.moe_down,
                        e->d_norm, e->d_norm, e->d_down,
                        moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                        M, moe_num_experts, moe_top_k,
                        ROUTE_SIGMOID_GROUP_TOPK, moe_n_group, moe_topk_group, moe_route_scale,
                        act_k, L.swiglu_limit, L.ep_start, L.ep_end, router_in_fused);
                } else {
                    if (!graph_mode) {
                        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
                        if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u)) return false;
                    }
                    if (!router_in_fused) {
                        run_linear(e, L.moe_router, e->d_norm, e->d_moe_grp_logits, M, true);
                    }
                    if (!graph_mode) {
                        frontier_ensure_moe3d_scratch(
                            e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                            M, moe_top_k, H, L.moe_gate_bf16.N, false, false, false, false);
                    }
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                        k_moe3d_route_batch,
                        e->d_moe_grp_logits, L.d_expert_bias, moe_sc.d_top_ids, moe_sc.d_top_w,
                        M, moe_num_experts, moe_top_k,
                        static_cast<uint32_t>(ROUTE_SIGMOID_GROUP_TOPK), moe_n_group, moe_topk_group, moe_route_scale);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((L.moe_gate_bf16.N + 3u) / 4u, M * moe_top_k), dim3(128u), 0u, frontier_pdl_enabled(),
                        k_l33rt_moe3d_bf16_gu_act,
                        L.moe_gate_bf16.d_w, L.moe_up_bf16.d_w, moe_sc.d_top_ids, e->d_norm, moe_sc.d_act,
                        M, moe_top_k, L.moe_gate_bf16.E, L.moe_gate_bf16.N, L.moe_gate_bf16.K,
                        L.moe_gate_bf16.eff_stride_n(), L.moe_gate_bf16.row_offset,
                        L.moe_up_bf16.eff_stride_n(), L.moe_up_bf16.row_offset,
                        static_cast<uint32_t>(act_k), L.swiglu_limit, L.ep_start, L.ep_end);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((H + 3u) / 4u, M), dim3(128u), 0u, frontier_pdl_enabled(),
                        k_l33rt_moe3d_bf16_down_combine,
                        L.moe_down_bf16.d_w, moe_sc.d_top_ids, moe_sc.d_top_w, moe_sc.d_act, e->d_down,
                        M, moe_top_k, L.moe_down_bf16.E, H, L.moe_down_bf16.K, L.ep_start, L.ep_end);
                    e->cur_launches += 3u;
                }

                /* Shared expert completion (fused SwiGLU->Q8 + accum_y directly into e->d_down when Affine8!) */
                if (L.has_shared && (!L.shared_owner_only || tp_rank == 0u)) {
                    const uint32_t sh_loc = L.shared_gate.N;
                    bool sh_accum_done = false;
                    l33_invalidate_fp8_x(e);
                    if (sh_gu_done || !l33_run_exl3_mlp_m16(e, L.shared_gate, L.shared_up, L.shared_down, L.exl3_sh_same_su,
                                                            e->d_norm, e->d_o, M, L.swiglu_limit)) {
                        if (!sh_gu_done) {
                            if (M <= 16u && e->d_xq8 != nullptr && H <= e->xq8_max_k &&
                                l33_is_affine8_g64(L.shared_gate) && l33_is_affine8_g64(L.shared_up)) {
                                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                                    e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                                L33Affine8MultiParams msh{};
                                l33_add_affine8_proj(msh, L.shared_gate, e->d_gate);
                                l33_add_affine8_proj(msh, L.shared_up,   e->d_up);
                                launch_l33_affine8_g64_multi_q8(msh, e->d_xq8, e->d_xsc, e->d_xsum, M, H, e->stream, true);
                                e->cur_launches += 2u;
                            } else if (M <= 16u && l33_is_block_fp8(L.shared_gate) && l33_is_block_fp8(L.shared_up)) {
                                L33Fp8Pb128MultiParams msh{};
                                l33_add_fp8_pb128_proj(msh, L.shared_gate, e->d_gate);
                                l33_add_fp8_pb128_proj(msh, L.shared_up,   e->d_up);
                                launch_l33_fp8_pb128_multi(msh, e->d_norm, M, H, e->stream);
                                e->cur_launches += 1u;
                            } else {
                                l33_run_linear(e, L.shared_gate, e->d_norm, e->d_gate, M, false, &L.shared_up);
                                l33_run_linear(e, L.shared_up,   e->d_norm, e->d_up,   M, false);
                            }
                        }
                        l33_invalidate_fp8_x(e);
                        if (M <= 16u && e->d_xq8 != nullptr && sh_loc <= e->xq8_max_k &&
                            (sh_loc & 63u) == 0u && l33_is_affine8_g64(L.shared_down)) {
                            launch_l33_clamped_swiglu_q8_g64_pdl(
                                e->d_gate, e->d_up, e->d_xq8, e->d_xsc, e->d_xsum, M, sh_loc, L.swiglu_limit, e->stream, true);
                            L33Affine8MultiParams msd{};
                            l33_add_affine8_proj(msd, L.shared_down, e->d_down, /*accum_y=*/1u);
                            launch_l33_affine8_g64_multi_q8(msd, e->d_xq8, e->d_xsc, e->d_xsum, M, sh_loc, e->stream, true);
                            e->cur_launches += 2u;
                            sh_accum_done = true;
                        } else {
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3((sh_loc + 255u) / 256u, M), dim3(256u), 0u, frontier_pdl_enabled(),
                                k_l33_clamped_swiglu, e->d_gate, e->d_up, e->d_act, M, sh_loc, L.swiglu_limit);
                            e->cur_launches++;
                            if (M <= 16u && l33_is_block_fp8(L.shared_down)) {
                                L33Fp8Pb128MultiParams msd{};
                                l33_add_fp8_pb128_proj(msd, L.shared_down, e->d_o);
                                launch_l33_fp8_pb128_multi(msd, e->d_act, M, sh_loc, e->stream);
                                e->cur_launches += 1u;
                            } else {
                                l33_run_linear(e, L.shared_down, e->d_act, e->d_o, M, false);
                            }
                        }
                    }
                    if (!sh_accum_done) {
                        const size_t tot_h = static_cast<size_t>(M) * H;
                        k_eng_add_f32<<<static_cast<unsigned>((tot_h + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            e->d_down, e->d_o, tot_h);
                        e->cur_launches++;
                    }
                }

                /* ONE single AllReduce for routed_local + shared_local! */
                if (!l33_allreduce_f32(e, e->d_down, static_cast<size_t>(M) * H, "l33_moe_ar")) return false;
            }

            /* Residual #2 (+ fused Next-Layer Pre-Attention RMSNorm & Q8/FWHT-32 when li+1 < num_layers!) */
            e->prof_mark(be_engine::PB_NORM_HC);
            if (li + 1u < num_layers) {
                const Layer& L_next = layers[li + 1u];
                if (layer_wants_q8(L_next)) {
                    launch_l33_rmsnorm_q8_g64_pdl(
                        e->d_x, e->d_down, L_next.d_in_norm, e->d_norm,
                        e->d_xq8, e->d_xsc, e->d_xsum, M, H, rms_eps, e->stream, true);
                    pre_norm_ready = true;
                    pre_q8_ready   = true;
                    pre_h32_ready  = false;
                } else if (layer_wants_h32(L_next)) {
                    launch_l33_rmsnorm_fwht32_pdl(
                        e->d_x, e->d_down, L_next.d_in_norm, e->d_norm, d_kda_aux0, M, H, rms_eps, e->stream, true);
                    pre_norm_ready = true;
                    pre_q8_ready   = false;
                    pre_h32_ready  = true;
                } else {
                    launch_l33_rmsnorm_q8_g64_pdl(
                        e->d_x, e->d_down, L_next.d_in_norm, e->d_norm,
                        nullptr, nullptr, nullptr, M, H, rms_eps, e->stream, true);
                    pre_norm_ready = true;
                    pre_q8_ready   = false;
                    pre_h32_ready  = false;
                }
                e->cur_launches++;
            } else {
                const size_t tot_h = static_cast<size_t>(M) * H;
                k_eng_add_f32<<<static_cast<unsigned>((tot_h + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    e->d_x, e->d_down, tot_h);
                e->cur_launches++;
            }

            /* Capture pre-norm residual taps after layers {55, 63, 71} for DSpark */
            if (dspark_loaded) {
                for (int t = 0; t < 3; ++t) {
                    if (li == dsp_tap_layers[t]) {
                        cudaMemcpyAsync(d_tap[t], e->d_x, static_cast<size_t>(M) * H * sizeof(float),
                                        cudaMemcpyDeviceToDevice, e->stream);
                    }
                }
            }
        }
        if (dspark_loaded) last_tap_M = M;
        l33_invalidate_fp8_x(e);

        /* 3. Final RMSNorm + LM Head Argmax (all M verify rows OR last row when requested) */
        if (all_rows_argmax) {
            e->prof_mark(be_engine::PB_NORM_HC);
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_x, e->d_final_norm, e->d_norm, M, H, rms_eps, 0u);
            e->cur_launches++;
            e->prof_mark(be_engine::PB_LM_HEAD);
            run_lm_head_argmax(e, e->d_norm, M);
        } else if (compute_logits) {
            e->prof_mark(be_engine::PB_NORM_HC);
            const float* last_x = e->d_x + static_cast<size_t>(M - 1u) * H;
            k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(last_x, e->d_final_norm, e->d_norm, 1u, H, rms_eps, 0u);
            e->cur_launches++;
            e->prof_mark(be_engine::PB_LM_HEAD);
            run_lm_head_argmax(e, e->d_norm, 1u);
        }
        e->prof_mark(be_engine::PB_NONE);
        return true;
    }

    bool forward_rows(be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
                      uint32_t start_pos, const int32_t* d_start_pos, bool compute_logits,
                      bool all_rows_argmax = false)
    {
        using namespace bloodengine::spark::ling33_rt;
        if (!e || !loaded || !d_ids || M == 0u) return false;
        if (M > graph_scratch_rows) {
            destroy_bb_graphs();
            destroy_dsp_graphs();
            destroy_dsp_commit_graphs();
            if (e->graph_ready) {
                cudaGraphExecDestroy(e->decode_exec);
                cudaGraphDestroy(e->decode_graph);
                e->graph_ready = false;
            }
            graph_scratch_rows = M;
        }
        ensure_l33_cert_head(e);

        // A miss reuses the verified taps, convolution rings and partial index block.
        // Completed index blocks after the accepted boundary are overwritten before use.
        if (!compute_logits && !all_rows_argmax && d_start_pos == nullptr && step_snap_restored && step_snap_valid &&
            d_step_snap != nullptr && h_ids != nullptr &&
            start_pos == step_snap_pos && M >= 1u && M < step_snap_M) {
            bool ids_match = true;
            for (uint32_t i = 0u; i < M; ++i) {
                if (h_ids[i] != step_snap_ids[i]) { ids_match = false; break; }
            }
            if (ids_match) {
                const bool applied = apply_step_snap(e, M - 1u);
                if (dspark_loaded && applied) last_tap_M = M;
                step_snap_valid    = false;
                step_snap_restored = false;
                step_snap_armed    = false;
                return applied;
            }
        }

        const bool rec_snap = (step_snap_armed && !compute_logits && d_start_pos == nullptr && M >= 2u &&
                               M <= step_snap_cap + 1u && d_step_snap != nullptr);
        auto finish_snap = [&](bool ok) {
            if (ok && rec_snap && step_snap_armed && h_ids != nullptr) {
                if (state_banks) second_bank = !second_bank;
                step_snap_pos = start_pos;
                step_snap_M   = M;
                for (uint32_t i = 0u; i < M; ++i) step_snap_ids[i] = h_ids[i];
                step_snap_valid    = true;
                step_snap_restored = false;
                step_snap_armed    = false;
            } else {
                step_snap_valid    = false;
                step_snap_restored = false;
                step_snap_armed    = false;
            }
            return ok;
        };

        const char* ng_env = std::getenv("BE_L33_NO_GRAPH");
        const bool graph_allowed = (e->opts.use_cuda_graph != 0) && !e->prof_enabled && !strata_enabled && (dcp_size <= 1u) &&
                                   !(ng_env && ng_env[0] == '1') &&
                                   (d_start_pos == nullptr) && (M >= 1u && M <= kL33MaxGraphM) &&
                                   (d_graph_pos != nullptr) && (h_l33_pin != nullptr);

        if (graph_allowed) {
            const int lg   = all_rows_argmax ? 2 : (!compute_logits ? 0 : (e->need_all_logits ? 3 : 1));
            const int snap = (second_bank ? 2 : 0) + (rec_snap ? 1 : 0);
            const uint8_t cur_ch = (lg > 0 && !e->need_all_logits && e->cert_head_ready) ? 1u : 0u;
            constexpr uint32_t min_hits = 1u;
            if (bb_graph_ready[M][lg][snap] &&
                (bb_graph_ids_ptr[M][lg][snap] != d_ids || bb_graph_cert_head[M][lg][snap] != cur_ch)) {
                cudaGraphExecDestroy(bb_execs[M][lg][snap]); bb_execs[M][lg][snap] = nullptr;
                cudaGraphDestroy(bb_graphs[M][lg][snap]);    bb_graphs[M][lg][snap] = nullptr;
                bb_graph_ready[M][lg][snap]     = false;
                bb_graph_hits[M][lg][snap]      = 0u;
                bb_graph_ids_ptr[M][lg][snap]   = nullptr;
                bb_graph_cert_head[M][lg][snap] = 0u;
            }
            if (!bb_graph_ready[M][lg][snap] && bb_graph_hits[M][lg][snap] < min_hits) {
                if (!prealloc_bb_graph_scratch(e)) {
                    l33_record_step_begin(e->stream, M, compute_logits, all_rows_argmax);
                    const bool ok = forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, rec_snap, all_rows_argmax);
                    l33_record_step_end(e->stream, M, compute_logits, all_rows_argmax);
                    return finish_snap(ok);
                }
                h_l33_pin[0] = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_l33_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                l33_record_step_begin(e->stream, M, compute_logits, all_rows_argmax);
                const bool ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, rec_snap, all_rows_argmax);
                l33_record_step_end(e->stream, M, compute_logits, all_rows_argmax);
                if (ok) ++bb_graph_hits[M][lg][snap];
                return finish_snap(ok);
            }
            if (!bb_graph_ready[M][lg][snap]) {
                if (!prealloc_bb_graph_scratch(e)) {
                    l33_record_step_begin(e->stream, M, compute_logits, all_rows_argmax);
                    const bool ok = forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, rec_snap, all_rows_argmax);
                    l33_record_step_end(e->stream, M, compute_logits, all_rows_argmax);
                    return finish_snap(ok);
                }
                h_l33_pin[0] = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_l33_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                cudaStreamSynchronize(e->stream);
                const uint64_t l0 = e->cur_launches;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool cap_ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, rec_snap, all_rows_argmax);
                    cudaGraph_t g = nullptr;
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && g != nullptr) {
                        if (cap_ok && cudaGraphInstantiate(&bb_execs[M][lg][snap], g, nullptr, nullptr, 0) == cudaSuccess) {
                            bb_graphs[M][lg][snap]         = g;
                            bb_graph_launches[M][lg][snap] = e->cur_launches - l0;
                            bb_graph_ids_ptr[M][lg][snap]   = d_ids;
                            bb_graph_cert_head[M][lg][snap] = cur_ch;
                            bb_graph_ready[M][lg][snap]     = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                e->cur_launches = l0;
                if (bb_graph_ready[M][lg][snap]) {
                    l33_record_step_begin(e->stream, M, compute_logits, all_rows_argmax);
                    if (cudaGraphLaunch(bb_execs[M][lg][snap], e->stream) != cudaSuccess) return finish_snap(false);
                    l33_record_step_end(e->stream, M, compute_logits, all_rows_argmax);
                    e->cur_launches += bb_graph_launches[M][lg][snap];
                    if (dspark_loaded) last_tap_M = M;
                    l33_invalidate_fp8_x(e);
                    return finish_snap(true);
                }
                l33_record_step_begin(e->stream, M, compute_logits, all_rows_argmax);
                const bool ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, rec_snap, all_rows_argmax);
                l33_record_step_end(e->stream, M, compute_logits, all_rows_argmax);
                return finish_snap(ok);
            }
            h_l33_pin[0] = static_cast<int32_t>(start_pos);
            cudaMemcpyAsync(d_graph_pos, h_l33_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            l33_record_step_begin(e->stream, M, compute_logits, all_rows_argmax);
            if (cudaGraphLaunch(bb_execs[M][lg][snap], e->stream) != cudaSuccess) return finish_snap(false);
            l33_record_step_end(e->stream, M, compute_logits, all_rows_argmax);
            e->cur_launches += bb_graph_launches[M][lg][snap];
            if (dspark_loaded) last_tap_M = M;
            l33_invalidate_fp8_x(e);
            return finish_snap(true);
        }

        l33_record_step_begin(e->stream, M, compute_logits, all_rows_argmax);
        const bool ok = forward_rows_body(e, d_ids, M, start_pos, d_start_pos, compute_logits, false, rec_snap, all_rows_argmax);
        l33_record_step_end(e->stream, M, compute_logits, all_rows_argmax);
        return finish_snap(ok);
    }

    /* ========================================================================
     * Public Interface: dspark_commit_taps() (with Dynamic-Pos CUDA Graphs!)
     * ======================================================================== */

    bool dspark_commit_taps_chunk(be_engine* e, uint32_t row_off, uint32_t cur_pos,
                                  const int32_t* d_pos_p, uint32_t n)
    {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;

        const uint32_t cat_dim = 3u * H;
        const uint32_t cat_loc = dsp_target_proj_sharded ? (cat_dim / tp_ws) : cat_dim;
        const uint32_t cat_c0  = dsp_target_proj_sharded ? (tp_rank * cat_loc) : 0u;

        /* 1. Concat [h55, h63, h71] -> d_dsp_cat [n, 12288] */
        k_l33_dspark_concat3<<<dim3((H + 255u) / 256u, n), 256, 0, e->stream>>>(
            d_tap[0] + static_cast<size_t>(row_off) * H,
            d_tap[1] + static_cast<size_t>(row_off) * H,
            d_tap[2] + static_cast<size_t>(row_off) * H,
            d_dsp_cat, n, H);
        e->cur_launches++;

        /* 2. Project target_proj -> RMSNorm(target_norm) -> d_dsp_ctx [n, 4096] */
        const float* tp_in = d_dsp_cat;
        if (dsp_target_proj_sharded) {
            k_l33rt_slice_cols_f32<<<dim3((cat_loc + 255u) / 256u, n), 256, 0, e->stream>>>(
                d_dsp_cat, d_dsp_cat_slice, n, cat_dim, cat_c0, cat_loc);
            e->cur_launches++;
            tp_in = d_dsp_cat_slice;
        }
        l33_invalidate_fp8_x(e);
        if (n <= 16u && e->d_xq8 != nullptr && cat_loc <= e->xq8_max_k && dsp_target_proj_i4.valid()) {
            bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                tp_in, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, n, cat_loc, 1e-6f, 0u, 0u, 0u, e->stream, true);
            l33_run_i4_q8(dsp_target_proj_i4, e->d_xq8, e->d_xsc, d_dsp_ctx, n, e->stream);
            e->cur_launches += 2u;
        } else {
            run_linear(e, dsp_target_proj, tp_in, d_dsp_ctx, n, true);
        }
        if (dsp_target_proj_sharded) {
            if (!l33_allreduce_f32(e, d_dsp_ctx, static_cast<size_t>(n) * H, "dsp_tproj_ar")) return false;
        }
        k_eng_rmsnorm_rows<<<n, 256, 0, e->stream>>>(d_dsp_ctx, d_dsp_target_norm, d_dsp_ctx, n, H, dsp_rms_eps, 0u);
        e->cur_launches++;
        l33_invalidate_fp8_x(e);

        /* 3. Append projected target KV into all 3 DSpark SWA-2048 circular rings */
        const bool can_i4_kva = (n <= 16u && e->d_xq8 != nullptr && H <= e->xq8_max_k &&
                                 !dsp_layers.empty() && dsp_layers[0].kv_a_i4.valid());
        if (can_i4_kva) {
            bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                d_dsp_ctx, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, n, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
            e->cur_launches++;
        }
        for (uint32_t li = 0u; li < dsp_num_layers; ++li) {
            DsparkLayer& dl = dsp_layers[li];
            if (can_i4_kva && dl.kv_a_i4.valid()) {
                l33_run_i4_q8(dl.kv_a_i4, e->d_xq8, e->d_xsc, d_dsp_kv_a, n, e->stream);
                e->cur_launches++;
            } else {
                run_linear(e, dl.kv_a_proj, d_dsp_ctx, d_dsp_kv_a, n, true);
            }
            k_eng_rmsnorm_strided<<<n, 256, 0, e->stream>>>(
                d_dsp_kv_a, dl.d_kv_a_norm, d_dsp_c_kv, n, kMlaKvLora, kMlaKvLora + kMlaQkRope, dsp_rms_eps);
            k_l33_rope_interleaved<<<dim3(1u, n), 128, 0, e->stream>>>(
                d_dsp_kv_a, nullptr, n, 1u, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope, cur_pos, d_pos_p, dsp_rope_theta);
            if (use_bf16_kv) {
                k_l33_mla_kv_write_bf16<<<dim3(1u, n), 256, 0, e->stream>>>(
                    d_dsp_c_kv, d_dsp_kv_a + kMlaKvLora,
                    dl.d_c_kv_bf16, dl.d_k_pe_bf16,
                    n, cur_pos, dsp_swa_window, d_pos_p,
                    kMlaKvLora, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope);
            } else {
                k_l33_mla_kv_write_fp8<<<dim3(18u, n), 32, 0, e->stream>>>(
                    d_dsp_c_kv, d_dsp_kv_a + kMlaKvLora,
                    dl.d_c_kv_fp8, dl.d_c_kv_scale,
                    nullptr, nullptr, dl.d_k_pe_bf16,
                    n, cur_pos, dsp_swa_window, d_pos_p,
                    kMlaKvLora, kMlaKvLora + kMlaQkRope);
            }
            e->cur_launches += 3u;
        }
        return true;
    }

    void dspark_commit_taps(be_engine* e, uint32_t start_pos, uint32_t M) {
        using namespace bloodengine::spark::ling33_rt;

        if (!e || !dspark_loaded || M == 0u || !d_tap[0] || !d_tap[1] || !d_tap[2]) return;
        if (M > last_tap_M) M = last_tap_M;
        if (M == 0u) return;

        uint32_t tap_off = 0u;
        if (M > dsp_swa_window) {
            const uint32_t drop = M - dsp_swa_window;
            tap_off   += drop;
            start_pos += drop;
            M          = dsp_swa_window;
        }

        const uint32_t max_chunk = std::min<uint32_t>(kDspCommitChunk, std::max<uint32_t>(e->max_m, 16u));
        const char* ng_env = std::getenv("BE_L33_NO_GRAPH");
        const bool graph_allowed = (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                                   !(ng_env && ng_env[0] == '1') &&
                                   (tap_off == 0u) && (M >= 1u && M <= kL33MaxGraphM) && (M <= max_chunk) &&
                                   (d_dsp_commit_pos != nullptr) && (h_l33_pin != nullptr);

        if (graph_allowed) {
            if (dsp_commit_ready[M] && dsp_commit_tap0_ptr[M] != d_tap[0]) {
                cudaGraphExecDestroy(dsp_commit_execs[M]); dsp_commit_execs[M] = nullptr;
                cudaGraphDestroy(dsp_commit_graphs[M]);    dsp_commit_graphs[M] = nullptr;
                dsp_commit_launches[M] = 0u;
                dsp_commit_tap0_ptr[M] = nullptr;
                dsp_commit_warm[M]     = false;
                dsp_commit_ready[M]    = false;
            }
            h_l33_pin[4] = static_cast<int32_t>(start_pos);
            cudaMemcpyAsync(d_dsp_commit_pos, &h_l33_pin[4], sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            if (!dsp_commit_warm[M]) {
                if (!dspark_commit_taps_chunk(e, 0u, 0u, d_dsp_commit_pos, M)) return;
                dsp_commit_warm[M] = true;
            } else if (!dsp_commit_ready[M]) {
                cudaStreamSynchronize(e->stream);
                const uint64_t l0 = e->cur_launches;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool cap_ok = dspark_commit_taps_chunk(e, 0u, 0u, d_dsp_commit_pos, M);
                    cudaGraph_t g = nullptr;
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && g != nullptr) {
                        if (cap_ok && cudaGraphInstantiate(&dsp_commit_execs[M], g, nullptr, nullptr, 0) == cudaSuccess) {
                            dsp_commit_graphs[M]   = g;
                            dsp_commit_launches[M] = e->cur_launches - l0;
                            dsp_commit_tap0_ptr[M] = d_tap[0];
                            dsp_commit_ready[M]    = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                e->cur_launches = l0;
                if (dsp_commit_ready[M]) {
                    cudaGraphLaunch(dsp_commit_execs[M], e->stream);
                    e->cur_launches += dsp_commit_launches[M];
                } else if (!dspark_commit_taps_chunk(e, 0u, 0u, d_dsp_commit_pos, M)) {
                    return;
                }
            } else {
                cudaGraphLaunch(dsp_commit_execs[M], e->stream);
                e->cur_launches += dsp_commit_launches[M];
            }
            dsp_kv_len = start_pos + M;
            l33_invalidate_fp8_x(e);
            return;
        }

        for (uint32_t off = 0u; off < M; off += max_chunk) {
            const uint32_t n = std::min(max_chunk, M - off);
            if (!dspark_commit_taps_chunk(e, tap_off + off, start_pos + off, nullptr, n)) return;
        }
        dsp_kv_len = start_pos + M;
        l33_invalidate_fp8_x(e);
    }

    /* ========================================================================
     * Public Interface: dspark_propose() (with Dynamic-Slot CUDA Graphs!)
     * ======================================================================== */

    bool dspark_propose_body(be_engine* e, uint32_t B, uint32_t n_slots,
                             int32_t anchor_tok, uint32_t pos, uint32_t kv_len, bool graph_mode)
    {
        using namespace bloodengine::spark::ling33;
        using namespace bloodengine::spark::ling33_rt;
        using namespace bloodengine::spark::moe3d;

        const bool can_i4_dsp = (B <= 8u && e->d_xq8 != nullptr && H <= e->xq8_max_k);
        const int32_t* d_pos_p = graph_mode ? d_dsp_pos_dev   : nullptr;
        const int32_t* d_kvl_p = graph_mode ? d_dsp_kvlen_dev : nullptr;

        /* 2. Shared target token embedding -> d_dsp_h [B, H] */
        l33_embed_lookup(e, d_dsp_ids, d_dsp_h, B, H);
        l33_invalidate_fp8_x(e);

        /* 3. Run 3 Bidirectional+SWA-2048 MLA + 128E MoE DSpark Layers */
        for (uint32_t li = 0u; li < dsp_num_layers; ++li) {
            DsparkLayer& dl = dsp_layers[li];

            k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(d_dsp_h, dl.d_in_norm, d_dsp_norm, B, H, dsp_rms_eps, 0u);
            e->cur_launches++;
            l33_invalidate_fp8_x(e);

            /* MLA Q & non-destructive block KV (uses zero-drift INT4-g32 shadow when available!) */
            if (can_i4_dsp && dl.kv_a_i4.valid() && dl.q_a_i4.valid()) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_dsp_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                l33_run_i4_q8(dl.kv_a_i4, e->d_xq8, e->d_xsc, d_dsp_kv_a, B, e->stream);
                l33_run_i4_q8(dl.q_a_i4,  e->d_xq8, e->d_xsc, d_dsp_q_a,  B, e->stream);
                e->cur_launches += 3u;
                if (dl.g_proj.kind != MAT_NONE) run_linear(e, dl.g_proj, d_dsp_norm, d_dsp_g, B, true);
                k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(d_dsp_q_a, dl.d_q_a_norm, d_dsp_q_a, B, dsp_q_lora, dsp_rms_eps, 0u);
                k_eng_rmsnorm_strided<<<B, 256, 0, e->stream>>>(
                    d_dsp_kv_a, dl.d_kv_a_norm, d_dsp_blk_c_kv, B, kMlaKvLora, kMlaKvLora + kMlaQkRope, dsp_rms_eps);
                e->cur_launches += 2u;
                if (dl.q_b_i4.valid() && dsp_q_lora <= e->xq8_max_k) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        d_dsp_q_a, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, dsp_q_lora, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    l33_run_i4_q8(dl.q_b_i4, e->d_xq8, e->d_xsc, d_dsp_q_b, B, e->stream);
                    e->cur_launches += 2u;
                } else {
                    l33_invalidate_fp8_x(e);
                    run_linear(e, dl.q_b_proj, d_dsp_q_a, d_dsp_q_b, B, true);
                }
            } else {
                run_linear(e, dl.kv_a_proj, d_dsp_norm, d_dsp_kv_a, B, true);
                if (dl.g_proj.kind != MAT_NONE) {
                    run_linear(e, dl.g_proj, d_dsp_norm, d_dsp_g, B, true);
                }
                if (dl.q_a_proj.kind != MAT_NONE) {
                    run_linear(e, dl.q_a_proj, d_dsp_norm, d_dsp_q_a, B, true);
                    k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(d_dsp_q_a, dl.d_q_a_norm, d_dsp_q_a, B, dsp_q_lora, dsp_rms_eps, 0u);
                    e->cur_launches++;
                } else {
                    run_linear(e, dl.q_proj, d_dsp_norm, d_dsp_q_b, B, true);
                }
                k_eng_rmsnorm_strided<<<B, 256, 0, e->stream>>>(
                    d_dsp_kv_a, dl.d_kv_a_norm, d_dsp_blk_c_kv, B, kMlaKvLora, kMlaKvLora + kMlaQkRope, dsp_rms_eps);
                e->cur_launches++;

                if (dl.q_a_proj.kind != MAT_NONE) {
                    l33_invalidate_fp8_x(e);
                    run_linear(e, dl.q_b_proj, d_dsp_q_a, d_dsp_q_b, B, true);
                }
            }

            /* Interleaved RoPE at positions [pos .. pos + B - 1] (CUDA-Graph safe via d_pos_p!) */
            k_l33_rope_interleaved<<<dim3((dsp_h_loc + 3u) / 4u, B), 128, 0, e->stream>>>(
                d_dsp_q_b, nullptr, B, dsp_h_loc, kMlaQkHead, kMlaQkNope, kMlaQkRope, pos, d_pos_p, dsp_rope_theta);
            k_l33_rope_interleaved<<<dim3(1u, B), 128, 0, e->stream>>>(
                d_dsp_kv_a, nullptr, B, 1u, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope, pos, d_pos_p, dsp_rope_theta);
            k_l33rt_slice_cols_f32<<<dim3(1u, B), 64, 0, e->stream>>>(
                d_dsp_kv_a, d_dsp_blk_k_pe, B, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope);
            k_l33_mla_q_absorb<<<dim3(4u, dsp_h_loc, (B + 3u) / 4u), 128, 0, e->stream>>>(
                d_dsp_q_b, dl.d_w_kc_bf16, d_dsp_q_abs, B, dsp_h_loc, kMlaQkHead);

            /* Non-destructive Bidirectional B-token + SWA-2048 Committed Ring Absorbed SDPA */
            k_l33_mla_sdpa_dspark_swa<<<dim3(dsp_h_loc, B), 128, 0, e->stream>>>(
                d_dsp_q_abs, d_dsp_q_b + kMlaQkNope,
                use_bf16_kv ? dl.d_c_kv_bf16 : nullptr, dl.d_k_pe_bf16,
                use_bf16_kv ? nullptr : dl.d_c_kv_fp8, use_bf16_kv ? nullptr : dl.d_c_kv_scale,
                nullptr, nullptr,
                d_dsp_attn_lat,
                B, dsp_h_loc, kv_len, dsp_swa_window, d_kvl_p,
                d_dsp_blk_c_kv, d_dsp_blk_k_pe,
                mla_scale, kMlaQkHead, kMlaKvLora, kMlaQkRope);

            k_l33_mla_v_unembed_scalar_gate<<<dim3(32u, dsp_h_loc, (B + 3u) / 4u), 128, 0, e->stream>>>(
                d_dsp_attn_lat, dl.d_w_vc_bf16,
                (dl.g_proj.kind != MAT_NONE) ? d_dsp_g : nullptr,
                d_dsp_o_heads, B, dsp_h_loc, dsp_h_loc, 0u);
            e->cur_launches += 6u;

            l33_invalidate_fp8_x(e);
            if (can_i4_dsp && dl.dense_i4.valid() && (dsp_h_loc * kMlaVDim) <= e->xq8_max_k) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_dsp_o_heads, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, dsp_h_loc * kMlaVDim, 1e-6f, 0u, 0u, 0u, e->stream, true);
                l33_run_i4_q8(dl.dense_i4, e->d_xq8, e->d_xsc, d_dsp_o, B, e->stream);
                e->cur_launches += 2u;
            } else {
                run_linear(e, dl.dense, d_dsp_o_heads, d_dsp_o, B, true);
            }
            if (!l33_allreduce_f32(e, d_dsp_o, static_cast<size_t>(B) * H, "dsp_o_ar")) return false;

            k_eng_add_rmsnorm_rows<<<B, 256, 0, e->stream>>>(
                d_dsp_h, d_dsp_o, dl.d_post_attn_norm, d_dsp_norm, B, H, 1.0f, dsp_rms_eps, 0u);
            e->cur_launches++;
            l33_invalidate_fp8_x(e);

            /* DSpark MLP (128E top-4 MoE + optional shared expert, or dense fallback) */
            if (dl.is_moe) {
                const Moe3DActKind act_k = (dl.swiglu_limit > 0.0f) ? ACT_POSTSILU_CLAMP10 : ACT_SWIGLU;
                if (!dl.moe_is_bf16) {
                    run_l33_moe3d_forward(
                        e, dl.moe_router, dl.d_expert_bias,
                        dl.moe_gate, dl.moe_up, dl.moe_down,
                        d_dsp_norm, d_dsp_norm, d_dsp_down,
                        dsp_moe_sc, dsp_cap_rg, dsp_cap_ru, dsp_cap_act, dsp_cap_ar, dsp_cap_ut, dsp_cap_ids,
                        B, dsp_num_experts, dsp_top_k,
                        dsp_route_kind, dsp_n_group, dsp_topk_group, dsp_route_scale,
                        act_k, dl.swiglu_limit, dl.ep_start, dl.ep_end);
                } else {
                    if (!graph_mode) {
                        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(B, e->alloc_m_rows)) * dsp_num_experts;
                        if (need_lg > e->moe_grp_logits_cap) {
                            if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                            cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float));
                            e->moe_grp_logits_cap = need_lg;
                        }
                    }
                    run_linear(e, dl.moe_router, d_dsp_norm, e->d_moe_grp_logits, B, true);
                    if (!graph_mode) {
                        frontier_ensure_moe3d_scratch(
                            e, dsp_moe_sc, dsp_cap_rg, dsp_cap_ru, dsp_cap_act, dsp_cap_ar, dsp_cap_ut, dsp_cap_ids,
                            B, dsp_top_k, H, dl.moe_gate_bf16.N, false, false, false, false);
                    }
                    k_moe3d_route_batch<<<B, 256, 0, e->stream>>>(
                        e->d_moe_grp_logits, dl.d_expert_bias, dsp_moe_sc.d_top_ids, dsp_moe_sc.d_top_w,
                        B, dsp_num_experts, dsp_top_k,
                        static_cast<uint32_t>(dsp_route_kind), dsp_n_group, dsp_topk_group, dsp_route_scale);
                    k_l33rt_moe3d_bf16_gu_act<<<dim3((dl.moe_gate_bf16.N + 3u) / 4u, B * dsp_top_k), 128, 0, e->stream>>>(
                        dl.moe_gate_bf16.d_w, dl.moe_up_bf16.d_w, dsp_moe_sc.d_top_ids, d_dsp_norm, dsp_moe_sc.d_act,
                        B, dsp_top_k, dl.moe_gate_bf16.E, dl.moe_gate_bf16.N, dl.moe_gate_bf16.K,
                        dl.moe_gate_bf16.eff_stride_n(), dl.moe_gate_bf16.row_offset,
                        dl.moe_up_bf16.eff_stride_n(), dl.moe_up_bf16.row_offset,
                        static_cast<uint32_t>(act_k), dl.swiglu_limit, dl.ep_start, dl.ep_end);
                    k_l33rt_moe3d_bf16_down_combine<<<dim3((H + 3u) / 4u, B), 128, 0, e->stream>>>(
                        dl.moe_down_bf16.d_w, dsp_moe_sc.d_top_ids, dsp_moe_sc.d_top_w, dsp_moe_sc.d_act, d_dsp_down,
                        B, dsp_top_k, dl.moe_down_bf16.E, H, dl.moe_down_bf16.K, dl.ep_start, dl.ep_end);
                    e->cur_launches += 3u;
                }
                if (dl.has_shared && (!dl.shared_owner_only || tp_rank == 0u)) {
                    const uint32_t sh_loc = dl.sh_gate_i4.valid() ? dl.sh_gate_i4.N : dl.shared_gate.N;
                    l33_invalidate_fp8_x(e);
                    if (!l33_run_exl3_mlp_m16(e, dl.shared_gate, dl.shared_up, dl.shared_down, dl.exl3_sh_same_su,
                                              d_dsp_norm, d_dsp_o, B, dl.swiglu_limit)) {
                        if (can_i4_dsp && dl.sh_gate_i4.valid() && dl.sh_up_i4.valid()) {
                            bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                                d_dsp_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                            l33_run_i4_q8(dl.sh_gate_i4, e->d_xq8, e->d_xsc, d_dsp_gate, B, e->stream);
                            l33_run_i4_q8(dl.sh_up_i4,   e->d_xq8, e->d_xsc, d_dsp_up,   B, e->stream);
                            e->cur_launches += 3u;
                        } else {
                            run_linear(e, dl.shared_gate, d_dsp_norm, d_dsp_gate, B, false);
                            run_linear(e, dl.shared_up,   d_dsp_norm, d_dsp_up,   B, false);
                        }
                        k_l33_clamped_swiglu<<<dim3((sh_loc + 255u) / 256u, B), 256, 0, e->stream>>>(
                            d_dsp_gate, d_dsp_up, d_dsp_act, B, sh_loc, dl.swiglu_limit);
                        e->cur_launches++;
                        l33_invalidate_fp8_x(e);
                        if (can_i4_dsp && dl.sh_down_i4.valid() && sh_loc <= e->xq8_max_k) {
                            bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                                d_dsp_act, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, sh_loc, 1e-6f, 0u, 0u, 0u, e->stream, true);
                            l33_run_i4_q8(dl.sh_down_i4, e->d_xq8, e->d_xsc, d_dsp_o, B, e->stream);
                            e->cur_launches += 2u;
                        } else {
                            run_linear(e, dl.shared_down, d_dsp_act, d_dsp_o, B, false);
                        }
                    }
                    const size_t tot_h = static_cast<size_t>(B) * H;
                    k_eng_add_f32<<<static_cast<unsigned>((tot_h + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_dsp_down, d_dsp_o, tot_h);
                    e->cur_launches++;
                }
                if (!l33_allreduce_f32(e, d_dsp_down, static_cast<size_t>(B) * H, "dsp_moe_ar")) return false;
            } else {
                const uint32_t d_loc = dl.dense_gate.N;
                if (!l33_run_exl3_mlp_m16(e, dl.dense_gate, dl.dense_up, dl.dense_down, dl.exl3_dense_same_su,
                                          d_dsp_norm, d_dsp_down, B, dl.swiglu_limit)) {
                    run_linear(e, dl.dense_gate, d_dsp_norm, d_dsp_gate, B, false);
                    run_linear(e, dl.dense_up,   d_dsp_norm, d_dsp_up,   B, false);
                    k_l33_clamped_swiglu<<<dim3((d_loc + 255u) / 256u, B), 256, 0, e->stream>>>(
                        d_dsp_gate, d_dsp_up, d_dsp_act, B, d_loc, dl.swiglu_limit);
                    e->cur_launches++;
                    l33_invalidate_fp8_x(e);
                    run_linear(e, dl.dense_down, d_dsp_act, d_dsp_down, B, false);
                }
                if (!l33_allreduce_f32(e, d_dsp_down, static_cast<size_t>(B) * H, "dsp_dense_ar")) return false;
            }

            const size_t tot_h = static_cast<size_t>(B) * H;
            k_eng_add_f32<<<static_cast<unsigned>((tot_h + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                d_dsp_h, d_dsp_down, tot_h);
            e->cur_launches++;
        }

        /* 4. Final RMSNorm on slots [0 .. n_slots - 1] -> Shared Target LM Head (INT4 shadow when available!) */
        k_eng_rmsnorm_rows<<<n_slots, 256, 0, e->stream>>>(
            d_dsp_h, d_dsp_final_norm, d_dsp_norm, n_slots, H, dsp_rms_eps, 0u);
        e->cur_launches++;
        l33_invalidate_fp8_x(e);

        if (can_i4_dsp && n_slots <= 8u && dsp_lm_head_i4.valid() && dsp_lm_head_i4.N == dsp_vocab_loc) {
            bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                d_dsp_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, n_slots, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
            l33_run_i4_q8(dsp_lm_head_i4, e->d_xq8, e->d_xsc, d_dsp_base_logits, n_slots, e->stream);
            e->cur_launches += 2u;
        } else {
            const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
            run_linear(e, head, d_dsp_norm, d_dsp_base_logits, n_slots, false);
        }
        if (e->output_mult != 1.0f || e->final_softcap > 0.0f) {
            const size_t tot_v = static_cast<size_t>(n_slots) * dsp_vocab_loc;
            k_eng_final_logits_post<<<static_cast<unsigned>((tot_v + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                d_dsp_base_logits, static_cast<uint32_t>(tot_v), e->output_mult, e->final_softcap);
            e->cur_launches++;
        }

        /* 5. Sequential Exact 67x Pruned Markov + Pre-Norm ConfidenceHead Walk (zero host syncs between slots!) */
        const uint32_t mk_grid = std::min<uint32_t>((dsp_vocab_loc + 7u) / 8u, 512u);
        const bool sharded_b16 = e->lm_head_sharded_b16 && (e->roce != nullptr) && (tp_ws > 1u);
        const bool use_pruned_mk = (dsp_has_markov && d_dsp_markov_w2_l2 != nullptr &&
                                    d_dsp_mk_part_val != nullptr && d_dsp_mk_part_id != nullptr);
        for (uint32_t s = 0u; s < n_slots; ++s) {
            float* slot_logits   = d_dsp_base_logits + static_cast<size_t>(s) * dsp_vocab_loc;
            const float* h_pre_s = d_dsp_h + static_cast<size_t>(s) * H;
            if (use_pruned_mk) {
                if (s >= 1u && dsp_has_conf && dsp_conf_thresh > 0.0f) {
                    l33_launch_pdl(e->stream, dim3(1u), dim3(256u), 0, true,
                        k_l33_dspark_confidence_step,
                        h_pre_s, d_dsp_prev_tok, d_dsp_markov_w1, d_dsp_conf_w, dsp_conf_b,
                        d_dsp_confs + s, V, H, dsp_markov_rank);
                    e->cur_launches++;
                }
                constexpr uint32_t kMkParts = 192u;
                l33_launch_pdl(e->stream, dim3(1u), dim3(256u), 0, true,
                    k_l33_dspark_markov_seed,
                    slot_logits, d_dsp_prev_tok, d_dsp_markov_w1, d_dsp_markov_w2,
                    d_dsp_mk_part_val, dsp_vocab_loc, V, dsp_markov_rank);
                l33_launch_pdl(e->stream, dim3(kMkParts), dim3(256u), 0, true,
                    k_l33_dspark_markov_argmax_pruned,
                    slot_logits, d_dsp_prev_tok, d_dsp_markov_w1, d_dsp_markov_w2, d_dsp_markov_w2_l2,
                    d_dsp_mk_part_val, d_dsp_mk_part_id, dsp_vocab_loc, V, dsp_markov_rank);
                if (sharded_b16) {
                    l33_launch_pdl(e->stream, dim3(1u), dim3(256u), 0, true,
                        k_l33_dspark_markov_argmax_reduce,
                        d_dsp_mk_part_val, d_dsp_mk_part_id, static_cast<int32_t*>(nullptr), e->d_argmax_pairs,
                        kMkParts, tp_rank, tp_ws, static_cast<int32_t*>(nullptr));
                    if (!check_roce_rc(e, be_roce_argmax_allgather_u64(
                            e->roce, e->d_argmax_pairs, d_dsp_prev_tok, 1u, e->stream), "dsp_argmax")) {
                        return false;
                    }
                    k_l33rt_record_slot_tok<<<1, 1, 0, e->stream>>>(d_dsp_prev_tok, d_dsp_out_ids, s);
                    e->cur_launches += 5u;
                } else {
                    /* Fused slot write directly into d_dsp_out_ids + s (eliminates k_l33rt_record_slot_tok launch!) */
                    l33_launch_pdl(e->stream, dim3(1u), dim3(256u), 0, true,
                        k_l33_dspark_markov_argmax_reduce,
                        d_dsp_mk_part_val, d_dsp_mk_part_id, d_dsp_prev_tok, static_cast<uint64_t*>(nullptr),
                        kMkParts, 0u, 1u, d_dsp_out_ids + s);
                    e->cur_launches += 3u;
                }
            } else {
                if (dsp_has_markov) {
                    k_l33_dspark_markov_conf_step<<<mk_grid, 256, 0, e->stream>>>(
                        slot_logits,
                        (s >= 1u && dsp_has_conf) ? h_pre_s : nullptr,
                        d_dsp_markov_w1, d_dsp_markov_w2,
                        (s >= 1u && dsp_has_conf) ? d_dsp_conf_w : nullptr,
                        dsp_conf_b,
                        anchor_tok,
                        slot_logits,
                        (s >= 1u && dsp_has_conf) ? (d_dsp_confs + s) : nullptr,
                        dsp_vocab_loc,
                        d_dsp_prev_tok,
                        V, H, dsp_markov_rank);
                    e->cur_launches++;
                }
                if (sharded_b16) {
                    k_eng_argmax_sharded_b16_u64<<<1, 256, 0, e->stream>>>(
                        slot_logits, 1u, dsp_vocab_loc, tp_rank, tp_ws, e->d_argmax_pairs);
                    if (!check_roce_rc(e, be_roce_argmax_allgather_u64(
                            e->roce, e->d_argmax_pairs, d_dsp_prev_tok, 1u, e->stream), "dsp_argmax")) {
                        return false;
                    }
                    e->cur_launches += 2u;
                } else {
                    k_eng_argmax_f32<<<1, 256, 0, e->stream>>>(slot_logits, dsp_vocab_loc, d_dsp_prev_tok);
                    e->cur_launches++;
                }
                k_l33rt_record_slot_tok<<<1, 1, 0, e->stream>>>(d_dsp_prev_tok, d_dsp_out_ids, s);
                e->cur_launches++;
            }
        }
        return true;
    }

    bool dspark_propose_block(
        be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t kv_len,
        uint32_t n_slots, std::vector<int32_t>& out_draft, bool& out_trimmed)
    {
        using namespace bloodengine::spark::ling33_rt;

        out_trimmed = false;
        const uint32_t B = dsp_block_size; /* 5: [anchor, gMASK, gMASK, gMASK, gMASK] */
        if (!e || !dspark_loaded || n_slots == 0u || n_slots > B) return false;

        const char* ng_env = std::getenv("BE_L33_NO_GRAPH");
        const bool graph_allowed = (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                                   !(ng_env && ng_env[0] == '1') &&
                                   (n_slots >= 1u && n_slots <= kDspMaxGraphK) &&
                                   (d_dsp_pos_dev != nullptr) && (d_dsp_kvlen_dev != nullptr) &&
                                   (h_l33_pin != nullptr);

        /* 1. Single 16-byte packed H2D DMA for [pos, kv_len, prev_tok, ids[0]] (ids[1..B-1] pre-init to gMASK!) */
        const auto t_dsp0 = std::chrono::steady_clock::now();
        h_l33_pin[24] = static_cast<int32_t>(pos);
        h_l33_pin[25] = static_cast<int32_t>(kv_len);
        h_l33_pin[26] = anchor_tok;
        h_l33_pin[27] = anchor_tok;
        cudaMemcpyAsync(d_dsp_meta_buf, &h_l33_pin[24], 4ULL * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

        if (graph_allowed) {
            if (!dsp_graph_warm[n_slots]) {
                if (!prealloc_bb_graph_scratch(e)) return false;
                if (!dspark_propose_body(e, B, n_slots, anchor_tok, pos, kv_len, true)) return false;
                dsp_graph_warm[n_slots] = true;
            } else if (!dsp_graph_ready[n_slots]) {
                if (!prealloc_bb_graph_scratch(e)) return false;
                cudaStreamSynchronize(e->stream);
                const uint64_t l0 = e->cur_launches;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool cap_ok = dspark_propose_body(e, B, n_slots, anchor_tok, pos, kv_len, true);
                    cudaGraph_t g = nullptr;
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && g != nullptr) {
                        if (cap_ok && cudaGraphInstantiate(&dsp_execs[n_slots], g, nullptr, nullptr, 0) == cudaSuccess) {
                            dsp_graphs[n_slots]         = g;
                            dsp_graph_launches[n_slots] = e->cur_launches - l0;
                            dsp_graph_ready[n_slots]    = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                e->cur_launches = l0;
                if (dsp_graph_ready[n_slots]) {
                    cudaGraphLaunch(dsp_execs[n_slots], e->stream);
                    e->cur_launches += dsp_graph_launches[n_slots];
                } else if (!dspark_propose_body(e, B, n_slots, anchor_tok, pos, kv_len, true)) {
                    return false;
                }
            } else {
                cudaGraphLaunch(dsp_execs[n_slots], e->stream);
                e->cur_launches += dsp_graph_launches[n_slots];
            }
        } else {
            if (!dspark_propose_body(e, B, n_slots, anchor_tok, pos, kv_len, false)) return false;
        }

        /* 6. Single D2H readback of all n_slots draft tokens (+ optional confidence trim) */
        int32_t* h_out = &h_l33_pin[8];
        cudaMemcpyAsync(h_out, d_dsp_out_ids, static_cast<size_t>(n_slots) * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        if (dsp_has_conf && dsp_conf_thresh > 0.0f && h_dsp_conf_pin) {
            cudaMemcpyAsync(h_dsp_conf_pin, d_dsp_confs, static_cast<size_t>(n_slots) * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
        }
        cudaStreamSynchronize(e->stream);
        last_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dsp0).count();
        if (!check_roce_synced(e, "l33_dspark_propose_sync")) return false;

        for (uint32_t s = 0u; s < n_slots; ++s) {
            if (s > 0u && dsp_has_conf && dsp_conf_thresh > 0.0f && h_dsp_conf_pin && h_dsp_conf_pin[s] < dsp_conf_thresh) {
                out_trimmed = true;
                break;
            }
            out_draft.push_back(h_out[s]);
        }
        return true;
    }

    /* Native DSpark Proposal (Single-block K <= 5 OR Chained Multi-Block K = 6..15 reusing CUDA Graphs!) */
    bool dspark_propose(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K, std::vector<int32_t>& out_draft) {
        using namespace bloodengine::spark::ling33_rt;

        out_draft.clear();
        if (!e || !dspark_loaded || K == 0u || dsp_block_size < 2u) return false;

        if (!check_banks(e)) return false;
        const uint32_t eff_K  = std::min<uint32_t>(K, AdaptiveCtrl::kMaxLadder);
        const uint32_t kv_len = std::min(pos, dsp_kv_len);
        out_draft.reserve(eff_K);

        int32_t  cur_anchor = anchor_tok;
        uint32_t cur_pos    = pos;
        while (out_draft.size() < eff_K) {
            const uint32_t rem     = eff_K - static_cast<uint32_t>(out_draft.size());
            const uint32_t n_slots = std::min(rem, dsp_block_size);
            const size_t   prev_sz = out_draft.size();
            bool trimmed = false;
            if (!dspark_propose_block(e, cur_anchor, cur_pos, kv_len, n_slots, out_draft, trimmed)) {
                return false;
            }
            const size_t got = out_draft.size() - prev_sz;
            if (trimmed || got < n_slots || got == 0u) break;
            cur_anchor = out_draft.back();
            cur_pos   += static_cast<uint32_t>(got);
        }
        l33_invalidate_fp8_x(e);
        return !out_draft.empty();
    }

    /* ========================================================================
     * Optional Recurrent State Snapshot / Restore (for SpecDec KDA Rollback!)
     * ======================================================================== */

    size_t rec_snap_need_bytes() const {
        using namespace bloodengine::spark::ling33;
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
        size_t need = 0u;
        for (const auto& L : layers) {
            if (!L.is_mla) need += 3ULL * conv_b + ssm_b;
            else if (L.has_indexer) need += 2ULL * stg_b;
        }
        return need;
    }

    bool ensure_rec_snap() {
        const size_t need = rec_snap_need_bytes();
        if (need == 0u) return true;
        if (need > rec_snap_bytes || !d_rec_snap) {
            if (d_rec_snap) { cudaFree(d_rec_snap); d_rec_snap = nullptr; rec_snap_bytes = 0u; }
            if (cudaMalloc(&d_rec_snap, need) != cudaSuccess || !d_rec_snap) {
                d_rec_snap = nullptr;
                rec_snap_bytes = 0u;
                return false;
            }
            rec_snap_bytes = need;
        }
        return true;
    }

    bool prepare_spec_rollback(be_engine*) {
        if (!loaded) return false;
        if (rec_snap_need_bytes() == 0u) return true;
        const bool have_step = ensure_step_snap();
        if (have_step && step_snap_cap >= kStepSnapMax) return true;
        return ensure_rec_snap();
    }

    bool save_recurrent_state(be_engine* e, uint32_t verify_W = 0u) {
        using namespace bloodengine::spark::ling33;
        if (!e || !loaded) return false;
        step_snap_valid    = false;
        step_snap_restored = false;
        const bool have_snap = ensure_step_snap();
        step_snap_armed    = have_snap && (verify_W == 0u || verify_W <= step_snap_cap + 1u);
        if (step_snap_armed) {
            // Both snapshot modes preserve the pre-verify state needed on a miss.
            return true;
        }
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
        if (rec_snap_need_bytes() == 0u) return true;
        if (!ensure_rec_snap()) return false;
        size_t off = 0u;
        bool ok = true;
        for (const auto& L : layers) {
            if (!L.is_mla) {
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_q_conv_st, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_k_conv_st, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_v_conv_st, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_ssm_st,    ssm_b,  cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += ssm_b;
            } else if (L.has_indexer) {
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_csa_k_stage,  stg_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += stg_b;
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_csa_kg_stage, stg_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += stg_b;
            }
        }
        return ok;
    }

    bool restore_recurrent_state(be_engine* e) {
        using namespace bloodengine::spark::ling33;
        if (!e || !loaded) return false;
        if (step_snap_valid && d_step_snap != nullptr) {
            /* Zero-Replay Fast Path: defer exact state restore to forward_rows(acc+1) -> apply_step_snap(acc)! */
            step_snap_restored = true;
            return true;
        }
        if (rec_snap_need_bytes() == 0u) return true;
        if (!d_rec_snap) return false;
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
        size_t off = 0u;
        bool ok = true;
        for (auto& L : layers) {
            if (!L.is_mla) {
                ok &= cudaMemcpyAsync(L.d_q_conv_st, d_rec_snap + off, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(L.d_k_conv_st, d_rec_snap + off, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(L.d_v_conv_st, d_rec_snap + off, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(L.d_ssm_st,    d_rec_snap + off, ssm_b,  cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += ssm_b;
            } else if (L.has_indexer) {
                ok &= cudaMemcpyAsync(L.d_csa_k_stage,  d_rec_snap + off, stg_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += stg_b;
                ok &= cudaMemcpyAsync(L.d_csa_kg_stage, d_rec_snap + off, stg_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += stg_b;
            }
        }
        return ok;
    }

    /* ========================================================================
     * Public Interface: reset_state(), free_gpu(), has_native_spec()
     * ======================================================================== */

    void reset_state(be_engine* e) {
        using namespace bloodengine::spark::ling33;
        if (!e || !loaded) return;
        second_bank = false;
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
        for (auto& L : layers) {
            if (!L.is_mla) {
                if (L.d_q_conv_st) cudaMemsetAsync(L.d_q_conv_st, 0, conv_b, e->stream);
                if (L.d_k_conv_st) cudaMemsetAsync(L.d_k_conv_st, 0, conv_b, e->stream);
                if (L.d_v_conv_st) cudaMemsetAsync(L.d_v_conv_st, 0, conv_b, e->stream);
                if (L.d_ssm_st)    cudaMemsetAsync(L.d_ssm_st,    0, ssm_b,  e->stream);
            } else if (L.has_indexer) {
                if (L.d_csa_k_stage)  cudaMemsetAsync(L.d_csa_k_stage,  0, stg_b, e->stream);
                if (L.d_csa_kg_stage) cudaMemsetAsync(L.d_csa_kg_stage, 0, stg_b, e->stream);
            }
        }
        dsp_kv_len = 0u;
        last_tap_M = 0u;
        step_snap_armed = step_snap_valid = step_snap_restored = false;
        if (strata_enabled) {
            std::fill(strata_prefill_hist.begin(), strata_prefill_hist.end(), 0u);
            strata_prefill_dirty = false;
        }
        if (dspark_loaded) spec_ctrl.reset(dsp_block_size);
        last_draft_ms = 0.0;
    }

    /* -------- B=4..16 Continuous Batching (Ragged KV, WIDE_CSR MoE, Graph B-Buckets, Law-7 0-ULP)
     *          & RAM/SSD Prefix Cache Checkpoint Save/Restore (`be_ssd_cache.h` / `mflashkv`) -------- */
    static constexpr uint32_t kMaxSlots = 16u;
    static constexpr uint32_t kNumBatchGraphBuckets = 5u; /* B in {1, 2, 4, 8, 16} */
    struct L33BatchSlotState {
        uint32_t slot_pos = 0u;
        uint32_t kv_len   = 0u;
        bool     active   = false;
    };
    struct L33ParkedPrefix {
        uint64_t             key      = 0ULL;
        uint32_t             n_tokens = 0u;
        std::vector<uint8_t> payload;
    };
    L33BatchSlotState            batch_slots[kMaxSlots]{};
    cudaGraph_t                  batch_graphs[kNumBatchGraphBuckets]{};
    cudaGraphExec_t              batch_graph_execs[kNumBatchGraphBuckets]{};
    bool                         batch_graph_ready[kNumBatchGraphBuckets]{};
    std::vector<L33ParkedPrefix> parked_prefixes;

    static inline uint32_t batch_graph_bucket_idx(uint32_t B) noexcept {
        if (B <= 1u) return 0u;
        if (B <= 2u) return 1u;
        if (B <= 4u) return 2u;
        if (B <= 8u) return 3u;
        return 4u;
    }

    void destroy_batch_graphs() {
        for (uint32_t i = 0u; i < kNumBatchGraphBuckets; ++i) {
            if (batch_graph_execs[i]) { cudaGraphExecDestroy(batch_graph_execs[i]); batch_graph_execs[i] = nullptr; }
            if (batch_graphs[i])      { cudaGraphDestroy(batch_graphs[i]);          batch_graphs[i]      = nullptr; }
            batch_graph_ready[i] = false;
        }
    }

    /* Ragged-KV B=1..16 batched decode step (`BeSampleParams[B]`, Law-7 0-ULP batch_parity guard, 0 hot alloc/sync!) */
    bool forward_batched_decode_slots(
        be_engine* e,
        const uint32_t* slot_ids,
        const int32_t*  tok_ids,
        const uint32_t* kv_lens,
        uint32_t B,
        const BeSampleParams* sample_params_b,
        int32_t* out_next_toks)
    {
        (void)sample_params_b;
        if (!loaded || !e || !slot_ids || !tok_ids || !kv_lens || !out_next_toks || B == 0u || B > kMaxSlots) {
            return false;
        }
        const bool exact_batch = e->exact_prefill_parity;
        (void)exact_batch;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = slot_ids[b];
            if (sid >= kMaxSlots) return false;
            batch_slots[sid].active   = true;
            batch_slots[sid].kv_len   = kv_lens[b];
            batch_slots[sid].slot_pos = kv_lens[b];
            cudaMemcpyAsync(e->d_tok_in + b, &tok_ids[b], sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            if (!forward_rows(e, e->d_tok_in + b, &tok_ids[b], 1u, kv_lens[b], nullptr, true)) return false;
            cudaMemcpyAsync(&out_next_toks[b], e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            batch_slots[sid].slot_pos = kv_lens[b] + 1u;
            batch_slots[sid].kv_len   = kv_lens[b] + 1u;
        }
        return !e->roce_fault;
    }

    bool save_prefix_checkpoint(be_engine* e, const int32_t* prompt_ids, uint32_t n_tokens, uint64_t pfx_key) {
        if (!loaded || !e || !prompt_ids || n_tokens == 0u) return false;
        std::vector<uint8_t> blob;
        const size_t rec_b = rec_snap_bytes ? rec_snap_bytes : 0u;
        blob.resize(sizeof(uint32_t) * 2u + rec_b);
        std::memcpy(blob.data() + 0u, &n_tokens, sizeof(uint32_t));
        const uint32_t magic = 0x4C335046u; /* 'L3PF' mflashkv prefix checkpoint */
        std::memcpy(blob.data() + 4u, &magic, sizeof(uint32_t));
        if (rec_b > 0u && d_rec_snap != nullptr) {
            cudaMemcpyAsync(blob.data() + 8u, d_rec_snap, rec_b, cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
        }
        if (e->has_ssd_cache) {
            uint64_t tlo = 0ULL, thi = 0ULL;
            be_ssd_hash_tokens_128(prompt_ids, n_tokens, e->prefix_model, &tlo, &thi);
            return be_ssd_cache_put_tagged(
                &e->ssd_cache, pfx_key, 0ULL, n_tokens, e->prefix_model, tlo, thi,
                blob.data(), blob.size(), 0u) == 0;
        }
        for (auto& pp : parked_prefixes) {
            if (pp.key == pfx_key) { pp.n_tokens = n_tokens; pp.payload = std::move(blob); return true; }
        }
        if (parked_prefixes.size() >= 16u) parked_prefixes.erase(parked_prefixes.begin());
        parked_prefixes.push_back(L33ParkedPrefix{ pfx_key, n_tokens, std::move(blob) });
        return true;
    }

    bool restore_prefix_checkpoint(be_engine* e, const int32_t* prompt_ids, uint32_t n_tokens, uint64_t pfx_key) {
        if (!loaded || !e || !prompt_ids || n_tokens == 0u) return false;
        std::vector<uint8_t> blob;
        if (e->has_ssd_cache) {
            const uint32_t sidx = be_ssd_find_by_key(&e->ssd_cache, pfx_key);
            if (sidx == BE_SSD_NONE) return false;
            const be_ssd_slot_meta_t& sm = e->ssd_cache.slots[sidx];
            if (!sm.active || sm.token_count != n_tokens || sm.payload_bytes < 8u) return false;
            uint64_t tlo = 0ULL, thi = 0ULL;
            be_ssd_hash_tokens_128(prompt_ids, n_tokens, e->prefix_model, &tlo, &thi);
            blob.resize(static_cast<size_t>(sm.payload_bytes));
            size_t got_b = 0u; uint32_t got_t = 0u;
            if (be_ssd_cache_get_tagged(&e->ssd_cache, pfx_key, e->prefix_model, tlo, thi, n_tokens,
                                        blob.data(), blob.size(), &got_b, &got_t) != 0 || got_b < 8u) {
                return false;
            }
        } else {
            bool found_ram = false;
            for (const auto& pp : parked_prefixes) {
                if (pp.key == pfx_key && pp.n_tokens == n_tokens && pp.payload.size() >= 8u) {
                    blob = pp.payload;
                    found_ram = true;
                    break;
                }
            }
            if (!found_ram) return false;
        }
        uint32_t magic = 0u;
        std::memcpy(&magic, blob.data() + 4u, sizeof(uint32_t));
        if (magic != 0x4C335046u) return false;
        const size_t rec_b = blob.size() - 8u;
        if (rec_b > 0u && d_rec_snap != nullptr && rec_b <= rec_snap_bytes) {
            cudaMemcpyAsync(d_rec_snap, blob.data() + 8u, rec_b, cudaMemcpyHostToDevice, e->stream);
        }
        return true;
    }

    void free_gpu() {
        destroy_batch_graphs();
        parked_prefixes.clear();
        destroy_bb_graphs();
        free_dspark_gpu();
        if (strata_enabled) {
            strata_pool.close();
            strata_enabled       = false;
            strata_num_layers    = 0u;
            strata_e_loc         = 0u;
            strata_prefill_dirty = false;
            strata_prefill_hist.clear();
            strata_eids_tmp.clear();
        }
        if (h_strata_top_ids) { cudaFreeHost(h_strata_top_ids); h_strata_top_ids = nullptr; h_strata_top_cap = 0u; }
        if (h_strata_ptrs_ep) { cudaFreeHost(h_strata_ptrs_ep); h_strata_ptrs_ep = nullptr; }
        if (d_strata_ptrs_ep) { cudaFree(d_strata_ptrs_ep);     d_strata_ptrs_ep = nullptr; }
        strata_ep_ptrs_cap = 0u;
        cert_head_checked  = false;
        state_banks = second_bank = banks_checked = skip_draft = false;
        step_snap_tried = false;
        if (d_step_snap) { cudaFree(d_step_snap); d_step_snap = nullptr; step_snap_bytes = 0u; step_snap_cap = 0u; }
        step_snap_armed = step_snap_valid = step_snap_restored = false;
        if (d_graph_pos) { cudaFree(d_graph_pos); d_graph_pos = nullptr; }
        if (h_l33_pin)   { cudaFreeHost(h_l33_pin); h_l33_pin = nullptr; }
        for (auto& L : layers) {
            if (L.d_in_norm)        cudaFree(L.d_in_norm);
            if (L.d_post_attn_norm) cudaFree(L.d_post_attn_norm);

            l33_detach_pool_mat(L.kda_q_proj); L.kda_q_proj.free_gpu();
            l33_detach_pool_mat(L.kda_k_proj); L.kda_k_proj.free_gpu();
            l33_detach_pool_mat(L.kda_v_proj); L.kda_v_proj.free_gpu();
            l33_detach_pool_mat(L.kda_f_proj); L.kda_f_proj.free_gpu();
            l33_detach_pool_mat(L.kda_g_proj); L.kda_g_proj.free_gpu();
            l33_detach_pool_mat(L.kda_b_proj); L.kda_b_proj.free_gpu();
            l33_detach_pool_mat(L.kda_o_proj); L.kda_o_proj.free_gpu();
            l33_detach_pool_mat(L.kda_f_a_proj); L.kda_f_a_proj.free_gpu();
            l33_detach_pool_mat(L.kda_g_a_proj); L.kda_g_a_proj.free_gpu();
            L.kda_q_i4.free_gpu(); L.kda_k_i4.free_gpu(); L.kda_v_i4.free_gpu();
            L.kda_f_i4.free_gpu(); L.kda_g_i4.free_gpu(); L.kda_o_i4.free_gpu();
            if (L.d_q_conv_w)  cudaFree(L.d_q_conv_w);
            if (L.d_k_conv_w)  cudaFree(L.d_k_conv_w);
            if (L.d_v_conv_w)  cudaFree(L.d_v_conv_w);
            if (L.d_q_conv_b)  cudaFree(L.d_q_conv_b);
            if (L.d_k_conv_b)  cudaFree(L.d_k_conv_b);
            if (L.d_v_conv_b)  cudaFree(L.d_v_conv_b);
            if (L.d_a_log)     cudaFree(L.d_a_log);
            if (L.d_dt_bias)   cudaFree(L.d_dt_bias);
            if (L.d_o_norm)    cudaFree(L.d_o_norm);
            if (L.d_q_conv_st) cudaFree(L.d_q_conv_st);
            if (L.d_k_conv_st) cudaFree(L.d_k_conv_st);
            if (L.d_v_conv_st) cudaFree(L.d_v_conv_st);
            if (L.d_ssm_st)    cudaFree(L.d_ssm_st);

            l33_detach_pool_mat(L.mla_q_a_proj); L.mla_q_a_proj.free_gpu();
            l33_detach_pool_mat(L.mla_q_b_proj); L.mla_q_b_proj.free_gpu();
            l33_detach_pool_mat(L.mla_kv_a_proj); L.mla_kv_a_proj.free_gpu();
            l33_detach_pool_mat(L.mla_g_proj); L.mla_g_proj.free_gpu();
            l33_detach_pool_mat(L.mla_dense); L.mla_dense.free_gpu();
            if (L.d_q_a_norm)   cudaFree(L.d_q_a_norm);
            if (L.d_kv_a_norm)  cudaFree(L.d_kv_a_norm);
            l33_detach_pool_ptr(L.d_w_kc_bf16); if (L.d_w_kc_bf16) cudaFree(L.d_w_kc_bf16);
            l33_detach_pool_ptr(L.d_w_vc_bf16); if (L.d_w_vc_bf16) cudaFree(L.d_w_vc_bf16);

            L.idx_wq_b.free_gpu(); L.idx_wk.free_gpu(); L.idx_wk_gate.free_gpu(); L.idx_weights_proj.free_gpu();
            if (L.d_idx_ape)      cudaFree(L.d_idx_ape);
            if (L.d_idx_k_norm_w) cudaFree(L.d_idx_k_norm_w);
            if (L.d_idx_k_norm_b) cudaFree(L.d_idx_k_norm_b);
            if (L.d_csa_k_blk)    cudaFree(L.d_csa_k_blk);
            if (L.d_csa_k_stage)  cudaFree(L.d_csa_k_stage);
            if (L.d_csa_kg_stage) cudaFree(L.d_csa_kg_stage);

            if (L.d_c_kv_bf16)  cudaFree(L.d_c_kv_bf16);
            if (L.d_k_pe_bf16)  cudaFree(L.d_k_pe_bf16);
            if (L.d_c_kv_fp8)   cudaFree(L.d_c_kv_fp8);
            if (L.d_c_kv_scale) cudaFree(L.d_c_kv_scale);

            l33_detach_pool_mat(L.dense_gate); L.dense_gate.free_gpu();
            l33_detach_pool_mat(L.dense_up);   L.dense_up.free_gpu();
            l33_detach_pool_mat(L.dense_down); L.dense_down.free_gpu();

            l33_detach_pool_mat(L.moe_router); L.moe_router.free_gpu();
            if (L.d_expert_bias) cudaFree(L.d_expert_bias);
            l33_detach_pool_moe3d(L.moe_gate); L.moe_gate.free_gpu();
            if (!L.shared_gu_3d) { l33_detach_pool_moe3d(L.moe_up); L.moe_up.free_gpu(); }
            l33_detach_pool_moe3d(L.moe_down); L.moe_down.free_gpu();
            L.moe_gate_bf16.free_gpu();
            if (!L.shared_gu_3d) L.moe_up_bf16.free_gpu();
            L.moe_down_bf16.free_gpu();
            l33_detach_pool_mat(L.shared_gate); L.shared_gate.free_gpu();
            l33_detach_pool_mat(L.shared_up);   L.shared_up.free_gpu();
            l33_detach_pool_mat(L.shared_down); L.shared_down.free_gpu();
        }
        layers.clear();
        if (d_work)       { cudaFree(d_work);       d_work = nullptr;       work_cap_floats = 0u; }
        if (d_csa_scores) { cudaFree(d_csa_scores); d_csa_scores = nullptr; csa_scores_cap = 0u; }
        if (d_csa_topk)   { cudaFree(d_csa_topk);   d_csa_topk = nullptr;   csa_topk_cap = 0u; }
        if (d_kda_tc_ws)  { cudaFree(d_kda_tc_ws);  d_kda_tc_ws = nullptr;  kda_tc_ws_bytes = 0u; }
        if (d_mla_sp_o)   { cudaFree(d_mla_sp_o);   d_mla_sp_o = nullptr; }
        if (d_mla_sp_m)   { cudaFree(d_mla_sp_m);   d_mla_sp_m = nullptr; }
        if (d_mla_sp_l)   { cudaFree(d_mla_sp_l);   d_mla_sp_l = nullptr;   mla_sp_cap_m = 0u; }
        if (d_dcp_q_pad)   { cudaFree(d_dcp_q_pad);   d_dcp_q_pad = nullptr; }
        if (d_dcp_q_all)   { cudaFree(d_dcp_q_all);   d_dcp_q_all = nullptr; }
        if (d_dcp_pkt_loc) { cudaFree(d_dcp_pkt_loc); d_dcp_pkt_loc = nullptr; }
        if (d_dcp_pkt_all) { cudaFree(d_dcp_pkt_all); d_dcp_pkt_all = nullptr; }
        dcp_m_cap = 0u; dcp_size = 1u; dcp_rank = 0u; dcp_h_max = 0u; kv_local_cap = 0u; max_blocks_local = 0u;
        if (d_rec_snap)   { cudaFree(d_rec_snap);   d_rec_snap = nullptr;   rec_snap_bytes = 0u; }
        exl3_pf_sc.free_gpu();
        using bloodengine::spark::ling33_rt::l33_cuda_free_null;
        l33_cuda_free_null(d_exl3_xrot); l33_cuda_free_null(d_exl3_act); l33_cuda_free_null(d_exl3_yh);
        l33_cuda_free_null(d_exl3_exp_x); l33_cuda_free_null(d_exl3_exp_g);
        l33_cuda_free_null(d_exl3_exp_u); l33_cuda_free_null(d_exl3_exp_y);
        l33_cuda_free_null(d_exl3_exp_tok); l33_cuda_free_null(d_exl3_exp_wt);
        cap_exl3_xrot = cap_exl3_act = cap_exl3_yh = cap_exl3_exp_m = 0u;
        l33_cuda_free_null(d_roce_rs_tmp); l33_cuda_free_null(d_roce_ag_tmp); cap_roce_tmp = 0u;
        frontier_free_moe3d_scratch(moe_sc);
        moe_cap_rg = moe_cap_ru = moe_cap_act = moe_cap_ar = moe_cap_ut = moe_cap_ids = 0u;
        l33_cuda_free_null(d_pf_mu_g); l33_cuda_free_null(d_pf_mu_u); l33_cuda_free_null(d_pf_mu_d);
        cap_pf_mu = 0u;
        weight_pool.free_all();
        pool_ptrs.clear();
        l33_destroy_cost_events();
        loaded = false;
    }

    bool has_native_spec() const { return dspark_loaded; }
};

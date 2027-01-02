/*
 * spark_dflash2.cuh — Native GB10 (sm_121a) 5-Layer DFlash2 Block-Diffusion Speculative Drafter
 *                     (Multi-Layer Target Hidden-State Conditioning, Dynamic Grouped Conv,
 *                      Non-Causal SWA-2048 GQA-4 Split-KV Attention, Row-Indexed Active-Vocab
 *                      Target LM-Head, 256-Rank Markov Candidate Selector, & Adaptive Controller).
 *
 * Strictly preserves 0-ULP greedy parity (`--spec 0` == `--spec 1`) via full-vocab target verify.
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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace bloodengine::spark::dflash2 {

using namespace bloodengine::cuda_math;

struct Df2TopKCand {
    float   val;
    int32_t id;
};

/* ============================================================================
 * 1. DFlash2 Device Kernels (0 Spills, 0 Stack, 0 Odd-UR LDGSTS, PDL-Enabled)
 * ============================================================================ */

static __device__ __forceinline__ float df2_warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

static __device__ __forceinline__ float df2_block_sum_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = df2_warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float s = (lane < 8) ? sm[lane] : 0.0f;
    s = df2_warp_sum(s);
    __syncthreads();
    return s;
}

/* Copy target post-layer `d_x [M, H]` into rank-sliced `d_taps [M, fc_k_loc]` at tap slot `tap_idx` */
__global__ __launch_bounds__(256, 4) void k_df2_capture_tap_f32(
    const float* __restrict__ d_x,
    float*       __restrict__ d_taps,
    uint32_t M, uint32_t H, uint32_t tap_idx, uint32_t col_lo, uint32_t fc_k_loc)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * H;
    if (idx < tot) {
        const uint32_t row  = static_cast<uint32_t>(idx / H);
        const uint32_t col  = static_cast<uint32_t>(idx - static_cast<size_t>(row) * H);
        const uint32_t gcol = tap_idx * H + col;
        if (gcol >= col_lo && gcol < col_lo + fc_k_loc) {
            d_taps[static_cast<size_t>(row) * fc_k_loc + (gcol - col_lo)] = d_x[idx];
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_df2_capture_tap_bf16(
    const __nv_bfloat16* __restrict__ d_x,
    float*               __restrict__ d_taps,
    uint32_t M, uint32_t H, uint32_t tap_idx, uint32_t col_lo, uint32_t fc_k_loc)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * H;
    if (idx < tot) {
        const uint32_t row  = static_cast<uint32_t>(idx / H);
        const uint32_t col  = static_cast<uint32_t>(idx - static_cast<size_t>(row) * H);
        const uint32_t gcol = tap_idx * H + col;
        if (gcol >= col_lo && gcol < col_lo + fc_k_loc) {
            d_taps[static_cast<size_t>(row) * fc_k_loc + (gcol - col_lo)] = __bfloat162float(d_x[idx]);
        }
    }
    BE_PDL_TAIL();
}

/* Collapse 4-stream (or hc-stream) mHC residual `d_h [M, hc, H]` -> mean `[M, H]` directly into `d_taps` */
__global__ __launch_bounds__(256, 4) void k_df2_capture_tap_hc_mean_f32(
    const float* __restrict__ d_h,
    float*       __restrict__ d_taps,
    uint32_t M, uint32_t H, uint32_t hc, uint32_t tap_idx, uint32_t col_lo, uint32_t fc_k_loc)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * H;
    if (idx < tot && hc > 0u) {
        const uint32_t row  = static_cast<uint32_t>(idx / H);
        const uint32_t col  = static_cast<uint32_t>(idx - static_cast<size_t>(row) * H);
        const uint32_t gcol = tap_idx * H + col;
        if (gcol >= col_lo && gcol < col_lo + fc_k_loc) {
            const size_t base = static_cast<size_t>(row) * hc * H + col;
            float sum = 0.0f;
            for (uint32_t s = 0u; s < hc; ++s) sum += d_h[base + static_cast<size_t>(s) * H];
            d_taps[static_cast<size_t>(row) * fc_k_loc + (gcol - col_lo)] = sum * (1.0f / static_cast<float>(hc));
        }
    }
    BE_PDL_TAIL();
}

/* Grouped Dynamic Conv (side = 0: pre-sublayer input conditioning) */
__global__ __launch_bounds__(256, 4) void k_df2_grouped_conv0_f32(
    const float*         __restrict__ x,      /* [rows, H] */
    const float*         __restrict__ delta,  /* [rows, 2, taps, groups] */
    const __nv_bfloat16* __restrict__ base,   /* [2, taps, H] */
    float*               __restrict__ out,    /* [rows, H] */
    uint32_t rows, uint32_t H, uint32_t taps, uint32_t group_size)
{
    BE_PDL_ENTRY();
    const uint32_t ch  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (ch < H && row < rows) {
        const uint32_t groups = H / group_size;
        const uint32_t grp    = ch / group_size;

        float acc = 0.0f;
        for (uint32_t t = 0; t < taps && t <= row; ++t) {
            const float xv = x[static_cast<size_t>(row - t) * H + ch];
            const float bv = __bfloat162float(base[static_cast<size_t>(t) * H + ch]);
            const float dv = delta[(static_cast<size_t>(row * 2u) * taps + t) * groups + grp];
            acc = fmaf(bv + dv, xv, acc);
        }
        out[static_cast<size_t>(row) * H + ch] = acc;
    }
    BE_PDL_TAIL();
}

/* Fused Grouped Dynamic Conv (side = 1: post-sublayer) + Residual Add + Next RMSNorm */
__global__ __launch_bounds__(256, 3) void k_df2_grouped_conv1_add_rmsnorm_f32(
    float*               __restrict__ h,       /* [rows, D] updated in-place */
    const float*         __restrict__ y,       /* [rows, D] */
    const float*         __restrict__ delta,   /* [rows, 2, taps, groups] nullable */
    const __nv_bfloat16* __restrict__ base,    /* [2, taps, D] nullable */
    const float*         __restrict__ next_w,  /* [D] */
    float*               __restrict__ next_x,  /* [rows (or rows-1 if skip_row0), D] */
    uint32_t rows, uint32_t D, uint32_t taps, uint32_t group_size, float eps, uint32_t skip_row0)
{
    BE_PDL_ENTRY();
    __shared__ float s_buf[8192];
    const uint32_t row = blockIdx.x;
    if (row < rows) {
        float* hr = h + static_cast<size_t>(row) * D;
        float sq_h = 0.0f;

        if (base && delta) {
            const uint32_t groups = D / group_size;
            for (uint32_t ch = threadIdx.x; ch < D; ch += 256u) {
                const uint32_t grp = ch / group_size;
                float acc = 0.0f;
                for (uint32_t t = 0; t < taps && t <= row; ++t) {
                    const float yv = y[static_cast<size_t>(row - t) * D + ch];
                    const float bv = __bfloat162float(base[static_cast<size_t>(taps + t) * D + ch]);
                    const float dv = delta[(static_cast<size_t>(row * 2u + 1u) * taps + t) * groups + grp];
                    acc = fmaf(bv + dv, yv, acc);
                }
                /* Round through BF16 to match DFlash2 training numerics */
                const float ybf  = __bfloat162float(__float2bfloat16_rn(acc));
                const float hnew = __bfloat162float(__float2bfloat16_rn(hr[ch] + ybf));
                hr[ch] = hnew;
                if (D <= 8192u) s_buf[ch] = hnew;
                sq_h = fmaf(hnew, hnew, sq_h);
            }
        } else {
            const float* yr = y + static_cast<size_t>(row) * D;
            for (uint32_t ch = threadIdx.x; ch < D; ch += 256u) {
                const float hnew = __bfloat162float(__float2bfloat16_rn(hr[ch] + yr[ch]));
                hr[ch] = hnew;
                if (D <= 8192u) s_buf[ch] = hnew;
                sq_h = fmaf(hnew, hnew, sq_h);
            }
        }
        if (!(skip_row0 && row == 0u)) {
            const float inv_h = rsqrtf(df2_block_sum_256(sq_h) / static_cast<float>(D) + eps);
            const uint32_t out_row = skip_row0 ? (row - 1u) : row;
            float* nr = next_x + static_cast<size_t>(out_row) * D;
            for (uint32_t ch = threadIdx.x; ch < D; ch += 256u) {
                const float hv = (D <= 8192u) ? s_buf[ch] : hr[ch];
                nr[ch] = __bfloat162float(__float2bfloat16_rn(hv * inv_h * next_w[ch]));
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused Per-Head Q/K RMSNorm + Half-Split RoPE + Circular Ring BF16 KV Store (q_heads==0 during commit_taps!) */
__global__ __launch_bounds__(32, 8) void k_df2_qknorm_rope_kv_ring(
    float*         __restrict__ d_q,        /* [M, QH, 128] nullable when QH == 0 */
    const float*   __restrict__ d_k,        /* [M, KVH, 128] */
    const float*   __restrict__ d_v,        /* [M, KVH, 128] */
    const float*   __restrict__ d_q_norm,   /* [128] nullable */
    const float*   __restrict__ d_k_norm,   /* [128] */
    const float*   __restrict__ d_inv_freq, /* [64] */
    __nv_bfloat16* __restrict__ k_cache,    /* [KVH, kv_cap, 128] circular ring */
    __nv_bfloat16* __restrict__ v_cache,    /* [KVH, kv_cap, 128] circular ring */
    uint32_t M, uint32_t q_heads, uint32_t kv_heads, uint32_t kv_cap,
    uint32_t start_pos, float eps, const uint32_t* d_start_pos = nullptr)
{
    BE_PDL_ENTRY();
    __shared__ float s_vec[128];
    const uint32_t h_idx = blockIdx.x;
    const uint32_t m     = blockIdx.y;
    const uint32_t lane  = threadIdx.x;
    if (m < M && h_idx < q_heads + kv_heads) {
        const uint32_t sp_val = d_start_pos ? *d_start_pos : start_pos;
        const float pos_f = static_cast<float>(sp_val + m);

        if (h_idx < q_heads) {
            const size_t base = (static_cast<size_t>(m) * q_heads + h_idx) * 128ULL;
            float v0 = d_q[base + lane];
            float v1 = d_q[base + lane + 32u];
            float v2 = d_q[base + lane + 64u];
            float v3 = d_q[base + lane + 96u];
            float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            const float inv = rsqrtf(df2_warp_sum(sq) * (1.0f / 128.0f) + eps);
            if (d_q_norm) {
                v0 *= inv * d_q_norm[lane];
                v1 *= inv * d_q_norm[lane + 32u];
                v2 *= inv * d_q_norm[lane + 64u];
                v3 *= inv * d_q_norm[lane + 96u];
            }
            s_vec[lane]       = v0; s_vec[lane + 32u] = v1;
            s_vec[lane + 64u] = v2; s_vec[lane + 96u] = v3;
            __syncwarp();

            #pragma unroll
            for (uint32_t p = 0; p < 2u; ++p) {
                const uint32_t i = lane + p * 32u;
                float s, c;
                be_sincosf_zerostack(pos_f * __ldg(&d_inv_freq[i]), &s, &c);
                const float x0 = s_vec[i];
                const float x1 = s_vec[i + 64u];
                d_q[base + i]       = x0 * c - x1 * s;
                d_q[base + i + 64u] = x1 * c + x0 * s;
            }
        } else {
            const uint32_t kh = h_idx - q_heads;
            const size_t kbase = (static_cast<size_t>(m) * kv_heads + kh) * 128ULL;
            float k0 = d_k[kbase + lane];
            float k1 = d_k[kbase + lane + 32u];
            float k2 = d_k[kbase + lane + 64u];
            float k3 = d_k[kbase + lane + 96u];
            float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            const float inv = rsqrtf(df2_warp_sum(sq) * (1.0f / 128.0f) + eps);
            if (d_k_norm) {
                k0 *= inv * d_k_norm[lane];
                k1 *= inv * d_k_norm[lane + 32u];
                k2 *= inv * d_k_norm[lane + 64u];
                k3 *= inv * d_k_norm[lane + 96u];
            }
            s_vec[lane]       = k0; s_vec[lane + 32u] = k1;
            s_vec[lane + 64u] = k2; s_vec[lane + 96u] = k3;
            __syncwarp();

            const uint32_t ring_slot = (sp_val + m) % kv_cap;
            const size_t dst = (static_cast<size_t>(kh) * kv_cap + ring_slot) * 128ULL;
            #pragma unroll
            for (uint32_t p = 0; p < 2u; ++p) {
                const uint32_t i = lane + p * 32u;
                float s, c;
                be_sincosf_zerostack(pos_f * __ldg(&d_inv_freq[i]), &s, &c);
                const float x0 = s_vec[i];
                const float x1 = s_vec[i + 64u];
                k_cache[dst + i]       = __float2bfloat16_rn(x0 * c - x1 * s);
                k_cache[dst + i + 64u] = __float2bfloat16_rn(x1 * c + x0 * s);
                v_cache[dst + i]       = __float2bfloat16_rn(d_v[kbase + i]);
                v_cache[dst + i + 64u] = __float2bfloat16_rn(d_v[kbase + i + 64u]);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Non-Causal SWA-2048 Shared-KV Split-KV GQA Attention for DFlash2 Masked Block Proposal!
 * In DFlash2 (`is_causal == false`), every draft row `r in [0..M)` attends to:
 *   `[min(block_ctx_len, max(0, block_ctx_len + r + 1 - window)) .. block_ctx_len + M)`! */
__global__ __launch_bounds__(256, 2) void k_df2_noncausal_splitkv_part_d128(
    const float*         __restrict__ q,          /* [M, QH, 128] */
    const __nv_bfloat16* __restrict__ k_cache,    /* [KVH, kv_cap, 128] */
    const __nv_bfloat16* __restrict__ v_cache,    /* [KVH, kv_cap, 128] */
    float*               __restrict__ split_buf,  /* [(m * QH + qh) * num_splits + sp] * 130 */
    uint32_t M, uint32_t q_heads, uint32_t kv_heads, uint32_t kv_cap,
    uint32_t block_ctx_len, uint32_t window, float scale, uint32_t num_splits,
    const uint32_t* d_block_ctx_len = nullptr)
{
    BE_PDL_ENTRY();
    constexpr int BKV = 16;
    __shared__ __align__(16) float s_k[BKV][132];
    __shared__ __align__(16) float s_v[BKV][132];

    const uint32_t sp  = blockIdx.x;
    const uint32_t kh  = blockIdx.y;
    const uint32_t gqa = q_heads / kv_heads; /* 4 for 32/8 (Muse), 8 for 16/2 (Qwen4)! */
    const uint32_t rows_per_cta = (gqa <= 4u) ? (8u / gqa) : 1u;
    const uint32_t h_groups     = (gqa > 8u) ? ((gqa + 7u) >> 3u) : 1u;
    const uint32_t m_blk        = blockIdx.z / h_groups;
    const uint32_t hg           = blockIdx.z - m_blk * h_groups;
    const uint32_t m0           = m_blk * rows_per_cta;
    if (sp >= num_splits || kh >= kv_heads || m0 >= M) { BE_PDL_TAIL(); return; }

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t r_sub = (gqa <= 8u) ? (warp / gqa) : 0u;
    const uint32_t h_sub = (gqa <= 8u) ? (warp - r_sub * gqa) : (hg * 8u + warp);
    const uint32_t row   = m0 + r_sub;
    const bool valid_w   = (r_sub < rows_per_cta) && (row < M) && (h_sub < gqa);
    const uint32_t qh    = kh * gqa + h_sub;

    const int bcl      = static_cast<int>(d_block_ctx_len ? *d_block_ctx_len : block_ctx_len);
    const int k_hi     = bcl + static_cast<int>(M);
    const int k_lo_row = (window > 0u) ? min(bcl, max(0, bcl + static_cast<int>(row) + 1 - static_cast<int>(window))) : 0;
    const int cta_k_lo = (window > 0u) ? min(bcl, max(0, bcl + static_cast<int>(m0) + 1 - static_cast<int>(window))) : 0;
    const int span     = max(0, k_hi - cta_k_lo);
    const int chunk    = ((span + static_cast<int>(num_splits) - 1) / static_cast<int>(num_splits) + 15) & ~15;
    const int s_lo     = cta_k_lo + static_cast<int>(sp) * chunk;
    const int s_hi     = min(k_hi, s_lo + chunk);

    float qv[4]  = { 0, 0, 0, 0 };
    float acc[4] = { 0, 0, 0, 0 };
    float m_max  = -1e30f;
    float l_sum  = 0.0f;

    if (s_lo < s_hi) {
        if (valid_w) {
            const float* qp = q + (static_cast<size_t>(row) * q_heads + qh) * 128ULL;
            qv[0] = qp[lane]        * scale;
            qv[1] = qp[lane + 32u]  * scale;
            qv[2] = qp[lane + 64u]  * scale;
            qv[3] = qp[lane + 96u]  * scale;
        }
        const size_t kh_base = static_cast<size_t>(kh) * kv_cap * 128ULL;
        for (int kt0 = s_lo; kt0 < s_hi; kt0 += BKV) {
            const int t_cnt = min(BKV, s_hi - kt0);
            for (uint32_t idx = tid; idx < BKV * 128u; idx += 256u) {
                const uint32_t kr  = idx >> 7u;
                const uint32_t col = idx & 127u;
                float kv_f = 0.0f, vv_f = 0.0f;
                if (static_cast<int>(kr) < t_cnt) {
                    const uint32_t slot = static_cast<uint32_t>(kt0 + static_cast<int>(kr)) % kv_cap;
                    const size_t off = kh_base + static_cast<size_t>(slot) * 128ULL + col;
                    kv_f = __bfloat162float(__ldg(&k_cache[off]));
                    vv_f = __bfloat162float(__ldg(&v_cache[off]));
                }
                s_k[kr][col] = kv_f;
                s_v[kr][col] = vv_f;
            }
            __syncthreads();

            if (valid_w) {
                for (int kr = 0; kr < t_cnt; ++kr) {
                    const int kp = kt0 + kr;
                    if (kp < k_lo_row || kp >= k_hi) continue;
                    float dot = qv[0] * s_k[kr][lane]
                              + qv[1] * s_k[kr][lane + 32u]
                              + qv[2] * s_k[kr][lane + 64u]
                              + qv[3] * s_k[kr][lane + 96u];
                    const float sc = df2_warp_sum(dot);
                    const float nm = fmaxf(m_max, sc);
                    const float al = (m_max <= -1e29f) ? 0.0f : expf(m_max - nm);
                    const float be = expf(sc - nm);
                    l_sum = l_sum * al + be;
                    acc[0] = acc[0] * al + be * s_v[kr][lane];
                    acc[1] = acc[1] * al + be * s_v[kr][lane + 32u];
                    acc[2] = acc[2] * al + be * s_v[kr][lane + 64u];
                    acc[3] = acc[3] * al + be * s_v[kr][lane + 96u];
                    m_max = nm;
                }
            }
            __syncthreads();
        }
    }

    if (valid_w) {
        float* dst = split_buf + ((static_cast<size_t>(row) * q_heads + qh) * num_splits + sp) * 130ULL;
        if (lane == 0u) { dst[0] = m_max; dst[1] = l_sum; }
        dst[2u + lane]       = acc[0];
        dst[2u + lane + 32u] = acc[1];
        dst[2u + lane + 64u] = acc[2];
        dst[2u + lane + 96u] = acc[3];
    }
    BE_PDL_TAIL();
}

/* Row-Indexed Shared-X Active-Vocab Draft LM-Head (reads ~33K active rows instead of 202K -> 6x faster draft head!) */
__global__ __launch_bounds__(256, 2) void k_df2_indexed_lm_head_affine_bm16(
    const uint32_t*      __restrict__ w,
    const __nv_bfloat16* __restrict__ s,
    const __nv_bfloat16* __restrict__ b,
    const int32_t*       __restrict__ active_rows, /* [num_active] */
    const float*         __restrict__ x,           /* [M <= 16, K] */
    float*               __restrict__ logits,      /* [M, num_active] */
    uint32_t M, uint32_t num_active, uint32_t K,
    uint32_t bits, uint32_t gs, uint32_t wpr,
    float out_mult, float softcap)
{
    BE_PDL_ENTRY();
    /* Bank-free shared activation cache for up to 16 draft rows x 256-col K tile */
    __shared__ float s_x[16][260];

    const uint32_t wid    = threadIdx.x >> 5u; /* 0..7 -> 8 warps = 8 active vocab rows/CTA */
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t a_idx  = blockIdx.x * 8u + wid;
    const bool valid_row  = (a_idx < num_active);
    const uint32_t v_row  = valid_row ? static_cast<uint32_t>(active_rows[a_idx]) : 0u;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    const uint32_t gpr  = K / gs;
    const uint32_t mask = (bits == 32u) ? 0xffffffffu : ((1u << bits) - 1u);
    const uint32_t*      wr = w + static_cast<size_t>(v_row) * wpr;
    const __nv_bfloat16* sr = s + static_cast<size_t>(v_row) * gpr;
    const __nv_bfloat16* br = b + static_cast<size_t>(v_row) * gpr;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t kc = min(256u, K - k0);
        for (uint32_t idx = threadIdx.x; idx < M * kc; idx += 256u) {
            const uint32_t rm = idx / kc;
            const uint32_t ck = idx - rm * kc;
            s_x[rm][ck] = x[static_cast<size_t>(rm) * K + k0 + ck];
        }
        __syncthreads();

        if (valid_row) {
            if (bits == 4u && (kc & 7u) == 0u) {
                for (uint32_t ck = lane * 8u; ck < kc; ck += 256u) {
                    const uint32_t col  = k0 + ck;
                    const uint32_t word = __ldg(&wr[col >> 3u]);
                    const uint32_t g    = col / gs;
                    const float sc = __bfloat162float(__ldg(&sr[g]));
                    const float bi = __bfloat162float(__ldg(&br[g]));
                    float wv[8];
                    #pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) {
                        wv[j] = fmaf(static_cast<float>((word >> (j * 4u)) & 15u), sc, bi);
                    }
                    #pragma unroll
                    for (uint32_t m = 0; m < 16u; ++m) {
                        if (m < M) {
                            #pragma unroll
                            for (uint32_t j = 0; j < 8u; ++j) acc[m] = fmaf(wv[j], s_x[m][ck + j], acc[m]);
                        }
                    }
                }
            } else if (bits == 6u && (kc & 15u) == 0u && gs >= 16u) {
                /* Fast vectorized 6-bit (JANG_6M): 3 x u32 = 16 weights/chunk, 16x faster than bit-by-bit! */
                for (uint32_t ck = lane * 16u; ck < kc; ck += 512u) {
                    const uint32_t col = k0 + ck;
                    const uint32_t wb  = (col >> 4u) * 3u;
                    const uint32_t w0  = __ldg(&wr[wb + 0u]);
                    const uint32_t w1  = __ldg(&wr[wb + 1u]);
                    const uint32_t w2  = __ldg(&wr[wb + 2u]);
                    const uint32_t g   = col / gs;
                    const float sc = __bfloat162float(__ldg(&sr[g]));
                    const float bi = __bfloat162float(__ldg(&br[g]));
                    const uint32_t qs[16] = {
                        w0 & 63u, (w0 >> 6) & 63u, (w0 >> 12) & 63u, (w0 >> 18) & 63u,
                        (w0 >> 24) & 63u, ((w0 >> 30) | ((w1 & 15u) << 2)) & 63u,
                        (w1 >> 4) & 63u, (w1 >> 10) & 63u, (w1 >> 16) & 63u, (w1 >> 22) & 63u,
                        ((w1 >> 28) | ((w2 & 3u) << 4)) & 63u, (w2 >> 2) & 63u,
                        (w2 >> 8) & 63u, (w2 >> 14) & 63u, (w2 >> 20) & 63u, (w2 >> 26) & 63u
                    };
                    float wv[16];
                    #pragma unroll
                    for (uint32_t j = 0; j < 16u; ++j) wv[j] = fmaf(static_cast<float>(qs[j]), sc, bi);
                    #pragma unroll
                    for (uint32_t m = 0; m < 16u; ++m) {
                        if (m < M) {
                            #pragma unroll
                            for (uint32_t j = 0; j < 16u; ++j) acc[m] = fmaf(wv[j], s_x[m][ck + j], acc[m]);
                        }
                    }
                }
            } else if (bits == 8u && (kc & 3u) == 0u && gs >= 4u) {
                for (uint32_t ck = lane * 4u; ck < kc; ck += 128u) {
                    const uint32_t col  = k0 + ck;
                    const uint32_t word = __ldg(&wr[col >> 2u]);
                    const uint32_t g    = col / gs;
                    const float sc = __bfloat162float(__ldg(&sr[g]));
                    const float bi = __bfloat162float(__ldg(&br[g]));
                    const float w0 = fmaf(static_cast<float>(word & 255u), sc, bi);
                    const float w1 = fmaf(static_cast<float>((word >> 8) & 255u), sc, bi);
                    const float w2 = fmaf(static_cast<float>((word >> 16) & 255u), sc, bi);
                    const float w3 = fmaf(static_cast<float>((word >> 24) & 255u), sc, bi);
                    #pragma unroll
                    for (uint32_t m = 0; m < 16u; ++m) {
                        if (m < M) {
                            acc[m] = fmaf(w0, s_x[m][ck + 0u], fmaf(w1, s_x[m][ck + 1u],
                                     fmaf(w2, s_x[m][ck + 2u], fmaf(w3, s_x[m][ck + 3u], acc[m]))));
                        }
                    }
                }
            } else {
                for (uint32_t ck = lane; ck < kc; ck += 32u) {
                    const uint32_t col = k0 + ck;
                    const uint32_t bit = col * bits;
                    const uint32_t wi  = bit >> 5u, sh = bit & 31u;
                    uint32_t q = __ldg(&wr[wi]) >> sh;
                    if (sh + bits > 32u && wi + 1u < wpr) q |= __ldg(&wr[wi + 1u]) << (32u - sh);
                    const uint32_t g = col / gs;
                    const float wv = fmaf(static_cast<float>(q & mask),
                                          __bfloat162float(__ldg(&sr[g])),
                                          __bfloat162float(__ldg(&br[g])));
                    #pragma unroll
                    for (uint32_t m = 0; m < 16u; ++m) {
                        if (m < M) acc[m] = fmaf(wv, s_x[m][ck], acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        #pragma unroll
        for (uint32_t m = 0; m < 16u; ++m) {
            if (m < M) {
                float v = df2_warp_sum(acc[m]) * out_mult;
                if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                if (lane == 0u) logits[static_cast<size_t>(m) * num_active + a_idx] = v;
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_df2_indexed_lm_head_bf16_bm16(
    const __nv_bfloat16* __restrict__ w,
    const int32_t*       __restrict__ active_rows,
    const float*         __restrict__ x,
    float*               __restrict__ logits,
    uint32_t M, uint32_t num_active, uint32_t K,
    float out_mult, float softcap)
{
    BE_PDL_ENTRY();
    __shared__ float s_x[16][260];
    const uint32_t wid   = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t a_idx = blockIdx.x * 8u + wid;
    const bool valid_row = (a_idx < num_active);
    const uint32_t v_row = valid_row ? static_cast<uint32_t>(active_rows[a_idx]) : 0u;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
    const __nv_bfloat16* wr = w + static_cast<size_t>(v_row) * K;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t kc = min(256u, K - k0);
        for (uint32_t idx = threadIdx.x; idx < M * kc; idx += 256u) {
            const uint32_t rm = idx / kc;
            const uint32_t ck = idx - rm * kc;
            s_x[rm][ck] = x[static_cast<size_t>(rm) * K + k0 + ck];
        }
        __syncthreads();
        if (valid_row) {
            for (uint32_t ck = lane * 8u; ck < kc; ck += 256u) {
                const uint4 raw = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr + k0 + ck), 0ULL);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float wv[8] = {
                    __bfloat162float(b2[0].x), __bfloat162float(b2[0].y),
                    __bfloat162float(b2[1].x), __bfloat162float(b2[1].y),
                    __bfloat162float(b2[2].x), __bfloat162float(b2[2].y),
                    __bfloat162float(b2[3].x), __bfloat162float(b2[3].y)
                };
                #pragma unroll
                for (uint32_t m = 0; m < 16u; ++m) {
                    if (m < M) {
                        #pragma unroll
                        for (uint32_t j = 0; j < 8u; ++j) acc[m] = fmaf(wv[j], s_x[m][ck + j], acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        #pragma unroll
        for (uint32_t m = 0; m < 16u; ++m) {
            if (m < M) {
                float v = df2_warp_sum(acc[m]) * out_mult;
                if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                if (lane == 0u) logits[static_cast<size_t>(m) * num_active + a_idx] = v;
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_df2_indexed_lm_head_jangh2_bm16(
    const uint32_t* __restrict__ w,
    const __half*   __restrict__ scales,
    const int32_t*  __restrict__ active_rows,
    const float*    __restrict__ x_had, /* [M <= 16, K] FWHT-32 transformed */
    float*          __restrict__ logits,
    uint32_t M, uint32_t num_active, uint32_t K, uint32_t wpr,
    float out_mult, float softcap)
{
    BE_PDL_ENTRY();
    __shared__ float s_x[16][260];
    const uint32_t wid   = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t a_idx = blockIdx.x * 8u + wid;
    const bool valid_row = (a_idx < num_active);
    const uint32_t v_row = valid_row ? static_cast<uint32_t>(active_rows[a_idx]) : 0u;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
    const uint32_t* wr = w + static_cast<size_t>(v_row) * wpr;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t kc = min(256u, K - k0);
        for (uint32_t idx = threadIdx.x; idx < M * kc; idx += 256u) {
            const uint32_t rm = idx / kc;
            const uint32_t ck = idx - rm * kc;
            s_x[rm][ck] = x_had[static_cast<size_t>(rm) * K + k0 + ck];
        }
        __syncthreads();
        if (valid_row) {
            for (uint32_t ck = lane * 16u; ck < kc; ck += 512u) {
                if (ck + 16u <= kc) {
                    const uint32_t word = load_u32_l1_noalloc(wr, (k0 + ck) >> 4u);
                    float wv[16];
                    #pragma unroll
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t q = (word >> (j * 2u)) & 3u;
                        const float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
                        wv[j] = ((q & 2u) != 0u) ? mag : -mag;
                    }
                    #pragma unroll
                    for (uint32_t m = 0; m < 16u; ++m) {
                        if (m < M) {
                            #pragma unroll
                            for (uint32_t j = 0; j < 16u; ++j) acc[m] = fmaf(wv[j], s_x[m][ck + j], acc[m]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        const float rsc = __half2float(__ldg(&scales[v_row])) * out_mult;
        #pragma unroll
        for (uint32_t m = 0; m < 16u; ++m) {
            if (m < M) {
                float v = df2_warp_sum(acc[m]) * rsc;
                if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                if (lane == 0u) logits[static_cast<size_t>(m) * num_active + a_idx] = v;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Row-Indexed Shared-X Active-Vocab Draft LM-Head for NVFP4 (FP4 E2M1 + E4M3 block-16 scales) */
__global__ __launch_bounds__(256, 2) void k_df2_indexed_lm_head_nvfp4_bm16(
    const uint8_t* __restrict__ w_fp4,   /* [V, K/2] packed E2M1 nibbles */
    const uint8_t* __restrict__ s_e4m3,  /* [V, K/16] E4M3 block-16 scales */
    float          tensor_scale,
    const int32_t* __restrict__ active_rows,
    const float*   __restrict__ x,       /* [M <= 16, K] */
    float*         __restrict__ logits,  /* [M, num_active] */
    uint32_t M, uint32_t num_active, uint32_t K,
    float out_mult, float softcap)
{
    BE_PDL_ENTRY();
    __shared__ float s_x[16][260];
    const uint32_t wid   = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t a_idx = blockIdx.x * 8u + wid;
    const bool valid_row = (a_idx < num_active);
    const uint32_t v_row = valid_row ? static_cast<uint32_t>(active_rows[a_idx]) : 0u;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    const uint32_t bpr = K >> 1u;
    const uint32_t gpr = K >> 4u;
    const uint8_t* wr  = w_fp4  + static_cast<size_t>(v_row) * bpr;
    const uint8_t* sr  = s_e4m3 + static_cast<size_t>(v_row) * gpr;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t kc = min(256u, K - k0);
        for (uint32_t idx = threadIdx.x; idx < M * kc; idx += 256u) {
            const uint32_t rm = idx / kc;
            const uint32_t ck = idx - rm * kc;
            s_x[rm][ck] = x[static_cast<size_t>(rm) * K + k0 + ck];
        }
        __syncthreads();
        if (valid_row && (kc & 15u) == 0u) {
            for (uint32_t ck = lane * 16u; ck < kc; ck += 512u) {
                const uint32_t col = k0 + ck;
                const uint2    raw = __ldg(reinterpret_cast<const uint2*>(wr + (col >> 1u)));
                const uint8_t  sb  = __ldg(&sr[col >> 4u]);
                __nv_fp8_e4m3  sq;
                memcpy(&sq, &sb, 1u);
                const float sc = static_cast<float>(sq) * tensor_scale;
                float wv[16];
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint32_t w32 = (j < 8u) ? raw.x : raw.y;
                    const uint32_t nib = (w32 >> ((j & 7u) * 4u)) & 15u;
                    const uint32_t mag = nib & 7u;
                    float v = 0.0f;
                    if (mag == 1u) v = 0.5f;
                    else if (mag == 2u) v = 1.0f;
                    else if (mag == 3u) v = 1.5f;
                    else if (mag == 4u) v = 2.0f;
                    else if (mag == 5u) v = 3.0f;
                    else if (mag == 6u) v = 4.0f;
                    else if (mag == 7u) v = 6.0f;
                    wv[j] = ((nib & 8u) ? -v : v) * sc;
                }
                #pragma unroll
                for (uint32_t m = 0u; m < 16u; ++m) {
                    if (m < M) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 16u; ++j) acc[m] = fmaf(wv[j], s_x[m][ck + j], acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        #pragma unroll
        for (uint32_t m = 0; m < 16u; ++m) {
            if (m < M) {
                float v = df2_warp_sum(acc[m]) * out_mult;
                if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                if (lane == 0u) logits[static_cast<size_t>(m) * num_active + a_idx] = v;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Row-Indexed Shared-X Active-Vocab Draft LM-Head for GGUF Q4_K (`K % 256 == 0`) */
__global__ __launch_bounds__(256, 2) void k_df2_indexed_lm_head_gguf_q4k_bm16(
    const uint8_t* __restrict__ w_q4k,
    const int32_t* __restrict__ active_rows,
    const float*   __restrict__ x,
    float*         __restrict__ logits,
    uint32_t M, uint32_t num_active, uint32_t K,
    float out_mult, float softcap)
{
    BE_PDL_ENTRY();
    __shared__ float s_x[16][260];
    const uint32_t wid   = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t a_idx = blockIdx.x * 8u + wid;
    const bool valid_row = (a_idx < num_active);
    const uint32_t v_row = valid_row ? static_cast<uint32_t>(active_rows[a_idx]) : 0u;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    const uint32_t bpr = K >> 8u;
    const uint8_t* wr  = w_q4k + static_cast<size_t>(v_row) * bpr * 144ULL;

    for (uint32_t blk = 0u; blk < bpr; ++blk) {
        const uint32_t k0 = blk << 8u;
        for (uint32_t idx = threadIdx.x; idx < M * 256u; idx += 256u) {
            const uint32_t rm = idx >> 8u;
            const uint32_t ck = idx & 255u;
            s_x[rm][ck] = x[static_cast<size_t>(rm) * K + k0 + ck];
        }
        __syncthreads();
        if (valid_row) {
            const uint8_t* bp = wr + static_cast<size_t>(blk) * 144ULL;
            uint16_t d16 = 0u, dm16 = 0u;
            memcpy(&d16, bp, 2u);
            memcpy(&dm16, bp + 2u, 2u);
            const float d    = __half2float(*reinterpret_cast<const __half*>(&d16));
            const float dmin = __half2float(*reinterpret_cast<const __half*>(&dm16));
            const uint8_t* sc_b = bp + 4u;
            #pragma unroll
            for (uint32_t grp = 0u; grp < 4u; ++grp) {
                const uint32_t is0 = grp * 2u, is1 = is0 + 1u;
                uint32_t s0, m0, s1, m1;
                if (is0 < 4u) { s0 = __ldg(&sc_b[is0]) & 63u; m0 = __ldg(&sc_b[is0 + 4u]) & 63u; }
                else {
                    s0 = (__ldg(&sc_b[is0 + 4u]) & 15u) | ((__ldg(&sc_b[is0 - 4u]) >> 6u) << 4u);
                    m0 = (__ldg(&sc_b[is0 + 4u]) >> 4u) | ((__ldg(&sc_b[is0]) >> 6u) << 4u);
                }
                if (is1 < 4u) { s1 = __ldg(&sc_b[is1]) & 63u; m1 = __ldg(&sc_b[is1 + 4u]) & 63u; }
                else {
                    s1 = (__ldg(&sc_b[is1 + 4u]) & 15u) | ((__ldg(&sc_b[is1 - 4u]) >> 6u) << 4u);
                    m1 = (__ldg(&sc_b[is1 + 4u]) >> 4u) | ((__ldg(&sc_b[is1]) >> 6u) << 4u);
                }
                const uint8_t qb = __ldg(&bp[16u + grp * 32u + lane]);
                const float w0 = d * static_cast<float>(s0) * static_cast<float>(qb & 15u) - dmin * static_cast<float>(m0);
                const float w1 = d * static_cast<float>(s1) * static_cast<float>(qb >> 4u)  - dmin * static_cast<float>(m1);
                const uint32_t c0 = grp * 64u + lane;
                const uint32_t c1 = c0 + 32u;
                #pragma unroll
                for (uint32_t m = 0u; m < 16u; ++m) {
                    if (m < M) {
                        acc[m] = fmaf(w0, s_x[m][c0], fmaf(w1, s_x[m][c1], acc[m]));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        #pragma unroll
        for (uint32_t m = 0; m < 16u; ++m) {
            if (m < M) {
                float v = df2_warp_sum(acc[m]) * out_mult;
                if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                if (lane == 0u) logits[static_cast<size_t>(m) * num_active + a_idx] = v;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Row-Indexed Shared-X Active-Vocab 2-Bit Proxy2 Draft LM-Head (uses BeMtpProxy2Head 2-bit table!) */
__global__ __launch_bounds__(256, 2) void k_df2_indexed_lm_head_proxy2_bm16(
    const uint32_t* __restrict__ d_q2,
    const __half*   __restrict__ d_sc,
    const int32_t*  __restrict__ active_rows,
    const float*    __restrict__ x,
    float*          __restrict__ logits,
    uint32_t M, uint32_t num_active, uint32_t K, uint32_t proxy_gs,
    float out_mult, float softcap)
{
    BE_PDL_ENTRY();
    __shared__ float s_x[16][260];
    const uint32_t wid   = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t a_idx = blockIdx.x * 8u + wid;
    const bool valid_row = (a_idx < num_active);
    const uint32_t v_row = valid_row ? static_cast<uint32_t>(active_rows[a_idx]) : 0u;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    const uint32_t n_groups = (K + proxy_gs - 1u) / proxy_gs;
    const uint32_t wpr      = n_groups * (proxy_gs >> 4u);
    const uint32_t* qr      = d_q2 + static_cast<size_t>(v_row) * wpr;
    const __half*   sr      = d_sc + static_cast<size_t>(v_row) * n_groups;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t kc = min(256u, K - k0);
        for (uint32_t idx = threadIdx.x; idx < M * kc; idx += 256u) {
            const uint32_t rm = idx / kc;
            const uint32_t ck = idx - rm * kc;
            s_x[rm][ck] = x[static_cast<size_t>(rm) * K + k0 + ck];
        }
        __syncthreads();
        if (valid_row && (kc & 15u) == 0u) {
            for (uint32_t ck = lane * 16u; ck < kc; ck += 512u) {
                const uint32_t col  = k0 + ck;
                const uint32_t word = load_u32_l1_noalloc(qr, col >> 4u);
                const float    sc   = __half2float(__ldg(&sr[col / proxy_gs]));
                float wv[16];
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint32_t q = (word >> (j * 2u)) & 3u;
                    const float mag  = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.4527800f : 1.5104176f;
                    wv[j] = (((q & 2u) != 0u) ? mag : -mag) * sc;
                }
                #pragma unroll
                for (uint32_t m = 0u; m < 16u; ++m) {
                    if (m < M) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 16u; ++j) acc[m] = fmaf(wv[j], s_x[m][ck + j], acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        #pragma unroll
        for (uint32_t m = 0; m < 16u; ++m) {
            if (m < M) {
                float v = df2_warp_sum(acc[m]) * out_mult;
                if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                if (lane == 0u) logits[static_cast<size_t>(m) * num_active + a_idx] = v;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Extract top-16 `(logit, global_vocab_id)` pairs per draft row (supports TP Block-16 sharded lm_head!) */
__global__ __launch_bounds__(256, 2) void k_df2_extract_top16(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ row_ids, /* nullable when full vocab */
    Df2TopKCand*   __restrict__ top16_out,
    uint32_t depth, uint32_t num_cols,
    uint32_t b16_rank = 0u, uint32_t b16_ws = 1u,
    uint32_t stride_cols = 0u, const uint32_t* d_num_cols = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row >= depth) { BE_PDL_TAIL(); return; }
    const uint32_t ncols  = d_num_cols ? *d_num_cols : num_cols;
    const uint32_t stride = (stride_cols > 0u) ? stride_cols : ncols;
    const float* lr = logits + static_cast<size_t>(row) * stride;

    float t0 = -1e30f, t1 = -1e30f;
    int32_t i0 = -1, i1 = -1;
    for (uint32_t i = threadIdx.x; i < ncols; i += 256u) {
        const float lv = lr[i];
        const uint32_t loc = row_ids ? static_cast<uint32_t>(row_ids[i]) : i;
        const int32_t gid = (b16_ws > 1u)
            ? static_cast<int32_t>((((loc >> 4u) * b16_ws + b16_rank) << 4u) | (loc & 15u))
            : static_cast<int32_t>(loc);
        if (lv > t0) { t1 = t0; i1 = i0; t0 = lv; i0 = gid; }
        else if (lv > t1) { t1 = lv; i1 = gid; }
    }

    __shared__ float   c_val[512];
    __shared__ int32_t c_id[512];
    __shared__ float   s_val[256];
    __shared__ int32_t s_pos[256];
    c_val[threadIdx.x]        = t0; c_id[threadIdx.x]        = i0;
    c_val[threadIdx.x + 256u] = t1; c_id[threadIdx.x + 256u] = i1;
    __syncthreads();

    for (uint32_t k = 0; k < 16u; ++k) {
        float bv = c_val[threadIdx.x];
        int32_t bi = static_cast<int32_t>(threadIdx.x);
        if (c_val[threadIdx.x + 256u] > bv) {
            bv = c_val[threadIdx.x + 256u];
            bi = static_cast<int32_t>(threadIdx.x + 256u);
        }
        s_val[threadIdx.x] = bv;
        s_pos[threadIdx.x] = bi;
        __syncthreads();
        for (uint32_t st = 128u; st > 0u; st >>= 1u) {
            if (threadIdx.x < st) {
                const float va = s_val[threadIdx.x], vb = s_val[threadIdx.x + st];
                const int32_t pa = s_pos[threadIdx.x], pb = s_pos[threadIdx.x + st];
                if (vb > va || (vb == va && c_id[pb] < c_id[pa])) {
                    s_val[threadIdx.x] = vb;
                    s_pos[threadIdx.x] = pb;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0u) {
            const int32_t pos = s_pos[0];
            top16_out[row * 16u + k] = Df2TopKCand{ c_val[pos], c_id[pos] };
            c_val[pos] = -1e30f;
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* Merge per-rank top-16 candidates [WS, depth, 16] into exact global top-16 [depth, 16] (1 warp/row!) */
__global__ __launch_bounds__(64, 2) void k_df2_merge_top16_ranks(
    const Df2TopKCand* __restrict__ all_top16, /* [WS * depth * 16] */
    Df2TopKCand*       __restrict__ out_top16, /* [depth * 16] */
    uint32_t depth, uint32_t ws)
{
    BE_PDL_ENTRY();
    __shared__ float   s_v[64];
    __shared__ int32_t s_id[64];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x; /* 0..63 (covers up to WS=4 * 16 = 64 cands!) */
    if (row < depth) {
        const uint32_t n = ws * 16u;
        if (tid < n) {
            const uint32_t rk = tid >> 4u;
            const uint32_t kk = tid & 15u;
            const Df2TopKCand c = all_top16[(rk * depth + row) * 16u + kk];
            s_v[tid]  = (c.id >= 0) ? c.val : -1e30f;
            s_id[tid] = c.id;
        } else {
            s_v[tid]  = -1e30f;
            s_id[tid] = -1;
        }
        __syncthreads();
        if (tid == 0u) {
            for (uint32_t k = 0; k < 16u; ++k) {
                float bv = -1e30f; int32_t bi = -1; int best_p = 0;
                for (uint32_t j = 0; j < n; ++j) {
                    const float vj = s_v[j]; const int32_t ij = s_id[j];
                    if (ij >= 0 && (vj > bv || (vj == bv && (bi < 0 || ij < bi)))) {
                        bv = vj; bi = ij; best_p = static_cast<int>(j);
                    }
                }
                out_top16[row * 16u + k] = Df2TopKCand{ bv, bi };
                s_v[best_p] = -1e30f;
                s_id[best_p] = -1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Single-block GPU 256-rank Markov Chain Candidate Selector */
__global__ __launch_bounds__(256, 2) void k_df2_markov_select_greedy(
    const Df2TopKCand*   __restrict__ top16,   /* [depth, 16] */
    const float*         __restrict__ sel_h,   /* [depth, rank] nullable */
    const __nv_bfloat16* __restrict__ pred_cb, /* [vocab, rank] nullable */
    const __nv_bfloat16* __restrict__ succ_cb, /* [vocab, rank] nullable */
    int32_t anchor_id, uint32_t depth, uint32_t rank, uint32_t top_k,
    float softcap, uint32_t softcap_after,
    int32_t* __restrict__ out_ids,
    const int32_t* d_anchor_id = nullptr,
    float* __restrict__ out_conf = nullptr) /* [depth]: the pick's share of the softmax over the candidates */
{
    BE_PDL_ENTRY();
    __shared__ float   s_scores[16];
    __shared__ int32_t s_cids[16];
    __shared__ float   s_ph[256];
    __shared__ int32_t s_prev;

    if (threadIdx.x == 0u) s_prev = d_anchor_id ? *d_anchor_id : anchor_id;
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;

    for (uint32_t row = 0; row < depth; ++row) {
        const int32_t prev = s_prev;
        if (sel_h && pred_cb && succ_cb && rank > 0u && threadIdx.x < rank) {
            const float pv = (prev >= 0) ? __bfloat162float(pred_cb[static_cast<size_t>(prev) * rank + threadIdx.x]) : 0.0f;
            const float hv = sel_h[static_cast<size_t>(row) * rank + threadIdx.x];
            s_ph[threadIdx.x] = pv * hv;
        }
        __syncthreads();

        for (uint32_t pass = 0; pass < 2u; ++pass) {
            const uint32_t k = wid + pass * 8u;
            if (k < top_k) {
                const Df2TopKCand cand = top16[row * 16u + k];
                float edge = 0.0f;
                if (sel_h && pred_cb && succ_cb && rank > 0u && cand.id >= 0) {
                    const __nv_bfloat16* sc = succ_cb + static_cast<size_t>(cand.id) * rank;
                    float sum = 0.0f;
                    for (uint32_t r = lane; r < rank; r += 32u) {
                        sum = fmaf(s_ph[r], __bfloat162float(sc[r]), sum);
                    }
                    edge = df2_warp_sum(sum);
                }
                if (lane == 0u) {
                    float score = cand.val + edge;
                    if (softcap > 0.0f && softcap_after) score = softcap * tanhf(score / softcap);
                    s_scores[k] = score;
                    s_cids[k]   = cand.id;
                }
            }
        }
        __syncthreads();

        if (threadIdx.x == 0u) {
            float b0 = -1e30f;
            int32_t id0 = 0;
            for (uint32_t k = 0; k < top_k; ++k) {
                const float sc = s_scores[k];
                const int32_t cid = s_cids[k];
                if (cid < 0) continue;
                if (sc > b0 || (sc == b0 && cid < id0)) {
                    b0 = sc; id0 = cid;
                }
            }
            out_ids[row] = id0;
            s_prev = id0;
            if (out_conf) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < top_k; ++k) if (s_cids[k] >= 0) sum += expf(s_scores[k] - b0);
                out_conf[row] = sum > 0.0f ? 1.0f / sum : 0.0f;
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 2. Adaptive Draft Controller + Verbatim Prompt-Lookup Hybrid
 * ============================================================================ */

class SparkAdaptiveDraftController {
public:
    void reset(uint32_t max_depth = 15u) {
        max_depth_ = std::max(2u, std::min(15u, max_depth));
        for (int i = 0; i < 16; ++i) {
            pos_acc_[i] = 0.0;
            pos_obs_[i] = 0.0;
        }
        all_acc_ = 2.0 * 0.84;
        all_obs_ = 2.0;
        ar_steps_ = 0;
        ar_ms_ = 0.0;
        memset(draft_ms_, 0, sizeof(draft_ms_));
        memset(verify_ms_, 0, sizeof(verify_ms_));
        parked_ar_left_ = 0;
        sub_ar_streak_  = 0;
        reprobe_span_   = 16;
        lookup_acc_ema_ = 0.85;
        ngram_index_.clear();
        indexed_len_ = 0;
        any_draft_ms_ = 0.0;
        last_w_ = 0u;
    }

    uint32_t try_prompt_lookup(const std::vector<int32_t>& history, uint32_t max_k, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        const int n = static_cast<int>(history.size());
        if (max_k == 0u || n < 16 || lookup_acc_ema_ < 0.35) return 0u;

        const int scan_lo = std::max(0, n - 32768);
        if (indexed_len_ > n) { ngram_index_.clear(); indexed_len_ = 0; }
        const int idx_start = std::max(2, std::max(indexed_len_, scan_lo + 2));
        for (int i = idx_start; i < n - 1; ++i) {
            uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(history[i - 2])) * 0x9E3779B97F4A7C15ULL)
                       ^ (static_cast<uint64_t>(static_cast<uint32_t>(history[i - 1])) * 0xBF58476D1CE4E5B9ULL)
                       ^ (static_cast<uint64_t>(static_cast<uint32_t>(history[i]))     * 0x94D049BB133111EBULL);
            h ^= (h >> 30);
            auto& b = ngram_index_[h];
            b.pos[3] = b.pos[2]; b.pos[2] = b.pos[1]; b.pos[1] = b.pos[0];
            b.pos[0] = i;
            if (b.cnt < 4) ++b.cnt;
        }
        indexed_len_ = std::max(indexed_len_, n - 1);

        uint64_t qh = (static_cast<uint64_t>(static_cast<uint32_t>(history[n - 3])) * 0x9E3779B97F4A7C15ULL)
                    ^ (static_cast<uint64_t>(static_cast<uint32_t>(history[n - 2])) * 0xBF58476D1CE4E5B9ULL)
                    ^ (static_cast<uint64_t>(static_cast<uint32_t>(history[n - 1])) * 0x94D049BB133111EBULL);
        qh ^= (qh >> 30);
        auto it = ngram_index_.find(qh);
        if (it == ngram_index_.end()) return 0u;

        const int max_gram = std::min(16, n - 1);
        int best_pos = -1, best_len = 0, best_avail = 0;
        for (int c = 0; c < it->second.cnt; ++c) {
            const int end_i = it->second.pos[c];
            if (end_i < scan_lo + 4 || end_i >= n - 1) continue;
            if (history[end_i] != history[n - 1] || history[end_i - 1] != history[n - 2] || history[end_i - 2] != history[n - 3]) continue;
            int mlen = 3;
            while (mlen < max_gram && end_i - mlen >= scan_lo && history[end_i - mlen] == history[n - 1 - mlen]) ++mlen;
            const int avail = std::min(static_cast<int>(max_k), n - (end_i + 1));
            if (mlen >= 5 && avail >= 4) {
                /* Prefer matches that supply a full max_k continuation (avoid short tail matches that starve verify width!) */
                const bool better = (best_pos < 0)
                                 || (avail > best_avail && best_avail < static_cast<int>(max_k))
                                 || (avail == best_avail && mlen > best_len);
                if (better) {
                    best_len   = mlen;
                    best_pos   = end_i + 1;
                    best_avail = avail;
                    if (mlen >= 8 && best_avail >= static_cast<int>(max_k)) break;
                }
            }
        }
        if (best_pos < 0) return 0u;
        int copy_k = std::min(static_cast<int>(max_k), n - best_pos);
        if (best_len < 6) copy_k = std::min(copy_k, 10);
        if (copy_k < static_cast<int>(max_k) && copy_k > 0 && best_pos + copy_k == n && best_len >= 6) {
            /* Periodic continuation (e.g., repeated phrase/code block at tail of history) -> extend cleanly to max_k! */
            const int period = n - best_pos;
            out_draft.resize(max_k);
            for (int j = 0; j < static_cast<int>(max_k); ++j) {
                out_draft[j] = history[best_pos + (j % period)];
            }
            return max_k;
        }
        if (copy_k < 4) return 0u;
        out_draft.assign(history.begin() + best_pos, history.begin() + best_pos + copy_k);
        return static_cast<uint32_t>(copy_k);
    }

    uint32_t choose_depth(uint32_t remaining_budget, uint32_t fixed_k) const {
        if (remaining_budget <= 1u) return 0u;
        if (fixed_k > 0u) return std::min({ fixed_k, max_depth_, remaining_budget - 1u });
        if (parked_ar_left_ > 0) return 0u;

        const uint32_t cap = std::min(max_depth_, remaining_budget - 1u);
        /* One row's time, from its own steps or from the width checked last. */
        const double est_ar = (ar_ms_ > 0.0) ? ar_ms_ : ((last_w_ > 0u) ? verify_ms_[last_w_] / width_cost(last_w_) : 0.0);
        /* Nothing timed yet: 8 rows, the widest check that no kernel makes dearer than its rows. */
        if (est_ar <= 0.0) return std::min(7u, cap);

        /* K = 15 gives the widest check the kernels take, 16 rows. */
        static constexpr uint32_t kLadder[] = { 3u, 5u, 7u, 9u, 11u, 13u, 15u };
        uint32_t best_k = 0u;
        double best_rate = (1.0 / est_ar) * 0.95;
        double expected = 1.0, reach = 1.0;
        uint32_t j = 0u, last = 0u;
        for (uint32_t k : kLadder) {
            const uint32_t kc = std::min(k, cap);
            if (kc == last) break;
            last = kc;
            for (; j < kc; ++j) {
                reach *= accept_rate(j);
                expected += reach;
            }
            const double v_ms = (verify_ms_[kc + 1u] > 0.0) ? verify_ms_[kc + 1u] : (est_ar * width_cost(kc + 1u));
            const double d_ms = (draft_ms_[kc] > 0.0) ? draft_ms_[kc] : ((any_draft_ms_ > 0.0) ? any_draft_ms_ : (0.13 * est_ar));
            const double rate = expected / std::max(d_ms + v_ms, 1e-4);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = kc;
            }
        }
        /* Single steps teach nothing about the drafter, so try a short draft now and then. */
        if (best_k == 0u && ar_steps_ >= 16) best_k = std::min(3u, cap);
        return best_k;
    }

    void observe_ar(double ar_ms) {
        if (ar_ms <= 0.0) return;
        ar_ms_ = (ar_ms_ <= 0.0) ? ar_ms : (0.75 * ar_ms_ + 0.25 * ar_ms);
        ++ar_steps_;
        if (parked_ar_left_ > 0) --parked_ar_left_;
    }

    void observe_spec(uint32_t depth, uint32_t accepted, double draft_ms, double verify_ms, bool used_lookup) {
        if (used_lookup) {
            double frac = static_cast<double>(accepted) / std::max(1u, depth);
            lookup_acc_ema_ = 0.8 * lookup_acc_ema_ + 0.2 * frac;
        } else {
            ar_steps_ = 0;
            constexpr double kDecay = 0.90;
            const uint32_t seen = std::min(accepted + 1u, depth);
            const double keep = std::pow(0.97, static_cast<double>(seen));
            all_acc_ = all_acc_ * keep + static_cast<double>(std::min(accepted, depth));
            all_obs_ = all_obs_ * keep + static_cast<double>(seen);
            for (uint32_t j = 0; j < depth && j < 16u; ++j) {
                if (j < accepted) {
                    pos_acc_[j] = pos_acc_[j] * kDecay + 1.0;
                    pos_obs_[j] = pos_obs_[j] * kDecay + 1.0;
                } else if (j == accepted) {
                    pos_acc_[j] = pos_acc_[j] * kDecay;
                    pos_obs_[j] = pos_obs_[j] * kDecay + 1.0;
                    break;
                }
            }
            if (depth >= 1u && depth <= 15u && draft_ms > 0.0) {
                draft_ms_[depth] = (draft_ms_[depth] <= 0.0) ? draft_ms : (0.75 * draft_ms_[depth] + 0.25 * draft_ms);
                any_draft_ms_ = draft_ms_[depth];
            }
        }
        const uint32_t W = depth + 1u;
        if (W >= 2u && W <= 16u && verify_ms > 0.0) {
            verify_ms_[W] = (verify_ms_[W] <= 0.0) ? verify_ms : (0.75 * verify_ms_[W] + 0.25 * verify_ms);
            last_w_ = W;
        }
        if (ar_ms_ > 0.0) {
            double spec_rate = static_cast<double>(accepted + 1u) / std::max(draft_ms + verify_ms, 1e-4);
            if (spec_rate < (1.0 / ar_ms_) * 0.90) {
                if (++sub_ar_streak_ >= 4) {
                    parked_ar_left_ = reprobe_span_;
                    reprobe_span_ = std::min(128, reprobe_span_ * 2);
                    sub_ar_streak_ = 0;
                }
            } else {
                sub_ar_streak_ = 0;
                reprobe_span_ = 16;
            }
        }
    }

    /* How many words of a finished draft are worth checking. `conf` is how sure the drafter is of each one.
     * One more row pays when the chance that the draft is right up to there, in words, is more than the
     * words written in the time that row takes. */
    uint32_t sure_depth(const float* conf, uint32_t n) const {
        if (n <= 1u || step_ms_ <= 0.0) return n;
        const double least = step_words_ / step_ms_ * row_ms();
        double reach = 1.0;
        uint32_t k = 0u;
        while (k < n && (reach *= right_rate(conf[k])) >= least) ++k;
        return std::max(1u, k);
    }

    /* After a step that checked `depth` drafted words in `ms`, drafting included. */
    void observe_sure(const float* conf, uint32_t depth, uint32_t accepted, double ms) {
        if (depth == 0u || ms <= 0.0) return;
        constexpr double kKeep = 0.99;
        const double w = static_cast<double>(depth + 1u);
        step_words_ = step_words_ * kKeep + static_cast<double>(accepted + 1u);
        step_ms_    = step_ms_ * kKeep + ms;
        fit_n_  = fit_n_ * kKeep + 1.0;
        fit_w_  = fit_w_ * kKeep + w;
        fit_ww_ = fit_ww_ * kKeep + w * w;
        fit_wt_ = fit_wt_ * kKeep + w * ms;
        for (uint32_t j = 0u; j < depth && j <= accepted; ++j) {
            const int b = sure_bin(conf[j]);
            sure_right_[b] = sure_right_[b] * kKeep + (j < accepted ? 1.0 : 0.0);
            sure_seen_[b]  = sure_seen_[b] * kKeep + 1.0;
        }
    }

private:
    static int sure_bin(float conf) { return std::max(0, std::min(9, static_cast<int>(conf * 10.0f))); }

    /* How often words of this confidence were right. Starts out believing the drafter. */
    double right_rate(float conf) const {
        constexpr double kLean = 4.0;
        const int b = sure_bin(conf);
        return (sure_right_[b] + kLean * static_cast<double>(conf)) / (sure_seen_[b] + kLean);
    }

    /* Time for one more row: the slope through the timed steps, leaning on width_cost until their widths differ. */
    double row_ms() const {
        constexpr double kLean = 8.0;
        const double mean_w = fit_w_ / fit_n_, mean_t = step_ms_ / fit_n_;
        const double spread = fit_ww_ - fit_w_ * mean_w, with_time = fit_wt_ - fit_w_ * mean_t;
        const double guess = mean_t * (width_cost(2u) - width_cost(1u)) / width_cost(static_cast<uint32_t>(mean_w + 0.5));
        return std::max(0.0, (with_time + kLean * guess) / (spread + kLean));
    }

    /* Chance that draft token j is right when those before it were. Late positions are rarely reached,
     * so they lean on what this reply shows overall, not on a fixed guess. */
    double accept_rate(uint32_t j) const {
        constexpr double kLean = 4.0;
        return (pos_acc_[j] + kLean * all_acc_ / all_obs_) / (pos_obs_[j] + kLean);
    }

    /* Time of a check of W rows against one row, until that width has been timed (Muse JANG_4M, one Spark). */
    static double width_cost(uint32_t W) { return 1.0 + 0.03 * static_cast<double>(W - 1u); }

    struct PosBucket {
        int32_t pos[4] = { -1, -1, -1, -1 };
        int8_t  cnt = 0;
    };
    uint32_t max_depth_ = 15u;
    double   pos_acc_[16]{};
    double   pos_obs_[16]{};
    double   all_acc_ = 2.0 * 0.84;   /* the same over all positions */
    double   all_obs_ = 2.0;
    int      ar_steps_ = 0;    /* single steps since the last draft */
    double   ar_ms_ = 0.0;
    double   draft_ms_[17]{};
    double   verify_ms_[18]{};
    int      parked_ar_left_ = 0;
    int      sub_ar_streak_  = 0;
    int      reprobe_span_   = 16;
    double   lookup_acc_ema_ = 0.85;
    std::unordered_map<uint64_t, PosBucket> ngram_index_;
    int      indexed_len_ = 0;
    double   any_draft_ms_ = 0.0;
    uint32_t last_w_ = 0u;
    /* For sure_depth. About the card and the drafter, so reset() leaves them alone. */
    double   step_words_ = 0.0, step_ms_ = 0.0;
    double   fit_n_ = 0.0, fit_w_ = 0.0, fit_ww_ = 0.0, fit_wt_ = 0.0;
    double   sure_right_[10]{}, sure_seen_[10]{};
};

/* ============================================================================
 * 3. Self-Contained DFlash2 Weights & GPU Runtime
 * ============================================================================ */

struct SparkDFlash2Layer {
    float*         d_in_norm = nullptr;
    float*         d_post_attn_norm = nullptr;
    float*         d_q_norm = nullptr;
    float*         d_k_norm = nullptr;
    __nv_bfloat16* d_attn_conv_base = nullptr;
    BeMatrix       attn_conv_proj;
    __nv_bfloat16* d_mlp_conv_base = nullptr;
    BeMatrix       mlp_conv_proj;
    BeMatrix       q_proj, k_proj, v_proj, o_proj;
    BeMatrix       gate_proj, up_proj, down_proj;
    __nv_bfloat16* d_k_cache = nullptr;
    __nv_bfloat16* d_v_cache = nullptr;

    void free_gpu() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_in_norm); cf(d_post_attn_norm); cf(d_q_norm); cf(d_k_norm);
        cf(d_attn_conv_base); cf(d_mlp_conv_base);
        cf(d_k_cache); cf(d_v_cache);
        attn_conv_proj.free_gpu(); mlp_conv_proj.free_gpu();
        q_proj.free_gpu(); k_proj.free_gpu(); v_proj.free_gpu(); o_proj.free_gpu();
        gate_proj.free_gpu(); up_proj.free_gpu(); down_proj.free_gpu();
    }
};

struct SparkDFlash2Drafter {
    bool     loaded = false;
    uint32_t num_layers = 5;
    uint32_t hidden_size = 6656;
    uint32_t inter_size = 19968;
    uint32_t q_heads = 32;
    uint32_t kv_heads = 8;
    uint32_t q_heads_loc = 32;
    uint32_t kv_heads_loc = 8;
    uint32_t inter_loc = 19968;
    uint32_t tp_rank = 0;
    uint32_t tp_ws = 1;
    uint32_t vocab_loc = 202048;
    uint32_t fc_k_loc = 33280;
    uint32_t head_dim = 128;
    uint32_t vocab_size = 202048;
    uint32_t sliding_window = 2048;
    uint32_t kv_cap = 2176;
    uint32_t block_size = 16;
    int32_t  mask_token_id = 201818;
    float    embed_scale   = 1.0f;   /* input_embedding_scale */
    bool     embed_rmsnorm = false;
    uint32_t conv_kernel_size = 2;
    uint32_t conv_group_size = 16;
    uint32_t selector_rank = 256;
    uint32_t selector_top_k = 16;
    float    rms_eps = 1e-5f;
    float    rope_theta = 500000.0f;
    float    output_mult = 1.0f;
    float    final_softcap = 0.0f;
    bool     softcap_after_corr = false;
    std::vector<uint32_t> target_layer_ids;

    /* Weights */
    BeMatrix       fc;
    float*         d_hidden_norm = nullptr;
    float*         d_final_norm = nullptr;
    float*         d_inv_freq = nullptr;
    bool           has_selector = false;
    BeMatrix       sel_hidden_proj;
    __nv_bfloat16* d_pred_cb = nullptr;
    __nv_bfloat16* d_succ_cb = nullptr;
    std::vector<SparkDFlash2Layer> layers;
    uint64_t       weight_bytes = 0;
    uint64_t       checkpoint = 0;  // config and weight files, for saved windows

    /* Runtime state & GPU buffers */
    uint32_t       kv_len = 0;
    uint32_t       commit_chunk = 2048;
    uint32_t       max_rows = 32;
    uint32_t       tap_cap_rows = 0;
    float*         d_taps = nullptr;     /* [tap_cap_rows, n_taps * H] */
    int32_t*       d_ids = nullptr;      /* [max_rows] */
    uint32_t*      d_kv_len_dev = nullptr;       /* [1] GPU-resident kv_len for CUDA Graph */
    int32_t*       d_anchor_dev = nullptr;       /* [1] GPU-resident anchor_tok for CUDA Graph */
    uint32_t*      d_active_count_dev = nullptr; /* [1] GPU-resident active vocab count for CUDA Graph */
    uint32_t*      h_meta_pin = nullptr;         /* [4] pinned host staging [kv_len, anchor_tok, active_count] */
    bool           propose_graph_ready[16][2]{};
    uint32_t       propose_graph_cap[16][2]{};
    uint64_t       propose_graph_launches[16][2]{};
    cudaGraph_t    propose_graphs[16][2]{};
    cudaGraphExec_t propose_execs[16][2]{};
    float*         d_h = nullptr;        /* [commit_chunk, H] */
    float*         d_x = nullptr;        /* [commit_chunk, H] */
    float*         d_prep = nullptr;     /* [max_rows, H] */
    float*         d_y = nullptr;        /* [max_rows, H] */
    float*         d_delta = nullptr;    /* [max_rows, conv_out] */
    float*         d_q = nullptr;        /* [max_rows, q_heads * 128] */
    float*         d_k = nullptr;        /* [commit_chunk, kv_heads * 128] */
    float*         d_v = nullptr;        /* [commit_chunk, kv_heads * 128] */
    float*         d_attn = nullptr;     /* [max_rows, q_heads * 128] */
    float*         d_gate = nullptr;     /* [max_rows, inter_size] */
    float*         d_up = nullptr;       /* [max_rows, inter_size] */
    float*         d_act = nullptr;      /* [max_rows, inter_size] */
    float*         d_sel_h = nullptr;    /* [max_rows, selector_rank] */
    float*         d_logits = nullptr;   /* [max_rows, vocab_size] */
    float*         d_split_buf = nullptr;/* [max_rows * q_heads * 16 * 130] */
    Df2TopKCand*   d_top16 = nullptr;    /* [max_rows, 16] */
    Df2TopKCand*   d_top16_all = nullptr;/* [4 * max_rows, 16] for TP>1 RoCE gather */
    Df2TopKCand*   d_top16_mrg = nullptr;/* [max_rows, 16] merged global top-16 */
    int32_t*       d_out_ids = nullptr;  /* [2 * max_rows]: the drafted tokens, then how sure each one is (float) */
    float          conf[16]{};           /* of the last draft */
    int32_t*       h_ids_pin = nullptr;
    int32_t*       h_out_pin = nullptr;

    /* DynamicDraftHead: bounded active draft vocab (32768 base + 8192 FIFO ring for 128K contexts!) */
    uint32_t             active_base_vocab = 32768u;
    uint32_t             active_ring_cap   = 8192u;
    uint32_t             active_fixed_len  = 0u;
    uint32_t             active_ring_head  = 0u;
    bool                 active_dirty = true;
    std::vector<int32_t> h_active_rows;
    std::vector<uint8_t> h_active_bitmap;
    int32_t*             d_active_rows = nullptr;
    uint32_t             d_active_count = 0;

    SparkAdaptiveDraftController ctrl;

    void reset_kv() { kv_len = 0; }

    inline int32_t global_to_local_b16(int32_t tok) const {
        if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) return -1;
        if (tp_ws <= 1u) return tok;
        const uint32_t u  = static_cast<uint32_t>(tok);
        const uint32_t gb = u >> 4u;
        if ((gb % tp_ws) != tp_rank) return -1;
        const uint32_t loc = (gb / tp_ws) * 16u + (u & 15u);
        return (loc < vocab_loc) ? static_cast<int32_t>(loc) : -1;
    }

    void reset_active_vocab() {
        h_active_rows.clear();
        h_active_bitmap.assign(vocab_loc, 0u);
        active_dirty = true;
        active_ring_head = 0u;
        auto add_fixed = [&](int32_t t) {
            const int32_t loc = global_to_local_b16(t);
            if (loc >= 0 && !h_active_bitmap[loc]) {
                h_active_bitmap[loc] = 1u;
                h_active_rows.push_back(loc);
            }
        };
        const uint32_t base_lim = std::min(vocab_size, active_base_vocab);
        h_active_rows.reserve(base_lim / std::max(1u, tp_ws) + active_ring_cap + 128u);
        for (uint32_t t = 0; t < base_lim; ++t) add_fixed(static_cast<int32_t>(t));
        /* Reserve special/control tokens across both Muse-30B (200K) and Qwen4/Stego (248K) */
        for (uint32_t t = 200000u; t < std::min(vocab_size, 200064u); ++t) add_fixed(static_cast<int32_t>(t));
        for (uint32_t t = 248000u; t < std::min(vocab_size, 248064u); ++t) add_fixed(static_cast<int32_t>(t));
        active_fixed_len = static_cast<uint32_t>(h_active_rows.size());
    }

    void note_token(int32_t tok) {
        const int32_t loc = global_to_local_b16(tok);
        if (loc < 0 || static_cast<uint32_t>(loc) >= h_active_bitmap.size() || h_active_bitmap[loc]) return;
        const uint32_t max_rows_cap = active_fixed_len + active_ring_cap;
        if (h_active_rows.size() < max_rows_cap) {
            h_active_bitmap[loc] = 1u;
            h_active_rows.push_back(loc);
        } else if (active_ring_cap > 0u && active_fixed_len < h_active_rows.size()) {
            const uint32_t slot = active_fixed_len + (active_ring_head % active_ring_cap);
            const int32_t  evict_loc = h_active_rows[slot];
            if (evict_loc >= 0 && static_cast<uint32_t>(evict_loc) < h_active_bitmap.size()) {
                h_active_bitmap[evict_loc] = 0u;
            }
            h_active_rows[slot]  = loc;
            h_active_bitmap[loc] = 1u;
            active_ring_head = (active_ring_head + 1u) % active_ring_cap;
        }
        active_dirty = true;
    }

    void note_tokens(const int32_t* toks, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) note_token(toks[i]);
    }

    float* ensure_taps(uint32_t rows) {
        if (!loaded || target_layer_ids.empty() || fc_k_loc == 0u) return nullptr;
        if (rows > tap_cap_rows) {
            if (d_taps) cudaFree(d_taps);
            d_taps = nullptr;
            const uint32_t want = std::max(rows, 2048u);
            if (cudaMalloc(&d_taps, static_cast<size_t>(want) * fc_k_loc * sizeof(float)) != cudaSuccess) {
                tap_cap_rows = 0;
                return nullptr;
            }
            tap_cap_rows = want;
        }
        return d_taps;
    }

    bool alloc_runtime() {
        auto ck = [](cudaError_t err) -> bool { return err == cudaSuccess; };
        kv_cap = sliding_window + 128u;
        const size_t kv_elems = static_cast<size_t>(kv_heads_loc) * kv_cap * head_dim;
        for (auto& L : layers) {
            if (!ck(cudaMalloc(&L.d_k_cache, kv_elems * sizeof(__nv_bfloat16))) ||
                !ck(cudaMalloc(&L.d_v_cache, kv_elems * sizeof(__nv_bfloat16)))) return false;
        }
        const uint32_t conv_out = (conv_kernel_size > 0u && conv_group_size > 0u)
            ? (2u * conv_kernel_size * (hidden_size / conv_group_size)) : 1u;
        if (!ck(cudaMalloc(&d_ids,       max_rows * sizeof(int32_t))) ||
            !ck(cudaMalloc(&d_h,         static_cast<size_t>(commit_chunk) * hidden_size * sizeof(float))) ||
            !ck(cudaMalloc(&d_x,         static_cast<size_t>(commit_chunk) * hidden_size * sizeof(float))) ||
            !ck(cudaMalloc(&d_prep,      static_cast<size_t>(max_rows) * hidden_size * sizeof(float))) ||
            !ck(cudaMalloc(&d_y,         static_cast<size_t>(max_rows) * hidden_size * sizeof(float))) ||
            !ck(cudaMalloc(&d_delta,     static_cast<size_t>(max_rows) * conv_out * sizeof(float))) ||
            !ck(cudaMalloc(&d_q,         static_cast<size_t>(max_rows) * q_heads_loc * head_dim * sizeof(float))) ||
            !ck(cudaMalloc(&d_k,         static_cast<size_t>(commit_chunk) * kv_heads_loc * head_dim * sizeof(float))) ||
            !ck(cudaMalloc(&d_v,         static_cast<size_t>(commit_chunk) * kv_heads_loc * head_dim * sizeof(float))) ||
            !ck(cudaMalloc(&d_attn,      static_cast<size_t>(max_rows) * q_heads_loc * head_dim * sizeof(float))) ||
            !ck(cudaMalloc(&d_gate,      static_cast<size_t>(max_rows) * inter_loc * sizeof(float))) ||
            !ck(cudaMalloc(&d_up,        static_cast<size_t>(max_rows) * inter_loc * sizeof(float))) ||
            !ck(cudaMalloc(&d_act,       static_cast<size_t>(max_rows) * inter_loc * sizeof(float))) ||
            !ck(cudaMalloc(&d_sel_h,     static_cast<size_t>(max_rows) * std::max(1u, selector_rank) * sizeof(float))) ||
            !ck(cudaMalloc(&d_logits,    static_cast<size_t>(max_rows) * vocab_loc * sizeof(float))) ||
            !ck(cudaMalloc(&d_split_buf, static_cast<size_t>(max_rows) * q_heads_loc * 16u * 130u * sizeof(float))) ||
            !ck(cudaMalloc(&d_top16,     static_cast<size_t>(max_rows) * 16u * sizeof(Df2TopKCand))) ||
            !ck(cudaMalloc(&d_top16_all, 4ULL * static_cast<size_t>(max_rows) * 16u * sizeof(Df2TopKCand))) ||
            !ck(cudaMalloc(&d_top16_mrg, static_cast<size_t>(max_rows) * 16u * sizeof(Df2TopKCand))) ||
            !ck(cudaMalloc(&d_out_ids,   2u * max_rows * sizeof(int32_t))) ||
            !ck(cudaMalloc(&d_active_rows, vocab_loc * sizeof(int32_t))) ||
            !ck(cudaMalloc(&d_kv_len_dev, sizeof(uint32_t))) ||
            !ck(cudaMalloc(&d_anchor_dev, sizeof(int32_t))) ||
            !ck(cudaMalloc(&d_active_count_dev, sizeof(uint32_t))) ||
            !ck(cudaHostAlloc(&h_meta_pin, 4u * sizeof(uint32_t), cudaHostAllocDefault)) ||
            !ck(cudaHostAlloc(&h_ids_pin, max_rows * sizeof(int32_t), cudaHostAllocDefault)) ||
            !ck(cudaHostAlloc(&h_out_pin, 2u * max_rows * sizeof(int32_t), cudaHostAllocDefault))) return false;

        std::vector<float> inv(head_dim / 2u);
        for (uint32_t i = 0; i < head_dim / 2u; ++i) {
            inv[i] = std::pow(rope_theta, -static_cast<float>(2u * i) / static_cast<float>(head_dim));
        }
        if (!ck(cudaMalloc(&d_inv_freq, inv.size() * sizeof(float)))) return false;
        cudaMemcpy(d_inv_freq, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice);

        loaded = true;
        if (!ensure_taps(2048u)) { destroy(); return false; }
        reset_active_vocab();
        ctrl.reset(block_size > 1u ? (block_size - 1u) : 15u);
        return true;
    }

    void destroy() {
        fc.free_gpu();
        sel_hidden_proj.free_gpu();
        for (auto& L : layers) L.free_gpu();
        layers.clear();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_hidden_norm); cf(d_final_norm); cf(d_inv_freq); cf(d_pred_cb); cf(d_succ_cb);
        cf(d_taps); cf(d_ids); cf(d_h); cf(d_x); cf(d_prep); cf(d_y); cf(d_delta);
        cf(d_q); cf(d_k); cf(d_v); cf(d_attn); cf(d_gate); cf(d_up); cf(d_act);
        cf(d_sel_h); cf(d_logits); cf(d_split_buf); cf(d_top16); cf(d_top16_all); cf(d_top16_mrg); cf(d_out_ids); cf(d_active_rows);
        cf(d_kv_len_dev); cf(d_anchor_dev); cf(d_active_count_dev);
        if (h_meta_pin) { cudaFreeHost(h_meta_pin); h_meta_pin = nullptr; }
        if (h_ids_pin) { cudaFreeHost(h_ids_pin); h_ids_pin = nullptr; }
        if (h_out_pin) { cudaFreeHost(h_out_pin); h_out_pin = nullptr; }
        for (int k = 0; k < 16; ++k) {
            for (int sb = 0; sb < 2; ++sb) {
                if (propose_graph_ready[k][sb]) {
                    cudaGraphExecDestroy(propose_execs[k][sb]);
                    cudaGraphDestroy(propose_graphs[k][sb]);
                    propose_graph_ready[k][sb] = false;
                    propose_graph_cap[k][sb] = 0u;
                }
            }
        }
        loaded = false;
        kv_len = 0;
        tap_cap_rows = 0;
    }
};

} // namespace bloodengine::spark::dflash2
